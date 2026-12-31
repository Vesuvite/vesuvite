use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use vesuvite_gpu_abi::{
    HangLatch, BarrierAccess, BarrierSync, BufferBarrier, BufferId, CmdListHandle, DxgiFormat, GlobalBarrier,
    HostAspects, HostBackend, ImageId, MemoryKind, MemoryPool, PlacedSubresourceFootprint,
    ResolvedRange, SubresourceFootprint, TextureBarrier, TextureCopyLocation, format_geometry,
};
#[cfg(test)]
use vesuvite_perf_format::recorder::Publish;
use vesuvite_perf_format::recorder::{self, InputCaptureState, InputDropReason};
use vesuvite_perf_format::{BlobStore, v1};

use super::{BackRows, Host, HostList};

mod blob_cache;
mod frame_budget;
#[cfg(test)]
mod frame_budget_tests;
mod hang_drain;
#[cfg(test)]
mod hang_drain_tests;
mod pass_cap;
pub(crate) mod pairs;
pub(crate) mod pixels;
#[cfg(test)]
mod parallel_publish_tests;
mod probe_build;
mod probe_state;
mod prune;
mod publish;
use publish::{complete_and_publish_hang_drain, complete_and_publish_with_submit};
#[cfg(test)]
mod probe_state_tests;
#[cfg(test)]
mod resource_heap_tests;
#[cfg(test)]
mod wave2a_tests;

pub(crate) use frame_budget::{
    DEFAULT_MAX_CAPTURES_PER_FRAME, DEFAULT_MAX_DIRTY_BYTES_PER_FRAME, FrameBudget,
};
pub(crate) use hang_drain::{HangDrainState, PublishStats, drain_captures_on_device_loss};

pub(crate) use probe_build::decide_heap_probe_for_bind;
pub(crate) use prune::drop_untouched_heap_slots;
pub(crate) use pass_cap::{MAX_PASS_CAPTURE_BYTES, MAX_VIEW_SUBRESOURCES};
#[allow(unused_imports)]
pub(crate) use probe_state::{
    DecodedTouchedSlots, HeapProbeBindDecision, PROBE_BITSET_BYTES, PROBE_MAX_SLOT, PendingProbe, ProbeResults,
    ProbeBindContext, cancel_probe, cancel_probes,
    decode_touched_slots,
};

/// Marks a heap slot the title had filled and the shader found null.
pub(crate) const HEAP_SLOT_NULL: &str = "heap_slot_bound_null";

pub(crate) const PACE_INTERVAL: Duration = Duration::from_millis(1_000);
pub(crate) const ROUND_BUMP_MISSES: u32 = 4096;
pub(crate) const ROUND_BUMP_FRAMES: u64 = 2;
pub(crate) const MAX_GPU_STAGING_POOL_BYTES: u64 = 512 * 1024 * 1024;

const DIM_TEXTURE1D: u32 = 2;
const DIM_TEXTURE2D: u32 = 3;
const DIM_TEXTURE3D: u32 = 4;
const LAYOUT_DISPLAYED: u32 = 31;
const MAX_NON_SWAPCHAIN_LAYOUT: u32 = 29;

static MICRO_CAPTURE_ACTIVE: AtomicBool = AtomicBool::new(false);
static CAPTURE_WINDOW_OPEN: AtomicBool = AtomicBool::new(false);
static TARGETED_FILTER_ACTIVE: AtomicBool = AtomicBool::new(false);
static FRAME_BUDGET_MODE: AtomicBool = AtomicBool::new(true);
static BUDGET_SPENT_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
#[cfg(test)]
static LEGACY_PACER_FOR_TEST: AtomicBool = AtomicBool::new(false);
static ACTIVE_SESSION_ID: AtomicU64 = AtomicU64::new(0);
static BLOB_CACHE_EPOCH: AtomicU64 = AtomicU64::new(0);
static NEXT_OP_TOKEN: AtomicU64 = AtomicU64::new(1);
static SESSION_STATE: Mutex<SessionState> = Mutex::new(SessionState::new());
static HOOK_INSTALLED: Once = Once::new();
static PACER_EPOCH: AtomicU64 = AtomicU64::new(0);
static PACER: Mutex<Option<JoinHandle<()>>> = Mutex::new(None);
#[cfg(test)]
static PACER_LIVE: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static STOPPED_PACERS: Mutex<Vec<JoinHandle<()>>> = Mutex::new(Vec::new());
#[cfg(test)]
static FAIL_PACER_SPAWN: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static PRODUCER_ADMITS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
const TEST_PACE_INTERVAL: Duration = Duration::from_secs(3_600);
#[cfg(test)]
static BIND_SLOW_PATH_ENTRIES: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static TEST_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

fn frame_now() -> u64 {
    #[cfg(test)]
    {
        let f = TEST_FRAME.load(Ordering::Relaxed);
        if f != u64::MAX {
            return f;
        }
    }
    crate::frame::current()
}

thread_local! {
    static ACTIVE_OP_DEPTH: Cell<usize> = const { Cell::new(0) };
    static ACTIVE_OP_STACK: RefCell<Vec<ActiveOp>> = const { RefCell::new(Vec::new()) };
}

fn next_op_token() -> u64 {
    loop {
        let tok = NEXT_OP_TOKEN.fetch_add(1, Ordering::Relaxed);
        if tok != 0 {
            return tok;
        }
    }
}

#[allow(dead_code)]
#[inline(always)]
pub fn is_active() -> bool {
    MICRO_CAPTURE_ACTIVE.load(Ordering::Relaxed)
}

#[inline(always)]
pub(crate) fn capture_window_open() -> bool {
    if !MICRO_CAPTURE_ACTIVE.load(Ordering::Relaxed) {
        return false;
    }
    if let Some(wants) = pairs::wants_draws() {
        return wants;
    }
    if TARGETED_FILTER_ACTIVE.load(Ordering::Relaxed) {
        return true;
    }
    if FRAME_BUDGET_MODE.load(Ordering::Relaxed) {
        return BUDGET_SPENT_FRAME.load(Ordering::Relaxed) != frame_now();
    }
    CAPTURE_WINDOW_OPEN.load(Ordering::Relaxed)
}

#[inline(always)]
fn frame_budget_mode_active() -> bool {
    FRAME_BUDGET_MODE.load(Ordering::Acquire)
}

#[cfg(test)]
fn legacy_pacer_for_test() -> bool {
    LEGACY_PACER_FOR_TEST.load(Ordering::Acquire)
}

#[inline(always)]
fn targeted_filter_active() -> bool {
    TARGETED_FILTER_ACTIVE.load(Ordering::Acquire)
}

fn warn_targeted_skip(targeted: bool, pipeline_id: u64, pipeline_name: &str, reason: &str) {
    if targeted {
        tracing::warn!(pipeline_id, pipeline_name, reason, "micro_capture: targeted hash skipped");
    }
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn has_active_op_scope() -> bool {
    ACTIVE_OP_DEPTH.with(Cell::get) != 0
}

#[allow(dead_code)]
pub fn parse_capture_hash_env_str(raw: &str) -> Vec<String> {
    pass_cap::parse_capture_hash_tokens(raw)
}

#[allow(dead_code)]
pub fn capture_hash_env_active() -> bool {
    !pass_cap::capture_hash_env_tokens().is_empty()
}

#[allow(dead_code)]
pub(crate) fn shader_stage_kind(stage: &str) -> v1::ShaderStageKind {
    match stage {
        "compute" | "cs" => v1::ShaderStageKind::Compute,
        "vertex" | "vs" => v1::ShaderStageKind::Vertex,
        "pixel" | "ps" | "fragment" => v1::ShaderStageKind::Pixel,
        "mesh" | "ms" => v1::ShaderStageKind::Mesh,
        "geometry" | "gs" => v1::ShaderStageKind::Geometry,
        _ => v1::ShaderStageKind::Other,
    }
}

pub(crate) fn install_recorder_hook() {
    HOOK_INSTALLED.call_once(|| {
        recorder::register_input_capture_hook(on_session_change);
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WindowClaim {
    session_id: u64,
    op_token: u64,
    recorded: bool,
    gpu_copies: bool,
}

struct SessionState {
    applied_gen: u64,
    session_id: u64,
    max_samples_per_pipeline: u32,
    max_pass_bytes: u64,
    uncapped_override: bool,
    blob_dir: Option<PathBuf>,
    hash_filter: Option<HashSet<String>>,
    reserved_counts: Option<HashMap<u64, u32>>,
    round: u32,
    window_misses: u32,
    window_bumped: bool,
    open_frame: u64,
    claim: Option<WindowClaim>,
    targeted_claims: Option<HashMap<u64, WindowClaim>>,
    frame_budget: FrameBudget,
    frame_budget_mode: bool,
}

impl SessionState {
    const fn new() -> Self {
        Self {
            applied_gen: 0,
            session_id: 0,
            max_samples_per_pipeline: 0,
            max_pass_bytes: MAX_PASS_CAPTURE_BYTES,
            uncapped_override: false,
            blob_dir: None,
            hash_filter: None,
            reserved_counts: None,
            round: 1,
            window_misses: 0,
            window_bumped: false,
            open_frame: 0,
            claim: None,
            targeted_claims: None,
            frame_budget: FrameBudget::new(
                DEFAULT_MAX_CAPTURES_PER_FRAME,
                DEFAULT_MAX_DIRTY_BYTES_PER_FRAME,
            ),
            frame_budget_mode: true,
        }
    }

    fn has_hash_filter(&self) -> bool {
        self.hash_filter.as_ref().is_some_and(|f| !f.is_empty())
    }

    fn reset_rotation(&mut self) {
        self.reserved_counts = Some(HashMap::new());
        self.round = 1;
        self.window_misses = 0;
        self.window_bumped = false;
        self.claim = None;
        self.targeted_claims = None;
    }

    fn sample_count(&self, pipeline_id: u64) -> u32 {
        self.reserved_counts.as_ref().and_then(|c| c.get(&pipeline_id).copied()).unwrap_or(0)
    }

    fn eligible(&self, pipeline_id: u64) -> bool {
        let count = self.sample_count(pipeline_id);
        if self.frame_budget_mode && !self.has_hash_filter() {
            return if self.max_samples_per_pipeline > 0 {
                count < self.max_samples_per_pipeline
            } else {
                count == 0
            };
        }
        count < self.round && (self.max_samples_per_pipeline == 0 || count < self.max_samples_per_pipeline)
    }

    /// Counts a miss; bumps the round (once per window) after a full frame or ROUND_BUMP_MISSES with nothing eligible drawn.
    fn note_ineligible(&mut self) -> bool {
        self.window_misses = self.window_misses.saturating_add(1);
        let frame_passed = frame_now() >= self.open_frame.saturating_add(ROUND_BUMP_FRAMES);
        if self.window_bumped || !(frame_passed || self.window_misses >= ROUND_BUMP_MISSES) {
            return false;
        }
        self.bump_round();
        self.window_bumped = true;
        true
    }

    fn bump_round(&mut self) {
        self.round = self.round.saturating_add(1);
        self.window_misses = 0;
    }

    fn open_window(&mut self) {
        self.window_misses = 0;
        self.window_bumped = false;
        self.open_frame = frame_now();
        CAPTURE_WINDOW_OPEN.store(true, Ordering::Release);
    }

    fn matches_filter<'a>(&self, name: &str, stage_hashes: impl IntoIterator<Item = &'a str>) -> bool {
        let Some(filter) = self.hash_filter.as_ref() else {
            return true;
        };
        if filter.is_empty() {
            return true;
        }
        let name_lower = name.to_ascii_lowercase();
        if filter.contains(&name_lower) {
            return true;
        }
        for hash in stage_hashes {
            let lower = hash.to_ascii_lowercase();
            if filter.contains(&lower) || filter.iter().any(|tok| lower.starts_with(tok.as_str())) {
                return true;
            }
        }
        false
    }
}

fn invalidate_global_blob_cache() {
    BLOB_CACHE_EPOCH.fetch_add(1, Ordering::AcqRel);
    // Must use `host_if_initialized()` because `on_session_change` can run synchronously inside
    // `Host::create_with_backend` -> `install_recorder_hook`, while `HOST` `OnceLock` is mid-init.
    if let Some(host) = super::host_if_initialized() {
        host.micro_capture.blob_cache().clear();
    }
}

pub(crate) fn on_session_change(next: &InputCaptureState) {
    let new_session_id = {
        let mut state = SESSION_STATE.lock().unwrap_or_else(|e| e.into_inner());
        if next.generation <= state.applied_gen {
            return;
        }
        state.applied_gen = next.generation;
        match (next.session_id, next.config.as_ref()) {
            (id, Some(cfg)) if id != 0 && cfg.enabled => {
                let fresh = state.session_id != id;
                if fresh {
                    state.reset_rotation();
                }
                let pair_mode = !cfg.pair_selection.trim().is_empty();
                if fresh && pair_mode && !pairs::start(id, &cfg.pair_selection) {
                    deactivate_session(&mut state);
                    return;
                }
                if state.blob_dir != next.blob_dir {
                    state.blob_dir = next.blob_dir.clone();
                    invalidate_global_blob_cache();
                }
                state.session_id = id;
                state.max_samples_per_pipeline = cfg.max_samples_per_pipeline;
                let filter = pass_cap::resolve_session_hash_filter(
                    &cfg.hash_filter,
                    std::env::var(pass_cap::MICRO_CAPTURE_HASH_ENV).ok().as_deref(),
                    std::env::var(pass_cap::CAPTURE_HASH_ENV).ok().as_deref(),
                );
                let has_hash_filter = !filter.is_empty();
                if pair_mode && has_hash_filter {
                    tracing::warn!("pair capture: the shader hash filter is not used, the pair selection decides");
                }
                let env_cap = pass_cap::parse_max_pass_mib_env();
                let max_pass_bytes =
                    pass_cap::effective_pass_cap(cfg.max_pass_bytes, env_cap, has_hash_filter || pair_mode);
                state.max_pass_bytes = max_pass_bytes;
                state.uncapped_override = max_pass_bytes > MAX_PASS_CAPTURE_BYTES;
                let use_legacy_pacer = std::env::var("VSV_MCAP_PACE_MS")
                    .ok()
                    .is_some_and(|s| !s.trim().is_empty())
                    || {
                        #[cfg(test)]
                        {
                            legacy_pacer_for_test()
                        }
                        #[cfg(not(test))]
                        {
                            false
                        }
                    };
                let frame_budget_mode = !use_legacy_pacer;
                state.frame_budget_mode = frame_budget_mode;
                if fresh {
                    state.frame_budget = FrameBudget::from_env();
                    BUDGET_SPENT_FRAME.store(u64::MAX, Ordering::Release);
                }
                state.hash_filter = Some(if pair_mode { HashSet::new() } else { filter });
                let has_hash_filter = has_hash_filter && !pair_mode;
                if fresh && use_legacy_pacer && !start_pacer(id) {
                    deactivate_session(&mut state);
                    0
                } else {
                    FRAME_BUDGET_MODE.store(frame_budget_mode, Ordering::Release);
                    TARGETED_FILTER_ACTIVE.store(has_hash_filter, Ordering::Release);
                    ACTIVE_SESSION_ID.store(id, Ordering::Release);
                    MICRO_CAPTURE_ACTIVE.store(true, Ordering::Release);
                    if fresh {
                        state.open_window();
                    }
                    id
                }
            }
            _ => {
                deactivate_session(&mut state);
                0
            }
        }
    };
    pairs::announce();
    if let Some(host) = super::host_if_initialized() {
        host.sync_probe_session(new_session_id);
        if !pairs::active() {
            host.micro_capture.pair_book.clear();
        }
    }
}

fn deactivate_session(state: &mut SessionState) {
    pairs::stop();
    MICRO_CAPTURE_ACTIVE.store(false, Ordering::Release);
    CAPTURE_WINDOW_OPEN.store(false, Ordering::Release);
    TARGETED_FILTER_ACTIVE.store(false, Ordering::Release);
    FRAME_BUDGET_MODE.store(true, Ordering::Release);
    BUDGET_SPENT_FRAME.store(u64::MAX, Ordering::Release);
    ACTIVE_SESSION_ID.store(0, Ordering::Release);
    state.session_id = 0;
    state.frame_budget_mode = true;
    state.frame_budget = FrameBudget::new(
        DEFAULT_MAX_CAPTURES_PER_FRAME,
        DEFAULT_MAX_DIRTY_BYTES_PER_FRAME,
    );
    state.max_pass_bytes = MAX_PASS_CAPTURE_BYTES;
    state.uncapped_override = false;
    if state.blob_dir.take().is_some() {
        invalidate_global_blob_cache();
    }
    state.reset_rotation();
    state.reserved_counts = None;
    state.hash_filter = None;
    stop_pacer();
}

/// `VSV_MCAP_PACE_MS` as the pacer's interval (at least 1 ms), else [`PACE_INTERVAL`].
pub(crate) fn parse_pace_interval_ms(raw: Option<&str>) -> Duration {
    raw.and_then(|r| r.trim().parse::<u64>().ok())
        .map_or(PACE_INTERVAL, |ms| Duration::from_millis(ms.max(1)))
}

fn pace_interval() -> Duration {
    #[cfg(test)]
    return TEST_PACE_INTERVAL;
    #[cfg(not(test))]
    parse_pace_interval_ms(std::env::var("VSV_MCAP_PACE_MS").ok().as_deref())
}

fn start_pacer(session_id: u64) -> bool {
    let epoch = PACER_EPOCH.fetch_add(1, Ordering::AcqRel) + 1;
    retire_pacer_handle();
    let spawned = spawn_pacer_thread(move || pacer_loop(epoch, session_id));
    match spawned {
        Ok(handle) => {
            #[cfg(test)]
            PACER_LIVE.fetch_add(1, Ordering::AcqRel);
            *PACER.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
            true
        }
        Err(err) => {
            tracing::warn!(%err, session_id, "micro-capture: pacer thread spawn failed, pipeline-input capture stays off for this session");
            false
        }
    }
}

fn spawn_pacer_thread(body: impl FnOnce() + Send + 'static) -> std::io::Result<JoinHandle<()>> {
    #[cfg(test)]
    if FAIL_PACER_SPAWN.swap(false, Ordering::AcqRel) {
        return Err(std::io::Error::other("injected pacer spawn failure"));
    }
    std::thread::Builder::new().name("vesuvite-mcap-pacer".to_owned()).spawn(body)
}

fn stop_pacer() {
    PACER_EPOCH.fetch_add(1, Ordering::AcqRel);
    retire_pacer_handle();
}

fn retire_pacer_handle() {
    let Some(handle) = PACER.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    handle.thread().unpark();
    #[cfg(test)]
    STOPPED_PACERS.lock().unwrap_or_else(|e| e.into_inner()).push(handle);
}

fn pacer_loop(epoch: u64, session_id: u64) {
    #[cfg(test)]
    let _live = PacerLiveGuard;
    loop {
        let deadline = Instant::now() + pace_interval();
        loop {
            if PACER_EPOCH.load(Ordering::Acquire) != epoch {
                return;
            }
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            std::thread::park_timeout(deadline - now);
        }
        if PACER_EPOCH.load(Ordering::Acquire) != epoch || !pacer_tick(session_id) {
            return;
        }
    }
}

#[cfg(test)]
struct PacerLiveGuard;

#[cfg(test)]
impl Drop for PacerLiveGuard {
    fn drop(&mut self) {
        PACER_LIVE.fetch_sub(1, Ordering::AcqRel);
    }
}

fn pacer_tick(session_id: u64) -> bool {
    let mut state = SESSION_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if state.session_id != session_id || !MICRO_CAPTURE_ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    if CAPTURE_WINDOW_OPEN.load(Ordering::Acquire) {
        if state.window_misses > 0 {
            state.bump_round();
        }
        state.open_window();
    } else if state.claim.is_none_or(|c| c.recorded) {
        state.open_window();
    }
    true
}

fn mark_claim_recorded(session_id: u64, op_token: u64, gpu_copies: bool) {
    let mut state = SESSION_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(claim) = state.claim.as_mut()
        && claim.session_id == session_id
        && claim.op_token == op_token
    {
        claim.recorded = true;
        claim.gpu_copies = gpu_copies;
        return;
    }
    if let Some(claims) = state.targeted_claims.as_mut()
        && let Some(claim) = claims.get_mut(&op_token)
        && claim.session_id == session_id
    {
        claim.recorded = true;
        claim.gpu_copies = gpu_copies;
    }
}

/// Ends `op_token`'s window claim: one that never recorded copies re-opens the window, a recorded one is spent until the next tick.
fn settle_claim(op_token: u64) {
    settle_claim_with(op_token, false);
}

/// A refused draw re-arms the window unless its capture already recorded GPU copies into the list.
fn settle_claim_with(op_token: u64, draw_refused: bool) {
    let mut state = SESSION_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(claims) = state.targeted_claims.as_mut()
        && let Some(claim) = claims.remove(&op_token)
        && claim.session_id == state.session_id
    {
        return;
    }
    let Some(claim) = state.claim else { return };
    if claim.op_token != op_token || claim.session_id != state.session_id {
        return;
    }
    state.claim = None;
    let spent = claim.recorded && !(draw_refused && !claim.gpu_copies);
    if !spent && MICRO_CAPTURE_ACTIVE.load(Ordering::Acquire) {
        state.open_window();
    }
}

fn release_quota_slot_for(session_id: u64, pipeline_id: u64) {
    if session_id == 0 {
        return;
    }
    let mut state = SESSION_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if state.session_id != session_id {
        return;
    }
    if let Some(counts) = state.reserved_counts.as_mut()
        && let Some(slot) = counts.get_mut(&pipeline_id)
    {
        if *slot <= 1 {
            counts.remove(&pipeline_id);
        } else {
            *slot -= 1;
        }
    }
}

#[cfg(test)]
pub(crate) fn reserved_quota_for_test(pipeline_id: u64) -> u32 {
    SESSION_STATE.lock().unwrap_or_else(|e| e.into_inner()).sample_count(pipeline_id)
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct BindCaptureContext {
    pub(crate) pair: Option<pairs::PairTicket>,
    pub(crate) op_token: u64,
    pub(crate) session_id: u64,
    pub(crate) pipeline_id: u64,
    pub(crate) pipeline_name: String,
}

#[derive(Clone, Debug)]
pub(crate) struct ObservedStageSnapshot {
    pub(crate) stage: v1::ShaderStageKind,
    pub(crate) shader_hash: String,
}

#[derive(Clone, Debug)]
pub(crate) struct ObservedBufferBinding {
    pub(crate) stage: v1::ShaderStageKind,
    pub(crate) source: v1::BindingSourceKind,
    pub(crate) root_slot: u32,
    pub(crate) table_slot_offset: u32,
    pub(crate) writable_uav: bool,
    pub(crate) title_gpu_va: u64,
    pub(crate) buffer: BufferId,
    pub(crate) byte_offset: u64,
    pub(crate) byte_len: u64,
    pub(crate) dxgi_format: u32,
    pub(crate) alias_barrier_needed: bool,
    pub(crate) vb_stride: u32,
    pub(crate) buffer_shift: u32,
    pub(crate) buffer_stride: u32,
}

#[derive(Clone)]
pub(crate) struct ObservedTextureBinding {
    pub(crate) stage: v1::ShaderStageKind,
    pub(crate) source: v1::BindingSourceKind,
    pub(crate) root_slot: u32,
    pub(crate) table_slot_offset: u32,
    pub(crate) writable_uav: bool,
    pub(crate) title_gpu_va: u64,
    pub(crate) texture: CapturedTexture,
    pub(crate) first_mip: u32,
    pub(crate) mip_count: u32,
    pub(crate) first_slice: u32,
    pub(crate) slice_count: u32,
    pub(crate) plane: u32,
    pub(crate) metadata_only: bool,
    pub(crate) view_dxgi_format: u32,
    /// D3D12 component mapping of a sampled view, 0 elsewhere.
    pub(crate) component_mapping: u32,
}

/// The host image a texture binding reads: a title texture's host copy, or a texture-event registry texture.
#[derive(Clone)]
pub(crate) enum CapturedTexture {
    Host(Arc<crate::resource::HostTexture>),
    Event { hosted: Arc<crate::texevents::Hosted>, image: ImageId },
}

impl CapturedTexture {
    pub(crate) fn image(&self) -> ImageId {
        match self {
            Self::Host(tex) => tex.image,
            Self::Event { image, .. } => *image,
        }
    }

    pub(crate) fn image_shape(&self, desc: &vesuvite_gpu_abi::ResourceDesc) -> vesuvite_gpu_abi::ImageShape {
        match self {
            Self::Host(tex) => tex.image_shape(),
            Self::Event { .. } => vesuvite_gpu_abi::ImageShape::of(desc, false),
        }
    }

    fn retain_on(&self, list: &HostList) {
        match self {
            Self::Host(tex) => list.retain_arc(tex),
            Self::Event { hosted, .. } => list.retain_arc(hosted),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ObservedSamplerBinding {
    pub(crate) stage: v1::ShaderStageKind,
    pub(crate) source: v1::BindingSourceKind,
    pub(crate) root_slot: u32,
    pub(crate) table_slot_offset: u32,
    pub(crate) sampler_words: Vec<u32>,
}

#[derive(Clone, Debug)]
pub(crate) struct UnsupportedBindingEntry {
    pub(crate) stage: v1::ShaderStageKind,
    pub(crate) source: v1::BindingSourceKind,
    pub(crate) root_slot: u32,
    pub(crate) table_slot_offset: u32,
    pub(crate) reason: v1::UnsupportedBindingReason,
    pub(crate) title_gpu_va: u64,
    pub(crate) requested_bytes: u64,
    pub(crate) dxgi_format: u32,
    pub(crate) sample_count: u32,
    pub(crate) detail: String,
}

#[cfg(test)]
impl UnsupportedBindingEntry {
    /// Content of a capture that copies nothing on the card.
    pub(crate) fn for_test() -> Self {
        Self {
            stage: v1::ShaderStageKind::Compute,
            source: v1::BindingSourceKind::TableSrv,
            root_slot: 0,
            table_slot_offset: 0,
            reason: v1::UnsupportedBindingReason::UnresolvedBacking,
            title_gpu_va: 0,
            requested_bytes: 0,
            dxgi_format: 0,
            sample_count: 0,
            detail: "for_test".to_owned(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct ObservedBindPlan {
    pub(crate) op_token: u64,
    pub(crate) session_id: u64,
    pub(crate) pipeline_id: u64,
    pub(crate) pipeline_name: String,
    pub(crate) stages: Vec<ObservedStageSnapshot>,
    pub(crate) buffers: Vec<ObservedBufferBinding>,
    pub(crate) textures: Vec<ObservedTextureBinding>,
    pub(crate) samplers: Vec<ObservedSamplerBinding>,
    pub(crate) unsupported: Vec<UnsupportedBindingEntry>,
    pub(crate) depth_bounds: Option<(f32, f32)>,
    pub(crate) raster_area: Option<v1::RasterAreaSnapshot>,
    pub(crate) pair: Option<pairs::PairTicket>,
    /// Of a bind on records: what the title set, which stands for the stages' user data.
    pub(crate) records: Option<v1::RecordsBindSnapshot>,
}

#[allow(dead_code)]
impl ObservedBindPlan {
    pub(crate) fn from_context(ctx: BindCaptureContext) -> Self {
        Self {
            op_token: ctx.op_token,
            session_id: ctx.session_id,
            pipeline_id: ctx.pipeline_id,
            pipeline_name: ctx.pipeline_name,
            stages: Vec::new(),
            buffers: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            unsupported: Vec::new(),
            depth_bounds: None,
            raster_area: None,
            pair: ctx.pair,
            records: None,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DispatchCaptureMeta {
    pub(crate) dispatch_kind: v1::DispatchKind,
    pub(crate) dispatch_args: Vec<u32>,
    pub(crate) topology: u32,
    pub(crate) quad_bits: u32,
    pub(crate) stencil_ref: u32,
    pub(crate) blend_constants: Vec<f32>,
    pub(crate) pso_state_hash: u64,
    pub(crate) graphics_state: Option<v1::GraphicsPipelineStateSnapshot>,
}

struct ActiveOp {
    op_token: u64,
    session_id: u64,
    list_id: u64,
    cmd: CmdListHandle,
    armed_for_bind: bool,
    claimed: bool,
    captured_plan: Option<ObservedBindPlan>,
    probe_ctx: Option<ProbeBindContext>,
    probe_guard: Option<(u64, u64, Weak<MicroCaptureHub>)>,
    pair: PairState,
}

/// Where one draw stands in a pair capture.
#[derive(Default)]
enum PairState {
    #[default]
    Unasked,
    NotWanted,
    Ticket(pairs::PairTicket),
    /// The command list owns the copies or the probe, so it reports the outcome.
    InFlight(pairs::PairTicket),
}

impl PairState {
    fn ticket(&self) -> Option<&pairs::PairTicket> {
        match self {
            Self::Ticket(t) | Self::InFlight(t) => Some(t),
            Self::Unasked | Self::NotWanted => None,
        }
    }

    fn hand_over(&mut self) {
        if let Self::Ticket(t) = std::mem::take(self) {
            *self = Self::InFlight(t);
        }
    }
}

#[must_use]
pub(crate) struct MicroCaptureOpScope {
    op_token: u64,
    _not_send_sync: PhantomData<*const ()>,
}

#[allow(dead_code)]
impl MicroCaptureOpScope {
    pub(crate) fn op_token(&self) -> u64 {
        self.op_token
    }

    pub(crate) fn disarm_after_first_part(&mut self) {
        ACTIVE_OP_STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            if let Some(op) = stack.iter_mut().rev().find(|op| op.op_token == self.op_token) {
                op.armed_for_bind = false;
                op.captured_plan = None;
            }
        });
    }

    pub(crate) fn take_captured_plan(&mut self) -> Option<ObservedBindPlan> {
        ACTIVE_OP_STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            stack
                .iter_mut()
                .rev()
                .find(|op| op.op_token == self.op_token)
                .and_then(|op| op.captured_plan.take())
        })
    }

    pub(crate) fn clear_captured_plan(&mut self) {
        ACTIVE_OP_STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            if let Some(op) = stack.iter_mut().rev().find(|op| op.op_token == self.op_token) {
                op.captured_plan = None;
            }
        });
    }

    pub(crate) fn take_probe_context(&mut self) -> Option<ProbeBindContext> {
        ACTIVE_OP_STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            stack
                .iter_mut()
                .rev()
                .find(|op| op.op_token == self.op_token)
                .and_then(|op| op.probe_ctx.take())
        })
    }

    pub(crate) fn has_probe_context(&self) -> bool {
        ACTIVE_OP_STACK.with(|stack| {
            let stack = stack.borrow();
            stack
                .iter()
                .rev()
                .find(|op| op.op_token == self.op_token)
                .is_some_and(|op| op.probe_ctx.is_some())
        })
    }

    pub(crate) fn mark_probe_committed(&mut self) {
        ACTIVE_OP_STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            if let Some(op) = stack.iter_mut().rev().find(|op| op.op_token == self.op_token) {
                op.probe_guard = None;
                if op.pair.ticket().is_some_and(|t| t.learn) {
                    op.pair.hand_over();
                }
            }
        });
    }
}

impl Drop for MicroCaptureOpScope {
    fn drop(&mut self) {
        let (claimed, uncommitted_probe, unused_ticket) = ACTIVE_OP_STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            let removed = if stack.last().is_some_and(|op| op.op_token == self.op_token) {
                stack.pop()
            } else {
                stack
                    .iter()
                    .rposition(|op| op.op_token == self.op_token)
                    .map(|pos| stack.remove(pos))
            };
            ACTIVE_OP_DEPTH.with(|depth| depth.set(stack.len()));
            match removed {
                Some(op) => (op.claimed, op.probe_guard, matches!(op.pair, PairState::Ticket(_))),
                None => (false, None, false),
            }
        });
        if unused_ticket {
            pairs::fail(self.op_token, pairs::Reason::NotCopied);
        }
        if let Some((op_token, pipeline_id, hub)) = uncommitted_probe {
            if let Some(hub) = hub.upgrade() {
                hub.cancel_probe(op_token, pipeline_id);
            } else {
                cancel_probe(op_token, pipeline_id);
            }
        }
        if claimed {
            settle_claim(self.op_token);
        }
    }
}

#[inline(always)]
pub(crate) fn begin_op_scope_if_window_open(
    list_id: u64,
    cmd: CmdListHandle,
) -> Option<MicroCaptureOpScope> {
    // A shader capture's copies and barriers would stand in the recorded order.
    (capture_window_open() && !crate::frameorder::on()).then(|| begin_op_scope(list_id, cmd))
}

#[allow(dead_code)]
pub(crate) fn begin_op_scope(list_id: u64, cmd: CmdListHandle) -> MicroCaptureOpScope {
    let op_token = next_op_token();
    let session_id = ACTIVE_SESSION_ID.load(Ordering::Acquire);
    ACTIVE_OP_STACK.with(|stack| {
        let mut stack = stack.borrow_mut();
        stack.push(ActiveOp {
            op_token,
            session_id,
            list_id,
            cmd,
            armed_for_bind: session_id != 0,
            claimed: false,
            captured_plan: None,
            probe_ctx: None,
            probe_guard: None,
            pair: PairState::Unasked,
        });
        ACTIVE_OP_DEPTH.with(|depth| depth.set(stack.len()));
    });
    MicroCaptureOpScope { op_token, _not_send_sync: PhantomData }
}

/// Asks once per draw whether a pair capture wants it; `draw` describes a draw whose shaders match.
pub(crate) fn claim_pair_draw(list_id: u64, cmd: CmdListHandle, draw: impl FnOnce(u64) -> Option<pairs::DrawSeen>) -> bool {
    let op_token = ACTIVE_OP_STACK.with(|stack| {
        let stack = stack.borrow();
        let top = stack.last()?;
        (top.list_id == list_id && top.cmd == cmd && top.session_id != 0).then_some((top.op_token, matches!(top.pair, PairState::Unasked), top.pair.ticket().is_some()))
    });
    let Some((op_token, unasked, has_ticket)) = op_token else { return false };
    if !unasked {
        return has_ticket;
    }
    let ticket = draw(frame_now()).and_then(|d| pairs::on_draw(d, op_token));
    let wanted = ticket.is_some();
    ACTIVE_OP_STACK.with(|stack| {
        if let Some(top) = stack.borrow_mut().last_mut().filter(|op| op.op_token == op_token) {
            top.pair = ticket.map_or(PairState::NotWanted, PairState::Ticket);
        }
    });
    wanted
}

/// The ticket of the draw being recorded into `cmd`, with its operation.
/// The session that wants the operation under way on `list_id` recorded, by what it asks of programs and counts; whether it can be is another matter.
pub(crate) fn session_that_wants(list_id: u64, cmd: CmdListHandle, pipeline: &crate::pipeline::host::HostPipeline) -> Option<u64> {
    let (_, session_id) = armed_top_op(list_id, cmd)?;
    session_eligible_for_probe(session_id, pipeline.id.raw(), &pipeline.name, pipeline.stages.iter().map(|s| s.shader.hash.as_str())).then_some(session_id)
}

/// Whether the operation under way, whose program reads records, is one of a pair and not of a list of draws: then that is said among the pair's reasons, and nothing may be recorded. Expects: the pair capture was asked whether it wants the draw (`State::wants_pair_capture`), as it has no reasons before.
pub(crate) fn refuse_pair_on_records(list_id: u64, cmd: CmdListHandle) -> bool {
    let of_a_pair = active_pair_ticket(list_id, cmd).filter(|(_, ticket)| ticket.role != vesuvite_perf_format::v1::PairRole::Unspecified);
    if let Some((op_token, _)) = &of_a_pair {
        pairs::fail(*op_token, pairs::Reason::OnRecords);
    }
    of_a_pair.is_some()
}

/// The operation under way will not be recorded, for `why`: said among the reasons of the pair or the list it is wanted by, if it is.
pub(crate) fn fail_wanted_draw(list_id: u64, cmd: CmdListHandle, why: pairs::Reason) {
    if let Some((op_token, _)) = active_pair_ticket(list_id, cmd) {
        pairs::fail(op_token, why);
    }
}

/// [`MicroCaptureHub::probe_given_up`] of the host's.
pub(crate) fn probe_given_up(session_id: u64, pipeline_id: u64) -> bool {
    super::host().is_some_and(|host| host.micro_capture.probe_given_up(session_id, pipeline_id))
}

pub(crate) fn active_pair_ticket(list_id: u64, cmd: CmdListHandle) -> Option<(u64, pairs::PairTicket)> {
    ACTIVE_OP_STACK.with(|stack| {
        let stack = stack.borrow();
        let top = stack.last().filter(|op| op.list_id == list_id && op.cmd == cmd)?;
        Some((top.op_token, top.pair.ticket()?.clone()))
    })
}

/// Whether the draw being recorded into `cmd` is only asked whether it does anything.
pub(crate) fn only_peeks(list_id: u64, cmd: CmdListHandle) -> bool {
    active_pair_ticket(list_id, cmd).is_some_and(|(_, t)| t.peek)
}

fn hand_over_pair(op_token: u64) {
    ACTIVE_OP_STACK.with(|stack| {
        if let Some(op) = stack.borrow_mut().iter_mut().rev().find(|op| op.op_token == op_token) {
            op.pair.hand_over();
        }
    });
}

pub(super) enum ProbeActiveOpState {
    Existing(ProbeBindContext),
    Armed { op_token: u64, session_id: u64 },
    Unavailable,
}

pub(super) fn probe_active_op_state(
    list_id: u64,
    cmd: CmdListHandle,
    pipeline_id: u64,
) -> ProbeActiveOpState {
    ACTIVE_OP_STACK.with(|stack| {
        let stack = stack.borrow();
        let Some(top) = stack.last() else {
            return ProbeActiveOpState::Unavailable;
        };
        if top.list_id != list_id || top.cmd != cmd {
            return ProbeActiveOpState::Unavailable;
        }
        if let Some(existing) = top.probe_ctx.as_ref() {
            return if existing.pipeline_id == pipeline_id {
                ProbeActiveOpState::Existing(existing.clone())
            } else {
                ProbeActiveOpState::Unavailable
            };
        }
        if top.armed_for_bind && !top.claimed && top.session_id != 0 {
            ProbeActiveOpState::Armed { op_token: top.op_token, session_id: top.session_id }
        } else {
            ProbeActiveOpState::Unavailable
        }
    })
}

pub(super) fn install_active_op_probe_ctx(
    op_token: u64,
    ctx: ProbeBindContext,
    hub: Weak<MicroCaptureHub>,
    disarm_bind_capture: bool,
) -> bool {
    ACTIVE_OP_STACK.with(|stack| {
        let mut stack = stack.borrow_mut();
        let Some(op) = stack.iter_mut().rev().find(|op| op.op_token == op_token) else {
            return false;
        };
        if disarm_bind_capture {
            op.armed_for_bind = false;
        }
        op.probe_guard = Some((op_token, ctx.pipeline_id, hub));
        op.probe_ctx = Some(ctx);
        true
    })
}

pub(crate) fn cancel_active_op_probe(op_token: u64) {
    let guard = ACTIVE_OP_STACK.with(|stack| {
        let mut stack = stack.borrow_mut();
        let op = stack.iter_mut().rev().find(|op| op.op_token == op_token)?;
        op.probe_ctx = None;
        op.probe_guard.take()
    });
    if let Some((tok, pipeline_id, hub)) = guard {
        if let Some(hub) = hub.upgrade() {
            hub.cancel_probe(tok, pipeline_id);
        } else {
            cancel_probe(tok, pipeline_id);
        }
    }
}

pub(super) fn session_eligible_for_probe<'a>(
    session_id: u64,
    pipeline_id: u64,
    pipeline_name: &str,
    stage_hashes: impl IntoIterator<Item = &'a str>,
) -> bool {
    let mut state = SESSION_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if state.session_id != session_id || !MICRO_CAPTURE_ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    if pairs::active() {
        return true;
    }
    if !state.matches_filter(pipeline_name, stage_hashes) {
        return false;
    }
    if state.has_hash_filter() {
        return state.max_samples_per_pipeline == 0
            || state.sample_count(pipeline_id) < state.max_samples_per_pipeline;
    }
    if state.frame_budget_mode {
        return state.frame_budget.can_capture_more(frame_now()) && state.eligible(pipeline_id);
    }
    CAPTURE_WINDOW_OPEN.load(Ordering::Acquire) && state.eligible(pipeline_id)
}

#[allow(dead_code)]
pub(crate) fn wants_bind_capture(
    list_id: u64,
    cmd: CmdListHandle,
    pipeline: &crate::pipeline::host::HostPipeline,
) -> Option<BindCaptureContext> {
    if !capture_window_open() || pipeline.stages.is_empty() {
        return None;
    }
    armed_top_op(list_id, cmd)?;
    let hashes = pipeline.stages.iter().map(|s| s.shader.hash.as_str());
    claim_bind_window(list_id, cmd, pipeline.id.raw(), &pipeline.name, hashes)
}

/// The open-window slow path of [`wants_bind_capture`]: rotation eligibility, then the one CAS that claims the window for the armed top op.
pub(crate) fn claim_bind_window<'a>(
    list_id: u64,
    cmd: CmdListHandle,
    pipeline_id: u64,
    pipeline_name: &str,
    stage_hashes: impl IntoIterator<Item = &'a str>,
) -> Option<BindCaptureContext> {
    if !capture_window_open() {
        return None;
    }
    let (op_token, session_id) = armed_top_op(list_id, cmd)?;
    let pair = if pairs::active() { Some(active_pair_ticket(list_id, cmd).filter(|(_, t)| !t.learn)?.1) } else { None };
    try_claim_window(op_token, session_id, pipeline_id, pipeline_name, stage_hashes)?;
    ACTIVE_OP_STACK.with(|stack| {
        if let Some(top) = stack.borrow_mut().last_mut().filter(|op| op.op_token == op_token) {
            top.claimed = true;
        }
    });
    Some(BindCaptureContext {
        pair,
        op_token,
        session_id,
        pipeline_id,
        pipeline_name: pipeline_name.to_owned(),
    })
}

fn armed_top_op(list_id: u64, cmd: CmdListHandle) -> Option<(u64, u64)> {
    ACTIVE_OP_STACK.with(|stack| {
        let stack = stack.borrow();
        let top = stack.last()?;
        (top.list_id == list_id && top.cmd == cmd && top.armed_for_bind && top.session_id != 0)
            .then_some((top.op_token, top.session_id))
    })
}

fn try_claim_window<'a>(
    op_token: u64,
    session_id: u64,
    pipeline_id: u64,
    pipeline_name: &str,
    stage_hashes: impl IntoIterator<Item = &'a str>,
) -> Option<()> {
    #[cfg(test)]
    BIND_SLOW_PATH_ENTRIES.fetch_add(1, Ordering::Relaxed);
    let mut state = SESSION_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if state.session_id != session_id {
        return None;
    }
    if pairs::active() {
        state
            .targeted_claims
            .get_or_insert_with(HashMap::new)
            .insert(op_token, WindowClaim { session_id, op_token, recorded: false, gpu_copies: false });
        return Some(());
    }
    if state.has_hash_filter() {
        if !state.matches_filter(pipeline_name, stage_hashes) {
            return None;
        }
        let count = state.sample_count(pipeline_id);
        if state.max_samples_per_pipeline > 0 && count >= state.max_samples_per_pipeline {
            tracing::warn!(
                pipeline_id,
                pipeline_name,
                count,
                max = state.max_samples_per_pipeline,
                "micro_capture: targeted hash skipped (max_samples_per_pipeline reached)"
            );
            return None;
        }
        state
            .targeted_claims
            .get_or_insert_with(HashMap::new)
            .insert(op_token, WindowClaim { session_id, op_token, recorded: false, gpu_copies: false });
        return Some(());
    }
    if state.frame_budget_mode {
        let now = frame_now();
        if !state.frame_budget.can_capture_more(now) {
            BUDGET_SPENT_FRAME.store(now, Ordering::Release);
            return None;
        }
        if !state.matches_filter(pipeline_name, stage_hashes) || !state.eligible(pipeline_id) {
            return None;
        }
        state
            .targeted_claims
            .get_or_insert_with(HashMap::new)
            .insert(op_token, WindowClaim { session_id, op_token, recorded: false, gpu_copies: false });
        return Some(());
    }
    if !CAPTURE_WINDOW_OPEN.load(Ordering::Acquire)
        || !state.matches_filter(pipeline_name, stage_hashes)
    {
        return None;
    }
    if !state.eligible(pipeline_id) && !(state.note_ineligible() && state.eligible(pipeline_id)) {
        return None;
    }
    CAPTURE_WINDOW_OPEN
        .compare_exchange(true, false, Ordering::AcqRel, Ordering::Relaxed)
        .ok()?;
    state.claim = Some(WindowClaim { session_id, op_token, recorded: false, gpu_copies: false });
    Some(())
}

#[allow(dead_code)]
pub(crate) fn store_observed_bind_plan(op_token: u64, plan: ObservedBindPlan) {
    ACTIVE_OP_STACK.with(|stack| {
        let mut stack = stack.borrow_mut();
        if let Some(op) = stack.iter_mut().rev().find(|op| op.op_token == op_token) {
            op.captured_plan = Some(plan);
        }
    });
}

#[allow(dead_code)]
pub(crate) fn clear_observed_bind_plan(op_token: u64) {
    ACTIVE_OP_STACK.with(|stack| {
        let mut stack = stack.borrow_mut();
        if let Some(op) = stack.iter_mut().rev().find(|op| op.op_token == op_token) {
            op.captured_plan = None;
        }
    });
}

#[allow(dead_code)]
pub(crate) fn cancel_op_on_draw_refusal(list: &HostList, op_token: u64) {
    list.cancel_micro_capture_for_op(op_token);
    settle_claim_with(op_token, true);
}

pub(crate) const IDLE_STAGING_MAX: usize = 2;
pub(crate) const MIN_STAGING_CLASS_BYTES: u64 = 256 * 1024;
pub(crate) const MAX_STAGING_CLASS_BYTES: u64 = 128 * 1024 * 1024;
pub(crate) const PUBLISH_QUEUE_DEPTH: usize = 4;

fn staging_alloc_bytes(size_bytes: u64) -> Option<u64> {
    if size_bytes <= MAX_STAGING_CLASS_BYTES {
        Some(size_bytes.max(MIN_STAGING_CLASS_BYTES).next_power_of_two())
    } else {
        size_bytes.checked_next_multiple_of(512)
    }
}

fn is_staging_size_class(bytes: u64) -> bool {
    (MIN_STAGING_CLASS_BYTES..=MAX_STAGING_CLASS_BYTES).contains(&bytes) && bytes.is_power_of_two()
}

pub(crate) struct StagingPool {
    cap_bytes: u64,
    live_bytes: AtomicU64,
    idle_count: AtomicUsize,
    hang_latch: Arc<HangLatch>,
}

impl StagingPool {
    pub(crate) fn new(cap_bytes: u64, hang_latch: Arc<HangLatch>) -> Self {
        Self { cap_bytes, live_bytes: AtomicU64::new(0), idle_count: AtomicUsize::new(0), hang_latch }
    }

    fn device_lost_unlocked(&self, backend: Option<&dyn HostBackend>) -> bool {
        self.hang_latch.lost_latched() || backend.is_some_and(|b| b.device_removed_reason().is_some())
    }

    fn device_lost(&self, ret: &RetirementState, backend: Option<&dyn HostBackend>) -> bool {
        ret.confirmed_device_lost || self.device_lost_unlocked(backend)
    }

    #[cfg(test)]
    pub(crate) fn charged_bytes(&self) -> u64 {
        self.live_bytes.load(Ordering::Acquire)
    }

    fn cas_reserve(&self, bytes: u64) -> bool {
        let mut cur = self.live_bytes.load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_add(bytes) else {
                return false;
            };
            if next > self.cap_bytes {
                return false;
            }
            match self
                .live_bytes
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return true,
                Err(observed) => cur = observed,
            }
        }
    }
}

#[derive(Clone)]
pub(crate) enum LeaseDestroy {
    Backend(&'static dyn HostBackend),
    #[cfg(test)]
    Custom(Arc<dyn Fn(BufferId) + Send + Sync>),
}

impl LeaseDestroy {
    fn backend(&self) -> Option<&'static dyn HostBackend> {
        match self {
            Self::Backend(b) => Some(*b),
            #[cfg(test)]
            Self::Custom(_) => None,
        }
    }

    fn call(&self, buffer: BufferId) {
        match self {
            Self::Backend(b) => b.destroy_buffer(buffer),
            #[cfg(test)]
            Self::Custom(f) => f(buffer),
        }
    }
}

pub(crate) struct IdleStaging {
    buffer: BufferId,
    size_bytes: u64,
    destroy: LeaseDestroy,
}

pub(crate) struct StagingLease {
    buffer: BufferId,
    size_bytes: u64,
    pool: Arc<StagingPool>,
    destroy: LeaseDestroy,
    hub: Option<Weak<MicroCaptureHub>>,
    gpu_handled: AtomicBool,
    pooled: bool,
    recyclable: bool,
    recycle_armed: AtomicBool,
    recycled: AtomicBool,
}

impl StagingLease {
    pub(crate) fn buffer(&self) -> BufferId {
        self.buffer
    }

    pub(crate) fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    pub(crate) fn disarm_gpu_destroy(&self) {
        self.gpu_handled.store(true, Ordering::Release);
    }

    pub(crate) fn arm_recycle(&self) {
        self.recycle_armed.store(self.recyclable, Ordering::Release);
    }

    pub(crate) fn retire_gpu_under_retirement_lock(&self, ret: &mut RetirementState) {
        if self.gpu_handled.swap(true, Ordering::AcqRel) {
            return;
        }
        let recycle = self.recycle_armed.load(Ordering::Acquire)
            && !ret.shutdown_started
            && !ret.shutdown_drained
            && ret.idle.len() < IDLE_STAGING_MAX
            && is_active()
            && !self.pool.device_lost(ret, self.destroy.backend());
        if recycle {
            ret.idle.push(IdleStaging {
                buffer: self.buffer,
                size_bytes: self.size_bytes,
                destroy: self.destroy.clone(),
            });
            self.pool.idle_count.store(ret.idle.len(), Ordering::Release);
            self.recycled.store(true, Ordering::Release);
        } else {
            self.destroy.call(self.buffer);
        }
    }
}

impl Drop for StagingLease {
    fn drop(&mut self) {
        if !self.gpu_handled.load(Ordering::Acquire) {
            match self.hub.as_ref().map(Weak::upgrade) {
                Some(Some(hub)) => {
                    let mut ret = hub.lock_retirement();
                    if ret.shutdown_drained {
                        self.disarm_gpu_destroy();
                    } else {
                        self.retire_gpu_under_retirement_lock(&mut ret);
                    }
                }
                Some(None) => self.disarm_gpu_destroy(),
                None => {
                    self.disarm_gpu_destroy();
                    self.destroy.call(self.buffer);
                }
            }
        }
        if self.pooled && !self.recycled.load(Ordering::Acquire) {
            self.pool.live_bytes.fetch_sub(self.size_bytes, Ordering::AcqRel);
        }
    }
}

pub(crate) struct QuarantinedStaging {
    pub(crate) fence_val: u64,
    pub(crate) line: u8,
    pub(crate) serial: u64,
    pub(crate) copy_fence_value: u64,
    pub(crate) copy_line: u8,
    pub(crate) copy_serial: u64,
    pub(crate) leases: Vec<Arc<StagingLease>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StagingAllocError {
    PoolFull,
    BackendFailed,
}

#[must_use]
pub(crate) struct BackendOpGuard {
    hub: Arc<MicroCaptureHub>,
}

impl Drop for BackendOpGuard {
    fn drop(&mut self) {
        let mut ret = self.hub.lock_retirement();
        debug_assert!(ret.active_backend_ops > 0);
        ret.active_backend_ops = ret.active_backend_ops.saturating_sub(1);
        if ret.active_backend_ops == 0 {
            self.hub.backend_ops_idle.notify_all();
        }
    }
}

#[derive(Default)]
pub(crate) struct RetirementState {
    pub(crate) shutdown_started: bool,
    pub(crate) shutdown_drained: bool,
    pub(crate) confirmed_device_lost: bool,
    pub(crate) active_backend_ops: usize,
    pub(crate) quarantined: Vec<QuarantinedStaging>,
    idle: Vec<IdleStaging>,
}

pub(crate) struct PublishJob {
    op: BackendOpGuard,
    backend: &'static dyn HostBackend,
    submission_id: u64,
    captures: Vec<PendingMicroCapture>,
    leases: Vec<Arc<StagingLease>>,
}

impl PublishJob {
    fn run(self) {
        let PublishJob { op, backend, submission_id, captures, leases } = self;
        #[cfg(test)]
        op.hub.run_publish_hook_for_test();
        if op.hub.device_lost(backend) {
            drain_captures_on_device_loss(backend, &op.hub, submission_id, captures);
        } else {
            complete_and_publish_with_submit(
                backend,
                Some(op.hub.blob_cache()),
                submission_id,
                captures,
                recorder::submit_reserved_pipeline_inputs,
            );
        }
        drop(leases);
        let hub = Arc::clone(&op.hub);
        drop(op);
        hub.note_publish_job_done();
    }

    fn drop_backlogged(self) {
        for cap in &self.captures {
            if !cap.cancelled {
                tracing::warn!(
                    pipeline_id = cap.pipeline_id,
                    pipeline_name = %cap.pipeline_name,
                    targeted = cap.targeted,
                    bindings = cap.sample.bindings.len(),
                    slices = cap.slices.len(),
                    reason = "publish_queue_full",
                    "micro_capture: dropped capture before publish"
                );
                let _ = recorder::record_input_drop_for(cap.session_id, InputDropReason::PublishQueueFull);
            }
        }
    }
}

enum Publisher {
    Idle,
    Running { tx: SyncSender<PublishJob>, handle: JoinHandle<()> },
    Closed,
}

fn publish_worker(rx: Receiver<PublishJob>) {
    while let Ok(job) = rx.recv() {
        job.run();
    }
}

pub(crate) struct MicroCaptureHub {
    staging_pool: Arc<StagingPool>,
    blob_cache: blob_cache::PersistedBlobCache,
    retirement_lock: Mutex<RetirementState>,
    backend_ops_idle: Condvar,
    quarantined_count: AtomicUsize,
    publisher: Mutex<Publisher>,
    spawn_failure_logged: AtomicBool,
    hang_drain: HangDrainState,
    pending_publish: Mutex<usize>,
    publish_idle: Condvar,
    probe: Mutex<probe_state::ProbeManager>,
    pub(crate) pair_book: pairs::PairBook,
    #[cfg(test)]
    test_publish: TestPublish,
}

#[cfg(test)]
struct TestPublish {
    inline: AtomicBool,
    hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

impl Drop for MicroCaptureHub {
    fn drop(&mut self) {
        self.shutdown_publisher();
        let ret = self.lock_retirement();
        if !ret.shutdown_drained {
            self.destroy_probes_on_drop_if_needed();
        }
    }
}

impl MicroCaptureHub {
    pub(crate) fn new(cap_bytes: u64, hang_latch: Arc<HangLatch>) -> Self {
        Self {
            staging_pool: Arc::new(StagingPool::new(cap_bytes, hang_latch)),
            blob_cache: blob_cache::PersistedBlobCache::new(),
            retirement_lock: Mutex::new(RetirementState::default()),
            backend_ops_idle: Condvar::new(),
            quarantined_count: AtomicUsize::new(0),
            publisher: Mutex::new(Publisher::Idle),
            spawn_failure_logged: AtomicBool::new(false),
            hang_drain: HangDrainState::default(),
            pending_publish: Mutex::new(0),
            publish_idle: Condvar::new(),
            probe: Mutex::new(probe_state::ProbeManager::default()),
            pair_book: pairs::PairBook::default(),
            #[cfg(test)]
            test_publish: TestPublish {
                inline: AtomicBool::new(true),
                hook: Mutex::new(None),
            },
        }
    }

    pub(crate) fn try_begin_hang_drain(&self) -> bool {
        self.hang_drain.try_begin()
    }

    pub(crate) fn record_loss_drain(&self, stats: &PublishStats) {
        self.hang_drain.record_loss_drain(stats);
    }

    pub(crate) fn take_loss_drain_totals(&self) -> PublishStats {
        self.hang_drain.take_loss_totals()
    }

    fn note_publish_job_queued(&self) {
        *self.pending_publish.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    }

    fn note_publish_job_done(&self) {
        let mut pending = self.pending_publish.lock().unwrap_or_else(|e| e.into_inner());
        *pending = pending.saturating_sub(1);
        if *pending == 0 {
            self.publish_idle.notify_all();
        }
    }

    pub(crate) fn wait_publish_idle_bounded(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut pending = self.pending_publish.lock().unwrap_or_else(|e| e.into_inner());
        while *pending > 0 {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (next, _) = self
                .publish_idle
                .wait_timeout(pending, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            pending = next;
        }
        true
    }

    pub(crate) fn blob_cache(&self) -> &blob_cache::PersistedBlobCache {
        &self.blob_cache
    }

    pub(crate) fn pool_cap_bytes(&self) -> u64 {
        self.staging_pool.cap_bytes
    }

    #[cfg(test)]
    pub(crate) fn live_staging_bytes(&self) -> u64 {
        let ret = self.lock_retirement();
        let idle: u64 = ret.idle.iter().map(|s| s.size_bytes).sum();
        self.staging_pool.charged_bytes().saturating_sub(idle)
    }

    #[cfg(test)]
    pub(crate) fn charged_staging_bytes(&self) -> u64 {
        self.staging_pool.charged_bytes()
    }

    #[cfg(test)]
    pub(crate) fn idle_staging_buffers(&self) -> Vec<BufferId> {
        self.lock_retirement().idle.iter().map(|s| s.buffer).collect()
    }

    #[cfg(test)]
    pub(crate) fn set_inline_publish_for_test(&self, inline: bool) {
        self.test_publish.inline.store(inline, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn set_publish_hook_for_test(&self, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.test_publish.hook.lock().unwrap_or_else(|e| e.into_inner()) = hook;
    }

    #[cfg(test)]
    fn run_publish_hook_for_test(&self) {
        let hook = self.test_publish.hook.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(hook) = hook {
            hook();
        }
    }

    #[cfg(test)]
    pub(crate) fn wait_publish_idle_for_test(&self) {
        let mut pending = self.pending_publish.lock().unwrap_or_else(|e| e.into_inner());
        while *pending > 0 {
            pending = self.publish_idle.wait(pending).unwrap_or_else(|e| e.into_inner());
        }
    }

    #[cfg(test)]
    pub(crate) fn publisher_closed_for_test(&self) -> bool {
        matches!(*self.publisher.lock().unwrap_or_else(|e| e.into_inner()), Publisher::Closed)
    }

    pub(crate) fn share_backend_op(self: &Arc<Self>, _held: &BackendOpGuard) -> BackendOpGuard {
        let mut ret = self.lock_retirement();
        ret.active_backend_ops += 1;
        BackendOpGuard { hub: Arc::clone(self) }
    }

    pub(crate) fn enqueue_publish(
        &self,
        op: BackendOpGuard,
        backend: &'static dyn HostBackend,
        submission_id: u64,
        captures: Vec<PendingMicroCapture>,
        leases: Vec<Arc<StagingLease>>,
    ) {
        if self.device_lost(backend) {
            drain_captures_on_device_loss(backend, self, submission_id, captures);
            drop(leases);
            return;
        }
        let job = PublishJob { op, backend, submission_id, captures, leases };
        #[cfg(test)]
        {
            if self.test_publish.inline.load(Ordering::Acquire) {
                self.note_publish_job_queued();
                job.run();
                return;
            }
        }
        let mut publisher = self.publisher.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*publisher, Publisher::Idle) {
            let (tx, rx) = sync_channel::<PublishJob>(PUBLISH_QUEUE_DEPTH);
            match std::thread::Builder::new()
                .name("vesuvite-mcap-publish".into())
                .spawn(move || publish_worker(rx))
            {
                Ok(handle) => *publisher = Publisher::Running { tx, handle },
                Err(err) => {
                    drop(publisher);
                    if !self.spawn_failure_logged.swap(true, Ordering::AcqRel) {
                        tracing::warn!(%err, "micro-capture: publish thread spawn failed, completing samples on the reap thread");
                    }
                    self.note_publish_job_queued();
                    job.run();
                    return;
                }
            }
        }
        let Publisher::Running { tx, .. } = &*publisher else {
            drop(publisher);
            drop(job);
            return;
        };
        self.note_publish_job_queued();
        let sent = tx.try_send(job);
        let refused = match sent {
            Ok(()) => return,
            Err(TrySendError::Full(job)) => job,
            Err(TrySendError::Disconnected(job)) => {
                *publisher = Publisher::Idle;
                job
            }
        };
        drop(publisher);
        self.note_publish_job_done();
        refused.drop_backlogged();
    }

    pub(crate) fn shutdown_publisher(&self) {
        self.pair_book.clear();
        let prev = std::mem::replace(
            &mut *self.publisher.lock().unwrap_or_else(|e| e.into_inner()),
            Publisher::Closed,
        );
        if let Publisher::Running { tx, handle } = prev {
            drop(tx);
            if handle.thread().id() != std::thread::current().id() {
                let _ = handle.join();
            }
        }
    }

    pub(crate) fn destroy_idle_staging_locked(&self, ret: &mut RetirementState) {
        for idle in ret.idle.drain(..) {
            idle.destroy.call(idle.buffer);
            self.staging_pool.live_bytes.fetch_sub(idle.size_bytes, Ordering::AcqRel);
        }
        self.staging_pool.idle_count.store(0, Ordering::Release);
    }

    pub(crate) fn device_lost(&self, backend: &dyn HostBackend) -> bool {
        let ret = self.lock_retirement();
        self.staging_pool.device_lost(&ret, Some(backend))
    }

    pub(crate) fn trim_idle_staging(&self, backend: &dyn HostBackend) {
        if self.staging_pool.idle_count.load(Ordering::Acquire) == 0 {
            return;
        }
        let quick = !is_active() || self.staging_pool.device_lost_unlocked(Some(backend));
        let mut ret = self.lock_retirement();
        let trim = quick || ret.confirmed_device_lost;
        if trim && !ret.shutdown_drained {
            self.destroy_idle_staging_locked(&mut ret);
        }
    }

    fn take_idle_staging(&self, bytes: u64) -> Option<IdleStaging> {
        if self.staging_pool.idle_count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut ret = self.lock_retirement();
        let idx = ret
            .idle
            .iter()
            .enumerate()
            .filter(|(_, s)| s.size_bytes >= bytes)
            .min_by_key(|(_, s)| s.size_bytes)
            .map(|(i, _)| i)?;
        let idle = ret.idle.swap_remove(idx);
        self.staging_pool.idle_count.store(ret.idle.len(), Ordering::Release);
        Some(idle)
    }

    fn reserve_evicting_idle(&self, bytes: u64) -> bool {
        if self.staging_pool.cas_reserve(bytes) {
            return true;
        }
        let mut ret = self.lock_retirement();
        if ret.idle.is_empty() {
            return false;
        }
        self.destroy_idle_staging_locked(&mut ret);
        drop(ret);
        self.staging_pool.cas_reserve(bytes)
    }

    fn lease_with_pooled(
        self: &Arc<Self>,
        buffer: BufferId,
        size_bytes: u64,
        destroy: LeaseDestroy,
        recyclable: bool,
        pooled: bool,
    ) -> Arc<StagingLease> {
        Arc::new(StagingLease {
            buffer,
            size_bytes,
            pool: Arc::clone(&self.staging_pool),
            destroy,
            hub: Some(Arc::downgrade(self)),
            gpu_handled: AtomicBool::new(false),
            pooled,
            recyclable,
            recycle_armed: AtomicBool::new(false),
            recycled: AtomicBool::new(false),
        })
    }

    fn lease(
        self: &Arc<Self>,
        buffer: BufferId,
        size_bytes: u64,
        destroy: LeaseDestroy,
        recyclable: bool,
    ) -> Arc<StagingLease> {
        self.lease_with_pooled(buffer, size_bytes, destroy, recyclable, true)
    }

    pub(crate) fn quarantined_count(&self) -> usize {
        self.quarantined_count.load(Ordering::Acquire)
    }

    pub(crate) fn set_quarantined_count(&self, count: usize) {
        self.quarantined_count.store(count, Ordering::Release);
    }

    pub(crate) fn lock_retirement(&self) -> MutexGuard<'_, RetirementState> {
        self.retirement_lock.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn try_enter_backend_op(self: &Arc<Self>) -> Option<BackendOpGuard> {
        let mut ret = self.lock_retirement();
        if ret.shutdown_started || ret.shutdown_drained {
            return None;
        }
        ret.active_backend_ops += 1;
        Some(BackendOpGuard { hub: Arc::clone(self) })
    }

    pub(crate) fn begin_shutdown(&self) {
        let mut ret = self.lock_retirement();
        ret.shutdown_started = true;
    }

    pub(crate) fn wait_backend_ops_idle(&self) {
        let _ret = self.wait_backend_ops_idle_locked();
    }

    pub(crate) fn wait_backend_ops_idle_locked(&self) -> MutexGuard<'_, RetirementState> {
        let mut ret = self.lock_retirement();
        ret.shutdown_started = true;
        while ret.active_backend_ops > 0 {
            #[cfg(test)]
            super::test_gate::signal(super::test_gate::SignalSite::MicroCaptureWaitBackendOpsIdle);
            ret = self
                .backend_ops_idle
                .wait(ret)
                .unwrap_or_else(|e| e.into_inner());
        }
        ret
    }

    pub(crate) fn try_allocate_staging(
        self: &Arc<Self>,
        _op_guard: &BackendOpGuard,
        backend: &'static dyn HostBackend,
        size_bytes: u64,
    ) -> Result<Arc<StagingLease>, StagingAllocError> {
        let Some(alloc_bytes) = staging_alloc_bytes(size_bytes) else {
            return Err(StagingAllocError::PoolFull);
        };
        if let Some(idle) = self.take_idle_staging(alloc_bytes) {
            return Ok(self.lease(idle.buffer, idle.size_bytes, idle.destroy, true));
        }
        if !self.reserve_evicting_idle(alloc_bytes) {
            return Err(StagingAllocError::PoolFull);
        }
        let buffer = match backend.create_buffer(
            MemoryKind::ReadBack,
            MemoryPool::Diagnostics,
            alloc_bytes,
            false,
            false,
        ) {
            Ok(id) => id,
            Err(_) => {
                self.staging_pool.live_bytes.fetch_sub(alloc_bytes, Ordering::AcqRel);
                return Err(StagingAllocError::BackendFailed);
            }
        };
        Ok(self.lease(
            buffer,
            alloc_bytes,
            LeaseDestroy::Backend(backend),
            is_staging_size_class(alloc_bytes),
        ))
    }

    pub(crate) fn try_allocate_unpooled_staging(
        self: &Arc<Self>,
        _op_guard: &BackendOpGuard,
        backend: &'static dyn HostBackend,
        size_bytes: u64,
    ) -> Result<Arc<StagingLease>, StagingAllocError> {
        if self.device_lost(backend) {
            return Err(StagingAllocError::BackendFailed);
        }
        let Some(alloc_bytes) = size_bytes.max(16).checked_next_multiple_of(512) else {
            return Err(StagingAllocError::PoolFull);
        };
        let buffer = backend
            .create_buffer(MemoryKind::ReadBack, MemoryPool::Diagnostics, alloc_bytes, false, false)
            .map_err(|_| StagingAllocError::BackendFailed)?;
        Ok(self.lease_with_pooled(buffer, alloc_bytes, LeaseDestroy::Backend(backend), false, false))
    }

    #[cfg(test)]
    pub(crate) fn try_allocate_custom_for_test(
        self: &Arc<Self>,
        buffer: BufferId,
        size_bytes: u64,
        on_destroy: Arc<dyn Fn(BufferId) + Send + Sync>,
    ) -> Option<Arc<StagingLease>> {
        let alloc_bytes = size_bytes.max(16).checked_next_multiple_of(512)?;
        if !self.staging_pool.cas_reserve(alloc_bytes) {
            return None;
        }
        Some(self.lease(buffer, alloc_bytes, LeaseDestroy::Custom(on_destroy), false))
    }
}

pub(crate) enum StagedSliceKind {
    Buffer { staging_offset: u64, byte_len: u64 },
    Texture { staging_offset: u64, rows: BackRows },
}

impl StagedSliceKind {
    fn packed_bytes(&self) -> u64 {
        match *self {
            Self::Buffer { byte_len, .. } => byte_len,
            Self::Texture { rows, .. } => rows.bytes() as u64,
        }
    }
}

pub(crate) enum CacheCandidate {
    Texture {
        key: blob_cache::CachedTextureKey,
        tex: Weak<crate::resource::HostTexture>,
        captured_gen: u64,
        byte_len: u64,
    },
    Buffer {
        key: blob_cache::CachedBufferKey,
        captured_gen: u64,
    },
}

pub(crate) struct StagedBindingSlice {
    pub(crate) binding_indices: Vec<usize>,
    pub(crate) kind: StagedSliceKind,
    pub(crate) cache_candidate: Option<CacheCandidate>,
}

pub(crate) struct PendingMicroCapture {
    /// Holds only what tells whether the draw does anything; see [`pairs::PairTicket::peek`].
    pub(crate) peek: bool,
    pub(crate) pixels: Option<pixels::PixelCount>,
    pub(crate) op_token: u64,
    pub(crate) session_id: u64,
    pub(crate) pipeline_id: u64,
    pub(crate) quota_active: bool,
    pub(crate) cancelled: bool,
    pub(crate) targeted: bool,
    pub(crate) blob_dir: Option<PathBuf>,
    pub(crate) staging: Option<Arc<StagingLease>>,
    pub(crate) slices: Vec<StagedBindingSlice>,
    pub(crate) pipeline_name: String,
    pub(crate) stage_shader_hashes: Vec<String>,
    pub(crate) unsupported_details: Vec<String>,
    pub(crate) sample: v1::PipelineInputSample,
}

impl PendingMicroCapture {
    pub(crate) fn release_quota_slot(&mut self) {
        if std::mem::take(&mut self.quota_active) {
            release_quota_slot_for(self.session_id, self.pipeline_id);
        }
    }

    pub(crate) fn cancel_publication_and_quota(&mut self) {
        self.cancelled = true;
        self.release_quota_slot();
    }

    pub(crate) fn cancel_on_flight_failed(&mut self) {
        if !self.cancelled {
            self.cancelled = true;
            self.release_quota_slot();
            let _ = recorder::record_input_drop_for(self.session_id, InputDropReason::FlightFailed);
        }
    }
}

impl PendingMicroCapture {
    /// Holds each picked record as the bind read it against the one `now` finds at its place: the card reads that one. The title may write a place anew until it submits; the recording has what the older record shows then, and says so.
    pub(crate) fn hold_picks_against(&mut self, now: impl Fn(u32) -> [u32; vesuvite_perf_format::records::RECORD_WORDS]) {
        let (sample, details) = (&mut self.sample, &mut self.unsupported_details);
        let Some(records) = &sample.records else { return };
        for picked in records.picked.iter().filter(|picked| picked.words[..] != now(picked.place)) {
            sample.unsupported_bindings.push(v1::UnsupportedBinding {
                stage: sample.stages.first().map_or(0, |stage| stage.stage),
                source: v1::BindingSourceKind::ResourceHeap as i32,
                reason: v1::UnsupportedBindingReason::UnresolvedBacking as i32,
                table_slot_offset: picked.place,
                ..Default::default()
            });
            details.push("records_place_written_since".into());
        }
    }
}

impl Drop for PendingMicroCapture {
    fn drop(&mut self) {
        // Publishing takes the sample, so a pair still here was not written.
        if self.sample.pair.is_some() {
            pairs::fail(self.op_token, pairs::Reason::NotSubmitted);
        }
        self.cancel_publication_and_quota();
    }
}

pub(crate) fn release_rejected_pass2_capture(mut cap: PendingMicroCapture) {
    cap.cancel_publication_and_quota();
    if let Some(lease) = cap.staging.as_ref() {
        lease.arm_recycle();
    }
    drop(cap);
}

/// Drops a saved draw that touched a heap slot nobody saved.
pub(crate) fn reject_unsaved_slots(cap: PendingMicroCapture) {
    if cap.sample.pair.is_some() {
        pairs::fail(cap.op_token, pairs::Reason::SlotNotSaved);
    }
    release_rejected_pass2_capture(cap);
}

struct QuotaGuard {
    session_id: u64,
    op_token: u64,
    pipeline_id: u64,
    counted: bool,
    budget_charge: Option<(u64, u64)>,
    active: bool,
}

impl QuotaGuard {
    fn commit_recorded(&mut self, gpu_copies: bool) {
        self.active = false;
        self.budget_charge = None;
        mark_claim_recorded(self.session_id, self.op_token, gpu_copies);
    }
}

impl Drop for QuotaGuard {
    fn drop(&mut self) {
        if std::mem::take(&mut self.active) {
            if let Some((cap_frame, dirty_bytes)) = self.budget_charge.take() {
                let mut state = SESSION_STATE.lock().unwrap_or_else(|e| e.into_inner());
                state.frame_budget.release_capture(cap_frame, dirty_bytes);
                if !state.frame_budget.dirty_budget_spent
                    && BUDGET_SPENT_FRAME.load(Ordering::Acquire) == cap_frame
                {
                    BUDGET_SPENT_FRAME.store(u64::MAX, Ordering::Release);
                }
            }
            if self.counted {
                release_quota_slot_for(self.session_id, self.pipeline_id);
            }
            settle_claim(self.op_token);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TextureBracketMode {
    Around(u32),
    LayoutFreeGlobalOnly,
}

struct PlannedBufferCopy {
    src_buffer: BufferId,
    src_offset: u64,
    staging_offset: u64,
    byte_len: u64,
}

struct PlannedTextureCopy {
    image: ImageId,
    mip: u32,
    slice: u32,
    plane: u32,
    sub_idx: u32,
    footprint: PlacedSubresourceFootprint,
    bracket_mode: TextureBracketMode,
    both_ds_aspects: bool,
    guest_planes: u32,
}

enum WithinPassEntry {
    Staged(usize),
    Cached([u8; 32]),
}

enum SubresourceStagePlan {
    Cached([u8; 32]),
    Stage(u64),
    WithinPassDup,
}

struct PlannedSubresource {
    mip: u32,
    slice: u32,
    sub_idx: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_bytes: usize,
    sub_packed: u64,
    original_layout: u32,
    bracket_mode: TextureBracketMode,
    fp: SubresourceFootprint,
    rows: BackRows,
    plan: SubresourceStagePlan,
}

fn host_texture_eligible_gen(tex: &crate::resource::HostTexture) -> Option<u64> {
    if !tex.is_cache_eligible() {
        return None;
    }
    let generation = tex.mutation_gen();
    if !tex.is_cache_eligible() {
        return None;
    }
    Some(generation)
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm_u64(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 {
        return 0;
    }
    (a / gcd_u64(a, b)).saturating_mul(b)
}

pub(crate) fn is_copyable_host_color_format(fmt: DxgiFormat) -> bool {
    matches!(
        fmt.0,
        1..=18
            | 23..=39
            | 41..=43
            | 48..=54
            | 56..=65
            | 67..=99
            | 115..=117
            | 189
            | 190
    )
}

fn committed_subresource_layout(
    texture: &crate::resource::HostTexture,
    mip: u32,
    slice: u32,
    plane: u32,
) -> Option<u32> {
    let shape = texture.image_shape();
    for (sub, layout) in texture.layouts().into_iter().rev() {
        let resolved = ResolvedRange::resolve_raw(sub, &shape);
        if mip >= resolved.mips.start
            && mip < resolved.mips.end
            && slice >= resolved.layers.start
            && slice < resolved.layers.end
            && plane >= resolved.guest_planes.start
            && plane < resolved.guest_planes.end
        {
            return Some(layout);
        }
    }
    None
}

/// The copy block of one plane of a host image a texture capture can read whole: colour plane 0, depth, or either plane of depth-stencil.
fn copyable_texture_plane_block(
    format: DxgiFormat,
    aspects: HostAspects,
    plane: u32,
) -> Option<vesuvite_gpu_abi::Block> {
    let geometry = format_geometry(format);
    let copyable = match aspects {
        HostAspects::Color => plane == 0 && is_copyable_host_color_format(format),
        HostAspects::Depth => plane == 0 && matches!(format.0, 39 | 40 | 53 | 55),
        HostAspects::DepthStencil => plane < 2 && matches!(format.0, 19..=22 | 44..=47 | 118..=120),
    };
    if !copyable {
        return None;
    }
    match aspects {
        HostAspects::Color => geometry.element,
        HostAspects::Depth | HostAspects::DepthStencil => Some(geometry.guest_plane[plane as usize]?.block),
    }
}

/// Whether a list that names no barrier for a texture may read it as `source` in `committed`: any other layout means an unseen transition must precede the list.
fn committed_layout_compatible_with_usage(committed: u32, source: v1::BindingSourceKind, writable_uav: bool) -> bool {
    match (source, writable_uav) {
        (v1::BindingSourceKind::TableSrv | v1::BindingSourceKind::ResourceHeap, false) => {
            matches!(committed, 0 | 1 | 5 | 6 | 7)
        }
        (v1::BindingSourceKind::TableUav | v1::BindingSourceKind::ResourceHeap, true) => {
            matches!(committed, 0 | 3)
        }
        (v1::BindingSourceKind::RenderTarget, _) => matches!(committed, 0 | 2),
        (v1::BindingSourceKind::DepthTarget | v1::BindingSourceKind::DepthBeforeDraw, _) => matches!(committed, 0 | 4 | 5),
        _ => false,
    }
}

/// How many of `tex`'s weak references `list`'s own unsubmitted layout records hold.
fn list_own_weak_refs(list: &HostList, tex: &Arc<crate::resource::HostTexture>) -> usize {
    let ptr = Arc::as_ptr(tex);
    let d = list.deferred.lock().unwrap_or_else(|e| e.into_inner());
    d.entries.iter().filter(|(w, _, _)| std::ptr::eq(w.as_ptr(), ptr)).count()
        + d.wrote.values().filter(|w| std::ptr::eq(w.as_ptr(), ptr)).count()
}

/// No execute, staged batch, queued submit or other list holds an unsubmitted layout transition of `tex`, so its committed layout is the one `list` starts from.
fn no_pending_unsubmitted_transition(host: &Host, list: &HostList, tex: &Arc<crate::resource::HostTexture>) -> bool {
    let Ok(_executing) = host.execute_lock.try_lock() else {
        return false;
    };
    if !super::ring::STAGED_GFX.is_empty() {
        return false;
    }
    let queued = host.submit_worker.get().is_some_and(|w| {
        let d = w.domain_state();
        d.gfx.enqueued != d.gfx.processed || d.copy.enqueued != d.copy.processed
    });
    !queued && Arc::weak_count(tex) == list_own_weak_refs(list, tex)
}

type BracketResult = Result<(TextureBracketMode, u32), (v1::UnsupportedBindingReason, String)>;

fn rest_texture_bracket(rest: u32) -> BracketResult {
    if rest == vesuvite_gpu_abi::ResourceState::UNORDERED_ACCESS.0 {
        let uav = crate::barriers::LAYOUT_UNORDERED_ACCESS;
        return Ok((TextureBracketMode::Around(uav), uav));
    }
    if (rest
        & (vesuvite_gpu_abi::ResourceState::COPY_SOURCE.0
            | vesuvite_gpu_abi::ResourceState::ALL_SHADER_RESOURCE.0))
        != 0
    {
        return Ok(event_texture_bracket(rest));
    }
    Err((v1::UnsupportedBindingReason::ImageLayoutAmbiguous, "rest_texture_layout".to_owned()))
}

fn host_texture_bracket(
    host: &Host,
    list: &HostList,
    tex: &Arc<crate::resource::HostTexture>,
    t: &ObservedTextureBinding,
    mip: u32,
    slice: u32,
) -> BracketResult {
    use v1::UnsupportedBindingReason::{ImageLayoutAmbiguous, ImageLayoutUndefined};
    match list.recorded_subresource_layout(tex, mip, slice, t.plane) {
        Some(crate::barriers::LAYOUT_UNDEFINED) => {
            return Err((ImageLayoutUndefined, "recorded_layout_undefined".to_owned()));
        }
        Some(layout) => return Ok((TextureBracketMode::Around(layout), layout)),
        None => {}
    }
    if let Some(rest) = tex.rest() {
        return rest_texture_bracket(rest);
    }
    let committed =
        committed_subresource_layout(tex, mip, slice, t.plane).unwrap_or(crate::barriers::LAYOUT_UNDEFINED);
    if committed == crate::barriers::LAYOUT_UNDEFINED {
        // The host takes an image with its own memory to GENERAL; a placed one gets there by a list submitted before this one, which the pass itself relies on too.
        let layout = if tex.is_placed() { crate::barriers::LAYOUT_UNDEFINED } else { crate::barriers::LAYOUT_COMMON };
        return Ok((TextureBracketMode::LayoutFreeGlobalOnly, layout));
    }
    if committed == LAYOUT_DISPLAYED || committed > MAX_NON_SWAPCHAIN_LAYOUT {
        return Err((ImageLayoutAmbiguous, format!("unproven_layout={committed}")));
    }
    if committed <= 7
        && committed_layout_compatible_with_usage(committed, t.source, t.writable_uav)
        && no_pending_unsubmitted_transition(host, list, tex)
    {
        return Ok((TextureBracketMode::Around(committed), committed));
    }
    // Non-swapchain BarrierLayouts (0..=29) map to vk::ImageLayout::GENERAL on Linux vesuvite-gpu-vk, so global-only barriers are sound without TextureBarriers.
    Ok((TextureBracketMode::LayoutFreeGlobalOnly, committed))
}

/// A texture-event texture rests where every drain leaves it ([`crate::texevents::Hosted::rest`]) and no list writes it.
fn event_texture_bracket(rest: u32) -> (TextureBracketMode, u32) {
    if rest & vesuvite_gpu_abi::ResourceState::COPY_SOURCE.0 != 0 {
        (TextureBracketMode::LayoutFreeGlobalOnly, vesuvite_gpu_abi::BarrierLayout::GENERIC_READ.0)
    } else {
        let shader_resource = vesuvite_gpu_abi::BarrierLayout::SHADER_RESOURCE.0;
        (TextureBracketMode::Around(shader_resource), shader_resource)
    }
}

fn push_unsupported(
    out: &mut Vec<v1::UnsupportedBinding>,
    details: &mut Vec<String>,
    entry: UnsupportedBindingEntry,
) {
    out.push(v1::UnsupportedBinding {
        stage: entry.stage as i32,
        source: entry.source as i32,
        root_slot: entry.root_slot,
        table_slot_offset: entry.table_slot_offset,
        reason: entry.reason as i32,
        title_gpu_va: entry.title_gpu_va,
        requested_bytes: entry.requested_bytes,
        dxgi_format: entry.dxgi_format,
        sample_count: entry.sample_count,
        detail_id: 0,
    });
    details.push(entry.detail);
}

#[allow(dead_code)]
pub(crate) fn record_pass_capture_on_host(
    backend: &'static dyn HostBackend,
    list: &HostList,
    cmd: CmdListHandle,
    plan: ObservedBindPlan,
    meta: DispatchCaptureMeta,
) -> bool {
    let Some(host) = super::host() else {
        return false;
    };
    plan_and_record_pass_capture(host, backend, list, cmd, plan, meta)
}

pub(crate) fn plan_and_record_pass_capture(
    host: &Host,
    backend: &'static dyn HostBackend,
    list: &HostList,
    cmd: CmdListHandle,
    mut plan: ObservedBindPlan,
    meta: DispatchCaptureMeta,
) -> bool {
    let peek = plan.pair.as_ref().is_some_and(|t| t.peek);
    let dispatch = matches!(meta.dispatch_kind, v1::DispatchKind::Dispatch | v1::DispatchKind::DispatchIndirect);
    let pixels_wanted = !dispatch && plan.pair.as_ref().is_some_and(pairs::PairTicket::single);
    if peek {
        plan.buffers.retain(|b| b.source == v1::BindingSourceKind::IndirectArgs);
        plan.textures.clear();
        plan.samplers.clear();
        plan.unsupported.clear();
    } else if plan.pair.as_ref().is_some_and(pairs::PairTicket::single) {
        if let Some((what, why)) = pairs::lost_already(&plan.unsupported) {
            tracing::info!(pipeline = %plan.pipeline_name, lost = %what, "draw list: not copied");
            pairs::lose(plan.op_token, what, why);
            return false;
        }
    }
    let mut quota_guard = QuotaGuard {
        session_id: plan.session_id,
        op_token: plan.op_token,
        pipeline_id: plan.pipeline_id,
        counted: false,
        budget_charge: None,
        active: true,
    };
    let targeted_hint = targeted_filter_active();
    let limits = vesuvite_perf_format::StrictReadLimits::default();
    if plan.pipeline_id == 0
        || plan.session_id == 0
        || meta.dispatch_kind == v1::DispatchKind::Unspecified
        || plan.stages.is_empty()
        || plan.stages.iter().any(|s| {
            s.stage == v1::ShaderStageKind::Unspecified
                || s.shader_hash.is_empty()
        })
    {
        warn_targeted_skip(targeted_hint, plan.pipeline_id, &plan.pipeline_name, "invalid_plan_or_stages");
        return false;
    }
    if plan.depth_bounds.is_some_and(|(min, max)| !min.is_finite() || !max.is_finite()) {
        warn_targeted_skip(targeted_hint, plan.pipeline_id, &plan.pipeline_name, "invalid_depth_bounds");
        return false;
    }
    if plan.samplers.iter().any(|s| {
        s.source == v1::BindingSourceKind::SamplerHeap
            && (s.root_slot != 0 || s.sampler_words.is_empty())
    }) {
        warn_targeted_skip(
            targeted_hint,
            plan.pipeline_id,
            &plan.pipeline_name,
            "invalid_sampler_heap_binding",
        );
        return false;
    }
    if plan.stages.len() > limits.max_stages_per_sample
        || meta.dispatch_args.len() > limits.max_dispatch_args_per_sample
        || plan.unsupported.len() > limits.max_unsupported_per_sample
        || plan.samplers.len() > limits.max_bindings_per_sample
        || plan
            .samplers
            .iter()
            .any(|s| s.sampler_words.len() > limits.max_sampler_words_per_binding)
    {
        tracing::warn!(
            pipeline_id = plan.pipeline_id,
            pipeline_name = %plan.pipeline_name,
            targeted = targeted_hint,
            stages = plan.stages.len(),
            samplers = plan.samplers.len(),
            unsupported = plan.unsupported.len(),
            reason = "pass_cap_exceeded_precheck",
            "micro_capture: pass skipped"
        );
        let _ = recorder::record_input_drop_for(plan.session_id, InputDropReason::PassCapExceeded);
        return false;
    }
    let Some(op_guard) = host.micro_capture.try_enter_backend_op() else {
        warn_targeted_skip(targeted_hint, plan.pipeline_id, &plan.pipeline_name, "host_shutdown_started");
        return false;
    };
    #[cfg(test)]
    PRODUCER_ADMITS.fetch_add(1, Ordering::AcqRel);
    #[cfg(test)]
    super::test_gate::pause(super::test_gate::Site::AfterMicroCaptureProducerAdmit);
    let (cap, uncapped_override, state_blob_dir, targeted, budget_mode) = {
        let mut state = SESSION_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let own_claim = WindowClaim { session_id: plan.session_id, op_token: plan.op_token, recorded: false, gpu_copies: false };
        let targeted = state.has_hash_filter() || plan.pair.is_some();
        let budget_mode = state.frame_budget_mode;
        let claim_ok = if targeted || budget_mode {
            state
                .targeted_claims
                .as_ref()
                .and_then(|claims| claims.get(&plan.op_token))
                .copied()
                == Some(own_claim)
        } else {
            state.claim == Some(own_claim)
        };
        if state.session_id != plan.session_id
            || !claim_ok
            || !state.matches_filter(&plan.pipeline_name, plan.stages.iter().map(|s| s.shader_hash.as_str()))
        {
            warn_targeted_skip(targeted, plan.pipeline_id, &plan.pipeline_name, "claim_or_session_mismatch");
            return false;
        }
        if budget_mode && !targeted && !state.eligible(plan.pipeline_id) {
            return false;
        }
        let max_pass = state.max_pass_bytes;
        let uncapped = state.uncapped_override;
        let blob_dir = state.blob_dir.clone();
        *state
            .reserved_counts
            .get_or_insert_with(HashMap::new)
            .entry(plan.pipeline_id)
            .or_insert(0) += 1;
        quota_guard.counted = true;
        (max_pass, uncapped, blob_dir, targeted, budget_mode)
    };

    let blob_dir = state_blob_dir.or_else(|| recorder::session_blob_dir_for(plan.session_id));
    host.micro_capture
        .blob_cache()
        .sync_dir_and_epoch(blob_dir.as_deref(), BLOB_CACHE_EPOCH.load(Ordering::Acquire));
    let blob_store = blob_dir.as_ref().map(BlobStore::new);

    let mut staging_cursor = 0u64;
    let mut dirty_packed_total = 0u64;
    let mut logical_packed_total = 0u64;
    let mut cached_hits = 0usize;
    let mut truncated_by_pass_cap = false;
    let resource_heap_slots = plan
        .buffers
        .iter()
        .filter(|b| b.source == v1::BindingSourceKind::ResourceHeap)
        .count()
        + plan
            .textures
            .iter()
            .filter(|t| t.source == v1::BindingSourceKind::ResourceHeap)
            .count()
        + plan
            .samplers
            .iter()
            .filter(|s| s.source == v1::BindingSourceKind::ResourceHeap)
            .count()
        + plan
            .unsupported
            .iter()
            .filter(|u| u.source == v1::BindingSourceKind::ResourceHeap)
            .count();
    let mut bindings: Vec<v1::BoundResourceInput> = Vec::new();
    let mut unsupported_bindings: Vec<v1::UnsupportedBinding> = Vec::new();
    let mut unsupported_details: Vec<String> = Vec::new();
    let mut slices: Vec<StagedBindingSlice> = Vec::new();
    let mut buf_copies: Vec<PlannedBufferCopy> = Vec::new();
    let mut tex_copies: Vec<PlannedTextureCopy> = Vec::new();
    let mut retained_textures: Vec<CapturedTexture> = Vec::new();
    let mut within_pass_buf_dedup: HashMap<(BufferId, u64, u64), WithinPassEntry> = HashMap::new();
    let mut within_pass_tex_dedup: HashMap<(ImageId, u32, u32, u32), WithinPassEntry> = HashMap::new();
    let mut need_alias_global_barrier = false;
    let mut need_layout_free_global_barrier = false;

    for entry in plan.unsupported {
        push_unsupported(&mut unsupported_bindings, &mut unsupported_details, entry);
    }

    for s in plan.samplers {
        bindings.push(v1::BoundResourceInput {
            stage: s.stage as i32,
            source: s.source as i32,
            resource_kind: v1::ResourceKind::Sampler as i32,
            root_slot: s.root_slot,
            table_slot_offset: s.table_slot_offset,
            sampler_words: s.sampler_words,
            ..Default::default()
        });
    }

    for b in plan.buffers {
        if bindings.len() > limits.max_bindings_per_sample
            || unsupported_bindings.len() > limits.max_unsupported_per_sample
        {
            tracing::warn!(
                pipeline_id = plan.pipeline_id,
                pipeline_name = %plan.pipeline_name,
                targeted,
                bindings = bindings.len(),
                unsupported = unsupported_bindings.len(),
                max_bindings = limits.max_bindings_per_sample,
                max_unsupported = limits.max_unsupported_per_sample,
                reason = "pass_cap_exceeded_buffers",
                "micro_capture: pass skipped"
            );
            let _ =
                recorder::record_input_drop_for(plan.session_id, InputDropReason::PassCapExceeded);
            return false;
        }
        if b.byte_len == 0 {
            bindings.push(v1::BoundResourceInput {
                stage: b.stage as i32,
                source: b.source as i32,
                resource_kind: v1::ResourceKind::Buffer as i32,
                root_slot: b.root_slot,
                table_slot_offset: b.table_slot_offset,
                writable_uav: b.writable_uav,
                title_gpu_va: b.title_gpu_va,
                byte_offset: b.byte_offset,
                byte_len: 0,
                dxgi_format: b.dxgi_format,
                vb_stride: b.vb_stride,
                buffer_shift: b.buffer_shift,
                buffer_stride: b.buffer_stride,
                ..Default::default()
            });
            continue;
        }
        let dedup_key = (b.buffer, b.byte_offset, b.byte_len);
        if let Some(entry) = within_pass_buf_dedup.get(&dedup_key) {
            let binding_idx = bindings.len();
            let blob_sha256 = match *entry {
                WithinPassEntry::Cached(sha) => sha.to_vec(),
                WithinPassEntry::Staged(slice_idx) => {
                    slices[slice_idx].binding_indices.push(binding_idx);
                    need_alias_global_barrier |= b.alias_barrier_needed;
                    Vec::new()
                }
            };
            bindings.push(v1::BoundResourceInput {
                stage: b.stage as i32,
                source: b.source as i32,
                resource_kind: v1::ResourceKind::Buffer as i32,
                root_slot: b.root_slot,
                table_slot_offset: b.table_slot_offset,
                writable_uav: b.writable_uav,
                title_gpu_va: b.title_gpu_va,
                byte_offset: b.byte_offset,
                byte_len: b.byte_len,
                blob_sha256,
                dxgi_format: b.dxgi_format,
                vb_stride: b.vb_stride,
                buffer_shift: b.buffer_shift,
                buffer_stride: b.buffer_stride,
                ..Default::default()
            });
            continue;
        }
        let eligible_gen = crate::resource::buffer_dirty_tracker().eligible_generation(b.buffer);
        let cache_key = blob_cache::CachedBufferKey {
            buffer: b.buffer,
            offset: b.byte_offset,
            byte_len: b.byte_len,
        };
        if let (Some(captured_gen), Some(store)) = (eligible_gen, blob_store.as_ref())
            && let Some(sha256) = host.micro_capture.blob_cache().lookup_buffer(cache_key, captured_gen, store)
        {
            cached_hits = cached_hits.saturating_add(1);
            logical_packed_total = logical_packed_total.saturating_add(b.byte_len);
            bindings.push(v1::BoundResourceInput {
                stage: b.stage as i32,
                source: b.source as i32,
                resource_kind: v1::ResourceKind::Buffer as i32,
                root_slot: b.root_slot,
                table_slot_offset: b.table_slot_offset,
                writable_uav: b.writable_uav,
                title_gpu_va: b.title_gpu_va,
                byte_offset: b.byte_offset,
                byte_len: b.byte_len,
                blob_sha256: sha256.to_vec(),
                dxgi_format: b.dxgi_format,
                vb_stride: b.vb_stride,
                buffer_shift: b.buffer_shift,
                buffer_stride: b.buffer_stride,
                ..Default::default()
            });
            within_pass_buf_dedup.insert(dedup_key, WithinPassEntry::Cached(sha256));
            continue;
        }
        let aligned = staging_cursor.checked_next_multiple_of(16);
        let next_staging = aligned.and_then(|o| o.checked_add(b.byte_len));
        let next_packed = dirty_packed_total.checked_add(b.byte_len);
        let (Some(staging_offset), Some(end_staging), Some(end_packed)) =
            (aligned, next_staging, next_packed)
        else {
            truncated_by_pass_cap = true;
            push_unsupported(
                &mut unsupported_bindings,
                &mut unsupported_details,
                UnsupportedBindingEntry {
                    stage: b.stage,
                    source: b.source,
                    root_slot: b.root_slot,
                    table_slot_offset: b.table_slot_offset,
                    reason: v1::UnsupportedBindingReason::PassCapExceeded,
                    title_gpu_va: b.title_gpu_va,
                    requested_bytes: b.byte_len,
                    dxgi_format: b.dxgi_format,
                    sample_count: 0,
                    detail: "buffer_pass_cap_overflow".to_owned(),
                },
            );
            continue;
        };
        if end_staging > cap || end_packed > cap {
            truncated_by_pass_cap = true;
            push_unsupported(
                &mut unsupported_bindings,
                &mut unsupported_details,
                UnsupportedBindingEntry {
                    stage: b.stage,
                    source: b.source,
                    root_slot: b.root_slot,
                    table_slot_offset: b.table_slot_offset,
                    reason: v1::UnsupportedBindingReason::PassCapExceeded,
                    title_gpu_va: b.title_gpu_va,
                    requested_bytes: b.byte_len,
                    dxgi_format: b.dxgi_format,
                    sample_count: 0,
                    detail: "buffer_exceeds_pass_cap".to_owned(),
                },
            );
            continue;
        }
        staging_cursor = end_staging;
        dirty_packed_total = end_packed;
        logical_packed_total = logical_packed_total.saturating_add(b.byte_len);
        let binding_idx = bindings.len();
        bindings.push(v1::BoundResourceInput {
            stage: b.stage as i32,
            source: b.source as i32,
            resource_kind: v1::ResourceKind::Buffer as i32,
            root_slot: b.root_slot,
            table_slot_offset: b.table_slot_offset,
            writable_uav: b.writable_uav,
            title_gpu_va: b.title_gpu_va,
            byte_offset: b.byte_offset,
            byte_len: b.byte_len,
            dxgi_format: b.dxgi_format,
            vb_stride: b.vb_stride,
            buffer_shift: b.buffer_shift,
            buffer_stride: b.buffer_stride,
            ..Default::default()
        });
        let slice_idx = slices.len();
        slices.push(StagedBindingSlice {
            binding_indices: vec![binding_idx],
            kind: StagedSliceKind::Buffer { staging_offset, byte_len: b.byte_len },
            cache_candidate: eligible_gen
                .map(|captured_gen| CacheCandidate::Buffer { key: cache_key, captured_gen }),
        });
        within_pass_buf_dedup.insert(dedup_key, WithinPassEntry::Staged(slice_idx));
        buf_copies.push(PlannedBufferCopy {
            src_buffer: b.buffer,
            src_offset: b.byte_offset,
            staging_offset,
            byte_len: b.byte_len,
        });
        need_alias_global_barrier |= b.alias_barrier_needed;
    }

    for t in plan.textures {
        if bindings.len() > limits.max_bindings_per_sample
            || unsupported_bindings.len() > limits.max_unsupported_per_sample
        {
            tracing::warn!(
                pipeline_id = plan.pipeline_id,
                pipeline_name = %plan.pipeline_name,
                targeted,
                bindings = bindings.len(),
                unsupported = unsupported_bindings.len(),
                max_bindings = limits.max_bindings_per_sample,
                max_unsupported = limits.max_unsupported_per_sample,
                reason = "pass_cap_exceeded_textures",
                "micro_capture: pass skipped"
            );
            let _ =
                recorder::record_input_drop_for(plan.session_id, InputDropReason::PassCapExceeded);
            return false;
        }
        let desc = backend.image_desc(t.texture.image());
        let shape = t.texture.image_shape(&desc);
        let res_kind = match desc.dimension {
            DIM_TEXTURE1D => v1::ResourceKind::Texture1d,
            DIM_TEXTURE2D => v1::ResourceKind::Texture2d,
            DIM_TEXTURE3D => v1::ResourceKind::Texture3d,
            _ => {
                push_unsupported(
                    &mut unsupported_bindings,
                    &mut unsupported_details,
                    UnsupportedBindingEntry {
                        stage: t.stage,
                        source: t.source,
                        root_slot: t.root_slot,
                        table_slot_offset: t.table_slot_offset,
                        reason: v1::UnsupportedBindingReason::UnsupportedDimension,
                        title_gpu_va: t.title_gpu_va,
                        requested_bytes: 0,
                        dxgi_format: desc.format.0,
                        sample_count: desc.sample_desc.count,
                        detail: format!("dimension={}", desc.dimension),
                    },
                );
                continue;
            }
        };
        if t.metadata_only {
            bindings.push(v1::BoundResourceInput {
                stage: t.stage as i32,
                source: t.source as i32,
                resource_kind: res_kind as i32,
                root_slot: t.root_slot,
                table_slot_offset: t.table_slot_offset,
                writable_uav: t.writable_uav,
                title_gpu_va: t.title_gpu_va,
                byte_len: 0,
                dxgi_format: desc.format.0,
                width: u32::try_from(desc.width).unwrap_or(u32::MAX),
                height: desc.height,
                depth_or_layers: u32::from(desc.depth_or_array_size),
                mip_level: t.first_mip,
                array_slice: t.first_slice,
                sample_count: desc.sample_desc.count,
                view_mip_count: t.mip_count,
                view_layer_count: t.slice_count,
                view_dxgi_format: t.view_dxgi_format,
                view_component_mapping: t.component_mapping,
                plane_slice: t.plane,
                resource_mip_levels: u32::from(desc.mip_levels),
                ..Default::default()
            });
            continue;
        }
        let subresource_count = t.mip_count.checked_mul(t.slice_count);
        if subresource_count.is_none_or(|n| n == 0) {
            push_unsupported(
                &mut unsupported_bindings,
                &mut unsupported_details,
                UnsupportedBindingEntry {
                    stage: t.stage,
                    source: t.source,
                    root_slot: t.root_slot,
                    table_slot_offset: t.table_slot_offset,
                    reason: v1::UnsupportedBindingReason::UnsupportedDimension,
                    title_gpu_va: t.title_gpu_va,
                    requested_bytes: 0,
                    dxgi_format: desc.format.0,
                    sample_count: desc.sample_desc.count,
                    detail: "empty_subresource_range".to_owned(),
                },
            );
            continue;
        }
        let subresource_count = subresource_count.unwrap();
        if subresource_count > MAX_VIEW_SUBRESOURCES {
            push_unsupported(
                &mut unsupported_bindings,
                &mut unsupported_details,
                UnsupportedBindingEntry {
                    stage: t.stage,
                    source: t.source,
                    root_slot: t.root_slot,
                    table_slot_offset: t.table_slot_offset,
                    reason: v1::UnsupportedBindingReason::MultiSubresourceView,
                    title_gpu_va: t.title_gpu_va,
                    requested_bytes: 0,
                    dxgi_format: desc.format.0,
                    sample_count: desc.sample_desc.count,
                    detail: format!("subresource_count={subresource_count}"),
                },
            );
            continue;
        }
        if desc.sample_desc.count > 1 {
            push_unsupported(
                &mut unsupported_bindings,
                &mut unsupported_details,
                UnsupportedBindingEntry {
                    stage: t.stage,
                    source: t.source,
                    root_slot: t.root_slot,
                    table_slot_offset: t.table_slot_offset,
                    reason: v1::UnsupportedBindingReason::MsaaImage,
                    title_gpu_va: t.title_gpu_va,
                    requested_bytes: 0,
                    dxgi_format: desc.format.0,
                    sample_count: desc.sample_desc.count,
                    detail: format!("samples={}", desc.sample_desc.count),
                },
            );
            continue;
        }
        let mips_ok = t.first_mip.checked_add(t.mip_count).is_some_and(|end| end <= shape.mips);
        let slices_ok =
            t.first_slice.checked_add(t.slice_count).is_some_and(|end| end <= shape.layers);
        if !mips_ok || !slices_ok || t.plane >= shape.guest_planes {
            push_unsupported(
                &mut unsupported_bindings,
                &mut unsupported_details,
                UnsupportedBindingEntry {
                    stage: t.stage,
                    source: t.source,
                    root_slot: t.root_slot,
                    table_slot_offset: t.table_slot_offset,
                    reason: v1::UnsupportedBindingReason::UnsupportedDimension,
                    title_gpu_va: t.title_gpu_va,
                    requested_bytes: 0,
                    dxgi_format: desc.format.0,
                    sample_count: desc.sample_desc.count,
                    detail: "subresource_out_of_bounds".to_owned(),
                },
            );
            continue;
        }
        let Some(block) = copyable_texture_plane_block(desc.format, shape.host_aspects, t.plane) else {
            push_unsupported(
                &mut unsupported_bindings,
                &mut unsupported_details,
                UnsupportedBindingEntry {
                    stage: t.stage,
                    source: t.source,
                    root_slot: t.root_slot,
                    table_slot_offset: t.table_slot_offset,
                    reason: v1::UnsupportedBindingReason::UnsupportedImageFormat,
                    title_gpu_va: t.title_gpu_va,
                    requested_bytes: 0,
                    dxgi_format: desc.format.0,
                    sample_count: desc.sample_desc.count,
                    detail: format!("dxgi_format={}", desc.format.0),
                },
            );
            continue;
        };

        let tex_eligible_gen = match &t.texture {
            CapturedTexture::Host(tex) => host_texture_eligible_gen(tex),
            CapturedTexture::Event { .. } => None,
        };
        let mut sim_staging = staging_cursor;
        let mut sim_dirty_packed = dirty_packed_total;
        let mut sim_logical_packed = logical_packed_total;
        let mut view_total_packed = 0u64;
        let mut sub_plans: Vec<PlannedSubresource> = Vec::with_capacity(subresource_count as usize);
        let mut sim_seen: HashSet<(ImageId, u32, u32, u32)> = HashSet::new();
        let mut reject: Option<(v1::UnsupportedBindingReason, String)> = None;

        'sub: for slice in t.first_slice..t.first_slice + t.slice_count {
            for mip in t.first_mip..t.first_mip + t.mip_count {
                let layout = match &t.texture {
                    CapturedTexture::Host(tex) => host_texture_bracket(host, list, tex, &t, mip, slice),
                    CapturedTexture::Event { hosted, .. } => Ok(event_texture_bracket(hosted.rest())),
                };
                let (bracket_mode, original_layout) = match layout {
                    Ok(found) => found,
                    Err(why) => {
                        reject = Some(why);
                        break 'sub;
                    }
                };

                let sub_idx = t
                    .plane
                    .saturating_mul(shape.mips.saturating_mul(shape.layers))
                    .saturating_add(slice.saturating_mul(shape.mips))
                    .saturating_add(mip);
                let mut fp_arr = [PlacedSubresourceFootprint::default(); 1];
                let total = backend.copyable_footprints(&desc, sub_idx, 1, 0, &mut fp_arr);
                let fp = fp_arr[0].footprint;
                let fp_fmt_ok = fp.format == DxgiFormat::UNKNOWN
                    || format_geometry(fp.format).element == Some(block);
                let width = fp.width.max(1);
                let height = fp.height.max(1);
                let depth = fp.depth.max(1);
                let validated = (|| -> Option<(usize, u64, BackRows)> {
                    if total == 0
                        || !fp_fmt_ok
                        || fp.row_pitch == 0
                        || fp.row_pitch > i32::MAX as u32
                        || !fp.row_pitch.is_multiple_of(block.bytes)
                    {
                        return None;
                    }
                    let _ = (fp.row_pitch / block.bytes).checked_mul(block.dim)?;
                    let img_height = height.checked_next_multiple_of(block.dim)?;
                    let dim64 = u64::from(block.dim);
                    let bytes64 = u64::from(block.bytes);
                    let row_bytes_u64 = u64::from(width).div_ceil(dim64).checked_mul(bytes64)?;
                    if row_bytes_u64 == 0 || row_bytes_u64 > u64::from(fp.row_pitch) {
                        return None;
                    }
                    let y_rows_u64 = u64::from(height).div_ceil(dim64);
                    let slice_rows_u64 = u64::from(img_height / block.dim);
                    if y_rows_u64 == 0 || y_rows_u64 != slice_rows_u64 {
                        return None;
                    }
                    let z_slices_u64 = u64::from(depth);
                    let pitch64 = u64::from(fp.row_pitch);
                    let slice_bytes = slice_rows_u64.checked_mul(pitch64)?;
                    let last_slice = z_slices_u64.checked_sub(1)?.checked_mul(slice_bytes)?;
                    let last_row = y_rows_u64.checked_sub(1)?.checked_mul(pitch64)?;
                    let min_needed = last_slice.checked_add(last_row)?.checked_add(row_bytes_u64)?;
                    if min_needed > total {
                        return None;
                    }
                    let sub_packed = row_bytes_u64.checked_mul(y_rows_u64)?.checked_mul(z_slices_u64)?;
                    let row_bytes = usize::try_from(row_bytes_u64).ok()?;
                    let y_rows = usize::try_from(y_rows_u64).ok()?;
                    let z_slices = usize::try_from(z_slices_u64).ok()?;
                    let slice_rows = usize::try_from(slice_rows_u64).ok()?;
                    let src_pitch = usize::try_from(fp.row_pitch).ok()?;
                    let rows = BackRows {
                        x_bytes: 0,
                        row_bytes,
                        y_start: 0,
                        y_rows,
                        z_start: 0,
                        z_slices,
                        slice_rows,
                        src_pitch,
                        dst_pitch: row_bytes,
                    };
                    if rows.bytes() as u64 != sub_packed {
                        return None;
                    }
                    Some((row_bytes, sub_packed, rows))
                })();
                let Some((row_bytes, sub_packed, rows)) = validated else {
                    reject = Some((
                        v1::UnsupportedBindingReason::UnsupportedImageFormat,
                        "invalid_copyable_footprint".to_owned(),
                    ));
                    break 'sub;
                };
                view_total_packed = view_total_packed.saturating_add(sub_packed);
                let dedup_key = (t.texture.image(), mip, slice, t.plane);
                let stage_plan = if !within_pass_tex_dedup.contains_key(&dedup_key)
                    && sim_seen.insert(dedup_key)
                {
                    let cache_key = blob_cache::CachedTextureKey {
                        image: t.texture.image(),
                        mip,
                        slice,
                        plane: t.plane,
                    };
                    if let (Some(captured_gen), Some(store)) = (tex_eligible_gen, blob_store.as_ref())
                        && let Some(sha256) = host.micro_capture.blob_cache().lookup_texture(
                            cache_key,
                            captured_gen,
                            sub_packed,
                            store,
                        )
                    {
                        sim_logical_packed = sim_logical_packed.saturating_add(sub_packed);
                        cached_hits = cached_hits.saturating_add(1);
                        SubresourceStagePlan::Cached(sha256)
                    } else {
                        let align = lcm_u64(512, u64::from(block.bytes)).max(512);
                        let aligned = sim_staging.checked_next_multiple_of(align);
                        let next_staging = aligned.and_then(|o| o.checked_add(total));
                        let next_dirty_packed = sim_dirty_packed.checked_add(sub_packed);
                        let (Some(off), Some(end_staging), Some(end_dirty_packed)) =
                            (aligned, next_staging, next_dirty_packed)
                        else {
                            reject = Some((
                                v1::UnsupportedBindingReason::PassCapExceeded,
                                "texture_pass_cap_overflow".to_owned(),
                            ));
                            break 'sub;
                        };
                        if end_staging > cap || end_dirty_packed > cap {
                            reject = Some((
                                v1::UnsupportedBindingReason::PassCapExceeded,
                                "texture_exceeds_pass_cap".to_owned(),
                            ));
                            break 'sub;
                        }
                        sim_staging = end_staging;
                        sim_dirty_packed = end_dirty_packed;
                        sim_logical_packed = sim_logical_packed.saturating_add(sub_packed);
                        SubresourceStagePlan::Stage(off)
                    }
                } else {
                    SubresourceStagePlan::WithinPassDup
                };
                sub_plans.push(PlannedSubresource {
                    mip,
                    slice,
                    sub_idx,
                    width,
                    height,
                    depth,
                    row_bytes,
                    sub_packed,
                    original_layout,
                    bracket_mode,
                    fp,
                    rows,
                    plan: stage_plan,
                });
            }
        }

        if let Some((reason, detail)) = reject {
            if reason == v1::UnsupportedBindingReason::PassCapExceeded {
                truncated_by_pass_cap = true;
            }
            push_unsupported(
                &mut unsupported_bindings,
                &mut unsupported_details,
                UnsupportedBindingEntry {
                    stage: t.stage,
                    source: t.source,
                    root_slot: t.root_slot,
                    table_slot_offset: t.table_slot_offset,
                    reason,
                    title_gpu_va: t.title_gpu_va,
                    requested_bytes: view_total_packed,
                    dxgi_format: desc.format.0,
                    sample_count: desc.sample_desc.count,
                    detail,
                },
            );
            continue;
        }

        if bindings.len().saturating_add(sub_plans.len()) > limits.max_bindings_per_sample {
            tracing::warn!(
                pipeline_id = plan.pipeline_id,
                pipeline_name = %plan.pipeline_name,
                targeted,
                bindings = bindings.len(),
                adding = sub_plans.len(),
                max_bindings = limits.max_bindings_per_sample,
                reason = "pass_cap_exceeded_subresources",
                "micro_capture: pass skipped"
            );
            let _ =
                recorder::record_input_drop_for(plan.session_id, InputDropReason::PassCapExceeded);
            return false;
        }
        staging_cursor = sim_staging;
        dirty_packed_total = sim_dirty_packed;
        logical_packed_total = sim_logical_packed;
        let tex_image = t.texture.image();
        let view_dxgi_format = t.view_dxgi_format;
        let host_tex_weak = match &t.texture {
            CapturedTexture::Host(tex) => Some(Arc::downgrade(tex)),
            CapturedTexture::Event { .. } => None,
        };
        let needs_retain = sub_plans
            .iter()
            .any(|sp| matches!(sp.plan, SubresourceStagePlan::Stage(_)));
        if needs_retain {
            retained_textures.push(t.texture);
        }
        for sp in sub_plans {
            let binding_idx = bindings.len();
            let dedup_key = (tex_image, sp.mip, sp.slice, t.plane);
            let blob_sha256 = if let Some(entry) = within_pass_tex_dedup.get(&dedup_key) {
                match *entry {
                    WithinPassEntry::Cached(sha) => sha.to_vec(),
                    WithinPassEntry::Staged(slice_idx) => {
                        slices[slice_idx].binding_indices.push(binding_idx);
                        Vec::new()
                    }
                }
            } else {
                match sp.plan {
                    SubresourceStagePlan::Cached(sha256) => {
                        within_pass_tex_dedup.insert(dedup_key, WithinPassEntry::Cached(sha256));
                        sha256.to_vec()
                    }
                    SubresourceStagePlan::Stage(staging_offset) => {
                        let slice_idx = slices.len();
                        let cache_candidate = match (tex_eligible_gen, host_tex_weak.as_ref()) {
                            (Some(captured_gen), Some(weak)) => Some(CacheCandidate::Texture {
                                key: blob_cache::CachedTextureKey {
                                    image: tex_image,
                                    mip: sp.mip,
                                    slice: sp.slice,
                                    plane: t.plane,
                                },
                                tex: Weak::clone(weak),
                                captured_gen,
                                byte_len: sp.sub_packed,
                            }),
                            _ => None,
                        };
                        slices.push(StagedBindingSlice {
                            binding_indices: vec![binding_idx],
                            kind: StagedSliceKind::Texture { staging_offset, rows: sp.rows },
                            cache_candidate,
                        });
                        within_pass_tex_dedup.insert(dedup_key, WithinPassEntry::Staged(slice_idx));
                        if sp.bracket_mode == TextureBracketMode::LayoutFreeGlobalOnly {
                            need_layout_free_global_barrier = true;
                        }
                        tex_copies.push(PlannedTextureCopy {
                            image: tex_image,
                            mip: sp.mip,
                            slice: sp.slice,
                            plane: t.plane,
                            sub_idx: sp.sub_idx,
                            footprint: PlacedSubresourceFootprint {
                                offset: staging_offset,
                                footprint: sp.fp,
                            },
                            bracket_mode: sp.bracket_mode,
                            both_ds_aspects: shape.host_aspects == HostAspects::DepthStencil && !shape.split_ds_layouts,
                            guest_planes: shape.guest_planes,
                        });
                        Vec::new()
                    }
                    SubresourceStagePlan::WithinPassDup => {
                        unreachable!("within-pass duplicate must already exist in within_pass_tex_dedup");
                    }
                }
            };
            bindings.push(v1::BoundResourceInput {
                stage: t.stage as i32,
                source: t.source as i32,
                resource_kind: res_kind as i32,
                root_slot: t.root_slot,
                table_slot_offset: t.table_slot_offset,
                writable_uav: t.writable_uav,
                title_gpu_va: t.title_gpu_va,
                byte_offset: 0,
                byte_len: sp.sub_packed,
                blob_sha256,
                dxgi_format: desc.format.0,
                width: sp.width,
                height: sp.height,
                depth_or_layers: sp.depth,
                mip_level: sp.mip,
                array_slice: sp.slice,
                row_pitch: sp.row_bytes as u32,
                sample_count: desc.sample_desc.count,
                original_layout: sp.original_layout,
                sampler_words: Vec::new(),
                view_mip_count: t.mip_count,
                view_layer_count: t.slice_count,
                view_dxgi_format,
                view_component_mapping: t.component_mapping,
                plane_slice: t.plane,
                resource_mip_levels: u32::from(desc.mip_levels),
                ..Default::default()
            });
        }
    }

    if bindings.len() > limits.max_bindings_per_sample
        || unsupported_bindings.len() > limits.max_unsupported_per_sample
        || slices.len() > limits.max_input_blobs
    {
        tracing::warn!(
            pipeline_id = plan.pipeline_id,
            pipeline_name = %plan.pipeline_name,
            targeted,
            bindings = bindings.len(),
            unsupported = unsupported_bindings.len(),
            slices = slices.len(),
            max_bindings = limits.max_bindings_per_sample,
            max_unsupported = limits.max_unsupported_per_sample,
            max_input_blobs = limits.max_input_blobs,
            reason = "pass_cap_exceeded_bindings",
            "micro_capture: pass skipped"
        );
        let _ = recorder::record_input_drop_for(plan.session_id, InputDropReason::PassCapExceeded);
        return false;
    }

    let has_content = !bindings.is_empty()
        || !unsupported_bindings.is_empty()
        || plan.records.is_some();
    if !has_content {
        warn_targeted_skip(targeted, plan.pipeline_id, &plan.pipeline_name, "no_capturable_content");
        return false;
    }

    if budget_mode && !targeted && frame_budget_mode_active() {
        let now = frame_now();
        let mut state = SESSION_STATE.lock().unwrap_or_else(|e| e.into_inner());
        if !state.frame_budget.admit_dirty(now, dirty_packed_total) {
            if state.frame_budget.dirty_budget_spent {
                BUDGET_SPENT_FRAME.store(now, Ordering::Release);
            }
            tracing::warn!(
                pipeline_id = plan.pipeline_id,
                pipeline_name = %plan.pipeline_name,
                dirty_bytes = dirty_packed_total,
                frame_dirty_bytes = state.frame_budget.frame_dirty_bytes,
                max_dirty_bytes = state.frame_budget.max_dirty_bytes_per_frame,
                live_slots = resource_heap_slots,
                reason = "frame_budget_dirty_exceeded",
                "micro_capture: pass skipped"
            );
            return false;
        }
        state.frame_budget.record_capture(now, dirty_packed_total);
        if state.frame_budget.dirty_budget_spent {
            BUDGET_SPENT_FRAME.store(now, Ordering::Release);
        }
        quota_guard.budget_charge = Some((now, dirty_packed_total));
    }

    let pixels_at = pixels_wanted.then(|| staging_cursor.next_multiple_of(pixels::ANSWER_BYTES));
    if let Some(at) = pixels_at {
        staging_cursor = at + pixels::ANSWER_BYTES;
    }
    let staging = if staging_cursor > 0 {
        let alloc_res = match host.try_allocate_micro_capture_staging_admitted(
            &op_guard,
            backend,
            staging_cursor,
        ) {
            Err(StagingAllocError::PoolFull) if uncapped_override => {
                tracing::warn!(
                    pipeline_id = plan.pipeline_id,
                    pipeline_name = %plan.pipeline_name,
                    staging_bytes = staging_cursor,
                    pool_cap_bytes = host.micro_capture.pool_cap_bytes(),
                    live_slots = resource_heap_slots,
                    "micro_capture: staging pool full for uncapped pass, falling back to unpooled staging"
                );
                host.micro_capture
                    .try_allocate_unpooled_staging(&op_guard, backend, staging_cursor)
            }
            other => other,
        };
        match alloc_res {
            Ok(lease) => Some(lease),
            Err(StagingAllocError::PoolFull) => {
                tracing::warn!(
                    pipeline_id = plan.pipeline_id,
                    pipeline_name = %plan.pipeline_name,
                    targeted,
                    staging_bytes = staging_cursor,
                    pool_cap_bytes = host.micro_capture.pool_cap_bytes(),
                    live_slots = resource_heap_slots,
                    reason = "staging_pool_full",
                    "micro_capture: pass skipped"
                );
                let _ = recorder::record_input_drop_for(
                    plan.session_id,
                    InputDropReason::StagingPoolFull,
                );
                return false;
            }
            Err(StagingAllocError::BackendFailed) => {
                tracing::warn!(
                    pipeline_id = plan.pipeline_id,
                    pipeline_name = %plan.pipeline_name,
                    targeted,
                    staging_bytes = staging_cursor,
                    live_slots = resource_heap_slots,
                    reason = "staging_alloc_failed",
                    "micro_capture: pass skipped"
                );
                let _ = recorder::record_input_drop_for(
                    plan.session_id,
                    InputDropReason::ReadbackFailed,
                );
                return false;
            }
        }
    } else {
        None
    };

    if !peek && plan.pair.as_ref().is_some_and(pairs::PairTicket::single) {
        pairs::note_copied(plan.op_token, staging_cursor);
    }

    let pixels = pixels_at.and_then(|at| pixels::PixelCount::new(backend, at));

    if truncated_by_pass_cap {
        tracing::warn!(
            pipeline_id = plan.pipeline_id,
            pipeline_name = %plan.pipeline_name,
            targeted,
            cap_bytes = cap,
            dirty_bytes = dirty_packed_total,
            live_slots = resource_heap_slots,
            reason = "truncated_by_pass_cap",
            "micro_capture: pass truncated"
        );
        let _ = recorder::record_input_drop_for(plan.session_id, InputDropReason::PassCapExceeded);
    }

    if resource_heap_slots > 0 {
        tracing::info!(
            pipeline_id = plan.pipeline_id,
            pipeline_name = %plan.pipeline_name,
            live_slots = resource_heap_slots,
            dirty_copies = buf_copies.len() + tex_copies.len(),
            cached_hits,
            dirty_mib = format_args!("{:.2}", dirty_packed_total as f64 / (1024.0 * 1024.0)),
            staging_mib = format_args!("{:.2}", staging_cursor as f64 / (1024.0 * 1024.0)),
            "micro_capture: planned ResourceHeap pass"
        );
    }

    for tex in &retained_textures {
        tex.retain_on(list);
    }

    if let Some(lease) = staging.as_ref() {
        let mut pre_globals = Vec::new();
        let mut post_globals = Vec::new();
        if need_layout_free_global_barrier || need_alias_global_barrier {
            pre_globals.push(GlobalBarrier {
                sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
                access: [BarrierAccess::COMMON.0, BarrierAccess::COMMON.0],
            });
            post_globals.push(GlobalBarrier {
                sync: [BarrierSync::COPY.0, BarrierSync::ALL.0],
                access: [BarrierAccess::COMMON.0, BarrierAccess::COMMON.0],
            });
        }
        let mut pre_tex = Vec::new();
        let mut post_tex = Vec::new();
        let mut seen_both_ds = Vec::new();
        for tc in &tex_copies {
            if let TextureBracketMode::Around(orig_layout) = tc.bracket_mode {
                if tc.both_ds_aspects {
                    let key = (tc.image, tc.mip, tc.slice);
                    if seen_both_ds.contains(&key) {
                        continue;
                    }
                    seen_both_ds.push(key);
                }
                let planes = if tc.both_ds_aspects { [0, tc.guest_planes] } else { [tc.plane, 1] };
                let [mut to, mut from] = crate::barriers::around(
                    tc.image,
                    [tc.mip, 1, tc.slice, 1, planes[0], planes[1]],
                    orig_layout,
                    crate::barriers::ACCESS_COPY_SOURCE,
                );
                if tc.both_ds_aspects {
                    // `orig_layout` is one plane's; the other's may allow writes, which must be flushed too.
                    (to.sync[0], to.access[0]) = (BarrierSync::ALL.0, BarrierAccess::COMMON.0);
                    (from.sync[1], from.access[1]) = (BarrierSync::ALL.0, BarrierAccess::COMMON.0);
                }
                pre_tex.push(TextureBarrier {
                    sync: to.sync,
                    access: to.access,
                    layout: to.layout,
                    image: to.image,
                    sub: to.sub,
                    discard: false,
                });
                post_tex.push(TextureBarrier {
                    sync: from.sync,
                    access: from.access,
                    layout: from.layout,
                    image: from.image,
                    sub: from.sub,
                    discard: false,
                });
            }
        }
        let mut pre_buf = Vec::with_capacity(buf_copies.len());
        let mut post_buf = Vec::with_capacity(buf_copies.len() + 1);
        for bc in &buf_copies {
            pre_buf.push(BufferBarrier {
                sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
                access: [BarrierAccess::COMMON.0, BarrierAccess::COPY_SOURCE.0],
                buffer: bc.src_buffer,
                offset: bc.src_offset,
                size: bc.byte_len,
            });
            post_buf.push(BufferBarrier {
                sync: [BarrierSync::COPY.0, BarrierSync::ALL.0],
                access: [BarrierAccess::COPY_SOURCE.0, BarrierAccess::COMMON.0],
                buffer: bc.src_buffer,
                offset: bc.src_offset,
                size: bc.byte_len,
            });
        }
        post_buf.push(BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::HOST.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::HOST_READ.0],
            buffer: lease.buffer(),
            offset: 0,
            size: lease.size_bytes(),
        });

        backend.cmd_barrier(cmd, &pre_globals, &pre_tex, &pre_buf);
        for bc in &buf_copies {
            backend.cmd_copy_buffer_region(
                cmd,
                lease.buffer(),
                bc.staging_offset,
                bc.src_buffer,
                bc.src_offset,
                bc.byte_len,
            );
        }
        for tc in &tex_copies {
            let dst = TextureCopyLocation::PlacedFootprint {
                buffer: lease.buffer(),
                footprint: tc.footprint,
            };
            let src = TextureCopyLocation::SubresourceIndex {
                image: tc.image,
                subresource: tc.sub_idx,
            };
            backend.cmd_copy_texture_region_host(cmd, &dst, [0, 0, 0], &src, None);
        }
        backend.cmd_barrier(cmd, &post_globals, &post_tex, &post_buf);
    }

    let mut stages = Vec::with_capacity(plan.stages.len());
    let mut stage_shader_hashes = Vec::with_capacity(plan.stages.len());
    for s in plan.stages {
        stage_shader_hashes.push(s.shader_hash);
        stages.push(v1::StageInputSnapshot {
            stage: s.stage as i32,
            shader_hash_id: 0,
            user_data: Vec::new(),
            inline_dwords: 0,
        });
    }

    let sample = v1::PipelineInputSample {
        timestamp_ns: recorder::elapsed_ns_for(plan.session_id).unwrap_or(0),
        frame_index: frame_now(),
        submission_id: 0,
        list_id: list.id(),
        pipeline_id: plan.pipeline_id,
        pipeline_name_id: 0,
        sample_index: 0,
        dispatch_kind: meta.dispatch_kind as i32,
        dispatch_args: meta.dispatch_args,
        topology: meta.topology,
        quad_bits: meta.quad_bits,
        stencil_ref: meta.stencil_ref,
        blend_constants: meta.blend_constants,
        pso_state_hash: meta.pso_state_hash,
        graphics_state: meta.graphics_state,
        pass_captured_bytes: logical_packed_total,
        truncated_by_pass_cap,
        stages,
        bindings,
        unsupported_bindings,
        depth_bounds: plan
            .depth_bounds
            .map(|(min, max)| vec![min, max])
            .unwrap_or_default(),
        raster_area: plan.raster_area,
        pair: plan.pair.as_ref().map(pairs::PairTicket::link),
        touched_heap_slots: None,
        records: plan.records,
        null_heap_slots: Vec::new(),
    };

    quota_guard.commit_recorded(staging.is_some());
    if sample.pair.is_some() {
        hand_over_pair(plan.op_token);
    }
    list.push_micro_capture(PendingMicroCapture {
        peek,
        pixels,
        op_token: plan.op_token,
        session_id: plan.session_id,
        pipeline_id: plan.pipeline_id,
        quota_active: true,
        cancelled: false,
        targeted,
        blob_dir,
        staging,
        slices,
        pipeline_name: plan.pipeline_name,
        stage_shader_hashes,
        unsupported_details,
        sample,
    });
    true
}

#[cfg(test)]
pub(crate) fn lock_session_test() -> MutexGuard<'static, ()> {
    crate::cardzones::veprof_test_lock()
}

#[cfg(test)]
#[cfg(test)]
pub(crate) fn reset_session_for_test() {
    pairs::stop();
    MICRO_CAPTURE_ACTIVE.store(false, Ordering::Release);
    CAPTURE_WINDOW_OPEN.store(false, Ordering::Release);
    TARGETED_FILTER_ACTIVE.store(false, Ordering::Release);
    FRAME_BUDGET_MODE.store(true, Ordering::Release);
    BUDGET_SPENT_FRAME.store(u64::MAX, Ordering::Release);
    LEGACY_PACER_FOR_TEST.store(false, Ordering::Release);
    ACTIVE_SESSION_ID.store(0, Ordering::Release);
    TEST_FRAME.store(u64::MAX, Ordering::Relaxed);
    FAIL_PACER_SPAWN.store(false, Ordering::Relaxed);
    stop_pacer();
    join_stopped_pacers_for_test();
    let mut state = SESSION_STATE.lock().unwrap_or_else(|e| e.into_inner());
    *state = SessionState::new();
    drop(state);
    BLOB_CACHE_EPOCH.fetch_add(1, Ordering::AcqRel);
    ACTIVE_OP_STACK.with(|stack| stack.borrow_mut().clear());
    ACTIVE_OP_DEPTH.with(|depth| depth.set(0));
    if let Some(host) = super::host_if_initialized() {
        host.sync_probe_session(0);
    }
}

#[cfg(test)]
pub(crate) fn advance_frame_for_test(frames: u64) {
    let cur = TEST_FRAME.load(Ordering::Relaxed);
    TEST_FRAME.store(if cur == u64::MAX { frames } else { cur + frames }, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn bind_slow_path_entries_for_test() -> u64 {
    BIND_SLOW_PATH_ENTRIES.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn round_for_test() -> u32 {
    SESSION_STATE.lock().unwrap_or_else(|e| e.into_inner()).round
}

#[cfg(test)]
pub(crate) fn pacer_live_for_test() -> usize {
    PACER_LIVE.load(Ordering::Acquire)
}

#[cfg(test)]
pub(crate) fn test_pipeline_id(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)) | 1
}

#[cfg(test)]
pub(crate) fn fail_next_pacer_spawn_for_test() {
    FAIL_PACER_SPAWN.store(true, Ordering::Release);
}

#[cfg(test)]
pub(crate) fn producer_admits_for_test() -> u64 {
    PRODUCER_ADMITS.load(Ordering::Acquire)
}

#[cfg(test)]
pub(crate) fn pacer_tick_for_test() -> bool {
    pacer_tick(ACTIVE_SESSION_ID.load(Ordering::Acquire))
}

#[cfg(test)]
pub(crate) fn join_stopped_pacers_for_test() -> usize {
    let stopped = std::mem::take(&mut *STOPPED_PACERS.lock().unwrap_or_else(|e| e.into_inner()));
    let n = stopped.len();
    for handle in stopped {
        handle.join().expect("pacer thread exits cleanly");
    }
    n
}

#[cfg(test)]
pub(crate) fn record_claimed_for_test(
    host: &Host,
    backend: &'static dyn HostBackend,
    list: &HostList,
    cmd: CmdListHandle,
    plan: ObservedBindPlan,
    meta: DispatchCaptureMeta,
) -> bool {
    claim_window_for_test(plan.session_id, plan.op_token);
    plan_and_record_pass_capture(host, backend, list, cmd, plan, meta)
}

#[cfg(test)]
pub(crate) fn enable_legacy_pacer_for_test() {
    LEGACY_PACER_FOR_TEST.store(true, Ordering::Release);
    FRAME_BUDGET_MODE.store(false, Ordering::Release);
}

#[cfg(test)]
pub(crate) fn set_frame_budget_for_test(budget: FrameBudget) {
    let mut state = SESSION_STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.frame_budget = budget;
    BUDGET_SPENT_FRAME.store(u64::MAX, Ordering::Release);
}

#[cfg(test)]
pub(crate) fn claim_window_for_test(session_id: u64, op_token: u64) {
    let mut state = SESSION_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let claim = WindowClaim { session_id, op_token, recorded: false, gpu_copies: false };
    if state.has_hash_filter() {
        state.targeted_claims.get_or_insert_with(HashMap::new).insert(op_token, claim);
    } else {
        state.frame_budget_mode = false;
        FRAME_BUDGET_MODE.store(false, Ordering::Release);
        CAPTURE_WINDOW_OPEN.store(false, Ordering::Release);
        state.claim = Some(claim);
    }
}

#[cfg(test)]
pub(super) mod test_support {
    use std::collections::{HashMap, VecDeque};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Mutex};

    use vesuvite_gpu_abi::{
        AccelStructBuild, AccelStructCopyMode, AccelStructHandle, AccelStructInputs,
        AccelStructLevel, AccelStructPrebuildInfo, BackendError, BackendResult, Box3d,
        BufferBarrier, BufferId, BufferSrvDesc, BufferUavDesc, CardComparePassDesc,
        CardFetchPassDesc, CbvDesc, ClearValue, CmdListHandle, CmdSigHandle, ComputePipelineDesc,
        CountPiece, CountSum, DescHeapHandle, DescHeapInfo, DescHeapKind, DeviceCapabilities,
        DrawRecord, DsvDesc, DxgiFormat, FenceHandle, FrameGenCaps, FrameGenCreateDesc,
        FrameGenEvalDesc,
        FrameGenHandle, GlobalBarrier, GraphicsPipelineDesc, HeapId, HostBackend, ImageId,
        ImageSrvDesc, ImageUavDesc, IndexBufferView, IndirectClampParams, IndirectKind,
        LatencyMarkerKind, LegacyBarrier, MemoryKind, MemoryPool, PipelineId,
        PlacedSubresourceFootprint, PresentStatus, ProbePipeline, QueryKind, QueryPoolHandle,
        QueryRefusals,
        QueueKind, Rect, ReservationBook, ResourceDesc, RtInstancesPassDesc, RtPostbuildInfoKind,
        RtTrianglesPassDesc, RtvDesc, SamplerDesc, SparseBindOp, StreamedAllocInfo, StreamedStats,
        SubmitReservation, SubresourceFootprint, SwapchainHandle, TextureBarrier,
        TextureCopyLocation, UpscalerCaps, UpscalerCreateDesc, UpscalerEvalDesc, UpscalerHandle,
        VertexBufferView, VideoMemoryInfo, Viewport, effective_mip_levels, format_geometry,
    };
    use vesuvite_perf_format::{ReadCapture, read_capture_strict_file, recorder, v1};

    pub(in super::super) struct SessionTestGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl SessionTestGuard {
        pub(in super::super) fn new() -> Self {
            let lock = super::lock_session_test();
            super::install_recorder_hook();
            super::reset_session_for_test();
            Self { _lock: lock }
        }
    }

    impl Drop for SessionTestGuard {
        fn drop(&mut self) {
            let sid = recorder::session_id();
            if sid != 0 {
                let _ = recorder::finish_for(sid, "test_drop");
            }
            super::reset_session_for_test();
        }
    }

    pub(in super::super) struct TempBlobDir {
        dir: PathBuf,
        path: PathBuf,
    }

    impl TempBlobDir {
        pub(in super::super) fn blob_dir(&self) -> PathBuf {
            vesuvite_perf_format::resolve_blob_dir(Some(&self.path))
                .unwrap_or_else(|| self.dir.join("blobs"))
        }

        pub(in super::super) fn store(&self) -> vesuvite_perf_format::BlobStore {
            vesuvite_perf_format::BlobStore::new(self.blob_dir())
        }

        pub(in super::super) fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempBlobDir {
        fn drop(&mut self) {
            if !self.dir.as_os_str().is_empty() {
                let _ = std::fs::remove_dir_all(&self.dir);
            }
        }
    }

    pub(in super::super) struct TempVeprof {
        dir: PathBuf,
        path: PathBuf,
        guard: Option<recorder::RecorderGuard>,
    }

    impl TempVeprof {
        pub(in super::super) fn start(
            pipeline_inputs: Option<v1::PipelineInputConfig>,
        ) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(1);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "vesuvite-mc-test-{}-{seq}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp veprof dir");
            let path = dir.join("capture.veprof");
            let header = v1::RunHeader {
                pipeline_inputs,
                ..Default::default()
            };
            let guard = recorder::init_path(&path, header).expect("start temp veprof session");
            Self { dir, path, guard: Some(guard) }
        }

        pub(in super::super) fn session_id(&self) -> u64 {
            self.guard.as_ref().map_or(0, recorder::RecorderGuard::session_id)
        }

        pub(in super::super) fn blob_dir(&self) -> PathBuf {
            vesuvite_perf_format::resolve_blob_dir(Some(&self.path))
                .unwrap_or_else(|| self.dir.join("blobs"))
        }

        pub(in super::super) fn finish_and_read_strict(self) -> ReadCapture {
            self.finish_and_read_strict_with_store().0
        }

        pub(in super::super) fn finish_and_read_strict_with_store(
            mut self,
        ) -> (ReadCapture, TempBlobDir) {
            let id = self.session_id();
            if let Some(drain) = recorder::begin_drain_for(id) {
                let _ = drain.input_dropped_total();
                drain.finish("test_done").expect("finish drain");
            }
            self.guard = None;
            let read = read_capture_strict_file(&self.path).expect("strict read temp veprof");
            let dir = std::mem::take(&mut self.dir);
            let path = std::mem::take(&mut self.path);
            (read, TempBlobDir { dir, path })
        }
    }

    impl Drop for TempVeprof {
        fn drop(&mut self) {
            if let Some(guard) = self.guard.take() {
                drop(guard);
            }
            if !self.dir.as_os_str().is_empty() {
                let _ = std::fs::remove_dir_all(&self.dir);
            }
        }
    }

    struct MockBook {
        next_serial: AtomicU64,
    }

    impl ReservationBook for MockBook {
        fn book_id(&self) -> u64 {
            42
        }

        fn commit(&self, _line: u8, _serials: &[u64], _tracked: Option<(FenceHandle, u64)>) {}

        fn cancel(&self, _line: u8, _serial: u64) {}
    }

    pub(in super::super) struct MockMicroCaptureBackend {
        next_buf: AtomicU32,
        next_cmd: AtomicU32,
        next_heap: AtomicU32,
        next_fence: AtomicU32,
        next_compute_pipeline: AtomicU32,
        next_probe_pipeline: AtomicU32,
        next_gpu_va: AtomicU64,
        pub(in super::super) allow_e2e: AtomicBool,
        pub(in super::super) shut_down: AtomicBool,
        pub(in super::super) total_calls: AtomicUsize,
        pub(in super::super) calls_after_shutdown: AtomicUsize,
        pub(in super::super) create_buffer_calls: AtomicUsize,
        pub(in super::super) map_calls: AtomicUsize,
        pub(in super::super) wait_idle_calls: AtomicUsize,
        pub(in super::super) wait_idle_advances_fences: AtomicBool,
        pub(in super::super) fail_create_buffer: AtomicBool,
        pub(in super::super) fail_map: AtomicBool,
        pub(in super::super) fail_probe_pipeline: AtomicBool,
        pub(in super::super) use_async_reservations: AtomicBool,
        book: Arc<MockBook>,
        buffers: Mutex<HashMap<BufferId, Vec<u8>>>,
        buffer_sizes: Mutex<HashMap<BufferId, u64>>,
        buffer_vas: Mutex<HashMap<BufferId, u64>>,
        buffer_flags: Mutex<HashMap<BufferId, u32>>,
        pub(in super::super) resident_bytes: AtomicU64,
        pub(in super::super) peak_resident_bytes: AtomicU64,
        pub(in super::super) destroyed_buffers: Mutex<Vec<BufferId>>,
        pub(in super::super) destroyed_pipelines: Mutex<Vec<PipelineId>>,
        cmd_buf_copies: Mutex<HashMap<CmdListHandle, Vec<(BufferId, u64, BufferId, u64, u64)>>>,
        pub(in super::super) probe_pipeline_calls: Mutex<Vec<(u64, u32)>>,
        pub(in super::super) probe_static_slots: Mutex<Vec<u32>>,
        destroy_gate: Mutex<Option<(Arc<Barrier>, Arc<Barrier>)>>,
        device_removed: Mutex<Option<String>>,
        images: Mutex<HashMap<ImageId, ResourceDesc>>,
        /// Replaces the bare default capabilities, for real shaders.
        pub(in super::super) caps: Mutex<Option<DeviceCapabilities>>,
        completed_fences: Mutex<HashMap<FenceHandle, u64>>,
        completed_serials: Mutex<[u64; 3]>,
        submit_results: Mutex<VecDeque<BackendResult<()>>>,
        on_submit: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
        on_fence_wait: Mutex<Option<Arc<dyn Fn(FenceHandle, u64) + Send + Sync>>>,
        on_map: Mutex<Option<Arc<dyn Fn(BufferId) + Send + Sync>>>,
        pub(in super::super) barriers:
            Mutex<Vec<(Vec<GlobalBarrier>, Vec<TextureBarrier>, Vec<BufferBarrier>)>>,
        pub(in super::super) buf_copies: Mutex<Vec<(BufferId, u64, BufferId, u64, u64)>>,
        pub(in super::super) tex_copies: Mutex<Vec<(TextureCopyLocation, TextureCopyLocation)>>,
    }

    impl MockMicroCaptureBackend {
        fn build(allow_e2e: bool) -> Box<Self> {
            Box::new(Self {
                next_buf: AtomicU32::new(100),
                next_cmd: AtomicU32::new(1),
                next_heap: AtomicU32::new(1),
                next_fence: AtomicU32::new(1),
                next_compute_pipeline: AtomicU32::new(1000),
                next_probe_pipeline: AtomicU32::new(5000),
                next_gpu_va: AtomicU64::new(0x1_0000_0000),
                allow_e2e: AtomicBool::new(allow_e2e),
                shut_down: AtomicBool::new(false),
                total_calls: AtomicUsize::new(0),
                calls_after_shutdown: AtomicUsize::new(0),
                create_buffer_calls: AtomicUsize::new(0),
                map_calls: AtomicUsize::new(0),
                wait_idle_calls: AtomicUsize::new(0),
                wait_idle_advances_fences: AtomicBool::new(false),
                fail_create_buffer: AtomicBool::new(false),
                fail_map: AtomicBool::new(false),
                fail_probe_pipeline: AtomicBool::new(false),
                use_async_reservations: AtomicBool::new(false),
                book: Arc::new(MockBook { next_serial: AtomicU64::new(0) }),
                buffers: Mutex::new(HashMap::new()),
                buffer_sizes: Mutex::new(HashMap::new()),
                buffer_vas: Mutex::new(HashMap::new()),
                buffer_flags: Mutex::new(HashMap::new()),
                resident_bytes: AtomicU64::new(0),
                peak_resident_bytes: AtomicU64::new(0),
                destroyed_buffers: Mutex::new(Vec::new()),
                destroyed_pipelines: Mutex::new(Vec::new()),
                cmd_buf_copies: Mutex::new(HashMap::new()),
                probe_pipeline_calls: Mutex::new(Vec::new()),
                probe_static_slots: Mutex::new(Vec::new()),
                destroy_gate: Mutex::new(None),
                device_removed: Mutex::new(None),
                images: Mutex::new(HashMap::new()),
                caps: Mutex::new(None),
                completed_fences: Mutex::new(HashMap::new()),
                completed_serials: Mutex::new([0; 3]),
                submit_results: Mutex::new(VecDeque::new()),
                on_submit: Mutex::new(None),
                on_fence_wait: Mutex::new(None),
                on_map: Mutex::new(None),
                barriers: Mutex::new(Vec::new()),
                buf_copies: Mutex::new(Vec::new()),
                tex_copies: Mutex::new(Vec::new()),
            })
        }

        pub(in super::super) fn new_leaked() -> &'static Self {
            Box::leak(Self::build(false))
        }

        pub(in super::super) fn install_e2e_global() -> &'static Self {
            let boxed = Self::build(true);
            let ptr: *const Self = &*boxed;
            crate::backend::install_backend(boxed);
            // SAFETY: install_backend leaks the Box<dyn HostBackend> into a process-global OnceLock.
            unsafe { &*ptr }
        }

        fn note_call(&self) {
            self.total_calls.fetch_add(1, Ordering::SeqCst);
            if self.shut_down.load(Ordering::SeqCst) {
                self.calls_after_shutdown.fetch_add(1, Ordering::SeqCst);
            }
        }

        pub(in super::super) fn register_image(&self, id: ImageId, desc: ResourceDesc) {
            self.images.lock().unwrap().insert(id, desc);
        }

        pub(in super::super) fn write_buffer(&self, id: BufferId, offset: usize, data: &[u8]) {
            let mut map = self.buffers.lock().unwrap();
            let buf = map.get_mut(&id).expect("buffer exists");
            buf[offset..offset + data.len()].copy_from_slice(data);
        }

        pub(in super::super) fn fill_buffer(&self, id: BufferId, byte: u8) {
            let mut map = self.buffers.lock().unwrap();
            let buf = map.get_mut(&id).expect("buffer exists");
            buf.fill(byte);
        }

        pub(in super::super) fn destroy_count(&self, id: BufferId) -> usize {
            self.destroyed_buffers
                .lock()
                .unwrap()
                .iter()
                .filter(|&&b| b == id)
                .count()
        }

        pub(in super::super) fn set_destroy_gate(&self, entered: Arc<Barrier>, release: Arc<Barrier>) {
            *self.destroy_gate.lock().unwrap() = Some((entered, release));
        }

        pub(in super::super) fn set_device_removed(&self, reason: Option<&str>) {
            *self.device_removed.lock().unwrap() = reason.map(str::to_owned);
        }

        pub(in super::super) fn set_fence_completed(&self, fence: FenceHandle, val: u64) {
            self.completed_fences.lock().unwrap().insert(fence, val);
        }

        pub(in super::super) fn set_completed_serials(&self, serials: [u64; 3]) {
            *self.completed_serials.lock().unwrap() = serials;
        }

        pub(in super::super) fn push_submit_result(&self, res: BackendResult<()>) {
            self.submit_results.lock().unwrap().push_back(res);
        }

        pub(in super::super) fn set_on_submit(&self, cb: impl Fn() + Send + Sync + 'static) {
            *self.on_submit.lock().unwrap() = Some(Arc::new(cb));
        }

        pub(in super::super) fn set_on_fence_wait(
            &self,
            cb: impl Fn(FenceHandle, u64) + Send + Sync + 'static,
        ) {
            *self.on_fence_wait.lock().unwrap() = Some(Arc::new(cb));
        }

        pub(in super::super) fn set_on_map(&self, cb: Option<Arc<dyn Fn(BufferId) + Send + Sync>>) {
            *self.on_map.lock().unwrap() = cb;
        }

        pub(in super::super) fn shutdown_backend(&self) {
            self.shut_down.store(true, Ordering::SeqCst);
        }
    }

    impl HostBackend for MockMicroCaptureBackend {
        fn capabilities(&self) -> DeviceCapabilities {
            self.note_call();
            if let Some(caps) = *self.caps.lock().unwrap() {
                return caps;
            }
            let mut caps = DeviceCapabilities::default();
            if self.allow_e2e.load(Ordering::Acquire) {
                caps.null_descriptor = true;
                caps.mesh_shaders = true;
                caps.max_compute_work_group_count = [65535, 65535, 65535];
            }
            caps
        }
        fn format_supports_rt_uav(&self, _: DxgiFormat) -> bool {
            self.note_call();
            false
        }
        fn format_supports_typed_uav_load(&self, _: DxgiFormat) -> bool {
            self.note_call();
            false
        }
        fn video_memory_info(&self) -> Option<VideoMemoryInfo> {
            self.note_call();
            None
        }
        fn device_removed_reason(&self) -> Option<String> {
            self.note_call();
            self.device_removed.lock().unwrap().clone()
        }
        fn set_buffer_debug_name(&self, _: BufferId, _: &str) {
            self.note_call();
        }
        fn set_image_debug_name(&self, _: ImageId, _: &str) {
            self.note_call();
        }
        fn set_pipeline_debug_name(&self, _: PipelineId, _: &str) {
            self.note_call();
        }
        fn flush_debug_messages(&self) {
            self.note_call();
        }
        fn wait_idle(&self) {
            self.note_call();
            self.wait_idle_calls.fetch_add(1, Ordering::SeqCst);
            if self.wait_idle_advances_fences.load(Ordering::Acquire) {
                for v in self.completed_fences.lock().unwrap().values_mut() {
                    *v = u64::MAX / 2;
                }
                *self.completed_serials.lock().unwrap() = [u64::MAX / 2; 3];
            }
        }
        fn create_heap(&self, _: MemoryKind, _: MemoryPool, _: u64, _: bool) -> BackendResult<HeapId> {
            self.note_call();
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_heap(&self, _: HeapId) {
            self.note_call();
        }
        fn create_buffer(
            &self,
            _: MemoryKind,
            _: MemoryPool,
            size: u64,
            uav: bool,
            _: bool,
        ) -> BackendResult<BufferId> {
            self.note_call();
            self.create_buffer_calls.fetch_add(1, Ordering::SeqCst);
            if self.fail_create_buffer.load(Ordering::Acquire) {
                return Err(BackendError::Other("mock create_buffer failed".into()));
            }
            let id = BufferId::from_parts(self.next_buf.fetch_add(1, Ordering::Relaxed), 1);
            let alloc_len = if self.allow_e2e.load(Ordering::Acquire) {
                size.max(16) as usize
            } else {
                (size as usize).min(2 * 1024 * 1024)
            };
            let stride = size.max(0x1_0000).next_multiple_of(0x1_0000);
            let gpu_va = self.next_gpu_va.fetch_add(stride, Ordering::Relaxed);
            self.buffers.lock().unwrap().insert(id, vec![0u8; alloc_len]);
            self.buffer_sizes.lock().unwrap().insert(id, size);
            self.buffer_vas.lock().unwrap().insert(id, gpu_va);
            self.buffer_flags.lock().unwrap().insert(id, if uav { 0x4 } else { 0 });
            let cur = self.resident_bytes.fetch_add(size, Ordering::SeqCst) + size;
            self.peak_resident_bytes.fetch_max(cur, Ordering::SeqCst);
            Ok(id)
        }
        fn create_placed_buffer(&self, _: HeapId, _: u64, _: u64, _: bool) -> BackendResult<BufferId> {
            self.note_call();
            Err(BackendError::Unsupported("mock".into()))
        }
        fn create_reserved_buffer(&self, _: u64, _: u32) -> BackendResult<BufferId> {
            self.note_call();
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.note_call();
            let gate = self.destroy_gate.lock().unwrap().take();
            if let Some((entered, release)) = gate {
                entered.wait();
                release.wait();
            }
            self.buffers.lock().unwrap().remove(&buffer);
            self.buffer_vas.lock().unwrap().remove(&buffer);
            self.buffer_flags.lock().unwrap().remove(&buffer);
            if let Some(sz) = self.buffer_sizes.lock().unwrap().remove(&buffer) {
                self.resident_bytes.fetch_sub(sz, Ordering::SeqCst);
            }
            self.destroyed_buffers.lock().unwrap().push(buffer);
        }
        fn buffer_gpu_address(&self, buffer: BufferId) -> u64 {
            self.note_call();
            self.buffer_vas.lock().unwrap().get(&buffer).copied().unwrap_or(0)
        }
        fn buffer_mapped_ptr(&self, buffer: BufferId) -> Option<*mut u8> {
            self.note_call();
            self.map_calls.fetch_add(1, Ordering::SeqCst);
            if let Some(cb) = self.on_map.lock().unwrap().clone() {
                cb(buffer);
            }
            if self.fail_map.load(Ordering::Acquire) {
                return None;
            }
            self.buffers.lock().unwrap().get_mut(&buffer).map(Vec::as_mut_ptr)
        }
        fn buffer_desc(&self, buffer: BufferId) -> ResourceDesc {
            self.note_call();
            if !self.allow_e2e.load(Ordering::Acquire) {
                return ResourceDesc::default();
            }
            let width = self.buffer_sizes.lock().unwrap().get(&buffer).copied().unwrap_or(0);
            let flags = self.buffer_flags.lock().unwrap().get(&buffer).copied().unwrap_or(0);
            if width == 0 {
                ResourceDesc::default()
            } else {
                ResourceDesc { dimension: 1, width, flags, ..ResourceDesc::default() }
            }
        }
        fn queue_bind_sparse(
            &self,
            _: QueueKind,
            _: &[SparseBindOp],
            _: Option<(FenceHandle, u64)>,
            _: Option<(FenceHandle, u64)>,
        ) -> BackendResult<()> {
            self.note_call();
            Ok(())
        }
        fn create_image(
            &self,
            _: MemoryPool,
            _: &ResourceDesc,
            _: u32,
            _: &[DxgiFormat],
            _: Option<ClearValue>,
        ) -> BackendResult<ImageId> {
            self.note_call();
            Err(BackendError::Unsupported("mock".into()))
        }
        fn create_placed_image(
            &self,
            _: HeapId,
            _: u64,
            _: &ResourceDesc,
            _: u32,
            _: &[DxgiFormat],
            _: Option<ClearValue>,
        ) -> BackendResult<ImageId> {
            self.note_call();
            Err(BackendError::Unsupported("mock".into()))
        }
        fn alloc_streamed_image(
            &self,
            _: &ResourceDesc,
            _: u32,
            _: bool,
        ) -> BackendResult<(ImageId, StreamedAllocInfo)> {
            self.note_call();
            Err(BackendError::Unsupported("mock".into()))
        }
        fn streamed_allocator_stats(&self) -> Option<StreamedStats> {
            self.note_call();
            None
        }
        fn destroy_image(&self, _: ImageId) {
            self.note_call();
        }
        fn image_desc(&self, image: ImageId) -> ResourceDesc {
            self.note_call();
            self.images.lock().unwrap().get(&image).copied().unwrap_or_default()
        }
        fn resource_allocation_info(&self, _: &ResourceDesc) -> (u64, u64) {
            self.note_call();
            (0, 0)
        }
        fn alias_requirements(&self, _: &ResourceDesc, _: &[DxgiFormat]) -> Option<(u64, u64, u32)> {
            self.note_call();
            None
        }
        fn copyable_footprints(
            &self,
            desc: &ResourceDesc,
            first_sub: u32,
            num_subs: u32,
            base_offset: u64,
            out: &mut [PlacedSubresourceFootprint],
        ) -> u64 {
            self.note_call();
            let geom = format_geometry(desc.format);
            let mips = effective_mip_levels(desc).max(1);
            let layers = if desc.dimension == super::DIM_TEXTURE3D {
                1
            } else {
                u32::from(desc.depth_or_array_size).max(1)
            };
            let plane_subs = mips.saturating_mul(layers).max(1);
            let mut offset = base_offset;
            for i in 0..num_subs as usize {
                let sub = first_sub + i as u32;
                let plane = (sub / plane_subs) as usize;
                let (block, fp_format) = if let Some(gp) = geom.guest_plane.get(plane).and_then(|p| *p) {
                    (gp.block, gp.copy_format)
                } else if plane == 0 {
                    let Some(block) = geom.element else {
                        return 0;
                    };
                    (block, desc.format)
                } else {
                    return 0;
                };
                let mip = (sub % plane_subs) % mips;
                let w = ((desc.width as u32) >> mip).max(1);
                let h = (desc.height >> mip).max(1);
                let d = if desc.dimension == super::DIM_TEXTURE3D {
                    (u32::from(desc.depth_or_array_size) >> mip).max(1)
                } else {
                    1
                };
                let row_bytes = w.div_ceil(block.dim) * block.bytes;
                let row_pitch = row_bytes.next_multiple_of(256);
                let y_rows = h.div_ceil(block.dim);
                let sub_size = u64::from(row_pitch) * u64::from(y_rows) * u64::from(d);
                if let Some(slot) = out.get_mut(i) {
                    *slot = PlacedSubresourceFootprint {
                        offset,
                        footprint: SubresourceFootprint {
                            format: fp_format,
                            width: w,
                            height: h,
                            depth: d,
                            row_pitch,
                        },
                    };
                }
                offset += sub_size;
            }
            offset.saturating_sub(base_offset)
        }
        fn create_descriptor_heap(
            &self,
            kind: DescHeapKind,
            count: u32,
        ) -> BackendResult<(DescHeapHandle, DescHeapInfo)> {
            self.note_call();
            if !self.allow_e2e.load(Ordering::Acquire) {
                return Err(BackendError::Unsupported("mock".into()));
            }
            let id = DescHeapHandle::from_parts(self.next_heap.fetch_add(1, Ordering::Relaxed), 1);
            let stride = if kind == DescHeapKind::Sampler { 16 } else { 32 };
            Ok((
                id,
                DescHeapInfo {
                    gpu_base: 0x3000_0000 + u64::from(id.index()) * 0x1000_0000,
                    descriptor_stride: stride,
                    count,
                    kind,
                },
            ))
        }
        fn clear_final_slots(&self, _slots: &[u32]) {}
        fn destroy_descriptor_heap(&self, _: DescHeapHandle) {
            self.note_call();
        }
        fn write_cbv(&self, _: DescHeapHandle, _: u32, _: &CbvDesc) {
            self.note_call();
        }
        fn write_srv_buffer(&self, _: DescHeapHandle, _: u32, _: BufferId, _: &BufferSrvDesc) {
            self.note_call();
        }
        fn write_srv_buffer_checked(
            &self,
            _: DescHeapHandle,
            _: u32,
            _: BufferId,
            _: &BufferSrvDesc,
        ) -> vesuvite_gpu_abi::ViewWrite {
            self.note_call();
            if self.allow_e2e.load(Ordering::Acquire) {
                vesuvite_gpu_abi::ViewWrite::Written
            } else {
                vesuvite_gpu_abi::ViewWrite::Unchecked
            }
        }
        fn write_srv_image(&self, _: DescHeapHandle, _: u32, _: ImageId, _: &ImageSrvDesc) {
            self.note_call();
        }
        fn write_srv_accel_struct(&self, _: DescHeapHandle, _: u32, _: u64) -> bool {
            self.note_call();
            false
        }
        fn write_uav_buffer(&self, _: DescHeapHandle, _: u32, _: BufferId, _: &BufferUavDesc) {
            self.note_call();
        }
        fn write_uav_image(&self, _: DescHeapHandle, _: u32, _: ImageId, _: &ImageUavDesc) {
            self.note_call();
        }
        fn write_null_srv(&self, _: DescHeapHandle, _: u32, _: u32, _: DxgiFormat) {
            self.note_call();
        }
        fn write_null_uav(&self, _: DescHeapHandle, _: u32, _: u32, _: DxgiFormat) {
            self.note_call();
        }
        fn write_sampler(&self, _: DescHeapHandle, _: u32, _: &SamplerDesc) {
            self.note_call();
        }
        fn create_graphics_pipeline(&self, _: &GraphicsPipelineDesc) -> BackendResult<PipelineId> {
            self.note_call();
            if !self.allow_e2e.load(Ordering::Acquire) {
                return Err(BackendError::Unsupported("mock".into()));
            }
            Ok(PipelineId::from_parts(self.next_compute_pipeline.fetch_add(1, Ordering::Relaxed), 1))
        }
        fn create_compute_pipeline(&self, _: &ComputePipelineDesc) -> BackendResult<PipelineId> {
            self.note_call();
            if !self.allow_e2e.load(Ordering::Acquire) {
                return Err(BackendError::Unsupported("mock".into()));
            }
            Ok(PipelineId::from_parts(
                self.next_compute_pipeline.fetch_add(1, Ordering::Relaxed),
                1,
            ))
        }
        fn create_probe_compute_pipeline(
            &self,
            _: &ComputePipelineDesc,
            probe_va: u64,
            probe_max_slot: u32,
        ) -> BackendResult<ProbePipeline> {
            self.note_call();
            self.probe_pipeline_calls.lock().unwrap().push((probe_va, probe_max_slot));
            if self.fail_probe_pipeline.load(Ordering::Acquire) {
                return Err(BackendError::Unsupported("mock probe compute".into()));
            }
            let id = PipelineId::from_parts(self.next_probe_pipeline.fetch_add(1, Ordering::Relaxed), 1);
            let static_slots = self.probe_static_slots.lock().unwrap().clone();
            Ok(ProbePipeline { id, static_slots })
        }
        fn create_probe_graphics_pipeline(
            &self,
            _: &GraphicsPipelineDesc,
            probe_va: u64,
            probe_max_slot: u32,
        ) -> BackendResult<ProbePipeline> {
            self.note_call();
            self.probe_pipeline_calls.lock().unwrap().push((probe_va, probe_max_slot));
            if self.fail_probe_pipeline.load(Ordering::Acquire) {
                return Err(BackendError::Unsupported("mock probe graphics".into()));
            }
            let id = PipelineId::from_parts(self.next_probe_pipeline.fetch_add(1, Ordering::Relaxed), 1);
            let static_slots = self.probe_static_slots.lock().unwrap().clone();
            Ok(ProbePipeline { id, static_slots })
        }
        fn destroy_pipeline(&self, pipeline: PipelineId) {
            self.note_call();
            self.destroyed_pipelines.lock().unwrap().push(pipeline);
        }
        fn pipeline_cache_set_dir(&self, _: &Path) {
            self.note_call();
        }
        fn pipeline_cache_flush(&self) {
            self.note_call();
        }
        fn shutdown(&self) {
            self.shutdown_backend();
        }
        fn create_command_signature(&self, _: IndirectKind, _: u32) -> BackendResult<CmdSigHandle> {
            self.note_call();
            if self.allow_e2e.load(Ordering::Acquire) {
                return Ok(CmdSigHandle::from_parts(1, 1));
            }
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_command_signature(&self, _: CmdSigHandle) {
            self.note_call();
        }
        fn create_cmd_list(&self, _: QueueKind, _: bool) -> BackendResult<CmdListHandle> {
            self.note_call();
            if !self.allow_e2e.load(Ordering::Acquire) {
                return Err(BackendError::Unsupported("mock".into()));
            }
            Ok(CmdListHandle::from_parts(self.next_cmd.fetch_add(1, Ordering::Relaxed), 1))
        }
        fn open_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
            self.note_call();
            self.cmd_buf_copies.lock().unwrap().remove(&cmd);
            Ok(())
        }
        fn close_cmd_list(&self, _: CmdListHandle) -> BackendResult<()> {
            self.note_call();
            Ok(())
        }
        fn destroy_cmd_list(&self, cmd: CmdListHandle) {
            self.note_call();
            self.cmd_buf_copies.lock().unwrap().remove(&cmd);
        }
        fn create_helper_cmd_list(&self, _: QueueKind) -> BackendResult<CmdListHandle> {
            self.note_call();
            if !self.allow_e2e.load(Ordering::Acquire) {
                return Err(BackendError::Unsupported("mock".into()));
            }
            Ok(CmdListHandle::from_parts(self.next_cmd.fetch_add(1, Ordering::Relaxed), 1))
        }
        fn open_helper_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
            self.note_call();
            self.cmd_buf_copies.lock().unwrap().remove(&cmd);
            Ok(())
        }
        fn create_fence(&self, initial: u64) -> BackendResult<FenceHandle> {
            self.note_call();
            let id = FenceHandle::from_parts(self.next_fence.fetch_add(1, Ordering::Relaxed), 1);
            self.completed_fences.lock().unwrap().insert(id, initial);
            Ok(id)
        }
        fn destroy_fence(&self, _: FenceHandle) {
            self.note_call();
        }
        fn fence_completed_value(&self, fence: FenceHandle) -> u64 {
            self.note_call();
            self.completed_fences.lock().unwrap().get(&fence).copied().unwrap_or(0)
        }
        fn fence_wait_cpu(&self, fence: FenceHandle, value: u64, _: u64) -> BackendResult<bool> {
            self.note_call();
            if let Some(cb) = self.on_fence_wait.lock().unwrap().clone() {
                cb(fence, value);
            }
            Ok(self.fence_completed_value(fence) >= value)
        }
        fn reserve_submit(&self, queue: QueueKind) -> BackendResult<SubmitReservation> {
            self.note_call();
            if !self.use_async_reservations.load(Ordering::Acquire) {
                return Err(BackendError::Unsupported("sync_mock".into()));
            }
            let serial = self.book.next_serial.fetch_add(1, Ordering::AcqRel) + 1;
            Ok(SubmitReservation::new(
                Arc::clone(&self.book) as Arc<dyn ReservationBook>,
                queue,
                0,
                serial,
            ))
        }
        fn queue_submit_reserved(
            &self,
            reserved: Vec<SubmitReservation>,
            _: &[CmdListHandle],
            _: &[(FenceHandle, u64)],
            _: &[(FenceHandle, u64)],
        ) -> BackendResult<()> {
            self.note_call();
            if let Some(cb) = self.on_submit.lock().unwrap().clone() {
                cb();
            }
            let res = self.submit_results.lock().unwrap().pop_front().unwrap_or(Ok(()));
            if res.is_ok() {
                let mut serials = Vec::with_capacity(reserved.len());
                for tok in reserved {
                    let (_, _, s) = tok.into_commit_parts();
                    serials.push(s);
                }
                self.book.commit(0, &serials, None);
            }
            res
        }
        fn queue_submit(
            &self,
            _: QueueKind,
            lists: &[CmdListHandle],
            _: &[(FenceHandle, u64)],
            signals: &[(FenceHandle, u64)],
        ) -> BackendResult<()> {
            self.note_call();
            if self.allow_e2e.load(Ordering::Acquire) {
                for &cmd in lists {
                    let copies = self.cmd_buf_copies.lock().unwrap().remove(&cmd).unwrap_or_default();
                    for (dst, dst_off, src, src_off, size) in copies {
                        let bytes = {
                            let map = self.buffers.lock().unwrap();
                            map.get(&src).and_then(|b| {
                                let s = src_off as usize;
                                let n = size as usize;
                                b.get(s..s + n).map(<[u8]>::to_vec)
                            })
                        };
                        if let Some(bytes) = bytes
                            && let Some(dst_buf) = self.buffers.lock().unwrap().get_mut(&dst)
                        {
                            let d = dst_off as usize;
                            if d + bytes.len() <= dst_buf.len() {
                                dst_buf[d..d + bytes.len()].copy_from_slice(&bytes);
                            }
                        }
                    }
                }
            }
            if let Some(cb) = self.on_submit.lock().unwrap().clone() {
                cb();
            }
            let res = self.submit_results.lock().unwrap().pop_front().unwrap_or(Ok(()));
            if res.is_ok() && self.allow_e2e.load(Ordering::Acquire) {
                let mut map = self.completed_fences.lock().unwrap();
                for &(fence, val) in signals {
                    let entry = map.entry(fence).or_insert(0);
                    if val > *entry {
                        *entry = val;
                    }
                }
            }
            res
        }
        fn queue_signal(&self, _: QueueKind, fence: FenceHandle, val: u64) -> BackendResult<()> {
            self.note_call();
            if self.allow_e2e.load(Ordering::Acquire) {
                let mut map = self.completed_fences.lock().unwrap();
                let entry = map.entry(fence).or_insert(0);
                if val > *entry {
                    *entry = val;
                }
            }
            Ok(())
        }
        fn queue_wait(&self, _: QueueKind, _: FenceHandle, _: u64) -> BackendResult<()> {
            self.note_call();
            Ok(())
        }
        fn queue_clock(&self, _: QueueKind) -> Option<(u64, u64)> {
            self.note_call();
            None
        }
        fn submitted_values(&self) -> [u64; 3] {
            self.note_call();
            [0; 3]
        }
        fn completed_values(&self) -> [u64; 3] {
            self.note_call();
            *self.completed_serials.lock().unwrap()
        }
        fn cmd_barrier(
            &self,
            _: CmdListHandle,
            globals: &[GlobalBarrier],
            textures: &[TextureBarrier],
            buffers: &[BufferBarrier],
        ) {
            self.note_call();
            self.barriers
                .lock()
                .unwrap()
                .push((globals.to_vec(), textures.to_vec(), buffers.to_vec()));
        }
        fn cmd_legacy_barriers(&self, _: CmdListHandle, _: &[LegacyBarrier]) {}
        fn cmd_set_render_targets(&self, _: CmdListHandle, _: &[(ImageId, RtvDesc)], _: Option<(ImageId, DsvDesc)>) {}
        fn cmd_clear_rtv(&self, _: CmdListHandle, _: ImageId, _: &RtvDesc, _: [f32; 4], _: &[Rect]) {}
        fn cmd_clear_dsv(&self, _: CmdListHandle, _: ImageId, _: &DsvDesc, _: u32, _: f32, _: u8, _: &[Rect]) {}
        fn cmd_set_viewports(&self, _: CmdListHandle, _: &[Viewport]) {}
        fn cmd_set_scissors(&self, _: CmdListHandle, _: &[Rect]) {}
        fn cmd_set_blend_factor(&self, _: CmdListHandle, _: [f32; 4]) {}
        fn cmd_set_stencil_ref(&self, _: CmdListHandle, _: u32) {}
        fn cmd_set_depth_bounds(&self, _: CmdListHandle, _: f32, _: f32) {}
        fn cmd_set_primitive_topology(&self, _: CmdListHandle, _: u32) {}
        fn cmd_set_pipeline(&self, _: CmdListHandle, _: PipelineId) {}
        fn cmd_set_descriptor_heaps(&self, _: CmdListHandle, _: Option<DescHeapHandle>, _: Option<DescHeapHandle>) {}
        fn cmd_set_root_constants(&self, _: CmdListHandle, _: bool, _: u32, _: &[u32], _: u32) {}
        fn cmd_set_vertex_buffers(&self, _: CmdListHandle, _: u32, _: &[VertexBufferView]) {}
        fn cmd_set_index_buffer(&self, _: CmdListHandle, _: Option<IndexBufferView>) {}
        fn cmd_draw_instanced(&self, _: CmdListHandle, _: u32, _: u32, _: u32, _: u32) -> bool { false }
        fn cmd_draw_indexed_instanced(&self, _: CmdListHandle, _: u32, _: u32, _: u32, _: i32, _: u32) -> bool { false }
        fn cmd_dispatch(&self, _: CmdListHandle, _: u32, _: u32, _: u32) {}
        fn cmd_dispatch_mesh(&self, _: CmdListHandle, _: u32, _: u32, _: u32) -> bool { false }
        fn cmd_record_draw(&self, _: CmdListHandle, _: &DrawRecord<'_>) -> bool {
            self.note_call();
            true
        }
        fn cmd_execute_indirect(&self, _: CmdListHandle, _: CmdSigHandle, _: u32, _: BufferId, _: u64, _: Option<(BufferId, u64)>) {}
        fn cmd_execute_indirect_checked(&self, _: CmdListHandle, _: CmdSigHandle, _: u32, _: BufferId, _: u64, _: Option<(BufferId, u64)>) -> bool {
            self.allow_e2e.load(Ordering::Acquire)
        }
        fn cmd_copy_buffer_region(
            &self,
            cmd: CmdListHandle,
            dst: BufferId,
            dst_offset: u64,
            src: BufferId,
            src_offset: u64,
            size: u64,
        ) {
            self.note_call();
            self.buf_copies
                .lock()
                .unwrap()
                .push((dst, dst_offset, src, src_offset, size));
            if self.allow_e2e.load(Ordering::Acquire) {
                self.cmd_buf_copies
                    .lock()
                    .unwrap()
                    .entry(cmd)
                    .or_default()
                    .push((dst, dst_offset, src, src_offset, size));
            }
        }
        fn cmd_copy_image_whole(&self, _: CmdListHandle, _: ImageId, _: ImageId) {}
        fn cmd_copy_buffer_whole(&self, _: CmdListHandle, _: BufferId, _: BufferId) {}
        fn cmd_copy_texture_region(
            &self,
            _: CmdListHandle,
            dst: &TextureCopyLocation,
            _: [u32; 3],
            src: &TextureCopyLocation,
            _: Option<Box3d>,
        ) {
            self.note_call();
            self.tex_copies.lock().unwrap().push((*dst, *src));
        }
        fn cmd_copy_texture_region_host(
            &self,
            _: CmdListHandle,
            dst: &TextureCopyLocation,
            _: [u32; 3],
            src: &TextureCopyLocation,
            _: Option<Box3d>,
        ) {
            self.note_call();
            self.tex_copies.lock().unwrap().push((*dst, *src));
        }
        fn cmd_resolve_subresource(&self, _: CmdListHandle, _: ImageId, _: u32, _: ImageId, _: u32, _: DxgiFormat) {}
        fn cmd_write_buffer_immediate(&self, _: CmdListHandle, _: BufferId, _: u64, _: u32, _: bool) {}
        fn create_query_pool(&self, _: QueryKind, _: u32) -> BackendResult<QueryPoolHandle> { Err(BackendError::Unsupported("mock".into())) }
        fn destroy_query_pool(&self, _: QueryPoolHandle) {}
        fn cmd_begin_query(&self, _: CmdListHandle, _: QueryPoolHandle, _: QueryKind, _: u32) {}
        fn cmd_end_query(&self, _: CmdListHandle, _: QueryPoolHandle, _: QueryKind, _: u32) {}
        fn cmd_write_timestamp(&self, _: CmdListHandle, _: QueryPoolHandle, _: u32) {}
        fn cmd_resolve_query_data(&self, _: CmdListHandle, _: QueryPoolHandle, _: QueryKind, _: u32, _: u32, _: BufferId, _: u64) {}
        fn cmd_sum_counts(&self, _: CmdListHandle, _: BufferId, _: &[CountSum], _: &[CountPiece]) -> bool { false }
        fn query_refusals(&self) -> QueryRefusals { QueryRefusals::default() }
        fn cmd_begin_event(&self, _: CmdListHandle, _: &str) {}
        fn cmd_end_event(&self, _: CmdListHandle) {}
        fn cmd_set_marker(&self, _: CmdListHandle, _: &str) {}
        fn cmd_clamp_indirect(&self, _: CmdListHandle, _: &IndirectClampParams, _: u64, _: u64, _: u64, _: u64) {}
        fn cmd_card_compare(&self, _: CmdListHandle, _: &CardComparePassDesc) {}
        fn cmd_card_fetch(&self, _: CmdListHandle, _: &CardFetchPassDesc) {}
        fn cmd_draw_depth_plane(&self, _: CmdListHandle, _: ImageId, _: ImageId, _: DxgiFormat, _: bool) {}
        fn cmd_present_plane(&self, _: CmdListHandle, _: ImageId, _: [u32; 2], _: DxgiFormat, _: ImageId, _: DxgiFormat, _: bool, _: f32, _: f32, _: u32) {}
        fn cmd_nis_sharpen(&self, _: CmdListHandle, _: ImageId, _: ImageId, _: DxgiFormat, _: &[u32; 28], _: u32, _: u32, _: bool) -> BackendResult<()> { Ok(()) }
        fn cmd_rt_decode_indices(&self, _: CmdListHandle, _: u32, _: bool, _: u32, _: u64, _: u64) {}
        fn cmd_rt_decode_positions(&self, _: CmdListHandle, _: u32, _: u32, _: u64, _: u64, _: u64) {}
        fn cmd_rt_build_instances(&self, _: CmdListHandle, _: &RtInstancesPassDesc) {}
        fn cmd_rt_copy_triangles(&self, _: CmdListHandle, _: &RtTrianglesPassDesc) {}
        fn cmd_rt_copy_pool(&self, _: CmdListHandle, _: u32, _: u32, _: u32, _: u64) {}
        fn rt_prebuild_info(&self, _: &AccelStructInputs, _: u32) -> BackendResult<AccelStructPrebuildInfo> { Err(BackendError::Unsupported("mock".into())) }
        fn create_accel_struct(&self, _: AccelStructLevel, _: BufferId, _: u64, _: u64) -> BackendResult<AccelStructHandle> { Err(BackendError::Unsupported("mock".into())) }
        fn destroy_accel_struct(&self, _: AccelStructHandle) {}
        fn accel_struct_gpu_address(&self, _: AccelStructHandle) -> u64 { 0 }
        fn cmd_build_accel_struct(&self, _: CmdListHandle, _: AccelStructHandle, _: Option<AccelStructHandle>, _: &AccelStructInputs, _: u32, _: u64, _: Option<(BufferId, u64)>) {}
        fn cmd_copy_accel_struct(&self, _: CmdListHandle, _: AccelStructHandle, _: AccelStructHandle, _: AccelStructCopyMode) {}
        fn cmd_emit_accel_struct_postbuild_info(&self, _: CmdListHandle, _: AccelStructHandle, _: RtPostbuildInfoKind, _: BufferId, _: u64) {}
        fn cmd_build_accel_structs(&self, _: CmdListHandle, _: &[AccelStructBuild<'_>]) {}
        fn cmd_write_accel_struct_compacted_sizes(&self, _: CmdListHandle, _: &[AccelStructHandle], _: BufferId, _: u64) {}
        fn hdr_display_info(&self) -> Option<[f32; 3]> { None }
        fn create_swapchain(&self, _: u32, _: u32, _: DxgiFormat, _: bool) -> BackendResult<SwapchainHandle> { Err(BackendError::Unsupported("mock".into())) }
        fn resize_swapchain(&self, _: SwapchainHandle, _: u32, _: u32, _: DxgiFormat, _: bool) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
        fn destroy_swapchain(&self, _: SwapchainHandle) {}
        fn swapchain_acquire_next(&self, _: SwapchainHandle) -> BackendResult<(u32, ImageId)> { Err(BackendError::Unsupported("mock".into())) }
        fn swapchain_bind_writer(&self, _: SwapchainHandle, _: u32, _: CmdListHandle) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
        fn swapchain_present(&self, _: SwapchainHandle, _: u32, _: bool, _: u64) -> BackendResult<PresentStatus> { Err(BackendError::Unsupported("mock".into())) }
        fn swapchain_client_size(&self, _: SwapchainHandle) -> Option<[u32; 2]> { None }
        fn swapchain_dpi(&self, _: SwapchainHandle) -> Option<(u32, u32)> { None }
        fn swapchain_toggle_fullscreen(&self, _: SwapchainHandle) {}
        fn upscaler_prepare(&self) -> UpscalerCaps { UpscalerCaps::default() }
        fn upscaler_create(&self, _: CmdListHandle, _: &UpscalerCreateDesc) -> BackendResult<UpscalerHandle> { Err(BackendError::Unsupported("mock".into())) }
        fn upscaler_evaluate(&self, _: CmdListHandle, _: UpscalerHandle, _: &UpscalerEvalDesc) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
        fn upscaler_destroy(&self, _: UpscalerHandle) {}
        fn framegen_caps(&self) -> FrameGenCaps { FrameGenCaps::default() }
        fn framegen_create(&self, _: CmdListHandle, _: &FrameGenCreateDesc) -> BackendResult<FrameGenHandle> { Err(BackendError::Unsupported("mock".into())) }
        fn framegen_evaluate(&self, _: CmdListHandle, _: FrameGenHandle, _: &FrameGenEvalDesc) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
        fn framegen_destroy(&self, _: FrameGenHandle) {}
        fn reflex_set_sleep_mode(&self, _: Option<SwapchainHandle>, _: bool, _: bool, _: u32) -> bool { false }
        fn reflex_sleep(&self, _: Option<SwapchainHandle>, _: u64) -> bool { false }
        fn reflex_set_marker(&self, _: Option<SwapchainHandle>, _: u64, _: LatencyMarkerKind) -> bool { false }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{MockMicroCaptureBackend, SessionTestGuard, TempVeprof};
    use super::*;
    use vesuvite_gpu_abi::{ImageShape, ResourceDesc, SampleDesc};
    use vesuvite_perf_format::content_hash;

    fn enabled_config(max_pass_bytes: u64, max_host_backlog_bytes: u64, hash_filter: Vec<String>) -> v1::PipelineInputConfig {
        v1::PipelineInputConfig {
            enabled: true,
            max_samples_per_pipeline: 0,
            max_pass_bytes,
            max_staging_pool_bytes: MAX_GPU_STAGING_POOL_BYTES,
            max_host_backlog_bytes,
            hash_filter,
            pair_selection: String::new(),
        }
    }

    fn simple_plan(
        op_token: u64,
        session_id: u64,
        name: &str,
        stage_hash: &str,
    ) -> ObservedBindPlan {
        ObservedBindPlan {
            op_token,
            session_id,
            pipeline_id: test_pipeline_id(name),
            pipeline_name: name.to_owned(),
            stages: vec![ObservedStageSnapshot {
                stage: v1::ShaderStageKind::Compute,
                shader_hash: stage_hash.to_owned(),
            }],
            buffers: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            unsupported: Vec::new(),
            depth_bounds: None,
            raster_area: None,
            pair: None,
            records: None,
        }
    }

    fn dispatch_meta() -> DispatchCaptureMeta {
        DispatchCaptureMeta {
            dispatch_kind: v1::DispatchKind::Dispatch,
            dispatch_args: vec![4, 2, 1],
            topology: 0,
            quad_bits: 0,
            stencil_ref: 0,
            blend_constants: Vec::new(),
            pso_state_hash: 0,
            graphics_state: None,
        }
    }

    #[test]
    fn parse_capture_hash_env_and_reentrant_op_scope_invariants() {
        let _guard = SessionTestGuard::new();
        assert!(!is_active());
        assert!(!has_active_op_scope());
        assert!(parse_capture_hash_env_str("").is_empty());
        assert!(parse_capture_hash_env_str(" , ; \t \n ,,, ").is_empty());
        assert_eq!(
            parse_capture_hash_env_str(" AB12 , cd34;ab12 \t EF56 "),
            vec!["ab12".to_owned(), "cd34".to_owned(), "ef56".to_owned()]
        );
        assert_eq!(shader_stage_kind("compute"), v1::ShaderStageKind::Compute);
        assert_eq!(shader_stage_kind("pixel"), v1::ShaderStageKind::Pixel);
        assert_eq!(shader_stage_kind("mesh"), v1::ShaderStageKind::Mesh);

        on_session_change(&InputCaptureState {
            generation: 1,
            session_id: 77,
            config: Some(enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new())),
            blob_dir: None,
        });
        assert!(is_active());

        let cmd1 = CmdListHandle::from_parts(1, 1);
        let cmd2 = CmdListHandle::from_parts(2, 1);
        let mut outer = begin_op_scope(10, cmd1);
        assert!(has_active_op_scope());
        store_observed_bind_plan(outer.op_token(), simple_plan(outer.op_token(), 77, "outer_p", "aaaa1111"));
        {
            let mut inner = begin_op_scope(20, cmd2);
            assert!(has_active_op_scope());
            store_observed_bind_plan(inner.op_token(), simple_plan(inner.op_token(), 77, "inner_p", "bbbb2222"));
            let taken_inner = inner.take_captured_plan().expect("inner plan");
            assert_eq!(taken_inner.pipeline_name, "inner_p");
            inner.disarm_after_first_part();
        }
        assert!(has_active_op_scope());
        let taken_outer = outer.take_captured_plan().expect("outer plan survived inner scope");
        assert_eq!(taken_outer.pipeline_name, "outer_p");
        drop(outer);
        assert!(!has_active_op_scope());
    }

    #[test]
    fn unsubmitted_hostlist_reset_and_drop_free_staging_and_quota_outside_deferred_lock() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new())));
        let sid = session.session_id();
        assert!(is_active());

        let key = test_pipeline_id("unsub_pipe");
        let list1 = Arc::new(HostList::new(CmdListHandle::from_parts(501, 1)));
        let list2 = Arc::new(HostList::new(CmdListHandle::from_parts(502, 1)));
        let list3 = Arc::new(HostList::new(CmdListHandle::from_parts(503, 1)));
        let destroys = Arc::new(AtomicUsize::new(0));

        let push_custom = |list: &Arc<HostList>, buf_idx: u32, op_token: u64| {
            let mut state = SESSION_STATE.lock().unwrap();
            *state
                .reserved_counts
                .get_or_insert_with(HashMap::new)
                .entry(key)
                .or_insert(0) += 1;
            drop(state);

            let list_weak = Arc::downgrade(list);
            let destroys_ref = Arc::clone(&destroys);
            let lease = host
                .micro_capture_hub()
                .try_allocate_custom_for_test(
                    BufferId::from_parts(buf_idx, 1),
                    4096,
                    Arc::new(move |_| {
                        if let Some(l) = list_weak.upgrade() {
                            assert!(
                                l.deferred.try_lock().is_ok(),
                                "StagingLease::drop must run strictly outside HostList::deferred"
                            );
                        }
                        destroys_ref.fetch_add(1, Ordering::SeqCst);
                    }),
                )
                .expect("allocate lease");
            list.push_micro_capture(PendingMicroCapture {
                peek: false,
        pixels: None,
                op_token,
                session_id: sid,
                pipeline_id: key,
                quota_active: true,
                cancelled: false,
                targeted: false,
                blob_dir: None,
                staging: Some(lease),
                slices: Vec::new(),
                pipeline_name: "unsub_pipe".to_owned(),
                stage_shader_hashes: vec!["deadbeef00000001".to_owned()],
                unsupported_details: Vec::new(),
                sample: v1::PipelineInputSample::default(),
            });
        };

        push_custom(&list1, 7001, 1);
        push_custom(&list2, 7002, 2);
        push_custom(&list3, 7003, 3);
        assert_eq!(reserved_quota_for_test(key), 3);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 3 * 4096);

        cancel_op_on_draw_refusal(&list3, 3);
        assert_eq!(reserved_quota_for_test(key), 2, "draw refusal releases quota immediately");
        assert_eq!(destroys.load(Ordering::SeqCst), 0, "draw refusal keeps staging lease alive on list");
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 3 * 4096);

        list1.reset();
        assert_eq!(destroys.load(Ordering::SeqCst), 1);
        assert_eq!(reserved_quota_for_test(key), 1);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 2 * 4096);

        drop(list2);
        assert_eq!(destroys.load(Ordering::SeqCst), 2);
        assert_eq!(reserved_quota_for_test(key), 0);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 4096);

        list3.reset();
        assert_eq!(destroys.load(Ordering::SeqCst), 3);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);
        drop(session);
    }

    #[test]
    fn nonaligned_texture_readback_packs_tight_rows_invariant_to_staging_padding() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new())));
        let sid = session.session_id();

        let img_id = ImageId::from_parts(801, 1);
        let desc = ResourceDesc {
            dimension: DIM_TEXTURE2D,
            width: 13,
            height: 5,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DxgiFormat::R8G8B8A8_UNORM,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            ..ResourceDesc::default()
        };
        mock.register_image(img_id, desc);
        let shape = ImageShape::of(&desc, false);
        let tex = crate::resource::HostTexture::test_with_shape(img_id, shape, crate::barriers::LAYOUT_COMMON);

        let mut expected_tight = Vec::with_capacity(5 * 52);
        for y in 0..5u8 {
            for x in 0..52u8 {
                expected_tight.push(y.wrapping_mul(53).wrapping_add(x).wrapping_add(1));
            }
        }
        let expected_hash = content_hash(&expected_tight);

        for (pass, pad_byte) in [(0u64, 0xCCu8), (1u64, 0x5Au8)] {
            if pass > 0 {
                tex.bump_mutation_gen();
            }
            let list = HostList::new(CmdListHandle::from_parts(810 + pass as u32, 1));
            list.stated(&tex, crate::barriers::WHOLE, crate::barriers::LAYOUT_COPY_SOURCE, false);
            let entries_before = list.deferred.lock().unwrap().entries.len();
            mock.barriers.lock().unwrap().clear();
            mock.tex_copies.lock().unwrap().clear();

            let mut plan = simple_plan(10 + pass, sid, "tex_pad_pipe", "cafebabe00000001");
            for slot in 0..2u32 {
                plan.textures.push(ObservedTextureBinding {
                    stage: v1::ShaderStageKind::Compute,
                    source: v1::BindingSourceKind::TableSrv,
                    root_slot: 0,
                    table_slot_offset: slot,
                    writable_uav: false,
                    title_gpu_va: 0x4000_0000,
                    texture: CapturedTexture::Host(Arc::clone(&tex)),
                    first_mip: 0,
                    mip_count: 1,
                    first_slice: 0,
                    slice_count: 1,
                    plane: 0,
                    metadata_only: false,
                    view_dxgi_format: 0,
                    component_mapping: 0,
                });
            }
            let recorded = record_claimed_for_test(
                &host,
                mock,
                &list,
                list.unnamed(),
                plan,
                dispatch_meta(),
            );
            assert!(recorded);
            assert_eq!(
                list.deferred.lock().unwrap().entries.len(),
                entries_before,
                "texture capture bracket must never mutate HostList::deferred.entries"
            );
            let barriers = mock.barriers.lock().unwrap();
            assert_eq!(barriers.len(), 2, "one pre-copy and one post-copy barrier batch");
            assert_eq!(barriers[0].1.len(), 1, "duplicate texture binding bracketed only once");
            assert_eq!(barriers[1].1.len(), 1);
            assert_eq!(mock.tex_copies.lock().unwrap().len(), 1);
            drop(barriers);

            let mut flight = super::super::InFlightSubmit {
                submission: 100 + pass,
                ..Default::default()
            };
            list.attach_micro_captures_for_flight(&mut flight);
            list.note_submitted(1 + pass);
            let staging_buf = flight.micro_captures[0].staging.as_ref().unwrap().buffer();
            mock.fill_buffer(staging_buf, pad_byte);
            for y in 0..5usize {
                mock.write_buffer(staging_buf, y * 256, &expected_tight[y * 52..(y + 1) * 52]);
            }
            host.finish_entry_work(&mut flight);
        }

        let (read, blobs) = session.finish_and_read_strict_with_store();
        assert_eq!(read.capture.pipeline_inputs.len(), 2);
        assert!(read.capture.input_blobs.is_empty(), "external blob store keeps inline blobs empty");
        let validated =
            vesuvite_perf_format::validate_pipeline_inputs_with_store(&read.capture, Some(blobs.store()))
                .expect("validate external blobs");
        assert_eq!(validated.external_blob_count(), 1, "identical tight texels must dedup despite distinct padding");
        assert_eq!(
            validated.read_blob(&expected_hash).expect("read external blob").expect("blob present").as_ref(),
            expected_tight.as_slice()
        );
        for (i, sample) in read.capture.pipeline_inputs.iter().enumerate() {
            assert_eq!(sample.sample_index, i as u32);
            assert_eq!(sample.pass_captured_bytes, 260);
            assert_eq!(sample.bindings.len(), 2);
            for b in &sample.bindings {
                assert_eq!(b.row_pitch, 52);
                assert_eq!(b.byte_len, 260);
                assert_eq!(b.blob_sha256.as_slice(), expected_hash.as_slice());
            }
        }
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);
    }

    #[test]
    fn unified_pass_cap_buffers_and_textures_and_atomic_multi_subresource() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new())));
        let sid = session.session_id();

        let img_big = ImageId::from_parts(820, 1);
        let desc_big = ResourceDesc {
            dimension: DIM_TEXTURE2D,
            width: 1024,
            height: 1280,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DxgiFormat::R8G8B8A8_UNORM,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            ..ResourceDesc::default()
        };
        mock.register_image(img_big, desc_big);
        let tex_big = crate::resource::HostTexture::test_with_shape(
            img_big,
            ImageShape::of(&desc_big, false),
            crate::barriers::LAYOUT_COMMON,
        );

        let img_cube = ImageId::from_parts(821, 1);
        let desc_cube = ResourceDesc {
            dimension: DIM_TEXTURE2D,
            width: 8,
            height: 8,
            depth_or_array_size: 6,
            mip_levels: 2,
            format: DxgiFormat::R8G8B8A8_UNORM,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            ..ResourceDesc::default()
        };
        mock.register_image(img_cube, desc_cube);
        let tex_cube = crate::resource::HostTexture::test_with_shape(
            img_cube,
            ImageShape::of(&desc_cube, false),
            crate::barriers::LAYOUT_COMMON,
        );

        let list = HostList::new(CmdListHandle::from_parts(825, 1));
        list.stated(&tex_big, crate::barriers::WHOLE, crate::barriers::LAYOUT_COMMON, false);
        list.stated(&tex_cube, crate::barriers::WHOLE, crate::barriers::LAYOUT_COMMON, false);

        let mut plan = simple_plan(20, sid, "budget_pipe", "1122334455667788");
        plan.buffers.push(ObservedBufferBinding {
            stage: v1::ShaderStageKind::Compute,
            source: v1::BindingSourceKind::TableSrv,
            root_slot: 0,
            table_slot_offset: 0,
            writable_uav: false,
            title_gpu_va: 0x1000_0000,
            buffer: BufferId::from_parts(901, 1),
            byte_offset: 0,
            byte_len: MAX_PASS_CAPTURE_BYTES - 4 * 1024 * 1024,
            dxgi_format: 0,
            alias_barrier_needed: true,
            vb_stride: 0,
            buffer_shift: 0,
            buffer_stride: 0,
        });
        plan.textures.push(ObservedTextureBinding {
            stage: v1::ShaderStageKind::Compute,
            source: v1::BindingSourceKind::TableSrv,
            root_slot: 0,
            table_slot_offset: 1,
            writable_uav: false,
            title_gpu_va: 0x2000_0000,
            texture: CapturedTexture::Host(Arc::clone(&tex_big)),
            first_mip: 0,
            mip_count: 1,
            first_slice: 0,
            slice_count: 1,
            plane: 0,
            metadata_only: false,
            view_dxgi_format: 0,
            component_mapping: 0,
        });
        plan.textures.push(ObservedTextureBinding {
            stage: v1::ShaderStageKind::Compute,
            source: v1::BindingSourceKind::TableSrv,
            root_slot: 0,
            table_slot_offset: 2,
            writable_uav: false,
            title_gpu_va: 0x3000_0000,
            texture: CapturedTexture::Host(Arc::clone(&tex_cube)),
            first_mip: 0,
            mip_count: 2,
            first_slice: 0,
            slice_count: 6,
            plane: 0,
            metadata_only: false,
            view_dxgi_format: 0,
            component_mapping: 0,
        });
        mock.barriers.lock().unwrap().clear();
        assert!(record_claimed_for_test(
            &host,
            mock,
            &list,
            list.unnamed(),
            plan,
            dispatch_meta()
        ));
        let barriers = mock.barriers.lock().unwrap();
        assert_eq!(barriers.len(), 2);
        assert_eq!(barriers[0].0.len(), 1, "alias-flagged placed buffer emits global memory barrier");
        assert_eq!(barriers[1].0.len(), 1);
        drop(barriers);

        {
            let d = list.deferred.lock().unwrap();
            let cap = &d.micro_captures[0];
            assert!(cap.sample.truncated_by_pass_cap);
            assert!(cap.staging.as_ref().unwrap().size_bytes() <= MAX_PASS_CAPTURE_BYTES);
            assert_eq!(cap.sample.bindings.len(), 1 + 12, "cap-minus-4-MiB buffer + all 12 cube subresources");
            assert_eq!(cap.sample.unsupported_bindings.len(), 1);
            assert_eq!(
                cap.sample.unsupported_bindings[0].reason,
                v1::UnsupportedBindingReason::PassCapExceeded as i32
            );
            for b in &cap.sample.bindings[1..] {
                assert_eq!(b.view_mip_count, 2);
                assert_eq!(b.view_layer_count, 6);
            }
        }
        list.reset();

        on_session_change(&InputCaptureState {
            generation: 999,
            session_id: sid,
            config: Some(enabled_config(4096, 0, Vec::new())),
            blob_dir: Some(session.blob_dir()),
        });
        let list_small = HostList::new(CmdListHandle::from_parts(826, 1));
        list_small.stated(&tex_cube, crate::barriers::WHOLE, crate::barriers::LAYOUT_COMMON, false);
        let mut plan_atomic = simple_plan(21, sid, "atomic_reject_pipe", "8877665544332211");
        plan_atomic.textures.push(ObservedTextureBinding {
            stage: v1::ShaderStageKind::Compute,
            source: v1::BindingSourceKind::TableSrv,
            root_slot: 0,
            table_slot_offset: 0,
            writable_uav: false,
            title_gpu_va: 0x3000_0000,
            texture: CapturedTexture::Host(Arc::clone(&tex_cube)),
            first_mip: 0,
            mip_count: 2,
            first_slice: 0,
            slice_count: 6,
            plane: 0,
            metadata_only: false,
            view_dxgi_format: 0,
            component_mapping: 0,
        });
        assert!(record_claimed_for_test(
            &host,
            mock,
            &list_small,
            list_small.unnamed(),
            plan_atomic,
            dispatch_meta()
        ));
        {
            let d = list_small.deferred.lock().unwrap();
            let cap = &d.micro_captures[0];
            assert!(cap.sample.bindings.is_empty(), "multi-subresource view must reject atomically, never partially");
            assert_eq!(cap.sample.unsupported_bindings.len(), 1);
            assert_eq!(
                cap.sample.unsupported_bindings[0].reason,
                v1::UnsupportedBindingReason::PassCapExceeded as i32
            );
            assert!(cap.staging.is_none());
        }
        list_small.reset();
        let read = session.finish_and_read_strict();
        assert!(read.capture.footers.last().unwrap().input_dropped_pass_cap >= 2);
    }

    #[test]
    fn session_hook_registration_race_and_duplicate_notification_preserve_quota() {
        let _guard = SessionTestGuard::new();
        let cfg = enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new());
        on_session_change(&InputCaptureState {
            generation: 10,
            session_id: 1,
            config: Some(cfg.clone()),
            blob_dir: None,
        });
        let key = test_pipeline_id("race_pipe");
        {
            let mut state = SESSION_STATE.lock().unwrap();
            state
                .reserved_counts
                .get_or_insert_with(HashMap::new)
                .insert(key, 2);
        }

        on_session_change(&InputCaptureState {
            generation: 9,
            session_id: 0,
            config: None,
            blob_dir: None,
        });
        assert!(is_active(), "stale lower generation must be ignored");
        assert_eq!(reserved_quota_for_test(key), 2);

        on_session_change(&InputCaptureState {
            generation: 10,
            session_id: 1,
            config: Some(cfg.clone()),
            blob_dir: None,
        });
        assert!(is_active(), "duplicate generation must be idempotent");
        assert_eq!(reserved_quota_for_test(key), 2);

        on_session_change(&InputCaptureState {
            generation: 11,
            session_id: 1,
            config: Some(cfg),
            blob_dir: None,
        });
        assert_eq!(reserved_quota_for_test(key), 2, "same session id keeps live quota");

        on_session_change(&InputCaptureState {
            generation: 12,
            session_id: 2,
            config: Some(enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new())),
            blob_dir: None,
        });
        assert_eq!(reserved_quota_for_test(key), 0, "new session id resets quota");
    }

    #[test]
    fn rapid_stop_restart_isolates_sessions_and_perf_only_emits_zero_bytes() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");

        let kept = |op_token, session_id| ObservedBindPlan { unsupported: vec![UnsupportedBindingEntry::for_test()], ..simple_plan(op_token, session_id, "iso_pipe", "aaaa000011112222") };
        let s1 = TempVeprof::start(Some(enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new())));
        let sid1 = s1.session_id();
        let mut stale_flight = super::super::InFlightSubmit { submission: 1, ..Default::default() };
        for i in 0..3u64 {
            let list = HostList::new(CmdListHandle::from_parts(840 + i as u32, 1));
            let plan = kept(30 + i, sid1);
            assert!(record_claimed_for_test(&host, mock, &list, list.unnamed(), plan, dispatch_meta()));
            if i == 2 {
                list.attach_micro_captures_for_flight(&mut stale_flight);
                list.note_submitted(1);
            } else {
                let mut f = super::super::InFlightSubmit { submission: 10 + i, ..Default::default() };
                list.attach_micro_captures_for_flight(&mut f);
                list.note_submitted(1);
                host.finish_entry_work(&mut f);
            }
        }
        let key = test_pipeline_id("iso_pipe");
        assert_eq!(reserved_quota_for_test(key), 3);
        let read1 = s1.finish_and_read_strict();
        assert_eq!(read1.capture.pipeline_inputs.len(), 2);

        let s2 = TempVeprof::start(Some(enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new())));
        let sid2 = s2.session_id();
        assert_eq!(reserved_quota_for_test(key), 0, "restarted session starts at 0/3 quota");

        host.finish_entry_work(&mut stale_flight);
        assert_eq!(reserved_quota_for_test(key), 0, "stale S1 completion must not touch S2");

        let extra = HostList::new(CmdListHandle::from_parts(855, 1));
        assert!(
            !plan_and_record_pass_capture(
                &host,
                mock,
                &extra,
                extra.unnamed(),
                kept(44, sid2),
                dispatch_meta()
            ),
            "a plan without this session's window claim must never record"
        );
        assert!(
            !record_claimed_for_test(
                &host,
                mock,
                &extra,
                extra.unnamed(),
                kept(45, sid1),
                dispatch_meta()
            ),
            "a stale S1 claim must never record into S2"
        );
        assert_eq!(reserved_quota_for_test(key), 0, "a refused plan takes no quota");

        for i in 0..3u64 {
            let list = HostList::new(CmdListHandle::from_parts(850 + i as u32, 1));
            let plan = kept(40 + i, sid2);
            assert!(record_claimed_for_test(&host, mock, &list, list.unnamed(), plan, dispatch_meta()));
            let mut f = super::super::InFlightSubmit { submission: 20 + i, ..Default::default() };
            list.attach_micro_captures_for_flight(&mut f);
            list.note_submitted(2);
            host.finish_entry_work(&mut f);
        }
        let read2 = s2.finish_and_read_strict();
        let indices: Vec<u32> = read2.capture.pipeline_inputs.iter().map(|s| s.sample_index).collect();
        assert_eq!(indices, vec![0, 1, 2]);

        let s3 = TempVeprof::start(None);
        assert!(!is_active(), "perf-only session must keep micro-capture inactive");
        let read3 = s3.finish_and_read_strict();
        assert!(read3.capture.input_blobs.is_empty());
        assert!(read3.capture.pipeline_inputs.is_empty());
        assert!(read3.capture.headers.iter().all(|h| h.pipeline_inputs.is_none()));
        let footer3 = read3.capture.footers.last().unwrap();
        assert_eq!(footer3.input_samples_written, 0);
        assert_eq!(footer3.input_blobs_written, 0);
        assert_eq!(footer3.input_dropped_backlog, 0);
        assert_eq!(footer3.input_dropped_flight_failed, 0);
    }

    #[test]
    fn dropped_full_or_map_failure_releases_quota_and_commits_contiguous_indices() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(enabled_config(
            MAX_PASS_CAPTURE_BYTES,
            64 * 1024,
            Vec::new(),
        )));
        let sid = session.session_id();
        let key = test_pipeline_id("drop_quota_pipe");

        let make_buf_plan = |op_token: u64, byte_len: u64| {
            let mut plan = simple_plan(op_token, sid, "drop_quota_pipe", "5566778899aabbcc");
            plan.buffers.push(ObservedBufferBinding {
                stage: v1::ShaderStageKind::Compute,
                source: v1::BindingSourceKind::RootCbv,
                root_slot: 0,
                table_slot_offset: 0,
                writable_uav: false,
                title_gpu_va: 0x5000_0000,
                buffer: BufferId::from_parts(950, 1),
                byte_offset: 0,
                byte_len,
                dxgi_format: 0,
                alias_barrier_needed: false,
                vb_stride: 0,
                buffer_shift: 0,
                buffer_stride: 0,
            });
            plan
        };

        let effective = vesuvite_perf_format::effective_host_backlog_budget(64 * 1024);
        let hog = recorder::try_reserve_pipeline_input_for(sid, effective).expect("hog backlog");
        let list_full = HostList::new(CmdListHandle::from_parts(860, 1));
        assert!(record_claimed_for_test(
            &host,
            mock,
            &list_full,
            list_full.unnamed(),
            make_buf_plan(50, 256),
            dispatch_meta()
        ));
        assert_eq!(reserved_quota_for_test(key), 1);
        let mut f_full = super::super::InFlightSubmit { submission: 1, ..Default::default() };
        list_full.attach_micro_captures_for_flight(&mut f_full);
        list_full.note_submitted(1);
        host.finish_entry_work(&mut f_full);
        assert_eq!(reserved_quota_for_test(key), 0, "Publish::Full must release quota");
        drop(hog);

        mock.fail_map.store(true, Ordering::Release);
        let list_map = HostList::new(CmdListHandle::from_parts(861, 1));
        assert!(record_claimed_for_test(
            &host,
            mock,
            &list_map,
            list_map.unnamed(),
            make_buf_plan(51, 256),
            dispatch_meta()
        ));
        assert_eq!(reserved_quota_for_test(key), 1);
        let mut f_map = super::super::InFlightSubmit { submission: 2, ..Default::default() };
        list_map.attach_micro_captures_for_flight(&mut f_map);
        list_map.note_submitted(2);
        host.finish_entry_work(&mut f_map);
        assert_eq!(reserved_quota_for_test(key), 0, "ReadbackFailed must release quota");
        mock.fail_map.store(false, Ordering::Release);

        for i in 0..3u64 {
            let list = HostList::new(CmdListHandle::from_parts(870 + i as u32, 1));
            assert!(record_claimed_for_test(
                &host,
                mock,
                &list,
                list.unnamed(),
                make_buf_plan(60 + i, 256),
                dispatch_meta()
            ));
            let mut f = super::super::InFlightSubmit { submission: 10 + i, ..Default::default() };
            list.attach_micro_captures_for_flight(&mut f);
            list.note_submitted(10 + i);
            let buf = f.micro_captures[0].staging.as_ref().unwrap().buffer();
            mock.fill_buffer(buf, 0x10 + i as u8);
            host.finish_entry_work(&mut f);
        }

        let read = session.finish_and_read_strict();
        let indices: Vec<u32> = read.capture.pipeline_inputs.iter().map(|s| s.sample_index).collect();
        assert_eq!(indices, vec![0, 1, 2], "all 3 real samples must commit with gap-free indices");
        let footer = read.capture.footers.last().unwrap();
        assert_eq!(footer.input_dropped_backlog, 1);
        assert_eq!(footer.input_dropped_readback_failed, 1);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);
    }

    #[test]
    fn micro_capture_op_scope_is_not_send_or_sync() {
        trait FallbackSend {
            fn is_send(&self) -> bool {
                false
            }
        }
        impl<T: ?Sized> FallbackSend for PhantomData<T> {}
        struct SendProbe<T: ?Sized>(PhantomData<T>);
        impl<T: ?Sized> std::ops::Deref for SendProbe<T> {
            type Target = PhantomData<T>;
            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }
        impl<T: Send + ?Sized> SendProbe<T> {
            fn is_send(&self) -> bool {
                true
            }
        }

        trait FallbackSync {
            fn is_sync(&self) -> bool {
                false
            }
        }
        impl<T: ?Sized> FallbackSync for PhantomData<T> {}
        struct SyncProbe<T: ?Sized>(PhantomData<T>);
        impl<T: ?Sized> std::ops::Deref for SyncProbe<T> {
            type Target = PhantomData<T>;
            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }
        impl<T: Sync + ?Sized> SyncProbe<T> {
            fn is_sync(&self) -> bool {
                true
            }
        }

        assert!(SendProbe::<u64>(PhantomData).is_send());
        assert!(SyncProbe::<u64>(PhantomData).is_sync());
        assert!(!SendProbe::<MicroCaptureOpScope>(PhantomData).is_send());
        assert!(!SyncProbe::<MicroCaptureOpScope>(PhantomData).is_sync());
    }

    #[test]
    fn multi_thread_op_tokens_do_not_collide_on_shared_hostlist() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host: &'static Host =
            Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host")));
        let session = TempVeprof::start(Some(enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new())));
        let sid = session.session_id();

        let list = Arc::new(HostList::new(CmdListHandle::from_parts(880, 1)));
        let list_t1 = Arc::clone(&list);
        let tok1 = std::thread::spawn(move || {
            let scope = begin_op_scope(list_t1.id(), list_t1.unnamed());
            let tok = scope.op_token();
            let mut plan = simple_plan(tok, sid, "mt_pipe_1", "f207000000000001");
            plan.buffers.push(ObservedBufferBinding {
                stage: v1::ShaderStageKind::Compute,
                source: v1::BindingSourceKind::RootCbv,
                root_slot: 0,
                table_slot_offset: 0,
                writable_uav: false,
                title_gpu_va: 0x6000_0000,
                buffer: BufferId::from_parts(961, 1),
                byte_offset: 0,
                byte_len: 128,
                dxgi_format: 0,
                alias_barrier_needed: false,
                vb_stride: 0,
                buffer_shift: 0,
                buffer_stride: 0,
            });
            assert!(record_claimed_for_test(
                host,
                mock,
                &list_t1,
                list_t1.unnamed(),
                plan,
                dispatch_meta()
            ));
            tok
        })
        .join()
        .expect("thread 1");

        let list_t2 = Arc::clone(&list);
        let tok2 = std::thread::spawn(move || {
            let scope = begin_op_scope(list_t2.id(), list_t2.unnamed());
            let tok = scope.op_token();
            let mut plan = simple_plan(tok, sid, "mt_pipe_2", "f207000000000002");
            plan.buffers.push(ObservedBufferBinding {
                stage: v1::ShaderStageKind::Compute,
                source: v1::BindingSourceKind::RootCbv,
                root_slot: 0,
                table_slot_offset: 0,
                writable_uav: false,
                title_gpu_va: 0x6001_0000,
                buffer: BufferId::from_parts(962, 1),
                byte_offset: 0,
                byte_len: 128,
                dxgi_format: 0,
                alias_barrier_needed: false,
                vb_stride: 0,
                buffer_shift: 0,
                buffer_stride: 0,
            });
            assert!(record_claimed_for_test(
                host,
                mock,
                &list_t2,
                list_t2.unnamed(),
                plan,
                dispatch_meta()
            ));
            cancel_op_on_draw_refusal(&list_t2, tok);
            tok
        })
        .join()
        .expect("thread 2");

        assert_ne!(tok1, 0);
        assert_ne!(tok2, 0);
        assert_ne!(tok1, tok2, "process-wide op tokens must never collide across threads");

        let key1 = test_pipeline_id("mt_pipe_1");
        let key2 = test_pipeline_id("mt_pipe_2");
        assert_eq!(reserved_quota_for_test(key1), 1, "Thread 1 capture quota stays intact");
        assert_eq!(reserved_quota_for_test(key2), 0, "Thread 2 refused capture releases quota");
        {
            let d = list.deferred.lock().unwrap();
            assert_eq!(d.micro_captures.len(), 1);
            assert_eq!(d.micro_captures[0].op_token, tok1);
            assert_eq!(d.micro_captures[0].pipeline_name, "mt_pipe_1");
        }

        let mut flight = super::super::InFlightSubmit { submission: 1, ..Default::default() };
        list.attach_micro_captures_for_flight(&mut flight);
        list.note_submitted(1);
        let buf1 = flight.micro_captures[0].staging.as_ref().unwrap().buffer();
        mock.fill_buffer(buf1, 0x33);
        host.finish_entry_work(&mut flight);
        drop(flight);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);

        let (read, blobs) = session.finish_and_read_strict_with_store();
        assert_eq!(read.capture.pipeline_inputs.len(), 1);
        assert!(read.capture.input_blobs.is_empty());
        let validated =
            vesuvite_perf_format::validate_pipeline_inputs_with_store(&read.capture, Some(blobs.store()))
                .expect("validate external blobs");
        assert_eq!(validated.external_blob_count(), 1);
        let sha = &read.capture.pipeline_inputs[0].bindings[0].blob_sha256;
        assert_eq!(
            validated.read_blob(sha).expect("read external blob").expect("blob present").as_ref(),
            vec![0x33u8; 128].as_slice()
        );
    }

    #[test]
    fn post_reservation_publish_refusal_releases_quota_and_backlog_cleanly() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(enabled_config(
            MAX_PASS_CAPTURE_BYTES,
            64 * 1024,
            Vec::new(),
        )));
        let sid = session.session_id();
        let effective = vesuvite_perf_format::effective_host_backlog_budget(64 * 1024);

        let make_plan = |op_token: u64, name: &str, hash: &str| {
            let mut plan = simple_plan(op_token, sid, name, hash);
            plan.buffers.push(ObservedBufferBinding {
                stage: v1::ShaderStageKind::Compute,
                source: v1::BindingSourceKind::RootCbv,
                root_slot: 0,
                table_slot_offset: 0,
                writable_uav: false,
                title_gpu_va: 0x7000_0000,
                buffer: BufferId::from_parts(970 + op_token as u32, 1),
                byte_offset: 0,
                byte_len: 256,
                dxgi_format: 0,
                alias_barrier_needed: false,
                vb_stride: 0,
                buffer_shift: 0,
                buffer_stride: 0,
            });
            plan
        };

        let key_failed = test_pipeline_id("post_res_failed");
        let list_fail = HostList::new(CmdListHandle::from_parts(890, 1));
        assert!(record_claimed_for_test(
            &host,
            mock,
            &list_fail,
            list_fail.unnamed(),
            make_plan(1, "post_res_failed", "f204000000000001"),
            dispatch_meta()
        ));
        assert_eq!(reserved_quota_for_test(key_failed), 1);
        let mut f_fail = super::super::InFlightSubmit { submission: 1, ..Default::default() };
        list_fail.attach_micro_captures_for_flight(&mut f_fail);
        list_fail.note_submitted(1);
        f_fail.micro_captures[0].sample.pipeline_id = 0;
        let maps_before = mock.map_calls.load(Ordering::SeqCst);
        host.finish_entry_work(&mut f_fail);
        assert_eq!(mock.map_calls.load(Ordering::SeqCst), maps_before + 1, "reservation succeeded before Publish::Failed");
        assert_eq!(reserved_quota_for_test(key_failed), 0, "Publish::Failed releases quota");
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);
        let probe = recorder::try_reserve_pipeline_input_for(sid, effective)
            .expect("Publish::Failed leaked zero backlog bytes");
        drop(probe);

        let key_refuse = test_pipeline_id("post_res_refuse");
        for (idx, outcome) in [Publish::Full, Publish::Stale].into_iter().enumerate() {
            let list_r = HostList::new(CmdListHandle::from_parts(891 + idx as u32, 1));
            assert!(record_claimed_for_test(
                &host,
                mock,
                &list_r,
                list_r.unnamed(),
                make_plan(2 + idx as u64, "post_res_refuse", "f204000000000002"),
                dispatch_meta()
            ));
            assert_eq!(reserved_quota_for_test(key_refuse), 1);
            let mut f_r = super::super::InFlightSubmit { submission: 2 + idx as u64, ..Default::default() };
            list_r.attach_micro_captures_for_flight(&mut f_r);
            list_r.note_submitted(2 + idx as u64);
            let caps = std::mem::take(&mut f_r.micro_captures);
            let mut saw_reserved_submit = false;
            complete_and_publish_with_submit(
                mock,
                Some(host.micro_capture_hub().blob_cache()),
                f_r.submission,
                caps,
                |submissions| {
                saw_reserved_submit = true;
                drop(submissions);
                outcome
            });
            drop(f_r);
            assert!(saw_reserved_submit);
            assert_eq!(reserved_quota_for_test(key_refuse), 0, "{outcome:?} must release quota");
            assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);
            let probe = recorder::try_reserve_pipeline_input_for(sid, effective)
                .expect("post-reservation refusal leaked zero backlog bytes");
            drop(probe);
        }

        let key_stale = test_pipeline_id("post_res_stale_live");
        let list_stale = HostList::new(CmdListHandle::from_parts(895, 1));
        assert!(record_claimed_for_test(
            &host,
            mock,
            &list_stale,
            list_stale.unnamed(),
            make_plan(5, "post_res_stale_live", "f204000000000003"),
            dispatch_meta()
        ));
        assert_eq!(reserved_quota_for_test(key_stale), 1);
        let mut f_stale = super::super::InFlightSubmit { submission: 5, ..Default::default() };
        list_stale.attach_micro_captures_for_flight(&mut f_stale);
        list_stale.note_submitted(5);
        let captured_drain: Arc<Mutex<Option<recorder::Drain>>> = Arc::new(Mutex::new(None));
        let drain_slot = Arc::clone(&captured_drain);
        mock.set_on_map(Some(Arc::new(move |_| {
            let mut slot = drain_slot.lock().unwrap();
            if slot.is_none() {
                *slot = recorder::begin_drain_for(sid);
            }
        })));
        host.finish_entry_work(&mut f_stale);
        mock.set_on_map(None);
        drop(f_stale);
        assert_eq!(reserved_quota_for_test(key_stale), 0);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);

        let drain = captured_drain.lock().unwrap().take().expect("on_map started drain");
        drain.finish("post_res_stale_done").expect("finish drain");
        drop(session);

        let fresh = TempVeprof::start(Some(enabled_config(
            MAX_PASS_CAPTURE_BYTES,
            64 * 1024,
            Vec::new(),
        )));
        let fresh_probe = recorder::try_reserve_pipeline_input_for(fresh.session_id(), effective)
            .expect("Publish::Stale leaked zero global backlog bytes");
        drop(fresh_probe);
        let read = fresh.finish_and_read_strict();
        assert!(read.capture.pipeline_inputs.is_empty());
    }

    #[test]
    fn metadata_shape_limits_reject_before_staging_allocation() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new())));
        let sid = session.session_id();
        let limits = vesuvite_perf_format::StrictReadLimits::default();

        let one_buf = |idx: u32, byte_len: u64| ObservedBufferBinding {
            stage: v1::ShaderStageKind::Compute,
            source: v1::BindingSourceKind::RootCbv,
            root_slot: 0,
            table_slot_offset: idx,
            writable_uav: false,
            title_gpu_va: 0x8000_0000 + u64::from(idx) * 16,
            buffer: BufferId::from_parts(1000 + idx, 1),
            byte_offset: 0,
            byte_len,
            dxgi_format: 0,
            alias_barrier_needed: false,
            vb_stride: 0,
            buffer_shift: 0,
            buffer_stride: 0,
        };

        let check_rejected = |tag: &str, plan: ObservedBindPlan, meta: DispatchCaptureMeta, list: &HostList| {
            let key = plan.pipeline_id;
            let creates_before = mock.create_buffer_calls.load(Ordering::SeqCst);
            mock.barriers.lock().unwrap().clear();
            mock.buf_copies.lock().unwrap().clear();
            mock.tex_copies.lock().unwrap().clear();
            assert!(
                !record_claimed_for_test(&host, mock, list, list.unnamed(), plan, meta),
                "{tag} must reject before staging allocation"
            );
            assert_eq!(mock.create_buffer_calls.load(Ordering::SeqCst), creates_before, "{tag} must not allocate staging");
            assert!(mock.barriers.lock().unwrap().is_empty(), "{tag} must not record barriers");
            assert!(mock.buf_copies.lock().unwrap().is_empty(), "{tag} must not record buffer copies");
            assert!(mock.tex_copies.lock().unwrap().is_empty(), "{tag} must not record texture copies");
            assert_eq!(reserved_quota_for_test(key), 0, "{tag} must not leak quota");
            assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);
        };

        let list = HostList::new(CmdListHandle::from_parts(910, 1));

        let mut too_many_stages = simple_plan(1, sid, "limit_stages", "f205000000000001");
        too_many_stages.buffers.push(one_buf(0, 256));
        too_many_stages.stages = (0..=limits.max_stages_per_sample)
            .map(|i| ObservedStageSnapshot {
                stage: v1::ShaderStageKind::Compute,
                shader_hash: format!("f205stage{i:04}"),
            })
            .collect();
        check_rejected("max_stages_per_sample", too_many_stages, dispatch_meta(), &list);

        let mut too_many_bindings = simple_plan(3, sid, "limit_bindings", "f205000000000003");
        too_many_bindings.buffers.push(one_buf(2, 256));
        for i in 0..limits.max_bindings_per_sample {
            too_many_bindings.buffers.push(one_buf(3 + i as u32, 0));
        }
        check_rejected("max_bindings_per_sample_buffers", too_many_bindings, dispatch_meta(), &list);

        let img_id = ImageId::from_parts(915, 1);
        let desc = ResourceDesc {
            dimension: DIM_TEXTURE2D,
            width: 4,
            height: 4,
            depth_or_array_size: 128,
            mip_levels: 1,
            format: DxgiFormat::R8G8B8A8_UNORM,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            ..ResourceDesc::default()
        };
        mock.register_image(img_id, desc);
        let tex = crate::resource::HostTexture::test_with_shape(
            img_id,
            ImageShape::of(&desc, false),
            crate::barriers::LAYOUT_COMMON,
        );
        list.stated(&tex, crate::barriers::WHOLE, crate::barriers::LAYOUT_COMMON, false);
        let mut too_many_tex_bindings = simple_plan(4, sid, "limit_tex_bindings", "f205000000000004");
        for slot in 0..((limits.max_bindings_per_sample as u32 / 128) + 1) {
            too_many_tex_bindings.textures.push(ObservedTextureBinding {
                stage: v1::ShaderStageKind::Compute,
                source: v1::BindingSourceKind::TableSrv,
                root_slot: 0,
                table_slot_offset: slot,
                writable_uav: false,
                title_gpu_va: 0x8100_0000,
                texture: CapturedTexture::Host(Arc::clone(&tex)),
                first_mip: 0,
                mip_count: 1,
                first_slice: 0,
                slice_count: 128,
                plane: 0,
                metadata_only: false,
                view_dxgi_format: 0,
                component_mapping: 0,
            });
        }
        check_rejected("max_bindings_per_sample_textures", too_many_tex_bindings, dispatch_meta(), &list);

        let mut too_many_unsup = simple_plan(5, sid, "limit_unsup", "f205000000000005");
        too_many_unsup.buffers.push(one_buf(5, 256));
        too_many_unsup.unsupported = (0..=limits.max_unsupported_per_sample)
            .map(|i| UnsupportedBindingEntry {
                stage: v1::ShaderStageKind::Compute,
                source: v1::BindingSourceKind::TableSrv,
                root_slot: 0,
                table_slot_offset: i as u32,
                reason: v1::UnsupportedBindingReason::UnresolvedBacking,
                title_gpu_va: 0,
                requested_bytes: 0,
                dxgi_format: 0,
                sample_count: 0,
                detail: String::new(),
            })
            .collect();
        check_rejected("max_unsupported_per_sample", too_many_unsup, dispatch_meta(), &list);

        let mut too_many_args = simple_plan(6, sid, "limit_args", "f205000000000006");
        too_many_args.buffers.push(one_buf(6, 256));
        let bad_meta = DispatchCaptureMeta {
            dispatch_kind: v1::DispatchKind::Dispatch,
            dispatch_args: vec![1u32; limits.max_dispatch_args_per_sample + 1],
            topology: 0,
            quad_bits: 0,
            stencil_ref: 0,
            blend_constants: Vec::new(),
            pso_state_hash: 0,
            graphics_state: None,
        };
        check_rejected("max_dispatch_args_per_sample", too_many_args, bad_meta, &list);

        let mut too_many_sampler_words = simple_plan(7, sid, "limit_sampler", "f205000000000007");
        too_many_sampler_words.buffers.push(one_buf(7, 256));
        too_many_sampler_words.samplers.push(ObservedSamplerBinding {
            stage: v1::ShaderStageKind::Compute,
            source: v1::BindingSourceKind::TableSampler,
            root_slot: 0,
            table_slot_offset: 0,
            sampler_words: vec![1u32; limits.max_sampler_words_per_binding + 1],
        });
        check_rejected("max_sampler_words_per_binding", too_many_sampler_words, dispatch_meta(), &list);

        let read = session.finish_and_read_strict();
        assert!(read.capture.pipeline_inputs.is_empty());
        assert_eq!(mock.create_buffer_calls.load(Ordering::SeqCst), 0);
        let footer = read.capture.footers.last().unwrap();
        assert_eq!(footer.input_dropped_pass_cap, 6);
    }

    #[test]
    fn distinct_drop_reason_accounting_staging_pool_pass_cap_and_readback_failed() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new())));
        let sid = session.session_id();

        let make_two_buf_plan = |op_token: u64, name: &str, hash: &str, b0: u64, b1: u64| {
            let mut plan = simple_plan(op_token, sid, name, hash);
            for (slot, len) in [(0u32, b0), (1u32, b1)] {
                if len > 0 {
                    plan.buffers.push(ObservedBufferBinding {
                        stage: v1::ShaderStageKind::Compute,
                        source: v1::BindingSourceKind::TableSrv,
                        root_slot: 0,
                        table_slot_offset: slot,
                        writable_uav: false,
                        title_gpu_va: 0x9000_0000 + u64::from(slot) * 0x0100_0000,
                        buffer: BufferId::from_parts(1200 + op_token as u32 * 4 + slot, 1),
                        byte_offset: 0,
                        byte_len: len,
                        dxgi_format: 0,
                        alias_barrier_needed: false,
                        vb_stride: 0,
                        buffer_shift: 0,
                        buffer_stride: 0,
                    });
                }
            }
            plan
        };

        let six_mib = 6 * 1024 * 1024;
        let over_half_pass = MAX_PASS_CAPTURE_BYTES / 2 + 1024 * 1024;
        let list_cap = HostList::new(CmdListHandle::from_parts(930, 1));
        assert!(record_claimed_for_test(
            &host,
            mock,
            &list_cap,
            list_cap.unnamed(),
            make_two_buf_plan(1, "drop_pass_cap", "f206000000000001", over_half_pass, over_half_pass),
            dispatch_meta()
        ));
        list_cap.reset();
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);

        let pool_hog = host
            .try_allocate_micro_capture_staging(mock, MAX_GPU_STAGING_POOL_BYTES - 4 * 1024 * 1024)
            .expect("reserve all but 4 MiB of the staging pool");
        let key_pool = test_pipeline_id("drop_pool_full");
        let list_pool = HostList::new(CmdListHandle::from_parts(931, 1));
        assert!(
            !record_claimed_for_test(
                &host,
                mock,
                &list_pool,
                list_pool.unnamed(),
                make_two_buf_plan(2, "drop_pool_full", "f206000000000002", six_mib, six_mib),
                dispatch_meta()
            ),
            "staging pool full must refuse pass without double-counting pass cap"
        );
        assert_eq!(reserved_quota_for_test(key_pool), 0);
        drop(pool_hog);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);

        let key_create = test_pipeline_id("drop_create_fail");
        mock.fail_create_buffer.store(true, Ordering::Release);
        let list_create = HostList::new(CmdListHandle::from_parts(932, 1));
        assert!(
            !record_claimed_for_test(
                &host,
                mock,
                &list_create,
                list_create.unnamed(),
                make_two_buf_plan(3, "drop_create_fail", "f206000000000003", 4096, 0),
                dispatch_meta()
            ),
            "create_buffer failure must account as ReadbackFailed, not StagingPoolFull"
        );
        mock.fail_create_buffer.store(false, Ordering::Release);
        assert_eq!(reserved_quota_for_test(key_create), 0);

        let key_map = test_pipeline_id("drop_map_fail");
        let list_map = HostList::new(CmdListHandle::from_parts(933, 1));
        assert!(record_claimed_for_test(
            &host,
            mock,
            &list_map,
            list_map.unnamed(),
            make_two_buf_plan(4, "drop_map_fail", "f206000000000004", 4096, 0),
            dispatch_meta()
        ));
        let mut f_map = super::super::InFlightSubmit { submission: 1, ..Default::default() };
        list_map.attach_micro_captures_for_flight(&mut f_map);
        list_map.note_submitted(1);
        mock.fail_map.store(true, Ordering::Release);
        host.finish_entry_work(&mut f_map);
        mock.fail_map.store(false, Ordering::Release);
        drop(f_map);
        assert_eq!(reserved_quota_for_test(key_map), 0);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);

        let read = session.finish_and_read_strict();
        let footer = read.capture.footers.last().unwrap();
        assert_eq!(footer.input_dropped_pass_cap, 1, "PassCapExceeded counted distinctly");
        assert_eq!(footer.input_dropped_staging_pool, 1, "StagingPoolFull counted distinctly");
        assert_eq!(footer.input_dropped_readback_failed, 2, "create_buffer + map failure counted as ReadbackFailed");
        assert_eq!(footer.input_dropped_flight_failed, 0);
        assert_eq!(footer.input_dropped_backlog, 0);
    }

    struct TestPipe {
        id: u64,
        name: String,
        hash: String,
    }

    fn qkey(name: &str, hash: &str) -> TestPipe {
        TestPipe { id: test_pipeline_id(name), name: name.to_owned(), hash: hash.to_owned() }
    }

    fn enable_session(generation: u64, session_id: u64, cfg: v1::PipelineInputConfig) {
        on_session_change(&InputCaptureState { generation, session_id, config: Some(cfg), blob_dir: None });
    }

    fn disable_session(generation: u64) {
        on_session_change(&InputCaptureState { generation, session_id: 0, config: None, blob_dir: None });
    }

    fn bind_attempt(list: &HostList, key: &TestPipe) -> (MicroCaptureOpScope, Option<BindCaptureContext>) {
        let scope = begin_op_scope(list.id(), list.unnamed());
        let ctx = claim_bind_window(list.id(), list.unnamed(), key.id, &key.name, [key.hash.as_str()]);
        (scope, ctx)
    }

    fn record_ctx(host: &Host, mock: &'static MockMicroCaptureBackend, list: &HostList, ctx: BindCaptureContext, pipe: &TestPipe) -> bool {
        let mut plan = ObservedBindPlan::from_context(ctx);
        plan.stages = simple_plan(0, 0, "", &pipe.hash).stages;
        plan.buffers = vec![ObservedBufferBinding {
            stage: v1::ShaderStageKind::Compute,
            source: v1::BindingSourceKind::RootCbv,
            root_slot: 0,
            table_slot_offset: 0,
            writable_uav: false,
            title_gpu_va: 0x9000_0000,
            buffer: BufferId::from_parts(4_710, 1),
            byte_offset: 0,
            byte_len: 64,
            dxgi_format: 0,
            alias_barrier_needed: false,
            vb_stride: 0,
            buffer_shift: 0,
            buffer_stride: 0,
        }];
        plan_and_record_pass_capture(host, mock, list, list.unnamed(), plan, dispatch_meta())
    }

    fn claim_state() -> Option<WindowClaim> {
        SESSION_STATE.lock().unwrap().claim
    }

    #[test]
    fn closed_window_skips_op_scope_and_never_takes_the_session_lock() {
        let _guard = SessionTestGuard::new();
        enable_legacy_pacer_for_test();
        let list = HostList::new(CmdListHandle::from_parts(1201, 1));
        let key = qkey("closed_pipe", "c105ed0000000001");
        assert!(!capture_window_open());
        assert!(begin_op_scope_if_window_open(list.id(), list.unnamed()).is_none());
        assert!(!has_active_op_scope(), "closed window must not push the thread-local op stack");

        enable_session(1, 1201, enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new()));
        assert!(capture_window_open(), "enable opens the first window immediately");
        let (scope, ctx) = bind_attempt(&list, &key);
        assert!(ctx.is_some());
        assert!(!capture_window_open(), "the claim closes the window");
        mark_claim_recorded(1201, scope.op_token(), true);
        drop(scope);
        assert!(!capture_window_open(), "a spent claim keeps the window closed");
        assert!(begin_op_scope_if_window_open(list.id(), list.unnamed()).is_none());

        let lock_entries = bind_slow_path_entries_for_test();
        let _held = begin_op_scope(list.id(), list.unnamed());
        for _ in 0..1000 {
            assert!(claim_bind_window(list.id(), list.unnamed(), key.id, &key.name, [key.hash.as_str()]).is_none());
        }
        assert_eq!(bind_slow_path_entries_for_test(), lock_entries, "closed window never reaches SESSION_STATE");
    }

    #[test]
    fn bursty_multithread_binds_claim_exactly_one_pass_per_tick() {
        let _guard = SessionTestGuard::new();
        enable_legacy_pacer_for_test();
        enable_session(1, 1202, enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new()));
        const THREADS: usize = 8;
        const BINDS: usize = 500;
        for window in 0..5 {
            if window > 0 {
                assert!(pacer_tick_for_test());
            }
            assert!(capture_window_open());
            let barrier = Arc::new(std::sync::Barrier::new(THREADS));
            let handles: Vec<_> = (0..THREADS)
                .map(|t| {
                    let barrier = Arc::clone(&barrier);
                    std::thread::spawn(move || {
                        let list = HostList::new(CmdListHandle::from_parts(1300 + t as u32, 1));
                        let key = qkey(&format!("burst_{t}"), &format!("b0057{t:011x}"));
                        barrier.wait();
                        let mut claims = 0usize;
                        for _ in 0..BINDS {
                            let (scope, ctx) = bind_attempt(&list, &key);
                            if let Some(ctx) = ctx {
                                claims += 1;
                                mark_claim_recorded(ctx.session_id, ctx.op_token, true);
                            }
                            drop(scope);
                        }
                        claims
                    })
                })
                .collect();
            let total: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
            assert_eq!(total, 1, "window {window}: exactly one claim across {THREADS} threads");
            assert!(!capture_window_open());
        }
    }

    #[test]
    fn lone_filtered_pipeline_is_captured_every_tick_beyond_three_samples() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(enabled_config(MAX_PASS_CAPTURE_BYTES, 0, vec!["f300".to_owned()])));
        advance_frame_for_test(0);
        let list = HostList::new(CmdListHandle::from_parts(1401, 1));
        let lone = qkey("lone_pipe", "f300aaaa00000001");
        let other = qkey("other_pipe", "beef000000000001");

        let mut captured = 0u32;
        for _ in 0..8u32 {
            for _ in 0..3 {
                let (_s, ctx) = bind_attempt(&list, &other);
                assert!(ctx.is_none(), "filtered-out pipeline is never claimed");
            }
            let (scope, ctx) = bind_attempt(&list, &lone);
            assert!(ctx.is_some(), "targeted filter bypasses 1 Hz window throttle");
            assert!(record_ctx(&host, mock, &list, ctx.unwrap(), &lone));
            captured += 1;
            drop(scope);
        }
        assert_eq!(captured, 8);
        assert_eq!(reserved_quota_for_test(lone.id), 8);
        assert_eq!(reserved_quota_for_test(other.id), 0);
        list.reset();
        drop(session);
        drop(host);
    }

    #[test]
    fn filtered_out_binds_are_not_misses() {
        let _guard = SessionTestGuard::new();
        enable_session(1, 1402, enabled_config(MAX_PASS_CAPTURE_BYTES, 0, vec!["f301".to_owned()]));
        advance_frame_for_test(0);
        let list = HostList::new(CmdListHandle::from_parts(1402, 1));
        let other = qkey("other_pipe", "beef000000000002");
        for _ in 0..(ROUND_BUMP_MISSES as usize + 16) {
            let (_s, ctx) = bind_attempt(&list, &other);
            assert!(ctx.is_none());
        }
        advance_frame_for_test(10);
        let (_s, ctx) = bind_attempt(&list, &other);
        assert!(ctx.is_none());
        assert_eq!(round_for_test(), 1, "filtered binds never bump the round");
        assert_eq!(SESSION_STATE.lock().unwrap().window_misses, 0);
        assert!(capture_window_open());
    }

    #[test]
    fn rotation_samples_every_pipeline_before_any_second_sample() {
        let _guard = SessionTestGuard::new();
        enable_legacy_pacer_for_test();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new())));
        advance_frame_for_test(0);
        let list = HostList::new(CmdListHandle::from_parts(1501, 1));
        let keys = [qkey("rot_a", "a0a0000000000001"), qkey("rot_b", "b0b0000000000002"), qkey("rot_c", "c0c0000000000003")];
        let mut order = Vec::new();
        for window in 0..9 {
            if window > 0 {
                assert!(pacer_tick_for_test());
            }
            'frames: for _frame in 0..4 {
                for (i, key) in keys.iter().enumerate() {
                    let (_scope, ctx) = bind_attempt(&list, key);
                    if let Some(ctx) = ctx {
                        assert!(record_ctx(&host, mock, &list, ctx, key));
                        order.push(i);
                        break 'frames;
                    }
                }
                advance_frame_for_test(1);
            }
        }
        assert_eq!(order, vec![0, 1, 2, 0, 1, 2, 0, 1, 2], "A always draws first yet B and C precede A's next sample");
        list.reset();
        drop(session);
        drop(host);
    }

    #[test]
    fn nonzero_max_samples_is_a_hard_per_pipeline_cap() {
        let _guard = SessionTestGuard::new();
        enable_legacy_pacer_for_test();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let mut cfg = enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new());
        cfg.max_samples_per_pipeline = 2;
        let session = TempVeprof::start(Some(cfg));
        advance_frame_for_test(0);
        let list = HostList::new(CmdListHandle::from_parts(1502, 1));
        let key = qkey("cap_pipe", "ca00000000000001");
        let mut captured = 0;
        for window in 0..6 {
            if window > 0 {
                assert!(pacer_tick_for_test());
            }
            for _frame in 0..4 {
                let (_scope, ctx) = bind_attempt(&list, &key);
                if let Some(ctx) = ctx {
                    assert!(record_ctx(&host, mock, &list, ctx, &key));
                    captured += 1;
                }
                advance_frame_for_test(1);
            }
        }
        assert_eq!(captured, 2);
        assert_eq!(reserved_quota_for_test(key.id), 2);
        list.reset();
        drop(session);
        drop(host);
    }

    #[test]
    fn refusal_before_recording_rearms_window_but_recorded_pass_is_spent() {
        let _guard = SessionTestGuard::new();
        enable_legacy_pacer_for_test();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new())));
        let list = HostList::new(CmdListHandle::from_parts(1601, 1));
        let key = qkey("rearm_pipe", "ae00000000000001");

        let (scope, ctx) = bind_attempt(&list, &key);
        assert!(ctx.is_some());
        assert!(!capture_window_open());
        drop(scope);
        assert!(capture_window_open(), "op scope dropped with an unconsumed claim re-arms");
        assert_eq!(claim_state(), None);

        let (scope, ctx) = bind_attempt(&list, &key);
        let mut plan = ObservedBindPlan::from_context(ctx.expect("claim"));
        plan.stages = simple_plan(0, 0, "", "ae00000000000001").stages;
        plan.pipeline_id = 0;
        assert!(!plan_and_record_pass_capture(&host, mock, &list, list.unnamed(), plan, dispatch_meta()));
        assert!(capture_window_open(), "plan refused before recording re-arms at once");
        assert_eq!(reserved_quota_for_test(key.id), 0);
        drop(scope);

        let (scope, ctx) = bind_attempt(&list, &key);
        assert!(ctx.is_some());
        cancel_op_on_draw_refusal(&list, scope.op_token());
        assert!(capture_window_open(), "draw refusal of a claim that recorded no copies re-arms");
        assert_eq!(claim_state(), None);
        drop(scope);

        let (scope, ctx) = bind_attempt(&list, &key);
        assert!(record_ctx(&host, mock, &list, ctx.expect("claim"), &key));
        assert_eq!(reserved_quota_for_test(key.id), 1);
        cancel_op_on_draw_refusal(&list, scope.op_token());
        assert!(!capture_window_open(), "draw refusal after copies were recorded spends the window");
        assert_eq!(reserved_quota_for_test(key.id), 0, "refusal still frees the count");
        assert_eq!(claim_state(), None);
        drop(scope);
        assert!(!capture_window_open());
        assert!(pacer_tick_for_test());

        let (scope, ctx) = bind_attempt(&list, &key);
        assert!(record_ctx(&host, mock, &list, ctx.expect("claim"), &key));
        drop(scope);
        assert!(!capture_window_open(), "recorded and drawn pass spends the window");
        assert_eq!(claim_state(), None);
        list.reset();
        assert_eq!(reserved_quota_for_test(key.id), 0, "later release frees the count");
        assert!(!capture_window_open(), "later release never re-arms");

        let (scope, ctx) = bind_attempt(&list, &key);
        assert!(ctx.is_none());
        drop(scope);
        cancel_op_on_draw_refusal(&list, 0xdead_beef);
        assert!(!capture_window_open(), "refusal of an unclaimed op never re-arms");
        assert!(pacer_tick_for_test());
        assert!(capture_window_open());
        drop(session);
        drop(host);
    }

    #[test]
    fn pacer_tick_defers_while_a_claim_is_in_flight() {
        let _guard = SessionTestGuard::new();
        enable_legacy_pacer_for_test();
        enable_session(1, 1602, enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new()));
        let list = HostList::new(CmdListHandle::from_parts(1602, 1));
        let key = qkey("inflight_pipe", "1f00000000000001");
        let (scope, ctx) = bind_attempt(&list, &key);
        assert!(ctx.is_some());
        assert!(pacer_tick_for_test());
        assert!(!capture_window_open(), "tick never steals an in-flight claim");
        mark_claim_recorded(1602, scope.op_token(), true);
        assert!(!capture_window_open(), "a tick consumed by a pending claim never opens a second window in the same interval");
        drop(scope);
        assert!(!capture_window_open(), "recorded claim stays spent until the next tick");
        assert!(pacer_tick_for_test());
        assert!(capture_window_open());

        let (scope, ctx) = bind_attempt(&list, &key);
        assert!(ctx.is_some());
        assert!(pacer_tick_for_test());
        assert!(!capture_window_open());
        drop(scope);
        assert!(capture_window_open(), "a pending claim that fails before recording re-arms in the same interval");
    }

    #[test]
    fn pacer_spawn_failure_keeps_session_inactive_and_reenable_retries() {
        let _guard = SessionTestGuard::new();
        enable_legacy_pacer_for_test();
        fail_next_pacer_spawn_for_test();
        enable_session(1, 1603, enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new()));
        assert!(!is_active(), "no pacer means no half-active session");
        assert!(!capture_window_open());
        assert_eq!(ACTIVE_SESSION_ID.load(Ordering::Acquire), 0);
        assert_eq!(pacer_live_for_test(), 0);
        assert!(!pacer_tick_for_test());

        enable_session(2, 1603, enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new()));
        assert!(is_active(), "re-enable of the same session retries the spawn");
        assert!(capture_window_open());
        assert_eq!(pacer_live_for_test(), 1);

        fail_next_pacer_spawn_for_test();
        enable_session(3, 1604, enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new()));
        assert!(!is_active(), "a new session whose spawn fails is inactive too");
        assert_eq!(join_stopped_pacers_for_test(), 1, "the old session's pacer is retired");
        assert_eq!(pacer_live_for_test(), 0);
        enable_session(4, 1605, enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new()));
        assert!(is_active());
        assert_eq!(pacer_live_for_test(), 1);
    }

    #[test]
    fn rotation_is_keyed_by_pipeline_id_so_shader_sharing_variants_rotate_separately() {
        let _guard = SessionTestGuard::new();
        enable_legacy_pacer_for_test();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new())));
        advance_frame_for_test(0);
        let list = HostList::new(CmdListHandle::from_parts(1604, 1));
        let variant_a = TestPipe { id: 0x51, name: "shared".to_owned(), hash: "5a5a000000000001".to_owned() };
        let variant_b = TestPipe { id: 0x52, name: "shared".to_owned(), hash: "5a5a000000000001".to_owned() };
        let (scope, ctx) = bind_attempt(&list, &variant_a);
        assert!(record_ctx(&host, mock, &list, ctx.expect("variant A claims"), &variant_a));
        drop(scope);
        assert!(pacer_tick_for_test());
        let (_miss, ctx) = bind_attempt(&list, &variant_a);
        assert!(ctx.is_none(), "variant A already sampled this round");
        let (scope, ctx) = bind_attempt(&list, &variant_b);
        assert!(ctx.is_some(), "same name and shaders but a distinct pipeline id is still unsampled");
        assert!(record_ctx(&host, mock, &list, ctx.unwrap(), &variant_b));
        drop(scope);
        assert_eq!(reserved_quota_for_test(0x51), 1);
        assert_eq!(reserved_quota_for_test(0x52), 1);
        list.reset();
        drop(session);
        drop(host);
    }

    #[test]
    fn enable_disable_reenable_resets_rotation_and_stops_pacer() {
        let _guard = SessionTestGuard::new();
        enable_legacy_pacer_for_test();
        assert_eq!(PACE_INTERVAL, Duration::from_millis(1_000));
        assert_eq!(pacer_live_for_test(), 0);
        enable_session(1, 1701, enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new()));
        assert_eq!(pacer_live_for_test(), 1);
        assert!(capture_window_open());
        let list = HostList::new(CmdListHandle::from_parts(1701, 1));
        let (scope, ctx) = bind_attempt(&list, &qkey("cycle_pipe", "cc00000000000001"));
        assert!(ctx.is_some());
        {
            let mut state = SESSION_STATE.lock().unwrap();
            state.round = 7;
            state.reserved_counts.get_or_insert_with(HashMap::new).insert(qkey("cycle_pipe", "cc00000000000001").id, 6);
        }
        enable_session(2, 1701, enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new()));
        assert_eq!(join_stopped_pacers_for_test(), 0, "same-session notification keeps the pacer");
        assert_eq!(round_for_test(), 7);

        disable_session(3);
        assert!(!is_active());
        assert!(!capture_window_open());
        assert_eq!(join_stopped_pacers_for_test(), 1, "disable unparks the pacer, which exits promptly");
        assert_eq!(pacer_live_for_test(), 0);
        assert!(!pacer_tick_for_test(), "tick on a dead session is a no-op");
        assert!(!capture_window_open());
        drop(scope);
        assert!(!capture_window_open(), "stale claim never re-arms a disabled session");
        {
            let state = SESSION_STATE.lock().unwrap();
            assert_eq!(state.claim, None);
            assert_eq!(state.round, 1);
            assert!(state.reserved_counts.is_none());
        }

        enable_session(4, 1701, enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new()));
        assert_eq!(pacer_live_for_test(), 1);
        assert!(capture_window_open());
        assert_eq!(round_for_test(), 1);
        assert_eq!(reserved_quota_for_test(qkey("cycle_pipe", "cc00000000000001").id), 0);

        enable_session(5, 1702, enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new()));
        assert_eq!(join_stopped_pacers_for_test(), 1, "a new session id retires the old pacer");
        assert_eq!(pacer_live_for_test(), 1);
        disable_session(6);
        assert_eq!(join_stopped_pacers_for_test(), 1);
        assert_eq!(pacer_live_for_test(), 0);
    }

    #[test]
    fn pace_interval_env_parses_millis_with_a_1ms_floor() {
        assert_eq!(parse_pace_interval_ms(None), Duration::from_millis(1_000));
        assert_eq!(parse_pace_interval_ms(Some("50")), Duration::from_millis(50));
        assert_eq!(parse_pace_interval_ms(Some("0")), Duration::from_millis(1));
        assert_eq!(parse_pace_interval_ms(Some("bogus")), PACE_INTERVAL);
        assert_eq!(parse_pace_interval_ms(Some("-5")), PACE_INTERVAL);
    }

    #[test]
    fn copyable_plane_blocks_cover_depth_stencil_srgb_and_uint_casts() {
        let depth = copyable_texture_plane_block(DxgiFormat(40), HostAspects::Depth, 0).expect("D32_FLOAT depth");
        assert_eq!((depth.bytes, depth.dim), (4, 1));
        assert!(copyable_texture_plane_block(DxgiFormat(39), HostAspects::Depth, 0).is_some(), "R32_TYPELESS depth");
        assert!(copyable_texture_plane_block(DxgiFormat(40), HostAspects::Depth, 1).is_none(), "depth has one plane");
        assert!(copyable_texture_plane_block(DxgiFormat(45), HostAspects::DepthStencil, 0).is_some(), "D24S8 depth");
        assert!(copyable_texture_plane_block(DxgiFormat(45), HostAspects::DepthStencil, 1).is_some(), "D24S8 stencil");
        assert!(copyable_texture_plane_block(DxgiFormat(45), HostAspects::DepthStencil, 2).is_none());
        assert!(copyable_texture_plane_block(DxgiFormat(28), HostAspects::DepthStencil, 0).is_none(), "colour as DS");
        let srgb = copyable_texture_plane_block(DxgiFormat(29), HostAspects::Color, 0).expect("sRGB colour");
        assert_eq!((srgb.bytes, srgb.dim), (4, 1));
        assert!(copyable_texture_plane_block(DxgiFormat(42), HostAspects::Color, 0).is_some(), "R32_UINT colour");
        assert!(copyable_texture_plane_block(DxgiFormat(28), HostAspects::Color, 1).is_none(), "colour has one plane");
    }

    #[test]
    fn event_textures_bracket_from_their_rest_state() {
        let shader_read = vesuvite_gpu_abi::ResourceState::ALL_SHADER_RESOURCE.0;
        assert!(matches!(
            event_texture_bracket(shader_read),
            (TextureBracketMode::Around(6), 6)
        ));
        assert!(matches!(
            event_texture_bracket(shader_read | vesuvite_gpu_abi::ResourceState::COPY_SOURCE.0),
            (TextureBracketMode::LayoutFreeGlobalOnly, 1)
        ));
    }

    fn committed_tex(id: u32, layout: u32) -> Arc<crate::resource::HostTexture> {
        let desc = ResourceDesc {
            dimension: DIM_TEXTURE2D,
            width: 8,
            height: 8,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DxgiFormat::R8G8B8A8_UNORM,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            ..ResourceDesc::default()
        };
        crate::resource::HostTexture::test_with_shape(ImageId::from_parts(id, 1), ImageShape::of(&desc, false), layout)
    }

    fn table_binding(tex: &Arc<crate::resource::HostTexture>, source: v1::BindingSourceKind) -> ObservedTextureBinding {
        ObservedTextureBinding {
            stage: v1::ShaderStageKind::Compute,
            source,
            root_slot: 0,
            table_slot_offset: 0,
            writable_uav: source == v1::BindingSourceKind::TableUav,
            title_gpu_va: 0x4400_0000,
            texture: CapturedTexture::Host(Arc::clone(tex)),
            first_mip: 0,
            mip_count: 1,
            first_slice: 0,
            slice_count: 1,
            plane: 0,
            metadata_only: false,
            view_dxgi_format: 0,
            component_mapping: 0,
        }
    }

    #[test]
    fn committed_layouts_0_to_7_bracket_only_when_compatible_and_unshared() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let srv = v1::BindingSourceKind::TableSrv;
        let uav = v1::BindingSourceKind::TableUav;
        for (i, (layout, source)) in [(6u32, srv), (5, srv), (3, uav)].into_iter().enumerate() {
            let tex = committed_tex(1900 + i as u32, layout);
            let list = HostList::new(CmdListHandle::from_parts(1900 + i as u32, 1));
            let t = table_binding(&tex, source);
            let got = host_texture_bracket(&host, &list, &tex, &t, 0, 0);
            assert!(
                matches!(got, Ok((TextureBracketMode::Around(l), o)) if l == layout && o == layout),
                "committed layout {layout} with no pending transition brackets around itself"
            );

            let other = HostList::new(CmdListHandle::from_parts(1950 + i as u32, 1));
            other.stated(&tex, crate::barriers::WHOLE, crate::barriers::LAYOUT_COMMON, false);
            let got = host_texture_bracket(&host, &list, &tex, &t, 0, 0);
            assert!(
                matches!(got, Ok((TextureBracketMode::LayoutFreeGlobalOnly, o)) if o == layout),
                "another unsubmitted list's transition of {layout} falls back to global-only GENERAL barrier"
            );
            other.reset();
            let got = host_texture_bracket(&host, &list, &tex, &t, 0, 0);
            assert!(matches!(got, Ok((TextureBracketMode::Around(_), _))), "a reset list holds no transition");
        }

        let rt = committed_tex(1910, 2);
        let list = HostList::new(CmdListHandle::from_parts(1910, 1));
        let got = host_texture_bracket(&host, &list, &rt, &table_binding(&rt, srv), 0, 0);
        assert!(
            matches!(got, Ok((TextureBracketMode::LayoutFreeGlobalOnly, 2))),
            "an SRV read of a committed render target uses global-only barrier, never Around(2)"
        );
        let past = committed_tex(1911, 8);
        let got = host_texture_bracket(&host, &list, &past, &table_binding(&past, srv), 0, 0);
        assert!(
            matches!(got, Ok((TextureBracketMode::LayoutFreeGlobalOnly, 8))),
            "non-swapchain layouts 8..=29 use global-only barrier"
        );

        let displayed = committed_tex(1912, LAYOUT_DISPLAYED);
        let got = host_texture_bracket(&host, &list, &displayed, &table_binding(&displayed, srv), 0, 0);
        assert!(
            matches!(&got, Err((v1::UnsupportedBindingReason::ImageLayoutAmbiguous, d)) if d == "unproven_layout=31"),
            "swapchain LAYOUT_DISPLAYED (31) must fail closed"
        );

        let committed_undef = committed_tex(1913, crate::barriers::LAYOUT_UNDEFINED);
        let got = host_texture_bracket(&host, &list, &committed_undef, &table_binding(&committed_undef, srv), 0, 0);
        assert!(
            matches!(got, Ok((TextureBracketMode::LayoutFreeGlobalOnly, crate::barriers::LAYOUT_COMMON))),
            "non-placed committed UNDEFINED image is initialized to GENERAL by init_tracker"
        );

        let desc = ResourceDesc {
            dimension: DIM_TEXTURE2D,
            width: 8,
            height: 8,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DxgiFormat::R8G8B8A8_UNORM,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            ..ResourceDesc::default()
        };
        let placed_undef = crate::resource::HostTexture::test_with_shape_and_flags(
            ImageId::from_parts(1914, 1),
            ImageShape::of(&desc, false),
            crate::barriers::LAYOUT_UNDEFINED,
            0,
            true,
        );
        let got = host_texture_bracket(&host, &list, &placed_undef, &table_binding(&placed_undef, srv), 0, 0);
        assert!(
            matches!(got, Ok((TextureBracketMode::LayoutFreeGlobalOnly, crate::barriers::LAYOUT_UNDEFINED))),
            "a placed image is read as the pass reads it, by a copy that moves no layout"
        );

        let recorded_undef = committed_tex(1915, crate::barriers::LAYOUT_COMMON);
        list.stated(&recorded_undef, crate::barriers::WHOLE, crate::barriers::LAYOUT_UNDEFINED, false);
        let got = host_texture_bracket(&host, &list, &recorded_undef, &table_binding(&recorded_undef, srv), 0, 0);
        assert!(
            matches!(&got, Err((v1::UnsupportedBindingReason::ImageLayoutUndefined, d)) if d == "recorded_layout_undefined"),
            "explicitly recorded UNDEFINED layout on list must fail closed"
        );
        list.reset();
    }

    #[test]
    fn pending_transition_on_another_list_records_zero_barriers() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new())));
        let sid = session.session_id();
        let tex = committed_tex(1920, 6);
        let desc = ResourceDesc {
            dimension: DIM_TEXTURE2D,
            width: 8,
            height: 8,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DxgiFormat::R8G8B8A8_UNORM,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            ..ResourceDesc::default()
        };
        mock.register_image(tex.image, desc);
        let other = HostList::new(CmdListHandle::from_parts(1921, 1));
        other.stated(&tex, crate::barriers::WHOLE, crate::barriers::LAYOUT_COMMON, false);
        let list = HostList::new(CmdListHandle::from_parts(1922, 1));
        let mut plan = simple_plan(40, sid, "pending_other", "f2c0000000000001");
        plan.textures.push(table_binding(&tex, v1::BindingSourceKind::TableSrv));
        mock.barriers.lock().unwrap().clear();
        mock.tex_copies.lock().unwrap().clear();
        assert!(record_claimed_for_test(&host, mock, &list, list.unnamed(), plan, dispatch_meta()));
        {
            let barriers = mock.barriers.lock().unwrap();
            assert_eq!(barriers.len(), 2, "LayoutFreeGlobalOnly emits pre and post global barriers");
            assert!(barriers.iter().all(|(_, tex_b, _)| tex_b.is_empty()), "zero TextureBarriers emitted");
            assert!(barriers.iter().all(|(glob_b, _, _)| glob_b.len() == 1), "global memory barriers emitted");
        }
        assert_eq!(mock.tex_copies.lock().unwrap().len(), 1);
        {
            let d = list.deferred.lock().unwrap();
            assert!(d.micro_captures[0].sample.unsupported_bindings.is_empty());
            assert_eq!(d.micro_captures[0].sample.bindings.len(), 1);
        }
        list.reset();
        other.reset();

        let displayed = committed_tex(1925, LAYOUT_DISPLAYED);
        mock.register_image(displayed.image, desc);
        let list_disp = HostList::new(CmdListHandle::from_parts(1926, 1));
        let mut plan_disp = simple_plan(41, sid, "displayed_reject", "f2c0000000000002");
        plan_disp.textures.push(table_binding(&displayed, v1::BindingSourceKind::TableSrv));
        mock.barriers.lock().unwrap().clear();
        mock.tex_copies.lock().unwrap().clear();
        assert!(record_claimed_for_test(&host, mock, &list_disp, list_disp.unnamed(), plan_disp, dispatch_meta()));
        assert!(mock.barriers.lock().unwrap().is_empty(), "rejected swapchain layout emits zero barriers");
        assert!(mock.tex_copies.lock().unwrap().is_empty());
        {
            let d = list_disp.deferred.lock().unwrap();
            let unsupported = &d.micro_captures[0].sample.unsupported_bindings;
            assert_eq!(unsupported.len(), 1);
            assert_eq!(unsupported[0].reason, v1::UnsupportedBindingReason::ImageLayoutAmbiguous as i32);
        }
        list_disp.reset();
        drop(session);
    }

    #[test]
    fn wave2a_depth_bounds_sampler_heap_stride_plane_and_resource_mips_roundtrip() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(enabled_config(MAX_PASS_CAPTURE_BYTES, 0, Vec::new())));
        let sid = session.session_id();

        let ds_id = ImageId::from_parts(9_601, 1);
        let ds_desc = ResourceDesc {
            dimension: DIM_TEXTURE2D,
            width: 8,
            height: 8,
            depth_or_array_size: 1,
            mip_levels: 4,
            format: DxgiFormat::D24_UNORM_S8_UINT,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            ..ResourceDesc::default()
        };
        mock.register_image(ds_id, ds_desc);
        let ds_tex = crate::resource::HostTexture::test_with_shape(
            ds_id,
            ImageShape::of(&ds_desc, false),
            crate::barriers::LAYOUT_COMMON,
        );

        let rt_id = ImageId::from_parts(9_602, 1);
        let rt_desc = ResourceDesc {
            dimension: DIM_TEXTURE2D,
            width: 16,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 5,
            format: DxgiFormat::R8G8B8A8_UNORM,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            ..ResourceDesc::default()
        };
        mock.register_image(rt_id, rt_desc);
        let rt_tex = crate::resource::HostTexture::test_with_shape(
            rt_id,
            ImageShape::of(&rt_desc, false),
            crate::barriers::LAYOUT_COMMON,
        );

        let list = HostList::new(CmdListHandle::from_parts(9_610, 1));
        list.stated(&ds_tex, crate::barriers::WHOLE, crate::barriers::LAYOUT_COMMON, false);

        let sampler_words = vec![0x15, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 10.0f32.to_bits()];
        let mut plan = ObservedBindPlan {
            op_token: 61,
            session_id: sid,
            pipeline_id: test_pipeline_id("wave2a_roundtrip"),
            pipeline_name: "wave2a_roundtrip".to_owned(),
            stages: vec![ObservedStageSnapshot {
                stage: v1::ShaderStageKind::Pixel,
                shader_hash: "0000000000002a01".to_owned(),
            }],
            buffers: vec![
                ObservedBufferBinding {
                    stage: v1::ShaderStageKind::Pixel,
                    source: v1::BindingSourceKind::TableSrv,
                    root_slot: 0,
                    table_slot_offset: 0,
                    writable_uav: false,
                    title_gpu_va: 0x1000_0000,
                    buffer: BufferId::from_parts(9_620, 1),
                    byte_offset: 0,
                    byte_len: 64,
                    dxgi_format: 0,
                    alias_barrier_needed: false,
                    vb_stride: 0,
                    buffer_shift: 4,
                    buffer_stride: 32,
                },
                ObservedBufferBinding {
                    stage: v1::ShaderStageKind::Pixel,
                    source: v1::BindingSourceKind::TableSrv,
                    root_slot: 0,
                    table_slot_offset: 1,
                    writable_uav: false,
                    title_gpu_va: 0x1000_1000,
                    buffer: BufferId::from_parts(9_621, 1),
                    byte_offset: 0,
                    byte_len: 0,
                    dxgi_format: 39,
                    alias_barrier_needed: false,
                    vb_stride: 0,
                    buffer_shift: 0,
                    buffer_stride: 1,
                },
            ],
            textures: vec![
                ObservedTextureBinding {
                    stage: v1::ShaderStageKind::Pixel,
                    source: v1::BindingSourceKind::RenderTarget,
                    root_slot: 0,
                    table_slot_offset: 0,
                    writable_uav: false,
                    title_gpu_va: 0x2000_0000,
                    texture: CapturedTexture::Host(Arc::clone(&rt_tex)),
                    first_mip: 1,
                    mip_count: 1,
                    first_slice: 0,
                    slice_count: 1,
                    plane: 1,
                    metadata_only: true,
                    view_dxgi_format: DxgiFormat::R8G8B8A8_UNORM.0,
                    component_mapping: 0,
                },
                ObservedTextureBinding {
                    stage: v1::ShaderStageKind::Pixel,
                    source: v1::BindingSourceKind::TableSrv,
                    root_slot: 1,
                    table_slot_offset: 2,
                    writable_uav: false,
                    title_gpu_va: 0x3000_0000,
                    texture: CapturedTexture::Host(Arc::clone(&ds_tex)),
                    first_mip: 0,
                    mip_count: 1,
                    first_slice: 0,
                    slice_count: 1,
                    plane: 1,
                    metadata_only: false,
                    view_dxgi_format: DxgiFormat::R8_TYPELESS.0,
                    component_mapping: 0x1688,
                },
            ],
            samplers: vec![ObservedSamplerBinding {
                stage: v1::ShaderStageKind::Pixel,
                source: v1::BindingSourceKind::SamplerHeap,
                root_slot: 0,
                table_slot_offset: 5,
                sampler_words: sampler_words.clone(),
            }],
            unsupported: Vec::new(),
            depth_bounds: Some((0.25, 0.75)),
            raster_area: None,
            pair: None,
            records: None,
        };

        let mut bad_bounds = plan.clone();
        bad_bounds.op_token = 62;
        bad_bounds.depth_bounds = Some((f32::NAN, 1.0));
        assert!(
            !record_claimed_for_test(&host, mock, &list, list.unnamed(), bad_bounds, dispatch_meta()),
            "non-finite depth_bounds must be rejected before staging"
        );

        let mut bad_sampler = plan.clone();
        bad_sampler.op_token = 63;
        bad_sampler.samplers[0].root_slot = 1;
        assert!(
            !record_claimed_for_test(&host, mock, &list, list.unnamed(), bad_sampler, dispatch_meta()),
            "SamplerHeap binding with nonzero root_slot must be rejected before staging"
        );

        plan.op_token = 64;
        assert!(record_claimed_for_test(&host, mock, &list, list.unnamed(), plan, dispatch_meta()));
        let mut flight = super::super::InFlightSubmit { submission: 64, ..Default::default() };
        list.attach_micro_captures_for_flight(&mut flight);
        list.note_submitted(64);
        host.finish_entry_work(&mut flight);

        let (read, blobs) = session.finish_and_read_strict_with_store();
        assert!(vesuvite_perf_format::validate_pipeline_inputs_with_store(&read.capture, Some(blobs.store())).is_ok());
        assert_eq!(read.capture.pipeline_inputs.len(), 1);
        let sample = &read.capture.pipeline_inputs[0];
        assert_eq!(sample.depth_bounds, vec![0.25, 0.75]);
        assert_eq!(sample.bindings.len(), 5);

        let sh = &sample.bindings[0];
        assert_eq!(sh.source, v1::BindingSourceKind::SamplerHeap as i32);
        assert_eq!(sh.resource_kind, v1::ResourceKind::Sampler as i32);
        assert_eq!(sh.root_slot, 0);
        assert_eq!(sh.table_slot_offset, 5);
        assert_eq!(sh.sampler_words, sampler_words);
        assert_eq!((sh.byte_len, sh.buffer_stride, sh.plane_slice, sh.resource_mip_levels), (0, 0, 0, 0));

        assert_eq!((sample.bindings[1].buffer_stride, sample.bindings[1].buffer_shift), (32, 4));
        assert_eq!((sample.bindings[2].buffer_stride, sample.bindings[2].dxgi_format), (1, 39));
        assert_eq!((sample.bindings[3].plane_slice, sample.bindings[3].resource_mip_levels), (1, 5));
        assert_eq!((sample.bindings[4].plane_slice, sample.bindings[4].resource_mip_levels), (1, 4));
        assert_eq!([3, 4].map(|i| sample.bindings[i].view_component_mapping), [0, 0x1688]);
    }
}

#[cfg(test)]
mod staging_publish_tests {
    use std::sync::Barrier;
    use std::thread::ThreadId;

    use super::super::InFlightSubmit;
    use super::test_support::{MockMicroCaptureBackend, SessionTestGuard, TempVeprof};
    use super::*;
    use vesuvite_perf_format::content_hash;

    fn cfg() -> v1::PipelineInputConfig {
        v1::PipelineInputConfig {
            enabled: true,
            max_samples_per_pipeline: 0,
            max_pass_bytes: MAX_PASS_CAPTURE_BYTES,
            max_staging_pool_bytes: MAX_GPU_STAGING_POOL_BYTES,
            max_host_backlog_bytes: 0,
            hash_filter: Vec::new(),
            pair_selection: String::new(),
        }
    }

    struct Captured {
        flight: InFlightSubmit,
        staging: BufferId,
        pipeline_id: u64,
        _list: HostList,
    }

    fn capture(
        host: &Host,
        mock: &'static MockMicroCaptureBackend,
        sid: u64,
        op: u64,
        payload: &[u8],
    ) -> Captured {
        let name = format!("pool_pipe_{op}");
        let pipeline_id = test_pipeline_id(&name);
        let list = HostList::new(CmdListHandle::from_parts(9_000 + op as u32, 1));
        let plan = ObservedBindPlan {
            op_token: op,
            session_id: sid,
            pipeline_id,
            pipeline_name: name,
            stages: vec![ObservedStageSnapshot {
                stage: v1::ShaderStageKind::Compute,
                shader_hash: format!("{op:016x}"),
            }],
            buffers: vec![ObservedBufferBinding {
                stage: v1::ShaderStageKind::Compute,
                source: v1::BindingSourceKind::RootCbv,
                root_slot: 0,
                table_slot_offset: 0,
                writable_uav: false,
                title_gpu_va: 0x9000_0000,
                buffer: BufferId::from_parts(8_000 + op as u32, 1),
                byte_offset: 0,
                byte_len: payload.len() as u64,
                dxgi_format: 0,
                alias_barrier_needed: false,
                vb_stride: 0,
                buffer_shift: 0,
                buffer_stride: 0,
            }],
            textures: Vec::new(),
            samplers: Vec::new(),
            unsupported: Vec::new(),
            depth_bounds: None,
            raster_area: None,
            pair: None,
            records: None,
        };
        let meta = DispatchCaptureMeta {
            dispatch_kind: v1::DispatchKind::Dispatch,
            dispatch_args: vec![1, 1, 1],
            topology: 0,
            quad_bits: 0,
            stencil_ref: 0,
            blend_constants: Vec::new(),
            pso_state_hash: 0,
            graphics_state: None,
        };
        assert!(record_claimed_for_test(host, mock, &list, list.unnamed(), plan, meta));
        let mut flight = InFlightSubmit { submission: op, ..Default::default() };
        list.attach_micro_captures_for_flight(&mut flight);
        list.note_submitted(op);
        let cap = &flight.micro_captures[0];
        let staging = cap.staging.as_ref().expect("staging lease").buffer();
        let StagedSliceKind::Buffer { staging_offset, .. } = cap.slices[0].kind else {
            panic!("buffer slice expected");
        };
        mock.write_buffer(staging, staging_offset as usize, payload);
        Captured { flight, staging, pipeline_id, _list: list }
    }

    fn capture_after_shutdown_flight(sid: u64) -> InFlightSubmit {
        let cap = PendingMicroCapture {
            peek: false,
        pixels: None,
            op_token: 99,
            session_id: sid,
            pipeline_id: test_pipeline_id("late_after_shutdown"),
            quota_active: false,
            cancelled: false,
            targeted: false,
            blob_dir: None,
            staging: None,
            slices: Vec::new(),
            pipeline_name: "late_after_shutdown".to_owned(),
            stage_shader_hashes: Vec::new(),
            unsupported_details: Vec::new(),
            sample: v1::PipelineInputSample::default(),
        };
        InFlightSubmit { submission: 99, micro_captures: vec![cap], ..Default::default() }
    }

    fn blob_shas(read: &vesuvite_perf_format::ReadCapture) -> Vec<Vec<u8>> {
        read.capture.pipeline_inputs.iter().map(|s| s.bindings[0].blob_sha256.to_vec()).collect()
    }

    fn gate_first_job(hub: &MicroCaptureHub) -> (Arc<Barrier>, Arc<Barrier>, Arc<Mutex<Option<ThreadId>>>) {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let ran_on = Arc::new(Mutex::new(None));
        let first = AtomicBool::new(true);
        let (e, r, t) = (Arc::clone(&entered), Arc::clone(&release), Arc::clone(&ran_on));
        hub.set_publish_hook_for_test(Some(Arc::new(move || {
            if first.swap(false, Ordering::AcqRel) {
                *t.lock().unwrap() = Some(std::thread::current().id());
                e.wait();
                r.wait();
            }
        })));
        (entered, release, ran_on)
    }

    #[test]
    fn sequential_captures_reuse_one_staging_buffer() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(cfg()));
        let sid = session.session_id();

        let mut a = capture(&host, mock, sid, 1, &[0x11; 64]);
        host.finish_entry_work(&mut a.flight);
        let mut b = capture(&host, mock, sid, 2, &[0x22; 64]);
        assert_eq!(b.staging, a.staging, "second capture reuses the retired staging buffer");
        host.finish_entry_work(&mut b.flight);

        assert_eq!(mock.create_buffer_calls.load(Ordering::SeqCst), 1);
        assert_eq!(mock.destroy_count(a.staging), 0);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);
        assert_eq!(host.micro_capture_hub().charged_staging_bytes(), MIN_STAGING_CLASS_BYTES);
        let read = session.finish_and_read_strict();
        assert_eq!(
            blob_shas(&read),
            vec![content_hash(&[0x11; 64]).to_vec(), content_hash(&[0x22; 64]).to_vec()],
            "reused buffer must not leak the previous capture's bytes"
        );
    }

    #[test]
    fn idle_pool_is_bounded_and_pool_full_evicts_idle() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(cfg()));
        let hub = Arc::clone(host.micro_capture_hub());

        let leases: Vec<_> = (0..3)
            .map(|_| host.try_allocate_micro_capture_staging(mock, 4096).expect("small lease"))
            .collect();
        let ids: Vec<_> = leases.iter().map(|l| l.buffer()).collect();
        assert!(leases.iter().all(|l| l.size_bytes() == MIN_STAGING_CLASS_BYTES));
        leases.iter().for_each(|l| l.arm_recycle());
        drop(leases);
        let idle = hub.idle_staging_buffers();
        assert_eq!(idle.len(), IDLE_STAGING_MAX);
        assert_eq!(ids.iter().map(|id| mock.destroy_count(*id)).sum::<usize>(), 1, "overflow lease destroyed");
        assert_eq!(hub.charged_staging_bytes(), 2 * MIN_STAGING_CLASS_BYTES, "idle bytes stay charged");
        assert_eq!(hub.live_staging_bytes(), 0);

        let mib = 1024 * 1024;
        let competing_bytes = MAX_STAGING_CLASS_BYTES + 8 * mib;
        let big = host
            .try_allocate_micro_capture_staging(mock, MAX_GPU_STAGING_POOL_BYTES - competing_bytes)
            .expect("pool minus competing bytes");
        big.arm_recycle();
        let competing = host
            .try_allocate_micro_capture_staging(mock, competing_bytes)
            .expect("an exact non-class lease fits once idle buffers are evicted");
        assert!(hub.idle_staging_buffers().is_empty());
        for id in &idle {
            assert_eq!(mock.destroy_count(*id), 1, "evicted idle buffer destroyed");
        }
        assert_eq!(hub.charged_staging_bytes(), MAX_GPU_STAGING_POOL_BYTES);
        drop(competing);
        drop(big);
        assert!(hub.idle_staging_buffers().is_empty(), "non-class sizes are never recycled");
        assert_eq!(hub.charged_staging_bytes(), 0);
        drop(session);
    }

    #[test]
    fn session_disable_trims_idle_staging_at_reap() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(cfg()));
        let hub = Arc::clone(host.micro_capture_hub());

        let a = host.try_allocate_micro_capture_staging(mock, 4096).expect("lease a");
        let b = host.try_allocate_micro_capture_staging(mock, 1024 * 1024).expect("lease b");
        a.arm_recycle();
        b.arm_recycle();
        drop((a, b));
        let idle = hub.idle_staging_buffers();
        assert_eq!(idle.len(), 2);

        let _ = session.finish_and_read_strict();
        assert!(!is_active());
        assert_eq!(idle.iter().map(|id| mock.destroy_count(*id)).sum::<usize>(), 0);
        host.reap_in_flight();
        for id in &idle {
            assert_eq!(mock.destroy_count(*id), 1, "inactive session trims idle staging");
        }
        assert!(hub.idle_staging_buffers().is_empty());
        assert_eq!(hub.charged_staging_bytes(), 0);
        assert_eq!(mock.resident_bytes.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn reap_enqueue_defers_readback_and_hash_to_publish_worker() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let hub = Arc::clone(host.micro_capture_hub());
        hub.set_inline_publish_for_test(false);
        let session = TempVeprof::start(Some(cfg()));
        let sid = session.session_id();
        let (entered, release, ran_on) = gate_first_job(&hub);

        let payload = [0x5Au8; 96];
        let mut c = capture(&host, mock, sid, 1, &payload);
        let maps_before = mock.map_calls.load(Ordering::SeqCst);
        host.finish_entry_work(&mut c.flight);
        assert!(c.flight.micro_captures.is_empty() && c.flight.micro_capture_leases.is_empty());
        entered.wait();
        assert_ne!(*ran_on.lock().unwrap(), Some(std::thread::current().id()));
        assert_eq!(mock.map_calls.load(Ordering::SeqCst), maps_before, "reap thread never touched mapped staging");
        release.wait();
        hub.wait_publish_idle_for_test();

        assert_eq!(hub.live_staging_bytes(), 0);
        assert_eq!(hub.idle_staging_buffers(), vec![c.staging]);
        let read = session.finish_and_read_strict();
        assert_eq!(blob_shas(&read), vec![content_hash(&payload).to_vec()]);
        assert_eq!(read.capture.pipeline_inputs[0].submission_id, 1);
        hub.set_publish_hook_for_test(None);
    }

    #[test]
    fn shutdown_drains_admitted_publish_jobs_then_joins_worker() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host")));
        let hub = Arc::clone(host.micro_capture_hub());
        hub.set_inline_publish_for_test(false);
        let session = TempVeprof::start(Some(cfg()));
        let sid = session.session_id();
        let (entered, release, _) = gate_first_job(&hub);

        let mut a = capture(host, mock, sid, 1, &[0xA1; 64]);
        let mut b = capture(host, mock, sid, 2, &[0xB2; 64]);
        assert_ne!(a.staging, b.staging);
        host.finish_entry_work(&mut a.flight);
        entered.wait();
        host.finish_entry_work(&mut b.flight);

        let wait_sig = Arc::new((Mutex::new(false), Condvar::new()));
        let wait_sig_t = Arc::clone(&wait_sig);
        let shutdown = std::thread::spawn(move || {
            let _sig = super::super::test_gate::arm_signal(
                super::super::test_gate::SignalSite::MicroCaptureWaitBackendOpsIdle,
                wait_sig_t,
            );
            host.quiesce_for_shutdown();
        });
        {
            let (mu, cv) = &*wait_sig;
            let g = mu.lock().unwrap();
            let (g, timeout) =
                cv.wait_timeout_while(g, Duration::from_secs(5), |seen| !*seen).unwrap();
            assert!(!timeout.timed_out() && *g, "shutdown waits on queued publish jobs");
        }
        release.wait();
        shutdown.join().expect("shutdown completes once the worker drains");

        assert!(hub.publisher_closed_for_test(), "worker joined and publisher closed");
        assert_eq!(reserved_quota_for_test(a.pipeline_id), 1, "admitted job published before quiesce returned");
        assert_eq!(reserved_quota_for_test(b.pipeline_id), 1);
        assert_eq!(mock.destroy_count(a.staging), 1, "shutdown never recycles");
        assert_eq!(mock.destroy_count(b.staging), 1);
        assert!(hub.idle_staging_buffers().is_empty());
        assert_eq!(hub.charged_staging_bytes(), 0);
        assert_eq!(mock.resident_bytes.load(Ordering::SeqCst), 0);
        assert_eq!(mock.calls_after_shutdown.load(Ordering::SeqCst), 0);
        let mut late = capture_after_shutdown_flight(sid);
        host.finish_entry_work(&mut late);
        assert!(hub.publisher_closed_for_test(), "no worker respawn after shutdown");
        let read = session.finish_and_read_strict();
        assert_eq!(
            blob_shas(&read),
            vec![content_hash(&[0xA1; 64]).to_vec(), content_hash(&[0xB2; 64]).to_vec()],
            "only jobs admitted before shutdown publish"
        );
        hub.set_publish_hook_for_test(None);
    }

    #[test]
    fn device_loss_with_jumped_serials_hang_drains_without_recycling() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let hub = Arc::clone(host.micro_capture_hub());
        let session = TempVeprof::start(Some(cfg()));
        let sid = session.session_id();

        let mut c = capture(&host, mock, sid, 1, &[0x33; 64]);
        c.flight.fence_val = 5;
        c.flight.serial = 5;
        mock.set_completed_serials([5, 0, 0]);
        mock.set_device_removed(Some("lost: serials jumped, copy fence never signaled"));
        assert!(mock.fence_completed_value(host.fence) < 5, "fence stays unsignaled");
        host.finish_entry_work(&mut c.flight);

        assert_eq!(reserved_quota_for_test(c.pipeline_id), 1, "quota retained for published capture");
        assert_eq!(mock.destroy_count(c.staging), 1, "staging destroyed, never recycled");
        assert!(hub.idle_staging_buffers().is_empty());
        assert_eq!(hub.charged_staging_bytes(), 0);
        let (read, blobs) = session.finish_and_read_strict_with_store();
        assert_eq!(read.capture.pipeline_inputs.len(), 1, "pre-dispatch staging saved on device loss");
        assert_eq!(read.capture.footers.last().unwrap().input_dropped_flight_failed, 0);
        assert!(vesuvite_perf_format::validate_pipeline_inputs_with_store(&read.capture, Some(blobs.store())).is_ok());
        assert_eq!(blob_shas(&read), vec![content_hash(&[0x33; 64]).to_vec()]);
    }

    #[test]
    fn device_loss_after_enqueue_is_rechecked_and_hang_drained_by_publish_worker() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let hub = Arc::clone(host.micro_capture_hub());
        hub.set_inline_publish_for_test(false);
        let session = TempVeprof::start(Some(cfg()));
        let sid = session.session_id();
        let (entered, release, _) = gate_first_job(&hub);

        let mut c = capture(&host, mock, sid, 1, &[0x44; 64]);
        host.finish_entry_work(&mut c.flight);
        entered.wait();
        mock.set_device_removed(Some("lost while queued"));
        release.wait();
        hub.wait_publish_idle_for_test();

        assert_eq!(reserved_quota_for_test(c.pipeline_id), 1, "quota retained for published capture");
        assert_eq!(mock.destroy_count(c.staging), 1, "staging destroyed, never recycled");
        assert!(hub.idle_staging_buffers().is_empty());
        let (read, blobs) = session.finish_and_read_strict_with_store();
        assert_eq!(read.capture.pipeline_inputs.len(), 1, "queued pre-dispatch capture drained on device loss");
        assert_eq!(read.capture.footers.last().unwrap().input_dropped_flight_failed, 0);
        assert!(vesuvite_perf_format::validate_pipeline_inputs_with_store(&read.capture, Some(blobs.store())).is_ok());
        assert_eq!(blob_shas(&read), vec![content_hash(&[0x44; 64]).to_vec()]);
        hub.set_publish_hook_for_test(None);
    }

    #[test]
    fn device_removed_refuses_recycle_and_trims_idle_at_reap() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let hub = Arc::clone(host.micro_capture_hub());
        let session = TempVeprof::start(Some(cfg()));

        let idle = host.try_allocate_micro_capture_staging(mock, 4096).expect("idle lease");
        let live = host.try_allocate_micro_capture_staging(mock, 4096).expect("live lease");
        let (idle_id, live_id) = (idle.buffer(), live.buffer());
        idle.arm_recycle();
        drop(idle);
        assert_eq!(hub.idle_staging_buffers(), vec![idle_id]);

        mock.set_device_removed(Some("lost"));
        live.arm_recycle();
        drop(live);
        assert_eq!(mock.destroy_count(live_id), 1, "device removed refuses recycle");
        host.reap_in_flight();
        assert_eq!(mock.destroy_count(idle_id), 1, "reap trims idle staging on device loss");
        assert!(hub.idle_staging_buffers().is_empty());
        assert_eq!(hub.charged_staging_bytes(), 0);
        drop(session);
    }

    #[test]
    fn failed_map_readback_destroys_lease_instead_of_recycling() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let hub = Arc::clone(host.micro_capture_hub());
        let session = TempVeprof::start(Some(cfg()));
        let sid = session.session_id();

        let mut c = capture(&host, mock, sid, 1, &[0x55; 64]);
        mock.fail_map.store(true, Ordering::Release);
        host.finish_entry_work(&mut c.flight);
        mock.fail_map.store(false, Ordering::Release);

        assert_eq!(mock.destroy_count(c.staging), 1, "unmapped staging is destroyed");
        assert!(hub.idle_staging_buffers().is_empty());
        assert_eq!(hub.charged_staging_bytes(), 0);
        let read = session.finish_and_read_strict();
        assert_eq!(read.capture.footers.last().unwrap().input_dropped_readback_failed, 1);
    }

    #[test]
    fn refused_metadata_only_capture_rearms_window_but_copied_capture_stays_spent() {
        let _guard = SessionTestGuard::new();
        enable_legacy_pacer_for_test();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(cfg()));
        let sid = session.session_id();

        let list = HostList::new(CmdListHandle::from_parts(9_500, 1));
        let plan = ObservedBindPlan {
            op_token: 41,
            session_id: sid,
            pipeline_id: test_pipeline_id("meta_only"),
            pipeline_name: "meta_only".to_owned(),
            stages: vec![ObservedStageSnapshot {
                stage: v1::ShaderStageKind::Compute,
                shader_hash: "00000000000000aa".to_owned(),
            }],
            buffers: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            unsupported: vec![UnsupportedBindingEntry::for_test()],
            depth_bounds: None,
            raster_area: None,
            pair: None,
            records: None,
        };
        let meta = DispatchCaptureMeta {
            dispatch_kind: v1::DispatchKind::Dispatch,
            dispatch_args: vec![1, 1, 1],
            topology: 0,
            quad_bits: 0,
            stencil_ref: 0,
            blend_constants: Vec::new(),
            pso_state_hash: 0,
            graphics_state: None,
        };
        let copies_before = mock.buf_copies.lock().unwrap().len();
        assert!(record_claimed_for_test(&host, mock, &list, list.unnamed(), plan, meta));
        assert_eq!(mock.buf_copies.lock().unwrap().len(), copies_before, "metadata-only plan emits no GPU copy");
        assert!(!capture_window_open());
        cancel_op_on_draw_refusal(&list, 41);
        assert!(capture_window_open(), "refused metadata-only capture re-arms the window");

        let c = capture(&host, mock, sid, 42, &[0x66; 32]);
        assert!(!capture_window_open());
        cancel_op_on_draw_refusal(&c._list, 42);
        assert!(!capture_window_open(), "recorded GPU copies keep the window spent");
        drop(c);
        drop(session);
    }

    #[test]
    fn full_publish_queue_drops_capture_without_blocking_reap() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let hub = Arc::clone(host.micro_capture_hub());
        hub.set_inline_publish_for_test(false);
        let session = TempVeprof::start(Some(cfg()));
        let sid = session.session_id();
        let (entered, release, _) = gate_first_job(&hub);

        let total = PUBLISH_QUEUE_DEPTH as u64 + 2;
        let mut caps: Vec<_> = (1..=total).map(|op| capture(&host, mock, sid, op, &[op as u8; 32])).collect();
        host.finish_entry_work(&mut caps[0].flight);
        entered.wait();
        for c in caps.iter_mut().skip(1) {
            host.finish_entry_work(&mut c.flight);
        }
        let dropped = caps.last().unwrap();
        assert_eq!(reserved_quota_for_test(dropped.pipeline_id), 0, "backlogged capture releases quota at once");
        for c in &caps[..caps.len() - 1] {
            assert_eq!(reserved_quota_for_test(c.pipeline_id), 1);
        }
        release.wait();
        hub.wait_publish_idle_for_test();

        assert_eq!(hub.live_staging_bytes(), 0);
        assert!(hub.idle_staging_buffers().len() <= IDLE_STAGING_MAX);
        let read = session.finish_and_read_strict();
        assert_eq!(read.capture.pipeline_inputs.len(), caps.len() - 1);
        assert_eq!(read.capture.footers.last().unwrap().input_dropped_publish_queue, 1);
        hub.set_publish_hook_for_test(None);
    }
}

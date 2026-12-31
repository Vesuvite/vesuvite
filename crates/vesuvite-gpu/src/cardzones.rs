//! GPU card-time profiler zones (`vesuvite_tracy::ON`) and `VSV_CARD_TIMES` per-pass timestamp summaries.
//!
//! # What a stretch is
//!
//! A stretch runs from one timestamp of a list to the next. Every timestamp is BOTTOM_OF_PIPE: the card writes it once all commands ahead of it have finished, and no command waits for it. It flushes no barrier, ends no render pass and orders nothing.
//!
//! With `VSV_CARD_TIMES` the backend tells the list's zones of each command it records ([`work`]), and a timestamp is written wherever the kind of work or the shader changes. The time between two timestamps is then the time by which the work between them finished later than all work ahead of it:
//!
//! - A shader's row ends at its last draw or dispatch, with the end of its render pass. It includes the start-up of its first group and, for the last one, the wait until all its groups are done.
//! - A barrier's row stands around the real `vkCmdPipelineBarrier2`: the shader ahead of it has finished at its first timestamp, so the row holds what the barrier itself does (cache flushes, layout changes, decompression) and not the wait for that shader. The first work behind it still pays for caches the barrier emptied.
//! - Work with no barrier between runs together. The second row holds only what of it finished after the first, so a short shader behind a long one can read 0; such stretches are counted (`overlapped`).
//! - A barrier that holds back only some stages lets the others run on, so its row and the next can overlap other work in the same way.
//! - A list's first timestamp stands at its first command, so a list without one has none. What lies ahead of it, a query reset where the list begins, counts to the time between lists.
//!
//! The RTX 4090 gives timestamps in steps of 1,024 ns, so one stretch can be off by as much; the errors cancel over neighbours and in sums. A timestamp costs about 0.15 us on the card.
//!
//! The Vulkan backend keeps images in GENERAL, so most layout changes the title asks for reach the driver as memory barriers and have rows as such. What still changes a layout is an image that takes over shared memory, and a swapchain image.
//!
//! Without the backend's word (the profiler client alone, and the layer's own lists) a stretch runs from one mark to the next and holds all that is recorded between.

use crate::host::HostList;
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::ffi::OsStr;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// The mark at the start of a list ([`own`]): what the title records before
/// its first draw or dispatch there (clears, copies, barriers).
pub(crate) const START: &str = vesuvite_perf_format::card_rows::LIST_START;

/// The mark behind the layer's answer to the title's upscaler dispatch
/// ([`own`]; `crate::dlss`, `crate::fsr`): what the title records from
/// there to its next draw or dispatch (copies, clears, barriers), which
/// the stretches of the upscaler and of the layer's work with it would
/// hold otherwise.
pub(crate) const AFTER_UPSCALER: &str = vesuvite_perf_format::card_rows::BEHIND_UPSCALER;

/// Host queues with rows and sums: `crate::queues`' two, and [`COPY`].
const QUEUES: usize = 3;

/// The row of work that ran on the card's copy queue.
pub(crate) const COPY: usize = 2;

/// The queue of the title a submission's lists were recorded for, or the layer's own work: what the card's time is summed by besides its row (Linux runs every host list on one card queue).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum TitleQueue {
    #[default]
    Direct,
    Compute,
    Copy,
    Layer,
}

/// [`TitleQueue`]s.
pub(super) const KINDS: usize = 4;

impl TitleQueue {
    pub(super) const ALL: [TitleQueue; KINDS] = [Self::Direct, Self::Compute, Self::Copy, Self::Layer];

    /// The title's queue that host queue row `queue` stands for.
    pub(crate) fn of_row(queue: usize) -> Self {
        match queue {
            crate::queues::COMPUTE => Self::Compute,
            COPY => Self::Copy,
            _ => Self::Direct,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        ["direct", "compute", "copy", "layer"][self as usize]
    }
}

const MODE_INIT: u64 = 1 << 0;
const MODE_EFFECTIVE: u64 = 1 << 1;
const MODE_ENV_LOCKED: u64 = 1 << 2;
const MODE_OVERRIDE_SHIFT: u32 = 3;
const MODE_OVERRIDE_MASK: u64 = 0b11 << MODE_OVERRIDE_SHIFT;
const MODE_INHERIT: u64 = 0;
const MODE_FORCE_OFF: u64 = 1;
const MODE_FORCE_ON: u64 = 2;
const MODE_GEN_SHIFT: u32 = 8;

const LAYER_CAPACITY: u32 = 3;
const TRACY_LIST_CAPACITY: u32 = 257;
const TIMING_LIST_CAPACITY: u32 = 4097;
const MAX_SPARE_STAMPS_PER_CAP: usize = 64;
const MAX_SPARE_LAYERS: usize = 128;
const MAX_LABELS_PER_QUEUE: usize = 16_384;
const MAX_SPANS_PER_QUEUE: usize = 65_536;
const OVERFLOW_LABEL: &str = vesuvite_perf_format::card_rows::LABELS_FULL;

const LIVE_ENABLED_BIT: u64 = 1u64 << 63;
const LIVE_COUNT_MASK: u64 = !LIVE_ENABLED_BIT;

const WARN_QUERY_ALLOC: u32 = 1 << 0;
const WARN_QUERY_READ: u32 = 1 << 1;
const WARN_QUARANTINED: u32 = 1 << 2;
const WARN_INVALID_PERIOD: u32 = 1 << 3;
const WARN_LABEL_OVERFLOW: u32 = 1 << 4;
const WARN_SPAN_OVERFLOW: u32 = 1 << 5;
const WARN_LIST_FULL: u32 = 1 << 6;

static CARD_MODE: AtomicU64 = AtomicU64::new(0);
static LIVE_WORK: AtomicU64 = AtomicU64::new(if vesuvite_tracy::ON { LIVE_ENABLED_BIT } else { 0 });
static OPEN_CAPTURE_ID: AtomicU64 = AtomicU64::new(0);
static DIAG_GATE: Mutex<()> = Mutex::new(());
static OMITTED_SPANS: [AtomicU64; QUEUES] = [const { AtomicU64::new(0) }; QUEUES];
static DIAG_LABEL_OVERFLOW_WARNED: AtomicBool = AtomicBool::new(false);
static LIST_FULL_WARNED: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ModeSnapshot {
    times: bool,
    env_locked: bool,
    generation: u64,
}

fn parse_card_times_env(val: Option<&OsStr>) -> (bool, bool) {
    match val {
        None => (false, false),
        Some(v) if v.is_empty() => (false, false),
        Some(v) if v == OsStr::new("0") => (false, true),
        Some(_) => (true, true),
    }
}

const fn pack_mode(override_state: u64, effective: bool, env_locked: bool, generation: u64) -> u64 {
    MODE_INIT
        | if effective { MODE_EFFECTIVE } else { 0 }
        | if env_locked { MODE_ENV_LOCKED } else { 0 }
        | ((override_state << MODE_OVERRIDE_SHIFT) & MODE_OVERRIDE_MASK)
        | (generation << MODE_GEN_SHIFT)
}

const fn mode_generation(word: u64) -> u64 {
    word >> MODE_GEN_SHIFT
}

fn next_generation(current: u64) -> u64 {
    let next = (current.wrapping_add(1)) & ((1u64 << (64 - MODE_GEN_SHIFT)) - 1);
    if next == 0 { 1 } else { next }
}

fn sync_live_enabled_bit(enabled: bool) {
    if enabled {
        LIVE_WORK.fetch_or(LIVE_ENABLED_BIT, Ordering::Release);
    } else {
        LIVE_WORK.fetch_and(!LIVE_ENABLED_BIT, Ordering::Release);
    }
}

#[cold]
fn init_mode_word() -> u64 {
    let env_val = std::env::var_os("VSV_CARD_TIMES");
    let (effective, env_locked) = parse_card_times_env(env_val.as_deref());
    let (effective, env_locked) = order::needed(effective, env_locked);
    let initial = pack_mode(MODE_INHERIT, effective, env_locked, 1);
    match CARD_MODE.compare_exchange(0, initial, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => {
            sync_live_enabled_bit(effective || tracy_on());
            initial
        }
        Err(existing) => existing,
    }
}

#[inline(always)]
fn mode_word() -> u64 {
    let w = CARD_MODE.load(Ordering::Relaxed);
    if w & MODE_INIT != 0 {
        return w;
    }
    init_mode_word()
}

#[inline(always)]
fn mode_snapshot() -> ModeSnapshot {
    let w = mode_word();
    ModeSnapshot {
        times: w & MODE_EFFECTIVE != 0,
        env_locked: w & MODE_ENV_LOCKED != 0,
        generation: mode_generation(w),
    }
}

#[inline(always)]
fn tracy_on() -> bool {
    #[cfg(not(test))]
    {
        vesuvite_tracy::ON
    }
    #[cfg(test)]
    {
        test_hooks::tracy_on()
    }
}

#[inline(always)]
fn tracy_connected() -> bool {
    #[cfg(not(test))]
    {
        vesuvite_tracy::connected()
    }
    #[cfg(test)]
    {
        test_hooks::tracy_connected()
    }
}

#[inline(always)]
fn has_live_work() -> bool {
    (LIVE_WORK.load(Ordering::Relaxed) & LIVE_COUNT_MASK) != 0
}

#[inline(always)]
fn list_capacity(mode: ModeSnapshot) -> u32 {
    if mode.times { TIMING_LIST_CAPACITY } else { TRACY_LIST_CAPACITY }
}

pub(crate) fn times() -> bool {
    mode_word() & MODE_EFFECTIVE != 0
}

#[inline(always)]
fn on() -> bool {
    tracy_on() || times()
}

#[inline(always)]
pub(crate) fn draws_by_pipeline() -> bool {
    times()
}

pub fn card_times_mode() -> (bool, bool) {
    let s = mode_snapshot();
    (s.times, s.env_locked)
}

pub fn set_live_card_times(enabled: bool) -> Result<(), &'static str> {
    {
        let _gate = DIAG_GATE.lock().unwrap_or_else(|e| e.into_inner());
        let w = mode_word();
        if w & MODE_ENV_LOCKED != 0 {
            return Err("GPU shader timings are locked by VSV_CARD_TIMES");
        }
        let was_enabled = w & MODE_EFFECTIVE != 0;
        let next_gen = if enabled != was_enabled {
            next_generation(mode_generation(w))
        } else {
            mode_generation(w)
        };
        let next_override = if enabled { MODE_FORCE_ON } else { MODE_FORCE_OFF };
        CARD_MODE.store(pack_mode(next_override, enabled, false, next_gen), Ordering::Release);
        sync_live_enabled_bit(enabled || tracy_on());
        if was_enabled && !enabled {
            clear_diagnostic_reports_locked();
        }
    }
    if enabled {
        let sid = vesuvite_perf_format::recorder::session_id();
        let active_id = if sid != 0 { sid } else { OPEN_CAPTURE_ID.load(Ordering::Acquire) };
        if active_id != 0 {
            crate::host::note_veprof_card_times(active_id);
        }
    }
    Ok(())
}

fn clear_diagnostic_reports_locked() {
    for q in 0..QUEUES {
        *SUMS[q].lock().unwrap_or_else(|e| e.into_inner()) = None;
        *SPANS[q].lock().unwrap_or_else(|e| e.into_inner()) = Spans {
            spans: Vec::new(),
            reach: 0,
            last: Cow::Borrowed(""),
            submission: 0,
            kind: TitleQueue::Direct,
        };
        *READ_BACKS[q].lock().unwrap_or_else(|e| e.into_inner()) = Sum::default();
        WAITS[q].store(0, Ordering::Relaxed);
        OMITTED_SPANS[q].store(0, Ordering::Relaxed);
    }
    *BY_KIND.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
    FRAMES.store(0, Ordering::Relaxed);
    FULL.store(0, Ordering::Relaxed);
    SKIPPED.store(0, Ordering::Relaxed);
    DIAG_LABEL_OVERFLOW_WARNED.store(false, Ordering::Relaxed);
    LIST_FULL_WARNED.store(false, Ordering::Relaxed);
    *work::TALLY.lock().unwrap_or_else(|e| e.into_inner()) = work::Tally::default();
    let _ = take_held_for();
    crate::overlay::perf::measured(None);
}

struct WorkToken;

impl WorkToken {
    fn acquire() -> Self {
        let prev = LIVE_WORK.fetch_add(1, Ordering::Relaxed);
        debug_assert!(prev & LIVE_COUNT_MASK < LIVE_COUNT_MASK);
        Self
    }
}

impl Drop for WorkToken {
    fn drop(&mut self) {
        let prev = LIVE_WORK.fetch_sub(1, Ordering::Relaxed);
        debug_assert!(prev & LIVE_COUNT_MASK > 0);
    }
}

/// Marks not taken since the last report because their list was full.
static FULL: AtomicU64 = AtomicU64::new(0);

fn record_full_for_gen(generation: u64) {
    let _gate = DIAG_GATE.lock().unwrap_or_else(|e| e.into_inner());
    let cur = mode_snapshot();
    if cur.times && cur.generation == generation {
        FULL.fetch_add(1, Ordering::Relaxed);
    }
}

/// Stretches left out of the sums and zones since the last report because a timestamp of theirs was never written (read as 0) or ran backwards.
static SKIPPED: AtomicU64 = AtomicU64::new(0);

/// The ticks from timestamp `from` to `to`; `None` (counted in [`SKIPPED`]) when either is unwritten or `to` is before `from`.
fn stretch(from: u64, to: u64) -> Option<u64> {
    if !written(from, to) {
        SKIPPED.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    Some(to - from)
}

/// Whether both timestamps were written and `to` is not before `from`.
fn written(from: u64, to: u64) -> bool {
    from != 0 && to != 0 && to >= from
}

/// Frames presented since the last report: what the sums are divided by.
/// (The frame line's own count is of its last second only, and the line
/// and the report come every five.)
static FRAMES: AtomicU64 = AtomicU64::new(0);

fn record_frame_for_gen(generation: u64) {
    let _gate = DIAG_GATE.lock().unwrap_or_else(|e| e.into_inner());
    let cur = mode_snapshot();
    if cur.times && cur.generation == generation {
        FRAMES.fetch_add(1, Ordering::Relaxed);
    }
}

/// At each frame presented.
#[inline(always)]
pub(crate) fn frame() {
    let mode = mode_snapshot();
    if !mode.times {
        return;
    }
    record_frame_for_gen(mode.generation);
    crate::frameorder::presented();
}

thread_local! {
    /// What the title is recording on this thread ([`title_records`]).
    static SCOPE: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// Says what the title records on this thread from here on (`None`:
/// nothing named), and what was said before: the name of a zone around
/// the work recorded meanwhile. For a hook around a stretch of the
/// title's recording, which puts back what it got.
pub fn title_records(what: Option<&'static str>) -> Option<&'static str> {
    SCOPE.replace(what)
}

/// What [`title_records`] last said on this thread.
#[inline]
pub(crate) fn title_phase() -> Option<&'static str> {
    SCOPE.get()
}

mod pool_owner {
    use std::sync::Mutex;

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(super) enum PoolState {
        Clean,
        RecordedUnclosed,
        PotentiallyLive,
        SettledUnread,
    }

    #[derive(Clone, Copy, Debug, Default)]
    struct PoolContext {
        session_id: u64,
        cmd: u64,
        submission: u64,
        fence: u64,
    }

    pub(super) static QUARANTINED_POOLS: Mutex<Vec<vesuvite_gpu_abi::QueryPoolHandle>> = Mutex::new(Vec::new());

    pub(super) struct Stamps {
        pool: Option<vesuvite_gpu_abi::QueryPoolHandle>,
        values: Vec<u64>,
        capacity: u32,
        state: PoolState,
        ctx: PoolContext,
    }

    impl Stamps {
        pub(super) fn new_clean(pool: vesuvite_gpu_abi::QueryPoolHandle, capacity: u32) -> Self {
            let values = vec![0u64; capacity as usize];
            assert_eq!(values.len(), capacity as usize);
            Self { pool: Some(pool), values, capacity, state: PoolState::Clean, ctx: PoolContext::default() }
        }

        pub(super) fn state(&self) -> PoolState {
            self.state
        }

        pub(super) fn capacity(&self) -> u32 {
            self.capacity
        }

        pub(super) fn is_clean_with_capacity(&self, capacity: u32) -> bool {
            self.state == PoolState::Clean && self.capacity == capacity && self.pool.is_some()
        }

        pub(super) fn values(&self, n: usize) -> Option<&[u64]> {
            if self.state != PoolState::Clean || n > self.capacity as usize || n > self.values.len() {
                return None;
            }
            Some(&self.values[..n])
        }

        pub(super) fn note_context(&mut self, session_id: u64, cmd: u64) {
            self.ctx.session_id = session_id;
            self.ctx.cmd = cmd;
        }

        pub(super) fn note_submission(&mut self, submission: u64) {
            self.ctx.submission = submission;
        }

        pub(super) fn note_fence(&mut self, fence: u64) {
            self.ctx.fence = fence;
        }

        pub(super) fn clear_context_for_spare(&mut self) {
            self.ctx = PoolContext::default();
        }

        pub(super) fn write_first_mark(
            &mut self,
            index: u32,
            write: impl FnOnce(vesuvite_gpu_abi::QueryPoolHandle, u32),
        ) -> bool {
            match self.state {
                PoolState::Clean => {
                    let Some(pool) = self.pool else {
                        return false;
                    };
                    if index >= self.capacity || index >= self.capacity.saturating_sub(2) {
                        return false;
                    }
                    self.state = PoolState::RecordedUnclosed;
                    write(pool, index);
                    true
                }
                PoolState::RecordedUnclosed | PoolState::PotentiallyLive | PoolState::SettledUnread => false,
            }
        }

        pub(super) fn write_next_mark(
            &mut self,
            index: u32,
            write: impl FnOnce(vesuvite_gpu_abi::QueryPoolHandle, u32),
        ) -> bool {
            match self.state {
                PoolState::RecordedUnclosed => {
                    let Some(pool) = self.pool else {
                        return false;
                    };
                    if index >= self.capacity || index >= self.capacity.saturating_sub(2) {
                        return false;
                    }
                    write(pool, index);
                    true
                }
                PoolState::Clean | PoolState::PotentiallyLive | PoolState::SettledUnread => false,
            }
        }

        pub(super) fn write_close(
            &mut self,
            index: u32,
            write: impl FnOnce(vesuvite_gpu_abi::QueryPoolHandle, u32),
        ) -> bool {
            match self.state {
                PoolState::RecordedUnclosed => {
                    let Some(pool) = self.pool else {
                        return false;
                    };
                    if index >= self.capacity {
                        return false;
                    }
                    self.state = PoolState::PotentiallyLive;
                    write(pool, index);
                    true
                }
                PoolState::Clean | PoolState::PotentiallyLive | PoolState::SettledUnread => false,
            }
        }

        pub(super) fn mark_settled_unread(&mut self) {
            match self.state {
                PoolState::Clean | PoolState::RecordedUnclosed | PoolState::PotentiallyLive | PoolState::SettledUnread => {
                    self.state = PoolState::SettledUnread;
                }
            }
        }

        pub(super) fn settle_and_read(
            &mut self,
            count: usize,
            read: impl FnOnce(vesuvite_gpu_abi::QueryPoolHandle, &mut [u64]) -> bool,
        ) -> bool {
            self.mark_settled_unread();
            let Some(pool) = self.pool else {
                return false;
            };
            if count == 0 || count > self.capacity as usize || count > self.values.len() {
                return false;
            }
            if read(pool, &mut self.values[..count]) {
                self.state = PoolState::Clean;
                self.ctx = PoolContext::default();
                true
            } else {
                false
            }
        }

        // Only valid when the caller proved submit_graphics_tagged was never invoked.
        pub(super) fn abort_unsubmitted_present(&mut self) {
            match self.state {
                PoolState::PotentiallyLive => {
                    self.state = PoolState::RecordedUnclosed;
                }
                PoolState::Clean | PoolState::RecordedUnclosed | PoolState::SettledUnread => {}
            }
        }

        #[cfg(test)]
        pub(super) fn handle_for_test(&self) -> Option<vesuvite_gpu_abi::QueryPoolHandle> {
            self.pool
        }
    }

    fn destroy_query_pool(pool: vesuvite_gpu_abi::QueryPoolHandle) {
        #[cfg(test)]
        if super::test_hooks::observe_destroy(pool) {
            return;
        }
        if let Some(backend) = crate::backend::backend() {
            backend.destroy_query_pool(pool);
        }
    }

    impl Drop for Stamps {
        fn drop(&mut self) {
            let Some(pool) = self.pool.take() else {
                return;
            };
            match self.state {
                PoolState::Clean | PoolState::RecordedUnclosed | PoolState::SettledUnread => {
                    destroy_query_pool(pool);
                }
                PoolState::PotentiallyLive => {
                    QUARANTINED_POOLS.lock().unwrap_or_else(|e| e.into_inner()).push(pool);
                    tracing::warn!(
                        pool_index = pool.index(),
                        pool_gen = pool.generation(),
                        session_id = self.ctx.session_id,
                        cmd = self.ctx.cmd,
                        submission = self.ctx.submission,
                        fence = self.ctx.fence,
                        "cardzones: quarantined potentially live query pool"
                    );
                    if self.ctx.session_id != 0 {
                        super::emit_capture_warning_once(
                            self.ctx.session_id,
                            super::WARN_QUARANTINED,
                            "GPU query pool quarantined",
                        );
                    }
                }
            }
        }
    }
}

use pool_owner::{PoolState, QUARANTINED_POOLS, Stamps};

#[derive(Default)]
struct Marks {
    stamps: Option<Stamps>,
    marks: Vec<Mark>,
    on: bool,
    closed: usize,
    probed: bool,
    token: Option<WorkToken>,
    timed: bool,
    timing_gen: u64,
    capture_id: u64,
    suppressed: bool,
}

#[derive(Default)]
pub(crate) struct OnList {
    key: AtomicU64,
    marks: Mutex<Marks>,
    /// The backend tells of the list's work: marks open at commands and not at binds.
    watched: AtomicBool,
    programs: Mutex<work::Programs>,
    order: Arc<crate::frameorder::LogSlot>,
}

impl OnList {
    fn marks(&self) -> std::sync::MutexGuard<'_, Marks> {
        self.marks.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn reset(&self) {
        if !on() && !has_live_work() {
            return;
        }
        self.order.begin(crate::frameorder::on());
        let wanted = list_capacity(mode_snapshot());
        self.reset_for_capacity(wanted);
    }

    fn reset_layer(&self) {
        self.reset_for_capacity(LAYER_CAPACITY);
    }

    fn reset_for_capacity(&self, wanted_capacity: u32) {
        self.key.store(0, Ordering::Relaxed);
        self.unwatch();
        let detached = {
            let mut m = self.marks();
            let keep = m.stamps.as_ref().is_some_and(|s| s.is_clean_with_capacity(wanted_capacity));
            let detached_stamps = if keep { None } else { m.stamps.take() };
            let detached_token = m.token.take();
            m.marks.clear();
            m.on = false;
            m.closed = 0;
            m.probed = false;
            m.timed = false;
            m.timing_gen = 0;
            m.capture_id = 0;
            m.suppressed = false;
            (detached_stamps, detached_token)
        };
        drop(detached);
    }
}

fn create_timestamp_pool(capacity: u32) -> Option<vesuvite_gpu_abi::QueryPoolHandle> {
    #[cfg(test)]
    if let Some(res) = test_hooks::create_pool(capacity) {
        return res;
    }
    let backend = crate::backend::backend()?;
    match backend.create_host_read_timestamps(capacity) {
        Ok(pool) => Some(pool),
        Err(e) => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(error = %e, "card time zones: none; timestamps could not be made readable on the host")
            });
            None
        }
    }
}

fn write_timestamp(list: CmdRef<'_>, pool: vesuvite_gpu_abi::QueryPoolHandle, index: u32) {
    #[cfg(test)]
    if test_hooks::write_timestamp(list, pool, index) {
        return;
    }
    if let Some(backend) = crate::backend::backend() {
        backend.cmd_write_timestamp(list, pool, index);
    }
}

fn stamps(capacity: u32) -> Option<Stamps> {
    let pool = create_timestamp_pool(capacity)?;
    Some(Stamps::new_clean(pool, capacity))
}

fn list_stamps(capacity: u32) -> Option<Stamps> {
    let popped = SPARE_STAMPS.lock().unwrap_or_else(|e| e.into_inner()).pop(capacity);
    if let Some(stamps) = popped {
        if stamps.is_clean_with_capacity(capacity) {
            return Some(stamps);
        }
        drop(stamps);
    }
    stamps(capacity)
}

#[inline(always)]
pub(crate) fn mark(list: &HostList, what: u64, name: impl FnOnce() -> Cow<'static, str>) {
    if !on() {
        return;
    }
    if !list.zones.watched() && times() && list.zones.marks().marks.is_empty() {
        work::watch(list);
    }
    if list.zones.watched() {
        // The start of a list is no work: what comes ahead of the first command has no stretch.
        if what != START.as_ptr() as u64 {
            let scope = SCOPE.get();
            list.zones.bind(mark_key(what, scope), scope, name);
        }
    } else {
        mark_on(list.unnamed(), &list.zones, what, name);
    }
}

fn mark_key(what: u64, scope: Option<&'static str>) -> u64 {
    (what ^ scope.map_or(0, |s| (s.as_ptr() as u64).rotate_left(32))) | 1
}

#[inline(always)]
fn mark_on(list: CmdRef<'_>, zones: &OnList, what: u64, name: impl FnOnce() -> Cow<'static, str>) -> bool {
    if !on() {
        return false;
    }
    let scope = SCOPE.get();
    let key = mark_key(what, scope);
    if zones.key.load(Ordering::Relaxed) == key {
        return false;
    }
    let mode = mode_snapshot();
    marked_with_mode(list, zones, key, scope, name(), list_capacity(mode), mode)
}

#[inline(always)]
pub(crate) fn own(list: &HostList, name: &'static str) {
    mark(list, name.as_ptr() as u64, || Cow::Borrowed(name));
}

type CmdRef<'a> = vesuvite_gpu_abi::CmdListHandle;

fn marked_with_mode(
    list: CmdRef<'_>,
    zones: &OnList,
    key: u64,
    scope: Option<&'static str>,
    name: Cow<'static, str>,
    wanted_capacity: u32,
    mode: ModeSnapshot,
) -> bool {
    admit(zones, key, Mark::named(scope, name), wanted_capacity, mode, list.raw(), |pool, idx| write_timestamp(list, pool, idx))
}

/// Opens `mark`'s stretch at the next timestamp of the list, which `write` puts there; false (counted when the list is full) opens nothing.
fn admit(
    zones: &OnList,
    key: u64,
    mark: Mark,
    wanted_capacity: u32,
    mode: ModeSnapshot,
    list: u64,
    write: impl FnOnce(vesuvite_gpu_abi::QueryPoolHandle, u32),
) -> bool {
    let mut detached_old: Option<Stamps> = None;
    let mut alloc_failed_capture = 0u64;
    let mut full_gen = 0u64;
    let admitted = {
        let mut m = zones.marks();
        if m.closed != 0 {
            false
        } else if m.marks.is_empty() {
            zones.key.store(0, Ordering::Relaxed);
            let want_timed = mode.times;
            let want_tracy = tracy_on() && tracy_connected();
            if !want_timed && !want_tracy {
                m.on = false;
                false
            } else {
                let keep_existing = m.stamps.as_ref().is_some_and(|s| s.is_clean_with_capacity(wanted_capacity));
                if !keep_existing {
                    detached_old = m.stamps.take();
                    m.stamps = if wanted_capacity == LAYER_CAPACITY {
                        stamps(LAYER_CAPACITY)
                    } else {
                        list_stamps(wanted_capacity)
                    };
                }
                let marks_len = m.marks.len();
                if let Some(stamps) = m.stamps.as_mut() {
                    if marks_len >= stamps.capacity().saturating_sub(2) as usize {
                        if want_timed {
                            full_gen = mode.generation;
                        }
                        m.on = false;
                        false
                    } else {
                        let cap_id = if want_timed { OPEN_CAPTURE_ID.load(Ordering::Relaxed) } else { 0 };
                        let token = WorkToken::acquire();
                        stamps.note_context(cap_id, list);
                        if stamps.write_first_mark(0, write) {
                            m.marks.push(mark);
                            m.on = true;
                            m.token = Some(token);
                            m.timed = want_timed;
                            m.timing_gen = if want_timed { mode.generation } else { 0 };
                            m.capture_id = cap_id;
                            m.suppressed = false;
                            zones.key.store(key, Ordering::Relaxed);
                            true
                        } else {
                            drop(token);
                            m.on = false;
                            false
                        }
                    }
                } else {
                    m.on = false;
                    if want_timed {
                        alloc_failed_capture = OPEN_CAPTURE_ID.load(Ordering::Relaxed);
                    }
                    false
                }
            }
        } else if !m.on || m.suppressed {
            false
        } else if m.timed && (!mode.times || mode.generation != m.timing_gen || OPEN_CAPTURE_ID.load(Ordering::Relaxed) != m.capture_id) {
            m.suppressed = true;
            false
        } else if !m.timed && !(tracy_on() && tracy_connected()) {
            m.suppressed = true;
            false
        } else {
            let marks_len = m.marks.len();
            if let Some(stamps) = m.stamps.as_mut() {
                if marks_len >= stamps.capacity().saturating_sub(2) as usize {
                    if m.timed {
                        full_gen = m.timing_gen;
                    }
                    false
                } else {
                    let at = marks_len as u32;
                    if stamps.write_next_mark(at, write) {
                        m.marks.push(mark);
                        zones.key.store(key, Ordering::Relaxed);
                        true
                    } else {
                        false
                    }
                }
            } else {
                false
            }
        }
    };
    drop(detached_old);
    if full_gen != 0 {
        record_full_for_gen(full_gen);
    }
    if alloc_failed_capture != 0 {
        emit_capture_warning_once(alloc_failed_capture, WARN_QUERY_ALLOC, "GPU query pool allocation failed");
    }
    admitted
}

pub(crate) fn close(list: &HostList) {
    if !has_live_work() {
        return;
    }
    // The backend closes a watched list's zones behind the barriers it still holds back.
    if !list.zones.watched() {
        close_on(list.unnamed(), &list.zones);
    }
}

fn close_on(list: CmdRef<'_>, zones: &OnList) {
    close_with(zones, |pool, idx| write_timestamp(list, pool, idx));
}

fn close_with(zones: &OnList, write: impl FnOnce(vesuvite_gpu_abi::QueryPoolHandle, u32)) {
    let mut m = zones.marks();
    let count = m.marks.len();
    if !m.on || count == 0 || m.closed != 0 {
        return;
    }
    let Ok(close_idx) = u32::try_from(count) else {
        return;
    };
    let Some(stamps) = m.stamps.as_mut() else {
        return;
    };
    if stamps.write_close(close_idx, write) {
        (m.closed, m.probed) = (count + 1, false);
    }
}

/// One close in this many measured its read-back (the report scales by it; none on Linux).
const PROBE_EVERY: u64 = 8;

/// What the measured read-backs took since the last report, per host queue.
static READ_BACKS: [Mutex<Sum>; QUEUES] = [const { Mutex::new(Sum::ZERO) }; QUEUES];

pub(crate) struct Layer {
    list: usize,
    zones: OnList,
    queue: usize,
    ahead: bool,
    at: Option<usize>,
    sent: Sending,
}

thread_local! {
    static LAYERS: RefCell<Vec<Layer>> = const { RefCell::new(Vec::new()) };
}

static SPARE: Mutex<Vec<Layer>> = Mutex::new(Vec::new());

const PRESENT_COMPOSITE_NAME: &str = "layer: the present's composite";

struct SubmittedPresentLayer {
    layer: Layer,
    send_capture_id: u64,
}

static PRESENT_LAYERS: Mutex<Option<HashMap<(u64, u64), SubmittedPresentLayer>>> = Mutex::new(None);
static OUTSTANDING_PRESENT: AtomicU64 = AtomicU64::new(0);

pub(crate) struct PresentLayer {
    layer: Option<Layer>,
}

impl PresentLayer {
    pub(crate) fn close(&mut self, cmd: vesuvite_gpu_abi::CmdListHandle) {
        let Some(layer) = self.layer.as_mut() else {
            return;
        };
        close_on(cmd, &layer.zones);
        let mode = mode_snapshot();
        if mode.times {
            layer.sent = Sending::now_for_gen(crate::queues::GRAPHICS, TitleQueue::Layer, mode.generation);
        }
    }

    pub(crate) fn abort_unsubmitted(mut self) {
        let Some(layer) = self.layer.take() else {
            return;
        };
        {
            let mut m = layer.zones.marks();
            if let Some(stamps) = m.stamps.as_mut() {
                stamps.abort_unsubmitted_present();
            }
        }
        drop(layer);
    }

    pub(crate) fn submit_failed(mut self) {
        drop(self.layer.take());
    }

    pub(crate) fn submitted(mut self, cmd: vesuvite_gpu_abi::CmdListHandle, fence: u64) {
        let Some(layer) = self.layer.take() else {
            return;
        };
        let send_capture_id = OPEN_CAPTURE_ID.load(Ordering::Relaxed);
        {
            let mut m = layer.zones.marks();
            if let Some(stamps) = m.stamps.as_mut() {
                stamps.note_fence(fence);
            }
        }
        let key = (cmd.raw(), fence);
        let rejected = {
            let mut guard = PRESENT_LAYERS.lock().unwrap_or_else(|e| e.into_inner());
            let map = guard.get_or_insert_with(HashMap::new);
            if fence == 0 || map.contains_key(&key) {
                Some(layer)
            } else {
                map.insert(key, SubmittedPresentLayer { layer, send_capture_id });
                OUTSTANDING_PRESENT.fetch_add(1, Ordering::Relaxed);
                None
            }
        };
        if let Some(layer) = rejected {
            tracing::warn!(cmd = cmd.raw(), fence, "cardzones: duplicate or zero-fence present composite layer; quarantining");
            drop(layer);
        }
    }
}

impl Drop for PresentLayer {
    fn drop(&mut self) {
        drop(self.layer.take());
    }
}

fn pop_spare_layer() -> Option<Layer> {
    loop {
        let candidate = SPARE.lock().unwrap_or_else(|e| e.into_inner()).pop()?;
        let valid = candidate
            .zones
            .marks()
            .stamps
            .as_ref()
            .is_some_and(|s| s.is_clean_with_capacity(LAYER_CAPACITY));
        if valid {
            return Some(candidate);
        }
        drop(candidate);
    }
}

fn make_layer(list: CmdRef<'_>, ahead: bool, name: &'static str) -> Option<Layer> {
    let mode = mode_snapshot();
    if !mode.times && !(tracy_on() && tracy_connected()) {
        return None;
    }
    let mut layer = match pop_spare_layer() {
        Some(layer) => layer,
        None => {
            let Some(stamps) = stamps(LAYER_CAPACITY) else {
                if mode.times {
                    let cap_id = OPEN_CAPTURE_ID.load(Ordering::Relaxed);
                    emit_capture_warning_once(cap_id, WARN_QUERY_ALLOC, "GPU query pool allocation failed");
                }
                return None;
            };
            let zones = OnList::default();
            zones.marks().stamps = Some(stamps);
            Layer { list: 0, zones, queue: 0, ahead: false, at: None, sent: Sending::default() }
        }
    };
    layer.zones.reset_layer();
    let raw = list.raw() as usize;
    (layer.list, layer.queue, layer.ahead, layer.at) = (raw, crate::queues::GRAPHICS, ahead, None);
    layer.sent = Sending::default();
    if !marked_with_mode(
        list,
        &layer.zones,
        name.as_ptr() as u64 | 1,
        None,
        Cow::Borrowed(name),
        LAYER_CAPACITY,
        mode,
    ) {
        recycle_layer(layer);
        return None;
    }
    order::watch_layer(list, &layer);
    Some(layer)
}

pub(crate) fn begin_present_layer(cmd: vesuvite_gpu_abi::CmdListHandle) -> Option<PresentLayer> {
    if !on() {
        return None;
    }
    make_layer(cmd, true, PRESENT_COMPOSITE_NAME).map(|layer| PresentLayer { layer: Some(layer) })
}

pub(crate) fn retire_present_layer(cmd: vesuvite_gpu_abi::CmdListHandle, fence: u64) {
    if OUTSTANDING_PRESENT.load(Ordering::Relaxed) == 0 {
        return;
    }
    let entry = take_present_layer(cmd, fence);
    let Some(entry) = entry else {
        return;
    };
    retire_present_entry_with_backend(entry);
}

fn take_present_layer(cmd: vesuvite_gpu_abi::CmdListHandle, fence: u64) -> Option<SubmittedPresentLayer> {
    let mut guard = PRESENT_LAYERS.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.as_mut()?;
    let entry = map.remove(&(cmd.raw(), fence))?;
    OUTSTANDING_PRESENT.fetch_sub(1, Ordering::Relaxed);
    Some(entry)
}

fn retire_present_entry_with_backend(entry: SubmittedPresentLayer) {
    #[cfg(test)]
    if test_hooks::has_reader() {
        let mut reader = |pool: vesuvite_gpu_abi::QueryPoolHandle, out: &mut [u64]| test_hooks::read_timestamps(pool, out);
        retire_present_entry(entry, Some(&mut reader));
        return;
    }
    if let Some(backend) = crate::backend::backend() {
        let mut reader = |pool: vesuvite_gpu_abi::QueryPoolHandle, out: &mut [u64]| backend.read_timestamps(pool, 0, out);
        retire_present_entry(entry, Some(&mut reader));
    } else {
        retire_present_entry(entry, None);
    }
}

fn retire_present_entry(
    entry: SubmittedPresentLayer,
    reader: Option<&mut dyn FnMut(vesuvite_gpu_abi::QueryPoolHandle, &mut [u64]) -> bool>,
) {
    let (read_ok, warn_session) = {
        let mut m = entry.layer.zones.marks();
        let ok = settle_and_read_marks(&mut m, reader);
        let warn_id = if !ok && m.stamps.is_some() { m.capture_id } else { 0 };
        (ok, warn_id)
    };
    if warn_session != 0 {
        emit_capture_warning_once(warn_session, WARN_QUERY_READ, "GPU timestamp read failed");
    }
    if read_ok {
        let rows = tracy_on() && tracy_connected();
        let warnings = {
            let m = entry.layer.zones.marks();
            land_inner(
                entry.layer.queue,
                TitleQueue::Layer,
                &m,
                entry.layer.sent,
                entry.send_capture_id,
                DiagMode::Live,
                rows,
            )
        };
        emit_land_warnings(warnings);
    }
    recycle_layer(entry.layer);
}

pub(crate) fn quarantine_present_layer(cmd: vesuvite_gpu_abi::CmdListHandle, fence: u64) {
    if OUTSTANDING_PRESENT.load(Ordering::Relaxed) == 0 {
        return;
    }
    let entry = take_present_layer(cmd, fence);
    drop(entry);
}

pub(crate) fn layer(list: CmdRef<'_>, ahead: bool, name: &'static str) {
    if !on() {
        return;
    }
    if let Some(layer) = make_layer(list, ahead, name) {
        LAYERS.with(|l| l.borrow_mut().push(layer));
    }
}

#[allow(dead_code)]
pub(crate) fn layer_on(queue: usize, list: CmdRef<'_>, ahead: bool, name: &'static str) {
    if queue != COPY {
        layer(list, ahead, name);
    }
}

pub(crate) fn layer_close(list: CmdRef<'_>) {
    if !has_live_work() {
        return;
    }
    let at = list.raw() as usize;
    LAYERS.with(|layers| {
        if let Some(layer) = layers.borrow_mut().iter_mut().rev().find(|x| x.list == at && x.zones.marks().closed == 0) {
            close_on(list, &layer.zones);
            if layer.ahead {
                let mode = mode_snapshot();
                if mode.times {
                    layer.sent = Sending::now_for_gen(crate::queues::GRAPHICS, TitleQueue::Layer, mode.generation);
                }
            }
        }
    });
}

/// A wait a host queue was told to make before it runs what is sent to it
/// from then on ([`behind`]): for the copy queue's fence.
pub(crate) const WAIT_COPY: u8 = 1;
/// For the other host queue's fence.
pub(crate) const WAIT_OTHER: u8 = 2;
/// The compute queue's, for the relay's fetch of card copies.
pub(crate) const WAIT_FETCH: u8 = 4;

/// The waits (`WAIT_`) put on each host queue since a submission's first
/// lists were last sent to it.
static WAITS: [AtomicU8; QUEUES] = [const { AtomicU8::new(0) }; QUEUES];

fn record_behind_for_gen(queue: usize, what: u8, generation: u64) {
    let _gate = DIAG_GATE.lock().unwrap_or_else(|e| e.into_inner());
    let cur = mode_snapshot();
    if cur.times && cur.generation == generation {
        WAITS[queue].fetch_or(what, Ordering::Relaxed);
    }
}

fn take_waits_for_gen(queue: usize, generation: u64) -> u8 {
    let _gate = DIAG_GATE.lock().unwrap_or_else(|e| e.into_inner());
    let cur = mode_snapshot();
    if cur.times && cur.generation == generation {
        WAITS[queue].swap(0, Ordering::Relaxed)
    } else {
        0
    }
}

fn clear_waits_for_gen(queue: usize, generation: u64) {
    let _gate = DIAG_GATE.lock().unwrap_or_else(|e| e.into_inner());
    let cur = mode_snapshot();
    if cur.times && cur.generation == generation {
        WAITS[queue].store(0, Ordering::Relaxed);
    }
}

/// Host queue `queue` was told to make the wait `what` (a `WAIT_`): the
/// next submission sent to it stands behind it. With the sums on only.
#[inline(always)]
pub(crate) fn behind(queue: usize, what: u8) {
    let mode = mode_snapshot();
    if !mode.times {
        return;
    }
    record_behind_for_gen(queue, what, mode.generation);
}

/// What a submission stood behind, for the report: the waits `behind`
/// (`WAIT_` bits) put on its queue ahead of it.
fn behind_name(behind: u8) -> &'static str {
    match behind {
        0 => "no wait put on the queue",
        WAIT_COPY => "behind a wait for the copy queue",
        WAIT_OTHER => "behind a wait for the other queue",
        WAIT_FETCH => "behind a wait for the relay's fetch",
        _ => "behind waits of several kinds",
    }
}

/// How lists came to their queue: the submission they were sent as, by a
/// number of its own (0: none taken); what the queue's clock read before
/// the call that sent its first lists (0: not read); and the waits put on
/// the queue ahead of them (`WAIT_` bits).
#[derive(Clone, Copy, Default)]
pub(crate) struct Sending {
    submission: u64,
    clock: u64,
    /// Ticks per second of the clock reading stored in `clock` (0: not read).
    clock_hz: u64,
    behind: u8,
    /// The title's queue the lists were recorded for.
    kind: TitleQueue,
    /// What the graphics clock read as the title's call came in, consumed by the first send of the call (0: none read).
    entered: u64,
    origin: SendOrigin,
    /// What the holding queue's clock read when a released part was held (0: not read).
    held_at: u64,
    timing_gen: u64,
    /// The graphics timeline's value it signals (0: not told).
    value: u64,
}

/// Whose call sent a submission's lists.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum SendOrigin {
    /// The title's ExecuteCommandLists, as it came in.
    #[default]
    TitleCall,
    /// A part its queue held behind a wait, released later.
    ReleasedPart,
}

/// No clock stamp: no row, nothing read.
pub(crate) const UNSTAMPED: (usize, u64) = (usize::MAX, 0);

thread_local! {
    /// The card row and clock of the title's call this thread is in, until its first send takes it.
    static ENTERED: Cell<(usize, u64)> = const { Cell::new(UNSTAMPED) };
    static ORIGIN: Cell<SendOrigin> = const { Cell::new(SendOrigin::TitleCall) };
    /// The row and clock a part being released was held at.
    static HELD_AT: Cell<(usize, u64)> = const { Cell::new(UNSTAMPED) };
}

fn pack_clock_tag(row: usize, generation: u64) -> usize {
    let tag = ((generation as usize) << 2) | (row & 0b11);
    debug_assert_ne!(tag, usize::MAX);
    tag
}

fn clock_for_gen((tag, clock): (usize, u64), generation: u64) -> u64 {
    if tag == usize::MAX {
        return 0;
    }
    let stamp_gen = (tag >> 2) as u64;
    if stamp_gen != 0 && stamp_gen != generation {
        return 0;
    }
    clock
}

/// Puts back the entry and origin that stood before a title call ([`call_entered`]).
#[must_use]
pub(crate) struct CallEntry(Option<((usize, u64), SendOrigin)>);

impl Drop for CallEntry {
    fn drop(&mut self) {
        if let Some((entered, origin)) = self.0.take() {
            ENTERED.set(entered);
            ORIGIN.set(origin);
        }
    }
}

/// The title's ExecuteCommandLists on this thread, stamped with the graphics row's clock (sums on only); the drop puts back the entry and origin that stood before, so a nested call never leaks its own.
pub(crate) fn call_entered() -> CallEntry {
    let mode = mode_snapshot();
    if !mode.times {
        return CallEntry(None);
    }
    let graphics = crate::queues::GRAPHICS;
    let clock = queue_clock(graphics).map_or(0, |(now, _)| now);
    enter_at((pack_clock_tag(graphics, mode.generation), clock))
}

fn enter_at(stamp: (usize, u64)) -> CallEntry {
    CallEntry(Some((ENTERED.replace(stamp), ORIGIN.replace(SendOrigin::TitleCall))))
}

/// Puts back the origin and hold stamp that stood before a release ([`releasing`]).
#[must_use]
pub(crate) struct ReleaseGuard((SendOrigin, (usize, u64)));

impl Drop for ReleaseGuard {
    fn drop(&mut self) {
        ORIGIN.set(self.0.0);
        HELD_AT.set(self.0.1);
    }
}

/// A part held at `held_at` ([`stamp_held`]) is released on this thread: what it sends is tagged so, and the title call's entry stays for the call's own sends.
pub(crate) fn releasing(held_at: (usize, u64)) -> ReleaseGuard {
    ReleaseGuard((ORIGIN.replace(SendOrigin::ReleasedPart), HELD_AT.replace(held_at)))
}

/// Card row `row`'s clock now, for a part held on it (sums on only).
pub(crate) fn stamp_held(row: usize) -> (usize, u64) {
    let mode = mode_snapshot();
    if !mode.times {
        return UNSTAMPED;
    }
    let clock = queue_clock(row).map_or(0, |(now, _)| now);
    (pack_clock_tag(row, mode.generation), clock)
}

/// Released batches that sent lists since the last report: how many, how long they were held in all, the longest.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct HeldFor {
    pub(crate) count: u64,
    pub(crate) total_ns: u64,
    pub(crate) max_ns: u64,
}

/// One lock over the whole aggregate, so a report never takes half a sample.
static HELD_FOR: Mutex<HeldFor> = Mutex::new(HeldFor { count: 0, total_ns: 0, max_ns: 0 });

/// A sent batch's hold, when it was a released part held at a clock read, in ns at the clock rate stored in `sent` (0: not counted).
fn note_held(sent: &Sending) {
    if sent.origin != SendOrigin::ReleasedPart || sent.held_at == 0 || sent.clock < sent.held_at || sent.clock_hz == 0 {
        return;
    }
    let ns = u64::try_from(u128::from(sent.clock - sent.held_at) * 1_000_000_000 / u128::from(sent.clock_hz)).unwrap_or(u64::MAX);
    let mut held = HELD_FOR.lock().unwrap_or_else(|e| e.into_inner());
    held.count += 1;
    held.total_ns = held.total_ns.saturating_add(ns);
    held.max_ns = held.max_ns.max(ns);
}

fn record_held_for_gen(sent: &Sending, generation: u64) {
    let _gate = DIAG_GATE.lock().unwrap_or_else(|e| e.into_inner());
    let cur = mode_snapshot();
    if cur.times && cur.generation == generation {
        note_held(sent);
    }
}

/// [`HELD_FOR`] since the last take, reset.
pub(crate) fn take_held_for() -> HeldFor {
    std::mem::take(&mut *HELD_FOR.lock().unwrap_or_else(|e| e.into_inner()))
}

/// What host queue `queue`'s clock reads now, and its ticks a second.
fn queue_clock(queue: usize) -> Option<(u64, u64)> {
    #[cfg(test)]
    test_hooks::note_queue_clock_call();
    let kind = match queue {
        crate::queues::COMPUTE => vesuvite_gpu_abi::QueueKind::Compute,
        COPY => vesuvite_gpu_abi::QueueKind::Copy,
        _ => vesuvite_gpu_abi::QueueKind::Graphics,
    };
    crate::backend::backend()?.queue_clock(kind)
}

/// The row of the card's queue a submission to `kind` runs on.
pub(crate) fn queue_of(kind: vesuvite_gpu_abi::QueueKind) -> usize {
    match kind {
        vesuvite_gpu_abi::QueueKind::Graphics => crate::queues::GRAPHICS,
        vesuvite_gpu_abi::QueueKind::Compute => crate::queues::COMPUTE,
        vesuvite_gpu_abi::QueueKind::Copy => COPY,
    }
}

static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);

impl Sending {
    const ZERO: Self = Self {
        submission: 0,
        clock: 0,
        clock_hz: 0,
        behind: 0,
        kind: TitleQueue::Direct,
        entered: 0,
        origin: SendOrigin::TitleCall,
        held_at: 0,
        timing_gen: 0,
        value: 0,
    };

    fn now_for_gen(queue: usize, kind: TitleQueue, timing_gen: u64) -> Self {
        let (clock, clock_hz) = queue_clock(queue).unwrap_or((0, 0));
        let behind = take_waits_for_gen(queue, timing_gen);
        let origin = ORIGIN.get();
        let (entered, held_at) = match origin {
            SendOrigin::TitleCall => (clock_for_gen(ENTERED.replace(UNSTAMPED), timing_gen), 0),
            SendOrigin::ReleasedPart => (0, clock_for_gen(HELD_AT.get(), timing_gen)),
        };
        Sending {
            submission: SUBMISSIONS.fetch_add(1, Ordering::Relaxed) + 1,
            clock,
            clock_hz,
            behind,
            kind,
            entered,
            origin,
            held_at,
            timing_gen,
            value: 0,
        }
    }

    /// This send, which signals `value` on the graphics timeline.
    pub(crate) fn signalling(self, value: u64) -> Self {
        Self { value, ..self }
    }

    fn kind_only(kind: TitleQueue) -> Self {
        Self {
            submission: SUBMISSIONS.fetch_add(1, Ordering::Relaxed) + 1,
            kind,
            ..Self::ZERO
        }
    }

    #[cfg(test)]
    fn at(queue: usize, kind: TitleQueue, clock: u64, clock_hz: u64) -> Self {
        let origin = ORIGIN.get();
        let (entered, held_at) = match origin {
            SendOrigin::TitleCall => (clock_for_gen(ENTERED.replace(UNSTAMPED), 0), 0),
            SendOrigin::ReleasedPart => (0, clock_for_gen(HELD_AT.get(), 0)),
        };
        Sending {
            submission: SUBMISSIONS.fetch_add(1, Ordering::Relaxed) + 1,
            clock,
            clock_hz,
            behind: WAITS[queue].swap(0, Ordering::Relaxed),
            kind,
            entered,
            origin,
            held_at,
            timing_gen: 0,
            value: 0,
        }
    }
}

struct SentSlot {
    sending: Sending,
    token: Option<WorkToken>,
}

thread_local! {
    static SENT: RefCell<SentSlot> = const { RefCell::new(SentSlot { sending: Sending::ZERO, token: None }) };
}

pub(crate) fn sending(host: &crate::host::Host, queue: usize) {
    sending_as(host, queue, TitleQueue::of_row(queue));
}

pub(crate) fn sending_as(_host: &crate::host::Host, queue: usize, kind: TitleQueue) {
    sending_as_inner(queue, kind);
}

fn sending_as_inner(queue: usize, kind: TitleQueue) {
    let gate = LIVE_WORK.load(Ordering::Relaxed);
    if gate == 0 {
        return;
    }
    let mode = mode_snapshot();
    if !mode.times && (gate & LIVE_COUNT_MASK) == 0 {
        return;
    }
    SENT.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.sending.submission == 0 {
            slot.token = Some(WorkToken::acquire());
            slot.sending = if mode.times {
                Sending::now_for_gen(queue, kind, mode.generation)
            } else {
                Sending::kind_only(kind)
            };
        } else if mode.times {
            clear_waits_for_gen(queue, mode.generation);
        }
    });
}

pub(crate) fn sent_at() -> Sending {
    if !has_live_work() {
        return Sending::default();
    }
    SENT.with(|cell| {
        let mut slot = cell.borrow_mut();
        slot.token = None;
        std::mem::take(&mut slot.sending)
    })
}

pub(crate) fn layers_before(run: usize, queue: usize) {
    if !has_live_work() {
        return;
    }
    LAYERS.with(|layers| {
        for layer in layers.borrow_mut().iter_mut().filter(|x| !x.ahead && x.at.is_none()) {
            (layer.at, layer.queue) = (Some(run), queue);
        }
    });
}

pub(crate) fn layers_sent(runs: usize, queue: usize) -> Vec<Layer> {
    if !has_live_work() {
        return Vec::new();
    }
    layers_before(runs, queue);
    let mut layers = LAYERS.with(|l| std::mem::take(&mut *l.borrow_mut()));
    layers.sort_by_key(|l| (l.at.unwrap_or(0), !l.ahead));
    layers
}

pub(crate) fn layers_unread() {
    if !has_live_work() {
        return;
    }
    SENT.with(|cell| {
        let mut slot = cell.borrow_mut();
        slot.sending = Sending::default();
        slot.token = None;
    });
    let layers = LAYERS.with(|l| std::mem::take(&mut *l.borrow_mut()));
    drop(layers);
}

pub(crate) fn layers_landed(layers: &mut Vec<Layer>, run: usize, sent: Sending) {
    let send_capture_id = OPEN_CAPTURE_ID.load(Ordering::Relaxed);
    layers_landed_inner(layers, run, sent, send_capture_id, DiagMode::Live, tracy_on() && tracy_connected());
}

fn layers_landed_inner(
    layers: &mut Vec<Layer>,
    run: usize,
    sent: Sending,
    send_capture_id: u64,
    diag: DiagMode,
    rows: bool,
) {
    if layers.is_empty() {
        return;
    }
    let n = layers.iter().take_while(|l| l.at.unwrap_or(0) <= run).count();
    let done: Vec<Layer> = layers.drain(..n).collect();
    for layer in done {
        let warnings = {
            let m = layer.zones.marks();
            land_inner(
                layer.queue,
                TitleQueue::Layer,
                &m,
                if layer.ahead { layer.sent } else { sent },
                send_capture_id,
                diag,
                rows,
            )
        };
        emit_land_warnings(warnings);
        recycle_layer(layer);
    }
}

#[derive(Default)]
struct SpareStamps {
    tracy: Vec<Stamps>,
    timing: Vec<Stamps>,
}

impl SpareStamps {
    fn pop(&mut self, capacity: u32) -> Option<Stamps> {
        match capacity {
            TRACY_LIST_CAPACITY => self.tracy.pop(),
            TIMING_LIST_CAPACITY => self.timing.pop(),
            _ => None,
        }
    }

    fn try_push(&mut self, stamps: Stamps) -> Option<Stamps> {
        let bucket = match stamps.capacity() {
            TRACY_LIST_CAPACITY => &mut self.tracy,
            TIMING_LIST_CAPACITY => &mut self.timing,
            _ => return Some(stamps),
        };
        if bucket.len() < MAX_SPARE_STAMPS_PER_CAP {
            bucket.push(stamps);
            None
        } else {
            Some(stamps)
        }
    }
}

static SPARE_STAMPS: Mutex<SpareStamps> = Mutex::new(SpareStamps { tracy: Vec::new(), timing: Vec::new() });

fn recycle_list_stamps(mut stamps: Stamps) {
    if stamps.state() != PoolState::Clean {
        drop(stamps);
        return;
    }
    let cap = stamps.capacity();
    if cap != TRACY_LIST_CAPACITY && cap != TIMING_LIST_CAPACITY {
        drop(stamps);
        return;
    }
    stamps.clear_context_for_spare();
    let rejected = SPARE_STAMPS.lock().unwrap_or_else(|e| e.into_inner()).try_push(stamps);
    drop(rejected);
}

fn recycle_marks(mut marks: Marks) {
    let stamps = marks.stamps.take();
    drop(marks);
    if let Some(stamps) = stamps {
        recycle_list_stamps(stamps);
    }
}

fn recycle_layer(mut layer: Layer) {
    let parkable = {
        let mut m = layer.zones.marks();
        if m.stamps.as_ref().is_some_and(|s| s.is_clean_with_capacity(LAYER_CAPACITY)) {
            layer.zones.key.store(0, Ordering::Relaxed);
            m.marks.clear();
            m.on = false;
            m.closed = 0;
            m.probed = false;
            m.timed = false;
            m.timing_gen = 0;
            m.capture_id = 0;
            m.suppressed = false;
            m.token = None;
            if let Some(s) = m.stamps.as_mut() {
                s.clear_context_for_spare();
            }
            true
        } else {
            false
        }
    };
    if !parkable {
        drop(layer);
        return;
    }
    layer.list = 0;
    layer.queue = 0;
    layer.ahead = false;
    layer.at = None;
    layer.sent = Sending::default();
    let rejected = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if spare.len() < MAX_SPARE_LAYERS {
            spare.push(layer);
            None
        } else {
            Some(layer)
        }
    };
    drop(rejected);
}

impl OnList {
    fn take_closed(&self) -> Option<Marks> {
        let mut m = self.marks();
        let valid_closed = m
            .marks
            .len()
            .checked_add(1)
            .is_some_and(|expected| m.closed == expected && !m.marks.is_empty());
        if !m.on || !valid_closed {
            return None;
        }
        let Some(stamps) = m.stamps.as_ref() else {
            return None;
        };
        let within_cap = m
            .closed
            .checked_add(usize::from(m.probed))
            .is_some_and(|n| n <= stamps.capacity() as usize);
        if stamps.state() != PoolState::PotentiallyLive || !within_cap {
            return None;
        }
        self.key.store(0, Ordering::Relaxed);
        let taken = std::mem::take(&mut *m);
        drop(m);
        self.unwatch();
        Some(taken)
    }
}

struct Flight {
    submission: u64,
    queue: usize,
    sent: Sending,
    send_capture_id: u64,
    failed: bool,
    lists: Vec<(usize, Marks)>,
    layers: Vec<Layer>,
}

impl Flight {
    fn note_submission_context(&mut self) {
        let sub = self.submission;
        for (_, m) in &mut self.lists {
            if let Some(s) = m.stamps.as_mut() {
                s.note_submission(sub);
            }
        }
        for layer in &self.layers {
            let mut m = layer.zones.marks();
            if let Some(s) = m.stamps.as_mut() {
                s.note_submission(sub);
            }
        }
    }

    fn mark_all_settled_unread(&mut self) {
        for (_, m) in &mut self.lists {
            if let Some(s) = m.stamps.as_mut() {
                s.mark_settled_unread();
            }
            m.closed = 0;
        }
        for layer in &self.layers {
            let mut m = layer.zones.marks();
            if let Some(s) = m.stamps.as_mut() {
                s.mark_settled_unread();
            }
            m.closed = 0;
        }
    }
}

#[derive(Default)]
struct Flights(Vec<Flight>);

impl Flights {
    fn sent(&mut self, mut flight: Flight) {
        if !flight.lists.is_empty() || !flight.layers.is_empty() {
            flight.note_submission_context();
            self.0.push(flight);
        }
    }

    fn take(&mut self, submission: u64) -> Option<Flight> {
        let at = self.0.iter().position(|f| f.submission == submission)?;
        Some(self.0.swap_remove(at))
    }

    fn failed(&mut self, submission: u64, settled: bool) -> Option<Flight> {
        if settled {
            return self.take(submission);
        }
        if let Some(f) = self.0.iter_mut().find(|f| f.submission == submission) {
            f.failed = true;
        }
        None
    }
}

static FLIGHTS: Mutex<Flights> = Mutex::new(Flights(Vec::new()));

fn flights() -> std::sync::MutexGuard<'static, Flights> {
    FLIGHTS.lock().unwrap_or_else(|e| e.into_inner())
}

fn spare(flight: Flight) {
    for (_, m) in flight.lists {
        recycle_marks(m);
    }
    for layer in flight.layers {
        recycle_layer(layer);
    }
}

pub(crate) fn flight_sent(submission: u64, queue: usize, sent: Sending, lists: &[&HostList]) {
    let zones: Vec<&OnList> = lists.iter().map(|l| &*l.zones).collect();
    if LIVE_WORK.load(Ordering::Relaxed) == 0 {
        zones.iter().for_each(|z| z.unwatch());
        return;
    }
    flight_sent_zones(submission, queue, sent, &zones, true);
}

fn flight_sent_inner(submission: u64, queue: usize, sent: Sending, lists: &[&HostList]) {
    let zones: Vec<&OnList> = lists.iter().map(|l| &*l.zones).collect();
    flight_sent_zones(submission, queue, sent, &zones, false);
}

fn flight_sent_zones(submission: u64, queue: usize, sent: Sending, zones: &[&OnList], gate_held_on_live_times: bool) {
    if sent.origin == SendOrigin::ReleasedPart && sent.held_at != 0 {
        if gate_held_on_live_times {
            let mode = mode_snapshot();
            if mode.times && sent.timing_gen == mode.generation {
                record_held_for_gen(&sent, sent.timing_gen);
            }
        } else {
            note_held(&sent);
        }
    }
    let send_capture_id = OPEN_CAPTURE_ID.load(Ordering::Relaxed);
    let layers = layers_sent(zones.len(), queue);
    crate::frameorder::sent(submission, sent.kind, zones, || order::layer_logs(&layers));
    let lists = zones.iter().enumerate().filter_map(|(run, z)| Some((run, z.take_closed()?))).collect();
    // One without a timestamp has nothing to take, and is told of nothing more either.
    zones.iter().for_each(|z| z.unwatch());
    flights().sent(Flight { submission, queue, sent, send_capture_id, failed: false, lists, layers });
}

pub(crate) fn flight_failed(submission: u64, settled: bool) {
    if !has_live_work() {
        return;
    }
    let done = flights().failed(submission, settled);
    if let Some(mut flight) = done {
        flight.mark_all_settled_unread();
        drop(flight);
    }
}

pub(crate) fn flight_landed(submission: u64) {
    let flight = if has_live_work() { flights().take(submission) } else { None };
    let Some(mut flight) = flight else {
        // It holds no timestamp, but its lists may still be in the recorded order.
        crate::frameorder::landed(submission, Default::default);
        return;
    };
    read_flight_with_backend(&mut flight);
    crate::frameorder::landed(submission, || order::landed(&flight));
    if !flight.failed {
        land_flight_inner(&mut flight, DiagMode::Live, tracy_on() && tracy_connected());
    }
    spare(flight);
}

fn read_flight_with_backend(flight: &mut Flight) {
    #[cfg(test)]
    if test_hooks::has_reader() {
        let mut reader = |pool: vesuvite_gpu_abi::QueryPoolHandle, out: &mut [u64]| test_hooks::read_timestamps(pool, out);
        read_flight_opt(flight, Some(&mut reader));
        return;
    }
    if let Some(backend) = crate::backend::backend() {
        let mut reader = |pool: vesuvite_gpu_abi::QueryPoolHandle, out: &mut [u64]| backend.read_timestamps(pool, 0, out);
        read_flight_opt(flight, Some(&mut reader));
    } else {
        read_flight_opt(flight, None);
    }
}

fn settle_and_read_marks(
    m: &mut Marks,
    read: Option<&mut dyn FnMut(vesuvite_gpu_abi::QueryPoolHandle, &mut [u64]) -> bool>,
) -> bool {
    let Some(stamps) = m.stamps.as_mut() else {
        m.closed = 0;
        return false;
    };
    let valid_len = (!m.marks.is_empty())
        .then(|| {
            let expected = m.marks.len().checked_add(1)?;
            if m.closed != expected {
                return None;
            }
            m.closed.checked_add(usize::from(m.probed))
        })
        .flatten();
    let ok = match (valid_len, read) {
        (Some(n), Some(read_fn)) if n > 0 => stamps.settle_and_read(n, read_fn),
        _ => {
            stamps.mark_settled_unread();
            false
        }
    };
    if !ok {
        tracing::warn!(
            session_id = m.capture_id,
            closed = m.closed,
            marks = m.marks.len(),
            probed = m.probed,
            "cardzones: timestamp read or validation failed; destroying settled pool"
        );
        m.closed = 0;
    }
    ok
}

fn read_flight_opt(
    flight: &mut Flight,
    mut read: Option<&mut dyn FnMut(vesuvite_gpu_abi::QueryPoolHandle, &mut [u64]) -> bool>,
) {
    let mut warn_sessions = Vec::new();
    for (_, m) in &mut flight.lists {
        let ok = settle_and_read_marks(m, read.as_mut().map(|r| &mut **r as &mut dyn FnMut(_, &mut [u64]) -> bool));
        if !ok && m.stamps.is_some() && m.capture_id != 0 {
            warn_sessions.push(m.capture_id);
        }
    }
    for layer in &flight.layers {
        let warn_id = {
            let mut m = layer.zones.marks();
            let ok = settle_and_read_marks(&mut m, read.as_mut().map(|r| &mut **r as &mut dyn FnMut(_, &mut [u64]) -> bool));
            if !ok && m.stamps.is_some() { m.capture_id } else { 0 }
        };
        if warn_id != 0 {
            warn_sessions.push(warn_id);
        }
    }
    for id in warn_sessions {
        emit_capture_warning_once(id, WARN_QUERY_READ, "GPU timestamp read failed");
    }
}

#[cfg(test)]
fn read_flight(flight: &mut Flight, mut read: impl FnMut(vesuvite_gpu_abi::QueryPoolHandle, &mut [u64]) -> bool) {
    read_flight_opt(flight, Some(&mut read));
}

fn land_flight_inner(flight: &mut Flight, diag: DiagMode, rows: bool) {
    let mut layers = std::mem::take(&mut flight.layers);
    for (run, m) in &flight.lists {
        layers_landed_inner(&mut layers, *run, flight.sent, flight.send_capture_id, diag, rows);
        let warnings = land_inner(flight.queue, flight.sent.kind, m, flight.sent, flight.send_capture_id, diag, rows);
        emit_land_warnings(warnings);
    }
    layers_landed_inner(&mut layers, usize::MAX, flight.sent, flight.send_capture_id, diag, rows);
}

/// A host queue's row in the profiler, and when the profiler was last told
/// what the queue's clock reads.
struct Row {
    row: vesuvite_tracy::CardRow,
    synced: Mutex<std::time::Instant>,
}

fn row(queue: usize) -> Option<&'static vesuvite_tracy::CardRow> {
    static ROWS: [OnceLock<Option<Row>>; QUEUES] = [const { OnceLock::new() }; QUEUES];
    let clock = || queue_clock(queue);
    let row = ROWS[queue]
        .get_or_init(|| {
            let made = clock().and_then(|(now, hz)| {
                let name = ["card: graphics queue", "card: compute queue", "card: copy queue"][queue];
                vesuvite_tracy::CardRow::new(name, now as i64, (1e9 / hz.max(1) as f64) as f32)
            });
            if made.is_none() {
                tracing::warn!(queue, "card time zones: none for this queue; its clock could not be read against ours");
            }
            made.map(|row| Row { row, synced: Mutex::new(std::time::Instant::now()) })
        })
        .as_ref()?;
    let mut synced = row.synced.lock().unwrap_or_else(|e| e.into_inner());
    if synced.elapsed().as_secs() >= 1
        && let Some((now, _)) = clock()
    {
        row.row.sync(now as i64);
        *synced = std::time::Instant::now();
    }
    Some(&row.row)
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum DiagMode {
    Off,
    Live,
    #[cfg(test)]
    Forced,
}

#[derive(Default)]
struct LandWarnings {
    diag_label_overflow: Option<(usize, u64)>,
    diag_span_overflow: Option<(usize, u64)>,
    invalid_period_session: u64,
    capture_label_overflow: Option<(usize, u64)>,
}

fn emit_land_warnings(w: LandWarnings) {
    if let Some((queue, cap_id)) = w.diag_label_overflow {
        tracing::warn!(queue, "cardzones: diagnostic label limit reached; folding overflow");
        emit_capture_warning_once(cap_id, WARN_LABEL_OVERFLOW, "shader timing label limit reached");
    }
    if let Some((queue, cap_id)) = w.diag_span_overflow {
        tracing::warn!(queue, "cardzones: diagnostic span limit reached; omitting excess spans");
        emit_capture_warning_once(cap_id, WARN_SPAN_OVERFLOW, "cardzones span limit reached");
    }
    if w.invalid_period_session != 0 {
        tracing::warn!(
            session_id = w.invalid_period_session,
            "cardzones: invalid or unavailable GPU timestamp period; skipping shader timings"
        );
        emit_capture_warning_once(w.invalid_period_session, WARN_INVALID_PERIOD, "invalid GPU timestamp period");
    }
    if let Some((queue, cap_id)) = w.capture_label_overflow {
        tracing::warn!(session_id = cap_id, queue, "cardzones: capture timing label limit reached; folding overflow");
        emit_capture_warning_once(cap_id, WARN_LABEL_OVERFLOW, "shader timing label limit reached");
    }
}

pub(crate) fn landed(queue: usize, list: &HostList, sent: Sending) {
    if !has_live_work() {
        return;
    }
    landed_on(queue, sent.kind, &list.zones, sent);
}

fn landed_on(queue: usize, by: TitleQueue, zones: &OnList, sent: Sending) {
    let send_capture_id = OPEN_CAPTURE_ID.load(Ordering::Relaxed);
    let warnings = {
        let m = zones.marks();
        land_inner(queue, by, &m, sent, send_capture_id, DiagMode::Live, tracy_on() && tracy_connected())
    };
    emit_land_warnings(warnings);
}

fn land_inner(
    queue: usize,
    by: TitleQueue,
    m: &Marks,
    sent: Sending,
    send_capture_id: u64,
    diag: DiagMode,
    rows: bool,
) -> LandWarnings {
    let mut warnings = LandWarnings::default();
    let Some(expected) = m.marks.len().checked_add(1) else {
        return warnings;
    };
    if m.marks.is_empty() || m.closed != expected {
        return warnings;
    }
    let Some(total) = m.closed.checked_add(usize::from(m.probed)) else {
        return warnings;
    };
    let Some(t) = m.stamps.as_ref().and_then(|s| s.values(total)) else {
        return warnings;
    };
    if diag != DiagMode::Off {
        let _gate = DIAG_GATE.lock().unwrap_or_else(|e| e.into_inner());
        let allowed = match diag {
            DiagMode::Off => false,
            DiagMode::Live => {
                let mode = mode_snapshot();
                m.timed && mode.times && mode.generation == m.timing_gen
            }
            #[cfg(test)]
            DiagMode::Forced => true,
        };
        if allowed {
            if sum_diag_locked(queue, by, &m.marks, t) {
                warnings.diag_label_overflow = Some((queue, OPEN_CAPTURE_ID.load(Ordering::Relaxed)));
            }
            let mut end = t[m.closed - 1];
            if m.probed
                && let Some(read_back) = stretch(end, t[m.closed])
            {
                READ_BACKS[queue].lock().unwrap_or_else(|e| e.into_inner()).add(read_back);
                end = t[m.closed];
            }
            if stretch(t[0], end).is_some() {
                let mut spans = SPANS[queue].lock().unwrap_or_else(|e| e.into_inner());
                if spans.spans.len() < MAX_SPANS_PER_QUEUE {
                    spans.spans.push(Span {
                        start: t[0],
                        end,
                        sent,
                        work: report::first_work(&m.marks, t),
                        last: m.marks[m.marks.len() - 1].into_label(),
                    });
                } else if OMITTED_SPANS[queue].fetch_add(1, Ordering::Relaxed) == 0 {
                    warnings.diag_span_overflow = Some((queue, OPEN_CAPTURE_ID.load(Ordering::Relaxed)));
                }
            }
        }
    }
    if m.timed && m.capture_id != 0 && m.capture_id == send_capture_id && OPEN_CAPTURE_ID.load(Ordering::Relaxed) == m.capture_id {
        let live_period = live_timestamp_period_ns();
        let mut guard = TIMING_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(win) = guard.as_mut().filter(|w| w.id == m.capture_id) {
            if win.period_ns.is_none() {
                win.period_ns = live_period;
            }
            if win.period_ns.is_some() {
                if win.add_marks(queue, by, &m.marks, t) {
                    warnings.capture_label_overflow = Some((queue, m.capture_id));
                }
            } else {
                warnings.invalid_period_session = m.capture_id;
            }
        }
    }
    if !rows {
        return warnings;
    }
    let Some(row) = row(queue) else {
        return warnings;
    };
    let same = |a: Option<&str>, b: Option<&str>| a.map(str::as_ptr) == b.map(str::as_ptr);
    let mut i = 0;
    while i < m.marks.len() {
        let scope = m.marks[i].scope;
        let end = (i + 1..m.marks.len()).find(|&j| !same(m.marks[j].scope, scope)).unwrap_or(m.marks.len());
        let scoped = scope.filter(|_| written(t[i], t[end]));
        if let Some(scope) = scoped {
            row.begin(scope, t[i] as i64);
        }
        for k in i..end {
            if written(t[k], t[k + 1]) {
                row.begin(&m.marks[k].label(), t[k] as i64);
                row.end(t[k + 1] as i64);
            }
        }
        if scoped.is_some() {
            row.end(t[end] as i64);
        }
        i = end;
    }
    warnings
}

pub(crate) fn report_if_enabled(homeless: Option<&crate::descriptor::cardrec::report::Homeless>) {
    crate::submit_line::report();
    crate::descriptor::cardrec::report::report(homeless);
    crate::draw::records_report::report();
    crate::loopreport::look();
    if !times() {
        return;
    }
    // The gate is every submission's: held for the counts to be taken, and not for the lines.
    let (taken, omitted) = {
        let _gate = DIAG_GATE.lock().unwrap_or_else(|e| e.into_inner());
        if !times() {
            return;
        }
        DIAG_LABEL_OVERFLOW_WARNED.store(false, Ordering::Relaxed);
        LIST_FULL_WARNED.store(false, Ordering::Relaxed);
        (report::Taken::now(), OMITTED_SPANS.iter().map(|n| n.swap(0, Ordering::Relaxed)).fold(0, u64::saturating_add))
    };
    report::report(taken);
    if omitted > 0 {
        tracing::warn!(omitted_spans = omitted, "cardzones: omitted spans due to queue span cap");
    }
}

/// The report's graphics time for the overlay, unless the mode of generation `of` is over: then it shows none.
fn measured_for_gen(ms: Option<f64>, of: u64) {
    let _gate = DIAG_GATE.lock().unwrap_or_else(|e| e.into_inner());
    let cur = mode_snapshot();
    if cur.times && cur.generation == of {
        crate::overlay::perf::measured(ms);
    }
}

#[derive(Default, Clone, Copy)]
struct Sum {
    stretches: u64,
    ticks: u64,
    longest: u64,
    /// Of `stretches`, those of a shader with no barrier since the one before it.
    overlapped: u64,
}

impl Sum {
    const ZERO: Self = Self { stretches: 0, ticks: 0, longest: 0, overlapped: 0 };
}

static SUMS: [Mutex<Option<HashMap<String, Sum>>>; QUEUES] = [const { Mutex::new(None) }; QUEUES];

static BY_KIND: Mutex<report::ByKind> =
    Mutex::new([[[Sum::ZERO; report::CLASSES]; KINDS]; QUEUES]);

struct TimingWindow {
    id: u64,
    queues: [HashMap<String, [Sum; KINDS]>; QUEUES],
    emitted: u64,
    first_frame: Option<u64>,
    last_frame: Option<u64>,
    last_seen_frame: Option<u64>,
    period_ns: Option<f64>,
    overflow_warned: bool,
}

impl TimingWindow {
    fn new(id: u64) -> Self {
        Self {
            id,
            queues: std::array::from_fn(|_| HashMap::new()),
            emitted: 0,
            first_frame: None,
            last_frame: None,
            last_seen_frame: None,
            period_ns: None,
            overflow_warned: false,
        }
    }

    fn note_frame(&mut self, frame: u64) {
        self.last_seen_frame = Some(self.last_seen_frame.map_or(frame, |prev| prev.max(frame)));
        self.first_frame = Some(self.first_frame.map_or(frame, |prev| prev.min(frame)));
        self.last_frame = Some(self.last_frame.map_or(frame, |prev| prev.max(frame)));
    }

    fn is_empty(&self) -> bool {
        self.queues.iter().all(HashMap::is_empty)
    }

    fn add_marks(&mut self, queue: usize, by: TitleQueue, marks: &[Mark], t: &[u64]) -> bool {
        let mut added = false;
        let mut overflowed = false;
        let map = &mut self.queues[queue];
        for (k, mark) in marks.iter().enumerate() {
            if !written(t[k], t[k + 1]) {
                continue;
            }
            let ticks = t[k + 1] - t[k];
            let label = mark.label();
            let arr = if let Some(arr) = map.get_mut(label.as_ref()) {
                arr
            } else if map.len() < MAX_LABELS_PER_QUEUE - 1 {
                map.entry(label.into_owned()).or_default()
            } else {
                overflowed = true;
                map.entry(OVERFLOW_LABEL.to_owned()).or_default()
            };
            let vs = &mut arr[by as usize];
            vs.stretches = vs.stretches.saturating_add(1);
            vs.ticks = vs.ticks.saturating_add(ticks);
            vs.longest = vs.longest.max(ticks);
            vs.overlapped = vs.overlapped.saturating_add(u64::from(mark.overlapped));
            added = true;
        }
        if added && self.first_frame.is_none() {
            let anchor = self.last_seen_frame.unwrap_or_else(current_title_frame);
            self.first_frame = Some(anchor);
            self.last_frame = Some(anchor);
        }
        let warn_now = overflowed && !self.overflow_warned;
        if warn_now {
            self.overflow_warned = true;
        }
        warn_now
    }

    fn build_shader_window(&self, timestamp_ns: u64) -> Option<vesuvite_perf_format::recorder::ShaderWindow> {
        let period_ns = self.period_ns.filter(|p| p.is_finite() && *p > 0.0)?;
        let mut merged: BTreeMap<(&str, usize), Sum> = BTreeMap::new();
        for map in &self.queues {
            for (name, arr) in map {
                for (idx, s) in arr.iter().enumerate() {
                    if s.stretches == 0 {
                        continue;
                    }
                    let acc = merged.entry((name.as_str(), idx)).or_default();
                    acc.stretches = acc.stretches.saturating_add(s.stretches);
                    acc.ticks = acc.ticks.saturating_add(s.ticks);
                    acc.longest = acc.longest.max(s.longest);
                    acc.overlapped = acc.overlapped.saturating_add(s.overlapped);
                }
            }
        }
        if merged.is_empty() {
            return None;
        }
        let entries = merged
            .into_iter()
            .map(|((name, idx), s)| vesuvite_perf_format::recorder::ShaderRow {
                name: name.to_owned(),
                queue: title_queue_to_veprof(idx),
                gpu_us_total: ticks_to_us(s.ticks, period_ns),
                invocations: s.stretches,
                longest_us: ticks_to_us(s.longest, period_ns),
                overlapped: s.overlapped,
            })
            .collect();
        let anchor = self.last_seen_frame.unwrap_or_else(current_title_frame);
        let raw_start = self.first_frame.unwrap_or(anchor);
        let raw_end = self.last_frame.unwrap_or(raw_start);
        let (frame_start, frame_end) = (raw_start.min(raw_end), raw_start.max(raw_end));
        Some(vesuvite_perf_format::recorder::ShaderWindow {
            session_id: self.id,
            window_id: self.emitted + 1,
            frame_start,
            frame_end,
            timestamp_ns,
            entries,
        })
    }

    fn commit_emitted(&mut self) {
        for map in &mut self.queues {
            map.clear();
        }
        self.emitted += 1;
        self.first_frame = None;
        self.last_frame = None;
    }
}

static TIMING_WINDOW: Mutex<Option<TimingWindow>> = Mutex::new(None);

fn current_title_frame() -> u64 {
    #[cfg(test)]
    if let Some(frame) = test_hooks::current_frame() {
        return frame;
    }
    crate::frame::current()
}

fn live_timestamp_period_ns() -> Option<f64> {
    #[cfg(test)]
    if let Some(period) = test_hooks::timestamp_period_ns() {
        return (period.is_finite() && period > 0.0).then_some(period);
    }
    let period = f64::from(crate::backend::backend()?.capabilities().timestamp_period_ns);
    (period.is_finite() && period > 0.0).then_some(period)
}

fn ticks_to_us(ticks: u64, period_ns: f64) -> u64 {
    let us = ((ticks as f64) * period_ns / 1_000.0).round();
    if !us.is_finite() || us <= 0.0 {
        0
    } else if us >= u64::MAX as f64 {
        u64::MAX
    } else {
        us as u64
    }
}

fn title_queue_to_veprof(idx: usize) -> vesuvite_perf_format::v1::QueueKind {
    match idx {
        0 => vesuvite_perf_format::v1::QueueKind::Direct,
        1 => vesuvite_perf_format::v1::QueueKind::Compute,
        2 => vesuvite_perf_format::v1::QueueKind::Copy,
        _ => vesuvite_perf_format::v1::QueueKind::Layer,
    }
}

#[derive(Clone, Debug, Default)]
pub struct VkSubsystemTelemetry {
    pub set0: vesuvite_perf_format::v1::Set0UploadStats,
    pub lto: vesuvite_perf_format::v1::LtoStats,
    pub barriers: Vec<(&'static str, u64, u64, u64, u64, u64, u64, u64)>,
    pub gpu_name: String,
    pub driver_name: String,
    pub driver_version: String,
    pub vulkan_version: String,
}

pub type VkTelemetryProvider = Box<dyn Fn(u64) -> Option<VkSubsystemTelemetry> + Send + Sync>;

type SharedVkTelemetryProvider = Arc<dyn Fn(u64) -> Option<VkSubsystemTelemetry> + Send + Sync>;

static VK_TELEMETRY_PROVIDER: Mutex<Option<SharedVkTelemetryProvider>> = Mutex::new(None);
static CAPTURE_WARNING: Mutex<Option<fn(u64, &'static str)>> = Mutex::new(None);
static WARNED_CAPTURE: Mutex<(u64, u32)> = Mutex::new((0, 0));

pub fn register_vk_telemetry_provider(provider: VkTelemetryProvider) {
    *VK_TELEMETRY_PROVIDER.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::from(provider));
}

pub(crate) fn poll_vk_telemetry(id: u64) -> Option<VkSubsystemTelemetry> {
    let provider = VK_TELEMETRY_PROVIDER.lock().unwrap_or_else(|e| e.into_inner()).clone();
    provider.and_then(|f| f(id))
}

pub fn register_capture_warning(callback: fn(u64, &'static str)) {
    *CAPTURE_WARNING.lock().unwrap_or_else(|e| e.into_inner()) = Some(callback);
}

pub(crate) fn emit_capture_warning(id: u64, msg: &'static str) {
    if id == 0 {
        return;
    }
    let cb = *CAPTURE_WARNING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(cb) = cb {
        cb(id, msg);
    }
}

fn emit_capture_warning_once(id: u64, category: u32, msg: &'static str) {
    if id == 0 {
        return;
    }
    let should_emit = {
        let mut guard = WARNED_CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
        if guard.0 != id {
            *guard = (id, category);
            true
        } else if guard.1 & category == 0 {
            guard.1 |= category;
            true
        } else {
            false
        }
    };
    if should_emit {
        emit_capture_warning(id, msg);
    }
}

pub fn backend_pipeline_uuid() -> Option<[u8; 16]> {
    let hex = crate::backend::backend()?.pipeline_cache_uuid_hex()?;
    vesuvite_gpu_abi::identity::parse_vk_cache_uuid(&hex)
}

pub fn prepare_capture(id: u64, header: vesuvite_perf_format::v1::RunHeader) {
    if id == 0 {
        return;
    }
    crate::host::prepare_veprof_host(id, header);
    let mut guard = TIMING_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some(TimingWindow::new(id));
    OPEN_CAPTURE_ID.store(0, Ordering::Release);
}

pub fn activate_capture(id: u64) {
    if id == 0 {
        return;
    }
    OPEN_CAPTURE_ID.store(id, Ordering::Release);
    crate::host::activate_veprof_stats(id);
}

pub fn begin_capture(id: u64, header: vesuvite_perf_format::v1::RunHeader) {
    prepare_capture(id, header);
    activate_capture(id);
}

pub fn seal_capture(id: u64) -> Option<vesuvite_perf_format::recorder::ShaderWindow> {
    if id == 0 {
        return None;
    }
    crate::host::freeze_veprof_host(id);
    let win = {
        let mut guard = TIMING_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.as_ref().is_some_and(|w| w.id == id) {
            return None;
        }
        OPEN_CAPTURE_ID.store(0, Ordering::Release);
        guard.take()?
    };
    let ts = vesuvite_perf_format::recorder::elapsed_ns_for(id).unwrap_or(0);
    win.build_shader_window(ts)
}

pub fn is_header_enriched(id: u64) -> bool {
    crate::host::is_header_enriched(id)
}

pub fn enrich_before_drain(id: u64, installation_suffices: bool) -> bool {
    let allow_fresh_poll = if installation_suffices {
        crate::backend::backend().is_some()
            && !crate::host::host_if_initialized().is_some_and(|h| h.is_shutting_down())
    } else {
        crate::host::host_if_initialized().is_some_and(|h| !h.is_shutting_down())
    };
    crate::host::enrich_before_drain(id, allow_fresh_poll)
}

pub fn end_capture(id: u64) {
    if id == 0 {
        return;
    }
    crate::host::end_veprof_host(id);
    let mut guard = TIMING_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_some_and(|w| w.id == id) {
        OPEN_CAPTURE_ID.store(0, Ordering::Release);
        *guard = None;
    }
}

pub(crate) fn commit_capture_frame(
    id: u64,
    frame: u64,
    sample: vesuvite_perf_format::v1::FrameSample,
) -> vesuvite_perf_format::recorder::Publish {
    commit_capture_frame_with(id, frame, sample, vesuvite_perf_format::recorder::record_frame_for)
}

fn commit_capture_frame_with(
    id: u64,
    frame: u64,
    sample: vesuvite_perf_format::v1::FrameSample,
    publish: impl FnOnce(u64, vesuvite_perf_format::v1::FrameSample) -> vesuvite_perf_format::recorder::Publish,
) -> vesuvite_perf_format::recorder::Publish {
    if id == 0 {
        return vesuvite_perf_format::recorder::Publish::Stale;
    }
    let mut guard = TIMING_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let Some(win) = guard.as_mut().filter(|w| w.id == id) else {
        return vesuvite_perf_format::recorder::Publish::Stale;
    };
    let outcome = publish(id, sample);
    if outcome == vesuvite_perf_format::recorder::Publish::Accepted {
        win.note_frame(frame);
    }
    outcome
}

#[cfg(test)]
pub(crate) fn note_capture_frame(id: u64, frame: u64) {
    if id == 0 || OPEN_CAPTURE_ID.load(Ordering::Relaxed) != id {
        return;
    }
    let mut guard = TIMING_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(win) = guard.as_mut().filter(|w| w.id == id) {
        win.note_frame(frame);
    }
}

pub(crate) fn flush_veprof_shader_timings(id: u64) {
    if id == 0 || OPEN_CAPTURE_ID.load(Ordering::Relaxed) != id {
        return;
    }
    flush_veprof_shader_timings_with(
        id,
        vesuvite_perf_format::recorder::elapsed_ns_for,
        vesuvite_perf_format::recorder::record_shader_timings_for,
    );
}

fn flush_veprof_shader_timings_with(
    id: u64,
    mut elapsed_for: impl FnMut(u64) -> Option<u64>,
    mut publish: impl FnMut(
        u64,
        u64,
        u64,
        u64,
        u64,
        &[vesuvite_perf_format::recorder::ShaderRow],
    ) -> vesuvite_perf_format::recorder::Publish,
) {
    if id == 0 {
        return;
    }
    let mut guard = TIMING_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let Some(win) = guard.as_mut().filter(|w| w.id == id) else {
        return;
    };
    if win.is_empty() || win.period_ns.is_none() {
        return;
    }
    let Some(ts) = elapsed_for(id) else {
        return;
    };
    let Some(block) = win.build_shader_window(ts) else {
        return;
    };
    if publish(id, block.window_id, block.frame_start, block.frame_end, block.timestamp_ns, &block.entries)
        == vesuvite_perf_format::recorder::Publish::Accepted
    {
        win.commit_emitted();
    }
}

fn sum_diag_locked(queue: usize, by: TitleQueue, marks: &[Mark], t: &[u64]) -> bool {
    let mut sums = SUMS[queue].lock().unwrap_or_else(|e| e.into_inner());
    let sums = sums.get_or_insert_with(Default::default);
    let mut kinds = BY_KIND.lock().unwrap_or_else(|e| e.into_inner());
    let mut tally = work::TALLY.lock().unwrap_or_else(|e| e.into_inner());
    let mut overflowed = false;
    for (k, mark) in marks.iter().enumerate() {
        let Some(ticks) = stretch(t[k], t[k + 1]) else {
            continue;
        };
        let label = mark.label();
        kinds[queue][by as usize][report::Class::of(&label) as usize].add(ticks);
        tally.add(mark);
        let s = if let Some(s) = sums.get_mut(label.as_ref()) {
            s
        } else if sums.len() < MAX_LABELS_PER_QUEUE - 1 {
            sums.entry(label.into_owned()).or_default()
        } else {
            overflowed = true;
            sums.entry(OVERFLOW_LABEL.to_owned()).or_default()
        };
        s.stretches = s.stretches.saturating_add(1);
        s.ticks = s.ticks.saturating_add(ticks);
        s.longest = s.longest.max(ticks);
    }
    overflowed && !DIAG_LABEL_OVERFLOW_WARNED.swap(true, Ordering::Relaxed)
}

#[cfg(test)]
static VEPROF_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
pub(crate) fn veprof_test_lock() -> std::sync::MutexGuard<'static, ()> {
    VEPROF_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod test_hooks {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

    type AllocFn = Box<dyn FnMut(u32) -> Option<vesuvite_gpu_abi::QueryPoolHandle> + Send>;
    type WriteFn = Box<dyn FnMut(vesuvite_gpu_abi::CmdListHandle, vesuvite_gpu_abi::QueryPoolHandle, u32) + Send>;
    type ReadFn = Box<dyn FnMut(vesuvite_gpu_abi::QueryPoolHandle, &mut [u64]) -> bool + Send>;

    static TRACY_OVERRIDE: AtomicU8 = AtomicU8::new(0);
    static QUEUE_CLOCK_CALLS: AtomicU64 = AtomicU64::new(0);
    static DESTROYED: Mutex<Option<Vec<vesuvite_gpu_abi::QueryPoolHandle>>> = Mutex::new(None);
    static ALLOC: Mutex<Option<AllocFn>> = Mutex::new(None);
    static WRITE: Mutex<Option<WriteFn>> = Mutex::new(None);
    static READ: Mutex<Option<ReadFn>> = Mutex::new(None);
    static PERIOD_NS: Mutex<Option<f64>> = Mutex::new(None);
    static CURRENT_FRAME: Mutex<Option<u64>> = Mutex::new(None);

    pub(super) fn tracy_on() -> bool {
        match TRACY_OVERRIDE.load(Ordering::Relaxed) {
            1 => false,
            2 | 3 => true,
            _ => vesuvite_tracy::ON,
        }
    }

    pub(super) fn tracy_connected() -> bool {
        match TRACY_OVERRIDE.load(Ordering::Relaxed) {
            1 | 2 => false,
            3 => true,
            _ => vesuvite_tracy::connected(),
        }
    }

    pub(super) fn set_tracy(on: bool, connected: bool) {
        let v = match (on, connected) {
            (false, _) => 1,
            (true, false) => 2,
            (true, true) => 3,
        };
        TRACY_OVERRIDE.store(v, Ordering::Release);
        super::sync_live_enabled_bit(super::times() || on);
    }

    pub(super) fn clear_tracy() {
        TRACY_OVERRIDE.store(0, Ordering::Release);
    }

    pub(super) fn note_queue_clock_call() {
        QUEUE_CLOCK_CALLS.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn queue_clock_calls() -> u64 {
        QUEUE_CLOCK_CALLS.load(Ordering::Relaxed)
    }

    pub(super) fn reset_queue_clock_calls() {
        QUEUE_CLOCK_CALLS.store(0, Ordering::Relaxed);
    }

    pub(super) fn enable_destroy_observer() {
        *DESTROYED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Vec::new());
    }

    pub(super) fn take_destroyed() -> Vec<vesuvite_gpu_abi::QueryPoolHandle> {
        DESTROYED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    pub(super) fn destroyed_snapshot() -> Vec<vesuvite_gpu_abi::QueryPoolHandle> {
        DESTROYED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or_default()
    }

    pub(super) fn observe_destroy(pool: vesuvite_gpu_abi::QueryPoolHandle) -> bool {
        let mut guard = DESTROYED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(list) = guard.as_mut() {
            list.push(pool);
            true
        } else {
            false
        }
    }

    pub(super) fn set_alloc(f: Option<AllocFn>) {
        *ALLOC.lock().unwrap_or_else(|e| e.into_inner()) = f;
    }

    pub(super) fn create_pool(capacity: u32) -> Option<Option<vesuvite_gpu_abi::QueryPoolHandle>> {
        let mut guard = ALLOC.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_mut().map(|f| f(capacity))
    }

    pub(super) fn set_write(f: Option<WriteFn>) {
        *WRITE.lock().unwrap_or_else(|e| e.into_inner()) = f;
    }

    pub(super) fn write_timestamp(
        cmd: vesuvite_gpu_abi::CmdListHandle,
        pool: vesuvite_gpu_abi::QueryPoolHandle,
        index: u32,
    ) -> bool {
        let mut guard = WRITE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(f) = guard.as_mut() {
            f(cmd, pool, index);
            true
        } else {
            false
        }
    }

    pub(super) fn set_read(f: Option<ReadFn>) {
        *READ.lock().unwrap_or_else(|e| e.into_inner()) = f;
    }

    pub(super) fn has_reader() -> bool {
        READ.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    pub(super) fn read_timestamps(pool: vesuvite_gpu_abi::QueryPoolHandle, out: &mut [u64]) -> bool {
        let mut guard = READ.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_mut().is_some_and(|f| f(pool, out))
    }

    pub(super) fn set_period_ns(period: Option<f64>) {
        *PERIOD_NS.lock().unwrap_or_else(|e| e.into_inner()) = period;
    }

    pub(super) fn timestamp_period_ns() -> Option<f64> {
        *PERIOD_NS.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn set_current_frame(frame: Option<u64>) {
        *CURRENT_FRAME.lock().unwrap_or_else(|e| e.into_inner()) = frame;
    }

    pub(super) fn current_frame() -> Option<u64> {
        *CURRENT_FRAME.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn clear_all() {
        clear_tracy();
        QUEUE_CLOCK_CALLS.store(0, Ordering::Relaxed);
        *DESTROYED.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *ALLOC.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *WRITE.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *READ.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *PERIOD_NS.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *CURRENT_FRAME.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// The name of the time on a queue between its lists ([`between`]).
const BETWEEN: &str = "between lists";

pub(crate) mod late;
mod report;
pub(crate) mod order;
mod work;
#[cfg(test)]
mod work_tests;

use work::Mark;
#[allow(unused_imports)]
pub use report::*;

#[cfg(test)]
mod linux_tests {
    use super::*;

    pub(super) fn serial() -> std::sync::MutexGuard<'static, ()> {
        veprof_test_lock()
    }

    pub(super) fn clear(queue: usize) {
        SUMS[queue].lock().unwrap().take();
        *SPANS[queue].lock().unwrap() =
            Spans { spans: Vec::new(), reach: 0, last: Cow::Borrowed(""), submission: 0, kind: TitleQueue::Direct };
        *BY_KIND.lock().unwrap() = Default::default();
    }

    fn next_pool_index() -> u32 {
        static NEXT_POOL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(100);
        NEXT_POOL.fetch_add(1, Ordering::Relaxed)
    }

    pub(super) fn land(queue: usize, by: TitleQueue, m: &Marks, sent: Sending, sums: bool, rows: bool) {
        let diag = if sums { DiagMode::Forced } else { DiagMode::Off };
        emit_land_warnings(land_inner(queue, by, m, sent, 0, diag, rows));
    }

    fn land_flight(flight: &mut Flight, sums: bool, rows: bool) {
        let diag = if sums { DiagMode::Forced } else { DiagMode::Off };
        land_flight_inner(flight, diag, rows);
    }

    fn layers_landed_with(layers: &mut Vec<Layer>, run: usize, sent: Sending, sums: bool, rows: bool) {
        let diag = if sums { DiagMode::Forced } else { DiagMode::Off };
        layers_landed_inner(layers, run, sent, 0, diag, rows);
    }

    fn unread_marks_with_cap(pool: u32, capacity: u32, names: &[&'static str]) -> Marks {
        assert!(!names.is_empty());
        assert!(capacity as usize >= names.len() + 2);
        let mut s = Stamps::new_clean(vesuvite_gpu_abi::QueryPoolHandle::from_parts(pool, 1), capacity);
        assert!(s.write_first_mark(0, |_, _| {}));
        for i in 1..names.len() {
            assert!(s.write_next_mark(i as u32, |_, _| {}));
        }
        assert!(s.write_close(names.len() as u32, |_, _| {}));
        assert_eq!(s.state(), PoolState::PotentiallyLive);
        Marks {
            stamps: Some(s),
            marks: names.iter().map(|&n| Mark::named(None, Cow::Borrowed(n))).collect(),
            on: true,
            closed: names.len() + 1,
            probed: false,
            token: Some(WorkToken::acquire()),
            timed: true,
            timing_gen: mode_snapshot().generation,
            capture_id: 0,
            suppressed: false,
        }
    }

    fn closed_marks_with_cap(t: &[u64], names: &[&'static str], capacity: u32) -> Marks {
        assert_eq!(t.len(), names.len() + 1);
        let mut m = unread_marks_with_cap(next_pool_index(), capacity, names);
        let mut reader = |_: vesuvite_gpu_abi::QueryPoolHandle, out: &mut [u64]| {
            out.copy_from_slice(t);
            true
        };
        assert!(settle_and_read_marks(&mut m, Some(&mut reader)));
        assert_eq!(m.stamps.as_ref().unwrap().state(), PoolState::Clean);
        m
    }

    pub(super) fn closed_marks(t: &[u64], names: &[&'static str]) -> Marks {
        let cap = (t.len() as u32 + 1).max(LAYER_CAPACITY);
        closed_marks_with_cap(t, names, cap)
    }

    pub(super) fn sums(queue: usize) -> Vec<(String, u64, u64)> {
        let mut out: Vec<_> = SUMS[queue]
            .lock()
            .unwrap()
            .as_ref()
            .map(|s| s.iter().map(|(n, s)| (n.clone(), s.stretches, s.ticks)).collect())
            .unwrap_or_default();
        out.sort();
        out
    }

    pub(super) fn sent(submission: u64, clock: u64) -> Sending {
        Sending { submission, clock, ..Sending::default() }
    }

    #[test]
    fn a_closed_list_is_taken_at_its_send_and_landed_with_its_flight_with_no_wait() {
        let _g = serial();
        clear(crate::queues::GRAPHICS);
        let t = [100u64, 130, 190];
        let list = OnList::default();
        *list.marks() = unread_marks_with_cap(next_pool_index(), 4, &[START, "draws: a"]);
        list.key.store(9, Ordering::Relaxed);
        let taken = list.take_closed().expect("a closed recording goes with its flight");
        assert!(list.marks().marks.is_empty() && list.marks().stamps.is_none(), "the list records its next ones elsewhere");
        assert_eq!(list.key.load(Ordering::Relaxed), 0, "its next mark is taken whatever it is for");
        assert!(list.take_closed().is_none(), "nothing is taken twice");
        let mut flights = Flights::default();
        flights.sent(Flight {
            submission: 7,
            queue: crate::queues::GRAPHICS,
            sent: sent(1, 90),
            send_capture_id: 0,
            failed: false,
            lists: vec![(0, taken)],
            layers: Vec::new(),
        });
        assert!(sums(crate::queues::GRAPHICS).is_empty(), "nothing is read before the flight lands");
        assert!(flights.take(6).is_none(), "another submission's landing lands nothing of it");
        let mut flight = flights.take(7).expect("the flight lands once");
        read_flight(&mut flight, |_, out| {
            out.copy_from_slice(&t);
            true
        });
        for (_, m) in &flight.lists {
            land(flight.queue, TitleQueue::Direct, m, flight.sent, true, false);
        }
        assert!(flights.take(7).is_none());
        assert_eq!(
            sums(crate::queues::GRAPHICS),
            vec![("draws: a".to_owned(), 1, 60), (START.to_owned(), 1, 30)]
        );
        let spans = SPANS[crate::queues::GRAPHICS].lock().unwrap();
        assert_eq!((spans.spans.len(), spans.spans[0].start, spans.spans[0].end), (1, 100, 190));
        assert_eq!(spans.spans[0].sent.clock, 90);
        drop(spans);
        spare(flight);
        let spare_guard = SPARE_STAMPS.lock().unwrap();
        assert!(
            spare_guard.tracy.iter().all(|s| s.capacity() == TRACY_LIST_CAPACITY)
                && spare_guard.timing.iter().all(|s| s.capacity() == TIMING_LIST_CAPACITY),
            "only list-sized timestamps are kept for other recordings"
        );
    }

    fn unread_marks(pool: u32, names: &[&'static str]) -> Marks {
        unread_marks_with_cap(pool, (names.len() as u32 + 2).max(LAYER_CAPACITY), names)
    }

    fn unread_flight(lists: Vec<(usize, Marks)>, layers: Vec<Layer>) -> Flight {
        Flight { submission: 1, queue: crate::queues::GRAPHICS, sent: sent(1, 0), send_capture_id: 0, failed: false, lists, layers }
    }

    #[test]
    fn a_landed_flight_reads_each_recordings_closed_timestamps_from_the_host_with_no_resolve() {
        let _g = serial();
        let g = crate::queues::GRAPHICS;
        clear(g);
        let layer = Layer { list: 0, zones: OnList::default(), queue: g, ahead: true, at: Some(0), sent: sent(9, 0) };
        *layer.zones.marks() = unread_marks(30, &["layer: x"]);
        let mut flight = unread_flight(vec![(0, unread_marks(10, &[START, "draws: a"])), (1, unread_marks(20, &["cs b"]))], vec![layer]);
        let mut reads = Vec::new();
        read_flight(&mut flight, |pool, out| {
            reads.push((pool.index(), out.len()));
            for (i, t) in out.iter_mut().enumerate() {
                *t = u64::from(pool.index()) * 100 + 10 * i as u64;
            }
            true
        });
        assert_eq!(reads, vec![(10, 3), (20, 2), (30, 2)], "one read per recording, of its closed stamps only, lists then layers");
        land_flight(&mut flight, true, false);
        assert_eq!(
            sums(g),
            vec![
                ("cs b".to_owned(), 1, 10),
                ("draws: a".to_owned(), 1, 10),
                ("layer: x".to_owned(), 1, 10),
                (START.to_owned(), 1, 10)
            ]
        );
        SPARE.lock().unwrap().clear();
        clear(g);
    }

    #[test]
    fn a_recording_whose_host_read_fails_lands_nothing_and_the_others_still_land() {
        let _g = serial();
        let g = crate::queues::GRAPHICS;
        clear(g);
        let mut flight = unread_flight(vec![(0, unread_marks(10, &["draws: a"])), (1, unread_marks(20, &["cs b"]))], Vec::new());
        read_flight(&mut flight, |pool, out| {
            out.copy_from_slice(&[100, 150]);
            pool.index() != 10
        });
        assert_eq!(flight.lists[0].1.closed, 0, "its stamps were not read");
        land_flight(&mut flight, true, false);
        assert_eq!(sums(g), vec![("cs b".to_owned(), 1, 50)]);
        clear(g);
    }

    #[test]
    fn an_open_recording_and_an_empty_flight_read_nothing_and_a_failed_flight_is_read_to_free_its_slots() {
        let mut open = unread_marks(10, &["draws: a"]);
        open.closed = 0;
        let mut flight = unread_flight(vec![(0, open)], Vec::new());
        read_flight(&mut flight, |_, _| panic!("an open recording has nothing to read"));
        read_flight(&mut unread_flight(Vec::new(), Vec::new()), |_, _| panic!("no recording, no read"));
        let mut failed = unread_flight(vec![(0, unread_marks(10, &["draws: a"]))], Vec::new());
        failed.failed = true;
        let mut read = 0;
        read_flight(&mut failed, |_, _| {
            read += 1;
            true
        });
        assert_eq!(read, 1, "a failed flight's slots are freed by a read nobody lands");
    }

    #[test]
    fn unwritten_or_backwards_stamps_are_skipped_and_counted_not_summed() {
        let _g = serial();
        let queue = crate::queues::GRAPHICS;
        clear(queue);
        READ_BACKS[queue].lock().unwrap().ticks = 0;
        let before = SKIPPED.load(Ordering::Relaxed);
        let huge = 1_796_000_000_000_000_000u64;
        let t = [huge, 0, huge + 40, huge + 30, huge + 90];
        let m = closed_marks(&t, &[START, "draws: a", "draws: b", "draws: c"]);
        land(queue, TitleQueue::Direct, &m, sent(1, 0), true, false);
        assert_eq!(sums(queue), vec![("draws: c".to_owned(), 1, 60)], "only the stretch between two written, ordered stamps");
        assert_eq!(SKIPPED.load(Ordering::Relaxed) - before, 3, "the two stretches around the zero and the backwards one");
        let spans = SPANS[queue].lock().unwrap();
        assert_eq!((spans.spans.len(), spans.spans[0].start, spans.spans[0].end), (1, huge, huge + 90));
        drop(spans);
        clear(queue);
    }

    #[test]
    fn a_list_whose_first_or_last_stamp_is_unwritten_gives_no_span() {
        let _g = serial();
        let queue = crate::queues::GRAPHICS;
        clear(queue);
        let before = SKIPPED.load(Ordering::Relaxed);
        let t = [0u64, 10, 20];
        land(queue, TitleQueue::Direct, &closed_marks(&t, &[START, "draws: a"]), sent(1, 0), true, false);
        let t = [5u64, 10, 0];
        land(queue, TitleQueue::Direct, &closed_marks(&t, &[START, "draws: a"]), sent(1, 0), true, false);
        assert!(SPANS[queue].lock().unwrap().spans.is_empty(), "no span starts or ends at 0");
        assert!(sums(queue).iter().all(|(_, _, ticks)| *ticks <= 10), "no stretch holds an absolute clock");
        assert_eq!(SKIPPED.load(Ordering::Relaxed) - before, 4, "one stretch and one span of each list");
        clear(queue);
    }

    #[test]
    fn an_open_or_unmarked_recording_goes_with_no_flight() {
        let _g = serial();
        let list = OnList::default();
        assert!(list.take_closed().is_none(), "no marks");
        let mut s = Stamps::new_clean(vesuvite_gpu_abi::QueryPoolHandle::from_parts(next_pool_index(), 1), LAYER_CAPACITY);
        assert!(s.write_first_mark(0, |_, _| {}));
        *list.marks() = Marks {
            stamps: Some(s),
            marks: vec![Mark::named(None, Cow::Borrowed(START))],
            on: true,
            closed: 0,
            probed: false,
            token: Some(WorkToken::acquire()),
            timed: true,
            timing_gen: mode_snapshot().generation,
            capture_id: 0,
            suppressed: false,
        };
        assert!(list.take_closed().is_none(), "recorded and not closed");
        assert_eq!(list.marks().marks.len(), 1, "an open recording keeps its marks");
    }

    #[test]
    fn a_failed_flight_lands_nothing_and_gives_its_timestamps_back_only_once_the_card_is_done() {
        let _g = serial();
        let mut flights = Flights::default();
        let flight = |submission| Flight {
            submission,
            queue: crate::queues::GRAPHICS,
            sent: Sending::default(),
            send_capture_id: 0,
            failed: false,
            lists: vec![(0, unread_marks(next_pool_index(), &[START]))],
            layers: Vec::new(),
        };
        flights.sent(flight(1));
        flights.sent(flight(2));
        flights.sent(Flight { lists: Vec::new(), ..flight(3) });
        assert_eq!(flights.0.len(), 2, "a flight of lists with no marks is not kept");
        assert!(flights.failed(1, false).is_none(), "the card may still run what was sent");
        let mut f1 = flights.take(1).expect("landed at its reap");
        assert!(f1.failed, "its timestamps are a former run's");
        f1.mark_all_settled_unread();
        drop(f1);
        let mut f2 = flights.failed(2, true).expect("settled: done at once");
        assert_eq!(f2.submission, 2);
        f2.mark_all_settled_unread();
        drop(f2);
        assert!(flights.0.is_empty());
    }

    fn layer_of(t: &[u64], name: &'static str, at: Option<usize>, ahead: bool, sent: Sending) -> Layer {
        let zones = OnList::default();
        *zones.marks() = closed_marks_with_cap(t, &[name], LAYER_CAPACITY);
        Layer { list: 0, zones, queue: crate::queues::GRAPHICS, ahead, at, sent }
    }

    fn kind_ticks(queue: usize, kind: TitleQueue, class: report::Class) -> u64 {
        BY_KIND.lock().unwrap()[queue][kind as usize][class as usize].ticks
    }

    #[test]
    fn card_time_is_summed_by_the_titles_queue_and_class_of_work() {
        let _g = serial();
        let g = crate::queues::GRAPHICS;
        clear(g);
        let direct = [10u64, 20, 50, 55, 65];
        let names = ["draws: a + b", "cs c", START, "layer: DLSS upscaling"];
        land(g, TitleQueue::Direct, &closed_marks(&direct, &names), sent(1, 0), true, false);
        let compute = [100u64, 110];
        land(g, TitleQueue::Compute, &closed_marks(&compute, &["dispatches"]), sent(2, 0), true, false);
        assert_eq!(kind_ticks(g, TitleQueue::Direct, report::Class::Draws), 10);
        assert_eq!(kind_ticks(g, TitleQueue::Direct, report::Class::Compute), 30);
        assert_eq!(kind_ticks(g, TitleQueue::Direct, report::Class::ListStart), 5);
        assert_eq!(kind_ticks(g, TitleQueue::Direct, report::Class::Layer), 10);
        assert_eq!(kind_ticks(g, TitleQueue::Compute, report::Class::Compute), 10);
        assert_eq!(kind_ticks(g, TitleQueue::Compute, report::Class::Draws), 0, "one kind's work is not another's");
        let text = report::class_text(&BY_KIND.lock().unwrap(), &[Some(1000), None, None], 1.0, &[0.0; report::CLASSES]);
        let text = text.expect("something ran");
        assert!(text.contains("direct queue 55.00 ms") && text.contains("compute queue 10.00 ms"), "{text}");
        assert!(text.contains("all queues 65.00 ms"), "{text}");
        clear(g);
        assert!(report::class_text(&BY_KIND.lock().unwrap(), &[Some(1000); QUEUES], 1.0, &[0.0; report::CLASSES]).is_none());
    }

    #[test]
    fn a_flight_lands_its_layers_among_its_lists_and_counts_them_as_layer_time() {
        let _g = serial();
        let g = crate::queues::GRAPHICS;
        clear(g);
        let (l0, l2) = ([100u64, 140], [300u64, 340]);
        let (ahead, among, behind) = ([10u64, 30], [200u64, 220], [400u64, 450]);
        let layers = vec![
            layer_of(&ahead, "layer: texture uploads", Some(0), true, sent(9, 5)),
            layer_of(&among, "layer: preludes", Some(2), false, Sending::default()),
            layer_of(&behind, "layer: copies back behind the lists", Some(3), false, Sending::default()),
        ];
        let mut flight = Flight {
            submission: 5,
            queue: g,
            sent: Sending { kind: TitleQueue::Compute, ..sent(5, 50) },
            send_capture_id: 0,
            failed: false,
            lists: vec![(0, closed_marks(&l0, &["cs a"])), (2, closed_marks(&l2, &["draws: a"]))],
            layers,
        };
        land_flight(&mut flight, true, false);
        assert!(flight.layers.is_empty(), "all layers landed");
        assert_eq!(kind_ticks(g, TitleQueue::Layer, report::Class::Layer), 20 + 20 + 50);
        assert_eq!(kind_ticks(g, TitleQueue::Compute, report::Class::Compute), 40);
        assert_eq!(kind_ticks(g, TitleQueue::Compute, report::Class::Draws), 40, "the flight's kind is the title's queue");
        let spans = SPANS[g].lock().unwrap();
        assert_eq!(spans.spans.len(), 5, "each list and each layer is a span");
        assert_eq!(spans.spans.iter().filter(|s| s.sent.submission == 9).count(), 1, "a layer sent ahead keeps its own send");
        drop(spans);
        SPARE.lock().unwrap().clear();
        clear(g);
    }

    #[test]
    fn layers_land_only_before_the_list_of_their_place() {
        let _g = serial();
        let t = [1u64, 2];
        let mut layers: Vec<Layer> =
            [Some(0), Some(1), Some(1), Some(3)].map(|at| layer_of(&t, "layer: x", at, false, Sending::default())).into();
        layers_landed_with(&mut layers, 0, Sending::default(), false, false);
        assert_eq!(layers.len(), 3);
        layers_landed_with(&mut layers, 1, Sending::default(), false, false);
        assert_eq!(layers.len(), 1, "both of place 1 landed");
        layers_landed_with(&mut layers, usize::MAX, Sending::default(), false, false);
        assert!(layers.is_empty());
        SPARE.lock().unwrap().clear();
    }

    #[test]
    fn veprof_settled_failure_destroys_unreset_pools() {
        let mut h = VeprofHarness::new();
        h.set_env_mode(None);
        set_live_card_times(true).unwrap();
        let allocs = h.install_fake_pool_alloc();
        let reads = Arc::new(AtomicU64::new(0));
        let reads_ref = Arc::clone(&reads);
        test_hooks::set_read(Some(Box::new(move |_, _| {
            reads_ref.fetch_add(1, Ordering::Relaxed);
            true
        })));
        let cmd_layer = vesuvite_gpu_abi::CmdListHandle::from_parts(10, 1);
        layer_on(crate::queues::GRAPHICS, cmd_layer, true, "layer: only");
        layer_close(cmd_layer);
        flight_sent_zones(11, crate::queues::GRAPHICS, sent(11, 0), &[], true);
        let layer_only_pool = allocs.lock().unwrap()[0].0;
        assert_eq!(h.live_tokens(), 1);
        flight_failed(11, true);
        flight_failed(11, true);
        flight_landed(11);
        assert_eq!(reads.load(Ordering::Relaxed), 0);
        assert_eq!(h.destroyed(), vec![layer_only_pool]);
        assert!(h.quarantined().is_empty());
        assert_eq!(h.spare_layers_len(), 0);
        assert_eq!(h.live_tokens(), 0);
        test_hooks::take_destroyed();

        let list = OnList::default();
        let cmd_list = vesuvite_gpu_abi::CmdListHandle::from_parts(11, 1);
        let cmd_mix = vesuvite_gpu_abi::CmdListHandle::from_parts(12, 1);
        mark_on(cmd_list, &list, 1, || Cow::Borrowed("draws: mixed"));
        close_on(cmd_list, &list);
        layer_on(crate::queues::GRAPHICS, cmd_mix, false, "layer: mixed");
        layer_close(cmd_mix);
        flight_sent_zones(12, crate::queues::GRAPHICS, sent(12, 0), &[&list], true);
        let mix_list_pool = allocs.lock().unwrap()[1].0;
        let mix_layer_pool = allocs.lock().unwrap()[2].0;
        assert_eq!(h.live_tokens(), 2);
        flight_failed(12, true);
        flight_failed(12, true);
        assert_eq!(reads.load(Ordering::Relaxed), 0);
        let mut destroyed = h.destroyed();
        destroyed.sort_by_key(|p| p.index());
        let mut expected = vec![mix_list_pool, mix_layer_pool];
        expected.sort_by_key(|p| p.index());
        assert_eq!(destroyed, expected);
        assert!(h.quarantined().is_empty());
        assert_eq!(h.spare_stamps_counts(), (0, 0));
        assert_eq!(h.spare_layers_len(), 0);
        assert!(sums(crate::queues::GRAPHICS).is_empty());
        assert_eq!(h.live_tokens(), 0);
    }

    #[test]
    fn nothing_to_run_is_attributed_to_the_submissions_around_it_and_the_work_before_it() {
        let _g = serial();
        let q = crate::queues::GRAPHICS;
        clear(q);
        let first = Sending { kind: TitleQueue::Direct, ..sent(1, 0) };
        let (before, next) = (TitleQueue::Direct as usize, TitleQueue::Compute as usize);
        let third = Sending { kind: TitleQueue::Compute, ..sent(3, 260) };
        land(q, TitleQueue::Direct, &closed_marks(&[100, 200], &["draws: a"]), first, true, false);
        land(q, TitleQueue::Compute, &closed_marks(&[300, 310], &["cs b"]), third, true, false);
        let gaps = between(q, 0);
        assert_eq!((gaps.unsent.ticks, gaps.sent.ticks), (60, 40), "from 200 to its send at 260, then to its start");
        assert_eq!(gaps.starved[before][next].ticks, 60);
        assert_eq!(gaps.starved_after.get("draws: a").map(|s| s.ticks), Some(60));
        let text = report::starved_text("", &gaps.starved, gaps.starved_after, 1000, 2.0);
        assert_eq!(text.len(), 2, "{text:?}");
        assert!(text[0].starts_with("direct then compute 30.000 ms") && text[1].starts_with("after draws: a "), "{text:?}");
        clear(q);
    }

    #[test]
    fn each_queue_sums_what_ran_on_it_and_the_time_between_its_lists() {
        let _g = serial();
        let queues = [crate::queues::GRAPHICS, crate::queues::COMPUTE, COPY];
        for q in queues {
            clear(q);
        }
        assert_eq!(queues.map(|q| queue_of([vesuvite_gpu_abi::QueueKind::Graphics, vesuvite_gpu_abi::QueueKind::Compute, vesuvite_gpu_abi::QueueKind::Copy][q])), queues);
        let g = [[1u64, 11], [31, 51]];
        let c = [[5u64, 25]];
        let k = [[40u64, 44], [46, 48]];
        let gm: Vec<Marks> = g.iter().map(|t| closed_marks(t, &["draws: g"])).collect();
        let cm: Vec<Marks> = c.iter().map(|t| closed_marks(t, &["compute: c"])).collect();
        let km: Vec<Marks> = k.iter().map(|t| closed_marks(t, &["copies: k"])).collect();
        for (q, marks, submission) in [(queues[0], &gm, 1), (queues[1], &cm, 2), (queues[2], &km, 3)] {
            for m in marks {
                land(q, TitleQueue::of_row(q), m, sent(submission, 0), true, false);
            }
        }
        assert_eq!(sums(queues[0]), vec![("draws: g".to_owned(), 2, 30)]);
        assert_eq!(sums(queues[1]), vec![("compute: c".to_owned(), 1, 20)]);
        assert_eq!(sums(queues[2]), vec![("copies: k".to_owned(), 2, 6)]);
        let between_graphics = between(queues[0], 0);
        assert_eq!((between_graphics.all.ticks, between_graphics.inside.ticks), (20, 20), "lists of one submission");
        let between_copy = between(queues[2], 0);
        assert_eq!(between_copy.all.ticks, 2, "the copy queue's own idle, not the other queues' work");
        assert_eq!(between(queues[1], 0).all.stretches, 0);
        for q in queues {
            clear(q);
        }
    }

    #[test]
    fn veprof_shader_timings_noop_when_not_recording() {
        let _h = VeprofHarness::new();
        assert!(!vesuvite_perf_format::is_recording());
        assert_eq!(OPEN_CAPTURE_ID.load(Ordering::Relaxed), 0);
        flush_veprof_shader_timings(1);
        assert!(TIMING_WINDOW.lock().unwrap().is_none());
    }

    #[test]
    fn veprof_vk_telemetry_provider_round_trip() {
        let _h = VeprofHarness::new();
        register_vk_telemetry_provider(Box::new(|id| {
            (id == 42).then(|| VkSubsystemTelemetry {
                gpu_name: "Test GPU".to_owned(),
                driver_name: "Test Driver".to_owned(),
                driver_version: "560.35".to_owned(),
                vulkan_version: "1.3.289".to_owned(),
                ..Default::default()
            })
        }));
        assert!(poll_vk_telemetry(7).is_none());
        let polled = poll_vk_telemetry(42).expect("provider registered");
        assert_eq!(polled.gpu_name, "Test GPU");
        assert_eq!(polled.driver_name, "Test Driver");
        assert_eq!(polled.driver_version, "560.35");
        assert_eq!(polled.vulkan_version, "1.3.289");
        *VK_TELEMETRY_PROVIDER.lock().unwrap_or_else(|e| e.into_inner()) = None;
        assert!(poll_vk_telemetry(42).is_none());
    }

    /// Lands one list `[start, end]` sent as `sent` on the graphics queue.
    fn land_span(start: u64, end: u64, sent: Sending) {
        land(crate::queues::GRAPHICS, TitleQueue::Direct, &closed_marks(&[start, end], &["cs x"]), sent, true, false);
    }

    fn called(submission: u64, clock: u64, entered: u64) -> Sending {
        Sending { entered, ..sent(submission, clock) }
    }

    fn released(submission: u64, clock: u64, held_at: u64) -> Sending {
        Sending { origin: SendOrigin::ReleasedPart, held_at, clock_hz: MHZ, ..sent(submission, clock) }
    }

    #[test]
    fn an_entered_call_splits_unsent_into_before_and_inside() {
        let _g = serial();
        let g = crate::queues::GRAPHICS;
        clear(g);
        land_span(100, 200, sent(1, 0));
        land_span(300, 310, called(3, 260, 230));
        let gaps = between(g, 0);
        assert_eq!((gaps.unsent.ticks, gaps.sent.ticks), (60, 40));
        assert_eq!((gaps.before_call.ticks, gaps.inside_call.ticks), (30, 30), "entered at 230 of 200..260");
        assert_eq!((gaps.held_part.ticks, gaps.entry_unread.ticks), (0, 0));
        clear(g);
    }

    #[test]
    fn a_missing_entry_counts_as_entry_not_read() {
        let _g = serial();
        let g = crate::queues::GRAPHICS;
        clear(g);
        land_span(100, 200, sent(1, 0));
        land_span(300, 310, called(3, 260, 0));
        let gaps = between(g, 0);
        assert_eq!(gaps.entry_unread.ticks, 60);
        assert_eq!((gaps.before_call.ticks, gaps.inside_call.ticks, gaps.held_part.ticks), (0, 0, 0));
        clear(g);
    }

    #[test]
    fn a_released_part_is_a_held_part_whatever_its_entry() {
        let _g = serial();
        let g = crate::queues::GRAPHICS;
        clear(g);
        land_span(100, 200, sent(1, 0));
        land_span(300, 310, Sending { entered: 230, ..released(3, 260, 150) });
        let gaps = between(g, 0);
        assert_eq!(gaps.held_part.ticks, 60);
        assert_eq!((gaps.before_call.ticks, gaps.inside_call.ticks, gaps.entry_unread.ticks), (0, 0, 0));
        clear(g);
    }

    #[test]
    fn a_nested_call_restores_the_outer_entry_and_origin() {
        let outer = enter_at((0, 10));
        {
            let _release = releasing((0, 5));
            assert_eq!((ORIGIN.get(), HELD_AT.get(), ENTERED.get()), (SendOrigin::ReleasedPart, (0, 5), (0, 10)));
            {
                let _inner = enter_at((0, 20));
                assert_eq!((ORIGIN.get(), ENTERED.get()), (SendOrigin::TitleCall, (0, 20)), "a call's sends are its own");
            }
            assert_eq!((ORIGIN.get(), ENTERED.get()), (SendOrigin::ReleasedPart, (0, 10)));
            let _again = releasing((0, 7));
            assert_eq!(HELD_AT.get(), (0, 7));
        }
        assert_eq!((ORIGIN.get(), HELD_AT.get(), ENTERED.get()), (SendOrigin::TitleCall, UNSTAMPED, (0, 10)));
        drop(outer);
        assert_eq!((ORIGIN.get(), ENTERED.get()), (SendOrigin::TitleCall, UNSTAMPED));
    }

    #[test]
    fn a_released_part_never_consumes_the_calls_entry_and_restores_origin() {
        let _call = enter_at((0, 50));
        let part = {
            let _release = releasing((0, 40));
            Sending::at(0, TitleQueue::Direct, 90, MHZ)
        };
        assert_eq!((part.origin, part.entered, part.held_at), (SendOrigin::ReleasedPart, 0, 40));
        assert_eq!(ENTERED.get(), (0, 50), "the entry stays for the call's own send");
        let own = Sending::at(0, TitleQueue::Direct, 95, MHZ);
        assert_eq!((own.origin, own.entered, own.held_at), (SendOrigin::TitleCall, 50, 0));
    }

    #[test]
    fn an_entry_is_consumed_once() {
        let _call = enter_at((0, 50));
        assert_eq!(Sending::at(0, TitleQueue::Direct, 60, MHZ).entered, 50);
        assert_eq!(Sending::at(0, TitleQueue::Direct, 70, MHZ).entered, 0, "a second send in one call has none");
        let none = enter_at((0, 0));
        assert_eq!(Sending::at(0, TitleQueue::Direct, 80, MHZ).entered, 0, "a clock not read is no entry");
        drop(none);
    }

    #[test]
    fn unsent_sub_buckets_add_up_to_unsent_ticks() {
        let _g = serial();
        let g = crate::queues::GRAPHICS;
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = |bound: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % bound
        };
        for _ in 0..200 {
            clear(g);
            let mut at = 100;
            land_span(at, at + 10, sent(1, 0));
            at += 10;
            for submission in 2..40 {
                let start = at + 1 + next(60);
                let clock = (at + next(70)).saturating_sub(next(10)).max(1);
                let entered = if next(4) == 0 { 0 } else { at.saturating_sub(10) + next(90) };
                let sent = match next(3) {
                    0 => released(submission, clock, 1 + next(200)),
                    _ => called(submission, clock, entered),
                };
                let end = start + 1 + next(20);
                land_span(start, end, sent);
                at = end;
            }
            let gaps = between(g, 0);
            let parts = [gaps.before_call, gaps.inside_call, gaps.held_part, gaps.entry_unread];
            assert_eq!(parts.iter().map(|s| s.ticks).sum::<u64>(), gaps.unsent.ticks);
            assert!(gaps.unsent.ticks > 0);
        }
        clear(g);
    }

    const MHZ: u64 = 1_000_000;

    fn held(count: u64, total_ns: u64, max_ns: u64) -> HeldFor {
        HeldFor { count, total_ns, max_ns }
    }

    #[test]
    fn held_for_counts_every_sent_released_batch() {
        let _g = serial();
        let _held = HELD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        take_held_for();
        note_held(&released(1, 150, 100));
        note_held(&released(2, 400, 300));
        note_held(&released(3, 90, 100));
        note_held(&released(4, 500, 0));
        note_held(&called(5, 900, 0));
        assert_eq!(take_held_for(), held(2, 150_000, 100_000), "two held 50 and 100 µs; unread, backwards and calls count nothing");
        assert_eq!(take_held_for(), HeldFor::default(), "the report resets it");
    }

    #[test]
    fn a_hold_is_measured_at_its_queues_rate_when_sent() {
        let _g = serial();
        let _held = HELD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        take_held_for();
        note_held(&Sending { clock_hz: 1_000, ..released(1, 160, 100) });
        note_held(&Sending { clock_hz: 0, ..released(2, 300, 100) });
        assert_eq!(take_held_for(), held(1, 60_000_000, 60_000_000), "60 ticks at 1 kHz; zero rate counts nothing");
    }

    #[test]
    fn a_valid_sample_survives_when_a_later_clock_read_is_unavailable() {
        let _g = serial();
        let _held = HELD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        take_held_for();
        assert!(queue_clock(0).is_none(), "no live clock at flight_sent time");
        let part = {
            let _release = releasing((0, 100));
            Sending::at(0, TitleQueue::Direct, 160, 1_000)
        };
        flight_sent_inner(part.submission, 0, part, &[]);
        assert_eq!(take_held_for(), held(1, 60_000_000, 60_000_000), "uses clock_hz captured in Sending");
    }

    #[test]
    fn a_take_never_splits_a_sample() {
        let _g = serial();
        let _held = HELD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        take_held_for();
        let sends = std::thread::spawn(|| {
            for i in 0..2_000 {
                note_held(&released(i, 110, 100));
            }
        });
        let mut all = HeldFor::default();
        while !sends.is_finished() {
            let taken = take_held_for();
            assert_eq!(taken.total_ns, taken.count * 10_000, "{taken:?}");
            assert!(taken.count == 0 || taken.max_ns == 10_000, "{taken:?}");
            all.count += taken.count;
        }
        sends.join().unwrap();
        all.count += take_held_for().count;
        assert_eq!(all.count, 2_000);
    }

    #[test]
    fn a_refused_released_submit_adds_no_held_for_sample() {
        let _g = serial();
        let _held = HELD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        take_held_for();
        let part = {
            let _release = releasing((0, 40));
            Sending::at(0, TitleQueue::Direct, 90, MHZ)
        };
        assert_eq!((part.origin, part.held_at, part.clock, part.clock_hz), (SendOrigin::ReleasedPart, 40, 90, MHZ));
        assert_eq!(take_held_for(), HeldFor::default(), "only flight_sent, after a send, counts it");
        flight_sent_inner(part.submission, 0, part, &[]);
        assert_eq!(take_held_for(), held(1, 50_000, 50_000));
    }

    static CAPTURED_WARNINGS: Mutex<Vec<(u64, &'static str)>> = Mutex::new(Vec::new());

    fn record_test_warning(id: u64, msg: &'static str) {
        CAPTURED_WARNINGS.lock().unwrap_or_else(|e| e.into_inner()).push((id, msg));
    }

    pub(super) fn take_test_warnings() -> Vec<(u64, &'static str)> {
        std::mem::take(&mut *CAPTURED_WARNINGS.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn clear_global_cardzone_state() {
        let mut leftover_flights = std::mem::take(&mut flights().0);
        for f in &mut leftover_flights {
            f.mark_all_settled_unread();
        }
        drop(leftover_flights);
        let leftover_present: Vec<SubmittedPresentLayer> = {
            let mut guard = PRESENT_LAYERS.lock().unwrap_or_else(|e| e.into_inner());
            OUTSTANDING_PRESENT.store(0, Ordering::Relaxed);
            guard.take().map(|m| m.into_values().collect()).unwrap_or_default()
        };
        for entry in leftover_present {
            if let Some(s) = entry.layer.zones.marks().stamps.as_mut() {
                s.mark_settled_unread();
            }
            drop(entry);
        }
        SENT.with(|cell| {
            let mut slot = cell.borrow_mut();
            slot.sending = Sending::default();
            slot.token = None;
        });
        let leftover_layers = LAYERS.with(|l| std::mem::take(&mut *l.borrow_mut()));
        for layer in leftover_layers {
            if let Some(s) = layer.zones.marks().stamps.as_mut() {
                s.mark_settled_unread();
            }
            drop(layer);
        }
        let leftover_spare_layers = std::mem::take(&mut *SPARE.lock().unwrap_or_else(|e| e.into_inner()));
        drop(leftover_spare_layers);
        let leftover_spare_stamps = std::mem::take(&mut *SPARE_STAMPS.lock().unwrap_or_else(|e| e.into_inner()));
        drop(leftover_spare_stamps);
        QUARANTINED_POOLS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let stale_capture_id = {
            let mut guard = TIMING_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
            OPEN_CAPTURE_ID.store(0, Ordering::Release);
            guard.take().map(|w| w.id)
        };
        if let Some(id) = stale_capture_id {
            crate::host::end_veprof_host(id);
        }
        *VK_TELEMETRY_PROVIDER.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *CAPTURE_WARNING.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *WARNED_CAPTURE.lock().unwrap_or_else(|e| e.into_inner()) = (0, 0);
        CAPTURED_WARNINGS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let _gate = DIAG_GATE.lock().unwrap_or_else(|e| e.into_inner());
        clear_diagnostic_reports_locked();
    }

    pub(super) struct VeprofHarness {
        saved_mode: u64,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl VeprofHarness {
        pub(super) fn new() -> Self {
            let lock = veprof_test_lock();
            let saved_mode = CARD_MODE.load(Ordering::Acquire);
            test_hooks::clear_all();
            clear_global_cardzone_state();
            test_hooks::enable_destroy_observer();
            register_capture_warning(record_test_warning);
            Self { saved_mode, _lock: lock }
        }

        pub(super) fn set_env_mode(&mut self, val: Option<&str>) {
            let (effective, env_locked) = parse_card_times_env(val.map(OsStr::new));
            let w = pack_mode(MODE_INHERIT, effective, env_locked, 1);
            CARD_MODE.store(w, Ordering::Release);
            sync_live_enabled_bit(effective || tracy_on());
        }

        pub(super) fn install_fake_pool_alloc(&self) -> Arc<Mutex<Vec<(vesuvite_gpu_abi::QueryPoolHandle, u32)>>> {
            let log = Arc::new(Mutex::new(Vec::new()));
            let log_ref = Arc::clone(&log);
            test_hooks::set_alloc(Some(Box::new(move |cap| {
                let handle = vesuvite_gpu_abi::QueryPoolHandle::from_parts(next_pool_index(), 1);
                log_ref.lock().unwrap().push((handle, cap));
                Some(handle)
            })));
            log
        }

        pub(super) fn install_fake_writer(&self) -> Arc<Mutex<Vec<(vesuvite_gpu_abi::CmdListHandle, vesuvite_gpu_abi::QueryPoolHandle, u32)>>> {
            let log = Arc::new(Mutex::new(Vec::new()));
            let log_ref = Arc::clone(&log);
            test_hooks::set_write(Some(Box::new(move |cmd, pool, idx| {
                log_ref.lock().unwrap().push((cmd, pool, idx));
            })));
            log
        }

        fn live_tokens(&self) -> u64 {
            LIVE_WORK.load(Ordering::Relaxed) & LIVE_COUNT_MASK
        }

        fn outstanding_present(&self) -> u64 {
            OUTSTANDING_PRESENT.load(Ordering::Relaxed)
        }

        fn quarantined(&self) -> Vec<vesuvite_gpu_abi::QueryPoolHandle> {
            QUARANTINED_POOLS.lock().unwrap().clone()
        }

        fn destroyed(&self) -> Vec<vesuvite_gpu_abi::QueryPoolHandle> {
            test_hooks::destroyed_snapshot()
        }

        fn spare_stamps_counts(&self) -> (usize, usize) {
            let s = SPARE_STAMPS.lock().unwrap();
            (s.tracy.len(), s.timing.len())
        }

        fn spare_layers_len(&self) -> usize {
            SPARE.lock().unwrap().len()
        }
    }

    impl Drop for VeprofHarness {
        fn drop(&mut self) {
            clear_global_cardzone_state();
            test_hooks::clear_all();
            CARD_MODE.store(self.saved_mode, Ordering::Release);
            let effective = self.saved_mode & MODE_EFFECTIVE != 0;
            sync_live_enabled_bit(effective || vesuvite_tracy::ON);
        }
    }

    struct TempVeprofDir {
        dir: std::path::PathBuf,
    }

    impl TempVeprofDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("vesuvite_cardzones_{tag}_{}_{}", std::process::id(), n));
            std::fs::create_dir_all(&dir).expect("create temp veprof dir");
            Self { dir }
        }

        fn file(&self, name: &str) -> std::path::PathBuf {
            self.dir.join(name)
        }
    }

    impl Drop for TempVeprofDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn test_fault_noop(_: vesuvite_perf_format::recorder::CaptureError) {}

    pub(super) fn open_timing_window_direct(id: u64) {
        let mut guard = TIMING_WINDOW.lock().unwrap();
        *guard = Some(TimingWindow::new(id));
        OPEN_CAPTURE_ID.store(id, Ordering::Release);
    }

    #[test]
    fn veprof_mode_preserves_env_and_tracy() {
        let mut h = VeprofHarness::new();
        let allocs = h.install_fake_pool_alloc();
        let writes = h.install_fake_writer();
        let cmd = vesuvite_gpu_abi::CmdListHandle::from_parts(1, 1);

        h.set_env_mode(None);
        test_hooks::set_tracy(false, false);
        assert_eq!(card_times_mode(), (false, false));
        assert!(!times());
        assert!(!on());
        assert!(!draws_by_pipeline());
        let g0 = mode_snapshot().generation;
        set_live_card_times(false).unwrap();
        assert_eq!(mode_snapshot().generation, g0);
        set_live_card_times(true).unwrap();
        assert_eq!(card_times_mode(), (true, false));
        assert!(times() && on() && draws_by_pipeline());
        let g1 = mode_snapshot().generation;
        assert_ne!(g1, g0);
        set_live_card_times(true).unwrap();
        assert_eq!(mode_snapshot().generation, g1);
        set_live_card_times(false).unwrap();
        assert_eq!(card_times_mode(), (false, false));
        assert_ne!(mode_snapshot().generation, g1);

        h.set_env_mode(Some(""));
        assert_eq!(card_times_mode(), (false, false));
        assert!(set_live_card_times(true).is_ok());
        assert_eq!(card_times_mode(), (true, false));

        h.set_env_mode(Some("0"));
        assert_eq!(card_times_mode(), (false, true));
        assert!(set_live_card_times(true).is_err());
        assert_eq!(card_times_mode(), (false, true));

        h.set_env_mode(Some("1"));
        assert_eq!(card_times_mode(), (true, true));
        assert!(set_live_card_times(false).is_err());
        assert_eq!(card_times_mode(), (true, true));

        h.set_env_mode(Some("custom"));
        assert_eq!(card_times_mode(), (true, true));
        assert!(set_live_card_times(false).is_err());
        assert_eq!(card_times_mode(), (true, true));

        h.set_env_mode(None);
        open_timing_window_direct(7);
        let list_basic = OnList::default();
        mark_on(cmd, &list_basic, 10, || Cow::Borrowed("draws: basic"));
        assert!(allocs.lock().unwrap().is_empty());
        assert!(writes.lock().unwrap().is_empty());
        assert_eq!(h.live_tokens(), 0);

        test_hooks::set_tracy(true, false);
        assert!(on() && !times() && !draws_by_pipeline());
        let list_disc = OnList::default();
        mark_on(cmd, &list_disc, 11, || Cow::Borrowed("draws: disc"));
        assert_eq!(list_disc.key.load(Ordering::Relaxed), 0);
        assert!(allocs.lock().unwrap().is_empty());
        assert_eq!(h.live_tokens(), 0);

        test_hooks::set_tracy(true, true);
        assert!(on() && !times() && !draws_by_pipeline());
        let list_tracy = OnList::default();
        mark_on(cmd, &list_tracy, 24, || Cow::Borrowed("draws: tracy0"));
        assert_eq!(allocs.lock().unwrap().last().unwrap().1, TRACY_LIST_CAPACITY);
        assert_eq!(h.live_tokens(), 1);
        {
            let m = list_tracy.marks();
            assert!(!m.timed);
            assert_eq!(m.timing_gen, 0);
            assert_eq!(m.capture_id, 0);
        }
        set_live_card_times(true).unwrap();
        mark_on(cmd, &list_tracy, 26, || Cow::Borrowed("draws: tracy1"));
        {
            let m = list_tracy.marks();
            assert!(!m.timed);
            assert_eq!(m.timing_gen, 0);
            assert_eq!(m.capture_id, 0);
            assert_eq!(m.marks.len(), 2);
        }
        list_tracy.reset();
        assert_eq!(h.live_tokens(), 0);
    }

    #[test]
    fn veprof_actual_capacity_reserves_close_and_probe() {
        let mut h = VeprofHarness::new();
        h.set_env_mode(None);
        let allocs = h.install_fake_pool_alloc();
        let writes = h.install_fake_writer();
        test_hooks::set_read(Some(Box::new(|_, out| {
            for (i, v) in out.iter_mut().enumerate() {
                *v = 100 + i as u64 * 10;
            }
            true
        })));
        let cmd = vesuvite_gpu_abi::CmdListHandle::from_parts(2, 1);

        set_live_card_times(true).unwrap();
        layer_on(crate::queues::GRAPHICS, cmd, false, "layer: cap3");
        let layer_pool = allocs.lock().unwrap().last().unwrap().0;
        assert_eq!(allocs.lock().unwrap().last().unwrap().1, LAYER_CAPACITY);
        let full_before = FULL.load(Ordering::Relaxed);
        LAYERS.with(|l| {
            let layers = l.borrow();
            let admitted = marked_with_mode(cmd, &layers[0].zones, 99, None, Cow::Borrowed("extra"), LAYER_CAPACITY, mode_snapshot());
            assert!(!admitted);
        });
        assert_eq!(FULL.load(Ordering::Relaxed), full_before + 1);
        layer_close(cmd);
        layer_close(cmd);
        LAYERS.with(|l| {
            let layers = l.borrow();
            let admitted = marked_with_mode(cmd, &layers[0].zones, 101, None, Cow::Borrowed("after_close"), LAYER_CAPACITY, mode_snapshot());
            assert!(!admitted);
        });
        assert_eq!(FULL.load(Ordering::Relaxed), full_before + 1);
        {
            let w = writes.lock().unwrap();
            let layer_idxs: Vec<u32> = w.iter().filter(|x| x.1 == layer_pool).map(|x| x.2).collect();
            assert_eq!(layer_idxs, vec![0, 1]);
            assert!(layer_idxs.iter().all(|&i| i < LAYER_CAPACITY));
        }
        flight_sent_zones(1, crate::queues::GRAPHICS, sent(1, 0), &[], true);
        flight_landed(1);
        assert_eq!(h.spare_layers_len(), 1);
        layer_on(crate::queues::GRAPHICS, cmd, false, "layer: reused");
        assert_eq!(allocs.lock().unwrap().len(), 1);
        layer_close(cmd);
        flight_sent_zones(2, crate::queues::GRAPHICS, sent(2, 0), &[], true);
        flight_landed(2);
        assert_eq!(h.spare_layers_len(), 1);

        set_live_card_times(false).unwrap();
        test_hooks::set_tracy(true, true);
        let list_257 = OnList::default();
        for i in 0..255u64 {
            mark_on(cmd, &list_257, (i + 10) << 1, || Cow::Borrowed("tracy_mark"));
        }
        let pool_257 = allocs.lock().unwrap().last().unwrap().0;
        assert_eq!(allocs.lock().unwrap().last().unwrap().1, TRACY_LIST_CAPACITY);
        let full_257 = FULL.load(Ordering::Relaxed);
        mark_on(cmd, &list_257, 9998, || Cow::Borrowed("tracy_overflow"));
        assert_eq!(list_257.marks().marks.len(), 255);
        assert_eq!(FULL.load(Ordering::Relaxed), full_257);
        close_on(cmd, &list_257);
        close_on(cmd, &list_257);
        mark_on(cmd, &list_257, 10000, || Cow::Borrowed("tracy_post_close"));
        assert_eq!(list_257.marks().marks.len(), 255);
        assert_eq!(FULL.load(Ordering::Relaxed), full_257);
        {
            let w = writes.lock().unwrap();
            let idxs: Vec<u32> = w.iter().filter(|x| x.1 == pool_257).map(|x| x.2).collect();
            assert_eq!(idxs.len(), 256);
            assert_eq!(*idxs.last().unwrap(), 255);
            assert!(idxs.iter().all(|&i| i < TRACY_LIST_CAPACITY));
        }
        flight_sent_zones(3, crate::queues::GRAPHICS, sent(3, 0), &[&list_257], true);
        flight_landed(3);
        assert_eq!(h.spare_stamps_counts(), (1, 0));

        test_hooks::set_tracy(false, false);
        set_live_card_times(true).unwrap();
        let list_4097 = OnList::default();
        for i in 0..4095u64 {
            mark_on(cmd, &list_4097, (i + 10) << 1, || Cow::Borrowed("timing_mark"));
        }
        let pool_4097 = allocs.lock().unwrap().last().unwrap().0;
        assert_eq!(allocs.lock().unwrap().last().unwrap().1, TIMING_LIST_CAPACITY);
        assert_ne!(pool_4097, pool_257);
        assert_eq!(h.spare_stamps_counts(), (1, 0));
        let full_4097 = FULL.load(Ordering::Relaxed);
        mark_on(cmd, &list_4097, 99998, || Cow::Borrowed("timing_overflow"));
        assert_eq!(FULL.load(Ordering::Relaxed), full_4097 + 1);
        close_on(cmd, &list_4097);
        close_on(cmd, &list_4097);
        mark_on(cmd, &list_4097, 100000, || Cow::Borrowed("timing_post_close"));
        assert_eq!(FULL.load(Ordering::Relaxed), full_4097 + 1);
        {
            let w = writes.lock().unwrap();
            let idxs: Vec<u32> = w.iter().filter(|x| x.1 == pool_4097).map(|x| x.2).collect();
            assert_eq!(idxs.len(), 4096);
            assert_eq!(*idxs.last().unwrap(), 4095);
            assert!(idxs.iter().all(|&i| i < TIMING_LIST_CAPACITY));
        }
        flight_sent_zones(4, crate::queues::GRAPHICS, sent(4, 0), &[&list_4097], true);
        flight_landed(4);
        assert_eq!(h.spare_stamps_counts(), (1, 1));

        let allocs_before = allocs.lock().unwrap().len();
        mark_on(cmd, &list_4097, 50, || Cow::Borrowed("reused_4097"));
        assert_eq!(allocs.lock().unwrap().len(), allocs_before);
        assert_eq!(list_4097.marks().stamps.as_ref().unwrap().handle_for_test(), Some(pool_4097));
        close_on(cmd, &list_4097);
        flight_sent_zones(5, crate::queues::GRAPHICS, sent(5, 0), &[&list_4097], true);
        flight_landed(5);
        assert_eq!(h.spare_stamps_counts(), (1, 1));

        let mut probed_ok = unread_marks_with_cap(next_pool_index(), LAYER_CAPACITY, &["probed"]);
        probed_ok.probed = true;
        let mut reader = |_: vesuvite_gpu_abi::QueryPoolHandle, out: &mut [u64]| {
            assert_eq!(out.len(), 3);
            out.copy_from_slice(&[10, 20, 25]);
            true
        };
        assert!(settle_and_read_marks(&mut probed_ok, Some(&mut reader)));
        assert_eq!(probed_ok.stamps.as_ref().unwrap().state(), PoolState::Clean);
        drop(probed_ok);
        assert_eq!(h.live_tokens(), 0);
    }

    #[test]
    fn veprof_pool_state_controls_drop_and_spare() {
        let h = VeprofHarness::new();
        let mk = |cap: u32| {
            let handle = vesuvite_gpu_abi::QueryPoolHandle::from_parts(next_pool_index(), 1);
            (handle, Stamps::new_clean(handle, cap))
        };

        let (h_clean, s_clean) = mk(TIMING_LIST_CAPACITY);
        drop(s_clean);
        assert_eq!(test_hooks::take_destroyed(), vec![h_clean]);

        let (h_unclosed, mut s_unclosed) = mk(TIMING_LIST_CAPACITY);
        assert!(s_unclosed.write_first_mark(0, |_, _| {}));
        assert_eq!(s_unclosed.state(), PoolState::RecordedUnclosed);
        drop(s_unclosed);
        assert_eq!(test_hooks::take_destroyed(), vec![h_unclosed]);

        let (h_settled, mut s_settled) = mk(TIMING_LIST_CAPACITY);
        assert!(s_settled.write_first_mark(0, |_, _| {}));
        assert!(s_settled.write_close(1, |_, _| {}));
        s_settled.mark_settled_unread();
        assert_eq!(s_settled.state(), PoolState::SettledUnread);
        drop(s_settled);
        assert_eq!(test_hooks::take_destroyed(), vec![h_settled]);

        let (h_live, mut s_live) = mk(TIMING_LIST_CAPACITY);
        s_live.note_context(55, 9);
        assert!(s_live.write_first_mark(0, |_, _| {}));
        assert!(s_live.write_close(1, |_, _| {}));
        assert_eq!(s_live.state(), PoolState::PotentiallyLive);
        drop(s_live);
        assert!(test_hooks::take_destroyed().is_empty());
        assert_eq!(h.quarantined(), vec![h_live]);
        assert!(!take_test_warnings().is_empty());

        let (h_wrong_list, s_wrong_list) = mk(LAYER_CAPACITY);
        recycle_list_stamps(s_wrong_list);
        assert_eq!(test_hooks::take_destroyed(), vec![h_wrong_list]);
        assert_eq!(h.spare_stamps_counts(), (0, 0));

        let (h_unclosed_list, mut s_unclosed_list) = mk(TIMING_LIST_CAPACITY);
        assert!(s_unclosed_list.write_first_mark(0, |_, _| {}));
        recycle_list_stamps(s_unclosed_list);
        assert_eq!(test_hooks::take_destroyed(), vec![h_unclosed_list]);

        let (h_settled_list, mut s_settled_list) = mk(TIMING_LIST_CAPACITY);
        assert!(s_settled_list.write_first_mark(0, |_, _| {}));
        assert!(s_settled_list.write_close(1, |_, _| {}));
        s_settled_list.mark_settled_unread();
        recycle_list_stamps(s_settled_list);
        assert_eq!(test_hooks::take_destroyed(), vec![h_settled_list]);

        let (h_live_list, mut s_live_list) = mk(TIMING_LIST_CAPACITY);
        assert!(s_live_list.write_first_mark(0, |_, _| {}));
        assert!(s_live_list.write_close(1, |_, _| {}));
        recycle_list_stamps(s_live_list);
        assert!(test_hooks::take_destroyed().is_empty());
        assert!(h.quarantined().contains(&h_live_list));

        for _ in 0..MAX_SPARE_STAMPS_PER_CAP {
            let (_, s) = mk(TIMING_LIST_CAPACITY);
            recycle_list_stamps(s);
        }
        assert_eq!(h.spare_stamps_counts(), (0, MAX_SPARE_STAMPS_PER_CAP));
        let (h_excess_list, s_excess_list) = mk(TIMING_LIST_CAPACITY);
        recycle_list_stamps(s_excess_list);
        assert_eq!(test_hooks::take_destroyed(), vec![h_excess_list]);
        assert_eq!(h.spare_stamps_counts(), (0, MAX_SPARE_STAMPS_PER_CAP));

        let mk_layer_with = |s: Stamps| {
            let zones = OnList::default();
            zones.marks().stamps = Some(s);
            zones.marks().token = Some(WorkToken::acquire());
            Layer { list: 7, zones, queue: crate::queues::GRAPHICS, ahead: true, at: Some(1), sent: sent(3, 5) }
        };

        let (h_wrong_layer, s_wrong_layer) = mk(TIMING_LIST_CAPACITY);
        recycle_layer(mk_layer_with(s_wrong_layer));
        assert_eq!(test_hooks::take_destroyed(), vec![h_wrong_layer]);
        assert_eq!(h.spare_layers_len(), 0);

        let (h_unclosed_layer, mut s_unclosed_layer) = mk(LAYER_CAPACITY);
        assert!(s_unclosed_layer.write_first_mark(0, |_, _| {}));
        recycle_layer(mk_layer_with(s_unclosed_layer));
        assert_eq!(test_hooks::take_destroyed(), vec![h_unclosed_layer]);

        let (h_settled_layer, mut s_settled_layer) = mk(LAYER_CAPACITY);
        assert!(s_settled_layer.write_first_mark(0, |_, _| {}));
        assert!(s_settled_layer.write_close(1, |_, _| {}));
        s_settled_layer.mark_settled_unread();
        recycle_layer(mk_layer_with(s_settled_layer));
        assert_eq!(test_hooks::take_destroyed(), vec![h_settled_layer]);

        let (h_live_layer, mut s_live_layer) = mk(LAYER_CAPACITY);
        assert!(s_live_layer.write_first_mark(0, |_, _| {}));
        assert!(s_live_layer.write_close(1, |_, _| {}));
        recycle_layer(mk_layer_with(s_live_layer));
        assert!(test_hooks::take_destroyed().is_empty());
        assert!(h.quarantined().contains(&h_live_layer));

        for _ in 0..MAX_SPARE_LAYERS {
            let (_, s) = mk(LAYER_CAPACITY);
            recycle_layer(mk_layer_with(s));
        }
        assert_eq!(h.spare_layers_len(), MAX_SPARE_LAYERS);
        let (h_excess_layer, s_excess_layer) = mk(LAYER_CAPACITY);
        recycle_layer(mk_layer_with(s_excess_layer));
        assert_eq!(test_hooks::take_destroyed(), vec![h_excess_layer]);
        assert_eq!(h.spare_layers_len(), MAX_SPARE_LAYERS);
        assert_eq!(h.live_tokens(), 0);
    }

    #[test]
    fn veprof_disable_retires_lists_layers_and_failed_flights() {
        let mut h = VeprofHarness::new();
        h.set_env_mode(None);
        set_live_card_times(true).unwrap();
        let _allocs = h.install_fake_pool_alloc();
        test_hooks::set_period_ns(Some(1_000.0));
        test_hooks::set_read(Some(Box::new(|_, out| {
            for (i, v) in out.iter_mut().enumerate() {
                *v = 1_000 + i as u64 * 50;
            }
            true
        })));
        open_timing_window_direct(101);
        note_capture_frame(101, 5);

        let cmd1 = vesuvite_gpu_abi::CmdListHandle::from_parts(1, 1);
        let list1 = OnList::default();
        mark_on(cmd1, &list1, 1, || Cow::Borrowed("cs: between_mark_close"));
        set_live_card_times(false).unwrap();
        close_on(cmd1, &list1);
        sending_as_inner(crate::queues::GRAPHICS, TitleQueue::Compute);
        let s1 = sent_at();
        assert_eq!(s1.kind, TitleQueue::Compute);
        flight_sent_zones(1, crate::queues::GRAPHICS, s1, &[&list1], true);
        flight_landed(1);
        assert_eq!(h.live_tokens(), 0);
        assert!(sums(crate::queues::GRAPHICS).is_empty());

        set_live_card_times(true).unwrap();
        let cmd2 = vesuvite_gpu_abi::CmdListHandle::from_parts(2, 1);
        let list2 = OnList::default();
        mark_on(cmd2, &list2, 2, || Cow::Borrowed("draws: between_close_send"));
        close_on(cmd2, &list2);
        set_live_card_times(false).unwrap();
        flight_sent_zones(2, crate::queues::GRAPHICS, sent(2, 0), &[&list2], true);
        flight_landed(2);
        assert_eq!(h.live_tokens(), 0);

        set_live_card_times(true).unwrap();
        let cmd3 = vesuvite_gpu_abi::CmdListHandle::from_parts(3, 1);
        let cmd3_layer = vesuvite_gpu_abi::CmdListHandle::from_parts(30, 1);
        let list3 = OnList::default();
        mark_on(cmd3, &list3, 3, || Cow::Borrowed("draws: between_send_land"));
        close_on(cmd3, &list3);
        layer_on(crate::queues::GRAPHICS, cmd3_layer, false, "layer: with_list");
        set_live_card_times(false).unwrap();
        layer_close(cmd3_layer);
        flight_sent_zones(3, crate::queues::GRAPHICS, sent(3, 0), &[&list3], true);
        flight_landed(3);
        assert_eq!(h.live_tokens(), 0);

        set_live_card_times(true).unwrap();
        let cmd4 = vesuvite_gpu_abi::CmdListHandle::from_parts(4, 1);
        layer_on(crate::queues::GRAPHICS, cmd4, false, "layer: layer_only");
        layer_close(cmd4);
        set_live_card_times(false).unwrap();
        flight_sent_zones(4, crate::queues::GRAPHICS, sent(4, 0), &[], true);
        flight_landed(4);
        assert_eq!(h.live_tokens(), 0);

        set_live_card_times(true).unwrap();
        let cmd5 = vesuvite_gpu_abi::CmdListHandle::from_parts(5, 1);
        let list5 = OnList::default();
        mark_on(cmd5, &list5, 5, || Cow::Borrowed("draws: failed_after_disable"));
        close_on(cmd5, &list5);
        flight_sent_zones(5, crate::queues::GRAPHICS, sent(5, 0), &[&list5], true);
        set_live_card_times(false).unwrap();
        flight_failed(5, false);
        assert_eq!(h.live_tokens(), 1);
        flight_landed(5);
        assert_eq!(h.live_tokens(), 0);

        set_live_card_times(true).unwrap();
        let cmd_pres = vesuvite_gpu_abi::CmdListHandle::from_parts(6, 1);
        let mut pl = begin_present_layer(cmd_pres).expect("present layer created");
        pl.close(cmd_pres);
        pl.submitted(cmd_pres, 77);
        assert_eq!(h.outstanding_present(), 1);
        set_live_card_times(false).unwrap();
        retire_present_layer(cmd_pres, 77);
        assert_eq!(h.outstanding_present(), 0);
        assert_eq!(h.live_tokens(), 0);

        let win = TIMING_WINDOW.lock().unwrap().take().unwrap().build_shader_window(123).expect("captured entries");
        assert!(win.entries.iter().any(|e| e.name == "cs: between_mark_close" && e.queue == vesuvite_perf_format::v1::QueueKind::Compute));
        assert!(win.entries.iter().any(|e| e.name == "draws: between_close_send"));
        assert!(win.entries.iter().any(|e| e.name == "layer: with_list" && e.queue == vesuvite_perf_format::v1::QueueKind::Layer));
        assert!(win.entries.iter().any(|e| e.name == "layer: layer_only"));
        assert!(win.entries.iter().any(|e| e.name == PRESENT_COMPOSITE_NAME));
        assert!(!win.entries.iter().any(|e| e.name == "draws: failed_after_disable"));
        assert!(h.quarantined().is_empty());
    }

    #[test]
    fn veprof_delayed_a_never_enters_b() {
        let mut h = VeprofHarness::new();
        h.set_env_mode(None);
        set_live_card_times(true).unwrap();
        let _allocs = h.install_fake_pool_alloc();
        test_hooks::set_period_ns(Some(1_000.0));
        test_hooks::set_read(Some(Box::new(|_, out| {
            for (i, v) in out.iter_mut().enumerate() {
                *v = 1_000 + i as u64 * 40;
            }
            true
        })));

        open_timing_window_direct(10);
        let cmd_a1 = vesuvite_gpu_abi::CmdListHandle::from_parts(1, 1);
        let list_a_delayed = OnList::default();
        mark_on(cmd_a1, &list_a_delayed, 1, || Cow::Borrowed("a_delayed"));
        close_on(cmd_a1, &list_a_delayed);
        flight_sent_zones(1, crate::queues::GRAPHICS, sent(1, 0), &[&list_a_delayed], true);

        let cmd_a_mix = vesuvite_gpu_abi::CmdListHandle::from_parts(2, 1);
        let list_a_mix = OnList::default();
        mark_on(cmd_a_mix, &list_a_mix, 2, || Cow::Borrowed("a_mixed_open"));

        let cmd_pres_a = vesuvite_gpu_abi::CmdListHandle::from_parts(3, 1);
        let mut pl_a = begin_present_layer(cmd_pres_a).unwrap();
        pl_a.close(cmd_pres_a);
        pl_a.submitted(cmd_pres_a, 100);

        let _ = TIMING_WINDOW.lock().unwrap().take();
        OPEN_CAPTURE_ID.store(0, Ordering::Release);
        open_timing_window_direct(20);
        note_capture_frame(20, 1);

        flight_landed(1);
        retire_present_layer(cmd_pres_a, 100);

        mark_on(cmd_a_mix, &list_a_mix, 4, || Cow::Borrowed("b_attempted_on_a_list"));
        assert!(list_a_mix.marks().suppressed);
        assert_eq!(list_a_mix.marks().marks.len(), 1);
        assert_eq!(list_a_mix.marks().capture_id, 10);
        close_on(cmd_a_mix, &list_a_mix);
        let cmd_layer_b = vesuvite_gpu_abi::CmdListHandle::from_parts(4, 1);
        layer_on(crate::queues::GRAPHICS, cmd_layer_b, false, "layer: b_in_mixed_flight");
        layer_close(cmd_layer_b);
        flight_sent_zones(2, crate::queues::GRAPHICS, sent(2, 0), &[&list_a_mix], true);
        flight_landed(2);

        let cmd_a_toggle = vesuvite_gpu_abi::CmdListHandle::from_parts(5, 1);
        let list_a_toggle = OnList::default();
        open_timing_window_direct(30);
        mark_on(cmd_a_toggle, &list_a_toggle, 5, || Cow::Borrowed("a_before_off"));
        close_on(cmd_a_toggle, &list_a_toggle);
        flight_sent_zones(3, crate::queues::GRAPHICS, sent(3, 0), &[&list_a_toggle], true);
        set_live_card_times(false).unwrap();
        set_live_card_times(true).unwrap();
        open_timing_window_direct(40);
        note_capture_frame(40, 2);
        flight_landed(3);
        assert!(sums(crate::queues::GRAPHICS).is_empty());
        assert!(TIMING_WINDOW.lock().unwrap().as_ref().unwrap().build_shader_window(1).is_none());

        open_timing_window_direct(20);
        note_capture_frame(20, 1);
        let cmd_b = vesuvite_gpu_abi::CmdListHandle::from_parts(6, 1);
        let list_b = OnList::default();
        mark_on(cmd_b, &list_b, 6, || Cow::Borrowed("b_clean"));
        close_on(cmd_b, &list_b);
        flight_sent_zones(4, crate::queues::GRAPHICS, sent(4, 0), &[&list_b], true);
        flight_landed(4);

        let block_b = TIMING_WINDOW.lock().unwrap().take().unwrap().build_shader_window(99).expect("b window");
        assert_eq!(block_b.entries.len(), 1);
        assert_eq!(block_b.entries[0].name, "b_clean");

        open_timing_window_direct(50);
        note_capture_frame(50, 3);
        let cmd_mix_list = vesuvite_gpu_abi::CmdListHandle::from_parts(7, 1);
        let list_50 = OnList::default();
        mark_on(cmd_mix_list, &list_50, 7, || Cow::Borrowed("from_50"));
        close_on(cmd_mix_list, &list_50);
        open_timing_window_direct(60);
        note_capture_frame(60, 4);
        let cmd_layer_60 = vesuvite_gpu_abi::CmdListHandle::from_parts(8, 1);
        layer_on(crate::queues::GRAPHICS, cmd_layer_60, false, "layer: from_60");
        layer_close(cmd_layer_60);
        flight_sent_zones(5, crate::queues::GRAPHICS, sent(5, 0), &[&list_50], true);
        flight_landed(5);
        let block_60 = TIMING_WINDOW.lock().unwrap().take().unwrap().build_shader_window(100).expect("60 window");
        assert_eq!(block_60.entries.len(), 1);
        assert_eq!(block_60.entries[0].name, "layer: from_60");
        assert_eq!(h.live_tokens(), 0);
    }

    #[test]
    fn veprof_reports_stay_bounded_across_toggles() {
        let mut h = VeprofHarness::new();
        h.set_env_mode(None);
        set_live_card_times(true).unwrap();
        test_hooks::set_period_ns(Some(1_000.0));
        open_timing_window_direct(77);
        note_capture_frame(77, 1);

        let g = crate::queues::GRAPHICS;
        let timing_gen = mode_snapshot().generation;
        {
            let mut m_marks = Vec::with_capacity(MAX_LABELS_PER_QUEUE + 5);
            let mut stamps = Stamps::new_clean(vesuvite_gpu_abi::QueryPoolHandle::from_parts(next_pool_index(), 1), (MAX_LABELS_PER_QUEUE + 10) as u32);
            let total = MAX_LABELS_PER_QUEUE + 6;
            assert!(stamps.settle_and_read(total, |_, out| {
                for (i, v) in out.iter_mut().enumerate() {
                    *v = 100 + i as u64 * 10;
                }
                true
            }));
            for i in 0..(MAX_LABELS_PER_QUEUE + 5) {
                m_marks.push(Mark::named(None, Cow::Owned(format!("lbl_{i}"))));
            }
            let m = Marks {
                stamps: Some(stamps),
                marks: m_marks,
                on: true,
                closed: total,
                probed: false,
                token: None,
                timed: true,
                timing_gen,
                capture_id: 77,
                suppressed: false,
            };
            emit_land_warnings(land_inner(g, TitleQueue::Direct, &m, sent(1, 0), 77, DiagMode::Live, false));
        }
        {
            let map = SUMS[g].lock().unwrap();
            let map = map.as_ref().unwrap();
            assert_eq!(map.len(), MAX_LABELS_PER_QUEUE);
            assert_eq!(map.get("lbl_0").unwrap().ticks, 10);
            assert!(map.contains_key(OVERFLOW_LABEL));
        }
        {
            let mut m = closed_marks(&[100, 130], &["lbl_0"]);
            m.timing_gen = timing_gen;
            m.capture_id = 77;
            emit_land_warnings(land_inner(g, TitleQueue::Direct, &m, sent(2, 0), 77, DiagMode::Live, false));
        }
        assert_eq!(SUMS[g].lock().unwrap().as_ref().unwrap().get("lbl_0").unwrap().ticks, 40);
        {
            let guard = TIMING_WINDOW.lock().unwrap();
            let win = guard.as_ref().unwrap();
            assert_eq!(win.queues[g].len(), MAX_LABELS_PER_QUEUE);
            assert_eq!(win.queues[g].get("lbl_0").unwrap()[TitleQueue::Direct as usize].ticks, 40);
            assert!(win.queues[g].contains_key(OVERFLOW_LABEL));
        }
        let warnings = take_test_warnings();
        assert!(warnings.iter().any(|&(id, _)| id == 77));

        {
            let mut spans = SPANS[g].lock().unwrap();
            let mut i = spans.spans.len();
            while spans.spans.len() < MAX_SPANS_PER_QUEUE {
                spans.spans.push(Span {
                    start: 10 + i as u64,
                    end: 11 + i as u64,
                    work: None,
                    sent: sent(1, 0),
                    last: Cow::Borrowed("fill"),
                });
                i += 1;
            }
            spans.reach = 999;
            spans.last = Cow::Borrowed("old_last");
            spans.submission = 42;
            spans.kind = TitleQueue::Compute;
        }
        {
            let mut m = closed_marks(&[1_000, 1_050], &["lbl_0"]);
            m.timing_gen = timing_gen;
            m.capture_id = 77;
            emit_land_warnings(land_inner(g, TitleQueue::Direct, &m, sent(3, 0), 77, DiagMode::Live, false));
        }
        assert_eq!(SPANS[g].lock().unwrap().spans.len(), MAX_SPANS_PER_QUEUE);
        assert_eq!(OMITTED_SPANS[g].load(Ordering::Relaxed), 1);

        frame();
        behind(g, WAIT_COPY);
        FULL.fetch_add(2, Ordering::Relaxed);
        SKIPPED.fetch_add(3, Ordering::Relaxed);
        READ_BACKS[g].lock().unwrap().add(50);
        note_held(&released(9, 150, 100));

        set_live_card_times(false).unwrap();
        assert!(SUMS[g].lock().unwrap().is_none());
        assert_eq!(BY_KIND.lock().unwrap()[g][TitleQueue::Direct as usize][report::Class::Compute as usize].ticks, 0);
        {
            let spans = SPANS[g].lock().unwrap();
            assert!(spans.spans.is_empty());
            assert_eq!(spans.reach, 0);
            assert_eq!(spans.last, "");
            assert_eq!(spans.submission, 0);
            assert_eq!(spans.kind, TitleQueue::Direct);
        }
        assert_eq!(READ_BACKS[g].lock().unwrap().ticks, 0);
        assert_eq!(FRAMES.load(Ordering::Relaxed), 0);
        assert_eq!(WAITS[g].load(Ordering::Relaxed), 0);
        assert_eq!(FULL.load(Ordering::Relaxed), 0);
        assert_eq!(SKIPPED.load(Ordering::Relaxed), 0);
        assert_eq!(OMITTED_SPANS[g].load(Ordering::Relaxed), 0);
        assert_eq!(take_held_for(), HeldFor::default());

        assert!(TIMING_WINDOW.lock().unwrap().as_ref().is_some_and(|w| w.id == 77 && !w.is_empty()));

        for _ in 0..70 {
            let p257 = vesuvite_gpu_abi::QueryPoolHandle::from_parts(next_pool_index(), 1);
            recycle_list_stamps(Stamps::new_clean(p257, TRACY_LIST_CAPACITY));
            let p4097 = vesuvite_gpu_abi::QueryPoolHandle::from_parts(next_pool_index(), 1);
            recycle_list_stamps(Stamps::new_clean(p4097, TIMING_LIST_CAPACITY));
        }
        assert_eq!(h.spare_stamps_counts(), (MAX_SPARE_STAMPS_PER_CAP, MAX_SPARE_STAMPS_PER_CAP));
        for _ in 0..135 {
            let p3 = vesuvite_gpu_abi::QueryPoolHandle::from_parts(next_pool_index(), 1);
            let zones = OnList::default();
            zones.marks().stamps = Some(Stamps::new_clean(p3, LAYER_CAPACITY));
            recycle_layer(Layer { list: 0, zones, queue: g, ahead: false, at: None, sent: Sending::default() });
        }
        assert_eq!(h.spare_layers_len(), MAX_SPARE_LAYERS);

        test_hooks::reset_queue_clock_calls();
        let list = OnList::default();
        let cmd = vesuvite_gpu_abi::CmdListHandle::from_parts(9, 1);
        mark_on(cmd, &list, 1, || Cow::Borrowed("quiescent"));
        close_on(cmd, &list);
        frame();
        behind(g, WAIT_COPY);
        let _entry = call_entered();
        assert_eq!(stamp_held(g), UNSTAMPED);
        sending_as_inner(g, TitleQueue::Direct);
        let _ = sent_at();
        layers_unread();
        flight_sent_zones(99, g, Sending::default(), &[&list], true);
        flight_failed(99, true);
        flight_landed(99);
        retire_present_layer(cmd, 1);
        quarantine_present_layer(cmd, 1);
        report_if_enabled(None);
        list.reset();
        assert_eq!(test_hooks::queue_clock_calls(), 0);
        assert_eq!(h.live_tokens(), 0);
    }

    #[test]
    fn veprof_layers_unread_quarantines_partial_submit() {
        let mut h = VeprofHarness::new();
        h.set_env_mode(None);
        set_live_card_times(true).unwrap();
        let allocs = h.install_fake_pool_alloc();
        let reads = Arc::new(AtomicU64::new(0));
        let reads_ref = Arc::clone(&reads);
        test_hooks::set_read(Some(Box::new(move |_, _| {
            reads_ref.fetch_add(1, Ordering::Relaxed);
            true
        })));
        open_timing_window_direct(88);

        let cmd1 = vesuvite_gpu_abi::CmdListHandle::from_parts(1, 1);
        let cmd2 = vesuvite_gpu_abi::CmdListHandle::from_parts(2, 1);
        sending_as_inner(crate::queues::GRAPHICS, TitleQueue::Compute);
        layer_on(crate::queues::GRAPHICS, cmd1, false, "layer: partial1");
        layer_close(cmd1);
        layer_on(crate::queues::GRAPHICS, cmd2, false, "layer: partial2");
        layer_close(cmd2);
        let p1 = allocs.lock().unwrap()[0].0;
        let p2 = allocs.lock().unwrap()[1].0;
        assert_eq!(h.live_tokens(), 3);

        set_live_card_times(false).unwrap();
        test_hooks::reset_queue_clock_calls();
        layers_unread();

        assert_eq!(h.quarantined(), vec![p1, p2]);
        assert!(take_test_warnings().iter().any(|&(id, _)| id == 88));
        assert_eq!(reads.load(Ordering::Relaxed), 0);
        assert!(h.destroyed().is_empty());
        assert_eq!(h.spare_layers_len(), 0);
        assert!(LAYERS.with(|l| l.borrow().is_empty()));
        assert_eq!(SENT.with(|s| s.borrow().sending.submission), 0);
        assert_eq!(h.live_tokens(), 0);

        layers_unread();
        assert_eq!(h.quarantined(), vec![p1, p2]);
        assert_eq!(test_hooks::queue_clock_calls(), 0);

        set_live_card_times(true).unwrap();
        sending_as_inner(crate::queues::GRAPHICS, TitleQueue::Direct);
        assert_eq!(h.live_tokens(), 1);
        set_live_card_times(false).unwrap();
        layers_unread();
        assert_eq!(SENT.with(|s| s.borrow().sending.submission), 0);
        assert_eq!(h.live_tokens(), 0);
    }

    #[test]
    fn veprof_per_list_layout_failure_quarantines_closed_title_on_reset() {
        let mut h = VeprofHarness::new();
        h.set_env_mode(None);
        set_live_card_times(true).unwrap();
        let allocs = h.install_fake_pool_alloc();
        let reads = Arc::new(AtomicU64::new(0));
        let reads_ref = Arc::clone(&reads);
        test_hooks::set_read(Some(Box::new(move |_, _| {
            reads_ref.fetch_add(1, Ordering::Relaxed);
            true
        })));
        open_timing_window_direct(91);

        let cmd = vesuvite_gpu_abi::CmdListHandle::from_parts(50, 1);
        let list = OnList::default();
        mark_on(cmd, &list, 1, || Cow::Borrowed("draws: layout_fail"));
        assert_eq!(list.marks().stamps.as_ref().unwrap().state(), PoolState::RecordedUnclosed);
        close_on(cmd, &list);
        assert_eq!(list.marks().stamps.as_ref().unwrap().state(), PoolState::PotentiallyLive);
        let p_first = allocs.lock().unwrap()[0].0;
        assert_eq!(h.live_tokens(), 1);

        layers_unread();
        flight_failed(777, false);
        set_live_card_times(false).unwrap();
        list.reset();

        assert_eq!(h.quarantined(), vec![p_first]);
        assert!(take_test_warnings().iter().any(|&(id, _)| id == 91));
        assert_eq!(reads.load(Ordering::Relaxed), 0);
        assert!(h.destroyed().is_empty());
        assert_eq!(h.spare_stamps_counts(), (0, 0));
        assert!(list.marks().stamps.is_none());
        assert!(list.marks().marks.is_empty());
        assert_eq!(list.key.load(Ordering::Relaxed), 0);
        assert_eq!(h.live_tokens(), 0);

        list.reset();
        assert_eq!(h.quarantined(), vec![p_first]);

        set_live_card_times(true).unwrap();
        mark_on(cmd, &list, 2, || Cow::Borrowed("draws: next_pool"));
        let p_second = allocs.lock().unwrap()[1].0;
        assert_ne!(p_second, p_first);
        close_on(cmd, &list);
        drop(list);
        assert_eq!(h.quarantined(), vec![p_first, p_second]);
        assert!(h.destroyed().is_empty());
        assert_eq!(h.live_tokens(), 0);
    }

    #[test]
    fn veprof_close_failed_helper_follows_enclosing_submit() {
        let mut h = VeprofHarness::new();
        h.set_env_mode(None);
        set_live_card_times(true).unwrap();
        let allocs = h.install_fake_pool_alloc();
        test_hooks::set_period_ns(Some(1_000.0));
        open_timing_window_direct(92);
        note_capture_frame(92, 1);

        let helper_names = [
            "layer: repeated title list's pipeline sync",
            "layer: card fetch of the copies the card wrote",
        ];

        for (case_idx, &helper_name) in helper_names.iter().enumerate() {
            let cmd_a = vesuvite_gpu_abi::CmdListHandle::from_parts(100 + case_idx as u32, 1);
            layer_on(crate::queues::GRAPHICS, cmd_a, false, helper_name);
            layer_close(cmd_a);
            LAYERS.with(|l| {
                let borrow = l.borrow();
                assert_eq!(borrow.last().unwrap().zones.marks().stamps.as_ref().unwrap().state(), PoolState::PotentiallyLive);
            });
            let p_a = allocs.lock().unwrap().last().unwrap().0;
            layers_unread();
            assert!(h.quarantined().contains(&p_a));
            assert!(!h.destroyed().contains(&p_a));
            assert_eq!(h.spare_layers_len(), 0);
            assert_eq!(h.live_tokens(), 0);

            let cmd_b_fail = vesuvite_gpu_abi::CmdListHandle::from_parts(200 + case_idx as u32, 1);
            let cmd_b_ok = vesuvite_gpu_abi::CmdListHandle::from_parts(300 + case_idx as u32, 1);
            layer_on(crate::queues::GRAPHICS, cmd_b_fail, false, helper_name);
            layer_close(cmd_b_fail);
            let p_fail = allocs.lock().unwrap().last().unwrap().0;
            layer_on(crate::queues::GRAPHICS, cmd_b_ok, false, "layer: good_sibling");
            layer_close(cmd_b_ok);
            let p_ok = allocs.lock().unwrap().last().unwrap().0;
            assert_ne!(p_fail, p_ok);

            test_hooks::set_read(Some(Box::new(move |pool, out| {
                if pool == p_fail {
                    false
                } else {
                    out.copy_from_slice(&[500, 580]);
                    true
                }
            })));
            flight_sent_zones(20 + case_idx as u64, crate::queues::GRAPHICS, sent(20 + case_idx as u64, 0), &[], true);
            assert!(!h.destroyed().contains(&p_fail));
            assert_eq!(h.live_tokens(), 2);
            flight_landed(20 + case_idx as u64);

            assert_eq!(h.destroyed().iter().filter(|&&p| p == p_fail).count(), 1);
            assert!(!h.quarantined().contains(&p_fail));
            assert!(!h.destroyed().contains(&p_ok));
            assert_eq!(h.spare_layers_len(), 1);
            assert_eq!(h.live_tokens(), 0);
            assert!(sums(crate::queues::GRAPHICS).iter().any(|(n, _, _)| n == "layer: good_sibling"));
            assert!(!sums(crate::queues::GRAPHICS).iter().any(|(n, _, _)| n == helper_name));
            SPARE.lock().unwrap().clear();
            test_hooks::take_destroyed();

            let cmd_c = vesuvite_gpu_abi::CmdListHandle::from_parts(400 + case_idx as u32, 1);
            let handle_c = std::thread::spawn(move || {
                layer_on(crate::queues::GRAPHICS, cmd_c, false, helper_name);
                layer_close(cmd_c);
            });
            handle_c.join().unwrap();
            let p_c = allocs.lock().unwrap().last().unwrap().0;
            assert!(h.quarantined().contains(&p_c));
            assert!(!h.destroyed().contains(&p_c));
            assert_eq!(h.live_tokens(), 0);
        }

        let win = TIMING_WINDOW.lock().unwrap().take().unwrap().build_shader_window(1).unwrap();
        assert!(win.entries.iter().all(|e| e.name == "layer: good_sibling"));
    }

    #[test]
    fn veprof_unsettled_failure_waits_for_landing() {
        let mut h = VeprofHarness::new();
        h.set_env_mode(None);
        set_live_card_times(true).unwrap();
        let allocs = h.install_fake_pool_alloc();
        test_hooks::set_period_ns(Some(1_000.0));
        open_timing_window_direct(93);

        let cmd_ok = vesuvite_gpu_abi::CmdListHandle::from_parts(1, 1);
        let cmd_bad = vesuvite_gpu_abi::CmdListHandle::from_parts(2, 1);
        let list_ok = OnList::default();
        let list_bad = OnList::default();
        mark_on(cmd_ok, &list_ok, 1, || Cow::Borrowed("draws: ok_reset"));
        close_on(cmd_ok, &list_ok);
        let p_ok = allocs.lock().unwrap()[0].0;
        mark_on(cmd_bad, &list_bad, 2, || Cow::Borrowed("draws: bad_reset"));
        close_on(cmd_bad, &list_bad);
        let p_bad = allocs.lock().unwrap()[1].0;

        let reads = Arc::new(Mutex::new(Vec::new()));
        let reads_ref = Arc::clone(&reads);
        test_hooks::set_read(Some(Box::new(move |pool, out| {
            reads_ref.lock().unwrap().push(pool);
            out.copy_from_slice(&[100, 200]);
            pool == p_ok
        })));

        flight_sent_zones(31, crate::queues::GRAPHICS, sent(31, 0), &[&list_ok, &list_bad], true);
        flight_failed(31, false);
        assert!(reads.lock().unwrap().is_empty());
        assert!(h.destroyed().is_empty());
        assert!(h.quarantined().is_empty());
        assert_eq!(h.spare_stamps_counts(), (0, 0));
        assert_eq!(h.live_tokens(), 2);

        flight_landed(31);
        flight_landed(31);
        flight_failed(31, true);

        assert_eq!(*reads.lock().unwrap(), vec![p_ok, p_bad]);
        assert_eq!(h.destroyed(), vec![p_bad]);
        assert!(h.quarantined().is_empty());
        assert_eq!(h.spare_stamps_counts(), (0, 1));
        assert!(sums(crate::queues::GRAPHICS).is_empty());
        assert!(TIMING_WINDOW.lock().unwrap().as_ref().unwrap().is_empty());
        assert_eq!(h.live_tokens(), 0);
    }

    #[test]
    fn veprof_reset_destroys_unclosed_recording() {
        let mut h = VeprofHarness::new();
        h.set_env_mode(None);
        set_live_card_times(true).unwrap();
        let allocs = h.install_fake_pool_alloc();
        let cmd = vesuvite_gpu_abi::CmdListHandle::from_parts(1, 1);
        let list = OnList::default();

        mark_on(cmd, &list, 1, || Cow::Borrowed("draws: unclosed"));
        let p1 = allocs.lock().unwrap()[0].0;
        assert_eq!(list.marks().stamps.as_ref().unwrap().state(), PoolState::RecordedUnclosed);
        assert_eq!(h.live_tokens(), 1);

        set_live_card_times(false).unwrap();
        list.reset();
        assert_eq!(h.destroyed(), vec![p1]);
        assert!(h.quarantined().is_empty());
        assert_eq!(h.spare_stamps_counts(), (0, 0));
        assert_eq!(h.live_tokens(), 0);

        set_live_card_times(true).unwrap();
        mark_on(cmd, &list, 2, || Cow::Borrowed("draws: fresh"));
        let p2 = allocs.lock().unwrap()[1].0;
        assert_ne!(p2, p1);
        close_on(cmd, &list);
        flight_sent_zones(41, crate::queues::GRAPHICS, sent(41, 0), &[&list], true);
        list.reset();
        assert_eq!(h.live_tokens(), 1);
        assert_eq!(flights().0.len(), 1);
        flight_failed(41, true);
        assert_eq!(h.live_tokens(), 0);
        test_hooks::take_destroyed();

        let p_clean = vesuvite_gpu_abi::QueryPoolHandle::from_parts(next_pool_index(), 1);
        list.marks().stamps = Some(Stamps::new_clean(p_clean, TIMING_LIST_CAPACITY));
        list.reset();
        assert_eq!(list.marks().stamps.as_ref().unwrap().handle_for_test(), Some(p_clean));
        assert_eq!(list.marks().stamps.as_ref().unwrap().state(), PoolState::Clean);
        assert!(h.destroyed().is_empty());
    }

    #[test]
    fn veprof_failed_reads_never_recycle() {
        let mut h = VeprofHarness::new();
        h.set_env_mode(None);
        set_live_card_times(true).unwrap();
        let allocs = h.install_fake_pool_alloc();
        test_hooks::set_period_ns(Some(1_000.0));
        open_timing_window_direct(94);
        note_capture_frame(94, 1);

        let cmd_list_fail = vesuvite_gpu_abi::CmdListHandle::from_parts(1, 1);
        let cmd_list_ok = vesuvite_gpu_abi::CmdListHandle::from_parts(2, 1);
        let cmd_layer_fail = vesuvite_gpu_abi::CmdListHandle::from_parts(3, 1);
        let cmd_comp_fail = vesuvite_gpu_abi::CmdListHandle::from_parts(4, 1);

        let list_fail = OnList::default();
        let list_ok = OnList::default();
        mark_on(cmd_list_fail, &list_fail, 1, || Cow::Borrowed("list_fail"));
        close_on(cmd_list_fail, &list_fail);
        let p_list_fail = allocs.lock().unwrap()[0].0;

        mark_on(cmd_list_ok, &list_ok, 2, || Cow::Borrowed("list_ok"));
        close_on(cmd_list_ok, &list_ok);
        let p_list_ok = allocs.lock().unwrap()[1].0;

        layer_on(crate::queues::GRAPHICS, cmd_layer_fail, false, "layer: fail");
        layer_close(cmd_layer_fail);
        let p_layer_fail = allocs.lock().unwrap()[2].0;

        let mut pl = begin_present_layer(cmd_comp_fail).unwrap();
        let p_comp_fail = allocs.lock().unwrap()[3].0;
        pl.close(cmd_comp_fail);
        pl.submitted(cmd_comp_fail, 500);

        let mut open_bad = unread_marks_with_cap(next_pool_index(), TIMING_LIST_CAPACITY, &["written_closed_zero"]);
        let p_closed_zero = open_bad.stamps.as_ref().unwrap().handle_for_test().unwrap();
        open_bad.closed = 0;

        test_hooks::set_read(Some(Box::new(move |pool, out| {
            if pool == p_list_ok {
                out.copy_from_slice(&[100, 175]);
                true
            } else {
                false
            }
        })));

        flight_sent_zones(51, crate::queues::GRAPHICS, sent(51, 0), &[&list_fail, &list_ok], true);
        {
            let mut fl = flights();
            fl.0[0].lists.push((2, open_bad));
        }
        flight_landed(51);
        retire_present_layer(cmd_comp_fail, 500);

        let destroyed = h.destroyed();
        for p in [p_list_fail, p_layer_fail, p_comp_fail, p_closed_zero] {
            assert_eq!(destroyed.iter().filter(|&&d| d == p).count(), 1);
            assert!(!h.quarantined().contains(&p));
        }
        assert!(!destroyed.contains(&p_list_ok));
        assert_eq!(h.spare_stamps_counts(), (0, 1));
        assert_eq!(h.spare_layers_len(), 0);
        assert_eq!(sums(crate::queues::GRAPHICS), vec![("list_ok".to_owned(), 1, 75)]);
        assert!(take_test_warnings().iter().any(|&(id, _)| id == 94));
        assert_eq!(h.outstanding_present(), 0);
        assert_eq!(h.live_tokens(), 0);
    }

    #[test]
    fn veprof_subsecond_and_midwindow_stop_emit_one_tail() {
        let mut h = VeprofHarness::new();
        h.set_env_mode(None);
        set_live_card_times(true).unwrap();
        let _allocs = h.install_fake_pool_alloc();
        test_hooks::set_period_ns(Some(10.0));
        let tmp = TempVeprofDir::new("subsecond");

        let path_a = tmp.file("capture_a.veprof");
        let file_a = std::fs::OpenOptions::new().write(true).create_new(true).open(&path_a).unwrap();
        let prepared_a = vesuvite_perf_format::recorder::prepare_file(
            file_a,
            path_a.clone(),
            vesuvite_perf_format::v1::RunHeader::default(),
            test_fault_noop,
        )
        .unwrap();
        let id_a = prepared_a.session_id();
        begin_capture(id_a, vesuvite_perf_format::v1::RunHeader::default());
        let guard_a = prepared_a.activate().unwrap();
        note_capture_frame(id_a, 10);

        let cmd1 = vesuvite_gpu_abi::CmdListHandle::from_parts(1, 1);
        let list1 = OnList::default();
        mark_on(cmd1, &list1, 2, || Cow::Borrowed("draws: alpha"));
        mark_on(cmd1, &list1, 4, || Cow::Borrowed("draws: zero_bad"));
        mark_on(cmd1, &list1, 6, || Cow::Borrowed("draws: back_bad"));
        close_on(cmd1, &list1);
        test_hooks::set_read(Some(Box::new(|_, out| {
            out.copy_from_slice(&[1_000, 1_150, 0, 1_050]);
            true
        })));
        flight_sent_zones(1, crate::queues::GRAPHICS, sent(1, 0), &[&list1], true);
        flight_landed(1);

        let cmd2 = vesuvite_gpu_abi::CmdListHandle::from_parts(2, 1);
        let list2 = OnList::default();
        mark_on(cmd2, &list2, 4, || Cow::Borrowed("cs: beta"));
        close_on(cmd2, &list2);
        test_hooks::set_read(Some(Box::new(|_, out| {
            out.copy_from_slice(&[2_000, 2_250]);
            true
        })));
        flight_sent_zones(2, crate::queues::GRAPHICS, Sending { kind: TitleQueue::Compute, ..sent(2, 0) }, &[&list2], true);
        flight_landed(2);

        set_live_card_times(false).unwrap();
        test_hooks::reset_queue_clock_calls();
        let tail_a = seal_capture(id_a).expect("subsecond tail emitted even after toggling card_times off");
        assert_eq!(test_hooks::queue_clock_calls(), 0);
        assert_eq!(tail_a.session_id, id_a);
        assert_eq!(tail_a.window_id, 1);
        assert_eq!((tail_a.frame_start, tail_a.frame_end), (10, 10));

        let mut drain_a = vesuvite_perf_format::recorder::begin_drain_for(id_a).unwrap();
        end_capture(id_a);
        drain_a.write_tail(tail_a).unwrap();
        drain_a.finish("f10").unwrap();
        drop(guard_a);

        let decoded_a = vesuvite_perf_format::read_capture_file(&path_a).unwrap();
        assert!(decoded_a.finished);
        assert_eq!(decoded_a.capture.footers.len(), 1);
        assert_eq!(decoded_a.capture.shader_timings.len(), 1);
        let blk = &decoded_a.capture.shader_timings[0];
        assert_eq!(blk.window_id, 1);
        assert_eq!((blk.frame_start, blk.frame_end), (10, 10));
        assert_eq!(blk.entries.len(), 2);
        let name_of = |id: u32| decoded_a.strings.resolve(id).unwrap().to_owned();
        assert_eq!(name_of(blk.entries[0].shader_name_id), "cs: beta");
        assert_eq!(blk.entries[0].queue_kind, vesuvite_perf_format::v1::QueueKind::Compute as i32);
        assert_eq!(blk.entries[0].gpu_us_total, 3);
        assert_eq!(blk.entries[0].invocations, 1);
        assert_eq!(blk.entries[0].longest_us, 3);
        assert_eq!(name_of(blk.entries[1].shader_name_id), "draws: alpha");
        assert_eq!(blk.entries[1].queue_kind, vesuvite_perf_format::v1::QueueKind::Direct as i32);
        assert_eq!(blk.entries[1].gpu_us_total, 2);
        assert_eq!(blk.entries[1].invocations, 1);
        assert_eq!(blk.entries[1].longest_us, 2);

        set_live_card_times(true).unwrap();
        let path_b = tmp.file("capture_b.veprof");
        let file_b = std::fs::OpenOptions::new().write(true).create_new(true).open(&path_b).unwrap();
        let prepared_b = vesuvite_perf_format::recorder::prepare_file(
            file_b,
            path_b.clone(),
            vesuvite_perf_format::v1::RunHeader::default(),
            test_fault_noop,
        )
        .unwrap();
        let id_b = prepared_b.session_id();
        begin_capture(id_b, vesuvite_perf_format::v1::RunHeader::default());
        let guard_b = prepared_b.activate().unwrap();
        note_capture_frame(id_b, 20);
        note_capture_frame(id_b, 25);

        let cmd3 = vesuvite_gpu_abi::CmdListHandle::from_parts(3, 1);
        let list3 = OnList::default();
        mark_on(cmd3, &list3, 10, || Cow::Borrowed("draws: win1"));
        close_on(cmd3, &list3);
        test_hooks::set_read(Some(Box::new(|_, out| {
            out.copy_from_slice(&[5_000, 6_000]);
            true
        })));
        flight_sent_zones(3, crate::queues::GRAPHICS, sent(3, 0), &[&list3], true);
        flight_landed(3);

        flush_veprof_shader_timings_with(
            id_b,
            |_| Some(1_000),
            |_, _, _, _, _, _| vesuvite_perf_format::recorder::Publish::Full,
        );
        assert!(!TIMING_WINDOW.lock().unwrap().as_ref().unwrap().is_empty());
        assert_eq!(TIMING_WINDOW.lock().unwrap().as_ref().unwrap().emitted, 0);

        flush_veprof_shader_timings(id_b);
        assert!(TIMING_WINDOW.lock().unwrap().as_ref().unwrap().is_empty());
        assert_eq!(TIMING_WINDOW.lock().unwrap().as_ref().unwrap().emitted, 1);

        let cmd4 = vesuvite_gpu_abi::CmdListHandle::from_parts(4, 1);
        let list4 = OnList::default();
        mark_on(cmd4, &list4, 11, || Cow::Borrowed("draws: win2_late"));
        close_on(cmd4, &list4);
        flight_sent_zones(4, crate::queues::GRAPHICS, sent(4, 0), &[&list4], true);
        flight_landed(4);

        let tail_b = seal_capture(id_b).expect("mid-window partial tail");
        assert_eq!(tail_b.window_id, 2);
        assert_eq!((tail_b.frame_start, tail_b.frame_end), (25, 25));

        let mut drain_b = vesuvite_perf_format::recorder::begin_drain_for(id_b).unwrap();
        end_capture(id_b);
        drain_b.write_tail(tail_b).unwrap();
        drain_b.finish("f10").unwrap();
        drop(guard_b);

        let decoded_b = vesuvite_perf_format::read_capture_file(&path_b).unwrap();
        assert!(decoded_b.finished);
        assert_eq!(decoded_b.capture.footers.len(), 1);
        assert_eq!(decoded_b.capture.shader_timings.len(), 2);
        assert_eq!(decoded_b.capture.shader_timings[0].window_id, 1);
        assert_eq!(
            (decoded_b.capture.shader_timings[0].frame_start, decoded_b.capture.shader_timings[0].frame_end),
            (20, 25)
        );
        assert_eq!(decoded_b.capture.shader_timings[1].window_id, 2);
        assert_eq!(
            (decoded_b.capture.shader_timings[1].frame_start, decoded_b.capture.shader_timings[1].frame_end),
            (25, 25)
        );

        begin_capture(300, vesuvite_perf_format::v1::RunHeader::default());
        assert!(seal_capture(300).is_none());
        end_capture(300);

        begin_capture(301, vesuvite_perf_format::v1::RunHeader::default());
        test_hooks::set_current_frame(Some(77));
        let cmd5 = vesuvite_gpu_abi::CmdListHandle::from_parts(5, 1);
        let list5 = OnList::default();
        mark_on(cmd5, &list5, 12, || Cow::Borrowed("draws: no_present"));
        close_on(cmd5, &list5);
        flight_sent_zones(5, crate::queues::GRAPHICS, sent(5, 0), &[&list5], true);
        flight_landed(5);
        let mut published = Vec::new();
        flush_veprof_shader_timings_with(
            301,
            |_| Some(500),
            |_, wid, fs, fe, _, entries| {
                published.push((wid, fs, fe, entries.len()));
                vesuvite_perf_format::recorder::Publish::Accepted
            },
        );
        assert_eq!(published, vec![(1, 77, 77, 1)]);
        assert!(seal_capture(301).is_none());
        end_capture(301);

        begin_capture(302, vesuvite_perf_format::v1::RunHeader::default());
        let cmd6 = vesuvite_gpu_abi::CmdListHandle::from_parts(6, 1);
        let list6 = OnList::default();
        mark_on(cmd6, &list6, 13, || Cow::Borrowed("draws: seal_wins"));
        close_on(cmd6, &list6);
        flight_sent_zones(6, crate::queues::GRAPHICS, sent(6, 0), &[&list6], true);
        flight_landed(6);
        let sealed = seal_capture(302);
        assert!(sealed.is_some());
        let mut late_pub = 0usize;
        flush_veprof_shader_timings_with(
            302,
            |_| Some(800),
            |_, _, _, _, _, _| {
                late_pub += 1;
                vesuvite_perf_format::recorder::Publish::Accepted
            },
        );
        assert_eq!(late_pub, 0);
        end_capture(302);

        begin_capture(303, vesuvite_perf_format::v1::RunHeader::default());
        test_hooks::set_period_ns(Some(0.0));
        let cmd7 = vesuvite_gpu_abi::CmdListHandle::from_parts(7, 1);
        let list7 = OnList::default();
        mark_on(cmd7, &list7, 14, || Cow::Borrowed("draws: invalid_period"));
        close_on(cmd7, &list7);
        flight_sent_zones(7, crate::queues::GRAPHICS, sent(7, 0), &[&list7], true);
        flight_landed(7);
        assert!(seal_capture(303).is_none());
        end_capture(303);
        assert!(take_test_warnings().iter().any(|&(id, _)| id == 303));
        assert_eq!(h.live_tokens(), 0);
    }

    #[test]
    fn veprof_commit_capture_frame_serializes_with_seal_capture() {
        let mut h = VeprofHarness::new();
        h.set_env_mode(None);
        set_live_card_times(true).unwrap();
        let _allocs = h.install_fake_pool_alloc();
        test_hooks::set_period_ns(Some(1_000.0));
        test_hooks::set_current_frame(Some(1));
        test_hooks::set_read(Some(Box::new(|_, out| {
            out.copy_from_slice(&[1_000, 1_500]);
            true
        })));
        let tmp = TempVeprofDir::new("commit_seal");

        let path_a = tmp.file("commit_before_seal.veprof");
        let file_a = std::fs::OpenOptions::new().write(true).create_new(true).open(&path_a).unwrap();
        let prepared_a = vesuvite_perf_format::recorder::prepare_file(
            file_a,
            path_a.clone(),
            vesuvite_perf_format::v1::RunHeader::default(),
            test_fault_noop,
        )
        .unwrap();
        let id_a = prepared_a.session_id();
        begin_capture(id_a, vesuvite_perf_format::v1::RunHeader::default());
        let guard_a = prepared_a.activate().unwrap();

        let cmd_a = vesuvite_gpu_abi::CmdListHandle::from_parts(1, 1);
        let list_a = OnList::default();
        mark_on(cmd_a, &list_a, 1, || Cow::Borrowed("draws: serialized_tail"));
        close_on(cmd_a, &list_a);
        flight_sent_zones(1, crate::queues::GRAPHICS, sent(1, 0), &[&list_a], true);
        flight_landed(1);

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (seal_started_tx, seal_started_rx) = std::sync::mpsc::channel();
        let seal_done = Arc::new(AtomicBool::new(false));
        let seal_done_commit = Arc::clone(&seal_done);
        let sample_42 = vesuvite_perf_format::v1::FrameSample {
            frame_index: 42,
            timestamp_ns: 100,
            ..Default::default()
        };
        let commit_thread = std::thread::spawn(move || {
            commit_capture_frame_with(id_a, 42, sample_42, move |sid, sample| {
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                assert!(!seal_done_commit.load(Ordering::Acquire));
                vesuvite_perf_format::recorder::record_frame_for(sid, sample)
            })
        });
        entered_rx.recv().unwrap();

        let seal_done_thread = Arc::clone(&seal_done);
        let seal_thread = std::thread::spawn(move || {
            seal_started_tx.send(()).unwrap();
            let tail = seal_capture(id_a);
            seal_done_thread.store(true, Ordering::Release);
            tail
        });
        seal_started_rx.recv().unwrap();
        assert!(TIMING_WINDOW.try_lock().is_err());
        assert!(!seal_done.load(Ordering::Acquire));
        release_tx.send(()).unwrap();

        assert_eq!(commit_thread.join().unwrap(), vesuvite_perf_format::recorder::Publish::Accepted);
        let tail_a = seal_thread.join().unwrap().expect("detached tail must reflect accepted frame");
        assert!(seal_done.load(Ordering::Acquire));
        assert_eq!((tail_a.frame_start, tail_a.frame_end), (1, 42));

        assert_eq!(vesuvite_perf_format::recorder::session_id(), id_a);
        let sample_99 = vesuvite_perf_format::v1::FrameSample {
            frame_index: 99,
            timestamp_ns: 200,
            ..Default::default()
        };
        assert_eq!(
            commit_capture_frame(id_a, 99, sample_99),
            vesuvite_perf_format::recorder::Publish::Stale
        );

        let mut drain_a = vesuvite_perf_format::recorder::begin_drain_for(id_a).unwrap();
        end_capture(id_a);
        drain_a.write_tail(tail_a).unwrap();
        drain_a.finish("test").unwrap();
        drop(guard_a);

        let decoded_a = vesuvite_perf_format::read_capture_file(&path_a).unwrap();
        assert!(decoded_a.finished);
        assert_eq!(decoded_a.capture.frames.len(), 1);
        assert_eq!(decoded_a.capture.frames[0].frame_index, 42);
        assert_eq!(decoded_a.capture.shader_timings.len(), 1);
        assert_eq!(
            (decoded_a.capture.shader_timings[0].frame_start, decoded_a.capture.shader_timings[0].frame_end),
            (1, 42)
        );

        let id_b = id_a + 1;
        begin_capture(id_b, vesuvite_perf_format::v1::RunHeader::default());
        let cmd_b = vesuvite_gpu_abi::CmdListHandle::from_parts(2, 1);
        let list_b = OnList::default();
        mark_on(cmd_b, &list_b, 2, || Cow::Borrowed("draws: full_not_noted"));
        close_on(cmd_b, &list_b);
        flight_sent_zones(2, crate::queues::GRAPHICS, sent(2, 0), &[&list_b], true);
        flight_landed(2);
        assert_eq!(
            commit_capture_frame_with(
                id_b,
                50,
                vesuvite_perf_format::v1::FrameSample { frame_index: 50, ..Default::default() },
                |_, _| vesuvite_perf_format::recorder::Publish::Accepted,
            ),
            vesuvite_perf_format::recorder::Publish::Accepted
        );
        assert_eq!(
            commit_capture_frame_with(
                id_b,
                77,
                vesuvite_perf_format::v1::FrameSample { frame_index: 77, ..Default::default() },
                |_, _| vesuvite_perf_format::recorder::Publish::Full,
            ),
            vesuvite_perf_format::recorder::Publish::Full
        );
        let tail_b = seal_capture(id_b).expect("tail for b");
        assert_eq!((tail_b.frame_start, tail_b.frame_end), (1, 50));
        end_capture(id_b);
        assert_eq!(h.live_tokens(), 0);
    }

    #[test]
    fn veprof_stale_generation_cannot_repopulate_diagnostics_after_disable_or_reenable() {
        let mut h = VeprofHarness::new();
        h.set_env_mode(None);
        let _allocs = h.install_fake_pool_alloc();
        let _writes = h.install_fake_writer();
        let g = crate::queues::GRAPHICS;

        set_live_card_times(true).unwrap();
        let mode_gen1 = mode_snapshot();
        assert!(mode_gen1.times);
        let gen1 = mode_gen1.generation;

        let stale_held_tag = (pack_clock_tag(g, gen1), 100);
        let stale_sent = Sending {
            submission: 7,
            clock: 150,
            clock_hz: 1_000_000,
            kind: TitleQueue::Direct,
            origin: SendOrigin::ReleasedPart,
            held_at: 100,
            timing_gen: gen1,
            ..Sending::default()
        };
        let mut stale_marks = closed_marks(&[100, 0, 50, 140], &["draws: zero", "draws: back", "draws: ok"]);
        stale_marks.timing_gen = gen1;
        let cmd = vesuvite_gpu_abi::CmdListHandle::from_parts(9, 1);
        let stale_full_list = OnList::default();
        assert!(marked_with_mode(
            cmd,
            &stale_full_list,
            10,
            None,
            Cow::Borrowed("layer: gen1_slot0"),
            LAYER_CAPACITY,
            mode_gen1,
        ));

        let (captured_tx, captured_rx) = std::sync::mpsc::channel();
        let (after_disable_tx, after_disable_rx) = std::sync::mpsc::channel();
        let paused_disable = std::thread::spawn(move || {
            let snap = mode_snapshot();
            assert!(snap.times && snap.generation == gen1);
            captured_tx.send(()).unwrap();
            after_disable_rx.recv().unwrap();
            record_frame_for_gen(snap.generation);
            record_behind_for_gen(g, WAIT_COPY, snap.generation);
            record_full_for_gen(snap.generation);
            record_held_for_gen(&stale_sent, snap.generation);
        });
        captured_rx.recv().unwrap();

        let (captured2_tx, captured2_rx) = std::sync::mpsc::channel();
        let (after_reenable_tx, after_reenable_rx) = std::sync::mpsc::channel();
        let paused_reenable = std::thread::spawn(move || {
            let snap = mode_snapshot();
            assert!(snap.times && snap.generation == gen1);
            captured2_tx.send(()).unwrap();
            after_reenable_rx.recv().unwrap();
            record_frame_for_gen(snap.generation);
            record_behind_for_gen(g, WAIT_COPY, snap.generation);
            record_full_for_gen(snap.generation);
            record_held_for_gen(&stale_sent, snap.generation);
        });
        captured2_rx.recv().unwrap();

        frame();
        behind(g, WAIT_COPY);
        record_full_for_gen(gen1);
        record_held_for_gen(&stale_sent, gen1);
        assert_eq!(FRAMES.load(Ordering::Relaxed), 1);
        assert_eq!(WAITS[g].load(Ordering::Relaxed), WAIT_COPY);
        assert_eq!(FULL.load(Ordering::Relaxed), 1);

        set_live_card_times(false).unwrap();
        after_disable_tx.send(()).unwrap();
        paused_disable.join().unwrap();

        assert!(!marked_with_mode(
            cmd,
            &stale_full_list,
            12,
            None,
            Cow::Borrowed("layer: gen1_overflow_after_off"),
            LAYER_CAPACITY,
            mode_gen1,
        ));
        flight_sent_zones(1, g, stale_sent, &[], true);
        emit_land_warnings(land_inner(g, TitleQueue::Direct, &stale_marks, stale_sent, 0, DiagMode::Live, false));
        test_hooks::reset_queue_clock_calls();
        frame();
        behind(g, WAIT_COPY);
        assert_eq!(stamp_held(g), UNSTAMPED);
        let _entry = call_entered();
        assert_eq!(test_hooks::queue_clock_calls(), 0);

        assert_eq!(FRAMES.load(Ordering::Relaxed), 0);
        assert_eq!(WAITS[g].load(Ordering::Relaxed), 0);
        assert_eq!(FULL.load(Ordering::Relaxed), 0);
        assert_eq!(SKIPPED.load(Ordering::Relaxed), 0);
        assert_eq!(OMITTED_SPANS[g].load(Ordering::Relaxed), 0);
        assert_eq!(take_held_for(), HeldFor::default());
        assert!(SUMS[g].lock().unwrap().is_none());
        assert!(SPANS[g].lock().unwrap().spans.is_empty());
        assert_eq!(READ_BACKS[g].lock().unwrap().ticks, 0);
        assert_eq!(BY_KIND.lock().unwrap()[g][TitleQueue::Direct as usize][report::Class::Draws as usize].ticks, 0);

        set_live_card_times(true).unwrap();
        let gen3 = mode_snapshot().generation;
        assert_ne!(gen3, gen1);

        after_reenable_tx.send(()).unwrap();
        paused_reenable.join().unwrap();

        assert!(!marked_with_mode(
            cmd,
            &stale_full_list,
            14,
            None,
            Cow::Borrowed("layer: gen1_overflow_in_gen3"),
            LAYER_CAPACITY,
            mode_gen1,
        ));
        flight_sent_zones(2, g, stale_sent, &[], true);
        emit_land_warnings(land_inner(g, TitleQueue::Direct, &stale_marks, stale_sent, 0, DiagMode::Live, false));
        {
            let _rel = releasing(stale_held_tag);
            let sent_gen3 = Sending::now_for_gen(g, TitleQueue::Direct, gen3);
            assert_eq!(sent_gen3.held_at, 0);
        }

        assert_eq!(FRAMES.load(Ordering::Relaxed), 0);
        assert_eq!(WAITS[g].load(Ordering::Relaxed), 0);
        assert_eq!(FULL.load(Ordering::Relaxed), 0);
        assert_eq!(SKIPPED.load(Ordering::Relaxed), 0);
        assert_eq!(OMITTED_SPANS[g].load(Ordering::Relaxed), 0);
        assert_eq!(take_held_for(), HeldFor::default());
        assert!(SUMS[g].lock().unwrap().is_none());
        assert!(SPANS[g].lock().unwrap().spans.is_empty());

        behind(g, WAIT_OTHER);
        assert_eq!(WAITS[g].load(Ordering::Relaxed), WAIT_OTHER);
        clear_waits_for_gen(g, gen1);
        assert_eq!(take_waits_for_gen(g, gen1), 0);
        assert_eq!(WAITS[g].load(Ordering::Relaxed), WAIT_OTHER);
        frame();
        assert_eq!(FRAMES.load(Ordering::Relaxed), 1);
        record_full_for_gen(gen3);
        assert_eq!(FULL.load(Ordering::Relaxed), 1);
        let fresh_sent = Sending { timing_gen: gen3, ..stale_sent };
        flight_sent_zones(3, g, fresh_sent, &[], true);
        assert_eq!(take_held_for().count, 1);

        drop(stale_full_list);
        drop(stale_marks);
        assert_eq!(h.live_tokens(), 0);
    }

    #[test]
    fn veprof_prepare_capture_does_not_admit_producers_before_activate() {
        let mut h = VeprofHarness::new();
        h.set_env_mode(None);
        let _allocs = h.install_fake_pool_alloc();
        let _writes = h.install_fake_writer();
        test_hooks::set_period_ns(Some(1_000.0));
        set_live_card_times(true).unwrap();
        let id = 777;
        prepare_capture(id, vesuvite_perf_format::v1::RunHeader::default());
        assert_eq!(OPEN_CAPTURE_ID.load(Ordering::Acquire), 0);
        assert!(!crate::host::vk_stats_on());

        let list = OnList::default();
        let cmd = vesuvite_gpu_abi::CmdListHandle::from_parts(99, 1);
        let g = crate::queues::GRAPHICS;
        assert!(marked_with_mode(
            cmd,
            &list,
            10,
            None,
            Cow::Borrowed("pre_commit_shader"),
            TIMING_LIST_CAPACITY,
            mode_snapshot(),
        ));
        close_on(cmd, &list);
        let sent = Sending::at(g, TitleQueue::Direct, 100, 1_000_000);
        {
            let mut m = list.take_closed().expect("closed marks");
            assert_eq!(m.capture_id, 0, "pre-commit mark must not inherit uncommitted capture id");
            let mut f = Flight {
                submission: 1,
                queue: g,
                sent,
                send_capture_id: OPEN_CAPTURE_ID.load(Ordering::Relaxed),
                failed: false,
                lists: vec![(0, std::mem::take(&mut m))],
                layers: Vec::new(),
            };
            read_flight(&mut f, |_pool, out| {
                out[0] = 1000;
                out[1] = 2500;
                true
            });
            land_flight(&mut f, false, false);
            spare(f);
        }
        assert!(seal_capture(id).is_none(), "pre-commit work must not enter capture window");
        end_capture(id);
        assert_eq!(h.live_tokens(), 0);
    }
}

/// The tests of two modules that read [`HELD_FOR`] take this.
#[cfg(test)]
pub(crate) static HELD_LOCK: Mutex<()> = Mutex::new(());

/// What a release in progress on this thread stands at, for the queue's tests.
#[cfg(test)]
pub(crate) fn release_probe() -> (SendOrigin, (usize, u64), (usize, u64)) {
    (ORIGIN.get(), HELD_AT.get(), ENTERED.get())
}

/// The title's call entered on this thread at graphics clock `clock`, as [`call_entered`] enters it with the sums on, for the queue's tests.
#[cfg(test)]
pub(crate) fn enter_graphics_at(clock: u64) -> CallEntry {
    enter_at((crate::queues::GRAPHICS, clock))
}

/// A batch this thread sends now on row `queue` at `clock`, through [`flight_sent`]'s accounting at a 1 MHz clock, for the queue's tests.
#[cfg(test)]
pub(crate) fn flight_sent_on_test_clock(queue: usize, clock: u64) {
    let sent = Sending::at(queue, TitleQueue::Direct, clock, 1_000_000);
    flight_sent_inner(sent.submission, queue, sent, &[]);
}

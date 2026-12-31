//! Background worker prewarm, on-demand draw compilation, and residency management for host pipelines.

use std::collections::{HashMap, VecDeque};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::{Shader, interface};
use super::host::{GraphicsState, HostPipeline};

struct FragPsGroupState {
    remaining_jobs: usize,
    covered_variants: usize,
    keys: Vec<[u8; 32]>,
}

pub(super) struct FragPsGroup {
    ps_alias: [u8; 32],
    coverage_sidecar: [u8; 32],
    expected_variants: usize,
    state: Mutex<FragPsGroupState>,
}

impl FragPsGroup {
    fn new(
        ps_alias: [u8; 32],
        coverage_sidecar: [u8; 32],
        expected_variants: usize,
        stored_variants: usize,
        stored_keys: Vec<[u8; 32]>,
        queued_jobs: usize,
    ) -> Self {
        let mut keys = Vec::with_capacity(stored_keys.len() + queued_jobs);
        for key in stored_keys {
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
        Self {
            ps_alias,
            coverage_sidecar,
            expected_variants,
            state: Mutex::new(FragPsGroupState {
                remaining_jobs: queued_jobs,
                covered_variants: stored_variants,
                keys,
            }),
        }
    }

    fn complete_keys(&self, new_keys: &[[u8; 32]], ops: &impl StagePrecompileOps) {
        let to_bind = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if !new_keys.is_empty() {
                state.covered_variants += 1;
                for &key in new_keys {
                    if !state.keys.contains(&key) {
                        state.keys.push(key);
                    }
                }
            }
            state.remaining_jobs = state.remaining_jobs.saturating_sub(1);
            if state.remaining_jobs == 0
                && state.covered_variants == self.expected_variants
                && !state.keys.is_empty()
            {
                let mut keys = state.keys.clone();
                keys.sort_unstable();
                Some(keys)
            } else {
                None
            }
        };
        if let Some(keys) = to_bind
            && ops.binary_active()
        {
            ops.bind_keys(&self.ps_alias, &keys, &self.coverage_sidecar);
        }
    }

    fn complete_failed(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.remaining_jobs = state.remaining_jobs.saturating_sub(1);
    }
}

pub(super) enum StagePrewarm {
    Compute {
        alias: [u8; 32],
        alias_key: String,
    },
    PreRast {
        alias: [u8; 32],
    },
    Frag {
        stage_alias: [u8; 32],
        group: Option<Arc<FragPsGroup>>,
        group_done: AtomicBool,
    },
    /// The push plans of a pipeline the title just created ([`interface::plan_now`]): translates its shaders and makes nothing.
    Plan {
        quad: bool,
        key: String,
    },
}

pub(super) trait StagePrecompileOps {
    fn binary_active(&self) -> bool;
    fn cache_mode(&self) -> vesuvite_gpu_abi::identity::CacheModeSet {
        vesuvite_gpu_abi::identity::CacheModeSet::EMPTY
    }
    /// Test mocks only: live planning never trusts a bare alias, it verifies exact sidecars.
    #[cfg(test)]
    fn has_alias(&self, alias: &[u8; 32]) -> bool;
    fn alias_keys(&self, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>>;
    fn get_sidecar(&self, alias: &[u8; 32]) -> Option<Vec<u8>>;
    fn bind_keys(&self, alias: &[u8; 32], keys: &[[u8; 32]], sidecar: &[u8]);
    fn precompile_compute(
        &self,
        shaders: &[Arc<Shader>],
        alias_key: &str,
    ) -> Option<vesuvite_gpu_abi::PrecompileResult>;
    fn precompile_pre_rast(
        &self,
        shaders: &[Arc<Shader>],
        graphics: &GraphicsState,
        alias: &[u8; 32],
    ) -> Option<vesuvite_gpu_abi::PrecompileResult>;
    fn precompile_frag(
        &self,
        shaders: &[Arc<Shader>],
        graphics: &GraphicsState,
        aliases: &[&[u8; 32]],
    ) -> Option<vesuvite_gpu_abi::PrecompileResult>;
}

struct HostStagePrecompileOps;

impl StagePrecompileOps for HostStagePrecompileOps {
    fn binary_active(&self) -> bool {
        crate::host::host().is_some_and(|h| h.backend().pipeline_binary_active())
    }

    fn cache_mode(&self) -> vesuvite_gpu_abi::identity::CacheModeSet {
        crate::host::host().map_or(vesuvite_gpu_abi::identity::CacheModeSet::EMPTY, |h| super::host::sidecar::cache_mode_of(h.backend()))
    }

    #[cfg(test)]
    fn has_alias(&self, alias: &[u8; 32]) -> bool {
        crate::host::host().is_some_and(|h| h.backend().pipeline_binary_has_alias(alias))
    }

    fn alias_keys(&self, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
        crate::host::host().and_then(|h| h.backend().pipeline_binary_alias_keys(alias))
    }

    fn get_sidecar(&self, alias: &[u8; 32]) -> Option<Vec<u8>> {
        crate::host::host().and_then(|h| h.backend().pipeline_binary_get_sidecar(alias))
    }

    fn bind_keys(&self, alias: &[u8; 32], keys: &[[u8; 32]], sidecar: &[u8]) {
        if let Some(h) = crate::host::host() {
            h.backend().pipeline_binary_bind_keys(alias, keys, sidecar);
        }
    }

    fn precompile_compute(
        &self,
        shaders: &[Arc<Shader>],
        alias_key: &str,
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        HostPipeline::precompile_compute(shaders, alias_key)
    }

    fn precompile_pre_rast(
        &self,
        shaders: &[Arc<Shader>],
        graphics: &GraphicsState,
        alias: &[u8; 32],
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        HostPipeline::precompile_pre_rast(shaders, graphics, alias)
    }

    fn precompile_frag(
        &self,
        shaders: &[Arc<Shader>],
        graphics: &GraphicsState,
        aliases: &[&[u8; 32]],
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        HostPipeline::precompile_frag(shaders, graphics, false, aliases)
    }
}

/// What live startup planning reads from the device and its caches, so it runs against a mock backend in tests.
pub(super) trait LivePrewarmOps: StagePrecompileOps {
    fn caps(&self) -> vesuvite_gpu_abi::DeviceCapabilities;
    /// Whether the driver-cache path warmed `key` in an earlier run (no binary store).
    fn key_warmed(&self, key: &str) -> bool;
    fn probe_driver_cache(&self, p: &Pending) -> Option<super::blobs::Probe<()>>;
}

impl LivePrewarmOps for HostStagePrecompileOps {
    fn caps(&self) -> vesuvite_gpu_abi::DeviceCapabilities {
        crate::host::host().map(|h| h.backend().capabilities()).unwrap_or_default()
    }

    fn key_warmed(&self, key: &str) -> bool {
        super::blobs::linux_key_warmed(key)
    }

    fn probe_driver_cache(&self, p: &Pending) -> Option<super::blobs::Probe<()>> {
        p.probe_driver_cache()
    }
}

/// Whether every stage of `shaders` is translated already (the pixel stage as its `quad` variant), so canonical ids cost no translation.
fn translated_already(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> bool {
    let dual_src = g.is_some_and(|g| super::host::ps_uses_dual_src(&g.blend, &g.targets));
    shaders.iter().all(|s| match s.stage {
        "pixel" => s.ps_translated_if_ready(quad, dual_src).is_some(),
        _ => s.translated_if_ready().is_some(),
    })
}

/// Whether the vertex or mesh stage the pre-raster library is made from is translated already.
fn pre_rast_translated_already(shaders: &[Arc<Shader>]) -> bool {
    let first = shaders.iter().find(|s| s.stage == "mesh").or_else(|| shaders.iter().find(|s| s.stage == "vertex"));
    first.is_some_and(|s| s.translated_if_ready().is_some())
}

/// The compute identity an alias must realize, with its canonical ids once `shaders` are translated.
fn expected_compute_identity(
    shaders: &[Arc<Shader>],
    mode: vesuvite_gpu_abi::identity::CacheModeSet,
) -> super::host::sidecar::ExpectedStageIdentity {
    let want = super::host::sidecar::ExpectedStageIdentity::compute();
    let ids = translated_already(shaders, None, false)
        .then(|| {
            let _code = PrepareCodeHold::begin();
            HostPipeline::expected_compute_identity_digests(shaders, mode)
        })
        .flatten();
    match ids {
        Some(ids) => want.with_ids(ids),
        None => want,
    }
}

/// [`expected_identity_for_pending_in`] without a cache mode: the shape alone for untranslated shaders.
#[cfg(test)]
pub(super) fn expected_identity_for_pending(
    p: &Pending,
    kind: super::host::sidecar::AliasKind,
) -> Option<super::host::sidecar::ExpectedStageIdentity> {
    expected_identity_for_pending_in(p, kind, vesuvite_gpu_abi::identity::CacheModeSet::EMPTY)
}

/// The stage identity `p`'s executable alias of `kind` must realize in `mode`, with canonical ids once translated; `None` without graphics state, which is never a hit.
pub(super) fn expected_identity_for_pending_in(
    p: &Pending,
    kind: super::host::sidecar::AliasKind,
    mode: vesuvite_gpu_abi::identity::CacheModeSet,
) -> Option<super::host::sidecar::ExpectedStageIdentity> {
    use super::host::sidecar::ExpectedStageIdentity;
    if p.computes() {
        return Some(expected_compute_identity(p.shaders(), mode));
    }
    let g = p.effective_graphics()?;
    let want = ExpectedStageIdentity::graphics(kind, p.shaders(), g, p.is_quad());
    let ids = translated_already(p.shaders(), Some(g), p.is_quad())
        .then(|| {
            let _code = PrepareCodeHold::begin();
            let icaps = vesuvite_gpu_abi::identity::IdentityCaps::of(&super::host::active_device_caps());
            HostPipeline::expected_graphics_identity_digests(p.shaders(), g, p.is_quad(), kind, &icaps, mode)
        })
        .flatten();
    Some(match ids {
        Some(ids) => want.with_ids(ids),
        None => want,
    })
}

/// [`resolve_pending_alias_exact_in`] without a cache mode.
#[cfg(test)]
fn resolve_pending_alias_exact(
    p: &Pending,
    alias: &[u8; 32],
    kind: super::host::sidecar::AliasKind,
    alias_keys: impl FnOnce(&[u8; 32]) -> Option<Vec<[u8; 32]>>,
    get_sidecar: impl FnOnce(&[u8; 32]) -> Option<Vec<u8>>,
) -> Option<super::host::sidecar::ResolvedAlias> {
    resolve_pending_alias_exact_in(p, alias, kind, vesuvite_gpu_abi::identity::CacheModeSet::EMPTY, alias_keys, get_sidecar)
}

/// Resolves `alias` as `p`'s executable alias of `kind` in `mode` with exact stage identity, recording any miss.
fn resolve_pending_alias_exact_in(
    p: &Pending,
    alias: &[u8; 32],
    kind: super::host::sidecar::AliasKind,
    mode: vesuvite_gpu_abi::identity::CacheModeSet,
    alias_keys: impl FnOnce(&[u8; 32]) -> Option<Vec<[u8; 32]>>,
    get_sidecar: impl FnOnce(&[u8; 32]) -> Option<Vec<u8>>,
) -> Option<super::host::sidecar::ResolvedAlias> {
    let want = expected_identity_for_pending_in(p, kind, mode)?;
    super::host::sidecar::resolve_warm_alias_exact(alias, &want, alias_keys, get_sidecar)
}

/// Whether the pre-raster stage alias holds one content key and the exact stage sidecar for `shaders` under `g`; a legacy empty sidecar never does.
fn pre_rast_stage_stored(
    alias: &[u8; 32],
    shaders: &[Arc<Shader>],
    g: &GraphicsState,
    caps: &vesuvite_gpu_abi::DeviceCapabilities,
    mode: vesuvite_gpu_abi::identity::CacheModeSet,
    alias_keys: impl FnOnce(&[u8; 32]) -> Option<Vec<[u8; 32]>>,
    get_sidecar: impl FnOnce(&[u8; 32]) -> Option<Vec<u8>>,
) -> bool {
    use super::host::sidecar::{self, AliasKind, ExpectedStageIdentity};
    let want = ExpectedStageIdentity::graphics(AliasKind::Gpl, shaders, g, false);
    let id = pre_rast_translated_already(shaders)
        .then(|| {
            let _code = PrepareCodeHold::begin();
            HostPipeline::expected_pre_rast_stage_id(shaders, g, *caps, mode)
        })
        .flatten();
    sidecar::verify_pre_rast_stage_alias(alias, want.mesh, want.rects, id, alias_keys, get_sidecar)
}

/// The fragment stage alias's content key when it holds the exact stage sidecar for `shaders` under `g` (as the `quad` variant); a legacy empty sidecar never does.
fn frag_stage_stored_keys(
    alias: &[u8; 32],
    shaders: &[Arc<Shader>],
    g: &GraphicsState,
    quad: bool,
    mode: vesuvite_gpu_abi::identity::CacheModeSet,
    alias_keys: impl FnOnce(&[u8; 32]) -> Option<Vec<[u8; 32]>>,
    get_sidecar: impl FnOnce(&[u8; 32]) -> Option<Vec<u8>>,
) -> Option<Vec<[u8; 32]>> {
    use super::host::sidecar::{self, AliasKind, ExpectedStageIdentity};
    let want = ExpectedStageIdentity::graphics(AliasKind::Gpl, shaders, g, quad);
    let id = translated_already(shaders, Some(g), quad)
        .then(|| {
            let _code = PrepareCodeHold::begin();
            HostPipeline::expected_frag_stage_id(shaders, g, quad, mode)
        })
        .flatten();
    sidecar::verify_frag_stage_alias(alias, want.has_ps, want.quad_stage, id, alias_keys, get_sidecar)
}

fn hex_prefix(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(32);
    for &b in &bytes[..16] {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// What a making keeps resident once made: a key drawn before, a quad mask variant under the commit guard, or every graphics pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MakeResidency {
    pub(super) keep_drawn: bool,
    pub(super) keep_quad: bool,
    pub(super) keep_graphics: bool,
}

/// What [`Pending::make_with`] builds, warms and keeps through, so tests drive the production completion path on a test backend.
pub(super) trait LiveMakeBackend {
    /// A stage prewarm job's outcome ([`Pending::run_stage_prewarm_outcome`]); `None` for an executable.
    fn run_stage(&self, p: &Pending) -> Option<bool>;
    /// Builds an executable (the quad mask variant when `quad`) publishing its alias under `key`.
    fn build(&self, shaders: &[Arc<Shader>], graphics: Option<&Arc<GraphicsState>>, quad: bool, key: &str) -> Option<HostPipeline>;
    /// Warms the graphics stage libraries of an executable, pinned when `pin`, publishing its alias under `key`.
    fn warm_graphics(
        &self,
        shaders: &[Arc<Shader>],
        graphics: Option<&GraphicsState>,
        quad: bool,
        pin: bool,
        key: &str,
    ) -> super::host::WarmOutcome;
    /// What residency keeps of `p` once made.
    fn keep_resident(&self, p: &Pending) -> MakeResidency;
    /// Whether the persistent pipeline binary store is active on this backend.
    fn pipeline_binary_active(&self) -> bool {
        false
    }
}

/// The host device and this process's residency policy.
struct HostLiveMakeBackend;

impl LiveMakeBackend for HostLiveMakeBackend {
    fn run_stage(&self, p: &Pending) -> Option<bool> {
        p.run_stage_prewarm_outcome(&HostStagePrecompileOps)
    }

    fn build(&self, shaders: &[Arc<Shader>], graphics: Option<&Arc<GraphicsState>>, quad: bool, key: &str) -> Option<HostPipeline> {
        HostPipeline::new_with_alias(shaders, graphics, quad, Some(key))
    }

    fn warm_graphics(
        &self,
        shaders: &[Arc<Shader>],
        graphics: Option<&GraphicsState>,
        quad: bool,
        pin: bool,
        key: &str,
    ) -> super::host::WarmOutcome {
        HostPipeline::warm_graphics_pinned_with_alias(shaders, graphics, quad, pin, Some(key))
    }

    fn keep_resident(&self, p: &Pending) -> MakeResidency {
        let compute = p.computes();
        // Quad mask variants stay resident under the commit guard so dithered draws do not flicker on first use.
        MakeResidency {
            keep_drawn: !compute && keep_drawn_pipeline(&p.key),
            keep_quad: !compute && keeps_quad_variant(p.base.is_some(), DRAWN_COMMIT_LOW.load(Ordering::Relaxed)),
            keep_graphics: keep_graphics_pipelines(),
        }
    }

    fn pipeline_binary_active(&self) -> bool {
        crate::host::host().is_some_and(|h| h.backend().pipeline_binary_active())
    }
}

pub(super) fn skip_warm_graphics_prepass(keep_resident: bool, pipeline_binary_active: bool) -> bool {
    keep_resident && pipeline_binary_active
}

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Arc<GraphicsState>>,
    /// Whether its `shaders` have a form under records, or why it is not made ([`interface::choose`]).
    choice: interface::Choice,
    /// The run it was chosen in, which its quad mask variant is of too.
    run: Result<interface::Run, interface::Why>,
    /// [`Pending::why_left_out`], once it is settled that nothing is made.
    left_out: OnceLock<Option<interface::Why>>,
    queue_state: AtomicU8,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state).
    key: String,
    /// The frame a draw or dispatch first asked for it in ([`first_ask`]).
    asked: AtomicU64,
    /// Warmed unasked and released ([`Pending::make_with`]) or left to its first draw; subsequent title creations skip queueing until first draw.
    warmed: AtomicBool,
    /// Left to its first draw unmade ([`Pending::defer_to_first_draw_in`]) and not asked since: the only state that withdraws its ledger key.
    deferred_first_draw: AtomicBool,
    /// The first ledger outcome its making reached ([`LedgerOutcome`]), published under the ledger lock so a later registration replays it.
    ledger_outcome: AtomicU8,
    /// Queued in the background while the title was held: part of the boot batch ([`BootBatch`]).
    boot: AtomicBool,
    /// Draws and dispatches dropped while being made: count, first frame, and last frame ([`note_dropped`]).
    #[cfg(feature = "diagnostics")]
    dropped: Mutex<Option<(u64, u64, u64)>>,
    /// Prevents a budgeted wait from dropping a draw/dispatch with this pipeline more than once (#335).
    dropped_once: AtomicBool,
    /// Quad mask variant's base pipeline ([`Pending::quad_of`]), sharing its graphics state.
    base: Option<Arc<Pending>>,
    /// A unique graphics prewarm job ([`order_listed_with_hot`]), whose shaders' code is pinned once queued.
    stage_job: AtomicBool,
    /// Its shaders hold a reference in [`PREWARM_CODE`], given back once by [`CodeRefs`].
    code_refs: AtomicBool,
    stage_prewarm: Option<StagePrewarm>,
    /// Title threads waiting for it to be made now ([`TitleWaiting`]).
    pub(super) title_waiting: Arc<AtomicU32>,
    /// Set once any title thread waited for it, until released unasked ([`Pending::release_unasked_in`]).
    pub(super) waited_in_play: Arc<AtomicBool>,
    /// Who makes it: [`MAKER_UNKNOWN`], [`MAKER_TITLE`] or [`MAKER_WORKER`].
    pub(super) maker: AtomicU8,
    /// Admitted as a libraries-only restore ([`Queue::push_restore`]): an unasked make restores and never compiles cold.
    pub(super) restore_only: AtomicBool,
    /// Its quad fragment-stage precompile was queued or needs none ([`queue_quad_frag_precompile`]).
    pub(super) quad_frag_settled: AtomicBool,
    /// Bumped under the queue lock on every claim into [`MAKING`] and every unasked release: tells one claim from the next.
    pub(super) claim_gen: AtomicU64,
    /// Claimed off [`Queue::blocking_stages`] and holding the hot graphics gate until its making ends ([`BlockingStageEnd`]).
    pub(super) blocking_inflight: AtomicBool,
    /// [`check_plans`] was here.
    plans_checked: AtomicBool,
    /// It was not made for want of a program's code ([`super::final_code`]).
    no_code: OnceLock<super::final_code::NoCode>,
    /// The one more try such a pipeline gets ([`Pending::second_try`]).
    second: OnceLock<Arc<Pending>>,
    is_second: bool,
}

pub(super) const MAKER_UNKNOWN: u8 = 0;
pub(super) const MAKER_TITLE: u8 = 1;
pub(super) const MAKER_WORKER: u8 = 2;

/// Ensures an unwinding [`Pending::make_with`] terminalizes only the claim generation it entered under, failing its key in the making's ledger.
pub(super) struct MakeTerminalGuard<'a> {
    job: &'a Pending,
    claim_gen: u64,
    ledger: &'a Mutex<PrewarmLedger>,
}

impl<'a> MakeTerminalGuard<'a> {
    /// [`MakeTerminalGuard::enter_in`] on [`PREWARM_LEDGER`].
    #[cfg(test)]
    pub(super) fn enter(job: &'a Pending) -> Self {
        Self::enter_in(job, &PREWARM_LEDGER)
    }

    pub(super) fn enter_in(job: &'a Pending, ledger: &'a Mutex<PrewarmLedger>) -> Self {
        Self {
            job,
            claim_gen: job.claim_gen.load(Ordering::Acquire),
            ledger,
        }
    }
}

impl Drop for MakeTerminalGuard<'_> {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            return;
        }
        self.job.record_ledger_outcome(LedgerOutcome::BuildFailed, self.ledger);
        if self.job.terminalize_claim(self.claim_gen).1 {
            wake_done();
        }
    }
}

/// Gives back a claimed blocking stage library's hold on the hot graphics gate when its making ends, on any path, and wakes the parked workers once the gate opens.
struct BlockingStageEnd<'a> {
    job: &'a Pending,
    queue: &'a Mutex<Queue>,
    available: &'a Condvar,
}

impl<'a> BlockingStageEnd<'a> {
    fn enter_in(job: &'a Pending, queue: &'a Mutex<Queue>, available: &'a Condvar) -> Self {
        Self { job, queue, available }
    }
}

impl Drop for BlockingStageEnd<'_> {
    fn drop(&mut self) {
        if !self.job.blocking_inflight.load(Ordering::Acquire) {
            return;
        }
        let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if self.job.end_blocking_stage_locked(&mut queue) {
            self.available.notify_all();
        }
    }
}

// SAFETY: D3D12 objects are free-threaded and graphics state is read-only after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        Self::new_in(interface::run(), shaders, graphics)
    }

    /// [`Self::new`] in the run `run`.
    pub(super) fn new_in(run: Result<interface::Run, interface::Why>, shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let graphics = graphics.map(Arc::from);
        let key = key_of(shaders.iter().map(|s| (s.stage, s.hash.as_str())), graphics.as_deref());
        let (shaders, choice) = interface::chosen(run, shaders, graphics.as_deref(), false);
        Pending { choice, run, ..Pending::blank(shaders, graphics, key) }.settled_by_choice()
    }

    /// One left out by its choice is not made: that is known from the start.
    fn settled_by_choice(self) -> Pending {
        if self.is_refused() {
            let _ = self.made.set(None);
        }
        self
    }

    /// Whether its choice leaves it out: never queued, made or prepared.
    pub(crate) fn is_refused(&self) -> bool {
        matches!(self.choice, interface::Choice::LeftOut(_))
    }

    /// Whether the quad mask variant of this base would be left out.
    pub(crate) fn is_quad_refused(self: &Arc<Pending>) -> bool {
        Pending::quad_of(self).is_refused()
    }

    /// Why nothing is made of it for want of a form that reads records; `None` where it is made, is not settled yet, or something else is the reason.
    pub(crate) fn why_left_out(&self) -> Option<interface::Why> {
        if !matches!(self.made.get(), Some(None)) {
            return None;
        }
        *self.left_out.get_or_init(|| match self.choice {
            interface::Choice::LeftOut(why) => Some(why),
            interface::Choice::Records => interface::why_not_made(&self.shaders, self.effective_graphics_arc().map(Arc::as_ref), self.is_quad()),
        })
    }

    /// An unqueued, unmade, unasked job with no base and no stage prewarm.
    fn blank(shaders: Vec<Arc<Shader>>, graphics: Option<Arc<GraphicsState>>, key: String) -> Pending {
        Pending {
            shaders,
            graphics,
            choice: interface::Choice::Records,
            run: Err(interface::Why::NotAsked),
            left_out: OnceLock::new(),
            queue_state: AtomicU8::new(NOT_QUEUED),
            made: OnceLock::new(),
            key,
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            deferred_first_draw: AtomicBool::new(false),
            ledger_outcome: AtomicU8::new(LedgerOutcome::Pending as u8),
            boot: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_once: AtomicBool::new(false),
            base: None,
            stage_job: AtomicBool::new(false),
            code_refs: AtomicBool::new(false),
            stage_prewarm: None,
            title_waiting: Arc::new(AtomicU32::new(0)),
            waited_in_play: Arc::new(AtomicBool::new(false)),
            maker: AtomicU8::new(MAKER_UNKNOWN),
            restore_only: AtomicBool::new(false),
            quad_frag_settled: AtomicBool::new(false),
            claim_gen: AtomicU64::new(0),
            blocking_inflight: AtomicBool::new(false),
            plans_checked: AtomicBool::new(false),
            no_code: OnceLock::new(),
            second: OnceLock::new(),
            is_second: false,
        }
    }

    /// A pipeline not made for want of a program's code gets one more, once a file of it stands differently or some seconds have gone; what draws ask from then on.
    fn second_try(&self) -> Option<&Arc<Pending>> {
        if let Some(second) = self.second.get() {
            return Some(second);
        }
        if self.is_second || !self.no_code.get()?.try_now() {
            return None;
        }
        Some(self.second.get_or_init(|| {
            tracing::warn!(pipeline = %self.key, shaders = ?self.shaders, "pipeline: a program's code was not to be had; tried once more");
            Arc::new(Pending {
                base: self.base.clone(),
                choice: self.choice,
                run: self.run,
                is_second: true,
                ..Pending::blank(self.shaders.clone(), self.graphics.clone(), self.key.clone())
            })
        }))
    }

    /// Builds the quad mask variant of `base` sharing its shaders and graphics state under its own key. It is a pipeline of its own, with its own choice, in the run of its base.
    pub(crate) fn quad_of(base: &Arc<Pending>) -> Pending {
        let run = base.run;
        let (shaders, choice) = interface::chosen(run, base.shaders.clone(), base.graphics.as_deref(), true);
        Pending {
            base: Some(base.clone()),
            choice,
            run,
            ..Pending::blank(shaders, None, quad_key(&base.key))
        }
        .settled_by_choice()
    }

    fn stage_compute(source: &Pending, alias: [u8; 32]) -> Pending {
        Pending {
            stage_prewarm: Some(StagePrewarm::Compute {
                alias,
                alias_key: source.key.clone(),
            }),
            ..Pending::blank(source.shaders.clone(), None, format!("stage-cs:{}", hex_prefix(&alias)))
        }
    }

    fn stage_pre_rast(source: &Pending, graphics: GraphicsState, alias: [u8; 32]) -> Pending {
        let first = source
            .shaders
            .iter()
            .find(|s| matches!(s.stage, "mesh" | "vertex"))
            .cloned();
        Pending {
            stage_job: AtomicBool::new(true),
            stage_prewarm: Some(StagePrewarm::PreRast { alias }),
            ..Pending::blank(first.into_iter().collect(), Some(Arc::new(graphics)), format!("stage-pre:{}", hex_prefix(&alias)))
        }
    }

    fn stage_frag(
        source: &Pending,
        graphics: GraphicsState,
        stage_alias: [u8; 32],
        group: Option<Arc<FragPsGroup>>,
    ) -> Pending {
        Pending {
            stage_job: AtomicBool::new(true),
            stage_prewarm: Some(StagePrewarm::Frag {
                stage_alias,
                group,
                group_done: AtomicBool::new(false),
            }),
            ..Pending::blank(source.shaders.clone(), Some(Arc::new(graphics)), format!("stage-frag:{}", hex_prefix(&stage_alias)))
        }
    }

    /// The job that checks the push plans of `of`; `None` where they are known already. A known fault leaves `of` out.
    fn stage_plan(of: &Pending) -> Option<Pending> {
        let graphics = of.effective_graphics_arc();
        match interface::at_creation(&of.shaders, graphics.map(Arc::as_ref), of.is_quad()) {
            interface::AtCreation::Checked => None,
            interface::AtCreation::Fault(why) => {
                interface::fault(&of.key, &of.shaders, &why);
                let _ = of.made.set(None);
                wake_done();
                None
            }
            interface::AtCreation::Unknown => Some(Pending {
                stage_prewarm: Some(StagePrewarm::Plan { quad: of.is_quad(), key: of.key.clone() }),
                ..Pending::blank(of.shaders.clone(), graphics.cloned(), format!("stage-plan:{}", of.key))
            }),
        }
    }

    pub(super) fn is_stage_prewarm(&self) -> bool {
        self.stage_prewarm.is_some()
    }

    /// Under the locked `queue`: gives back its blocking stage claim once; whether that opened the hot graphics gate.
    fn end_blocking_stage_locked(&self, queue: &mut Queue) -> bool {
        self.blocking_inflight.swap(false, Ordering::AcqRel) && queue.finish_blocking_stage()
    }

    /// What identifies it across runs ([`key_of`]).
    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    /// What the list of warmed pipelines knows it by: its key and what its libraries are made for.
    fn warm_name(&self) -> String {
        let named = format!("{}{}", self.key, interface::kept_name_text(interface::of(&self.shaders)));
        blake3::hash(named.as_bytes()).to_hex()[..32].to_owned()
    }

    /// Its readiness ledger key: stage jobs keep their `stage-*:` key, executables are `exec:{key}`, so a stage library never readies an executable.
    pub(super) fn ledger_key(&self) -> String {
        if self.is_stage_prewarm() {
            self.key.clone()
        } else {
            format!("exec:{}", self.key)
        }
    }

    /// What its ledger key must reach: a persisted stage library, a retained handle where residency keeps it, else an exact warm released on purpose.
    pub(super) fn prewarm_obligation(&self) -> KeyObligation {
        if self.is_stage_prewarm() {
            return KeyObligation::DurableStage;
        }
        let compute = self.computes();
        let keep_drawn = !compute && keep_drawn_pipelines_enabled() && drawn_before(&self.key);
        if keeps_after_warm(compute, !compute && self.base.is_some(), keep_graphics_pipelines(), keep_drawn) {
            KeyObligation::RetainedExecutable
        } else {
            KeyObligation::WarmOnly
        }
    }

    /// The outcome of a making that ended with its result held: a persisted stage library or a retained handle when `ready`, else a failed build.
    pub(super) fn held_outcome(&self, ready: bool) -> LedgerOutcome {
        match (ready, self.is_stage_prewarm()) {
            (true, true) => LedgerOutcome::StageReady,
            (true, false) => LedgerOutcome::RetainedReady,
            (false, _) => LedgerOutcome::BuildFailed,
        }
    }

    /// The first outcome its making reached, or [`LedgerOutcome::Pending`].
    pub(super) fn ledger_outcome(&self) -> LedgerOutcome {
        LedgerOutcome::from_u8(self.ledger_outcome.load(Ordering::Acquire))
    }

    /// Whether it is left to its first draw unmade and not asked since.
    pub(super) fn is_deferred_first_draw(&self) -> bool {
        self.deferred_first_draw.load(Ordering::Acquire)
    }

    /// Under the locked `ledger`: publishes `outcome` as its first outcome, then applies it to its key; true when the key changed.
    pub(super) fn settle_ledger_locked(&self, outcome: LedgerOutcome, ledger: &mut PrewarmLedger) -> bool {
        let _ = self.ledger_outcome.compare_exchange(
            LedgerOutcome::Pending as u8,
            outcome as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        outcome.apply(ledger, &self.ledger_key())
    }

    /// Publishes and applies `outcome` atomically under `ledger` ([`Pending::settle_ledger_locked`]), so a registration before or after it sees it exactly once; wakes progress when the key changed.
    pub(super) fn record_ledger_outcome(&self, outcome: LedgerOutcome, ledger: &Mutex<PrewarmLedger>) {
        let changed = self.settle_ledger_locked(outcome, &mut ledger.lock().unwrap_or_else(|e| e.into_inner()));
        if changed {
            wake_done();
        }
    }

    pub(super) fn fail_frag_group_if_unfinished(&self) {
        if let Some(StagePrewarm::Frag {
            group: Some(g),
            group_done,
            ..
        }) = &self.stage_prewarm
            && !group_done.swap(true, Ordering::AcqRel)
        {
            g.complete_failed();
        }
    }

    fn release_code_refs(&self, code: &Mutex<Option<PrewarmCode>>) {
        if self.code_refs.swap(false, Ordering::AcqRel) {
            let gone = with_code_in(code, |c| c.dec_refs(&self.shaders));
            for s in gone {
                s.let_go_code();
            }
        }
    }

    #[cfg(test)]
    pub(super) fn run_stage_prewarm(&self, ops: &impl StagePrecompileOps) -> bool {
        self.run_stage_prewarm_outcome(ops).is_some()
    }

    /// Runs a stage prewarm job: `None` when it is none, else whether its stage library is stored or compiled.
    pub(super) fn run_stage_prewarm_outcome(&self, ops: &impl StagePrecompileOps) -> Option<bool> {
        let stage = self.stage_prewarm.as_ref()?;
        use vesuvite_gpu_abi::PrecompileOutcome;
        use vesuvite_gpu_abi::pipeline::CompileScope;
        let _scope = super::blobs::CompileScopeGuard::new(CompileScope::Prewarm);
        let mode = ops.cache_mode();
        let ready = match stage {
            StagePrewarm::Plan { quad, key } => interface::plan_now(&self.shaders, self.graphics.as_deref(), *quad, key),
            StagePrewarm::Compute { alias, alias_key } => {
                let want = expected_compute_identity(&self.shaders, mode);
                if ops.binary_active()
                    && let Some(resolved) = super::host::sidecar::resolve_warm_alias_exact(
                        alias,
                        &want,
                        |a| ops.alias_keys(a),
                        |a| ops.get_sidecar(a),
                    )
                {
                    super::host::sidecar::record_warm_alias_bound(&resolved);
                    super::blobs::linux_count_passed_over();
                    return Some(true);
                }
                let persisted = || {
                    !ops.binary_active()
                        || super::host::sidecar::check_warm_alias_exact(
                            alias,
                            &want,
                            |a| ops.alias_keys(a),
                            |a| ops.get_sidecar(a),
                        )
                        .is_some()
                };
                match ops.precompile_compute(&self.shaders, alias_key) {
                    Some(res) if persisted() => {
                        match res.outcome {
                            PrecompileOutcome::Compiled => super::blobs::linux_count_warm_compiled(),
                            PrecompileOutcome::AlreadyStored => super::blobs::linux_count_passed_over(),
                        }
                        true
                    }
                    Some(_) => {
                        tracing::warn!(stage = %self.key, "pipeline: compute stage precompile stored no exact alias");
                        false
                    }
                    None => false,
                }
            }
            StagePrewarm::PreRast { alias } => {
                let Some(graphics) = self.graphics.as_deref() else {
                    super::host::WARM_LIBS[1].fetch_add(1, Ordering::Relaxed);
                    return Some(false);
                };
                let caps = super::host::active_device_caps();
                let stored = || {
                    pre_rast_stage_stored(
                        alias,
                        &self.shaders,
                        graphics,
                        &caps,
                        mode,
                        |a| ops.alias_keys(a),
                        |a| ops.get_sidecar(a),
                    )
                };
                if ops.binary_active() && stored() {
                    super::blobs::linux_count_passed_over();
                    return Some(true);
                }
                match ops.precompile_pre_rast(&self.shaders, graphics, alias) {
                    Some(res) if !ops.binary_active() || stored() => {
                        match res.outcome {
                            PrecompileOutcome::Compiled => {
                                super::blobs::linux_count_warm_compiled();
                                super::host::WARM_LIBS[0].fetch_add(1, Ordering::Relaxed);
                            }
                            PrecompileOutcome::AlreadyStored => super::blobs::linux_count_passed_over(),
                        }
                        true
                    }
                    res => {
                        if res.is_some() {
                            tracing::warn!(stage = %self.key, "pipeline: pre-raster stage precompile stored no exact alias");
                        }
                        super::host::WARM_LIBS[1].fetch_add(1, Ordering::Relaxed);
                        false
                    }
                }
            }
            StagePrewarm::Frag {
                stage_alias,
                group,
                group_done,
            } => {
                let complete_group = |keys: Option<&[[u8; 32]]>| {
                    if let Some(g) = group
                        && !group_done.swap(true, Ordering::AcqRel)
                    {
                        match keys {
                            Some(keys) if !keys.is_empty() => g.complete_keys(keys, ops),
                            _ => g.complete_failed(),
                        }
                    }
                };
                let Some(graphics) = self.graphics.as_deref() else {
                    complete_group(None);
                    super::host::WARM_LIBS[1].fetch_add(1, Ordering::Relaxed);
                    return Some(false);
                };
                let stored = || {
                    frag_stage_stored_keys(
                        stage_alias,
                        &self.shaders,
                        graphics,
                        false,
                        mode,
                        |a| ops.alias_keys(a),
                        |a| ops.get_sidecar(a),
                    )
                };
                if ops.binary_active()
                    && let Some(keys) = stored()
                {
                    complete_group(Some(&keys));
                    super::blobs::linux_count_passed_over();
                    return Some(true);
                }
                let res = ops.precompile_frag(&self.shaders, graphics, &[stage_alias]);
                let keys = match &res {
                    Some(_) if ops.binary_active() => stored(),
                    Some(r) => Some(r.binary_key.into_iter().collect()),
                    None => None,
                };
                complete_group(keys.as_deref());
                match res {
                    Some(r) if keys.is_some() || !ops.binary_active() => {
                        match r.outcome {
                            PrecompileOutcome::Compiled => {
                                super::blobs::linux_count_warm_compiled();
                                super::host::WARM_LIBS[0].fetch_add(1, Ordering::Relaxed);
                            }
                            PrecompileOutcome::AlreadyStored => super::blobs::linux_count_passed_over(),
                        }
                        true
                    }
                    res => {
                        if res.is_some() {
                            tracing::warn!(stage = %self.key, "pipeline: fragment stage precompile stored no exact alias");
                        }
                        super::host::WARM_LIBS[1].fetch_add(1, Ordering::Relaxed);
                        false
                    }
                }
            }
        };
        Some(ready)
    }

    /// [`Pending::make_with`] on the host device and [`PREWARM_LEDGER`].
    fn make(&self) {
        self.make_with(&HostLiveMakeBackend, &PREWARM_LEDGER);
    }

    /// Makes the host pipeline through `ops`, keeping compute, asked, failed, or resident pipelines and releasing unasked graphics ones, and settles its outcome in `ledger`.
    pub(super) fn make_with(&self, ops: &impl LiveMakeBackend, ledger: &Mutex<PrewarmLedger>) {
        let _stage_end = BlockingStageEnd::enter_in(self, &QUEUE, &AVAILABLE);
        let _terminal = MakeTerminalGuard::enter_in(self, ledger);
        let _boot = BootLeave(self);
        let _code = CodeHold::begin();
        super::final_code::making_begins();
        // The first start of a shader build runs a stage job for every shader of the title, most of them never drawn: their code goes with the job.
        let _unkept = self.is_stage_prewarm().then(PrepareCodeHold::begin);
        let _refs = CodeRefs { job: self, code: &PREWARM_CODE };
        if self.is_refused() {
            self.record_ledger_outcome(LedgerOutcome::BuildFailed, ledger);
            wake_done();
            return;
        }
        if let Some(ready) = ops.run_stage(self) {
            self.record_ledger_outcome(self.held_outcome(ready), ledger);
            return;
        }
        if self.made.get().is_some() {
            return;
        }
        if let Some(why) = left_out(&self.shaders) {
            tracing::info!(pipeline = %self.key, reason = why, "pipeline: left out");
            let _ = self.made.set(None);
            self.record_ledger_outcome(LedgerOutcome::BuildFailed, ledger);
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
            return;
        }
        let host = || match &self.base {
            None => ops.build(&self.shaders, self.graphics.as_ref(), false, &self.key),
            Some(base) => {
                let made = ops.build(&self.shaders, base.graphics.as_ref(), true, &self.key);
                if let Some(p) = &made {
                    tracing::debug!(shaders = ?self.shaders, pixel_stage_added = p.quad_stage, "quad mask variant: made");
                    #[cfg(feature = "diagnostics")]
                    crate::draw::quad_variant_made(p.quad_stage);
                }
                made
            }
        };
        // Unasked graphics pipelines are released after warming unless kept resident (compute, drawn, quad, or keep_graphics_pipelines).
        let compute = self.computes();
        let MakeResidency { keep_drawn, keep_quad, keep_graphics } = ops.keep_resident(self);
        let keep_resident = keeps_after_warm(compute, keep_quad, keep_graphics, keep_drawn);
        let mut prewarm_compute = false;
        let mut skipped_warm_graphics = false;
        let mut compute_fp = None;
        let mut probed: Option<HostPipeline> = None;
        let warm = self.asked.load(Ordering::Relaxed) == u64::MAX;
        // Every restore or build of a warm worker is menu-hold work, including the final build below.
        let scope = warm.then(|| super::blobs::CompileScopeGuard::new(vesuvite_gpu_abi::pipeline::CompileScope::Prewarm));
        if warm {
            use super::blobs::{Probe, WarmCheck};
            use super::host::WarmOutcome;
            if compute {
                let verdict = super::blobs::linux_warm_check(&self.warm_name(), || {
                    compute_fp = HostPipeline::canonical_fingerprint(&self.shaders, None, false);
                    compute_fp
                });
                match verdict {
                    WarmCheck::Trusted | WarmCheck::Verified => {
                        match super::blobs::linux_probe(&host) {
                            Probe::Hit(p) => probed = Some(p),
                            Probe::Miss => {
                                super::blobs::linux_invalidate_warmed(&self.warm_name());
                                prewarm_compute = true;
                            }
                            Probe::Unsupported => prewarm_compute = true,
                        }
                    }
                    WarmCheck::Compile => prewarm_compute = true,
                }
            } else if !keep_quad {
                let restore_only =
                    self.restore_only.load(Ordering::Acquire) && self.asked.load(Ordering::Acquire) == u64::MAX;
                if !restore_only && skip_warm_graphics_prepass(keep_resident, ops.pipeline_binary_active()) {
                    skipped_warm_graphics = true;
                } else {
                    let graphics = match &self.base {
                        None => self.graphics.as_deref(),
                        Some(base) => base.graphics.as_deref(),
                    };
                    let quad = self.base.is_some();
                    let pin_libs = keep_drawn;
                    let _pin = super::host::PinScope::enter(pin_libs);
                    let keys = graphics.and_then(|g| HostPipeline::ready_stage_ids(&self.shaders, g, quad));
                    let resident = keys.as_ref().is_some_and(|(pre, frag)| super::host::stages_already_warmed(pre, frag));
                    let mut fp = None;
                    let verdict = if resident {
                        None
                    } else {
                        Some(super::blobs::linux_warm_check(&self.warm_name(), || {
                            fp = HostPipeline::canonical_fingerprint(&self.shaders, graphics, quad);
                            fp
                        }))
                    };
                    let compile = || {
                        let _fg = super::blobs::foreground_scope_if_waited();
                        let began = Instant::now();
                        match ops.warm_graphics(&self.shaders, graphics, quad, pin_libs, &self.key) {
                            WarmOutcome::Warmed(wfp) => {
                                super::blobs::note_in_play_warm_compiled(began.elapsed());
                                super::blobs::linux_count_warm_compiled();
                                let fp = wfp.or(fp).or_else(|| HostPipeline::canonical_fingerprint(&self.shaders, graphics, quad));
                                super::blobs::linux_note_key_warmed_fp(&self.warm_name(), fp);
                            }
                            WarmOutcome::Resident => {
                                let rfp = keys.as_ref().map(|(p, f)| HostPipeline::stage_pair_fingerprint(p, f)).or(fp);
                                super::blobs::linux_note_key_warmed_fp(&self.warm_name(), rfp);
                            }
                            WarmOutcome::Failed => return false,
                        }
                        true
                    };
                    let probe = || {
                        probe_warm_with_timing(|| ops.warm_graphics(&self.shaders, graphics, quad, pin_libs, &self.key))
                    };
                    let step = graphics_prewarm_step(resident, verdict);
                    // An unasked restore restores stored libraries only: it never compiles cold or links, whatever the residency policy.
                    if self.restore_only.load(Ordering::Acquire) && self.asked.load(Ordering::Acquire) == u64::MAX {
                        let restored = restore_only_warm_step(
                            step,
                            probe,
                            || super::blobs::linux_invalidate_warmed(&self.warm_name()),
                            || {
                                compile();
                            },
                        );
                        if self.release_unasked_in(&QUEUE, ledger, false, LedgerOutcome::released(restored)) {
                            wake_done();
                            return;
                        }
                    } else {
                        let warmed = match step {
                            GraphicsPrewarmStep::FastPath => {
                                LIB_FAST.fetch_add(1, Ordering::Relaxed);
                                super::blobs::linux_count_passed_over();
                                let rfp = keys.as_ref().map(|(p, f)| HostPipeline::stage_pair_fingerprint(p, f));
                                super::blobs::linux_note_key_warmed_fp(&self.warm_name(), rfp);
                                true
                            }
                            GraphicsPrewarmStep::Probe => match probe() {
                                Probe::Hit(()) => true,
                                Probe::Miss => {
                                    super::blobs::linux_invalidate_warmed(&self.warm_name());
                                    compile()
                                }
                                Probe::Unsupported => compile(),
                            },
                            GraphicsPrewarmStep::Compile => compile(),
                        };
                        // Released (by policy or a denied retention): a warm-only key is ready once its libraries warmed, a retained one is evicted.
                        if self.release_unasked_in(&QUEUE, ledger, keep_resident, LedgerOutcome::released(warmed)) {
                            wake_done();
                            return;
                        }
                    }
                }
            }
        }
        let _pin = (!compute && keep_drawn).then(|| super::host::PinScope::enter(true));
        let (mut made, passed) = match probed.take() {
            Some(p) => (Some(p), false),
            None => super::blobs::unless_on_disk(false, host),
        };
        if passed {
            super::blobs::linux_note_warmed(&self.warm_name());
            if self.release_unasked_in(&QUEUE, ledger, keep_resident, LedgerOutcome::WarmOnlyReady) {
                let (lock, done) = &DONE;
                let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
                done.notify_all();
                return;
            }
            made = host();
        }
        drop(_pin);
        {
            drop(scope);
            if made.is_some() {
                if compute {
                    if prewarm_compute {
                        let fp = compute_fp.or_else(|| HostPipeline::canonical_fingerprint(&self.shaders, None, false));
                        super::blobs::linux_note_key_warmed_fp(&self.warm_name(), fp);
                    } else {
                        super::blobs::linux_note_warmed(&self.warm_name());
                    }
                } else if skipped_warm_graphics {
                    super::blobs::linux_note_key_warmed_fp(&self.warm_name(), None);
                }
            }
        }
        let built = made.is_some();
        if made.is_none() || !self.release_unasked_in(&QUEUE, ledger, keep_resident, LedgerOutcome::WarmOnlyReady) {
            let kept = if compute { &KEPT_COMPUTE } else { &KEPT_FOR_DRAWS };
            let prev = kept.fetch_add(u64::from(made.is_some()), Ordering::Relaxed);
            if (keep_drawn || keep_quad) && made.is_some() && (prev + 1).is_multiple_of(DRAWN_COMMIT_CHECK_STRIDE) {
                refresh_drawn_commit_guard();
            }
            if !built && let Some(missed) = super::final_code::missed() {
                let _ = self.no_code.set(missed);
            }
            let _ = self.made.set(made);
            self.record_ledger_outcome(self.held_outcome(built), ledger);
        } else {
            RELEASED.fetch_add(1, Ordering::Relaxed);
            drop(made);
        }
        {
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
        }
        #[cfg(feature = "diagnostics")]
        if let Some((count, first, last)) = self.dropped.lock().unwrap_or_else(|e| e.into_inner()).take() {
            tracing::debug!(
                count,
                first,
                last,
                shaders = %self.named(),
                "pipeline: made after draws or dispatches with it were dropped while it was being made"
            );
        }
    }

    /// Publishes terminal `None` only if `claim_gen` still owns `MAKING`; returns `(same_claim, published_terminal)` without calling `wake_done`.
    pub(super) fn terminalize_claim(&self, claim_gen: u64) -> (bool, bool) {
        self.terminalize_claim_in(&QUEUE, claim_gen)
    }

    /// [`Pending::terminalize_claim`] synchronized under `queue`; a claim that unwinds before its making also gives back its blocking stage hold.
    pub(super) fn terminalize_claim_in(&self, queue: &Mutex<Queue>, claim_gen: u64) -> (bool, bool) {
        let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
        if self.end_blocking_stage_locked(&mut q) {
            AVAILABLE.notify_all();
        }
        let same_claim = self.claim_gen.load(Ordering::Acquire) == claim_gen;
        let published = same_claim && self.queue_state.load(Ordering::Acquire) == MAKING && self.made.get().is_none();
        if published {
            let _ = self.made.set(None);
        }
        (same_claim, published)
    }

    /// [`Pending::release_if_unasked_in`] on the makers' queue.
    #[cfg(test)]
    pub(super) fn release_if_unasked(&self, keep_resident: bool) -> bool {
        self.release_if_unasked_in(&QUEUE, keep_resident)
    }

    /// [`Pending::release_unasked_in`] of a warmed release into [`PREWARM_LEDGER`].
    #[cfg(test)]
    pub(super) fn release_if_unasked_in(&self, queue: &Mutex<Queue>, keep_resident: bool) -> bool {
        self.release_unasked_in(queue, &PREWARM_LEDGER, keep_resident, LedgerOutcome::WarmOnlyReady)
    }

    /// Leaves a disk-warmed pipeline nobody asked or waits for to be queued by its first draw, resetting its maker state; synchronized under `queue`, it settles `outcome` in `ledger` before anyone can see it warmed.
    pub(super) fn release_unasked_in(
        &self,
        queue: &Mutex<Queue>,
        ledger: &Mutex<PrewarmLedger>,
        keep_resident: bool,
        outcome: LedgerOutcome,
    ) -> bool {
        let changed = {
            let _queue = queue.lock().unwrap_or_else(|e| e.into_inner());
            if keep_resident || self.asked.load(Ordering::Acquire) != u64::MAX || self.title_waiting.load(Ordering::Acquire) > 0 {
                return false;
            }
            let changed = self.settle_ledger_locked(outcome, &mut ledger.lock().unwrap_or_else(|e| e.into_inner()));
            self.warmed.store(true, Ordering::Release);
            self.waited_in_play.store(false, Ordering::Release);
            self.maker.store(MAKER_UNKNOWN, Ordering::Release);
            self.restore_only.store(false, Ordering::Release);
            self.claim_gen.fetch_add(1, Ordering::AcqRel);
            self.queue_state.store(NOT_QUEUED, Ordering::Release);
            changed
        };
        if changed {
            wake_done();
        }
        self.release_code_refs(&PREWARM_CODE);
        BOOT.leave(self);
        true
    }

    /// [`Pending::defer_to_first_draw_in`] on the makers' queue.
    pub(super) fn defer_to_first_draw(&self) -> bool {
        self.defer_to_first_draw_in(&QUEUE)
    }

    /// Leaves a listed pipeline warmed in an earlier run to its first draw, giving back [`BOOT`] and `COUNTS` off the queue lock; a queued restore gives back only its [`RESTORE_WAITING`] place.
    pub(super) fn defer_to_first_draw_in(&self, queue: &Mutex<Queue>) -> bool {
        let (was_queued, became_drained, finished) = {
            let mut queue = queue.lock().unwrap_or_else(|e| e.into_inner());
            if self.asked.load(Ordering::Relaxed) != u64::MAX || self.made.get().is_some() {
                return false;
            }
            let state = self.queue_state.load(Ordering::Acquire);
            if state == MAKING || state == REQUESTED {
                return false;
            }
            if state == RESTORE {
                Queue::leave_restore(self);
                self.deferred_first_draw.store(true, Ordering::Release);
                self.warmed.store(true, Ordering::Release);
                self.queue_state.store(NOT_QUEUED, Ordering::Release);
                return true;
            }
            if state == QUEUED && !self.computes() {
                queue.note_undrawn_removed();
            }
            self.deferred_first_draw.store(true, Ordering::Release);
            self.warmed.store(true, Ordering::Release);
            self.queue_state.store(NOT_QUEUED, Ordering::Release);
            let was_queued = state != NOT_QUEUED;
            let (became_drained, finished) = if was_queued {
                let allow_undrawn = allow_undrawn_now();
                let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
                let prev_active = active_waiting_of(counts.waiting, counts.undrawn, allow_undrawn);
                counts.undrawn = queue.undrawn;
                counts.waiting = counts.waiting.saturating_sub(1);
                let next_active = active_waiting_of(counts.waiting, counts.undrawn, allow_undrawn);
                (prev_active > 0 && next_active == 0, counts.finished)
            } else {
                (false, 0)
            };
            (was_queued, became_drained, finished)
        };
        if was_queued {
            ledger_withdraw(&self.ledger_key());
            BOOT.leave(self);
            wake_done();
            if became_drained {
                queue_drained(false, finished);
                wake_done();
            }
        }
        true
    }

    /// Whether it is a compute pipeline.
    fn computes(&self) -> bool {
        matches!(self.shaders.as_slice(), [only] if only.stage == "compute")
    }

    /// True when dropping a draw/dispatch with this pipeline would permanently lose outputs (compute or bake pixel shaders).
    fn lasting(&self) -> bool {
        self.computes()
            || self.shaders.iter().any(|s| crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str()))
    }

    /// Shader names extracted from containers for diagnostics.
    #[cfg(feature = "diagnostics")]
    fn named(&self) -> String {
        let named: Vec<String> = self
            .shaders
            .iter()
            .map(|s| format!("{} {} {}", s.stage, s.hash, vesuvite_perf_format::title_shader_name(&s.container).unwrap_or("?")))
            .collect();
        named.join(", ")
    }
}

thread_local! {
    static HELD_CODE: std::cell::RefCell<Option<Vec<Arc<super::translate::Shared>>>> = const { std::cell::RefCell::new(None) };
}

/// The SPIR-V a [`Pending::make`] on this thread reads, held strongly until its pipeline is made.
pub(super) struct CodeHold(Option<Vec<Arc<super::translate::Shared>>>);

impl CodeHold {
    pub(super) fn begin() -> CodeHold {
        CodeHold(HELD_CODE.replace(Some(Vec::new())))
    }
}

impl Drop for CodeHold {
    fn drop(&mut self) {
        HELD_CODE.set(self.0.take());
    }
}

/// Shaders of queued unique graphics prewarm jobs, by address: how many such jobs are left, and the shader.
#[derive(Default)]
struct PrewarmCode {
    refs: HashMap<usize, (u32, Arc<Shader>)>,
    /// The most code bytes the shader table kept while a pinned shader was read.
    peak: u64,
    /// Reads of a pinned shader's code refused for the budget ([`prewarm_code_budget`]).
    refused: u64,
}

impl PrewarmCode {
    fn add_refs(&mut self, shaders: &[Arc<Shader>]) {
        for s in shaders {
            self.refs.entry(Arc::as_ptr(s) as usize).or_insert_with(|| (0, Arc::clone(s))).0 += 1;
        }
    }

    /// Gives back one reference of each of `shaders`; those left with none are returned, to be let go unlocked.
    fn dec_refs(&mut self, shaders: &[Arc<Shader>]) -> Vec<Arc<Shader>> {
        let mut gone = Vec::new();
        for s in shaders {
            let ptr = Arc::as_ptr(s) as usize;
            if let Some(entry) = self.refs.get_mut(&ptr) {
                entry.0 -= 1;
                if entry.0 == 0
                    && let Some((_, s)) = self.refs.remove(&ptr)
                {
                    gone.push(s);
                }
            }
        }
        gone
    }

    fn keeps(&mut self, ptr: usize, kept_bytes: u64, budget_bytes: u64) -> bool {
        if !self.refs.get(&ptr).is_some_and(|(n, _)| *n > 0) {
            return false;
        }
        self.peak = self.peak.max(kept_bytes);
        if kept_bytes < budget_bytes {
            return true;
        }
        self.refused += 1;
        false
    }

    fn take_all(&mut self) -> Vec<Arc<Shader>> {
        self.refs.drain().map(|(_, (_, s))| s).collect()
    }
}

/// Never held while calling `Shader::let_go_code` or reading a shader's code.
static PREWARM_CODE: Mutex<Option<PrewarmCode>> = Mutex::new(None);

const PREWARM_CODE_BUDGET_DEFAULT_MB: u64 = 1024;

/// The most SPIR-V bytes `VSV_PREWARM_SPIRV_MB` lets the shader table keep for prewarm jobs; 0 pins none.
fn prewarm_code_budget() -> u64 {
    static BUDGET: OnceLock<u64> = OnceLock::new();
    *BUDGET.get_or_init(|| parse_prewarm_code_budget(std::env::var("VSV_PREWARM_SPIRV_MB").ok().as_deref()))
}

fn parse_prewarm_code_budget(value: Option<&str>) -> u64 {
    let mb = value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(PREWARM_CODE_BUDGET_DEFAULT_MB);
    mb.min(1 << 20) << 20
}

fn with_code_in<R>(code: &Mutex<Option<PrewarmCode>>, f: impl FnOnce(&mut PrewarmCode) -> R) -> R {
    f(code.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(PrewarmCode::default))
}

fn with_prewarm_code<R>(f: impl FnOnce(&mut PrewarmCode) -> R) -> R {
    with_code_in(&PREWARM_CODE, f)
}

/// Gives back a made job's references to its shaders' code, once whatever ends its making.
struct CodeRefs<'a> {
    job: &'a Pending,
    code: &'a Mutex<Option<PrewarmCode>>,
}

impl Drop for CodeRefs<'_> {
    fn drop(&mut self) {
        self.job.release_code_refs(self.code);
    }
}

/// Whether `shader`'s code is kept for a queued prewarm job's making, within [`prewarm_code_budget`].
pub(super) fn prewarm_keeps(shader: &Shader) -> bool {
    let budget = prewarm_code_budget();
    if budget == 0 {
        return false;
    }
    let kept = super::kept()[3];
    with_prewarm_code(|c| c.keeps(shader as *const Shader as usize, kept, budget))
}

/// Whether a queued prewarm job still pins `shader`'s code; a membership check that touches no stats.
pub(super) fn prewarm_is_pinned(shader: &Shader) -> bool {
    if prewarm_code_budget() == 0 {
        return false;
    }
    let guard = PREWARM_CODE.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().is_some_and(|code| code.refs.contains_key(&(std::ptr::from_ref(shader) as usize)))
}

/// Lets go of all code still pinned for prewarm jobs.
pub(super) fn release_prewarm_code() {
    release_code_in(&PREWARM_CODE);
}

fn release_code_in(code: &Mutex<Option<PrewarmCode>>) {
    let all = with_code_in(code, PrewarmCode::take_all);
    for s in all {
        s.let_go_code();
    }
}

/// The most code bytes kept while prewarm jobs pinned code, and the reads the budget refused.
pub(super) fn prewarm_code_stats() -> (u64, u64) {
    with_prewarm_code(|c| (c.peak, c.refused))
}

/// Graphics prewarm jobs whose stage libraries were all resident already.
pub(super) static LIB_FAST: AtomicU64 = AtomicU64::new(0);

/// Restore-only jobs ([`RESTORE`]) that found no stored libraries and compiled nothing.
static RESTORE_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Probes the store with `warm_call` in a waited job's foreground scope; a hit that warmed records its in-play warm time and counts as passed over.
pub(super) fn probe_warm_with_timing(warm_call: impl FnOnce() -> super::host::WarmOutcome) -> super::blobs::Probe<()> {
    probe_warm_with_timing_in(|run| super::blobs::linux_probe(run), warm_call)
}

/// [`probe_warm_with_timing`] with an injected probe runner so tests can exercise a hit without installing a process-global host backend.
pub(super) fn probe_warm_with_timing_in(
    run_probe: impl FnOnce(&mut dyn FnMut() -> Option<()>) -> super::blobs::Probe<()>,
    warm_call: impl FnOnce() -> super::host::WarmOutcome,
) -> super::blobs::Probe<()> {
    use super::blobs::Probe;
    use super::host::WarmOutcome;
    let _fg = super::blobs::foreground_scope_if_waited();
    let began = Instant::now();
    let mut warmed = false;
    let mut call = Some(warm_call);
    let mut step = || {
        let outcome = call.take().expect("probe invokes warm_call once")();
        warmed = matches!(outcome, WarmOutcome::Warmed(_));
        outcome.ok().then_some(())
    };
    let probed = run_probe(&mut step);
    if matches!(probed, Probe::Hit(())) {
        if warmed {
            super::blobs::note_in_play_warm_compiled(began.elapsed());
        }
        super::blobs::linux_count_passed_over();
    }
    probed
}

/// A libraries-only restore's warm step: resident is done, anything else only probes the store; a miss or a device that cannot probe skips it, never compiling cold (`on_cold_compile` is never called).
pub(super) fn restore_only_warm_step(
    step: GraphicsPrewarmStep,
    probe: impl FnOnce() -> super::blobs::Probe<()>,
    on_miss: impl FnOnce(),
    on_cold_compile: impl FnOnce(),
) -> bool {
    use super::blobs::Probe;
    drop(on_cold_compile);
    if step == GraphicsPrewarmStep::FastPath {
        return true;
    }
    match probe() {
        Probe::Hit(()) => return true,
        Probe::Miss => on_miss(),
        Probe::Unsupported => {}
    }
    let n = RESTORE_SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        tracing::debug!(
            skipped = RESTORE_SKIPPED.load(Ordering::Relaxed),
            "pipeline: an in-play library restore found no stored libraries; left to its first draw uncompiled"
        );
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GraphicsPrewarmStep {
    /// Its stage libraries are resident: nothing to compile or probe.
    FastPath,
    /// Warmed in an earlier run: probe the driver's cache.
    Probe,
    Compile,
}

/// What an unasked graphics prewarm does, given whether its stages are resident and the warm check's verdict.
fn graphics_prewarm_step(resident: bool, verdict: Option<super::blobs::WarmCheck>) -> GraphicsPrewarmStep {
    use super::blobs::WarmCheck;
    match (resident, verdict) {
        (true, _) => GraphicsPrewarmStep::FastPath,
        (false, Some(WarmCheck::Trusted | WarmCheck::Verified)) => GraphicsPrewarmStep::Probe,
        (false, Some(WarmCheck::Compile) | None) => GraphicsPrewarmStep::Compile,
    }
}

/// Holds `code` until this thread's [`CodeHold`] ends; false when there is none.
pub(super) fn hold_code(code: &Arc<super::translate::Shared>) -> bool {
    HELD_CODE.with_borrow_mut(|held| match held {
        Some(held) => {
            if !held.iter().any(|b| Arc::ptr_eq(b, code)) {
                held.push(code.clone());
            }
            true
        }
        None => false,
    })
}

/// Stable key identifying a title pipeline across runs by its shaders and graphics state.
pub(crate) fn key_of<'a>(shaders: impl Iterator<Item = (&'a str, &'a str)>, graphics: Option<&GraphicsState>) -> String {
    let mut key = blake3::Hasher::new();
    for (stage, hash) in shaders {
        key.update(stage.as_bytes());
        key.update(hash.as_bytes());
    }
    key.update(graphics.map(|g| g.describe()).unwrap_or_default().as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// Records a draw or dispatch dropped while `p` was being made (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dropped(p: &Pending) {
    let frame = crate::frame::current();
    let mut dropped = p.dropped.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((count, _, last)) = dropped.as_mut() {
        *count += 1;
        *last = frame;
        return;
    }
    *dropped = Some((1, frame, frame));
    drop(dropped);
    tracing::debug!(
        frame,
        lasting = p.lasting(),
        shaders = %p.named(),
        "pipeline: a draw or dispatch dropped while it is being made (the first with this pipeline)"
    );
}

/// Explains why `p` has no host pipeline yet for diagnostics, or `None` once built.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

static KEEP_GRAPHICS_PIPELINES: OnceLock<bool> = OnceLock::new();

mod residency;
#[allow(unused_imports)]
pub use residency::*;

mod waits;
#[allow(unused_imports)]
pub use waits::*;

/// Lasting waits (`wait_lasting`) that finished vs timed out, and their total milliseconds.
static KEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static KEPT_MS: AtomicU64 = AtomicU64::new(0);

/// Waits until `p` is made or `left` has passed.
fn until_made(p: &Pending, left: Duration) {
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// The key of the quad mask variant of the pipeline with `key`.
pub(super) fn quad_key(key: &str) -> String {
    blake3::hash(format!("{key} quad mask").as_bytes()).to_hex()[..32].to_owned()
}

/// Deduplicated title pipelines by key so repeated creations share the queued/made entry.
static SHARED: Mutex<Option<HashMap<String, Arc<Pending>>>> = Mutex::new(None);

/// The one pipeline with `p`'s key.
pub(crate) fn shared(p: Pending) -> Arc<Pending> {
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    let new = |p: Pending| {
        let graphics = p.base.as_ref().map_or(p.graphics.as_deref(), |base| base.graphics.as_deref());
        interface::note(&p.key, p.choice, &p.shaders, graphics, p.base.is_some());
        Arc::new(p)
    };
    shared.get_or_insert_with(HashMap::new).entry(p.key.clone()).or_insert_with(|| new(p)).clone()
}

/// Hands `p` to workers unless already queued, made, or skipped (`VSV_SKIP_PIPELINES`).
fn queue(p: &Arc<Pending>) {
    queue_at(p, QUEUED);
}

/// [`queue`] at `priority`: [`HOT`] puts it ahead of the other queued, behind what draws ask for.
fn queue_at(p: &Arc<Pending>, priority: u8) {
    // One made and released already has its blob: its first draw makes it.
    if p.warmed.load(Ordering::Relaxed) {
        return;
    }
    // Left out by its choice or its creation ([`check_plans`]).
    if matches!(p.made.get(), Some(None)) {
        return;
    }
    if super::skipped_shader(&p.shaders).is_none() && !p.shaders.is_empty() {
        start(p, priority);
    }
}

/// Records `frame` as `p`'s first ask under `queue`, so no unasked release ([`Pending::release_if_unasked_in`]) interleaves; true when this call was the first.
pub(super) fn record_first_ask_in(queue: &Mutex<Queue>, p: &Pending, frame: u64) -> bool {
    let _queue = queue.lock().unwrap_or_else(|e| e.into_inner());
    if p.asked.load(Ordering::Relaxed) != u64::MAX {
        return false;
    }
    p.asked.store(frame, Ordering::Release);
    p.deferred_first_draw.store(false, Ordering::Release);
    true
}

/// With eager quad variants off ([`eager_quad_variant`]), queues an asked base's quad fragment-stage precompile once unless disabled under GPL+pbin.
pub(super) fn queue_quad_frag_precompile(p: &Arc<Pending>) {
    queue_quad_frag_precompile_with(p, gpl_pbin_active());
}

pub(super) fn queue_quad_frag_precompile_with(p: &Arc<Pending>, gpl_pbin: bool) {
    use super::host::sidecar;
    let settle = || p.quad_frag_settled.store(true, Ordering::Release);
    if gpl_pbin {
        return settle();
    }
    let Some(g) = p.graphics.as_deref().filter(|_| !p.computes() && p.base.is_none()) else {
        return settle();
    };
    // Checked first: every ask while held comes back here.
    let in_hold = HOLD.load(Ordering::Acquire);
    if in_hold {
        return;
    }
    // No use to a variant that is never made.
    if p.is_quad_refused() {
        return settle();
    }
    let Some(b) = crate::host::host()
        .map(|h| h.backend())
        .filter(|b| b.pipeline_binary_active() && b.graphics_pipeline_library())
    else {
        return settle();
    };
    let Some(key) = sidecar::FragRequestKey::of(&p.shaders, g, true) else {
        return settle();
    };
    let mode = sidecar::cache_mode_of(b);
    let alias = sidecar::frag_stage_alias(&key, mode);
    let stage_alias_present = frag_stage_stored_keys(
        &alias,
        &p.shaders,
        g,
        true,
        mode,
        |a| b.pipeline_binary_alias_keys(a),
        |a| b.pipeline_binary_get_sidecar(a),
    )
    .is_some();
    try_admit_quad_frag_in(&QUEUE, &AVAILABLE, p, key, alias, stage_alias_present, in_hold);
}

/// Admits `p`'s quad fragment-stage precompile to `queue` unless stored already; settles `p` unless capped or held.
pub(super) fn try_admit_quad_frag_in(
    queue: &Mutex<Queue>,
    avail: &Condvar,
    p: &Arc<Pending>,
    key: super::host::sidecar::FragRequestKey,
    alias: [u8; 32],
    stage_alias_present: bool,
    in_hold: bool,
) -> QuadFragPush {
    let pushed = if stage_alias_present {
        QuadFragPush::AlreadySeen
    } else {
        let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
        let pushed = q.push_quad_frag(key, QuadFragJob { base: p.clone(), alias }, in_hold);
        if pushed == QuadFragPush::Admitted {
            wake_makers(avail);
        }
        pushed
    };
    if matches!(pushed, QuadFragPush::Admitted | QuadFragPush::AlreadySeen) {
        p.quad_frag_settled.store(true, Ordering::Release);
    }
    pushed
}

/// Whether a pipeline made by warming stays resident instead of being released to its first draw.
pub(super) fn keeps_after_warm(compute: bool, keep_quad: bool, keep_graphics: bool, keep_drawn: bool) -> bool {
    compute || keep_quad || keep_graphics || keep_drawn
}

pub(super) fn is_linux_or_wine() -> bool {
    cfg!(target_os = "linux") || crate::host::on_wine()
}

pub(super) fn bounded_gpl_binary_active() -> Option<&'static dyn vesuvite_gpu_abi::HostBackend> {
    if GplPrewarmScope::current() != GplPrewarmScope::BoundedStartup {
        return None;
    }
    crate::host::host()
        .map(|h| h.backend())
        .filter(|b| b.pipeline_binary_active() && b.graphics_pipeline_library())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BoundedStartupDecision {
    SkipIrrelevant,
    /// The alias is stored, so a hold worker restores it into memory.
    Restore,
    Queue,
}

pub(super) fn bounded_startup_decision_with_mode(
    p: &Pending,
    is_drawn: bool,
    mode: vesuvite_gpu_abi::identity::CacheModeSet,
    has_alias: impl FnOnce(&[u8; 32]) -> bool,
) -> BoundedStartupDecision {
    if !GplPrewarmScope::BoundedStartup.blocks(p, is_drawn) {
        return BoundedStartupDecision::SkipIrrelevant;
    }
    let alias = super::host::sidecar::alias_of_pending(
        p.key(),
        p.shaders(),
        p.effective_graphics(),
        p.is_quad(),
        mode,
    );
    if has_alias(&alias) {
        BoundedStartupDecision::Restore
    } else {
        BoundedStartupDecision::Queue
    }
}

pub(super) fn bounded_startup_decision(
    p: &Pending,
    is_drawn: bool,
    has_alias: impl FnOnce(&[u8; 32]) -> bool,
) -> BoundedStartupDecision {
    bounded_startup_decision_with_mode(p, is_drawn, vesuvite_gpu_abi::identity::CacheModeSet::EMPTY, has_alias)
}

pub(super) fn bounded_startup_needs_queue(
    p: &Pending,
    is_drawn: bool,
    has_alias: impl FnOnce(&[u8; 32]) -> bool,
) -> bool {
    bounded_startup_decision(p, is_drawn, has_alias) != BoundedStartupDecision::SkipIrrelevant
}

fn queue_on_create(p: &Arc<Pending>) {
    let Some(b) = bounded_gpl_binary_active() else {
        queue(p);
        return;
    };
    let mode = super::host::sidecar::cache_mode_of(b);
    let mut resolved = None;
    let decision = bounded_startup_decision_with_mode(p, drawn_before(p.key()), mode, |a| {
        resolved = resolve_pending_alias_exact_in(
            p,
            a,
            super::host::sidecar::AliasKind::Gpl,
            mode,
            |k| b.pipeline_binary_alias_keys(k),
            |k| b.pipeline_binary_get_sidecar(k),
        );
        resolved.is_some()
    });
    match decision {
        BoundedStartupDecision::SkipIrrelevant => {
            // Undrawn plain graphics with stored GPL libraries restore them in play ahead of their first draw, never compiling.
            if !plain_graphics(p)
                || HOLD.load(Ordering::Acquire)
                || DRAWN_COMMIT_LOW.load(Ordering::Relaxed)
                || p.warmed.load(Ordering::Relaxed)
                || p.queue_state.load(Ordering::Acquire) != NOT_QUEUED
                || super::skipped_shader(&p.shaders).is_some()
                || !workers()
            {
                return;
            }
            let alias = super::host::sidecar::alias_of_pending(p.key(), p.shaders(), p.effective_graphics(), false, mode);
            let Some(r) = expected_identity_for_pending_in(p, super::host::sidecar::AliasKind::Gpl, mode).and_then(|want| {
                super::host::sidecar::check_warm_alias_exact(
                    &alias,
                    &want,
                    |k| b.pipeline_binary_alias_keys(k),
                    |k| b.pipeline_binary_get_sidecar(k),
                )
            }) else {
                return;
            };
            let admitted = {
                let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                let admitted = queue.push_restore(p);
                if admitted {
                    wake_makers(&AVAILABLE);
                }
                admitted
            };
            if admitted {
                super::host::sidecar::record_warm_alias_bound(&r);
            }
        }
        BoundedStartupDecision::Restore | BoundedStartupDecision::Queue => {
            if let Some(r) = resolved.as_ref() {
                super::host::sidecar::record_warm_alias_bound(r);
            }
            queue_at(p, if p.computes() { QUEUED } else { HOT });
        }
    }
}

/// Registers a title pipeline creation, starting [`listed`] on first call and queueing `p`.
pub(crate) fn created(p: Pending) -> Arc<Pending> {
    static LISTED: std::sync::Once = std::sync::Once::new();
    LISTED.call_once(listed);
    CREATED[usize::from(p.computes())].fetch_add(1, Ordering::Relaxed);
    let p = shared(p);
    check_plans(&p);
    queue_on_create(&p);
    p
}

/// Checks the push plans of a pipeline the title creates, at once if they are known, else on a worker: a fault stops there and not at a draw. A replaced pixel program is the one whose quad mask variant is not its base's program, so that one is decided here as well.
fn check_plans(p: &Arc<Pending>) {
    if p.is_refused() || p.plans_checked.swap(true, Ordering::AcqRel) {
        return;
    }
    let mut jobs: Vec<Arc<Pending>> = Pending::stage_plan(p).map(Arc::new).into_iter().collect();
    let replaced = |s: &Arc<Shader>| s.stage == "pixel" && interface::takes_replacement(s, false, false);
    if p.graphics.is_some() && p.shaders.iter().any(replaced) {
        let variant = quad_variant(p);
        if let interface::Choice::LeftOut(why) = variant.choice {
            tracing::warn!(key = %variant.key, shaders = ?variant.shaders, %why, "quad mask variant: none, its pixel program is replaced and has no records form; draws with a quad sample mask are refused");
        }
        if !variant.is_refused() {
            jobs.extend(Pending::stage_plan(&variant).map(Arc::new));
        }
    }
    // Without workers the first draw makes the pipeline on its own thread, and the check is part of the making.
    if jobs.is_empty() || !workers() {
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    queue.defer_stages(&jobs);
    AVAILABLE.notify_all();
}

fn interleave_bucket(items: Vec<(String, String, Arc<Pending>)>) -> Vec<Arc<Pending>> {
    let mut group_idx: HashMap<String, usize> = HashMap::new();
    let mut groups: Vec<VecDeque<(String, Arc<Pending>)>> = Vec::new();
    for (primary, secondary, p) in items {
        let idx = match group_idx.get(&primary) {
            Some(&i) => i,
            None => {
                let i = groups.len();
                group_idx.insert(primary, i);
                groups.push(VecDeque::new());
                i
            }
        };
        groups[idx].push_back((secondary, p));
    }

    let mut sec_idx: HashMap<String, usize> = HashMap::new();
    let mut by_sec: Vec<VecDeque<usize>> = Vec::new();
    for (gi, group) in groups.iter().enumerate() {
        let sec = group.front().map(|(s, _)| s.as_str()).unwrap_or("");
        let si = match sec_idx.get(sec) {
            Some(&i) => i,
            None => {
                let i = by_sec.len();
                sec_idx.insert(sec.to_owned(), i);
                by_sec.push(VecDeque::new());
                i
            }
        };
        by_sec[si].push_back(gi);
    }

    let mut active_groups: Vec<usize> = Vec::with_capacity(groups.len());
    let mut sec_active: Vec<usize> = (0..by_sec.len()).collect();
    while !sec_active.is_empty() {
        let mut next_sec = Vec::with_capacity(sec_active.len());
        for si in sec_active {
            if let Some(gi) = by_sec[si].pop_front() {
                active_groups.push(gi);
                if !by_sec[si].is_empty() {
                    next_sec.push(si);
                }
            }
        }
        sec_active = next_sec;
    }

    let total: usize = groups.iter().map(VecDeque::len).sum();
    let mut out = Vec::with_capacity(total);
    while !active_groups.is_empty() {
        let mut next_groups = Vec::with_capacity(active_groups.len());
        for gi in active_groups {
            if let Some((_, p)) = groups[gi].pop_front() {
                out.push(p);
                if !groups[gi].is_empty() {
                    next_groups.push(gi);
                }
            }
        }
        active_groups = next_groups;
    }
    out
}

/// Plain graphics keys a non-GPL binary store already holds: their monolithic alias resolves with exact stage identity, or both their stage aliases are stored.
fn binary_store_trusted_keys(
    jobs: &[Arc<Pending>],
    mode: vesuvite_gpu_abi::identity::CacheModeSet,
    ops: &impl StagePrecompileOps,
) -> HashSet<String> {
    use super::host::sidecar::{self, AliasKind, FragRequestKey, PreRastRequestKey};
    let caps = super::host::active_device_caps();
    let exec_stored = |p: &Pending, alias: &[u8; 32]| {
        expected_identity_for_pending_in(p, AliasKind::Monolithic, mode).is_some_and(|want| {
            sidecar::check_warm_alias_exact(alias, &want, |a| ops.alias_keys(a), |a| ops.get_sidecar(a)).is_some()
        })
    };
    let mut checked: HashSet<&str> = HashSet::new();
    let mut trusted: HashSet<String> = HashSet::new();
    let mut stored_pre: HashSet<PreRastRequestKey> = HashSet::new();
    let mut stored_frag: HashSet<FragRequestKey> = HashSet::new();
    let mut checked_pre_alias: HashMap<PreRastRequestKey, bool> = HashMap::new();
    let mut checked_frag_alias: HashMap<FragRequestKey, bool> = HashMap::new();
    for p in jobs {
        if !plain_graphics(p) || !checked.insert(p.key()) {
            continue;
        }
        let alias = sidecar::alias_of_pending(p.key(), &p.shaders, p.graphics.as_deref(), false, mode);
        if exec_stored(p, &alias) {
            trusted.insert(p.key().to_owned());
            if let Some(g) = p.graphics.as_deref() {
                if let Some(pre) = PreRastRequestKey::of(&p.shaders, g, &caps) {
                    stored_pre.insert(pre);
                }
                if let Some(frag) = FragRequestKey::of(&p.shaders, g, false) {
                    stored_frag.insert(frag);
                }
            }
        }
    }
    for p in jobs {
        if !plain_graphics(p) || trusted.contains(p.key()) {
            continue;
        }
        let Some(g) = p.graphics.as_deref() else {
            continue;
        };
        let Some(pre) = PreRastRequestKey::of(&p.shaders, g, &caps) else {
            continue;
        };
        let Some(frag) = FragRequestKey::of(&p.shaders, g, false) else {
            continue;
        };
        let pre_ok = stored_pre.contains(&pre)
            || *checked_pre_alias.entry(pre.clone()).or_insert_with(|| {
                let alias = sidecar::pre_stage_alias(&pre, mode);
                pre_rast_stage_stored(&alias, &p.shaders, g, &caps, mode, |a| ops.alias_keys(a), |a| ops.get_sidecar(a))
            });
        if !pre_ok {
            continue;
        }
        let frag_ok = stored_frag.contains(&frag)
            || *checked_frag_alias.entry(frag.clone()).or_insert_with(|| {
                let alias = sidecar::frag_stage_alias(&frag, mode);
                frag_stage_stored_keys(&alias, &p.shaders, g, false, mode, |a| ops.alias_keys(a), |a| ops.get_sidecar(a))
                    .is_some()
            });
        if frag_ok {
            trusted.insert(p.key().to_owned());
        }
    }
    trusted
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GplPrewarmScope {
    BoundedStartup,
    FullCorpus,
}

/// [`resolve_prewarm_scope`] with `VSV_PRELOAD_PIPELINES` explicitly on (`full_corpus`) or off.
#[cfg(test)]
pub(super) fn gpl_prewarm_scope(linux_or_wine: bool, full_corpus: bool) -> GplPrewarmScope {
    resolve_prewarm_scope(linux_or_wine, None, Some(if full_corpus { "1" } else { "0" }))
}

impl GplPrewarmScope {
    /// The one startup scope for GPL and monolithic devices alike ([`current_prewarm_scope`]).
    pub(super) fn current() -> Self {
        current_prewarm_scope()
    }

    pub(super) fn blocks(self, p: &Pending, used: bool) -> bool {
        self == Self::FullCorpus || used || p.is_quad() || (!p.computes() && p.lasting())
    }
}

pub(super) struct GplBinaryPlan {
    scope: GplPrewarmScope,
    pub(super) ordered: Vec<Arc<Pending>>,
    pub(super) deferred: Vec<Arc<Pending>>,
    pub(super) healed_ps_aliases: Vec<([u8; 32], Vec<[u8; 32]>, [u8; 32])>,
    pub(super) drawn_jobs: usize,
    pub(super) compute_jobs: usize,
    pub(super) pre_rast_jobs: usize,
    pub(super) frag_jobs: usize,
    pub(super) warm_startup_hits: usize,
    /// Every reconciliation defect of the catalog the plan was made from ([`super::prepare::plan_catalog_prewarm`]).
    pub(super) defects: Vec<super::created::CatalogDefect>,
}

fn missing_compute_stages(
    jobs: &[Arc<Pending>],
    ops: &impl StagePrecompileOps,
) -> Vec<Arc<Pending>> {
    use super::host::sidecar;
    let mode = ops.cache_mode();
    super::prepare::collect_compute_jobs(jobs).into_iter().filter_map(|p| {
        let alias = sidecar::alias_of_pending(p.key(), p.shaders(), None, false, mode);
        let want = expected_compute_identity(p.shaders(), mode);
        sidecar::check_warm_alias_exact(&alias, &want, |k| ops.alias_keys(k), |k| ops.get_sidecar(k))
            .is_none()
            .then(|| Arc::new(Pending::stage_compute(&p, alias)))
    }).collect()
}

/// The base keys of the explicit quad mask variants among `jobs`: the quad requests a live catalog realized.
fn explicit_quad_bases(jobs: &[Arc<Pending>]) -> HashSet<String> {
    jobs.iter().filter_map(|p| p.base_key()).map(str::to_owned).collect()
}

/// The pipeline a planned executable request makes: its own job, or the shared quad mask variant of its base.
fn executable_job(r: &super::prepare::PlannedGraphicsRequest) -> Arc<Pending> {
    if r.quad && !r.job.is_quad() {
        shared(Pending::quad_of(&r.job))
    } else {
        Arc::clone(&r.job)
    }
}

/// `selected` once per key in listing order (so [`order_listed_with_hot`] interleaves as listed), then any the listing lacks.
fn in_listing_order(jobs: &[Arc<Pending>], selected: Vec<Arc<Pending>>) -> Vec<Arc<Pending>> {
    let wanted: HashSet<&str> = selected.iter().map(|p| p.key()).collect();
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<Arc<Pending>> =
        jobs.iter().filter(|p| wanted.contains(p.key()) && seen.insert(p.key().to_owned())).cloned().collect();
    out.extend(selected.iter().filter(|p| seen.insert(p.key().to_owned())).cloned());
    out
}

fn missing_pre_rast_stages(
    jobs: &[Arc<Pending>],
    caps: &vesuvite_gpu_abi::DeviceCapabilities,
    ops: &impl StagePrecompileOps,
) -> Vec<Arc<Pending>> {
    let mode = ops.cache_mode();
    let probing = ops.binary_active();
    super::prepare::collect_pre_rast_jobs(jobs, caps, mode, false)
        .into_iter()
        .filter_map(|item| {
            let g = item.graphics.or_else(|| item.pending.effective_graphics().cloned())?;
            let stored = probing
                && pre_rast_stage_stored(
                    &item.alias,
                    item.pending.shaders(),
                    &g,
                    caps,
                    mode,
                    |a| ops.alias_keys(a),
                    |a| ops.get_sidecar(a),
                );
            (!stored).then(|| Arc::new(Pending::stage_pre_rast(&item.pending, g, item.alias)))
        })
        .collect()
}

/// Whether `item`'s fragment stage alias holds its exact stage sidecar; never without a binary store.
fn frag_job_stored_keys(
    item: &super::prepare::FragJob,
    ops: &impl StagePrecompileOps,
    mode: vesuvite_gpu_abi::identity::CacheModeSet,
) -> Option<Vec<[u8; 32]>> {
    let g = item.pending.effective_graphics().filter(|_| ops.binary_active())?;
    frag_stage_stored_keys(
        &item.stage_alias,
        item.pending.shaders(),
        g,
        false,
        mode,
        |a| ops.alias_keys(a),
        |a| ops.get_sidecar(a),
    )
}

/// Whether a pixel shader's fragment group is stored whole: every variant's stage alias verifies with one bound key ([`frag_job_stored_keys`]), and its PS alias holds exactly those keys (sorted, deduplicated) with the exact `coverage` sidecar.
fn frag_ps_group_covered(
    variants: &[super::prepare::FragJob],
    ps_alias: &[u8; 32],
    coverage: &[u8; 32],
    ops: &impl StagePrecompileOps,
    mode: vesuvite_gpu_abi::identity::CacheModeSet,
) -> bool {
    if variants.is_empty() {
        return false;
    }
    let mut verified = Vec::with_capacity(variants.len());
    for item in variants {
        match frag_job_stored_keys(item, ops, mode).as_deref() {
            Some(&[key]) => verified.push(key),
            _ => return false,
        }
    }
    verified.sort_unstable();
    verified.dedup();
    let stored = ops.alias_keys(ps_alias).map(|mut keys| {
        keys.sort_unstable();
        keys
    });
    stored.as_deref() == Some(verified.as_slice()) && ops.get_sidecar(ps_alias).as_deref() == Some(coverage.as_slice())
}

/// [`plan_gpl_binary_prewarm_reconciled`] of a catalog with no reconciliation defects.
#[cfg(test)]
pub(super) fn plan_gpl_binary_prewarm(
    jobs: Vec<Arc<Pending>>,
    drawn: &HashSet<String>,
    caps: &vesuvite_gpu_abi::DeviceCapabilities,
    ops: &impl StagePrecompileOps,
    resolve_threads: usize,
    scope: GplPrewarmScope,
) -> GplBinaryPlan {
    plan_gpl_binary_prewarm_reconciled(jobs, drawn, caps, ops, resolve_threads, scope, Vec::new())
}

/// Plans a GPL boot from the shared catalog plan, with or without a binary store: FullCorpus makes every unique compute executable, warms every unique pre-raster and fragment stage, and links only drawn and quad executables after them; BoundedStartup keeps the exact-identity startup decision.
pub(super) fn plan_gpl_binary_prewarm_reconciled(
    jobs: Vec<Arc<Pending>>,
    drawn: &HashSet<String>,
    caps: &vesuvite_gpu_abi::DeviceCapabilities,
    ops: &impl StagePrecompileOps,
    resolve_threads: usize,
    scope: GplPrewarmScope,
    pre_defects: Vec<super::created::CatalogDefect>,
) -> GplBinaryPlan {
    use super::host::sidecar;
    let mode = ops.cache_mode();
    let probing = ops.binary_active();
    let quads = explicit_quad_bases(&jobs);
    let catalog = super::prepare::plan_catalog_prewarm(&jobs, drawn, &quads, scope, true, &[], pre_defects);
    let planned: HashSet<&str> = catalog
        .compute_jobs
        .iter()
        .chain(&catalog.deferred)
        .map(|p| p.key())
        .chain(catalog.all_graphics_for_stages.iter().map(|r| r.job.key()))
        .collect();
    let mut seen_hot: HashSet<String> = HashSet::new();
    let mut seen_deferred: HashSet<String> = HashSet::new();
    let mut hot_raw: Vec<Arc<Pending>> = Vec::new();
    let mut warm_startup_hits = 0usize;
    let bounded_decision = |p: &Pending, is_drawn: bool| {
        let mut resolved = None;
        let decision = bounded_startup_decision_with_mode(p, is_drawn, mode, |a| {
            resolved = probing
                .then(|| {
                    resolve_pending_alias_exact_in(
                        p,
                        a,
                        sidecar::AliasKind::Gpl,
                        mode,
                        |k| ops.alias_keys(k),
                        |k| ops.get_sidecar(k),
                    )
                })
                .flatten();
            resolved.is_some()
        });
        if let Some(r) = resolved.as_ref() {
            sidecar::record_warm_alias_bound(r);
        }
        decision
    };
    let mut compute_jobs_planned: Vec<Arc<Pending>> = Vec::new();
    match scope {
        GplPrewarmScope::BoundedStartup => {
            for p in jobs.iter().filter(|p| planned.contains(p.key()) && !p.is_refused()) {
                let is_hot = match bounded_decision(p, drawn.contains(p.key())) {
                    BoundedStartupDecision::Queue => true,
                    BoundedStartupDecision::Restore => {
                        warm_startup_hits += 1;
                        true
                    }
                    BoundedStartupDecision::SkipIrrelevant => false,
                };
                if is_hot && seen_hot.insert(p.key().to_owned()) {
                    hot_raw.push(Arc::clone(p));
                }
            }
        }
        GplPrewarmScope::FullCorpus => {
            let executables = catalog.monolithic_executables.iter().map(executable_job).collect();
            hot_raw = in_listing_order(&jobs, executables);
            seen_hot.extend(hot_raw.iter().map(|p| p.key().to_owned()));
            // Real compute executables, so workers retain usable handles; a stage-only compute job releases its handle.
            compute_jobs_planned = in_listing_order(&jobs, catalog.compute_jobs.clone());
            seen_hot.extend(compute_jobs_planned.iter().map(|p| p.key().to_owned()));
        }
    }
    let deferred: Vec<Arc<Pending>> = jobs
        .iter()
        .filter(|p| {
            planned.contains(p.key())
                && !seen_hot.contains(p.key())
                && !p.is_refused()
                && (p.computes() || plain_graphics(p) || p.is_quad())
                && seen_deferred.insert(p.key().to_owned())
        })
        .cloned()
        .collect();

    let (hot_ordered, _) = order_listed_with_hot(hot_raw, drawn);
    let drawn_jobs = hot_ordered.len();

    let mut pre_rast_stage_jobs = Vec::new();
    let mut frag_stage_jobs: Vec<Arc<Pending>> = Vec::new();
    let mut healed_ps_aliases: Vec<([u8; 32], Vec<[u8; 32]>, [u8; 32])> = Vec::new();

    if scope == GplPrewarmScope::FullCorpus {
        let stage_jobs = catalog.stage_jobs();
        let mut eligible_gfx: Vec<(Arc<Pending>, Option<String>)> = Vec::new();
        let mut entries_by_ps: HashMap<Option<String>, Vec<sidecar::FragCoverageEntry<'_>>> = HashMap::new();
        for job in &stage_jobs {
            let Some(g) = job.effective_graphics() else {
                continue;
            };
            if sidecar::PreRastRequestKey::of(job.shaders(), g, caps).is_none() {
                continue;
            }
            let Some((ps_hash, entry)) = sidecar::frag_coverage_entry_of(job.shaders(), g) else {
                continue;
            };
            if probing && ps_hash.is_none() {
                continue;
            }
            entries_by_ps.entry(ps_hash.clone()).or_default().push(entry);
            eligible_gfx.push((Arc::clone(job), ps_hash));
        }
        let coverage_by_ps: HashMap<Option<String>, [u8; 32]> = entries_by_ps
            .into_iter()
            .map(|(ps_hash, entries)| {
                let cov = sidecar::frag_ps_coverage_sidecar(ps_hash.as_deref(), entries);
                (ps_hash, cov)
            })
            .collect();
        let ps_covered: HashSet<Option<String>> = if probing {
            let eligible_jobs: Vec<Arc<Pending>> = eligible_gfx.iter().map(|(job, _)| Arc::clone(job)).collect();
            let mut variants_by_ps: HashMap<Option<String>, Vec<super::prepare::FragJob>> = HashMap::new();
            for item in super::prepare::collect_frag_jobs(&eligible_jobs, mode).0 {
                variants_by_ps.entry(item.ps_hash.clone()).or_default().push(item);
            }
            coverage_by_ps
                .iter()
                .filter(|(ps_hash, coverage)| {
                    let ps_alias = sidecar::frag_ps_alias(ps_hash.as_deref(), mode);
                    variants_by_ps
                        .get(*ps_hash)
                        .is_some_and(|variants| frag_ps_group_covered(variants, &ps_alias, coverage, ops, mode))
                })
                .map(|(ps_hash, _)| ps_hash.clone())
                .collect()
        } else {
            HashSet::new()
        };

        pre_rast_stage_jobs = missing_pre_rast_stages(&stage_jobs, caps, ops);

        let missing_ps_jobs: Vec<Arc<Pending>> = eligible_gfx
            .into_iter()
            .filter(|(_, ps_hash)| !ps_covered.contains(ps_hash))
            .map(|(job, _)| job)
            .collect();

        if !missing_ps_jobs.is_empty() {
            super::prepare::resolve_graphics_shaders(&missing_ps_jobs, resolve_threads.max(1));
            let tainted_ps = super::prepare::tainted_ps_hashes(&missing_ps_jobs);
            let (frag_all, ps_counts) = super::prepare::collect_frag_jobs(&missing_ps_jobs, mode);
            let mut frag_by_ps: HashMap<Option<String>, Vec<super::prepare::FragJob>> = HashMap::new();
            let mut ps_order: Vec<Option<String>> = Vec::new();
            for item in frag_all {
                if !frag_by_ps.contains_key(&item.ps_hash) {
                    ps_order.push(item.ps_hash.clone());
                }
                frag_by_ps.entry(item.ps_hash.clone()).or_default().push(item);
            }
            for ps_hash in ps_order {
                let total = ps_counts.get(&ps_hash).copied().unwrap_or(0);
                if total == 0 {
                    continue;
                }
                let tainted = tainted_ps.contains(&ps_hash);
                let items = frag_by_ps.remove(&ps_hash).unwrap_or_default();
                let ps_alias = sidecar::frag_ps_alias(ps_hash.as_deref(), mode);
                let coverage_sidecar = coverage_by_ps
                    .get(&ps_hash)
                    .copied()
                    .unwrap_or_else(|| sidecar::frag_ps_coverage_sidecar(ps_hash.as_deref(), Vec::new()));
                let mut stored_variants = 0usize;
                let mut stored_keys: Vec<[u8; 32]> = Vec::new();
                let mut missing: Vec<super::prepare::FragJob> = Vec::new();
                for item in items {
                    if let Some(keys) = frag_job_stored_keys(&item, ops, mode) {
                        stored_variants += 1;
                        for key in keys {
                            if !stored_keys.contains(&key) {
                                stored_keys.push(key);
                            }
                        }
                    } else {
                        missing.push(item);
                    }
                }
                if missing.is_empty() && stored_variants == total && !stored_keys.is_empty() {
                    if !tainted {
                        stored_keys.sort_unstable();
                        healed_ps_aliases.push((ps_alias, stored_keys, coverage_sidecar));
                    }
                    continue;
                }
                let queued_missing: Vec<(super::prepare::FragJob, GraphicsState)> = missing
                    .into_iter()
                    .filter_map(|item| {
                        let g = item.pending.effective_graphics().cloned()?;
                        Some((item, g))
                    })
                    .collect();
                if queued_missing.is_empty() {
                    continue;
                }
                let group = (probing && !tainted).then(|| {
                    Arc::new(FragPsGroup::new(
                        ps_alias,
                        coverage_sidecar,
                        total,
                        stored_variants,
                        stored_keys,
                        queued_missing.len(),
                    ))
                });
                for (item, g) in queued_missing {
                    frag_stage_jobs.push(Arc::new(Pending::stage_frag(
                        &item.pending,
                        g,
                        item.stage_alias,
                        group.clone(),
                    )));
                }
            }
        }
    }

    let compute_jobs = compute_jobs_planned.len();
    let pre_rast_jobs = pre_rast_stage_jobs.len();
    let frag_jobs = frag_stage_jobs.len();
    let mut ordered = Vec::with_capacity(drawn_jobs + compute_jobs + pre_rast_jobs + frag_jobs);
    // Stage dependencies first, so hot executables link against libraries already warmed.
    ordered.extend(pre_rast_stage_jobs);
    ordered.extend(frag_stage_jobs);
    ordered.extend(compute_jobs_planned);
    ordered.extend(hot_ordered);
    tracing::debug!(
        unbuildable_quad_variants = catalog.unbuildable_variants.len(),
        binary_store = probing,
        "pipelines: GPL catalog plan accounted its unbuildable quad mask variants"
    );
    GplBinaryPlan {
        scope,
        ordered,
        deferred,
        healed_ps_aliases,
        drawn_jobs,
        compute_jobs,
        pre_rast_jobs,
        frag_jobs,
        warm_startup_hits,
        defects: catalog.defects,
    }
}

fn apply_gpl_binary_plan(plan: GplBinaryPlan, ops: &impl StagePrecompileOps) -> (ListedWork, usize) {
    let GplBinaryPlan {
        scope,
        mut ordered,
        deferred,
        healed_ps_aliases,
        drawn_jobs,
        compute_jobs,
        pre_rast_jobs,
        frag_jobs,
        warm_startup_hits,
        defects: _,
    } = plan;
    let healed = healed_ps_aliases.len();
    if ops.binary_active() {
        for (ps_alias, keys, sidecar) in healed_ps_aliases {
            ops.bind_keys(&ps_alias, &keys, &sidecar);
        }
    }
    let (mut deferred, active_deferred): (Vec<_>, Vec<_>) =
        deferred.into_iter().partition(|p| p.defer_to_first_draw());
    // Asked meanwhile: made with the hot executables, still after every stage dependency.
    let hot_at = ordered.len() - drawn_jobs;
    ordered.splice(hot_at..hot_at, active_deferred);
    tracing::info!(
        left_to_first_draw = deferred.len(),
        drawn = drawn_jobs,
        compute_stage = compute_jobs,
        pre_rast_stage = pre_rast_jobs,
        frag_stage = frag_jobs,
        healed_ps = healed,
        warm = ordered.len(),
        "pipelines: deduplicated GPL binary-store boot prewarm plan"
    );
    if scope == GplPrewarmScope::FullCorpus {
        deferred.clear();
    } else if warm_startup_hits > 0 && ordered.is_empty() {
        mark_listed_warm_empty();
    }
    (ListedWork { blocking: ordered, deferred }, pre_rast_jobs + frag_jobs)
}

pub(super) struct ListedWork {
    pub(super) blocking: Vec<Arc<Pending>>,
    pub(super) deferred: Vec<Arc<Pending>>,
}

impl ListedWork {
    fn blocking_only((blocking, unique): (Vec<Arc<Pending>>, usize)) -> (Self, usize) {
        (Self { blocking, deferred: Vec::new() }, unique)
    }
}

fn deferred_stage_jobs(
    deferred: &[Arc<Pending>],
    caps: &vesuvite_gpu_abi::DeviceCapabilities,
    ops: &impl StagePrecompileOps,
) -> Vec<Arc<Pending>> {
    // Keep post-listing metadata work on the listing thread while the title runs.
    let mode = ops.cache_mode();
    let compute = missing_compute_stages(deferred, ops);
    let pre = missing_pre_rast_stages(deferred, caps, ops);
    // A partial catalog must never replace the blocking tier's PS coverage sidecar.
    let frag: Vec<_> = super::prepare::collect_frag_jobs(deferred, mode)
        .0.into_iter()
        .filter(|item| item.ps_hash.is_some() && frag_job_stored_keys(item, ops, mode).is_none())
        .filter_map(|item| {
            let g = item.pending.effective_graphics()?.clone();
            Some(Arc::new(Pending::stage_frag(&item.pending, g, item.stage_alias, None)))
        })
        .collect();
    let stage_jobs = pre.len() + frag.len();
    tracing::info!(
        compute = compute.len(), pre_rast = pre.len(), frag = frag.len(),
        "pipelines: deferred catalog misses for live workers"
    );
    let mut deferred = Vec::with_capacity(stage_jobs + compute.len());
    let mut stages = [pre.into_iter(), frag.into_iter(), compute.into_iter()];
    while stages.iter().any(|s| s.len() > 0) {
        deferred.extend(stages.iter_mut().filter_map(Iterator::next));
    }
    deferred
}

/// What live startup queues from a listed catalog, and the reconciliation defects its ledger reports.
pub(super) struct LiveListedOrder {
    pub(super) work: ListedWork,
    pub(super) unique_stage_jobs: usize,
    pub(super) reconciliation_defects: usize,
}

/// [`order_listed_with_scope_and_backend`] of a catalog with no defects, on the host device and the current scope.
#[cfg(test)]
fn order_listed_for_warm(jobs: Vec<Arc<Pending>>) -> (ListedWork, usize) {
    let order = order_listed_reconciled(jobs, &super::created::drawn(), Vec::new());
    (order.work, order.unique_stage_jobs)
}

/// Orders a reconciled live catalog on the host device in the current scope ([`GplPrewarmScope::current`]) and this platform's trusted-undrawn deferral policy ([`current_bypass_trusted_undrawn_deferral`]).
pub(super) fn order_listed_reconciled(
    jobs: Vec<Arc<Pending>>,
    drawn: &HashSet<String>,
    pre_defects: Vec<super::created::CatalogDefect>,
) -> LiveListedOrder {
    order_listed_with_policy(
        jobs,
        drawn,
        GplPrewarmScope::current(),
        current_bypass_trusted_undrawn_deferral(),
        &HostStagePrecompileOps,
        pre_defects,
    )
}

/// [`order_listed_with_policy`] bypassing the trusted-undrawn deferral exactly in FullCorpus (the Linux/Wine policy).
#[cfg(test)]
pub(super) fn order_listed_with_scope_and_backend(
    jobs: Vec<Arc<Pending>>,
    drawn: &HashSet<String>,
    scope: GplPrewarmScope,
    ops: &impl LivePrewarmOps,
    pre_defects: Vec<super::created::CatalogDefect>,
) -> LiveListedOrder {
    order_listed_with_policy(jobs, drawn, scope, scope == GplPrewarmScope::FullCorpus, ops, pre_defects)
}

/// Plans live startup by device capability: a GPL device ([`plan_gpl_binary_prewarm_reconciled`], with or without a binary store) or a monolithic one ([`plan_monolithic_live_prewarm_with_policy`]); every job reaches the catalog plan, which accounts unbuildable quad variants.
pub(super) fn order_listed_with_policy(
    jobs: Vec<Arc<Pending>>,
    drawn: &HashSet<String>,
    scope: GplPrewarmScope,
    bypass_undrawn_deferral: bool,
    ops: &impl LivePrewarmOps,
    pre_defects: Vec<super::created::CatalogDefect>,
) -> LiveListedOrder {
    let caps = ops.caps();
    if caps.graphics_pipeline_library {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let plan = plan_gpl_binary_prewarm_reconciled(jobs, drawn, &caps, ops, threads, scope, pre_defects);
        let reconciliation_defects = plan.defects.len();
        let (work, unique_stage_jobs) = apply_gpl_binary_plan(plan, ops);
        return LiveListedOrder { work, unique_stage_jobs, reconciliation_defects };
    }
    plan_monolithic_live_prewarm_with_policy(jobs, drawn, scope, bypass_undrawn_deferral, ops, pre_defects)
}

/// [`plan_monolithic_live_prewarm_with_policy`] bypassing the trusted-undrawn deferral exactly in FullCorpus (the Linux/Wine policy).
#[cfg(test)]
pub(super) fn plan_monolithic_live_prewarm(
    jobs: Vec<Arc<Pending>>,
    drawn: &HashSet<String>,
    scope: GplPrewarmScope,
    ops: &impl LivePrewarmOps,
    pre_defects: Vec<super::created::CatalogDefect>,
) -> LiveListedOrder {
    plan_monolithic_live_prewarm_with_policy(jobs, drawn, scope, scope == GplPrewarmScope::FullCorpus, ops, pre_defects)
}

/// Plans a monolithic boot over every job the catalog plan selects in `scope`: blocking on all of them (drawn and quad first) when `bypass_undrawn_deferral`, else leaving trusted undrawn plain graphics to their first draw ([`plan_prewarm`], [`defer_planned`]) with a binary store or the driver cache alike.
pub(super) fn plan_monolithic_live_prewarm_with_policy(
    jobs: Vec<Arc<Pending>>,
    drawn: &HashSet<String>,
    scope: GplPrewarmScope,
    bypass_undrawn_deferral: bool,
    ops: &impl LivePrewarmOps,
    pre_defects: Vec<super::created::CatalogDefect>,
) -> LiveListedOrder {
    let quads = explicit_quad_bases(&jobs);
    let catalog = super::prepare::plan_catalog_prewarm(&jobs, drawn, &quads, scope, false, &[], pre_defects);
    let reconciliation_defects = catalog.defects.len();
    // Every eligible job: without GPL each selected graphics request is an executable, a bounded bootstrap's non-blocking ones included.
    let mut selected = catalog.compute_jobs.clone();
    selected.extend(catalog.all_graphics_for_stages.iter().map(executable_job));
    selected.extend(catalog.deferred.iter().cloned());
    let selected = in_listing_order(&jobs, selected);
    let blocking = if bypass_undrawn_deferral {
        selected
    } else {
        let plan = if ops.binary_active() {
            let trusted = binary_store_trusted_keys(&selected, ops.cache_mode(), ops);
            plan_prewarm(selected, drawn, true, |k| trusted.contains(k), |p| ops.probe_driver_cache(p))
        } else {
            let warmed: HashSet<String> =
                selected.iter().filter(|p| ops.key_warmed(&p.warm_name())).map(|p| p.key().to_owned()).collect();
            plan_prewarm(selected, drawn, false, |k| warmed.contains(k), |p| ops.probe_driver_cache(p))
        };
        defer_planned(plan)
    };
    let (work, unique_stage_jobs) = ListedWork::blocking_only(order_listed_with_hot(blocking, drawn));
    tracing::info!(
        scope = ?scope,
        bypass_undrawn_deferral,
        compute = catalog.compute_jobs.len(),
        executables = catalog.monolithic_executables.len(),
        unbuildable_quad_variants = catalog.unbuildable_variants.len(),
        blocking = work.blocking.len(),
        catalog_defects = reconciliation_defects,
        "pipelines: monolithic boot prewarm plan"
    );
    LiveListedOrder { work, unique_stage_jobs, reconciliation_defects }
}

/// The listed jobs boot warms, those left to their first draw, and the wipe probe's sample.
struct PrewarmPlan {
    warm: Vec<Arc<Pending>>,
    deferred: Vec<Arc<Pending>>,
    sample: super::blobs::WipeSample,
}

/// A graphics pipeline that is not a quad mask variant (those are kept resident once made).
fn plain_graphics(p: &Pending) -> bool {
    !p.computes() && p.base.is_none() && p.graphics.is_some()
}

/// Boot warms drawn and never-warmed keys; plain graphics keys warmed in an earlier run and never drawn wait for their first draw, unless probing a sample of trusted keys finds the driver's cache wiped.
fn plan_prewarm(
    jobs: Vec<Arc<Pending>>,
    drawn: &HashSet<String>,
    binary_store_active: bool,
    trusted: impl Fn(&str) -> bool,
    mut probe: impl FnMut(&Pending) -> Option<super::blobs::Probe<()>>,
) -> PrewarmPlan {
    use super::blobs::{Probe, WIPE_SAMPLE, WipeSample};
    let (deferred, mut warm): (Vec<_>, Vec<_>) =
        jobs.into_iter().partition(|p| plain_graphics(p) && !drawn.contains(p.key()) && trusted(p.key()));
    let mut sample = WipeSample::default();
    if deferred.is_empty() || binary_store_active {
        return PrewarmPlan { warm, deferred, sample };
    }
    let drawn_trusted: Vec<&Arc<Pending>> = warm.iter().filter(|p| plain_graphics(p) && trusted(p.key())).collect();
    let pool = if drawn_trusted.is_empty() { deferred.iter().collect() } else { drawn_trusted };
    let n = pool.len().min(WIPE_SAMPLE);
    for i in 0..n {
        let Some(outcome) = probe(pool[i * pool.len() / n]) else { continue };
        sample.add(&outcome);
        if matches!(outcome, Probe::Unsupported) {
            break;
        }
    }
    if !sample.wiped() {
        return PrewarmPlan { warm, deferred, sample };
    }
    warm.extend(deferred);
    PrewarmPlan { warm, deferred: Vec::new(), sample }
}

/// Releases the plan's deferred jobs to their first draw and returns what boot warms; a job a draw asked for meanwhile is warmed.
fn defer_planned(plan: PrewarmPlan) -> Vec<Arc<Pending>> {
    let PrewarmPlan { mut warm, deferred, sample } = plan;
    let considered = deferred.len();
    let mut left = 0u64;
    for p in deferred {
        if p.defer_to_first_draw() {
            left += 1;
        } else {
            warm.push(p);
        }
    }
    if sample.wiped() {
        tracing::warn!(
            probe_hits = sample.hits,
            probe_misses = sample.misses,
            warm = warm.len(),
            "pipelines: a sampled driver cache probe found the cache wiped, escalating to a full warm of every listed pipeline"
        );
    } else if considered > 0 {
        tracing::info!(
            left_to_first_draw = left,
            warm = warm.len(),
            probe_hits = sample.hits,
            probe_misses = sample.misses,
            probe_unsupported = sample.unsupported,
            "pipelines: listed graphics pipelines warmed in an earlier run and never drawn are made at their first draw"
        );
    }
    warm
}

impl Pending {
    /// Probes the driver's cache for this plain graphics pipeline's stage libraries; `None` when they are resident already, which says nothing of the driver's cache.
    fn probe_driver_cache(&self) -> Option<super::blobs::Probe<()>> {
        use vesuvite_gpu_abi::pipeline::CompileScope;
        let graphics = self.graphics.as_deref()?;
        if let Some((pre, frag)) = HostPipeline::ready_stage_ids(&self.shaders, graphics, false)
            && super::host::stages_already_warmed(&pre, &frag)
        {
            return None;
        }
        let pin = keep_drawn_pipeline(&self.key);
        let _pin = super::host::PinScope::enter(pin);
        let _code = CodeHold::begin();
        let _scope = super::blobs::CompileScopeGuard::new(CompileScope::Prewarm);
        let probe = super::blobs::linux_probe(|| {
            HostPipeline::warm_graphics_pinned_with_alias(&self.shaders, Some(graphics), false, pin, Some(&self.key)).ok().then_some(())
        });
        if matches!(probe, super::blobs::Probe::Miss) {
            super::blobs::linux_invalidate_warmed(&self.warm_name());
        }
        Some(probe)
    }
}

fn order_listed_with_hot(jobs: Vec<Arc<Pending>>, hot: &HashSet<String>) -> (Vec<Arc<Pending>>, usize) {
    use super::host::sidecar::{FragRequestKey, PreRastRequestKey};
    let caps = super::host::active_device_caps();
    let mut seen_cs: HashSet<String> = HashSet::new();
    let mut seen_pre_rast: HashSet<PreRastRequestKey> = HashSet::new();
    let mut seen_frag: HashSet<FragRequestKey> = HashSet::new();
    let mut unique_gfx: Vec<(String, String, Arc<Pending>)> = Vec::new();
    let mut dupes_gfx: Vec<Arc<Pending>> = Vec::new();
    let mut unique_cs: Vec<(String, String, Arc<Pending>)> = Vec::new();
    let mut dupes_cs: Vec<Arc<Pending>> = Vec::new();
    for p in jobs {
        if p.computes() {
            let cs_hash = p.shaders[0].name().to_owned();
            if seen_cs.insert(cs_hash.clone()) {
                let tag = format!("cs:{cs_hash}");
                unique_cs.push((tag.clone(), tag, p));
            } else {
                dupes_cs.push(p);
            }
            continue;
        }
        let graphics = match &p.base {
            None => p.graphics.as_deref(),
            Some(base) => base.graphics.as_deref(),
        };
        let keys = graphics.and_then(|g| {
            Some((
                PreRastRequestKey::of(&p.shaders, g, &caps)?,
                FragRequestKey::of(&p.shaders, g, p.base.is_some())?,
            ))
        });
        if let Some((pre_key, frag_key)) = keys {
            let primary = pre_key.stage0_hash.clone();
            let secondary = frag_key.ps_hash.clone().unwrap_or_default();
            let new_pre = seen_pre_rast.insert(pre_key);
            let new_frag = seen_frag.insert(frag_key);
            if new_pre || new_frag {
                p.stage_job.store(true, Ordering::Relaxed);
                unique_gfx.push((primary, secondary, p));
            } else {
                dupes_gfx.push(p);
            }
        } else {
            dupes_gfx.push(p);
        }
    }
    let ordered_gfx = interleave_bucket(unique_gfx);
    let ordered_cs = interleave_bucket(unique_cs);
    let unique_len = ordered_gfx.len() + ordered_cs.len();
    let mut ordered = Vec::with_capacity(unique_len + dupes_gfx.len() + dupes_cs.len());
    let (hot_gfx, cold_gfx): (Vec<_>, Vec<_>) =
        ordered_gfx.into_iter().chain(dupes_gfx).partition(|p| hot.contains(p.key()));
    // Drain the hot set, then the fast graphics unique+duplicate pipelines, before long compute compiles.
    ordered.extend(hot_gfx);
    ordered.extend(cold_gfx);
    ordered.extend(ordered_cs);
    ordered.extend(dupes_cs);
    (ordered, unique_len)
}

fn queue_deferred_catalog(mut deferred: Vec<Arc<Pending>>) {
    deferred.retain(|p| p.asked.load(Ordering::Acquire) == u64::MAX && p.made.get().is_none());
    if deferred.is_empty() {
        return;
    }
    if !workers() || WORKERS.load(Ordering::Acquire) <= 1 {
        tracing::info!(count = deferred.len(), "pipelines: no spare worker for deferred stages");
        return;
    }
    let caps = crate::backend::require_backend().capabilities();
    let stages = deferred_stage_jobs(&deferred, &caps, &HostStagePrecompileOps);
    if stages.is_empty() {
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    queue.defer_stages(&stages);
    AVAILABLE.notify_all();
}

/// Whether a listed job reaches a ledger outcome at all: not skipped, empty or left out ([`register_listed_selected_in`]).
fn listed_trackable(p: &Pending) -> bool {
    super::skipped_shader(&p.shaders).is_none() && !p.shaders.is_empty() && !p.is_refused()
}

/// Whether a listed job is one [`queue_batch_with_hot`] makes (unless queued already at its priority): trackable and neither released warm nor left to its first draw.
fn listed_makeable(p: &Pending) -> bool {
    !p.warmed.load(Ordering::Relaxed) && listed_trackable(p)
}

/// A listed job's queue priority: graphics stage libraries block the hot graphics ([`Queue::blocking_stages`]), drawn and quad graphics are hot, the rest queued.
fn batch_priority(p: &Pending, hot: &HashSet<String>) -> u8 {
    if p.computes() {
        QUEUED
    } else if p.is_stage_prewarm() || p.is_quad() || hot.contains(p.key()) {
        HOT
    } else {
        QUEUED
    }
}

/// Queues each makeable listed job at its [`batch_priority`], raising one the title queued lower meanwhile (a drawn job created at [`QUEUED`] becomes [`HOT`]) and leaving one asked for or being made.
fn queue_batch_with_hot(items: &[Arc<Pending>], hot: &HashSet<String>) -> u64 {
    let eligible: Vec<&Arc<Pending>> = items
        .iter()
        .filter(|p| listed_makeable(p) && p.queue_state.load(Ordering::Relaxed) < batch_priority(p, hot))
        .collect();
    if eligible.is_empty() {
        return 0;
    }
    if !workers() {
        let mut made = 0u64;
        for p in eligible {
            if claim_sync_in(&QUEUE, p) {
                p.make();
                made += 1;
            }
        }
        return made;
    }
    let mut added = 0u64;
    let allow_undrawn = allow_undrawn_now();
    let pin = prewarm_code_budget() > 0;
    let mut pinned: Vec<&Arc<Pending>> = Vec::new();
    let (undrawn, changed) = {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let prev_undrawn = queue.undrawn;
        let mut notify = false;
        for p in eligible {
            if p.warmed.load(Ordering::Relaxed) {
                continue;
            }
            let priority = batch_priority(p, hot);
            if let Some(new) = queue.push(p, priority) {
                if priority != QUEUED || p.computes() {
                    notify = true;
                }
                added += u64::from(new);
                if pin
                    && p.stage_job.load(Ordering::Relaxed)
                    && (priority == HOT || allow_undrawn)
                    && !p.code_refs.load(Ordering::Acquire)
                {
                    pinned.push(p);
                }
            }
        }
        let undrawn = queue.undrawn;
        let changed = added > 0 || undrawn != prev_undrawn;
        if !pinned.is_empty() {
            // Under the queue's lock, so no worker makes one of them before its references are counted.
            with_prewarm_code(|c| {
                for p in pinned {
                    p.code_refs.store(true, Ordering::Release);
                    c.add_refs(&p.shaders);
                }
            });
        }
        if changed {
            let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
            counts.undrawn = undrawn;
            counts.waiting += added;
            if added > 0 {
                PEAK.fetch_max(counts.waiting, Ordering::Relaxed);
            }
            drop(counts);
            if notify || allow_undrawn_now() {
                AVAILABLE.notify_all();
            }
        }
        (undrawn, changed)
    };
    if changed {
        wake_done();
    }
    if !allow_undrawn && undrawn > 0 {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::info!(
                paused_undrawn = undrawn,
                "pipelines: pausing un-drawn background prewarm in play (VSV_PREWARM_IN_PLAY=1 to enable)"
            );
        });
    }
    added
}

mod notices;
#[cfg(test)]
pub(crate) use notices::notice_panel;
mod progress;
#[allow(unused_imports)]
pub use progress::*;

/// Runs `f` within a single per-frame budget shared across all threads, returning unused budget on finish; false when none was left and `f` did not run.
fn run_with_frame_budget(
    spent_lock: &Mutex<(u64, Duration)>,
    budget: Duration,
    frame: u64,
    f: impl FnOnce(Duration),
) -> bool {
    let left = {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        let left = budget.saturating_sub(spent.1);
        spent.1 += left;
        left
    };
    if left.is_zero() {
        return false;
    }
    let started = Instant::now();
    f(left);
    let whole = started.elapsed();
    BLOCKED_US.fetch_add(whole.as_micros() as u64, Ordering::Relaxed);
    let waited = whole.min(left);
    {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            spent.1 = spent.1.saturating_sub(left - waited);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::PipelineWaitUs, whole.as_micros() as u64);
    true
}

/// Hands an asked-for `p` to a worker without waiting ([`start_or_claim`]); only where there are no workers is it made here.
fn hand_to_worker(p: &Arc<Pending>) -> Started {
    let started = start_or_claim(p, ClaimPolicy::Worker);
    if started == Started::Inline {
        make_here(p);
    }
    started
}

/// Publish the waiter before workers can claim or release the requested pipeline.
fn ask_and_wait(p: &Arc<Pending>, left: Duration, policy: ClaimPolicy) {
    let waiting = TitleWaiting::enter(p);
    match start_or_claim(p, policy) {
        Started::Made => drop(waiting),
        Started::Inline => {
            drop(waiting);
            make_here(p);
        }
        Started::Worker => {
            until_made(p, left);
            drop(waiting);
        }
    }
}

fn wait(p: &Arc<Pending>, frame: u64) {
    let _zone = vesuvite_tracy::zone!("pipeline: wait in the frame's budget");
    // Frame number and budget spent or currently reserved by a waiter.
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    let ran = run_with_frame_budget(&SPENT, WAIT_BUDGET, frame, |left| {
        ask_and_wait(p, left, ClaimPolicy::PreferIdle)
    });
    // Out of budget, the ask still goes to a worker.
    if !ran {
        hand_to_worker(p);
    }
}

/// Waits up to `budget` per title frame for a worker to finish `p`, never compiling inline on the title thread (but where there are no workers).
fn wait_budgeted(p: &Arc<Pending>, frame: u64, budget: Duration) {
    let _zone = vesuvite_tracy::zone!("pipeline: budgeted worker wait");
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    // The budget is reserved before the waiter is marked or a worker woken.
    let ran = run_with_frame_budget(&SPENT, budget, frame, |left| {
        ask_and_wait(p, left, ClaimPolicy::Worker)
    });
    if !ran {
        hand_to_worker(p);
    }
}

mod queue;
#[allow(unused_imports)]
use queue::*;

/// Wakes every worker, also those that find nothing to make.
pub(super) fn wake_all() {
    let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    AVAILABLE.notify_all();
}

mod workers;
#[allow(unused_imports)]
pub use workers::*;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod plans_tests;
#[cfg(all(test, target_os = "linux"))]
mod start_over_tests;

#[cfg(test)]
mod leave_out_tests {
    use super::parse_leave_out;

    #[test]
    fn parses_prefixed_and_unprefixed_hashes_case_insensitively() {
        let (hashes, invalid) = parse_leave_out(Some(
            " 0xC10E7D95D8266D2A, 0X43FC2AF1F70920F1, c10e7d95d8266d2a, ",
        ));
        assert_eq!(hashes, [
            "c10e7d95d8266d2a",
            "43fc2af1f70920f1",
        ]);
        assert!(invalid.is_empty());
    }

    #[test]
    fn reports_non_hash_tokens_and_ignores_empty_entries() {
        let (hashes, invalid) = parse_leave_out(Some(" , all,not-a-hash,0x,1234, "));
        assert!(hashes.is_empty());
        assert_eq!(invalid, ["all", "not-a-hash", "0x", "1234"]);
        assert_eq!(parse_leave_out(None), (Vec::new(), Vec::new()));
        assert_eq!(parse_leave_out(Some(" , ")), (Vec::new(), Vec::new()));
    }
}

#[cfg(test)]
mod prewarm_plan_tests {
    use std::cell::RefCell;
    use std::collections::HashSet;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, OnceLock};

    use super::super::blobs::{Probe, WIPE_SAMPLE};
    use super::{GraphicsState, Pending, Shader, defer_planned, plan_prewarm};

    fn shader(stage: &'static str, hash: &str) -> Arc<Shader> {
        Arc::new(Shader {
            stage,
            hash: hash.to_owned(),
            container: Default::default(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
            under: crate::pipeline::interface::tests::on_records(stage, &hash),
        })
    }

    fn gfx(n: usize) -> Arc<Pending> {
        let shaders = vec![shader("vertex", &format!("plan_vs_{n}")), shader("pixel", &format!("plan_ps_{n}"))];
        Arc::new(crate::pipeline::interface::tests::pending(shaders, Some(Box::new(GraphicsState::default()))))
    }

    fn keys(jobs: &[Arc<Pending>]) -> HashSet<String> {
        jobs.iter().map(|p| p.key().to_owned()).collect()
    }

    struct Corpus {
        drawn_trusted: Vec<Arc<Pending>>,
        undrawn_trusted: Vec<Arc<Pending>>,
        never_seen: Arc<Pending>,
        compute: Arc<Pending>,
        quad: Arc<Pending>,
    }

    impl Corpus {
        fn new(drawn: usize, undrawn: usize) -> Self {
            let base = gfx(9000);
            Corpus {
                drawn_trusted: (0..drawn).map(gfx).collect(),
                undrawn_trusted: (100..100 + undrawn).map(gfx).collect(),
                never_seen: gfx(5000),
                compute: Arc::new(crate::pipeline::interface::tests::pending(vec![shader("compute", "plan_cs")], None)),
                quad: Arc::new(Pending::quad_of(&base)),
            }
        }

        fn jobs(&self) -> Vec<Arc<Pending>> {
            let mut jobs = self.drawn_trusted.clone();
            jobs.extend(self.undrawn_trusted.iter().cloned());
            jobs.extend([self.never_seen.clone(), self.compute.clone(), self.quad.clone()]);
            jobs
        }

        fn drawn(&self) -> HashSet<String> {
            keys(&self.drawn_trusted)
        }

        fn trusted(&self) -> HashSet<String> {
            let mut t = keys(&self.drawn_trusted);
            t.extend(keys(&self.undrawn_trusted));
            t.extend([self.compute.key().to_owned(), self.quad.key().to_owned()]);
            t
        }
    }

    #[test]
    fn boot_warms_drawn_never_seen_compute_and_quad_and_defers_trusted_undrawn() {
        let c = Corpus::new(3, 4);
        let trusted = c.trusted();
        let probed = RefCell::new(Vec::new());
        let plan = plan_prewarm(c.jobs(), &c.drawn(), false, |k| trusted.contains(k), |p| {
            probed.borrow_mut().push(p.key().to_owned());
            Some(Probe::Hit(()))
        });
        assert_eq!(keys(&plan.deferred), keys(&c.undrawn_trusted));
        let mut warm = c.drawn();
        warm.extend([c.never_seen.key().to_owned(), c.compute.key().to_owned(), c.quad.key().to_owned()]);
        assert_eq!(keys(&plan.warm), warm);
        assert!(probed.borrow().iter().all(|k| c.drawn().contains(k)), "the sample is drawn-set keys");
        assert_eq!(probed.borrow().len(), 3);
        assert!(!plan.sample.wiped());
    }

    #[test]
    fn nothing_to_defer_probes_nothing() {
        let c = Corpus::new(2, 0);
        let trusted = c.trusted();
        let plan = plan_prewarm(c.jobs(), &c.drawn(), false, |k| trusted.contains(k), |_| panic!("no probe without a deferral"));
        assert!(plan.deferred.is_empty());
        assert_eq!(plan.warm.len(), c.jobs().len());
    }

    #[test]
    fn a_wiped_sample_escalates_to_a_full_warm() {
        let c = Corpus::new(40, 5);
        let trusted = c.trusted();
        let probes = RefCell::new(0usize);
        let plan = plan_prewarm(c.jobs(), &c.drawn(), false, |k| trusted.contains(k), |_| {
            *probes.borrow_mut() += 1;
            Some(if *probes.borrow() % 4 == 0 { Probe::Hit(()) } else { Probe::Miss })
        });
        assert_eq!(*probes.borrow(), WIPE_SAMPLE, "the sample is bounded");
        assert!(plan.sample.wiped());
        assert!(plan.deferred.is_empty());
        assert_eq!(keys(&plan.warm), keys(&c.jobs()));
        let warm = defer_planned(plan);
        assert_eq!(warm.len(), c.jobs().len());
        assert!(c.undrawn_trusted.iter().all(|p| !p.warmed.load(Ordering::Relaxed)));
    }

    #[test]
    fn mostly_hits_keep_the_deferral_and_unsupported_stops_the_sample() {
        let c = Corpus::new(20, 3);
        let trusted = c.trusted();
        let probes = RefCell::new(0usize);
        let plan = plan_prewarm(c.jobs(), &c.drawn(), false, |k| trusted.contains(k), |_| {
            *probes.borrow_mut() += 1;
            Some(if *probes.borrow() % 3 == 0 { Probe::Miss } else { Probe::Hit(()) })
        });
        assert!(!plan.sample.wiped());
        assert_eq!(plan.deferred.len(), 3);
        let probes = RefCell::new(0usize);
        let plan = plan_prewarm(c.jobs(), &c.drawn(), false, |k| trusted.contains(k), |_| {
            *probes.borrow_mut() += 1;
            Some(Probe::Unsupported)
        });
        assert_eq!(*probes.borrow(), 1);
        assert_eq!(plan.sample.unsupported, 1);
        assert_eq!(plan.deferred.len(), 3, "a device that cannot probe still defers");
    }

    #[test]
    fn with_no_drawn_trusted_keys_the_sample_is_taken_from_the_deferred() {
        let c = Corpus::new(0, 6);
        let trusted = c.trusted();
        let probed = RefCell::new(HashSet::new());
        let plan = plan_prewarm(c.jobs(), &c.drawn(), false, |k| trusted.contains(k), |p| {
            probed.borrow_mut().insert(p.key().to_owned());
            None
        });
        assert_eq!(*probed.borrow(), keys(&c.undrawn_trusted));
        assert_eq!(plan.sample, Default::default(), "resident stages say nothing of the driver's cache");
        assert_eq!(plan.deferred.len(), 6);
    }

    #[test]
    fn deferred_jobs_wait_for_their_first_draw_and_an_asked_one_is_warmed() {
        let c = Corpus::new(1, 2);
        let trusted = c.trusted();
        let plan = plan_prewarm(c.jobs(), &c.drawn(), false, |k| trusted.contains(k), |_| Some(Probe::Hit(())));
        c.undrawn_trusted[1].asked.store(7, Ordering::Relaxed);
        let warm = keys(&defer_planned(plan));
        assert!(c.undrawn_trusted[0].warmed.load(Ordering::Relaxed));
        assert!(!warm.contains(c.undrawn_trusted[0].key()));
        assert!(!c.undrawn_trusted[1].warmed.load(Ordering::Relaxed));
        assert!(warm.contains(c.undrawn_trusted[1].key()));
    }

    #[test]
    fn a_warm_boot_queues_only_the_drawn_never_seen_compute_and_quad_however_many_are_listed() {
        let c = Corpus::new(5, 2000);
        let trusted = c.trusted();
        let plan = plan_prewarm(c.jobs(), &c.drawn(), false, |k| trusted.contains(k), |_| Some(Probe::Hit(())));
        assert_eq!(plan.deferred.len(), 2000);
        let warm = defer_planned(plan);
        let mut expected = c.drawn();
        expected.extend([c.never_seen.key().to_owned(), c.compute.key().to_owned(), c.quad.key().to_owned()]);
        assert_eq!(keys(&warm), expected);
        assert_eq!(warm.len(), 8);
        assert!(c.undrawn_trusted.iter().all(|p| p.warmed.load(Ordering::Relaxed)));
    }

    #[test]
    fn a_quad_variant_of_a_deferred_base_is_still_warmed() {
        let base = gfx(8000);
        let quad = Arc::new(Pending::quad_of(&base));
        let trusted: HashSet<String> = [base.key().to_owned(), quad.key().to_owned()].into();
        let plan = plan_prewarm(vec![base.clone(), quad.clone()], &HashSet::new(), false, |k| trusted.contains(k), |_| Some(Probe::Hit(())));
        assert_eq!(keys(&plan.deferred), keys(std::slice::from_ref(&base)));
        assert_eq!(keys(&plan.warm), keys(std::slice::from_ref(&quad)));
    }

    #[test]
    fn binary_store_trusted_keys_recognizes_single_stage_aliases() {
        use vesuvite_gpu_abi::identity::CacheModeSet;
        use super::super::host::sidecar::{self, FragRequestKey, PreRastRequestKey};
        let caps = super::super::host::active_device_caps();
        let p = gfx(8001);
        let q = gfx(8002);
        let pre_p = PreRastRequestKey::of(&p.shaders, p.graphics.as_deref().unwrap(), &caps).unwrap();
        let frag_p = FragRequestKey::of(&p.shaders, p.graphics.as_deref().unwrap(), false).unwrap();
        let pre_alias = sidecar::pre_stage_alias(&pre_p, CacheModeSet::EMPTY);
        let frag_alias = sidecar::frag_stage_alias(&frag_p, CacheModeSet::EMPTY);
        let ps_alias = sidecar::frag_ps_alias(frag_p.ps_hash.as_deref(), CacheModeSet::EMPTY);

        let pre_meta = sidecar::PreRastStageSidecar { mesh: false, rects: false, pre_rast_id: [7; 32] };
        let frag_meta = sidecar::FragStageSidecar { has_ps: true, quad_stage: false, frag_id: [9; 32] };
        let pre_sc = sidecar::encode_pre_rast_stage_sidecar_bound(&pre_alias, &pre_meta, &pre_alias);
        let frag_sc = sidecar::encode_frag_stage_sidecar_bound(&frag_alias, &frag_meta, &frag_alias);
        let with_stage_sidecars = |aliases: [[u8; 32]; 2]| {
            let mut ops = StoredAliases::of(aliases);
            ops.sidecars.insert(pre_alias, pre_sc.clone());
            ops.sidecars.insert(frag_alias, frag_sc.clone());
            ops
        };

        let ps_only = with_stage_sidecars([pre_alias, ps_alias]);
        let trusted_ps_only = super::binary_store_trusted_keys(&[p.clone(), q.clone()], CacheModeSet::EMPTY, &ps_only);
        assert!(!trusted_ps_only.contains(p.key()), "bare frag_ps_alias must not satisfy stage trust");

        let legacy = StoredAliases::of([pre_alias, frag_alias]);
        let trusted_legacy = super::binary_store_trusted_keys(&[p.clone(), q.clone()], CacheModeSet::EMPTY, &legacy);
        assert!(!trusted_legacy.contains(p.key()), "legacy empty stage sidecars are rebuilt, never trusted");

        let mut unbound = StoredAliases::of([pre_alias, frag_alias]);
        unbound.sidecars.insert(pre_alias, sidecar::encode_pre_rast_stage_sidecar(&pre_meta));
        unbound.sidecars.insert(frag_alias, sidecar::encode_frag_stage_sidecar(&frag_meta));
        let trusted_unbound = super::binary_store_trusted_keys(&[p.clone(), q.clone()], CacheModeSet::EMPTY, &unbound);
        assert!(!trusted_unbound.contains(p.key()), "unbound v1 stage sidecars are rebuilt, never trusted");

        let mut gs_less = with_stage_sidecars([pre_alias, frag_alias]);
        gs_less.sidecars.insert(
            pre_alias,
            sidecar::encode_pre_rast_stage_sidecar_bound(&pre_alias, &sidecar::PreRastStageSidecar { mesh: true, ..pre_meta }, &pre_alias),
        );
        let trusted_wrong_stage = super::binary_store_trusted_keys(&[p.clone(), q.clone()], CacheModeSet::EMPTY, &gs_less);
        assert!(!trusted_wrong_stage.contains(p.key()), "a pre-raster sidecar realizing another stage is never trusted");

        let stored = with_stage_sidecars([pre_alias, frag_alias]);
        let trusted = super::binary_store_trusted_keys(&[p.clone(), q.clone()], CacheModeSet::EMPTY, &stored);
        assert!(trusted.contains(p.key()));
        assert!(!trusted.contains(q.key()));
    }

    #[test]
    fn binary_store_trusted_keys_needs_the_monolithic_alias_to_realize_the_exact_stage_identity() {
        use vesuvite_gpu_abi::identity::CacheModeSet;
        use super::super::host::sidecar::{self, AliasKind, ExpectedStageIdentity};
        let p = gfx(8003);
        let g = p.graphics.as_deref().unwrap();
        let alias = sidecar::alias_of_pending(p.key(), &p.shaders, Some(g), false, CacheModeSet::EMPTY);
        let want = ExpectedStageIdentity::graphics(AliasKind::Monolithic, &p.shaders, g, false);
        let realizing = |samples: u32| {
            let meta = sidecar::from_graphics_stages(
                AliasKind::Monolithic,
                want.mesh,
                &crate::pipeline::interface::tests::records_schema(),
                want.has_ps.then_some(&crate::pipeline::interface::tests::records_schema()),
                want.slots,
                samples,
                want.sample_mask,
                want.rects,
                want.quad_stage,
                vec![alias],
            );
            sidecar::encode_bound(&alias, &meta, &[alias])
        };
        let trusted = |sc: Option<Vec<u8>>| {
            let mut ops = StoredAliases::of([alias]);
            ops.sidecars.extend(sc.map(|sc| (alias, sc)));
            super::binary_store_trusted_keys(std::slice::from_ref(&p), CacheModeSet::EMPTY, &ops).contains(p.key())
        };
        assert!(!trusted(None), "a bare alias without its sidecar is not trusted");
        assert!(!trusted(Some(realizing(want.samples + 3))), "a sidecar realizing other sample counts is not trusted");
        assert!(trusted(Some(realizing(want.samples))));
    }

    /// Aliases bound with one key each, and the sidecars bound with them (stage aliases have none).
    struct StoredAliases {
        aliases: HashSet<[u8; 32]>,
        sidecars: std::collections::HashMap<[u8; 32], Vec<u8>>,
    }

    impl StoredAliases {
        fn of(aliases: impl IntoIterator<Item = [u8; 32]>) -> Self {
            Self { aliases: aliases.into_iter().collect(), sidecars: Default::default() }
        }
    }

    impl super::StagePrecompileOps for StoredAliases {
        fn binary_active(&self) -> bool {
            true
        }

        fn has_alias(&self, alias: &[u8; 32]) -> bool {
            self.aliases.contains(alias)
        }

        fn alias_keys(&self, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
            self.aliases.contains(alias).then(|| vec![*alias])
        }

        fn get_sidecar(&self, alias: &[u8; 32]) -> Option<Vec<u8>> {
            self.sidecars.get(alias).cloned()
        }

        fn bind_keys(&self, _: &[u8; 32], _: &[[u8; 32]], _: &[u8]) {}

        fn precompile_compute(&self, _: &[Arc<Shader>], _: &str) -> Option<vesuvite_gpu_abi::PrecompileResult> {
            None
        }

        fn precompile_pre_rast(&self, _: &[Arc<Shader>], _: &GraphicsState, _: &[u8; 32]) -> Option<vesuvite_gpu_abi::PrecompileResult> {
            None
        }

        fn precompile_frag(&self, _: &[Arc<Shader>], _: &GraphicsState, _: &[&[u8; 32]]) -> Option<vesuvite_gpu_abi::PrecompileResult> {
            None
        }
    }

    #[test]
    fn full_corpus_plan_and_ledger_complete_after_sharded_prewarm_and_on_cold_fallback() {
        use vesuvite_gpu_abi::identity::CacheModeSet;
        use vesuvite_gpu_abi::{DeviceCapabilities, PipelineId, PrecompileOutcome, PrecompileResult};
        use std::sync::Mutex;
        use super::super::host::sidecar::{self, FragRequestKey, PreRastRequestKey};
        use super::{
            GplPrewarmScope, HostPipeline, LiveMakeBackend, LivePrewarmOps, MakeResidency,
            PrewarmLedger, StagePrecompileOps, order_listed_with_policy, register_listed_selected_in,
        };

        struct GplStoreMock {
            caps: DeviceCapabilities,
            aliases: Mutex<std::collections::HashMap<[u8; 32], Vec<[u8; 32]>>>,
            sidecars: Mutex<std::collections::HashMap<[u8; 32], Vec<u8>>>,
        }

        impl GplStoreMock {
            fn new() -> Self {
                Self {
                    caps: DeviceCapabilities { graphics_pipeline_library: true, ..Default::default() },
                    aliases: Mutex::new(Default::default()),
                    sidecars: Mutex::new(Default::default()),
                }
            }

            fn seed_stage_aliases(&self, job: &Pending) {
                let g = job.graphics.as_deref().expect("graphics state");
                let pre_key = PreRastRequestKey::of(&job.shaders, g, &self.caps).expect("pre key");
                let pre_alias = sidecar::pre_stage_alias(&pre_key, CacheModeSet::EMPTY);
                let pre_meta = sidecar::PreRastStageSidecar { mesh: false, rects: false, pre_rast_id: [0x11; 32] };
                let pre_sc = sidecar::encode_pre_rast_stage_sidecar_bound(&pre_alias, &pre_meta, &pre_alias);
                self.aliases.lock().unwrap().insert(pre_alias, vec![pre_alias]);
                self.sidecars.lock().unwrap().insert(pre_alias, pre_sc);

                let frag_key = FragRequestKey::of(&job.shaders, g, false).expect("frag key");
                let frag_alias = sidecar::frag_stage_alias(&frag_key, CacheModeSet::EMPTY);
                let frag_meta = sidecar::FragStageSidecar { has_ps: true, quad_stage: false, frag_id: [0x22; 32] };
                let frag_sc = sidecar::encode_frag_stage_sidecar_bound(&frag_alias, &frag_meta, &frag_alias);
                self.aliases.lock().unwrap().insert(frag_alias, vec![frag_alias]);
                self.sidecars.lock().unwrap().insert(frag_alias, frag_sc);

                let (ps_hash, entry) = sidecar::frag_coverage_entry_of(&job.shaders, g).expect("frag coverage");
                let ps_alias = sidecar::frag_ps_alias(ps_hash.as_deref(), CacheModeSet::EMPTY);
                let cov = sidecar::frag_ps_coverage_sidecar(ps_hash.as_deref(), vec![entry]);
                self.aliases.lock().unwrap().insert(ps_alias, vec![frag_alias]);
                self.sidecars.lock().unwrap().insert(ps_alias, cov.to_vec());
            }
        }

        impl StagePrecompileOps for GplStoreMock {
            fn binary_active(&self) -> bool {
                true
            }
            fn has_alias(&self, alias: &[u8; 32]) -> bool {
                self.aliases.lock().unwrap().contains_key(alias)
            }
            fn alias_keys(&self, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
                self.aliases.lock().unwrap().get(alias).cloned()
            }
            fn get_sidecar(&self, alias: &[u8; 32]) -> Option<Vec<u8>> {
                self.sidecars.lock().unwrap().get(alias).cloned()
            }
            fn bind_keys(&self, alias: &[u8; 32], keys: &[[u8; 32]], sidecar: &[u8]) {
                self.aliases.lock().unwrap().insert(*alias, keys.to_vec());
                self.sidecars.lock().unwrap().insert(*alias, sidecar.to_vec());
            }
            fn precompile_compute(&self, _: &[Arc<Shader>], _: &str) -> Option<PrecompileResult> {
                None
            }
            fn precompile_pre_rast(&self, _: &[Arc<Shader>], _: &GraphicsState, alias: &[u8; 32]) -> Option<PrecompileResult> {
                let meta = sidecar::PreRastStageSidecar { mesh: false, rects: false, pre_rast_id: [0x11; 32] };
                let sc = sidecar::encode_pre_rast_stage_sidecar_bound(alias, &meta, alias);
                self.aliases.lock().unwrap().insert(*alias, vec![*alias]);
                self.sidecars.lock().unwrap().insert(*alias, sc);
                Some(PrecompileResult { outcome: PrecompileOutcome::Compiled, binary_key: Some(*alias), alias_bound: true })
            }
            fn precompile_frag(&self, _: &[Arc<Shader>], _: &GraphicsState, aliases: &[&[u8; 32]]) -> Option<PrecompileResult> {
                let first = *aliases[0];
                let meta = sidecar::FragStageSidecar { has_ps: true, quad_stage: false, frag_id: [0x22; 32] };
                let sc = sidecar::encode_frag_stage_sidecar_bound(&first, &meta, &first);
                self.aliases.lock().unwrap().insert(first, vec![first]);
                self.sidecars.lock().unwrap().insert(first, sc);
                Some(PrecompileResult { outcome: PrecompileOutcome::Compiled, binary_key: Some(first), alias_bound: true })
            }
        }

        impl LivePrewarmOps for GplStoreMock {
            fn caps(&self) -> DeviceCapabilities {
                self.caps
            }
            fn key_warmed(&self, _: &str) -> bool {
                false
            }
            fn probe_driver_cache(&self, _: &Pending) -> Option<super::super::blobs::Probe<()>> {
                None
            }
        }

        struct FakeRetainMaker<'a> {
            ops: &'a GplStoreMock,
            drawn: &'a HashSet<String>,
        }

        impl LiveMakeBackend for FakeRetainMaker<'_> {
            fn run_stage(&self, p: &Pending) -> Option<bool> {
                assert_eq!(super::super::make::PrepareCodeHold::active(), p.is_stage_prewarm(), "only a stage job keeps no code");
                p.run_stage_prewarm_outcome(self.ops)
            }
            fn build(&self, shaders: &[Arc<Shader>], graphics: Option<&Arc<GraphicsState>>, quad: bool, key: &str) -> Option<HostPipeline> {
                Some(HostPipeline {
                    compute: shaders.len() == 1 && shaders[0].stage == "compute",
                    mesh: false,
                    id: PipelineId::from_raw(1).expect("non-zero pipeline id"),
                    layout: crate::pipeline::interface::tests::a_layout(true),
                    stages: Vec::new(),
                    slots: 0,
                    inputs: Vec::new(),
                    rects: false,
                    name: key.to_owned(),
                    state: String::new(),
                    samples: 1,
                    sample_mask: u32::MAX,
                    quad_stage: quad,
                    graphics: graphics.cloned(),
                    card_name: OnceLock::new(),
                    of_binds: Default::default(),
                })
            }
            fn warm_graphics(
                &self,
                _: &[Arc<Shader>],
                _: Option<&GraphicsState>,
                _: bool,
                _: bool,
                _: &str,
            ) -> super::super::host::WarmOutcome {
                super::super::host::WarmOutcome::Warmed(None)
            }
            fn keep_resident(&self, p: &Pending) -> MakeResidency {
                MakeResidency {
                    keep_drawn: !p.computes() && self.drawn.contains(p.key()),
                    keep_quad: !p.computes() && p.base.is_some(),
                    keep_graphics: false,
                }
            }
            fn pipeline_binary_active(&self) -> bool {
                self.ops.binary_active()
            }
        }

        let cs = Arc::new(crate::pipeline::interface::tests::pending(vec![shader("compute", "w9_cs_01")], None));
        let drawn_gfx = gfx(9101);
        let undrawn_gfx = gfx(9102);
        let drawn: HashSet<String> = [drawn_gfx.key().to_owned()].into();

        // Warm BinaryStore post-sharded merge: 0 stage jobs queued, only retained executables settle the FullCorpus ledger.
        let warm_ops = GplStoreMock::new();
        warm_ops.seed_stage_aliases(&drawn_gfx);
        warm_ops.seed_stage_aliases(&undrawn_gfx);
        let warm_order = order_listed_with_policy(
            vec![cs.clone(), drawn_gfx.clone(), undrawn_gfx.clone()],
            &drawn,
            GplPrewarmScope::FullCorpus,
            true,
            &warm_ops,
            Vec::new(),
        );
        assert_eq!(warm_order.unique_stage_jobs, 0);
        assert!(warm_order.work.deferred.is_empty());
        assert_eq!(warm_order.work.blocking.len(), 2);

        let warm_ledger = Mutex::new(PrewarmLedger::new());
        register_listed_selected_in(&warm_order.work.blocking, warm_order.reconciliation_defects, &warm_ledger);
        let warm_maker = FakeRetainMaker { ops: &warm_ops, drawn: &drawn };
        for job in &warm_order.work.blocking {
            job.make_with(&warm_maker, &warm_ledger);
        }
        warm_ledger.lock().unwrap().mark_enumeration_complete();
        let warm_summary = warm_ledger.lock().unwrap().summary();
        assert!(warm_summary.complete, "warm FullCorpus ledger must complete: {warm_summary:?}");
        assert_eq!(warm_summary.selected, 2);
        assert_eq!(warm_summary.ready, 2);
        assert_eq!(warm_summary.failed, 0);

        // Cold fallback (e.g. read-only contention or VSV_RUN_SHARDED_PREWARM=0): in-process make.rs compiles stage jobs + executables and completes the FullCorpus ledger.
        let cs_cold = Arc::new(crate::pipeline::interface::tests::pending(vec![shader("compute", "w9_cs_02")], None));
        let drawn_cold = gfx(9103);
        let undrawn_cold = gfx(9104);
        let drawn_cold_set: HashSet<String> = [drawn_cold.key().to_owned()].into();
        let cold_ops = GplStoreMock::new();
        let cold_order = order_listed_with_policy(
            vec![cs_cold, drawn_cold, undrawn_cold],
            &drawn_cold_set,
            GplPrewarmScope::FullCorpus,
            true,
            &cold_ops,
            Vec::new(),
        );
        assert_eq!(cold_order.unique_stage_jobs, 4);
        assert_eq!(cold_order.work.blocking.len(), 6);

        let cold_ledger = Mutex::new(PrewarmLedger::new());
        register_listed_selected_in(&cold_order.work.blocking, cold_order.reconciliation_defects, &cold_ledger);
        let cold_maker = FakeRetainMaker { ops: &cold_ops, drawn: &drawn_cold_set };
        for job in &cold_order.work.blocking {
            job.make_with(&cold_maker, &cold_ledger);
        }
        cold_ledger.lock().unwrap().mark_enumeration_complete();
        let cold_summary = cold_ledger.lock().unwrap().summary();
        assert!(cold_summary.complete, "cold fallback FullCorpus ledger must complete: {cold_summary:?}");
        assert_eq!(cold_summary.selected, 6);
        assert_eq!(cold_summary.ready, 6);
        assert_eq!(cold_summary.stage_ready, 4);
        assert_eq!(cold_summary.retained_ready + cold_summary.warm_only_ready, 2);
        assert_eq!(cold_summary.failed, 0);
    }
}

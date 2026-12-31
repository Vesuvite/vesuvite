#[allow(unused_imports)]
use super::*;
use super::notices::{Notices, Which, notice_panel};

/// Guarantees the listed-prewarm completion signal runs even if the listing thread panics.
struct ListedCompletionGuard<F: FnOnce()> {
    on_complete: Option<F>,
}

impl<F: FnOnce()> ListedCompletionGuard<F> {
    fn new(on_complete: F) -> Self {
        Self { on_complete: Some(on_complete) }
    }

    fn finish(mut self) {
        if let Some(f) = self.on_complete.take() {
            f();
        }
    }
}

impl<F: FnOnce()> Drop for ListedCompletionGuard<F> {
    fn drop(&mut self) {
        if let Some(f) = self.on_complete.take() {
            tracing::error!("pipelines: listed prewarm thread panicked before completing; releasing hold gate");
            f();
        }
    }
}

/// Keeps background graphics behind [`Queue::hot_gate_open`] from [`listed`] until the listing queued its blocking stage libraries, ended or unwound.
struct ListingStageGate;

impl ListingStageGate {
    fn close() -> Self {
        set_listing_stages_pending(true);
        Self
    }
}

impl Drop for ListingStageGate {
    fn drop(&mut self) {
        set_listing_stages_pending(false);
    }
}

/// Sets [`Queue::listing_stages_pending`] under [`QUEUE`], waking the makers when that opened the hot graphics gate.
fn set_listing_stages_pending(pending: bool) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if queue.set_listing_stages_pending(pending) {
        AVAILABLE.notify_all();
    }
}

/// Queues pipelines listed from earlier runs on a background thread (including previously drawn quad mask variants) and starts [`progress`]; on a GPL device the hot graphics gate closes before the title's first creation is queued.
pub(super) fn listed() {
    LISTED_WARM_EMPTY.store(false, Ordering::Release);
    HOLD.store(true, Ordering::Release);
    let hold_started = Instant::now();
    let stage_gate = HostStagePrecompileOps.caps().graphics_pipeline_library.then(ListingStageGate::close);
    let spawned = std::thread::Builder::new().name("vesuvite-pipelines-listed".into()).spawn(move || {
        let _stage_gate = stage_gate;
        let listed_guard = ListedCompletionGuard::new(listed_queued);
        let began = Instant::now();
        queue_listed_reconciled(load_reconciled_listed_batch(), began, || listed_guard.finish());
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread to queue the listed ones");
        listed_queued();
    }
    progress(hold_started);
}

/// [`queue_listed_reconciled`] of an unreconciled batch, with the drawn census of the cache folder.
#[cfg(test)]
pub(super) fn queue_listed(batch: ListedBatch, began: Instant, finish: impl FnOnce()) {
    let reconciled = ReconciledListedBatch {
        jobs: batch.jobs,
        listed: (batch.listed + batch.without_shader) as usize,
        variants: batch.variants as usize,
        without_shader: batch.without_shader as usize,
        defects: Vec::new(),
        catalog_digest: [0; 32],
        drawn: super::super::created::drawn(),
        quads: HashSet::new(),
    };
    queue_listed_reconciled(reconciled, began, finish);
}

/// Plans a reconciled catalog, engages the readiness ledger with every blocking key and its defects before queueing, and ends enumeration once blocking and deferred work are queued.
pub(super) fn queue_listed_reconciled(batch: ReconciledListedBatch, began: Instant, finish: impl FnOnce()) {
    let ReconciledListedBatch { jobs, listed, variants, without_shader, defects, drawn, .. } = batch;
    let LiveListedOrder { work, unique_stage_jobs, reconciliation_defects } = order_listed_reconciled(jobs, &drawn, defects);
    register_listed_selected(&work.blocking, reconciliation_defects);
    let queued = queue_batch_with_hot(&work.blocking, &drawn);
    set_listing_stages_pending(false);
    finish();
    tracing::info!(
        listed,
        warm = work.blocking.len(),
        queued,
        unique_stage_jobs,
        quad_mask_variants = variants,
        without_a_stored_shader = without_shader,
        catalog_defects = reconciliation_defects,
        ms = began.elapsed().as_millis() as u64,
        "pipelines: blocking catalog jobs queued"
    );
    queue_deferred_catalog(work.deferred);
    ledger_mark_enumeration_complete();
}

/// [`register_listed_selected_in`] on [`PREWARM_LEDGER`].
fn register_listed_selected(blocking: &[Arc<Pending>], reconciliation_defects: usize) {
    register_listed_selected_in(blocking, reconciliation_defects, &PREWARM_LEDGER);
}

/// Under one `ledger` lock: engages it with every listed blocking key not left to its first draw, then replays each outcome a making already published ([`Pending::settle_ledger_locked`]), so a release or build that ended before registration is never lost or withdrawn; a key left to its first draw is withdrawn.
pub(super) fn register_listed_selected_in(
    blocking: &[Arc<Pending>],
    reconciliation_defects: usize,
    ledger: &Mutex<PrewarmLedger>,
) {
    let (tracked, deferred): (Vec<&Arc<Pending>>, Vec<&Arc<Pending>>) =
        blocking.iter().filter(|p| listed_trackable(p)).partition(|p| !p.is_deferred_first_draw());
    {
        let mut l = ledger.lock().unwrap_or_else(|e| e.into_inner());
        l.register_with_obligation(tracked.iter().map(|p| (p.ledger_key(), p.prewarm_obligation())), reconciliation_defects);
        for p in deferred {
            l.withdraw(&p.ledger_key());
        }
        for p in tracked {
            p.ledger_outcome().apply(&mut l, &p.ledger_key());
        }
    }
    wake_done();
}

/// An unreconciled listing: what tests and offline helpers resolve from a raw shader store.
#[cfg(test)]
pub(crate) struct ListedBatch {
    pub(crate) jobs: Vec<Arc<Pending>>,
    pub(crate) listed: u64,
    pub(crate) variants: u64,
    pub(crate) without_shader: u64,
}

#[cfg(test)]
pub(crate) fn collect_listed_jobs(
    shader_bytes: &[u8],
    with_variant: &HashSet<String>,
    visit: impl FnOnce(&mut dyn FnMut(&[(&'static str, String)], Option<Box<GraphicsState>>)),
) -> ListedBatch {
    let mut stored = super::super::created::ListedShaders::new(shader_bytes);
    let mut jobs: Vec<Arc<Pending>> = Vec::new();
    let [mut listed_ok, mut variants, mut without_shader] = [0u64; 3];
    let mut on_entry = |entry_shaders: &[(&'static str, String)], graphics: Option<Box<GraphicsState>>| {
        let shaders: Option<Vec<Arc<Shader>>> = entry_shaders
            .iter()
            .map(|(stage, hash)| stored.resolve(stage, hash))
            .collect();
        let Some(shaders) = shaders else {
            without_shader += 1;
            return;
        };
        let p = shared(Pending::new(shaders, graphics));
        listed_ok += 1;
        if has_quad_variant(&p, with_variant) {
            let q = shared(Pending::quad_of(&p));
            jobs.push(p);
            jobs.push(q);
            variants += 1;
        } else {
            jobs.push(p);
        }
    };
    visit(&mut on_entry);
    ListedBatch { jobs, listed: listed_ok, variants, without_shader }
}

/// The listed jobs of one frozen catalog snapshot with every input record accounted for before any is dropped.
pub(crate) struct ReconciledListedBatch {
    /// One job per unique resolved key, each followed by its quad mask variant when one was requested and buildable.
    pub(crate) jobs: Vec<Arc<Pending>>,
    /// Raw catalog records, duplicates and unresolved ones included.
    pub(crate) listed: usize,
    pub(crate) variants: usize,
    /// Unique records with at least one shader missing from the store.
    pub(crate) without_shader: usize,
    pub(crate) defects: Vec<super::super::created::CatalogDefect>,
    pub(crate) catalog_digest: [u8; 32],
    pub(crate) drawn: HashSet<String>,
    pub(crate) quads: HashSet<String>,
}

/// Maps every snapshot ordinal to a job, a duplicate or a defect, and every quad request to a variant or a defect.
pub(crate) fn collect_listed_batch_reconciled(
    snapshot: &super::super::created::CatalogSnapshot,
    shaders_bytes: &[u8],
    mut with_variant: impl FnMut(&str) -> bool,
) -> ReconciledListedBatch {
    use super::super::created::{CatalogDefect, ListedShaders};
    let mut defects = snapshot.defects.clone();
    let (mut stored, shaders_valid) = ListedShaders::scan_strict(shaders_bytes);
    let torn = CatalogDefect::TruncatedShaders { valid_bytes: shaders_valid, file_bytes: shaders_bytes.len() as u64 };
    if shaders_valid < shaders_bytes.len() as u64 && !defects.contains(&torn) {
        defects.push(torn);
    }
    let mut seen: HashSet<String> = HashSet::with_capacity(snapshot.entries.len());
    let mut realized_quads: HashSet<String> = HashSet::new();
    let mut unbuildable_quads: HashSet<String> = HashSet::new();
    let mut jobs: Vec<Arc<Pending>> = Vec::with_capacity(snapshot.entries.len());
    let [mut variants, mut without_shader] = [0usize; 2];
    for entry in &snapshot.entries {
        let listed = &entry.listed;
        let graphics = listed.graphics();
        let key = key_of(listed.shaders.iter().map(|(stage, hash)| (*stage, hash.as_str())), graphics.as_deref());
        if !seen.insert(key.clone()) {
            defects.push(CatalogDefect::DuplicateEntry { ordinal: entry.ordinal, key });
            continue;
        }
        let mut shaders = Vec::with_capacity(listed.shaders.len());
        for (stage, hash) in &listed.shaders {
            match stored.resolve(stage, hash) {
                Some(shader) => shaders.push(shader),
                None => defects.push(CatalogDefect::UnresolvedShader {
                    ordinal: entry.ordinal,
                    key: key.clone(),
                    stage,
                    hash: hash.clone(),
                }),
            }
        }
        let quad_asked = snapshot.quads.contains(&key);
        if shaders.len() != listed.shaders.len() {
            without_shader += 1;
            if quad_asked {
                unbuildable_quads.insert(key);
            }
            continue;
        }
        let p = shared(Pending::new(shaders, graphics));
        if quad_asked && has_quad_variant(&p, &snapshot.quads) && with_variant(&key) {
            let q = shared(Pending::quad_of(&p));
            jobs.push(p);
            jobs.push(q);
            variants += 1;
            realized_quads.insert(key);
        } else {
            if quad_asked {
                unbuildable_quads.insert(key);
            }
            jobs.push(p);
        }
    }
    let mut unrealized: Vec<&String> = snapshot.quads.iter().filter(|key| !realized_quads.contains(*key)).collect();
    unrealized.sort_unstable();
    defects.extend(unrealized.into_iter().map(|key| {
        if unbuildable_quads.contains(key) {
            CatalogDefect::UnbuildableQuadVariant { key: key.clone() }
        } else {
            CatalogDefect::UnmatchedQuadRequest { key: key.clone() }
        }
    }));
    ReconciledListedBatch {
        jobs,
        listed: snapshot.entries.len(),
        variants,
        without_shader,
        defects,
        catalog_digest: snapshot.digest,
        drawn: snapshot.drawn.clone(),
        quads: snapshot.quads.clone(),
    }
}

/// Freezes the cache folder's catalog inputs once and reconciles them ([`collect_listed_batch_reconciled`]).
pub(crate) fn load_reconciled_listed_batch() -> ReconciledListedBatch {
    let (snapshot, shaders) = super::super::created::load_catalog_snapshot();
    collect_listed_batch_reconciled(&snapshot, &shaders, |_| true)
}

thread_local! {
    static PREPARING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) struct PrepareCodeHold {
    _code: CodeHold,
    previous: bool,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl PrepareCodeHold {
    pub(crate) fn begin() -> Self {
        Self { _code: CodeHold::begin(), previous: PREPARING.replace(true), _thread: std::marker::PhantomData }
    }

    pub(crate) fn active() -> bool {
        PREPARING.get()
    }
}

impl Drop for PrepareCodeHold {
    fn drop(&mut self) {
        PREPARING.set(self.previous);
    }
}

#[test]
fn prepare_scope_survives_nested_unwind_and_restores_normal_memoization() {
    assert!(!PrepareCodeHold::active());
    let outer = PrepareCodeHold::begin();
    let result = std::panic::catch_unwind(|| {
        let _inner = PrepareCodeHold::begin();
        panic!("failed compile");
    });
    assert!(result.is_err());
    assert!(PrepareCodeHold::active());
    drop(outer);
    assert!(!PrepareCodeHold::active());
}

impl Pending {
    pub(crate) fn shaders(&self) -> &[Arc<Shader>] {
        &self.shaders
    }

    pub(crate) fn is_compute(&self) -> bool {
        self.computes()
    }

    pub(crate) fn is_quad(&self) -> bool {
        self.base.is_some()
    }

    pub(crate) fn base_key(&self) -> Option<&str> {
        self.base.as_deref().map(Pending::key)
    }

    pub(crate) fn effective_graphics(&self) -> Option<&GraphicsState> {
        match &self.base {
            None => self.graphics.as_deref(),
            Some(base) => base.graphics.as_deref(),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn effective_graphics_arc(&self) -> Option<&Arc<GraphicsState>> {
        match &self.base {
            None => self.graphics.as_ref(),
            Some(base) => base.graphics.as_ref(),
        }
    }

    pub(crate) fn is_left_out(&self) -> bool {
        left_out(&self.shaders).is_some()
    }
}

/// Whether a draw of an earlier run asked for the quad mask variant of `p` ([`created::quads`](super::super::created::quads)).
pub(crate) fn has_quad_variant(p: &Pending, variants: &std::collections::HashSet<String>) -> bool {
    p.graphics.is_some() && p.base.is_none() && variants.contains(p.key())
}

/// Whether [`listed`] has queued all it had.
pub(super) static LISTED_QUEUED: AtomicBool = AtomicBool::new(false);

pub(super) static LISTED_WARM_EMPTY: AtomicBool = AtomicBool::new(false);

pub(super) fn mark_listed_warm_empty() {
    LISTED_WARM_EMPTY.store(true, Ordering::Release);
}

fn listed_queued() {
    LISTED_QUEUED.store(true, Ordering::Release);
    wake_done();
}

/// Wakes every [`DONE`] waiter after a change it waits on was stored; never called while holding `QUEUE`.
pub(super) fn wake_done() {
    let (lock, done) = &DONE;
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    done.notify_all();
}

/// The words at the top of the screen changed (`crate::cardmem::moved`).
pub(crate) fn notice_changed() {
    wake_done();
}

/// Blocks on [`DONE`] until `is_waiting()` returns false; every state change is followed by [`wake_done`].
fn wait_until_none_waiting(is_waiting: impl Fn() -> bool) {
    let (lock, done) = &DONE;
    let held = lock.lock().unwrap_or_else(|e| e.into_inner());
    drop(done.wait_while(held, |_| is_waiting()).unwrap_or_else(|e| e.into_inner()));
}

/// What one attempt to end the hold did ([`try_close_hold_gated_in`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum HoldClose {
    Closed,
    /// Not holding, or the boot batch is not all made.
    Refused,
    /// The boot batch is made but an engaged ledger still has enumeration or selected keys outstanding.
    AwaitingLedger,
}

/// Closes `hold` atomically under `queue_lock` only if `boot` is empty, waking parked workers and progress off-lock.
pub(super) fn try_close_hold_in<Q>(
    queue_lock: &Mutex<Q>,
    available: &Condvar,
    hold: &AtomicBool,
    boot: &BootBatch,
    wake_progress: impl FnOnce(),
) -> bool {
    try_close_hold_gated_in(queue_lock, available, hold, boot, None, false, wake_progress) == HoldClose::Closed
}

/// [`try_close_startup_hold_in`] for a caller that knows the listing is queued.
#[allow(dead_code)]
pub(super) fn try_close_hold_gated_in<Q>(
    queue_lock: &Mutex<Q>,
    available: &Condvar,
    hold: &AtomicBool,
    boot: &BootBatch,
    ledger: Option<&Mutex<PrewarmLedger>>,
    timed_out: bool,
    wake_progress: impl FnOnce(),
) -> HoldClose {
    try_close_startup_hold_in(queue_lock, available, hold, boot, ledger, true, timed_out, wake_progress)
}

/// Closes `hold` once the listing is queued, `boot` is all made and an engaged `ledger` is settled; `timed_out` closes it regardless, failing whatever is outstanding in the ledger as timed out.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_close_startup_hold_in<Q>(
    queue_lock: &Mutex<Q>,
    available: &Condvar,
    hold: &AtomicBool,
    boot: &BootBatch,
    ledger: Option<&Mutex<PrewarmLedger>>,
    listed_done: bool,
    timed_out: bool,
    wake_progress: impl FnOnce(),
) -> HoldClose {
    {
        let _queue = queue_lock.lock().unwrap_or_else(|e| e.into_inner());
        if !hold.load(Ordering::Acquire) {
            return HoldClose::Refused;
        }
        let startup_outstanding = !listed_done || boot.left() > 0;
        if startup_outstanding && !timed_out {
            return HoldClose::Refused;
        }
        if let Some(ledger) = ledger {
            let mut ledger = ledger.lock().unwrap_or_else(|e| e.into_inner());
            if startup_outstanding || ledger.blocks_hold() {
                if !timed_out {
                    return HoldClose::AwaitingLedger;
                }
                ledger.mark_timed_out();
            }
        }
        hold.store(false, Ordering::Release);
        available.notify_all();
    }
    wake_progress();
    HoldClose::Closed
}

pub(super) fn try_close_hold() -> bool {
    close_hold(true, false) == HoldClose::Closed
}

fn close_hold(listed_done: bool, timed_out: bool) -> HoldClose {
    try_close_startup_hold_in(
        &QUEUE,
        &AVAILABLE,
        &HOLD,
        &BOOT,
        Some(&PREWARM_LEDGER),
        listed_done,
        timed_out,
        wake_done,
    )
}

/// How long an engaged ledger may keep the hold after the listing is queued and the boot batch is all made before its pending keys fail as timed out.
pub(super) const LEDGER_HOLD_TIMEOUT: Duration = Duration::from_secs(60);

/// The longest the startup hold stands from when it began, covering listing, the boot batch and the ledger; matches the 600 s cold prewarm budget.
pub(super) const STARTUP_HOLD_TIMEOUT: Duration = Duration::from_secs(600);

/// Whether the hold that began at `hold_started` has outlived `startup_timeout`, or the post-boot ledger wait gave up at `ledger_gives_up_at`.
pub(super) fn hold_timed_out(
    hold_started: Instant,
    startup_timeout: Duration,
    ledger_gives_up_at: Option<Instant>,
    now: Instant,
) -> bool {
    now.saturating_duration_since(hold_started) >= startup_timeout || ledger_gives_up_at.is_some_and(|at| at <= now)
}

/// Why a selected prewarm key did not become ready for first use.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum KeyFailureReason {
    BuildFailed,
    TimedOut,
    Evicted,
    #[allow(dead_code)]
    ReconciliationIncomplete,
    AliasIdentityMismatch,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum KeyReadiness {
    Pending,
    /// Restored/built and retained through handoff when kept resident, or warmed/stored for stage and release-after-warm entries; a disk alias alone never counts.
    Ready,
    Failed(KeyFailureReason),
}

/// The first terminal outcome a making reached, published on its job ([`Pending::ledger_outcome`]) so a registration after it replays it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum LedgerOutcome {
    Pending = 0,
    RetainedReady = 1,
    WarmOnlyReady = 2,
    StageReady = 3,
    BuildFailed = 4,
    Evicted = 5,
}

impl LedgerOutcome {
    pub(crate) fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::RetainedReady,
            2 => Self::WarmOnlyReady,
            3 => Self::StageReady,
            4 => Self::BuildFailed,
            5 => Self::Evicted,
            _ => Self::Pending,
        }
    }

    /// A release after its warm: warm-only ready once `warmed` (evicting a retained-executable key), else a failed build.
    pub(crate) fn released(warmed: bool) -> Self {
        if warmed { Self::WarmOnlyReady } else { Self::BuildFailed }
    }

    /// Applies it to `key` with the transition its obligation allows; true when the key changed.
    pub(crate) fn apply(self, ledger: &mut PrewarmLedger, key: &str) -> bool {
        match self {
            Self::Pending => false,
            Self::RetainedReady => ledger.mark_retained_ready(key),
            Self::WarmOnlyReady => ledger.mark_warm_only_ready(key),
            Self::StageReady => ledger.mark_stage_ready(key),
            Self::BuildFailed => ledger.mark_failed(key, KeyFailureReason::BuildFailed),
            Self::Evicted => ledger.mark_evicted(key),
        }
    }
}

/// What a selected key must reach to count as ready; fixed by its first registration.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum KeyObligation {
    /// The exact executable handle built or restored and retained through handoff (compute, drawn, quad, or kept graphics).
    RetainedExecutable,
    /// The stage library compiled and persisted with its exact identity.
    DurableStage,
    /// An undrawn non-GPL monolithic entry released on purpose after its exact-identity driver-cache warm.
    WarmOnly,
}

impl KeyObligation {
    /// `stage-*` keys are durable stages; every other key, `exec:*` included, is a retained executable.
    pub(crate) fn of_key(key: &str) -> Self {
        if key.starts_with("stage-") { Self::DurableStage } else { Self::RetainedExecutable }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct KeyEntry {
    obligation: KeyObligation,
    state: KeyReadiness,
}

/// One coherent view of a [`PrewarmLedger`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct PrewarmCoverageSummary {
    /// Whether a selected set was registered at all; an unengaged ledger never gates the hold.
    pub(crate) engaged: bool,
    pub(crate) selected: usize,
    pub(crate) pending: usize,
    pub(crate) ready: usize,
    pub(crate) failed: usize,
    pub(crate) retained_selected: usize,
    pub(crate) retained_ready: usize,
    pub(crate) stage_selected: usize,
    pub(crate) stage_ready: usize,
    pub(crate) warm_only_selected: usize,
    pub(crate) warm_only_ready: usize,
    pub(crate) reconciliation_defects: usize,
    pub(crate) enumeration_complete: bool,
    pub(crate) timed_out: bool,
    pub(crate) complete: bool,
    /// Every selected key not ready, in key order.
    pub(crate) incomplete_keys: Vec<(String, KeyReadiness)>,
}

/// Per-key readiness of the selected prewarm set, joined to the hold: each key counted once, closed only after enumeration and completion or a timeout.
#[derive(Debug)]
pub(crate) struct PrewarmLedger {
    keys: std::collections::BTreeMap<String, KeyEntry>,
    pending: usize,
    ready: usize,
    failed: usize,
    reconciliation_defects: usize,
    engaged: bool,
    enumeration_complete: bool,
    timed_out: bool,
}

impl Default for PrewarmLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl PrewarmLedger {
    pub(crate) const fn new() -> Self {
        Self {
            keys: std::collections::BTreeMap::new(),
            pending: 0,
            ready: 0,
            failed: 0,
            reconciliation_defects: 0,
            engaged: false,
            enumeration_complete: false,
            timed_out: false,
        }
    }

    /// Engages the ledger with the selected keys as pending, each obligation inferred from its key ([`KeyObligation::of_key`]).
    #[cfg(test)]
    pub(crate) fn register_selected(&mut self, keys: impl IntoIterator<Item = String>, reconciliation_defects: usize) {
        self.register_with_obligation(
            keys.into_iter().map(|key| {
                let obligation = KeyObligation::of_key(&key);
                (key, obligation)
            }),
            reconciliation_defects,
        );
    }

    /// Engages the ledger with the selected keys as pending; repeated keys count once, the first obligation wins, and defects add up.
    pub(crate) fn register_with_obligation(
        &mut self,
        entries: impl IntoIterator<Item = (String, KeyObligation)>,
        reconciliation_defects: usize,
    ) {
        self.engaged = true;
        self.reconciliation_defects += reconciliation_defects;
        for (key, obligation) in entries {
            self.insert_pending(key, obligation);
        }
    }

    /// A late or concurrent join with the obligation its key implies ([`Self::join_with_obligation`]).
    #[cfg(test)]
    pub(crate) fn join_key(&mut self, key: &str) -> bool {
        self.join_with_obligation(key, KeyObligation::of_key(key))
    }

    /// A late or concurrent join; true only when `key` is new, so neither a settled key nor its obligation is ever changed.
    pub(crate) fn join_with_obligation(&mut self, key: &str, obligation: KeyObligation) -> bool {
        !self.keys.contains_key(key) && self.insert_pending(key.to_owned(), obligation)
    }

    /// Inserts `key` pending, or already timed out when the hold gave up before it was selected.
    fn insert_pending(&mut self, key: String, obligation: KeyObligation) -> bool {
        let state = if self.timed_out { KeyReadiness::Failed(KeyFailureReason::TimedOut) } else { KeyReadiness::Pending };
        match self.keys.entry(key) {
            std::collections::btree_map::Entry::Occupied(_) => false,
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(KeyEntry { obligation, state });
                *self.tally(state) += 1;
                true
            }
        }
    }

    pub(crate) fn mark_enumeration_complete(&mut self) {
        self.enumeration_complete = true;
    }

    /// Pending to ready, whatever the obligation; callers must hold the outcome the key's obligation names.
    #[cfg(test)]
    pub(crate) fn mark_ready(&mut self, key: &str) -> bool {
        self.transition(key, KeyReadiness::Ready, |from, _| from == KeyReadiness::Pending)
    }

    /// Pending to ready once the exact executable handle is retained through handoff; also satisfies a warm-only key.
    pub(crate) fn mark_retained_ready(&mut self, key: &str) -> bool {
        self.transition(key, KeyReadiness::Ready, |from, obligation| {
            from == KeyReadiness::Pending && obligation != KeyObligation::DurableStage
        })
    }

    /// Pending to ready once the stage library is persisted with its exact identity; never readies an executable.
    pub(crate) fn mark_stage_ready(&mut self, key: &str) -> bool {
        self.transition(key, KeyReadiness::Ready, |from, obligation| {
            from == KeyReadiness::Pending && obligation == KeyObligation::DurableStage
        })
    }

    /// Ready for a warm-only key warmed then released; a retained-executable key released this way fails as evicted. True when the key changed.
    pub(crate) fn mark_warm_only_ready(&mut self, key: &str) -> bool {
        match self.keys.get(key).map(|e| e.obligation) {
            Some(KeyObligation::WarmOnly) => {
                self.transition(key, KeyReadiness::Ready, |from, _| from == KeyReadiness::Pending)
            }
            Some(KeyObligation::RetainedExecutable) => self.mark_evicted(key),
            Some(KeyObligation::DurableStage) | None => false,
        }
    }

    pub(crate) fn mark_failed(&mut self, key: &str, reason: KeyFailureReason) -> bool {
        self.transition(key, KeyReadiness::Failed(reason), |from, _| from == KeyReadiness::Pending)
    }

    /// Drops a pending key left to its first draw unmade; a ready or failed key stays.
    pub(crate) fn withdraw(&mut self, key: &str) -> bool {
        if self.keys.get(key).map(|e| e.state) != Some(KeyReadiness::Pending) {
            return false;
        }
        self.keys.remove(key);
        self.pending -= 1;
        true
    }

    /// A pending key let go before its outcome, or a ready retained executable let go before handoff; a released warm-only or persisted stage key stays ready.
    pub(crate) fn mark_evicted(&mut self, key: &str) -> bool {
        self.transition(key, KeyReadiness::Failed(KeyFailureReason::Evicted), |from, obligation| match from {
            KeyReadiness::Pending => true,
            KeyReadiness::Ready => obligation == KeyObligation::RetainedExecutable,
            KeyReadiness::Failed(_) => false,
        })
    }

    /// Engages the ledger and fails every pending key as timed out, so the hold closes incomplete even if listing or enumeration never finished.
    pub(crate) fn mark_timed_out(&mut self) {
        self.engaged = true;
        self.timed_out = true;
        for entry in self.keys.values_mut() {
            if entry.state == KeyReadiness::Pending {
                entry.state = KeyReadiness::Failed(KeyFailureReason::TimedOut);
                self.pending -= 1;
                self.failed += 1;
            }
        }
    }

    fn tally(&mut self, state: KeyReadiness) -> &mut usize {
        match state {
            KeyReadiness::Pending => &mut self.pending,
            KeyReadiness::Ready => &mut self.ready,
            KeyReadiness::Failed(_) => &mut self.failed,
        }
    }

    fn transition(
        &mut self,
        key: &str,
        to: KeyReadiness,
        allowed: impl Fn(KeyReadiness, KeyObligation) -> bool,
    ) -> bool {
        let Some(entry) = self.keys.get_mut(key) else { return false };
        let from = entry.state;
        if !allowed(from, entry.obligation) {
            return false;
        }
        entry.state = to;
        *self.tally(from) -= 1;
        *self.tally(to) += 1;
        true
    }

    pub(crate) fn pending_count(&self) -> usize {
        self.pending
    }

    pub(crate) fn can_close_hold(&self) -> bool {
        self.timed_out || (self.enumeration_complete && self.pending == 0)
    }

    /// Whether this ledger keeps the hold: engaged and not yet closable.
    pub(crate) fn blocks_hold(&self) -> bool {
        self.engaged && !self.can_close_hold()
    }

    pub(crate) fn summary(&self) -> PrewarmCoverageSummary {
        let selected = self.keys.len();
        let [mut retained, mut stage, mut warm_only] = [(0usize, 0usize); 3];
        for entry in self.keys.values() {
            let class = match entry.obligation {
                KeyObligation::RetainedExecutable => &mut retained,
                KeyObligation::DurableStage => &mut stage,
                KeyObligation::WarmOnly => &mut warm_only,
            };
            class.0 += 1;
            class.1 += usize::from(entry.state == KeyReadiness::Ready);
        }
        PrewarmCoverageSummary {
            engaged: self.engaged,
            selected,
            pending: self.pending,
            ready: self.ready,
            failed: self.failed,
            retained_selected: retained.0,
            retained_ready: retained.1,
            stage_selected: stage.0,
            stage_ready: stage.1,
            warm_only_selected: warm_only.0,
            warm_only_ready: warm_only.1,
            reconciliation_defects: self.reconciliation_defects,
            enumeration_complete: self.enumeration_complete,
            timed_out: self.timed_out,
            complete: self.enumeration_complete
                && !self.timed_out
                && self.pending == 0
                && self.failed == 0
                && self.reconciliation_defects == 0
                && selected > 0,
            incomplete_keys: self
                .keys
                .iter()
                .filter(|(_, entry)| entry.state != KeyReadiness::Ready)
                .map(|(key, entry)| (key.clone(), entry.state))
                .collect(),
        }
    }
}

/// The live startup ledger the hold waits on once [`register_listed_selected_in`] engages it.
pub(crate) static PREWARM_LEDGER: Mutex<PrewarmLedger> = Mutex::new(PrewarmLedger::new());

/// Runs `f` on [`PREWARM_LEDGER`] (a leaf lock: never takes `QUEUE` or [`DONE`]) and wakes progress off-lock.
fn with_ledger<T>(f: impl FnOnce(&mut PrewarmLedger) -> T) -> T {
    let out = f(&mut PREWARM_LEDGER.lock().unwrap_or_else(|e| e.into_inner()));
    wake_done();
    out
}

/// [`with_ledger`] for a transition, waking progress only when it changed a key.
fn ledger_transition(f: impl FnOnce(&mut PrewarmLedger) -> bool) -> bool {
    let changed = f(&mut PREWARM_LEDGER.lock().unwrap_or_else(|e| e.into_inner()));
    if changed {
        wake_done();
    }
    changed
}

pub(super) fn ledger_withdraw(key: &str) -> bool {
    ledger_transition(|l| l.withdraw(key))
}

#[allow(dead_code)]
pub(super) fn ledger_mark_evicted(key: &str) -> bool {
    with_ledger(|l| l.mark_evicted(key))
}

pub(super) fn ledger_mark_enumeration_complete() {
    with_ledger(PrewarmLedger::mark_enumeration_complete);
}

pub(super) fn ledger_summary() -> PrewarmCoverageSummary {
    PREWARM_LEDGER.lock().unwrap_or_else(|e| e.into_inner()).summary()
}

fn ledger_blocks_hold() -> bool {
    PREWARM_LEDGER.lock().unwrap_or_else(|e| e.into_inner()).blocks_hold()
}

/// Whether the title is kept at its menu ([`holding_input`]).
pub(super) static HOLD: AtomicBool = AtomicBool::new(false);

/// The pipelines queued in the background while [`HOLD`] stood (the listed ones and the title's own creations) and not made yet: the hold ends when they are, whatever draws ask for meanwhile.
pub(super) struct BootBatch {
    left: AtomicU64,
    /// The readiness ledger each late joiner joins too, so the hold also waits on its outcome.
    ledger: Option<&'static Mutex<PrewarmLedger>>,
}

pub(super) static BOOT: BootBatch = BootBatch::with_ledger(&PREWARM_LEDGER);

impl BootBatch {
    #[cfg(test)]
    pub(super) const fn new() -> Self {
        Self { left: AtomicU64::new(0), ledger: None }
    }

    pub(super) const fn with_ledger(ledger: &'static Mutex<PrewarmLedger>) -> Self {
        Self { left: AtomicU64::new(0), ledger: Some(ledger) }
    }

    /// Counts `p`, pushed at `priority`, when it is a background push made while `holding`; a draw's ask never joins.
    pub(super) fn join(&self, p: &Pending, priority: u8, holding: bool) {
        if holding && priority < REQUESTED && !p.boot.swap(true, Ordering::AcqRel) {
            self.left.fetch_add(1, Ordering::AcqRel);
            // Joined under the queue lock: a new pending key wakes no one, so `wake_done` is not called here.
            if let Some(ledger) = self.ledger {
                let (key, obligation) = (p.ledger_key(), p.prewarm_obligation());
                ledger.lock().unwrap_or_else(|e| e.into_inner()).join_with_obligation(&key, obligation);
            }
        }
    }

    /// Gives `p` back once it is made (or given up on); wakes the progress thread.
    pub(super) fn leave(&self, p: &Pending) {
        if p.boot.swap(false, Ordering::AcqRel) {
            self.left.fetch_sub(1, Ordering::AcqRel);
            wake_done();
        }
    }

    pub(super) fn left(&self) -> u64 {
        self.left.load(Ordering::Acquire)
    }
}

/// Gives a pipeline back to [`BOOT`] when its making ends, on any path.
pub(super) struct BootLeave<'a>(pub(super) &'a Pending);

impl Drop for BootLeave<'_> {
    fn drop(&mut self) {
        BOOT.leave(self.0);
    }
}

/// What the progress thread does about the hold ([`hold_step`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum HoldStep {
    /// Not holding, or the boot batch is not all made.
    Idle,
    /// The boot batch is made; the hold ends at this time if nothing joins it by then.
    EndsAt(Instant),
    End,
}

/// The hold ends once the listed pipelines are queued and the boot batch has been all made for [`HOLD_EMPTY`]: the title's first batch is created within seconds, faster than the workers make it. Draws' asks and pipelines created after the hold never delay it.
#[allow(dead_code)]
pub(super) fn hold_step(
    hold: bool,
    listed: bool,
    boot_left: u64,
    boot_empty_since: &mut Option<Instant>,
    now: Instant,
) -> HoldStep {
    hold_step_with_empty_delay(hold, listed, boot_left, boot_empty_since, now, HOLD_EMPTY)
}

pub(super) fn hold_step_with_empty_delay(
    hold: bool,
    listed: bool,
    boot_left: u64,
    boot_empty_since: &mut Option<Instant>,
    now: Instant,
    empty_delay: Duration,
) -> HoldStep {
    if boot_left > 0 {
        *boot_empty_since = None;
    }
    if !hold || !listed || boot_left > 0 {
        return HoldStep::Idle;
    }
    if empty_delay.is_zero() {
        return HoldStep::End;
    }
    let since = *boot_empty_since.get_or_insert(now);
    if now.saturating_duration_since(since) >= empty_delay {
        HoldStep::End
    } else {
        HoldStep::EndsAt(since + empty_delay)
    }
}

/// Whether `VSV_NO_HOLD=1` is set: the title is never held at its menu, and the end of the hold ([`BootBatch`]) is only logged.
pub(super) fn no_hold() -> bool {
    static NO_HOLD: OnceLock<bool> = OnceLock::new();
    *NO_HOLD.get_or_init(|| std::env::var("VSV_NO_HOLD").as_deref() == Ok("1"))
}

pub fn holding_input() -> bool {
    if no_hold() {
        return false;
    }
    HOLD.load(Ordering::Acquire)
}

pub(super) const HOLD_EMPTY: Duration = Duration::from_secs(3);

pub(super) fn instant_warm_empty_delay(
    listed_warm_empty: bool,
    listed: bool,
    made: u64,
    boot_left: u64,
    waiting: u64,
) -> Duration {
    if listed_warm_empty && listed && made == 0 && boot_left == 0 && waiting == 0 {
        Duration::ZERO
    } else {
        HOLD_EMPTY
    }
}

/// Whether the title stands in [`wait_until_all_made`] while its watchdog is fed ([`feeder`]).
pub(super) static AT_PHASES: AtomicBool = AtomicBool::new(false);

/// Clears [`AT_PHASES`] and wakes progress even if `wait_until_all_made` unwinds.
struct AtPhasesGuard;

impl Drop for AtPhasesGuard {
    fn drop(&mut self) {
        AT_PHASES.store(false, Ordering::Release);
        wake_done();
    }
}

/// Blocks at the end of `frame_render_phases_create` until every queued pipeline finishes building (no-op under `VSV_NO_HOLD=1`).
pub fn wait_until_all_made() {
    if no_hold() {
        return;
    }
    let began = Instant::now();
    let started_waiting = waiting();
    feeder();
    AT_PHASES.store(true, Ordering::Release);
    let _phases = AtPhasesGuard;
    {
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        AVAILABLE.notify_all();
    }
    wake_done();
    wait_until_none_waiting(|| waiting() > 0);
    drop(_phases);
    tracing::info!(
        queued_at_its_start = started_waiting,
        ms = began.elapsed().as_millis() as u64,
        "pipelines: the title's render phases are built, it was held until every queued pipeline was made"
    );
}

/// Coherent snapshot of queued, paused-undrawn, and finished pipeline counts under one leaf lock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ProgressCounts {
    pub(super) waiting: u64,
    pub(super) undrawn: u64,
    pub(super) finished: u64,
}

impl ProgressCounts {
    pub(super) const fn new() -> Self {
        Self { waiting: 0, undrawn: 0, finished: 0 }
    }
}

/// Leaf lock for progress counts: never acquire another lock, wait, or invoke callbacks while held.
pub(super) static COUNTS: Mutex<ProgressCounts> = Mutex::new(ProgressCounts::new());

pub(super) fn active_waiting_of(waiting: u64, undrawn: u64, allow_undrawn: bool) -> u64 {
    if allow_undrawn { waiting } else { waiting.saturating_sub(undrawn) }
}

pub(super) fn counts_snapshot() -> ProgressCounts {
    *COUNTS.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn sync_undrawn_count(undrawn: u64) {
    COUNTS.lock().unwrap_or_else(|e| e.into_inner()).undrawn = undrawn;
}

/// One left the queue made, on a title thread ([`make_here`]).
#[allow(dead_code)]
pub(super) fn finished() {
    finished_inner(false);
}

/// One left the queue made, on a pipeline worker.
#[allow(dead_code)]
pub(super) fn finished_from_worker() {
    finished_inner(true);
}

pub(super) fn finished_inner(from_worker: bool) {
    finished_inner_with(from_worker, queue_drained);
}

fn finished_inner_with(from_worker: bool, on_drained: impl FnOnce(bool, u64)) {
    let allow_undrawn = allow_undrawn_now();
    let (became_drained, finished) = {
        let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
        let prev_active = active_waiting_of(counts.waiting, counts.undrawn, allow_undrawn);
        counts.finished += 1;
        counts.waiting = counts.waiting.saturating_sub(1);
        let next_active = active_waiting_of(counts.waiting, counts.undrawn, allow_undrawn);
        (prev_active > 0 && next_active == 0, counts.finished)
    };
    wake_done();
    if became_drained {
        on_drained(from_worker, finished);
        wake_done();
    }
}

/// The last queued pipeline left the queue: its code is let go, the batch is told, and a trim is due.
pub(super) fn queue_drained(from_worker: bool, finished: u64) {
    super::release_prewarm_code();
    say_drained();
    TRIM.on_drained(from_worker, finished, mono_ms(), trim_libraries_now);
}

/// One left the queue unmade, to its first draw ([`Pending::defer_to_first_draw`]): not counted as finished.
#[allow(dead_code)]
pub(super) fn cancel_queued() {
    let (drained, finished) = cancel_queued_in(&COUNTS, allow_undrawn_now());
    wake_done();
    if drained {
        queue_drained(false, finished);
        wake_done();
    }
}

#[allow(dead_code)]
pub(super) fn cancel_queued_in(counts: &Mutex<ProgressCounts>, allow_undrawn: bool) -> (bool, u64) {
    let mut c = counts.lock().unwrap_or_else(|e| e.into_inner());
    let prev_active = active_waiting_of(c.waiting, c.undrawn, allow_undrawn);
    c.waiting = c.waiting.saturating_sub(1);
    let next_active = active_waiting_of(c.waiting, c.undrawn, allow_undrawn);
    (prev_active > 0 && next_active == 0, c.finished)
}

/// Pipelines that must finish after a trim before the next one.
pub(super) const TRIM_MIN_FINISHED: u64 = 64;

/// The least time between two trims of the GPL stage libraries.
pub(super) const TRIM_COOLDOWN_MS: u64 = 30_000;

/// Whether a drained queue is worth a trim: a real batch finished since the last one (`last_ms` 0: none yet) and its cooldown over.
pub(super) fn should_trim_libraries(finished_since: u64, now_ms: u64, last_ms: u64) -> bool {
    finished_since >= TRIM_MIN_FINISHED && (last_ms == 0 || now_ms.saturating_sub(last_ms) >= TRIM_COOLDOWN_MS)
}

/// Milliseconds on the process's monotonic clock, never 0.
pub(super) fn mono_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

/// When the GPL stage libraries are trimmed: on a worker as the queue drains, and for a title thread's drain on the progress thread ([`TrimGate::run_pending`]).
pub(super) struct TrimGate {
    finished_at_trim: AtomicU64,
    last_ms: AtomicU64,
    pending: AtomicBool,
}

pub(super) static TRIM: TrimGate = TrimGate::new();

impl TrimGate {
    pub(super) const fn new() -> Self {
        Self { finished_at_trim: AtomicU64::new(0), last_ms: AtomicU64::new(0), pending: AtomicBool::new(false) }
    }

    /// The queue drained: a worker trims when due; a title thread or cooldown defers to the progress thread.
    pub(super) fn on_drained(&self, from_worker: bool, finished: u64, now_ms: u64, trim: impl FnOnce()) {
        let since = finished.saturating_sub(self.finished_at_trim.load(Ordering::Relaxed));
        if since < TRIM_MIN_FINISHED {
            return;
        }
        let seen = self.last_ms.load(Ordering::Relaxed);
        if !from_worker || !should_trim_libraries(since, now_ms, seen) {
            self.pending.store(true, Ordering::Release);
            return;
        }
        if self.last_ms.compare_exchange(seen, now_ms, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            self.finished_at_trim.store(finished, Ordering::Relaxed);
            self.pending.store(false, Ordering::Release);
            trim();
        }
    }

    /// When a pending trim may run, on [`mono_ms`]'s clock; `None` with none pending.
    pub(super) fn pending_due_ms(&self) -> Option<u64> {
        if !self.pending.load(Ordering::Acquire) {
            return None;
        }
        let last = self.last_ms.load(Ordering::Relaxed);
        Some(if last == 0 { 0 } else { last + TRIM_COOLDOWN_MS })
    }

    /// Runs a trim left pending by a title thread or cooldown, on the calling (progress) thread.
    pub(super) fn run_pending(&self, finished: u64, now_ms: u64, trim: impl FnOnce()) {
        if !self.pending.load(Ordering::Acquire) {
            return;
        }
        let since = finished.saturating_sub(self.finished_at_trim.load(Ordering::Relaxed));
        if since < TRIM_MIN_FINISHED {
            self.pending.store(false, Ordering::Release);
            return;
        }
        let seen = self.last_ms.load(Ordering::Relaxed);
        if !should_trim_libraries(since, now_ms, seen) {
            return;
        }
        if self.pending.swap(false, Ordering::AcqRel)
            && self.last_ms.compare_exchange(seen, now_ms, Ordering::AcqRel, Ordering::Relaxed).is_ok()
        {
            self.finished_at_trim.store(finished, Ordering::Relaxed);
            trim();
        }
    }
}

/// Trims the unpinned GPL stage libraries and forgets the warmed stage keys they backed.
pub(super) fn trim_libraries_now() {
    let (evicted, remaining) = super::super::host::HostPipeline::trim_pipeline_libraries();
    super::super::host::forget_warmed_after_trim(evicted);
    tracing::debug!(evicted, remaining, "pipelines: trimmed unpinned GPL stage libraries");
}

/// Coherent progress state sampled once per loop iteration and under [`DONE`] (never acquires `QUEUE`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct ProgressSnapshot {
    finished: u64,
    waiting: u64,
    undrawn: u64,
    active_waiting: u64,
    listed: bool,
    listed_warm_empty: bool,
    boot_left: u64,
    hold: bool,
    at_phases: bool,
    trim_pending: bool,
    ledger_blocks: bool,
    card_moved: u64,
}

impl ProgressSnapshot {
    fn now() -> Self {
        let hold = HOLD.load(Ordering::Acquire);
        let at_phases = AT_PHASES.load(Ordering::Acquire);
        let listed = LISTED_QUEUED.load(Ordering::Acquire);
        let listed_warm_empty = LISTED_WARM_EMPTY.load(Ordering::Acquire);
        let boot_left = BOOT.left();
        let trim_pending = TRIM.pending_due_ms().is_some();
        let ledger_blocks = ledger_blocks_hold();
        let counts = counts_snapshot();
        let allow_undrawn = allow_undrawn_background(
            hold && !no_hold(),
            at_phases,
            full_corpus_prewarm_enabled(),
            prewarm_in_play(),
        );
        let active_waiting = active_waiting_of(counts.waiting, counts.undrawn, allow_undrawn);
        Self {
            finished: counts.finished,
            waiting: counts.waiting,
            undrawn: counts.undrawn,
            active_waiting,
            listed,
            listed_warm_empty,
            boot_left,
            hold,
            at_phases,
            trim_pending,
            ledger_blocks,
            card_moved: crate::cardmem::moved::changes(),
        }
    }
}

/// Blocks on [`DONE`] until `now()` differs from `seen` or `until` passes (`None`: no deadline).
fn wait_for_change<T: PartialEq>(seen: T, now: impl Fn() -> T, until: Option<Instant>) {
    let (lock, done) = &DONE;
    let held = lock.lock().unwrap_or_else(|e| e.into_inner());
    let unchanged = |_: &mut ()| now() == seen;
    match until {
        None => drop(done.wait_while(held, unchanged).unwrap_or_else(|e| e.into_inner())),
        Some(at) => {
            let rest = at.saturating_duration_since(Instant::now());
            if !rest.is_zero() {
                drop(done.wait_timeout_while(held, rest, unchanged).unwrap_or_else(|e| e.into_inner()));
            }
        }
    }
}

/// The earliest of the deadlines the progress thread has pending.
fn earliest(deadlines: impl IntoIterator<Item = Option<Instant>>) -> Option<Instant> {
    deadlines.into_iter().flatten().min()
}

/// Starts the progress overlay thread that tracks active batches and releases the menu hold once the boot batch completes, or once [`STARTUP_HOLD_TIMEOUT`] from `hold_started` passes.
pub(super) fn progress(hold_started: Instant) {
    /// Minimum batch size shown in the top overlay after menu hold ends.
    const SHOWN_FROM: u64 = 10;
    const SHOW_EVERY: Duration = Duration::from_millis(250);
    const LOG_EVERY: Duration = Duration::from_secs(3);
    let spawned = std::thread::Builder::new().name("vesuvite-pipelines-progress".into()).spawn(move || {
        // What was finished when the batch began, and since when the boot batch is all made.
        let mut batch_from = counts_snapshot().finished;
        let mut batch_made_from = super::super::blobs::MADE.load(Ordering::Relaxed);
        let mut batch_loaded_from = super::super::blobs::LOADED.load(Ordering::Relaxed);
        let mut boot_empty_since: Option<Instant> = None;
        let mut ledger_wait_since: Option<Instant> = None;
        let mut shown: Option<(u64, u64, bool)> = None;
        let mut shown_at: Option<Instant> = None;
        let mut notices = Notices::new();
        let mut last_log = Instant::now();
        loop {
            let snap = ProgressSnapshot::now();
            if snap.active_waiting == 0 {
                TRIM.run_pending(snap.finished, mono_ms(), trim_libraries_now);
            }
            let waiting = snap.active_waiting;
            let made = snap.finished.saturating_sub(batch_from);
            let of = made + waiting;
            let compiled = super::super::blobs::MADE.load(Ordering::Relaxed).saturating_sub(batch_made_from);
            let loaded = super::super::blobs::LOADED.load(Ordering::Relaxed).saturating_sub(batch_loaded_from);
            let loading_cache = loaded > 0 && loaded >= compiled;
            let hold = snap.hold;
            if waiting > 0 && last_log.elapsed() >= LOG_EVERY {
                last_log = Instant::now();
                let busy = BUSY.load(Ordering::Relaxed);
                let note = super::super::blobs::removal_note();
                tracing::debug!(made, of, waiting, busy, hold, in_flight = %note, "pipelines: progress");
            }
            let mut hold_ends = None;
            let mut panel_due = None;
            let mut batch_over = false;
            let empty_delay = instant_warm_empty_delay(
                snap.listed_warm_empty,
                snap.listed,
                made,
                snap.boot_left,
                snap.waiting,
            );
            let now = Instant::now();
            let mut ledger_gives_up_at = None;
            let mut settled = false;
            match hold_step_with_empty_delay(hold, snap.listed, snap.boot_left, &mut boot_empty_since, now, empty_delay) {
                HoldStep::Idle => ledger_wait_since = None,
                HoldStep::EndsAt(at) => {
                    ledger_wait_since = None;
                    hold_ends = Some(at);
                }
                HoldStep::End => {
                    ledger_gives_up_at =
                        snap.ledger_blocks.then(|| *ledger_wait_since.get_or_insert(now) + LEDGER_HOLD_TIMEOUT);
                    settled = ledger_gives_up_at.is_none();
                    hold_ends = ledger_gives_up_at;
                }
            }
            let timed_out = hold && hold_timed_out(hold_started, STARTUP_HOLD_TIMEOUT, ledger_gives_up_at, now);
            if settled || timed_out {
                match close_hold(snap.listed, timed_out) {
                    HoldClose::Closed => {
                        ledger_wait_since = None;
                        held_until_now(made);
                    }
                    HoldClose::Refused => boot_empty_since = None,
                    HoldClose::AwaitingLedger => {}
                }
                continue;
            }
            if hold {
                hold_ends = earliest([hold_ends, Some(hold_started + STARTUP_HOLD_TIMEOUT)]);
            }
            let holding_ui = hold && !no_hold();
            if waiting == 0 && !holding_ui {
                batch_from = snap.finished;
                batch_made_from = super::super::blobs::MADE.load(Ordering::Relaxed);
                batch_loaded_from = super::super::blobs::LOADED.load(Ordering::Relaxed);
                if let Some(stands) = notices.stands(crate::cardmem::moved::notice(), interface::notice(), now) {
                    panel_due = Some(stands.ends);
                    let key = match stands.which {
                        Which::Card(number) => (u64::MAX, number, true),
                        Which::Run => (u64::MAX, 0, false),
                    };
                    if shown.replace(key) != Some(key) {
                        crate::overlay::show_at_top(notice_panel(stands.says.each_ref().map(String::as_str)));
                    }
                } else if shown.take().is_some() {
                    crate::overlay::hide_top();
                }
                batch_over = true;
            }
            if !batch_over && (holding_ui || of >= SHOWN_FROM) && shown != Some((made, of, loading_cache)) {
                match shown_at.map(|at| at + SHOW_EVERY).filter(|due| *due > Instant::now()) {
                    Some(due) => panel_due = Some(due),
                    None => {
                        shown = Some((made, of, loading_cache));
                        shown_at = Some(Instant::now());
                        notices.hidden(now);
                        crate::hostmem::programs_made(snap.finished);
                        crate::overlay::show_at_top(progress_panel(made, of, loading_cache));
                    }
                }
            }
            let trim_due = TRIM
                .pending_due_ms()
                .filter(|_| waiting == 0)
                .map(|due| Instant::now() + Duration::from_millis(due.saturating_sub(mono_ms())));
            let until = earliest([
                hold_ends,
                panel_due,
                trim_due,
                (waiting > 0).then(|| last_log + LOG_EVERY),
            ]);
            wait_for_change(snap, ProgressSnapshot::now, until);
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread for their progress, the title is not held at its menu and the final shader code stays in memory");
        {
            let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            HOLD.store(false, Ordering::Release);
            AVAILABLE.notify_all();
        }
        wake_done();
    }
}

/// Logs hold completion and marks shader cache generation complete after [`try_close_hold`] closed the hold gate.
fn held_until_now(made: u64) {
    tracing::info!(
        made,
        resident_graphics = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
        loaded_with_blob = super::super::blobs::LOADED.load(Ordering::Relaxed),
        skipped_with_blob = super::super::blobs::PASSED_OVER.load(Ordering::Relaxed),
        created_without_blob = super::super::blobs::MADE.load(Ordering::Relaxed),
        "pipelines: every queued one is made, the title gets its input"
    );
    crate::hostmem::programs_made(made);
    crate::shader_cache::mark_generation_complete();
    report_prewarm_coverage(&ledger_summary(), BOOT.left());
    {
        let (probe_hits, probe_misses) = super::super::blobs::linux_probe_counts();
        let (peak_bytes, prewarm_spirv_refused) = super::prewarm_code_stats();
        tracing::info!(
            spirv_reloads = super::super::translate::SPIRV_RELOADS[0].load(Ordering::Relaxed),
            spirv_reload_ms = super::super::translate::SPIRV_RELOADS[1].load(Ordering::Relaxed) / 1_000_000,
            stage_links_linked = super::super::host::STAGE_LINKS[0].load(Ordering::Relaxed),
            stage_links_unchanged = super::super::host::STAGE_LINKS[1].load(Ordering::Relaxed),
            stage_links_failed = super::super::host::STAGE_LINKS[2].load(Ordering::Relaxed),
            stage_jobs_fast = super::LIB_FAST.load(Ordering::Relaxed),
            stage_libs_warmed = super::super::host::WARM_LIBS[0].load(Ordering::Relaxed),
            stage_libs_failed = super::super::host::WARM_LIBS[1].load(Ordering::Relaxed),
            probe_hits,
            probe_misses,
            translation_ms = super::super::translate::TRANSLATION_NS[0].load(Ordering::Relaxed) / 1_000_000,
            translation_wait_ms = super::super::translate::TRANSLATION_NS[1].load(Ordering::Relaxed) / 1_000_000,
            driver_warm_ms = super::super::host::WARM_DRIVER_NS.load(Ordering::Relaxed) / 1_000_000,
            driver_compile_ms = super::super::blobs::LINUX_DRIVER_NS.load(Ordering::Relaxed) / 1_000_000,
            pbin_restore_ms = super::super::blobs::LINUX_PBIN_RESTORE_NS.load(Ordering::Relaxed) / 1_000_000,
            prewarm_spirv_peak_mb = peak_bytes / (1024 * 1024),
            prewarm_spirv_refused,
            "pipelines: prewarm summary"
        );
    }
    super::super::final_code::let_go_all();
    if preload_asked(std::env::var("VSV_PRELOAD").ok().as_deref()) {
        preload_done(made);
    }
}

/// Logs an engaged ledger's coverage at hold release; anything short of complete is a warning, never a silent pass.
fn report_prewarm_coverage(summary: &PrewarmCoverageSummary, boot_remaining: u64) {
    if !summary.engaged {
        return;
    }
    if summary.complete {
        tracing::info!(selected = summary.selected, ready = summary.ready, "pipelines: prewarm coverage complete");
        return;
    }
    let shown = &summary.incomplete_keys[..summary.incomplete_keys.len().min(8)];
    tracing::warn!(
        selected = summary.selected,
        ready = summary.ready,
        failed = summary.failed,
        pending = summary.pending,
        retained_selected = summary.retained_selected,
        retained_ready = summary.retained_ready,
        stage_selected = summary.stage_selected,
        stage_ready = summary.stage_ready,
        warm_only_selected = summary.warm_only_selected,
        warm_only_ready = summary.warm_only_ready,
        reconciliation_defects = summary.reconciliation_defects,
        enumeration_complete = summary.enumeration_complete,
        boot_remaining,
        timed_out = summary.timed_out,
        complete = false,
        first_incomplete = ?shown,
        "pipelines: prewarm coverage incomplete"
    );
}

/// Builds the top progress overlay panel with count and meter bar ([`crate::overlay::Panel::fit`]).
pub(super) fn progress_panel(made: u64, of: u64, loading_cache: bool) -> crate::overlay::Panel {
    use crate::overlay::{Band, Panel, Row, Span, Tone};
    const COLUMNS: u16 = 40;
    let key = if loading_cache { "overlay.loading_pipelines" } else { "overlay.compiling_pipelines" };
    let title = vesuvite_core::i18n::text(key);
    let count = format!("{made} / {of}");
    let count_w = vesuvite_core::i18n::display_width(&count) as u16;
    let filled = if of == 0 { u16::MAX } else { (made * u64::from(u16::MAX) / of) as u16 };
    Panel {
        columns: COLUMNS,
        rows: vec![
            Row {
                band: Band::Plain,
                spans: vec![
                    Span { column: 0, text: title.into(), tone: Tone::Text },
                    Span { column: COLUMNS.saturating_sub(count_w), text: count, tone: Tone::Value },
                ],
            },
            Row { band: Band::Meter { parts: vec![(filled, [120, 170, 255])], mark: None, thick: 4 }, spans: Vec::new() },
        ],
    }
    .fit(COLUMNS)
}

/// Title pipelines created (with shaders): graphics and mesh, compute.
pub(super) static CREATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(test)]
static GLOBAL_COUNTERS: Mutex<()> = Mutex::new(());

/// Serializes unit tests that inspect or mutate shared progress, queue, or boot counters.
#[cfg(test)]
pub(super) fn global_counters() -> std::sync::MutexGuard<'static, ()> {
    GLOBAL_COUNTERS.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod wait_tests {
    use super::{
        AT_PHASES, AtPhasesGuard, BootBatch, COUNTS, HOLD_EMPTY, HoldStep, ListedCompletionGuard,
        ProgressSnapshot, QUEUED, cancel_queued, earliest, finished_inner_with,
        global_counters, hold_step_with_empty_delay, instant_warm_empty_delay, try_close_hold_in,
        wait_for_change, wait_until_none_waiting, wake_done,
    };
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Condvar, Mutex, mpsc};
    use std::time::{Duration, Instant};

    #[test]
    fn the_drain_wait_wakes_only_when_the_count_reaches_zero() {
        static COUNT: AtomicU64 = AtomicU64::new(2);
        let (tx, rx) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            wait_until_none_waiting(|| COUNT.load(Ordering::Relaxed) > 0);
            tx.send(()).expect("send");
        });
        COUNT.fetch_sub(1, Ordering::Relaxed);
        wake_done();
        assert!(rx.recv_timeout(Duration::from_millis(150)).is_err());
        COUNT.fetch_sub(1, Ordering::Relaxed);
        wake_done();
        rx.recv_timeout(Duration::from_secs(10)).expect("woke at zero");
        waiter.join().expect("join");
    }

    #[test]
    fn a_change_wakes_a_waiter_without_a_deadline() {
        static SEEN: AtomicU64 = AtomicU64::new(0);
        let (tx, rx) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            wait_for_change(0, || SEEN.load(Ordering::Relaxed), None);
            tx.send(()).expect("send");
        });
        wake_done();
        assert!(rx.recv_timeout(Duration::from_millis(150)).is_err());
        SEEN.store(1, Ordering::Relaxed);
        wake_done();
        rx.recv_timeout(Duration::from_secs(10)).expect("woke on the change");
        waiter.join().expect("join");
    }

    #[test]
    fn a_deadline_ends_the_wait_and_a_past_one_does_not_block() {
        let began = Instant::now();
        wait_for_change(0, || 0, Some(began + Duration::from_millis(30)));
        assert!(began.elapsed() >= Duration::from_millis(30));
        let past = Instant::now();
        wait_for_change(0, || 0, Some(past));
        assert!(past.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn earliest_picks_the_first_deadline_or_none() {
        let now = Instant::now();
        let later = now + Duration::from_secs(1);
        assert_eq!(earliest([None, Some(later), Some(now), None]), Some(now));
        assert_eq!(earliest([None, None]), None);
    }

    #[test]
    fn listed_completion_guard_completes_on_panic_and_wakes_progress() {
        let listed = Arc::new(AtomicBool::new(false));
        let waiter_flag = Arc::clone(&listed);
        let (tx, rx) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            wait_for_change(false, || waiter_flag.load(Ordering::Acquire), None);
            tx.send(()).expect("send");
        });
        wake_done();
        assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());

        let guard_flag = Arc::clone(&listed);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = ListedCompletionGuard::new(move || {
                guard_flag.store(true, Ordering::Release);
                wake_done();
            });
            panic!("simulated listed thread panic");
        }));
        assert!(panicked.is_err());
        assert!(listed.load(Ordering::Acquire));
        rx.recv_timeout(Duration::from_secs(5)).expect("progress waiter woke on listed panic");
        waiter.join().expect("join");
    }

    #[test]
    fn try_close_hold_rejects_close_when_boot_joined_and_wakes_available_on_close() {
        let queue_lock = Arc::new(Mutex::new(()));
        let available = Arc::new(Condvar::new());
        let hold = Arc::new(AtomicBool::new(true));
        let boot = BootBatch::new();
        let p = crate::pipeline::interface::tests::pending(Vec::new(), None);
        boot.join(&p, QUEUED, true);

        let woken = AtomicU64::new(0);
        assert!(!try_close_hold_in(&queue_lock, &available, &hold, &boot, || {
            woken.fetch_add(1, Ordering::Relaxed);
        }));
        assert!(hold.load(Ordering::Acquire));
        assert_eq!(woken.load(Ordering::Relaxed), 0);

        boot.leave(&p);
        let (entered_tx, entered_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let q_worker = Arc::clone(&queue_lock);
        let avail_worker = Arc::clone(&available);
        let hold_worker = Arc::clone(&hold);
        let worker = std::thread::spawn(move || {
            let guard = q_worker.lock().unwrap();
            entered_tx.send(()).expect("entered");
            let _guard = avail_worker.wait_while(guard, |_| hold_worker.load(Ordering::Acquire)).unwrap();
            done_tx.send(()).expect("woke");
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).expect("worker entered lock");
        drop(queue_lock.lock().unwrap());

        assert!(try_close_hold_in(&queue_lock, &available, &hold, &boot, || {
            woken.fetch_add(1, Ordering::Relaxed);
        }));
        assert!(!hold.load(Ordering::Acquire));
        assert_eq!(woken.load(Ordering::Relaxed), 1);
        done_rx.recv_timeout(Duration::from_secs(5)).expect("available waiter woke on hold close");
        worker.join().expect("join");

        assert!(!try_close_hold_in(&queue_lock, &available, &hold, &boot, || {
            woken.fetch_add(1, Ordering::Relaxed);
        }));
        assert_eq!(woken.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn progress_wait_wakes_on_enqueue_cancel_and_phase_transitions() {
        let _counters = global_counters();
        let wait_once = |snap: ProgressSnapshot| {
            let (tx, rx) = mpsc::channel();
            let handle = std::thread::spawn(move || {
                wait_for_change(snap, ProgressSnapshot::now, None);
                tx.send(ProgressSnapshot::now()).expect("send");
            });
            (rx, handle)
        };

        let s0 = ProgressSnapshot::now();
        let (rx, handle) = wait_once(s0);
        {
            let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
            counts.waiting += 1;
        }
        wake_done();
        let s1 = rx.recv_timeout(Duration::from_secs(5)).expect("woke on enqueue");
        handle.join().expect("join");
        assert_eq!(s1.waiting, s0.waiting + 1);

        let (rx, handle) = wait_once(s1);
        cancel_queued();
        let s2 = rx.recv_timeout(Duration::from_secs(5)).expect("woke on cancel");
        handle.join().expect("join");
        assert_eq!(s2.waiting, s0.waiting);

        let (rx, handle) = wait_once(s2);
        AT_PHASES.store(true, Ordering::Release);
        let guard = AtPhasesGuard;
        wake_done();
        let s3 = rx.recv_timeout(Duration::from_secs(5)).expect("woke on phase enter");
        handle.join().expect("join");
        assert!(s3.at_phases);

        let (rx, handle) = wait_once(s3);
        drop(guard);
        let s4 = rx.recv_timeout(Duration::from_secs(5)).expect("woke on phase exit");
        handle.join().expect("join");
        assert!(!s4.at_phases);
    }

    #[test]
    fn hold_step_with_zero_empty_delay_closes_immediately_once_listed_and_empty() {
        let now = Instant::now();
        let mut since = None;
        assert_eq!(hold_step_with_empty_delay(true, false, 0, &mut since, now, Duration::ZERO), HoldStep::Idle);
        assert_eq!(hold_step_with_empty_delay(true, true, 1, &mut since, now, Duration::ZERO), HoldStep::Idle);
        assert_eq!(hold_step_with_empty_delay(false, true, 0, &mut since, now, Duration::ZERO), HoldStep::Idle);
        assert_eq!(hold_step_with_empty_delay(true, true, 0, &mut since, now, Duration::ZERO), HoldStep::End);
        assert!(since.is_none());
    }

    #[test]
    fn instant_warm_empty_delay_requires_positive_warm_listed_evidence() {
        assert_eq!(instant_warm_empty_delay(false, true, 0, 0, 0), HOLD_EMPTY);
        assert_eq!(instant_warm_empty_delay(true, false, 0, 0, 0), HOLD_EMPTY);
        assert_eq!(instant_warm_empty_delay(true, true, 1, 0, 0), HOLD_EMPTY);
        assert_eq!(instant_warm_empty_delay(true, true, 0, 1, 0), HOLD_EMPTY);
        assert_eq!(instant_warm_empty_delay(true, true, 0, 0, 1), HOLD_EMPTY);
        assert_eq!(instant_warm_empty_delay(true, true, 0, 0, 0), Duration::ZERO);
    }

    #[test]
    fn finished_inner_wakes_waiter_even_if_drain_cleanup_panics() {
        let _counters = global_counters();
        {
            let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
            counts.waiting += 1;
        }
        let target_waiting = COUNTS.lock().unwrap_or_else(|e| e.into_inner()).waiting - 1;
        let (tx, rx) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            wait_until_none_waiting(|| COUNTS.lock().unwrap_or_else(|e| e.into_inner()).waiting > target_waiting);
            tx.send(()).expect("send");
        });

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            finished_inner_with(false, |_, _| panic!("simulated drain cleanup panic"));
        }));
        assert!(panicked.is_err());
        rx.recv_timeout(Duration::from_secs(5)).expect("waiter woke before drain cleanup panicked");
        waiter.join().expect("join");
    }
}

#[cfg(test)]
mod trim_tests {
    use super::{TRIM_COOLDOWN_MS, TRIM_MIN_FINISHED, TrimGate, should_trim_libraries};
    use std::cell::Cell;

    fn drained(gate: &TrimGate, from_worker: bool, finished: u64, now_ms: u64) -> u32 {
        let runs = Cell::new(0);
        gate.on_drained(from_worker, finished, now_ms, || runs.set(runs.get() + 1));
        runs.get()
    }

    #[test]
    fn the_gate_rejects_trickles_and_enforces_the_cooldown() {
        assert!(!should_trim_libraries(TRIM_MIN_FINISHED - 1, 1, 0));
        assert!(should_trim_libraries(TRIM_MIN_FINISHED, 1, 0));
        let last = 1_000;
        assert!(!should_trim_libraries(TRIM_MIN_FINISHED, last + TRIM_COOLDOWN_MS - 1, last));
        assert!(should_trim_libraries(TRIM_MIN_FINISHED, last + TRIM_COOLDOWN_MS, last));
        assert!(!should_trim_libraries(TRIM_MIN_FINISHED - 1, last + TRIM_COOLDOWN_MS, last));
    }

    #[test]
    fn a_worker_trims_a_real_batch_once_per_cooldown() {
        let gate = TrimGate::new();
        assert_eq!(drained(&gate, true, 10, 5), 0);
        assert_eq!(drained(&gate, true, 70, 5), 1);
        assert_eq!(drained(&gate, true, 200, 6), 0);
        assert_eq!(drained(&gate, true, 70 + TRIM_MIN_FINISHED - 1, 5 + TRIM_COOLDOWN_MS), 0);
        assert_eq!(drained(&gate, true, 70 + TRIM_MIN_FINISHED, 5 + TRIM_COOLDOWN_MS), 1);
    }

    #[test]
    fn a_title_thread_never_trims_and_leaves_it_pending() {
        let gate = TrimGate::new();
        assert_eq!(drained(&gate, false, 500, 5), 0);
        let runs = Cell::new(0);
        gate.run_pending(500, 6, || runs.set(runs.get() + 1));
        assert_eq!(runs.get(), 1);
        gate.run_pending(900, 7, || runs.set(runs.get() + 1));
        assert_eq!(runs.get(), 1);
    }

    #[test]
    fn a_title_thread_below_the_gate_marks_nothing() {
        let gate = TrimGate::new();
        assert_eq!(drained(&gate, false, 3, 5), 0);
        let runs = Cell::new(0);
        gate.run_pending(500, 6, || runs.set(runs.get() + 1));
        assert_eq!(runs.get(), 0);
    }

    #[test]
    fn a_pending_trim_is_dropped_when_a_worker_trimmed_meanwhile() {
        let gate = TrimGate::new();
        assert_eq!(drained(&gate, false, 500, 5), 0);
        assert_eq!(drained(&gate, true, 510, 6), 1);
        let runs = Cell::new(0);
        gate.run_pending(520, 7, || runs.set(runs.get() + 1));
        assert_eq!(runs.get(), 0);
    }

    #[test]
    fn a_pending_trim_is_due_at_once_first_then_after_the_cooldown() {
        let gate = TrimGate::new();
        assert_eq!(gate.pending_due_ms(), None);
        assert_eq!(drained(&gate, false, 500, 5), 0);
        assert_eq!(gate.pending_due_ms(), Some(0));
        assert_eq!(drained(&gate, true, 600, 9), 1);
        assert_eq!(gate.pending_due_ms(), None);
        assert_eq!(drained(&gate, true, 700, 10), 0);
        assert_eq!(gate.pending_due_ms(), Some(9 + TRIM_COOLDOWN_MS));
    }

    #[test]
    fn a_drain_inside_cooldown_defers_until_cooldown_expires() {
        let gate = TrimGate::new();
        assert_eq!(drained(&gate, true, 70, 5), 1);
        assert_eq!(drained(&gate, true, 200, 10), 0);
        let runs = Cell::new(0);
        gate.run_pending(200, 5 + TRIM_COOLDOWN_MS - 1, || runs.set(runs.get() + 1));
        assert_eq!(runs.get(), 0);
        gate.run_pending(200, 5 + TRIM_COOLDOWN_MS, || runs.set(runs.get() + 1));
        assert_eq!(runs.get(), 1);
    }
}

#[cfg(test)]
mod reconcile_tests {
    use super::super::super::created::{CatalogDefect, CatalogSnapshot, parse_catalog_snapshot};
    use super::collect_listed_batch_reconciled;

    const VERTEX: u8 = 0;
    const PIXEL: u8 = 1;
    const COMPUTE: u8 = 5;

    fn short(container: &[u8]) -> String {
        blake3::hash(container).to_hex()[..16].to_owned()
    }

    fn record(shaders: &[(u8, &str)], graphics: bool) -> Vec<u8> {
        let mut body = vec![shaders.len() as u8];
        for (stage, hash) in shaders {
            body.push(*stage);
            body.extend_from_slice(&u64::from_str_radix(hash, 16).unwrap().to_le_bytes());
        }
        body.push(u8::from(graphics));
        body
    }

    fn file(tag: &[u8; 8], bodies: &[Vec<u8>]) -> Vec<u8> {
        let mut out = tag.to_vec();
        for body in bodies {
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(body);
        }
        out
    }

    fn snapshot(catalog: &[u8], shaders: &[u8], quads: &[&str]) -> CatalogSnapshot {
        parse_catalog_snapshot(Some(catalog), Some(shaders), Some(""), Some(&quads.join("\n")))
    }

    fn keys(snap: &CatalogSnapshot) -> Vec<String> {
        snap.entries.iter().map(|e| e.listed.key()).collect()
    }

    #[test]
    fn every_record_and_quad_request_is_accounted_for_before_filtering() {
        if !crate::pipeline::interface::tests::alone_in_a_run("pipeline::make::progress::reconcile_tests::every_record_and_quad_request_is_accounted_for_before_filtering") {
            return;
        }
        let cs = b"progress reconcile compute container 01".as_slice();
        let vs = b"progress reconcile vertex container 01".as_slice();
        let ps = b"progress reconcile pixel container 01".as_slice();
        let [cs_h, vs_h, ps_h] = [cs, vs, ps].map(short);
        let missing_ps = short(b"progress reconcile pixel never stored");
        let missing_cs = short(b"progress reconcile compute never stored");
        let records = vec![
            record(&[(COMPUTE, &cs_h)], false),
            record(&[(VERTEX, &vs_h), (PIXEL, &ps_h)], true),
            record(&[(VERTEX, &vs_h), (PIXEL, &missing_ps)], true),
            record(&[(VERTEX, &vs_h), (PIXEL, &ps_h)], true),
            record(&[(COMPUTE, &missing_cs)], false),
        ];
        let whole_catalog = file(b"VICPSOS1", &records);
        let mut catalog = whole_catalog.clone();
        catalog.extend_from_slice(&40u32.to_le_bytes());
        catalog.extend_from_slice(&[1, 5]);
        let whole_shaders = file(b"VICPSHD1", &[cs.to_vec(), vs.to_vec(), ps.to_vec()]);
        let mut shaders = whole_shaders.clone();
        shaders.extend_from_slice(&99u32.to_le_bytes());
        shaders.push(3);
        let key = keys(&snapshot(&catalog, &shaders, &[]));
        let stray = "0123456789abcdef".repeat(2);
        let snap = snapshot(&catalog, &shaders, &[&key[1], &key[0], &key[2], &stray]);
        assert_eq!(snap.entries.len(), 5);

        let batch = collect_listed_batch_reconciled(&snap, &shaders, |_| true);

        assert_eq!((batch.listed, batch.variants, batch.without_shader), (5, 1, 2));
        let job_keys: Vec<&str> = batch.jobs.iter().map(|p| p.key()).collect();
        assert_eq!(job_keys[..2], [key[0].as_str(), key[1].as_str()]);
        assert_eq!(batch.jobs.len(), 3);
        assert!(batch.jobs[2].is_quad() && batch.jobs[2].base_key() == Some(key[1].as_str()));
        assert_eq!(batch.catalog_digest, snap.digest);
        assert_eq!(batch.quads, snap.quads);
        let mut quad_defects = vec![
            (&key[0], CatalogDefect::UnbuildableQuadVariant { key: key[0].clone() }),
            (&key[2], CatalogDefect::UnbuildableQuadVariant { key: key[2].clone() }),
            (&stray, CatalogDefect::UnmatchedQuadRequest { key: stray.clone() }),
        ];
        quad_defects.sort_by_key(|(k, _)| *k);
        let mut want = vec![
            CatalogDefect::TruncatedCatalog {
                valid_bytes: whole_catalog.len() as u64,
                file_bytes: catalog.len() as u64,
            },
            CatalogDefect::TruncatedShaders {
                valid_bytes: whole_shaders.len() as u64,
                file_bytes: shaders.len() as u64,
            },
            CatalogDefect::UnresolvedShader { ordinal: 2, key: key[2].clone(), stage: "pixel", hash: missing_ps },
            CatalogDefect::DuplicateEntry { ordinal: 3, key: key[1].clone() },
            CatalogDefect::UnresolvedShader { ordinal: 4, key: key[4].clone(), stage: "compute", hash: missing_cs },
        ];
        want.extend(quad_defects.into_iter().map(|(_, d)| d));
        assert_eq!(batch.defects, want);
    }

    #[test]
    fn a_declined_variant_is_a_defect_and_a_store_torn_outside_the_snapshot_is_caught() {
        if !crate::pipeline::interface::tests::alone_in_a_run("pipeline::make::progress::reconcile_tests::a_declined_variant_is_a_defect_and_a_store_torn_outside_the_snapshot_is_caught") {
            return;
        }
        let vs = b"progress reconcile vertex container 02".as_slice();
        let ps = b"progress reconcile pixel container 02".as_slice();
        let catalog = file(b"VICPSOS1", &[record(&[(VERTEX, &short(vs)), (PIXEL, &short(ps))], true)]);
        let whole = file(b"VICPSHD1", &[vs.to_vec(), ps.to_vec()]);
        let key = keys(&snapshot(&catalog, &whole, &[]));
        let snap = snapshot(&catalog, &whole, &[&key[0]]);
        assert!(snap.defects.is_empty(), "{:?}", snap.defects);

        let declined = collect_listed_batch_reconciled(&snap, &whole, |k| k != key[0]);
        assert_eq!((declined.jobs.len(), declined.variants), (1, 0));
        assert_eq!(declined.defects, [CatalogDefect::UnbuildableQuadVariant { key: key[0].clone() }]);

        let built = collect_listed_batch_reconciled(&snap, &whole, |_| true);
        assert_eq!((built.jobs.len(), built.variants), (2, 1));
        assert!(built.defects.is_empty(), "{:?}", built.defects);

        let mut torn = whole.clone();
        torn.extend_from_slice(&7u32.to_le_bytes());
        let caught = collect_listed_batch_reconciled(&snap, &torn, |_| true);
        assert_eq!(
            caught.defects,
            [CatalogDefect::TruncatedShaders { valid_bytes: whole.len() as u64, file_bytes: torn.len() as u64 }]
        );
    }

    #[test]
    fn a_missing_catalog_yields_no_jobs_and_reports_it() {
        let snap = parse_catalog_snapshot(None, None, None, Some(&"a".repeat(32)));
        let batch = collect_listed_batch_reconciled(&snap, &[], |_| true);
        assert!(batch.jobs.is_empty());
        assert_eq!((batch.listed, batch.variants, batch.without_shader), (0, 0, 0));
        assert_eq!(
            batch.defects,
            [CatalogDefect::MissingCatalog, CatalogDefect::UnmatchedQuadRequest { key: "a".repeat(32) }]
        );
    }
}

#[cfg(test)]
mod ledger_tests {
    use super::{
        BootBatch, HoldClose, KeyFailureReason, KeyObligation, KeyReadiness, PrewarmLedger, QUEUED,
        hold_timed_out, try_close_hold_gated_in, try_close_startup_hold_in,
    };
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};

    fn keys(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| (*s).to_owned()).collect()
    }

    fn ready_ledger(names: &[&str], defects: usize) -> PrewarmLedger {
        let mut ledger = PrewarmLedger::new();
        ledger.register_selected(keys(names), defects);
        ledger.mark_enumeration_complete();
        for name in names {
            ledger.mark_ready(name);
        }
        ledger
    }

    #[test]
    fn concurrent_and_duplicate_joins_count_each_key_once() {
        let ledger = Arc::new(Mutex::new(PrewarmLedger::new()));
        ledger.lock().unwrap().register_selected(keys(&["a", "a", "c"]), 0);
        let added = Arc::new(AtomicU64::new(0));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let (ledger, added) = (Arc::clone(&ledger), Arc::clone(&added));
                std::thread::spawn(move || {
                    for key in ["a", "b", "c", "d"] {
                        if ledger.lock().unwrap().join_key(key) {
                            added.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(added.load(Ordering::Relaxed), 2);
        let mut ledger = ledger.lock().unwrap();
        let s = ledger.summary();
        assert_eq!((s.selected, s.pending, s.ready, s.failed), (4, 4, 0, 0));
        assert!(ledger.mark_ready("a"));
        assert!(!ledger.join_key("a"), "a ready key is never downgraded");
        assert!(!ledger.mark_ready("a"));
        assert!(ledger.mark_failed("b", KeyFailureReason::BuildFailed));
        assert!(!ledger.join_key("b"));
        assert!(!ledger.mark_ready("b"), "a failed key is not silently upgraded");
        assert!(!ledger.mark_ready("unselected"));
        let s = ledger.summary();
        assert_eq!((s.selected, s.pending, s.ready, s.failed), (4, 2, 1, 1));
    }

    #[test]
    fn the_hold_cannot_close_before_enumeration_even_with_nothing_pending() {
        let mut ledger = PrewarmLedger::new();
        assert!(!ledger.blocks_hold(), "an unengaged ledger never gates the hold");
        ledger.register_selected(keys(&["a"]), 0);
        assert!(ledger.mark_ready("a"));
        assert_eq!(ledger.pending_count(), 0);
        assert!(!ledger.can_close_hold() && ledger.blocks_hold());
        assert!(!ledger.summary().complete);
        ledger.mark_enumeration_complete();
        assert!(ledger.can_close_hold() && !ledger.blocks_hold());
        assert!(ledger.summary().complete);

        let mut empty = PrewarmLedger::new();
        empty.register_selected(Vec::new(), 0);
        empty.mark_enumeration_complete();
        let s = empty.summary();
        assert!(empty.can_close_hold() && s.engaged && !s.complete, "an empty bootstrap never passes");
    }

    #[test]
    fn all_ready_without_defects_is_complete() {
        let ledger = ready_ledger(&["a", "b", "c"], 0);
        let s = ledger.summary();
        assert!(ledger.can_close_hold());
        assert!(s.complete && s.enumeration_complete && !s.timed_out);
        assert_eq!((s.selected, s.pending, s.ready, s.failed, s.reconciliation_defects), (3, 0, 3, 0, 0));
        assert!(s.incomplete_keys.is_empty());
    }

    #[test]
    fn failure_timeout_eviction_or_defects_close_the_hold_incomplete() {
        let mut failed = PrewarmLedger::new();
        failed.register_selected(keys(&["a", "b"]), 0);
        failed.mark_enumeration_complete();
        failed.mark_ready("a");
        assert!(failed.mark_failed("b", KeyFailureReason::AliasIdentityMismatch));
        let s = failed.summary();
        assert!(failed.can_close_hold() && !s.complete);
        assert_eq!((s.ready, s.failed, s.pending), (1, 1, 0));
        assert_eq!(s.incomplete_keys, [("b".into(), KeyReadiness::Failed(KeyFailureReason::AliasIdentityMismatch))]);

        let mut timed = PrewarmLedger::new();
        timed.register_selected(keys(&["a", "b", "c"]), 0);
        timed.mark_ready("b");
        assert!(timed.blocks_hold());
        timed.mark_timed_out();
        let s = timed.summary();
        assert!(timed.can_close_hold() && !timed.blocks_hold(), "a timeout ends the hold even before enumeration");
        assert!(!s.complete && s.timed_out && !s.enumeration_complete);
        assert_eq!((s.selected, s.ready, s.failed, s.pending), (3, 1, 2, 0));
        let timed_out = KeyReadiness::Failed(KeyFailureReason::TimedOut);
        assert_eq!(s.incomplete_keys, [("a".into(), timed_out), ("c".into(), timed_out)]);

        let mut evicted = ready_ledger(&["a", "b"], 0);
        assert!(evicted.mark_evicted("a"));
        assert!(!evicted.mark_evicted("a"));
        let s = evicted.summary();
        assert!(evicted.can_close_hold() && !s.complete);
        assert_eq!((s.ready, s.failed), (1, 1));
        assert_eq!(s.incomplete_keys, [("a".into(), KeyReadiness::Failed(KeyFailureReason::Evicted))]);

        let defects = ready_ledger(&["a"], 2);
        let s = defects.summary();
        assert!(defects.can_close_hold() && !s.complete);
        assert_eq!((s.ready, s.failed, s.reconciliation_defects), (1, 0, 2));
    }

    #[test]
    fn the_gated_close_waits_on_an_engaged_ledger_and_times_out_incomplete() {
        let queue = Mutex::new(());
        let available = Condvar::new();
        let hold = AtomicBool::new(true);
        let boot = BootBatch::new();
        let ledger = Mutex::new(PrewarmLedger::new());
        let wakes = AtomicU64::new(0);
        let wake = || {
            wakes.fetch_add(1, Ordering::Relaxed);
        };
        assert_eq!(try_close_hold_gated_in(&queue, &available, &hold, &boot, Some(&ledger), false, wake), HoldClose::Closed);
        assert!(!hold.load(Ordering::Acquire), "an unengaged ledger keeps the legacy close");

        hold.store(true, Ordering::Release);
        ledger.lock().unwrap().register_selected(keys(&["a", "b"]), 0);
        ledger.lock().unwrap().mark_enumeration_complete();
        let p = crate::pipeline::interface::tests::pending(Vec::new(), None);
        boot.join(&p, QUEUED, true);
        assert_eq!(try_close_hold_gated_in(&queue, &available, &hold, &boot, Some(&ledger), false, wake), HoldClose::Refused);
        boot.leave(&p);
        assert_eq!(
            try_close_hold_gated_in(&queue, &available, &hold, &boot, Some(&ledger), false, wake),
            HoldClose::AwaitingLedger
        );
        assert!(hold.load(Ordering::Acquire));
        assert_eq!(wakes.load(Ordering::Relaxed), 1);

        ledger.lock().unwrap().mark_ready("a");
        assert_eq!(try_close_hold_gated_in(&queue, &available, &hold, &boot, Some(&ledger), true, wake), HoldClose::Closed);
        assert!(!hold.load(Ordering::Acquire));
        assert_eq!(wakes.load(Ordering::Relaxed), 2);
        let s = ledger.lock().unwrap().summary();
        assert!(!s.complete && s.timed_out);
        assert_eq!((s.selected, s.ready, s.failed, s.pending), (2, 1, 1, 0));
    }

    #[test]
    fn a_stuck_listing_holds_until_the_startup_deadline_then_closes_incomplete() {
        let queue = Mutex::new(());
        let available = Condvar::new();
        let hold = AtomicBool::new(true);
        let boot = BootBatch::new();
        let ledger = Mutex::new(PrewarmLedger::new());
        let close = |timed_out| {
            try_close_startup_hold_in(&queue, &available, &hold, &boot, Some(&ledger), false, timed_out, || {})
        };
        assert_eq!(close(false), HoldClose::Refused, "the listing is not queued yet");
        assert!(hold.load(Ordering::Acquire));
        assert!(!ledger.lock().unwrap().summary().engaged);

        assert_eq!(close(true), HoldClose::Closed, "the startup deadline closes a hung listing");
        assert!(!hold.load(Ordering::Acquire));
        let s = ledger.lock().unwrap().summary();
        assert!(s.engaged && s.timed_out && !s.enumeration_complete && !s.complete, "{s:?}");
        assert_eq!((s.selected, s.pending), (0, 0));

        ledger.lock().unwrap().register_selected(keys(&["exec:late"]), 0);
        ledger.lock().unwrap().mark_enumeration_complete();
        let s = ledger.lock().unwrap().summary();
        assert!(!s.complete && s.timed_out);
        assert_eq!((s.selected, s.pending, s.failed), (1, 0, 1), "a key selected after the deadline missed it");
        assert!(!ledger.lock().unwrap().mark_ready("exec:late"));
    }

    #[test]
    fn a_stuck_boot_worker_holds_until_the_startup_deadline_then_times_out_its_keys() {
        let queue = Mutex::new(());
        let available = Condvar::new();
        let hold = AtomicBool::new(true);
        let boot = BootBatch::new();
        let ledger = Mutex::new(PrewarmLedger::new());
        ledger.lock().unwrap().register_selected(keys(&["exec:done", "exec:stuck", "stage-pre:lib"]), 0);
        ledger.lock().unwrap().mark_enumeration_complete();
        assert!(ledger.lock().unwrap().mark_ready("exec:done"));
        let stuck = crate::pipeline::interface::tests::pending(Vec::new(), None);
        boot.join(&stuck, QUEUED, true);
        assert_eq!(boot.left(), 1);
        let close = |timed_out| {
            try_close_startup_hold_in(&queue, &available, &hold, &boot, Some(&ledger), true, timed_out, || {})
        };
        assert_eq!(close(false), HoldClose::Refused, "a boot worker is still outstanding");
        assert!(hold.load(Ordering::Acquire));

        assert_eq!(close(true), HoldClose::Closed, "the startup deadline closes over a stuck worker");
        assert!(!hold.load(Ordering::Acquire));
        let s = ledger.lock().unwrap().summary();
        assert!(s.timed_out && s.enumeration_complete && !s.complete, "{s:?}");
        assert_eq!((s.selected, s.ready, s.failed, s.pending), (3, 1, 2, 0));
        let timed_out = KeyReadiness::Failed(KeyFailureReason::TimedOut);
        assert_eq!(s.incomplete_keys, [("exec:stuck".into(), timed_out), ("stage-pre:lib".into(), timed_out)]);
        assert!(!ledger.lock().unwrap().mark_ready("exec:stuck"), "a late finish never upgrades a timed-out key");
        boot.leave(&stuck);
    }

    #[test]
    fn the_startup_deadline_runs_from_hold_start_and_the_ledger_deadline_from_its_wait() {
        let start = Instant::now();
        let limit = Duration::from_secs(600);
        assert!(!hold_timed_out(start, limit, None, start + Duration::from_secs(599)));
        assert!(hold_timed_out(start, limit, None, start + limit), "listing and boot never stretch the deadline");
        let ledger_at = start + Duration::from_secs(100);
        assert!(!hold_timed_out(start, limit, Some(ledger_at), start + Duration::from_secs(99)));
        assert!(hold_timed_out(start, limit, Some(ledger_at), ledger_at));
    }

    #[test]
    fn a_retained_executable_released_early_is_incomplete_even_with_stages_and_warm_only_ready() {
        let mut ledger = PrewarmLedger::new();
        ledger.register_with_obligation(
            [
                ("exec:cs".to_owned(), KeyObligation::RetainedExecutable),
                ("exec:drawn".to_owned(), KeyObligation::RetainedExecutable),
                ("stage-pre:a".to_owned(), KeyObligation::DurableStage),
                ("exec:undrawn".to_owned(), KeyObligation::WarmOnly),
            ],
            0,
        );
        assert!(!ledger.join_with_obligation("exec:undrawn", KeyObligation::RetainedExecutable));
        assert!(!ledger.join_key("exec:undrawn"), "a rejoin never changes the first obligation");
        ledger.mark_enumeration_complete();

        assert!(!ledger.mark_stage_ready("exec:cs"), "a stage library never readies an executable");
        assert!(!ledger.mark_retained_ready("stage-pre:a"));
        assert!(ledger.mark_stage_ready("stage-pre:a"));
        assert!(ledger.mark_warm_only_ready("exec:undrawn"));
        assert!(ledger.mark_retained_ready("exec:drawn"));
        assert!(ledger.mark_warm_only_ready("exec:cs"), "a retained executable released after warm fails");
        assert!(!ledger.blocks_hold(), "every key settled: the hold may close, incomplete");
        let s = ledger.summary();
        assert!(!s.complete);
        assert_eq!((s.retained_selected, s.retained_ready), (2, 1));
        assert_eq!((s.stage_selected, s.stage_ready), (1, 1));
        assert_eq!((s.warm_only_selected, s.warm_only_ready), (1, 1));
        assert_eq!(s.incomplete_keys, [("exec:cs".into(), KeyReadiness::Failed(KeyFailureReason::Evicted))]);

        assert!(!ledger.mark_evicted("exec:undrawn"), "a released warm-only key stays ready");
        assert!(!ledger.mark_evicted("stage-pre:a"), "a persisted stage stays ready");
        assert!(ledger.mark_evicted("exec:drawn"), "a retained handle let go before handoff fails");
        let s = ledger.summary();
        assert!(!s.complete);
        assert_eq!((s.ready, s.failed, s.retained_ready, s.stage_ready, s.warm_only_ready), (2, 2, 0, 1, 1));

        let mut inferred = PrewarmLedger::new();
        inferred.register_selected(keys(&["exec:a", "stage-frag:b", "plain"]), 0);
        let s = inferred.summary();
        assert_eq!((s.retained_selected, s.stage_selected, s.warm_only_selected), (2, 1, 0));
    }
}

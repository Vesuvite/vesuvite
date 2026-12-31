#[allow(unused_imports)]
use super::*;

/// Steady and menu-hold pipeline worker counts, overridable via `VSV_PRELOAD_THREADS` / `VSV_PRELOAD_CPU`.
pub(super) fn worker_count() -> (usize, usize) {
    let available = std::thread::available_parallelism().map_or(4, |n| n.get());
    let (background, logical) = crate::ccd::worker_processors(available);
    let ram_gib = total_ram_gib();
    let default = default_workers_for(background, ram_gib);
    let env_val = std::env::var("VSV_PRELOAD_THREADS")
        .or_else(|_| std::env::var("VSV_PRELOAD_CPU"))
        .ok();
    let asked = match env_val.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("low") => Some((logical / 4).max(1)),
        Some("medium" | "med") => Some((logical / 2).max(2)),
        Some("high") => Some((logical * 3 / 4).clamp(2, 24)),
        Some("max" | "full") => Some(logical.clamp(2, 64)),
        Some(n) => n.parse::<usize>().ok().map(|v| v.clamp(1, 64)),
        None => None,
    };
    let (workers, while_held) = match asked {
        Some(n) => (n, n),
        #[cfg(target_os = "linux")]
        None => (default, linux_hold_workers_for(logical, ram_gib)),
        #[cfg(not(target_os = "linux"))]
        None => (default, hold_workers_for(logical, ram_gib)),
    };
    tracing::info!(workers, while_held, logical, background, ram_gib = ?ram_gib, "host pipeline workers: started");
    (workers, while_held)
}

/// Installed physical RAM in GiB (rounded down), or `None` if unavailable.
#[cfg(windows)]
pub(super) fn total_ram_gib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut mem = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..unsafe { std::mem::zeroed() }
    };
    // SAFETY: `dwLength` is initialized to the struct's exact size.
    if unsafe { GlobalMemoryStatusEx(&mut mem) } != 0 && mem.ullTotalPhys > 0 {
        Some(mem.ullTotalPhys >> 30)
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
pub(super) fn total_ram_gib() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: u64 = text
        .lines()
        .find_map(|l| l.strip_prefix("MemTotal:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some(kib >> 20)
}

/// Default steady worker count scaled to CPU threads and capped by physical RAM.
pub(super) fn default_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    let cpu_target = (logical * 3 / 4).clamp(2, 24);
    cpu_target.min(memory_cap(ram_gib)).max(2)
}

/// The most workers a PC's memory lets compile at once.
pub(super) fn memory_cap(ram_gib: Option<u64>) -> usize {
    // (A PC sold with n GiB reports a little under it: 31 for 32.)
    match ram_gib {
        Some(gb) if gb <= 16 => 4,
        Some(gb) if gb <= 24 => 6,
        Some(gb) if gb <= 32 => 12,
        Some(gb) if gb <= 64 => 16,
        Some(_) => 24,
        None => 8,
    }
}

/// Menu-hold worker count: up to 24 logical processors bounded by [`memory_cap`].
pub(super) fn hold_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    logical.clamp(2, 24).min(memory_cap(ram_gib)).max(default_workers_for(logical, ram_gib))
}

/// The most workers a Linux host's memory lets compile at once: about 2 GiB each after a 12 GiB reserve.
#[cfg(target_os = "linux")]
pub(super) fn linux_memory_cap(ram_gib: Option<u64>) -> usize {
    ram_gib.map_or(8, |r| (r.saturating_sub(12) / 2).clamp(2, 64) as usize)
}

/// [`hold_workers_for`] on Linux: up to 64 workers, bounded by [`linux_memory_cap`], never below the steady count.
#[cfg(target_os = "linux")]
pub(super) fn linux_hold_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    logical.clamp(2, 64).min(linux_memory_cap(ram_gib)).max(default_workers_for(logical, ram_gib))
}

/// Whether extra menu-hold worker `index` exits once the hold ends.
pub(super) fn leaves(index: usize, steady: usize, holding: bool) -> bool {
    index >= steady && !holding
}

/// Optional pipeline worker stack size (`VSV_WORKER_STACK_MB`; 64 MiB default under Wine).
pub(super) fn worker_stack() -> Option<usize> {
    let mb = std::env::var("VSV_WORKER_STACK_MB").ok().and_then(|v| v.trim().parse::<usize>().ok());
    match mb {
        Some(0) => None,
        Some(mb) => Some(mb.min(1024) << 20),
        None => crate::host::on_wine().then_some(64 << 20),
    }
}

/// Decrements [`WORKERS`] and wakes progress when a worker thread exits or unwinds.
struct WorkerThreadGuard;

impl Drop for WorkerThreadGuard {
    fn drop(&mut self) {
        WORKERS.fetch_sub(1, Ordering::Relaxed);
        wake_done();
    }
}

/// Completes accounting, cleanup, and waiter wakeups for a claimed pipeline job even on unwind.
pub(super) struct ClaimedJobGuard<'a> {
    job: &'a Pending,
    busy_counter: &'static AtomicU64,
    busy_entered: bool,
    from_worker: bool,
    accounting: ClaimAccounting,
    completed: bool,
    claim_gen: u64,
}

impl<'a> ClaimedJobGuard<'a> {
    #[cfg(test)]
    pub(super) fn for_worker(job: &'a Pending) -> Self {
        Self::for_worker_with(job, ClaimAccounting::Normal)
    }

    pub(super) fn for_worker_with(job: &'a Pending, accounting: ClaimAccounting) -> Self {
        Self {
            job,
            busy_counter: &BUSY,
            busy_entered: false,
            from_worker: true,
            accounting,
            completed: false,
            claim_gen: job.claim_gen.load(Ordering::Acquire),
        }
    }

    pub(super) fn for_inline(job: &'a Pending) -> Self {
        Self {
            job,
            busy_counter: &HERE_NOW,
            busy_entered: false,
            from_worker: false,
            accounting: ClaimAccounting::Normal,
            completed: false,
            claim_gen: job.claim_gen.load(Ordering::Acquire),
        }
    }

    /// Gives back what the claim took: a normal job's waiting count, or an optional restore's own admission count.
    fn retire_accounting(&self) {
        match self.accounting {
            ClaimAccounting::Normal => finished_inner(self.from_worker),
            ClaimAccounting::DeferredStage => {}
            ClaimAccounting::OptionalRestore => {
                RESTORE_WAITING.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }

    pub(super) fn enter_busy(&mut self) {
        if !self.busy_entered {
            self.busy_counter.fetch_add(1, Ordering::Relaxed);
            self.busy_entered = true;
        }
    }

    pub(super) fn leave_busy(&mut self) {
        if self.busy_entered {
            self.busy_counter.fetch_sub(1, Ordering::Relaxed);
            self.busy_entered = false;
        }
    }

    pub(super) fn finish_normal(mut self) {
        self.leave_busy();
        self.completed = true;
        self.retire_accounting();
    }
}

impl Drop for ClaimedJobGuard<'_> {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        let (same_claim, published_terminal) = self.job.terminalize_claim(self.claim_gen);
        if same_claim {
            self.job.release_code_refs(&PREWARM_CODE);
            self.job.fail_frag_group_if_unfinished();
            BOOT.leave(self.job);
        }
        self.leave_busy();
        self.retire_accounting();
        if published_terminal {
            wake_done();
        }
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.as_str()
    } else {
        "non-string panic payload"
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WorkerRole {
    Shared,
    Foreground,
    Background,
}

pub(super) struct WorkerSchedule {
    index: usize,
    steady: usize,
    holding: bool,
    raised: Option<bool>,
    spread: Option<bool>,
    /// Its allocator gave back what the start left ([`super::super::final_code`]).
    collected: bool,
}

impl WorkerSchedule {
    pub(super) fn new(index: usize, steady: usize) -> Self {
        Self { index, steady, holding: false, raised: None, spread: None, collected: false }
    }

    pub(super) fn role(&self) -> WorkerRole {
        if !cfg!(target_os = "linux") {
            return WorkerRole::Shared;
        }
        if self.index == 0 {
            return if self.holding || self.steady == 1 { WorkerRole::Shared } else { WorkerRole::Foreground };
        }
        // An unprivileged Linux worker cannot restore its priority after increasing nice.
        if self.raised == Some(false) || !self.holding || (self.index >= self.steady && !raise_in_hold()) {
            WorkerRole::Background
        } else {
            WorkerRole::Shared
        }
    }

    pub(super) fn apply(&mut self, requested: bool) {
        let normal = if cfg!(target_os = "linux") {
            self.role() != WorkerRole::Background
        } else {
            requested || raised_now(self.holding, raise_in_hold())
        };
        let whole = self.holding || (requested && normal);
        if self.spread != Some(whole) {
            self.spread = Some(whole);
            crate::ccd::pin_worker_thread(whole);
        }
        if self.raised == Some(normal) {
            return;
        }
        self.raised = Some(normal);
        #[cfg(windows)]
        // SAFETY: only the calling thread's priority changes.
        unsafe {
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL,
            };
            let priority = if normal { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_BELOW_NORMAL };
            SetThreadPriority(GetCurrentThread(), priority);
        }
        #[cfg(target_os = "linux")]
        if !normal {
            crate::os::set_below_normal_priority();
        }
    }
}

/// How the workers' threads are called, before their number.
pub(in crate::pipeline) const WORKER_NAME: &str = "vesuvite-pipelines-";

/// Starts the workers ([`worker_count`]) on first use.
pub(super) fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = 0;
        let (steady, while_held) = worker_count();
        for _ in 0..while_held {
            let i = running;
            let mut builder = std::thread::Builder::new().name(format!("{WORKER_NAME}{i}"));
            if let Some(stack) = worker_stack() {
                builder = builder.stack_size(stack);
            }
            WORKERS.fetch_add(1, Ordering::Relaxed);
            let spawned = builder.spawn(move || {
                let _worker = WorkerThreadGuard;
                let mut schedule = WorkerSchedule::new(i, steady);
                loop {
                    let asked = Instant::now();
                    let (p, accounting, background) = match next_work_for_worker(&mut schedule) {
                        None => return,
                        Some(WorkerNext::QuadFrag(qjob, background)) => {
                            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                let _background = background;
                                schedule.apply(false);
                                make_quad_frag(&qjob);
                            }));
                            if let Err(payload) = result {
                                let panic = panic_message(&*payload);
                                tracing::error!(worker = i, pso = %qjob.base.key(), panic, "host pipeline worker panicked while making a quad fragment library");
                            }
                            continue;
                        }
                        Some(WorkerNext::Pipeline(p, accounting, background)) => (p, accounting, background),
                    };
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _background = background;
                        let mut job = ClaimedJobGuard::for_worker_with(&p, accounting);
                        p.maker.store(MAKER_WORKER, Ordering::Release);
                        schedule.apply(_background.is_none());
                        let began = Instant::now();
                        job.enter_busy();
                        super::super::blobs::for_job(&p.title_waiting, &p.waited_in_play, || p.make());
                        job.leave_busy();
                        drop(_background);
                        let ns = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
                        WORKER_NS[0].fetch_add(ns(began - asked), Ordering::Relaxed);
                        WORKER_NS[1].fetch_add(ns(began.elapsed()), Ordering::Relaxed);
                        job.finish_normal();
                    }));
                    if let Err(payload) = result {
                        let panic = panic_message(&*payload);
                        tracing::error!(worker = i, pso = %p.key(), panic, "host pipeline worker panicked while making pipeline");
                    }
                }
            });
            if let Err(e) = spawned {
                WORKERS.fetch_sub(1, Ordering::Relaxed);
                tracing::warn!(error = %e, "host pipeline workers: one not started");
            } else {
                running += 1;
            }
        }
        running > 0
    })
}

/// Workers making a background (unasked) pipeline now, counted under `QUEUE`.
pub(super) static BACKGROUND_BUSY: AtomicUsize = AtomicUsize::new(0);

/// A worker's claim on one background pipeline; wakes parked workers on drop.
pub(super) struct BackgroundGuard;

impl Drop for BackgroundGuard {
    fn drop(&mut self) {
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        BACKGROUND_BUSY.fetch_sub(1, Ordering::AcqRel);
        AVAILABLE.notify_all();
    }
}

/// Whether a worker parks instead of taking a background pipeline: title not held, a foreground burst on, and busy background workers at a quarter of `steady` (at least one).
pub(super) fn should_yield_background(holding: bool, foreground: u64, busy: usize, steady: usize) -> bool {
    !holding && foreground > 0 && busy >= (steady / 4).max(1)
}

pub(super) fn prewarm_in_play_asked(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

pub(super) fn prewarm_in_play() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| prewarm_in_play_asked(std::env::var("VSV_PREWARM_IN_PLAY").ok().as_deref()))
}

pub(super) fn preload_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| preload_asked(std::env::var("VSV_PRELOAD").ok().as_deref()))
}

/// Tri-state `VSV_PRELOAD_PIPELINES`: explicit on, explicit off, or unset/unrecognized.
pub(crate) fn parse_preload_override(value: Option<&str>) -> Option<bool> {
    match value?.trim_ascii().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

/// The one startup prewarm scope: `VSV_PRELOAD` forces full, native Windows keeps full, Linux/Wine is full unless explicitly opted out.
pub(crate) fn resolve_prewarm_scope(
    linux_or_wine: bool,
    preload_exit: Option<&str>,
    preload_pipelines: Option<&str>,
) -> super::GplPrewarmScope {
    if preload_asked(preload_exit) || !linux_or_wine || parse_preload_override(preload_pipelines) != Some(false) {
        super::GplPrewarmScope::FullCorpus
    } else {
        super::GplPrewarmScope::BoundedStartup
    }
}

pub(crate) fn current_prewarm_scope() -> super::GplPrewarmScope {
    static SCOPE: OnceLock<super::GplPrewarmScope> = OnceLock::new();
    *SCOPE.get_or_init(|| {
        resolve_prewarm_scope(
            super::is_linux_or_wine(),
            std::env::var("VSV_PRELOAD").ok().as_deref(),
            std::env::var("VSV_PRELOAD_PIPELINES").ok().as_deref(),
        )
    })
}

pub(super) fn preload_pipelines_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_preload_override(std::env::var("VSV_PRELOAD_PIPELINES").ok().as_deref()) == Some(true))
}

/// Whether undrawn background prewarm keeps running in play: explicit preload anywhere, or a full Linux/Wine scope; native Windows is unchanged.
pub(super) fn full_corpus_prewarm_asked(
    linux_or_wine: bool,
    preload: bool,
    preload_pipelines: bool,
    scope: super::GplPrewarmScope,
) -> bool {
    preload || preload_pipelines || (linux_or_wine && scope == super::GplPrewarmScope::FullCorpus)
}

pub(super) fn full_corpus_prewarm_enabled() -> bool {
    full_corpus_prewarm_asked(
        super::is_linux_or_wine(),
        preload_enabled(),
        preload_pipelines_enabled(),
        current_prewarm_scope(),
    )
}

/// Whether startup skips the trusted-undrawn first-draw deferral: `VSV_PRELOAD=1` anywhere, a full Linux/Wine scope, or explicit `VSV_PRELOAD_PIPELINES=1` on native Windows, whose `FullCorpus` scope alone keeps deferring.
pub(crate) fn bypass_trusted_undrawn_deferral(
    linux_or_wine: bool,
    preload_exit: Option<&str>,
    preload_pipelines: Option<&str>,
) -> bool {
    full_corpus_prewarm_asked(
        linux_or_wine,
        preload_asked(preload_exit),
        parse_preload_override(preload_pipelines) == Some(true),
        resolve_prewarm_scope(linux_or_wine, preload_exit, preload_pipelines),
    )
}

/// [`bypass_trusted_undrawn_deferral`] for this process's platform and environment, read once.
pub(crate) fn current_bypass_trusted_undrawn_deferral() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        bypass_trusted_undrawn_deferral(
            super::is_linux_or_wine(),
            std::env::var("VSV_PRELOAD").ok().as_deref(),
            std::env::var("VSV_PRELOAD_PIPELINES").ok().as_deref(),
        )
    })
}

// Low-priority un-drawn graphics prewarm pauses in 3D play so workers sleep at 0% CPU while hot/compute/on-demand still run.
pub(super) fn allow_undrawn_background(
    holding: bool,
    at_phases: bool,
    preload: bool,
    prewarm_in_play: bool,
) -> bool {
    holding || at_phases || preload || prewarm_in_play
}

pub(super) fn allow_undrawn_now() -> bool {
    allow_undrawn_background(
        holding_input(),
        AT_PHASES.load(Ordering::Acquire),
        full_corpus_prewarm_enabled(),
        prewarm_in_play(),
    )
}

/// What a worker makes next, with the guard of a background claim.
pub(super) enum WorkerNext {
    Pipeline(Arc<Pending>, ClaimAccounting, Option<BackgroundGuard>),
    QuadFrag(QuadFragJob, Option<BackgroundGuard>),
}

/// Under the queue lock: the work a worker takes next and whether it is background; `None` when the worker retires. Parks until some is allowed.
#[allow(clippy::too_many_arguments)]
pub(super) fn next_work_for_worker_in(
    queue_lock: &Mutex<Queue>,
    available: &Condvar,
    schedule: &mut WorkerSchedule,
    is_holding: impl Fn() -> bool,
    foreground: &AtomicU64,
    background_busy: &AtomicUsize,
    allow_undrawn_for: impl Fn(bool) -> bool,
    sync_undrawn: impl Fn(u64),
) -> Option<(WorkerPop, bool)> {
    let (index, steady) = (schedule.index, schedule.steady);
    let mut queue = queue_lock.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let holding = is_holding();
        schedule.holding = holding;
        let role = schedule.role();
        let in_hold = HOLD.load(Ordering::Acquire);
        if leaves(index, steady, holding) {
            if queue.has_pending_in(in_hold) {
                wake_makers(available);
            }
            return None;
        }
        if let Some(p) = queue.pop_requested_for(role != WorkerRole::Background) {
            return Some((WorkerPop::Pipeline(p, ClaimAccounting::Normal), false));
        }
        let busy = background_busy.load(Ordering::Acquire);
        let waiting = foreground.load(Ordering::Acquire);
        let allow_undrawn = allow_undrawn_for(holding);
        let can_start_background = role != WorkerRole::Foreground || WORKERS.load(Ordering::Acquire) == 1;
        if can_start_background && !should_yield_background(holding, waiting, busy, steady) {
            let work = queue.pop_background_work(allow_undrawn, in_hold).or_else(|| {
                let cap = if holding { steady.saturating_sub(1) } else { (steady / 4).max(1) };
                (index != 0 && waiting == 0 && busy < cap)
                    .then(|| queue.pop_deferred_stage())
                    .flatten()
            });
            if let Some(work) = work {
                sync_undrawn(queue.undrawn);
                background_busy.fetch_add(1, Ordering::AcqRel);
                return Some((work, true));
            }
        }
        if super::super::final_code::collect_due(&mut schedule.collected) {
            drop(queue);
            super::super::final_code::collect_here(WORKERS.load(Ordering::Acquire));
            queue = queue_lock.lock().unwrap_or_else(|e| e.into_inner());
            continue;
        }
        let eligible = usize::from(index < steady && role != WorkerRole::Background);
        *queue.idle_count_for(index) += eligible;
        queue = available.wait(queue).unwrap_or_else(|e| e.into_inner());
        *queue.idle_count_for(index) -= eligible;
    }
}

/// [`next_work_for_worker_in`] for a pipeline-only queue, as the worker tests drive it.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn next_for_worker_in(
    queue_lock: &Mutex<Queue>,
    available: &Condvar,
    index: usize,
    steady: usize,
    is_holding: impl Fn() -> bool,
    foreground: &AtomicU64,
    background_busy: &AtomicUsize,
    allow_undrawn_for: impl Fn(bool) -> bool,
    sync_undrawn: impl Fn(u64),
) -> Option<(Arc<Pending>, bool)> {
    let (work, background) = next_work_for_worker_in(
        queue_lock,
        available,
        &mut WorkerSchedule::new(index, steady),
        is_holding,
        foreground,
        background_busy,
        allow_undrawn_for,
        sync_undrawn,
    )?;
    match work {
        WorkerPop::Pipeline(p, _) => Some((p, background)),
        WorkerPop::QuadFrag(_) => panic!("a pipeline-only test queue listed a quad fragment job"),
    }
}

/// The work a worker makes next: retires menu-only workers once hold closes, else takes requested, hot/compute/restore, allowed undrawn, or quad fragment work.
pub(super) fn next_work_for_worker(schedule: &mut WorkerSchedule) -> Option<WorkerNext> {
    let (work, is_background) = next_work_for_worker_in(
        &QUEUE,
        &AVAILABLE,
        schedule,
        holding_input,
        &FOREGROUND,
        &BACKGROUND_BUSY,
        |holding| {
            allow_undrawn_background(
                holding,
                AT_PHASES.load(Ordering::Acquire),
                full_corpus_prewarm_enabled(),
                prewarm_in_play(),
            )
        },
        sync_undrawn_count,
    )?;
    let background = is_background.then(|| BackgroundGuard);
    Some(match work {
        WorkerPop::Pipeline(p, accounting) => WorkerNext::Pipeline(p, accounting, background),
        WorkerPop::QuadFrag(job) => WorkerNext::QuadFrag(job, background),
    })
}

/// Stored (`QUAD_FRAG_STORED`) and not-stored (`QUAD_FRAG_NOT_STORED`) outcomes of the quad fragment libraries workers made.
pub(super) static QUAD_FRAG_STORED: AtomicU64 = AtomicU64::new(0);
pub(super) static QUAD_FRAG_NOT_STORED: AtomicU64 = AtomicU64::new(0);

/// Makes and stores a quad variant's fragment library under the alias the admission took, unless the variant is left out.
pub(super) fn make_quad_frag(job: &QuadFragJob) {
    if job.base.is_quad_refused() {
        return;
    }
    let Some(graphics) = job.base.graphics.as_deref() else {
        return;
    };
    let res = HostPipeline::precompile_frag(&job.base.shaders, graphics, true, &[&job.alias]);
    if res.is_some_and(|r| r.binary_key.is_some()) {
        QUAD_FRAG_STORED.fetch_add(1, Ordering::Relaxed);
    } else {
        QUAD_FRAG_NOT_STORED.fetch_add(1, Ordering::Relaxed);
    }
    tracing::debug!(
        pso = %job.base.key(),
        stored = QUAD_FRAG_STORED.load(Ordering::Relaxed),
        not_stored = QUAD_FRAG_NOT_STORED.load(Ordering::Relaxed),
        "pipeline: a quad fragment library made"
    );
}

/// Whether workers run at normal priority during menu hold (`VSV_PIPELINE_HOLD_PRIORITY=normal|below`).
pub(super) fn raise_in_hold() -> bool {
    static RAISE: OnceLock<bool> = OnceLock::new();
    *RAISE.get_or_init(|| parse_raise_in_hold(std::env::var("VSV_PIPELINE_HOLD_PRIORITY").ok().as_deref()))
}

pub(super) fn parse_raise_in_hold(value: Option<&str>) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("normal" | "1") => true,
        Some("below" | "below_normal" | "0") => false,
        _ => RAISE_IN_HOLD_DEFAULT,
    }
}

pub(super) const RAISE_IN_HOLD_DEFAULT: bool = cfg!(target_os = "linux");

/// Whether a worker runs at normal priority for the pipeline it makes next.
pub(super) fn raised_now(holding: bool, raise_in_hold: bool) -> bool {
    holding && raise_in_hold
}

/// Cumulative worker waiting and making nanoseconds since start, read by [`say_drained`].
pub(super) static WORKER_NS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The most pipelines waiting at once since the workers last ran out.
pub(super) static PEAK: AtomicU64 = AtomicU64::new(0);

/// Logs pipeline worker summary and flushes blobs after a batch of 10 or more drains.
pub(super) fn say_drained() {
    use super::super::blobs::{LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        super::super::blobs::flush_now_async();
        let (from_blob, compiled) = super::super::blobs::in_play_counts();
        let (warm_count, warm_ns) = super::super::blobs::in_play_warm_stats();
        let kept = super::super::kept();
        tracing::debug!(
            translations_kept = kept[2],
            translation_bytes = kept[3],
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed),
            created_in_play = from_blob.n + compiled.n,
            created_in_play_from_blob = from_blob.n,
            from_blob_driver_ms = format_args!("{:.1}", from_blob.total_ms),
            from_blob_longest_ms = format_args!("{:.1}", from_blob.longest_ms),
            created_in_play_compiled = compiled.n,
            compiled_driver_ms = format_args!("{:.1}", compiled.total_ms),
            compiled_longest_ms = format_args!("{:.1}", compiled.longest_ms),
            in_play_warm_count = warm_count,
            in_play_warm_ms = format_args!("{:.1}", warm_ns as f64 / 1e6),
            blocked_ms_total = format_args!("{:.3}", blocked_ms()),
            kept_for_draws = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
            kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
            released_unasked = RELEASED.load(Ordering::Relaxed),
            not_made_blob_on_disk = super::super::blobs::PASSED_OVER.load(Ordering::Relaxed),
            lasting_waits_kept = KEPT[0].load(Ordering::Relaxed),
            lasting_waits_lost = KEPT[1].load(Ordering::Relaxed),
            lasting_wait_ms = KEPT_MS.load(Ordering::Relaxed),
            created_graphics = CREATED[0].load(Ordering::Relaxed),
            created_compute = CREATED[1].load(Ordering::Relaxed),
            short_wait_episodes = SHORT[0].load(Ordering::Relaxed),
            short_wait_episode_ms = SHORT[1].load(Ordering::Relaxed),
            watchdog_feeds = FEEDS.load(Ordering::Relaxed),
            resident_gb = format_args!("{:.1}", crate::host::private_resident() as f64 / 1e9),
            workers_waiting_s = WORKER_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            workers_making_s = WORKER_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            translating_s = super::super::TRANSLATION_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            waiting_for_translations_s =
                super::super::TRANSLATION_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            "host pipelines: all made"
        );
        tracing::debug!("{}", super::super::interface::log_line());
    }
}

/// Breakable-glass alpha prepass pixel shader skipped on Windows AMD unless `VSV_AMD_GLASS_PREPASS=1`.
pub(super) const AMD_GLASS_PREPASS: &str = "cad3ecfdcdcf2a7d";

/// Parses `VSV_LEAVE_OUT` hashes (with an optional `0x` prefix) and invalid entries.
pub(super) fn parse_leave_out(value: Option<&str>) -> (Vec<String>, Vec<String>) {
    let mut hashes = Vec::new();
    let mut invalid = Vec::new();
    for raw in value.unwrap_or_default().split(',') {
        let token = raw.trim();
        if token.is_empty() {
            continue;
        }
        let hash = token
            .strip_prefix("0x")
            .or_else(|| token.strip_prefix("0X"))
            .unwrap_or(token)
            .to_ascii_lowercase();
        if hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            if !hashes.contains(&hash) {
                hashes.push(hash);
            }
        } else {
            invalid.push(token.to_owned());
        }
    }
    (hashes, invalid)
}

/// Shader hashes whose pipelines are skipped via `VSV_LEAVE_OUT=<hash>[,...]`.
pub(super) fn leave_out() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let value = std::env::var("VSV_LEAVE_OUT").ok();
        let (hashes, invalid) = parse_leave_out(value.as_deref());
        if !invalid.is_empty() {
            tracing::warn!(
                invalid = ?invalid,
                valid = hashes.len(),
                "VSV_LEAVE_OUT ignored invalid shader hash entries"
            );
        }
        hashes
    })
}

pub(super) fn amd_glass_left_out(shaders: &[Arc<Shader>]) -> bool {
    if !shaders.iter().any(|s| s.hash.eq_ignore_ascii_case(AMD_GLASS_PREPASS)) {
        return false;
    }
    static SKIP: OnceLock<bool> = OnceLock::new();
    *SKIP.get_or_init(|| {
        let keep = std::env::var_os("VSV_AMD_GLASS_PREPASS").is_some_and(|v| v == "1");
        glass_skip_applies(cfg!(windows), keep, || crate::host::host().is_some_and(|h| h.is_amd()))
    })
}

/// Whether the AMD glass-prepass skip applies: amdxc64 (Windows AMD) only, so RADV keeps those draws.
fn glass_skip_applies(windows: bool, keep: bool, is_amd: impl FnOnce() -> bool) -> bool {
    windows && !keep && is_amd()
}

pub(super) fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    if !leave_out().is_empty() && shaders.iter().any(|s| leave_out().contains(&s.hash)) {
        return Some("named in VSV_LEAVE_OUT");
    }
    if amd_glass_left_out(shaders) {
        return Some("AMD amdxc64 breakable-glass prepass crash workaround (VSV_AMD_GLASS_PREPASS=1 keeps it)");
    }
    None
}

/// Flushes blobs and exits when `VSV_PRELOAD=1` finishes warming listed pipelines.
pub(super) fn preload_done(made: u64) {
    finish_preload(
        made,
        || {
            super::super::blobs::save_created();
        },
        || {
            // The blobs are written by their own thread: until it has none left.
            let limit = Duration::from_secs(flush_limit_s(std::env::var("VSV_PRELOAD_FLUSH_S").ok().as_deref()));
            let began = Instant::now();
            let mut queued = super::super::blobs::queued_writes();
            while !flushed(queued, began.elapsed(), limit) {
                let settle = if queued == 0 { Duration::from_secs(1).min(limit) } else { limit };
                queued = super::super::blobs::wait_writes_change(queued, settle.saturating_sub(began.elapsed()));
            }
            super::super::blobs::queued_writes()
        },
        || {
            #[cfg(target_os = "linux")]
            {
                let _ = preload_request_end_linux();
            }
            #[cfg(not(target_os = "linux"))]
            {
                crate::backend::shutdown_backend();
                std::process::exit(0);
            }
        },
    );
}

/// Saves the created blobs, waits for the writer to drain, reports, then asks the process to end.
pub(super) fn finish_preload(
    made: u64,
    save: impl FnOnce(),
    flush: impl FnOnce() -> u64,
    end: impl FnOnce(),
) {
    save();
    let not_written = flush();
    tracing::info!(made, blobs_not_written = not_written, "pipelines: preload done, leaving");
    end();
}

/// The end request a finished preload hands the process-end coordinator.
#[cfg(target_os = "linux")]
pub(super) fn preload_end_request() -> vesuvite_win32_linux::ProcessEnd {
    vesuvite_win32_linux::ProcessEnd::terminate(0, "preload done")
}

/// Hands the process-end coordinator a finished preload's end request.
#[cfg(target_os = "linux")]
pub(super) fn preload_request_end_linux() -> vesuvite_win32_linux::EndRequested {
    vesuvite_win32_linux::request_process_end(preload_end_request())
}

pub(super) const PRELOAD_FLUSH_S: u64 = 120;

/// Whether `VSV_PRELOAD` enables a preload-only run (`1`, `on`, `true`, `yes`).
pub(super) fn preload_asked(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// `VSV_PRELOAD_FLUSH_S`'s value in seconds, [`PRELOAD_FLUSH_S`] when unset or not a number.
pub(super) fn flush_limit_s(value: Option<&str>) -> u64 {
    value.and_then(|s| s.trim().parse().ok()).unwrap_or(PRELOAD_FLUSH_S)
}

/// Whether the blob writer has drained (with a 1 s settle) or `limit` elapsed.
pub(super) fn flushed(queued: u64, waited: Duration, limit: Duration) -> bool {
    waited >= limit || (queued == 0 && waited >= Duration::from_secs(1).min(limit))
}

#[cfg(test)]
mod tests {
    use super::{
        BACKGROUND_BUSY, BootBatch, ClaimAccounting, HOT, QUEUE, QUEUED, Queue,
        RAISE_IN_HOLD_DEFAULT, REQUESTED, Shader, WorkerNext, allow_undrawn_background,
        glass_skip_applies, global_counters, next_for_worker_in, next_work_for_worker,
        prewarm_in_play_asked, should_yield_background, try_close_hold_in,
    };
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
    use std::time::Duration;
    #[cfg(target_os = "linux")]
    use super::{default_workers_for, linux_hold_workers_for};

    #[test]
    fn amd_glass_prepass_skip_is_windows_amd_only() {
        assert!(glass_skip_applies(true, false, || true));
        assert!(!glass_skip_applies(true, true, || true));
        assert!(!glass_skip_applies(true, false, || false));
        assert!(!glass_skip_applies(false, false, || true));
        assert!(!glass_skip_applies(false, false, || panic!("Linux never asks the host's vendor")));
    }

    #[test]
    fn raise_in_hold_defaults_on_only_on_linux() {
        assert_eq!(RAISE_IN_HOLD_DEFAULT, cfg!(target_os = "linux"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_hold_workers_scale_with_memory_and_threads() {
        assert_eq!(linux_hold_workers_for(32, Some(61)), 24);
        assert_eq!(linux_hold_workers_for(32, Some(31)), 12);
        assert_eq!(linux_hold_workers_for(16, Some(61)), 16);
        assert_eq!(linux_hold_workers_for(64, Some(125)), 56);
        assert_eq!(linux_hold_workers_for(64, Some(253)), 64);
        assert_eq!(linux_hold_workers_for(12, Some(15)), 4);
        assert_eq!(linux_hold_workers_for(1, None), 2);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_hold_workers_stay_between_the_steady_count_and_the_thread_cap() {
        for logical in 1..=96usize {
            for ram in [None, Some(0), Some(8), Some(15), Some(31), Some(61), Some(125), Some(253), Some(1024)] {
                let hold = linux_hold_workers_for(logical, ram);
                assert!(hold >= default_workers_for(logical, ram), "logical {logical} ram {ram:?}");
                assert!(hold <= logical.max(2).min(64), "logical {logical} ram {ram:?}");
            }
        }
    }

    #[test]
    fn yields_only_during_a_foreground_burst_with_enough_busy_workers() {
        assert!(should_yield_background(false, 1, 4, 16));
        assert!(should_yield_background(false, 3, 9, 16));
        assert!(!should_yield_background(false, 0, 16, 16));
    }

    #[test]
    fn never_yields_while_the_title_is_held() {
        for steady in 1..=16 {
            assert!(!should_yield_background(true, 5, steady, steady));
        }
    }

    #[test]
    fn keeps_a_reserve_of_a_quarter_of_the_steady_workers_at_least_one() {
        for steady in 1..=16usize {
            let reserve = (steady / 4).max(1);
            assert!(!should_yield_background(false, 1, reserve - 1, steady), "steady {steady}");
            assert!(should_yield_background(false, 1, reserve, steady), "steady {steady}");
            assert!(should_yield_background(false, 1, steady, steady), "steady {steady}");
        }
        assert_eq!((1usize / 4).max(1), 1);
        assert_eq!((16usize / 4).max(1), 4);
    }

    #[test]
    fn the_first_idle_worker_may_always_start_when_nothing_is_busy() {
        for steady in 1..=16 {
            assert!(!should_yield_background(false, 7, 0, steady));
        }
    }

    #[test]
    fn undrawn_background_prewarm_pauses_in_play_unless_opted_in() {
        assert!(!allow_undrawn_background(false, false, false, false));
        assert!(allow_undrawn_background(true, false, false, false));
        assert!(allow_undrawn_background(false, true, false, false));
        assert!(allow_undrawn_background(false, false, true, false));
        assert!(allow_undrawn_background(false, false, false, true));

        assert!(!prewarm_in_play_asked(None));
        for off in ["", "0", "false", "off", "no"] {
            assert!(!prewarm_in_play_asked(Some(off)), "{off:?}");
        }
        for on in ["1", " 1 ", "true", "TRUE", "on", "yes"] {
            assert!(prewarm_in_play_asked(Some(on)), "{on:?}");
        }
    }

    #[test]
    fn paused_undrawn_queue_still_serves_requested_hot_and_compute() {
        let mk = |stage: &'static str, hash: &str| {
            let shader = Arc::new(Shader {
                stage,
                hash: hash.to_owned(),
                container: Default::default(),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                dual_src: OnceLock::new(),
                quad_dual_src: OnceLock::new(),
                under: crate::pipeline::interface::tests::on_records(stage, &hash),
            });
            Arc::new(crate::pipeline::interface::tests::pending(vec![shader], None))
        };
        let mut queue = Queue::new();
        let undrawn = mk("vertex", "pause_undrawn_vs");
        let hot = mk("vertex", "pause_hot_vs");
        let compute = mk("compute", "pause_cs");
        let requested = mk("vertex", "pause_req_vs");

        assert_eq!(queue.push(&undrawn, QUEUED), Some(true));
        assert_eq!(queue.push(&hot, HOT), Some(true));
        assert_eq!(queue.push(&compute, QUEUED), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.undrawn, 1);

        assert!(Arc::ptr_eq(&queue.pop_requested().expect("requested"), &requested));
        assert!(Arc::ptr_eq(&queue.pop_background_with(false).expect("hot"), &hot));
        assert!(Arc::ptr_eq(&queue.pop_background_with(false).expect("compute"), &compute));
        assert!(queue.pop_background_with(false).is_none(), "undrawn graphics must stay paused in play");
        assert_eq!(queue.undrawn, 1);

        // An on-demand draw promoting a paused undrawn entry wakes immediately and decrements undrawn.
        assert_eq!(queue.push(&undrawn, REQUESTED), Some(false));
        assert_eq!(queue.undrawn, 0);
        assert!(Arc::ptr_eq(&queue.pop_requested().expect("promoted"), &undrawn));
        assert!(queue.pop_background_with(true).is_none());
    }

    #[test]
    fn menu_only_worker_retires_on_hold_close_without_stealing_gameplay_job() {
        let queue = Arc::new(Mutex::new(Queue::new()));
        let available = Arc::new(Condvar::new());
        let holding = Arc::new(AtomicBool::new(true));
        let foreground = Arc::new(AtomicU64::new(0));
        let background_busy = Arc::new(AtomicUsize::new(0));
        let steady = 2usize;

        let req_shader = Arc::new(Shader {
            stage: "vertex",
            hash: "retire_req_vs".to_owned(),
            container: Default::default(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
            under: crate::pipeline::interface::tests::on_records("vertex", &"retire_req_vs"),
        });
        let req = Arc::new(crate::pipeline::interface::tests::pending(vec![req_shader], None));

        let (menu_entered_tx, menu_entered_rx) = mpsc::channel();
        let (menu_done_tx, menu_done_rx) = mpsc::channel();
        let menu_thread = {
            let queue = Arc::clone(&queue);
            let available = Arc::clone(&available);
            let holding = Arc::clone(&holding);
            let foreground = Arc::clone(&foreground);
            let background_busy = Arc::clone(&background_busy);
            std::thread::spawn(move || {
                let announced = AtomicBool::new(false);
                let got = next_for_worker_in(
                    &queue,
                    &available,
                    steady,
                    steady,
                    || {
                        if !announced.swap(true, Ordering::AcqRel) {
                            menu_entered_tx.send(()).expect("menu entered");
                        }
                        holding.load(Ordering::Acquire)
                    },
                    &foreground,
                    &background_busy,
                    |h| h,
                    |_| {},
                );
                menu_done_tx.send(got.is_some()).expect("menu done");
            })
        };
        menu_entered_rx.recv_timeout(Duration::from_secs(5)).expect("menu worker entered");
        let boot = BootBatch::new();
        assert!(try_close_hold_in(&queue, &available, &holding, &boot, || {}));
        assert!(!menu_done_rx.recv_timeout(Duration::from_secs(5)).expect("menu worker retired"));
        menu_thread.join().expect("join menu worker");

        let (steady_entered_tx, steady_entered_rx) = mpsc::channel();
        let (steady_done_tx, steady_done_rx) = mpsc::channel();
        let steady_thread = {
            let queue = Arc::clone(&queue);
            let available = Arc::clone(&available);
            let holding = Arc::clone(&holding);
            let foreground = Arc::clone(&foreground);
            let background_busy = Arc::clone(&background_busy);
            std::thread::spawn(move || {
                let announced = AtomicBool::new(false);
                let got = next_for_worker_in(
                    &queue,
                    &available,
                    0,
                    steady,
                    || {
                        if !announced.swap(true, Ordering::AcqRel) {
                            steady_entered_tx.send(()).expect("steady entered");
                        }
                        holding.load(Ordering::Acquire)
                    },
                    &foreground,
                    &background_busy,
                    |h| h,
                    |_| {},
                );
                steady_done_tx.send(got).expect("steady done");
            })
        };
        steady_entered_rx.recv_timeout(Duration::from_secs(5)).expect("steady worker entered");

        {
            let mut q = queue.lock().unwrap();
            assert_eq!(q.push(&req, REQUESTED), Some(true));
        }
        let stolen = next_for_worker_in(
            &queue,
            &available,
            steady,
            steady,
            || holding.load(Ordering::Acquire),
            &foreground,
            &background_busy,
            |h| h,
            |_| {},
        );
        assert!(stolen.is_none(), "menu-only worker must retire without stealing requested gameplay job");

        let (popped, is_bg) = steady_done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("steady worker woke via forwarded notify_one")
            .expect("steady worker got gameplay job");
        assert!(Arc::ptr_eq(&popped, &req));
        assert!(!is_bg);
        steady_thread.join().expect("join steady worker");
    }

    #[test]
    fn next_for_worker_requested_job_does_not_underflow_background_busy() {
        let _counters = global_counters();
        let before = BACKGROUND_BUSY.load(Ordering::Acquire);
        assert_eq!(before, 0);

        let req = Arc::new(crate::pipeline::interface::tests::pending(
            vec![Arc::new(Shader {
                stage: "vertex",
                hash: "bg_busy_req_vs".to_owned(),
                container: Default::default(),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                dual_src: OnceLock::new(),
                quad_dual_src: OnceLock::new(),
                under: crate::pipeline::interface::tests::on_records("vertex", &"bg_busy_req_vs"),
            })],
            None,
        ));
        let hot = Arc::new(crate::pipeline::interface::tests::pending(
            vec![Arc::new(Shader {
                stage: "vertex",
                hash: "bg_busy_hot_vs".to_owned(),
                container: Default::default(),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                dual_src: OnceLock::new(),
                quad_dual_src: OnceLock::new(),
                under: crate::pipeline::interface::tests::on_records("vertex", &"bg_busy_hot_vs"),
            })],
            None,
        ));

        {
            let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(q.push(&req, REQUESTED), Some(true));
            assert_eq!(q.push(&hot, HOT), Some(true));
        }

        let mut foreground = super::WorkerSchedule::new(0, 2);
        let Some(WorkerNext::Pipeline(popped_req, accounting, req_guard)) = next_work_for_worker(&mut foreground) else {
            panic!("popped requested job");
        };
        assert!(Arc::ptr_eq(&popped_req, &req));
        assert!(matches!(accounting, ClaimAccounting::Normal));
        assert!(req_guard.is_none());
        assert_eq!(BACKGROUND_BUSY.load(Ordering::Acquire), 0);

        let mut background = super::WorkerSchedule::new(1, 2);
        let Some(WorkerNext::Pipeline(popped_hot, accounting, hot_guard)) = next_work_for_worker(&mut background) else {
            panic!("popped hot job");
        };
        assert!(Arc::ptr_eq(&popped_hot, &hot));
        assert!(matches!(accounting, ClaimAccounting::Normal));
        assert!(hot_guard.is_some());
        assert_eq!(BACKGROUND_BUSY.load(Ordering::Acquire), 1);
        drop(hot_guard);
        assert_eq!(BACKGROUND_BUSY.load(Ordering::Acquire), 0);
    }

    const OFF: [&str; 6] = ["0", "false", "off", "no", " OFF\t", "No"];
    const ON: [&str; 6] = ["1", "true", "on", "yes", " TRUE ", "Yes"];
    const OTHER: [&str; 4] = ["", "  ", "2", "maybe"];

    #[test]
    fn preload_override_is_tri_state() {
        use super::parse_preload_override;
        assert_eq!(parse_preload_override(None), None);
        for v in OFF {
            assert_eq!(parse_preload_override(Some(v)), Some(false), "{v:?}");
        }
        for v in ON {
            assert_eq!(parse_preload_override(Some(v)), Some(true), "{v:?}");
        }
        for v in OTHER {
            assert_eq!(parse_preload_override(Some(v)), None, "{v:?}");
        }
    }

    #[test]
    fn prewarm_scope_defaults_full_and_only_linux_wine_opts_out() {
        use super::super::GplPrewarmScope::{BoundedStartup, FullCorpus};
        use super::resolve_prewarm_scope;
        let pipelines: Vec<Option<&str>> =
            std::iter::once(None).chain(OFF.into_iter().chain(ON).chain(OTHER).map(Some)).collect();
        let preloads = [None, Some("0"), Some("maybe"), Some("1"), Some(" on ")];
        for linux_or_wine in [false, true] {
            for preload in preloads {
                for &p in &pipelines {
                    let forced = matches!(preload, Some("1") | Some(" on "));
                    let opted_out = p.is_some_and(|v| OFF.contains(&v));
                    let want = if linux_or_wine && !forced && opted_out { BoundedStartup } else { FullCorpus };
                    assert_eq!(resolve_prewarm_scope(linux_or_wine, preload, p), want, "{linux_or_wine} {preload:?} {p:?}");
                }
            }
        }
        assert_eq!(resolve_prewarm_scope(true, None, Some("0")), BoundedStartup);
        assert_eq!(resolve_prewarm_scope(true, Some("1"), Some("0")), FullCorpus);
        assert_eq!(resolve_prewarm_scope(false, None, Some("0")), FullCorpus);
        assert_eq!(resolve_prewarm_scope(true, None, None), FullCorpus);
        assert_eq!(resolve_prewarm_scope(true, None, Some("invalid")), FullCorpus);
    }

    #[test]
    fn undrawn_background_keeps_native_windows_policy_and_runs_linux_full() {
        use super::super::GplPrewarmScope::{BoundedStartup, FullCorpus};
        use super::{full_corpus_prewarm_asked, resolve_prewarm_scope};
        let asked = |linux_or_wine, preload: Option<&str>, pipelines: Option<&str>| {
            full_corpus_prewarm_asked(
                linux_or_wine,
                super::preload_asked(preload),
                super::parse_preload_override(pipelines) == Some(true),
                resolve_prewarm_scope(linux_or_wine, preload, pipelines),
            )
        };
        assert!(!asked(false, None, None), "native Windows default still pauses undrawn work in play");
        assert!(!asked(false, None, Some("0")));
        assert!(asked(false, None, Some("1")));
        assert!(asked(false, Some("1"), None));
        assert!(asked(true, None, None), "Linux/Wine defaults to full");
        assert!(asked(true, None, Some("invalid")));
        assert!(!asked(true, None, Some("0")));
        assert!(asked(true, Some("1"), Some("0")));
        assert!(!full_corpus_prewarm_asked(true, false, false, BoundedStartup));
        assert!(!full_corpus_prewarm_asked(false, false, false, FullCorpus));
    }

    #[test]
    fn native_windows_full_scope_keeps_trusted_undrawn_deferral_unless_preload_is_explicit() {
        use super::super::GplPrewarmScope::FullCorpus;
        use super::{bypass_trusted_undrawn_deferral as bypass, resolve_prewarm_scope};
        assert_eq!(resolve_prewarm_scope(false, None, None), FullCorpus, "the witness: Windows resolves full");
        assert!(!bypass(false, None, None), "native Windows default keeps the deferral");
        for v in OFF.into_iter().chain(OTHER) {
            assert!(!bypass(false, None, Some(v)), "Windows {v:?}");
        }
        for v in ON {
            assert!(bypass(false, None, Some(v)), "Windows explicit {v:?}");
        }
        assert!(bypass(false, Some("1"), None), "Windows VSV_PRELOAD=1");
        assert!(bypass(false, Some("1"), Some("0")), "Windows VSV_PRELOAD=1 over =0");
        assert!(!bypass(false, Some("0"), None));
        assert!(bypass(true, None, None), "Linux/Wine default is full");
        for v in ON.into_iter().chain(OTHER) {
            assert!(bypass(true, None, Some(v)), "Linux {v:?}");
        }
        for v in OFF {
            assert!(!bypass(true, None, Some(v)), "Linux explicit {v:?}");
        }
        assert!(bypass(true, Some("1"), Some("0")), "Linux VSV_PRELOAD=1 over =0");
        assert!(bypass(true, Some(" on "), Some("off")));
    }
}

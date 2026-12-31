#[allow(unused_imports)]
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BudgetedWait {
    Wait(Duration),
    DefaultPath,
}

/// Only a non-lasting pipeline is dropped once within a set budget, quad mask variants like any other: drawn with its base meanwhile, a variant's draw would cover the pixels the mask leaves out.
pub(super) fn budgeted_wait(lasting: bool, dropped_once: bool, budget: Option<Duration>) -> BudgetedWait {
    match budget {
        Some(d) if !lasting && !dropped_once => BudgetedWait::Wait(d),
        _ => BudgetedWait::DefaultPath,
    }
}

pub(super) fn parse_wait_budget(raw: Option<&str>) -> Option<Duration> {
    let ms = raw?.trim().parse::<u64>().ok()?;
    (ms > 0).then(|| Duration::from_millis(ms))
}

/// Opt-in per-frame wait budget (`VSV_PIPELINE_WAIT_MS=<ms>`) for non-lasting graphics pipelines.
pub(super) fn pipeline_wait_budget() -> Option<Duration> {
    static BUDGET: OnceLock<Option<Duration>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let budget = parse_wait_budget(std::env::var("VSV_PIPELINE_WAIT_MS").ok().as_deref());
        if let Some(d) = budget {
            tracing::info!(
                budget_ms = d.as_millis() as u64,
                "pipelines: graphics pipelines use opt-in per-frame wait budget (VSV_PIPELINE_WAIT_MS)"
            );
        }
        budget
    })
}

/// Whether a draw or dispatch waits for its pipeline without dropping (on whenever the title's watchdog can be fed).
pub(super) fn waits_for_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = HEARTBEAT.load(Ordering::Relaxed) != 0;
        tracing::info!(
            on,
            "pipelines: draws and dispatches wait for every pipeline being made, however long (where the title's \
             watchdog is fed)"
        );
        on
    })
}

/// The title's watchdog heartbeat (0: not known for this build).
pub(super) static HEARTBEAT: AtomicUsize = AtomicUsize::new(0);

/// The title's watchdog heartbeat is at `at` (`vesuvite_loader::watchdog_heartbeat`).
pub(crate) fn feed_watchdog_at(at: usize) {
    HEARTBEAT.store(at, Ordering::Relaxed);
    feeder();
}

/// Title threads waiting in [`wait_for`] now.
pub(super) static IN_WAIT: AtomicU64 = AtomicU64::new(0);

/// A contiguous stretch of title-thread pipeline waits ([`wait_for`]) separated by less than a second.
pub(super) struct Episode {
    pub(super) began: Instant,
    pub(super) frame: u64,
    /// Library loads and compiles so far when the episode began, and those made by title threads ([`MADE_HERE`]).
    pub(super) made: u64,
    pub(super) here: u64,
    pub(super) waits: u64,
    pub(super) longest: Duration,
    /// When the last wait ended (`None` while one is under way).
    pub(super) ended: Option<Instant>,
    /// When it was last said while under way ([`tell_episode`]).
    pub(super) told: Option<Instant>,
}

pub(super) static EPISODE: Mutex<Option<Episode>> = Mutex::new(None);

/// Library loads and compiles so far.
pub(super) fn made_so_far() -> u64 {
    super::super::blobs::MADE.load(Ordering::Relaxed) + super::super::blobs::LOADED.load(Ordering::Relaxed)
}

/// Short wait episodes under one second and their cumulative milliseconds.
pub(super) static SHORT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Cumulative microseconds title threads spent in pipeline wait scopes.
pub(super) static BLOCKED_US: AtomicU64 = AtomicU64::new(0);

/// [`BLOCKED_US`] in ms, for the log.
pub(super) fn blocked_ms() -> f64 {
    BLOCKED_US.load(Ordering::Relaxed) as f64 / 1e3
}

/// Ensures [`IN_WAIT`] and [`EPISODE`] are balanced even if an inline make unwinds.
struct WaitEpisodeGuard {
    started: Instant,
    completed: bool,
}

impl WaitEpisodeGuard {
    fn enter(frame: u64) -> Self {
        if IN_WAIT.fetch_add(1, Ordering::Relaxed) == 0 {
            let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
            match episode.as_mut() {
                Some(e) => e.ended = None,
                None => {
                    *episode = Some(Episode {
                        began: Instant::now(),
                        frame,
                        made: made_so_far(),
                        here: MADE_HERE.load(Ordering::Relaxed),
                        waits: 0,
                        longest: Duration::ZERO,
                        ended: None,
                        told: None,
                    })
                }
            }
        }
        Self { started: Instant::now(), completed: false }
    }

    fn record_end(waited: Duration) {
        let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = episode.as_mut() {
            e.waits += 1;
            e.longest = e.longest.max(waited);
            if IN_WAIT.fetch_sub(1, Ordering::Relaxed) == 1 {
                e.ended = Some(Instant::now());
            }
        } else {
            IN_WAIT.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn finish(mut self, waited: Duration) {
        self.completed = true;
        Self::record_end(waited);
    }
}

impl Drop for WaitEpisodeGuard {
    fn drop(&mut self) {
        if !self.completed {
            Self::record_end(self.started.elapsed());
        }
    }
}

/// Held while a title thread waits for `p` to be made ([`Pending::title_waiting`]); entering latches [`Pending::waited_in_play`].
pub(super) struct TitleWaiting<'a>(&'a Pending);

impl<'a> TitleWaiting<'a> {
    pub(super) fn enter(p: &'a Pending) -> Self {
        p.waited_in_play.store(true, Ordering::Release);
        p.title_waiting.fetch_add(1, Ordering::AcqRel);
        Self(p)
    }
}

impl Drop for TitleWaiting<'_> {
    fn drop(&mut self) {
        self.0.title_waiting.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Process-wide translation, driver and library counters, diffed across a wait to say what it waited on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WaitLedger {
    pub(super) translation_ns: u64,
    pub(super) translation_wait_ns: u64,
    pub(super) driver_ns: u64,
    pub(super) made: u64,
    pub(super) loaded: u64,
}

impl WaitLedger {
    pub(super) fn now() -> Self {
        use super::super::{blobs, translate};
        Self {
            translation_ns: translate::TRANSLATION_NS[0].load(Ordering::Relaxed),
            translation_wait_ns: translate::TRANSLATION_NS[1].load(Ordering::Relaxed),
            driver_ns: blobs::LINUX_DRIVER_NS.load(Ordering::Relaxed),
            made: blobs::MADE.load(Ordering::Relaxed),
            loaded: blobs::LOADED.load(Ordering::Relaxed),
        }
    }

    pub(super) fn since(self, before: Self) -> Self {
        Self {
            translation_ns: self.translation_ns.saturating_sub(before.translation_ns),
            translation_wait_ns: self.translation_wait_ns.saturating_sub(before.translation_wait_ns),
            driver_ns: self.driver_ns.saturating_sub(before.driver_ns),
            made: self.made.saturating_sub(before.made),
            loaded: self.loaded.saturating_sub(before.loaded),
        }
    }
}

fn ms_of(ns: u64) -> f64 {
    ns as f64 / 1e6
}

/// The name of who made `p` ([`Pending::maker`]).
fn maker_name(p: &Pending) -> &'static str {
    match p.maker.load(Ordering::Acquire) {
        MAKER_TITLE => "title",
        MAKER_WORKER => "worker",
        _ => "unknown",
    }
}

/// Wait for the worker up to [`WAIT_DEADLINE`] while feeding the watchdog inside [`BlockingScope`].
pub(super) fn wait_for(p: &Arc<Pending>, frame: u64) {
    let _zone = vesuvite_tracy::zone!("pipeline: wait until made");
    feeder();
    let _blocking = BlockingScope::enter();
    let wait_episode = WaitEpisodeGuard::enter(frame);
    let started = wait_episode.started;
    let ledger_before = WaitLedger::now();
    // Marked waiting before the claim, so a worker that takes it meanwhile sees the waiter.
    let waiting = TitleWaiting::enter(p);
    let here = start_or_claim(p, ClaimPolicy::PreferIdle);
    match here {
        Started::Made => drop(waiting),
        Started::Inline => {
            drop(waiting);
            let _noted = crate::stall::doing(crate::stall::Doing::PipelineMake, frame);
            make_here(p);
        }
        Started::Worker => {
            let _noted = crate::stall::doing(crate::stall::Doing::PipelineWait, frame);
            if gave_up_on(p.key()) && p.made.get().is_none() {
                GAVE_UP[1].fetch_add(1, Ordering::Relaxed);
            } else if !block_until_made(p, WAIT_DEADLINE, WAIT_WARN_FIRST, |s| {
                tracing::warn!(
                    s = s.as_secs(),
                    pso = %p.key(),
                    state = %stuck_report(p),
                    "pipeline: a draw or dispatch is still waiting for it"
                );
            }) {
                give_up(p, started.elapsed());
            }
            drop(waiting);
        }
    }
    let waited = started.elapsed();
    BLOCKED_US.fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
    if long_in_play(waited, holding_input()) {
        // Log the first 16 in-play waits and then powers of two.
        static SAID: AtomicU64 = AtomicU64::new(0);
        let nth = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if nth <= 16 || nth.is_power_of_two() {
            let (from_blob, compiled) = super::super::blobs::in_play_counts();
            let (warm_count, warm_ns) = super::super::blobs::in_play_warm_stats();
            let delta = WaitLedger::now().since(ledger_before);
            tracing::info!(
                ms = waited.as_millis() as u64,
                made_by_this_thread = here == Started::Inline,
                maker = maker_name(p),
                translation_ms_meanwhile = format_args!("{:.1}", ms_of(delta.translation_ns)),
                translation_wait_ms_meanwhile = format_args!("{:.1}", ms_of(delta.translation_wait_ns)),
                driver_ms_meanwhile = format_args!("{:.1}", ms_of(delta.driver_ns)),
                made_meanwhile = delta.made,
                loaded_meanwhile = delta.loaded,
                compute = p.computes(),
                lasting = p.lasting(),
                shaders = ?p.shaders,
                nth,
                frame,
                pso = %p.key(),
                quad = p.base.is_some(),
                base_pso = p.base.as_ref().map(|base| base.key()),
                created_in_play = from_blob.n + compiled.n,
                created_in_play_from_blob = from_blob.n,
                from_blob_driver_ms = format_args!("{:.1}", from_blob.total_ms),
                from_blob_longest_ms = format_args!("{:.1}", from_blob.longest_ms),
                created_in_play_compiled = compiled.n,
                compiled_driver_ms = format_args!("{:.1}", compiled.total_ms),
                compiled_longest_ms = format_args!("{:.1}", compiled.longest_ms),
                in_play_warm_count = warm_count,
                in_play_warm_ms = format_args!("{:.1}", ms_of(warm_ns)),
                blocked_ms_total = format_args!("{:.3}", blocked_ms()),
                "pipeline: a draw or dispatch waited for its pipeline in play"
            );
        }
    }
    wait_episode.finish(waited);
}

/// How long a title thread waits for a worker's pipeline before it gives up on it.
pub(super) const WAIT_DEADLINE: Duration = Duration::from_secs(120);

/// How long into a wait it is first said that it goes on; each later saying is at twice the time.
pub(super) const WAIT_WARN_FIRST: Duration = Duration::from_secs(10);

/// Blocks on [`DONE`] until `p` is made (true) or `deadline` has passed (false), calling `warn` with the time waited at `first_warning` and at each doubling.
pub(super) fn block_until_made(
    p: &Pending,
    deadline: Duration,
    first_warning: Duration,
    mut warn: impl FnMut(Duration),
) -> bool {
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut warn_at = first_warning;
    while p.made.get().is_none() {
        let elapsed = started.elapsed();
        if elapsed >= deadline {
            return false;
        }
        if elapsed >= warn_at {
            warn_at = warn_at.saturating_mul(2);
            drop(held);
            warn(elapsed);
            held = lock.lock().unwrap_or_else(|e| e.into_inner());
            continue;
        }
        let next = warn_at.min(deadline).saturating_sub(elapsed);
        held = done
            .wait_timeout_while(held, next, |_| p.made.get().is_none())
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    true
}

/// The name of a [`Pending::queue_state`] value.
pub(super) fn queue_state_name(state: u8) -> &'static str {
    match state {
        NOT_QUEUED => "not_queued",
        QUEUED => "queued",
        RESTORE => "restore",
        HOT => "hot",
        REQUESTED => "requested",
        MAKING => "making",
        _ => "unknown",
    }
}

/// Where `p` and the makers stand, for the line said when a wait runs long or is given up.
pub(super) fn stuck_report(p: &Pending) -> String {
    format!(
        "state={} asked_frame={} shaders={:?} waiting={} workers={} workers_making={} title_threads_making={} \
         title_threads_waiting={} blocking_scopes={} foreground={} background_busy={} holding_input={}",
        queue_state_name(p.queue_state.load(Ordering::Relaxed)),
        p.asked.load(Ordering::Relaxed),
        p.shaders,
        waiting(),
        WORKERS.load(Ordering::Relaxed),
        BUSY.load(Ordering::Relaxed),
        HERE_NOW.load(Ordering::Relaxed),
        IN_WAIT.load(Ordering::Relaxed),
        BLOCKING.load(Ordering::Relaxed),
        FOREGROUND.load(Ordering::Relaxed),
        BACKGROUND_BUSY.load(Ordering::Relaxed),
        holding_input(),
    )
}

/// Keys of pipelines a wait gave up on: later asks for one drop at once rather than wait out another deadline.
static GAVE_UP_ON: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);

/// Waits given up at the deadline, and the asks dropped at once after one.
pub(super) static GAVE_UP: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether a wait for the pipeline with `key` was given up on.
pub(super) fn gave_up_on(key: &str) -> bool {
    GAVE_UP_ON.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|keys| keys.contains(key))
}

/// Says that a wait for `p` ran out at `waited`, with its key and the state of the makers, and drops the draw or dispatch.
pub(super) fn give_up(p: &Pending, waited: Duration) {
    GAVE_UP[0].fetch_add(1, Ordering::Relaxed);
    GAVE_UP_ON.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(p.key().to_owned());
    tracing::error!(
        s = waited.as_secs(),
        pso = %p.key(),
        state = %stuck_report(p),
        "pipeline: a draw or dispatch gave up waiting for its pipeline; it is dropped, and later asks for it are dropped at once"
    );
}

/// A wait for a pipeline long enough to be seen as a hitch.
pub(super) const LONG_WAIT: Duration = Duration::from_millis(250);

/// Whether `waited` is logged as an in-play hitch ([`wait_for`]): long and outside menu hold.
pub(super) fn long_in_play(waited: Duration, holding: bool) -> bool {
    !holding && waited >= LONG_WAIT
}

/// Ends an episode once no wait is active and at least one second has elapsed since the last wait ended.
pub(super) fn end_episode() {
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_ref() else { return };
    let Some(ended) = e.ended else { return };
    if IN_WAIT.load(Ordering::Relaxed) != 0 || ended.elapsed() < Duration::from_secs(1) {
        return;
    }
    let took = ended.duration_since(e.began);
    if took >= Duration::from_secs(1) {
        let (from_blob, compiled) = super::super::blobs::in_play_counts();
        let (warm_count, warm_ns) = super::super::blobs::in_play_warm_stats();
        tracing::debug!(
            frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
            first_frame = e.frame,
            s = format_args!("{:.1}", took.as_secs_f64()),
            pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
            created_in_play = from_blob.n + compiled.n,
            created_in_play_from_blob = from_blob.n,
            from_blob_driver_ms = format_args!("{:.1}", from_blob.total_ms),
            from_blob_longest_ms = format_args!("{:.1}", from_blob.longest_ms),
            created_in_play_compiled = compiled.n,
            compiled_driver_ms = format_args!("{:.1}", compiled.total_ms),
            compiled_longest_ms = format_args!("{:.1}", compiled.longest_ms),
            in_play_warm_count = warm_count,
            in_play_warm_ms = format_args!("{:.1}", ms_of(warm_ns)),
            blocked_ms_total = format_args!("{:.3}", blocked_ms()),
            waits = e.waits,
            longest_s = format_args!("{:.1}", e.longest.as_secs_f64()),
            still_being_made = waiting(),
            "pipelines: title threads waited for pipelines being made"
        );
    } else {
        SHORT[0].fetch_add(1, Ordering::Relaxed);
        SHORT[1].fetch_add(took.as_millis() as u64, Ordering::Relaxed);
    }
    *episode = None;
}

/// Logs progress on an active wait episode every 30 s while it continues.
pub(super) fn tell_episode() {
    const EVERY: Duration = Duration::from_secs(30);
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_mut() else { return };
    if e.told.unwrap_or(e.began).elapsed() < EVERY {
        return;
    }
    e.told = Some(Instant::now());
    let workers = WORKERS.load(Ordering::Relaxed);
    let busy = BUSY.load(Ordering::Relaxed);
    tracing::debug!(
        s = e.began.elapsed().as_secs(),
        first_frame = e.frame,
        frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
        pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
        made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
        waits_ended = e.waits,
        title_threads_waiting = IN_WAIT.load(Ordering::Relaxed),
        title_threads_making = HERE_NOW.load(Ordering::Relaxed),
        workers_making = busy,
        workers_idle = workers.saturating_sub(busy),
        being_made = waiting(),
        "pipelines: title threads are waiting for pipelines being made (every 30 s while it lasts)"
    );
}

/// Title threads inside a real blocking wait ([`BlockingScope`]).
pub(super) static BLOCKING: AtomicU64 = AtomicU64::new(0);

/// Held by a title thread for the length of a blocking pipeline wait: the watchdog is fed only while one is held, never for the queue's sake.
pub(super) struct BlockingScope;

impl BlockingScope {
    pub(super) fn enter() -> Self {
        BLOCKING.fetch_add(1, Ordering::Relaxed);
        Self
    }
}

impl Drop for BlockingScope {
    fn drop(&mut self) {
        BLOCKING.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Whether the watchdog is fed now: a title thread is in a blocking wait, or the title stands in [`wait_until_all_made`].
pub(super) fn watchdog_due(blocking: u64, at_phases: bool) -> bool {
    blocking != 0 || at_phases
}

/// Starts, once, the thread that feeds the title's watchdog twice a second while it is due ([`watchdog_due`]) and ends the wait episodes ([`end_episode`]).
pub(super) fn feeder() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("vesuvite-watchdog-feed".into()).spawn(|| {
            let mut fed = false;
            loop {
                std::thread::sleep(Duration::from_millis(500));
                let at = HEARTBEAT.load(Ordering::Relaxed);
                if at != 0
                    && watchdog_due(BLOCKING.load(Ordering::Relaxed), AT_PHASES.load(Ordering::Acquire))
                {
                    // SAFETY: aligned 8-byte title watchdog heartbeat address from `vesuvite_loader::watchdog_heartbeat`.
                    unsafe { (*(at as *const AtomicU64)).fetch_add(1, Ordering::Relaxed) };
                    FEEDS.fetch_add(1, Ordering::Relaxed);
                    if !fed {
                        fed = true;
                        tracing::info!("title's watchdog: fed while a title thread waits for a pipeline");
                    }
                }
                end_episode();
                tell_episode();
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "title's watchdog: no thread to feed it");
        }
    });
}

/// Times the watchdog was fed ([`feeder`]).
pub(super) static FEEDS: AtomicU64 = AtomicU64::new(0);

/// Banked wait budget for one-shot lasting pipelines ([`wait_lasting`]).
pub(super) const LASTING_BANK: Duration = Duration::from_secs(8);

/// Puts `p`, asked for and not taken by a worker yet, at the front of the queue.
pub(super) fn bump(p: &Arc<Pending>) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if p.queue_state.load(Ordering::Relaxed) == REQUESTED {
        // The entry further back is passed over once a worker has taken it.
        queue.requested.push_front(p.clone());
    }
}

/// Builds a claimed pipeline on the calling thread, accounting it as in-play ([`super::blobs::in_play`]).
pub(super) fn make_here(p: &Pending) {
    p.maker.store(MAKER_TITLE, Ordering::Release);
    let mut job = ClaimedJobGuard::for_inline(p);
    job.enter_busy();
    let _scope = super::super::blobs::CompileScopeGuard::new(vesuvite_gpu_abi::pipeline::CompileScope::Foreground);
    super::super::blobs::in_play(|| p.make());
    job.leave_busy();
    MADE_HERE.fetch_add(1, Ordering::Relaxed);
    job.finish_normal();
}

/// Pipelines made by the title's threads that waited for them ([`start_or_claim`]).
pub(super) static MADE_HERE: AtomicU64 = AtomicU64::new(0);

/// Active title threads making a pipeline, busy workers, and total workers started.
pub(super) static HERE_NOW: AtomicU64 = AtomicU64::new(0);
pub(super) static BUSY: AtomicU64 = AtomicU64::new(0);
pub(super) static WORKERS: AtomicU64 = AtomicU64::new(0);

/// Pipelines being made now, by workers and by title threads.
pub(crate) fn making_now() -> u64 {
    BUSY.load(Ordering::Relaxed) + HERE_NOW.load(Ordering::Relaxed)
}

/// Per-frame cap on extra waits for lasting pipelines ([`wait_lasting`]).
pub(super) const LASTING_FRAME: Duration = Duration::from_secs(4);

/// Waits past the per-frame budget for lasting pipelines up to [`LASTING_FRAME`] and the banked budget ([`LASTING_BANK`]).
pub(super) fn wait_lasting(p: &Arc<Pending>, frame: u64) {
    let _zone = vesuvite_tracy::zone!("pipeline: wait past the frame's budget");
    /// Per-frame lasting wait spend and banked allowance ([`LASTING_BANK`]).
    struct Spent {
        frame: u64,
        frame_spent: Duration,
        bank: Option<(Duration, Instant)>,
    }
    static SPENT: Mutex<Spent> = Mutex::new(Spent {
        frame: u64::MAX,
        frame_spent: Duration::ZERO,
        bank: None,
    });
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame != frame {
            (spent.frame, spent.frame_spent) = (frame, Duration::ZERO);
        }
        let now = Instant::now();
        let (banked, at) = spent.bank.unwrap_or((LASTING_BANK, now));
        let room = (banked + now.duration_since(at) / 4).min(LASTING_BANK);
        spent.bank = Some((room, now));
        let left = LASTING_FRAME.saturating_sub(spent.frame_spent).min(room);
        spent.frame_spent += left;
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = banked.saturating_sub(left);
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let _blocking = BlockingScope::enter();
    let started = Instant::now();
    let waiting = TitleWaiting::enter(p);
    // Made meanwhile, it falls through so the unused budget is given back.
    match start_or_claim(p, ClaimPolicy::PreferIdle) {
        Started::Made => drop(waiting),
        Started::Inline => {
            drop(waiting);
            make_here(p);
        }
        Started::Worker => {
            bump(p);
            until_made(p, left);
            drop(waiting);
        }
    }
    let whole = started.elapsed();
    BLOCKED_US.fetch_add(whole.as_micros() as u64, Ordering::Relaxed);
    let waited = whole.min(left);
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame == frame {
            spent.frame_spent = spent.frame_spent.saturating_sub(left - waited);
        }
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = (*banked + (left - waited)).min(LASTING_BANK);
        }
    }
    let kept = p.made.get().is_some();
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::debug!(
            frame,
            ms = waited.as_millis() as u64,
            kept,
            "pipeline: a draw or dispatch whose loss would last waited for it past the frame's budget (the first)"
        );
    });
    KEPT[usize::from(!kept)].fetch_add(1, Ordering::Relaxed);
    KEPT_MS.fetch_add(waited.as_millis() as u64, Ordering::Relaxed);
}

#[cfg(test)]
mod ledger_tests {
    use super::WaitLedger;

    #[test]
    fn wait_ledger_diff_attributes_translation_vs_driver() {
        let before = WaitLedger { translation_ns: 10, translation_wait_ns: 5, driver_ns: 100, made: 3, loaded: 7 };
        let after = WaitLedger { translation_ns: 4, translation_wait_ns: 25, driver_ns: 130, made: 5, loaded: 6 };
        assert_eq!(
            after.since(before),
            WaitLedger { translation_ns: 0, translation_wait_ns: 20, driver_ns: 30, made: 2, loaded: 0 },
            "every field saturates at zero"
        );
        assert_eq!(before.since(after), WaitLedger { translation_ns: 6, translation_wait_ns: 0, driver_ns: 0, made: 0, loaded: 1 });
        let max = WaitLedger { translation_ns: u64::MAX, translation_wait_ns: u64::MAX, driver_ns: u64::MAX, made: u64::MAX, loaded: u64::MAX };
        assert_eq!(max.since(WaitLedger::default()), max);
        assert_eq!(WaitLedger::default().since(max), WaitLedger::default());
        assert_eq!(after.since(after), WaitLedger::default());
    }
}

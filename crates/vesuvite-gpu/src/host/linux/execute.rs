#[allow(unused_imports)]
use super::*;
use super::side_sends::SideListRefused;

const ASYNC_PROBE_WINDOW: u64 = 600;

/// The card queue every host list runs on, whichever host queue it was sent to.
const HOST_LISTS_RUN_ON: QueueKind = QueueKind::Graphics;
// `cardrec` calls an upload queued once it is on this queue: every later list then finds it done.
const _: () = assert!(matches!(HOST_LISTS_RUN_ON, QueueKind::Graphics));

/// The parts of one execute's prepare, in the order it runs them; each lap's time goes to the part it ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrepPhase {
    Plan,
    Census,
    Begin,
    Ask,
    Refresh,
    Textures,
    OpenUses,
    SmallSends,
    HeapFeed,
    CopyRoute,
    SideSends,
    Behind,
    Flight,
    Settle,
    SideStage,
    AskRanges,
    /// Inside the side list: texture objects, the graphics heap's copies, every other buffer copy.
    SideObjects,
    SideHeap,
    SideSmall,
    /// Inside the copies behind: finding what the lists wrote.
    BehindFind,
    /// Inside the flight: what each list hands over.
    FlightLists,
}

impl PrepPhase {
    pub(super) const NAMES: [&'static str; 21] = [
        "plan",
        "census",
        "begin",
        "ask",
        "refresh",
        "textures",
        "open_uses",
        "small_sends",
        "heap_feed",
        "copy_route",
        "side",
        "behind",
        "flight",
        "settle",
        "side_stage",
        "ask_ranges",
        "side_objects",
        "side_heap",
        "side_small",
        "behind_find",
        "flight_lists",
    ];
    pub(super) const N: usize = Self::NAMES.len();
}

/// What one execute's prepare counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrepCount {
    Calls,
    Lists,
    Steps,
    RefreshSteps,
    ExactSteps,
    CopySteps,
    FillSteps,
    GpuWriteSteps,
    HelperLists,
    OpenSent,
    OpenOrdered,
    OpenBeforeUse,
    HeapSends,
    PieceCopies,
    SmallSends,
    /// Copies stamped with the submission that reads them.
    HeldCopies,
    /// Helper lists on the graphics queue that stood open when they were asked for, and those the asking thread opened itself.
    HelpersFoundOpen,
    HelpersOpenedHere,
}

impl PrepCount {
    const N: usize = PrepCount::HelpersOpenedHere as usize + 1;
}

/// The slowest single prepare of a window: its total and its time by part.
type PrepLongest = (u64, [u64; PrepPhase::N]);

/// What one title `execute` spent in the parts it names; the rest of its wall is unphased.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ExecKnown {
    prep_ns: u64,
    send_ns: u64,
    wait_reaped_ns: u64,
}

impl ExecKnown {
    fn total(self) -> u64 {
        self.prep_ns.saturating_add(self.send_ns).saturating_add(self.wait_reaped_ns)
    }
}

thread_local! {
    static EXEC_KNOWN: std::cell::Cell<ExecKnown> = const { std::cell::Cell::new(ExecKnown { prep_ns: 0, send_ns: 0, wait_reaped_ns: 0 }) };
}

/// Runs a title thread's send, whichever path it takes, and records the part of its wall that `execute_inner` did not name.
fn timed_title_send<R>(stats: &PrepStats, send: impl FnOnce() -> R) -> R {
    let t_entry = Instant::now();
    EXEC_KNOWN.with(|k| k.set(ExecKnown::default()));
    let out = send();
    stats.note_unphased(t_entry.elapsed().as_nanos() as u64, EXEC_KNOWN.with(std::cell::Cell::get));
    out
}

/// The prepare's time by part and its counts since the last report: relaxed atomics, read and cleared once a window.
pub(super) struct PrepStats {
    ns: [AtomicU64; PrepPhase::N],
    counts: [AtomicU64; PrepCount::N],
    gfx_entry_caught_up_ns: AtomicU64,
    gfx_exit_caught_up_ns: AtomicU64,
    unphased_ns: AtomicU64,
    unphased_clamped: AtomicU64,
    longest: Mutex<Option<PrepLongest>>,
}

impl PrepStats {
    pub(super) const fn new() -> Self {
        Self {
            ns: [const { AtomicU64::new(0) }; PrepPhase::N],
            counts: [const { AtomicU64::new(0) }; PrepCount::N],
            gfx_entry_caught_up_ns: AtomicU64::new(0),
            gfx_exit_caught_up_ns: AtomicU64::new(0),
            unphased_ns: AtomicU64::new(0),
            unphased_clamped: AtomicU64::new(0),
            longest: Mutex::new(None),
        }
    }

    fn time(&self, phase: PrepPhase, spent: std::time::Duration) {
        self.ns[phase as usize].fetch_add(spent.as_nanos() as u64, Ordering::Relaxed);
    }

    pub(super) fn count(&self, what: PrepCount, n: u64) {
        if n > 0 {
            self.counts[what as usize].fetch_add(n, Ordering::Relaxed);
        }
    }

    /// A prepare of `prep_ns` that began and ended with the graphics timeline caught up goes whole into that endpoint's category (not an idle bound: the prepare may feed the copy queue).
    fn note_endpoints(&self, prep_ns: u64, entry_caught_up: bool, exit_caught_up: bool) {
        if entry_caught_up {
            self.gfx_entry_caught_up_ns.fetch_add(prep_ns, Ordering::Relaxed);
        }
        if exit_caught_up {
            self.gfx_exit_caught_up_ns.fetch_add(prep_ns, Ordering::Relaxed);
        }
    }

    pub(super) fn note_longest(&self, laps: &[u64; PrepPhase::N]) {
        let total = laps.iter().fold(0u64, |sum, &ns| sum.saturating_add(ns));
        let mut longest = self.longest.lock().unwrap_or_else(|e| e.into_inner());
        if longest.is_none_or(|(kept, _)| total > kept) {
            *longest = Some((total, *laps));
        }
    }

    /// The part of one `execute`'s `wall_ns` that `known` does not name; a `known` past the wall counts as clamped.
    fn note_unphased(&self, wall_ns: u64, known: ExecKnown) {
        let known = known.total();
        self.unphased_ns.fetch_add(wall_ns.saturating_sub(known), Ordering::Relaxed);
        if known > wall_ns {
            self.unphased_clamped.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn take(&self) -> PrepWindow {
        PrepWindow {
            ns: std::array::from_fn(|i| self.ns[i].swap(0, Ordering::Relaxed)),
            counts: std::array::from_fn(|i| self.counts[i].swap(0, Ordering::Relaxed)),
            gfx_entry_caught_up_ns: self.gfx_entry_caught_up_ns.swap(0, Ordering::Relaxed),
            gfx_exit_caught_up_ns: self.gfx_exit_caught_up_ns.swap(0, Ordering::Relaxed),
            unphased_ns: self.unphased_ns.swap(0, Ordering::Relaxed),
            unphased_clamped: self.unphased_clamped.swap(0, Ordering::Relaxed),
            longest: self.longest.lock().unwrap_or_else(|e| e.into_inner()).take(),
        }
    }
}

static PREP: PrepStats = PrepStats::new();

/// A graphics helper list was asked for: one stood `open`, or none did.
pub(super) fn helper_taken(open: bool) {
    PREP.count(if open { PrepCount::HelpersFoundOpen } else { PrepCount::HelpersOpenedHere }, 1);
}

/// A window of [`PrepStats`], taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PrepWindow {
    ns: [u64; PrepPhase::N],
    counts: [u64; PrepCount::N],
    gfx_entry_caught_up_ns: u64,
    gfx_exit_caught_up_ns: u64,
    unphased_ns: u64,
    unphased_clamped: u64,
    longest: Option<PrepLongest>,
}

impl PrepWindow {
    /// Whether the window holds nothing at all; a call that began before the last drain leaves time and probes here with no call counted.
    fn is_empty(&self) -> bool {
        self.ns.iter().chain(&self.counts).all(|&n| n == 0)
            && self.gfx_entry_caught_up_ns == 0
            && self.gfx_exit_caught_up_ns == 0
            && self.unphased_ns == 0
            && self.unphased_clamped == 0
            && self.longest.is_none()
    }

    /// The slowest prepare of the window as its total and its nanoseconds by part, parts named as the prepare names them.
    pub(super) fn longest_ns(&self) -> Option<(u64, [(&'static str, u64); PrepPhase::N])> {
        self.longest.map(|(total, laps)| (total, std::array::from_fn(|i| (PrepPhase::NAMES[i], laps[i]))))
    }

    /// The report line for a window of `frames` frames, per frame; `None` when the window is empty. `steps_by_kind`: the step kinds were counted (`VSV_VK_STATS`).
    pub(super) fn line(&self, frames: f64, steps_by_kind: bool) -> Option<String> {
        if self.is_empty() {
            return None;
        }
        let per = |what: PrepCount| self.counts[what as usize] as f64 / frames;
        let ms = |ns: u64| ns as f64 / 1_000_000.0 / frames;
        let total = ms(self.ns.iter().sum());
        let phases: Vec<String> =
            PrepPhase::NAMES.iter().zip(self.ns).map(|(name, ns)| format!("{name}={:.2}", ms(ns))).collect();
        let kinds = if steps_by_kind {
            format!(
                "refresh={:.1} exact={:.1} copy={:.1} fill={:.1} gpu_write={:.1}",
                per(PrepCount::RefreshSteps),
                per(PrepCount::ExactSteps),
                per(PrepCount::CopySteps),
                per(PrepCount::FillSteps),
                per(PrepCount::GpuWriteSteps)
            )
        } else {
            "kinds=off".to_string()
        };
        Some(format!(
            "prep_phases: calls={:.1} total_ms={total:.2} [{}] lists={:.1} steps={:.1} {kinds} helper_lists={:.1} open_objects=[sent={:.1},ordered={:.1},before_use={:.1}] heap_sends={:.1} piece_copies={:.1} small_sends={:.1} held_copies={:.1} helpers_found_open={:.1} helpers_opened_here={:.1} gfx_entry_caught_up_ms={:.2} gfx_exit_caught_up_ms={:.2} unphased_ms={:.2} unphased_clamped={:.1} {}",
            per(PrepCount::Calls),
            phases.join(" "),
            per(PrepCount::Lists),
            per(PrepCount::Steps),
            per(PrepCount::HelperLists),
            per(PrepCount::OpenSent),
            per(PrepCount::OpenOrdered),
            per(PrepCount::OpenBeforeUse),
            per(PrepCount::HeapSends),
            per(PrepCount::PieceCopies),
            per(PrepCount::SmallSends),
            per(PrepCount::HeldCopies),
            per(PrepCount::HelpersFoundOpen),
            per(PrepCount::HelpersOpenedHere),
            ms(self.gfx_entry_caught_up_ns),
            ms(self.gfx_exit_caught_up_ns),
            ms(self.unphased_ns),
            self.unphased_clamped as f64 / frames,
            self.longest_field(),
        ))
    }

    /// The slowest prepare of the window, whole (not per frame): `longest=[total=.. <part>=..]`, the parts that took time, in phase order.
    fn longest_field(&self) -> String {
        let (total, laps) = self.longest.unwrap_or((0, [0; PrepPhase::N]));
        let ms = |ns: u64| ns as f64 / 1_000_000.0;
        let parts: Vec<String> = PrepPhase::NAMES
            .iter()
            .zip(laps)
            .filter(|&(_, ns)| ns > 0)
            .map(|(name, ns)| format!(" {name}={:.2}", ms(ns)))
            .collect();
        format!("longest=[total={:.2}{}]", ms(total), parts.concat())
    }
}

/// The report line of the prepare since the last one, for the periodic window ([`present`](super::present)).
pub(super) fn prep_phases_line(frames: f64) -> Option<String> {
    PREP.take().line(frames, vk_stats_on())
}

/// The window since the last report, taken whole with its line for `frames`, so a caller can read the typed durations the line rounds.
pub(super) fn take_prep_window(frames: f64) -> (PrepWindow, Option<String>) {
    let window = PREP.take();
    let line = window.line(frames, vk_stats_on());
    (window, line)
}

thread_local! {
    static SUB_LAPS: std::cell::Cell<[u64; PrepPhase::N]> = const { std::cell::Cell::new([0; PrepPhase::N]) };
}

/// Times a part of the lap now running under its own phase: the next lap moves it out of that lap's time, so the parts still sum to the whole.
pub(super) fn record_prep_subphase(phase: PrepPhase, spent: std::time::Duration) {
    SUB_LAPS.with(|p| {
        let mut ns = p.get();
        ns[phase as usize] = ns[phase as usize].saturating_add(spent.as_nanos() as u64);
        p.set(ns);
    });
}

/// The copies behind say how long finding them took.
pub(crate) fn behind_found(spent: std::time::Duration) {
    record_prep_subphase(PrepPhase::BehindFind, spent);
}

/// Laps of one prepare: each ends a part and starts the next, so the parts sum to the whole.
pub(super) struct PrepClock {
    last: Instant,
    laps: [u64; PrepPhase::N],
}

impl PrepClock {
    fn at(start: Instant) -> Self {
        SUB_LAPS.with(|p| p.set([0; PrepPhase::N]));
        super::prep_cpu::begin(crate::cardzones::times());
        Self { last: start, laps: [0; PrepPhase::N] }
    }

    fn lap_into(&mut self, stats: &PrepStats, phase: PrepPhase) {
        let now = Instant::now();
        let mut rest = now.duration_since(self.last);
        let subs = SUB_LAPS.with(|p| p.replace([0; PrepPhase::N]));
        for (sub, ns) in subs.into_iter().enumerate().filter(|&(_, ns)| ns > 0) {
            let part = std::time::Duration::from_nanos(ns).min(rest);
            let part_ns = part.as_nanos() as u64;
            stats.ns[sub].fetch_add(part_ns, Ordering::Relaxed);
            self.laps[sub] = self.laps[sub].saturating_add(part_ns);
            rest -= part;
        }
        let rest_ns = rest.as_nanos() as u64;
        stats.time(phase, rest);
        self.laps[phase as usize] = self.laps[phase as usize].saturating_add(rest_ns);
        self.last = now;
    }

    fn lap(&mut self, phase: PrepPhase) {
        self.lap_into(&PREP, phase);
        super::prep_cpu::lap(phase);
    }

    /// Offers this prepare, laps and sub-laps by part, as the window's slowest.
    fn finish_into(&self, stats: &PrepStats) {
        super::prep_cpu::end();
        stats.note_longest(&self.laps);
    }
}

/// The steps of the lists a submission runs, by kind (`kinds`: only when asked, it walks them).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StepCensus {
    steps: u64,
    refresh: u64,
    exact: u64,
    copy: u64,
    fill: u64,
    gpu_write: u64,
}

impl StepCensus {
    fn add(&mut self, steps: &[LinuxStep], kinds: bool) {
        self.steps += steps.len() as u64;
        if !kinds {
            return;
        }
        for step in steps {
            let slot = match step {
                LinuxStep::Refresh(..) => &mut self.refresh,
                LinuxStep::Exact(..) => &mut self.exact,
                LinuxStep::Copy(..) => &mut self.copy,
                LinuxStep::Fill(..) => &mut self.fill,
                LinuxStep::GpuWrite(..) => &mut self.gpu_write,
            };
            *slot += 1;
        }
    }

    fn of(lists: &[&HostList], kinds: bool) -> Self {
        let mut out = Self::default();
        for l in lists {
            out.add(&l.deferred.lock().unwrap_or_else(|e| e.into_inner()).steps, kinds);
        }
        out
    }

    fn note(&self, stats: &PrepStats) {
        stats.count(PrepCount::Steps, self.steps);
        stats.count(PrepCount::RefreshSteps, self.refresh);
        stats.count(PrepCount::ExactSteps, self.exact);
        stats.count(PrepCount::CopySteps, self.copy);
        stats.count(PrepCount::FillSteps, self.fill);
        stats.count(PrepCount::GpuWriteSteps, self.gpu_write);
    }
}

/// The title's queue a batch sent to host queue `queue` was recorded for (Linux runs every list on one card queue).
fn title_queue_of(queue: usize) -> crate::cardzones::TitleQueue {
    crate::cardzones::TitleQueue::of_row(queue)
}

#[derive(Default)]
struct AsyncProbeQueue {
    submits: AtomicU64,
    lists: AtomicU64,
    exec_us: AtomicU64,
}

#[derive(Default)]
struct AsyncProbe {
    ticks: AtomicU64,
    queues: [AsyncProbeQueue; 2],
}

fn async_probe() -> &'static AsyncProbe {
    static PROBE: OnceLock<AsyncProbe> = OnceLock::new();
    PROBE.get_or_init(AsyncProbe::default)
}

fn async_probe_note(queue: usize, lists: usize, started: Instant) {
    let probe = async_probe();
    let slot = &probe.queues[usize::from(queue == crate::queues::COMPUTE)];
    slot.submits.fetch_add(1, Ordering::Relaxed);
    slot.lists.fetch_add(lists as u64, Ordering::Relaxed);
    slot.exec_us.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    let tick = probe.ticks.fetch_add(1, Ordering::Relaxed) + 1;
    if tick % ASYNC_PROBE_WINDOW != 0 {
        return;
    }
    let take = |q: &AsyncProbeQueue| {
        (
            q.submits.swap(0, Ordering::Relaxed),
            q.lists.swap(0, Ordering::Relaxed),
            q.exec_us.swap(0, Ordering::Relaxed),
        )
    };
    let (gfx_submits, gfx_lists, gfx_us) = take(&probe.queues[0]);
    let (cmp_submits, cmp_lists, cmp_us) = take(&probe.queues[1]);
    if cmp_submits > 0 {
        tracing::info!(
            window_submits = ASYNC_PROBE_WINDOW,
            gfx_submits,
            gfx_lists,
            gfx_exec_us = gfx_us,
            cmp_submits,
            cmp_lists,
            cmp_exec_us = cmp_us,
            "async-compute probe (host queue COMPUTE vs GRAPHICS, CPU execute time)"
        );
    } else {
        tracing::debug!(
            window_submits = ASYNC_PROBE_WINDOW,
            gfx_submits,
            gfx_lists,
            gfx_exec_us = gfx_us,
            cmp_submits = 0u64,
            "async-compute probe: no compute-queue lists in window"
        );
    }
}

pub(super) struct DiagBackSnap {
    pub(super) dst: usize,
    pub(super) present_seq: u64,
    pub(super) bytes: Vec<u8>,
}

const DIAG_BACK_SNAP_MAX: usize = 4096;

pub(super) fn diag_backs_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VSV_DIAG_BACKS").is_ok_and(|v| v == "1"))
}

#[cfg(feature = "diagnostics")]
fn sync_each_list_min() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VSV_SYNC_EACH_LIST")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0)
    })
}

#[cfg(not(feature = "diagnostics"))]
fn sync_each_list_min() -> usize {
    0
}

fn diag_backs_snaps() -> &'static Mutex<FastMap<u64, Vec<DiagBackSnap>>> {
    static SNAPS: OnceLock<Mutex<FastMap<u64, Vec<DiagBackSnap>>>> = OnceLock::new();
    SNAPS.get_or_init(|| Mutex::new(FastMap::default()))
}

pub(super) fn diag_backs_take(submission: u64) -> Vec<DiagBackSnap> {
    diag_backs_snaps().lock().unwrap_or_else(|e| e.into_inner()).remove(&submission).unwrap_or_default()
}

pub(super) static FAILED_SUBMITS: AtomicU64 = AtomicU64::new(0);

pub(super) static POISONED_BATCH: vesuvite_core::FaultCounter =
    vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Fault, "gpu.list", "poisoned_batch")
        .what("Command batch refused because a recording list was poisoned");

pub(super) static SPARSE_MAP_REFUSED: vesuvite_core::FaultCounter =
    vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Fault, "gpu.sparse", "batch_refused")
        .what("Command batch refused because required sparse tile mappings failed");

pub(super) static COPY_QUEUE_REFUSED: vesuvite_core::FaultCounter =
    vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Fault, "gpu.copy_queue", "batch_refused")
        .what("Command batch refused because its dependent copy-queue upload failed");

pub(super) static REPEAT_SYNC_REFUSED: vesuvite_core::FaultCounter =
    vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Fault, "gpu.list", "repeat_sync_refused")
        .what("Command batch refused because a helper list between title lists could not be recorded");

pub(super) static STAGED_SUBMIT_FAILED: vesuvite_core::FaultCounter =
    vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Fault, "gpu.list", "staged_submit_failed")
        .what("Staged graphics helper submit failed; dependent batch aborted");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RepeatSyncRefused {
    why: &'static str,
}

#[cfg(test)]
thread_local! {
    static TEST_COPY_MODE: std::cell::Cell<Option<CopyMode>> = const { std::cell::Cell::new(None) };
    static TEST_COPY_UPLOADS: std::cell::RefCell<Option<Uploads>> = const { std::cell::RefCell::new(None) };
}

fn active_copy_mode() -> CopyMode {
    #[cfg(test)]
    if let Some(mode) = TEST_COPY_MODE.with(std::cell::Cell::get) {
        return mode;
    }
    copy_fold()
}

pub(super) fn drain_failed_signals_and_gpu_writes<S>(
    signals: &mut Vec<(usize, u64)>,
    gpu_writes: &mut Vec<(S, usize, usize)>,
    mut on_signal: impl FnMut(usize, u64),
    mut on_copy_back_done: impl FnMut(&S, usize, usize),
) {
    for (fence, value) in std::mem::take(signals) {
        on_signal(fence, value);
    }
    for (sh, addr, len) in std::mem::take(gpu_writes) {
        on_copy_back_done(&sh, addr, len);
    }
}

pub(super) fn drain_failed_flight_state<FSignal, FCopyDone>(
    flight: &mut InFlightSubmit,
    on_signal: FSignal,
    on_copy_back_done: FCopyDone,
) where
    FSignal: FnMut(usize, u64),
    FCopyDone: FnMut(&Arc<crate::shadow::Shadow>, usize, usize),
{
    drain_failed_signals_and_gpu_writes(&mut flight.signals, &mut flight.gpu_writes, on_signal, on_copy_back_done);
    flight.writes.clear();
    flight.backs.clear();
    flight.texture_backs.clear();
    flight.readback_backs.clear();
    for cap in &mut flight.micro_captures {
        cap.cancel_on_flight_failed();
    }
    flight.micro_captures.clear();
    flight.micro_capture_leases.clear();
    let probes = std::mem::take(&mut flight.probe_captures);
    if !probes.is_empty() {
        micro_capture::cancel_probes(&probes);
    }
}

static SKIPPED_RELEASED: AtomicU64 = AtomicU64::new(0);
static SKIPPED_DUPLICATE: AtomicU64 = AtomicU64::new(0);
static SYNC_RECORD_FAILED: AtomicU64 = AtomicU64::new(0);
static PREP_GEN: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum RunSlot {
    Sync,
    List(usize),
}

#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct ListRuns {
    pub(super) slots: Vec<RunSlot>,
    pub(super) released: usize,
    pub(super) duplicates: usize,
    pub(super) repeats: Vec<(bool, bool)>,
}

impl ListRuns {
    pub(super) fn plan(lists: &[&HostList]) -> Self {
        let mut out = Self::default();
        let mut seen: FastSet<CmdListHandle> = FastSet::default();
        for (i, l) in lists.iter().enumerate() {
            let repeat = l.repeat();
            if repeat.again {
                out.repeats.push((repeat.syncs, repeat.worked));
            }
            if repeat.again && repeat.syncs && out.slots.last() != Some(&RunSlot::Sync) {
                out.slots.push(RunSlot::Sync);
            }
            if l.released() {
                out.released += 1;
            } else if seen.insert(l.list) {
                out.slots.push(RunSlot::List(i));
            } else {
                out.duplicates += 1;
            }
        }
        out
    }

    pub(super) fn runs<'a>(&self, lists: &[&'a HostList]) -> Vec<&'a HostList> {
        self.slots
            .iter()
            .filter_map(|s| match *s {
                RunSlot::List(i) => Some(lists[i]),
                RunSlot::Sync => None,
            })
            .collect()
    }

    pub(super) fn syncs(&self) -> usize {
        self.slots.iter().filter(|s| **s == RunSlot::Sync).count()
    }

    fn note_skips(&self, queue: usize) {
        for &(syncs, worked) in &self.repeats {
            note_repeat(queue, syncs, worked);
        }
        if self.released > 0 && SKIPPED_RELEASED.fetch_add(self.released as u64, Ordering::Relaxed) == 0 {
            tracing::info!(
                released = self.released,
                syncs = self.syncs(),
                "host: released host list skipped (title list submitted again with no reset); its pipeline sync is re-recorded"
            );
        }
        if self.duplicates > 0 && SKIPPED_DUPLICATE.fetch_add(self.duplicates as u64, Ordering::Relaxed) == 0 {
            tracing::info!(duplicates = self.duplicates, "host: host list named twice in one submission runs once");
        }
    }
}

fn pre_copy_dsts(lists: &[&HostList]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    for l in lists {
        let d = l.deferred.lock().unwrap_or_else(|e| e.into_inner());
        for step in &d.steps {
            if let LinuxStep::Copy(dst, _, len) = step {
                out.push((*dst as u64, dst.saturating_add(*len) as u64));
            }
        }
    }
    out
}

fn shadow_buffer_reads(lists: &[&HostList], reads: &mut Vec<war_diag::WarRange>) {
    let mut push = |buf: BufferId, lo: u64, hi: u64| {
        reads.push(war_diag::WarRange { space: WarSpace::Buffer(buf), lo, hi, kind: WarKind::MappedWrite });
    };
    for l in lists {
        let d = l.deferred.lock().unwrap_or_else(|e| e.into_inner());
        for sh in d.copies_held.values().filter(|sh| !sh.carded()) {
            push(sh.buffer, 0, sh.span().1);
        }
        for set in &d.held_copy_sets {
            for sh in set.copies().iter().filter(|sh| !sh.carded()) {
                push(sh.buffer, 0, sh.span().1);
            }
        }
        for step in &d.steps {
            let (LinuxStep::Refresh(sh, addr, len, _) | LinuxStep::Exact(sh, addr, len, _)) = step else {
                continue;
            };
            if sh.carded()
                || d.copies_held.contains_key(&(Arc::as_ptr(sh) as usize))
                || d.held_copy_sets.iter().any(|set| set.contains(sh))
            {
                continue;
            }
            let (start, size) = sh.span();
            let at = |a: usize| (a as u64).saturating_sub(start).min(size);
            push(sh.buffer, at(*addr), at(addr.saturating_add(*len)));
        }
    }
}

fn copy_up_reads(
    reads: &mut Vec<war_diag::WarRange>,
    kind: WarKind,
    copies: impl Iterator<Item = (BufferId, u64, u64)>,
) {
    for (buf, lo, len) in copies {
        let space = WarSpace::Buffer(buf);
        reads.push(war_diag::WarRange { space, lo, hi: lo.saturating_add(len), kind });
    }
}

fn flight_title_reads(flight: &InFlightSubmit) -> Vec<war_diag::WarRange> {
    let mut reads = Vec::new();
    let mut push = |at: usize, len: usize, kind| {
        let (lo, hi) = (at as u64, at.saturating_add(len) as u64);
        reads.push(war_diag::WarRange { space: WarSpace::Title, lo, hi, kind });
    };
    for &(_, dst, rows) in &flight.backs {
        let (lo, hi) = rows.title_range(dst);
        push(lo, hi - lo, WarKind::Back);
    }
    for &(at, _, n) in &flight.writes {
        push(at, n, WarKind::MappedWrite);
    }
    for (_, at, len) in &flight.gpu_writes {
        push(*at, *len, WarKind::GpuWrite);
    }
    reads
}

/// Folded uploads live as long as the flight whose side list records them; never submitted, they are counted and said.
fn hold_fold(flight: &mut InFlightSubmit, fold: Option<Uploads>) {
    if let Some(up) = fold {
        up.dropped("the graphics side list holding them was not submitted");
        flight.retain_owned(up);
    }
}

fn collect_readback_stats(lists: &[&HostList]) -> (u64, u64) {
    let mut spans: FastMap<usize, (usize, usize)> = FastMap::default();
    for l in lists {
        let d = l.deferred.lock().unwrap_or_else(|e| e.into_inner());
        for writes in &d.readbacks {
            let Some(rb) = writes.shadow.readback() else { continue };
            let rb_end = rb.start.saturating_add(rb.len);
            let key = Arc::as_ptr(rb) as usize;
            for &(a, b) in &writes.ranges {
                let from = a.max(rb.start) - rb.start;
                let to = b.min(rb_end).saturating_sub(rb.start);
                if from >= to {
                    continue;
                }
                spans
                    .entry(key)
                    .and_modify(|s| {
                        s.0 = s.0.min(from);
                        s.1 = s.1.max(to);
                    })
                    .or_insert((from, to));
            }
        }
    }
    let mut rb_cnt = 0u64;
    let mut rb_bytes = 0u64;
    for &(from, to) in spans.values() {
        rb_cnt += 1;
        rb_bytes = rb_bytes.saturating_add((to - from) as u64);
    }
    (rb_cnt, rb_bytes)
}

pub(super) fn unsettled_failed_flight(flight: InFlightSubmit, gfx_settled: bool) -> Option<InFlightSubmit> {
    (!gfx_settled && (flight.fence_val > 0 || flight.serial > 0)).then_some(flight)
}

pub(super) fn release_lock_then_settle<T>(guard: std::sync::MutexGuard<'_, T>, settle: impl FnOnce()) {
    drop(guard);
    settle();
}

pub(super) fn scan_range_hazard(
    q: &InFlightQueue,
    owner: Option<usize>,
    from: usize,
    to: usize,
    acc: (u64, bool),
) -> (u64, bool) {
    let (mut need_fence, mut need_reaping) = acc;
    if from >= to {
        return acc;
    }
    if q.reaping && !need_reaping {
        need_reaping = q.reaping_ranges.overlaps_title_write(owner, from, to);
    }
    for entry in &q.entries {
        if entry.fence_val <= need_fence {
            continue;
        }
        if entry.overlaps_title_write(owner, from, to) {
            need_fence = need_fence.max(entry.fence_val);
        }
    }
    for item in &q.staged_retiring {
        let fence_val = item.submitted.fence_val;
        if fence_val <= need_fence {
            continue;
        }
        if item.batch.access.overlaps_title_write(owner, from, to) {
            need_fence = need_fence.max(fence_val);
        }
    }
    (need_fence, need_reaping)
}

/// What a submission's prepare would have to wait for first: a flight in the air whose landing writes what it reads, or the reap of landings under way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Hazard {
    None,
    Flight(u64),
    Reaping,
    FlushStaged,
    Unattributed { shadow_id: u64, from: usize, to: usize },
}

impl Hazard {
    fn of(wait_fence: u64, wait_reaping: bool) -> Self {
        if wait_fence > 0 {
            Self::Flight(wait_fence)
        } else if wait_reaping {
            Self::Reaping
        } else {
            Self::None
        }
    }

    /// The flight a refused part waits for ([`Refused::flight`]); 0 for the reap under way.
    fn flight(self) -> u64 {
        match self {
            Self::Flight(fence) => fence,
            Self::None | Self::Reaping | Self::FlushStaged | Self::Unattributed { .. } => 0,
        }
    }
}

/// Who sends a batch: a title thread may wait for the card; a release pass (`crate::queue`) never does, and has the batch back instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sender {
    Title,
    Release,
}

/// A released part the host would not send without waiting for the card ([`Host::execute_released`]).
pub(crate) struct Refused {
    pub(crate) lists: Vec<crate::list::Detached>,
    pub(crate) order: Vec<usize>,
    /// The flight to land first; 0: the reap of landings under way.
    pub(crate) flight: u64,
    pub(crate) unattributed: bool,
}

/// Whether `sender` gets the batch back rather than wait for `hazard` (only a detached batch can be given back).
pub(super) fn refuses(sender: Sender, detached: bool, hazard: Hazard) -> bool {
    sender == Sender::Release && detached && !matches!(hazard, Hazard::None | Hazard::FlushStaged)
}

const MAX_OOM_RETRIES: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RefreshAbort {
    Refused { flight: u64, unattributed: bool },
    Aborted,
}

pub(super) enum PrepareLoopOutcome<'a> {
    Ready(std::sync::MutexGuard<'a, ()>),
    Refused { flight: u64, unattributed: bool },
    AbortUnattributed(std::sync::MutexGuard<'a, ()>),
    TerminalFailed(std::sync::MutexGuard<'a, ()>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OomAction {
    Refuse { flight: u64, unattributed: bool },
    SettleAndRetry(Hazard),
    Abort,
}

fn decide_oom_action(sender: Sender, detached: bool, ran_title_step: bool, hazard: Hazard, retries: u32) -> OomAction {
    match hazard {
        Hazard::None => OomAction::Abort,
        Hazard::Unattributed { .. } => {
            if !ran_title_step && refuses(sender, detached, hazard) {
                OomAction::Refuse { flight: 0, unattributed: true }
            } else {
                OomAction::Abort
            }
        }
        Hazard::FlushStaged => {
            if retries < MAX_OOM_RETRIES {
                OomAction::SettleAndRetry(hazard)
            } else {
                OomAction::Abort
            }
        }
        Hazard::Flight(_) | Hazard::Reaping => {
            if !ran_title_step && refuses(sender, detached, hazard) {
                return OomAction::Refuse { flight: hazard.flight(), unattributed: false };
            }
            if sender == Sender::Title && retries < MAX_OOM_RETRIES {
                return OomAction::SettleAndRetry(hazard);
            }
            OomAction::Abort
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_refresh_with_retries<Ctx, C>(
    ctx: &mut Ctx,
    sender: Sender,
    detached: bool,
    mut cursor: C,
    ran_title_step: impl Fn(&C) -> bool,
    mut run_batch: impl FnMut(&mut Ctx, C) -> Result<(), C>,
    mut on_title_step_oom: impl FnMut(&mut Ctx),
    mut latest_in_flight_hazard: impl FnMut(&mut Ctx) -> Hazard,
    mut prepare_hazard: impl FnMut(&mut Ctx) -> Hazard,
    mut settle_and_reacquire: impl FnMut(&mut Ctx, Hazard) -> bool,
    mut on_resume: impl FnMut(&mut Ctx),
) -> Result<(), (RefreshAbort, C)> {
    let mut retries = 0u32;
    loop {
        match run_batch(ctx, cursor) {
            Ok(()) => return Ok(()),
            Err(next_cursor) => {
                cursor = next_cursor;
                let ran_title = ran_title_step(&cursor);
                if ran_title {
                    on_title_step_oom(ctx);
                }
                let oom_hazard = latest_in_flight_hazard(ctx);
                match decide_oom_action(sender, detached, ran_title, oom_hazard, retries) {
                    OomAction::Refuse { flight, unattributed } => {
                        return Err((RefreshAbort::Refused { flight, unattributed }, cursor));
                    }
                    OomAction::Abort => return Err((RefreshAbort::Aborted, cursor)),
                    OomAction::SettleAndRetry(mut hazard) => loop {
                        retries += 1;
                        if !settle_and_reacquire(ctx, hazard) {
                            return Err((RefreshAbort::Aborted, cursor));
                        }
                        let prep_hazard = prepare_hazard(ctx);
                        if prep_hazard == Hazard::None {
                            on_resume(ctx);
                            break;
                        }
                        match decide_oom_action(sender, detached, ran_title, prep_hazard, retries) {
                            OomAction::Refuse { flight, unattributed } => {
                                return Err((RefreshAbort::Refused { flight, unattributed }, cursor));
                            }
                            OomAction::Abort => return Err((RefreshAbort::Aborted, cursor)),
                            OomAction::SettleAndRetry(next_hazard) => hazard = next_hazard,
                        }
                    },
                }
            }
        }
    }
}

fn rollback_prepared_gpu_writes_with(
    lists: &[&HostList],
    ran_steps: usize,
    mut on_copy_back_done: impl FnMut(&Arc<crate::shadow::Shadow>, usize, usize),
) {
    if ran_steps == 0 {
        return;
    }
    let mut seen: FastSet<(usize, usize, usize)> = FastSet::default();
    let mut idx = 0usize;
    'outer: for l in lists {
        let d = l.deferred.lock().unwrap_or_else(|e| e.into_inner());
        for step in &d.steps {
            if idx >= ran_steps {
                break 'outer;
            }
            if let LinuxStep::GpuWrite(sh, addr, len) = step {
                let end = addr.saturating_add(*len);
                if seen.insert((Arc::as_ptr(sh) as usize, *addr, end)) {
                    on_copy_back_done(sh, *addr, end);
                }
            }
            idx += 1;
        }
    }
}

/// A batch is not submitted after its first `ran_steps` steps ran: snapshots taken, their GPU writes rolled back, the staged shadow ops abandoned (`why`).
fn abandon_prepared(lists: &[&HostList], ran_steps: usize, why: &'static str) {
    crate::shadow::take_snapshots();
    rollback_prepared_gpu_writes(lists, ran_steps);
    crate::shadow::ShadowOpBatch::take(0).abandon(why, false);
}

fn rollback_prepared_gpu_writes(lists: &[&HostList], ran_steps: usize) {
    rollback_prepared_gpu_writes_with(lists, ran_steps, |sh, addr, end| {
        sh.copy_back_done(&[(addr, end)]);
    });
}

pub(super) fn stage_ordered_runs(
    ordered: &[(CmdListHandle, Option<&HostList>)],
    phases: &mut SubmissionPhases,
    txn: &mut crate::resource::LayoutTxn,
) {
    phases.set_ordered_len(ordered.len());
    for (idx, &(_, maybe_list)) in ordered.iter().enumerate() {
        if let Some(l) = maybe_list {
            l.layouts_submitted(txn, phases.ordered_phase(idx));
        }
    }
}

#[cfg(test)]
thread_local! {
    static HAZARD_AFTER_MERGE_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn set_hazard_after_merge_hook(hook: impl FnOnce() + 'static) {
    HAZARD_AFTER_MERGE_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(hook));
    });
}

impl Host {
    /// What `lists`' prepare would wait for ([`Hazard`]), without waiting.
    pub(super) fn hazard_before_prepare(&self, lists: &[&HostList]) -> Hazard {
        self.hazard_before_prepare_with(lists, &STAGED_GFX)
    }

    pub(super) fn hazard_before_prepare_with(&self, lists: &[&HostList], staged: &StagedGfx) -> Hazard {
        let mut need = (0u64, false);
        let mut need_flush_staged = false;
        let mut spans: Vec<(usize, Arc<crate::shadow::Shadow>, access_summary::IntervalSet)> = Vec::new();
        {
            let q_guard = {
                let q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                if q.entries.is_empty() && q.staged_retiring.is_empty() && !q.reaping {
                    None
                } else {
                    Some(q)
                }
            };
            let staged_guard = staged.has_writes().then(|| staged.lock_access());
            for l in lists {
                let d = l.deferred.lock().unwrap_or_else(|e| e.into_inner());
                for step in &d.steps {
                    match step {
                        LinuxStep::Copy(dst, src, len) => {
                            let src_end = src.saturating_add(*len);
                            let dst_end = dst.saturating_add(*len);
                            if let Some(ref q) = q_guard {
                                need = scan_range_hazard(q, None, *src, src_end, need);
                                need = scan_range_hazard(q, None, *dst, dst_end, need);
                            }
                            if !need_flush_staged
                                && let Some(ref sg) = staged_guard
                                && (sg.overlaps_title_write(None, *src, src_end)
                                    || sg.overlaps_title_write(None, *dst, dst_end))
                            {
                                need_flush_staged = true;
                            }
                        }
                        LinuxStep::Fill(_, src, len) => {
                            let src_end = src.saturating_add(*len);
                            if let Some(ref q) = q_guard {
                                need = scan_range_hazard(q, None, *src, src_end, need);
                            }
                            if !need_flush_staged
                                && let Some(ref sg) = staged_guard
                                && sg.overlaps_title_write(None, *src, src_end)
                            {
                                need_flush_staged = true;
                            }
                        }
                        LinuxStep::Refresh(sh, addr, len, _) | LinuxStep::Exact(sh, addr, len, _) => {
                            let end = addr.saturating_add(*len);
                            let key = Arc::as_ptr(sh) as usize;
                            if let Some(ref q) = q_guard {
                                need = scan_range_hazard(q, Some(key), *addr, end, need);
                            }
                            if !need_flush_staged
                                && let Some(ref sg) = staged_guard
                                && sg.overlaps_title_write(Some(key), *addr, end)
                            {
                                need_flush_staged = true;
                            }
                            if sh.writes_pending() {
                                match spans.binary_search_by_key(&key, |&(k, _, _)| k) {
                                    Ok(idx) => spans[idx].2.push_raw(*addr, end),
                                    Err(ins) => {
                                        let mut set = access_summary::IntervalSet::new();
                                        set.push_raw(*addr, end);
                                        spans.insert(ins, (key, sh.clone(), set));
                                    }
                                }
                            }
                        }
                        LinuxStep::GpuWrite(..) => {}
                    }
                }
            }
        }
        let (mut wait_fence, mut wait_reaping) = need;

        let mut unattributed: Option<(u64, usize, usize)> = None;
        if !spans.is_empty() {
            let mut runs_left = 512usize;
            let mut stale_intervals: Vec<(usize, Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
            for (key, sh, ranges) in &mut spans {
                ranges.normalize();
                for &(from, to) in ranges.iter() {
                    if let crate::shadow::MergeOutcome::Stale(intervals) =
                        sh.merge_under_writes(from, to.saturating_sub(from), &mut runs_left)
                    {
                        for (lo, hi) in intervals {
                            if lo < hi {
                                stale_intervals.push((*key, sh.clone(), lo, hi));
                            }
                        }
                    }
                }
            }
            if !stale_intervals.is_empty() {
                #[cfg(test)]
                HAZARD_AFTER_MERGE_HOOK.with(|slot| {
                    if let Some(hook) = slot.borrow_mut().take() {
                        hook();
                    }
                });
                let q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                let staged_guard = staged.has_writes().then(|| staged.lock_access());
                for (key, sh, lo, hi) in stale_intervals {
                    let mut interval_fence = 0u64;
                    for entry in &q.entries {
                        if entry.fence_val > interval_fence
                            && entry.overlaps_shadow_gpu_write(key, lo, hi)
                        {
                            interval_fence = entry.fence_val;
                        }
                    }
                    for item in &q.staged_retiring {
                        let fence_val = item.submitted.fence_val;
                        if fence_val > interval_fence
                            && item.batch.access.overlaps_shadow_gpu_write(key, lo, hi)
                        {
                            interval_fence = fence_val;
                        }
                    }
                    if interval_fence > 0 {
                        wait_fence = wait_fence.max(interval_fence);
                        continue;
                    }
                    if q.reaping && q.reaping_ranges.overlaps_shadow_gpu_write(key, lo, hi) {
                        wait_reaping = true;
                        continue;
                    }
                    let in_staged = match &staged_guard {
                        Some(sg) => sg.overlaps_shadow_gpu_write(key, lo, hi),
                        None => staged.overlaps_shadow_gpu_write(key, lo, hi),
                    };
                    if in_staged {
                        need_flush_staged = true;
                        continue;
                    }
                    let mut recheck_runs = 512usize;
                    if let crate::shadow::MergeOutcome::Stale(still) =
                        sh.merge_under_writes(lo, hi.saturating_sub(lo), &mut recheck_runs)
                        && unattributed.is_none()
                    {
                        let (u_lo, u_hi) = still.first().copied().unwrap_or((lo, hi));
                        unattributed = Some((sh.id(), u_lo, u_hi));
                    }
                }
            }
        }

        if let Some((shadow_id, from, to)) = unattributed {
            Hazard::Unattributed { shadow_id, from, to }
        } else if wait_fence > 0 {
            Hazard::Flight(wait_fence)
        } else if wait_reaping {
            Hazard::Reaping
        } else if need_flush_staged {
            Hazard::FlushStaged
        } else {
            Hazard::None
        }
    }

    pub(super) fn resolve_prepare_hazards<'s, 'b>(
        &'s self,
        mut exec_guard: std::sync::MutexGuard<'s, ()>,
        lists: impl Fn() -> Vec<&'b HostList>,
        detached: bool,
        sender: Sender,
        staged: &StagedGfx,
    ) -> PrepareLoopOutcome<'s> {
        loop {
            // Ahead of the look, which goes by the lists' refreshes, and again behind each wait: the title writes views meanwhile, and their records go with this submission.
            crate::descriptor::before_submission(&lists);
            let hazard = self.hazard_before_prepare_with(&lists(), staged);
            match hazard {
                Hazard::None => return PrepareLoopOutcome::Ready(exec_guard),
                Hazard::FlushStaged => {
                    PROF_HAZARD_CNT.fetch_add(1, Ordering::Relaxed);
                    let wt = Instant::now();
                    let batch = staged.take_held();
                    let flushed = self.submit_closed_async(batch);
                    PROF_WAIT_HAZARD_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    if let Err(e) = flushed {
                        STAGED_SUBMIT_FAILED.hit();
                        FAILED_SUBMITS.fetch_add(1, Ordering::Relaxed);
                        tracing::error!(
                            error = %e,
                            "host: staged submit failed while resolving prepare hazards; aborting dependent batch"
                        );
                        return PrepareLoopOutcome::TerminalFailed(exec_guard);
                    }
                    if self.is_terminal_failed_locked() {
                        return PrepareLoopOutcome::TerminalFailed(exec_guard);
                    }
                }
                Hazard::Unattributed { shadow_id, from, to } => {
                    HAZARD_UNATTRIBUTED.fetch_add(1, Ordering::Relaxed);
                    tracing::error!(
                        shadow_id,
                        from,
                        to,
                        ?sender,
                        "host: unattributed pending shadow write; aborting batch refresh"
                    );
                    if refuses(sender, detached, hazard) {
                        drop(exec_guard);
                        return PrepareLoopOutcome::Refused { flight: 0, unattributed: true };
                    }
                    FAILED_SUBMITS.fetch_add(1, Ordering::Relaxed);
                    return PrepareLoopOutcome::AbortUnattributed(exec_guard);
                }
                Hazard::Flight(_) | Hazard::Reaping => {
                    drop(exec_guard);
                    if refuses(sender, detached, hazard) {
                        return PrepareLoopOutcome::Refused { flight: hazard.flight(), unattributed: false };
                    }
                    self.settle_hazard(hazard);
                    exec_guard = self.lock_execute();
                    if self.is_terminal_failed_locked() {
                        return PrepareLoopOutcome::TerminalFailed(exec_guard);
                    }
                    self.try_reap_in_flight();
                }
            }
        }
    }

    /// Latest in-flight fence or active reap, used to settle staging OOM hazards.
    fn latest_in_flight_hazard(&self) -> Hazard {
        let q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        let wait_fence = q.entries.iter().map(|e| e.fence_val).max().unwrap_or(0);
        Hazard::of(wait_fence, q.reaping)
    }

    /// Waits for `hazard` on the calling (title) thread, under no lock of the host's.
    fn settle_hazard(&self, hazard: Hazard) {
        let flight = match hazard {
            Hazard::Flight(f) => f,
            Hazard::Reaping => 0,
            Hazard::None | Hazard::FlushStaged | Hazard::Unattributed { .. } => return,
        };
        PROF_HAZARD_CNT.fetch_add(1, Ordering::Relaxed);
        let wt = Instant::now();
        self.wait_landed(flight);
        PROF_WAIT_HAZARD_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Waits until flight `flight` has landed and been reaped (0: until the reap under way ends). For a submitting or presenting thread, never a release pass.
    pub(crate) fn wait_landed(&self, flight: u64) {
        if flight == 0 {
            drop(self.reap_lock.lock().unwrap_or_else(|e| e.into_inner()));
        } else {
            self.wait_reaped(flight);
        }
    }

    /// Back-pressure on the thread that submits, outside the release passes' locks: waits while [`MAX_IN_FLIGHT`] flights are in the air.
    pub(crate) fn make_room(&self) {
        self.try_reap_in_flight();
        while let Some(oldest) = self.oldest_in_flight_above(MAX_IN_FLIGHT) {
            if self.hang_latch.lost_latched() {
                break;
            }
            PROF_SYNC_OTHER.fetch_add(1, Ordering::Relaxed);
            let wt = Instant::now();
            if !self.wait_fence_raw(oldest) {
                break;
            }
            self.reap_in_flight();
            PROF_WAIT_SYNC_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    fn diag_backs_snapshot(&self, flight: &InFlightSubmit) {
        let present_seq = self.present_seq.load(Ordering::Acquire);
        let snaps: Vec<DiagBackSnap> = flight
            .backs
            .iter()
            .filter_map(|&(_, dst, rows)| {
                let (lo, hi) = rows.title_range(dst);
                let mut bytes = vec![0u8; (hi - lo).min(DIAG_BACK_SNAP_MAX)];
                read_title(lo as *const u8, &mut bytes).then_some(DiagBackSnap { dst: lo, present_seq, bytes })
            })
            .collect();
        if !snaps.is_empty() {
            diag_backs_snaps().lock().unwrap_or_else(|e| e.into_inner()).insert(flight.submission, snaps);
        }
    }

    pub(crate) fn execute(&self, lists: &[&HostList]) {
        if lists.is_empty() {
            return;
        }
        timed_title_send(&PREP, || {
            self.make_room();
            let t0 = vk_stats_on().then(Instant::now);
            let sent = self.execute_inner(ExecBatch::Borrowed(lists), 0, crate::queues::GRAPHICS, Sender::Title);
            debug_assert!(sent.is_ok(), "a title thread's batch is never given back");
            if let Some(t0) = t0 {
                async_probe_note(crate::queues::GRAPHICS, lists.len(), t0);
            }
        });
    }

    /// Sends detached lists from the title's submitting thread, which has taken the back-pressure ([`Self::make_room`], `crate::queue`); `after` per host queue (`crate::queues`).
    pub(crate) fn execute_late(
        &self,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        queue: usize,
        after: [u64; 2],
    ) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        let edges = crate::queues::QueueEdges::of_host_queues(after, crate::queues::mode());
        let sent = timed_title_send(&PREP, || self.send_detached(lists, order, queue, edges, Sender::Title));
        debug_assert!(sent.is_ok(), "a title thread's batch is never given back");
    }

    /// Sends a part a release pass let go (`crate::queue`), behind `edges` on the card, never waiting for the card: the part back if its prepare would.
    pub(crate) fn execute_released(
        &self,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        queue: usize,
        edges: crate::queues::QueueEdges,
    ) -> Result<(), Refused> {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return Ok(());
        }
        self.send_detached(lists, order, queue, edges, Sender::Release)
    }

    fn send_detached(
        &self,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        queue: usize,
        edges: crate::queues::QueueEdges,
        sender: Sender,
    ) -> Result<(), Refused> {
        let n = order.len();
        let t0 = vk_stats_on().then(Instant::now);
        let sent = self.execute_inner(ExecBatch::Detached(lists, order), self.timeline_after(edges), queue, sender);
        if sent.is_ok()
            && let Some(t0) = t0
        {
            async_probe_note(queue, n, t0);
        }
        sent
    }

    fn note_repeat_sync_failed(&self, why: &'static str) {
        let hits = REPEAT_SYNC_REFUSED.hit();
        if SYNC_RECORD_FAILED.fetch_add(1, Ordering::Relaxed) == 0 || vesuvite_core::should_warn_pow2(hits) {
            tracing::error!(
                why,
                hits,
                "host: a helper list between title lists could not be recorded; dependent batch refused"
            );
        }
    }

    fn record_repeat_sync(&self) -> Result<CmdListHandle, RepeatSyncRefused> {
        self.record_between_lists("layer: repeated title list's pipeline sync", |_| true)
    }

    fn record_stencil_bridge(&self, bridges: &[super::stencil_lists::Bridge]) -> Result<CmdListHandle, RepeatSyncRefused> {
        self.record_between_lists("layer: stencil copy between title lists", |cmd| record_bridges(self.backend, cmd, bridges))
    }

    /// A closed helper list that waits for everything before it and runs `record`, which says whether it recorded.
    fn record_between_lists(
        &self,
        name: &'static str,
        record: impl FnOnce(CmdListHandle) -> bool,
    ) -> Result<CmdListHandle, RepeatSyncRefused> {
        let cmd = match self.acquire_helper_list(QueueKind::Graphics) {
            Ok(cmd) => cmd,
            Err(_) => {
                self.note_repeat_sync_failed("create");
                return Err(RepeatSyncRefused { why: "create" });
            }
        };
        crate::cardzones::layer_on(
            crate::cardzones::queue_of(QueueKind::Graphics),
            cmd,
            false,
            name,
        );
        let full = vesuvite_gpu_abi::GlobalBarrier {
            sync: crate::barriers::FULL.sync,
            access: crate::barriers::FULL.access,
        };
        self.backend.cmd_barrier(cmd, &[full], &[], &[]);
        let recorded = record(cmd);
        crate::cardzones::layer_close(cmd);
        if !recorded {
            self.give_back_unsent_helper(QueueKind::Graphics, cmd);
            self.note_repeat_sync_failed("not recorded");
            return Err(RepeatSyncRefused { why: "not recorded" });
        }
        if self.backend.cmd_fault(cmd).is_some() {
            POISONED_HELPER.hit();
            self.give_back_unsent_helper(QueueKind::Graphics, cmd);
            self.note_repeat_sync_failed("poisoned");
            return Err(RepeatSyncRefused { why: "poisoned" });
        }
        if self.backend.close_cmd_list(cmd).is_err() {
            self.backend.destroy_cmd_list(cmd);
            self.note_repeat_sync_failed("close");
            return Err(RepeatSyncRefused { why: "close" });
        }
        if self.backend.cmd_fault(cmd).is_some() {
            POISONED_HELPER.hit();
            self.discard_closed_unsent(QueueKind::Graphics, cmd);
            self.note_repeat_sync_failed("poisoned");
            return Err(RepeatSyncRefused { why: "poisoned" });
        }
        Ok(cmd)
    }

    fn ordered_runs<'a>(
        &self,
        plan: &ListRuns,
        lists: &[&'a HostList],
        flight: &mut InFlightSubmit,
    ) -> Result<Vec<(CmdListHandle, Option<&'a HostList>)>, RepeatSyncRefused> {
        let mut out = Vec::with_capacity(plan.slots.len());
        let mut run = 0;
        for slot in &plan.slots {
            match *slot {
                RunSlot::List(i) => {
                    crate::cardzones::layers_before(run, crate::cardzones::queue_of(HOST_LISTS_RUN_ON));
                    run += 1;
                    out.push((lists[i].list, Some(lists[i])));
                }
                RunSlot::Sync => {
                    let cmd = self.record_repeat_sync()?;
                    flight.sync_cmds.push(cmd);
                    out.push((cmd, None));
                }
            }
        }
        Ok(out)
    }

    /// Puts ahead of each run of `ordered` the stencil copies it starts from, and says where each run leaves the stencils it used.
    #[allow(clippy::type_complexity)]
    fn bridge_stencils<'a>(
        &self,
        ordered: Vec<(CmdListHandle, Option<&'a HostList>)>,
        flight: &mut InFlightSubmit,
    ) -> Result<(Vec<(CmdListHandle, Option<&'a HostList>)>, Vec<(usize, Arc<crate::resource::Twin>, u8)>), RepeatSyncRefused> {
        let mut walk = StencilWalk::default();
        let mut out = Vec::with_capacity(ordered.len());
        let mut left = Vec::new();
        for (cmd, list) in ordered {
            let (bridges, leaves) = walk.step(list.map_or_else(Vec::new, HostList::stencils));
            if !bridges.is_empty() {
                let bridge = self.record_stencil_bridge(&bridges)?;
                flight.sync_cmds.push(bridge);
                flight.retain_owned(Mutex::new(bridges.into_iter().map(super::stencil_lists::Bridge::held).collect::<Vec<_>>()));
                out.push((bridge, None));
            }
            left.extend(leaves.into_iter().map(|(twin, holds)| (out.len(), twin, holds)));
            out.push((cmd, list));
        }
        Ok((out, left))
    }

    fn stamp_card_fetch(&self, flight: &mut InFlightSubmit) {
        if let Some(cf) = flight.card_fetch.as_mut() {
            cf.fetched_after = self.card_send_submitted.load(Ordering::Acquire);
        }
    }

    fn record_war_reads(&self, war: &war_diag::WarTracker, submission: u64, reads: Vec<war_diag::WarRange>) {
        if reads.is_empty() {
            return;
        }
        let lease = crate::backend::parity_try_lease();
        let sink = lease.as_ref().map(|_| crate::backend::parity_sink());
        let reaped = self.reaped_fence.load(Ordering::Acquire);
        let present_seq = self.present_seq.load(Ordering::Acquire);
        war.record_reads_with(submission, present_seq, reads, reaped, || self.completed_fence_value().max(reaped), sink);
    }

    fn abandon_inline_flight_on_shutdown(&self, mut flight: InFlightSubmit) {
        let fence_val = flight.fence_val;
        let line = flight.line;
        let serial = flight.serial;
        let submission = flight.submission;
        let micro_captures = std::mem::take(&mut flight.micro_captures);
        let leases = std::mem::take(&mut flight.micro_capture_leases);
        let probes = std::mem::take(&mut flight.probe_captures);
        if !probes.is_empty() && self.probe_fence_retired(fence_val, line, serial) {
            self.micro_capture.cancel_probes(&probes);
        }
        self.retire_settled_micro_captures_on_shutdown(micro_captures, leases);
        if let Some(cf) = flight.card_fetch.take() {
            for s in &cf.spans {
                s.shadow.copy_back_done(&[(s.addr, s.addr.saturating_add(s.len))]);
            }
            for (sh, addr, len) in &cf.unspanned {
                sh.copy_back_done(&[(*addr, addr.saturating_add(*len))]);
            }
        }
        drain_failed_flight_state(
            &mut flight,
            |fence, value| crate::fence::set(fence as crate::object::This, value),
            |sh, addr, len| sh.copy_back_done(&[(addr, addr.saturating_add(len))]),
        );
        flight.access.drain_pending_writes();
        drop(flight);
        if fence_val > 0 {
            self.reaped_fence.fetch_max(fence_val, Ordering::Release);
        }
        if submission > 0 {
            FINISHED.fetch_max(submission, Ordering::Release);
        }
    }

    fn finish_inline(&self, mut flight: InFlightSubmit, lists: &[&HostList]) {
        let has_micro = !flight.micro_captures.is_empty()
            || !flight.micro_capture_leases.is_empty()
            || !flight.probe_captures.is_empty();
        let op_guard = if has_micro {
            #[cfg(test)]
            test_gate::pause(test_gate::Site::BeforeFinishInline);
            let Some(guard) = self.micro_capture.try_enter_backend_op() else {
                self.abandon_inline_flight_on_shutdown(flight);
                return;
            };
            #[cfg(test)]
            test_gate::pause(test_gate::Site::AfterFinishInlineAdmit);
            Some(guard)
        } else {
            None
        };
        self.reap_in_flight();
        self.run_dump_targets(lists);
        let had_trailing = {
            let _guard = self.reap_lock.lock().unwrap_or_else(|e| e.into_inner());
            {
                let mut q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                q.reaping = true;
            }
            if let Some(ref guard) = op_guard {
                self.finish_entry_work_admitted(&mut flight, guard);
            } else {
                self.finish_entry_work(&mut flight);
            }
            self.reaped_fence.fetch_max(flight.fence_val, Ordering::Release);
            FINISHED.fetch_max(flight.submission, Ordering::Release);
            if let Some(war) = war_diag::war() {
                let _lease = crate::backend::parity_try_lease();
                war.retire_upto(flight.submission);
            }
            let had_trailing = drain_trailing_signals(&self.in_flight, |fence, value| {
                crate::fence::set(fence as crate::object::This, value);
            });
            drop(flight);
            self.sweep_retired();
            had_trailing
        };
        drop(op_guard);
        if had_trailing | crate::queue::landed() {
            poke_late_helper();
        }
    }

    pub(super) fn fail_flight(
        &self,
        mut flight: InFlightSubmit,
        side: &mut SideSendBatch,
        copy_val: Option<u64>,
        gfx_settled: bool,
        err: &str,
    ) -> Option<InFlightSubmit> {
        let failed = FAILED_SUBMITS.fetch_add(1, Ordering::Relaxed) + 1;
        crate::heapfeed::lists_never_ran();
        for cap in &mut flight.micro_captures {
            cap.cancel_on_flight_failed();
        }
        let gfx_in_flight = !gfx_settled && (flight.fence_val > 0 || flight.serial > 0);
        if !gfx_in_flight {
            let failed_probes = std::mem::take(&mut flight.probe_captures);
            if !failed_probes.is_empty() {
                self.micro_capture.cancel_probes(&failed_probes);
            }
        }
        crate::cardzones::layers_unread();
        crate::cardzones::flight_failed(flight.submission, gfx_settled);
        let abandoned_card_seq = side.card_seq.take();
        let abandoned_ring_reserve = side.card_ring_reserve.take().is_some();
        if let Some(ops) = side.shadow_ops.take() {
            ops.abandon("submission failed", true);
        }
        side.retain.reset();
        crate::texevents::requeue_objects(std::mem::take(&mut side.sent_objects));
        tracing::error!(
            error = err,
            submission = flight.submission,
            fence = flight.fence_val,
            failed,
            abandoned_card_seq,
            abandoned_ring_reserve,
            removed = ?self.backend.device_removed_reason(),
            "host: submission failed; flight retired without landing"
        );
        if diag_backs_on() {
            diag_backs_take(flight.submission);
        }
        let submission = flight.submission;
        let fence_val = flight.fence_val;
        if let Some(cv) = copy_val {
            self.wait_copy_fence(cv);
        }
        let copy_done = copy_val.is_none_or(|cv| {
            let domain = self.submit_worker_domain_state();
            domain_completed(
                cv,
                flight.copy_line,
                flight.copy_serial,
                self.backend.completed_values(),
                self.backend.fence_completed_value(self.copy_fence),
                domain.copy,
            )
        });
        if let Some(cmd) = flight.copy_cmd.take() {
            if copy_done {
                self.release_helper_list(QueueKind::Copy, cmd);
            } else if let Some(cv) = copy_val {
                let submitted = SubmittedFence {
                    fence_val: cv,
                    line: flight.copy_line,
                    serial: flight.copy_serial,
                };
                self.retire_copy_cmd_tracked(submitted, cmd, Vec::new());
            }
        }
        let retire_at = (!gfx_settled && flight.fence_val > 0).then_some(SubmittedFence {
            fence_val: flight.fence_val,
            line: flight.line,
            serial: flight.serial,
        });
        let sync_cmds = std::mem::take(&mut flight.sync_cmds);
        for cmd in [flight.side_cmd.take(), flight.behind_cmd.take()].into_iter().flatten().chain(sync_cmds) {
            if let Some(s) = retire_at {
                self.retire_cmds_tracked(s, &[cmd]);
            } else {
                self.release_helper_list(QueueKind::Graphics, cmd);
            }
        }
        self.discard_card_fetch(&mut flight, retire_at);
        let mut signals = Vec::new();
        if gfx_in_flight {
            signals = std::mem::take(&mut flight.signals);
            let pending_gpu_writes = std::mem::take(&mut flight.gpu_writes);
            if !pending_gpu_writes.is_empty() {
                flight.access.add_staged_gpu_writes(pending_gpu_writes);
            }
            flight.writes.clear();
            flight.backs.clear();
            flight.texture_backs.clear();
            flight.readback_backs.clear();
        } else {
            drain_failed_flight_state(
                &mut flight,
                |fence, value| signals.push((fence, value)),
                |sh, addr, len| sh.copy_back_done(&[(addr, addr.saturating_add(len))]),
            );
            flight.access.drain_pending_writes();
        }
        if gfx_settled {
            self.reap_in_flight();
        }
        let (unrouted, queue_empty): (Vec<(usize, u64)>, bool) = {
            let mut q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            let unrouted =
                signals.into_iter().filter(|&(fence, value)| !route_late_signal(&mut q, fence, value)).collect();
            (unrouted, q.entries.is_empty() && !q.reaping)
        };
        for &(fence, value) in &unrouted {
            crate::fence::set(fence as crate::object::This, value);
        }
        if gfx_settled && queue_empty {
            if flight.fence_val > 0 {
                self.reaped_fence.fetch_max(flight.fence_val, Ordering::Release);
            }
            FINISHED.fetch_max(flight.submission, Ordering::Release);
        }
        if !unrouted.is_empty() {
            poke_late_helper();
        }
        let pending = if !copy_done && (flight.copy_fence_value > 0 || flight.copy_serial > 0) {
            Some(flight)
        } else {
            unsettled_failed_flight(flight, gfx_settled)
        };
        if let Some(war) = war_diag::war() {
            let _lease = crate::backend::parity_try_lease();
            if pending.is_some() {
                if fence_val > 0 {
                    war.set_fence(submission, fence_val);
                }
            } else {
                war.forget(submission);
            }
        }
        pending
    }

    fn discard_unsent_graphics_helpers(&self, flight: &mut InFlightSubmit) {
        let sync_cmds = std::mem::take(&mut flight.sync_cmds);
        for cmd in [flight.side_cmd.take(), flight.behind_cmd.take()].into_iter().flatten().chain(sync_cmds) {
            self.discard_closed_unsent(QueueKind::Graphics, cmd);
        }
    }

    fn discard_unsent_lists(&self, lists: &[&HostList]) {
        for list in lists {
            let probes = list.take_probe_captures();
            if !probes.is_empty() {
                self.micro_capture.cancel_probes(&probes);
            }
            self.backend.discard_cmd_list(list.unnamed());
            crate::rt::never_ran(list);
            list.release();
        }
    }

    fn abort_refresh(
        &self,
        batch: ExecBatch<'_>,
        outcome: RefreshAbort,
        cursor: RefreshCursor,
        sender: Sender,
        exec_guard: std::sync::MutexGuard<'_, ()>,
    ) -> Result<(), Refused> {
        match outcome {
            RefreshAbort::Refused { flight, unattributed } => {
                drop(exec_guard);
                let ExecBatch::Detached(lists, order) = batch else {
                    unreachable!("refuses() takes detached batches only");
                };
                Err(Refused { lists, order, flight, unattributed })
            }
            RefreshAbort::Aborted => {
                FAILED_SUBMITS.fetch_add(1, Ordering::Relaxed);
                tracing::error!(
                    ?sender,
                    ran_title_step = cursor.ran_title_step,
                    next_step = cursor.next_step,
                    "host: shadow refresh staging OOM; aborting batch without GPU submission"
                );
                let lists = Self::runs_of(&batch);
                abandon_prepared(&lists, cursor.next_step, "shadow refresh staging OOM");
                self.discard_unsent_lists(&lists);
                drop(exec_guard);
                if let ExecBatch::Detached(d, o) = batch {
                    crate::list::recycle(d, &o);
                }
                Ok(())
            }
        }
    }

    fn flush_independent_staged_on_refusal(&self, staged_gfx: &StagedGfx) {
        if let Err(e) = self.submit_closed_async(staged_gfx.take_held()) {
            STAGED_SUBMIT_FAILED.hit();
            tracing::error!(error = %e, "host: staged submit failed");
        }
    }

    /// Dependent title lists are discarded unsent before submission and the flight fails closed; independent staged uploads are still submitted on their own.
    #[allow(clippy::too_many_arguments)]
    fn refuse_dependent_batch(
        &self,
        mut flight: InFlightSubmit,
        lists: &[&HostList],
        fold: Option<Uploads>,
        txn: Option<crate::resource::LayoutTxn>,
        mut side: SideSendBatch,
        copy_val: Option<u64>,
        err: &str,
        staged_gfx: &StagedGfx,
    ) -> Option<InFlightSubmit> {
        if let Some(txn) = txn {
            txn.finish();
        }
        for l in lists {
            l.take_for_flight(&mut flight);
            l.take_micro_captures_for_failed_submit(&mut flight);
        }
        hold_fold(&mut flight, fold);
        self.discard_unsent_graphics_helpers(&mut flight);
        self.discard_unsent_lists(lists);
        self.flush_independent_staged_on_refusal(staged_gfx);
        self.fail_flight(flight, &mut side, copy_val, true, err)
    }

    /// The side list `lists` depend on was refused ([`SideListRefused`]): the lists are discarded unsent and the flight fails without reaching the queue; staged async uploads, independent of the refused lists, are still submitted on their own.
    #[allow(clippy::too_many_arguments)]
    fn refuse_behind_side(
        &self,
        flight: InFlightSubmit,
        lists: &[&HostList],
        fold: Option<Uploads>,
        txn: crate::resource::LayoutTxn,
        copy_val: Option<u64>,
        refused: &SideListRefused,
        staged_gfx: &StagedGfx,
    ) -> Option<InFlightSubmit> {
        let err = format!("the side list was refused ({}); its dependent title lists were not sent", refused.why);
        self.refuse_dependent_batch(
            flight,
            lists,
            fold,
            Some(txn),
            SideSendBatch::default(),
            copy_val,
            &err,
            staged_gfx,
        )
    }

    fn settle_step(&self, v: u64, lists: &[&HostList], what: &str) -> Result<(), String> {
        let wt = Instant::now();
        let ok = self.wait_fence_lists(v, lists);
        PROF_WAIT_SYNC_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if ok { Ok(()) } else { Err(format!("{what} wait_fence {v} failed")) }
    }

    pub(super) fn run_per_list(
        &self,
        flight: &mut InFlightSubmit,
        side: &mut SideSendBatch,
        ordered: &[(CmdListHandle, Option<&HostList>)],
        after_fence: u64,
        fold: Option<&Uploads>,
        txn: &mut crate::resource::LayoutTxn,
        phases: &SubmissionPhases,
    ) -> Result<(), (String, bool)> {
        let mut after = after_fence;
        let mut submit = |flight: &mut InFlightSubmit, cmd: CmdListHandle, what: &str| -> Result<u64, (String, bool)> {
            let s = self
                .submit_as_after(HOST_LISTS_RUN_ON, &[cmd], SubmitSource::Main, std::mem::take(&mut after))
                .map_err(|e| (format!("{what} submit failed: {e}"), true))?;
            flight.fence_val = flight.fence_val.max(s.fence_val);
            if s.serial > 0 {
                flight.line = s.line;
                flight.serial = flight.serial.max(s.serial);
            }
            Ok(s.fence_val)
        };
        if let Some(scmd) = flight.side_cmd {
            let v = submit(flight, scmd, "side_cmd")?;
            self.commit_side_send(side, flight, v, fold);
            if !self.accept_layout_through(txn, phases.side_phase()) {
                return Err(("side_cmd terminal host failure".to_owned(), false));
            }
            self.settle_step(v, &[], "side_cmd").map_err(|e| (e, false))?;
        }
        for (orig_idx, (cmd, l)) in ordered.iter().enumerate() {
            let what = format!("per-list {orig_idx}");
            let v = submit(flight, *cmd, &what)?;
            if !self.accept_layout_through(txn, phases.ordered_phase(orig_idx)) {
                return Err((format!("{what} terminal host failure"), false));
            }
            if let Some(l) = l {
                l.note_submitted(v);
            }
            self.settle_step(v, l.as_slice(), &what).map_err(|e| (e, false))?;
        }
        if let Some(b) = flight.behind_cmd {
            let v = submit(flight, b, "behind")?;
            if !self.accept_layout_through(txn, phases.behind_phase()) {
                return Err(("behind terminal host failure".to_owned(), false));
            }
            self.settle_step(v, &[], "behind").map_err(|e| (e, false))?;
        }
        if let Some(fcmd) = flight.card_fetch.as_ref().map(|cf| cf.cmd) {
            self.stamp_card_fetch(flight);
            let v = submit(flight, fcmd, "card fetch")?;
            if !self.accept_layout_through(txn, phases.card_fetch_phase()) {
                return Err(("card fetch terminal host failure".to_owned(), false));
            }
            self.settle_step(v, &[], "card fetch").map_err(|e| (e, false))?;
        }
        Ok(())
    }

    /// The lists of `batch` that run, in order ([`ListRuns`]).
    fn runs_of<'a>(batch: &'a ExecBatch<'a>) -> Vec<&'a HostList> {
        match batch {
            ExecBatch::Borrowed(s) => ListRuns::plan(s).runs(s),
            ExecBatch::Detached(d, order) => {
                let named: Vec<&HostList> = order.iter().map(|&i| d[i].host()).collect();
                ListRuns::plan(&named).runs(&named)
            }
        }
    }

    /// The execute lock, the wait for it counted in the window's `exec_lock_ms`.
    pub(super) fn lock_execute(&self) -> std::sync::MutexGuard<'_, ()> {
        let wt = Instant::now();
        let guard = self.execute_lock.lock().unwrap_or_else(|e| e.into_inner());
        PROF_EXEC_LOCK_WAIT_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
        guard
    }

    /// Sends `batch` behind host fence value `after_fence`. Never waits for the card under the execute lock: a title `sender` waits for a prepare hazard with the lock let go, a release `sender` has a detached batch back ([`Refused`]).
    pub(super) fn execute_inner(
        &self,
        batch: ExecBatch<'_>,
        after_fence: u64,
        queue: usize,
        sender: Sender,
    ) -> Result<(), Refused> {
        self.execute_inner_with_staged(batch, after_fence, queue, sender, &STAGED_GFX)
    }

    fn execute_inner_with_staged(
        &self,
        batch: ExecBatch<'_>,
        after_fence: u64,
        queue: usize,
        sender: Sender,
        staged_gfx: &StagedGfx,
    ) -> Result<(), Refused> {
        PROF_EXEC_CALLS.fetch_add(1, Ordering::Relaxed);
        let exec_guard = self.lock_execute();
        let _submitting = crate::oneblock::submitting();
        if self.is_terminal_failed_locked() {
            self.discard_unsent_lists(&Self::runs_of(&batch));
            drop(exec_guard);
            if let ExecBatch::Detached(d, o) = batch {
                crate::list::recycle(d, &o);
            }
            return Ok(());
        }
        crate::rt::refuse_lost(&Self::runs_of(&batch));
        let poisoned = Self::runs_of(&batch)
            .iter()
            .find_map(|l| l.fault_with(Some(self.backend)).map(|f| (l.id(), f)));
        if let Some((id, fault)) = poisoned {
            FAILED_SUBMITS.fetch_add(1, Ordering::Relaxed);
            let n = POISONED_BATCH.hit();
            if vesuvite_core::should_warn_pow2(n) {
                tracing::error!(
                    list = id,
                    ?fault,
                    hits = n,
                    "batch refused: a recording list was poisoned (logged at power-of-two hits)"
                );
            }
            self.discard_unsent_lists(&Self::runs_of(&batch));
            drop(exec_guard);
            if let ExecBatch::Detached(d, o) = batch {
                crate::list::recycle(d, &o);
            }
            return Ok(());
        }
        self.try_reap_in_flight();
        let mut exec_guard = match self.resolve_prepare_hazards(
            exec_guard,
            || Self::runs_of(&batch),
            matches!(batch, ExecBatch::Detached(..)),
            sender,
            staged_gfx,
        ) {
            PrepareLoopOutcome::Ready(guard) => guard,
            PrepareLoopOutcome::Refused { flight, unattributed } => {
                let ExecBatch::Detached(lists, order) = batch else {
                    unreachable!("refuses() takes detached batches only");
                };
                return Err(Refused { lists, order, flight, unattributed });
            }
            PrepareLoopOutcome::TerminalFailed(guard) | PrepareLoopOutcome::AbortUnattributed(guard) => {
                self.discard_unsent_lists(&Self::runs_of(&batch));
                drop(guard);
                if let ExecBatch::Detached(d, o) = batch {
                    crate::list::recycle(d, &o);
                }
                return Ok(());
            }
        };
        let prep_t0 = Instant::now();
        let entry_caught_up = self.gfx_caught_up();
        let mut clock = PrepClock::at(prep_t0);
        PREP.count(PrepCount::Calls, 1);
        let mut settle_after: Option<u64> = None;
        let mut known = ExecKnown::default();
        let mut send_t0: Option<Instant> = None;
        // An unsettled failed flight is reaped like an async one, so its detached lists outlive the card's use.
        let pending_async: Option<InFlightSubmit> = 'prep: {
            let detached_runs: Vec<&HostList>;
            let named: &[&HostList] = match &batch {
                ExecBatch::Borrowed(s) => s,
                ExecBatch::Detached(d, order) => {
                    detached_runs = order.iter().map(|&i| d[i].host()).collect();
                    &detached_runs
                }
            };
            let plan = ListRuns::plan(named);
            plan.note_skips(queue);
            let runs = plan.runs(named);
            let lists: &[&HostList] = &runs;
            if war_diag::war_on() {
                let _lease = crate::backend::parity_try_lease();
                for (lo, hi) in pre_copy_dsts(lists) {
                    war_diag::note_war_title_write(WarKind::PreCopy, lo, hi);
                }
            }
            clock.lap(PrepPhase::Plan);
            PREP.count(PrepCount::Lists, lists.len() as u64);
            let census = StepCensus::of(lists, vk_stats_on());
            let has_steps = census.steps > 0;
            census.note(&PREP);
            clock.lap(PrepPhase::Census);
            crate::shadow::let_go_idle();
            crate::descriptor::make_waiting();
            crate::slotfree::send();
            let prep_gen = PREP_GEN.fetch_add(1, Ordering::Relaxed) + 1;
            crate::shadow::preparing(prep_gen);
            clock.lap(PrepPhase::Begin);
            let mut asking = Some(ask_once_for_steps(lists, has_steps));
            clock.lap(PrepPhase::Ask);
            let mut held_guard = Some(exec_guard);
            let refresh_result = {
                let mut ctx = (&mut held_guard, &mut asking);
                run_refresh_with_retries(
                    &mut ctx,
                    sender,
                    matches!(batch, ExecBatch::Detached(..)),
                    RefreshCursor::default(),
                    |cursor| cursor.ran_title_step,
                    |_ctx, cursor| run_before_submit_batch(lists, cursor),
                    |_ctx| crate::shadow::take_snapshots(),
                    |_ctx| self.latest_in_flight_hazard(),
                    |_ctx| {
                        let h = self.hazard_before_prepare_with(lists, staged_gfx);
                        if let Hazard::Unattributed { shadow_id, from, to } = h {
                            HAZARD_UNATTRIBUTED.fetch_add(1, Ordering::Relaxed);
                            tracing::error!(
                                shadow_id,
                                from,
                                to,
                                ?sender,
                                "host: unattributed pending shadow write during OOM retry"
                            );
                        }
                        h
                    },
                    |ctx, hazard| {
                        if hazard == Hazard::FlushStaged {
                            PROF_HAZARD_CNT.fetch_add(1, Ordering::Relaxed);
                            let wt = Instant::now();
                            let staged = staged_gfx.take_held();
                            let flushed = self.submit_closed_async(staged);
                            PROF_WAIT_HAZARD_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            if let Err(e) = flushed {
                                STAGED_SUBMIT_FAILED.hit();
                                tracing::error!(
                                    error = %e,
                                    "host: staged submit failed during OOM retry; aborting dependent batch"
                                );
                                return false;
                            }
                            return !self.is_terminal_failed_locked();
                        }
                        drop(ctx.1.take());
                        drop(ctx.0.take());
                        self.settle_hazard(hazard);
                        *ctx.0 = Some(self.lock_execute());
                        if self.is_terminal_failed_locked() {
                            return false;
                        }
                        self.try_reap_in_flight();
                        true
                    },
                    |ctx| {
                        crate::shadow::preparing(prep_gen);
                        *ctx.1 = Some(ask_once_for_steps(lists, has_steps));
                    },
                )
            };
            exec_guard = held_guard.expect("execute_lock is held after refresh loop");
            if let Err((outcome, cursor)) = refresh_result {
                drop(asking);
                return self.abort_refresh(batch, outcome, cursor, sender, exec_guard);
            }
            clock.lap(PrepPhase::Refresh);
            if let Some((id, fault)) = lists.iter().find_map(|l| l.fault_with(Some(self.backend)).map(|f| (l.id(), f))) {
                drop(asking);
                FAILED_SUBMITS.fetch_add(1, Ordering::Relaxed);
                let n = POISONED_BATCH.hit();
                if vesuvite_core::should_warn_pow2(n) {
                    tracing::error!(
                        list = id,
                        ?fault,
                        hits = n,
                        "batch refused after its steps ran: a recording list was poisoned (logged at power-of-two hits)"
                    );
                }
                abandon_prepared(lists, usize::MAX, "a list poisoned by its steps");
                self.discard_unsent_lists(lists);
                drop(exec_guard);
                if let ExecBatch::Detached(d, o) = batch {
                    crate::list::recycle(d, &o);
                }
                return Ok(());
            }
            crate::rt::sent(lists);
            crate::shadow::take_snapshots();
            let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
            let prep_guard = war_diag::preparing(this_submission);
            let sparse = crate::sparse::send(self);
            if sparse.failed_maps > 0 {
                let hits = SPARSE_MAP_REFUSED.hit();
                if vesuvite_core::should_warn_pow2(hits) {
                    tracing::error!(
                        failed_maps = sparse.failed_maps,
                        failed_unmaps = sparse.failed_unmaps,
                        hits,
                        "host: sparse tile map failed; dependent batch refused and chunks kept for retry (logged at power-of-two hits)"
                    );
                }
                drop(asking);
                crate::shadow::ShadowOpBatch::take(this_submission).abandon("sparse bind failed", false);
                drop(prep_guard);
                let flight = InFlightSubmit { submission: this_submission, ..InFlightSubmit::default() };
                let err = format!(
                    "sparse bind failed ({} map(s)); dependent uploads and title lists were not sent",
                    sparse.failed_maps
                );
                break 'prep self.refuse_dependent_batch(
                    flight,
                    lists,
                    None,
                    None,
                    SideSendBatch::default(),
                    None,
                    &err,
                    staged_gfx,
                );
            } else if sparse.failed_unmaps > 0 {
                static FAILED_SPARSE_UNMAPS: AtomicU64 = AtomicU64::new(0);
                if vesuvite_core::should_warn_pow2(FAILED_SPARSE_UNMAPS.fetch_add(1, Ordering::Relaxed) + 1) {
                    tracing::error!(
                        failed_unmaps = sparse.failed_unmaps,
                        "sparse unmap binds failed: chunks kept and sent again next submission (logged at power-of-two hits)"
                    );
                }
            }
            let mut patches = crate::descriptor::cardrec::collect(this_submission);
            let object_uploads = crate::texevents::take_objects();
            crate::pieces::retry_owed();
            let pieces_copies = crate::pieces::take();
            self.texture_send(this_submission);
            crate::descriptor::cardrec::before_lists(&mut patches);
            crate::descriptor::cardrec::at_bind::hold_recorded_picks(lists);
            if patches.lacks_memory() {
                // Ahead of the small sends, the graphics heap's bytes and the zeros: a refused submission drops what it took of those, and the next one must have them.
                drop(asking);
                crate::texevents::requeue_objects(object_uploads);
                crate::shadow::ShadowOpBatch::take(this_submission).abandon("no upload memory for view records", false);
                drop(prep_guard);
                let flight = InFlightSubmit { submission: this_submission, ..InFlightSubmit::default() };
                break 'prep self.refuse_dependent_batch(
                    flight,
                    lists,
                    Some(Uploads::new(pieces_copies, Vec::new(), None)),
                    None,
                    SideSendBatch::default(),
                    None,
                    "no upload memory for the changed view records and tables; dependent title lists were not sent",
                    staged_gfx,
                );
            }
            crate::descriptor::cardrec::at_bind::hold_picked_structures(lists);
            if lists.iter().any(|list| list.reads_records()) {
                if lists.iter().any(|list| list.picks_records()) {
                    crate::descriptor::cardrec::at_bind::use_late_copies(lists);
                    crate::descriptor::cardrec::at_bind::count_homeless();
                    crate::descriptor::cardrec::count_nulls_for_picks();
                }
                crate::draw::compare_picked(lists);
                lists.iter().for_each(|list| list.named.before_run());
            }
            clock.lap(PrepPhase::Textures);
            let mut seen_open: FastSet<usize> = FastSet::default();
            let mut heap_writes = Vec::new();
            for l in lists {
                let (before, live) = (heap_writes.len(), l.live_serial());
                // What it copies from title memory it reads now, and a list ahead of it writes on the card alone.
                for copy in l.take_heap_writes(&mut heap_writes) {
                    if crate::draw::records_report::a_list_that_went_wrote(copy.from as u64, (copy.to - copy.from) as u64, live) {
                        crate::draw::records_report::overtaken(&copy);
                    }
                }
                crate::heapfeed::list_goes(&heap_writes[before..], live);
                l.take_copies_written().iter().for_each(|copy| copy.note_sent_written());
                let used = l.take_open_uses();
                for object in used.iter().filter(|o| o.in_class()) {
                    if !seen_open.insert(Arc::as_ptr(object) as usize) {
                        continue;
                    }
                    crate::bufobj::lock_event(object);
                    match crate::shadow::object_written(object) {
                        crate::bufobj::Closed::Sent => {
                            crate::bufobj::sent_at_submission(object.len as u64);
                            PREP.count(PrepCount::OpenSent, 1);
                        }
                        crate::bufobj::Closed::Ordered => PREP.count(PrepCount::OpenOrdered, 1),
                        crate::bufobj::Closed::BeforeUse => PREP.count(PrepCount::OpenBeforeUse, 1),
                    }
                }
            }
            clock.lap(PrepPhase::OpenUses);
            let small_owned = self.take_small_sends(this_submission);
            drop(asking);
            let (small_readback, small_copy_owned): (Vec<_>, Vec<_>) =
                small_owned.into_iter().partition(|send| send.copy.readback().is_some());
            PREP.count(PrepCount::SmallSends, (small_readback.len() + small_copy_owned.len()) as u64);
            clock.lap(PrepPhase::SmallSends);
            let heap_sends = crate::heapfeed::take_for_send(this_submission, &heap_writes);
            // Ahead of the last mappings, which bring the memory of every range taken here.
            let zeros = crate::fixed::alias::take_zeros();
            // Catch any sparse chunk taken while this was prepared.
            let late_sparse = if sparse.failed_unmaps == 0 || crate::sparse::has_pending_maps() {
                crate::sparse::send(self)
            } else {
                crate::sparse::SparseSent::default()
            };
            let uploads = Uploads::new(pieces_copies, small_copy_owned, heap_sends).with_zeros(std::iter::once(zeros).chain(crate::areas::take_zeros()));
            if late_sparse.failed_maps > 0 {
                let hits = SPARSE_MAP_REFUSED.hit();
                if vesuvite_core::should_warn_pow2(hits) {
                    tracing::error!(
                        failed_maps = late_sparse.failed_maps,
                        failed_unmaps = late_sparse.failed_unmaps,
                        hits,
                        "host: late sparse tile map failed; dependent batch refused and chunks kept for retry (logged at power-of-two hits)"
                    );
                }
                crate::texevents::requeue_objects(object_uploads);
                crate::shadow::ShadowOpBatch::take(this_submission).abandon("sparse bind failed", false);
                drop(small_readback);
                drop(prep_guard);
                let flight = InFlightSubmit { submission: this_submission, ..InFlightSubmit::default() };
                let err = format!(
                    "sparse bind failed ({} map(s)); dependent uploads and title lists were not sent",
                    late_sparse.failed_maps
                );
                break 'prep self.refuse_dependent_batch(
                    flight,
                    lists,
                    Some(uploads),
                    None,
                    SideSendBatch::default(),
                    None,
                    &err,
                    staged_gfx,
                );
            } else if late_sparse.failed_unmaps > 0 {
                static FAILED_SPARSE_LATE_UNMAPS: AtomicU64 = AtomicU64::new(0);
                if vesuvite_core::should_warn_pow2(FAILED_SPARSE_LATE_UNMAPS.fetch_add(1, Ordering::Relaxed) + 1) {
                    tracing::error!(
                        failed_unmaps = late_sparse.failed_unmaps,
                        "sparse unmap binds failed: chunks kept and sent again next submission (logged at power-of-two hits)"
                    );
                }
            }
            #[cfg(test)]
            let uploads = TEST_COPY_UPLOADS
                .with(|slot| slot.borrow_mut().take())
                .unwrap_or(uploads);
            PREP.count(PrepCount::HeapSends, uploads.heap.as_ref().map_or(0, |(queued, _)| queued.len() as u64));
            PREP.count(PrepCount::PieceCopies, uploads.pieces.len() as u64);
            clock.lap(PrepPhase::HeapFeed);
            let war = war_diag::war();
            if let Some(war) = war {
                let mut reads = Vec::new();
                shadow_buffer_reads(lists, &mut reads);
                let small = uploads.small.iter().chain(&small_readback);
                copy_up_reads(&mut reads, WarKind::SmallSend, small.map(|s| (s.upload.id(), s.offset, s.len)));
                if let Some((queued, _)) = &uploads.heap {
                    let heap = queued.iter().map(|q| (q.buffer.id(), q.offset, q.len));
                    copy_up_reads(&mut reads, WarKind::HeapFeed, heap);
                }
                self.record_war_reads(war, this_submission, reads);
            }
            let (mut copy_batch, mut fold) = match plan_upload_route(active_copy_mode(), uploads.phases()) {
                UploadRoute::CopyQueue => match self.try_record_and_submit_copy_queue(uploads) {
                    Ok(batch) => (batch, None),
                    Err(refused) => {
                        let hits = COPY_QUEUE_REFUSED.hit();
                        if vesuvite_core::should_warn_pow2(hits) {
                            tracing::error!(
                                why = refused.why,
                                hits,
                                "host: copy queue upload refused; dependent batch not sent (logged at power-of-two hits)"
                            );
                        }
                        crate::texevents::requeue_objects(object_uploads);
                        crate::shadow::ShadowOpBatch::take(this_submission).abandon("copy queue refused", false);
                        drop(small_readback);
                        drop(prep_guard);
                        let flight = InFlightSubmit { submission: this_submission, ..InFlightSubmit::default() };
                        let err = format!(
                            "the copy queue upload was refused ({}); its dependent title lists were not sent",
                            refused.why
                        );
                        break 'prep self.refuse_dependent_batch(
                            flight,
                            lists,
                            None,
                            None,
                            SideSendBatch::default(),
                            None,
                            &err,
                            staged_gfx,
                        );
                    }
                },
                UploadRoute::Side => (CopyQueueBatch::default(), Some(uploads)),
                UploadRoute::None => (CopyQueueBatch::default(), None),
            };
            let copy_val = copy_batch.fence_val;
            let copy_sub = copy_val.map(|cv| self.take_copy_submit(cv));
            if vk_stats_on() {
                if copy_batch.copy_send_stats.0 > 0 {
                    COPY_STAT_COPY_SEND_CNT.fetch_add(copy_batch.copy_send_stats.0, Ordering::Relaxed);
                    COPY_STAT_COPY_SEND_BYTES.fetch_add(copy_batch.copy_send_stats.1, Ordering::Relaxed);
                }
                if copy_batch.small_send_stats.0 > 0 {
                    COPY_STAT_SMALL_SEND_CNT.fetch_add(copy_batch.small_send_stats.0, Ordering::Relaxed);
                    COPY_STAT_SMALL_SEND_BYTES.fetch_add(copy_batch.small_send_stats.1, Ordering::Relaxed);
                }
            }
            clock.lap(PrepPhase::CopyRoute);
            let mut flight = InFlightSubmit {
                submission: this_submission,
                title_frame: crate::queue::presented() + 1,
                copy_fence_value: copy_sub.map_or(0, |s| s.fence_val),
                copy_line: copy_sub.map_or(0, |s| s.line),
                copy_serial: copy_sub.map_or(0, |s| s.serial),
                copy_cmd: copy_batch.cmd.take(),
                ..InFlightSubmit::default()
            };
            if !copy_batch.held.is_empty() {
                flight.retain_owned(Mutex::new(std::mem::take(&mut copy_batch.held)));
            }
            let mut txn = crate::resource::LayoutTxn::new(crate::resource::LayoutTxn::next_id());
            let mut phases = SubmissionPhases::new();
            let side_phase = phases.side_phase();
            let recorded = self.record_side_list(
                this_submission,
                object_uploads,
                small_readback,
                fold.as_ref(),
                patches,
                &mut txn,
                side_phase,
            );
            let mut side = match recorded {
                Ok(side) => side,
                Err(refused) => {
                    drop(prep_guard);
                    break 'prep self.refuse_behind_side(
                        flight,
                        lists,
                        fold.take(),
                        txn,
                        copy_val,
                        &refused,
                        staged_gfx,
                    );
                }
            };
            flight.side_cmd = side.cmd.take();
            if let Some(war) = war {
                let reads = std::mem::take(&mut side.war_reads);
                self.record_war_reads(war, this_submission, reads);
            }
            clock.lap(PrepPhase::SideSends);
            let bridged = self
                .ordered_runs(&plan, named, &mut flight)
                .and_then(|ordered| self.bridge_stencils(ordered, &mut flight));
            let (ordered, stencils) = match bridged {
                Ok(bridged) => bridged,
                Err(refused) => {
                    drop(prep_guard);
                    let err = format!(
                        "a helper list between title lists was refused ({}); dependent title lists were not sent",
                        refused.why
                    );
                    break 'prep self.refuse_dependent_batch(
                        flight,
                        lists,
                        fold.take(),
                        Some(txn),
                        side,
                        copy_val,
                        &err,
                        staged_gfx,
                    );
                }
            };
            stage_ordered_runs(&ordered, &mut phases, &mut txn);
            for (idx, twin, holds) in &stencils {
                txn.stage_stencil(phases.ordered_phase(*idx), twin, *holds);
            }
            #[cfg(test)]
            test_gate::pause(test_gate::Site::Staging);
            let mut moved = Vec::new();
            flight.behind_cmd =
                crate::copyback::behind(self, lists, this_submission, &mut moved, &mut txn, phases.behind_phase());
            clock.lap(PrepPhase::Behind);
            let lists_t0 = Instant::now();
            let mut held = 0;
            for l in lists {
                held += l.take_for_flight(&mut flight);
                l.attach_micro_captures_for_flight(&mut flight);
            }
            PREP.count(PrepCount::HeldCopies, held as u64);
            record_prep_subphase(PrepPhase::FlightLists, lists_t0.elapsed());
            if vk_stats_on() && !flight.readback_backs.is_empty() {
                flight.readback_stats = collect_readback_stats(lists);
            }
            self.record_card_fetch(&mut flight);
            if let Some(war) = war {
                self.record_war_reads(war, this_submission, flight_title_reads(&flight));
            }
            if diag_backs_on() && !flight.backs.is_empty() {
                self.diag_backs_snapshot(&flight);
            }
            clock.lap(PrepPhase::Flight);
            let sync_min = sync_each_list_min();
            let sync_each = sync_min > 0 && lists.len() >= sync_min;
            let has_backs = !flight.backs.is_empty();
            let has_mapped = flight
                .writes
                .iter()
                .any(|(_, w, _)| matches!(w, crate::queue::Written::Mapped(_)));
            let has_dump = crate::capture::dump_frame_active()
                || crate::capture::is_dumping_now()
                || (crate::capture::dump_frame().is_some() && lists.iter().any(|l| l.has_dump()));
            let readback = needs_readback_settle(self.sync_config, has_backs, has_mapped);
            let settle = plan_settle(sync_each, sync_submit_on(), has_dump, readback);
            let helpers = usize::from(flight.copy_cmd.is_some())
                + usize::from(flight.side_cmd.is_some())
                + usize::from(flight.behind_cmd.is_some())
                + usize::from(flight.card_fetch.is_some())
                + flight.sync_cmds.len();
            PREP.count(PrepCount::HelperLists, helpers as u64);
            clock.lap(PrepPhase::Settle);
            let prep_ns = prep_t0.elapsed().as_nanos() as u64;
            PROF_EXEC_PREP_NS.fetch_add(prep_ns, Ordering::Relaxed);
            PREP.note_endpoints(prep_ns, entry_caught_up, self.gfx_caught_up());
            clock.finish_into(&PREP);
            known.prep_ns = prep_ns;
            send_t0 = Some(Instant::now());
            drop(prep_guard);
            if settle != SettleMode::Async {
                if has_backs {
                    PROF_SYNC_BACKS.fetch_add(1, Ordering::Relaxed);
                }
                if has_mapped {
                    PROF_SYNC_MAPPED.fetch_add(1, Ordering::Relaxed);
                }
                if has_dump {
                    PROF_SYNC_CAP.fetch_add(1, Ordering::Relaxed);
                }
                if !has_backs && !has_mapped && !has_dump {
                    PROF_SYNC_OTHER.fetch_add(1, Ordering::Relaxed);
                }
            }
            let card_queue = crate::cardzones::queue_of(HOST_LISTS_RUN_ON);
            if copy_val.is_some() {
                crate::cardzones::behind(card_queue, crate::cardzones::WAIT_COPY);
            }
            if after_fence > 0 {
                crate::cardzones::behind(card_queue, crate::cardzones::WAIT_OTHER);
            }
            let mut staged = Some(staged_gfx.take_held());
            let staged_len = staged.as_ref().map_or(0, StagedBatch::len);
            let pre = plan_pre_batch(staged_len, self.has_unwaited_copy(), settle == SettleMode::PerList);
            if pre == PreBatch::Separate
                && let Some(batch) = staged.take()
                && let Err(e) = self.submit_closed_async(batch)
            {
                STAGED_SUBMIT_FAILED.hit();
                tracing::error!(error = %e, "host: pre-batch staged submit failed; dependent batch refused");
                txn.finish();
                hold_fold(&mut flight, fold.take());
                self.discard_unsent_graphics_helpers(&mut flight);
                if let Some(fetch) = &flight.card_fetch {
                    self.backend.discard_cmd_list(fetch.cmd);
                }
                self.discard_unsent_lists(lists);
                break 'prep self.fail_flight(
                    flight,
                    &mut side,
                    copy_val,
                    true,
                    &format!("pre-batch staged submit failed: {e}"),
                );
            }
            if settle == SettleMode::PerList {
                crate::cardzones::sending_as(self, card_queue, title_queue_of(queue));
                let sent = self.run_per_list(&mut flight, &mut side, &ordered, after_fence, fold.as_ref(), &mut txn, &phases);
                txn.finish();
                let sent_at = crate::cardzones::sent_at();
                hold_fold(&mut flight, fold.take());
                match sent {
                    Ok(()) => {
                        crate::cardzones::flight_sent(this_submission, card_queue, sent_at, lists);
                        if let Some(war) = war {
                            let _lease = crate::backend::parity_try_lease();
                            war.set_fence(this_submission, flight.fence_val);
                        }
                        self.finish_inline(flight, lists);
                        None
                    }
                    Err((e, gfx_settled)) => {
                        lists.iter().for_each(|l| crate::rt::never_ran(l));
                        self.fail_flight(flight, &mut side, copy_val, gfx_settled, &e)
                    }
                }
            } else {
                let pre_handles: Vec<CmdListHandle> = if pre == PreBatch::Merge {
                    staged.as_ref().map_or_else(Vec::new, StagedBatch::handles)
                } else {
                    Vec::new()
                };
                let handles = compose_gfx_batch(
                    &pre_handles,
                    flight.side_cmd,
                    ordered.iter().map(|&(cmd, _)| cmd),
                    flight.behind_cmd,
                    flight.card_fetch.as_ref().map(|cf| cf.cmd),
                );
                crate::cardzones::sending_as(self, card_queue, title_queue_of(queue));
                let submitted = self.submit_as_after(HOST_LISTS_RUN_ON, &handles, SubmitSource::Main, after_fence);
                let sent_at = crate::cardzones::sent_at();
                match submitted {
                    Ok(s) => {
                        if flight.side_cmd.is_some() {
                            self.commit_side_send(&mut side, &mut flight, s.fence_val, fold.as_ref());
                        }
                        #[cfg(test)]
                        test_gate::pause(test_gate::Site::AfterSubmitBeforeAccept);
                        let accepted = self.accept_layout_through(&mut txn, phases.last_phase());
                        txn.finish();
                        let v = s.fence_val;
                        if pre == PreBatch::Merge {
                            self.retire_cmds_tracked(s, &pre_handles);
                            if let Some(batch) = staged.take() {
                                batch.attach_to_flight(&mut flight);
                            }
                        }
                        if !accepted {
                            hold_fold(&mut flight, fold.take());
                            flight.fence_val = v;
                            flight.line = s.line;
                            flight.serial = s.serial;
                            self.fail_flight(flight, &mut side, copy_val, false, "terminal host failure")
                        } else {
                            hold_fold(&mut flight, fold.take());
                            self.stamp_card_fetch(&mut flight);
                            for l in lists {
                                l.note_submitted(v);
                            }
                            crate::cardzones::flight_sent(this_submission, card_queue, sent_at.signalling(v), lists);
                            flight.fence_val = v;
                            flight.line = s.line;
                            flight.serial = s.serial;
                            if let Some(war) = war {
                                let _lease = crate::backend::parity_try_lease();
                                war.set_fence(this_submission, v);
                            }
                            match settle {
                                SettleMode::Async => Some(flight),
                                SettleMode::Reaped => {
                                    settle_after = Some(v);
                                    Some(flight)
                                }
                                SettleMode::Inline => match self.settle_step(v, lists, "inline") {
                                    Ok(()) => {
                                        self.finish_inline(flight, lists);
                                        None
                                    }
                                    Err(e) => self.fail_flight(flight, &mut side, copy_val, false, &e),
                                },
                                SettleMode::PerList => unreachable!(),
                            }
                        }
                    }
                    Err(e) => {
                        txn.finish();
                        if pre == PreBatch::Merge
                            && let Some(batch) = staged.take()
                        {
                            self.destroy_staged(batch);
                        }
                        hold_fold(&mut flight, fold.take());
                        lists.iter().for_each(|l| crate::rt::never_ran(l));
                        self.fail_flight(flight, &mut side, copy_val, true, &format!("submit failed: {e}"))
                    }
                }
            }
        };
        if let Some(t) = send_t0 {
            let sent = Instant::now();
            known.send_ns = sent.duration_since(t).as_nanos() as u64;
            crate::overlay::frame_split::submitted(prep_t0, sent);
        }
        match pending_async {
            Some(mut flight) => {
                if let ExecBatch::Detached(d, o) = batch {
                    flight.detached = Some((d, o));
                }
                let flight_submission = flight.submission;
                let published = self.publish_in_flight(flight);
                if published {
                    start_reaper();
                } else if let Some(war) = war_diag::war() {
                    let _lease = crate::backend::parity_try_lease();
                    war.forget(flight_submission);
                }
                debug_assert!(staged_gfx.is_empty());
                release_lock_then_settle(exec_guard, || {
                    if published
                        && let Some(v) = settle_after.filter(|_| sender == Sender::Title)
                    {
                        let wt = Instant::now();
                        if !self.wait_reaped(v) {
                            tracing::error!(fence = v, "host: wait_reaped failed");
                        }
                        let waited = wt.elapsed().as_nanos() as u64;
                        known.wait_reaped_ns = waited;
                        PROF_WAIT_SYNC_NS.fetch_add(waited, Ordering::Relaxed);
                    }
                });
            }
            None => {
                debug_assert!(staged_gfx.is_empty());
                drop(exec_guard);
                if let ExecBatch::Detached(d, o) = batch {
                    crate::list::recycle(d, &o);
                }
            }
        }
        if sender == Sender::Title {
            EXEC_KNOWN.with(|k| k.set(known));
        }
        Ok(())
    }

    /// Whether the graphics timeline has completed everything submitted to it so far.
    fn gfx_caught_up(&self) -> bool {
        self.completed_fence_value() >= self.fence_value.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod release_tests {
    use super::{
        Hazard, HostList, MAX_OOM_RETRIES, OomAction, RefreshAbort, Sender, decide_oom_action, refuses,
        rollback_prepared_gpu_writes_with, run_refresh_with_retries,
    };
    use vesuvite_gpu_abi::CmdListHandle;
    use std::sync::Arc;

    #[test]
    fn a_release_pass_has_its_part_back_instead_of_waiting_for_a_pending_flight() {
        for hazard in [Hazard::Flight(7), Hazard::Reaping] {
            assert!(refuses(Sender::Release, true, hazard), "{hazard:?}");
            assert!(!refuses(Sender::Title, true, hazard), "a title thread waits: {hazard:?}");
            assert!(!refuses(Sender::Release, false, hazard), "a borrowed batch cannot be given back");
        }
        assert!(!refuses(Sender::Release, true, Hazard::None));
        assert_eq!(Hazard::of(7, true), Hazard::Flight(7), "the flight first: its landing ends the reap too");
        assert_eq!(Hazard::of(0, true), Hazard::Reaping);
        assert_eq!(Hazard::of(0, false), Hazard::None);
        assert_eq!(Hazard::Flight(7).flight(), 7);
        assert_eq!(Hazard::Reaping.flight(), 0);
    }

    #[test]
    fn terminal_oom_aborts_without_submitting_and_rolls_back_state() {
        for sender in [Sender::Title, Sender::Release] {
            for detached in [false, true] {
                let mut settled = 0u32;
                let res = run_refresh_with_retries(
                    &mut settled,
                    sender,
                    detached,
                    (0usize, false),
                    |c| c.1,
                    |_, (step, ran)| Err((step, ran)),
                    |_| {},
                    |_| Hazard::None,
                    |_| Hazard::None,
                    |s, _| {
                        *s += 1;
                        true
                    },
                    |_| {},
                );
                assert_eq!(res, Err((RefreshAbort::Aborted, (0, false))));
                assert_eq!(settled, 0);
            }
        }

        let mut settled = Vec::new();
        let exhausted = run_refresh_with_retries(
            &mut settled,
            Sender::Title,
            true,
            (1usize, false),
            |c| c.1,
            |_, c| Err(c),
            |_| {},
            |_| Hazard::Flight(11),
            |_| Hazard::None,
            |s, h| {
                s.push(h);
                true
            },
            |_| {},
        );
        assert_eq!(exhausted, Err((RefreshAbort::Aborted, (1, false))));
        assert_eq!(settled.len() as u32, MAX_OOM_RETRIES);

        let mut snaps = 0u32;
        let release_after_title = run_refresh_with_retries(
            &mut snaps,
            Sender::Release,
            true,
            (2usize, true),
            |c| c.1,
            |_, c| Err(c),
            |n| *n += 1,
            |_| Hazard::Flight(12),
            |_| Hazard::None,
            |_, _| panic!("release sender must never settle"),
            |_| panic!("release sender must never resume"),
        );
        assert_eq!(release_after_title, Err((RefreshAbort::Aborted, (2, true))));
        assert_eq!(snaps, 1);

        let mut dummy = ();
        let release_before_title = run_refresh_with_retries(
            &mut dummy,
            Sender::Release,
            true,
            (0usize, false),
            |c| c.1,
            |_, c| Err(c),
            |_| panic!("no title step ran"),
            |_| Hazard::Flight(13),
            |_| Hazard::None,
            |_, _| panic!("release sender must never settle"),
            |_| panic!("release sender must never resume"),
        );
        assert_eq!(
            release_before_title,
            Err((RefreshAbort::Refused { flight: 13, unattributed: false }, (0, false)))
        );

        let list = HostList::new(CmdListHandle::from_parts(0x9010, 1));
        let sh1 = crate::shadow::window_for_test(0x6100_0000, 0x1_0000);
        let sh2 = crate::shadow::window_for_test(0x6200_0000, 0x1_0000);
        list.defer_gpu_write(&sh1, 0x6100_0000, 0x1000);
        list.defer_gpu_write(&sh1, 0x6100_0000, 0x1000);
        list.defer_gpu_write(&sh2, 0x6200_0000, 0x1000);
        let serial = list.live_serial();
        assert_ne!(serial, 0);
        assert!(crate::reclaim::HOST.is_live(serial));
        let mut rolled = Vec::new();
        rollback_prepared_gpu_writes_with(&[&list], 2, |sh, addr, end| {
            rolled.push((Arc::as_ptr(sh) as usize, addr, end));
        });
        assert_eq!(rolled, vec![(Arc::as_ptr(&sh1) as usize, 0x6100_0000, 0x6100_1000)]);
        list.release();
        assert_eq!(list.live_serial(), 0);
        assert!(!crate::reclaim::HOST.is_live(serial));
        assert!(list.released());
    }

    #[test]
    fn oom_resume_rechecks_prepare_hazard_before_resuming() {
        let mut events: Vec<String> = Vec::new();
        let mut run_calls = 0usize;
        let mut prep_checks = 0usize;
        let mut ctx = (&mut events, &mut run_calls, &mut prep_checks);
        let res = run_refresh_with_retries(
            &mut ctx,
            Sender::Title,
            true,
            (0usize, false),
            |c| c.1,
            |ctx, (step, ran)| {
                *ctx.1 += 1;
                ctx.0.push(format!("run:{step}"));
                if *ctx.1 == 1 { Err((1, ran)) } else { Ok(()) }
            },
            |_| {},
            |_| Hazard::Flight(5),
            |ctx| {
                *ctx.2 += 1;
                if *ctx.2 == 1 {
                    ctx.0.push("prep:9".to_string());
                    Hazard::Flight(9)
                } else {
                    ctx.0.push("prep:none".to_string());
                    Hazard::None
                }
            },
            |ctx, h| {
                ctx.0.push(format!("settle:{}", h.flight()));
                true
            },
            |ctx| ctx.0.push("resume".to_string()),
        );
        assert_eq!(res, Ok(()));
        assert_eq!(
            events,
            vec!["run:0", "settle:5", "prep:9", "settle:9", "prep:none", "resume", "run:1"]
        );

        let mut persistent_runs = 0usize;
        let mut persistent_settles = 0u32;
        let mut pctx = (&mut persistent_runs, &mut persistent_settles);
        let aborted = run_refresh_with_retries(
            &mut pctx,
            Sender::Title,
            true,
            (0usize, false),
            |c| c.1,
            |ctx, c| {
                *ctx.0 += 1;
                Err(c)
            },
            |_| {},
            |_| Hazard::Flight(5),
            |_| Hazard::Flight(9),
            |ctx, _| {
                *ctx.1 += 1;
                true
            },
            |_| panic!("must never resume while prepare hazard persists"),
        );
        assert_eq!(aborted, Err((RefreshAbort::Aborted, (0, false))));
        assert_eq!(persistent_runs, 1);
        assert_eq!(persistent_settles, MAX_OOM_RETRIES);

        let mut flush_attempts = 0u32;
        let flush_aborted = run_refresh_with_retries(
            &mut flush_attempts,
            Sender::Title,
            false,
            (0usize, false),
            |c| c.1,
            |_, c| Err(c),
            |_| {},
            |_| Hazard::FlushStaged,
            |_| panic!("must abort immediately when FlushStaged fails"),
            |attempts, h| {
                assert_eq!(h, Hazard::FlushStaged);
                *attempts += 1;
                false
            },
            |_| panic!("must never resume after failed FlushStaged"),
        );
        assert_eq!(flush_aborted, Err((RefreshAbort::Aborted, (0, false))));
        assert_eq!(flush_attempts, 1);

        assert_eq!(
            decide_oom_action(Sender::Release, true, false, Hazard::Flight(9), 1),
            OomAction::Refuse { flight: 9, unattributed: false }
        );
        assert_eq!(
            decide_oom_action(
                Sender::Release,
                true,
                false,
                Hazard::Unattributed { shadow_id: 1, from: 0, to: 16 },
                1
            ),
            OomAction::Refuse { flight: 0, unattributed: true }
        );
        assert_eq!(
            decide_oom_action(Sender::Release, true, true, Hazard::Flight(9), 1),
            OomAction::Abort
        );
    }
}

#[cfg(test)]
mod prep_tests {
    use super::{ExecKnown, LinuxStep, PrepClock, PrepCount, PrepPhase, PrepStats, StepCensus, title_queue_of};
    use crate::cardzones::TitleQueue;
    use std::time::Duration;

    #[test]
    fn gfx_caught_up_endpoint_categories_le_prep() {
        let stats = PrepStats::new();
        stats.count(PrepCount::Calls, 3);
        let mut prep_total = 0u64;
        for (prep_ns, entry, exit) in [(4_000_000u64, true, false), (2_000_000, false, true), (1_000_000, true, true), (3_000_000, false, false)] {
            stats.note_endpoints(prep_ns, entry, exit);
            prep_total += prep_ns;
        }
        let window = stats.take();
        assert_eq!(window.gfx_entry_caught_up_ns, 5_000_000);
        assert_eq!(window.gfx_exit_caught_up_ns, 3_000_000);
        assert!(window.gfx_entry_caught_up_ns <= prep_total && window.gfx_exit_caught_up_ns <= prep_total);
        let line = window.line(1.0, false).expect("calls were counted");
        assert!(line.contains(" gfx_entry_caught_up_ms=5.00 gfx_exit_caught_up_ms=3.00 "), "{line}");
        stats.count(PrepCount::Calls, 1);
        stats.note_endpoints(9_000_000, false, false);
        let quiet = stats.take();
        assert_eq!((quiet.gfx_entry_caught_up_ns, quiet.gfx_exit_caught_up_ns), (0, 0), "a window is read once");
    }

    #[test]
    fn longest_call_breakdown_sums_to_its_total() {
        let stats = PrepStats::new();
        stats.count(PrepCount::Calls, 2);
        let mut slow = PrepClock::at(std::time::Instant::now() - Duration::from_millis(20));
        super::record_prep_subphase(PrepPhase::SideStage, Duration::from_millis(3));
        slow.lap_into(&stats, PrepPhase::SideSends);
        slow.lap_into(&stats, PrepPhase::Behind);
        slow.finish_into(&stats);
        let mut quick = PrepClock::at(std::time::Instant::now() - Duration::from_millis(1));
        quick.lap_into(&stats, PrepPhase::Plan);
        quick.finish_into(&stats);
        let window = stats.take();
        let (total, laps) = window.longest.expect("a call was offered");
        assert_eq!(laps.iter().sum::<u64>(), total, "the parts of the longest call are its whole");
        assert_eq!(laps[PrepPhase::SideStage as usize], 3_000_000);
        assert!(total >= 20_000_000 && laps[PrepPhase::Plan as usize] == 0, "the shorter call did not replace it");
        let line = window.line(1.0, false).expect("calls were counted");
        assert!(line.contains(" longest=[total=2"), "{line}");
        assert!(line.contains(" side_stage=3.00"), "{line}");
        assert_eq!(stats.take().longest, None, "a window is read once");
    }

    #[test]
    fn detached_send_records_unphased_through_the_shared_timing_scope() {
        let stats = PrepStats::new();
        let named = ExecKnown { prep_ns: 1_000_000, send_ns: 1_000_000, wait_reaped_ns: 0 };
        let out = super::timed_title_send(&stats, || {
            super::EXEC_KNOWN.with(|k| k.set(named));
            std::thread::sleep(Duration::from_millis(8));
            7
        });
        assert_eq!(out, 7, "the scope hands back what the send returned");
        let window = stats.take();
        assert!(window.unphased_ns >= 6_000_000, "the wall past the named parts is unphased: {}", window.unphased_ns);
        assert_eq!(window.unphased_clamped, 0);
        super::timed_title_send(&stats, || {
            super::EXEC_KNOWN.with(|k| k.set(ExecKnown { prep_ns: 60_000_000_000, ..named }));
        });
        assert_eq!(stats.take().unphased_clamped, 1, "named parts past the wall are counted");
        super::EXEC_KNOWN.with(|k| k.set(named));
        super::timed_title_send(&stats, || std::thread::sleep(Duration::from_millis(3)));
        let window = stats.take();
        assert!(window.unphased_ns >= 3_000_000 && window.unphased_clamped == 0, "a send that names nothing starts from nothing, not the last send's parts");
    }

    #[test]
    fn a_call_spanning_a_drain_loses_no_probe_data() {
        let stats = PrepStats::new();
        stats.count(PrepCount::Calls, 1);
        let before = stats.take();
        assert_eq!(before.counts[PrepCount::Calls as usize], 1);
        let mut clock = PrepClock::at(std::time::Instant::now() - Duration::from_millis(4));
        clock.lap_into(&stats, PrepPhase::Plan);
        clock.finish_into(&stats);
        stats.note_endpoints(4_004_000, true, true);
        stats.note_unphased(9_000_000, ExecKnown { prep_ns: 4_004_000, ..ExecKnown::default() });
        let after = stats.take();
        assert_eq!(after.counts[PrepCount::Calls as usize], 0, "the call was counted in the window before");
        assert!(!after.is_empty());
        let line = after.line(1.0, false).expect("completed probe data is never dropped");
        assert!(line.starts_with("prep_phases: calls=0.0 "), "{line}");
        assert!(line.contains(" gfx_entry_caught_up_ms=4.00 gfx_exit_caught_up_ms=4.00 unphased_ms=5.00 "), "{line}");
        assert!(line.contains(" longest=[total="), "{line}");
        let (total, parts) = after.longest_ns().expect("the longest call survived the drain");
        assert_eq!(parts.iter().map(|&(_, ns)| ns).sum::<u64>(), total);
        assert!(parts.iter().any(|&(name, ns)| name == "plan" && ns == total));
        assert_eq!(stats.take().line(1.0, false), None, "and it is reported once");
    }

    #[test]
    fn unphased_identity_and_clamp_count() {
        let stats = PrepStats::new();
        stats.count(PrepCount::Calls, 3);
        let known = ExecKnown { prep_ns: 4_000_000, send_ns: 3_000_000, wait_reaped_ns: 1_000_000 };
        stats.note_unphased(10_000_000, known);
        stats.note_unphased(8_000_000, known);
        stats.note_unphased(7_000_000, known);
        let window = stats.take();
        assert_eq!(window.unphased_ns, 2_000_000, "wall - known, nothing for a call whose parts outgrew its wall");
        assert_eq!(window.unphased_clamped, 1, "only the 7 ms call named more than its wall");
        let line = window.line(1.0, false).expect("calls were counted");
        assert!(line.contains(" unphased_ms=2.00 unphased_clamped=1.0 "), "{line}");
    }

    #[test]
    fn a_batch_sent_to_a_host_queue_counts_under_the_title_queue_it_was_recorded_for() {
        assert_eq!(title_queue_of(crate::queues::GRAPHICS), TitleQueue::Direct);
        assert_eq!(title_queue_of(crate::queues::COMPUTE), TitleQueue::Compute);
        assert_eq!(title_queue_of(crate::cardzones::COPY), TitleQueue::Copy);
    }

    #[test]
    fn the_window_is_per_frame_and_taking_it_clears_it() {
        let stats = PrepStats::new();
        stats.count(PrepCount::Calls, 18);
        stats.count(PrepCount::Lists, 90);
        stats.count(PrepCount::HelperLists, 30);
        stats.time(PrepPhase::Refresh, Duration::from_millis(40));
        stats.time(PrepPhase::Refresh, Duration::from_millis(14));
        stats.time(PrepPhase::Behind, Duration::from_millis(4));
        let window = stats.take();
        let line = window.line(2.0, false).expect("calls were counted");
        assert!(line.starts_with("prep_phases: calls=9.0 total_ms=29.00 ["), "{line}");
        assert!(line.contains(" refresh=27.00 "), "{line}");
        assert!(line.contains(" behind=2.00 "), "{line}");
        assert!(line.contains("[plan=0.00 "), "{line}");
        assert!(line.contains("lists=45.0 steps=0.0 kinds=off helper_lists=15.0 "), "{line}");
        assert_eq!(stats.take().line(2.0, false), None, "a window is read once");
    }

    #[test]
    fn every_phase_has_a_name_in_its_place() {
        assert_eq!(PrepPhase::NAMES[PrepPhase::Plan as usize], "plan");
        assert_eq!(PrepPhase::NAMES[PrepPhase::Refresh as usize], "refresh");
        assert_eq!(PrepPhase::NAMES[PrepPhase::Settle as usize], "settle");
        assert_eq!(PrepPhase::NAMES[PrepPhase::SideStage as usize], "side_stage");
        assert_eq!(PrepPhase::NAMES[PrepPhase::AskRanges as usize], "ask_ranges");
        assert_eq!(PrepPhase::N, PrepPhase::FlightLists as usize + 1);
        assert_eq!(PrepCount::N, PrepCount::HelpersOpenedHere as usize + 1);
    }

    #[test]
    fn the_window_line_names_the_sub_laps() {
        let stats = PrepStats::new();
        stats.count(PrepCount::Calls, 1);
        stats.time(PrepPhase::SideStage, Duration::from_millis(3));
        stats.time(PrepPhase::AskRanges, Duration::from_millis(2));
        let line = stats.take().line(1.0, false).expect("calls were counted");
        assert!(line.contains(" side_stage=3.00 "), "{line}");
        assert!(line.contains(" ask_ranges=2.00 "), "{line}");
    }

    #[test]
    fn a_sub_lap_is_taken_out_of_the_lap_that_ends_it_so_the_parts_sum_to_the_whole() {
        let stats = PrepStats::new();
        let mut clock = PrepClock::at(std::time::Instant::now() - Duration::from_millis(10));
        super::record_prep_subphase(PrepPhase::SideStage, Duration::from_millis(3));
        clock.lap_into(&stats, PrepPhase::SideSends);
        let window = stats.take();
        assert_eq!(window.ns[PrepPhase::SideStage as usize], 3_000_000);
        assert!(window.ns[PrepPhase::SideSends as usize] >= 7_000_000);
        let whole: u64 = window.ns.iter().sum();
        assert!(whole >= 10_000_000 && whole < 10_000_000 + 5_000_000, "the lap counted once: {whole}");
        super::record_prep_subphase(PrepPhase::AskRanges, Duration::from_secs(60));
        clock.lap_into(&stats, PrepPhase::Ask);
        let window = stats.take();
        assert_eq!(window.ns[PrepPhase::Ask as usize], 0, "a sub-lap cannot outgrow its lap");
        assert!(window.ns[PrepPhase::AskRanges as usize] < 1_000_000_000);
        clock.lap_into(&stats, PrepPhase::Behind);
        assert_eq!(stats.take().ns[PrepPhase::AskRanges as usize], 0, "a sub-lap is taken once");
    }

    #[test]
    fn a_lap_goes_to_the_phase_it_ends_and_the_next_starts_where_it_stopped() {
        let stats = PrepStats::new();
        let mut clock = PrepClock::at(std::time::Instant::now() - Duration::from_millis(5));
        clock.lap_into(&stats, PrepPhase::Plan);
        clock.lap_into(&stats, PrepPhase::Begin);
        let window = stats.take();
        assert!(window.ns[PrepPhase::Plan as usize] >= 5_000_000);
        assert!(window.ns[PrepPhase::Begin as usize] < 5_000_000, "the second lap starts at the first's end");
        assert_eq!(window.ns[PrepPhase::Refresh as usize], 0);
    }

    #[test]
    fn steps_are_counted_by_kind_only_when_asked() {
        let steps = [LinuxStep::Copy(1, 2, 3), LinuxStep::Fill(1, 2, 3), LinuxStep::Copy(4, 5, 6)];
        let mut by_kind = StepCensus::default();
        by_kind.add(&steps, true);
        assert_eq!(by_kind, StepCensus { steps: 3, copy: 2, fill: 1, ..StepCensus::default() });
        let mut total = StepCensus::default();
        total.add(&steps, false);
        assert_eq!(total, StepCensus { steps: 3, ..StepCensus::default() });
    }

    #[test]
    fn the_kind_breakdown_prints_only_when_counted() {
        let stats = PrepStats::new();
        stats.count(PrepCount::Calls, 1);
        stats.count(PrepCount::CopySteps, 4);
        let window = stats.take();
        assert!(window.line(1.0, true).unwrap().contains("copy=4.0 fill=0.0 gpu_write=0.0"));
        assert!(window.line(1.0, false).unwrap().contains("kinds=off"));
    }
}

#[cfg(test)]
mod refused_fill_tests {
    use crate::host::linux::{
        ExecBatch, FAILED_SUBMITS, Host, HostList, LinuxStep, MockDomainBackend, POISONED_BATCH, Sender,
    };
    use vesuvite_gpu_abi::{CmdListHandle, HostBackend};
    use std::sync::atomic::Ordering;

    fn submits(b: &dyn HostBackend) -> u64 {
        b.submitted_values().iter().sum()
    }

    #[test]
    fn a_refused_deferred_fill_poisons_its_list_and_refuses_the_batch_after_its_steps_ran() {
        let mock = MockDomainBackend::new([0, 1, 2], true, false);
        let host = Host::create_with_backend(mock).expect("mock host");
        let mut scratch = [0xA5u8; 8];
        let l = HostList::new(CmdListHandle::from_parts(1301, 1));
        let _ = l.recording().cmd();
        l.deferred.lock().unwrap().steps.push(LinuxStep::Fill(scratch.as_mut_ptr() as usize, 0x100, 8));
        assert_eq!(l.fault_with(None), None, "poisoned only when the fill runs at submission");
        let (failed, poisoned, before) = (FAILED_SUBMITS.load(Ordering::Relaxed), POISONED_BATCH.get(), submits(mock));
        assert!(host.execute_inner(ExecBatch::Borrowed(&[&l]), 0, crate::queues::GRAPHICS, Sender::Title).is_ok());
        host.flush_submit_worker();
        assert_eq!(submits(mock), before, "a list whose fill read was refused never reaches queue_submit");
        assert!(FAILED_SUBMITS.load(Ordering::Relaxed) > failed);
        assert!(POISONED_BATCH.get() > poisoned);
        assert_eq!(scratch, [0xA5; 8], "the refused read wrote no zeros into the scratch");
        assert!(l.released(), "the refused list is released, not left half-sent");
        host.quiesce_for_shutdown();
    }

    fn prefix_then_fault(_: usize, into: &mut [u8]) -> crate::titleread::Readout {
        into[..2].copy_from_slice(&[0xDE, 0xAD]);
        crate::titleread::Readout::Unreadable
    }

    #[test]
    fn a_refresh_whose_read_faulted_after_a_prefix_refuses_the_batch_and_leaves_the_copy_whole() {
        use crate::askwhy::{Ask, Who};
        use vesuvite_gpu_abi::BufferId;
        use std::sync::Arc;

        let mock = MockDomainBackend::new([0, 1, 2], true, false);
        let host = Host::create_with_backend(mock).expect("mock host");
        let title = vec![7u8; 64];
        let mut held = vec![0xA5u8; 64];
        let at = title.as_ptr() as usize;
        let copy = Arc::new(crate::shadow::Shadow::mapped_for_test(BufferId::from_parts(0x7601, 1), held.as_mut_ptr(), at as u64, 64));
        let l = HostList::new(CmdListHandle::from_parts(1302, 1));
        let _ = l.recording().cmd();
        l.deferred.lock().unwrap().steps.push(LinuxStep::Refresh(copy, at, 64, Ask::sizeless(Who::Fill)));
        let (failed, poisoned, before) = (FAILED_SUBMITS.load(Ordering::Relaxed), POISONED_BATCH.get(), submits(mock));
        let out = crate::shadow::with_test_read(prefix_then_fault, || {
            host.execute_inner(ExecBatch::Borrowed(&[&l]), 0, crate::queues::GRAPHICS, Sender::Title).is_ok()
        });
        assert!(out);
        host.flush_submit_worker();
        assert_eq!(submits(mock), before, "a list over a copy whose refresh faulted never reaches queue_submit");
        assert!(FAILED_SUBMITS.load(Ordering::Relaxed) > failed);
        assert!(POISONED_BATCH.get() > poisoned, "refused by the poison check after the refresh ran");
        assert!(held.iter().all(|&b| b == 0xA5), "no prefix of the faulted read reached the copy the list reads");
        assert!(l.released(), "the refused list is released, not left half-sent");
        host.quiesce_for_shutdown();
    }
}

#[cfg(test)]
mod micro_capture_flight_tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Condvar, Mutex};
    use std::time::Duration;

    use vesuvite_gpu_abi::{BackendError, BufferId, CmdListHandle, QueueKind};
    use vesuvite_perf_format::v1;

    use super::super::micro_capture::test_support::{
        MockMicroCaptureBackend, SessionTestGuard, TempVeprof,
    };
    use super::super::micro_capture::{
        DispatchCaptureMeta, MAX_GPU_STAGING_POOL_BYTES, MAX_PASS_CAPTURE_BYTES, ObservedBindPlan,
        ObservedBufferBinding, ObservedStageSnapshot, PendingMicroCapture,
        claim_window_for_test, producer_admits_for_test, record_claimed_for_test, reserved_quota_for_test,
        test_pipeline_id,
    };
    use super::super::{Host, HostList, InFlightSubmit, SideSendBatch, SubmitSource, test_gate};

    fn enabled_cfg() -> v1::PipelineInputConfig {
        v1::PipelineInputConfig {
            enabled: true,
            max_samples_per_pipeline: 3,
            max_pass_bytes: MAX_PASS_CAPTURE_BYTES,
            max_staging_pool_bytes: MAX_GPU_STAGING_POOL_BYTES,
            max_host_backlog_bytes: 0,
            hash_filter: Vec::new(),
            pair_selection: String::new(),
        }
    }

    fn make_pending_capture(
        host: &Host,
        mock: &'static MockMicroCaptureBackend,
        session_id: u64,
        op_token: u64,
        name: &str,
        hash: &str,
        size_bytes: u64,
    ) -> (PendingMicroCapture, BufferId, u64) {
        let lease = host
            .try_allocate_micro_capture_staging(mock, size_bytes)
            .expect("allocate staging lease");
        let buf = lease.buffer();
        let key = test_pipeline_id(name);
        let list = HostList::new(CmdListHandle::from_parts(2000 + op_token as u32, 1));
        let plan = ObservedBindPlan {
            op_token,
            session_id,
            pipeline_id: key,
            pipeline_name: name.to_owned(),
            stages: vec![ObservedStageSnapshot {
                stage: v1::ShaderStageKind::Compute,
                shader_hash: hash.to_owned(),
            }],
            buffers: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            unsupported: vec![crate::host::micro_capture::UnsupportedBindingEntry::for_test()],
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
        let mut tmp = InFlightSubmit::default();
        list.attach_micro_captures_for_flight(&mut tmp);
        list.note_submitted(1);
        let mut cap = tmp.micro_captures.pop().expect("captured pending");
        cap.staging = Some(lease);
        (cap, buf, key)
    }

    #[test]
    fn fail_flight_delayed_fence_cancels_before_wait_retains_staging_and_enforces_pool_cap() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(enabled_cfg()));
        let sid = session.session_id();

        let fit_bytes = super::super::micro_capture::MAX_STAGING_CLASS_BYTES + 8 * 1024 * 1024;
        let held_bytes = MAX_GPU_STAGING_POOL_BYTES - fit_bytes;
        let over_bytes = fit_bytes + 8 * 1024 * 1024;
        let (cap, buf_id, key) =
            make_pending_capture(&host, mock, sid, 1, "delayed_pipe", "1111222233334444", held_bytes);
        assert_eq!(reserved_quota_for_test(key), 1);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), held_bytes);

        let saw_wait_with_zero_quota = Arc::new(AtomicBool::new(false));
        let saw_flag = Arc::clone(&saw_wait_with_zero_quota);
        let key_for_cb = key;
        mock.set_on_fence_wait(move |_, _| {
            if reserved_quota_for_test(key_for_cb) == 0 {
                saw_flag.store(true, Ordering::SeqCst);
            }
        });

        let lease_clone = Arc::clone(cap.staging.as_ref().unwrap());
        let flight = InFlightSubmit {
            fence_val: 5,
            submission: 1,
            micro_captures: vec![cap],
            micro_capture_leases: vec![lease_clone],
            ..Default::default()
        };
        let unsettled = host
            .fail_flight(flight, &mut SideSendBatch::default(), Some(1), false, "delayed fence")
            .expect("unsettled gfx flight stays in flight");
        assert!(
            saw_wait_with_zero_quota.load(Ordering::SeqCst),
            "quota must cancel at fail_flight entry BEFORE wait_copy_fence"
        );
        assert!(host.publish_in_flight(unsettled));

        assert_eq!(mock.destroy_count(buf_id), 0, "staging must stay live before fence 5 completes");
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), held_bytes);
        assert_eq!(reserved_quota_for_test(key), 0);
        assert!(
            host.try_allocate_micro_capture_staging(mock, over_bytes).is_none(),
            "held + over exceeds the pool cap"
        );
        let competing = host
            .try_allocate_micro_capture_staging(mock, fit_bytes)
            .expect("held + fit fills the pool cap exactly");
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), MAX_GPU_STAGING_POOL_BYTES);
        drop(competing);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), held_bytes);

        mock.set_fence_completed(host.fence, 5);
        host.reap_in_flight();
        assert_eq!(mock.destroy_count(buf_id), 1, "staging frees once fence 5 completes");
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);

        let read = session.finish_and_read_strict();
        assert!(read.capture.pipeline_inputs.is_empty());
        assert_eq!(
            read.capture.footers.last().unwrap().input_dropped_flight_failed,
            1,
            "FlightFailed must be counted exactly once"
        );
    }

    #[test]
    fn sync_submit_rejection_and_retry_without_reset_keeps_staging_alive() {
        let _guard = SessionTestGuard::new();
        let mock = MockMicroCaptureBackend::new_leaked();
        let host = Host::create_with_backend(mock).expect("mock host");
        let session = TempVeprof::start(Some(enabled_cfg()));
        let sid = session.session_id();

        let list = HostList::new(CmdListHandle::from_parts(2101, 1));
        let key = test_pipeline_id("retry_pipe");
        let plan = ObservedBindPlan {
            op_token: 10,
            session_id: sid,
            pipeline_id: key,
            pipeline_name: "retry_pipe".to_owned(),
            stages: vec![ObservedStageSnapshot {
                stage: v1::ShaderStageKind::Compute,
                shader_hash: "9999aaaabbbbcccc".to_owned(),
            }],
            buffers: vec![ObservedBufferBinding {
                stage: v1::ShaderStageKind::Compute,
                source: v1::BindingSourceKind::RootCbv,
                root_slot: 0,
                table_slot_offset: 0,
                writable_uav: false,
                title_gpu_va: 0x8000_0000,
                buffer: BufferId::from_parts(2150, 1),
                byte_offset: 0,
                byte_len: 1024,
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
        assert!(record_claimed_for_test(&host, mock, &list, list.unnamed(), plan, meta));
        let staging_buf = list.deferred.lock().unwrap().micro_capture_leases[0].buffer();
        assert_eq!(reserved_quota_for_test(key), 1);

        mock.push_submit_result(Err(BackendError::Other("transient sync reject".into())));
        mock.push_submit_result(Ok(()));
        let retry_saw_live_staging = Arc::new(AtomicBool::new(false));
        let submit_num = Arc::new(AtomicUsize::new(0));
        let live_flag = Arc::clone(&retry_saw_live_staging);
        let submit_num_cb = Arc::clone(&submit_num);
        mock.set_on_submit(move || {
            let n = submit_num_cb.fetch_add(1, Ordering::SeqCst);
            if n == 1 && mock.destroy_count(staging_buf) == 0 {
                live_flag.store(true, Ordering::SeqCst);
            }
        });

        host.execute(&[&list]);
        assert!(!list.released(), "recoverable sync rejection keeps list borrowable for retry");
        assert_eq!(mock.destroy_count(staging_buf), 0, "HostList retains Arc<StagingLease> across rejection");
        assert!(host.micro_capture_hub().live_staging_bytes() > 0);
        assert_eq!(reserved_quota_for_test(key), 0, "quota released at fail_flight entry");

        host.execute(&[&list]);
        assert!(retry_saw_live_staging.load(Ordering::SeqCst), "staging stayed live during retry");
        assert!(list.released(), "successful retry marks list submitted and releases HostList clone");
        assert_eq!(mock.destroy_count(staging_buf), 0, "flight still holds final Arc<StagingLease> until fence");
        assert!(host.micro_capture_hub().live_staging_bytes() > 0);

        let submitted_fence = host.fence_value.load(Ordering::Acquire);
        mock.set_fence_completed(host.fence, submitted_fence);
        host.reap_in_flight();
        assert_eq!(mock.destroy_count(staging_buf), 1, "final clone frees on fence reap");
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);

        let read = session.finish_and_read_strict();
        assert_eq!(read.capture.footers.last().unwrap().input_dropped_flight_failed, 1);
    }

    #[test]
    fn non_device_loss_worker_error_quarantines_accepted_flight_staging_until_fence_or_confirmed_loss() {
        let _guard = SessionTestGuard::new();
        let four_mib = 4 * 1024 * 1024;
        let two_mib = 2 * 1024 * 1024;

        let setup_non_lost_pair = |session_id: u64, tag: &str| {
            let mock = MockMicroCaptureBackend::new_leaked();
            mock.use_async_reservations.store(true, Ordering::Release);
            let host = Host::create_with_backend(mock).expect("mock host");
            let latched = Arc::new((Mutex::new(false), Condvar::new()));
            let latched_cb = Arc::clone(&latched);
            host.set_test_failure_hook(move |_| {
                let (mu, cv) = &*latched_cb;
                *mu.lock().unwrap() = true;
                cv.notify_all();
            });
            mock.push_submit_result(Ok(()));
            mock.push_submit_result(Err(BackendError::Other("transient worker error".into())));

            let (cap_a, buf_a, key_a) = make_pending_capture(
                &host,
                mock,
                session_id,
                1,
                &format!("pipe_a_{tag}"),
                "aaaa111122223333",
                four_mib,
            );
            let lease_a = Arc::clone(cap_a.staging.as_ref().unwrap());
            let (cap_b, buf_b, key_b) = make_pending_capture(
                &host,
                mock,
                session_id,
                2,
                &format!("pipe_b_{tag}"),
                "bbbb111122223333",
                two_mib,
            );
            let lease_b = Arc::clone(cap_b.staging.as_ref().unwrap());

            let s_a = host
                .submit_as_after(QueueKind::Graphics, &[CmdListHandle::from_parts(2201, 1)], SubmitSource::Main, 0)
                .expect("enqueue A");
            let s_b = host
                .submit_as_after(QueueKind::Graphics, &[CmdListHandle::from_parts(2202, 1)], SubmitSource::Main, 0)
                .expect("enqueue B");
            assert!(host.publish_in_flight(InFlightSubmit {
                fence_val: s_a.fence_val,
                line: s_a.line,
                serial: s_a.serial,
                submission: 1,
                micro_captures: vec![cap_a],
                micro_capture_leases: vec![lease_a],
                ..Default::default()
            }));
            assert!(host.publish_in_flight(InFlightSubmit {
                fence_val: s_b.fence_val,
                line: s_b.line,
                serial: s_b.serial,
                submission: 2,
                micro_captures: vec![cap_b],
                micro_capture_leases: vec![lease_b],
                ..Default::default()
            }));

            host.flush_submit_worker();
            {
                let (mu, cv) = &*latched;
                let g = mu.lock().unwrap();
                let (g, timeout) = cv.wait_timeout_while(g, Duration::from_secs(5), |done| !*done).unwrap();
                assert!(!timeout.timed_out() && *g, "worker error must notify failure hook");
            }
            assert!(host.hang_latch.lost_latched(), "submit.rs trips hang_latch on worker error");
            assert!(!host.confirmed_device_lost(), "non-DeviceLost worker error is NOT confirmed DeviceLost");

            host.reap_in_flight();
            assert_eq!(mock.destroy_count(buf_b), 1, "rejected Flight B staging frees immediately");
            assert_eq!(mock.destroy_count(buf_a), 0, "unsignaled accepted Flight A staging stays LIVE");
            assert_eq!(host.micro_capture_hub().live_staging_bytes(), four_mib);
            assert_eq!(host.micro_capture_hub().quarantined_count(), 1);
            assert_eq!(reserved_quota_for_test(key_a), 0);
            assert_eq!(reserved_quota_for_test(key_b), 0);
            (mock, host, s_a, buf_a)
        };

        let session1 = TempVeprof::start(Some(enabled_cfg()));
        let (mock1, host1, s_a1, buf_a1) = setup_non_lost_pair(session1.session_id(), "fence");
        mock1.set_fence_completed(host1.fence, s_a1.fence_val);
        mock1.set_completed_serials([s_a1.serial, 0, 0]);
        host1.reap_in_flight();
        assert_eq!(mock1.destroy_count(buf_a1), 1, "Flight A staging frees once its fence signals");
        assert_eq!(host1.micro_capture_hub().live_staging_bytes(), 0);
        assert_eq!(host1.micro_capture_hub().quarantined_count(), 0);
        host1.quiesce_for_shutdown();
        let read1 = session1.finish_and_read_strict();
        assert_eq!(read1.capture.footers.last().unwrap().input_dropped_flight_failed, 2);

        let session2 = TempVeprof::start(Some(enabled_cfg()));
        let (mock2, host2, _s_a2, buf_a2) = setup_non_lost_pair(session2.session_id(), "lost");
        mock2.set_device_removed(Some("VK_ERROR_DEVICE_LOST"));
        host2.reap_in_flight();
        assert_eq!(mock2.destroy_count(buf_a2), 1, "confirmed DeviceLost retires quarantined Flight A");
        assert_eq!(host2.micro_capture_hub().live_staging_bytes(), 0);
        host2.quiesce_for_shutdown();
        drop(session2);

        let session3 = TempVeprof::start(Some(enabled_cfg()));
        let (mock3, host3, _s_a3, buf_a3) = setup_non_lost_pair(session3.session_id(), "shutdown");
        let hub3 = Arc::clone(host3.micro_capture_hub());
        host3.quiesce_for_shutdown();
        mock3.shutdown_backend();
        drop(host3);
        assert!(mock3.wait_idle_calls.load(Ordering::SeqCst) >= 1, "non-DeviceLost shutdown must run wait_idle");
        assert_eq!(mock3.destroy_count(buf_a3), 0, "still-unsignaled Flight A must NEVER call destroy_buffer");
        assert_eq!(hub3.live_staging_bytes(), 0, "host accounting releases cleanly on shutdown");
        assert_eq!(mock3.calls_after_shutdown.load(Ordering::SeqCst), 0);
        drop(session3);

        let session4 = TempVeprof::start(Some(enabled_cfg()));
        let mock4 = MockMicroCaptureBackend::new_leaked();
        mock4.use_async_reservations.store(true, Ordering::Release);
        let host4 = Host::create_with_backend(mock4).expect("mock host");
        let latched4 = Arc::new((Mutex::new(false), Condvar::new()));
        let latched4_cb = Arc::clone(&latched4);
        host4.set_test_failure_hook(move |_| {
            let (mu, cv) = &*latched4_cb;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        });
        mock4.push_submit_result(Ok(()));
        mock4.push_submit_result(Err(BackendError::DeviceLost("real vk lost".into())));
        let (cap_a4, buf_a4, _) = make_pending_capture(
            &host4,
            mock4,
            session4.session_id(),
            1,
            "pipe_true_lost",
            "cccc111122223333",
            four_mib,
        );
        let lease_a4 = Arc::clone(cap_a4.staging.as_ref().unwrap());
        let s_a4 = host4
            .submit_as_after(QueueKind::Graphics, &[CmdListHandle::from_parts(2210, 1)], SubmitSource::Main, 0)
            .expect("enqueue A4");
        let _s_b4 = host4
            .submit_as_after(QueueKind::Graphics, &[CmdListHandle::from_parts(2211, 1)], SubmitSource::Main, 0)
            .expect("enqueue B4");
        assert!(host4.publish_in_flight(InFlightSubmit {
            fence_val: s_a4.fence_val,
            line: s_a4.line,
            serial: s_a4.serial,
            submission: 1,
            micro_captures: vec![cap_a4],
            micro_capture_leases: vec![lease_a4],
            ..Default::default()
        }));
        host4.flush_submit_worker();
        {
            let (mu, cv) = &*latched4;
            let g = mu.lock().unwrap();
            let (g, timeout) = cv.wait_timeout_while(g, Duration::from_secs(5), |done| !*done).unwrap();
            assert!(!timeout.timed_out() && *g, "true device-lost worker error must notify hook");
        }
        assert!(host4.confirmed_device_lost());
        host4.reap_in_flight();
        assert_eq!(mock4.destroy_count(buf_a4), 1);
        assert_eq!(host4.micro_capture_hub().live_staging_bytes(), 0);
        host4.quiesce_for_shutdown();
        assert_eq!(mock4.wait_idle_calls.load(Ordering::SeqCst), 0, "true DeviceLost skips wait_idle");
        drop(session4);
    }

    #[test]
    fn late_publish_in_flight_serialized_with_shutdown_retirement_lock() {
        let _guard = SessionTestGuard::new();
        let session = TempVeprof::start(Some(enabled_cfg()));
        let sid = session.session_id();

        let mock1 = MockMicroCaptureBackend::new_leaked();
        let host1: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock1).expect("mock host")));
        let (cap1, buf1, _) =
            make_pending_capture(host1, mock1, sid, 1, "late_pub_1", "dddd111122223333", 4096);
        let lease1 = Arc::clone(cap1.staging.as_ref().unwrap());
        host1.release_on_device_lost();

        let arrived = Arc::new(Barrier::new(2));
        let resume = Arc::new(Barrier::new(2));
        let arrived_t = Arc::clone(&arrived);
        let resume_t = Arc::clone(&resume);
        let late_thread = std::thread::spawn(move || {
            let _pause = test_gate::arm(test_gate::Site::BeforeReleaseShutdownRetirement, arrived_t, resume_t);
            host1.publish_in_flight(InFlightSubmit {
                fence_val: 1,
                submission: 1,
                micro_captures: vec![cap1],
                micro_capture_leases: vec![lease1],
                ..Default::default()
            })
        });
        arrived.wait();

        host1.quiesce_for_shutdown();
        mock1.shutdown_backend();
        resume.wait();
        let published = late_thread.join().expect("late publisher thread");
        assert!(!published);
        assert_eq!(mock1.destroy_count(buf1), 0, "late publisher after shutdown must skip destroy_buffer");
        assert_eq!(mock1.calls_after_shutdown.load(Ordering::SeqCst), 0, "ZERO backend calls after shutdown");
        assert_eq!(host1.micro_capture_hub().live_staging_bytes(), 0);

        let mock2 = MockMicroCaptureBackend::new_leaked();
        let host2: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock2).expect("mock host")));
        let (cap2, buf2, _) =
            make_pending_capture(host2, mock2, sid, 2, "late_pub_2", "eeee111122223333", 4096);
        let lease2 = Arc::clone(cap2.staging.as_ref().unwrap());
        mock2.set_fence_completed(host2.fence, 1);
        host2.release_on_device_lost();

        let destroy_entered = Arc::new(Barrier::new(2));
        let destroy_release = Arc::new(Barrier::new(2));
        mock2.set_destroy_gate(Arc::clone(&destroy_entered), Arc::clone(&destroy_release));
        let t_pub = std::thread::spawn(move || {
            host2.publish_in_flight(InFlightSubmit {
                fence_val: 1,
                submission: 2,
                micro_captures: vec![cap2],
                micro_capture_leases: vec![lease2],
                ..Default::default()
            })
        });
        destroy_entered.wait();

        let quiesce_started = Arc::new(Barrier::new(2));
        let qs = Arc::clone(&quiesce_started);
        let quiesce_done = Arc::new(AtomicBool::new(false));
        let qd = Arc::clone(&quiesce_done);
        let t_shutdown = std::thread::spawn(move || {
            qs.wait();
            host2.quiesce_for_shutdown();
            qd.store(true, Ordering::SeqCst);
        });
        quiesce_started.wait();
        for _ in 0..64 {
            std::thread::yield_now();
        }
        assert!(
            !quiesce_done.load(Ordering::SeqCst),
            "quiesce_for_shutdown must wait on retirement_lock while destroy_buffer is active"
        );
        destroy_release.wait();
        let pub2 = t_pub.join().expect("pub2 thread");
        t_shutdown.join().expect("shutdown thread");
        mock2.shutdown_backend();
        assert!(!pub2);
        assert!(quiesce_done.load(Ordering::SeqCst));
        assert_eq!(mock2.destroy_count(buf2), 1);
        assert_eq!(mock2.calls_after_shutdown.load(Ordering::SeqCst), 0);
        assert_eq!(host2.micro_capture_hub().live_staging_bytes(), 0);
        drop(session);
    }

    fn make_buffer_plan(
        op_token: u64,
        session_id: u64,
        name: &str,
        hash: &str,
        byte_len: u64,
    ) -> (ObservedBindPlan, u64, DispatchCaptureMeta) {
        let key = test_pipeline_id(name);
        let plan = ObservedBindPlan {
            op_token,
            session_id,
            pipeline_id: key,
            pipeline_name: name.to_owned(),
            stages: vec![ObservedStageSnapshot {
                stage: v1::ShaderStageKind::Compute,
                shader_hash: hash.to_owned(),
            }],
            buffers: vec![ObservedBufferBinding {
                stage: v1::ShaderStageKind::Compute,
                source: v1::BindingSourceKind::RootCbv,
                root_slot: 0,
                table_slot_offset: 0,
                writable_uav: false,
                title_gpu_va: 0x9000_0000,
                buffer: BufferId::from_parts(2400 + op_token as u32, 1),
                byte_offset: 0,
                byte_len,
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
        (plan, key, meta)
    }

    #[test]
    fn late_inline_completion_serialized_against_shutdown_teardown() {
        let _guard = SessionTestGuard::new();
        let session = TempVeprof::start(Some(enabled_cfg()));
        let sid = session.session_id();

        let mock1 = MockMicroCaptureBackend::new_leaked();
        let host1: &'static Host =
            Box::leak(Box::new(Host::create_with_backend(mock1).expect("mock host")));
        let list1 = HostList::new(CmdListHandle::from_parts(2501, 1));
        let (plan1, key1, meta1) = make_buffer_plan(1, sid, "inline_late_1", "f186000000000001", 256);
        assert!(record_claimed_for_test(host1, mock1, &list1, list1.unnamed(), plan1, meta1));
        let s1 = host1
            .submit_as_after(QueueKind::Graphics, &[list1.unnamed()], SubmitSource::Main, 0)
            .expect("submit inline 1");
        let mut flight1 = InFlightSubmit {
            fence_val: s1.fence_val,
            line: s1.line,
            serial: s1.serial,
            submission: 1,
            ..Default::default()
        };
        list1.attach_micro_captures_for_flight(&mut flight1);
        list1.note_submitted(s1.fence_val);
        let buf1 = flight1.micro_captures[0].staging.as_ref().unwrap().buffer();
        mock1.set_fence_completed(host1.fence, s1.fence_val);
        host1.settle_step(s1.fence_val, &[&list1], "inline").expect("settle inline 1");
        assert_eq!(reserved_quota_for_test(key1), 1);
        assert!(host1.micro_capture_hub().live_staging_bytes() > 0);

        let arrived1 = Arc::new(Barrier::new(2));
        let resume1 = Arc::new(Barrier::new(2));
        let a1 = Arc::clone(&arrived1);
        let r1 = Arc::clone(&resume1);
        let t_late = std::thread::spawn(move || {
            let _pause = test_gate::arm(test_gate::Site::BeforeFinishInline, a1, r1);
            host1.finish_inline(flight1, &[]);
        });
        arrived1.wait();

        host1.quiesce_for_shutdown();
        mock1.shutdown_backend();
        resume1.wait();
        t_late.join().expect("late inline thread");

        assert_eq!(mock1.map_calls.load(Ordering::SeqCst), 0, "late finish_inline must never map staging");
        assert_eq!(mock1.destroy_count(buf1), 0, "late finish_inline must never destroy staging after teardown");
        assert_eq!(mock1.calls_after_shutdown.load(Ordering::SeqCst), 0, "ZERO backend calls after teardown");
        assert_eq!(reserved_quota_for_test(key1), 0, "late finish_inline releases quota cleanly");
        assert_eq!(host1.micro_capture_hub().live_staging_bytes(), 0, "staging pool returns to 0");

        let mock2 = MockMicroCaptureBackend::new_leaked();
        let host2: &'static Host =
            Box::leak(Box::new(Host::create_with_backend(mock2).expect("mock host")));
        let list2 = HostList::new(CmdListHandle::from_parts(2502, 1));
        let (plan2, key2, meta2) = make_buffer_plan(2, sid, "inline_active_2", "f186000000000002", 256);
        assert!(record_claimed_for_test(host2, mock2, &list2, list2.unnamed(), plan2, meta2));
        let s2 = host2
            .submit_as_after(QueueKind::Graphics, &[list2.unnamed()], SubmitSource::Main, 0)
            .expect("submit inline 2");
        let mut flight2 = InFlightSubmit {
            fence_val: s2.fence_val,
            line: s2.line,
            serial: s2.serial,
            submission: 2,
            ..Default::default()
        };
        list2.attach_micro_captures_for_flight(&mut flight2);
        list2.note_submitted(s2.fence_val);
        let buf2 = flight2.micro_captures[0].staging.as_ref().unwrap().buffer();
        mock2.fill_buffer(buf2, 0x5A);
        mock2.set_fence_completed(host2.fence, s2.fence_val);
        host2.settle_step(s2.fence_val, &[&list2], "inline").expect("settle inline 2");

        let arrived2 = Arc::new(Barrier::new(2));
        let resume2 = Arc::new(Barrier::new(2));
        let a2 = Arc::clone(&arrived2);
        let r2 = Arc::clone(&resume2);
        let t_active = std::thread::spawn(move || {
            let _pause = test_gate::arm(test_gate::Site::AfterFinishInlineAdmit, a2, r2);
            host2.finish_inline(flight2, &[]);
        });
        arrived2.wait();

        let wait_sig = Arc::new((Mutex::new(false), Condvar::new()));
        let wait_sig_t = Arc::clone(&wait_sig);
        let quiesce_done = Arc::new(AtomicBool::new(false));
        let qd = Arc::clone(&quiesce_done);
        let t_shutdown = std::thread::spawn(move || {
            let _sig = test_gate::arm_signal(
                test_gate::SignalSite::MicroCaptureWaitBackendOpsIdle,
                wait_sig_t,
            );
            host2.quiesce_for_shutdown();
            qd.store(true, Ordering::SeqCst);
        });
        {
            let (mu, cv) = &*wait_sig;
            let g = mu.lock().unwrap();
            let (g, timeout) = cv.wait_timeout_while(g, Duration::from_secs(5), |seen| !*seen).unwrap();
            assert!(!timeout.timed_out() && *g, "quiesce must wait while active inline op holds guard");
        }
        assert!(!quiesce_done.load(Ordering::SeqCst));
        resume2.wait();
        t_active.join().expect("active inline thread");
        t_shutdown.join().expect("shutdown thread");
        mock2.shutdown_backend();

        assert!(quiesce_done.load(Ordering::SeqCst));
        assert_eq!(mock2.map_calls.load(Ordering::SeqCst), 1);
        assert_eq!(mock2.calls_after_shutdown.load(Ordering::SeqCst), 0);
        assert_eq!(host2.micro_capture_hub().live_staging_bytes(), 0);
        assert_eq!(reserved_quota_for_test(key2), 1);

        let (read, blobs) = session.finish_and_read_strict_with_store();
        assert_eq!(read.capture.pipeline_inputs.len(), 1);
        let validated = vesuvite_perf_format::validate_pipeline_inputs_with_store(
            &read.capture,
            Some(blobs.store()),
        )
        .expect("validate external blob store");
        assert_eq!(validated.total_blob_count(), 1);
        let sha = &read.capture.pipeline_inputs[0].bindings[0].blob_sha256;
        assert_eq!(
            validated.read_blob(sha).expect("read external blob").as_deref(),
            Some(vec![0x5Au8; 256].as_slice())
        );
    }

    #[test]
    fn producer_admission_serializes_staging_and_recording_against_shutdown() {
        let _guard = SessionTestGuard::new();
        let session = TempVeprof::start(Some(enabled_cfg()));
        let sid = session.session_id();

        let mock = MockMicroCaptureBackend::new_leaked();
        let host: &'static Host =
            Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host")));
        let list1 = Arc::new(HostList::new(CmdListHandle::from_parts(2601, 1)));
        let list1_t = Arc::clone(&list1);
        let (plan1, key1, meta1) = make_buffer_plan(10, sid, "prod_admit_1", "f202000000000001", 4096);

        let arrived = Arc::new(Barrier::new(2));
        let resume = Arc::new(Barrier::new(2));
        let a = Arc::clone(&arrived);
        let r = Arc::clone(&resume);
        let t_prod = std::thread::spawn(move || {
            let _pause = test_gate::arm(test_gate::Site::AfterMicroCaptureProducerAdmit, a, r);
            record_claimed_for_test(host, mock, &list1_t, list1_t.unnamed(), plan1, meta1)
        });
        arrived.wait();

        let wait_sig = Arc::new((Mutex::new(false), Condvar::new()));
        let wait_sig_t = Arc::clone(&wait_sig);
        let quiesce_done = Arc::new(AtomicBool::new(false));
        let qd = Arc::clone(&quiesce_done);
        let t_shutdown = std::thread::spawn(move || {
            let _sig = test_gate::arm_signal(
                test_gate::SignalSite::MicroCaptureWaitBackendOpsIdle,
                wait_sig_t,
            );
            host.quiesce_for_shutdown();
            qd.store(true, Ordering::SeqCst);
        });
        {
            let (mu, cv) = &*wait_sig;
            let g = mu.lock().unwrap();
            let (g, timeout) = cv.wait_timeout_while(g, Duration::from_secs(5), |seen| !*seen).unwrap();
            assert!(!timeout.timed_out() && *g, "quiesce must block until active producer drops guard");
        }
        assert!(!quiesce_done.load(Ordering::SeqCst));

        let list2 = HostList::new(CmdListHandle::from_parts(2602, 1));
        let (plan2, key2, meta2) = make_buffer_plan(11, sid, "prod_rejected_2", "f202000000000002", 4096);
        let calls_before = mock.total_calls.load(Ordering::SeqCst);
        let creates_before = mock.create_buffer_calls.load(Ordering::SeqCst);
        let admits_before = producer_admits_for_test();
        assert!(
            !record_claimed_for_test(host, mock, &list2, list2.unnamed(), plan2, meta2),
            "producer arriving after shutdown_started must be rejected"
        );
        assert_eq!(
            producer_admits_for_test(),
            admits_before,
            "a validly claimed producer is refused by shutdown admission, never by its claim"
        );
        claim_window_for_test(sid, 10);
        assert!(
            host.try_allocate_micro_capture_staging(mock, 4096).is_none(),
            "direct staging allocation after shutdown_started must be rejected"
        );
        assert_eq!(mock.total_calls.load(Ordering::SeqCst), calls_before, "rejected producers make ZERO backend calls");
        assert_eq!(mock.create_buffer_calls.load(Ordering::SeqCst), creates_before);
        assert_eq!(reserved_quota_for_test(key2), 0);

        resume.wait();
        assert!(t_prod.join().expect("producer thread"));
        t_shutdown.join().expect("shutdown thread");
        mock.shutdown_backend();

        assert!(quiesce_done.load(Ordering::SeqCst));
        assert_eq!(mock.calls_after_shutdown.load(Ordering::SeqCst), 0);
        assert_eq!(mock.create_buffer_calls.load(Ordering::SeqCst), 1);

        let list3 = HostList::new(CmdListHandle::from_parts(2603, 1));
        let (plan3, _, meta3) = make_buffer_plan(12, sid, "prod_after_sd", "f202000000000003", 4096);
        let admits_before = producer_admits_for_test();
        assert!(!record_claimed_for_test(host, mock, &list3, list3.unnamed(), plan3, meta3));
        assert_eq!(producer_admits_for_test(), admits_before, "post-shutdown producer refused at admission");
        assert!(host.try_allocate_micro_capture_staging(mock, 4096).is_none());

        drop(list1);
        assert_eq!(mock.calls_after_shutdown.load(Ordering::SeqCst), 0);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);
        assert_eq!(reserved_quota_for_test(key1), 0);

        let read = session.finish_and_read_strict();
        let footer = read.capture.footers.last().unwrap();
        assert_eq!(footer.input_dropped_staging_pool, 0);
        assert_eq!(footer.input_dropped_readback_failed, 0);
    }

    #[test]
    fn shutdown_started_drop_and_admitted_producer_never_exceed_pool_backend_residency() {
        let _guard = SessionTestGuard::new();
        let session = TempVeprof::start(Some(enabled_cfg()));
        let sid = session.session_id();

        let mock = MockMicroCaptureBackend::new_leaked();
        let host: &'static Host =
            Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host")));
        let mib = 1024u64 * 1024;
        let held = MAX_GPU_STAGING_POOL_BYTES - 20 * mib;
        let held_lease = host
            .try_allocate_micro_capture_staging(mock, held)
            .expect("pool-minus-20-MiB lease");
        let list_inline = HostList::new(CmdListHandle::from_parts(2702, 1));
        let (plan_inline, _, meta_inline) =
            make_buffer_plan(21, sid, "inline_8mib", "f202000000000021", 8 * mib);
        assert!(record_claimed_for_test(
            host,
            mock,
            &list_inline,
            list_inline.unnamed(),
            plan_inline,
            meta_inline
        ));
        let mut inline_flight = InFlightSubmit {
            fence_val: 200,
            line: 0,
            serial: 200,
            submission: 1,
            ..Default::default()
        };
        list_inline.attach_micro_captures_for_flight(&mut inline_flight);
        list_inline.note_submitted(200);

        let list_reap = HostList::new(CmdListHandle::from_parts(2703, 1));
        let (plan_reap, _, meta_reap) =
            make_buffer_plan(22, sid, "reap_8mib", "f202000000000022", 8 * mib);
        assert!(record_claimed_for_test(
            host,
            mock,
            &list_reap,
            list_reap.unnamed(),
            plan_reap,
            meta_reap
        ));
        let mut reap_flight = InFlightSubmit {
            fence_val: 201,
            line: 0,
            serial: 201,
            submission: 2,
            ..Default::default()
        };
        list_reap.attach_micro_captures_for_flight(&mut reap_flight);
        list_reap.note_submitted(201);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), held + 16 * mib);
        assert_eq!(mock.resident_bytes.load(Ordering::SeqCst), held + 16 * mib);

        let list1 = Arc::new(HostList::new(CmdListHandle::from_parts(2701, 1)));
        let list1_t = Arc::clone(&list1);
        let (plan1, _, meta1) =
            make_buffer_plan(20, sid, "prod_cap_8mib", "f202000000000020", 8 * mib);

        let arrived = Arc::new(Barrier::new(2));
        let resume = Arc::new(Barrier::new(2));
        let a = Arc::clone(&arrived);
        let r = Arc::clone(&resume);
        let t_prod = std::thread::spawn(move || {
            let _pause = test_gate::arm(test_gate::Site::AfterMicroCaptureProducerAdmit, a, r);
            record_claimed_for_test(host, mock, &list1_t, list1_t.unnamed(), plan1, meta1)
        });
        arrived.wait();

        let wait_sig = Arc::new((Mutex::new(false), Condvar::new()));
        let wait_sig_t = Arc::clone(&wait_sig);
        let t_shutdown = std::thread::spawn(move || {
            let _sig = test_gate::arm_signal(
                test_gate::SignalSite::MicroCaptureWaitBackendOpsIdle,
                wait_sig_t,
            );
            host.quiesce_for_shutdown();
        });
        {
            let (mu, cv) = &*wait_sig;
            let g = mu.lock().unwrap();
            let (g, timeout) = cv
                .wait_timeout_while(g, Duration::from_secs(5), |seen| !*seen)
                .unwrap();
            assert!(!timeout.timed_out() && *g);
        }

        host.finish_inline(inline_flight, &[]);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), held + 8 * mib);
        assert_eq!(
            mock.resident_bytes.load(Ordering::SeqCst),
            held + 8 * mib,
            "shutdown-denied inline completion must destroy settled backend buffer before refunding"
        );
        host.finish_entry_work(&mut reap_flight);
        drop(reap_flight);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), held);
        assert_eq!(
            mock.resident_bytes.load(Ordering::SeqCst),
            held,
            "shutdown-denied reaper completion must destroy settled backend buffer before refunding"
        );

        resume.wait();
        assert!(t_prod.join().expect("admitted 8 MiB producer succeeds within the pool cap"));
        assert!(
            mock.peak_resident_bytes.load(Ordering::SeqCst) <= MAX_GPU_STAGING_POOL_BYTES,
            "backend resident bytes {} exceeded the pool cap",
            mock.peak_resident_bytes.load(Ordering::SeqCst)
        );
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), held + 8 * mib);
        assert_eq!(mock.resident_bytes.load(Ordering::SeqCst), held + 8 * mib);

        t_shutdown.join().expect("shutdown finishes after admitted producer exits");
        mock.shutdown_backend();
        drop(held_lease);
        drop(list1);
        assert_eq!(mock.calls_after_shutdown.load(Ordering::SeqCst), 0);
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);
        let _ = session.finish_and_read_strict();
    }
}

#[cfg(test)]
mod fail_closed_tests {
    use super::{
        COPY_QUEUE_REFUSED, FAILED_SUBMITS, Hazard, ListRuns, REPEAT_SYNC_REFUSED,
        RefreshAbort, RefreshCursor, RepeatSyncRefused, SPARSE_MAP_REFUSED, STAGED_SUBMIT_FAILED, Sender,
        TEST_COPY_MODE, TEST_COPY_UPLOADS, run_refresh_with_retries,
    };
    use crate::askwhy::{Ask, Who};
    use crate::host::linux::present::fault_latch_tests::{LatchBackend, Poison};
    use crate::host::linux::{
        CopyClass, CopyMode, CopyUp, ExecBatch, Host, HostList, InFlightSubmit, MockDomainBackend, OwnedBuffer,
        Repeat, StagedGfx, Uploads, uploads_dropped,
    };
    use vesuvite_gpu_abi::{BufferId, CmdListHandle};
    use std::sync::atomic::Ordering;

    struct CopyModeGuard(Option<CopyMode>);
    impl Drop for CopyModeGuard {
        fn drop(&mut self) {
            TEST_COPY_MODE.with(|slot| slot.set(self.0));
            TEST_COPY_UPLOADS.with(|slot| *slot.borrow_mut() = None);
        }
    }

    fn with_dma_uploads<R>(uploads: Uploads, f: impl FnOnce() -> R) -> R {
        let prev = TEST_COPY_MODE.with(|slot| slot.replace(Some(CopyMode::Dma)));
        TEST_COPY_UPLOADS.with(|slot| *slot.borrow_mut() = Some(uploads));
        let _guard = CopyModeGuard(prev);
        f()
    }

    #[test]
    fn failed_sparse_map_refuses_dependent_batch_while_failed_unmap_alone_proceeds() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");

        let refused_list = HostList::new(CmdListHandle::from_parts(3101, 1));
        let _ = refused_list.recording().cmd();
        let failed_before = FAILED_SUBMITS.load(Ordering::Relaxed);
        let sparse_before = SPARSE_MAP_REFUSED.get();
        let res = crate::sparse::with_test_send_override(
            crate::sparse::SparseSent { failed_maps: 2, failed_unmaps: 0 },
            || {
                let staged = StagedGfx::new();
                host.execute_inner_with_staged(
                    ExecBatch::Borrowed(&[&refused_list]),
                    0,
                    crate::queues::GRAPHICS,
                    Sender::Title,
                    &staged,
                )
            },
        );
        assert!(res.is_ok());
        host.flush_submit_worker();
        assert!(b.submitted().is_empty(), "failed sparse map must refuse dependent title lists");
        assert!(b.discarded().contains(&refused_list.unnamed()));
        assert!(refused_list.released());
        assert!(FAILED_SUBMITS.load(Ordering::Relaxed) > failed_before);
        assert!(SPARSE_MAP_REFUSED.get() > sparse_before);

        let unmap_only_list = HostList::new(CmdListHandle::from_parts(3102, 1));
        let _ = unmap_only_list.recording().cmd();
        let sparse_after_refusal = SPARSE_MAP_REFUSED.get();
        let res = crate::sparse::with_test_send_override(
            crate::sparse::SparseSent { failed_maps: 0, failed_unmaps: 1 },
            || {
                let staged = StagedGfx::new();
                host.execute_inner_with_staged(
                    ExecBatch::Borrowed(&[&unmap_only_list]),
                    0,
                    crate::queues::GRAPHICS,
                    Sender::Title,
                    &staged,
                )
            },
        );
        assert!(res.is_ok());
        host.flush_submit_worker();
        assert_eq!(b.submitted(), vec![unmap_only_list.unnamed()], "unmap-only failure must not refuse batch");
        assert_eq!(SPARSE_MAP_REFUSED.get(), sparse_after_refusal);
        host.quiesce_for_shutdown();
    }

    #[test]
    fn copy_queue_refusal_withholds_dependent_title_batch() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        b.poison(Poison::Helpers);

        let title = HostList::new(CmdListHandle::from_parts(3201, 1));
        let _ = title.recording().cmd();
        let piece_copy = CopyUp {
            class: CopyClass::Pieces,
            to: BufferId::from_parts(0x7f10, 1),
            from: OwnedBuffer::new(BufferId::from_parts(0x7f11, 1)),
            offset: 0,
            at: 0,
            len: 64,
        };
        let failed_before = FAILED_SUBMITS.load(Ordering::Relaxed);
        let refused_before = COPY_QUEUE_REFUSED.get();
        let dropped_before = uploads_dropped();
        let staged = StagedGfx::new();
        let res = with_dma_uploads(Uploads::new(vec![piece_copy], Vec::new(), None), || {
            host.execute_inner_with_staged(
                ExecBatch::Borrowed(&[&title]),
                0,
                crate::queues::GRAPHICS,
                Sender::Title,
                &staged,
            )
        });
        assert!(res.is_ok());
        host.flush_submit_worker();
        assert!(b.submitted().is_empty(), "refused copy-queue upload must withhold dependent title batch");
        assert!(b.discarded().contains(&title.unnamed()));
        assert!(title.released());
        assert!(FAILED_SUBMITS.load(Ordering::Relaxed) > failed_before);
        assert!(COPY_QUEUE_REFUSED.get() > refused_before);
        assert!(uploads_dropped() > dropped_before);
        host.quiesce_for_shutdown();
    }

    #[test]
    fn repeat_sync_record_failure_refuses_dependent_batch() {
        let no_helper_mock = MockDomainBackend::new([0, 1, 2], true, false);
        let no_helper_host = Host::create_with_backend(no_helper_mock).expect("mock host");
        let rep = HostList::new(CmdListHandle::from_parts(3301, 1));
        rep.release();
        rep.mark(Repeat { syncs: true, again: true, worked: false });
        let dep = HostList::new(CmdListHandle::from_parts(3302, 1));
        let plan = ListRuns::plan(&[&rep, &dep]);
        let mut flight = InFlightSubmit::default();
        assert_eq!(
            no_helper_host.ordered_runs(&plan, &[&rep, &dep], &mut flight).err(),
            Some(RepeatSyncRefused { why: "create" })
        );
        no_helper_host.quiesce_for_shutdown();

        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        b.set_fail_close(true);
        let rep2 = HostList::new(CmdListHandle::from_parts(3303, 1));
        rep2.release();
        rep2.mark(Repeat { syncs: true, again: true, worked: false });
        let dep2 = HostList::new(CmdListHandle::from_parts(3304, 1));
        let _ = dep2.recording().cmd();
        let failed_before = FAILED_SUBMITS.load(Ordering::Relaxed);
        let sync_refused_before = REPEAT_SYNC_REFUSED.get();
        let staged = StagedGfx::new();
        let res = host.execute_inner_with_staged(
            ExecBatch::Borrowed(&[&rep2, &dep2]),
            0,
            crate::queues::GRAPHICS,
            Sender::Title,
            &staged,
        );
        assert!(res.is_ok());
        host.flush_submit_worker();
        assert!(b.submitted().is_empty(), "dependent title batch must never run without repeat sync");
        assert!(b.discarded().contains(&dep2.unnamed()));
        assert!(!b.destroyed().is_empty(), "unclosed repeat sync helper must be destroyed");
        assert!(dep2.released());
        assert!(FAILED_SUBMITS.load(Ordering::Relaxed) > failed_before);
        assert!(REPEAT_SYNC_REFUSED.get() > sync_refused_before);
        host.quiesce_for_shutdown();

        let pb = LatchBackend::new();
        let phost = Host::create_with_backend(pb).expect("mock host");
        pb.poison(Poison::Helpers);
        let rep3 = HostList::new(CmdListHandle::from_parts(3305, 1));
        rep3.release();
        rep3.mark(Repeat { syncs: true, again: true, worked: false });
        let dep3 = HostList::new(CmdListHandle::from_parts(3306, 1));
        let plan3 = ListRuns::plan(&[&rep3, &dep3]);
        let mut flight3 = InFlightSubmit::default();
        assert_eq!(
            phost.ordered_runs(&plan3, &[&rep3, &dep3], &mut flight3).err(),
            Some(RepeatSyncRefused { why: "poisoned" })
        );
        assert_eq!(pb.discarded().len(), 1);
        phost.quiesce_for_shutdown();
    }

    #[test]
    fn staged_submit_error_discards_all_dependent_lists_before_prepare() {
        let backend = LatchBackend::new();
        backend.fail_on_signal(1);
        let host = Host::create_with_backend(backend).expect("mock host");

        let sh = crate::shadow::window_for_test(0x6300_0000, 0x1_0000);
        sh.mark_pending_unwatched_for_test(0x6300_1000, 0x1000, 1);
        let staged_cmd = CmdListHandle::from_parts(3401, 1);
        let staged = StagedGfx::new();
        staged.push_held_with_writes(
            staged_cmd,
            Vec::new(),
            vec![(sh.clone(), 0x6300_1000, 0x1000)],
        );
        let list = HostList::new(CmdListHandle::from_parts(3402, 1));
        list.defer_refresh(&sh, 0x6300_1000, 0x1000, Ask::sizeless(Who::Fill));
        let sibling = HostList::new(CmdListHandle::from_parts(3403, 1));
        let _ = sibling.recording().cmd();

        assert_eq!(host.hazard_before_prepare_with(&[&list], &staged), Hazard::FlushStaged);
        let staged_failed_before = STAGED_SUBMIT_FAILED.get();
        let failed_before = FAILED_SUBMITS.load(Ordering::Relaxed);
        let result = host.execute_inner_with_staged(
            ExecBatch::Borrowed(&[&list, &sibling]),
            0,
            crate::queues::GRAPHICS,
            Sender::Title,
            &staged,
        );
        assert!(result.is_ok());
        assert!(staged.is_empty());
        assert_eq!(backend.submitted(), vec![staged_cmd]);
        assert_eq!(backend.discarded(), vec![list.unnamed(), sibling.unnamed()]);
        assert!(list.released() && sibling.released());
        assert!(!sh.writes_pending(), "failed staged submit drains pending gpu_writes");
        assert!(STAGED_SUBMIT_FAILED.get() > staged_failed_before);
        assert!(FAILED_SUBMITS.load(Ordering::Relaxed) > failed_before);

        host.quiesce_for_shutdown();
    }

    #[test]
    fn terminal_refresh_oom_discards_and_releases_all_lists() {
        let backend = LatchBackend::new();
        let host = Host::create_with_backend(backend).expect("mock host");
        let title = HostList::new(CmdListHandle::from_parts(3491, 1));
        let sibling = HostList::new(CmdListHandle::from_parts(3492, 1));
        let _ = title.recording().cmd();
        let _ = sibling.recording().cmd();
        let guard = host.lock_execute();
        let (outcome, cursor) = run_refresh_with_retries(
            &mut (),
            Sender::Title,
            false,
            RefreshCursor::default(),
            |cursor| cursor.ran_title_step,
            |_, cursor| Err(cursor),
            |_| unreachable!("no title steps ran"),
            |_| Hazard::None,
            |_| unreachable!("no retry is possible"),
            |_, _| unreachable!("no retry is possible"),
            |_| unreachable!("no retry is possible"),
        )
        .unwrap_err();
        assert_eq!(outcome, RefreshAbort::Aborted);
        let result = host.abort_refresh(ExecBatch::Borrowed(&[&title, &sibling]), outcome, cursor, Sender::Title, guard);
        assert!(result.is_ok());
        assert!(backend.submitted().is_empty());
        assert_eq!(backend.discarded(), vec![title.unnamed(), sibling.unnamed()]);
        assert!(title.released() && sibling.released());
        host.quiesce_for_shutdown();
    }

    #[test]
    fn pre_batch_separate_staged_submit_error_aborts_dependent_batch() {
        let mock = MockDomainBackend::new([0, 1, 2], true, false);
        mock.fail_on_signal(1);
        let host = Host::create_with_backend(mock).expect("mock host");
        host.copy_fence_value.store(1, Ordering::Release);

        let staged = StagedGfx::new();
        staged.push(CmdListHandle::from_parts(3501, 1));
        let title = HostList::new(CmdListHandle::from_parts(3502, 1));
        let _ = title.recording().cmd();

        let failed_before = FAILED_SUBMITS.load(Ordering::Relaxed);
        let staged_failed_before = STAGED_SUBMIT_FAILED.get();
        let res = host.execute_inner_with_staged(
            ExecBatch::Borrowed(&[&title]),
            0,
            crate::queues::GRAPHICS,
            Sender::Title,
            &staged,
        );
        assert!(res.is_ok());
        host.flush_submit_worker();
        assert!(staged.is_empty());
        assert_eq!(mock.sync_submit_count(), 1, "only the failing pre-batch staged submit is attempted");
        assert_eq!(mock.failed_submit_count(), 1);
        assert!(title.released(), "dependent title batch must be refused and released");
        assert!(FAILED_SUBMITS.load(Ordering::Relaxed) > failed_before);
        assert!(STAGED_SUBMIT_FAILED.get() > staged_failed_before);
        host.quiesce_for_shutdown();
    }
}

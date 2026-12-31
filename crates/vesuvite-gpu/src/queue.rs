//! Command queues: submit recorded lists to the host GPU and manage held fence/value waits.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::queues::QueueEdges;
use crate::resource::PAGEABLE_IIDS;
use crate::titlecopy::{Frame, Underway};

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
    /// Items held behind an unmet fence or value wait until it is satisfied.
    held: std::sync::Mutex<Vec<Held>>,
    /// Its own for the run, from 1 ([`Frame`]): an address may be another queue's later.
    id: u32,
    /// Presents the title posted on it; only with `held` locked.
    posted: AtomicU64,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

/// One thing a waiting queue holds back.
enum Held {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(usize, u64),
    /// A list of the next submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission: the lists' host sides, taken from the title's lists (which it may reset meanwhile), and the order they run in; the edges it goes behind on the card: per slot, the timeline value of the flight whose write or signal met a wait before it ([`value_gate`], [`fence_gate`]); and the holding queue's row and clock when it was held ([`crate::cardzones::stamp_held`]).
    Run(Vec<crate::list::Detached>, Vec<usize>, QueueEdges, (usize, u64)),
    Edges(QueueEdges),
    /// A signal of the queue's, due after what it holds before it.
    Signal(usize, u64),
    /// A present posted behind what the queue holds before it: its gate opens once all of that is released.
    Present(PresentGate),
}

/// A present's place in a queue's line ([`Held::Present`]): open once everything before it was released.
#[derive(Clone, Default)]
pub(crate) struct PresentGate(std::sync::Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>);

impl PresentGate {
    fn open(&self) {
        *lock(&self.0.0) = true;
        self.0.1.notify_all();
    }

    pub(crate) fn is_open(&self) -> bool {
        *lock(&self.0.0)
    }

    /// Waits up to `timeout` for the gate to open: whether it did. Never with [`RELEASING`] held: a pass opens it.
    pub(crate) fn wait_open(&self, timeout: std::time::Duration) -> bool {
        let open = lock(&self.0.0);
        let (open, _) = self.0.1.wait_timeout_while(open, timeout, |open| !*open).unwrap_or_else(|e| e.into_inner());
        *open
    }
}

fn next_id() -> u32 {
    static IDS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    IDS.fetch_add(1, Ordering::Relaxed) + 1
}

/// Names the frame the title submits `lists` in, the one its next present shows ([`crate::titlecopy`]).
fn name_frame<'a>(lists: impl IntoIterator<Item = &'a crate::host::HostList>, submission: &Option<Underway>) {
    let Some(frame) = submission.as_ref().map(Underway::frame) else { return };
    lists.into_iter().for_each(|list| {
        list.framegen.given(frame);
        list.hudless.given(frame);
    });
}

/// The frame a submission on queue `this` belongs to: the one of the next present the title posts there. Asked at the title's call, ahead of all else, so that a present called behind it is never counted before it; one that passes it finds it underway. `None`, and no lock, while nothing records a copy for a present.
fn frame_in_the_making(this: This) -> Option<Underway> {
    if this.is_null() || !crate::titlecopy::recording() {
        return None;
    }
    let queue = queue(this);
    let _line = lock(&queue.held);
    Underway::of(Frame::of_queue(queue.id, queue.posted.load(Ordering::Relaxed) + 1))
}

/// Posts a present behind what queue `this` holds: its gate opens when the line reaches it, at once if the queue holds nothing. And its frame, the one of the submissions between it and the present posted there before it.
pub(crate) fn hold_present(this: This) -> (PresentGate, Frame) {
    let gate = PresentGate::default();
    if this.is_null() {
        gate.open();
        return (gate, Frame::UNKNOWN);
    }
    let queue = queue(this);
    let post = {
        let mut held = lock(&queue.held);
        let post = queue.posted.load(Ordering::Relaxed) + 1;
        if post == 1 {
            crate::titlecopy::queue_presents(queue.id);
        }
        queue.posted.store(post, Ordering::Relaxed);
        if held.is_empty() { gate.open() } else { held.push(Held::Present(gate.clone())) }
        post
    };
    (gate, Frame::of_queue(queue.id, post))
}

#[cfg(test)]
thread_local! {
    /// What another thread does behind this one's next number, before anything comes of it ([`numbered`]).
    static MEANWHILE: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn numbered() {
    if let Some(run) = MEANWHILE.take() {
        run();
    }
}

/// Addresses of queues currently holding items; freed only under `WAITING` and [`RELEASING`].
static WAITING: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Serializes [`release_held`] passes so [`VALUE_WATCH`] and [`STANDS_ON_GPU`] stay ordered and queues stay live.
static RELEASING: std::sync::Mutex<()> = std::sync::Mutex::new(());
/// Set when a speculative `release_held` skips contended `RELEASING` so the holder rescans.
static RECHECK: AtomicBool = AtomicBool::new(false);

/// Caller identity for [`RELEASE_WAITED`] accounting.
#[derive(Clone, Copy)]
pub(crate) enum Releaser {
    /// Title queue calls: submission, wait, or queue release.
    Queue = 0,
    /// The title's present.
    Present = 1,
    /// Immediate fence signal from `crate::fence` or an unblocked queue.
    Fence = 2,
    /// Landing helper thread (`crate::host`).
    Helper = 3,
    /// Memory value watcher thread ([`watch_values`]).
    Watcher = 4,
}

/// Microseconds spent waiting to take [`RELEASING`] by [`Releaser`] since the last report.
static RELEASE_WAITED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [`RELEASING`], taken for `by`, its wait counted.
fn releasing(by: Releaser) -> std::sync::MutexGuard<'static, ()> {
    let waiting = std::time::Instant::now();
    let one = lock(&RELEASING);
    RELEASE_WAITED[by as usize].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
    one
}

/// Returns and resets [`RELEASE_WAITED`] counters.
#[allow(dead_code)]
pub(crate) fn release_waited() -> [u64; 5] {
    RELEASE_WAITED.each_ref().map(|w| w.swap(0, Ordering::Relaxed))
}

/// Whether a pass left a queue standing on an in-flight GPU operation; landings re-check via [`landed`].
static STANDS_ON_GPU: AtomicBool = AtomicBool::new(false);
/// Landings of flights so far ([`landed`]): a pass that leaves a queue standing on the card looks again if one came while it looked.
static LANDINGS: AtomicU64 = AtomicU64::new(0);

/// Records a flight landing and returns whether a queue was left standing on the card.
pub(crate) fn landed() -> bool {
    LANDINGS.fetch_add(1, Ordering::SeqCst);
    STANDS_ON_GPU.load(Ordering::SeqCst)
}

/// The memory value watch: whether a queue stands at a value no call of ours will store, and the events that have the watcher look at once.
struct ValueWatch {
    state: std::sync::Mutex<WatchState>,
    wake: std::sync::Condvar,
}

#[derive(Default)]
struct WatchState {
    stands: bool,
    events: u64,
}

/// Why the watcher woke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Woke {
    Event,
    Timeout,
}

/// The first look after an event at a value only the title's CPU stores, and the longest between looks while nothing happens.
const WATCH_FIRST: std::time::Duration = std::time::Duration::from_micros(100);
const WATCH_LONGEST: std::time::Duration = std::time::Duration::from_millis(1);

impl ValueWatch {
    const fn new() -> Self {
        Self { state: std::sync::Mutex::new(WatchState { stands: false, events: 0 }), wake: std::sync::Condvar::new() }
    }

    /// Something that may meet a value happened: the watcher looks now, and soon again.
    fn event(&self) {
        lock(&self.state).events += 1;
        self.wake.notify_all();
    }

    /// A pass's last word: whether a queue stands at a value only the title's CPU stores (an event while it does). Whether the word changed.
    fn set_stands(&self, stands: bool) -> bool {
        let changed = {
            let mut state = lock(&self.state);
            let changed = state.stands != stands;
            state.stands = stands;
            changed
        };
        if stands {
            self.event();
        }
        changed
    }

    /// Waits while no queue stands at a value, then until an event or `timeout`, whichever is first.
    fn wait_turn(&self, seen: &mut u64, timeout: std::time::Duration) -> Woke {
        let mut state = lock(&self.state);
        while !state.stands {
            let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
            state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        let (state, _) = self
            .wake
            .wait_timeout_while(state, timeout, |state| state.events == *seen)
            .unwrap_or_else(|e| e.into_inner());
        let woke = if state.events == *seen { Woke::Timeout } else { Woke::Event };
        *seen = state.events;
        woke
    }
}

static VALUE_WATCH: ValueWatch = ValueWatch::new();

/// The look after `last` at a value only the title's CPU stores: soon after an event, twice as long after each quiet look, at most [`WATCH_LONGEST`].
fn next_watch(last: std::time::Duration, woke: Woke) -> std::time::Duration {
    match woke {
        Woke::Event => WATCH_FIRST,
        Woke::Timeout => (last * 2).min(WATCH_LONGEST),
    }
}

/// Polls CPU-stored memory values that a queue is standing on and triggers `release_held` once met.
fn watch_values() {
    crate::host::frame_thread();
    let mut seen = 0;
    let mut wait = WATCH_FIRST;
    loop {
        let woke = VALUE_WATCH.wait_turn(&mut seen, wait);
        wait = next_watch(wait, woke);
        // Without a wait for a lock a looker holds: it looks itself.
        let met = WAITING.try_lock().is_ok_and(|waiting| {
            waiting.iter().any(|&q| {
                // SAFETY: a live queue: one is freed and taken off the list with the list locked ([`release`]).
                let held = unsafe { &(*(q as *const Queue)).held };
                held.try_lock().is_ok_and(|held| matches!(held.first(), Some(Held::Value(wait)) if wait.met()))
            })
        });
        if met {
            wait = WATCH_FIRST;
            static SEEN: AtomicU64 = AtomicU64::new(0);
            let seen = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
            if seen <= 4 || seen.is_power_of_two() {
                tracing::debug!(
                    times = seen,
                    ?woke,
                    "queues: a memory value a queue stood at was stored with no call behind it; the queues are looked at"
                );
            }
            release_held(false, Releaser::Watcher);
        }
    }
}

/// Says whether a queue stands at a wait for a memory value only the title's CPU may store ([`VALUE_WATCH`]), and starts the thread that watches for it.
fn stands_at_value(stands: bool) {
    if VALUE_WATCH.set_stands(stands) && stands {
        static WATCHER: std::sync::Once = std::sync::Once::new();
        WATCHER.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("vesuvite-value-wait".into()).spawn(watch_values) {
                tracing::warn!(error = %e, "queues: no thread to watch the memory values they wait for");
            }
        });
    }
}

fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Submits lists cut at memory value waits: runs leading wait-free lists now and queues the rest part by part.
fn submit_cut(this: This, lists: &[This], frame: Option<Underway>) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let first = if lock(&queue(this).held).is_empty() {
        lists
            .iter()
            .position(|&l| crate::list::cut_list(l))
            .unwrap_or(lists.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| crate::list::host_named(l))
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {first} run at once, the rest part by part)",
            Some(queue(this).kind),
            first < lists.len()
        )
    });
    if first > 0 && crate::host::late() {
        // Detach host lists so the title can reset its lists before they land.
        let (taken, order) = crate::list::detach(&lists[..first]);
        name_frame(taken.iter().map(crate::list::Detached::host), &frame);
        host.execute_late(taken, order, crate::queues::for_kind(queue(this).kind), [0; 2]);
    } else if first > 0 {
        let now = crate::list::borrow(&lists[..first]);
        let hosts = now.hosts();
        name_frame(hosts.iter().copied(), &frame);
        host.execute(&hosts);
        // Release descriptor table slots immediately after synchronous execution.
        now.tables_done();
    }
    if first < lists.len() {
        let parts = crate::list::detach_parts(&lists[first..]);
        name_frame(parts.iter().flat_map(|part| &part.1).map(crate::list::Detached::host), &frame);
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::debug!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = first,
                parts = parts.len(),
                waits = parts.iter().map(|p| p.0.len()).sum::<usize>(),
                "queues: a submission is given to its queue part by part (its lists wait for memory values)"
            );
        }
        {
            let mut held = lock(&queue(this).held);
            let held_at = crate::cardzones::stamp_held(crate::queues::for_kind(queue(this).kind));
            for (waits, taken, order) in parts {
                held.extend(waits.into_iter().map(Held::Value));
                held.push(Held::Run(taken, order, QueueEdges::NONE, held_at));
            }
        }
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    // All its lists are given or in the line, each with its frame.
    drop(frame);
    // Re-check waiting queues in case this submission met another queue's wait.
    release_held(false, Releaser::Queue);
}

/// Back-pressure on the title's submitting thread, before it takes any lock a release pass holds: the passes themselves never wait for the card.
fn make_room(host: &crate::host::Host) {
    host.make_room();
}

/// Appends `what()` to the queue's held list if it is already holding items.
fn hold(this: This, what: impl FnOnce() -> Held) -> bool {
    if this.is_null() {
        return false;
    }
    let mut held = lock(&queue(this).held);
    if held.is_empty() {
        return false;
    }
    held.push(what());
    true
}

/// A queue's `held` list, for one found in [`WAITING`].
fn held_of<'a>(q: usize) -> &'a std::sync::Mutex<Vec<Held>> {
    // SAFETY: a live queue: one is freed and taken off the list only with `RELEASING` held, which every caller holds ([`release`]).
    unsafe { &(*(q as *const Queue)).held }
}

/// The queue's next submission goes behind `edges` as well.
fn attach_after(held: &mut [Held], edges: QueueEdges) {
    if let Some(Held::Run(_, _, behind, _)) = held.iter_mut().find(|h| matches!(h, Held::Run(..))) {
        behind.raise(edges);
    }
}

/// Whether the wait at the front of `held` may be passed with `edges`: an edge needs a submission behind the wait to carry it onto the card.
fn carried(held: &[Held], edges: QueueEdges) -> bool {
    edges.is_empty() || held.iter().skip(1).any(|h| matches!(h, Held::Run(..)))
}

/// A wait at a queue's front as a pass sees it, without waiting for the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ValueGate {
    /// Passed: what is behind it goes behind these edges on the card.
    Met(QueueEdges),
    /// A flight in the air, or the landing being reaped, may meet it: its landing looks again ([`landed`]).
    Pending,
    /// Nothing of ours in the air meets it: a call of the title's, or its CPU's store ([`watch_values`]).
    Unmet,
}

/// How a queue's front fence wait stands: reached, or signalled by a flight in the air (a wait on the card for that flight in place of a round trip through its landing).
fn fence_gate(fence: usize, value: u64) -> ValueGate {
    if crate::fence::value(fence as This) >= value {
        return ValueGate::Met(QueueEdges::NONE);
    }
    fence_in_flight(fence, value)
}

fn fence_in_flight(fence: usize, value: u64) -> ValueGate {
    if !crate::host::late() {
        return ValueGate::Unmet;
    }
    let edges = QueueEdges::of_host_queues(crate::host::fence_after(fence, value), crate::queues::mode());
    if edges.is_empty() { ValueGate::Unmet } else { ValueGate::Met(edges) }
}

/// What a release pass could not send without waiting for the card, as the flight to land first plus one (1: the reap of landings under way; 0: nothing). The present waits for it outside the pass ([`release_held_at_present`]).
static REFUSED: AtomicU64 = AtomicU64::new(0);

fn record_refused(refused: &crate::host::Refused) {
    if !refused.unattributed {
        REFUSED.fetch_max(refused.flight.saturating_add(1), Ordering::SeqCst);
    }
}

fn take_refused_wait() -> Option<u64> {
    match REFUSED.swap(0, Ordering::SeqCst) {
        0 => None,
        encoded => Some(encoded - 1),
    }
}

enum ReleasedOutcome {
    Sent,
    Retry(Vec<crate::list::Detached>, Vec<usize>),
    DropUnattributed(Vec<crate::list::Detached>, Vec<usize>),
}

fn classify_released(res: Result<(), crate::host::Refused>) -> ReleasedOutcome {
    match res {
        Ok(()) => ReleasedOutcome::Sent,
        Err(refused) => {
            record_refused(&refused);
            if refused.unattributed {
                ReleasedOutcome::DropUnattributed(refused.lists, refused.order)
            } else {
                ReleasedOutcome::Retry(refused.lists, refused.order)
            }
        }
    }
}

/// Sends a released part to the card without waiting for it: the part back if its prepare would wait for a flight still in the air.
fn send_released(
    host: &crate::host::Host,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    queue: usize,
    edges: QueueEdges,
) -> ReleasedOutcome {
    classify_released(host.execute_released(lists, order, queue, edges))
}

/// What one pass over the queues left them standing at.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Left {
    /// A memory value only the title's CPU may store.
    cpu_value: bool,
    /// What a flight in the air has still to do ([`STANDS_ON_GPU`]).
    gpu: bool,
}

fn host_edges_landed(edges: QueueEdges) -> bool {
    if edges.is_empty() {
        return true;
    }
    let vals = edges.host_queues(crate::queues::mode());
    crate::host::host().is_none_or(|h| h.edges_landed(vals))
}

fn arm_edges_wait(edges: QueueEdges) {
    let [gfx, compute] = edges.host_queues(crate::queues::mode());
    let wait = gfx.max(compute);
    if wait > 0 {
        REFUSED.fetch_max(wait.saturating_add(1), Ordering::SeqCst);
    }
}

fn drain_one_held(
    q: usize,
    held: &mut Vec<Held>,
    left: &mut Left,
    moved: &mut bool,
    mut run_held: impl FnMut(Vec<crate::list::Detached>, Vec<usize>, QueueEdges) -> ReleasedOutcome,
    mut edges_landed: impl FnMut(QueueEdges) -> bool,
) {
    loop {
        if let Some(&Held::Edges(edges)) = held.first() {
            if edges.is_empty() || edges_landed(edges) {
                held.remove(0);
                *moved = true;
                continue;
            }
            if matches!(held.get(1), Some(Held::Run(..))) {
                held.remove(0);
                attach_after(held, edges);
                *moved = true;
                continue;
            }
            arm_edges_wait(edges);
            left.gpu = true;
            break;
        }
        let gate = match held.first() {
            None => break,
            Some(&Held::Wait(fence, value)) => fence_gate(fence, value),
            Some(Held::Value(wait)) => value_gate(wait),
            Some(_) => ValueGate::Met(QueueEdges::NONE),
        };
        let edges = match gate {
            ValueGate::Met(edges) if carried(held, edges) => edges,
            ValueGate::Met(_) | ValueGate::Pending => {
                left.gpu = true;
                break;
            }
            ValueGate::Unmet => {
                left.cpu_value |= matches!(held.first(), Some(Held::Value(_)));
                break;
            }
        };
        match held.remove(0) {
            Held::Wait(..) | Held::Value(_) => attach_after(held, edges),
            Held::Edges(_) => unreachable!(),
            Held::Run(lists, order, after, held_at) => {
                // Mark this submission as a released part for heapfeed diagnostics.
                #[cfg(feature = "diagnostics")]
                let _released = crate::heapfeed::Released::part();
                #[cfg(feature = "diagnostics")]
                crate::capture::op(q, || format!("RUN held submission of {} lists", order.len()));
                // Count parts whose follower waits are already met (candidate for coalescing).
                #[cfg(feature = "diagnostics")]
                {
                    let waits = held.iter().take_while(|h| matches!(h, Held::Value(_))).count();
                    if waits > 0
                        && matches!(held.get(waits), Some(Held::Run(..)))
                        && held[..waits].iter().all(|h| matches!(h, Held::Value(w) if w.met()))
                    {
                        crate::copystat::add(crate::copystat::C::PartsTogether, 1);
                    }
                }
                let outcome = {
                    let _released_part = crate::cardzones::releasing(held_at);
                    run_held(lists, order, after)
                };
                match outcome {
                    ReleasedOutcome::Sent => {}
                    ReleasedOutcome::Retry(lists, order) => {
                        held.insert(0, Held::Run(lists, order, after, held_at));
                        left.gpu = true;
                        break;
                    }
                    ReleasedOutcome::DropUnattributed(lists, order) => {
                        tracing::error!(
                            lists = order.len(),
                            "queue: dropping unattributed released batch so queued present can progress"
                        );
                        crate::list::recycle(lists, &order);
                        if !after.is_empty() {
                            if matches!(held.first(), Some(Held::Run(..))) {
                                attach_after(held, after);
                            } else {
                                held.insert(0, Held::Edges(after));
                            }
                        }
                    }
                }
            }
            // Defer signal behind in-flight work if late mode is active.
            Held::Signal(fence, value) => {
                if !crate::host::late_signal(fence, value) {
                    crate::fence::set(fence as This, value);
                }
            }
            Held::Present(gate) => gate.open(),
        }
        *moved = true;
    }
    let _ = q;
}

/// Runs each waiting queue's line as far as it goes without waiting for the card: a wait another flight meets is passed with an edge on the card ([`QueueEdges`]), and what still needs a flight to land leaves the queue standing for that landing ([`landed`]).
fn drain_held() {
    let mut left;
    loop {
        left = Left::default();
        let landings = LANDINGS.load(Ordering::SeqCst);
        let queues = lock(&WAITING).clone();
        let mut moved = false;
        for q in queues {
            let mut held = lock(held_of(q));
            drain_one_held(
                q,
                &mut held,
                &mut left,
                &mut moved,
                |lists, order, after| {
                    let host = crate::host::host();
                    dispatch_released(
                        host.filter(|_| crate::host::late()),
                        lists,
                        order,
                        after,
                        |host, lists, order, after| {
                            // SAFETY: a live queue, as above.
                            let kind = unsafe { (*(q as *const Queue)).kind };
                            send_released(host, lists, order, crate::queues::for_kind(kind), after)
                        },
                        |runs| host.map(|host| host.execute(runs)).is_some(),
                    )
                },
                host_edges_landed,
            );
            if held.is_empty() {
                lock(&WAITING).retain(|&w| w != q);
            }
        }
        if moved {
            continue;
        }
        // A landing between the looks and this word would find no one standing: look again.
        STANDS_ON_GPU.store(left.gpu, Ordering::SeqCst);
        if !left.gpu || LANDINGS.load(Ordering::SeqCst) == landings {
            break;
        }
    }
    stands_at_value(left.cpu_value);
}

/// Sends a released part: behind what is in flight through `late`'s `send_late` when given, else run at once by `run_now` (false: nothing ran), its host lists then used again.
fn dispatch_released<L>(
    late: Option<L>,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    after: QueueEdges,
    send_late: impl FnOnce(L, Vec<crate::list::Detached>, Vec<usize>, QueueEdges) -> ReleasedOutcome,
    run_now: impl FnOnce(&[&crate::host::HostList]) -> bool,
) -> ReleasedOutcome {
    if let Some(late) = late {
        return send_late(late, lists, order, after);
    }
    let runs: Vec<&crate::host::HostList> = order.iter().map(|&i| lists[i].host()).collect();
    if run_now(&runs) {
        crate::list::recycle(lists, &order);
    }
    ReleasedOutcome::Sent
}

/// Runs held queue items as far as waits are met (or all of them when `all` is true).
pub(crate) fn release_held(all: bool, by: Releaser) {
    if lock(&WAITING).is_empty() {
        return;
    }
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Release);
    // Only speculative passes return on contention: a fence signal's pass must not hide an intermediate value, and the present's is its own.
    let mut guard = if !all && !matches!(by, Releaser::Fence | Releaser::Present) {
        RECHECK.store(true, Ordering::SeqCst);
        match RELEASING.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return,
        }
    } else {
        releasing(by)
    };
    loop {
        RECHECK.store(false, Ordering::SeqCst);
        if all {
            drain_forcing(crate::host::late());
        } else {
            drain_held();
        }
        drop(guard);
        if !RECHECK.load(Ordering::SeqCst) {
            break;
        }
        guard = match RELEASING.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => break,
        };
    }
}

/// Waits passed unmet since the last [`take_forced`]: `[0]` fence waits, `[1]` memory value waits.
static FORCED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

pub(crate) fn take_forced() -> [u64; 2] {
    [
        FORCED[0].swap(0, Ordering::Relaxed),
        FORCED[1].swap(0, Ordering::Relaxed),
    ]
}

fn note_forced(value: bool) {
    FORCED[usize::from(value)].fetch_add(1, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Forced, 1);
}

/// The wait at the front of a waiting queue, as [`pick_forced`] sees it.
#[derive(Clone, Copy)]
enum Front {
    Fence(usize, u64),
    Value,
}

/// A waiting queue as [`pick_forced`] sees it: the wait at its front and the fence signals it holds.
struct Standing {
    front: Option<Front>,
    signals: Vec<(usize, u64)>,
}

impl Standing {
    fn of(held: &[Held]) -> Self {
        let front = match held.first() {
            Some(&Held::Wait(fence, value)) => Some(Front::Fence(fence, value)),
            Some(Held::Value(_)) => Some(Front::Value),
            _ => None,
        };
        let signals = held
            .iter()
            .filter_map(|h| match h {
                &Held::Signal(fence, value) => Some((fence, value)),
                _ => None,
            })
            .collect();
        Self { front, signals }
    }
}

/// The queue whose front wait is passed unmet next: a fence wait no other queue holds the signal for, else a memory value wait, else the first wait (a cycle).
fn pick_forced(queues: &[Standing]) -> Option<usize> {
    let signalled_elsewhere = |i: usize, fence: usize, value: u64| {
        queues
            .iter()
            .enumerate()
            .any(|(j, q)| j != i && q.signals.iter().any(|&(f, s)| f == fence && s >= value))
    };
    queues
        .iter()
        .enumerate()
        .position(
            |(i, q)| matches!(q.front, Some(Front::Fence(f, v)) if !signalled_elsewhere(i, f, v)),
        )
        .or_else(|| {
            queues
                .iter()
                .position(|q| matches!(q.front, Some(Front::Value)))
        })
        .or_else(|| queues.iter().position(|q| q.front.is_some()))
}

/// What a submission behind a forced fence wait goes behind: the flight that signals the fence, if one is in the air.
fn fence_force_after(fence: usize, value: u64, late: bool) -> QueueEdges {
    if late {
        QueueEdges::of_host_queues(crate::host::fence_after(fence, value), crate::queues::mode())
    } else {
        QueueEdges::NONE
    }
}

/// What a submission behind a forced memory value wait goes behind: everything sent on the graphics host queue so far.
fn value_force_after(late: bool) -> QueueEdges {
    if late {
        QueueEdges::of_host_queues(crate::host::value_force_after(), crate::queues::mode())
    } else {
        QueueEdges::NONE
    }
}

/// Passes one unmet wait at a waiting queue's front ([`pick_forced`]); its next submission goes behind what may meet it. Whether one was passed.
fn force_one(late: bool) -> bool {
    let queues = lock(&WAITING).clone();
    let standing: Vec<Standing> = queues
        .iter()
        .map(|&q| Standing::of(&lock(held_of(q))))
        .collect();
    let Some(i) = pick_forced(&standing) else {
        return false;
    };
    let q = queues[i];
    let mut held = lock(held_of(q));
    let after = match held.first() {
        Some(&Held::Wait(fence, value)) => {
            note_forced(false);
            tracing::error!(
                queue = format_args!("{q:#x}"),
                fence = format_args!("{fence:#x}"),
                value,
                now = crate::fence::value(fence as This),
                "queues: a stalled present passes a fence wait not reached"
            );
            fence_force_after(fence, value, late)
        }
        Some(Held::Value(wait)) => {
            note_forced(true);
            tracing::error!(
                queue = format_args!("{q:#x}"),
                ?wait,
                now = ?wait.now(),
                "queues: a stalled present passes a wait for a memory value not met"
            );
            value_force_after(late)
        }
        _ => return true,
    };
    pass_front(&mut held, after);
    true
}

/// Drops the wait at the queue's front; its next submission goes behind `after` as well.
fn pass_front(held: &mut Vec<Held>, after: QueueEdges) {
    held.remove(0);
    attach_after(held, after);
}

/// Runs everything waiting queues hold, passing one blocked wait at a time so a held producer runs before its consumer is forced.
fn drain_forcing(late: bool) {
    loop {
        drain_held();
        if !force_one(late) {
            break;
        }
    }
}

/// At a present: waits until its queue's line reaches its `gate` ([`hold_present`]), passing no wait; landings, fence signals and the value watcher run the line meanwhile. A part this thread's pass would not send without waiting for the card ([`REFUSED`]) is waited for outside the pass. Past `stall` the line is stuck: said with what each queue holds, then waits are passed one at a time ([`force_one`], counted) until the gate opens.
fn release_held_at_present(late: bool, gate: &PresentGate, stall: std::time::Duration) {
    if gate.is_open() {
        return;
    }
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Release);
    crate::host::reap_completed();
    let deadline = std::time::Instant::now() + stall;
    let mut stuck = false;
    loop {
        let guard = releasing(Releaser::Present);
        RECHECK.store(false, Ordering::SeqCst);
        REFUSED.store(0, Ordering::SeqCst);
        let forced = stuck && force_one(late);
        drain_held();
        drop(guard);
        if let Some(flight) = take_refused_wait() {
            wait_refused(flight);
            continue;
        }
        if gate.is_open() {
            break;
        }
        if forced {
            continue;
        }
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        if !left.is_zero() {
            if gate.wait_open(left) {
                break;
            }
        } else if !stuck {
            stuck = true;
            tracing::error!(
                ?stall,
                held = ?held_report(),
                "present: its queue's line did not reach it in time; waits are passed one at a time until it does"
            );
        } else if gate.wait_open(stall) {
            break;
        }
    }
    if RECHECK.load(Ordering::SeqCst) {
        release_held(false, Releaser::Present);
    }
}

/// Waits, outside any pass, for the flight a refused part waits for (0: the reap of landings under way).
fn wait_refused(flight: u64) {
    if let Some(host) = crate::host::host() {
        host.wait_landed(flight);
    }
}

/// Non-blocking summary of what each waiting queue holds, for stall reports (`crate::stall`).
pub(crate) fn held_report() -> Vec<String> {
    let Ok(waiting) = WAITING.try_lock() else {
        return vec!["queues: the list of waiting queues is locked".into()];
    };
    let mut lines = Vec::new();
    for &q in waiting.iter() {
        // SAFETY: a live queue: one is freed and taken off the list with the list locked ([`release`]).
        let queue = unsafe { &*(q as *const Queue) };
        let Ok(held) = queue.held.try_lock() else {
            lines.push(format!("queue {q:#x} kind {}: what it holds is locked", queue.kind));
            continue;
        };
        let stands = match held.first() {
            None => "nothing".to_string(),
            Some(&Held::Wait(fence, value)) => {
                format!("a wait for the fence {fence:#x} to reach {value} (now {})", crate::fence::value(fence as This))
            }
            Some(Held::Value(wait)) => format!("{wait:?} (in memory now: {:?})", wait.now()),
            Some(Held::Run(_, order, _, _)) => format!("a submission of {} lists", order.len()),
            Some(&Held::Edges(edges)) => format!("carried queue edges {:?}", edges.host_queues(crate::queues::mode())),
            Some(&Held::Signal(fence, value)) => format!("a signal of the fence {fence:#x} to {value}"),
            Some(Held::Present(gate)) => format!("a present (gate open: {})", gate.is_open()),
        };
        let count = |f: fn(&Held) -> bool| held.iter().filter(|h| f(h)).count();
        let signals: Vec<String> = held
            .iter()
            .filter_map(|h| match h {
                &Held::Signal(fence, value) => {
                    Some(format!("{fence:#x} to {value} (now {})", crate::fence::value(fence as This)))
                }
                _ => None,
            })
            .take(4)
            .collect();
        lines.push(format!(
            "queue {q:#x} kind {} stands at {stands}; behind it {} fence waits, {} value waits, {} submissions, {} signals {signals:?}",
            queue.kind,
            count(|h| matches!(h, Held::Wait(..))),
            count(|h| matches!(h, Held::Value(_))),
            count(|h| matches!(h, Held::Run(..))),
            count(|h| matches!(h, Held::Signal(..))),
        ));
    }
    lines
}

/// Whether a queue may pass `wait`: memory holds the value, or, with submissions sent to the card without a wait (`crate::host::late`), a flight in the air writes it, the part behind the wait then going behind that flight on the card. Never waits for the card.
fn value_gate(wait: &crate::list::ValueWait) -> ValueGate {
    if wait.met() {
        return ValueGate::Met(QueueEdges::NONE);
    }
    if crate::host::late() { late_value(wait) } else { ValueGate::Unmet }
}

fn late_value(wait: &crate::list::ValueWait) -> ValueGate {
    crate::host::late_value(wait)
}

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "win64" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "queues: command queue made");
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
        held: Default::default(),
        id: next_id(),
        posted: AtomicU64::new(0),
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// Console queue description with engine/pipe and queue index.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// `CreateCommandQueueX`: forwards to standard queue creation.
pub(crate) extern "win64" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "queues: console command queue made");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
/// Releases a queue reference, removing it from `WAITING` under `RELEASING` on the last drop.
extern "win64" fn release(this: This) -> u32 {
    let mut held_releasing = false;
    let count = object::release_boxed_held::<Queue, _>(this, || {
        let one = releasing(Releaser::Queue);
        held_releasing = true;
        let mut waiting = lock(&WAITING);
        waiting.retain(|&q| q != this as usize);
        (one, waiting)
    });
    // Hand off any speculative rescan that saw `RELEASING` busy during destroy.
    if held_releasing && RECHECK.load(Ordering::SeqCst) {
        release_held(false, Releaser::Queue);
    }
    count
}

/// Submits command lists to the host GPU, holding them if the queue is waiting on a fence.
extern "win64" fn execute(this: This, count: u32, lists: *const This) {
    if lists.is_null() {
        return;
    }
    let frame = frame_in_the_making(this);
    #[cfg(test)]
    numbered();
    crate::ccd::roles::submitted();
    let _timed = crate::framewaits::call(crate::framewaits::Call::Execute);
    // SAFETY: the title passes `count` lists.
    let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
    // Before the wait for room and every lock: a landing started while a list runs its packets takes those.
    crate::list::settle_submitted(lists);
    if let Some(host) = crate::host::host() {
        entry_scope(
            this,
            crate::cardzones::call_entered,
            || {
                let _zones = title_submits();
                make_room(host);
                submit_cut(this, lists, frame);
            },
            || {
                let _zones = title_submits();
                execute_unqueued(host, this, lists);
            },
        );
        return;
    }
    let _ = this;
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "queues: command lists submitted with no host device to run them");
    }
}

/// A title call with a host, entered by `enter` ([`crate::cardzones::call_entered`]) before it splits into its queue's cut (`queued`) or a null queue's run (`unqueued`), so the sends of both see the entry.
fn entry_scope<R>(
    this: This,
    enter: impl FnOnce() -> crate::cardzones::CallEntry,
    queued: impl FnOnce() -> R,
    unqueued: impl FnOnce() -> R,
) -> R {
    let _entry = enter();
    if this.is_null() { unqueued() } else { queued() }
}

/// Names the title's submitting thread and enters its submit zone.
fn title_submits() -> crate::submitzones::Opened {
    vesuvite_tracy::title_thread_name("title: submits");
    crate::submitzones::enter(crate::submitzones::Place::Queue)
}

/// The title's `lists` submitted with no queue: held behind what waits, else run at once.
fn execute_unqueued(host: &crate::host::Host, this: This, lists: &[This]) {
    let kept = hold(this, || {
        let (taken, order) = crate::list::detach(lists);
        Held::Run(taken, order, QueueEdges::NONE, crate::cardzones::stamp_held(crate::queues::GRAPHICS))
    });
    // Diagnostics: record submission order beside recorded command ops.
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let kind = (!this.is_null()).then(|| queue(this).kind);
        // The lists as the frame's other lines name them (their host sides).
        let named: Vec<String> = lists
            .iter()
            .map(|&l| crate::list::host_named(l))
            .collect();
        format!("SUBMIT queue kind {kind:?} held {kept} lists {named:?}")
    });
    if kept {
        return;
    }
    let now = crate::list::borrow(lists);
    let hosts = now.hosts();
    host.execute(&hosts);
    now.tables_done();
    // Bottom-of-pipe writes may satisfy another queue's wait.
    release_held(false, Releaser::Queue);
}

/// Present plane descriptor (72 bytes) filled by the title.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
    _source: *const u8,
    _placement: *const u8,
    colour_space: u32,
    _rest: [u32; 7],
}
const _: () = assert!(std::mem::size_of::<Plane>() == 72);
/// HDR10 plane colour space (`DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`).
const HDR10_COLOUR_SPACE: u32 = 12;
/// SDR plane colour space (`DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709`).
const SDR_COLOUR_SPACE: u32 = 0;
/// Frame-tagged submission; delegates to [`execute`].
extern "win64" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}
/// Sync-tagged fence signal; delegates to [`signal`].
extern "win64" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "win64" fn marker(_: This) {}

mod fence;
#[allow(unused_imports)]
pub use fence::*;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// GPU clock at [`TIMESTAMP_FREQUENCY`] ticks per second since process start.
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
    /// Qword read from a mapped host buffer kept by the list (e.g. compacted AS size).
    Mapped(usize),
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        let value = match self {
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64
            }
            Written::SystemTimestamp => system_timestamp(),
            // SAFETY: a mapped buffer the list keeps until its reset.
            Written::Mapped(from) => unsafe { std::ptr::read_volatile(from as *const u64) },
        };
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
        }
        // Account for bottom-of-pipe writes into live piece copies.
        #[cfg(feature = "diagnostics")]
        crate::pieces::ours(at as usize, bytes, crate::pieces::Ours::BottomOfPipe);
        // Into the heap fed in the card's memory: likewise.
        crate::heapfeed::layer_wrote(at as usize, bytes);
    }
}

fn system_timestamp() -> u64 {
    crate::os::qpc_now() as u64
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// Hook invoked on the presenting thread after each host Present returns.
static ON_PRESENT: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Sets what runs after each present.
pub fn on_present(hook: fn()) {
    let _ = ON_PRESENT.set(hook);
}

/// Frames presented so far ([`FRAMES`]).
pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// The frame this thread's last present was given to the host with.
    static CARRIED: std::cell::Cell<Option<Frame>> = const { std::cell::Cell::new(None) };
}

/// The host was asked to show `frame`.
#[cfg(test)]
pub(crate) fn asked_to_show(frame: Frame) {
    CARRIED.set(Some(frame));
}

/// A queue the title's calls are made on; for tests alone in their process.
#[cfg(test)]
pub(crate) struct QueueForTest(Box<Queue>);

// SAFETY: a queue is called by any thread; its table is constant.
#[cfg(test)]
unsafe impl Sync for QueueForTest {}

#[cfg(test)]
impl QueueForTest {
    pub(crate) fn new() -> Self {
        Self::of_kind(0)
    }

    /// 2: a compute queue.
    pub(crate) fn of_kind(kind: u32) -> Self {
        let desc = QueueDesc { kind, priority: 0, flags: 0, nodes: 1 };
        Self(Box::new(Queue { object: Object::new(&FUNCTIONS), kind, desc, held: Default::default(), id: next_id(), posted: AtomicU64::new(0) }))
    }

    fn this(&self) -> This {
        std::ptr::from_ref(&*self.0).cast()
    }

    /// `ExecuteCommandLists`.
    pub(crate) fn submits(&self, lists: &[This]) {
        execute(self.this(), lists.len() as u32, lists.as_ptr());
    }

    /// `PresentX` of `texture`: the frame the host was given with it.
    pub(crate) fn presents(&self, texture: This) -> Frame {
        self.presents_planes(&[texture])
    }

    /// `PresentX` of the first of `textures` with the others over it.
    pub(crate) fn presents_planes(&self, textures: &[This]) -> Frame {
        self.presents_tagged(&textures.iter().map(|&texture| (texture, SDR_COLOUR_SPACE)).collect::<Vec<_>>())
    }

    /// `PresentX` of planes, each with the colour space the title gives it.
    pub(crate) fn presents_tagged(&self, tagged: &[(This, u32)]) -> Frame {
        let plane = |(texture, colour_space): &(This, u32)| Plane { token: 0, count: 1, resources: std::ptr::from_ref(texture), _source: std::ptr::null(), _placement: std::ptr::null(), colour_space: *colour_space, _rest: [0; 7] };
        let planes: Vec<Plane> = tagged.iter().map(plane).collect();
        CARRIED.set(None);
        assert_eq!(present::present(self.this(), planes.len() as u32, planes.as_ptr(), std::ptr::null()), S_OK);
        CARRIED.take().expect("the host was asked")
    }

    /// Has this thread's next submission or present stop behind the point where its number is given, and a present's gate is open, and run `what` there.
    pub(crate) fn stops_next(what: impl FnOnce() + 'static) {
        MEANWHILE.set(Some(Box::new(what)));
    }

    pub(crate) fn holds(&self) -> usize {
        lock(&self.0.held).len()
    }

    pub(crate) fn posted(&self) -> u64 {
        self.0.posted.load(Ordering::Relaxed)
    }
}

/// One more present; for tests alone in their process.
#[cfg(test)]
pub(crate) fn present_for_test() {
    FRAMES.fetch_add(1, Ordering::Relaxed);
}

mod present;
#[allow(unused_imports)]
pub use present::*;

mod table;
#[allow(unused_imports)]
pub use table::*;

#[cfg(test)]
mod tests;

/// The waiting list and the forced counts are the process's: one test that uses them at a time.
#[cfg(test)]
static TEST_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod forced_tests {
    use super::*;

    fn edges(after: [u64; 2]) -> QueueEdges {
        QueueEdges::of_host_queues(after, crate::queues::QueueMode::Split)
    }

    fn run(after: [u64; 2]) -> Held {
        Held::Run(Vec::new(), Vec::new(), edges(after), crate::cardzones::UNSTAMPED)
    }

    fn run_after(held: &Held) -> Option<[u64; 2]> {
        match held {
            Held::Run(_, _, after, _) => Some(after.host_queues(crate::queues::QueueMode::Split)),
            _ => None,
        }
    }

    fn standing(held: &[Held]) -> Standing {
        Standing::of(held)
    }

    #[test]
    fn a_consumer_is_not_forced_while_another_queue_holds_its_signal() {
        let consumer = [Held::Wait(0xf0, 5), run([0; 2])];
        let producer = [Held::Wait(0xf1, 1), run([0; 2]), Held::Signal(0xf0, 5)];
        assert_eq!(
            pick_forced(&[standing(&consumer), standing(&producer)]),
            Some(1)
        );
        let short = [Held::Wait(0xf1, 1), run([0; 2]), Held::Signal(0xf0, 4)];
        assert_eq!(
            pick_forced(&[standing(&consumer), standing(&short)]),
            Some(0)
        );
    }

    #[test]
    fn an_unblocked_fence_wait_is_forced_before_a_value_wait() {
        let value = Standing {
            front: Some(Front::Value),
            signals: Vec::new(),
        };
        let fence = [Held::Wait(0xf0, 1), run([0; 2])];
        assert_eq!(pick_forced(&[value, standing(&fence)]), Some(1));
        let value = Standing {
            front: Some(Front::Value),
            signals: Vec::new(),
        };
        let held_back = [Held::Wait(0xf0, 1), run([0; 2])];
        let producer = Standing {
            front: None,
            signals: vec![(0xf0, 1)],
        };
        assert_eq!(
            pick_forced(&[standing(&held_back), value, producer]),
            Some(1)
        );
    }

    #[test]
    fn a_cycle_forces_the_first_queue_and_nothing_left_forces_none() {
        let mut queues = [
            vec![Held::Wait(0xf1, 1), Held::Signal(0xf0, 1)],
            vec![Held::Wait(0xf0, 1), Held::Signal(0xf1, 1)],
        ];
        assert_eq!(
            pick_forced(&[standing(&queues[0]), standing(&queues[1])]),
            Some(0)
        );
        let mut forced = 0;
        while let Some(i) = pick_forced(&queues.iter().map(|h| standing(h)).collect::<Vec<_>>()) {
            pass_front(&mut queues[i], QueueEdges::NONE);
            queues[i].retain(|h| !matches!(h, Held::Signal(..)));
            forced += 1;
            assert!(forced <= 2, "forcing a cycle did not end");
        }
        assert_eq!(forced, 2);
        assert_eq!(pick_forced(&[]), None);
        assert_eq!(pick_forced(&[standing(&[run([0; 2])])]), None);
    }

    #[test]
    fn forced_waits_in_a_row_raise_the_next_submission_to_their_largest_after() {
        let mut held = vec![
            Held::Wait(0xa, 1),
            Held::Wait(0xb, 1),
            Held::Signal(0xc, 1),
            run([3, 0]),
            run([0, 0]),
        ];
        pass_front(&mut held, edges([5, 0]));
        pass_front(&mut held, edges([2, 7]));
        assert!(matches!(held[0], Held::Signal(0xc, 1)));
        assert_eq!(run_after(&held[1]), Some([5, 7]));
        assert_eq!(run_after(&held[2]), Some([0, 0]));
        pass_front(&mut held, edges([9, 9]));
        assert_eq!(run_after(&held[0]), Some([9, 9]));
        assert_eq!(run_after(&held[1]), Some([0, 0]));
    }

    #[test]
    fn forced_waits_are_counted_by_kind_and_taken_once() {
        let _serial = lock(&TEST_SERIAL);
        let _ = take_forced();
        note_forced(false);
        note_forced(true);
        note_forced(true);
        assert_eq!(take_forced(), [1, 2]);
        assert_eq!(take_forced(), [0, 0]);
    }
}

#[cfg(test)]
mod scheduler_tests {
    use super::*;
    use crate::queues::QueueMode;
    use crate::reclaim::QueueSlot;
    use std::time::{Duration, Instant};

    use super::TEST_SERIAL as SERIAL;

    fn test_queue() -> Box<Queue> {
        Box::new(Queue {
            object: Object::new(&FUNCTIONS),
            kind: 0,
            desc: QueueDesc { kind: 0, priority: 0, flags: 0, nodes: 1 },
            held: Default::default(),
            id: next_id(),
            posted: AtomicU64::new(0),
        })
    }

    fn test_fence(initial: u64) -> This {
        let mut out: This = std::ptr::null();
        let made = crate::fence::create(std::ptr::null(), initial, 0, &crate::fence::FENCE_IIDS[0], &mut out);
        assert_eq!(made, S_OK);
        out
    }

    fn address(queue: &Queue) -> usize {
        std::ptr::from_ref(queue) as usize
    }

    fn waiting(queue: &Queue) -> bool {
        lock(&WAITING).contains(&address(queue))
    }

    fn word_wait(word: &AtomicU64, reference: u64) -> crate::list::ValueWait {
        crate::list::ValueWait::new(word.as_ptr() as u64, 7, reference, None)
    }

    #[test]
    fn a_present_waits_for_a_value_stored_later_and_its_line_runs_in_order_with_nothing_forced() {
        let _serial = lock(&SERIAL);
        let _ = take_forced();
        let queue = test_queue();
        let fence = test_fence(0);
        let (first, second) = (AtomicU64::new(0), AtomicU64::new(0));
        let gate = PresentGate::default();
        lock(&queue.held).extend([
            Held::Value(word_wait(&first, 1)),
            Held::Signal(fence as usize, 1),
            Held::Value(word_wait(&second, 1)),
            Held::Signal(fence as usize, 2),
            Held::Present(gate.clone()),
        ]);
        lock(&WAITING).push(address(&queue));
        second.store(1, Ordering::SeqCst);
        release_held(false, Releaser::Queue);
        assert_eq!(crate::fence::value(fence), 0, "a later wait met first moves nothing past the front");
        assert!(!gate.is_open());
        let started = Instant::now();
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(20));
                first.store(1, Ordering::SeqCst);
                release_held(false, Releaser::Watcher);
            });
            release_held_at_present(false, &gate, Duration::from_secs(30));
        });
        assert!(gate.is_open());
        assert!(started.elapsed() < Duration::from_secs(10), "waited {:?}", started.elapsed());
        assert_eq!(crate::fence::value(fence), 2, "both parts ran, in order");
        assert_eq!(take_forced(), [0, 0], "no wait was passed unmet");
        assert!(lock(&queue.held).is_empty() && !waiting(&queue));
    }

    #[test]
    fn a_present_stuck_past_its_deadline_passes_waits_one_at_a_time_counted_and_is_shown() {
        let _serial = lock(&SERIAL);
        let _ = take_forced();
        let queue = test_queue();
        let fence = test_fence(0);
        let word = AtomicU64::new(0);
        let gate = PresentGate::default();
        lock(&queue.held).extend([
            Held::Value(word_wait(&word, 1)),
            Held::Wait(fence as usize, 1),
            Held::Run(Vec::new(), Vec::new(), QueueEdges::NONE, crate::cardzones::UNSTAMPED),
            Held::Present(gate.clone()),
        ]);
        lock(&WAITING).push(address(&queue));
        let stall = Duration::from_millis(20);
        let started = Instant::now();
        release_held_at_present(false, &gate, stall);
        assert!(started.elapsed() >= stall, "forced before the deadline: {:?}", started.elapsed());
        assert!(gate.is_open());
        assert_eq!(take_forced(), [1, 1], "the value wait, then the fence wait");
        assert!(lock(&queue.held).is_empty() && !waiting(&queue));
    }

    #[test]
    fn a_present_on_a_queue_that_holds_nothing_leaves_other_queues_waits_standing() {
        let _serial = lock(&SERIAL);
        let _ = take_forced();
        let other = test_queue();
        let fence = test_fence(0);
        lock(&other.held).extend([Held::Wait(fence as usize, 1), Held::Run(Vec::new(), Vec::new(), QueueEdges::NONE, crate::cardzones::UNSTAMPED)]);
        lock(&WAITING).push(address(&other));
        let presenting = test_queue();
        let gate = hold_present(std::ptr::from_ref(&*presenting).cast()).0;
        assert!(gate.is_open());
        release_held_at_present(false, &gate, Duration::ZERO);
        assert_eq!(take_forced(), [0, 0]);
        assert_eq!(lock(&other.held).len(), 2, "a wait is kept across frames");
        crate::fence::set(fence, 1);
        release_held(false, Releaser::Queue);
        assert!(lock(&other.held).is_empty() && !waiting(&other));
    }

    #[test]
    fn a_release_pass_returns_at_once_while_a_fence_is_pending_and_runs_on_when_it_moves() {
        let _serial = lock(&SERIAL);
        let queue = test_queue();
        let fence = test_fence(0);
        let gate = PresentGate::default();
        lock(&queue.held).extend([
            Held::Wait(fence as usize, 5),
            Held::Run(Vec::new(), Vec::new(), QueueEdges::NONE, crate::cardzones::UNSTAMPED),
            Held::Present(gate.clone()),
        ]);
        lock(&WAITING).push(address(&queue));
        let started = Instant::now();
        release_held(false, Releaser::Queue);
        assert!(started.elapsed() < Duration::from_millis(500), "the pass waited: {:?}", started.elapsed());
        assert_eq!(lock(&queue.held).len(), 3, "nothing passes a fence not reached");
        assert!(waiting(&queue) && !gate.is_open());
        assert!(!gate.wait_open(Duration::from_millis(5)));
        crate::fence::set(fence, 5);
        release_held(false, Releaser::Queue);
        assert!(lock(&queue.held).is_empty());
        assert!(!waiting(&queue), "a queue that holds nothing is off the list");
        assert!(gate.is_open() && gate.wait_open(Duration::ZERO));
    }

    #[test]
    fn a_present_posted_to_a_queue_that_holds_nothing_is_open_at_once() {
        let _serial = lock(&SERIAL);
        let queue = test_queue();
        let this = std::ptr::from_ref(&*queue).cast();
        assert!(hold_present(this).0.is_open());
        let fence = test_fence(0);
        lock(&queue.held).push(Held::Wait(fence as usize, 1));
        lock(&WAITING).push(address(&queue));
        let gate = hold_present(this).0;
        assert!(!gate.is_open(), "posted behind the wait");
        release_held(true, Releaser::Present);
        assert!(gate.is_open(), "a forced pass reaches it");
        assert!(!waiting(&queue));
    }

    #[test]
    fn merged_mode_orders_a_part_behind_compute_and_graphics_writers_on_one_timeline() {
        let mut held = vec![
            Held::Value(crate::list::ValueWait::new(0, 3, 1, None)),
            Held::Value(crate::list::ValueWait::new(0, 3, 2, None)),
            Held::Run(Vec::new(), Vec::new(), QueueEdges::NONE, crate::cardzones::UNSTAMPED),
            Held::Run(Vec::new(), Vec::new(), QueueEdges::NONE, crate::cardzones::UNSTAMPED),
        ];
        let from_graphics = QueueEdges::of_host_queues([3, 0], QueueMode::Merged);
        let from_compute = QueueEdges::of_host_queues([0, 9], QueueMode::Merged);
        assert!(carried(&held, from_graphics));
        held.remove(0);
        attach_after(&mut held, from_graphics);
        held.remove(0);
        attach_after(&mut held, from_compute);
        let Held::Run(_, _, first, _) = &held[0] else { panic!("a part first") };
        assert_eq!(first.get(QueueSlot::Gfx), 9, "behind the later of both writers");
        assert_eq!(first.get(QueueSlot::Compute), 0, "merged: no compute timeline");
        assert_eq!(first.host_queues(QueueMode::Merged), [9, 0]);
        let Held::Run(_, _, second, _) = &held[1] else { panic!("a second part") };
        assert!(second.is_empty(), "only the next part carries the edge");
        let lone = [Held::Value(crate::list::ValueWait::new(0, 3, 1, None))];
        assert!(!carried(&lone, from_compute), "an edge with no part behind it is not dropped");
        assert!(carried(&lone, QueueEdges::NONE));
    }

    #[test]
    fn the_value_watch_wakes_on_an_event_long_before_its_quiet_look() {
        let watch = ValueWatch::new();
        assert!(watch.set_stands(true));
        let mut seen = 0;
        assert_eq!(watch.wait_turn(&mut seen, Duration::from_secs(5)), Woke::Event, "standing is an event");
        let started = Instant::now();
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(20));
                watch.event();
            });
            assert_eq!(watch.wait_turn(&mut seen, Duration::from_secs(30)), Woke::Event);
        });
        assert!(started.elapsed() < Duration::from_secs(5), "woke after {:?}", started.elapsed());
        assert_eq!(watch.wait_turn(&mut seen, Duration::from_millis(2)), Woke::Timeout);
        assert!(!watch.set_stands(true), "no change");
        assert!(watch.set_stands(false));
    }

    #[test]
    fn unattributed_refusal_does_not_arm_refused_or_spin_present() {
        let _serial = lock(&SERIAL);
        REFUSED.store(0, Ordering::SeqCst);

        let unattr = crate::host::Refused { lists: Vec::new(), order: Vec::new(), flight: 0, unattributed: true };
        record_refused(&unattr);
        assert_eq!(REFUSED.load(Ordering::SeqCst), 0);
        assert_eq!(take_refused_wait(), None);

        let reaping = crate::host::Refused { lists: Vec::new(), order: Vec::new(), flight: 0, unattributed: false };
        record_refused(&reaping);
        assert_eq!(REFUSED.load(Ordering::SeqCst), 1);
        assert_eq!(take_refused_wait(), Some(0));

        let flight = crate::host::Refused { lists: Vec::new(), order: Vec::new(), flight: 7, unattributed: false };
        record_refused(&flight);
        record_refused(&unattr);
        assert_eq!(take_refused_wait(), Some(7));
        assert_eq!(take_refused_wait(), None);

        let gate = PresentGate::default();
        let mut held = vec![
            Held::Run(Vec::new(), Vec::new(), QueueEdges::NONE, crate::cardzones::UNSTAMPED),
            Held::Present(gate.clone()),
        ];
        let mut left = Left::default();
        let mut moved = false;
        drain_one_held(
            0,
            &mut held,
            &mut left,
            &mut moved,
            |lists, order, _| {
                classify_released(Err(crate::host::Refused { lists, order, flight: 0, unattributed: true }))
            },
            |_| true,
        );
        assert!(moved);
        assert!(!left.gpu);
        assert!(held.is_empty(), "unattributed run must not wedge the queue");
        assert!(gate.is_open(), "queued present behind unattributed run must open");
        assert_eq!(take_refused_wait(), None);

        release_held_at_present(false, &gate, Duration::from_secs(5));
        assert_eq!(REFUSED.load(Ordering::SeqCst), 0);

        let dep = QueueEdges::of_host_queues([9, 0], crate::queues::QueueMode::Split);
        let mut fwd_held = vec![
            Held::Run(Vec::new(), Vec::new(), dep, crate::cardzones::UNSTAMPED),
            Held::Run(Vec::new(), Vec::new(), QueueEdges::NONE, crate::cardzones::UNSTAMPED),
        ];
        let mut fwd_left = Left::default();
        let mut fwd_moved = false;
        let mut seen_after = QueueEdges::NONE;
        let mut call_n = 0usize;
        drain_one_held(
            0,
            &mut fwd_held,
            &mut fwd_left,
            &mut fwd_moved,
            |lists, order, after| {
                call_n += 1;
                if call_n == 1 {
                    classify_released(Err(crate::host::Refused { lists, order, flight: 0, unattributed: true }))
                } else {
                    seen_after = after;
                    ReleasedOutcome::Sent
                }
            },
            |_| false,
        );
        assert_eq!(seen_after.host_queues(crate::queues::QueueMode::Split), [9, 0], "carried edge forwards to following run");
        assert!(fwd_held.is_empty());

        let dep_gate = PresentGate::default();
        let mut dep_held = vec![
            Held::Run(Vec::new(), Vec::new(), dep, crate::cardzones::UNSTAMPED),
            Held::Present(dep_gate.clone()),
        ];
        let mut dep_left = Left::default();
        let mut dep_moved = false;
        drain_one_held(
            0,
            &mut dep_held,
            &mut dep_left,
            &mut dep_moved,
            |lists, order, _| {
                classify_released(Err(crate::host::Refused { lists, order, flight: 0, unattributed: true }))
            },
            |_| false,
        );
        assert!(dep_left.gpu);
        assert!(!dep_gate.is_open(), "present behind a carried edge must wait while producer is in flight");
        assert!(matches!(dep_held.first(), Some(Held::Edges(e)) if *e == dep));
        assert_eq!(take_refused_wait(), Some(9), "present waits for concrete producer flight");

        let mut dep_left2 = Left::default();
        let mut dep_moved2 = false;
        drain_one_held(
            0,
            &mut dep_held,
            &mut dep_left2,
            &mut dep_moved2,
            |_, _, _| ReleasedOutcome::Sent,
            |e| e == dep,
        );
        assert!(dep_moved2);
        assert!(!dep_left2.gpu);
        assert!(dep_held.is_empty());
        assert!(dep_gate.is_open(), "present opens once carried edge lands");

        let gate2 = PresentGate::default();
        let mut held2 = vec![
            Held::Run(Vec::new(), Vec::new(), QueueEdges::NONE, crate::cardzones::UNSTAMPED),
            Held::Present(gate2.clone()),
        ];
        let mut left2 = Left::default();
        let mut moved2 = false;
        drain_one_held(
            0,
            &mut held2,
            &mut left2,
            &mut moved2,
            |lists, order, _| {
                classify_released(Err(crate::host::Refused { lists, order, flight: 0, unattributed: false }))
            },
            |_| true,
        );
        assert!(!moved2);
        assert!(left2.gpu);
        assert_eq!(held2.len(), 2, "normal reaping refusal stays queued for retry");
        assert!(!gate2.is_open());
        assert_eq!(take_refused_wait(), Some(0));
    }

    #[test]
    fn quiet_looks_grow_apart_to_a_cap_and_an_event_brings_them_close() {
        let mut wait = WATCH_FIRST;
        let mut looks = Vec::new();
        for _ in 0..8 {
            wait = next_watch(wait, Woke::Timeout);
            looks.push(wait);
        }
        assert!(looks.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(*looks.last().unwrap(), WATCH_LONGEST);
        assert!(looks[0] > WATCH_FIRST);
        assert_eq!(next_watch(WATCH_LONGEST, Woke::Event), WATCH_FIRST);
    }
}

#[cfg(test)]
mod release_attribution_tests {
    use super::*;
    use crate::cardzones::{self, SendOrigin};

    use super::TEST_SERIAL as SERIAL;

    fn part(held_at: (usize, u64)) -> Held {
        Held::Run(Vec::new(), Vec::new(), QueueEdges::NONE, held_at)
    }

    fn drain(held: &mut Vec<Held>, run_held: impl FnMut(Vec<crate::list::Detached>, Vec<usize>, QueueEdges) -> ReleasedOutcome) -> Left {
        let mut left = Left::default();
        let mut moved = false;
        drain_one_held(0, held, &mut left, &mut moved, run_held, |_| true);
        left
    }

    #[test]
    fn held_at_survives_retry() {
        let _serial = lock(&SERIAL);
        let _held_for = lock(&cardzones::HELD_LOCK);
        cardzones::take_held_for();
        let mut held = vec![part((0, 100))];
        let mut seen = Vec::new();
        let left = drain(&mut held, |lists, order, _| {
            let (origin, held_at, _) = cardzones::release_probe();
            seen.push((origin, held_at));
            ReleasedOutcome::Retry(lists, order)
        });
        assert!(left.gpu, "a refused part stands for the card");
        assert!(matches!(held.first(), Some(Held::Run(_, _, _, at)) if *at == (0, 100)), "the first stamp goes back with it");
        assert_eq!(cardzones::take_held_for(), cardzones::HeldFor::default(), "a retry sent nothing");
        let left = drain(&mut held, |_, _, _| {
            seen.push((cardzones::release_probe().0, cardzones::release_probe().1));
            cardzones::flight_sent_on_test_clock(0, 160);
            ReleasedOutcome::Sent
        });
        assert!(!left.gpu && held.is_empty());
        assert_eq!(seen, vec![(SendOrigin::ReleasedPart, (0, 100)); 2]);
        assert_eq!(
            cardzones::take_held_for(),
            cardzones::HeldFor { count: 1, total_ns: 60_000, max_ns: 60_000 },
            "held from the first stamp, not from the retry"
        );
    }

    #[test]
    fn both_release_branches_are_tagged_released() {
        let _serial = lock(&SERIAL);
        let mut held = vec![part((0, 5)), part((0, 6))];
        let mut late = [true, false].into_iter();
        let sent = std::cell::RefCell::new(Vec::new());
        drain(&mut held, |lists, order, after| {
            let probe = || cardzones::release_probe();
            dispatch_released(
                late.next().unwrap().then_some(()),
                lists,
                order,
                after,
                |(), _, _, _| {
                    sent.borrow_mut().push(("late", probe().0, probe().1));
                    ReleasedOutcome::Sent
                },
                |runs| {
                    assert!(runs.is_empty());
                    sent.borrow_mut().push(("now", probe().0, probe().1));
                    true
                },
            )
        });
        assert!(held.is_empty());
        assert_eq!(
            sent.into_inner(),
            [("late", SendOrigin::ReleasedPart, (0, 5)), ("now", SendOrigin::ReleasedPart, (0, 6))],
            "the late send and the direct run, each tagged with its own hold"
        );
        assert_eq!(cardzones::release_probe().0, SendOrigin::TitleCall, "the title's own sends are not tagged after it");
    }

    #[test]
    fn a_direct_run_that_ran_nothing_is_still_sent() {
        let outcome = dispatch_released::<()>(None, Vec::new(), Vec::new(), QueueEdges::NONE, |(), _, _, _| unreachable!(), |_| false);
        assert!(matches!(outcome, ReleasedOutcome::Sent));
    }

    #[test]
    fn both_execute_branches_send_inside_the_entry() {
        let queue = 0x1000 as This;
        let entered = |clock| move || cardzones::enter_graphics_at(clock);
        let stamp = || cardzones::release_probe().2;
        let queued = entry_scope(queue, entered(70), || ("queued", stamp()), || unreachable!("a queue cuts"));
        let unqueued = entry_scope(std::ptr::null(), entered(80), || unreachable!("no queue"), || ("unqueued", stamp()));
        let g = crate::queues::GRAPHICS;
        assert_eq!([queued, unqueued], [("queued", (g, 70)), ("unqueued", (g, 80))]);
        assert_eq!(stamp(), cardzones::UNSTAMPED, "the entry ends with the call");
    }
}

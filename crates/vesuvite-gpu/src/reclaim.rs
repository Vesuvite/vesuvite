//! Host-wide reclamation over backend `FenceBook` line serials `[gfx, compute, copy]` (aliased queues share `owner[queue]`); host timeline values are for GPU waits/signals only and never compared with serials.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use vesuvite_gpu_abi::QueueKind;
use vesuvite_gpu_abi::{AccelStructHandle, BufferId, HeapId, ImageId, PipelineId};

#[cfg(test)]
pub(crate) mod tests;

/// A host queue's place in the submitted and completed vectors (`HostBackend::completed_values`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(dead_code)]
pub(crate) enum QueueSlot {
    Gfx = 0,
    Compute = 1,
    Copy = 2,
}

#[allow(dead_code)]
impl QueueSlot {
    pub(crate) const ALL: [Self; 3] = [Self::Gfx, Self::Compute, Self::Copy];

    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// The slot a batch on `kind` advances; `merged`: compute batches run on the graphics queue.
    pub(crate) const fn of_kind(kind: QueueKind, merged: bool) -> Self {
        match kind {
            QueueKind::Graphics => Self::Gfx,
            QueueKind::Compute if merged => Self::Gfx,
            QueueKind::Compute => Self::Compute,
            QueueKind::Copy => Self::Copy,
        }
    }

    /// `values` with the compute slot reading the graphics queue's when `merged`.
    pub(crate) const fn fold(values: [u64; 3], merged: bool) -> [u64; 3] {
        if merged { [values[0], values[0], values[2]] } else { values }
    }
}

/// When a retired object may go: once no list live at `recording` or before is live, and backend `FenceBook` line serials `[gfx, compute, copy]` reach `queues`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EpochTicket {
    recording: u64,
    queues: [u64; 3],
}

#[allow(dead_code)]
impl EpochTicket {
    /// The last recording serial given when the ticket was taken.
    pub(crate) const fn recording(&self) -> u64 {
        self.recording
    }

    /// The submitted vector the queues must complete.
    pub(crate) const fn queues(&self) -> [u64; 3] {
        self.queues
    }

    pub(crate) fn queues_done(&self, completed: &[u64; 3]) -> bool {
        self.queues.iter().zip(completed).all(|(want, done)| done >= want)
    }

    pub(crate) const fn with_min_recording(self, floor: u64) -> Self {
        let recording = if self.recording < floor { floor } else { self.recording };
        Self { recording, queues: self.queues }
    }
}

/// What a call let go, to drop outside the lock ([`release`], [`let_go`]).
#[must_use = "what was given back must be dropped outside the epoch's lock (`release`)"]
pub(crate) struct Reaped<T> {
    pub(crate) ready: Vec<T>,
}

/// What of some lists is not done ([`ReclaimEpoch::open_of`]), by serial.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Open {
    /// The card has it.
    pub(crate) running: Option<u64>,
    /// It is recorded, or waits, or will never be sent.
    pub(crate) unsent: Option<u64>,
}

/// What waits in an epoch, split by what it still waits for, and the oldest live list that may be holding it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Backlog {
    /// Waiting for a list: not yet past the frontier.
    pub(crate) listed: usize,
    /// Past the lists, waiting for the queues only.
    pub(crate) queued: usize,
    pub(crate) oldest: Option<OldestLive>,
}

impl Backlog {
    pub(crate) const fn waiting(&self) -> usize {
        self.listed + self.queued
    }
}

/// The oldest live list of an epoch: lists wait on wall-clock time, not on serial velocity, which is thousands a second.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OldestLive {
    pub(crate) serial: u64,
    /// Serials given since it was made live.
    pub(crate) span: u64,
    pub(crate) since: Instant,
}

impl OldestLive {
    pub(crate) fn age(&self) -> Duration {
        self.age_at(Instant::now())
    }

    pub(crate) fn age_at(&self, now: Instant) -> Duration {
        now.saturating_duration_since(self.since)
    }
}

/// The state of an epoch, for the report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EpochReport {
    pub(crate) waiting: usize,
    pub(crate) live: usize,
    pub(crate) oldest: Option<u64>,
    pub(crate) serial: u64,
    /// What waits, per kind of its epoch ([`Reclaimed::kind`] for [`HOST`]); they add up to `waiting`.
    pub(crate) kinds: [usize; KINDS],
}

impl EpochReport {
    /// [`ReclaimEpoch::frontier`] when the report was taken.
    pub(crate) const fn frontier(&self) -> u64 {
        match self.oldest {
            Some(oldest) => oldest,
            None => self.serial + 1,
        }
    }
}

/// How many kinds an epoch counts what waits by ([`EpochReport::kinds`]).
pub(crate) const KINDS: usize = 7;

/// Recording serials and the queues' completed vector, and what waits for them; its lock is a leaf: it takes no other lock, calls no backend, runs no caller code and drops no `T` (what it gives back is dropped after it: [`Reaped`]).
pub(crate) struct ReclaimEpoch<T> {
    inner: Mutex<Inner<T>>,
    /// The slot of [`EpochReport::kinds`] an item counts in, below [`KINDS`].
    kind: fn(&T) -> usize,
}

/// A serial that is live: since when, and by how many recordings ([`ReclaimEpoch::share`]).
struct LiveSerial {
    since: Instant,
    holders: usize,
    /// The holders a host submission took, and the last of those submissions.
    sent: usize,
    submission: u64,
    /// A question about unsent lists met it ([`ReclaimEpoch::open_of`]).
    met_unsent: bool,
}

struct Inner<T> {
    /// The last recording serial given (0: none yet).
    serial: u64,
    live: BTreeMap<u64, LiveSerial>,
    /// The highest completed vector told ([`ReclaimEpoch::reap`]).
    completed: [u64; 3],
    /// Waiting for lists, in the order of their recording stamps.
    listed: VecDeque<(EpochTicket, T)>,
    /// Past the lists, waiting for the queues only.
    queued: Vec<(EpochTicket, T)>,
    /// What waits in `listed` and `queued`, per kind.
    kinds: [usize; KINDS],
}

impl<T> Inner<T> {
    fn frontier(&self) -> u64 {
        self.live.first_key_value().map_or(self.serial + 1, |(&first, _)| first)
    }

    fn backlog(&self) -> Backlog {
        let oldest = self.live.first_key_value().map(|(&serial, live)| OldestLive { serial, span: self.serial - serial, since: live.since });
        Backlog { listed: self.listed.len(), queued: self.queued.len(), oldest }
    }

    /// Queues `items`, counted per kind in `kinds`, behind `ticket`; a later stamp only waits longer, so `listed` stays in stamp order when tickets race.
    fn push(&mut self, ticket: EpochTicket, items: Vec<T>, kinds: [usize; KINDS]) {
        let floor = self.listed.back().map_or(0, |(back, _)| back.recording);
        let ticket = ticket.with_min_recording(floor);
        self.listed.extend(items.into_iter().map(|item| (ticket, item)));
        for (have, add) in self.kinds.iter_mut().zip(kinds) {
            *have += add;
        }
    }

    fn done(&mut self, kind: fn(&T) -> usize, queues_moved: bool) -> Reaped<T> {
        let frontier = self.frontier();
        let mut ready = Vec::new();
        if queues_moved && !self.queued.is_empty() {
            let completed = self.completed;
            for (_, item) in self.queued.extract_if(.., |(ticket, _)| ticket.queues_done(&completed)) {
                ready.push(item);
            }
        }
        while self.listed.front().is_some_and(|(ticket, _)| ticket.recording < frontier) {
            let Some((ticket, item)) = self.listed.pop_front() else { break };
            if ticket.queues_done(&self.completed) { ready.push(item) } else { self.queued.push((ticket, item)) }
        }
        for item in &ready {
            self.kinds[kind(item)] -= 1;
        }
        Reaped { ready }
    }
}

impl<T> Default for ReclaimEpoch<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// Every item in the first slot of [`EpochReport::kinds`].
const fn one_kind<T>(_: &T) -> usize {
    0
}

#[allow(dead_code)]
impl<T> ReclaimEpoch<T> {
    pub(crate) const fn new() -> Self {
        Self::with_kinds(one_kind::<T>)
    }

    /// An epoch that counts what waits by `kind` (below [`KINDS`]) in [`EpochReport::kinds`].
    pub(crate) const fn with_kinds(kind: fn(&T) -> usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                serial: 0,
                live: BTreeMap::new(),
                completed: [0; 3],
                listed: VecDeque::new(),
                queued: Vec::new(),
                kinds: [0; KINDS],
            }),
            kind,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner<T>> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `items` collected, and counted per kind, before the lock is taken.
    fn counted(&self, items: impl IntoIterator<Item = T>) -> (Vec<T>, [usize; KINDS]) {
        let items: Vec<T> = items.into_iter().collect();
        let mut kinds = [0; KINDS];
        for item in &items {
            kinds[(self.kind)(item)] += 1;
        }
        (items, kinds)
    }

    /// A new recording serial, live until [`Self::end`]: what retires from now on waits for it.
    pub(crate) fn begin(&self) -> u64 {
        self.begin_at(Instant::now())
    }

    fn begin_at(&self, now: Instant) -> u64 {
        let mut inner = self.lock();
        inner.serial += 1;
        let serial = inner.serial;
        inner.live.insert(serial, LiveSerial { since: now, holders: 1, sent: 0, submission: 0, met_unsent: false });
        serial
    }

    /// One more recording holds `serial`, which then needs one more [`Self::end`]; false if it is not live.
    pub(crate) fn share(&self, serial: u64) -> bool {
        self.lock().live.get_mut(&serial).map(|live| live.holders += 1).is_some()
    }

    /// A holder of `serial` lets go; after its last it is live no more, and what waited only for it is given back.
    pub(crate) fn end(&self, serial: u64) -> Reaped<T> {
        self.end_of(serial, false)
    }

    /// [`Self::end`] of a holder that a submission took, or not (`sent`).
    pub(crate) fn end_of(&self, serial: u64, sent: bool) -> Reaped<T> {
        let mut inner = self.lock();
        if let Some(live) = inner.live.get_mut(&serial) {
            live.sent -= usize::from(sent);
            live.holders -= 1;
            if live.holders == 0 {
                inner.live.remove(&serial);
            }
        }
        inner.done(self.kind, false)
    }

    /// A ticket for an object no list can find from now on, after the batches of `submitted`.
    pub(crate) fn ticket(&self, submitted: [u64; 3]) -> EpochTicket {
        EpochTicket { recording: self.lock().serial, queues: submitted }
    }

    /// Every serial below it has ended and none begins again: the oldest live serial, else the next to be given; it never goes down, so a stale copy stays a safe bound.
    pub(crate) fn frontier(&self) -> u64 {
        self.lock().frontier()
    }

    /// Which of `serials` are not done, with `finished` the last submission the card has completed: one it still has, else one that is not sent (all of it). Looks from the last on and stops at the first the card has; those done leave `serials`. With `mark`, [`Self::sent`] says of those not sent whether they were after all.
    pub(crate) fn open_of(&self, serials: &mut Vec<u64>, finished: u64, mark: bool) -> Open {
        let mut inner = self.lock();
        let mut open = Open::default();
        for i in (0..serials.len()).rev() {
            let serial = serials[i];
            match inner.live.get_mut(&serial) {
                Some(live) if live.submission > finished => return Open { running: Some(serial), ..open },
                Some(live) if live.sent < live.holders => {
                    live.met_unsent |= mark;
                    open.unsent = Some(serial);
                }
                _ => {
                    serials.swap_remove(i);
                }
            }
        }
        open
    }

    /// As [`Self::open_of`] for every list up to `serial`, the oldest of each kind: none, and the card is done with all of them, whoever holds them still.
    pub(crate) fn open_up_to(&self, serial: u64, finished: u64) -> Open {
        let inner = self.lock();
        let mut open = Open::default();
        for (&serial, live) in inner.live.range(..=serial) {
            if live.submission > finished {
                open.running.get_or_insert(serial);
            } else if live.sent < live.holders {
                open.unsent.get_or_insert(serial);
            }
        }
        open
    }

    /// Host submission `submission` takes one recording of `serial`. Whether [`Self::open_of`] met it unsent before (said once).
    pub(crate) fn sent(&self, serial: u64, submission: u64) -> bool {
        self.lock().live.get_mut(&serial).is_some_and(|live| {
            live.sent += 1;
            live.submission = live.submission.max(submission);
            std::mem::take(&mut live.met_unsent)
        })
    }

    /// Whether `serial` is currently present in the live set.
    pub(crate) fn is_live(&self, serial: u64) -> bool {
        self.lock().live.contains_key(&serial)
    }

    /// How many of the serials up to `serial` are live.
    pub(crate) fn live_up_to(&self, serial: u64) -> usize {
        self.lock().live.range(..=serial).count()
    }

    /// What waits (listed and queued apart) and the oldest live list, as the lock sees them now.
    pub(crate) fn backlog(&self) -> Backlog {
        self.lock().backlog()
    }

    pub(crate) fn retire(&self, ticket: EpochTicket, item: T) -> Reaped<T> {
        self.retire_all(ticket, std::iter::once(item))
    }

    /// [`Self::retire`] of each of `items` under one lock, taken after `items` is collected.
    pub(crate) fn retire_all(&self, ticket: EpochTicket, items: impl IntoIterator<Item = T>) -> Reaped<T> {
        let (items, kinds) = self.counted(items);
        let mut inner = self.lock();
        inner.push(ticket, items, kinds);
        inner.done(self.kind, false)
    }

    /// [`Self::retire_all`] with the ticket taken under the same lock: `items`, which no list can find from now on, wait for the lists live now and the batches of `submitted`; given back at once if nothing holds them.
    pub(crate) fn retire_now(&self, submitted: [u64; 3], items: impl IntoIterator<Item = T>) -> Reaped<T> {
        let (items, kinds) = self.counted(items);
        let mut inner = self.lock();
        let ticket = EpochTicket { recording: inner.serial, queues: submitted };
        inner.push(ticket, items, kinds);
        inner.done(self.kind, false)
    }

    /// The queues reached `completed` (a slot never goes back): what waited for them is given back.
    pub(crate) fn reap(&self, completed: [u64; 3]) -> Reaped<T> {
        let mut inner = self.lock();
        let mut moved = false;
        for (have, now) in inner.completed.iter_mut().zip(completed) {
            if now > *have {
                *have = now;
                moved = true;
            }
        }
        inner.done(self.kind, moved)
    }

    /// The highest completed vector told.
    pub(crate) fn completed(&self) -> [u64; 3] {
        self.lock().completed
    }

    pub(crate) fn report(&self) -> EpochReport {
        let inner = self.lock();
        EpochReport {
            waiting: inner.listed.len() + inner.queued.len(),
            live: inner.live.len(),
            oldest: inner.live.first_key_value().map(|(&serial, _)| serial),
            serial: inner.serial,
            kinds: inner.kinds,
        }
    }
}

/// An owner whose Drop is its release.
pub(crate) type Retired = Box<dyn Send>;

/// What the host-wide epoch holds; dropping one is its release, after the epoch's lock and in [`in_release_order`] ([`release`]).
pub(crate) enum Reclaimed {
    /// Staged views and sets, slot owners and heap releases, placed textures, title slabs, staging ops.
    Boxed(#[allow(dead_code)] Retired),
    /// A host object with no `Send` bound (`crate::host::retire`).
    Object(#[allow(dead_code)] crate::host::Unsent),
    Pipeline(PipelineId),
    AccelStruct(AccelStructHandle),
    Buffer(BufferId),
    Image(ImageId),
    Heap(HeapId),
}

impl Reclaimed {
    pub(crate) fn boxed(item: impl Send + 'static) -> Self {
        Self::Boxed(Box::new(item))
    }

    /// Its slot in [`EpochReport::kinds`] and its place in [`in_release_order`]: heaps last, after what is placed in them.
    pub(crate) const fn kind(&self) -> usize {
        match self {
            Self::Boxed(_) => 0,
            Self::Object(_) => 1,
            Self::Pipeline(_) => 2,
            Self::AccelStruct(_) => 3,
            Self::Buffer(_) => 4,
            Self::Image(_) => 5,
            Self::Heap(_) => 6,
        }
    }
}

impl Drop for Reclaimed {
    fn drop(&mut self) {
        let Some(backend) = crate::backend::backend() else { return };
        match *self {
            Self::Boxed(_) | Self::Object(_) => {}
            Self::Pipeline(id) => backend.destroy_pipeline(id),
            Self::AccelStruct(handle) => backend.destroy_accel_struct(handle),
            Self::Buffer(id) => backend.destroy_buffer(id),
            Self::Image(id) => backend.destroy_image(id),
            Self::Heap(id) => backend.destroy_heap(id),
        }
    }
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(
    size_of::<(EpochTicket, Reclaimed)>() == 56,
    "a waiting item of the host-wide epoch grew"
);

/// The host-wide epoch: the lists live on the host, the queues' batches, and everything retired behind them.
pub(crate) static HOST: ReclaimEpoch<Reclaimed> = ReclaimEpoch::with_kinds(Reclaimed::kind);

/// `ready` in the order it is released: by [`Reclaimed::kind`], so heaps go after what is placed in them.
pub(crate) fn in_release_order(mut ready: Vec<Reclaimed>) -> Vec<Reclaimed> {
    ready.sort_by_key(Reclaimed::kind);
    ready
}

/// Batches above this size offload their drop to the CCD1-pinned background drop worker.
pub(crate) const BG_DROP_THRESHOLD: usize = 64;

struct DropQueue<T> {
    queue: VecDeque<Vec<T>>,
    shutting_down: bool,
    spawned: bool,
    worker_done: bool,
    worker_id: Option<std::thread::ThreadId>,
    handle: Option<std::thread::JoinHandle<()>>,
}

struct DropWorkerInner<T: Send + 'static> {
    pending: AtomicUsize,
    state: Mutex<DropQueue<T>>,
    wake: Condvar,
    drained: Condvar,
}

/// Single-thread FIFO background drop worker pinned to the background CCD, with strict shutdown admission-close, drain, and join semantics.
struct DropWorker<T: Send + 'static> {
    threshold: usize,
    inner: Arc<DropWorkerInner<T>>,
}

impl<T: Send + 'static> DropWorker<T> {
    fn new(threshold: usize) -> Self {
        Self {
            threshold,
            inner: Arc::new(DropWorkerInner {
                pending: AtomicUsize::new(0),
                state: Mutex::new(DropQueue {
                    queue: VecDeque::new(),
                    shutting_down: false,
                    spawned: false,
                    worker_done: true,
                    worker_id: None,
                    handle: None,
                }),
                wake: Condvar::new(),
                drained: Condvar::new(),
            }),
        }
    }

    fn release(&self, items: Vec<T>, must_follow_bg: bool) {
        if items.is_empty() {
            return;
        }
        if items.len() <= self.threshold
            && (!must_follow_bg || self.inner.pending.load(Ordering::Acquire) == 0)
        {
            drop(items);
            return;
        }
        let me = std::thread::current().id();
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.shutting_down {
            if st.worker_id != Some(me) {
                while !st.worker_done {
                    st = self.inner.drained.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            }
            drop(st);
            drop(items);
            return;
        }
        if items.len() <= self.threshold && self.inner.pending.load(Ordering::Acquire) == 0 {
            drop(st);
            drop(items);
            return;
        }
        if !st.spawned {
            let inner = Arc::clone(&self.inner);
            match std::thread::Builder::new()
                .name("vesuvite-reclaim-drop".to_owned())
                .spawn(move || Self::worker_loop(inner))
            {
                Ok(handle) => {
                    st.spawned = true;
                    st.worker_done = false;
                    st.handle = Some(handle);
                }
                Err(e) => {
                    tracing::warn!(error = %e, "reclaim: background drop thread spawn failed; dropping synchronously");
                    drop(st);
                    drop(items);
                    return;
                }
            }
        }
        self.inner.pending.fetch_add(1, Ordering::Release);
        st.queue.push_back(items);
        self.inner.wake.notify_one();
    }

    fn worker_loop(inner: Arc<DropWorkerInner<T>>) {
        let _ = crate::ccd::pin_worker_thread_to_background_ccd();
        let me = std::thread::current().id();
        let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.worker_id = Some(me);
        loop {
            if let Some(batch) = st.queue.pop_front() {
                drop(st);
                drop(batch);
                st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
                inner.pending.fetch_sub(1, Ordering::AcqRel);
                continue;
            }
            if st.shutting_down {
                st.worker_done = true;
                inner.drained.notify_all();
                break;
            }
            st = inner.wake.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Closes admission so late releases drop synchronously on the caller thread, drains all remaining queued items, and joins the worker thread before returning.
    fn shutdown(&self) {
        let me = std::thread::current().id();
        let handle = {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            st.shutting_down = true;
            if !st.spawned {
                st.worker_done = true;
                self.inner.drained.notify_all();
                return;
            }
            self.inner.wake.notify_all();
            if let Some(handle) = st.handle.take() {
                Some(handle)
            } else {
                if st.worker_id != Some(me) {
                    while !st.worker_done {
                        st = self.inner.drained.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                }
                None
            }
        };
        if let Some(handle) = handle {
            if handle.thread().id() != me {
                let _ = handle.join();
            } else {
                loop {
                    let next = {
                        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                        match st.queue.pop_front() {
                            Some(batch) => Some(batch),
                            None => {
                                st.worker_done = true;
                                self.inner.drained.notify_all();
                                None
                            }
                        }
                    };
                    let Some(batch) = next else { break };
                    drop(batch);
                    self.inner.pending.fetch_sub(1, Ordering::AcqRel);
                }
            }
        }
    }
}

static HOST_DROP_WORKER: OnceLock<DropWorker<Reclaimed>> = OnceLock::new();

fn host_drop_worker() -> &'static DropWorker<Reclaimed> {
    HOST_DROP_WORKER.get_or_init(|| DropWorker::new(BG_DROP_THRESHOLD))
}

/// Closes the background drop worker, drains all queued releases in child-before-heap order, and joins its thread strictly before backend teardown.
pub(crate) fn shutdown_drop_worker() {
    host_drop_worker().shutdown();
}

/// Releases what [`HOST`] gave back, outside its lock, in [`in_release_order`]; large bursts (> 64 items) or heaps following active background drops offload to the CCD1-pinned background drop worker.
pub(crate) fn release(ready: Vec<Reclaimed>) {
    if ready.is_empty() {
        return;
    }
    let ordered = in_release_order(ready);
    let has_heap = matches!(ordered.last(), Some(Reclaimed::Heap(_)));
    if let Some(worker) = HOST_DROP_WORKER.get() {
        worker.release(ordered, has_heap);
    } else if ordered.len() > BG_DROP_THRESHOLD {
        host_drop_worker().release(ordered, has_heap);
    } else {
        drop(ordered);
    }
}

/// A list live longer than this holds back all memory let go since: some list is made or reset and never closed or sent.
const LIVE_TOO_LONG: Duration = Duration::from_secs(5);

/// Whether `backlog` waits behind a list that has been live too long at `now`: that list.
fn live_too_long(backlog: &Backlog, now: Instant) -> Option<OldestLive> {
    backlog.oldest.filter(|oldest| oldest.age_at(now) > LIVE_TOO_LONG)
}

/// Says when the oldest live list of `backlog` has been live too long: each such list once.
pub(crate) fn watch_oldest(backlog: &Backlog) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let Some(oldest) = live_too_long(backlog, Instant::now()) else { return };
    if SAID.swap(oldest.serial, Ordering::Relaxed) == oldest.serial {
        return;
    }
    tracing::warn!(
        serial = oldest.serial,
        lists_since = oldest.span,
        age_s = oldest.age().as_secs(),
        waiting = backlog.waiting(),
        "command lists: a list has been live for over 5 s and holds back all memory let go since (made or reset, never closed or sent)"
    );
}

/// A recording's place among [`HOST`]'s live serials: its serial while it is live, 0 otherwise, and whether a submission took it.
#[derive(Default)]
pub(crate) struct Live(u64, bool);

impl Live {
    /// Its serial, given now if it is not live.
    pub(crate) fn begin(&mut self) -> u64 {
        if self.0 == 0 {
            self.0 = HOST.begin();
        }
        self.0
    }

    /// Holds the serial of `first` as well, whose recording goes on here, instead of one of its own. False if `first` is not live: then it has a new one, too late for what was let go before.
    #[must_use = "a recording that goes on from one not live is a fault to report"]
    pub(crate) fn adopt(&mut self, first: &Self) -> bool {
        let shared = first.0 != 0 && HOST.share(first.0);
        let next = if shared { first.0 } else { HOST.begin() };
        self.end();
        self.0 = next;
        shared
    }

    /// Its serial, 0 if it is not live.
    pub(crate) fn serial(&self) -> u64 {
        self.0
    }

    /// Host submission `submission` takes the recording, once. Whether a question about unsent lists met it before ([`ReclaimEpoch::open_of`]).
    pub(crate) fn sent(&mut self, submission: u64) -> bool {
        self.0 != 0 && !std::mem::replace(&mut self.1, true) && HOST.sent(self.0, submission)
    }

    /// It is live no more: what waited only for it is released.
    pub(crate) fn end(&mut self) {
        let (serial, sent) = (std::mem::take(&mut self.0), std::mem::take(&mut self.1));
        if serial == 0 {
            return;
        }
        release(HOST.end_of(serial, sent).ready);
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.end();
    }
}

/// From this many at once the given back are released by the reaper ([`let_go`]).
const REAPED_FROM: usize = 32;

/// Drops what was given back: a burst (a sweep's, #889: 65,537 at once) on the reaper, not on the recording thread.
pub(crate) fn let_go<T: Send + 'static>(ready: Vec<T>) {
    if ready.len() >= REAPED_FROM {
        crate::host::reap_now(0, ready);
    } else {
        drop(ready);
    }
}

#[cfg(test)]
mod bg_drop_tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn inner_done_compacts_queued_in_place_without_reallocating() {
        let epoch = ReclaimEpoch::<u32>::new();
        for i in 1..=200u32 {
            let q = if i % 2 == 0 { [1, 0, 0] } else { [2, 0, 0] };
            assert!(epoch.retire(epoch.ticket(q), i).ready.is_empty());
        }
        let (ptr_before, cap_before) = {
            let inner = epoch.lock();
            assert_eq!(inner.queued.len(), 200);
            (inner.queued.as_ptr(), inner.queued.capacity())
        };
        let first = epoch.reap([1, 0, 0]).ready;
        assert_eq!(first.len(), 100);
        assert_eq!(first[0], 2);
        assert_eq!(first[99], 200);
        {
            let inner = epoch.lock();
            assert_eq!(inner.queued.len(), 100);
            assert_eq!(inner.queued.as_ptr(), ptr_before, "queued vec must not reallocate during Inner::done");
            assert_eq!(inner.queued.capacity(), cap_before);
        }
        let second = epoch.reap([2, 0, 0]).ready;
        assert_eq!(second.len(), 100);
        assert_eq!(second[0], 1);
        assert_eq!(second[99], 199);
        assert_eq!(epoch.report().waiting, 0);
    }

    #[test]
    fn drop_worker_offloads_above_threshold_preserves_order_and_closes_on_shutdown() {
        struct DropRecorder {
            id: usize,
            log: Arc<Mutex<Vec<(usize, std::thread::ThreadId)>>>,
            gate: Option<(Arc<std::sync::Barrier>, Arc<std::sync::Barrier>)>,
        }
        impl Drop for DropRecorder {
            fn drop(&mut self) {
                if let Some((entered, proceed)) = &self.gate {
                    entered.wait();
                    proceed.wait();
                }
                self.log.lock().unwrap_or_else(|e| e.into_inner()).push((self.id, std::thread::current().id()));
            }
        }

        let caller = std::thread::current().id();
        let worker = Arc::new(DropWorker::<DropRecorder>::new(BG_DROP_THRESHOLD));
        let log = Arc::new(Mutex::new(Vec::new()));

        let small: Vec<_> = (0..10)
            .map(|id| DropRecorder { id, log: Arc::clone(&log), gate: None })
            .collect();
        worker.release(small, false);
        {
            let entries = log.lock().unwrap();
            assert_eq!(entries.len(), 10);
            assert!(entries.iter().all(|&(_, tid)| tid == caller), "small batch drops synchronously on caller");
        }
        log.lock().unwrap().clear();

        let entered = Arc::new(std::sync::Barrier::new(2));
        let proceed = Arc::new(std::sync::Barrier::new(2));
        let mut large: Vec<_> = (0..(BG_DROP_THRESHOLD + 5))
            .map(|i| DropRecorder {
                id: 100 + i,
                log: Arc::clone(&log),
                gate: (i == 0).then(|| (Arc::clone(&entered), Arc::clone(&proceed))),
            })
            .collect();
        worker.release(std::mem::take(&mut large), false);

        entered.wait();
        let heap_batch = vec![DropRecorder { id: 9_999, log: Arc::clone(&log), gate: None }];
        worker.release(heap_batch, true);

        let w_shut = Arc::clone(&worker);
        let shutdown_done = Arc::new(AtomicBool::new(false));
        let sd_flag = Arc::clone(&shutdown_done);
        let shut_thread = std::thread::spawn(move || {
            w_shut.shutdown();
            sd_flag.store(true, Ordering::Release);
        });
        std::thread::sleep(std::time::Duration::from_millis(10));
        assert!(!shutdown_done.load(Ordering::Acquire), "shutdown waits for queued batches to drain and worker to join");

        let w_late = Arc::clone(&worker);
        let log_late = Arc::clone(&log);
        let late_thread = std::thread::spawn(move || {
            let late_items: Vec<_> = (0..(BG_DROP_THRESHOLD + 10))
                .map(|i| DropRecorder { id: 20_000 + i, log: Arc::clone(&log_late), gate: None })
                .collect();
            w_late.release(late_items, true);
        });
        let late_tid = late_thread.thread().id();

        proceed.wait();
        shut_thread.join().expect("shutdown join");
        late_thread.join().expect("late release join");
        assert!(shutdown_done.load(Ordering::Acquire));

        let entries = log.lock().unwrap();
        let child_pos = entries.iter().position(|&(id, _)| id == 100 + BG_DROP_THRESHOLD + 4).expect("last child dropped");
        let heap_pos = entries.iter().position(|&(id, _)| id == 9_999).expect("heap dropped");
        let late_pos = entries.iter().position(|&(id, _)| id == 20_000).expect("late release dropped");
        assert_ne!(entries[child_pos].1, caller, "large batch offloaded to background worker thread");
        assert!(child_pos < heap_pos, "all earlier children drop strictly before dependent heap batch");
        assert!(heap_pos < late_pos, "late release waits for worker drain before dropping");
        assert_eq!(entries[late_pos].1, late_tid, "post-close late release drops synchronously on caller thread");

        let post_log = Arc::new(Mutex::new(Vec::new()));
        let post_items: Vec<_> = (0..(BG_DROP_THRESHOLD + 20))
            .map(|i| DropRecorder { id: i, log: Arc::clone(&post_log), gate: None })
            .collect();
        worker.release(post_items, true);
        let post_entries = post_log.lock().unwrap();
        assert_eq!(post_entries.len(), BG_DROP_THRESHOLD + 20);
        assert!(post_entries.iter().all(|&(_, tid)| tid == caller), "after shutdown, even >64 batch drops synchronously on caller");
    }
}

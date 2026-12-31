//! What announcements queue, by the thread that announces: each thread has a lane, its own upload memory and its own list of copies behind its own lock, so recording threads never wait for each other.
//!
//! **The order.** Every copy takes the next place in one count before its bytes are read, and the send sorts by place. So of two copies of the same bytes the later one holds the later bytes: a thread that announces after another thread's write saw that write's announcement end, and its own place is behind it.
//!
//! **A send** takes all lanes' locks together, so it has every copy whose place is before one it takes: a copy still being read is waited for, and none before it is left for the next send. An announcement holds its lane's lock for one piece of at most [`PIECE_MOST`] bytes.
//!
//! **Upload memory** is made with no lock held (`crate::staging`): the lane says what it wants, and the announcement goes on from that piece.

use std::sync::atomic::AtomicUsize;

use arc_swap::ArcSwapOption;

use super::direct::{Copied, Direct};
use super::lines::Written;
use super::*;

/// Threads past this many share lanes: they may wait for each other, and nothing else changes.
const LANES: usize = 64;
/// Bytes of a lane's upload arenas: each thread that announces keeps one, and a frame's copies are 0.2 MB once the frame heaps and the transient pages take none.
pub(super) const ARENA: u64 = 256 << 10;
/// A longer range is queued in pieces, so that no lock is held for long.
pub(super) const PIECE_MOST: usize = 256 << 10;

/// A copy queued: `len` bytes from `offset` of upload buffer `buffer` (cut from arena `arena` of its lane, `crate::staging::Piece`), to offset `at` of the card buffer.
pub(crate) struct Queued {
    pub(crate) buffer: HostBuffer,
    pub(crate) offset: u64,
    pub(crate) arena: Option<usize>,
    pub(crate) at: u64,
    pub(crate) len: u64,
    /// Its place among all copies ever queued.
    pub(crate) place: u64,
}

/// A lane's counts since the last line.
#[derive(Clone, Copy, Default)]
pub(super) struct Counts {
    /// By [`Event`]: copies queued, their bytes.
    pub(super) events: [[u64; 2]; EVENTS],
    /// Announcements that met the card's own memory, and those bytes; announcements before the card buffer was made, and theirs.
    pub(super) refused: [u64; 2],
    pub(super) dropped: [u64; 2],
    /// Nanoseconds in the lane, reading and queueing; waits for its lock, and their nanoseconds.
    pub(super) busy_ns: u64,
    pub(super) waits: u64,
    pub(super) wait_ns: u64,
    /// By [`Event`]: ranges written into the card's memory with no copy ([`Direct`]), their bytes; and the nanoseconds of it.
    pub(super) direct: [[u64; 2]; EVENTS],
    pub(super) direct_ns: u64,
    /// Copies of memory that takes direct writes: behind a copy still on its way, and while lists of its last use were on the card.
    pub(super) behind: u64,
    pub(super) in_use: u64,
    /// And of memory whose bytes changed at every look ([`super::lines`]).
    pub(super) changing: u64,
}

impl Counts {
    pub(super) fn add(&mut self, other: &Counts) {
        for (sum, n) in self.events.iter_mut().flatten().zip(other.events.iter().flatten()) {
            *sum += n;
        }
        for (sum, n) in self.direct.iter_mut().flatten().zip(other.direct.iter().flatten()) {
            *sum += n;
        }
        for i in 0..2 {
            self.refused[i] += other.refused[i];
            self.dropped[i] += other.dropped[i];
        }
        self.busy_ns += other.busy_ns;
        self.waits += other.waits;
        self.wait_ns += other.wait_ns;
        self.direct_ns += other.direct_ns;
        self.behind += other.behind;
        self.in_use += other.in_use;
        self.changing += other.changing;
    }
}

struct Lane {
    queued: Vec<Queued>,
    staging: Staging,
    counts: Counts,
}

/// On cache lines of its own.
#[repr(align(128))]
struct Padded(Mutex<Lane>, Straight);

/// A lane's direct writes since the last line, which take no lock.
struct Straight {
    events: [[AtomicU64; 2]; EVENTS],
    ns: AtomicU64,
}

impl Padded {
    fn lock(&self) -> MutexGuard<'_, Lane> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The lock, with what it was waited for counted.
    fn timed(&self) -> MutexGuard<'_, Lane> {
        match self.0.try_lock() {
            Ok(lane) => lane,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => {
                let waiting = Instant::now();
                let mut lane = self.lock();
                lane.counts.waits += 1;
                lane.counts.wait_ns += waiting.elapsed().as_nanos() as u64;
                lane
            }
        }
    }
}

/// Every lane, and what announcements ask with no lock.
pub(super) struct Lanes {
    lanes: [Padded; LANES],
    place: AtomicU64,
    /// Whether copies may be queued (asked at every submission).
    queued: AtomicBool,
    /// The heap's title range `[start, end)` once its card buffer is made, 0 before: set once, with every lane's lock held.
    range: [AtomicU64; 2],
    /// The ranges the card alone writes, sorted and apart ([`cards_own`]).
    own: ArcSwapOption<Vec<(usize, usize)>>,
    /// Which bytes are written with no copy.
    pub(super) direct: Direct,
}

/// The check's side of an announcement: its records, and whether the announcement counts as the title's.
pub(super) struct Checked<'a> {
    pub(super) checks: &'a mut Checks,
    pub(super) record: bool,
}

impl Lane {
    /// Title bytes `[from, to)` of the heap from `start` into upload memory, and their copy queued. `made`: upload memory made for this range's [`Want`] with the lock let go, taken first; what of it is not used stays there, to be dropped with the lock let go. `Err`: upload memory is to be made, and nothing was taken or queued. `Ok(false)`: title memory could not be read there, nothing was queued.
    fn put(
        &mut self,
        places: &AtomicU64,
        direct: &Direct,
        (start, from, to): (usize, usize, usize),
        made: &mut Option<Made>,
        checked: Option<&mut Checked<'_>>,
        io: &impl TitleIo,
    ) -> Result<bool, Want> {
        let len = to - from;
        let Piece { buffer, offset, data, arena } = self.staging.cut_from(len as u64, made)?;
        direct.copying(from, to);
        // Ahead of the read: bytes read after a place was taken are no older than those of any place before it.
        let place = places.fetch_add(1, Ordering::AcqRel);
        let read = match checked.and_then(|c| c.checks.model.as_mut()) {
            // Taken into the model, then into the upload memory (write-combined: not read back).
            Some(model) => {
                let beside = &mut model[from - start..to - start];
                let read = io.read(from, beside.as_mut_ptr(), len);
                if read {
                    // SAFETY: `data` is mapped upload memory of `len` bytes, apart from the model.
                    unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), data, len) };
                }
                read
            }
            None => io.read(from, data, len),
        };
        if !read {
            direct.not_copied(from, to);
            self.staging.taken(arena, 0);
            return Ok(false);
        }
        // The bytes leave this core's write-combining buffers ahead of the send that takes them: letting the lock go is a locked instruction, which drains them.
        self.queued.push(Queued { buffer, offset, arena, at: (from - start) as u64, len: len as u64, place });
        Ok(true)
    }
}

impl Lanes {
    pub(super) const fn new() -> Lanes {
        Lanes {
            lanes: [const { Padded(Mutex::new(Lane { queued: Vec::new(), staging: Staging::of_arenas("upload memory of the fed graphics heap", uploads_made, ARENA), counts: Counts { events: [[0; 2]; EVENTS], refused: [0; 2], dropped: [0; 2], busy_ns: 0, waits: 0, wait_ns: 0, direct: [[0; 2]; EVENTS], direct_ns: 0, behind: 0, in_use: 0, changing: 0 } }), Straight { events: [const { [const { AtomicU64::new(0) }; 2] }; EVENTS], ns: AtomicU64::new(0) }) }; LANES],
            place: AtomicU64::new(0),
            queued: AtomicBool::new(false),
            range: [const { AtomicU64::new(0) }; 2],
            own: ArcSwapOption::const_empty(),
            direct: Direct::new(),
        }
    }

    /// The heap's title range `[start, end)`, once its card buffer is made.
    pub(super) fn range(&self) -> Option<(usize, usize)> {
        let end = self.range[1].load(Ordering::Acquire) as usize;
        (end != 0).then(|| (self.range[0].load(Ordering::Acquire) as usize, end))
    }

    pub(super) fn set_own(&self, ranges: Vec<(usize, usize)>) {
        self.own.store(Some(Arc::new(ranges)));
    }

    pub(super) fn own(&self) -> Arc<Vec<(usize, usize)>> {
        self.own.load_full().unwrap_or_default()
    }

    /// Whether copies may wait for a submission.
    pub(super) fn has_queued(&self) -> bool {
        self.queued.load(Ordering::Acquire)
    }

    fn note_queued(&self) {
        if !self.queued.load(Ordering::Relaxed) {
            self.queued.store(true, Ordering::Release);
        }
    }

    /// `[address, address + len)` is announced by the thread of lane `lane`: each piece of it in the heap and outside the card's own ranges is read and queued. With a check, its lock is held by the caller, so announcements are recorded in the order of their places.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn announce<S: PieceSink>(&self, lane: usize, address: usize, len: usize, event: Event, mut checked: Option<Checked<'_>>, sink: &mut S, io: &impl TitleIo) {
        let lane = &self.lanes[lane % LANES];
        let end = address.saturating_add(len);
        let range = self.range().or_else(|| {
            // A first fill under way holds every lane: before it, its reads are still to come and hold these bytes.
            let mut lane = lane.timed();
            let range = self.range();
            if range.is_none() {
                lane.counts.dropped[0] += 1;
                lane.counts.dropped[1] += len as u64;
            }
            range
        });
        let Some((start, stop)) = range else {
            sink.failed(address, end);
            return;
        };
        let own = self.own.load();
        let own = own.as_ref().map_or(&[][..], |own| own.as_slice());
        let (mut at, to) = (address.max(start), end.min(stop));
        let (mut made, mut refused) = (None, 0);
        // Copies of a piece are queued up to here, and the rest found no upload memory yet.
        let mut queued_to = 0;
        while let Some((a, b)) = next_outside(at, to, own) {
            let b = b.min(a + PIECE_MOST);
            refused += a - at;
            at = a;
            #[cfg(feature = "diagnostics")]
            let rewrite = checked.as_ref().and_then(|c| lag_before(c.checks, start, a, b));
            let direct = self.direct.may(a, b, event, io).and_then(|card| {
                let began = Instant::now();
                let written = self.write((start, a, b), card, event, checked.as_mut(), io);
                let counts = &lane.1;
                if written == Written::Settled {
                    counts.events[event as usize][0].fetch_add(1, Ordering::Relaxed);
                    counts.events[event as usize][1].fetch_add((b - a) as u64, Ordering::Relaxed);
                }
                counts.ns.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
                match written {
                    Written::Settled => Ok(true),
                    Written::Unread => Ok(false),
                    Written::Changing => Err(Copied::Changing),
                }
            });
            let queued = direct.as_ref().err().copied();
            let put = match direct {
                Ok(written) => Ok(written),
                Err(why) => {
                    // Held until its copies are queued: a submission then takes them ahead of its lists, or says what is the card's before the look.
                    let piece = self.direct.piece(io, (a, b), event);
                    let whole = [(a, b)];
                    let runs = piece.as_ref().map_or(&whole[..], |piece| &piece.runs);
                    let mut lane = lane.timed();
                    let began = Instant::now();
                    let mut put = Ok(true);
                    for &(from, to) in runs {
                        let from = from.max(queued_to);
                        if from >= to {
                            continue;
                        }
                        put = match &piece {
                            Some(piece) => lane.put(&self.place, &self.direct, (start, from, to), &mut made, checked.as_mut(), &piece.io(io)),
                            None => lane.put(&self.place, &self.direct, (start, from, to), &mut made, checked.as_mut(), io),
                        };
                        if !matches!(put, Ok(true)) {
                            break;
                        }
                        queued_to = to;
                        self.note_queued();
                        lane.counts.events[event as usize][0] += 1;
                        lane.counts.events[event as usize][1] += (to - from) as u64;
                        lane.counts.behind += u64::from(why == Copied::Behind);
                        lane.counts.in_use += u64::from(why == Copied::InUse);
                        lane.counts.changing += u64::from(why == Copied::Changing);
                    }
                    match &piece {
                        Some(piece) if matches!(put, Ok(true)) => piece.queued(),
                        // Title memory could not be read in the middle: what was read is kept and never goes up.
                        Some(_) if matches!(put, Ok(false)) => self.direct.unknown(a, b),
                        Some(_) => {}
                        None => self.direct.unknown(a, b),
                    }
                    lane.counts.busy_ns += began.elapsed().as_nanos() as u64;
                    put
                }
            };
            if put.is_ok() {
                self.direct.announced(a, b, event, io);
                history::announced(a, b, event, queued);
                if matches!(put, Ok(true)) && matches!(event, Event::WriteBack | Event::WriteBackAll | Event::Flip) && self.direct.is_filled(a, b) {
                    on_card::written_back(a, b);
                }
            }
            match put {
                Ok(true) => {
                    sink.succeeded(a, b);
                    if let Some(c) = &mut checked {
                        c.checks.announced(start, a, b, event, c.record);
                        #[cfg(feature = "diagnostics")]
                        lag_after(c.checks, start, a, b, event, rewrite);
                    }
                }
                Ok(false) => {
                    sink.failed(a, b);
                    io.unreadable((b - a) as u64);
                }
                Err(want) => {
                    drop(made.take());
                    made = io.make(want);
                    if made.is_none() {
                        sink.failed(a, to);
                        io.no_upload_memory((to - a) as u64);
                        break;
                    }
                    continue;
                }
            }
            at = b;
        }
        if next_outside(at, to, own).is_none() {
            refused += to.saturating_sub(at);
        }
        if refused != 0 {
            let mut lane = lane.timed();
            lane.counts.refused[0] += 1;
            lane.counts.refused[1] += refused as u64;
        }
    }

    /// Title bytes `[from, to)` of the heap from `start` into the card's memory at `card`: a page its context released is written by nobody else, and all of it goes up; a write-back's range may be, and of the job's the card's own lines stay down ([`super::lines`]).
    fn write(&self, (start, from, to): (usize, usize, usize), card: *mut u8, event: Event, checked: Option<&mut Checked<'_>>, io: &impl TitleIo) -> Written {
        let len = to - from;
        let written = if event == Event::TransientRelease {
            let read = io.read(from, card, len);
            direct::drained();
            if read { Written::Settled } else { Written::Unread }
        } else {
            self.direct.store(io, (from, to), card, event == Event::WriteBackAll)
        };
        // With the check announcements come one after another, and this is the last one's.
        if let Some(model) = checked.and_then(|c| c.checks.model.as_mut())
            && written == Written::Settled
            && !io.read(from, model[from - start..to - start].as_mut_ptr(), len)
        {
            return Written::Unread;
        }
        written
    }

    /// The whole heap `[start, end)` is queued as one copy, and announcements are the heap's from then on; every announcement is either before it, and its bytes in it, or behind it. `publish` runs before the range is set, with every lane held. False with nothing changed if it could not be read or found no upload memory, or was filled before.
    /// `card`: where the CPU has the card's bytes of the heap, for direct writes from the next announcement on.
    pub(super) fn fill(&self, (start, end): (usize, usize), card: Option<usize>, checks: &Mutex<Checks>, io: &impl TitleIo, publish: impl FnOnce()) -> bool {
        let mut made = None;
        loop {
            let mut checks = checks.lock().unwrap_or_else(PoisonError::into_inner);
            let mut lanes = self.all();
            if self.range().is_some() {
                return false;
            }
            checks.begin(start, end);
            let put = lanes[0].put(&self.place, &self.direct, (start, start, end), &mut made, Some(&mut Checked { checks: &mut checks, record: false }), io);
            match put {
                Ok(true) => {
                    self.note_queued();
                    checks.filled(start, end);
                    if let Some(card) = card {
                        self.direct.open((start, end), card, io.readers());
                    }
                    publish();
                    self.range[0].store(start as u64, Ordering::Release);
                    self.range[1].store(end as u64, Ordering::Release);
                    return true;
                }
                Ok(false) => {
                    checks.model = None;
                    drop(lanes);
                    drop(checks);
                    io.unreadable((end - start) as u64);
                    return false;
                }
                Err(want) => {
                    checks.model = None;
                    drop(lanes);
                    drop(checks);
                    drop(made.take());
                    made = io.make(want);
                    if made.is_none() {
                        io.no_upload_memory((end - start) as u64);
                        return false;
                    }
                }
            }
        }
    }

    /// Every lane's lock, in order: a thread holds one lane at most, and none while it asks for another.
    fn all(&self) -> Vec<MutexGuard<'_, Lane>> {
        self.lanes.iter().map(Padded::lock).collect()
    }

    /// The copies queued, in the order of their places, taken by submission `number`, whose end frees their upload memory.
    pub(super) fn take(&self, number: u64) -> Vec<Queued> {
        // Ahead of the locks: an announcement after them says it again.
        self.queued.store(false, Ordering::Release);
        let mut lanes = self.all();
        let start = self.range().map_or(0, |(start, _)| start);
        let mut out = Vec::with_capacity(lanes.iter().map(|l| l.queued.len()).sum());
        for lane in &mut lanes {
            let Lane { queued, staging, .. } = &mut **lane;
            for q in queued.iter() {
                staging.taken(q.arena, number);
                let from = start + q.at as usize;
                self.direct.taken(from, from + q.len as usize, number);
                history::taken(from, from + q.len as usize, number);
            }
            out.append(queued);
        }
        drop(lanes);
        // Runs already in order: a merge.
        out.sort_by_key(|q| q.place);
        out
    }

    /// Idle upload arenas of the lanes no announcement is in.
    pub(super) fn trim(&self, finished: u64, now: u64) -> Vec<HostBuffer> {
        let free = self.lanes.iter().filter_map(|lane| match lane.0.try_lock() {
            Ok(lane) => Some(lane),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        });
        free.flat_map(|mut lane| lane.staging.trim(finished, now)).collect()
    }

    /// Every lane's counts since the last call, summed, and the lanes that queued any.
    pub(super) fn counts(&self) -> (Counts, usize) {
        let (mut sum, mut lanes) = (Counts::default(), 0);
        for lane in &self.lanes {
            let mut counts = std::mem::take(&mut lane.lock().counts);
            for (sum, n) in counts.direct.iter_mut().flatten().zip(lane.1.events.iter().flatten()) {
                *sum = n.swap(0, Ordering::Relaxed);
            }
            counts.direct_ns = lane.1.ns.swap(0, Ordering::Relaxed);
            lanes += usize::from(counts.events.iter().chain(&counts.direct).any(|e| e[0] != 0));
            sum.add(&counts);
        }
        (sum, lanes)
    }

    /// The parts of `[from, to)` queued copies go into, sorted and apart.
    pub(super) fn waiting_in(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let start = self.range().map_or(0, |(start, _)| start);
        let mut waiting: Vec<(usize, usize)> = Vec::new();
        for lane in self.all() {
            let ranges = lane.queued.iter().map(|q| (start + q.at as usize, start + (q.at + q.len) as usize));
            waiting.extend(ranges.filter(|r| r.0 < to && from < r.1).map(|r| (r.0.max(from), r.1.min(to))));
        }
        on_card::joined(waiting)
    }

    /// Pieces cut and not taken, over all lanes.
    #[cfg(test)]
    pub(super) fn waiting(&self) -> u32 {
        self.all().iter().map(|l| l.staging.waiting()).sum()
    }
}

/// This thread's lane.
pub(super) fn mine() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static MINE: usize = NEXT.fetch_add(1, Ordering::Relaxed);
    }
    // A thread at its end has no lane of its own any more.
    MINE.try_with(|lane| *lane).unwrap_or(0)
}

//! Announced bytes written into the card's memory where the title's order allows it, with no copy: the CPU has the heap mapped (`GraphicsHeap::cpu`), so a write there is the write the console's CPU makes into memory the card reads.
//!
//! **Which bytes.** A write-back into the frame heap buffer the title fills now ([`Direct::turned`]), and a transient page as its context releases it. All else goes up as a copy in the order of the lists.
//!
//! **Why no list reads them torn.** The title's tick waits for its render thread, flips, fills the buffers it flipped to and lets the render thread record the frame that reads them (0x1423cf6a0). The render thread ends a frame with a wait for the card to finish the frame before (0x142474740). So at a flip the card may still have the frame just recorded, which reads the buffers filled until now, and none before it, and a ring of two has room for that. That wait is the title's; the check here is ours, on what the card has done: every list recorded before the last flip ([`Readers`]), or before a page was announced last, must have left the card. If one has not, the buffer's writes go up as copies until its next turn, a page's this once: counted as a fault, said with how many lists had not ended.
//!
//! **Copies and direct writes of the same bytes** keep the order of the announcements: a write goes direct only where no copy is on its way, by 64 KiB, and a copy says so ahead of its reads ([`Direct::copying`]), so one queued after the look holds bytes no older.
//!
//! **Two direct writes of the same bytes** come where one thread writes back a range others still write in and write back themselves: the title's write-back job, and flushes while lists are recorded. Each looks at title memory again behind its store, and of the job's what is the card's stays down ([`super::lines`]).
//!
//! **Which reads the check knows.** It goes by which lists existed, not by what they read. A heap of three buffers (2 and 3) has room for a frame that reads its own buffer and the one before: both frames were recorded before the last flip but one. In the heap of two (1) a list that reads the buffer before its own is recorded after that flip, and the check does not see it: such a root view is counted (`late_frame_heap_views`), one through a table is not.

use std::sync::atomic::{AtomicU8, AtomicU32, fence};

use arc_swap::ArcSwapOption;
use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

use super::lines::{Lines, Piece, Written};
use super::*;

/// The heap's bytes one entry of [`Direct`]'s tables stands for. The title's transient pages are two.
const GRANULE: usize = 64 << 10;

static BUFFER_IN_USE: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.heapfeed", "frame_buffer_in_use").what("frame heap buffers the title filled again while lists of their last use had not left the card: their writes went up as copies for that frame (lists that existed, not lists that read it: black frames count, whose lists read none)");
static PAGE_IN_USE: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.heapfeed", "transient_page_in_use").what("transient pages released again while lists of their last use had not left the card: their bytes went up as copies (lists that existed, not lists that read it: black frames count, whose lists read none)");

/// The lists that may read a range now: those live, and the submissions begun.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Readers {
    pub(super) recording: u64,
    pub(super) submission: u64,
}

/// The lists, and what the card has done of them ([`Title`]; tests stand in their own).
pub(super) trait Card {
    /// The lists live now. A list is live from its first record until the card has finished it, so these are all that can read; the submissions are for what the layer itself sends along.
    fn readers(&self) -> Readers;
    /// Every recording below it has left the card, or was never sent.
    fn frontier(&self) -> u64;
    /// Every submission up to it has left the card.
    fn finished(&self) -> u64;

    fn left(&self, readers: Readers) -> bool {
        readers.submission <= self.finished() && readers.recording < self.frontier()
    }
}

impl Card for Title {
    fn readers(&self) -> Readers {
        Readers { recording: crate::reclaim::HOST.ticket([0; 3]).recording(), submission: crate::host::started() }
    }
    fn left(&self, readers: Readers) -> bool {
        if readers.submission <= self.finished() && readers.recording < self.frontier() {
            return true;
        }
        // A submission counts as finished once it is reaped, and a list as gone once nothing holds it: both may come after the card is done.
        // With a check it was reaped ahead of the check's lock, which is held here.
        if !super::checking() {
            crate::host::reap_completed();
        }
        readers.submission <= self.finished() && crate::reclaim::HOST.open_up_to(readers.recording, self.finished()) == crate::reclaim::Open::default()
    }
    fn frontier(&self) -> u64 {
        crate::reclaim::HOST.frontier()
    }
    fn finished(&self) -> u64 {
        crate::host::finished()
    }
}

/// A buffer of one of the title's frame heaps, as its flip leaves them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameBuffer {
    pub heap: usize,
    pub from: usize,
    pub to: usize,
    /// The title fills it until the next flip.
    pub filled: bool,
}

/// How the writes into the buffer the title fills go.
const ASK: u8 = 0;
const WRITE: u8 = 1;
const COPY: u8 = 2;

/// A buffer the title fills, from one flip to the next.
struct Turn {
    buffer: FrameBuffer,
    /// The lists that may read what it held before.
    readers: Readers,
    /// [`ASK`] until its first write.
    mode: AtomicU8,
}

/// Per granule of the heap.
struct Granule {
    /// Copies into it that no submission has yet, and the last submission that had one.
    queued: AtomicU32,
    copied: AtomicU64,
    /// The lists that may read the transient page here ([`Readers`]).
    recording: AtomicU64,
    submission: AtomicU64,
    /// The page was announced and not released since: a release of it finds lists of the same use.
    held: AtomicBool,
}

struct Tables {
    /// The heap's first title byte, and where the CPU has the card's.
    start: usize,
    card: usize,
    granules: Box<[Granule]>,
    /// What went up last, by line.
    lines: Lines,
}

/// The heap for direct writes; nothing of it is asked before [`Direct::open`].
pub(super) struct Direct {
    tables: OnceLock<Tables>,
    /// The buffers the title fills now.
    turns: ArcSwapOption<Vec<Turn>>,
    /// The lists there were at the last flip.
    flipped: Mutex<Option<Readers>>,
    /// The buffer `[.0, .1)` of a ring of two that was filled before this turn: a list recorded now that reads it would read it while it is filled again, and the check cannot see that.
    late: [AtomicU64; 2],
}

static LATE_VIEWS: FaultCounter =
    FaultCounter::new(FaultKind::Count, "gpu.heapfeed", "late_frame_heap_views").what("root views of a frame heap's ring of two into the buffer filled before the last flip: the title may fill it again while the card reads it, as on the console");

/// A program's root view at `address` lies in it ([`Direct::is_late`]).
#[cold]
pub(super) fn late_view(address: u64, name: String) {
    let hits = LATE_VIEWS.hit();
    if should_warn_pow2(hits) {
        tracing::warn!(address = format_args!("{address:#x}"), program = name, hits, "the fed graphics heap: a root view into last frame's buffer of a ring of two (said at each count that doubles)");
    }
}

/// Why a range's bytes go up as a copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Copied {
    /// They always do: no memory of a turn, or an event with no wait of the title's behind it.
    Always,
    /// A copy into the same 64 KiB is still on its way.
    Behind,
    /// Lists of the memory's last use have not left the card.
    InUse,
    /// Another thread changed the bytes at every look.
    Changing,
}

impl Direct {
    pub(super) const fn new() -> Direct {
        Direct { tables: OnceLock::new(), turns: ArcSwapOption::const_empty(), flipped: Mutex::new(None), late: [const { AtomicU64::new(0) }; 2] }
    }

    /// The heap `[start, end)` is mapped at `card`; its first fill is queued, and lists of now may read any of it.
    pub(super) fn open(&self, (start, end): (usize, usize), card: usize, readers: Readers) {
        let granule = || Granule { queued: AtomicU32::new(1), copied: AtomicU64::new(0), recording: AtomicU64::new(readers.recording), submission: AtomicU64::new(readers.submission), held: AtomicBool::new(false) };
        let granules = (0..(end - start).div_ceil(GRANULE)).map(|_| granule()).collect();
        let _ = self.tables.set(Tables { start, card, granules, lines: Lines::new(start, end - start) });
    }

    /// The title's frame heaps flipped, with `readers` the lists there are: `buffers` are theirs now. One the title fills from this flip on was read, at the latest, by a list recorded before the flip before: those recorded since read what was filled since.
    pub(super) fn turned(&self, buffers: &[FrameBuffer], readers: Readers) {
        if let Some(tables) = self.tables.get() {
            tables.lines.turned();
        }
        // At the first one nothing is known of the lists before.
        let readers = self.flipped.lock().unwrap_or_else(PoisonError::into_inner).replace(readers).unwrap_or(readers);
        let late = buffers.iter().find(|b| !b.filled && buffers.iter().filter(|other| other.heap == b.heap).count() == 2);
        self.late[0].store(late.map_or(0, |b| b.from as u64), Ordering::Relaxed);
        self.late[1].store(late.map_or(0, |b| b.to as u64), Ordering::Relaxed);
        let before = self.turns.load();
        let was_filled = |b: &FrameBuffer| before.as_ref().is_some_and(|turns| turns.iter().any(|t| (t.buffer.from, t.buffer.to) == (b.from, b.to)));
        let turns = buffers.iter().filter(|b| b.filled && b.from < b.to).map(|&buffer| {
            // One that is filled again at once has no wait of the title's behind it.
            let mode = if was_filled(&buffer) { COPY } else { ASK };
            Turn { buffer, readers, mode: AtomicU8::new(mode) }
        });
        self.turns.store(Some(Arc::new(turns.collect())));
    }

    /// Title bytes `[from, to)`, which may go straight ([`Self::may`]), into the card's memory at `at`; `whole`: the title's job writes back a whole heap, and what of it is the card's stays down ([`Lines::whole`]).
    pub(super) fn store(&self, io: &impl TitleIo, (from, to): (usize, usize), at: *mut u8, whole: bool) -> Written {
        let Some(tables) = self.tables.get() else { return Written::Changing };
        if whole { tables.lines.whole(io, (from, to), at) } else { tables.lines.straight(io, (from, to), at) }
    }

    /// What of the write-back `[from, to)` into a buffer the title fills now goes up as copies; `None`: all of it, and nothing is kept.
    pub(super) fn piece(&self, io: &impl TitleIo, (from, to): (usize, usize), event: Event) -> Option<Piece<'_>> {
        let lines = self.lines().filter(|_| matches!(event, Event::WriteBackAll | Event::WriteBack | Event::Flip) && self.is_filled(from, to))?;
        if event == Event::WriteBackAll { lines.piece(io, (from, to)) } else { lines.part((from, to)) }
    }

    /// What of the heap goes up, by line; none before it is open.
    pub(super) fn lines(&self) -> Option<&Lines> {
        self.tables.get().map(|tables| &tables.lines)
    }

    /// Whether `at` lies in the buffer of a ring of two that was filled before this turn.
    #[inline]
    pub(super) fn is_late(&self, at: usize) -> bool {
        self.late[0].load(Ordering::Relaxed) <= at as u64 && (at as u64) < self.late[1].load(Ordering::Relaxed)
    }

    /// Whether `[from, to)` lies in a buffer the title fills now.
    pub(super) fn is_filled(&self, from: usize, to: usize) -> bool {
        self.turns.load().as_ref().is_some_and(|turns| turns.iter().any(|t| t.buffer.from <= from && to <= t.buffer.to))
    }

    /// Whether the title's bytes `[from, to)`, announced as `event`, may be written into the card's memory now; where, if so.
    pub(super) fn may(&self, from: usize, to: usize, event: Event, card: &impl Card) -> Result<*mut u8, Copied> {
        let Some(tables) = self.tables.get() else { return Err(Copied::Always) };
        match event {
            Event::WriteBack | Event::WriteBackAll | Event::Flip => self.turn(from, to, tables, card)?,
            Event::TransientRelease => tables.page(from, to, card)?,
            _ => return Err(Copied::Always),
        }
        Ok((tables.card + (from - tables.start)) as *mut u8)
    }

    fn turn(&self, from: usize, to: usize, tables: &Tables, card: &impl Card) -> Result<(), Copied> {
        let turns = self.turns.load();
        let turn = turns.as_ref().and_then(|turns| turns.iter().find(|t| t.buffer.from <= from && to <= t.buffer.to)).ok_or(Copied::Always)?;
        let mode = match turn.mode.load(Ordering::Acquire) {
            ASK => {
                let covered = card.left(turn.readers);
                let mode = if covered { WRITE } else { COPY };
                // Threads that ask together keep the first answer.
                match turn.mode.compare_exchange(ASK, mode, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) if !covered => {
                        in_use(&BUFFER_IN_USE, turn.readers, format_args!("frame heap {}, buffer {:#x}+{:#x}", turn.buffer.heap, turn.buffer.from, turn.buffer.to - turn.buffer.from));
                        COPY
                    }
                    Ok(_) => mode,
                    Err(first) => first,
                }
            }
            mode => mode,
        };
        if mode != WRITE {
            return Err(Copied::InUse);
        }
        tables.behind(from, to, card)
    }

    /// A copy into `[from, to)` is about to read its bytes; its lane is held, as a send's ([`Self::taken`]) is. A write that begins after this does not go direct, and what one before this stored in title memory is in the copy.
    pub(super) fn copying(&self, from: usize, to: usize) {
        for granule in self.over(from, to) {
            granule.queued.fetch_add(1, Ordering::SeqCst);
        }
        // With the one in `Tables::behind`: this copy is seen there, or its reads see what was stored ahead of the look.
        fence(Ordering::SeqCst);
    }

    /// A copy into `[from, to)` is queued that was not read through a [`Piece`].
    pub(super) fn unknown(&self, from: usize, to: usize) {
        if let Some(tables) = self.tables.get() {
            tables.lines.unknown(from, to);
        }
    }

    /// The copy into `[from, to)` could not be read, so there is none.
    pub(super) fn not_copied(&self, from: usize, to: usize) {
        for granule in self.over(from, to) {
            granule.queued.fetch_sub(1, Ordering::Release);
        }
    }

    /// The copy into `[from, to)` goes with `submission`.
    pub(super) fn taken(&self, from: usize, to: usize, submission: u64) {
        for granule in self.over(from, to) {
            // In this order: whoever finds none queued finds the submission.
            granule.copied.fetch_max(submission, Ordering::AcqRel);
            granule.queued.fetch_sub(1, Ordering::Release);
        }
    }

    fn over(&self, from: usize, to: usize) -> &[Granule] {
        self.tables.get().map_or(&[], |tables| tables.over(from, to))
    }

    /// `[from, to)` was announced as `event`: what of it is a transient page is read by lists of now at the latest.
    pub(super) fn announced(&self, from: usize, to: usize, event: Event, card: &impl Card) {
        if !matches!(event, Event::TransientRelease | Event::TransientKick | Event::TransientRetired) {
            return;
        }
        let Some(tables) = self.tables.get() else { return };
        let readers = card.readers();
        for granule in tables.over(from, to) {
            granule.recording.fetch_max(readers.recording, Ordering::AcqRel);
            granule.submission.fetch_max(readers.submission, Ordering::AcqRel);
            granule.held.store(event != Event::TransientRelease, Ordering::Release);
        }
    }
}

impl Tables {
    fn over(&self, from: usize, to: usize) -> &[Granule] {
        let (first, last) = ((from - self.start) / GRANULE, (to - self.start).div_ceil(GRANULE));
        &self.granules[first..last.min(self.granules.len())]
    }

    /// Whether every copy into `[from, to)` has been made.
    fn behind(&self, from: usize, to: usize, card: &impl Card) -> Result<(), Copied> {
        fence(Ordering::SeqCst);
        let made = |g: &Granule| g.queued.load(Ordering::Acquire) == 0 && g.copied.load(Ordering::Acquire) <= card.finished();
        if self.over(from, to).iter().all(made) { Ok(()) } else { Err(Copied::Behind) }
    }

    fn page(&self, from: usize, to: usize, card: &impl Card) -> Result<(), Copied> {
        let granules = self.over(from, to);
        if granules.iter().any(|g| g.held.load(Ordering::Acquire)) {
            return Err(Copied::Always);
        }
        let last = |of: fn(&Granule) -> &AtomicU64| granules.iter().map(|g| of(g).load(Ordering::Acquire)).max().unwrap_or(0);
        let readers = Readers { recording: last(|g| &g.recording), submission: last(|g| &g.submission) };
        if !card.left(readers) {
            in_use(&PAGE_IN_USE, readers, format_args!("transient page {from:#x}+{:#x}", to - from));
            return Err(Copied::InUse);
        }
        self.behind(from, to, card)
    }
}

/// `what` was written while `readers` had not all left the card: counted, and said at each count that doubles.
fn in_use(counter: &'static FaultCounter, readers: Readers, what: std::fmt::Arguments<'_>) {
    let hits = counter.hit();
    if should_warn_pow2(hits) {
        let open = crate::reclaim::HOST.open_up_to(readers.recording, crate::host::finished());
        tracing::warn!(
            unfinished_lists = crate::reclaim::HOST.live_up_to(readers.recording),
            on_the_card = ?open.running,
            not_sent = ?open.unsent,
            unfinished_submissions = readers.submission.saturating_sub(crate::host::finished()),
            last_list = readers.recording,
            done_below = crate::reclaim::HOST.frontier(),
            last_submission = readers.submission,
            done = crate::host::finished(),
            begun = crate::host::started(),
            hits,
            "the fed graphics heap: {what} is written again before the card is done with its last use; the bytes go up as copies, behind the lists (lists that existed, not lists that read it) (said at each count that doubles)"
        );
    }
}

/// The bytes just written into the card's memory are there, ahead of any submission made from now on.
pub(super) fn drained() {
    // The mapping is write-combined: what this core still holds back goes now.
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a fence, on every processor of this kind.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
}

/// As [`drained`], and no read of this core comes before the bytes are there: what a store fence does not say.
pub(super) fn stored_ahead_of_reads() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a fence, on every processor of this kind.
    unsafe {
        std::arch::x86_64::_mm_mfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    fence(Ordering::SeqCst);
}

//! What of a write-back into the frame heap buffer the title fills now goes up, where the card writes there too.
//!
//! The title writes back with `clwb` (0x144e4b670): a line the CPU has not changed sends nothing. Its job writes back all of a frame heap that way (0x142678250), and in it lie blocks that only the card writes, over whatever an earlier turn left in title memory. Here title memory does not say which lines were changed. So:
//! - **A write-back of a part** ([`Lines::straight`]) goes up whole: the title has just stored those bytes. What of it falls on words the card has from a list of this turn is a fault, counted ([`OVER_CARD`]): the title may not have changed them.
//! - **The job's write-back of a whole heap** ([`Lines::whole`], [`Event::WriteBackAll`]) keeps the bytes it sent last. A word of 4 bytes that a list of this turn was declared to write, and that has those bytes still, does not go up. Every other word does, the same as before or not.
//!
//! **From when a word is the card's** ([`Lines::stamp`]): from the submission of the list that writes it, not from its recording. Until the list runs, title memory is what it is to find there: the title may have stored the very bytes that went up last, over what the card made of them since, as it does with counters that a program adds to. A list keeps what it was declared to write until then.
//!
//! **No write of the job's comes behind such a list.** It holds [`Lines::image`] from its look at the stamps until its bytes are on the card, and a submission stamps under the same lock, before it takes the feed's copies and before its queue call.
//!
//! The small write-backs are thousands a frame, side by side in memory and from many threads. They take no lock but where the job has written before ([`BESIDE`]), and look nothing up but the lines' two numbers.
//!
//! **What goes up as copies** follows the same rules ([`Piece`]). **A line is not known** where another copy went, a write of the layer's own among them, where a write had a part of it alone, and after copies that never reached the card ([`Lines::forget`]). It goes up.
//!
//! **Two threads that write back the same bytes:** the first may have read its bytes before the other stored newer ones, and be the last on the card. So each looks at title memory again once its bytes are on the card, and stores them again if they are others: whoever stores last has seen the newest.

use std::cell::RefCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};
use std::time::Instant;

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

use super::declared::{Declared, touched};
use super::turns::Turns;
use super::direct::Card;
use super::{Made, TitleIo, Want};

pub(super) const LINE: usize = 64;
/// What a write stores and looks at again at a time, and how often before it goes up as a copy.
pub(super) const CHUNK: usize = 4 << 10;
const LOOKS: usize = 8;
/// A declared write of more says only where a view with no size begins.
pub(super) const DECLARED_MOST: usize = 16 << 20;

static OVER_CARD: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.heapfeed", "write_back_over_card").what("write-backs over words the card has from a list of the same turn: where the title had not changed them, they went over the card's bytes");

static UNKNOWN_OVER_CARD: FaultCounter =
    FaultCounter::new(FaultKind::Count, "gpu.heapfeed", "unknown_over_card").what("pieces of the title's write-back of a whole frame heap that went over words the card has from a list of the same turn, as what went up there last was not known");

/// Bytes since the last line of the log.
#[derive(Default)]
struct Seen {
    /// Did not go up: the job's, unchanged, and the card writes them in this turn.
    left: AtomicU64,
    /// Went up with the job although the card had them: the title had changed them; or what went up last was not known.
    changed: AtomicU64,
    not_known: AtomicU64,
    /// Went up with a write-back of a part.
    over: AtomicU64,
    /// Declared writes with no size.
    unsized_writes: AtomicU64,
    /// What the title's threads waited for the image, and submissions did.
    title_waited: Waited,
    submit_waited: Waited,
}

/// Nanoseconds waited, together and at the most.
#[derive(Default)]
struct Waited([AtomicU64; 2]);

impl Waited {
    fn add(&self, ns: u64) {
        self.0[0].fetch_add(ns, Relaxed);
        self.0[1].fetch_max(ns, Relaxed);
    }

    /// Microseconds a frame, and at the most.
    fn take(&self, frames: f64) -> [f64; 2] {
        let [sum, most] = self.0.each_ref().map(|n| n.swap(0, Relaxed) as f64 / 1e3);
        [sum / frames, most]
    }
}

/// What came of a write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Written {
    /// The card has title memory's bytes, no older than when the write began, but for the lines above.
    Settled,
    /// Title memory could not be read there; the card has what was read before that.
    Unread,
    /// They changed at every look: they are to go up as a copy.
    Changing,
}

pub(super) struct Lines {
    start: usize,
    len: usize,
    /// The heap's bytes as the job sent them last. Touched where it writes alone.
    image: Mutex<Image>,
    /// By line: [`KNOWN`] and its kin.
    known: Box<[AtomicU32]>,
    /// By line, [`Lines::stamp`]: the last turn with a list that writes it, and above that a bit for each word it writes.
    card: Box<[AtomicU64]>,
    /// By [`CHUNK`], for the small write-backs, whose lines' own numbers lie in memory no core has at hand.
    chunks: Box<[Chunk]>,
    turn: AtomicU32,
    /// What lists write, from their recording on.
    declared: Declared,
    /// And what those write that were sent, in the order they run.
    gone: Declared,
    /// Of both.
    turns: Turns,
    seen: Seen,
}

struct Chunk {
    /// The last turn a word of it was stamped.
    card: AtomicU32,
    /// Whether a line of it is not [`APART`].
    beside: AtomicBool,
}

struct Image(*mut u8, usize);

// SAFETY: memory of this value's own.
unsafe impl Send for Image {}

impl Image {
    fn layout(len: usize) -> std::alloc::Layout {
        std::alloc::Layout::from_size_align(len.next_multiple_of(CHUNK), CHUNK).expect("a heap's size")
    }

    /// Zeros, taken from the system as they are touched.
    fn new(len: usize) -> Image {
        // SAFETY: a size that is not 0.
        let at = unsafe { std::alloc::alloc_zeroed(Self::layout(len)) };
        assert!(!at.is_null(), "no memory for the frame heaps' lines");
        // SAFETY: memory of this value's own.
        if !unsafe { crate::os::advise_no_hugepage(at.cast(), Self::layout(len).size()) } {
            tracing::warn!("the fed graphics heap: the memory of its lines may be taken in huge pages");
        }
        Image(at, len)
    }

    fn at(&mut self, from: usize, len: usize) -> &mut [u8] {
        assert!(from + len <= self.1);
        // SAFETY: inside the memory, which `self` alone names.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(from), len) }
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: made with this layout in `new`.
        unsafe { std::alloc::dealloc(self.0, Self::layout(self.1)) };
    }
}

/// `n` atomics of 0, taken from the system as they are touched.
pub(super) fn zeroes<T: Zero>(n: usize) -> Box<[T]> {
    let memory = Box::<[T]>::new_zeroed_slice(n);
    // SAFETY: zero is a value of the type.
    unsafe { memory.assume_init() }
}

/// # Safety
/// Bytes of 0 are a value of the type.
pub(super) unsafe trait Zero {}
// SAFETY: an integer.
unsafe impl Zero for AtomicU32 {}
// SAFETY: an integer.
unsafe impl Zero for AtomicU64 {}

pub(super) const WORD: usize = 4;
/// Where a line's words begin in its stamp, above the turn.
pub(super) const WORDS_AT: u32 = 32;

/// The words of a line that `stamp` says are the card's in `turn`, a bit each.
pub(super) fn words_of(stamp: u64, turn: u32) -> u16 {
    if stamp as u32 == turn { (stamp >> WORDS_AT) as u16 } else { 0 }
}

/// Where the bytes of a write go, a chunk at a time.
trait Store {
    /// Stores what goes up of `bytes`, which are title memory's at `at`, into the card's memory at `card`.
    fn store(&mut self, at: usize, bytes: &[u8], card: *mut u8);
    /// `bytes` were title memory's still once they were there.
    fn stored(&mut self, at: usize, bytes: &[u8]);
}

/// The copy that is fastest into write-combined memory.
fn put(bytes: &[u8], card: *mut u8) {
    crate::safecopy::copy_known(bytes.as_ptr(), card, bytes.len());
}

/// [`Lines::known`]: the job never wrote the line; it holds what [`Lines::image`] has; the job wrote it once, and what it holds now is not known.
const APART: u32 = 0;
const KNOWN: u32 = 1;
const BESIDE: u32 = 2;

/// All of it, kept in the image if the job writes there too.
struct All<'a>(Option<&'a Lines>);

impl Store for All<'_> {
    fn store(&mut self, _: usize, bytes: &[u8], card: *mut u8) {
        put(bytes, card);
    }
    fn stored(&mut self, at: usize, bytes: &[u8]) {
        if let Some(lines) = self.0 {
            lines.keep(&mut lines.image(&lines.seen.title_waited), at, bytes);
        }
    }
}

/// What the job writes back, looked at chunk by chunk.
struct Job<'a> {
    lines: &'a Lines,
    image: &'a mut Image,
    turn: u32,
    /// The runs of the last chunk that went up, by place in it, and the bytes of [`Seen::left`], [`Seen::changed`] and [`Seen::not_known`].
    runs: Vec<(usize, usize)>,
    left: u64,
    changed: u64,
    not_known: u64,
    /// The chunk it stored last and looks at again, and what of it went up then: that goes up again, whatever title memory has now.
    chunk: usize,
    went: Vec<(usize, usize)>,
}

impl Store for Job<'_> {
    fn store(&mut self, at: usize, bytes: &[u8], card: *mut u8) {
        if self.chunk == at {
            std::mem::swap(&mut self.runs, &mut self.went);
        } else {
            self.went.clear();
        }
        self.chunk = at;
        self.look(at, bytes);
        self.runs.iter().for_each(|&(a, b)| put(&bytes[a..b], card.wrapping_add(a)));
    }

    fn stored(&mut self, at: usize, bytes: &[u8]) {
        self.lines.count([self.left, self.changed, self.not_known]);
        for &(a, b) in &self.runs {
            self.lines.keep(self.image, at + a, &bytes[a..b]);
        }
        self.chunk = 0;
    }
}

impl Job<'_> {
    /// What of `bytes`, title memory's at `at` and inside one chunk, goes up: [`Self::runs`].
    fn look(&mut self, at: usize, bytes: &[u8]) {
        let Self { lines, image, turn, runs, left, changed, not_known, went, .. } = self;
        (*left, *changed, *not_known) = (0, 0, 0);
        runs.clear();
        // A write ends where a chunk does.
        if lines.chunks[lines.chunks(at, at + bytes.len())].iter().all(|chunk| chunk.card.load(Relaxed) != *turn) {
            return runs.push((0, bytes.len()));
        }
        let sent = image.at(at - lines.start, bytes.len());
        let mut up = |(a, b): (usize, usize)| match runs.last_mut() {
            Some(run) if run.1 == a => run.1 = b,
            _ => runs.push((a, b)),
        };
        for line in lines.lines(at, at + bytes.len()) {
            let from = lines.start + line * LINE;
            // Of the line, or of a part of it, what lies in `bytes`.
            let within = |a: usize, b: usize| ((from + a).max(at) - at, (from + b).max(at).min(at + bytes.len()) - at);
            let words = words_of(lines.card[line].load(Relaxed), *turn);
            if words == 0 {
                up(within(0, LINE));
                continue;
            }
            let known = lines.known[line].load(Relaxed) == KNOWN;
            for word in 0..LINE / WORD {
                let (a, b) = within(word * WORD, (word + 1) * WORD);
                if a == b {
                    continue;
                }
                if words >> word & 1 != 0 {
                    if known && bytes[a..b] == sent[a..b] && !went.iter().any(|run| run.0 < b && a < run.1) {
                        *left += (b - a) as u64;
                        continue;
                    }
                    *(if known { &mut *changed } else { &mut *not_known }) += (b - a) as u64;
                }
                up((a, b));
            }
        }
    }
}

/// A write-back that goes up as copies: what of it does. While this lives no submission says what is the card's and no other write-back of what the job writes goes up, so the copies are to be queued by then, with bytes read through [`Self::io`].
pub(super) struct Piece<'a> {
    lines: &'a Lines,
    pub(super) runs: Vec<(usize, usize)>,
    image: RefCell<MutexGuard<'a, Image>>,
    /// As [`Lines::count`] takes them.
    seen: [u64; 3],
}

impl<'a> Piece<'a> {
    /// All of it is queued.
    pub(super) fn queued(&self) {
        self.lines.count(self.seen);
    }

    /// Title memory, whose bytes are kept as they are read for a copy: they are what goes up last.
    pub(super) fn io<'b, Io>(&'b self, io: &'b Io) -> Kept<'b, 'a, Io> {
        Kept { piece: self, io }
    }
}

pub(super) struct Kept<'a, 'p, Io> {
    piece: &'a Piece<'p>,
    io: &'a Io,
}

impl<Io: Card> Card for Kept<'_, '_, Io> {
    fn readers(&self) -> super::direct::Readers {
        self.io.readers()
    }
    fn frontier(&self) -> u64 {
        self.io.frontier()
    }
    fn finished(&self) -> u64 {
        self.io.finished()
    }
    fn left(&self, readers: super::direct::Readers) -> bool {
        self.io.left(readers)
    }
}

impl<Io: TitleIo> TitleIo for Kept<'_, '_, Io> {
    fn read(&self, src: usize, dst: *mut u8, len: usize) -> bool {
        let mut bytes = [0u8; CHUNK];
        let mut image = self.piece.image.borrow_mut();
        // `dst` is upload memory, which is not read back.
        (0..len).step_by(CHUNK).all(|at| {
            let part = CHUNK.min(len - at);
            let read = self.io.read(src + at, bytes.as_mut_ptr(), part);
            if read {
                put(&bytes[..part], dst.wrapping_add(at));
                self.piece.lines.keep(&mut image, src + at, &bytes[..part]);
            }
            read
        })
    }
    fn unreadable(&self, bytes: u64) {
        self.io.unreadable(bytes);
    }
    fn make(&self, want: Want) -> Option<Made> {
        self.io.make(want)
    }
    fn no_upload_memory(&self, bytes: u64) {
        self.io.no_upload_memory(bytes);
    }
}

/// Title bytes `[from, to)` into the card's memory at `card`, by chunks that end where those counted from `border` do, each looked at again once it is stored.
fn settled(io: &impl TitleIo, (from, to): (usize, usize), card: *mut u8, border: usize, mut store: impl Store) -> Written {
    // Not zeroed first: that would cost as much as most writes, which are of a few hundred bytes.
    let mut parts = [MaybeUninit::<[u8; CHUNK]>::uninit(), MaybeUninit::uninit()];
    let [one, other] = &mut parts;
    let (mut stored, mut now) = (one.as_mut_ptr().cast::<u8>(), other.as_mut_ptr().cast::<u8>());
    let mut at = from;
    while at < to {
        let part = (CHUNK - (at - border) % CHUNK).min(to - at);
        if !io.read(at, stored, part) {
            return Written::Unread;
        }
        let mut looks = 0;
        let bytes = loop {
            // SAFETY: the read filled `part` bytes of memory of `CHUNK`.
            let bytes = unsafe { std::slice::from_raw_parts(stored.cast_const(), part) };
            store.store(at, bytes, card.wrapping_add(at - from));
            super::direct::stored_ahead_of_reads();
            if !io.read(at, now, part) {
                return Written::Unread;
            }
            // SAFETY: as above.
            if bytes == unsafe { std::slice::from_raw_parts(now.cast_const(), part) } {
                break bytes;
            }
            looks += 1;
            if looks == LOOKS {
                return Written::Changing;
            }
            std::mem::swap(&mut stored, &mut now);
        };
        store.stored(at, bytes);
        at += part;
    }
    Written::Settled
}

impl Lines {
    /// For the heap `[start, start + len)`, `start` on a page.
    pub(super) fn new(start: usize, len: usize) -> Lines {
        Lines { start, len, image: Mutex::new(Image::new(len)), known: zeroes(len.div_ceil(LINE)), card: zeroes(len.div_ceil(LINE)), chunks: (0..len.div_ceil(CHUNK)).map(|_| Chunk { card: AtomicU32::new(0), beside: AtomicBool::new(false) }).collect(), turn: AtomicU32::new(1), declared: Declared::new(start, len), gone: Declared::new(start, len), turns: Turns::new(), seen: Seen::default() }
    }

    /// The title's frame heaps flipped.
    pub(super) fn turned(&self) {
        self.turn.fetch_add(1, Relaxed);
        self.turns.turned();
    }

    /// Whether the declared write `[from, to)` of a list being recorded says what of the heap is to be the card's; one with no size is counted. `by`: the list, by its live serial. Noted at once for whoever reads title memory while lists are recorded ([`Self::any_is_the_cards`]).
    pub(super) fn takes(&self, from: usize, to: usize, by: u64) -> bool {
        let no_size = to.saturating_sub(from) > DECLARED_MOST;
        if no_size {
            self.seen.unsized_writes.fetch_add(1, Relaxed);
        }
        let takes = !no_size && from < to && self.start <= from && to <= self.start + self.len;
        if takes {
            self.declares(from, to, by);
        }
        takes
    }

    /// The list live as `by` is declared to write `[from, to)`, inside the heap and not empty.
    pub(super) fn declares(&self, from: usize, to: usize, by: u64) {
        self.declared.write(&self.turns, from, to, by);
    }

    /// And it goes with the submission being prepared, behind those told before.
    pub(super) fn goes(&self, from: usize, to: usize, by: u64) {
        self.gone.write(&self.turns, from, to, by);
    }

    /// Whether a list was declared to write a word of `[from, to)`, sent or not, that the list live as `reader` may meet; 0 for whoever reads now.
    pub(super) fn declared(&self, from: usize, to: usize, reader: u64) -> bool {
        self.declared.meets(&self.turns, from, to, reader)
    }

    /// The same of the lists told to [`Self::goes`].
    pub(super) fn went(&self, from: usize, to: usize, reader: u64) -> bool {
        self.gone.meets(&self.turns, from, to, reader)
    }

    /// Lists that write each of `writes` ([`Self::takes`]) on the card go with the submission being prepared: from now on what title memory has there still goes up no more in this turn. Expects: ahead of the submission's take of the feed's copies.
    pub(super) fn stamp(&self, writes: &[(usize, usize)]) {
        if writes.is_empty() {
            return;
        }
        let _no_job = self.image(&self.seen.submit_waited);
        let turn = self.turn.load(Relaxed);
        for &(from, to) in writes {
            for chunk in &self.chunks[self.chunks(from, to)] {
                chunk.card.store(turn, Relaxed);
            }
            // The words it has whole.
            let (first, end) = ((from - self.start).div_ceil(WORD), (to - self.start) / WORD);
            let mut word = first;
            while word < end {
                let (line, at) = (word / (LINE / WORD), word % (LINE / WORD));
                let count = (LINE / WORD - at).min(end - word);
                let words = u16::MAX >> (LINE / WORD - count) << at;
                let stamp = &self.card[line];
                let words = words | words_of(stamp.load(Relaxed), turn);
                stamp.store(u64::from(words) << WORDS_AT | u64::from(turn), Relaxed);
                word += count;
            }
        }
    }

    /// Lists that were stamped for never ran: in this turn nothing is the card's, and all that is written back goes up.
    pub(super) fn never_ran(&self) {
        let _no_job = self.image(&self.seen.submit_waited);
        self.turn.fetch_add(1, Relaxed);
    }

    /// Whether a list of this turn or the one before wrote the word of `at`.
    pub(super) fn was_the_cards(&self, at: usize) -> bool {
        let turn = self.turn.load(Relaxed);
        let Some(at) = at.checked_sub(self.start) else { return false };
        // Its last lists may be sent once the title has flipped to the next.
        self.card.get(at / LINE).map(|stamp| stamp.load(Relaxed)).is_some_and(|stamp| {
            let words = words_of(stamp, turn) | if turn > 1 { words_of(stamp, turn - 1) } else { 0 };
            words >> (at % LINE / WORD) & 1 != 0
        })
    }

    /// Whether title memory may lack a word of `[from, to)` for the list live as `reader`: one is declared ([`Self::declared`]), or a list sent in this turn writes it.
    pub(super) fn any_is_the_cards(&self, from: usize, to: usize, reader: u64) -> bool {
        let (from, to) = (from.max(self.start), to.min(self.start + self.len));
        let turn = self.turn.load(Relaxed);
        self.declared(from, to, reader) || from < to && self.lines(from, to).any(|line| words_of(self.card[line].load(Relaxed), turn) & touched(self.start + line * LINE, from, to) != 0)
    }

    /// The lines that meet `[from, to)`, by number.
    fn lines(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        (from - self.start) / LINE..(to - self.start).div_ceil(LINE)
    }

    fn chunks(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        (from - self.start) / CHUNK..(to - self.start).div_ceil(CHUNK)
    }

    /// A copy into `[from, to)` is on its way.
    pub(super) fn unknown(&self, from: usize, to: usize) {
        for known in &self.known[self.lines(from, to)] {
            if known.load(Relaxed) == KNOWN {
                known.store(BESIDE, Relaxed);
            }
        }
    }

    /// The image's lock; what it is waited for goes into `waited`.
    fn image(&self, waited: &Waited) -> MutexGuard<'_, Image> {
        match self.image.try_lock() {
            Ok(image) => image,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => {
                let began = Instant::now();
                let image = self.image.lock().unwrap_or_else(PoisonError::into_inner);
                waited.add(began.elapsed().as_nanos() as u64);
                image
            }
        }
    }

    /// `bytes`, title memory's at `at`, went up.
    fn keep(&self, image: &mut Image, at: usize, bytes: &[u8]) {
        image.at(at - self.start, bytes.len()).copy_from_slice(bytes);
        for chunk in &self.chunks[self.chunks(at, at + bytes.len())] {
            if !chunk.beside.load(Relaxed) {
                chunk.beside.store(true, Relaxed);
            }
        }
        for line in self.lines(at, at + bytes.len()) {
            // A part of a line that was known leaves it so: the rest is what went up last still.
            let whole = at <= self.start + line * LINE && self.start + (line + 1) * LINE <= at + bytes.len();
            let known = self.known[line].load(Relaxed);
            let now = if whole || known == KNOWN { KNOWN } else { BESIDE };
            if known != now {
                self.known[line].store(now, Relaxed);
            }
        }
    }

    /// What of `[from, to)`, part of a heap the title's job writes back whole, goes up as copies; `None` where title memory could not be read.
    pub(super) fn piece(&self, io: &impl TitleIo, (from, to): (usize, usize)) -> Option<Piece<'_>> {
        let mut image = self.image(&self.seen.title_waited);
        let mut job = self.job(&mut image);
        let mut bytes = [0u8; CHUNK];
        let (mut runs, mut seen) = (Vec::<(usize, usize)>::new(), [0; 3]);
        let mut at = from;
        while at < to {
            let part = (CHUNK - (at - self.start) % CHUNK).min(to - at);
            if !io.read(at, bytes.as_mut_ptr(), part) {
                return None;
            }
            job.look(at, &bytes[..part]);
            for (sum, n) in seen.iter_mut().zip([job.left, job.changed, job.not_known]) {
                *sum += n;
            }
            for &(a, b) in &job.runs {
                match runs.last_mut() {
                    Some(run) if run.1 == at + a => run.1 = at + b,
                    _ => runs.push((at + a, at + b)),
                }
            }
            at += part;
        }
        drop(job);
        Some(Piece { lines: self, runs, image: RefCell::new(image), seen })
    }

    /// The same of a part the title has just stored: all of it. `None` where the job does not write: nothing is kept there.
    pub(super) fn part(&self, (from, to): (usize, usize)) -> Option<Piece<'_>> {
        self.stored_by_the_title(from, to).then(|| Piece { lines: self, runs: vec![(from, to)], image: RefCell::new(self.image(&self.seen.title_waited)), seen: [0; 3] })
    }

    fn job<'a>(&'a self, image: &'a mut Image) -> Job<'a> {
        Job { lines: self, image, turn: self.turn.load(Relaxed), runs: Vec::new(), left: 0, changed: 0, not_known: 0, chunk: 0, went: Vec::new() }
    }

    /// Bytes of the card's that stayed down, and that went up as the title had changed them, or as what went up last was not known.
    fn count(&self, seen: [u64; 3]) {
        for (count, n) in [&self.seen.left, &self.seen.changed, &self.seen.not_known].into_iter().zip(seen) {
            if n != 0 {
                count.fetch_add(n, Relaxed);
            }
        }
        if seen[2] != 0 {
            let hits = UNKNOWN_OVER_CARD.hit();
            if should_warn_pow2(hits) {
                tracing::warn!(bytes = seen[2], hits, "the fed graphics heap: the title's job wrote back words the card has from a list of the same turn, and what went up there last was not known (said at each count that doubles)");
            }
        }
    }

    /// Copies never reached the card: what went up last is not known anywhere.
    pub(super) fn forget(&self) {
        let _no_job = self.image(&self.seen.submit_waited);
        for known in &self.known {
            if known.load(Relaxed) == KNOWN {
                known.store(BESIDE, Relaxed);
            }
        }
    }

    /// The title writes back `[from, to)`, which it has just stored: where that is over the card's, it is said. Whether the job has written there.
    pub(super) fn stored_by_the_title(&self, from: usize, to: usize) -> bool {
        let turn = self.turn.load(Relaxed);
        let (mut cards, mut beside) = (false, false);
        for chunk in &self.chunks[self.chunks(from, to)] {
            cards |= chunk.card.load(Relaxed) == turn;
            beside |= chunk.beside.load(Relaxed);
        }
        if cards {
            let words = |line: usize| {
                let at = self.start + line * LINE;
                let words = words_of(self.card[line].load(Relaxed), turn);
                (0..LINE / WORD).filter(|word| words >> word & 1 != 0 && from < at + (word + 1) * WORD && at + word * WORD < to).count()
            };
            let over: usize = self.lines(from, to).map(words).sum();
            if over != 0 {
                self.over_card(from, to, over);
            }
        }
        beside && self.known[self.lines(from, to)].iter().any(|known| known.load(Relaxed) != APART)
    }

    /// Title bytes `[from, to)`, which the title has just stored, into the card's memory at `card`: all of them.
    pub(super) fn straight(&self, io: &impl TitleIo, (from, to): (usize, usize), card: *mut u8) -> Written {
        let beside = self.stored_by_the_title(from, to);
        settled(io, (from, to), card, self.start, All(beside.then_some(self)))
    }

    #[cold]
    fn over_card(&self, from: usize, to: usize, words: usize) {
        self.seen.over.fetch_add((words * WORD) as u64, Relaxed);
        let hits = OVER_CARD.hit();
        if should_warn_pow2(hits) {
            tracing::error!(from = format_args!("{from:#x}"), to = format_args!("{to:#x}"), words, hits, "the fed graphics heap: the title writes back words the card has from a list of the same turn; all of them go up (said at each count that doubles)");
        }
    }

    /// Title bytes `[from, to)`, part of a heap the title's job writes back whole, into the card's memory at `card`: all but the lines that are the card's.
    pub(super) fn whole(&self, io: &impl TitleIo, (from, to): (usize, usize), card: *mut u8) -> Written {
        let mut image = self.image(&self.seen.title_waited);
        settled(io, (from, to), card, self.start, self.job(&mut image))
    }

    /// For the feed's line, per frame.
    pub(super) fn line(&self, frames: f64) -> String {
        let s = &self.seen;
        let [[title, title_most], [submit, submit_most]] = [&s.title_waited, &s.submit_waited].map(|w| w.take(frames));
        let [left, changed, not_known, over, unsized_writes] = [&s.left, &s.changed, &s.not_known, &s.over, &s.unsized_writes].map(|n| n.swap(0, Relaxed) as f64 / frames);
        format!(
            "lines[left_to_card_mb={:.3} changed_of_card_kb={:.1} not_known_kb={:.1} over_card_kb={:.1} unsized_card_writes={unsized_writes:.1} title_wait_us={title:.1} title_wait_most_us={title_most:.0} submit_wait_us={submit:.1} submit_wait_most_us={submit_most:.0}]",
            left / 1e6,
            changed / 1e3,
            not_known / 1e3,
            over / 1e3
        )
    }
}

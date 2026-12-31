//! What each place of the view heap, the persistent tables in it and the heaps no shader sees holds, and which places the card must be sent again.
//!
//! Order of locks: places, lower number first; then lock C (`links`); then this file's own `kept`, under which nothing is taken.
//! Under C no place may be waited for: only [`Places::try_take`] and [`Places::moved`] are allowed there.
//! Word 4 of a numbered record belongs to lock C, not to the place: it may move while a writer has the place and waits for C.
//! No slot or number is counted here: what was replaced goes back to the caller.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::view_record::{self, VIEW_WORDS};

use super::cpu_heaps::{self, CpuHeaps};
use crate::descriptor::stripes::{READ_SPINS, read_words};

#[cfg(test)]
#[path = "places_tests.rs"]
mod places_tests;

pub(crate) type Words = [u32; VIEW_WORDS];
/// A place as this file hands it out ([`PlaceBusy::place`]). The lists of numbers keep it and never look into it.
pub(crate) type Place = u32;

pub(super) const PLACE_BYTES: u64 = 4 * VIEW_WORDS as u64;
/// What the card gets for an empty place, whatever the title keeps there.
fn null_words() -> Words {
    view_record::null_with_zeros(0, crate::fixed::zeros_card())
}

const KIND_SHIFT: u32 = 29;
const VALUE: u32 = (1 << KIND_SHIFT) - 1;
const EMPTY: u32 = 0;
const BUFFER: u32 = 1;
const NUMBER: u32 = 2;
const HELD: u32 = 3;
/// Someone has the place; the value says what for ([`For`]).
const BUSY: u32 = 7;

fn is_busy(entry: u32) -> bool {
    entry >> KIND_SHIFT == BUSY
}

/// What a place is taken for: said of whoever had one that another thread waited for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum For {
    Other,
    View,
    CopySource,
    CopyTarget,
    Freed,
    GivenBack,
    /// Memory that moved, by the submit thread.
    Moved,
    Later,
    Homeless,
    /// The marked places, 64 at a time, by the submit thread.
    Collect,
    Check,
}

const FORS: [&str; 11] = ["other", "view", "copy_source", "copy_target", "freed", "given_back", "moved", "later", "homeless", "collect", "check"];
static WAITED_FOR: [AtomicU64; FORS.len()] = [const { AtomicU64::new(0) }; FORS.len()];

/// For the report: the waits of a millisecond, by what the place was taken for.
pub(super) fn waits_line() -> String {
    let by: Vec<String> = FORS.iter().zip(&WAITED_FOR).filter_map(|(name, count)| Some((name, count.load(Relaxed))).filter(|(_, count)| *count != 0).map(|(name, count)| format!("{name}={count}"))).collect();
    format!("place_busy_by=[{}]", by.join(" "))
}

#[cfg(test)]
thread_local! {
    /// Places this thread has.
    static HAS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn test_has_places() -> bool {
    HAS.get() != 0
}

/// What a view call or a copy puts in a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Written {
    /// No record.
    Empty,
    /// The slot of a buffer or constants; 0 for a null view and for memory with no descriptor.
    Buffer(u32),
    /// The number of an image or ray structure.
    Number(u32),
}

/// What lies in a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Holds {
    Empty,
    Buffer(u32),
    Number(u32),
    /// Freed by the title, not given back yet: lists still show this slot, 0 if none.
    Held(u32),
}

impl Holds {
    /// What a copy of the place puts at its target. A freed place has no record any more.
    pub(crate) fn copied(self) -> Written {
        match self {
            Holds::Buffer(slot) => Written::Buffer(slot),
            Holds::Number(number) => Written::Number(number),
            Holds::Empty | Holds::Held(_) => Written::Empty,
        }
    }

    fn encode(self) -> u32 {
        let (kind, value) = match self {
            Holds::Empty => (EMPTY, 0),
            Holds::Buffer(slot) => (BUFFER, slot),
            Holds::Number(number) => (NUMBER, number),
            Holds::Held(slot) => (HELD, slot),
        };
        assert!(value <= VALUE, "a slot or number no place can name: {self:?}");
        kind << KIND_SHIFT | value
    }

    fn decode(word: u32) -> Self {
        let value = word & VALUE;
        match word >> KIND_SHIFT {
            EMPTY => Holds::Empty,
            BUFFER => Holds::Buffer(value),
            NUMBER => Holds::Number(value),
            HELD => Holds::Held(value),
            _ => unreachable!("no place holds {word:#x}"),
        }
    }
}

impl From<Written> for Holds {
    fn from(written: Written) -> Self {
        match written {
            Written::Empty => Holds::Empty,
            Written::Buffer(slot) => Holds::Buffer(slot),
            Written::Number(number) => Holds::Number(number),
        }
    }
}

/// The places of one stretch of title memory, which holds the view heap and in it the persistent tables, and behind them those of the heaps no shader sees.
pub(crate) struct Places {
    start: u64,
    /// Places of the stretch: the first entries.
    count: u32,
    entries: Box<[AtomicU32]>,
    pub(super) cpu: CpuHeaps,
    /// "Send this to the card", one bit for each of the first `sent` places.
    marks: Box<[AtomicU64]>,
    sent: u32,
    /// The unsent records of held places: a held place is marked exactly while it is in here.
    kept: Mutex<HashMap<u32, Words>>,
}

/// The places of the bits of the `n`-th word of marks, in rising order.
fn places_in(n: usize, mut bits: u64) -> impl Iterator<Item = u32> {
    std::iter::from_fn(move || {
        let bit = (bits != 0).then(|| bits.trailing_zeros())?;
        bits &= bits - 1;
        Some(n as u32 * 64 + bit)
    })
}

/// Asks for the memory at `at`, which need not be there.
#[inline]
fn fetch<T>(at: *const T) {
    // SAFETY: `sse` is part of every x86_64 target, and a prefetch reads nothing into the program and never faults.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(at.cast())
    };
    #[cfg(not(target_arch = "x86_64"))]
    let _ = at;
}

/// `count` empty places, in zeroed memory that costs RAM only where a place was written.
fn empty(count: u32) -> Box<[AtomicU32]> {
    const { assert!(EMPTY == 0) };
    let zeroed = Box::into_raw(vec![0u32; count as usize].into_boxed_slice());
    // SAFETY: the same allocation; `AtomicU32` has the size, alignment and bit patterns of `u32`.
    unsafe { Box::from_raw(zeroed as *mut [AtomicU32]) }
}

impl Places {
    /// `count` empty places from title address `start`; the card gets the first `sent` of them, and its copy is taken to start as null records.
    ///
    /// # Safety
    /// The `count` records at `start` stay readable while this lives, and no layer code writes one without its place.
    pub(crate) unsafe fn new(start: u64, count: u32, sent: u32) -> Self {
        assert!(start.is_multiple_of(PLACE_BYTES) && sent <= count, "{count} places at {start:#x}, {sent} sent");
        Self {
            start,
            count,
            entries: empty(count + cpu_heaps::PLACES),
            cpu: CpuHeaps::new(),
            marks: (0..sent.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            sent,
            kept: Mutex::default(),
        }
    }

    /// The place at title address `handle`; `None` outside, or between two places. Needs no protection.
    pub(crate) fn find(&self, handle: u64) -> Option<u32> {
        let off = handle.wrapping_sub(self.start);
        if off < u64::from(self.count) * PLACE_BYTES {
            return off.is_multiple_of(PLACE_BYTES).then_some((off / PLACE_BYTES) as u32);
        }
        self.cpu.find(handle).map(|n| self.count + n)
    }

    /// The first place of the heaps no shader sees.
    pub(super) fn first_cpu(&self) -> u32 {
        self.count
    }

    /// The title address of `place`.
    pub(crate) fn handle(&self, place: Place) -> u64 {
        match place.checked_sub(self.count) {
            None => self.start + u64::from(place) * PLACE_BYTES,
            Some(n) => self.cpu.handle(n),
        }
    }

    /// How many places from the first on the card has a copy of.
    pub(crate) fn sent(&self) -> u32 {
        self.sent
    }

    /// Whether nothing lies at `place` right now. Needs no protection.
    pub(crate) fn is_empty(&self, place: Place) -> bool {
        self.entries[place as usize].load(Relaxed) >> KIND_SHIFT == EMPTY
    }

    /// Takes `place` for a writer, waiting for whoever has it. Expects: lock C not held, no other place held ([`Self::take_two`]).
    pub(crate) fn take(&self, place: u32) -> PlaceBusy<'_> {
        self.take_for(place, For::Other)
    }

    /// [`Self::take`], and what for.
    pub(crate) fn take_for(&self, place: u32, what: For) -> PlaceBusy<'_> {
        let entry = &self.entries[place as usize];
        let mut spins = READ_SPINS;
        loop {
            if let Some(busy) = self.try_take_for(place, what) {
                return busy;
            }
            loop {
                let now = entry.load(Relaxed);
                if !is_busy(now) {
                    break;
                }
                if spins > 0 {
                    spins -= 1;
                    std::hint::spin_loop();
                    continue;
                }
                waited_long(place, now & VALUE);
                // Yielding only to runnable peers would not let a preempted holder of lower priority finish.
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }

    /// Takes the source and the target of a copy, lower number first; `None` if they are one place, whose copy changes nothing. Expects: as [`Self::take`].
    pub(crate) fn take_two(&self, from: u32, to: u32) -> Option<(PlaceBusy<'_>, PlaceBusy<'_>)> {
        match from.cmp(&to) {
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Less => {
                let from = self.take_for(from, For::CopySource);
                Some((from, self.take_for(to, For::CopyTarget)))
            }
            std::cmp::Ordering::Greater => {
                let to = self.take_for(to, For::CopyTarget);
                Some((self.take_for(from, For::CopySource), to))
            }
        }
    }

    /// Takes `place` unless someone has it. Never waits, so it is allowed under lock C and with other places held.
    pub(crate) fn try_take(&self, place: u32) -> Option<PlaceBusy<'_>> {
        self.try_take_for(place, For::Other)
    }

    /// [`Self::try_take`], and what for.
    pub(crate) fn try_take_for(&self, place: u32, what: For) -> Option<PlaceBusy<'_>> {
        let entry = &self.entries[place as usize];
        // Over one that is taken the swap would change only what it is said to be taken for.
        if is_busy(entry.load(Relaxed)) {
            return None;
        }
        let was = entry.swap(BUSY << KIND_SHIFT | what as u32, Acquire);
        (!is_busy(was)).then(|| {
            #[cfg(test)]
            HAS.set(HAS.get() + 1);
            PlaceBusy { places: self, place, was: Holds::decode(was), then: was }
        })
    }

    /// The number at `place` shows another slot, and word 4 is stored. Expects: lock C held since before that store, and the number still lists the place; the place itself may be busy.
    pub(crate) fn moved(&self, place: Place) {
        self.mark(place);
    }

    /// Hands every marked place's record to `put`, in rising order, and takes its mark. Expects: the submit thread, one call at a time, with no place held.
    ///
    /// A place keeps its mark for the next call if it is busy, or if `ready` refuses the record. `ready` runs with the place taken and may take none; `put` runs with it free again. The places of one word of marks are taken together, for the time their records take to read. Whether no marked place was busy: a slot such a place showed before may still be what the card has there.
    pub(crate) fn collect(&self, ready: impl Fn(&Words) -> bool, mut put: impl FnMut(u32, Words)) -> bool {
        let mut all = true;
        let words: Vec<(usize, u64)> = self.marks.iter().map(|marks| marks.load(Relaxed)).enumerate().filter(|&(_, bits)| bits != 0).collect();
        let (mut taken, mut out) = (Vec::with_capacity(64), Vec::with_capacity(64));
        if let Some(&(n, bits)) = words.first() {
            self.fetch(n, bits);
        }
        for (i, &(n, bits)) in words.iter().enumerate() {
            // Another core wrote them last: asked for while the 64 before them are worked on.
            if let Some(&(next, bits)) = words.get(i + 1) {
                self.fetch(next, bits);
            }
            let mut mine = 0;
            for place in places_in(n, bits) {
                if let Some(busy) = self.try_take_for(place, For::Collect) {
                    mine |= Self::bit(place).1;
                    taken.push(busy);
                } else {
                    all = false;
                }
            }
            // With the places taken, or one freed now would find no mark and keep nothing. Before a record is read: a slot stored after the read marks again.
            self.marks[n].fetch_and(!mine, AcqRel);
            let mut back = 0;
            for busy in &taken {
                let Some(record) = busy.unsent() else { continue };
                if ready(&record) {
                    busy.forget_kept();
                    out.push((busy.place, record));
                } else {
                    back |= Self::bit(busy.place).1;
                }
            }
            if back != 0 {
                self.marks[n].fetch_or(back, Release);
            }
            // Lets them go.
            taken.clear();
            out.drain(..).for_each(|(place, record)| put(place, record));
        }
        all
    }

    /// Asks for the entries and records of the places `bits` of the `n`-th word of marks.
    fn fetch(&self, n: usize, bits: u64) {
        for place in places_in(n, bits) {
            fetch(&raw const self.entries[place as usize]);
            fetch(self.handle(place) as *const Words);
        }
    }

    /// Whether `place` is marked: the card has not got its record yet.
    pub(crate) fn waits(&self, place: u32) -> bool {
        self.marked(place)
    }

    /// The record of a place that needs no sending, to fill a gap between two that do. `None` if the place is busy or held, or if `ready` refuses. Expects: as [`Self::collect`].
    pub(crate) fn beside(&self, place: u32, ready: impl Fn(&Words) -> bool) -> Option<Words> {
        let busy = self.try_take(place)?;
        let record = match busy.was {
            Holds::Held(_) => return None,
            Holds::Empty => null_words(),
            Holds::Buffer(_) | Holds::Number(_) => self.record(place),
        };
        ready(&record).then_some(record)
    }

    /// `record`, collected from `place`, never reached the card: the place is sent again. Expects: the submit thread, before its next [`Self::collect`], the newest record of a place first, lock C and all places free.
    pub(crate) fn not_sent(&self, place: u32, record: Words) {
        let busy = self.take(place);
        // Freed since it was collected, its bytes are gone: only `record` still says what the card must show.
        if matches!(busy.was, Holds::Held(_)) && !self.marked(place) {
            self.kept().insert(place, record);
        }
        self.mark(place);
    }

    fn kept(&self) -> std::sync::MutexGuard<'_, HashMap<u32, Words>> {
        self.kept.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The record in title memory. Expects: the place taken and not empty or held.
    fn record(&self, place: u32) -> Words {
        read_words(self.handle(place))
    }

    fn bit(place: u32) -> (usize, u64) {
        (place as usize / 64, 1 << (place % 64))
    }

    /// Always stores, also over a set bit: a bit seen set may be on its way to being taken with the old record.
    fn mark(&self, place: u32) {
        if place < self.sent {
            let (word, bit) = Self::bit(place);
            self.marks[word].fetch_or(bit, Release);
        }
    }

    fn marked(&self, place: u32) -> bool {
        let (word, bit) = Self::bit(place);
        place < self.sent && self.marks[word].load(Acquire) & bit != 0
    }
}

/// A place one thread has for itself. Dropped, it holds again what it held.
#[must_use]
pub(crate) struct PlaceBusy<'a> {
    places: &'a Places,
    place: u32,
    was: Holds,
    /// The entry the place gets when it is let go.
    then: u32,
}

impl PlaceBusy<'_> {
    pub(crate) fn place(&self) -> Place {
        self.place
    }

    /// What the place held when it was taken.
    pub(crate) fn was(&self) -> Holds {
        self.was
    }

    /// The place's record is stored and is of `now`: marks the place, lets it go, and returns what was replaced for the caller to count down. Expects: `now` counted up already. If `now` is a number: lock C held from before the record's store to after this call. If a number was replaced: in the same hold of C it was taken off the place's list and the record stored.
    #[must_use]
    pub(crate) fn write(mut self, now: Written) -> Holds {
        self.then = Holds::from(now).encode();
        self.forget_kept();
        self.places.mark(self.place);
        self.was
    }

    /// The title freed the place: the card keeps what it has, and an unsent write still goes up. The caller clears the record's words next and only then drops the place: a clear after that would wipe what another writer stored meanwhile. Expects: lock C held if the place has a number, else not.
    ///
    /// `leave` runs for a number only. Under lock C, held until the record's words are cleared, it takes the place out of the number's list, counts the number's slot up for the held place, and returns that slot. The count of a buffer's slot passes to the held place as it is.
    #[must_use]
    pub(crate) fn hold(mut self, leave: impl FnOnce(u32) -> u32) -> Self {
        let slot = match self.was {
            // Freed twice: the first free kept what there was to keep.
            Holds::Held(_) => return self,
            Holds::Empty => 0,
            Holds::Buffer(slot) => slot,
            Holds::Number(number) => leave(number),
        };
        // After `leave`: from there on nothing moves the slot or marks the place.
        if self.places.marked(self.place)
            && let Some(record) = self.unsent()
        {
            self.places.kept().insert(self.place, record);
        }
        self.then = Holds::Held(slot).encode();
        self
    }

    /// The freed place goes back to the title's pool: it is empty, the card gets the null record, and the slot it held (0: none) is the caller's to count down. `None`, and nothing changes, if it was not held: a writer used it again. Expects: no list in flight can name the place.
    #[must_use]
    pub(crate) fn give_back(self) -> Option<u32> {
        let Holds::Held(slot) = self.was else { return None };
        let _ = self.write(Written::Empty);
        Some(slot)
    }

    /// What a marked place's mark is for. `None`: a held place with nothing kept, which no order of calls above makes; said and counted.
    fn unsent(&self) -> Option<Words> {
        match self.was {
            Holds::Empty => Some(null_words()),
            Holds::Buffer(_) | Holds::Number(_) => Some(self.places.record(self.place)),
            Holds::Held(_) => {
                let kept = self.places.kept().get(&self.place).copied();
                if kept.is_none() {
                    lost_write(self.place);
                }
                kept
            }
        }
    }

    fn forget_kept(&self) {
        if matches!(self.was, Holds::Held(_)) {
            self.places.kept().remove(&self.place);
        }
    }
}

impl Drop for PlaceBusy<'_> {
    fn drop(&mut self) {
        #[cfg(test)]
        HAS.set(HAS.get() - 1);
        // After the record and the mark.
        self.places.entries[self.place as usize].store(self.then, Release);
    }
}

fn waited_long(place: u32, had: u32) {
    static PLACE_BUSY: FaultCounter =
        FaultCounter::new(FaultKind::Fault, "gpu.cardrec", "place_busy").what("waits of a millisecond for a view place another thread has");
    let count = PLACE_BUSY.hit();
    if let Some(waits) = WAITED_FOR.get(had as usize) {
        waits.fetch_add(1, Relaxed);
    }
    if should_warn_pow2(count) {
        tracing::warn!(place, had_for = FORS.get(had as usize).unwrap_or(&"?"), count, "view place: busy for long (counted; said at each count that doubles)");
    }
}

fn lost_write(place: u32) {
    static HELD_LOST: FaultCounter =
        FaultCounter::new(FaultKind::Fault, "gpu.cardrec", "held_lost").what("freed view places marked for the card with no record kept");
    let count = HELD_LOST.hit();
    if should_warn_pow2(count) {
        tracing::error!(place, count, "view place: freed with an unsent write that was not kept (counted; said at each count that doubles)");
    }
}

//! The slots of the final set 0: handing them out, and taking them back once their ticket is reached.
//!
//! A slot is **free**, **in use** (its count of uses is above 0) or **idle** (count 0, lists may still name it). [`Slots::let_go`] of the last use makes it idle and notes it with its turn; [`FreeQueue::free`] makes it free, but only behind a ticket taken after the note reached the card's copy of the view heap ([`FreeQueue::stamp`]), and only if that turn still stands: [`FreeQueue::take_up`] of an idle slot voids the old note. Only images are found again by an equal view, so a single slot of a buffer that is idle is on its way to free: its note is the slot, and thousands of them are freed by one ticket.
//!
//! Two protections: **any** = any thread, under any lock (the locks in here are leaves: nothing is taken, called or dropped under them). **C** = the caller holds lock C, in which [`FreeQueue`] and [`Numbers`] live, so `&mut` of them is the proof.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};
use std::sync::{LazyLock, Mutex, MutexGuard};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_core::invariant_failed;
pub(crate) use vesuvite_gpu_abi::view_record::NULL_SLOT;
use vesuvite_gpu_abi::view_record::{FIRST_VIEW_SLOT, SLOT_END};

use super::numbers::{Number, Numbers};
use crate::frame::Reached;
use crate::reclaim::EpochTicket;

#[cfg(test)]
#[path = "slots_tests.rs"]
pub(super) mod slots_tests;

/// Slots of the final set: the number the backend's layout and the driver keys are made with, or no pipeline can read the set.
pub(crate) use vesuvite_gpu_abi::FINAL_VIEW_SLOTS as SLOTS;
const CHUNK: u32 = 64;

const _: () = assert!(SLOTS <= SLOT_END && SLOTS.is_multiple_of(CHUNK) && FIRST_VIEW_SLOT < CHUNK);

/// How many slots a view takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// Every view but a typed buffer: one slot. The next one never shows a typed buffer.
    Single,
    /// A typed buffer view: an even slot `s` in the title's format, and `s + 1` for its 16-bit twin.
    Pair,
}

impl Class {
    const ALL: [Self; 2] = [Self::Single, Self::Pair];

    const fn width(self) -> u32 {
        match self {
            Self::Single => 1,
            Self::Pair => 2,
        }
    }

    /// The slots of `chunk` that can be handed out. Not the last one of singles, whose next slot is another chunk's, nor the ones below [`FIRST_VIEW_SLOT`].
    const fn all_of(self, chunk: u32) -> u64 {
        let all = match self {
            Self::Single => u64::MAX >> 1,
            Self::Pair => 0x5555_5555_5555_5555,
        };
        if chunk == 0 { all >> FIRST_VIEW_SLOT << FIRST_VIEW_SLOT } else { all }
    }
}

/// What nobody uses from now on, in the order it was let go. Only [`FreeQueue::free`] ends it.
#[derive(Debug)]
pub(super) enum Unused {
    /// Idle since its `turn`-th last use.
    Slot { slot: u32, turn: u32 },
    /// Its last place is gone.
    Number(Number),
    /// The room of a table's version, at this card address.
    Room(u32),
}

/// A number whose image is gone: from the title's frame `from` on the question is asked again ([`FreeQueue::left`]), if its wait is still the one begun as `turn`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Leaving {
    pub(super) number: Number,
    pub(super) turn: u32,
    pub(super) from: u64,
}

/// What waits for its ticket.
#[derive(Default)]
struct Notes {
    /// Idle single slots of buffers.
    buffers: Vec<u32>,
    unused: Vec<Unused>,
    leaving: Vec<Leaving>,
}

impl Notes {
    fn append(&mut self, new: &mut Self) {
        self.buffers.append(&mut new.buffers);
        self.unused.append(&mut new.unused);
        self.leaving.append(&mut new.leaving);
    }
}

/// What [`FreeQueue::free`] is about to end.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Ending<'a> {
    /// Single slots of buffers. Their descriptors may stay where a write is dear (`Outside::nulls_freed_buffers`): no number leads to them, and every other write nulls them.
    Buffers(&'a [u32]),
    Others(&'a [Freed]),
}

/// What [`FreeQueue::free`] ended and only its caller can clear away.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Freed {
    /// `slot`, and `slot + 1` too of a pair, must be null in every array when the call returns.
    Slot { slot: u32, class: Class },
    Room(u32),
}

/// A slot's state in one word, so a count and the turn it belongs to never come from two moments. Bits 0-28 the uses, bit 29 [`IMAGE`], bit 30 [`PAIR`], bit 31 [`OUT`], bits 32-63 how often it went idle.
#[derive(Clone, Copy, PartialEq, Eq)]
struct State(u64);

const USES: u64 = IMAGE - 1;
/// Shows an image: an equal view may find it again while it is idle.
const IMAGE: u64 = 1 << 29;
const PAIR: u64 = 1 << 30;
/// In use or idle: not free, and in nobody's hand.
const OUT: u64 = 1 << 31;
const TURN_SHIFT: u32 = 32;

impl State {
    const fn uses(self) -> u64 {
        self.0 & USES
    }

    const fn out(self) -> bool {
        self.0 & OUT != 0
    }

    const fn image(self) -> bool {
        self.0 & IMAGE != 0
    }

    const fn turn(self) -> u32 {
        (self.0 >> TURN_SHIFT) as u32
    }

    const fn class(self) -> Class {
        if self.0 & PAIR != 0 { Class::Pair } else { Class::Single }
    }

    /// Free, its turns kept: a note of an earlier life never fits a later one.
    const fn freed(self) -> Self {
        Self(self.0 >> TURN_SHIFT << TURN_SHIFT)
    }

    const fn taken(self, class: Class) -> Self {
        let pair = if matches!(class, Class::Pair) { PAIR } else { 0 };
        Self(self.freed().0 | OUT | pair | 1)
    }

    const fn one_more(self) -> Self {
        Self(self.0 + 1)
    }

    /// One use less; the last one starts a new turn.
    const fn one_less(self) -> Self {
        let less = self.0 - 1;
        Self(if less & USES == 0 { less.wrapping_add(1 << TURN_SHIFT) } else { less })
    }
}

/// Free slots by chunk. A slot is in here, in one thread's [`Hand`], or out.
struct Pool {
    /// Per chunk, a bit for each free slot in here (its first, of a pair).
    free: Vec<u64>,
    /// The class of each chunk ever used; the chunks behind them are untouched.
    classes: Vec<Class>,
    /// Per class, the chunks with a free slot, the longest waiting first: they have gathered the most.
    ready: [VecDeque<u32>; Class::ALL.len()],
    /// Slots not in here.
    away: u32,
    most_away: u32,
}

impl Pool {
    /// All free slots of one chunk of `class`; `None` if there is none left.
    fn take(&mut self, class: Class) -> Option<Hand> {
        let chunk = self.ready[class as usize].pop_front().or_else(|| self.untouched(class)).or_else(|| self.turned(class))?;
        let slots = std::mem::take(&mut self.free[chunk as usize]);
        self.away += slots.count_ones() * class.width();
        self.most_away = self.most_away.max(self.away);
        Some(Hand { chunk, slots })
    }

    fn untouched(&mut self, class: Class) -> Option<u32> {
        let chunk = self.classes.len();
        *self.free.get_mut(chunk)? = class.all_of(chunk as u32);
        self.classes.push(class);
        Some(chunk as u32)
    }

    /// A chunk of the other class with every slot in here: no list names one, so it may change its class. Else a crowd of one class would shut the other out for good.
    fn turned(&mut self, class: Class) -> Option<u32> {
        let other = Class::ALL.into_iter().find(|&other| other != class)?;
        let ready = &mut self.ready[other as usize];
        let whole = ready.iter().position(|&chunk| self.free[chunk as usize] == other.all_of(chunk))?;
        let chunk = ready.remove(whole)?;
        self.free[chunk as usize] = class.all_of(chunk);
        self.classes[chunk as usize] = class;
        Some(chunk)
    }

    fn put_back(&mut self, hand: Hand) {
        if hand.slots == 0 {
            return;
        }
        let class = self.classes[hand.chunk as usize];
        let free = &mut self.free[hand.chunk as usize];
        if *free == 0 {
            self.ready[class as usize].push_back(hand.chunk);
        }
        *free |= hand.slots;
        self.away -= hand.slots.count_ones() * class.width();
    }
}

/// Free slots of one chunk that one thread owns.
#[derive(Clone, Copy, Default)]
struct Hand {
    chunk: u32,
    slots: u64,
}

impl Hand {
    fn next(&mut self) -> Option<u32> {
        if self.slots == 0 {
            return None;
        }
        let bit = self.slots.trailing_zeros();
        self.slots &= self.slots - 1;
        Some(self.chunk * CHUNK + bit)
    }
}

/// How full the set is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fill {
    /// Slots in use, idle, or in a thread's hand.
    pub(crate) away: u32,
    pub(crate) most_away: u32,
}

/// Every slot of a set.
pub(crate) struct Slots {
    states: Box<[AtomicU64]>,
    pool: Mutex<Pool>,
    /// What came since the last [`FreeQueue::gather`]. Its lock is a leaf.
    notes: Mutex<Notes>,
}

/// The slots of the final set.
pub(crate) fn slots() -> &'static Slots {
    static ALL: LazyLock<Slots> = LazyLock::new(|| Slots::new(SLOTS));
    &ALL
}

thread_local! {
    static HANDS: RefCell<Hands<'static>> = RefCell::new(Hands::new(slots()));
}

/// A slot with one use, the caller's; [`NULL_SLOT`] if none is left: the caller frees what is due and asks again (`CardRecords::take_slot`), or says so ([`full_for`]). **any**
pub(crate) fn take(class: Class) -> u32 {
    // No hands any more while the thread ends: what this one took beside the slot goes back at once.
    let slot = HANDS.try_with(|hands| hands.borrow_mut().take(class)).unwrap_or_else(|_| Hands::new(slots()).take(class));
    super::named::handed_out(slot);
    slot
}

/// The count of views that got [`NULL_SLOT`] because the set is full, those asked again without success too.
pub(crate) fn full() -> &'static FaultCounter {
    static FULL: FaultCounter =
        FaultCounter::new(FaultKind::Fault, "gpu.cardrec", "slots_full").what("views shown null: no slot left in the final set");
    &FULL
}

/// `view`, whose key is `key`, got no slot for want of any, at `place` if it has one yet: counted, and named, the first 16 and then at each count that doubles.
#[cold]
pub(super) fn full_for(view: &crate::descriptor::View, key: u64, place: Option<u32>) {
    use crate::descriptor::View;
    let named = full().hit();
    if named > 16 && !should_warn_pow2(named) {
        return;
    }
    let (kind, at) = match view {
        View::Constant(at, _) => ("constants", Some(*at)),
        View::Shader(..) => ("an object's, read", None),
        View::Unordered(..) => ("an object's, written", None),
        View::Placed(writes, _, desc) => (if *writes { "placed, written" } else { "placed, read" }, Some(u64::from(desc[10]) | u64::from(desc[11]) << 32)),
        View::Sampler(_) | View::ConsoleSampler(_) => ("a sampler", None),
    };
    let heap = at.map_or("of its object", |at| crate::fixed::HeapName::of(at).name());
    let Fill { away, most_away } = slots().fill();
    tracing::error!(kind, heap, ?place, key = format_args!("{key:#x}"), ?view, named, slots = away, most = most_away, "final set: no slot left, the view shows null until one comes free (the first 16 are named, then at each count that doubles)");
}

impl Slots {
    pub(super) fn new(count: u32) -> Self {
        let chunks = (count / CHUNK) as usize;
        let pool = Pool { free: vec![0; chunks], classes: Vec::new(), ready: Default::default(), away: 0, most_away: 0 };
        Self {
            states: (0..count).map(|_| AtomicU64::new(0)).collect(),
            pool: Mutex::new(pool),
            notes: Mutex::default(),
        }
    }

    fn pool(&self) -> MutexGuard<'_, Pool> {
        self.pool.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Changes `slot`'s state by `next`, which refuses with `None`; the state before, and whether it was changed.
    fn change(&self, slot: u32, next: impl Fn(State) -> Option<State>) -> Result<State, State> {
        let Some(state) = self.states.get(slot as usize) else { return Err(State(0)) };
        // One word and compare-and-exchange: counts from many threads add up, and exactly one of them sees the last use go. AcqRel: what a user did before letting go is over for whoever frees the slot.
        state.try_update(AcqRel, Acquire, |now| next(State(now)).map(|s| s.0)).map(State).map_err(State)
    }

    /// One more use of a slot the caller already holds a use of (a place it marked busy, a number under C); `false` and counted if it is not in use. **any**
    #[must_use = "a slot not in use must not be written anywhere"]
    pub(crate) fn share(&self, slot: u32) -> bool {
        if slot == NULL_SLOT {
            return true;
        }
        let shared = self.change(slot, |s| (s.uses() != 0).then(|| s.one_more()));
        if shared.is_err() {
            invariant_failed!("gpu.cardrec", "slot_shared_unused", "slot {slot} is not in use");
        }
        shared.is_ok()
    }

    /// `slot`, just taken and nobody's but the caller's, shows an image from here on. **any**
    pub(crate) fn shows_image(&self, slot: u32) {
        if let Some(state) = self.states.get(slot as usize) {
            state.fetch_or(IMAGE, AcqRel);
        }
    }

    /// One use less; the last one lets the slot go behind a ticket. Call it once nothing new can find the slot there: the place written **and marked**, `SLOT` stored. **any**
    pub(crate) fn let_go(&self, slot: u32) {
        if slot == NULL_SLOT {
            return;
        }
        match self.change(slot, |s| (s.uses() != 0).then(|| s.one_less())) {
            Ok(before) if before.uses() == 1 && !before.image() && before.class() == Class::Single => self.notes().buffers.push(slot),
            Ok(before) if before.uses() == 1 => self.note(Unused::Slot { slot, turn: before.one_less().turn() }),
            Ok(_) => {}
            Err(_) => {
                invariant_failed!("gpu.cardrec", "slot_let_go_unused", "slot {slot} is not in use");
            }
        }
    }

    /// The room of a table's version at card address `at` has no owner any more: [`Freed::Room`] says when it is free. **any**
    pub(crate) fn let_room_go(&self, at: u32) {
        self.note(Unused::Room(at));
    }

    pub(super) fn note(&self, unused: Unused) {
        self.notes().unused.push(unused);
    }

    pub(super) fn note_leaving(&self, leaving: Leaving) {
        self.notes().leaving.push(leaving);
    }

    fn notes(&self) -> MutexGuard<'_, Notes> {
        self.notes.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether anyone has a use of `slot`: else it is idle or free. **any**
    pub(super) fn is_used(&self, slot: u32) -> bool {
        self.states.get(slot as usize).is_some_and(|state| State(state.load(Acquire)).uses() != 0)
    }

    /// Slots there are, the null ones too.
    pub(crate) fn count(&self) -> usize {
        self.states.len()
    }

    /// Every slot in use or idle (a pair's first), whether it is in use, and how many it stands for. For the report: other threads go on meanwhile, and what a buffer's slot was still counts as idle while a thread has it in its hand. **any**
    pub(super) fn out(&self) -> impl Iterator<Item = (u32, bool, u32)> + '_ {
        // A buffer's slot is freed without a look at its state, which says idle until the slot is taken again: never, for the second one of a pair in a chunk that was singles' before.
        let (free, classes) = {
            let pool = self.pool();
            (pool.free.clone(), pool.classes.clone())
        };
        let state = |state: &AtomicU64| State(state.load(Acquire));
        let out = (0..).zip(self.states.iter().map(state)).filter(move |&(slot, state): &(u32, State)| {
            let (chunk, bit) = ((slot / CHUNK) as usize, slot % CHUNK);
            state.out() && free[chunk] >> bit & 1 == 0 && classes.get(chunk).is_some_and(|class| class.all_of(chunk as u32) >> bit & 1 != 0)
        });
        out.map(|(slot, state)| (slot, state.uses() != 0, state.class().width()))
    }

    /// For the report. **any**
    pub(crate) fn fill(&self) -> Fill {
        let pool = self.pool();
        Fill { away: pool.away, most_away: pool.most_away }
    }

    /// Of an idle slot whose turn is still `turn`: free from now on, but not in the pool yet.
    fn end(&self, slot: u32, turn: u32) -> Option<Class> {
        self.change(slot, |s| (s.out() && s.uses() == 0 && s.turn() == turn).then(|| s.freed())).ok().map(State::class)
    }
}

/// The free slots one thread owns: it takes from them without a lock.
pub(super) struct Hands<'a> {
    slots: &'a Slots,
    hands: [Hand; Class::ALL.len()],
}

impl<'a> Hands<'a> {
    pub(super) fn new(slots: &'a Slots) -> Self {
        Self { slots, hands: Default::default() }
    }

    pub(super) fn take(&mut self, class: Class) -> u32 {
        let hand = &mut self.hands[class as usize];
        let slot = hand.next().or_else(|| {
            *hand = self.slots.pool().take(class)?;
            hand.next()
        });
        let Some(slot) = slot else { return NULL_SLOT };
        let state = &self.slots.states[slot as usize];
        // No race: the slot is in this hand only, and the pool's lock brought the state its last life ended with.
        state.store(State(state.load(Relaxed)).taken(class).0, Release);
        slot
    }
}

impl Drop for Hands<'_> {
    fn drop(&mut self) {
        let mut pool = self.slots.pool();
        for hand in std::mem::take(&mut self.hands) {
            pool.put_back(hand);
        }
    }
}

/// The free queue behind its tickets. Lives in lock C.
#[derive(Default)]
pub(crate) struct FreeQueue {
    /// Slots of buffers, all that one ticket frees together.
    buffers: VecDeque<(EpochTicket, Vec<u32>)>,
    unused: VecDeque<(EpochTicket, Unused)>,
    leaving: VecDeque<(EpochTicket, Leaving)>,
    /// Gathered, and without a ticket.
    fresh: Notes,
    /// Empty between calls, kept for their room.
    freed: Vec<Freed>,
    spare: Vec<Vec<u32>>,
}

impl FreeQueue {
    /// Notes that wait for their ticket. **C**
    pub(super) fn waiting(&self) -> usize {
        let buffers = self.buffers.iter().map(|(_, slots)| slots.len()).sum::<usize>();
        buffers + self.unused.len() + self.fresh.buffers.len() + self.fresh.unused.len()
    }

    /// One use of the slot an equal view of the same image has, idle or not; `false`: it is free already, make another. **C**, which keeps [`Self::free`] out.
    #[must_use = "without a use the slot may be free"]
    pub(crate) fn take_up(&mut self, slots: &Slots, slot: u32) -> bool {
        slot != NULL_SLOT && slots.change(slot, |s| (s.out() && s.image()).then(|| s.one_more())).is_ok()
    }

    /// Point 1, first half: the numbers that have been leaving for the title's frames and a ticket. The caller asks again for each and tells `numbers` the answer before it calls [`Self::free`]. **C**
    pub(crate) fn left(&mut self, numbers: &mut Numbers, frame: u64, reached: &Reached) -> Vec<Number> {
        let mut left = Vec::new();
        while let Some(&(ticket, Leaving { number, turn, from })) = self.leaving.front() {
            if frame < from || !reached.covers(&ticket) {
                break;
            }
            self.leaving.pop_front();
            if numbers.wait_over(number, turn) {
                left.push(number);
            }
        }
        left
    }

    /// Takes over what was let go so far. Nobody finds it any more at a place or in a number, but the card's copy of the view heap may still name it. **C**
    pub(crate) fn gather(&mut self, slots: &Slots) {
        self.fresh.append(&mut slots.notes());
    }

    /// Puts a `ticket` on all that was gathered. Call it once the card's copy has every place that was marked at the [`Self::gather`], for every list that begins from now on. **C**
    pub(crate) fn stamp(&mut self, ticket: impl FnOnce() -> EpochTicket) {
        let Self { fresh: Notes { buffers, unused, leaving }, .. } = self;
        if buffers.is_empty() && unused.is_empty() && leaving.is_empty() {
            return;
        }
        let ticket = ticket();
        if !buffers.is_empty() {
            let batch = std::mem::replace(buffers, self.spare.pop().unwrap_or_default());
            self.buffers.push_back((ticket, batch));
        }
        self.unused.extend(unused.drain(..).map(|unused| (ticket, unused)));
        self.leaving.extend(leaving.drain(..).map(|leaving| (ticket, leaving)));
    }

    /// Ends what its ticket has kept long enough. `clear` ends what is freed, some at a time, before anyone can take any of that ([`Freed`]). **C**
    pub(crate) fn free(&mut self, slots: &Slots, numbers: &mut Numbers, reached: &Reached, mut clear: impl FnMut(Ending<'_>)) {
        while let Some((ticket, unused)) = self.unused.pop_front_if(|(ticket, _)| reached.covers(ticket)) {
            match unused {
                Unused::Slot { slot, turn } => {
                    if let Some(class) = slots.end(slot, turn) {
                        super::named::freed(slots, slot, &ticket);
                        self.freed.push(Freed::Slot { slot, class });
                    }
                }
                Unused::Number(number) => numbers.free(number),
                Unused::Room(at) => self.freed.push(Freed::Room(at)),
            }
        }
        if !self.freed.is_empty() {
            clear(Ending::Others(&self.freed));
            let mut pool = slots.pool();
            for freed in self.freed.drain(..) {
                if let Freed::Slot { slot, .. } = freed {
                    pool.put_back(Hand { chunk: slot / CHUNK, slots: 1 << (slot % CHUNK) });
                }
            }
        }
        while let Some((ticket, mut batch)) = self.buffers.pop_front_if(|(ticket, _)| reached.covers(ticket)) {
            if super::named::on() {
                batch.iter().for_each(|&slot| super::named::freed(slots, slot, &ticket));
            }
            clear(Ending::Buffers(&batch));
            let mut pool = slots.pool();
            for slot in batch.drain(..) {
                debug_assert_eq!(slots.states[slot as usize].load(Relaxed) & (USES | IMAGE | PAIR | OUT), OUT, "slot {slot} was used again while it was idle");
                pool.put_back(Hand { chunk: slot / CHUNK, slots: 1 << (slot % CHUNK) });
            }
            drop(pool);
            self.spare.push(batch);
        }
    }
}

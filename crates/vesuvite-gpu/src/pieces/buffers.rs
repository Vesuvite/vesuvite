//! The buffers pieces are cut from: each whole, at its own slot's address on the card (`crate::fixed::card_range`), so a piece's address is where the card has it. In the card's memory while that has room, else in RAM the card reads over the bus (counted, said): a piece is never refused for want of card memory.
//!
//! **Ahead of need.** A large buffer takes the driver a while. When no run of [`AHEAD`] bytes is left in the ones there are, the thread `vesuvite-pieces` makes the next, so a making of a piece waits for one only if pieces come faster than that (counted). No buffer is made under the table's lock, and one at a time.
//!
//! **A card address the driver refuses** costs its slot: the buffer goes, the next slot is tried. A driver that refuses [`TRIES`] slots in a row refuses them all: the buffer stays where it is, which today's shaders do not see (`Heap::elsewhere`); where the refusal is an error there is none, and the pieces go without.
//!
//! **Little room.** Any card gets [`SURE`] large buffers. Past them it gets smaller steps ([`STEP`]), as the city needs little more (the sure ones have 880 MiB for pieces), on the card if its use stays under the target with it, else in RAM. Room on the card is taken first; an empty one in RAM goes as soon as the card has room.
//!
//! **Gone again.** One empty large buffer on the card stays as the spare. A second one goes, as an own buffer once its released piece has rested ([`Resting`]): no ask finds it from then on, its memory goes once no view record says an address in it and the lists and submissions of then are done ([`crate::shadow::leave_memory`]), and only then its slots are free, as the card has them until then: no buffer is asked for at an address the driver has given out.
//!
//! **No room while space rests.** What the card is done with ends first ([`crate::frame::reap`]); then a new buffer is made. Only where neither the card nor the system has memory for one, or the address range is full, the piece is refused and its buffer is served from title memory (counted, and apart where space rested: `refused_while_resting`).

use std::sync::atomic::AtomicU32;
use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::BackendResult;

use super::*;
use crate::fixed::Heap;
use crate::hostmem::Place;

/// With no run of units this long left, the next large buffer is made.
const AHEAD: u32 = ((32 << 20) / UNIT) as u32;
/// The same in RAM, of which none is made that may not be needed.
const AHEAD_IN_RAM: u32 = ((8 << 20) / UNIT) as u32;
/// Large buffers of [`LARGE`] bytes any card gets whatever it has left; those after them, and all in RAM, are of [`STEP`] bytes.
const SURE: usize = 4;
pub(super) const STEP: u64 = 128 << 20;
/// An empty one has the run that is wanted ahead: else no number of them would be enough, and the thread would make them without end.
const _: () = assert!(STEP - TAIL >= AHEAD as u64 * UNIT && LARGE - TAIL >= AHEAD as u64 * UNIT);
/// From so many on, 3 GiB of them, they are large again where the card has room.
const STEPS_UP_TO: usize = 20;
/// Slots tried for a buffer before one at another card address is kept.
const TRIES: u32 = 3;
/// How long the thread waits after it made no buffer.
const QUIET_MS: u64 = 1_000;

const fn counter(name: &'static str) -> FaultCounter {
    FaultCounter::new(FaultKind::Fault, "gpu.pieces", name)
}
static NO_SLOT: FaultCounter = counter("no_slot").what("pieces refused as their address range is full; their buffers are served from title memory");
static NO_MEMORY: FaultCounter = counter("no_memory").what("buffers for pieces that neither the card nor the system had memory for; pieces with no room are served from title memory");
static CARD_REFUSED: FaultCounter = counter("card_refused").what("buffers for pieces the card had no memory for; they were made in RAM");
static IN_RAM: FaultCounter = counter("buffers_in_ram").what("buffers for pieces made in RAM, as the card had no room for them: the card reads them over the bus");
static WHILE_RESTING: FaultCounter =
    counter("refused_while_resting").what("pieces refused while the space of released ones waited for lists; their buffers are served from title memory");
static WHILE_GOING: FaultCounter =
    counter("refused_while_going").what("pieces refused while a buffer let go still had its memory, for lists or view records that name it; their buffers are served from title memory");
static SLOTS_REFUSED: FaultCounter = counter("slots_refused").what("slots of the pieces' addresses the driver refused; the next one was taken");

static MADE: AtomicU64 = AtomicU64::new(0);
static MADE_OWN: AtomicU64 = AtomicU64::new(0);
static MADE_AHEAD: AtomicU64 = AtomicU64::new(0);
static GONE: AtomicU64 = AtomicU64::new(0);
/// Bytes of buffers let go whose memory the card still has.
static GOING: AtomicU64 = AtomicU64::new(0);
/// Makings of a piece that waited for a large buffer.
static WAITED: AtomicU64 = AtomicU64::new(0);
static LONGEST_WAIT_US: AtomicU64 = AtomicU64::new(0);
static LONGEST_MAKE_US: AtomicU64 = AtomicU64::new(0);

pub(super) const SLOTS: usize = (vesuvite_gpu_abi::address_map::PIECES.len / LARGE) as usize;
/// By slot, for [`card_at`]: where the card has the slot's first byte (0: no buffer), and where its buffer ends for the title.
static ON_CARD: [[AtomicU64; 2]; SLOTS] = [const { [const { AtomicU64::new(0) }; 2] }; SLOTS];

/// Where the card has `[at, at + len)` of the pieces' addresses, if one buffer holds all of it; no lock.
#[inline]
pub(crate) fn card_at(at: u64, len: u64) -> Option<u64> {
    let from = at.wrapping_sub(RANGE[0].load(Relaxed));
    let [card, end] = ON_CARD.get((from / LARGE) as usize)?;
    let card = card.load(Ordering::Acquire);
    (card != 0 && at.checked_add(len.max(1))? <= end.load(Relaxed)).then(|| card + from % LARGE)
}

/// One buffer is made at a time.
static MAKING: Mutex<()> = Mutex::new(());
/// The driver refused [`TRIES`] slots in a row.
static REFUSES_ALL: AtomicBool = AtomicBool::new(false);
/// The same of [`BackendError::AddressRefused`], which leaves no buffer to keep: the first refusal is then the answer.
static GIVES_NONE: AtomicBool = AtomicBool::new(false);
static QUIET_UNTIL: AtomicU64 = AtomicU64::new(0);
/// The card had no memory for a buffer: it is not asked for the next [`FULL_MS`].
static CARD_FULL_UNTIL: AtomicU64 = AtomicU64::new(0);
const FULL_MS: u64 = 10_000;

/// Slots whose memory is gone, to be free from the table's next look on; a drop takes no other lock.
static FREED: Mutex<Vec<(u32, u32)>> = Mutex::new(Vec::new());
static FREED_LEN: AtomicU32 = AtomicU32::new(0);

/// A buffer of pieces: a large one (its free units) or one of its own.
pub(super) struct Buffer {
    pub(super) resource: CardBuffer,
    pub(super) place: Place,
    /// The units pieces may take of a large buffer.
    pub(super) units: u32,
    /// A large buffer's free units: first unit → units, apart.
    pub(super) free: Option<BTreeMap<u32, u32>>,
    pub(super) held: Option<Held>,
}

impl Buffer {
    fn is_empty(&self) -> bool {
        self.free.as_ref().is_some_and(|free| free.get(&0) == Some(&self.units))
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if let Some(held) = self.held.take() {
            GOING.fetch_add(held.size, Relaxed);
            crate::shadow::leave_memory(held.size, Going(held));
        }
    }
}

/// A buffer's memory and its slots, which are taken until this is dropped.
pub(super) struct Held {
    range: Option<crate::fixed::CardRange>,
    shadow: Arc<Shadow>,
    slot: u32,
    slots: u32,
    size: u64,
    place: Place,
}

impl Drop for Held {
    fn drop(&mut self) {
        // The driver has the addresses again before anyone may ask for them.
        drop(self.range.take());
        crate::hostmem::sub(crate::hostmem::Pool::Geometry as usize, self.place as usize, self.size);
        FREED.lock().unwrap_or_else(|e| e.into_inner()).push((self.slot, self.slots));
        FREED_LEN.fetch_add(1, Ordering::Release);
    }
}

/// A buffer's memory on its way out: [`GOING`].
struct Going(Held);

impl Drop for Going {
    fn drop(&mut self) {
        GOING.fetch_sub(self.0.size, Relaxed);
    }
}

/// What a making of a piece lacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lacks {
    /// A run of so many units in a large buffer.
    Units(u32),
    /// A buffer of its own of so many bytes.
    Own(u64),
}

/// The next large buffer with a run of `units`, where the card has `larges` of them: its bytes, and whether the card has room for it.
fn next_large(units: u32, larges: usize) -> (u64, Place) {
    if crate::host::now_ms() < CARD_FULL_UNTIL.load(Relaxed) {
        return (step(units), Place::Pc);
    }
    // Each takes a whole slot of the address range, however small it is.
    if larges < SURE || larges >= STEPS_UP_TO && crate::cardmem::has_room(LARGE) {
        return (LARGE, Place::Card);
    }
    let size = step(units);
    (size, if crate::cardmem::has_room(size) { Place::Card } else { Place::Pc })
}

/// The bytes of a buffer in RAM, or past the sure ones, that has a run of `units`.
fn step(units: u32) -> u64 {
    STEP.max(u64::from(units) * UNIT + TAIL).next_multiple_of(1 << 20)
}

fn us(since: Instant) -> u64 {
    since.elapsed().as_micros() as u64
}

impl State {
    /// Where a piece of `len` bytes gets its room, or what is lacking.
    pub(super) fn room(&mut self, len: u64) -> Result<(u32, u64), Lacks> {
        if len > OWN {
            return Err(Lacks::Own((len + TAIL).next_multiple_of(1 << 16)));
        }
        let n = (len / UNIT) as u32;
        let found = [Place::Card, Place::Pc].into_iter().find_map(|place| {
            let larges = self.buffers.iter_mut().filter(|(_, b)| b.place == place).filter_map(|(&slot, b)| Some((slot, b.free.as_mut()?)));
            larges.into_iter().find_map(|(slot, free)| Some((slot, take_units(free, n)?)))
        });
        found.map(|(slot, first)| (slot, u64::from(first) * UNIT)).ok_or(Lacks::Units(n))
    }

    fn larges(&self) -> impl DoubleEndedIterator<Item = &BTreeMap<u32, u32>> {
        self.buffers.values().filter_map(|b| b.free.as_ref())
    }

    fn larges_at(&self, place: Place) -> impl DoubleEndedIterator<Item = &BTreeMap<u32, u32>> {
        self.buffers.values().filter(move |b| b.place == place).filter_map(|b| b.free.as_ref())
    }

    fn has_run(&self, units: u32) -> bool {
        self.larges().rev().any(|free| free.values().rev().any(|&n| n >= units))
    }

    fn has_run_at(&self, place: Place, units: u32) -> bool {
        self.larges_at(place).rev().any(|free| free.values().rev().any(|&n| n >= units))
    }

    /// Whether the card's large buffers have no long run left: the next one may be due ([`State::due`]).
    fn is_low(&self) -> bool {
        !self.has_run_at(Place::Card, AHEAD)
    }

    /// Whether a large buffer at `place` is due.
    fn due(&self, place: Place) -> bool {
        self.is_low() && (place == Place::Card || !self.has_run(AHEAD_IN_RAM))
    }

    /// The first run of `n` free slots, taken.
    fn take_slots(&mut self, n: u32) -> Option<u32> {
        if self.taken.is_empty() {
            self.taken = vec![false; (RANGE[1].load(Relaxed) / LARGE) as usize];
        }
        if FREED_LEN.load(Ordering::Acquire) != 0 {
            for (slot, slots) in std::mem::take(&mut *FREED.lock().unwrap_or_else(|e| e.into_inner())) {
                FREED_LEN.fetch_sub(1, Relaxed);
                self.taken[slot as usize..(slot + slots) as usize].fill(false);
            }
        }
        let n = n as usize;
        let first = self.taken.windows(n).position(|run| run.iter().all(|taken| !taken))?;
        self.taken[first..first + n].fill(true);
        Some(first as u32)
    }

    /// The buffer whose first slot is `slot` answers no more asks; the caller drops it with no lock held.
    pub(super) fn take_buffer(&mut self, slot: u32) -> Option<Buffer> {
        let buffer = self.buffers.remove(&slot)?;
        let slots = buffer.held.as_ref().map_or(1, |h| h.slots);
        for [card, _] in ON_CARD.iter().skip(slot as usize).take(slots as usize) {
            card.store(0, Ordering::Release);
        }
        {
            let mut shadows = SHADOWS.write().unwrap_or_else(|e| e.into_inner());
            for entry in shadows.iter_mut().skip(slot as usize).take(slots as usize) {
                *entry = None;
            }
        }
        // Views staged there answer no more.
        let start = slot_address(slot);
        crate::descriptor::stage::changed(start, start + u64::from(slots) * LARGE);
        crate::descriptor::cardrec::memory_left(start, start + u64::from(slots) * LARGE);
        GONE.fetch_add(1, Relaxed);
        Some(buffer)
    }

    /// The last large buffer with nothing in it, if another at its place is as empty: one stays as the spare, in RAM only while the card has no long run left.
    pub(super) fn second_spare(&mut self) -> Option<Buffer> {
        let spare = |place: Place, kept: usize| {
            let empty: Vec<u32> = self.buffers.iter().filter(|(_, b)| b.place == place && b.is_empty()).map(|(&slot, _)| slot).collect();
            empty.last().copied().filter(|_| empty.len() > kept)
        };
        let gone = spare(Place::Pc, usize::from(self.is_low())).or_else(|| spare(Place::Card, 1))?;
        self.take_buffer(gone)
    }
}

/// Runs `enter` under the table's lock with room for a piece of `len` bytes, making a buffer first if there is none; what it gave. `enter` runs with no room too, each time there is none, and None is then the answer if none can be had (counted).
pub(super) fn place<R>(len: u64, mut enter: impl FnMut(&mut State, Option<(u32, u64)>) -> Option<R>) -> Option<R> {
    let mut own = None;
    let mut reaped = false;
    loop {
        let gone;
        let (lacks, rests) = {
            let mut g = state();
            let s = g.get_or_insert_with(State::default);
            gone = s.settle();
            match own.take().map_or_else(|| s.room(len), |slot| Ok((slot, 0))) {
                Ok(room) => {
                    let placed = enter(s, Some(room));
                    let low = s.is_low();
                    drop(g);
                    drop(gone);
                    if low {
                        make_ahead();
                    }
                    return placed;
                }
                Err(lacks) => {
                    enter(s, None);
                    (lacks, !s.resting.is_empty())
                }
            }
        };
        drop(gone);
        if (rests || GOING.load(Relaxed) != 0) && !std::mem::replace(&mut reaped, true) {
            crate::frame::reap();
            continue;
        }
        match lacks {
            Lacks::Units(units) => {
                let began = Instant::now();
                if !make_large(units) {
                    refused_while_resting();
                    return None;
                }
                WAITED.fetch_add(1, Relaxed);
                LONGEST_WAIT_US.fetch_max(us(began), Relaxed);
            }
            Lacks::Own(size) => {
                let made = {
                    let _making = MAKING.lock().unwrap_or_else(|e| e.into_inner());
                    let full = crate::host::now_ms() < CARD_FULL_UNTIL.load(Relaxed) || !crate::cardmem::has_room(size);
                    let place = if full { Place::Pc } else { Place::Card };
                    make_buffer(size, None, place)
                };
                if made.is_none() {
                    refused_while_resting();
                    return None;
                }
                own = made;
            }
        }
    }
}

/// A piece was refused: counted and said if released ones' space, or a whole buffer, still waits for lists, which may be why there is no room.
fn refused_while_resting() {
    let going = GOING.load(Relaxed);
    if going != 0 {
        let refused = WHILE_GOING.hit();
        if should_warn_pow2(refused) {
            tracing::warn!(going_mb = going >> 20, refused, "pieces: no room for one while the memory of a buffer let go waits for lists and view records; a buffer is served from title memory (counted; said at each count that doubles)");
        }
    }
    let (pieces, bytes, oldest) = {
        let g = state();
        let Some((s, first)) = g.as_ref().and_then(|s| Some((s, s.resting.front()?))) else { return };
        (s.resting.len(), s.rested.bytes, first.since.elapsed())
    };
    let refused = WHILE_RESTING.hit();
    if should_warn_pow2(refused) {
        tracing::warn!(pieces, bytes, oldest_ms = oldest.as_millis() as u64, refused, "pieces: no room for one while the space of released ones waits for the title's lists; a buffer is served from title memory (counted; said at each count that doubles)");
    }
}

/// Makes a large buffer unless one has a run of `units` by now. False if none can be had (counted).
fn make_large(units: u32) -> bool {
    let _making = MAKING.lock().unwrap_or_else(|e| e.into_inner());
    {
        let mut g = state();
        let s = g.get_or_insert_with(State::default);
        if s.has_run(units) {
            return true;
        }
    }
    make_next(units)
}

/// Makes the next large buffer, with a run of `units`. False if none can be had (counted).
fn make_next(units: u32) -> bool {
    let larges = state().get_or_insert_with(State::default).larges_at(Place::Card).count();
    let (size, place) = next_large(units, larges);
    make_buffer(size, Some(units), place).is_some()
}

/// A buffer of `size` bytes in the first slots free for it, entered in the table: its slot. A large one if a run of `run` units is wanted of it, else a piece's own. In RAM if `place` says so, or the card has no memory for it: a large one is then a smaller one ([`step`]). None if it cannot be made at all (said, counted).
fn make_buffer(size: u64, run: Option<u32>, place: Place) -> Option<u32> {
    let large = run.is_some();
    if place == Place::Card {
        match make_at(size, large, Place::Card) {
            Ok(slot) => return slot,
            Err(error) => {
                CARD_FULL_UNTIL.store(crate::host::now_ms() + FULL_MS, Relaxed);
                let refused = CARD_REFUSED.hit();
                if should_warn_pow2(refused) {
                    tracing::warn!(size, error, refused, "pieces: no buffer on the card for more pieces; it is made in RAM (counted; said at each count that doubles)");
                }
            }
        }
    }
    let size = run.map_or(size, step);
    match make_at(size, large, Place::Pc) {
        Ok(None) => None,
        Ok(slot) => {
            let made = IN_RAM.hit();
            if should_warn_pow2(made) {
                tracing::warn!(size, made, large, "pieces: the card has no room for more geometry; a buffer for it is in RAM, which the card reads over the bus (counted; said at each count that doubles)");
            }
            slot
        }
        Err(error) => {
            let refused = NO_MEMORY.hit();
            if should_warn_pow2(refused) {
                tracing::error!(size, error, refused, "pieces: no memory for more pieces, on the card or in RAM; without room a buffer is served from title memory (counted; said at each count that doubles)");
            }
            None
        }
    }
}

/// Whether RAM for more pieces can be had where the driver maps nothing at a chosen address: made in its real size at the front of their addresses (retrying up to [`TRIES`] slots on card-address refusal, matching [`make_at`]) and let go, before anything lies there. The error names the range.
pub fn ram_can_be_had() -> Result<(), String> {
    // No slot has an address before the title's arena is there.
    ram_can_be_had_with(vesuvite_gpu_abi::address_map::PIECES.at, |at| {
        crate::fixed::card_range(Heap::Pieces, at, STEP, MemoryKind::Shared).map(drop)
    })
}

fn ram_can_be_had_with(base: u64, mut try_at: impl FnMut(u64) -> BackendResult<()>) -> Result<(), String> {
    let mut last_at = base;
    let mut last_err = None;
    for slot in 0..u64::from(TRIES) {
        let at = base + slot * LARGE;
        match try_at(at) {
            Ok(()) => {
                if slot != 0 {
                    tracing::warn!(
                        wanted = format_args!("{base:#x}"),
                        placed = format_args!("{at:#x}"),
                        skipped = slot,
                        "pieces: startup shared-RAM probe succeeded after skipping driver-refused slot(s)"
                    );
                }
                return Ok(());
            }
            Err(BackendError::AddressRefused(error)) => {
                tracing::warn!(
                    at = format_args!("{at:#x}"),
                    len = STEP,
                    slot,
                    error,
                    "pieces: startup shared-RAM probe card address refused; trying next slot"
                );
                last_at = at;
                last_err = Some(BackendError::AddressRefused(error));
            }
            Err(error) => {
                return Err(format!("{} MiB of RAM for the title's geometry pieces at {at:#x} could not be made: {error}", STEP >> 20));
            }
        }
    }
    let error = last_err.expect("TRIES >= 1");
    Err(format!("{} MiB of RAM for the title's geometry pieces at {last_at:#x} could not be made: {error}", STEP >> 20))
}

/// [`make_buffer`] at `place`: none where the address range is full (said, counted), else why there is no memory.
fn make_at(size: u64, large: bool, place: Place) -> Result<Option<u32>, String> {
    let slots = size.div_ceil(LARGE) as u32;
    for tried in 1.. {
        let Some(slot) = state().get_or_insert_with(State::default).take_slots(slots) else {
            let refused = NO_SLOT.hit();
            if should_warn_pow2(refused) {
                tracing::error!(size, refused, "pieces: their address range is full; a buffer is served from title memory (counted; said at each count that doubles)");
            }
            return Ok(None);
        };
        let start = slot_address(slot);
        let began = Instant::now();
        let kind = if place == Place::Card { MemoryKind::Card } else { MemoryKind::Shared };
        let range = match crate::fixed::card_range(Heap::Pieces, start, size, kind).and_then(|range| zeroed(range, size, place)) {
            Ok(range) => range,
            Err(BackendError::AddressRefused(error)) if tried < TRIES && !GIVES_NONE.load(Relaxed) => {
                let refused = SLOTS_REFUSED.hit();
                tracing::error!(title = format_args!("{start:#x}"), error, size, refused, "pieces: the driver refused a slot's card address; the slot stays unused and the next one is tried (counted)");
                continue;
            }
            Err(error) => {
                state().get_or_insert_with(State::default).taken[slot as usize..(slot + slots) as usize].fill(false);
                if matches!(error, BackendError::AddressRefused(_)) && !GIVES_NONE.swap(true, Relaxed) {
                    tracing::error!(title = format_args!("{start:#x}"), %error, size, tried, "pieces: the driver refuses their card addresses and makes no buffer; from now on one address is tried for each");
                }
                return Err(error.to_string());
            }
        };
        LONGEST_MAKE_US.fetch_max(us(began), Relaxed);
        if range.card != start && tried < TRIES && !REFUSES_ALL.load(Relaxed) {
            let refused = SLOTS_REFUSED.hit();
            tracing::error!(title = format_args!("{start:#x}"), card = format_args!("{:#x}", range.card), size, refused, "pieces: the driver refused a slot's card address; the slot stays unused and the next one is tried (counted)");
            continue;
        }
        if range.card != start {
            REFUSES_ALL.store(true, Relaxed);
            let refused = Heap::Pieces.refused();
            tracing::error!(title = format_args!("{start:#x}"), card = format_args!("{:#x}", range.card), size, refused, "pieces: the driver refuses their card addresses; a buffer lies at another one (counted)");
        }
        enter_buffer(range, slot, slots, size, large, place);
        return Ok(Some(slot));
    }
    Ok(None)
}

/// `range` with zeros in all its `size` bytes: an address of a piece long gone may name any of them, and what a shader takes for a mesh's header there must not lead it off the buffer. On the card the backend zeroes it ahead of its first use.
fn zeroed(range: crate::fixed::CardRange, size: u64, place: Place) -> BackendResult<crate::fixed::CardRange> {
    if place == Place::Pc {
        let at = crate::backend::backend().and_then(|backend| backend.buffer_mapped_ptr(range.buffer)).ok_or_else(|| BackendError::Other("RAM for pieces that the CPU cannot zero".into()))?;
        // SAFETY: the buffer's own mapping, `size` bytes, which nobody else knows yet.
        unsafe { std::ptr::write_bytes(at, 0, size as usize) };
    }
    Ok(range)
}

fn enter_buffer(range: crate::fixed::CardRange, slot: u32, slots: u32, size: u64, large: bool, place: Place) {
    let (resource, start) = (range.buffer, slot_address(slot));
    if let Some(backend) = crate::backend::backend() {
        let what = if large { "large" } else { "a piece's own" };
        backend.set_buffer_debug_name(resource, &format!("pieces {start:#x}+{size:#x}, {what}{}", if place == Place::Card { "" } else { ", in RAM" }));
    }
    crate::hostmem::add(crate::hostmem::Pool::Geometry, place, size);
    let shadow = Arc::new(Shadow::pieces(resource, range.card, start, size));
    let card = range.card;
    let held = Held { range: Some(range), shadow: shadow.clone(), slot, slots, size, place };
    let mut g = state();
    let s = g.get_or_insert_with(State::default);
    {
        let mut shadows = SHADOWS.write().unwrap_or_else(|e| e.into_inner());
        for entry in shadows.iter_mut().skip(slot as usize).take(slots as usize) {
            *entry = Some(shadow.clone());
        }
    }
    for (i, [on_card, end]) in ON_CARD.iter().skip(slot as usize).take(slots as usize).enumerate() {
        end.store(start + size, Relaxed);
        on_card.store(card + i as u64 * LARGE, Ordering::Release);
    }
    crate::descriptor::stage::changed(start, start + u64::from(slots) * LARGE);
    let units = ((size - TAIL) / UNIT) as u32;
    s.buffers.insert(slot, Buffer { resource, place, units, free: large.then(|| BTreeMap::from([(0, units)])), held: Some(held) });
    if large { &MADE } else { &MADE_OWN }.fetch_add(1, Relaxed);
}

/// What the thread `vesuvite-pieces` is asked for.
#[derive(Default)]
struct Asked {
    ahead: bool,
    line: bool,
    stop: bool,
}

static ASKED: Mutex<Asked> = Mutex::new(Asked { ahead: false, line: false, stop: false });
static WORKER: Mutex<Option<std::thread::JoinHandle<()>>> = Mutex::new(None);
static ASK: Condvar = Condvar::new();

fn asked() -> std::sync::MutexGuard<'static, Asked> {
    ASKED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Asks the thread, which this starts, for what `what` sets.
fn ask(what: impl FnOnce(&mut Asked)) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    what(&mut asked());
    ASK.notify_one();
    STARTED.call_once(|| {
        match std::thread::Builder::new().name("vesuvite-pieces".into()).spawn(work) {
            Ok(worker) => *WORKER.lock().unwrap_or_else(|e| e.into_inner()) = Some(worker),
            Err(error) => tracing::error!(%error, "pieces: no thread to make their buffers ahead of need; the makings of pieces make them and wait"),
        }
    });
}

/// For the end of a process: has the thread do what it was asked, then ends and joins it; nothing asked later is done. Whether there was a thread and it ended well.
pub(super) fn join_worker() -> bool {
    asked().stop = true;
    ASK.notify_one();
    let worker = WORKER.lock().unwrap_or_else(|e| e.into_inner()).take();
    worker.is_some_and(|worker| worker.join().is_ok())
}

/// The next large buffer is made on the thread, if one is due by then.
pub(super) fn make_ahead() {
    if crate::host::now_ms() >= QUIET_UNTIL.load(Relaxed) && !asked().ahead {
        ask(|a| a.ahead = true);
    }
}

fn work() {
    loop {
        let line = {
            let mut a = asked();
            while !a.ahead && !a.line && !a.stop {
                a = ASK.wait(a).unwrap_or_else(|e| e.into_inner());
            }
            if a.stop && !a.ahead && !a.line {
                return;
            }
            std::mem::take(&mut a.line)
        };
        if line {
            say_line();
        }
        if asked().ahead {
            make_due();
            asked().ahead = false;
        }
    }
}

/// The next large buffer, if it is due.
fn make_due() {
    let _making = MAKING.lock().unwrap_or_else(|e| e.into_inner());
    let due = {
        let mut g = state();
        let s = g.get_or_insert_with(State::default);
        s.is_low().then(|| s.larges_at(Place::Card).count())
    };
    let Some(larges) = due else { return };
    let (size, place) = next_large(1, larges);
    // Each asked with no lock of the table's held.
    if state().get_or_insert_with(State::default).due(place) && make_buffer(size, Some(1), place).is_some() {
        MADE_AHEAD.fetch_add(1, Relaxed);
    } else {
        QUIET_UNTIL.store(crate::host::now_ms() + QUIET_MS, Relaxed);
    }
}

/// The memory line of every ten seconds, written by the thread.
pub(crate) fn line() {
    if RANGE[1].load(Relaxed) != 0 {
        ask(|a| a.line = true);
    }
}

/// The bytes of title memory `ranges` (start, end) cover, each byte once, and of them those in 4 KiB pages they cover whole.
fn covered(mut ranges: Vec<(usize, usize)>) -> [u64; 2] {
    const PAGE: usize = 4 << 10;
    let mut bytes = [0; 2];
    let mut add = |(from, to): (usize, usize)| {
        bytes[0] += (to - from) as u64;
        bytes[1] += (to / PAGE * PAGE).saturating_sub(from.next_multiple_of(PAGE)) as u64;
    };
    ranges.sort_unstable();
    let mut run: Option<(usize, usize)> = None;
    for (from, to) in ranges {
        run = match run {
            Some((first, end)) if from <= end => Some((first, end.max(to))),
            Some(done) => {
                add(done);
                Some((from, to))
            }
            None => Some((from, to)),
        };
    }
    run.into_iter().for_each(add);
    bytes
}

fn say_line() {
    let (larges, in_ram, owns, used, pieces, resting, rested, oldest, ranges) = {
        let g = state();
        let Some(s) = g.as_ref() else { return };
        let ranges: Vec<_> = s.pieces.values().filter(|p| p.used > 0).map(|p| (p.system, p.system + p.used)).collect();
        (s.larges().count(), s.buffers.values().filter(|b| b.place == Place::Pc).count(), s.buffers.len() - s.larges().count(), s.pieces.values().map(|p| p.len).sum::<u64>(), s.pieces.len(), s.resting.len(), s.rested, s.resting.front().map_or(Duration::ZERO, |r| r.since.elapsed()), ranges)
    };
    let [ram, whole_pages] = covered(ranges);
    let [card, pc] = {
        let held = crate::hostmem::now().pools[crate::hostmem::Pool::Geometry as usize];
        [held[Place::Card as usize], held[Place::Pc as usize]]
    };
    // Both count what two pieces share twice, `title_ram_mb` once: only the two of them compare.
    let [sum, most] = super::state::USED.now_and_most();
    let of = |c: &AtomicU64| c.load(Relaxed);
    let ms = |c: &AtomicU64| of(c) as f64 / 1e3;
    tracing::info!(
        "fixed[pieces]: buffers={larges} in_ram={in_ram} own={owns} card_mb={} ram_mb={} used_mb={} pieces={pieces} resting={resting} resting_mb={:.1} resting_most={} resting_most_mb={:.1} longest_rest_ms={:.1} made={} made_own={} made_ahead={} waited_for={} \
         longest_wait_ms={:.1} longest_make_ms={:.1} gone={} made_in_ram={} card_refused={} no_memory={} no_slot={} refused_while_resting={} refused_while_going={} going_mb={} slots_refused={} refused={} title_ram_mb={} title_ram_whole_pages_mb={} title_ram_sum_mb={} title_ram_sum_most_since_mb={}",
        card >> 20,
        pc >> 20,
        used >> 20,
        rested.bytes as f64 / f64::from(1 << 20),
        rested.most.0,
        rested.most.1 as f64 / f64::from(1 << 20),
        rested.longest.max(oldest).as_secs_f64() * 1e3,
        of(&MADE),
        of(&MADE_OWN),
        of(&MADE_AHEAD),
        of(&WAITED),
        ms(&LONGEST_WAIT_US),
        ms(&LONGEST_MAKE_US),
        of(&GONE),
        IN_RAM.get(),
        CARD_REFUSED.get(),
        NO_MEMORY.get(),
        NO_SLOT.get(),
        WHILE_RESTING.get(),
        WHILE_GOING.get(),
        of(&GOING) >> 20,
        SLOTS_REFUSED.get(),
        Heap::Pieces.elsewhere().get(),
        ram >> 20,
        whole_pages >> 20,
        sum >> 20,
        most >> 20,
    );
}

#[cfg(test)]
#[path = "buffers_tests.rs"]
pub(crate) mod tests;

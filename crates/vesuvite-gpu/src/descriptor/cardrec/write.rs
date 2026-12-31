//! View calls, copies and frees: the record at each place, and the slot of the final set it names.
//!
//! Order of a writer: its place, then whatever `within` takes, then lock C (`record::links`), which only images need. Nobody who holds a lock of `within` takes a place.

use std::sync::Arc;

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::view_record::{NULL_SLOT, NUMBERED, SLOT_MASK, TAG, UNMADE_SLOT, WORD_ADDRESS, WORD_KEY, WORD_SHAPE, WORD_SIZE, WORD_SLOT, WORD_TAG, ZEROS};

use super::census::{self, Whose};
use super::now::named_cell;
use super::places::{For, Holds, PlaceBusy, Words, Written};
use super::record::{Linked, Record, SamplerRecord, Shown, Shows, shows};
use super::report::parts::{Parts, written};
use super::report::{self, N};
use super::shared::buffers::Ready;
use super::shared::{self, CardRecords, Outside};
use super::slots::Class;
use crate::descriptor::stripes::{clear_view, read_key, read_words, store_sampler, store_view};
use crate::descriptor::{Behind, View, shader_slot, view_behind, view_of_key};
use crate::fixed::{CardAt, HeapName};
use crate::frame::Reached;
use crate::reclaim::EpochTicket;
use crate::resource::ObjectCell;

#[cfg(test)]
#[path = "write_tests.rs"]
mod write_tests;
#[path = "later.rs"]
pub(super) mod later;
#[path = "starved.rs"]
pub(super) mod starved;
#[path = "homeless.rs"]
pub(super) mod homeless;
#[cfg(test)]
#[path = "slot_write_tests.rs"]
mod slot_write_tests;

/// Samplers the final set has room for: a sampler's place in its heap is its slot.
const SAMPLERS: u32 = vesuvite_gpu_abi::MAX_SAMPLER_SLOTS;

macro_rules! faults {
    ($($name:ident = $label:literal, $what:literal;)*) => {
        $(pub(super) static $name: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.cardrec", $label).what($what);)*
        /// Their zeros show in the fault table's snapshot.
        pub(super) fn register() {
            $($name.register();)*
        }
    };
}

faults! {
    PLACE_UNKNOWN = "place_unknown", "views written outside the mapped places: their records say slot 0";
    IMAGE_UNKNOWN = "image_unknown", "views of images and ray structures written outside the mapped places: their records have no number and slot 0, until they are copied to a mapped place";
    REFUSED = "write_refused", "views the final set refused: their records say slot 0";
    CONSTANT_ODD = "constant_odd", "constant views off 16 bytes: their records show a neighbour's bytes, where today's path copies";
    SAMPLER_REWRITTEN = "sampler_rewritten", "places of a sampler heap written again with another sampler, which open lists may still read";
    SAMPLER_PAST_END = "sampler_past_end", "samplers behind the final set's last: their records say place 0";
    CONSOLE_RECORD = "console_record", "constant views the title wrote as the console's own record, before its device was ours: no reader finds a view there";
}

/// No fault: the title keeps views of buffers it has released.
pub(super) static GONE_BEHIND: FaultCounter =
    FaultCounter::new(FaultKind::Count, "gpu.cardrec", "gone_behind").what("records whose memory the card let go behind them: they say zeros and slot 0 until it has it again");

/// No fault either.
pub(super) static ENDED_BEHIND: FaultCounter =
    FaultCounter::new(FaultKind::Count, "gpu.cardrec", "ended_behind").what("records of memory whose view ended with the title's resource before their place was written again: null from then on");

fn gone_behind(handle: u64, heap: HeapName, key: u64, view: &View) {
    let count = GONE_BEHIND.hit();
    if should_warn_pow2(count) {
        tracing::info!(heap = heap.name(), handle = format_args!("{handle:#x}"), key = format_args!("{key:#x}"), ?view, count, "view records: the memory of a record goes, it says zeros from now on (counted; said at each count that doubles)");
    }
}

fn fault(counter: &'static FaultCounter, handle: u64, detail: &dyn std::fmt::Debug) {
    let count = counter.hit();
    if should_warn_pow2(count) {
        tracing::error!(fault = counter.name(), handle = format_args!("{handle:#x}"), ?detail, count, "view records: a view the card will not read as the title wrote it (counted; said at each count that doubles)");
    }
}

/// How a buffer view reads its memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Constants,
    Raw,
    Structured,
    Typed,
}

impl Kind {
    /// Of a view that shows memory.
    pub(super) fn of(view: &View) -> Self {
        let words: &[u32] = match view {
            View::Shader(_, Some(words)) | View::Unordered(_, _, Some(words)) => words,
            View::Placed(_, _, words) => words,
            _ => return Self::Constants,
        };
        // Format, and in both forms the flags, whose first bit asks for raw bytes.
        match (words[0], words[8] & 1) {
            (_, 1) => Self::Raw,
            (0, _) => Self::Structured,
            _ => Self::Typed,
        }
    }

    pub(super) const fn class(self) -> Class {
        match self {
            Self::Typed => Class::Pair,
            _ => Class::Single,
        }
    }

    const fn count(self) -> N {
        match self {
            Self::Constants => N::Constants,
            Self::Raw => N::Raw,
            Self::Structured => N::Structured,
            Self::Typed => N::Typed,
        }
    }
}

/// Whether `view`, of memory, has a pair of slots.
#[cfg(test)]
pub(super) fn test_typed(view: &View) -> bool {
    Kind::of(view) == Kind::Typed
}

/// Memory the card has nowhere: its size without a slot, which no reader takes for a view. It names the zeros, never the title's address: shaders read by the address with no look at the rest, and nothing may lie there.
fn not_final(shown: Shown, key: u64) -> Record {
    Record::memory(shown, crate::fixed::zeros_card(), NULL_SLOT, key)
}

/// Constants at their final card address, in a heap no shader sees: shaders read them by address there, and a bind makes the few slots its shaders ask for. A copy into the view heap gets a slot, since a shader finds that record by itself.
fn without_a_slot(shown: Shown, card: u64, key: u64) -> Record {
    let record = Record::memory(shown, card, UNMADE_SLOT, key);
    // Past the record's limits (said there).
    if record.words()[WORD_SLOT] & SLOT_MASK == UNMADE_SLOT { record } else { not_final(shown, key) }
}

/// Names a view whose memory the card has nowhere yet, each address once: whether that memory gets a place on the card later is told by the copies' own lines.
fn name_not_final(place: u32, view: &View, shown: Shown, heap: HeapName) {
    const MOST: usize = 128;
    static SAID: std::sync::Mutex<std::collections::BTreeSet<u64>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() < MOST && said.insert(shown.at) {
        let (at, writes) = (format_args!("{:#x}", shown.at), matches!(view, View::Unordered(..) | View::Placed(true, ..)));
        tracing::info!(at, size = shown.size, stride = shown.stride, heap = heap.name(), kind = ?Kind::of(view), writes, place, "view records: the card has a view's memory nowhere yet (the first {MOST} addresses)");
    }
}

/// The record of a view with no place of its own.
fn unplaced(shown: &Shows, key: u64) -> Record {
    match *shown {
        Shows::Memory(shown) => not_final(shown, key),
        Shows::Image | Shows::Structure(_) => Record::image(Linked::NULL, key),
        Shows::Null | Shows::Sampler => Record::null(key),
    }
}

/// Whether `record` shows memory that no slot shows yet.
fn names_no_slot(record: &Words) -> bool {
    key_in(record).is_some() && record[WORD_SIZE] != 0 && record[WORD_SHAPE] & NUMBERED == 0 && record[WORD_SLOT] & SLOT_MASK == NULL_SLOT
}

/// Whether `record` is of constants whose slot nobody made.
fn slot_unmade(record: &Words) -> bool {
    record[WORD_SIZE] != 0 && record[WORD_SHAPE] & NUMBERED == 0 && record[WORD_SLOT] & SLOT_MASK == UNMADE_SLOT
}

/// Whether `record` names memory that may go or move while it stands: a copy of the layer's, or the title's own that the card may let go.
fn may_move(record: &Words) -> bool {
    let address = u64::from(record[WORD_ADDRESS + 1]) << 32 | u64::from(record[WORD_ADDRESS]);
    record[WORD_SIZE] != 0 && record[WORD_SHAPE] & NUMBERED == 0 && crate::fixed::may_go(address)
}

/// The key of a view's record, `None` without one.
pub(super) fn key_in(record: &Words) -> Option<u64> {
    (record[WORD_TAG] == TAG).then(|| u64::from(record[WORD_KEY + 1]) << 32 | u64::from(record[WORD_KEY]))
}

/// Stores the record of `view`, whose key is `key`, at `handle`. `within` runs the store once, under locks it takes itself.
pub(in crate::descriptor) fn view(handle: u64, view: &View, key: u64, within: impl FnOnce(&mut dyn FnMut())) {
    let shown = shows(view);
    if shown == Shows::Sampler {
        return within(&mut || sampler(shared::set(), handle, view, key));
    }
    match shared::all() {
        Some(all) => all.view(handle, view, shown, key, within),
        None => {
            let _call = census::call(Whose::Unknown, view, &shown);
            unknown(handle, &shown, key, within);
        }
    }
}

fn unknown(handle: u64, shown: &Shows, key: u64, within: impl FnOnce(&mut dyn FnMut())) {
    fault(if matches!(shown, Shows::Image | Shows::Structure(_)) { &IMAGE_UNKNOWN } else { &PLACE_UNKNOWN }, handle, shown);
    let record = unplaced(shown, key);
    within(&mut || store_view(handle, record.words()));
}

/// Copies the record at `from` to `to`, both places of views.
pub(in crate::descriptor) fn copy_view(from: u64, to: u64) {
    report::add(N::Copies, 1);
    match shared::all() {
        Some(all) => all.copy(from, to),
        None => copy_unknown(from, to),
    }
}

/// A place nobody counts names no slot.
fn copy_unknown(from: u64, to: u64) {
    let mut record: Words = read_words(from);
    if key_in(&record).is_some() {
        let numbered = record[WORD_SHAPE] & NUMBERED != 0;
        fault(if numbered { &IMAGE_UNKNOWN } else { &PLACE_UNKNOWN }, to, &"a copy");
        record[WORD_SLOT] &= !SLOT_MASK;
        if numbered {
            // The number would not know this place, and may be another view's later.
            record[WORD_SIZE] = 0;
        }
    }
    store_view(to, record);
}

/// Copies the record at `from` to `to`, both places of samplers. The slot is the place, so the sampler goes into the set again.
pub(in crate::descriptor) fn copy_sampler(from: u64, to: u64) {
    let [tag, low, high] = read_key(from, true);
    let key = u64::from(high) << 32 | u64::from(low);
    match view_of_key(key).filter(|_| tag == TAG) {
        Some(view) => sampler(shared::set(), to, &view, key),
        None => store_sampler(to, read_words(from)),
    }
}

/// Stores the record of sampler `view` at `handle`, and shows it at that place of the final set.
fn sampler(set: Option<&dyn Outside>, handle: u64, view: &View, key: u64) {
    report::add(N::Samplers, 1);
    let place = shader_slot(handle).map(|(_, place)| place);
    let slot = match place {
        Some(place) if place < SAMPLERS => {
            let [tag, low, high] = read_key(handle, true);
            let was = (tag == TAG).then_some(u64::from(high) << 32 | u64::from(low));
            if was.is_some_and(|was| was != key) {
                fault(&SAMPLER_REWRITTEN, handle, view);
            }
            if was != Some(key)
                && let Some(set) = set
                && !set.show_sampler(place, view)
            {
                fault(&REFUSED, handle, view);
            }
            place
        }
        Some(place) => {
            fault(&SAMPLER_PAST_END, handle, &place);
            NULL_SLOT
        }
        // No shader sees this heap; a copy into one that shaders see gets its own.
        None => NULL_SLOT,
    };
    store_sampler(handle, SamplerRecord::new(slot, key).words());
}

/// The title freed the view at `handle`: its record goes, the card keeps what it shows until [`given_back`].
pub(crate) fn freed(handle: u64) {
    match shared::all() {
        Some(all) => all.freed(handle),
        None => clear_view(handle),
    }
}

/// No list can name the freed place at `handle` any more, and the title's pool is about to have it.
pub(crate) fn given_back(handle: u64) {
    if let Some(all) = shared::all() {
        all.given_back(handle);
    }
}

/// The title is about to write a console record at `handle` itself.
pub(crate) fn console_record(handle: u64) {
    fault(&CONSOLE_RECORD, handle, &"by the title");
    if let Some(all) = shared::all()
        && let Some(place) = all.places.find(handle)
    {
        all.emptied(place);
    } else {
        clear_view(handle);
    }
}

impl CardRecords {
    pub(super) fn view(&self, handle: u64, view: &View, shown: Shows, key: u64, within: impl FnOnce(&mut dyn FnMut())) {
        let place = self.places.find(handle);
        let whose = place.map_or(Whose::Unknown, |place| if place < self.places.first_cpu() { Whose::ViewHeap } else { Whose::Contexts });
        let context = whose == Whose::Contexts && matches!(shown, Shows::Memory(_));
        if context {
            written(key, matches!(view, View::Constant(..)));
        }
        let _call = census::call(whose, view, &shown);
        let parts = if context { Parts::due() } else { Parts::NONE };
        match place {
            Some(place) => {
                self.places.note_thread(place);
                // The title's call: the object is sure to live.
                let cell = if shown == Shows::Image { named_cell(view) } else { None };
                let ready = self.ready(place, view, &shown, key);
                #[cfg(test)]
                super::record::links::stops::at(super::record::links::stops::Stop::CopyLooked, None);
                let busy = parts.time(N::PlaceNanos, || self.places.take_for(place, For::View));
                self.put(busy, handle, view, shown, cell, key, ready.as_ref(), parts, within)
            }
            None => unknown(handle, &shown, key, within),
        }
    }

    /// [`Self::put`] of a view found by its key, with nothing of the title's held.
    /// `ready`: made of the record before the place was taken.
    fn put_behind(&self, busy: PlaceBusy<'_>, handle: u64, Behind { view, shows, cell }: Behind, key: u64, ready: Option<&Ready>) {
        self.put(busy, handle, &view, shows, cell, key, ready, Parts::NONE, |store| store());
    }

    /// `cell`: of an image, its object's. Follows no pointer in `view`.
    #[allow(clippy::too_many_arguments)]
    fn put(&self, busy: PlaceBusy<'_>, handle: u64, view: &View, shown: Shows, cell: Option<Arc<ObjectCell>>, key: u64, ready: Option<&Ready>, parts: Parts, within: impl FnOnce(&mut dyn FnMut())) {
        let (record, slot, pending) = match shown {
            Shows::Memory(shown) => {
                let _timed = report::timed();
                let kind = Kind::of(view);
                report::add(kind.count(), 1);
                if kind == Kind::Constants && !(shown.at.is_multiple_of(16) && matches!(view, View::Constant(_, size) if size.is_multiple_of(16))) {
                    fault(&CONSTANT_ODD, handle, view);
                }
                let card_at = self.card_of(busy.place(), shown);
                let (record, slot) = match card_at {
                    CardAt::Final(card) | CardAt::Copy(card) => {
                        if let Holds::Buffer(slot @ 1..) = busy.was()
                            && read_words(handle) == Record::memory(shown, card, slot, key).words()
                        {
                            report::add(N::Kept, 1);
                            let dropped = self.on_put_kept(&busy, view, shown, card_at, key, ready);
                            // The same bytes: the card has them, and the place holds the slot as before.
                            within(&mut || parts.time(N::RecordNanos, || store_view(handle, Record::memory(shown, card, slot, key).words())));
                            drop(busy);
                            drop(dropped);
                            return;
                        }
                        if kind == Kind::Constants && matches!(card_at, CardAt::Final(_)) && busy.place() >= self.places.first_cpu() {
                            report::add(N::Unmade, 1);
                            (without_a_slot(shown, card, key), NULL_SLOT)
                        } else {
                            self.in_a_slot((busy.place(), handle), view, shown, card, matches!(card_at, CardAt::Copy(_)), kind.class(), key)
                        }
                    }
                    CardAt::NotMoved(heap) => {
                        report::not_final(heap);
                        name_not_final(busy.place(), view, shown, heap);
                        (not_final(shown, key), NULL_SLOT)
                    }
                };
                let pending = self.prepare_put_memory(busy.place(), view, shown, card_at, slot, key, ready);
                (record, slot, pending)
            }
            // Of a structure too what it shows may change: it is built again, and may move.
            Shows::Image | Shows::Structure(_) => {
                report::add(if shown == Shows::Image { N::Images } else { N::Structures }, 1);
                let dropped = self.on_put_linked(&busy);
                let was = self.link(busy, handle, view, cell, key, within);
                drop(dropped);
                return self.let_go(was);
            }
            Shows::Null | Shows::Sampler => {
                report::add(N::Nulls, 1);
                (Record::null(key), NULL_SLOT, self.prepare_put_clear(busy.place()))
            }
        };
        let (mut busy, mut pending, mut was, mut dropped) = (Some(busy), Some(pending), Holds::Empty, None);
        within(&mut || {
            if let Some(busy) = busy.take() {
                if let Some(pending) = pending.take() {
                    dropped = self.on_put_replace(&busy, pending);
                }
                was = parts.time(N::RecordNanos, || self.replace(busy, Written::Buffer(slot), || store_view(handle, record.words())));
            }
        });
        drop(dropped);
        parts.time(N::LetGoNanos, || self.let_go(was));
    }

    /// The card address of `shown`, of the view at `place`; else the heap that is not where it stays.
    fn card_of(&self, place: u32, shown: Shown) -> CardAt {
        let mut answer = self.outside.card_of(shown.at, shown.size);
        if !matches!(answer, CardAt::Final(_)) || crate::fixed::may_go(shown.at) {
            self.unmoved.note(place, shown.at);
            // Moved since the first question: whoever moved it did not find the note.
            answer = self.outside.card_of(shown.at, shown.size);
            if !matches!(answer, CardAt::Final(_)) {
                self.unmoved.nowhere(place, shown.at);
            }
        }
        if matches!(answer, CardAt::Copy(_)) {
            report::add(N::CopyAnswers, 1);
        }
        answer
    }

    /// The record of `shown` at `card` with a slot of its own, and that slot, whose one use is the caller's.
    fn in_a_slot(&self, (place, handle): (u32, u64), view: &View, shown: Shown, card: u64, in_a_copy: bool, class: Class, key: u64) -> (Record, u32) {
        let slot = self.take_slot(class);
        if slot == NULL_SLOT {
            self.starves(place, view, class, key);
        }
        super::at_bind::memory_in(slot, view, in_a_copy);
        let shows = slot != NULL_SLOT
            && match class {
                Class::Single => self.outside.show_buffer(slot, card, shown.size),
                Class::Pair => self.outside.show_typed(slot, view),
            };
        if !shows {
            if slot != NULL_SLOT {
                fault(&REFUSED, handle, view);
                self.slots.let_go(slot);
            }
            return (not_final(shown, key), NULL_SLOT);
        }
        let record = Record::memory(shown, card, slot, key);
        // Past the record's limits (said there): nobody names the slot, and no reader takes it for a null view.
        if record.words()[WORD_SLOT] == NULL_SLOT {
            self.slots.let_go(slot);
            return (not_final(shown, key), NULL_SLOT);
        }
        (record, slot)
    }

    /// [`Self::ready_behind`] for the record at `place`, to be written there again.
    fn ready_now(&self, place: u32) -> Option<Ready> {
        // An empty place's heap may have ended.
        (place < self.places.sent()).then(|| self.ready_behind(place, &read_words(self.places.handle(place))))?
    }

    /// The record at `place` goes for good, past any wait: nobody but lists that copied it needs it.
    pub(super) fn emptied(&self, place: u32) {
        let handle = self.places.handle(place);
        let busy = self.places.take(place);
        let dropped = self.on_emptied(&busy);
        let was = self.replace(busy, Written::Empty, || clear_view(handle));
        drop(dropped);
        self.let_go(was);
    }

    /// What a place held before its writer. A number was taken off the place under lock C, before the record's store.
    fn let_go(&self, was: Holds) {
        match was {
            Holds::Empty | Holds::Number(_) => {}
            Holds::Buffer(slot) | Holds::Held(slot) => self.slots.let_go(slot),
        }
    }

    pub(in crate::descriptor::cardrec) fn copy(&self, from: u64, to: u64) {
        let (Some(to_place), source) = (self.places.find(to), self.places.find(from)) else {
            return copy_unknown(from, to);
        };
        let before: Words = read_words(from);
        let anew = |record: &Words| names_no_slot(record) || may_move(record) || to_place < self.places.first_cpu() && slot_unmade(record);
        let ready = if source.is_none_or(|source| source >= self.places.sent()) || anew(&before) { self.ready_behind(to_place, &before) } else { None };
        let (source, mut target) = match source {
            Some(source) => match self.places.take_two(source, to_place) {
                Some((source, target)) => (Some(source), target),
                None => return,
            },
            None => (None, self.places.take_for(to_place, For::CopyTarget)),
        };
        let mut record: Words = read_words(from);
        let mut counted = source.as_ref().map_or(Written::Empty, |source| source.was().copied());
        let mut linked_dropped = None;
        if let Written::Number(number) = counted {
            if let Some(key) = key_in(&record).filter(|_| record[WORD_SIZE] == number) {
                linked_dropped = self.on_copy_linked(&target);
                match self.link_copy(number, key, target, to) {
                    Ok(was) => {
                        drop(source);
                        drop(linked_dropped);
                        return self.let_go(was);
                    }
                    Err(back) => target = back,
                }
            }
            // Not the record that was linked: the title stored another one past every device call.
            counted = Written::Empty;
        }
        if let Some(key) = key_in(&record)
            && (counted == Written::Empty || anew(&record))
        {
            // Written anew: a record nobody counted, as the title's own table fills leave them, constants that get their slot in the view heap, and one whose memory moves or may go: only a place noted for itself is found when it does. The source's note may be taken already, so the target asks and notes for itself.
            drop(source);
            if let Some(behind) = view_behind(key) {
                self.put_behind(target, to, behind, key, ready.as_ref());
                drop(linked_dropped);
                return;
            }
            // The view has ended: today's readers find its key and nothing behind it.
            let dropped = self.on_copy_ended(&target);
            let was = self.replace(target, Written::Buffer(NULL_SLOT), || store_view(to, Record::null(key).words()));
            drop((linked_dropped, dropped));
            return self.let_go(was);
        }
        let mut now = counted;
        if let Written::Buffer(slot) = counted
            && !self.slots.share(slot)
        {
            // Said there. The copy keeps its view for today's path.
            (record[WORD_SLOT], now) = (record[WORD_SLOT] & !SLOT_MASK, Written::Buffer(NULL_SLOT));
        }
        let dropped = self.on_copy_fast(source.as_ref(), &target, counted, &record, ready.as_ref());
        let was = self.replace(target, now, || store_view(to, record));
        drop(source);
        drop((linked_dropped, dropped));
        self.let_go(was);
    }

    pub(super) fn freed(&self, handle: u64) {
        match self.places.find(handle) {
            Some(place) => {
                let busy = self.places.take_for(place, For::Freed);
                self.on_freed(&busy);
                self.free_place(busy, || clear_view(handle));
            }
            None => clear_view(handle),
        }
    }

    pub(super) fn given_back(&self, handle: u64) {
        let Some(place) = self.places.find(handle) else { return };
        let busy = self.places.take_for(place, For::GivenBack);
        // A place the title freed has no record. One that has a key was used again, and is held for lists that may pick it ([`Self::keep_for_picks`]): its view stands.
        if key_in(&read_words(handle)).is_none() && matches!(busy.was(), Holds::Held(_)) {
            let dropped = self.on_given_back(&busy);
            let slot = busy.give_back();
            drop(dropped);
            if let Some(slot) = slot {
                self.slots.let_go(slot);
            }
        }
    }

    /// The heaps of the records that have a size and no slot now: for the report. A place someone has right now is left out.
    pub(super) fn homeless(&self) -> Vec<HeapName> {
        self.homeless_below(u32::MAX)
    }

    /// [`Self::homeless`] of the places shaders may pick by index.
    pub(super) fn homeless_in_view_heap(&self) -> Vec<HeapName> {
        self.homeless_below(self.places.first_cpu())
    }

    fn homeless_below(&self, end: u32) -> Vec<HeapName> {
        // Taken before it is read: the heap of a place that holds something has not ended.
        let homeless = |place: u32| {
            self.places.try_take(place).is_some_and(|busy| {
                let homeless = matches!(busy.was(), Holds::Buffer(_)) && names_no_slot(&read_words(self.places.handle(place)));
                if !homeless {
                    self.unmoved.settled(place);
                }
                homeless
            })
        };
        let noted = self.unmoved.all_nowhere().into_iter().filter(|&(place, _)| place < end);
        noted.filter(|&(place, _)| homeless(place)).map(|(_, at)| HeapName::of(at)).collect()
    }

    /// The view of `record`, at the place `busy`, has ended with the title's resource, and its memory may go next: today's readers find its key and nothing behind it, and so do the card's.
    fn ended(&self, busy: PlaceBusy<'_>, handle: u64, record: &Words, key: u64, ticket: EpochTicket) {
        if record[WORD_SIZE] == 0 {
            return;
        }
        report::add(N::Moved, 1);
        ENDED_BEHIND.hit();
        let _writing = crate::tablefill::writing(handle, 32);
        if self.picked_later(busy.place(), record) {
            return self.keep_for_picks(busy, handle, key, ticket);
        }
        let dropped = self.on_ended_null(&busy);
        let was = self.replace(busy, Written::Buffer(NULL_SLOT), || store_view(handle, Record::null(key).words()));
        drop(dropped);
        self.let_go(was);
    }

    /// Writes the records of memory that moved since the last call again: the submit thread's. `ticket` waits for the lists of now, `reached` is what is done. Whether the card keeps old records for lists.
    pub(super) fn answer_moved(&self, ticket: impl Fn() -> EpochTicket, reached: &Reached) -> bool {
        self.picks_over(reached);
        for place in self.unmoved.take() {
            self.homeless.asks_again(place);
            let ready = self.ready_now(place);
            let busy = self.places.take_for(place, For::Moved);
            if !matches!(busy.was(), Holds::Buffer(_)) {
                continue;
            }
            // Only now: an empty place's heap may have ended.
            let handle = self.places.handle(place);
            let record = read_words(handle);
            let Some(key) = key_in(&record) else { continue };
            let Some(behind) = view_behind(key) else {
                self.ended(busy, handle, &record, key, ticket());
                continue;
            };
            let shown = behind.shows;
            // Told for another reason, as most ranges are: it waits on.
            if let Shows::Memory(memory) = shown
                && names_no_slot(&record)
                && matches!(self.card_of(place, memory), CardAt::NotMoved(_))
            {
                continue;
            }
            if let Shows::Memory(memory) = shown
                && !names_no_slot(&record)
                && let CardAt::NotMoved(heap) = self.card_of(place, memory)
            {
                gone_behind(handle, heap, key, &behind.view);
                if self.picked_later(place, &record) {
                    report::add(N::Moved, 1);
                    let _writing = crate::tablefill::writing(handle, 32);
                    self.keep_for_picks(busy, handle, key, ticket());
                    continue;
                }
            }
            report::add(N::Moved, 1);
            // A persistent table changes, as by a device call: its next version has the new bytes.
            let _writing = crate::tablefill::writing(handle, 32);
            self.put_behind(busy, handle, behind, key, ready.as_ref());
        }
        self.keeps_for_picks()
    }
}

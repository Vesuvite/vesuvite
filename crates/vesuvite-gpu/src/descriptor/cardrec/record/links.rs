//! Lock C: which image each number shows, at which places it stands, and under which keys it is listed (`step2-spec.md` 3.3).
//!
//! In one hold a writer works out the answer, lists the number, stores its word, the record and the place's entry, and marks the place. A question lists the number under a state's key before it reads the state, and a change is noted after its state is written: so whatever changes after a question finds the number listed when [`CardRecords::work_off`] takes the key.
//!
//! Order of locks: places, today's locks of the callers, C. Under C one at a time: those of [`now`], a thread's free slots, the queue of keys. Whoever holds one of these never asks for C. Nothing is dropped under C that may end an image ([`Links::spent`]).

use std::sync::{Arc, MutexGuard};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_core::invariant_failed;
use vesuvite_gpu_abi::view_record::{LAST_HALF, NULL_SLOT, NUMBERED, SLOT_MASK, WORD_SHAPE, WORD_SIZE};

use super::{Linked, Record};
use crate::descriptor::View;
use crate::descriptor::cardrec::census;
use crate::descriptor::cardrec::now::{Key, Look, Now, ShownId, ShownImage, TextureId, Why, now};
use crate::descriptor::cardrec::numbers::{NOT_MADE, NULL_NUMBER, Number, Numbers, moment};
use crate::descriptor::cardrec::places::{Holds, Place, PlaceBusy, Written};
use crate::descriptor::cardrec::report::parts::timed;
use crate::descriptor::cardrec::report::{self, N};
use crate::descriptor::cardrec::shared::CardRecords;
use crate::descriptor::cardrec::slots::{Class, Ending, FreeQueue, Freed};
use crate::descriptor::stripes::{read_words, store_slot, store_view};
use crate::frame::Reached;
use crate::host::FastMap;
use crate::reclaim::EpochTicket;
use crate::resource::{CellId, CellImage, ObjectCell};
use crate::rt::Top;
use crate::texevents::Hosted;

pub(in crate::descriptor::cardrec) mod nulls;
pub(in crate::descriptor::cardrec) mod kept;
mod round;
mod starved;
pub(in crate::descriptor::cardrec) mod unshown;
#[cfg(test)]
pub(crate) mod stops;
#[cfg(test)]
mod links_tests;

/// A hold of C ends once it touched this many: a key can have hundreds of numbers, and a burst of keys must not stop the recording threads.
const TOUCHED: usize = 64;

/// A key a number is listed under, and where in its list.
struct Listed {
    key: Key,
    at: u32,
}

/// What the last question about a number was answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Last {
    Shown,
    /// An image no slot shows: the set is full, or refused the view. Said there.
    NoSlot(ShownId),
    /// `texture`'s copy is not queued; since the title's frame `since`, and whether that was said to be long.
    Kept { texture: TextureId, since: u64, said: bool },
    NotMade,
    Gone(Why),
}

/// What is known of a number while a place has it.
struct Node {
    view: View,
    key: u64,
    /// The object the view names by pointer. The number holds no pointer of the title.
    cell: Option<Arc<ObjectCell>>,
    last: Last,
    /// Empty: no place has the number.
    places: Vec<Place>,
    keys: Vec<Listed>,
    /// Of the numbers linked so far, the how manieth: another for each life of a number.
    life: u64,
    /// In [`Links::cold`], or counted from there.
    null_noted: bool,
    /// Counted as null, and what as ([`nulls`]).
    null_told: Option<nulls::Told>,
}

impl Default for Node {
    fn default() -> Self {
        Self { view: View::Constant(0, 0), key: 0, cell: None, last: Last::NotMade, places: Vec::new(), keys: Vec::new(), life: 0, null_noted: false, null_told: None }
    }
}

/// What a slot shows, kept until the slot is free. `view` is the one it was made for.
struct InSlot {
    image: ShownImage,
    view: View,
    key: u64,
}

/// Why an image has no slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NoSlot {
    Full,
    /// By the set; said there.
    Refused,
}

/// What a hold is done with, to be dropped after it.
#[allow(dead_code)]
enum Spent {
    Image(ShownImage),
    Cell(CellImage),
    Event(Arc<Hosted>),
}

/// What lock C guards.
pub(in crate::descriptor::cardrec) struct Links {
    queue: FreeQueue,
    numbers: Numbers,
    nodes: Vec<Node>,
    lives: u64,
    /// By key, the numbers whose answers rest on it. No list is empty.
    lists: FastMap<Key, Vec<Number>>,
    /// By place of a number, where it stands in the number's `places`.
    at: FastMap<Place, u32>,
    /// By slot of an image.
    shown: FastMap<u32, InSlot>,
    /// Those of `shown` that show a ray structure.
    structures: std::collections::BTreeSet<u32>,
    /// The slot made last for an image and a view's key.
    slot_of: FastMap<(ShownId, u64), u32>,
    /// The numbers still to ask for the key taken last, and whether that key still counts as not done.
    rest: Vec<Number>,
    open: bool,
    /// The keys looked at by the question under way.
    asked: Vec<Key>,
    /// Dropped by the submit thread at its next point 1, past C: the last use of an image takes the submit lock.
    spent: Vec<Spent>,
    round: round::Round,
    /// Views that show the picture before.
    kept: kept::Since,
    /// Numbers a place of the title's view heap got while nobody had made their image, with their lives, until a submission with a list that picks by index looks at them ([`nulls`]).
    cold: Vec<(Number, u64)>,
    /// How many `cold` has when those that went or got their image are struck off.
    cold_sweep: usize,
    /// Numbers of images no slot was left for ([`starved`]).
    starved: std::collections::BTreeSet<u32>,
    /// A test stored a wrong state by hand.
    #[cfg(test)]
    planted: bool,
}

impl Links {
    pub(in crate::descriptor::cardrec) fn new(numbers: Numbers) -> Self {
        Self {
            queue: FreeQueue::default(),
            numbers,
            nodes: Vec::new(),
            lives: 0,
            lists: FastMap::default(),
            at: FastMap::default(),
            shown: FastMap::default(),
            structures: Default::default(),
            slot_of: FastMap::default(),
            rest: Vec::new(),
            open: false,
            asked: Vec::new(),
            spent: Vec::new(),
            round: round::Round::default(),
            cold: Vec::new(),
            cold_sweep: nulls::COLD,
            kept: Default::default(),
            starved: Default::default(),
            #[cfg(test)]
            planted: false,
        }
    }

    fn node(&self, number: Number) -> Option<&Node> {
        self.nodes.get(number.0 as usize).filter(|node| !node.places.is_empty())
    }

    /// The slot `number` shows, without the question whether it is made.
    fn slot(&self, number: Number) -> u32 {
        self.numbers.word(number) & SLOT_MASK
    }

    /// Asks which image `number` shows, and has it listed under every key the answer rests on, and no other.
    fn question(&mut self, number: Number) -> Now {
        let Self { nodes, lists, asked, spent, .. } = self;
        let Node { view, cell, keys, .. } = &mut nodes[number.0 as usize];
        asked.clear();
        let mut list = |key: Key| {
            if asked.contains(&key) {
                return;
            }
            asked.push(key);
            if keys.iter().all(|listed| listed.key != key) {
                let numbers = lists.entry(key).or_default();
                keys.push(Listed { key, at: numbers.len() as u32 });
                numbers.push(number);
            }
        };
        let mut look = Look::new(&mut list);
        let answer = now(view, cell.as_ref(), &mut look);
        spent.extend(look.spent.drain(..).map(Spent::Cell));
        for i in (0..nodes[number.0 as usize].keys.len()).rev() {
            if !self.asked.contains(&self.nodes[number.0 as usize].keys[i].key) {
                self.unlist(number, i);
            }
        }
        answer
    }

    /// Takes `number` off the list of the `i`-th of its keys.
    fn unlist(&mut self, number: Number, i: usize) {
        let Listed { key, at } = self.nodes[number.0 as usize].keys.swap_remove(i);
        let numbers = self.lists.get_mut(&key).expect("a number's key has a list");
        let gone = numbers.swap_remove(at as usize);
        debug_assert_eq!(gone, number);
        match numbers.get(at as usize) {
            Some(moved) => {
                let listed = self.nodes[moved.0 as usize].keys.iter_mut().find(|listed| listed.key == key);
                listed.expect("a listed number knows its key").at = at;
            }
            None if numbers.is_empty() => {
                self.lists.remove(&key);
            }
            None => {}
        }
    }

    /// A slot that shows `image` through `number`'s view, with one use for the caller; the null slot if there is none (said).
    fn slot_for(&mut self, all: &CardRecords, number: Number, image: ShownImage) -> u32 {
        let Node { view, key, life, .. } = &self.nodes[number.0 as usize];
        let (view, key, life) = (view.clone(), *key, *life);
        let state = self.numbers.state(number);
        let slot = self.slot_showing(all, &view, key, image);
        // What is freed for want of a slot are slots, and numbers whose last place is gone: `number` has a place, or was made in this hold and is in no queue.
        let node = &self.nodes[number.0 as usize];
        debug_assert_eq!((node.key, node.life, self.numbers.state(number)), (key, life, state), "{number:?} was freed while it was asked for");
        match slot {
            Ok(slot) => slot,
            Err(NoSlot::Full) => {
                self.starves(number);
                NULL_SLOT
            }
            Err(NoSlot::Refused) => NULL_SLOT,
        }
    }

    /// A slot that shows `image` through `view`, whose key is `key`, with one use for the caller: the one that shows it already, or another.
    fn slot_showing(&mut self, all: &CardRecords, view: &View, key: u64, image: ShownImage) -> Result<u32, NoSlot> {
        let named = (image.id(), key);
        if let Some(&slot) = self.slot_of.get(&named)
            && self.shown.get(&slot).is_some_and(|there| there.image.same_view(&image))
            && self.queue.take_up(all.slots, slot)
        {
            // Not the image's last use: the slot keeps another.
            return Ok(slot);
        }
        let mut slot = all.outside.take(Class::Single);
        if slot == NULL_SLOT && self.free_for_one(all) {
            slot = all.outside.take(Class::Single);
        }
        if slot == NULL_SLOT {
            self.spent.push(Spent::Image(image));
            return Err(NoSlot::Full);
        }
        // Before anyone can learn the slot.
        all.slots.shows_image(slot);
        all.fills[slot as usize].store(image.fill_may_wait(), std::sync::atomic::Ordering::Release);
        crate::descriptor::cardrec::at_bind::image_in(slot, &image, view);
        if !report::SHOWN.time(|| all.outside.show_image(slot, &image)) {
            refused(view);
            all.slots.let_go(slot);
            self.spent.push(Spent::Image(image));
            return Err(NoSlot::Refused);
        }
        image.note_shown(view);
        report::add(N::ImageSlots, 1);
        crate::descriptor::cardrec::named::shows_image(slot, key);
        if matches!(image, ShownImage::Structure(_)) {
            self.structures.insert(slot);
        }
        self.shown.insert(slot, InSlot { image, view: view.clone(), key });
        self.slot_of.insert(named, slot);
        Ok(slot)
    }

    /// Stores what `answer` says in `number`'s word.
    fn tell(&mut self, all: &CardRecords, number: Number, answer: Now) {
        self.fed(number);
        let frame = crate::frame::current();
        let last = match answer {
            Now::Show(image) => {
                let id = image.id();
                let slot = self.slot_for(all, number, image);
                self.numbers.show(number, slot, all.slots);
                if slot == NULL_SLOT { Last::NoSlot(id) } else { Last::Shown }
            }
            Now::Keep(hosted) => {
                self.numbers.keep(number);
                let texture = TextureId::of(&hosted);
                self.spent.push(Spent::Event(hosted));
                match self.nodes[number.0 as usize].last {
                    waits @ Last::Kept { texture: before, .. } if before == texture => waits,
                    _ => Last::Kept { texture, since: frame, said: false },
                }
            }
            Now::NotMade => {
                self.numbers.not_made(number);
                Last::NotMade
            }
            Now::Gone(why) => {
                self.numbers.gone(number, frame, all.slots);
                Last::Gone(why)
            }
        };
        self.nodes[number.0 as usize].last = last;
        if last == Last::Shown {
            self.kept_over(number, true);
        }
        self.note_why(number);
        self.null_over(number);
    }

    /// Asks again for `number`; if its slot moved, stores it in the record at each of its places and marks them. How many places were touched, 1 at least; nothing for a number no place has any more.
    fn ask_again(&mut self, all: &CardRecords, number: Number) -> usize {
        if self.node(number).is_none() {
            return 0;
        }
        let before = self.numbers.word(number);
        let answer = self.question(number);
        #[cfg(test)]
        stops::at(stops::Stop::AskedAgain, None);
        self.tell(all, number, answer);
        let now = self.numbers.word(number);
        if now != before {
            // Behind the word: whoever finds the new count finds the word. And in the hold that let the old slot go: its ticket comes later.
            all.moves.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        let slot = now & SLOT_MASK;
        if slot == before & SLOT_MASK {
            return 1;
        }
        let places = &self.nodes[number.0 as usize].places;
        for &place in places {
            let handle = all.places.handle(place);
            if !is_numbered(handle, number) {
                overwritten(place);
                continue;
            }
            store_slot(handle, slot);
            all.places.moved(place);
        }
        places.len()
    }

    /// `place` has `number`, whose record its writer is about to store.
    fn put(&mut self, number: Number, place: Place) {
        let places = &mut self.nodes[number.0 as usize].places;
        self.at.insert(place, places.len() as u32);
        places.push(place);
    }

    /// `place` has `number` no more. The last place ends it: it leaves every list, and its word stays for the lists that copied the record.
    fn leave(&mut self, all: &CardRecords, number: Number, place: Place) {
        let at = self.at.remove(&place).map_or(usize::MAX, |at| at as usize);
        let Some(node) = self.nodes.get_mut(number.0 as usize).filter(|node| node.places.get(at) == Some(&place)) else {
            invariant_failed!("gpu.cardrec", "place_not_listed", "{number:?} does not know that place {place} has it");
            return;
        };
        node.places.swap_remove(at);
        if let Some(&moved) = node.places.get(at) {
            self.at.insert(moved, at as u32);
        }
        if node.places.is_empty() {
            // Its object holds the image as well until it ends, and then the cell is empty.
            node.cell = None;
            self.kept_over(number, false);
            self.null_over(number);
            self.fed(number);
            for i in (0..self.nodes[number.0 as usize].keys.len()).rev() {
                self.unlist(number, i);
            }
            self.numbers.end(number, all.slots);
        }
    }

    /// A new number for `view` at `place`, which held `was`.
    fn link(&mut self, all: &CardRecords, view: &View, key: u64, cell: Option<Arc<ObjectCell>>, place: Place, was: Holds) -> Linked {
        let old = if let Holds::Number(old) = was { Some(Number(old)) } else { None };
        let number = self.numbers.make();
        if number == NULL_NUMBER {
            old.into_iter().for_each(|old| self.leave(all, old, place));
            return Linked::NULL;
        }
        if self.nodes.len() <= number.0 as usize {
            self.nodes.resize_with(number.0 as usize + 1, Node::default);
        }
        self.lives += 1;
        self.numbers.names(number, crate::descriptor::structure_address(view).unwrap_or(0));
        let node = &mut self.nodes[number.0 as usize];
        (node.view, node.key, node.cell, node.last, node.life, node.null_noted, node.null_told) = (view.clone(), key, cell, Last::NotMade, self.lives, false, None);
        let answer = self.question(number);
        self.tell(all, number, answer);
        // As today, in the title's own view slots: a texture at another residency stays in the picture until the new one's copy is queued. Not in a context's heap: there the next draw's texture follows, and descriptions alone would take it for the same one.
        if let (Last::Kept { .. }, Some(old)) = (self.nodes[number.0 as usize].last, old)
            && place < all.places.first_cpu()
        {
            let slot = self.slot(old);
            if self.shown.get(&slot).is_some_and(|there| crate::texevents::one_texture(&there.view, view)) && all.slots.share(slot) {
                crate::descriptor::cardrec::named::keeps(slot, key);
                self.numbers.show(number, slot, all.slots);
                self.keeps_before(number, old);
            }
        }
        // After the new number took its slot, so an equal view keeps it.
        old.into_iter().for_each(|old| self.leave(all, old, place));
        self.put(number, place);
        self.note_cold(all, number, place);
        Linked::new(number.0, self.slot(number))
    }
}

/// A hold of C.
pub(in crate::descriptor::cardrec) struct Hold<'a> {
    all: &'a CardRecords,
    links: MutexGuard<'a, Links>,
    _timed: report::Held,
}

impl std::ops::Deref for Hold<'_> {
    type Target = Links;

    fn deref(&self) -> &Links {
        &self.links
    }
}

impl std::ops::DerefMut for Hold<'_> {
    fn deref_mut(&mut self) -> &mut Links {
        &mut self.links
    }
}

#[cfg(test)]
impl Drop for Hold<'_> {
    fn drop(&mut self) {
        if !std::thread::panicking() && !self.links.planted {
            self.links.test_whole(self.all);
        }
    }
}

impl CardRecords {
    /// The ray structures that slots show, each once, and whether a number or a place has one of its slots still. A slot nobody has any more shows its own until no list can name it.
    pub(in crate::descriptor::cardrec) fn structures_shown(&self) -> Vec<(Top, bool)> {
        let hold = self.hold();
        let mut tops: Vec<(Top, bool)> = Vec::new();
        for slot in &hold.structures {
            let Some(InSlot { image: ShownImage::Structure(top), .. }) = hold.shown.get(slot) else { continue };
            let named = self.slots.is_used(*slot);
            match tops.iter_mut().find(|(other, _)| other.handle() == top.handle()) {
                Some((_, before)) => *before |= named,
                None => tops.push((top.clone(), named)),
            }
        }
        tops
    }

    /// The image `slot` shows and its view's key, if it shows one.
    pub(in crate::descriptor::cardrec) fn shown_in(&self, slot: u32) -> Option<(ShownImage, u64)> {
        let hold = self.hold();
        hold.shown.get(&slot).map(|there| (there.image.clone(), there.key))
    }

    /// And the view it was made for. As [`Self::shown_in`].
    pub(in crate::descriptor::cardrec) fn viewed_in(&self, slot: u32) -> Option<(ShownImage, View)> {
        let hold = self.hold();
        hold.shown.get(&slot).map(|there| (there.image.clone(), there.view.clone()))
    }

    /// A slot that shows `image` through `view`, whose key is `key`, for a bind that found none of the records' to show it; `None` without one left, or if the set refuses it. Nobody holds it but the clock number of the list being recorded: idle at once, it is freed behind a ticket every open list is part of.
    pub(in crate::descriptor::cardrec) fn slot_at_bind(&self, view: &View, key: u64, image: ShownImage) -> Option<u32> {
        let slot = self.hold().slot_showing(self, view, key, image).ok()?;
        self.slots.let_go(slot);
        Some(slot)
    }

    /// Takes C. Expects: no place waited for and no C held until it is let go.
    fn hold(&self) -> Hold<'_> {
        let links = self.links.lock().unwrap_or_else(|e| e.into_inner());
        Hold { all: self, links, _timed: report::held() }
    }

    /// Stores the record of `view`, of an image whose object has `cell`, at the place `busy`, whose address is `handle`: in one hold of C its number, slot, record, entry and mark. `within` as in [`super::super::write::view`]. What the place held.
    pub(in crate::descriptor::cardrec) fn link(&self, busy: PlaceBusy<'_>, handle: u64, view: &View, cell: Option<Arc<ObjectCell>>, key: u64, within: impl FnOnce(&mut dyn FnMut())) -> Holds {
        let (mut busy, mut cell, mut was) = (Some(busy), cell, Holds::Empty);
        #[cfg(test)]
        stops::at(stops::Stop::BeforeHold, None);
        within(&mut || {
            let Some(busy) = busy.take() else { return };
            let mut hold = report::WAITED_FOR_C.time(|| self.hold());
            let linked = hold.link(self, view, key, cell.take(), busy.place(), busy.was());
            #[cfg(test)]
            stops::at(stops::Stop::Answered, None);
            let now = if linked.number == NULL_NUMBER.0 { Written::Buffer(NULL_SLOT) } else { Written::Number(linked.number) };
            store_view(handle, Record::image(linked, key).words());
            was = busy.write(now);
        });
        #[cfg(test)]
        stops::at(stops::Stop::AfterHold, None);
        was
    }

    /// Stores the record of `number`, of the view `key`, at the place `target` too, whose address is `to`. Expects: `number`'s place taken by the caller. What the place held; the place again, untouched, if the number is of another view.
    pub(in crate::descriptor::cardrec) fn link_copy<'a>(&self, number: u32, key: u64, target: PlaceBusy<'a>, to: u64) -> Result<Holds, PlaceBusy<'a>> {
        let number = Number(number);
        let mut hold = report::WAITED_FOR_C.time(|| self.hold());
        if hold.node(number).is_none_or(|node| node.key != key) {
            return Err(target);
        }
        report::add(N::CopiedNumbers, 1);
        if target.was() != Holds::Number(number.0) {
            if let Holds::Number(old) = target.was() {
                hold.leave(self, Number(old), target.place());
            }
            hold.put(number, target.place());
            hold.note_cold(self, number, target.place());
        }
        store_view(to, Record::image(Linked::new(number.0, hold.slot(number)), key).words());
        Ok(target.write(Written::Number(number.0)))
    }

    /// Has `store` put what is no image's record at the place `busy`, which holds `now` then. If the place has a number, all of it in one hold of C: a list that begins once the number is dropped, behind its ticket, must not find it in a record not overwritten yet. What the place held.
    pub(in crate::descriptor::cardrec) fn replace(&self, busy: PlaceBusy<'_>, now: Written, store: impl FnOnce()) -> Holds {
        let mut hold = None;
        if let Holds::Number(number) = busy.was() {
            hold.insert(report::WAITED_FOR_C.time(|| self.hold())).leave(self, Number(number), busy.place());
        }
        store();
        busy.write(now)
    }

    /// The title freed the place `busy`: it goes on showing the slot it has, with a use of its own, and `clear` ends its record. One hold of C if it has a number, as [`Self::replace`].
    pub(in crate::descriptor::cardrec) fn free_place(&self, busy: PlaceBusy<'_>, clear: impl FnOnce()) {
        let (place, mut hold) = (busy.place(), matches!(busy.was(), Holds::Number(_)).then(|| self.hold()));
        let held = busy.hold(|number| {
            let hold = hold.as_mut().expect("taken for a number");
            let slot = hold.slot(Number(number));
            let kept = if self.slots.share(slot) { slot } else { NULL_SLOT };
            hold.leave(self, Number(number), place);
            kept
        });
        clear();
        drop(held);
    }

    /// [`super::super::waits_for_its_image`].
    pub(in crate::descriptor::cardrec) fn waits_at(&self, handle: u64) -> bool {
        if self.places.find(handle).is_none_or(|place| place >= self.places.first_cpu()) {
            return false;
        }
        let first: [u32; LAST_HALF] = read_words(handle);
        first[WORD_SHAPE] & NUMBERED != 0 && moment(self.words, first[WORD_SIZE]) & NOT_MADE != 0
    }

    /// [`super::super::object_waits`].
    pub(in crate::descriptor::cardrec) fn object_waits(&self, object: CellId, most: usize) -> bool {
        let hold = self.hold();
        let Some(numbers) = hold.lists.get(&Key::Object(object)) else { return false };
        let waiting = numbers.iter().filter(|&&number| hold.numbers.word(number) & NOT_MADE != 0).filter_map(|&number| hold.node(number));
        waiting.flat_map(|node| &node.places).filter(|&&place| place < self.places.first_cpu()).nth(most).is_some()
    }

    /// Asks again for every number listed under a key noted before the call. Never waits for a place. Expects: no lock held that is taken under C, nor C.
    pub(in crate::descriptor::cardrec) fn work_off(&self) {
        let noted = self.notes.noted();
        #[cfg(test)]
        stops::at(stops::Stop::WorkOff, None);
        while self.notes.done() < noted {
            let mut hold = self.hold();
            report::WORKED.time(|| hold.work(self));
        }
    }

    /// Has the image `number` shows made, as today's bind of its view does, and gives its slot. In a fill of the title's, on its thread, of a table that has a view with the number: there the object the view names is sure to live. Expects: as [`Self::work_off`].
    pub(in crate::descriptor::cardrec) fn ask(&self, number: Number) -> u32 {
        report::add(N::Asked, 1);
        let named = self.hold().node(number).map(|node| (node.view.clone(), node.cell.clone()));
        // Without a place it is no view of the title's any more; its word stays as it was.
        if let Some((view, cell)) = named {
            if cell.is_some_and(|cell| matches!(cell.image(), CellImage::Ended)) {
                asked_ended(&view);
                return NULL_SLOT;
            }
            drop(crate::descriptor::host::texture_use(&view));
            self.work_off();
        }
        self.hold().slot(number)
    }

    /// Point 1's part under C: what is noted, what is over of the waits begun when images went, and what the lists of old let go. `caught_up`: the card's copy has all that was marked at the last call ([`super::super::patch::caught_up`]), so what was let go before that gets its ticket now, and what came since at the next call. A slot stamped earlier could be given out while the copy still names it, or while its old descriptor still waits to be written over the next one ([`CardRecords::send_slots`]). How many slots were freed.
    pub(in crate::descriptor::cardrec) fn work_at_submit(&self, caught_up: bool, ticket: impl FnOnce() -> EpochTicket, reached: &Reached) -> usize {
        timed(N::KeysNanos, || self.work_off());
        timed(N::LeavingNanos, || self.ask_left(reached));
        let (slots, spent) = timed(N::FreeNanos, || self.free(caught_up, ticket, reached));
        crate::reclaim::let_go(spent);
        slots
    }

    /// Asks again for the numbers whose wait is over.
    fn ask_left(&self, reached: &Reached) {
        let frame = crate::frame::current();
        let mut left = {
            let hold = &mut *self.hold();
            hold.queue.left(&mut hold.numbers, frame, reached)
        };
        while !left.is_empty() {
            let mut hold = self.hold();
            let mut touched = 0;
            while touched < TOUCHED
                && let Some(number) = left.pop()
            {
                touched += hold.ask_again(self, number);
            }
        }
    }

    /// The free queue's part of [`Self::work_at_submit`]: how many slots were freed, and what is to be dropped past C.
    fn free(&self, caught_up: bool, ticket: impl FnOnce() -> EpochTicket, reached: &Reached) -> (usize, Vec<Spent>) {
        let hold = &mut *self.hold();
        if self.slots_sent.swap(false, std::sync::atomic::Ordering::Relaxed) && caught_up {
            hold.queue.stamp(ticket);
        }
        hold.queue.gather(self.slots);
        let (done, slots) = report::FREED.time(|| hold.free_due(self, reached));
        census::waits(hold.queue.waiting(), done);
        (slots, std::mem::take(&mut hold.spent))
    }

    /// Whether the image in `slot` may be filled by an upload that is only queued: its place must not reach the card before the next submission's point 1.
    pub(crate) fn fill_may_wait(&self, slot: u32) -> bool {
        self.fills.get(slot as usize).is_some_and(|waits| waits.load(std::sync::atomic::Ordering::Acquire))
    }
}

impl Links {
    /// Ends all whose ticket is `reached`: how many, and how many slots of them. At any time, on any thread: a ticket says by itself when it is due.
    fn free_due(&mut self, all: &CardRecords, reached: &Reached) -> (usize, usize) {
        let (mut done, mut slots) = (0, 0);
        let Links { queue, numbers, shown, structures, slot_of, spent, .. } = self;
        queue.free(all.slots, numbers, reached, |ending| {
            let freed = match ending {
                Ending::Buffers(buffers) => {
                    done += buffers.len();
                    slots += buffers.len();
                    if all.outside.nulls_freed_buffers() {
                        all.outside.let_buffers_go(buffers);
                    }
                    return;
                }
                Ending::Others(freed) => freed,
            };
            done += freed.len();
            slots += freed.iter().filter(|freed| matches!(freed, Freed::Slot { .. })).count();
            let mut clear = Vec::with_capacity(freed.len());
            for freed in freed {
                match *freed {
                    Freed::Slot { slot, class: Class::Pair } => clear.extend([slot, slot + 1]),
                    // None: the set refused the image.
                    Freed::Slot { slot, class: Class::Single } => {
                        let Some(there) = shown.remove(&slot) else { continue };
                        structures.remove(&slot);
                        clear.push(slot);
                        all.fills[slot as usize].store(false, std::sync::atomic::Ordering::Release);
                        let named = (there.image.id(), there.key);
                        if slot_of.get(&named) == Some(&slot) {
                            slot_of.remove(&named);
                        }
                        spent.push(Spent::Image(there.image));
                    }
                    Freed::Room(at) => all.versions.free(at),
                }
            }
            if !clear.is_empty() {
                all.outside.clear(&clear);
            }
        });
        (done, slots)
    }

    /// One hold's share of the noted keys.
    fn work(&mut self, all: &CardRecords) {
        let (mut touched, mut done) = (0, 0);
        while touched < TOUCHED {
            if !self.open {
                let Some(key) = all.notes.take() else { break };
                if let Some(numbers) = self.lists.get(&key) {
                    self.rest.extend_from_slice(numbers);
                }
                self.open = true;
                // A key nobody is listed under costs a look as well.
                touched += usize::from(self.rest.is_empty());
            }
            while touched < TOUCHED
                && let Some(number) = self.rest.pop()
            {
                touched += self.ask_again(all, number);
            }
            if self.rest.is_empty() {
                self.open = false;
                done += 1;
            }
        }
        all.notes.finish(done);
    }
}

/// Whether the record at `handle`, whose place has `number`, is that number's still.
fn is_numbered(handle: u64, number: Number) -> bool {
    let first: [u32; LAST_HALF] = read_words(handle);
    first[WORD_SIZE] == number.0 && first[WORD_SHAPE] & NUMBERED != 0
}

fn overwritten(place: Place) {
    static OVERWRITTEN: FaultCounter =
        FaultCounter::new(FaultKind::Fault, "gpu.cardrec", "place_overwritten").what("places of an image whose record the title stored another over, past every device call: not moved with the image");
    let count = OVERWRITTEN.hit();
    if should_warn_pow2(count) {
        tracing::error!(place, count, "view records: a record is not the one its place was given (counted; said at each count that doubles)");
    }
}

fn refused(view: &View) {
    static REFUSED: FaultCounter =
        FaultCounter::new(FaultKind::Fault, "gpu.cardrec", "image_refused").what("image views the final set refused: their records say slot 0");
    let count = REFUSED.hit();
    if should_warn_pow2(count) {
        tracing::error!(?view, count, "view records: the final set refused an image view, it shows null (counted; said at each count that doubles)");
    }
}

fn asked_ended(view: &View) {
    static ENDED: FaultCounter =
        FaultCounter::new(FaultKind::Fault, "gpu.cardrec", "asked_ended").what("tables filled with a view of an object the title had released: null");
    let count = ENDED.hit();
    if should_warn_pow2(count) {
        tracing::error!(?view, count, "view records: a table names an object that is released (counted; said at each count that doubles)");
    }
}

#[cfg(test)]
impl CardRecords {
    pub(in crate::descriptor::cardrec) fn test_word(&self, number: Number) -> u32 {
        self.hold().numbers.word(number)
    }

    /// The view `number` was made for, if a place has it.
    pub(in crate::descriptor::cardrec) fn test_view(&self, number: Number) -> Option<View> {
        self.hold().node(number).map(|node| node.view.clone())
    }

    /// The numbers that show another image than their view, right now, and how many a place has.
    pub(crate) fn test_lost(&self) -> (Vec<Number>, usize) {
        let hold = &mut *self.hold();
        let live: Vec<Number> = (0..hold.nodes.len() as u32).map(Number).filter(|&n| hold.node(n).is_some()).collect();
        (live.iter().copied().filter(|&n| !hold.as_answered(n)).collect(), live.len())
    }

    /// Runs `change`, whose notes never come.
    pub(in crate::descriptor::cardrec) fn test_silently(&self, change: impl FnOnce()) {
        let _hold = self.hold();
        change();
        while self.notes.take().is_some() {
            self.notes.finish(1);
        }
    }

    /// Whether someone has C.
    pub(in crate::descriptor::cardrec) fn test_held(&self) -> bool {
        self.links.try_lock().is_err()
    }
}

#[cfg(test)]
impl Links {
    /// What every hold ends with: word 4 at each place of a number is the number's slot, and lists, places and slots agree.
    fn test_whole(&self, all: &CardRecords) {
        use vesuvite_gpu_abi::view_record::WORD_SLOT;
        let mut listed = 0;
        for (n, node) in (0..).map(Number).zip(&self.nodes) {
            if node.places.is_empty() {
                assert!(node.keys.is_empty() && matches!(self.numbers.state(n), super::super::numbers::State::Free | super::super::numbers::State::Dropped), "{n:?} without a place");
                continue;
            }
            let slot = self.slot(n);
            assert!(slot == NULL_SLOT || self.shown.contains_key(&slot), "{n:?}: slot {slot} shows no image");
            for (i, &place) in (0..).zip(&node.places) {
                let record: [u32; 8] = read_words(all.places.handle(place));
                assert_eq!((record[WORD_SIZE], record[WORD_SLOT], self.at[&place]), (n.0, slot, i), "{n:?} at place {place}: number, word 4, place in the list");
            }
            for key in &node.keys {
                assert_eq!(self.lists[&key.key].get(key.at as usize), Some(&n), "{:?}", key.key);
            }
            listed += node.keys.len();
        }
        assert!(self.shown.iter().all(|(slot, there)| matches!(there.image, ShownImage::Structure(_)) == self.structures.contains(slot)) && self.structures.iter().all(|slot| self.shown.contains_key(slot)), "the slots of structures");
        assert_eq!(listed, self.lists.values().map(Vec::len).sum::<usize>(), "no list has a number that does not know");
        assert!(self.lists.values().all(|numbers| !numbers.is_empty()));
    }
}

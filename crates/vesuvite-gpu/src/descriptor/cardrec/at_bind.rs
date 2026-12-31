//! What a bind asks about the slots a table's records name: whether one needs more than its number ([`marks`]), the image it shows ([`shown_in`]), and a slot for memory whose record has none ([`slot_at_bind`]).
//!
//! Images go by slot, never by number: a table filled before a number moved names the older slot, whose image is the one its shaders see. A ray structure goes by number: the title builds it on a list, behind the fill of the tables that name it, and shaders trace the one that stands when the bind runs.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::{Acquire, Release}};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::AccelStructHandle;

use super::now::{Said, ShownId, ShownImage};
use super::shared::buffers::Use;
use super::{filling, shared};
use super::slots::{NULL_SLOT, SLOTS};
use super::write::Kind;
use crate::descriptor::View;
use crate::descriptor::host::{PlacedNames, TextureSide, placed_address, placed_names, written_image};
use crate::host::HostList;
use crate::resource::{CellImage, ObjectCell, castable, cell_of, placed_cell, stencil_home};

/// What today's bind does for a view beside its slot. Most views have none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Marks(u8);

impl Marks {
    pub(crate) const NONE: Self = Self(0);
    /// Reads a stencil that may lie in the depth image or in its twin.
    pub(crate) const TWIN: Self = Self(1);
    /// An image shaders may store to.
    pub(crate) const STORED: Self = Self(2);
    /// Reads a texture made for a view the title placed in memory: what the host wrote there may lie in another image.
    pub(crate) const ALIAS: Self = Self(4);
    /// Memory shaders may write, which a read-back may take.
    pub(crate) const WRITTEN: Self = Self(8);
    /// Memory the card has in a copy of the layer's, whose bytes may wait for an open write lock.
    pub(crate) const COPY: Self = Self(16);
    /// A ray structure, which each bind asks for anew.
    pub(crate) const STRUCTURE: Self = Self(32);

    pub(crate) const fn any(self) -> bool {
        self.0 != 0
    }

    pub(crate) const fn has(self, one: Self) -> bool {
        self.0 & one.0 != 0
    }

    const fn when(self, set: bool) -> Self {
        if set { self } else { Self::NONE }
    }

    const fn and(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub(crate) fn of_image(image: &ShownImage, view: &View) -> Self {
        let object = match image {
            ShownImage::Object(object) => object,
            ShownImage::Structure(_) => return Self::STRUCTURE,
            ShownImage::Event { .. } => return Self::NONE,
        };
        let CellImage::Made { made: (own, twin), .. } = &object.whole else { return Self::NONE };
        let words = match view {
            View::Unordered(..) | View::Placed(true, ..) => return Self::STORED,
            View::Shader(_, words) => words.as_ref(),
            View::Placed(false, _, desc) => desc.first_chunk(),
            _ => return Self::NONE,
        };
        let tracked = twin.as_ref().is_some_and(|twin| twin.stencil.tracked());
        let made_for_a_view = matches!(view, View::Placed(..)) && own.is_placed();
        Self::TWIN.when(tracked && stencil_home::srv_names_stencil(words)).and(Self::ALIAS.when(made_for_a_view))
    }
}

/// By slot, written before anyone can learn the slot and kept until it is another view's.
static MARKS: [AtomicU8; SLOTS as usize] = [const { AtomicU8::new(0) }; SLOTS as usize];

/// The marks of the view in `slot`; `None` past the last slot. One load, any thread.
#[inline]
pub(crate) fn marks(slot: u32) -> Option<Marks> {
    MARKS.get(slot as usize).map(|marks| Marks(marks.load(Acquire)))
}

fn set(slot: u32, marks: Marks) {
    if let Some(word) = MARKS.get(slot as usize).filter(|_| slot != NULL_SLOT) {
        word.store(marks.0, Release);
    }
}

/// `slot` is about to show `image` for `view`.
pub(super) fn image_in(slot: u32, image: &ShownImage, view: &View) {
    filling::image(slot, view);
    set(slot, Marks::of_image(image, view));
}

/// `slot` is about to show the memory of `view`, which the card has in a copy of the layer's or at the title's address.
pub(super) fn memory_in(slot: u32, view: &View, in_a_copy: bool) {
    filling::memory(slot, view);
    let written = matches!(view, View::Unordered(..) | View::Placed(true, ..));
    set(slot, Marks::WRITTEN.when(written).and(Marks::COPY.when(in_a_copy)));
}

/// The image `slot` shows, and its view's key. In a bind of a list that found the slot in a table: as long as the list lives the slot is nobody else's. Expects: no lock held that lock C is taken before.
pub(crate) fn shown_in(slot: u32) -> Option<(ShownImage, u64)> {
    shared::all()?.shown_in(slot)
}

/// The image `slot` shows and the view it was made for, both kept as long as the slot is. As [`shown_in`].
pub(crate) fn viewed_in(slot: u32) -> Option<(ShownImage, View)> {
    shared::all()?.viewed_in(slot)
}

/// By number, the title's address of the ray structure whose view has it, 0 of an image; none in a run without records.
pub(crate) fn structures() -> &'static [AtomicU64] {
    shared::all().map_or(&[], |all| all.structures)
}

/// A slot that shows the ray structure `top` through `view`, whose key is `key`, for the list being recorded alone; `None` if the set is full or refuses it (counted there, and by the caller). As [`shown_in`].
pub(crate) fn slot_for_structure(view: &View, key: u64, top: crate::rt::Top) -> Option<u32> {
    shared::all()?.slot_at_bind(view, key, ShownImage::Structure(top))
}

/// Whether `slot` shows the ray structure `top`. As [`shown_in`].
pub(crate) fn shows_structure(slot: u32, top: AccelStructHandle) -> bool {
    shown_in(slot).is_some_and(|(image, _)| image.id() == ShownId::Structure(top))
}

/// The words of the record that lies at `handle` in a heap of the title's now. For a recording under way and for the compare with the slot lists: another view's may come right behind it.
pub(crate) fn record_at(handle: u64) -> super::places::Words {
    crate::descriptor::stripes::read_words(handle)
}

/// The records of a submission stand: each draw on `lists` that a recording keeps is held against them, at the places it picks. A place somebody writes in this very moment may be told either way.
pub(crate) fn hold_recorded_picks(lists: &[&crate::host::HostList]) {
    lists.iter().for_each(|list| list.each_micro_capture(|capture| capture.hold_picks_against(|place| record_at(vesuvite_gpu_abi::graphics_heap::HELD.at + u64::from(place) * vesuvite_gpu_abi::view_record::VIEW_BYTES))));
}

/// The slot of the final set that the record at `handle` names, which is of a view and in the title's view heap; never `None`. One load, any thread: another view's slot may come right behind it.
pub(crate) fn slot_at(handle: u64) -> Option<u32> {
    use vesuvite_gpu_abi::view_record::{SLOT_MASK, WORD_SLOT};
    Some(record_at(handle)[WORD_SLOT] & SLOT_MASK)
}

/// Whether shaders find null in `slot`, which a record names.
pub(crate) const fn shows_null(slot: u32) -> bool {
    matches!(slot, NULL_SLOT | vesuvite_gpu_abi::view_record::UNMADE_SLOT)
}

/// The sampler shaders find by the record at `handle`, place `place` of the title's sampler heap: `None` where the title wrote none, and why they find another one or none where it did.
pub(crate) fn sampler_at(handle: u64, place: u32) -> Result<Option<View>, &'static str> {
    let Some((slot, key)) = vesuvite_gpu_abi::view_record::unpack_sampler(crate::descriptor::stripes::read_words(handle)) else { return Ok(None) };
    if place >= vesuvite_gpu_abi::MAX_SAMPLER_SLOTS {
        return Err("sampler_past_the_sets_end");
    }
    if slot != place {
        return Err("sampler_record_names_another_place");
    }
    crate::descriptor::view_of_key(key).map(Some).ok_or("sampler_record_names_no_view")
}

/// Every buffer a slot was told to show before this call, by any thread, is in the final set.
pub(crate) fn send_told() {
    if let Some(all) = shared::all() {
        all.outside.send(vesuvite_gpu_abi::Writers::All);
    }
}

/// Whether the final set shows in `slot` the `size` bytes at `card`, and nothing else; `None`: it cannot tell, or there is none. For a check, behind [`send_told`].
pub(crate) fn set_shows(slot: u32, card: u64, size: u64) -> Option<bool> {
    shared::all()?.outside.shows_buffer(slot, card, size)
}

/// [`set_shows`] of the typed `view`, whose slot is the first of the pair `slot`, or of its 16-bit `twin` in the second.
pub(crate) fn set_shows_typed(slot: u32, card: u64, size: u64, view: &View, twin: bool) -> Option<bool> {
    shared::all()?.outside.shows_typed(slot, card, size, view, twin)
}

/// [`set_shows`] of `image`, as the slot's writer had it.
pub(crate) fn set_shows_image(slot: u32, image: &ShownImage) -> Option<bool> {
    shared::all()?.outside.shows_image(slot, image)
}

/// The slot number `number` shows now.
pub(crate) fn slot_now(number: u32) -> u32 {
    shared::all().map_or(NULL_SLOT, |all| super::numbers::moment(all.words, number) & vesuvite_gpu_abi::view_record::SLOT_MASK)
}

/// A slot that shows `size` bytes at `card` for `view`, whose record has none; `None` if the set is full (said, counted) or refuses the view (counted there), and counted by the caller.
///
/// Nobody holds it but the clock number of the list being recorded: it is idle at once, and freed behind a ticket every open list is part of.
pub(crate) fn slot_at_bind(view: &View, card: u64, size: u64) -> Option<u32> {
    let all = shared::all()?;
    let kind = Kind::of(view);
    let slot = all.take_slot(kind.class());
    if slot == NULL_SLOT {
        // Nothing waits for it: the next bind asks again.
        super::slots::full_for(view, crate::descriptor::key_for(view), None);
        return None;
    }
    filling::memory(slot, view);
    // The bind itself does what a mark would ask for.
    set(slot, Marks::NONE);
    let shows = if kind == Kind::Typed { all.outside.show_typed(slot, view) } else { all.outside.show_buffer(slot, card, size) };
    all.slots.let_go(slot);
    shows.then_some(slot)
}

pub(super) static PICKED_NOWHERE: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.records", "picked_nowhere")
    .what("view heap places with bytes and no slot at a submission with a list that reads records and picks buffers by index: null for it");

/// Counts the places of the view heap whose memory the card has nowhere, at a submission with a list that reads records and picks from it: where none picks, nobody makes the copies (`crate::descriptor::before_submission`), and nobody reads them. On the submit thread, once the submission's own records are written.
pub(crate) fn count_homeless() {
    let Some(all) = shared::all() else { return };
    let homeless = all.homeless_in_view_heap();
    if let Some(first) = homeless.first() {
        let count = PICKED_NOWHERE.add(homeless.len() as u64);
        if count == homeless.len() as u64 || should_warn_pow2(count) {
            tracing::error!(places = homeless.len(), heap = first.name(), count, "records: views a shader may pick by index have bytes the card has nowhere (counted; said at the first and at counts that are a power of two)");
        }
    }
}

/// Whether `list`'s shaders pick buffers by index with no records in the run: counted, as they find null.
fn records_for(list: &HostList) -> Option<&'static shared::CardRecords> {
    static NO_RECORDS: FaultCounter =
        FaultCounter::new(FaultKind::Fault, "gpu.records", "picks_without_records").what("uses of the view heap's buffers by a list that picks them by index in a run that has no view records: its shaders find null");
    let all = shared::all();
    if all.is_none() && should_warn_pow2(NO_RECORDS.hit()) {
        tracing::error!(list = list.id(), times = NO_RECORDS.get(), "a list picks buffers of the view heap by index and the run has no view records: its shaders find null (said at counts that are a power of two)");
    }
    all
}

/// Has `list`, whose shaders pick buffers of the view heap by index, use every one the heap's records name as of now, after the copies are made that nobody asked for yet; with `stores` it declares what views may write. What [`picks_stand`] takes.
pub(crate) fn refresh_picked_buffers(list: &HostList, stores: bool) -> Option<u64> {
    let all = records_for(list)?;
    all.make_homeless_copies();
    Some(all.refresh_picked(list, stores, Use::InTime))
}

/// [`refresh_picked_buffers`] of each of `lists`, with the stores its binds told.
pub(crate) fn refresh_picked_of(lists: &[&HostList]) {
    let Some(all) = lists.first().and_then(|list| records_for(list)) else { return };
    all.make_homeless_copies();
    lists.iter().for_each(|list| _ = all.refresh_picked(list, all.buffers_picked_stored(list.id()), Use::InTime));
}

/// Whether a list that is through with `generation` ([`refresh_picked_buffers`]) has nothing to do there again.
pub(crate) fn picks_stand(generation: u64) -> bool {
    shared::all().is_some_and(|all| all.picks_stand(generation))
}

/// Whether `list` picked with a store since its reset.
pub(crate) fn buffers_picked_stored(list: &HostList) -> bool {
    shared::all().is_some_and(|all| all.buffers_picked_stored(list.id()))
}

/// `list` uses the buffers once more for what it picks from here on.
pub(crate) fn picks_again_behind_a_copy(list: &HostList) {
    if let Some(all) = shared::all() {
        all.picks_again_behind_a_copy(list.id());
    }
}

/// Copies that joined the view heap's behind [`refresh_picked_of`], as the title wrote a view or memory moved: the submission's records name them, so each of `lists` that picks holds and declares them too. On the submit thread, once those records are written, before what the lists declared is read.
pub(crate) fn use_late_copies(lists: &[&HostList]) {
    let Some(all) = shared::all() else { return };
    lists.iter().filter(|list| list.picks_records()).for_each(|list| _ = all.refresh_picked(list, all.buffers_picked_stored(list.id()), Use::Late));
}

/// The copy the record at place `place` of the view heap names.
#[cfg(test)]
pub(crate) fn buffer_copy_at(place: u32) -> Option<Arc<crate::shadow::Shadow>> {
    shared::all()?.buffer_copy_at(place)
}

/// Has each of `lists` whose shaders pick ray structures of the view heap by index hold every one a slot of the final set shows, with all it names: which one they pick nobody knows here. By slot, and not by what the title's heap says now: the card's copy of a record may name a slot whose view the title freed or moved since, or whose place was busy as the records were collected, and no such slot is free yet. On the submit thread, once the submission's own records are written and its builds told ([`crate::rt::sent`]), as those are what the shaders find; what stood at their binds they never see.
///
/// The picks of buffers wait for the submission too (`crate::descriptor::before_submission`), but are told ahead of the records, as their copies are still to be brought up to date.
pub(crate) fn hold_picked_structures(lists: &[&HostList]) {
    let mut picks = lists.iter().enumerate().filter(|(_, list)| list.picks_structures()).peekable();
    if picks.peek().is_none() {
        return;
    }
    let Some(all) = shared::all() else { return };
    let shown = all.structures_shown();
    picks.for_each(|(n, list)| shown.iter().for_each(|(top, named)| top.traced_as_built(list, n, *named)));
}

/// Whether `view`, of memory, is of a format: its slot has a descriptor of another kind.
pub(crate) fn is_typed(view: &View) -> bool {
    Kind::of(view) == Kind::Typed
}

/// What a slot shows against today's resolver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Today {
    Same,
    /// The upload into its image is not queued: both paths keep what they showed.
    Waits,
    Other(String),
}

/// Whether `slot` shows of `view` what a bind of the slot lists would show now: image, and the view's format, levels and layers on it. `cell`: of the title's texture that `view` names (`crate::descriptor::view_behind`), which itself is a name here and may have ended.
pub(crate) fn against_today(slot: u32, view: &View, cell: Option<&Arc<ObjectCell>>) -> Today {
    // A change noted and not worked off yet: the next fill or submission moves the slot.
    if shared::all().is_some_and(|all| all.notes.waiting() != 0) {
        return Today::Waits;
    }
    let shown = shown_in(slot).map(|(image, _)| image.said());
    let today = match said_today(view, cell) {
        Ok(today) => today,
        Err(NotSent) => return Today::Waits,
    };
    match (&shown, &today) {
        _ if shown == today => Today::Same,
        // Its image is asked for by the next fill, as today's bind asks for it now.
        (None, Some(_)) if slot == NULL_SLOT => Today::Waits,
        _ => Today::Other(format!("{view:?} in slot {slot}: shows {shown:?}, today's resolver {today:?}")),
    }
}

struct NotSent;

/// What today's resolver has a slot of `view`, an image's or ray structure's, show.
fn said_today(view: &View, cell: Option<&Arc<ObjectCell>>) -> Result<Option<Said>, NotSent> {
    if let Some(address) = crate::descriptor::structure_address(view) {
        return Ok(crate::rt::top_at(address).map(|top| ShownImage::Structure(top).said()));
    }
    if crate::texevents::takes(view) {
        let Ok((hosted, words)) = crate::texevents::find(view) else { return Ok(None) };
        if !crate::texevents::copy_sent(&hosted) {
            return Err(NotSent);
        }
        return Ok(hosted.made().map(|&image| Said::Reads(ShownId::Image(image), Some(words))));
    }
    let (image, writes, words) = match view {
        View::Shader(_, words) => (cell.map(|cell| cell.image()), false, words.as_ref()),
        View::Unordered(_, _, words) => (cell.map(|cell| cell.image()), true, words.as_ref()),
        View::Placed(unordered, resource, desc) => {
            let own = || placed_cell(placed_address(desc), resource).map(|cell| cell.image());
            let image = match placed_names(view, cell_of) {
                Some(PlacedNames::Target(Some(cell))) => Some(cell.image()),
                Some(PlacedNames::Cast(Some(cell), format)) => match cell.image() {
                    CellImage::Made { made, .. } if !castable(&made.0, format) => own(),
                    CellImage::Refused => own(),
                    image => Some(image),
                },
                Some(PlacedNames::Own(_)) => own(),
                Some(PlacedNames::Target(None) | PlacedNames::Cast(None, _) | PlacedNames::Event) | None => return Ok(None),
            };
            (image, *unordered, desc.first_chunk())
        }
        _ => return Ok(None),
    };
    let made = match image {
        Some(CellImage::Made { made, .. }) => made,
        Some(CellImage::Refused) => return Ok(None),
        // Today's bind would make it; or it ends right now.
        Some(CellImage::NotMade | CellImage::Ended) | None => return Err(NotSent),
    };
    if writes {
        let (_, image, desc) = written_image(&made.0, made.1.as_deref(), words);
        return Ok(Some(Said::Writes(ShownId::Image(image.image), desc)));
    }
    let side = TextureSide::shader(made, words);
    Ok(side.shown().map(|image| Said::Reads(ShownId::Image(image.image), side.words_on_shown(words))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_is_null_by_the_slot_it_names() {
        use vesuvite_gpu_abi::view_record::{UNMADE_SLOT, WORD_SLOT};
        let test = "descriptor::cardrec::at_bind::tests::a_record_is_null_by_the_slot_it_names";
        if !crate::test_child::run_in_isolated_child_with("VSV_TEST_AT_BIND_NULL", test, |_| ()) {
            return;
        }
        #[repr(align(32))]
        struct Record(std::cell::UnsafeCell<[u32; 8]>);
        let null = |slot: u32| {
            let mut words = [7; 8];
            words[WORD_SLOT] = slot;
            let record = Record(std::cell::UnsafeCell::new(words));
            slot_at(record.0.get() as u64).map(shows_null)
        };
        assert_eq!([NULL_SLOT, UNMADE_SLOT, 5].map(null), [Some(true), Some(true), Some(false)]);
    }

    #[test]
    fn a_slot_has_the_marks_of_its_last_view_and_the_null_slot_none() {
        // Slots no other test of the process gets.
        let slot = SLOTS - 3;
        memory_in(slot, &View::Unordered(1, 0, None), true);
        let both = marks(slot).unwrap();
        assert!(both.has(Marks::WRITTEN) && both.has(Marks::COPY) && !both.has(Marks::STORED));
        memory_in(slot, &View::Constant(0x2100_0000, 256), false);
        assert_eq!(marks(slot), Some(Marks::NONE));
        memory_in(NULL_SLOT, &View::Unordered(1, 0, None), true);
        assert_eq!((marks(NULL_SLOT), marks(SLOTS)), (Some(Marks::NONE), None));
    }
}

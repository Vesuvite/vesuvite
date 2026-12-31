//! What a bind of the slot lists does for the rest of the layer beside its slots, for the entries that need it: one byte per slot says which (`cardrec::at_bind`), so nearly every entry costs one load.
//!
//! The image is that of the slot in the table, not the one the view shows by now: a table filled before a stencil moved shows the image it was filled with.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::{Acquire, Relaxed}};

use vesuvite_core::faults::should_warn_pow2;
use vesuvite_gpu_abi::graphics_heap::ROOM;
use vesuvite_gpu_abi::push_plan::{Kind, PlanWord, PushPlan, What};
use vesuvite_gpu_abi::view_record::{Content, NULL_SLOT, NUMBERED, SLOT_MASK, WORD_SHAPE, WORD_SIZE, WORD_SLOT, pack};

use super::super::{Refresh, Root, RootDescKind, State, first_refusal, refresh_texture_with};
use super::facts::{Facts, InMemory};
use super::late::{Found, Words, address, key, names_a_place, shows_memory};
use super::live::Bound;
use super::report::{self, F, N};
use super::Table;
use crate::descriptor::cardrec::at_bind::{self, Marks};
use crate::descriptor::cardrec::now::{Key, ShownImage, ShownObject};
use crate::descriptor::cardrec::{self, named};
use crate::descriptor::held::view_held;
use crate::descriptor::host::{PlacedNames, TextureSide, placed_address, placed_names};
use crate::descriptor::{View, view_of_key};
use crate::fixed::{CardAt, HeapName, card_of};
use crate::host::HostList;
use crate::object::This;
use crate::resource::{CellImage, Made, ObjectCell, PlacedRef, alias_at, cell_of, placed_cell, texture_at};

/// An entry that needs more than its slot, at every bind that reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ask {
    /// Memory in a copy of the layer's, or that shaders may write.
    /// `named`: the record's card address, if a copy lies there.
    Memory { key: u64, stores: bool, named: Option<u64> },
    /// The image in a slot. `word`: the push word that holds it, and its value.
    Image { slot: u32, word: Option<(u8, u32)> },
    Structure(Traced),
}

/// A ray structure a bind traces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Traced {
    /// The title's address of it, and the number and key of its view.
    title: u64,
    number: u32,
    key: u64,
    /// The table that names it, and the slot word there.
    table: (u8, u16),
    value: u32,
    /// The push word that holds it; none if the shader reads the table in memory.
    at: Option<u8>,
}

impl Traced {
    /// The table entry that names it, and the key of its view.
    pub(super) fn entry(&self) -> ((u8, u16), u64) {
        (self.table, self.key)
    }

    /// The slot word its shaders have by `push`, or find in the table in memory.
    pub(super) fn word(&self, push: &[u32]) -> u32 {
        self.at.map_or(self.value, |at| push[usize::from(at)])
    }

    /// Whether the table names it with `slot`.
    pub(super) fn names(&self, slot: u32) -> bool {
        self.value & SLOT_MASK == slot
    }
}

/// Whether memory at card address `at` is a copy of the layer's: no window of the title's holds it.
fn in_a_copy(at: u64) -> bool {
    let room_card = crate::fixed::room_card_start();
    at.wrapping_sub(ROOM.at) >= ROOM.len && at.wrapping_sub(room_card) >= ROOM.len && HeapName::of(at) == HeapName::Coherent
}

/// The number and title address of the ray structure whose view `record` is of, whose slot has `marks`. One whose slot is null has them too: nothing was built for it yet.
fn structure_of(record: &Words, marks: Marks) -> Option<(u32, u64)> {
    if !marks.has(Marks::STRUCTURE) && record[WORD_SLOT] & SLOT_MASK != NULL_SLOT {
        return None;
    }
    let number = record[WORD_SIZE];
    let title = at_bind::structures().get(number as usize).filter(|_| record[WORD_SHAPE] & NUMBERED != 0)?.load(Acquire);
    (title != 0).then_some((number, title))
}

/// Counts an entry read in memory whose record has a copy's address, and names the first ones. The plan does not say what a shader reads of a record there, so this is an upper bound: most take its slot alone. Left out are entries the plan has it read as constants, which wants the copy's address.
#[cold]
fn count_copied(pipeline: &str, plan: &PushPlan, at: &InMemory, bound: &Bound, record: &Words) {
    let stage = if at.pixel { &plan.pixel } else { &plan.first };
    let constants = |word: &PlanWord| (word.slot, word.entry, word.what.kind()) == (at.slot, at.entry, Kind::Check);
    if stage.iter().flat_map(|stage| &stage.words).any(constants) {
        return;
    }
    let view = key(record).and_then(view_of_key);
    report::add(N::CopiedInTable, 1);
    static NAMED: AtomicU32 = AtomicU32::new(0);
    const MOST_NAMED: u32 = 64;
    if NAMED.load(Relaxed) < MOST_NAMED && first_refusal("copied_in_table", &format!("{pipeline} {} {}", at.slot, at.entry)) {
        NAMED.fetch_add(1, Relaxed);
        let persistent = bound.persistent.filter(|table| table.1 == at.slot).map(|table| table.0);
        tracing::warn!(pipeline, root_slot = at.slot, ?persistent, entry = at.entry, pixel = at.pixel, ?view, "records: a table read in memory has a copy's address in this entry, no fault unless the program reads the address as data: look at a program that is new here (said once a program and entry, for the first {MOST_NAMED})");
    }
}

impl State {
    /// Notes the entries of `bound` that need more than their slot: pushed ones, and those the shaders read in memory, but for the persistent table's if it was looked through before (`version_checked`).
    pub(super) fn note_asks(&mut self, pipeline: &str, plan: &PushPlan, facts: &Facts, tables: &[Table<'_>], version_checked: Option<u8>, bound: &mut Bound) {
        let record = |slot: u8, entry: u16| tables.get(usize::from(slot)).and_then(|table| table.record(entry));
        let k = u64::from(facts.k_high) << 32;
        for (pixel, stage) in [(false, &plan.first), (true, &plan.pixel)] {
            for word in stage.iter().flat_map(|stage| &stage.words) {
                match word.what {
                    What::Slot => {
                        let value = bound.walked.push[usize::from(word.at)];
                        let marks = at_bind::marks(value & SLOT_MASK).unwrap_or(Marks::NONE);
                        // A structure nothing was built for yet has no slot to say so.
                        if (marks.any() || value & SLOT_MASK == NULL_SLOT)
                            && let Some(record) = record(word.slot, word.entry)
                        {
                            self.note_ask(facts, marks, value, ((word.slot, word.entry), Some(word.at)), &record, pixel, bound);
                        }
                    }
                    What::Constant { .. } => {
                        let [low, high] = [0, 1].map(|half| u64::from(bound.walked.push[usize::from(word.at) + half]));
                        let at = high << 32 | low;
                        if in_a_copy(at.wrapping_sub(k))
                            && let Some(record) = record(word.slot, word.entry)
                            && let Some(key) = key(&record)
                        {
                            // What the bind found or copied for itself no record names.
                            let named = (names_a_place(&record) && address(&record) == at).then_some(at);
                            bound.ask(Ask::Memory { key, stores: false, named });
                        }
                    }
                    _ => {}
                }
            }
        }
        for at in facts.in_memory.iter().filter(|at| Some(at.slot) != version_checked) {
            let Some(record) = record(at.slot, at.entry) else { continue };
            if self.reads_a_copy(&record, k) {
                count_copied(pipeline, plan, at, bound, &record);
            }
            let value = record[WORD_SLOT];
            let marks = at_bind::marks(value & SLOT_MASK).unwrap_or(Marks::NONE);
            if marks.any() || value & SLOT_MASK == NULL_SLOT && structure_of(&record, marks).is_some() {
                self.note_ask(facts, marks, value, ((at.slot, at.entry), None), &record, at.pixel, bound);
            } else if shows_memory(&record)
                && names_a_place(&record)
                && in_a_copy(address(&record).wrapping_sub(k))
                && let Some(key) = key(&record)
            {
                bound.ask(Ask::Memory { key, stores: facts.stores[usize::from(at.pixel)], named: Some(address(&record)) });
            }
        }
    }

    /// Whether the address a shader finds in a table in memory for `record` is a copy's, which the title's program did not mean. A record that names no place is set right in the bind's own table.
    fn reads_a_copy(&self, record: &Words, k: u64) -> bool {
        let found = || key(record).and_then(|key| self.records.list.found.get(&key)).map(Found::card);
        let card = if names_a_place(record) { Some(address(record)) } else { found() };
        shows_memory(record) && card.is_some_and(|card| in_a_copy(card.wrapping_sub(k)))
    }

    #[allow(clippy::too_many_arguments)]
    fn note_ask(&mut self, facts: &Facts, marks: Marks, value: u32, (table, word): ((u8, u16), Option<u8>), record: &Words, pixel: bool, bound: &mut Bound) {
        let Some(key) = key(record) else { return };
        if let Some((number, title)) = structure_of(record, marks) {
            return bound.ask(Ask::Structure(Traced { title, number, key, table, value, at: word }));
        }
        if !marks.any() {
            return;
        }
        if marks.has(Marks::WRITTEN) || marks.has(Marks::COPY) {
            let named = marks.has(Marks::COPY).then(|| address(record));
            return bound.ask(Ask::Memory { key, stores: facts.stores[usize::from(pixel)], named });
        }
        let slot = value & SLOT_MASK;
        bound.ask(Ask::Image { slot, word: word.map(|at| (at, value)) });
        // Not of a stage that only loads through such views: its twin holds nothing to bring back.
        if marks.has(Marks::STORED)
            && facts.stores_images[usize::from(pixel)]
            && let Some((image, _)) = self.image_in(slot)
        {
            // Ahead of the title's barriers behind the draw, which ask the twin.
            image.note_bound();
            if let ShownImage::Object(ShownObject { whole: CellImage::Made { made, .. }, .. }) = image
            {
                bound.stored.push(Arc::downgrade(&made.0));
            }
        }
    }

    /// The image `slot` shows and its view, asked once a list: a slot a list found in a table keeps both as long as the list lives, whatever becomes of the title's texture.
    fn image_in(&mut self, slot: u32) -> Option<&(ShownImage, View)> {
        let images = &mut self.records.list.images;
        if !images.contains_key(&slot) {
            images.insert(slot, at_bind::viewed_in(slot)?);
        }
        images.get(&slot)
    }

    /// Does for each noted entry what today's bind does. An entry it fails for reads null, as there; one whose shader reads the table in memory cannot be made null, and then the bind is refused for the reason given.
    pub(super) fn use_asked(&mut self, list: &HostList, pipeline: &str, bound: &mut Bound) -> Result<(), Traced> {
        for i in 0..bound.asks.len() {
            match bound.asks[i] {
                Ask::Memory { key, stores, named } => self.use_memory(list, pipeline, key, stores, named),
                Ask::Image { slot, word } => {
                    let failed = self.use_image(list, slot) == Refresh::Failed;
                    if failed {
                        report::fault(F::ImageUnused, &pipeline, &(slot, word.map(|word| word.0)));
                    }
                    if let Some((at, value)) = word {
                        bound.walked.push[usize::from(at)] = if failed { NULL_SLOT } else { value };
                    }
                }
                Ask::Structure(traced) => {
                    let shows = use_structure(list, pipeline, &traced);
                    match traced.at {
                        Some(at) => bound.walked.push[usize::from(at)] = shows,
                        None if shows == traced.value => {}
                        None => return Err(traced),
                    }
                }
            }
        }
        Ok(())
    }

    fn use_image(&mut self, list: &HostList, slot: u32) -> Refresh {
        if self.records.list.images_used.contains(&slot) {
            return Refresh::Cached;
        }
        report::add(N::Refreshed, 1);
        let Some((ShownImage::Object(object), view)) = self.image_in(slot).cloned() else { return Refresh::Failed };
        let CellImage::Made { made, .. } = &object.whole else { return Refresh::Failed };
        let ImageUse { shown, guard, source } = ImageUse::of(&view, made);
        let Some(side) = side_of(&object, &shown, source.as_ref().map(|source| source.0)) else { return Refresh::Failed };
        let used = refresh_texture_with(list, &shown, guard.as_ref(), &side, |list, placed, name| {
            match source.as_ref().and_then(|source| source.1.as_ref()).map(|cell| cell.image()) {
                Some(CellImage::Made { made: from, .. }) => crate::texture::alias_between(list, (placed, &made.0), (name, &from.0)),
                // Nobody has used it on the host yet. A list that writes it may run later than this one and be sent ahead, so it is made now, as on the slot lists.
                Some(CellImage::NotMade) => crate::texture::alias(list, placed, name),
                Some(CellImage::Refused | CellImage::Ended) | None => false,
            }
        });
        if used == Refresh::Cached {
            self.records.list.images_used.insert(slot);
        }
        used
    }

    /// Where the card reads root view `slot`; `None` if today's bind refuses the draw for it. What lies at the title's own address needs no look at each bind.
    /// `program`: the pipeline's name and its first shader's hash, to name it where the title is wrong.
    pub(super) fn root_view_card(&mut self, list: &HostList, program: [&str; 2], compute: bool, slot: u8, bound: &mut Bound) -> Option<u64> {
        let Some(&Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot)) else { return Some(0) };
        if crate::shadow::in_null_page(address) {
            return Some(0);
        }
        let [name, hash] = program;
        crate::fixed::past_end::root_view(address, size, false, (hash, RootDescKind::Srv as u8, slot), || format!("{name} (records, root {slot})"));
        if let CardAt::Final(card) = card_of(address, size.max(1)) {
            crate::pieces::stale::root_view(address, name, slot);
            crate::heapfeed::root_view(address, false, || format!("a records pipeline (root {slot})"));
            crate::packets::check::views::placed(address, card);
            return Some(card);
        }
        bound.tied = true;
        report::add(N::RootViewsFound, 1);
        // The title's memory at its own address has zeros behind it for a read that wrong data carries past the table's end (`ROOT_VIEW_TAIL`); a copy has not.
        let copied = crate::fixed::past_end::NOTHING_BEHIND.hit();
        if should_warn_pow2(copied) {
            tracing::error!(pipeline = name, shader = hash, slot, address = format_args!("{address:#x}"), copied, "records: a root view is read from a copy with no zeros behind it (counted; said at each count that doubles)");
        }
        let nothing = vesuvite_gpu_abi::BdaBuffer { addr: 0, size_bytes: 0, _pad: 0 };
        self.resolve_root_desc(list, compute, RootDescKind::Srv, slot, false, false, nothing).map(|found| found.addr)
    }

    /// Has `list` use the buffers of the view heap its shaders pick by index: at its submission, whatever the heap names then (`descriptor::before_submission`). Only a pick that may store asks at the bind too, as later binds of the list ask what it writes; and at every such bind, as a copy can join the heap in the bind of another list.
    pub(super) fn use_picked(&mut self, list: &HostList, stores: bool) {
        report::add(N::Picked, 1);
        list.note_picks_records();
        if !stores {
            return;
        }
        report::add(N::PicksStore, 1);
        if self.records.list.picked.is_some_and(at_bind::picks_stand) {
            report::add(N::PicksStood, 1);
            return;
        }
        self.records.list.picked = at_bind::refresh_picked_buffers(list, true);
    }
}

/// The shaders of `list` pick ray structures of the view heap by index, as its records are when the list runs: which those are is asked at its submission (`at_bind::hold_picked_structures`).
pub(super) fn use_picked_structures(list: &HostList, pipeline: &str) {
    list.note_picks_structures();
    if first_refusal("picks_structures", pipeline) {
        tracing::warn!(pipeline, "records: a program that picks its ray structure from the view heap is bound for the first time: its records form was compared as text and with rays of a test, and nobody ever saw its picture (said once a pipeline)");
    }
    // The host block, which every bind names, had it made if it can be.
    if crate::rt::counts_bda().is_none() {
        report::add(N::RaysMissed, 1);
        if first_refusal("rays_missed", pipeline) {
            tracing::warn!(pipeline, "records: a program picks ray structures before the host traces rays: they all miss, where the slot lists refuse the bind (counted; said once a pipeline)");
        }
    }
}

/// Has `list` trace what stands as a top level at the title's address now, and gives the slot word that shows it: that and no other, as the list holds nothing else.
///
/// The title builds on a list, behind its fill of the tables that name the structure: in place as a rule, so the slot in the table is right. Where the top level moved or ended, its number has the slot by now, unless the title wrote another view over the last place of this one: then the bind makes a slot. Without one, null: rays miss.
fn use_structure(list: &HostList, pipeline: &str, traced: &Traced) -> u32 {
    let &Traced { title, number, key, table, value, .. } = traced;
    report::add(N::Structures, 1);
    let Some(top) = crate::rt::traced(list, title, pipeline, table.1.into()) else {
        report::add(N::RaysMissed, 1);
        if first_refusal("rays_missed", pipeline) {
            tracing::warn!(pipeline, ?table, title = format_args!("{title:#x}"), "records: a program traces rays before the host does: they all miss, where the slot lists refuse the bind (counted; said once a pipeline)");
        }
        return NULL_SLOT;
    };
    let shows = |slot: u32| at_bind::shows_structure(slot & SLOT_MASK, top.handle());
    if shows(value) {
        return value;
    }
    let mut now = at_bind::slot_now(number);
    if !shows(now) {
        // Its view was written before the host traced rays, or the change is noted and not worked off.
        cardrec::changed(Key::Structure(title));
        cardrec::work_off();
        now = at_bind::slot_now(number);
    }
    let made = || view_held(key).and_then(|view| at_bind::slot_for_structure(&view.view(), key, top.clone()));
    let Some(slot) = Some(now).filter(|&slot| shows(slot)).or_else(made) else {
        report::fault(F::NoStructureSlot, &pipeline, &format_args!("{table:?}, the structure at {title:#x}: no slot shows {:?}", top.handle()));
        return NULL_SLOT;
    };
    report::add(N::StructuresMoved, 1);
    if named::on()
        && let Ok(record) = pack(Content::Numbered { number, slot }, key)
    {
        // Beside the one in the table, which the walk told of.
        list.named.note(|| list.live_serial(), pipeline, std::iter::once((table.0, table.1, record, 0)));
    }
    slot
}

/// How a list uses the image of a slot for the view it was made for, where that is one of placed memory: as a view of the texture the image is of. The title may end its textures meanwhile, on other threads: each is a name here, followed only under the lock of the table it was found in, and for what it has on the host its cell is held.
pub(super) struct ImageUse {
    pub(super) shown: View,
    /// The texture made for such views, where the image is its own.
    pub(super) guard: Option<PlacedRef>,
    /// And then the title's texture that the host writes at the address, whose texels are to go into it.
    source: Option<(usize, Option<Arc<ObjectCell>>)>,
}

impl ImageUse {
    pub(super) fn of(view: &View, made: &Made) -> Self {
        let View::Placed(unordered, resource, desc) = view else { return Self { shown: view.clone(), guard: None, source: None } };
        let words = desc.first_chunk().copied();
        let shown = |name: usize| if *unordered { View::Unordered(name, 0, words) } else { View::Shader(name, words) };
        let named = |this: This| (this as usize, cell_of(this));
        let has_it = |cell: &Option<Arc<ObjectCell>>| {
            let image = cell.as_ref().map(|cell| cell.image());
            matches!(image, Some(CellImage::Made { made: ref now, .. }) if Arc::ptr_eq(&now.0, &made.0))
        };
        if let Some(PlacedNames::Target(at) | PlacedNames::Cast(at, _)) = placed_names(view, named)
            && has_it(&at.1)
        {
            return Self { shown: shown(at.0), guard: None, source: None };
        }
        let address = placed_address(desc);
        if has_it(&placed_cell(address, resource))
            && let Some(guard) = texture_at(address, resource)
        {
            let source = if *unordered { None } else { alias_at(address, resource, named) };
            return Self { shown: shown(guard.this() as usize), guard: Some(guard), source };
        }
        // Another texture lies there by now. The table shows the one it was filled with, which its slot keeps.
        Self { shown: shown(Arc::as_ptr(&made.0) as usize), guard: None, source: None }
    }
}

/// Today's description of the host images behind `shown`, with those of `object`, which the slot in the table shows. `alias`: the texture whose texels go into them first ([`ImageUse::source`]).
pub(super) fn side_of(object: &ShownObject, shown: &View, alias: Option<usize>) -> Option<TextureSide> {
    let CellImage::Made { made, .. } = &object.whole else { return None };
    match shown {
        View::Shader(_, words) => {
            let side = TextureSide::shader(made.clone(), words.as_ref());
            let shows_twin = side.twin.as_ref().is_some_and(|twin| Arc::ptr_eq(&twin.colour, &object.image));
            Some(TextureSide { image: Some(object.image.image), shows_twin, alias, ..side })
        }
        View::Unordered(..) => {
            let (copy, twin) = made.clone();
            Some(TextureSide { image: Some(copy.image), copy: Some(copy), twin, ..TextureSide::default() })
        }
        _ => None,
    }
}

#[cfg(test)]
#[path = "uses_tests.rs"]
mod tests;

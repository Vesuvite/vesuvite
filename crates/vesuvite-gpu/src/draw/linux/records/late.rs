//! Entries whose record does not say where the card finds them: the bind asks for them as the slot lists' bind does, and for them alone.
//!
//! | The record says | The bind |
//! |---|---|
//! | bytes and no slot: not at a place the card can name yet | finds or makes the copy (`shadow::find`), brings it up to date on the list and names it |
//! | constants, slot not made, and the shader wants one | makes the slot |
//! | constants shorter than the shader reads | has the list copy them with zeros behind |
//!
//! The record itself stays as it is: its writer stores it anew once the memory moved (`cardrec::memory_moved`). A slot made here is held by the list's clock number alone.
//!
//! Where a shader reads the table in memory, the bind gets a table of its own with these entries set right.

use std::sync::Arc;

use vesuvite_gpu_abi::push_plan::{CONSTANT_END, PUSH_WORDS, What};
use vesuvite_gpu_abi::view_record::{
    LAST_HALF, NULL_SLOT, NUMBERED, SLOT_MASK, START_SHIFT, STRIDE_MASK, TAG_BYTE, UNMADE_SLOT, VIEW_WORDS, WORD_ADDRESS, WORD_SHAPE, WORD_SIZE, WORD_SLOT,
    ZEROS, key_of, start_in_descriptor,
};

use super::super::{Ask as Asked, State, Who, arena_oom, first_refusal, refresh_copy};
use super::super::{ArenaSite, BdaArena};
use super::differs::own_table::{self, OwnTable};
use super::facts::Facts;
use super::live::Bound;
use super::report::{self, F, N};
use super::walk::put;
use super::{Late, Short, Table};
use crate::descriptor::cardrec::{at_bind, versions};
use crate::descriptor::host::{buffer_copy, buffer_range, constant_bytes, constant_place, constants_read};
use crate::descriptor::View;
use crate::descriptor::held::{Held, view_held};
use crate::fixed::{CardAt, HeapName, card_of};
use crate::host::{HeapCopy, HostList};
use crate::packets::check;

pub(super) type Words = [u32; VIEW_WORDS];

/// Memory a bind found for a record that names none, for as long as the list goes on and no memory moves.
#[derive(Clone, Copy, Debug)]
pub(super) struct Found {
    /// The title's address of the view, and the card's.
    title: u64,
    card: u64,
    size: u32,
    stride: u32,
    /// [`NULL_SLOT`] until a shader asks for one.
    slot: u32,
    /// The list was told of a store through the view.
    stores: bool,
}

impl Found {
    pub(super) fn card(&self) -> u64 {
        self.card
    }

    pub(super) fn slot(&self) -> u32 {
        self.slot
    }

    fn slot_word(&self) -> u32 {
        if self.slot == NULL_SLOT { NULL_SLOT } else { self.slot | start_in_descriptor(self.card) << START_SHIFT }
    }

    /// `record` with what was found in its place.
    fn into_record(self, mut record: Words) -> Words {
        (record[WORD_ADDRESS], record[WORD_ADDRESS + 1]) = (self.card as u32, (self.card >> 32) as u32);
        (record[WORD_SIZE], record[WORD_SLOT]) = (self.size, self.slot_word());
        record
    }
}

pub(super) fn address(record: &Words) -> u64 {
    u64::from(record[WORD_ADDRESS + 1]) << 32 | u64::from(record[WORD_ADDRESS])
}

/// The key of the view a record is of; `None` for words that are no record.
pub(super) fn key(record: &Words) -> Option<u64> {
    let [.., a, b, c, d] = *record;
    const { assert!(LAST_HALF == VIEW_WORDS - 4) };
    key_of([a, b, c, d]).filter(|_| record[WORD_SHAPE] & 0xff << 24 == TAG_BYTE)
}

/// The view of memory under `key`, the key of a record that a bind of `pipeline` reads, also of a resource that ended while the list was live. One that ended before is a fault: counted and named.
fn view_read(pipeline: &str, key: u64) -> Option<Held> {
    let view = view_held(key);
    match view {
        Some(Held::Stands(_)) => {}
        Some(Held::Ended(_)) => report::add(N::EndedViews, 1),
        None => report::fault(F::ViewEnded, &pipeline, &format_args!("view {} of generation {:#x}", key as u32, key >> 32)),
    }
    view
}

/// Whether `record` shows memory.
pub(super) fn shows_memory(record: &Words) -> bool {
    record[WORD_SIZE] != 0 && record[WORD_SHAPE] & NUMBERED == 0
}

/// Whether a record of memory has the address the card reads it at; else it has the title's.
pub(super) fn names_a_place(record: &Words) -> bool {
    record[WORD_SLOT] & SLOT_MASK != NULL_SLOT
}

/// Whether a record of memory lacks a slot, for whatever reason.
fn lacks_a_slot(record: &Words) -> bool {
    shows_memory(record) && matches!(record[WORD_SLOT] & SLOT_MASK, NULL_SLOT | UNMADE_SLOT)
}

impl State {
    /// Sets right what the walk of `bound` left open; The root slot of a table that needs one of the bind's own and gets no room: the shaders must not read the title's. `tables`: by root slot, as the walk read them. `version_checked`: the persistent table was looked through with these very bytes.
    pub(super) fn settle_late(&mut self, list: &HostList, pipeline: &str, facts: &Facts, tables: &[Table<'_>], version_checked: Option<u8>, bound: &mut Bound) -> Result<(), u8> {
        let late = std::mem::take(&mut bound.walked.late);
        for late in &late {
            bound.tied = true;
            let record = tables.get(usize::from(late.slot)).and_then(|table| table.record(late.entry));
            // Of a table in memory the bind makes its own below.
            if let (Some(record), false) = (record, matches!(late.what, What::Check { .. })) {
                self.late_word(list, pipeline, facts, late, &record, &mut bound.walked.push);
            }
        }
        bound.walked.late = late;
        self.title_words(facts, tables, bound);
        let shorts = bound.walked.short.clone();
        for short in shorts.iter() {
            if let Some(at) = short.at {
                bound.tied = true;
                let record = tables.get(usize::from(short.slot)).and_then(|table| table.record(short.entry));
                let card = self.padded(list, pipeline, facts, short, record.as_ref());
                put(&mut bound.walked.push, at, card);
            }
        }
        let mut slots: Vec<u8> = facts.in_memory.iter().map(|at| at.slot).collect();
        slots.dedup();
        for slot in slots.into_iter().filter(|&slot| Some(slot) != version_checked) {
            let Some(table) = tables.get(usize::from(slot)) else { continue };
            if let Some(card) = self.own_table(list, pipeline, facts, slot, table, &shorts, bound) {
                bound.tied = true;
                let card = card.ok_or(slot)?;
                facts.table_words.iter().filter(|word| word.0 == slot).for_each(|word| bound.walked.push[usize::from(word.1)] = card);
            }
        }
        Ok(())
    }

    fn late_word(&mut self, list: &HostList, pipeline: &str, facts: &Facts, late: &Late, record: &Words, push: &mut [u32; PUSH_WORDS as usize]) {
        let Some(found) = self.found(list, pipeline, record, facts.stores[usize::from(late.pixel)], late.what == What::Slot) else { return };
        match late.what {
            What::Slot => push[usize::from(late.at)] = found.slot_word(),
            What::Constant { end } => {
                let card = if found.size >= end {
                    found.card
                } else {
                    let short = Short { at: Some(late.at), slot: late.slot, entry: late.entry, address: found.card, size: found.size, end };
                    self.padded(list, pipeline, facts, &short, Some(record))
                };
                put(push, late.at, card);
            }
            What::Records => push[usize::from(late.at)] = found.size / found.stride.max(1),
            What::TitleAddress => put(push, late.at, found.title),
            What::CardAddress => put(push, late.at, found.card),
            What::Check { .. } => {}
        }
    }

    /// Where the card finds the memory of `record`, which lacks a slot; brought up to date on `list`. `None`: nowhere, and today's bind has a null view there too (counted).
    fn found(&mut self, list: &HostList, pipeline: &str, record: &Words, stores: bool, with_slot: bool) -> Option<Found> {
        let key = key(record)?;
        let known = self.records.list.found.get(&key).copied();
        let told = |found: &Found| found.stores || !stores;
        let view = match known {
            Some(found) if told(&found) && (found.slot != NULL_SLOT || !with_slot) => return Some(found),
            _ => view_read(pipeline, key)?.view(),
        };
        let mut found = match known {
            Some(found) if told(&found) => found,
            None if record[WORD_SLOT] & SLOT_MASK == UNMADE_SLOT => {
                Found { title: memory_of(&view)?.0, card: address(record), size: record[WORD_SIZE], stride: record[WORD_SHAPE] & STRIDE_MASK, slot: NULL_SLOT, stores: true }
            }
            // Not asked yet, or by a shader that only reads.
            known => {
                let Some((title, card, size)) = self.place_now(list, pipeline, &view, stores) else {
                    report::fault(F::Nowhere, &"a view", &view);
                    return None;
                };
                let slot = known.filter(|known| (known.card, known.size) == (card, size)).map_or(NULL_SLOT, |known| known.slot);
                if known.is_none() {
                    report::made_at_bind(HeapName::of(title));
                }
                Found { title, card, size, stride: record[WORD_SHAPE] & STRIDE_MASK, slot, stores }
            }
        };
        if with_slot {
            report::add(N::SlotsAtBind, 1);
            match at_bind::slot_at_bind(&view, found.card, found.size.into()) {
                Some(slot) => found.slot = slot,
                None => report::fault(F::NoSlot, &"a view", &view),
            }
        }
        self.records.list.found.insert(key, found);
        Some(found)
    }

    /// Where today's bind has the card read the memory of `view`: the title's address, the card's, and the bytes.
    fn place_now(&mut self, list: &HostList, pipeline: &str, view: &View, stores: bool) -> Option<(u64, u64, u32)> {
        if let View::Constant(at, size) = *view {
            let overtaken = report::a_list_that_went_wrote(at, size.into(), list.live_serial());
            let bytes = constant_bytes(size);
            if let Some(shadow) = self.memo.find(at, size.into()).map(Arc::clone)
                && let Some(card) = constant_place(&shadow, at, size)
            {
                let len = u64::from(size).min(shadow.left(at));
                if len > 0 {
                    shadow.refresh(list, at, len, Asked::sized(Who::TableCbv, len));
                }
                // No more than there is behind it: for memory at its own address the lookup goes by the first byte.
                return Some((at, card, u64::from(bytes).min(shadow.left(at)) as u32));
            }
            let copy = self.constants_in_arena(list, pipeline, at, size, bytes, overtaken)?;
            constants_copied(view);
            return Some((at, copy, bytes));
        }
        let (shadow, at, len) = buffer_copy(view)?;
        refresh_copy(list, view, &shadow, at, len, stores, None);
        Some((at, shadow.gpu(at), u32::try_from(len).ok()?))
    }

    /// `size` bytes of constants at title address `at` and zeros up to `room`, in memory of the list's; they are read when the list is submitted. `overtaken`: the answer of [`report::a_list_that_went_wrote`] before anybody asked who has these bytes, or a list that is declared and sent in between is missed by both.
    fn constants_in_arena(&mut self, list: &HostList, pipeline: &str, at: u64, size: u32, room: u32, overtaken: bool) -> Option<u64> {
        let named = (at, size, room);
        if let Some(&card) = self.records.list.copied.get(&named) {
            return Some(card);
        }
        let Ok(arena) = BdaArena::get() else {
            arena_oom(list, ArenaSite::CbvStaging);
            return None;
        };
        let card = self.stage_constants(list, arena, at, size, room.max(size) as usize, |into| crate::host::read_into(at as *const u8, into))?;
        self.records.list.copied.insert(named, card);
        // The title's bytes are the right ones only if no list that runs before this one writes them.
        let (from, to) = (at as usize, at as usize + size as usize);
        if !overtaken {
            list.note_heap_copy(HeapCopy { from, to, pipeline: pipeline.into() });
        }
        Some(card)
    }

    /// The card address of constants that are shorter than the shader reads: a copy with zeros behind, as the console reads them. Counted, and each pipeline with one is named once. Where the CPU's bytes may not be the card's, the card makes the copy (`super::on_card`). If it cannot, the view itself: its own bytes are right, and those past its end are the neighbour's. If the card has no memory up to where the shader reads, the zeros, as a read of nothing loses the device. Both are faults.
    fn padded(&mut self, list: &HostList, pipeline: &str, facts: &Facts, short: &Short, record: Option<&Words>) -> u64 {
        report::add(N::Short, 1);
        if first_refusal("short_constants", pipeline) {
            tracing::info!(pipeline, slot = short.slot, entry = short.entry, bytes = short.size, read_to = short.end, "records: constants shorter than the program reads, read from a copy with zeros behind (said once a pipeline)");
        }
        let view = record.and_then(key).and_then(|key| view_read(pipeline, key)).map(Held::view);
        let title = view.as_ref().and_then(memory_of);
        let overtaken = title.is_some_and(|(at, _)| report::a_list_that_went_wrote(at, short.size.into(), list.live_serial()));
        let room = short.end.next_multiple_of(16);
        let copy = title.and_then(|(at, bytes)| match self.cpu_has(list, at, bytes) {
            true => self.constants_in_arena(list, pipeline, at, short.size, room, overtaken).inspect(|_| view.iter().for_each(constants_copied)),
            false => self.copied_on_card(list, at, short.size, room),
        });
        if let Some(copy) = copy {
            return copy;
        }
        if title.is_some_and(|(at, _)| self.is_there(at, short.address, short.end.into())) {
            report::fault(F::ShortUncopied, &pipeline, &(short.slot, short.entry, view));
            return short.address;
        }
        report::fault(F::ShortUnmapped, &pipeline, &(short.slot, short.entry, view));
        const { assert!(CONSTANT_END as u64 <= ZEROS.len, "no plan reads past the zeros") };
        crate::fixed::zeros_card() + (u64::from(facts.k_high) << 32)
    }

    /// Whether `card`, where the card reads title memory `at`, has `len` bytes behind it: the title's memory there, or the copy it lies in.
    fn is_there(&mut self, at: u64, card: u64, len: u64) -> bool {
        let title = card_of(at, len);
        title == CardAt::Final(card) || title == CardAt::Copy(card) || self.memo.find(at, 1).is_some_and(|copy| copy.gpu(at) == card && copy.left(at) >= len)
    }

    /// Whether title memory has what the card has at `at`, as far as `list` can know by now. Of the graphics heap, where the title fills pages before a bind: all but what only the card writes. Of other memory, as long as no shader was ever bound to write it.
    fn cpu_has(&mut self, list: &HostList, at: u64, bytes: u64) -> bool {
        if HeapName::of(at) == HeapName::Graphics {
            return !crate::heapfeed::may_be_the_cards(at, bytes, list.live_serial());
        }
        self.memo.find(at, bytes).is_none_or(|copy| !copy.ever_gpu_written() && !copy.only_the_card_has_it())
    }

    /// Sets the words that ask for the title's own address, which a record of memory in a copy does not hold. Of one that names no place [`Self::late_word`] set it, or left 0 where the card has the memory nowhere.
    fn title_words(&mut self, facts: &Facts, tables: &[Table<'_>], bound: &mut Bound) {
        for word in &facts.title_words {
            let record = tables.get(usize::from(word.slot)).and_then(|table| table.record(word.entry));
            let title = record.filter(|record| shows_memory(record) && names_a_place(record)).as_ref().and_then(key).and_then(view_held).and_then(|held| memory_of(&held.view()));
            if let Some((title, _)) = title {
                put(&mut bound.walked.push, word.at, title);
            }
        }
    }

    /// The low half of the card address of a table for this list alone, where the shaders of `facts` read entries of `table` that its bytes on the card do not say right; `None` if they do, `Some(None)` if there is no room for one.
    #[allow(clippy::too_many_arguments)]
    fn own_table(&mut self, list: &HostList, pipeline: &str, facts: &Facts, slot: u8, table: &Table<'_>, shorts: &[Short], bound: &Bound) -> Option<Option<u32>> {
        let all_shorts = shorts;
        let shorts = shorts.iter().filter(|short| short.at.is_none() && short.slot == slot);
        let read = facts.in_memory.iter().filter(|at| at.slot == slot);
        let lacks = |entry: u16| table.record(entry).is_some_and(|record| key(&record).is_some() && lacks_a_slot(&record));
        if !bound.masked.contains(&slot) && shorts.clone().next().is_none() && !read.clone().any(|at| lacks(at.entry)) {
            return None;
        }
        let named = (table.card, slot, bound.pipeline);
        if let Some(&card) = self.records.list.tables.get(&named) {
            return Some(Some(card));
        }
        let faults = own_table::faults();
        // Why, before the entries are set right.
        let has_no = |entry: u16, which: fn(u32) -> bool| lacks(entry) && table.record(entry).is_some_and(|record| which(record[WORD_SLOT] & SLOT_MASK));
        let slotless = read.clone().map(|at| at.entry).find(|&entry| has_no(entry, |slot| slot == UNMADE_SLOT));
        let homeless = read.clone().any(|at| has_no(at.entry, |slot| slot != UNMADE_SLOT));
        // An entry without a place reads as too short as well.
        let short = shorts.clone().any(|short| !lacks(short.entry));
        let on_card = self.records.list.on_card.len();
        let null_record = vesuvite_gpu_abi::view_record::null_with_zeros(0, crate::fixed::zeros_card());
        let mut records: Vec<Words> = (0..table.records.len() as u16).filter_map(|entry| table.record(entry)).map(|record| if key(&record).is_some() { record } else { null_record }).collect();
        let named_entries = facts.lens.get(usize::from(slot)).copied().unwrap_or(0).into();
        if records.len() < named_entries {
            records.resize(named_entries, null_record);
        }
        for at in read.filter(|at| lacks(at.entry)) {
            let record = &mut records[usize::from(at.entry)];
            *record = match self.found(list, pipeline, record, facts.stores[usize::from(at.pixel)], true) {
                Some(found) => found.into_record(*record),
                None => null_record,
            };
        }
        // Both stages may read the entry, each to an end of its own: the one copy it names has zeros up to the further one.
        let mut furthest: Vec<&Short> = shorts.collect();
        furthest.sort_by_key(|short| (short.entry, std::cmp::Reverse(short.end)));
        furthest.dedup_by_key(|short| short.entry);
        for short in furthest {
            let entry = usize::from(short.entry);
            let Some(record) = records.get(entry).copied() else { continue };
            let sized = if key(&record).is_some() && shows_memory(&record) { record[WORD_SIZE] } else { 0 };
            let card = match sized {
                0 => crate::fixed::zeros_card() + (u64::from(facts.k_high) << 32),
                size if size >= short.end => continue,
                size => self.padded(list, pipeline, facts, &Short { size, address: address(&record), ..*short }, Some(&record)),
            };
            (records[entry][WORD_ADDRESS], records[entry][WORD_ADDRESS + 1]) = (card as u32, (card >> 32) as u32);
        }
        report::add(N::OwnTables, 1);
        for (why, is) in [(N::OwnForSlotless, slotless.is_some()), (N::OwnForHomeless, homeless), (N::OwnForShort, short), (N::OwnForUnnamed, bound.masked.contains(&slot))] {
            report::add(why, is.into());
        }
        if let Some(entry) = slotless {
            report::slotless(pipeline, slot, entry);
        }
        let Some(version) = versions::for_a_bind(records) else { return Some(None) };
        list.retain_arc(&version);
        self.compare_own_table(pipeline, facts, &OwnTable { slot, title: table, own: version.records(), shorts: all_shorts, faults }, bound.seen);
        if check::on() || crate::host::micro_capture::capture_window_open() {
            self.records.list.own.insert(version.card(), Arc::clone(&version));
        }
        // One that names a copy made on the card is this bind's alone.
        if self.records.list.on_card.len() == on_card {
            self.records.list.tables.insert(named, version.card());
        }
        Some(Some(version.card()))
    }

    /// Brings memory in a copy, or that shaders may write, up to date on `list` as today's bind does. `named`: the card address the record has, where that is a copy's.
    pub(super) fn use_memory(&mut self, list: &HostList, pipeline: &str, key: u64, stores: bool, named: Option<u64>) {
        if self.has_refreshed(key, stores) {
            return;
        }
        // The title released it: its copy stays for the lists of then as it is (`crate::shadow::leaving`), and nothing comes to it any more.
        let Some(Held::Stands(view)) = view_read(pipeline, key) else { return };
        report::add(N::Refreshed, 1);
        let _ = self.refresh_view(list, key, &view, stores);
        // Its bytes come no more once title memory has another copy.
        if let (Some(named), Some((at, len))) = (named, memory_of(&view))
            && self.memo.find(at, len).is_some_and(|copy| copy.gpu(at) != named)
        {
            report::fault(F::OldCopy, &"a view", &view);
        }
    }
}

/// For the check of late packets: the bind gives its shaders the constants of `view` in a copy that the CPU fills. Told at every use of a copy the list has already, as each is of another bind of the title's; the card gets the bytes of the submission.
fn constants_copied(view: &View) {
    if let View::Constant(at, size) = *view {
        check::constants_copied(at, constants_read(size));
    }
}

/// The title memory a view of constants or a buffer shows, and its bytes.
pub(super) fn memory_of(view: &View) -> Option<(u64, u64)> {
    match *view {
        View::Constant(at, size) => (at != 0 && size != 0).then(|| (at, constant_bytes(size).into())),
        _ => buffer_range(view).filter(|&(_, len)| len != 0),
    }
}

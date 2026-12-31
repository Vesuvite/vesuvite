//! A descriptor table as its bind finds it and as each draw that reads it does: here what the binds of slot lists read, and what [`super::records`] shares with them.

use super::told::{Case, Explained, Kind, N, Skipped, Weight, add, differs, explained, skip};
use super::slots::{Backing, Would};
use super::records::AsRecords;
use super::{Reader, Resolved, bytes, hex, sum};
use crate::descriptor::View;
use crate::descriptor::cardrec::TableNote;
use crate::tablefill::{self, Described};
use vesuvite_gpu_abi::view_record::{LAST_HALF, SAMPLER_WORDS, VIEW_WORDS, WORD_ADDRESS, WORD_SLOT, key_of, unpack_sampler};

/// The entries kept of a table that no layout describes; a draw says which of them it reads.
const WINDOW: u32 = 64;
const VIEW_BYTES: usize = 4 * VIEW_WORDS;
const SAMPLER_BYTES: usize = 4 * SAMPLER_WORDS;

/// The record of one entry.
#[derive(Clone, Copy)]
pub(super) struct Entry {
    pub(super) index: u32,
    /// Its view's number and generation, as `draw`'s `record_key` gives them.
    pub(super) key: u64,
    /// Of all other words but `placed`.
    rest: u64,
    /// Of a view, its card address and slot: the layer writes these anew where memory or an image moves.
    placed: [u32; 3],
    /// The view stands: the generation is still its own.
    stands: bool,
    /// The resource or address the view names.
    names: u64,
    /// The view is one of constants.
    constant: bool,
    /// The title released that before the call, and older lists keep it until they have run.
    pub(super) released: bool,
}

impl Entry {
    fn read(index: u32, record: &[u8]) -> Self {
        let word = |k: usize| u32::from_le_bytes(record[4 * k..4 * k + 4].try_into().expect("four bytes"));
        let (key, placed, others) = if record.len() == VIEW_BYTES {
            const { assert!(WORD_ADDRESS == 0 && WORD_SLOT == LAST_HALF) };
            (key_of(std::array::from_fn(|k| word(LAST_HALF + k))), [word(0), word(1), word(WORD_SLOT)], &record[8..4 * LAST_HALF])
        } else {
            (unpack_sampler(std::array::from_fn(word)).map(|(_, key)| key), [0; 3], &record[..4])
        };
        let key = key.unwrap_or(0);
        let view = (key != 0).then(|| crate::descriptor::view_of_key(key)).flatten();
        Self { index, key, rest: sum(others), placed, stands: view.is_some(), names: view.as_ref().map_or(0, names), constant: matches!(view, Some(View::Constant(..))), released: false }
    }

    /// The entry `index` of `table`, whose records are `step` bytes each.
    pub(super) fn at(table: &[u8], step: usize, index: u32) -> Option<Self> {
        let at = index as usize * step;
        Some(Self::read(index, table.get(at..at + step)?))
    }

    /// The same record now.
    pub(super) fn now(self) -> Self {
        Self { stands: self.key != 0 && crate::descriptor::key_alive(self.key), ..self }
    }

    /// Whether it is `then` but for what the layer writes itself: where the card has what the view shows, and a null record once the view has ended.
    fn moved_from(&self, then: &Self) -> bool {
        self.key == then.key && (self.rest == then.rest || !self.stands)
    }

    fn said(&self) -> String {
        match (self.key, self.stands) {
            (0, _) => "no view".into(),
            (key, false) => format!("view {} of generation {:#x}, which has ended", key as u32, key >> 32),
            (key, true) => format!("view {} of generation {:#x}, of {:#x}", key as u32, key >> 32, self.names),
        }
    }
}

fn names(view: &View) -> u64 {
    match view {
        View::Constant(address, _) => *address,
        View::Shader(resource, _) | View::Unordered(resource, _, _) => *resource as u64,
        View::Placed(_, _, desc) => u64::from(desc[10]) | u64::from(desc[11]) << 32,
        View::Sampler(_) | View::ConsoleSampler(_) => 0,
    }
}

/// A table at its bind.
pub(super) struct Bound {
    pub(super) handle: u64,
    described: Described,
    /// Of the layout's bytes and the table's; none for a table without a layout, of which `entries` are the first [`WINDOW`].
    sums: Option<[u64; 2]>,
    samplers: bool,
    pub(super) entries: Vec<Entry>,
    /// For draws of records; none of samplers.
    pub(super) records: Option<AsRecords>,
    /// The constant views, by address, length and the hash of their bytes.
    constants: Vec<(u64, usize, u64)>,
    /// The kinds of difference already told of it.
    told: u32,
    _weight: Weight,
}

/// The bytes of the layout and the table that `described` gives for the table at `handle`; none if either cannot be read.
fn whole(handle: u64, described: Described) -> Option<[Vec<u8>; 2]> {
    let (at, len, count) = tablefill::layout_bytes(described)?;
    Some([bytes(at, len)?, bytes(handle, count as usize * VIEW_BYTES)?])
}

/// The records from `handle` on as far as its heap goes, [`WINDOW`] at most, and whether they are samplers.
fn window(handle: u64) -> Option<(bool, Vec<u8>)> {
    let (samplers, left) = crate::descriptor::records_from(handle)?;
    let step = if samplers { SAMPLER_BYTES } else { VIEW_BYTES };
    Some((samplers, bytes(handle, left.min(WINDOW) as usize * step)?))
}

/// Whether the title released what the view under `key` names, and older lists keep it until they have run.
pub(super) fn released(key: u64) -> bool {
    match (key != 0).then(|| crate::descriptor::view_of_key(key)).flatten() {
        Some(View::Shader(object, _) | View::Unordered(object, _, _)) => crate::list::releases::holds(object),
        Some(view @ View::Placed(..)) => crate::list::waits_at(names(&view)),
        _ => false,
    }
}

impl Bound {
    /// The table at `handle` as the title binds it; none if too much is kept.
    pub(super) fn at_call(handle: u64, described: Described, note: &TableNote) -> Option<Self> {
        let mut bound = Self { handle, described, sums: None, samplers: false, entries: Vec::new(), records: None, constants: Vec::new(), told: 0, _weight: Weight::default() };
        let mut own = Vec::new();
        if described != Described::None {
            match whole(handle, described) {
                Some([layout, table]) => {
                    bound.sums = Some([sum(&layout), sum(&table)]);
                    let mut listed = Vec::new();
                    tablefill::entries(described, &mut listed);
                    bound.entries = listed.iter().filter_map(|e| Entry::at(&table, VIEW_BYTES, e & tablefill::INDEX)).collect();
                    own = table;
                }
                None => skip(Skipped::Unreadable, 1),
            }
        } else if let Some((samplers, table)) = window(handle) {
            let step = if samplers { SAMPLER_BYTES } else { VIEW_BYTES };
            bound.samplers = samplers;
            bound.entries = (0..(table.len() / step) as u32).filter_map(|k| Entry::at(&table, step, k)).collect();
            own = table;
        } else {
            skip(Skipped::NoHeap, 1);
        }
        bound.entries.iter_mut().for_each(|entry| entry.released = released(entry.key));
        if !bound.samplers {
            bound.records = Some(AsRecords::at_call(note, &own, &bound.entries));
        }
        // A version has the views of its table but for a write between the two looks.
        let versioned = bound.records.iter().flat_map(|records| records.versioned()).filter(|own| bound.entries.iter().all(|entry| entry.key != own.key));
        for key in bound.entries.iter().chain(versioned).map(|entry| entry.key).filter(|&key| key != 0) {
            match crate::descriptor::view_of_key(key) {
                Some(View::Constant(address, size)) => {
                    let len = crate::descriptor::host::constants_read(size);
                    if let Some(all) = bytes(address, len) {
                        bound.constants.push((address, len, sum(&all)));
                    }
                }
                _ => {}
            }
        }
        bound._weight = Weight::of(size_of::<Self>() + size_of_val(&*bound.entries) + bound.records.as_ref().map_or(0, AsRecords::weight) + size_of_val(&*bound.constants))?;
        Some(bound)
    }

    /// The hash kept of the constants at `address`, if this table names them.
    pub(super) fn constants(&self, address: u64, len: usize) -> Option<u64> {
        self.constants.iter().find(|&&(at, long, _)| (at, long) == (address, len)).map(|&(_, _, sum)| sum)
    }

    pub(super) fn is_persistent(&self) -> bool {
        matches!(self.described, Described::Persistent(_))
    }

    /// Whether address and slot in the table's records are the layer's to write anew behind the title's back: of any but those the title fills once for a draw.
    fn placed_by_the_layer(&self) -> bool {
        !self.samplers && !matches!(self.described, Described::Transient(_))
    }

    /// A draw at `place` reads the table by `reader`, of one without a layout the entries `read`: those whose record or view is another; none if no entry can be held against the call.
    pub(super) fn compare(&mut self, reader: Reader, read: &[u32], place: &str) -> Option<Vec<u32>> {
        if self.sums.is_some() {
            return self.compare_whole(reader, place);
        }
        if self.entries.is_empty() {
            skip(Skipped::TableUnkept, 1);
            return None;
        }
        self.compare_window(reader, read, place)
    }

    fn compare_whole(&mut self, reader: Reader, place: &str) -> Option<Vec<u32>> {
        let Some([layout, table]) = whole(self.handle, self.described) else {
            skip(Skipped::Unreadable, 1);
            return None;
        };
        let [layout_then, table_then] = self.sums?;
        add(N::Tables, 1);
        let layout_now = sum(&layout);
        if layout_now != layout_then {
            self.differs(Kind::Layout, place, || ("hash of the table's layout".into(), hex(layout_then), hex(layout_now)));
            return None;
        }
        let named = self.entries.iter().filter(|e| e.key != 0).count();
        add(N::Entries, named as u64);
        skip(Skipped::NoView, (self.entries.len() - named) as u64);
        let table_now = sum(&table);
        let changed = table_now != table_then;
        let (mut found, mut told) = (false, Vec::new());
        for k in 0..self.entries.len() {
            let then = self.entries[k];
            let now = if changed { Entry::at(&table, VIEW_BYTES, then.index).unwrap_or(then) } else { then.now() };
            found |= self.compare_entry(reader, then, now, place, &mut told);
        }
        if changed && !found && !self.placed_by_the_layer() {
            self.differs(Kind::Unlisted, place, || ("hash of the table's bytes, no entry of its layout being another".into(), hex(table_then), hex(table_now)));
        }
        Some(told)
    }

    fn compare_window(&mut self, reader: Reader, read: &[u32], place: &str) -> Option<Vec<u32>> {
        let Some((samplers, table)) = window(self.handle).filter(|(samplers, _)| *samplers == self.samplers) else {
            skip(Skipped::Unreadable, 1);
            return None;
        };
        add(N::Tables, 1);
        let mut told = Vec::new();
        let step = if samplers { SAMPLER_BYTES } else { VIEW_BYTES };
        for &index in read {
            let (Some(&then), Some(now)) = (self.entries.get(index as usize), Entry::at(&table, step, index)) else {
                skip(Skipped::PastWindow, 1);
                continue;
            };
            match then.key {
                0 => skip(Skipped::NoView, 1),
                _ => add(if samplers { N::Samplers } else { N::Entries }, 1),
            }
            self.compare_entry(reader, then, now, place, &mut told);
        }
        Some(told)
    }

    /// Whether `now` is another record than `then`; an entry with any difference goes into `told`.
    pub(super) fn compare_entry(&mut self, reader: Reader, then: Entry, mut now: Entry, place: &str, told: &mut Vec<u32>) -> bool {
        if (now.placed, now.rest) != (then.placed, then.rest) && now.moved_from(&then) && self.placed_by_the_layer() {
            skip(Skipped::PlacedAnew, 1);
            (now.placed, now.rest) = (then.placed, then.rest);
        }
        if reader == Reader::Records && then.stands && !now.stands && !then.released && now.key == then.key && self.held_for_records(then.index, then.key) {
            explained(Explained::EndedHeld, || Case { place: place.to_owned(), field: format!("entry {}", then.index), call: then.said(), run: now.said(), address: self.handle });
            now.stands = true;
        }
        if (now.key, now.rest, now.placed, now.stands) != (then.key, then.rest, then.placed, then.stands) {
            told.push(then.index);
        }
        let entry = |what: &str| format!("entry {}{what}", then.index);
        if now.key != then.key {
            let kind = if self.samplers { Kind::Sampler } else { Kind::Entry };
            self.differs(kind, place, || (entry(""), then.said(), now.said()));
        } else if (now.rest, now.placed) != (then.rest, then.placed) {
            let said = |of: &Entry| format!("{}, address and slot {:x?}", hex(of.rest), of.placed);
            self.differs(Kind::Words, place, || (entry(", hash of the words beside its view"), said(&then), said(&now)));
        } else if now.stands != then.stands && then.released {
            skip(Skipped::Released, 1);
        } else if now.stands != then.stands {
            self.differs(Kind::Ended, place, || (entry(""), then.said(), now.said()));
        }
        (now.key, now.rest, now.placed) != (then.key, then.rest, then.placed)
    }

    /// What the bind of `reader` resolved the entries to, against what they would have resolved to at the call, but for those in `told`.
    pub(super) fn compare_resolved(&mut self, reader: Reader, resolved: Option<&Resolved>, told: &[u32], place: &str) {
        let Some(resolved) = resolved.filter(|resolved| resolved.handle == self.handle) else {
            skip(Skipped::Unbound, 1);
            return;
        };
        for &(index, run) in &resolved.entries {
            let Some((entry, would)) = self.entry_for(reader, index) else {
                if !resolved.every {
                    skip(if self.sums.is_some() { Skipped::Unlisted } else { Skipped::PastWindow }, 1);
                }
                continue;
            };
            if told.contains(&index) {
                skip(Skipped::RecordTold, 1);
                continue;
            }
            let judged = match would {
                // Shorter than the program reads them.
                Would::Is(call) if reader == Reader::Records && entry.constant && run == Some(Backing::Copied) && !call.is_null() && *call != Backing::Copied => Judged::Not(Skipped::ShortCopied),
                Would::Is(call) if reader == Reader::Records && entry.constant && run == Some(Backing::CopiedOnCard) && !call.is_null() => Judged::Not(Skipped::ShortOnCard),
                would => match judged(would, run) {
                    // Found anew behind the end of its object, whose copy went: the title's memory is the call's.
                    Judged::Other(_) if reader == Reader::Records && run.is_some_and(|run| !run.is_null()) && entry.stands && !entry.now().stands && !matches!(run, Some(Backing::Image(_) | Backing::Structure(_))) => {
                        Judged::Explained(Explained::EndedHeld, "its object ended since".to_owned())
                    }
                    judged => judged,
                },
            };
            let known = if let Would::Is(call) = would { Some(*call) } else { None };
            if reader == Reader::Records && !matches!(judged, Judged::Not(_)) && run.is_some() {
                add(N::ResolvedRecords, 1);
            }
            if entry.constant && run.is_some() && matches!(judged, Judged::Same | Judged::Other(_)) {
                add(N::ConstantViews, 1);
                if !matches!(run, Some(Backing::Copied | Backing::CopiedOnCard)) {
                    skip(Skipped::ConstantBytes, 1);
                }
            }
            match (judged, run) {
                (Judged::Same, _) => add(N::Resolved, 1),
                (Judged::Explained(why, note), run) => {
                    add(N::Resolved, 1);
                    let said = |shown: Option<Backing>| shown.map_or_else(|| "nothing".into(), Backing::said);
                    explained(why, || Case { place: place.to_owned(), field: format!("what entry {index}, a view of {:#x}, resolves to; {note}", entry.names), call: said(known), run: said(run), address: self.handle });
                }
                (Judged::Not(why), _) => skip(why, 1),
                (Judged::Other(call), Some(run)) => {
                    add(N::Resolved, 1);
                    let names = entry.names;
                    self.differs(other(call, run), place, || (format!("what entry {index}, a view of {names:#x}, resolves to"), call.map_or_else(|| "something".into(), Backing::said), run.said()));
                }
                (Judged::Other(_), None) => skip(Skipped::SlotUntold, 1),
            }
        }
    }

    /// Once for each kind: a table is read by many draws.
    pub(super) fn differs(&mut self, kind: Kind, place: &str, what: impl FnOnce() -> (String, String, String)) {
        let bit = 1 << kind as u32;
        if self.told & bit == 0 {
            self.told |= bit;
            differs(kind, || {
                let (field, call, run) = what();
                Case { place: place.to_owned(), field, call, run, address: self.handle }
            });
        }
    }
}

pub(super) fn constants_gone(key: u64) -> bool {
    match crate::descriptor::view_of_key(key) {
        Some(View::Constant(address, size)) => bytes(address, crate::descriptor::host::constants_read(size)).is_none(),
        _ => false,
    }
}

/// What a bind resolved an entry to, by what its call found.
pub(super) enum Judged {
    Same,
    /// Another thing than this, where the call knew it.
    Other(Option<Backing>),
    /// Another thing, and the one that the console reads.
    Explained(Explained, String),
    Not(Skipped),
}

pub(super) fn judged(call: &Would, run: Option<Backing>) -> Judged {
    let Some(run) = run else { return Judged::Not(Skipped::SlotUntold) };
    let against = |call: Backing| if call.same(run) { Judged::Same } else { Judged::Other(Some(call)) };
    match call {
        Would::Is(call) => against(*call),
        Would::Something(_) if run.is_null() => Judged::Other(None),
        Would::Something(why) | Would::Not(why) => Judged::Not(*why),
    }
}

fn other(call: Option<Backing>, run: Backing) -> Kind {
    match (call, run) {
        (_, Backing::Null(_)) => Kind::Nulled,
        (Some(Backing::Null(_)), _) => Kind::NoLongerNull,
        (_, Backing::Image(_)) => Kind::Image,
        _ => Kind::Copy,
    }
}

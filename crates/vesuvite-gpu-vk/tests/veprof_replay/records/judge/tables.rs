//! What the card finds in the tables the push words name: each record against the captured view of its entry, and against the push words taken from the same entry.
//!
//! | The table is | Its address | Its records |
//! |---|---|---|
//! | the title's own | the title's | held against the views |
//! | a version, or one of the bind's own | the layer's to choose, but never the title's | the same |
//! | the null table | [`NULL_TABLE`] | none, so no view may be captured of it |
//! | not known to the game | not comparable | not comparable |
//!
//! A shader reads some records in the table itself; of the others it has only push words, and what they are taken from may still be unfinished.

use vesuvite_gpu_abi::view_record::{WORD_ADDRESS, WORD_SLOT};
use vesuvite_perf_format::v1::BoundTableKind;

use crate::gpu::records_host::addresses::table_reads;

use super::super::super::types::NullViewEvidence;
use super::*;

/// Kinds of what is not comparable in a table.
pub(super) const LEFTOVERS: &str = "leftovers at table entries the title left empty, of which no module here reads a word";
pub(super) const PLACELESS: &str = "records that name no place yet, whose memory the bind looked for";
pub(super) const STRIDE_UNKNOWN: &str = "strides of the shader's, as none is recorded";
pub(super) const PADDED: &str = "constants shorter than the shader reads, in a copy with zeros behind";
pub(super) const UNNAMED: &str = "tables the game could not name";
const OF_UNNAMED: &str = "records of tables the game could not name";
pub(super) const NO_VIEW: &str = "records of table entries the recording has no view of";
const NOT_LISTED: &str = "captured entries of a table this form of the program does not read";
/// Of a recording that holds no tables.
pub(super) const NOT_HELD: &str = "records read in a table's memory";

const COMPUTED: &str = "loads from a table at places that are not literal";
const UNFOLLOWED: &str = "modules whose loads from tables could not be followed";

/// All 8 words of a record.
const WHOLE: u8 = u8::MAX;

/// Where a record was found.
#[derive(Clone, Copy, Debug)]
pub(super) enum Found {
    /// At a place of the view heap. `null`: the draw found no view there although the title has one.
    Picked { null: bool },
    Table(InTable),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct InTable {
    pub(super) slot: u8,
    pub(super) entry: u32,
    /// The words of the record a shader loads from the table itself, a bit each.
    pub(super) read: u8,
    /// The title has a view there, and the bind gave its shaders null.
    pub(super) null: bool,
    /// The table was made for this bind alone.
    pub(super) of_the_bind: bool,
    /// Constants the shaders read there, up to this byte.
    pub(super) end: Option<u32>,
    /// The push words taken from the entry: its slot, and the address of its constants.
    pub(super) pushed: [Option<u64>; 2],
}

/// What a record's parts are counted under.
pub(super) struct Kinds {
    pub(super) kind: &'static str,
    pub(super) address: &'static str,
    pub(super) bytes: &'static str,
    pub(super) stride: &'static str,
}

impl Found {
    pub(super) const fn kinds(self) -> Kinds {
        match self {
            Self::Picked { .. } => Kinds { kind: "kinds of picked records", address: "addresses in picked records", bytes: "bytes in picked records", stride: "strides in picked records" },
            Self::Table(_) => Kinds { kind: "kinds of records in tables", address: "addresses in records of tables", bytes: "bytes in records of tables", stride: "strides in records of tables" },
        }
    }

    pub(super) const fn null(self) -> bool {
        match self {
            Self::Picked { null } | Self::Table(InTable { null, .. }) => null,
        }
    }

    /// Whether a shader may load one of `words` of the record itself.
    pub(super) const fn reads(self, words: u8) -> bool {
        match self {
            Self::Picked { .. } => true,
            Self::Table(at) => at.read & words != 0,
        }
    }

    pub(super) const fn is_read(self) -> bool {
        self.reads(WHOLE)
    }

    /// Where a shader takes neither slot nor address from the record, the bind may have looked for the memory and pushed them.
    pub(super) const fn may_lack_a_place(self) -> bool {
        !self.reads(1 << WORD_ADDRESS | 1 << (WORD_ADDRESS + 1) | 1 << WORD_SLOT)
    }

    /// Constants of a picked record may have no slot; for a table a shader reads, the bind makes one.
    pub(super) const fn may_lack_a_slot(self) -> bool {
        match self {
            Self::Picked { .. } => true,
            Self::Table(at) => at.read & 1 << WORD_SLOT == 0,
        }
    }

    /// `none`: the entries of tables whose stride the replay took from the shader.
    pub(super) fn stride_is_recorded(self, none: &BTreeSet<(Option<u8>, u32)>) -> bool {
        match self {
            Self::Picked { .. } => true,
            Self::Table(at) => !none.contains(&(Some(at.slot), at.entry)),
        }
    }
}

impl Judge<'_> {
    fn recorded_table(&self, slot: u8) -> Option<(&v1::BoundTable, BoundTableKind)> {
        let table = self.records.tables.iter().find(|table| table.root_slot == u32::from(slot))?;
        Some((table, BoundTableKind::try_from(table.kind).unwrap_or(BoundTableKind::Unspecified)))
    }

    /// Whether the shaders may have been given a table with this bind's own records at `slot`.
    pub(super) fn has_a_table_of_its_own(&self, slot: u8) -> bool {
        match self.recorded_table(slot) {
            Some((_, kind)) => matches!(kind, BoundTableKind::OfTheBind | BoundTableKind::Unknown),
            None => self.records.own_tables.contains(&u32::from(slot)),
        }
    }

    /// The push word `games` of a table, in a recording that says what lies there. `title`: the title's address of it.
    pub(super) fn named_table(&mut self, slot: u8, place: &str, games: u64, title: u64) {
        let Some((table, kind)) = self.recorded_table(slot) else {
            return self.wrong(place, "no table recorded of it", "one");
        };
        let card = u64::from(table.card);
        if games != card {
            return self.wrong(place, format_args!("{games:#x}"), format_args!("{card:#x}, where the recording has its records from"));
        }
        // The word is the lower half of an address.
        let title = title & low(32);
        let own = self.records.own_tables.contains(&u32::from(slot));
        match kind {
            BoundTableKind::Title if own => self.wrong(place, "the title's own table", "one of the layer's, by the list of those"),
            BoundTableKind::Title => self.equal("tables", place, games, title),
            BoundTableKind::Nulls => self.equal("tables", place, games, NULL_TABLE.at),
            BoundTableKind::Version if !own => self.wrong(place, "a version of the title's table", "none, by the list of the layer's tables"),
            BoundTableKind::Version | BoundTableKind::OfTheBind => {
                self.compared("tables of the layer's, by their records", 1);
                if games == title || !games.is_multiple_of(VIEW_BYTES) || games < NULL_PAGE || HELD.holds(games, 1) {
                    self.wrong(place, format_args!("{games:#x}"), format_args!("a table of the layer's in place of the one at {title:#x}, in no memory of the title's"));
                }
            }
            BoundTableKind::Unknown | BoundTableKind::Unspecified => self.open_at(place, UNNAMED),
        }
    }

    /// What the modules of `set` load of tables' records, beside what the push plans say.
    pub(super) fn reads_of(&mut self, set: Option<&RecordsSet>) {
        if self.records.tables.is_empty() {
            return;
        }
        for stage in set.iter().flat_map(|set| &set.stages) {
            match table_reads(&stage.spirv_words, &stage.plan) {
                Ok(reads) => {
                    self.open(COMPUTED, reads.computed.len());
                    for (at, words) in reads.words {
                        *self.reads.entry(at).or_default() |= words;
                    }
                }
                Err(_) => self.open(UNFOLLOWED, 1),
            }
        }
    }

    /// The records of every table the recording holds.
    pub(super) fn tables(&mut self) {
        let records = self.records;
        for table in &records.tables {
            let root = self.plans.first().and_then(|plan| plan.roots.iter().find(|root| u32::from(root.slot) == table.root_slot && root.kind == RootKind::Table));
            let Some(slot) = root.map(|root| root.slot) else {
                self.wrong(&format!("the table of root parameter {}", table.root_slot), "one recorded", "no table there in the push plans");
                continue;
            };
            match BoundTableKind::try_from(table.kind) {
                Ok(BoundTableKind::Nulls) => self.nothing_but_nulls(slot),
                Ok(kind @ (BoundTableKind::Title | BoundTableKind::Version | BoundTableKind::OfTheBind)) => self.records_of(slot, table, kind),
                // Its word is counted, and in `not_recorded_in_tables` what is read there.
                Ok(BoundTableKind::Unknown | BoundTableKind::Unspecified) | Err(_) => {}
            }
        }
    }

    /// The captured view of `entry`: both stages have one table.
    fn view_at(&self, slot: u8, entry: u32) -> Result<View, NoForm> {
        self.title.entry(self.plans.first().map_or(Side::First, |plan| plan.side), slot, entry)
    }

    fn nothing_but_nulls(&mut self, slot: u8) {
        let entries: BTreeSet<u32> = self.lists.guest.views.keys().filter(|p| is_table(p.source) && p.root_slot == slot).map(|p| p.offset).collect();
        for entry in entries {
            if let Ok(view @ (View::Memory { .. } | View::Image { .. })) = self.view_at(slot, entry) {
                return self.wrong(&format!("entry {entry} of table {slot} in memory"), "the table of nulls", format_args!("{view:x?}"));
            }
        }
        self.compared("tables without any view", 1);
    }

    fn records_of(&mut self, slot: u8, table: &v1::BoundTable, kind: BoundTableKind) {
        for record in &table.entries {
            let entry = record.entry;
            let place = format!("entry {entry} of table {slot} in memory");
            let Ok(words) = <[u32; 8]>::try_from(record.words.as_slice()) else {
                self.wrong(&place, format_args!("{} words", record.words.len()), 8);
                continue;
            };
            let view = match self.view_at(slot, entry) {
                Ok(view) => view,
                Err(NoForm::NotCaptured { .. }) => {
                    self.open_at(&place, NO_VIEW);
                    continue;
                }
                Err(why) => {
                    self.wrong(&place, "a record", why);
                    continue;
                }
            };
            let words_of = self.plans.iter().flat_map(|plan| &plan.words).filter(|w| (w.slot, u32::from(w.entry)) == (slot, entry));
            let checks: Vec<u32> = words_of.clone().filter(|w| w.what.kind() == Kind::Check).filter_map(|w| w.what.end()).collect();
            let pushed = |kind: Kind| self.entries.get(&(slot, u16::try_from(entry).ok()?, kind)).map(|said| said.0);
            let found = InTable {
                slot,
                entry,
                // The recorder lists what the plans name and what a shader reads in memory, so one no plan names is of the latter.
                // Of one it names, a module may still load a word the plan has none for, such as the stride.
                read: if !checks.is_empty() || words_of.count() == 0 { WHOLE } else { self.reads.get(&(slot, entry)).copied().unwrap_or(0) },
                null: self.lists.guest.null_views.iter().any(|(&(_, of, at), &why)| (of, at) == (slot, entry) && why == NullViewEvidence::GuestViewNotNull),
                of_the_bind: kind == BoundTableKind::OfTheBind,
                end: checks.into_iter().max(),
                pushed: [pushed(Kind::Slot), pushed(Kind::Constant)],
            };
            let bound = self.bound(Some(slot), entry).map(|b| (b.title_gpu_va, b.dxgi_format));
            self.record(&place, words, view, bound, Found::Table(found));
        }
        // An entry past the table's end is not listed, and reads as null.
        let named: BTreeSet<u32> = self.plans.iter().flat_map(|plan| &plan.words).filter(|w| w.slot == slot).map(|w| w.entry.into()).collect();
        for entry in named.into_iter().filter(|&entry| table.entries.iter().all(|record| record.entry != entry)) {
            if let Ok(view @ (View::Memory { .. } | View::Image { .. })) = self.view_at(slot, entry) {
                self.wrong(&format!("entry {entry} of table {slot} in memory"), "no record: the table ends before it", format_args!("{view:x?}"));
            }
        }
    }

    /// The slot word of a record. Where a push word was taken from the same entry, both name one slot.
    pub(super) fn record_slot(&mut self, place: &str, word: u64, view: View, bound: Option<(u64, u32)>, found: Found) {
        let place = format!("{place}, slot");
        let Found::Table(at) = found else { return self.slot(&place, None, word, view, bound) };
        let entry = (at.slot, at.entry);
        match at.pushed[0] {
            Some(said) if said != word => self.wrong(&place, format_args!("{word:#x}"), format_args!("{said:#x}, by the push word of the entry")),
            said => {
                self.slot(&place, Some(entry), word, view, bound);
                if said.is_some() {
                    self.slot_attested(word as u32 & SLOT_MASK, entry);
                }
            }
        }
    }

    pub(super) fn record_stride(&mut self, place: &str, games: u32, ours: u32, found: Found) {
        if found.stride_is_recorded(&self.lists.guest.strides_not_recorded) {
            self.equal(found.kinds().stride, &format!("{place}, stride"), games.into(), ours.into());
        } else {
            // Counted with the others of the case.
            self.out.open_at.insert((place.to_owned(), STRIDE_UNKNOWN));
        }
    }

    /// The address of a record of memory. `title` and `bytes`: the captured view's.
    pub(super) fn record_address(&mut self, place: &str, games: u64, title: u64, bytes: u64, found: Found) {
        let place = format!("{place}, address");
        let kind = found.kinds().address;
        let Found::Table(at) = found else { return self.address(kind, &place, games, title) };
        if at.of_the_bind && at.end.is_some_and(|end| bytes < end.into()) {
            if self.is_padded(games, title) {
                self.open_at(&place, PADDED);
            } else {
                self.wrong(&place, format_args!("{games:#x}"), format_args!("{bytes} bytes at {title:#x}, of which the shader reads more: a copy with zeros behind"));
            }
            return;
        }
        match at.pushed[1] {
            Some(said) if said != games => self.wrong(&place, format_args!("{games:#x}"), format_args!("{said:#x}, by the push words of the entry")),
            _ => self.address(kind, &place, games, title),
        }
    }

    /// What is captured of `entries`, the table entries the shaders may read in memory, and stands in no record.
    pub(super) fn not_recorded_in_tables(&mut self, entries: &BTreeSet<(u8, u32)>) {
        if self.records.tables.is_empty() {
            return self.open(NOT_HELD, entries.len());
        }
        for &(slot, entry) in entries {
            match self.recorded_table(slot) {
                // Held against the views in `nothing_but_nulls`; a table that is missing is a fault of its word.
                None | Some((_, BoundTableKind::Nulls)) => {}
                Some((_, BoundTableKind::Unknown | BoundTableKind::Unspecified)) => self.open(OF_UNNAMED, 1),
                Some((table, _)) if table.entries.iter().any(|record| record.entry == entry) => {}
                Some(_) => self.open(NOT_LISTED, 1),
            }
        }
    }
}

#[cfg(test)]
#[path = "tables_tests.rs"]
mod tests;

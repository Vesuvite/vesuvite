//! A table as draws of records read it: the slots and addresses in its records are what the shaders get, and of a persistent table they read the version of their list's call, never the title's own bytes.

use vesuvite_gpu_abi::view_record::VIEW_WORDS;

use super::slots::{Backing, Would};
use super::tables::{Bound, Entry, constants_gone, released};
use super::told::{Kind, N, Skipped, add, skip};
use super::{Reader, hex, sum};
use crate::descriptor::cardrec::{TableNote, named, peek};
use crate::descriptor::cardrec::versions::TableVersion;
use crate::descriptor::held::view_held;

type Words = [u32; VIEW_WORDS];

/// Beside what the slot lists read of the same table.
pub(super) struct AsRecords {
    /// `None`: they read the title's own table.
    version: Option<Version>,
    /// By entry of [`Self::entries`], what a bind at the call would have had the shader find.
    pub(super) would: Vec<Would>,
    /// How often its slot had been handed out at the call (`named::handed`); 0 without `VSV_RECORD_CHECK`.
    handed: Vec<u32>,
}

struct Version {
    card: u32,
    sum: u64,
    /// The entries that the table's layout names, as the version has them.
    entries: Vec<Entry>,
}

fn bytes(records: &[Words]) -> Vec<u8> {
    records.iter().flatten().flat_map(|word| word.to_le_bytes()).collect()
}

fn words(record: &[u8]) -> Option<Words> {
    let mut words = [0; VIEW_WORDS];
    for (word, bytes) in words.iter_mut().zip(record.get(..4 * VIEW_WORDS)?.chunks_exact(4)) {
        *word = u32::from_le_bytes(bytes.try_into().ok()?);
    }
    Some(words)
}

fn would(entry: &Entry, record: &[u8]) -> Would {
    let Some(record) = words(record) else { return Would::Not(Skipped::Unreadable) };
    match peek::would(&record) {
        Would::Is(Backing::Copied) if constants_gone(entry.key) => Would::Is(Backing::Null("its memory cannot be read")),
        would => would,
    }
}

impl AsRecords {
    /// Of a table of views that the title binds with `note`, whose own bytes are `table` and whose entries are `entries`. In the title's call, behind the fill.
    pub(super) fn at_call(note: &TableNote, table: &[u8], entries: &[Entry]) -> Self {
        let of = |entries: &[Entry], table: &[u8]| {
            let record = |entry: &Entry| table.get(entry.index as usize * 4 * VIEW_WORDS..).unwrap_or(&[]).to_vec();
            let handed = |entry: &Entry| words(&record(entry)).map_or(0, |record| named::handed(&record));
            (entries.iter().map(|entry| would(entry, &record(entry))).collect(), entries.iter().map(handed).collect())
        };
        let TableNote::Version(version) = note else {
            let (would, handed) = of(entries, table);
            return Self { version: None, would, handed };
        };
        add(N::VersionsBound, 1);
        let table = bytes(version.records());
        let mut own: Vec<Entry> = entries.iter().filter_map(|entry| Entry::at(&table, 4 * VIEW_WORDS, entry.index)).collect();
        own.iter_mut().for_each(|entry| entry.released = released(entry.key));
        let (would, handed) = of(&own, &table);
        Self { version: Some(Version { card: version.card(), sum: sum(&table), entries: own }), would, handed }
    }

    /// The entries of the version.
    pub(super) fn versioned(&self) -> &[Entry] {
        self.version.as_ref().map_or(&[], |version| &version.entries)
    }

    pub(super) fn weight(&self) -> usize {
        size_of_val(&*self.would) + size_of_val(&*self.handed) + size_of_val(self.versioned())
    }
}

impl Bound {
    /// The hand-out number of the slot that entry `index` named at the call, to a draw of records; 0 where none was kept.
    pub(super) fn handed(&self, index: u32) -> u32 {
        let Some(records) = &self.records else { return 0 };
        let entries = if records.version.is_some() { records.versioned() } else { &self.entries };
        entries.iter().position(|entry| entry.index == index).and_then(|at| records.handed.get(at).copied()).unwrap_or(0)
    }

    /// Whether what entry `index` named, whose view under `key` ended since the call, is what a draw of records reads all the same: an image by its slot, which the list holds, and memory by its view of then.
    pub(super) fn held_for_records(&self, index: u32, key: u64) -> bool {
        let image = |would: &Would| matches!(would, Would::Is(Backing::Image(_) | Backing::Structure(_)));
        self.entry_for(Reader::Records, index).is_some_and(|(_, would)| image(would)) || view_held(key).is_some()
    }

    /// The entry `index` as `reader` reads it, and what it would have found there at the call.
    pub(super) fn entry_for(&self, reader: Reader, index: u32) -> Option<(Entry, &Would)> {
        let (entries, would) = match (reader, &self.records) {
            (Reader::Records, Some(records)) if records.version.is_some() => (records.versioned(), &records.would),
            (Reader::Records, Some(records)) => (&*self.entries, &records.would),
            (Reader::Records, None) => return None,
        };
        let at = entries.iter().position(|entry| entry.index == index)?;
        Some((entries[at], would.get(at)?))
    }

    /// [`Bound::compare`] for a draw of records, whose list has `version` for the table: room and bytes are the call's, whatever the title has written into its table since.
    pub(super) fn compare_for_records(&mut self, version: Option<&TableVersion>, read: &[u32], place: &str) -> Option<Vec<u32>> {
        let then = self.records.as_ref().map(|records| records.version.as_ref().map(|version| (version.card, version.sum)));
        let now = version.map(|version| (version.card(), sum(&bytes(version.records()))));
        match (then, now) {
            // Of samplers, or of a table in no heap.
            (None, _) => self.compare(Reader::Records, read, place),
            (Some(None), None) if self.is_persistent() => {
                // Its bind is refused: there were no final records yet.
                skip(Skipped::Unbound, 1);
                None
            }
            (Some(None), None) => self.compare(Reader::Records, read, place),
            (Some(then), now) => {
                add(N::Tables, 1);
                add(N::Versions, 1);
                if then != now {
                    let said = |version: Option<(u32, u64)>| version.map_or_else(|| "none".into(), |(card, sum)| format!("in room {card:#x}, hash of its bytes {}", hex(sum)));
                    self.differs(Kind::Version, place, || ("the version of a persistent table".into(), said(then), said(now)));
                    return None;
                }
                Some(self.compare_version(place))
            }
        }
    }

    /// The views behind the version's records, which are the call's to the byte.
    fn compare_version(&mut self, place: &str) -> Vec<u32> {
        let mut told = Vec::new();
        for k in 0..self.records.as_ref().map_or(0, |records| records.versioned().len()) {
            let Some(&then) = self.records.as_ref().and_then(|records| records.versioned().get(k)) else { break };
            match then.key {
                0 => skip(Skipped::NoView, 1),
                _ => add(N::Entries, 1),
            }
            self.compare_entry(Reader::Records, then, then.now(), place, &mut told);
        }
        told
    }
}

#[cfg(test)]
mod tests {
    use super::super::late::{Late, checking};
    use super::super::{binds, locked, resolved};
    use super::*;

    /// A bind tells its own bind point's answers anew and leaves the other's.
    #[test]
    fn a_bind_of_one_bind_point_leaves_the_answers_of_the_other() {
        if !checking("packets::check::records::tests::a_bind_of_one_bind_point_leaves_the_answers_of_the_other") {
            return;
        }
        let late = Late::call();
        let tells = |compute| {
            binds(Reader::Records, compute);
            resolved(Reader::Records, (compute, 0), 0x1000, false, [(0, Some(Backing::Card(0x2000)))].into_iter());
        };
        let kept = |compute| locked(&late.sheet.ran).resolved.get(&(Reader::Records, compute, 0)).map(|resolved| resolved.entries.len());
        late.run(|| [false, true].map(tells));
        assert_eq!([false, true].map(kept), [Some(1); 2]);
        late.run(|| binds(Reader::Records, true));
        assert_eq!([false, true].map(kept), [Some(1), None], "a bind that is refused leaves none of its own");
    }
}

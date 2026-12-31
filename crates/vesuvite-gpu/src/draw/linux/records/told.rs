//! For the check of late packets: what a bind of records gave its shaders for each table entry they read, by the words it pushed and the table it named. Read behind the bind, at each draw, so that one which holds is looked at again as well.

use vesuvite_gpu_abi::push_plan::{PushPlan, What};
use vesuvite_gpu_abi::view_record::{NULL_SLOT, SLOT_MASK, ZEROS};

use super::super::{Root, State, tables::ReadTable};
use super::late::{self, Words};
use super::live::Bound;
use super::{Table, facts};
use crate::descriptor::cardrec::peek::{self, Says};
use crate::packets::check::slots::Backing;
use crate::packets::check::{self, Reader};
use crate::pipeline::host::HostPipeline;

impl State {
    /// The tables that a draw of `p`, whose layout has `plan`, reads: each once, with the entries that any of its stages names.
    pub(in crate::draw::linux) fn tables_of_records(&self, p: &HostPipeline, plan: &PushPlan) -> Vec<ReadTable> {
        let facts = facts::of(p, plan);
        let read = facts.table_words.iter().filter_map(|&(slot, _)| {
            let &Root::Table(handle) = self.roots_ref(p.compute).get(usize::from(slot))? else { return None };
            let samplers = self.heap_of(handle)?.samplers();
            let mut entries: Vec<u32> = facts.read.iter().filter(|read| read.0 == slot).map(|read| read.1.into()).collect();
            for table in p.stages.iter().flat_map(|stage| &stage.plan.tables).filter(|table| table.slot == slot) {
                entries.extend(self.entries_read(p.compute, table, samplers));
            }
            entries.sort_unstable();
            entries.dedup();
            let version = self.records.version(p.compute, slot, handle).cloned();
            (!entries.is_empty()).then_some(ReadTable { slot: slot.into(), handle, entries, version })
        });
        read.collect()
    }

    /// Tells the check what `bound` has its shaders find. Expects: only where late packets are checked, the answers of the bind before this one forgotten (`check::binds`), and no lock held that lock C is taken before.
    pub(super) fn tell_check(&self, plan: &PushPlan, facts: &facts::Facts, compute: bool, bound: &Bound) {
        let push = &bound.walked.push;
        let zeros = crate::fixed::zeros_card() + (u64::from(facts.k_high) << 32);
        for &(slot, at) in facts.table_words.iter() {
            let Some(&Root::Table(handle)) = self.roots_ref(compute).get(usize::from(slot)) else { continue };
            let table = self.bound_table(compute, slot, facts.lens.get(usize::from(slot)).copied().unwrap_or(0)).unwrap_or_else(Table::absent);
            let named = push[usize::from(at)];
            let own = self.records.list.own.get(&named);
            let mut told: Vec<(u32, Option<Backing>)> = Vec::new();
            for read in facts.in_memory.iter().filter(|read| read.slot == slot) {
                let shows = match own {
                    Some(own) => self.record_shows(own.records().get(usize::from(read.entry)), zeros),
                    None if named == table.card => self.record_shows(table.record(read.entry).as_ref(), zeros),
                    None => Some(Backing::Null("the pushed table is neither the title's nor one of the bind's own")),
                };
                told.push((read.entry.into(), shows));
            }
            for word in plan.first.iter().chain(&plan.pixel).flat_map(|stage| &stage.words).filter(|word| word.slot == slot) {
                let says = table.record(word.entry).as_ref().map_or(Says::Nothing, Says::of);
                let at = usize::from(word.at);
                let shows = match word.what {
                    What::Slot => self.slot_shows(says, push[at] & SLOT_MASK),
                    // Where an image is, the plan's words for memory are not of it.
                    What::Constant { .. } | What::CardAddress if !matches!(says, Says::Slot(_)) => self.address_shows(says, u64::from(push[at + 1]) << 32 | u64::from(push[at]), zeros),
                    _ => continue,
                };
                told.push((word.entry.into(), shows));
            }
            check::resolved(Reader::Records, (compute, slot.into()), handle, false, told.into_iter());
        }
    }

    /// What a shader finds that reads `record` in a table in memory.
    fn record_shows(&self, record: Option<&Words>, zeros: u64) -> Option<Backing> {
        match record.map_or(Says::Nothing, Says::of) {
            Says::Nothing => Some(Backing::Null("a null record")),
            Says::Slot(slot) => peek::slot_shows(slot),
            says @ Says::Memory { card, .. } => self.address_shows(says, card, zeros),
            Says::Homeless { .. } => Some(Backing::Null("a record of no place, left in the table")),
        }
    }

    /// What `slot` shows, pushed for an entry whose record says `says`.
    fn slot_shows(&self, says: Says, slot: u32) -> Option<Backing> {
        if slot == NULL_SLOT {
            return Some(Backing::Null("slot 0"));
        }
        match says {
            Says::Nothing => None,
            Says::Slot(_) => peek::slot_shows(slot),
            // Made by the bind for memory it found, or the record's own.
            Says::Memory { key, card } => peek::memory_shows(key, self.found_in(key, slot).unwrap_or(card)),
            Says::Homeless { key } => self.found_in(key, slot).and_then(|card| peek::memory_shows(key, card)),
        }
    }

    /// The card address of what the bind made `slot` for, if it did for the view under `key`.
    fn found_in(&self, key: u64, slot: u32) -> Option<u64> {
        self.records.list.found.get(&key).filter(|found| found.slot() == slot).map(late::Found::card)
    }

    /// The memory at `card`, given to a shader for an entry whose record says `says`.
    fn address_shows(&self, says: Says, card: u64, zeros: u64) -> Option<Backing> {
        if card == zeros || card == 0 {
            return Some(Backing::Null("the zeros"));
        }
        if self.records.list.copied.values().any(|&copy| copy == card) {
            return Some(Backing::Copied);
        }
        if self.is_copied_on_card(card) {
            return Some(Backing::CopiedOnCard);
        }
        match says {
            Says::Memory { key, .. } | Says::Homeless { key } => peek::memory_shows(key, card),
            Says::Nothing | Says::Slot(_) => None,
        }
    }
}

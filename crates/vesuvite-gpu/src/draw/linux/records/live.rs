//! The bind of a pipeline that reads records, in the title's draw or dispatch.
//!
//! A bind walks only where the pipeline, a table, a version or a root view changed since the last one at its bind point, or where that one rested on memory that may have moved ([`Bound::tied`]). Root constants alone are written again without a walk. What the shaders get is compared with what they have, and nothing is recorded if it is equal and the pipeline still bound.

use std::sync::{Arc, Weak};

use vesuvite_gpu_abi::push_plan::{HOST_BLOCK_AT, PUSH_WORDS, PushPlan, QUAD_MASK_AT, What};
use vesuvite_gpu_abi::{BackendError, CmdListHandle, DrawCall, HostBackend, PipelineId, RecordsBind};

use super::super::{Root, State, bind::kept_name, first_refusal};
use super::facts::{self, Facts, MOST_ROOTS, Names};
use super::late::Found;
use super::report::parts::{self, Part, part};
use super::report::{self, F, N};
use super::differs::compare_structures;
use super::uses::{Ask, use_picked_structures};
use super::walk::{self, put};
use super::{Table, TableBytes, Walked, host_block};
use crate::descriptor::View;
use crate::descriptor::cardrec::named;
use crate::descriptor::cardrec::now::ShownImage;
use crate::descriptor::cardrec::versions::TableVersion;
use crate::host::{FastMap, FastSet, HostList};
use crate::packets::check::{self, Reader};
use crate::pipeline::host::HostPipeline;
use crate::resource::HostTexture;
use crate::tablefill::Described;

/// What a call of the title changed at a bind point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(in crate::draw::linux) enum Changed {
    Constants = 1,
    /// A table, its version or fill, or a root view.
    Places = 2,
}

type Version = Option<(u64, Arc<TableVersion>)>;

/// The part of a recording state that binds of records keep. By bind point: graphics, compute.
#[derive(Default)]
pub(in crate::draw::linux) struct Records {
    /// Bits of [`Changed`] since the last bind.
    changed: [u8; 2],
    /// By root slot, the version of the persistent table the title bound there last, and its address.
    versions: [Vec<Version>; 2],
    pub(super) bound: [Option<Box<Bound>>; 2],
    pub(super) list: OfList,
}

/// What binds of one list found and need not find again. Dropped with the list, and all but the images where title memory may have moved.
#[derive(Default)]
pub(super) struct OfList {
    id: u64,
    seq: u64,
    told: u64,
    /// By view key.
    pub(super) found: FastMap<u64, Found>,
    /// Constants copied for the list: title address, bytes, room.
    pub(super) copied: FastMap<(u64, u32, u32), u64>,
    /// Of the bind under way: short constants that only the card has, copied there directly ahead of it (`super::on_card`).
    pub(super) on_card: Vec<super::on_card::Copied>,
    /// Tables of a bind's own, by the table they stand for, its root slot and the pipeline: the null table stands for any that is not there.
    pub(super) tables: FastMap<(u32, u8, Option<PipelineId>), u32>,
    /// Those tables by the low half of their card address, where late packets are checked or a recording runs.
    pub(super) own: FastMap<u32, Arc<TableVersion>>,
    pub(super) images: FastMap<u32, (ShownImage, View)>,
    /// Images the list uses already.
    pub(super) images_used: FastSet<u32>,
    /// The generation of the view heap's set of copies (`at_bind::picks_stand`) the list told its stores of last.
    pub(super) picked: Option<u64>,
    /// Versions whose slots the list was told of, by the pipeline that reads them.
    slots_noted: FastSet<(u32, Option<PipelineId>)>,
}

impl OfList {
    /// `told`: the list's own writes of title memory so far.
    fn enter(&mut self, id: u64, seq: u64, told: u64) {
        if self.id != id {
            *self = Self { id, seq, told, ..Self::default() };
        } else if self.seq != seq {
            (self.seq, self.told) = (seq, told);
            self.found.clear();
            self.copied.clear();
            self.tables.clear();
            self.images_used.clear();
        } else if self.told != told {
            // They may name constants copied before the write.
            self.told = told;
            self.tables.clear();
        }
    }
}

/// The last bind at a bind point.
pub(super) struct Bound {
    valid: bool,
    pub(super) pipeline: Option<PipelineId>,
    list: u64,
    /// `stage::seq`, `bufobj::opened` and the list's own writes of the graphics heap, before the walk.
    pub(super) seen: (u64, u64, u64),
    /// It rests on memory that is not at the title's address, or on a copy of title memory, so it holds only as long as none of these counts moves.
    pub(super) tied: bool,
    pub(super) walked: Walked,
    pub(super) asks: Vec<Ask>,
    /// The images its shaders may store to.
    pub(super) stored: Vec<Weak<HostTexture>>,
    /// By root slot, where the card reads each root view.
    pub(super) views: Vec<u64>,
    /// The walk is one that is compared: its ray structures wait until they were asked for ([`State::use_asked`]). Within: whether the outboxes of the final set were sent for it.
    pub(super) compared: Option<bool>,
    /// The root slots of tables read with entries their layout does not name, which are null.
    pub(super) masked: Vec<u8>,
    /// The persistent table of the walk by its place in the title's array, and its root slot.
    pub(super) persistent: Option<(u32, u8)>,
    /// The version whose entries were found good for `pipeline`: nothing to ask, nothing short.
    clean: Option<Arc<TableVersion>>,
    /// The words the backend has for the pipeline.
    sent: Option<[u32; PUSH_WORDS as usize]>,
}

impl Default for Bound {
    fn default() -> Self {
        Self {
            valid: false,
            pipeline: None,
            list: 0,
            seen: (0, 0, 0),
            tied: false,
            walked: Walked::new(),
            asks: Vec::new(),
            stored: Vec::new(),
            views: Vec::new(),
            compared: None,
            masked: Vec::new(),
            persistent: None,
            clean: None,
            sent: None,
        }
    }
}

impl Bound {
    pub(super) fn ask(&mut self, ask: Ask) {
        if matches!(ask, Ask::Memory { .. }) {
            self.tied = true;
        }
        if !self.asks.contains(&ask) {
            self.asks.push(ask);
        }
    }
}

impl Bound {
    /// Whether the image or ray structure in `slot` is asked for at each bind, which puts another slot in its push word where that is right: 0 for an image that cannot be used, the one of now for a structure that moved.
    pub(super) fn asks_anew(&self, slot: u32) -> bool {
        self.asks.iter().any(|ask| match ask {
            Ask::Image { slot: of, .. } => *of == slot,
            Ask::Structure(traced) => traced.names(slot),
            Ask::Memory { .. } => false,
        })
    }
}

impl Records {
    /// The version of the persistent table the title bound at `table` to root slot `slot`, if it is one.
    pub(super) fn version(&self, compute: bool, slot: u8, table: u64) -> Option<&Arc<TableVersion>> {
        self.versions[usize::from(compute)].get(usize::from(slot))?.as_ref().filter(|version| version.0 == table).map(|version| &version.1)
    }

    /// The title changed a root parameter at a bind point.
    #[inline]
    pub(in crate::draw::linux) fn note(&mut self, compute: bool, what: Changed) {
        self.changed[usize::from(compute)] |= what as u8;
    }

    /// The title bound the persistent table at `table` to root slot `slot`, whose bytes are `version`'s by now.
    pub(in crate::draw::linux) fn set_version(&mut self, compute: bool, slot: usize, table: u64, version: Arc<TableVersion>) {
        let versions = &mut self.versions[usize::from(compute)];
        if versions.len() <= slot {
            versions.resize_with(slot + 1, || None);
        }
        // The room of a version that is kept is nobody else's, so the same place has the same bytes.
        let same = versions[slot].as_ref().is_some_and(|(at, before)| *at == table && before.card() == version.card());
        versions[slot] = Some((table, version));
        if !same {
            self.note(compute, Changed::Places);
        }
    }

    /// The title's recording starts anew: nothing holds from here on, and nothing is kept alive.
    pub(in crate::draw::linux) fn clear(&mut self) {
        self.versions.iter_mut().for_each(Vec::clear);
        self.list_done();
    }

    /// Something else worked on the list: what it was told of images and memory is told again, so binds that rest on found memory walk anew.
    pub(in crate::draw::linux) fn use_again(&mut self) {
        self.list.images_used.clear();
        self.list.found.clear();
        self.list.tables.clear();
        for bound in self.bound.iter_mut().flatten() {
            bound.valid &= !bound.tied;
        }
    }

    /// The host list ends. The title's roots, and the versions among them, go on.
    pub(in crate::draw::linux) fn list_done(&mut self) {
        self.list = OfList::default();
        for bound in self.bound.iter_mut().flatten() {
            (bound.valid, bound.sent, bound.clean) = (false, None, None);
            bound.stored.clear();
        }
    }
}

impl State {
    /// Binds `p`, whose layout has `plan`, for the title's next draw or dispatch; `false`: refused, as today's bind would (said, counted).
    pub(in crate::draw::linux) fn bind_records(&mut self, list: &HostList, p: &HostPipeline, plan: &PushPlan, compute: bool) -> bool {
        let _timed = report::timed();
        let _parts = parts::bind();
        let point = usize::from(compute);
        let mut bound = self.records.bound[point].take().unwrap_or_default();
        // Ahead of the bind, as a probe may run in the pipeline's place.
        let asked = self.records_capture(list, p, compute);
        // One that is refused leaves no answers.
        check::binds(Reader::Records, compute);
        let facts = {
            let _part = part(Part::Facts);
            facts::of(p, plan)
        };
        let binds = self.bind_at(list, p, plan, facts, compute, asked.probe.map_or(p.id, |probe| probe.0), &mut bound);
        if !binds {
            Self::records_capture_refused(&asked);
        } else if let (true, Some(backend)) = (asked.context.is_some(), crate::backend::backend()) {
            self.capture_records(backend, list, p, plan, facts, compute, &bound, asked);
        }
        // What it copied on the card is of this moment: the shaders of this very bind may write it, and the next one reads it anew.
        bound.valid = binds && self.records.list.on_card.is_empty();
        self.records.list.on_card.clear();
        if binds {
            self.records.changed[point] = 0;
            report::add(if compute { N::Dispatches } else { N::Draws }, 1);
            if crate::workers::number().is_some() {
                report::add(N::ByWorkers, 1);
            }
        }
        self.records.bound[point] = Some(bound);
        binds
    }

    /// `runs`: the pipeline that is bound, `p`'s own or a probe of it.
    #[allow(clippy::too_many_arguments)]
    fn bind_at(&mut self, list: &HostList, p: &HostPipeline, plan: &PushPlan, facts: &Facts, compute: bool, runs: PipelineId, bound: &mut Bound) -> bool {
        let Some(backend) = crate::backend::backend() else { return false };
        let cmd = list.recording().cmd();
        {
            let _part = part(Part::Notes);
            list.note_reads_records();
        }
        let seen = (crate::descriptor::stage::seq(), crate::bufobj::opened(), list.heap_writes_told());
        self.records.list.enter(list.id(), seen.0, seen.2);
        let changed = self.records.changed[usize::from(compute)];
        let holds = bound.valid && bound.pipeline == Some(p.id) && bound.list == list.id() && (!bound.tied || bound.seen == seen);
        let walks = !holds || changed & Changed::Places as u8 != 0;
        if walks {
            if bound.list != list.id() {
                bound.sent = None;
            }
            (bound.list, bound.seen) = (list.id(), seen);
            if !self.walk_anew(list, p, plan, facts, compute, bound) {
                return false;
            }
        } else if changed != 0 {
            report::add(N::ConstantsAlone, 1);
            walk::root_constants(plan, self.roots_ref(compute), &mut bound.walked.push);
        }
        let older = |(table, slot): (u32, u8)| {
            let version = self.records.versions[usize::from(compute)].get(usize::from(slot)).and_then(Option::as_ref);
            version.is_some_and(|(_, version)| version.seq != crate::tablefill::writes(table))
        };
        if bound.persistent.is_some_and(older) {
            report::add(N::OlderVersions, 1);
        }
        let Some(block) = host_block::address(facts.k_high) else { return false };
        put(&mut bound.walked.push, HOST_BLOCK_AT, block);
        bound.walked.push[usize::from(QUAD_MASK_AT)] = if compute { 0 } else { self.quad_bits(p.samples) };
        {
            let _part = part(Part::Refreshed);
            if let Err(traced) = self.use_asked(list, &p.name, bound) {
                return refused(p, F::StructureInTable, "records_structure_in_table", &traced);
            }
        }
        if let Some(sent) = bound.compared.take() {
            let _part = part(Part::Compare);
            compare_structures(&p.name, bound);
            self.compare_words(&p.name, p.samples, plan, facts, compute, bound, sent);
            // Which views it picks nobody knows here, nor what stands in the heap when its list goes.
            if facts.picks.is_some() {
                list.note_compares_picks(facts.k_high);
            }
        }
        if !bound.stored.is_empty() {
            let _part = part(Part::Notes);
            list.note_stores(&bound.stored);
        }
        if let Some(stores) = facts.picks {
            let _part = part(Part::Picked);
            self.use_picked(list, stores);
        }
        if facts.picks_structures {
            use_picked_structures(list, &p.name);
        }
        if !walks && named::on() {
            self.walk_beside(list, p, plan, facts, compute, bound);
        }
        if !self.copy_on_card(list, &p.name) {
            return false;
        }
        let sent = self.send(backend, cmd, list, p, compute, runs, bound);
        if sent {
            if check::on() {
                self.tell_check(plan, facts, compute, bound);
            }
            self.probe_bind(backend, cmd, list, p, plan, compute, bound);
        }
        sent
    }

    /// The check of a bind that did not walk: a walk of its own finds the same words.
    fn walk_beside(&mut self, list: &HostList, p: &HostPipeline, plan: &PushPlan, facts: &Facts, compute: bool, bound: &Bound) {
        named::asked(named::Asked::Kept, 1);
        let mut own = Bound { list: bound.list, seen: bound.seen, ..Bound::default() };
        let walked = self.walk_anew(list, p, plan, facts, compute, &mut own);
        self.records.list.on_card.clear();
        if !walked {
            return report::fault(F::PushDiffers, &p.name, &"a walk of its own is refused");
        }
        if let Err(traced) = self.use_asked(list, &p.name, &mut own) {
            return report::fault(F::PushDiffers, &p.name, &format_args!("a walk of its own is refused: {traced:?}"));
        }
        for at in [HOST_BLOCK_AT, HOST_BLOCK_AT + 1, QUAD_MASK_AT].map(usize::from) {
            own.walked.push[at] = bound.walked.push[at];
        }
        let (has, wants) = (&bound.walked, &own.walked);
        let mut read = has.first.clone().chain(has.pixel.clone()).map(usize::from);
        if (&has.first, &has.pixel) != (&wants.first, &wants.pixel) {
            report::fault(F::PushDiffers, &p.name, &(&has.first, &has.pixel, &wants.first, &wants.pixel));
        } else if let Some(at) = read.find(|&at| has.push[at] != wants.push[at]) {
            report::fault(F::PushDiffers, &p.name, &format_args!("word {at}: has {:#x}, a walk of its own finds {:#x}", has.push[at], wants.push[at]));
        }
    }

    fn walk_anew(&mut self, list: &HostList, p: &HostPipeline, plan: &PushPlan, facts: &Facts, compute: bool, bound: &mut Bound) -> bool {
        let _part = part(Part::Walk);
        report::add(N::Walks, 1);
        crate::heapfeed::history::program(|| p.name.clone());
        if bound.pipeline != Some(p.id) {
            (bound.pipeline, bound.clean) = (Some(p.id), None);
        }
        bound.tied = false;
        bound.asks.clear();
        bound.stored.clear();
        if facts.too_many_roots {
            return refused(p, F::Roots, "root_slots", &"a root slot past the ones a bind has room for");
        }
        bound.views.clear();
        bound.views.resize(facts.views.last().map_or(0, |&slot| usize::from(slot) + 1), 0);
        let program = [p.name.as_str(), p.stages.first().map_or("", |stage| &stage.shader.hash)];
        for &slot in facts.views.iter() {
            let Some(card) = self.root_view_card(list, program, compute, slot, bound) else {
                return refused(p, F::RootView, "root_view", &format_args!("root view {slot} names no mapped memory"));
            };
            bound.views[usize::from(slot)] = card;
        }
        // Out of the state while it is walked, so that what is found on the way can be noted there.
        let versions = std::mem::take(&mut self.records.versions[usize::from(compute)]);
        let walked = self.walk_tables(list, p, plan, compute, facts, &versions, bound);
        self.records.versions[usize::from(compute)] = versions;
        walked
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_tables(&mut self, list: &HostList, p: &HostPipeline, plan: &PushPlan, compute: bool, facts: &Facts, versions: &[Version], bound: &mut Bound) -> bool {
        let mut tables = [Table::absent(); MOST_ROOTS];
        let mut persistent = None;
        // The few tables with entries their layout does not name, by root slot.
        let mut named_only: Vec<(u8, Vec<super::Record>)> = Vec::new();
        (bound.persistent, bound.masked) = (None, Vec::new());
        for &(slot, _) in facts.table_words.iter() {
            let at = usize::from(slot);
            let Some(&Root::Table(address)) = self.roots_ref(compute).get(at) else { continue };
            let version = versions.get(at).and_then(Option::as_ref).filter(|version| version.0 == address).map(|version| &version.1);
            let described = self.table_described[usize::from(compute)].get(at).filter(|table| table.0 == address).map_or(Described::None, |table| table.1);
            if let Described::Persistent(index) = described {
                if version.is_none() {
                    return refused(p, F::NoVersion, "records_no_version", &format_args!("the persistent table {address:#x} at root slot {slot} has no version"));
                }
                bound.persistent = Some((index, slot));
            }
            tables[at] = match version {
                Some(version) => {
                    if facts.in_memory.iter().any(|read| read.slot == slot) {
                        persistent = Some((slot, version));
                    }
                    Table::of_version(version.records(), version.card())
                }
                None => self.table_of_title(address, facts.lens.get(at).copied().unwrap_or(0)),
            }
            .unwrap_or_else(|fault| {
                report::fault(F::Table, &p.name, &(slot, fault));
                Table::absent()
            });
        }
        for &(slot, _) in facts.table_words.iter() {
            let at = usize::from(slot);
            let (described, says) = self.table_described[usize::from(compute)].get(at).map_or((Described::None, 0), |table| (table.1, table.2));
            if tables[at].records.is_empty() {
                continue;
            }
            let unnamed = match facts::names(p, facts, slot, described, says) {
                Names::All => continue,
                Names::NotDescribed => {
                    report::add(N::Undescribed, 1);
                    continue;
                }
                // The slot lists have the null view there: a leftover of the memory's last use must not show.
                Names::AllBut(unnamed) => unnamed,
            };
            report::fault(F::Unnamed, &p.name, &(at, &unnamed));
            let mut own = tables[at].records.to_vec();
            for entry in unnamed {
                if let Some(record) = own.get_mut(usize::from(entry)) {
                    *record = super::Record(vesuvite_gpu_abi::view_record::null_with_zeros(0, crate::fixed::zeros_card()));
                }
            }
            named_only.push((slot, own));
            bound.masked.push(slot);
        }
        for (slot, own) in &named_only {
            let at = usize::from(*slot);
            tables[at] = Table { records: own, card: tables[at].card };
        }
        let checked = persistent.is_some_and(|(_, version)| bound.clean.as_ref().is_some_and(|clean| clean.card() == version.card()));
        let bytes = TableBytes { tables: &tables, views: &bound.views, structures: crate::descriptor::cardrec::at_bind::structures(), k_high: facts.k_high };
        if let Err(fault) = walk::gather(plan, self.roots_ref(compute), &bytes, checked, &mut bound.walked) {
            return refused(p, F::Walk, "records_walk", &fault);
        }
        report::walked(&p.name, &bound.walked);
        self.note_null_roots(&p.name, compute, facts, &tables, bound.walked.unset);
        let version_checked = persistent.map(|(slot, _)| slot).filter(|_| checked);
        let settled = {
            let _part = part(Part::Late);
            self.settle_late(list, &p.name, facts, &tables, version_checked, bound)
        };
        if let Err(slot) = settled {
            let at = self.roots_ref(compute).get(usize::from(slot));
            return refused(p, F::NoOwnTable, "records_no_own_table", &format_args!("no room for a table of the bind's own in place of {at:x?} at root slot {slot}"));
        }
        {
            let _part = part(Part::Asks);
            self.note_asks(&p.name, plan, facts, &tables, version_checked, bound);
        }
        if !checked {
            let good = |version: &Arc<TableVersion>| !bound.tied && bound.masked.is_empty() && bound.asks.is_empty() && bound.walked.short.is_empty() && !version.records().is_empty();
            bound.clean = persistent.map(|(_, version)| version).filter(|version| good(version)).map(Arc::clone);
        }
        self.note_slots(list, &p.name, compute, plan, facts, &tables, persistent.map(|(slot, version)| (slot, version.card())), bound.pipeline);
        if report::check_due() {
            let _part = part(Part::Compare);
            bound.compared = Some(self.compare_with_today(&p.name, plan, facts, &tables, &bound.asks));
        }
        true
    }

    /// Tells the list which slots the bind reads: those its words name, and those its shaders find in tables in memory. `version`: root slot and place of the persistent table, whose slots each pipeline says once a list.
    #[allow(clippy::too_many_arguments)]
    fn note_slots(&mut self, list: &HostList, pipeline: &str, compute: bool, plan: &PushPlan, facts: &Facts, tables: &[Table<'_>], version: Option<(u8, u32)>, id: Option<PipelineId>) {
        if !named::on() {
            return;
        }
        let known = version.filter(|&(_, card)| !self.records.list.slots_noted.insert((card, id))).map(|(slot, _)| slot);
        let pushed = plan.first.iter().chain(&plan.pixel).flat_map(|stage| &stage.words).filter(|word| word.what == What::Slot).map(|word| (word.slot, word.entry));
        let read = facts.in_memory.iter().filter(|at| Some(at.slot) != known).map(|at| (at.slot, at.entry));
        let mut records: Vec<_> = pushed.chain(read).filter_map(|(slot, entry)| Some((slot, entry, tables.get(usize::from(slot))?.record(entry)?, 0))).collect();
        if check::on() {
            let handle = |slot: u8| if let Some(&Root::Table(handle)) = self.roots_ref(compute).get(usize::from(slot)) { handle } else { 0 };
            check::handed(compute, records.iter_mut().map(|(slot, entry, _, handed)| ((*slot, handle(*slot), *entry), handed)));
        }
        list.named.note(|| list.live_serial(), pipeline, records.into_iter());
    }

    fn note_null_roots(&self, pipeline: &str, compute: bool, facts: &Facts, tables: &[Table<'_>], unset: u16) {
        if unset != 0 {
            report::add(N::UnsetRoots, unset.into());
        }
        let set = |slot: u8| matches!(self.roots_ref(compute).get(usize::from(slot)), Some(&Root::View(address, _)) if !crate::shadow::in_null_page(address));
        facts.views.iter().filter(|&&slot| !set(slot)).for_each(|&slot| report::null_root(N::NullRootViews, pipeline, slot));
        // In order of their slots.
        for at in facts.in_memory.chunk_by(|a, b| a.slot == b.slot).map(|of_one| of_one[0]) {
            if tables.get(usize::from(at.slot)).is_none_or(|table| table.records.is_empty()) {
                report::null_root(N::NullTables, pipeline, at.slot);
            }
        }
    }

    /// The table the title bound to root slot `slot`, as far as `len` entries: its version, or the title's own memory. None that can be read is the null table; `None`: the title set none there.
    pub(super) fn bound_table(&self, compute: bool, slot: u8, len: u16) -> Option<Table<'_>> {
        let &Root::Table(address) = self.roots_ref(compute).get(usize::from(slot))? else { return None };
        let table = match self.records.version(compute, slot, address) {
            Some(version) => Table::of_version(version.records(), version.card()),
            None => self.table_of_title(address, len),
        };
        Some(table.unwrap_or_else(|_| Table::absent()))
    }

    /// The table the title bound at `address`, which is no persistent one: it filled it for this draw or one before, and fills it no more.
    pub(super) fn table_of_title(&self, address: u64, records: u16) -> Result<Table<'static>, super::WalkFault> {
        if address == 0 {
            return Ok(Table::absent());
        }
        if self.heap_of(address).is_none() {
            return Err(super::WalkFault::TablePlace { address });
        }
        // SAFETY: inside a heap of the title's, which it keeps mapped, and past its fill nobody writes a transient table until the title's fence.
        unsafe { Table::of_title(address, records) }
    }

    /// Records the bind if the shaders would find something else than they need.
    #[allow(clippy::too_many_arguments)]
    fn send(&mut self, backend: &dyn HostBackend, cmd: CmdListHandle, list: &HostList, p: &HostPipeline, compute: bool, runs: PipelineId, bound: &mut Bound) -> bool {
        let point = usize::from(compute);
        // Our own passes drop the pipeline and forget it here (`host_compute_lost`, `set_again`).
        let mut named = (self.bound_pipeline[point] != Some(runs) || bound.sent.is_none()).then_some(runs);
        if named.is_none() && bound.sent.as_ref() == Some(&bound.walked.push) {
            report::add(N::Unchanged, 1);
            return true;
        }
        if !self.pending.is_empty() {
            let _part = part(Part::Barriers);
            self.pending.flush(backend, cmd, DrawCall::None);
        }
        let _part = part(if named.is_some() { Part::Pipeline } else { Part::Push });
        let Walked { push, first, pixel, .. } = &bound.walked;
        let mut bind = RecordsBind { compute, pipeline: named, push, first: first.clone(), pixel: pixel.clone() };
        let mut answer = backend.cmd_bind_records(cmd, &bind);
        // A pass of ours that nobody told the draw state of: the draw is not lost for it, and the fault is said.
        if named.is_none() && matches!(answer, Err(BackendError::NoPipeline)) {
            report::fault(F::Forgotten, &p.name, &BackendError::NoPipeline);
            named = Some(runs);
            bind.pipeline = named;
            answer = backend.cmd_bind_records(cmd, &bind);
        }
        if let Err(error) = answer {
            (self.bound_pipeline[point], bound.sent) = (None, None);
            return refused(p, F::Backend, "records_bind", &error);
        }
        if named.is_some() {
            self.note_pipeline_once(list, runs, || kept_name(p));
            self.bound_pipeline[point] = Some(runs);
        }
        report::pushed(named.is_some(), bound.sent.as_ref(), &bound.walked);
        bound.sent = Some(*push);
        true
    }
}

/// Counts and says a refused bind, once a pipeline and reason. Always `false`.
fn refused(p: &HostPipeline, fault: F, reason: &'static str, why: &dyn std::fmt::Debug) -> bool {
    report::fault(fault, &p.name, why);
    if first_refusal(reason, &p.name) {
        tracing::warn!(pipeline = %p.name, reason, ?why, "draw/dispatch: refused, a bind of a pipeline that reads records (counted in dropped=[..])");
    }
    false
}

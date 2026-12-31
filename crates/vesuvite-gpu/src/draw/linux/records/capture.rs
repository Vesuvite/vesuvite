//! What a recording for replay keeps of a bind on records: what the title bound, by the title's own places, and nothing of the host's.
//!
//! | Kept | From |
//! |---|---|
//! | each table entry a stage reads, or its program names | the record the bind read: memory where the card reads it, the image of the slot the bind named |
//! | root views, root constants, the title's table addresses | the title's root parameters |
//! | the places of the view heap a draw picks | the records there, for the places a probe marked (`vesuvite_gpu_vk::pipeline::touched_places`) |
//! | the tables the push words name, and the records the card finds there at the entries the program reads: the title's own, the version of a persistent one, or one of the bind's own | the bind |
//! | the push words, and each stage's module and push plan by hash | the bind and the pipeline; the replay works the words out again and holds them against these |
//!
//! The bindings are those a bind on slot lists gives of the same draw, field by field: only [`v1::RecordsBindSnapshot`] says that it was one on records. What the title left empty is no binding, as there, but stands by name ([`v1::RecordsNull`]): what is neither bound nor missing nor named so, this lost. What cannot be kept stands among the unsupported ones with its reason, and the footer counts such draws.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use vesuvite_gpu_abi::HostBackend;
use vesuvite_gpu_abi::interface::{INTERFACE_REVISION, VIEW_HEAP_PLACES};
use vesuvite_gpu_abi::push_plan::{PushPlan, RootKind, StagePlan, What};
use vesuvite_gpu_abi::view_record::{NULL_SLOT, NULL_TABLE, SLOT_MASK};
use vesuvite_shader::{ResourceType, RootType};
use vesuvite_perf_format::v1::{self, BindingSourceKind, ShaderStageKind, UnsupportedBindingReason};
use vesuvite_perf_format::records::MAX_NULLS;
use vesuvite_perf_format::{ProgramLost, RecordsDraw, content_hash};

use super::capture_parts::{
    Behind, CaptureOfBind, CaptureSourceMode, ResourceHeapFilter, is_null_title_view, mc_record_buffer, mc_record_image, mc_record_texevent_binding, mc_sampler_words, push_mc_unsupported,
};
use super::super::globals::DeclaredGlobals;
use super::super::{Root, RootDescKind, State};
use super::facts::{self, Facts, Names};
use super::late::{Words, key, memory_of};
use super::live::Bound;
use super::probe::{self, Source};
use super::uses::{ImageUse, side_of};
use crate::descriptor::cardrec::at_bind;
use crate::descriptor::cardrec::now::ShownImage;
use crate::descriptor::cardrec::peek::Says;
use crate::descriptor::held::view_held;
use crate::descriptor::host::{buffer_extent, constant_bytes, placed_address};
use crate::descriptor::{View, structure_address, view_of_key};
use crate::host::HostList;
use crate::host::micro_capture::{ObservedBindPlan, ObservedBufferBinding, ObservedSamplerBinding, ObservedStageSnapshot, shader_stage_kind, store_observed_bind_plan};
use crate::object::This;
use crate::pipeline::host::{HostPipeline, Stage};
use crate::resource::CellImage;

/// What a recording says of a pipeline's modules, worked out at its first bind that a recording wants. Code that cannot be had then is asked for again at the next one.
#[derive(Default)]
pub(super) struct Modules {
    /// Each stage's module and push plan by hash.
    said: OnceLock<Vec<v1::StageModuleSnapshot>>,
    /// Whether each stage reads the view heap at places of its own choice; or why nobody can say which.
    heap: OnceLock<Result<Vec<bool>, String>>,
}

/// Where a binding stands in the title's terms.
#[derive(Clone, Copy)]
struct At {
    stage: ShaderStageKind,
    from: CaptureSourceMode,
    root: u32,
    entry: u32,
}

impl At {
    fn lost(self, plan: &mut ObservedBindPlan, source: BindingSourceKind, reason: UnsupportedBindingReason, memory: (u64, u64), detail: &str) {
        push_mc_unsupported(plan, self.stage, source, self.root, self.entry, reason, memory.0, memory.1, 0, 0, detail);
    }

    /// The title left it empty: said by name.
    fn empty(self, plan: &mut ObservedBindPlan) {
        let Some(records) = &mut plan.records else { return };
        if records.nulls.len() < MAX_NULLS {
            records.nulls.push(v1::RecordsNull { stage: self.stage as i32, source: self.from.srv() as i32, root_slot: self.root, entry: self.entry });
        } else {
            self.lost(plan, self.from.srv(), UnsupportedBindingReason::DynamicHeapIndexing, (0, 0), "records_more_empty_entries_than_are_named");
        }
    }

    /// The shaders find null where the title has a view: the draw ran so, and its replay does.
    fn null(self, plan: &mut ObservedBindPlan, source: BindingSourceKind) {
        let detail = if self.from == CaptureSourceMode::ResourceHeap { crate::host::micro_capture::HEAP_SLOT_NULL } else { "table_slot_bound_null" };
        self.lost(plan, source, UnsupportedBindingReason::UnresolvedBacking, (0, 0), detail);
    }

    fn source_of(self, view: &View) -> BindingSourceKind {
        match view {
            View::Constant(..) => self.from.cbv(),
            _ => self.from.srv_or_uav(matches!(view, View::Unordered(..) | View::Placed(true, ..))),
        }
    }
}

/// What the driver got of `p`, by its stages; `None` if the code cannot be had now.
fn codes(p: &HostPipeline) -> Option<Vec<vesuvite_gpu_abi::ShaderBytecode>> {
    let codes: Vec<vesuvite_gpu_abi::ShaderBytecode> = if p.compute {
        p.probe_compute_desc().map(|desc| vec![desc.cs])?
    } else {
        let desc = p.probe_graphics_desc()?;
        [desc.ms, desc.vs, desc.gs, desc.ps].into_iter().flatten().collect()
    };
    p.stages.iter().map(|stage| codes.iter().find(|code| kind_of(code.stage()) == shader_stage_kind(stage.shader.stage)).cloned()).collect()
}

/// Whether each stage of `p` reads the title's view heap at places of its own choice, by its module; `None` as [`codes`].
fn heap_reads<'a>(backend: &dyn HostBackend, p: &'a HostPipeline) -> Option<&'a Result<Vec<bool>, String>> {
    let kept = &p.of_binds.modules.heap;
    if let Some(known) = kept.get() {
        return Some(known);
    }
    let codes = codes(p)?;
    Some(kept.get_or_init(|| {
        let reads = codes.iter().zip(&p.stages).map(|(code, stage)| backend.module_reads_view_heap(code.bytes()).map_err(|why| format!("{} {}: {why}", stage.shader.stage, stage.shader.hash)));
        reads.collect::<Result<_, _>>().inspect_err(|why| tracing::warn!(pipeline = %p.name, why, "recording: no draw of this program can be recorded, as nobody can say which places of the view heap it reads (said once a pipeline, counted in the file)"))
    }))
}

/// Whether a stage of `p`, which is on records, reads the title's view heap at places of its own choice, for the pair capture: `None` as [`codes`]. A module nobody can say it of counts as one that does not; its draw is refused before it matters.
pub(in crate::draw::linux) fn picks(p: &HostPipeline) -> Option<bool> {
    heap_reads(crate::backend::backend()?, p).map(|reads| reads.as_ref().is_ok_and(|reads| reads.contains(&true)))
}

/// The hashes of what the driver got of `p`; `None` as [`codes`].
fn modules<'a>(p: &'a HostPipeline, plan: &PushPlan) -> Option<&'a Vec<v1::StageModuleSnapshot>> {
    let kept = &p.of_binds.modules.said;
    if let Some(known) = kept.get() {
        return Some(known);
    }
    let codes = codes(p)?;
    Some(kept.get_or_init(|| codes.iter().zip(&p.stages).map(|(code, stage)| {
        let mut push_plan = Vec::new();
        if let Some(plan) = own_plan(plan, stage) {
            plan.encode(&mut push_plan);
        }
        v1::StageModuleSnapshot {
            stage: shader_stage_kind(stage.shader.stage) as i32,
            module_sha256: content_hash(code.bytes()).to_vec(),
            push_plan_sha256: content_hash(&push_plan).to_vec(),
            push_plan,
            replaced: stage.translated().replaced,
        }
    })
    .collect()))
}

fn kind_of(stage: vesuvite_gpu_abi::ShaderStage) -> ShaderStageKind {
    use vesuvite_gpu_abi::ShaderStage;
    match stage {
        ShaderStage::Compute => ShaderStageKind::Compute,
        ShaderStage::Vertex => ShaderStageKind::Vertex,
        ShaderStage::Pixel => ShaderStageKind::Pixel,
        ShaderStage::Mesh => ShaderStageKind::Mesh,
        ShaderStage::Geometry => ShaderStageKind::Geometry,
        ShaderStage::Amplification => ShaderStageKind::Other,
    }
}

fn own_plan<'a>(plan: &'a PushPlan, stage: &Stage) -> Option<&'a StagePlan> {
    if stage.spv.is_pixel { plan.pixel.as_ref() } else { plan.first.as_ref() }
}

/// Counts `what` became of a draw on records that the recording `session` asked for.
fn count(session: u64, what: RecordsDraw) {
    vesuvite_perf_format::note_records_draw_for(session, what);
}

impl State {
    /// What a recording under way wants of this bind; nothing while none is. One load then.
    #[inline]
    pub(super) fn records_capture(&self, list: &HostList, p: &HostPipeline, compute: bool) -> CaptureOfBind {
        use crate::host::micro_capture;
        if !micro_capture::capture_window_open() {
            return CaptureOfBind::default();
        }
        let cmd = list.recording().cmd();
        // Of a list every draw and dispatch can be recorded; of pairs none yet, and the pair says so.
        if micro_capture::pairs::active() && (!self.wants_pair_capture(list.id(), cmd, p) || micro_capture::refuse_pair_on_records(list.id(), cmd)) {
            return CaptureOfBind::default();
        }
        let (Some(backend), Some(session)) = (crate::backend::backend(), micro_capture::session_that_wants(list.id(), cmd, p)) else { return CaptureOfBind::default() };
        let lost = |why| {
            use micro_capture::pairs::Reason;
            vesuvite_perf_format::note_records_program_lost_for(session, p.id.raw(), why);
            let why = match why {
                ProgramLost::ModuleRefused => Reason::ModuleRefused,
                ProgramLost::ProbeFailed => Reason::ProbeFailed,
                ProgramLost::CodeMissing => Reason::CodeMissing,
            };
            micro_capture::fail_wanted_draw(list.id(), cmd, why);
            CaptureOfBind::default()
        };
        // Its module says so itself: by the title's program one with a table read by a computed index would count too, whose reads no probe marks.
        let probes = match heap_reads(backend, p) {
            Some(Ok(reads)) => reads.contains(&true),
            Some(Err(_)) => return lost(ProgramLost::ModuleRefused),
            None => return lost(ProgramLost::CodeMissing),
        };
        // The places a probe marks are none of the draw's own tables: those the walk reads.
        let asked = self.capture_of_bind(list.id(), cmd, p, compute, probes, || VIEW_HEAP_PLACES);
        if asked.context.is_none() && asked.probe.is_none() && micro_capture::probe_given_up(session, p.id.raw()) {
            return lost(ProgramLost::ProbeFailed);
        }
        if let Some(context) = &asked.context {
            count(context.session_id, RecordsDraw::Asked);
        }
        asked
    }

    /// The bind came to nothing.
    pub(super) fn records_capture_refused(asked: &CaptureOfBind) {
        if let Some(context) = &asked.context {
            count(context.session_id, RecordsDraw::Refused);
        }
        asked.refused();
    }

    /// Keeps the bind `bound` of `p` for the recording that asked for it. Behind the bind, whose words and slots stand then.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn capture_records(&mut self, backend: &dyn HostBackend, list: &HostList, p: &HostPipeline, plan: &PushPlan, facts: &Facts, compute: bool, bound: &Bound, asked: CaptureOfBind) {
        let Some(context) = asked.context else { return };
        let (Some(modules), Some(Ok(reads))) = (modules(p, plan).cloned(), heap_reads(backend, p)) else {
            vesuvite_perf_format::note_records_program_lost_for(context.session_id, p.id.raw(), ProgramLost::CodeMissing);
            return;
        };
        let mut out = ObservedBindPlan::from_context(context);
        if !compute {
            out.depth_bounds = Some(self.depth_bounds.unwrap_or((0.0, 1.0)));
        }
        let (tables, own_tables) = self.tables_kept(facts, compute, bound);
        out.records = Some(v1::RecordsBindSnapshot {
            revision: INTERFACE_REVISION,
            k_high: facts.k_high,
            roots: self.roots_kept(plan, compute),
            push: bound.walked.push.to_vec(),
            first_end: bound.walked.first.end.into(),
            pixel_start: bound.walked.pixel.start.into(),
            modules,
            own_tables,
            nulls: Vec::new(),
            picked: Vec::new(),
            tables,
        });
        for &place in asked.places.iter().flat_map(|places| places.iter()) {
            let Some(handle) = self.view_heap().and_then(|heap| heap.handle(place)) else { continue };
            out.records.as_mut().expect("just set").picked.push(v1::PickedRecord { place, words: at_bind::record_at(handle).to_vec() });
        }
        let mut sampler_heap = None;
        let mut named: BTreeSet<u32> = BTreeSet::new();
        for (stage, &reads) in p.stages.iter().zip(reads) {
            let kind = shader_stage_kind(stage.shader.stage);
            out.stages.push(ObservedStageSnapshot { stage: kind, shader_hash: stage.shader.hash.clone() });
            let whole = At { stage: kind, from: CaptureSourceMode::Table, root: 0, entry: 0 };
            if stage.plan.memory || DeclaredGlobals::of_stage(&stage.translated().host).needs_memory() {
                whole.lost(&mut out, BindingSourceKind::RootSrv, UnsupportedBindingReason::GlobalAddressSpace, (0, 0), "global_memory_address_space");
            }
            if stage.heap_structures {
                whole.lost(&mut out, BindingSourceKind::TableSrv, UnsupportedBindingReason::AccelerationStructure, (0, 0), "heap_structures");
            }
            self.keep_entries(backend, list, p, stage, own_plan(plan, stage), facts, bound, &mut out);
            self.keep_root_views(list, stage, plan, compute, bound, &mut out);
            if let (true, Some(places)) = (reads, asked.places.as_deref()) {
                let translated = stage.translated();
                let filter = Self::stage_resource_heap_filter_parts(&translated.used, true, None).unwrap_or(ResourceHeapFilter::ALL);
                self.keep_picks(backend, list, kind, filter, translated.stores_images, places, &mut named, &mut out);
            }
            let (uses, explicit) = self.stage_sampler_heap_need(stage, compute);
            if uses {
                let (_, named) = sampler_heap.get_or_insert((kind, false));
                *named |= explicit;
            }
        }
        // One bitset holds what all stages marked, so a place no stage would take is of a stage whose program says less than it does.
        if let Some(stage) = p.stages.iter().zip(reads).find(|(_, reads)| **reads).map(|(stage, _)| shader_stage_kind(stage.shader.stage)) {
            for &place in asked.places.iter().flat_map(|places| places.iter()).filter(|place| !named.contains(place)) {
                At { stage, from: CaptureSourceMode::ResourceHeap, root: 0, entry: place }.lost(&mut out, BindingSourceKind::ResourceHeap, UnsupportedBindingReason::DynamicHeapIndexing, (0, 0), "records_place_no_stage_takes");
            }
        }
        if let Some((stage, explicit)) = sampler_heap {
            self.record_sampler_heap_for_capture(stage, explicit, &mut out);
        }
        store_observed_bind_plan(out.op_token, out);
    }

    /// The tables the push words name, with what the card finds at the entries the plan or a shader reads; and the root slots of those that are not where the title has them.
    fn tables_kept(&self, facts: &Facts, compute: bool, bound: &Bound) -> (Vec<v1::BoundTable>, Vec<u32>) {
        use v1::BoundTableKind::{Nulls, OfTheBind, Title, Unknown, Version};
        let (mut tables, mut own_tables) = (Vec::new(), Vec::new());
        for &(slot, at) in facts.table_words.iter() {
            let card = bound.walked.push[usize::from(at)];
            let title = self.bound_table(compute, slot, facts.lens.get(usize::from(slot)).copied().unwrap_or(0));
            let version = matches!(self.roots_ref(compute).get(usize::from(slot)), Some(&Root::Table(address)) if self.records.version(compute, slot, address).is_some());
            let own = self.records.list.own.get(&card);
            let kind = match &title {
                _ if card == crate::fixed::null_table_card() => Nulls,
                Some(table) if table.card == card => if version { Version } else { Title },
                _ if own.is_some() => OfTheBind,
                _ => Unknown,
            };
            let record = |entry: u16| match kind {
                Version | Title => title.as_ref().and_then(|table| table.record(entry)),
                OfTheBind => own.and_then(|own| own.records().get(usize::from(entry)).copied()),
                _ => None,
            };
            let read = facts.read.iter().filter(|read| read.0 == slot).map(|read| read.1);
            let entries = read.filter_map(|entry| Some(v1::BoundRecord { entry: entry.into(), words: record(entry)?.to_vec() })).collect();
            tables.push(v1::BoundTable { root_slot: slot.into(), kind: kind as i32, card, entries });
            if version || title.is_some_and(|table| table.card != card) {
                own_tables.push(slot.into());
            }
        }
        tables.sort_unstable_by_key(|table| table.root_slot);
        (tables, own_tables)
    }

    /// The root parameters the plan names, as the title set them.
    fn roots_kept(&self, plan: &PushPlan, compute: bool) -> Vec<v1::RootParameterSnapshot> {
        let stage = plan.first.as_ref().or(plan.pixel.as_ref());
        let kept = |slot: u8, kind: RootKind| {
            let (kind, title_address, constants) = match (kind, self.roots_ref(compute).get(usize::from(slot))) {
                (RootKind::Table, Some(&Root::Table(at))) => (v1::RootParameterKind::Table, at, Vec::new()),
                (RootKind::View, Some(&Root::View(at, _))) => (v1::RootParameterKind::View, at, Vec::new()),
                (RootKind::Constants(words), Some(Root::Constants(set))) => (v1::RootParameterKind::Constants, 0, (0..usize::from(words)).map(|word| set.get(word).copied().unwrap_or(0)).collect()),
                _ => (v1::RootParameterKind::Unset, 0, Vec::new()),
            };
            v1::RootParameterSnapshot { slot: slot.into(), kind: kind as i32, title_address, constants }
        };
        stage.iter().flat_map(|stage| &stage.roots).map(|root| kept(root.slot, root.kind)).collect()
    }

    /// The entries of the table at `slot` that `stage` reads: by its plan, and by the names its program gives, so that a form that reads more of them can be replayed too. And which of them it reads as halves. `None`: it reads every entry, and nothing says which there are.
    fn entries_kept(&self, stage: &Stage, own: Option<&StagePlan>, compute: bool, slot: u8) -> Option<(BTreeSet<u32>, BTreeSet<u32>)> {
        let mut entries: BTreeSet<u32> = own.iter().flat_map(|own| &own.words).filter(|word| word.slot == slot).map(|word| word.entry.into()).collect();
        let mut halves = BTreeSet::new();
        for table in stage.plan.tables.iter().filter(|table| table.slot == slot) {
            entries.extend(self.entries_read(compute, table, false));
            halves.extend(table.halves.iter().copied().chain(table.half_dwords.iter().map(|dword| dword / 8)));
            let named = |(word, &bits): (usize, &u64)| (0..64).filter(move |bit| bits >> bit & 1 != 0).map(move |bit| word as u32 * 64 + bit);
            entries.extend(table.slot_bits.iter().enumerate().flat_map(named));
            if table.every_slot {
                let described = self.table_described[usize::from(compute)].get(usize::from(slot)).map_or(crate::tablefill::Described::None, |table| table.1);
                let mut all = Vec::new();
                crate::tablefill::entries(described, &mut all)?;
                entries.extend(all.iter().map(|entry| entry & crate::tablefill::INDEX));
            }
        }
        entries.extend(&halves);
        Some((entries, halves))
    }

    #[allow(clippy::too_many_arguments)]
    fn keep_entries(&mut self, backend: &dyn HostBackend, list: &HostList, p: &HostPipeline, stage: &Stage, own: Option<&StagePlan>, facts: &Facts, bound: &Bound, out: &mut ObservedBindPlan) {
        let compute = p.compute;
        let kind = shader_stage_kind(stage.shader.stage);
        let mut slots: BTreeSet<u8> = stage.plan.tables.iter().map(|table| table.slot).collect();
        slots.extend(own.iter().flat_map(|own| &own.words).map(|word| word.slot));
        for slot in slots {
            let Some(&Root::Table(address)) = self.roots_ref(compute).get(usize::from(slot)) else { continue };
            let at = |entry| At { stage: kind, from: CaptureSourceMode::Table, root: slot.into(), entry };
            if self.heap_of(address).is_some_and(|heap| heap.samplers()) {
                self.keep_samplers(stage, compute, slot, address, at, out);
                continue;
            }
            let Some((entries, halves)) = self.entries_kept(stage, own, compute, slot) else {
                at(0).lost(out, BindingSourceKind::TableSrv, UnsupportedBindingReason::DynamicHeapIndexing, (address, 0), "every_slot_without_tablefill");
                continue;
            };
            // Entries no word of the plan names, too: the title's program does.
            let entries: Vec<(u32, Option<Words>)> = {
                let len = entries.last().map_or(0, |&last| last.saturating_add(1).min(u16::MAX.into()) as u16);
                let Some(table) = self.bound_table(compute, slot, len) else {
                    at(0).lost(out, BindingSourceKind::TableSrv, UnsupportedBindingReason::UnresolvedBacking, (address, 0), "records_no_table");
                    continue;
                };
                entries.iter().map(|&entry| (entry, u16::try_from(entry).ok().and_then(|entry| table.record(entry)))).collect()
            };
            // Null in the bind's own table: a leftover of the memory's last use.
            let unnamed = if bound.masked.contains(&slot) { self.unnamed(p, facts, slot) } else { Vec::new() };
            for (entry, record) in entries {
                let Some(record) = record.filter(|_| !unnamed.contains(&(entry as u16))) else {
                    at(entry).empty(out);
                    continue;
                };
                let pushed = own.and_then(|own| own.place(slot, entry as u16, What::Slot.kind())).map(|word| bound.walked.push[usize::from(word)] & SLOT_MASK);
                // Of another entry the list may know a copy from a bind before, whose bytes nobody brought up to date for this one.
                let current = own.is_some_and(|own| own.words.iter().any(|word| (word.slot, u32::from(word.entry)) == (slot, entry))) || facts.in_memory.iter().any(|read| (read.slot, u32::from(read.entry)) == (slot, entry));
                match Shown::by(&record) {
                    Shown::Nothing => at(entry).empty(out),
                    Shown::Ended => at(entry).lost(out, at(entry).from.srv(), UnsupportedBindingReason::UnresolvedBacking, (0, 0), "records_view_ended"),
                    Shown::View { view, stands } => self.keep_record(backend, list, at(entry), &record, view, stands, pushed, halves.contains(&entry), true, current, out),
                }
            }
        }
    }

    /// The entries that `p` reads of the table at `slot` and its layout does not name.
    fn unnamed(&self, p: &HostPipeline, facts: &Facts, slot: u8) -> Vec<u16> {
        let Some(&(_, described, says)) = self.table_described[usize::from(p.compute)].get(usize::from(slot)) else { return Vec::new() };
        match facts::names(p, facts, slot, described, says) {
            Names::AllBut(unnamed) => unnamed,
            Names::All | Names::NotDescribed => Vec::new(),
        }
    }

    fn keep_samplers(&self, stage: &Stage, compute: bool, slot: u8, address: u64, at: impl Fn(u32) -> At, out: &mut ObservedBindPlan) {
        let Some(heap) = self.heap_of(address) else { return };
        let Some(first) = heap.index(address) else { return };
        let entries: BTreeSet<u32> = stage.plan.tables.iter().filter(|table| table.slot == slot).flat_map(|table| self.entries_read(compute, table, true)).collect();
        for entry in entries {
            let view = first.checked_add(entry).and_then(|place| heap.handle(place)).and_then(|handle| crate::descriptor::view_with_key(handle, true).1);
            let Some(sampler_words) = view.as_ref().and_then(mc_sampler_words) else { continue };
            let at = at(entry);
            out.samplers.push(ObservedSamplerBinding { stage: at.stage, source: BindingSourceKind::TableSampler, root_slot: at.root, table_slot_offset: at.entry, sampler_words });
        }
    }

    /// The views at the `places` of the view heap, of the kinds the stage can read there: a stage gets no blame for another's. `named` gets each place that is kept here, lost with its reason, or empty by name.
    #[allow(clippy::too_many_arguments)]
    fn keep_picks(&mut self, backend: &dyn HostBackend, list: &HostList, stage: ShaderStageKind, filter: ResourceHeapFilter, writes: bool, places: &[u32], named: &mut BTreeSet<u32>, out: &mut ObservedBindPlan) {
        for &place in places {
            let at = At { stage, from: CaptureSourceMode::ResourceHeap, root: 0, entry: place };
            let Some(handle) = self.view_heap().and_then(|heap| heap.handle(place)) else {
                at.lost(out, BindingSourceKind::ResourceHeap, UnsupportedBindingReason::UnresolvedBacking, (0, 0), "resource_heap_handle_oob");
                named.insert(place);
                continue;
            };
            let record = at_bind::record_at(handle);
            match Shown::by(&record) {
                Shown::Nothing => at.empty(out),
                // The card reads what the record says all the same.
                Shown::Ended => at.lost(out, BindingSourceKind::ResourceHeap, UnsupportedBindingReason::UnresolvedBacking, (0, 0), "records_view_ended"),
                Shown::View { view, .. } if !(if matches!(Says::of(&record), Says::Slot(_)) { filter.takes_image(&view) } else { filter.takes(&view) }) => continue,
                Shown::View { view, stands } => self.keep_record(backend, list, at, &record, view, stands, None, false, writes, false, out),
            }
            named.insert(place);
        }
    }

    /// Keeps what the card finds behind `record`, which shows `view`. `pushed`: the slot the bind named in its place. `half`: the shader reads a 16-bit view of halves. `writes`: the shader may store to an image there. `current`: this very bind saw to memory the card has only in a copy.
    #[allow(clippy::too_many_arguments)]
    fn keep_record(&mut self, backend: &dyn HostBackend, list: &HostList, at: At, record: &Words, view: View, stands: bool, pushed: Option<u32>, half: bool, writes: bool, current: bool, out: &mut ObservedBindPlan) {
        let view = if half { crate::halves::twin(&view).unwrap_or(view) } else { view };
        let source = at.source_of(&view);
        if let Some(title) = structure_address(&view) {
            let detail = if at.from == CaptureSourceMode::Table { "table_tlas" } else { "resource_heap_tlas" };
            return at.lost(out, source, UnsupportedBindingReason::AccelerationStructure, (title, 0), detail);
        }
        let card = match Says::of(record) {
            Says::Slot(slot) => return self.keep_image(backend, list, at, &view, stands, pushed.unwrap_or(slot), writes, out),
            Says::Memory { card, .. } => Some(card),
            Says::Homeless { key } => self.records.list.found.get(&key).filter(|_| current).map(super::late::Found::card),
            Says::Nothing => return at.null(out, source),
        };
        let Some((title, bytes)) = memory_of(&view) else {
            return at.lost(out, source, UnsupportedBindingReason::UnprovenBufferBacking, (0, 0), "empty_buffer_view");
        };
        let found = card.and_then(|card| probe::source(title, card, bytes));
        let Some(found) = found else {
            // A copy the bind made for itself alone, or memory the card has nowhere.
            return at.lost(out, source, UnsupportedBindingReason::UnprovenBufferBacking, (title, bytes), "records_no_buffer");
        };
        // The bind saw to the copies it reads itself. One the record names, and this form of the program does not read, may have older bytes.
        if let Some(copy) = found.copy.as_ref().filter(|_| !current) {
            copy.refresh(list, title, bytes, crate::askwhy::Ask::sized(crate::askwhy::Who::HeapViews, bytes));
        }
        keep_memory(list, at, &view, title, &found, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn keep_image(&mut self, backend: &dyn HostBackend, list: &HostList, at: At, view: &View, stands: bool, slot: u32, writes: bool, out: &mut ObservedBindPlan) {
        let source = at.source_of(view);
        if slot == NULL_SLOT {
            return at.null(out, source);
        }
        let Some((image, made_for)) = at_bind::viewed_in(slot) else {
            return at.lost(out, source, UnsupportedBindingReason::UnresolvedBacking, (0, 0), "records_slot_shows_nothing");
        };
        let title = match view {
            View::Placed(_, _, desc) => placed_address(desc),
            View::Shader(texture, _) | View::Unordered(texture, ..) if stands => crate::resource::texture_memory(*texture as This).map_or(0, |(at, _)| at as u64),
            _ => 0,
        };
        let object = match &image {
            ShownImage::Event { hosted, words, .. } => return mc_record_texevent_binding(|image| backend.image_desc(image), list, Some((hosted, words)), title, at.from, at.stage, at.root, at.entry, out),
            ShownImage::Structure(_) => return at.lost(out, source, UnsupportedBindingReason::AccelerationStructure, (title, 0), "records_slot_shows_a_structure"),
            ShownImage::Object(object) => object,
        };
        let CellImage::Made { made, .. } = &object.whole else {
            return at.lost(out, source, UnsupportedBindingReason::UnresolvedBacking, (title, 0), "missing_image_copy");
        };
        // As the slot was made: a table filled before its texture moved names the older image.
        let ImageUse { shown, guard, .. } = ImageUse::of(&made_for, made);
        let (words, unordered) = match &shown {
            View::Shader(_, words) => (words.as_ref(), false),
            View::Unordered(_, _, words) => (words.as_ref(), true),
            _ => (None, false),
        };
        let Some(side) = side_of(object, &shown, None) else {
            return at.lost(out, source, UnsupportedBindingReason::UnresolvedBacking, (title, 0), "unknown_image_view");
        };
        let default_format = || match view {
            View::Shader(texture, _) | View::Unordered(texture, ..) if stands => crate::resource::view_format(*texture as This),
            _ => None,
        };
        mc_record_image(|image| backend.image_desc(image), list, &side, guard.as_ref(), words, unordered, title, default_format, source, writes, at.stage, at.root, at.entry, out);
    }

    fn keep_root_views(&mut self, list: &HostList, stage: &Stage, plan: &PushPlan, compute: bool, bound: &Bound, out: &mut ObservedBindPlan) {
        let roots = plan.first.as_ref().or(plan.pixel.as_ref()).map_or(&[][..], |plan| &plan.roots);
        let used = &stage.translated().used;
        for root in roots.iter().filter(|root| root.kind == RootKind::View) {
            let named = stage.spv.root_bindings.iter().filter(|named| named.slot == root.slot).map(|named| named.kind);
            let read = used.iter().filter(|used| used.root == RootType::Descriptor && used.slot == root.slot).filter_map(|used| match used.kind {
                ResourceType::Cbv => Some(RootDescKind::Cbv),
                ResourceType::Srv => Some(RootDescKind::Srv),
                ResourceType::Uav => Some(RootDescKind::Uav),
                ResourceType::Sampler | ResourceType::Other(_) => None,
            });
            let mut kinds: Vec<RootDescKind> = Vec::new();
            for kind in named.chain(read) {
                if !kinds.contains(&kind) {
                    kinds.push(kind);
                }
            }
            for kind in kinds {
                let kept = out.buffers.len();
                // The card reads the exact address, so the bytes begin there.
                self.record_root_desc_for_capture(list, compute, shader_stage_kind(stage.shader.stage), kind, root.slot, false, out);
                let Some(binding) = out.buffers.get(kept) else { continue };
                let (title, source, bytes) = (binding.title_gpu_va, binding.source, binding.byte_len);
                let pushed = bound.views.get(usize::from(root.slot)).copied().unwrap_or(0);
                let same = probe::source(title, pushed, 1).is_some_and(|found| (found.buffer, found.offset) == (binding.buffer, binding.byte_offset));
                if !same {
                    out.buffers.truncate(kept);
                    let at = At { stage: shader_stage_kind(stage.shader.stage), from: CaptureSourceMode::Table, root: root.slot.into(), entry: 0 };
                    at.lost(out, source, UnsupportedBindingReason::UnprovenBufferBacking, (title, bytes), "records_root_view_elsewhere");
                }
            }
        }
    }
}

/// Keeps the bytes of `view`, of title memory at `title`, which the card finds in `found`.
fn keep_memory(list: &HostList, at: At, view: &View, title: u64, found: &Source, out: &mut ObservedBindPlan) {
    let source = at.source_of(view);
    let whole = |out: &mut ObservedBindPlan, wants: u64| {
        let Some(kept) = out.buffers.last().map(|binding| binding.byte_len.saturating_sub(binding.buffer_shift.into())) else { return };
        if kept < wants {
            at.lost(out, source, UnsupportedBindingReason::UnprovenBufferBacking, (title + kept, wants - kept), "records_view_shortened");
        }
    };
    if let View::Constant(_, size) = *view {
        if let Some(copy) = &found.copy {
            list.hold_copy(copy);
        }
        out.buffers.push(ObservedBufferBinding {
            stage: at.stage,
            source,
            root_slot: at.root,
            table_slot_offset: at.entry,
            writable_uav: false,
            title_gpu_va: title,
            buffer: found.buffer,
            byte_offset: found.offset,
            byte_len: u64::from(constant_bytes(size)).min(found.left),
            dxgi_format: 0,
            alias_barrier_needed: false,
            vb_stride: 0,
            buffer_shift: 0,
            buffer_stride: 0,
        });
        return whole(out, constant_bytes(size).into());
    }
    // A view counts its elements from the title buffer's first byte, or from where it lies in it.
    let extent = buffer_extent(view).and_then(|(base, width)| Some((base, width, found.offset.checked_sub(title.checked_sub(base)?)?)));
    let Some((base, width, offset)) = extent else {
        return at.lost(out, source, UnsupportedBindingReason::UnprovenBufferBacking, (title, 0), "records_buffer_begins_elsewhere");
    };
    let (end, writable) = match &found.copy {
        Some(copy) => {
            let (bytes, flags) = copy.host_shape();
            (bytes.min(copy.span().1), flags & 0x4 != 0)
        }
        None => (found.offset + found.left, true),
    };
    let behind = Behind { buffer: found.buffer, offset, end, writable, copy: found.copy.as_ref() };
    let on_element = |element| {
        let copy = found.copy.as_ref()?;
        let (buffer, begins, bytes) = copy.on_element(base, element)?;
        Some((buffer, begins, bytes.min(begins.saturating_add(copy.left(base)))))
    };
    let before = out.buffers.len();
    mc_record_buffer(list, &behind, width, title, view, at.from, at.stage, at.root, at.entry, out, on_element);
    if out.buffers.len() != before
        && let Some((_, bytes)) = memory_of(view)
    {
        whole(out, bytes);
    }
}

/// What a record shows.
enum Shown {
    /// Null to every shader: the title left it empty.
    Nothing,
    /// The card finds something there, and nobody can say as what.
    Ended,
    /// `stands`: the title's view still does, so the object it names lives through its call.
    View { view: View, stands: bool },
}

impl Shown {
    fn by(record: &Words) -> Self {
        let standing = key(record).and_then(view_of_key);
        let stands = standing.is_some();
        let view = standing.or_else(|| key(record).and_then(|key| view_held(key).map(|held| held.view())));
        match (view, Says::of(record)) {
            (Some(view), _) if is_null_title_view(&view) => Self::Nothing,
            (Some(view), _) => Self::View { view, stands },
            (None, Says::Nothing) => Self::Nothing,
            // The title ended the view; the slot shows its image until no list can name it, and keeps the view it was made for.
            (None, Says::Slot(slot)) => at_bind::viewed_in(slot).map_or(Self::Ended, |(_, view)| Self::View { view, stands }),
            (None, _) => Self::Ended,
        }
    }
}

#[cfg(test)]
#[path = "capture_tests.rs"]
mod tests;

//! A captured case as the test host of the records interface wants it: what the title bound, by the title's places, and the replay's own slots.

use std::collections::BTreeMap;

use ash::vk;
use vesuvite_gpu_abi::CONSTANT_STRIDE;
use vesuvite_gpu_abi::push_plan::{Side, StagePlan};
use vesuvite_gpu_abi::view_record::{DESCRIPTOR_ALIGN, FIRST_VIEW_SLOT, NULL_SLOT};
use vesuvite_shader::emit::{StaticSampler, USER_QUAD_MASK, USER_VIEW_ADDRESS};
use vesuvite_shader::{RootType, TABLE_HEADER_TAG};
use vesuvite_perf_format::v1::BindingSourceKind;

pub use crate::gpu::records_host::form::{No, NoForm, Place, RecordsForm, View, Word};
use crate::gpu::records_host::bound::unsigned_twin;
use crate::gpu::records_host::form::{Padded, Title, check_reads, constant_bytes, fill};

use super::super::abi::{inline_cap, inline_ud_offset};
use super::super::types::{
    BUF_USAGE_BDA, BUF_USAGE_INDIRECT, BufferUploadPlan, Loops, ReplayDispatch, ReplayHeapLayout, ReplayPlan, Set0SlotBinding, SplitPartPlan,
    StageRole, StageWaveEvidence, TexelViewSpec, TranslatedStageModule,
};

/// One stage compiled for the records interface.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordsStage {
    pub role: StageRole,
    pub shader_hash: u64,
    pub spirv_words: Vec<u32>,
    pub plan: StagePlan,
    pub static_samplers: Vec<StaticSampler>,
    pub required_subgroup_size: Option<u32>,
    /// Of `spirv_words`, not of the lists' module.
    pub loops: Loops,
}

/// The stages of one pipeline, linked.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordsSet {
    pub stages: Vec<RecordsStage>,
    pub rect_list_gs_words: Option<Vec<u32>>,
    pub stage_waves: BTreeMap<StageRole, StageWaveEvidence>,
    /// What the stage before the pixels hands on, by the title's names: a replaced pixel stage is linked to it by them.
    pub first_outputs: Vec<vesuvite_shader::emit_spirv::IoSemantic>,
    /// Upper word of the records' addresses, with which the stages were translated.
    pub k_high: u32,
}

/// A finding that the case itself cannot be right.
fn lists_say<T>(what: impl Into<String>) -> No<T> {
    Err(NoForm::Title(what.into()))
}

pub const fn side_of(role: StageRole) -> Option<Side> {
    match role {
        StageRole::Vertex | StageRole::Mesh => Some(Side::First),
        StageRole::Pixel => Some(Side::Pixel),
        StageRole::Compute => Some(Side::Compute),
        StageRole::Geometry => None,
    }
}

/// The push plan of one stage of a form.
pub fn plan_of(form: &RecordsForm, role: StageRole) -> Option<&StagePlan> {
    side_of(role).and_then(|side| form.plan(side))
}

/// The plans of the set, compute among the first, for the very stages of `lists`.
fn plans_of(lists: &ReplayPlan, set: &RecordsSet) -> No<[Option<StagePlan>; 2]> {
    let of = |stages: Vec<(StageRole, u64)>| stages.into_iter().collect::<BTreeMap<_, _>>();
    let (old, new) = (of(lists.stages.iter().map(|s| (s.role, s.shader_hash)).collect()), of(set.stages.iter().map(|s| (s.role, s.shader_hash)).collect()));
    if old != new || new.len() != set.stages.len() {
        return Err(NoForm::Stages(format!("the lists have {old:x?}, the records {new:x?}")));
    }
    if lists.rect_list_gs_words.is_some() != set.rect_list_gs_words.is_some() {
        return Err(NoForm::Stages("the rectangle stage stands in one form only".into()));
    }
    let (mut first, mut pixel) = (None, None);
    for s in &set.stages {
        if side_of(s.role) != Some(s.plan.side) {
            return Err(NoForm::Stages(format!("{:?} has the plan of {:?}", s.role, s.plan.side)));
        }
        *if s.role == StageRole::Pixel { &mut pixel } else { &mut first } = Some(s.plan.clone());
    }
    Ok([first, pixel])
}

/// The value of user data dword `index` of a stage under the lists.
fn user_word(lists: &ReplayPlan, role: StageRole, index: u32) -> No<u32> {
    if index < inline_cap(role) {
        let at = (inline_ud_offset(role) + 4 * index) as usize;
        let bytes = lists.base_push_constants[at..at + 4].try_into().expect("4 bytes");
        return Ok(u32::from_le_bytes(bytes));
    }
    // The first table of a role is the draw's own; those of split parts come behind it and differ in the group base alone.
    let table = lists.root_tables.iter().find(|t| t.stage == role);
    let Some(&word) = table.and_then(|t| t.spilled_user_data.as_ref()).and_then(|w| w.get(index as usize)) else {
        return lists_say(format!("{role:?} has no user data dword {index}"));
    };
    Ok(word)
}

fn set_user_word(lists: &mut ReplayPlan, role: StageRole, index: u32, value: u32) {
    if index < inline_cap(role) {
        let at = (inline_ud_offset(role) + 4 * index) as usize;
        lists.base_push_constants[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    for table in lists.root_tables.iter_mut().filter(|t| t.stage == role) {
        if let Some(word) = table.spilled_user_data.as_mut().and_then(|w| w.get_mut(index as usize)) {
            *word = value;
        }
    }
}

pub fn is_table(source: BindingSourceKind) -> bool {
    matches!(source, BindingSourceKind::TableCbv | BindingSourceKind::TableSrv | BindingSourceKind::TableUav)
}

/// The bytes a slot of the lists shows, from the first of the view: buffer, byte, length.
fn shown_bytes(lists: &ReplayPlan, b: &Set0SlotBinding) -> No<Option<(usize, u64, u64)>> {
    let Some(s) = b.storage_buf_slice() else { return Ok(None) };
    let Some(buffer) = lists.buffers.get(s.buf_idx) else { return lists_say(format!("slot {} names missing buffer {}", b.slot, s.buf_idx)) };
    let len = if (s.byte_len, s.byte_offset) == (0, 0) { buffer.bytes.len() as u64 } else { s.byte_len };
    let Some(&shift) = lists.shifts.get(b.slot as usize) else { return lists_say(format!("slot {} has no shift", b.slot)) };
    let start = u64::from(shift).min(len);
    Ok(Some((s.buf_idx, s.byte_offset + start, len - start)))
}

/// The captured views at their final slots: a view every second slot, its twin behind it.
struct Slots {
    views: BTreeMap<u32, View>,
    bindings: Vec<Set0SlotBinding>,
}

const FIRST: u32 = FIRST_VIEW_SLOT.next_multiple_of(2);

fn twin(texel: TexelViewSpec) -> TexelViewSpec {
    TexelViewSpec { vk_format_raw: unsigned_twin(vk::Format::from_raw(texel.vk_format_raw)).as_raw(), ..texel }
}

fn twin_of(b: &Set0SlotBinding, slot: u32) -> Option<Set0SlotBinding> {
    let (uniform, storage) = (b.uniform_texel_view.map(twin), b.storage_texel_view.map(twin));
    (uniform.is_some() || storage.is_some())
        .then(|| Set0SlotBinding { slot, uniform_texel_view: uniform, storage_texel_view: storage, ..Set0SlotBinding::default() })
}

impl Slots {
    fn of(lists: &ReplayPlan) -> No<Self> {
        let mut slots = Self { views: BTreeMap::new(), bindings: Vec::new() };
        for (i, b) in (0u32..).zip(&lists.set0_slots) {
            let slot = FIRST + 2 * i;
            let mut at = Set0SlotBinding { slot, ..*b };
            let view = match shown_bytes(lists, b)? {
                Some((_, _, 0)) => View::Null,
                Some((idx, from, bytes)) => {
                    // The descriptor starts on the 16 bytes before the view; the record's start says how far.
                    let first = from / DESCRIPTOR_ALIGN * DESCRIPTOR_ALIGN;
                    (at.storage_buf_offset, at.storage_buf_len) = (first, from - first + bytes);
                    let base = lists.buffers[idx].title_gpu_va;
                    let title = if base == 0 { 0 } else { base + from };
                    View::Memory { place: Place::Buffer { idx, at: from }, title, bytes, stride: lists.strides[b.slot as usize], slot }
                }
                None if b.sampled_view_idx.or(b.storage_view_idx).or(b.sampled_tex_idx).or(b.storage_tex_idx).is_some() => View::Image { slot },
                None => return lists_say(format!("slot {} shows nothing", b.slot)),
            };
            if view != View::Null {
                slots.bindings.push(at);
                slots.bindings.extend(twin_of(&at, slot + 1));
            }
            slots.views.insert(b.slot, view);
        }
        Ok(slots)
    }

    /// The array length the slots need, twins included.
    fn count(&self) -> u32 {
        self.bindings.last().map_or(FIRST, |b| b.slot / 2 * 2 + 2)
    }
}

/// Every view the capture holds, by the place the title gave it.
struct Captured<'a> {
    lists: &'a ReplayPlan,
    bindings: &'a [Set0SlotBinding],
    entries: BTreeMap<(u8, u32), BTreeMap<StageRole, View>>,
    picks: BTreeMap<u32, View>,
}

/// Constants show whole 16 bytes, 64 KiB at most, and have rows of 16, as their record says.
fn whole_vectors(view: View) -> View {
    match view {
        View::Memory { place, title, bytes, slot, .. } => View::Memory { place, title, bytes: constant_bytes(bytes), stride: CONSTANT_STRIDE, slot },
        View::Null | View::Image { .. } => view,
    }
}

impl<'a> Captured<'a> {
    fn of(lists: &'a ReplayPlan, slots: &'a Slots) -> No<Self> {
        let mut out = Self { lists, bindings: &slots.bindings, entries: BTreeMap::new(), picks: BTreeMap::new() };
        for (place, old) in &lists.guest.views {
            let Some(&view) = slots.views.get(old) else { return lists_say(format!("{place:?} names slot {old}, which shows nothing")) };
            if place.source == BindingSourceKind::ResourceHeap {
                out.picks.insert(place.offset, view);
            } else if is_table(place.source) {
                let view = if place.source == BindingSourceKind::TableCbv { whole_vectors(view) } else { view };
                let of_stage = out.entries.entry((place.root_slot, place.offset)).or_default();
                if of_stage.insert(place.role, view).is_some() {
                    return Err(NoForm::TwoViews { slot: place.root_slot, entry: place.offset });
                }
            } else {
                return lists_say(format!("a view at {place:?}"));
            }
        }
        for &(role, slot, entry) in lists.guest.null_views.keys() {
            out.entries.entry((slot, entry)).or_default().entry(role).or_insert(View::Null);
        }
        Ok(out)
    }
}

impl Title for Captured<'_> {
    /// Both stages have one table, so what the other captured there counts too.
    fn entry(&self, side: Side, slot: u8, entry: u32) -> No<View> {
        let own = |of: &BTreeMap<StageRole, View>| of.iter().find(|(role, _)| side_of(**role) == Some(side)).or_else(|| of.iter().next()).map(|(_, view)| *view);
        self.entries.get(&(slot, entry)).and_then(own).ok_or(NoForm::NotCaptured { side, slot, entry })
    }

    fn table(&self, slot: u8, read: bool) -> No<Vec<View>> {
        let mut table = Vec::new();
        for (&(_, entry), of) in self.entries.range((slot, 0)..=(slot, u32::MAX)) {
            let mut views = of.values().copied();
            let view = views.next().unwrap_or(View::Null);
            if read && views.any(|other| !same_view(view, other, self.bindings)) {
                return Err(NoForm::TwoViews { slot, entry });
            }
            table.resize(entry as usize, View::Null);
            table.push(view);
        }
        Ok(table)
    }

    fn picks(&self) -> BTreeMap<u32, View> {
        self.picks.clone()
    }

    fn root_view(&self, slot: u8) -> No<Option<Place>> {
        let descs = self.lists.guest.root_descs.iter().filter(|(key, _)| key.2 == u32::from(slot));
        let mut places = descs.map(|(_, &(s, shift))| Place::Buffer { idx: s.buf_idx, at: s.byte_offset + u64::from(shift) });
        let Some(place) = places.next() else { return Ok(None) };
        if places.any(|other| other != place) { Err(NoForm::TwoRoots { slot }) } else { Ok(Some(place)) }
    }

    fn constants(&self, slot: u8, _: u8) -> No<Vec<(u32, u32)>> {
        let of = |stage: &'_ TranslatedStageModule| {
            let words = stage.requirements.user_data.iter().filter(|u| u.slot == slot && u.root == RootType::Constants);
            words.map(|u| Ok((u.dword, user_word(self.lists, stage.role, u.index)?))).collect::<Vec<_>>()
        };
        self.lists.stages.iter().flat_map(of).collect()
    }

    fn quad_mask(&self) -> No<Option<u32>> {
        let asks = self.lists.stages.iter().find_map(|s| Some((s.role, s.requirements.user_data.iter().find(|u| u.root == RootType::Other(USER_QUAD_MASK))?.index)));
        asks.map(|(role, index)| user_word(self.lists, role, index)).transpose()
    }

    fn buffers(&self) -> usize {
        self.lists.buffers.len()
    }

    fn unwritten(&self, idx: usize, at: u64, bytes: u64) -> Option<Vec<u8>> {
        let source = &self.lists.buffers[idx];
        let end = |to: u64| (to as usize).min(source.bytes.len());
        (!source.writable).then(|| source.bytes[end(at)..end(at + bytes)].to_vec())
    }
}

/// What the title bound for `lists`, as the replay takes it from the capture.
pub fn with_the_titles_side<T>(lists: &ReplayPlan, ask: impl FnOnce(&dyn Title) -> No<T>) -> No<T> {
    ask(&Captured::of(lists, &Slots::of(lists)?)?)
}

/// Whether two views show the same in every way, wherever their slots are.
fn same_view(a: View, b: View, bindings: &[Set0SlotBinding]) -> bool {
    let shows = |slot: u32| bindings.iter().find(|b| b.slot == slot).map(|b| Set0SlotBinding { slot: NULL_SLOT, ..*b });
    match (a, b) {
        (View::Null, View::Null) => true,
        (View::Memory { slot: x, .. }, View::Memory { slot: y, .. }) => {
            let at_0 = |v: View| match v {
                View::Memory { place, title, bytes, stride, .. } => View::Memory { place, title, bytes, stride, slot: NULL_SLOT },
                View::Null | View::Image { .. } => v,
            };
            at_0(a) == at_0(b) && shows(x) == shows(y)
        }
        (View::Image { slot: x }, View::Image { slot: y }) => shows(x) == shows(y),
        _ => false,
    }
}

fn whole(parts: &[SplitPartPlan]) -> No<[u32; 3]> {
    let Some(&SplitPartPlan { groups: [_, y, z], .. }) = parts.first() else { return lists_say("a split dispatch without parts") };
    let x = parts.iter().try_fold(0u32, |x, p| x.checked_add(p.groups[0]));
    match x.filter(|_| parts.iter().all(|p| p.groups[1..] == [y, z])) {
        Some(x) => Ok([x, y, z]),
        None => lists_say("a split dispatch whose parts do not add up"),
    }
}

/// The dispatch the title asked for: no split and no group base.
fn unsplit(dispatch: &ReplayDispatch, buffers: &mut Vec<BufferUploadPlan>) -> No<ReplayDispatch> {
    Ok(match dispatch {
        ReplayDispatch::ComputeSplit { parts } => ReplayDispatch::ComputeDirect { groups: whole(parts)? },
        ReplayDispatch::ComputeIndirectSplit { parts, .. } => {
            let bytes = whole(parts)?.iter().flat_map(|g| g.to_le_bytes()).collect();
            buffers.push(BufferUploadPlan { key: "indirect/whole".into(), bytes, writable: false, usage_flags: BUF_USAGE_INDIRECT | BUF_USAGE_BDA, title_gpu_va: 0 });
            ReplayDispatch::ComputeIndirectDirect { args_buf_idx: buffers.len() - 1, stride: 12, count: 1 }
        }
        whole => whole.clone(),
    })
}

/// The case of `lists` under the records interface: the same inputs, outputs and state, other modules, slots and push data.
pub fn under_records(lists: &ReplayPlan, set: &RecordsSet) -> No<ReplayPlan> {
    let [first, pixel] = plans_of(lists, set)?;
    let slots = Slots::of(lists)?;
    let (form, padded) = fill(first, pixel, set.k_high, &Captured::of(lists, &slots)?)?;
    let mut buffers = lists.buffers.clone();
    buffers.extend(padded.into_iter().map(|Padded { slot, entry, bytes }| BufferUploadPlan {
        key: format!("padded/{slot}/{entry}"),
        bytes,
        writable: false,
        usage_flags: BUF_USAGE_BDA,
        title_gpu_va: 0,
    }));
    for s in &set.stages {
        check_reads(&format!("{:?} {:016x}", s.role, s.shader_hash), &s.spirv_words, Some(s.plan.side), &form)?;
    }
    if let Some(words) = &set.rect_list_gs_words {
        check_reads("the rectangle stage", words, None, &form)?;
    }

    let dispatch = unsplit(&lists.dispatch, &mut buffers)?;
    let samplers = |pixel: bool| set.stages.iter().find(|s| (s.role == StageRole::Pixel) == pixel).map(|s| s.static_samplers.clone()).unwrap_or_default();
    // Its places 0 to 2 are the interface's: null, null's twin, the loop reports.
    let heap_layout = ReplayHeapLayout { title_limit: 0, view_null: slots.count(), has_resource_heap: false };
    let len = heap_layout.view_array_len() as usize;
    Ok(ReplayPlan {
        stages: set.stages.iter().map(|s| module(s, lists)).collect(),
        rect_list_gs_words: set.rect_list_gs_words.clone(),
        stage_waves: set.stage_waves.clone(),
        dispatch,
        base_push_constants: [0; 128],
        view_address_patches: Vec::new(),
        heap_layout,
        table_words: vec![TABLE_HEADER_TAG],
        shifts: vec![0; len],
        strides: vec![0; len],
        root_tables: Vec::new(),
        buffers,
        set0_slots: slots.bindings,
        static_samplers_stage0: samplers(false),
        static_samplers_ps: samplers(true),
        records: Some(Box::new(form)),
        ..lists.clone()
    })
}

fn module(s: &RecordsStage, lists: &ReplayPlan) -> TranslatedStageModule {
    let old = lists.stages.iter().find(|old| old.role == s.role).expect("joined: the same stages");
    let mut requirements = old.requirements.clone();
    (requirements.uses_root_table, requirements.uses_bda_user_data) = (false, false);
    let mut module = TranslatedStageModule {
        role: s.role,
        shader_hash: s.shader_hash,
        spirv_words: s.spirv_words.clone(),
        static_samplers: s.static_samplers.clone(),
        required_subgroup_size: s.required_subgroup_size,
        requirements,
    };
    module.set_loops(s.loops);
    module
}

/// The lists' plan as the live host fills it where the replay alone does not: a view's address is the title's, and a stage that moves halves finds the twin.
pub fn lists_as_live(lists: &ReplayPlan, set: &RecordsSet) -> No<ReplayPlan> {
    let mut out = lists.clone();
    out.view_address_patches.clear();
    for stage in &lists.stages {
        let role = stage.role;
        let plan = set.stages.iter().find(|s| s.role == role).map(|s| &s.plan).ok_or_else(|| NoForm::Stages(format!("{role:?} is missing")))?;
        let old_slot = |root_slot: u8, entry: u32| {
            let place = lists.guest.views.iter().find(|(p, _)| p.role == role && is_table(p.source) && (p.root_slot, p.offset) == (root_slot, entry));
            place.and_then(|(_, old)| lists.set0_slots.iter().find(|b| b.slot == *old))
        };
        for u in &stage.requirements.user_data {
            let RootType::Other(key @ (USER_VIEW_ADDRESS | VIEW_ADDRESS_HIGH)) = u.root else { continue };
            if plan.persistent == Some(u.slot) {
                // The record in memory holds the address the replay gave the view; the lists get that one too, for which the replay has its patches.
                let patch = lists.view_address_patches.iter().find(|p| (p.role, p.dword_index) == (role, u.index)).copied();
                let shown = old_slot(u.slot, u.dword / 8).map(|b| shown_bytes(lists, b)).transpose()?.flatten();
                if patch.is_none() && matches!(shown, Some((_, _, 1..))) {
                    return lists_say(format!("{role:?} reads the address of entry {} of the persistent table as data, and the replay has no patch for it", u.dword / 8));
                }
                out.view_address_patches.extend(patch);
                continue;
            }
            let title = match old_slot(u.slot, u.dword / 8).map(|b| shown_bytes(lists, b)).transpose()?.flatten() {
                Some((idx, from, 1..)) => match lists.buffers[idx].title_gpu_va {
                    0 => return Err(NoForm::NoTitleAddress { slot: u.slot, entry: (u.dword / 8) as u16 }),
                    base => base + from,
                },
                _ => 0,
            };
            set_user_word(&mut out, role, u.index, if key == USER_VIEW_ADDRESS { title as u32 } else { (title >> 32) as u32 });
        }
        for &(root_slot, dword) in &stage.requirements.half_views {
            let entry = dword / 8;
            let Some(old) = old_slot(root_slot, entry) else { continue };
            let next = out.set0_slots.iter().map(|b| b.slot + 1).max().unwrap_or(0).max(out.heap_layout.first_live_slot());
            let Some(twin) = twin_of(old, next).filter(|t| (t.uniform_texel_view, t.storage_texel_view) != (old.uniform_texel_view, old.storage_texel_view)) else { continue };
            if next >= out.heap_layout.view_null {
                return lists_say("no slot is left for a twin");
            }
            let base = stage.requirements.user_data.iter().find(|u| u.slot == root_slot && u.root == RootType::Table);
            let Some(base) = base else { return lists_say(format!("{role:?} moves halves through table {root_slot} and has no word for it")) };
            let at = (user_word(lists, role, base.index)? >> 5) + entry;
            let Some(word) = out.table_words.get_mut(at as usize).filter(|w| **w == old.slot) else {
                return lists_say(format!("table word {at} is not slot {}", old.slot));
            };
            *word = next;
            (out.shifts[next as usize], out.strides[next as usize]) = (lists.shifts[old.slot as usize], lists.strides[old.slot as usize]);
            out.set0_slots.push(twin);
        }
    }
    Ok(out)
}

const VIEW_ADDRESS_HIGH: u32 = USER_VIEW_ADDRESS + 1;

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;

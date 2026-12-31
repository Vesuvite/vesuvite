//! Binds a captured dispatch to the program's own root signature.
//!
//! Only the captured bytes come from the replay plan. Which descriptors exist and where they go is read from the native
//! program, so a view that `v2`'s requirement filter dropped is a named [`SkipReason::MissingBinding`], and one the replay
//! harness replaced by null is listed in [`BindingNotes::null_views`].

use std::collections::{BTreeMap, BTreeSet};

use ash::vk;
use vesuvite_shader::{ResourceType, RootParam, RootType};
use serde::{Deserialize, Serialize};
use vesuvite_perf_format::v1::{BindingSourceKind, PipelineInputSample, ShaderStageKind, StageInputSnapshot};

use super::super::abi::TablePlace;
use super::super::diff::{OutputClass, TypedOutput};
use super::super::types::{
    BufferSlice, NullViewEvidence, ObservableOutputKind, ReplayDispatch, ReplayPlan, Set0SlotBinding, SplitPartPlan, StageRole, TexelViewSpec,
    TranslatedStageRequirements,
};
use super::SkipReason;
use super::descriptors::{BufferKind, CBV_ROW_BYTES, encode_ssharp, encode_tsharp, encode_vsharp};
use super::exec::{NativeCase, NativePart, Reloc, RelocEncoding, RelocSite, RelocTarget};
use super::formats::buffer_format;
use super::pointers::{Addresses, VectorAccess};
use super::program::{NativeLaunch, USER_SGPRS};
use super::textures::{PackedImage, pack, unpack};

const VIEW_BYTES: u32 = 32;
const SAMPLER_BYTES: u32 = 16;

/// A null descriptor the capture does not prove, on both sides of the comparison.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NullView {
    pub entry: String,
    /// The program may write through it, and nothing compares those writes.
    pub may_hide_writes: bool,
    pub evidence: NullViewEvidence,
}

/// What a bound case rests on besides captured descriptors.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BindingNotes {
    /// Views the program names and the replay harness replaces by null, here as there.
    pub null_views: Vec<NullView>,
    /// Captured table addresses, nonzero multiples of a table entry, found at the native dword of their root table.
    pub table_addresses: usize,
    /// Root constants the capture lacks because neither `v2` nor the native code reads them; bound as 0.
    pub unread_constants: usize,
}

/// A case ready to submit, and where its observable outputs lie.
#[derive(Clone, Debug)]
pub struct BoundCase<'a> {
    pub case: NativeCase<'a>,
    /// The buffer of `case` behind each of the plan's `observable_outputs`, in their order.
    pub readback: Vec<usize>,
    pub notes: BindingNotes,
}

impl BoundCase<'_> {
    /// The outputs before the dispatch, by key.
    pub fn initial(&self, plan: &ReplayPlan) -> Result<BTreeMap<String, Vec<u8>>, SkipReason> {
        let bytes: Vec<Vec<u8>> = self.readback.iter().map(|&i| self.case.buffers[i].clone()).collect();
        Ok(typed_outputs(plan, bytes)?.into_iter().map(|o| (o.key, o.bytes)).collect())
    }
}

/// The readbacks of [`BoundCase::readback`] as the Vulkan replay reports the same outputs.
pub fn typed_outputs(plan: &ReplayPlan, readbacks: Vec<Vec<u8>>) -> Result<Vec<TypedOutput>, SkipReason> {
    let one = |(spec, bytes): (&super::super::types::ObservableOutputSpec, Vec<u8>)| {
        let key = spec.key.clone();
        Ok(match spec.kind {
            ObservableOutputKind::StorageImage { tex_idx } => {
                let t = &plan.textures[tex_idx];
                let (format, aspect) = (vk::Format::from_raw(t.vk_format_raw), vk::ImageAspectFlags::COLOR);
                TypedOutput { key, class: OutputClass::StorageImage, format, aspect, bytes: unpack(t, &bytes)? }
            }
            _ => {
                let (format, aspect) = (vk::Format::UNDEFINED, vk::ImageAspectFlags::empty());
                TypedOutput { key, class: OutputClass::Buffer, format, aspect, bytes }
            }
        })
    };
    plan.observable_outputs.iter().zip(readbacks).map(one).collect()
}

/// `indirect_args` are the captured argument bytes of an indirect dispatch.
pub fn bind<'a>(
    launch: &'a NativeLaunch,
    addresses: &Addresses,
    plan: &ReplayPlan,
    sample: &PipelineInputSample,
    indirect_args: Option<&[u8]>,
) -> Result<BoundCase<'a>, SkipReason> {
    if let Some(first) = addresses.unproven.first() {
        return Err(SkipReason::UnprovenAddress(format!("{first} ({} such accesses)", addresses.unproven.len())));
    }
    let groups = dispatches(plan, sample, indirect_args)?;
    let [stage] = &plan.stages[..] else {
        return Err(SkipReason::LaunchState(format!("{} translated stages", plan.stages.len())));
    };
    let mut captured = sample.stages.iter().filter(|s| s.stage == ShaderStageKind::Compute as i32);
    let (Some(snapshot), None) = (captured.next(), captured.next()) else {
        return Err(SkipReason::LaunchState("not exactly one captured compute stage".into()));
    };
    let mut b = Binder {
        launch,
        addresses,
        plan,
        requirements: &stage.requirements,
        snapshot,
        images: BTreeMap::new(),
        tables: Vec::new(),
        relocs: Vec::new(),
        user_relocs: Vec::new(),
        user_words: BTreeMap::new(),
        notes: BindingNotes::default(),
    };
    b.root_parameters()?;
    b.finish(groups)
}

/// The dispatches the guest asked for. The replay splits one wider than Vulkan's 65,535 groups in X into parts that carry
/// their first group in a host-only user word. The hardware takes the whole width and numbers the groups alike, so the
/// parts must add up to the guest's own counts; they do not where the runtime's indirect splitter clamped them.
fn dispatches(plan: &ReplayPlan, sample: &PipelineInputSample, indirect_args: Option<&[u8]>) -> Result<Vec<[u32; 3]>, SkipReason> {
    let refuse = |why: String| Err(SkipReason::Dispatch(why));
    let whole = |guest: [u32; 3], parts: &[SplitPartPlan]| match split_total(parts) {
        Some(total) if total == guest => Ok(vec![guest]),
        total => refuse(format!("the guest dispatches {guest:?} groups, the split replay {total:?}")),
    };
    let all = match &plan.dispatch {
        ReplayDispatch::ComputeDirect { groups } => vec![*groups],
        ReplayDispatch::ComputeSplit { parts } => match sample.dispatch_args[..] {
            [x, y, z, ..] => whole([x, y, z], parts)?,
            _ => return refuse(format!("{} captured dispatch arguments", sample.dispatch_args.len())),
        },
        ReplayDispatch::ComputeIndirectSplit { parts, .. } => match indirect_args.and_then(|b| record(b, 0)) {
            Some(guest) => whole(guest, parts)?,
            None => return refuse("no captured indirect arguments".into()),
        },
        &ReplayDispatch::ComputeIndirectDirect { args_buf_idx, stride, count } => {
            let args = plan.buffers.get(args_buf_idx).map_or(&[][..], |b| &b.bytes);
            match (0..count).map(|i| record(args, u64::from(i) * u64::from(stride))).collect::<Option<Vec<_>>>() {
                Some(all) => all,
                None => return refuse(format!("{count} indirect records of {stride} bytes exceed the captured {}", args.len())),
            }
        }
        other => return refuse(format!("{other:?} is no compute dispatch")),
    };
    let some: Vec<_> = all.iter().copied().filter(|g| !g.contains(&0)).collect();
    if some.is_empty() { refuse(format!("the guest dispatches no group: {all:?}")) } else { Ok(some) }
}

fn record(args: &[u8], at: u64) -> Option<[u32; 3]> {
    let at = usize::try_from(at).ok()?;
    let (words, _) = args.get(at..at.checked_add(12)?)?.as_chunks::<4>();
    Some([0, 1, 2].map(|i| u32::from_le_bytes(words[i])))
}

/// The groups of contiguous split `parts` together, `None` when they are not slices of one dispatch.
fn split_total(parts: &[SplitPartPlan]) -> Option<[u32; 3]> {
    let [_, y, z] = parts.first()?.groups;
    let same = parts.iter().all(|p| p.groups[1..] == [y, z]);
    let x = parts.iter().try_fold(0u32, |x, p| x.checked_add(p.groups[0]))?;
    same.then_some([x, y, z])
}

struct Binder<'a, 'b> {
    launch: &'a NativeLaunch,
    addresses: &'b Addresses,
    plan: &'b ReplayPlan,
    requirements: &'b TranslatedStageRequirements,
    snapshot: &'b StageInputSnapshot,
    /// Every texture a descriptor or an output names, by plan index.
    images: BTreeMap<usize, PackedImage>,
    tables: Vec<Vec<u8>>,
    relocs: Vec<Reloc>,
    /// The address each user-data dword starts, before it is known to live in an SGPR or in spilled memory.
    user_relocs: Vec<(u8, RelocTarget, u64, RelocEncoding)>,
    user_words: BTreeMap<u8, u32>,
    notes: BindingNotes,
}

const fn view_source(kind: ResourceType) -> Option<BindingSourceKind> {
    match kind {
        ResourceType::Srv => Some(BindingSourceKind::TableSrv),
        ResourceType::Uav => Some(BindingSourceKind::TableUav),
        ResourceType::Cbv => Some(BindingSourceKind::TableCbv),
        ResourceType::Sampler | ResourceType::Other(_) => None,
    }
}

const fn root_source(kind: ResourceType) -> Option<BindingSourceKind> {
    match kind {
        ResourceType::Srv => Some(BindingSourceKind::RootSrv),
        ResourceType::Uav => Some(BindingSourceKind::RootUav),
        ResourceType::Cbv => Some(BindingSourceKind::RootCbv),
        ResourceType::Sampler | ResourceType::Other(_) => None,
    }
}

/// The table entries the loads at constant offsets touch.
fn touched(loads: &BTreeSet<(u32, u32)>, stride: u32) -> BTreeSet<u32> {
    loads.iter().flat_map(|&(at, bytes)| at / stride..=(at + bytes - 1) / stride).collect()
}

impl<'a> Binder<'a, '_> {
    fn root_parameters(&mut self) -> Result<(), SkipReason> {
        let launch = self.launch;
        let mut seen = BTreeSet::new();
        // The ranges of one table are listed one by one and share its pointer.
        for p in launch.layout.iter().filter(|p| p.sgprs > 0 && seen.insert((p.slot, p.user_data))) {
            match p.root {
                RootType::Constants => self.constants(p)?,
                RootType::Descriptor => self.root_descriptor(p)?,
                RootType::Table => self.table(p)?,
                RootType::ResourceHeap => self.resource_heap(p)?,
                RootType::SamplerHeap => self.sampler_heap(p)?,
                other => return Err(SkipReason::LaunchState(format!("root slot {} is a {other:?} in registers", p.slot))),
            }
        }
        for r in launch.resources() {
            let bound = match r.root {
                RootType::Table | RootType::Descriptor | RootType::Constants => launch.layout.iter().any(|p| p.sgprs > 0 && (p.root, p.slot) == (r.root, r.slot)),
                _ => true,
            };
            if !bound {
                return Err(SkipReason::MissingBinding(format!("{:?} of root slot {} has no registers", r.kind, r.slot)));
            }
        }
        Ok(())
    }

    /// Whether the program reads the value the dispatch puts into user-data dword `dword`.
    fn reads(&self, dword: u8) -> bool {
        dword >= USER_SGPRS || self.launch.spilled || self.addresses.user_reads.contains(&dword)
    }

    /// The captured word of `(root, slot, dword)`, `None` where the capture's `v2` program did not read it. The capture
    /// stores word `index` of the translation's `user_data`, which for guest roots numbers the native user-data dwords.
    fn captured_word(&self, p: &RootParam, dword: u8) -> Result<Option<u32>, SkipReason> {
        let native = u32::from(p.user_data) + u32::from(dword);
        let Some(u) =
            self.requirements.user_data.iter().find(|u| (u.root, u.slot, u.dword) == (p.root, p.slot, u32::from(dword)))
        else {
            return Ok(None);
        };
        if !self.launch.spilled && u.index != native {
            return Err(SkipReason::LaunchState(format!(
                "dword {dword} of root slot {} is captured as word {} and read from s{native}",
                p.slot, u.index
            )));
        }
        let word = self.snapshot.user_data.get(u.index as usize).copied();
        word.map(Some).ok_or_else(|| SkipReason::MissingBinding(format!("user-data word {} was not captured", u.index)))
    }

    fn constants(&mut self, p: &RootParam) -> Result<(), SkipReason> {
        for k in 0..p.sgprs as u8 {
            let at = p.user_data + k;
            match self.captured_word(p, k)? {
                Some(word) => {
                    self.user_words.insert(at, word);
                }
                None if self.reads(at) => {
                    return Err(SkipReason::MissingBinding(format!("root constant {k} of slot {} was not captured", p.slot)));
                }
                None => self.notes.unread_constants += 1,
            }
        }
        Ok(())
    }

    fn root_descriptor(&mut self, p: &RootParam) -> Result<(), SkipReason> {
        let named: BTreeSet<_> = self
            .launch
            .resources()
            .filter(|u| (u.root, u.slot) == (p.root, p.slot))
            .filter_map(|u| root_source(u.kind))
            .collect();
        let slot = u32::from(p.slot);
        let mut found = self
            .plan
            .guest
            .root_descs
            .iter()
            .filter(|((role, source, s), _)| *role == StageRole::Compute && *s == slot && (named.is_empty() || named.contains(source)));
        match (found.next(), found.next()) {
            (Some((_, &(slice, shift))), None) => {
                let (at, len) = self.window(slice, shift)?;
                if let Some(&reach) = self.addresses.root_reach.get(&p.user_data).filter(|&&r| u64::from(r) > len) {
                    return Err(SkipReason::UnprovenAddress(format!(
                        "the program reads {reach} bytes of root descriptor {slot}, {len} are captured"
                    )));
                }
                self.user_relocs.push((p.user_data, RelocTarget::Buffer(slice.buf_idx), at, RelocEncoding::Va64));
                Ok(())
            }
            (None, _) if named.is_empty() && !self.reads(p.user_data) && !self.reads(p.user_data + 1) => Ok(()),
            (None, _) => Err(SkipReason::MissingBinding(format!("root descriptor {slot} {named:?} was not captured"))),
            (Some(_), Some(_)) => Err(SkipReason::MissingBinding(format!("root descriptor {slot} was captured as several kinds"))),
        }
    }

    /// Where the guest's bytes start in `slice.buf_idx` and how many are captured, checked against the upload.
    fn window(&self, slice: BufferSlice, shift: u32) -> Result<(u64, u64), SkipReason> {
        let shift = u64::from(shift);
        let size = self.plan.buffers.get(slice.buf_idx).map_or(0, |b| b.bytes.len() as u64);
        let inside = slice.byte_offset.checked_add(slice.byte_len).is_some_and(|end| end <= size);
        match slice.byte_len.checked_sub(shift).filter(|_| inside) {
            Some(len) => Ok((slice.byte_offset + shift, len)),
            None => Err(SkipReason::BufferEncoding(format!("{slice:?} shifted by {shift} leaves its {size} uploaded bytes"))),
        }
    }

    fn put(&mut self, table: usize, byte: u32, words: &[u32]) {
        let at = byte as usize;
        for (d, w) in self.tables[table][at..at + 4 * words.len()].as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *d = w.to_le_bytes();
        }
    }

    fn new_table(&mut self, p: &RootParam, bytes: u32) -> usize {
        let index = self.tables.len();
        self.tables.push(vec![0; bytes as usize]);
        self.user_relocs.push((p.user_data, RelocTarget::Table(index), 0, RelocEncoding::Va32));
        index
    }

    fn table(&mut self, p: &RootParam) -> Result<(), SkipReason> {
        let slot = p.slot;
        let ranges: Vec<_> = self.launch.resources().filter(|u| (u.root, u.slot) == (p.root, slot)).copied().collect();
        let samplers = ranges.iter().filter(|u| u.kind == ResourceType::Sampler).count();
        if samplers != 0 && samplers != ranges.len() {
            return Err(SkipReason::LaunchState(format!("root table {slot} mixes samplers and views")));
        }
        let stride = if samplers != 0 { SAMPLER_BYTES } else { VIEW_BYTES };
        match self.captured_word(p, 0)? {
            Some(word) if !word.is_multiple_of(stride) => {
                return Err(SkipReason::LaunchState(format!("captured word {word:#x} is no address of root table {slot}")));
            }
            word => self.notes.table_addresses += usize::from(word.is_some_and(|w| w != 0)),
        }
        let none = BTreeSet::new();
        let loads = self.addresses.heaps.get(&p.user_data).unwrap_or(&none);
        let mut entries: BTreeMap<u32, Option<ResourceType>> = touched(loads, stride).into_iter().map(|k| (k, None)).collect();
        for u in &ranges {
            let at = 4 * u.table_offset_dwords;
            if !at.is_multiple_of(stride) || 4 * u32::from(u.dwords) > stride {
                return Err(SkipReason::LaunchState(format!("a {:?} of {} dwords at byte {at} of root table {slot}", u.kind, u.dwords)));
            }
            entries.insert(at / stride, Some(u.kind));
        }
        let table = self.new_table(p, entries.last_key_value().map_or(1, |(k, _)| k + 1) * stride);
        for (k, kind) in entries {
            if samplers != 0 {
                let place = TablePlace { role: StageRole::Compute, source: BindingSourceKind::TableSampler, root_slot: slot, offset: k };
                self.sampler(table, k, &place)?;
                continue;
            }
            let sources: Vec<BindingSourceKind> = match kind {
                Some(kind) => view_source(kind).into_iter().collect(),
                None => vec![BindingSourceKind::TableSrv, BindingSourceKind::TableUav, BindingSourceKind::TableCbv],
            };
            let place = |&source: &BindingSourceKind| TablePlace { role: StageRole::Compute, source, root_slot: slot, offset: k };
            let what = kind.map_or("descriptor".to_owned(), |k| format!("{k:?}"));
            if let Some((source, &host)) = sources.iter().find_map(|s| Some((*s, self.plan.guest.views.get(&place(s))?))) {
                self.view(table, p.user_data, k, host, source == BindingSourceKind::TableCbv)?;
            } else if let Some(&evidence) = self.plan.guest.null_views.get(&(StageRole::Compute, slot, k)) {
                let may_hide_writes = kind.is_none_or(|k| k == ResourceType::Uav);
                self.notes.null_views.push(NullView { entry: format!("root table {slot} entry {k} ({what})"), may_hide_writes, evidence });
            } else {
                return Err(SkipReason::MissingBinding(format!("the {what} at entry {k} of root table {slot} is not in the replay plan")));
            }
        }
        Ok(())
    }

    /// The captured entries of the heap behind `p` that the program loads.
    fn heap_entries(
        &self,
        p: &RootParam,
        captured: &BTreeMap<TablePlace, u32>,
        source: BindingSourceKind,
        stride: u32,
    ) -> Result<BTreeMap<u32, u32>, SkipReason> {
        let Some(loads) = self.addresses.heaps.get(&p.user_data) else {
            if self.reads(p.user_data) {
                return Err(SkipReason::UnprovenAddress(format!("the {source:?} pointer is read but no load through it is traced")));
            }
            return Ok(BTreeMap::new());
        };
        let have: BTreeMap<u32, u32> =
            captured.iter().filter(|(at, _)| at.source == source).map(|(at, &host)| (at.offset, host)).collect();
        let entry = |k| match have.get(&k) {
            Some(&host) => Ok((k, host)),
            None => Err(SkipReason::MissingBinding(format!("{source:?} entry {k} was not captured"))),
        };
        touched(loads, stride).into_iter().map(entry).collect()
    }

    fn resource_heap(&mut self, p: &RootParam) -> Result<(), SkipReason> {
        let entries = self.heap_entries(p, &self.plan.guest.views, BindingSourceKind::ResourceHeap, VIEW_BYTES)?;
        let Some((last, _)) = entries.last_key_value() else { return Ok(()) };
        let table = self.new_table(p, (last + 1) * VIEW_BYTES);
        entries.into_iter().try_for_each(|(k, host)| self.view(table, p.user_data, k, host, false))
    }

    fn sampler_heap(&mut self, p: &RootParam) -> Result<(), SkipReason> {
        let source = BindingSourceKind::SamplerHeap;
        let entries = self.heap_entries(p, &self.plan.guest.samplers, source, SAMPLER_BYTES)?;
        let Some((last, _)) = entries.last_key_value() else { return Ok(()) };
        let table = self.new_table(p, (last + 1) * SAMPLER_BYTES);
        let place = |offset| TablePlace { role: StageRole::Compute, source, root_slot: 0, offset };
        entries.into_keys().try_for_each(|k| self.sampler(table, k, &place(k)))
    }

    fn sampler(&mut self, table: usize, k: u32, place: &TablePlace) -> Result<(), SkipReason> {
        let host = self.plan.guest.samplers.get(place);
        let words = host.and_then(|&h| self.plan.heap_samplers.iter().find(|s| s.slot == h)).map(|s| &s.words[..]);
        let words = words.ok_or_else(|| SkipReason::MissingBinding(format!("{:?} {} of slot {} was not captured", place.source, k, place.root_slot)))?;
        self.put(table, k * SAMPLER_BYTES, &encode_ssharp(words)?);
        Ok(())
    }

    /// Writes the descriptor of set-0 slot `host` as entry `k` of `table`, which user-data dword `pointer` points at.
    fn view(&mut self, table: usize, pointer: u8, k: u32, host: u32, cbv: bool) -> Result<(), SkipReason> {
        let slot = self.plan.set0_slots.iter().find(|s| s.slot == host).copied();
        let slot = slot.ok_or_else(|| SkipReason::MissingBinding(format!("host slot {host} of entry {k} is unbound")))?;
        let byte = k * VIEW_BYTES;
        let (words, target, byte_offset, encoding) = match slot {
            Set0SlotBinding { storage_view_idx: Some(v), .. } => self.image(v, true)?,
            Set0SlotBinding { sampled_view_idx: Some(v), .. } => self.image(v, false)?,
            _ => self.buffer(&slot, pointer, k, cbv)?,
        };
        self.put(table, byte, &words);
        let site = RelocSite::Table { index: table, byte: byte as usize };
        self.relocs.push(Reloc { site, target, byte_offset, encoding });
        Ok(())
    }

    fn image(&mut self, view: usize, storage: bool) -> Result<(Vec<u32>, RelocTarget, u64, RelocEncoding), SkipReason> {
        let plan = self.plan;
        let v = &plan.image_views[view];
        let words = encode_tsharp(&plan.textures[v.tex_idx], v, storage)?;
        let base = self.packed(v.tex_idx)?.base();
        Ok((words.to_vec(), RelocTarget::Buffer(plan.buffers.len() + v.tex_idx), 0, base))
    }

    fn packed(&mut self, tex_idx: usize) -> Result<&PackedImage, SkipReason> {
        use std::collections::btree_map::Entry;
        Ok(match self.images.entry(tex_idx) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(pack(&self.plan.textures[tex_idx])?),
        })
    }

    fn buffer(&self, slot: &Set0SlotBinding, pointer: u8, k: u32, cbv: bool) -> Result<(Vec<u32>, RelocTarget, u64, RelocEncoding), SkipReason> {
        let host = slot.slot as usize;
        let (shift, stride) = (self.plan.shifts[host], self.plan.strides[host]);
        let bad = |why: &str| SkipReason::BufferEncoding(format!("host slot {host}: {why}"));
        let slice = slot.storage_buf_slice().ok_or_else(|| bad("holds no buffer"))?;
        let (at, len) = self.window(slice, shift)?;
        let reaching = |f: fn(&VectorAccess) -> bool| self.addresses.vector.iter().find(|a| f(a) && a.may_reach(pointer, k * VIEW_BYTES));
        let words = match slot.uniform_texel_view {
            Some(TexelViewSpec { vk_format_raw, byte_offset, byte_len, .. }) => {
                if shift != 0 || byte_offset != at || byte_len > len {
                    return Err(bad("the typed view does not start with its capture or leaves it"));
                }
                let f = buffer_format(vk_format_raw)?;
                encode_vsharp(byte_len, f.bytes, Some(f), BufferKind::Typed)?
            }
            None if cbv => {
                if let Some(a) = reaching(|a| !a.row) {
                    return Err(SkipReason::UnprovenAddress(format!("{} may leave its row of the constant buffer at entry {k}", a.what)));
                }
                encode_vsharp(len, CBV_ROW_BYTES, None, BufferKind::Cbv)?
            }
            None if stride <= 1 => {
                if let Some(a) = reaching(|a| a.strided) {
                    return Err(bad(&format!("{} may index entry {k}, which was captured without a stride", a.what)));
                }
                encode_vsharp(len, stride, None, BufferKind::Raw)?
            }
            None => encode_vsharp(len, stride, None, BufferKind::Structured)?,
        };
        Ok((words.to_vec(), RelocTarget::Buffer(slice.buf_idx), at, RelocEncoding::VSharpBase))
    }

    fn finish(mut self, groups: Vec<[u32; 3]>) -> Result<BoundCase<'a>, SkipReason> {
        let plan = self.plan;
        let mut readback = Vec::with_capacity(plan.observable_outputs.len());
        for o in &plan.observable_outputs {
            readback.push(match o.kind {
                ObservableOutputKind::Buffer { buf_idx } => buf_idx,
                ObservableOutputKind::StorageImage { tex_idx } => {
                    self.packed(tex_idx)?;
                    plan.buffers.len() + tex_idx
                }
                other => return Err(SkipReason::Dispatch(format!("{other:?} is no compute output"))),
            });
        }
        let mut user_data = [0; USER_SGPRS as usize];
        if self.launch.spilled {
            self.spill();
        }
        for (&at, &word) in &self.user_words {
            user_data[usize::from(at)] = word;
        }
        for (part, &(at, target, byte_offset, encoding)) in (0..groups.len()).flat_map(|p| self.user_relocs.iter().map(move |r| (p, r))) {
            self.relocs.push(Reloc { site: RelocSite::UserSgpr { part, index: at.into() }, target, byte_offset, encoding });
        }
        let mut buffers: Vec<Vec<u8>> = plan.buffers.iter().map(|b| b.bytes.clone()).collect();
        buffers.extend((0..plan.textures.len()).map(|i| self.images.remove(&i).map_or(Vec::new(), |p| p.bytes)));
        let parts = groups.into_iter().map(|groups| NativePart { groups, user_data }).collect();
        let case = NativeCase { launch: self.launch, buffers, tables: self.tables, relocs: self.relocs, parts };
        Ok(BoundCase { case, readback, notes: self.notes })
    }

    /// Moves the user data from dword 16 on into the table whose address the program expects in `s[0:1]`.
    fn spill(&mut self) {
        let last = self.launch.layout.iter().map(|p| u32::from(p.user_data) + p.sgprs).max().unwrap_or(0);
        let byte = |at: u8| 4 * (u32::from(at) - u32::from(USER_SGPRS));
        let index = self.tables.len();
        self.tables.push(vec![0; 4 * last.saturating_sub(USER_SGPRS.into()) as usize]);
        for (at, word) in self.user_words.split_off(&USER_SGPRS) {
            self.put(index, byte(at), &[word]);
        }
        let (memory, registers): (Vec<_>, Vec<_>) = std::mem::take(&mut self.user_relocs).into_iter().partition(|r| r.0 >= USER_SGPRS);
        for (at, target, byte_offset, encoding) in memory {
            self.relocs.push(Reloc { site: RelocSite::Table { index, byte: byte(at) as usize }, target, byte_offset, encoding });
        }
        self.user_relocs = registers;
        self.user_relocs.push((0, RelocTarget::Table(index), 0, RelocEncoding::Va64));
    }
}

#[cfg(test)]
#[path = "bind_tests.rs"]
mod tests;

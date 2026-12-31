//! G: lane-gated and guarded memory effects.
use super::super::contracts::{
    D3_MAX_LOAD_WORDS, D3_OOB_SENTINEL_DWORD, D3_WINDOW_WORDS, Reflection, Sampler, V2Error, WaveModel,
};
use super::super::host::{DescFlags, MemEmitPlan, SliceOwner, ViewGroup, addressed_byte, constant_rows, live_dwords};
use super::super::ir::{
    AccessRole, Address, AtomicOp, CompType, DescKind, DescWord, DescriptorArm, EffectId, FxMap,
    FxSet, HandleKey, HostOp, HostScope, HostTexel, ImageDim, ImageOp, ImageShape, LaneOp, LodMode,
    MemAccess, MemOp, MemSpace, MipFilter, Op, OriginKey, ResourceProvenance, SampleKind, SamplerLod, Scalar,
    ScratchLoadKind, ScratchStoreKind, Ty, ValueId,
};
#[cfg(test)]
use super::super::ir::{IntOp, Module, SysValue};
use super::super::schedule::{Action, EffectBinding, EffectKind, Memories, Reach, Step, access_extent};
use super::helpers::HelperKey;
use super::types::{
    MEMORY_ALIGNED, SCOPE_DEVICE, SCOPE_SUBGROUP, SCOPE_WORKGROUP, TypeKey, builtin, cap, dec,
    glsl, inst, op, storage,
};
use super::{Ctx, DescRepr, R, no, refuse_at};
use crate::ResourceType;

mod x {
    pub const UNPACK_HALF_2X16: u32 = 62;
    pub const IMAGE_GATHER_EXTENDED: u32 = 25;
    pub const SAMPLED_CUBE_ARRAY: u32 = 45;
    pub const IMAGE_CUBE_ARRAY: u32 = 34;
    pub const IMAGE_MS_ARRAY: u32 = 48;
    pub const FORMAT_R32I: u32 = 24;
    pub const FORMAT_R32UI: u32 = 33;
    pub const FORMAT_R64UI: u32 = 40;
    pub const INT64_IMAGE_EXT: u32 = 5016;
    pub const S_MOD: u16 = 139;
    pub const IMAGE: u16 = 100;
    pub const DPDX: u16 = 207;
    pub const DPDY: u16 = 208;
    #[cfg(test)]
    pub const BIT_FIELD_U_EXTRACT: u16 = 203;
}
#[cfg(test)]
use x::BIT_FIELD_U_EXTRACT as OP_BIT_FIELD_U_EXTRACT;
use x::{DPDX as OP_DPDX, DPDY as OP_DPDY, IMAGE as OP_IMAGE};

mod addr;
mod atomic;
mod buffer;
mod desc_word;
mod descriptors;
mod exchange;
mod image;
mod image_coords;
mod lds_private;
#[cfg(test)]
mod range;
mod records;
mod sample;
mod ssbo;

use desc_word::constant_reads;
use descriptors::static_sampler;
use image::{DIM_BUFFER, ImageSource, host_texel, spatial, spv_dim};
use sample::SampleParts;

#[cfg(test)]
mod half_memory_tests;
#[cfg(test)]
mod tests;

const BIND_SAMPLED_IMAGE: u32 = 0;
const BIND_STORAGE_IMAGE: u32 = 1;
const BIND_STORAGE_BUFFER: u32 = 2;
const BIND_UNIFORM_TEXEL: u32 = 3;
const BIND_SAMPLER: u32 = 4;
const BIND_STORAGE_TEXEL: u32 = 6;
const SET_SAMPLERS_STAGE0: u32 = 1;
const SET_SAMPLERS_PS: u32 = 2;
const FILTER_COMPARISON: u32 = 0x80;
const SAMPLER_HEAP_LAST: u32 = 2_047;
const IO_BIAS: u32 = 0x1;
const IO_LOD: u32 = 0x2;
const IO_GRAD: u32 = 0x4;
const IO_CONST_OFFSET: u32 = 0x8;
const IO_OFFSET: u32 = 0x10;
const IO_SAMPLE: u32 = 0x40;
const IO_MIN_LOD: u32 = 0x80;
const STORAGE_PRIVATE: u32 = 6;
const TABLE_ENTRY_DWORDS: u32 = vesuvite_gpu_abi::view_record::VIEW_WORDS as u32;
const TS_WIDTH_LO_SHIFT: u32 = 30;
const TS_HEIGHT_SHIFT: u32 = 14;
const TS_LAST_LEVEL_SHIFT: u32 = 16;
const TS_TYPE_SHIFT: u32 = 28;
const TS_DST_SEL_XYZW: u32 = 0xfac;
const TS_WIDTH_MASK: u32 = 0x3fff;
const TS_HEIGHT_MASK: u32 = 0x3fff;
const TS_DEPTH_MASK: u32 = 0x1fff;
const TS_LEVEL_MASK: u32 = 0xf;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Texel {
    Float,
    Uint,
    Sint,
}

/// What a set-0 storage buffer variable promises about writes to the memory it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SsboView {
    /// `NonWritable`: nothing in the module writes it.
    ReadOnly,
    /// Neither `NonWritable` nor `Coherent`: `MemEmitPlan::relaxed_view` loads and lengths only.
    Relaxed,
    /// Stores, atomics and every other load; `Coherent` where `DeviceOrder::coherent` asks for it.
    Shared,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum VarKey {
    Ssbo { view: SsboView, float: bool, width: u8 },
    Sampler,
    Image {
        dim: u32,
        arrayed: bool,
        ms: bool,
        texel: Texel,
        storage: bool,
        depth: bool,
    },
    AtomicImage {
        dim: u32,
        arrayed: bool,
        ms: bool,
        signed: bool,
        wide: bool,
    },
}

#[derive(Clone, Copy)]
enum Place {
    Psb(u32),
    Ssbo { slot: u32, dword: u32, len: u32, redirect: Option<Redirect> },
    Rba2 { slot: u32, base: u32, clamp_window2: bool },
    Lds { var: u32, dword: u32 },
    Private { var: u32, dword: u32 },
}

#[derive(Default)]
pub(super) struct Mem {
    vars: FxMap<VarKey, u32>,
    atomic_images: FxMap<VarKey, u32>,
    lds: Option<u32>,
    statics: Vec<([u32; 4], bool, u32)>,
    static_sampler_loads: FxMap<u32, u32>,
    private: Option<u32>,
    uniform_slots: FxSet<u32>,
    non_uniform: FxSet<u32>,
    words: Vec<(u32, u32, bool)>,
    image: Option<(u16, u32, u32, u32)>,
    half_views: FxSet<(u8, u32)>,
    half_accesses: u32,
    code: Option<(u32, u32)>,
    tsharps: FxMap<(ValueId, u32), [u32; 4]>,
    footprint: Option<(u32, [(u32, u32); 4], u32)>,
    atomic: Option<(u16, u32, u32)>,
    subword: Option<(u32, u32, u32)>,
    ray: Option<(u32, u32)>,
    pub(super) broadcast_slots: FxMap<u32, (u32, u32)>,
    pub(super) exchange: ExchangeState,
    active_load_mask: Option<u32>,
    active_d3_pred: Option<u32>,
    active_wide: Option<u32>,
    active_ssbo_ro: bool,
    /// The access being emitted takes a `Relaxed` view: its plan admits one and the schedule makes it worth having.
    active_relaxed: bool,
    /// Some planned load takes a `Relaxed` view (`Ctx::mem_relaxed_views`).
    relaxed_views: Option<bool>,
    active_rba2: bool,
    /// The `vec4`s the active load fetches whole (`constant_rows`).
    active_rows: Option<Vec<u32>>,
    /// The active load takes constants by address (`MemEmitPlan::by_address`).
    active_by_address: bool,
    active_extract_only: bool,
    active_paired: bool,
    pub(in crate::v2::emit_spirv) in_phi_merge: bool,
    pub(super) in_pre: bool,
}

#[derive(Default)]
pub(super) struct ExchangeState {
    scratch: Option<u32>,
    slot_var: Option<u32>,
    pub(super) vote_var: Option<u32>,
    vote_slot_var: Option<u32>,
    wave_base: Option<u32>,
    private_word: Option<u32>,
    chunk: Option<u32>,
    lane_is_zero: Option<u32>,
    unpublished: Option<u32>,
}

#[derive(Clone, Copy)]
struct Redirect {
    first: u32,
    in_view: Option<u32>,
}

pub(super) fn reflect(c: &mut Ctx, r: &mut Reflection) {
    for &(words, compare, _) in &c.mem.statics {
        r.samplers.push(words);
        r.static_samplers.push(static_sampler(words, compare));
    }
    for &place in &c.mem.half_views {
        if !r.half_views.contains(&place) {
            r.half_views.push(place);
        }
    }
    r.half_views.sort_unstable();
    r.half_accesses += c.mem.half_accesses;
    let mem_meta = &c.plan.host().mem_meta;
    r.constant_reads = if mem_meta.sealed {
        mem_meta.constant_reads.clone()
    } else {
        constant_reads(c)
    };
}

fn located(e: V2Error, at: usize) -> V2Error {
    match e {
        V2Error::Refused(mut r) if r.offset.is_none() => {
            r.offset = Some(at);
            V2Error::Refused(r)
        }
        e => e,
    }
}

impl Ctx<'_> {
    pub(in crate::v2::emit_spirv) fn mem_plan_for(&self, v: ValueId) -> R<MemEmitPlan> {
        let meta = &self.plan.host().mem_meta;
        if !meta.sealed {
            return Err(refuse_at(self.offset(v), "unsealed memory metadata"));
        }
        meta.mem_plan
            .get(&v)
            .copied()
            .ok_or_else(|| refuse_at(self.offset(v), "missing mem_plan for memory effect"))
    }

    pub(in crate::v2::emit_spirv) fn mem_effect(&mut self, step: Step) -> R<()> {
        let v = step.value;
        let Op::Mem(m) = &self.value(v).op else {
            return Err(refuse_at(self.offset(v), "memory effect expected"));
        };
        let m: &MemAccess = m;
        let at = self.offset(v);
        let guards = self.layout.guards.len();
        self.mem.words.clear();
        self.mem.image = None;
        self.mem.footprint = None;
        self.mem.atomic = None;
        self.mem.subword = None;
        self.mem.ray = None;
        if self.plan.host().is_lowered_serial_effect(v) {
            if let Some((_, id)) = self.mem_access(v, m, false).map_err(|e| located(e, at))? {
                self.set_result(v, id);
            }
            return Ok(());
        }
        if self.plan.host().model == WaveModel::LanePairs && !self.plan.host().lowering_meta.single_owner_values {
            return Err(refuse_at(at, "unlowered serial store or atomic in lane pairs"));
        }
        let paired = self.plan.host().model == WaveModel::LanePairs
            && matches!(self.plan.host().origin_of(v).map(|o| o.owner), Some(SliceOwner::Slice(_)));
        let plan = self.mem_plan_for(v)?;
        let result = if plan.branchless_d3 && !paired {
            self.mem_branchless_load(&step, v, m)
        } else {
            self.guarded(&step, |c| c.mem_access(v, m, paired))
        }
        .map_err(|e| located(e, at))?;
        if let Some(id) = result {
            self.set_result(v, id);
        }
        if paired && matches!(step.action, Action::Load | Action::Store | Action::Atomic) {
            let (kind, words) = self.mem_paired_shape(step.action).map_err(|e| located(e, at))?;
            let predicate = match self.layout.guards[guards..].last() {
                Some(g) if g.step == step => g.predicate,
                Some(_) => return Err(refuse_at(at, "paired access guard")),
                None => 0,
            };
            self.bindings.push(EffectBinding {
                step,
                predicate,
                kind,
                words,
            });
        }
        Ok(())
    }

    fn mem_branchless_load(&mut self, step: &Step, v: ValueId, m: &MemAccess) -> R<Option<u32>> {
        let pred = self.predicate(step)?;
        self.mem.active_d3_pred = pred;
        let r = self.mem_access(v, m, false);
        let unfolded = self.mem.active_d3_pred.take().is_some();
        let r = r?;
        if unfolded {
            return Err(no("branchless D3 load whose predicate no sentinel select took"));
        }
        let out = r.map(|(_, id)| id);
        if let (Some(p), Some(id)) = (pred, out) {
            self.note_zero_when_false(id, p);
        }
        Ok(out)
    }

    fn mem_paired_shape(&mut self, action: Action) -> R<(EffectKind, Vec<(u32, u32)>)> {
        let words = std::mem::take(&mut self.mem.words);
        let load = action == Action::Load;
        let footprint = self.mem.footprint.take();
        let (subword, ray) = (self.mem.subword.take(), self.mem.ray.take());
        let image = self.mem.image.take();
        let atomic = self.mem.atomic.take();
        let shapes = [
            !words.is_empty(),
            footprint.is_some(),
            subword.is_some(),
            ray.is_some(),
            image.is_some(),
            atomic.is_some(),
        ];
        if shapes.iter().filter(|&&s| s).count() != 1 {
            return Err(no("paired access without one whole-dword, atomic or image shape"));
        }
        match (action, image, atomic) {
            (Action::Atomic, None, Some((op, pointer, result))) => {
                Ok((EffectKind::Atomic { op }, vec![(pointer, result)]))
            }
            (Action::Load, None, Some((op::ATOMIC_LOAD, pointer, result))) => {
                Ok((EffectKind::Atomic { op: op::ATOMIC_LOAD }, vec![(pointer, result)]))
            }
            (Action::Store, None, Some((op::ATOMIC_STORE, pointer, value))) => {
                Ok((EffectKind::Atomic { op: op::ATOMIC_STORE }, vec![(pointer, value)]))
            }
            (Action::Load | Action::Store, Some((op, image, coord, texel)), None) => {
                Ok((EffectKind::Image { op, image, coord, texel }, Vec::new()))
            }
            (Action::Load, None, None) if footprint.is_some() => {
                let (image, fetches, result) = footprint.expect("footprint");
                Ok((EffectKind::ImageFootprint { image, fetches, result }, Vec::new()))
            }
            (Action::Load, None, None) if ray.is_some() => {
                let (function, result) = ray.expect("ray");
                Ok((EffectKind::Ray { function, result }, Vec::new()))
            }
            (Action::Store, None, None) if subword.is_some() => {
                let (pointer, keep, placed) = subword.expect("subword");
                Ok((EffectKind::SubwordStore { pointer, keep, placed }, Vec::new()))
            }
            (Action::Load | Action::Store, None, None) if words.iter().all(|w| w.2 == load) => {
                let kind = if load { EffectKind::Load } else { EffectKind::Store };
                Ok((kind, words.into_iter().map(|(p, v, _)| (p, v)).collect()))
            }
            _ => Err(no("paired access without one whole-dword, atomic or image shape")),
        }
    }

    fn mem_access(&mut self, v: ValueId, m: &MemAccess, paired: bool) -> R<Option<(u32, u32)>> {
        let plan = self.mem_plan_for(v)?;
        let prev_load_mask = self.mem.active_load_mask;
        let prev_wide = self.mem.active_wide;
        let prev_ssbo_ro = self.mem.active_ssbo_ro;
        let prev_relaxed = self.mem.active_relaxed;
        let prev_rba2 = self.mem.active_rba2;
        let prev_extract_only = self.mem.active_extract_only;
        let prev_paired = self.mem.active_paired;
        self.mem.active_load_mask = if !paired && m.op == MemOp::Load {
            (plan.live_word_mask != 0).then_some(plan.live_word_mask)
        } else {
            None
        };
        self.mem.active_wide = if !paired && m.op == MemOp::Load && plan.wide_width >= 2 {
            Some(u32::from(plan.wide_width))
        } else {
            None
        };
        self.mem.active_ssbo_ro =
            m.op == MemOp::Load && (plan.ssbo_ro || self.plan.host().mem_meta.read_only_buffers);
        self.mem.active_relaxed = plan.relaxed_view.is_some() && self.mem_relaxed_views();
        self.mem.active_rba2 = plan.uses_rba2();
        let rows = if paired { None } else { constant_rows(&self.plan.host().module, m, plan) };
        let prev_rows = std::mem::replace(&mut self.mem.active_rows, rows);
        let prev_by_address = std::mem::replace(&mut self.mem.active_by_address, plan.by_address);
        self.mem.active_extract_only = self.extract_only.get(v.index()).copied().unwrap_or(false);
        self.mem.active_paired = paired;
        let out = self.mem_dispatch(m);
        self.mem.active_load_mask = prev_load_mask;
        self.mem.active_wide = prev_wide;
        self.mem.active_ssbo_ro = prev_ssbo_ro;
        self.mem.active_relaxed = prev_relaxed;
        self.mem.active_rba2 = prev_rba2;
        self.mem.active_rows = prev_rows;
        self.mem.active_by_address = prev_by_address;
        self.mem.active_extract_only = prev_extract_only;
        self.mem.active_paired = prev_paired;
        match (out?, m.result) {
            (Some(id), Some(ty)) => Ok(Some((self.repr(ty)?, id))),
            (None, None) => Ok(None),
            (Some(_), None) => Ok(None),
            (None, Some(_)) => Err(no("access without its result")),
        }
    }

    fn mem_dispatch(&mut self, m: &MemAccess) -> R<Option<u32>> {
        Ok(match (m.space, m.op) {
            (_, MemOp::Bvh) => Some(self.emit_bvh(m)?),
            (MemSpace::Image, _) => self.emit_image(m)?,
            (MemSpace::Buffer | MemSpace::Scalar, _)
                if matches!(m.address, Address::BufferSlot { .. }) || m.descriptor.is_some() =>
            {
                self.emit_buffer(m)?
            }
            (MemSpace::Buffer | MemSpace::Global | MemSpace::Scalar, _)
                if matches!(m.address, Address::Pointer { .. }) =>
            {
                self.emit_pointer(m)?
            }
            (MemSpace::Global | MemSpace::Scalar, _) => self.emit_pointer(m)?,
            (MemSpace::Lds, _) => self.emit_lds(m)?,
            (MemSpace::Private, _) => self.emit_private(m)?,
            (MemSpace::Flat, _) => return Err(no("flat access without a resolved aperture")),
            (MemSpace::Gds, _) => return Err(no("GDS access")),
            (MemSpace::CodeConst, _) => Some(self.emit_code_const(m)?),
            (MemSpace::Buffer, _) => return Err(no("buffer access without a descriptor")),
        })
    }
}

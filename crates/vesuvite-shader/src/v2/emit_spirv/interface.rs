//! G: entry interface variables and builtins.
mod exports;
mod mesh;
#[cfg(test)]
pub(super) mod tests;
mod varyings;

use super::super::cfg::{BlockId, StructuredNode};
use super::super::contracts::{HOST_QUAD_MASK, Reflection, Semantic, WaveModel};
use super::super::ir::{
    BaryKind, FxMap, FxSet, Input, Interp, IoComp, IoSlot, Module, Op, SysValue, Ty, UserDataEntry,
    ValueId,
};
use super::types::{TypeKey, builtin, cap, dec, op, storage};
use super::{Ctx, R, no, refuse_at};
use crate::{HwStage, RootType};
use vesuvite_gpu_abi::push_plan::{CARD_ADDRESS_BITS, PUSH_WORDS, QUAD_MASK_AT, RootKind};
use std::collections::BTreeMap;
use varyings::{AttrKind, attr_kind, varying_decl};

const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_ATOMIC_STORE: u16 = 228;
/// Why a word is not there that the host pushed only beside the slot lists.
const NOT_PUSHED: &str = "a word of the slot lists under the records interface";
const ROOT_ADDRESS_AS_DATA: &str = "root descriptor address read as data";
const CAP_GEOMETRY: u32 = 2;
const CAP_DRAW_PARAMETERS: u32 = 4427;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
const DEC_COMPONENT: u32 = 31;
const DEC_INDEX: u32 = 32;
const DEC_PER_VERTEX_KHR: u32 = 5285;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const BUILTIN_PRIMITIVE_LINE_INDICES_EXT: u32 = 5295;
const BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT: u32 = 5296;
const BUILTIN_CULL_PRIMITIVE_EXT: u32 = 5299;
/// Mesh output maxima every `VK_EXT_mesh_shader` device supports.
const MESH_OUTPUT_MAX: u32 = 256;
/// Primitive export dword: 9-bit vertex indices every 10 bits, bit 31 the null primitive.
const PRIM_INDEX_MASK: u32 = 0x1ff;
const PRIM_INDEX_STRIDE: u32 = 10;
const PRIM_NULL: u32 = 1 << 31;
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_CULL_DISTANCE: u32 = 33;
const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;
const BUILTIN_BASE_VERTEX: u32 = 4424;
const BUILTIN_BASE_INSTANCE: u32 = 4425;
const BUILTIN_BARY_COORD_KHR: u32 = 5286;
const BUILTIN_BARY_COORD_NO_PERSP_KHR: u32 = 5287;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;
const EXT_BARYCENTRIC: &str = "SPV_KHR_fragment_shader_barycentric";
const EXT_MESH: &str = "SPV_EXT_mesh_shader";
/// The push-constant block every stage shares.
const PUSH_BYTES: u32 = 4 * PUSH_WORDS as u32;
/// Group info SGPR: wave count in bits 0-5, wave index from bit 6.
const GROUP_WAVE_SHIFT: u32 = 6;
const GROUP_FIELD_MAX: u32 = 63;

/// Entry interface state: variables, entry-hoisted loads and per-stage facts.
#[derive(Default)]
pub(super) struct Io {
    pub entry_exec: Option<u32>,
    pub launch: Option<u32>,
    pub logical_index: [Option<u32>; 2],
    pub guest_half: Option<u32>,
    pub guest_half_high: Option<u32>,
    pub lane_id_0: Option<u32>,
    pub lane_bit_mask_0: Option<u32>,
    pub ballot_word: FxMap<u32, u32>,
    pub own_word_ballot_preds: Option<FxSet<ValueId>>,
    /// A `FragDepth` store was emitted; the entry needs `DepthReplacing`.
    pub frag_depth: bool,
    /// `(max_vertices, max_primitives, topology)` of a mesh entry.
    pub mesh: Option<(u32, u32, u8)>,
    /// `OpSetMeshOutputsEXT` was emitted; mesh output stores may follow.
    mesh_counts: bool,
    /// Single-wave mesh entry: `Function` variables holding the allocated `[vertices, primitives]`, 0 until allocated.
    mesh_allocated: Option<[u32; 2]>,
    /// `GsAllocReq` was lowered.
    mesh_alloc: bool,
    /// Multi-wave mesh entry: the `[vertices, primitives]` counts `GsAllocReq` hands to the exit.
    frame_counts: Option<FrameCounts>,
    /// Multi-wave mesh entry: per half, the `Function` highest corner index its primitive export stored, 0 until then.
    frame_corners: Vec<(u8, u32)>,
    /// `(pointer, value)` of each `Output` store the current mesh export made, for its paired binding.
    export_words: Vec<(u32, u32)>,
    push: Option<u32>,
    push_loads: FxMap<u32, u32>,
    unknown_zero: Option<u32>,
    builtins: FxMap<(u32, u32), u32>,
    builtin_loads: FxMap<(u32, u32), u32>,
    helper: Option<u32>,
    attr_kinds: FxMap<u8, AttrKind>,
    /// Input variable and its entry load per `(location, component)`.
    inputs: FxMap<(u32, u8), (u32, u32)>,
    outputs: FxMap<OutKey, u32>,
}

/// Variables that hold a multi-wave mesh group's allocated `[vertices, primitives]`.
#[derive(Clone, Copy)]
enum FrameCounts {
    /// `Workgroup`: one wave allocates, and a barrier brings its counts to the others.
    Shared([u32; 2]),
    /// `Function`: under `Threads` every thread allocates with the same counts and needs only its own.
    Own([u32; 2]),
}

impl Io {
    /// The multi-wave mesh frame was emitted with shared counts: its two barriers run at entry and at the uniform exit, so every invocation meets them.
    pub(super) fn mesh_framed(&self) -> bool {
        matches!(self.frame_counts, Some(FrameCounts::Shared(_)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum OutKey {
    /// `(Location, Component)`.
    Location(u32, u8),
    Builtin(u32),
    /// Dual-source blend output: `Location 0, Index n`.
    Dual(u32),
}

/// The mesh output array an export writes, indexing `Io::mesh_allocated`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MeshOut {
    Vertex = 0,
    Primitive = 1,
}

pub(super) fn exec_model(stage: HwStage) -> u32 {
    match stage {
        HwStage::Vs | HwStage::Ls | HwStage::Es => 0,
        HwStage::Hs => 1,
        HwStage::Gs => 3,
        HwStage::Ps => 4,
        HwStage::Cs => 5,
        HwStage::Ms => 5365,
    }
}

/// Stage capabilities and the per-attribute declaration plan.
pub(super) fn declare(c: &mut Ctx) -> R<()> {
    match c.m.stage {
        HwStage::Vs | HwStage::Ps | HwStage::Cs => {}
        HwStage::Gs => c.s.cap(CAP_GEOMETRY),
        HwStage::Ms => {
            let (max_v, max_p, topology) = c
                .m
                .interface
                .mesh
                .ok_or_else(|| no("mesh output maxima not carried by the module"))?;
            if !matches!(topology, 1 | 2) {
                return Err(no("mesh output topology"));
            }
            if !(1..=MESH_OUTPUT_MAX).contains(&max_v) || !(1..=MESH_OUTPUT_MAX).contains(&max_p) {
                return Err(no("mesh output maxima beyond the guaranteed limits"));
            }
            c.s.cap(CAP_MESH_SHADING_EXT);
            c.s.ext(EXT_MESH);
            c.io.mesh = Some((max_v, max_p, topology));
        }
        HwStage::Ls | HwStage::Hs | HwStage::Es => {
            return Err(no("stage has no entry interface"));
        }
    }
    c.declare_exchange_scratch();
    if c.subgroup_logical() {
        c.builtin_u32(builtin::SUBGROUP_ID);
        c.builtin_u32(builtin::SUBGROUP_LOCAL_INVOCATION_ID);
    }
    let mut kinds: BTreeMap<u8, Vec<(Interp, usize)>> = BTreeMap::new();
    for (i, v) in c.m.values.iter().enumerate() {
        if let (true, Op::Input(Input::Attribute { attr, interp, .. })) = (c.live[i], &v.op) {
            if c.m.stage != HwStage::Ps {
                return Err(refuse_at(v.offset, "attribute input outside a pixel entry"));
            }
            if v.ty == Ty::F16 && matches!(interp, Interp::Bary(_)) {
                return Err(refuse_at(v.offset, "interpolated 16-bit attribute"));
            }
            kinds.entry(*attr).or_default().push((*interp, v.offset));
        }
    }
    for (attr, reads) in kinds {
        let kind = attr_kind(&reads)?;
        c.io.attr_kinds.insert(attr, kind);
    }
    Ok(())
}

/// `slot` as declared: the variable at `(location, component)` carrying it, 0 when none was emitted.
fn semantic(slot: &IoSlot, (location, component): (u32, u8), var_id: u32) -> Semantic {
    let (name, index) = slot.semantic.clone().unwrap_or_default();
    Semantic {
        name,
        index,
        kind: slot.kind,
        comp: slot.comp.map_or(0, IoComp::d3d),
        row: slot.row,
        col: slot.component,
        cols: slot.comps,
        location,
        component,
        per_primitive: slot.per_primitive,
        var_id,
    }
}

/// The `(Location, Component)` of the varying variable `slot` lives in.
fn varying_at(slots: &[IoSlot], slot: &IoSlot) -> (u32, u8) {
    match varying_decl(slots, slot.location, slot.per_primitive, slot.component) {
        Ok(Some(d)) => (d.location, d.component),
        _ => (slot.location, slot.component),
    }
}

/// The interface half of the reflection derivable from the module.
pub(super) fn reflect(c: &mut Ctx, r: &mut Reflection) {
    let i = &c.m.interface;
    let stage = c.m.stage;
    let dual = c.plan.options().dual_src_blend;
    let input = |s: &IoSlot| {
        let at = if stage == HwStage::Ps { varying_at(&i.inputs, s) } else { (s.location, 0) };
        semantic(s, at, c.io.inputs.get(&at).map_or(0, |v| v.0))
    };
    let output = |slots: &[IoSlot], s: &IoSlot| {
        let (at, key) = match stage {
            HwStage::Ps if dual && s.location < 2 => ((0, 0), OutKey::Dual(s.location)),
            HwStage::Ps => ((s.location, 0), OutKey::Location(s.location, 0)),
            _ => {
                let at = varying_at(slots, s);
                (at, OutKey::Location(at.0, at.1))
            }
        };
        semantic(s, at, c.io.outputs.get(&key).copied().unwrap_or(0))
    };
    r.inputs = i.inputs.iter().filter(|s| stage != HwStage::Vs || s.kind == 0).map(input).collect();
    r.outputs = i.outputs.iter().map(|s| output(&i.outputs, s)).collect();
    r.primitive_outputs = i.primitive_outputs.iter().map(|s| output(&i.primitive_outputs, s)).collect();
    r.mesh = c.io.mesh;
    r.helper_lanes = c.m.stage == HwStage::Ps
        && c.m.values.iter().any(|v| {
            let t = v.op.traits();
            t.derivative || t.helper_sensitive
        });
}

impl Ctx<'_> {
    /// The user data dword the host fills from `origin`, loaded once at entry.
    fn user_word(&mut self, origin: Option<UserDataEntry>) -> Result<u32, &'static str> {
        if origin.is_some_and(|u| u.root == RootType::Descriptor) {
            return Err(ROOT_ADDRESS_AS_DATA);
        }
        let at = self.planned_root_word(origin)?;
        Ok(self.push_u32(4 * u32::from(at)))
    }

    /// The place the push plan gives a user data dword of the root layout, or the quad mask.
    fn planned_root_word(&self, origin: Option<UserDataEntry>) -> Result<u8, &'static str> {
        let u = origin.ok_or("user data without a root layout under the records interface")?;
        let plan = self.push_plan()?;
        let root = plan.root(u.slot).ok_or("root parameter outside the push plan");
        match u.root {
            RootType::Table if u.dword == 0 => root.and_then(|r| (r.kind == RootKind::Table).then_some(r.at).ok_or("root parameter of another kind in the push plan")),
            RootType::Constants => root.and_then(|r| {
                let constants = matches!(r.kind, RootKind::Constants(_));
                r.word(u.dword).filter(|_| constants).ok_or("root constants outside the push plan")
            }),
            RootType::Other(HOST_QUAD_MASK) => Ok(QUAD_MASK_AT),
            _ => Err(NOT_PUSHED),
        }
    }

    /// The layout origin of user data dword `index`; `None` only for a module without a layout.
    fn user_origin(&self, index: u8) -> Result<Option<UserDataEntry>, &'static str> {
        let i = &self.m.interface;
        if i.user_data.is_empty() {
            return Ok(None);
        }
        i.user_data_at(u32::from(index))
            .map(Some)
            .ok_or("user data dword outside the root layout")
    }

    fn push_block(&mut self) -> u32 {
        if let Some(v) = self.io.push {
            return v;
        }
        let u = self.s.u32();
        let len = self.s.uc(PUSH_BYTES / 4);
        let arr = self.s.ty(TypeKey::Array(u, len, Some(4)));
        let block = self.s.ty(TypeKey::Struct(vec![arr], true));
        let v = self.s.global(storage::PUSH_CONSTANT, block);
        self.io.push = Some(v);
        v
    }

    /// The `u32` at `byte_off` of the push-constant block, loaded once at entry.
    pub(super) fn push_u32(&mut self, byte_off: u32) -> u32 {
        assert!(
            byte_off % 4 == 0 && byte_off < PUSH_BYTES,
            "push-constant offset outside the block"
        );
        if let Some(&id) = self.io.push_loads.get(&byte_off) {
            return id;
        }
        let block = self.push_block();
        let u = self.s.u32();
        let p = self.s.ptr(storage::PUSH_CONSTANT, u);
        let (zero, index) = (self.s.uc(0), self.s.uc(byte_off / 4));
        let at = self
            .pre
            .op(&mut self.s, op::ACCESS_CHAIN, p, &[block, zero, index]);
        let id = self.pre.op(&mut self.s, op::LOAD, u, &[at]);
        self.io.push_loads.insert(byte_off, id);
        id
    }

    /// Zero in every draw and dispatch, which no compiler can know: see [`CARD_ADDRESS_BITS`].
    pub(super) fn unknown_zero(&mut self) -> u32 {
        if let Some(zero) = self.io.unknown_zero {
            return zero;
        }
        let upper = self.push_u32(4);
        let (u, k) = (self.s.u32(), self.s.uc(CARD_ADDRESS_BITS - 32));
        let zero = self.pre.op(&mut self.s, op::SHIFT_RIGHT_LOGICAL, u, &[upper, k]);
        self.io.unknown_zero = Some(zero);
        zero
    }

    /// `HostOp::LaneZero`.
    pub(super) fn lane_zero(&mut self) -> u32 {
        let (zero, lane, u) = (self.unknown_zero(), self.builtin_u32(builtin::LOCAL_INVOCATION_INDEX), self.s.u32());
        self.pre.op(&mut self.s, op::BITWISE_AND, u, &[zero, lane])
    }

    /// The little-endian `u64` at `byte_off` of the push-constant block.
    pub(super) fn push_u64(&mut self, byte_off: u32) -> u32 {
        let (lo, hi) = (self.push_u32(byte_off), self.push_u32(byte_off + 4));
        let u2 = self.s.uvec(2);
        let v = self
            .pre
            .op(&mut self.s, op::COMPOSITE_CONSTRUCT, u2, &[lo, hi]);
        let u64 = self.s.ty(TypeKey::Int(64, false));
        self.pre.op(&mut self.s, op::BITCAST, u64, &[v])
    }

    /// The table root at root parameter `slot`: its low address word.
    pub(super) fn table_root(&mut self, slot: u8) -> R<u32> {
        if !self.m.interface.user_data.is_empty() && self.m.interface.table_index(slot).is_none() {
            return Err(no("table root outside the root layout"));
        }
        self.user_word(Some(UserDataEntry { index: slot.into(), slot, root: RootType::Table, dword: 0 })).map_err(no)
    }

    fn input_var(&mut self, b: u32, ty: u32, decoration: u32, integer: bool) -> u32 {
        if let Some(&v) = self.io.builtins.get(&(b, decoration)) {
            return v;
        }
        let v = self.s.global(storage::INPUT, ty);
        self.s.decorate(v, dec::BUILT_IN, &[b]);
        if decoration != 0 {
            self.s.decorate(v, decoration, &[]);
        }
        if integer && self.m.stage == HwStage::Ps {
            self.s.decorate(v, dec::FLAT, &[]);
        }
        self.io.builtins.insert((b, decoration), v);
        v
    }

    /// A builtin input loaded once at entry.
    fn builtin(&mut self, b: u32, ty: u32, decoration: u32, integer: bool) -> u32 {
        if let Some(&id) = self.io.builtin_loads.get(&(b, decoration)) {
            return id;
        }
        let v = self.input_var(b, ty, decoration, integer);
        let id = self.pre_op(op::LOAD, |_| ty, &[v]);
        self.io.builtin_loads.insert((b, decoration), id);
        id
    }

    /// A scalar `u32` builtin input, loaded at entry.
    pub(super) fn builtin_u32(&mut self, b: u32) -> u32 {
        if matches!(
            b,
            builtin::SUBGROUP_LOCAL_INVOCATION_ID | builtin::SUBGROUP_ID
        ) {
            self.s.cap(cap::GROUP_NON_UNIFORM);
        }
        let u = self.s.u32();
        self.builtin(b, u, 0, true)
    }

    fn builtin_uvec3(&mut self, b: u32, c: u8) -> R<u32> {
        if c >= 3 {
            return Err(no("builtin component outside a 3-vector"));
        }
        let u3 = self.s.uvec(3);
        let v = self.builtin(b, u3, 0, true);
        let u = self.s.u32();
        Ok(self
            .pre
            .op(&mut self.s, op::COMPOSITE_EXTRACT, u, &[v, u32::from(c)]))
    }

    /// `HelperInvocation` at entry; `Volatile` because demotion can change it.
    pub(super) fn helper_invocation_pre(&mut self) -> u32 {
        if let Some(id) = self.io.helper {
            return id;
        }
        let b = self.s.bool();
        let v = self.input_var(builtin::HELPER_INVOCATION, b, dec::VOLATILE, false);
        let id = self.pre_op(op::LOAD, |_| b, &[v]);
        self.io.helper = Some(id);
        id
    }

    /// Whether guest invocations are numbered by full-subgroup ids, which Vulkan never ties to `LocalInvocationIndex`.
    pub(super) fn subgroup_logical(&self) -> bool {
        matches!(self.plan.host().model, WaveModel::LanePairs | WaveModel::SplitExchange)
    }

    /// This invocation's guest-logical index in its workgroup for `half` (0 or 1 under lane pairs), cached in the entry prologue.
    pub(super) fn logical_index_half(&mut self, half: u8) -> u32 {
        if !self.subgroup_logical() {
            return self.builtin_u32(builtin::LOCAL_INVOCATION_INDEX);
        }
        let slot = usize::from(half == 1);
        if let Some(id) = self.io.logical_index[slot] {
            return id;
        }
        let idx0 = if let Some(id) = self.io.logical_index[0] {
            id
        } else {
            let wave = self.builtin_u32(builtin::SUBGROUP_ID);
            let lane = self.builtin_u32(builtin::SUBGROUP_LOCAL_INVOCATION_ID);
            let guest_lanes_per_subgroup = if self.plan.host().model == WaveModel::LanePairs { 6 } else { 5 };
            let u = self.s.u32();
            let shift = self.uc(guest_lanes_per_subgroup);
            let base = self.pre_op(op::SHIFT_LEFT_LOGICAL, |_| u, &[wave, shift]);
            let id = self.pre_op(op::BITWISE_OR, |_| u, &[base, lane]);
            self.io.logical_index[0] = Some(id);
            id
        };
        if half == 1 {
            let u = self.s.u32();
            let k = self.uc(32);
            let id = self.pre_op(op::BITWISE_OR, |_| u, &[idx0, k]);
            self.io.logical_index[1] = Some(id);
            id
        } else {
            idx0
        }
    }

    fn logical_size(&self, at: usize) -> R<[u32; 3]> {
        self.m
            .workgroup_size
            .ok_or_else(|| refuse_at(at, "group-relative value without a workgroup size"))
    }

    fn local_id(&mut self, c: u8, at: usize) -> R<u32> {
        if !self.subgroup_logical() {
            return self.builtin_uvec3(builtin::LOCAL_INVOCATION_ID, c);
        }
        let [x, y, _] = self.logical_size(at)?;
        let i = self.logical_index_half(0);
        let (cx, cy, cxy) = (self.uc(x), self.uc(y), self.uc(x * y));
        Ok(match c {
            0 => self.uop(op::U_MOD, i, cx),
            1 => {
                let row = self.uop(op::U_DIV, i, cx);
                self.uop(op::U_MOD, row, cy)
            }
            2 => self.uop(op::U_DIV, i, cxy),
            _ => return Err(refuse_at(at, "local id component")),
        })
    }

    fn wave_in_group(&mut self) -> u32 {
        let i = self.logical_index_half(0);
        let shift = self.uc(self.m.guest.lanes().trailing_zeros());
        self.uop(op::SHIFT_RIGHT_LOGICAL, i, shift)
    }

    /// A system value rebuilt in guest-logical terms.
    pub(super) fn sys(&mut self, v: ValueId, s: SysValue) -> R<u32> {
        let at = self.offset(v);
        let ty = self.value(v).ty;
        let stage = self.m.stage;
        let compute = matches!(stage, HwStage::Cs | HwStage::Ms);
        let word = match s {
            SysValue::LocalId(c) if compute => self.local_id(c, at)?,
            SysValue::WorkgroupId(c) if compute => self.builtin_uvec3(builtin::WORKGROUP_ID, c)?,
            SysValue::WaveInGroup if compute => self.wave_in_group(),
            SysValue::GroupInfo if compute => {
                let size: u32 = self.logical_size(at)?.iter().product();
                let waves = size.div_ceil(self.m.guest.lanes());
                if waves > GROUP_FIELD_MAX {
                    return Err(refuse_at(at, "wave count outside the group info field"));
                }
                let wave = self.wave_in_group();
                let (sh, n) = (self.uc(GROUP_WAVE_SHIFT), self.uc(waves));
                let hi = self.uop(op::SHIFT_LEFT_LOGICAL, wave, sh);
                self.uop(op::BITWISE_OR, hi, n)
            }
            SysValue::VertexId | SysValue::InstanceId if stage == HwStage::Vs => {
                self.s.cap(CAP_DRAW_PARAMETERS);
                let (index, base) = if s == SysValue::VertexId {
                    (builtin::VERTEX_INDEX, BUILTIN_BASE_VERTEX)
                } else {
                    (builtin::INSTANCE_INDEX, BUILTIN_BASE_INSTANCE)
                };
                let (i, b) = (self.builtin_u32(index), self.builtin_u32(base));
                self.uop(op::I_SUB, i, b)
            }
            SysValue::PrimitiveId if stage == HwStage::Ps => {
                self.s.cap(CAP_GEOMETRY);
                self.builtin_u32(builtin::PRIMITIVE_ID)
            }
            SysValue::SampleId if stage == HwStage::Ps => {
                self.s.cap(cap::SAMPLE_RATE_SHADING);
                self.builtin_u32(builtin::SAMPLE_ID)
            }
            SysValue::Coverage if stage == HwStage::Ps => {
                let u = self.s.u32();
                let one = self.s.uc(1);
                let arr = self.s.ty(TypeKey::Array(u, one, None));
                let m = self.builtin(builtin::SAMPLE_MASK, arr, 0, true);
                self.pre.op(&mut self.s, op::COMPOSITE_EXTRACT, u, &[m, 0])
            }
            SysValue::FrontFacing if stage == HwStage::Ps => {
                let b = self.s.bool();
                let f = self.builtin(builtin::FRONT_FACING, b, 0, false);
                let (one, zero) = (self.uc(1.0f32.to_bits()), self.uc(0));
                let u = self.s.u32();
                self.sel(u, f, one, zero)
            }
            SysValue::FragCoord(c) if stage == HwStage::Ps && c < 4 => {
                let f = self.s.f32();
                let f4 = self.s.vec(f, 4);
                let v4 = self.builtin(builtin::FRAG_COORD, f4, 0, false);
                let x = self
                    .pre
                    .op(&mut self.s, op::COMPOSITE_EXTRACT, f, &[v4, u32::from(c)]);
                let x = if c == 3 {
                    let one = self.s.fc(1.0);
                    self.o(op::F_DIV, f, &[one, x])
                } else {
                    x
                };
                return self.from_f32(x, ty);
            }
            SysValue::Bary(kind, i) if stage == HwStage::Ps && i < 2 => {
                let w = self.bary_weight(at, kind, i)?;
                return self.from_f32(w, ty);
            }
            SysValue::Ancillary => return Err(refuse_at(at, "pixel ancillary bits")),
            SysValue::GsVertexOffset(_) => return Err(refuse_at(at, "geometry vertex offsets")),
            SysValue::PrimMask => return Err(refuse_at(at, "primitive mask read as data")),
            SysValue::Pc(_) => return Err(refuse_at(at, "program counter read as data")),
            _ => return Err(refuse_at(at, "system value outside its stage")),
        };
        self.from_bits32(word, ty)
    }

    /// An `f32` id as a value of IR type `ty`.
    fn from_f32(&mut self, x: u32, ty: Ty) -> R<u32> {
        if ty == Ty::F32 {
            return Ok(x);
        }
        let u = self.s.u32();
        let word = self.bitcast(u, x);
        self.from_bits32(word, ty)
    }

    /// An entry input: inline user data or a pixel attribute.
    pub(super) fn input(&mut self, v: ValueId, i: Input) -> R<u32> {
        let at = self.offset(v);
        let ty = self.value(v).ty;
        match i {
            Input::UserSgpr(n) => {
                let word = self
                    .user_origin(n)
                    .and_then(|origin| self.user_word(origin))
                    .map_err(|why| refuse_at(at, why))?;
                self.from_bits32(word, ty)
            }
            Input::Attribute { attr, chan, interp } => self.attribute(at, ty, attr, chan, interp),
        }
    }
}

/// Whether `v` sits in a block heading a top-level region, which every invocation runs at most once.
#[cfg(test)]
fn runs_once(m: &Module, v: ValueId) -> bool {
    m.blocks.iter().position(|b| b.instructions.contains(&v)).is_some_and(|b| block_runs_once(m, BlockId(b)))
}

/// Whether block `b` heads a top-level region, which every invocation runs at most once.
fn block_runs_once(m: &Module, b: BlockId) -> bool {
    m.regions.iter().any(|n| match n {
        StructuredNode::Block(x)
        | StructuredNode::Return(x)
        | StructuredNode::If { header: x, .. }
        | StructuredNode::Switch { header: x, .. } => *x == b,
        _ => false,
    })
}

fn perspective(b: BaryKind) -> bool {
    matches!(
        b,
        BaryKind::PerspSample | BaryKind::PerspCenter | BaryKind::PerspCentroid
    )
}

/// The barycentric builtin and its sampling decoration (`0` for center).
fn bary_builtin(kind: BaryKind) -> Option<(u32, u32)> {
    let b = if perspective(kind) {
        BUILTIN_BARY_COORD_KHR
    } else {
        BUILTIN_BARY_COORD_NO_PERSP_KHR
    };
    let d = match kind {
        BaryKind::PerspPullModel => return None,
        BaryKind::PerspCentroid | BaryKind::LinearCentroid => dec::CENTROID,
        BaryKind::PerspSample | BaryKind::LinearSample => dec::SAMPLE,
        BaryKind::PerspCenter | BaryKind::LinearCenter => 0,
    };
    Some((b, d))
}

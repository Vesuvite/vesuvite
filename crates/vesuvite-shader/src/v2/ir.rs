//! Frozen Seam 0 IR: types, op families, effects, use sites and full verification.
use super::contracts::DbShaderControl;
use super::cfg::{Block, BlockId, EdgeId, StructuredNode};
use crate::{HwStage, RootType};

mod host_op;
mod ops;
mod sampling;
mod traits;
mod verify;
mod verify_types;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod verify_regions_tests;

pub use host_op::*;
pub use ops::*;
pub use sampling::*;
pub use traits::OpTraits;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub u32);

impl ValueId {
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Operands stored inline before an op's use list spills to the heap.
const INLINE_OPERANDS: usize = 8;

/// An op's operand values in use order: the first `INLINE_OPERANDS` inline, the rest in `spill`.
#[derive(Clone, Debug)]
pub struct Operands {
    inline: [ValueId; INLINE_OPERANDS],
    len: usize,
    at: usize,
    spill: Vec<ValueId>,
}

impl Operands {
    fn push(&mut self, v: ValueId) {
        match self.inline.get_mut(self.len) {
            Some(slot) => *slot = v,
            None => self.spill.push(v),
        }
        self.len += 1;
    }
}

impl Iterator for Operands {
    type Item = ValueId;

    fn next(&mut self) -> Option<ValueId> {
        let i = self.at;
        if i >= self.len {
            return None;
        }
        self.at += 1;
        Some(match self.inline.get(i) {
            Some(&v) => v,
            None => self.spill[i - INLINE_OPERANDS],
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.len - self.at;
        (n, Some(n))
    }
}

impl ExactSizeIterator for Operands {}

/// FxHash's multiply-rotate step: v2's analysis memos key on small ids, where SipHash dominated run time.
#[derive(Default, Clone, Copy)]
pub(in crate::v2) struct Fx(u64);

impl std::hash::Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u8(&mut self, n: u8) {
        self.write_u64(u64::from(n));
    }

    fn write_u16(&mut self, n: u16) {
        self.write_u64(u64::from(n));
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    fn write_i32(&mut self, n: i32) {
        self.write_u64(n as u64);
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_i64(&mut self, n: i64) {
        self.write_u64(n as u64);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

/// A `HashMap` hashed by [`Fx`]; for lookup memos only (never iterate one where order is observable).
pub(in crate::v2) type FxMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<Fx>>;

/// A `HashSet` hashed by [`Fx`]; for lookup memos only (never iterate one where order is observable).
pub(in crate::v2) type FxSet<K> = std::collections::HashSet<K, std::hash::BuildHasherDefault<Fx>>;

/// A wave-level lane bitmask value at guest width (`Ty::Mask`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExecMask(pub ValueId);

/// The effect token an effect is ordered after.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EffectId(pub ValueId);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlotId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Width {
    W32,
    W64,
}

impl Width {
    pub const fn lanes(self) -> u32 {
        match self {
            Self::W32 => 32,
            Self::W64 => 64,
        }
    }
    pub const fn from_lanes(lanes: u32) -> Option<Self> {
        match lanes {
            32 => Some(Self::W32),
            64 => Some(Self::W64),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scalar {
    Bool,
    U16,
    U32,
    U64,
    F16,
    F32,
    F64,
}

impl Scalar {
    pub const fn bits(self) -> u32 {
        match self {
            Self::Bool => 1,
            Self::U16 | Self::F16 => 16,
            Self::U32 | Self::F32 => 32,
            Self::U64 | Self::F64 => 64,
        }
    }
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::F32 | Self::F64)
    }
    pub const fn is_int(self) -> bool {
        matches!(self, Self::U16 | Self::U32 | Self::U64)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompType {
    Float,
    Uint,
    Sint,
    Unorm,
    Snorm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AccessRole {
    Read,
    Write,
    Atomic,
    Sample,
    Query,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageDim {
    D1,
    D2,
    D3,
    Cube,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageShape {
    pub dim: ImageDim,
    pub arrayed: bool,
    pub msaa: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DescKind {
    Buffer,
    TypedBuffer,
    Image(ImageShape),
    Sampler,
    Bvh,
}

/// View type (component type, access role) is part of the binding key, not of `Ty`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ty {
    Effect,
    Mask,
    S(Scalar),
    V(Scalar, u8),
    Desc(DescKind),
}

impl Ty {
    pub const BOOL: Ty = Ty::S(Scalar::Bool);
    pub const U16: Ty = Ty::S(Scalar::U16);
    pub const U32: Ty = Ty::S(Scalar::U32);
    pub const U64: Ty = Ty::S(Scalar::U64);
    pub const F16: Ty = Ty::S(Scalar::F16);
    pub const F32: Ty = Ty::S(Scalar::F32);
    pub const F64: Ty = Ty::S(Scalar::F64);
    pub const F16X2: Ty = Ty::V(Scalar::F16, 2);
    pub const U16X2: Ty = Ty::V(Scalar::U16, 2);

    pub fn bits(self) -> Option<u32> {
        match self {
            Ty::S(s) => Some(s.bits()),
            Ty::V(s, n) if n >= 2 && s != Scalar::Bool => Some(s.bits() * u32::from(n)),
            _ => None,
        }
    }
    pub fn dwords(self) -> Option<u8> {
        self.bits().map(|b| b.div_ceil(32) as u8)
    }
    pub fn is_data(self) -> bool {
        matches!(self, Ty::S(_)) || matches!(self, Ty::V(s, n) if n >= 2 && s != Scalar::Bool)
    }
    pub fn scalar(self) -> Option<Scalar> {
        match self {
            Ty::S(s) | Ty::V(s, _) => Some(s),
            _ => None,
        }
    }
    fn is_int(self) -> bool {
        self.is_data() && self.scalar().is_some_and(Scalar::is_int)
    }
    fn is_float(self) -> bool {
        self.is_data() && self.scalar().is_some_and(Scalar::is_float)
    }
}

/// Up to three operands, stored inline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Args {
    len: u8,
    ids: [ValueId; 3],
}

impl std::hash::Hash for Args {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        let [a, b, c] = self.ids.map(|v| u64::from(v.0));
        h.write_u64(a | b << 32);
        h.write_u64(c | u64::from(self.len) << 32);
    }
}

impl Args {
    pub fn new(ids: &[ValueId]) -> Self {
        assert!(ids.len() <= 3, "at most three inline operands");
        let mut out = Self {
            len: ids.len() as u8,
            ids: [ValueId(0); 3],
        };
        out.ids[..ids.len()].copy_from_slice(ids);
        out
    }
    pub fn as_slice(&self) -> &[ValueId] {
        &self.ids[..self.len as usize]
    }
    pub fn as_mut_slice(&mut self) -> &mut [ValueId] {
        &mut self.ids[..self.len as usize]
    }
}

/// Signature element component type, `D3D_REGISTER_COMPONENT_TYPE` 1 to 6.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IoComp {
    U32,
    I32,
    F32,
    U16,
    I16,
    F16,
}

impl IoComp {
    pub const fn from_d3d(comp: u8) -> Option<Self> {
        Some(match comp {
            1 => Self::U32,
            2 => Self::I32,
            3 => Self::F32,
            4 => Self::U16,
            5 => Self::I16,
            6 => Self::F16,
            _ => return None,
        })
    }

    pub const fn d3d(self) -> u8 {
        match self {
            Self::U32 => 1,
            Self::I32 => 2,
            Self::F32 => 3,
            Self::U16 => 4,
            Self::I16 => 5,
            Self::F16 => 6,
        }
    }

    /// 16-bit elements travel as packed halves of 32-bit channels.
    pub const fn half(self) -> bool {
        matches!(self, Self::U16 | Self::I16 | Self::F16)
    }

    pub const fn integer(self) -> bool {
        !matches!(self, Self::F32 | Self::F16)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IoSlot {
    /// Signature system-value kind; 0 is a generic varying.
    pub kind: u8,
    /// Signature register; `location` is this row, past every vertex row when per primitive.
    pub row: u32,
    pub location: u32,
    pub component: u8,
    pub comps: u8,
    /// `None` for a component type the signature leaves unknown.
    pub comp: Option<IoComp>,
    pub per_primitive: bool,
    pub interp: Option<Interp>,
    pub semantic: Option<(String, u32)>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Interface {
    pub inputs: Vec<IoSlot>,
    pub outputs: Vec<IoSlot>,
    pub primitive_outputs: Vec<IoSlot>,
    /// Mesh entry `(max_vertices, max_primitives, topology)`.
    pub mesh: Option<(u32, u32, u8)>,
    /// VS/MS `exp param<n>` and PS `attr<n>` locations, in the signature-row space of `inputs`/`outputs`.
    pub varyings: Vec<Varying>,
    /// Root-signature origin of every user-data dword the layout covers, by `index`.
    pub user_data: Vec<UserDataEntry>,
    /// The root slot of the title's persistent table, where the layout has one: 0 beside a table 1, or with 100 entries or more.
    /// Records interface: a table taken for persistent costs time, not correctness.
    pub persistent_table: Option<u8>,
    /// When a pixel program's depth tests run.
    pub db_shader_control: DbShaderControl,
}

/// User-data dword `index` is dword `dword` of root parameter `slot`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserDataEntry {
    pub index: u32,
    pub slot: u8,
    pub root: RootType,
    pub dword: u32,
}

impl Interface {
    /// Where user-data dword `index` comes from, if the layout covers it.
    pub fn user_data_at(&self, index: u32) -> Option<UserDataEntry> {
        self.user_data.iter().copied().find(|u| u.index == index)
    }

    /// Where hardware parameter `param` lives; `Ok(None)` is the dummy `param0` of a stage that lists none (never read).
    pub fn varying(&self, param: u8) -> Result<Option<Varying>, &'static str> {
        if self.varyings.is_empty() && param == 0 {
            return Ok(None);
        }
        let v = self.varyings.iter().find(|v| v.param == param);
        v.copied().map(Some).ok_or("a parameter the stage data does not map to a signature row")
    }

    /// The user-data dword holding table root `slot`.
    pub fn table_index(&self, slot: u8) -> Option<u32> {
        self.user_data
            .iter()
            .find(|u| u.slot == slot && u.root == RootType::Table && u.dword == 0)
            .map(|u| u.index)
    }
}

/// Where hardware parameter `param` (an export target or interpolated attribute) lives: a location, per vertex or per primitive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Varying {
    pub param: u8,
    pub location: u32,
    pub per_primitive: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Value {
    pub offset: usize,
    pub ty: Ty,
    pub op: Op,
    pub guard: Option<ExecMask>,
}

impl Value {
    #[inline]
    pub(in crate::v2) fn for_each_input(&self, mut visit: impl FnMut(ValueId)) {
        self.op.for_each_operand(&mut visit);
        if let Some(g) = self.guard {
            visit(g.0);
        }
    }
}

#[derive(Clone, Debug)]
pub struct Module {
    pub stage: HwStage,
    pub guest: Width,
    pub entry: BlockId,
    pub blocks: Vec<Block>,
    pub values: Vec<Value>,
    pub regions: Vec<StructuredNode>,
    pub workgroup_size: Option<[u32; 3]>,
    pub lds_bytes: u32,
    pub private_words: u32,
    pub code_consts: Option<CodeConsts>,
    pub interface: Interface,
}

/// The read-only code-image constant table `MemSpace::CodeConst` loads index into.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeConsts {
    pub base: u32,
    pub words: Box<[u32]>,
}

/// Every place a `ValueId` can be read. Rewrites go through this; no pass hand-walks variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UseSite {
    Operand(ValueId, u8),
    Guard(ValueId),
    BlockExec(BlockId),
    Condition(BlockId),
    EdgeExec(EdgeId),
    PhiArm(ValueId, EdgeId),
    DescArm(ValueId, EdgeId),
    ProvenanceIndex(ValueId),
    MemLanes(ValueId),
    MemGuard(ValueId),
}

#[derive(Debug, PartialEq, Eq)]
pub enum Invalid {
    Block(BlockId),
    Value(ValueId),
    Edge(EdgeId),
    Region(BlockId),
    Effect(ValueId),
    Definition(ValueId),
    Type(ValueId),
    Phi(ValueId),
    Unfilled(SlotId),
    Owner(SlotId),
    Args(ValueId),
    Width(ValueId),
    Dominance(ValueId, UseSite),
    Projection(ValueId),
}

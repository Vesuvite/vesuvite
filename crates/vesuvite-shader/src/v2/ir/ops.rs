use super::*;
use crate::ResourceType;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rounding {
    NearestEven,
    Zero,
    Positive,
    Negative,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NanPolicy {
    PreservePayload,
    Canonical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Scale {
    One,
    Two,
    Four,
    Half,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Precision {
    Half,
    PackedHalf,
    Single,
    Double,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FpMode {
    pub precision: Precision,
    pub rounding: Rounding,
    pub nan: NanPolicy,
    pub flush_input: bool,
    pub flush_output: bool,
    pub absolute: [bool; 3],
    pub negate: [bool; 3],
    pub negate_hi: [bool; 3],
    pub scale: Scale,
    pub clamp: bool,
    /// Only on `FpOp::{Mul, Mad, Fma}`.
    pub legacy: bool,
    pub ieee: bool,
    pub dx10_clamp: bool,
}

impl std::hash::Hash for FpMode {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        let Self {
            precision, rounding, nan, flush_input, flush_output, absolute, negate, negate_hi, scale, clamp, legacy, ieee, dx10_clamp,
        } = *self;
        let enums = precision as u64 | (rounding as u64) << 2 | (nan as u64) << 4 | (scale as u64) << 5;
        let flags = [flush_input, flush_output, clamp, legacy, ieee, dx10_clamp].into_iter().chain(absolute).chain(negate).chain(negate_hi);
        h.write_u64(flags.fold(enums, |bits, f| bits << 1 | u64::from(f)));
    }
}

impl FpMode {
    pub fn ty(self) -> Ty {
        match self.precision {
            Precision::Half => Ty::F16,
            Precision::PackedHalf => Ty::F16X2,
            Precision::Single => Ty::F32,
            Precision::Double => Ty::F64,
        }
    }
}

/// The sixteen GFX10 compare predicates; integer compares use the ordered subset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpOp {
    False,
    Lt,
    Eq,
    Le,
    Gt,
    Lg,
    Ge,
    Ordered,
    Unordered,
    Nge,
    Nlg,
    Ngt,
    Nle,
    Neq,
    Nlt,
    True,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntOp {
    Add,
    Sub,
    /// `a + b + carry`, carry a `Bool`.
    AddCarry,
    /// `a - b - borrow`, borrow a `Bool`.
    SubBorrow,
    /// Carry out of `a + b` (`Bool`).
    CarryOut,
    /// Borrow out of `a - b` (`Bool`).
    BorrowOut,
    /// Carry out of `a + b + carry` (`Bool`).
    CarryOutWith,
    /// Borrow out of `a - b - borrow` (`Bool`).
    BorrowOutWith,
    AddSat {
        signed: bool,
    },
    SubSat {
        signed: bool,
    },
    Mul,
    MulHi {
        signed: bool,
    },
    Mul24 {
        signed: bool,
    },
    MulHi24 {
        signed: bool,
    },
    Mad24 {
        signed: bool,
    },
    /// 32×32+64 → 64 (`v_mad_u64_u32`).
    Mad64 {
        signed: bool,
    },
    Min {
        signed: bool,
    },
    Max {
        signed: bool,
    },
    Min3 {
        signed: bool,
    },
    Max3 {
        signed: bool,
    },
    Med3 {
        signed: bool,
    },
    And,
    Or,
    Xor,
    Not,
    AndN2,
    OrN2,
    Nand,
    Nor,
    Xnor,
    Shl,
    Lshr,
    Ashr,
    Bfe {
        signed: bool,
    },
    Bfi,
    Bfm,
    BitReverse,
    PopCount,
    FindMsb {
        signed: bool,
    },
    FindLsb,
    AlignBit,
    AlignByte,
    Perm,
    Sad {
        bits: u8,
    },
    Lerp,
    SignExtend {
        from: u8,
    },
    Cmp {
        op: CmpOp,
        signed: bool,
    },
    /// Packed dot product of `elem_bits` lanes accumulated into 32 bits.
    Dot {
        elem_bits: u8,
        signed: bool,
        clamp: bool,
    },
}

/// Operand source of `v_fma_mix*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MixSrc {
    F32,
    Lo16,
    Hi16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MixDst {
    F32,
    Lo16,
    Hi16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MixSel {
    pub src: [MixSrc; 3],
    pub dst: MixDst,
    /// MODE FP16 input flush of the `Lo16`/`Hi16` sources; `FpMode::flush_input` governs the F32 ones.
    pub flush_half: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FpOp {
    Add,
    Sub,
    Mul,
    Fma,
    Mad,
    Min,
    Max,
    Min3,
    Max3,
    Med3,
    Rcp,
    RcpIflag,
    Rsq,
    Sqrt,
    Exp2,
    Log2,
    Sin,
    Cos,
    Floor,
    Ceil,
    Trunc,
    RoundEven,
    Fract,
    Ldexp,
    FrexpMant,
    /// Integer exponent (`U32`).
    FrexpExp,
    /// Class test against a mask operand (`Bool`).
    Class,
    Cmp(CmpOp),
    FmaMix(MixSel),
    CubeId,
    CubeSc,
    CubeTc,
    CubeMa,
    /// `flag` selects the VCC result (`Bool`) instead of the scaled value.
    DivScale {
        numerator: bool,
        flag: bool,
    },
    DivFmas,
    DivFixup,
    /// `flush_half` is the MODE FP16 input flush of the half sources; `FpMode::flush_input` governs the f32 accumulator.
    Dot2 {
        flush_half: bool,
    },
    TrigPreop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntRound {
    Trunc,
    Floor,
    Nearest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CvtOp {
    /// Float to float of another precision.
    Float,
    ToInt {
        signed: bool,
        round: IntRound,
    },
    FromInt {
        signed: bool,
    },
    /// `v_cvt_f32_ubyteN`.
    FromByte(u8),
    /// `v_cvt_off_f32_i4`.
    FromNibbleOffset,
    /// `(U32 binary16 bits in the low half) -> F32`, bitwise exact with NaN payloads kept: a memory format decode, never ALU.
    FromHalfBits,
    /// `(U32 integer a, |a| <= den) -> F32`: `a / den` correctly rounded, never `-0`: a memory format decode, never ALU. `den` is `2^m - 1`, `2 <= m <= 16`.
    FromNorm {
        den: u16,
        signed: bool,
    },
    PackRtz,
    PackNorm {
        signed: bool,
    },
    PackInt {
        signed: bool,
    },
    PackU8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MaskOp {
    And,
    Or,
    Xor,
    AndN2,
    OrN2,
    Not,
    Nand,
    Nor,
    Xnor,
    Wqm,
    Any,
    LaneBit,
    Count,
    FindLsb,
    Ballot,
    ToBits,
    FromBits,
    Half {
        high: bool,
    },
    Mbcnt {
        high: bool,
    },
    /// Lanes that exist on the guest wave (CS partial waves; PS incl. helpers).
    Launch,
    /// PS helper lanes (subset of `Launch`); empty outside PS.
    Helpers,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QuadPerm(pub [u8; 4]);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DppCtrl {
    Quad(QuadPerm),
    RowShl(u8),
    RowShr(u8),
    RowRor(u8),
    RowMirror,
    RowHalfMirror,
    RowShare(u8),
    RowXmask(u8),
    /// `dpp8`: lane `l` reads `(l & !7) + sel[l & 7]`; every lane valid.
    Lanes8([u8; 8]),
}

impl DppCtrl {
    /// The quad permutation of a control whose every source lane lies in the reader's own quad.
    pub fn quad_perm(self) -> Option<QuadPerm> {
        match self {
            DppCtrl::Quad(p) => Some(p),
            DppCtrl::RowXmask(n @ 0..=3) => Some(QuadPerm(std::array::from_fn(|q| q as u8 ^ n))),
            DppCtrl::Lanes8(sel) => {
                let lo: [u8; 4] = std::array::from_fn(|q| sel[q]);
                (lo.iter().all(|&s| s < 4) && (0..4).all(|q| sel[q + 4] == lo[q] + 4)).then_some(QuadPerm(lo))
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LaneOp {
    ReadFirst,
    /// `[value, lane]`.
    Read,
    /// `[value, lane, old]`.
    Write,
    /// `[src, old]`.
    Dpp {
        ctrl: DppCtrl,
        row_mask: u8,
        bank_mask: u8,
        bound_ctrl: bool,
        fetch_inactive: bool,
    },
    /// `ds_swizzle_b32` offset pattern.
    Swizzle(u16),
    /// `[src, sel_lo, sel_hi]`.
    Permlane16 {
        cross: bool,
        fetch_inactive: bool,
        bound_ctrl: bool,
    },
    /// `[lane_byte_address, value]` (`ds_bpermute_b32`).
    Bpermute,
    /// `[lane_byte_address, value]` (`ds_permute_b32`).
    Permute,
}

impl LaneOp {
    /// The quad permutation of a `ds_swizzle_b32` pattern whose every source lane lies in the reader's own quad.
    pub fn swizzle_quad_perm(pattern: u16) -> Option<QuadPerm> {
        if pattern & 0x8000 != 0 {
            return Some(QuadPerm(std::array::from_fn(|q| ((pattern >> (2 * q)) & 3) as u8)));
        }
        const ABOVE_QUAD: u16 = 0b11100;
        let (and, or, xor) = (pattern & 31, (pattern >> 5) & 31, (pattern >> 10) & 31);
        (and & ABOVE_QUAD == ABOVE_QUAD && or & ABOVE_QUAD == 0 && xor & ABOVE_QUAD == 0).then(|| {
            let (a, o, x) = ((and & 3) as u8, (or & 3) as u8, (xor & 3) as u8);
            QuadPerm(std::array::from_fn(|q| ((q as u8 & a) | o) ^ x))
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemSpace {
    Buffer,
    Global,
    Scalar,
    Lds,
    Gds,
    Image,
    Private,
    Flat,
    /// Read-only code-image constant table (`Module::code_consts`).
    CodeConst,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AtomicOp {
    Swap,
    CmpSwap,
    Add,
    Sub,
    SMin,
    UMin,
    SMax,
    UMax,
    And,
    Or,
    Xor,
    Inc,
    Dec,
    FAdd,
    FMin,
    FMax,
    FCmpSwap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LodMode {
    Implicit,
    Bias,
    Lod,
    Zero,
    Grad,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SampleKind {
    Plain,
    Compare,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageOp {
    Load {
        mip: bool,
    },
    Store {
        mip: bool,
    },
    Sample {
        kind: SampleKind,
        lod: LodMode,
        clamp: bool,
    },
    Gather4 {
        kind: SampleKind,
        lod: LodMode,
        clamp: bool,
    },
    GetResinfo,
    GetLod,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemOp {
    Load,
    Store,
    Atomic { op: AtomicOp, returns: bool },
    Image(ImageOp),
    Bvh,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MemFlags {
    pub glc: bool,
    pub slc: bool,
    pub dlc: bool,
    pub swizzled: bool,
    pub d16: bool,
    pub unorm: bool,
    pub a16: bool,
    pub tfe: bool,
    pub lwe: bool,
    /// An 8-bit access: one byte of a `U32` result or data, zero-extended on load.
    pub byte: bool,
    /// The access's descriptor is a table or heap entry whose index may differ per lane (`opt::waterfall` sets it); G decorates it `NonUniform`.
    pub non_uniform: bool,
    /// No declared range names the access's descriptor, so its resource type is a guess from how it is read.
    pub inferred_kind: bool,
    /// A scalar load the guest orders after no vector store (`lift_mem::unsynced`): a claim, not part of what it reads.
    pub unsynced: bool,
}

impl MemFlags {
    /// What tells one access from another; a merge of two may differ in the claims it then keeps by `weaken`.
    pub fn identity(self) -> Self {
        Self { unsynced: false, ..self }
    }

    /// Keeps only the claims `other`, merged into this access, makes too.
    pub fn weaken(&mut self, other: Self) {
        self.unsynced &= other.unsynced;
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Address {
    None,
    /// Buffer-relative (MUBUF/MTBUF/`s_buffer_load`).
    Offset {
        index: Option<ValueId>,
        offset: Option<ValueId>,
        soffset: Option<ValueId>,
        constant: i32,
    },
    /// Lowered raw SSBO slot (`Ty::U32`) and final strided/shifted byte offset (`Ty::U32`).
    BufferSlot {
        slot: ValueId,
        byte: ValueId,
    },
    /// Pointer-relative (global, flat, scratch, `s_load`).
    Pointer {
        address: ValueId,
        offset: Option<ValueId>,
        constant: i32,
    },
    Lds {
        address: ValueId,
        offsets: [u16; 2],
    },
    Image {
        coords: Vec<ValueId>,
        offset: Option<ValueId>,
        bias: Option<ValueId>,
        compare: Option<ValueId>,
        lod: Option<ValueId>,
        gradients: Vec<ValueId>,
    },
    /// The ray dwords; in `MemSpace::Global` led by descriptor dwords 0 and 1 (base in 256-byte units, box sort).
    Ray(Vec<ValueId>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OriginKey {
    Root { slot: u8 },
    Table { slot: u8 },
    Heap,
    ImmediateSampler([u32; 4]),
}

/// Binding identity (F232): Float/Uint views and read/write/atomic roles never merge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewKey {
    pub origin: OriginKey,
    pub kind: DescKind,
    pub comp: CompType,
    pub role: AccessRole,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemAccess {
    pub after: EffectId,
    pub op: MemOp,
    pub space: MemSpace,
    pub descriptor: Option<ValueId>,
    pub sampler: Option<ValueId>,
    pub address: Address,
    pub data: Args,
    pub result: Option<Ty>,
    pub format: Option<u8>,
    pub dmask: u8,
    pub flags: MemFlags,
    /// Lanes that perform the access (EXEC at the site).
    pub lanes: ExecMask,
    /// `Bool` that controls whether the access executes (F234).
    pub guard: Option<ValueId>,
    /// Set by C's `Bind`.
    pub view: Option<ViewKey>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BarrierScope {
    Workgroup,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExportTarget {
    Mrt(u8),
    Z,
    Null,
    Pos(u8),
    Param(u8),
    Prim,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExportFormat {
    Full32,
    Compressed16,
    Full32Abgr,
}

#[derive(Debug, Clone, PartialEq)]
pub enum IoOp {
    VertexFetch {
        row: u8,
        comps: u8,
    },
    Export {
        target: ExportTarget,
        format: ExportFormat,
        data: Vec<ValueId>,
        channels: u8,
        done: bool,
        valid_mask: bool,
        slot: Option<ValueId>,
    },
    Kill {
        condition: Option<ValueId>,
    },
    Demote,
    Barrier {
        scope: BarrierScope,
    },
    GsAllocReq {
        vertices: ValueId,
        primitives: ValueId,
    },
}

impl IoOp {
    pub fn result(&self) -> Option<Ty> {
        match *self {
            IoOp::VertexFetch { comps: 1, .. } => Some(Ty::U32),
            IoOp::VertexFetch { comps, .. } => Some(Ty::V(Scalar::U32, comps)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct IoAccess {
    pub after: EffectId,
    pub op: IoOp,
    pub lanes: ExecMask,
    pub guard: Option<ValueId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BaryKind {
    PerspSample,
    PerspCenter,
    PerspCentroid,
    PerspPullModel,
    LinearSample,
    LinearCenter,
    LinearCentroid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Interp {
    Bary(BaryKind),
    Flat,
    /// `v_interp_mov` parameter P0/P10/P20.
    Param(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Input {
    UserSgpr(u8),
    Attribute { attr: u8, chan: u8, interp: Interp },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SysValue {
    LocalId(u8),
    WorkgroupId(u8),
    GroupInfo,
    WaveInGroup,
    VertexId,
    InstanceId,
    PrimitiveId,
    FragCoord(u8),
    FrontFacing,
    SampleId,
    Coverage,
    Ancillary,
    Bary(BaryKind, u8),
    GsVertexOffset(u8),
    /// PS PRIM_MASK (M0 and the SGPR after the user data); only `v_interp_*` M0 may read it.
    PrimMask,
    /// Opaque `U64` program counter at `offset + 4`.
    Pc(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DescWord {
    /// Image T# dword 1..=4 (extent/level fields).
    Image(u8),
    /// Buffer V# base address dword 0 (lo) or 1 (hi).
    BufferAddress(u8),
    /// Buffer V# dword 2 (NUM_RECORDS / byte length).
    BufferRecords,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ResourceProvenance {
    Root {
        slot: u8,
        kind: ResourceType,
    },
    Table {
        slot: u8,
        index: ValueId,
        kind: ResourceType,
        bounds: TableBounds,
    },
    Heap {
        index: ValueId,
        kind: ResourceType,
    },
    /// A console immediate sampler: its four `SQ_IMG_SAMP_WORD` dwords are constants.
    ImmediateSampler([u32; 4]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TableBounds {
    /// The S0.8 header word before the table.
    Header,
    Static(u32),
    Unknown,
}

#[derive(Debug, Clone, PartialEq)]
pub enum DescriptorArm {
    Bound(ValueId),
    Pending(&'static str),
    Dead(DeadArm),
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeadArm {
    pub(in crate::v2) route: super::super::contracts::WaveModel,
}

impl DeadArm {
    pub(in crate::v2) const fn new(route: super::super::contracts::WaveModel) -> Self {
        Self { route }
    }

    pub fn route(&self) -> super::super::contracts::WaveModel {
        self.route
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    EntryEffect,
    EntryExec,
    Phi(Vec<(EdgeId, ValueId)>),
    DescriptorPhi(Vec<(EdgeId, DescriptorArm)>),
    Bits(u64),
    Input(Input),
    Select {
        condition: ValueId,
        yes: ValueId,
        no: ValueId,
    },
    Compose(Vec<ValueId>),
    Extract {
        value: ValueId,
        index: u8,
    },
    Bitcast(ValueId),
    Slot(SlotId),
    Int(IntOp, Args),
    Fp(FpOp, Args, FpMode),
    Cvt(CvtOp, Args, FpMode),
    Mask(MaskOp, Args),
    Lane(LaneOp, Args),
    Descriptor(ResourceProvenance),
    Mem(Box<MemAccess>),
    /// The whole typed result of a `Mem`/`Io` effect; channel `k` is `Extract`.
    Loaded(EffectId),
    Io(Box<IoAccess>),
    Sys(SysValue),
    /// Pure `U32` read of one descriptor dword.
    DescWord {
        desc: ValueId,
        word: DescWord,
    },
    /// A pure data value whose lift refused; it must be elided or discharged before emission.
    Refused(&'static str),
    /// A host-lowered operation whose target semantics are explicit in the IR.
    Host(HostOp),
}

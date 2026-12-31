use super::{Args, DescKind, EffectId, ImageDim, IntOp, LaneOp, MaskOp, MixSel, Scale, Ty, ValueId};
use vesuvite_gpu_abi::interface::host_block;
use vesuvite_gpu_abi::push_plan::Kind;
use vesuvite_gpu_abi::view_record::WORD_KEY;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HostScope {
    Device,
    Workgroup,
    Subgroup,
}

impl HostScope {
    pub const fn spirv(self) -> u32 {
        match self {
            Self::Device => 1,
            Self::Workgroup => 2,
            Self::Subgroup => 3,
        }
    }
}

pub const BARRIER_WORKGROUP_SEMANTICS: u32 = 0x108;
pub const BARRIER_DEVICE_FENCE_SEMANTICS: u32 = 0x848;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScratchStoreKind {
    MaskWords { mask: ValueId },
    LaneScalar { src: ValueId, lane: ValueId, dwords: u32 },
    FirstLane { src: ValueId, exec: ValueId, dwords: u32 },
    Lanes { src: ValueId, exec: ValueId, dwords: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScratchLoadKind {
    MaskWords { op: MaskOp, extra: Option<ValueId> },
    LaneScalar { dwords: u32 },
    FirstLane { dwords: u32 },
    Lanes { op: LaneOp, src: ValueId, index: ValueId, dwords: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoolOp {
    And,
    Or,
    Not,
}

/// `OpGroupNonUniformShuffle{,Up,Down,Xor}`: `lane` is the source lane, the delta, or the xor mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShuffleKind {
    Idx,
    Up,
    Down,
    Xor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HostTexel {
    Float,
    Uint,
    Sint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HandleKey {
    Image {
        dim: ImageDim,
        arrayed: bool,
        msaa: bool,
        depth: bool,
        texel: HostTexel,
        storage: bool,
    },
    TypedBuffer {
        texel: HostTexel,
        storage: bool,
    },
    Sampler,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostFpSite {
    pub flush_in: bool,
    pub flush_out: bool,
    pub scale: Scale,
    pub clamp: bool,
    pub dx10: bool,
    pub ieee: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HalfHelperOp {
    Add,
    Sub,
    Mul,
    Fma,
    Mad,
    Min,
    Max,
    Rcp,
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FpHelperKind {
    LegacyMul(HostFpSite),
    LegacyMad { site: HostFpSite, fused: bool },
    CubeId,
    CubeSc,
    CubeTc,
    CubeMa,
    Class32,
    Class16,
    FmaMix { sel: MixSel, site: HostFpSite },
    Rcp32,
    Rsq32,
    Sqrt32,
    Log2_32,
    Trig32 { cos: bool },
    /// Contractible host `Sin`/`Cos` of `x * 2pi` (f32 or f16); ACO folds the pair to the bare `v_sin`/`v_cos`.
    TrigTurns { cos: bool },
    H2F,
    HalfBitsToF32,
    /// [`Self::HalfBitsToF32`] by the card's own conversion, which the driver must not fold with the rounding before it; a NaN's payload may change.
    UnpackRounded,
    /// [`CvtOp::FromNorm`](super::CvtOp::FromNorm).
    NormToF32 { den: u16, signed: bool },
    F2H { rtz: bool },
    F64ToF32 { odd: bool },
    Half { op: HalfHelperOp, site: HostFpSite },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnlaunchedGate {
    Run,
    Launched(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FetchGate {
    pub exec: Option<ValueId>,
    pub unlaunched: UnlaunchedGate,
}

impl FetchGate {
    pub const RUN: Self = Self { exec: None, unlaunched: UnlaunchedGate::Run };
    pub const fn exec(mask: ValueId) -> Self {
        Self { exec: Some(mask), unlaunched: UnlaunchedGate::Run }
    }
    pub const fn launched(k: u64) -> Self {
        Self { exec: None, unlaunched: UnlaunchedGate::Launched(k) }
    }
}

/// A word of push data, by what it says. Where it lies, only the sealed push plan knows (`HostMemMeta::push_plan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PushKey {
    QuadMask,
    /// Word `dword` of the root parameter `slot`.
    Root { slot: u8, dword: u8 },
    /// Word `half` of what `kind` says of entry `entry` of the table at root `slot`. How far constants reach is no part of the name.
    Plan { slot: u8, entry: u16, kind: Kind, half: u8 },
}

impl PushKey {
    /// Whether the key names a word there can be: a check has none.
    pub const fn names_a_word(self) -> bool {
        match self {
            Self::QuadMask | Self::Root { .. } => true,
            Self::Plan { kind, half, .. } => half < kind.words(),
        }
    }
}

/// A field of the host block (`vesuvite_gpu_abi::interface::host_block`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HostField {
    Zeros,
    Sink,
    ViewHeap,
    RtCounts,
    FaultRing,
    FaultRingSize,
    Positions,
}

impl HostField {
    /// Its place in the block, in bytes.
    pub const fn at(self) -> u32 {
        match self {
            Self::Zeros => host_block::ZEROS,
            Self::Sink => host_block::SINK,
            Self::ViewHeap => host_block::VIEW_HEAP,
            Self::RtCounts => host_block::RT_COUNTS,
            Self::FaultRing => host_block::FAULT_RING,
            Self::FaultRingSize => host_block::FAULT_RING_SIZE,
            Self::Positions => host_block::POSITIONS,
        }
    }

    /// Every field is an address but the ring's size.
    pub const fn ty(self) -> Ty {
        match self {
            Self::FaultRingSize => Ty::U32,
            Self::Zeros | Self::Sink | Self::ViewHeap | Self::RtCounts | Self::FaultRing | Self::Positions => Ty::U64,
        }
    }
}

/// Words of a view's record a shader may read; those from here on are the host's.
pub const RECORD_WORDS_READ: u8 = WORD_KEY as u8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HostOp {
    SubgroupAny { exec: ValueId },
    SubgroupAnyBool { pred: ValueId },
    SubgroupBallot { pred: ValueId },
    Elect,
    BallotFindLsb { ballot: ValueId },
    BallotFindMsb { ballot: ValueId },
    SubgroupBroadcast { value: ValueId, lane: ValueId },
    SubgroupBroadcastFirst { value: ValueId },
    Shuffle { kind: ShuffleKind, value: ValueId, lane: ValueId },
    SubgroupLocalId,
    /// Zero in every lane, but a value of the lane to any compiler: the lane's number masked by bits only the push data knows are 0.
    LaneZero,
    BoolLogic { op: BoolOp, lhs: ValueId, rhs: Option<ValueId> },
    LaneExists { half: u8 },
    PairBallot { lo: ValueId, hi: ValueId },
    PairRead { lo: ValueId, hi: ValueId, lane: Option<ValueId>, exec: Option<ValueId> },
    ScratchStore { site: u32, slot: u32, kind: ScratchStoreKind },
    ScratchLoad { site: u32, slot: ValueId, kind: ScratchLoadKind },
    WorkgroupBarrier { after: EffectId, slot: Option<ValueId>, scope: HostScope, semantics: u32 },
    VoteClear,
    VotePublish { clear: ValueId, take_yes: ValueId, take_no: ValueId },
    VoteRead { clear: ValueId, publish: ValueId },
    SamplerHeapSlot { index: ValueId },
    BufferLen { slot: ValueId, ro: bool },
    BindHandle { slot: ValueId, key: HandleKey },
    /// `OpImageQuerySizeLod` of a sampled `BindHandle`: the extents at `level`, then the layer count when arrayed.
    ImageExtent { image: ValueId, level: ValueId },
    ImageLevels { image: ValueId },
    Ftz32 { value: ValueId, inline: bool, pos_zero: bool, nonneg: bool },
    FpSignMod { value: ValueId, abs: bool, neg: bool },
    Clamp01 { value: ValueId, dx10: bool, flush_subnorm: bool },
    FpHelper { kind: FpHelperKind, args: Args },
    Dot2Helper { site: HostFpSite, flush_half: bool, a: ValueId, b: ValueId, acc: ValueId },
    SubgroupIAdd { scan: bool, value: ValueId },
    SubgroupReduce { op: IntOp, value: ValueId },
    LeaderBroadcastStore { after: EffectId, slot: u32, value: ValueId },
    LeaderBroadcastLoad { after: EffectId, slot: u32 },
    LogicalIndex { half: u8 },
    GuestLaneId { half: u8 },
    LaneBit { mask: ValueId, half: u8 },
    LoopReport { after: EffectId, slot: u32, offset: u32 },
    LaneFetch { op: LaneOp, args: Args, gate: FetchGate },
    /// `bytes / max(stride, 1)`.
    RecordCount { bytes: ValueId, stride: ValueId },
    SlotDesc { slot: ValueId, kind: DescKind },
    /// Like the next three a pure read of what no one writes while a shader runs.
    PushWord { key: PushKey },
    HostBlockAddress { field: HostField },
    /// Word `word` of the record of literal entry `entry` in the table at root `slot`, read in memory.
    TableWord { slot: u8, entry: u16, word: u8 },
    /// Word `word` of record `index` counted from card address `base`; `index` is already inside the heap or its null place.
    HeapWord { base: ValueId, index: ValueId, word: u8 },
}

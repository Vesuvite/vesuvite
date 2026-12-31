//! Raw inputs only. The public compatibility adapter lives outside the compiler.
pub use super::certify::{
    BarrierTrace, CertifiedRoute, Convergence, DbShaderControl, DeadEdge, DepthMode, DepthPlan, DepthUndeclared, EntryFp32Mode, EntryModes, EntryScanner, Execution, Remap,
    RouteRequest, WavePlan, execution_model, scan_entry_modes,
};
use super::ir::{Invalid, Module, Width};
pub use super::schedule::{EmittedLayout, GuardShape};
pub use vesuvite_gpu_abi::{driver_floats::DriverFloats};
use crate::{HwStage, NativeProgram, ShaderError, gfx10};

mod identity;
mod provenance;
#[cfg(test)]
mod test_options;
pub use identity::*;
pub use provenance::*;

/// The parts of the compiler that can be left out of a release; part of every shader key through [`POLICY_REVISION`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Released {
    /// Mesh shaders take their proven thread form.
    pub threads: bool,
    /// The card's own minimum and maximum, and one clamp to `0..=1` that flushes, under `NvObservation`.
    pub exact_minmax: bool,
    /// A group barrier orders device memory only where accesses on its two sides may meet there.
    pub narrow_barriers: bool,
    /// A writable view is `Coherent` only where one invocation may read behind a barrier what another wrote before it.
    pub plain_views: bool,
    /// The console's skip branches stay over blocks that are worth one (`opt/fold/skip_cost.rs`).
    pub keep_skips: bool,
}
pub const RELEASED: Released = Released { threads: false, exact_minmax: true, narrow_barriers: true, plain_views: true, keep_skips: true };
/// Reviewed policy of what v2 emits, bumped to change emitted semantics under one identity, above the switches of [`RELEASED`].
///
/// Policy 15, over 13:
/// - group barriers order device memory only where accesses meet (`narrow_barriers`);
/// - views are `Coherent` only where such a read exists (`plain_views`);
/// - pixel and compute shaders keep the console's skip branches over much arithmetic (`keep_skips`);
/// - mesh shaders keep per lane what NVIDIA's compiler would lose behind a lane-group loop (no switch here: `V2Options::pass_values`).
pub const POLICY_REVISION: u32 = 15 << 5
    | (RELEASED.keep_skips as u32) << 4
    | (RELEASED.plain_views as u32) << 3
    | (RELEASED.narrow_barriers as u32) << 2
    | (RELEASED.exact_minmax as u32) << 1
    | RELEASED.threads as u32;
/// `CacheIdentity::header` layout version.
pub const HEADER_SCHEMA: u8 = 16;
/// D3: the dword an out-of-view set-0 SSBO load reads at; the host caps set-0 ranges to `4 * D3_OOB_SENTINEL_DWORD` bytes.
pub const D3_OOB_SENTINEL_DWORD: u32 = 0x3FFF_FFF8;
/// D3: each window has its own bounded base, including the second half of a dwordx16 load.
pub const D3_WINDOW_WORDS: u32 = 8;
pub const D3_MAX_LOAD_WORDS: u32 = 2 * D3_WINDOW_WORDS;
const _: () = assert!((D3_OOB_SENTINEL_DWORD as u64 + D3_WINDOW_WORDS as u64) * 4 <= 1 << 32);
/// F264 header word before each list table: tag in the high half, entry count in the low half.
pub const TABLE_HEADER_TAG: u32 = 0xB7A0_0000;
pub const TABLE_HEADER_TAG_MASK: u32 = 0xFFFF_0000;
pub const TABLE_HEADER_LEN_MASK: u32 = 0x0000_FFFF;
pub const TABLE_LEN_MASK: u32 = TABLE_HEADER_LEN_MASK;
/// Root of the reserved empty table at word 0.
pub const TABLE_EMPTY_ROOT: u32 = 1 << 5;
/// Root user-data key of the pixel quad-coverage mask; equals `crate::emit::USER_QUAD_MASK`.
pub const HOST_QUAD_MASK: u32 = 0x109;
/// The limit that selects each stage's own cap; equals `crate::emit::DEFAULT_LOOP_LIMIT`.
pub const DEFAULT_LOOP_LIMIT: u32 = 1 << 20;
/// Loop-report ring geometry; equal `crate::emit::LOOP_REPORT_ENTRIES` and its entry mark.
pub const LOOP_REPORT_ENTRIES: u32 = 1 << 16;
pub const LOOP_REPORT_MARK: u32 = 0x4c4f_4f50;
const _: () = assert!(vesuvite_gpu_abi::pick_report::AT == LOOP_REPORT_ENTRIES * 4);
/// Reason bits of a capped loop body's report word; equals `LoopReportReason::LoopBody << LOOP_REPORT_REASON_SHIFT`.
pub const LOOP_REPORT_LOOP_BODY: u32 = 1 << 28;

/// The report entry a capped loop at `offset` writes: ring index and its four words.
pub const fn loop_report_entry(hash: u64, offset: u32) -> (u32, [u32; 4]) {
    let (hi, lo) = ((hash >> 32) as u32, hash as u32);
    let word = LOOP_REPORT_LOOP_BODY | (offset & (LOOP_REPORT_LOOP_BODY - 1));
    let entry = (lo ^ word.wrapping_mul(0x9e37_79b1)) & (LOOP_REPORT_ENTRIES - 1);
    (entry, [hi, lo, word, hi ^ lo ^ word ^ LOOP_REPORT_MARK])
}

/// How v2 bounds loops whose trip count it cannot prove; `limit == 0` emits no caps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LoopPolicy {
    pub limit: u32,
    /// Set-0 storage-buffer slot a cap that stops its loop reports to; `None` emits no report.
    pub report_slot: Option<u32>,
}

impl LoopPolicy {
    pub const DEFAULT: Self = Self {
        limit: DEFAULT_LOOP_LIMIT,
        report_slot: None,
    };

    /// The cap of one loop in `stage`; 0 when caps are off.
    pub const fn stage_limit(self, stage: HwStage) -> u32 {
        match (self.limit, stage) {
            (DEFAULT_LOOP_LIMIT, HwStage::Ps) => 1 << 7,
            (DEFAULT_LOOP_LIMIT, HwStage::Cs) => 1 << 12,
            (DEFAULT_LOOP_LIMIT, _) => 1 << 8,
            (n, _) => n,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CompilerProvenance {
    #[default]
    V2,
}

impl CompilerProvenance {
    pub const fn tag(self) -> u8 {
        match self {
            Self::V2 => 2,
        }
    }
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            2 => Some(Self::V2),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WaveModel {
    WidthIndependent,
    Native(Width),
    IndependentHalves,
    LanePairs,
    SplitExchange,
    /// A pixel Wave64 guest on one 32-lane host subgroup: guest lane `i < 32` is host lane `i`, lanes `32..63` never launch.
    LowHalfLaunched,
    /// A Wave64 compute or mesh guest whose module needs no other lane: host invocation `i` of the group is guest thread `i`, alone.
    Threads,
}

/// Effective permissions after feature enablement and driver certification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SpirvProfile(u8);

impl SpirvProfile {
    pub const SLOTS: usize = 64;
    pub const fn new(
        maximal: bool,
        heap: bool,
        quad: bool,
        half: bool,
        ftz: bool,
        preserve: bool,
    ) -> Self {
        Self(
            (maximal as u8)
                | ((heap as u8) << 1)
                | (((maximal && quad) as u8) << 2)
                | ((half as u8) << 3)
                | ((ftz as u8) << 4)
                | ((preserve as u8) << 5),
        )
    }
    /// The canonical profile with these bits, if any.
    pub const fn from_bits(bits: u8) -> Option<Self> {
        if bits as usize >= Self::SLOTS || (bits & 4 != 0 && bits & 1 == 0) {
            None
        } else {
            Some(Self(bits))
        }
    }
    pub const fn bits(self) -> u8 {
        self.0
    }
    pub const fn slot(self) -> usize {
        self.0 as usize
    }
    pub const fn maximal_reconvergence(self) -> bool {
        self.0 & 1 != 0
    }
    pub const fn heap_image_dims(self) -> bool {
        self.0 & 2 != 0
    }
    pub const fn quad_control(self) -> bool {
        self.0 & 4 != 0
    }
    pub const fn native_half(self) -> bool {
        self.0 & 8 != 0
    }
    pub const fn ftz32(self) -> bool {
        self.0 & 16 != 0
    }
    pub const fn preserve32(self) -> bool {
        self.0 & 32 != 0
    }
}

/// Validation target environment; extend only with a reviewed policy bump.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TargetEnv {
    #[default]
    Vulkan13,
}

impl TargetEnv {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vulkan13 => "vulkan1.3",
        }
    }
    pub const fn tag(self) -> u8 {
        match self {
            Self::Vulkan13 => 13,
        }
    }
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            13 => Some(Self::Vulkan13),
            _ => None,
        }
    }
}

/// Device compute and mesh limits a split guest wave relies on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ComputeLimits {
    /// `computeFullSubgroups` is enabled, so compute pipelines honour `REQUIRE_FULL_SUBGROUPS` (`identity::full_subgroups`).
    pub full_subgroups: bool,
    /// The device's `maxComputeSharedMemorySize`.
    pub shared_bytes: u32,
    /// The device's `maxComputeWorkGroupSize[0]`.
    pub max_compute_wg_x: u32,
    /// The device's `maxComputeWorkGroupInvocations`.
    pub max_compute_invocations: u32,
    /// Mesh pipelines honour `REQUIRE_FULL_SUBGROUPS` (`computeFullSubgroups` + `MESH_EXT` in `requiredSubgroupSizeStages`).
    pub mesh_full_subgroups: bool,
    /// The device's `maxMeshSharedMemorySize`.
    pub mesh_shared_bytes: u32,
    /// The device's `maxMeshWorkGroupSize[0]`.
    pub max_mesh_wg_x: u32,
    /// The device's `maxMeshWorkGroupInvocations`.
    pub max_mesh_invocations: u32,
}

impl ComputeLimits {
    /// Vulkan core's guaranteed `maxComputeSharedMemorySize`.
    pub const CORE_SHARED_BYTES: u32 = 16 * 1024;
    /// Vulkan core's guaranteed minimum `maxComputeWorkGroupSize[0]` and `maxMeshWorkGroupSize[0]`.
    pub const CORE_WG_X: u32 = 128;
    /// Vulkan core's guaranteed minimum `maxComputeWorkGroupInvocations` and `maxMeshWorkGroupInvocations`.
    pub const CORE_INVOCATIONS: u32 = 128;
    /// A device whose facts are unknown: no full subgroups, conservative Vulkan 1.3 minimums only.
    pub const UNKNOWN: Self = Self {
        full_subgroups: false,
        shared_bytes: Self::CORE_SHARED_BYTES,
        max_compute_wg_x: Self::CORE_WG_X,
        max_compute_invocations: Self::CORE_INVOCATIONS,
        mesh_full_subgroups: false,
        mesh_shared_bytes: Self::CORE_SHARED_BYTES,
        max_mesh_wg_x: Self::CORE_WG_X,
        max_mesh_invocations: Self::CORE_INVOCATIONS,
    };

    const fn at_least(value: u32, floor: u32) -> u32 {
        if value > floor { value } else { floor }
    }

    /// Compute-only facts with conservative Vulkan 1.3 minimums for workgroup and mesh limits.
    pub const fn device(full_subgroups: bool, shared_bytes: u32) -> Self {
        Self::stage_limits(full_subgroups, shared_bytes, 0, 0, false, 0, 0, 0)
    }

    /// Full stage-specific compute and mesh limits, floored at Vulkan 1.3 conservative minimums.
    #[allow(clippy::too_many_arguments)]
    pub const fn stage_limits(
        full_subgroups: bool,
        shared_bytes: u32,
        max_compute_wg_x: u32,
        max_compute_invocations: u32,
        mesh_full_subgroups: bool,
        mesh_shared_bytes: u32,
        max_mesh_wg_x: u32,
        max_mesh_invocations: u32,
    ) -> Self {
        Self {
            full_subgroups,
            shared_bytes: Self::at_least(shared_bytes, Self::CORE_SHARED_BYTES),
            max_compute_wg_x: Self::at_least(max_compute_wg_x, Self::CORE_WG_X),
            max_compute_invocations: Self::at_least(max_compute_invocations, Self::CORE_INVOCATIONS),
            mesh_full_subgroups,
            mesh_shared_bytes: Self::at_least(mesh_shared_bytes, Self::CORE_SHARED_BYTES),
            max_mesh_wg_x: Self::at_least(max_mesh_wg_x, Self::CORE_WG_X),
            max_mesh_invocations: Self::at_least(max_mesh_invocations, Self::CORE_INVOCATIONS),
        }
    }

    pub const fn stage_full_subgroups(self, stage: HwStage) -> bool {
        match stage {
            HwStage::Cs => self.full_subgroups,
            HwStage::Ms => self.mesh_full_subgroups,
            _ => false,
        }
    }

    pub const fn stage_shared_bytes(self, stage: HwStage) -> u32 {
        match stage {
            HwStage::Cs => self.shared_bytes,
            HwStage::Ms => self.mesh_shared_bytes,
            _ => 0,
        }
    }

    pub const fn stage_max_wg_x(self, stage: HwStage) -> u32 {
        match stage {
            HwStage::Cs => self.max_compute_wg_x,
            HwStage::Ms => self.max_mesh_wg_x,
            _ => 0,
        }
    }

    pub const fn stage_max_invocations(self, stage: HwStage) -> u32 {
        match stage {
            HwStage::Cs => self.max_compute_invocations,
            HwStage::Ms => self.max_mesh_invocations,
            _ => 0,
        }
    }
}

impl Default for ComputeLimits {
    fn default() -> Self {
        Self::UNKNOWN
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TargetCaps {
    pub default_width: Width,
    pub pin32_stages: u32,
    pub pin64_stages: u32,
    pub profile: SpirvProfile,
    pub subgroup_uniform_cf: bool,
    pub compute_derivative_group_quads: bool,
    pub compute_derivative_group_linear: bool,
    pub target_env: TargetEnv,
    pub compute: ComputeLimits,
    pub zero_init_workgroup_memory: bool,
    pub host_isa_rdna2_aco: bool,
    pub float_controls_32_only: bool,
    /// Shared memory may be declared with an explicit layout.
    pub shared_layout: bool,
}

/// How f32 denormal and NaN behaviour is emitted; part of the translation identity, never a `SpirvProfile` bit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FloatContract {
    #[default]
    Exact,
    NvObservation,
}

impl FloatContract {
    pub const fn tag(self) -> u8 {
        match self {
            Self::Exact => 0,
            Self::NvObservation => 1,
        }
    }
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Exact),
            1 => Some(Self::NvObservation),
            _ => None,
        }
    }
}

/// Whether values a 32-lane group of a mesh shader shares are kept per lane where NVIDIA's compiler loses them (`post::pass_values`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PassValues {
    #[default]
    PerLane,
    /// As they are, to try a repaired driver.
    Joined,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct V2Options {
    pub target: TargetCaps,
    pub disable_opt: bool,
    pub quad_mask: bool,
    pub pair_lanes: bool,
    pub dual_src_blend: bool,
    pub loops: LoopPolicy,
    pub float: FloatContract,
    /// What the device's own compiler was seen to do with float operations SPIR-V leaves open.
    pub driver_floats: DriverFloats,
    /// D3: set-0 SSBO loads rely on `robustBufferAccess2` + `nullDescriptor` instead of per-dword guards.
    pub robust_ssbo_loads: bool,
    /// Upper word of a card address whose lower word is a title address: 0 where both are the same.
    pub k_high: u32,
    /// Count picks behind the title's view pool beside the loop reports (`vesuvite_gpu_abi::pick_report`).
    pub check_picks: bool,
    pub pass_values: PassValues,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Phase {
    Decode,
    Structure,
    Lift,
    Optimize,
    Bind,
    Wave,
    Emit,
    Validate,
}

#[derive(Debug)]
pub struct Refusal {
    pub phase: Phase,
    pub pass: Option<&'static str>,
    pub offset: Option<usize>,
    pub obligation: &'static str,
}

#[derive(Debug)]
pub enum V2Error {
    Input(ShaderError),
    Invalid(Invalid),
    PassInvalid {
        phase: Phase,
        pass: &'static str,
        round: u16,
        error: Invalid,
    },
    Refused(Refusal),
    /// The validator's message, kept only in diagnostics builds.
    #[cfg(feature = "diagnostics")]
    Validation(String),
}

impl V2Error {
    pub(in crate::v2) fn with_pass(mut self, pass: &'static str) -> Self {
        if let Self::Refused(r) = &mut self && r.pass.is_none() {
            r.pass = Some(pass);
        }
        self
    }
}

impl From<ShaderError> for V2Error {
    fn from(err: ShaderError) -> Self {
        Self::Input(err)
    }
}

impl From<Invalid> for V2Error {
    fn from(err: Invalid) -> Self {
        Self::Invalid(err)
    }
}

pub(super) fn refuse(phase: Phase, obligation: &'static str) -> V2Error {
    V2Error::Refused(Refusal {
        phase,
        pass: None,
        offset: None,
        obligation,
    })
}

#[allow(dead_code, reason = "Wave B1 seam helper")]
pub(in crate::v2) fn refuse_in_pass(
    phase: Phase,
    pass: &'static str,
    obligation: &'static str,
) -> V2Error {
    V2Error::Refused(Refusal {
        phase,
        pass: Some(pass),
        offset: None,
        obligation,
    })
}

pub struct LiftInput<'a> {
    pub container: &'a [u8],
    pub native: &'a NativeProgram,
    pub instructions: &'a [gfx10::Instruction],
    pub options: &'a V2Options,
}

pub trait LiftStage {
    type Input;
    type Output;
    fn lift(&self, raw: &LiftInput<'_>, input: Self::Input) -> Result<Self::Output, V2Error>;
}

pub trait IrPass {
    fn run(&self, module: &mut Module) -> Result<(), V2Error>;
}

pub trait WaveLowering {
    fn lower(&self, module: Module, options: V2Options) -> Result<CertifiedRoute, V2Error>;
}

pub trait SpirvEmitter {
    fn encode(&self, plan: &WavePlan) -> Result<Encoded, V2Error>;
}

use std::collections::BTreeMap;

use ash::vk;
use vesuvite_shader::{gfx10::Operand, native::ExportPatch};

pub const LANE_RECORD_BYTES: u32 = 256;
pub const HEADER_OFFSET: u32 = 0;
pub const CASE_TAG_OFFSET: u32 = HEADER_OFFSET;
pub const LOCAL_ID_OFFSET: u32 = 4;
pub const COMPLETION_OFFSET: u32 = 8;
pub const POISON_OFFSET: u32 = 12;
pub const VGPR_OFFSET: u32 = 16;
pub const SGPR_OFFSET: u32 = 80;
pub const FLAGS_OFFSET: u32 = 144;
pub const SCC_OFFSET: u32 = FLAGS_OFFSET;
pub const VCC_LO_OFFSET: u32 = 148;
pub const VCC_HI_OFFSET: u32 = 152;
pub const EXEC_LO_OFFSET: u32 = 156;
pub const EXEC_HI_OFFSET: u32 = 160;
pub const TAGS_OFFSET: u32 = 164;
pub const EXTRA_OFFSET: u32 = 180;
pub const GUARD_OFFSET: u32 = 240;
pub const COMPLETION_SENTINEL: u32 = 0xc001_cafe;
pub const POISON_SENTINEL: u32 = 0xdead_beef;

pub const TABLE_ENTRY_BASE: u32 = 32;
pub const VK_TABLE_USER_WORD: u32 = 1024;
pub const LIVE_HEAP_SLOT: u32 = 1;
pub const TITLE_NULL_SLOT: u32 = 5;
pub const HEAP_NULL_SLOT: u32 = 8;
pub const RAW_FLOAT_MODE: u8 = 0xc0;
pub const RAW_DX10_CLAMP: bool = true;
pub const RAW_IEEE_MODE: bool = false;
pub const SAMPLER_LINEAR_POINT_CLAMP: [u32; 4] = [0x0000_0092, 0x0020_0000, 0x0450_0000, 0];
pub const SAMPLER_POINT_POINT_CLAMP: [u32; 4] = [0x0000_0092, 0x0020_0000, 0x0400_0000, 0];

macro_rules! census_encodings {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum CensusEncoding {
            $($variant),+
        }

        impl CensusEncoding {
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $name),+
                }
            }

            pub fn parse(value: &str) -> Option<Self> {
                match value {
                    $($name => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }
    };
}

// Declaration order defines the stable cell ordering.
census_encodings! {
    Ds => "DS",
    Exp => "EXP",
    Flat => "FLAT",
    Mimg => "MIMG",
    Mtbuf => "MTBUF",
    Mubuf => "MUBUF",
    Smem => "SMEM",
    Sop1 => "SOP1",
    Sop2 => "SOP2",
    Sopc => "SOPC",
    Sopk => "SOPK",
    Sopp => "SOPP",
    Vintrp => "VINTRP",
    Vop1 => "VOP1",
    Vop2 => "VOP2",
    Vop3 => "VOP3",
    Vop3p => "VOP3P",
    Vopc => "VOPC",
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CellId(pub u16);

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CellKey {
    pub encoding: CensusEncoding,
    pub name: String,
    pub modifiers: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Wave {
    W32,
    W64,
}

impl Wave {
    pub const fn lanes(self) -> u32 {
        match self {
            Self::W32 => 32,
            Self::W64 => 64,
        }
    }

    pub const fn full_mask(self) -> u64 {
        match self {
            Self::W32 => u32::MAX as u64,
            Self::W64 => u64::MAX,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HwStage {
    Cs,
    Vs,
    Ms,
    Ps,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Exclusion {
    HeaderVnop,
    Bvh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Route {
    Compute,
    Graphics(HwStage),
    Excluded(Exclusion),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestEntry {
    pub id: CellId,
    pub key: CellKey,
    pub route: Route,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Witness {
    pub key: CellKey,
    pub opcode: u16,
    pub words: Vec<u32>,
    pub stage: HwStage,
    pub wave: Wave,
    pub hash: u64,
    pub offset: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Representative {
    pub witness_hash: u64,
    pub witness_pc: usize,
    pub opcode: u16,
    // Operand variants retain register classes, inline constants and literal bits.
    pub sources: Vec<Operand>,
    pub destinations: Vec<Operand>,
    pub modifier_values: BTreeMap<String, u32>,
    pub generated_words_digest: [u8; 32],
}

#[derive(Debug, Clone, Default)]
pub struct Census {
    pub programs: usize,
    pub instructions: usize,
    pub prefetch_count: usize,
    pub prefetch_at_0x18: usize,
    pub prefetch_at_0x1c: usize,
    pub witnesses: BTreeMap<CellKey, Witness>,
    pub stage_bits: BTreeMap<CellKey, u8>,
    pub encoding_counts: BTreeMap<CensusEncoding, usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Target {
    RawGfx1036,
    Radv64,
    Radv32,
    Rtx4090_32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VariantId {
    Baseline,
    Directed,
    GraphicsStage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CaseId {
    pub cell: CellId,
    pub guest: Wave,
    pub variant: VariantId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExecutionKey {
    pub cell: CellId,
    pub guest: Wave,
    pub variant: VariantId,
    pub target: Target,
}

impl ExecutionKey {
    pub fn case_id(self) -> CaseId {
        CaseId {
            cell: self.cell,
            guest: self.guest,
            variant: self.variant,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FieldId(pub String);

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObservationKey {
    pub execution: ExecutionKey,
    pub field: FieldId,
    pub lane: u16,
    pub component: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PrecisionRule {
    ExactBits,
    TranscendentalRcpRsq1Ulp,
    TranscendentalLogExp2Ulp,
    TranscendentalSinCos3Ulp,
    FilteredLinearMimg3Ulp,
}

impl PrecisionRule {
    pub fn for_transcendental(name: &str) -> Self {
        match name {
            // Live gfx1036 silicon uses <=1 ULP ROM approximations for rcp_iflag/sqrt (1/1.25->0x3f4ccccd RNE, 1/0.75->0x3faaaaaa RTZ; sqrt(1.5)->0x3f9cc470 RTZ, sqrt(1.25)->0x3f8f1bbd RNE).
            "v_rcp_f16" | "v_rcp_f32" | "v_rcp_iflag_f32" | "v_rsq_f16" | "v_rsq_f32" | "v_sqrt_f32" => {
                Self::TranscendentalRcpRsq1Ulp
            }
            "v_log_f16" | "v_log_f32" | "v_exp_f16" | "v_exp_f32" => Self::TranscendentalLogExp2Ulp,
            "v_sin_f16" | "v_sin_f32" | "v_cos_f16" | "v_cos_f32" => Self::TranscendentalSinCos3Ulp,
            _ => Self::ExactBits,
        }
    }
}

pub fn raw_isa_unsupported_on_gfx1036(key: &CellKey) -> Option<&'static str> {
    removed_on_gfx1036(key.encoding, &key.name)
}

pub fn removed_on_gfx1036(encoding: CensusEncoding, name: &str) -> Option<&'static str> {
    match (encoding, name) {
        (CensusEncoding::Vop2, "v_mac_f32") => {
            Some("v_mac_f32 (VOP2 0x1f) removed in RDNA2/gfx1036")
        }
        (CensusEncoding::Vop3, "v_mac_f32") => {
            Some("v_mac_f32 (VOP3 0x11f) removed in RDNA2/gfx1036")
        }
        (CensusEncoding::Vop2, "v_madak_f32") => {
            Some("v_madak_f32 (VOP2 0x21) removed in RDNA2/gfx1036")
        }
        (CensusEncoding::Vop2, "v_madmk_f32") => {
            Some("v_madmk_f32 (VOP2 0x20) removed in RDNA2/gfx1036")
        }
        (CensusEncoding::Vop3, "v_mad_f32") => {
            Some("v_mad_f32 (VOP3 0x141) removed in RDNA2/gfx1036")
        }
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ValueKind {
    Bits32,
    Bits64,
    Float32,
    Float16Lo,
    Float16Hi,
    Float16Pair,
    Float64,
    Mask32,
    Mask64,
    RelocatedAddr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Observation {
    pub id: String,
    pub region: RegionName,
    pub byte_offset: u32,
    pub lane: u16,
    pub component: u8,
    pub kind: ValueKind,
    pub precision: PrecisionRule,
    pub mask: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Pending,
    PinnedExcluded(Exclusion),
    RawIsaUnsupported(String),
    Executed,
    Compared,
    DispatchedReadbackFailed(String),
    Mismatch(String),
    TranslationRefused(String),
    GpuFault(String),
    FpEnvironmentMismatch(String),
    Unhandled(String),
    UnexpectedSkip(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BufferId(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ImageId(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SamplerId(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ByteOffset(pub u64);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GuestTableVa32(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HeapEntry(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HeapSlot(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RootSlot(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RegionName {
    Output,
    MutableBuffer(BufferId),
    MutableImage(ImageId),
    ColorTarget,
    DepthTarget,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferUsage {
    OutputUav,
    InputCbv,
    StorageReadOnly,
    StorageReadWrite,
    TypedReadOnly,
    TypedReadWrite,
    DirectGlobal,
    DirectSmem,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferSpec {
    pub id: BufferId,
    pub name: String,
    pub usage: BufferUsage,
    pub stride: u32,
    pub num_records: u32,
    pub format: u32,
    pub oob_select: u8,
    pub init_bytes: Vec<u8>,
    pub guard_tail_bytes: u32,
    pub readback: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageShape {
    Dim1D,
    Dim2D,
    Dim3D,
    Cube,
    Dim1DArray,
    Dim2DArray,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    R32Uint,
    R32Sfloat,
    D32Sfloat,
    R64Uint,
    Rgba32Sfloat,
    Rgba16Sfloat,
    Rgba32Uint,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageSpec {
    pub id: ImageId,
    pub name: String,
    pub shape: ImageShape,
    pub format: ImageFormat,
    pub width: u32,
    pub height: u32,
    pub depth_or_layers: u32,
    pub mips: u32,
    pub storage: bool,
    pub canonical_texels: Vec<u8>,
    pub readback: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SamplerSpec {
    pub id: SamplerId,
    pub words: [u32; 4],
    pub is_ps: bool,
    pub linear_filter: bool,
    pub compare: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RootArg {
    Constants {
        slot: RootSlot,
        words: Vec<u32>,
    },
    BufferBda {
        slot: RootSlot,
        buffer: BufferId,
        kind: u32,
    },
    GuestTable {
        slot: RootSlot,
        base_entry: HeapEntry,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeapTarget {
    Buffer(BufferId),
    Image(ImageId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeapTableBinding {
    pub entry: HeapEntry,
    pub slot: HeapSlot,
    pub target: HeapTarget,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessGranularity {
    AllOrNothing(u32),
    Formatted {
        opcode_dwords: u32,
        payload_bytes: u32,
    },
    PerDword(u32),
    SmemPerDword(u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferAccessCheck {
    pub buffer: BufferId,
    pub soffset: u64,
    pub inst_offset: i32,
    pub stride: u32,
    pub num_records: u32,
    pub oob_select: u8,
    pub swizzle_enable: bool,
    pub add_tid_enable: bool,
    pub granularity: AccessGranularity,
    pub lane_indices: Vec<u32>,
    pub lane_voffsets: Vec<i32>,
    pub active_mask: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectAccessCheck {
    pub buffer: BufferId,
    pub base_offset: u64,
    pub signed_offset: i64,
    pub width_bytes: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResourcePlan {
    pub root_args: Vec<RootArg>,
    pub buffers: Vec<BufferSpec>,
    pub images: Vec<ImageSpec>,
    pub samplers: Vec<SamplerSpec>,
    pub table_bindings: Vec<HeapTableBinding>,
    pub buffer_checks: Vec<BufferAccessCheck>,
    pub direct_checks: Vec<DirectAccessCheck>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Launch {
    pub guest_wave: Wave,
    pub threads: [u32; 3],
    pub groups: [u32; 3],
    pub vgpr_count: u16,
    pub sgpr_count: u16,
    pub lds_bytes: u32,
    pub user_sgpr_count: u8,
    pub float_mode: u8,
    pub dx10_clamp: bool,
    pub ieee_mode: bool,
}

#[derive(Debug, Clone)]
pub struct Case {
    pub id: CaseId,
    pub key: CellKey,
    pub code: Vec<u32>,
    pub target_pc: usize,
    pub container: Vec<u8>,
    pub launch: Launch,
    pub resources: ResourcePlan,
    pub observations: Vec<Observation>,
    pub representative: Representative,
    pub coverage_kind: String,
}

#[derive(Debug, Clone)]
pub struct GraphicsStageSpec {
    pub stage: HwStage,
    pub container: Vec<u8>,
    pub code: Vec<u32>,
    pub target_pc: usize,
    pub expected_export_patches: Vec<ExportPatch>,
}

#[derive(Debug, Clone)]
pub enum CompanionShader {
    Container { stage: HwStage, container: Vec<u8> },
    Spirv { stage: HwStage, words: Vec<u32> },
}

#[derive(Debug, Clone, Default)]
pub struct VertexInput {
    pub bytes: Vec<u8>,
    pub bindings: Vec<vk::VertexInputBindingDescription>,
    pub attributes: Vec<vk::VertexInputAttributeDescription>,
    pub vertex_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedPixel {
    pub x: u32,
    pub y: u32,
    pub color: [u32; 4],
    pub channel_mask: u8,
    pub depth_bits: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct GraphicsCase {
    pub id: CaseId,
    pub key: CellKey,
    pub tested: GraphicsStageSpec,
    pub companion: CompanionShader,
    pub vertex_input: VertexInput,
    pub width: u32,
    pub height: u32,
    pub color_format: vk::Format,
    pub clear_color: [u32; 4],
    pub depth_attachment: bool,
    pub resources: ResourcePlan,
    pub observations: Vec<Observation>,
    pub expected_pixels: Vec<ExpectedPixel>,
    pub representative: Representative,
    pub coverage_kind: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Readback {
    pub regions: BTreeMap<RegionName, Vec<u8>>,
    pub stage_pins: BTreeMap<HwStage, StagePinStatus>,
    /// The compiler that translated a Vulkan readback; `None` for raw silicon and analytical references.
    pub compiler: Option<vesuvite_shader::CompilerProvenance>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagePinStatus {
    pub requested: Option<u32>,
    pub supported: bool,
    pub applied: Option<u32>,
    pub note: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FailurePhase {
    Extract,
    Generate,
    ValidateResource,
    Translate,
    SpirvVal,
    Submit,
    Wait,
    Readback,
    Compare,
    Preflight,
    FpEnv,
    Report,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{phase:?} target={target:?} case={case:?}: {detail}")]
pub struct Failure {
    pub phase: FailurePhase,
    pub target: Option<Target>,
    pub case: Option<CaseId>,
    pub detail: String,
    pub is_gpu_fault: bool,
}

pub trait ComputeRunner {
    fn target(&self) -> Target;
    fn run(&mut self, case: &Case) -> Result<Readback, Failure>;
}

#[derive(Debug, Clone)]
pub struct FrozenVectors {
    pub memory: MemoryVector,
    pub sampler: SamplerVector,
    pub exec: ExecVector,
    pub fetch: FetchVector,
}

#[derive(Debug, Clone)]
pub struct MemoryVector {
    pub key: CellKey,
    pub table_slot: RootSlot,
    pub heap_entry: HeapEntry,
    pub heap_slot: HeapSlot,
    pub descriptor_load: [u32; 2],
    pub tested: [u32; 2],
    pub input: [u32; 64],
}

#[derive(Debug, Clone)]
pub struct SamplerVector {
    pub key: CellKey,
    pub sampler: [u32; 4],
    pub tested: [u32; 2],
    pub texels: [f32; 256],
}

impl SamplerVector {
    pub fn uv(&self, fx: f32, fy: f32) -> [f32; 2] {
        [(4.5 + fx) / 16.0, (5.5 + fy) / 16.0]
    }

    pub fn expected(&self, fx: f32, fy: f32) -> f32 {
        (4.0 + fx + 16.0 * (5.0 + fy)) / 256.0
    }
}

#[derive(Debug, Clone)]
pub struct ExecVector {
    pub key: CellKey,
    pub tested: [u32; 1],
    pub lhs: [u32; 64],
    pub rhs: [u32; 64],
    pub inactive_destination: u32,
}

impl ExecVector {
    pub fn expected_exec(&self, wave: Wave) -> u64 {
        0x5555_5555_5555_5555 & wave.full_mask()
    }
}

#[derive(Debug, Clone)]
pub struct FetchVector {
    pub key: CellKey,
    pub tested: [u32; 1],
    pub fetch_sgpr: u8,
    pub binding: vk::VertexInputBindingDescription,
    pub attribute: vk::VertexInputAttributeDescription,
    pub triangle: [[f32; 4]; 3],
}

pub fn frozen_vectors() -> FrozenVectors {
    let key = |encoding, name: &str, modifiers: &[&str]| CellKey {
        encoding,
        name: name.to_owned(),
        modifiers: modifiers.iter().map(|s| (*s).to_owned()).collect(),
    };
    FrozenVectors {
        memory: MemoryVector {
            key: key(CensusEncoding::Mubuf, "buffer_load_dword", &["offen"]),
            table_slot: RootSlot(3),
            heap_entry: HeapEntry(TABLE_ENTRY_BASE),
            heap_slot: HeapSlot(LIVE_HEAP_SLOT),
            descriptor_load: [0xf408_0604, 0xfa00_0000],
            tested: [0xe030_1000, 0x8006_2008],
            input: std::array::from_fn(|i| 0x9876_0000 + i as u32),
        },
        sampler: SamplerVector {
            key: key(CensusEncoding::Mimg, "image_sample_l", &["2D", "dmask1"]),
            sampler: SAMPLER_LINEAR_POINT_CLAMP,
            tested: [0xf090_0108, 0x0106_2008],
            texels: std::array::from_fn(|i| i as f32 / 256.0),
        },
        exec: ExecVector {
            key: key(CensusEncoding::Vopc, "v_cmpx_eq_u32", &[]),
            tested: [0x7da4_1308],
            lhs: std::array::from_fn(|i| i as u32),
            rhs: std::array::from_fn(|i| (i + (i & 1)) as u32),
            inactive_destination: POISON_SENTINEL,
        },
        fetch: FetchVector {
            key: key(CensusEncoding::Sop1, "s_swappc_b64", &[]),
            tested: [0xbe84_2104],
            fetch_sgpr: 4,
            binding: vk::VertexInputBindingDescription::default()
                .binding(0)
                .stride(16)
                .input_rate(vk::VertexInputRate::VERTEX),
            attribute: vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(0),
            triangle: [
                [-1.0, -1.0, 0.0, 1.0],
                [1.0, -1.0, 0.0, 1.0],
                [-1.0, 1.0, 0.0, 1.0],
            ],
        },
    }
}

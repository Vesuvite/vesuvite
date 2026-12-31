use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fmt;

use ash::vk;
use vesuvite_shader::emit::{StaticSampler, UserData};
use vesuvite_shader::emit_spirv::{IoSemantic, RootBinding, SubgroupPinStages};
use vesuvite_shader::LoopCap;
use serde::{Deserialize, Serialize};
use vesuvite_perf_format::v1::{BindingSourceKind, ShaderStageKind};

use super::abi::TablePlace;
use super::catalog::InputLayoutElement;
use super::diff::budget::ENV_VEPROF_EXCLUSION_BUDGET;
use super::host_float::HostFloatOptions;

pub const REPLAY_NULL_SLOT: u32 = 0;
pub const REPLAY_TITLE_NULL: u32 = 1;
pub const REPLAY_HEAP_VIEW_SLOT: u32 = 2;
pub const REPLAY_LOOP_REPORT_SLOT: u32 = 3;
pub const REPLAY_FIRST_LIVE_SLOT: u32 = 4;
pub const REPLAY_VIEW_NULL: u32 = 256;
/// The game's on an RTX 4090: the last of its 524,288 slots. A card with smaller limits gives the game another one.
pub const GAME_VIEW_NULL_4090: u32 = 524_287;
/// Where the title's own slots end in that heap (`title_end` of the engine): the slots of the engine's staged views lie behind it.
pub const GAME_TITLE_END_4090: u32 = 389_118;
pub const REPLAY_VIEW_ARRAY_LEN: u32 = REPLAY_VIEW_NULL + 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReplayHeapLayout {
    pub title_limit: u32,
    pub view_null: u32,
    pub has_resource_heap: bool,
}

impl Default for ReplayHeapLayout {
    fn default() -> Self {
        Self {
            title_limit: REPLAY_TITLE_NULL,
            view_null: REPLAY_VIEW_NULL,
            has_resource_heap: false,
        }
    }
}

impl ReplayHeapLayout {
    pub const fn loop_report_slot(self) -> u32 {
        self.title_limit + 2
    }

    pub const fn first_live_slot(self) -> u32 {
        self.title_limit + 3
    }

    /// The compiler writes the null slot into every module on lists and the end of the title's slots into those that take a slot from the title's heap, so with others a module is not the game's.
    pub fn as_the_game_on_a_4090(self) -> Self {
        Self { title_limit: self.title_limit.max(GAME_TITLE_END_4090), view_null: self.view_null.max(GAME_VIEW_NULL_4090), ..self }
    }

    pub const fn view_array_len(self) -> u32 {
        self.view_null + 1
    }

    pub fn for_max_heap_slot(max_heap_slot: Option<u32>) -> Result<Self, String> {
        let Some(max_slot) = max_heap_slot else {
            return Ok(Self::default());
        };
        let title_limit = max_slot
            .checked_add(1)
            .ok_or_else(|| format!("ResourceHeap slot {max_slot} overflows title_limit"))?
            .max(REPLAY_TITLE_NULL);
        let live_cap = REPLAY_VIEW_NULL - REPLAY_FIRST_LIVE_SLOT;
        let first_live = title_limit
            .checked_add(3)
            .ok_or_else(|| format!("title_limit {title_limit} overflows first_live_slot"))?;
        let view_null = first_live
            .checked_add(live_cap)
            .ok_or_else(|| format!("first_live_slot {first_live} overflows view_null"))?
            .max(REPLAY_VIEW_NULL);
        Ok(Self {
            title_limit,
            view_null,
            has_resource_heap: true,
        })
    }
}
pub const REPLAY_SAMPLER_HEAP_LEN: u32 = 2048;
pub const REPLAY_FAULTS_BYTES: u64 = 16 * 1024;
pub const REPLAY_ZERO_BYTES: u64 = 64 * 1024;
pub const REPLAY_SINK_BYTES: u64 = 64 * 1024;
pub const REPLAY_LOOP_REPORT_BYTES: u64 = (vesuvite_shader::emit::LOOP_REPORT_ENTRIES as u64) * 16;
/// The whole report buffer as the game makes it: the loops' entries, then those of the pick check.
pub const REPLAY_REPORT_BYTES: u64 = vesuvite_gpu_abi::pick_report::BUFFER_DWORDS as u64 * 4;
pub const GOLDEN_MANIFEST_SCHEMA_VERSION: u32 = 1;
pub const ACCEPTANCE_REPEATS: usize = 2;
pub const GOLDEN_MANIFEST_REL_PATH: &str = "tests/veprof_replay/golden_manifest.json";

pub const ENV_VEPROF_ONLY: &str = "VSV_VEPROF_ONLY";
pub const ENV_VEPROF_UPDATE_GOLDEN: &str = "VSV_VEPROF_UPDATE_GOLDEN";
pub const ENV_VEPROF_REPEATS: &str = "VSV_VEPROF_REPEATS";
pub const ENV_VEPROF_COLD_WARM: &str = "VSV_VEPROF_COLD_WARM";
pub const ENV_VEPROF_SWEEP: &str = "VSV_VEPROF_SWEEP";
pub const ENV_VEPROF_CENSUS: &str = "VSV_VEPROF_CENSUS";
pub const ENV_VEPROF_DIFF_REPORT: &str = "VSV_VEPROF_DIFF_REPORT";
/// A fresh directory for the inputs and every repeat's readback of a diff run; see `executor::readback_dump`.
pub const ENV_VEPROF_READBACK_DUMP: &str = "VSV_VEPROF_READBACK_DUMP";
/// Edited copies of dumped inputs and modules to replay instead of the captured ones; needs `VSV_VEPROF_READBACK_DUMP`.
pub const ENV_VEPROF_REPLAY_OVERRIDE: &str = "VSV_VEPROF_REPLAY_OVERRIDE";
pub const ENV_VEPROF_UNPINNED_MAX_GIB: &str = "VSV_VEPROF_UNPINNED_MAX_GIB";
pub const ENV_LOOP_REPORT: &str = "VSV_LOOP_REPORT";
pub const DEV_ONLY_ENV_VARS: [&str; 12] = [
    super::diff::turns::ENV_WATCH_LOOPS,
    ENV_VEPROF_REPLAY_OVERRIDE,
    ENV_VEPROF_READBACK_DUMP,
    ENV_VEPROF_EXCLUSION_BUDGET,
    ENV_VEPROF_ONLY,
    ENV_VEPROF_UPDATE_GOLDEN,
    ENV_VEPROF_REPEATS,
    ENV_VEPROF_COLD_WARM,
    ENV_VEPROF_SWEEP,
    ENV_VEPROF_CENSUS,
    ENV_VEPROF_DIFF_REPORT,
    ENV_VEPROF_UNPINNED_MAX_GIB,
];
const DIFF_ONLY_ENV_VARS: [&str; 8] = [
    super::diff::turns::ENV_WATCH_LOOPS,
    ENV_VEPROF_REPLAY_OVERRIDE,
    ENV_VEPROF_READBACK_DUMP,
    ENV_VEPROF_EXCLUSION_BUDGET,
    ENV_VEPROF_SWEEP,
    ENV_VEPROF_CENSUS,
    ENV_VEPROF_DIFF_REPORT,
    ENV_VEPROF_UNPINNED_MAX_GIB,
];
pub const DEV_MAX_REPEATS: usize = 16;
pub const UNPINNED_MIN_GIB: u64 = 1;
pub const UNPINNED_MAX_GIB: u64 = 16;

pub const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
pub const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
pub const D3D12_COMPARISON_FUNC_GREATER: u32 = 5;
pub const D3D12_COMPARISON_FUNC_GREATER_EQUAL: u32 = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetId {
    Rtx4090W32,
    RadvW64,
    RadvW32,
}

pub const REQUIRED_TARGETS: [TargetId; 3] =
    [TargetId::Rtx4090W32, TargetId::RadvW64, TargetId::RadvW32];

impl TargetId {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rtx4090W32 => "rtx4090_w32",
            Self::RadvW64 => "radv_w64",
            Self::RadvW32 => "radv_w32",
        }
    }

    pub const fn expected_wave(self) -> u32 {
        match self {
            Self::Rtx4090W32 | Self::RadvW32 => 32,
            Self::RadvW64 => 64,
        }
    }
}

impl fmt::Display for TargetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageRole {
    Compute,
    Vertex,
    Mesh,
    Geometry,
    Pixel,
}

impl StageRole {
    pub const fn from_proto(stage: ShaderStageKind) -> Option<Self> {
        match stage {
            ShaderStageKind::Compute => Some(Self::Compute),
            ShaderStageKind::Vertex => Some(Self::Vertex),
            ShaderStageKind::Mesh => Some(Self::Mesh),
            ShaderStageKind::Geometry => Some(Self::Geometry),
            ShaderStageKind::Pixel => Some(Self::Pixel),
            ShaderStageKind::Unspecified | ShaderStageKind::Other => None,
        }
    }

    pub const fn vk_stage(self) -> vk::ShaderStageFlags {
        match self {
            Self::Compute => vk::ShaderStageFlags::COMPUTE,
            Self::Vertex => vk::ShaderStageFlags::VERTEX,
            Self::Mesh => vk::ShaderStageFlags::MESH_EXT,
            Self::Geometry => vk::ShaderStageFlags::GEOMETRY,
            Self::Pixel => vk::ShaderStageFlags::FRAGMENT,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum StageWaveEvidence {
    FixedHardware { wave: u32 },
    Pinned { wave: u32, full_subgroups: bool },
    Unpinned { min_wave: u32, max_wave: u32 },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FormatUsageSupport {
    pub sampled: bool,
    pub storage: bool,
    pub color_attachment: bool,
    pub depth_stencil_attachment: bool,
    pub transfer_src: bool,
    pub transfer_dst: bool,
    pub uniform_texel: bool,
    pub storage_texel: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetDeviceProfile {
    pub target: TargetId,
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub pipeline_cache_uuid: [u8; 16],
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub compute_full_subgroups: bool,
    pub max_compute_workgroup_subgroups: u32,
    pub required_subgroup_size_stages: vk::ShaderStageFlags,
    pub pinnable_subgroup_stages: SubgroupPinStages,
    pub maximal_reconvergence: bool,
    pub quad_control: bool,
    pub compute_derivatives_nv: bool,
    pub compute_derivatives_khr: bool,
    pub compute_derivative_quads: bool,
    pub compute_derivative_linear: bool,
    pub zero_init_workgroup_memory: bool,
    pub pipeline_robustness_ssbo2: bool,
    /// The device's own answer, asked as the game asks it.
    pub driver_floats: vesuvite_gpu_abi::DriverFloats,
    pub host_float: HostFloatOptions,
    pub conservative_raster_supported: bool,
    pub depth_bounds_supported: bool,
    pub d24_s8_depth_attachment_supported: bool,
    pub d24_s8_sampled_supported: bool,
    pub d24_s8_storage_supported: bool,
    pub max_compute_work_group_count: [u32; 3],
    pub max_compute_work_group_size: [u32; 3],
    pub max_compute_work_group_invocations: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_mesh_work_group_count: [u32; 3],
    pub max_mesh_work_group_size: [u32; 3],
    pub max_mesh_work_group_invocations: u32,
    pub max_mesh_shared_memory_size: u32,
    pub max_mesh_work_group_total_count: u32,
    pub max_mesh_output_vertices: u32,
    pub max_mesh_output_primitives: u32,
    pub max_push_constants_size: u32,
    pub max_draw_indirect_count: u32,
    pub max_color_attachments: u32,
    pub max_framebuffer_width: u32,
    pub max_framebuffer_height: u32,
    pub max_per_stage_sampled_images: u32,
    pub max_per_stage_storage_images: u32,
    pub max_per_stage_storage_buffers: u32,
    pub max_per_stage_samplers: u32,
    pub max_bound_descriptor_sets: u32,
    pub max_per_stage_resources: u32,
    pub max_descriptor_set_sampled_images: u32,
    pub max_descriptor_set_storage_images: u32,
    pub max_descriptor_set_storage_buffers: u32,
    pub max_descriptor_set_samplers: u32,
    pub format_support: BTreeMap<i32, FormatUsageSupport>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheBlobError {
    Io(String),
    NotRegularFile(String),
    TooLarge { len: u64, max: u64 },
    TooShort { len: usize, min: usize },
    InvalidHeader(String),
    UuidMismatch { expected: [u8; 16], actual: [u8; 16] },
}

impl fmt::Display for CacheBlobError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "pipeline cache blob I/O error: {msg}"),
            Self::NotRegularFile(path) => write!(f, "pipeline cache blob {path} is not a regular file"),
            Self::TooLarge { len, max } => {
                write!(f, "pipeline cache blob is {len} bytes, over the {max}-byte ceiling")
            }
            Self::TooShort { len, min } => {
                write!(f, "pipeline cache blob is {len} bytes, shorter than the {min}-byte header")
            }
            Self::InvalidHeader(msg) => write!(f, "pipeline cache blob header is invalid: {msg}"),
            Self::UuidMismatch { expected, actual } => write!(
                f,
                "pipeline cache blob UUID {} != device UUID {}",
                hex16(actual),
                hex16(expected)
            ),
        }
    }
}

fn hex16(bytes: &[u8; 16]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

impl TargetDeviceProfile {
    pub fn format(&self, format: vk::Format) -> Option<FormatUsageSupport> {
        self.format_support.get(&format.as_raw()).copied()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageCombo {
    Compute,
    VertexPixel,
    MeshPixel,
    VertexOnly,
    MeshOnly,
}

impl StageCombo {
    pub const ALL: [Self; 5] = [
        Self::Compute,
        Self::VertexPixel,
        Self::MeshPixel,
        Self::VertexOnly,
        Self::MeshOnly,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::VertexPixel => "vertex_pixel",
            Self::MeshPixel => "mesh_pixel",
            Self::VertexOnly => "vertex_only",
            Self::MeshOnly => "mesh_only",
        }
    }

    pub fn from_roles(roles: &[StageRole]) -> Option<Self> {
        let set: BTreeSet<StageRole> = roles.iter().copied().collect();
        if set.len() != roles.len() {
            return None;
        }
        Self::ALL
            .into_iter()
            .find(|combo| combo.roles().iter().copied().collect::<BTreeSet<_>>() == set)
    }

    pub const fn roles(self) -> &'static [StageRole] {
        match self {
            Self::Compute => &[StageRole::Compute],
            Self::VertexPixel => &[StageRole::Vertex, StageRole::Pixel],
            Self::MeshPixel => &[StageRole::Mesh, StageRole::Pixel],
            Self::VertexOnly => &[StageRole::Vertex],
            Self::MeshOnly => &[StageRole::Mesh],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CaseId(pub String);

impl CaseId {
    pub fn new(capture_tag: &str, stages: &[(ShaderStageKind, u64)], tuple_ordinal: usize) -> Self {
        let tuple: Vec<String> = stages
            .iter()
            .map(|&(stage, hash)| format!("{}.{hash:016x}", stage_kind_tag(stage)))
            .collect();
        Self(format!("{capture_tag}:{}#{tuple_ordinal}", tuple.join("+")))
    }
}

impl fmt::Display for CaseId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

pub const fn stage_kind_tag(stage: ShaderStageKind) -> &'static str {
    match stage {
        ShaderStageKind::Compute => "cs",
        ShaderStageKind::Vertex => "vs",
        ShaderStageKind::Pixel => "ps",
        ShaderStageKind::Mesh => "ms",
        ShaderStageKind::Geometry => "gs",
        ShaderStageKind::Other => "other",
        ShaderStageKind::Unspecified => "unspecified",
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MissingDynamicStateKind {
    BlendConstants,
    StencilRef,
    DepthBounds,
    VertexBufferStride,
    NoAttachmentExtentForViewport,
}

impl MissingDynamicStateKind {
    pub const ALL: [Self; 5] = [
        Self::BlendConstants,
        Self::StencilRef,
        Self::DepthBounds,
        Self::VertexBufferStride,
        Self::NoAttachmentExtentForViewport,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BlendConstants => "blend_constants",
            Self::StencilRef => "stencil_ref",
            Self::DepthBounds => "depth_bounds",
            Self::VertexBufferStride => "vertex_buffer_stride",
            Self::NoAttachmentExtentForViewport => "no_attachment_extent_for_viewport",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(into = "String", try_from = "String")]
pub enum ExclusionReason {
    TruncatedByPassCap,
    HasUnsupportedBindings,
    UnsupportedStageCombo,
    UnsupportedDispatchKind,
    IndirectBudgetDependent,
    UnsupportedIndirectCount,
    UnsupportedIndirectArgs,
    MissingShaderOrCatalogEntry,
    MissingRequiredBinding,
    DynamicOrDirectHeapAccess,
    /// The shader picks a heap slot at run time and the capture does not say which slots it read.
    UnrecordedHeapRead,
    UnsupportedDynamicSampler,
    UnsupportedBindingKind,
    UnsupportedShaderFeature,
    WritableResourceAliasing,
    UserDataProvenanceMismatch,
    UnprovenBufferShift,
    MissingBufferStride,
    IncompatibleImageView,
    MsaaTargetUnsupported,
    ShaderTranslationUnsupported,
    NoMatchingPipelineState,
    AmbiguousPipelineState,
    MissingDynamicState(MissingDynamicStateKind),
    ExceedsDeviceLimits,
    NoObservableOutputs,
    /// The draw tests against the depth target it reads, and the capture lacks a part of it.
    OwnDepthNotRecorded,
}

const MISSING_DYNAMIC_STATE_PREFIX: &str = "missing_dynamic_state.";

impl ExclusionReason {
    pub const UNIT: [Self; 26] = [
        Self::TruncatedByPassCap,
        Self::HasUnsupportedBindings,
        Self::UnsupportedStageCombo,
        Self::UnsupportedDispatchKind,
        Self::IndirectBudgetDependent,
        Self::UnsupportedIndirectCount,
        Self::UnsupportedIndirectArgs,
        Self::MissingShaderOrCatalogEntry,
        Self::MissingRequiredBinding,
        Self::DynamicOrDirectHeapAccess,
        Self::UnrecordedHeapRead,
        Self::UnsupportedDynamicSampler,
        Self::UnsupportedBindingKind,
        Self::UnsupportedShaderFeature,
        Self::WritableResourceAliasing,
        Self::UserDataProvenanceMismatch,
        Self::UnprovenBufferShift,
        Self::MissingBufferStride,
        Self::IncompatibleImageView,
        Self::MsaaTargetUnsupported,
        Self::ShaderTranslationUnsupported,
        Self::NoMatchingPipelineState,
        Self::AmbiguousPipelineState,
        Self::ExceedsDeviceLimits,
        Self::NoObservableOutputs,
        Self::OwnDepthNotRecorded,
    ];

    pub fn all() -> impl Iterator<Item = Self> {
        Self::UNIT.into_iter().chain(
            MissingDynamicStateKind::ALL
                .into_iter()
                .map(Self::MissingDynamicState),
        )
    }

    pub fn key(self) -> String {
        let unit = match self {
            Self::TruncatedByPassCap => "truncated_by_pass_cap",
            Self::HasUnsupportedBindings => "has_unsupported_bindings",
            Self::UnsupportedStageCombo => "unsupported_stage_combo",
            Self::UnsupportedDispatchKind => "unsupported_dispatch_kind",
            Self::IndirectBudgetDependent => "indirect_budget_dependent",
            Self::UnsupportedIndirectCount => "unsupported_indirect_count",
            Self::UnsupportedIndirectArgs => "unsupported_indirect_args",
            Self::MissingShaderOrCatalogEntry => "missing_shader_or_catalog_entry",
            Self::MissingRequiredBinding => "missing_required_binding",
            Self::DynamicOrDirectHeapAccess => "dynamic_or_direct_heap_access",
            Self::UnrecordedHeapRead => "unrecorded_heap_read",
            Self::UnsupportedDynamicSampler => "unsupported_dynamic_sampler",
            Self::UnsupportedBindingKind => "unsupported_binding_kind",
            Self::UnsupportedShaderFeature => "unsupported_shader_feature",
            Self::WritableResourceAliasing => "writable_resource_aliasing",
            Self::UserDataProvenanceMismatch => "user_data_provenance_mismatch",
            Self::UnprovenBufferShift => "unproven_buffer_shift",
            Self::MissingBufferStride => "missing_buffer_stride",
            Self::IncompatibleImageView => "incompatible_image_view",
            Self::MsaaTargetUnsupported => "msaa_target_unsupported",
            Self::ShaderTranslationUnsupported => "shader_translation_unsupported",
            Self::NoMatchingPipelineState => "no_matching_pipeline_state",
            Self::AmbiguousPipelineState => "ambiguous_pipeline_state",
            Self::ExceedsDeviceLimits => "exceeds_device_limits",
            Self::NoObservableOutputs => "no_observable_outputs",
            Self::OwnDepthNotRecorded => "own_depth_not_recorded",
            Self::MissingDynamicState(kind) => {
                return format!("{MISSING_DYNAMIC_STATE_PREFIX}{}", kind.as_str());
            }
        };
        unit.to_owned()
    }
}

impl fmt::Display for ExclusionReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.key())
    }
}

impl From<ExclusionReason> for String {
    fn from(reason: ExclusionReason) -> Self {
        reason.key()
    }
}

impl TryFrom<String> for ExclusionReason {
    type Error = String;

    fn try_from(key: String) -> Result<Self, String> {
        Self::all()
            .find(|r| r.key() == key)
            .ok_or_else(|| format!("unknown exclusion reason {key:?}"))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "disposition", rename_all = "snake_case")]
pub enum SampleDisposition {
    Admitted {
        stage_combo: StageCombo,
        dispatch_kind: String,
    },
    Excluded {
        reason: ExclusionReason,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayMode {
    Acceptance,
    UpdateGolden,
    Dev,
    Diff,
}

impl ReplayMode {
    pub const fn is_diff(self) -> bool {
        matches!(self, Self::Diff)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayEnvConfig {
    pub mode: ReplayMode,
    pub only_filters: Vec<String>,
    pub repeats: usize,
    pub cold_warm_all: bool,
    pub sweep_paths: Vec<std::path::PathBuf>,
    pub census_only: bool,
    pub diff_report_path: Option<std::path::PathBuf>,
    pub readback_dump: Option<std::path::PathBuf>,
    pub replay_override: Option<std::path::PathBuf>,
    pub unpinned_max_gib: Option<u64>,
}

impl ReplayEnvConfig {
    pub fn from_process_env(mode: ReplayMode) -> Result<Self, String> {
        Self::parse_env(mode, |name| std::env::var_os(name))
    }

    pub fn parse_env(
        mode: ReplayMode,
        get_var: impl Fn(&str) -> Option<OsString>,
    ) -> Result<Self, String> {
        let read = |name: &str| -> Result<Option<String>, String> {
            get_var(name)
                .map(|v| {
                    v.into_string()
                        .map_err(|raw| format!("{name} is not valid UTF-8: {raw:?}"))
                })
                .transpose()
        };
        match mode {
            ReplayMode::Acceptance | ReplayMode::UpdateGolden => {
                for name in DEV_ONLY_ENV_VARS {
                    if read(name)?.is_some() {
                        return Err(format!(
                            "{name} is not allowed in {mode:?} runs; it is a dev-only knob"
                        ));
                    }
                }
                match read(ENV_LOOP_REPORT)?.as_deref() {
                    Some("1") => {}
                    other => {
                        return Err(format!(
                            "{mode:?} runs require {ENV_LOOP_REPORT}=1, got {other:?}"
                        ));
                    }
                }
                for &name in vesuvite_shader::SWITCHES {
                    if name != ENV_LOOP_REPORT && read(name)?.is_some() {
                        return Err(format!(
                            "{name} changes shader translation and must be unset in {mode:?} runs"
                        ));
                    }
                }
                Ok(Self {
                    mode,
                    only_filters: Vec::new(),
                    repeats: ACCEPTANCE_REPEATS,
                    cold_warm_all: false,
                    sweep_paths: Vec::new(),
                    census_only: false,
                    diff_report_path: None,
                    readback_dump: None,
                    replay_override: None,
                    unpinned_max_gib: None,
                })
            }
            ReplayMode::Diff => {
                if read(ENV_VEPROF_UPDATE_GOLDEN)?.is_some() {
                    return Err(format!(
                        "{ENV_VEPROF_UPDATE_GOLDEN} is not allowed in Diff runs; the diff sweep never writes the golden manifest"
                    ));
                }
                if read(ENV_VEPROF_COLD_WARM)?.is_some() {
                    return Err(format!("{ENV_VEPROF_COLD_WARM} is not used in Diff runs; unset it"));
                }
                let sweep_paths = match read(ENV_VEPROF_SWEEP)? {
                    Some(raw) => parse_sweep_paths(&raw)?,
                    None => {
                        return Err(format!(
                            "Diff runs require {ENV_VEPROF_SWEEP}=<capture.veprof>[:<capture.veprof>...]"
                        ));
                    }
                };
                let census_only = match read(ENV_VEPROF_CENSUS)?.as_deref() {
                    None | Some("0") | Some("false") => false,
                    Some("1") | Some("true") => true,
                    Some(other) => {
                        return Err(format!(
                            "{ENV_VEPROF_CENSUS} must be 0, 1, false or true, got {other:?}"
                        ));
                    }
                };
                let diff_report_path = read_path(&read, ENV_VEPROF_DIFF_REPORT)?;
                let readback_dump = read_path(&read, ENV_VEPROF_READBACK_DUMP)?;
                let replay_override = read_path(&read, ENV_VEPROF_REPLAY_OVERRIDE)?;
                if replay_override.is_some() && (readback_dump.is_none() || diff_report_path.is_some()) {
                    return Err(format!(
                        "{ENV_VEPROF_REPLAY_OVERRIDE} needs {ENV_VEPROF_READBACK_DUMP} and refuses {ENV_VEPROF_DIFF_REPORT}: it gives no parity verdict"
                    ));
                }
                let unpinned_max_gib = read_unpinned_max_gib(&read)?;
                Ok(Self {
                    mode,
                    only_filters: read_only_filters(&read)?,
                    repeats: read_dev_repeats(&read)?,
                    cold_warm_all: false,
                    sweep_paths,
                    census_only,
                    diff_report_path,
                    readback_dump,
                    replay_override,
                    unpinned_max_gib,
                })
            }
            ReplayMode::Dev => {
                if read(ENV_VEPROF_UPDATE_GOLDEN)?.is_some() {
                    return Err(format!(
                        "{ENV_VEPROF_UPDATE_GOLDEN} is not read; run the veprof_live_replay_update_golden test instead"
                    ));
                }
                for name in DIFF_ONLY_ENV_VARS {
                    if read(name)?.is_some() {
                        return Err(format!(
                            "{name} is not read in Dev runs; run the veprof_replay_diff test instead"
                        ));
                    }
                }
                let only_filters = read_only_filters(&read)?;
                let repeats = read_dev_repeats(&read)?;
                let cold_warm_all = match read(ENV_VEPROF_COLD_WARM)?.as_deref() {
                    None | Some("stratified") => false,
                    Some("all") => true,
                    Some(other) => {
                        return Err(format!(
                            "{ENV_VEPROF_COLD_WARM} must be \"stratified\" or \"all\", got {other:?}"
                        ));
                    }
                };
                Ok(Self {
                    mode,
                    only_filters,
                    repeats,
                    cold_warm_all,
                    sweep_paths: Vec::new(),
                    census_only: false,
                    diff_report_path: None,
                    readback_dump: None,
                    replay_override: None,
                    unpinned_max_gib: None,
                })
            }
        }
    }
}

type EnvReader<'a> = dyn Fn(&str) -> Result<Option<String>, String> + 'a;

fn read_path(read: &EnvReader<'_>, name: &str) -> Result<Option<std::path::PathBuf>, String> {
    match read(name)?.as_deref().map(str::trim) {
        None => Ok(None),
        Some("") => Err(format!("{name} is set but empty")),
        Some(path) => Ok(Some(std::path::PathBuf::from(path))),
    }
}

fn read_only_filters(read: &EnvReader<'_>) -> Result<Vec<String>, String> {
    match read(ENV_VEPROF_ONLY)? {
        None => Ok(Vec::new()),
        Some(raw) => parse_only_filters(&raw),
    }
}

fn read_dev_repeats(read: &EnvReader<'_>) -> Result<usize, String> {
    match read(ENV_VEPROF_REPEATS)? {
        None => Ok(ACCEPTANCE_REPEATS),
        Some(raw) => match raw.parse::<usize>() {
            Ok(n) if (1..=DEV_MAX_REPEATS).contains(&n) => Ok(n),
            _ => Err(format!(
                "{ENV_VEPROF_REPEATS} must be an integer in 1..={DEV_MAX_REPEATS}, got {raw:?}"
            )),
        },
    }
}

fn read_unpinned_max_gib(read: &EnvReader<'_>) -> Result<Option<u64>, String> {
    match read(ENV_VEPROF_UNPINNED_MAX_GIB)? {
        None => Ok(None),
        Some(raw) => match raw.parse::<u64>() {
            Ok(n) if (UNPINNED_MIN_GIB..=UNPINNED_MAX_GIB).contains(&n) => Ok(Some(n)),
            _ => Err(format!(
                "{ENV_VEPROF_UNPINNED_MAX_GIB} must be an integer in {UNPINNED_MIN_GIB}..={UNPINNED_MAX_GIB}, got {raw:?}"
            )),
        },
    }
}

fn parse_sweep_paths(raw: &str) -> Result<Vec<std::path::PathBuf>, String> {
    if raw.trim().is_empty() {
        return Err(format!("{ENV_VEPROF_SWEEP} is set but empty"));
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for token in raw.split([':', ',']).map(str::trim) {
        if token.is_empty() {
            return Err(format!("{ENV_VEPROF_SWEEP} has an empty path token: {raw:?}"));
        }
        if !seen.insert(token) {
            return Err(format!("{ENV_VEPROF_SWEEP} repeats path {token:?}"));
        }
        out.push(std::path::PathBuf::from(token));
    }
    Ok(out)
}

fn parse_only_filters(raw: &str) -> Result<Vec<String>, String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for token in raw.split(',').map(str::trim) {
        if token.is_empty() {
            return Err(format!("{ENV_VEPROF_ONLY} has an empty token: {raw:?}"));
        }
        if !seen.insert(token) {
            return Err(format!("{ENV_VEPROF_ONLY} repeats token {token:?}"));
        }
        out.push(token.to_owned());
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodedBlendRt {
    pub blend_enable: bool,
    pub logic_op_enable: bool,
    pub src_blend: u32,
    pub dst_blend: u32,
    pub blend_op: u32,
    pub src_blend_alpha: u32,
    pub dst_blend_alpha: u32,
    pub blend_op_alpha: u32,
    pub logic_op: u32,
    pub write_mask: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodedBlendState {
    pub alpha_to_coverage: bool,
    pub independent_blend: bool,
    pub targets: [DecodedBlendRt; 8],
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DecodedRasterizerState {
    pub fill_mode: u32,
    pub cull_mode: u32,
    pub front_ccw: bool,
    pub depth_bias: i32,
    pub depth_bias_clamp: f32,
    pub slope_scaled_depth_bias: f32,
    pub depth_clip_enable: bool,
    pub conservative_raster: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodedStencilOp {
    pub fail_op: u32,
    pub depth_fail_op: u32,
    pub pass_op: u32,
    pub func: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodedDepthStencilState {
    pub depth_enable: bool,
    pub depth_write_mask: u32,
    pub depth_func: u32,
    pub stencil_enable: bool,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub front: DecodedStencilOp,
    pub back: DecodedStencilOp,
    pub depth_bounds_test_enable: bool,
}

impl DecodedDepthStencilState {
    /// Whether a draw in this state can change its depth target, either plane of it.
    pub fn writes_target(&self) -> bool {
        self.depth_enable && self.depth_write_mask != 0 || self.stencil_enable && self.stencil_write_mask != 0
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedVertexAttribute {
    pub location: u32,
    pub input_slot: u32,
    pub dxgi_format: u32,
    pub aligned_byte_offset: u32,
    pub input_slot_class: u32,
    pub instance_data_step_rate: u32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DecodedGraphicsState {
    pub blend: DecodedBlendState,
    pub sample_mask: u32,
    pub rasterizer: DecodedRasterizerState,
    pub depth_stencil: DecodedDepthStencilState,
    pub input_layout: Vec<InputLayoutElement>,
    pub resolved_vertex_attrs: Vec<ResolvedVertexAttribute>,
    pub index_strip_cut: u32,
    pub topology_type: u32,
    pub captured_topology: u32,
    pub primitive_restart_enable: bool,
    pub num_render_targets: u32,
    pub rt_formats: [u32; 8],
    pub depth_format: u32,
    pub sample_count: u32,
    pub dual_src_blend: bool,
}

impl DecodedGraphicsState {
    pub fn clear_depth_value(&self) -> f32 {
        match self.depth_stencil.depth_func {
            D3D12_COMPARISON_FUNC_LESS | D3D12_COMPARISON_FUNC_LESS_EQUAL => 1.0,
            D3D12_COMPARISON_FUNC_GREATER | D3D12_COMPARISON_FUNC_GREATER_EQUAL => 0.0,
            _ => 0.5,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Stage1Candidate {
    pub case_id: CaseId,
    pub capture_index: usize,
    pub capture_tag: String,
    pub capture_sample_ordinal: usize,
    pub pipeline_id: u64,
    pub stage_combo: StageCombo,
    pub dispatch_kind: i32,
    pub stage_hashes: Vec<(StageRole, u64)>,
    pub quad_mask_needed: bool,
    pub dual_src_blend: bool,
    pub rect_list_gs_needed: bool,
    pub graphics_state: Option<DecodedGraphicsState>,
    pub viewport_extent: Option<[u32; 2]>,
    pub heap_layout: ReplayHeapLayout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProvenSlot {
    ExactConst(u32),
    Table { root_slot: u8, table_slot: u32 },
    BoundedRange { min: u32, max: u32 },
    DynamicOrUnknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReflectedImageAccess {
    pub binding: u32,
    pub dim: u32,
    pub arrayed: bool,
    pub multisampled: bool,
    pub sampled: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Set0Access {
    pub binding: u32,
    pub slot: ProvenSlot,
    pub image: Option<ReflectedImageAccess>,
    pub stored: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageBindingUsage {
    pub sampled: bool,
    pub storage: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiffHeapCompat {
    pub null_clamped_heap_reads: usize,
    pub multi_table_selects: usize,
    pub multi_table_slots: BTreeSet<(u8, u32)>,
    pub multi_table_image_accesses: Vec<Set0Access>,
    pub allowed_diff_dynamic_bindings: BTreeSet<u32>,
    pub diff_only_allowed: bool,
    pub readonly_table_slots: BTreeSet<(u8, u32)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TranslatedStageRequirements {
    pub stage: StageRole,
    pub shader_hash: u64,
    /// Set exactly for a stage translated for the records interface: `user_data` then has the title's words it reads ([`super::records::requirements`]).
    pub push_plan: Option<vesuvite_gpu_abi::push_plan::StagePlan>,
    pub user_data: Vec<UserData>,
    pub user_data_dwords: u32,
    pub uses_bda_user_data: bool,
    pub uses_root_table: bool,
    pub uses_globals_table: bool,
    pub native_layout_indices: BTreeMap<(u8, u8, u32), u32>,
    pub host_word_base: u32,
    pub root_bindings: Vec<RootBinding>,
    pub required_table_slots: BTreeSet<(u8, u32)>,
    /// Table entries, by root slot and byte offset / 4, that the program reads as unsigned halves.
    pub half_views: BTreeSet<(u8, u32)>,
    pub required_sampler_table_slots: BTreeSet<(u8, u32)>,
    pub sampler_table_root_slots: BTreeSet<u8>,
    pub sampler_heap_const_slots: BTreeSet<u32>,
    pub sampler_heap_dynamic: bool,
    pub unused_native_layout_dwords: BTreeSet<u32>,
    pub raw_buffer_table_slots: BTreeSet<(u8, u32)>,
    pub structured_strides: BTreeMap<(u8, u32), u32>,
    pub set0_accesses: Vec<Set0Access>,
    pub proven_set0_slots: Vec<(u32, ProvenSlot)>,
    pub reflected_images: Vec<ReflectedImageAccess>,
    pub table_image_usages: BTreeMap<(u8, u32), ImageBindingUsage>,
    pub dynamic_heap_unsafe: bool,
    pub diff_heap_compat: DiffHeapCompat,
    pub uses_dynamic_sampler_heap: bool,
    pub uses_rtas: bool,
    pub uses_global_memory_or_pool: bool,
    pub uses_shifts_table: bool,
    pub uses_strides_table: bool,
    pub input_semantics: Vec<IoSemantic>,
    pub output_semantics: Vec<IoSemantic>,
    pub prim_output_semantics: Vec<IoSemantic>,
    pub required_subgroup_size: Option<u32>,
    pub compute_workgroup_size: Option<[u32; 3]>,
    pub shared_memory_bytes: u32,
    pub mesh_output_vertices: Option<u32>,
    pub mesh_output_primitives: Option<u32>,
    pub loop_report_store_emitted: bool,
    /// Always `!verified_loop_cap_guards.is_empty()`; set from compiler-verified `VerifiedProvenance::loop_cap_guards`.
    pub has_loop_backedge: bool,
    /// Limits of compiler-verified loop-cap guards from `VerifiedProvenance::loop_cap_guards`.
    pub verified_loop_cap_guards: BTreeSet<u32>,
    pub loop_caps: LoopCapProvenance,
}

/// Where a stage's loop-cap evidence comes from; the variant is the compiler that produced the stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoopCapProvenance {
    /// v2: exactly the caps the compiler emitted (empty under policy 1).
    Emitted(Vec<LoopCap>),
    /// v1: no emitted record, so the module scan is the only evidence.
    Scanned,
}

/// What is known of the loops of one module, from the module that runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Loops {
    /// It has a loop that may be cut off at its limit, or, of a module from outside, any.
    pub any: bool,
    /// Each of them stores a report when it is.
    pub reported: bool,
}

impl Loops {
    /// Of a module our compiler did not make here: nothing says that its loops report, so they count as not reporting.
    pub fn of_words(words: &[u32]) -> Result<Self, String> {
        use vesuvite_shader::emit_spirv::types::{SPIRV_MAGIC, op};
        if words.len() < 5 || words[0] != SPIRV_MAGIC {
            return Err("no SPIR-V".into());
        }
        let (mut any, mut at) = (false, 5);
        while at < words.len() {
            let len = (words[at] >> 16) as usize;
            if len == 0 || at + len > words.len() {
                return Err(format!("broken instruction at word {at}"));
            }
            // Every loop of a shader has one.
            any |= words[at] as u16 == op::LOOP_MERGE;
            at += len;
        }
        Ok(Self { any, reported: false })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TranslatedStageModule {
    pub role: StageRole,
    pub shader_hash: u64,
    pub spirv_words: Vec<u32>,
    pub static_samplers: Vec<StaticSampler>,
    pub required_subgroup_size: Option<u32>,
    pub requirements: TranslatedStageRequirements,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TranslatedStageSet {
    pub stages: Vec<TranslatedStageModule>,
    pub rect_list_gs_words: Option<Vec<u32>>,
    pub stage_waves: BTreeMap<StageRole, StageWaveEvidence>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TranslationOutcome {
    Ok(TranslatedStageSet),
    Unsupported(String),
    HardFailure(String),
}

impl TranslationOutcome {
    pub fn exclusion(&self) -> Option<ExclusionReason> {
        match self {
            Self::Unsupported(_) => Some(ExclusionReason::ShaderTranslationUnsupported),
            Self::Ok(_) | Self::HardFailure(_) => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValidatedDispatch {
    ComputeDirect {
        groups: [u32; 3],
    },
    ComputeSplit {
        groups: [u32; 3],
        parts: u32,
        part_size: u32,
        dword: u32,
        uses_bda: bool,
    },
    ComputeIndirectDirect {
        stride: u32,
        count: u32,
    },
    ComputeIndirectSplit {
        stride: u32,
        parts: u32,
        part_size: u32,
        dword: u32,
        uses_bda: bool,
        precomputed_parts: Vec<[u32; 3]>,
    },
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    },
    Mesh {
        groups: [u32; 3],
    },
    DrawIndirect {
        stride: u32,
        max_count: u32,
        has_count: bool,
        effective_count: u32,
    },
    DrawIndexedIndirect {
        stride: u32,
        max_count: u32,
        has_count: bool,
        effective_count: u32,
    },
    MeshIndirect {
        stride: u32,
        max_count: u32,
        has_count: bool,
        effective_count: u32,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct AdmittedSample {
    pub candidate: Stage1Candidate,
    pub validated_dispatch: ValidatedDispatch,
    pub output_count: usize,
    pub resolved_depth_format_by_target: BTreeMap<TargetId, Option<i32>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrozenCoveragePlan {
    pub total_samples: usize,
    pub dispositions: BTreeMap<CaseId, SampleDisposition>,
    pub admitted: Vec<AdmittedSample>,
    pub excluded_counts: BTreeMap<ExclusionReason, usize>,
    pub cache_witness_ids: BTreeMap<StageCombo, CaseId>,
}

impl FrozenCoveragePlan {
    pub fn from_parts(
        dispositions: BTreeMap<CaseId, SampleDisposition>,
        admitted: Vec<AdmittedSample>,
        cache_witness_ids: BTreeMap<StageCombo, CaseId>,
    ) -> Result<Self, String> {
        let mut admitted_ids = BTreeSet::new();
        for sample in &admitted {
            let id = &sample.candidate.case_id;
            if !admitted_ids.insert(id) {
                return Err(format!("case {id} admitted twice"));
            }
            match dispositions.get(id) {
                Some(SampleDisposition::Admitted { stage_combo, .. })
                    if *stage_combo == sample.candidate.stage_combo => {}
                other => {
                    return Err(format!(
                        "admitted case {id} has disposition {other:?}, expected admitted {:?}",
                        sample.candidate.stage_combo
                    ));
                }
            }
        }
        let summary = AdmissionSummaryManifest::from_dispositions(&dispositions);
        let admitted_disposition_count: usize = summary.admitted_by_stage_combo.values().sum();
        if admitted_disposition_count != admitted.len() {
            return Err(format!(
                "{admitted_disposition_count} admitted dispositions but {} admitted samples",
                admitted.len()
            ));
        }
        check_witnesses(&cache_witness_ids, &dispositions)?;
        Ok(Self {
            total_samples: summary.total_samples,
            dispositions,
            admitted,
            excluded_counts: summary.excluded_by_reason,
            cache_witness_ids,
        })
    }
}

fn check_witnesses(
    witnesses: &BTreeMap<StageCombo, CaseId>,
    dispositions: &BTreeMap<CaseId, SampleDisposition>,
) -> Result<(), String> {
    for (combo, id) in witnesses {
        match dispositions.get(id) {
            Some(SampleDisposition::Admitted { stage_combo, .. }) if stage_combo == combo => {}
            other => {
                return Err(format!(
                    "cache witness {id} for {} has disposition {other:?}",
                    combo.as_str()
                ));
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitPartPayload {
    PushConstants([u8; 128]),
    RootTableSlice(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitPartPlan {
    pub groups: [u32; 3],
    pub payload: SplitPartPayload,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplayDispatch {
    ComputeDirect {
        groups: [u32; 3],
    },
    ComputeSplit {
        parts: Vec<SplitPartPlan>,
    },
    ComputeIndirectDirect {
        args_buf_idx: usize,
        stride: u32,
        count: u32,
    },
    ComputeIndirectSplit {
        precomputed_args_buf_idx: usize,
        parts: Vec<SplitPartPlan>,
    },
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    },
    Mesh {
        groups: [u32; 3],
    },
    DrawIndirect {
        args_buf_idx: usize,
        count_buf_idx: Option<usize>,
        stride: u32,
        max_count: u32,
        effective_count: u32,
    },
    DrawIndexedIndirect {
        args_buf_idx: usize,
        count_buf_idx: Option<usize>,
        stride: u32,
        max_count: u32,
        effective_count: u32,
    },
    MeshIndirect {
        args_buf_idx: usize,
        count_buf_idx: Option<usize>,
        stride: u32,
        max_count: u32,
        effective_count: u32,
    },
}

pub const BUF_USAGE_BDA: u32 = 1 << 0;
pub const BUF_USAGE_STORAGE: u32 = 1 << 1;
pub const BUF_USAGE_UNIFORM_TEXEL: u32 = 1 << 2;
pub const BUF_USAGE_STORAGE_TEXEL: u32 = 1 << 3;
pub const BUF_USAGE_VERTEX: u32 = 1 << 4;
pub const BUF_USAGE_INDEX: u32 = 1 << 5;
pub const BUF_USAGE_INDIRECT: u32 = 1 << 6;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferUploadPlan {
    pub key: String,
    pub bytes: Vec<u8>,
    pub writable: bool,
    pub usage_flags: u32,
    pub title_gpu_va: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferSlice {
    pub buf_idx: usize,
    pub byte_offset: u64,
    pub byte_len: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageViewPlan {
    pub tex_idx: usize,
    pub view_type_raw: i32,
    pub vk_format_raw: i32,
    pub aspect_mask: u32,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
    /// `VkComponentSwizzle` of r, g, b and a.
    pub swizzle: [i32; 4],
}

impl ImageViewPlan {
    pub fn components(&self) -> vk::ComponentMapping {
        let [r, g, b, a] = self.swizzle.map(vk::ComponentSwizzle::from_raw);
        vk::ComponentMapping { r, g, b, a }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexelViewSpec {
    pub buf_idx: usize,
    pub vk_format_raw: i32,
    pub byte_offset: u64,
    pub byte_len: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureSubresourceUpload {
    pub mip_level: u32,
    pub array_slice: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureUploadPlan {
    pub key: String,
    pub vk_format_raw: i32,
    pub image_type_dim: u32,
    pub view_type_raw: i32,
    pub base_width: u32,
    pub base_height: u32,
    pub base_depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub cube_compatible: bool,
    pub writable_uav: bool,
    pub sampled_twin: bool,
    pub mutable_view_formats: Vec<i32>,
    pub d24_unorm_to_f32: bool,
    pub subresources: Vec<TextureSubresourceUpload>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Set0SlotBinding {
    pub slot: u32,
    pub storage_buf_idx: Option<usize>,
    pub storage_buf_offset: u64,
    pub storage_buf_len: u64,
    pub uniform_texel_view: Option<TexelViewSpec>,
    pub storage_texel_view: Option<TexelViewSpec>,
    pub sampled_tex_idx: Option<usize>,
    pub storage_tex_idx: Option<usize>,
    pub sampled_view_idx: Option<usize>,
    pub storage_view_idx: Option<usize>,
}

impl Set0SlotBinding {
    pub fn storage_buf_slice(&self) -> Option<BufferSlice> {
        self.storage_buf_idx.map(|buf_idx| BufferSlice {
            buf_idx,
            byte_offset: self.storage_buf_offset,
            byte_len: self.storage_buf_len,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootTableBuildPlan {
    pub stage: StageRole,
    pub rtas_zero: bool,
    pub spilled_user_data: Option<Vec<u32>>,
    pub root_desc_buf_indices: Vec<Option<usize>>,
    pub root_desc_buf_offsets: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AttachmentPlan {
    pub slot: u32,
    pub key: String,
    pub vk_format_raw: i32,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub is_depth: bool,
    pub clear_color_f32: [f32; 4],
    pub clear_color_u32: [u32; 4],
    pub clear_depth: f32,
    pub clear_stencil: u32,
    pub is_integer: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObservableOutputKind {
    Buffer { buf_idx: usize },
    StorageImage { tex_idx: usize },
    ColorAttachment { att_idx: usize },
    DepthAttachment { att_idx: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObservableOutputSpec {
    pub key: String,
    pub kind: ObservableOutputKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewAddressPatch {
    pub role: StageRole,
    pub dword_index: u32,
    pub buf_idx: usize,
    pub byte_offset: u64,
    pub hi: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeapSamplerSlot {
    pub slot: u32,
    pub words: Vec<u32>,
}

/// What a capture says about a required table entry it holds no view of. Neither case proves that the guest's descriptor was null.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NullViewEvidence {
    /// No record at all: a null view, a slot the title never filled and one the capture did not visit look alike.
    Unrecorded,
    /// `table_slot_bound_null`, which the runtime records only when it bound null in place of a guest view that was not null.
    GuestViewNotNull,
    /// A capture of a draw on records says by name that the title left it empty.
    NamedEmpty,
}

/// Where the guest's own descriptors ended up in a [`ReplayPlan`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GuestProvenance {
    /// The set-0 slot of each captured table or resource-heap view; it also indexes `shifts` and `strides`.
    pub views: BTreeMap<TablePlace, u32>,
    /// `(role, root slot, table entry)` of the required views the capture lacks and the replay binds as null, and what it says of each.
    pub null_views: BTreeMap<(StageRole, u8, u32), NullViewEvidence>,
    /// The `heap_samplers` slot of each captured table or heap sampler.
    pub samplers: BTreeMap<TablePlace, u32>,
    /// Each captured root descriptor's bytes, and how many of them precede the guest's address.
    pub root_descs: BTreeMap<(StageRole, BindingSourceKind, u32), (BufferSlice, u32)>,
    /// Root slot and entry (`None`: of the heap) of the untyped views whose stride is not recorded: the shader's own, or 1 where it says none.
    pub strides_not_recorded: BTreeSet<(Option<u8>, u32)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReplayPlan {
    pub case_id: CaseId,
    pub target: TargetId,
    pub stage_combo: StageCombo,
    pub stages: Vec<TranslatedStageModule>,
    pub rect_list_gs_words: Option<Vec<u32>>,
    pub stage_waves: BTreeMap<StageRole, StageWaveEvidence>,
    pub dispatch: ReplayDispatch,
    pub base_push_constants: [u8; 128],
    pub view_address_patches: Vec<ViewAddressPatch>,
    pub heap_layout: ReplayHeapLayout,
    pub table_words: Vec<u32>,
    pub shifts: Vec<u32>,
    pub strides: Vec<u32>,
    pub root_tables: Vec<RootTableBuildPlan>,
    pub buffers: Vec<BufferUploadPlan>,
    pub textures: Vec<TextureUploadPlan>,
    pub image_views: Vec<ImageViewPlan>,
    pub set0_slots: Vec<Set0SlotBinding>,
    pub heap_samplers: Vec<HeapSamplerSlot>,
    pub static_samplers_stage0: Vec<StaticSampler>,
    pub static_samplers_ps: Vec<StaticSampler>,
    /// (input slot, buffer index, binding stride); stride 0 unless Diff proved the captured `vb_stride`.
    pub vertex_buffers: Vec<(u32, usize, u32)>,
    pub vertex_buffer_offsets: Vec<u64>,
    pub index_buffer: Option<(usize, bool)>,
    pub index_buffer_offset: u64,
    pub color_attachments: Vec<Option<AttachmentPlan>>,
    pub depth_attachment: Option<AttachmentPlan>,
    /// What the depth target holds before the draw, for one that reads it: the bytes of its view, packed as `pack_planes` does. Every run starts from them; else the target is cleared unless the run brings a start.
    pub own_depth: Option<Vec<u8>>,
    pub graphics_state: Option<DecodedGraphicsState>,
    pub captured_topology: u32,
    pub primitive_restart_enable: bool,
    pub viewport_extent: Option<[u32; 2]>,
    /// The captured viewport and scissor; `None` stands for the whole of `viewport_extent`, as older captures did not record them.
    pub raster_area: Option<super::raster_area::RasterArea>,
    /// Captured stencil reference and blend factor; None where the capture does not prove them.
    pub stencil_ref: Option<u32>,
    pub blend_constants: Option<[f32; 4]>,
    pub depth_bounds: Option<(f32, f32)>,
    /// Capture-site grouping key only; it never selects a pipeline record.
    pub pso_state_hash: u64,
    pub observable_outputs: Vec<ObservableOutputSpec>,
    pub guest: GuestProvenance,
    /// Set for a case under the records interface; the fields only the lists use are then empty.
    pub records: Option<Box<super::records::plan::RecordsForm>>,
    /// What the game's own words were held against, and what of them could not be; `None` for a recording that has none.
    pub recorded: Option<String>,
}

impl TranslatedStageModule {
    pub fn loops(&self) -> Loops {
        Loops { any: self.requirements.has_loop_backedge, reported: self.requirements.loop_report_store_emitted }
    }

    pub fn set_loops(&mut self, loops: Loops) {
        (self.requirements.has_loop_backedge, self.requirements.loop_report_store_emitted) = (loops.any, loops.reported);
    }
}

impl ReplayPlan {
    /// Whether a loop cut off at its limit would show in a run of the plan. In a program without a loop there is nothing to watch.
    pub fn loops_watched(&self) -> bool {
        self.stages.iter().map(TranslatedStageModule::loops).all(|loops| !loops.any || loops.reported)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaseExecutionResult {
    pub case_id: CaseId,
    pub target: TargetId,
    pub stage_waves: BTreeMap<StageRole, StageWaveEvidence>,
    pub output_blake3: String,
    pub total_output_bytes: u64,
    pub changed_from_baseline: bool,
    pub repeats_matched: bool,
    pub loop_report_zero: bool,
    pub faults_zero: bool,
    pub loop_report_instrumented: bool,
    /// [`ReplayPlan::recorded`].
    pub recorded: Option<String>,
}

/// Why an `NvObservation` row is accepted: the current `Exact` run of the case on the same device, equal to the golden, and for a row off the golden the typed rerun diffed against it.
#[derive(Clone, Debug, PartialEq)]
pub struct NvObservationEvidence {
    pub case_id: CaseId,
    pub target: TargetId,
    pub exact: CaseExecutionResult,
    /// `None` exactly when the row's digest equals the `Exact` golden.
    pub typed: Option<TypedNvObservation>,
}

/// The typed `NvObservation` rerun whose readback was diffed, with that execution's own fault, loop-cap and repeat status.
#[derive(Clone, Debug, PartialEq)]
pub struct TypedNvObservation {
    pub nvobs: CaseExecutionResult,
    pub diff: super::diff::TypedDiffSummary,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColdWarmProofResult {
    pub case_id: CaseId,
    pub target: TargetId,
    pub stage_combo: StageCombo,
    pub cold_blake3: String,
    pub warm_blake3: String,
    pub total_output_bytes: u64,
    pub changed_from_baseline: bool,
    pub cold_blob_bytes: usize,
    pub warm_blob_bytes: usize,
    pub warm_cache_hit_feedback: bool,
    pub empty_cache_negative_control_ok: bool,
    pub uuid_tamper_rejected: bool,
    pub stage_waves: BTreeMap<StageRole, StageWaveEvidence>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinnedFileManifest {
    pub byte_len: u64,
    pub sha256: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StrictLimitsManifest {
    pub max_compressed_bytes: u64,
    pub max_inflated_bytes: u64,
    pub max_retained_blob_bytes: u64,
    pub max_decoded_mem_bytes: u64,
    pub require_footer: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinnedInputsManifest {
    pub captures: BTreeMap<String, PinnedFileManifest>,
    pub shader_catalog: PinnedFileManifest,
    pub pipeline_catalog: PinnedFileManifest,
    pub strict_limits: StrictLimitsManifest,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdmissionSummaryManifest {
    pub total_samples: usize,
    pub admitted_by_stage_combo: BTreeMap<StageCombo, usize>,
    pub excluded_by_reason: BTreeMap<ExclusionReason, usize>,
}

impl AdmissionSummaryManifest {
    pub fn from_dispositions(dispositions: &BTreeMap<CaseId, SampleDisposition>) -> Self {
        let mut summary = Self {
            total_samples: dispositions.len(),
            ..Self::default()
        };
        for disposition in dispositions.values() {
            match disposition {
                SampleDisposition::Admitted { stage_combo, .. } => {
                    *summary.admitted_by_stage_combo.entry(*stage_combo).or_insert(0) += 1;
                }
                SampleDisposition::Excluded { reason } => {
                    *summary.excluded_by_reason.entry(*reason).or_insert(0) += 1;
                }
            }
        }
        summary
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GoldenTargetEntry {
    pub output_blake3: String,
    pub total_output_bytes: u64,
    pub stage_waves: BTreeMap<StageRole, StageWaveEvidence>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GoldenCaseEntry {
    pub stage_combo: StageCombo,
    pub targets: BTreeMap<TargetId, GoldenTargetEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GoldenManifest {
    pub schema_version: u32,
    pub pinned_inputs: PinnedInputsManifest,
    pub translation_switches: BTreeMap<String, Option<String>>,
    pub loop_report_instrumented: bool,
    pub loop_limit: u32,
    pub admission_summary: AdmissionSummaryManifest,
    pub dispositions: BTreeMap<CaseId, SampleDisposition>,
    pub cache_witness_ids: BTreeMap<StageCombo, CaseId>,
    pub cases: BTreeMap<CaseId, GoldenCaseEntry>,
}

impl GoldenManifest {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != GOLDEN_MANIFEST_SCHEMA_VERSION {
            return Err(format!(
                "golden manifest schema {} != expected {GOLDEN_MANIFEST_SCHEMA_VERSION}",
                self.schema_version
            ));
        }
        if !self.loop_report_instrumented {
            return Err("golden manifest was recorded without loop-report instrumentation".into());
        }
        let default_limit = vesuvite_shader::emit::DEFAULT_LOOP_LIMIT;
        if self.loop_limit != default_limit {
            return Err(format!(
                "golden manifest loop_limit {} != DEFAULT_LOOP_LIMIT {default_limit}",
                self.loop_limit
            ));
        }
        let expected_switches: BTreeSet<&str> = vesuvite_shader::SWITCHES.iter().copied().collect();
        let switches: BTreeSet<&str> = self.translation_switches.keys().map(String::as_str).collect();
        if switches != expected_switches {
            return Err(format!(
                "translation_switches keys {switches:?} != vesuvite_shader::SWITCHES {expected_switches:?}"
            ));
        }
        let summary = AdmissionSummaryManifest::from_dispositions(&self.dispositions);
        if summary != self.admission_summary {
            return Err(format!(
                "admission_summary {:?} disagrees with dispositions {summary:?}",
                self.admission_summary
            ));
        }
        for (id, disposition) in &self.dispositions {
            if let SampleDisposition::Admitted { .. } = disposition
                && !self.cases.contains_key(id)
            {
                return Err(format!("admitted case {id} has no golden entry"));
            }
        }
        for (id, case) in &self.cases {
            match self.dispositions.get(id) {
                Some(SampleDisposition::Admitted { stage_combo, .. })
                    if *stage_combo == case.stage_combo => {}
                other => {
                    return Err(format!(
                        "golden case {id} ({}) has disposition {other:?}",
                        case.stage_combo.as_str()
                    ));
                }
            }
            let targets: Vec<TargetId> = case.targets.keys().copied().collect();
            if targets != REQUIRED_TARGETS {
                return Err(format!(
                    "golden case {id} covers targets {targets:?}, expected {REQUIRED_TARGETS:?}"
                ));
            }
        }
        check_witnesses(&self.cache_witness_ids, &self.dispositions)?;
        for (combo, id) in &self.cache_witness_ids {
            match self.cases.get(id) {
                Some(case) if case.stage_combo == *combo => {}
                other => {
                    return Err(format!(
                        "cache witness {id} for {} has golden case {:?}",
                        combo.as_str(),
                        other.map(|c| c.stage_combo)
                    ));
                }
            }
        }
        let case_combos: BTreeSet<StageCombo> = self.cases.values().map(|c| c.stage_combo).collect();
        for combo in case_combos {
            if !self.cache_witness_ids.contains_key(&combo) {
                return Err(format!("stage combo {} has golden cases but no cache witness", combo.as_str()));
            }
        }
        Ok(())
    }

    pub fn to_json(&self) -> Result<String, String> {
        self.validate()?;
        let mut json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("serialize golden manifest: {e}"))?;
        json.push('\n');
        Ok(json)
    }

    pub fn from_json(json: &str) -> Result<Self, String> {
        let manifest: Self =
            serde_json::from_str(json).map_err(|e| format!("parse golden manifest: {e}"))?;
        manifest.validate()?;
        Ok(manifest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_ids_serialize_as_their_str_and_ordering_is_required_order() {
        for t in REQUIRED_TARGETS {
            assert_eq!(serde_json::to_string(&t).unwrap(), format!("\"{}\"", t.as_str()));
            assert_eq!(t.to_string(), t.as_str());
        }
        let mut sorted = REQUIRED_TARGETS;
        sorted.sort();
        assert_eq!(sorted, REQUIRED_TARGETS);
        assert_eq!(TargetId::RadvW64.expected_wave(), 64);
        assert_eq!(TargetId::Rtx4090W32.expected_wave(), 32);
        assert_eq!(TargetId::RadvW32.expected_wave(), 32);
    }

    #[test]
    fn stage_combo_str_matches_serde_and_roles_round_trip() {
        for c in StageCombo::ALL {
            assert_eq!(serde_json::to_string(&c).unwrap(), format!("\"{}\"", c.as_str()));
            let mut reversed = c.roles().to_vec();
            reversed.reverse();
            assert_eq!(StageCombo::from_roles(&reversed), Some(c));
        }
        assert_eq!(StageCombo::from_roles(&[StageRole::Vertex, StageRole::Geometry, StageRole::Pixel]), None);
        assert_eq!(StageCombo::from_roles(&[StageRole::Pixel, StageRole::Pixel]), None);
        assert_eq!(StageCombo::from_roles(&[]), None);
    }

    #[test]
    fn the_games_layout_has_both_limits_of_the_engine_and_room_for_the_views() {
        for layout in [ReplayHeapLayout::default(), ReplayHeapLayout::for_max_heap_slot(Some(10)).unwrap()] {
            let game = layout.as_the_game_on_a_4090();
            assert_eq!((game.title_limit, game.view_null, game.view_array_len()), (389_118, 524_287, 1 << 19));
            assert_eq!(game.has_resource_heap, layout.has_resource_heap);
            assert!(game.view_null - game.first_live_slot() >= layout.view_null - layout.first_live_slot(), "no case may lose a slot");
        }
        // A title that names a slot past the end keeps its own limit.
        assert_eq!(ReplayHeapLayout::for_max_heap_slot(Some(400_000)).unwrap().as_the_game_on_a_4090().title_limit, 400_001);
    }

    #[test]
    fn view_array_covers_view_null_index() {
        assert!(REPLAY_VIEW_NULL < REPLAY_VIEW_ARRAY_LEN);
        assert!(REPLAY_FIRST_LIVE_SLOT > REPLAY_LOOP_REPORT_SLOT);
        assert_eq!(REPLAY_LOOP_REPORT_BYTES, 65_536 * 16);
        assert!(vesuvite_shader::SWITCHES.contains(&ENV_LOOP_REPORT));
    }

    #[test]
    fn case_id_format() {
        let id = CaseId::new(
            "cap0",
            &[(ShaderStageKind::Vertex, 0xabc), (ShaderStageKind::Pixel, 0x1)],
            3,
        );
        assert_eq!(id.0, "cap0:vs.0000000000000abc+ps.0000000000000001#3");
        assert_eq!(serde_json::to_string(&id).unwrap(), format!("\"{}\"", id.0));
    }

    #[test]
    fn exclusion_reason_keys_round_trip_including_map_keys() {
        let all: Vec<ExclusionReason> = ExclusionReason::all().collect();
        assert_eq!(all.len(), 26 + 5);
        let keys: BTreeSet<String> = all.iter().map(|r| r.key()).collect();
        assert_eq!(keys.len(), all.len());
        let counts: BTreeMap<ExclusionReason, usize> =
            all.iter().enumerate().map(|(i, r)| (*r, i)).collect();
        let json = serde_json::to_string(&counts).unwrap();
        assert!(json.contains("\"missing_dynamic_state.blend_constants\""), "{json}");
        let back: BTreeMap<ExclusionReason, usize> = serde_json::from_str(&json).unwrap();
        assert_eq!(back, counts);
        assert!(serde_json::from_str::<ExclusionReason>("\"nope\"").is_err());
    }

    #[test]
    fn clear_depth_follows_compare_direction() {
        let mut g = DecodedGraphicsState::default();
        for (func, want) in [
            (D3D12_COMPARISON_FUNC_LESS, 1.0),
            (D3D12_COMPARISON_FUNC_LESS_EQUAL, 1.0),
            (D3D12_COMPARISON_FUNC_GREATER, 0.0),
            (D3D12_COMPARISON_FUNC_GREATER_EQUAL, 0.0),
            (8, 0.5),
        ] {
            g.depth_stencil.depth_func = func;
            assert_eq!(g.clear_depth_value(), want, "func {func}");
        }
    }

    fn candidate(id: &CaseId, combo: StageCombo) -> AdmittedSample {
        AdmittedSample {
            candidate: Stage1Candidate {
                case_id: id.clone(),
                capture_index: 0,
                capture_tag: "cap0".into(),
                capture_sample_ordinal: 0,
                pipeline_id: 1,
                stage_combo: combo,
                dispatch_kind: 1,
                stage_hashes: vec![(StageRole::Compute, 0x10)],
                quad_mask_needed: false,
                dual_src_blend: false,
                rect_list_gs_needed: false,
                graphics_state: None,
                viewport_extent: None,
                heap_layout: ReplayHeapLayout::default(),
            },
            validated_dispatch: ValidatedDispatch::ComputeDirect { groups: [1, 1, 1] },
            output_count: 1,
            resolved_depth_format_by_target: BTreeMap::new(),
        }
    }

    fn sample_dispositions() -> (CaseId, CaseId, BTreeMap<CaseId, SampleDisposition>) {
        let admitted = CaseId::new("cap0", &[(ShaderStageKind::Compute, 0x10)], 0);
        let excluded = CaseId::new("cap0", &[(ShaderStageKind::Compute, 0x11)], 0);
        let mut dispositions = BTreeMap::new();
        dispositions.insert(
            admitted.clone(),
            SampleDisposition::Admitted {
                stage_combo: StageCombo::Compute,
                dispatch_kind: "Dispatch".into(),
            },
        );
        dispositions.insert(
            excluded.clone(),
            SampleDisposition::Excluded {
                reason: ExclusionReason::MissingDynamicState(MissingDynamicStateKind::StencilRef),
            },
        );
        (admitted, excluded, dispositions)
    }

    #[test]
    fn frozen_plan_derives_counts_and_rejects_inconsistent_parts() {
        let (admitted, excluded, dispositions) = sample_dispositions();
        let witnesses = BTreeMap::from([(StageCombo::Compute, admitted.clone())]);
        let plan = FrozenCoveragePlan::from_parts(
            dispositions.clone(),
            vec![candidate(&admitted, StageCombo::Compute)],
            witnesses.clone(),
        )
        .unwrap();
        assert_eq!(plan.total_samples, 2);
        assert_eq!(
            plan.excluded_counts,
            BTreeMap::from([(
                ExclusionReason::MissingDynamicState(MissingDynamicStateKind::StencilRef),
                1
            )])
        );
        assert!(FrozenCoveragePlan::from_parts(dispositions.clone(), Vec::new(), witnesses.clone()).is_err());
        assert!(FrozenCoveragePlan::from_parts(
            dispositions.clone(),
            vec![candidate(&excluded, StageCombo::Compute)],
            BTreeMap::new(),
        )
        .is_err());
        assert!(FrozenCoveragePlan::from_parts(
            dispositions,
            vec![candidate(&admitted, StageCombo::Compute)],
            BTreeMap::from([(StageCombo::Compute, excluded)]),
        )
        .is_err());
    }

    fn sample_manifest() -> GoldenManifest {
        let (admitted, _, dispositions) = sample_dispositions();
        let wave = BTreeMap::from([(
            StageRole::Compute,
            StageWaveEvidence::Pinned { wave: 32, full_subgroups: true },
        )]);
        let targets = REQUIRED_TARGETS
            .into_iter()
            .map(|t| {
                (
                    t,
                    GoldenTargetEntry {
                        output_blake3: "ab".repeat(32),
                        total_output_bytes: 64,
                        stage_waves: wave.clone(),
                    },
                )
            })
            .collect();
        GoldenManifest {
            schema_version: GOLDEN_MANIFEST_SCHEMA_VERSION,
            pinned_inputs: PinnedInputsManifest {
                captures: BTreeMap::from([(
                    "cap0".to_owned(),
                    PinnedFileManifest { byte_len: 1, sha256: "00".repeat(32) },
                )]),
                shader_catalog: PinnedFileManifest { byte_len: 2, sha256: "11".repeat(32) },
                pipeline_catalog: PinnedFileManifest { byte_len: 3, sha256: "22".repeat(32) },
                strict_limits: StrictLimitsManifest {
                    max_compressed_bytes: 4,
                    max_inflated_bytes: 5,
                    max_retained_blob_bytes: 6,
                    max_decoded_mem_bytes: 7,
                    require_footer: true,
                },
            },
            translation_switches: vesuvite_shader::SWITCHES
                .iter()
                .map(|&s| (s.to_owned(), (s == ENV_LOOP_REPORT).then(|| "1".to_owned())))
                .collect(),
            loop_report_instrumented: true,
            loop_limit: vesuvite_shader::emit::DEFAULT_LOOP_LIMIT,
            admission_summary: AdmissionSummaryManifest::from_dispositions(&dispositions),
            cache_witness_ids: BTreeMap::from([(StageCombo::Compute, admitted.clone())]),
            cases: BTreeMap::from([(
                admitted,
                GoldenCaseEntry { stage_combo: StageCombo::Compute, targets },
            )]),
            dispositions,
        }
    }

    #[test]
    fn golden_manifest_json_round_trips_deterministically() {
        let manifest = sample_manifest();
        let json = manifest.to_json().unwrap();
        assert_eq!(manifest.to_json().unwrap(), json);
        let back = GoldenManifest::from_json(&json).unwrap();
        assert_eq!(back, manifest);
        assert!(json.contains("\"mode\": \"pinned\""), "{json}");
        assert!(json.contains("\"disposition\": \"excluded\""), "{json}");
    }

    #[test]
    fn golden_manifest_validate_rejects_drift() {
        let mut m = sample_manifest();
        m.admission_summary.total_samples += 1;
        assert!(m.validate().is_err());

        let mut m = sample_manifest();
        m.cases.values_mut().next().unwrap().targets.remove(&TargetId::RadvW32);
        assert!(m.validate().is_err());

        let mut m = sample_manifest();
        m.cases.clear();
        assert!(m.validate().is_err());

        let mut m = sample_manifest();
        m.translation_switches.remove(ENV_LOOP_REPORT);
        assert!(m.validate().is_err());

        let mut m = sample_manifest();
        m.schema_version += 1;
        assert!(m.validate().is_err());

        let json = sample_manifest().to_json().unwrap().replacen('{', "{\"extra\": 1,", 1);
        assert!(GoldenManifest::from_json(&json).is_err());
    }

    fn assert_validate_rejects(m: &GoldenManifest, needle: &str) {
        let err = m.validate().unwrap_err();
        assert!(err.contains(needle), "expected {needle:?} in {err}");
    }

    #[test]
    fn golden_manifest_validate_requires_instrumented_default_loop_limit() {
        let mut m = sample_manifest();
        m.loop_report_instrumented = false;
        assert_validate_rejects(&m, "without loop-report instrumentation");

        let mut m = sample_manifest();
        m.loop_limit = vesuvite_shader::emit::DEFAULT_LOOP_LIMIT + 1;
        assert_validate_rejects(&m, "!= DEFAULT_LOOP_LIMIT");
    }

    #[test]
    fn golden_manifest_validate_rejects_missing_foreign_and_wrong_combo_witnesses() {
        let mut m = sample_manifest();
        m.cache_witness_ids.clear();
        assert_validate_rejects(&m, "compute has golden cases but no cache witness");

        let mut m = sample_manifest();
        let foreign = CaseId::new("cap9", &[(ShaderStageKind::Compute, 0x99)], 0);
        m.cache_witness_ids.insert(StageCombo::Compute, foreign);
        assert_validate_rejects(&m, "cache witness cap9:cs.0000000000000099#0 for compute");

        let mut m = sample_manifest();
        let compute_case = m.cache_witness_ids[&StageCombo::Compute].clone();
        m.cache_witness_ids.insert(StageCombo::VertexPixel, compute_case);
        assert_validate_rejects(&m, "for vertex_pixel");

        let (_, excluded, _) = sample_dispositions();
        let mut m = sample_manifest();
        m.cache_witness_ids.insert(StageCombo::Compute, excluded);
        assert_validate_rejects(&m, "cache witness cap0:cs.0000000000000011#0 for compute");
    }

    fn parse_with(mode: ReplayMode, vars: &[(&str, &str)]) -> Result<ReplayEnvConfig, String> {
        let vars: BTreeMap<String, OsString> = vars.iter().map(|&(k, v)| (k.to_owned(), OsString::from(v))).collect();
        ReplayEnvConfig::parse_env(mode, |name| vars.get(name).cloned())
    }

    #[test]
    fn diff_env_requires_sweep_paths_and_parses_optional_knobs() {
        let cfg = parse_with(ReplayMode::Diff, &[(ENV_VEPROF_SWEEP, " a.veprof : b.veprof,c.veprof ")]).unwrap();
        assert_eq!(cfg.mode, ReplayMode::Diff);
        assert!(cfg.mode.is_diff() && !ReplayMode::Acceptance.is_diff());
        let paths: Vec<std::path::PathBuf> = ["a.veprof", "b.veprof", "c.veprof"].map(std::path::PathBuf::from).into();
        assert_eq!(cfg.sweep_paths, paths);
        assert_eq!(
            (cfg.census_only, cfg.diff_report_path.clone(), cfg.unpinned_max_gib, cfg.repeats, cfg.cold_warm_all),
            (false, None, None, ACCEPTANCE_REPEATS, false)
        );
        assert!(cfg.only_filters.is_empty());

        let cfg = parse_with(
            ReplayMode::Diff,
            &[
                (ENV_VEPROF_SWEEP, "a.veprof"),
                (ENV_VEPROF_CENSUS, "true"),
                (ENV_VEPROF_DIFF_REPORT, " out/report.json "),
                (ENV_VEPROF_READBACK_DUMP, " out/dump "),
                (ENV_VEPROF_UNPINNED_MAX_GIB, "4"),
                (ENV_VEPROF_ONLY, "x,y"),
                (ENV_VEPROF_REPEATS, "3"),
            ],
        )
        .unwrap();
        assert!(cfg.census_only);
        assert_eq!(cfg.diff_report_path, Some(std::path::PathBuf::from("out/report.json")));
        assert_eq!(cfg.readback_dump, Some(std::path::PathBuf::from("out/dump")));
        assert_eq!(cfg.unpinned_max_gib, Some(4));
        assert_eq!((cfg.only_filters, cfg.repeats), (vec!["x".to_owned(), "y".to_owned()], 3));
        assert_eq!(
            parse_with(ReplayMode::Diff, &[(ENV_VEPROF_SWEEP, "a"), (ENV_VEPROF_UNPINNED_MAX_GIB, "1")])
                .unwrap()
                .unpinned_max_gib,
            Some(1)
        );
        assert_eq!(
            parse_with(ReplayMode::Diff, &[(ENV_VEPROF_SWEEP, "a"), (ENV_VEPROF_UNPINNED_MAX_GIB, "16")])
                .unwrap()
                .unpinned_max_gib,
            Some(16)
        );
        for census in ["0", "false"] {
            assert!(!parse_with(ReplayMode::Diff, &[(ENV_VEPROF_SWEEP, "a"), (ENV_VEPROF_CENSUS, census)]).unwrap().census_only);
        }
        assert!(parse_with(ReplayMode::Diff, &[(ENV_VEPROF_SWEEP, "a"), (ENV_VEPROF_CENSUS, "1")]).unwrap().census_only);
    }

    #[test]
    fn diff_env_rejects_bad_and_foreign_knobs() {
        let err = |vars: &[(&str, &str)], needle: &str| {
            let e = parse_with(ReplayMode::Diff, vars).unwrap_err();
            assert!(e.contains(needle), "expected {needle:?} in {e}");
        };
        err(&[], ENV_VEPROF_SWEEP);
        err(&[(ENV_VEPROF_SWEEP, "  ")], ENV_VEPROF_SWEEP);
        err(&[(ENV_VEPROF_SWEEP, "a::b")], "empty path token");
        err(&[(ENV_VEPROF_SWEEP, "a,b, a")], "repeats path");
        err(&[(ENV_VEPROF_SWEEP, "a"), (ENV_VEPROF_UPDATE_GOLDEN, "")], ENV_VEPROF_UPDATE_GOLDEN);
        err(&[(ENV_VEPROF_SWEEP, "a"), (ENV_VEPROF_COLD_WARM, "all")], ENV_VEPROF_COLD_WARM);
        err(&[(ENV_VEPROF_SWEEP, "a"), (ENV_VEPROF_CENSUS, "yes")], ENV_VEPROF_CENSUS);
        err(&[(ENV_VEPROF_SWEEP, "a"), (ENV_VEPROF_DIFF_REPORT, " ")], ENV_VEPROF_DIFF_REPORT);
        err(&[(ENV_VEPROF_SWEEP, "a"), (ENV_VEPROF_READBACK_DUMP, "")], ENV_VEPROF_READBACK_DUMP);
        err(&[(ENV_VEPROF_SWEEP, "a"), (ENV_VEPROF_REPLAY_OVERRIDE, "o")], ENV_VEPROF_READBACK_DUMP);
        let with_dump = [(ENV_VEPROF_SWEEP, "a"), (ENV_VEPROF_REPLAY_OVERRIDE, "o"), (ENV_VEPROF_READBACK_DUMP, "d")];
        assert_eq!(parse_with(ReplayMode::Diff, &with_dump).unwrap().replay_override, Some(std::path::PathBuf::from("o")));
        err(&[&with_dump[..], &[(ENV_VEPROF_DIFF_REPORT, "r")]].concat(), ENV_VEPROF_DIFF_REPORT);
        for bad in ["", "0", "17", " 4", "four"] {
            err(&[(ENV_VEPROF_SWEEP, "a"), (ENV_VEPROF_UNPINNED_MAX_GIB, bad)], ENV_VEPROF_UNPINNED_MAX_GIB);
        }
        err(&[(ENV_VEPROF_SWEEP, "a"), (ENV_VEPROF_REPEATS, "0")], ENV_VEPROF_REPEATS);
        err(&[(ENV_VEPROF_SWEEP, "a"), (ENV_VEPROF_ONLY, "x,,y")], ENV_VEPROF_ONLY);
    }

    #[test]
    fn diff_knobs_fail_closed_outside_diff_mode() {
        for name in DIFF_ONLY_ENV_VARS {
            assert!(DEV_ONLY_ENV_VARS.contains(&name));
            for mode in [ReplayMode::Acceptance, ReplayMode::UpdateGolden] {
                let e = parse_with(mode, &[(ENV_LOOP_REPORT, "1"), (name, "")]).unwrap_err();
                assert!(e.contains(name), "{mode:?}: {e}");
            }
            let e = parse_with(ReplayMode::Dev, &[(name, "1")]).unwrap_err();
            assert!(e.contains(name) && e.contains("veprof_replay_diff"), "{e}");
        }
        let dev = parse_with(ReplayMode::Dev, &[]).unwrap();
        assert_eq!((dev.sweep_paths.len(), dev.census_only, dev.diff_report_path, dev.unpinned_max_gib), (0, false, None, None));
        let acc = parse_with(ReplayMode::Acceptance, &[(ENV_LOOP_REPORT, "1")]).unwrap();
        assert_eq!((acc.sweep_paths.len(), acc.census_only, acc.diff_report_path, acc.unpinned_max_gib), (0, false, None, None));
    }

    #[test]
    fn cache_blob_error_display_names_both_uuids() {
        let err = CacheBlobError::UuidMismatch { expected: [0x11; 16], actual: [0xab; 16] };
        assert_eq!(
            err.to_string(),
            format!("pipeline cache blob UUID {} != device UUID {}", "ab".repeat(16), "11".repeat(16))
        );
        assert_eq!(
            CacheBlobError::TooLarge { len: 9, max: 8 }.to_string(),
            "pipeline cache blob is 9 bytes, over the 8-byte ceiling"
        );
    }

    #[test]
    fn buffer_slice_and_image_view_plan_defaults() {
        let empty = Set0SlotBinding::default();
        assert_eq!(empty.storage_buf_slice(), None);
        assert_eq!((empty.sampled_view_idx, empty.storage_view_idx), (None, None));
        let bound = Set0SlotBinding {
            slot: 7,
            storage_buf_idx: Some(2),
            storage_buf_offset: 64,
            storage_buf_len: 128,
            sampled_view_idx: Some(0),
            storage_view_idx: Some(1),
            ..Set0SlotBinding::default()
        };
        let slice = bound.storage_buf_slice().unwrap();
        assert_eq!((slice.buf_idx, slice.byte_offset, slice.byte_len), (2, 64, 128));
        let view = ImageViewPlan {
            tex_idx: 1,
            view_type_raw: vk::ImageViewType::TYPE_2D.as_raw(),
            vk_format_raw: vk::Format::R32_SFLOAT.as_raw(),
            aspect_mask: vk::ImageAspectFlags::COLOR.as_raw(),
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
            swizzle: [0; 4],
        };
        assert_eq!(
            (
                view.tex_idx,
                view.view_type_raw,
                view.vk_format_raw,
                view.aspect_mask,
                view.base_mip_level,
                view.level_count,
                view.base_array_layer,
                view.layer_count,
            ),
            (
                1,
                vk::ImageViewType::TYPE_2D.as_raw(),
                vk::Format::R32_SFLOAT.as_raw(),
                vk::ImageAspectFlags::COLOR.as_raw(),
                0,
                1,
                0,
                1,
            )
        );
        let patch = ViewAddressPatch {
            role: StageRole::Compute,
            dword_index: 0,
            buf_idx: 0,
            byte_offset: 32,
            hi: false,
        };
        assert_eq!(patch.byte_offset, 32);
        let rt = RootTableBuildPlan {
            stage: StageRole::Compute,
            rtas_zero: true,
            spilled_user_data: None,
            root_desc_buf_indices: vec![Some(0)],
            root_desc_buf_offsets: vec![16],
        };
        assert_eq!(rt.root_desc_buf_offsets, vec![16]);
        let tex = TextureUploadPlan {
            key: "t".into(),
            vk_format_raw: vk::Format::D32_SFLOAT.as_raw(),
            image_type_dim: 2,
            view_type_raw: vk::ImageViewType::TYPE_2D.as_raw(),
            base_width: 4,
            base_height: 4,
            base_depth: 1,
            mip_levels: 1,
            array_layers: 1,
            cube_compatible: false,
            writable_uav: false,
            sampled_twin: false,
            mutable_view_formats: vec![vk::Format::R32_SFLOAT.as_raw()],
            d24_unorm_to_f32: true,
            subresources: Vec::new(),
        };
        assert_eq!(tex.mutable_view_formats, vec![vk::Format::R32_SFLOAT.as_raw()]);
        assert!(tex.d24_unorm_to_f32);
    }
}

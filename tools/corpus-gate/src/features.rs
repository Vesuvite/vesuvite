use crate::parity::{
    BorrowedModule, FeatureProfile, GateId, Issue, ReplacementArtifact, Severity, repl_feat_key,
    stage_name,
};
use crate::spirv::{ExecutionModeDecl, ModuleIndex, SpvConst, SpvType};
use vesuvite_shader::HwStage;
use vesuvite_shader::emit_spirv::{SpirvMeshInfo, SpirvOptions};
use vesuvite_shader::emit_spirv::types::{cap, exec_mode, exec_model, op, storage};
use std::collections::{HashMap, HashSet};

const CAP_TESSELLATION_POINT_SIZE: u32 = 23;
const CAP_GEOMETRY_POINT_SIZE: u32 = 24;
const CAP_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 28;
const CAP_MULTI_VIEWPORT: u32 = 57;
const CAP_GROUP_NON_UNIFORM_CLUSTERED: u32 = 67;
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
const CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4434;
const CAP_STORAGE_BUFFER_8BIT_ACCESS: u32 = 4438;
const CAP_UNIFORM_AND_STORAGE_BUFFER_8BIT_ACCESS: u32 = 4439;
const CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5306;
const CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5288;
const CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR: u32 = 5350;
const CAP_FRAGMENT_SHADER_SAMPLE_INTERLOCK_EXT: u32 = 5363;
const CAP_DENORM_PRESERVE: u32 = 4464;
const CAP_DENORM_FLUSH_TO_ZERO: u32 = 4465;
const CAP_ROUNDING_MODE_RTE: u32 = 4467;
const CAP_RAY_TRAVERSAL_PRIMITIVE_CULLING_KHR: u32 = 4478;

const EXEC_MODE_LOCAL_SIZE_ID: u32 = 38;
const EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5289;
const EXEC_MODE_DERIVATIVE_GROUP_LINEAR_KHR: u32 = 5290;
const EXEC_MODE_SAMPLE_INTERLOCK_ORDERED_EXT: u32 = 5368;
const EXEC_MODE_SAMPLE_INTERLOCK_UNORDERED_EXT: u32 = 5369;
const EXEC_MODE_DENORM_PRESERVE: u32 = 4459;
const EXEC_MODE_DENORM_FLUSH_TO_ZERO: u32 = 4460;
const EXEC_MODE_ROUNDING_MODE_RTE: u32 = 4462;

const EXT_MAXIMAL_RECONVERGENCE: &str = "SPV_KHR_maximal_reconvergence";
const EXT_SUBGROUP_UNIFORM_CF: &str = "SPV_KHR_shader_subgroup_uniform_control_flow";
const EXT_RAY_QUERY: &str = "SPV_KHR_ray_query";
const EXT_MESH_SHADER: &str = "SPV_EXT_mesh_shader";
const EXT_FRAGMENT_BARYCENTRIC: &str = "SPV_KHR_fragment_shader_barycentric";
const EXT_FRAGMENT_INTERLOCK: &str = "SPV_EXT_fragment_shader_interlock";
const EXT_SHADER_IMAGE_INT64: &str = "SPV_EXT_shader_image_int64";
const EXT_COMPUTE_SHADER_DERIVATIVES: &str = "SPV_KHR_compute_shader_derivatives";
const EXT_QUAD_CONTROL: &str = "SPV_KHR_quad_control";

const CORE_PROMOTED_EXTENSIONS: &[&str] = &[
    "SPV_KHR_vulkan_memory_model",
    "SPV_KHR_physical_storage_buffer",
    "SPV_EXT_descriptor_indexing",
    "SPV_KHR_shader_draw_parameters",
    "SPV_EXT_demote_to_helper_invocation",
];

struct IssueSink {
    sub_gate: &'static str,
    key: String,
    title_be: u64,
    digest_le: Option<u64>,
    wave: Option<u32>,
    stage: HwStage,
    issues: Vec<Issue>,
}

impl IssueSink {
    fn for_module(m: &BorrowedModule<'_>) -> Self {
        Self {
            sub_gate: "g2_module_features",
            key: m.key.canonical_key(),
            title_be: m.key.id.title_be,
            digest_le: Some(m.key.id.digest_le),
            wave: Some(m.key.wave),
            stage: m.stage,
            issues: Vec::new(),
        }
    }

    fn for_replacement(artifact: &ReplacementArtifact, profile: &FeatureProfile) -> Self {
        Self {
            sub_gate: "g2_replacement_features",
            key: repl_feat_key(&artifact.variant, artifact.title_be, artifact.stage),
            title_be: artifact.title_be,
            digest_le: None,
            wave: Some(profile.host_wave),
            stage: artifact.stage,
            issues: Vec::new(),
        }
    }

    fn push(&mut self, code: &'static str, message: impl Into<String>) {
        self.issues.push(Issue {
            gate: GateId::G2Features,
            sub_gate: Some(self.sub_gate.to_string()),
            code: code.to_string(),
            severity: Severity::Error,
            key: Some(self.key.clone()),
            title_be: Some(self.title_be),
            digest_le: self.digest_le,
            wave: self.wave,
            stage: Some(self.stage),
            message: message.into(),
        });
    }
}

struct InspectParams<'a> {
    stage: HwStage,
    profile: &'a FeatureProfile,
    index: &'a ModuleIndex<'a>,
    is_replacement: bool,
    maximal_reconvergence_required: bool,
    quad_control_allowed: bool,
    expected_workgroup_size: Option<[u32; 3]>,
    expected_mesh_info: Option<SpirvMeshInfo>,
    required_subgroup_size: Option<u32>,
    fc: FloatControlAdmission,
}

/// Per-width float-control admissions: the profile's device features intersected with the emitter's selected float profile.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct FloatControlAdmission {
    allow_szinp_16: bool,
    allow_szinp_32: bool,
    allow_szinp_64: bool,
    allow_rte_16: bool,
    allow_rte_32: bool,
    allow_rte_64: bool,
    allow_denorm_preserve_16: bool,
    allow_denorm_preserve_32: bool,
    allow_denorm_preserve_64: bool,
    allow_denorm_ftz_32: bool,
}

impl FloatControlAdmission {
    fn new(profile: &FeatureProfile, options: Option<&SpirvOptions>) -> Self {
        let native_half = options.is_some_and(|o| o.native_half);
        let ftz32 = options.is_some_and(|o| o.ftz32);
        let preserve32 = options.is_some_and(|o| o.preserve32);
        let fc_32_only = options.is_some_and(|o| o.float_controls_32_only);
        let f16_ok = profile.shader_float16 && native_half;
        let f64_mirror_ok = profile.shader_float64 && native_half && fc_32_only;
        let szinp = profile.shader_signed_zero_inf_nan_preserve_float32;
        let rte = profile.shader_rounding_mode_rte_float32;
        Self {
            allow_szinp_16: szinp && f16_ok,
            allow_szinp_32: szinp,
            allow_szinp_64: szinp && f64_mirror_ok,
            allow_rte_16: rte && f16_ok,
            allow_rte_32: rte,
            allow_rte_64: rte && f64_mirror_ok,
            allow_denorm_preserve_16: f16_ok,
            allow_denorm_preserve_32: preserve32,
            allow_denorm_preserve_64: f64_mirror_ok,
            allow_denorm_ftz_32: ftz32,
        }
    }

    fn any_szinp(self) -> bool {
        self.allow_szinp_16 || self.allow_szinp_32 || self.allow_szinp_64
    }

    fn any_rte(self) -> bool {
        self.allow_rte_16 || self.allow_rte_32 || self.allow_rte_64
    }

    fn any_denorm_preserve(self) -> bool {
        self.allow_denorm_preserve_16 || self.allow_denorm_preserve_32 || self.allow_denorm_preserve_64
    }

    fn any_denorm_ftz(self) -> bool {
        self.allow_denorm_ftz_32
    }

    fn szinp_width(self, width: u32) -> bool {
        Self::by_width(width, self.allow_szinp_16, self.allow_szinp_32, self.allow_szinp_64)
    }

    fn rte_width(self, width: u32) -> bool {
        Self::by_width(width, self.allow_rte_16, self.allow_rte_32, self.allow_rte_64)
    }

    fn denorm_preserve_width(self, width: u32) -> bool {
        Self::by_width(width, self.allow_denorm_preserve_16, self.allow_denorm_preserve_32, self.allow_denorm_preserve_64)
    }

    fn denorm_ftz_width(self, width: u32) -> bool {
        Self::by_width(width, false, self.allow_denorm_ftz_32, false)
    }

    const fn by_width(width: u32, w16: bool, w32: bool, w64: bool) -> bool {
        match width {
            16 => w16,
            32 => w32,
            64 => w64,
            _ => false,
        }
    }
}

pub fn inspect_module(m: &BorrowedModule<'_>) -> Vec<Issue> {
    let mut sink = IssueSink::for_module(m);
    let params = InspectParams {
        stage: m.stage,
        profile: m.profile,
        index: m.index,
        is_replacement: m.is_replacement,
        maximal_reconvergence_required: m.options.maximal_reconvergence,
        quad_control_allowed: m.options.quad_control,
        expected_workgroup_size: m.shader.workgroup_size,
        expected_mesh_info: m.shader.mesh_info,
        required_subgroup_size: m.shader.required_subgroup_size,
        fc: FloatControlAdmission::new(m.profile, Some(m.options)),
    };
    inspect_common(&params, &mut sink);
    sink.issues
}

pub fn inspect_replacement(
    artifact: &ReplacementArtifact,
    index: &ModuleIndex<'_>,
    profile: &FeatureProfile,
) -> Vec<Issue> {
    let mut sink = IssueSink::for_replacement(artifact, profile);
    let params = InspectParams {
        stage: artifact.stage,
        profile,
        index,
        is_replacement: true,
        maximal_reconvergence_required: false,
        quad_control_allowed: profile.shader_quad_control && profile.shader_maximal_reconvergence,
        expected_workgroup_size: None,
        expected_mesh_info: None,
        required_subgroup_size: None,
        fc: FloatControlAdmission::new(profile, None),
    };
    inspect_common(&params, &mut sink);
    let words = if artifact.remapped_words.is_empty() { index.words() } else { &artifact.remapped_words };
    check_replacement_formatless_caps(words, profile, &mut sink);
    sink.issues
}

fn inspect_common(p: &InspectParams<'_>, sink: &mut IssueSink) {
    let caps: HashSet<u32> = p.index.capabilities.iter().map(|c| c.capability).collect();
    let exts: HashSet<&str> = p.index.extensions.iter().map(|e| e.name.as_str()).collect();

    check_capabilities(p, &caps, &exts, sink);
    check_int64_atomics(p, &caps, &exts, sink);
    check_extensions(p, &exts, sink);
    let ep_info = check_entry_points_and_modes(p, &exts, sink);
    check_f14(p, &exts, &ep_info, sink);
    check_quad_control(p, &caps, &exts, &ep_info, sink);
    check_f15(p, &ep_info, sink);
}

enum CapAdmission {
    Admitted,
    Denied(&'static str),
    Unknown,
}

fn evaluate_capability(
    cap_id: u32,
    stage: HwStage,
    profile: &FeatureProfile,
    fc: FloatControlAdmission,
) -> CapAdmission {
    let gate = |ok: bool, name: &'static str| {
        if ok { CapAdmission::Admitted } else { CapAdmission::Denied(name) }
    };
    let subgroup = |op_ok: bool, name: &'static str| {
        if profile.supports_subgroup_stage(stage) && op_ok {
            CapAdmission::Admitted
        } else {
            CapAdmission::Denied(name)
        }
    };
    match cap_id {
        cap::SHADER
        | cap::SAMPLED_1D
        | cap::IMAGE_1D
        | cap::SAMPLED_BUFFER
        | cap::IMAGE_BUFFER
        | cap::IMAGE_QUERY
        | cap::DERIVATIVE_CONTROL => CapAdmission::Admitted,
        cap::GEOMETRY => gate(profile.geometry_shader, "geometry_shader"),
        cap::FLOAT16 => gate(profile.shader_float16, "shader_float16"),
        cap::FLOAT64 => gate(profile.shader_float64, "shader_float64"),
        cap::INT64 => gate(profile.shader_int64, "shader_int64"),
        cap::INT64_ATOMICS => CapAdmission::Admitted,
        cap::INT16 => gate(profile.shader_int16, "shader_int16"),
        CAP_TESSELLATION_POINT_SIZE => gate(profile.tessellation_point_size, "tessellation_point_size"),
        CAP_GEOMETRY_POINT_SIZE => gate(profile.geometry_point_size, "geometry_point_size"),
        cap::IMAGE_GATHER_EXTENDED => gate(profile.shader_image_gather_extended, "shader_image_gather_extended"),
        cap::STORAGE_IMAGE_MULTISAMPLE | cap::IMAGE_MS_ARRAY => {
            gate(profile.shader_storage_image_multisample, "shader_storage_image_multisample")
        }
        CAP_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING => gate(
            profile.shader_uniform_buffer_array_dynamic_indexing,
            "shader_uniform_buffer_array_dynamic_indexing",
        ),
        cap::SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING => gate(
            profile.shader_sampled_image_array_dynamic_indexing,
            "shader_sampled_image_array_dynamic_indexing",
        ),
        cap::STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING => gate(
            profile.shader_storage_buffer_array_dynamic_indexing,
            "shader_storage_buffer_array_dynamic_indexing",
        ),
        cap::STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING => gate(
            profile.shader_storage_image_array_dynamic_indexing,
            "shader_storage_image_array_dynamic_indexing",
        ),
        cap::CLIP_DISTANCE => gate(profile.shader_clip_distance, "shader_clip_distance"),
        cap::CULL_DISTANCE => gate(profile.shader_cull_distance, "shader_cull_distance"),
        cap::IMAGE_CUBE_ARRAY | cap::SAMPLED_CUBE_ARRAY => gate(profile.image_cube_array, "image_cube_array"),
        cap::SAMPLE_RATE_SHADING => gate(profile.sample_rate_shading, "sample_rate_shading"),
        cap::INT8 => gate(profile.shader_int8, "shader_int8"),
        cap::MIN_LOD => gate(profile.shader_resource_min_lod, "shader_resource_min_lod"),
        cap::STORAGE_IMAGE_EXTENDED_FORMATS => {
            gate(profile.shader_storage_image_extended_formats, "shader_storage_image_extended_formats")
        }
        cap::INTERPOLATION_FUNCTION => gate(profile.interpolation_function, "interpolation_function"),
        cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT => {
            gate(profile.storage_image_read_without_format, "storage_image_read_without_format")
        }
        cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT => {
            gate(profile.storage_image_write_without_format, "storage_image_write_without_format")
        }
        CAP_MULTI_VIEWPORT => gate(profile.multi_viewport, "multi_viewport"),
        cap::GROUP_NON_UNIFORM => subgroup(profile.subgroup_ops.basic, "subgroup_ops.basic+stage"),
        cap::GROUP_NON_UNIFORM_VOTE => subgroup(profile.subgroup_ops.vote, "subgroup_ops.vote+stage"),
        cap::GROUP_NON_UNIFORM_ARITHMETIC => {
            subgroup(profile.subgroup_ops.arithmetic, "subgroup_ops.arithmetic+stage")
        }
        cap::GROUP_NON_UNIFORM_BALLOT => subgroup(profile.subgroup_ops.ballot, "subgroup_ops.ballot+stage"),
        cap::GROUP_NON_UNIFORM_SHUFFLE => subgroup(profile.subgroup_ops.shuffle, "subgroup_ops.shuffle+stage"),
        cap::GROUP_NON_UNIFORM_SHUFFLE_RELATIVE => {
            subgroup(profile.subgroup_ops.shuffle_relative, "subgroup_ops.shuffle_relative+stage")
        }
        CAP_GROUP_NON_UNIFORM_CLUSTERED => {
            subgroup(profile.subgroup_ops.clustered, "subgroup_ops.clustered+stage")
        }
        cap::GROUP_NON_UNIFORM_QUAD => subgroup(profile.subgroup_ops.quad, "subgroup_ops.quad+stage"),
        cap::SHADER_LAYER => gate(profile.shader_output_layer, "shader_output_layer"),
        cap::SHADER_VIEWPORT_INDEX => gate(profile.shader_output_viewport_index, "shader_output_viewport_index"),
        cap::DRAW_PARAMETERS => gate(profile.shader_draw_parameters, "shader_draw_parameters"),
        CAP_STORAGE_BUFFER_16BIT_ACCESS => gate(profile.storage_buffer_16bit, "storage_buffer_16bit"),
        CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS => {
            gate(profile.uniform_and_storage_buffer_16bit, "uniform_and_storage_buffer_16bit")
        }
        CAP_STORAGE_BUFFER_8BIT_ACCESS => gate(profile.storage_buffer_8bit, "storage_buffer_8bit"),
        CAP_UNIFORM_AND_STORAGE_BUFFER_8BIT_ACCESS => {
            gate(profile.uniform_and_storage_buffer_8bit, "uniform_and_storage_buffer_8bit")
        }
        cap::SIGNED_ZERO_INF_NAN_PRESERVE => {
            gate(fc.any_szinp(), "shader_signed_zero_inf_nan_preserve_float32")
        }
        CAP_ROUNDING_MODE_RTE => gate(fc.any_rte(), "shader_rounding_mode_rte_float32"),
        CAP_DENORM_PRESERVE => gate(fc.any_denorm_preserve(), "denorm_preserve"),
        CAP_DENORM_FLUSH_TO_ZERO => gate(fc.any_denorm_ftz(), "denorm_flush_to_zero"),
        cap::RAY_QUERY_KHR | CAP_RAY_TRAVERSAL_PRIMITIVE_CULLING_KHR => gate(profile.ray_query, "ray_query"),
        cap::STENCIL_EXPORT_EXT => gate(profile.shader_stencil_export, "shader_stencil_export"),
        cap::INT64_IMAGE_EXT => gate(profile.shader_image_int64_atomics, "shader_image_int64_atomics"),
        cap::MESH_SHADING_EXT => gate(profile.mesh_shader, "mesh_shader"),
        cap::FRAGMENT_BARYCENTRIC_KHR => {
            gate(profile.fragment_shader_barycentric, "fragment_shader_barycentric")
        }
        cap::SHADER_NON_UNIFORM => gate(profile.descriptor_indexing, "descriptor_indexing"),
        cap::RUNTIME_DESCRIPTOR_ARRAY => gate(profile.runtime_descriptor_array, "runtime_descriptor_array"),
        cap::UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING => gate(
            profile.shader_uniform_texel_buffer_array_dynamic_indexing,
            "shader_uniform_texel_buffer_array_dynamic_indexing",
        ),
        cap::STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING => gate(
            profile.shader_storage_texel_buffer_array_dynamic_indexing,
            "shader_storage_texel_buffer_array_dynamic_indexing",
        ),
        CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING => gate(
            profile.shader_uniform_buffer_array_non_uniform_indexing,
            "shader_uniform_buffer_array_non_uniform_indexing",
        ),
        cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING => gate(
            profile.shader_sampled_image_array_non_uniform_indexing,
            "shader_sampled_image_array_non_uniform_indexing",
        ),
        cap::STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING => gate(
            profile.shader_storage_buffer_array_non_uniform_indexing,
            "shader_storage_buffer_array_non_uniform_indexing",
        ),
        cap::STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING => gate(
            profile.shader_storage_image_array_non_uniform_indexing,
            "shader_storage_image_array_non_uniform_indexing",
        ),
        cap::UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING => gate(
            profile.shader_uniform_texel_buffer_array_non_uniform_indexing,
            "shader_uniform_texel_buffer_array_non_uniform_indexing",
        ),
        cap::STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING => gate(
            profile.shader_storage_texel_buffer_array_non_uniform_indexing,
            "shader_storage_texel_buffer_array_non_uniform_indexing",
        ),
        cap::VULKAN_MEMORY_MODEL => gate(profile.vulkan_memory_model, "vulkan_memory_model"),
        cap::VULKAN_MEMORY_MODEL_DEVICE_SCOPE => {
            gate(profile.vulkan_memory_model_device_scope, "vulkan_memory_model_device_scope")
        }
        cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES => gate(profile.buffer_device_address, "buffer_device_address"),
        CAP_FRAGMENT_SHADER_SAMPLE_INTERLOCK_EXT => {
            gate(profile.fragment_shader_sample_interlock, "fragment_shader_sample_interlock")
        }
        cap::FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT => {
            gate(profile.fragment_shader_pixel_interlock, "fragment_shader_pixel_interlock")
        }
        cap::DEMOTE_TO_HELPER_INVOCATION => {
            gate(profile.shader_demote_to_helper_invocation, "shader_demote_to_helper_invocation")
        }
        CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR => {
            gate(profile.compute_derivative_group_quads, "compute_derivative_group_quads")
        }
        CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR => {
            gate(profile.compute_derivative_group_linear, "compute_derivative_group_linear")
        }
        cap::QUAD_CONTROL_KHR => gate(
            profile.shader_quad_control && profile.shader_maximal_reconvergence,
            "shader_quad_control+shader_maximal_reconvergence",
        ),
        _ => CapAdmission::Unknown,
    }
}

fn check_capabilities(
    p: &InspectParams<'_>,
    caps: &HashSet<u32>,
    exts: &HashSet<&str>,
    sink: &mut IssueSink,
) {
    let mut seen = HashSet::new();
    for decl in &p.index.capabilities {
        if !seen.insert(decl.capability) {
            continue;
        }
        match evaluate_capability(decl.capability, p.stage, p.profile, p.fc) {
            CapAdmission::Admitted => {}
            CapAdmission::Denied(feature) => {
                sink.push(
                    "capability_not_admitted",
                    format!(
                        "OpCapability {} denied by profile {} (requires {feature} on stage {})",
                        decl.capability,
                        p.profile.id,
                        stage_name(p.stage)
                    ),
                );
            }
            CapAdmission::Unknown => {
                sink.push(
                    "unknown_capability",
                    format!("OpCapability {} is outside the closed capability table", decl.capability),
                );
            }
        }
    }
    if caps.contains(&cap::INT64_IMAGE_EXT) && !exts.contains(EXT_SHADER_IMAGE_INT64) {
        sink.push(
            "int64_image_missing_extension",
            format!("OpCapability Int64ImageEXT ({}) requires OpExtension {EXT_SHADER_IMAGE_INT64}", cap::INT64_IMAGE_EXT),
        );
    }
    if (caps.contains(&CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR)
        || caps.contains(&CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR))
        && !exts.contains(EXT_COMPUTE_SHADER_DERIVATIVES)
    {
        sink.push(
            "compute_shader_derivatives_missing_extension",
            format!(
                "OpCapability ComputeDerivativeGroupQuadsKHR/LinearKHR requires OpExtension {EXT_COMPUTE_SHADER_DERIVATIVES}"
            ),
        );
    }
}

fn atomic_pointer_operand(opcode: u16, operands: &[u32]) -> Option<u32> {
    match opcode {
        op::ATOMIC_STORE | op::ATOMIC_FLAG_CLEAR => operands.first().copied(),
        _ => operands.get(2).copied(),
    }
}

fn check_int64_atomics(
    p: &InspectParams<'_>,
    caps: &HashSet<u32>,
    exts: &HashSet<&str>,
    sink: &mut IssueSink,
) {
    let has_cap = caps.contains(&cap::INT64_ATOMICS);
    let mut int64_atomic_uses = 0usize;
    let mut reported_buf = false;
    let mut reported_shared = false;
    let mut reported_img_feat = false;
    let mut reported_img_cap = false;
    let mut reported_img_ext = false;

    for inst in &p.index.instructions {
        if !op::is_atomic(inst.opcode) {
            continue;
        }
        let Some(ptr_id) = atomic_pointer_operand(inst.opcode, inst.operands) else {
            sink.push(
                "int64_atomic_malformed",
                format!("word {}: atomic opcode {} missing pointer operand", inst.word_offset, inst.opcode),
            );
            continue;
        };
        let Some((sc, pointee_ty)) = p.index.value_pointer_info(ptr_id) else {
            let is_known_non_i64 = inst.opcode != op::ATOMIC_STORE
                && inst.opcode != op::ATOMIC_FLAG_CLEAR
                && inst
                    .operands
                    .first()
                    .and_then(|&ty| p.index.type_of(ty))
                    .is_some_and(|ty| !matches!(ty, SpvType::Int { width: 64, .. }));
            if has_cap || !is_known_non_i64 {
                sink.push(
                    "int64_atomic_unresolved_pointer",
                    format!(
                        "word {}: atomic opcode {} pointer %{ptr_id} has unresolved pointer type",
                        inst.word_offset, inst.opcode
                    ),
                );
            }
            continue;
        };
        if !matches!(p.index.type_of(pointee_ty), Some(SpvType::Int { width: 64, .. })) {
            continue;
        }
        int64_atomic_uses += 1;
        match sc {
            storage::STORAGE_BUFFER | storage::PHYSICAL_STORAGE_BUFFER => {
                if !p.profile.shader_buffer_int64_atomics && !reported_buf {
                    reported_buf = true;
                    sink.push(
                        "int64_buffer_atomic_not_admitted",
                        format!(
                            "64-bit buffer atomic (storage class {sc}) denied by profile {} (requires shader_buffer_int64_atomics)",
                            p.profile.id
                        ),
                    );
                }
            }
            storage::WORKGROUP => {
                if !p.profile.shader_shared_int64_atomics && !reported_shared {
                    reported_shared = true;
                    sink.push(
                        "int64_shared_atomic_not_admitted",
                        format!(
                            "64-bit workgroup atomic denied by profile {} (requires shader_shared_int64_atomics)",
                            p.profile.id
                        ),
                    );
                }
            }
            storage::IMAGE => {
                if !caps.contains(&cap::INT64_IMAGE_EXT) && !reported_img_cap {
                    reported_img_cap = true;
                    sink.push(
                        "int64_image_atomic_missing_capability",
                        format!("64-bit image atomic requires OpCapability Int64ImageEXT ({})", cap::INT64_IMAGE_EXT),
                    );
                }
                if !p.profile.shader_image_int64_atomics && !reported_img_feat {
                    reported_img_feat = true;
                    sink.push(
                        "int64_image_atomic_not_admitted",
                        format!(
                            "64-bit image atomic denied by profile {} (requires shader_image_int64_atomics)",
                            p.profile.id
                        ),
                    );
                }
                if !exts.contains(EXT_SHADER_IMAGE_INT64) && !reported_img_ext {
                    reported_img_ext = true;
                    sink.push(
                        "int64_image_atomic_missing_extension",
                        format!("64-bit image atomic requires OpExtension {EXT_SHADER_IMAGE_INT64}"),
                    );
                }
            }
            other => {
                sink.push(
                    "int64_atomic_unsupported_storage_class",
                    format!(
                        "word {}: 64-bit atomic on unrecognized storage class {other}",
                        inst.word_offset
                    ),
                );
            }
        }
    }

    if int64_atomic_uses > 0 && !has_cap {
        sink.push(
            "int64_atomic_missing_capability",
            format!("module contains {int64_atomic_uses} 64-bit OpAtomic* uses without OpCapability Int64Atomics (12)"),
        );
    } else if has_cap && int64_atomic_uses == 0
        && !(p.profile.shader_buffer_int64_atomics && p.profile.shader_shared_int64_atomics)
    {
        sink.push(
            "int64_atomics_unused_requires_buffer_and_shared",
            format!(
                "OpCapability Int64Atomics declared with zero 64-bit OpAtomic* uses requires both shader_buffer_int64_atomics and shader_shared_int64_atomics on profile {}",
                p.profile.id
            ),
        );
    }
}

fn check_extensions(p: &InspectParams<'_>, _exts: &HashSet<&str>, sink: &mut IssueSink) {
    let mut seen = HashSet::new();
    for ext in &p.index.extensions {
        let name = ext.name.as_str();
        if !seen.insert(name) {
            continue;
        }
        if CORE_PROMOTED_EXTENSIONS.contains(&name) {
            continue;
        }
        match name {
            EXT_MAXIMAL_RECONVERGENCE => {
                if !p.profile.shader_maximal_reconvergence {
                    sink.push(
                        "extension_not_admitted",
                        format!("OpExtension {name} denied by profile {} (requires shader_maximal_reconvergence)", p.profile.id),
                    );
                }
            }
            EXT_RAY_QUERY => {
                if !p.profile.ray_query {
                    sink.push(
                        "extension_not_admitted",
                        format!("OpExtension {name} denied by profile {} (requires ray_query)", p.profile.id),
                    );
                }
            }
            EXT_MESH_SHADER => {
                if !p.profile.mesh_shader {
                    sink.push(
                        "extension_not_admitted",
                        format!("OpExtension {name} denied by profile {} (requires mesh_shader)", p.profile.id),
                    );
                }
            }
            EXT_FRAGMENT_BARYCENTRIC => {
                if !p.profile.fragment_shader_barycentric {
                    sink.push(
                        "extension_not_admitted",
                        format!("OpExtension {name} denied by profile {} (requires fragment_shader_barycentric)", p.profile.id),
                    );
                }
            }
            EXT_FRAGMENT_INTERLOCK => {
                if !(p.profile.fragment_shader_pixel_interlock || p.profile.fragment_shader_sample_interlock) {
                    sink.push(
                        "extension_not_admitted",
                        format!("OpExtension {name} denied by profile {} (requires fragment_shader_pixel_interlock)", p.profile.id),
                    );
                }
            }
            EXT_SHADER_IMAGE_INT64 => {
                if !p.profile.shader_image_int64_atomics {
                    sink.push(
                        "extension_not_admitted",
                        format!("OpExtension {name} denied by profile {} (requires shader_image_int64_atomics)", p.profile.id),
                    );
                }
            }
            EXT_COMPUTE_SHADER_DERIVATIVES => {
                if !(p.profile.compute_derivative_group_quads || p.profile.compute_derivative_group_linear) {
                    sink.push(
                        "extension_not_admitted",
                        format!(
                            "OpExtension {name} denied by profile {} (requires compute_derivative_group_quads or compute_derivative_group_linear)",
                            p.profile.id
                        ),
                    );
                }
            }
            EXT_QUAD_CONTROL => {
                if !(p.profile.shader_quad_control && p.profile.shader_maximal_reconvergence) {
                    sink.push(
                        "extension_not_admitted",
                        format!(
                            "OpExtension {name} denied by profile {} (requires shader_quad_control and shader_maximal_reconvergence)",
                            p.profile.id
                        ),
                    );
                }
            }
            EXT_SUBGROUP_UNIFORM_CF => {
                sink.push(
                    "forbidden_extension",
                    format!("OpExtension {EXT_SUBGROUP_UNIFORM_CF} is explicitly rejected by Gate 2"),
                );
            }
            _ => {
                sink.push(
                    "unknown_extension",
                    format!("OpExtension {name:?} is outside the closed extension table"),
                );
            }
        }
    }
}

fn expected_exec_model(stage: HwStage) -> Option<u32> {
    match stage {
        HwStage::Vs => Some(exec_model::VERTEX),
        HwStage::Ps => Some(exec_model::FRAGMENT),
        HwStage::Cs => Some(exec_model::GL_COMPUTE),
        HwStage::Ms => Some(exec_model::MESH_EXT),
        HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs => None,
    }
}

#[derive(Default)]
struct EntryPointModes {
    local_size_count: usize,
    local_size: Option<[u32; 3]>,
    output_vertices: Vec<u32>,
    output_primitives: Vec<u32>,
    output_topology_modes: Vec<u32>,
    has_maximally_reconverges: bool,
    has_quad_derivatives: bool,
    has_derivative_group_quads: bool,
    has_derivative_group_linear: bool,
}

struct EntryPointSummary {
    ids: Vec<u32>,
    modes: HashMap<u32, EntryPointModes>,
}

fn resolve_positive_u32_const(index: &ModuleIndex<'_>, id: u32) -> Result<u32, &'static str> {
    if index.is_spec_constant(id) {
        return Err("specialization constant is not allowed in LocalSizeId");
    }
    match index.constants.get(&id) {
        Some(SpvConst::Int { width: 32, signed: false, bits }) if *bits > 0 && *bits <= u64::from(u32::MAX) => {
            Ok(*bits as u32)
        }
        Some(SpvConst::Int { width: 32, signed: false, bits: 0 }) => Err("LocalSizeId constant must be > 0"),
        _ => Err("LocalSizeId operand must resolve to a positive non-spec u32 OpConstant"),
    }
}

fn check_entry_points_and_modes(
    p: &InspectParams<'_>,
    exts: &HashSet<&str>,
    sink: &mut IssueSink,
) -> EntryPointSummary {
    let mut ids = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut modes: HashMap<u32, EntryPointModes> = HashMap::new();

    let expected_model = expected_exec_model(p.stage);
    if expected_model.is_none() {
        sink.push("unsupported_stage", format!("stage {} is not supported by Gate 2", stage_name(p.stage)));
    }
    if p.index.entry_points.is_empty() {
        sink.push("missing_entry_point", "SPIR-V module declares zero OpEntryPoint instructions");
    }
    for ep in &p.index.entry_points {
        if let Some(exp) = expected_model
            && ep.exec_model != exp
        {
            sink.push(
                "entry_point_stage_mismatch",
                format!(
                    "OpEntryPoint %{} has execution model {}, expected {} for stage {}",
                    ep.func_id,
                    ep.exec_model,
                    exp,
                    stage_name(p.stage)
                ),
            );
        }
        if ep.name.is_empty() {
            sink.push(
                "empty_entry_point_name",
                format!("OpEntryPoint %{} has empty entry-point name", ep.func_id),
            );
        }
        if !seen_ids.insert(ep.func_id) {
            sink.push(
                "duplicate_entry_point_id",
                format!("duplicate OpEntryPoint function ID %{}", ep.func_id),
            );
        } else {
            ids.push(ep.func_id);
            modes.insert(ep.func_id, EntryPointModes::default());
        }
        if p.index.function(ep.func_id).is_none() {
            sink.push(
                "entry_point_missing_function",
                format!("OpEntryPoint %{} does not reference a defined OpFunction", ep.func_id),
            );
        }
    }

    for em in &p.index.execution_modes {
        if !seen_ids.contains(&em.target) {
            sink.push(
                "exec_mode_unknown_target",
                format!("OpExecutionMode target %{} is not a declared OpEntryPoint", em.target),
            );
            continue;
        }
        let ep_modes = modes.get_mut(&em.target).expect("declared entry point");
        match em.mode {
            exec_mode::ORIGIN_UPPER_LEFT
            | exec_mode::EARLY_FRAGMENT_TESTS
            | exec_mode::DEPTH_REPLACING
            | exec_mode::DEPTH_GREATER
            | exec_mode::DEPTH_LESS => {
                check_mode_form_and_arity(em.mode, em.is_id_form, false, em.operands.len(), 0, sink);
                if p.stage != HwStage::Ps {
                    sink.push(
                        "exec_mode_invalid_stage",
                        format!("execution mode {} is only valid on Ps, found on {}", em.mode, stage_name(p.stage)),
                    );
                }
            }
            exec_mode::PIXEL_INTERLOCK_ORDERED_EXT => {
                check_mode_form_and_arity(em.mode, em.is_id_form, false, em.operands.len(), 0, sink);
                if p.stage != HwStage::Ps {
                    sink.push(
                        "exec_mode_invalid_stage",
                        format!("execution mode {} is only valid on Ps, found on {}", em.mode, stage_name(p.stage)),
                    );
                }
                if !p.profile.fragment_shader_pixel_interlock {
                    sink.push(
                        "exec_mode_not_admitted",
                        format!(
                            "PixelInterlockOrderedEXT (5366) denied by profile {} (requires fragment_shader_pixel_interlock)",
                            p.profile.id
                        ),
                    );
                }
            }
            EXEC_MODE_SAMPLE_INTERLOCK_ORDERED_EXT | EXEC_MODE_SAMPLE_INTERLOCK_UNORDERED_EXT => {
                check_mode_form_and_arity(em.mode, em.is_id_form, false, em.operands.len(), 0, sink);
                if p.stage != HwStage::Ps {
                    sink.push(
                        "exec_mode_invalid_stage",
                        format!("execution mode {} is only valid on Ps, found on {}", em.mode, stage_name(p.stage)),
                    );
                }
                if !p.profile.fragment_shader_sample_interlock {
                    sink.push(
                        "exec_mode_not_admitted",
                        format!(
                            "SampleInterlock execution mode {} denied by profile {} (requires fragment_shader_sample_interlock)",
                            em.mode, p.profile.id
                        ),
                    );
                }
            }
            exec_mode::LOCAL_SIZE => {
                check_mode_form_and_arity(em.mode, em.is_id_form, false, em.operands.len(), 3, sink);
                if !matches!(p.stage, HwStage::Cs | HwStage::Ms) {
                    sink.push(
                        "exec_mode_invalid_stage",
                        format!("LocalSize (17) is only valid on Cs/Ms, found on {}", stage_name(p.stage)),
                    );
                }
                ep_modes.local_size_count += 1;
                if em.operands.len() == 3 {
                    let dims = [em.operands[0], em.operands[1], em.operands[2]];
                    if dims.contains(&0) {
                        sink.push(
                            "invalid_local_size",
                            format!("LocalSize operands must all be > 0, got {dims:?}"),
                        );
                    } else if ep_modes.local_size.is_none() {
                        ep_modes.local_size = Some(dims);
                    }
                }
            }
            EXEC_MODE_LOCAL_SIZE_ID => {
                check_mode_form_and_arity(em.mode, em.is_id_form, true, em.operands.len(), 3, sink);
                if !matches!(p.stage, HwStage::Cs | HwStage::Ms) {
                    sink.push(
                        "exec_mode_invalid_stage",
                        format!("LocalSizeId (38) is only valid on Cs/Ms, found on {}", stage_name(p.stage)),
                    );
                }
                if !p.profile.maintenance4 {
                    sink.push(
                        "local_size_id_requires_maintenance4",
                        format!("LocalSizeId (38) denied by profile {} (requires maintenance4)", p.profile.id),
                    );
                }
                ep_modes.local_size_count += 1;
                if em.operands.len() == 3 {
                    let mut dims = [0u32; 3];
                    let mut all_ok = true;
                    for (slot, &id) in dims.iter_mut().zip(em.operands.iter()) {
                        match resolve_positive_u32_const(p.index, id) {
                            Ok(v) => *slot = v,
                            Err(msg) => {
                                all_ok = false;
                                let code = if p.index.is_spec_constant(id) {
                                    "local_size_id_spec_constant"
                                } else {
                                    "local_size_id_invalid_constant"
                                };
                                sink.push(code, format!("LocalSizeId operand %{id}: {msg}"));
                            }
                        }
                    }
                    if all_ok && ep_modes.local_size.is_none() {
                        ep_modes.local_size = Some(dims);
                    }
                }
            }
            exec_mode::OUTPUT_VERTICES => {
                check_mode_form_and_arity(em.mode, em.is_id_form, false, em.operands.len(), 1, sink);
                if p.stage != HwStage::Ms {
                    sink.push(
                        "exec_mode_invalid_stage",
                        format!("OutputVertices (26) is only valid on Ms, found on {}", stage_name(p.stage)),
                    );
                }
                if let Some(&v) = em.operands.first() {
                    if v == 0 {
                        sink.push("invalid_mesh_mode", "OutputVertices must be > 0");
                    } else {
                        ep_modes.output_vertices.push(v);
                    }
                }
            }
            exec_mode::OUTPUT_PRIMITIVES_EXT => {
                check_mode_form_and_arity(em.mode, em.is_id_form, false, em.operands.len(), 1, sink);
                if p.stage != HwStage::Ms {
                    sink.push(
                        "exec_mode_invalid_stage",
                        format!("OutputPrimitivesEXT (5270) is only valid on Ms, found on {}", stage_name(p.stage)),
                    );
                }
                if let Some(&v) = em.operands.first() {
                    if v == 0 {
                        sink.push("invalid_mesh_mode", "OutputPrimitivesEXT must be > 0");
                    } else {
                        ep_modes.output_primitives.push(v);
                    }
                }
            }
            exec_mode::OUTPUT_LINES_EXT | exec_mode::OUTPUT_TRIANGLES_EXT => {
                check_mode_form_and_arity(em.mode, em.is_id_form, false, em.operands.len(), 0, sink);
                if p.stage != HwStage::Ms {
                    sink.push(
                        "exec_mode_invalid_stage",
                        format!("mesh output topology mode {} is only valid on Ms, found on {}", em.mode, stage_name(p.stage)),
                    );
                }
                ep_modes.output_topology_modes.push(em.mode);
            }
            exec_mode::SIGNED_ZERO_INF_NAN_PRESERVE => check_float_control_mode(
                p,
                em,
                FloatControlMode {
                    name: "SignedZeroInfNanPreserve (4461)",
                    feature: "shader_signed_zero_inf_nan_preserve_float32",
                    width_code: "invalid_signed_zero_inf_nan_preserve_width",
                    any: p.fc.any_szinp(),
                    width_ok: FloatControlAdmission::szinp_width,
                },
                sink,
            ),
            EXEC_MODE_ROUNDING_MODE_RTE => check_float_control_mode(
                p,
                em,
                FloatControlMode {
                    name: "RoundingModeRTE (4462)",
                    feature: "shader_rounding_mode_rte_float32",
                    width_code: "invalid_rounding_mode_rte_width",
                    any: p.fc.any_rte(),
                    width_ok: FloatControlAdmission::rte_width,
                },
                sink,
            ),
            EXEC_MODE_DENORM_PRESERVE => check_float_control_mode(
                p,
                em,
                FloatControlMode {
                    name: "DenormPreserve (4459)",
                    feature: "denorm_preserve",
                    width_code: "invalid_denorm_preserve_width",
                    any: p.fc.any_denorm_preserve(),
                    width_ok: FloatControlAdmission::denorm_preserve_width,
                },
                sink,
            ),
            EXEC_MODE_DENORM_FLUSH_TO_ZERO => check_float_control_mode(
                p,
                em,
                FloatControlMode {
                    name: "DenormFlushToZero (4460)",
                    feature: "denorm_flush_to_zero",
                    width_code: "invalid_denorm_ftz_width",
                    any: p.fc.any_denorm_ftz(),
                    width_ok: FloatControlAdmission::denorm_ftz_width,
                },
                sink,
            ),
            exec_mode::MAXIMALLY_RECONVERGES_KHR => {
                check_mode_form_and_arity(em.mode, em.is_id_form, false, em.operands.len(), 0, sink);
                ep_modes.has_maximally_reconverges = true;
            }
            exec_mode::QUAD_DERIVATIVES_KHR => {
                check_mode_form_and_arity(em.mode, em.is_id_form, false, em.operands.len(), 0, sink);
                ep_modes.has_quad_derivatives = true;
                if p.stage != HwStage::Ps {
                    sink.push(
                        "exec_mode_invalid_stage",
                        format!(
                            "QuadDerivativesKHR ({}) is only valid on Ps, found on {}",
                            em.mode,
                            stage_name(p.stage)
                        ),
                    );
                }
                if !(p.profile.shader_quad_control && p.profile.shader_maximal_reconvergence) {
                    sink.push(
                        "exec_mode_not_admitted",
                        format!(
                            "QuadDerivativesKHR ({}) denied by profile {} (requires shader_quad_control and shader_maximal_reconvergence)",
                            em.mode, p.profile.id
                        ),
                    );
                }
            }
            EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR => {
                check_mode_form_and_arity(em.mode, em.is_id_form, false, em.operands.len(), 0, sink);
                ep_modes.has_derivative_group_quads = true;
                if p.stage != HwStage::Cs {
                    sink.push(
                        "exec_mode_invalid_stage",
                        format!(
                            "DerivativeGroupQuadsKHR ({}) is only valid on Cs, found on {}",
                            em.mode,
                            stage_name(p.stage)
                        ),
                    );
                }
                if !p.profile.compute_derivative_group_quads {
                    sink.push(
                        "exec_mode_not_admitted",
                        format!(
                            "DerivativeGroupQuadsKHR ({}) denied by profile {} (requires compute_derivative_group_quads)",
                            em.mode, p.profile.id
                        ),
                    );
                }
                if !exts.contains(EXT_COMPUTE_SHADER_DERIVATIVES) {
                    sink.push(
                        "compute_shader_derivatives_missing_extension",
                        format!(
                            "DerivativeGroupQuadsKHR ({}) requires OpExtension {EXT_COMPUTE_SHADER_DERIVATIVES}",
                            em.mode
                        ),
                    );
                }
            }
            EXEC_MODE_DERIVATIVE_GROUP_LINEAR_KHR => {
                check_mode_form_and_arity(em.mode, em.is_id_form, false, em.operands.len(), 0, sink);
                ep_modes.has_derivative_group_linear = true;
                if p.stage != HwStage::Cs {
                    sink.push(
                        "exec_mode_invalid_stage",
                        format!(
                            "DerivativeGroupLinearKHR ({}) is only valid on Cs, found on {}",
                            em.mode,
                            stage_name(p.stage)
                        ),
                    );
                }
                if !p.profile.compute_derivative_group_linear {
                    sink.push(
                        "exec_mode_not_admitted",
                        format!(
                            "DerivativeGroupLinearKHR ({}) denied by profile {} (requires compute_derivative_group_linear)",
                            em.mode, p.profile.id
                        ),
                    );
                }
                if !exts.contains(EXT_COMPUTE_SHADER_DERIVATIVES) {
                    sink.push(
                        "compute_shader_derivatives_missing_extension",
                        format!(
                            "DerivativeGroupLinearKHR ({}) requires OpExtension {EXT_COMPUTE_SHADER_DERIVATIVES}",
                            em.mode
                        ),
                    );
                }
            }
            exec_mode::SUBGROUP_UNIFORM_CONTROL_FLOW_KHR => {
                sink.push(
                    "forbidden_exec_mode",
                    "SubgroupUniformControlFlowKHR (4421) is explicitly rejected by Gate 2",
                );
            }
            other => {
                sink.push(
                    "unknown_exec_mode",
                    format!("execution mode {other} is outside the closed execution-mode table"),
                );
            }
        }
    }

    for &ep_id in &ids {
        let ep_modes = &modes[&ep_id];
        if matches!(p.stage, HwStage::Cs | HwStage::Ms) {
            if ep_modes.local_size_count == 0 {
                sink.push(
                    "missing_local_size",
                    format!("{} entry point %{ep_id} missing LocalSize / LocalSizeId", stage_name(p.stage)),
                );
            } else if ep_modes.local_size_count > 1 {
                sink.push(
                    "duplicate_local_size",
                    format!(
                        "{} entry point %{ep_id} declares {} LocalSize/LocalSizeId modes (expected 1)",
                        stage_name(p.stage),
                        ep_modes.local_size_count
                    ),
                );
            }
            if let (Some(resolved), Some(expected)) = (ep_modes.local_size, p.expected_workgroup_size)
                && resolved != expected
            {
                sink.push(
                    "workgroup_size_mismatch",
                    format!("entry point %{ep_id} SPIR-V local size {resolved:?} != metadata {expected:?}"),
                );
            }
        }
        if ep_modes.has_derivative_group_quads && ep_modes.has_derivative_group_linear {
            sink.push(
                "conflicting_derivative_group_modes",
                format!(
                    "entry point %{ep_id} declares both DerivativeGroupQuadsKHR ({}) and DerivativeGroupLinearKHR ({})",
                    EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR,
                    EXEC_MODE_DERIVATIVE_GROUP_LINEAR_KHR
                ),
            );
        }
        if p.stage == HwStage::Ms {
            check_mesh_modes(ep_id, ep_modes, p.expected_mesh_info, sink);
        }
    }

    EntryPointSummary { ids, modes }
}

fn check_mode_form_and_arity(
    mode: u32,
    is_id_form: bool,
    expect_id_form: bool,
    got_arity: usize,
    expect_arity: usize,
    sink: &mut IssueSink,
) {
    if is_id_form != expect_id_form {
        sink.push(
            "exec_mode_wrong_form",
            format!(
                "execution mode {mode} used {}, expected {}",
                if is_id_form { "OpExecutionModeId" } else { "OpExecutionMode" },
                if expect_id_form { "OpExecutionModeId" } else { "OpExecutionMode" }
            ),
        );
    }
    if got_arity != expect_arity {
        sink.push(
            "exec_mode_bad_arity",
            format!("execution mode {mode} has {got_arity} operands, expected {expect_arity}"),
        );
    }
}

struct FloatControlMode {
    name: &'static str,
    feature: &'static str,
    width_code: &'static str,
    any: bool,
    width_ok: fn(FloatControlAdmission, u32) -> bool,
}

fn check_float_control_mode(
    p: &InspectParams<'_>,
    em: &ExecutionModeDecl,
    mode: FloatControlMode,
    sink: &mut IssueSink,
) {
    check_mode_form_and_arity(em.mode, em.is_id_form, false, em.operands.len(), 1, sink);
    if !mode.any {
        sink.push(
            "exec_mode_not_admitted",
            format!("{} denied by profile {} (requires {})", mode.name, p.profile.id, mode.feature),
        );
    } else if let Some(&width) = em.operands.first()
        && !(mode.width_ok)(p.fc, width)
    {
        sink.push(
            mode.width_code,
            format!("{} width {width} is not admitted by profile {}", mode.name, p.profile.id),
        );
    }
}

fn check_mesh_modes(
    ep_id: u32,
    ep_modes: &EntryPointModes,
    expected_mesh_info: Option<SpirvMeshInfo>,
    sink: &mut IssueSink,
) {
    if ep_modes.output_vertices.len() != 1 {
        sink.push(
            "missing_or_duplicate_output_vertices",
            format!("Ms entry point %{ep_id} has {} OutputVertices modes (expected 1)", ep_modes.output_vertices.len()),
        );
    }
    if ep_modes.output_primitives.len() != 1 {
        sink.push(
            "missing_or_duplicate_output_primitives",
            format!(
                "Ms entry point %{ep_id} has {} OutputPrimitivesEXT modes (expected 1)",
                ep_modes.output_primitives.len()
            ),
        );
    }
    if ep_modes.output_topology_modes.len() != 1 {
        sink.push(
            "missing_or_duplicate_mesh_topology",
            format!(
                "Ms entry point %{ep_id} has {} mesh topology modes (expected exactly 1 of OutputLinesEXT/OutputTrianglesEXT)",
                ep_modes.output_topology_modes.len()
            ),
        );
    }
    if let Some(mi) = expected_mesh_info {
        if let Some(&v) = ep_modes.output_vertices.first()
            && v != mi.max_vertices
        {
            sink.push(
                "mesh_info_mismatch",
                format!("Ms entry point %{ep_id} OutputVertices {v} != mesh_info.max_vertices {}", mi.max_vertices),
            );
        }
        if let Some(&prims) = ep_modes.output_primitives.first()
            && prims != mi.max_primitives
        {
            sink.push(
                "mesh_info_mismatch",
                format!(
                    "Ms entry point %{ep_id} OutputPrimitivesEXT {prims} != mesh_info.max_primitives {}",
                    mi.max_primitives
                ),
            );
        }
        let expected_topo = match mi.topology {
            1 => Some(exec_mode::OUTPUT_LINES_EXT),
            2 => Some(exec_mode::OUTPUT_TRIANGLES_EXT),
            other => {
                sink.push(
                    "mesh_info_invalid_topology",
                    format!("mesh_info.topology {other} is neither 1 (lines) nor 2 (triangles)"),
                );
                None
            }
        };
        if let (Some(&got_topo), Some(exp_topo)) = (ep_modes.output_topology_modes.first(), expected_topo)
            && got_topo != exp_topo
        {
            sink.push(
                "mesh_info_mismatch",
                format!("Ms entry point %{ep_id} topology mode {got_topo} != expected {exp_topo} for mesh_info.topology {}", mi.topology),
            );
        }
    }
}

fn check_f14(
    p: &InspectParams<'_>,
    exts: &HashSet<&str>,
    ep_info: &EntryPointSummary,
    sink: &mut IssueSink,
) {
    let has_ext = exts.contains(EXT_MAXIMAL_RECONVERGENCE);
    let any_mode = ep_info.ids.iter().any(|id| ep_info.modes[id].has_maximally_reconverges);
    let all_mode = !ep_info.ids.is_empty()
        && ep_info.ids.iter().all(|id| ep_info.modes[id].has_maximally_reconverges);

    if p.is_replacement {
        if has_ext != all_mode || (!has_ext && any_mode) {
            sink.push(
                "f14_pair_mismatch",
                format!(
                    "replacement F14 mismatch: OpExtension {EXT_MAXIMAL_RECONVERGENCE}={has_ext} vs MaximallyReconvergesKHR on all entry points={all_mode}"
                ),
            );
        }
        if (has_ext || any_mode) && !p.profile.shader_maximal_reconvergence {
            sink.push(
                "f14_not_admitted",
                format!("replacement F14 denied by profile {} (shader_maximal_reconvergence=false)", p.profile.id),
            );
        }
        return;
    }

    if p.maximal_reconvergence_required {
        if !p.profile.shader_maximal_reconvergence {
            sink.push(
                "f14_not_admitted",
                format!("F14 requested but profile {} has shader_maximal_reconvergence=false", p.profile.id),
            );
        }
        if !has_ext {
            sink.push(
                "f14_missing_extension",
                format!("translated module built with maximal_reconvergence=true missing OpExtension {EXT_MAXIMAL_RECONVERGENCE}"),
            );
        }
        if !all_mode {
            sink.push(
                "f14_missing_exec_mode",
                "translated module built with maximal_reconvergence=true missing MaximallyReconvergesKHR (6023) on an entry point",
            );
        }
    } else if has_ext || any_mode {
        sink.push(
            "f14_unexpected_when_disabled",
            format!(
                "translated module built with maximal_reconvergence=false unexpectedly declared ext={has_ext}, mode_6023={any_mode}"
            ),
        );
    }
}

fn check_quad_control(
    p: &InspectParams<'_>,
    caps: &HashSet<u32>,
    exts: &HashSet<&str>,
    ep_info: &EntryPointSummary,
    sink: &mut IssueSink,
) {
    let has_ext = exts.contains(EXT_QUAD_CONTROL);
    let has_cap = caps.contains(&cap::QUAD_CONTROL_KHR);
    let any_mode = ep_info.ids.iter().any(|id| ep_info.modes[id].has_quad_derivatives);
    if !(has_ext || has_cap || any_mode) {
        return;
    }
    if !p.is_replacement && !p.quad_control_allowed {
        sink.push(
            "quad_control_unexpected_when_disabled",
            format!(
                "translated module built with quad_control=false unexpectedly declared ext={has_ext}, cap_5087={has_cap}, mode_5088={any_mode}"
            ),
        );
    }
    if (has_cap || any_mode) && !has_ext {
        sink.push(
            "quad_control_missing_extension",
            format!("QuadControlKHR / QuadDerivativesKHR requires OpExtension {EXT_QUAD_CONTROL}"),
        );
    }
    for &ep_id in &ep_info.ids {
        let ep_modes = &ep_info.modes[&ep_id];
        if !ep_modes.has_quad_derivatives {
            continue;
        }
        if !ep_modes.has_maximally_reconverges {
            sink.push(
                "quad_derivatives_missing_maximal_reconvergence",
                format!(
                    "entry point %{ep_id} declares QuadDerivativesKHR ({}) without MaximallyReconvergesKHR ({})",
                    exec_mode::QUAD_DERIVATIVES_KHR,
                    exec_mode::MAXIMALLY_RECONVERGES_KHR
                ),
            );
        }
        if !exts.contains(EXT_MAXIMAL_RECONVERGENCE) {
            sink.push(
                "quad_derivatives_missing_maximal_reconvergence_extension",
                format!(
                    "entry point %{ep_id} declares QuadDerivativesKHR ({}) without OpExtension {EXT_MAXIMAL_RECONVERGENCE}",
                    exec_mode::QUAD_DERIVATIVES_KHR
                ),
            );
        }
        if !has_cap {
            sink.push(
                "quad_derivatives_missing_capability",
                format!(
                    "entry point %{ep_id} declares QuadDerivativesKHR ({}) without OpCapability QuadControlKHR ({})",
                    exec_mode::QUAD_DERIVATIVES_KHR,
                    cap::QUAD_CONTROL_KHR
                ),
            );
        }
    }
}

fn check_f15(p: &InspectParams<'_>, ep_info: &EntryPointSummary, sink: &mut IssueSink) {
    let Some(req) = p.required_subgroup_size else {
        return;
    };
    if !p.profile.subgroup_size_control {
        sink.push(
            "f15_subgroup_size_control_disabled",
            format!("required_subgroup_size={req} denied by profile {} (subgroup_size_control=false)", p.profile.id),
        );
        return;
    }
    if !p.profile.allows_required_subgroup_stage(p.stage) {
        sink.push(
            "f15_stage_not_allowed",
            format!(
                "required_subgroup_size={req} not allowed on stage {} by profile {}",
                stage_name(p.stage),
                p.profile.id
            ),
        );
    }
    if !req.is_power_of_two()
        || p.profile.min_subgroup_size == 0
        || req < p.profile.min_subgroup_size
        || req > p.profile.max_subgroup_size
    {
        sink.push(
            "f15_subgroup_size_out_of_range",
            format!(
                "required_subgroup_size={req} must be power-of-two in [{}..={}] on profile {}",
                p.profile.min_subgroup_size, p.profile.max_subgroup_size, p.profile.id
            ),
        );
        return;
    }
    if !matches!(p.stage, HwStage::Cs | HwStage::Ms) {
        return;
    }
    let local_size = ep_info
        .ids
        .first()
        .and_then(|id| ep_info.modes.get(id))
        .and_then(|m| m.local_size)
        .or(p.expected_workgroup_size);
    let Some([lx, ly, lz]) = local_size else {
        sink.push(
            "f15_missing_local_size",
            format!("required_subgroup_size={req} on {} requires resolved workgroup size", stage_name(p.stage)),
        );
        return;
    };
    let total = u64::from(lx).saturating_mul(u64::from(ly)).saturating_mul(u64::from(lz));
    let subgroups = total.div_ceil(u64::from(req));
    if subgroups > u64::from(p.profile.max_compute_workgroup_subgroups) {
        sink.push(
            "f15_workgroup_subgroups_exceeded",
            format!(
                "local_size={local_size:?} with required_subgroup_size={req} needs {subgroups} subgroups > max_compute_workgroup_subgroups={}",
                p.profile.max_compute_workgroup_subgroups
            ),
        );
    }
    if lx % req == 0 && !p.profile.compute_full_subgroups {
        sink.push(
            "f15_compute_full_subgroups_disabled",
            format!(
                "local_size_x={lx} is divisible by required_subgroup_size={req}, requiring compute_full_subgroups=true on profile {}",
                p.profile.id
            ),
        );
    }
}

fn check_replacement_formatless_caps(words: &[u32], profile: &FeatureProfile, sink: &mut IssueSink) {
    if words.len() < 5 || words[0] != crate::spirv::MAGIC {
        sink.push("replacement_formatless_malformed", "replacement SPIR-V header invalid for formatless capability check");
        return;
    }
    let mut needs_read = false;
    let mut needs_write = false;
    let mut i = 5usize;
    while i < words.len() {
        let inst = words[i];
        let wc = (inst >> 16) as usize;
        let opcode = (inst & 0xffff) as u16;
        if wc == 0 || wc > words.len() - i {
            sink.push("replacement_formatless_malformed", "malformed OpCapability prefix in replacement SPIR-V");
            return;
        }
        if opcode != op::CAPABILITY {
            break;
        }
        if wc != 2 {
            sink.push("replacement_formatless_malformed", "OpCapability prefix instruction must have word count 2");
            return;
        }
        match words[i + 1] {
            cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT => needs_read = true,
            cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT => needs_write = true,
            _ => {}
        }
        i += wc;
    }
    if needs_read && !profile.storage_image_read_without_format {
        sink.push(
            "replacement_formatless_read_not_admitted",
            format!(
                "replacement requires shaderStorageImageReadWithoutFormat (denied by profile {})",
                profile.id
            ),
        );
    }
    if needs_write && !profile.storage_image_write_without_format {
        sink.push(
            "replacement_formatless_write_not_admitted",
            format!(
                "replacement requires shaderStorageImageWriteWithoutFormat (denied by profile {})",
                profile.id
            ),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parity::{CliProfile, ModuleKey, ProfileOverrides, ShaderId, SubgroupOps};
    use crate::spirv::{MAGIC, MAX_VERSION, extra_op};
    use vesuvite_shader::emit_spirv::{SpirvCapabilities, SpirvOptions, SpirvShader};
    use std::path::PathBuf;

    fn inst(opcode: u16, operands: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(1 + operands.len());
        out.push((((1 + operands.len()) as u32) << 16) | u32::from(opcode));
        out.extend_from_slice(operands);
        out
    }

    fn encode_str(s: &str) -> Vec<u32> {
        let bytes = s.as_bytes();
        let mut words = vec![0u32; (bytes.len() + 1).div_ceil(4)];
        for (i, &b) in bytes.iter().enumerate() {
            words[i / 4] |= u32::from(b) << ((i % 4) * 8);
        }
        words
    }

    fn module_with(bound: u32, insts: &[Vec<u32>]) -> Vec<u32> {
        let mut w = vec![MAGIC, MAX_VERSION, 0, bound, 0];
        for i in insts {
            w.extend_from_slice(i);
        }
        w
    }

    fn test_profile() -> FeatureProfile {
        FeatureProfile {
            id: "test-linux-w64".into(),
            kind: "static_offline_profile".into(),
            host_wave: 64,
            target_spirv_env: "vulkan1.3".into(),
            geometry_shader: true,
            tessellation_point_size: false,
            geometry_point_size: false,
            shader_int64: true,
            shader_int16: true,
            shader_int8: true,
            shader_float16: true,
            shader_float64: false,
            shader_image_gather_extended: true,
            shader_storage_image_multisample: true,
            shader_uniform_buffer_array_dynamic_indexing: false,
            shader_sampled_image_array_dynamic_indexing: true,
            shader_storage_buffer_array_dynamic_indexing: true,
            shader_storage_image_array_dynamic_indexing: true,
            shader_clip_distance: true,
            shader_cull_distance: true,
            image_cube_array: true,
            sample_rate_shading: true,
            shader_resource_min_lod: true,
            shader_storage_image_extended_formats: true,
            interpolation_function: true,
            storage_buffer_16bit: true,
            uniform_and_storage_buffer_16bit: true,
            storage_buffer_8bit: true,
            uniform_and_storage_buffer_8bit: true,
            multi_viewport: true,
            shader_output_layer: true,
            shader_output_viewport_index: true,
            shader_draw_parameters: true,
            shader_signed_zero_inf_nan_preserve_float32: true,
            shader_rounding_mode_rte_float32: true,
            shader_buffer_int64_atomics: true,
            shader_shared_int64_atomics: true,
            shader_image_int64_atomics: true,
            storage_image_read_without_format: true,
            storage_image_write_without_format: true,
            subgroup_stages: vec![HwStage::Vs, HwStage::Ps, HwStage::Ms, HwStage::Cs],
            subgroup_ops: SubgroupOps {
                basic: true,
                vote: true,
                arithmetic: true,
                ballot: true,
                shuffle: true,
                shuffle_relative: true,
                quad: true,
                clustered: true,
            },
            subgroup_size_control: true,
            compute_full_subgroups: true,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            max_compute_workgroup_subgroups: 32,
            required_subgroup_size_stages: vec![HwStage::Ps, HwStage::Ms, HwStage::Cs],
            descriptor_indexing: true,
            runtime_descriptor_array: true,
            shader_uniform_texel_buffer_array_dynamic_indexing: true,
            shader_storage_texel_buffer_array_dynamic_indexing: true,
            shader_uniform_buffer_array_non_uniform_indexing: false,
            shader_sampled_image_array_non_uniform_indexing: true,
            shader_storage_buffer_array_non_uniform_indexing: true,
            shader_storage_image_array_non_uniform_indexing: true,
            shader_uniform_texel_buffer_array_non_uniform_indexing: true,
            shader_storage_texel_buffer_array_non_uniform_indexing: true,
            vulkan_memory_model: true,
            vulkan_memory_model_device_scope: true,
            buffer_device_address: true,
            maintenance4: true,
            ray_query: true,
            mesh_shader: true,
            fragment_shader_barycentric: true,
            fragment_shader_pixel_interlock: true,
            fragment_shader_sample_interlock: false,
            shader_demote_to_helper_invocation: true,
            shader_stencil_export: false,
            shader_maximal_reconvergence: true,
            shader_quad_control: true,
            shader_subgroup_uniform_control_flow: false,
            compute_derivative_group_quads: true,
            compute_derivative_group_linear: true,
        }
    }

    fn dummy_shader(stage: HwStage) -> SpirvShader {
        SpirvShader {
            stage,
            spirv: Vec::new(),
            entry_point: "main",
            workgroup_size: None,
            required_subgroup_size: None,
            mesh_info: None,
            capabilities: SpirvCapabilities::default(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_bindings: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0, 0],
            constant_reads: Vec::new(),
            input_semantics: Vec::new(),
            output_semantics: Vec::new(),
            prim_output_semantics: Vec::new(),
            push_plan: None,
        }
    }

    fn test_key() -> ModuleKey {
        ModuleKey { id: ShaderId { title_be: 0x1122_3344_5566_7788, digest_le: 0x8877_6655_4433_2211 }, wave: 64 }
    }

    fn run_module(
        words: &[u32],
        stage: HwStage,
        profile: &FeatureProfile,
        options: &SpirvOptions,
        shader: &SpirvShader,
    ) -> Vec<Issue> {
        let idx = ModuleIndex::build(words).expect("valid spirv");
        let m = BorrowedModule {
            key: test_key(),
            stage,
            profile,
            options,
            shader,
            index: &idx,
            is_replacement: false,
        };
        inspect_module(&m)
    }

    fn run_replacement(words: &[u32], stage: HwStage, profile: &FeatureProfile) -> Vec<Issue> {
        let idx = ModuleIndex::build(words).expect("valid spirv");
        let artifact = ReplacementArtifact {
            variant: "primary".into(),
            title_be: 0x1122_3344_5566_7788,
            stage,
            path: PathBuf::from("test.spv"),
            raw_words: words.to_vec(),
            remapped_words: words.to_vec(),
            heap: false,
            views: Vec::new(),
            interface: None,
            required_static_samplers: Vec::new(),
            view_map: None,
            records: Vec::new(),
        };
        inspect_replacement(&artifact, &idx, profile)
    }

    fn ep_inst(model: u32, func_id: u32, name: &str) -> Vec<u32> {
        let mut ops = vec![model, func_id];
        ops.extend(encode_str(name));
        inst(op::ENTRY_POINT, &ops)
    }

    fn minimal_cs_words_local_size(
        local_size: [u32; 3],
        with_f14: bool,
        extra_caps: &[u32],
        extra_exts: &[&str],
        extra_modes: &[Vec<u32>],
    ) -> Vec<u32> {
        let mut list = vec![inst(op::CAPABILITY, &[cap::SHADER])];
        for &c in extra_caps {
            list.push(inst(op::CAPABILITY, &[c]));
        }
        if with_f14 {
            list.push(inst(op::EXTENSION, &encode_str(EXT_MAXIMAL_RECONVERGENCE)));
        }
        for &e in extra_exts {
            list.push(inst(op::EXTENSION, &encode_str(e)));
        }
        list.push(inst(op::MEMORY_MODEL, &[0, 1]));
        list.push(ep_inst(exec_model::GL_COMPUTE, 10, "main"));
        list.push(inst(op::EXECUTION_MODE, &[10, exec_mode::LOCAL_SIZE, local_size[0], local_size[1], local_size[2]]));
        if with_f14 {
            list.push(inst(op::EXECUTION_MODE, &[10, exec_mode::MAXIMALLY_RECONVERGES_KHR]));
        }
        list.extend(extra_modes.iter().cloned());
        list.push(inst(op::TYPE_VOID, &[2]));
        list.push(inst(op::TYPE_FUNCTION, &[3, 2]));
        list.push(inst(op::FUNCTION, &[2, 10, 0, 3]));
        list.push(inst(op::LABEL, &[11]));
        list.push(inst(op::RETURN, &[]));
        list.push(inst(op::FUNCTION_END, &[]));
        module_with(32, &list)
    }

    fn minimal_cs_words(with_f14: bool, extra_caps: &[u32], extra_exts: &[&str], extra_modes: &[Vec<u32>]) -> Vec<u32> {
        minimal_cs_words_local_size([64, 1, 1], with_f14, extra_caps, extra_exts, extra_modes)
    }

    fn int64_atomic_cs_words(storage_class: u32, extra_caps: &[u32], extra_exts: &[&str]) -> Vec<u32> {
        let mut list = vec![
            inst(op::CAPABILITY, &[cap::SHADER]),
            inst(op::CAPABILITY, &[cap::INT64]),
            inst(op::CAPABILITY, &[cap::INT64_ATOMICS]),
        ];
        for &c in extra_caps {
            list.push(inst(op::CAPABILITY, &[c]));
        }
        list.push(inst(op::EXTENSION, &encode_str(EXT_MAXIMAL_RECONVERGENCE)));
        for &e in extra_exts {
            list.push(inst(op::EXTENSION, &encode_str(e)));
        }
        list.push(inst(op::MEMORY_MODEL, &[0, 1]));
        list.push(ep_inst(exec_model::GL_COMPUTE, 10, "main"));
        list.push(inst(op::EXECUTION_MODE, &[10, exec_mode::LOCAL_SIZE, 64, 1, 1]));
        list.push(inst(op::EXECUTION_MODE, &[10, exec_mode::MAXIMALLY_RECONVERGES_KHR]));
        list.push(inst(op::TYPE_VOID, &[2]));
        list.push(inst(op::TYPE_FUNCTION, &[3, 2]));
        list.push(inst(op::TYPE_INT, &[4, 32, 0]));
        list.push(inst(op::TYPE_INT, &[5, 64, 0]));
        list.push(inst(op::TYPE_POINTER, &[6, storage_class, 5]));
        list.push(inst(op::CONSTANT, &[4, 7, 1]));
        list.push(inst(op::CONSTANT, &[4, 8, 0]));
        list.push(inst(op::CONSTANT, &[5, 9, 1, 0]));
        list.push(inst(op::VARIABLE, &[6, 12, storage_class]));
        list.push(inst(op::FUNCTION, &[2, 10, 0, 3]));
        list.push(inst(op::LABEL, &[11]));
        list.push(inst(op::ATOMIC_I_ADD, &[5, 13, 12, 7, 8, 9]));
        list.push(inst(op::RETURN, &[]));
        list.push(inst(op::FUNCTION_END, &[]));
        module_with(32, &list)
    }

    #[test]
    fn passing_minimal_cs_and_f14_pair() {
        let profile = test_profile();
        let opts = profile.spirv_options();
        let mut shader = dummy_shader(HwStage::Cs);
        shader.workgroup_size = Some([64, 1, 1]);
        let words = minimal_cs_words(true, &[], &[], &[]);
        assert!(run_module(&words, HwStage::Cs, &profile, &opts, &shader).is_empty());

        let words_no_f14 = minimal_cs_words(false, &[], &[], &[]);
        let opts_off = SpirvOptions { maximal_reconvergence: false, ..opts };
        assert!(run_module(&words_no_f14, HwStage::Cs, &profile, &opts_off, &shader).is_empty());
        assert!(run_replacement(&words_no_f14, HwStage::Cs, &profile).is_empty());
        assert!(run_replacement(&words, HwStage::Cs, &profile).is_empty());
    }

    #[test]
    fn passing_valid_ms_and_mesh_info_reconciliation() {
        let profile = test_profile();
        let opts = profile.spirv_options();
        let mut shader = dummy_shader(HwStage::Ms);
        shader.workgroup_size = Some([32, 1, 1]);
        shader.mesh_info = Some(SpirvMeshInfo { max_vertices: 64, max_primitives: 126, topology: 2 });
        let words = module_with(
            32,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::CAPABILITY, &[cap::MESH_SHADING_EXT]),
                inst(op::EXTENSION, &encode_str(EXT_MESH_SHADER)),
                inst(op::EXTENSION, &encode_str(EXT_MAXIMAL_RECONVERGENCE)),
                inst(op::MEMORY_MODEL, &[0, 1]),
                ep_inst(exec_model::MESH_EXT, 10, "main"),
                inst(op::EXECUTION_MODE, &[10, exec_mode::LOCAL_SIZE, 32, 1, 1]),
                inst(op::EXECUTION_MODE, &[10, exec_mode::OUTPUT_VERTICES, 64]),
                inst(op::EXECUTION_MODE, &[10, exec_mode::OUTPUT_PRIMITIVES_EXT, 126]),
                inst(op::EXECUTION_MODE, &[10, exec_mode::OUTPUT_TRIANGLES_EXT]),
                inst(op::EXECUTION_MODE, &[10, exec_mode::MAXIMALLY_RECONVERGES_KHR]),
                inst(op::TYPE_VOID, &[2]),
                inst(op::TYPE_FUNCTION, &[3, 2]),
                inst(op::FUNCTION, &[2, 10, 0, 3]),
                inst(op::LABEL, &[11]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        assert!(run_module(&words, HwStage::Ms, &profile, &opts, &shader).is_empty());

        let mut bad_shader = shader.clone();
        bad_shader.mesh_info = Some(SpirvMeshInfo { max_vertices: 32, max_primitives: 126, topology: 1 });
        let issues = run_module(&words, HwStage::Ms, &profile, &opts, &bad_shader);
        assert!(issues.iter().filter(|i| i.code == "mesh_info_mismatch").count() == 2);
    }

    #[test]
    fn passing_ps_depth_and_interlock_modes() {
        let profile = test_profile();
        let opts = profile.spirv_options();
        let shader = dummy_shader(HwStage::Ps);
        let words = module_with(
            32,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::CAPABILITY, &[cap::FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT]),
                inst(op::EXTENSION, &encode_str(EXT_FRAGMENT_INTERLOCK)),
                inst(op::EXTENSION, &encode_str(EXT_MAXIMAL_RECONVERGENCE)),
                inst(op::MEMORY_MODEL, &[0, 1]),
                ep_inst(exec_model::FRAGMENT, 10, "main"),
                inst(op::EXECUTION_MODE, &[10, exec_mode::ORIGIN_UPPER_LEFT]),
                inst(op::EXECUTION_MODE, &[10, exec_mode::DEPTH_REPLACING]),
                inst(op::EXECUTION_MODE, &[10, exec_mode::DEPTH_GREATER]),
                inst(op::EXECUTION_MODE, &[10, exec_mode::EARLY_FRAGMENT_TESTS]),
                inst(op::EXECUTION_MODE, &[10, exec_mode::PIXEL_INTERLOCK_ORDERED_EXT]),
                inst(op::EXECUTION_MODE, &[10, exec_mode::MAXIMALLY_RECONVERGES_KHR]),
                inst(op::TYPE_VOID, &[2]),
                inst(op::TYPE_FUNCTION, &[3, 2]),
                inst(op::FUNCTION, &[2, 10, 0, 3]),
                inst(op::LABEL, &[11]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        assert!(run_module(&words, HwStage::Ps, &profile, &opts, &shader).is_empty());
    }

    #[test]
    fn independent_formatless_read_and_write_on_module_and_replacement() {
        let read_only = FeatureProfile {
            storage_image_read_without_format: true,
            storage_image_write_without_format: false,
            ..test_profile()
        };
        let write_only = FeatureProfile {
            storage_image_read_without_format: false,
            storage_image_write_without_format: true,
            ..test_profile()
        };
        let opts = read_only.spirv_options();
        let shader = dummy_shader(HwStage::Cs);

        let read_mod = minimal_cs_words(true, &[cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT], &[], &[]);
        let write_mod = minimal_cs_words(true, &[cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT], &[], &[]);

        assert!(run_module(&read_mod, HwStage::Cs, &read_only, &opts, &shader).is_empty());
        assert!(!run_module(&write_mod, HwStage::Cs, &read_only, &opts, &shader).is_empty());
        assert!(run_module(&write_mod, HwStage::Cs, &write_only, &opts, &shader).is_empty());
        assert!(!run_module(&read_mod, HwStage::Cs, &write_only, &opts, &shader).is_empty());

        let read_repl = minimal_cs_words(false, &[cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT], &[], &[]);
        let write_repl = minimal_cs_words(false, &[cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT], &[], &[]);
        assert!(run_replacement(&read_repl, HwStage::Cs, &read_only).is_empty());
        let w_issues = run_replacement(&write_repl, HwStage::Cs, &read_only);
        assert!(w_issues.iter().any(|i| i.code == "replacement_formatless_write_not_admitted"));
        assert!(run_replacement(&write_repl, HwStage::Cs, &write_only).is_empty());
        let r_issues = run_replacement(&read_repl, HwStage::Cs, &write_only);
        assert!(r_issues.iter().any(|i| i.code == "replacement_formatless_read_not_admitted"));
    }

    #[test]
    fn independent_int64_atomics_buffer_shared_image_and_unused() {
        let buf_only = FeatureProfile {
            shader_buffer_int64_atomics: true,
            shader_shared_int64_atomics: false,
            shader_image_int64_atomics: false,
            ..test_profile()
        };
        let shared_only = FeatureProfile {
            shader_buffer_int64_atomics: false,
            shader_shared_int64_atomics: true,
            shader_image_int64_atomics: false,
            ..test_profile()
        };
        let opts = buf_only.spirv_options();
        let shader = dummy_shader(HwStage::Cs);

        let buf_words = int64_atomic_cs_words(storage::STORAGE_BUFFER, &[], &[]);
        let bda_words = int64_atomic_cs_words(storage::PHYSICAL_STORAGE_BUFFER, &[], &[]);
        let shared_words = int64_atomic_cs_words(storage::WORKGROUP, &[], &[]);
        let img_words = int64_atomic_cs_words(storage::IMAGE, &[cap::INT64_IMAGE_EXT], &[EXT_SHADER_IMAGE_INT64]);
        let img_no_ext = int64_atomic_cs_words(storage::IMAGE, &[cap::INT64_IMAGE_EXT], &[]);
        let bad_sc_words = int64_atomic_cs_words(storage::FUNCTION, &[], &[]);
        let unused_words = minimal_cs_words(true, &[cap::INT64, cap::INT64_ATOMICS], &[], &[]);

        assert!(run_module(&buf_words, HwStage::Cs, &buf_only, &opts, &shader).is_empty());
        assert!(run_module(&bda_words, HwStage::Cs, &buf_only, &opts, &shader).is_empty());
        assert!(
            run_module(&shared_words, HwStage::Cs, &buf_only, &opts, &shader)
                .iter()
                .any(|i| i.code == "int64_shared_atomic_not_admitted")
        );
        assert!(run_module(&shared_words, HwStage::Cs, &shared_only, &opts, &shader).is_empty());
        assert!(
            run_module(&buf_words, HwStage::Cs, &shared_only, &opts, &shader)
                .iter()
                .any(|i| i.code == "int64_buffer_atomic_not_admitted")
        );
        let full = test_profile();
        assert!(run_module(&img_words, HwStage::Cs, &full, &opts, &shader).is_empty());
        assert!(
            run_module(&img_no_ext, HwStage::Cs, &full, &opts, &shader)
                .iter()
                .any(|i| i.code == "int64_image_atomic_missing_extension")
        );
        assert!(
            run_module(&bad_sc_words, HwStage::Cs, &full, &opts, &shader)
                .iter()
                .any(|i| i.code == "int64_atomic_unsupported_storage_class")
        );
        assert!(run_module(&unused_words, HwStage::Cs, &full, &opts, &shader).is_empty());
        assert!(
            run_module(&unused_words, HwStage::Cs, &buf_only, &opts, &shader)
                .iter()
                .any(|i| i.code == "int64_atomics_unused_requires_buffer_and_shared")
        );
    }

    #[test]
    fn rejects_unknown_cap_ext_mode_float64_and_mode_4421() {
        let profile = test_profile();
        let opts = profile.spirv_options();
        let shader = dummy_shader(HwStage::Cs);

        let unk_cap = minimal_cs_words(true, &[9999], &[], &[]);
        assert!(run_module(&unk_cap, HwStage::Cs, &profile, &opts, &shader).iter().any(|i| i.code == "unknown_capability"));

        let f64 = minimal_cs_words(true, &[cap::FLOAT64], &[], &[]);
        assert!(run_module(&f64, HwStage::Cs, &profile, &opts, &shader).iter().any(|i| i.code == "capability_not_admitted"));

        let unk_ext = minimal_cs_words(true, &[], &["SPV_FAKE_extension"], &[]);
        assert!(run_module(&unk_ext, HwStage::Cs, &profile, &opts, &shader).iter().any(|i| i.code == "unknown_extension"));

        let bad_ext = minimal_cs_words(true, &[], &[EXT_SUBGROUP_UNIFORM_CF], &[]);
        assert!(run_module(&bad_ext, HwStage::Cs, &profile, &opts, &shader).iter().any(|i| i.code == "forbidden_extension"));

        let mode_4421 = minimal_cs_words(true, &[], &[], &[inst(op::EXECUTION_MODE, &[10, exec_mode::SUBGROUP_UNIFORM_CONTROL_FLOW_KHR])]);
        assert!(run_module(&mode_4421, HwStage::Cs, &profile, &opts, &shader).iter().any(|i| i.code == "forbidden_exec_mode"));

        let unk_mode = minimal_cs_words(true, &[], &[], &[inst(op::EXECUTION_MODE, &[10, 9876])]);
        assert!(run_module(&unk_mode, HwStage::Cs, &profile, &opts, &shader).iter().any(|i| i.code == "unknown_exec_mode"));
    }

    #[test]
    fn admits_ray_traversal_primitive_culling_khr_only_with_ray_query() {
        let mut profile = test_profile();
        profile.ray_query = true;
        let opts = profile.spirv_options();
        let shader = dummy_shader(HwStage::Cs);
        let words = minimal_cs_words(true, &[CAP_RAY_TRAVERSAL_PRIMITIVE_CULLING_KHR], &[], &[]);
        assert!(run_module(&words, HwStage::Cs, &profile, &opts, &shader).is_empty());

        profile.ray_query = false;
        let opts_off = profile.spirv_options();
        let issues = run_module(&words, HwStage::Cs, &profile, &opts_off, &shader);
        assert!(issues.iter().any(|i| i.code == "capability_not_admitted"));
        assert!(!issues.iter().any(|i| i.code == "unknown_capability"));
    }

    #[test]
    fn rejects_missing_f14_pair_halves() {
        let profile = test_profile();
        let opts = profile.spirv_options();
        let shader = dummy_shader(HwStage::Cs);

        let only_ext = minimal_cs_words(false, &[], &[EXT_MAXIMAL_RECONVERGENCE], &[]);
        assert!(run_module(&only_ext, HwStage::Cs, &profile, &opts, &shader).iter().any(|i| i.code == "f14_missing_exec_mode"));
        assert!(run_replacement(&only_ext, HwStage::Cs, &profile).iter().any(|i| i.code == "f14_pair_mismatch"));

        let only_mode = minimal_cs_words(false, &[], &[], &[inst(op::EXECUTION_MODE, &[10, exec_mode::MAXIMALLY_RECONVERGES_KHR])]);
        assert!(run_module(&only_mode, HwStage::Cs, &profile, &opts, &shader).iter().any(|i| i.code == "f14_missing_extension"));
        assert!(run_replacement(&only_mode, HwStage::Cs, &profile).iter().any(|i| i.code == "f14_pair_mismatch"));

        let both = minimal_cs_words(true, &[], &[], &[]);
        let opts_off = SpirvOptions { maximal_reconvergence: false, ..opts };
        assert!(run_module(&both, HwStage::Cs, &profile, &opts_off, &shader).iter().any(|i| i.code == "f14_unexpected_when_disabled"));
    }

    #[test]
    fn f15_passing_and_failure_controls() {
        let profile = test_profile();
        let opts = profile.spirv_options();
        let words = minimal_cs_words(true, &[], &[], &[]);
        let mut shader = dummy_shader(HwStage::Cs);
        shader.workgroup_size = Some([64, 1, 1]);
        shader.required_subgroup_size = Some(32);
        assert!(run_module(&words, HwStage::Cs, &profile, &opts, &shader).is_empty());

        let ps_words = module_with(
            32,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::EXTENSION, &encode_str(EXT_MAXIMAL_RECONVERGENCE)),
                inst(op::MEMORY_MODEL, &[0, 1]),
                ep_inst(exec_model::FRAGMENT, 10, "main"),
                inst(op::EXECUTION_MODE, &[10, exec_mode::ORIGIN_UPPER_LEFT]),
                inst(op::EXECUTION_MODE, &[10, exec_mode::MAXIMALLY_RECONVERGES_KHR]),
                inst(op::TYPE_VOID, &[2]),
                inst(op::TYPE_FUNCTION, &[3, 2]),
                inst(op::FUNCTION, &[2, 10, 0, 3]),
                inst(op::LABEL, &[11]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let mut ps_shader = dummy_shader(HwStage::Ps);
        ps_shader.required_subgroup_size = Some(32);
        assert!(run_module(&ps_words, HwStage::Ps, &profile, &opts, &ps_shader).is_empty());

        let no_ctrl = FeatureProfile { subgroup_size_control: false, ..profile.clone() };
        assert!(
            run_module(&words, HwStage::Cs, &no_ctrl, &opts, &shader)
                .iter()
                .any(|i| i.code == "f15_subgroup_size_control_disabled")
        );

        let tiny_max = FeatureProfile { max_compute_workgroup_subgroups: 1, ..profile.clone() };
        assert!(
            run_module(&words, HwStage::Cs, &tiny_max, &opts, &shader)
                .iter()
                .any(|i| i.code == "f15_workgroup_subgroups_exceeded")
        );

        let no_full = FeatureProfile { compute_full_subgroups: false, ..profile };
        assert!(
            run_module(&words, HwStage::Cs, &no_full, &opts, &shader)
                .iter()
                .any(|i| i.code == "f15_compute_full_subgroups_disabled")
        );
    }

    #[test]
    fn local_size_id_maintenance4_and_spec_constant_checks() {
        let profile = test_profile();
        let opts = profile.spirv_options();
        let mut shader = dummy_shader(HwStage::Cs);
        shader.workgroup_size = Some([64, 1, 1]);

        let build_local_size_id = |use_spec: bool| {
            let c_op = if use_spec { extra_op::SPEC_CONSTANT } else { op::CONSTANT };
            module_with(
                32,
                &[
                    inst(op::CAPABILITY, &[cap::SHADER]),
                    inst(op::EXTENSION, &encode_str(EXT_MAXIMAL_RECONVERGENCE)),
                    inst(op::MEMORY_MODEL, &[0, 1]),
                    ep_inst(exec_model::GL_COMPUTE, 10, "main"),
                    inst(extra_op::EXECUTION_MODE_ID, &[10, EXEC_MODE_LOCAL_SIZE_ID, 6, 7, 7]),
                    inst(op::EXECUTION_MODE, &[10, exec_mode::MAXIMALLY_RECONVERGES_KHR]),
                    inst(op::TYPE_VOID, &[2]),
                    inst(op::TYPE_FUNCTION, &[3, 2]),
                    inst(op::TYPE_INT, &[4, 32, 0]),
                    inst(c_op, &[4, 6, 64]),
                    inst(op::CONSTANT, &[4, 7, 1]),
                    inst(op::FUNCTION, &[2, 10, 0, 3]),
                    inst(op::LABEL, &[11]),
                    inst(op::RETURN, &[]),
                    inst(op::FUNCTION_END, &[]),
                ],
            )
        };

        let valid = build_local_size_id(false);
        assert!(run_module(&valid, HwStage::Cs, &profile, &opts, &shader).is_empty());

        let no_m4 = FeatureProfile { maintenance4: false, ..profile.clone() };
        assert!(
            run_module(&valid, HwStage::Cs, &no_m4, &opts, &shader)
                .iter()
                .any(|i| i.code == "local_size_id_requires_maintenance4")
        );

        let with_spec = build_local_size_id(true);
        assert!(
            run_module(&with_spec, HwStage::Cs, &profile, &opts, &shader)
                .iter()
                .any(|i| i.code == "local_size_id_spec_constant")
        );
    }

    #[test]
    fn rejects_wrong_entry_point_stage_unknown_mode_target_and_subgroup_gates() {
        let profile = test_profile();
        let opts = profile.spirv_options();
        let shader = dummy_shader(HwStage::Ps);

        let cs_words = minimal_cs_words(true, &[], &[], &[]);
        let issues = run_module(&cs_words, HwStage::Ps, &profile, &opts, &shader);
        assert!(issues.iter().any(|i| i.code == "entry_point_stage_mismatch"));

        let bad_target = minimal_cs_words(true, &[], &[], &[inst(op::EXECUTION_MODE, &[99, exec_mode::ORIGIN_UPPER_LEFT])]);
        assert!(
            run_module(&bad_target, HwStage::Cs, &profile, &opts, &dummy_shader(HwStage::Cs))
                .iter()
                .any(|i| i.code == "exec_mode_unknown_target")
        );

        let sg_words = minimal_cs_words(true, &[cap::GROUP_NON_UNIFORM, cap::GROUP_NON_UNIFORM_BALLOT], &[], &[]);
        let no_cs_stage = FeatureProfile { subgroup_stages: vec![HwStage::Ps], ..profile.clone() };
        assert!(
            run_module(&sg_words, HwStage::Cs, &no_cs_stage, &opts, &dummy_shader(HwStage::Cs))
                .iter()
                .any(|i| i.code == "capability_not_admitted")
        );
        let mut no_ballot = profile;
        no_ballot.subgroup_ops.ballot = false;
        assert!(
            run_module(&sg_words, HwStage::Cs, &no_ballot, &opts, &dummy_shader(HwStage::Cs))
                .iter()
                .any(|i| i.code == "capability_not_admitted")
        );
    }

    #[test]
    fn rounding_mode_rte32_gated_by_profile_and_width() {
        let profile = test_profile();
        let opts = profile.spirv_options();
        let shader = dummy_shader(HwStage::Cs);
        let rte = |width: u32| {
            minimal_cs_words(
                true,
                &[CAP_ROUNDING_MODE_RTE],
                &[],
                &[inst(op::EXECUTION_MODE, &[10, EXEC_MODE_ROUNDING_MODE_RTE, width])],
            )
        };

        assert!(run_module(&rte(32), HwStage::Cs, &profile, &opts, &shader).is_empty());

        let denied = FeatureProfile { shader_rounding_mode_rte_float32: false, ..profile.clone() };
        let codes: Vec<_> = run_module(&rte(32), HwStage::Cs, &denied, &opts, &shader)
            .into_iter()
            .map(|i| i.code)
            .collect();
        assert!(codes.iter().any(|c| *c == "capability_not_admitted"), "{codes:?}");
        assert!(codes.iter().any(|c| *c == "exec_mode_not_admitted"), "{codes:?}");

        assert!(
            run_module(&rte(16), HwStage::Cs, &profile, &opts, &shader)
                .iter()
                .any(|i| i.code == "invalid_rounding_mode_rte_width")
        );
    }

    fn float_mode_codes(
        cap_id: u32,
        mode: u32,
        width: u32,
        profile: &FeatureProfile,
        cli: CliProfile,
    ) -> Vec<String> {
        let opts = profile.spirv_options_with_overrides(ProfileOverrides::from_cli(cli, false));
        let words = minimal_cs_words(true, &[cap_id], &[], &[inst(op::EXECUTION_MODE, &[10, mode, width])]);
        run_module(&words, HwStage::Cs, profile, &opts, &dummy_shader(HwStage::Cs))
            .into_iter()
            .map(|i| i.code)
            .collect()
    }

    const DP: (u32, u32, &str) = (CAP_DENORM_PRESERVE, EXEC_MODE_DENORM_PRESERVE, "invalid_denorm_preserve_width");
    const FTZ: (u32, u32, &str) = (CAP_DENORM_FLUSH_TO_ZERO, EXEC_MODE_DENORM_FLUSH_TO_ZERO, "invalid_denorm_ftz_width");
    const RTE: (u32, u32, &str) = (CAP_ROUNDING_MODE_RTE, EXEC_MODE_ROUNDING_MODE_RTE, "invalid_rounding_mode_rte_width");
    const SZ: (u32, u32, &str) = (
        cap::SIGNED_ZERO_INF_NAN_PRESERVE,
        exec_mode::SIGNED_ZERO_INF_NAN_PRESERVE,
        "invalid_signed_zero_inf_nan_preserve_width",
    );

    fn assert_admitted(kind: (u32, u32, &str), width: u32, profile: &FeatureProfile, cli: CliProfile) {
        let codes = float_mode_codes(kind.0, kind.1, width, profile, cli);
        assert!(codes.is_empty(), "{cli:?} mode {} width {width}: {codes:?}", kind.1);
    }

    fn assert_width_rejected(kind: (u32, u32, &str), width: u32, profile: &FeatureProfile, cli: CliProfile) {
        let codes = float_mode_codes(kind.0, kind.1, width, profile, cli);
        assert_eq!(codes, vec![kind.2.to_string()], "{cli:?} mode {} width {width}", kind.1);
    }

    fn assert_mode_denied(kind: (u32, u32, &str), width: u32, profile: &FeatureProfile, cli: CliProfile) {
        let codes = float_mode_codes(kind.0, kind.1, width, profile, cli);
        assert_eq!(
            codes,
            vec!["capability_not_admitted".to_string(), "exec_mode_not_admitted".to_string()],
            "{cli:?} mode {} width {width}",
            kind.1
        );
    }

    #[test]
    fn float_controls_profile_07_keeps_32bit_only() {
        let p = test_profile();
        let cli = CliProfile::P07;
        assert_admitted(RTE, 32, &p, cli);
        assert_admitted(SZ, 32, &p, cli);
        for w in [16, 32, 64] {
            assert_mode_denied(DP, w, &p, cli);
        }
        assert_mode_denied(FTZ, 32, &p, cli);
        for w in [16, 64] {
            assert_width_rejected(RTE, w, &p, cli);
            assert_width_rejected(SZ, w, &p, cli);
        }
    }

    #[test]
    fn float_controls_replacement_matches_profile_07() {
        let p = FeatureProfile { shader_float64: true, ..test_profile() };
        let codes = |cap_id: u32, mode: u32, width: u32| -> Vec<String> {
            let words = minimal_cs_words(true, &[cap_id], &[], &[inst(op::EXECUTION_MODE, &[10, mode, width])]);
            run_replacement(&words, HwStage::Cs, &p).into_iter().map(|i| i.code).collect()
        };
        assert!(codes(CAP_ROUNDING_MODE_RTE, EXEC_MODE_ROUNDING_MODE_RTE, 32).is_empty());
        assert!(codes(CAP_ROUNDING_MODE_RTE, EXEC_MODE_ROUNDING_MODE_RTE, 16).contains(&RTE.2.to_string()));
        assert!(codes(CAP_DENORM_PRESERVE, EXEC_MODE_DENORM_PRESERVE, 16).contains(&"exec_mode_not_admitted".to_string()));
        assert!(codes(CAP_DENORM_FLUSH_TO_ZERO, EXEC_MODE_DENORM_FLUSH_TO_ZERO, 32).contains(&"capability_not_admitted".to_string()));
    }

    #[test]
    fn float_controls_profile_0f_admits_half_width() {
        let p = test_profile();
        let cli = CliProfile::P0f;
        assert_admitted(DP, 16, &p, cli);
        for w in [16, 32] {
            assert_admitted(RTE, w, &p, cli);
            assert_admitted(SZ, w, &p, cli);
        }
        assert_width_rejected(DP, 32, &p, cli);
        assert_width_rejected(DP, 64, &p, cli);
        assert_mode_denied(FTZ, 32, &p, cli);

        let no_half = FeatureProfile { shader_float16: false, ..test_profile() };
        assert_mode_denied(DP, 16, &no_half, cli);
        assert_width_rejected(RTE, 16, &no_half, cli);
        assert_width_rejected(SZ, 16, &no_half, cli);
    }

    #[test]
    fn float_controls_profile_37_admits_32bit_denorm_modes() {
        let p = FeatureProfile { shader_float64: true, ..test_profile() };
        let cli = CliProfile::P37;
        assert_admitted(DP, 32, &p, cli);
        assert_admitted(FTZ, 32, &p, cli);
        assert_admitted(RTE, 32, &p, cli);
        assert_admitted(SZ, 32, &p, cli);
        for w in [16, 64] {
            assert_width_rejected(DP, w, &p, cli);
            assert_width_rejected(FTZ, w, &p, cli);
            assert_width_rejected(RTE, w, &p, cli);
            assert_width_rejected(SZ, w, &p, cli);
        }
    }

    #[test]
    fn float_controls_profile_3f_admits_all_widths_with_float64() {
        let p = FeatureProfile { shader_float64: true, ..test_profile() };
        let cli = CliProfile::P3f;
        for w in [16, 32, 64] {
            assert_admitted(DP, w, &p, cli);
            assert_admitted(RTE, w, &p, cli);
            assert_admitted(SZ, w, &p, cli);
        }
        assert_admitted(FTZ, 32, &p, cli);
        for w in [16, 64] {
            assert_width_rejected(FTZ, w, &p, cli);
        }
        for kind in [DP, FTZ, RTE, SZ] {
            assert_width_rejected(kind, 8, &p, cli);
        }

        let no_f64 = test_profile();
        assert_admitted(DP, 16, &no_f64, cli);
        for kind in [DP, RTE, SZ] {
            assert_width_rejected(kind, 64, &no_f64, cli);
        }

        let no_controls = FeatureProfile {
            shader_rounding_mode_rte_float32: false,
            shader_signed_zero_inf_nan_preserve_float32: false,
            ..p.clone()
        };
        assert_mode_denied(RTE, 16, &no_controls, cli);
        assert_mode_denied(SZ, 64, &no_controls, cli);
    }

    #[test]
    fn signed_zero_inf_nan_preserve_and_stencil_sample_interlock_rejection() {
        let profile = test_profile();
        let opts = profile.spirv_options();
        let shader = dummy_shader(HwStage::Cs);

        let valid_sz = minimal_cs_words(
            true,
            &[cap::SIGNED_ZERO_INF_NAN_PRESERVE],
            &[],
            &[inst(op::EXECUTION_MODE, &[10, exec_mode::SIGNED_ZERO_INF_NAN_PRESERVE, 32])],
        );
        assert!(run_module(&valid_sz, HwStage::Cs, &profile, &opts, &shader).is_empty());

        let bad_width = minimal_cs_words(
            true,
            &[cap::SIGNED_ZERO_INF_NAN_PRESERVE],
            &[],
            &[inst(op::EXECUTION_MODE, &[10, exec_mode::SIGNED_ZERO_INF_NAN_PRESERVE, 16])],
        );
        assert!(
            run_module(&bad_width, HwStage::Cs, &profile, &opts, &shader)
                .iter()
                .any(|i| i.code == "invalid_signed_zero_inf_nan_preserve_width")
        );

        let no_sz = FeatureProfile { shader_signed_zero_inf_nan_preserve_float32: false, ..profile.clone() };
        assert!(
            run_module(&valid_sz, HwStage::Cs, &no_sz, &opts, &shader)
                .iter()
                .any(|i| i.code == "exec_mode_not_admitted")
        );

        let stencil = minimal_cs_words(true, &[cap::STENCIL_EXPORT_EXT], &[], &[]);
        assert!(
            run_module(&stencil, HwStage::Cs, &profile, &opts, &shader)
                .iter()
                .any(|i| i.code == "capability_not_admitted")
        );

        let sample_interlock_ps = module_with(
            32,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::CAPABILITY, &[CAP_FRAGMENT_SHADER_SAMPLE_INTERLOCK_EXT]),
                inst(op::EXTENSION, &encode_str(EXT_FRAGMENT_INTERLOCK)),
                inst(op::EXTENSION, &encode_str(EXT_MAXIMAL_RECONVERGENCE)),
                inst(op::MEMORY_MODEL, &[0, 1]),
                ep_inst(exec_model::FRAGMENT, 10, "main"),
                inst(op::EXECUTION_MODE, &[10, exec_mode::ORIGIN_UPPER_LEFT]),
                inst(op::EXECUTION_MODE, &[10, EXEC_MODE_SAMPLE_INTERLOCK_ORDERED_EXT]),
                inst(op::EXECUTION_MODE, &[10, exec_mode::MAXIMALLY_RECONVERGES_KHR]),
                inst(op::TYPE_VOID, &[2]),
                inst(op::TYPE_FUNCTION, &[3, 2]),
                inst(op::FUNCTION, &[2, 10, 0, 3]),
                inst(op::LABEL, &[11]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let ps_issues = run_module(&sample_interlock_ps, HwStage::Ps, &profile, &opts, &dummy_shader(HwStage::Ps));
        assert!(ps_issues.iter().any(|i| i.code == "capability_not_admitted"));
        assert!(ps_issues.iter().any(|i| i.code == "exec_mode_not_admitted"));
    }

    #[test]
    fn float64_admitted_when_enabled_and_denied_when_disabled() {
        let disabled = test_profile();
        let enabled = FeatureProfile { shader_float64: true, ..test_profile() };
        let opts = enabled.spirv_options();
        let shader = dummy_shader(HwStage::Cs);

        let mod_words = minimal_cs_words(true, &[cap::FLOAT64], &[], &[]);
        assert!(run_module(&mod_words, HwStage::Cs, &enabled, &opts, &shader).is_empty());
        assert!(
            run_module(&mod_words, HwStage::Cs, &disabled, &opts, &shader)
                .iter()
                .any(|i| i.code == "capability_not_admitted")
        );

        let repl_words = minimal_cs_words(false, &[cap::FLOAT64], &[], &[]);
        assert!(run_replacement(&repl_words, HwStage::Cs, &enabled).is_empty());
        assert!(
            run_replacement(&repl_words, HwStage::Cs, &disabled)
                .iter()
                .any(|i| i.code == "capability_not_admitted")
        );
    }

    #[test]
    fn compute_shader_derivatives_khr_quads_and_linear_independent_gating() {
        let quads_only = FeatureProfile {
            compute_derivative_group_quads: true,
            compute_derivative_group_linear: false,
            ..test_profile()
        };
        let linear_only = FeatureProfile {
            compute_derivative_group_quads: false,
            compute_derivative_group_linear: true,
            ..test_profile()
        };
        let neither = FeatureProfile {
            compute_derivative_group_quads: false,
            compute_derivative_group_linear: false,
            ..test_profile()
        };
        let opts = quads_only.spirv_options();
        let shader = dummy_shader(HwStage::Cs);
        let mut quad_shader = dummy_shader(HwStage::Cs);
        quad_shader.workgroup_size = Some([32, 2, 1]);

        let quads_mod = minimal_cs_words_local_size(
            [32, 2, 1],
            true,
            &[CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR],
            &[EXT_COMPUTE_SHADER_DERIVATIVES],
            &[inst(op::EXECUTION_MODE, &[10, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR])],
        );
        let linear_mod = minimal_cs_words(
            true,
            &[CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR],
            &[EXT_COMPUTE_SHADER_DERIVATIVES],
            &[inst(op::EXECUTION_MODE, &[10, EXEC_MODE_DERIVATIVE_GROUP_LINEAR_KHR])],
        );
        let quads_repl = minimal_cs_words_local_size(
            [32, 2, 1],
            false,
            &[CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR],
            &[EXT_COMPUTE_SHADER_DERIVATIVES],
            &[inst(op::EXECUTION_MODE, &[10, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR])],
        );
        let linear_repl = minimal_cs_words(
            false,
            &[CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR],
            &[EXT_COMPUTE_SHADER_DERIVATIVES],
            &[inst(op::EXECUTION_MODE, &[10, EXEC_MODE_DERIVATIVE_GROUP_LINEAR_KHR])],
        );

        {
            let _guard = crate::run::PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            for words in [&quads_mod, &linear_mod, &quads_repl, &linear_repl] {
                assert!(
                    vesuvite_shader::spirv_val::validate_words(words, crate::run::PARITY_REQUIRED_SPIRV_ENV).is_ok()
                );
            }
        }

        assert!(run_module(&quads_mod, HwStage::Cs, &quads_only, &opts, &quad_shader).is_empty());
        assert!(run_replacement(&quads_repl, HwStage::Cs, &quads_only).is_empty());
        let linear_on_quads_mod = run_module(&linear_mod, HwStage::Cs, &quads_only, &opts, &shader);
        assert!(linear_on_quads_mod.iter().any(|i| i.code == "capability_not_admitted"));
        assert!(linear_on_quads_mod.iter().any(|i| i.code == "exec_mode_not_admitted"));
        let linear_on_quads_repl = run_replacement(&linear_repl, HwStage::Cs, &quads_only);
        assert!(linear_on_quads_repl.iter().any(|i| i.code == "capability_not_admitted"));
        assert!(linear_on_quads_repl.iter().any(|i| i.code == "exec_mode_not_admitted"));

        assert!(run_module(&linear_mod, HwStage::Cs, &linear_only, &opts, &shader).is_empty());
        assert!(run_replacement(&linear_repl, HwStage::Cs, &linear_only).is_empty());
        let quads_on_linear_mod = run_module(&quads_mod, HwStage::Cs, &linear_only, &opts, &quad_shader);
        assert!(quads_on_linear_mod.iter().any(|i| i.code == "capability_not_admitted"));
        assert!(quads_on_linear_mod.iter().any(|i| i.code == "exec_mode_not_admitted"));
        let quads_on_linear_repl = run_replacement(&quads_repl, HwStage::Cs, &linear_only);
        assert!(quads_on_linear_repl.iter().any(|i| i.code == "capability_not_admitted"));
        assert!(quads_on_linear_repl.iter().any(|i| i.code == "exec_mode_not_admitted"));

        assert!(
            run_module(&quads_mod, HwStage::Cs, &neither, &opts, &quad_shader)
                .iter()
                .any(|i| i.code == "extension_not_admitted")
        );
        assert!(
            run_replacement(&linear_repl, HwStage::Cs, &neither)
                .iter()
                .any(|i| i.code == "extension_not_admitted")
        );

        let missing_ext_mod = minimal_cs_words(
            true,
            &[CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR],
            &[],
            &[inst(op::EXECUTION_MODE, &[10, EXEC_MODE_DERIVATIVE_GROUP_LINEAR_KHR])],
        );
        assert!(
            run_module(&missing_ext_mod, HwStage::Cs, &linear_only, &opts, &shader)
                .iter()
                .any(|i| i.code == "compute_shader_derivatives_missing_extension")
        );
        let missing_ext_repl = minimal_cs_words(
            false,
            &[CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR],
            &[],
            &[inst(op::EXECUTION_MODE, &[10, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR])],
        );
        assert!(
            run_replacement(&missing_ext_repl, HwStage::Cs, &quads_only)
                .iter()
                .any(|i| i.code == "compute_shader_derivatives_missing_extension")
        );

        let nv_ext_mod = minimal_cs_words(true, &[], &["SPV_NV_compute_shader_derivatives"], &[]);
        assert!(
            run_module(&nv_ext_mod, HwStage::Cs, &quads_only, &opts, &shader)
                .iter()
                .any(|i| i.code == "unknown_extension")
        );
        let nv_ext_repl = minimal_cs_words(false, &[], &["SPV_NV_compute_shader_derivatives"], &[]);
        assert!(
            run_replacement(&nv_ext_repl, HwStage::Cs, &quads_only)
                .iter()
                .any(|i| i.code == "unknown_extension")
        );

        let ps_bad_stage = module_with(
            32,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::CAPABILITY, &[CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR]),
                inst(op::EXTENSION, &encode_str(EXT_COMPUTE_SHADER_DERIVATIVES)),
                inst(op::EXTENSION, &encode_str(EXT_MAXIMAL_RECONVERGENCE)),
                inst(op::MEMORY_MODEL, &[0, 1]),
                ep_inst(exec_model::FRAGMENT, 10, "main"),
                inst(op::EXECUTION_MODE, &[10, exec_mode::ORIGIN_UPPER_LEFT]),
                inst(op::EXECUTION_MODE, &[10, EXEC_MODE_DERIVATIVE_GROUP_LINEAR_KHR]),
                inst(op::EXECUTION_MODE, &[10, exec_mode::MAXIMALLY_RECONVERGES_KHR]),
                inst(op::TYPE_VOID, &[2]),
                inst(op::TYPE_FUNCTION, &[3, 2]),
                inst(op::FUNCTION, &[2, 10, 0, 3]),
                inst(op::LABEL, &[11]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        assert!(
            run_module(&ps_bad_stage, HwStage::Ps, &linear_only, &opts, &dummy_shader(HwStage::Ps))
                .iter()
                .any(|i| i.code == "exec_mode_invalid_stage")
        );
        assert!(
            run_replacement(&ps_bad_stage, HwStage::Ps, &linear_only)
                .iter()
                .any(|i| i.code == "exec_mode_invalid_stage")
        );
    }

    #[test]
    fn compute_shader_derivatives_rejects_both_modes_on_one_ep_allows_separate_eps() {
        let both = test_profile();
        let opts = both.spirv_options();
        let mut quad_shader = dummy_shader(HwStage::Cs);
        quad_shader.workgroup_size = Some([32, 2, 1]);

        let both_on_one_mod = minimal_cs_words_local_size(
            [32, 2, 1],
            true,
            &[CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR, CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR],
            &[EXT_COMPUTE_SHADER_DERIVATIVES],
            &[
                inst(op::EXECUTION_MODE, &[10, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR]),
                inst(op::EXECUTION_MODE, &[10, EXEC_MODE_DERIVATIVE_GROUP_LINEAR_KHR]),
            ],
        );
        let both_on_one_repl = minimal_cs_words_local_size(
            [32, 2, 1],
            false,
            &[CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR, CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR],
            &[EXT_COMPUTE_SHADER_DERIVATIVES],
            &[
                inst(op::EXECUTION_MODE, &[10, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR]),
                inst(op::EXECUTION_MODE, &[10, EXEC_MODE_DERIVATIVE_GROUP_LINEAR_KHR]),
            ],
        );
        assert!(
            run_module(&both_on_one_mod, HwStage::Cs, &both, &opts, &quad_shader)
                .iter()
                .any(|i| i.code == "conflicting_derivative_group_modes")
        );
        assert!(
            run_replacement(&both_on_one_repl, HwStage::Cs, &both)
                .iter()
                .any(|i| i.code == "conflicting_derivative_group_modes")
        );

        let separate_eps = module_with(
            32,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::CAPABILITY, &[CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR]),
                inst(op::CAPABILITY, &[CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR]),
                inst(op::EXTENSION, &encode_str(EXT_COMPUTE_SHADER_DERIVATIVES)),
                inst(op::EXTENSION, &encode_str(EXT_MAXIMAL_RECONVERGENCE)),
                inst(op::MEMORY_MODEL, &[0, 1]),
                ep_inst(exec_model::GL_COMPUTE, 10, "main_quads"),
                ep_inst(exec_model::GL_COMPUTE, 20, "main_linear"),
                inst(op::EXECUTION_MODE, &[10, exec_mode::LOCAL_SIZE, 32, 2, 1]),
                inst(op::EXECUTION_MODE, &[10, exec_mode::MAXIMALLY_RECONVERGES_KHR]),
                inst(op::EXECUTION_MODE, &[10, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR]),
                inst(op::EXECUTION_MODE, &[20, exec_mode::LOCAL_SIZE, 64, 1, 1]),
                inst(op::EXECUTION_MODE, &[20, exec_mode::MAXIMALLY_RECONVERGES_KHR]),
                inst(op::EXECUTION_MODE, &[20, EXEC_MODE_DERIVATIVE_GROUP_LINEAR_KHR]),
                inst(op::TYPE_VOID, &[2]),
                inst(op::TYPE_FUNCTION, &[3, 2]),
                inst(op::FUNCTION, &[2, 10, 0, 3]),
                inst(op::LABEL, &[11]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
                inst(op::FUNCTION, &[2, 20, 0, 3]),
                inst(op::LABEL, &[21]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        {
            let _guard = crate::run::PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                vesuvite_shader::spirv_val::validate_words(&separate_eps, crate::run::PARITY_REQUIRED_SPIRV_ENV).is_ok()
            );
        }
        assert!(run_replacement(&separate_eps, HwStage::Cs, &both).is_empty());
        assert!(
            run_module(&separate_eps, HwStage::Cs, &both, &opts, &dummy_shader(HwStage::Cs))
                .iter()
                .all(|i| i.code != "conflicting_derivative_group_modes")
        );
    }

    #[test]
    fn shader_quad_control_gating_coupling_and_lazy_omission() {
        let build_ps = |with_qc_cap: bool,
                        with_qc_ext: bool,
                        with_qc_mode: bool,
                        with_f14_ext: bool,
                        with_f14_mode: bool| {
            let mut list = vec![inst(op::CAPABILITY, &[cap::SHADER])];
            if with_qc_cap {
                list.push(inst(op::CAPABILITY, &[cap::QUAD_CONTROL_KHR]));
            }
            if with_f14_ext {
                list.push(inst(op::EXTENSION, &encode_str(EXT_MAXIMAL_RECONVERGENCE)));
            }
            if with_qc_ext {
                list.push(inst(op::EXTENSION, &encode_str(EXT_QUAD_CONTROL)));
            }
            list.push(inst(op::MEMORY_MODEL, &[0, 1]));
            list.push(ep_inst(exec_model::FRAGMENT, 10, "main"));
            list.push(inst(op::EXECUTION_MODE, &[10, exec_mode::ORIGIN_UPPER_LEFT]));
            if with_f14_mode {
                list.push(inst(op::EXECUTION_MODE, &[10, exec_mode::MAXIMALLY_RECONVERGES_KHR]));
            }
            if with_qc_mode {
                list.push(inst(op::EXECUTION_MODE, &[10, exec_mode::QUAD_DERIVATIVES_KHR]));
            }
            list.push(inst(op::TYPE_VOID, &[2]));
            list.push(inst(op::TYPE_FUNCTION, &[3, 2]));
            list.push(inst(op::FUNCTION, &[2, 10, 0, 3]));
            list.push(inst(op::LABEL, &[11]));
            list.push(inst(op::RETURN, &[]));
            list.push(inst(op::FUNCTION_END, &[]));
            module_with(32, &list)
        };

        let profile = test_profile();
        let opts = profile.spirv_options();
        let ps_shader = dummy_shader(HwStage::Ps);

        let valid_ps = build_ps(true, true, true, true, true);
        {
            let _guard = crate::run::PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                vesuvite_shader::spirv_val::validate_words(&valid_ps, crate::run::PARITY_REQUIRED_SPIRV_ENV).is_ok()
            );
        }
        assert!(run_module(&valid_ps, HwStage::Ps, &profile, &opts, &ps_shader).is_empty());
        assert!(run_replacement(&valid_ps, HwStage::Ps, &profile).is_empty());

        let omitted_ps = build_ps(false, false, false, true, true);
        assert!(run_module(&omitted_ps, HwStage::Ps, &profile, &opts, &ps_shader).is_empty());
        assert!(run_replacement(&omitted_ps, HwStage::Ps, &profile).is_empty());

        let no_qc = FeatureProfile { shader_quad_control: false, ..profile.clone() };
        let no_qc_opts = no_qc.spirv_options();
        let issues_no_qc = run_module(&valid_ps, HwStage::Ps, &no_qc, &no_qc_opts, &ps_shader);
        assert!(issues_no_qc.iter().any(|i| i.code == "capability_not_admitted"));
        assert!(issues_no_qc.iter().any(|i| i.code == "extension_not_admitted"));
        assert!(issues_no_qc.iter().any(|i| i.code == "exec_mode_not_admitted"));
        assert!(issues_no_qc.iter().any(|i| i.code == "quad_control_unexpected_when_disabled"));
        let repl_no_qc = run_replacement(&valid_ps, HwStage::Ps, &no_qc);
        assert!(repl_no_qc.iter().any(|i| i.code == "capability_not_admitted"));
        assert!(repl_no_qc.iter().any(|i| i.code == "extension_not_admitted"));
        assert!(repl_no_qc.iter().any(|i| i.code == "exec_mode_not_admitted"));

        let no_f14 = FeatureProfile { shader_maximal_reconvergence: false, ..profile.clone() };
        let no_f14_opts = no_f14.spirv_options();
        let issues_no_f14 = run_module(&valid_ps, HwStage::Ps, &no_f14, &no_f14_opts, &ps_shader);
        assert!(issues_no_f14.iter().any(|i| i.code == "capability_not_admitted"));
        assert!(issues_no_f14.iter().any(|i| i.code == "extension_not_admitted"));
        assert!(issues_no_f14.iter().any(|i| i.code == "exec_mode_not_admitted"));
        assert!(issues_no_f14.iter().any(|i| i.code == "quad_control_unexpected_when_disabled"));

        let opts_qc_off = SpirvOptions { quad_control: false, ..opts };
        assert!(
            run_module(&valid_ps, HwStage::Ps, &profile, &opts_qc_off, &ps_shader)
                .iter()
                .any(|i| i.code == "quad_control_unexpected_when_disabled")
        );

        let missing_f14_mode = build_ps(true, true, true, true, false);
        assert!(
            run_module(&missing_f14_mode, HwStage::Ps, &profile, &opts, &ps_shader)
                .iter()
                .any(|i| i.code == "quad_derivatives_missing_maximal_reconvergence")
        );
        assert!(
            run_replacement(&missing_f14_mode, HwStage::Ps, &profile)
                .iter()
                .any(|i| i.code == "quad_derivatives_missing_maximal_reconvergence")
        );

        let missing_f14_ext = build_ps(true, true, true, false, true);
        assert!(
            run_module(&missing_f14_ext, HwStage::Ps, &profile, &opts, &ps_shader)
                .iter()
                .any(|i| i.code == "quad_derivatives_missing_maximal_reconvergence_extension")
        );

        let missing_qc_ext = build_ps(true, false, true, true, true);
        assert!(
            run_module(&missing_qc_ext, HwStage::Ps, &profile, &opts, &ps_shader)
                .iter()
                .any(|i| i.code == "quad_control_missing_extension")
        );

        let missing_qc_cap = build_ps(false, true, true, true, true);
        assert!(
            run_module(&missing_qc_cap, HwStage::Ps, &profile, &opts, &ps_shader)
                .iter()
                .any(|i| i.code == "quad_derivatives_missing_capability")
        );

        let cs_bad_stage = minimal_cs_words(
            true,
            &[cap::QUAD_CONTROL_KHR],
            &[EXT_QUAD_CONTROL],
            &[inst(op::EXECUTION_MODE, &[10, exec_mode::QUAD_DERIVATIVES_KHR])],
        );
        assert!(
            run_module(&cs_bad_stage, HwStage::Cs, &profile, &opts, &dummy_shader(HwStage::Cs))
                .iter()
                .any(|i| i.code == "exec_mode_invalid_stage")
        );
        assert!(
            run_replacement(&cs_bad_stage, HwStage::Cs, &profile)
                .iter()
                .any(|i| i.code == "exec_mode_invalid_stage")
        );
    }
}

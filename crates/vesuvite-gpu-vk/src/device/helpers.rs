use super::*;

pub(super) fn pick_graphics_family(families: &[vk::QueueFamilyProperties]) -> Option<u32> {
    let full = vk::QueueFlags::GRAPHICS
        | vk::QueueFlags::COMPUTE
        | vk::QueueFlags::TRANSFER
        | vk::QueueFlags::SPARSE_BINDING;
    if let Some((i, _)) = families
        .iter()
        .enumerate()
        .find(|(_, f)| f.queue_count > 0 && f.queue_flags.contains(full))
    {
        return Some(i as u32);
    }
    let basic = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
    if let Some((i, _)) = families
        .iter()
        .enumerate()
        .find(|(_, f)| f.queue_count > 0 && f.queue_flags.contains(basic))
    {
        return Some(i as u32);
    }
    families
        .iter()
        .enumerate()
        .find(|(_, f)| f.queue_count > 0 && f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .map(|(i, _)| i as u32)
}

pub(super) fn pick_dedicated_transfer_family(families: &[vk::QueueFamilyProperties]) -> Option<u32> {
    let special = vk::QueueFlags::OPTICAL_FLOW_NV
        | vk::QueueFlags::VIDEO_DECODE_KHR
        | vk::QueueFlags::VIDEO_ENCODE_KHR;
    let pure_sparse = families.iter().enumerate().find(|(_, f)| {
        f.queue_count > 0
            && f.queue_flags
                .contains(vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING)
            && !f
                .queue_flags
                .intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | special)
    });
    if let Some((i, _)) = pure_sparse {
        return Some(i as u32);
    }
    let pure = families.iter().enumerate().find(|(_, f)| {
        f.queue_count > 0
            && f.queue_flags.contains(vk::QueueFlags::TRANSFER)
            && !f
                .queue_flags
                .intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | special)
    });
    if let Some((i, _)) = pure {
        return Some(i as u32);
    }
    families
        .iter()
        .enumerate()
        .find(|(_, f)| {
            f.queue_count > 0
                && f.queue_flags.contains(vk::QueueFlags::TRANSFER)
                && !f.queue_flags.intersects(vk::QueueFlags::GRAPHICS | special)
        })
        .map(|(i, _)| i as u32)
}

pub(super) fn allow_dedicated_copy_queue(is_amd: bool, env_val: Option<&str>) -> bool {
    if is_amd {
        return false;
    }
    if let Some(v) = env_val {
        let t = v.trim();
        if t == "0"
            || t.eq_ignore_ascii_case("false")
            || t.eq_ignore_ascii_case("off")
            || t.eq_ignore_ascii_case("no")
        {
            return false;
        }
    }
    true
}

pub(super) fn pick_copy_queue(
    families: &[vk::QueueFamilyProperties],
    gfx_family: u32,
    is_amd: bool,
    env_override: Option<&str>,
) -> (u32, u32) {
    if allow_dedicated_copy_queue(is_amd, env_override)
        && let Some(fam) = pick_dedicated_transfer_family(families)
    {
        return (fam, 0);
    }
    let gfx_count = families[gfx_family as usize].queue_count;
    if gfx_count >= 3 {
        (gfx_family, 2)
    } else if gfx_count >= 2 {
        (gfx_family, 1)
    } else {
        (gfx_family, 0)
    }
}

pub(super) fn pick_optical_flow_family(families: &[vk::QueueFamilyProperties]) -> Option<u32> {
    families
        .iter()
        .enumerate()
        .find(|(_, f)| f.queue_count > 0 && f.queue_flags.contains(vk::QueueFlags::OPTICAL_FLOW_NV))
        .map(|(i, _)| i as u32)
}

pub(super) fn has_ext(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter()
        .any(|e| e.extension_name_as_c_str().ok() == Some(name))
}

pub(crate) fn parse_default_on_env(val: Option<&str>) -> bool {
    let Some(v) = val else {
        return true;
    };
    let t = v.trim();
    !(t == "0"
        || t.eq_ignore_ascii_case("false")
        || t.eq_ignore_ascii_case("off")
        || t.eq_ignore_ascii_case("no"))
}

pub(super) fn parse_maint8_env(val: Option<&str>) -> bool {
    parse_default_on_env(val)
}

pub(super) fn parse_robust_access_env(val: Option<&str>) -> bool {
    parse_default_off_env(val)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RobustAccessPlan {
    pub robust_buffer_access: bool,
    pub robust_buffer_access2: bool,
    pub robust_image_access2: bool,
}

impl RobustAccessPlan {
    pub(super) const fn desc_buffer_uses_robust_sizes(self) -> bool {
        self.robust_buffer_access || self.robust_buffer_access2
    }
}

// VUID-VkPhysicalDeviceRobustness2FeaturesEXT-robustBufferAccess2-04000 requires robustBufferAccess alongside robustBufferAccess2.
pub(super) fn robust_access_plan(
    want_robust: bool,
    has_robust_buffer: bool,
    has_robustness2_ext: bool,
    has_robust_buffer2: bool,
    has_robust_image2: bool,
) -> RobustAccessPlan {
    if !want_robust {
        return RobustAccessPlan::default();
    }
    RobustAccessPlan {
        robust_buffer_access: has_robust_buffer,
        robust_buffer_access2: has_robustness2_ext && has_robust_buffer && has_robust_buffer2,
        robust_image_access2: has_robustness2_ext && has_robust_image2,
    }
}

pub(super) fn parse_robust_ssbo_loads_env(val: Option<&str>) -> bool {
    parse_default_on_env(val)
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PipelineRobustnessSsbo2Facts<'a> {
    pub env_on: bool,
    pub pipeline_robustness_enabled: bool,
    pub has_robustness2_ext: bool,
    pub robust_buffer_access2_supported: bool,
    pub null_descriptor_enabled: bool,
    pub robust_storage_buffer_access_size_alignment: vk::DeviceSize,
    pub robust_buffer_access_update_after_bind: bool,
    pub storage_buffer_uab_enabled: bool,
    pub storage_texel_buffer_uab_enabled: bool,
    pub desc_buffer_props: Option<&'a vk::PhysicalDeviceDescriptorBufferPropertiesEXT<'a>>,
}

// Ok admits per-pipeline storageBuffers = ROBUST_BUFFER_ACCESS_2 (VUID-06931 needs RBA2 supported, not enabled); Err names the failed gate.
pub(super) fn admit_pipeline_robustness_ssbo2(
    f: &PipelineRobustnessSsbo2Facts<'_>,
) -> Result<(), &'static str> {
    if !f.env_on {
        return Err("off(VSV_VK_ROBUST_SSBO_LOADS=0)");
    }
    if !f.pipeline_robustness_enabled {
        return Err("off(pipelineRobustness unavailable)");
    }
    if !f.has_robustness2_ext || !f.robust_buffer_access2_supported {
        return Err("off(robustBufferAccess2 unsupported)");
    }
    if !f.null_descriptor_enabled {
        return Err("off(nullDescriptor not enabled)");
    }
    let align = f.robust_storage_buffer_access_size_alignment;
    if align == 0 || align > 4 {
        return Err("off(robustStorageBufferAccessSizeAlignment not in 1..=4)");
    }
    if (f.storage_buffer_uab_enabled || f.storage_texel_buffer_uab_enabled)
        && !f.robust_buffer_access_update_after_bind
    {
        return Err("off(robustBufferAccessUpdateAfterBind false with storage UAB, VUID-10636)");
    }
    if let Some(p) = f.desc_buffer_props {
        let same = |plain: usize, robust: usize| plain != 0 && plain == robust;
        if !same(p.storage_buffer_descriptor_size, p.robust_storage_buffer_descriptor_size)
            || !same(
                p.storage_texel_buffer_descriptor_size,
                p.robust_storage_texel_buffer_descriptor_size,
            )
        {
            return Err("off(descriptor buffer robust storage descriptor size differs)");
        }
    }
    Ok(())
}

pub(crate) fn depth_bias_control_caps(
    ext: bool,
    queried: &vk::PhysicalDeviceDepthBiasControlFeaturesEXT<'_>,
) -> DepthBiasControlCaps {
    if !ext || queried.depth_bias_control != vk::TRUE {
        return DepthBiasControlCaps::default();
    }
    DepthBiasControlCaps {
        depth_bias_control: true,
        force_unorm: queried.least_representable_value_force_unorm_representation == vk::TRUE,
        float_representation: queried.float_representation == vk::TRUE,
        exact: queried.depth_bias_exact == vk::TRUE,
    }
}

// Forces exact D3D12 depth bias scaling and UNORM step when D24S8 falls back to D32S8 (VUID 08947/08949).
pub(crate) fn depth_bias_representation_info(
    caps: DepthBiasControlCaps,
    force_unorm: bool,
) -> Option<vk::DepthBiasRepresentationInfoEXT<'static>> {
    if !caps.depth_bias_control {
        return None;
    }
    let repr = if force_unorm && caps.force_unorm {
        vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORCE_UNORM
    } else {
        vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORMAT
    };
    let exact = caps.exact;
    if repr == vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORMAT && !exact {
        return None;
    }
    Some(
        vk::DepthBiasRepresentationInfoEXT::default()
            .depth_bias_representation(repr)
            .depth_bias_exact(exact),
    )
}

// VK_EXT_border_color_swizzle depends on VK_EXT_custom_border_color in Vulkan.
pub(crate) fn border_color_swizzle_caps(
    has_custom_border_ext: bool,
    has_ext: bool,
    queried: &vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT<'_>,
) -> BorderColorSwizzleCaps {
    if !has_custom_border_ext || !has_ext || queried.border_color_swizzle != vk::TRUE {
        return BorderColorSwizzleCaps::default();
    }
    BorderColorSwizzleCaps {
        border_color_swizzle: true,
        from_image: queried.border_color_swizzle_from_image == vk::TRUE,
    }
}

pub(crate) fn feature_ext_enabled(has_ext: bool, feature: vk::Bool32) -> bool {
    has_ext && feature == vk::TRUE
}

pub(crate) fn parse_default_off_env(val: Option<&str>) -> bool {
    let Some(v) = val else {
        return false;
    };
    let t = v.trim();
    t == "1"
        || t.eq_ignore_ascii_case("true")
        || t.eq_ignore_ascii_case("on")
        || t.eq_ignore_ascii_case("yes")
}

pub(super) fn parse_pipeline_binary_env(val: Option<&str>) -> bool {
    parse_default_on_env(val)
}

pub(super) fn parse_pipeline_binary_disable_internal_cache_env(val: Option<&str>) -> bool {
    parse_default_on_env(val)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PipelineBinaryPlan {
    pub enable: bool,
    pub disable_internal_cache: bool,
}

// disableInternalCache may only be set when the driver reports internal cache control (VUID 09602).
pub(super) fn pipeline_binary_decision(
    env_on: bool,
    has_ext: bool,
    has_feature: bool,
    maint5_enabled: bool,
    disable_internal_cache_enabled: bool,
    caps: PipelineBinaryCaps,
) -> PipelineBinaryPlan {
    let enable = env_on && has_ext && has_feature && maint5_enabled && !caps.prefers_internal_cache;
    PipelineBinaryPlan {
        enable,
        disable_internal_cache: enable
            && caps.internal_cache_control
            && disable_internal_cache_enabled,
    }
}

// Both the EDS3 bit and VK_EXT_depth_clip_enable's depth_clip_enable are required (vkCmdSetDepthClipEnableEXT-09423).
pub(crate) fn eds3_caps(
    ext: bool,
    queried: &vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'_>,
    depth_clip_feature: bool,
    env_on: bool,
) -> Eds3Caps {
    let active = ext && env_on;
    Eds3Caps {
        depth_clip: active
            && depth_clip_feature
            && queried.extended_dynamic_state3_depth_clip_enable == vk::TRUE,
        polygon_mode: active && queried.extended_dynamic_state3_polygon_mode == vk::TRUE,
    }
}

// FAIL_ON_PIPELINE_COMPILE_REQUIRED needs pipelineCreationCacheControl (GPCI-02878).
pub(crate) fn smi_enabled(ext: bool, feature: bool, pcc: bool, env_on: bool) -> bool {
    ext && feature && pcc && env_on
}

pub(crate) fn gpl_lto_enabled(gpl_enabled: bool, env_on: bool) -> bool {
    gpl_enabled && env_on
}

// With VK_KHR_pipeline_binary active, stage libs restore from pbin so live LTO defaults off unless opted in.
pub(crate) fn gpl_lto_live_enabled(
    gpl_enabled: bool,
    pipeline_binary_active: bool,
    env_val: Option<&str>,
) -> bool {
    if !gpl_enabled {
        return false;
    }
    if pipeline_binary_active {
        parse_default_off_env(env_val)
    } else {
        parse_default_on_env(env_val)
    }
}

pub fn parse_desc_buffer_env(val: Option<&str>) -> bool {
    parse_default_on_env(val)
}

pub(crate) fn subgroup_size_control_caps(
    features: &vk::PhysicalDeviceVulkan13Features<'_>,
    props: &vk::PhysicalDeviceSubgroupSizeControlProperties<'_>,
) -> SubgroupSizeControlCaps {
    let subgroup_size_control = features.subgroup_size_control == vk::TRUE;
    let compute_full_subgroups = features.compute_full_subgroups == vk::TRUE;
    if !subgroup_size_control {
        return SubgroupSizeControlCaps {
            subgroup_size_control,
            compute_full_subgroups,
            ..Default::default()
        };
    }
    SubgroupSizeControlCaps {
        subgroup_size_control,
        compute_full_subgroups,
        min_subgroup_size: props.min_subgroup_size,
        max_subgroup_size: props.max_subgroup_size,
        max_compute_workgroup_subgroups: props.max_compute_workgroup_subgroups,
        required_subgroup_size_stages: props.required_subgroup_size_stages,
    }
}

// Bit positions match `vesuvite_shader::emit_spirv::SubgroupPinStages` (verified in `device/tests.rs`).
const PIN_STAGE_HS: u32 = 1 << 1;
const PIN_STAGE_ES: u32 = 1 << 2;
const PIN_STAGE_GS: u32 = 1 << 3;
const PIN_STAGE_VS: u32 = 1 << 4;
const PIN_STAGE_PS: u32 = 1 << 5;
const PIN_STAGE_MS: u32 = 1 << 6;
const PIN_STAGE_CS: u32 = 1 << 7;

const PIN_STAGE_BITS: [(vk::ShaderStageFlags, u32); 7] = [
    (vk::ShaderStageFlags::VERTEX, PIN_STAGE_VS),
    (vk::ShaderStageFlags::FRAGMENT, PIN_STAGE_PS),
    (vk::ShaderStageFlags::MESH_EXT, PIN_STAGE_MS),
    (vk::ShaderStageFlags::COMPUTE, PIN_STAGE_CS),
    (vk::ShaderStageFlags::GEOMETRY, PIN_STAGE_GS),
    (vk::ShaderStageFlags::TESSELLATION_CONTROL, PIN_STAGE_HS),
    (vk::ShaderStageFlags::TESSELLATION_EVALUATION, PIN_STAGE_ES),
];

impl SubgroupSizeControlCaps {
    fn can_pin(self, stage: vk::ShaderStageFlags, size: u32) -> bool {
        self.subgroup_size_control
            && !stage.is_empty()
            && self.required_subgroup_size_stages.contains(stage)
            && size.is_power_of_two()
            && self.min_subgroup_size != 0
            && size >= self.min_subgroup_size
            && size <= self.max_subgroup_size
    }

    /// `SubgroupPinStages` bits of the stages pinnable to `size`; `LS` is never set and `TASK_EXT` has no hardware-stage bit.
    pub fn pin_stage_mask(self, size: u32) -> u32 {
        PIN_STAGE_BITS
            .iter()
            .filter(|&&(stage, _)| self.can_pin(stage, size))
            .fold(0, |mask, &(_, bit)| mask | bit)
    }

    pub fn resolve_stage(
        self,
        stage: vk::ShaderStageFlags,
        requested: Option<u32>,
        workgroup_size: Option<[u32; 3]>,
        full_subgroups_eligible: bool,
    ) -> StageSubgroupPlan {
        let Some(size) = requested.filter(|&s| s > 0) else {
            return StageSubgroupPlan::default();
        };
        if !self.can_pin(stage, size) {
            return StageSubgroupPlan::default();
        }
        let workgroup_stage = stage.intersects(
            vk::ShaderStageFlags::COMPUTE
                | vk::ShaderStageFlags::MESH_EXT
                | vk::ShaderStageFlags::TASK_EXT,
        );
        if workgroup_stage && self.max_compute_workgroup_subgroups > 0 {
            let Some([x, y, z]) = workgroup_size else {
                return StageSubgroupPlan::default();
            };
            let total = u64::from(x.max(1))
                .saturating_mul(u64::from(y.max(1)))
                .saturating_mul(u64::from(z.max(1)));
            let max_invocations =
                u64::from(size).saturating_mul(u64::from(self.max_compute_workgroup_subgroups));
            if total > max_invocations {
                return StageSubgroupPlan::default();
            }
        }
        let require_full_subgroups =
            self.compute_full_subgroups && workgroup_stage && full_subgroups_eligible;
        StageSubgroupPlan {
            required_subgroup_size: Some(size),
            require_full_subgroups,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FloatControlCaps {
    pub ftz32: bool,
    pub preserve32: bool,
    pub float16_controls: bool,
    pub float_controls_32_only: bool,
    pub denorm_behavior_independence: u8,
    pub rounding_mode_independence: u8,
}

const FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY: u8 = 0;
const FLOAT_CONTROLS_INDEPENDENCE_ALL: u8 = 1;
const FLOAT_CONTROLS_INDEPENDENCE_NONE: u8 = 2;

fn independence_raw(v: vk::ShaderFloatControlsIndependence) -> u8 {
    u8::try_from(v.as_raw()).unwrap_or(FLOAT_CONTROLS_INDEPENDENCE_NONE)
}

pub(crate) fn float_control_caps(
    props: &vk::PhysicalDeviceFloatControlsProperties<'_>,
) -> FloatControlCaps {
    let denorm = independence_raw(props.denorm_behavior_independence);
    let rounding = independence_raw(props.rounding_mode_independence);
    let f32_independent = |v: u8| {
        v == FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY || v == FLOAT_CONTROLS_INDEPENDENCE_ALL
    };
    let f16_modes = props.shader_denorm_preserve_float16 == vk::TRUE
        && props.shader_rounding_mode_rte_float16 == vk::TRUE
        && props.shader_signed_zero_inf_nan_preserve_float16 == vk::TRUE;
    let float_controls_32_only = f32_independent(denorm)
        && f32_independent(rounding)
        && (denorm == FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY
            || rounding == FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY)
        && f16_modes
        && props.shader_denorm_preserve_float64 == vk::TRUE
        && props.shader_rounding_mode_rte_float64 == vk::TRUE;
    FloatControlCaps {
        ftz32: props.shader_denorm_flush_to_zero_float32 == vk::TRUE
            && props.shader_rounding_mode_rte_float32 == vk::TRUE
            && f32_independent(denorm)
            && f32_independent(rounding),
        preserve32: props.shader_denorm_preserve_float32 == vk::TRUE
            && props.shader_rounding_mode_rte_float32 == vk::TRUE
            && f32_independent(denorm)
            && f32_independent(rounding),
        float16_controls: (f16_modes
            && denorm == FLOAT_CONTROLS_INDEPENDENCE_ALL
            && rounding == FLOAT_CONTROLS_INDEPENDENCE_ALL)
            || float_controls_32_only,
        float_controls_32_only,
        denorm_behavior_independence: denorm,
        rounding_mode_independence: rounding,
    }
}

const RDNA2_PLUS_PCI_IDS: &[std::ops::RangeInclusive<u32>] = &[
    0x73A0..=0x73BF,
    0x73C0..=0x73DF,
    0x73E0..=0x73FF,
    0x7420..=0x743F,
    0x163F..=0x163F,
    0x1681..=0x1681,
    0x164E..=0x164E,
    0x1506..=0x1506,
    0x7440..=0x745F,
    0x7460..=0x747F,
    0x7480..=0x749F,
    0x15BF..=0x15BF,
    0x15C8..=0x15C8,
    0x1900..=0x1900,
    0x150E..=0x150E,
    0x1586..=0x1586,
    0x1114..=0x1114,
    0x7550..=0x759F,
];

const RDNA2_PLUS_CODENAMES: &[&str] = &[
    "NAVI21", "NAVI22", "NAVI23", "NAVI24", "VANGOGH", "REMBRANDT", "RAPHAEL_MENDOCINO",
    "RAPHAEL", "MENDOCINO", "PHOENIX", "PHOENIX2", "HAWK_POINT", "NAVI31", "NAVI32", "NAVI33",
    "NAVI44", "NAVI48", "STRIX1", "STRIX", "STRIX_HALO", "KRACKAN", "GFX1030", "GFX1031",
    "GFX1032", "GFX1033", "GFX1034", "GFX1035", "GFX1036", "GFX1100", "GFX1101", "GFX1102",
    "GFX1103", "GFX1150", "GFX1151", "GFX1152", "GFX1153", "GFX1200", "GFX1201",
];

fn rdna2_plus_codename(device_name: &str) -> bool {
    device_name
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .any(|tok| RDNA2_PLUS_CODENAMES.iter().any(|name| tok.eq_ignore_ascii_case(name)))
}

pub fn detect_host_isa_rdna2_aco(
    driver_id: i32,
    driver_version: u32,
    device_id: u32,
    device_name: &str,
    radv_debug_env: Option<&str>,
) -> bool {
    if driver_id != vk::DriverId::MESA_RADV.as_raw() {
        return false;
    }
    let mesa = (driver_version >> 22, (driver_version >> 12) & 0x3ff);
    if mesa < (26, 3) {
        return false;
    }
    if radv_debug_env
        .unwrap_or_default()
        .split(',')
        .any(|t| t.trim().eq_ignore_ascii_case("llvm"))
    {
        return false;
    }
    RDNA2_PLUS_PCI_IDS.iter().any(|r| r.contains(&device_id)) || rdna2_plus_codename(device_name)
}

pub struct CapabilityFacts<'a> {
    pub shader_float16: bool,
    pub shader_int8: bool,
    pub float_controls: &'a vk::PhysicalDeviceFloatControlsProperties<'a>,
    pub subgroup_size_control: SubgroupSizeControlCaps,
    pub null_descriptor: bool,
    pub pipeline_robustness_ssbo2: bool,
    pub has_maintenance8: bool,
    pub zero_init_workgroup_memory: bool,
    pub host_isa_rdna2_aco: bool,
    pub identity: &'a super::pipeline_binary::DeviceIdentity,
}

pub fn publish_capability_facts(caps: &mut DeviceCapabilities, facts: &CapabilityFacts<'_>) {
    let fc = float_control_caps(facts.float_controls);
    caps.shader_float16 = facts.shader_float16;
    caps.shader_int8 = facts.shader_int8;
    caps.ftz32 = fc.ftz32;
    caps.preserve32 = fc.preserve32;
    caps.float16_controls = fc.float16_controls;
    caps.float_controls_32_only = fc.float_controls_32_only;
    caps.denorm_behavior_independence = fc.denorm_behavior_independence;
    caps.rounding_mode_independence = fc.rounding_mode_independence;
    caps.pin32_stages = facts.subgroup_size_control.pin_stage_mask(32);
    caps.pin64_stages = facts.subgroup_size_control.pin_stage_mask(64);
    caps.compute_full_subgroups = facts.subgroup_size_control.compute_full_subgroups;
    caps.null_descriptor = facts.null_descriptor;
    caps.pipeline_robustness_ssbo2 = facts.pipeline_robustness_ssbo2;
    caps.has_maintenance8 = facts.has_maintenance8;
    caps.zero_init_workgroup_memory = facts.zero_init_workgroup_memory;
    caps.host_isa_rdna2_aco = facts.host_isa_rdna2_aco;
    caps.vendor_id = facts.identity.vendor_id;
    caps.driver_id = u32::try_from(facts.identity.driver_id).unwrap_or(0);
    caps.driver_version = facts.identity.driver_version;
    caps.device_uuid = facts.identity.device_uuid;
    caps.pipeline_cache_uuid = facts.identity.pipeline_cache_uuid;
}

pub(super) fn vk_err(op: &str, err: vk::Result) -> BackendError {
    match err {
        vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
            BackendError::OutOfMemory(format!("{op}: {err:?}"))
        }
        vk::Result::ERROR_DEVICE_LOST => BackendError::DeviceLost(format!("{op}: {err:?}")),
        _ => BackendError::Driver {
            code: err.as_raw() as i64,
            message: format!("{op}: {err:?}"),
        },
    }
}

#[cfg(test)]
mod subgroup_tests {
    use super::*;

    #[test]
    fn subgroup_size_control_caps_maps_features_and_properties() {
        let stages = vk::ShaderStageFlags::COMPUTE
            | vk::ShaderStageFlags::FRAGMENT
            | vk::ShaderStageFlags::MESH_EXT;
        let props = vk::PhysicalDeviceSubgroupSizeControlProperties::default()
            .min_subgroup_size(32)
            .max_subgroup_size(64)
            .max_compute_workgroup_subgroups(32)
            .required_subgroup_size_stages(stages);

        let enabled_feats = vk::PhysicalDeviceVulkan13Features::default()
            .subgroup_size_control(true)
            .compute_full_subgroups(true);
        let enabled = subgroup_size_control_caps(&enabled_feats, &props);
        assert_eq!(
            enabled,
            SubgroupSizeControlCaps {
                subgroup_size_control: true,
                compute_full_subgroups: true,
                min_subgroup_size: 32,
                max_subgroup_size: 64,
                max_compute_workgroup_subgroups: 32,
                required_subgroup_size_stages: stages,
            }
        );

        let disabled_feats = vk::PhysicalDeviceVulkan13Features::default()
            .subgroup_size_control(false)
            .compute_full_subgroups(true);
        let disabled = subgroup_size_control_caps(&disabled_feats, &props);
        assert_eq!(
            disabled,
            SubgroupSizeControlCaps {
                subgroup_size_control: false,
                compute_full_subgroups: true,
                min_subgroup_size: 0,
                max_subgroup_size: 0,
                max_compute_workgroup_subgroups: 0,
                required_subgroup_size_stages: vk::ShaderStageFlags::empty(),
            }
        );
    }

    #[test]
    fn resolve_stage_enforces_feature_stage_mask_range_power_of_two_and_workgroup_limit() {
        let caps = SubgroupSizeControlCaps {
            subgroup_size_control: true,
            compute_full_subgroups: true,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            max_compute_workgroup_subgroups: 16,
            required_subgroup_size_stages: vk::ShaderStageFlags::COMPUTE
                | vk::ShaderStageFlags::VERTEX
                | vk::ShaderStageFlags::FRAGMENT
                | vk::ShaderStageFlags::MESH_EXT
                | vk::ShaderStageFlags::TASK_EXT,
        };
        let empty = StageSubgroupPlan::default();

        assert_eq!(caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, None, Some([64, 1, 1]), false), empty);
        assert_eq!(caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(0), Some([64, 1, 1]), false), empty);

        for bad in [3, 24, 48] {
            assert_eq!(
                caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(bad), Some([64, 1, 1]), false),
                empty
            );
        }

        let no_ctrl = SubgroupSizeControlCaps { subgroup_size_control: false, ..caps };
        assert_eq!(
            no_ctrl.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(32), Some([64, 1, 1]), true),
            empty
        );

        let zero_min = SubgroupSizeControlCaps { min_subgroup_size: 0, ..caps };
        assert_eq!(
            zero_min.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(32), Some([64, 1, 1]), true),
            empty
        );

        assert_eq!(
            caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(16), Some([64, 1, 1]), true),
            empty
        );
        assert_eq!(
            caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(128), Some([64, 1, 1]), false),
            empty
        );

        assert_eq!(
            caps.resolve_stage(vk::ShaderStageFlags::GEOMETRY, Some(32), None, false),
            empty
        );
        assert_eq!(
            caps.resolve_stage(vk::ShaderStageFlags::empty(), Some(32), None, false),
            empty
        );

        assert_eq!(
            caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(32), Some([32, 16, 1]), true),
            StageSubgroupPlan {
                required_subgroup_size: Some(32),
                require_full_subgroups: true,
            }
        );
        assert_eq!(
            caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(32), Some([32, 17, 1]), true),
            empty
        );
        assert_eq!(
            caps.resolve_stage(vk::ShaderStageFlags::MESH_EXT, Some(32), Some([32, 16, 1]), true),
            StageSubgroupPlan {
                required_subgroup_size: Some(32),
                require_full_subgroups: true,
            }
        );
        assert_eq!(
            caps.resolve_stage(vk::ShaderStageFlags::MESH_EXT, Some(32), Some([32, 17, 1]), true),
            empty
        );
        assert_eq!(
            caps.resolve_stage(vk::ShaderStageFlags::TASK_EXT, Some(32), Some([32, 16, 1]), true),
            StageSubgroupPlan {
                required_subgroup_size: Some(32),
                require_full_subgroups: true,
            }
        );
        assert_eq!(
            caps.resolve_stage(vk::ShaderStageFlags::TASK_EXT, Some(32), Some([32, 17, 1]), true),
            empty
        );

        let no_full = SubgroupSizeControlCaps { compute_full_subgroups: false, ..caps };
        assert_eq!(
            no_full.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(32), Some([64, 1, 1]), true),
            StageSubgroupPlan {
                required_subgroup_size: Some(32),
                require_full_subgroups: false,
            }
        );

        assert_eq!(
            caps.resolve_stage(vk::ShaderStageFlags::VERTEX, Some(32), Some([64, 1, 1]), true),
            StageSubgroupPlan {
                required_subgroup_size: Some(32),
                require_full_subgroups: false,
            }
        );
        assert_eq!(
            caps.resolve_stage(vk::ShaderStageFlags::FRAGMENT, Some(32), Some([64, 1, 1]), true),
            StageSubgroupPlan {
                required_subgroup_size: Some(32),
                require_full_subgroups: false,
            }
        );

        assert_eq!(
            caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(32), Some([48, 1, 1]), false),
            StageSubgroupPlan {
                required_subgroup_size: Some(32),
                require_full_subgroups: false,
            }
        );
        for stage in [
            vk::ShaderStageFlags::COMPUTE,
            vk::ShaderStageFlags::MESH_EXT,
            vk::ShaderStageFlags::TASK_EXT,
        ] {
            assert_eq!(caps.resolve_stage(stage, Some(32), None, false), empty);
        }
        let unbounded = SubgroupSizeControlCaps { max_compute_workgroup_subgroups: 0, ..caps };
        for stage in [
            vk::ShaderStageFlags::COMPUTE,
            vk::ShaderStageFlags::MESH_EXT,
            vk::ShaderStageFlags::TASK_EXT,
        ] {
            assert_eq!(
                unbounded.resolve_stage(stage, Some(32), None, false),
                StageSubgroupPlan {
                    required_subgroup_size: Some(32),
                    require_full_subgroups: false,
                }
            );
        }
        let with_geom = SubgroupSizeControlCaps {
            required_subgroup_size_stages: caps.required_subgroup_size_stages
                | vk::ShaderStageFlags::GEOMETRY,
            ..caps
        };
        for stage in [
            vk::ShaderStageFlags::VERTEX,
            vk::ShaderStageFlags::FRAGMENT,
            vk::ShaderStageFlags::GEOMETRY,
        ] {
            assert_eq!(
                with_geom.resolve_stage(stage, Some(32), None, false),
                StageSubgroupPlan {
                    required_subgroup_size: Some(32),
                    require_full_subgroups: false,
                }
            );
        }

        assert_eq!(
            caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(64), Some([128, 2, 1]), true),
            StageSubgroupPlan {
                required_subgroup_size: Some(64),
                require_full_subgroups: true,
            }
        );
        assert_eq!(
            caps.resolve_stage(vk::ShaderStageFlags::MESH_EXT, Some(32), Some([64, 1, 1]), true),
            StageSubgroupPlan {
                required_subgroup_size: Some(32),
                require_full_subgroups: true,
            }
        );
        assert_eq!(
            caps.resolve_stage(vk::ShaderStageFlags::TASK_EXT, Some(32), Some([32, 1, 1]), true),
            StageSubgroupPlan {
                required_subgroup_size: Some(32),
                require_full_subgroups: true,
            }
        );
    }
}

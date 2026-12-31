use std::ffi::c_void;

use ash::vk;

use crate::model::{CacheModeCaps, DeviceKind, DriverKind, GpuInfo, GpuReport};

const STYPE_PHYSICAL_DEVICE_MAINTENANCE8_FEATURES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_574_000);
const STYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_483_000);
const STYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_PROPERTIES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_483_004);

#[allow(dead_code)]
#[repr(C)]
struct PhysicalDeviceMaintenance8FeaturesKHR {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    maintenance8: vk::Bool32,
}

impl Default for PhysicalDeviceMaintenance8FeaturesKHR {
    fn default() -> Self {
        Self {
            s_type: STYPE_PHYSICAL_DEVICE_MAINTENANCE8_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            maintenance8: vk::FALSE,
        }
    }
}

unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDeviceMaintenance8FeaturesKHR {}

#[allow(dead_code)]
#[repr(C)]
struct PhysicalDevicePipelineBinaryFeaturesKHR {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pipeline_binaries: vk::Bool32,
}

impl Default for PhysicalDevicePipelineBinaryFeaturesKHR {
    fn default() -> Self {
        Self {
            s_type: STYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            pipeline_binaries: vk::FALSE,
        }
    }
}

unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDevicePipelineBinaryFeaturesKHR {}

#[allow(dead_code)]
#[repr(C)]
struct PhysicalDevicePipelineBinaryPropertiesKHR {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pipeline_binary_internal_cache: vk::Bool32,
    pipeline_binary_internal_cache_control: vk::Bool32,
    pipeline_binary_prefers_internal_cache: vk::Bool32,
    pipeline_binary_precompiled_internal_cache: vk::Bool32,
    pipeline_binary_compressed_data: vk::Bool32,
}

impl Default for PhysicalDevicePipelineBinaryPropertiesKHR {
    fn default() -> Self {
        Self {
            s_type: STYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_PROPERTIES_KHR,
            p_next: std::ptr::null_mut(),
            pipeline_binary_internal_cache: vk::FALSE,
            pipeline_binary_internal_cache_control: vk::FALSE,
            pipeline_binary_prefers_internal_cache: vk::FALSE,
            pipeline_binary_precompiled_internal_cache: vk::FALSE,
            pipeline_binary_compressed_data: vk::FALSE,
        }
    }
}

unsafe impl vk::ExtendsPhysicalDeviceProperties2 for PhysicalDevicePipelineBinaryPropertiesKHR {}

const CHECKLIST_EXTS: [&str; 9] = [
    "VK_EXT_descriptor_buffer",
    "VK_EXT_graphics_pipeline_library",
    "VK_KHR_pipeline_binary",
    "VK_KHR_maintenance5",
    "VK_KHR_ray_query",
    "VK_KHR_acceleration_structure",
    "VK_EXT_mesh_shader",
    "VK_NV_optical_flow",
    "VK_NV_low_latency2",
];

#[derive(Debug, thiserror::Error)]
pub enum GpuProbeError {
    #[error("the Vulkan loader is not installed ({0})")]
    LoaderMissing(String),
    #[error("Vulkan instance creation failed ({0})")]
    Instance(String),
    #[error("no Vulkan devices found")]
    NoDevices,
}

struct InstanceGuard {
    instance: ash::Instance,
    _entry: ash::Entry,
}

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        // Destroy the instance before `_entry` unloads the Vulkan loader library.
        unsafe { self.instance.destroy_instance(None) };
    }
}

pub fn probe(device_filter: Option<&str>) -> Result<GpuReport, GpuProbeError> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| probe_inner(device_filter))) {
        Ok(res) => res,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("unknown panic");
            Err(GpuProbeError::Instance(format!("panic: {msg}")))
        }
    }
}

fn probe_inner(device_filter: Option<&str>) -> Result<GpuReport, GpuProbeError> {
    let entry =
        unsafe { ash::Entry::load() }.map_err(|e| GpuProbeError::LoaderMissing(e.to_string()))?;

    let loader_raw = unsafe { entry.try_enumerate_instance_version() }
        .map_err(|e| GpuProbeError::Instance(e.to_string()))?
        .unwrap_or(vk::API_VERSION_1_0);
    let loader_api = decode_api_version(loader_raw);
    let req_api = vk::make_api_version(0, loader_api.0, loader_api.1, 0).min(vk::API_VERSION_1_3);

    let app_info = vk::ApplicationInfo::default()
        .application_name(c"vesuvite-launcher")
        .api_version(req_api);
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    let instance = unsafe { entry.create_instance(&create_info, None) }
        .map_err(|e| GpuProbeError::Instance(e.to_string()))?;
    let guard = InstanceGuard {
        instance,
        _entry: entry,
    };

    let pdevices = unsafe { guard.instance.enumerate_physical_devices() }
        .map_err(|e| GpuProbeError::Instance(e.to_string()))?;
    if pdevices.is_empty() {
        return Err(GpuProbeError::NoDevices);
    }

    let mut all = Vec::with_capacity(pdevices.len());
    for pdevice in pdevices {
        all.push(query_device(&guard.instance, pdevice, loader_api));
    }

    let filter = device_filter
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let (chosen_idx, filter_matched) =
        select(&all, filter.as_deref()).ok_or(GpuProbeError::NoDevices)?;
    let chosen = all[chosen_idx].clone();

    Ok(GpuReport {
        chosen,
        all,
        filter,
        filter_matched,
        loader_api,
    })
}

fn query_device(
    instance: &ash::Instance,
    pdevice: vk::PhysicalDevice,
    loader_api: (u32, u32, u32),
) -> GpuInfo {
    let base_props = unsafe { instance.get_physical_device_properties(pdevice) };
    let api_version = decode_api_version(base_props.api_version);

    let dev_exts =
        unsafe { instance.enumerate_device_extension_properties(pdevice) }.unwrap_or_default();
    let has_dev_ext = |name: &str| {
        dev_exts.iter().any(|e| {
            e.extension_name_as_c_str()
                .ok()
                .and_then(|c| c.to_str().ok())
                == Some(name)
        })
    };
    let extensions: Vec<(&'static str, bool)> = CHECKLIST_EXTS
        .iter()
        .map(|&ext| (ext, has_dev_ext(ext)))
        .collect();

    let has_desc_buf = has_dev_ext("VK_EXT_descriptor_buffer");
    let has_gpl = has_dev_ext("VK_EXT_graphics_pipeline_library");
    let has_gpl_pair = has_gpl && has_dev_ext("VK_KHR_pipeline_library");
    let has_pb_ext = has_dev_ext("VK_KHR_pipeline_binary");
    let has_maint5_ext = api_version >= (1, 4, 0) || has_dev_ext("VK_KHR_maintenance5");
    let has_maint8_ext = has_dev_ext("VK_KHR_maintenance8");
    let has_eds3_ext = has_dev_ext("VK_EXT_extended_dynamic_state3");
    let has_depth_clip_ext = has_dev_ext("VK_EXT_depth_clip_enable");
    let has_depth_bias_control_ext = has_dev_ext("VK_EXT_depth_bias_control");
    let has_depth_clamp_zero_one_ext = has_dev_ext("VK_EXT_depth_clamp_zero_one");
    let has_robustness2_ext = has_dev_ext("VK_EXT_robustness2");
    let has_pipeline_robustness_ext = has_dev_ext("VK_EXT_pipeline_robustness");
    let query_v12 = loader_api >= (1, 2, 0) && api_version >= (1, 2, 0);
    let can_query_v2 = loader_api >= (1, 1, 0) && api_version >= (1, 1, 0);

    let (
        props,
        driver,
        driver_name,
        driver_info,
        device_uuid_hex,
        driver_uuid_hex,
        subgroup_size,
        prefers_internal_cache,
        prba2_props,
    ) = if can_query_v2 {
        let mut id_props = vk::PhysicalDeviceIDProperties::default();
        let mut sg_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut drv_props = vk::PhysicalDeviceDriverProperties::default();
        let mut pb_props = PhysicalDevicePipelineBinaryPropertiesKHR::default();
        let mut desc_idx_props = vk::PhysicalDeviceDescriptorIndexingProperties::default();
        let mut robust2_props = vk::PhysicalDeviceRobustness2PropertiesEXT::default();
        let mut desc_buf_props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut id_props)
            .push_next(&mut sg_props);
        if query_v12 {
            props2 = props2
                .push_next(&mut drv_props)
                .push_next(&mut desc_idx_props);
        }
        if has_robustness2_ext {
            props2 = props2.push_next(&mut robust2_props);
        }
        if has_desc_buf {
            props2 = props2.push_next(&mut desc_buf_props);
        }
        if has_pb_ext {
            props2 = props2.push_next(&mut pb_props);
        }
        unsafe { instance.get_physical_device_properties2(pdevice, &mut props2) };
        let props = props2.properties;
        let (driver, driver_name, driver_info) = if query_v12 {
            let dname = drv_props
                .driver_name_as_c_str()
                .map(|c| c.to_string_lossy().trim().to_owned())
                .unwrap_or_default();
            let dinfo = drv_props
                .driver_info_as_c_str()
                .map(|c| c.to_string_lossy().trim().to_owned())
                .unwrap_or_default();
            (map_driver_kind(drv_props.driver_id), dname, dinfo)
        } else {
            (DriverKind::Other(0), String::new(), String::new())
        };
        (
            props,
            driver,
            driver_name,
            driver_info,
            hex_lower(&id_props.device_uuid),
            hex_lower(&id_props.driver_uuid),
            sg_props.subgroup_size,
            has_pb_ext && pb_props.pipeline_binary_prefers_internal_cache == vk::TRUE,
            Prba2Props {
                robust_buffer_access_update_after_bind: desc_idx_props
                    .robust_buffer_access_update_after_bind
                    == vk::TRUE,
                robust_storage_buffer_access_size_alignment: robust2_props
                    .robust_storage_buffer_access_size_alignment,
                descbuf_robust_sizes_match: has_desc_buf
                    && descbuf_robust_storage_sizes_match(&desc_buf_props),
            },
        )
    } else {
        (
            base_props,
            DriverKind::Other(0),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            0,
            false,
            Prba2Props::default(),
        )
    };

    let (has_pb_feature, maint5_enabled, cache_mode_caps) = if can_query_v2 {
        let mut pb_feats = PhysicalDevicePipelineBinaryFeaturesKHR::default();
        let mut maint5_feats = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
        let mut maint8_feats = PhysicalDeviceMaintenance8FeaturesKHR::default();
        let mut desc_buf_feats = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
        let mut eds3_feats = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
        let mut depth_clip_feats = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
        let mut gpl_feats = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
        let mut dbc_feats = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default();
        let mut dczo_feats = vk::PhysicalDeviceDepthClampZeroOneFeaturesEXT::default();
        let mut robust2_feats = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut pipe_robust_feats = vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default();
        let mut desc_idx_feats = vk::PhysicalDeviceDescriptorIndexingFeatures::default();
        let mut feats2 = vk::PhysicalDeviceFeatures2::default();
        if has_pb_ext {
            feats2 = feats2.push_next(&mut pb_feats);
        }
        if has_maint5_ext {
            feats2 = feats2.push_next(&mut maint5_feats);
        }
        if has_maint8_ext {
            feats2 = feats2.push_next(&mut maint8_feats);
        }
        if has_desc_buf {
            feats2 = feats2.push_next(&mut desc_buf_feats);
        }
        if has_eds3_ext {
            feats2 = feats2.push_next(&mut eds3_feats);
        }
        if has_depth_clip_ext {
            feats2 = feats2.push_next(&mut depth_clip_feats);
        }
        if has_gpl_pair {
            feats2 = feats2.push_next(&mut gpl_feats);
        }
        if has_depth_bias_control_ext {
            feats2 = feats2.push_next(&mut dbc_feats);
        }
        if has_depth_clamp_zero_one_ext {
            feats2 = feats2.push_next(&mut dczo_feats);
        }
        if has_robustness2_ext {
            feats2 = feats2.push_next(&mut robust2_feats);
        }
        if has_pipeline_robustness_ext {
            feats2 = feats2.push_next(&mut pipe_robust_feats);
        }
        if query_v12 {
            feats2 = feats2.push_next(&mut desc_idx_feats);
        }
        unsafe { instance.get_physical_device_features2(pdevice, &mut feats2) };
        let core_rba = feats2.features.robust_buffer_access == vk::TRUE;
        let prba2_facts = Prba2SsboFacts {
            pipeline_robustness: has_pipeline_robustness_ext
                && pipe_robust_feats.pipeline_robustness == vk::TRUE,
            robust_buffer_access2: has_robustness2_ext
                && robust2_feats.robust_buffer_access2 == vk::TRUE,
            null_descriptor: has_robustness2_ext && robust2_feats.null_descriptor == vk::TRUE,
            robust_storage_buffer_access_size_alignment: prba2_props
                .robust_storage_buffer_access_size_alignment,
            robust_buffer_access_update_after_bind: prba2_props
                .robust_buffer_access_update_after_bind,
            storage_uab: desc_idx_feats.descriptor_binding_storage_buffer_update_after_bind
                == vk::TRUE
                || desc_idx_feats.descriptor_binding_storage_texel_buffer_update_after_bind
                    == vk::TRUE,
        };
        let prba2_classic = pipeline_robustness_ssbo2_admitted(&prba2_facts);
        let caps = CacheModeCaps {
            maint8: has_maint8_ext && maint8_feats.maintenance8 == vk::TRUE,
            descbuf: has_desc_buf && desc_buf_feats.descriptor_buffer == vk::TRUE,
            eds3_depth_clip: has_eds3_ext
                && has_depth_clip_ext
                && depth_clip_feats.depth_clip_enable == vk::TRUE
                && eds3_feats.extended_dynamic_state3_depth_clip_enable == vk::TRUE,
            eds3_polygon_mode: has_eds3_ext
                && eds3_feats.extended_dynamic_state3_polygon_mode == vk::TRUE,
            gpl_lto: has_gpl_pair && gpl_feats.graphics_pipeline_library == vk::TRUE,
            depth_bias_control: depth_bias_control_active(
                has_depth_bias_control_ext,
                dbc_feats.depth_bias_control == vk::TRUE,
                dbc_feats.least_representable_value_force_unorm_representation == vk::TRUE,
                dbc_feats.depth_bias_exact == vk::TRUE,
            ),
            depth_clamp_zero_one: has_depth_clamp_zero_one_ext
                && dczo_feats.depth_clamp_zero_one == vk::TRUE,
            robust_buffer_access: core_rba,
            robust_buffer_access2: has_robustness2_ext
                && core_rba
                && robust2_feats.robust_buffer_access2 == vk::TRUE,
            robust_image_access2: has_robustness2_ext
                && robust2_feats.robust_image_access2 == vk::TRUE,
            pipeline_robustness_ssbo2: prba2_classic,
            pipeline_robustness_ssbo2_descbuf: prba2_classic
                && prba2_props.descbuf_robust_sizes_match,
        };
        (
            has_pb_ext && pb_feats.pipeline_binaries == vk::TRUE,
            has_maint5_ext && maint5_feats.maintenance5 == vk::TRUE,
            caps,
        )
    } else {
        let core_feats = unsafe { instance.get_physical_device_features(pdevice) };
        let caps = CacheModeCaps {
            robust_buffer_access: core_feats.robust_buffer_access == vk::TRUE,
            ..CacheModeCaps::default()
        };
        (false, false, caps)
    };
    let pipeline_binary_capable = pipeline_binary_capable_decision(
        has_pb_ext,
        has_pb_feature,
        maint5_enabled,
        prefers_internal_cache,
    );

    let name = props
        .device_name_as_c_str()
        .map(|c| c.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "unknown".to_owned());
    let device_kind = map_device_kind(props.device_type);
    let driver_version = decode_driver_version(props.vendor_id, driver, props.driver_version);
    let pipeline_cache_uuid_hex = hex_lower(&props.pipeline_cache_uuid);

    let mem_props = unsafe { instance.get_physical_device_memory_properties(pdevice) };
    let heap_count = (mem_props.memory_heap_count as usize).min(mem_props.memory_heaps.len());
    let vram_bytes = mem_props.memory_heaps[..heap_count]
        .iter()
        .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|h| h.size)
        .max()
        .unwrap_or(0);
    let vram_mb = vram_bytes / (1024 * 1024);

    let device_score = score(device_kind, api_version, has_desc_buf, has_gpl);

    GpuInfo {
        name,
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        device_kind,
        driver,
        driver_name,
        driver_info,
        driver_version,
        api_version,
        pipeline_cache_uuid_hex,
        device_uuid_hex,
        driver_uuid_hex,
        subgroup_size,
        vram_mb,
        score: device_score,
        extensions,
        pipeline_binary_capable,
        cache_mode_caps,
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Prba2Props {
    robust_buffer_access_update_after_bind: bool,
    robust_storage_buffer_access_size_alignment: vk::DeviceSize,
    descbuf_robust_sizes_match: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Prba2SsboFacts {
    pub pipeline_robustness: bool,
    pub robust_buffer_access2: bool,
    pub null_descriptor: bool,
    pub robust_storage_buffer_access_size_alignment: vk::DeviceSize,
    pub robust_buffer_access_update_after_bind: bool,
    pub storage_uab: bool,
}

// Mirrors vesuvite-gpu-vk admit_pipeline_robustness_ssbo2 minus the env gate (applied in cache_probe).
pub fn pipeline_robustness_ssbo2_admitted(f: &Prba2SsboFacts) -> bool {
    f.pipeline_robustness
        && f.robust_buffer_access2
        && f.null_descriptor
        && (1..=4).contains(&f.robust_storage_buffer_access_size_alignment)
        && (!f.storage_uab || f.robust_buffer_access_update_after_bind)
}

pub fn descbuf_robust_storage_sizes_match(p: &vk::PhysicalDeviceDescriptorBufferPropertiesEXT<'_>) -> bool {
    let same = |plain: usize, robust: usize| plain != 0 && plain == robust;
    same(p.storage_buffer_descriptor_size, p.robust_storage_buffer_descriptor_size)
        && same(
            p.storage_texel_buffer_descriptor_size,
            p.robust_storage_texel_buffer_descriptor_size,
        )
}

pub fn depth_bias_control_active(
    has_ext: bool,
    master: bool,
    force_unorm: bool,
    exact: bool,
) -> bool {
    has_ext && master && (exact || force_unorm)
}

pub fn pipeline_binary_capable_decision(
    has_ext: bool,
    has_feature: bool,
    maint5_enabled: bool,
    prefers_internal_cache: bool,
) -> bool {
    has_ext && has_feature && maint5_enabled && !prefers_internal_cache
}

fn decode_api_version(raw: u32) -> (u32, u32, u32) {
    (
        vk::api_version_major(raw),
        vk::api_version_minor(raw),
        vk::api_version_patch(raw),
    )
}

fn map_device_kind(ty: vk::PhysicalDeviceType) -> DeviceKind {
    match ty {
        vk::PhysicalDeviceType::DISCRETE_GPU => DeviceKind::Discrete,
        vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceKind::Integrated,
        vk::PhysicalDeviceType::VIRTUAL_GPU => DeviceKind::Virtual,
        vk::PhysicalDeviceType::CPU => DeviceKind::Cpu,
        _ => DeviceKind::Other,
    }
}

fn map_driver_kind(id: vk::DriverId) -> DriverKind {
    match id {
        vk::DriverId::NVIDIA_PROPRIETARY => DriverKind::NvidiaProprietary,
        vk::DriverId::MESA_RADV => DriverKind::MesaRadv,
        vk::DriverId::AMD_PROPRIETARY => DriverKind::AmdProprietary,
        vk::DriverId::AMD_OPEN_SOURCE => DriverKind::AmdOpenSource,
        vk::DriverId::INTEL_OPEN_SOURCE_MESA => DriverKind::IntelMesa,
        vk::DriverId::MESA_LLVMPIPE => DriverKind::Lavapipe,
        other => DriverKind::Other(other.as_raw()),
    }
}

pub fn score(kind: DeviceKind, api: (u32, u32, u32), has_desc_buf: bool, has_gpl: bool) -> u32 {
    let type_score = match kind {
        DeviceKind::Discrete => 300,
        DeviceKind::Integrated => 200,
        DeviceKind::Virtual => 150,
        DeviceKind::Cpu => 100,
        DeviceKind::Other => 50,
    };
    let mut total = type_score;
    if api >= (1, 3, 0) {
        total += 500;
        if has_desc_buf && has_gpl {
            total += 1000;
        }
    }
    if api >= (1, 4, 0) {
        total += 50;
    }
    total
}

pub fn matches_filter(filter: &str, vendor_id: u32, kind: DeviceKind, name: &str) -> bool {
    let needle = filter.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return false;
    }
    let name_lower = name.to_ascii_lowercase();
    match needle.as_str() {
        "nvidia" => vendor_id == 0x10DE || name_lower.contains("nvidia"),
        "lavapipe" => {
            kind == DeviceKind::Cpu
                || name_lower.contains("llvmpipe")
                || name_lower.contains("lavapipe")
        }
        "radv" | "amd" => {
            vendor_id == 0x1002 || name_lower.contains("amd") || name_lower.contains("radeon")
        }
        substr => name_lower.contains(substr),
    }
}

pub fn select(cands: &[GpuInfo], filter: Option<&str>) -> Option<(usize, bool)> {
    if cands.is_empty() {
        return None;
    }
    let active_filter = filter.map(str::trim).filter(|s| !s.is_empty());
    if let Some(f) = active_filter {
        let matched: Vec<(usize, &GpuInfo)> = cands
            .iter()
            .enumerate()
            .filter(|(_, c)| matches_filter(f, c.vendor_id, c.device_kind, &c.name))
            .collect();
        if let Some((idx, _)) = matched.into_iter().max_by_key(|(_, c)| c.score) {
            return Some((idx, true));
        }
    }
    cands
        .iter()
        .enumerate()
        .max_by_key(|(_, c)| c.score)
        .map(|(idx, _)| (idx, false))
}

pub fn decode_driver_version(vendor_id: u32, driver: DriverKind, raw: u32) -> String {
    if driver == DriverKind::NvidiaProprietary
        || (vendor_id == 0x10DE && driver == DriverKind::Other(0))
    {
        let major = (raw >> 22) & 0x3ff;
        let minor = (raw >> 14) & 0xff;
        let secondary = (raw >> 6) & 0xff;
        let tertiary = raw & 0x3f;
        format!("{major}.{minor}.{secondary}.{tertiary}")
    } else {
        let (major, minor, patch) = decode_api_version(raw);
        format!("{major}.{minor}.{patch}")
    }
}

pub fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_gpu(
        name: &str,
        vendor_id: u32,
        device_kind: DeviceKind,
        driver: DriverKind,
        score_val: u32,
    ) -> GpuInfo {
        GpuInfo {
            name: name.to_owned(),
            vendor_id,
            device_id: 0x1234,
            device_kind,
            driver,
            driver_name: String::new(),
            driver_info: String::new(),
            driver_version: String::new(),
            api_version: (1, 4, 0),
            pipeline_cache_uuid_hex: "00".repeat(16),
            device_uuid_hex: "11".repeat(16),
            driver_uuid_hex: "22".repeat(16),
            subgroup_size: 32,
            vram_mb: 16384,
            score: score_val,
            extensions: Vec::new(),
            pipeline_binary_capable: false,
            cache_mode_caps: CacheModeCaps::default(),
        }
    }

    #[test]
    fn maint8_and_depth_bias_control_decisions() {
        let m8 = PhysicalDeviceMaintenance8FeaturesKHR::default();
        assert_eq!(m8.s_type, STYPE_PHYSICAL_DEVICE_MAINTENANCE8_FEATURES_KHR);
        assert_eq!(m8.maintenance8, vk::FALSE);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            std::mem::size_of::<PhysicalDeviceMaintenance8FeaturesKHR>(),
            24
        );

        for mask in 0u8..16 {
            let has_ext = (mask & 1) != 0;
            let master = (mask & 2) != 0;
            let force_unorm = (mask & 4) != 0;
            let exact = (mask & 8) != 0;
            let expected = has_ext && master && (exact || force_unorm);
            assert_eq!(
                depth_bias_control_active(has_ext, master, force_unorm, exact),
                expected,
                "mask={mask:#06b}"
            );
        }
    }

    #[test]
    fn pipeline_binary_capable_truth_table() {
        for mask in 0u8..16 {
            let has_ext = (mask & 1) != 0;
            let has_feature = (mask & 2) != 0;
            let maint5_enabled = (mask & 4) != 0;
            let prefers_internal_cache = (mask & 8) != 0;
            let expected = has_ext && has_feature && maint5_enabled && !prefers_internal_cache;
            assert_eq!(
                pipeline_binary_capable_decision(
                    has_ext,
                    has_feature,
                    maint5_enabled,
                    prefers_internal_cache,
                ),
                expected,
                "mask={mask:#06b}"
            );
        }
        assert!(pipeline_binary_capable_decision(true, true, true, false));
        assert!(!pipeline_binary_capable_decision(false, true, true, false));
        assert!(!pipeline_binary_capable_decision(true, false, true, false));
        assert!(!pipeline_binary_capable_decision(true, true, false, false));
        assert!(!pipeline_binary_capable_decision(true, true, true, true));

        let feats = PhysicalDevicePipelineBinaryFeaturesKHR::default();
        assert_eq!(
            feats.s_type,
            STYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR
        );
        let props = PhysicalDevicePipelineBinaryPropertiesKHR::default();
        assert_eq!(
            props.s_type,
            STYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_PROPERTIES_KHR
        );
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(
                std::mem::size_of::<PhysicalDevicePipelineBinaryFeaturesKHR>(),
                24
            );
            assert_eq!(
                std::mem::size_of::<PhysicalDevicePipelineBinaryPropertiesKHR>(),
                40
            );
        }
    }

    #[test]
    fn score_table_matches_engine() {
        let kinds = [
            (DeviceKind::Discrete, 300),
            (DeviceKind::Integrated, 200),
            (DeviceKind::Virtual, 150),
            (DeviceKind::Cpu, 100),
            (DeviceKind::Other, 50),
        ];
        let apis = [(1, 2, 0), (1, 3, 0), (1, 4, 0)];
        let exts = [(false, false), (true, false), (false, true), (true, true)];

        for (kind, base) in kinds {
            for api in apis {
                for (db, gpl) in exts {
                    let expected =
                        base + if api >= (1, 3, 0) {
                            500 + if db && gpl { 1000 } else { 0 }
                        } else {
                            0
                        } + if api >= (1, 4, 0) { 50 } else { 0 };
                    assert_eq!(
                        score(kind, api, db, gpl),
                        expected,
                        "mismatch for {kind:?} {api:?} db={db} gpl={gpl}"
                    );
                }
            }
        }
        assert_eq!(score(DeviceKind::Discrete, (1, 4, 0), true, true), 1850);
        assert_eq!(score(DeviceKind::Discrete, (1, 2, 0), true, true), 300);
        assert_eq!(score(DeviceKind::Cpu, (1, 3, 250), false, true), 600);
    }

    #[test]
    fn filter_semantics_match_engine() {
        assert!(matches_filter(
            " NVIDIA ",
            0x10DE,
            DeviceKind::Discrete,
            "Custom Card"
        ));
        assert!(matches_filter(
            "nvidia",
            0x0000,
            DeviceKind::Discrete,
            "NVIDIA GeForce RTX 4090"
        ));
        assert!(!matches_filter(
            "nvidia",
            0x1002,
            DeviceKind::Discrete,
            "AMD Radeon RX 7900 XTX"
        ));

        assert!(matches_filter(
            "lavapipe",
            0x10005,
            DeviceKind::Cpu,
            "Software Rasterizer"
        ));
        assert!(matches_filter(
            "LAVAPIPE",
            0x0000,
            DeviceKind::Other,
            "llvmpipe (LLVM 19.1)"
        ));
        assert!(matches_filter(
            "lavapipe",
            0x0000,
            DeviceKind::Other,
            "Mesa Lavapipe"
        ));
        assert!(!matches_filter(
            "lavapipe",
            0x10DE,
            DeviceKind::Discrete,
            "RTX 4090"
        ));

        assert!(matches_filter(
            "radv",
            0x1002,
            DeviceKind::Discrete,
            "GFX1100"
        ));
        assert!(matches_filter(
            "amd",
            0x0000,
            DeviceKind::Integrated,
            "Radeon 780M"
        ));
        assert!(matches_filter(
            "AMD",
            0x0000,
            DeviceKind::Discrete,
            "AMD Custom GPU"
        ));
        assert!(!matches_filter(
            "radv",
            0x8086,
            DeviceKind::Integrated,
            "Intel Arc"
        ));

        assert!(matches_filter(
            "4090",
            0x10DE,
            DeviceKind::Discrete,
            "NVIDIA GeForce RTX 4090"
        ));
        assert!(!matches_filter(
            "   ",
            0x10DE,
            DeviceKind::Discrete,
            "NVIDIA GeForce RTX 4090"
        ));
    }

    #[test]
    fn select_prefers_filtered_pool_and_last_max_on_tie() {
        let cands = vec![
            fake_gpu(
                "NVIDIA GeForce RTX 4090",
                0x10DE,
                DeviceKind::Discrete,
                DriverKind::NvidiaProprietary,
                1850,
            ),
            fake_gpu(
                "AMD Radeon RX 7900 XTX (RADV NAVI31)",
                0x1002,
                DeviceKind::Discrete,
                DriverKind::MesaRadv,
                1800,
            ),
            fake_gpu(
                "AMD Radeon RX 7900 XT (RADV NAVI31)",
                0x1002,
                DeviceKind::Discrete,
                DriverKind::MesaRadv,
                1800,
            ),
        ];

        assert_eq!(select(&cands, Some("amd")), Some((2, true)));
        assert_eq!(select(&cands, Some("nvidia")), Some((0, true)));
        assert_eq!(select(&cands, None), Some((0, false)));
        assert_eq!(select(&[], Some("nvidia")), None);
    }

    #[test]
    fn select_falls_back_when_filter_matches_nothing() {
        let cands = vec![
            fake_gpu(
                "llvmpipe",
                0x10005,
                DeviceKind::Cpu,
                DriverKind::Lavapipe,
                600,
            ),
            fake_gpu(
                "NVIDIA GeForce RTX 4090",
                0x10DE,
                DeviceKind::Discrete,
                DriverKind::NvidiaProprietary,
                1850,
            ),
        ];

        assert_eq!(select(&cands, Some("amd")), Some((1, false)));
        assert_eq!(select(&cands, Some("   ")), Some((1, false)));
    }

    #[test]
    fn nvidia_driver_version_decode() {
        let packed = (580u32 << 22) | (95u32 << 14) | (5u32 << 6);
        assert_eq!(
            decode_driver_version(0x10DE, DriverKind::NvidiaProprietary, packed),
            "580.95.5.0"
        );
        let packed_with_patch = (565u32 << 22) | (77u32 << 14) | (1u32 << 6) | 3;
        assert_eq!(
            decode_driver_version(0x10DE, DriverKind::Other(0), packed_with_patch),
            "565.77.1.3"
        );
    }

    #[test]
    fn standard_driver_version_decode() {
        let mesa_raw = vk::make_api_version(0, 25, 1, 4);
        assert_eq!(
            decode_driver_version(0x1002, DriverKind::MesaRadv, mesa_raw),
            "25.1.4"
        );
        assert_eq!(
            decode_driver_version(0x8086, DriverKind::IntelMesa, mesa_raw),
            "25.1.4"
        );
    }

    #[test]
    fn hex_lower_is_lowercase_and_padded() {
        assert_eq!(hex_lower(&[]), "");
        assert_eq!(hex_lower(&[0x00, 0x0a, 0x1f, 0xde, 0xad]), "000a1fdead");
    }

    #[test]
    fn short_name_strips_vendor_prefix() {
        let nv = fake_gpu(
            "NVIDIA GeForce RTX 4090 (Discrete)",
            0x10DE,
            DeviceKind::Discrete,
            DriverKind::NvidiaProprietary,
            1850,
        );
        assert_eq!(nv.short_name(), "RTX 4090");

        let amd = fake_gpu(
            "AMD Radeon RX 7900 XTX (RADV NAVI31)",
            0x1002,
            DeviceKind::Discrete,
            DriverKind::MesaRadv,
            1850,
        );
        assert_eq!(amd.short_name(), "RX 7900 XTX");

        let intel = fake_gpu(
            "Intel(R) Arc(tm) A770 Graphics",
            0x8086,
            DeviceKind::Discrete,
            DriverKind::IntelMesa,
            1800,
        );
        assert_eq!(intel.short_name(), "Arc(tm) A770 Graphics");
    }

    #[test]
    fn prba2_ssbo_admission_enforces_all_six_gates() {
        let base = Prba2SsboFacts {
            pipeline_robustness: true,
            robust_buffer_access2: true,
            null_descriptor: true,
            robust_storage_buffer_access_size_alignment: 4,
            robust_buffer_access_update_after_bind: true,
            storage_uab: true,
        };
        assert!(pipeline_robustness_ssbo2_admitted(&base));
        assert!(!pipeline_robustness_ssbo2_admitted(&Prba2SsboFacts {
            pipeline_robustness: false,
            ..base
        }));
        assert!(!pipeline_robustness_ssbo2_admitted(&Prba2SsboFacts {
            robust_buffer_access2: false,
            ..base
        }));
        assert!(!pipeline_robustness_ssbo2_admitted(&Prba2SsboFacts {
            null_descriptor: false,
            ..base
        }));
        for align in [1, 2, 3, 4] {
            assert!(pipeline_robustness_ssbo2_admitted(&Prba2SsboFacts {
                robust_storage_buffer_access_size_alignment: align,
                ..base
            }));
        }
        for align in [0, 5, 8, 16, 256] {
            assert!(!pipeline_robustness_ssbo2_admitted(&Prba2SsboFacts {
                robust_storage_buffer_access_size_alignment: align,
                ..base
            }));
        }
        assert!(!pipeline_robustness_ssbo2_admitted(&Prba2SsboFacts {
            robust_buffer_access_update_after_bind: false,
            storage_uab: true,
            ..base
        }));
        assert!(pipeline_robustness_ssbo2_admitted(&Prba2SsboFacts {
            robust_buffer_access_update_after_bind: false,
            storage_uab: false,
            ..base
        }));

        let matching = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default()
            .storage_buffer_descriptor_size(16)
            .robust_storage_buffer_descriptor_size(16)
            .storage_texel_buffer_descriptor_size(16)
            .robust_storage_texel_buffer_descriptor_size(16);
        assert!(descbuf_robust_storage_sizes_match(&matching));
        for bad in [
            vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default(),
            matching.robust_storage_buffer_descriptor_size(32),
            matching.robust_storage_texel_buffer_descriptor_size(32),
            matching.storage_buffer_descriptor_size(0).robust_storage_buffer_descriptor_size(0),
            matching
                .storage_texel_buffer_descriptor_size(0)
                .robust_storage_texel_buffer_descriptor_size(0),
        ] {
            assert!(!descbuf_robust_storage_sizes_match(&bad));
        }
    }

    #[test]
    #[ignore]
    fn probe_smoke() {
        let report = probe(None).expect("Vulkan probe failed");
        println!(
            "loader={:?} chosen={} ({}) score={} uuid={}",
            report.loader_api,
            report.chosen.name,
            report.chosen.driver_version,
            report.chosen.score,
            report.chosen.pipeline_cache_uuid_hex
        );
    }
}

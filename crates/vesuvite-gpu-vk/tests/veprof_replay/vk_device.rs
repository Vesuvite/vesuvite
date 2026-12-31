use std::collections::BTreeMap;
use std::ffi::CStr;
use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use ash::vk;
use vesuvite_gpu_abi::DxgiFormat;
use vesuvite_gpu_vk::device::{DeviceIdentity, SubgroupSizeControlCaps, identity_from_vk};
use vesuvite_shader::emit_spirv::SubgroupPinStages;

use super::executor::game_form::GameParts;
use super::executor::game_set::{Binding, DescriptorBuffers};
use super::executor::validate_pipeline_layout_limits;
use super::host_float::FloatDeviceFacts;
use super::translate::subgroup_caps;
use super::types::{CacheBlobError, FormatUsageSupport, TargetDeviceProfile, TargetId};
use crate::gpu::{PersistentPipelineCache, PipelineCacheKey, VENDOR_AMD, VENDOR_NVIDIA, VK_PIPELINE_CACHE_HEADER_V1_LEN};

pub const REPLAY_CACHE_TAG: &str = "veprof_replay";
pub const ENV_VK_ROBUST_SSBO_LOADS: &str = "VSV_VK_ROBUST_SSBO_LOADS";
pub const ENV_VK_ROBUST_ACCESS: &str = "VSV_VK_ROBUST_ACCESS";
pub const FENCE_TIMEOUT_NS: u64 = 10_000_000_000;

pub fn parse_robust_ssbo_loads_env(val: Option<&str>) -> bool {
    let Some(v) = val else {
        return true;
    };
    let t = v.trim();
    !(t == "0"
        || t.eq_ignore_ascii_case("false")
        || t.eq_ignore_ascii_case("off")
        || t.eq_ignore_ascii_case("no"))
}

pub fn parse_robust_access_env(val: Option<&str>) -> bool {
    let Some(v) = val else {
        return false;
    };
    let t = v.trim();
    t == "1"
        || t.eq_ignore_ascii_case("true")
        || t.eq_ignore_ascii_case("on")
        || t.eq_ignore_ascii_case("yes")
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PipelineRobustnessSsbo2Facts<'a> {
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

// Mirrors production `admit_pipeline_robustness_ssbo2` across all 6 D3 gates plus descbuf size parity.
pub fn admit_pipeline_robustness_ssbo2(f: &PipelineRobustnessSsbo2Facts<'_>) -> Result<(), &'static str> {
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

// Keeps device-wide robustBufferAccess/robustBufferAccess2 off when D3 is active so per-pipeline SSBO RBA2 is not masked.
pub fn replay_device_robust_buffer(has_pipeline_robustness_ssbo2: bool, force_robust_access: bool) -> (bool, bool) {
    let on = if has_pipeline_robustness_ssbo2 { force_robust_access } else { true };
    (on, on)
}

/// What the game's own backend finds on this card, so that a replay translates as the game does.
fn driver_floats_of(vendor_id: u32) -> Result<vesuvite_gpu_abi::DriverFloats, String> {
    static ASKED: std::sync::OnceLock<Result<vesuvite_gpu_abi::DriverFloats, String>> = std::sync::OnceLock::new();
    if vendor_id != VENDOR_NVIDIA {
        return Ok(vesuvite_gpu_abi::DriverFloats::NONE);
    }
    let ask = || {
        let backend = vesuvite_gpu_vk::VulkanBackend::new_compile_only().map_err(|e| format!("ask the card about float conversions: {e:?}"))?;
        let caps = vesuvite_gpu_abi::HostBackend::capabilities(&backend);
        println!("float conversions of driver {:#x}: {:?}", caps.driver_version, caps.driver_floats);
        Ok(caps.driver_floats)
    };
    ASKED.get_or_init(ask).clone()
}

pub fn replay_cache_tag(has_pipeline_robustness_ssbo2: bool, device_wide_robust: bool) -> &'static str {
    match (has_pipeline_robustness_ssbo2, device_wide_robust) {
        (true, false) => "veprof_replay_prba2_ssbo",
        (true, true) => "veprof_replay_prba2_ssbo_rba",
        (false, _) => REPLAY_CACHE_TAG,
    }
}
pub const OUTPUT_HASH_DOMAIN: &[u8] = b"veprof-replay-output-v1";
const KHR_COMPUTE_SHADER_DERIVATIVES_NAME: &CStr = c"VK_KHR_compute_shader_derivatives";
const EXTRA_PROFILE_FORMATS: [vk::Format; 5] = [
    vk::Format::D24_UNORM_S8_UINT,
    vk::Format::D32_SFLOAT_S8_UINT,
    vk::Format::D32_SFLOAT,
    vk::Format::D16_UNORM,
    vk::Format::S8_UINT,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuSlot {
    Rtx4090,
    Radv,
}

impl GpuSlot {
    pub const fn of(target: TargetId) -> Self {
        match target {
            TargetId::Rtx4090W32 => Self::Rtx4090,
            TargetId::RadvW64 | TargetId::RadvW32 => Self::Radv,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Rtx4090 => "rtx4090",
            Self::Radv => "radv",
        }
    }

    pub const fn targets(self) -> &'static [TargetId] {
        match self {
            Self::Rtx4090 => &[TargetId::Rtx4090W32],
            Self::Radv => &[TargetId::RadvW64, TargetId::RadvW32],
        }
    }
}

pub fn classify_gpu(
    vendor_id: u32,
    name: &str,
    driver_id: vk::DriverId,
    min_subgroup: u32,
    max_subgroup: u32,
) -> Option<GpuSlot> {
    match vendor_id {
        VENDOR_NVIDIA if name.contains("RTX 4090") && min_subgroup == 32 && max_subgroup == 32 => {
            Some(GpuSlot::Rtx4090)
        }
        VENDOR_AMD
            if driver_id == vk::DriverId::MESA_RADV && min_subgroup == 32 && max_subgroup == 64 =>
        {
            Some(GpuSlot::Radv)
        }
        _ => None,
    }
}

pub fn is_software_rasterizer(device_type: vk::PhysicalDeviceType, name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    device_type == vk::PhysicalDeviceType::CPU
        || n.contains("llvmpipe")
        || n.contains("lavapipe")
        || n.contains("swiftshader")
}

pub fn pinnable_stages_from(min: u32, max: u32, stages: vk::ShaderStageFlags) -> SubgroupPinStages {
    if min == max {
        return SubgroupPinStages::ALL;
    }
    let map = [
        (vk::ShaderStageFlags::VERTEX, SubgroupPinStages::VS),
        (vk::ShaderStageFlags::FRAGMENT, SubgroupPinStages::PS),
        (vk::ShaderStageFlags::MESH_EXT, SubgroupPinStages::MS),
        (vk::ShaderStageFlags::COMPUTE, SubgroupPinStages::CS),
        (vk::ShaderStageFlags::GEOMETRY, SubgroupPinStages::GS | SubgroupPinStages::ES),
        (vk::ShaderStageFlags::TESSELLATION_CONTROL, SubgroupPinStages::HS),
        (vk::ShaderStageFlags::TESSELLATION_EVALUATION, SubgroupPinStages::LS),
    ];
    SubgroupPinStages(
        map.iter()
            .filter(|(flag, _)| stages.contains(*flag))
            .fold(0, |acc, (_, bit)| acc | bit),
    )
}

pub fn format_usage_support(props: &vk::FormatProperties) -> FormatUsageSupport {
    let opt = props.optimal_tiling_features;
    let buf = props.buffer_features;
    FormatUsageSupport {
        sampled: opt.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
        storage: opt.contains(vk::FormatFeatureFlags::STORAGE_IMAGE),
        color_attachment: opt.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT),
        depth_stencil_attachment: opt.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT),
        transfer_src: opt.contains(vk::FormatFeatureFlags::TRANSFER_SRC),
        transfer_dst: opt.contains(vk::FormatFeatureFlags::TRANSFER_DST),
        uniform_texel: buf.contains(vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER),
        storage_texel: buf.contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER),
    }
}

pub fn profile_formats() -> Vec<vk::Format> {
    let mut out: Vec<vk::Format> = (0..=191u32)
        .flat_map(|f| {
            [false, true].map(|depth| vesuvite_gpu_vk::resource::dxgi_to_vk_format(DxgiFormat(f), depth))
        })
        .chain(EXTRA_PROFILE_FORMATS)
        .filter(|&f| f != vk::Format::UNDEFINED)
        .collect();
    out.sort_by_key(|f| f.as_raw());
    out.dedup();
    out
}

#[derive(Clone, Copy, Debug, Default)]
struct DerivativeSupport {
    khr: bool,
    nv: bool,
    quads: bool,
    linear: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct DeviceLimits {
    pub max_sampler_lod_bias: f32,
    pub max_sampler_anisotropy: f32,
    pub max_storage_buffer_range: u32,
    pub max_texel_buffer_elements: u32,
    pub min_texel_buffer_offset_alignment: u64,
}

pub struct VulkanInstanceOwner {
    _entry: ash::Entry,
    instance: ash::Instance,
    /// Set where the instance is the engine's, which destroys it itself.
    engines: Option<Arc<vesuvite_gpu_vk::instance::VkInstance>>,
}

impl VulkanInstanceOwner {
    pub fn instance(&self) -> &ash::Instance {
        &self.instance
    }
}

impl Drop for VulkanInstanceOwner {
    fn drop(&mut self) {
        if self.engines.is_none() {
            unsafe { self.instance.destroy_instance(None) };
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TeardownAction {
    Destroy { flush_cache: bool },
    LeakDeviceAndInstance,
}

pub fn teardown_policy(poisoned: bool, wait_idle: impl FnOnce() -> Result<(), vk::Result>) -> TeardownAction {
    if poisoned {
        return TeardownAction::LeakDeviceAndInstance;
    }
    match wait_idle() {
        Ok(()) => TeardownAction::Destroy { flush_cache: true },
        Err(vk::Result::ERROR_DEVICE_LOST) => TeardownAction::Destroy { flush_cache: false },
        Err(_) => TeardownAction::LeakDeviceAndInstance,
    }
}

pub fn apply_teardown<P, C>(action: TeardownAction, parent: &Arc<P>, children: C, destroy: impl FnOnce(C, bool)) {
    match action {
        TeardownAction::Destroy { flush_cache } => destroy(children, flush_cache),
        TeardownAction::LeakDeviceAndInstance => {
            std::mem::forget(children);
            std::mem::forget(Arc::clone(parent));
        }
    }
}

pub struct TargetDevice {
    pub slot: GpuSlot,
    pub name: String,
    pub device_uuid: [u8; 16],
    pub cache_key: PipelineCacheKey,
    pub limits: DeviceLimits,
    /// Where typed buffer views may start, asked as the engine asks.
    pub texel_starts: vesuvite_gpu_vk::resource::TexelStarts,
    instance_owner: Arc<VulkanInstanceOwner>,
    pub pd: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub pool: vk::CommandPool,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub ext_mesh_shader: ash::ext::mesh_shader::Device,
    pub ext_pipeline_executable_properties: Option<ash::khr::pipeline_executable_properties::Device>,
    pub compute_derivatives_khr: bool,
    pub compute_derivatives_nv: bool,
    pub compute_derivative_quads: bool,
    pub compute_derivative_linear: bool,
    pub divisor_zero: bool,
    pub mesh_shader_queries: bool,
    pub pipeline_statistics_query: bool,
    pub conservative_raster_supported: bool,
    pub pipeline_library: bool,
    /// Set where the device can draw as the title does: libraries, and what of the state the title sets in the command buffer.
    pub linked_draws: Option<ash::ext::extended_dynamic_state3::Device>,
    pub depth_bounds_supported: bool,
    pub has_pipeline_robustness_ssbo2: bool,
    pub desc_buffer: Option<DescriptorBuffers>,
    game_binding: AtomicBool,
    profile: TargetDeviceProfile,
    persistent_cache: RwLock<PersistentPipelineCache>,
    pub queue_exec_lock: Mutex<()>,
    poisoned: AtomicBool,
    deferred: Mutex<Vec<Box<dyn FnOnce(&ash::Device) + Send>>>,
    ground: super::records::ground::Once,
    /// The engine's own device and pipeline maker, where `device` is theirs: the game's form. Without them everything here is the old form.
    pub game: Option<GameParts>,
}

fn _assert_target_device_sync()
where
    TargetDevice: Send + Sync,
{
}

const _: fn() = _assert_target_device_sync;

impl TargetDevice {
    pub fn label(&self) -> String {
        format!("{} [{}]", self.name, self.slot.label())
    }

    /// How the pipelines made from now on find their descriptors.
    pub fn set_binding(&self, binding: Binding) -> Result<(), String> {
        if (binding == Binding::Engine) != self.game.is_some() {
            return Err(format!("{}: {} is not to be had on a device for {}", self.label(), binding.name(), self.binding().name()));
        }
        if binding == Binding::Game && self.desc_buffer.is_none() {
            return Err(format!("{}: descriptor buffers or ray structures are missing here, so nothing can be bound as in the game", self.label()));
        }
        self.game_binding.store(binding == Binding::Game, Ordering::Release);
        Ok(())
    }

    /// The form of everything made here, as results name it: two results are compared only where it is the same.
    pub fn form_name(&self) -> String {
        self.game.as_ref().map_or_else(|| self.binding().name().to_owned(), |game| game.form().name())
    }

    pub fn binding(&self) -> Binding {
        if self.game.is_some() {
            return Binding::Engine;
        }
        if self.game_binding.load(Ordering::Acquire) { Binding::Game } else { Binding::Sets }
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    pub fn poison(&self) {
        self.poisoned.store(true, Ordering::Release);
    }

    pub fn usable(&self) -> Result<(), String> {
        if self.is_poisoned() {
            Err(format!("{} is poisoned by an earlier GPU timeout or device loss", self.label()))
        } else {
            Ok(())
        }
    }

    pub fn lock_queue(&self) -> MutexGuard<'_, ()> {
        self.queue_exec_lock.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn defer_destroy(&self, destroy: Box<dyn FnOnce(&ash::Device) + Send>) {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).push(destroy);
    }

    pub fn vendor_id(&self) -> u32 {
        self.profile.vendor_id
    }

    /// The memory of records at its fixed addresses; the first call makes it, and must come before any other card memory.
    pub fn records_ground(&self) -> Result<&Mutex<crate::gpu::records_host::memory::Ground>, String> {
        self.ground.get_or_init(|| crate::gpu::records_host::memory::Ground::new(self).map(Mutex::new)).as_ref().map_err(Clone::clone)
    }

    pub fn persistent_cache(&self) -> vk::PipelineCache {
        self.persistent_cache.read().unwrap_or_else(|e| e.into_inner()).for_create()
    }

    pub fn with_persistent_cache<R>(&self, f: impl FnOnce(vk::PipelineCache) -> R) -> R {
        if self.game.is_some() {
            // The engine has a store of its own.
            return f(vk::PipelineCache::null());
        }
        let cache = self.persistent_cache.read().unwrap_or_else(|e| e.into_inner());
        f(cache.for_create())
    }

    pub fn flush_persistent_cache(&self) {
        if let Some(game) = &self.game {
            game.flush();
        } else if !self.is_poisoned() {
            self.persistent_cache
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .flush(&self.device);
        }
    }

    pub fn caps(&self) -> SubgroupSizeControlCaps {
        subgroup_caps(&self.profile)
    }

    pub fn profile_for(&self, target: TargetId) -> TargetDeviceProfile {
        TargetDeviceProfile { target, ..self.profile.clone() }
    }

    pub fn memory_type(&self, type_bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem_props.memory_type_count).find(|&i| {
            type_bits >> i & 1 == 1
                && self.mem_props.memory_types[i as usize].property_flags.contains(want)
        })
    }

    pub fn instance(&self) -> &ash::Instance {
        self.instance_owner.instance()
    }

    pub fn format_properties(&self, format: vk::Format) -> vk::FormatProperties {
        unsafe { self.instance().get_physical_device_format_properties(self.pd, format) }
    }

    pub fn query_pipeline_executable_stats(
        &self,
        pipeline: vk::Pipeline,
    ) -> Result<Vec<PipelineExecutableStats>, String> {
        let Some(ext) = &self.ext_pipeline_executable_properties else {
            return Err(format!("{}: VK_KHR_pipeline_executable_properties is not enabled", self.label()));
        };
        let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
        let execs = unsafe { ext.get_pipeline_executable_properties(&info) }
            .map_err(|e| format!("{}: get_pipeline_executable_properties: {e:?}", self.label()))?;
        if execs.is_empty() {
            return Err(format!("{}: pipeline reported 0 executables", self.label()));
        }
        let mut out = Vec::with_capacity(execs.len());
        for (i, exec) in execs.iter().enumerate() {
            let name = exec
                .name_as_c_str()
                .map_err(|e| format!("{}: executable #{i} name is not NUL-terminated: {e}", self.label()))?
                .to_str()
                .map_err(|e| format!("{}: executable #{i} name is invalid UTF-8: {e}", self.label()))?
                .to_owned();
            let description = exec
                .description_as_c_str()
                .map_err(|e| format!("{}: executable #{i} ({name}) description is not NUL-terminated: {e}", self.label()))?
                .to_str()
                .map_err(|e| format!("{}: executable #{i} ({name}) description is invalid UTF-8: {e}", self.label()))?
                .to_owned();
            let ei = vk::PipelineExecutableInfoKHR::default()
                .pipeline(pipeline)
                .executable_index(i as u32);
            let raw_stats = unsafe { ext.get_pipeline_executable_statistics(&ei) }.map_err(|e| {
                format!("{}: get_pipeline_executable_statistics[{i}] ({name}): {e:?}", self.label())
            })?;
            if raw_stats.is_empty() {
                return Err(format!(
                    "{}: executable #{i} ({name}, {:?}) reported 0 statistics",
                    self.label(),
                    exec.stages
                ));
            }
            let mut stats = Vec::with_capacity(raw_stats.len());
            for (s_idx, s) in raw_stats.iter().enumerate() {
                let stat_name = s
                    .name_as_c_str()
                    .map_err(|e| format!("{}: executable #{i} ({name}) stat #{s_idx} name is not NUL-terminated: {e}", self.label()))?
                    .to_str()
                    .map_err(|e| format!("{}: executable #{i} ({name}) stat #{s_idx} name is invalid UTF-8: {e}", self.label()))?
                    .to_owned();
                let stat_desc = s
                    .description_as_c_str()
                    .map_err(|e| format!("{}: executable #{i} ({name}) stat {stat_name:?} description is not NUL-terminated: {e}", self.label()))?
                    .to_str()
                    .map_err(|e| format!("{}: executable #{i} ({name}) stat {stat_name:?} description is invalid UTF-8: {e}", self.label()))?
                    .to_owned();
                let value = match s.format {
                    vk::PipelineExecutableStatisticFormatKHR::BOOL32 => {
                        ExecutableStatValue::Bool(unsafe { s.value.b32 } != vk::FALSE)
                    }
                    vk::PipelineExecutableStatisticFormatKHR::INT64 => {
                        ExecutableStatValue::I64(unsafe { s.value.i64 })
                    }
                    vk::PipelineExecutableStatisticFormatKHR::UINT64 => {
                        ExecutableStatValue::U64(unsafe { s.value.u64 })
                    }
                    vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => {
                        ExecutableStatValue::F64(unsafe { s.value.f64 })
                    }
                    other => {
                        return Err(format!(
                            "{}: executable #{i} ({name}) stat {stat_name:?} has unknown format {other:?}",
                            self.label()
                        ));
                    }
                };
                stats.push(RawExecutableStatistic { name: stat_name, description: stat_desc, value });
            }
            out.push(PipelineExecutableStats {
                name,
                description,
                stages: exec.stages,
                subgroup_size: exec.subgroup_size,
                stats,
            });
        }
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExecutableStatValue {
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
}

impl ExecutableStatValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            Self::I64(v) => u64::try_from(v).ok(),
            Self::F64(v) if v.is_finite() && v >= 0.0 && v.fract() == 0.0 && v <= u64::MAX as f64 => {
                Some(v as u64)
            }
            Self::Bool(_) | Self::F64(_) => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RawExecutableStatistic {
    pub name: String,
    pub description: String,
    pub value: ExecutableStatValue,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PipelineExecutableStats {
    pub name: String,
    pub description: String,
    pub stages: vk::ShaderStageFlags,
    pub subgroup_size: u32,
    pub stats: Vec<RawExecutableStatistic>,
}

impl Drop for TargetDevice {
    fn drop(&mut self) {
        let deferred = std::mem::take(self.deferred.get_mut().unwrap_or_else(|e| e.into_inner()));
        let device = &self.device;
        let action = teardown_policy(*self.poisoned.get_mut(), || unsafe { device.device_wait_idle() });
        if action == TeardownAction::LeakDeviceAndInstance {
            eprintln!("veprof_replay: {} is poisoned or failed to idle; leaking its VkDevice and parent VkInstance", self.label());
        }
        let engines = self.game.is_some();
        let (pool, cache) = (self.pool, self.persistent_cache.get_mut().unwrap_or_else(|e| e.into_inner()));
        apply_teardown(action, &self.instance_owner, deferred, |deferred, flush_cache| {
            for destroy in deferred {
                destroy(device);
            }
            if let Some(Ok(ground)) = self.ground.get() {
                ground.lock().unwrap_or_else(|e| e.into_inner()).destroy(device);
            }
            if flush_cache {
                cache.flush(device);
            }
            cache.destroy(device);
            unsafe {
                device.destroy_command_pool(pool, None);
                if !engines {
                    device.destroy_device(None);
                }
            }
        });
        if action == TeardownAction::LeakDeviceAndInstance {
            std::mem::forget(self.game.take());
        }
    }
}

pub struct ReplayHost {
    pub rtx4090: TargetDevice,
    pub radv: TargetDevice,
    pub skipped: Vec<String>,
}

struct Candidate {
    pd: vk::PhysicalDevice,
    name: String,
    device_uuid: [u8; 16],
    props: vk::PhysicalDeviceProperties,
    identity: DeviceIdentity,
    sg13: SubgroupControlProps,
}

#[derive(Clone, Copy)]
struct SubgroupControlProps {
    min: u32,
    max: u32,
    max_compute_workgroup_subgroups: u32,
    stages: vk::ShaderStageFlags,
}

fn has_ext(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
}

struct EnumeratedReplayHost {
    owner: Arc<VulkanInstanceOwner>,
    rtx: Vec<Candidate>,
    radv: Vec<Candidate>,
    skipped: Vec<String>,
}

/// `Err` says why the card is no replay target.
fn candidate(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Result<(GpuSlot, Candidate), String> {
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut sg13 = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id).push_next(&mut driver).push_next(&mut sg13);
    unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
    let props = p2.properties;
    let name = props.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
    if is_software_rasterizer(props.device_type, &name) {
        return Err(format!("{name} (software rasterizer)"));
    }
    if props.api_version < vk::API_VERSION_1_3 {
        return Err(format!("{name} (Vulkan < 1.3)"));
    }
    let sg = SubgroupControlProps {
        min: sg13.min_subgroup_size,
        max: sg13.max_subgroup_size,
        max_compute_workgroup_subgroups: sg13.max_compute_workgroup_subgroups,
        stages: sg13.required_subgroup_size_stages,
    };
    let identity = identity_from_vk(&props, &id, driver.driver_id);
    match classify_gpu(props.vendor_id, &name, driver.driver_id, sg.min, sg.max) {
        Some(slot) => Ok((slot, Candidate { pd, name, device_uuid: id.device_uuid, props, identity, sg13: sg })),
        None => Err(format!("{name} (vendor {:#06x}, driver {:?}, subgroup {}..{}) is not a replay target", props.vendor_id, driver.driver_id, sg.min, sg.max)),
    }
}

fn enumerate_replay_candidates() -> Result<EnumeratedReplayHost, String> {
    let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("load Vulkan loader: {e}"))?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let instance = unsafe {
        entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
    }
    .map_err(|e| format!("create Vulkan 1.3 instance: {e:?}"))?;
    let owner = Arc::new(VulkanInstanceOwner { _entry: entry, instance, engines: None });
    let instance = owner.instance();
    let pds = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("enumerate physical devices: {e:?}"))?;
    let mut skipped = Vec::new();
    let mut rtx: Vec<Candidate> = Vec::new();
    let mut radv: Vec<Candidate> = Vec::new();
    for pd in pds {
        match candidate(instance, pd) {
            Ok((GpuSlot::Rtx4090, cand)) => rtx.push(cand),
            Ok((GpuSlot::Radv, cand)) => radv.push(cand),
            Err(why) => skipped.push(why),
        }
    }
    Ok(EnumeratedReplayHost { owner, rtx, radv, skipped })
}

fn pick_replay_candidate(slot: GpuSlot, mut list: Vec<Candidate>, skipped: &[String]) -> Result<Candidate, String> {
    match list.len() {
        1 => Ok(list.remove(0)),
        0 => Err(format!(
            "veprof replay requires the {} GPU (RTX 4090 wave32 / RADV wave32+64); none found (skipped: {skipped:?})",
            slot.label()
        )),
        n => Err(format!(
            "veprof replay found {n} {} GPUs ({:?}); exactly one is required",
            slot.label(),
            list.iter().map(|c| &c.name).collect::<Vec<_>>()
        )),
    }
}

impl ReplayHost {
    pub fn open_required_pair() -> Result<Self, String> {
        let host = enumerate_replay_candidates()?;
        let rtx = pick_replay_candidate(GpuSlot::Rtx4090, host.rtx, &host.skipped)?;
        let radv = pick_replay_candidate(GpuSlot::Radv, host.radv, &host.skipped)?;
        if rtx.device_uuid == radv.device_uuid {
            return Err(format!(
                "RTX 4090 ({}) and RADV ({}) report the same device UUID {:02x?}",
                rtx.name, radv.name, rtx.device_uuid
            ));
        }
        let rtx4090 = open_target(&host.owner, GpuSlot::Rtx4090, rtx, None).map_err(|e| format!("open RTX 4090: {e}"))?;
        let radv = open_target(&host.owner, GpuSlot::Radv, radv, None).map_err(|e| format!("open RADV: {e}"))?;
        Ok(Self { rtx4090, radv, skipped: host.skipped })
    }

    pub fn open_rtx4090() -> Result<TargetDevice, String> {
        let host = enumerate_replay_candidates()?;
        let rtx = pick_replay_candidate(GpuSlot::Rtx4090, host.rtx, &host.skipped)?;
        open_target(&host.owner, GpuSlot::Rtx4090, rtx, None).map_err(|e| format!("open RTX 4090: {e}"))
    }

    /// The RTX 4090 as the game opens it, with the engine's own device; its driver binaries go into `store`, a folder of the replay's own. `modules` says what they are if not the game's own.
    pub fn open_in_game_form(store: &Path, modules: &'static str) -> Result<TargetDevice, String> {
        let game = GameParts::open(store, modules)?;
        let instance = Arc::clone(&game.device.instance);
        let (slot, cand) = candidate(&instance.instance, instance.physical_device)?;
        if slot != GpuSlot::Rtx4090 {
            return Err(format!("the engine chose {}, and only the RTX 4090 is replayed in the game's form", cand.name));
        }
        let owner = Arc::new(VulkanInstanceOwner { _entry: instance.entry.clone(), instance: instance.instance.clone(), engines: Some(instance) });
        let dev = open_target(&owner, slot, cand, Some(game)).map_err(|e| format!("open the RTX 4090 in the game's form: {e}"))?;
        println!("{}", dev.game.as_ref().expect("given above").form().line());
        Ok(dev)
    }

    pub fn device(&self, target: TargetId) -> &TargetDevice {
        match GpuSlot::of(target) {
            GpuSlot::Rtx4090 => &self.rtx4090,
            GpuSlot::Radv => &self.radv,
        }
    }

    pub fn profiles(&self) -> BTreeMap<TargetId, TargetDeviceProfile> {
        [&self.rtx4090, &self.radv]
            .into_iter()
            .flat_map(|d| d.slot.targets().iter().map(move |&t| (t, d.profile_for(t))))
            .collect()
    }

    pub fn flush_persistent_caches(&self) {
        self.rtx4090.flush_persistent_cache();
        self.radv.flush_persistent_cache();
    }
}

/// `game`: the engine's own device, which is then taken as it is; what the engine leaves off is off here too.
fn open_target(owner: &Arc<VulkanInstanceOwner>, slot: GpuSlot, cand: Candidate, game: Option<GameParts>) -> Result<TargetDevice, String> {
    let instance = owner.instance();
    let pd = cand.pd;
    let label = format!("{} [{}]", cand.name, slot.label());
    let exts = unsafe { instance.enumerate_device_extension_properties(pd) }
        .map_err(|e| format!("{label}: enumerate extensions: {e:?}"))?;
    let divisor_ext = if has_ext(&exts, vk::KHR_VERTEX_ATTRIBUTE_DIVISOR_NAME) {
        vk::KHR_VERTEX_ATTRIBUTE_DIVISOR_NAME
    } else if has_ext(&exts, vk::EXT_VERTEX_ATTRIBUTE_DIVISOR_NAME) {
        vk::EXT_VERTEX_ATTRIBUTE_DIVISOR_NAME
    } else {
        return Err(format!("{label} lacks VK_KHR_vertex_attribute_divisor / VK_EXT_vertex_attribute_divisor"));
    };
    let required_exts = [
        vk::EXT_ROBUSTNESS2_NAME,
        vk::KHR_FRAGMENT_SHADER_BARYCENTRIC_NAME,
        vk::EXT_MESH_SHADER_NAME,
        vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME,
        vk::KHR_SHADER_QUAD_CONTROL_NAME,
        divisor_ext,
    ];
    let missing: Vec<_> = required_exts.iter().filter(|n| !has_ext(&exts, n)).collect();
    if !missing.is_empty() {
        return Err(format!("{label} lacks required extensions {missing:?}"));
    }
    let game_binding = game.is_none() && GAME_BINDING_EXTS.iter().all(|name| has_ext(&exts, name)) && offers_game_binding(instance, pd);
    let has_pipeline_robustness_ext = has_ext(&exts, vk::EXT_PIPELINE_ROBUSTNESS_NAME);
    let has_pipeline_exec_props_ext = has_ext(&exts, vk::KHR_PIPELINE_EXECUTABLE_PROPERTIES_NAME);
    let conservative_raster_supported = has_ext(&exts, vk::EXT_CONSERVATIVE_RASTERIZATION_NAME);
    let deriv = DerivativeSupport {
        khr: has_ext(&exts, KHR_COMPUTE_SHADER_DERIVATIVES_NAME),
        nv: has_ext(&exts, vk::NV_COMPUTE_SHADER_DERIVATIVES_NAME),
        ..Default::default()
    };

    let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut r2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
    let mut pr_feat = vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default();
    let mut exec_props_feat = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
    let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
    let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
    let mut reconv = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
    let mut quad = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default();
    let mut divisor = vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR::default();
    let mut deriv_feat = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
    let mut library_feat = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
    let mut eds3_feat = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
    let mut clip_feat = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
    let mut texel_feat = vk::PhysicalDeviceTexelBufferAlignmentFeaturesEXT::default();
    let has_library_ext = has_ext(&exts, vk::KHR_PIPELINE_LIBRARY_NAME) && has_ext(&exts, vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME);
    let mut q = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut f11)
        .push_next(&mut f12)
        .push_next(&mut f13)
        .push_next(&mut r2)
        .push_next(&mut bary)
        .push_next(&mut mesh)
        .push_next(&mut reconv)
        .push_next(&mut quad)
        .push_next(&mut divisor);
    if has_pipeline_robustness_ext {
        q = q.push_next(&mut pr_feat);
    }
    if has_ext(&exts, vk::EXT_TEXEL_BUFFER_ALIGNMENT_NAME) {
        q = q.push_next(&mut texel_feat);
    }
    if has_pipeline_exec_props_ext {
        q = q.push_next(&mut exec_props_feat);
    }
    if deriv.khr || deriv.nv {
        q = q.push_next(&mut deriv_feat);
    }
    if has_library_ext {
        q = q.push_next(&mut library_feat);
    }
    if has_ext(&exts, vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME) && has_ext(&exts, vk::EXT_DEPTH_CLIP_ENABLE_NAME) {
        q = q.push_next(&mut eds3_feat).push_next(&mut clip_feat);
    }
    unsafe { instance.get_physical_device_features2(pd, &mut q) };
    let mut base = q.features;
    let depth_bounds_supported = base.depth_bounds == vk::TRUE;
    let deriv = DerivativeSupport {
        quads: (deriv.khr || deriv.nv) && deriv_feat.compute_derivative_group_quads == vk::TRUE,
        linear: (deriv.khr || deriv.nv) && deriv_feat.compute_derivative_group_linear == vk::TRUE,
        ..deriv
    };
    let required = [
        ("robustBufferAccess", base.robust_buffer_access),
        ("shaderInt64", base.shader_int64),
        ("fragmentStoresAndAtomics", base.fragment_stores_and_atomics),
        ("vertexPipelineStoresAndAtomics", base.vertex_pipeline_stores_and_atomics),
        ("independentBlend", base.independent_blend),
        ("dualSrcBlend", base.dual_src_blend),
        ("depthClamp", base.depth_clamp),
        ("geometryShader", base.geometry_shader),
        ("logicOp", base.logic_op),
        ("samplerAnisotropy", base.sampler_anisotropy),
        ("fillModeNonSolid", base.fill_mode_non_solid),
        ("bufferDeviceAddress", f12.buffer_device_address),
        ("shaderFloat16", f12.shader_float16),
        ("vulkanMemoryModel", f12.vulkan_memory_model),
        ("vulkanMemoryModelDeviceScope", f12.vulkan_memory_model_device_scope),
        ("drawIndirectCount", f12.draw_indirect_count),
        ("samplerFilterMinmax", f12.sampler_filter_minmax),
        ("samplerMirrorClampToEdge", f12.sampler_mirror_clamp_to_edge),
        ("descriptorIndexing", f12.descriptor_indexing),
        ("runtimeDescriptorArray", f12.runtime_descriptor_array),
        ("descriptorBindingPartiallyBound", f12.descriptor_binding_partially_bound),
        ("shaderSampledImageArrayNonUniformIndexing", f12.shader_sampled_image_array_non_uniform_indexing),
        ("shaderStorageImageArrayNonUniformIndexing", f12.shader_storage_image_array_non_uniform_indexing),
        ("shaderStorageBufferArrayNonUniformIndexing", f12.shader_storage_buffer_array_non_uniform_indexing),
        ("shaderUniformTexelBufferArrayNonUniformIndexing", f12.shader_uniform_texel_buffer_array_non_uniform_indexing),
        ("shaderStorageTexelBufferArrayNonUniformIndexing", f12.shader_storage_texel_buffer_array_non_uniform_indexing),
        ("dynamicRendering", f13.dynamic_rendering),
        ("synchronization2", f13.synchronization2),
        ("subgroupSizeControl", f13.subgroup_size_control),
        ("computeFullSubgroups", f13.compute_full_subgroups),
        ("shaderDemoteToHelperInvocation", f13.shader_demote_to_helper_invocation),
        ("pipelineCreationCacheControl", f13.pipeline_creation_cache_control),
        ("robustBufferAccess2", r2.robust_buffer_access2),
        ("robustImageAccess2", r2.robust_image_access2),
        ("nullDescriptor", r2.null_descriptor),
        ("fragmentShaderBarycentric", bary.fragment_shader_barycentric),
        ("meshShader", mesh.mesh_shader),
        ("shaderMaximalReconvergence", reconv.shader_maximal_reconvergence),
        ("shaderQuadControl", quad.shader_quad_control),
        ("vertexAttributeInstanceRateDivisor", divisor.vertex_attribute_instance_rate_divisor),
    ];
    let missing: Vec<&str> = required.iter().filter(|(_, on)| *on != vk::TRUE).map(|(n, _)| *n).collect();
    if !missing.is_empty() {
        return Err(format!("{label} lacks required features {missing:?}"));
    }
    // The engine never asks for these queries, and where a device has them on the driver writes counting into every mesh program (256 bytes in b7a81f5b96f4ca93).
    let count_meshes = match std::env::var("VSV_VEPROF_MESH_QUERIES").as_deref() {
        Err(_) | Ok("0") => false,
        Ok("1") => {
            eprintln!("WARNING: mesh-shader queries are on: the driver's mesh code and its times are not the game's");
            true
        }
        Ok(other) => return Err(format!("VSV_VEPROF_MESH_QUERIES is 0 or 1, got {other:?}")),
    };
    if game.is_some() && count_meshes {
        return Err("VSV_VEPROF_MESH_QUERIES belongs to the old form: the game's device has no such queries".into());
    }
    let mesh_shader_queries = count_meshes && mesh.mesh_shader_queries == vk::TRUE;
    let pipeline_statistics_query = game.is_none() && base.pipeline_statistics_query == vk::TRUE;
    let divisor_zero = divisor.vertex_attribute_instance_rate_zero_divisor == vk::TRUE;
    let compute_full_subgroups = f13.compute_full_subgroups == vk::TRUE;

    let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    let want = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
    let qfi = families
        .iter()
        .position(|q| q.queue_flags.contains(want) && q.queue_count > 0)
        .ok_or_else(|| format!("{label} has no GRAPHICS|COMPUTE|TRANSFER queue family"))? as u32;
    let (qfi, queue_index) = game.as_ref().map_or((qfi, 0), |game| (game.device.graphics_queue.family, game.device.graphics_queue.index));

    let mut mesh_props = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
    let mut r2_props = vk::PhysicalDeviceRobustness2PropertiesEXT::default();
    let mut desc_idx_props = vk::PhysicalDeviceDescriptorIndexingProperties::default();
    let mut float_controls = vk::PhysicalDeviceFloatControlsProperties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut mesh_props)
        .push_next(&mut r2_props)
        .push_next(&mut desc_idx_props)
        .push_next(&mut float_controls);
    // As the engine asks: single elements where the card allows them, else the coarse limit alone.
    let single_texels = texel_feat.texel_buffer_alignment == vk::TRUE;
    let mut texel_props = vk::PhysicalDeviceTexelBufferAlignmentProperties::default();
    if single_texels {
        p2 = p2.push_next(&mut texel_props);
    }
    unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
    let coarse_texels = p2.properties.limits.min_texel_buffer_offset_alignment.max(1);
    let texel_starts = if single_texels { vesuvite_gpu_vk::resource::TexelStarts::from_props(&texel_props) } else { vesuvite_gpu_vk::resource::TexelStarts::coarse(coarse_texels) };
    float_controls.p_next = std::ptr::null_mut();
    let host_float = FloatDeviceFacts {
        identity: cand.identity,
        device_name: &cand.name,
        shader_float16: f12.shader_float16 == vk::TRUE,
        float_controls,
    }
    .process_options();
    let pipeline_robustness_enabled =
        has_pipeline_robustness_ext && pr_feat.pipeline_robustness == vk::TRUE;
    let pipeline_exec_props_enabled =
        game.is_none() && has_pipeline_exec_props_ext && exec_props_feat.pipeline_executable_info == vk::TRUE;
    let robust_ssbo_loads_env =
        parse_robust_ssbo_loads_env(std::env::var(ENV_VK_ROBUST_SSBO_LOADS).ok().as_deref());
    let force_robust_access =
        parse_robust_access_env(std::env::var(ENV_VK_ROBUST_ACCESS).ok().as_deref());
    let pipeline_robustness_ssbo2_status =
        admit_pipeline_robustness_ssbo2(&PipelineRobustnessSsbo2Facts {
            env_on: robust_ssbo_loads_env,
            pipeline_robustness_enabled,
            has_robustness2_ext: true,
            robust_buffer_access2_supported: r2.robust_buffer_access2 == vk::TRUE,
            null_descriptor_enabled: r2.null_descriptor == vk::TRUE,
            robust_storage_buffer_access_size_alignment: r2_props
                .robust_storage_buffer_access_size_alignment,
            robust_buffer_access_update_after_bind: desc_idx_props
                .robust_buffer_access_update_after_bind
                == vk::TRUE,
            storage_buffer_uab_enabled: f12.descriptor_binding_storage_buffer_update_after_bind
                == vk::TRUE,
            storage_texel_buffer_uab_enabled: f12
                .descriptor_binding_storage_texel_buffer_update_after_bind
                == vk::TRUE,
            desc_buffer_props: None,
        });
    let has_pipeline_robustness_ssbo2 = pipeline_robustness_ssbo2_status.is_ok();
    let (dev_robust_buf, dev_robust_buf2) =
        replay_device_robust_buffer(has_pipeline_robustness_ssbo2, force_robust_access);
    let l = cand.props.limits;
    let format_support = profile_formats()
        .into_iter()
        .map(|f| {
            let props = unsafe { instance.get_physical_device_format_properties(pd, f) };
            (f.as_raw(), format_usage_support(&props))
        })
        .collect::<BTreeMap<_, _>>();
    let d24 = format_support
        .get(&vk::Format::D24_UNORM_S8_UINT.as_raw())
        .copied()
        .unwrap_or_default();
    let profile = TargetDeviceProfile {
        target: slot.targets()[0],
        device_name: cand.name.clone(),
        vendor_id: cand.props.vendor_id,
        device_id: cand.props.device_id,
        driver_version: cand.props.driver_version,
        pipeline_cache_uuid: cand.props.pipeline_cache_uuid,
        min_subgroup_size: cand.sg13.min,
        max_subgroup_size: cand.sg13.max,
        compute_full_subgroups,
        max_compute_workgroup_subgroups: cand.sg13.max_compute_workgroup_subgroups,
        required_subgroup_size_stages: cand.sg13.stages,
        pinnable_subgroup_stages: pinnable_stages_from(cand.sg13.min, cand.sg13.max, cand.sg13.stages),
        maximal_reconvergence: true,
        quad_control: true,
        compute_derivatives_nv: deriv.nv,
        compute_derivatives_khr: deriv.khr,
        compute_derivative_quads: deriv.quads,
        compute_derivative_linear: deriv.linear,
        zero_init_workgroup_memory: f13.shader_zero_initialize_workgroup_memory == vk::TRUE,
        pipeline_robustness_ssbo2: has_pipeline_robustness_ssbo2,
        driver_floats: match &game {
            Some(game) => game.driver_floats,
            None => driver_floats_of(cand.props.vendor_id)?,
        },
        host_float,
        conservative_raster_supported,
        depth_bounds_supported,
        d24_s8_depth_attachment_supported: d24.depth_stencil_attachment,
        d24_s8_sampled_supported: d24.sampled,
        d24_s8_storage_supported: d24.storage,
        max_compute_work_group_count: l.max_compute_work_group_count,
        max_compute_work_group_size: l.max_compute_work_group_size,
        max_compute_work_group_invocations: l.max_compute_work_group_invocations,
        max_compute_shared_memory_size: l.max_compute_shared_memory_size,
        max_mesh_work_group_count: mesh_props.max_mesh_work_group_count,
        max_mesh_work_group_size: mesh_props.max_mesh_work_group_size,
        max_mesh_work_group_invocations: mesh_props.max_mesh_work_group_invocations,
        max_mesh_shared_memory_size: mesh_props.max_mesh_shared_memory_size,
        max_mesh_work_group_total_count: mesh_props.max_mesh_work_group_total_count,
        max_mesh_output_vertices: mesh_props.max_mesh_output_vertices,
        max_mesh_output_primitives: mesh_props.max_mesh_output_primitives,
        max_push_constants_size: l.max_push_constants_size,
        max_draw_indirect_count: l.max_draw_indirect_count,
        max_color_attachments: l.max_color_attachments,
        max_framebuffer_width: l.max_framebuffer_width,
        max_framebuffer_height: l.max_framebuffer_height,
        max_per_stage_sampled_images: l.max_per_stage_descriptor_sampled_images,
        max_per_stage_storage_images: l.max_per_stage_descriptor_storage_images,
        max_per_stage_storage_buffers: l.max_per_stage_descriptor_storage_buffers,
        max_per_stage_samplers: l.max_per_stage_descriptor_samplers,
        max_bound_descriptor_sets: l.max_bound_descriptor_sets,
        max_per_stage_resources: l.max_per_stage_resources,
        max_descriptor_set_sampled_images: l.max_descriptor_set_sampled_images,
        max_descriptor_set_storage_images: l.max_descriptor_set_storage_images,
        max_descriptor_set_storage_buffers: l.max_descriptor_set_storage_buffers,
        max_descriptor_set_samplers: l.max_descriptor_set_samplers,
        format_support,
    };
    validate_pipeline_layout_limits(&profile, 0, 0, 0).map_err(|e| format!("{label}: {e}"))?;

    f11.p_next = std::ptr::null_mut();
    f12.p_next = std::ptr::null_mut();
    f13.p_next = std::ptr::null_mut();
    f13.robust_image_access = vk::FALSE;
    base.robust_buffer_access = vk::Bool32::from(dev_robust_buf);
    let mut r2_on = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
        .robust_buffer_access2(dev_robust_buf2)
        .robust_image_access2(true)
        .null_descriptor(true);
    let mut pr_on = vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default().pipeline_robustness(true);
    let mut exec_props_on =
        vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
    let mut bary_on = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default().fragment_shader_barycentric(true);
    let mut mesh_on = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
        .mesh_shader(true)
        .mesh_shader_queries(mesh_shader_queries);
    let mut reconv_on = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default().shader_maximal_reconvergence(true);
    let mut quad_on = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default().shader_quad_control(true);
    let mut divisor_on = vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR::default()
        .vertex_attribute_instance_rate_divisor(true)
        .vertex_attribute_instance_rate_zero_divisor(divisor_zero);
    let mut deriv_on = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default()
        .compute_derivative_group_quads(deriv.quads)
        .compute_derivative_group_linear(deriv.linear);
    let pipeline_library = library_feat.graphics_pipeline_library == vk::TRUE;
    let can_draw_linked = pipeline_library
        && eds3_feat.extended_dynamic_state3_depth_clip_enable == vk::TRUE
        && eds3_feat.extended_dynamic_state3_polygon_mode == vk::TRUE
        && clip_feat.depth_clip_enable == vk::TRUE;
    let mut eds3_on = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
        .extended_dynamic_state3_depth_clip_enable(true)
        .extended_dynamic_state3_polygon_mode(true);
    let mut clip_on = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default().depth_clip_enable(true);
    let mut library_on = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default().graphics_pipeline_library(true);
    let mut ext_names = required_exts.map(CStr::as_ptr).to_vec();
    let mut features = vk::PhysicalDeviceFeatures2::default()
        .features(base)
        .push_next(&mut f11)
        .push_next(&mut f12)
        .push_next(&mut f13)
        .push_next(&mut r2_on)
        .push_next(&mut bary_on)
        .push_next(&mut mesh_on)
        .push_next(&mut reconv_on)
        .push_next(&mut quad_on)
        .push_next(&mut divisor_on);
    let mut texel_on = vk::PhysicalDeviceTexelBufferAlignmentFeaturesEXT::default().texel_buffer_alignment(true);
    if single_texels {
        ext_names.push(vk::EXT_TEXEL_BUFFER_ALIGNMENT_NAME.as_ptr());
        features = features.push_next(&mut texel_on);
    }
    if pipeline_robustness_enabled {
        ext_names.push(vk::EXT_PIPELINE_ROBUSTNESS_NAME.as_ptr());
        features = features.push_next(&mut pr_on);
    }
    if pipeline_exec_props_enabled {
        ext_names.push(vk::KHR_PIPELINE_EXECUTABLE_PROPERTIES_NAME.as_ptr());
        features = features.push_next(&mut exec_props_on);
    }
    if pipeline_library {
        ext_names.extend([vk::KHR_PIPELINE_LIBRARY_NAME.as_ptr(), vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME.as_ptr()]);
        features = features.push_next(&mut library_on);
    }
    if can_draw_linked {
        ext_names.extend([vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME.as_ptr(), vk::EXT_DEPTH_CLIP_ENABLE_NAME.as_ptr()]);
        features = features.push_next(&mut eds3_on).push_next(&mut clip_on);
    }
    let mut buffers_on = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default().descriptor_buffer(true);
    let mut accel_on = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
    let mut query_on = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
    if game_binding {
        ext_names.extend(GAME_BINDING_EXTS.map(CStr::as_ptr));
        features = features.push_next(&mut buffers_on).push_next(&mut accel_on).push_next(&mut query_on);
    }
    if conservative_raster_supported {
        ext_names.push(vk::EXT_CONSERVATIVE_RASTERIZATION_NAME.as_ptr());
    }
    if deriv.khr || deriv.nv {
        if deriv.quads || deriv.linear {
            features = features.push_next(&mut deriv_on);
        }
        if deriv.khr {
            ext_names.push(KHR_COMPUTE_SHADER_DERIVATIVES_NAME.as_ptr());
        }
        if deriv.nv {
            ext_names.push(vk::NV_COMPUTE_SHADER_DERIVATIVES_NAME.as_ptr());
        }
    }
    let prio = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfi).queue_priorities(&prio)];
    let create = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .enabled_extension_names(&ext_names)
        .push_next(&mut features);
    let device = match &game {
        Some(game) => game.device.raw.clone(),
        None => unsafe { instance.create_device(pd, &create, None) }.map_err(|e| format!("{label}: vkCreateDevice: {e:?}"))?,
    };
    let pool = match unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(qfi)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )
    } {
        Ok(p) => p,
        Err(e) => {
            if game.is_none() {
                unsafe { device.destroy_device(None) };
            }
            return Err(format!("{label}: command pool: {e:?}"));
        }
    };
    let queue = unsafe { device.get_device_queue(qfi, queue_index) };
    let ext_mesh_shader = ash::ext::mesh_shader::Device::new(instance, &device);
    let linked_draws = (can_draw_linked && game.is_none()).then(|| ash::ext::extended_dynamic_state3::Device::new(instance, &device));
    let ext_pipeline_executable_properties = pipeline_exec_props_enabled
        .then(|| ash::khr::pipeline_executable_properties::Device::new(instance, &device));
    let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
    let desc_buffer = match &game {
        Some(game) => game.device.desc_buffer.as_ref().map(DescriptorBuffers::of_engine),
        None => game_binding.then(|| DescriptorBuffers { ext: ash::ext::descriptor_buffer::Device::new(instance, &device), sizes: descriptor_sizes(instance, pd) }),
    };
    let cache_key = PipelineCacheKey::from_props(&cand.props);
    // Beside the engine's store it stays empty: nothing asks for it there.
    let cache_tag = if game.is_some() { "veprof_replay_beside_the_engine" } else { replay_cache_tag(has_pipeline_robustness_ssbo2, dev_robust_buf) };
    let persistent_cache = PersistentPipelineCache::open(&device, cache_key, cache_tag);
    if game.is_none() {
        eprintln!(
            "veprof_replay: {label}: {}. pipeline_robustness_ssbo2={} device_wide_robust_buffer={} align={} cache_tag={cache_tag}",
            super::executor::game_set::OLD_FORM,
            pipeline_robustness_ssbo2_status.err().unwrap_or("on"),
            dev_robust_buf,
            r2_props.robust_storage_buffer_access_size_alignment,
        );
    }
    eprintln!("veprof_replay: {label} production float options {host_float:?}");
    Ok(TargetDevice {
        slot,
        name: cand.name,
        device_uuid: cand.device_uuid,
        cache_key,
        texel_starts,
        limits: DeviceLimits {
            max_sampler_lod_bias: l.max_sampler_lod_bias,
            max_sampler_anisotropy: l.max_sampler_anisotropy,
            max_storage_buffer_range: l.max_storage_buffer_range,
            max_texel_buffer_elements: l.max_texel_buffer_elements,
            min_texel_buffer_offset_alignment: l.min_texel_buffer_offset_alignment,
        },
        instance_owner: Arc::clone(owner),
        pd,
        device,
        queue,
        pool,
        mem_props,
        ext_mesh_shader,
        ext_pipeline_executable_properties,
        compute_derivatives_khr: deriv.khr,
        compute_derivatives_nv: deriv.nv,
        compute_derivative_quads: deriv.quads,
        compute_derivative_linear: deriv.linear,
        divisor_zero,
        mesh_shader_queries,
        pipeline_statistics_query,
        pipeline_library,
        linked_draws,
        conservative_raster_supported,
        depth_bounds_supported,
        has_pipeline_robustness_ssbo2,
        desc_buffer,
        game_binding: AtomicBool::new(false),
        profile,
        persistent_cache: RwLock::new(persistent_cache),
        queue_exec_lock: Mutex::new(()),
        poisoned: AtomicBool::new(false),
        deferred: Mutex::new(Vec::new()),
        ground: super::records::ground::Once::new(),
        game,
    })
}

/// What the game's set layouts need beside what every replay needs: descriptor buffers, and ray structures for the array of them in set 0.
const GAME_BINDING_EXTS: [&CStr; 4] = [vk::EXT_DESCRIPTOR_BUFFER_NAME, vk::KHR_ACCELERATION_STRUCTURE_NAME, vk::KHR_RAY_QUERY_NAME, vk::KHR_DEFERRED_HOST_OPERATIONS_NAME];

fn offers_game_binding(instance: &ash::Instance, pd: vk::PhysicalDevice) -> bool {
    let mut buffers = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
    let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
    let mut query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
    let mut asked = vk::PhysicalDeviceFeatures2::default().push_next(&mut buffers).push_next(&mut accel).push_next(&mut query);
    unsafe { instance.get_physical_device_features2(pd, &mut asked) };
    [buffers.descriptor_buffer, accel.acceleration_structure, query.ray_query].iter().all(|&f| f == vk::TRUE)
}

fn descriptor_sizes(instance: &ash::Instance, pd: vk::PhysicalDevice) -> vk::PhysicalDeviceDescriptorBufferPropertiesEXT<'static> {
    let mut sizes = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
    let mut asked = vk::PhysicalDeviceProperties2::default().push_next(&mut sizes);
    unsafe { instance.get_physical_device_properties2(pd, &mut asked) };
    sizes.p_next = std::ptr::null_mut();
    sizes
}

pub fn ensure_private_dir_0700(dir: &Path) -> Result<(), String> {
    match std::fs::symlink_metadata(dir) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if let Some(parent) = dir.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create parent of {}: {e}", dir.display()))?;
            }
            match DirBuilder::new().mode(0o700).create(dir) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(format!("create {}: {e}", dir.display())),
            }
        }
        Err(e) => return Err(format!("stat {}: {e}", dir.display())),
    }
    let meta = std::fs::symlink_metadata(dir).map_err(|e| format!("stat {}: {e}", dir.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!("{} is a symlink, not a private directory", dir.display()));
    }
    if !meta.is_dir() {
        return Err(format!("{} is not a directory", dir.display()));
    }
    let mode = meta.permissions().mode();
    if mode & 0o077 != 0 {
        return Err(format!("{} has mode {:o}; group/other bits must be clear", dir.display(), mode & 0o777));
    }
    Ok(())
}

const MAX_ATOMIC_TMP_ATTEMPTS: usize = 64;

struct OwnedTempFile {
    path: PathBuf,
    armed: bool,
}

impl Drop for OwnedTempFile {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

pub fn write_atomic_0600(path: &Path, bytes: &[u8]) -> Result<(), String> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("{} has no UTF-8 file name", path.display()))?
        .to_owned();
    write_atomic_0600_with(path, bytes, || {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        path.with_file_name(format!(".{name}.tmp.{}.{seq}", std::process::id()))
    })
}

fn write_atomic_0600_with(path: &Path, bytes: &[u8], mut next_tmp: impl FnMut() -> PathBuf) -> Result<(), String> {
    let mut attempt = 0;
    let (mut guard, mut file) = loop {
        attempt += 1;
        let tmp = next_tmp();
        match OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp) {
            Ok(f) => break (OwnedTempFile { path: tmp, armed: true }, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < MAX_ATOMIC_TMP_ATTEMPTS => continue,
            Err(e) => return Err(format!("create {}: {e}", tmp.display())),
        }
    };
    let written = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    written
        .and_then(|()| std::fs::rename(&guard.path, path))
        .map_err(|e| format!("atomic write {}: {e}", path.display()))?;
    guard.armed = false;
    Ok(())
}

pub fn check_cache_blob(bytes: &[u8], key: &PipelineCacheKey) -> Result<(), CacheBlobError> {
    let header_len = VK_PIPELINE_CACHE_HEADER_V1_LEN;
    if bytes.len() < header_len {
        return Err(CacheBlobError::TooShort { len: bytes.len(), min: header_len });
    }
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 header bytes"));
    let (header_size, version, vendor_id, device_id) = (word(0), word(4), word(8), word(12));
    if header_size != header_len as u32 {
        return Err(CacheBlobError::InvalidHeader(format!("headerSize {header_size} != {header_len}")));
    }
    let v1 = vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32;
    if version != v1 {
        return Err(CacheBlobError::InvalidHeader(format!("headerVersion {version} != {v1}")));
    }
    if (vendor_id, device_id) != (key.vendor_id, key.device_id) {
        return Err(CacheBlobError::InvalidHeader(format!(
            "vendor/device {vendor_id:#06x}/{device_id:#06x} != {:#06x}/{:#06x}",
            key.vendor_id, key.device_id
        )));
    }
    if bytes.len() == header_len {
        return Err(CacheBlobError::InvalidHeader("header-only blob carries no pipeline data".into()));
    }
    let actual: [u8; 16] = bytes[16..32].try_into().expect("16 UUID bytes");
    if actual != key.pipeline_cache_uuid {
        return Err(CacheBlobError::UuidMismatch { expected: key.pipeline_cache_uuid, actual });
    }
    Ok(())
}

pub fn load_validated_cache_blob(path: &Path, key: &PipelineCacheKey, max_bytes: u64) -> Result<Vec<u8>, CacheBlobError> {
    let shown = || path.display().to_string();
    let meta = std::fs::symlink_metadata(path).map_err(|e| CacheBlobError::Io(format!("stat {}: {e}", shown())))?;
    if !meta.file_type().is_file() {
        return Err(CacheBlobError::NotRegularFile(shown()));
    }
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
        .map_err(|e| match e.raw_os_error() {
            Some(libc::ELOOP) => CacheBlobError::NotRegularFile(shown()),
            _ => CacheBlobError::Io(format!("open {}: {e}", shown())),
        })?;
    let meta = file.metadata().map_err(|e| CacheBlobError::Io(format!("fstat {}: {e}", shown())))?;
    if !meta.is_file() {
        return Err(CacheBlobError::NotRegularFile(shown()));
    }
    if meta.len() > max_bytes {
        return Err(CacheBlobError::TooLarge { len: meta.len(), max: max_bytes });
    }
    let bytes = read_capped(file, max_bytes).map_err(|e| CacheBlobError::Io(format!("read {}: {e}", shown())))?;
    if bytes.len() as u64 > max_bytes {
        return Err(CacheBlobError::TooLarge { len: bytes.len() as u64, max: max_bytes });
    }
    check_cache_blob(&bytes, key)?;
    Ok(bytes)
}

fn read_capped(file: File, max_bytes: u64) -> std::io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1)).read_to_end(&mut bytes)?;
    Ok(bytes)
}

pub fn validate_warm_cache_feedback(flags: vk::PipelineCreationFeedbackFlags) -> Result<(), String> {
    if !flags.contains(vk::PipelineCreationFeedbackFlags::VALID) {
        return Err(format!("warm pipeline feedback {flags:?} is not VALID"));
    }
    if !flags.contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT) {
        return Err(format!(
            "warm pipeline feedback {flags:?} lacks APPLICATION_PIPELINE_CACHE_HIT; the pipeline did not come from the reloaded blob"
        ));
    }
    Ok(())
}

pub fn validate_empty_control_feedback(
    create_result_was_compile_required: bool,
    flags: vk::PipelineCreationFeedbackFlags,
) -> Result<(), String> {
    if flags.contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT) {
        return Err(format!("empty pipeline cache claimed APPLICATION_PIPELINE_CACHE_HIT ({flags:?})"));
    }
    if create_result_was_compile_required {
        return Ok(());
    }
    if !flags.contains(vk::PipelineCreationFeedbackFlags::VALID) {
        return Err(format!(
            "empty-cache control created a pipeline without PIPELINE_COMPILE_REQUIRED and without VALID feedback ({flags:?})"
        ));
    }
    Ok(())
}

pub fn mask_d24_depth_words(bytes: &mut [u8]) {
    assert!(bytes.len().is_multiple_of(4),"D24 depth readback of {} bytes is not whole 32-bit words", bytes.len());
    for word in bytes.chunks_exact_mut(4) {
        let v = u32::from_le_bytes(word.try_into().expect("4 bytes")) & 0x00ff_ffff;
        word.copy_from_slice(&v.to_le_bytes());
    }
}

pub fn hash_canonical_outputs(outputs: &[(&str, &[u8])]) -> (String, u64) {
    let mut h = blake3::Hasher::new();
    h.update(OUTPUT_HASH_DOMAIN);
    let mut total = 0u64;
    for (key, bytes) in outputs {
        h.update(&(key.len() as u64).to_le_bytes());
        h.update(key.as_bytes());
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(bytes);
        total += bytes.len() as u64;
    }
    (h.finalize().to_hex().to_string(), total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("time")
                .as_nanos();
            let p = std::env::temp_dir().join(format!(
                "veprof_vkdev_{tag}_{}_{nonce}_{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            Self(p)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn key() -> PipelineCacheKey {
        PipelineCacheKey {
            vendor_id: VENDOR_AMD,
            device_id: 0x73bf,
            driver_version: 0x0060_4007,
            pipeline_cache_uuid: [0x5a; 16],
        }
    }

    fn blob(key: &PipelineCacheKey, payload: usize) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&(VK_PIPELINE_CACHE_HEADER_V1_LEN as u32).to_le_bytes());
        b.extend_from_slice(&(vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32).to_le_bytes());
        b.extend_from_slice(&key.vendor_id.to_le_bytes());
        b.extend_from_slice(&key.device_id.to_le_bytes());
        b.extend_from_slice(&key.pipeline_cache_uuid);
        b.extend((0..payload).map(|i| i as u8));
        b
    }

    #[test]
    fn load_validated_cache_blob_accepts_valid_v1_blob() {
        let dir = TestDir::new("blob_ok");
        ensure_private_dir_0700(&dir.0).unwrap();
        let k = key();
        let bytes = blob(&k, 96);
        let path = dir.0.join("cold.bin");
        write_atomic_0600(&path, &bytes).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(load_validated_cache_blob(&path, &k, 1 << 20).unwrap(), bytes);
    }

    #[test]
    fn load_validated_cache_blob_rejects_truncated_and_oversized_blobs() {
        let dir = TestDir::new("blob_trunc");
        ensure_private_dir_0700(&dir.0).unwrap();
        let k = key();
        let header_only = dir.0.join("header_only.bin");
        write_atomic_0600(&header_only, &blob(&k, 0)).unwrap();
        let err = load_validated_cache_blob(&header_only, &k, 1 << 20).unwrap_err();
        assert!(matches!(&err, CacheBlobError::InvalidHeader(m) if m.contains("header-only")), "{err:?}");
        let short = dir.0.join("short.bin");
        write_atomic_0600(&short, &blob(&k, 64)[..20]).unwrap();
        assert_eq!(load_validated_cache_blob(&short, &k, 1 << 20), Err(CacheBlobError::TooShort { len: 20, min: 32 }));
        let big = dir.0.join("big.bin");
        write_atomic_0600(&big, &blob(&k, 64)).unwrap();
        assert_eq!(load_validated_cache_blob(&big, &k, 40), Err(CacheBlobError::TooLarge { len: 96, max: 40 }));
    }

    #[test]
    fn load_validated_cache_blob_reports_every_single_bit_uuid_tamper_as_uuid_mismatch() {
        let dir = TestDir::new("blob_uuid");
        ensure_private_dir_0700(&dir.0).unwrap();
        let k = key();
        let good = blob(&k, 64);
        for bit in 0..128 {
            let mut bad = good.clone();
            bad[16 + bit / 8] ^= 1 << (bit % 8);
            let path = dir.0.join(format!("corrupt_uuid_{bit}.bin"));
            write_atomic_0600(&path, &bad).unwrap();
            let actual: [u8; 16] = bad[16..32].try_into().unwrap();
            assert_eq!(
                load_validated_cache_blob(&path, &k, 1 << 20),
                Err(CacheBlobError::UuidMismatch { expected: k.pipeline_cache_uuid, actual }),
                "bit {bit}"
            );
        }
    }

    #[test]
    fn load_validated_cache_blob_keeps_non_uuid_failures_distinct() {
        let dir = TestDir::new("blob_kinds");
        ensure_private_dir_0700(&dir.0).unwrap();
        let k = key();
        let good = blob(&k, 64);
        let missing = load_validated_cache_blob(&dir.0.join("absent.bin"), &k, 1 << 20);
        assert!(matches!(missing, Err(CacheBlobError::Io(_))), "{missing:?}");
        assert_eq!(load_validated_cache_blob(&dir.0, &k, 1 << 20), Err(CacheBlobError::NotRegularFile(dir.0.display().to_string())));
        for (tag, at) in [("header_size", 0), ("version", 4), ("vendor", 8), ("device", 12)] {
            let mut bad = good.clone();
            bad[at] ^= 1;
            let path = dir.0.join(format!("{tag}.bin"));
            write_atomic_0600(&path, &bad).unwrap();
            let err = load_validated_cache_blob(&path, &k, 1 << 20);
            assert!(matches!(err, Err(CacheBlobError::InvalidHeader(_))), "{tag}: {err:?}");
        }
        let mut vendor_and_uuid = good.clone();
        vendor_and_uuid[8] ^= 1;
        vendor_and_uuid[20] ^= 1;
        let path = dir.0.join("vendor_and_uuid.bin");
        write_atomic_0600(&path, &vendor_and_uuid).unwrap();
        let err = load_validated_cache_blob(&path, &k, 1 << 20);
        assert!(matches!(err, Err(CacheBlobError::InvalidHeader(_))), "UUID mismatch must only be reported for an otherwise valid header: {err:?}");
    }

    #[test]
    fn check_cache_blob_agrees_with_the_shared_header_validator() {
        let k = key();
        let good = blob(&k, 8);
        assert_eq!(check_cache_blob(&good, &k), Ok(()));
        assert!(crate::gpu::validate_pipeline_cache_header(&good, &k));
        for at in [0, 4, 8, 12, 16, 31] {
            let mut bad = good.clone();
            bad[at] ^= 0x80;
            assert!(check_cache_blob(&bad, &k).is_err(), "byte {at}");
            assert!(!crate::gpu::validate_pipeline_cache_header(&bad, &k), "byte {at}");
        }
    }

    #[test]
    fn load_validated_cache_blob_rejects_symlinks() {
        let dir = TestDir::new("blob_link");
        ensure_private_dir_0700(&dir.0).unwrap();
        let k = key();
        let real = dir.0.join("real.bin");
        write_atomic_0600(&real, &blob(&k, 64)).unwrap();
        let link = dir.0.join("link.bin");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        assert_eq!(load_validated_cache_blob(&link, &k, 1 << 20), Err(CacheBlobError::NotRegularFile(link.display().to_string())));
    }

    #[test]
    fn write_atomic_0600_never_unlinks_a_colliding_foreign_path() {
        let dir = TestDir::new("atomic_collide");
        ensure_private_dir_0700(&dir.0).unwrap();
        let path = dir.0.join("blob.bin");
        let foreign = dir.0.join("foreign.tmp");
        std::fs::write(&foreign, b"not ours").unwrap();
        let fresh = dir.0.join("fresh.tmp");
        let mut names = vec![fresh.clone(), foreign.clone()];
        write_atomic_0600_with(&path, b"payload", || names.pop().unwrap()).unwrap();
        assert_eq!(std::fs::read(&foreign).unwrap(), b"not ours");
        assert_eq!(std::fs::read(&path).unwrap(), b"payload");
        assert!(!fresh.exists());

        let err = write_atomic_0600_with(&path, b"again", || foreign.clone()).unwrap_err();
        assert!(err.contains("create"), "{err}");
        assert_eq!(std::fs::read(&foreign).unwrap(), b"not ours");
        assert_eq!(std::fs::read(&path).unwrap(), b"payload");

        let missing_dir = dir.0.join("no_such_dir").join("x.tmp");
        assert!(write_atomic_0600_with(&path, b"again", || missing_dir.clone()).is_err());
        assert_eq!(std::fs::read(&foreign).unwrap(), b"not ours");
    }

    #[test]
    fn write_atomic_0600_removes_only_its_own_temp_when_rename_fails() {
        let dir = TestDir::new("atomic_rename");
        ensure_private_dir_0700(&dir.0).unwrap();
        let target_dir = dir.0.join("occupied");
        std::fs::create_dir(&target_dir).unwrap();
        std::fs::write(target_dir.join("keep"), b"x").unwrap();
        let tmp = dir.0.join("own.tmp");
        assert!(write_atomic_0600_with(&target_dir, b"payload", || tmp.clone()).is_err());
        assert!(!tmp.exists());
        assert_eq!(std::fs::read(target_dir.join("keep")).unwrap(), b"x");
    }

    struct DropFlag(Arc<std::sync::atomic::AtomicBool>);

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    fn parent() -> (Arc<DropFlag>, Arc<std::sync::atomic::AtomicBool>) {
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        (Arc::new(DropFlag(Arc::clone(&dropped))), dropped)
    }

    #[test]
    fn teardown_policy_leaks_parent_instance_when_device_is_poisoned() {
        let action = teardown_policy(true, || panic!("a poisoned device must never reach vkDeviceWaitIdle"));
        assert_eq!(action, TeardownAction::LeakDeviceAndInstance);
        let (instance, dropped) = parent();
        let (child, child_dropped) = parent();
        apply_teardown(action, &instance, child, |_, _| panic!("a poisoned device must not be destroyed"));
        drop(instance);
        assert!(!dropped.load(Ordering::SeqCst), "the parent instance outlived its poisoned device");
        assert!(!child_dropped.load(Ordering::SeqCst), "deferred children of a poisoned device are leaked");

        let action = teardown_policy(false, || Err(vk::Result::TIMEOUT));
        assert_eq!(action, TeardownAction::LeakDeviceAndInstance);
        let (instance, dropped) = parent();
        apply_teardown(action, &instance, (), |_, _| panic!("a device that failed to idle must not be destroyed"));
        drop(instance);
        assert!(!dropped.load(Ordering::SeqCst));
    }

    #[test]
    fn teardown_policy_destroys_instance_when_clean() {
        for (idle, flush) in [(Ok(()), true), (Err(vk::Result::ERROR_DEVICE_LOST), false)] {
            let action = teardown_policy(false, || idle);
            assert_eq!(action, TeardownAction::Destroy { flush_cache: flush });
            let (instance, dropped) = parent();
            let (child, child_dropped) = parent();
            let mut destroyed = None;
            apply_teardown(action, &instance, child, |c, f| {
                drop(c);
                destroyed = Some(f);
            });
            assert_eq!(destroyed, Some(flush));
            assert!(child_dropped.load(Ordering::SeqCst));
            drop(instance);
            assert!(dropped.load(Ordering::SeqCst), "the parent instance is destroyed once its clean device is gone");
        }
    }

    #[test]
    fn warm_feedback_requires_valid_and_application_cache_hit() {
        use vk::PipelineCreationFeedbackFlags as F;
        assert!(validate_warm_cache_feedback(F::VALID | F::APPLICATION_PIPELINE_CACHE_HIT).is_ok());
        assert!(
            validate_warm_cache_feedback(
                F::VALID | F::APPLICATION_PIPELINE_CACHE_HIT | F::BASE_PIPELINE_ACCELERATION
            )
            .is_ok()
        );
        let err = validate_warm_cache_feedback(F::VALID).unwrap_err();
        assert!(err.contains("APPLICATION_PIPELINE_CACHE_HIT"), "{err}");
        assert!(validate_warm_cache_feedback(F::empty()).is_err());
        assert!(validate_warm_cache_feedback(F::APPLICATION_PIPELINE_CACHE_HIT).is_err());
    }

    #[test]
    fn empty_control_feedback_accepts_compile_required_or_implicit_driver_hit_only() {
        use vk::PipelineCreationFeedbackFlags as F;
        assert!(validate_empty_control_feedback(true, F::empty()).is_ok());
        assert!(validate_empty_control_feedback(true, F::VALID).is_ok());
        assert!(validate_empty_control_feedback(false, F::VALID).is_ok());
        let err = validate_empty_control_feedback(false, F::VALID | F::APPLICATION_PIPELINE_CACHE_HIT).unwrap_err();
        assert!(err.contains("claimed APPLICATION_PIPELINE_CACHE_HIT"), "{err}");
        assert!(validate_empty_control_feedback(true, F::VALID | F::APPLICATION_PIPELINE_CACHE_HIT).is_err());
        assert!(validate_empty_control_feedback(false, F::empty()).is_err());
    }

    #[test]
    fn ensure_private_dir_0700_creates_private_dir_and_rejects_symlink_and_0755() {
        let dir = TestDir::new("priv");
        ensure_private_dir_0700(&dir.0).unwrap();
        assert_eq!(std::fs::metadata(&dir.0).unwrap().permissions().mode() & 0o777, 0o700);
        ensure_private_dir_0700(&dir.0).unwrap();

        let link = TestDir::new("priv_link");
        std::os::unix::fs::symlink(&dir.0, &link.0).unwrap();
        let err = ensure_private_dir_0700(&link.0).unwrap_err();
        assert!(err.contains("symlink"), "{err}");

        let open = TestDir::new("priv_open");
        DirBuilder::new().mode(0o700).create(&open.0).unwrap();
        std::fs::set_permissions(&open.0, std::fs::Permissions::from_mode(0o755)).unwrap();
        let err = ensure_private_dir_0700(&open.0).unwrap_err();
        assert!(err.contains("group/other"), "{err}");

        let file = TestDir::new("priv_file");
        std::fs::write(&file.0, b"x").unwrap();
        assert!(ensure_private_dir_0700(&file.0).unwrap_err().contains("not a directory"));
    }

    #[test]
    fn write_atomic_0600_replaces_existing_file_without_leaving_temps() {
        let dir = TestDir::new("atomic");
        ensure_private_dir_0700(&dir.0).unwrap();
        let path = dir.0.join("blob.bin");
        write_atomic_0600(&path, b"first").unwrap();
        write_atomic_0600(&path, b"second").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"second");
        let names: Vec<_> = std::fs::read_dir(&dir.0).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(names, [std::ffi::OsString::from("blob.bin")]);
    }

    #[test]
    fn mask_d24_depth_words_clears_top_byte_of_every_word() {
        let mut bytes = vec![0xffu8; 12];
        bytes[4..8].copy_from_slice(&0x8012_3456u32.to_le_bytes());
        mask_d24_depth_words(&mut bytes);
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(words, [0x00ff_ffff, 0x0012_3456, 0x00ff_ffff]);
        let mut empty: [u8; 0] = [];
        mask_d24_depth_words(&mut empty);
    }

    #[test]
    #[should_panic(expected = "not whole 32-bit words")]
    fn mask_d24_depth_words_rejects_partial_words() {
        mask_d24_depth_words(&mut [0u8; 6]);
    }

    #[test]
    fn hash_canonical_outputs_is_deterministic_and_sensitive() {
        let base = hash_canonical_outputs(&[("a", b"0123"), ("b", b"xy")]);
        assert_eq!(base, hash_canonical_outputs(&[("a", b"0123"), ("b", b"xy")]));
        assert_eq!(base.0.len(), 64);
        assert_eq!(base.1, 6);
        let variants = [
            hash_canonical_outputs(&[("A", b"0123"), ("b", b"xy")]),
            hash_canonical_outputs(&[("a", b"0124"), ("b", b"xy")]),
            hash_canonical_outputs(&[("a", b"012"), ("b", b"3xy")]),
            hash_canonical_outputs(&[("a0", b"123"), ("b", b"xy")]),
            hash_canonical_outputs(&[("b", b"xy"), ("a", b"0123")]),
            hash_canonical_outputs(&[("a", b"0123")]),
            hash_canonical_outputs(&[("a", b"0123"), ("b", b"xy"), ("c", b"")]),
        ];
        for v in &variants {
            assert_ne!(v.0, base.0, "{v:?}");
        }
        let empty = hash_canonical_outputs(&[]);
        assert_eq!(empty.1, 0);
        assert_eq!(empty.0, blake3::hash(OUTPUT_HASH_DOMAIN).to_hex().to_string());
    }

    #[test]
    fn classify_gpu_matches_only_the_required_pair() {
        let nv = |name, min, max| classify_gpu(VENDOR_NVIDIA, name, vk::DriverId::NVIDIA_PROPRIETARY, min, max);
        assert_eq!(nv("NVIDIA GeForce RTX 4090", 32, 32), Some(GpuSlot::Rtx4090));
        assert_eq!(nv("NVIDIA GeForce RTX 4080", 32, 32), None);
        assert_eq!(nv("NVIDIA GeForce RTX 4090", 32, 64), None);
        let amd = |driver, min, max| classify_gpu(VENDOR_AMD, "AMD Radeon RX 6900 XT (RADV NAVI21)", driver, min, max);
        assert_eq!(amd(vk::DriverId::MESA_RADV, 32, 64), Some(GpuSlot::Radv));
        assert_eq!(amd(vk::DriverId::AMD_PROPRIETARY, 32, 64), None);
        assert_eq!(amd(vk::DriverId::MESA_RADV, 64, 64), None);
        assert!(is_software_rasterizer(vk::PhysicalDeviceType::CPU, "x"));
        assert!(is_software_rasterizer(vk::PhysicalDeviceType::DISCRETE_GPU, "llvmpipe (LLVM 19)"));
        assert!(!is_software_rasterizer(vk::PhysicalDeviceType::DISCRETE_GPU, "NVIDIA GeForce RTX 4090"));
        assert_eq!(GpuSlot::Radv.targets(), [TargetId::RadvW64, TargetId::RadvW32]);
        for t in super::super::types::REQUIRED_TARGETS {
            assert!(GpuSlot::of(t).targets().contains(&t));
        }
    }

    #[test]
    #[ignore = "needs the RTX 4090 + RADV host pair"]
    fn open_required_pair_serves_all_three_targets() {
        let host = ReplayHost::open_required_pair().expect("open RTX 4090 + RADV");
        let profiles = host.profiles();
        assert_eq!(profiles.keys().copied().collect::<Vec<_>>(), super::super::types::REQUIRED_TARGETS);
        assert_ne!(host.rtx4090.device_uuid, host.radv.device_uuid);
        for (t, p) in &profiles {
            assert_eq!(p.target, *t);
            assert_eq!(p.host_float, super::super::host_float::recorded_device_facts(*t).process_options(), "{t}: recorded float facts are stale");
            assert!(p.max_push_constants_size >= 128, "{t}");
            assert!(!p.format_support.is_empty(), "{t}");
            let d24 = p.format(vk::Format::D24_UNORM_S8_UINT).unwrap_or_default();
            assert_eq!(d24.depth_stencil_attachment, p.d24_s8_depth_attachment_supported, "{t}");
            assert!(p.format(vk::Format::D32_SFLOAT).is_some_and(|f| f.depth_stencil_attachment), "{t}");
            assert!(p.max_mesh_output_vertices > 0 && p.max_mesh_work_group_count[0] > 0, "{t}");
            eprintln!("{t}: {} subgroup {}..{} pinnable {:?} d24s8 att={}", p.device_name, p.min_subgroup_size, p.max_subgroup_size, p.pinnable_subgroup_stages, p.d24_s8_depth_attachment_supported);
        }
        let rtx = &profiles[&TargetId::Rtx4090W32];
        assert_eq!((rtx.vendor_id, rtx.min_subgroup_size, rtx.max_subgroup_size), (VENDOR_NVIDIA, 32, 32));
        let radv = &profiles[&TargetId::RadvW64];
        assert_eq!((radv.vendor_id, radv.min_subgroup_size, radv.max_subgroup_size), (VENDOR_AMD, 32, 64));
        assert_eq!(profiles[&TargetId::RadvW32].pipeline_cache_uuid, radv.pipeline_cache_uuid);
        host.device(TargetId::RadvW32).usable().unwrap();
        let _q = host.rtx4090.lock_queue();
        assert_eq!(host.rtx4090.conservative_raster_supported, rtx.conservative_raster_supported);
        assert_eq!(host.rtx4090.depth_bounds_supported, rtx.depth_bounds_supported);
        host.device(TargetId::Rtx4090W32)
            .with_persistent_cache(|c| assert_ne!(c, vk::PipelineCache::null()));
        assert_ne!(host.device(TargetId::Rtx4090W32).persistent_cache(), vk::PipelineCache::null());
    }

    #[test]
    fn pinnable_stages_follow_required_subgroup_size_stages() {
        assert_eq!(pinnable_stages_from(32, 32, vk::ShaderStageFlags::COMPUTE), SubgroupPinStages::ALL);
        let radv = vk::ShaderStageFlags::COMPUTE
            | vk::ShaderStageFlags::FRAGMENT
            | vk::ShaderStageFlags::MESH_EXT
            | vk::ShaderStageFlags::TASK_EXT;
        assert_eq!(pinnable_stages_from(32, 64, radv), SubgroupPinStages::RADV_DEFAULT);
        let s = pinnable_stages_from(32, 64, vk::ShaderStageFlags::VERTEX);
        assert_eq!(s, SubgroupPinStages(SubgroupPinStages::VS));
    }

    #[test]
    fn profile_formats_cover_depth_and_dxgi_color_formats() {
        let formats = profile_formats();
        for f in EXTRA_PROFILE_FORMATS {
            assert!(formats.contains(&f), "{f:?}");
        }
        for f in [vk::Format::R8G8B8A8_UNORM, vk::Format::R32G32B32A32_SFLOAT, vk::Format::BC7_UNORM_BLOCK, vk::Format::R32_UINT] {
            assert!(formats.contains(&f), "{f:?}");
        }
        assert!(!formats.contains(&vk::Format::UNDEFINED));
        let mut sorted = formats.clone();
        sorted.dedup();
        assert_eq!(sorted, formats);
        let props = vk::FormatProperties {
            linear_tiling_features: vk::FormatFeatureFlags::empty(),
            optimal_tiling_features: vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT,
            buffer_features: vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER,
        };
        let s = format_usage_support(&props);
        assert!(s.sampled && s.depth_stencil_attachment && s.storage_texel);
        assert!(!s.storage && !s.color_attachment && !s.uniform_texel && !s.transfer_src);
    }

    #[test]
    fn pipeline_robustness_ssbo2_gates_and_device_wide_masking_policy() {
        let base = PipelineRobustnessSsbo2Facts {
            env_on: true,
            pipeline_robustness_enabled: true,
            has_robustness2_ext: true,
            robust_buffer_access2_supported: true,
            null_descriptor_enabled: true,
            robust_storage_buffer_access_size_alignment: 4,
            robust_buffer_access_update_after_bind: true,
            storage_buffer_uab_enabled: true,
            storage_texel_buffer_uab_enabled: true,
            desc_buffer_props: None,
        };
        assert_eq!(admit_pipeline_robustness_ssbo2(&base), Ok(()));
        for align in [1, 2, 4] {
            assert_eq!(
                admit_pipeline_robustness_ssbo2(&PipelineRobustnessSsbo2Facts {
                    robust_storage_buffer_access_size_alignment: align,
                    ..base
                }),
                Ok(())
            );
        }
        for (bad, want) in [
            (PipelineRobustnessSsbo2Facts { env_on: false, ..base }, "VSV_VK_ROBUST_SSBO_LOADS=0"),
            (PipelineRobustnessSsbo2Facts { pipeline_robustness_enabled: false, ..base }, "pipelineRobustness"),
            (PipelineRobustnessSsbo2Facts { has_robustness2_ext: false, ..base }, "robustBufferAccess2"),
            (PipelineRobustnessSsbo2Facts { robust_buffer_access2_supported: false, ..base }, "robustBufferAccess2"),
            (PipelineRobustnessSsbo2Facts { null_descriptor_enabled: false, ..base }, "nullDescriptor"),
            (PipelineRobustnessSsbo2Facts { robust_storage_buffer_access_size_alignment: 0, ..base }, "1..=4"),
            (PipelineRobustnessSsbo2Facts { robust_storage_buffer_access_size_alignment: 16, ..base }, "1..=4"),
            (PipelineRobustnessSsbo2Facts { robust_buffer_access_update_after_bind: false, ..base }, "VUID-10636"),
        ] {
            let err = admit_pipeline_robustness_ssbo2(&bad).unwrap_err();
            assert!(err.contains(want), "got {err:?} want {want:?}");
        }
        assert_eq!(
            admit_pipeline_robustness_ssbo2(&PipelineRobustnessSsbo2Facts {
                robust_buffer_access_update_after_bind: false,
                storage_buffer_uab_enabled: false,
                storage_texel_buffer_uab_enabled: false,
                ..base
            }),
            Ok(())
        );
        let mismatch = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default()
            .storage_buffer_descriptor_size(16)
            .robust_storage_buffer_descriptor_size(32)
            .storage_texel_buffer_descriptor_size(16)
            .robust_storage_texel_buffer_descriptor_size(16);
        assert!(admit_pipeline_robustness_ssbo2(&PipelineRobustnessSsbo2Facts {
            desc_buffer_props: Some(&mismatch),
            ..base
        })
        .is_err());
        assert_eq!(replay_device_robust_buffer(true, false), (false, false));
        assert_eq!(replay_device_robust_buffer(true, true), (true, true));
        assert_eq!(replay_device_robust_buffer(false, false), (true, true));
        assert_eq!(replay_cache_tag(true, false), "veprof_replay_prba2_ssbo");
        assert_eq!(replay_cache_tag(true, true), "veprof_replay_prba2_ssbo_rba");
        assert_eq!(replay_cache_tag(false, true), REPLAY_CACHE_TAG);
        assert!(parse_robust_ssbo_loads_env(None));
        assert!(parse_robust_ssbo_loads_env(Some("1")));
        assert!(!parse_robust_ssbo_loads_env(Some("0")));
        assert!(!parse_robust_ssbo_loads_env(Some("off")));
        assert!(!parse_robust_access_env(None));
        assert!(parse_robust_access_env(Some("1")));
    }
}

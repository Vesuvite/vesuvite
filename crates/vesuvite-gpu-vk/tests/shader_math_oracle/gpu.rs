//! Opens every hardware Vulkan GPU on the host with raw `ash` and runs translated compute kernels on each.

// Each test program uses its part of the host.
#[allow(dead_code)]
#[path = "../support/records_host/mod.rs"]
pub mod records_host;

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;
use vesuvite_gpu_abi::push_plan::{PUSH_WORDS, Side, StagePlan};
use vesuvite_gpu_abi::view_record::LOOP_REPORT_SLOT;
use vesuvite_gpu_abi::{ShaderBytecode, ShaderStage, ShaderTarget};
use vesuvite_gpu_vk::device::{StageSubgroupPlan, SubgroupSizeControlCaps};

use records_host::bound::{Bound, unsigned_twin};
use records_host::form::{No, NoForm, Place, RecordsForm, Title, View, check_reads, fill};
use records_host::memory::{Card, Ground, Laid, OPEN_END_BYTES};

pub(super) const FENCE_TIMEOUT_NS: u64 = 10_000_000_000;
pub(super) const PUSH_BYTES: u32 = 128;
/// The push range of a pipeline whose shaders are for the records interface.
pub(super) const RECORDS_PUSH_BYTES: u32 = 4 * PUSH_WORDS as u32;
const PC_ROOT_BDA: usize = 8;
const PC_USER_DATA: usize = 16;
const GLOBALS_BYTES: u64 = 128;
const GLOBAL_ZERO_VA: usize = 112;
const GLOBAL_SINK_VA: usize = 120;
pub(super) const ROOT_DESCS: usize = 96;
const SCRATCH_BYTES: u64 = 64 << 10;

pub const VENDOR_NVIDIA: u32 = 0x10de;
pub const VENDOR_AMD: u32 = 0x1002;

pub const CAP_COMPUTE_DERIVATIVE_QUADS: u32 = 5288;
pub const CAP_COMPUTE_DERIVATIVE_LINEAR: u32 = 5350;
pub const OP_EXTENSION: u32 = 10;
const OP_CAPABILITY: u32 = 17;
const KHR_COMPUTE_SHADER_DERIVATIVES_NAME: &std::ffi::CStr = c"VK_KHR_compute_shader_derivatives";
pub const SPV_KHR_COMPUTE_SHADER_DERIVATIVES: &str = "SPV_KHR_compute_shader_derivatives";
pub const SPV_NV_COMPUTE_SHADER_DERIVATIVES: &str = "SPV_NV_compute_shader_derivatives";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputeDerivativeCaps {
    pub quads: bool,
    pub linear: bool,
    pub ext_khr: bool,
    pub ext_nv: bool,
}

impl ComputeDerivativeCaps {
    pub fn any(self) -> bool {
        self.quads || self.linear || self.ext_khr || self.ext_nv
    }
}

fn spirv_literal_str(words: &[u32]) -> Result<String, String> {
    if words.is_empty() {
        return Err("malformed SPIR-V literal string (empty)".into());
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let Some(nul) = bytes.iter().position(|&b| b == 0) else {
        return Err("malformed SPIR-V literal string (missing NUL terminator)".into());
    };
    if nul / 4 + 1 != words.len() || bytes[nul..].iter().any(|&b| b != 0) {
        return Err("malformed SPIR-V literal string (invalid padding)".into());
    }
    std::str::from_utf8(&bytes[..nul])
        .map(str::to_owned)
        .map_err(|e| format!("malformed SPIR-V literal string (UTF-8): {e}"))
}

pub fn spirv_compute_derivatives(words: &[u32]) -> Result<ComputeDerivativeCaps, String> {
    if words.len() < 5 {
        return Err(format!("truncated SPIR-V header ({} words)", words.len()));
    }
    let mut caps = ComputeDerivativeCaps::default();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            return Err(format!("malformed SPIR-V instruction at word {i} (word count {wc})"));
        }
        let op = words[i] & 0xffff;
        if op == OP_CAPABILITY {
            if wc < 2 {
                return Err(format!("malformed SPIR-V OpCapability at word {i} (word count {wc})"));
            }
            match words[i + 1] {
                CAP_COMPUTE_DERIVATIVE_QUADS => caps.quads = true,
                CAP_COMPUTE_DERIVATIVE_LINEAR => caps.linear = true,
                _ => {}
            }
        } else if op == OP_EXTENSION {
            let name = spirv_literal_str(&words[i + 1..i + wc]).map_err(|e| format!("at word {i}: {e}"))?;
            match name.as_str() {
                SPV_KHR_COMPUTE_SHADER_DERIVATIVES => caps.ext_khr = true,
                SPV_NV_COMPUTE_SHADER_DERIVATIVES => caps.ext_nv = true,
                _ => {}
            }
        }
        i += wc;
    }
    Ok(caps)
}

#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub name: String,
    pub vendor: u32,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub required_subgroup_size_stages: vk::ShaderStageFlags,
    pub has_maximal_reconvergence: bool,
    pub has_quad_control: bool,
    pub has_graphics: bool,
    pub has_mesh_shader: bool,
    pub has_ray_query: bool,
    pub has_khr_compute_derivatives: bool,
    pub has_nv_compute_derivatives: bool,
    pub has_compute_derivative_quads: bool,
    pub has_compute_derivative_linear: bool,
    pub zero_init_workgroup_memory: bool,
    /// `maxComputeSharedMemorySize`; 0 where it was not asked for, which counts as Vulkan's own least.
    pub max_compute_shared_bytes: u32,
    pub float_facts: DeviceFloatFacts,
}

impl GpuInfo {
    /// What a module for this card's records is translated with.
    pub fn k_high(&self) -> u32 {
        records_host::memory::k_high_of(self.vendor)
    }

    pub fn spirv_caps(&self) -> SpirvExtCaps {
        let pin = vesuvite_gpu_vk::device::SubgroupSizeControlCaps {
            subgroup_size_control: !self.required_subgroup_size_stages.is_empty(),
            min_subgroup_size: self.min_subgroup_size,
            max_subgroup_size: self.max_subgroup_size,
            required_subgroup_size_stages: self.required_subgroup_size_stages,
            ..Default::default()
        };
        SpirvExtCaps {
            maximal_reconvergence: self.has_maximal_reconvergence,
            quad_control: self.has_quad_control,
            native_half: self.float_facts.native_half,
            ftz32: self.float_facts.ftz32,
            preserve32: self.float_facts.preserve32,
            compute_derivative_group_linear: self.has_khr_compute_derivatives && self.has_compute_derivative_linear,
            zero_init_workgroup_memory: self.zero_init_workgroup_memory,
            host_wave: vesuvite_shader::v2::ir::Width::from_lanes(self.host_wave()),
            pin32_stages: pin.pin_stage_mask(32),
            pin64_stages: pin.pin_stage_mask(64),
            k_high: self.k_high(),
            shared_bytes: self.max_compute_shared_bytes,
            ..Default::default()
        }
    }

    #[allow(dead_code)]
    pub fn spirv_options_for(
        &self,
        wave: u32,
        float_contract: vesuvite_shader::FloatContract,
        heap_image_dims: bool,
    ) -> vesuvite_shader::emit_spirv::SpirvOptions {
        let pin = vesuvite_gpu_vk::device::SubgroupSizeControlCaps {
            subgroup_size_control: !self.required_subgroup_size_stages.is_empty(),
            min_subgroup_size: self.min_subgroup_size,
            max_subgroup_size: self.max_subgroup_size,
            required_subgroup_size_stages: self.required_subgroup_size_stages,
            ..Default::default()
        };
        let pin64 = if wave == 64 { pin.pin_stage_mask(64) } else { 0 };
        vesuvite_shader::emit_spirv::SpirvOptions {
            maximal_reconvergence: self.has_maximal_reconvergence,
            quad_control: self.has_maximal_reconvergence && self.has_quad_control,
            native_half: self.float_facts.native_half,
            ftz32: self.float_facts.ftz32,
            preserve32: self.float_facts.preserve32,
            compute_derivative_group_quads: self.has_khr_compute_derivatives && self.has_compute_derivative_quads,
            compute_derivative_group_linear: self.has_khr_compute_derivatives && self.has_compute_derivative_linear,
            zero_init_workgroup_memory: self.zero_init_workgroup_memory,
            heap_image_dims,
            host_wave: vesuvite_shader::v2::ir::Width::from_lanes(wave),
            pin32_stages: Some(vesuvite_shader::emit_spirv::SubgroupPinStages(pin.pin_stage_mask(32))),
            pin64_stages: Some(vesuvite_shader::emit_spirv::SubgroupPinStages(pin64)),
            float_contract,
            compiler: selected_compiler(),
            interface: self.spirv_caps().interface(),
            ..Default::default()
        }
    }

    pub fn label(&self) -> String {
        format!("{} [{:#06x}, wave{}]", self.name, self.vendor, self.host_wave())
    }

    pub fn host_wave(&self) -> u32 {
        self.max_subgroup_size.max(self.subgroup_size)
    }

    pub fn check_compute_derivatives(&self, need: ComputeDerivativeCaps) -> Result<(), String> {
        let mut missing = Vec::new();
        if need.ext_khr && !self.has_khr_compute_derivatives {
            missing.push("VK_KHR_compute_shader_derivatives (SPV_KHR_compute_shader_derivatives)");
        }
        if need.ext_nv && !self.has_nv_compute_derivatives {
            missing.push("VK_NV_compute_shader_derivatives (SPV_NV_compute_shader_derivatives)");
        }
        let has_any_ext = self.has_khr_compute_derivatives || self.has_nv_compute_derivatives;
        if need.quads && !(self.has_compute_derivative_quads && has_any_ext) {
            missing.push("ComputeDerivativeGroupQuadsKHR (5288)");
        }
        if need.linear && !(self.has_compute_derivative_linear && has_any_ext) {
            missing.push("ComputeDerivativeGroupLinearKHR (5350)");
        }
        if missing.is_empty() {
            Ok(())
        } else {
            Err(format!("{} lacks {} [F117: compute shader derivatives requirement unsatisfied]", self.label(), missing.join(" + ")))
        }
    }
}

pub(super) struct Buffer {
    pub(super) buffer: vk::Buffer,
    pub(super) memory: vk::DeviceMemory,
    pub(super) ptr: *mut u8,
    pub(super) va: u64,
    pub(super) bytes: u64,
}

pub(super) struct BdaSetup {
    pub(super) data: Buffer,
    pub(super) globals_va: u64,
    pub(super) root_va: u64,
}

impl Buffer {
    fn destroy(self, d: &ash::Device) {
        unsafe {
            d.destroy_buffer(self.buffer, None);
            d.free_memory(self.memory, None);
        }
    }
}

pub(super) struct RtImage {
    pub img: vk::Image,
    pub mem: vk::DeviceMemory,
    pub view: vk::ImageView,
}

impl RtImage {
    fn destroy(self, d: &ash::Device) {
        unsafe {
            d.destroy_image_view(self.view, None);
            d.destroy_image(self.img, None);
            d.free_memory(self.mem, None);
        }
    }
}

#[derive(Default)]
pub(super) struct PendingSubmission {
    pub(super) fence: Option<vk::Fence>,
    pub(super) cmd: Option<vk::CommandBuffer>,
    pub(super) pipeline: Option<vk::Pipeline>,
    pub(super) buffers: Vec<Buffer>,
    pub(super) rt_image: Option<RtImage>,
    rt_scene: Option<RtScene>,
    pipeline_layout: Option<vk::PipelineLayout>,
    set_layouts: Vec<vk::DescriptorSetLayout>,
    desc_pool: Option<vk::DescriptorPool>,
    samplers: Vec<vk::Sampler>,
    buffer_views: Vec<vk::BufferView>,
    images: Vec<RtImage>,
}

impl PendingSubmission {
    fn destroy(self, d: &ash::Device, pool: vk::CommandPool, ext_as: Option<&ash::khr::acceleration_structure::Device>) {
        unsafe {
            if let Some(f) = self.fence {
                d.destroy_fence(f, None);
            }
            if let Some(c) = self.cmd {
                d.free_command_buffers(pool, &[c]);
            }
            if let Some(p) = self.pipeline {
                d.destroy_pipeline(p, None);
            }
            if let Some(l) = self.pipeline_layout {
                d.destroy_pipeline_layout(l, None);
            }
            if let Some(p) = self.desc_pool {
                d.destroy_descriptor_pool(p, None);
            }
            for l in self.set_layouts {
                d.destroy_descriptor_set_layout(l, None);
            }
            for s in self.samplers {
                d.destroy_sampler(s, None);
            }
            for v in self.buffer_views {
                d.destroy_buffer_view(v, None);
            }
        }
        for i in self.images {
            i.destroy(d);
        }
        if let Some(rt) = self.rt_image {
            rt.destroy(d);
        }
        if let (Some(scene), Some(ext)) = (self.rt_scene, ext_as) {
            scene.destroy(d, ext);
        }
        for b in self.buffers {
            b.destroy(d);
        }
    }
}

struct RtScene {
    blas: vk::AccelerationStructureKHR,
    tlas: vk::AccelerationStructureKHR,
    buffers: Vec<Buffer>,
}

impl RtScene {
    fn destroy(self, d: &ash::Device, ext: &ash::khr::acceleration_structure::Device) {
        unsafe {
            ext.destroy_acceleration_structure(self.tlas, None);
            ext.destroy_acceleration_structure(self.blas, None);
        }
        for b in self.buffers {
            b.destroy(d);
        }
    }
}

pub const VK_PIPELINE_CACHE_HEADER_V1_LEN: usize = 32;
const PERIODIC_CACHE_FLUSH_PIPELINES: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelineCacheKey {
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub pipeline_cache_uuid: [u8; 16],
}

impl PipelineCacheKey {
    pub fn from_props(props: &vk::PhysicalDeviceProperties) -> Self {
        Self {
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            driver_version: props.driver_version,
            pipeline_cache_uuid: props.pipeline_cache_uuid,
        }
    }

    pub fn filename(&self, tag: &str) -> String {
        let mut uuid_hex = String::with_capacity(32);
        for b in self.pipeline_cache_uuid {
            use std::fmt::Write as _;
            let _ = write!(uuid_hex, "{b:02x}");
        }
        let clean_tag = sanitize_cache_tag(tag);
        format!("vkpc_{:04x}_{:04x}_{:08x}_{uuid_hex}_{clean_tag}.bin", self.vendor_id, self.device_id, self.driver_version)
    }
}

pub(crate) fn strip_cargo_hash(stem: &str) -> &str {
    if let Some((prefix, suffix)) = stem.rsplit_once('-')
        && !prefix.is_empty()
        && suffix.len() == 16
        && suffix.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return prefix;
    }
    stem
}

fn sanitize_cache_tag(tag: &str) -> String {
    let clean: String = tag.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect();
    if clean.is_empty() { "harness".into() } else { clean }
}

pub fn current_binary_tag() -> String {
    let stem = std::env::current_exe()
        .ok()
        .and_then(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()));
    match stem.as_deref() {
        Some(s) => sanitize_cache_tag(strip_cargo_hash(s)),
        None => "harness".into(),
    }
}

/// The environment that picks the oracle pipeline-cache directory; an empty value counts as unset.
#[derive(Clone, Debug, Default)]
pub(crate) struct CacheDirEnv {
    pub(crate) oracle_dir: Option<OsString>,
    pub(crate) xdg_cache_home: Option<OsString>,
    pub(crate) home: Option<OsString>,
    pub(crate) cargo_target_dir: Option<OsString>,
}

impl CacheDirEnv {
    fn from_process() -> Self {
        let var = std::env::var_os;
        Self { oracle_dir: var("VSV_ORACLE_VK_CACHE_DIR"), xdg_cache_home: var("XDG_CACHE_HOME"), home: var("HOME"), cargo_target_dir: var("CARGO_TARGET_DIR") }
    }
}

/// `VSV_ORACLE_VK_CACHE_DIR`, else the per-user cache dir that survives worktree and target-dir changes, else the target dir.
pub(crate) fn pipeline_cache_dir_from(env: &CacheDirEnv, default_target_dir: &Path) -> PathBuf {
    let set = |v: &Option<OsString>| v.as_ref().filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(dir) = set(&env.oracle_dir) {
        return dir;
    }
    if let Some(xdg) = set(&env.xdg_cache_home) {
        return xdg.join("vesuvite/oracle-vk-cache");
    }
    if let Some(home) = set(&env.home) {
        return home.join(".cache/vesuvite/oracle-vk-cache");
    }
    set(&env.cargo_target_dir).unwrap_or_else(|| default_target_dir.to_path_buf()).join("test-vk-cache")
}

pub(crate) fn default_target_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target")
}

pub fn pipeline_cache_dir() -> PathBuf {
    pipeline_cache_dir_from(&CacheDirEnv::from_process(), &default_target_dir())
}

pub fn validate_pipeline_cache_header(bytes: &[u8], expected: &PipelineCacheKey) -> bool {
    if bytes.len() < VK_PIPELINE_CACHE_HEADER_V1_LEN {
        return false;
    }
    let header_size = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let header_version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let vendor_id = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let device_id = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let uuid: [u8; 16] = bytes[16..32].try_into().unwrap();
    header_size == VK_PIPELINE_CACHE_HEADER_V1_LEN as u32
        && header_version == vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32
        && vendor_id == expected.vendor_id
        && device_id == expected.device_id
        && uuid == expected.pipeline_cache_uuid
}

fn ensure_private_cache_dir(dir: &Path) -> std::io::Result<()> {
    match std::fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "pipeline cache dir must not be a symlink",
                ));
            }
            if !meta.is_dir() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "pipeline cache dir is not a directory",
                ));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if meta.permissions().mode() & 0o077 != 0 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "pipeline cache dir must not grant group or other permissions",
                    ));
                }
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if let Some(parent) = dir.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(dir) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(err) => return Err(err),
            }
            let meta = std::fs::symlink_metadata(dir)?;
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "pipeline cache dir is not a private directory",
                ));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if meta.permissions().mode() & 0o077 != 0 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "pipeline cache dir must not grant group or other permissions",
                    ));
                }
            }
            Ok(())
        }
        Err(e) => Err(e),
    }
}

pub(crate) fn read_private_cache_file(path: &Path) -> Option<Vec<u8>> {
    let dir = path.parent()?;
    if let Err(err) = ensure_private_cache_dir(dir) {
        eprintln!("vk_pipeline_cache: skipping cache read in {}: {err}", dir.display());
        return None;
    }
    let meta = std::fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        eprintln!("vk_pipeline_cache: ignoring non-regular cache file {}", path.display());
        return None;
    }
    std::fs::read(path).ok()
}

pub(crate) fn atomic_write_file(path: &Path, data: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent() {
        ensure_private_cache_dir(parent)?;
    }
    let pid = std::process::id();
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("vkpc.bin");
    let mut attempts = 0u32;
    let (tmp, mut file) = loop {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = path.with_file_name(format!(".{file_name}.tmp.{pid}.{seq}"));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(f) => break (candidate, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempts < 64 => {
                attempts += 1;
                continue;
            }
            Err(e) => return Err(e),
        }
    };
    if let Err(e) = file.write_all(data) {
        drop(file);
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    drop(file);
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

pub struct PersistentPipelineCache {
    handle: vk::PipelineCache,
    key: PipelineCacheKey,
    path: PathBuf,
    dirty: AtomicBool,
    created_since_flush: AtomicUsize,
}

impl PersistentPipelineCache {
    pub fn open(device: &ash::Device, key: PipelineCacheKey, tag: &str) -> Self {
        let path = pipeline_cache_dir().join(key.filename(tag));
        let initial = read_private_cache_file(&path).filter(|b| validate_pipeline_cache_header(b, &key));
        let handle = initial
            .as_deref()
            .and_then(|data| unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(data), None).ok() })
            .or_else(|| unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None).ok() })
            .unwrap_or(vk::PipelineCache::null());
        Self { handle, key, path, dirty: AtomicBool::new(false), created_since_flush: AtomicUsize::new(0) }
    }

    pub fn for_create(&self) -> vk::PipelineCache {
        if self.handle != vk::PipelineCache::null() {
            self.dirty.store(true, Ordering::Release);
            self.created_since_flush.fetch_add(1, Ordering::Relaxed);
        }
        self.handle
    }

    pub fn flush(&self, device: &ash::Device) {
        if self.handle == vk::PipelineCache::null() || !self.dirty.swap(false, Ordering::AcqRel) {
            return;
        }
        self.created_since_flush.store(0, Ordering::Relaxed);
        let data = match unsafe { device.get_pipeline_cache_data(self.handle) } {
            Ok(data) => data,
            Err(err) => {
                eprintln!("vk_pipeline_cache: get_pipeline_cache_data failed for {}: {err}", self.path.display());
                self.dirty.store(true, Ordering::Release);
                return;
            }
        };
        if !validate_pipeline_cache_header(&data, &self.key) {
            eprintln!("vk_pipeline_cache: driver returned invalid v1 header ({} bytes) for {}", data.len(), self.path.display());
            return;
        }
        if let Err(err) = atomic_write_file(&self.path, &data) {
            eprintln!("vk_pipeline_cache: failed to persist {}: {err}", self.path.display());
            self.dirty.store(true, Ordering::Release);
        }
    }

    pub fn maybe_flush_periodic(&self, device: &ash::Device) {
        if self.created_since_flush.load(Ordering::Relaxed) >= PERIODIC_CACHE_FLUSH_PIPELINES {
            self.flush(device);
        }
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        if self.handle != vk::PipelineCache::null() {
            unsafe { device.destroy_pipeline_cache(self.handle, None) };
            self.handle = vk::PipelineCache::null();
        }
    }
}

pub fn cpu_worker_count(len: usize) -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 24).min(len.max(1))
}

pub fn parallel_map<T: Sync, U: Send>(items: &[T], f: impl Fn(usize, &T) -> U + Sync) -> Vec<U> {
    if items.is_empty() {
        return Vec::new();
    }
    let workers = cpu_worker_count(items.len());
    if workers <= 1 {
        return items.iter().enumerate().map(|(i, item)| f(i, item)).collect();
    }
    let next = AtomicUsize::new(0);
    let mut results: Vec<(usize, U)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                let f = &f;
                let next = &next;
                scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(idx) else { break };
                        local.push((idx, f(idx, item)));
                    }
                    local
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("CPU prep worker panicked")).collect()
    });
    results.sort_by_key(|(idx, _)| *idx);
    results.into_iter().map(|(_, u)| u).collect()
}

/// Runs `a` and `b` on two scoped threads and returns both results, so independent GPUs execute side by side.
pub fn on_both<A: Send, B: Send>(a: impl FnOnce() -> A + Send, b: impl FnOnce() -> B + Send) -> (A, B) {
    std::thread::scope(|scope| {
        let hb = scope.spawn(b);
        let ra = a();
        (ra, hb.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
    })
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct DeviceCaps {
    pub info: GpuInfo,
    pub caps: SubgroupSizeControlCaps,
    pub compute: vesuvite_shader::v2::contracts::ComputeLimits,
}

#[allow(dead_code)]
impl DeviceCaps {
    pub fn spirv_options_for(
        &self,
        wave: u32,
        float_contract: vesuvite_shader::FloatContract,
        heap_image_dims: bool,
    ) -> vesuvite_shader::emit_spirv::SpirvOptions {
        let mut opts = self.info.spirv_options_for(wave, float_contract, heap_image_dims);
        opts.compute = self.compute;
        opts
    }

    pub fn enforce_subgroup_pin(
        &self,
        target_wave: u32,
        spirv: &[u8],
        emitted: Option<u32>,
        guest_wave64: bool,
    ) -> Option<u32> {
        enforce_subgroup_pin(&self.caps, target_wave, spirv, emitted, guest_wave64)
    }
}

#[allow(dead_code)]
pub fn enforce_subgroup_pin(
    caps: &SubgroupSizeControlCaps,
    target_wave: u32,
    spirv: &[u8],
    emitted: Option<u32>,
    guest_wave64: bool,
) -> Option<u32> {
    let want = match target_wave {
        64 => {
            if !guest_wave64 && emitted == Some(32) {
                Some(32)
            } else {
                Some(64)
            }
        }
        32 => Some(32),
        _ => emitted,
    };
    let Some(size) = want else {
        return emitted;
    };
    if subgroup_plan_for(caps, spirv, Some(size)).required_subgroup_size == Some(size) {
        Some(size)
    } else {
        emitted
    }
}

pub struct Gpu {
    pub info: GpuInfo,
    pub(super) caps: SubgroupSizeControlCaps,
    pub compute_limits: vesuvite_shader::v2::contracts::ComputeLimits,
    pub(super) device: ash::Device,
    pub(super) queue: vk::Queue,
    pub(super) pool: vk::CommandPool,
    pub(super) layout: vk::PipelineLayout,
    pipeline_cache: Arc<PersistentPipelineCache>,
    pub(super) mem_props: vk::PhysicalDeviceMemoryProperties,
    pub(super) ext_mesh_shader: Option<ash::ext::mesh_shader::Device>,
    ext_accel_struct: Option<ash::khr::acceleration_structure::Device>,
    as_scratch_align: u64,
    rt_scene: Option<RtScene>,
    instance: ash::Instance,
    pd: vk::PhysicalDevice,
    null_descriptor: bool,
    robust: bool,
    scratch: Vec<Buffer>,
    /// The memory of records, or why this device has none.
    ground: Mutex<Result<Ground, String>>,
    /// The layout of a pipeline without descriptors, for the records interface.
    pub(super) records_layout: vk::PipelineLayout,
    in_flight: Vec<PendingSubmission>,
    poisoned: bool,
}

unsafe impl Send for Gpu {}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.reap_in_flight();
        if !self.poisoned {
            self.pipeline_cache.flush(&self.device);
        }
        let d = &self.device;
        let idle_ok = if self.in_flight.is_empty() {
            true
        } else {
            matches!(unsafe { d.device_wait_idle() }, Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST))
        };
        if !idle_ok {
            return;
        }
        for p in std::mem::take(&mut self.in_flight) {
            p.destroy(d, self.pool, self.ext_accel_struct.as_ref());
        }
        if let (Some(scene), Some(ext)) = (self.rt_scene.take(), self.ext_accel_struct.as_ref()) {
            scene.destroy(d, ext);
        }
        for b in std::mem::take(&mut self.scratch) {
            b.destroy(d);
        }
        if let Ok(ground) = self.ground.get_mut().unwrap_or_else(|e| e.into_inner()) {
            ground.destroy(d);
        }
        // `PipelineFactory` clones borrow the `Host`, so none outlives this `Gpu`.
        if let Some(cache) = Arc::get_mut(&mut self.pipeline_cache) {
            cache.destroy(d);
        }
        unsafe {
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_pipeline_layout(self.records_layout, None);
            d.destroy_command_pool(self.pool, None);
            d.destroy_device(None);
        }
    }
}

pub struct Host {
    pub gpus: Vec<Mutex<Gpu>>,
    pub skipped: Vec<String>,
    _instance: ash::Instance,
    _entry: ash::Entry,
}

pub struct PipelineCacheFlushGuard<'a>(&'a Host);

impl Drop for PipelineCacheFlushGuard<'_> {
    fn drop(&mut self) {
        self.0.flush_pipeline_cache();
    }
}

impl Host {
    pub fn spirv_caps(&self) -> SpirvExtCaps {
        SpirvExtCaps::common(self.gpus.iter().map(|g| g.lock().unwrap_or_else(|e| e.into_inner()).spirv_caps()))
    }

    pub fn reap_in_flight(&self) -> usize {
        self.gpus.iter().map(|g| g.lock().unwrap_or_else(|e| e.into_inner()).reap_in_flight()).sum()
    }

    pub fn flush_pipeline_cache(&self) {
        for g in &self.gpus {
            g.lock().unwrap_or_else(|e| e.into_inner()).flush_pipeline_cache();
        }
    }

    pub fn flush_guard(&self) -> PipelineCacheFlushGuard<'_> {
        PipelineCacheFlushGuard(self)
    }

    /// A lock-free pipeline builder for GPU `index`, or `None` when it is absent or poisoned; the GPU lock is held only to clone it.
    pub fn pipeline_factory(&self, index: usize) -> Option<PipelineFactory<'_>> {
        let g = self.gpus.get(index)?.lock().unwrap_or_else(|e| e.into_inner());
        (!g.poisoned).then(|| PipelineFactory {
            device: g.device.clone(),
            cache: Arc::clone(&g.pipeline_cache),
            caps: g.caps,
            info: g.info.clone(),
            robust: g.robust,
            _host: std::marker::PhantomData,
        })
    }
}

/// Creates pipelines through a GPU's `VkDevice` and shared `VkPipelineCache` (both internally synchronized for creation) without its queue lock.
pub struct PipelineFactory<'h> {
    device: ash::Device,
    cache: Arc<PersistentPipelineCache>,
    caps: SubgroupSizeControlCaps,
    info: GpuInfo,
    robust: bool,
    _host: std::marker::PhantomData<&'h Host>,
}

impl PipelineFactory<'_> {
    #[allow(dead_code)]
    pub fn k_high(&self) -> u32 {
        self.info.k_high()
    }

    /// Compiles `job`'s compute pipeline into the shared cache and destroys it, so the locked `run_corpus` of the same job is a cache hit.
    pub fn prewarm_corpus(&self, job: &CorpusJob<'_>) -> Result<(), String> {
        corpus_preflight(&self.info, self.robust, job)?;
        let plan = corpus_plan(&self.caps, &self.info, job)?;
        let mut owned = PendingSubmission::default();
        let made = create_corpus_pipeline(&self.device, &self.cache, &self.info, job, &plan, &mut owned);
        owned.destroy(&self.device, vk::CommandPool::null(), None);
        made.map(drop)
    }
}

/// The one compute-pipeline builder behind both the locked `run_corpus` and the lock-free prewarm, so both hash to the same cache entry.
fn create_corpus_pipeline(d: &ash::Device, cache: &PersistentPipelineCache, info: &GpuInfo, job: &CorpusJob<'_>, plan: &StageSubgroupPlan, owned: &mut PendingSubmission) -> Result<[vk::DescriptorSetLayout; 2], String> {
    let set0: Vec<_> = job
        .set0
        .iter()
        .map(|b| vk::DescriptorSetLayoutBinding::default().binding(b.binding).descriptor_type(b.ty).descriptor_count(b.slots.len() as u32).stage_flags(vk::ShaderStageFlags::COMPUTE))
        .collect();
    let set1: Vec<_> = (0..job.samplers.len() as u32)
        .map(|i| vk::DescriptorSetLayoutBinding::default().binding(i).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
        .collect();
    let mut layouts = [vk::DescriptorSetLayout::null(); 2];
    for (i, bindings) in [&set0, &set1].into_iter().enumerate() {
        let l = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings), None) }.map_err(|e| format!("set {i} layout: {e:?}"))?;
        owned.set_layouts.push(l);
        layouts[i] = l;
    }
    let push_bytes = if job.records.is_some() { RECORDS_PUSH_BYTES } else { PUSH_BYTES };
    let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).offset(0).size(push_bytes)];
    let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&push), None) }.map_err(|e| format!("pipeline layout: {e:?}"))?;
    owned.pipeline_layout = Some(layout);
    let words = spirv_bytes_to_words(job.spirv)?;
    let deriv = spirv_compute_derivatives(&words)?;
    info.check_compute_derivatives(deriv)?;
    let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }.map_err(|e| format!("shader module: {e:?}"))?;
    let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
    let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    if plan.require_full_subgroups {
        stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
    }
    if let Some(size) = plan.required_subgroup_size {
        req = req.required_subgroup_size(size);
        stage = stage.push_next(&mut req);
    }
    let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
    let pipeline = unsafe { d.create_compute_pipelines(cache.for_create(), &info, None) };
    unsafe { d.destroy_shader_module(module, None) };
    owned.pipeline = Some(pipeline.map_err(|(_, e)| format!("create compute pipeline: {e:?}"))?[0]);
    Ok(layouts)
}

/// The device checks every corpus dispatch passes before any Vulkan object is made.
fn corpus_preflight(info: &GpuInfo, robust: bool, job: &CorpusJob<'_>) -> Result<(), String> {
    if !robust {
        return Err(format!("{} lacks robustBufferAccess + robustBufferAccess2 + robustImageAccess2, which bound every set-0 view to its own arena region", info.label()));
    }
    let words = spirv_bytes_to_words(job.spirv)?;
    info.check_compute_derivatives(spirv_compute_derivatives(&words)?)?;
    if let Some(form) = &job.records {
        check_reads("the job's module", &words, Some(Side::Compute), form).map_err(|e| e.to_string())?;
    }
    if job.set0.iter().any(|b| b.ty == vk::DescriptorType::ACCELERATION_STRUCTURE_KHR) && !info.has_ray_query {
        return Err(format!("{} lacks VK_KHR_acceleration_structure + VK_KHR_ray_query", info.label()));
    }
    Ok(())
}

fn subgroup_plan_for(caps: &SubgroupSizeControlCaps, spirv: &[u8], required: Option<u32>) -> StageSubgroupPlan {
    let bc = ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Compute, std::sync::Arc::from(spirv), 0, required);
    let wg = vesuvite_gpu_abi::spirv_workgroup_size(spirv, ShaderStage::Compute);
    caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, required, wg, vesuvite_gpu_abi::full_subgroups(&bc))
}

fn corpus_plan(caps: &SubgroupSizeControlCaps, info: &GpuInfo, job: &CorpusJob<'_>) -> Result<StageSubgroupPlan, String> {
    let plan = subgroup_plan_for(caps, job.spirv, job.required_subgroup_size);
    if job.required_subgroup_size.is_some() && plan.required_subgroup_size.is_none() {
        return Err(format!("{} cannot pin subgroup size {:?}", info.label(), job.required_subgroup_size));
    }
    Ok(plan)
}

unsafe impl Sync for Host {}
unsafe impl Send for Host {}

pub fn host() -> &'static Host {
    static HOST: OnceLock<Host> = OnceLock::new();
    HOST.get_or_init(|| open_host().expect("open the Vulkan host"))
}

#[allow(dead_code)]
pub fn open_host_fresh() -> Host {
    open_host().expect("open the Vulkan host")
}

#[allow(dead_code)]
pub fn try_open_host_fresh() -> anyhow::Result<Host> {
    open_host()
}

fn software(props: &vk::PhysicalDeviceProperties, name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    props.device_type == vk::PhysicalDeviceType::CPU || n.contains("llvmpipe") || n.contains("lavapipe") || n.contains("swiftshader")
}

fn open_host() -> anyhow::Result<Host> {
    let entry = unsafe { ash::Entry::load()? };
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)? };
    let mut gpus = Vec::new();
    let mut skipped = Vec::new();
    for pd in unsafe { instance.enumerate_physical_devices()? } {
        let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
        let mut sg13 = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg).push_next(&mut sg13);
        unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
        let props = p2.properties;
        let name = props.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        if software(&props, &name) {
            skipped.push(format!("{name} (software rasterizer)"));
            continue;
        }
        if props.api_version < vk::API_VERSION_1_3 {
            skipped.push(format!("{name} (Vulkan < 1.3)"));
            continue;
        }
        let info = GpuInfo {
            name: name.clone(),
            vendor: props.vendor_id,
            subgroup_size: sg.subgroup_size,
            min_subgroup_size: sg13.min_subgroup_size,
            max_subgroup_size: sg13.max_subgroup_size,
            required_subgroup_size_stages: sg13.required_subgroup_size_stages,
            has_graphics: false,
            has_mesh_shader: false,
            has_ray_query: false,
            has_khr_compute_derivatives: false,
            has_nv_compute_derivatives: false,
            has_compute_derivative_quads: false,
            has_compute_derivative_linear: false,
            has_maximal_reconvergence: false,
            has_quad_control: false,
            zero_init_workgroup_memory: false,
            max_compute_shared_bytes: props.limits.max_compute_shared_memory_size,
            float_facts: DeviceFloatFacts::default(),
        };
        let cache_key = PipelineCacheKey::from_props(&props);
        match open_gpu(&instance, pd, info, &sg13, cache_key) {
            Ok(g) => gpus.push(Mutex::new(g)),
            Err(e) => skipped.push(format!("{name} (device creation failed: {e})")),
        }
    }
    Ok(Host { gpus, skipped, _instance: instance, _entry: entry })
}

fn has_extension(instance: &ash::Instance, pd: vk::PhysicalDevice, name: &std::ffi::CStr) -> anyhow::Result<bool> {
    let exts = unsafe { instance.enumerate_device_extension_properties(pd)? };
    Ok(exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name)))
}

fn has_mesh_shader_feature(instance: &ash::Instance, pd: vk::PhysicalDevice) -> anyhow::Result<bool> {
    if !has_extension(instance, pd, vk::EXT_MESH_SHADER_NAME)? {
        return Ok(false);
    }
    let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut mesh);
    unsafe { instance.get_physical_device_features2(pd, &mut f2) };
    Ok(mesh.mesh_shader == vk::TRUE)
}

fn ray_query_support(instance: &ash::Instance, pd: vk::PhysicalDevice) -> anyhow::Result<Option<u64>> {
    for ext in [vk::KHR_ACCELERATION_STRUCTURE_NAME, vk::KHR_DEFERRED_HOST_OPERATIONS_NAME, vk::KHR_RAY_QUERY_NAME] {
        if !has_extension(instance, pd, ext)? {
            return Ok(None);
        }
    }
    let mut as_feat = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
    let mut rq_feat = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut as_feat).push_next(&mut rq_feat);
    unsafe { instance.get_physical_device_features2(pd, &mut f2) };
    if as_feat.acceleration_structure != vk::TRUE || rq_feat.ray_query != vk::TRUE {
        return Ok(None);
    }
    let mut as_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut as_props);
    unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
    Ok(Some(u64::from(as_props.min_acceleration_structure_scratch_offset_alignment.max(1))))
}

#[derive(Clone, Copy, Debug, Default)]
struct ComputeDerivSupport {
    khr: bool,
    nv: bool,
    quads: bool,
    linear: bool,
}

fn compute_derivative_support(instance: &ash::Instance, pd: vk::PhysicalDevice) -> anyhow::Result<ComputeDerivSupport> {
    let khr = has_extension(instance, pd, KHR_COMPUTE_SHADER_DERIVATIVES_NAME)?;
    let nv = has_extension(instance, pd, vk::NV_COMPUTE_SHADER_DERIVATIVES_NAME)?;
    if !khr && !nv {
        return Ok(ComputeDerivSupport::default());
    }
    let mut feat = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut feat);
    unsafe { instance.get_physical_device_features2(pd, &mut f2) };
    let (quads, linear) = (feat.compute_derivative_group_quads == vk::TRUE, feat.compute_derivative_group_linear == vk::TRUE);
    Ok(ComputeDerivSupport { khr, nv, quads, linear })
}

#[derive(Clone, Copy, Debug, Default)]
struct Robustness2 {
    null_descriptor: bool,
    robust_buffer_access2: bool,
    robust_image_access2: bool,
}

fn robustness2_features(instance: &ash::Instance, pd: vk::PhysicalDevice) -> anyhow::Result<Option<Robustness2>> {
    if !has_extension(instance, pd, vk::EXT_ROBUSTNESS2_NAME)? {
        return Ok(None);
    }
    let mut r2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut r2);
    unsafe { instance.get_physical_device_features2(pd, &mut f2) };
    Ok(Some(Robustness2 {
        null_descriptor: r2.null_descriptor == vk::TRUE,
        robust_buffer_access2: r2.robust_buffer_access2 == vk::TRUE,
        robust_image_access2: r2.robust_image_access2 == vk::TRUE,
    }))
}

/// V2 is the only console compiler.
pub fn selected_compiler() -> vesuvite_shader::CompilerProvenance {
    vesuvite_shader::CompilerProvenance::V2
}

/// What the device offers the translator beyond the extension bits; `host_wave` is `None` when devices disagree.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SpirvExtCaps {
    pub maximal_reconvergence: bool,
    pub quad_control: bool,
    pub native_half: bool,
    pub ftz32: bool,
    pub preserve32: bool,
    /// `DerivativeGroupLinearKHR`: the emitter declares `SPV_KHR_compute_shader_derivatives`, so the KHR extension must be enabled.
    pub compute_derivative_group_linear: bool,
    pub zero_init_workgroup_memory: bool,
    pub host_wave: Option<vesuvite_shader::v2::ir::Width>,
    /// `SubgroupPinStages` bits of the stages every device can pin to 32 lanes.
    pub pin32_stages: u32,
    /// `SubgroupPinStages` bits of the stages every device can pin to 64 lanes.
    pub pin64_stages: u32,
    /// Upper word of the records' addresses on the device ([`records_host::memory::k_high_of`]); 0 on lists.
    pub k_high: u32,
    /// `GpuInfo::max_compute_shared_bytes`.
    pub shared_bytes: u32,
}

impl SpirvExtCaps {
    /// `k_high` of cards with their records at different addresses: no module on records serves them all.
    pub const MANY_K: u32 = 1;

    /// The interface of a module for these caps; the compiler refuses the lists' `None`.
    pub fn interface(self) -> Option<vesuvite_shader::ShaderInterface> {
        if !records_host::on_records() {
            return None;
        }
        assert_ne!(self.k_high, Self::MANY_K, "one module cannot serve cards with their records at different addresses: translate for each device, with its GpuInfo::k_high");
        Some(vesuvite_shader::ShaderInterface::Records { k_high: self.k_high })
    }

    pub fn common(devices: impl IntoIterator<Item = Self>) -> Self {
        devices
            .into_iter()
            .reduce(|a, b| Self {
                maximal_reconvergence: a.maximal_reconvergence && b.maximal_reconvergence,
                quad_control: a.quad_control && b.quad_control,
                native_half: a.native_half && b.native_half,
                ftz32: a.ftz32 && b.ftz32,
                preserve32: a.preserve32 && b.preserve32,
                compute_derivative_group_linear: a.compute_derivative_group_linear && b.compute_derivative_group_linear,
                zero_init_workgroup_memory: a.zero_init_workgroup_memory && b.zero_init_workgroup_memory,
                host_wave: if a.host_wave == b.host_wave { a.host_wave } else { None },
                pin32_stages: a.pin32_stages & b.pin32_stages,
                pin64_stages: a.pin64_stages & b.pin64_stages,
                k_high: if a.k_high == b.k_high { a.k_high } else { Self::MANY_K },
                shared_bytes: a.shared_bytes.min(b.shared_bytes),
            })
            .unwrap_or_default()
    }

    pub fn options(self) -> vesuvite_shader::emit_spirv::SpirvOptions {
        vesuvite_shader::emit_spirv::SpirvOptions {
            interface: self.interface(),
            maximal_reconvergence: self.maximal_reconvergence,
            quad_control: self.maximal_reconvergence && self.quad_control,
            native_half: self.native_half,
            ftz32: self.ftz32,
            preserve32: self.preserve32,
            compute_derivative_group_linear: self.compute_derivative_group_linear,
            zero_init_workgroup_memory: self.zero_init_workgroup_memory,
            host_wave: self.host_wave,
            compute: vesuvite_shader::ComputeLimits::device(false, self.shared_bytes),
            pin32_stages: Some(vesuvite_shader::emit_spirv::SubgroupPinStages(self.pin32_stages)),
            pin64_stages: Some(vesuvite_shader::emit_spirv::SubgroupPinStages(self.pin64_stages)),
            compiler: selected_compiler(),
            ..Default::default()
        }
    }
}

/// Float facts of one device, derived exactly as `vesuvite-gpu-vk`'s `float_control_caps` does; `native_half` also needs enabled `shaderFloat16`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceFloatFacts {
    pub native_half: bool,
    pub ftz32: bool,
    pub preserve32: bool,
}

pub fn device_float_facts(props: &vk::PhysicalDeviceFloatControlsProperties<'_>, shader_float16: bool) -> DeviceFloatFacts {
    use vk::ShaderFloatControlsIndependence as Independence;
    let (denorm, rounding) = (props.denorm_behavior_independence, props.rounding_mode_independence);
    let f32_independent = |v: Independence| v == Independence::TYPE_32_ONLY || v == Independence::ALL;
    let float16_controls = props.shader_denorm_preserve_float16 == vk::TRUE
        && props.shader_rounding_mode_rte_float16 == vk::TRUE
        && props.shader_signed_zero_inf_nan_preserve_float16 == vk::TRUE
        && denorm == Independence::ALL
        && rounding == Independence::ALL;
    DeviceFloatFacts {
        native_half: shader_float16 && float16_controls,
        ftz32: props.shader_denorm_flush_to_zero_float32 == vk::TRUE
            && props.shader_rounding_mode_rte_float32 == vk::TRUE
            && f32_independent(denorm)
            && f32_independent(rounding),
        preserve32: props.shader_denorm_preserve_float32 == vk::TRUE
            && props.shader_rounding_mode_rte_float32 == vk::TRUE
            && f32_independent(denorm)
            && f32_independent(rounding),
    }
}

/// Failure of one corpus run, tagged with the phase that produced it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuRunPhase {
    Setup,
    Dispatch,
    Wait,
    Readback,
    Repeat,
}

/// `Display` is `detail` alone, so the string form of every failure is unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuRunError {
    pub phase: GpuRunPhase,
    pub detail: String,
}

impl GpuRunError {
    pub fn new(phase: GpuRunPhase, detail: impl Into<String>) -> Self {
        GpuRunError { phase, detail: detail.into() }
    }

    fn setup(detail: impl Into<String>) -> Self {
        Self::new(GpuRunPhase::Setup, detail)
    }
}

impl std::fmt::Display for GpuRunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for GpuRunError {}

fn reconvergence_support(instance: &ash::Instance, pd: vk::PhysicalDevice) -> anyhow::Result<SpirvExtCaps> {
    let exts = unsafe { instance.enumerate_device_extension_properties(pd)? };
    let has_ext = |name: &std::ffi::CStr| exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name));
    let has_max_reconv = has_ext(vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME);
    let has_quad_ctrl = has_ext(vk::KHR_SHADER_QUAD_CONTROL_NAME);
    if !has_max_reconv && !has_quad_ctrl {
        return Ok(SpirvExtCaps::default());
    }
    let mut max_reconv = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
    let mut quad_ctrl = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default();
    if has_max_reconv {
        f2 = f2.push_next(&mut max_reconv);
    }
    if has_quad_ctrl {
        f2 = f2.push_next(&mut quad_ctrl);
    }
    unsafe { instance.get_physical_device_features2(pd, &mut f2) };
    let maximal_reconvergence = has_max_reconv && max_reconv.shader_maximal_reconvergence == vk::TRUE;
    let quad_control = maximal_reconvergence && has_quad_ctrl && quad_ctrl.shader_quad_control == vk::TRUE;
    Ok(SpirvExtCaps { maximal_reconvergence, quad_control, ..Default::default() })
}

fn open_gpu(instance: &ash::Instance, pd: vk::PhysicalDevice, mut info: GpuInfo, sg13: &vk::PhysicalDeviceSubgroupSizeControlProperties<'_>, cache_key: PipelineCacheKey) -> anyhow::Result<Gpu> {
    let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    let graphics_compute = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
    let qfi = families
        .iter()
        .position(|q| q.queue_flags.contains(graphics_compute))
        .or_else(|| families.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)))
        .ok_or_else(|| anyhow::anyhow!("no compute queue"))?;
    let queue_has_graphics = families[qfi].queue_flags.contains(vk::QueueFlags::GRAPHICS);
    let qfi = qfi as u32;
    let mesh_feature = has_mesh_shader_feature(instance, pd)?;
    let as_scratch_align = ray_query_support(instance, pd)?;
    let deriv_support = compute_derivative_support(instance, pd)?;
    let reconv_support = reconvergence_support(instance, pd)?;
    let (mut base, mut f11, mut f12, mut f13) = {
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
        unsafe { instance.get_physical_device_features2(pd, &mut f2) };
        (f2.features, f11, f12, f13)
    };
    f11.p_next = std::ptr::null_mut();
    f12.p_next = std::ptr::null_mut();
    f13.p_next = std::ptr::null_mut();
    info.float_facts = {
        let mut fc = vk::PhysicalDeviceFloatControlsProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut fc);
        unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
        device_float_facts(&fc, f12.shader_float16 == vk::TRUE)
    };
    let required = [
        ("bufferDeviceAddress", f12.buffer_device_address),
        ("vulkanMemoryModel", f12.vulkan_memory_model),
        ("subgroupSizeControl", f13.subgroup_size_control),
        ("shaderInt64", base.shader_int64),
    ];
    if let Some((missing, _)) = required.iter().find(|(_, on)| *on != vk::TRUE) {
        anyhow::bail!("missing feature {missing}");
    }
    let caps = SubgroupSizeControlCaps {
        subgroup_size_control: true,
        compute_full_subgroups: f13.compute_full_subgroups == vk::TRUE,
        min_subgroup_size: sg13.min_subgroup_size,
        max_subgroup_size: sg13.max_subgroup_size,
        max_compute_workgroup_subgroups: sg13.max_compute_workgroup_subgroups,
        required_subgroup_size_stages: sg13.required_subgroup_size_stages,
    };
    let graphics_features = [
        base.fragment_stores_and_atomics,
        f12.vulkan_memory_model_device_scope,
        f13.dynamic_rendering,
        f13.shader_demote_to_helper_invocation,
        f13.synchronization2,
    ];
    info.has_graphics = queue_has_graphics && graphics_features.iter().all(|&on| on == vk::TRUE);
    info.has_mesh_shader = info.has_graphics && mesh_feature;
    info.has_ray_query = as_scratch_align.is_some();
    info.has_khr_compute_derivatives = deriv_support.khr;
    info.has_nv_compute_derivatives = deriv_support.nv;
    info.has_compute_derivative_quads = deriv_support.quads;
    info.has_compute_derivative_linear = deriv_support.linear;
    info.zero_init_workgroup_memory = f13.shader_zero_initialize_workgroup_memory == vk::TRUE;
    let r2_have = robustness2_features(instance, pd)?.unwrap_or_default();
    let robust = base.robust_buffer_access == vk::TRUE && r2_have.robust_buffer_access2 && r2_have.robust_image_access2;
    let null_descriptor = r2_have.null_descriptor;
    base.robust_buffer_access = if robust { vk::TRUE } else { vk::FALSE };
    f13.robust_image_access = vk::FALSE;
    let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default().mesh_shader(true);
    let mut as_feat = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
    let mut rq_feat = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
    let mut deriv_feat = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default()
        .compute_derivative_group_quads(deriv_support.quads)
        .compute_derivative_group_linear(deriv_support.linear);
    let mut r2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default().null_descriptor(null_descriptor).robust_buffer_access2(robust).robust_image_access2(robust);
    let mut max_reconv_feat = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default().shader_maximal_reconvergence(true);
    let mut quad_ctrl_feat = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default().shader_quad_control(true);
    let mut f2 = vk::PhysicalDeviceFeatures2::default().features(base).push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
    let mut ext_names = Vec::new();
    if info.has_mesh_shader {
        f2 = f2.push_next(&mut mesh);
        ext_names.push(vk::EXT_MESH_SHADER_NAME.as_ptr());
    }
    if info.has_ray_query {
        f2 = f2.push_next(&mut as_feat).push_next(&mut rq_feat);
        ext_names.extend([
            vk::KHR_ACCELERATION_STRUCTURE_NAME.as_ptr(),
            vk::KHR_DEFERRED_HOST_OPERATIONS_NAME.as_ptr(),
            vk::KHR_RAY_QUERY_NAME.as_ptr(),
        ]);
    }
    if deriv_support.khr || deriv_support.nv {
        if deriv_support.quads || deriv_support.linear {
            f2 = f2.push_next(&mut deriv_feat);
        }
        if deriv_support.khr {
            ext_names.push(KHR_COMPUTE_SHADER_DERIVATIVES_NAME.as_ptr());
        }
        if deriv_support.nv {
            ext_names.push(vk::NV_COMPUTE_SHADER_DERIVATIVES_NAME.as_ptr());
        }
    }
    if null_descriptor || robust {
        f2 = f2.push_next(&mut r2);
        ext_names.push(vk::EXT_ROBUSTNESS2_NAME.as_ptr());
    }
    if reconv_support.maximal_reconvergence {
        f2 = f2.push_next(&mut max_reconv_feat);
        ext_names.push(vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME.as_ptr());
    }
    if reconv_support.quad_control {
        f2 = f2.push_next(&mut quad_ctrl_feat);
        ext_names.push(vk::KHR_SHADER_QUAD_CONTROL_NAME.as_ptr());
    }
    let prio = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfi).queue_priorities(&prio)];
    let create = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&ext_names).push_next(&mut f2);
    let device = unsafe { instance.create_device(pd, &create, None)? };
    info.has_maximal_reconvergence = reconv_support.maximal_reconvergence;
    info.has_quad_control = reconv_support.quad_control;
    let ext_mesh_shader = info.has_mesh_shader.then(|| ash::ext::mesh_shader::Device::new(instance, &device));
    let ext_accel_struct = info.has_ray_query.then(|| ash::khr::acceleration_structure::Device::new(instance, &device));
    let queue = unsafe { device.get_device_queue(qfi, 0) };
    let pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(qfi).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )?
    };
    let layout_of = |bytes: u32| {
        let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).offset(0).size(bytes)];
        unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None) }
    };
    let (layout, records_layout) = (layout_of(PUSH_BYTES)?, layout_of(RECORDS_PUSH_BYTES)?);
    let pipeline_cache = Arc::new(PersistentPipelineCache::open(&device, cache_key, &current_binary_tag()));
    let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
    let limits = unsafe { instance.get_physical_device_properties(pd) }.limits;
    let compute_limits = vesuvite_shader::v2::contracts::ComputeLimits::stage_limits(
        f13.compute_full_subgroups == vk::TRUE,
        limits.max_compute_shared_memory_size,
        limits.max_compute_work_group_size[0],
        limits.max_compute_work_group_invocations,
        false,
        0,
        0,
        0,
    );
    let mut gpu = Gpu {
        info,
        caps,
        compute_limits,
        device,
        queue,
        pool,
        layout,
        pipeline_cache,
        mem_props,
        ext_mesh_shader,
        ext_accel_struct,
        as_scratch_align: as_scratch_align.unwrap_or(256),
        rt_scene: None,
        instance: instance.clone(),
        pd,
        null_descriptor,
        robust,
        scratch: Vec::new(),
        ground: Mutex::new(Err("not made yet".into())),
        records_layout,
        in_flight: Vec::new(),
        poisoned: false,
    };
    // Before all other card memory, which could take its addresses.
    let ground = Ground::new(&gpu);
    if let Err(why) = &ground {
        eprintln!("WARN records: {why}; every case on records is refused on this device");
    }
    gpu.ground = Mutex::new(ground);
    for _ in 0..4 {
        let b = gpu.buffer(SCRATCH_BYTES)?;
        gpu.scratch.push(b);
    }
    Ok(gpu)
}

pub struct Dispatch<'a> {
    pub spirv: &'a [u8],
    pub required_subgroup_size: Option<u32>,
    pub user: [u32; 4],
    pub memory: &'a [u8],
    pub root_bindings: usize,
    /// Set for a kernel translated for the records interface: its push plan, and the `k_high` it was translated with.
    pub plan: Option<(&'a StagePlan, u32)>,
}

/// What a kernel of `container.rs` has bound: `memory` at every root view, and its root constants.
pub struct KernelTitle<'a> {
    pub user: &'a [u32],
}

impl Title for KernelTitle<'_> {
    fn entry(&self, side: Side, slot: u8, entry: u32) -> No<View> {
        Err(NoForm::NotCaptured { side, slot, entry })
    }

    fn table(&self, slot: u8, _: bool) -> No<Vec<View>> {
        Err(NoForm::Title(format!("a kernel has no table, and its plan names root parameter {slot}")))
    }

    fn picks(&self) -> std::collections::BTreeMap<u32, View> {
        std::collections::BTreeMap::new()
    }

    fn root_view(&self, _: u8) -> No<Option<Place>> {
        Ok(Some(Place::Buffer { idx: 0, at: 0 }))
    }

    fn constants(&self, _: u8, _: u8) -> No<Vec<(u32, u32)>> {
        Ok((0..).zip(self.user.iter().copied()).collect())
    }

    fn quad_mask(&self) -> No<Option<u32>> {
        Ok(None)
    }

    fn buffers(&self) -> usize {
        1
    }

    fn unwritten(&self, _: usize, _: u64, _: u64) -> Option<Vec<u8>> {
        None
    }
}

impl Card for Gpu {
    fn device(&self) -> &ash::Device {
        &self.device
    }

    fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        Gpu::memory_type(self, bits, want)
    }

    fn name(&self) -> String {
        self.info.label()
    }

    fn vendor(&self) -> u32 {
        self.info.vendor
    }
}

impl Gpu {
    pub fn pipeline_cache_for_create(&self) -> vk::PipelineCache {
        self.pipeline_cache.for_create()
    }

    pub fn flush_pipeline_cache(&mut self) {
        if !self.poisoned {
            self.pipeline_cache.flush(&self.device);
        }
    }

    fn memory_type(&self, type_bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem_props.memory_type_count).find(|&i| type_bits >> i & 1 == 1 && self.mem_props.memory_types[i as usize].property_flags.contains(want))
    }

    pub(super) fn buffer(&self, bytes: u64) -> anyhow::Result<Buffer> {
        self.buffer_with(bytes, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
    }

    pub(super) fn buffer_with(&self, bytes: u64, usage: vk::BufferUsageFlags) -> anyhow::Result<Buffer> {
        let d = &self.device;
        let addressable = usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let buffer = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(usage), None)? };
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(type_index) = self.memory_type(req.memory_type_bits, want) else {
            unsafe { d.destroy_buffer(buffer, None) };
            anyhow::bail!("no host-visible coherent memory");
        };
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(type_index);
        if addressable {
            alloc = alloc.push_next(&mut flags);
        }
        let memory = match unsafe { d.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_buffer(buffer, None) };
                return Err(e.into());
            }
        };
        let mapped = unsafe { d.bind_buffer_memory(buffer, memory, 0) }.and_then(|()| unsafe { d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) });
        let ptr = match mapped {
            Ok(p) => p.cast::<u8>(),
            Err(e) => {
                unsafe {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                }
                return Err(e.into());
            }
        };
        let va = if addressable { unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) } } else { 0 };
        Ok(Buffer { buffer, memory, ptr, va, bytes })
    }

    /// Lays the records of a case whose buffers have these card addresses and lengths; what was laid before must have ended on the card.
    pub(super) fn lay(&self, form: &RecordsForm, buffers: &[(u64, u64)]) -> Result<Laid, String> {
        let (faults, sink) = (&self.scratch[0], &self.scratch[3]);
        for b in [faults, sink] {
            unsafe { std::ptr::write_bytes(b.ptr, 0, b.bytes as usize) };
        }
        let mut ground = self.ground.lock().unwrap_or_else(|e| e.into_inner());
        ground.as_mut().map_err(|why| why.clone())?.lay(form, buffers, sink.va, (faults.va, faults.bytes as u32))
    }

    pub fn reap_in_flight(&mut self) -> usize {
        let mut still_pending = Vec::new();
        for p in std::mem::take(&mut self.in_flight) {
            let done = match p.fence {
                Some(f) => matches!(unsafe { self.device.get_fence_status(f) }, Ok(true) | Err(vk::Result::ERROR_DEVICE_LOST)),
                None => true,
            };
            if done {
                p.destroy(&self.device, self.pool, self.ext_accel_struct.as_ref());
            } else {
                still_pending.push(p);
            }
        }
        self.in_flight = still_pending;
        self.in_flight.len()
    }

    pub fn spirv_caps(&self) -> SpirvExtCaps {
        self.info.spirv_caps()
    }

    #[allow(dead_code)]
    pub fn device_caps(&self) -> DeviceCaps {
        DeviceCaps { info: self.info.clone(), caps: self.caps, compute: self.compute_limits }
    }

    #[allow(dead_code)]
    pub fn spirv_options_for(
        &self,
        wave: u32,
        float_contract: vesuvite_shader::FloatContract,
        heap_image_dims: bool,
    ) -> vesuvite_shader::emit_spirv::SpirvOptions {
        self.device_caps().spirv_options_for(wave, float_contract, heap_image_dims)
    }

    #[allow(dead_code)]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    pub(super) fn usable(&mut self) -> Result<(), String> {
        self.reap_in_flight();
        if self.poisoned { Err(format!("{} poisoned by an earlier GPU timeout or device loss", self.info.label())) } else { Ok(()) }
    }

    pub(super) fn release(&self, owned: PendingSubmission) {
        owned.destroy(&self.device, self.pool, self.ext_accel_struct.as_ref());
    }

    pub(super) fn submit_and_wait<T>(&mut self, owned: PendingSubmission, cmd: vk::CommandBuffer, fence: vk::Fence, read: impl FnOnce() -> T) -> Result<T, String> {
        self.submit_and_wait_phased(owned, cmd, fence, read).map_err(|e| e.to_string())
    }

    pub(super) fn submit_and_wait_phased<T>(&mut self, mut owned: PendingSubmission, cmd: vk::CommandBuffer, fence: vk::Fence, read: impl FnOnce() -> T) -> Result<T, GpuRunError> {
        let cmds = [cmd];
        if let Err(e) = unsafe { self.device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence) } {
            self.poisoned |= e == vk::Result::ERROR_DEVICE_LOST;
            debug_assert_eq!(decide_rt_scene_publish(false, Err(e)), RtScenePublishState::DestroyedUnsubmitted);
            self.release(owned);
            return Err(GpuRunError::new(GpuRunPhase::Dispatch, format!("submit: {e:?}")));
        }
        let wait = unsafe { self.device.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS) };
        match (decide_rt_scene_publish(true, wait), wait) {
            (RtScenePublishState::Published, Ok(())) => {
                if let Some(scene) = owned.rt_scene.take() {
                    self.rt_scene = Some(scene);
                }
                let out = read();
                self.release(owned);
                self.pipeline_cache.maybe_flush_periodic(&self.device);
                Ok(out)
            }
            (RtScenePublishState::DestroyedUnsubmitted, Err(e)) => {
                self.poisoned = true;
                self.release(owned);
                Err(GpuRunError::new(GpuRunPhase::Wait, format!("wait: {e:?}")))
            }
            (RtScenePublishState::DeferredInFlight, Err(e)) => {
                self.poisoned = true;
                self.in_flight.push(owned);
                Err(GpuRunError::new(GpuRunPhase::Wait, format!("wait: {e:?}")))
            }
            _ => unreachable!("decide_rt_scene_publish matches wait outcome"),
        }
    }

    /// `behind`: zeros after the memory, for reads by address that nothing bounds.
    pub(super) fn prepare_bda(&self, memory: &[u8], root_bindings: usize, behind: u64) -> anyhow::Result<BdaSetup> {
        let data = self.buffer(memory.len() as u64 + behind)?;
        let [globals, root, zero, sink] = [&self.scratch[0], &self.scratch[1], &self.scratch[2], &self.scratch[3]];
        unsafe {
            std::ptr::copy_nonoverlapping(memory.as_ptr(), data.ptr, memory.len());
            std::ptr::write_bytes(data.ptr.add(memory.len()), 0, behind as usize);
            std::ptr::write_bytes(globals.ptr, 0, GLOBALS_BYTES as usize);
            std::ptr::write_bytes(root.ptr, 0, root.bytes as usize);
            std::ptr::write_bytes(zero.ptr, 0, zero.bytes as usize);
            std::ptr::write_bytes(sink.ptr, 0, sink.bytes as usize);
            globals.ptr.add(GLOBAL_ZERO_VA).cast::<u64>().write_unaligned(zero.va);
            globals.ptr.add(GLOBAL_SINK_VA).cast::<u64>().write_unaligned(sink.va);
            for i in 0..root_bindings.max(1) {
                let e = root.ptr.add(ROOT_DESCS + 16 * i);
                e.cast::<u64>().write_unaligned(data.va);
                e.add(8).cast::<u32>().write_unaligned(data.bytes as u32);
            }
        }
        Ok(BdaSetup { data, globals_va: globals.va, root_va: root.va })
    }

    pub(super) fn alloc_rt_image(&self, width: u32, height: u32) -> Result<RtImage, String> {
        let d = &self.device;
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R32G32B32A32_UINT)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let img = unsafe { d.create_image(&info, None) }.map_err(|e| format!("create render target: {e:?}"))?;
        let req = unsafe { d.get_image_memory_requirements(img) };
        let type_index = self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).or_else(|| self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::empty()));
        let Some(type_index) = type_index else {
            unsafe { d.destroy_image(img, None) };
            return Err("no memory type for the render target".into());
        };
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(type_index);
        let mem = match unsafe { d.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_image(img, None) };
                return Err(format!("allocate render target: {e:?}"));
            }
        };
        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        let view_info = vk::ImageViewCreateInfo::default().image(img).view_type(vk::ImageViewType::TYPE_2D).format(vk::Format::R32G32B32A32_UINT).subresource_range(range);
        let view = unsafe { d.bind_image_memory(img, mem, 0) }.and_then(|()| unsafe { d.create_image_view(&view_info, None) });
        match view {
            Ok(view) => Ok(RtImage { img, mem, view }),
            Err(e) => {
                unsafe {
                    d.destroy_image(img, None);
                    d.free_memory(mem, None);
                }
                Err(format!("bind render target: {e:?}"))
            }
        }
    }

    pub fn subgroup_plan(&self, spirv: &[u8], required: Option<u32>) -> StageSubgroupPlan {
        subgroup_plan_for(&self.caps, spirv, required)
    }

    pub fn run(&mut self, job: &Dispatch<'_>) -> anyhow::Result<Vec<u8>> {
        self.usable().map_err(anyhow::Error::msg)?;
        let words = spirv_bytes_to_words(job.spirv).map_err(anyhow::Error::msg)?;
        let deriv = spirv_compute_derivatives(&words).map_err(anyhow::Error::msg)?;
        self.info.check_compute_derivatives(deriv).map_err(anyhow::Error::msg)?;
        let plan = self.subgroup_plan(job.spirv, job.required_subgroup_size);
        if job.required_subgroup_size.is_some() && plan.required_subgroup_size.is_none() {
            anyhow::bail!("{} cannot pin subgroup size {:?}", self.info.label(), job.required_subgroup_size);
        }
        let mut owned = PendingSubmission::default();
        let (cmd, fence, data) = match self.record_dispatch(job, &plan, &mut owned) {
            Ok(r) => r,
            Err(e) => {
                self.release(owned);
                return Err(e);
            }
        };
        let len = job.memory.len();
        self.submit_and_wait(owned, cmd, fence, || unsafe { std::slice::from_raw_parts(data, len) }.to_vec()).map_err(anyhow::Error::msg)
    }

    fn record_dispatch(&self, job: &Dispatch<'_>, plan: &StageSubgroupPlan, owned: &mut PendingSubmission) -> anyhow::Result<(vk::CommandBuffer, vk::Fence, *const u8)> {
        let d = &self.device;
        let words: Vec<u32> = job.spirv.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)? };
        let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        if plan.require_full_subgroups {
            stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        }
        if let Some(size) = plan.required_subgroup_size {
            req = req.required_subgroup_size(size);
            stage = stage.push_next(&mut req);
        }
        let layout = if job.plan.is_some() { self.records_layout } else { self.layout };
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let pipeline = unsafe { d.create_compute_pipelines(self.pipeline_cache_for_create(), &info, None) };
        unsafe { d.destroy_shader_module(module, None) };
        let pipeline = pipeline.map_err(|(_, e)| anyhow::anyhow!("create compute pipeline: {e:?}"))?[0];
        owned.pipeline = Some(pipeline);

        let form = job.plan.map(|(plan, k_high)| fill(Some(plan.clone()), None, k_high, &KernelTitle { user: &job.user })).transpose()?.map(|(form, _)| form);
        let behind = if form.is_some() { OPEN_END_BYTES } else { 0 };
        let BdaSetup { data, globals_va, root_va } = self.prepare_bda(job.memory, job.root_bindings, behind)?;
        let laid = match &form {
            None => None,
            Some(form) => {
                check_reads("the kernel", &words, Some(Side::Compute), form)?;
                Some(self.lay(form, &[(data.va, job.memory.len() as u64)]).map_err(anyhow::Error::msg)?)
            }
        };
        let data_ptr = data.ptr.cast_const();
        owned.buffers.push(data);
        let mut push = [0u8; PUSH_BYTES as usize];
        push[..8].copy_from_slice(&globals_va.to_le_bytes());
        push[PC_ROOT_BDA..PC_ROOT_BDA + 8].copy_from_slice(&root_va.to_le_bytes());
        for (i, x) in job.user.iter().enumerate() {
            push[PC_USER_DATA + 4 * i..PC_USER_DATA + 4 * i + 4].copy_from_slice(&x.to_le_bytes());
        }

        let cmd = unsafe {
            d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1))?
        }[0];
        owned.cmd = Some(cmd);
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };
        owned.fence = Some(fence);
        unsafe {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            match &laid {
                Some(laid) => laid.push(d, cmd, layout),
                None => d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::ALL, 0, &push),
            }
            d.cmd_dispatch(cmd, 1, 1, 1);
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
            d.end_command_buffer(cmd)?;
        }
        Ok((cmd, fence, data_ptr))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Set0Desc {
    Null,
    Buffer { buf: usize, offset: u64, range: u64 },
    Texel { buf: usize, offset: u64, range: u64, format: vk::Format },
    Image { image: usize },
    MsImage {
        format: vk::Format,
        extent: [u32; 2],
        layers: u32,
        samples: vk::SampleCountFlags,
        arrayed: bool,
        clear: [u32; 4],
    },
    Sampler { sampler: usize },
    Accel,
}

impl Set0Desc {
    /// What stands behind the slot of this view on records: its unsigned twin where it is typed memory, else nothing.
    const fn twin(self) -> Self {
        match self {
            Self::Texel { buf, offset, range, format } => Self::Texel { buf, offset, range, format: unsigned_twin(format) },
            _ => Self::Null,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MsImageSpec {
    format: vk::Format,
    extent: [u32; 2],
    layers: u32,
    samples: vk::SampleCountFlags,
    arrayed: bool,
    clear: [u32; 4],
}

#[derive(Clone, Debug)]
pub struct Set0Binding {
    pub binding: u32,
    pub ty: vk::DescriptorType,
    pub slots: Vec<Set0Desc>,
}

#[derive(Clone, Debug)]
pub struct JobImage {
    pub view_type: vk::ImageViewType,
    pub format: vk::Format,
    pub extent: [u32; 3],
    pub layers: u32,
    pub mips: u32,
    pub storage: bool,
    pub texels: Vec<u8>,
}

impl JobImage {
    pub fn texel_bytes(format: vk::Format) -> u64 {
        match format {
            vk::Format::R32G32B32A32_SFLOAT | vk::Format::R32G32B32A32_UINT | vk::Format::R32G32B32A32_SINT => 16,
            vk::Format::R16G16B16A16_SFLOAT => 8,
            _ => 4,
        }
    }

    pub fn mip_extent(&self, mip: u32) -> [u32; 3] {
        let e = self.extent;
        let depth = if self.view_type == vk::ImageViewType::TYPE_3D { (e[2] >> mip).max(1) } else { 1 };
        [(e[0] >> mip).max(1), (e[1] >> mip).max(1), depth]
    }

    pub fn byte_len(&self) -> u64 {
        (0..self.mips).map(|m| self.mip_extent(m).iter().map(|&x| u64::from(x)).product::<u64>() * u64::from(self.layers) * Self::texel_bytes(self.format)).sum()
    }

    fn regions(&self) -> Vec<vk::BufferImageCopy> {
        let mut at = 0;
        (0..self.mips)
            .map(|m| {
                let [w, h, d] = self.mip_extent(m);
                let r = vk::BufferImageCopy::default()
                    .buffer_offset(at)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect_of(self.format)).mip_level(m).layer_count(self.layers))
                    .image_extent(vk::Extent3D { width: w, height: h, depth: d });
                at += u64::from(w * h * d * self.layers) * Self::texel_bytes(self.format);
                r
            })
            .collect()
    }
}

fn aspect_of(format: vk::Format) -> vk::ImageAspectFlags {
    if format == vk::Format::D32_SFLOAT { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR }
}

#[derive(Clone, Copy, Debug)]
pub struct JobSampler {
    pub mag: vk::Filter,
    pub min: vk::Filter,
    pub mip: vk::SamplerMipmapMode,
    pub address: [vk::SamplerAddressMode; 3],
    pub compare: Option<vk::CompareOp>,
    pub reduction: Option<vk::SamplerReductionMode>,
    pub border: vk::BorderColor,
    pub mip_lod_bias: f32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub anisotropy: Option<f32>,
}

#[derive(Clone, Copy, Debug)]
pub struct JobPtr {
    pub buf: usize,
    pub at: usize,
    pub target: usize,
    pub offset: u64,
    pub size: Option<u32>,
}

pub struct CorpusJob<'a> {
    pub spirv: &'a [u8],
    pub required_subgroup_size: Option<u32>,
    pub groups: [u32; 3],
    pub push: [u8; PUSH_BYTES as usize],
    pub push_ptrs: Vec<(usize, usize, u64)>,
    pub buffers: Vec<Vec<u8>>,
    pub ptrs: Vec<JobPtr>,
    pub set0: Vec<Set0Binding>,
    pub images: Vec<JobImage>,
    pub samplers: Vec<JobSampler>,
    /// Set for a module translated for the records interface; `push`, `push_ptrs` and `ptrs` are then not read.
    pub records: Option<RecordsForm>,
}

impl CorpusJob<'_> {
    /// The job of a fixture put together for the lists, for modules on records with these plans; compute stands in `first`. `loop_slot`: the set-0 slot of the loop reports under the lists. `bound` says the views by their slots there.
    pub fn onto_records(mut self, first: Option<&StagePlan>, pixel: Option<&StagePlan>, k_high: u32, loop_slot: u32, bound: &Bound<'_>) -> Result<Self, String> {
        let (form, padded) = bound.fill(first, pixel, k_high, &self.buffers).map_err(|e| e.to_string())?;
        self.buffers.extend(padded);
        for b in self.set0.iter_mut().filter(|b| !matches!(b.ty, vk::DescriptorType::SAMPLER | vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)) {
            let reports = (b.ty == vk::DescriptorType::STORAGE_BUFFER).then(|| b.slots[loop_slot as usize]);
            b.slots[loop_slot as usize] = Set0Desc::Null;
            b.slots = b.slots.iter().flat_map(|&s| [s, s.twin()]).collect();
            if let Some(reports) = reports {
                b.slots[LOOP_REPORT_SLOT as usize] = reports;
            }
        }
        self.records = Some(form);
        Ok(self)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusReadback {
    pub buffers: Vec<Vec<u8>>,
    pub images: Vec<Option<Vec<u8>>>,
}

struct CorpusRecorded {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    buffers: Vec<(*const u8, usize)>,
    images: Vec<Option<(*const u8, usize)>>,
}

const ARENA_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER.as_raw()
        | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

fn spirv_bytes_to_words(bytes: &[u8]) -> Result<Vec<u32>, String> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return Err(format!("invalid SPIR-V byte length {}", bytes.len()));
    }
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

pub(super) fn rt_build_barriers() -> [vk::MemoryBarrier2<'static>; 3] {
    let host_to_as = vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::HOST)
        .src_access_mask(vk::AccessFlags2::HOST_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
        .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR);
    let blas_to_tlas = vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
        .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
        .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
        .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR);
    let tlas_to_compute = vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
        .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR);
    [host_to_as, blas_to_tlas, tlas_to_compute]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RtScenePublishState {
    Published,
    DestroyedUnsubmitted,
    DeferredInFlight,
}

pub(super) fn decide_rt_scene_publish(submit_ok: bool, wait_result: Result<(), vk::Result>) -> RtScenePublishState {
    if !submit_ok {
        return RtScenePublishState::DestroyedUnsubmitted;
    }
    match wait_result {
        Ok(()) => RtScenePublishState::Published,
        Err(vk::Result::ERROR_DEVICE_LOST) => RtScenePublishState::DestroyedUnsubmitted,
        Err(_) => RtScenePublishState::DeferredInFlight,
    }
}

impl Gpu {
    fn ensure_rt_scene(&mut self) -> Result<(), String> {
        if self.rt_scene.is_some() {
            return Ok(());
        }
        let ext = self
            .ext_accel_struct
            .as_ref()
            .ok_or_else(|| format!("{} lacks VK_KHR_acceleration_structure + VK_KHR_ray_query", self.info.label()))?
            .clone();
        let input_usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let as_usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let scratch_usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let mut owned = PendingSubmission::default();
        let verts: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]];
        let vb = self.buffer_with(256, input_usage).map_err(|e| format!("rt vertex buffer: {e}"))?;
        unsafe {
            std::ptr::write_bytes(vb.ptr, 0, vb.bytes as usize);
            std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), vb.ptr, size_of_val(&verts));
        }
        let vb_va = vb.va;
        owned.buffers.push(vb);
        let blas_tri = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: vb_va })
            .vertex_stride(size_of::<[f32; 3]>() as u64)
            .max_vertex(2)
            .index_type(vk::IndexType::NONE_KHR);
        let blas_geoms = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: blas_tri })];
        let blas_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&blas_geoms);
        let mut blas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { ext.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &blas_info, &[1], &mut blas_sizes) };
        let blas_size = blas_sizes.acceleration_structure_size.max(256);
        let blas_buf = match self.buffer_with(blas_size, as_usage) {
            Ok(b) => b,
            Err(e) => {
                self.release(owned);
                return Err(format!("rt blas buffer: {e}"));
            }
        };
        let blas = match unsafe {
            ext.create_acceleration_structure(
                &vk::AccelerationStructureCreateInfoKHR::default()
                    .buffer(blas_buf.buffer)
                    .offset(0)
                    .size(blas_size)
                    .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                None,
            )
        } {
            Ok(h) => h,
            Err(e) => {
                blas_buf.destroy(&self.device);
                self.release(owned);
                return Err(format!("create BLAS: {e:?}"));
            }
        };
        let blas_va = unsafe { ext.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(blas)) };
        let inst = vk::AccelerationStructureInstanceKHR {
            transform: vk::TransformMatrixKHR { matrix: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0] },
            instance_custom_index_and_mask: vk::Packed24_8::new(0, 0xff),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, 0),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: blas_va },
        };
        let inst_buf = match self.buffer_with(256, input_usage) {
            Ok(b) => b,
            Err(e) => {
                unsafe { ext.destroy_acceleration_structure(blas, None) };
                blas_buf.destroy(&self.device);
                self.release(owned);
                return Err(format!("rt instance buffer: {e}"));
            }
        };
        unsafe {
            std::ptr::write_bytes(inst_buf.ptr, 0, inst_buf.bytes as usize);
            std::ptr::copy_nonoverlapping((&inst as *const vk::AccelerationStructureInstanceKHR).cast::<u8>(), inst_buf.ptr, size_of::<vk::AccelerationStructureInstanceKHR>());
        }
        let inst_va = inst_buf.va;
        owned.buffers.push(inst_buf);
        let tlas_inst = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR { device_address: inst_va });
        let tlas_geoms = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR { instances: tlas_inst })];
        let tlas_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&tlas_geoms);
        let mut tlas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { ext.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &tlas_info, &[1], &mut tlas_sizes) };
        let tlas_size = tlas_sizes.acceleration_structure_size.max(256);
        let tlas_buf = match self.buffer_with(tlas_size, as_usage) {
            Ok(b) => b,
            Err(e) => {
                unsafe { ext.destroy_acceleration_structure(blas, None) };
                blas_buf.destroy(&self.device);
                self.release(owned);
                return Err(format!("rt tlas buffer: {e}"));
            }
        };
        let tlas = match unsafe {
            ext.create_acceleration_structure(
                &vk::AccelerationStructureCreateInfoKHR::default()
                    .buffer(tlas_buf.buffer)
                    .offset(0)
                    .size(tlas_size)
                    .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL),
                None,
            )
        } {
            Ok(h) => h,
            Err(e) => {
                tlas_buf.destroy(&self.device);
                unsafe { ext.destroy_acceleration_structure(blas, None) };
                blas_buf.destroy(&self.device);
                self.release(owned);
                return Err(format!("create TLAS: {e:?}"));
            }
        };
        owned.rt_scene = Some(RtScene { blas, tlas, buffers: vec![blas_buf, tlas_buf] });
        let scratch_len = blas_sizes.build_scratch_size.max(tlas_sizes.build_scratch_size).max(256) + self.as_scratch_align;
        let scratch = match self.buffer_with(scratch_len, scratch_usage) {
            Ok(b) => b,
            Err(e) => {
                self.release(owned);
                return Err(format!("rt scratch buffer: {e}"));
            }
        };
        let scratch_va = scratch.va.next_multiple_of(self.as_scratch_align);
        owned.buffers.push(scratch);
        let d = &self.device;
        let cmd = match unsafe {
            d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1))
        } {
            Ok(v) => v[0],
            Err(e) => {
                self.release(owned);
                return Err(format!("rt build command buffer: {e:?}"));
            }
        };
        owned.cmd = Some(cmd);
        let fence = match unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) } {
            Ok(f) => f,
            Err(e) => {
                self.release(owned);
                return Err(format!("rt build fence: {e:?}"));
            }
        };
        owned.fence = Some(fence);
        let blas_build = blas_info.dst_acceleration_structure(blas).scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_va });
        let tlas_build = tlas_info.dst_acceleration_structure(tlas).scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_va });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(1)];
        let [host_to_as, blas_to_tlas, tlas_to_compute] = rt_build_barriers();
        let record = unsafe {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .and_then(|()| {
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&host_to_as)));
                    ext.cmd_build_acceleration_structures(cmd, &[blas_build], &[&range]);
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&blas_to_tlas)));
                    ext.cmd_build_acceleration_structures(cmd, &[tlas_build], &[&range]);
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&tlas_to_compute)));
                    d.end_command_buffer(cmd)
                })
        };
        if let Err(e) = record {
            self.release(owned);
            return Err(format!("rt build record: {e:?}"));
        }
        self.submit_and_wait(owned, cmd, fence, || ())
    }

    fn format_has(&self, format: vk::Format, want: vk::FormatFeatureFlags, buffer: bool) -> Result<(), String> {
        let p = unsafe { self.instance.get_physical_device_format_properties(self.pd, format) };
        let have = if buffer { p.buffer_features } else { p.optimal_tiling_features };
        if have.contains(want) { Ok(()) } else { Err(format!("{}: {format:?} lacks {want:?}", self.info.label())) }
    }

    pub fn device_uuid(&self) -> [u8; 16] {
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        unsafe { self.instance.get_physical_device_properties2(self.pd, &mut p2) };
        id.device_uuid
    }

    pub fn run_corpus(&mut self, job: &CorpusJob<'_>) -> Result<CorpusReadback, String> {
        self.run_corpus_phased(job).map_err(|e| e.to_string())
    }

    /// Everything before the queue submit is `Setup`, the submit is `Dispatch` and the fence wait is `Wait`; `Readback` and `Repeat` are tagged by callers.
    pub fn run_corpus_phased(&mut self, job: &CorpusJob<'_>) -> Result<CorpusReadback, GpuRunError> {
        self.usable().map_err(GpuRunError::setup)?;
        corpus_preflight(&self.info, self.robust, job).map_err(GpuRunError::setup)?;
        if job.set0.iter().any(|b| b.ty == vk::DescriptorType::ACCELERATION_STRUCTURE_KHR) {
            self.ensure_rt_scene().map_err(GpuRunError::setup)?;
        }
        let plan = corpus_plan(&self.caps, &self.info, job).map_err(GpuRunError::setup)?;
        let mut owned = PendingSubmission::default();
        let rec = match self.record_corpus_mode(job, &plan, false, &mut owned) {
            Ok(r) => r,
            Err(e) => {
                self.release(owned);
                return Err(GpuRunError::setup(e));
            }
        };
        let (buffers, images) = (rec.buffers.clone(), rec.images.clone());
        self.submit_and_wait_phased(owned, rec.cmd, rec.fence, || Self::read_corpus_back(&buffers, &images))
    }

    #[allow(dead_code)]
    pub fn run_corpus_repeated(&mut self, job: &CorpusJob<'_>, repeats: usize) -> Result<Vec<CorpusReadback>, GpuRunError> {
        self.usable().map_err(GpuRunError::setup)?;
        corpus_preflight(&self.info, self.robust, job).map_err(GpuRunError::setup)?;
        if repeats == 0 {
            return Ok(Vec::new());
        }
        if job.set0.iter().any(|b| b.ty == vk::DescriptorType::ACCELERATION_STRUCTURE_KHR) {
            self.ensure_rt_scene().map_err(GpuRunError::setup)?;
        }
        let plan = corpus_plan(&self.caps, &self.info, job).map_err(GpuRunError::setup)?;
        let mut owned = PendingSubmission::default();
        let rec = match self.record_corpus_mode(job, &plan, repeats > 1, &mut owned) {
            Ok(r) => r,
            Err(e) => {
                self.release(owned);
                return Err(GpuRunError::setup(e));
            }
        };
        let cmds = [rec.cmd];
        let mut results = Vec::with_capacity(repeats);
        for iter in 0..repeats {
            if iter > 0 {
                if let Err(e) = unsafe { self.device.reset_fences(&[rec.fence]) } {
                    self.release(owned);
                    return Err(GpuRunError::new(GpuRunPhase::Repeat, format!("reset_fences: {e:?}")));
                }
                if let Err(e) = self.write_corpus_buffers(job, &owned) {
                    self.release(owned);
                    return Err(GpuRunError::new(GpuRunPhase::Repeat, e));
                }
            }
            if let Err(e) = unsafe { self.device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], rec.fence) } {
                self.poisoned |= e == vk::Result::ERROR_DEVICE_LOST;
                self.release(owned);
                return Err(GpuRunError::new(GpuRunPhase::Dispatch, format!("submit (repeat {iter}): {e:?}")));
            }
            let wait = unsafe { self.device.wait_for_fences(&[rec.fence], true, FENCE_TIMEOUT_NS) };
            match (decide_rt_scene_publish(true, wait), wait) {
                (RtScenePublishState::Published, Ok(())) => {
                    results.push(Self::read_corpus_back(&rec.buffers, &rec.images));
                }
                (RtScenePublishState::DestroyedUnsubmitted, Err(e)) => {
                    self.poisoned = true;
                    self.release(owned);
                    return Err(GpuRunError::new(GpuRunPhase::Wait, format!("wait (repeat {iter}): {e:?}")));
                }
                (RtScenePublishState::DeferredInFlight, Err(e)) => {
                    self.poisoned = true;
                    self.in_flight.push(owned);
                    return Err(GpuRunError::new(GpuRunPhase::Wait, format!("wait (repeat {iter}): {e:?}")));
                }
                _ => unreachable!("decide_rt_scene_publish matches wait outcome"),
            }
        }
        self.release(owned);
        self.pipeline_cache.maybe_flush_periodic(&self.device);
        Ok(results)
    }

    fn read_corpus_back(buffers: &[(*const u8, usize)], images: &[Option<(*const u8, usize)>]) -> CorpusReadback {
        CorpusReadback {
            buffers: buffers.iter().map(|&(p, n)| unsafe { std::slice::from_raw_parts(p, n) }.to_vec()).collect(),
            images: images.iter().map(|i| i.map(|(p, n)| unsafe { std::slice::from_raw_parts(p, n) }.to_vec())).collect(),
        }
    }

    fn write_corpus_buffers(&self, job: &CorpusJob<'_>, owned: &PendingSubmission) -> Result<(), String> {
        for (i, bytes) in job.buffers.iter().enumerate() {
            let b = &owned.buffers[i];
            unsafe {
                std::ptr::write_bytes(b.ptr, 0, b.bytes as usize);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.ptr, bytes.len());
            }
        }
        for p in job.ptrs.iter().filter(|_| job.records.is_none()) {
            let va = owned.buffers[p.target].va + p.offset;
            let dst = &owned.buffers[p.buf];
            if p.at + 12 > dst.bytes as usize {
                return Err(format!("pointer patch at {} past buffer {} ({} bytes)", p.at, p.buf, dst.bytes));
            }
            unsafe {
                dst.ptr.add(p.at).cast::<u64>().write_unaligned(va);
                if let Some(size) = p.size {
                    dst.ptr.add(p.at + 8).cast::<u32>().write_unaligned(size);
                }
            }
        }
        Ok(())
    }

    fn corpus_ms_image(&self, spec: &MsImageSpec) -> Result<RtImage, String> {
        let d = &self.device;
        let is_depth = spec.format == vk::Format::D32_SFLOAT;
        let mut usage = vk::ImageUsageFlags::SAMPLED;
        let mut want = vk::FormatFeatureFlags::SAMPLED_IMAGE;
        if self.info.has_graphics {
            if is_depth {
                usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
                want |= vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
            } else {
                usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
                want |= vk::FormatFeatureFlags::COLOR_ATTACHMENT;
            }
        }
        self.format_has(spec.format, want, false)?;
        let supported = unsafe {
            self.instance
                .get_physical_device_image_format_properties(self.pd, spec.format, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage, vk::ImageCreateFlags::empty())
        }
        .map_err(|e| format!("ms image format properties {:?}: {e:?}", spec.format))?
        .sample_counts;
        let samples = [spec.samples, vk::SampleCountFlags::TYPE_4, vk::SampleCountFlags::TYPE_2, vk::SampleCountFlags::TYPE_1]
            .into_iter()
            .find(|&s| s != vk::SampleCountFlags::empty() && supported.contains(s))
            .ok_or_else(|| format!("{}: {:?} lacks MS sample count {:?}", self.info.label(), spec.format, spec.samples))?;
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(spec.format)
            .extent(vk::Extent3D { width: spec.extent[0], height: spec.extent[1], depth: 1 })
            .mip_levels(1)
            .array_layers(spec.layers.max(1))
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let img = unsafe { d.create_image(&info, None) }.map_err(|e| format!("create ms image {spec:?}: {e:?}"))?;
        let req = unsafe { d.get_image_memory_requirements(img) };
        let type_index = self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).or_else(|| self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::empty()));
        let Some(type_index) = type_index else {
            unsafe { d.destroy_image(img, None) };
            return Err("no memory type for MS image".into());
        };
        let mem = match unsafe { d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(type_index), None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_image(img, None) };
                return Err(format!("allocate MS image: {e:?}"));
            }
        };
        let view_type = if spec.arrayed { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D };
        let range = vk::ImageSubresourceRange::default().aspect_mask(aspect_of(spec.format)).level_count(1).layer_count(spec.layers.max(1));
        let view_info = vk::ImageViewCreateInfo::default().image(img).view_type(view_type).format(spec.format).subresource_range(range);
        match unsafe { d.bind_image_memory(img, mem, 0) }.and_then(|()| unsafe { d.create_image_view(&view_info, None) }) {
            Ok(view) => Ok(RtImage { img, mem, view }),
            Err(e) => {
                unsafe {
                    d.destroy_image(img, None);
                    d.free_memory(mem, None);
                }
                Err(format!("bind MS image: {e:?}"))
            }
        }
    }

    fn corpus_image(&self, im: &JobImage) -> Result<RtImage, String> {
        let d = &self.device;
        let mut usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
        let mut want = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_DST | vk::FormatFeatureFlags::TRANSFER_SRC;
        if im.storage {
            usage |= vk::ImageUsageFlags::STORAGE;
            want |= vk::FormatFeatureFlags::STORAGE_IMAGE;
        }
        self.format_has(im.format, want, false)?;
        let (image_type, flags) = match im.view_type {
            vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_1D_ARRAY => (vk::ImageType::TYPE_1D, vk::ImageCreateFlags::empty()),
            vk::ImageViewType::TYPE_3D => (vk::ImageType::TYPE_3D, vk::ImageCreateFlags::empty()),
            vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY => (vk::ImageType::TYPE_2D, vk::ImageCreateFlags::CUBE_COMPATIBLE),
            _ => (vk::ImageType::TYPE_2D, vk::ImageCreateFlags::empty()),
        };
        let info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(image_type)
            .format(im.format)
            .extent(vk::Extent3D { width: im.extent[0], height: im.extent[1], depth: im.extent[2] })
            .mip_levels(im.mips)
            .array_layers(im.layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let img = unsafe { d.create_image(&info, None) }.map_err(|e| format!("create image {im:?}: {e:?}"))?;
        let req = unsafe { d.get_image_memory_requirements(img) };
        let type_index = self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).or_else(|| self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::empty()));
        let Some(type_index) = type_index else {
            unsafe { d.destroy_image(img, None) };
            return Err("no memory type for an image".into());
        };
        let mem = match unsafe { d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(type_index), None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_image(img, None) };
                return Err(format!("allocate image: {e:?}"));
            }
        };
        let range = vk::ImageSubresourceRange::default().aspect_mask(aspect_of(im.format)).level_count(im.mips).layer_count(im.layers);
        let view_info = vk::ImageViewCreateInfo::default().image(img).view_type(im.view_type).format(im.format).subresource_range(range);
        match unsafe { d.bind_image_memory(img, mem, 0) }.and_then(|()| unsafe { d.create_image_view(&view_info, None) }) {
            Ok(view) => Ok(RtImage { img, mem, view }),
            Err(e) => {
                unsafe {
                    d.destroy_image(img, None);
                    d.free_memory(mem, None);
                }
                Err(format!("bind image: {e:?}"))
            }
        }
    }

    fn corpus_sampler(&self, s: &JobSampler) -> Result<vk::Sampler, String> {
        let mut info = vk::SamplerCreateInfo::default()
            .mag_filter(s.mag)
            .min_filter(s.min)
            .mipmap_mode(s.mip)
            .address_mode_u(s.address[0])
            .address_mode_v(s.address[1])
            .address_mode_w(s.address[2])
            .mip_lod_bias(s.mip_lod_bias)
            .min_lod(s.min_lod)
            .max_lod(s.max_lod)
            .border_color(s.border);
        if let Some(op) = s.compare {
            info = info.compare_enable(true).compare_op(op);
        }
        if let Some(a) = s.anisotropy {
            info = info.anisotropy_enable(true).max_anisotropy(a);
        }
        let mut reduction = vk::SamplerReductionModeCreateInfo::default();
        if let Some(mode) = s.reduction {
            reduction = reduction.reduction_mode(mode);
            info = info.push_next(&mut reduction);
        }
        unsafe { self.device.create_sampler(&info, None) }.map_err(|e| format!("create sampler {s:?}: {e:?}"))
    }

    fn corpus_pipeline(&self, job: &CorpusJob<'_>, plan: &StageSubgroupPlan, owned: &mut PendingSubmission) -> Result<[vk::DescriptorSetLayout; 2], String> {
        create_corpus_pipeline(&self.device, &self.pipeline_cache, &self.info, job, plan, owned)
    }

    fn corpus_sets(&self, job: &CorpusJob<'_>, layouts: [vk::DescriptorSetLayout; 2], ms_images: &[(MsImageSpec, usize)], owned: &mut PendingSubmission) -> Result<[vk::DescriptorSet; 2], String> {
        let d = &self.device;
        let mut pool_counts: Vec<(vk::DescriptorType, u32)> = Vec::new();
        let mut add_pool = |ty: vk::DescriptorType, count: u32| {
            if count == 0 {
                return;
            }
            if let Some((_, existing)) = pool_counts.iter_mut().find(|(t, _)| *t == ty) {
                *existing += count;
            } else {
                pool_counts.push((ty, count));
            }
        };
        for b in &job.set0 {
            add_pool(b.ty, b.slots.len() as u32);
        }
        add_pool(vk::DescriptorType::SAMPLER, job.samplers.len() as u32);
        drop(add_pool);
        if pool_counts.is_empty() {
            pool_counts.push((vk::DescriptorType::SAMPLER, 1));
        }
        let sizes: Vec<vk::DescriptorPoolSize> = pool_counts.into_iter().map(|(ty, descriptor_count)| vk::DescriptorPoolSize { ty, descriptor_count }).collect();
        let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&sizes), None) }.map_err(|e| format!("descriptor pool: {e:?}"))?;
        owned.desc_pool = Some(pool);
        let sets = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)) }.map_err(|e| format!("allocate sets: {e:?}"))?;
        let needs_null = job.set0.iter().any(|b| b.ty != vk::DescriptorType::SAMPLER && b.slots.contains(&Set0Desc::Null));
        if needs_null && !self.null_descriptor {
            return Err(format!("{} has no nullDescriptor for the fixture's null set-0 slots", self.info.label()));
        }
        for (i, s) in job.samplers.iter().enumerate() {
            let sampler = self.corpus_sampler(s)?;
            owned.samplers.push(sampler);
            let info = [vk::DescriptorImageInfo { sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }];
            let w = vk::WriteDescriptorSet::default().dst_set(sets[1]).dst_binding(i as u32).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&info);
            unsafe { d.update_descriptor_sets(&[w], &[]) };
        }
        let mut fallback_sampler: Option<vk::Sampler> = owned.samplers.first().copied();
        for b in &job.set0 {
            let mut buffer_infos = Vec::new();
            let mut image_infos = Vec::new();
            let mut views = Vec::new();
            let mut accels = Vec::new();
            for s in &b.slots {
                match (*s, b.ty) {
                    (Set0Desc::Buffer { buf, offset, range }, vk::DescriptorType::STORAGE_BUFFER) => {
                        buffer_infos.push(vk::DescriptorBufferInfo { buffer: owned.buffers[buf].buffer, offset, range });
                    }
                    (Set0Desc::Null, vk::DescriptorType::STORAGE_BUFFER) => buffer_infos.push(vk::DescriptorBufferInfo { buffer: vk::Buffer::null(), offset: 0, range: vk::WHOLE_SIZE }),
                    (Set0Desc::Texel { buf, offset, range, format }, ty @ (vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER)) => {
                        let want = if ty == vk::DescriptorType::UNIFORM_TEXEL_BUFFER { vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER } else { vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER };
                        self.format_has(format, want, true)?;
                        let info = vk::BufferViewCreateInfo::default().buffer(owned.buffers[buf].buffer).format(format).offset(offset).range(range);
                        let v = unsafe { d.create_buffer_view(&info, None) }.map_err(|e| format!("buffer view: {e:?}"))?;
                        owned.buffer_views.push(v);
                        views.push(v);
                    }
                    (Set0Desc::Null, vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER) => views.push(vk::BufferView::null()),
                    (Set0Desc::Image { image }, vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::STORAGE_IMAGE) => {
                        image_infos.push(vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: owned.images[image].view, image_layout: vk::ImageLayout::GENERAL });
                    }
                    (Set0Desc::MsImage { format, extent, layers, samples, arrayed, clear }, vk::DescriptorType::SAMPLED_IMAGE) => {
                        let key = MsImageSpec { format, extent, layers, samples, arrayed, clear };
                        let image = ms_images.iter().find(|(k, _)| *k == key).map(|(_, idx)| *idx).ok_or_else(|| format!("missing MS image {key:?}"))?;
                        image_infos.push(vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: owned.images[image].view, image_layout: vk::ImageLayout::GENERAL });
                    }
                    (Set0Desc::Null, vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::STORAGE_IMAGE) => {
                        image_infos.push(vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::GENERAL });
                    }
                    (Set0Desc::Sampler { sampler }, vk::DescriptorType::SAMPLER) => {
                        let h = *owned.samplers.get(sampler).ok_or_else(|| format!("set-0 binding {} sampler index {sampler} out of bounds ({})", b.binding, owned.samplers.len()))?;
                        image_infos.push(vk::DescriptorImageInfo { sampler: h, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED });
                    }
                    (Set0Desc::Null, vk::DescriptorType::SAMPLER) => {
                        let h = match fallback_sampler {
                            Some(h) => h,
                            None => {
                                let default_s = JobSampler {
                                    mag: vk::Filter::NEAREST,
                                    min: vk::Filter::NEAREST,
                                    mip: vk::SamplerMipmapMode::NEAREST,
                                    address: [vk::SamplerAddressMode::CLAMP_TO_EDGE; 3],
                                    compare: None,
                                    reduction: None,
                                    border: vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
                                    mip_lod_bias: 0.0,
                                    min_lod: 0.0,
                                    max_lod: 0.0,
                                    anisotropy: None,
                                };
                                let created = self.corpus_sampler(&default_s)?;
                                owned.samplers.push(created);
                                fallback_sampler = Some(created);
                                created
                            }
                        };
                        image_infos.push(vk::DescriptorImageInfo { sampler: h, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED });
                    }
                    (Set0Desc::Accel, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR) => {
                        let tlas = self.rt_scene.as_ref().ok_or_else(|| format!("{} has no RT acceleration structure built", self.info.label()))?.tlas;
                        accels.push(tlas);
                    }
                    (Set0Desc::Null, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR) => accels.push(vk::AccelerationStructureKHR::null()),
                    (s, ty) => return Err(format!("set-0 binding {} ({ty:?}) cannot hold {s:?}", b.binding)),
                }
            }
            if !accels.is_empty() {
                let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&accels);
                let w = vk::WriteDescriptorSet::default()
                    .dst_set(sets[0])
                    .dst_binding(b.binding)
                    .descriptor_type(b.ty)
                    .descriptor_count(accels.len() as u32)
                    .push_next(&mut as_write);
                unsafe { d.update_descriptor_sets(&[w], &[]) };
                continue;
            }
            let mut w = vk::WriteDescriptorSet::default().dst_set(sets[0]).dst_binding(b.binding).descriptor_type(b.ty);
            w = if !buffer_infos.is_empty() {
                w.buffer_info(&buffer_infos)
            } else if !image_infos.is_empty() {
                w.image_info(&image_infos)
            } else if !views.is_empty() {
                w.texel_buffer_view(&views)
            } else {
                continue;
            };
            unsafe { d.update_descriptor_sets(&[w], &[]) };
        }
        Ok([sets[0], sets[1]])
    }

    fn record_corpus_mode(&self, job: &CorpusJob<'_>, plan: &StageSubgroupPlan, reusable: bool, owned: &mut PendingSubmission) -> Result<CorpusRecorded, String> {
        let d = &self.device;
        let layouts = self.corpus_pipeline(job, plan, owned)?;
        for (i, bytes) in job.buffers.iter().enumerate() {
            let behind = if job.records.as_ref().is_some_and(|form| form.open_ended.contains(&i)) { OPEN_END_BYTES } else { 0 };
            let b = self.buffer_with((bytes.len() as u64 + behind).max(256).next_multiple_of(256), ARENA_USAGE).map_err(|e| e.to_string())?;
            owned.buffers.push(b);
        }
        self.write_corpus_buffers(job, owned)?;
        let mut push = job.push;
        for &(at, target, offset) in &job.push_ptrs {
            push[at..at + 8].copy_from_slice(&(owned.buffers[target].va + offset).to_le_bytes());
        }
        let laid = match &job.records {
            None => None,
            Some(form) => {
                let buffers: Vec<(u64, u64)> = owned.buffers.iter().zip(&job.buffers).map(|(b, bytes)| (b.va, bytes.len() as u64)).collect();
                Some(self.lay(form, &buffers)?)
            }
        };
        let mut uploads = Vec::new();
        let mut readbacks = Vec::new();
        for im in &job.images {
            let img = self.corpus_image(im)?;
            owned.images.push(img);
            let len = im.byte_len();
            if im.texels.len() as u64 != len {
                return Err(format!("image texels: {} bytes, want {len}", im.texels.len()));
            }
            let staging = self.buffer_with(len, vk::BufferUsageFlags::TRANSFER_SRC).map_err(|e| e.to_string())?;
            unsafe { std::ptr::copy_nonoverlapping(im.texels.as_ptr(), staging.ptr, im.texels.len()) };
            uploads.push(owned.buffers.len());
            owned.buffers.push(staging);
            if im.storage {
                let rb = self.buffer_with(len, vk::BufferUsageFlags::TRANSFER_DST).map_err(|e| e.to_string())?;
                readbacks.push(Some(owned.buffers.len()));
                owned.buffers.push(rb);
            } else {
                readbacks.push(None);
            }
        }
        let mut ms_images: Vec<(MsImageSpec, usize)> = Vec::new();
        for b in &job.set0 {
            for s in &b.slots {
                if let Set0Desc::MsImage { format, extent, layers, samples, arrayed, clear } = *s {
                    let key = MsImageSpec { format, extent, layers, samples, arrayed, clear };
                    if !ms_images.iter().any(|(k, _)| *k == key) {
                        let img = self.corpus_ms_image(&key)?;
                        let idx = owned.images.len();
                        owned.images.push(img);
                        ms_images.push((key, idx));
                    }
                }
            }
        }
        let sets = self.corpus_sets(job, layouts, &ms_images, owned)?;
        let cmd = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }
            .map_err(|e| format!("command buffer: {e:?}"))?[0];
        owned.cmd = Some(cmd);
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| format!("fence: {e:?}"))?;
        owned.fence = Some(fence);
        let barrier_images = |old: vk::ImageLayout, new: vk::ImageLayout, src: (vk::PipelineStageFlags2, vk::AccessFlags2), dst: (vk::PipelineStageFlags2, vk::AccessFlags2), only_storage: bool| {
            job.images
                .iter()
                .zip(&owned.images[..job.images.len()])
                .filter(|(im, _)| !only_storage || im.storage)
                .map(|(im, img)| {
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(src.0)
                        .src_access_mask(src.1)
                        .dst_stage_mask(dst.0)
                        .dst_access_mask(dst.1)
                        .old_layout(old)
                        .new_layout(new)
                        .image(img.img)
                        .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(aspect_of(im.format)).level_count(im.mips).layer_count(im.layers))
                })
                .collect::<Vec<_>>()
        };
        let transfer = (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE);
        let compute = (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
        let begin_flags = if reusable { vk::CommandBufferUsageFlags::empty() } else { vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT };
        unsafe {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(begin_flags)).map_err(|e| format!("begin: {e:?}"))?;
            if !job.images.is_empty() {
                let to_dst = barrier_images(vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE), transfer, false);
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_dst));
                for ((im, img), &staging) in job.images.iter().zip(&owned.images[..job.images.len()]).zip(&uploads) {
                    d.cmd_copy_buffer_to_image(cmd, owned.buffers[staging].buffer, img.img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &im.regions());
                }
            }
            for &(spec, idx) in &ms_images {
                let img = &owned.images[idx];
                let layers = spec.layers.max(1);
                let range = vk::ImageSubresourceRange::default().aspect_mask(aspect_of(spec.format)).level_count(1).layer_count(layers);
                if self.info.has_graphics {
                    let is_depth = spec.format == vk::Format::D32_SFLOAT;
                    let (att_layout, att_stage, att_access) = if is_depth {
                        (vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    } else {
                        (vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    };
                    let to_att = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::NONE)
                        .dst_stage_mask(att_stage)
                        .dst_access_mask(att_access)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(att_layout)
                        .image(img.img)
                        .subresource_range(range)];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_att));
                    let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: spec.extent[0], height: spec.extent[1] } };
                    if is_depth {
                        let clear = vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: f32::from_bits(spec.clear[0]), stencil: 0 } };
                        let depth_att = vk::RenderingAttachmentInfo::default()
                            .image_view(img.view)
                            .image_layout(att_layout)
                            .load_op(vk::AttachmentLoadOp::CLEAR)
                            .store_op(vk::AttachmentStoreOp::STORE)
                            .clear_value(clear);
                        let rendering = vk::RenderingInfo::default().render_area(area).layer_count(layers).depth_attachment(&depth_att);
                        d.cmd_begin_rendering(cmd, &rendering);
                    } else {
                        let clear = match spec.format {
                            vk::Format::R32G32B32A32_UINT | vk::Format::R32_UINT => vk::ClearValue { color: vk::ClearColorValue { uint32: spec.clear } },
                            vk::Format::R32G32B32A32_SINT | vk::Format::R32_SINT => vk::ClearValue { color: vk::ClearColorValue { int32: spec.clear.map(|x| x as i32) } },
                            _ => vk::ClearValue { color: vk::ClearColorValue { float32: spec.clear.map(f32::from_bits) } },
                        };
                        let color_att = [vk::RenderingAttachmentInfo::default()
                            .image_view(img.view)
                            .image_layout(att_layout)
                            .load_op(vk::AttachmentLoadOp::CLEAR)
                            .store_op(vk::AttachmentStoreOp::STORE)
                            .clear_value(clear)];
                        let rendering = vk::RenderingInfo::default().render_area(area).layer_count(layers).color_attachments(&color_att);
                        d.cmd_begin_rendering(cmd, &rendering);
                    }
                    d.cmd_end_rendering(cmd);
                    let to_gen = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(att_stage)
                        .src_access_mask(att_access)
                        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                        .old_layout(att_layout)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(img.img)
                        .subresource_range(range)];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_gen));
                } else {
                    let to_gen = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::NONE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(img.img)
                        .subresource_range(range)];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_gen));
                }
            }
            let to_general = barrier_images(vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL, transfer, compute, false);
            let mut compute_dst = vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE;
            if self.info.has_ray_query && job.set0.iter().any(|b| b.ty == vk::DescriptorType::ACCELERATION_STRUCTURE_KHR) {
                compute_dst |= vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR;
            }
            let host_to_compute = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::HOST)
                .src_access_mask(vk::AccessFlags2::HOST_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(compute_dst)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host_to_compute).image_memory_barriers(&to_general));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, owned.pipeline.expect("pipeline"));
            let layout = owned.pipeline_layout.expect("pipeline layout");
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &sets, &[]);
            match &laid {
                Some(laid) => laid.push(d, cmd, layout),
                None => d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::ALL, 0, &push),
            }
            d.cmd_dispatch(cmd, job.groups[0], job.groups[1], job.groups[2]);
            let to_src = barrier_images(vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, compute, (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_READ), true);
            let compute_to_host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&compute_to_host).image_memory_barriers(&to_src));
            for ((im, img), rb) in job.images.iter().zip(&owned.images[..job.images.len()]).zip(&readbacks) {
                if let Some(rb) = rb {
                    d.cmd_copy_image_to_buffer(cmd, img.img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, owned.buffers[*rb].buffer, &im.regions());
                }
            }
            let copy_to_host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&copy_to_host));
            d.end_command_buffer(cmd).map_err(|e| format!("end: {e:?}"))?;
        }
        let buffers = (0..job.buffers.len()).map(|i| (owned.buffers[i].ptr.cast_const(), job.buffers[i].len())).collect();
        let images = job.images.iter().zip(&readbacks).map(|(im, rb)| rb.map(|i| (owned.buffers[i].ptr.cast_const(), im.byte_len() as usize))).collect();
        Ok(CorpusRecorded { cmd, fence, buffers, images })
    }
}

#![cfg(target_os = "linux")]

use ash::vk;
use std::collections::BTreeMap;
use std::ffi::{CStr, OsStr, c_void};
use std::path::{Path, PathBuf};

const SPV_ENV: &str = "VSV_COMPILE_BENCH_SPV";
const DEVICE_ENV: &str = "VSV_COMPILE_BENCH_DEVICE";
const BENCH_ROBUST_ENV: &str = "VSV_COMPILE_BENCH_ROBUST_SSBO";
const VK_ROBUST_ENV: &str = "VSV_VK_ROBUST_SSBO_LOADS";
const BENCH_PBIN_ENV: &str = "VSV_COMPILE_BENCH_PIPELINE_BINARY";
const BENCH_DESCBUF_ENV: &str = "VSV_COMPILE_BENCH_DESC_BUF";
const BENCH_FULL_SG_ENV: &str = "VSV_COMPILE_BENCH_FULL_SUBGROUPS";
const BENCH_STRIP_ENV: &str = "VSV_COMPILE_BENCH_STRIP_EXEC_MODES";
const PUSH_BYTES: u32 = 128;
const RUNTIME_ARRAY_COUNT: u32 = 1024;
const SPIRV_MAGIC: u32 = 0x0723_0203;
const V2_MAGIC: &[u8; 4] = b"VSV2";
const VSP3_MAGIC: &[u8; 4] = b"VSP3";

const KHR_PIPELINE_BINARY_NAME: &CStr = c"VK_KHR_pipeline_binary";
const CAPTURE_DATA_BIT_KHR: u64 = 0x8000_0000;
const MAX_PIPELINE_BINARY_KEY_SIZE_KHR: usize = 32;
const STYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR: vk::StructureType = vk::StructureType::from_raw(1_000_483_000);
const STYPE_PIPELINE_BINARY_CREATE_INFO_KHR: vk::StructureType = vk::StructureType::from_raw(1_000_483_001);
const STYPE_PIPELINE_BINARY_KEY_KHR: vk::StructureType = vk::StructureType::from_raw(1_000_483_003);
const STYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR: vk::StructureType = vk::StructureType::from_raw(1_000_483_005);
const STYPE_PIPELINE_BINARY_DATA_INFO_KHR: vk::StructureType = vk::StructureType::from_raw(1_000_483_006);
const STYPE_PIPELINE_BINARY_HANDLES_INFO_KHR: vk::StructureType = vk::StructureType::from_raw(1_000_483_009);

#[repr(transparent)]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct PipelineBinaryKHR(u64);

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
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDevicePipelineBinaryFeaturesKHR {}

#[repr(C)]
#[derive(Clone, Copy)]
struct PipelineBinaryKeyKHR {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    key_size: u32,
    key: [u8; MAX_PIPELINE_BINARY_KEY_SIZE_KHR],
}

impl Default for PipelineBinaryKeyKHR {
    fn default() -> Self {
        Self {
            s_type: STYPE_PIPELINE_BINARY_KEY_KHR,
            p_next: std::ptr::null_mut(),
            key_size: 0,
            key: [0; MAX_PIPELINE_BINARY_KEY_SIZE_KHR],
        }
    }
}

#[repr(C)]
struct PipelineBinaryCreateInfoKHR {
    s_type: vk::StructureType,
    p_next: *const c_void,
    p_keys_and_data_info: *const c_void,
    pipeline: vk::Pipeline,
    p_pipeline_create_info: *const c_void,
}

#[repr(C)]
struct PipelineBinaryHandlesInfoKHR {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pipeline_binary_count: u32,
    p_pipeline_binaries: *mut PipelineBinaryKHR,
}

#[repr(C)]
struct PipelineBinaryDataInfoKHR {
    s_type: vk::StructureType,
    p_next: *const c_void,
    pipeline_binary: PipelineBinaryKHR,
}

#[repr(C)]
struct ReleaseCapturedPipelineDataInfoKHR {
    s_type: vk::StructureType,
    p_next: *const c_void,
    pipeline: vk::Pipeline,
}

type VoidFn = unsafe extern "system" fn();
type PfnCreatePipelineBinariesKHR = unsafe extern "system" fn(vk::Device, *const PipelineBinaryCreateInfoKHR, *const c_void, *mut PipelineBinaryHandlesInfoKHR) -> vk::Result;
type PfnDestroyPipelineBinaryKHR = unsafe extern "system" fn(vk::Device, PipelineBinaryKHR, *const c_void);
type PfnGetPipelineBinaryDataKHR = unsafe extern "system" fn(vk::Device, *const PipelineBinaryDataInfoKHR, *mut PipelineBinaryKeyKHR, *mut usize, *mut c_void) -> vk::Result;
type PfnReleaseCapturedPipelineDataKHR = unsafe extern "system" fn(vk::Device, *const ReleaseCapturedPipelineDataInfoKHR, *const c_void) -> vk::Result;

#[derive(Clone, Copy)]
struct PipelineBinaryFns {
    create: PfnCreatePipelineBinariesKHR,
    destroy: PfnDestroyPipelineBinaryKHR,
    get_data: PfnGetPipelineBinaryDataKHR,
    release: PfnReleaseCapturedPipelineDataKHR,
}

impl PipelineBinaryFns {
    fn load(instance: &ash::Instance, device: vk::Device) -> Option<Self> {
        let get = |name: &CStr| unsafe { instance.get_device_proc_addr(device, name.as_ptr()) };
        Some(Self {
            create: unsafe { std::mem::transmute::<VoidFn, PfnCreatePipelineBinariesKHR>(get(c"vkCreatePipelineBinariesKHR")?) },
            destroy: unsafe { std::mem::transmute::<VoidFn, PfnDestroyPipelineBinaryKHR>(get(c"vkDestroyPipelineBinaryKHR")?) },
            get_data: unsafe { std::mem::transmute::<VoidFn, PfnGetPipelineBinaryDataKHR>(get(c"vkGetPipelineBinaryDataKHR")?) },
            release: unsafe { std::mem::transmute::<VoidFn, PfnReleaseCapturedPipelineDataKHR>(get(c"vkReleaseCapturedPipelineDataKHR")?) },
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StripModes {
    maximal: bool,
    float_controls: bool,
    nonuniform: bool,
}

impl StripModes {
    fn parse(raw: Option<&str>) -> Result<Self, String> {
        let mut out = Self::default();
        let Some(raw) = raw else { return Ok(out) };
        for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            match tok.to_ascii_lowercase().as_str() {
                "none" | "off" | "0" => {}
                "maximal" | "reconvergence" => out.maximal = true,
                "float_controls" | "float" | "fp" => out.float_controls = true,
                "nonuniform" | "nu" => out.nonuniform = true,
                "all" => {
                    out.maximal = true;
                    out.float_controls = true;
                    out.nonuniform = true;
                }
                other => return Err(format!("{BENCH_STRIP_ENV}: unknown token {other:?} (expected maximal,float_controls,nonuniform,all,none)")),
            }
        }
        Ok(out)
    }

    fn label(self) -> String {
        let mut parts = Vec::new();
        if self.maximal {
            parts.push("maximal");
        }
        if self.float_controls {
            parts.push("float_controls");
        }
        if self.nonuniform {
            parts.push("nonuniform");
        }
        if parts.is_empty() { "none".into() } else { parts.join("+") }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StripCounts {
    maximal: usize,
    float_controls: usize,
    nonuniform: usize,
}

fn decode_spv_string(ops: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(ops.len() * 4);
    for &w in ops {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn strip_spirv_modes(words: &[u32], strip: StripModes) -> (Vec<u32>, StripCounts) {
    if !strip.maximal && !strip.float_controls && !strip.nonuniform {
        return (words.to_vec(), StripCounts::default());
    }
    let mut out = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..5]);
    let mut counts = StripCounts::default();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xffff) as u16;
        let ops = &words[i + 1..i + wc];
        let drop_inst = match op {
            16 if strip.maximal && ops.get(1) == Some(&6023) => {
                counts.maximal += 1;
                true
            }
            10 if strip.maximal && decode_spv_string(ops) == "SPV_KHR_maximal_reconvergence" => {
                counts.maximal += 1;
                true
            }
            16 if strip.float_controls && matches!(ops.get(1), Some(4459 | 4461 | 4462)) => {
                counts.float_controls += 1;
                true
            }
            17 if strip.float_controls && matches!(ops.first(), Some(4464 | 4466 | 4467)) => {
                counts.float_controls += 1;
                true
            }
            71 if strip.nonuniform && ops.get(1) == Some(&5300) => {
                counts.nonuniform += 1;
                true
            }
            _ => false,
        };
        if !drop_inst {
            out.extend_from_slice(&words[i..i + wc]);
        }
        i += wc;
    }
    (out, counts)
}

fn extract_spirv_words(bytes: &[u8]) -> Result<Vec<u32>, String> {
    let spv_slice = if bytes.len() >= 8 && &bytes[..4] == V2_MAGIC {
        let hlen = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        let body = bytes.get(8 + hlen..).ok_or_else(|| "truncated VSV2 header".to_string())?;
        if body.len() < 12 || &body[..4] != VSP3_MAGIC {
            return Err("invalid VSV2 body magic (expected VSP3)".into());
        }
        let nwords = u32::from_le_bytes([body[8], body[9], body[10], body[11]]) as usize;
        let byte_len = nwords.checked_mul(4).ok_or_else(|| "VSP3 word count overflow".to_string())?;
        body.get(12..12 + byte_len).ok_or_else(|| "truncated VSP3 SPIR-V payload".to_string())?
    } else {
        if bytes.len() < 20 || bytes.len() % 4 != 0 {
            return Err(format!("invalid SPIR-V byte length {}", bytes.len()));
        }
        bytes
    };
    let words: Vec<u32> = spv_slice.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return Err(format!("invalid SPIR-V magic {:#010x}", words.first().copied().unwrap_or(0)));
    }
    Ok(words)
}

#[derive(Clone, Copy, Debug)]
struct BenchConfig {
    robust_ssbo: bool,
    pipeline_binary: bool,
    desc_buf: bool,
    full_subgroups: bool,
    strip: StripModes,
}

fn proc_kib(key: &str) -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .find_map(|l| l.strip_prefix(key))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse().ok())
        .unwrap_or(0)
}

#[derive(Clone, Copy, Debug)]
struct RusageSnapshot {
    cpu_ms: f64,
    nivcsw: i64,
    majflt: i64,
}

fn rusage_now() -> RusageSnapshot {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let tv = |t: libc::timeval| t.tv_sec as f64 * 1e3 + t.tv_usec as f64 / 1e3;
    RusageSnapshot {
        cpu_ms: tv(ru.ru_utime) + tv(ru.ru_stime),
        nivcsw: ru.ru_nivcsw as i64,
        majflt: ru.ru_majflt as i64,
    }
}

fn parse_bool_env(name: &str, raw: &str) -> Result<bool, String> {
    let t = raw.trim();
    if t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on") || t.eq_ignore_ascii_case("yes") {
        Ok(true)
    } else if t == "0"
        || t.eq_ignore_ascii_case("false")
        || t.eq_ignore_ascii_case("off")
        || t.eq_ignore_ascii_case("no")
    {
        Ok(false)
    } else {
        Err(format!("{name}: invalid boolean {raw:?} (expected 0/1/off/on/false/true)"))
    }
}

fn want_robust_ssbo(bench_env: Option<&str>, vk_env: Option<&str>) -> Result<bool, String> {
    if let Some(v) = bench_env {
        return parse_bool_env(BENCH_ROBUST_ENV, v);
    }
    if let Some(v) = vk_env {
        return parse_bool_env(VK_ROBUST_ENV, v);
    }
    Ok(true)
}

fn parse_spv_paths(raw: Option<&OsStr>) -> Result<Vec<PathBuf>, String> {
    let raw = raw.ok_or_else(|| format!("{SPV_ENV} is unset; pass a colon-separated list of .spv paths"))?;
    let s = raw.to_string_lossy();
    let paths: Vec<PathBuf> = s.split(':').filter(|p| !p.is_empty()).map(PathBuf::from).collect();
    if paths.is_empty() {
        return Err(format!("{SPV_ENV} is empty; pass at least one .spv path"));
    }
    for p in &paths {
        let meta = std::fs::metadata(p).map_err(|e| format!("{SPV_ENV}: {}: {e}", p.display()))?;
        if !meta.is_file() {
            return Err(format!("{SPV_ENV}: {} is not a regular file", p.display()));
        }
        let bytes = std::fs::read(p).map_err(|e| format!("{SPV_ENV}: {}: {e}", p.display()))?;
        extract_spirv_words(&bytes).map_err(|e| format!("{SPV_ENV}: {}: {e}", p.display()))?;
    }
    Ok(paths)
}

#[derive(Clone, Copy, Debug, Default)]
struct BenchD3Facts {
    has_pipeline_robustness_ext: bool,
    pipeline_robustness_supported: bool,
    has_robustness2_ext: bool,
    robust_buffer_access2_supported: bool,
    null_descriptor_supported: bool,
    robust_storage_buffer_access_size_alignment: vk::DeviceSize,
    robust_buffer_access_update_after_bind: bool,
}

// Storage-buffer and storage-texel UAB are always enabled on the bench device, so VUID-10636 requires robustBufferAccessUpdateAfterBind.
fn admit_bench_d3(f: &BenchD3Facts) -> Result<(), &'static str> {
    if !f.has_pipeline_robustness_ext || !f.pipeline_robustness_supported {
        return Err("missing VK_EXT_pipeline_robustness / pipelineRobustness");
    }
    if !f.has_robustness2_ext || !f.robust_buffer_access2_supported {
        return Err("missing VK_EXT_robustness2 / robustBufferAccess2");
    }
    if !f.null_descriptor_supported {
        return Err("missing VK_EXT_robustness2 nullDescriptor");
    }
    let align = f.robust_storage_buffer_access_size_alignment;
    if align == 0 || align > 4 {
        return Err("robustStorageBufferAccessSizeAlignment not in 1..=4");
    }
    if !f.robust_buffer_access_update_after_bind {
        return Err("robustBufferAccessUpdateAfterBind is false with storage UAB (VUID-10636)");
    }
    Ok(())
}

fn pipeline_robustness_ssbo2_info() -> vk::PipelineRobustnessCreateInfoEXT<'static> {
    vk::PipelineRobustnessCreateInfoEXT::default()
        .storage_buffers(vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2)
        .uniform_buffers(vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT)
        .vertex_inputs(vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT)
        .images(vk::PipelineRobustnessImageBehaviorEXT::DEVICE_DEFAULT)
}

fn has_ext(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter().any(|e| e.extension_name_as_c_str().ok() == Some(name))
}

struct Decl {
    set: u32,
    binding: u32,
    ty: vk::DescriptorType,
    count: u32,
}

/// Descriptor set layouts derived from the module's own `DescriptorSet`/`Binding` decorations.
fn module_bindings(words: &[u32]) -> Vec<Decl> {
    let mut ops: Vec<(u16, &[u32])> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        ops.push(((words[i] & 0xffff) as u16, &words[i + 1..i + n]));
        i += n;
    }
    let mut set_of = BTreeMap::new();
    let mut bind_of = BTreeMap::new();
    let mut buffer_block = std::collections::BTreeSet::new();
    let mut ty_op: BTreeMap<u32, (u16, Vec<u32>)> = BTreeMap::new();
    let mut vars = Vec::new();
    let mut consts = BTreeMap::new();
    for (op, a) in &ops {
        match op {
            71 if a[1] == 34 => drop(set_of.insert(a[0], a[2])),
            71 if a[1] == 33 => drop(bind_of.insert(a[0], a[2])),
            71 if a[1] == 3 => drop(buffer_block.insert(a[0])),
            25 | 26 | 27 | 28 | 29 | 30 | 32 | 5341 => drop(ty_op.insert(a[0], (*op, a[1..].to_vec()))),
            43 => drop(consts.insert(a[1], a[2])),
            59 => vars.push((a[1], a[0], a[2])),
            _ => {}
        }
    }
    let mut out = Vec::new();
    for (var, ptr_ty, storage) in vars {
        let (Some(&set), Some(&binding)) = (set_of.get(&var), bind_of.get(&var)) else { continue };
        let mut t = ty_op[&ptr_ty].1[1];
        let mut count = 1;
        while let Some((op, a)) = ty_op.get(&t) {
            match op {
                28 => {
                    count *= consts.get(&a[1]).copied().unwrap_or(1);
                    t = a[0];
                }
                29 => {
                    count = RUNTIME_ARRAY_COUNT;
                    t = a[0];
                }
                _ => break,
            }
        }
        let (op, a) = &ty_op[&t];
        let ty = match op {
            26 => vk::DescriptorType::SAMPLER,
            27 => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            5341 => vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
            25 => {
                let buf = a[2] == 5;
                match (a[5], buf) {
                    (2, true) => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                    (2, false) => vk::DescriptorType::STORAGE_IMAGE,
                    (_, true) => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                    (_, false) => vk::DescriptorType::SAMPLED_IMAGE,
                }
            }
            30 if storage == 12 || buffer_block.contains(&t) => vk::DescriptorType::STORAGE_BUFFER,
            30 => vk::DescriptorType::UNIFORM_BUFFER,
            other => panic!("var %{var}: unsupported descriptor type op {other}"),
        };
        out.push(Decl { set, binding, ty, count });
    }
    out
}

struct Gpu {
    instance: ash::Instance,
    device: ash::Device,
    exec: ash::khr::pipeline_executable_properties::Device,
    pbin: Option<PipelineBinaryFns>,
    cfg: BenchConfig,
}

fn open_gpu(entry: &ash::Entry, want: &str, cfg: BenchConfig) -> (Gpu, String) {
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }.expect("instance");
    let pd = unsafe { instance.enumerate_physical_devices() }
        .expect("devices")
        .into_iter()
        .find(|&pd| {
            let p = unsafe { instance.get_physical_device_properties(pd) };
            unsafe { CStr::from_ptr(p.device_name.as_ptr()) }.to_string_lossy().contains(want)
        })
        .unwrap_or_else(|| panic!("no physical device matching {want:?}"));
    let props = unsafe { instance.get_physical_device_properties(pd) };
    let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy().into_owned();
    let avail_exts = unsafe { instance.enumerate_device_extension_properties(pd) }.expect("device extensions");
    let has_pipeline_robustness_ext = has_ext(&avail_exts, vk::EXT_PIPELINE_ROBUSTNESS_NAME);
    let has_robustness2_ext = has_ext(&avail_exts, vk::EXT_ROBUSTNESS2_NAME);
    let has_desc_buf_ext = has_ext(&avail_exts, vk::EXT_DESCRIPTOR_BUFFER_NAME);
    let has_accel_ext = has_ext(&avail_exts, vk::KHR_ACCELERATION_STRUCTURE_NAME)
        && has_ext(&avail_exts, vk::KHR_DEFERRED_HOST_OPERATIONS_NAME);
    let has_ray_query_ext = has_accel_ext && has_ext(&avail_exts, vk::KHR_RAY_QUERY_NAME);
    let has_maint5_ext = has_ext(&avail_exts, vk::KHR_MAINTENANCE5_NAME);
    let has_pbin_ext = has_ext(&avail_exts, KHR_PIPELINE_BINARY_NAME);
    let has_deriv_ext = has_ext(&avail_exts, c"VK_KHR_compute_shader_derivatives");
    let has_reconv_ext = has_ext(&avail_exts, c"VK_KHR_shader_maximal_reconvergence");

    let mut q_v11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut q_v12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut q_v13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut q_pr = vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default();
    let mut q_r2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
    let mut q_deriv = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
    let mut q_reconv = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
    let mut q_desc_buf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
    let mut q_accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
    let mut q_ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
    let mut q_maint5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
    let mut q_pbin = PhysicalDevicePipelineBinaryFeaturesKHR::default();
    let q_core = {
        let mut q_feats = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut q_v11)
            .push_next(&mut q_v12)
            .push_next(&mut q_v13);
        if has_pipeline_robustness_ext {
            q_feats = q_feats.push_next(&mut q_pr);
        }
        if has_robustness2_ext {
            q_feats = q_feats.push_next(&mut q_r2);
        }
        if has_deriv_ext {
            q_feats = q_feats.push_next(&mut q_deriv);
        }
        if has_reconv_ext {
            q_feats = q_feats.push_next(&mut q_reconv);
        }
        if has_desc_buf_ext {
            q_feats = q_feats.push_next(&mut q_desc_buf);
        }
        if has_accel_ext {
            q_feats = q_feats.push_next(&mut q_accel);
        }
        if has_ray_query_ext {
            q_feats = q_feats.push_next(&mut q_ray_query);
        }
        if has_maint5_ext {
            q_feats = q_feats.push_next(&mut q_maint5);
        }
        if has_pbin_ext {
            q_feats = q_feats.push_next(&mut q_pbin);
        }
        unsafe { instance.get_physical_device_features2(pd, &mut q_feats) };
        q_feats.features
    };

    let mut r2_props = vk::PhysicalDeviceRobustness2PropertiesEXT::default();
    let mut desc_idx_props = vk::PhysicalDeviceDescriptorIndexingProperties::default();
    let mut q_props = vk::PhysicalDeviceProperties2::default().push_next(&mut desc_idx_props);
    if has_robustness2_ext {
        q_props = q_props.push_next(&mut r2_props);
    }
    unsafe { instance.get_physical_device_properties2(pd, &mut q_props) };
    if cfg.robust_ssbo {
        let facts = BenchD3Facts {
            has_pipeline_robustness_ext,
            pipeline_robustness_supported: q_pr.pipeline_robustness == vk::TRUE,
            has_robustness2_ext,
            robust_buffer_access2_supported: q_r2.robust_buffer_access2 == vk::TRUE,
            null_descriptor_supported: q_r2.null_descriptor == vk::TRUE,
            robust_storage_buffer_access_size_alignment: r2_props.robust_storage_buffer_access_size_alignment,
            robust_buffer_access_update_after_bind: desc_idx_props.robust_buffer_access_update_after_bind == vk::TRUE,
        };
        admit_bench_d3(&facts)
            .unwrap_or_else(|why| panic!("{name}: D3 pipeline robustness requested but unavailable: {why}"));
    }
    if cfg.desc_buf && (!has_desc_buf_ext || q_desc_buf.descriptor_buffer != vk::TRUE) {
        panic!("{name}: VK_EXT_descriptor_buffer requested but unavailable");
    }
    if cfg.pipeline_binary && (!has_pbin_ext || q_pbin.pipeline_binaries != vk::TRUE || !has_maint5_ext || q_maint5.maintenance5 != vk::TRUE) {
        panic!("{name}: VK_KHR_pipeline_binary + VK_KHR_maintenance5 requested but unavailable");
    }

    let qf = unsafe { instance.get_physical_device_queue_family_properties(pd) }
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .expect("compute queue") as u32;
    let prio = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio)];
    let mut exts = vec![c"VK_KHR_pipeline_executable_properties".as_ptr()];
    if has_deriv_ext {
        exts.push(c"VK_KHR_compute_shader_derivatives".as_ptr());
    }
    if has_reconv_ext {
        exts.push(c"VK_KHR_shader_maximal_reconvergence".as_ptr());
    }
    if cfg.robust_ssbo {
        exts.push(vk::EXT_PIPELINE_ROBUSTNESS_NAME.as_ptr());
        exts.push(vk::EXT_ROBUSTNESS2_NAME.as_ptr());
    }
    if cfg.desc_buf {
        exts.push(vk::EXT_DESCRIPTOR_BUFFER_NAME.as_ptr());
    }
    if has_accel_ext {
        exts.push(vk::KHR_ACCELERATION_STRUCTURE_NAME.as_ptr());
        exts.push(vk::KHR_DEFERRED_HOST_OPERATIONS_NAME.as_ptr());
    }
    if has_ray_query_ext {
        exts.push(vk::KHR_RAY_QUERY_NAME.as_ptr());
    }
    if cfg.pipeline_binary {
        exts.push(vk::KHR_MAINTENANCE5_NAME.as_ptr());
        exts.push(KHR_PIPELINE_BINARY_NAME.as_ptr());
    }

    let mut exec_feat = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
    let mut deriv = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default()
        .compute_derivative_group_quads(q_deriv.compute_derivative_group_quads == vk::TRUE)
        .compute_derivative_group_linear(q_deriv.compute_derivative_group_linear == vk::TRUE);
    let mut reconv = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default()
        .shader_maximal_reconvergence(q_reconv.shader_maximal_reconvergence == vk::TRUE);
    let mut pr_feat = vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default().pipeline_robustness(true);
    let mut r2_feat = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
        .robust_buffer_access2(false)
        .robust_image_access2(false)
        .null_descriptor(true);
    let mut desc_buf_feat = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default().descriptor_buffer(true);
    let mut accel_feat = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
        .acceleration_structure(q_accel.acceleration_structure == vk::TRUE)
        .descriptor_binding_acceleration_structure_update_after_bind(
            q_accel.descriptor_binding_acceleration_structure_update_after_bind == vk::TRUE,
        );
    let mut ray_query_feat = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(q_ray_query.ray_query == vk::TRUE);
    let mut maint5_feat = vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);
    let mut pbin_feat = PhysicalDevicePipelineBinaryFeaturesKHR {
        pipeline_binaries: vk::TRUE,
        ..Default::default()
    };
    let mut v11 = vk::PhysicalDeviceVulkan11Features::default()
        .storage_buffer16_bit_access(q_v11.storage_buffer16_bit_access == vk::TRUE)
        .uniform_and_storage_buffer16_bit_access(q_v11.uniform_and_storage_buffer16_bit_access == vk::TRUE);
    let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
        .buffer_device_address(true)
        .scalar_block_layout(q_v12.scalar_block_layout == vk::TRUE)
        .shader_float16(q_v12.shader_float16 == vk::TRUE)
        .shader_int8(q_v12.shader_int8 == vk::TRUE)
        .storage_buffer8_bit_access(q_v12.storage_buffer8_bit_access == vk::TRUE)
        .uniform_and_storage_buffer8_bit_access(q_v12.uniform_and_storage_buffer8_bit_access == vk::TRUE)
        .runtime_descriptor_array(true)
        .shader_sampled_image_array_non_uniform_indexing(true)
        .shader_storage_buffer_array_non_uniform_indexing(true)
        .shader_storage_image_array_non_uniform_indexing(true)
        .shader_uniform_texel_buffer_array_non_uniform_indexing(true)
        .shader_storage_texel_buffer_array_non_uniform_indexing(true)
        .shader_uniform_buffer_array_non_uniform_indexing(q_v12.shader_uniform_buffer_array_non_uniform_indexing == vk::TRUE)
        .descriptor_binding_partially_bound(true)
        .descriptor_binding_update_unused_while_pending(true)
        .descriptor_binding_sampled_image_update_after_bind(true)
        .descriptor_binding_storage_image_update_after_bind(true)
        .descriptor_binding_storage_buffer_update_after_bind(true)
        .descriptor_binding_uniform_texel_buffer_update_after_bind(true)
        .descriptor_binding_storage_texel_buffer_update_after_bind(true)
        .descriptor_binding_uniform_buffer_update_after_bind(q_v12.descriptor_binding_uniform_buffer_update_after_bind == vk::TRUE);
    let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
        .subgroup_size_control(true)
        .compute_full_subgroups(true)
        .maintenance4(q_v13.maintenance4 == vk::TRUE)
        .shader_zero_initialize_workgroup_memory(q_v13.shader_zero_initialize_workgroup_memory == vk::TRUE);
    let core = vk::PhysicalDeviceFeatures::default()
        .shader_int64(q_core.shader_int64 == vk::TRUE)
        .shader_int16(q_core.shader_int16 == vk::TRUE)
        .shader_float64(q_core.shader_float64 == vk::TRUE)
        .shader_storage_image_read_without_format(q_core.shader_storage_image_read_without_format == vk::TRUE)
        .shader_storage_image_write_without_format(q_core.shader_storage_image_write_without_format == vk::TRUE)
        .shader_storage_image_extended_formats(q_core.shader_storage_image_extended_formats == vk::TRUE)
        .shader_image_gather_extended(q_core.shader_image_gather_extended == vk::TRUE)
        .shader_sampled_image_array_dynamic_indexing(q_core.shader_sampled_image_array_dynamic_indexing == vk::TRUE)
        .shader_storage_buffer_array_dynamic_indexing(q_core.shader_storage_buffer_array_dynamic_indexing == vk::TRUE)
        .shader_storage_image_array_dynamic_indexing(q_core.shader_storage_image_array_dynamic_indexing == vk::TRUE)
        .shader_uniform_buffer_array_dynamic_indexing(q_core.shader_uniform_buffer_array_dynamic_indexing == vk::TRUE);
    let mut feats = vk::PhysicalDeviceFeatures2::default()
        .features(core)
        .push_next(&mut v11)
        .push_next(&mut v12)
        .push_next(&mut v13)
        .push_next(&mut exec_feat);
    if has_deriv_ext {
        feats = feats.push_next(&mut deriv);
    }
    if has_reconv_ext {
        feats = feats.push_next(&mut reconv);
    }
    if cfg.robust_ssbo {
        feats = feats.push_next(&mut pr_feat).push_next(&mut r2_feat);
    }
    if cfg.desc_buf {
        feats = feats.push_next(&mut desc_buf_feat);
    }
    if has_accel_ext {
        feats = feats.push_next(&mut accel_feat);
    }
    if has_ray_query_ext {
        feats = feats.push_next(&mut ray_query_feat);
    }
    if cfg.pipeline_binary {
        feats = feats.push_next(&mut maint5_feat);
    }
    let mut info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .enabled_extension_names(&exts)
        .push_next(&mut feats);
    if cfg.pipeline_binary {
        info = info.push_next(&mut pbin_feat);
    }
    let device = unsafe { instance.create_device(pd, &info, None) }.expect("create_device");
    let exec = ash::khr::pipeline_executable_properties::Device::new(&instance, &device);
    let pbin = cfg.pipeline_binary.then(|| PipelineBinaryFns::load(&instance, device.handle()).expect("load VK_KHR_pipeline_binary fns"));
    (Gpu { instance, device, exec, pbin, cfg }, name)
}

fn cstr(a: &[std::os::raw::c_char]) -> String {
    unsafe { CStr::from_ptr(a.as_ptr()) }.to_string_lossy().into_owned()
}

fn capture_pipeline_binaries(device: vk::Device, fns: &PipelineBinaryFns, pipeline: vk::Pipeline) -> (usize, usize) {
    let info = PipelineBinaryCreateInfoKHR {
        s_type: STYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
        p_next: std::ptr::null(),
        p_keys_and_data_info: std::ptr::null(),
        pipeline,
        p_pipeline_create_info: std::ptr::null(),
    };
    let mut handles_info = PipelineBinaryHandlesInfoKHR {
        s_type: STYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
        p_next: std::ptr::null_mut(),
        pipeline_binary_count: 0,
        p_pipeline_binaries: std::ptr::null_mut(),
    };
    let res = unsafe { (fns.create)(device, &info, std::ptr::null(), &mut handles_info) };
    assert_eq!(res, vk::Result::SUCCESS, "vkCreatePipelineBinariesKHR count failed: {res:?}");
    let count = handles_info.pipeline_binary_count as usize;
    let mut handles = vec![PipelineBinaryKHR::default(); count];
    handles_info.p_pipeline_binaries = handles.as_mut_ptr();
    let res = unsafe { (fns.create)(device, &info, std::ptr::null(), &mut handles_info) };
    assert_eq!(res, vk::Result::SUCCESS, "vkCreatePipelineBinariesKHR capture failed: {res:?}");
    let mut total_bytes = 0usize;
    for &h in &handles {
        let di = PipelineBinaryDataInfoKHR {
            s_type: STYPE_PIPELINE_BINARY_DATA_INFO_KHR,
            p_next: std::ptr::null(),
            pipeline_binary: h,
        };
        let mut key = PipelineBinaryKeyKHR::default();
        let mut size = 0usize;
        let r0 = unsafe { (fns.get_data)(device, &di, &mut key, &mut size, std::ptr::null_mut()) };
        assert_eq!(r0, vk::Result::SUCCESS, "vkGetPipelineBinaryDataKHR size failed: {r0:?}");
        let mut buf = vec![0u8; size];
        let r1 = unsafe { (fns.get_data)(device, &di, &mut key, &mut size, buf.as_mut_ptr().cast()) };
        assert_eq!(r1, vk::Result::SUCCESS, "vkGetPipelineBinaryDataKHR read failed: {r1:?}");
        total_bytes += size;
        unsafe { (fns.destroy)(device, h, std::ptr::null()) };
    }
    let rel = ReleaseCapturedPipelineDataInfoKHR {
        s_type: STYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR,
        p_next: std::ptr::null(),
        pipeline,
    };
    let _ = unsafe { (fns.release)(device, &rel, std::ptr::null()) };
    (count, total_bytes)
}

fn compile_one(gpu: &Gpu, path: &Path) {
    let raw_bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let raw_words = extract_spirv_words(&raw_bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let (words, stripped) = strip_spirv_modes(&raw_words, gpu.cfg.strip);
    let spv_bytes = words.len() * 4;
    let d = &gpu.device;
    let decls = module_bindings(&words);
    let mut by_set: BTreeMap<u32, BTreeMap<u32, (vk::DescriptorType, u32)>> = BTreeMap::new();
    for decl in &decls {
        let e = by_set.entry(decl.set).or_default().entry(decl.binding).or_insert((decl.ty, decl.count));
        e.1 = e.1.max(decl.count);
    }
    let max_set = by_set.keys().next_back().copied().unwrap_or(0);
    let mut layouts = Vec::new();
    for s in 0..=max_set {
        let bindings: Vec<_> = by_set
            .get(&s)
            .into_iter()
            .flatten()
            .map(|(&b, &(ty, count))| vk::DescriptorSetLayoutBinding::default().binding(b).descriptor_type(ty).descriptor_count(count).stage_flags(vk::ShaderStageFlags::COMPUTE))
            .collect();
        let (layout_flags, bind_flag) = if gpu.cfg.desc_buf {
            (vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT, vk::DescriptorBindingFlags::PARTIALLY_BOUND)
        } else {
            (vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL, vk::DescriptorBindingFlags::UPDATE_AFTER_BIND | vk::DescriptorBindingFlags::PARTIALLY_BOUND)
        };
        let flags = vec![bind_flag; bindings.len()];
        let mut fi = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let info = vk::DescriptorSetLayoutCreateInfo::default().flags(layout_flags).bindings(&bindings).push_next(&mut fi);
        layouts.push(unsafe { d.create_descriptor_set_layout(&info, None) }.expect("set layout"));
    }
    let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).size(PUSH_BYTES)];
    let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&push), None) }.expect("pipeline layout");
    let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }.expect("shader module");
    let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    if gpu.cfg.full_subgroups {
        stage = stage
            .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
            .push_next(&mut req);
    }
    let mut base_flags = vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR | vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR;
    if gpu.cfg.desc_buf {
        base_flags |= vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT;
    }
    let mut flags2 = gpu.pbin.map(|_| {
        vk::PipelineCreateFlags2CreateInfoKHR::default()
            .flags(vk::PipelineCreateFlags2KHR::from_raw(u64::from(base_flags.as_raw()) | CAPTURE_DATA_BIT_KHR))
    });
    let mut robustness = gpu.cfg.robust_ssbo.then(pipeline_robustness_ssbo2_info);
    let mut info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    if let Some(f2) = flags2.as_mut() {
        info = info.push_next(f2);
    } else {
        info = info.flags(base_flags);
    }
    if let Some(rob) = robustness.as_mut() {
        info = info.push_next(rob);
    }

    let rss0 = proc_kib("VmRSS:");
    let (ru0, t0) = (rusage_now(), std::time::Instant::now());
    let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
    let wall = t0.elapsed().as_secs_f64() * 1e3;
    let ru1 = rusage_now();
    let cpu = ru1.cpu_ms - ru0.cpu_ms;
    let ru_nivcsw = (ru1.nivcsw - ru0.nivcsw).max(0);
    let ru_majflt = (ru1.majflt - ru0.majflt).max(0);
    let pipeline = made.unwrap_or_else(|(_, e)| panic!("{}: create_compute_pipelines: {e:?}", path.display()))[0];
    let (pbin_ms, pbin_cpu_ms, pbin_count, pbin_bytes) = if let Some(fns) = gpu.pbin.as_ref() {
        let (pru0, pt0) = (rusage_now(), std::time::Instant::now());
        let (cnt, bytes) = capture_pipeline_binaries(d.handle(), fns, pipeline);
        let pms = pt0.elapsed().as_secs_f64() * 1e3;
        let pru1 = rusage_now();
        (pms, pru1.cpu_ms - pru0.cpu_ms, cnt, bytes)
    } else {
        (0.0, 0.0, 0, 0)
    };
    let hwm = proc_kib("VmHWM:");
    let rss_peak_delta_mib = hwm.saturating_sub(rss0) as f64 / 1024.0;
    let (d3_state, ssbo_behavior) = if gpu.cfg.robust_ssbo {
        ("on", "ROBUST_BUFFER_ACCESS_2")
    } else {
        ("off", "DEVICE_DEFAULT")
    };
    println!(
        "BENCH path={} spv_bytes={} bindings={} wall_ms={wall:.0} cpu_ms={cpu:.0} pbin_ms={pbin_ms:.1} pbin_cpu_ms={pbin_cpu_ms:.1} pbin_count={pbin_count} pbin_bytes={pbin_bytes} rss_peak_delta_mib={rss_peak_delta_mib:.0} ru_nivcsw={ru_nivcsw} ru_majflt={ru_majflt} pipeline_robustness_ssbo2={d3_state} storageBuffers={ssbo_behavior} desc_buf={} full_sg={} strip={} stripped=({},{},{})",
        path.display(),
        spv_bytes,
        decls.len(),
        if gpu.cfg.desc_buf { "on" } else { "off" },
        if gpu.cfg.full_subgroups { "on" } else { "off" },
        gpu.cfg.strip.label(),
        stripped.maximal,
        stripped.float_controls,
        stripped.nonuniform,
    );

    let execs = unsafe { gpu.exec.get_pipeline_executable_properties(&vk::PipelineInfoKHR::default().pipeline(pipeline)) }.expect("executable props");
    for (i, e) in execs.iter().enumerate() {
        let ei = vk::PipelineExecutableInfoKHR::default().pipeline(pipeline).executable_index(i as u32);
        let stats = unsafe { gpu.exec.get_pipeline_executable_statistics(&ei) }.expect("stats");
        let mut line = format!("BENCH_EXEC name={} subgroup={}", cstr(&e.name), e.subgroup_size);
        for s in &stats {
            let v = match s.format {
                vk::PipelineExecutableStatisticFormatKHR::UINT64 => unsafe { s.value.u64 }.to_string(),
                vk::PipelineExecutableStatisticFormatKHR::INT64 => unsafe { s.value.i64 }.to_string(),
                vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => unsafe { s.value.f64 }.to_string(),
                _ => unsafe { s.value.b32 }.to_string(),
            };
            line.push_str(&format!(" [{}={v}]", cstr(&s.name)));
        }
        let irs = unsafe { gpu.exec.get_pipeline_executable_internal_representations(&ei) }.expect("irs");
        for ir in &irs {
            line.push_str(&format!(" <{} text={} bytes={}>", cstr(&ir.name), ir.is_text == vk::TRUE, ir.data_size));
        }
        println!("{line}");
    }
    unsafe {
        d.destroy_pipeline(pipeline, None);
        d.destroy_shader_module(module, None);
        d.destroy_pipeline_layout(layout, None);
        for l in layouts {
            d.destroy_descriptor_set_layout(l, None);
        }
    }
}

/// Compile each `VSV_COMPILE_BENCH_SPV` module (colon-separated, raw `.spv` or `VSV2` cache blob) as a compute pipeline on `VSV_COMPILE_BENCH_DEVICE` (default "NVIDIA").
/// Run with `__GL_SHADER_DISK_CACHE=0` and one module per process for a clean RSS delta.
#[test]
#[ignore = "needs a GPU; set VSV_COMPILE_BENCH_SPV"]
fn nv_compute_compile_bench() {
    let paths = parse_spv_paths(std::env::var_os(SPV_ENV).as_deref()).unwrap_or_else(|e| panic!("{e}"));
    let robust_ssbo = want_robust_ssbo(
        std::env::var(BENCH_ROBUST_ENV).ok().as_deref(),
        std::env::var(VK_ROBUST_ENV).ok().as_deref(),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let pipeline_binary = match std::env::var(BENCH_PBIN_ENV).ok().as_deref() {
        Some(v) => parse_bool_env(BENCH_PBIN_ENV, v).unwrap_or_else(|e| panic!("{e}")),
        None => false,
    };
    let desc_buf = match std::env::var(BENCH_DESCBUF_ENV).ok().as_deref() {
        Some(v) => parse_bool_env(BENCH_DESCBUF_ENV, v).unwrap_or_else(|e| panic!("{e}")),
        None => false,
    };
    let full_subgroups = match std::env::var(BENCH_FULL_SG_ENV).ok().as_deref() {
        Some(v) => parse_bool_env(BENCH_FULL_SG_ENV, v).unwrap_or_else(|e| panic!("{e}")),
        None => true,
    };
    let strip = StripModes::parse(std::env::var(BENCH_STRIP_ENV).ok().as_deref()).unwrap_or_else(|e| panic!("{e}"));
    let cfg = BenchConfig { robust_ssbo, pipeline_binary, desc_buf, full_subgroups, strip };
    let want = std::env::var(DEVICE_ENV).unwrap_or_else(|_| "NVIDIA".into());
    let entry = unsafe { ash::Entry::load() }.expect("vulkan loader");
    let (gpu, name) = open_gpu(&entry, &want, cfg);
    let (d3_state, ssbo_behavior) = if gpu.cfg.robust_ssbo {
        ("on", "ROBUST_BUFFER_ACCESS_2")
    } else {
        ("off", "DEVICE_DEFAULT")
    };
    println!(
        "BENCH_DEVICE {name} pipeline_robustness_ssbo2={d3_state} storageBuffers={ssbo_behavior} pbin={} desc_buf={} full_sg={} strip={}",
        if gpu.cfg.pipeline_binary { "on" } else { "off" },
        if gpu.cfg.desc_buf { "on" } else { "off" },
        if gpu.cfg.full_subgroups { "on" } else { "off" },
        gpu.cfg.strip.label(),
    );
    for p in &paths {
        compile_one(&gpu, p);
    }
    unsafe {
        gpu.device.destroy_device(None);
        gpu.instance.destroy_instance(None);
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn spv_path_list_fails_closed_when_unset_empty_or_invalid() {
        assert!(parse_spv_paths(None).unwrap_err().contains("unset"));
        assert!(parse_spv_paths(Some(OsStr::new(""))).unwrap_err().contains("empty"));
        assert!(parse_spv_paths(Some(OsStr::new(":::"))).unwrap_err().contains("empty"));
        assert!(parse_spv_paths(Some(OsStr::new("/nonexistent/bench_missing.spv"))).is_err());

        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let empty = std::env::temp_dir().join(format!("nv_bench_empty_{}_{nonce}.spv", std::process::id()));
        let valid = std::env::temp_dir().join(format!("nv_bench_valid_{}_{nonce}.spv", std::process::id()));
        std::fs::write(&empty, b"").unwrap();
        let spv: Vec<u8> = [SPIRV_MAGIC, 0x0001_0600, 0, 1, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&valid, &spv).unwrap();
        assert!(parse_spv_paths(Some(empty.as_os_str())).unwrap_err().contains("invalid SPIR-V"));
        assert_eq!(parse_spv_paths(Some(valid.as_os_str())).unwrap(), vec![valid.clone()]);
        let _ = std::fs::remove_file(&empty);
        let _ = std::fs::remove_file(&valid);
    }

    #[test]
    fn bench_d3_env_and_admission_gates_fail_closed() {
        assert_eq!(want_robust_ssbo(None, None), Ok(true));
        assert_eq!(want_robust_ssbo(Some("0"), Some("1")), Ok(false));
        assert_eq!(want_robust_ssbo(Some("on"), Some("0")), Ok(true));
        assert_eq!(want_robust_ssbo(None, Some("off")), Ok(false));
        assert!(want_robust_ssbo(Some("maybe"), None).is_err());

        let ok = BenchD3Facts {
            has_pipeline_robustness_ext: true,
            pipeline_robustness_supported: true,
            has_robustness2_ext: true,
            robust_buffer_access2_supported: true,
            null_descriptor_supported: true,
            robust_storage_buffer_access_size_alignment: 4,
            robust_buffer_access_update_after_bind: true,
        };
        assert_eq!(admit_bench_d3(&ok), Ok(()));
        for bad in [
            BenchD3Facts { has_pipeline_robustness_ext: false, ..ok },
            BenchD3Facts { pipeline_robustness_supported: false, ..ok },
            BenchD3Facts { has_robustness2_ext: false, ..ok },
            BenchD3Facts { robust_buffer_access2_supported: false, ..ok },
            BenchD3Facts { null_descriptor_supported: false, ..ok },
            BenchD3Facts { robust_storage_buffer_access_size_alignment: 0, ..ok },
            BenchD3Facts { robust_storage_buffer_access_size_alignment: 16, ..ok },
            BenchD3Facts { robust_buffer_access_update_after_bind: false, ..ok },
        ] {
            assert!(admit_bench_d3(&bad).is_err(), "{bad:?}");
        }
        let rob = pipeline_robustness_ssbo2_info();
        assert_eq!(rob.storage_buffers, vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2);
        assert_eq!(rob.uniform_buffers, vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT);
        assert_eq!(rob.vertex_inputs, vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT);
        assert_eq!(rob.images, vk::PipelineRobustnessImageBehaviorEXT::DEVICE_DEFAULT);
    }

    #[test]
    fn vsv2_extract_and_strip_modes_work() {
        let mut raw = vec![SPIRV_MAGIC, 0x0001_0600, 0, 10, 0];
        raw.extend_from_slice(&[(2 << 16) | 17, 4466]);
        raw.extend_from_slice(&[(3 << 16) | 16, 1, 6023]);
        raw.extend_from_slice(&[(4 << 16) | 16, 1, 4462, 32]);
        raw.extend_from_slice(&[(3 << 16) | 16, 1, 5290]);
        raw.extend_from_slice(&[(3 << 16) | 71, 2, 5300]);
        let spv_bytes: Vec<u8> = raw.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut vsv2 = Vec::new();
        vsv2.extend_from_slice(V2_MAGIC);
        vsv2.extend_from_slice(&4u32.to_le_bytes());
        vsv2.extend_from_slice(&[1, 2, 3, 4]);
        vsv2.extend_from_slice(VSP3_MAGIC);
        vsv2.extend_from_slice(&7u32.to_le_bytes());
        vsv2.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        vsv2.extend_from_slice(&spv_bytes);
        assert_eq!(extract_spirv_words(&vsv2).unwrap(), raw);
        let strip = StripModes::parse(Some("all")).unwrap();
        let (out, cnt) = strip_spirv_modes(&raw, strip);
        assert_eq!(cnt, StripCounts { maximal: 1, float_controls: 2, nonuniform: 1 });
        assert_eq!(&out[5..], &[(3 << 16) | 16, 1, 5290]);
    }
}

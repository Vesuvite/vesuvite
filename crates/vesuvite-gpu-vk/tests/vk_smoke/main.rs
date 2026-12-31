#![cfg(target_os = "linux")]

use std::sync::Arc;

use vesuvite_gpu_abi::{
    AccelStructBuildFlags, AccelStructInputs, AccelStructLevel, BarrierAccess, BarrierLayout,
    BarrierSync, BlendDesc, Box3d, BufferBarrier, BufferId, BufferSrvDesc, BufferUavDesc, CbvDesc,
    CmdListHandle, ComponentMapping, ComputePipelineDesc, CopyBufferRegion,
    DepthStencilDesc, DepthStencilDesc1, DepthStencilOpDesc, DescHeapKind, DsvDesc, DxgiFormat,
    GlobalBarrier, GraphicsPipelineDesc, HostBackend, ImageSrvDesc, ImageUavDesc, IndexBufferView,
    IndexStripCut, IndirectKind, LegacyBarrier, MemoryKind, MemoryPool, PlacedSubresourceFootprint,
    PresentStatus, PrimitiveTopology, PrimitiveTopologyType, QueryKind, QueueKind, RasterizerDesc,
    Rect, ResourceDesc, ResourceState, RtFormatArray, RtInstanceDesc, RtTriangleGeometry, RtvDesc,
    SampleDesc, SamplerDesc, ShaderBytecode, ShaderStage, ShaderTarget, SparseBindOp,
    StageBindingSchema, StaticSamplerDesc, TextureBarrier, TextureCopyLocation, VertexBufferView,
    Viewport,
};
use vesuvite_gpu_vk::VulkanBackend;
use vesuvite_gpu_vk::cmd::CmdManager;
use vesuvite_gpu_vk::descriptors::{DescriptorManager, resolve_cbv_range};
use vesuvite_gpu_vk::device::VkDevice;
use vesuvite_gpu_vk::instance::{VkInstance, WindowSurfaceDesc};
use vesuvite_gpu_vk::memory::MemoryManager;
use vesuvite_gpu_vk::pipeline::PipelineManager;
use vesuvite_gpu_vk::prof::GpuProfiler;
use vesuvite_gpu_vk::resource::ResourceStore;
use vesuvite_gpu_vk::rt::RtManager;
use vesuvite_gpu_vk::shaders::InternalShaders;
use vesuvite_gpu_vk::timing::TimingManager;

const FENCE_TIMEOUT_NS: u64 = 5_000_000_000;
const DIM_TEXTURE2D: u32 = 3;
const DIM_TEXTURE3D: u32 = 4;
const FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;
const FLAG_ALLOW_DEPTH_STENCIL: u32 = 0x2;
const FLAG_ALLOW_UNORDERED_ACCESS: u32 = 0x4;
const SPARSE_TILE_BYTES: u64 = 64 << 10;

static BACKENDS_CREATED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn device_memory_report() -> String {
    use std::fmt::Write;
    let inst = match VkInstance::new(&[]) {
        Ok(inst) => inst,
        Err(e) => return format!("device memory report unavailable: {e}"),
    };
    let has_budget = unsafe {
        inst.instance
            .enumerate_device_extension_properties(inst.physical_device)
    }
    .map(|exts| {
        exts.iter().any(|e| {
            e.extension_name_as_c_str()
                .is_ok_and(|n| n == ash::ext::memory_budget::NAME)
        })
    })
    .unwrap_or(false);
    let mut budget = ash::vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props2 = ash::vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    unsafe {
        inst.instance
            .get_physical_device_memory_properties2(inst.physical_device, &mut props2);
    }
    let mem = props2.memory_properties;
    let mib = |b: u64| b >> 20;
    let mut out = format!(
        "vk_smoke device memory at failure ({} backends created in this process, budget ext {}):",
        BACKENDS_CREATED.load(std::sync::atomic::Ordering::Relaxed),
        if has_budget { "present" } else { "absent, usage unknown" },
    );
    for i in 0..mem.memory_heap_count as usize {
        let heap = mem.memory_heaps[i];
        let kind = if heap.flags.contains(ash::vk::MemoryHeapFlags::DEVICE_LOCAL) {
            "device-local"
        } else {
            "host"
        };
        let _ = write!(out, "\n  heap {i} ({kind}): size {} MiB", mib(heap.size));
        if has_budget {
            let _ = write!(
                out,
                ", budget {} MiB, usage {} MiB",
                mib(budget.heap_budget[i]),
                mib(budget.heap_usage[i])
            );
        }
    }
    out
}

fn install_oom_diagnostics() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            previous(info);
            let payload = info.payload();
            let message = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or_default();
            let lower = message.to_ascii_lowercase();
            if lower.contains("outofmemory") || lower.contains("out of memory") || lower.contains("out_of_device_memory") {
                eprintln!("{}", device_memory_report());
            }
        }));
    });
}

fn create_backend() -> VulkanBackend {
    install_oom_diagnostics();
    BACKENDS_CREATED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    VulkanBackend::new(WindowSurfaceDesc::Headless)
        .expect("failed to initialize headless VulkanBackend")
}

fn shared_backend() -> &'static VulkanBackend {
    records::process_backend()
}

pub(crate) fn host_max_wave_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) struct HostMaxWave {
    _held: std::sync::MutexGuard<'static, ()>,
}

impl HostMaxWave {
    pub(crate) fn set(_lanes: u32) -> Self {
        Self { _held: host_max_wave_lock() }
    }
}

#[allow(dead_code)]
#[path = "../gfx1036_isa_matrix/selector.rs"]
mod selector;

#[path = "../support/device_gate.rs"]
mod device_gate;
mod child;
mod gated;
mod records;

/// `vesuvite-gpu`'s options for `backend` at host width `wave` (`SpirvProfile::to_options` with `target_pins`); float controls stay off as no driver is certified.
fn device_spirv_options(backend: &VulkanBackend, wave: u32) -> vesuvite_shader::emit_spirv::SpirvOptions {
    use vesuvite_shader::emit_spirv::{SpirvOptions, SubgroupPinStages};
    let caps = backend.capabilities();
    let vendor = if caps.is_amd {
        SubgroupPinStages::RADV_DEFAULT.0
    } else if caps.is_nvidia {
        SubgroupPinStages::ALL.0
    } else {
        0
    };
    let (pin32, pin64) = (vendor & caps.pin32_stages, vendor & caps.pin64_stages);
    let maximal = caps.shader_maximal_reconvergence;
    let base = SpirvOptions {
        maximal_reconvergence: maximal,
        heap_image_dims: backend.keeps_heap_tables(),
        quad_control: maximal && caps.shader_quad_control,
        ..SpirvOptions::default()
    };
    SpirvOptions {
        pinnable_subgroup_stages: Some(SubgroupPinStages(if wave == 32 { pin32 } else { pin64 })),
        pin32_stages: Some(SubgroupPinStages(pin32)),
        pin64_stages: Some(SubgroupPinStages(pin64)),
        subgroup_uniform_cf: caps.subgroup_uniform_cf,
        compute_derivative_group_quads: caps.compute_derivative_group_quads,
        compute_derivative_group_linear: caps.compute_derivative_group_linear,
        robust_ssbo_loads: caps.pipeline_robustness_ssbo2,
        compute: vesuvite_shader::ComputeLimits::device(caps.compute_full_subgroups, caps.max_compute_shared_memory_size),
        ..base
    }
}

/// Guest user data carrying root-descriptor address `va` wherever `shader` reads one inline, as the title's SGPRs would.
fn root_uav_user_data(shader: &vesuvite_shader::emit_spirv::SpirvShader, va: u64) -> [u32; 28] {
    let mut words = [0u32; 28];
    let inline: Vec<_> = shader.user_data.iter().filter(|u| u.root == vesuvite_shader::RootType::Descriptor).collect();
    for u in &inline {
        words[u.index as usize] = (va >> (32 * u.dword)) as u32;
    }
    assert!(
        !inline.is_empty() || !shader.root_bindings.is_empty(),
        "shader must read the root UAV through the root table or its user-data address"
    );
    words
}

/// Host width a lane-paired translation runs at: v2 pairs a Wave64 guest on a 32-wide host.
fn paired_host_wave() -> u32 {
    32
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn validate_spirv_bytes(bytes: &[u8], label: &str) {
    if !vesuvite_shader::spirv_val::is_available_for("vulkan1.3") {
        return device_gate::skip(format_args!("no spirv-val for vulkan1.3 to check {label}"));
    }
    if let Err(err) = vesuvite_shader::spirv_val::validate(bytes, "vulkan1.3") {
        panic!("spirv-val rejected {label}: {err}");
    }
}

fn submit_and_wait(backend: &VulkanBackend, queue: QueueKind, cmd: CmdListHandle) {
    card_case::may_submit();
    let fence = backend.create_fence(0).expect("create_fence failed");
    backend.close_cmd_list(cmd).expect("close_cmd_list failed");
    backend
        .queue_submit(queue, &[cmd], &[], &[(fence, 1)])
        .expect("queue_submit failed");
    let signaled = backend
        .fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS)
        .expect("fence_wait_cpu failed");
    assert!(signaled, "GPU fence timed out");
    assert!(backend.fence_completed_value(fence) >= 1);
    backend.destroy_fence(fence);
}

mod device_descriptors_rt;
mod copies_bindings;
mod compute_objects;
mod pipelines;
mod bound_depth_copy;
mod breadcrumbs_zero_init;
mod draws_queues;
mod frames_pools;
mod uploads_transfer;
mod mapped_blocks;
mod texture_probe;
mod retile;
mod lane_pairs;
mod lane_paths;
mod stall_guard_lds;
mod split_exchange;
mod title_zero_copy;
mod graphics_heap;
mod index_size;
mod shared_addresses;
mod shared_ram;
mod radv_boot;
mod typed_starts;
mod address_map;
mod buffer_areas;
mod card_case;
mod fixed_memory;
mod subgroups;
mod ray_query;
mod mesh_bda;
mod multipass_barriers;
mod card_work;
mod empty_lists;
mod graphics_defaults;
mod discard_barriers;
mod descbuf;
mod queries;
#[cfg(target_arch = "x86_64")]
mod pipeline_binary;
mod sample_offset_mips;
mod depth_modes;
mod depth_storage;
mod constant_view_rows;
mod robust_ssbo_oob;
mod sfu_transcendental;

fn minimal_frag_spv() -> Vec<u8> {
    let words: &[u32] = &[
        0x0723_0203, 0x0001_0000, 0x0008_0001, 14, 0,
        (2 << 16) | 17, 1,
        (3 << 16) | 14, 0, 1,
        (6 << 16) | 15, 4, 4, 0x6E69_616D, 0, 9,
        (3 << 16) | 16, 4, 7,
        (4 << 16) | 71, 9, 30, 0,
        (2 << 16) | 19, 2,
        (3 << 16) | 33, 3, 2,
        (3 << 16) | 22, 6, 32,
        (4 << 16) | 23, 7, 6, 4,
        (4 << 16) | 32, 8, 3, 7,
        (4 << 16) | 59, 8, 9, 3,
        (4 << 16) | 43, 6, 10, 0x3F80_0000,
        (4 << 16) | 43, 6, 11, 0x3F00_0000,
        (7 << 16) | 44, 7, 12, 10, 11, 11, 10,
        (5 << 16) | 54, 2, 4, 0, 3,
        (2 << 16) | 248, 5,
        (3 << 16) | 62, 9, 12,
        (1 << 16) | 253,
        (1 << 16) | 56,
    ];
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn minimal_comp_spv() -> Vec<u8> {
    let words: &[u32] = &[
        0x0723_0203, 0x0001_0000, 0x0008_0001, 6, 0,
        (2 << 16) | 17, 1,
        (3 << 16) | 14, 0, 1,
        (5 << 16) | 15, 5, 4, 0x6E69_616D, 0,
        (6 << 16) | 16, 4, 17, 1, 1, 1,
        (2 << 16) | 19, 2,
        (3 << 16) | 33, 3, 2,
        (5 << 16) | 54, 2, 4, 0, 3,
        (2 << 16) | 248, 5,
        (1 << 16) | 253,
        (1 << 16) | 56,
    ];
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

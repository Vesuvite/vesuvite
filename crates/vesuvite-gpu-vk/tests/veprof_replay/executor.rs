use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, mpsc};
use std::time::Duration;

use ash::vk;
use vesuvite_gpu_abi::DxgiFormat;
use vesuvite_gpu_abi::pick_report::{self, Picks};
use vesuvite_gpu_vk::device::SubgroupSizeControlCaps;
use vesuvite_gpu_vk::resource::{dxgi_to_vk_format, vk_format_aspect};
use vesuvite_shader::emit::StaticSampler;
use vesuvite_shader::emit_spirv::{
    BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE, BIND_STORAGE_TEXEL,
    BIND_UNIFORM_TEXEL, GLOBAL_BUFFERS_SIZE, GLOBAL_OFF_FAULTS, GLOBAL_OFF_MEMORY, GLOBAL_OFF_POOL,
    GLOBAL_OFF_RT_COUNTS, GLOBAL_OFF_SHIFTS, GLOBAL_OFF_SINK_VA, GLOBAL_OFF_STRIDES, GLOBAL_OFF_TABLES,
    GLOBAL_OFF_ZERO_VA, PC_OFF_GLOBALS_BDA, PC_OFF_PS_ROOT_BDA, PC_OFF_STAGE0_ROOT_BDA, PUSH_CONSTANTS_SIZE,
    ROOT_OFF_DESCS, ROOT_OFF_INSTANCES, ROOT_OFF_RTAS_SLOTS, ROOT_OFF_USER_DATA,
};

use super::admit::{check_descriptor_layout_limits_for_heap, mesh_groups_within};
use super::diff::{OutputClass, TypedOutput};
use super::pipeline_state::{
    DRAW_INDEXED_INDIRECT_RECORD_BYTES, DRAW_INDIRECT_RECORD_BYTES, MAX_VERTEX_BUFFER_STRIDE, MESH_INDIRECT_RECORD_BYTES,
    indirect_effective_count, indirect_record_words,
};
use super::types::{
    AttachmentPlan, BUF_USAGE_BDA, BUF_USAGE_INDEX, BUF_USAGE_INDIRECT, BUF_USAGE_STORAGE,
    BUF_USAGE_STORAGE_TEXEL, BUF_USAGE_UNIFORM_TEXEL, BUF_USAGE_VERTEX, CacheBlobError, CaseExecutionResult,
    ColdWarmProofResult, DecodedBlendRt, DecodedDepthStencilState, DecodedGraphicsState, DecodedStencilOp,
    ObservableOutputKind, REPLAY_FAULTS_BYTES, REPLAY_LOOP_REPORT_BYTES, REPLAY_REPORT_BYTES, REPLAY_SAMPLER_HEAP_LEN,
    REPLAY_SINK_BYTES, REPLAY_VIEW_ARRAY_LEN, REPLAY_ZERO_BYTES, ReplayDispatch, ReplayHeapLayout, ReplayPlan,
    ResolvedVertexAttribute, RootTableBuildPlan, Set0SlotBinding, SplitPartPayload, StageCombo, StageRole,
    StageWaveEvidence, TargetDeviceProfile, TargetId, TextureUploadPlan, TexelViewSpec, ViewAddressPatch,
};
use super::vk_device::{
    FENCE_TIMEOUT_NS, ReplayHost, TargetDevice, check_cache_blob, ensure_private_dir_0700, hash_canonical_outputs,
    load_validated_cache_blob, mask_d24_depth_words, validate_empty_control_feedback,
    validate_warm_cache_feedback, write_atomic_0600,
};
use crate::gpu::{VK_PIPELINE_CACHE_HEADER_V1_LEN, spirv_compute_derivatives};

pub mod alone;
mod attachments;
pub mod before;
pub mod bench_run;
pub mod engine_desc;
mod engine_draw;
mod engine_log;
mod final_set;
pub mod game_form;
pub mod game_set;
pub mod image_settings;
mod link;
mod plan_run;
pub mod readback_dump;
pub mod rows;
mod run_once;
pub mod tap_run;
pub mod work_done;

use attachments::*;
use game_set::Binding;
use plan_run::PlanRun;
pub use run_once::{Start, run_plan_from, run_plan_once};

pub const ROOT_TABLE_ALIGN: u64 = 256;
pub const MAX_CACHE_BLOB_BYTES: u64 = 512 * 1024 * 1024;
const BUFFER_ALIGN: u64 = 256;
const SET0_ARRAY_BINDINGS: [(u32, vk::DescriptorType); 5] = [
    (BIND_SAMPLED_IMAGE, vk::DescriptorType::SAMPLED_IMAGE),
    (BIND_STORAGE_IMAGE, vk::DescriptorType::STORAGE_IMAGE),
    (BIND_STORAGE_BUFFER, vk::DescriptorType::STORAGE_BUFFER),
    (BIND_UNIFORM_TEXEL, vk::DescriptorType::UNIFORM_TEXEL_BUFFER),
    (BIND_STORAGE_TEXEL, vk::DescriptorType::STORAGE_TEXEL_BUFFER),
];
const KNOWN_BUF_USAGE: u32 = BUF_USAGE_BDA
    | BUF_USAGE_STORAGE
    | BUF_USAGE_UNIFORM_TEXEL
    | BUF_USAGE_STORAGE_TEXEL
    | BUF_USAGE_VERTEX
    | BUF_USAGE_INDEX
    | BUF_USAGE_INDIRECT;

#[derive(Clone, Copy, Debug)]
struct HostBuf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    va: u64,
    size: u64,
}

// Host-mapped Vulkan buffer owned by Scope/Owned; never dereferenced after defer_destroy.
unsafe impl Send for HostBuf {}

impl HostBuf {
    fn write(&self, at: u64, bytes: &[u8]) -> Result<(), String> {
        let end = at.checked_add(bytes.len() as u64).ok_or("host write offset overflow")?;
        if end > self.size {
            return Err(format!("host write [{at}, {end}) past a {}-byte buffer", self.size));
        }
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(at as usize), bytes.len()) };
        Ok(())
    }

    fn read(&self, at: u64, len: u64) -> Result<Vec<u8>, String> {
        let end = at.checked_add(len).ok_or("host read offset overflow")?;
        if end > self.size {
            return Err(format!("host read [{at}, {end}) past a {}-byte buffer", self.size));
        }
        Ok(unsafe { std::slice::from_raw_parts(self.ptr.add(at as usize), len as usize) }.to_vec())
    }
}

#[derive(Clone, Copy, Debug)]
struct DevImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    usage: vk::ImageUsageFlags,
    mips: u32,
    layers: u32,
    rule: ImageRule,
}

#[derive(Default)]
struct Owned {
    fences: Vec<vk::Fence>,
    cmds: Vec<vk::CommandBuffer>,
    pipelines: Vec<vk::Pipeline>,
    pipeline_layouts: Vec<vk::PipelineLayout>,
    set_layouts: Vec<vk::DescriptorSetLayout>,
    desc_pools: Vec<vk::DescriptorPool>,
    samplers: Vec<vk::Sampler>,
    buffer_views: Vec<vk::BufferView>,
    image_views: Vec<vk::ImageView>,
    modules: Vec<vk::ShaderModule>,
    caches: Vec<vk::PipelineCache>,
    query_pools: Vec<vk::QueryPool>,
    images: Vec<DevImage>,
    /// Blocks several images lie in.
    shared_memory: Vec<vk::DeviceMemory>,
    buffers: Vec<HostBuf>,
}

impl Owned {
    fn destroy(self, d: &ash::Device, pool: vk::CommandPool) {
        unsafe {
            for f in self.fences {
                d.destroy_fence(f, None);
            }
            if !self.cmds.is_empty() {
                d.free_command_buffers(pool, &self.cmds);
            }
            for p in self.pipelines {
                d.destroy_pipeline(p, None);
            }
            for l in self.pipeline_layouts {
                d.destroy_pipeline_layout(l, None);
            }
            for p in self.desc_pools {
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
            for v in self.image_views {
                d.destroy_image_view(v, None);
            }
            for m in self.modules {
                d.destroy_shader_module(m, None);
            }
            for c in self.caches {
                d.destroy_pipeline_cache(c, None);
            }
            for q in self.query_pools {
                d.destroy_query_pool(q, None);
            }
            for i in self.images {
                d.destroy_image_view(i.view, None);
                d.destroy_image(i.image, None);
                d.free_memory(i.memory, None);
            }
            for m in self.shared_memory {
                d.free_memory(m, None);
            }
            for b in self.buffers {
                d.destroy_buffer(b.buffer, None);
                d.free_memory(b.memory, None);
            }
        }
    }
}

struct Scope<'d> {
    dev: &'d TargetDevice,
    owned: Owned,
    in_flight: bool,
    /// What the memory of every buffer must offer; nothing else is accepted in its place.
    buffer_memory: vk::MemoryPropertyFlags,
    report_memory: ReportMemory,
    image_rule: ImageRule,
    /// Every flat color image a shader reads can be written by one too, where its format allows it.
    storable: bool,
}

impl<'d> Scope<'d> {
    fn new(dev: &'d TargetDevice) -> Self {
        let buffer_memory = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        Self { dev, owned: Owned::default(), in_flight: false, buffer_memory, report_memory: ReportMemory::AsOthers, image_rule: ImageRule::Plain, storable: false }
    }

    /// Buffers in mapped video memory, where a title's buffers live; the default can be system memory behind PCIe.
    fn device_local(dev: &'d TargetDevice) -> Self {
        let mut scope = Self::new(dev);
        scope.buffer_memory |= vk::MemoryPropertyFlags::DEVICE_LOCAL;
        scope
    }

    fn fence(&mut self) -> Result<vk::Fence, String> {
        let fence = unsafe { self.d().create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| format!("fence: {e:?}"))?;
        self.owned.fences.push(fence);
        Ok(fence)
    }

    /// Records one command buffer, runs it and waits for it; `fence` is unsignaled again on success.
    fn submit(&mut self, fence: vk::Fence, record: impl FnOnce(vk::CommandBuffer) -> Result<(), String>) -> Result<(), String> {
        let (dev, d) = (self.dev, self.d());
        let locked = LockedCmd::allocate(self)?;
        let cmds = [locked.cmd];
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { d.begin_command_buffer(locked.cmd, &begin) }.map_err(|e| format!("begin command buffer: {e:?}"))?;
        record(locked.cmd)?;
        unsafe { d.end_command_buffer(locked.cmd) }.map_err(|e| format!("end command buffer: {e:?}"))?;
        if let Err(e) = unsafe { d.queue_submit(dev.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence) } {
            if e == vk::Result::ERROR_DEVICE_LOST {
                dev.poison();
            }
            return Err(format!("{}: queue submit: {e:?}", dev.label()));
        }
        locked.scope.in_flight = true;
        match unsafe { d.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS) } {
            Ok(()) => locked.scope.in_flight = false,
            Err(e) => return Err(format!("{}: fence wait ({} s): {e:?}; device poisoned", dev.label(), FENCE_TIMEOUT_NS / 1_000_000_000)),
        }
        unsafe { d.reset_fences(&[fence]) }.map_err(|e| format!("reset fence: {e:?}"))
    }

    fn d(&self) -> &'d ash::Device {
        &self.dev.device
    }

    /// Takes video memory that nothing uses, so that what comes next lies elsewhere.
    fn take_ahead(&mut self, mib: u64) -> Result<(), String> {
        if mib != 0 {
            self.buffer(mib << 20, vk::BufferUsageFlags::TRANSFER_DST)?;
        }
        Ok(())
    }

    /// The buffer shaders report stopped loops and picks to.
    fn report_buffer(&mut self, usage: vk::BufferUsageFlags) -> Result<HostBuf, String> {
        use vk::MemoryPropertyFlags as F;
        let seen = F::HOST_VISIBLE | F::HOST_COHERENT;
        let others = self.buffer_memory;
        self.buffer_memory = match self.report_memory {
            ReportMemory::AsOthers => others,
            ReportMemory::Pc => seen | F::HOST_CACHED,
            ReportMemory::Card => seen | F::DEVICE_LOCAL,
        };
        let made = self.buffer(REPLAY_REPORT_BYTES, usage);
        self.buffer_memory = others;
        made
    }

    fn buffer(&mut self, bytes: u64, usage: vk::BufferUsageFlags) -> Result<HostBuf, String> {
        let d = self.d();
        let size = bytes.max(16).next_multiple_of(BUFFER_ALIGN);
        let buffer = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None) }
            .map_err(|e| format!("create {size}-byte buffer: {e:?}"))?;
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let want = self.buffer_memory;
        let Some(type_index) = self.dev.memory_type(req.memory_type_bits, want) else {
            unsafe { d.destroy_buffer(buffer, None) };
            return Err(format!("no {want:?} memory type"));
        };
        let bda = usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(type_index);
        if bda {
            alloc = alloc.push_next(&mut flags);
        }
        let memory = match unsafe { d.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_buffer(buffer, None) };
                return Err(format!("allocate {size}-byte buffer: {e:?}"));
            }
        };
        let mapped = unsafe { d.bind_buffer_memory(buffer, memory, 0) }
            .and_then(|()| unsafe { d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) });
        let ptr = match mapped {
            Ok(p) => p.cast::<u8>(),
            Err(e) => {
                unsafe {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                }
                return Err(format!("bind/map {size}-byte buffer: {e:?}"));
            }
        };
        unsafe { std::ptr::write_bytes(ptr, 0, size as usize) };
        let va = if bda {
            unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) }
        } else {
            0
        };
        let b = HostBuf { buffer, memory, ptr, va, size };
        self.owned.buffers.push(b);
        Ok(b)
    }

    fn image(&mut self, spec: &ImageSpec<'_>) -> Result<DevImage, String> {
        let d = self.d();
        let rule = self.image_rule;
        let listed;
        let backend;
        let spec = if rule == ImageRule::Backend {
            listed = backend_view_formats(spec.format, spec.view_formats)?;
            let flags = spec.flags | vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
            backend = ImageSpec { flags, view_formats: &listed, ..*spec };
            &backend
        } else {
            spec
        };
        let stored = self.storable
            && spec.usage.contains(vk::ImageUsageFlags::SAMPLED)
            && spec.image_type == vk::ImageType::TYPE_2D
            && self.dev.format_properties(spec.format).optimal_tiling_features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE);
        let spec = &ImageSpec { usage: if stored { spec.usage | vk::ImageUsageFlags::STORAGE } else { spec.usage }, ..*spec };
        let mut fmt_list = vk::ImageFormatListCreateInfo::default().view_formats(spec.view_formats);
        let mut info = vk::ImageCreateInfo::default()
            .flags(spec.flags)
            .image_type(spec.image_type)
            .format(spec.format)
            .extent(spec.extent)
            .mip_levels(spec.mips)
            .array_layers(spec.layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(spec.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if !spec.view_formats.is_empty() {
            info = info.push_next(&mut fmt_list);
        }
        let props = if spec.view_formats.is_empty() {
            unsafe {
                self.dev.instance().get_physical_device_image_format_properties(
                    self.dev.pd,
                    info.format,
                    info.image_type,
                    info.tiling,
                    info.usage,
                    info.flags,
                )
            }
        } else {
            let mut q_fmt_list = vk::ImageFormatListCreateInfo::default().view_formats(spec.view_formats);
            let q_info = vk::PhysicalDeviceImageFormatInfo2::default()
                .format(info.format)
                .ty(info.image_type)
                .tiling(info.tiling)
                .usage(info.usage)
                .flags(info.flags)
                .push_next(&mut q_fmt_list);
            let mut q_props = vk::ImageFormatProperties2::default();
            unsafe {
                self.dev
                    .instance()
                    .get_physical_device_image_format_properties2(self.dev.pd, &q_info, &mut q_props)
            }
            .map(|()| q_props.image_format_properties)
        }
        .map_err(|e| format!("{}: image {spec:?} is unsupported: {e:?}", self.dev.label()))?;
        check_image_create_limits(&info, &props).map_err(|e| format!("{}: image {spec:?}: {e}", self.dev.label()))?;
        let image = unsafe { d.create_image(&info, None) }.map_err(|e| format!("create image {spec:?}: {e:?}"))?;
        let req = unsafe { d.get_image_memory_requirements(image) };
        let type_index = self
            .dev
            .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .or_else(|| self.dev.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::empty()));
        let Some(type_index) = type_index else {
            unsafe { d.destroy_image(image, None) };
            return Err(format!("no memory type for image {spec:?}"));
        };
        let offset = if rule == ImageRule::Backend { req.alignment } else { 0 };
        let mut only = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let mut alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size + offset).memory_type_index(type_index);
        if rule == ImageRule::Dedicated {
            alloc = alloc.push_next(&mut only);
        }
        let memory = match unsafe { d.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_image(image, None) };
                return Err(format!("allocate image {spec:?}: {e:?}"));
            }
        };
        let aspect = vk_format_aspect(spec.format);
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .level_count(spec.mips)
            .layer_count(spec.layers);
        let features = self.dev.format_properties(spec.format).optimal_tiling_features;
        let view_usage = restrict_image_view_usage(spec.usage, features);
        let mut view_usage_info = vk::ImageViewUsageCreateInfo::default().usage(view_usage);
        let mut view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(spec.view_type)
            .format(spec.format)
            .subresource_range(range);
        if spec.flags.contains(vk::ImageCreateFlags::EXTENDED_USAGE) && view_usage != spec.usage {
            if view_usage.is_empty() {
                unsafe {
                    d.destroy_image(image, None);
                    d.free_memory(memory, None);
                }
                return Err(format!("image {spec:?} base format {:?} supports none of usage {:?}", spec.format, spec.usage));
            }
            view_info = view_info.push_next(&mut view_usage_info);
        }
        match unsafe { d.bind_image_memory(image, memory, offset) }.and_then(|()| unsafe { d.create_image_view(&view_info, None) }) {
            Ok(view) => {
                let im = DevImage {
                    image,
                    memory,
                    view,
                    format: spec.format,
                    aspect,
                    usage: spec.usage,
                    mips: spec.mips,
                    layers: spec.layers,
                    rule,
                };
                self.owned.images.push(im);
                Ok(im)
            }
            Err(e) => {
                unsafe {
                    d.destroy_image(image, None);
                    d.free_memory(memory, None);
                }
                Err(format!("bind/view image {spec:?}: {e:?}"))
            }
        }
    }
}

fn restrict_image_view_usage(
    image_usage: vk::ImageUsageFlags,
    features: vk::FormatFeatureFlags,
) -> vk::ImageUsageFlags {
    let mut out = vk::ImageUsageFlags::empty();
    for (usage_bit, feat_bit) in [
        (vk::ImageUsageFlags::SAMPLED, vk::FormatFeatureFlags::SAMPLED_IMAGE),
        (vk::ImageUsageFlags::STORAGE, vk::FormatFeatureFlags::STORAGE_IMAGE),
        (vk::ImageUsageFlags::TRANSFER_SRC, vk::FormatFeatureFlags::TRANSFER_SRC),
        (vk::ImageUsageFlags::TRANSFER_DST, vk::FormatFeatureFlags::TRANSFER_DST),
        (vk::ImageUsageFlags::COLOR_ATTACHMENT, vk::FormatFeatureFlags::COLOR_ATTACHMENT),
        (vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT),
    ] {
        if image_usage.contains(usage_bit) && features.contains(feat_bit) {
            out |= usage_bit;
        }
    }
    out
}

struct LockedCmd<'d, 's> {
    scope: &'s mut Scope<'d>,
    cmd: vk::CommandBuffer,
    _queue_guard: MutexGuard<'d, ()>,
}

impl<'d, 's> LockedCmd<'d, 's> {
    fn allocate(scope: &'s mut Scope<'d>) -> Result<Self, String> {
        let guard = scope.dev.lock_queue();
        let cmd = unsafe {
            scope.d().allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(scope.dev.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| format!("command buffer: {e:?}"))?[0];
        Ok(Self { scope, cmd, _queue_guard: guard })
    }
}

impl Drop for LockedCmd<'_, '_> {
    fn drop(&mut self) {
        if !self.scope.in_flight && !self.scope.dev.is_poisoned() {
            unsafe { self.scope.d().free_command_buffers(self.scope.dev.pool, &[self.cmd]) };
        } else {
            self.scope.owned.cmds.push(self.cmd);
        }
    }
}

impl Drop for Scope<'_> {
    fn drop(&mut self) {
        let owned = std::mem::take(&mut self.owned);
        if self.in_flight {
            self.dev.poison();
        }
        if self.in_flight || self.dev.is_poisoned() {
            let pool = self.dev.pool;
            self.dev.defer_destroy(Box::new(move |d| owned.destroy(d, pool)));
        } else {
            owned.destroy(&self.dev.device, self.dev.pool);
        }
    }
}

pub fn check_image_create_limits(info: &vk::ImageCreateInfo<'_>, props: &vk::ImageFormatProperties) -> Result<(), String> {
    let (e, max) = (info.extent, props.max_extent);
    if e.width > max.width || e.height > max.height || e.depth > max.depth {
        return Err(format!(
            "extent {}x{}x{} exceeds maxExtent {}x{}x{}",
            e.width, e.height, e.depth, max.width, max.height, max.depth
        ));
    }
    if info.mip_levels > props.max_mip_levels {
        return Err(format!("{} mips exceed maxMipLevels {}", info.mip_levels, props.max_mip_levels));
    }
    if info.array_layers > props.max_array_layers {
        return Err(format!("{} layers exceed maxArrayLayers {}", info.array_layers, props.max_array_layers));
    }
    if !props.sample_counts.contains(info.samples) {
        return Err(format!("{:?} is not in sampleCounts {:?}", info.samples, props.sample_counts));
    }
    Ok(())
}

/// How a replay creates and uses its images.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImageRule {
    /// Only the view formats the work reads, attachments in their own layouts, memory of its own.
    #[default]
    Plain,
    /// As the backend does: mutable with the whole format family, extended usage, always `GENERAL`, an offset in a larger block.
    Backend,
    /// `Plain`, in a dedicated allocation.
    Dedicated,
}

/// The backend's format list for `format`, and `also`.
fn backend_view_formats(format: vk::Format, also: &[vk::Format]) -> Result<Vec<vk::Format>, String> {
    let depth = vk_format_aspect(format).contains(vk::ImageAspectFlags::DEPTH);
    let dxgi = (1..=132).map(DxgiFormat).find(|&f| dxgi_to_vk_format(f, depth) == format).ok_or_else(|| format!("no DXGI format makes {format:?}"))?;
    let desc = vesuvite_gpu_abi::ResourceDesc { format: dxgi, ..Default::default() };
    let mut formats = vesuvite_gpu_vk::resource::build_format_list(&desc, format, depth, &[], true);
    formats.extend(also.iter().filter(|f| !formats.contains(f)).copied().collect::<Vec<_>>());
    Ok(formats)
}

#[derive(Clone, Copy, Debug)]
struct ImageSpec<'a> {
    flags: vk::ImageCreateFlags,
    image_type: vk::ImageType,
    view_type: vk::ImageViewType,
    format: vk::Format,
    view_formats: &'a [vk::Format],
    extent: vk::Extent3D,
    mips: u32,
    layers: u32,
    usage: vk::ImageUsageFlags,
}

pub struct PipelineBundle<'d> {
    /// Set where the engine made the program: the game's form. The fields of the old form are then empty.
    made: Option<engine_desc::Made<'d>>,
    _scope: Scope<'d>,
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub set_layouts: [vk::DescriptorSetLayout; 3],
    pub stage0_samplers: Vec<vk::Sampler>,
    pub ps_samplers: Vec<vk::Sampler>,
    pub bind_point: vk::PipelineBindPoint,
    pub binding: Binding,
    /// What a linked draw sets in the command buffer behind its bind.
    dynamic: Option<Box<link::DynamicState>>,
}

pub enum PipelineCreation<'d> {
    Created(Box<PipelineBundle<'d>>),
    CompileRequired,
}

struct CacheGuard<'d> {
    scope: Scope<'d>,
    handle: vk::PipelineCache,
}

impl<'d> CacheGuard<'d> {
    fn new(dev: &'d TargetDevice, initial: &[u8]) -> Result<Self, String> {
        let info = vk::PipelineCacheCreateInfo::default().initial_data(initial);
        let handle = unsafe { dev.device.create_pipeline_cache(&info, None) }
            .map_err(|e| format!("{}: create pipeline cache ({} initial bytes): {e:?}", dev.label(), initial.len()))?;
        let mut scope = Scope::new(dev);
        scope.owned.caches.push(handle);
        Ok(Self { scope, handle })
    }

    fn data(&self) -> Result<Vec<u8>, String> {
        unsafe { self.scope.d().get_pipeline_cache_data(self.handle) }
            .map_err(|e| format!("get_pipeline_cache_data: {e:?}"))
    }
}

pub struct TempDirGuard(PathBuf);

impl TempDirGuard {
    pub fn new(tag: &str) -> Result<Self, String> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| format!("clock: {e}"))?
            .as_nanos();
        loop {
            let path = std::env::temp_dir().join(format!(
                "veprof-replay-{tag}-{}-{nonce}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::symlink_metadata(&path) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    ensure_private_dir_0700(&path)?;
                    return Ok(Self(path));
                }
                Err(e) => return Err(format!("stat {}: {e}", path.display())),
                Ok(_) => continue,
            }
        }
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Where the report buffer lies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReportMemory {
    /// With the run's other buffers.
    #[default]
    AsOthers,
    /// Cached PC memory: the first choice of the engine's `MemoryKind::Shared`, in which the game keeps it.
    Pc,
    /// Mapped video memory.
    Card,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunOutput {
    pub output_blake3: String,
    pub total_output_bytes: u64,
    pub changed_from_baseline: bool,
    pub loop_report_zero: bool,
    pub faults_zero: bool,
    /// The exact bytes hashed into `output_blake3`, in hash order.
    pub outputs: Vec<TypedOutput>,
    /// GPU time of all compute dispatches together; `None` for graphics or where the queue cannot measure it.
    pub gpu_time: Option<Duration>,
    /// What the work did, where [`Start::count`] asked for it, in the unit of [`work_done::Counted::on`].
    pub shaded: Option<u64>,
    /// Triangles that reached clipping, and that left it, of a draw with pixels: one that a wrong vertex takes off the screen changes the second.
    pub clipped: Option<[u64; 2]>,
    /// The outputs that hold after the work what they held before it.
    pub untouched: Vec<String>,
    /// Bytes of all outputs that differ from what was there before.
    pub written_bytes: u64,
    /// What the pick check reported.
    pub picks: Vec<Picks>,
}

/// Two timestamps around the compute work of one command buffer.
struct GpuTimer {
    pool: vk::QueryPool,
    /// Of every queue family the replay's queue can come from, the fewest meaningful bits.
    valid_bits: u32,
    /// Nanoseconds per tick.
    period: f32,
}

impl GpuTimer {
    /// `None`, said aloud, where the device cannot measure: a replay needs no time.
    fn new(scope: &mut Scope<'_>) -> Option<Self> {
        let dev = scope.dev;
        let (families, props) = unsafe {
            (dev.instance().get_physical_device_queue_family_properties(dev.pd), dev.instance().get_physical_device_properties(dev.pd))
        };
        let want = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
        let valid_bits = families.iter().filter(|q| q.queue_flags.contains(want)).map(|q| q.timestamp_valid_bits).min().unwrap_or(0);
        let period = props.limits.timestamp_period;
        if valid_bits == 0 || period <= 0.0 {
            eprintln!("veprof_replay: {} cannot time dispatches: {valid_bits} valid timestamp bits, period {period}", dev.label());
            return None;
        }
        let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2);
        match unsafe { dev.device.create_query_pool(&info, None) } {
            Ok(pool) => {
                scope.owned.query_pools.push(pool);
                Some(Self { pool, valid_bits, period })
            }
            Err(e) => {
                eprintln!("veprof_replay: {} cannot time dispatches: query pool: {e:?}", dev.label());
                None
            }
        }
    }

    fn read(&self, d: &ash::Device) -> Option<Duration> {
        let mut ticks = [0u64; 2];
        match unsafe { d.get_query_pool_results(self.pool, 0, &mut ticks, vk::QueryResultFlags::TYPE_64) } {
            Ok(()) => Some(timestamp_span(ticks, self.valid_bits, self.period)),
            Err(e) => {
                eprintln!("veprof_replay: dispatch timestamps: {e:?}");
                None
            }
        }
    }
}

fn timestamp_span([start, end]: [u64; 2], valid_bits: u32, period: f32) -> Duration {
    let mask = u64::MAX >> (64 - valid_bits.clamp(1, 64));
    Duration::from_nanos(end.wrapping_sub(start) & mask).mul_f64(f64::from(period))
}

pub fn d3d12_blend_factor(b: u32) -> Result<vk::BlendFactor, String> {
    Ok(match b {
        1 => vk::BlendFactor::ZERO,
        2 => vk::BlendFactor::ONE,
        3 => vk::BlendFactor::SRC_COLOR,
        4 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        5 => vk::BlendFactor::SRC_ALPHA,
        6 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        7 => vk::BlendFactor::DST_ALPHA,
        8 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        9 => vk::BlendFactor::DST_COLOR,
        10 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        11 => vk::BlendFactor::SRC_ALPHA_SATURATE,
        14 => vk::BlendFactor::CONSTANT_COLOR,
        15 => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        16 => vk::BlendFactor::SRC1_COLOR,
        17 => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        18 => vk::BlendFactor::SRC1_ALPHA,
        19 => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        20 => vk::BlendFactor::CONSTANT_ALPHA,
        21 => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        _ => return Err(format!("unknown D3D12_BLEND {b}")),
    })
}

pub fn d3d12_blend_op(op: u32) -> Result<vk::BlendOp, String> {
    Ok(match op {
        1 => vk::BlendOp::ADD,
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => return Err(format!("unknown D3D12_BLEND_OP {op}")),
    })
}

pub fn d3d12_logic_op(op: u32) -> Result<vk::LogicOp, String> {
    Ok(match op {
        0 => vk::LogicOp::CLEAR,
        1 => vk::LogicOp::SET,
        2 => vk::LogicOp::COPY,
        3 => vk::LogicOp::COPY_INVERTED,
        4 => vk::LogicOp::NO_OP,
        5 => vk::LogicOp::INVERT,
        6 => vk::LogicOp::AND,
        7 => vk::LogicOp::NAND,
        8 => vk::LogicOp::OR,
        9 => vk::LogicOp::NOR,
        10 => vk::LogicOp::XOR,
        11 => vk::LogicOp::EQUIVALENT,
        12 => vk::LogicOp::AND_REVERSE,
        13 => vk::LogicOp::AND_INVERTED,
        14 => vk::LogicOp::OR_REVERSE,
        15 => vk::LogicOp::OR_INVERTED,
        _ => return Err(format!("unknown D3D12_LOGIC_OP {op}")),
    })
}

pub fn d3d12_compare_op(func: u32) -> Result<vk::CompareOp, String> {
    Ok(match func {
        1 => vk::CompareOp::NEVER,
        2 => vk::CompareOp::LESS,
        3 => vk::CompareOp::EQUAL,
        4 => vk::CompareOp::LESS_OR_EQUAL,
        5 => vk::CompareOp::GREATER,
        6 => vk::CompareOp::NOT_EQUAL,
        7 => vk::CompareOp::GREATER_OR_EQUAL,
        8 => vk::CompareOp::ALWAYS,
        _ => return Err(format!("unknown D3D12_COMPARISON_FUNC {func}")),
    })
}

pub fn d3d12_stencil_op(op: u32) -> Result<vk::StencilOp, String> {
    Ok(match op {
        1 => vk::StencilOp::KEEP,
        2 => vk::StencilOp::ZERO,
        3 => vk::StencilOp::REPLACE,
        4 => vk::StencilOp::INCREMENT_AND_CLAMP,
        5 => vk::StencilOp::DECREMENT_AND_CLAMP,
        6 => vk::StencilOp::INVERT,
        7 => vk::StencilOp::INCREMENT_AND_WRAP,
        8 => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => return Err(format!("unknown D3D12_STENCIL_OP {op}")),
    })
}

pub fn d3d12_address_mode(mode: u32) -> Result<vk::SamplerAddressMode, String> {
    Ok(match mode {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => return Err(format!("unknown D3D12_TEXTURE_ADDRESS_MODE {mode}")),
    })
}

pub fn d3d12_static_border(border: u32) -> Result<vk::BorderColor, String> {
    Ok(match border {
        0 => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
        _ => return Err(format!("unknown D3D12_STATIC_BORDER_COLOR {border}")),
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerParams {
    pub mag: vk::Filter,
    pub min: vk::Filter,
    pub mip: vk::SamplerMipmapMode,
    pub address: [vk::SamplerAddressMode; 3],
    pub anisotropy: Option<f32>,
    pub compare: Option<vk::CompareOp>,
    pub reduction: vk::SamplerReductionMode,
    pub border: vk::BorderColor,
    pub mip_lod_bias: f32,
    pub min_lod: f32,
    pub max_lod: f32,
}

pub fn static_sampler_params(s: &StaticSampler, max_lod_bias: f32, max_anisotropy: f32) -> Result<SamplerParams, String> {
    let f = s.filter;
    if f & !0x1d5 != 0 {
        return Err(format!("unknown D3D12_FILTER bits {f:#x}"));
    }
    let aniso = f & 0x40 != 0;
    if aniso && f & 0x15 != 0x15 {
        return Err(format!("anisotropic D3D12_FILTER {f:#x} without linear min/mag/mip bits"));
    }
    let (compare, reduction) = match (f >> 7) & 3 {
        0 => (None, vk::SamplerReductionMode::WEIGHTED_AVERAGE),
        1 => (Some(d3d12_compare_op(s.comparison)?), vk::SamplerReductionMode::WEIGHTED_AVERAGE),
        2 => (None, vk::SamplerReductionMode::MIN),
        _ => (None, vk::SamplerReductionMode::MAX),
    };
    let lin = |bit: u32| if aniso || f & bit != 0 { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    let mip = if aniso || f & 0x01 != 0 { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST };
    let address = [
        d3d12_address_mode(s.address[0])?,
        d3d12_address_mode(s.address[1])?,
        d3d12_address_mode(s.address[2])?,
    ];
    let bias = max_lod_bias.abs();
    let mip_lod_bias = if s.mip_lod_bias.is_finite() { s.mip_lod_bias.clamp(-bias, bias) } else { 0.0 };
    Ok(SamplerParams {
        mag: lin(0x04),
        min: lin(0x10),
        mip,
        address,
        anisotropy: (aniso && s.max_anisotropy > 1).then(|| (s.max_anisotropy.clamp(1, 16) as f32).min(max_anisotropy)),
        compare,
        reduction,
        border: d3d12_static_border(s.border)?,
        mip_lod_bias,
        min_lod: s.min_lod,
        max_lod: s.max_lod.max(s.min_lod),
    })
}

fn create_sampler(scope: &mut Scope<'_>, p: &SamplerParams) -> Result<vk::Sampler, String> {
    let mut info = vk::SamplerCreateInfo::default()
        .mag_filter(p.mag)
        .min_filter(p.min)
        .mipmap_mode(p.mip)
        .address_mode_u(p.address[0])
        .address_mode_v(p.address[1])
        .address_mode_w(p.address[2])
        .mip_lod_bias(p.mip_lod_bias)
        .min_lod(p.min_lod)
        .max_lod(p.max_lod)
        .border_color(p.border);
    if let Some(a) = p.anisotropy {
        info = info.anisotropy_enable(true).max_anisotropy(a);
    }
    if let Some(op) = p.compare {
        info = info.compare_enable(true).compare_op(op);
    }
    let mut reduction = vk::SamplerReductionModeCreateInfo::default().reduction_mode(p.reduction);
    if p.reduction != vk::SamplerReductionMode::WEIGHTED_AVERAGE {
        info = info.push_next(&mut reduction);
    }
    let s = unsafe { scope.d().create_sampler(&info, None) }.map_err(|e| format!("create sampler {p:?}: {e:?}"))?;
    scope.owned.samplers.push(s);
    Ok(s)
}

pub fn stage_subgroup_pin(
    role: StageRole,
    evidence: StageWaveEvidence,
    module_required: Option<u32>,
    caps: &SubgroupSizeControlCaps,
) -> Result<(Option<u32>, bool), String> {
    let stage = role.vk_stage();
    match evidence {
        StageWaveEvidence::Pinned { wave, full_subgroups } => {
            if !caps.required_subgroup_size_stages.contains(stage) {
                return Err(format!("{role:?} cannot pin a subgroup size (requiredSubgroupSizeStages {:?})", caps.required_subgroup_size_stages));
            }
            if !wave.is_power_of_two() || wave < caps.min_subgroup_size || wave > caps.max_subgroup_size {
                return Err(format!("{role:?} pin wave{wave} is outside {}..={}", caps.min_subgroup_size, caps.max_subgroup_size));
            }
            if full_subgroups && !matches!(role, StageRole::Compute | StageRole::Mesh) {
                return Err(format!("{role:?} cannot require full subgroups"));
            }
            if module_required.is_some_and(|w| w != wave) {
                return Err(format!("{role:?} module requires wave{module_required:?} but evidence pins wave{wave}"));
            }
            Ok((Some(wave), full_subgroups))
        }
        StageWaveEvidence::FixedHardware { wave } => {
            if caps.min_subgroup_size != wave || caps.max_subgroup_size != wave {
                return Err(format!(
                    "{role:?} claims fixed hardware wave{wave} on a {}..={} device",
                    caps.min_subgroup_size, caps.max_subgroup_size
                ));
            }
            if module_required.is_some_and(|w| w != wave) {
                return Err(format!("{role:?} module requires wave{module_required:?} on fixed wave{wave} hardware"));
            }
            Ok((None, false))
        }
        StageWaveEvidence::Unpinned { min_wave, max_wave } => {
            if (min_wave, max_wave) != (caps.min_subgroup_size, caps.max_subgroup_size) || min_wave == max_wave {
                return Err(format!(
                    "{role:?} unpinned range {min_wave}..={max_wave} does not match device {}..={}",
                    caps.min_subgroup_size, caps.max_subgroup_size
                ));
            }
            if let Some(w) = module_required {
                return Err(format!("{role:?} module requires wave{w} but the stage is unpinned"));
            }
            Ok((None, false))
        }
    }
}

pub fn patch_push_constants(
    block: &[u8; 128],
    graphics: bool,
    globals_va: u64,
    stage0_root_va: u64,
    ps_root_va: u64,
) -> Result<[u8; 128], String> {
    let reserved = if graphics { PC_OFF_PS_ROOT_BDA as usize + 8 } else { PC_OFF_STAGE0_ROOT_BDA as usize + 8 };
    if let Some(i) = block[..reserved].iter().position(|&b| b != 0) {
        return Err(format!("push constant BDA placeholder byte {i} is non-zero; the plan must leave 0..{reserved} zero"));
    }
    let mut out = *block;
    let mut put = |at: u32, v: u64| out[at as usize..at as usize + 8].copy_from_slice(&v.to_le_bytes());
    put(PC_OFF_GLOBALS_BDA, globals_va);
    put(PC_OFF_STAGE0_ROOT_BDA, stage0_root_va);
    if graphics {
        put(PC_OFF_PS_ROOT_BDA, ps_root_va);
    }
    Ok(out)
}

pub fn root_table_spill_offset(rt: &RootTableBuildPlan) -> u64 {
    (u64::from(ROOT_OFF_DESCS) + 16 * rt.root_desc_buf_indices.len() as u64).next_multiple_of(16)
}

pub fn root_table_slice_len(rt: &RootTableBuildPlan) -> u64 {
    let spill = rt.spilled_user_data.as_ref().map_or(0, |w| 4 * w.len() as u64);
    (root_table_spill_offset(rt) + spill).next_multiple_of(ROOT_TABLE_ALIGN)
}

pub fn root_table_layout(tables: &[RootTableBuildPlan]) -> (Vec<u64>, u64) {
    let mut at = 0;
    let offsets = tables
        .iter()
        .map(|rt| {
            let o = at;
            at += root_table_slice_len(rt);
            o
        })
        .collect();
    (offsets, at.max(ROOT_TABLE_ALIGN))
}

fn put_bda(dst: &mut [u8], at: u64, va: u64, size: u32) {
    let at = at as usize;
    dst[at..at + 8].copy_from_slice(&va.to_le_bytes());
    dst[at + 8..at + 12].copy_from_slice(&size.to_le_bytes());
    dst[at + 12..at + 16].fill(0);
}

pub fn encode_root_table(
    rt: &RootTableBuildPlan,
    slice_va: u64,
    buffers: &[(u64, u64)],
    zero_va: u64,
) -> Result<Vec<u8>, String> {
    if !rt.rtas_zero {
        return Err(format!("{:?} root table needs live RTAS slots; the replay binds no TLAS", rt.stage));
    }
    let mut out = vec![0u8; root_table_slice_len(rt) as usize];
    out[ROOT_OFF_RTAS_SLOTS as usize..ROOT_OFF_RTAS_SLOTS as usize + 16].fill(0);
    for k in 0..4u64 {
        put_bda(&mut out, u64::from(ROOT_OFF_INSTANCES) + 16 * k, zero_va, 0);
    }
    let spill_at = root_table_spill_offset(rt);
    match &rt.spilled_user_data {
        Some(words) => {
            let bytes = u32::try_from(words.len() * 4).map_err(|_| "spilled user data too large")?;
            put_bda(&mut out, u64::from(ROOT_OFF_USER_DATA), slice_va + spill_at, bytes);
            for (i, w) in words.iter().enumerate() {
                let at = spill_at as usize + 4 * i;
                out[at..at + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        None => put_bda(&mut out, u64::from(ROOT_OFF_USER_DATA), zero_va, 0),
    }
    for (i, idx) in rt.root_desc_buf_indices.iter().enumerate() {
        let (va, len) = match idx {
            Some(b) => {
                let &(base_va, buf_len) = buffers
                    .get(*b)
                    .ok_or_else(|| format!("root descriptor {i} names missing buffer {b}"))?;
                let off = rt.root_desc_buf_offsets.get(i).copied().unwrap_or(0);
                let rem = buf_len
                    .checked_sub(off)
                    .ok_or_else(|| format!("root descriptor {i} offset {off} exceeds {buf_len}-byte buffer {b}"))?;
                let va = base_va.checked_add(off).ok_or_else(|| format!("root descriptor {i} VA overflow"))?;
                (va, rem)
            }
            None => (zero_va, 0),
        };
        let len = u32::try_from(len).map_err(|_| format!("root descriptor {i} buffer of {len} bytes exceeds u32"))?;
        put_bda(&mut out, u64::from(ROOT_OFF_DESCS) + 16 * i as u64, va, len);
    }
    Ok(out)
}

pub fn split_slice_indices(dispatch: &ReplayDispatch) -> Vec<usize> {
    let parts = match dispatch {
        ReplayDispatch::ComputeSplit { parts } | ReplayDispatch::ComputeIndirectSplit { parts, .. } => parts.as_slice(),
        _ => &[],
    };
    parts
        .iter()
        .filter_map(|p| match p.payload {
            SplitPartPayload::RootTableSlice(i) => Some(i),
            SplitPartPayload::PushConstants(_) => None,
        })
        .collect()
}

pub fn base_root_tables(plan: &ReplayPlan) -> Result<BTreeMap<StageRole, usize>, String> {
    let parts: BTreeSet<usize> = split_slice_indices(&plan.dispatch).into_iter().collect();
    for &i in &parts {
        match plan.root_tables.get(i) {
            Some(rt) if rt.stage == StageRole::Compute => {}
            Some(rt) => return Err(format!("split part root table {i} belongs to {:?}, not Compute", rt.stage)),
            None => return Err(format!("split part names root table {i} of {}", plan.root_tables.len())),
        }
    }
    let mut base = BTreeMap::new();
    for (i, rt) in plan.root_tables.iter().enumerate().filter(|(i, _)| !parts.contains(i)) {
        if let Some(prev) = base.insert(rt.stage, i) {
            return Err(format!("{:?} has two base root tables ({prev} and {i})", rt.stage));
        }
    }
    Ok(base)
}

pub fn ia_topology(
    captured_topology: u32,
    primitive_restart_enable: bool,
    rect_list_gs: bool,
) -> Result<(vk::PrimitiveTopology, bool), String> {
    use vk::PrimitiveTopology as T;
    if rect_list_gs {
        return Ok((T::TRIANGLE_LIST, false));
    }
    let topology = match captured_topology {
        1 => T::POINT_LIST,
        2 => T::LINE_LIST,
        3 => T::LINE_STRIP,
        4 => T::TRIANGLE_LIST,
        5 => T::TRIANGLE_STRIP,
        10 => T::LINE_LIST_WITH_ADJACENCY,
        11 => T::LINE_STRIP_WITH_ADJACENCY,
        12 => T::TRIANGLE_LIST_WITH_ADJACENCY,
        13 => T::TRIANGLE_STRIP_WITH_ADJACENCY,
        t => return Err(format!("unsupported captured D3D_PRIMITIVE_TOPOLOGY {t}")),
    };
    let strip = matches!(topology, T::LINE_STRIP | T::TRIANGLE_STRIP | T::LINE_STRIP_WITH_ADJACENCY | T::TRIANGLE_STRIP_WITH_ADJACENCY);
    if primitive_restart_enable && !strip {
        return Err(format!("primitive restart on list topology {topology:?} needs primitiveTopologyListRestart"));
    }
    Ok((topology, primitive_restart_enable))
}

pub const D3D12_INPUT_PER_VERTEX: u32 = 0;
pub const D3D12_INPUT_PER_INSTANCE: u32 = 1;

#[derive(Debug, Default)]
pub struct VertexInputLayout {
    pub bindings: Vec<vk::VertexInputBindingDescription>,
    pub attributes: Vec<vk::VertexInputAttributeDescription>,
    pub divisors: Vec<vk::VertexInputBindingDivisorDescriptionKHR>,
}

pub fn vertex_input_layout(
    attrs: &[ResolvedVertexAttribute],
    vertex_buffers: &[(u32, usize, u32)],
    divisor_zero: bool,
) -> Result<VertexInputLayout, String> {
    let mut bindings: BTreeMap<u32, vk::VertexInputBindingDescription> = BTreeMap::new();
    let mut divisors: BTreeMap<u32, u32> = BTreeMap::new();
    let mut locations = BTreeSet::new();
    let mut attributes = Vec::with_capacity(attrs.len());
    for a in attrs {
        if !locations.insert(a.location) {
            return Err(format!("vertex attribute location {} is declared twice", a.location));
        }
        if a.aligned_byte_offset == u32::MAX {
            return Err(format!("vertex attribute location {} has an unresolved APPEND_ALIGNED offset", a.location));
        }
        let (rate, divisor) = match a.input_slot_class {
            D3D12_INPUT_PER_VERTEX => (vk::VertexInputRate::VERTEX, None),
            D3D12_INPUT_PER_INSTANCE => (vk::VertexInputRate::INSTANCE, (a.instance_data_step_rate != 1).then_some(a.instance_data_step_rate)),
            c => return Err(format!("vertex attribute location {} has unknown input slot class {c}", a.location)),
        };
        let b = bindings
            .entry(a.input_slot)
            .or_insert_with(|| vk::VertexInputBindingDescription::default().binding(a.input_slot).stride(0).input_rate(rate));
        if b.input_rate != rate {
            return Err(format!("input slot {} mixes per-vertex and per-instance elements", a.input_slot));
        }
        if let Some(step) = divisor {
            if step == 0 && !divisor_zero {
                return Err("device lacks vertexAttributeInstanceRateZeroDivisor".into());
            }
            if divisors.insert(a.input_slot, step).is_some_and(|p| p != step) {
                return Err(format!("input slot {} has conflicting step rates", a.input_slot));
            }
        }
        let format = dxgi_to_vk_format(DxgiFormat(a.dxgi_format), false);
        if format == vk::Format::UNDEFINED {
            return Err(format!("vertex attribute location {} has unmapped DXGI format {}", a.location, a.dxgi_format));
        }
        attributes.push(
            vk::VertexInputAttributeDescription::default()
                .location(a.location)
                .binding(a.input_slot)
                .format(format)
                .offset(a.aligned_byte_offset),
        );
    }
    let mut bound = BTreeSet::new();
    for &(slot, _, stride) in vertex_buffers {
        if !bound.insert(slot) {
            return Err(format!("plan binds vertex slot {slot} twice"));
        }
        let Some(binding) = bindings.get_mut(&slot) else {
            return Err(format!("plan binds vertex slot {slot}, which no vertex attribute reads"));
        };
        if stride > MAX_VERTEX_BUFFER_STRIDE {
            return Err(format!("vertex slot {slot} stride {stride} exceeds {MAX_VERTEX_BUFFER_STRIDE}"));
        }
        binding.stride = stride;
    }
    if let Some(s) = bindings.keys().find(|s| !bound.contains(s)) {
        return Err(format!("vertex attributes read slot {s}, which the plan does not bind"));
    }
    Ok(VertexInputLayout {
        bindings: bindings.into_values().collect(),
        attributes,
        divisors: divisors
            .into_iter()
            .map(|(binding, divisor)| vk::VertexInputBindingDivisorDescriptionKHR::default().binding(binding).divisor(divisor))
            .collect(),
    })
}

pub fn validate_pipeline_layout_limits(
    profile: &TargetDeviceProfile,
    static_samplers_stage0: usize,
    static_samplers_ps: usize,
    color_attachments: u32,
) -> Result<(), String> {
    validate_pipeline_layout_limits_for_heap(
        profile,
        static_samplers_stage0,
        static_samplers_ps,
        color_attachments,
        REPLAY_VIEW_ARRAY_LEN,
    )
}

pub fn validate_pipeline_layout_limits_for_heap(
    profile: &TargetDeviceProfile,
    static_samplers_stage0: usize,
    static_samplers_ps: usize,
    color_attachments: u32,
    view_array_len: u32,
) -> Result<(), String> {
    check_descriptor_layout_limits_for_heap(
        profile,
        static_samplers_stage0,
        static_samplers_ps,
        color_attachments,
        view_array_len,
    )
    .map_err(|reason| {
        format!(
            "{reason}: the 3-set replay pipeline layout ({static_samplers_stage0} stage-0 / {static_samplers_ps} pixel static samplers, {color_attachments} color attachments, {view_array_len} view slots) exceeds the device descriptor or push-constant limits"
        )
    })
}

pub fn validate_stage_wave_roles(plan: &ReplayPlan) -> Result<(), String> {
    let mut want: BTreeSet<StageRole> = plan.stage_combo.roles().iter().copied().collect();
    if plan.rect_list_gs_words.is_some() {
        want.insert(StageRole::Geometry);
    }
    let have: BTreeSet<StageRole> = plan.stage_waves.keys().copied().collect();
    if have != want {
        return Err(format!("plan wave evidence covers {have:?}, expected {want:?}"));
    }
    Ok(())
}

pub fn production_viewport(extent: [u32; 2]) -> (vk::Viewport, vk::Rect2D) {
    let [w, h] = extent;
    (
        vk::Viewport { x: 0.0, y: h as f32, width: w as f32, height: -(h as f32), min_depth: 0.0, max_depth: 1.0 },
        vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } },
    )
}

pub fn texel_block(format: vk::Format) -> Option<(u64, u32, u32)> {
    use vk::Format as F;
    let one = |b| Some((b, 1, 1));
    match format {
        F::R32G32B32A32_SFLOAT | F::R32G32B32A32_UINT | F::R32G32B32A32_SINT => one(16),
        F::R32G32B32_SFLOAT | F::R32G32B32_UINT | F::R32G32B32_SINT => one(12),
        F::R16G16B16A16_SFLOAT
        | F::R16G16B16A16_UNORM
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_SINT
        | F::R32G32_SFLOAT
        | F::R32G32_UINT
        | F::R32G32_SINT => one(8),
        F::A2B10G10R10_UNORM_PACK32
        | F::A2B10G10R10_UINT_PACK32
        | F::A2B10G10R10_SNORM_PACK32
        | F::B10G11R11_UFLOAT_PACK32
        | F::E5B9G9R9_UFLOAT_PACK32
        | F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SRGB
        | F::R8G8B8A8_UINT
        | F::R8G8B8A8_SNORM
        | F::R8G8B8A8_SINT
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::R16G16_SFLOAT
        | F::R16G16_UNORM
        | F::R16G16_UINT
        | F::R16G16_SNORM
        | F::R16G16_SINT
        | F::R32_SFLOAT
        | F::R32_UINT
        | F::R32_SINT
        | F::D32_SFLOAT => one(4),
        F::R8G8_UNORM
        | F::R8G8_UINT
        | F::R8G8_SNORM
        | F::R8G8_SINT
        | F::R16_SFLOAT
        | F::R16_UNORM
        | F::R16_UINT
        | F::R16_SNORM
        | F::R16_SINT
        | F::R5G6B5_UNORM_PACK16
        | F::A1R5G5B5_UNORM_PACK16
        | F::A4R4G4B4_UNORM_PACK16
        | F::D16_UNORM => one(2),
        F::R8_UNORM | F::R8_UINT | F::R8_SNORM | F::R8_SINT | F::A8_UNORM_KHR | F::R4G4_UNORM_PACK8 | F::S8_UINT => one(1),
        F::BC1_RGBA_UNORM_BLOCK | F::BC1_RGBA_SRGB_BLOCK | F::BC4_UNORM_BLOCK | F::BC4_SNORM_BLOCK => Some((8, 4, 4)),
        F::BC2_UNORM_BLOCK
        | F::BC2_SRGB_BLOCK
        | F::BC3_UNORM_BLOCK
        | F::BC3_SRGB_BLOCK
        | F::BC5_UNORM_BLOCK
        | F::BC5_SNORM_BLOCK
        | F::BC6H_UFLOAT_BLOCK
        | F::BC6H_SFLOAT_BLOCK
        | F::BC7_UNORM_BLOCK
        | F::BC7_SRGB_BLOCK => Some((16, 4, 4)),
        _ => None,
    }
}

pub fn depth_aspect_texel_bytes(format: vk::Format) -> Option<u64> {
    match format {
        vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => Some(2),
        vk::Format::D24_UNORM_S8_UINT | vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => Some(4),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AspectCopy {
    pub aspect: vk::ImageAspectFlags,
    pub texel_bytes: u64,
}

pub fn attachment_copy_aspects(format: vk::Format) -> Result<Vec<AspectCopy>, String> {
    let aspect = vk_format_aspect(format);
    if aspect == vk::ImageAspectFlags::COLOR {
        let (bytes, bw, bh) = texel_block(format).ok_or_else(|| format!("no texel size for attachment format {format:?}"))?;
        if (bw, bh) != (1, 1) {
            return Err(format!("block-compressed attachment format {format:?}"));
        }
        return Ok(vec![AspectCopy { aspect, texel_bytes: bytes }]);
    }
    let mut out = Vec::new();
    if aspect.contains(vk::ImageAspectFlags::DEPTH) {
        let texel_bytes = depth_aspect_texel_bytes(format).ok_or_else(|| format!("no depth texel size for {format:?}"))?;
        out.push(AspectCopy { aspect: vk::ImageAspectFlags::DEPTH, texel_bytes });
    }
    if aspect.contains(vk::ImageAspectFlags::STENCIL) {
        out.push(AspectCopy { aspect: vk::ImageAspectFlags::STENCIL, texel_bytes: 1 });
    }
    Ok(out)
}

fn subresource_bytes(format: vk::Format, w: u32, h: u32, d: u32) -> Result<u64, String> {
    let (bytes, bw, bh) = texel_block(format).ok_or_else(|| format!("no texel size for texture format {format:?}"))?;
    Ok(u64::from(w.div_ceil(bw)) * u64::from(h.div_ceil(bh)) * u64::from(d) * bytes)
}

fn mip_extent(t: &TextureUploadPlan, mip: u32, three_d: bool) -> [u32; 3] {
    let depth = if three_d { (t.base_depth >> mip).max(1) } else { 1 };
    [(t.base_width >> mip).max(1), (t.base_height >> mip).max(1), depth]
}

pub fn texture_view_type(t: &TextureUploadPlan) -> Result<(vk::ImageViewType, vk::ImageType, vk::ImageCreateFlags), String> {
    let vt = vk::ImageViewType::from_raw(t.view_type_raw);
    let (ty, flags) = match vt {
        vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_1D_ARRAY => (vk::ImageType::TYPE_1D, vk::ImageCreateFlags::empty()),
        vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_2D_ARRAY => (vk::ImageType::TYPE_2D, vk::ImageCreateFlags::empty()),
        vk::ImageViewType::TYPE_3D => (vk::ImageType::TYPE_3D, vk::ImageCreateFlags::empty()),
        vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY => (vk::ImageType::TYPE_2D, vk::ImageCreateFlags::CUBE_COMPATIBLE),
        _ => return Err(format!("texture {} has unknown view type {}", t.key, t.view_type_raw)),
    };
    let cube_view = flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE);
    if t.cube_compatible != cube_view && !(t.cube_compatible && ty == vk::ImageType::TYPE_2D) {
        return Err(format!("texture {} cube_compatible={} disagrees with view {vt:?}", t.key, t.cube_compatible));
    }
    let flags = if t.cube_compatible { vk::ImageCreateFlags::CUBE_COMPATIBLE } else { flags };
    Ok((vt, ty, flags))
}

#[derive(Debug)]
pub struct TextureLayout {
    pub regions: Vec<vk::BufferImageCopy>,
    pub ranges: Vec<(u64, u64)>,
    pub total: u64,
}

pub fn texture_layout(t: &TextureUploadPlan) -> Result<TextureLayout, String> {
    let format = vk::Format::from_raw(t.vk_format_raw);
    let aspect = vk_format_aspect(format);
    if aspect.contains(vk::ImageAspectFlags::STENCIL) {
        return Err(format!("texture {} has stencil-bearing format {format:?}", t.key));
    }
    let (bytes, _, _) = texel_block(format).ok_or_else(|| format!("texture {} has unsupported format {format:?}", t.key))?;
    let align = num_lcm(bytes, 4);
    let three_d = vk::ImageViewType::from_raw(t.view_type_raw) == vk::ImageViewType::TYPE_3D;
    if t.mip_levels == 0 || t.array_layers == 0 || (three_d && t.array_layers != 1) {
        return Err(format!("texture {} has {} mips x {} layers", t.key, t.mip_levels, t.array_layers));
    }
    let mut seen = BTreeSet::new();
    let mut regions = Vec::new();
    let mut ranges = Vec::new();
    let mut at = 0u64;
    for s in &t.subresources {
        if s.mip_level >= t.mip_levels || s.array_slice >= t.array_layers {
            return Err(format!("texture {} subresource mip {} slice {} out of range", t.key, s.mip_level, s.array_slice));
        }
        if !seen.insert((s.mip_level, s.array_slice)) {
            return Err(format!("texture {} uploads mip {} slice {} twice", t.key, s.mip_level, s.array_slice));
        }
        let want = mip_extent(t, s.mip_level, three_d);
        if [s.width, s.height, s.depth] != want {
            return Err(format!(
                "texture {} mip {} is {}x{}x{}, expected {want:?}",
                t.key, s.mip_level, s.width, s.height, s.depth
            ));
        }
        let len = subresource_bytes(format, s.width, s.height, s.depth)?;
        if s.bytes.len() as u64 != len {
            return Err(format!(
                "texture {} mip {} slice {} carries {} bytes, expected {len}",
                t.key,
                s.mip_level,
                s.array_slice,
                s.bytes.len()
            ));
        }
        at = at.next_multiple_of(align);
        regions.push(
            vk::BufferImageCopy::default()
                .buffer_offset(at)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(aspect)
                        .mip_level(s.mip_level)
                        .base_array_layer(s.array_slice)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D { width: s.width, height: s.height, depth: s.depth }),
        );
        ranges.push((at, len));
        at += len;
    }
    let expected = u64::from(t.mip_levels) * u64::from(t.array_layers);
    if seen.len() as u64 != expected {
        return Err(format!("texture {} uploads {} of {expected} subresources", t.key, seen.len()));
    }
    Ok(TextureLayout { regions, ranges, total: at.max(4) })
}

fn num_lcm(a: u64, b: u64) -> u64 {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a / x * b
}

pub fn check_texel_elements(byte_len: u64, block: u64, max_elements: u32) -> Result<(), String> {
    if block == 0 || byte_len % block != 0 {
        return Err(format!("texel view of {byte_len} bytes is not a whole number of {block}-byte texels"));
    }
    if byte_len / block > u64::from(max_elements) {
        return Err(format!("texel view of {} texels exceeds maxTexelBufferElements {max_elements}", byte_len / block));
    }
    Ok(())
}

pub const MAX_SET0_SSBO_RANGE: u64 = 0xFFFF_FFE0;

// Mirrors production `floor_set0_ssbo_range`: capped below the D3 sentinel, floored to 4-byte dwords, `< 4` becomes null.
pub fn floor_set0_ssbo_range(range: u64, max_storage_range: u64) -> Option<u64> {
    let cap = if max_storage_range == 0 {
        MAX_SET0_SSBO_RANGE
    } else {
        max_storage_range.min(MAX_SET0_SSBO_RANGE)
    };
    let floored = range.min(cap) & !3;
    (floored >= 4).then_some(floored)
}

pub fn unpack_x8_d24_unorm_to_f32(src: &[u8]) -> Result<Vec<u8>, String> {
    if !src.len().is_multiple_of(4) {
        return Err(format!("X8_D24_UNORM source has {} bytes, not a multiple of 4", src.len()));
    }
    let mut out = Vec::with_capacity(src.len());
    for chunk in src.chunks_exact(4) {
        let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let depth = ((w & 0x00ff_ffff) as f32) / 16_777_215.0;
        out.extend_from_slice(&depth.to_le_bytes());
    }
    Ok(out)
}

pub fn set0_ssbo_descriptor_info(
    buffer: vk::Buffer,
    offset: u64,
    byte_len: u64,
    max_storage_range: u32,
) -> vk::DescriptorBufferInfo {
    match floor_set0_ssbo_range(byte_len, u64::from(max_storage_range)) {
        Some(floored) => vk::DescriptorBufferInfo { buffer, offset, range: floored },
        None => vk::DescriptorBufferInfo { buffer: vk::Buffer::null(), offset: 0, range: vk::WHOLE_SIZE },
    }
}

pub fn pipeline_robustness_ssbo2_info(
    enabled: bool,
) -> Option<vk::PipelineRobustnessCreateInfoEXT<'static>> {
    enabled.then(|| {
        vk::PipelineRobustnessCreateInfoEXT::default()
            .storage_buffers(vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2)
            .uniform_buffers(vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT)
            .vertex_inputs(vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT)
            .images(vk::PipelineRobustnessImageBehaviorEXT::DEVICE_DEFAULT)
    })
}

pub fn check_storage_range(range: u64, max_range: u32) -> Result<(), String> {
    if range > u64::from(max_range) {
        return Err(format!("storage buffer range {range} exceeds maxStorageBufferRange {max_range}"));
    }
    Ok(())
}

pub fn validate_set0_slots(slots: &[Set0SlotBinding]) -> Result<(), String> {
    validate_set0_slots_for_layout(slots, ReplayHeapLayout::default())
}

pub fn validate_set0_slots_for_layout(
    slots: &[Set0SlotBinding],
    layout: ReplayHeapLayout,
) -> Result<(), String> {
    let first_live = layout.first_live_slot();
    let mut seen = BTreeSet::new();
    for s in slots {
        let in_title_heap = layout.has_resource_heap && s.slot < layout.title_limit;
        let in_live_table = (first_live..layout.view_null).contains(&s.slot);
        if !in_title_heap && !in_live_table {
            return Err(if layout.has_resource_heap {
                format!(
                    "set-0 slot {} is outside title heap 0..{} and live range {first_live}..{}",
                    s.slot, layout.title_limit, layout.view_null
                )
            } else {
                format!(
                    "set-0 slot {} is outside the live range {first_live}..{}",
                    s.slot, layout.view_null
                )
            });
        }
        if !seen.insert(s.slot) {
            return Err(format!("set-0 slot {} bound twice", s.slot));
        }
    }
    Ok(())
}

fn heap_sampler_params(
    words: &[u32],
    max_lod_bias: f32,
    max_anisotropy: f32,
) -> Result<SamplerParams, String> {
    match words.len() {
        4 => {
            let s = StaticSampler::from_words([words[0], words[1], words[2], words[3]]);
            static_sampler_params(&s, max_lod_bias, max_anisotropy)
        }
        13 => {
            let f = words[0];
            if f & !0x1d5 != 0 {
                return Err(format!("unknown D3D12_FILTER bits {f:#x}"));
            }
            let aniso = f & 0x40 != 0;
            if aniso && f & 0x15 != 0x15 {
                return Err(format!("anisotropic D3D12_FILTER {f:#x} without linear min/mag/mip bits"));
            }
            let (compare, reduction) = match (f >> 7) & 3 {
                0 => (None, vk::SamplerReductionMode::WEIGHTED_AVERAGE),
                1 => (Some(d3d12_compare_op(words[6])?), vk::SamplerReductionMode::WEIGHTED_AVERAGE),
                2 => (None, vk::SamplerReductionMode::MIN),
                _ => (None, vk::SamplerReductionMode::MAX),
            };
            let lin = |bit: u32| if aniso || f & bit != 0 { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
            let mip = if aniso || f & 0x01 != 0 { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST };
            let address = [
                d3d12_address_mode(words[1])?,
                d3d12_address_mode(words[2])?,
                d3d12_address_mode(words[3])?,
            ];
            let bias = max_lod_bias.abs();
            let raw_bias = f32::from_bits(words[4]);
            let mip_lod_bias = if raw_bias.is_finite() { raw_bias.clamp(-bias, bias) } else { 0.0 };
            let border = match [
                f32::from_bits(words[7]),
                f32::from_bits(words[8]),
                f32::from_bits(words[9]),
                f32::from_bits(words[10]),
            ] {
                [0.0, 0.0, 0.0, 0.0] => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
                [0.0, 0.0, 0.0, 1.0] => vk::BorderColor::FLOAT_OPAQUE_BLACK,
                [1.0, 1.0, 1.0, 1.0] => vk::BorderColor::FLOAT_OPAQUE_WHITE,
                other => {
                    return Err(format!("custom border color {other:?} is not supported in veprof_replay"));
                }
            };
            let min_lod = f32::from_bits(words[11]);
            let max_lod = f32::from_bits(words[12]).max(min_lod);
            Ok(SamplerParams {
                mag: lin(0x04),
                min: lin(0x10),
                mip,
                address,
                anisotropy: (aniso && words[5] > 1).then(|| (words[5].clamp(1, 16) as f32).min(max_anisotropy)),
                compare,
                reduction,
                border,
                mip_lod_bias,
                min_lod,
                max_lod,
            })
        }
        other => Err(format!("ResourceHeap sampler has {other} words (expected 4 or 13)")),
    }
}

pub fn buffer_usage(flags: u32) -> Result<vk::BufferUsageFlags, String> {
    if flags & !KNOWN_BUF_USAGE != 0 {
        return Err(format!("unknown buffer usage bits {:#x}", flags & !KNOWN_BUF_USAGE));
    }
    let mut u = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST;
    for (bit, usage) in [
        (BUF_USAGE_UNIFORM_TEXEL, vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER),
        (BUF_USAGE_STORAGE_TEXEL, vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER),
        (BUF_USAGE_VERTEX, vk::BufferUsageFlags::VERTEX_BUFFER),
        (BUF_USAGE_INDEX, vk::BufferUsageFlags::INDEX_BUFFER),
        (BUF_USAGE_INDIRECT, vk::BufferUsageFlags::INDIRECT_BUFFER),
    ] {
        if flags & bit != 0 {
            u |= usage;
        }
    }
    Ok(u)
}

fn combo_dispatch_ok(combo: StageCombo, dispatch: &ReplayDispatch) -> bool {
    use ReplayDispatch as D;
    match combo {
        StageCombo::Compute => matches!(
            dispatch,
            D::ComputeDirect { .. } | D::ComputeSplit { .. } | D::ComputeIndirectDirect { .. } | D::ComputeIndirectSplit { .. }
        ),
        StageCombo::VertexPixel | StageCombo::VertexOnly => matches!(
            dispatch,
            D::Draw { .. } | D::DrawIndexed { .. } | D::DrawIndirect { .. } | D::DrawIndexedIndirect { .. }
        ),
        StageCombo::MeshPixel | StageCombo::MeshOnly => matches!(dispatch, D::Mesh { .. } | D::MeshIndirect { .. }),
    }
}

pub fn validate_graphics_indirect_dispatch(plan: &ReplayPlan, profile: &TargetDeviceProfile) -> Result<(), String> {
    use ReplayDispatch as D;
    let (args_buf_idx, count_buf_idx, stride, max_count, effective_count, record, what) = match &plan.dispatch {
        D::DrawIndirect { args_buf_idx, count_buf_idx, stride, max_count, effective_count } => {
            (*args_buf_idx, *count_buf_idx, *stride, *max_count, *effective_count, DRAW_INDIRECT_RECORD_BYTES, "draw indirect")
        }
        D::DrawIndexedIndirect { args_buf_idx, count_buf_idx, stride, max_count, effective_count } => (
            *args_buf_idx,
            *count_buf_idx,
            *stride,
            *max_count,
            *effective_count,
            DRAW_INDEXED_INDIRECT_RECORD_BYTES,
            "draw indexed indirect",
        ),
        D::MeshIndirect { args_buf_idx, count_buf_idx, stride, max_count, effective_count } => {
            (*args_buf_idx, *count_buf_idx, *stride, *max_count, *effective_count, MESH_INDIRECT_RECORD_BYTES, "mesh indirect")
        }
        _ => return Ok(()),
    };
    if max_count == 0 || effective_count > max_count || max_count > profile.max_draw_indirect_count {
        return Err(format!(
            "{what} max_count {max_count} effective_count {effective_count} (device max {})",
            profile.max_draw_indirect_count
        ));
    }
    if stride < record || !stride.is_multiple_of(4) {
        return Err(format!("{what} stride {stride} is not a 4-aligned stride of at least {record} bytes"));
    }
    fn indirect_bytes<'p>(plan: &'p ReplayPlan, idx: usize, what: &str, role: &str) -> Result<&'p [u8], String> {
        let b = plan.buffers.get(idx).ok_or_else(|| format!("{what} {role} names missing buffer {idx}"))?;
        if b.usage_flags & BUF_USAGE_INDIRECT == 0 {
            return Err(format!("{what} {role} buffer {} lacks BUF_USAGE_INDIRECT", b.key));
        }
        Ok(&b.bytes)
    }
    let indirect = |idx: usize, role: &'static str| indirect_bytes(plan, idx, what, role);
    let args = indirect(args_buf_idx, "args")?;
    let need = u64::from(max_count) * u64::from(stride);
    if (args.len() as u64) < need {
        return Err(format!("{what} args buffer holds {} bytes, needs {need}", args.len()));
    }
    let counted = match count_buf_idx {
        Some(ci) => indirect_effective_count(max_count, true, Some(indirect(ci, "count")?))
            .ok_or_else(|| format!("{what} count buffer holds fewer than 4 bytes"))?,
        None => max_count,
    };
    if counted != effective_count {
        return Err(format!("{what} executes {counted} draws, plan says {effective_count}"));
    }
    if matches!(plan.dispatch, D::DrawIndexedIndirect { .. }) && plan.index_buffer.is_none() {
        return Err(format!("{what} without an index buffer"));
    }
    if matches!(plan.dispatch, D::MeshIndirect { .. }) {
        for i in 0..effective_count {
            let groups: [u32; 3] = indirect_record_words(args, stride, i)
                .ok_or_else(|| format!("{what} record {i} lies past the args buffer"))?;
            if !mesh_groups_within(profile, groups) {
                check_groups(groups, profile.max_mesh_work_group_count, &format!("{what} record {i}"))?;
                return Err(format!(
                    "{what} record {i} {groups:?} exceeds maxMeshWorkGroupTotalCount {}",
                    profile.max_mesh_work_group_total_count
                ));
            }
        }
    }
    Ok(())
}

fn blend_rt(gs: &DecodedGraphicsState, i: usize) -> DecodedBlendRt {
    if gs.blend.independent_blend { gs.blend.targets[i] } else { gs.blend.targets[0] }
}

fn blend_attachment(rt: &DecodedBlendRt, hole: bool) -> Result<vk::PipelineColorBlendAttachmentState, String> {
    let mask = vk::ColorComponentFlags::from_raw(u32::from(rt.write_mask & 0xf));
    if hole || !rt.blend_enable {
        return Ok(vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(if hole { vk::ColorComponentFlags::empty() } else { mask }));
    }
    let factors = [
        d3d12_blend_factor(rt.src_blend)?,
        d3d12_blend_factor(rt.dst_blend)?,
        d3d12_blend_factor(rt.src_blend_alpha)?,
        d3d12_blend_factor(rt.dst_blend_alpha)?,
    ];
    Ok(vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .src_color_blend_factor(factors[0])
        .dst_color_blend_factor(factors[1])
        .color_blend_op(d3d12_blend_op(rt.blend_op)?)
        .src_alpha_blend_factor(factors[2])
        .dst_alpha_blend_factor(factors[3])
        .alpha_blend_op(d3d12_blend_op(rt.blend_op_alpha)?)
        .color_write_mask(mask))
}

fn check_blend_format_features(
    color_formats: &[vk::Format],
    blends: &[vk::PipelineColorBlendAttachmentState],
    format_properties: impl Fn(vk::Format) -> vk::FormatProperties,
) -> Result<(), String> {
    if color_formats.len() != blends.len() {
        return Err(format!("{} color formats for {} blend attachments", color_formats.len(), blends.len()));
    }
    for (slot, (&format, blend)) in color_formats.iter().zip(blends).enumerate() {
        if blend.blend_enable != vk::TRUE {
            continue;
        }
        let have = format_properties(format).optimal_tiling_features;
        if !have.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND) {
            return Err(format!("color attachment {slot} blends into {format:?}, which lacks COLOR_ATTACHMENT_BLEND"));
        }
    }
    Ok(())
}

fn uses_src1(a: &vk::PipelineColorBlendAttachmentState) -> bool {
    let src1 = [
        vk::BlendFactor::SRC1_COLOR,
        vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        vk::BlendFactor::SRC1_ALPHA,
        vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
    ];
    a.blend_enable == vk::TRUE
        && [a.src_color_blend_factor, a.dst_color_blend_factor, a.src_alpha_blend_factor, a.dst_alpha_blend_factor]
            .iter()
            .any(|f| src1.contains(f))
}

pub fn stencil_face(
    op: &DecodedStencilOp,
    read_mask: u8,
    write_mask: u8,
    stencil_ref: Option<u32>,
) -> Result<vk::StencilOpState, String> {
    let func = d3d12_compare_op(op.func)?;
    let ops = [d3d12_stencil_op(op.fail_op)?, d3d12_stencil_op(op.depth_fail_op)?, d3d12_stencil_op(op.pass_op)?];
    let ref_matters = !matches!(func, vk::CompareOp::NEVER | vk::CompareOp::ALWAYS) || ops.contains(&vk::StencilOp::REPLACE);
    let reference = match stencil_ref {
        Some(r) => r,
        None if ref_matters => {
            return Err("stencil test reads the stencil reference, which the replay plan does not carry".into());
        }
        None => 0,
    };
    Ok(vk::StencilOpState {
        fail_op: ops[0],
        pass_op: ops[2],
        depth_fail_op: ops[1],
        compare_op: func,
        compare_mask: u32::from(read_mask),
        write_mask: u32::from(write_mask),
        reference,
    })
}

pub fn uses_blend_constants(a: &vk::PipelineColorBlendAttachmentState) -> bool {
    let constant = [
        vk::BlendFactor::CONSTANT_COLOR,
        vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        vk::BlendFactor::CONSTANT_ALPHA,
        vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
    ];
    a.blend_enable == vk::TRUE
        && [a.src_color_blend_factor, a.dst_color_blend_factor, a.src_alpha_blend_factor, a.dst_alpha_blend_factor]
            .iter()
            .any(|f| constant.contains(f))
}

fn format_has(dev: &TargetDevice, format: vk::Format, want: vk::FormatFeatureFlags, buffer: bool) -> Result<(), String> {
    let p = dev.format_properties(format);
    let have = if buffer { p.buffer_features } else { p.optimal_tiling_features };
    if have.contains(want) {
        Ok(())
    } else {
        Err(format!("{}: {format:?} lacks {want:?}", dev.label()))
    }
}

fn ordered_stages(plan: &ReplayPlan) -> Result<Vec<&super::types::TranslatedStageModule>, String> {
    let roles = plan.stage_combo.roles();
    if plan.stages.len() != roles.len() {
        return Err(format!("{} plan has {} stages, expected {roles:?}", plan.stage_combo.as_str(), plan.stages.len()));
    }
    roles
        .iter()
        .map(|r| {
            let mut it = plan.stages.iter().filter(|s| s.role == *r);
            match (it.next(), it.next()) {
                (Some(s), None) => Ok(s),
                _ => Err(format!("{} plan must carry exactly one {r:?} stage", plan.stage_combo.as_str())),
            }
        })
        .collect()
}

fn conservative_raster_state(
    conservative_raster: u32,
    supported: bool,
) -> Result<Option<vk::PipelineRasterizationConservativeStateCreateInfoEXT<'static>>, String> {
    if conservative_raster == 0 {
        return Ok(None);
    }
    if !supported {
        return Err(
            "conservative rasterization requested but VK_EXT_conservative_rasterization is unsupported on device".into(),
        );
    }
    Ok(Some(
        vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
            .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE)
            .extra_primitive_overestimation_size(0.0),
    ))
}

fn build_depth_stencil_state(
    ds: &DecodedDepthStencilState,
    has_depth_att: bool,
    depth_bounds_supported: bool,
    depth_bounds: Option<(f32, f32)>,
    stencil_ref: Option<u32>,
) -> Result<vk::PipelineDepthStencilStateCreateInfo<'static>, String> {
    if !has_depth_att {
        return Ok(vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(false)
            .depth_write_enable(false)
            .depth_compare_op(vk::CompareOp::ALWAYS)
            .stencil_test_enable(false)
            .depth_bounds_test_enable(false));
    }
    let mut depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(ds.depth_enable)
        .depth_write_enable(ds.depth_enable && ds.depth_write_mask != 0)
        .depth_compare_op(if ds.depth_enable { d3d12_compare_op(ds.depth_func)? } else { vk::CompareOp::ALWAYS })
        .stencil_test_enable(ds.stencil_enable);
    if ds.stencil_enable {
        depth_stencil = depth_stencil
            .front(stencil_face(&ds.front, ds.stencil_read_mask, ds.stencil_write_mask, stencil_ref)?)
            .back(stencil_face(&ds.back, ds.stencil_read_mask, ds.stencil_write_mask, stencil_ref)?);
    }
    if ds.depth_bounds_test_enable {
        if !depth_bounds_supported {
            return Err("depth bounds test requested but device depthBounds is unsupported".into());
        }
        let Some((min_b, max_b)) = depth_bounds else {
            return Err("depth bounds test enabled but replay plan carries no depth_bounds".into());
        };
        depth_stencil = depth_stencil
            .depth_bounds_test_enable(true)
            .min_depth_bounds(min_b)
            .max_depth_bounds(max_b);
    }
    Ok(depth_stencil)
}

fn resolve_view_patch_va(p: &ViewAddressPatch, buffer_ranges: &[(u64, u64)]) -> Result<u64, String> {
    let &(base_va, buf_len) = buffer_ranges
        .get(p.buf_idx)
        .ok_or_else(|| format!("view address patch names missing buffer {}", p.buf_idx))?;
    if p.byte_offset > buf_len {
        return Err(format!("view address patch offset {} exceeds {buf_len}-byte buffer {}", p.byte_offset, p.buf_idx));
    }
    base_va.checked_add(p.byte_offset).ok_or_else(|| "view address patch VA overflow".into())
}

fn attachment_format(a: &AttachmentPlan) -> vk::Format {
    vk::Format::from_raw(a.vk_format_raw)
}

pub fn build_pipeline_for_plan<'d>(
    dev: &'d TargetDevice,
    plan: &ReplayPlan,
    cache: vk::PipelineCache,
    flags: vk::PipelineCreateFlags,
    feedback: Option<&mut vk::PipelineCreationFeedbackCreateInfo<'_>>,
) -> Result<PipelineCreation<'d>, String> {
    build_pipeline(dev, plan, cache, flags, feedback, false, false)
}

/// The plan's graphics pipeline from libraries for its stages before the pixels, its pixel stage and its targets, linked without link-time optimisation: what the game draws with first.
pub fn build_linked_pipeline<'d>(dev: &'d TargetDevice, plan: &ReplayPlan) -> Result<Box<PipelineBundle<'d>>, String> {
    dev.with_persistent_cache(|cache| build_linked_pipeline_in(dev, plan, cache, vk::PipelineCreateFlags::empty()))
}

/// [`build_linked_pipeline`] with a cache of the caller's.
pub fn build_linked_pipeline_in<'d>(dev: &'d TargetDevice, plan: &ReplayPlan, cache: vk::PipelineCache, flags: vk::PipelineCreateFlags) -> Result<Box<PipelineBundle<'d>>, String> {
    match build_pipeline(dev, plan, cache, flags, None, false, true)? {
        PipelineCreation::Created(bundle) => Ok(bundle),
        PipelineCreation::CompileRequired => Err("pipeline creation reported compile-required without being asked to".into()),
    }
}

fn build_pipeline<'d>(
    dev: &'d TargetDevice,
    plan: &ReplayPlan,
    cache: vk::PipelineCache,
    flags: vk::PipelineCreateFlags,
    feedback: Option<&mut vk::PipelineCreationFeedbackCreateInfo<'_>>,
    rasterizer_discard: bool,
    linked: bool,
) -> Result<PipelineCreation<'d>, String> {
    if dev.game.is_some() {
        if flags != vk::PipelineCreateFlags::empty() || feedback.is_some() || rasterizer_discard {
            return Err(format!("the engine makes its programs without {flags:?}, feedback or rasterizer discard; only the old form has them"));
        }
        return engine_desc::build(dev, plan).map(PipelineCreation::Created);
    }
    dev.usable()?;
    if !combo_dispatch_ok(plan.stage_combo, &plan.dispatch) {
        return Err(format!("{} plan cannot issue {:?}", plan.stage_combo.as_str(), plan.dispatch));
    }
    let stages = ordered_stages(plan)?;
    let compute = plan.stage_combo == StageCombo::Compute;
    if compute && (plan.rect_list_gs_words.is_some() || !plan.static_samplers_ps.is_empty()) {
        return Err("compute plan carries graphics-only state".into());
    }
    let has_pixel = stages.iter().any(|s| s.role == StageRole::Pixel);
    if !has_pixel && !plan.static_samplers_ps.is_empty() {
        return Err("plan without a pixel stage carries pixel static samplers".into());
    }
    let rect_gs = plan.rect_list_gs_words.as_deref();
    if rect_gs.is_some() && !stages.iter().any(|s| s.role == StageRole::Vertex) {
        return Err("rect-list geometry stage needs a vertex stage".into());
    }
    validate_stage_wave_roles(plan)?;
    let view_array_len = plan.heap_layout.view_array_len();
    let color_attachments = plan.color_attachments.iter().flatten().count() as u32;
    validate_pipeline_layout_limits_for_heap(
        &dev.profile_for(plan.target),
        plan.static_samplers_stage0.len(),
        plan.static_samplers_ps.len(),
        color_attachments,
        view_array_len,
    )
    .map_err(|e| format!("{}: {e}", dev.label()))?;
    let mut scope = Scope::new(dev);
    let d = scope.d();
    let binding = dev.binding();
    let flags = flags | binding.pipeline_flags();
    let stage0_vis = stages
        .iter()
        .filter(|s| s.role != StageRole::Pixel)
        .fold(vk::ShaderStageFlags::empty(), |acc, s| acc | s.role.vk_stage());
    let mut all_vis = stages.iter().fold(vk::ShaderStageFlags::empty(), |acc, s| acc | s.role.vk_stage());
    if rect_gs.is_some() {
        all_vis |= vk::ShaderStageFlags::GEOMETRY;
    }

    let limits = dev.limits;
    let mut stage0_samplers = Vec::new();
    for s in &plan.static_samplers_stage0 {
        let p = static_sampler_params(s, limits.max_sampler_lod_bias, limits.max_sampler_anisotropy)?;
        stage0_samplers.push(create_sampler(&mut scope, &p)?);
    }
    let mut ps_samplers = Vec::new();
    for s in &plan.static_samplers_ps {
        let p = static_sampler_params(s, limits.max_sampler_lod_bias, limits.max_sampler_anisotropy)?;
        ps_samplers.push(create_sampler(&mut scope, &p)?);
    }

    let plain_layouts = |scope: &mut Scope<'_>| -> Result<[vk::DescriptorSetLayout; 3], String> {
        let mut set0_bindings: Vec<vk::DescriptorSetLayoutBinding> = SET0_ARRAY_BINDINGS
            .iter()
            .map(|&(b, ty)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(ty)
                    .descriptor_count(view_array_len)
                    .stage_flags(all_vis)
            })
            .collect();
        set0_bindings.push(
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_SAMPLER_HEAP)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(REPLAY_SAMPLER_HEAP_LEN)
                .stage_flags(all_vis),
        );
        let binding_flags = vec![vk::DescriptorBindingFlags::PARTIALLY_BOUND; set0_bindings.len()];
        let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let set0_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&set0_bindings).push_next(&mut flags_info);
        let sampler_bindings = |n: usize, vis: vk::ShaderStageFlags| -> Vec<vk::DescriptorSetLayoutBinding> {
            (0..n as u32)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(vis)
                })
                .collect()
        };
        let set1 = sampler_bindings(stage0_samplers.len(), stage0_vis);
        let set2 = sampler_bindings(ps_samplers.len(), vk::ShaderStageFlags::FRAGMENT);
        let mut set_layouts = [vk::DescriptorSetLayout::null(); 3];
        for (i, info) in [
            set0_info,
            vk::DescriptorSetLayoutCreateInfo::default().bindings(&set1),
            vk::DescriptorSetLayoutCreateInfo::default().bindings(&set2),
        ]
        .iter()
        .enumerate()
        {
            let l = unsafe { d.create_descriptor_set_layout(info, None) }.map_err(|e| format!("set {i} layout: {e:?}"))?;
            scope.owned.set_layouts.push(l);
            set_layouts[i] = l;
        }
        Ok(set_layouts)
    };
    let set_layouts = match binding {
        Binding::Engine => return Err("the engine's own programs are made above".into()),
        Binding::Sets => plain_layouts(&mut scope)?,
        Binding::Game => {
            let made = game_set::layouts(dev, plan.records.is_some(), [&stage0_samplers, &ps_samplers])?;
            scope.owned.set_layouts.extend(made);
            made
        }
    };
    // The game links its draws from libraries, which want the flag; a compute layout must not have it.
    let layout_flags = if (binding == Binding::Game || linked) && !compute && dev.pipeline_library { vk::PipelineLayoutCreateFlags::INDEPENDENT_SETS_EXT } else { vk::PipelineLayoutCreateFlags::empty() };
    let push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::ALL)
        .offset(0)
        .size(if plan.records.is_some() { vesuvite_gpu_abi::RECORDS_PUSH_SIZE } else { PUSH_CONSTANTS_SIZE })];
    let layout = unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().flags(layout_flags).set_layouts(&set_layouts).push_constant_ranges(&push),
            None,
        )
    }
    .map_err(|e| format!("pipeline layout: {e:?}"))?;
    scope.owned.pipeline_layouts.push(layout);
    let mut dynamic = None;

    struct StageSpec<'w> {
        flag: vk::ShaderStageFlags,
        words: &'w [u32],
        pin: Option<u32>,
        full: bool,
    }
    let mut specs = Vec::new();
    for s in &stages {
        let evidence = *plan
            .stage_waves
            .get(&s.role)
            .ok_or_else(|| format!("plan has no wave evidence for {:?}", s.role))?;
        let (pin, full) = stage_subgroup_pin(s.role, evidence, s.required_subgroup_size, &dev.caps())?;
        if s.role == StageRole::Compute {
            let deriv = spirv_compute_derivatives(&s.spirv_words)?;
            let missing = (deriv.ext_khr && !dev.compute_derivatives_khr)
                || (deriv.ext_nv && !dev.compute_derivatives_nv)
                || (deriv.quads && !dev.compute_derivative_quads)
                || (deriv.linear && !dev.compute_derivative_linear);
            if missing {
                return Err(format!("{} lacks compute shader derivatives {deriv:?}", dev.label()));
            }
        }
        specs.push(StageSpec { flag: s.role.vk_stage(), words: &s.spirv_words, pin, full });
        if s.role == StageRole::Vertex
            && let Some(gs) = rect_gs
        {
            let evidence = *plan
                .stage_waves
                .get(&StageRole::Geometry)
                .ok_or("rect-list plan has no wave evidence for the generated Geometry stage")?;
            let (pin, full) = stage_subgroup_pin(StageRole::Geometry, evidence, None, &dev.caps())?;
            specs.push(StageSpec { flag: StageRole::Geometry.vk_stage(), words: gs, pin, full });
        }
    }
    let mut modules = Vec::new();
    for spec in &specs {
        let m = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spec.words), None) }
            .map_err(|e| format!("{:?} shader module: {e:?}", spec.flag))?;
        scope.owned.modules.push(m);
        modules.push(m);
    }
    let mut reqs: Vec<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo> =
        specs.iter().map(|_| vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()).collect();
    let stage_infos: Vec<vk::PipelineShaderStageCreateInfo> = specs
        .iter()
        .zip(&modules)
        .zip(reqs.iter_mut())
        .map(|((spec, &m), req)| {
            let mut st = vk::PipelineShaderStageCreateInfo::default().stage(spec.flag).module(m).name(c"main");
            if spec.full {
                st = st.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
            if let Some(w) = spec.pin {
                *req = req.required_subgroup_size(w);
                st = st.push_next(req);
            }
            st
        })
        .collect();

    let mut robustness = pipeline_robustness_ssbo2_info(dev.has_pipeline_robustness_ssbo2);
    let (created, bind_point) = if compute {
        let mut info = vk::ComputePipelineCreateInfo::default().flags(flags).stage(stage_infos[0]).layout(layout);
        if let Some(rob) = robustness.as_mut() {
            info = info.push_next(rob);
        }
        if let Some(fb) = feedback {
            info = info.push_next(fb);
        }
        (unsafe { d.create_compute_pipelines(cache, &[info], None) }, vk::PipelineBindPoint::COMPUTE)
    } else {
        let gs = plan.graphics_state.as_ref().ok_or("graphics plan has no decoded graphics state")?;
        let extent = plan.viewport_extent.ok_or("graphics plan has no viewport extent")?;
        let mesh = stages.iter().any(|s| s.role == StageRole::Mesh);
        if gs.sample_count > 1 {
            return Err(format!("{}x MSAA targets are not replayable", gs.sample_count));
        }
        if plan.color_attachments.len() > 8 {
            return Err(format!("{} color attachments", plan.color_attachments.len()));
        }
        let mut color_formats = Vec::new();
        let mut blends = Vec::new();
        for (i, a) in plan.color_attachments.iter().enumerate() {
            match a {
                Some(a) => {
                    if a.slot as usize != i || a.is_depth {
                        return Err(format!("color attachment {i} has slot {} depth={}", a.slot, a.is_depth));
                    }
                    color_formats.push(attachment_format(a));
                    blends.push(blend_attachment(&blend_rt(gs, i), false)?);
                }
                None => {
                    color_formats.push(vk::Format::UNDEFINED);
                    blends.push(blend_attachment(&DecodedBlendRt::default(), true)?);
                }
            }
        }
        check_blend_format_features(&color_formats, &blends, |f| dev.format_properties(f))
            .map_err(|e| format!("{}: {e}", dev.label()))?;
        if blends.iter().any(uses_src1) && blends.len() != 1 {
            return Err(format!("dual-source blending with {} color attachments", blends.len()));
        }
        let rt0 = gs.blend.targets[0];
        let (logic_enable, logic_op) = if rt0.logic_op_enable && !blends.is_empty() {
            (true, d3d12_logic_op(rt0.logic_op)?)
        } else {
            (false, vk::LogicOp::NO_OP)
        };
        let blend_constants = match plan.blend_constants {
            Some(c) => c,
            None if blends.iter().any(uses_blend_constants) => {
                return Err("blending reads the blend factor, which the replay plan does not carry".into());
            }
            None => [0.0; 4],
        };
        let blend = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(logic_enable)
            .logic_op(logic_op)
            .attachments(&blends)
            .blend_constants(blend_constants);
        let (depth_format, stencil_format) = match &plan.depth_attachment {
            Some(a) => {
                let f = attachment_format(a);
                let aspect = vk_format_aspect(f);
                if !a.is_depth || !aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
                    return Err(format!("depth attachment {} has non-depth format {f:?}", a.key));
                }
                (
                    if aspect.contains(vk::ImageAspectFlags::DEPTH) { f } else { vk::Format::UNDEFINED },
                    if aspect.contains(vk::ImageAspectFlags::STENCIL) { f } else { vk::Format::UNDEFINED },
                )
            }
            None => (vk::Format::UNDEFINED, vk::Format::UNDEFINED),
        };
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(depth_format)
            .stencil_attachment_format(stencil_format);
        let r = &gs.rasterizer;
        let polygon_mode = match r.fill_mode {
            2 => vk::PolygonMode::LINE,
            3 => vk::PolygonMode::FILL,
            m => return Err(format!("unknown D3D12_FILL_MODE {m}")),
        };
        let cull_mode = match r.cull_mode {
            1 => vk::CullModeFlags::NONE,
            2 => vk::CullModeFlags::FRONT,
            3 => vk::CullModeFlags::BACK,
            c => return Err(format!("unknown D3D12_CULL_MODE {c}")),
        };
        let depth_bias = r.depth_bias != 0 || r.slope_scaled_depth_bias != 0.0;
        let mut conservative = conservative_raster_state(r.conservative_raster, dev.conservative_raster_supported)
            .map_err(|e| format!("{}: {e}", dev.label()))?;
        let mut raster = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(!r.depth_clip_enable)
            .rasterizer_discard_enable(rasterizer_discard)
            .polygon_mode(polygon_mode)
            .cull_mode(cull_mode)
            .front_face(if r.front_ccw { vk::FrontFace::COUNTER_CLOCKWISE } else { vk::FrontFace::CLOCKWISE })
            .depth_bias_enable(depth_bias)
            .depth_bias_constant_factor(r.depth_bias as f32)
            .depth_bias_clamp(r.depth_bias_clamp)
            .depth_bias_slope_factor(r.slope_scaled_depth_bias)
            .line_width(1.0);
        if let Some(cons) = conservative.as_mut() {
            raster = raster.push_next(cons);
        }
        let sample_mask = [gs.sample_mask];
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1)
            .sample_mask(&sample_mask)
            .alpha_to_coverage_enable(gs.blend.alpha_to_coverage);
        let depth_stencil = build_depth_stencil_state(
            &gs.depth_stencil,
            plan.depth_attachment.is_some(),
            dev.depth_bounds_supported,
            plan.depth_bounds,
            plan.stencil_ref,
        )
        .map_err(|e| format!("{}: {e}", dev.label()))?;
        let (viewport, scissor) = plan.raster_area.map_or_else(|| production_viewport(extent), |a| a.to_vk(extent));
        let viewports = [viewport];
        let scissors = [scissor];
        let viewport_state = vk::PipelineViewportStateCreateInfo::default().viewports(&viewports).scissors(&scissors);

        let input = if mesh {
            if !gs.resolved_vertex_attrs.is_empty() || !plan.vertex_buffers.is_empty() {
                return Err("mesh plan carries vertex input state".into());
            }
            VertexInputLayout::default()
        } else {
            vertex_input_layout(&gs.resolved_vertex_attrs, &plan.vertex_buffers, dev.divisor_zero)
                .map_err(|e| format!("{}: {e}", dev.label()))?
        };
        for a in &input.attributes {
            format_has(dev, a.format, vk::FormatFeatureFlags::VERTEX_BUFFER, true)?;
        }
        let mut divisor_state = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default().vertex_binding_divisors(&input.divisors);
        let mut vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&input.bindings)
            .vertex_attribute_descriptions(&input.attributes);
        if !input.divisors.is_empty() {
            vertex_input = vertex_input.push_next(&mut divisor_state);
        }
        if (gs.captured_topology, gs.primitive_restart_enable) != (plan.captured_topology, plan.primitive_restart_enable) {
            return Err(format!(
                "plan topology {}/restart={} disagrees with decoded graphics state {}/restart={}",
                plan.captured_topology, plan.primitive_restart_enable, gs.captured_topology, gs.primitive_restart_enable
            ));
        }
        let (topology, restart) = if mesh {
            (vk::PrimitiveTopology::TRIANGLE_LIST, false)
        } else {
            ia_topology(plan.captured_topology, plan.primitive_restart_enable, rect_gs.is_some())?
        };
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(topology)
            .primitive_restart_enable(restart);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .stages(&stage_infos)
            .viewport_state(&viewport_state)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .layout(layout)
            .push_next(&mut rendering);
        if !mesh {
            info = info.vertex_input_state(&vertex_input).input_assembly_state(&assembly);
        }
        if let Some(rob) = robustness.as_mut() {
            info = info.push_next(rob);
        }
        let feedback_asked = feedback.is_some();
        if let Some(fb) = feedback {
            info = info.push_next(fb);
        }
        let made = if linked {
            if feedback_asked || rasterizer_discard {
                return Err("a linked draw takes neither creation feedback nor rasterizer discard".into());
            }
            let mut part_layouts = [layout; 2];
            for (part, other) in part_layouts.iter_mut().zip([2, 1]) {
                let mut sets = set_layouts;
                sets[other] = vk::DescriptorSetLayout::null();
                let info = vk::PipelineLayoutCreateInfo::default().flags(vk::PipelineLayoutCreateFlags::INDEPENDENT_SETS_EXT).set_layouts(&sets).push_constant_ranges(&push);
                *part = unsafe { d.create_pipeline_layout(&info, None) }.map_err(|e| format!("a library's layout: {e:?}"))?;
                scope.owned.pipeline_layouts.push(*part);
            }
            let parts = link::GraphicsParts {
                stages: &stage_infos,
                layout,
                part_layouts,
                color_formats: &color_formats,
                depth_format,
                stencil_format,
                raster,
                multisample: &multisample,
                depth_stencil,
                blend: &blend,
                vertex_input: (!mesh).then_some(&vertex_input),
                assembly: &assembly,
                viewport,
                scissor,
            };
            let (made, state) = link::create(&mut scope, cache, flags, &parts)?;
            dynamic = Some(Box::new(state));
            Ok(vec![made])
        } else {
            unsafe { d.create_graphics_pipelines(cache, &[info], None) }
        };
        (made, vk::PipelineBindPoint::GRAPHICS)
    };
    let pipeline = match created {
        Ok(p) => p[0],
        Err((ps, e)) => {
            for p in ps.into_iter().filter(|p| *p != vk::Pipeline::null()) {
                unsafe { d.destroy_pipeline(p, None) };
            }
            if e == vk::Result::PIPELINE_COMPILE_REQUIRED {
                return Ok(PipelineCreation::CompileRequired);
            }
            return Err(format!("{}: create {} pipeline: {e:?}", dev.label(), plan.stage_combo.as_str()));
        }
    };
    scope.owned.pipelines.push(pipeline);
    Ok(PipelineCreation::Created(Box::new(PipelineBundle {
        made: None,
        _scope: scope,
        pipeline,
        layout,
        set_layouts,
        stage0_samplers,
        ps_samplers,
        bind_point,
        binding,
        dynamic,
    })))
}

pub fn flip_uuid_bit(blob: &[u8], bit: usize) -> Result<(Vec<u8>, [u8; 16]), String> {
    if blob.len() < VK_PIPELINE_CACHE_HEADER_V1_LEN || bit >= 128 {
        return Err(format!("cannot flip UUID bit {bit} of a {}-byte blob", blob.len()));
    }
    let mut out = blob.to_vec();
    out[16 + bit / 8] ^= 1 << (bit % 8);
    let uuid = out[16..32].try_into().expect("16 UUID bytes");
    Ok((out, uuid))
}

pub fn uuid_tamper_verdict(
    loaded: Result<Vec<u8>, CacheBlobError>,
    device_uuid: [u8; 16],
    tampered_uuid: [u8; 16],
) -> Result<(), String> {
    let flipped_bits: u32 = device_uuid.iter().zip(&tampered_uuid).map(|(a, b)| (a ^ b).count_ones()).sum();
    if flipped_bits != 1 {
        return Err(format!("tampered UUID differs from the device UUID in {flipped_bits} bits, expected exactly 1"));
    }
    match loaded {
        Err(CacheBlobError::UuidMismatch { expected, actual }) if expected == device_uuid && actual == tampered_uuid => Ok(()),
        Err(CacheBlobError::UuidMismatch { expected, actual }) => Err(format!(
            "UUID mismatch read expected {expected:02x?} actual {actual:02x?}, not the on-disk 1-bit tamper {tampered_uuid:02x?} of {device_uuid:02x?}"
        )),
        Err(other) => Err(format!("tampered blob was rejected for the wrong reason: {other}")),
        Ok(_) => Err("a blob with a flipped pipeline-cache UUID bit was accepted".into()),
    }
}

pub struct PreparedPipeline<'d> {
    target: TargetId,
    bundle: Box<PipelineBundle<'d>>,
}

const _: fn() = || {
    fn assert_sync<T: Sync>() {}
    fn assert_send<T: Send>() {}
    assert_sync::<ReplayHost>();
    assert_send::<PreparedPipeline<'static>>();
};

pub struct DualGpuPrep<RtxWork, RadvWork, Meta> {
    pub rtx: RtxWork,
    pub radv: RadvWork,
    pub meta: Meta,
}

struct PermitPool {
    state: Mutex<(usize, bool)>,
    cv: Condvar,
}

impl PermitPool {
    fn new(limit: usize) -> Self {
        Self { state: Mutex::new((limit.max(1), false)), cv: Condvar::new() }
    }

    fn acquire(&self) -> Option<PermitGuard<'_>> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.0 == 0 && !st.1 {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if st.1 {
            return None;
        }
        st.0 -= 1;
        Some(PermitGuard { pool: self })
    }

    fn abort(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.1 = true;
        self.cv.notify_all();
    }
}

struct PermitGuard<'a> {
    pool: &'a PermitPool,
}

impl Drop for PermitGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
        st.0 += 1;
        self.pool.cv.notify_one();
    }
}

struct AbortOnPanic<'a>(&'a PermitPool);

impl Drop for AbortOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.abort();
        }
    }
}

struct PendingCase<'p, Meta, RtxOut, RadvOut> {
    meta: Meta,
    permit: PermitGuard<'p>,
    rtx: Option<RtxOut>,
    radv: Option<RadvOut>,
}

// Runs a bounded 3-stage pipeline (CPU prep -> concurrent RTX/RADV runners -> CPU diff) with deterministic output order.
#[allow(clippy::too_many_arguments)]
pub fn run_parallel_dual_gpu_pipeline<Item, RtxWork, RadvWork, Meta, RtxOut, RadvOut, Out>(
    items: &[Item],
    max_in_flight: usize,
    prep_threads: usize,
    diff_threads: usize,
    prep: impl Fn(usize, &Item) -> DualGpuPrep<RtxWork, RadvWork, Meta> + Sync,
    run_rtx: impl Fn(usize, RtxWork) -> RtxOut + Sync,
    run_radv: impl Fn(usize, RadvWork) -> RadvOut + Sync,
    diff: impl Fn(usize, Meta, RtxOut, RadvOut) -> Out + Sync,
) -> Vec<Out>
where
    Item: Sync,
    RtxWork: Send,
    RadvWork: Send,
    Meta: Send,
    RtxOut: Send,
    RadvOut: Send,
    Out: Send,
{
    if items.is_empty() {
        return Vec::new();
    }
    let total = items.len();
    let prep_workers = prep_threads.max(1).min(total);
    let diff_workers = diff_threads.max(1).min(total);
    let permits = PermitPool::new(max_in_flight.max(1));
    let next_idx = AtomicUsize::new(0);
    let pending: Mutex<BTreeMap<usize, PendingCase<'_, Meta, RtxOut, RadvOut>>> = Mutex::new(BTreeMap::new());
    let slots: Mutex<Vec<Option<Out>>> = Mutex::new((0..total).map(|_| None).collect());
    let (diff_tx, diff_rx) = mpsc::channel::<(usize, Meta, RtxOut, RadvOut, PermitGuard<'_>)>();
    let diff_rx = Mutex::new(diff_rx);

    std::thread::scope(|s| {
        let (rtx_tx, rtx_rx) = mpsc::channel::<(usize, RtxWork)>();
        let (radv_tx, radv_rx) = mpsc::channel::<(usize, RadvWork)>();

        for _ in 0..prep_workers {
            let rtx_tx = rtx_tx.clone();
            let radv_tx = radv_tx.clone();
            let permits = &permits;
            let next_idx = &next_idx;
            let pending = &pending;
            let prep = &prep;
            s.spawn(move || {
                let _abort = AbortOnPanic(permits);
                loop {
                    let Some(permit) = permits.acquire() else {
                        break;
                    };
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        drop(permit);
                        break;
                    }
                    let DualGpuPrep { rtx, radv, meta } = prep(idx, &items[idx]);
                    pending
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(idx, PendingCase { meta, permit, rtx: None, radv: None });
                    if rtx_tx.send((idx, rtx)).is_err() || radv_tx.send((idx, radv)).is_err() {
                        pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&idx);
                        break;
                    }
                }
            });
        }
        drop(rtx_tx);
        drop(radv_tx);

        let diff_tx_rtx = diff_tx.clone();
        {
            let permits = &permits;
            let pending = &pending;
            let run_rtx = &run_rtx;
            s.spawn(move || {
                let _abort = AbortOnPanic(permits);
                while let Ok((idx, work)) = rtx_rx.recv() {
                    let out = run_rtx(idx, work);
                    let ready = {
                        let mut map = pending.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(entry) = map.get_mut(&idx) {
                            if entry.radv.is_some() {
                                let done = map.remove(&idx).expect("checked present");
                                Some((idx, done.meta, out, done.radv.expect("checked some"), done.permit))
                            } else {
                                entry.rtx = Some(out);
                                None
                            }
                        } else {
                            None
                        }
                    };
                    if let Some(msg) = ready
                        && diff_tx_rtx.send(msg).is_err()
                    {
                        break;
                    }
                }
            });
        }

        let diff_tx_radv = diff_tx.clone();
        {
            let permits = &permits;
            let pending = &pending;
            let run_radv = &run_radv;
            s.spawn(move || {
                let _abort = AbortOnPanic(permits);
                while let Ok((idx, work)) = radv_rx.recv() {
                    let out = run_radv(idx, work);
                    let ready = {
                        let mut map = pending.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(entry) = map.get_mut(&idx) {
                            if entry.rtx.is_some() {
                                let done = map.remove(&idx).expect("checked present");
                                Some((idx, done.meta, done.rtx.expect("checked some"), out, done.permit))
                            } else {
                                entry.radv = Some(out);
                                None
                            }
                        } else {
                            None
                        }
                    };
                    if let Some(msg) = ready
                        && diff_tx_radv.send(msg).is_err()
                    {
                        break;
                    }
                }
            });
        }
        drop(diff_tx);

        for _ in 0..diff_workers {
            let permits = &permits;
            let diff_rx = &diff_rx;
            let slots = &slots;
            let diff = &diff;
            s.spawn(move || {
                let _abort = AbortOnPanic(permits);
                loop {
                    let msg = {
                        let rx = diff_rx.lock().unwrap_or_else(|e| e.into_inner());
                        rx.recv()
                    };
                    let Ok((idx, meta, rtx_out, radv_out, permit)) = msg else {
                        break;
                    };
                    let out = diff(idx, meta, rtx_out, radv_out);
                    slots.lock().unwrap_or_else(|e| e.into_inner())[idx] = Some(out);
                    drop(permit);
                }
            });
        }
    });

    slots
        .into_inner()
        .unwrap_or_else(|e| e.into_inner())
        .into_iter()
        .enumerate()
        .map(|(i, slot)| slot.unwrap_or_else(|| panic!("parallel pipeline missing output for case #{i}")))
        .collect()
}

impl ReplayHost {
    pub fn build_pipeline_for_target(
        &self,
        target: TargetId,
        plan: &ReplayPlan,
    ) -> Result<PreparedPipeline<'_>, String> {
        if plan.target != target {
            return Err(format!("plan for {} compiled on {target}", plan.target));
        }
        let dev = self.device(target);
        let created = dev.with_persistent_cache(|cache| {
            build_pipeline_for_plan(dev, plan, cache, vk::PipelineCreateFlags::empty(), None)
        })?;
        let bundle = match created {
            PipelineCreation::Created(b) => b,
            PipelineCreation::CompileRequired => {
                return Err(
                    "pipeline creation without FAIL_ON_PIPELINE_COMPILE_REQUIRED reported compile-required".into(),
                );
            }
        };
        Ok(PreparedPipeline { target, bundle })
    }

    pub fn run_prepared_case_typed(
        &self,
        target: TargetId,
        plan: &ReplayPlan,
        prepared: &PreparedPipeline<'_>,
        repeats: usize,
    ) -> Result<(CaseExecutionResult, Vec<TypedOutput>), String> {
        self.run_prepared_case_timed(target, plan, prepared, repeats).map(|(result, outputs, _)| (result, outputs))
    }

    /// `run_prepared_case_typed` plus the GPU time of the slowest repeat, `None` unless every repeat was measured.
    pub fn run_prepared_case_timed(
        &self,
        target: TargetId,
        plan: &ReplayPlan,
        prepared: &PreparedPipeline<'_>,
        repeats: usize,
    ) -> Result<(CaseExecutionResult, Vec<TypedOutput>, Option<Duration>), String> {
        self.run_prepared_case_observed(target, plan, prepared, repeats, |_, _| Ok(()))
    }

    /// `run_prepared_case_timed` that also hands each repeat's typed readback to `observe`.
    pub fn run_prepared_case_observed(
        &self,
        target: TargetId,
        plan: &ReplayPlan,
        prepared: &PreparedPipeline<'_>,
        repeats: usize,
        mut observe: impl FnMut(usize, &[TypedOutput]) -> Result<(), String>,
    ) -> Result<(CaseExecutionResult, Vec<TypedOutput>, Option<Duration>), String> {
        if repeats == 0 {
            return Err("execute_case needs at least one repeat".into());
        }
        if plan.target != target {
            return Err(format!("plan for {} executed on {target}", plan.target));
        }
        if prepared.target != target {
            return Err(format!("pipeline prepared for {} executed on {target}", prepared.target));
        }
        let dev = self.device(target);
        let mut runs = Vec::with_capacity(repeats);
        let mut outputs = Vec::new();
        for r in 0..repeats {
            let mut run = run_plan_once(dev, plan, &prepared.bundle)
                .map_err(|e| format!("{} {target} repeat {r}: {e}", plan.case_id))?;
            observe(r, &run.outputs)?;
            if r == 0 {
                outputs = std::mem::take(&mut run.outputs);
            } else {
                run.outputs.clear();
            }
            runs.push(run);
        }
        let first = &runs[0];
        let repeats_matched = runs.iter().all(|r| {
            (&r.output_blake3, r.total_output_bytes, r.changed_from_baseline)
                == (&first.output_blake3, first.total_output_bytes, first.changed_from_baseline)
        });
        let result = CaseExecutionResult {
            case_id: plan.case_id.clone(),
            target,
            stage_waves: plan.stage_waves.clone(),
            output_blake3: first.output_blake3.clone(),
            total_output_bytes: first.total_output_bytes,
            changed_from_baseline: first.changed_from_baseline,
            repeats_matched,
            loop_report_zero: runs.iter().all(|r| r.loop_report_zero),
            faults_zero: runs.iter().all(|r| r.faults_zero),
            loop_report_instrumented: plan.loops_watched(),
            recorded: plan.recorded.clone(),
        };
        let gpu_times: Option<Vec<Duration>> = runs.iter().map(|r| r.gpu_time).collect();
        Ok((result, outputs, gpu_times.and_then(|t| t.into_iter().max())))
    }

    pub fn execute_case(&self, target: TargetId, plan: &ReplayPlan, repeats: usize) -> Result<CaseExecutionResult, String> {
        self.execute_case_typed(target, plan, repeats).map(|(result, _)| result)
    }

    /// `execute_case` plus the first repeat's typed readback, whose canonical hash is `output_blake3`.
    pub fn execute_case_typed(
        &self,
        target: TargetId,
        plan: &ReplayPlan,
        repeats: usize,
    ) -> Result<(CaseExecutionResult, Vec<TypedOutput>), String> {
        if repeats == 0 {
            return Err("execute_case needs at least one repeat".into());
        }
        if plan.target != target {
            return Err(format!("plan for {} executed on {target}", plan.target));
        }
        let prepared = self.build_pipeline_for_target(target, plan)?;
        self.run_prepared_case_typed(target, plan, &prepared, repeats)
    }

    pub fn verify_cold_warm_witness(&mut self, target: TargetId, plan: &ReplayPlan) -> Result<ColdWarmProofResult, String> {
        if plan.target != target {
            return Err(format!("plan for {} witnessed on {target}", plan.target));
        }
        let dev = self.device(target);
        dev.usable()?;
        let key = dev.cache_key;
        let ctx = |what: &str, e: String| format!("{} {target} cold/warm {what}: {e}", plan.case_id);
        let tmp = TempDirGuard::new("coldwarm")?;

        let cold_cache = CacheGuard::new(dev, &[])?;
        let mut cold_fb = vk::PipelineCreationFeedback::default();
        let mut cold_fbi = vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut cold_fb);
        let cold_bundle = match build_pipeline_for_plan(dev, plan, cold_cache.handle, vk::PipelineCreateFlags::empty(), Some(&mut cold_fbi))
            .map_err(|e| ctx("cold build", e))?
        {
            PipelineCreation::Created(b) => b,
            PipelineCreation::CompileRequired => return Err(ctx("cold build", "compile-required without the fail flag".into())),
        };
        validate_empty_control_feedback(false, cold_fb.flags).map_err(|e| ctx("cold feedback", e))?;
        let cold_run = run_plan_once(dev, plan, &cold_bundle).map_err(|e| ctx("cold run", e))?;
        if !cold_run.loop_report_zero || !cold_run.faults_zero {
            return Err(ctx("cold run", format!("loop_report_zero={} faults_zero={}", cold_run.loop_report_zero, cold_run.faults_zero)));
        }
        let cold_blob = cold_cache.data().map_err(|e| ctx("cold flush", e))?;
        check_cache_blob(&cold_blob, &key).map_err(|e| ctx("cold flush", format!("{}-byte blob: {e}", cold_blob.len())))?;
        let cold_path = tmp.path().join("cold.bin");
        write_atomic_0600(&cold_path, &cold_blob).map_err(|e| ctx("persist", e))?;
        let disk_blob = load_validated_cache_blob(&cold_path, &key, MAX_CACHE_BLOB_BYTES).map_err(|e| ctx("reload", e.to_string()))?;
        if disk_blob != cold_blob {
            return Err(ctx("reload", "disk blob differs from the flushed cold blob".into()));
        }
        let (corrupt, tampered_uuid) = flip_uuid_bit(&disk_blob, cold_blob.len() % 128).map_err(|e| ctx("tamper", e))?;
        let corrupt_path = tmp.path().join("corrupt_uuid.bin");
        write_atomic_0600(&corrupt_path, &corrupt).map_err(|e| ctx("tamper", e))?;
        uuid_tamper_verdict(
            load_validated_cache_blob(&corrupt_path, &key, MAX_CACHE_BLOB_BYTES),
            key.pipeline_cache_uuid,
            tampered_uuid,
        )
        .map_err(|e| ctx("tamper", e))?;
        drop(cold_bundle);
        drop(cold_cache);

        let empty_cache = CacheGuard::new(dev, &[])?;
        let mut empty_fb = vk::PipelineCreationFeedback::default();
        let mut empty_fbi = vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut empty_fb);
        let probe = build_pipeline_for_plan(
            dev,
            plan,
            empty_cache.handle,
            vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
            Some(&mut empty_fbi),
        )
        .map_err(|e| ctx("empty control", e))?;
        let compile_required = matches!(probe, PipelineCreation::CompileRequired);
        drop(probe);
        validate_empty_control_feedback(compile_required, empty_fb.flags).map_err(|e| ctx("empty control", e))?;
        drop(empty_cache);

        let warm_cache = CacheGuard::new(dev, &disk_blob)?;
        let mut warm_fb = vk::PipelineCreationFeedback::default();
        let mut warm_fbi = vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut warm_fb);
        let warm_bundle = match build_pipeline_for_plan(
            dev,
            plan,
            warm_cache.handle,
            vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
            Some(&mut warm_fbi),
        )
        .map_err(|e| ctx("warm build", e))?
        {
            PipelineCreation::Created(b) => b,
            PipelineCreation::CompileRequired => return Err(ctx("warm build", "reloaded cache still required a compile".into())),
        };
        validate_warm_cache_feedback(warm_fb.flags).map_err(|e| ctx("warm feedback", e))?;
        let warm_blob = warm_cache.data().map_err(|e| ctx("warm flush", e))?;
        check_cache_blob(&warm_blob, &key).map_err(|e| ctx("warm flush", format!("{}-byte warm blob: {e}", warm_blob.len())))?;
        let warm_run = run_plan_once(dev, plan, &warm_bundle).map_err(|e| ctx("warm run", e))?;
        drop(warm_bundle);
        drop(warm_cache);
        if !warm_run.loop_report_zero || !warm_run.faults_zero {
            return Err(ctx("warm run", format!("loop_report_zero={} faults_zero={}", warm_run.loop_report_zero, warm_run.faults_zero)));
        }
        if (&warm_run.output_blake3, warm_run.total_output_bytes, warm_run.changed_from_baseline)
            != (&cold_run.output_blake3, cold_run.total_output_bytes, cold_run.changed_from_baseline)
        {
            return Err(ctx(
                "compare",
                format!(
                    "warm {} ({} bytes, changed={}) != cold {} ({} bytes, changed={})",
                    warm_run.output_blake3,
                    warm_run.total_output_bytes,
                    warm_run.changed_from_baseline,
                    cold_run.output_blake3,
                    cold_run.total_output_bytes,
                    cold_run.changed_from_baseline
                ),
            ));
        }
        Ok(ColdWarmProofResult {
            case_id: plan.case_id.clone(),
            target,
            stage_combo: plan.stage_combo,
            cold_blake3: cold_run.output_blake3,
            warm_blake3: warm_run.output_blake3,
            total_output_bytes: cold_run.total_output_bytes,
            changed_from_baseline: cold_run.changed_from_baseline,
            cold_blob_bytes: cold_blob.len(),
            warm_blob_bytes: warm_blob.len(),
            warm_cache_hit_feedback: true,
            empty_cache_negative_control_ok: true,
            uuid_tamper_rejected: true,
            stage_waves: plan.stage_waves.clone(),
        })
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use super::super::types::{
        CaseId, LoopCapProvenance, SplitPartPlan, TextureSubresourceUpload, TranslatedStageModule,
        TranslatedStageRequirements,
    };

    #[test]
    fn texel_and_storage_views_respect_device_limits() {
        assert_eq!(check_texel_elements(64, 4, 16), Ok(()));
        assert!(check_texel_elements(68, 4, 16).unwrap_err().contains("maxTexelBufferElements"));
        assert!(check_texel_elements(66, 4, 1 << 20).unwrap_err().contains("whole number"));
        assert!(check_texel_elements(64, 0, 1 << 20).is_err());
        assert_eq!(check_storage_range(1 << 20, 1 << 20), Ok(()));
        assert!(check_storage_range((1 << 20) + 1, 1 << 20).unwrap_err().contains("maxStorageBufferRange"));
    }

    fn rt(stage: StageRole, descs: Vec<Option<usize>>, spill: Option<Vec<u32>>) -> RootTableBuildPlan {
        RootTableBuildPlan { stage, rtas_zero: true, spilled_user_data: spill, root_desc_buf_indices: descs, root_desc_buf_offsets: Vec::new() }
    }

    fn caps(min: u32, max: u32, stages: vk::ShaderStageFlags) -> SubgroupSizeControlCaps {
        SubgroupSizeControlCaps {
            subgroup_size_control: true,
            compute_full_subgroups: true,
            min_subgroup_size: min,
            max_subgroup_size: max,
            max_compute_workgroup_subgroups: 32,
            required_subgroup_size_stages: stages,
        }
    }

    fn word(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }

    fn qword(b: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
    }

    #[test]
    fn push_constant_patch_fills_bda_words_and_rejects_dirty_placeholders() {
        let mut block = [0u8; 128];
        block[16..20].copy_from_slice(&7u32.to_le_bytes());
        let cs = patch_push_constants(&block, false, 0x1000, 0x2000, 0x3000).unwrap();
        assert_eq!((qword(&cs, 0), qword(&cs, 8), word(&cs, 16)), (0x1000, 0x2000, 7));
        let mut gfx_block = [0u8; 128];
        gfx_block[32] = 9;
        let gfx = patch_push_constants(&gfx_block, true, 0x1000, 0x2000, 0x3000).unwrap();
        assert_eq!((qword(&gfx, 0), qword(&gfx, 8), qword(&gfx, 16), gfx[32]), (0x1000, 0x2000, 0x3000, 9));
        let mut dirty = [0u8; 128];
        dirty[3] = 1;
        assert!(patch_push_constants(&dirty, false, 1, 2, 3).is_err());
        let mut gfx_dirty = [0u8; 128];
        gfx_dirty[20] = 1;
        assert!(patch_push_constants(&gfx_dirty, true, 1, 2, 3).is_err());
        assert!(patch_push_constants(&gfx_dirty, false, 1, 2, 3).is_ok(), "byte 20 is compute user data");
    }

    #[test]
    fn root_table_encoding_matches_the_pinned_layout() {
        let table = rt(StageRole::Compute, vec![Some(1), None, Some(0)], Some(vec![0xaa, 0xbb, 0xcc]));
        assert_eq!(root_table_spill_offset(&table), 96 + 48);
        assert_eq!(root_table_slice_len(&table), 256);
        let bufs = [(0x5000, 64), (0x6000, 1024)];
        let out = encode_root_table(&table, 0x9000, &bufs, 0x7000).unwrap();
        assert_eq!(out.len(), 256);
        assert!(out[0..16].iter().all(|&b| b == 0));
        for k in 0..4 {
            assert_eq!((qword(&out, 16 + 16 * k), word(&out, 24 + 16 * k)), (0x7000, 0));
        }
        assert_eq!((qword(&out, 80), word(&out, 88)), (0x9000 + 144, 12));
        assert_eq!((qword(&out, 96), word(&out, 104)), (0x6000, 1024));
        assert_eq!((qword(&out, 112), word(&out, 120)), (0x7000, 0));
        assert_eq!((qword(&out, 128), word(&out, 136)), (0x5000, 64));
        assert_eq!([word(&out, 144), word(&out, 148), word(&out, 152)], [0xaa, 0xbb, 0xcc]);

        let bare = rt(StageRole::Pixel, vec![], None);
        let out = encode_root_table(&bare, 0x9000, &[], 0x7000).unwrap();
        assert_eq!((out.len(), qword(&out, 80), word(&out, 88)), (256, 0x7000, 0));
        let big = rt(StageRole::Vertex, vec![None; 20], Some(vec![1; 40]));
        assert_eq!(root_table_spill_offset(&big), 96 + 20 * 16);
        assert_eq!(root_table_slice_len(&big), 768);
        let (offsets, total) = root_table_layout(&[bare.clone(), big, bare.clone()]);
        assert_eq!((offsets, total), (vec![0, 256, 1024], 1280));
        assert_eq!(root_table_layout(&[]), (vec![], 256));

        assert!(encode_root_table(&rt(StageRole::Compute, vec![Some(5)], None), 0, &bufs, 0).is_err());
        let rtas = RootTableBuildPlan { rtas_zero: false, ..bare };
        assert!(encode_root_table(&rtas, 0, &[], 0).unwrap_err().contains("RTAS"));
    }

    pub fn plan(stage_combo: StageCombo, dispatch: ReplayDispatch, root_tables: Vec<RootTableBuildPlan>) -> ReplayPlan {
        ReplayPlan {
            case_id: CaseId("cap0:cs.0000000000000001#0".into()),
            target: TargetId::RadvW64,
            stage_combo,
            stages: Vec::new(),
            rect_list_gs_words: None,
            stage_waves: BTreeMap::new(),
            dispatch,
            base_push_constants: [0; 128],
            view_address_patches: Vec::new(),
            heap_layout: ReplayHeapLayout::default(),
            table_words: vec![vesuvite_shader::TABLE_HEADER_TAG],
            shifts: vec![0; REPLAY_VIEW_ARRAY_LEN as usize],
            strides: vec![0; REPLAY_VIEW_ARRAY_LEN as usize],
            root_tables,
            buffers: Vec::new(),
            textures: Vec::new(),
            image_views: Vec::new(),
            set0_slots: Vec::new(),
            heap_samplers: Vec::new(),
            static_samplers_stage0: Vec::new(),
            static_samplers_ps: Vec::new(),
            vertex_buffers: Vec::new(),
            vertex_buffer_offsets: Vec::new(),
            index_buffer: None,
            index_buffer_offset: 0,
            color_attachments: Vec::new(),
            depth_attachment: None,
            own_depth: None,
            graphics_state: None,
            captured_topology: 4,
            primitive_restart_enable: false,
            viewport_extent: None,
            raster_area: None,
            stencil_ref: None,
            blend_constants: None,
            depth_bounds: None,
            pso_state_hash: 0,
            observable_outputs: Vec::new(),
            guest: Default::default(),
            records: None,
            recorded: None,
        }
    }

    #[test]
    fn base_root_tables_exclude_split_slices_and_reject_duplicates() {
        let part = |i| SplitPartPlan { groups: [1, 1, 1], payload: SplitPartPayload::RootTableSlice(i) };
        let pc = SplitPartPlan { groups: [1, 1, 1], payload: SplitPartPayload::PushConstants([0; 128]) };
        let tables = vec![rt(StageRole::Compute, vec![], None), rt(StageRole::Compute, vec![], Some(vec![0])), rt(StageRole::Compute, vec![], Some(vec![64]))];
        let p = plan(StageCombo::Compute, ReplayDispatch::ComputeSplit { parts: vec![part(1), part(2), pc] }, tables.clone());
        assert_eq!(split_slice_indices(&p.dispatch), [1, 2]);
        assert_eq!(base_root_tables(&p).unwrap(), BTreeMap::from([(StageRole::Compute, 0)]));
        let p = plan(StageCombo::Compute, ReplayDispatch::ComputeDirect { groups: [1, 1, 1] }, tables.clone());
        assert!(base_root_tables(&p).unwrap_err().contains("two base root tables"));
        let p = plan(StageCombo::Compute, ReplayDispatch::ComputeSplit { parts: vec![part(9)] }, tables);
        assert!(base_root_tables(&p).is_err());
        let gfx = vec![rt(StageRole::Vertex, vec![], None), rt(StageRole::Pixel, vec![], None)];
        let p = plan(StageCombo::VertexPixel, ReplayDispatch::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }, gfx);
        assert_eq!(base_root_tables(&p).unwrap(), BTreeMap::from([(StageRole::Vertex, 0), (StageRole::Pixel, 1)]));
        let p = plan(
            StageCombo::Compute,
            ReplayDispatch::ComputeSplit { parts: vec![part(1)] },
            vec![rt(StageRole::Compute, vec![], None), rt(StageRole::Pixel, vec![], None)],
        );
        assert!(base_root_tables(&p).unwrap_err().contains("not Compute"));
    }

    #[test]
    fn subgroup_pins_follow_wave_evidence_strictly() {
        let radv = caps(32, 64, vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::MESH_EXT);
        let rtx = caps(32, 32, vk::ShaderStageFlags::COMPUTE);
        let pinned = |wave, full_subgroups| StageWaveEvidence::Pinned { wave, full_subgroups };
        assert_eq!(stage_subgroup_pin(StageRole::Compute, pinned(64, true), Some(64), &radv).unwrap(), (Some(64), true));
        assert_eq!(stage_subgroup_pin(StageRole::Pixel, pinned(32, false), None, &radv).unwrap(), (Some(32), false));
        assert!(stage_subgroup_pin(StageRole::Pixel, pinned(32, true), None, &radv).is_err());
        assert!(stage_subgroup_pin(StageRole::Vertex, pinned(32, false), None, &radv).is_err());
        assert!(stage_subgroup_pin(StageRole::Compute, pinned(128, false), None, &radv).is_err());
        assert!(stage_subgroup_pin(StageRole::Compute, pinned(64, false), Some(32), &radv).is_err());
        let unpinned = StageWaveEvidence::Unpinned { min_wave: 32, max_wave: 64 };
        assert_eq!(stage_subgroup_pin(StageRole::Vertex, unpinned, None, &radv).unwrap(), (None, false));
        assert!(stage_subgroup_pin(StageRole::Vertex, unpinned, Some(64), &radv).is_err());
        assert!(stage_subgroup_pin(StageRole::Vertex, unpinned, None, &rtx).is_err());
        let fixed = StageWaveEvidence::FixedHardware { wave: 32 };
        assert_eq!(stage_subgroup_pin(StageRole::Compute, fixed, Some(32), &rtx).unwrap(), (None, false));
        assert!(stage_subgroup_pin(StageRole::Compute, fixed, None, &radv).is_err());
        assert!(stage_subgroup_pin(StageRole::Compute, fixed, Some(64), &rtx).is_err());
    }

    #[test]
    fn depth_stencil_readback_uses_one_aspect_per_copy() {
        let d24 = attachment_copy_aspects(vk::Format::D24_UNORM_S8_UINT).unwrap();
        assert_eq!(
            d24,
            [
                AspectCopy { aspect: vk::ImageAspectFlags::DEPTH, texel_bytes: 4 },
                AspectCopy { aspect: vk::ImageAspectFlags::STENCIL, texel_bytes: 1 }
            ]
        );
        let d32s8 = attachment_copy_aspects(vk::Format::D32_SFLOAT_S8_UINT).unwrap();
        assert_eq!(d32s8.iter().map(|c| c.texel_bytes).collect::<Vec<_>>(), [4, 1]);
        assert_eq!(attachment_copy_aspects(vk::Format::D32_SFLOAT).unwrap(), [AspectCopy { aspect: vk::ImageAspectFlags::DEPTH, texel_bytes: 4 }]);
        assert_eq!(attachment_copy_aspects(vk::Format::D16_UNORM).unwrap()[0].texel_bytes, 2);
        assert_eq!(attachment_copy_aspects(vk::Format::R16G16B16A16_SFLOAT).unwrap()[0].texel_bytes, 8);
        assert!(attachment_copy_aspects(vk::Format::BC1_RGBA_UNORM_BLOCK).is_err());
        let plan_att = AttachmentPlan {
            slot: 0,
            key: "ds".into(),
            vk_format_raw: vk::Format::D24_UNORM_S8_UINT.as_raw(),
            width: 5,
            height: 3,
            layers: 2,
            is_depth: true,
            clear_color_f32: [0.0; 4],
            clear_color_u32: [0; 4],
            clear_depth: 1.0,
            clear_stencil: 0,
            is_integer: false,
        };
        let run = AttachmentRun {
            plan: plan_att,
            image: DevImage {
                image: vk::Image::null(),
                memory: vk::DeviceMemory::null(),
                view: vk::ImageView::null(),
                format: vk::Format::D24_UNORM_S8_UINT,
                aspect: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                mips: 1,
                layers: 2,
                rule: ImageRule::Plain,
            },
            aspects: d24,
        };
        let regions = attachment_regions(&run);
        assert_eq!(regions.len(), 2);
        for (r, _) in &regions {
            assert!(r.image_subresource.aspect_mask == vk::ImageAspectFlags::DEPTH || r.image_subresource.aspect_mask == vk::ImageAspectFlags::STENCIL);
            assert_eq!(r.image_subresource.layer_count, 2);
        }
        assert_eq!((regions[0].0.buffer_offset, regions[0].1), (0, 5 * 3 * 2 * 4));
        assert_eq!((regions[1].0.buffer_offset, regions[1].1), (128, 5 * 3 * 2));
    }

    fn tex(view: vk::ImageViewType, w: u32, h: u32, d: u32, mips: u32, layers: u32, fmt: vk::Format) -> TextureUploadPlan {
        let three_d = view == vk::ImageViewType::TYPE_3D;
        let (bytes, bw, bh) = texel_block(fmt).unwrap();
        let mut subs = Vec::new();
        for m in 0..mips {
            for l in 0..layers {
                let (mw, mh) = ((w >> m).max(1), (h >> m).max(1));
                let md = if three_d { (d >> m).max(1) } else { 1 };
                let len = u64::from(mw.div_ceil(bw)) * u64::from(mh.div_ceil(bh)) * u64::from(md) * bytes;
                subs.push(TextureSubresourceUpload { mip_level: m, array_slice: l, width: mw, height: mh, depth: md, bytes: vec![(m * 16 + l) as u8; len as usize] });
            }
        }
        TextureUploadPlan {
            key: "t".into(),
            vk_format_raw: fmt.as_raw(),
            image_type_dim: if three_d { 3 } else { 2 },
            view_type_raw: view.as_raw(),
            base_width: w,
            base_height: h,
            base_depth: d,
            mip_levels: mips,
            array_layers: layers,
            cube_compatible: matches!(view, vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY),
            writable_uav: false,
            sampled_twin: false,
            mutable_view_formats: Vec::new(),
            d24_unorm_to_f32: false,
            subresources: subs,
        }
    }

    #[test]
    fn texture_layout_covers_every_subresource_with_aligned_offsets() {
        let t = tex(vk::ImageViewType::TYPE_2D_ARRAY, 7, 5, 1, 3, 2, vk::Format::R32G32B32_SFLOAT);
        let l = texture_layout(&t).unwrap();
        assert_eq!(l.regions.len(), 6);
        for ((r, &(at, len)), s) in l.regions.iter().zip(&l.ranges).zip(&t.subresources) {
            assert_eq!(r.buffer_offset, at);
            assert_eq!(at % 12, 0);
            assert_eq!(at % 4, 0);
            assert_eq!((r.buffer_row_length, r.buffer_image_height), (0, 0));
            assert_eq!(len, s.bytes.len() as u64);
            assert_eq!((r.image_subresource.mip_level, r.image_subresource.base_array_layer), (s.mip_level, s.array_slice));
        }
        let bc = tex(vk::ImageViewType::TYPE_2D, 10, 6, 1, 2, 1, vk::Format::BC7_UNORM_BLOCK);
        assert_eq!(texture_layout(&bc).unwrap().ranges[0].1, 3 * 2 * 16);
        let vol = tex(vk::ImageViewType::TYPE_3D, 4, 4, 8, 2, 1, vk::Format::R8_UNORM);
        assert_eq!(texture_layout(&vol).unwrap().ranges.iter().map(|r| r.1).collect::<Vec<_>>(), [128, 16]);

        let mut missing = t.clone();
        missing.subresources.pop();
        assert!(texture_layout(&missing).unwrap_err().contains("subresources"));
        let mut dup = t.clone();
        dup.subresources[1] = dup.subresources[0].clone();
        assert!(texture_layout(&dup).unwrap_err().contains("twice"));
        let mut short = t.clone();
        short.subresources[0].bytes.pop();
        assert!(texture_layout(&short).is_err());
        let mut wrong_dim = t.clone();
        wrong_dim.subresources[2].width += 1;
        assert!(texture_layout(&wrong_dim).is_err());
        let ds = TextureUploadPlan { vk_format_raw: vk::Format::D24_UNORM_S8_UINT.as_raw(), ..t.clone() };
        assert!(texture_layout(&ds).unwrap_err().contains("stencil"));
    }

    #[test]
    fn texture_view_types_map_to_image_types() {
        let cube = tex(vk::ImageViewType::CUBE, 4, 4, 1, 1, 6, vk::Format::R8G8B8A8_UNORM);
        assert_eq!(texture_view_type(&cube).unwrap(), (vk::ImageViewType::CUBE, vk::ImageType::TYPE_2D, vk::ImageCreateFlags::CUBE_COMPATIBLE));
        let vol = tex(vk::ImageViewType::TYPE_3D, 4, 4, 4, 1, 1, vk::Format::R8G8B8A8_UNORM);
        assert_eq!(texture_view_type(&vol).unwrap().1, vk::ImageType::TYPE_3D);
        let mut lying = cube.clone();
        lying.cube_compatible = false;
        assert!(texture_view_type(&lying).is_err());
        let mut bad = cube;
        bad.view_type_raw = 99;
        assert!(texture_view_type(&bad).is_err());
    }

    #[test]
    fn graphics_state_maps_fail_closed() {
        assert_eq!(d3d12_blend_factor(6).unwrap(), vk::BlendFactor::ONE_MINUS_SRC_ALPHA);
        assert!(d3d12_blend_factor(12).is_err());
        assert!(d3d12_blend_op(0).is_err());
        assert!(d3d12_compare_op(9).is_err());
        assert!(d3d12_stencil_op(0).is_err());
        assert!(d3d12_logic_op(16).is_err());
        let mut rt = DecodedBlendRt { blend_enable: true, src_blend: 14, dst_blend: 2, blend_op: 1, src_blend_alpha: 2, dst_blend_alpha: 1, blend_op_alpha: 1, write_mask: 0xf, ..Default::default() };
        assert!(uses_blend_constants(&blend_attachment(&rt, false).unwrap()), "the plan's blend factor decides at pipeline creation");
        rt.src_blend = 16;
        let a = blend_attachment(&rt, false).unwrap();
        assert!(uses_src1(&a));
        let hole = blend_attachment(&rt, true).unwrap();
        assert_eq!((hole.blend_enable, hole.color_write_mask), (vk::FALSE, vk::ColorComponentFlags::empty()));
        let keep = DecodedStencilOp { fail_op: 1, depth_fail_op: 1, pass_op: 2, func: 8 };
        assert_eq!(stencil_face(&keep, 0xff, 0x0f, None).unwrap().write_mask, 0x0f);
        assert!(stencil_face(&DecodedStencilOp { pass_op: 3, ..keep }, 0xff, 0xff, None).is_err());
        assert!(stencil_face(&DecodedStencilOp { func: 3, ..keep }, 0xff, 0xff, None).is_err());
    }

    #[test]
    fn blended_attachment_requires_color_attachment_blend() {
        let props = |f: vk::Format| vk::FormatProperties {
            optimal_tiling_features: if f == vk::Format::R32G32B32A32_UINT {
                vk::FormatFeatureFlags::COLOR_ATTACHMENT
            } else {
                vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND
            },
            ..Default::default()
        };
        let rt = DecodedBlendRt { blend_enable: true, src_blend: 5, dst_blend: 6, blend_op: 1, src_blend_alpha: 2, dst_blend_alpha: 1, blend_op_alpha: 1, write_mask: 0xf, ..Default::default() };
        let blended = blend_attachment(&rt, false).unwrap();
        let opaque = blend_attachment(&DecodedBlendRt { write_mask: 0xf, ..Default::default() }, false).unwrap();
        let hole = blend_attachment(&DecodedBlendRt::default(), true).unwrap();
        let formats = [vk::Format::R8G8B8A8_UNORM, vk::Format::R32G32B32A32_UINT, vk::Format::UNDEFINED];
        assert!(check_blend_format_features(&formats, &[blended, opaque, hole], props).is_ok());
        let err = check_blend_format_features(&formats, &[opaque, blended, hole], props).unwrap_err();
        assert!(err.contains("color attachment 1") && err.contains("COLOR_ATTACHMENT_BLEND"), "{err}");
        assert!(check_blend_format_features(&formats[..2], &[blended], props).is_err());
    }

    #[test]
    fn captured_triangle_strip_without_restart_stays_a_strip() {
        assert_eq!(ia_topology(5, false, false).unwrap(), (vk::PrimitiveTopology::TRIANGLE_STRIP, false));
        assert_eq!(ia_topology(5, true, false).unwrap(), (vk::PrimitiveTopology::TRIANGLE_STRIP, true));
    }

    #[test]
    fn captured_triangle_list_without_restart_stays_a_list() {
        assert_eq!(ia_topology(4, false, false).unwrap(), (vk::PrimitiveTopology::TRIANGLE_LIST, false));
        assert!(ia_topology(4, true, false).unwrap_err().contains("primitiveTopologyListRestart"));
    }

    #[test]
    fn topology_maps_every_captured_d3d_topology_and_rect_list_overrides() {
        use vk::PrimitiveTopology as T;
        for (captured, want) in [
            (1, T::POINT_LIST),
            (2, T::LINE_LIST),
            (3, T::LINE_STRIP),
            (4, T::TRIANGLE_LIST),
            (5, T::TRIANGLE_STRIP),
            (10, T::LINE_LIST_WITH_ADJACENCY),
            (11, T::LINE_STRIP_WITH_ADJACENCY),
            (12, T::TRIANGLE_LIST_WITH_ADJACENCY),
            (13, T::TRIANGLE_STRIP_WITH_ADJACENCY),
        ] {
            assert_eq!(ia_topology(captured, false, false).unwrap(), (want, false), "{captured}");
        }
        for restartable in [3, 5, 11, 13] {
            assert!(ia_topology(restartable, true, false).unwrap().1, "{restartable}");
        }
        for list in [1, 2, 4, 10, 12] {
            assert!(ia_topology(list, true, false).is_err(), "{list}");
        }
        for unknown in [0, 6, 9, 14, 33] {
            assert!(ia_topology(unknown, false, false).unwrap_err().contains("unsupported"), "{unknown}");
        }
        assert_eq!(ia_topology(5, true, true).unwrap(), (T::TRIANGLE_LIST, false));
        let (vp, sc) = production_viewport([640, 360]);
        assert_eq!((vp.x, vp.y, vp.width, vp.height, vp.min_depth, vp.max_depth), (0.0, 360.0, 640.0, -360.0, 0.0, 1.0));
        assert_eq!((sc.offset.x, sc.offset.y, sc.extent.width, sc.extent.height), (0, 0, 640, 360));
    }

    fn attr(location: u32, input_slot: u32, offset: u32) -> ResolvedVertexAttribute {
        ResolvedVertexAttribute {
            location,
            input_slot,
            dxgi_format: 2,
            aligned_byte_offset: offset,
            input_slot_class: D3D12_INPUT_PER_VERTEX,
            instance_data_step_rate: 0,
        }
    }

    #[test]
    fn timestamp_spans_scale_by_the_period_and_survive_a_counter_wrap() {
        assert_eq!(timestamp_span([100, 1100], 64, 10.0), Duration::from_micros(10));
        assert_eq!(timestamp_span([(1 << 36) - 5, 5], 36, 1.0), Duration::from_nanos(10));
        assert_eq!(timestamp_span([u64::MAX, 1], 64, 1.0), Duration::from_nanos(2));
    }

    #[test]
    fn sparse_vertex_attribute_locations_are_kept_verbatim() {
        let layout = vertex_input_layout(&[attr(0, 0, 0), attr(2, 0, 16)], &[(0, 3, 0)], false).unwrap();
        let locations: Vec<u32> = layout.attributes.iter().map(|a| a.location).collect();
        assert_eq!(locations, [0, 2]);
        assert_eq!(layout.attributes[1].offset, 16);
        assert_eq!(layout.attributes[1].format, vk::Format::R32G32B32A32_SFLOAT);
        assert_eq!(layout.bindings.len(), 1);
        assert!(layout.divisors.is_empty());
    }

    #[test]
    fn vertex_input_rejects_unmapped_slots_both_ways_and_bad_attributes() {
        let attrs = [attr(0, 0, 0), attr(1, 1, 0)];
        assert!(vertex_input_layout(&attrs, &[(0, 0, 0)], false).unwrap_err().contains("does not bind"));
        assert!(vertex_input_layout(&attrs[..1], &[(0, 0, 0), (1, 1, 0)], false).unwrap_err().contains("no vertex attribute reads"));
        assert!(vertex_input_layout(&attrs, &[(0, 0, 0), (1, 1, 0), (0, 2, 0)], false).unwrap_err().contains("twice"));
        assert!(vertex_input_layout(&[], &[(0, 0, 0)], false).is_err());
        assert!(vertex_input_layout(&[], &[], false).is_ok());
        assert!(vertex_input_layout(&[attr(3, 0, 0), attr(3, 0, 16)], &[(0, 0, 0)], false).unwrap_err().contains("declared twice"));
        assert!(vertex_input_layout(&[attr(0, 0, u32::MAX)], &[(0, 0, 0)], false).unwrap_err().contains("APPEND_ALIGNED"));
        let bad_format = ResolvedVertexAttribute { dxgi_format: 0, ..attr(0, 0, 0) };
        assert!(vertex_input_layout(&[bad_format], &[(0, 0, 0)], false).unwrap_err().contains("unmapped DXGI"));
        let bad_class = ResolvedVertexAttribute { input_slot_class: 2, ..attr(0, 0, 0) };
        assert!(vertex_input_layout(&[bad_class], &[(0, 0, 0)], false).is_err());
        let instanced = |location, step| ResolvedVertexAttribute {
            input_slot_class: D3D12_INPUT_PER_INSTANCE,
            instance_data_step_rate: step,
            ..attr(location, 1, 0)
        };
        let mixed = [attr(0, 1, 0), instanced(1, 1)];
        assert!(vertex_input_layout(&mixed, &[(1, 0, 0)], true).unwrap_err().contains("mixes"));
        let layout = vertex_input_layout(&[instanced(4, 3)], &[(1, 0, 0)], false).unwrap();
        assert_eq!((layout.divisors[0].binding, layout.divisors[0].divisor), (1, 3));
        assert_eq!(layout.bindings[0].input_rate, vk::VertexInputRate::INSTANCE);
        assert!(vertex_input_layout(&[instanced(4, 0)], &[(1, 0, 0)], false).unwrap_err().contains("ZeroDivisor"));
        assert!(vertex_input_layout(&[instanced(4, 0)], &[(1, 0, 0)], true).is_ok());
        assert!(vertex_input_layout(&[instanced(4, 2), instanced(5, 3)], &[(1, 0, 0)], true).unwrap_err().contains("conflicting"));
    }

    #[test]
    fn geometry_stage_pins_exactly_like_every_other_stage() {
        let all_stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::GEOMETRY | vk::ShaderStageFlags::FRAGMENT;
        let devices = [
            caps(32, 64, all_stages),
            caps(32, 64, vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT),
            caps(32, 32, vk::ShaderStageFlags::empty()),
        ];
        let evidence = [
            StageWaveEvidence::Pinned { wave: 32, full_subgroups: false },
            StageWaveEvidence::Pinned { wave: 64, full_subgroups: false },
            StageWaveEvidence::Pinned { wave: 32, full_subgroups: true },
            StageWaveEvidence::FixedHardware { wave: 32 },
            StageWaveEvidence::Unpinned { min_wave: 32, max_wave: 64 },
        ];
        let mut accepted = 0;
        for c in &devices {
            for &e in &evidence {
                let geometry = stage_subgroup_pin(StageRole::Geometry, e, None, c);
                let vertex = stage_subgroup_pin(StageRole::Vertex, e, None, c);
                assert_eq!(geometry.as_ref().ok(), vertex.as_ref().ok(), "{e:?} on {:?}", c.required_subgroup_size_stages);
                assert_eq!(geometry.is_err(), vertex.is_err(), "{e:?}");
                accepted += usize::from(geometry.is_ok());
            }
        }
        assert_eq!(stage_subgroup_pin(StageRole::Geometry, evidence[0], None, &devices[0]).unwrap(), (Some(32), false));
        assert_eq!(stage_subgroup_pin(StageRole::Geometry, evidence[3], None, &devices[2]).unwrap(), (None, false));
        assert_eq!(stage_subgroup_pin(StageRole::Geometry, evidence[4], None, &devices[1]).unwrap(), (None, false));
        assert!(stage_subgroup_pin(StageRole::Geometry, evidence[0], None, &devices[1]).is_err());
        assert_eq!(accepted, 5);
    }

    #[test]
    fn stage_wave_evidence_must_cover_exactly_the_plan_roles_and_generated_geometry() {
        let draw = ReplayDispatch::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 };
        let fixed = StageWaveEvidence::FixedHardware { wave: 32 };
        let mut p = plan(StageCombo::VertexPixel, draw, vec![]);
        p.stage_waves = BTreeMap::from([(StageRole::Vertex, fixed), (StageRole::Pixel, fixed)]);
        assert!(validate_stage_wave_roles(&p).is_ok());
        p.rect_list_gs_words = Some(vec![0x0723_0203]);
        assert!(validate_stage_wave_roles(&p).unwrap_err().contains("Geometry"));
        p.stage_waves.insert(StageRole::Geometry, fixed);
        assert!(validate_stage_wave_roles(&p).is_ok());
        p.rect_list_gs_words = None;
        assert!(validate_stage_wave_roles(&p).is_err());
        p.stage_waves.remove(&StageRole::Geometry);
        p.stage_waves.remove(&StageRole::Pixel);
        assert!(validate_stage_wave_roles(&p).is_err());
    }

    fn limits_profile() -> TargetDeviceProfile {
        TargetDeviceProfile {
            max_push_constants_size: 128,
            max_bound_descriptor_sets: 3,
            max_per_stage_sampled_images: 514,
            max_per_stage_storage_images: 514,
            max_per_stage_storage_buffers: 257,
            max_per_stage_samplers: 2048 + 4,
            max_per_stage_resources: 514 + 514 + 257 + 2,
            max_descriptor_set_sampled_images: 514,
            max_descriptor_set_storage_images: 514,
            max_descriptor_set_storage_buffers: 257,
            max_descriptor_set_samplers: 2048 + 4 + 3,
            ..super::super::translate::fixtures::profile(TargetId::RadvW64)
        }
    }

    #[test]
    fn pipeline_layout_limits_accept_the_exact_three_set_layout() {
        let p = limits_profile();
        assert_eq!(validate_pipeline_layout_limits(&p, 4, 3, 2), Ok(()));
        assert_eq!(validate_pipeline_layout_limits(&p, 3, 4, 2), Ok(()));
        assert_eq!(validate_pipeline_layout_limits(&p, 0, 0, 0), Ok(()));
    }

    #[test]
    fn pipeline_layout_limits_reject_513_sampled_or_storage_and_aggregate_shortfalls() {
        let base = limits_profile();
        let shortfalls: [(&str, fn(&mut TargetDeviceProfile)); 13] = [
            ("per-stage sampled 513", |p| p.max_per_stage_sampled_images = 513),
            ("per-stage storage images 513", |p| p.max_per_stage_storage_images = 513),
            ("per-stage storage buffers 256", |p| p.max_per_stage_storage_buffers = 256),
            ("set sampled 513", |p| p.max_descriptor_set_sampled_images = 513),
            ("set storage images 513", |p| p.max_descriptor_set_storage_images = 513),
            ("set storage buffers 256", |p| p.max_descriptor_set_storage_buffers = 256),
            ("per-stage resources", |p| p.max_per_stage_resources = 514 + 514 + 257 + 1),
            ("per-stage samplers", |p| p.max_per_stage_samplers = 2048 + 3),
            ("set samplers", |p| p.max_descriptor_set_samplers = 2048 + 4 + 2),
            ("bound sets", |p| p.max_bound_descriptor_sets = 2),
            ("push constants", |p| p.max_push_constants_size = 127),
            ("zero per-stage resources", |p| p.max_per_stage_resources = 0),
            ("zero set samplers", |p| p.max_descriptor_set_samplers = 0),
        ];
        for (name, shrink) in shortfalls {
            let mut p = base.clone();
            shrink(&mut p);
            let err = validate_pipeline_layout_limits(&p, 4, 3, 2).unwrap_err();
            assert!(err.contains("exceeds"), "{name}: {err}");
        }
        assert!(validate_pipeline_layout_limits(&base, 4, 3, 3).is_err(), "a third color attachment overflows maxPerStageResources");
        assert!(validate_pipeline_layout_limits(&base, 5, 3, 2).is_err());
        assert!(validate_pipeline_layout_limits(&base, 4, 4, 2).is_err());
    }

    #[test]
    fn image_create_limits_follow_image_format_properties() {
        let info = vk::ImageCreateInfo::default()
            .extent(vk::Extent3D { width: 64, height: 32, depth: 1 })
            .mip_levels(4)
            .array_layers(6)
            .samples(vk::SampleCountFlags::TYPE_1);
        let props = vk::ImageFormatProperties {
            max_extent: vk::Extent3D { width: 64, height: 32, depth: 1 },
            max_mip_levels: 4,
            max_array_layers: 6,
            sample_counts: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
            max_resource_size: 1 << 30,
        };
        assert_eq!(check_image_create_limits(&info, &props), Ok(()));
        let shrink: [(&str, fn(&mut vk::ImageFormatProperties)); 6] = [
            ("maxExtent", |p| p.max_extent.width = 63),
            ("maxExtent", |p| p.max_extent.height = 31),
            ("maxExtent", |p| p.max_extent.depth = 0),
            ("maxMipLevels", |p| p.max_mip_levels = 3),
            ("maxArrayLayers", |p| p.max_array_layers = 5),
            ("sampleCounts", |p| p.sample_counts = vk::SampleCountFlags::TYPE_4),
        ];
        for (needle, f) in shrink {
            let mut p = props;
            f(&mut p);
            assert!(check_image_create_limits(&info, &p).unwrap_err().contains(needle), "{needle}");
        }
    }

    fn cache_key() -> crate::gpu::PipelineCacheKey {
        crate::gpu::PipelineCacheKey {
            vendor_id: crate::gpu::VENDOR_AMD,
            device_id: 0x73bf,
            driver_version: 1,
            pipeline_cache_uuid: [0x5a; 16],
        }
    }

    fn cache_blob(key: &crate::gpu::PipelineCacheKey) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&(VK_PIPELINE_CACHE_HEADER_V1_LEN as u32).to_le_bytes());
        b.extend_from_slice(&(vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32).to_le_bytes());
        b.extend_from_slice(&key.vendor_id.to_le_bytes());
        b.extend_from_slice(&key.device_id.to_le_bytes());
        b.extend_from_slice(&key.pipeline_cache_uuid);
        b.extend_from_slice(&[0xc3; 48]);
        b
    }

    #[test]
    fn uuid_tamper_verdict_accepts_only_the_exact_on_disk_one_bit_uuid_mismatch() {
        let dir = TempDirGuard::new("tamper").unwrap();
        let key = cache_key();
        let good = cache_blob(&key);
        let load = |name: &str, bytes: Option<&[u8]>| {
            let path = dir.path().join(name);
            if let Some(b) = bytes {
                write_atomic_0600(&path, b).unwrap();
            }
            load_validated_cache_blob(&path, &key, MAX_CACHE_BLOB_BYTES)
        };
        let (corrupt, tampered) = flip_uuid_bit(&good, 77).unwrap();
        assert_eq!(&corrupt[..16], &good[..16]);
        assert_eq!(&corrupt[32..], &good[32..]);
        let loaded = load("corrupt_uuid.bin", Some(&corrupt));
        assert_eq!(loaded, Err(CacheBlobError::UuidMismatch { expected: key.pipeline_cache_uuid, actual: tampered }));
        assert_eq!(uuid_tamper_verdict(loaded, key.pipeline_cache_uuid, tampered), Ok(()));

        let missing = load("absent.bin", None);
        assert!(matches!(missing, Err(CacheBlobError::Io(_))));
        assert!(uuid_tamper_verdict(missing, key.pipeline_cache_uuid, tampered).unwrap_err().contains("wrong reason"));

        let truncated = load("truncated.bin", Some(&corrupt[..20]));
        assert!(matches!(truncated, Err(CacheBlobError::TooShort { .. })));
        assert!(uuid_tamper_verdict(truncated, key.pipeline_cache_uuid, tampered).unwrap_err().contains("wrong reason"));

        let mut wrong_vendor = corrupt.clone();
        wrong_vendor[8] ^= 1;
        let vendor = load("vendor.bin", Some(&wrong_vendor));
        assert!(matches!(vendor, Err(CacheBlobError::InvalidHeader(_))));
        assert!(uuid_tamper_verdict(vendor, key.pipeline_cache_uuid, tampered).unwrap_err().contains("wrong reason"));

        let mut wrong_header = corrupt.clone();
        wrong_header[0] ^= 4;
        let header = load("header.bin", Some(&wrong_header));
        assert!(uuid_tamper_verdict(header, key.pipeline_cache_uuid, tampered).is_err());

        let (other, other_uuid) = flip_uuid_bit(&good, 3).unwrap();
        let elsewhere = load("other_bit.bin", Some(&other));
        assert_eq!(elsewhere, Err(CacheBlobError::UuidMismatch { expected: key.pipeline_cache_uuid, actual: other_uuid }));
        assert!(uuid_tamper_verdict(elsewhere, key.pipeline_cache_uuid, tampered).unwrap_err().contains("not the on-disk"));

        assert!(uuid_tamper_verdict(load("good.bin", Some(&good)), key.pipeline_cache_uuid, tampered).unwrap_err().contains("accepted"));
        let (two_bits, two_uuid) = flip_uuid_bit(&corrupt, 3).unwrap();
        let two = load("two_bits.bin", Some(&two_bits));
        assert!(uuid_tamper_verdict(two, key.pipeline_cache_uuid, two_uuid).unwrap_err().contains("exactly 1"));
        assert!(flip_uuid_bit(&good[..31], 0).is_err());
        assert!(flip_uuid_bit(&good, 128).is_err());
    }

    #[test]
    fn static_samplers_map_d3d12_fields() {
        let s = StaticSampler::from_words([3 | 3 << 3 | 3 << 6 | 1 << 29, 0, 1 << 20 | 1 << 22 | 2 << 26, 2 << 30]);
        let p = static_sampler_params(&s, 15.0, 16.0).unwrap();
        assert_eq!((p.mag, p.min, p.mip), (vk::Filter::LINEAR, vk::Filter::LINEAR, vk::SamplerMipmapMode::LINEAR));
        assert_eq!(p.reduction, vk::SamplerReductionMode::MIN);
        assert_eq!(p.compare, None);
        assert_eq!(p.border, vk::BorderColor::FLOAT_OPAQUE_WHITE);
        let aniso = StaticSampler { filter: 0x55, max_anisotropy: 8, ..s };
        assert_eq!(static_sampler_params(&aniso, 15.0, 4.0).unwrap().anisotropy, Some(4.0));
        let cmp = StaticSampler { filter: 0x80 | 0x15, comparison: 4, ..s };
        assert_eq!(static_sampler_params(&cmp, 15.0, 16.0).unwrap().compare, Some(vk::CompareOp::LESS_OR_EQUAL));
        let biased = StaticSampler { mip_lod_bias: -30.0, ..s };
        assert_eq!(static_sampler_params(&biased, 15.99, 16.0).unwrap().mip_lod_bias, -15.99);
        assert!(static_sampler_params(&StaticSampler { filter: 0x200, ..s }, 15.0, 16.0).is_err());
        assert!(static_sampler_params(&StaticSampler { filter: 0x40, ..s }, 15.0, 16.0).is_err());
        assert!(static_sampler_params(&StaticSampler { address: [0, 1, 1], ..s }, 15.0, 16.0).is_err());
        assert!(static_sampler_params(&StaticSampler { border: 3, ..s }, 15.0, 16.0).is_err());
    }

    #[test]
    fn set0_slots_and_buffer_usage_validate() {
        let slot = |slot| Set0SlotBinding { slot, ..Default::default() };
        assert!(validate_set0_slots(&[slot(4), slot(255)]).is_ok());
        for bad in [0, 1, 2, 3, 256, 300] {
            assert!(validate_set0_slots(&[slot(bad)]).is_err(), "{bad}");
        }
        assert!(validate_set0_slots(&[slot(9), slot(9)]).unwrap_err().contains("twice"));
        let u = buffer_usage(BUF_USAGE_INDIRECT | BUF_USAGE_VERTEX).unwrap();
        assert!(u.contains(vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS));
        assert!(!u.contains(vk::BufferUsageFlags::INDEX_BUFFER));
        assert!(buffer_usage(1 << 12).is_err());
    }

    #[test]
    fn stage_ordering_and_dispatch_kinds_must_match_combo() {
        let module = |role| TranslatedStageModule {
            role,
            shader_hash: 1,
            spirv_words: vec![],
            static_samplers: vec![],
            required_subgroup_size: None,
            requirements: TranslatedStageRequirements {
                stage: role,
                shader_hash: 1,
                push_plan: None,
                user_data: vec![],
                user_data_dwords: 0,
                uses_bda_user_data: false,
                uses_root_table: false,
                uses_globals_table: false,
                native_layout_indices: BTreeMap::new(),
                host_word_base: 0,
                root_bindings: vec![],
                required_table_slots: BTreeSet::new(),
                half_views: BTreeSet::new(),
                required_sampler_table_slots: BTreeSet::new(),
                sampler_table_root_slots: BTreeSet::new(),
                sampler_heap_const_slots: BTreeSet::new(),
                sampler_heap_dynamic: false,
                unused_native_layout_dwords: BTreeSet::new(),
                raw_buffer_table_slots: BTreeSet::new(),
                structured_strides: BTreeMap::new(),
                set0_accesses: vec![],
                proven_set0_slots: vec![],
                reflected_images: vec![],
                table_image_usages: BTreeMap::new(),
                dynamic_heap_unsafe: false,
                diff_heap_compat: Default::default(),
                uses_dynamic_sampler_heap: false,
                uses_rtas: false,
                uses_global_memory_or_pool: false,
                uses_shifts_table: false,
                uses_strides_table: false,
                input_semantics: vec![],
                output_semantics: vec![],
                prim_output_semantics: vec![],
                required_subgroup_size: None,
                compute_workgroup_size: None,
                shared_memory_bytes: 0,
                mesh_output_vertices: None,
                mesh_output_primitives: None,
                loop_report_store_emitted: false,
                has_loop_backedge: false,
                verified_loop_cap_guards: BTreeSet::new(),
                loop_caps: LoopCapProvenance::Scanned,
            },
        };
        let draw = ReplayDispatch::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 };
        let mut p = plan(StageCombo::VertexPixel, draw.clone(), vec![]);
        p.stages = vec![module(StageRole::Pixel), module(StageRole::Vertex)];
        let order: Vec<_> = ordered_stages(&p).unwrap().iter().map(|s| s.role).collect();
        assert_eq!(order, [StageRole::Vertex, StageRole::Pixel]);
        p.stages = vec![module(StageRole::Pixel), module(StageRole::Pixel)];
        assert!(ordered_stages(&p).is_err());
        assert!(combo_dispatch_ok(StageCombo::VertexOnly, &draw));
        assert!(!combo_dispatch_ok(StageCombo::MeshPixel, &draw));
        assert!(combo_dispatch_ok(StageCombo::MeshOnly, &ReplayDispatch::Mesh { groups: [1, 1, 1] }));
        assert!(!combo_dispatch_ok(StageCombo::Compute, &ReplayDispatch::Mesh { groups: [1, 1, 1] }));
    }

    fn indirect_dispatch(kind: u8, stride: u32, max_count: u32, effective_count: u32, count: Option<usize>) -> ReplayDispatch {
        let (args_buf_idx, count_buf_idx) = (0, count);
        match kind {
            0 => ReplayDispatch::DrawIndirect { args_buf_idx, count_buf_idx, stride, max_count, effective_count },
            1 => ReplayDispatch::DrawIndexedIndirect { args_buf_idx, count_buf_idx, stride, max_count, effective_count },
            _ => ReplayDispatch::MeshIndirect { args_buf_idx, count_buf_idx, stride, max_count, effective_count },
        }
    }

    fn indirect_buffer(key: &str, words: &[u32], usage_flags: u32) -> super::super::types::BufferUploadPlan {
        super::super::types::BufferUploadPlan {
            key: key.into(),
            bytes: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            writable: false,
            usage_flags,
            title_gpu_va: 0,
        }
    }

    fn indirect_plan(dispatch: ReplayDispatch, args: &[u32], count: Option<u32>) -> ReplayPlan {
        let combo = if matches!(dispatch, ReplayDispatch::MeshIndirect { .. }) { StageCombo::MeshOnly } else { StageCombo::VertexOnly };
        let indexed = matches!(dispatch, ReplayDispatch::DrawIndexedIndirect { .. });
        let mut p = plan(combo, dispatch, vec![]);
        p.buffers.push(indirect_buffer("args", args, BUF_USAGE_INDIRECT));
        if let Some(c) = count {
            p.buffers.push(indirect_buffer("count", &[c], BUF_USAGE_INDIRECT));
        }
        if indexed {
            p.buffers.push(indirect_buffer("ib", &[0, 0], BUF_USAGE_INDEX));
            p.index_buffer = Some((p.buffers.len() - 1, false));
        }
        p
    }

    #[test]
    fn graphics_indirect_dispatches_pair_with_their_stage_combo() {
        let draw = indirect_dispatch(0, 16, 1, 1, None);
        let indexed = indirect_dispatch(1, 20, 1, 1, None);
        let mesh = indirect_dispatch(2, 12, 1, 1, None);
        for combo in [StageCombo::VertexPixel, StageCombo::VertexOnly] {
            assert!(combo_dispatch_ok(combo, &draw) && combo_dispatch_ok(combo, &indexed));
            assert!(!combo_dispatch_ok(combo, &mesh));
        }
        for combo in [StageCombo::MeshPixel, StageCombo::MeshOnly] {
            assert!(combo_dispatch_ok(combo, &mesh));
            assert!(!combo_dispatch_ok(combo, &draw) && !combo_dispatch_ok(combo, &indexed));
        }
        for d in [&draw, &indexed, &mesh] {
            assert!(!combo_dispatch_ok(StageCombo::Compute, d));
        }
    }

    #[test]
    fn graphics_indirect_validation_accepts_counted_uncounted_and_empty_draws() {
        let profile = super::super::translate::fixtures::profile(TargetId::RadvW64);
        let ok = |p: ReplayPlan| validate_graphics_indirect_dispatch(&p, &profile);
        assert_eq!(ok(indirect_plan(indirect_dispatch(0, 16, 2, 2, None), &[3, 1, 0, 0, 6, 1, 0, 0], None)), Ok(()));
        assert_eq!(ok(indirect_plan(indirect_dispatch(0, 16, 2, 1, Some(1)), &[3, 1, 0, 0, 6, 1, 0, 0], Some(1))), Ok(()));
        assert_eq!(ok(indirect_plan(indirect_dispatch(0, 16, 2, 2, Some(1)), &[0; 8], Some(9))), Ok(()), "count clamps to max_count");
        assert_eq!(ok(indirect_plan(indirect_dispatch(0, 16, 1, 0, Some(1)), &[0; 4], Some(0))), Ok(()), "zero draws");
        assert_eq!(ok(indirect_plan(indirect_dispatch(1, 20, 1, 1, None), &[3, 1, 0, 0, 0], None)), Ok(()));
        assert_eq!(ok(indirect_plan(indirect_dispatch(1, 24, 2, 2, Some(1)), &[0; 12], Some(2))), Ok(()));
        assert_eq!(ok(indirect_plan(indirect_dispatch(2, 12, 2, 2, None), &[1, 1, 1, 4, 2, 1], None)), Ok(()));
        assert_eq!(ok(indirect_plan(indirect_dispatch(2, 16, 2, 1, Some(1)), &[1, 1, 1, 0, 0, 0, 0, 0], Some(1))), Ok(()));
        let direct = plan(StageCombo::VertexOnly, ReplayDispatch::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }, vec![]);
        assert_eq!(ok(direct), Ok(()), "direct draws are not indirect-validated");
    }

    #[test]
    fn graphics_indirect_validation_rejects_every_broken_shape() {
        let profile = super::super::translate::fixtures::profile(TargetId::RadvW64);
        let err = |p: ReplayPlan, needle: &str| {
            let e = validate_graphics_indirect_dispatch(&p, &profile).unwrap_err();
            assert!(e.contains(needle), "{needle}: {e}");
        };
        err(indirect_plan(indirect_dispatch(0, 16, 0, 0, None), &[0; 4], None), "max_count 0");
        err(indirect_plan(indirect_dispatch(0, 16, 1, 2, None), &[0; 8], None), "effective_count 2");
        err(indirect_plan(indirect_dispatch(0, 12, 1, 1, None), &[0; 4], None), "stride 12");
        err(indirect_plan(indirect_dispatch(1, 16, 1, 1, None), &[0; 5], None), "stride 16");
        err(indirect_plan(indirect_dispatch(2, 8, 1, 1, None), &[0; 3], None), "stride 8");
        err(indirect_plan(indirect_dispatch(0, 18, 1, 1, None), &[0; 5], None), "stride 18");
        err(indirect_plan(indirect_dispatch(0, 16, 2, 2, None), &[0; 7], None), "needs 32");
        err(indirect_plan(indirect_dispatch(0, 16, 2, 1, None), &[0; 8], None), "executes 2 draws");
        err(indirect_plan(indirect_dispatch(0, 16, 2, 2, Some(1)), &[0; 8], Some(1)), "executes 1 draws");
        let mut short = indirect_plan(indirect_dispatch(0, 16, 1, 1, Some(1)), &[0; 4], Some(1));
        short.buffers[1].bytes.truncate(3);
        err(short, "fewer than 4 bytes");
        let mut no_usage = indirect_plan(indirect_dispatch(0, 16, 1, 1, None), &[0; 4], None);
        no_usage.buffers[0].usage_flags = BUF_USAGE_VERTEX;
        err(no_usage, "lacks BUF_USAGE_INDIRECT");
        let mut count_usage = indirect_plan(indirect_dispatch(0, 16, 1, 1, Some(1)), &[0; 4], Some(1));
        count_usage.buffers[1].usage_flags = BUF_USAGE_STORAGE;
        err(count_usage, "count buffer");
        err(indirect_plan(indirect_dispatch(0, 16, 1, 1, Some(5)), &[0; 4], None), "missing buffer 5");
        let mut no_ib = indirect_plan(indirect_dispatch(1, 20, 1, 1, None), &[0; 5], None);
        no_ib.index_buffer = None;
        err(no_ib, "without an index buffer");
        err(indirect_plan(indirect_dispatch(2, 12, 2, 2, None), &[1, 1, 1, 65_536, 1, 1], None), "record 1");
        err(indirect_plan(indirect_dispatch(2, 12, 1, 1, None), &[4096, 4096, 1], None), "maxMeshWorkGroupTotalCount");
        let mut few = profile.clone();
        few.max_draw_indirect_count = 1;
        let p = indirect_plan(indirect_dispatch(0, 16, 2, 2, None), &[0; 8], None);
        assert!(validate_graphics_indirect_dispatch(&p, &few).unwrap_err().contains("device max 1"));
    }

    #[test]
    fn temp_dir_guard_is_private_and_removed_on_drop() {
        let path = {
            let g = TempDirGuard::new("unit").unwrap();
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(g.path()).unwrap().permissions().mode() & 0o777, 0o700);
            write_atomic_0600(&g.path().join("x.bin"), b"abc").unwrap();
            g.path().to_path_buf()
        };
        assert!(!path.exists());
    }

    #[test]
    fn set0_ssbo_range_floors_to_dwords_caps_at_sentinel_and_nulls_sub_dword() {
        assert_eq!(floor_set0_ssbo_range(0, 0), None);
        for small in 1..4 {
            assert_eq!(floor_set0_ssbo_range(small, u64::from(u32::MAX)), None, "small {small}");
        }
        for partial in 4..8 {
            assert_eq!(floor_set0_ssbo_range(partial, u64::from(u32::MAX)), Some(4), "partial {partial}");
        }
        assert_eq!(floor_set0_ssbo_range(1023, 0), Some(1020));
        assert_eq!(floor_set0_ssbo_range(u64::from(u32::MAX), u64::from(u32::MAX)), Some(MAX_SET0_SSBO_RANGE));
        assert_eq!(floor_set0_ssbo_range(1 << 40, 0), Some(MAX_SET0_SSBO_RANGE));
        assert_eq!(floor_set0_ssbo_range(4096, 1023), Some(1020));

        use ash::vk::Handle;
        let fake = vk::Buffer::from_raw(7);
        let null_desc = set0_ssbo_descriptor_info(fake, 64, 3, u32::MAX);
        assert_eq!((null_desc.buffer, null_desc.offset, null_desc.range), (vk::Buffer::null(), 0, vk::WHOLE_SIZE));
        let floored = set0_ssbo_descriptor_info(fake, 64, 14, u32::MAX);
        assert_eq!((floored.buffer, floored.offset, floored.range), (fake, 64, 12));

        assert!(pipeline_robustness_ssbo2_info(false).is_none());
        let rob = pipeline_robustness_ssbo2_info(true).expect("d3 robustness");
        assert_eq!(rob.storage_buffers, vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2);
        assert_eq!(rob.uniform_buffers, vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT);
        assert_eq!(rob.vertex_inputs, vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT);
        assert_eq!(rob.images, vk::PipelineRobustnessImageBehaviorEXT::DEVICE_DEFAULT);
    }

    #[test]
    fn captured_stride_stencil_ref_and_blend_constants_reach_pipeline_state() {
        let layout = vertex_input_layout(&[attr(0, 0, 0), attr(1, 1, 4)], &[(0, 0, 24), (1, 1, 0)], false).unwrap();
        let strides: Vec<(u32, u32)> = layout.bindings.iter().map(|b| (b.binding, b.stride)).collect();
        assert_eq!(strides, [(0, 24), (1, 0)]);
        let err = vertex_input_layout(&[attr(0, 0, 0)], &[(0, 0, MAX_VERTEX_BUFFER_STRIDE + 1)], false).unwrap_err();
        assert!(err.contains("exceeds"), "{err}");

        let keep = DecodedStencilOp { fail_op: 1, depth_fail_op: 1, pass_op: 1, func: 8 };
        let equal_replace = DecodedStencilOp { func: 3, pass_op: 3, ..keep };
        assert!(stencil_face(&equal_replace, 0xff, 0xff, None).is_err());
        let face = stencil_face(&equal_replace, 0xf0, 0x0f, Some(0x5a)).unwrap();
        assert_eq!((face.reference, face.compare_op, face.pass_op), (0x5a, vk::CompareOp::EQUAL, vk::StencilOp::REPLACE));
        assert_eq!(stencil_face(&keep, 0xff, 0xff, None).unwrap().reference, 0);

        let constant = DecodedBlendRt {
            blend_enable: true,
            src_blend: 14,
            dst_blend: 1,
            blend_op: 1,
            src_blend_alpha: 2,
            dst_blend_alpha: 1,
            blend_op_alpha: 1,
            write_mask: 0xf,
            ..DecodedBlendRt::default()
        };
        let a = blend_attachment(&constant, false).unwrap();
        assert!(uses_blend_constants(&a));
        assert!(!uses_blend_constants(&blend_attachment(&DecodedBlendRt { blend_enable: false, ..constant }, false).unwrap()));
        assert!(!uses_blend_constants(&blend_attachment(&DecodedBlendRt { src_blend: 2, ..constant }, false).unwrap()));
    }

    #[test]
    fn unpack_x8_d24_unorm_to_f32_masks_top_byte_and_converts_bounds() {
        let words = [0x0000_0000u32, 0x00ff_ffff, 0x41e0_23e5, 0x00e0_23e5, 0xff00_0000, 0xabff_ffff];
        let src: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let out = unpack_x8_d24_unorm_to_f32(&src).unwrap();
        assert_eq!(out.len(), src.len());
        let floats: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(floats[0], 0.0);
        assert_eq!(floats[1], 1.0);
        assert_eq!(floats[2].to_bits(), floats[3].to_bits());
        assert_eq!(floats[2], (0x00e0_23e5u32 as f32) / 16_777_215.0);
        assert_eq!(floats[4], 0.0);
        assert_eq!(floats[5], 1.0);
        assert!(unpack_x8_d24_unorm_to_f32(&[]).unwrap().is_empty());
        assert!(unpack_x8_d24_unorm_to_f32(&[0, 1, 2]).unwrap_err().contains("multiple of 4"));
    }

    #[test]
    fn conservative_raster_and_depth_stencil_state_enforce_caps_and_dsv_unbound() {
        assert!(conservative_raster_state(0, false).unwrap().is_none());
        assert!(
            conservative_raster_state(1, false)
                .unwrap_err()
                .contains("VK_EXT_conservative_rasterization")
        );
        let cons = conservative_raster_state(1, true).unwrap().expect("conservative enabled");
        assert_eq!(cons.conservative_rasterization_mode, vk::ConservativeRasterizationModeEXT::OVERESTIMATE);
        assert_eq!(cons.extra_primitive_overestimation_size, 0.0);

        let full_ds = DecodedDepthStencilState {
            depth_enable: true,
            depth_write_mask: 1,
            depth_func: 2,
            stencil_enable: true,
            stencil_read_mask: 0xff,
            stencil_write_mask: 0xff,
            front: DecodedStencilOp { fail_op: 1, depth_fail_op: 1, pass_op: 3, func: 3 },
            back: DecodedStencilOp { fail_op: 1, depth_fail_op: 1, pass_op: 3, func: 3 },
            depth_bounds_test_enable: true,
        };
        let unbound = build_depth_stencil_state(&full_ds, false, false, None, None).unwrap();
        assert_eq!(unbound.depth_test_enable, vk::FALSE);
        assert_eq!(unbound.depth_write_enable, vk::FALSE);
        assert_eq!(unbound.stencil_test_enable, vk::FALSE);
        assert_eq!(unbound.depth_bounds_test_enable, vk::FALSE);

        assert!(build_depth_stencil_state(&full_ds, true, false, Some((0.1, 0.9)), Some(1)).is_err());
        assert!(build_depth_stencil_state(&full_ds, true, true, None, Some(1)).is_err());
        let bound = build_depth_stencil_state(&full_ds, true, true, Some((0.25, 0.75)), Some(7)).unwrap();
        assert_eq!(bound.depth_test_enable, vk::TRUE);
        assert_eq!(bound.depth_write_enable, vk::TRUE);
        assert_eq!(bound.stencil_test_enable, vk::TRUE);
        assert_eq!(bound.depth_bounds_test_enable, vk::TRUE);
        assert_eq!((bound.min_depth_bounds, bound.max_depth_bounds), (0.25, 0.75));
    }

    #[test]
    fn root_table_and_view_address_patch_apply_buffer_offsets() {
        let mut table = rt(StageRole::Compute, vec![Some(1), None, Some(0)], None);
        table.root_desc_buf_offsets = vec![256, 0, 16];
        let bufs = [(0x5000, 64), (0x6000, 1024)];
        let out = encode_root_table(&table, 0x9000, &bufs, 0x7000).unwrap();
        assert_eq!((qword(&out, 96), word(&out, 104)), (0x6100, 768));
        assert_eq!((qword(&out, 112), word(&out, 120)), (0x7000, 0));
        assert_eq!((qword(&out, 128), word(&out, 136)), (0x5010, 48));

        table.root_desc_buf_offsets = vec![1025, 0, 0];
        assert!(encode_root_table(&table, 0x9000, &bufs, 0x7000).unwrap_err().contains("exceeds"));

        let patch = ViewAddressPatch { role: StageRole::Compute, dword_index: 0, buf_idx: 1, byte_offset: 128, hi: false };
        assert_eq!(resolve_view_patch_va(&patch, &bufs).unwrap(), 0x6080);
        let oob = ViewAddressPatch { byte_offset: 1025, ..patch };
        assert!(resolve_view_patch_va(&oob, &bufs).unwrap_err().contains("exceeds"));
    }

    #[test]
    fn parallel_dual_gpu_pipeline_preserves_order_and_bounds_in_flight() {
        let empty_items: &[u64] = &[];
        let empty: Vec<u64> = run_parallel_dual_gpu_pipeline(
            empty_items,
            4,
            2,
            2,
            |i, &x| DualGpuPrep { rtx: x, radv: x, meta: i },
            |_, w| w,
            |_, w| w,
            |_, _, a, b| a + b,
        );
        assert!(empty.is_empty());

        let items: Vec<usize> = (0..48).collect();
        let max_in_flight = 4usize;
        let active = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let out = run_parallel_dual_gpu_pipeline(
            &items,
            max_in_flight,
            4,
            3,
            |idx, &val| {
                let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                if idx % 3 == 0 {
                    std::thread::yield_now();
                }
                DualGpuPrep { rtx: val * 10 + 1, radv: val * 10 + 2, meta: val }
            },
            |idx, w| {
                for _ in 0..(idx % 5) {
                    std::thread::yield_now();
                }
                w + 1000
            },
            |idx, w| {
                for _ in 0..((4 - (idx % 5)) * 2) {
                    std::thread::yield_now();
                }
                w + 2000
            },
            |idx, meta, rtx_out, radv_out| {
                let res = (idx, meta, rtx_out, radv_out);
                active.fetch_sub(1, Ordering::SeqCst);
                res
            },
        );
        assert_eq!(out.len(), items.len());
        for (i, &(idx, meta, rtx_out, radv_out)) in out.iter().enumerate() {
            assert_eq!((idx, meta, rtx_out, radv_out), (i, i, i * 10 + 1001, i * 10 + 2002));
        }
        assert_eq!(active.load(Ordering::SeqCst), 0);
        assert!(
            peak.load(Ordering::SeqCst) <= max_in_flight,
            "peak in-flight {} exceeded limit {max_in_flight}",
            peak.load(Ordering::SeqCst)
        );
    }
}

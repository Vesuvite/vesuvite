use crate::capture::{CLEAR, VERTICES, VsInputAttr, VsInputScalar};
use crate::fixture::SamplerHeapMode;
use crate::gpu::{
    self, Buffer, CorpusJob, JobImage, JobSampler, PUSH_BYTES, RECORDS_PUSH_BYTES, RtImage, Set0Binding, Set0Desc,
};
use crate::gpu::records_host::form::check_reads;
use crate::gpu::records_host::memory::OPEN_END_BYTES;
use ash::vk;
use vesuvite_gpu_abi::push_plan::Side;
use vesuvite_shader::{HwStage, emit_spirv::SpirvShader};

pub const SIDE: u32 = 16;
/// Of the sink and of the fault ring of a draw on records.
const HOST_BYTES: u64 = 64 << 10;
use crate::device::Gpu;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawMode {
    SingleWithCompanion,
    Paired,
    DepthOnly,
}

struct Draw<'a> {
    gpu: &'a Gpu<'a>,
    stage: vk::ShaderStageFlags,
    visible: vk::ShaderStageFlags,
    sampler_set: usize,
    pixel_samplers: Vec<JobSampler>,
    pixel_pin: Option<u32>,
    mode: DrawMode,
    sampler_heap_mode: SamplerHeapMode,
    vs_inputs: Vec<(u32, VsInputScalar)>,
    seed: u64,
    verbose: bool,
    capture: Option<usize>,
    target: usize,
    colors: Vec<vk::Format>,
    writes: Vec<vk::ColorComponentFlags>,
    depth: bool,
}

#[derive(Default)]
struct Resources {
    buffers: Vec<Buffer>,
    cmd: Option<vk::CommandBuffer>,
    fence: Option<vk::Fence>,
    pipeline: Option<vk::Pipeline>,
    pipeline_layout: Option<vk::PipelineLayout>,
    set_layouts: Vec<vk::DescriptorSetLayout>,
    desc_pool: Option<vk::DescriptorPool>,
    samplers: Vec<vk::Sampler>,
    buffer_views: Vec<vk::BufferView>,
    images: Vec<RtImage>,
    modules: Vec<vk::ShaderModule>,
}
struct Scope<'a> {
    gpu: &'a Gpu<'a>,
    owned: Resources,
    in_flight: bool,
}
impl Drop for Scope<'_> {
    fn drop(&mut self) {
        if self.gpu.is_poisoned() {
            // Never call device_wait_idle() or destroy handles after a GPU hang or device loss.
            return;
        }
        let d = &self.gpu.device;
        unsafe {
            if self.in_flight
                && !matches!(
                    d.device_wait_idle(),
                    Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST)
                )
            {
                return;
            }
            let r = std::mem::take(&mut self.owned);
            if let Some(f) = r.fence {
                d.destroy_fence(f, None)
            }
            if let Some(c) = r.cmd {
                d.free_command_buffers(self.gpu.pool, &[c])
            }
            if let Some(p) = r.pipeline {
                d.destroy_pipeline(p, None)
            }
            if let Some(layout) = r.pipeline_layout {
                d.destroy_pipeline_layout(layout, None)
            }
            if let Some(pool) = r.desc_pool {
                d.destroy_descriptor_pool(pool, None)
            }
            for h in r.modules {
                d.destroy_shader_module(h, None)
            }
            for h in r.set_layouts {
                d.destroy_descriptor_set_layout(h, None)
            }
            for h in r.samplers {
                d.destroy_sampler(h, None)
            }
            for h in r.buffer_views {
                d.destroy_buffer_view(h, None)
            }
            for b in r.buffers {
                d.destroy_buffer(b.buffer, None);
                d.free_memory(b.memory, None)
            }
            for h in r.images {
                d.destroy_image_view(h.view, None);
                d.destroy_image(h.img, None);
                d.free_memory(h.mem, None)
            }
        }
    }
}
impl<'a> std::ops::Deref for Draw<'a> {
    type Target = Gpu<'a>;
    fn deref(&self) -> &Self::Target {
        self.gpu
    }
}

/// Returns true when `words` performs both `OpImageRead` and `OpImageWrite` against the same
/// storage-image/storage-texel descriptor `(set, binding)` (or aliasing set-0 resource, or
/// conservatively when either image origin is unresolved) and that resource is actually populated.
pub(crate) fn spirv_has_storage_image_rmw(words: &[u32], set0: &[Set0Binding]) -> bool {
    use vesuvite_shader::emit_spirv::types::{dec, op};
    use std::collections::HashMap;

    const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;

    let mut var_set: HashMap<u32, u32> = HashMap::new();
    let mut var_binding: HashMap<u32, u32> = HashMap::new();
    let mut consts: HashMap<u32, u32> = HashMap::new();
    let mut ptr_origin: HashMap<u32, (u32, Option<u32>)> = HashMap::new();
    let mut img_origin: HashMap<u32, (u32, Option<u32>)> = HashMap::new();
    let mut reads: Vec<(u32, u32, Option<u32>)> = Vec::new();
    let mut writes: Vec<(u32, u32, Option<u32>)> = Vec::new();
    let mut unresolved_read = false;
    let mut unresolved_write = false;

    let resolve_ptr = |id: u32, ptrs: &HashMap<u32, (u32, Option<u32>)>| -> (u32, Option<u32>) {
        ptrs.get(&id).copied().unwrap_or((id, None))
    };

    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        if len == 0 || i + len > words.len() {
            break;
        }
        let opcode = words[i] as u16;
        match opcode {
            op::DECORATE if len >= 4 => {
                let target = words[i + 1];
                let d = words[i + 2];
                let val = words[i + 3];
                if d == dec::DESCRIPTOR_SET {
                    var_set.insert(target, val);
                } else if d == dec::BINDING {
                    var_binding.insert(target, val);
                }
            }
            op::CONSTANT if len == 4 => {
                consts.insert(words[i + 2], words[i + 3]);
            }
            op::CONSTANT_NULL if len == 3 => {
                consts.insert(words[i + 2], 0);
            }
            op::ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if len >= 4 => {
                let id = words[i + 2];
                let base = words[i + 3];
                let (root, prev_idx) = resolve_ptr(base, &ptr_origin);
                let idx = if len >= 5 {
                    consts.get(&words[i + 4]).copied()
                } else {
                    prev_idx
                };
                ptr_origin.insert(id, (root, idx));
            }
            op::LOAD if len >= 4 => {
                let id = words[i + 2];
                let ptr = words[i + 3];
                let origin = resolve_ptr(ptr, &ptr_origin);
                if var_binding.contains_key(&origin.0) {
                    img_origin.insert(id, origin);
                }
            }
            op::COPY_OBJECT if len >= 4 => {
                let id = words[i + 2];
                let src = words[i + 3];
                if let Some(&o) = ptr_origin.get(&src) {
                    ptr_origin.insert(id, o);
                }
                if let Some(&o) = img_origin.get(&src) {
                    img_origin.insert(id, o);
                }
            }
            op::IMAGE_READ if len >= 4 => {
                if let Some(&(var, idx)) = img_origin.get(&words[i + 3])
                    && let Some(&binding) = var_binding.get(&var)
                {
                    let set = var_set.get(&var).copied().unwrap_or(0);
                    reads.push((set, binding, idx));
                } else {
                    unresolved_read = true;
                }
            }
            op::IMAGE_WRITE if len >= 2 => {
                if let Some(&(var, idx)) = img_origin.get(&words[i + 1])
                    && let Some(&binding) = var_binding.get(&var)
                {
                    let set = var_set.get(&var).copied().unwrap_or(0);
                    writes.push((set, binding, idx));
                } else {
                    unresolved_write = true;
                }
            }
            _ => {}
        }
        i += len;
    }

    let is_storage_binding = |b: &Set0Binding| {
        matches!(
            b.ty,
            vk::DescriptorType::STORAGE_IMAGE | vk::DescriptorType::STORAGE_TEXEL_BUFFER
        ) && !b.slots.is_empty()
    };

    if (unresolved_read || unresolved_write)
        && (!reads.is_empty() || unresolved_read)
        && (!writes.is_empty() || unresolved_write)
    {
        return set0.iter().any(is_storage_binding)
            || reads.iter().chain(&writes).any(|&(s, _, _)| s != 0);
    }

    let slots_for = |binding: u32, slot: Option<u32>| -> Vec<&Set0Desc> {
        let Some(b) = set0.iter().find(|b| b.binding == binding && is_storage_binding(b)) else {
            return Vec::new();
        };
        match slot {
            Some(idx) => b.slots.get(idx as usize).into_iter().collect(),
            None => b.slots.iter().collect(),
        }
    };
    let same_resource = |a: &Set0Desc, b: &Set0Desc| match (a, b) {
        (Set0Desc::Image { image: ia }, Set0Desc::Image { image: ib }) => ia == ib,
        (
            Set0Desc::Texel { buf: ba, .. },
            Set0Desc::Texel { buf: bb, .. },
        ) => ba == bb,
        _ => false,
    };

    reads.iter().any(|&(rs, rb, ri)| {
        writes.iter().any(|&(ws, wb, wi)| {
            if rs != ws {
                return false;
            }
            if rs != 0 {
                return rb == wb && (ri.is_none() || wi.is_none() || ri == wi);
            }
            if rb == wb && (ri.is_none() || wi.is_none() || ri == wi) {
                return !slots_for(rb, ri.or(wi)).is_empty();
            }
            let r_slots = slots_for(rb, ri);
            let w_slots = slots_for(wb, wi);
            r_slots
                .iter()
                .any(|ra| w_slots.iter().any(|wb_desc| same_resource(ra, wb_desc)))
        })
    })
}

/// Returns true when `words` declares or reads `BuiltIn PrimitiveId`.
pub(crate) fn spirv_reads_primitive_id(words: &[u32]) -> bool {
    use vesuvite_shader::emit_spirv::types::{builtin, dec, op};
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        if len == 0 || i + len > words.len() {
            break;
        }
        let opcode = words[i] as u16;
        match opcode {
            op::DECORATE if len >= 4 && words[i + 2] == dec::BUILTIN && words[i + 3] == builtin::PRIMITIVE_ID => {
                return true;
            }
            op::MEMBER_DECORATE
                if len >= 5 && words[i + 3] == dec::BUILTIN && words[i + 4] == builtin::PRIMITIVE_ID =>
            {
                return true;
            }
            _ => {}
        }
        i += len;
    }
    false
}

/// Builds a non-repeating 1:1 index buffer `[0, 1, ..., triangles * 3 - 1]` for per-triangle split
/// rendering so every vertex executes strictly once (no repeated vertex side effects or capture
/// overwrites) while preserving guest `VertexId = VertexIndex - BaseVertex` (`vertexOffset == 0`).
pub(crate) fn split_triangle_indices(triangles: u32) -> (Vec<u32>, Vec<(u32, u32)>) {
    let total = triangles * 3;
    let indices: Vec<u32> = (0..total).collect();
    let ranges: Vec<(u32, u32)> = (0..triangles).map(|tri| (tri * 3, 3)).collect();
    (indices, ranges)
}

fn regions(im: &JobImage) -> Vec<vk::BufferImageCopy> {
    let mut at = 0;
    (0..im.mips)
        .map(|m| {
            let [w, h, d] = im.mip_extent(m);
            let r = vk::BufferImageCopy::default()
                .buffer_offset(at)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(aspect_of(im.format))
                        .mip_level(m)
                        .layer_count(im.layers),
                )
                .image_extent(vk::Extent3D {
                    width: w,
                    height: h,
                    depth: d,
                });
            at += u64::from(w * h * d * im.layers) * JobImage::texel_bytes(im.format);
            r
        })
        .collect()
}

fn aspect_of(format: vk::Format) -> vk::ImageAspectFlags {
    if format == vk::Format::D32_SFLOAT {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

const ARENA_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER.as_raw()
        | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

impl Draw<'_> {
    fn format_has(
        &self,
        format: vk::Format,
        want: vk::FormatFeatureFlags,
        buffer: bool,
    ) -> Result<(), String> {
        let p = unsafe {
            self.instance
                .get_physical_device_format_properties(self.pd, format)
        };
        let have = if buffer {
            p.buffer_features
        } else {
            p.optimal_tiling_features
        };
        if have.contains(want) {
            Ok(())
        } else {
            Err(format!("{}: {format:?} lacks {want:?}", self.id.name))
        }
    }

    fn corpus_image(&self, im: &JobImage, target: bool) -> Result<RtImage, String> {
        let d = &self.device;
        let mut usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC;
        let mut want = vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::TRANSFER_DST
            | vk::FormatFeatureFlags::TRANSFER_SRC;
        if target {
            if im.format == vk::Format::D32_SFLOAT {
                usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
                want |= vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
            } else {
                usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
                want |= vk::FormatFeatureFlags::COLOR_ATTACHMENT
            }
        } else if im.storage {
            usage |= vk::ImageUsageFlags::STORAGE;
            want |= vk::FormatFeatureFlags::STORAGE_IMAGE;
        }
        self.format_has(im.format, want, false)?;
        let (image_type, flags) = match im.view_type {
            vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_1D_ARRAY => {
                (vk::ImageType::TYPE_1D, vk::ImageCreateFlags::empty())
            }
            vk::ImageViewType::TYPE_3D => (vk::ImageType::TYPE_3D, vk::ImageCreateFlags::empty()),
            vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY => (
                vk::ImageType::TYPE_2D,
                vk::ImageCreateFlags::CUBE_COMPATIBLE,
            ),
            _ => (vk::ImageType::TYPE_2D, vk::ImageCreateFlags::empty()),
        };
        let info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(image_type)
            .format(im.format)
            .extent(vk::Extent3D {
                width: im.extent[0],
                height: im.extent[1],
                depth: im.extent[2],
            })
            .mip_levels(im.mips)
            .array_layers(im.layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let img = unsafe { d.create_image(&info, None) }
            .map_err(|e| format!("create image {im:?}: {e:?}"))?;
        let req = unsafe { d.get_image_memory_requirements(img) };
        let type_index = self
            .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .or_else(|| self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::empty()));
        let Some(type_index) = type_index else {
            unsafe { d.destroy_image(img, None) };
            return Err("no memory type for an image".into());
        };
        let mem = match unsafe {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(type_index),
                None,
            )
        } {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_image(img, None) };
                return Err(format!("allocate image: {e:?}"));
            }
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect_of(im.format))
            .level_count(im.mips)
            .layer_count(im.layers);
        let view_info = vk::ImageViewCreateInfo::default()
            .image(img)
            .view_type(im.view_type)
            .format(im.format)
            .subresource_range(range);
        match unsafe { d.bind_image_memory(img, mem, 0) }
            .and_then(|()| unsafe { d.create_image_view(&view_info, None) })
        {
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
        unsafe { self.device.create_sampler(&info, None) }
            .map_err(|e| format!("create sampler {s:?}: {e:?}"))
    }

    fn layouts(
        &self,
        job: &CorpusJob<'_>,
        owned: &mut Resources,
    ) -> Result<[vk::DescriptorSetLayout; 4], String> {
        let d = &self.device;
        let set0: Vec<_> = job
            .set0
            .iter()
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b.binding)
                    .descriptor_type(b.ty)
                    .descriptor_count(b.slots.len() as u32)
                    .stage_flags(self.visible)
            })
            .collect();
        let samplers = |n: usize, stage: vk::ShaderStageFlags| {
            (0..n as u32)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(stage)
                })
                .collect::<Vec<_>>()
        };
        let set1 = samplers(job.samplers.len(), self.stage);
        let set2 = samplers(self.pixel_samplers.len(), vk::ShaderStageFlags::FRAGMENT);

        let mut tap = Vec::new();
        if self.capture.is_some() {
            tap.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(self.stage),
            );
        }
        if self.sampler_heap_mode == SamplerHeapMode::SplitCompareAtSet3 {
            tap.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(crate::fixture::SAMPLER_HEAP_SLOTS as u32)
                    .stage_flags(self.visible),
            );
        }
        let empty = Vec::new();
        let mut layouts = [vk::DescriptorSetLayout::null(); 4];
        let mut bindings = [&set0, &empty, &set2, &tap];
        bindings[self.sampler_set] = &set1;
        for (i, bindings) in bindings.into_iter().enumerate() {
            let l = unsafe {
                d.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings),
                    None,
                )
            }
            .map_err(|e| format!("set {i} layout: {e:?}"))?;
            owned.set_layouts.push(l);
            layouts[i] = l;
        }
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::ALL)
            .offset(0)
            .size(if job.records.is_some() { RECORDS_PUSH_BYTES } else { PUSH_BYTES })];
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|e| format!("pipeline layout: {e:?}"))?;
        owned.pipeline_layout = Some(layout);

        Ok(layouts)
    }
    fn corpus_sets(
        &self,
        job: &CorpusJob<'_>,
        layouts: [vk::DescriptorSetLayout; 4],
        owned: &mut Resources,
    ) -> Result<[vk::DescriptorSet; 4], String> {
        let d = &self.device;
        let mut sizes: Vec<vk::DescriptorPoolSize> = job
            .set0
            .iter()
            .filter(|b| !b.slots.is_empty())
            .map(|b| vk::DescriptorPoolSize {
                ty: b.ty,
                descriptor_count: b.slots.len() as u32,
            })
            .collect();
        if job.samplers.len() + self.pixel_samplers.len() > 0 {
            sizes.push(vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: (job.samplers.len() + self.pixel_samplers.len()) as u32,
            });
        }

        if self.capture.is_some() {
            sizes.push(vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 1,
            })
        }
        if self.sampler_heap_mode == SamplerHeapMode::SplitCompareAtSet3 {
            sizes.push(vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: crate::fixture::SAMPLER_HEAP_SLOTS as u32,
            });
        }
        if sizes.is_empty() {
            sizes.push(vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 1,
            });
        }
        let pool = unsafe {
            d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(4)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|e| format!("descriptor pool: {e:?}"))?;
        owned.desc_pool = Some(pool);
        let sets = unsafe {
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )
        }
        .map_err(|e| format!("allocate sets: {e:?}"))?;

        if let Some(i) = self.capture {
            let buf = [vk::DescriptorBufferInfo::default()
                .buffer(owned.buffers[i].buffer)
                .range(job.buffers[i].len() as u64)];
            let w = vk::WriteDescriptorSet::default()
                .dst_set(sets[3])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf);
            unsafe { d.update_descriptor_sets(&[w], &[]) };
        }
        if self.sampler_heap_mode == SamplerHeapMode::SplitCompareAtSet3 {
            let mut cmp_palette = Vec::new();
            for s in crate::fixture::sampler_palette_compare() {
                let sampler = self.corpus_sampler(&s)?;
                owned.samplers.push(sampler);
                cmp_palette.push(sampler);
            }
            let cmp_infos: Vec<vk::DescriptorImageInfo> = (0..crate::fixture::SAMPLER_HEAP_SLOTS)
                .map(|i| vk::DescriptorImageInfo {
                    sampler: cmp_palette[i % cmp_palette.len()],
                    image_view: vk::ImageView::null(),
                    image_layout: vk::ImageLayout::UNDEFINED,
                })
                .collect();
            let w = vk::WriteDescriptorSet::default()
                .dst_set(sets[3])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&cmp_infos);
            unsafe { d.update_descriptor_sets(&[w], &[]) };
        }
        let palette = if job.set0.iter().any(|b| b.ty == vk::DescriptorType::SAMPLER) {
            let specs = if self.sampler_heap_mode == SamplerHeapMode::CompareOnly {
                crate::fixture::sampler_palette_compare()
            } else {
                crate::fixture::sampler_palette()
            };
            let mut made = Vec::new();
            for s in specs {
                let sampler = self.corpus_sampler(&s)?;
                owned.samplers.push(sampler);
                made.push(sampler);
            }
            made
        } else {
            Vec::new()
        };
        let tlas = if job
            .set0
            .iter()
            .any(|b| b.ty == vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
        {
            Some(self.ensure_rt_scene()?)
        } else {
            None
        };
        for b in &job.set0 {
            let mut buffer_infos = Vec::new();
            let mut image_infos = Vec::new();
            let mut views = Vec::new();
            let mut accels = Vec::new();
            for (i, s) in b.slots.iter().enumerate() {
                match (*s, b.ty) {
                    (Set0Desc::Null, vk::DescriptorType::SAMPLER) => {
                        image_infos.push(vk::DescriptorImageInfo {
                            sampler: palette[i % palette.len()],
                            image_view: vk::ImageView::null(),
                            image_layout: vk::ImageLayout::UNDEFINED,
                        });
                    }
                    (
                        Set0Desc::Buffer { buf, offset, range },
                        vk::DescriptorType::STORAGE_BUFFER,
                    ) => {
                        buffer_infos.push(vk::DescriptorBufferInfo {
                            buffer: owned.buffers[buf].buffer,
                            offset,
                            range,
                        });
                    }
                    (Set0Desc::Null, vk::DescriptorType::STORAGE_BUFFER) => {
                        buffer_infos.push(vk::DescriptorBufferInfo {
                            buffer: vk::Buffer::null(),
                            offset: 0,
                            range: vk::WHOLE_SIZE,
                        })
                    }
                    (
                        Set0Desc::Texel {
                            buf,
                            offset,
                            range,
                            format,
                        },
                        ty @ (vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                        | vk::DescriptorType::STORAGE_TEXEL_BUFFER),
                    ) => {
                        let want = if ty == vk::DescriptorType::UNIFORM_TEXEL_BUFFER {
                            vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER
                        } else {
                            vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER
                        };
                        self.format_has(format, want, true)?;
                        let info = vk::BufferViewCreateInfo::default()
                            .buffer(owned.buffers[buf].buffer)
                            .format(format)
                            .offset(offset)
                            .range(range);
                        let v = unsafe { d.create_buffer_view(&info, None) }
                            .map_err(|e| format!("buffer view: {e:?}"))?;
                        owned.buffer_views.push(v);
                        views.push(v);
                    }
                    (
                        Set0Desc::Null,
                        vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                        | vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                    ) => views.push(vk::BufferView::null()),
                    (
                        Set0Desc::Image { image },
                        vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::STORAGE_IMAGE,
                    ) => {
                        image_infos.push(vk::DescriptorImageInfo {
                            sampler: vk::Sampler::null(),
                            image_view: owned.images[image].view,
                            image_layout: vk::ImageLayout::GENERAL,
                        });
                    }
                    (
                        Set0Desc::Null,
                        vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::STORAGE_IMAGE,
                    ) => {
                        image_infos.push(vk::DescriptorImageInfo {
                            sampler: vk::Sampler::null(),
                            image_view: vk::ImageView::null(),
                            image_layout: vk::ImageLayout::GENERAL,
                        });
                    }
                    (Set0Desc::Accel, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR) => {
                        let handle = tlas.ok_or_else(|| {
                            format!("{} has no RT acceleration structure built", self.id.name)
                        })?;
                        accels.push(handle);
                    }
                    (Set0Desc::Null, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR) => {
                        accels.push(vk::AccelerationStructureKHR::null());
                    }
                    (s, ty) => {
                        return Err(format!(
                            "set-0 binding {} ({ty:?}) cannot hold {s:?}",
                            b.binding
                        ));
                    }
                }
            }
            if !accels.is_empty() {
                let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                    .acceleration_structures(&accels);
                let w = vk::WriteDescriptorSet::default()
                    .dst_set(sets[0])
                    .dst_binding(b.binding)
                    .descriptor_type(b.ty)
                    .descriptor_count(accels.len() as u32)
                    .push_next(&mut as_write);
                unsafe { d.update_descriptor_sets(&[w], &[]) };
                continue;
            }
            let mut w = vk::WriteDescriptorSet::default()
                .dst_set(sets[0])
                .dst_binding(b.binding)
                .descriptor_type(b.ty);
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
        let staged = job
            .samplers
            .iter()
            .enumerate()
            .map(|(i, s)| (self.sampler_set, i, s))
            .chain(self.pixel_samplers.iter().enumerate().map(|(i, s)| (2, i, s)));
        for (set, i, s) in staged {
            let sampler = self.corpus_sampler(s)?;
            owned.samplers.push(sampler);
            let info = [vk::DescriptorImageInfo {
                sampler,
                image_view: vk::ImageView::null(),
                image_layout: vk::ImageLayout::UNDEFINED,
            }];
            let w = vk::WriteDescriptorSet::default()
                .dst_set(sets[set])
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&info);
            unsafe { d.update_descriptor_sets(&[w], &[]) };
        }

        Ok(sets.try_into().unwrap())
    }

    fn pipeline(
        &self,
        s: &SpirvShader,
        other: &[u32],
        wave: u32,
        owned: &mut Resources,
    ) -> Result<Option<u32>, String> {
        let mesh = s.stage == HwStage::Ms;
        let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let mut pixel_req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let pin = if s.stage == HwStage::Vs {
            s.required_subgroup_size
        } else {
            Some(s.required_subgroup_size.unwrap_or(wave))
        };
        let plan = self
            .caps
            .resolve_stage(self.stage, pin, s.workgroup_size, false);
        if plan.required_subgroup_size != pin {
            return Err(format!("cannot pin {pin:?} for {:?}", s.stage));
        }
        let mut stages = Vec::new();
        let first = if mesh {
            vk::ShaderStageFlags::MESH_EXT
        } else {
            vk::ShaderStageFlags::VERTEX
        };
        let stage_list: Vec<vk::ShaderStageFlags> = if self.mode == DrawMode::DepthOnly {
            vec![first]
        } else {
            vec![first, vk::ShaderStageFlags::FRAGMENT]
        };
        for stage in stage_list {
            let words = if stage == self.stage {
                &s.spirv[..]
            } else {
                other
            };
            let m = unsafe {
                self.device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
            }
            .map_err(|e| e.to_string())?;
            owned.modules.push(m);
            let st = vk::PipelineShaderStageCreateInfo::default()
                .stage(stage)
                .module(m)
                .name(c"main");
            stages.push(st);
        }
        if let Some(size) = pin {
            req.required_subgroup_size = size;
            let ix = usize::from(s.stage == HwStage::Ps);
            stages[ix] = stages[ix].push_next(&mut req);
        }
        if self.mode == DrawMode::Paired && s.stage != HwStage::Ps {
            let want_ps = self.pixel_pin.unwrap_or(wave);
            let ps_plan = self
                .caps
                .resolve_stage(vk::ShaderStageFlags::FRAGMENT, Some(want_ps), None, false);
            if let Some(req_ps) = self.pixel_pin
                && ps_plan.required_subgroup_size != Some(req_ps)
            {
                return Err(format!("cannot pin {req_ps} for the paired pixel stage"));
            }
            if let Some(size) = ps_plan.required_subgroup_size {
                pixel_req.required_subgroup_size = size;
                stages[1] = stages[1].push_next(&mut pixel_req);
            }
        }
        let viewports = [vk::Viewport {
            width: SIDE as f32,
            height: SIDE as f32,
            max_depth: 1.,
            ..Default::default()
        }];
        let scissors = [area()];
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&viewports)
            .scissors(&scissors);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .rasterizer_discard_enable(false)
            .depth_clamp_enable(self.mode != DrawMode::SingleWithCompanion)
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.);
        let samples = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(self.depth)
            .depth_write_enable(self.depth)
            .depth_compare_op(if self.mode == DrawMode::DepthOnly {
                vk::CompareOp::LESS
            } else {
                vk::CompareOp::ALWAYS
            });
        let attachments = self
            .writes
            .iter()
            .map(|&mask| vk::PipelineColorBlendAttachmentState::default().color_write_mask(mask))
            .collect::<Vec<_>>();
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&self.colors);
        if self.depth {
            rendering = rendering.depth_attachment_format(vk::Format::D32_SFLOAT)
        }
        let vb_stride = (self.vs_inputs.len() as u32) * 16;
        let vb_bindings = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: vb_stride,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let vb_attrs: Vec<vk::VertexInputAttributeDescription> = self
            .vs_inputs
            .iter()
            .enumerate()
            .map(|(i, &(loc, scalar))| {
                let format = match scalar {
                    VsInputScalar::Float32 | VsInputScalar::Float16 => {
                        vk::Format::R32G32B32A32_SFLOAT
                    }
                    VsInputScalar::Uint32 | VsInputScalar::Uint16 => {
                        vk::Format::R32G32B32A32_UINT
                    }
                    VsInputScalar::Sint32 | VsInputScalar::Sint16 => {
                        vk::Format::R32G32B32A32_SINT
                    }
                };
                vk::VertexInputAttributeDescription {
                    location: loc,
                    binding: 0,
                    format,
                    offset: (i as u32) * 16,
                }
            })
            .collect();
        let mut vertex = vk::PipelineVertexInputStateCreateInfo::default();
        if !vb_attrs.is_empty() {
            vertex = vertex
                .vertex_binding_descriptions(&vb_bindings)
                .vertex_attribute_descriptions(&vb_attrs);
        }
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .layout(owned.pipeline_layout.unwrap())
            .push_next(&mut rendering);
        if !mesh {
            info = info
                .vertex_input_state(&vertex)
                .input_assembly_state(&assembly)
        }
        owned.pipeline = Some(
            unsafe {
                self.device
                    .create_graphics_pipelines(self.pipeline_cache_for_create(), &[info], None)
            }
            .map_err(|(_, e)| format!("graphics pipeline: {e}"))?[0],
        );
        Ok(pin)
    }
    fn record(
        &self,
        job: &CorpusJob<'_>,
        s: &SpirvShader,
        other: &[u32],
        wave: u32,
        owned: &mut Resources,
    ) -> Result<Vec<Option<usize>>, String> {
        let d = &self.device;
        let layouts = self.layouts(job, owned)?;
        let pin = self.pipeline(s, other, wave, owned)?;
        if self.verbose {
            eprintln!("{} {:?} host={wave} pin={pin:?}", self.id.name, s.stage);
        }
        if let Some(form) = &job.records {
            let side = if s.stage == HwStage::Ps { Side::Pixel } else { Side::First };
            check_reads("the stage", &s.spirv, Some(side), form).map_err(|e| e.to_string())?;
            // Beside one stage alone stands a generated one, which reads no push data.
            let beside = (side == Side::First && form.plans.pixel.is_some()).then_some(Side::Pixel);
            if !other.is_empty() {
                check_reads("the stage beside it", other, beside, form).map_err(|e| e.to_string())?;
            }
        }
        for (i, bytes) in job.buffers.iter().enumerate() {
            let behind = if job.records.as_ref().is_some_and(|form| form.open_ended.contains(&i)) { OPEN_END_BYTES } else { 0 };
            let b = self
                .buffer_with(
                    (bytes.len() as u64 + behind).max(256).next_multiple_of(256),
                    ARENA_USAGE,
                )
                .map_err(|e| e.to_string())?;
            unsafe {
                std::ptr::write_bytes(b.ptr, 0, b.bytes as usize);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.ptr, bytes.len());
            }
            owned.buffers.push(b);
        }
        let split_rmw = self.mode == DrawMode::Paired
            && s.stage == HwStage::Vs
            && spirv_has_storage_image_rmw(other, &job.set0)
            && !spirv_reads_primitive_id(other);
        let split_ib = if split_rmw {
            let (indices, ranges) = split_triangle_indices(VERTICES / 3);
            let byte_len = (indices.len() * std::mem::size_of::<u32>()) as u64;
            let b = self
                .buffer_with(
                    byte_len.max(256).next_multiple_of(256),
                    vk::BufferUsageFlags::INDEX_BUFFER,
                )
                .map_err(|e| e.to_string())?;
            unsafe {
                std::ptr::write_bytes(b.ptr, 0, b.bytes as usize);
                std::ptr::copy_nonoverlapping(
                    indices.as_ptr().cast::<u8>(),
                    b.ptr,
                    byte_len as usize,
                );
            }
            let idx = owned.buffers.len();
            owned.buffers.push(b);
            Some((idx, ranges))
        } else {
            None
        };
        let vb_index = if s.stage == HwStage::Vs && !self.vs_inputs.is_empty() {
            let vb_bytes = synth_vertex_buffer(self.seed, &self.vs_inputs);
            let b = self
                .buffer_with(
                    (vb_bytes.len() as u64).max(256).next_multiple_of(256),
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                )
                .map_err(|e| e.to_string())?;
            unsafe {
                std::ptr::write_bytes(b.ptr, 0, b.bytes as usize);
                std::ptr::copy_nonoverlapping(vb_bytes.as_ptr(), b.ptr, vb_bytes.len());
            }
            let idx = owned.buffers.len();
            owned.buffers.push(b);
            Some(idx)
        } else {
            None
        };
        for p in job.ptrs.iter().filter(|_| job.records.is_none()) {
            let va = owned.buffers[p.target].va + p.offset;
            let dst = &owned.buffers[p.buf];
            if p.at + 12 > dst.bytes as usize {
                return Err(format!(
                    "pointer patch at {} past buffer {} ({} bytes)",
                    p.at, p.buf, dst.bytes
                ));
            }
            unsafe {
                dst.ptr.add(p.at).cast::<u64>().write_unaligned(va);
                if let Some(size) = p.size {
                    dst.ptr.add(p.at + 8).cast::<u32>().write_unaligned(size);
                }
            }
        }
        let mut push = job.push;
        for &(at, target, offset) in &job.push_ptrs {
            push[at..at + 8].copy_from_slice(&(owned.buffers[target].va + offset).to_le_bytes());
        }
        let laid = match &job.records {
            None => None,
            Some(form) => {
                let buffers: Vec<(u64, u64)> = owned.buffers.iter().zip(&job.buffers).map(|(b, bytes)| (b.va, bytes.len() as u64)).collect();
                let host = self.buffer_with(2 * HOST_BYTES, ARENA_USAGE).map_err(|e| e.to_string())?;
                unsafe { std::ptr::write_bytes(host.ptr, 0, host.bytes as usize) };
                let (sink, faults) = (host.va, host.va + HOST_BYTES);
                owned.buffers.push(host);
                let mut ground = self.ground.lock().unwrap_or_else(|e| e.into_inner());
                Some(ground.as_mut().map_err(|why| why.clone())?.lay(form, &buffers, sink, (faults, HOST_BYTES as u32))?)
            }
        };
        let mut uploads = Vec::new();
        let mut readbacks = Vec::new();

        for (i, im) in job.images.iter().enumerate() {
            let img = self.corpus_image(im, i >= self.target)?;
            owned.images.push(img);
            let len = im.byte_len();
            if im.texels.len() as u64 != len {
                return Err(format!(
                    "image texels: {} bytes, want {len}",
                    im.texels.len()
                ));
            }
            let staging = self
                .buffer_with(len, vk::BufferUsageFlags::TRANSFER_SRC)
                .map_err(|e| e.to_string())?;
            unsafe {
                std::ptr::copy_nonoverlapping(im.texels.as_ptr(), staging.ptr, im.texels.len())
            };
            uploads.push(owned.buffers.len());
            owned.buffers.push(staging);
            if im.storage {
                let rb = self
                    .buffer_with(len, vk::BufferUsageFlags::TRANSFER_DST)
                    .map_err(|e| e.to_string())?;
                readbacks.push(Some(owned.buffers.len()));
                owned.buffers.push(rb);
            } else {
                readbacks.push(None);
            }
        }
        let sets = self.corpus_sets(job, layouts, owned)?;
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| format!("command buffer: {e:?}"))?[0];
        owned.cmd = Some(cmd);
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| format!("fence: {e:?}"))?;
        owned.fence = Some(fence);
        let barrier_images = |old: vk::ImageLayout,
                              new: vk::ImageLayout,
                              src: (vk::PipelineStageFlags2, vk::AccessFlags2),
                              dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
                              only_storage: bool| {
            job.images
                .iter()
                .zip(&owned.images)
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
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(aspect_of(im.format))
                                .level_count(im.mips)
                                .layer_count(im.layers),
                        )
                })
                .collect::<Vec<_>>()
        };
        let transfer = (
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
        );

        let has_tlas = job
            .set0
            .iter()
            .any(|b| b.ty == vk::DescriptorType::ACCELERATION_STRUCTURE_KHR);
        let mut gfx_access = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        if has_tlas {
            gfx_access |= vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR;
        }
        let graphics = (vk::PipelineStageFlags2::ALL_GRAPHICS, gfx_access);
        let attachments = owned.images[self.target..]
            .iter()
            .map(|im| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(im.view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)
            })
            .collect::<Vec<_>>();
        let mut rendering = vk::RenderingInfo::default()
            .render_area(area())
            .layer_count(1)
            .color_attachments(&attachments[..self.colors.len()]);
        if self.depth {
            rendering = rendering.depth_attachment(attachments.last().unwrap())
        }
        unsafe {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .map_err(|e| format!("begin: {e:?}"))?;
            let to_dst = barrier_images(
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
                transfer,
                false,
            );
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
            );
            for ((im, img), &staging) in job.images.iter().zip(&owned.images).zip(&uploads) {
                d.cmd_copy_buffer_to_image(
                    cmd,
                    owned.buffers[staging].buffer,
                    img.img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &regions(im),
                );
            }
            let to_general = barrier_images(
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::GENERAL,
                transfer,
                graphics,
                false,
            );
            let mut host_dst = vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE;
            if vb_index.is_some() {
                host_dst |= vk::AccessFlags2::VERTEX_ATTRIBUTE_READ;
            }
            if split_ib.is_some() {
                host_dst |= vk::AccessFlags2::INDEX_READ;
            }
            if has_tlas {
                host_dst |= vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR;
            }
            let host_to_graphics = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::HOST)
                .src_access_mask(vk::AccessFlags2::HOST_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)
                .dst_access_mask(host_dst)];
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default()
                    .memory_barriers(&host_to_graphics)
                    .image_memory_barriers(&to_general),
            );
            d.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                owned.pipeline.expect("pipeline"),
            );
            let layout = owned.pipeline_layout.expect("pipeline layout");
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 0, &sets, &[]);
            match &laid {
                Some(laid) => laid.push(d, cmd, layout),
                None => d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::ALL, 0, &push),
            }
            if let Some(vb_idx) = vb_index {
                d.cmd_bind_vertex_buffers(cmd, 0, &[owned.buffers[vb_idx].buffer], &[0]);
            }

            if let Some((ib_idx, ranges)) = split_ib {
                d.cmd_bind_index_buffer(
                    cmd,
                    owned.buffers[ib_idx].buffer,
                    0,
                    vk::IndexType::UINT32,
                );
                let rmw_stages = vk::PipelineStageFlags2::VERTEX_SHADER
                    | vk::PipelineStageFlags2::FRAGMENT_SHADER;
                let rmw_mem = [vk::MemoryBarrier2::default()
                    .src_stage_mask(rmw_stages)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_stage_mask(rmw_stages)
                    .dst_access_mask(
                        vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                    )];
                let rmw_imgs: Vec<vk::ImageMemoryBarrier2> = job
                    .images
                    .iter()
                    .zip(&owned.images)
                    .enumerate()
                    .filter(|(_, (im, _))| im.storage)
                    .map(|(i, (im, img))| {
                        let (src_stage, src_access, dst_stage, dst_access) = if i < self.target {
                            (
                                rmw_stages,
                                vk::AccessFlags2::SHADER_WRITE,
                                rmw_stages,
                                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                            )
                        } else if aspect_of(im.format) == vk::ImageAspectFlags::DEPTH {
                            (
                                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                            )
                        } else {
                            (
                                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                                vk::AccessFlags2::COLOR_ATTACHMENT_READ
                                    | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                            )
                        };
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(src_stage)
                            .src_access_mask(src_access)
                            .dst_stage_mask(dst_stage)
                            .dst_access_mask(dst_access)
                            .old_layout(vk::ImageLayout::GENERAL)
                            .new_layout(vk::ImageLayout::GENERAL)
                            .image(img.img)
                            .subresource_range(
                                vk::ImageSubresourceRange::default()
                                    .aspect_mask(aspect_of(im.format))
                                    .level_count(im.mips)
                                    .layer_count(im.layers),
                            )
                    })
                    .collect();
                for (tri, &(first_index, index_count)) in ranges.iter().enumerate() {
                    d.cmd_begin_rendering(cmd, &rendering);
                    d.cmd_draw_indexed(cmd, index_count, 1, first_index, 0, 0);
                    d.cmd_end_rendering(cmd);
                    if tri + 1 < ranges.len() {
                        d.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default()
                                .memory_barriers(&rmw_mem)
                                .image_memory_barriers(&rmw_imgs),
                        );
                    }
                }
            } else {
                d.cmd_begin_rendering(cmd, &rendering);
                if s.stage == HwStage::Ms {
                    let ext = self.ext_mesh_shader.as_ref().ok_or_else(|| {
                        format!("{} lacks VK_EXT_mesh_shader for mesh draw", self.id.name)
                    })?;
                    ext.cmd_draw_mesh_tasks(cmd, 1, 1, 1);
                } else {
                    d.cmd_draw(
                        cmd,
                        if s.stage == HwStage::Vs { VERTICES } else { 3 },
                        1,
                        0,
                        0,
                    )
                }
                d.cmd_end_rendering(cmd);
            }
            let to_src = barrier_images(
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                graphics,
                (
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_READ,
                ),
                true,
            );
            let graphics_to_host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default()
                    .memory_barriers(&graphics_to_host)
                    .image_memory_barriers(&to_src),
            );
            for ((im, img), rb) in job.images.iter().zip(&owned.images).zip(&readbacks) {
                if let Some(rb) = rb {
                    d.cmd_copy_image_to_buffer(
                        cmd,
                        img.img,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        owned.buffers[*rb].buffer,
                        &regions(im),
                    );
                }
            }
            let copy_to_host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&copy_to_host),
            );
            d.end_command_buffer(cmd)
                .map_err(|e| format!("end: {e:?}"))?;
        }

        Ok(readbacks)
    }
}
fn area() -> vk::Rect2D {
    vk::Rect2D {
        offset: Default::default(),
        extent: vk::Extent2D {
            width: SIDE,
            height: SIDE,
        },
    }
}

fn attachment(format: vk::Format) -> JobImage {
    let word = if format == vk::Format::D32_SFLOAT {
        1f32.to_bits()
    } else {
        CLEAR
    };
    let mut im = JobImage {
        format,
        extent: [SIDE, SIDE, 1],
        view_type: vk::ImageViewType::TYPE_2D,
        layers: 1,
        mips: 1,
        storage: true,
        texels: Vec::new(),
    };
    im.texels = word.to_le_bytes().repeat(im.byte_len() as usize / 4);
    im
}

pub struct Batch {
    pub baseline: Vec<Vec<u8>>,
    pub outputs: Vec<Vec<Vec<u8>>>,
}

pub struct PlaytestBatch {
    pub batch: Batch,
    pub loop_cap_hits: usize,
    pub loop_cap_detail: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DrawError {
    PreSubmit(String),
    PostSubmit(String),
    GpuHang(String),
}

impl DrawError {
    pub fn submitted(&self) -> bool {
        matches!(self, Self::PostSubmit(_) | Self::GpuHang(_))
    }

    pub fn is_hang(&self) -> bool {
        matches!(self, Self::GpuHang(_))
    }

    fn at(submitted: bool, detail: impl Into<String>) -> Self {
        if submitted {
            Self::PostSubmit(detail.into())
        } else {
            Self::PreSubmit(detail.into())
        }
    }
}

impl std::fmt::Display for DrawError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PreSubmit(msg) => write!(f, "pre-submit: {msg}"),
            Self::PostSubmit(msg) => write!(f, "post-submit: {msg}"),
            Self::GpuHang(msg) => write!(f, "gpu-hang: {msg}"),
        }
    }
}

fn unique_vs_locations(attrs: &[VsInputAttr]) -> Vec<(u32, VsInputScalar)> {
    let mut out: Vec<(u32, VsInputScalar)> = Vec::new();
    for a in attrs {
        if !out.iter().any(|&(loc, _)| loc == a.location) {
            out.push((a.location, a.scalar));
        }
    }
    out.sort_by_key(|&(loc, _)| loc);
    out
}

fn synth_vertex_buffer(seed: u64, locs: &[(u32, VsInputScalar)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(VERTICES as usize * locs.len() * 16);
    let mix = |k: u64| -> u64 {
        let mut z = seed
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ k.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    const TRI_POS: [[f32; 4]; 3] = [
        [-1.0, -1.0, 0.5, 1.0],
        [3.0, -1.0, 0.5, 1.0],
        [-1.0, 3.0, 0.5, 1.0],
    ];
    for v in 0..VERTICES {
        for (slot_idx, &(loc, scalar)) in locs.iter().enumerate() {
            let key = (u64::from(v) << 16) | (u64::from(loc) << 4) | slot_idx as u64;
            match scalar {
                VsInputScalar::Float32 | VsInputScalar::Float16 => {
                    let vals = if slot_idx == 0 && v < 3 {
                        let base = TRI_POS[v as usize];
                        let jitter = ((mix(key) & 0xff) as f32 / 255.0 - 0.5) * 0.25;
                        [base[0] + jitter, base[1] - jitter, base[2], base[3]]
                    } else {
                        let mut arr = [0.0f32; 4];
                        for (c, dst) in arr.iter_mut().enumerate() {
                            let r = mix(key ^ (c as u64 * 0x517c_c1b7));
                            *dst = if c == 3 {
                                1.0
                            } else {
                                ((r & 0x3ff) as f32 / 512.0) - 1.0
                            };
                        }
                        arr
                    };
                    for f in vals {
                        out.extend_from_slice(&f.to_le_bytes());
                    }
                }
                VsInputScalar::Uint32 | VsInputScalar::Uint16 => {
                    for c in 0..4u64 {
                        let val = ((mix(key ^ (c * 0x517c_c1b7)) >> 8) as u32) % 16;
                        out.extend_from_slice(&val.to_le_bytes());
                    }
                }
                VsInputScalar::Sint32 | VsInputScalar::Sint16 => {
                    for c in 0..4u64 {
                        let val = (((mix(key ^ (c * 0x517c_c1b7)) >> 8) as u32) % 16) as i32 - 8;
                        out.extend_from_slice(&val.to_le_bytes());
                    }
                }
            }
        }
    }
    out
}

pub fn run(
    gpu: &Gpu,
    s: &SpirvShader,
    other: &[u32],
    wave: u32,
    fixture: &crate::fixture::Fixture,
    capture_baseline: &[u8],
    repeats: usize,
) -> Result<Batch, DrawError> {
    run_draw_inner(
        gpu,
        s,
        other,
        None,
        DrawMode::SingleWithCompanion,
        wave,
        fixture,
        capture_baseline,
        repeats,
        true,
    )
    .map(|pb| pb.batch)
}

/// A real draw of a translated mesh (or vertex) stage `first` and the translated pixel stage `pixel`, `linked_pixel` being the pixel module with its inputs linked to `first`'s outputs (`link_stage_io`), into the pixel stage's own color targets.
pub fn run_pair(
    gpu: &Gpu,
    first: &SpirvShader,
    pixel: &SpirvShader,
    linked_pixel: &[u32],
    wave: u32,
    fixture: &crate::fixture::Fixture,
    capture_baseline: &[u8],
    repeats: usize,
) -> Result<Batch, DrawError> {
    check_pair_stages(first, pixel)?;
    run_draw_inner(
        gpu,
        first,
        linked_pixel,
        Some(pixel),
        DrawMode::Paired,
        wave,
        fixture,
        capture_baseline,
        repeats,
        true,
    )
    .map(|pb| pb.batch)
}

#[allow(clippy::too_many_arguments)]
pub fn run_playtest_pair(
    gpu: &Gpu,
    first: &SpirvShader,
    pixel: &SpirvShader,
    linked_pixel: &[u32],
    wave: u32,
    fixture: &crate::fixture::Fixture,
    capture_baseline: &[u8],
    repeats: usize,
) -> Result<PlaytestBatch, DrawError> {
    check_pair_stages(first, pixel)?;
    run_draw_inner(
        gpu,
        first,
        linked_pixel,
        Some(pixel),
        DrawMode::Paired,
        wave,
        fixture,
        capture_baseline,
        repeats,
        false,
    )
}

#[allow(dead_code)]
pub fn run_depth_only(
    gpu: &Gpu,
    first: &SpirvShader,
    wave: u32,
    fixture: &crate::fixture::Fixture,
    capture_baseline: &[u8],
    repeats: usize,
) -> Result<Batch, DrawError> {
    check_depth_only_stage(first)?;
    run_draw_inner(
        gpu,
        first,
        &[],
        None,
        DrawMode::DepthOnly,
        wave,
        fixture,
        capture_baseline,
        repeats,
        true,
    )
    .map(|pb| pb.batch)
}

pub fn run_playtest_depth_only(
    gpu: &Gpu,
    first: &SpirvShader,
    wave: u32,
    fixture: &crate::fixture::Fixture,
    capture_baseline: &[u8],
    repeats: usize,
) -> Result<PlaytestBatch, DrawError> {
    check_depth_only_stage(first)?;
    run_draw_inner(
        gpu,
        first,
        &[],
        None,
        DrawMode::DepthOnly,
        wave,
        fixture,
        capture_baseline,
        repeats,
        false,
    )
}

fn check_pair_stages(first: &SpirvShader, pixel: &SpirvShader) -> Result<(), DrawError> {
    if pixel.stage != HwStage::Ps || first.stage == HwStage::Ps {
        return Err(DrawError::PreSubmit(format!(
            "not a first stage and a pixel stage: {:?} + {:?}",
            first.stage, pixel.stage
        )));
    }
    Ok(())
}

fn check_depth_only_stage(first: &SpirvShader) -> Result<(), DrawError> {
    if !matches!(first.stage, HwStage::Ms | HwStage::Vs) {
        return Err(DrawError::PreSubmit(format!(
            "depth-only draw requires Ms or Vs, got {:?}",
            first.stage
        )));
    }
    Ok(())
}

/// Compiles exactly the layouts and pipeline `run_pair` would build into `gpu`'s shared pipeline cache, then destroys them; it never touches the queue or command pool, so it may run on any thread.
#[allow(clippy::too_many_arguments)]
pub fn prewarm_pair(
    gpu: &Gpu,
    first: &SpirvShader,
    pixel: &SpirvShader,
    linked_pixel: &[u32],
    wave: u32,
    fixture: &crate::fixture::Fixture,
    capture_baseline: &[u8],
) -> Result<(), DrawError> {
    check_pair_stages(first, pixel)?;
    let planned = plan_draw(
        gpu,
        first,
        Some(pixel),
        DrawMode::Paired,
        fixture,
        capture_baseline,
        false,
    )?;
    let mut scope = Scope {
        gpu,
        owned: Resources::default(),
        in_flight: false,
    };
    planned
        .draw
        .layouts(&planned.job, &mut scope.owned)
        .and_then(|_| {
            planned
                .draw
                .pipeline(first, linked_pixel, wave, &mut scope.owned)
        })
        .map(drop)
        .map_err(DrawError::PreSubmit)
}

pub fn prewarm_depth_only(
    gpu: &Gpu,
    first: &SpirvShader,
    wave: u32,
    fixture: &crate::fixture::Fixture,
    capture_baseline: &[u8],
) -> Result<(), DrawError> {
    check_depth_only_stage(first)?;
    let planned = plan_draw(
        gpu,
        first,
        None,
        DrawMode::DepthOnly,
        fixture,
        capture_baseline,
        false,
    )?;
    let mut scope = Scope {
        gpu,
        owned: Resources::default(),
        in_flight: false,
    };
    planned
        .draw
        .layouts(&planned.job, &mut scope.owned)
        .and_then(|_| planned.draw.pipeline(first, &[], wave, &mut scope.owned))
        .map(drop)
        .map_err(DrawError::PreSubmit)
}

/// Everything a draw decides before it creates a Vulkan object: the job, the draw state and the buffers it reads back.
struct Planned<'a> {
    job: CorpusJob<'a>,
    draw: Draw<'a>,
    buffers: Vec<usize>,
}

fn plan_draw<'a>(
    gpu: &'a Gpu<'a>,
    s: &'a SpirvShader,
    pixel: Option<&'a SpirvShader>,
    mode: DrawMode,
    fixture: &crate::fixture::Fixture,
    capture_baseline: &[u8],
    verbose: bool,
) -> Result<Planned<'a>, DrawError> {
    let k_high = gpu.gpu_info().k_high();
    let mut job = match pixel {
        Some(ps) => fixture.pair_job(s, ps, k_high),
        None => fixture.job_on(s, k_high),
    };
    let shading = pixel.unwrap_or(s);
    let target = job.images.len();
    let mut buffers = fixture.output_buffers();
    let mut colors = Vec::new();
    let mut writes = Vec::new();
    let mut depth = false;
    let mut capture = None;
    let stage = match s.stage {
        HwStage::Ms => vk::ShaderStageFlags::MESH_EXT,
        HwStage::Vs => vk::ShaderStageFlags::VERTEX,
        HwStage::Ps => vk::ShaderStageFlags::FRAGMENT,
        _ => return Err(DrawError::PreSubmit("non-graphics stage".into())),
    };
    if mode == DrawMode::DepthOnly {
        depth = true;
    } else if shading.stage == HwStage::Ps {
        for x in &shading.output_semantics {
            if matches!(x.kind, 17..=19) {
                depth = true;
            }
            if x.kind != 16 {
                continue;
            }
            let loc = x.location as usize;
            if loc >= 8 {
                return Err(DrawError::PreSubmit(
                    "color attachment index exceeds 7".into(),
                ));
            }
            let format = match x.comp {
                9 => vk::Format::R32G32B32A32_SFLOAT,
                4 => vk::Format::R32G32B32A32_SINT,
                _ => vk::Format::R32G32B32A32_UINT,
            };
            if loc >= colors.len() {
                colors.resize(loc + 1, vk::Format::R32G32B32A32_SFLOAT);
                writes.resize(loc + 1, vk::ColorComponentFlags::empty());
            }
            if !writes[loc].is_empty() && colors[loc] != format {
                return Err(DrawError::PreSubmit("mixed color attachment types".into()));
            }
            colors[loc] = format;
            writes[loc] |= vk::ColorComponentFlags::from_raw(((1 << x.cols) - 1) << x.component);
        }
    } else {
        colors.push(vk::Format::R32G32B32A32_UINT);
        writes.push(vk::ColorComponentFlags::RGBA);
    }
    if !capture_baseline.is_empty() {
        capture = Some(job.buffers.len());
        if s.stage != HwStage::Ps {
            buffers.insert(0, job.buffers.len());
        }
        job.buffers.push(capture_baseline.to_vec());
    }
    job.images.extend(colors.iter().copied().map(attachment));
    if depth {
        job.images.push(attachment(vk::Format::D32_SFLOAT))
    }
    let vs_inputs = if s.stage == HwStage::Vs {
        let reflected =
            crate::capture::reflect_vs_inputs(&s.spirv).map_err(DrawError::PreSubmit)?;
        unique_vs_locations(&reflected)
    } else {
        Vec::new()
    };
    let draw = Draw {
        gpu,
        stage,
        visible: if mode == DrawMode::Paired {
            stage | vk::ShaderStageFlags::FRAGMENT
        } else {
            stage
        },
        sampler_set: if s.stage == HwStage::Ps { 2 } else { 1 },
        pixel_samplers: pixel
            .map(|ps| fixture.samplers_of(ps.stage))
            .unwrap_or_default(),
        pixel_pin: pixel.and_then(|ps| ps.required_subgroup_size),
        mode,
        sampler_heap_mode: fixture.sampler_heap_mode(),
        vs_inputs,
        seed: fixture.seed(),
        verbose,
        capture,
        target,
        colors,
        writes,
        depth,
    };
    Ok(Planned { job, draw, buffers })
}

#[allow(clippy::too_many_arguments)]
fn run_draw_inner(
    gpu: &Gpu,
    s: &SpirvShader,
    other: &[u32],
    pixel: Option<&SpirvShader>,
    mode: DrawMode,
    wave: u32,
    fixture: &crate::fixture::Fixture,
    capture_baseline: &[u8],
    repeats: usize,
    verbose: bool,
) -> Result<PlaytestBatch, DrawError> {
    if gpu.is_poisoned() {
        return Err(DrawError::GpuHang(format!(
            "{} device already poisoned",
            gpu.id.name
        )));
    }
    let Planned { job, draw, buffers } =
        plan_draw(gpu, s, pixel, mode, fixture, capture_baseline, verbose)?;
    let capture = draw.capture;
    let mut scope = Scope {
        gpu,
        owned: Resources::default(),
        in_flight: false,
    };
    let reads = draw.record(&job, s, other, wave, &mut scope.owned).map_err(|e| {
        if gpu.is_poisoned() {
            DrawError::GpuHang(e)
        } else {
            DrawError::PreSubmit(e)
        }
    })?;
    let owned = &scope.owned;
    let mut sources = buffers
        .iter()
        .map(|&i| (i, &job.buffers[i]))
        .collect::<Vec<_>>();
    for (i, im) in job.images.iter().enumerate().filter(|(_, im)| im.storage) {
        sources.push((
            reads[i].ok_or_else(|| DrawError::PreSubmit("missing image copy".into()))?,
            &im.texels,
        ));
    }
    if s.stage == HwStage::Ps
        && let Some(i) = capture
    {
        sources.push((i, &job.buffers[i]));
    }
    let baseline = sources
        .iter()
        .map(|(_, b)| (*b).clone())
        .collect::<Vec<_>>();
    let loop_report_idx = fixture.loop_report_buffer();
    let mut loop_hits = std::collections::BTreeSet::new();
    let mut outputs = Vec::new();
    let commands = [owned.cmd.unwrap()];
    let submit = [vk::SubmitInfo::default().command_buffers(&commands)];
    let fence = owned.fence.unwrap();
    let mut submitted = false;
    unsafe {
        for _ in 0..repeats {
            for &(i, src) in &sources {
                std::ptr::copy_nonoverlapping(src.as_ptr(), owned.buffers[i].ptr, src.len());
            }
            if let Some(lr_idx) = loop_report_idx {
                let len = job.buffers[lr_idx].len();
                std::ptr::write_bytes(owned.buffers[lr_idx].ptr, 0, len);
            }
            gpu.device.reset_fences(&[fence]).map_err(|e| {
                if e == vk::Result::ERROR_DEVICE_LOST {
                    gpu.mark_poisoned();
                    DrawError::GpuHang(format!("reset fence: {e}"))
                } else {
                    DrawError::at(submitted, format!("reset fence: {e}"))
                }
            })?;
            gpu.device
                .queue_submit(gpu.queue, &submit, fence)
                .map_err(|e| {
                    if e == vk::Result::ERROR_DEVICE_LOST {
                        gpu.mark_poisoned();
                        DrawError::GpuHang(format!("queue submit: {e}"))
                    } else {
                        DrawError::at(submitted, format!("queue submit: {e}"))
                    }
                })?;
            submitted = true;
            scope.in_flight = true;
            gpu.device
                .wait_for_fences(&[fence], true, gpu::FENCE_TIMEOUT_NS)
                .map_err(|e| {
                    if matches!(e, vk::Result::TIMEOUT | vk::Result::ERROR_DEVICE_LOST) {
                        gpu.mark_poisoned();
                        DrawError::GpuHang(format!("wait: {e}"))
                    } else {
                        DrawError::PostSubmit(format!("wait: {e}"))
                    }
                })?;
            scope.in_flight = false;
            if let Some(index) = fixture.fault_buffer() {
                let bytes = &job.buffers[index];
                let observed = std::slice::from_raw_parts(owned.buffers[index].ptr, bytes.len());
                if observed != bytes {
                    return Err(DrawError::PostSubmit("shader fault counter changed".into()));
                }
            }
            if let Some(lr_idx) = loop_report_idx {
                let len = job.buffers[lr_idx].len();
                let bytes = std::slice::from_raw_parts(owned.buffers[lr_idx].ptr, len);
                for chunk in bytes.chunks_exact(16) {
                    let d = [
                        u32::from_le_bytes(chunk[0..4].try_into().unwrap()),
                        u32::from_le_bytes(chunk[4..8].try_into().unwrap()),
                        u32::from_le_bytes(chunk[8..12].try_into().unwrap()),
                        u32::from_le_bytes(chunk[12..16].try_into().unwrap()),
                    ];
                    if d != [0; 4]
                        && let Some((hash, reason, offset)) =
                            vesuvite_shader::emit::loop_report_read_with_reason(d)
                    {
                        loop_hits.insert(format!("{hash:016x}@{offset:#x} {reason:?}"));
                    }
                }
            }
            outputs.push(
                sources
                    .iter()
                    .map(|&(i, b)| {
                        std::slice::from_raw_parts(owned.buffers[i].ptr, b.len()).to_vec()
                    })
                    .collect(),
            );
        }
    }
    let loop_cap_detail: Vec<String> = loop_hits.into_iter().collect();
    let loop_cap_hits = loop_cap_detail.len();
    Ok(PlaytestBatch {
        batch: Batch { baseline, outputs },
        loop_cap_hits,
        loop_cap_detail,
    })
}

/// Runs a synthetic paired VS+PS `CorpusJob` through `Draw::record` (exercising the exact split-draw,
/// index-buffer, and inter-pass barrier paths) and returns the readback bytes of every storage image
/// (first the job's own storage images, then color/depth attachments).
pub(crate) fn run_paired_job(
    gpu: &Gpu,
    vs: &SpirvShader,
    ps: &SpirvShader,
    mut job: CorpusJob<'_>,
    colors: Vec<vk::Format>,
    depth: bool,
) -> Result<Vec<Vec<u8>>, DrawError> {
    let target = job.images.len();
    let writes = vec![vk::ColorComponentFlags::RGBA; colors.len()];
    job.images.extend(colors.iter().copied().map(attachment));
    if depth {
        job.images.push(attachment(vk::Format::D32_SFLOAT));
    }
    let draw = Draw {
        gpu,
        stage: vk::ShaderStageFlags::VERTEX,
        visible: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
        sampler_set: 1,
        pixel_samplers: Vec::new(),
        pixel_pin: None,
        mode: DrawMode::Paired,
        sampler_heap_mode: SamplerHeapMode::default(),
        vs_inputs: Vec::new(),
        seed: 1,
        verbose: false,
        capture: None,
        target,
        colors,
        writes,
        depth,
    };
    let mut scope = Scope {
        gpu,
        owned: Resources::default(),
        in_flight: false,
    };
    let reads = draw
        .record(&job, vs, &ps.spirv, gpu.caps.min_subgroup_size.max(32), &mut scope.owned)
        .map_err(DrawError::PreSubmit)?;
    let owned = &scope.owned;
    let commands = [owned.cmd.unwrap()];
    let submit = [vk::SubmitInfo::default().command_buffers(&commands)];
    let fence = owned.fence.unwrap();
    unsafe {
        gpu.device
            .reset_fences(&[fence])
            .map_err(|e| DrawError::PreSubmit(format!("reset fence: {e}")))?;
        gpu.device
            .queue_submit(gpu.queue, &submit, fence)
            .map_err(|e| DrawError::PreSubmit(format!("queue submit: {e}")))?;
        scope.in_flight = true;
        gpu.device
            .wait_for_fences(&[fence], true, gpu::FENCE_TIMEOUT_NS)
            .map_err(|e| DrawError::PostSubmit(format!("wait: {e}")))?;
        scope.in_flight = false;
        Ok(job
            .images
            .iter()
            .zip(&reads)
            .filter_map(|(im, rb)| {
                let rb = (*rb)?;
                Some(std::slice::from_raw_parts(owned.buffers[rb].ptr, im.texels.len()).to_vec())
            })
            .collect())
    }
}

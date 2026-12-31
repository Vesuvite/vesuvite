use ash::vk;
use vesuvite_gpu_abi::{
    BIND_SAMPLED_IMAGE, BIND_STORAGE_IMAGE, BIND_STORAGE_TEXEL, BIND_UNIFORM_TEXEL, BackendError,
    BufferId, ImageId,
};

use super::{DescriptorManager, VkDevice};
use super::writes::DescFault;
use crate::resource::TexelRangeFault;

#[derive(Clone, Copy, Debug)]
pub(super) enum Set0Src {
    Image {
        view: vk::ImageView,
        image_id: Option<ImageId>,
    },
    Sampler(vk::Sampler),
    Buffer {
        buffer: vk::Buffer,
        offset: u64,
        range: u64,
        avail: u64,
        addr: u64,
    },
    Texel {
        view: vk::BufferView,
        /// The buffer that `view` was made of, and the byte in it; `None` where there is no view yet.
        of: Option<(vk::Buffer, u64)>,
        addr: u64,
        range: u64,
        format: vk::Format,
    },
    Accel {
        handle: vk::AccelerationStructureKHR,
        addr: u64,
    },
}

impl Set0Src {
    pub(super) fn null_accel() -> Self {
        Set0Src::Accel {
            handle: vk::AccelerationStructureKHR::null(),
            addr: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Set0Write {
    pub binding: u32,
    pub elem: u32,
    pub src: Set0Src,
}

pub(super) const WRITE_CHUNK: usize = 8;

// Raw vk structs for one chunk of writes; the arrays outlive the borrowed WriteDescriptorSets.
pub(super) struct ClassicChunk {
    images: [vk::DescriptorImageInfo; WRITE_CHUNK],
    buffers: [vk::DescriptorBufferInfo; WRITE_CHUNK],
    views: [vk::BufferView; WRITE_CHUNK],
    accels: [vk::AccelerationStructureKHR; WRITE_CHUNK],
    accel_writes: [vk::WriteDescriptorSetAccelerationStructureKHR<'static>; WRITE_CHUNK],
}

impl ClassicChunk {
    pub(super) fn new() -> Self {
        Self {
            images: [vk::DescriptorImageInfo::default(); WRITE_CHUNK],
            buffers: [vk::DescriptorBufferInfo::default(); WRITE_CHUNK],
            views: [vk::BufferView::null(); WRITE_CHUNK],
            accels: [vk::AccelerationStructureKHR::null(); WRITE_CHUNK],
            accel_writes: [vk::WriteDescriptorSetAccelerationStructureKHR::default(); WRITE_CHUNK],
        }
    }

    pub(super) fn build<'a>(
        &'a mut self,
        set: vk::DescriptorSet,
        writes: &[Set0Write],
    ) -> ([vk::WriteDescriptorSet<'a>; WRITE_CHUNK], usize) {
        debug_assert!(writes.len() <= WRITE_CHUNK);
        for (i, w) in writes.iter().enumerate() {
            match w.src {
                Set0Src::Image { view, .. } => {
                    self.images[i] = vk::DescriptorImageInfo::default()
                        .image_view(view)
                        .image_layout(vk::ImageLayout::GENERAL);
                }
                Set0Src::Sampler(sampler) => {
                    self.images[i] = vk::DescriptorImageInfo::default().sampler(sampler);
                }
                Set0Src::Buffer {
                    buffer,
                    offset,
                    range,
                    ..
                } => {
                    self.buffers[i] = vk::DescriptorBufferInfo::default()
                        .buffer(buffer)
                        .offset(offset)
                        .range(range);
                }
                Set0Src::Texel { view, .. } => self.views[i] = view,
                Set0Src::Accel { handle, .. } => self.accels[i] = handle,
            }
        }
        let Self {
            images,
            buffers,
            views,
            accels,
            accel_writes,
        } = self;
        let mut out = [vk::WriteDescriptorSet::default(); WRITE_CHUNK];
        for (i, (w, aw)) in writes.iter().zip(accel_writes.iter_mut()).enumerate() {
            let base = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(w.binding)
                .dst_array_element(w.elem);
            out[i] = match w.src {
                Set0Src::Image { .. } => base
                    .descriptor_type(image_descriptor_type(w.binding))
                    .image_info(std::slice::from_ref(&images[i])),
                Set0Src::Sampler(_) => base
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(std::slice::from_ref(&images[i])),
                Set0Src::Buffer { .. } => base
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&buffers[i])),
                Set0Src::Texel { .. } => base
                    .descriptor_type(texel_descriptor_type(w.binding))
                    .texel_buffer_view(std::slice::from_ref(&views[i])),
                Set0Src::Accel { .. } => {
                    // Raw fields: the 'static array element cannot hold the builder's borrow of `accels`.
                    aw.acceleration_structure_count = 1;
                    aw.p_acceleration_structures = &accels[i];
                    base.descriptor_count(1)
                        .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                        .push_next(aw)
                }
            };
        }
        (out, writes.len())
    }
}

fn image_descriptor_type(binding: u32) -> vk::DescriptorType {
    if binding == BIND_STORAGE_IMAGE {
        vk::DescriptorType::STORAGE_IMAGE
    } else {
        debug_assert_eq!(binding, BIND_SAMPLED_IMAGE);
        vk::DescriptorType::SAMPLED_IMAGE
    }
}

fn texel_descriptor_type(binding: u32) -> vk::DescriptorType {
    if binding == BIND_STORAGE_TEXEL {
        vk::DescriptorType::STORAGE_TEXEL_BUFFER
    } else {
        debug_assert_eq!(binding, BIND_UNIFORM_TEXEL);
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER
    }
}

// Rebuilds the vk::WriteDescriptorSet calls of the pre-IR classic path.
pub(super) fn apply_classic(device: &VkDevice, set: vk::DescriptorSet, writes: &[Set0Write]) {
    for writes in writes.chunks(WRITE_CHUNK) {
        let mut chunk = ClassicChunk::new();
        let (built, len) = chunk.build(set, writes);
        unsafe { device.raw.update_descriptor_sets(&built[..len], &[]) };
    }
}

/// Largest set0 SSBO range: 4 GiB - 32 B, so the shader's `0x3FFF_FFF8` dword sentinel stays OOB and 8-dword loads never wrap a 32-bit byte offset.
pub(crate) const MAX_SET0_SSBO_RANGE: u64 = 0xFFFF_FFE0;

/// Explicit set0 SSBO range (WHOLE_SIZE resolved against `size - offset`, clamped, floored to whole dwords); `None` binds a null descriptor.
pub(super) fn floor_set0_ssbo_range(range: u64, size: u64, offset: u64, max_storage_range: u64) -> Option<u64> {
    let avail = size.saturating_sub(offset);
    let explicit = if range == vk::WHOLE_SIZE { avail } else { range.min(avail) };
    let cap = if max_storage_range == 0 {
        MAX_SET0_SSBO_RANGE
    } else {
        max_storage_range.min(MAX_SET0_SSBO_RANGE)
    };
    let floored = explicit.min(cap) & !3;
    (floored >= 4).then_some(floored)
}

pub(super) fn remap_texel_format(format: vk::Format, has_maintenance5: bool) -> vk::Format {
    if format == vk::Format::A8_UNORM_KHR && !has_maintenance5 {
        vk::Format::R8_UNORM
    } else {
        format
    }
}

/// Why a typed view got no texel descriptor, with what the log line needs to find it.
#[derive(Debug)]
pub(super) struct TexelError {
    pub(super) address: u64,
    pub(super) format: vk::Format,
    pub(super) cause: TexelCause,
}

#[derive(Debug)]
pub(super) enum TexelCause {
    Range(TexelRangeFault),
    View(BackendError),
}

impl TexelError {
    pub(super) fn why(&self) -> DescFault {
        match self.cause {
            TexelCause::Range(TexelRangeFault::Start { .. }) => DescFault::TexelStartRefused,
            TexelCause::Range(TexelRangeFault::NoElement { .. }) | TexelCause::View(_) => DescFault::BufferViewFailed,
        }
    }
}

impl std::fmt::Display for TexelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "address={:#x} format={:?}: ", self.address, self.format)?;
        match &self.cause {
            TexelCause::Range(fault) => fault.fmt(f),
            TexelCause::View(e) => e.fmt(f),
        }
    }
}

/// One set0 SSBO source: `null` when the floored range is under one dword, 0 included.
pub(super) fn ssbo_src(
    buffer: vk::Buffer,
    base_va: u64,
    size: u64,
    offset: u64,
    range: u64,
    max_storage_range: u64,
    null: Set0Src,
) -> Set0Src {
    match floor_set0_ssbo_range(range, size, offset, max_storage_range) {
        Some(range) => Set0Src::Buffer {
            buffer,
            offset,
            range,
            avail: size.saturating_sub(offset),
            addr: base_va.wrapping_add(offset),
        },
        None => null,
    }
}

impl DescriptorManager {
    // `size` bounds the view (logical width where the caller knows it); see [`ssbo_src`].
    pub(super) fn buffer_src(
        &self,
        buffer: vk::Buffer,
        base_va: u64,
        size: u64,
        offset: u64,
        range: u64,
    ) -> Set0Src {
        let max = self.device.max_storage_buffer_range;
        ssbo_src(buffer, base_va, size, offset, range, max, self.null_res.buffer(max))
    }

    // Classic creates the VkBufferView; descbuf carries only address, explicit range and format.
    pub(super) fn texel_src(
        &self,
        id: BufferId,
        base_va: u64,
        vk_size: u64,
        format: vk::Format,
        offset: u64,
        range: u64,
    ) -> Result<Set0Src, TexelError> {
        let format = remap_texel_format(format, self.device.has_maintenance5);
        let addr = base_va.wrapping_add(offset);
        let failed = |cause| TexelError { address: addr, format, cause };
        let at = self
            .device
            .texel_view_range(format, offset, range, vk_size)
            .map_err(|fault| failed(TexelCause::Range(fault)))?;
        let (view, of) = if self.uses_descriptor_buffer() {
            (vk::BufferView::null(), None)
        } else {
            let view = self.resources.get_or_create_buffer_view(id, format, at.offset, at.range).map_err(|e| failed(TexelCause::View(e)))?;
            let entry = self.resources.get_buffer(id).ok_or_else(|| failed(TexelCause::View(BackendError::InvalidHandle("buffer"))))?;
            (view, Some((entry.buffer, at.offset)))
        };
        Ok(Set0Src::Texel { view, of, addr, range: at.range, format })
    }

    // None when no TLAS is registered at the address; the caller owns the typed-null answer and the fault count.
    pub(super) fn accel_src(&self, tlas_gpu_va: u64) -> Option<Set0Src> {
        let (handle, addr) = self.tlas_lookup(tlas_gpu_va)?;
        (handle != vk::AccelerationStructureKHR::null()).then_some(Set0Src::Accel { handle, addr })
    }
}

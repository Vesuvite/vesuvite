//! The pictures and the buffer of one FSR context (FSR-SPEC.md, section 2.2).

use std::collections::HashMap;
use std::sync::Arc;

use ash::vk;
use vesuvite_gpu_abi::{BackendError, BackendResult, BarrierLayout, BufferId, DxgiFormat, ImageId, MemoryKind, MemoryPool, ResourceDesc};

use super::plan::{Bound, Of2, Picture};
use super::views::features;
use crate::device::VkDevice;
use crate::resource::{ResourceStore, dxgi_to_vk_format};
use crate::shaders::fsr3::CONSTANTS_BYTES;

struct Own {
    image: vk::Image,
    levels: u32,
    whole: vk::ImageView,
    /// One view a level, where there is more than one.
    each: Vec<vk::ImageView>,
}

/// Dropping it frees all of it, so whatever may still run on the card holds it.
pub(super) struct Pictures {
    device: Arc<VkDevice>,
    resources: Arc<ResourceStore>,
    images: Vec<ImageId>,
    buffer: Option<BufferId>,
    own: HashMap<Picture, Own>,
    pub(super) constants: vk::Buffer,
    pub(super) bytes: u64,
}

impl Drop for Pictures {
    fn drop(&mut self) {
        // Where the device has ended, its end freed them.
        let Some(_alive) = self.device.try_live_read() else { return };
        self.images.drain(..).for_each(|image| self.resources.destroy_image(image));
        self.buffer.take().into_iter().for_each(|buffer| self.resources.destroy_buffer(buffer));
    }
}

/// Every picture with its format and size, for the largest render size `r` and output size `o`. The SPD picture alone has more than one level: all it can have.
fn wanted(r: [u32; 2], o: [u32; 2]) -> [(Picture, DxgiFormat, [u32; 2]); 21] {
    use DxgiFormat as F;
    use Of2::{One, Two};
    let half = r.map(|side| (side / 2).max(1));
    [
        (Picture::Accumulation(One), F::R8_UNORM, r),
        (Picture::Accumulation(Two), F::R8_UNORM, r),
        (Picture::Luma(One), F::R16_FLOAT, r),
        (Picture::Luma(Two), F::R16_FLOAT, r),
        (Picture::LumaHistory(One), F::R16G16B16A16_FLOAT, r),
        (Picture::LumaHistory(Two), F::R16G16B16A16_FLOAT, r),
        (Picture::Upscaled(One), F::R16G16B16A16_FLOAT, o),
        (Picture::Upscaled(Two), F::R16G16B16A16_FLOAT, o),
        (Picture::NewLocks, F::R8_UNORM, o),
        (Picture::FrameInfo, F::R32G32B32A32_FLOAT, [1, 1]),
        (Picture::FarthestDepthOrLumaInstability, F::R16_FLOAT, r),
        (Picture::ShadingChange, F::R8_UNORM, half),
        (Picture::SpdMips, F::R16G16_FLOAT, half),
        (Picture::FarthestDepthMip1, F::R16_FLOAT, half),
        (Picture::DilatedReactiveMasks, F::R8G8B8A8_UNORM, r),
        (Picture::DilatedMotionVectors, F::R16G16_FLOAT, r),
        (Picture::DilatedDepth, F::R32_FLOAT, r),
        (Picture::ReconstructedPreviousDepth, F::R32_UINT, r),
        (Picture::SpdCounter, F::R32_UINT, [1, 1]),
        // Of the render size: the reactive mask is read texel by texel.
        (Picture::ZeroMask, F::R8_UNORM, r),
        (Picture::ZeroExposure, F::R32G32_FLOAT, [1, 1]),
    ]
}

/// What the passes do with a picture of ours in `format`, as the card must offer it.
fn needs(format: DxgiFormat) -> vk::FormatFeatureFlags {
    use vk::FormatFeatureFlags as Has;
    let all = Has::SAMPLED_IMAGE | Has::STORAGE_IMAGE | Has::TRANSFER_DST;
    match format {
        DxgiFormat::R32_UINT => all | Has::STORAGE_IMAGE_ATOMIC,
        // Only ever read texel by texel.
        DxgiFormat::R32_FLOAT | DxgiFormat::R32G32_FLOAT | DxgiFormat::R32G32B32A32_FLOAT => all,
        _ => all | Has::SAMPLED_IMAGE_FILTER_LINEAR,
    }
}

impl Pictures {
    /// Where a step fails, those before it are freed. The device is held by the caller.
    pub(super) fn new(device: &Arc<VkDevice>, resources: &Arc<ResourceStore>, render: [u32; 2], output: [u32; 2]) -> BackendResult<Self> {
        let limits = unsafe { device.instance.instance.get_physical_device_properties(device.instance.physical_device) }.limits;
        let (longest, most) = (render.into_iter().chain(output).fold(0, u32::max), limits.max_image_dimension2_d);
        if longest > most {
            return Err(BackendError::InvalidArgument(format!("FSR: a side of {longest} is more than this card's {most}")));
        }
        let mut made = Self {
            device: Arc::clone(device),
            resources: Arc::clone(resources),
            images: Vec::new(),
            buffer: None,
            own: HashMap::new(),
            constants: vk::Buffer::null(),
            bytes: 0,
        };
        for (picture, format, size) in wanted(render, output) {
            made.add(picture, format, size)?;
        }
        let buffer = resources.create_buffer(MemoryKind::Card, MemoryPool::Sharpen, CONSTANTS_BYTES, false, false)?;
        made.buffer = Some(buffer);
        let entry = resources.get_buffer(buffer).ok_or(BackendError::InvalidHandle("buffer"))?;
        made.constants = entry.buffer;
        made.bytes += entry.vk_size;
        Ok(made)
    }

    fn add(&mut self, picture: Picture, format: DxgiFormat, [width, height]: [u32; 2]) -> BackendResult<()> {
        const TEXTURE_2D: u32 = 3;
        const UNORDERED_ACCESS: u32 = 0x4;
        let refused = |why: String| Err(BackendError::Unsupported(format!("FSR: this card's {format:?} {why}, which {picture:?} needs")));
        let vk_format = dxgi_to_vk_format(format, false);
        let missing = needs(format) & !features(&self.device, vk_format);
        if !missing.is_empty() {
            return refused(format!("lacks {missing:?}"));
        }
        let levels = if picture == Picture::SpdMips { width.max(height).ilog2() + 1 } else { 1 };
        let desc = ResourceDesc {
            dimension: TEXTURE_2D,
            width: u64::from(width),
            height,
            depth_or_array_size: 1,
            mip_levels: levels as u16,
            format,
            flags: UNORDERED_ACCESS,
            ..ResourceDesc::default()
        };
        let id = self.resources.create_image(MemoryPool::Sharpen, &desc, BarrierLayout::COMMON.0, &[], None)?;
        self.images.push(id);
        let entry = self.resources.get_image(id).ok_or(BackendError::InvalidHandle("image"))?;
        // The two zero pictures are never written: vesuvite's zeroing of new pictures is all they get.
        if !entry.can_clear {
            return refused("cannot be cleared".into());
        }
        let view = |first, count| {
            self.resources.get_or_create_image_view(id, vk::ImageViewType::TYPE_2D, entry.vk_format, vk::ImageAspectFlags::COLOR, first, count, 0, 1, vk::ComponentMapping::default())
        };
        let each = if levels > 1 { (0..levels).map(|level| view(level, 1)).collect::<BackendResult<_>>()? } else { Vec::new() };
        let own = Own { image: entry.image, levels, whole: view(0, levels)?, each };
        self.own.insert(picture, own);
        self.bytes += entry.alloc.map_or(0, |token| token.size);
        Ok(())
    }

    pub(super) fn count(&self) -> usize {
        self.images.len()
    }

    pub(super) fn view(&self, bound: Bound) -> Option<vk::ImageView> {
        let own = self.own.get(&bound.picture)?;
        match bound.mip {
            Some(level) => own.each.get(level as usize).copied(),
            None => Some(own.whole),
        }
    }

    /// The picture and all its levels, to clear it.
    pub(super) fn whole(&self, picture: Picture) -> Option<(vk::Image, vk::ImageSubresourceRange)> {
        let own = self.own.get(&picture)?;
        Some((own.image, vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: own.levels, base_array_layer: 0, layer_count: 1 }))
    }

    /// The images in the order of [`wanted`], and the buffer.
    #[cfg(test)]
    pub(super) fn ids(&self) -> (&[ImageId], BufferId) {
        (&self.images, self.buffer.expect("made"))
    }
}

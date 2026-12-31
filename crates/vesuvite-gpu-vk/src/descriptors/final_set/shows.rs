//! Whether a slot of the plain final set 0 shows the typed buffer or the image its record says, for a check: by what [`super::wrote`] was told, not by what the driver made of it.
//!
//! What a view asks for is worked out here anew from its description, with the small functions the writer (`descriptors/writes.rs`) uses too: a mistake inside one of them is not seen here.

use vesuvite_gpu_abi::FinalImage;

use super::plain::{BUFFER, TYPED, holds};
use super::wrote::Wrote;
use super::*;
use crate::descriptors::helpers::{
    decode_component_mapping, resolve_image_aspect, resolve_srv_format_and_swizzle, resolve_srv_layer_count, resolve_uav_3d_slices, resolve_uav_view_layers, srv_dimension_to_vk,
    storage_view_range, uav_dimension_to_vk,
};
use crate::descriptors::raw::remap_texel_format;
use crate::resource::{VkImageEntry, ViewOn, texel_view_range, vk_format_texel_block_size};

/// What a slot must have been told for a typed view.
#[derive(Clone, Copy, Debug)]
struct TypedWanted {
    at: u64,
    bytes: u64,
    format: vk::Format,
    /// Every array the slot shows something in.
    arrays: SlotMask,
}

/// What the card takes of a typed view.
#[derive(Clone, Copy, Debug)]
struct Limits {
    maintenance5: bool,
    texels: u32,
    storage_align: u64,
    storage_range: u64,
}

/// `None`: a view of a format nobody has, or without one whole texel; no slot shows it.
fn typed_wanted(at: u64, len: u64, format: DxgiFormat, written: bool, card: Limits) -> Option<TypedWanted> {
    let format = remap_texel_format(dxgi_to_vk_format(format, false), card.maintenance5);
    if at == 0 || format == vk::Format::UNDEFINED {
        return None;
    }
    // Where it starts was the writer's to refuse.
    let whole = texel_view_range(0, len, len, 1, vk_format_texel_block_size(format), card.texels).ok()?;
    let (_, beside) = storage_view_range(at.saturating_add(len), at, u32::try_from(len).unwrap_or(u32::MAX), 1, card.storage_align, card.storage_range);
    let mut arrays = if written { TYPED } else { SlotMask::UNIFORM_TEXEL };
    if beside.is_some() {
        arrays |= BUFFER;
    }
    Some(TypedWanted { at, bytes: whole.range, format, arrays })
}

/// `None` if a write of the slot was on its way or came meanwhile, or if nobody named the buffer of its view.
fn typed_matches(shown: &SlotMasks, wrote: &Wrote, slot: u32, wanted: TypedWanted, lives: impl FnOnce(vk::Buffer, u64, u64) -> bool) -> Option<bool> {
    wrote.unchanged(slot, || {
        let (named, format) = wrote.typed(slot);
        if shown.load(slot as usize) != wanted.arrays || format != wanted.format {
            return Some(false);
        }
        (named.buffer != vk::Buffer::null()).then(|| holds(named, wanted.at, wanted.bytes, lives))
    })?
}

/// The view shaders read, and the one they write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ImageWanted {
    sampled: Option<ViewOn>,
    storage: Option<ViewOn>,
}

/// `None`: a view the writer refuses; no slot shows it.
fn image_wanted(entry: &VkImageEntry, view: FinalImage<'_>, maintenance5: bool, sliced_volumes: bool) -> Option<ImageWanted> {
    let counted = |view: ViewOn| ViewOn { format: remap_texel_format(view.format, maintenance5), ..view }.counted(entry.mip_levels, entry.array_layers);
    let raw = |s: vk::ComponentMapping| [s.r, s.g, s.b, s.a].map(vk::ComponentSwizzle::as_raw);
    match view {
        FinalImage::Read(desc) => {
            let kind = srv_dimension_to_vk(desc.dimension)?;
            let depth = entry.aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
            let title = if desc.format == DxgiFormat::UNKNOWN { entry.desc.format } else { desc.format };
            let format = if desc.format == DxgiFormat::UNKNOWN || depth { entry.vk_format } else { dxgi_to_vk_format(desc.format, false) };
            let aspect = resolve_image_aspect(entry.aspect, format, desc.format, desc.plane_slice);
            let first = if kind == vk::ImageViewType::TYPE_3D { 0 } else { desc.first_array_slice };
            let layers = resolve_srv_layer_count(kind, first, desc.array_size, entry.desc.depth_or_array_size.into());
            let levels = if matches!(desc.mip_levels, 0 | u32::MAX) { vk::REMAINING_MIP_LEVELS } else { desc.mip_levels };
            let (format, swizzle) = resolve_srv_format_and_swizzle(format, title, maintenance5, decode_component_mapping(desc.component_mapping, aspect));
            let sampled = ViewOn {
                kind,
                format,
                aspect,
                levels: (desc.most_detailed_mip, levels),
                layers: (first, layers),
                slices: (0, 0),
                swizzle: raw(swizzle),
                usage: vk::ImageUsageFlags::SAMPLED,
            };
            Some(ImageWanted { sampled: Some(counted(sampled)), storage: None })
        }
        FinalImage::Written(desc) => {
            let (kind, first, layers) = resolve_uav_view_layers(uav_dimension_to_vk(desc.dimension)?, desc.first_array_slice, desc.array_size);
            let format = if desc.format == DxgiFormat::UNKNOWN { entry.vk_format } else { dxgi_to_vk_format(desc.format, entry.aspect.contains(vk::ImageAspectFlags::DEPTH)) };
            let depth = (u32::from(entry.desc.depth_or_array_size) >> desc.mip_slice.min(31)).max(1);
            let slices = resolve_uav_3d_slices(kind, desc.first_array_slice, desc.array_size, depth, sliced_volumes).ok()?.unwrap_or((0, 0));
            let storage = counted(ViewOn {
                kind,
                format,
                aspect: resolve_image_aspect(entry.aspect, format, desc.format, desc.plane_slice),
                levels: (desc.mip_slice, 1),
                layers: (first, layers),
                slices,
                swizzle: raw(vk::ComponentMapping::default()),
                usage: vk::ImageUsageFlags::STORAGE,
            });
            // The view beside it for shaders that read has all slices.
            let sampled = entry.usage.contains(vk::ImageUsageFlags::SAMPLED).then_some(ViewOn { slices: (0, 0), usage: vk::ImageUsageFlags::SAMPLED, ..storage });
            Some(ImageWanted { sampled, storage: Some(storage) })
        }
    }
}

/// `on` says what a view shows of `image`, if both live and it is one of its. `None` if a write of the slot was on its way or came meanwhile, or if its writer did not name the image.
fn image_matches(shown: &SlotMasks, wrote: &Wrote, slot: u32, image: ImageId, wanted: Option<ImageWanted>, on: impl Fn(vk::ImageView) -> Option<ViewOn>) -> Option<bool> {
    wrote.unchanged(slot, || {
        let Some(ImageWanted { sampled, storage }) = wanted else { return Some(false) };
        let array = |view: Option<ViewOn>, array| if view.is_some() { array } else { SlotMask::EMPTY };
        if shown.load(slot as usize) != array(sampled, SlotMask::SAMPLED_IMAGE) | array(storage, SlotMask::STORAGE_IMAGE) {
            return Some(false);
        }
        let has = wrote.images(slot);
        let right = [(has.sampled, sampled), (has.storage, storage)].into_iter().all(|(view, wanted)| wanted.is_none() || on(view) == wanted);
        has.image.map(|named| named == image && right)
    })?
}

impl DescriptorManager {
    /// The plain set, for a question about `slot`: else the answer.
    fn plain_asked(&self, slot: u32) -> Result<&PlainSet, Option<bool>> {
        match self.final_set.get() {
            Some(set) if !set.takes(slot) => Err(Some(false)),
            Some(FinalSet { storage: Storage::Plain(set), .. }) => Ok(set),
            _ => Err(None),
        }
    }

    /// [`HostBackend::final_typed_is`](vesuvite_gpu_abi::HostBackend::final_typed_is).
    pub fn final_typed_is(&self, slot: u32, at: u64, len: u64, format: DxgiFormat, written: bool) -> Option<bool> {
        let set = match self.plain_asked(slot) {
            Ok(set) => set,
            Err(said) => return said,
        };
        let card = Limits {
            maintenance5: self.device.has_maintenance5,
            texels: self.device.max_texel_buffer_elements,
            storage_align: self.device.min_storage_buffer_offset_alignment,
            storage_range: self.device.max_storage_buffer_range,
        };
        let Some(wanted) = typed_wanted(at, len, format, written, card) else { return Some(false) };
        typed_matches(&set.shown, &set.wrote, slot, wanted, |buffer, base, end| self.resources.lives_at(buffer, base, end))
    }

    /// [`HostBackend::final_image_is`](vesuvite_gpu_abi::HostBackend::final_image_is).
    pub fn final_image_is(&self, slot: u32, image: ImageId, view: FinalImage<'_>) -> Option<bool> {
        let set = match self.plain_asked(slot) {
            Ok(set) => set,
            Err(said) => return said,
        };
        let wanted = self.resources.get_image(image).and_then(|entry| image_wanted(&entry, view, self.device.has_maintenance5, self.device.has_image_sliced_view_3d));
        image_matches(&set.shown, &set.wrote, slot, image, wanted, |view| self.resources.view_on(image, view))
    }
}

#[cfg(test)]
#[path = "shows_tests.rs"]
mod tests;
#[cfg(test)]
#[path = "shows_card_tests.rs"]
mod card_tests;

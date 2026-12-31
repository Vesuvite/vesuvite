//! What a picture must be before FSR's shaders may see it: the table of view checks in FSR-SPEC.md, section 3.

use ash::vk;
use vesuvite_gpu_abi::{BackendError, BackendResult};

use crate::device::VkDevice;
use crate::resource::{ImageRef, ResourceStore, VkImageEntry};

use super::plan::Picture;

/// What the shaders do with a picture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Use {
    Depth,
    /// Read texel by texel.
    Fetched,
    /// Read texel by texel, in two components.
    Vectors,
    /// Through the linear sampler.
    Sampled,
    /// As a storage picture without a format.
    Written,
}

/// A picture of the title's that a frame uses, held.
pub(super) struct Given {
    pub(super) picture: Picture,
    pub(super) what: &'static str,
    pub(super) image: ImageRef,
    pub(super) used: Use,
    pub(super) least: [u32; 2],
}

/// What the card does with a format.
#[derive(Clone, Copy, Debug)]
pub(super) struct Offers {
    pub(super) format: vk::Format,
    pub(super) features: vk::FormatFeatureFlags,
    pub(super) written_without_format: bool,
}

/// The card's answers, asked for once a format.
#[derive(Default)]
pub(super) struct Formats(pub(super) Vec<Offers>);

impl Formats {
    fn of(&mut self, device: &VkDevice, format: vk::Format) -> Offers {
        if let Some(known) = self.0.iter().find(|o| o.format == format) {
            return *known;
        }
        let offers = Offers { format, features: features(device, format), written_without_format: device.storage_without_format_support(format, false).1 };
        self.0.push(offers);
        offers
    }

    /// The view of level 0, layer 0, in the image's own format, or what is wrong with it.
    pub(super) fn view(&mut self, device: &VkDevice, resources: &ResourceStore, given: &Given) -> BackendResult<vk::ImageView> {
        let &Given { what, ref image, used, least, .. } = given;
        let entry = image.entry();
        if let Some(wrong) = wrong_with(&entry, self.of(device, entry.vk_format), used, least) {
            let (format, width, height) = (entry.vk_format, entry.desc.width, entry.desc.height);
            return Err(BackendError::InvalidArgument(format!("FSR: the {what} ({format:?}, {width}x{height}) {wrong}")));
        }
        let aspect = if used == Use::Depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        resources.held_image_view(image, vk::ImageViewType::TYPE_2D, entry.vk_format, aspect, 0, 1, 0, 1, vk::ComponentMapping::default())
    }
}

pub(super) fn features(device: &VkDevice, format: vk::Format) -> vk::FormatFeatureFlags {
    unsafe { device.instance.instance.get_physical_device_format_properties(device.instance.physical_device, format) }.optimal_tiling_features
}

pub(super) fn wrong_with(entry: &VkImageEntry, offers: Offers, used: Use, least: [u32; 2]) -> Option<String> {
    const TEXTURE_2D: u32 = 3;
    let (desc, has) = (&entry.desc, |feature| offers.features.contains(feature));
    let wrong = if desc.dimension != TEXTURE_2D || desc.sample_desc.count > 1 {
        "is not 2D with one sample"
    } else if (used == Use::Depth) != entry.aspect.contains(vk::ImageAspectFlags::DEPTH) {
        if used == Use::Depth { "has no depth" } else { "is a depth picture" }
    } else if used != Use::Depth && float_components(entry.vk_format).is_none() {
        "is not in a float format"
    } else if used == Use::Vectors && float_components(entry.vk_format) < Some(2) {
        "has less than two components"
    } else if desc.width < u64::from(least[0]) || desc.height < least[1] {
        return Some(format!("is smaller than {}x{}", least[0], least[1]));
    } else if used == Use::Written {
        if !entry.usage.contains(vk::ImageUsageFlags::STORAGE) {
            "was not made for unordered access"
        } else if !has(vk::FormatFeatureFlags::STORAGE_IMAGE) || !offers.written_without_format {
            "cannot be written without a format on this card"
        } else {
            return None;
        }
    } else if !entry.usage.contains(vk::ImageUsageFlags::SAMPLED) {
        "was not made to be read by shaders"
    } else if !has(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
        "cannot be read by shaders on this card"
    } else if used == Use::Sampled && !has(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR) {
        "cannot be filtered on this card"
    } else {
        return None;
    };
    Some(wrong.into())
}

/// Components of an uncompressed colour format of Vulkan's `SFLOAT`, `UFLOAT`, `UNORM` or `SNORM`; `None` for any other, and for A8, whose red is always 0.
fn float_components(format: vk::Format) -> Option<u32> {
    use vk::Format as F;
    Some(match format {
        F::R8_UNORM | F::R8_SNORM | F::R16_UNORM | F::R16_SNORM | F::R16_SFLOAT | F::R32_SFLOAT => 1,
        F::R8G8_UNORM | F::R8G8_SNORM | F::R16G16_UNORM | F::R16G16_SNORM | F::R16G16_SFLOAT | F::R32G32_SFLOAT => 2,
        F::B10G11R11_UFLOAT_PACK32 | F::E5B9G9R9_UFLOAT_PACK32 | F::R32G32B32_SFLOAT | F::R5G6B5_UNORM_PACK16 | F::B5G6R5_UNORM_PACK16 => 3,
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SNORM | F::B8G8R8A8_UNORM | F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32 => 4,
        F::R16G16B16A16_UNORM | F::R16G16B16A16_SNORM | F::R16G16B16A16_SFLOAT | F::R32G32B32A32_SFLOAT => 4,
        _ => return None,
    })
}

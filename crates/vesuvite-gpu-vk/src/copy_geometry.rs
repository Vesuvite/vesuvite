#![allow(dead_code)]

use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use vesuvite_gpu_abi::{Block, GuestPlane, PlaneEncoding, format_geometry};

use crate::resource::VkImageEntry;

static COPY_191_STENCIL_DROPPED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(crate) static COPY_COUNTER_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(crate) fn copy_191_stencil_dropped() -> u64 {
    COPY_191_STENCIL_DROPPED.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum CopyAspect {
    Color,
    Depth,
    Stencil,
}

impl CopyAspect {
    pub(crate) const fn vk_flags(self) -> vk::ImageAspectFlags {
        match self {
            Self::Color => vk::ImageAspectFlags::COLOR,
            Self::Depth => vk::ImageAspectFlags::DEPTH,
            Self::Stencil => vk::ImageAspectFlags::STENCIL,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum CopyRefusal {
    PlaneOutOfRange { plane: u32, max_planes: u8 },
    UnsupportedAspect(vk::ImageAspectFlags),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum CopyCompat {
    Exact,
    BitsOnly,
    Refused,
}

pub(crate) fn copy_aspect(e: &VkImageEntry, guest_plane: u32) -> Result<CopyAspect, CopyRefusal> {
    let has_depth = e.aspect.contains(vk::ImageAspectFlags::DEPTH);
    let has_stencil = e.aspect.contains(vk::ImageAspectFlags::STENCIL);
    let has_color = e.aspect.contains(vk::ImageAspectFlags::COLOR);
    if has_color && !has_depth && !has_stencil {
        return if guest_plane == 0 {
            Ok(CopyAspect::Color)
        } else {
            Err(CopyRefusal::PlaneOutOfRange {
                plane: guest_plane,
                max_planes: 1,
            })
        };
    }
    if has_depth && has_stencil {
        let max_planes = format_geometry(e.desc.format).guest_planes;
        if max_planes == 2 {
            return match guest_plane {
                0 => Ok(CopyAspect::Depth),
                1 => Ok(CopyAspect::Stencil),
                _ => Err(CopyRefusal::PlaneOutOfRange {
                    plane: guest_plane,
                    max_planes: 2,
                }),
            };
        }
        return if guest_plane == 0 {
            COPY_191_STENCIL_DROPPED.fetch_add(1, Ordering::Relaxed);
            Ok(CopyAspect::Depth)
        } else {
            Err(CopyRefusal::PlaneOutOfRange {
                plane: guest_plane,
                max_planes,
            })
        };
    }
    if has_depth {
        return if guest_plane == 0 {
            Ok(CopyAspect::Depth)
        } else {
            Err(CopyRefusal::PlaneOutOfRange {
                plane: guest_plane,
                max_planes: 1,
            })
        };
    }
    if has_stencil {
        return if guest_plane == 0 {
            Ok(CopyAspect::Stencil)
        } else {
            Err(CopyRefusal::PlaneOutOfRange {
                plane: guest_plane,
                max_planes: 1,
            })
        };
    }
    Err(CopyRefusal::UnsupportedAspect(e.aspect))
}

pub(crate) fn host_copy_aspect(e: &VkImageEntry, host_plane: u32) -> Result<CopyAspect, CopyRefusal> {
    let has_depth = e.aspect.contains(vk::ImageAspectFlags::DEPTH);
    let has_stencil = e.aspect.contains(vk::ImageAspectFlags::STENCIL);
    let has_color = e.aspect.contains(vk::ImageAspectFlags::COLOR);
    if has_color && !has_depth && !has_stencil {
        return if host_plane == 0 {
            Ok(CopyAspect::Color)
        } else {
            Err(CopyRefusal::PlaneOutOfRange {
                plane: host_plane,
                max_planes: 1,
            })
        };
    }
    if has_depth && has_stencil {
        return match host_plane {
            0 => Ok(CopyAspect::Depth),
            1 => Ok(CopyAspect::Stencil),
            _ => Err(CopyRefusal::PlaneOutOfRange {
                plane: host_plane,
                max_planes: 2,
            }),
        };
    }
    if has_depth {
        return if host_plane == 0 {
            Ok(CopyAspect::Depth)
        } else {
            Err(CopyRefusal::PlaneOutOfRange {
                plane: host_plane,
                max_planes: 1,
            })
        };
    }
    if has_stencil {
        return if host_plane == 0 {
            Ok(CopyAspect::Stencil)
        } else {
            Err(CopyRefusal::PlaneOutOfRange {
                plane: host_plane,
                max_planes: 1,
            })
        };
    }
    Err(CopyRefusal::UnsupportedAspect(e.aspect))
}

const fn blk(bytes: u32, dim: u32) -> Block {
    Block { bytes, dim }
}

pub(crate) fn host_copy_block(vk_format: vk::Format, aspect: CopyAspect) -> Option<(Block, PlaneEncoding)> {
    match (vk_format, aspect) {
        (vk::Format::D32_SFLOAT_S8_UINT, CopyAspect::Depth) => {
            Some((blk(4, 1), PlaneEncoding::Depth32Float))
        }
        (vk::Format::D32_SFLOAT_S8_UINT, CopyAspect::Stencil) => {
            Some((blk(1, 1), PlaneEncoding::Stencil8))
        }
        (vk::Format::D24_UNORM_S8_UINT, CopyAspect::Depth) => {
            Some((blk(4, 1), PlaneEncoding::Depth24Unorm))
        }
        (vk::Format::D24_UNORM_S8_UINT, CopyAspect::Stencil) => {
            Some((blk(1, 1), PlaneEncoding::Stencil8))
        }
        (vk::Format::D16_UNORM_S8_UINT, CopyAspect::Depth) => {
            Some((blk(2, 1), PlaneEncoding::Depth16Unorm))
        }
        (vk::Format::D16_UNORM_S8_UINT, CopyAspect::Stencil) => {
            Some((blk(1, 1), PlaneEncoding::Stencil8))
        }
        (vk::Format::D32_SFLOAT, CopyAspect::Depth) => {
            Some((blk(4, 1), PlaneEncoding::Depth32Float))
        }
        (vk::Format::D16_UNORM, CopyAspect::Depth) => {
            Some((blk(2, 1), PlaneEncoding::Depth16Unorm))
        }
        (vk::Format::S8_UINT, CopyAspect::Stencil) => Some((blk(1, 1), PlaneEncoding::Stencil8)),
        (fmt, CopyAspect::Color) => color_block(fmt).map(|b| (b, PlaneEncoding::Same)),
        _ => None,
    }
}

fn color_block(vk_format: vk::Format) -> Option<Block> {
    match vk_format {
        vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT => Some(blk(16, 1)),
        vk::Format::R32G32B32_SFLOAT
        | vk::Format::R32G32B32_UINT
        | vk::Format::R32G32B32_SINT => Some(blk(12, 1)),
        vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32G32_SFLOAT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32_SINT => Some(blk(8, 1)),
        vk::Format::A2B10G10R10_UNORM_PACK32
        | vk::Format::A2B10G10R10_UINT_PACK32
        | vk::Format::A2B10G10R10_SNORM_PACK32
        | vk::Format::B10G11R11_UFLOAT_PACK32
        | vk::Format::E5B9G9R9_UFLOAT_PACK32
        | vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R8G8B8A8_SNORM
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::R16G16_SFLOAT
        | vk::Format::R16G16_UNORM
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16_SNORM
        | vk::Format::R16G16_SINT
        | vk::Format::R32_SFLOAT
        | vk::Format::R32_UINT
        | vk::Format::R32_SINT => Some(blk(4, 1)),
        vk::Format::R8G8_UNORM
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8_SNORM
        | vk::Format::R8G8_SINT
        | vk::Format::R16_SFLOAT
        | vk::Format::R16_UNORM
        | vk::Format::R16_UINT
        | vk::Format::R16_SNORM
        | vk::Format::R16_SINT
        | vk::Format::R5G6B5_UNORM_PACK16
        | vk::Format::A1R5G5B5_UNORM_PACK16
        | vk::Format::A4R4G4B4_UNORM_PACK16
        | vk::Format::G8B8G8R8_422_UNORM
        | vk::Format::B8G8R8G8_422_UNORM => Some(blk(2, 1)),
        vk::Format::R8_UNORM
        | vk::Format::R8_UINT
        | vk::Format::R8_SNORM
        | vk::Format::R8_SINT
        | vk::Format::A8_UNORM_KHR
        | vk::Format::R4G4_UNORM_PACK8 => Some(blk(1, 1)),
        vk::Format::BC1_RGBA_UNORM_BLOCK
        | vk::Format::BC1_RGBA_SRGB_BLOCK
        | vk::Format::BC4_UNORM_BLOCK
        | vk::Format::BC4_SNORM_BLOCK => Some(blk(8, 4)),
        vk::Format::BC2_UNORM_BLOCK
        | vk::Format::BC2_SRGB_BLOCK
        | vk::Format::BC3_UNORM_BLOCK
        | vk::Format::BC3_SRGB_BLOCK
        | vk::Format::BC5_UNORM_BLOCK
        | vk::Format::BC5_SNORM_BLOCK
        | vk::Format::BC6H_UFLOAT_BLOCK
        | vk::Format::BC6H_SFLOAT_BLOCK
        | vk::Format::BC7_UNORM_BLOCK
        | vk::Format::BC7_SRGB_BLOCK => Some(blk(16, 4)),
        _ => None,
    }
}

const fn encodings_match(guest: &GuestPlane, host_enc: PlaneEncoding) -> bool {
    match (guest.encoding, host_enc) {
        (PlaneEncoding::Same, PlaneEncoding::Same)
        | (PlaneEncoding::Depth32Float, PlaneEncoding::Depth32Float)
        | (PlaneEncoding::Depth24Unorm, PlaneEncoding::Depth24Unorm)
        | (PlaneEncoding::Depth16Unorm, PlaneEncoding::Depth16Unorm)
        | (PlaneEncoding::Stencil8, PlaneEncoding::Stencil8) => true,
        (PlaneEncoding::Same, PlaneEncoding::Depth32Float) => {
            matches!(guest.copy_format.0, 39 | 40)
        }
        (PlaneEncoding::Same, PlaneEncoding::Depth16Unorm) => {
            matches!(guest.copy_format.0, 53 | 55)
        }
        (PlaneEncoding::Same, PlaneEncoding::Depth24Unorm) => guest.copy_format.0 == 191,
        _ => false,
    }
}

pub(crate) const fn copy_compat(guest: &GuestPlane, host: (Block, PlaneEncoding)) -> CopyCompat {
    let (host_block, host_enc) = host;
    if guest.block.bytes != host_block.bytes || guest.block.dim != host_block.dim {
        return CopyCompat::Refused;
    }
    if encodings_match(guest, host_enc) {
        CopyCompat::Exact
    } else {
        CopyCompat::BitsOnly
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use vesuvite_gpu_abi::{DxgiFormat, HostAspects, ResourceDesc, host_aspects};

    use super::*;
    use crate::resource::{dxgi_to_vk_format_with, is_depth_dxgi, vk_format_aspect};

    fn fake_entry(dxgi: DxgiFormat, vk_format: vk::Format, aspect: vk::ImageAspectFlags) -> VkImageEntry {
        VkImageEntry {
            image: vk::Image::null(),
            alloc: None,
            desc: ResourceDesc {
                dimension: 3,
                width: 64,
                height: 64,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: dxgi,
                ..ResourceDesc::default()
            },
            vk_format,
            aspect,
            usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
            mip_levels: 1,
            array_layers: 1,
            swapchain_owned: false,
            can_clear: false,
        }
    }

    #[test]
    fn host_copy_block_golden_all_vk_formats() {
        let mut seen = BTreeSet::new();
        for dxgi in 0..=255u32 {
            for is_depth in [false, true] {
                for d24s8 in [false, true] {
                    seen.insert(dxgi_to_vk_format_with(DxgiFormat(dxgi), is_depth, d24s8).as_raw());
                }
            }
        }
        seen.insert(vk::Format::D16_UNORM_S8_UINT.as_raw());
        seen.insert(vk::Format::S8_UINT.as_raw());

        let expected: &[(vk::Format, Option<(Block, PlaneEncoding)>, Option<(Block, PlaneEncoding)>, Option<(Block, PlaneEncoding)>)] = &[
            (vk::Format::UNDEFINED, None, None, None),
            (vk::Format::R32G32B32A32_SFLOAT, Some((blk(16, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R32G32B32A32_UINT, Some((blk(16, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R32G32B32A32_SINT, Some((blk(16, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R32G32B32_SFLOAT, Some((blk(12, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R32G32B32_UINT, Some((blk(12, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R32G32B32_SINT, Some((blk(12, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R16G16B16A16_SFLOAT, Some((blk(8, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R16G16B16A16_UNORM, Some((blk(8, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R16G16B16A16_UINT, Some((blk(8, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R16G16B16A16_SNORM, Some((blk(8, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R16G16B16A16_SINT, Some((blk(8, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R32G32_SFLOAT, Some((blk(8, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R32G32_UINT, Some((blk(8, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R32G32_SINT, Some((blk(8, 1), PlaneEncoding::Same)), None, None),
            (
                vk::Format::D32_SFLOAT_S8_UINT,
                None,
                Some((blk(4, 1), PlaneEncoding::Depth32Float)),
                Some((blk(1, 1), PlaneEncoding::Stencil8)),
            ),
            (
                vk::Format::D24_UNORM_S8_UINT,
                None,
                Some((blk(4, 1), PlaneEncoding::Depth24Unorm)),
                Some((blk(1, 1), PlaneEncoding::Stencil8)),
            ),
            (
                vk::Format::D16_UNORM_S8_UINT,
                None,
                Some((blk(2, 1), PlaneEncoding::Depth16Unorm)),
                Some((blk(1, 1), PlaneEncoding::Stencil8)),
            ),
            (vk::Format::D32_SFLOAT, None, Some((blk(4, 1), PlaneEncoding::Depth32Float)), None),
            (vk::Format::D16_UNORM, None, Some((blk(2, 1), PlaneEncoding::Depth16Unorm)), None),
            (vk::Format::S8_UINT, None, None, Some((blk(1, 1), PlaneEncoding::Stencil8))),
            (vk::Format::A2B10G10R10_UNORM_PACK32, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::A2B10G10R10_UINT_PACK32, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::A2B10G10R10_SNORM_PACK32, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::B10G11R11_UFLOAT_PACK32, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::E5B9G9R9_UFLOAT_PACK32, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R8G8B8A8_UNORM, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R8G8B8A8_SRGB, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R8G8B8A8_UINT, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R8G8B8A8_SNORM, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R8G8B8A8_SINT, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::B8G8R8A8_UNORM, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::B8G8R8A8_SRGB, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R16G16_SFLOAT, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R16G16_UNORM, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R16G16_UINT, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R16G16_SNORM, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R16G16_SINT, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R32_SFLOAT, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R32_UINT, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R32_SINT, Some((blk(4, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R8G8_UNORM, Some((blk(2, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R8G8_UINT, Some((blk(2, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R8G8_SNORM, Some((blk(2, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R8G8_SINT, Some((blk(2, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R16_SFLOAT, Some((blk(2, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R16_UNORM, Some((blk(2, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R16_UINT, Some((blk(2, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R16_SNORM, Some((blk(2, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R16_SINT, Some((blk(2, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R5G6B5_UNORM_PACK16, Some((blk(2, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::A1R5G5B5_UNORM_PACK16, Some((blk(2, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::A4R4G4B4_UNORM_PACK16, Some((blk(2, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::G8B8G8R8_422_UNORM, Some((blk(2, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::B8G8R8G8_422_UNORM, Some((blk(2, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R8_UNORM, Some((blk(1, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R8_UINT, Some((blk(1, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R8_SNORM, Some((blk(1, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R8_SINT, Some((blk(1, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::A8_UNORM_KHR, Some((blk(1, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::R4G4_UNORM_PACK8, Some((blk(1, 1), PlaneEncoding::Same)), None, None),
            (vk::Format::BC1_RGBA_UNORM_BLOCK, Some((blk(8, 4), PlaneEncoding::Same)), None, None),
            (vk::Format::BC1_RGBA_SRGB_BLOCK, Some((blk(8, 4), PlaneEncoding::Same)), None, None),
            (vk::Format::BC4_UNORM_BLOCK, Some((blk(8, 4), PlaneEncoding::Same)), None, None),
            (vk::Format::BC4_SNORM_BLOCK, Some((blk(8, 4), PlaneEncoding::Same)), None, None),
            (vk::Format::BC2_UNORM_BLOCK, Some((blk(16, 4), PlaneEncoding::Same)), None, None),
            (vk::Format::BC2_SRGB_BLOCK, Some((blk(16, 4), PlaneEncoding::Same)), None, None),
            (vk::Format::BC3_UNORM_BLOCK, Some((blk(16, 4), PlaneEncoding::Same)), None, None),
            (vk::Format::BC3_SRGB_BLOCK, Some((blk(16, 4), PlaneEncoding::Same)), None, None),
            (vk::Format::BC5_UNORM_BLOCK, Some((blk(16, 4), PlaneEncoding::Same)), None, None),
            (vk::Format::BC5_SNORM_BLOCK, Some((blk(16, 4), PlaneEncoding::Same)), None, None),
            (vk::Format::BC6H_UFLOAT_BLOCK, Some((blk(16, 4), PlaneEncoding::Same)), None, None),
            (vk::Format::BC6H_SFLOAT_BLOCK, Some((blk(16, 4), PlaneEncoding::Same)), None, None),
            (vk::Format::BC7_UNORM_BLOCK, Some((blk(16, 4), PlaneEncoding::Same)), None, None),
            (vk::Format::BC7_SRGB_BLOCK, Some((blk(16, 4), PlaneEncoding::Same)), None, None),
            (vk::Format::G8_B8R8_2PLANE_420_UNORM, None, None, None),
            (vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16, None, None, None),
            (vk::Format::G16_B16R16_2PLANE_420_UNORM, None, None, None),
        ];

        let mut covered = BTreeSet::new();
        for &(fmt, want_color, want_depth, want_stencil) in expected {
            assert!(covered.insert(fmt.as_raw()), "duplicate golden row {:?}", fmt);
            assert_eq!(host_copy_block(fmt, CopyAspect::Color), want_color, "{:?} Color", fmt);
            assert_eq!(host_copy_block(fmt, CopyAspect::Depth), want_depth, "{:?} Depth", fmt);
            assert_eq!(host_copy_block(fmt, CopyAspect::Stencil), want_stencil, "{:?} Stencil", fmt);
        }
        assert_eq!(seen, covered, "golden table must cover every vk::Format dxgi_to_vk_format_with produces");
    }

    #[test]
    fn host_aspects_matches_dxgi_to_vk_format_with_exhaustive() {
        for dxgi in 0..=255u32 {
            let fmt = DxgiFormat(dxgi);
            for depth_usage in [false, true] {
                let is_depth = is_depth_dxgi(fmt) || depth_usage;
                for d24s8 in [false, true] {
                    let vk_fmt = dxgi_to_vk_format_with(fmt, is_depth, d24s8);
                    let vk_asp = vk_format_aspect(vk_fmt);
                    let expected = if vk_asp == (vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
                        HostAspects::DepthStencil
                    } else if vk_asp == vk::ImageAspectFlags::DEPTH {
                        HostAspects::Depth
                    } else {
                        HostAspects::Color
                    };
                    assert_eq!(
                        host_aspects(fmt, depth_usage),
                        expected,
                        "dxgi={dxgi} depth_usage={depth_usage} d24s8={d24s8} vk={:?}",
                        vk_fmt
                    );
                }
            }
        }
    }

    #[test]
    fn copy_aspect_color_depth_ds_and_191_never_all() {
        let _guard = COPY_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let color = fake_entry(
            DxgiFormat::R8G8B8A8_UNORM,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageAspectFlags::COLOR,
        );
        assert_eq!(copy_aspect(&color, 0), Ok(CopyAspect::Color));
        assert_eq!(CopyAspect::Color.vk_flags(), vk::ImageAspectFlags::COLOR);
        assert_eq!(
            copy_aspect(&color, 1),
            Err(CopyRefusal::PlaneOutOfRange { plane: 1, max_planes: 1 })
        );

        let depth = fake_entry(
            DxgiFormat::D32_FLOAT,
            vk::Format::D32_SFLOAT,
            vk::ImageAspectFlags::DEPTH,
        );
        assert_eq!(copy_aspect(&depth, 0), Ok(CopyAspect::Depth));
        assert_eq!(
            copy_aspect(&depth, 1),
            Err(CopyRefusal::PlaneOutOfRange { plane: 1, max_planes: 1 })
        );

        let ds_flags = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        for dxgi in [19u32, 20, 44, 45, 118, 120] {
            let ds = fake_entry(DxgiFormat(dxgi), vk::Format::D32_SFLOAT_S8_UINT, ds_flags);
            assert_eq!(copy_aspect(&ds, 0), Ok(CopyAspect::Depth), "dxgi {dxgi} p0");
            assert_eq!(copy_aspect(&ds, 1), Ok(CopyAspect::Stencil), "dxgi {dxgi} p1");
            assert_eq!(
                copy_aspect(&ds, 2),
                Err(CopyRefusal::PlaneOutOfRange { plane: 2, max_planes: 2 }),
                "dxgi {dxgi} p2"
            );
        }

        let e191 = fake_entry(DxgiFormat(191), vk::Format::D24_UNORM_S8_UINT, ds_flags);
        let before = copy_191_stencil_dropped();
        let asp = copy_aspect(&e191, 0).expect("format 191 plane 0 copies depth only");
        assert_eq!(asp, CopyAspect::Depth);
        assert_eq!(asp.vk_flags(), vk::ImageAspectFlags::DEPTH);
        assert!(copy_191_stencil_dropped() > before);
        assert_eq!(
            copy_aspect(&e191, 1),
            Err(CopyRefusal::PlaneOutOfRange { plane: 1, max_planes: 1 })
        );

        let bad = fake_entry(DxgiFormat::UNKNOWN, vk::Format::UNDEFINED, vk::ImageAspectFlags::empty());
        assert_eq!(
            copy_aspect(&bad, 0),
            Err(CopyRefusal::UnsupportedAspect(vk::ImageAspectFlags::empty()))
        );
    }

    #[test]
    fn copy_compat_exact_bits_only_and_refused() {
        for dxgi in 19..=22u32 {
            let g = format_geometry(DxgiFormat(dxgi));
            let p0 = g.guest_plane[0].unwrap();
            let p1 = g.guest_plane[1].unwrap();
            let h_d = host_copy_block(vk::Format::D32_SFLOAT_S8_UINT, CopyAspect::Depth).unwrap();
            let h_s = host_copy_block(vk::Format::D32_SFLOAT_S8_UINT, CopyAspect::Stencil).unwrap();
            assert_eq!(copy_compat(&p0, h_d), CopyCompat::Exact, "dxgi {dxgi} depth");
            assert_eq!(copy_compat(&p1, h_s), CopyCompat::Exact, "dxgi {dxgi} stencil");
        }

        for dxgi in 44..=47u32 {
            let g = format_geometry(DxgiFormat(dxgi));
            let p0 = g.guest_plane[0].unwrap();
            let p1 = g.guest_plane[1].unwrap();
            let h_d24 = host_copy_block(vk::Format::D24_UNORM_S8_UINT, CopyAspect::Depth).unwrap();
            let h_d32 = host_copy_block(vk::Format::D32_SFLOAT_S8_UINT, CopyAspect::Depth).unwrap();
            let h_s = host_copy_block(vk::Format::D32_SFLOAT_S8_UINT, CopyAspect::Stencil).unwrap();
            assert_eq!(copy_compat(&p0, h_d24), CopyCompat::Exact, "dxgi {dxgi} native D24");
            assert_eq!(copy_compat(&p0, h_d32), CopyCompat::BitsOnly, "dxgi {dxgi} fallback D32");
            assert_eq!(copy_compat(&p1, h_s), CopyCompat::Exact, "dxgi {dxgi} stencil");
        }

        for dxgi in 118..=120u32 {
            let g = format_geometry(DxgiFormat(dxgi));
            let p0 = g.guest_plane[0].unwrap();
            let p1 = g.guest_plane[1].unwrap();
            let h_d24 = host_copy_block(vk::Format::D24_UNORM_S8_UINT, CopyAspect::Depth).unwrap();
            let h_d32 = host_copy_block(vk::Format::D32_SFLOAT_S8_UINT, CopyAspect::Depth).unwrap();
            let h_d16 = host_copy_block(vk::Format::D16_UNORM_S8_UINT, CopyAspect::Depth).unwrap();
            let h_s = host_copy_block(vk::Format::D32_SFLOAT_S8_UINT, CopyAspect::Stencil).unwrap();
            assert_eq!(copy_compat(&p0, h_d24), CopyCompat::Refused, "dxgi {dxgi} into D24");
            assert_eq!(copy_compat(&p0, h_d32), CopyCompat::Refused, "dxgi {dxgi} into D32");
            assert_eq!(copy_compat(&p0, h_d16), CopyCompat::Exact, "dxgi {dxgi} into D16");
            assert_eq!(copy_compat(&p1, h_s), CopyCompat::Exact, "dxgi {dxgi} stencil");
        }

        let p191 = format_geometry(DxgiFormat(191)).guest_plane[0].unwrap();
        assert_eq!(
            copy_compat(&p191, host_copy_block(vk::Format::D24_UNORM_S8_UINT, CopyAspect::Depth).unwrap()),
            CopyCompat::Exact
        );
        assert_eq!(
            copy_compat(&p191, host_copy_block(vk::Format::D32_SFLOAT_S8_UINT, CopyAspect::Depth).unwrap()),
            CopyCompat::BitsOnly
        );

        let p_d32 = format_geometry(DxgiFormat::D32_FLOAT).guest_plane[0].unwrap();
        let p_r32t = format_geometry(DxgiFormat::R32_TYPELESS).guest_plane[0].unwrap();
        let h_d32f = host_copy_block(vk::Format::D32_SFLOAT, CopyAspect::Depth).unwrap();
        assert_eq!(copy_compat(&p_d32, h_d32f), CopyCompat::Exact);
        assert_eq!(copy_compat(&p_r32t, h_d32f), CopyCompat::Exact);

        let p_d16 = format_geometry(DxgiFormat::D16_UNORM).guest_plane[0].unwrap();
        let p_r16t = format_geometry(DxgiFormat::R16_TYPELESS).guest_plane[0].unwrap();
        let h_d16f = host_copy_block(vk::Format::D16_UNORM, CopyAspect::Depth).unwrap();
        assert_eq!(copy_compat(&p_d16, h_d16f), CopyCompat::Exact);
        assert_eq!(copy_compat(&p_r16t, h_d16f), CopyCompat::Exact);

        let p190 = format_geometry(DxgiFormat(190)).guest_plane[0].unwrap();
        let h190 = host_copy_block(vk::Format::R4G4_UNORM_PACK8, CopyAspect::Color).unwrap();
        assert_eq!(h190, (blk(1, 1), PlaneEncoding::Same));
        assert_eq!(copy_compat(&p190, h190), CopyCompat::Exact);

        let p_bc7 = format_geometry(DxgiFormat::BC7_UNORM).guest_plane[0].unwrap();
        let h_rgba32 = host_copy_block(vk::Format::R32G32B32A32_SFLOAT, CopyAspect::Color).unwrap();
        assert_eq!(copy_compat(&p_bc7, h_rgba32), CopyCompat::Refused);
    }
}

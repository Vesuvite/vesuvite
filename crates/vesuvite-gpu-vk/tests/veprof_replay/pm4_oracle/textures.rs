//! Captured textures as GFX10 surfaces in guest memory, and back to the replay's readback bytes.
//!
//! Uncompressed texels go in `ADDR_SW_LINEAR`. Mesa exposes no linear block-compressed images ("addrlib does not
//! support linear compressed textures", `radv_formats.c`), so those use `ADDR_SW_4KB_S`: legal for them in
//! `Gfx10Lib::ValidateSwModeParams`, free of pipe and bank XOR, and the mode `vesuvite_formats` already detiles for the title.
//! Depth is sampled as `R16_UNORM`/`R32_FLOAT` data, never bound as a depth target, so linear is legal for it too.

use std::borrow::Cow;

use ash::vk;
use vesuvite_formats::texture::{Desc, Dimension, Error, Layout, Swizzle};

use super::super::executor::{texture_layout, texture_view_type, unpack_x8_d24_unorm_to_f32};
use super::super::types::{TextureSubresourceUpload, TextureUploadPlan};
use super::SkipReason;
use super::exec::RelocEncoding;
use super::formats::{Format, image_format};

/// The surface that holds every captured subresource of one texture.
#[derive(Clone, Debug)]
pub struct GuestImage {
    pub format: Format,
    pub layout: Layout,
}

/// Surface bytes, zero wherever no texel lies, and the address alignment their swizzle mode needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedImage {
    pub bytes: Vec<u8>,
    pub alignment: u64,
}

impl PackedImage {
    /// How the address of these bytes goes into their `T#`.
    pub const fn base(&self) -> RelocEncoding {
        RelocEncoding::TSharpBase { alignment: self.alignment }
    }
}

pub(super) fn skip(t: &TextureUploadPlan, why: impl std::fmt::Display) -> SkipReason {
    SkipReason::TextureEncoding(format!("{}: {why}", t.key))
}

impl GuestImage {
    /// Refuses everything `run_plan_once` refuses: a missing, repeated or wrongly sized subresource is an error there.
    pub fn new(t: &TextureUploadPlan) -> Result<Self, SkipReason> {
        let (_, image_type, _) = texture_view_type(t).map_err(|e| skip(t, e))?;
        texture_layout(t).map_err(|e| skip(t, e))?;
        let format = image_format(t.vk_format_raw).map_err(|e| skip(t, e))?;
        let (dimension, depth) = match image_type {
            vk::ImageType::TYPE_1D => (Dimension::Tex1d, t.array_layers),
            vk::ImageType::TYPE_2D => (Dimension::Tex2d, t.array_layers),
            _ => (Dimension::Tex3d, t.base_depth.max(1)),
        };
        if dimension != Dimension::Tex3d && t.base_depth > 1 {
            return Err(skip(t, format!("{image_type:?} image is {} deep", t.base_depth)));
        }
        let compressed = format.block != 1;
        if compressed && dimension == Dimension::Tex1d {
            return Err(skip(t, "no GFX10 swizzle mode holds a block-compressed 1D image"));
        }
        let side = t.base_width.max(t.base_height).max(if dimension == Dimension::Tex3d { depth } else { 1 });
        if t.mip_levels > u32::BITS - side.leading_zeros() {
            return Err(skip(t, format!("{} mips exceed the chain of side {side}", t.mip_levels)));
        }
        let layout = Layout::new(&Desc {
            dimension,
            width: t.base_width,
            height: t.base_height,
            depth,
            mips: t.mip_levels,
            element_bytes: format.bytes,
            block: format.block,
            samples: 1,
            swizzle: if compressed { Swizzle::SW_4KB_S } else { Swizzle::LINEAR },
        })
        .map_err(|e| skip(t, format!("GFX10 layout: {e:?}")))?;
        Ok(Self { format, layout })
    }

    /// Byte pitches of the tight rows and planes of `s`.
    fn tight_pitches(&self, s: &TextureSubresourceUpload) -> (usize, usize) {
        let mip = &self.layout.mips[s.mip_level as usize];
        let row = mip.width as usize * self.format.bytes as usize;
        (row, row * mip.height as usize)
    }
}

/// The texels of `s` as the Vulkan replay uploads them.
fn uploaded<'a>(t: &TextureUploadPlan, s: &'a TextureSubresourceUpload) -> Result<Cow<'a, [u8]>, SkipReason> {
    if t.d24_unorm_to_f32 {
        unpack_x8_d24_unorm_to_f32(&s.bytes).map(Cow::Owned).map_err(|e| skip(t, e))
    } else {
        Ok(Cow::Borrowed(&s.bytes))
    }
}

/// `t` as guest memory.
pub fn pack(t: &TextureUploadPlan) -> Result<PackedImage, SkipReason> {
    let image = GuestImage::new(t)?;
    let mut bytes = vec![0; image.layout.size as usize];
    for s in &t.subresources {
        let (row, plane) = image.tight_pitches(s);
        image
            .layout
            .tile(&mut bytes, s.mip_level, s.array_slice, &uploaded(t, s)?, row, plane)
            .map_err(|e| copy_error(t, s, e))?;
    }
    Ok(PackedImage { bytes, alignment: image.layout.alignment })
}

/// The texels of guest memory `raw` as `TypedOutput::bytes` of a storage image: the tight bytes of every subresource, in the plan's order.
pub fn unpack(t: &TextureUploadPlan, raw: &[u8]) -> Result<Vec<u8>, SkipReason> {
    let image = GuestImage::new(t)?;
    if (raw.len() as u64) < image.layout.size {
        return Err(skip(t, format!("{} surface bytes, expected {}", raw.len(), image.layout.size)));
    }
    let mut out = vec![0; t.subresources.iter().map(|s| s.bytes.len()).sum()];
    let mut rest = out.as_mut_slice();
    for s in &t.subresources {
        let (tight, tail) = rest.split_at_mut(s.bytes.len());
        rest = tail;
        let (row, plane) = image.tight_pitches(s);
        image
            .layout
            .detile(raw, s.mip_level, s.array_slice, tight, row, plane)
            .map_err(|e| copy_error(t, s, e))?;
    }
    Ok(out)
}

fn copy_error(t: &TextureUploadPlan, s: &TextureSubresourceUpload, e: Error) -> SkipReason {
    skip(t, format!("mip {} slice {}: {e:?}", s.mip_level, s.array_slice))
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use super::super::super::executor::texel_block;

    /// A `w`x`h`x`d` texture with `mips` mips and `layers` layers whose bytes count up through the whole plan.
    pub fn texture(view: vk::ImageViewType, format: vk::Format, [w, h, d]: [u32; 3], mips: u32, layers: u32) -> TextureUploadPlan {
        let (bytes, bw, bh) = texel_block(format).unwrap();
        let mut seed = 0u32;
        let mut subresources = Vec::new();
        for mip_level in 0..mips {
            for array_slice in 0..layers {
                let size = |n: u32| (n >> mip_level).max(1);
                let (width, height, depth) = (size(w), size(h), size(d));
                let len = u64::from(width.div_ceil(bw) * height.div_ceil(bh) * depth) * bytes;
                let bytes = (0..len)
                    .map(|_| {
                        seed = seed.wrapping_mul(0x0019_660d).wrapping_add(0x3c6e_f35f);
                        (seed >> 24) as u8
                    })
                    .collect();
                subresources.push(TextureSubresourceUpload { mip_level, array_slice, width, height, depth, bytes });
            }
        }
        TextureUploadPlan {
            key: "tex".into(),
            vk_format_raw: format.as_raw(),
            image_type_dim: 0,
            view_type_raw: view.as_raw(),
            base_width: w,
            base_height: h,
            base_depth: d,
            mip_levels: mips,
            array_layers: layers,
            cube_compatible: matches!(view, vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY),
            writable_uav: true,
            sampled_twin: false,
            mutable_view_formats: Vec::new(),
            d24_unorm_to_f32: false,
            subresources,
        }
    }

    fn tight(t: &TextureUploadPlan) -> Vec<u8> {
        t.subresources.iter().flat_map(|s| s.bytes.iter().copied()).collect()
    }

    fn refusal(t: &TextureUploadPlan) -> String {
        match (pack(t), unpack(t, &[0; 1 << 20])) {
            (Err(SkipReason::TextureEncoding(a)), Err(SkipReason::TextureEncoding(b))) => {
                assert_eq!(a, b);
                a
            }
            other => panic!("expected a texture refusal, got {other:?}"),
        }
    }

    #[test]
    fn every_shape_round_trips_and_lands_where_the_layout_puts_it() {
        use vk::Format as F;
        use vk::ImageViewType as V;
        let shapes = [
            (V::TYPE_1D, [67, 1, 1], 7, 1),
            (V::TYPE_1D_ARRAY, [67, 1, 1], 3, 5),
            (V::TYPE_2D, [67, 33, 1], 7, 1),
            (V::TYPE_2D_ARRAY, [67, 33, 1], 3, 4),
            (V::CUBE, [65, 65, 1], 7, 6),
            (V::CUBE_ARRAY, [32, 32, 1], 2, 12),
            (V::TYPE_3D, [67, 33, 9], 7, 1),
            (V::TYPE_3D, [67, 33, 9], 1, 1),
        ];
        let formats = [
            F::R8_UNORM,
            F::R16_SFLOAT,
            F::R32_UINT,
            F::D16_UNORM,
            F::D32_SFLOAT,
            F::R16G16B16A16_SFLOAT,
            F::R32G32B32A32_UINT,
            F::BC1_RGBA_UNORM_BLOCK,
            F::BC7_SRGB_BLOCK,
        ];
        let mut cases = 0;
        for (view, size, mips, layers) in shapes {
            for format in formats {
                let t = texture(view, format, size, mips, layers);
                let bc = texel_block(format).unwrap().1 == 4;
                if bc && size[1] == 1 {
                    assert!(refusal(&t).contains("1D"));
                    continue;
                }
                let image = GuestImage::new(&t).unwrap();
                let packed = pack(&t).unwrap();
                assert_eq!(packed.alignment, if bc { 4096 } else { 256 });
                assert_eq!(packed.bytes.len() as u64, image.layout.size);
                assert_eq!(unpack(&t, &packed.bytes).unwrap(), tight(&t), "{view:?} {format:?}");
                let n = image.format.bytes as usize;
                for s in &t.subresources {
                    let m = &image.layout.mips[s.mip_level as usize];
                    let mut texels = s.bytes.chunks_exact(n);
                    for z in 0..s.depth {
                        for y in 0..m.height {
                            for x in 0..m.width {
                                let at = image.layout.offset(s.mip_level, x, y, z + s.array_slice).unwrap() as usize;
                                assert_eq!(&packed.bytes[at..at + n], texels.next().unwrap());
                            }
                        }
                    }
                    assert!(texels.next().is_none());
                }
                cases += 1;
            }
        }
        assert_eq!(cases, 8 * 7 + 6 * 2);
    }

    #[test]
    fn linear_rows_are_repitched_to_256_bytes_with_the_smallest_mip_first() {
        let t = texture(vk::ImageViewType::TYPE_2D, vk::Format::R32_UINT, [67, 3, 1], 3, 1);
        let p = pack(&t).unwrap();
        let [mip0, mip1, mip2] = &t.subresources[..] else { panic!("three mips") };
        assert_eq!(p.bytes.len(), 256 + 2 * 256 + 3 * 512);
        assert_eq!(p.bytes[..64], mip2.bytes);
        assert_eq!(p.bytes[256..256 + 132], mip1.bytes);
        assert_eq!(p.bytes[768 + 2 * 512..768 + 2 * 512 + 268], mip0.bytes[2 * 268..]);
        assert!(p.bytes[768 + 268..768 + 512].iter().all(|&b| b == 0));
    }

    #[test]
    fn unpack_follows_the_plan_order_like_the_storage_readback_ranges() {
        let mut t = texture(vk::ImageViewType::TYPE_2D_ARRAY, vk::Format::R8_UINT, [5, 3, 1], 2, 3);
        t.subresources.reverse();
        let layout = texture_layout(&t).unwrap();
        assert!(layout.total as usize > tight(&t).len(), "the staging copy pads between subresources");
        let out = unpack(&t, &pack(&t).unwrap().bytes).unwrap();
        assert_eq!(out.len() as u64, layout.ranges.iter().map(|r| r.1).sum::<u64>());
        assert_eq!(out, tight(&t));
    }

    #[test]
    fn d24_depth_is_packed_as_the_floats_vulkan_uploads() {
        let mut t = texture(vk::ImageViewType::TYPE_2D, vk::Format::D32_SFLOAT, [3, 2, 1], 1, 1);
        t.d24_unorm_to_f32 = true;
        t.subresources[0].bytes[..4].copy_from_slice(&0x5aff_ffffu32.to_le_bytes());
        let p = pack(&t).unwrap();
        assert_eq!(p.bytes[..4], 1f32.to_le_bytes());
        assert_eq!(unpack(&t, &p.bytes).unwrap(), unpack_x8_d24_unorm_to_f32(&t.subresources[0].bytes).unwrap());
    }

    #[test]
    fn inexact_textures_are_refused_with_their_key_and_cause() {
        use vk::Format as F;
        use vk::ImageViewType as V;
        let good = texture(V::TYPE_2D, F::R32_UINT, [8, 8, 1], 2, 1);
        let with = |edit: &dyn Fn(&mut TextureUploadPlan)| {
            let mut t = good.clone();
            edit(&mut t);
            let why = refusal(&t);
            assert!(why.starts_with("tex: "), "{why}");
            why
        };
        assert!(with(&|t| drop(t.subresources.pop())).contains("1 of 2 subresources"));
        assert!(with(&|t| t.subresources[0].bytes.truncate(9)).contains("9 bytes"));
        assert!(with(&|t| t.vk_format_raw = F::D24_UNORM_S8_UINT.as_raw()).contains("stencil"));
        assert!(with(&|t| t.vk_format_raw = F::A2B10G10R10_SNORM_PACK32.as_raw()).contains("A2B10G10R10_SNORM"));
        assert!(with(&|t| t.view_type_raw = 99).contains("view type"));
        assert!(with(&|t| t.base_depth = 2).contains("2 deep"));
        let rgb = texture(V::TYPE_2D, F::R32G32B32_SFLOAT, [8, 8, 1], 1, 1);
        assert!(refusal(&rgb).contains("R32G32B32_SFLOAT"));
        let long = texture(V::TYPE_2D, F::R8_UNORM, [4, 4, 1], 4, 1);
        assert!(refusal(&long).contains("4 mips"));
        let short = pack(&good).unwrap().bytes;
        assert!(unpack(&good, &short[1..]).is_err());
    }
}

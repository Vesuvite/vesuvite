//! Vulkan formats of the replay plan as GFX10.3 unified `FORMAT` numbers and `DST_SEL` words.
//!
//! Numbers are Mesa's `GFX10_FORMAT` enum (`src/amd/registers/gfx10-rsrc.json`), paired with formats by
//! `src/amd/common/gfx10_format_table.py`; swizzles are the `swizzles` of `src/util/format/u_format.yaml`.
//! Buffers and images share one numbering, and the 7-bit `V#` field holds only the numbers below 128.

use ash::vk;

use super::super::executor::texel_block;
use super::SkipReason;

const ZERO: u32 = 0;
const ONE: u32 = 1;
const X: u32 = 4;
const Y: u32 = 5;
const Z: u32 = 6;
const W: u32 = 7;

const fn sel(r: u32, g: u32, b: u32, a: u32) -> u32 {
    r | g << 3 | b << 6 | a << 9
}

pub const XYZW: u32 = sel(X, Y, Z, W);
const X001: u32 = sel(X, ZERO, ZERO, ONE);
const XY01: u32 = sel(X, Y, ZERO, ONE);
const XYZ1: u32 = sel(X, Y, Z, ONE);
const ZYX1: u32 = sel(Z, Y, X, ONE);
const ZYXW: u32 = sel(Z, Y, X, W);
const ALPHA: u32 = sel(ZERO, ZERO, ZERO, X);

const FIRST_IMAGE_ONLY: u32 = 128;
const SRGB: std::ops::RangeInclusive<u32> = 128..=130;

/// One format as the texture unit reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    /// Unified `FORMAT` number.
    pub hw: u32,
    /// `DST_SEL_X..W`, the low 12 bits of word 3 of a `V#` or `T#`.
    pub dst_sel: u32,
    /// Bytes of one texel, or of one 4x4 block.
    pub bytes: u32,
    /// Texels per element side: 1, or 4 for block compression.
    pub block: u32,
}

impl Format {
    /// `BC_SWIZZLE`: the border colour channel order that matches `dst_sel` (Mesa `ac_border_color_swizzle`).
    pub const fn border_swizzle(self) -> u32 {
        const XYZW_ORDER: u32 = 0;
        const WXYZ_ORDER: u32 = 3;
        const ZYXW_ORDER: u32 = 4;
        if self.dst_sel >> 9 & 7 == X {
            WXYZ_ORDER
        } else if self.dst_sel >> 6 & 7 == X {
            ZYXW_ORDER
        } else {
            XYZW_ORDER
        }
    }

    /// Whether an image store writes this format as Vulkan does: neither block-compressed nor sRGB (`radv_is_storage_image_format_supported`).
    pub fn storable(self) -> bool {
        self.block == 1 && !SRGB.contains(&self.hw)
    }
}

fn unified(format: vk::Format) -> Option<Format> {
    use vk::Format as F;
    let (hw, dst_sel) = match format {
        F::R8_UNORM => (1, X001),
        F::A8_UNORM_KHR => (1, ALPHA),
        F::R8_SNORM => (2, X001),
        F::R8_UINT => (5, X001),
        F::R8_SINT => (6, X001),
        F::R16_UNORM | F::D16_UNORM => (7, X001),
        F::R16_SNORM => (8, X001),
        F::R16_UINT => (11, X001),
        F::R16_SINT => (12, X001),
        F::R16_SFLOAT => (13, X001),
        F::R8G8_UNORM => (14, XY01),
        F::R8G8_SNORM => (15, XY01),
        F::R8G8_UINT => (18, XY01),
        F::R8G8_SINT => (19, XY01),
        F::R32_UINT => (20, X001),
        F::R32_SINT => (21, X001),
        F::R32_SFLOAT | F::D32_SFLOAT => (22, X001),
        F::R16G16_UNORM => (23, XY01),
        F::R16G16_SNORM => (24, XY01),
        F::R16G16_UINT => (27, XY01),
        F::R16G16_SINT => (28, XY01),
        F::R16G16_SFLOAT => (29, XY01),
        F::B10G11R11_UFLOAT_PACK32 => (36, XYZ1),
        F::A2B10G10R10_UNORM_PACK32 => (50, XYZW),
        F::A2B10G10R10_UINT_PACK32 => (54, XYZW),
        F::R8G8B8A8_UNORM => (56, XYZW),
        F::B8G8R8A8_UNORM => (56, ZYXW),
        F::R8G8B8A8_SNORM => (57, XYZW),
        F::R8G8B8A8_UINT => (60, XYZW),
        F::R8G8B8A8_SINT => (61, XYZW),
        F::R32G32_UINT => (62, XY01),
        F::R32G32_SINT => (63, XY01),
        F::R32G32_SFLOAT => (64, XY01),
        F::R16G16B16A16_UNORM => (65, XYZW),
        F::R16G16B16A16_SNORM => (66, XYZW),
        F::R16G16B16A16_UINT => (69, XYZW),
        F::R16G16B16A16_SINT => (70, XYZW),
        F::R16G16B16A16_SFLOAT => (71, XYZW),
        F::R32G32B32_UINT => (72, XYZ1),
        F::R32G32B32_SINT => (73, XYZ1),
        F::R32G32B32_SFLOAT => (74, XYZ1),
        F::R32G32B32A32_UINT => (75, XYZW),
        F::R32G32B32A32_SINT => (76, XYZW),
        F::R32G32B32A32_SFLOAT => (77, XYZW),
        F::R8G8B8A8_SRGB => (130, XYZW),
        F::B8G8R8A8_SRGB => (130, ZYXW),
        F::E5B9G9R9_UFLOAT_PACK32 => (132, XYZ1),
        F::R5G6B5_UNORM_PACK16 => (133, ZYX1),
        F::A1R5G5B5_UNORM_PACK16 => (134, ZYXW),
        F::A4R4G4B4_UNORM_PACK16 => (136, ZYXW),
        F::BC1_RGBA_UNORM_BLOCK => (169, XYZW),
        F::BC1_RGBA_SRGB_BLOCK => (170, XYZW),
        F::BC2_UNORM_BLOCK => (171, XYZW),
        F::BC2_SRGB_BLOCK => (172, XYZW),
        F::BC3_UNORM_BLOCK => (173, XYZW),
        F::BC3_SRGB_BLOCK => (174, XYZW),
        F::BC4_UNORM_BLOCK => (175, X001),
        F::BC4_SNORM_BLOCK => (176, X001),
        F::BC5_UNORM_BLOCK => (177, XY01),
        F::BC5_SNORM_BLOCK => (178, XY01),
        F::BC6H_UFLOAT_BLOCK => (179, XYZ1),
        F::BC6H_SFLOAT_BLOCK => (180, XYZ1),
        F::BC7_UNORM_BLOCK => (181, XYZW),
        F::BC7_SRGB_BLOCK => (182, XYZW),
        _ => return None,
    };
    let (bytes, block, _) = texel_block(format)?;
    Some(Format { hw, dst_sel, bytes: bytes as u32, block })
}

/// The `T#` format of raw `VkFormat` `raw`. 96-bit texels have no GFX10 image layout.
pub fn image_format(raw: i32) -> Result<Format, SkipReason> {
    let format = vk::Format::from_raw(raw);
    unified(format)
        .filter(|f| f.bytes.is_power_of_two())
        .ok_or_else(|| SkipReason::TextureEncoding(format!("{format:?} has no exact image FORMAT")))
}

/// The typed `V#` format of raw `VkFormat` `raw`.
pub fn buffer_format(raw: i32) -> Result<Format, SkipReason> {
    let format = vk::Format::from_raw(raw);
    unified(format)
        .filter(|f| f.hw < FIRST_IMAGE_ONLY && !matches!(format, vk::Format::D16_UNORM | vk::Format::D32_SFLOAT))
        .ok_or_else(|| SkipReason::BufferEncoding(format!("{format:?} has no exact buffer FORMAT")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_gpu_abi::DxgiFormat;
    use vesuvite_gpu_vk::resource::dxgi_to_vk_format;

    /// Channel widths from bit 0 and first number of each `UNORM, SNORM, USCALED, SSCALED, UINT, SINT, FLOAT` run, as `vesuvite-shader`'s `v2::lift_mem::buffer::formats::unified_format` lists them.
    const RUNS: [(u32, &[u32], &[&str]); 14] = [
        (1, &[8], SIX),
        (7, &[16], SEVEN),
        (14, &[8, 8], SIX),
        (20, &[32], WIDE),
        (23, &[16, 16], SEVEN),
        (30, &[11, 11, 10], SEVEN),
        (37, &[10, 11, 11], SEVEN),
        (44, &[2, 10, 10, 10], SIX),
        (50, &[10, 10, 10, 2], SIX),
        (56, &[8, 8, 8, 8], SIX),
        (62, &[32, 32], WIDE),
        (65, &[16, 16, 16, 16], SEVEN),
        (72, &[32, 32, 32], WIDE),
        (75, &[32, 32, 32, 32], WIDE),
    ];
    const SIX: &[&str] = &["UNORM", "SNORM", "USCALED", "SSCALED", "UINT", "SINT"];
    const SEVEN: &[&str] = &["UNORM", "SNORM", "USCALED", "SSCALED", "UINT", "SINT", "FLOAT"];
    const WIDE: &[&str] = &["UINT", "SINT", "FLOAT"];

    /// Channel widths of a format name such as `A2B10G10R10_UNORM_PACK32`, from bit 0.
    fn named_channels(name: &str) -> Vec<(char, u32)> {
        let code = name.split('_').next().unwrap();
        let mut out: Vec<(char, u32)> = Vec::new();
        for c in code.chars() {
            match c.to_digit(10) {
                Some(d) => {
                    let last = out.last_mut().unwrap();
                    last.1 = last.1 * 10 + d;
                }
                None => out.push((c, 0)),
            }
        }
        if name.contains("_PACK") {
            out.reverse();
        }
        out
    }

    fn mapped() -> Vec<(vk::Format, Format)> {
        let mut out: Vec<(vk::Format, Format)> = (0..=191)
            .map(|dxgi| dxgi_to_vk_format(DxgiFormat(dxgi), false))
            .filter_map(|f| Some((f, unified(f)?)))
            .collect();
        out.sort_by_key(|(f, _)| f.as_raw());
        out.dedup_by_key(|(f, _)| *f);
        out
    }

    #[test]
    fn uncompressed_numbers_and_swizzles_follow_the_format_names() {
        let mut checked = 0;
        for (vk_format, f) in mapped().into_iter().filter(|(_, f)| f.hw < FIRST_IMAGE_ONLY) {
            let name = match vk_format {
                vk::Format::D16_UNORM => "R16_UNORM".into(),
                vk::Format::D32_SFLOAT => "R32_SFLOAT".into(),
                other => format!("{other:?}"),
            };
            let channels = named_channels(&name);
            let (first, widths, nums) = RUNS.iter().rfind(|(first, ..)| *first <= f.hw).unwrap();
            let num = nums[(f.hw - first) as usize];
            assert_eq!(channels.iter().map(|c| c.1).collect::<Vec<_>>(), *widths, "{name}");
            assert!(name.contains(&format!("_{num}")) || (num == "FLOAT" && name.contains("FLOAT")), "{name} is {num}");
            assert_eq!(widths.iter().sum::<u32>(), 8 * f.bytes, "{name}");
            let source = |c: char| channels.iter().position(|x| x.0 == c).map(|i| 4 + i as u32);
            let want = sel(
                source('R').unwrap_or(0),
                source('G').unwrap_or(0),
                source('B').unwrap_or(0),
                source('A').unwrap_or(1),
            );
            assert_eq!(f.dst_sel, want, "{name}");
            checked += 1;
        }
        assert_eq!(checked, 46, "every row below 128");
    }

    #[test]
    fn image_only_numbers_match_mesa() {
        use vk::Format as F;
        for (f, hw, dst_sel) in [
            (F::R8G8B8A8_SRGB, 130, XYZW),
            (F::B8G8R8A8_SRGB, 130, sel(Z, Y, X, W)),
            (F::E5B9G9R9_UFLOAT_PACK32, 132, sel(X, Y, Z, 1)),
            (F::R5G6B5_UNORM_PACK16, 133, sel(Z, Y, X, 1)),
            (F::A1R5G5B5_UNORM_PACK16, 134, sel(Z, Y, X, W)),
            (F::A4R4G4B4_UNORM_PACK16, 136, sel(Z, Y, X, W)),
            (F::BC1_RGBA_UNORM_BLOCK, 169, XYZW),
            (F::BC4_UNORM_BLOCK, 175, sel(X, 0, 0, 1)),
            (F::BC5_SNORM_BLOCK, 178, sel(X, Y, 0, 1)),
            (F::BC6H_UFLOAT_BLOCK, 179, sel(X, Y, Z, 1)),
            (F::BC7_SRGB_BLOCK, 182, XYZW),
        ] {
            let got = image_format(f.as_raw()).unwrap();
            assert_eq!((got.hw, got.dst_sel), (hw, dst_sel), "{f:?}");
            assert!(matches!(buffer_format(f.as_raw()), Err(SkipReason::BufferEncoding(e)) if e.contains(&format!("{f:?}"))));
        }
    }

    #[test]
    fn every_dxgi_format_the_replay_uploads_is_mapped_or_refused_by_name() {
        let mut refused = Vec::new();
        for dxgi in 0..=191u32 {
            let f = dxgi_to_vk_format(DxgiFormat(dxgi), false);
            match image_format(f.as_raw()) {
                Ok(got) => {
                    if let Some(console) = vesuvite_formats::texture::format(dxgi) {
                        assert_eq!((got.bytes, got.block), (console.bytes, console.block), "dxgi {dxgi}");
                    }
                }
                Err(SkipReason::TextureEncoding(e)) => {
                    assert!(e.contains(&format!("{f:?}")), "{e}");
                    refused.push(f);
                }
                Err(other) => panic!("dxgi {dxgi}: {other}"),
            }
        }
        refused.sort();
        refused.dedup();
        refused.retain(|&f| texel_block(f).is_some());
        use vk::Format as F;
        let mut want = vec![
            F::R4G4_UNORM_PACK8,
            F::R32G32B32_UINT,
            F::R32G32B32_SINT,
            F::R32G32B32_SFLOAT,
            F::A2B10G10R10_SNORM_PACK32,
        ];
        want.sort();
        assert_eq!(refused, want, "formats the replay uploads but the oracle refuses");
    }

    #[test]
    fn buffers_take_96_bit_texels_but_not_depth_or_srgb() {
        use vk::Format as F;
        let rgb = buffer_format(F::R32G32B32_SFLOAT.as_raw()).unwrap();
        assert_eq!((rgb.hw, rgb.bytes, rgb.dst_sel), (74, 12, sel(X, Y, Z, 1)));
        for f in [F::D16_UNORM, F::D32_SFLOAT, F::R8G8B8A8_SRGB, F::UNDEFINED] {
            assert!(buffer_format(f.as_raw()).is_err(), "{f:?}");
        }
    }

    #[test]
    fn border_order_and_storability_follow_the_format() {
        use vk::Format as F;
        for (f, order, storable) in [
            (F::R32_SFLOAT, 0, true),
            (F::R8G8B8A8_UNORM, 0, true),
            (F::B8G8R8A8_UNORM, 4, true),
            (F::R5G6B5_UNORM_PACK16, 4, true),
            (F::A8_UNORM_KHR, 3, true),
            (F::R8G8B8A8_SRGB, 0, false),
            (F::BC7_UNORM_BLOCK, 0, false),
        ] {
            let got = image_format(f.as_raw()).unwrap();
            assert_eq!((got.border_swizzle(), got.storable()), (order, storable), "{f:?}");
        }
    }
}

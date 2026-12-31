//! GFX10.3 `V#`, `T#` and `S#` words over captured data, with every base address bit 0 for a later relocation.
//!
//! Field positions are `src/amd/registers/gfx10-rsrc.json` of Mesa, as `gfx1036_isa_matrix/descriptors.rs` proved them on this GPU.

use ash::vk;
use vesuvite_formats::texture::Dimension;
use vesuvite_gpu_abi::vsharp::{self, VsharpFormat};
pub use vesuvite_gpu_abi::vsharp::{BufferKind, CBV_ROW_BYTES};
use vesuvite_gpu_vk::resource::vk_format_aspect;
use vesuvite_shader::emit_spirv::HeapImageDims;

use super::super::types::{ImageViewPlan, TextureUploadPlan};
use super::SkipReason;
use super::formats::{Format, image_format};
use super::textures::{GuestImage, skip};

const RESOURCE_LEVEL_T: u32 = 1 << 31;

/// [`vsharp::encode_vsharp`] for a format of the replay plan.
pub fn encode_vsharp(len_bytes: u64, stride: u32, format: Option<Format>, kind: BufferKind) -> Result<[u32; 4], SkipReason> {
    let format = format.map(|Format { hw, dst_sel, bytes, block }| VsharpFormat { hw, dst_sel, bytes, block });
    vsharp::encode_vsharp(len_bytes, stride, format, kind).map_err(SkipReason::BufferEncoding)
}

/// The format's channel selects as the view's component mapping reorders them.
fn view_dst_sel(format: u32, swizzle: [i32; 4]) -> u32 {
    let channel = |i: u32| format >> (3 * i) & 7;
    (0..4).zip(swizzle).fold(0, |sel, (i, want)| {
        let one = match vk::ComponentSwizzle::from_raw(want) {
            vk::ComponentSwizzle::ZERO => 0,
            vk::ComponentSwizzle::ONE => 1,
            vk::ComponentSwizzle::R => channel(0),
            vk::ComponentSwizzle::G => channel(1),
            vk::ComponentSwizzle::B => channel(2),
            vk::ComponentSwizzle::A => channel(3),
            _ => channel(i),
        };
        sel | one << (3 * i)
    })
}

/// The `T#` of view `v` over `pack(t)`; `storage` picks the UAV form.
pub fn encode_tsharp(t: &TextureUploadPlan, v: &ImageViewPlan, storage: bool) -> Result<[u32; 8], SkipReason> {
    let image = GuestImage::new(t)?;
    let format = image_format(v.vk_format_raw).map_err(|e| skip(t, e))?;
    if (format.bytes, format.block) != (image.format.bytes, image.format.block) {
        return Err(skip(t, format!("view format {:?} has another texel size", vk::Format::from_raw(v.vk_format_raw))));
    }
    if storage && !format.storable() {
        return Err(skip(t, format!("{:?} has no storage form", vk::Format::from_raw(v.vk_format_raw))));
    }
    if v.aspect_mask != vk_format_aspect(vk::Format::from_raw(v.vk_format_raw)).as_raw() {
        return Err(skip(t, format!("view aspect {:#x} is not its format's", v.aspect_mask)));
    }
    let last = |base: u32, count: u32, limit: u32| {
        base.checked_add(count).filter(|&end| count != 0 && end <= limit).map(|end| end - 1)
    };
    let outside = || skip(t, format!("view mips {}+{} or layers {}+{} lie outside it", v.base_mip_level, v.level_count, v.base_array_layer, v.layer_count));
    let last_level = last(v.base_mip_level, v.level_count, t.mip_levels).ok_or_else(outside)?;
    let last_layer = last(v.base_array_layer, v.layer_count, t.array_layers).ok_or_else(outside)?;

    let view = vk::ImageViewType::from_raw(v.view_type_raw);
    let dimension = image.layout.desc.dimension;
    let three_d = dimension == Dimension::Tex3d;
    let one_layer = v.layer_count == 1;
    let cubes = v.layer_count.is_multiple_of(6) && t.base_width == t.base_height;
    // DEPTH of a non-array linear T# is its custom pitch, so a plain view of a later layer needs the array type, as RADV and PAL pick it.
    let array_from_layer = |plain: u32, array: u32| if v.base_array_layer == 0 { plain } else { array };
    let hw_type = match (dimension, view) {
        (Dimension::Tex1d, vk::ImageViewType::TYPE_1D) if one_layer => {
            array_from_layer(HeapImageDims::HW_TYPE_1D, HeapImageDims::HW_TYPE_1D_ARRAY)
        }
        (Dimension::Tex1d, vk::ImageViewType::TYPE_1D_ARRAY) => HeapImageDims::HW_TYPE_1D_ARRAY,
        (Dimension::Tex2d, vk::ImageViewType::TYPE_2D) if one_layer => {
            array_from_layer(HeapImageDims::HW_TYPE_2D, HeapImageDims::HW_TYPE_2D_ARRAY)
        }
        (Dimension::Tex2d, vk::ImageViewType::TYPE_2D_ARRAY) => HeapImageDims::HW_TYPE_2D_ARRAY,
        // Image stores address cube faces as layers (`radv_tex_dim`).
        (Dimension::Tex2d, vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY) if cubes && storage => {
            HeapImageDims::HW_TYPE_2D_ARRAY
        }
        (Dimension::Tex2d, vk::ImageViewType::CUBE) if cubes && v.layer_count == 6 => HeapImageDims::HW_TYPE_CUBE,
        (Dimension::Tex2d, vk::ImageViewType::CUBE_ARRAY) if cubes => HeapImageDims::HW_TYPE_CUBE,
        (Dimension::Tex3d, vk::ImageViewType::TYPE_3D) => HeapImageDims::HW_TYPE_3D,
        _ => return Err(skip(t, format!("no T# type for a {view:?} view of {} layers of a {dimension:?} image", v.layer_count))),
    };
    let uav3d = three_d && storage;
    if uav3d && v.level_count != 1 {
        return Err(skip(t, "a 3D storage view binds one mip"));
    }
    // In UAV mode DEPTH is the last slice of the bound mip, else of mip 0 (Mesa `ac_build_gfx10_texture_descriptor`).
    let depth = match (three_d, uav3d) {
        (true, true) => (t.base_depth >> v.base_mip_level).max(1) - 1,
        (true, false) => image.layout.desc.depth - 1,
        _ => last_layer,
    };
    let (width, height) = (t.base_width - 1, t.base_height - 1);
    if width > HeapImageDims::WIDTH_MASK || height > HeapImageDims::HEIGHT_MASK || depth > HeapImageDims::DEPTH_MASK || t.mip_levels > 16 {
        return Err(skip(t, format!("{}x{}x{} with {} mips exceeds the T# fields", t.base_width, t.base_height, depth + 1, t.mip_levels)));
    }
    Ok([
        0,
        format.hw << 20 | (width & 3) << 30,
        width >> 2 | height << 14 | RESOURCE_LEVEL_T,
        view_dst_sel(format.dst_sel, v.swizzle)
            | v.base_mip_level << 12
            | last_level << 16
            | image.layout.desc.swizzle.0 << 20
            | format.border_swizzle() << 25
            | hw_type << 28,
        depth | v.base_array_layer << 16,
        u32::from(uav3d) | (t.mip_levels - 1) << 4,
        0,
        0,
    ])
}

/// The `S#` of captured sampler `words`: 4 native words, or a 13-word `D3D12_SAMPLER_DESC` in the fields the console's own compiler sets.
///
/// The title's embedded samplers never set `TRUNC_COORD`, `ANISO_THRESHOLD`, `ANISO_BIAS` or `PERF_MIP` and always set
/// `MIP_POINT_PRECLAMP`; RADV differs in all of them, so a point sample on a texel edge may differ from Vulkan's.
pub fn encode_ssharp(words: &[u32]) -> Result<[u32; 4], SkipReason> {
    const BORDER_TABLE: u32 = 3;
    match *words {
        [a, b, c, d] if d >> 30 != BORDER_TABLE => Ok([a, b, c, d]),
        [_, _, _, _] => Err(SkipReason::SamplerEncoding("border colour table entry without a table".into())),
        [filter, u, v, w, bias, aniso, compare, r, g, b, a, min, max] => {
            d3d12_ssharp(filter, [u, v, w], bias, aniso, compare, [r, g, b, a], [min, max]).map_err(SkipReason::SamplerEncoding)
        }
        _ => Err(SkipReason::SamplerEncoding(format!("{} sampler words, expected 4 or 13", words.len()))),
    }
}

fn d3d12_ssharp(
    filter: u32,
    address: [u32; 3],
    bias: u32,
    max_aniso: u32,
    compare: u32,
    border: [u32; 4],
    lod: [u32; 2],
) -> Result<[u32; 4], String> {
    const MIP_LINEAR: u32 = 0x01;
    const MAG_LINEAR: u32 = 0x04;
    const MIN_LINEAR: u32 = 0x10;
    const ANISOTROPIC: u32 = 0x40;
    const CLAMP_BORDER: u32 = 6;
    const MIP_POINT_PRECLAMP: u32 = 1 << 28;
    let all_linear = MIP_LINEAR | MAG_LINEAR | MIN_LINEAR;
    let anisotropic = filter & ANISOTROPIC != 0;
    if filter & !(all_linear | ANISOTROPIC | 0x180) != 0 || (anisotropic && filter & all_linear != all_linear) {
        return Err(format!("D3D12_FILTER {filter:#x}"));
    }
    let mut clamp = 0;
    let mut bordered = false;
    for (axis, mode) in address.into_iter().enumerate() {
        let hw = match mode {
            1 => 0,
            2 => 1,
            3 => 2,
            4 => CLAMP_BORDER,
            5 => 3,
            _ => return Err(format!("D3D12_TEXTURE_ADDRESS_MODE {mode}")),
        };
        bordered |= hw == CLAMP_BORDER;
        clamp |= hw << (3 * axis);
    }
    let (compare, reduction) = match filter >> 7 & 3 {
        0 => (0, 0),
        1 if (1..=8).contains(&compare) => (compare - 1, 0),
        1 => return Err(format!("D3D12_COMPARISON_FUNC {compare}")),
        minmax => (0, minmax - 1),
    };
    let ratio = if anisotropic { max_aniso.clamp(1, 16).ilog2() } else { 0 };
    let xy = |bit: u32| u32::from(filter & bit != 0) | u32::from(ratio != 0) << 1;
    let mip = 1 + u32::from(filter & MIP_LINEAR != 0);
    let border_type = match border.map(f32::from_bits) {
        _ if !bordered => 0,
        [0.0, 0.0, 0.0, 0.0] => 0,
        [0.0, 0.0, 0.0, 1.0] => 1,
        [1.0, 1.0, 1.0, 1.0] => 2,
        other => return Err(format!("border colour {other:?} needs a table entry")),
    };
    let [bias, min, max] = [bias, lod[0], lod[1]].map(f32::from_bits);
    if !bias.is_finite() || min.is_nan() || max.is_nan() {
        return Err(format!("LOD bias {bias}, range {min}..{max}"));
    }
    let lod = |x: f32| (x * 256.0).clamp(0.0, 4095.0) as u32;
    let bias = (bias.clamp(-16.0, 15.99) * 256.0) as i32 as u32 & 0x3fff;
    Ok([
        clamp | ratio << 9 | compare << 12 | reduction << 29,
        lod(min) | lod(max.max(min)) << 12,
        bias | xy(MAG_LINEAR) << 20 | xy(MIN_LINEAR) << 22 | mip << 26 | MIP_POINT_PRECLAMP,
        border_type << 30,
    ])
}

#[cfg(test)]
#[path = "descriptors_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "descriptors_live_tests.rs"]
mod live_tests;

use super::geometry::SET0_SCHEMA;
use super::*;

pub(super) fn create_null_resources(resources: &ResourceStore) -> BackendResult<NullResources> {
    let buffer_id = resources.create_buffer(
        MemoryKind::Upload,
        MemoryPool::Upload,
        NULL_BUFFER_SIZE,
        true,
        false,
    )?;
    if let Some(ptr) = resources.buffer_mapped_ptr(buffer_id) {
        unsafe {
            std::ptr::write_bytes(ptr, 0, NULL_BUFFER_SIZE as usize);
        }
    }
    let buffer_entry = resources
        .get_buffer(buffer_id)
        .ok_or(BackendError::InvalidHandle("buffer"))?;
    let buffer = buffer_entry.buffer;
    let buffer_va = buffer_entry.gpu_va;
    let buffer_view = match resources.get_or_create_buffer_view(
        buffer_id,
        vk::Format::R32_UINT,
        0,
        NULL_BUFFER_SIZE,
    ) {
        Ok(v) => v,
        Err(e) => {
            resources.destroy_buffer(buffer_id);
            return Err(e);
        }
    };
    let img_desc = ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: 1,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 0,
        flags: 0x4,
    };
    let image_id = match resources.create_image(MemoryPool::Textures, &img_desc, 0, &[], None) {
        Ok(id) => id,
        Err(e) => {
            resources.destroy_buffer(buffer_id);
            return Err(e);
        }
    };
    let image_view = match resources.get_or_create_image_view(
        image_id,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageAspectFlags::COLOR,
        0,
        1,
        0,
        1,
        vk::ComponentMapping::default(),
    ) {
        Ok(v) => v,
        Err(e) => {
            resources.destroy_image(image_id);
            resources.destroy_buffer(buffer_id);
            return Err(e);
        }
    };
    Ok(NullResources {
        buffer_id,
        buffer,
        buffer_va,
        buffer_view,
        image_id,
        image_view,
    })
}

pub(super) fn vk_err(op: &str, err: vk::Result) -> BackendError {
    BackendError::Driver {
        code: err.as_raw() as i64,
        message: format!("{op}: {err:?}"),
    }
}

pub(super) fn decode_d3d12_filter(
    filter: u32,
) -> (
    vk::Filter,
    vk::Filter,
    vk::SamplerMipmapMode,
    bool,
    bool,
    vk::SamplerReductionMode,
) {
    let reduction_bits = (filter >> 7) & 3;
    let (compare_enable, reduction) = match reduction_bits {
        1 => (true, vk::SamplerReductionMode::WEIGHTED_AVERAGE),
        2 => (false, vk::SamplerReductionMode::MIN),
        3 => (false, vk::SamplerReductionMode::MAX),
        _ => (false, vk::SamplerReductionMode::WEIGHTED_AVERAGE),
    };
    let aniso = (filter & 0x40) != 0;
    let min_linear = aniso || (filter & 0x10) != 0;
    let mag_linear = aniso || (filter & 0x04) != 0;
    let mip_linear = aniso || (filter & 0x01) != 0;
    (
        if mag_linear {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        },
        if min_linear {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        },
        if mip_linear {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        },
        aniso,
        compare_enable,
        reduction,
    )
}

pub(super) fn d3d12_address_mode(mode: u32) -> vk::SamplerAddressMode {
    match mode {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    }
}

pub(super) fn d3d12_compare_op(func: u32) -> vk::CompareOp {
    match func {
        1 => vk::CompareOp::NEVER,
        2 => vk::CompareOp::LESS,
        3 => vk::CompareOp::EQUAL,
        4 => vk::CompareOp::LESS_OR_EQUAL,
        5 => vk::CompareOp::GREATER,
        6 => vk::CompareOp::NOT_EQUAL,
        7 => vk::CompareOp::GREATER_OR_EQUAL,
        8 => vk::CompareOp::ALWAYS,
        _ => vk::CompareOp::NEVER,
    }
}

pub(super) fn classify_border_color(rgba: [f32; 4]) -> (vk::BorderColor, bool) {
    if rgba == [0.0, 0.0, 0.0, 0.0] {
        (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, false)
    } else if rgba == [0.0, 0.0, 0.0, 1.0] {
        (vk::BorderColor::FLOAT_OPAQUE_BLACK, false)
    } else if rgba == [1.0, 1.0, 1.0, 1.0] {
        (vk::BorderColor::FLOAT_OPAQUE_WHITE, false)
    } else {
        (vk::BorderColor::FLOAT_CUSTOM_EXT, true)
    }
}

pub(super) fn fallback_standard_border_color(rgba: [f32; 4]) -> vk::BorderColor {
    if rgba[3] < 0.5 {
        vk::BorderColor::FLOAT_TRANSPARENT_BLACK
    } else if rgba[0] + rgba[1] + rgba[2] > 1.5 {
        vk::BorderColor::FLOAT_OPAQUE_WHITE
    } else {
        vk::BorderColor::FLOAT_OPAQUE_BLACK
    }
}

pub(super) fn static_to_sampler_desc(s: &StaticSamplerDesc) -> SamplerDesc {
    let border_color = match s.border_color {
        1 => [0.0, 0.0, 0.0, 1.0],
        2 => [1.0, 1.0, 1.0, 1.0],
        _ => [0.0, 0.0, 0.0, 0.0],
    };
    SamplerDesc {
        filter: s.filter,
        address_u: s.address_u,
        address_v: s.address_v,
        address_w: s.address_w,
        mip_lod_bias: s.mip_lod_bias,
        max_anisotropy: s.max_anisotropy,
        comparison_func: s.comparison_func,
        border_color,
        min_lod: s.min_lod,
        max_lod: s.max_lod,
    }
}

pub(super) fn srv_dimension_to_vk(dim: u32) -> Option<vk::ImageViewType> {
    match dim {
        2 => Some(vk::ImageViewType::TYPE_1D),
        3 => Some(vk::ImageViewType::TYPE_1D_ARRAY),
        4 | 6 => Some(vk::ImageViewType::TYPE_2D),
        5 | 7 => Some(vk::ImageViewType::TYPE_2D_ARRAY),
        8 => Some(vk::ImageViewType::TYPE_3D),
        9 => Some(vk::ImageViewType::CUBE),
        10 => Some(vk::ImageViewType::CUBE_ARRAY),
        _ => None,
    }
}

pub(super) fn uav_dimension_to_vk(dim: u32) -> Option<vk::ImageViewType> {
    match dim {
        2 => Some(vk::ImageViewType::TYPE_1D),
        3 => Some(vk::ImageViewType::TYPE_1D_ARRAY),
        4 | 6 => Some(vk::ImageViewType::TYPE_2D),
        5 | 7 => Some(vk::ImageViewType::TYPE_2D_ARRAY),
        8 => Some(vk::ImageViewType::TYPE_3D),
        _ => None,
    }
}

pub(super) fn resolve_uav_view_layers(
    view_type: vk::ImageViewType,
    first_array_slice: u32,
    array_size: u32,
) -> (vk::ImageViewType, u32, u32) {
    if view_type == vk::ImageViewType::TYPE_3D {
        return (vk::ImageViewType::TYPE_3D, 0, 1);
    }
    let layer_count = match view_type {
        vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_2D => 1,
        _ => {
            if array_size == 0 || array_size == u32::MAX {
                vk::REMAINING_ARRAY_LAYERS
            } else {
                array_size
            }
        }
    };
    (view_type, first_array_slice, layer_count)
}

pub(super) fn resolve_uav_3d_slices(
    view_type: vk::ImageViewType,
    first_w_slice: u32,
    w_size: u32,
    mip_depth: u32,
    has_sliced_3d: bool,
) -> Result<Option<(u32, u32)>, &'static str> {
    if view_type != vk::ImageViewType::TYPE_3D {
        return Ok(None);
    }
    let depth = mip_depth.max(1);
    if first_w_slice >= depth {
        return Err("3D UAV first_w_slice out of range");
    }
    let is_partial =
        first_w_slice > 0 || (w_size > 0 && w_size != u32::MAX && w_size < depth);
    if !is_partial {
        return Ok(None);
    }
    if !has_sliced_3d {
        return Err("partial 3D UAV requires VK_EXT_image_sliced_view_of_3d");
    }
    let count = if w_size == 0 || w_size == u32::MAX {
        vk::REMAINING_3D_SLICES_EXT
    } else {
        w_size.min(depth - first_w_slice).max(1)
    };
    Ok(Some((first_w_slice, count)))
}

pub(super) fn resolve_image_aspect(
    img_aspect: vk::ImageAspectFlags,
    vk_fmt: vk::Format,
    dxgi_fmt: DxgiFormat,
    plane_slice: u32,
) -> vk::ImageAspectFlags {
    if is_depth_dxgi(dxgi_fmt) || img_aspect.contains(vk::ImageAspectFlags::DEPTH) {
        let is_stencil_fmt = matches!(dxgi_fmt.0, 22 | 47);
        if (plane_slice == 1 || is_stencil_fmt) && img_aspect.contains(vk::ImageAspectFlags::STENCIL)
        {
            return vk::ImageAspectFlags::STENCIL;
        }
        if img_aspect.contains(vk::ImageAspectFlags::DEPTH) {
            return vk::ImageAspectFlags::DEPTH;
        }
    }
    let fmt_aspect = vk_format_aspect(vk_fmt);
    if fmt_aspect.contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
        if plane_slice == 1 {
            vk::ImageAspectFlags::STENCIL
        } else {
            vk::ImageAspectFlags::DEPTH
        }
    } else {
        fmt_aspect
    }
}

pub(super) fn resolve_srv_layer_count(
    view_type: vk::ImageViewType,
    first_slice: u32,
    array_size: u32,
    img_layers: u32,
) -> u32 {
    match view_type {
        vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_3D => 1,
        vk::ImageViewType::CUBE => 6,
        vk::ImageViewType::CUBE_ARRAY => {
            if array_size == 0 || array_size == u32::MAX {
                vk::REMAINING_ARRAY_LAYERS
            } else if first_slice.saturating_add(array_size.saturating_mul(6)) <= img_layers {
                array_size * 6
            } else {
                array_size
            }
        }
        _ => {
            if array_size == 0 || array_size == u32::MAX {
                vk::REMAINING_ARRAY_LAYERS
            } else {
                array_size
            }
        }
    }
}

pub(super) fn decode_component_mapping(
    mapping: ComponentMapping,
    aspect: vk::ImageAspectFlags,
) -> vk::ComponentMapping {
    let is_stencil = aspect == vk::ImageAspectFlags::STENCIL;
    if mapping.0 == 0 {
        return if is_stencil {
            vk::ComponentMapping {
                r: vk::ComponentSwizzle::ZERO,
                g: vk::ComponentSwizzle::R,
                b: vk::ComponentSwizzle::ZERO,
                a: vk::ComponentSwizzle::ONE,
            }
        } else {
            vk::ComponentMapping::default()
        };
    }
    let swz = |shift: u32| {
        let ch = (mapping.0 >> shift) & 7;
        if is_stencil {
            match ch {
                0 | 2 | 4 => vk::ComponentSwizzle::ZERO,
                1 => vk::ComponentSwizzle::R,
                3 | 5 => vk::ComponentSwizzle::ONE,
                _ => vk::ComponentSwizzle::IDENTITY,
            }
        } else {
            match ch {
                0 => vk::ComponentSwizzle::R,
                1 => vk::ComponentSwizzle::G,
                2 => vk::ComponentSwizzle::B,
                3 => vk::ComponentSwizzle::A,
                4 => vk::ComponentSwizzle::ZERO,
                5 => vk::ComponentSwizzle::ONE,
                _ => vk::ComponentSwizzle::IDENTITY,
            }
        }
    };
    vk::ComponentMapping {
        r: swz(0),
        g: swz(3),
        b: swz(6),
        a: swz(9),
    }
}

pub(super) fn compose_component_mapping(
    requested: vk::ComponentMapping,
    emulation: vk::ComponentMapping,
) -> vk::ComponentMapping {
    let emu = |swz: vk::ComponentSwizzle, slot: vk::ComponentSwizzle| {
        if swz == vk::ComponentSwizzle::IDENTITY {
            slot
        } else {
            swz
        }
    };
    let map = |req: vk::ComponentSwizzle, slot: vk::ComponentSwizzle| {
        let logical = if req == vk::ComponentSwizzle::IDENTITY {
            slot
        } else {
            req
        };
        match logical {
            vk::ComponentSwizzle::R => emu(emulation.r, vk::ComponentSwizzle::R),
            vk::ComponentSwizzle::G => emu(emulation.g, vk::ComponentSwizzle::G),
            vk::ComponentSwizzle::B => emu(emulation.b, vk::ComponentSwizzle::B),
            vk::ComponentSwizzle::A => emu(emulation.a, vk::ComponentSwizzle::A),
            other => other,
        }
    };
    vk::ComponentMapping {
        r: map(requested.r, vk::ComponentSwizzle::R),
        g: map(requested.g, vk::ComponentSwizzle::G),
        b: map(requested.b, vk::ComponentSwizzle::B),
        a: map(requested.a, vk::ComponentSwizzle::A),
    }
}

pub(super) fn resolve_srv_format_and_swizzle(
    mut vk_fmt: vk::Format,
    eff_dxgi: DxgiFormat,
    has_maintenance5: bool,
    mut swizzle: vk::ComponentMapping,
) -> (vk::Format, vk::ComponentMapping) {
    if (vk_fmt == vk::Format::A8_UNORM_KHR || eff_dxgi == DxgiFormat::A8_UNORM) && !has_maintenance5
    {
        vk_fmt = vk::Format::R8_UNORM;
        swizzle = compose_component_mapping(
            swizzle,
            vk::ComponentMapping {
                r: vk::ComponentSwizzle::ZERO,
                g: vk::ComponentSwizzle::ZERO,
                b: vk::ComponentSwizzle::ZERO,
                a: vk::ComponentSwizzle::R,
            },
        );
    }
    if matches!(eff_dxgi.0, 88 | 92 | 93) {
        swizzle = compose_component_mapping(
            swizzle,
            vk::ComponentMapping {
                r: vk::ComponentSwizzle::R,
                g: vk::ComponentSwizzle::G,
                b: vk::ComponentSwizzle::B,
                a: vk::ComponentSwizzle::ONE,
            },
        );
    }
    (vk_fmt, swizzle)
}

/// The channels a sampled view of `format` returns, by the rules `write_srv_image` applies on a card with maintenance5.
pub fn srv_component_mapping(
    format: DxgiFormat,
    mapping: ComponentMapping,
    stencil: bool,
) -> vk::ComponentMapping {
    let aspect = if stencil {
        vk::ImageAspectFlags::STENCIL
    } else {
        vk::ImageAspectFlags::COLOR
    };
    let asked = decode_component_mapping(mapping, aspect);
    resolve_srv_format_and_swizzle(vk::Format::UNDEFINED, format, true, asked).1
}

pub(super) fn dxgi_format_bytes(fmt: DxgiFormat) -> u32 {
    vesuvite_gpu_abi::format_geometry(fmt).texel_buffer_stride
}

// Aligned offset and floored range of a storage-buffer view, resolved against the logical `width` so allocation padding never leaks; `None` binds null.
pub(super) fn storage_view_range(
    width: u64,
    offset: u64,
    num_elements: u32,
    elem_size: u64,
    min_align: u64,
    max_storage_range: u64,
) -> (u64, Option<u64>) {
    let align = min_align.max(1);
    let aligned_offset = (offset / align) * align;
    let range = if num_elements == 0 {
        vk::WHOLE_SIZE
    } else {
        u64::from(num_elements)
            .saturating_mul(elem_size)
            .saturating_add(offset - aligned_offset)
    };
    let range = super::raw::floor_set0_ssbo_range(range, width, aligned_offset, max_storage_range);
    (aligned_offset, range)
}

pub(super) fn requested_frame_set_count(frame_latency_env: Option<&str>, serial: bool) -> u32 {
    vesuvite_gpu_abi::resolve_frame_latency(frame_latency_env, serial)
        .saturating_add(1)
        .min(vesuvite_gpu_abi::MAX_FRAME_LATENCY + 1)
}

// Classic pool sizes per descriptor type, summed over SET0_SCHEMA so a TLAS stored as an SSBO joins the SSBO entry.
pub(super) fn set0_pool_sizes(
    counts: [u32; SET0_BINDING_COUNT],
    tlas_is_accel: bool,
    frame_set_count: u32,
) -> Vec<vk::DescriptorPoolSize> {
    let mut sizes: Vec<vk::DescriptorPoolSize> = Vec::with_capacity(SET0_BINDING_COUNT);
    for entry in SET0_SCHEMA {
        let ty = entry.descriptor_type(tlas_is_accel);
        let count = counts[entry.binding as usize].saturating_mul(frame_set_count);
        match sizes.iter_mut().find(|s| s.ty == ty) {
            Some(size) => size.descriptor_count = size.descriptor_count.saturating_add(count),
            None => sizes.push(vk::DescriptorPoolSize::default().ty(ty).descriptor_count(count)),
        }
    }
    sizes
}

/// A constant buffer view that does not start or end on a `vec4` of its descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OffVec4;

/// What `v2/opt/post/seal_mem_meta/plan.rs` fetches at once: NVIDIA zeroes all of a `vec4` that crosses a view's end, so none may.
const CBV_ROW: u64 = 16;

/// Bytes a constant buffer view of `size_in_bytes` shows of the `max_range` its buffer holds from `offset` on.
pub fn resolve_cbv_range(offset: u64, max_range: u64, size_in_bytes: u32, min_align: u64) -> Result<u64, OffVec4> {
    let range = u64::from(size_in_bytes).min(max_range);
    let whole = offset.is_multiple_of(min_align.max(CBV_ROW)) && range.is_multiple_of(CBV_ROW);
    whole.then_some(range).ok_or(OffVec4)
}

// Offset and SSBO range of a CBV bounded by the logical extent `offset + max_range`; `None` makes the CBV a null.
pub(super) fn cbv_ssbo_range(
    offset: u64,
    max_range: u64,
    size_in_bytes: u32,
    min_align: u64,
    max_storage_range: u64,
) -> Result<Option<(u64, u64)>, OffVec4> {
    let range = resolve_cbv_range(offset, max_range, size_in_bytes, min_align)?;
    match super::raw::floor_set0_ssbo_range(range, offset.saturating_add(max_range), offset, max_storage_range) {
        Some(range) if !range.is_multiple_of(CBV_ROW) => Err(OffVec4),
        range => Ok(range.map(|range| (offset, range))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srv_and_uav_dimension_to_vk_reject_zero_and_unsupported_dimensions() {
        let srv_supported = [
            (2, vk::ImageViewType::TYPE_1D),
            (3, vk::ImageViewType::TYPE_1D_ARRAY),
            (4, vk::ImageViewType::TYPE_2D),
            (5, vk::ImageViewType::TYPE_2D_ARRAY),
            (6, vk::ImageViewType::TYPE_2D),
            (7, vk::ImageViewType::TYPE_2D_ARRAY),
            (8, vk::ImageViewType::TYPE_3D),
            (9, vk::ImageViewType::CUBE),
            (10, vk::ImageViewType::CUBE_ARRAY),
        ];
        for (dim, want) in srv_supported {
            assert_eq!(srv_dimension_to_vk(dim), Some(want), "srv dim {dim}");
        }
        for bad in [0u32, 1, 11, 12, u32::MAX] {
            assert_eq!(srv_dimension_to_vk(bad), None, "srv unsupported dim {bad}");
        }

        let uav_supported = [
            (2, vk::ImageViewType::TYPE_1D),
            (3, vk::ImageViewType::TYPE_1D_ARRAY),
            (4, vk::ImageViewType::TYPE_2D),
            (5, vk::ImageViewType::TYPE_2D_ARRAY),
            (6, vk::ImageViewType::TYPE_2D),
            (7, vk::ImageViewType::TYPE_2D_ARRAY),
            (8, vk::ImageViewType::TYPE_3D),
        ];
        for (dim, want) in uav_supported {
            assert_eq!(uav_dimension_to_vk(dim), Some(want), "uav dim {dim}");
        }
        for bad in [0u32, 1, 9, 10, 11, 12, u32::MAX] {
            assert_eq!(uav_dimension_to_vk(bad), None, "uav unsupported dim {bad}");
        }
    }
}

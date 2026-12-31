use super::layouts::{
    border_color_swizzle_mapping, check_embedded_sampler_limits, sampler_create_flags,
    static_sampler_layout_flags, unique_sampler_count,
    with_border_color_swizzle,
};
use super::*;
use crate::device::BorderColorSwizzleCaps;

fn key(n: u32) -> SamplerKey {
    SamplerKey {
        filter: n,
        address_u: 0,
        address_v: 0,
        address_w: 0,
        mip_lod_bias: 0,
        max_anisotropy: 1,
        comparison_func: 0,
        border_color: [0; 4],
        min_lod: 0,
        max_lod: 0,
    }
}

#[test]
fn static_sampler_layout_flags_embed_only_in_descbuf_mode() {
    assert_eq!(
        static_sampler_layout_flags(false),
        vk::DescriptorSetLayoutCreateFlags::empty()
    );
    let flags = static_sampler_layout_flags(true);
    assert!(flags.contains(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT));
    assert!(flags.contains(vk::DescriptorSetLayoutCreateFlags::EMBEDDED_IMMUTABLE_SAMPLERS_EXT));
    assert!(!flags.contains(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL));
}

#[test]
fn unique_sampler_count_dedups_across_cached_keys_and_new_key() {
    let a = vec![(0, key(1)), (1, key(2))];
    let b = vec![(0, key(2)), (3, key(3))];
    let new = vec![(0, key(3)), (1, key(4)), (2, key(1))];
    assert_eq!(unique_sampler_count([], &new), 3);
    assert_eq!(unique_sampler_count([&a, &b], &[]), 3);
    assert_eq!(unique_sampler_count([&a, &b], &new), 4);
}

#[test]
fn embedded_sampler_limits_reject_overflow_and_accept_the_boundary() {
    assert!(check_embedded_sampler_limits(4000, 2, 4000, 32).is_ok());
    assert!(check_embedded_sampler_limits(4001, 2, 4000, 32).is_err());
    assert!(check_embedded_sampler_limits(1, 32, 4000, 32).is_ok());
    assert!(check_embedded_sampler_limits(1, 33, 4000, 32).is_err());
    let err = check_embedded_sampler_limits(5, 1, 4, 32).unwrap_err();
    assert!(err.contains("maxEmbeddedImmutableSamplers"), "{err}");
}

#[test]
fn non_seamless_cube_map_flag_is_capability_gated() {
    assert_eq!(sampler_create_flags(false, false), vk::SamplerCreateFlags::empty());
    assert_eq!(sampler_create_flags(true, false), vk::SamplerCreateFlags::empty());
    assert_eq!(sampler_create_flags(false, true), vk::SamplerCreateFlags::empty());
    assert_eq!(
        sampler_create_flags(true, true),
        vk::SamplerCreateFlags::NON_SEAMLESS_CUBE_MAP_EXT
    );
}

#[test]
fn border_color_swizzle_mapping_respects_from_image_and_border_mode() {
    let border = [
        vk::SamplerAddressMode::CLAMP_TO_EDGE,
        vk::SamplerAddressMode::CLAMP_TO_BORDER,
        vk::SamplerAddressMode::CLAMP_TO_EDGE,
    ];
    let clamp = [vk::SamplerAddressMode::CLAMP_TO_EDGE; 3];
    let off = BorderColorSwizzleCaps::default();
    let from_img = BorderColorSwizzleCaps { border_color_swizzle: true, from_image: true };
    let explicit = BorderColorSwizzleCaps { border_color_swizzle: true, from_image: false };

    assert!(border_color_swizzle_mapping(off, vk::BorderColor::FLOAT_CUSTOM_EXT, border).is_none());
    assert!(border_color_swizzle_mapping(from_img, vk::BorderColor::FLOAT_CUSTOM_EXT, border).is_none());
    assert!(border_color_swizzle_mapping(from_img, vk::BorderColor::FLOAT_OPAQUE_BLACK, border).is_none());

    assert!(border_color_swizzle_mapping(explicit, vk::BorderColor::FLOAT_CUSTOM_EXT, clamp).is_none());
    assert!(border_color_swizzle_mapping(explicit, vk::BorderColor::FLOAT_TRANSPARENT_BLACK, border).is_none());
    assert!(border_color_swizzle_mapping(explicit, vk::BorderColor::FLOAT_OPAQUE_WHITE, border).is_none());

    for color in [
        vk::BorderColor::FLOAT_OPAQUE_BLACK,
        vk::BorderColor::INT_OPAQUE_BLACK,
        vk::BorderColor::FLOAT_CUSTOM_EXT,
        vk::BorderColor::INT_CUSTOM_EXT,
    ] {
        let mapped = border_color_swizzle_mapping(explicit, color, border).expect("explicit mapping");
        assert_eq!(mapped.srgb, vk::FALSE);
        assert_eq!(
            (mapped.components.r, mapped.components.g, mapped.components.b, mapped.components.a),
            (
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
            )
        );
        let mut storage = vk::SamplerBorderColorComponentMappingCreateInfoEXT::default();
        let chained = with_border_color_swizzle(vk::SamplerCreateInfo::default(), &mut storage, Some(mapped));
        assert!(!chained.p_next.is_null());
        let next = unsafe { &*chained.p_next.cast::<vk::SamplerBorderColorComponentMappingCreateInfoEXT<'_>>() };
        assert_eq!(next.s_type, vk::StructureType::SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT);
        assert_eq!(next.srgb, vk::FALSE);
    }

    let mut storage = vk::SamplerBorderColorComponentMappingCreateInfoEXT::default();
    let unchained = with_border_color_swizzle(vk::SamplerCreateInfo::default(), &mut storage, None);
    assert!(unchained.p_next.is_null());
}

#[test]
fn set0_pool_sizes_follow_schema_and_the_historical_totals() {
    for has_ray_query in [true, false] {
        let tlas_count = if has_ray_query { 7 } else { 1 };
        let counts = [1000, 1000, 1000, 1000, 16, tlas_count, 1000];
        for frames in [1u32, 3] {
            let sizes = set0_pool_sizes(counts, has_ray_query, frames);
            let of = |ty| sizes.iter().find(|s| s.ty == ty).map(|s| s.descriptor_count);
            let mut types: Vec<_> = sizes.iter().map(|s| s.ty.as_raw()).collect();
            types.sort_unstable();
            types.dedup();
            assert_eq!(types.len(), sizes.len(), "one pool entry per descriptor type");
            assert_eq!(sizes.len(), if has_ray_query { 7 } else { 6 });
            assert_eq!(of(vk::DescriptorType::SAMPLED_IMAGE), Some(1000 * frames));
            assert_eq!(of(vk::DescriptorType::STORAGE_IMAGE), Some(1000 * frames));
            assert_eq!(of(vk::DescriptorType::UNIFORM_TEXEL_BUFFER), Some(1000 * frames));
            assert_eq!(of(vk::DescriptorType::STORAGE_TEXEL_BUFFER), Some(1000 * frames));
            assert_eq!(of(vk::DescriptorType::SAMPLER), Some(16 * frames));
            let ssbo = 1000 + u32::from(!has_ray_query);
            assert_eq!(of(vk::DescriptorType::STORAGE_BUFFER), Some(ssbo * frames));
            let accel = has_ray_query.then_some(7 * frames);
            assert_eq!(of(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR), accel);
        }
    }
    let saturated = set0_pool_sizes([u32::MAX, u32::MAX, u32::MAX, u32::MAX, 16, 1, u32::MAX], true, 3);
    assert!(saturated.iter().any(|s| s.descriptor_count == u32::MAX));
}

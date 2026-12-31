use super::raw::{
    ClassicChunk, MAX_SET0_SSBO_RANGE, TexelCause, TexelError, floor_set0_ssbo_range,
    remap_texel_format,
};
use super::writes::DescFault;
use crate::resource::TexelRangeFault;
use vesuvite_gpu_abi::ViewWrite;
use super::*;

#[test]
fn resolve_cbv_range_accepts_only_whole_vec4s() {
    assert_eq!(resolve_cbv_range(16, 512 - 16, 64, 16), Ok(64));
    assert_eq!(resolve_cbv_range(48, 512 - 48, 128, 16), Ok(128));
    assert_eq!(resolve_cbv_range(496, 16, 64, 16), Ok(16));
    assert_eq!(resolve_cbv_range(48, 512 - 48, 64, 0), Ok(64));
    assert_eq!(resolve_cbv_range(24, 512 - 24, 32, 16), Err(OffVec4));
}

#[test]
fn stencil_srv_component_mapping_swizzles_g_from_r() {
    let default_stencil =
        decode_component_mapping(ComponentMapping(0), vk::ImageAspectFlags::STENCIL);
    assert_eq!(default_stencil.r, vk::ComponentSwizzle::ZERO);
    assert_eq!(default_stencil.g, vk::ComponentSwizzle::R);
    assert_eq!(default_stencil.b, vk::ComponentSwizzle::ZERO);
    assert_eq!(default_stencil.a, vk::ComponentSwizzle::ONE);

    let identity_stencil =
        decode_component_mapping(ComponentMapping(0x1688), vk::ImageAspectFlags::STENCIL);
    assert_eq!(identity_stencil.r, vk::ComponentSwizzle::ZERO);
    assert_eq!(identity_stencil.g, vk::ComponentSwizzle::R);
    assert_eq!(identity_stencil.b, vk::ComponentSwizzle::ZERO);
    assert_eq!(identity_stencil.a, vk::ComponentSwizzle::ONE);

    let gggg = ComponentMapping(1 | (1 << 3) | (1 << 6) | (1 << 9) | (1 << 12));
    let gggg_stencil = decode_component_mapping(gggg, vk::ImageAspectFlags::STENCIL);
    assert_eq!(gggg_stencil.r, vk::ComponentSwizzle::R);
    assert_eq!(gggg_stencil.g, vk::ComponentSwizzle::R);
    assert_eq!(gggg_stencil.b, vk::ComponentSwizzle::R);
    assert_eq!(gggg_stencil.a, vk::ComponentSwizzle::R);

    let default_color =
        decode_component_mapping(ComponentMapping(0), vk::ImageAspectFlags::COLOR);
    assert_eq!(default_color.r, vk::ComponentSwizzle::IDENTITY);
    assert_eq!(default_color.g, vk::ComponentSwizzle::IDENTITY);
    assert_eq!(default_color.b, vk::ComponentSwizzle::IDENTITY);
    assert_eq!(default_color.a, vk::ComponentSwizzle::IDENTITY);

    let identity_depth =
        decode_component_mapping(ComponentMapping(0x1688), vk::ImageAspectFlags::DEPTH);
    assert_eq!(identity_depth.r, vk::ComponentSwizzle::R);
    assert_eq!(identity_depth.g, vk::ComponentSwizzle::G);
    assert_eq!(identity_depth.b, vk::ComponentSwizzle::B);
    assert_eq!(identity_depth.a, vk::ComponentSwizzle::A);

    let gggg_color = decode_component_mapping(gggg, vk::ImageAspectFlags::COLOR);
    assert_eq!(gggg_color.r, vk::ComponentSwizzle::G);
    assert_eq!(gggg_color.g, vk::ComponentSwizzle::G);
    assert_eq!(gggg_color.b, vk::ComponentSwizzle::G);
    assert_eq!(gggg_color.a, vk::ComponentSwizzle::G);
}

#[test]
fn resolve_uav_view_layers_and_3d_slices_stay_type_3d() {
    assert_eq!(
        resolve_uav_view_layers(vk::ImageViewType::TYPE_3D, 0, 4),
        (vk::ImageViewType::TYPE_3D, 0, 1)
    );
    assert_eq!(
        resolve_uav_view_layers(vk::ImageViewType::TYPE_3D, 2, 4),
        (vk::ImageViewType::TYPE_3D, 0, 1)
    );
    assert_eq!(
        resolve_uav_view_layers(vk::ImageViewType::TYPE_2D_ARRAY, 2, 0),
        (vk::ImageViewType::TYPE_2D_ARRAY, 2, vk::REMAINING_ARRAY_LAYERS)
    );
    assert_eq!(
        resolve_uav_3d_slices(vk::ImageViewType::TYPE_2D_ARRAY, 2, 2, 4, false),
        Ok(None)
    );
    assert_eq!(
        resolve_uav_3d_slices(vk::ImageViewType::TYPE_3D, 0, 4, 4, true),
        Ok(None)
    );
    assert_eq!(
        resolve_uav_3d_slices(vk::ImageViewType::TYPE_3D, 0, 4, 4, false),
        Ok(None)
    );
    assert_eq!(
        resolve_uav_3d_slices(vk::ImageViewType::TYPE_3D, 0, u32::MAX, 4, false),
        Ok(None)
    );
    assert_eq!(
        resolve_uav_3d_slices(vk::ImageViewType::TYPE_3D, 2, 4, 4, true),
        Ok(Some((2, 2)))
    );
    assert_eq!(
        resolve_uav_3d_slices(vk::ImageViewType::TYPE_3D, 1, u32::MAX, 4, true),
        Ok(Some((1, vk::REMAINING_3D_SLICES_EXT)))
    );
    assert!(resolve_uav_3d_slices(vk::ImageViewType::TYPE_3D, 2, 2, 4, false).is_err());
    assert!(resolve_uav_3d_slices(vk::ImageViewType::TYPE_3D, 0, 2, 4, false).is_err());
    assert!(resolve_uav_3d_slices(vk::ImageViewType::TYPE_3D, 4, 1, 4, true).is_err());
    assert!(resolve_uav_3d_slices(vk::ImageViewType::TYPE_3D, 4, 1, 4, false).is_err());
}

#[test]
fn srv_format_emulation_composes_requested_swizzles() {
    use vk::ComponentSwizzle as S;
    let map = |r, g, b, a| vk::ComponentMapping { r, g, b, a };
    let swz = |m: vk::ComponentMapping| (m.r, m.g, m.b, m.a);

    let (fmt, out) = resolve_srv_format_and_swizzle(
        vk::Format::A8_UNORM_KHR,
        DxgiFormat::A8_UNORM,
        false,
        vk::ComponentMapping::default(),
    );
    assert_eq!(fmt, vk::Format::R8_UNORM);
    assert_eq!(swz(out), (S::ZERO, S::ZERO, S::ZERO, S::R));

    let (fmt, out) = resolve_srv_format_and_swizzle(
        vk::Format::A8_UNORM_KHR,
        DxgiFormat::A8_UNORM,
        false,
        map(S::A, S::A, S::A, S::A),
    );
    assert_eq!(fmt, vk::Format::R8_UNORM);
    assert_eq!(swz(out), (S::R, S::R, S::R, S::R));

    let (fmt, out) = resolve_srv_format_and_swizzle(
        vk::Format::A8_UNORM_KHR,
        DxgiFormat::A8_UNORM,
        false,
        map(S::ONE, S::ONE, S::ONE, S::A),
    );
    assert_eq!(fmt, vk::Format::R8_UNORM);
    assert_eq!(swz(out), (S::ONE, S::ONE, S::ONE, S::R));

    let (fmt, out) = resolve_srv_format_and_swizzle(
        vk::Format::A8_UNORM_KHR,
        DxgiFormat::A8_UNORM,
        false,
        map(S::ZERO, S::ZERO, S::ZERO, S::ONE),
    );
    assert_eq!(fmt, vk::Format::R8_UNORM);
    assert_eq!(swz(out), (S::ZERO, S::ZERO, S::ZERO, S::ONE));

    let (fmt, out) = resolve_srv_format_and_swizzle(
        vk::Format::A8_UNORM_KHR,
        DxgiFormat::A8_UNORM,
        true,
        map(S::A, S::A, S::A, S::A),
    );
    assert_eq!(fmt, vk::Format::A8_UNORM_KHR);
    assert_eq!(swz(out), (S::A, S::A, S::A, S::A));

    for dxgi_raw in [88u32, 92, 93] {
        let dxgi = DxgiFormat(dxgi_raw);
        let (fmt, out) = resolve_srv_format_and_swizzle(
            vk::Format::B8G8R8A8_UNORM,
            dxgi,
            true,
            vk::ComponentMapping::default(),
        );
        assert_eq!(fmt, vk::Format::B8G8R8A8_UNORM);
        assert_eq!(swz(out), (S::R, S::G, S::B, S::ONE));

        let (_, out) = resolve_srv_format_and_swizzle(
            vk::Format::B8G8R8A8_UNORM,
            dxgi,
            true,
            map(S::A, S::R, S::G, S::B),
        );
        assert_eq!(swz(out), (S::ONE, S::R, S::G, S::B));

        let (_, out) = resolve_srv_format_and_swizzle(
            vk::Format::B8G8R8A8_UNORM,
            dxgi,
            true,
            map(S::R, S::G, S::B, S::ZERO),
        );
        assert_eq!(swz(out), (S::R, S::G, S::B, S::ZERO));

        let (_, out) = resolve_srv_format_and_swizzle(
            vk::Format::B8G8R8A8_UNORM,
            dxgi,
            true,
            map(S::R, S::G, S::B, S::R),
        );
        assert_eq!(swz(out), (S::R, S::G, S::B, S::R));
    }

    let out = compose_component_mapping(
        map(S::A, S::R, S::G, S::B),
        map(S::IDENTITY, S::IDENTITY, S::IDENTITY, S::ONE),
    );
    assert_eq!(swz(out), (S::ONE, S::R, S::G, S::B));
}

#[test]
fn gpl_static_sampler_stages_are_disjoint() {
    for has_mesh in [false, true] {
        let pre = layouts::pre_rast_static_sampler_stages(has_mesh);
        let frag = layouts::frag_static_sampler_stages();
        assert!((pre & frag).is_empty());
        assert!(pre.contains(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::COMPUTE));
        assert_eq!(pre.contains(vk::ShaderStageFlags::MESH_EXT), has_mesh);
        assert_eq!(frag, vk::ShaderStageFlags::FRAGMENT);
    }
}

#[test]
fn frame_set_count_follows_the_unified_latency_resolution() {
    assert_eq!(requested_frame_set_count(None, false), 2);
    assert_eq!(requested_frame_set_count(Some("1"), false), 2);
    assert_eq!(requested_frame_set_count(Some("2"), false), 3);
    assert_eq!(requested_frame_set_count(Some("5"), false), 3);
    assert_eq!(requested_frame_set_count(Some("bad"), false), 2);
    assert_eq!(requested_frame_set_count(Some("  "), false), 2);
    assert_eq!(
        requested_frame_set_count(None, false),
        vesuvite_gpu_abi::DEFAULT_FRAME_LATENCY + 1
    );
    for lat in [None, Some("0"), Some("1"), Some("2"), Some("9"), Some("bad")] {
        assert_eq!(requested_frame_set_count(lat, true), 1, "serial frames need one set: {lat:?}");
    }
    for lat in 0..=4 {
        let text = lat.to_string();
        for serial in [false, true] {
            assert_eq!(
                requested_frame_set_count(Some(&text), serial),
                (vesuvite_gpu_abi::resolve_frame_latency(Some(&text), serial) + 1).min(3)
            );
        }
    }
}

#[test]
fn frame_latency_zero_is_not_honoured_outside_serial_frames() {
    assert_eq!(requested_frame_set_count(Some("0"), false), 2);
    assert_eq!(requested_frame_set_count(Some("0"), true), 1);
}

#[test]
fn frame_set_count_is_the_host_latency_plus_one() {
    for lat in [None, Some("0"), Some("1"), Some("2"), Some("7")] {
        for serial in [false, true] {
            let host_fl = vesuvite_gpu_abi::resolve_frame_latency(lat, serial);
            assert_eq!(requested_frame_set_count(lat, serial), host_fl + 1, "{lat:?} serial={serial}");
        }
    }
}


#[test]
fn slot_masks_atomic_load_store_and_concurrent_disjoint_updates() {
    let slots = Arc::new(SlotMasks::new(64));
    assert_eq!(slots.load(0), SlotMask::EMPTY);
    assert_eq!(slots.load(999), SlotMask::EMPTY);
    slots.store(999, SlotMask::TLAS);
    assert_eq!(slots.load(999), SlotMask::EMPTY);

    let combo = SlotMask::STORAGE_BUFFER | SlotMask::UNIFORM_TEXEL | SlotMask::TLAS;
    slots.store(7, combo);
    assert_eq!(slots.load(7), combo);
    slots.store(7, SlotMask::EMPTY);
    assert_eq!(slots.load(7), SlotMask::EMPTY);

    let mut threads = Vec::new();
    for t in 0..8usize {
        let slots = Arc::clone(&slots);
        threads.push(std::thread::spawn(move || {
            let mask = match t % 4 {
                0 => SlotMask::SAMPLED_IMAGE,
                1 => SlotMask::STORAGE_IMAGE | SlotMask::SAMPLED_IMAGE,
                2 => SlotMask::STORAGE_BUFFER,
                _ => SlotMask::STORAGE_TEXEL | SlotMask::UNIFORM_TEXEL,
            };
            for iter in 0..200u32 {
                for off in 0..8usize {
                    let idx = t * 8 + off;
                    slots.store(idx, if iter % 2 == 0 { SlotMask::EMPTY } else { mask });
                }
            }
            mask
        }));
    }
    for (t, h) in threads.into_iter().enumerate() {
        let expected = h.join().unwrap();
        for off in 0..8usize {
            assert_eq!(slots.load(t * 8 + off), expected);
        }
    }
}

fn set0_write(binding: u32, elem: u32, src: Set0Src) -> Set0Write {
    Set0Write { binding, elem, src }
}

#[test]
fn classic_chunk_preserves_whole_size_buffer_range_and_texel_view() {
    let set = vk::DescriptorSet::from_raw(0x10);
    let buffer = vk::Buffer::from_raw(0x20);
    let view = vk::BufferView::from_raw(0x30);
    let writes = [
        set0_write(
            BIND_STORAGE_BUFFER,
            5,
            Set0Src::Buffer {
                buffer,
                offset: 64,
                range: vk::WHOLE_SIZE,
                avail: 960,
                addr: 0xdead_0040,
            },
        ),
        set0_write(
            BIND_UNIFORM_TEXEL,
            6,
            Set0Src::Texel {
                view,
                of: None,
                addr: 0xdead_0000,
                range: 512,
                format: vk::Format::R32_UINT,
            },
        ),
        set0_write(
            BIND_STORAGE_TEXEL,
            7,
            Set0Src::Texel {
                view,
                of: None,
                addr: 0,
                range: 0,
                format: vk::Format::R32_UINT,
            },
        ),
    ];
    let mut chunk = ClassicChunk::new();
    let (built, len) = chunk.build(set, &writes);
    assert_eq!(len, 3);
    for (w, src) in built[..len].iter().zip(&writes) {
        assert_eq!(w.dst_set, set);
        assert_eq!(w.dst_binding, src.binding);
        assert_eq!(w.dst_array_element, src.elem);
        assert_eq!(w.descriptor_count, 1);
    }
    assert_eq!(built[0].descriptor_type, vk::DescriptorType::STORAGE_BUFFER);
    let info = unsafe { *built[0].p_buffer_info };
    assert_eq!(info.buffer, buffer);
    assert_eq!(info.offset, 64);
    assert_eq!(info.range, vk::WHOLE_SIZE);
    assert_eq!(
        built[1].descriptor_type,
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER
    );
    assert_eq!(unsafe { *built[1].p_texel_buffer_view }, view);
    assert_eq!(
        built[2].descriptor_type,
        vk::DescriptorType::STORAGE_TEXEL_BUFFER
    );
    assert_eq!(unsafe { *built[2].p_texel_buffer_view }, view);
}

#[test]
fn classic_chunk_images_samplers_and_accel_structs_match_legacy_structs() {
    let set = vk::DescriptorSet::from_raw(0x10);
    let image_view = vk::ImageView::from_raw(0x40);
    let sampler = vk::Sampler::from_raw(0x50);
    let accel = vk::AccelerationStructureKHR::from_raw(0x60);
    let writes = [
        set0_write(
            BIND_SAMPLED_IMAGE,
            1,
            Set0Src::Image {
                view: image_view,
                image_id: None,
            },
        ),
        set0_write(
            BIND_STORAGE_IMAGE,
            2,
            Set0Src::Image {
                view: image_view,
                image_id: None,
            },
        ),
        set0_write(BIND_SAMPLER_HEAP, 3, Set0Src::Sampler(sampler)),
        set0_write(
            BIND_TLAS,
            4,
            Set0Src::Accel {
                handle: accel,
                addr: 0xabc,
            },
        ),
    ];
    let mut chunk = ClassicChunk::new();
    let (built, len) = chunk.build(set, &writes);
    assert_eq!(len, 4);
    assert_eq!(built[0].descriptor_type, vk::DescriptorType::SAMPLED_IMAGE);
    assert_eq!(built[1].descriptor_type, vk::DescriptorType::STORAGE_IMAGE);
    for w in &built[..2] {
        let info = unsafe { *w.p_image_info };
        assert_eq!(info.image_view, image_view);
        assert_eq!(info.image_layout, vk::ImageLayout::GENERAL);
        assert_eq!(info.sampler, vk::Sampler::null());
    }
    assert_eq!(built[2].descriptor_type, vk::DescriptorType::SAMPLER);
    let sampler_info = unsafe { *built[2].p_image_info };
    assert_eq!(sampler_info.sampler, sampler);
    assert_eq!(sampler_info.image_view, vk::ImageView::null());
    assert_eq!(sampler_info.image_layout, vk::ImageLayout::UNDEFINED);
    assert_eq!(
        built[3].descriptor_type,
        vk::DescriptorType::ACCELERATION_STRUCTURE_KHR
    );
    assert_eq!(built[3].descriptor_count, 1);
    let as_write =
        unsafe { *(built[3].p_next as *const vk::WriteDescriptorSetAccelerationStructureKHR) };
    assert_eq!(
        as_write.s_type,
        vk::StructureType::WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR
    );
    assert_eq!(as_write.acceleration_structure_count, 1);
    assert_eq!(unsafe { *as_write.p_acceleration_structures }, accel);
}

#[test]
fn set0_ssbo_range_is_explicit_capped_and_whole_dwords() {
    assert_eq!(floor_set0_ssbo_range(vk::WHOLE_SIZE, 1000, 64, 0), Some(936));
    assert_eq!(floor_set0_ssbo_range(256, 1000, 64, 0), Some(256));
    assert_eq!(floor_set0_ssbo_range(2000, 1000, 64, 0), Some(936));
    assert_eq!(floor_set0_ssbo_range(vk::WHOLE_SIZE, 1000, 64, 128), Some(128));
    assert_eq!(floor_set0_ssbo_range(vk::WHOLE_SIZE, 1000, 2000, 0), None);
    for avail in [5, 6, 7] {
        assert_eq!(floor_set0_ssbo_range(vk::WHOLE_SIZE, avail, 0, 0), Some(4), "avail {avail}");
        assert_eq!(floor_set0_ssbo_range(vk::WHOLE_SIZE, 64 + avail, 64, 0), Some(4), "avail {avail} at 64");
    }
    for small in [0, 1, 2, 3] {
        assert_eq!(floor_set0_ssbo_range(vk::WHOLE_SIZE, small, 0, 0), None, "avail {small}");
        assert_eq!(floor_set0_ssbo_range(small, 1000, 0, 0), None, "range {small}");
    }
}

#[test]
fn set0_ssbo_range_caps_below_the_d3_sentinel() {
    assert_eq!(MAX_SET0_SSBO_RANGE, u64::from(vesuvite_shader::D3_OOB_SENTINEL_DWORD) * 4);
    assert!((MAX_SET0_SSBO_RANGE / 4 + u64::from(vesuvite_shader::D3_WINDOW_WORDS)) * 4 <= 1 << 32);
    for range in [u64::MAX, vk::WHOLE_SIZE, 1 << 40] {
        assert_eq!(floor_set0_ssbo_range(range, 1 << 40, 0, 0xFFFF_FFFF), Some(MAX_SET0_SSBO_RANGE));
        assert_eq!(floor_set0_ssbo_range(range, 1 << 40, 0, 0), Some(MAX_SET0_SSBO_RANGE));
    }
    assert_eq!(floor_set0_ssbo_range(vk::WHOLE_SIZE, 1 << 20, 0, 1023), Some(1020));
    assert_eq!(floor_set0_ssbo_range(4096, 1 << 20, 0, 1 << 27), Some(4096));
}

#[test]
fn storage_view_range_floors_the_logical_width_not_the_allocation() {
    let vk_size = |width: u64| width.next_multiple_of(4);
    let (offset, range) = storage_view_range(6, 0, 0, 4, 16, 0);
    assert_eq!((offset, range), (0, Some(4)), "width 6 (vk_size {}) exposes no padding", vk_size(6));
    assert_eq!(storage_view_range(3, 0, 0, 4, 16, 0), (0, None), "width 3 (vk_size {}) binds null", vk_size(3));
    assert_eq!(storage_view_range(7, 0, 2, 4, 16, 0), (0, Some(4)));
    assert_eq!(storage_view_range(1000, 70, 0, 4, 16, 0), (64, Some(936)));
    assert_eq!(storage_view_range(1000, 70, 3, 4, 16, 0), (64, Some(16)), "delta 6 + 12 bytes floors to 16");
    assert_eq!(storage_view_range(1000, 1000, 0, 4, 1, 0), (1000, None));
    assert_eq!(storage_view_range(1 << 33, 0, 0, 4, 16, 0), (0, Some(MAX_SET0_SSBO_RANGE)));
    assert_eq!(storage_view_range(1 << 20, 0, 0, 4, 16, 1023), (0, Some(1020)));
    for width in [0, 1, 2, 3] {
        assert_eq!(storage_view_range(width, 0, 0, 4, 16, 0).1, None, "width {width}");
    }
    for width in [5, 6, 7] {
        assert_eq!(storage_view_range(width, 0, 0, 4, 16, 0).1, Some(4), "width {width}");
    }
    let (offset, range) = storage_view_range(1000, 64, 0, 4, 16, 0);
    assert_eq!(range, floor_set0_ssbo_range(vk::WHOLE_SIZE, 1000, offset, 0), "one shared floor");
}

#[test]
fn constants_over_two_buffers_at_one_address_get_the_one_that_holds_them() {
    const AT: u64 = 0x1_4000_0000;
    for (short, long) in [(1, 2), (2, 1)] {
        let (buffer, offset, left) = crate::resource::range_among(&[(AT, short, 1024), (AT, long, 65_536)], AT + 256, 4096).expect("the long one");
        assert_eq!((buffer, offset, left), (vk::Buffer::from_raw(long), 256, 65_536 - 256));
        assert_eq!(cbv_ssbo_range(offset, left, 4096, 16, 0), Ok(Some((256, 4096))), "all of it, not the 768 bytes of the short one");
    }
}

#[test]
fn a_cbv_that_does_not_cover_whole_vec4s_is_refused_not_moved() {
    let place = |offset: u64, max_range: u64, size: u32| cbv_ssbo_range(offset, max_range, size, 16, 0);
    assert_eq!(place(16, 512 - 16, 64), Ok(Some((16, 64))));
    assert_eq!(place(496, 16, 256), Ok(Some((496, 16))), "clipped to the buffer on a vec4");
    assert_eq!(place(512, 0, 256), Ok(None), "no byte left is a null view");
    for (offset, max_range, size) in [(24, 488, 32), (8, 504, 256), (4, 508, 16), (0, 6, 256), (0, 100, 256), (0, 512, 30), (0, 512, 2)] {
        assert_eq!(place(offset, max_range, size), Err(OffVec4), "offset {offset} of {max_range}, size {size}");
    }
    assert_eq!(cbv_ssbo_range(16, 512, 64, 4, 0), Ok(Some((16, 64))), "RADV aligns storage buffers on 4 bytes");
    assert_eq!(cbv_ssbo_range(8, 512, 64, 4, 0), Err(OffVec4), "the shader still fetches vec4s there");
    assert_eq!(cbv_ssbo_range(16, 512, 64, 64, 0), Err(OffVec4), "a device that needs more is refused, not rounded down");
    assert_eq!(cbv_ssbo_range(0, 1 << 20, 4096, 16, 1023), Err(OffVec4), "a device cap inside a vec4");
}

#[test]
fn refused_and_empty_cbvs_plan_as_null_views_with_their_own_status() {
    use super::writes::{CbvPlan, plan_cbv_write};
    let desc = |size_in_bytes| CbvDesc { buffer_location: 0x1000, size_in_bytes };
    let plan = |size: u32, max_range: u64| plan_cbv_write(3, 8, &desc(size), || Some(cbv_ssbo_range(0, max_range, size, 16, 0))).floored();
    for (size, max_range) in [(1, 512), (6, 512), (256, 3), (256, 20)] {
        let got = plan(size, max_range);
        assert_eq!((got, got.status()), (CbvPlan::OffVec4, ViewWrite::Failed(vesuvite_gpu_abi::ViewFault::CbvUnresolved)), "size {size} max_range {max_range}");
    }
    assert_eq!((plan(256, 0), plan(256, 0).status()), (CbvPlan::Null, ViewWrite::Null));
    assert_eq!((plan(64, 512), plan(64, 512).status()), (CbvPlan::Live((0, 64)), ViewWrite::Written));
    let unresolved = plan_cbv_write(3, 8, &desc(64), || None::<Result<Option<()>, OffVec4>>).floored();
    assert_eq!(unresolved, CbvPlan::Unresolved);
    let overflow = plan_cbv_write(8, 8, &desc(64), || Some(Ok(Some(())))).floored();
    assert_eq!(overflow, CbvPlan::Overflow);
}

#[test]
fn a8_texel_views_are_r8_without_maintenance5() {
    assert_eq!(remap_texel_format(vk::Format::A8_UNORM_KHR, false), vk::Format::R8_UNORM);
    assert_eq!(remap_texel_format(vk::Format::A8_UNORM_KHR, true), vk::Format::A8_UNORM_KHR);
    assert_eq!(remap_texel_format(vk::Format::R32_UINT, false), vk::Format::R32_UINT);
}

#[test]
fn a_refused_texel_start_is_a_fault_of_its_own_with_address_and_format() {
    let error = |cause| TexelError { address: 0x2aad_1dd3, format: vk::Format::R16_UINT, cause };
    let start = error(TexelCause::Range(TexelRangeFault::Start { offset: 0x1dd3, step: 2 }));
    assert_eq!(start.why(), DescFault::TexelStartRefused);
    let text = start.to_string();
    assert!(text.contains("0x2aad1dd3") && text.contains("R16_UINT") && text.contains("multiple of 2"), "{text}");
    let none = error(TexelCause::Range(TexelRangeFault::NoElement { offset: 0, bytes: 1, texel: 2 }));
    let driver = error(TexelCause::View(BackendError::InvalidHandle("buffer")));
    assert_eq!([none.why(), driver.why()], [DescFault::BufferViewFailed; 2]);
}

#[test]
fn uav_image_sampled_twin_failure_notes_failure_and_returns_failed() {
    use vesuvite_gpu_abi::{ViewFault, ViewWrite};
    use super::writes::{UavImageViewFailure, apply_uav_image_views};

    let image = ImageId::from_parts(0x41, 1);
    let storage_view = vk::ImageView::from_raw(0x100);
    let sampled_view = vk::ImageView::from_raw(0x200);

    let mut updated = false;
    let mut failure = None;
    let status = apply_uav_image_views(
        7,
        image,
        true,
        || Ok(storage_view),
        || Err("sampled twin failed"),
        |_| {
            updated = true;
            ViewWrite::Written
        },
        |err| {
            failure = Some(err);
            DescFault::ImageViewFailed.failed()
        },
    );
    assert_eq!(status, ViewWrite::Failed(ViewFault::ViewCreateFailed));
    assert!(!updated);
    assert_eq!(failure, Some(UavImageViewFailure::SampledTwin("sampled twin failed")));

    let mut updated_bindings = Vec::new();
    let status = apply_uav_image_views::<&str>(
        8,
        image,
        false,
        || Ok(storage_view),
        || panic!("sampled twin must not be attempted without SAMPLED usage"),
        |writes| {
            updated_bindings = writes.iter().map(|w| w.binding).collect();
            ViewWrite::Written
        },
        |err| panic!("unexpected failure: {err:?}"),
    );
    assert_eq!(status, ViewWrite::Written);
    assert_eq!(updated_bindings, vec![BIND_STORAGE_IMAGE]);

    let mut both_bindings = Vec::new();
    let status = apply_uav_image_views::<&str>(
        9,
        image,
        true,
        || Ok(storage_view),
        || Ok(sampled_view),
        |writes| {
            both_bindings = writes.iter().map(|w| w.binding).collect();
            ViewWrite::Failed(ViewFault::SlotOutOfRange)
        },
        |err| panic!("unexpected failure: {err:?}"),
    );
    assert_eq!(status, ViewWrite::Failed(ViewFault::SlotOutOfRange), "what the set says of the write is the answer");
    assert_eq!(both_bindings, vec![BIND_STORAGE_IMAGE, BIND_SAMPLED_IMAGE]);

    let mut storage_fail = None;
    let status = apply_uav_image_views(
        10,
        image,
        true,
        || Err("storage failed"),
        || panic!("sampled twin must not run after storage view failure"),
        |_| panic!("update must not run on storage view failure"),
        |err| {
            storage_fail = Some(err);
            DescFault::ImageViewFailed.failed()
        },
    );
    assert_eq!(status, ViewWrite::Failed(ViewFault::ViewCreateFailed));
    assert_eq!(storage_fail, Some(UavImageViewFailure::Storage("storage failed")));
}

#[test]
fn tlas_null_follows_ray_query_and_robustness() {
    use super::nulls::{NullTlas, null_tlas};
    assert_eq!(null_tlas(true, true, 8, 7), NullTlas::Accel);
    assert_eq!(null_tlas(true, true, 8, 8), NullTlas::Absent);
    assert_eq!(null_tlas(true, false, 8, 0), NullTlas::Absent);
    assert_eq!(null_tlas(false, false, 1, 0), NullTlas::Buffer);
    assert_eq!(null_tlas(false, true, 1, 3), NullTlas::Absent);
}

fn narrow_typed_view(sources: &NullSources, is_storage: bool) -> Vec<Set0Write> {
    let max = 1 << 27;
    let (aligned, range) = storage_view_range(1, 0, 1, 1, 64, max);
    assert_eq!(range, None, "a 1-byte R8 view floors away its SSBO companion");
    let texel = Set0Src::Texel {
        view: vk::BufferView::from_raw(0x30),
        of: None,
        addr: 0xdead_0000,
        range: 1,
        format: vk::Format::R8_UNORM,
    };
    let ssbo = super::raw::ssbo_src(vk::Buffer::from_raw(0x20), 0xdead_0000, 4, aligned, range.unwrap_or(0), max, sources.buffer(max));
    let (writes, len) = super::writes::typed_view_writes(7, texel, is_storage, ssbo);
    writes[..len].to_vec()
}

fn null_sources() -> [NullSources; 2] {
    [
        NullSources::Descriptor,
        NullSources::Backed(NullResources {
            buffer_id: BufferId::from_parts(7, 1),
            buffer: vk::Buffer::from_raw(0xB0F),
            buffer_va: 0x1_0000,
            buffer_view: vk::BufferView::from_raw(0xB1E),
            image_id: ImageId::from_parts(8, 1),
            image_view: vk::ImageView::from_raw(0x1A6E),
        }),
    ]
}

#[test]
fn narrow_typed_views_overwrite_the_ssbo_companion_with_null() {
    use super::encode::{DescPayload, descriptor_payload};
    for sources in null_sources() {
        let (null_buffer, null_addr, null_range) = match sources {
            NullSources::Descriptor => (vk::Buffer::null(), 0, vk::WHOLE_SIZE),
            NullSources::Backed(ref res) => (res.buffer, res.buffer_va, NULL_BUFFER_SIZE),
        };
        for is_storage in [false, true] {
            let view = narrow_typed_view(&sources, is_storage);
            let want: &[u32] = if is_storage { &[BIND_STORAGE_TEXEL, BIND_UNIFORM_TEXEL, BIND_STORAGE_BUFFER] } else { &[BIND_UNIFORM_TEXEL, BIND_STORAGE_BUFFER] };
            assert_eq!(view.iter().map(|w| w.binding).collect::<Vec<_>>(), want);
            let ssbo = view.iter().find(|w| w.binding == BIND_STORAGE_BUFFER).expect("SSBO companion is always written");
            assert_eq!(ssbo.elem, 7);

            let mut chunk = ClassicChunk::new();
            let (built, len) = chunk.build(vk::DescriptorSet::from_raw(0x10), &view);
            let at = view.iter().position(|w| w.binding == BIND_STORAGE_BUFFER).unwrap();
            assert!(at < len);
            assert_eq!(built[at].descriptor_type, vk::DescriptorType::STORAGE_BUFFER);
            let info = unsafe { *built[at].p_buffer_info };
            assert_eq!((info.buffer, info.offset, info.range), (null_buffer, 0, null_range), "classic writes the null buffer");

            let null_desc = matches!(sources, NullSources::Descriptor);
            match descriptor_payload(vk::DescriptorType::STORAGE_BUFFER, &ssbo.src, null_desc, 64) {
                DescPayload::StorageBuffer(a) => {
                    assert_eq!((a.address, a.range), (null_addr, null_range), "descbuf encodes the null buffer");
                }
                other => panic!("unexpected payload {other:?}"),
            }
        }
    }
}

#[test]
fn wide_typed_views_keep_a_floored_live_ssbo_companion() {
    let sources = NullSources::Descriptor;
    let max = 1 << 27;
    let (aligned, range) = storage_view_range(7, 0, 7, 1, 64, max);
    let ssbo = super::raw::ssbo_src(vk::Buffer::from_raw(0x20), 0xdead_0000, 8, aligned, range.unwrap_or(0), max, sources.buffer(max));
    let texel = Set0Src::Texel { view: vk::BufferView::from_raw(0x30), of: None, addr: 0xdead_0000, range: 7, format: vk::Format::R8_UNORM };
    let (view, len) = super::writes::typed_view_writes(7, texel, true, ssbo);
    assert_eq!(len, 3);
    let ssbo = view[2];
    assert_eq!(ssbo.binding, BIND_STORAGE_BUFFER);
    match ssbo.src {
        Set0Src::Buffer { range, addr, .. } => assert_eq!((range, addr), (4, 0xdead_0000), "width 7 floors to 4, never vk_size 8"),
        other => panic!("expected a live buffer, got {other:?}"),
    }
}

use super::*;

#[test]
fn view_cache_deduplicates_concurrent_creation_outside_lock() {
    use std::sync::{Barrier, Condvar};
    use std::thread;

    let cache = Arc::new(ViewCache::<u32, u64>::new());
    let barrier = Arc::new(Barrier::new(2));
    let destroyed = Arc::new(Mutex::new(Vec::new()));

    let spawn_creator = |val: u64| {
        let cache = Arc::clone(&cache);
        let barrier = Arc::clone(&barrier);
        let destroyed = Arc::clone(&destroyed);
        thread::spawn(move || {
            cache
                .get_or_create(
                    42,
                    "image",
                    || {
                        barrier.wait();
                        Ok(val)
                    },
                    |dup| destroyed.lock().unwrap().push(dup),
                )
                .expect("view creation should succeed")
        })
    };

    let t1 = spawn_creator(100);
    let t2 = spawn_creator(101);
    let v1 = t1.join().unwrap();
    let v2 = t2.join().unwrap();
    assert_eq!(v1, v2);
    assert!(v1 == 100 || v1 == 101);
    {
        let d = destroyed.lock().unwrap();
        assert_eq!(d.len(), 1);
        assert_ne!(d[0], v1);
    }
    cache.destroy_all(|v| destroyed.lock().unwrap().push(v));
    let mut all = destroyed.lock().unwrap().clone();
    all.sort_unstable();
    assert_eq!(all, vec![100, 101]);

    let gate = Arc::new((Mutex::new((false, false, false)), Condvar::new()));
    let destroy_done = Arc::new(AtomicBool::new(false));
    let cache2 = Arc::new(ViewCache::<u32, u64>::new());
    let destroyed2 = Arc::new(Mutex::new(Vec::new()));

    let t_create = {
        let cache2 = Arc::clone(&cache2);
        let gate = Arc::clone(&gate);
        let destroyed2 = Arc::clone(&destroyed2);
        thread::spawn(move || {
            cache2.get_or_create(
                7,
                "image",
                || {
                    let mut st = gate.0.lock().unwrap();
                    st.0 = true;
                    gate.1.notify_all();
                    while !st.2 {
                        st = gate.1.wait(st).unwrap();
                    }
                    Ok(55)
                },
                |dup| destroyed2.lock().unwrap().push(dup),
            )
        })
    };

    {
        let mut st = gate.0.lock().unwrap();
        while !st.0 {
            st = gate.1.wait(st).unwrap();
        }
    }

    let t_destroy = {
        let cache2 = Arc::clone(&cache2);
        let gate = Arc::clone(&gate);
        let destroyed2 = Arc::clone(&destroyed2);
        let destroy_done = Arc::clone(&destroy_done);
        thread::spawn(move || {
            {
                let mut st = gate.0.lock().unwrap();
                st.1 = true;
                gate.1.notify_all();
            }
            cache2.destroy_all(|v| destroyed2.lock().unwrap().push(v));
            destroy_done.store(true, Ordering::Release);
        })
    };

    {
        let mut st = gate.0.lock().unwrap();
        while !st.1 {
            st = gate.1.wait(st).unwrap();
        }
        assert!(!destroy_done.load(Ordering::Acquire));
        st.2 = true;
        gate.1.notify_all();
    }

    assert_eq!(t_create.join().unwrap().unwrap(), 55);
    t_destroy.join().unwrap();
    assert!(destroy_done.load(Ordering::Acquire));
    assert_eq!(*destroyed2.lock().unwrap(), vec![55]);
    let post = cache2.get_or_create(
        8,
        "image",
        || panic!("must not invoke create after destroy_all"),
        |_| {},
    );
    assert!(matches!(post, Err(BackendError::InvalidHandle("image"))));
}

#[test]
fn upload_card_skips_gpu_zero_init_and_unmapped_rt_pool() {
    assert!(buffer_uses_rt_pool(
        MemoryKind::Card,
        MemoryPool::RayTracing,
        11,
        4096
    ));
    assert!(!buffer_uses_rt_pool(
        MemoryKind::UploadCard,
        MemoryPool::RayTracing,
        11,
        4096
    ));
    assert!(buffer_needs_gpu_zero_init(
        MemoryKind::Card,
        true,
        4096,
        false,
        MemoryPool::Copies
    ));
    assert!(!buffer_needs_gpu_zero_init(
        MemoryKind::UploadCard,
        true,
        4096,
        false,
        MemoryPool::Upload
    ));
    assert!(!buffer_needs_gpu_zero_init(
        MemoryKind::CardMapped,
        true,
        4096,
        false,
        MemoryPool::Copies
    ));
}

#[test]
fn image_view_min_lod_guards_feature_usage_finiteness_and_mip_range() {
    use super::store_vk::{resolve_image_view_min_lod, with_image_view_min_lod};
    let sampled = vk::ImageUsageFlags::SAMPLED;
    let rem = vk::REMAINING_MIP_LEVELS;

    assert_eq!(resolve_image_view_min_lod(false, sampled, 8, 0, rem, 2.5), None);
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 0, rem, 0.0), None);
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 0, rem, -0.0), None);
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 0, rem, -1.5), None);
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 0, rem, f32::NAN), None);
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 0, rem, f32::INFINITY), None);
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 0, rem, f32::NEG_INFINITY), None);

    assert_eq!(resolve_image_view_min_lod(true, vk::ImageUsageFlags::STORAGE, 8, 0, rem, 2.0), None);
    assert_eq!(
        resolve_image_view_min_lod(true, sampled | vk::ImageUsageFlags::INPUT_ATTACHMENT, 8, 0, rem, 2.0),
        None
    );

    assert_eq!(resolve_image_view_min_lod(true, sampled, 1, 0, rem, 0.5), None);
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 0, 1, 0.5), None);
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 7, rem, 0.5), None);
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 9, rem, 0.5), None);

    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 0, rem, 2.25), Some(2.25));
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 0, rem, 99.0), Some(7.0));
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 2, 2, 1.5), None);
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 2, 2, 2.0), None);
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 2, 2, 3.0), Some(3.0));
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 2, 2, 5.0), Some(3.0));
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 2, 4, 3.5), Some(3.5));
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 2, 4, 6.0), Some(5.0));
    assert_eq!(resolve_image_view_min_lod(true, sampled, 8, 5, 10, 10.0), Some(7.0));

    let mut min_lod_info = vk::ImageViewMinLodCreateInfoEXT::default();
    let unchained = with_image_view_min_lod(vk::ImageViewCreateInfo::default(), &mut min_lod_info, None);
    assert!(unchained.p_next.is_null());

    let mut min_lod_info = vk::ImageViewMinLodCreateInfoEXT::default();
    let chained = with_image_view_min_lod(vk::ImageViewCreateInfo::default(), &mut min_lod_info, Some(2.5));
    assert!(!chained.p_next.is_null());
    let next = unsafe { &*chained.p_next.cast::<vk::ImageViewMinLodCreateInfoEXT<'_>>() };
    assert_eq!(next.s_type, vk::StructureType::IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT);
    assert_eq!(next.min_lod, 2.5);
}

#[test]
fn image_view_key_distinguishes_min_lod_in_view_cache() {
    use ash::vk::Handle as _;
    let base = ImageViewKey {
        view_type: vk::ImageViewType::TYPE_2D.as_raw(),
        format: vk::Format::R8G8B8A8_UNORM.as_raw(),
        aspect: vk::ImageAspectFlags::COLOR.as_raw(),
        base_mip: 0,
        mip_count: vk::REMAINING_MIP_LEVELS,
        base_layer: 0,
        layer_count: 1,
        slice_offset: 0,
        slice_count: 0,
        swizzle: [0; 4],
        usage: vk::ImageUsageFlags::SAMPLED,
        min_lod_bits: 0,
    };
    let clamped = ImageViewKey { min_lod_bits: 2.0f32.to_bits(), ..base };
    assert_ne!(base, clamped);
    let cache = ViewCache::<ImageViewKey, vk::ImageView>::new();
    let v0 = cache
        .get_or_create(base, "image", || Ok(vk::ImageView::from_raw(10)), |_| {})
        .unwrap();
    let v1 = cache
        .get_or_create(clamped, "image", || Ok(vk::ImageView::from_raw(20)), |_| {})
        .unwrap();
    assert_ne!(v0, v1);
    assert_eq!(cache.get_cached(&base), Some(vk::ImageView::from_raw(10)));
    assert_eq!(cache.get_cached(&clamped), Some(vk::ImageView::from_raw(20)));
}

#[test]
fn copyable_footprints_matches_rebased_3d_depths_and_preserves_2d_array_slices() {
    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;
    use vesuvite_gpu_abi::HostBackend;

    let make_desc = |dimension: u32, width: u64, height: u32, depth_or_array_size: u16, mip_levels: u16| ResourceDesc {
        dimension,
        alignment: 0,
        width,
        height,
        depth_or_array_size,
        mip_levels,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        layout: 0,
        flags: 0,
    };

    let full_3d = make_desc(DIM_TEXTURE3D, 64, 32, 16, 6);
    let rebased_3d = make_desc(DIM_TEXTURE3D, 16, 8, 4, 4);
    let rebased_2d_array = make_desc(DIM_TEXTURE2D, 16, 8, 6, 3);

    assert_eq!(vesuvite_gpu_abi::ImageShape::of(&full_3d, false).subresources(), 6);
    assert_eq!(vesuvite_gpu_abi::ImageShape::of(&rebased_3d, false).subresources(), 4);
    assert_eq!(vesuvite_gpu_abi::ImageShape::of(&rebased_2d_array, false).subresources(), 18);

    let Some(backend) = crate::device_gate::require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };

    let mut full_tail = [PlacedSubresourceFootprint::default(); 4];
    let full_tail_bytes = backend.copyable_footprints(&full_3d, 2, 4, 0, &mut full_tail);

    let mut rebased_fps = [PlacedSubresourceFootprint::default(); 4];
    let rebased_bytes = backend.copyable_footprints(&rebased_3d, 0, 4, 0, &mut rebased_fps);

    let rebased_depths: Vec<u32> = rebased_fps.iter().map(|f| f.footprint.depth).collect();
    assert_eq!(rebased_depths, vec![4, 2, 1, 1]);
    assert_eq!(rebased_bytes, full_tail_bytes);
    for (rebased, full) in rebased_fps.iter().zip(full_tail.iter()) {
        assert_eq!(rebased.offset, full.offset);
        assert_eq!(rebased.footprint.format, full.footprint.format);
        assert_eq!(rebased.footprint.width, full.footprint.width);
        assert_eq!(rebased.footprint.height, full.footprint.height);
        assert_eq!(rebased.footprint.depth, full.footprint.depth);
        assert_eq!(rebased.footprint.row_pitch, full.footprint.row_pitch);
    }

    let mut array_fps = vec![PlacedSubresourceFootprint::default(); 18];
    let array_bytes = backend.copyable_footprints(&rebased_2d_array, 0, 18, 0, &mut array_fps);
    assert!(array_bytes > 0);
    for mip in 0..3u32 {
        let mut slices_for_mip = 0u32;
        for slice in 0..6u32 {
            let fp = &array_fps[(slice * 3 + mip) as usize].footprint;
            assert_eq!(fp.width, (16 >> mip).max(1));
            assert_eq!(fp.height, (8 >> mip).max(1));
            assert_eq!(fp.depth, 1);
            slices_for_mip += 1;
        }
        assert_eq!(slices_for_mip, 6);
    }
}

#[test]
fn t4a_5b_vk_host_copyable_footprints_ds_golden() {
    use super::store_vk::copyable_footprints_for_vk_format;

    let mk = |format: DxgiFormat| ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: 150,
        height: 19,
        depth_or_array_size: 2,
        mip_levels: 3,
        format,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        layout: 0,
        flags: FLAG_ALLOW_DEPTH_STENCIL,
    };
    let fp = |offset: u64, format: DxgiFormat, width: u32, height: u32, row_pitch: u32| {
        PlacedSubresourceFootprint {
            offset,
            footprint: SubresourceFootprint {
                format,
                width,
                height,
                depth: 1,
                row_pitch,
            },
        }
    };

    let want_d32s8_or_d24s8 = [
        fp(0, DxgiFormat::R32_TYPELESS, 150, 19, 768),
        fp(14_848, DxgiFormat::R32_TYPELESS, 75, 9, 512),
        fp(19_456, DxgiFormat::R32_TYPELESS, 37, 4, 256),
        fp(20_480, DxgiFormat::R32_TYPELESS, 150, 19, 768),
        fp(35_328, DxgiFormat::R32_TYPELESS, 75, 9, 512),
        fp(39_936, DxgiFormat::R32_TYPELESS, 37, 4, 256),
        fp(40_960, DxgiFormat::R8_TYPELESS, 150, 19, 256),
        fp(46_080, DxgiFormat::R8_TYPELESS, 75, 9, 256),
        fp(48_640, DxgiFormat::R8_TYPELESS, 37, 4, 256),
        fp(49_664, DxgiFormat::R8_TYPELESS, 150, 19, 256),
        fp(54_784, DxgiFormat::R8_TYPELESS, 75, 9, 256),
        fp(57_344, DxgiFormat::R8_TYPELESS, 37, 4, 256),
    ];
    for (dxgi, vk_fmt) in [
        (DxgiFormat::D32_FLOAT_S8X24_UINT, vk::Format::D32_SFLOAT_S8_UINT),
        (DxgiFormat::D24_UNORM_S8_UINT, vk::Format::D24_UNORM_S8_UINT),
    ] {
        let mut out = [PlacedSubresourceFootprint::default(); 12];
        let total = copyable_footprints_for_vk_format(&mk(dxgi), vk_fmt, 0, 12, 0, &mut out);
        assert_eq!(total, 58_368, "{:?}", vk_fmt);
        assert_eq!(out, want_d32s8_or_d24s8, "{:?}", vk_fmt);
    }

    let want_d16s8 = [
        fp(0, DxgiFormat::R16_TYPELESS, 150, 19, 512),
        fp(9_728, DxgiFormat::R16_TYPELESS, 75, 9, 256),
        fp(12_288, DxgiFormat::R16_TYPELESS, 37, 4, 256),
        fp(13_312, DxgiFormat::R16_TYPELESS, 150, 19, 512),
        fp(23_040, DxgiFormat::R16_TYPELESS, 75, 9, 256),
        fp(25_600, DxgiFormat::R16_TYPELESS, 37, 4, 256),
        fp(26_624, DxgiFormat::R8_TYPELESS, 150, 19, 256),
        fp(31_744, DxgiFormat::R8_TYPELESS, 75, 9, 256),
        fp(34_304, DxgiFormat::R8_TYPELESS, 37, 4, 256),
        fp(35_328, DxgiFormat::R8_TYPELESS, 150, 19, 256),
        fp(40_448, DxgiFormat::R8_TYPELESS, 75, 9, 256),
        fp(43_008, DxgiFormat::R8_TYPELESS, 37, 4, 256),
    ];
    let mut out_d16s8 = [PlacedSubresourceFootprint::default(); 12];
    let total_d16s8 = copyable_footprints_for_vk_format(
        &mk(DxgiFormat(118)),
        vk::Format::D16_UNORM_S8_UINT,
        0,
        12,
        0,
        &mut out_d16s8,
    );
    assert_eq!(total_d16s8, 44_032);
    assert_eq!(out_d16s8, want_d16s8);

    let mut out_d32 = [PlacedSubresourceFootprint::default(); 6];
    let total_d32 = copyable_footprints_for_vk_format(
        &mk(DxgiFormat::D32_FLOAT),
        vk::Format::D32_SFLOAT,
        0,
        6,
        0,
        &mut out_d32,
    );
    assert_eq!(total_d32, 40_960);
    assert_eq!(out_d32, want_d32s8_or_d24s8[..6]);

    let mut out_d16 = [PlacedSubresourceFootprint::default(); 6];
    let total_d16 = copyable_footprints_for_vk_format(
        &mk(DxgiFormat::D16_UNORM),
        vk::Format::D16_UNORM,
        0,
        6,
        0,
        &mut out_d16,
    );
    assert_eq!(total_d16, 26_624);
    assert_eq!(out_d16, want_d16s8[..6]);
}

#[test]
fn t4a_5b_host_storage_bytes_golden() {
    use super::store_vk::{host_storage_bytes, host_storage_bytes_for_vk_format};

    let tex64 = |format: DxgiFormat, samples: u32| ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_desc: SampleDesc { count: samples, quality: 0 },
        layout: 0,
        flags: FLAG_ALLOW_DEPTH_STENCIL,
    };

    assert_eq!(
        host_storage_bytes_for_vk_format(
            &tex64(DxgiFormat::D32_FLOAT_S8X24_UINT, 1),
            vk::Format::D32_SFLOAT_S8_UINT
        ),
        64 * 64 * (4 + 1)
    );
    assert_eq!(
        host_storage_bytes_for_vk_format(
            &tex64(DxgiFormat::D24_UNORM_S8_UINT, 1),
            vk::Format::D24_UNORM_S8_UINT
        ),
        64 * 64 * (4 + 1)
    );
    assert_eq!(
        host_storage_bytes_for_vk_format(
            &tex64(DxgiFormat(118), 1),
            vk::Format::D16_UNORM_S8_UINT
        ),
        64 * 64 * (2 + 1)
    );
    assert_eq!(
        host_storage_bytes_for_vk_format(&tex64(DxgiFormat::D32_FLOAT, 1), vk::Format::D32_SFLOAT),
        64 * 64 * 4
    );
    assert_eq!(
        host_storage_bytes_for_vk_format(&tex64(DxgiFormat::D16_UNORM, 1), vk::Format::D16_UNORM),
        64 * 64 * 2
    );
    assert_eq!(
        host_storage_bytes_for_vk_format(&tex64(DxgiFormat(191), 1), vk::Format::D24_UNORM_S8_UINT),
        64 * 64 * (4 + 1)
    );
    assert_eq!(
        host_storage_bytes_for_vk_format(&tex64(DxgiFormat(191), 1), vk::Format::D32_SFLOAT_S8_UINT),
        64 * 64 * (4 + 1)
    );
    assert_eq!(
        host_storage_bytes_for_vk_format(&tex64(DxgiFormat::D32_FLOAT_S8X24_UINT, 4), vk::Format::D32_SFLOAT_S8_UINT),
        64 * 64 * (4 + 1) * 4
    );
    assert_eq!(
        host_storage_bytes_for_vk_format(&tex64(DxgiFormat::BC7_UNORM, 1), vk::Format::BC7_UNORM_BLOCK),
        16 * 16 * 16
    );

    let mip_array = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: 150,
        height: 19,
        depth_or_array_size: 2,
        mip_levels: 3,
        format: DxgiFormat::D32_FLOAT_S8X24_UINT,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        layout: 0,
        flags: FLAG_ALLOW_DEPTH_STENCIL,
    };
    assert_eq!(
        host_storage_bytes_for_vk_format(&mip_array, vk::Format::D32_SFLOAT_S8_UINT),
        36_730
    );
    assert_eq!(
        host_storage_bytes_for_vk_format(&mip_array, vk::Format::D24_UNORM_S8_UINT),
        36_730
    );
    assert_eq!(
        host_storage_bytes_for_vk_format(&mip_array, vk::Format::D16_UNORM_S8_UINT),
        22_038
    );
    assert_eq!(
        host_storage_bytes_for_vk_format(&mip_array, vk::Format::D32_SFLOAT),
        29_384
    );
    assert_eq!(
        host_storage_bytes_for_vk_format(&mip_array, vk::Format::D16_UNORM),
        14_692
    );
    assert_eq!(host_storage_bytes(&mip_array), 36_730);
    assert_eq!(host_storage_bytes(&buffer_resource_desc(4096, false)), 4096);
}

#[test]
fn vk_image_entry_shape_and_is_depth_dxgi_parity() {
    use vesuvite_gpu_abi::{HostAspects, ImageShape};

    for i in 0..=255u32 {
        let want = matches!(i, 19..=22 | 40 | 44..=47 | 55 | 118..=120 | 191);
        assert_eq!(is_depth_dxgi(DxgiFormat(i)), want, "dxgi {i}");
    }
    assert!(!is_depth_dxgi(DxgiFormat(u32::MAX)));

    let cases = [
        (DIM_TEXTURE2D, 128u64, 64u32, 4u16, 0u16, DxgiFormat::R8G8B8A8_UNORM, 0u32),
        (DIM_TEXTURE3D, 16, 32, 8, 0, DxgiFormat::R16G16B16A16_FLOAT, 0),
        (DIM_TEXTURE2D, 64, 64, 2, 3, DxgiFormat::D32_FLOAT_S8X24_UINT, FLAG_ALLOW_DEPTH_STENCIL),
        (DIM_TEXTURE2D, 64, 64, 2, 3, DxgiFormat::D24_UNORM_S8_UINT, FLAG_ALLOW_DEPTH_STENCIL),
        (DIM_TEXTURE2D, 64, 64, 2, 3, DxgiFormat(191), FLAG_ALLOW_DEPTH_STENCIL),
        (DIM_TEXTURE2D, 64, 64, 1, 2, DxgiFormat::D32_FLOAT, FLAG_ALLOW_DEPTH_STENCIL),
        (DIM_TEXTURE2D, 64, 64, 1, 2, DxgiFormat::R32_TYPELESS, FLAG_ALLOW_DEPTH_STENCIL),
        (DIM_TEXTURE2D, 64, 64, 1, 2, DxgiFormat::R32_TYPELESS, 0),
    ];
    for (dim, w, h, d, mips, fmt, flags) in cases {
        let desc = ResourceDesc {
            dimension: dim,
            width: w,
            height: h,
            depth_or_array_size: d,
            mip_levels: mips,
            format: fmt,
            flags,
            ..ResourceDesc::default()
        };
        let is_depth = is_depth_dxgi(fmt) || (flags & FLAG_ALLOW_DEPTH_STENCIL) != 0;
        let vk_format = dxgi_to_vk_format_with(fmt, is_depth, true);
        let expected_false = ImageShape::of(&desc, false);
        let expected_true = ImageShape::of(&desc, true);
        let entry = VkImageEntry {
            image: vk::Image::null(),
            alloc: None,
            desc,
            vk_format,
            aspect: vk_format_aspect(vk_format),
            usage: vk::ImageUsageFlags::TRANSFER_DST,
            mip_levels: expected_false.mips,
            array_layers: expected_false.layers,
            swapchain_owned: false,
            can_clear: false,
        };
        assert_eq!(entry.shape(false), expected_false, "fmt={fmt:?} flags={flags}");
        assert_eq!(entry.shape(true), expected_true, "fmt={fmt:?} flags={flags}");
    }

    let fixture = VkImageEntry {
        image: vk::Image::null(),
        alloc: None,
        desc: ResourceDesc {
            dimension: DIM_TEXTURE2D,
            format: DxgiFormat::D32_FLOAT_S8X24_UINT,
            ..ResourceDesc::default()
        },
        vk_format: vk::Format::D32_SFLOAT_S8_UINT,
        aspect: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        usage: vk::ImageUsageFlags::empty(),
        mip_levels: 0,
        array_layers: 0,
        swapchain_owned: false,
        can_clear: false,
    };
    assert_eq!(
        fixture.shape(true),
        ImageShape {
            mips: 1,
            layers: 1,
            guest_planes: 2,
            host_aspects: HostAspects::DepthStencil,
            split_ds_layouts: true,
        }
    );
}

#[test]
fn copyable_footprints_rgb32_12byte_uses_lcm_pitch_and_offset_alignment() {
    use super::store_vk::copyable_footprints_for_vk_format;

    let mk = |width: u64, height: u32, mips: u16, format: DxgiFormat| ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: mips,
        format,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        layout: 0,
        flags: 0,
    };

    let mut out_16x4 = [PlacedSubresourceFootprint::default(); 2];
    let total_16x4 = copyable_footprints_for_vk_format(
        &mk(16, 4, 2, DxgiFormat::R32G32B32_FLOAT),
        vk::Format::R32G32B32_SFLOAT,
        0,
        2,
        0,
        &mut out_16x4,
    );
    assert_eq!(out_16x4[0].offset, 0);
    assert_eq!(out_16x4[0].footprint.row_pitch, 768);
    assert_eq!(out_16x4[0].footprint.row_pitch % 256, 0);
    assert_eq!(out_16x4[0].footprint.row_pitch % 12, 0);
    assert_eq!(out_16x4[1].offset, 3072);
    assert_eq!(out_16x4[1].offset % 1536, 0);
    assert_eq!(out_16x4[1].offset % 512, 0);
    assert_eq!(out_16x4[1].offset % 12, 0);
    assert_eq!(out_16x4[1].footprint.row_pitch, 768);
    assert_eq!(total_16x4, 3072 + 768 * 2);

    let mut out_16x3 = [PlacedSubresourceFootprint::default(); 2];
    let total_16x3 = copyable_footprints_for_vk_format(
        &mk(16, 3, 2, DxgiFormat::R32G32B32_FLOAT),
        vk::Format::R32G32B32_SFLOAT,
        0,
        2,
        0,
        &mut out_16x3,
    );
    assert_eq!(out_16x3[0].offset, 0);
    assert_eq!(out_16x3[0].footprint.row_pitch, 768);
    assert_eq!(out_16x3[1].offset, 3072);
    assert_eq!(out_16x3[1].offset % 1536, 0);
    assert_eq!(out_16x3[1].offset % 12, 0);
    assert_eq!(total_16x3, 3072 + 768);

    for (dxgi, vk_fmt) in [
        (DxgiFormat::R8_UNORM, vk::Format::R8_UNORM),
        (DxgiFormat::R16_UNORM, vk::Format::R16_UNORM),
        (DxgiFormat::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_UNORM),
        (DxgiFormat::R16G16B16A16_FLOAT, vk::Format::R16G16B16A16_SFLOAT),
        (DxgiFormat::R32G32B32A32_FLOAT, vk::Format::R32G32B32A32_SFLOAT),
    ] {
        let mut out = [PlacedSubresourceFootprint::default(); 2];
        copyable_footprints_for_vk_format(&mk(4, 1, 2, dxgi), vk_fmt, 0, 2, 0, &mut out);
        assert_eq!(out[0].footprint.row_pitch, 256, "{vk_fmt:?}");
        assert_eq!(out[1].offset, 512, "{vk_fmt:?}");
    }
}

#[test]
fn the_reuse_pool_of_ray_buffers_takes_and_gives_one_address_class() {
    use crate::memory::{AddressClass, Way};
    use ash::vk::Handle;
    let mut reused = 0;
    for kind in [MemoryKind::Card, MemoryKind::CardMapped, MemoryKind::Upload, MemoryKind::UploadCard, MemoryKind::ReadBack, MemoryKind::Shared] {
        for pool in vesuvite_gpu_abi::VkMemoryStats::POOLS {
            if buffer_uses_rt_pool(kind, pool, 11, 4096) {
                reused += 1;
                assert_eq!(AddressClass::of(&Way::L, pool, true), AddressClass::Drivers, "{kind:?} {pool:?}");
            }
        }
    }
    assert_eq!(reused, 1, "ray structures on the card alone");

    let mut pool = RtBufferPool::new();
    let alloc = AllocToken {
        memory: vk::DeviceMemory::from_raw(7),
        offset: 4096,
        size: 4096,
        mapped: None,
        slab_id: Some(3),
        dedicated: false,
        pool: MemoryPool::RayTracing,
        kind: MemoryKind::Card,
    };
    let gpu_va = 0xffff_8000_0000_1000;
    assert!(Way::L.may_back_rays(gpu_va).is_ok());
    assert!(pool.try_push(PooledRtBuffer { buffer: vk::Buffer::from_raw(9), alloc, gpu_va, vk_size: 4096 }).is_none());
    let back = pool.try_pop(4096).expect("the buffer");
    assert_eq!((back.gpu_va, back.alloc.memory, back.alloc.offset, back.alloc.pool), (gpu_va, alloc.memory, 4096, MemoryPool::RayTracing));
}

#[test]
fn a_ray_structure_on_low_memory_is_refused_with_way_l_alone() {
    use crate::memory::Way;
    for low in [0, 0x2001_0000, 0xf_ffff_0000, 0x1f_c000_0000, 0x8000_0000_1000] {
        let why = Way::L.may_back_rays(low).expect_err("a structure the card reads elsewhere");
        assert!(why.contains(&format!("{low:#x}")), "{why}");
        assert!(Way::Normal { tried: false }.may_back_rays(low).is_ok() && Way::Normal { tried: true }.may_back_rays(low).is_ok());
    }
}

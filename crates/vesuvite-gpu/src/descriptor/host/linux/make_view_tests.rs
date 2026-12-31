use std::sync::atomic::Ordering;

use vesuvite_gpu_abi::{ResourceDesc, SampleDesc, ViewFault, ViewWrite};

use super::buffer_views_tests::{placed, view};
use super::drawstat::WriteKind;
use super::mock_backend::{MockSlotDesc, heap_handle, leaked_mock, refusal_gate, texture_desc_words};
use super::*;
use crate::descriptor::host::structure_kept;

#[test]
fn compact_vulkan_view_heap_layout_reserves_128k_singles_without_overlap() {
    let view_slots = 524_288u32;
    assert!(view_slots <= 524_288);
    let (singles, staged) = region_sizes(view_slots);
    let end = title_end(view_slots);
    assert_eq!(singles, SINGLES);
    assert_eq!(singles, 131_072);
    assert_eq!(staged, 4_096);
    assert_eq!(end, 389_118);
    let title_null = end;
    let dynamic_base = end + 1;
    let staged_base = dynamic_base + singles;
    let slots_end = staged_base + staged;
    let limit = view_slots - 1;
    assert!(title_null < dynamic_base);
    assert_eq!(dynamic_base + singles, staged_base);
    assert_eq!(slots_end, limit);
    assert!(limit < view_slots);
    assert_eq!(end + 1 + singles + staged + 1, view_slots);
    assert_eq!(title_end(PORTABLE_VIEWS), 606_782);
}

#[test]
fn a_structure_shown_is_kept_with_its_mark_and_one_not_shown_marks_nothing() {
    assert_eq!(structure_kept(Some(7)), Some((Some(7), 0x80)));
    assert_eq!(vesuvite_shader::emit::SHIFT_STRUCTURE, 0x80);
    assert_eq!(structure_kept::<u32>(None), None);
}

/// A program that picks a constant view from the heap and reads it by an element's number goes by rows of 16 bytes, as the console's view says.
#[test]
fn a_constant_view_has_a_row_for_its_stride() {
    assert_eq!(SlotMeta::CONSTANTS.words(), [0, 16]);
    let crate::descriptor::cardrec::record::Shows::Memory(shown) = crate::descriptor::cardrec::record::shows(&View::Constant(0x2100_0100, 256)) else { panic!("memory") };
    assert_eq!((shown.at, shown.size, shown.stride), (0x2100_0100, 256, 16));
}

#[test]
fn a_constant_view_off_16_bytes_is_copied_or_null_and_counted_as_what_it_is() {
    let _gate = refusal_gate();
    let mock = leaked_mock(ViewWrite::Written);
    let _guard = with_test_backend(mock);
    let heap = heap_handle();
    crate::test_pages::faults_are_handled();
    // Two new pages, the second closed.
    let page = crate::test_pages::map(0, 0x2000, crate::test_pages::Access::Write);
    crate::test_pages::protect(page + 0x1000, 0x1000, crate::test_pages::Access::None);
    let [there, closed] = [page + 8, page + 0x1008].map(|at| View::Constant(at, 24));
    let counted = |make: &dyn Fn() -> bool| {
        let before = constant_counts();
        let made = make();
        let now = constant_counts();
        (made, now[0] > before[0], now[1] > before[1])
    };
    assert!(matches!(counted(&|| make_meta(&there, heap, 2).is_some()), (true, true, _)));
    assert!(matches!(counted(&|| make_meta(&closed, heap, 4).is_some()), (false, _, true)));
    assert_eq!(mock.slot_desc(4), None, "no view is written");
}

#[test]
fn view_fault_counts_by_kind() {
    let _gate = refusal_gate();
    let faults = [
        (ViewFault::SlotOutOfRange, "slot_out_of_range"),
        (ViewFault::BufferMissing, "buffer_missing"),
        (ViewFault::ImageMissing, "image_missing"),
        (ViewFault::ViewCreateFailed, "view_create_failed"),
        (ViewFault::SamplerFailed, "sampler_failed"),
        (ViewFault::CbvUnresolved, "cbv_unresolved"),
        (ViewFault::TlasUnresolved, "tlas_unresolved"),
    ];
    for (fault, name) in faults {
        let counter = view_fault_counter(fault);
        assert_eq!((counter.subsystem(), counter.name()), ("gpu.desc", name));
        assert_eq!(counter.kind(), vesuvite_core::faults::FaultKind::Fault);
        let (kind_before, refused_before) = (counter.get(), REFUSED_VIEWS.get());
        assert!(!view_write_accepted(WriteKind::Cbv, ViewWrite::Failed(fault)));
        assert!(counter.get() > kind_before, "{name} must count its own kind");
        assert!(REFUSED_VIEWS.get() > refused_before, "{name} must also count the refused total");
    }
    let rows = vesuvite_core::faults::snapshot();
    for (_, name) in faults {
        let row = rows.iter().find(|r| r.subsystem == "gpu.desc" && r.name == name);
        assert!(row.is_some_and(|r| r.count > 0), "{name} is listed in the fault registry");
    }
    assert!(rows.iter().any(|r| r.subsystem == "gpu.desc" && r.name == "refused_views" && r.count > 0));
}

#[test]
fn write_kind_names_match_the_old_strings() {
    let kinds = [
        (WriteKind::EventSrvImage, "event_srv_image"),
        (WriteKind::SrvImage, "srv_image"),
        (WriteKind::UavImage, "uav_image"),
        (WriteKind::SrvBuffer, "srv_buffer"),
        (WriteKind::UavBuffer, "uav_buffer"),
        (WriteKind::RawSrvBuffer, "raw_srv_buffer"),
        (WriteKind::RawUavBuffer, "raw_uav_buffer"),
        (WriteKind::Cbv, "cbv"),
        (WriteKind::NullSrv, "null_srv"),
        (WriteKind::NullUav, "null_uav"),
        (WriteKind::NullSlot, "null_slot"),
        (WriteKind::Sampler, "sampler"),
    ];
    for (i, (kind, name)) in kinds.into_iter().enumerate() {
        assert_eq!(kind.name(), name, "{kind:?} keeps its old warn/log string");
        assert_eq!(kind as usize, i, "{name} keeps its old once-per-kind warn bit");
    }
}

#[test]
fn a_rejected_write_counts_no_kind() {
    let seen = crate::descriptor::host::linux::drawstat::capture_this_thread();
    assert!(!view_write_accepted(WriteKind::SrvImage, ViewWrite::Unchecked), "an unchecked image write is refused");
    assert_eq!(seen.kind(WriteKind::SrvImage), 0, "and not as a kind write");
    assert!(view_write_accepted(WriteKind::Cbv, ViewWrite::Unchecked), "an unchecked CBV write stays accepted");
    assert_eq!(seen.kind(WriteKind::Cbv), 1, "and counts its kind once");
}

#[test]
fn a_refused_or_unchecked_image_write_makes_no_view_and_a_written_or_null_one_does() {
    let _gate = refusal_gate();
    let mock = leaked_mock(ViewWrite::Written);
    let _guard = with_test_backend(mock);
    let heap = heap_handle();
    let image = ImageId::from_parts(1, 1);
    let hosted = crate::resource::test_hosted_texture(0x5B00_0000_0000, &texture_desc_words(), image);
    let res = hosted.this() as usize;
    let mut event = [0u32; 10];
    (event[0], event[1], event[5]) = (28, 4, 1);
    for (status, made) in [
        (ViewWrite::Failed(ViewFault::ViewCreateFailed), false),
        (ViewWrite::Unchecked, false),
        (ViewWrite::Written, true),
        (ViewWrite::Null, true),
    ] {
        mock.set_srv(status);
        mock.set_uav(status);
        let before = view_write_rejected_count();
        for (slot, view) in [(1, View::Shader(res, None)), (2, View::Unordered(res, 0, None))] {
            let shown = make_meta(&view, heap, slot).map(|made| made.kept.as_ref().and_then(KeptResource::image));
            assert_eq!(shown, made.then_some(Some(image)), "{status:?}: slot {slot}");
        }
        assert_eq!(write_event_srv_image_meta(mock, heap, 3, image, &event).is_some(), made, "{status:?}: event view");
        if !made {
            assert!(view_write_rejected_count() >= before + 3, "{status:?}: each is counted");
        }
    }
    assert_eq!(mock.srv_attempts.load(Ordering::Relaxed), 8);
    assert_eq!(mock.uav_attempts.load(Ordering::Relaxed), 4);
}

#[test]
fn a_refused_constant_view_lets_its_upload_buffer_go() {
    let _gate = refusal_gate();
    let mock = leaked_mock(ViewWrite::Written);
    let _guard = with_test_backend(mock);
    let data: &'static [u8; 256] = Box::leak(Box::new([0xAB; 256]));
    let view = View::Constant(data.as_ptr() as u64, 256);

    mock.set_cbv(ViewWrite::Failed(ViewFault::CbvUnresolved));
    let faults = view_fault_counter(ViewFault::CbvUnresolved).get();
    assert!(make_meta(&view, heap_handle(), 1).is_none());
    assert_eq!(mock.buffers_destroyed.load(Ordering::Relaxed), 1, "a refused view must not leak its upload buffer");
    assert!(view_fault_counter(ViewFault::CbvUnresolved).get() > faults);

    mock.set_cbv(ViewWrite::Written);
    let made = make_meta(&view, heap_handle(), 1).expect("written");
    assert_eq!(made.meta, SlotMeta::CONSTANTS);
    assert!(matches!(made.kept, Some(KeptResource::Owned(_))), "the view owns its buffer");
    assert_eq!(mock.buffers_destroyed.load(Ordering::Relaxed), 1);
}

#[test]
fn a_rejected_sampler_makes_no_view() {
    let _gate = refusal_gate();
    let mock = leaked_mock(ViewWrite::Written);
    let _guard = with_test_backend(mock);
    let sampler = View::Sampler([0; 13]);
    for (status, made) in [
        (ViewWrite::Failed(ViewFault::SamplerFailed), false),
        (ViewWrite::Written, true),
        (ViewWrite::Unchecked, true),
    ] {
        mock.set_sampler(status);
        assert_eq!(make_meta(&sampler, heap_handle(), 1).is_some(), made, "{status:?}");
    }
}

#[test]
fn an_image_view_the_image_cannot_have_never_reaches_the_backend() {
    use vesuvite_shader::emit_spirv::HeapImageDims;

    let _gate = refusal_gate();
    let mock = leaked_mock(ViewWrite::Written);
    let _guard = with_test_backend(mock);
    let heap = heap_handle();
    let image = ImageId::from_parts(0x905, 1);
    let hosted = crate::resource::test_hosted_texture(0x5FA0_0000_0000, &texture_desc_words(), image);
    let res = hosted.this() as usize;
    let words_64 = HeapImageDims::pack(64, 64, 1, 1, HeapImageDims::HW_TYPE_2D).unwrap();
    assert!(make_meta(&View::Shader(res, None), heap, 1).is_some());
    assert_eq!(mock.take_srv_image_meta(), [(1, words_64)]);
    let live = mock.slot_desc(1).expect("a live view");
    assert!(matches!(live, MockSlotDesc::SrvImage { image: id, desc, meta } if id == image && desc.dimension == 4 && meta == words_64));

    let srv = |dimension, mip| [28, dimension, 0, 0, mip, 1, 0, 0, 0, 0];
    let uav = |dimension, mip| [28, dimension, mip, 0, 0, 0, 0, 0, 0, 0];
    let image_64 = img_desc(3, 64, 64, 1, 1, 1);
    let three_samples = img_desc(3, 64, 64, 1, 1, 3);
    for (label, of, dimension, mip, fault) in [
        ("no dimension", image_64, 0, 0, ViewFault::ViewCreateFailed),
        ("a mip it has not", image_64, 4, 3, ViewFault::ViewCreateFailed),
        ("3 samples", three_samples, 6, 0, ViewFault::ViewCreateFailed),
        ("no such image", ResourceDesc::default(), 6, 0, ViewFault::ImageMissing),
    ] {
        mock.set_image_desc(of);
        let refused = |side: &str, make: &dyn Fn() -> bool| {
            let attempts = || (mock.srv_attempts.load(Ordering::Relaxed), mock.uav_attempts.load(Ordering::Relaxed));
            let (tried, faults, rejected) = (attempts(), view_fault_counter(fault).get(), view_write_rejected_count());
            assert!(!make(), "{side}, {label}: must be refused");
            assert_eq!(attempts(), tried, "{side}, {label}: nothing reaches the backend");
            assert!(view_fault_counter(fault).get() > faults, "{side}, {label}: its fault is counted");
            assert!(view_write_rejected_count() > rejected, "{side}, {label}");
            assert_eq!(mock.slot_desc(1).as_ref(), Some(&live), "{side}, {label}: the live view stays");
        };
        refused("shader", &|| make_meta(&View::Shader(res, Some(srv(dimension, mip))), heap, 1).is_some());
        refused("event", &|| write_event_srv_image_meta(mock, heap, 1, image, &srv(dimension, mip)).is_some());
        refused("unordered", &|| make_meta(&View::Unordered(res, 0, Some(uav(dimension, mip))), heap, 1).is_some());
    }
    assert!(mock.take_srv_image_meta().is_empty() && mock.take_uav_image_meta().is_empty());
}

fn img_desc(dimension: u32, width: u64, height: u32, depth_or_array_size: u16, mip_levels: u16, samples: u32) -> ResourceDesc {
    ResourceDesc {
        dimension,
        alignment: 0x1_0000,
        width,
        height,
        depth_or_array_size,
        mip_levels,
        format: DxgiFormat(28),
        sample_desc: SampleDesc { count: samples, quality: 0 },
        layout: 0,
        flags: 0x4,
    }
}

fn img_srv(dimension: u32, most_detailed_mip: u32, mip_levels: u32, first_array_slice: u32, array_size: u32) -> ImageSrvDesc {
    ImageSrvDesc {
        format: DxgiFormat(28),
        dimension,
        component_mapping: vesuvite_gpu_abi::ComponentMapping::DEFAULT,
        most_detailed_mip,
        mip_levels,
        first_array_slice,
        array_size,
        plane_slice: 0,
        resource_min_lod_clamp: 0.0,
    }
}

fn img_uav(dimension: u32, mip_slice: u32, first_array_slice: u32, array_size: u32) -> ImageUavDesc {
    ImageUavDesc {
        format: DxgiFormat(28),
        dimension,
        mip_slice,
        first_array_slice,
        array_size,
        plane_slice: 0,
    }
}

#[test]
fn pack_image_dims_boundaries_mips_arrays_3d_and_cubes() {
    use vesuvite_shader::emit_spirv::HeapImageDims;

    let min_2d = img_desc(3, 1, 1, 1, 1, 1);
    assert_eq!(
        HeapImageDims::unpack(pack_srv_image_dims(&min_2d, &img_srv(4, 0, 1, 0, 1)).expect("min 2D SRV")),
        Some(HeapImageDims { width: 1, height: 1, depth: 1, base_level: 0, last_level: 0, hw_type: HeapImageDims::HW_TYPE_2D })
    );
    assert_eq!(
        HeapImageDims::unpack(pack_uav_image_dims(&min_2d, &img_uav(4, 0, 0, 1)).expect("min 2D UAV")),
        Some(HeapImageDims { width: 1, height: 1, depth: 1, base_level: 0, last_level: 0, hw_type: HeapImageDims::HW_TYPE_2D })
    );

    let max_2da = img_desc(
        3,
        u64::from(HeapImageDims::MAX_WIDTH),
        HeapImageDims::MAX_HEIGHT,
        HeapImageDims::MAX_DEPTH as u16,
        HeapImageDims::MAX_LEVELS as u16,
        1,
    );
    assert_eq!(
        HeapImageDims::unpack(
            pack_srv_image_dims(&max_2da, &img_srv(5, 0, HeapImageDims::MAX_LEVELS, 0, HeapImageDims::MAX_DEPTH))
                .expect("max 2D array SRV")
        ),
        Some(HeapImageDims {
            width: HeapImageDims::MAX_WIDTH,
            height: HeapImageDims::MAX_HEIGHT,
            depth: HeapImageDims::MAX_DEPTH,
            base_level: 0,
            last_level: HeapImageDims::MAX_LEVEL,
            hw_type: HeapImageDims::HW_TYPE_2D_ARRAY,
        })
    );
    assert_eq!(
        pack_srv_image_dims(
            &img_desc(3, u64::from(HeapImageDims::MAX_WIDTH) + 1, 1, 1, 1, 1),
            &img_srv(4, 0, 1, 0, 1)
        ),
        None
    );
    assert_eq!(
        pack_srv_image_dims(
            &img_desc(3, 1, HeapImageDims::MAX_HEIGHT + 1, 1, 1, 1),
            &img_srv(4, 0, 1, 0, 1)
        ),
        None
    );
    assert_eq!(
        pack_srv_image_dims(
            &img_desc(3, 16, 16, (HeapImageDims::MAX_DEPTH + 1) as u16, 1, 1),
            &img_srv(5, 0, 1, 0, HeapImageDims::MAX_DEPTH + 1)
        ),
        None
    );
    assert_eq!(
        pack_srv_image_dims(
            &img_desc(3, HeapImageDims::MAX_WIDTH as u64, 1, 1, (HeapImageDims::MAX_LEVELS + 1) as u16, 1),
            &img_srv(4, 0, HeapImageDims::MAX_LEVELS + 1, 0, 1)
        ),
        None
    );

    let d1da = img_desc(2, 64, 1, 10, 4, 1);
    assert_eq!(
        HeapImageDims::unpack(pack_srv_image_dims(&d1da, &img_srv(3, 2, 5, 4, u32::MAX)).expect("1D_ARRAY SRV")),
        Some(HeapImageDims { width: 64, height: 1, depth: 6, base_level: 2, last_level: 3, hw_type: HeapImageDims::HW_TYPE_1D_ARRAY })
    );
    assert_eq!(
        HeapImageDims::unpack(pack_uav_image_dims(&d1da, &img_uav(3, 3, 2, 5)).expect("1D_ARRAY UAV")),
        Some(HeapImageDims { width: 64, height: 1, depth: 5, base_level: 3, last_level: 3, hw_type: HeapImageDims::HW_TYPE_1D_ARRAY })
    );

    let d3d = img_desc(4, 16, 4, 8, 5, 1);
    assert_eq!(
        HeapImageDims::unpack(pack_srv_image_dims(&d3d, &img_srv(8, 3, u32::MAX, 0, 1)).expect("3D deep mip SRV")),
        Some(HeapImageDims { width: 16, height: 4, depth: 8, base_level: 3, last_level: 4, hw_type: HeapImageDims::HW_TYPE_3D })
    );
    assert_eq!(
        HeapImageDims::unpack(pack_uav_image_dims(&d3d, &img_uav(8, 1, 1, 3)).expect("3D sliced UAV")),
        Some(HeapImageDims { width: 16, height: 4, depth: 3, base_level: 1, last_level: 1, hw_type: HeapImageDims::HW_TYPE_3D })
    );
    assert_eq!(pack_uav_image_dims(&d3d, &img_uav(8, 1, 4, 1)), None);

    let dcube = img_desc(3, 128, 128, 6, 4, 1);
    assert_eq!(
        HeapImageDims::unpack(pack_srv_image_dims(&dcube, &img_srv(9, 1, 2, 0, 6)).expect("CUBE SRV")),
        Some(HeapImageDims { width: 128, height: 128, depth: 6, base_level: 1, last_level: 2, hw_type: HeapImageDims::HW_TYPE_CUBE })
    );
    assert_eq!(pack_uav_image_dims(&dcube, &img_uav(9, 0, 0, 6)), None);

    let dcube_arr = img_desc(3, 256, 256, 18, 5, 1);
    assert_eq!(
        HeapImageDims::unpack(pack_srv_image_dims(&dcube_arr, &img_srv(10, 2, 3, 6, 2)).expect("CUBE_ARRAY SRV")),
        Some(HeapImageDims { width: 256, height: 256, depth: 12, base_level: 2, last_level: 4, hw_type: HeapImageDims::HW_TYPE_CUBE })
    );
    assert_eq!(
        HeapImageDims::unpack(pack_srv_image_dims(&dcube_arr, &img_srv(10, 0, u32::MAX, 6, u32::MAX)).expect("CUBE_ARRAY remaining")),
        Some(HeapImageDims { width: 256, height: 256, depth: 12, base_level: 0, last_level: 4, hw_type: HeapImageDims::HW_TYPE_CUBE })
    );
    assert_eq!(pack_srv_image_dims(&dcube_arr, &img_srv(10, 0, 1, 13, u32::MAX)), None);
    assert_eq!(pack_uav_image_dims(&dcube_arr, &img_uav(10, 0, 0, 2)), None);
}

#[test]
fn production_packer_round_trips_through_rdna2_tsharp_decoder_for_sliced_1d_arrays_and_nonzero_base_mips() {
    use vesuvite_shader::emit_spirv::HeapImageDims;

    #[derive(Debug, PartialEq, Eq)]
    struct DecodedView {
        width: u32,
        height: u32,
        depth_3d: u32,
        layers: u32,
        levels: u32,
        samples: u32,
        hw_type: u32,
    }

    // Mirrors `crates/vesuvite-shader/src/emit_spirv/lower_mem/descriptor.rs::image_tsharp_words`.
    let reconstruct_tsharp = |words: [u32; 2]| -> [u32; 4] {
        if !HeapImageDims::is_image(words) {
            return [0; 4];
        }
        let w = words[0] & HeapImageDims::WIDTH_MASK;
        let h = (words[0] >> HeapImageDims::HEIGHT_SHIFT) & HeapImageDims::HEIGHT_MASK;
        let d = words[1] & HeapImageDims::DEPTH_MASK;
        let last_level = (words[1] >> HeapImageDims::LAST_LEVEL_SHIFT) & HeapImageDims::LAST_LEVEL_MASK;
        let base_level = (words[1] >> HeapImageDims::BASE_LEVEL_SHIFT) & HeapImageDims::BASE_LEVEL_MASK;
        let hw_type = (words[1] >> HeapImageDims::TYPE_SHIFT) & HeapImageDims::TYPE_MASK;
        let d1 = w << 30;
        let d2 = ((w >> 2) & 0x3FFF) | (h << 14);
        let d3 = (base_level << 12) | (last_level << 16) | (hw_type << 28);
        [d1, d2, d3, d]
    };

    let hw_tsharp = |base_w: u32, base_h: u32, depth_field: u32, base_level: u32, last_level: u32, base_array: u32, hw_type: u32| -> [u32; 4] {
        let w = base_w - 1;
        let h = base_h - 1;
        let d1 = w << 30;
        let d2 = ((w >> 2) & 0x3FFF) | (h << 14);
        let d3 = 0xFAC | ((base_level & 0xF) << 12) | ((last_level & 0xF) << 16) | ((hw_type & 0xF) << 28);
        let d4 = (depth_field & 0x1FFF) | ((base_array & 0x1FFF) << 16);
        [d1, d2, d3, d4]
    };

    let decode = |d: [u32; 4]| -> DecodedView {
        let [d1, d2, d3, d4] = d;
        let base_level = (d3 >> 12) & 0xF;
        let last_level = (d3 >> 16) & 0xF;
        let raw_depth = d4 & 0x1FFF;
        let base_array = (d4 >> 16) & 0x1FFF;
        DecodedView {
            width: ((((d2 << 2) | (d1 >> 30)) & 0xFFFF) + 1) >> base_level,
            height: (((d2 >> 14) & 0xFFFF) + 1) >> base_level,
            depth_3d: (raw_depth + 1) >> base_level,
            layers: raw_depth - base_array + 1,
            levels: last_level - base_level + 1,
            samples: 1 << (last_level - base_level),
            hw_type: d3 >> 28,
        }
    };

    let tex_1da = img_desc(2, 64, 1, 16, 4, 1);
    let srv_1da = pack_srv_image_dims(&tex_1da, &img_srv(3, 1, 2, 2, 8)).expect("sliced 1D array SRV");
    let srv_1da_t = reconstruct_tsharp(srv_1da);
    let srv_1da_view = decode(srv_1da_t);
    let srv_1da_hw = decode(hw_tsharp(64, 1, 2 + 8 - 1, 1, 1 + 2 - 1, 2, HeapImageDims::HW_TYPE_1D_ARRAY));
    assert_eq!(
        (srv_1da_view.width, srv_1da_view.height, srv_1da_view.layers, srv_1da_view.levels, srv_1da_view.hw_type),
        (32, 0, 8, 2, HeapImageDims::HW_TYPE_1D_ARRAY)
    );
    assert_eq!(
        (srv_1da_view.width, srv_1da_view.height, srv_1da_view.layers, srv_1da_view.levels, srv_1da_view.hw_type),
        (srv_1da_hw.width, srv_1da_hw.height, srv_1da_hw.layers, srv_1da_hw.levels, srv_1da_hw.hw_type)
    );

    let uav_1da = pack_uav_image_dims(&tex_1da, &img_uav(3, 1, 3, 8)).expect("sliced 1D array UAV");
    let uav_1da_view = decode(reconstruct_tsharp(uav_1da));
    let uav_1da_hw = decode(hw_tsharp(64, 1, 3 + 8 - 1, 1, 1, 3, HeapImageDims::HW_TYPE_1D_ARRAY));
    assert_eq!(
        (uav_1da_view.width, uav_1da_view.height, uav_1da_view.layers, uav_1da_view.levels, uav_1da_view.hw_type),
        (32, 0, 8, 1, HeapImageDims::HW_TYPE_1D_ARRAY)
    );
    assert_eq!(
        (uav_1da_view.width, uav_1da_view.height, uav_1da_view.layers, uav_1da_view.levels, uav_1da_view.hw_type),
        (uav_1da_hw.width, uav_1da_hw.height, uav_1da_hw.layers, uav_1da_hw.levels, uav_1da_hw.hw_type)
    );

    let tex_thin_2d = img_desc(3, 256, 1, 1, 6, 1);
    let srv_thin_2d = pack_srv_image_dims(&tex_thin_2d, &img_srv(4, 2, 3, 0, 1)).expect("thin 256x1 mip-2 2D SRV");
    let srv_thin_2d_t = reconstruct_tsharp(srv_thin_2d);
    let srv_thin_2d_hw_t = hw_tsharp(256, 1, 0, 2, 2 + 3 - 1, 0, HeapImageDims::HW_TYPE_2D);
    let srv_thin_2d_view = decode(srv_thin_2d_t);
    let srv_thin_2d_hw = decode(srv_thin_2d_hw_t);
    assert_eq!(
        (srv_thin_2d_view.width, srv_thin_2d_view.height, srv_thin_2d_view.height.max(1), srv_thin_2d_view.levels, srv_thin_2d_view.hw_type),
        (64, 0, 1, 3, HeapImageDims::HW_TYPE_2D)
    );
    assert_eq!(srv_thin_2d_view, srv_thin_2d_hw);
    assert_eq!(
        (srv_thin_2d_t[0], srv_thin_2d_t[1], srv_thin_2d_t[2], srv_thin_2d_t[3]),
        (srv_thin_2d_hw_t[0], srv_thin_2d_hw_t[1], srv_thin_2d_hw_t[2] & !0xFFF, srv_thin_2d_hw_t[3])
    );

    let uav_thin_2d = pack_uav_image_dims(&tex_thin_2d, &img_uav(4, 2, 0, 1)).expect("thin 256x1 mip-2 2D UAV");
    let uav_thin_2d_view = decode(reconstruct_tsharp(uav_thin_2d));
    let uav_thin_2d_hw = decode(hw_tsharp(256, 1, 0, 2, 2, 0, HeapImageDims::HW_TYPE_2D));
    assert_eq!(
        (uav_thin_2d_view.width, uav_thin_2d_view.height, uav_thin_2d_view.height.max(1), uav_thin_2d_view.levels, uav_thin_2d_view.hw_type),
        (64, 0, 1, 1, HeapImageDims::HW_TYPE_2D)
    );
    assert_eq!(uav_thin_2d_view, uav_thin_2d_hw);

    let tex_2d = img_desc(3, 256, 128, 1, 6, 1);
    let srv_2d = pack_srv_image_dims(&tex_2d, &img_srv(4, 2, 3, 0, 1)).expect("nonzero-base-mip 2D SRV");
    let srv_2d_t = reconstruct_tsharp(srv_2d);
    let srv_2d_hw_t = hw_tsharp(256, 128, 0, 2, 2 + 3 - 1, 0, HeapImageDims::HW_TYPE_2D);
    let srv_2d_view = decode(srv_2d_t);
    let srv_2d_hw = decode(srv_2d_hw_t);
    assert_eq!(
        (srv_2d_view.width, srv_2d_view.height, srv_2d_view.levels, srv_2d_view.hw_type),
        (64, 32, 3, HeapImageDims::HW_TYPE_2D)
    );
    assert_eq!(srv_2d_view, srv_2d_hw);
    assert_eq!(
        (srv_2d_t[0], srv_2d_t[1], srv_2d_t[2], srv_2d_t[3]),
        (srv_2d_hw_t[0], srv_2d_hw_t[1], srv_2d_hw_t[2] & !0xFFF, srv_2d_hw_t[3])
    );

    let tex_2da = img_desc(3, 256, 128, 10, 6, 1);
    let srv_2da = pack_srv_image_dims(&tex_2da, &img_srv(5, 2, 3, 1, 5)).expect("nonzero-base-mip 2D array SRV");
    let srv_2da_view = decode(reconstruct_tsharp(srv_2da));
    let srv_2da_hw = decode(hw_tsharp(256, 128, 1 + 5 - 1, 2, 2 + 3 - 1, 1, HeapImageDims::HW_TYPE_2D_ARRAY));
    assert_eq!(
        (srv_2da_view.width, srv_2da_view.height, srv_2da_view.layers, srv_2da_view.levels, srv_2da_view.hw_type),
        (64, 32, 5, 3, HeapImageDims::HW_TYPE_2D_ARRAY)
    );
    assert_eq!(
        (srv_2da_view.width, srv_2da_view.height, srv_2da_view.layers, srv_2da_view.levels, srv_2da_view.hw_type),
        (srv_2da_hw.width, srv_2da_hw.height, srv_2da_hw.layers, srv_2da_hw.levels, srv_2da_hw.hw_type)
    );

    let tex_3d = img_desc(4, 256, 128, 64, 6, 1);
    let srv_3d = pack_srv_image_dims(&tex_3d, &img_srv(8, 2, 3, 0, 1)).expect("nonzero-base-mip 3D SRV");
    let srv_3d_view = decode(reconstruct_tsharp(srv_3d));
    let srv_3d_hw = decode(hw_tsharp(256, 128, 64 - 1, 2, 2 + 3 - 1, 0, HeapImageDims::HW_TYPE_3D));
    assert_eq!(
        (srv_3d_view.width, srv_3d_view.height, srv_3d_view.depth_3d, srv_3d_view.layers, srv_3d_view.levels, srv_3d_view.hw_type),
        (64, 32, 16, 64, 3, HeapImageDims::HW_TYPE_3D)
    );
    assert_eq!(srv_3d_view, srv_3d_hw);

    let tex_thin_3d = img_desc(4, 256, 128, 1, 6, 1);
    let srv_thin_3d = pack_srv_image_dims(&tex_thin_3d, &img_srv(8, 2, 3, 0, 1)).expect("thin 256x128x1 mip-2 3D SRV");
    let srv_thin_3d_view = decode(reconstruct_tsharp(srv_thin_3d));
    let srv_thin_3d_hw = decode(hw_tsharp(256, 128, 0, 2, 2 + 3 - 1, 0, HeapImageDims::HW_TYPE_3D));
    assert_eq!(
        (srv_thin_3d_view.width, srv_thin_3d_view.height, srv_thin_3d_view.depth_3d, srv_thin_3d_view.depth_3d.max(1), srv_thin_3d_view.levels, srv_thin_3d_view.hw_type),
        (64, 32, 0, 1, 3, HeapImageDims::HW_TYPE_3D)
    );
    assert_eq!(srv_thin_3d_view, srv_thin_3d_hw);

    let uav_3d = pack_uav_image_dims(&tex_3d, &img_uav(8, 2, 3, 7)).expect("sliced 3D UAV");
    let uav_3d_view = decode(reconstruct_tsharp(uav_3d));
    let uav_3d_hw = decode(hw_tsharp(256, 128, 3 + 7 - 1, 2, 2, 3, HeapImageDims::HW_TYPE_3D));
    assert_eq!(
        (uav_3d_view.width, uav_3d_view.height, uav_3d_view.layers, uav_3d_view.levels, uav_3d_view.hw_type),
        (64, 32, 7, 1, HeapImageDims::HW_TYPE_3D)
    );
    assert_eq!(
        (uav_3d_view.width, uav_3d_view.height, uav_3d_view.layers, uav_3d_view.levels, uav_3d_view.hw_type),
        (uav_3d_hw.width, uav_3d_hw.height, uav_3d_hw.layers, uav_3d_hw.levels, uav_3d_hw.hw_type)
    );

    let tex_ms = img_desc(3, 1280, 720, 8, 1, 4);
    let srv_ms = pack_srv_image_dims(&tex_ms, &img_srv(7, 0, 1, 2, 5)).expect("4x MSAA array SRV");
    let srv_ms_view = decode(reconstruct_tsharp(srv_ms));
    let srv_ms_hw = decode(hw_tsharp(1280, 720, 2 + 5 - 1, 0, 2, 2, HeapImageDims::HW_TYPE_2D_MSAA_ARRAY));
    assert_eq!(
        (srv_ms_view.width, srv_ms_view.height, srv_ms_view.layers, srv_ms_view.samples, srv_ms_view.hw_type),
        (1280, 720, 5, 4, HeapImageDims::HW_TYPE_2D_MSAA_ARRAY)
    );
    assert_eq!(
        (srv_ms_view.width, srv_ms_view.height, srv_ms_view.layers, srv_ms_view.samples, srv_ms_view.hw_type),
        (srv_ms_hw.width, srv_ms_hw.height, srv_ms_hw.layers, srv_ms_hw.samples, srv_ms_hw.hw_type)
    );

    let tex_ca = img_desc(3, 256, 256, 18, 5, 1);
    let srv_ca = pack_srv_image_dims(&tex_ca, &img_srv(10, 2, 3, 6, 2)).expect("nonzero-base-mip cube array SRV");
    let srv_ca_view = decode(reconstruct_tsharp(srv_ca));
    let srv_ca_hw = decode(hw_tsharp(256, 256, 6 + 12 - 1, 2, 2 + 3 - 1, 6, HeapImageDims::HW_TYPE_CUBE));
    assert_eq!(
        (srv_ca_view.width, srv_ca_view.height, srv_ca_view.layers, srv_ca_view.levels, srv_ca_view.hw_type),
        (64, 64, 12, 3, HeapImageDims::HW_TYPE_CUBE)
    );
    assert_eq!(
        (srv_ca_view.width, srv_ca_view.height, srv_ca_view.layers, srv_ca_view.levels, srv_ca_view.hw_type),
        (srv_ca_hw.width, srv_ca_hw.height, srv_ca_hw.layers, srv_ca_hw.levels, srv_ca_hw.hw_type)
    );
}

#[test]
fn msaa_image_dims_encode_log2_samples_in_the_last_level_field() {
    use vesuvite_shader::emit_spirv::HeapImageDims;

    let base_level = |w: [u32; 2]| (w[1] >> HeapImageDims::BASE_LEVEL_SHIFT) & HeapImageDims::BASE_LEVEL_MASK;
    let last_level = |w: [u32; 2]| (w[1] >> HeapImageDims::LAST_LEVEL_SHIFT) & HeapImageDims::LAST_LEVEL_MASK;
    let hw_type = |w: [u32; 2]| (w[1] >> HeapImageDims::TYPE_SHIFT) & HeapImageDims::TYPE_MASK;
    for (samples, log2) in [(1u32, 0u32), (2, 1), (4, 2), (8, 3), (16, 4)] {
        let ms = img_desc(3, 128, 64, 1, 1, samples);
        let srv = pack_srv_image_dims(&ms, &img_srv(6, 0, 1, 0, 1)).expect("2D_MSAA SRV");
        assert_eq!((base_level(srv), last_level(srv), hw_type(srv)), (0, log2, HeapImageDims::HW_TYPE_2D_MSAA), "{samples}x SRV");
        let uav = pack_uav_image_dims(&ms, &img_uav(6, 0, 0, 1)).expect("2D_MSAA UAV");
        assert_eq!((base_level(uav), last_level(uav), hw_type(uav)), (0, log2, HeapImageDims::HW_TYPE_2D_MSAA), "{samples}x UAV");
        let ms_arr = img_desc(3, 128, 64, 4, 1, samples);
        let arr = pack_srv_image_dims(&ms_arr, &img_srv(7, 0, 1, 1, 2)).expect("2D_MSAA_ARRAY SRV");
        assert_eq!((base_level(arr), last_level(arr), hw_type(arr)), (0, log2, HeapImageDims::HW_TYPE_2D_MSAA_ARRAY), "{samples}x array SRV");
        assert_eq!(arr[1] & HeapImageDims::DEPTH_MASK, 1, "{samples}x array keeps its 2 layers");
    }
    let four_x = pack_srv_image_dims(&img_desc(3, 128, 64, 1, 1, 4), &img_srv(6, 0, 1, 0, 1)).unwrap();
    assert_eq!((four_x[1] >> 16) & 0xF, 2, "4x MSAA: WORD3[19:16] = log2(4)");
    for bad in [0u32, 3, 6, 32] {
        let ms = img_desc(3, 128, 64, 1, 1, bad);
        assert_eq!(pack_srv_image_dims(&ms, &img_srv(6, 0, 1, 0, 1)), None, "{bad} samples");
        assert_eq!(pack_uav_image_dims(&ms, &img_uav(6, 0, 0, 1)), None, "{bad} samples");
        assert_eq!(pack_srv_image_dims(&img_desc(3, 128, 64, 2, 1, bad), &img_srv(7, 0, 1, 0, 2)), None, "{bad} samples array");
    }
}

#[test]
fn a_129_wide_image_never_packs_to_the_structure_mark() {
    use vesuvite_shader::emit_spirv::HeapImageDims;

    let words = pack_srv_image_dims(&img_desc(3, 129, 1, 1, 1, 1), &img_srv(4, 0, 1, 0, 1)).expect("129x1 SRV");
    assert_ne!(words[0], vesuvite_shader::emit::SHIFT_STRUCTURE, "an image's word0 is never read as a live TLAS");
    assert_ne!(words, SlotMeta::Structure { atomic: true }.words());
    assert_eq!(HeapImageDims::unpack(words).map(|d| (d.width, d.height)), Some((129, 1)));
}

#[test]
fn a_typed_view_of_the_final_set_takes_both_slots_and_the_second_reads_halves_as_integers() {
    let _gate = refusal_gate();
    let mock = leaked_mock(ViewWrite::Written);
    let _guard = with_test_backend(mock);
    let base = 0x5F70_0000_0000u64;
    let window = crate::shadow::loose_window_for_test(base, 4 << 20);
    let copy = Arc::as_ptr(&window) as usize;
    for (format, twin) in [(10, 12), (54, 57), (42, 42)] {
        let typed = placed(false, base + 0x100, 256, view(format, 0, 4, 0, 0));
        assert!(crate::descriptor::cardrec::shared::show_typed_for_test(mock, 6, &typed));
        let slots: Vec<u32> = mock.take_srv_buffer_meta().iter().map(|w| w.0).collect();
        assert_eq!(slots, [6, 7]);
        let last = mock.srv_buffer.lock().unwrap_or_else(|e| e.into_inner()).take().expect("written");
        assert_eq!(last.format, DxgiFormat(twin), "of format {format}");
    }
    drop(window);
    assert_eq!(crate::shadow::let_go_idle_for_test(|w| std::ptr::from_ref(w) as usize == copy), 1);
}

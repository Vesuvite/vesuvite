use std::sync::Arc;

use vesuvite_gpu_abi::{
    BufferId, CmdListHandle, DxgiFormat, ImageId, ImageShape, ResourceDesc, SampleDesc,
};
use vesuvite_shader::FssmDynamicHeapAccess;
use vesuvite_perf_format::{content_hash, v1, validate_pipeline_inputs_with_store};

use crate::draw::State;

use super::super::InFlightSubmit;
use super::frame_budget::{DEFAULT_MAX_DIRTY_BYTES_PER_FRAME, FrameBudget};
use super::test_support::{MockMicroCaptureBackend, SessionTestGuard, TempVeprof};
use super::*;

fn cfg_with(max_samples_per_pipeline: u32, max_pass_bytes: u64) -> v1::PipelineInputConfig {
    v1::PipelineInputConfig {
        enabled: true,
        max_samples_per_pipeline,
        max_pass_bytes,
        max_staging_pool_bytes: MAX_GPU_STAGING_POOL_BYTES,
        max_host_backlog_bytes: 0,
        hash_filter: Vec::new(),
        pair_selection: String::new(),
    }
}

fn dispatch_meta() -> DispatchCaptureMeta {
    DispatchCaptureMeta {
        dispatch_kind: v1::DispatchKind::Dispatch,
        dispatch_args: vec![1, 1, 1],
        topology: 0,
        quad_bits: 0,
        stencil_ref: 0,
        blend_constants: Vec::new(),
        pso_state_hash: 0x55,
        graphics_state: None,
    }
}

fn tex_desc(width: u64, height: u32, format: DxgiFormat, samples: u32, flags: u32) -> ResourceDesc {
    ResourceDesc {
        dimension: DIM_TEXTURE2D,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_desc: SampleDesc { count: samples, quality: 0 },
        flags,
        ..ResourceDesc::default()
    }
}

#[test]
fn detection_gating_covers_heap_dynamic_dynamic_table_and_fail_closed() {
    let used_of = |m: FssmDynamicHeapAccess| vec![m.to_used_sentinel()];
    let none = used_of(FssmDynamicHeapAccess::NONE);
    let fail_closed = used_of(FssmDynamicHeapAccess::FAIL_CLOSED);
    let read_img = used_of(FssmDynamicHeapAccess { read_image: true, ..FssmDynamicHeapAccess::NONE });
    let read_buf = used_of(FssmDynamicHeapAccess { read_buffer: true, ..FssmDynamicHeapAccess::NONE });
    let uav_buf_only = used_of(FssmDynamicHeapAccess { uav_any: true, ..FssmDynamicHeapAccess::NONE });
    let uav_img = used_of(FssmDynamicHeapAccess {
        uav_any: true,
        uav_image: true,
        ..FssmDynamicHeapAccess::NONE
    });
    let dyn_tbl_read = used_of(FssmDynamicHeapAccess {
        dynamic_table_read: true,
        ..FssmDynamicHeapAccess::NONE
    });
    let dyn_tbl_uav = used_of(FssmDynamicHeapAccess {
        dynamic_table_uav: true,
        ..FssmDynamicHeapAccess::NONE
    });
    let dyn_tbl_mask = used_of(FssmDynamicHeapAccess {
        dynamic_table_mask: 1u64 << 3,
        ..FssmDynamicHeapAccess::NONE
    });

    let picks = |used: &[vesuvite_shader::UsedResource], lists, slots: &[u8]| State::stage_resource_heap_filter_parts(used, lists, slots.iter().copied()).is_some();
    for lists in [false, true] {
        assert!(!picks(&[], lists, &[0u8, 1]));
        assert!(!picks(&none, lists, &[0u8, 3]));
        assert!(picks(&read_img, lists, &[]));
        assert!(picks(&read_buf, lists, &[]));
        assert!(picks(&uav_buf_only, lists, &[]));
        assert!(picks(&uav_img, lists, &[]));
        assert!(picks(&fail_closed, lists, &[]));
    }

    assert!(picks(&dyn_tbl_read, false, &[]));
    assert!(!picks(&dyn_tbl_read, true, &[]));
    assert!(picks(&dyn_tbl_uav, false, &[]));
    assert!(!picks(&dyn_tbl_uav, true, &[]));
    assert!(picks(&dyn_tbl_mask, false, &[3u8]));
    assert!(!picks(&dyn_tbl_mask, false, &[2u8]));
    assert!(!picks(&dyn_tbl_mask, true, &[3u8]));

    for layout in [0u32, 1, 5, 6, 7] {
        assert!(committed_layout_compatible_with_usage(layout, v1::BindingSourceKind::ResourceHeap, false));
    }
    assert!(!committed_layout_compatible_with_usage(3, v1::BindingSourceKind::ResourceHeap, false));
    for layout in [0u32, 3] {
        assert!(committed_layout_compatible_with_usage(layout, v1::BindingSourceKind::ResourceHeap, true));
    }
    assert!(!committed_layout_compatible_with_usage(6, v1::BindingSourceKind::ResourceHeap, true));
}

#[test]
fn dirty_tracked_resource_heap_cache_reuse_and_invalidation_end_to_end() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprof::start(Some(cfg_with(8, MAX_PASS_CAPTURE_BYTES)));
    set_frame_budget_for_test(FrameBudget::new(8, DEFAULT_MAX_DIRTY_BYTES_PER_FRAME));
    advance_frame_for_test(100);

    let img_id = ImageId::from_parts(4201, 1);
    let desc = tex_desc(16, 16, DxgiFormat::R8G8B8A8_UNORM, 1, 0);
    mock.register_image(img_id, desc);
    let tex = crate::resource::HostTexture::test_with_shape_and_flags(
        img_id,
        ImageShape::of(&desc, false),
        crate::barriers::LAYOUT_COMMON,
        0,
        false,
    );

    let buf_id = BufferId::from_parts(4202, 1);
    let tracker = crate::resource::buffer_dirty_tracker();
    tracker.retire(buf_id);
    tracker.register_tracked(buf_id);

    let run_pass = |pass_idx: u64, tex_fill: u8, buf_fill: u8, expect_copies: bool| -> u64 {
        let list = HostList::new(CmdListHandle::from_parts(4210 + pass_idx as u32, 1));
        let scope = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("op scope");
        let pid = test_pipeline_id("heap_dynamic_pipe");
        let ctx = claim_bind_window(
            list.id(),
            list.unnamed(),
            pid,
            "heap_dynamic_pipe",
            ["bb20000000000001"],
        )
        .expect("claim bind window");
        let mut plan = ObservedBindPlan::from_context(ctx);
        plan.stages = vec![ObservedStageSnapshot {
            stage: v1::ShaderStageKind::Compute,
            shader_hash: "bb20000000000001".to_owned(),
        }];
        plan.textures.push(ObservedTextureBinding {
            stage: v1::ShaderStageKind::Compute,
            source: v1::BindingSourceKind::ResourceHeap,
            root_slot: 0,
            table_slot_offset: 3,
            writable_uav: false,
            title_gpu_va: 0,
            texture: CapturedTexture::Host(Arc::clone(&tex)),
            first_mip: 0,
            mip_count: 1,
            first_slice: 0,
            slice_count: 1,
            plane: 0,
            metadata_only: false,
            view_dxgi_format: DxgiFormat::R8G8B8A8_UNORM.0,
            component_mapping: 0,
        });
        plan.buffers.push(ObservedBufferBinding {
            stage: v1::ShaderStageKind::Compute,
            source: v1::BindingSourceKind::ResourceHeap,
            root_slot: 0,
            table_slot_offset: 7,
            writable_uav: false,
            title_gpu_va: 0x7200_0000,
            buffer: buf_id,
            byte_offset: 0,
            byte_len: 512,
            dxgi_format: DxgiFormat::R32G32B32A32_FLOAT.0,
            alias_barrier_needed: false,
            vb_stride: 0,
            buffer_shift: 0,
            buffer_stride: 16,
        });

        let dirty_before = SESSION_STATE.lock().unwrap().frame_budget.frame_dirty_bytes;
        mock.barriers.lock().unwrap().clear();
        mock.tex_copies.lock().unwrap().clear();
        mock.buf_copies.lock().unwrap().clear();
        assert!(plan_and_record_pass_capture(
            &host,
            mock,
            &list,
            list.unnamed(),
            plan,
            dispatch_meta(),
        ));
        drop(scope);
        let dirty_after = SESSION_STATE.lock().unwrap().frame_budget.frame_dirty_bytes;

        assert_eq!(mock.tex_copies.lock().unwrap().len(), usize::from(expect_copies));
        assert_eq!(mock.buf_copies.lock().unwrap().len(), usize::from(expect_copies));
        if !expect_copies {
            assert!(mock.barriers.lock().unwrap().is_empty(), "100% cache hit emits zero barriers");
            let d = list.deferred.lock().unwrap();
            assert!(d.micro_captures[0].staging.is_none(), "100% cache hit allocates zero staging");
        }

        let mut flight = InFlightSubmit { submission: pass_idx, ..Default::default() };
        list.attach_micro_captures_for_flight(&mut flight);
        list.note_submitted(pass_idx);
        if expect_copies {
            let staging = flight.micro_captures[0].staging.as_ref().expect("staging").buffer();
            let buf_copy = mock.buf_copies.lock().unwrap()[0];
            mock.write_buffer(staging, buf_copy.1 as usize, &vec![buf_fill; 512]);
            let tex_offset = match mock.tex_copies.lock().unwrap()[0].0 {
                TextureCopyLocation::PlacedFootprint { footprint, .. } => footprint.offset as usize,
                _ => panic!("expected PlacedFootprint dst"),
            };
            let tex_row = vec![tex_fill; 64];
            for y in 0..16usize {
                mock.write_buffer(staging, tex_offset + y * 256, &tex_row);
            }
        }
        host.finish_entry_work(&mut flight);
        dirty_after - dirty_before
    };

    let pass1_dirty = run_pass(1, 0xA1, 0xB1, true);
    assert_eq!(pass1_dirty, 1024 + 512, "pass 1 copies both unseen bindless resources");
    assert_eq!(host.micro_capture_hub().blob_cache().len(), 2);

    let pass2_dirty = run_pass(2, 0xFF, 0xFF, false);
    assert_eq!(pass2_dirty, 0, "pass 2 cache hit charges 0 bytes to frame budget");

    advance_frame_for_test(1);
    tex.bump_mutation_gen();
    tracker.bump(buf_id);
    let pass3_dirty = run_pass(3, 0xA2, 0xB2, true);
    assert_eq!(pass3_dirty, 1024 + 512, "pass 3 invalidation forces fresh GPU copies");

    tracker.retire(buf_id);

    let (read, blobs) = session.finish_and_read_strict_with_store();
    assert_eq!(read.capture.pipeline_inputs.len(), 3);
    assert!(read.capture.input_blobs.is_empty());
    let validated =
        validate_pipeline_inputs_with_store(&read.capture, Some(blobs.store())).expect("valid store");

    let tex1_hash = content_hash(&vec![0xA1u8; 1024]);
    let buf1_hash = content_hash(&vec![0xB1u8; 512]);
    let tex3_hash = content_hash(&vec![0xA2u8; 1024]);
    let buf3_hash = content_hash(&vec![0xB2u8; 512]);

    for (idx, (want_buf, want_tex)) in [
        (buf1_hash, tex1_hash),
        (buf1_hash, tex1_hash),
        (buf3_hash, tex3_hash),
    ]
    .into_iter()
    .enumerate()
    {
        let sample = &read.capture.pipeline_inputs[idx];
        assert!(sample.unsupported_bindings.is_empty());
        assert_eq!(sample.bindings.len(), 2);
        let buf_b = &sample.bindings[0];
        let tex_b = &sample.bindings[1];
        assert_eq!(buf_b.source, v1::BindingSourceKind::ResourceHeap as i32);
        assert_eq!(buf_b.root_slot, 0);
        assert_eq!(buf_b.table_slot_offset, 7);
        assert_eq!(buf_b.blob_sha256.as_slice(), want_buf.as_slice());
        assert_eq!(tex_b.source, v1::BindingSourceKind::ResourceHeap as i32);
        assert_eq!(tex_b.root_slot, 0);
        assert_eq!(tex_b.table_slot_offset, 3);
        assert_eq!(tex_b.blob_sha256.as_slice(), want_tex.as_slice());
    }
    assert_eq!(validated.external_blob_count(), 4);
}

use std::sync::Arc;
use std::sync::atomic::Ordering;

use vesuvite_gpu_abi::{
    BufferId, CmdListHandle, DxgiFormat, ImageId, ImageShape, ResourceDesc, SampleDesc,
};
use vesuvite_perf_format::{
    BlobStore, StrictReadLimits, content_hash, read_capture_strict_file_with_limits, v1,
    validate_pipeline_inputs_with_store,
};

use super::super::InFlightSubmit;
use super::blob_cache::{CachedBufferKey, CachedTextureKey, PersistedBlobCache};
use super::pass_cap::{
    LEGACY_MAX_PASS_CAPTURE_BYTES, effective_pass_cap, parse_capture_hash_envs_from,
    parse_max_pass_mib_str, resolve_session_hash_filter,
};
use super::test_support::{MockMicroCaptureBackend, SessionTestGuard, TempVeprof};
use super::*;

fn cfg_with(max_pass_bytes: u64, hash_filter: Vec<String>) -> v1::PipelineInputConfig {
    v1::PipelineInputConfig {
        enabled: true,
        max_samples_per_pipeline: 0,
        max_pass_bytes,
        max_staging_pool_bytes: MAX_GPU_STAGING_POOL_BYTES,
        max_host_backlog_bytes: 0,
        hash_filter,
        pair_selection: String::new(),
    }
}

fn make_plan(op_token: u64, session_id: u64, name: &str, hash: &str) -> ObservedBindPlan {
    ObservedBindPlan {
        op_token,
        session_id,
        pipeline_id: test_pipeline_id(name),
        pipeline_name: name.to_owned(),
        stages: vec![ObservedStageSnapshot {
            stage: v1::ShaderStageKind::Compute,
            shader_hash: hash.to_owned(),
        }],
        buffers: Vec::new(),
        textures: Vec::new(),
        samplers: Vec::new(),
        unsupported: Vec::new(),
        depth_bounds: None,
        raster_area: None,
        pair: None,
        records: None,
    }
}

fn meta() -> DispatchCaptureMeta {
    DispatchCaptureMeta {
        dispatch_kind: v1::DispatchKind::Dispatch,
        dispatch_args: vec![1, 1, 1],
        topology: 0,
        quad_bits: 0,
        stencil_ref: 0,
        blend_constants: Vec::new(),
        pso_state_hash: 0,
        graphics_state: None,
    }
}

fn tex_desc(width: u64, height: u32, array_size: u16, mips: u16, flags: u32) -> ResourceDesc {
    ResourceDesc {
        dimension: DIM_TEXTURE2D,
        width,
        height,
        depth_or_array_size: array_size,
        mip_levels: mips,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        flags,
        ..ResourceDesc::default()
    }
}

fn tex_binding(tex: &Arc<crate::resource::HostTexture>) -> ObservedTextureBinding {
    ObservedTextureBinding {
        stage: v1::ShaderStageKind::Compute,
        source: v1::BindingSourceKind::TableSrv,
        root_slot: 0,
        table_slot_offset: 0,
        writable_uav: false,
        title_gpu_va: 0x4100_0000,
        texture: CapturedTexture::Host(Arc::clone(tex)),
        first_mip: 0,
        mip_count: 1,
        first_slice: 0,
        slice_count: 1,
        plane: 0,
        metadata_only: false,
        view_dxgi_format: 0,
        component_mapping: 0,
    }
}

fn buf_binding(buffer: BufferId, byte_offset: u64, byte_len: u64) -> ObservedBufferBinding {
    ObservedBufferBinding {
        stage: v1::ShaderStageKind::Compute,
        source: v1::BindingSourceKind::TableSrv,
        root_slot: 0,
        table_slot_offset: 0,
        writable_uav: false,
        title_gpu_va: 0x5100_0000,
        buffer,
        byte_offset,
        byte_len,
        dxgi_format: 0,
        alias_barrier_needed: false,
        vb_stride: 0,
        buffer_shift: 0,
        buffer_stride: 0,
    }
}

#[test]
fn static_texture_cache_hit_skips_gpu_copy_and_bypasses_pass_cap() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprof::start(Some(cfg_with(MAX_PASS_CAPTURE_BYTES, Vec::new())));
    let sid = session.session_id();

    let img_id = ImageId::from_parts(3001, 1);
    let desc = tex_desc(16, 16, 1, 1, 0);
    mock.register_image(img_id, desc);
    let tex = crate::resource::HostTexture::test_with_shape_and_flags(
        img_id,
        ImageShape::of(&desc, false),
        crate::barriers::LAYOUT_COMMON,
        0,
        false,
    );
    let expected = vec![0xA7u8; 16 * 16 * 4];
    let expected_hash = content_hash(&expected);

    let list1 = HostList::new(CmdListHandle::from_parts(3010, 1));
    let mut plan1 = make_plan(1, sid, "tex_cache_pipe", "aa00112233445566");
    plan1.textures.push(tex_binding(&tex));
    mock.tex_copies.lock().unwrap().clear();
    assert!(record_claimed_for_test(&host, mock, &list1, list1.unnamed(), plan1, meta()));
    assert_eq!(mock.tex_copies.lock().unwrap().len(), 1);

    let mut flight1 = InFlightSubmit { submission: 1, ..Default::default() };
    list1.attach_micro_captures_for_flight(&mut flight1);
    list1.note_submitted(1);
    let staging_buf = flight1.micro_captures[0].staging.as_ref().expect("pass 1 staging").buffer();
    for y in 0..16usize {
        mock.write_buffer(staging_buf, y * 256, &expected[y * 64..(y + 1) * 64]);
    }
    host.finish_entry_work(&mut flight1);
    assert_eq!(host.micro_capture_hub().blob_cache().len(), 1);

    // Shrink pass cap below the 1024-byte texture: a cache hit charges 0 staging bytes and still succeeds.
    on_session_change(&InputCaptureState {
        generation: 100,
        session_id: sid,
        config: Some(cfg_with(128, Vec::new())),
        blob_dir: Some(session.blob_dir()),
    });

    let list2 = HostList::new(CmdListHandle::from_parts(3011, 1));
    let mut plan2 = make_plan(2, sid, "tex_cache_pipe", "aa00112233445566");
    plan2.textures.push(tex_binding(&tex));
    mock.barriers.lock().unwrap().clear();
    mock.tex_copies.lock().unwrap().clear();
    assert!(record_claimed_for_test(&host, mock, &list2, list2.unnamed(), plan2, meta()));
    assert!(mock.tex_copies.lock().unwrap().is_empty(), "cache hit skips cmd_copy_texture_region_host");
    assert!(mock.barriers.lock().unwrap().is_empty(), "100% cache hit emits zero barriers");
    {
        let d = list2.deferred.lock().unwrap();
        assert!(d.micro_captures[0].staging.is_none(), "100% cache hit allocates no staging");
        assert_eq!(d.micro_captures[0].sample.pass_captured_bytes, 1024);
        assert_eq!(d.micro_captures[0].sample.bindings[0].blob_sha256.as_slice(), expected_hash.as_slice());
    }
    let mut flight2 = InFlightSubmit { submission: 2, ..Default::default() };
    list2.attach_micro_captures_for_flight(&mut flight2);
    list2.note_submitted(2);
    host.finish_entry_work(&mut flight2);

    let (read, blobs) = session.finish_and_read_strict_with_store();
    assert!(read.capture.input_blobs.is_empty());
    assert_eq!(read.capture.pipeline_inputs.len(), 2);
    let validated =
        validate_pipeline_inputs_with_store(&read.capture, Some(blobs.store())).expect("valid external blobs");
    assert_eq!(validated.external_blob_count(), 1);
    assert_eq!(validated.blob_len(&expected_hash), Some(1024));
    assert_eq!(
        validated.read_blob(&expected_hash).expect("read").expect("present").as_ref(),
        expected.as_slice()
    );
    for sample in &read.capture.pipeline_inputs {
        assert_eq!(sample.pass_captured_bytes, 1024);
        assert_eq!(sample.bindings[0].blob_sha256.as_slice(), expected_hash.as_slice());
    }
}

#[test]
fn texture_bump_always_dirty_and_disk_eviction_force_fresh_gpu_copy() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprof::start(Some(cfg_with(MAX_PASS_CAPTURE_BYTES, Vec::new())));
    let sid = session.session_id();

    let img_id = ImageId::from_parts(3020, 1);
    let desc = tex_desc(8, 4, 1, 1, 0);
    mock.register_image(img_id, desc);
    let tex = crate::resource::HostTexture::test_with_shape_and_flags(
        img_id,
        ImageShape::of(&desc, false),
        crate::barriers::LAYOUT_COMMON,
        0,
        false,
    );

    let run_pass = |op: u64, fill: u8, expect_copy: bool| {
        let list = HostList::new(CmdListHandle::from_parts(3020 + op as u32, 1));
        let mut plan = make_plan(op, sid, "tex_inval_pipe", "bb00112233445566");
        plan.textures.push(tex_binding(&tex));
        mock.tex_copies.lock().unwrap().clear();
        assert!(record_claimed_for_test(&host, mock, &list, list.unnamed(), plan, meta()));
        assert_eq!(mock.tex_copies.lock().unwrap().len(), usize::from(expect_copy));
        let mut flight = InFlightSubmit { submission: op, ..Default::default() };
        list.attach_micro_captures_for_flight(&mut flight);
        list.note_submitted(op);
        if expect_copy {
            let staging = flight.micro_captures[0].staging.as_ref().unwrap().buffer();
            mock.fill_buffer(staging, fill);
        }
        host.finish_entry_work(&mut flight);
    };

    run_pass(1, 0x11, true);
    run_pass(2, 0x22, false);

    tex.bump_mutation_gen();
    run_pass(3, 0x33, true);
    run_pass(4, 0x44, false);

    // The recorder drops a sample whose blob is gone, so it must have written the four above first: their backlog is then free.
    let backlog = vesuvite_perf_format::effective_host_backlog_budget(u64::MAX);
    let written = (0..2000).any(|_| {
        std::thread::sleep(std::time::Duration::from_millis(5));
        recorder::try_reserve_pipeline_input_for(sid, backlog).is_ok()
    });
    assert!(written, "the recorder never wrote the first four samples");

    // Deleting the persisted file on disk must fail closed, trigger a fresh GPU copy, and re-persist the blob.
    let store = BlobStore::new(session.blob_dir());
    let hash3 = content_hash(&vec![0x33u8; 8 * 4 * 4]);
    let _ = std::fs::remove_file(store.sharded_path(&hash3));
    run_pass(5, 0x33, true);

    tex.mark_always_dirty();
    run_pass(6, 0x66, true);
    run_pass(7, 0x77, true);

    let (read, blobs) = session.finish_and_read_strict_with_store();
    assert_eq!(read.capture.pipeline_inputs.len(), 7);
    let validated =
        validate_pipeline_inputs_with_store(&read.capture, Some(blobs.store())).expect("valid");
    assert_eq!(
        validated
            .read_blob(&read.capture.pipeline_inputs[6].bindings[0].blob_sha256)
            .unwrap()
            .unwrap()
            .as_ref(),
        vec![0x77u8; 8 * 4 * 4].as_slice()
    );
}

#[test]
fn ineligible_rt_uav_depth_and_placed_textures_never_hit_cache() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprof::start(Some(cfg_with(MAX_PASS_CAPTURE_BYTES, Vec::new())));
    let sid = session.session_id();

    let cases = [
        (3040u32, 0x1u32, false, "rt"),
        (3041, 0x2, false, "depth_stencil"),
        (3042, 0x4, false, "uav"),
        (3043, 0x0, true, "placed"),
    ];
    for (idx, (id_num, flags, placed, label)) in cases.into_iter().enumerate() {
        let img_id = ImageId::from_parts(id_num, 1);
        let desc = tex_desc(8, 8, 1, 1, flags);
        mock.register_image(img_id, desc);
        let tex = crate::resource::HostTexture::test_with_shape_and_flags(
            img_id,
            ImageShape::of(&desc, false),
            crate::barriers::LAYOUT_COMMON,
            flags,
            placed,
        );
        assert!(!tex.is_cache_eligible(), "{label} must not be cache-eligible");

        for pass in 0..2u64 {
            let op = (idx as u64) * 10 + pass + 1;
            let list = HostList::new(CmdListHandle::from_parts(3050 + op as u32, 1));
            let mut plan = make_plan(op, sid, label, "cc00112233445566");
            plan.textures.push(tex_binding(&tex));
            mock.tex_copies.lock().unwrap().clear();
            assert!(record_claimed_for_test(&host, mock, &list, list.unnamed(), plan, meta()));
            assert_eq!(mock.tex_copies.lock().unwrap().len(), 1, "{label} pass {pass} must always copy");
            let mut flight = InFlightSubmit { submission: op, ..Default::default() };
            list.attach_micro_captures_for_flight(&mut flight);
            list.note_submitted(op);
            let staging = flight.micro_captures[0].staging.as_ref().unwrap().buffer();
            mock.fill_buffer(staging, 0x40 + pass as u8);
            host.finish_entry_work(&mut flight);
        }
    }
    assert_eq!(host.micro_capture_hub().blob_cache().len(), 0);
    let _ = session.finish_and_read_strict();
}

#[test]
fn tracked_buffer_cache_hit_invalidation_and_untracked_fail_closed() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprof::start(Some(cfg_with(MAX_PASS_CAPTURE_BYTES, Vec::new())));
    let sid = session.session_id();

    let tracker = crate::resource::buffer_dirty_tracker();
    let tracked_buf = BufferId::from_parts(3101, 1);
    let untracked_buf = BufferId::from_parts(3102, 1);
    tracker.retire(tracked_buf);
    tracker.retire(untracked_buf);
    tracker.register_tracked(tracked_buf);

    let run_buf = |op: u64, buf: BufferId, fill: u8, expect_copy: bool| {
        let list = HostList::new(CmdListHandle::from_parts(3110 + op as u32, 1));
        let mut plan = make_plan(op, sid, "buf_cache_pipe", "dd00112233445566");
        plan.buffers.push(buf_binding(buf, 0, 512));
        mock.buf_copies.lock().unwrap().clear();
        assert!(record_claimed_for_test(&host, mock, &list, list.unnamed(), plan, meta()));
        assert_eq!(mock.buf_copies.lock().unwrap().len(), usize::from(expect_copy));
        let mut flight = InFlightSubmit { submission: op, ..Default::default() };
        list.attach_micro_captures_for_flight(&mut flight);
        list.note_submitted(op);
        if expect_copy {
            let staging = flight.micro_captures[0].staging.as_ref().unwrap().buffer();
            mock.fill_buffer(staging, fill);
        }
        host.finish_entry_work(&mut flight);
    };

    run_buf(1, tracked_buf, 0x21, true);

    // Shrink cap below 512 bytes: cached tracked buffer still succeeds with 0 GPU copy.
    on_session_change(&InputCaptureState {
        generation: 200,
        session_id: sid,
        config: Some(cfg_with(64, Vec::new())),
        blob_dir: Some(session.blob_dir()),
    });
    run_buf(2, tracked_buf, 0x99, false);

    on_session_change(&InputCaptureState {
        generation: 201,
        session_id: sid,
        config: Some(cfg_with(MAX_PASS_CAPTURE_BYTES, Vec::new())),
        blob_dir: Some(session.blob_dir()),
    });
    tracker.bump(tracked_buf);
    run_buf(3, tracked_buf, 0x22, true);
    run_buf(4, tracked_buf, 0x99, false);

    // Untracked buffer fails closed and copies every time.
    run_buf(5, untracked_buf, 0x31, true);
    run_buf(6, untracked_buf, 0x32, true);

    tracker.retire(tracked_buf);

    let (read, blobs) = session.finish_and_read_strict_with_store();
    assert_eq!(read.capture.pipeline_inputs.len(), 6);
    assert!(read.capture.input_blobs.is_empty());
    let validated =
        validate_pipeline_inputs_with_store(&read.capture, Some(blobs.store())).expect("valid");
    assert_eq!(
        read.capture.pipeline_inputs[0].bindings[0].blob_sha256,
        read.capture.pipeline_inputs[1].bindings[0].blob_sha256
    );
    assert_eq!(
        read.capture.pipeline_inputs[2].bindings[0].blob_sha256,
        read.capture.pipeline_inputs[3].bindings[0].blob_sha256
    );
    assert_ne!(
        read.capture.pipeline_inputs[0].bindings[0].blob_sha256,
        read.capture.pipeline_inputs[2].bindings[0].blob_sha256
    );
    assert_eq!(
        validated
            .read_blob(&read.capture.pipeline_inputs[5].bindings[0].blob_sha256)
            .unwrap()
            .unwrap()
            .as_ref(),
        vec![0x32u8; 512].as_slice()
    );
}

#[test]
fn external_blob_store_round_trip_via_strict_limits_and_dir_switch_clears_cache() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprof::start(Some(cfg_with(MAX_PASS_CAPTURE_BYTES, Vec::new())));
    let sid = session.session_id();

    let buf_id = BufferId::from_parts(3150, 1);
    let tracker = crate::resource::buffer_dirty_tracker();
    tracker.retire(buf_id);
    tracker.register_tracked(buf_id);

    let list = HostList::new(CmdListHandle::from_parts(3151, 1));
    let mut plan = make_plan(1, sid, "ext_rt_pipe", "ee00112233445566");
    plan.buffers.push(buf_binding(buf_id, 0, 256));
    assert!(record_claimed_for_test(&host, mock, &list, list.unnamed(), plan, meta()));
    let mut flight = InFlightSubmit { submission: 1, ..Default::default() };
    list.attach_micro_captures_for_flight(&mut flight);
    list.note_submitted(1);
    let staging = flight.micro_captures[0].staging.as_ref().unwrap().buffer();
    let payload: Vec<u8> = (0..256u32).map(|i| (i * 7 + 3) as u8).collect();
    mock.write_buffer(staging, 0, &payload);
    host.finish_entry_work(&mut flight);
    assert_eq!(host.micro_capture_hub().blob_cache().len(), 1);

    // Switching blob_dir via on_session_change clears cache on next sync.
    let other_dir = std::env::temp_dir().join(format!("vesuvite-mc-other-blobs-{}", std::process::id()));
    on_session_change(&InputCaptureState {
        generation: 300,
        session_id: sid,
        config: Some(cfg_with(MAX_PASS_CAPTURE_BYTES, Vec::new())),
        blob_dir: Some(other_dir.clone()),
    });
    host.micro_capture_hub()
        .blob_cache()
        .sync_dir_and_epoch(Some(&other_dir), BLOB_CACHE_EPOCH.load(Ordering::Acquire));
    assert_eq!(host.micro_capture_hub().blob_cache().len(), 0);
    tracker.retire(buf_id);

    let (read, blobs) = session.finish_and_read_strict_with_store();
    assert!(read.capture.input_blobs.is_empty());
    assert!(blobs.blob_dir().is_dir(), "blobs written under <veprof-dir>/blobs");
    let reread = read_capture_strict_file_with_limits(blobs.path(), StrictReadLimits::default())
        .expect("read_capture_strict_file_with_limits");
    assert!(reread.capture.input_blobs.is_empty());
    let validated =
        validate_pipeline_inputs_with_store(&reread.capture, Some(blobs.store())).expect("validate");
    let expected_hash = content_hash(&payload);
    assert_eq!(validated.blob_len(&expected_hash), Some(256));
    assert_eq!(
        validated.read_blob(&expected_hash).expect("read_blob").expect("present").as_ref(),
        payload.as_slice()
    );
}

#[test]
fn effective_pass_cap_env_hash_filters_and_unpooled_targeted_staging() {
    assert_eq!(parse_max_pass_mib_str("0"), Some(u64::MAX));
    assert_eq!(parse_max_pass_mib_str(" unlimited "), Some(u64::MAX));
    assert_eq!(parse_max_pass_mib_str("UNCAPPED"), Some(u64::MAX));
    assert_eq!(parse_max_pass_mib_str("512"), Some(512 * 1024 * 1024));
    assert_eq!(parse_max_pass_mib_str(""), None);
    assert_eq!(parse_max_pass_mib_str("abc"), None);
    assert_eq!(parse_max_pass_mib_str("-1"), None);

    assert_eq!(effective_pass_cap(4096, Some(u64::MAX), false), u64::MAX);
    assert_eq!(effective_pass_cap(4096, Some(512 * 1024 * 1024), false), 512 * 1024 * 1024);
    assert_eq!(effective_pass_cap(4096, None, true), 4096);
    assert_eq!(effective_pass_cap(LEGACY_MAX_PASS_CAPTURE_BYTES, None, false), MAX_PASS_CAPTURE_BYTES);
    assert_eq!(effective_pass_cap(0, None, false), MAX_PASS_CAPTURE_BYTES);
    assert_eq!(effective_pass_cap(LEGACY_MAX_PASS_CAPTURE_BYTES, None, true), u64::MAX);
    assert_eq!(effective_pass_cap(0, None, true), u64::MAX);
    assert_eq!(effective_pass_cap(512 * 1024 * 1024, None, false), 512 * 1024 * 1024);

    assert_eq!(
        parse_capture_hash_envs_from(Some("5CF00DC39042EDAF"), Some("abcd1234,5cf00dc39042edaf")),
        vec!["5cf00dc39042edaf".to_owned(), "abcd1234".to_owned()]
    );
    let resolved = resolve_session_hash_filter(&[], Some("5cf00dc39042edaf"), None);
    assert!(resolved.contains("5cf00dc39042edaf"));
    let explicit = resolve_session_hash_filter(&["deadbeef".to_owned()], Some("5cf00dc39042edaf"), None);
    assert!(explicit.contains("deadbeef") && !explicit.contains("5cf00dc39042edaf"));

    // Targeted hash-filtered pass exceeding pool_cap allocates a one-off unpooled staging buffer and frees it immediately on drop.
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprof::start(Some(cfg_with(
        LEGACY_MAX_PASS_CAPTURE_BYTES,
        vec!["5cf00dc39042edaf".to_owned()],
    )));
    let sid = session.session_id();

    let huge_len = MAX_GPU_STAGING_POOL_BYTES + 8 * 1024 * 1024;
    let list = HostList::new(CmdListHandle::from_parts(3201, 1));
    let mut plan = make_plan(1, sid, "targeted_huge", "5cf00dc39042edaf");
    plan.buffers.push(buf_binding(BufferId::from_parts(3202, 1), 0, huge_len));
    assert!(record_claimed_for_test(&host, mock, &list, list.unnamed(), plan, meta()));
    assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0, "unpooled lease does not charge pool");
    let staging_id = list.deferred.lock().unwrap().micro_captures[0]
        .staging
        .as_ref()
        .expect("unpooled staging allocated")
        .buffer();
    assert_eq!(mock.destroy_count(staging_id), 0);
    list.reset();
    assert_eq!(mock.destroy_count(staging_id), 1, "unpooled staging destroys immediately on drop");
    assert!(host.micro_capture_hub().idle_staging_buffers().is_empty());
    assert_eq!(host.micro_capture_hub().charged_staging_bytes(), 0);
    let _ = session.finish_and_read_strict();
}

#[test]
fn host_texture_bracket_covers_unproven_layouts_twin_rest_and_512_subresources() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let list = HostList::new(CmdListHandle::from_parts(3300, 1));
    let desc = tex_desc(8, 8, 1, 1, 0);
    let shape = ImageShape::of(&desc, false);

    // Every previously-rejected unproven layout {1,2,3,4,6,7} is now Vulkan-sound.
    for (idx, layout) in [1u32, 2, 3, 4, 6, 7, 8, 19, 25, 29].into_iter().enumerate() {
        let tex = crate::resource::HostTexture::test_with_shape_and_flags(
            ImageId::from_parts(3310 + idx as u32, 1),
            shape,
            layout,
            0,
            false,
        );
        let got = host_texture_bracket(&host, &list, &tex, &tex_binding(&tex), 0, 0);
        assert!(
            matches!(got, Ok((_, o)) if o == layout),
            "layout {layout} should be accepted cleanly: {got:?}"
        );
    }

    // Twin rest=0x8 (UNORDERED_ACCESS), shader/copy rest, and unknown rest.
    let uav = crate::barriers::LAYOUT_UNORDERED_ACCESS;
    assert!(matches!(
        rest_texture_bracket(vesuvite_gpu_abi::ResourceState::UNORDERED_ACCESS.0),
        Ok((TextureBracketMode::Around(l), o)) if l == uav && o == uav
    ));
    assert!(matches!(
        rest_texture_bracket(vesuvite_gpu_abi::ResourceState::COPY_SOURCE.0),
        Ok((TextureBracketMode::LayoutFreeGlobalOnly, _))
    ));
    assert!(matches!(
        rest_texture_bracket(vesuvite_gpu_abi::ResourceState::ALL_SHADER_RESOURCE.0),
        Ok((TextureBracketMode::Around(6), 6))
    ));
    assert!(matches!(
        rest_texture_bracket(vesuvite_gpu_abi::ResourceState::RENDER_TARGET.0),
        Err((v1::UnsupportedBindingReason::ImageLayoutAmbiguous, ref d)) if d == "rest_texture_layout"
    ));

    // Non-placed vs placed LAYOUT_UNDEFINED and LAYOUT_DISPLAYED (31).
    let non_placed_undef = crate::resource::HostTexture::test_with_shape_and_flags(
        ImageId::from_parts(3350, 1),
        shape,
        crate::barriers::LAYOUT_UNDEFINED,
        0,
        false,
    );
    assert!(matches!(
        host_texture_bracket(&host, &list, &non_placed_undef, &tex_binding(&non_placed_undef), 0, 0),
        Ok((TextureBracketMode::LayoutFreeGlobalOnly, crate::barriers::LAYOUT_COMMON))
    ));
    let placed_undef = crate::resource::HostTexture::test_with_shape_and_flags(
        ImageId::from_parts(3351, 1),
        shape,
        crate::barriers::LAYOUT_UNDEFINED,
        0,
        true,
    );
    assert!(matches!(
        host_texture_bracket(&host, &list, &placed_undef, &tex_binding(&placed_undef), 0, 0),
        Ok((TextureBracketMode::LayoutFreeGlobalOnly, crate::barriers::LAYOUT_UNDEFINED))
    ));
    let swapchain = crate::resource::HostTexture::test_with_shape_and_flags(
        ImageId::from_parts(3352, 1),
        shape,
        LAYOUT_DISPLAYED,
        0,
        false,
    );
    assert!(matches!(
        host_texture_bracket(&host, &list, &swapchain, &tex_binding(&swapchain), 0, 0),
        Err((v1::UnsupportedBindingReason::ImageLayoutAmbiguous, ref d)) if d == "unproven_layout=31"
    ));

    // MAX_VIEW_SUBRESOURCES=1024 admits 212-subresource array views and rejects 1025.
    assert_eq!(MAX_VIEW_SUBRESOURCES, 1024);
    let session = TempVeprof::start(Some(cfg_with(MAX_PASS_CAPTURE_BYTES, Vec::new())));
    let sid = session.session_id();
    let arr_id = ImageId::from_parts(3360, 1);
    let arr_desc = tex_desc(4, 4, 212, 1, 0);
    mock.register_image(arr_id, arr_desc);
    let arr_tex = crate::resource::HostTexture::test_with_shape_and_flags(
        arr_id,
        ImageShape::of(&arr_desc, false),
        crate::barriers::LAYOUT_COMMON,
        0,
        false,
    );
    let mut plan_212 = make_plan(10, sid, "arr_212", "ff00112233445566");
    let mut b212 = tex_binding(&arr_tex);
    b212.slice_count = 212;
    plan_212.textures.push(b212);
    let list_212 = HostList::new(CmdListHandle::from_parts(3361, 1));
    assert!(record_claimed_for_test(&host, mock, &list_212, list_212.unnamed(), plan_212, meta()));
    {
        let d = list_212.deferred.lock().unwrap();
        assert_eq!(d.micro_captures[0].sample.bindings.len(), 212);
        assert!(d.micro_captures[0].sample.unsupported_bindings.is_empty());
    }
    list_212.reset();

    let big_id = ImageId::from_parts(3362, 1);
    let big_desc = tex_desc(4, 4, 1025, 1, 0);
    mock.register_image(big_id, big_desc);
    let big_tex = crate::resource::HostTexture::test_with_shape_and_flags(
        big_id,
        ImageShape::of(&big_desc, false),
        crate::barriers::LAYOUT_COMMON,
        0,
        false,
    );
    let mut plan_513 = make_plan(11, sid, "arr_513", "ff00112233445567");
    let mut b513 = tex_binding(&big_tex);
    b513.slice_count = 1025;
    plan_513.textures.push(b513);
    let list_513 = HostList::new(CmdListHandle::from_parts(3363, 1));
    assert!(record_claimed_for_test(&host, mock, &list_513, list_513.unnamed(), plan_513, meta()));
    {
        let d = list_513.deferred.lock().unwrap();
        assert!(d.micro_captures[0].sample.bindings.is_empty());
        assert_eq!(d.micro_captures[0].sample.unsupported_bindings.len(), 1);
        assert_eq!(
            d.micro_captures[0].sample.unsupported_bindings[0].reason,
            v1::UnsupportedBindingReason::MultiSubresourceView as i32
        );
    }
    list_513.reset();
    let _ = session.finish_and_read_strict();
}

#[test]
fn persisted_blob_cache_evicts_stale_generation_and_missing_files() {
    let dir = std::env::temp_dir().join(format!("vesuvite-mc-cache-unit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store = BlobStore::new(&dir);
    let cache = PersistedBlobCache::new();
    let data = vec![0x42u8; 64];
    let (sha, _) = store.put_bytes(&data).expect("put");
    let tkey = CachedTextureKey { image: ImageId::from_parts(1, 1), mip: 0, slice: 0, plane: 0 };
    let bkey = CachedBufferKey { buffer: BufferId::from_parts(2, 1), offset: 0, byte_len: 64 };

    cache.insert_texture(tkey, 1, sha, 64, store.root());
    cache.insert_buffer(bkey, 1, sha, store.root());
    assert_eq!(cache.lookup_texture(tkey, 1, 64, &store), Some(sha));
    assert_eq!(cache.lookup_buffer(bkey, 1, &store), Some(sha));
    assert_eq!(cache.lookup_texture(tkey, 2, 64, &store), None);
    assert_eq!(cache.len(), 1);

    std::fs::remove_file(store.sharded_path(&sha)).expect("remove blob");
    assert_eq!(cache.lookup_buffer(bkey, 1, &store), None);
    assert_eq!(cache.len(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_depth_copy_flushes_the_writes_of_both_planes() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprof::start(Some(cfg_with(MAX_PASS_CAPTURE_BYTES, Vec::new())));
    let id = ImageId::from_parts(3390, 1);
    let desc = ResourceDesc { format: DxgiFormat::D24_UNORM_S8_UINT, ..tex_desc(8, 8, 1, 1, 2) };
    mock.register_image(id, desc);
    // A device that only moves both planes to a new layout together.
    let tex = crate::resource::HostTexture::test_with_shape(id, ImageShape::of(&desc, false), crate::barriers::LAYOUT_COMMON);
    let list = HostList::new(CmdListHandle::from_parts(3391, 1));
    let (depth_read, depth_write) = (5, 4);
    list.stated(&tex, [0, 1, 0, 1, 0, 1], depth_read, false);
    list.stated(&tex, [0, 1, 0, 1, 1, 1], depth_write, false);
    let mut plan = make_plan(1, session.session_id(), "depth_flush", "ff00112233445599");
    plan.textures = [0, 1].map(|plane| ObservedTextureBinding { source: v1::BindingSourceKind::DepthBeforeDraw, plane, ..tex_binding(&tex) }).to_vec();
    mock.barriers.lock().unwrap().clear();
    assert!(record_claimed_for_test(&host, mock, &list, list.unnamed(), plan, meta()));
    let barriers = mock.barriers.lock().unwrap();
    let of_depth: Vec<_> = barriers.iter().flat_map(|(_, t, _)| t).filter(|t| t.image == id).collect();
    let [before, after] = of_depth.as_slice() else { panic!("{of_depth:?}") };
    let everything = (BarrierSync::ALL.0, BarrierAccess::COMMON.0);
    assert_eq!((before.sync[0], before.access[0]), everything, "the stencil plane may have been written");
    assert_eq!((after.sync[1], after.access[1]), everything);
    drop(barriers);
    list.reset();
    drop(session);
}

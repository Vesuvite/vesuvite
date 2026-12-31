use std::sync::Arc;
use std::sync::atomic::Ordering;

use vesuvite_gpu_abi::{
    BufferId, CmdListHandle, ComputePipelineDesc, DxgiFormat, HostBackend, ImageId, ImageShape,
    PipelineId, ResourceDesc, SampleDesc, ShaderBytecode, ShaderStage, ShaderTarget,
    StageBindingSchema, TextureCopyLocation,
};
use vesuvite_perf_format::{v1, validate_pipeline_inputs_with_store};

use super::super::{Host, HostList, InFlightSubmit, SideSendBatch};
use super::frame_budget::{DEFAULT_MAX_DIRTY_BYTES_PER_FRAME, FrameBudget};
use super::probe_state::{
    DecodedTouchedSlots, ProbeBindRequest, decide_heap_probe_on, decode_touched_slots,
};
use super::test_support::{MockMicroCaptureBackend, SessionTestGuard, TempVeprof};
use super::*;

fn set_slot_bit(words: &mut [u32], slot: u32) {
    let idx = (slot / 32) as usize;
    let bit = slot % 32;
    words[idx] |= 1u32 << bit;
}

fn write_slot_bits_to_mock(mock: &MockMicroCaptureBackend, buf: BufferId, slots: &[u32]) {
    let mut words = vec![0u32; PROBE_BITSET_BYTES / 4];
    for &slot in slots {
        set_slot_bit(&mut words, slot);
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    mock.write_buffer(buf, 0, &bytes);
}

fn enabled_cfg() -> v1::PipelineInputConfig {
    v1::PipelineInputConfig {
        enabled: true,
        max_samples_per_pipeline: 1,
        max_pass_bytes: MAX_PASS_CAPTURE_BYTES,
        max_staging_pool_bytes: MAX_GPU_STAGING_POOL_BYTES,
        max_host_backlog_bytes: 0,
        hash_filter: Vec::new(),
        pair_selection: String::new(),
    }
}

fn decide_compute_probe(
    host: &Host,
    mock: &'static MockMicroCaptureBackend,
    list: &HostList,
    pipeline_id: u64,
    pipeline_name: &str,
    shader_hash: &str,
    title_slot_limit: u32,
) -> HeapProbeBindDecision {
    decide_heap_probe_on(
        host.micro_capture_hub(),
        mock,
        |pid| mock.destroy_pipeline(pid),
        ProbeBindRequest {
            variant: 0,
            list_id: list.id(),
            cmd: list.unnamed(),
            pipeline_id,
            pipeline_name,
            title_slot_limit,
            compute: true,
            empty_is_an_answer: false,
        },
        [shader_hash],
        |backend, bitset_va, max_slot| {
            let desc = ComputePipelineDesc {
                cs: ShaderBytecode::new(
                    ShaderTarget::Spirv,
                    ShaderStage::Compute,
                    Arc::from([0u8; 4]),
                    pipeline_id,
                    None,
                ),
                schema: StageBindingSchema::default(),
                cache_key: pipeline_id,
            };
            backend
                .create_probe_compute_pipeline(&desc, bitset_va, max_slot)
                .map(Some)
        },
    )
}

fn tex_desc(width: u64, height: u32, format: DxgiFormat) -> ResourceDesc {
    ResourceDesc {
        dimension: DIM_TEXTURE2D,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        flags: 0,
        ..ResourceDesc::default()
    }
}

fn dispatch_meta(gs: Option<v1::GraphicsPipelineStateSnapshot>) -> DispatchCaptureMeta {
    DispatchCaptureMeta {
        dispatch_kind: v1::DispatchKind::Dispatch,
        dispatch_args: vec![1, 1, 1],
        topology: 0,
        quad_bits: 0,
        stencil_ref: 0,
        blend_constants: Vec::new(),
        pso_state_hash: 0x1234,
        graphics_state: gs,
    }
}

/// What lies in the places of the view heap that a snapshot asks for: an image at 42, else a buffer.
struct HeapFixture {
    tex: Arc<crate::resource::HostTexture>,
}

impl HeapFixture {
    const TEX_SLOT: u32 = 42;
    const BUF_SLOTS: [u32; 7] = [0, 1, 7, 500, 1024, 2048, 9999];

    fn new(mock: &MockMicroCaptureBackend) -> Self {
        let img = ImageId::from_parts(7500, 1);
        let desc = tex_desc(8, 8, DxgiFormat::R8G8B8A8_UNORM);
        mock.register_image(img, desc);
        let shape = ImageShape::of(&desc, false);
        Self { tex: crate::resource::HostTexture::test_with_shape_and_flags(img, shape, crate::barriers::LAYOUT_COMMON, 0, false) }
    }

    fn record_slots(&self, touched_slots: &[u32], plan: &mut ObservedBindPlan) {
        for &slot in touched_slots {
            if slot == Self::TEX_SLOT {
                plan.textures.push(ObservedTextureBinding {
                    stage: v1::ShaderStageKind::Compute,
                    source: v1::BindingSourceKind::ResourceHeap,
                    root_slot: 0,
                    table_slot_offset: slot,
                    writable_uav: false,
                    title_gpu_va: 0,
                    texture: CapturedTexture::Host(Arc::clone(&self.tex)),
                    first_mip: 0,
                    mip_count: 1,
                    first_slice: 0,
                    slice_count: 1,
                    plane: 0,
                    metadata_only: false,
                    view_dxgi_format: DxgiFormat::R8G8B8A8_UNORM.0,
                    component_mapping: 0,
                });
                continue;
            }
            let at = Self::BUF_SLOTS.iter().position(|&there| there == slot).expect("a place with a buffer") as u32;
            plan.buffers.push(ObservedBufferBinding {
                stage: v1::ShaderStageKind::Compute,
                source: v1::BindingSourceKind::ResourceHeap,
                root_slot: 0,
                table_slot_offset: slot,
                writable_uav: false,
                title_gpu_va: 0x9200_0000 + u64::from(at) * 0x1000,
                buffer: BufferId::from_parts(7600 + at, 1),
                byte_offset: 0,
                byte_len: 256,
                dxgi_format: DxgiFormat::R32G32B32A32_FLOAT.0,
                alias_barrier_needed: false,
                vb_stride: 0,
                buffer_shift: 0,
                buffer_stride: 16,
            });
        }
    }
}

fn populate_mock_staging(mock: &MockMicroCaptureBackend, staging: BufferId, fill: u8) {
    for &(dst, dst_off, _, _, size) in mock.buf_copies.lock().unwrap().iter() {
        if dst == staging {
            mock.write_buffer(staging, dst_off as usize, &vec![fill; size as usize]);
        }
    }
    for &(dst, _) in mock.tex_copies.lock().unwrap().iter() {
        if let TextureCopyLocation::PlacedFootprint { buffer, footprint } = dst
            && buffer == staging
        {
            let row = vec![fill; 32];
            for y in 0..8usize {
                mock.write_buffer(staging, footprint.offset as usize + y * 256, &row);
            }
        }
    }
}

#[test]
fn bitset_decode_extracts_exact_sorted_slots_and_detects_overflow() {
    let mut words = vec![0u32; PROBE_BITSET_BYTES / 4];
    for slot in [1024u32, 7, 524_287, 42, 10_000, 12_345] {
        set_slot_bit(&mut words, slot);
    }
    assert_eq!(
        decode_touched_slots(&words, 10_000),
        DecodedTouchedSlots { slots: vec![7, 42, 1024], overflowed: false }
    );

    let mut max_words = vec![0u32; PROBE_BITSET_BYTES / 4];
    set_slot_bit(&mut max_words, PROBE_MAX_SLOT - 1);
    set_slot_bit(&mut max_words, PROBE_MAX_SLOT);
    assert_eq!(
        decode_touched_slots(&max_words, u32::MAX),
        DecodedTouchedSlots { slots: vec![PROBE_MAX_SLOT - 1], overflowed: true }
    );
    assert_eq!(
        decode_touched_slots(&max_words, 0),
        DecodedTouchedSlots { slots: Vec::new(), overflowed: false }
    );

    let mut clean_high = vec![0u32; PROBE_BITSET_BYTES / 4];
    set_slot_bit(&mut clean_high, PROBE_MAX_SLOT - 1);
    assert_eq!(
        decode_touched_slots(&clean_high, PROBE_MAX_SLOT + 64),
        DecodedTouchedSlots { slots: vec![PROBE_MAX_SLOT - 1], overflowed: false }
    );
}

#[test]
fn end_to_end_two_pass_probe_bind_self_verify_publish_and_coverage_miss() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprof::start(Some(enabled_cfg()));
    let sid = session.session_id();
    set_frame_budget_for_test(FrameBudget::new(8, DEFAULT_MAX_DIRTY_BYTES_PER_FRAME));
    advance_frame_for_test(10);

    let heap_slots = 10_000u32;
    let heap = HeapFixture::new(mock);
    let list = HostList::new(CmdListHandle::from_parts(7100, 1));
    let pid1 = test_pipeline_id("bindless_shader_a");
    let pid2 = test_pipeline_id("bindless_shader_b");
    let pid_miss = test_pipeline_id("bindless_shader_miss");

    // Pass 1 for pid1: probe discovers [7, 42, 1024].
    let mut scope1 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("op scope");
    let HeapProbeBindDecision::RunProbe(ctx1) =
        decide_compute_probe(&host, mock, &list, pid1, "bindless_shader_a", "aaaa0001", heap_slots)
    else {
        panic!("expected RunProbe on unprobed pipeline");
    };
    assert_eq!(ctx1.session_id, sid);
    assert_eq!(ctx1.pipeline_id, pid1);
    assert_ne!(ctx1.probe_buffer, ctx1.zero_buffer);
    assert_ne!(ctx1.probe_buffer, ctx1.readback_buffer);
    assert_ne!(ctx1.readback_buffer, ctx1.zero_buffer);
    assert!(scope1.has_probe_context());
    assert_eq!(reserved_quota_for_test(pid1), 0, "Pass 1 probe must not spend sample quota");
    assert!(
        claim_bind_window(list.id(), list.unnamed(), pid1, "bindless_shader_a", ["aaaa0001"]).is_none(),
        "Pass 1 must disarm Pass 2 bind capture"
    );

    scope1.disarm_after_first_part();
    match decide_compute_probe(&host, mock, &list, pid1, "bindless_shader_a", "aaaa0001", heap_slots) {
        HeapProbeBindDecision::RunProbe(same) => {
            assert_eq!(same.op_token, ctx1.op_token);
            assert_eq!(same.probe_pipeline, ctx1.probe_pipeline);
        }
        other => panic!("split part 1 must keep probe pipeline bound, got {other:?}"),
    }

    let taken1 = scope1.take_probe_context().expect("probe ctx");
    list.push_probe_capture(PendingProbe::from_context(taken1));
    scope1.mark_probe_committed();
    drop(scope1);

    let scope_other = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("other scope");
    assert!(
        matches!(
            decide_compute_probe(&host, mock, &list, pid2, "bindless_shader_b", "bbbb0002", heap_slots),
            HeapProbeBindDecision::Skip
        ),
        "single active probe serializes concurrent pipelines"
    );
    drop(scope_other);

    let mut flight1 = InFlightSubmit { submission: 1, ..Default::default() };
    list.attach_micro_captures_for_flight(&mut flight1);
    assert_eq!(flight1.probe_captures.len(), 1);
    write_slot_bits_to_mock(mock, ctx1.readback_buffer, &[7, 42, 1024]);
    host.finish_entry_work(&mut flight1);

    // Pass 2 for pid1: self-verified snapshot of the learned places.
    mock.buf_copies.lock().unwrap().clear();
    mock.tex_copies.lock().unwrap().clear();
    let mut scope2 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("pass 2 scope");
    let HeapProbeBindDecision::RunVerifiedSnapshot { slots, probe_ctx } =
        decide_compute_probe(&host, mock, &list, pid1, "bindless_shader_a", "aaaa0001", heap_slots)
    else {
        panic!("expected RunVerifiedSnapshot on Pass 2");
    };
    assert_eq!(&*slots, &[7, 42, 1024]);
    assert_eq!(probe_ctx.probe_pipeline, ctx1.probe_pipeline);
    let pass2_ctx = claim_bind_window(list.id(), list.unnamed(), pid1, "bindless_shader_a", ["aaaa0001"])
        .expect("Pass 2 leaves ActiveOp armed for snapshot capture");
    let mut plan2 = ObservedBindPlan::from_context(pass2_ctx);
    plan2.stages.push(ObservedStageSnapshot {
        stage: v1::ShaderStageKind::Compute,
        shader_hash: "aaaa0001".to_owned(),
    });
    heap.record_slots(&slots, &mut plan2);
    let gs = v1::GraphicsPipelineStateSnapshot { num_render_targets: 1, ..Default::default() };
    assert!(plan_and_record_pass_capture(&host, mock, &list, list.unnamed(), plan2, dispatch_meta(Some(gs.clone()))));
    let taken2 = scope2.take_probe_context().expect("pass2 probe ctx");
    list.push_probe_capture(PendingProbe::from_context(taken2));
    scope2.mark_probe_committed();
    drop(scope2);

    let mut flight2 = InFlightSubmit { submission: 2, ..Default::default() };
    list.attach_micro_captures_for_flight(&mut flight2);
    assert_eq!(flight2.micro_captures.len(), 1);
    assert_eq!(flight2.probe_captures.len(), 1);
    assert_eq!(flight2.micro_captures[0].sample.graphics_state, Some(gs));
    let staging2 = flight2.micro_captures[0].staging.as_ref().expect("staging2").buffer();
    populate_mock_staging(mock, staging2, 0x3A);
    write_slot_bits_to_mock(mock, ctx1.readback_buffer, &[7, 42, 1024]);
    host.finish_entry_work(&mut flight2);
    assert_eq!(reserved_quota_for_test(pid1), 1);

    // Coverage miss on Pass 2 for pid_miss: actual [7, 42, 1024, 2048] vs expected [7, 42, 1024].
    let mut scope_m1 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("m1 scope");
    let HeapProbeBindDecision::RunProbe(ctx_m1) =
        decide_compute_probe(&host, mock, &list, pid_miss, "bindless_shader_miss", "cccc0003", heap_slots)
    else {
        panic!("expected RunProbe for pid_miss");
    };
    list.push_probe_capture(PendingProbe::from_context(scope_m1.take_probe_context().unwrap()));
    scope_m1.mark_probe_committed();
    drop(scope_m1);
    let mut flight_m1 = InFlightSubmit { submission: 3, ..Default::default() };
    list.attach_micro_captures_for_flight(&mut flight_m1);
    write_slot_bits_to_mock(mock, ctx_m1.readback_buffer, &[7, 42, 1024]);
    host.finish_entry_work(&mut flight_m1);

    mock.buf_copies.lock().unwrap().clear();
    mock.tex_copies.lock().unwrap().clear();
    let mut scope_m2 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("m2 scope");
    let HeapProbeBindDecision::RunVerifiedSnapshot { slots: m2_slots, .. } =
        decide_compute_probe(&host, mock, &list, pid_miss, "bindless_shader_miss", "cccc0003", heap_slots)
    else {
        panic!("expected RunVerifiedSnapshot for pid_miss Pass 2");
    };
    assert_eq!(&*m2_slots, &[7, 42, 1024]);
    let m2_ctx = claim_bind_window(list.id(), list.unnamed(), pid_miss, "bindless_shader_miss", ["cccc0003"])
        .expect("claim m2");
    let mut plan_m2 = ObservedBindPlan::from_context(m2_ctx);
    plan_m2.stages.push(ObservedStageSnapshot {
        stage: v1::ShaderStageKind::Compute,
        shader_hash: "cccc0003".to_owned(),
    });
    heap.record_slots(&m2_slots, &mut plan_m2);
    assert!(plan_and_record_pass_capture(&host, mock, &list, list.unnamed(), plan_m2, dispatch_meta(None)));
    list.push_probe_capture(PendingProbe::from_context(scope_m2.take_probe_context().unwrap()));
    scope_m2.mark_probe_committed();
    drop(scope_m2);
    let mut flight_m2 = InFlightSubmit { submission: 4, ..Default::default() };
    list.attach_micro_captures_for_flight(&mut flight_m2);
    write_slot_bits_to_mock(mock, ctx_m1.readback_buffer, &[7, 42, 1024, 2048]);
    host.finish_entry_work(&mut flight_m2);
    assert_eq!(reserved_quota_for_test(pid_miss), 0, "rejected Pass 2 must release quota for Pass 3");

    // Pass 3 for pid_miss: unions to [7, 42, 1024, 2048], self-verifies, and publishes!
    mock.buf_copies.lock().unwrap().clear();
    mock.tex_copies.lock().unwrap().clear();
    let mut scope_m3 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("m3 scope");
    let HeapProbeBindDecision::RunVerifiedSnapshot { slots: m3_slots, .. } =
        decide_compute_probe(&host, mock, &list, pid_miss, "bindless_shader_miss", "cccc0003", heap_slots)
    else {
        panic!("expected RunVerifiedSnapshot for pid_miss Pass 3");
    };
    assert_eq!(&*m3_slots, &[7, 42, 1024, 2048]);
    let m3_ctx = claim_bind_window(list.id(), list.unnamed(), pid_miss, "bindless_shader_miss", ["cccc0003"])
        .expect("claim m3");
    let mut plan_m3 = ObservedBindPlan::from_context(m3_ctx);
    plan_m3.stages.push(ObservedStageSnapshot {
        stage: v1::ShaderStageKind::Compute,
        shader_hash: "cccc0003".to_owned(),
    });
    heap.record_slots(&m3_slots, &mut plan_m3);
    assert!(plan_and_record_pass_capture(&host, mock, &list, list.unnamed(), plan_m3, dispatch_meta(None)));
    list.push_probe_capture(PendingProbe::from_context(scope_m3.take_probe_context().unwrap()));
    scope_m3.mark_probe_committed();
    drop(scope_m3);
    let mut flight_m3 = InFlightSubmit { submission: 5, ..Default::default() };
    list.attach_micro_captures_for_flight(&mut flight_m3);
    if let Some(lease) = flight_m3.micro_captures[0].staging.as_ref() {
        populate_mock_staging(mock, lease.buffer(), 0x5C);
    }
    write_slot_bits_to_mock(mock, ctx_m1.readback_buffer, &[7, 42, 1024, 2048]);
    host.finish_entry_work(&mut flight_m3);
    assert_eq!(reserved_quota_for_test(pid_miss), 1);

    let (read, blobs) = session.finish_and_read_strict_with_store();
    let validated =
        validate_pipeline_inputs_with_store(&read.capture, Some(blobs.store())).expect("valid veprof");
    assert_eq!(validated.samples.len(), 2, "only verified Pass 2 (pid1) and Pass 3 (pid_miss) publish");

    let mut pid1_slots: Vec<u32> = validated.samples[0]
        .bindings
        .iter()
        .filter(|b| b.source == v1::BindingSourceKind::ResourceHeap as i32)
        .map(|b| b.table_slot_offset)
        .collect();
    pid1_slots.sort_unstable();
    assert_eq!(pid1_slots, vec![7, 42, 1024]);

    let mut miss_slots: Vec<u32> = validated.samples[1]
        .bindings
        .iter()
        .filter(|b| b.source == v1::BindingSourceKind::ResourceHeap as i32)
        .map(|b| b.table_slot_offset)
        .collect();
    miss_slots.sort_unstable();
    assert_eq!(miss_slots, vec![7, 42, 1024, 2048]);

    host.quiesce_for_shutdown();
    assert_eq!(mock.destroy_count(ctx1.probe_buffer), 1);
    assert_eq!(mock.destroy_count(ctx1.readback_buffer), 1);
    assert_eq!(mock.destroy_count(ctx1.zero_buffer), 1);
    assert!(mock.destroyed_pipelines.lock().unwrap().contains(&ctx1.probe_pipeline));
}

#[test]
fn empty_pass1_probe_retries_then_marks_failed() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprof::start(Some(enabled_cfg()));
    let list = HostList::new(CmdListHandle::from_parts(7150, 1));
    let pid_empty = test_pipeline_id("always_empty_shader");
    let pid_recovers = test_pipeline_id("recovers_on_retry_shader");

    for attempt in 0..3 {
        let mut scope = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("scope");
        let HeapProbeBindDecision::RunProbe(ctx) =
            decide_compute_probe(&host, mock, &list, pid_empty, "always_empty_shader", "aa110001", 4096)
        else {
            panic!("attempt {attempt} must still run Pass 1 probe");
        };
        let pending = PendingProbe::from_context(scope.take_probe_context().unwrap());
        scope.mark_probe_committed();
        drop(scope);
        write_slot_bits_to_mock(mock, ctx.readback_buffer, &[]);
        assert!(host.micro_capture_hub().complete_probes(mock, &[pending]).rejected.is_empty());
    }
    let scope_after = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("after");
    assert!(
        matches!(
            decide_compute_probe(&host, mock, &list, pid_empty, "always_empty_shader", "aa110001", 4096),
            HeapProbeBindDecision::Skip
        ),
        "empty Pass 1 beyond retry limit must mark Failed"
    );
    drop(scope_after);

    let mut scope_r1 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("r1");
    let HeapProbeBindDecision::RunProbe(ctx_r1) =
        decide_compute_probe(&host, mock, &list, pid_recovers, "recovers_on_retry_shader", "aa110002", 4096)
    else {
        panic!("expected RunProbe");
    };
    let pending_r1 = PendingProbe::from_context(scope_r1.take_probe_context().unwrap());
    scope_r1.mark_probe_committed();
    drop(scope_r1);
    write_slot_bits_to_mock(mock, ctx_r1.readback_buffer, &[]);
    host.micro_capture_hub().complete_probes(mock, &[pending_r1]);

    let mut scope_r2 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("r2");
    let HeapProbeBindDecision::RunProbe(ctx_r2) =
        decide_compute_probe(&host, mock, &list, pid_recovers, "recovers_on_retry_shader", "aa110002", 4096)
    else {
        panic!("retry after single empty Pass 1 must run Pass 1 again");
    };
    let pending_r2 = PendingProbe::from_context(scope_r2.take_probe_context().unwrap());
    scope_r2.mark_probe_committed();
    drop(scope_r2);
    write_slot_bits_to_mock(mock, ctx_r2.readback_buffer, &[19]);
    host.micro_capture_hub().complete_probes(mock, &[pending_r2]);

    let scope_r3 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("r3");
    match decide_compute_probe(&host, mock, &list, pid_recovers, "recovers_on_retry_shader", "aa110002", 4096) {
        HeapProbeBindDecision::RunVerifiedSnapshot { slots, .. } => assert_eq!(&*slots, &[19]),
        other => panic!("expected RunVerifiedSnapshot after non-empty retry, got {other:?}"),
    }
    drop(scope_r3);
    host.quiesce_for_shutdown();
    drop(session);
}

#[test]
fn overflowed_probe_bitset_fails_closed_and_static_slots_union_cleanly() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprof::start(Some(enabled_cfg()));
    let list = HostList::new(CmdListHandle::from_parts(7160, 1));
    let high_limit = PROBE_MAX_SLOT + 128;

    let pid_ovf = test_pipeline_id("overflow_shader");
    let mut scope1 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("s1");
    let HeapProbeBindDecision::RunProbe(ctx1) =
        decide_compute_probe(&host, mock, &list, pid_ovf, "overflow_shader", "bb110001", high_limit)
    else {
        panic!("expected RunProbe");
    };
    let pending1 = PendingProbe::from_context(scope1.take_probe_context().unwrap());
    scope1.mark_probe_committed();
    drop(scope1);
    write_slot_bits_to_mock(mock, ctx1.readback_buffer, &[7, PROBE_MAX_SLOT]);
    assert!(host.micro_capture_hub().complete_probes(mock, &[pending1]).rejected.is_empty());

    let scope_after = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("after");
    assert!(
        matches!(
            decide_compute_probe(&host, mock, &list, pid_ovf, "overflow_shader", "bb110001", high_limit),
            HeapProbeBindDecision::Skip
        ),
        "overflowed Pass 1 must mark pipeline Failed"
    );
    drop(scope_after);

    *mock.probe_static_slots.lock().unwrap() = vec![300, 15, 15, high_limit + 5];
    let pid_static = test_pipeline_id("static_slots_shader");
    let mut scope_st = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("st");
    let HeapProbeBindDecision::RunProbe(ctx_st) =
        decide_compute_probe(&host, mock, &list, pid_static, "static_slots_shader", "bb110002", high_limit)
    else {
        panic!("expected RunProbe");
    };
    let pending_st = PendingProbe::from_context(scope_st.take_probe_context().unwrap());
    scope_st.mark_probe_committed();
    drop(scope_st);
    write_slot_bits_to_mock(mock, ctx_st.readback_buffer, &[7]);
    assert!(host.micro_capture_hub().complete_probes(mock, &[pending_st]).rejected.is_empty());

    let mut scope_st2 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("st2");
    let HeapProbeBindDecision::RunVerifiedSnapshot { slots, .. } =
        decide_compute_probe(&host, mock, &list, pid_static, "static_slots_shader", "bb110002", high_limit)
    else {
        panic!("expected RunVerifiedSnapshot with static_slots unioned");
    };
    assert_eq!(&*slots, &[7, 15, 300]);
    let pending_st2 = PendingProbe::from_context(scope_st2.take_probe_context().unwrap());
    scope_st2.mark_probe_committed();
    drop(scope_st2);
    write_slot_bits_to_mock(mock, ctx_st.readback_buffer, &[7, PROBE_MAX_SLOT]);
    let rejected = host.micro_capture_hub().complete_probes(mock, &[pending_st2.clone()]);
    assert_eq!(rejected.rejected, vec![pending_st2.op_token], "Pass 2 overflow must reject op_token and fail closed");

    host.quiesce_for_shutdown();
    drop(session);
}

#[test]
fn session_rollover_and_in_flight_fail_flight_preserve_active_probe_ownership() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session1 = TempVeprof::start(Some(enabled_cfg()));
    let list = HostList::new(CmdListHandle::from_parts(7170, 1));
    let pid1 = test_pipeline_id("rollover_shader_1");
    let pid2 = test_pipeline_id("rollover_shader_2");

    let mut scope1 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("s1");
    let HeapProbeBindDecision::RunProbe(ctx1) =
        decide_compute_probe(&host, mock, &list, pid1, "rollover_shader_1", "cc110001", 4096)
    else {
        panic!("expected RunProbe");
    };
    let pending1 = PendingProbe::from_context(scope1.take_probe_context().unwrap());
    scope1.mark_probe_committed();
    drop(scope1);

    // P1-1: sync_probe_session MUST NOT lock submit_lock (would deadlock under DeviceLost hang-drain).
    {
        let _submit_guard = host.submit_lock.lock().unwrap();
        host.sync_probe_session(0);
    }
    drop(session1);
    let session2 = TempVeprof::start(Some(enabled_cfg()));
    let sid2 = session2.session_id();
    host.sync_probe_session(sid2);

    // P1-2: active_probe from session1 is STILL in flight on the GPU, so session2 must Skip.
    let scope2 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("s2");
    assert!(
        matches!(
            decide_compute_probe(&host, mock, &list, pid2, "rollover_shader_2", "cc110002", 4096),
            HeapProbeBindDecision::Skip
        ),
        "session rollover must NOT clear active_probe while GPU probe is still in flight"
    );
    drop(scope2);
    assert!(
        mock.destroyed_pipelines.lock().unwrap().contains(&ctx1.probe_pipeline),
        "deferred pipeline from session1 is retired on safe path outside submit_lock"
    );

    // Completing session1's probe releases active_probe without polluting session2.
    write_slot_bits_to_mock(mock, ctx1.readback_buffer, &[11]);
    assert!(host.micro_capture_hub().complete_probes(mock, &[pending1]).rejected.is_empty());

    // Now session2 can acquire active_probe; test unsettled fail_flight keeps active_probe reserved.
    let mut scope3 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("s3");
    let HeapProbeBindDecision::RunProbe(_ctx2) =
        decide_compute_probe(&host, mock, &list, pid2, "rollover_shader_2", "cc110002", 4096)
    else {
        panic!("session2 probe should proceed once session1 GPU flight completed");
    };
    list.push_probe_capture(PendingProbe::from_context(scope3.take_probe_context().unwrap()));
    scope3.mark_probe_committed();
    drop(scope3);

    let mut accepted_flight = InFlightSubmit { fence_val: 50, submission: 50, ..Default::default() };
    list.attach_micro_captures_for_flight(&mut accepted_flight);
    let mut unsettled = host
        .fail_flight(accepted_flight, &mut SideSendBatch::default(), None, false, "inline wait failed")
        .expect("unsettled GPU flight must remain pending");
    assert_eq!(unsettled.probe_captures.len(), 1, "unsettled fail_flight must keep probe_captures");

    let scope4 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("s4");
    assert!(
        matches!(
            decide_compute_probe(&host, mock, &list, pid1, "rollover_shader_1", "cc110001", 4096),
            HeapProbeBindDecision::Skip
        ),
        "active_probe must remain held while failed GPU submission fence 50 is unretired"
    );
    drop(scope4);

    mock.set_fence_completed(host.fence, 50);
    host.finish_failed_entry_work(&mut unsettled);

    let scope5 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("s5");
    assert!(
        matches!(
            decide_compute_probe(&host, mock, &list, pid1, "rollover_shader_1", "cc110001", 4096),
            HeapProbeBindDecision::RunProbe(_)
        ),
        "active_probe is released once GPU fence 50 retires"
    );
    drop(scope5);
    host.quiesce_for_shutdown();
    drop(session2);
}

#[test]
fn probe_cancellation_on_refusal_and_failed_submit_reverts_to_unprobed_and_unblocks() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprof::start(Some(enabled_cfg()));

    let list = HostList::new(CmdListHandle::from_parts(7200, 1));
    let pid = test_pipeline_id("cancel_shader");

    {
        let mut scope = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("scope");
        let decision = decide_compute_probe(&host, mock, &list, pid, "cancel_shader", "cccc0001", 1024);
        assert!(matches!(decision, HeapProbeBindDecision::RunProbe(_)));
        let _taken = scope.take_probe_context().expect("ctx");
    }

    let mut scope_retry = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("retry scope");
    let HeapProbeBindDecision::RunProbe(ctx) =
        decide_compute_probe(&host, mock, &list, pid, "cancel_shader", "cccc0001", 1024)
    else {
        panic!("uncommitted probe drop must revert pipeline to Unprobed and unblock");
    };
    list.push_probe_capture(PendingProbe::from_context(scope_retry.take_probe_context().expect("ctx")));
    scope_retry.mark_probe_committed();
    drop(scope_retry);

    let mut failed_flight = InFlightSubmit { submission: 3, ..Default::default() };
    list.take_micro_captures_for_failed_submit(&mut failed_flight);
    assert_eq!(failed_flight.probe_captures.len(), 1);
    let _ = host.fail_flight(failed_flight, &mut SideSendBatch::default(), None, true, "submit failed");

    let scope_after_fail = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("after fail");
    let retry_after_fail = decide_compute_probe(&host, mock, &list, pid, "cancel_shader", "cccc0001", 1024);
    match retry_after_fail {
        HeapProbeBindDecision::RunProbe(ctx2) => {
            assert_eq!(ctx2.probe_pipeline, ctx.probe_pipeline, "cached probe pipeline is reused on retry");
        }
        other => panic!("pre-submit failed submit must revert pipeline to Unprobed, got {other:?}"),
    }
    drop(scope_after_fail);
    host.quiesce_for_shutdown();
    drop(session);
}

#[test]
fn probe_hang_drain_peeks_without_stealing_or_releasing_active_probe() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprof::start(Some(enabled_cfg()));

    let list = HostList::new(CmdListHandle::from_parts(7300, 1));
    let pid1 = test_pipeline_id("hung_probe_shader");
    let pid2 = test_pipeline_id("after_hang_shader");

    let mut scope = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("scope");
    let HeapProbeBindDecision::RunProbe(ctx) =
        decide_compute_probe(&host, mock, &list, pid1, "hung_probe_shader", "dddd0001", 2048)
    else {
        panic!("expected RunProbe");
    };
    let pending = PendingProbe::from_context(scope.take_probe_context().expect("ctx"));
    list.push_probe_capture(pending.clone());
    scope.mark_probe_committed();
    drop(scope);

    write_slot_bits_to_mock(mock, ctx.readback_buffer, &[13, 512]);
    let op_guard = host.micro_capture_hub().try_enter_backend_op().expect("op_guard");
    let drained = host
        .micro_capture_hub()
        .hang_drain_probes(&op_guard, mock, &[pending.clone()], false);
    assert_eq!(drained, 1);

    let maps_before = mock.map_calls.load(Ordering::SeqCst);
    let lost_drained = host
        .micro_capture_hub()
        .hang_drain_probes(&op_guard, mock, &[pending], true);
    assert_eq!(lost_drained, 0, "confirmed DeviceLost must skip reading undefined mapped bitset");
    assert_eq!(
        mock.map_calls.load(Ordering::SeqCst),
        maps_before,
        "confirmed DeviceLost must not call buffer_mapped_ptr on probe bitset"
    );
    drop(op_guard);

    let scope2 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("scope2");
    assert!(
        matches!(
            decide_compute_probe(&host, mock, &list, pid2, "after_hang_shader", "dddd0002", 2048),
            HeapProbeBindDecision::Skip
        ),
        "hang_drain_probes must NOT clear active_probe while GPU is hung"
    );
    assert!(
        matches!(
            decide_compute_probe(&host, mock, &list, pid1, "hung_probe_shader", "dddd0001", 2048),
            HeapProbeBindDecision::Skip
        ),
        "hang_drain_probes must NOT transition hung pipeline to Probed"
    );
    drop(scope2);

    let mut flight = InFlightSubmit { fence_val: 99, submission: 99, ..Default::default() };
    list.attach_micro_captures_for_flight(&mut flight);
    assert_eq!(flight.probe_captures.len(), 1);
    assert!(host.publish_in_flight(flight));
    {
        let _submit_guard = host.submit_lock.lock().unwrap();
        host.hang_drain_micro_captures();
    }
    assert_eq!(
        host.in_flight.lock().unwrap().entries[0].probe_captures.len(),
        1,
        "hang_drain_micro_captures must peek and keep probe_captures pinned on InFlightSubmit"
    );

    host.quiesce_for_shutdown();
    drop(session);
}

#[test]
fn probe_creation_failure_marks_failed_without_silent_fallback() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprof::start(Some(enabled_cfg()));

    let list = HostList::new(CmdListHandle::from_parts(7400, 1));
    let pid_bad = test_pipeline_id("unsupported_probe_shader");
    let pid_good = test_pipeline_id("supported_probe_shader");

    mock.fail_probe_pipeline.store(true, Ordering::Release);
    let scope1 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("scope1");
    let first = decide_compute_probe(&host, mock, &list, pid_bad, "unsupported_probe_shader", "eeee0001", 4096);
    assert!(matches!(first, HeapProbeBindDecision::Skip));
    assert!(!scope1.has_probe_context());
    drop(scope1);
    assert_eq!(mock.probe_pipeline_calls.lock().unwrap().len(), 1);

    mock.fail_probe_pipeline.store(false, Ordering::Release);
    let scope2 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("scope2");
    let repeat = decide_compute_probe(&host, mock, &list, pid_bad, "unsupported_probe_shader", "eeee0001", 4096);
    assert!(matches!(repeat, HeapProbeBindDecision::Skip), "Failed pipeline stays Failed without retry");
    drop(scope2);
    assert_eq!(mock.probe_pipeline_calls.lock().unwrap().len(), 1, "Failed pipeline must not recompile");

    let scope3 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("scope3");
    let other = decide_compute_probe(&host, mock, &list, pid_good, "supported_probe_shader", "eeee0002", 4096);
    assert!(
        matches!(other, HeapProbeBindDecision::RunProbe(ref c) if c.probe_pipeline != PipelineId::from_parts(0, 1)),
        "creation failure must not wedge active_probe for other pipelines"
    );
    drop(scope3);
    host.quiesce_for_shutdown();
    drop(session);
}

#[test]
fn hang_drain_skips_unverified_pass2_heap_capture_but_publishes_non_heap() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprof::start(Some(enabled_cfg()));
    set_frame_budget_for_test(FrameBudget::new(8, DEFAULT_MAX_DIRTY_BYTES_PER_FRAME));
    advance_frame_for_test(20);

    let heap_slots = 10_000u32;
    let heap = HeapFixture::new(mock);
    let list = HostList::new(CmdListHandle::from_parts(7450, 1));
    let pid_heap = test_pipeline_id("hung_pass2_heap_shader");
    let pid_plain = test_pipeline_id("hung_plain_shader");

    // Pass 1 for pid_heap completes so Pass 2 enters RunVerifiedSnapshot.
    let mut scope1 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("scope1");
    let HeapProbeBindDecision::RunProbe(ctx1) =
        decide_compute_probe(&host, mock, &list, pid_heap, "hung_pass2_heap_shader", "ff010001", heap_slots)
    else {
        panic!("expected RunProbe");
    };
    list.push_probe_capture(PendingProbe::from_context(scope1.take_probe_context().unwrap()));
    scope1.mark_probe_committed();
    drop(scope1);
    let mut flight1 = InFlightSubmit { submission: 1, ..Default::default() };
    list.attach_micro_captures_for_flight(&mut flight1);
    write_slot_bits_to_mock(mock, ctx1.readback_buffer, &[7, 42, 1024]);
    host.finish_entry_work(&mut flight1);

    // Pass 2 for pid_heap records both PendingMicroCapture and verification PendingProbe.
    mock.buf_copies.lock().unwrap().clear();
    mock.tex_copies.lock().unwrap().clear();
    let mut scope2 = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("scope2");
    let HeapProbeBindDecision::RunVerifiedSnapshot { slots, .. } =
        decide_compute_probe(&host, mock, &list, pid_heap, "hung_pass2_heap_shader", "ff010001", heap_slots)
    else {
        panic!("expected RunVerifiedSnapshot");
    };
    let heap_ctx = claim_bind_window(list.id(), list.unnamed(), pid_heap, "hung_pass2_heap_shader", ["ff010001"])
        .expect("claim heap pass2");
    let mut plan_heap = ObservedBindPlan::from_context(heap_ctx);
    plan_heap.stages.push(ObservedStageSnapshot {
        stage: v1::ShaderStageKind::Compute,
        shader_hash: "ff010001".to_owned(),
    });
    heap.record_slots(&slots, &mut plan_heap);
    assert!(plan_and_record_pass_capture(&host, mock, &list, list.unnamed(), plan_heap, dispatch_meta(None)));
    list.push_probe_capture(PendingProbe::from_context(scope2.take_probe_context().unwrap()));
    scope2.mark_probe_committed();
    drop(scope2);

    // Ordinary non-heap compute capture in the same hung flight.
    let scope_plain = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("scope_plain");
    let plain_ctx = claim_bind_window(list.id(), list.unnamed(), pid_plain, "hung_plain_shader", ["ff010002"])
        .expect("claim plain");
    let mut plan_plain = ObservedBindPlan::from_context(plain_ctx);
    plan_plain.stages.push(ObservedStageSnapshot {
        stage: v1::ShaderStageKind::Compute,
        shader_hash: "ff010002".to_owned(),
    });
    plan_plain.buffers.push(ObservedBufferBinding {
        stage: v1::ShaderStageKind::Compute,
        source: v1::BindingSourceKind::RootCbv,
        root_slot: 0,
        table_slot_offset: 0,
        writable_uav: false,
        title_gpu_va: 0x2000,
        buffer: BufferId::from_parts(7700, 1),
        byte_offset: 0,
        byte_len: 64,
        dxgi_format: 0,
        alias_barrier_needed: false,
        vb_stride: 0,
        buffer_shift: 0,
        buffer_stride: 0,
    });
    assert!(plan_and_record_pass_capture(&host, mock, &list, list.unnamed(), plan_plain, dispatch_meta(None)));
    drop(scope_plain);

    let mut hung = InFlightSubmit { fence_val: 101, submission: 101, ..Default::default() };
    list.attach_micro_captures_for_flight(&mut hung);
    assert_eq!(hung.micro_captures.len(), 2);
    assert_eq!(hung.probe_captures.len(), 1);
    for cap in &hung.micro_captures {
        if let Some(lease) = cap.staging.as_ref() {
            populate_mock_staging(mock, lease.buffer(), 0x77);
        }
    }
    assert!(host.publish_in_flight(hung));
    host.hang_drain_micro_captures();

    assert_eq!(reserved_quota_for_test(pid_heap), 0, "skipped unverified pass2 must release quota");
    assert_eq!(
        host.in_flight.lock().unwrap().entries[0].probe_captures.len(),
        1,
        "hang_drain must keep probe_captures pinned on InFlightSubmit"
    );

    let (read, blobs) = session.finish_and_read_strict_with_store();
    let validated =
        validate_pipeline_inputs_with_store(&read.capture, Some(blobs.store())).expect("valid veprof");
    assert_eq!(validated.samples.len(), 1, "unverified pass2 heap sample must NOT publish on hang_drain");
    assert_eq!(validated.samples[0].pipeline_id, pid_plain);

    host.quiesce_for_shutdown();
}

#[test]
fn a_bounded_number_of_pair_probes_is_built_at_once() {
    let mut mgr = super::probe_state::ProbeManager::default();
    assert_eq!(mgr.pair_probe_state(1, 10), None);
    assert!(mgr.begin_build(10, 2) && mgr.begin_build(11, 2));
    assert!(!mgr.begin_build(12, 2), "the third waits");
    // The builds of an ended capture still take their place.
    assert_eq!(mgr.pair_probe_state(2, 12), None);
    assert!(!mgr.begin_build(12, 2));
    mgr.end_build(1, 10);
    assert!(mgr.begin_build(12, 2));
    mgr.end_build(2, 12);
    assert_eq!(mgr.pair_probe_state(2, 12), Some(Err(super::pairs::Reason::ProbeFailed)), "a build that left nothing failed");
}

/// The view heap's places are the title's own in every frame, so what two draws touched is held as they marked it.
#[test]
fn places_of_two_probes_are_held_sorted_and_once() {
    let mut slots = vec![7, 42];
    super::probe_state::learn(&mut slots, [100, 42]);
    assert_eq!(slots, [7, 42, 100]);
}

/// A program on records may read push words alone: what the title bound is content enough.
#[test]
fn a_capture_on_records_without_a_binding_is_kept() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let _session = TempVeprof::start(Some(enabled_cfg()));
    set_frame_budget_for_test(FrameBudget::new(8, DEFAULT_MAX_DIRTY_BYTES_PER_FRAME));
    advance_frame_for_test(10);
    let list = HostList::new(CmdListHandle::from_parts(7110, 1));
    let kept = [("nothing_bound", None), ("on_records", Some(v1::RecordsBindSnapshot::default()))].map(|(name, records)| {
        let scope = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("op scope");
        let context = claim_bind_window(list.id(), list.unnamed(), test_pipeline_id(name), name, ["dd010001"]).expect("claimed");
        let mut plan = ObservedBindPlan::from_context(context);
        plan.stages.push(ObservedStageSnapshot { stage: v1::ShaderStageKind::Compute, shader_hash: "dd010001".to_owned() });
        plan.records = records;
        let kept = plan_and_record_pass_capture(&host, mock, &list, list.unnamed(), plan, dispatch_meta(None));
        drop(scope);
        kept
    });
    assert_eq!(kept, [false, true]);
    host.quiesce_for_shutdown();
}

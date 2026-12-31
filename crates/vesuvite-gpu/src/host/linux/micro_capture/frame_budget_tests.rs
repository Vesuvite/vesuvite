use vesuvite_gpu_abi::{BufferId, CmdListHandle};
use vesuvite_perf_format::v1;

use super::super::{Host, HostList};
use super::frame_budget::{
    DEFAULT_MAX_CAPTURES_PER_FRAME, DEFAULT_MAX_DIRTY_BYTES_PER_FRAME, FrameBudget,
    parse_max_dirty_bytes_str, parse_max_per_frame_str,
};
use super::test_support::{MockMicroCaptureBackend, SessionTestGuard};
use super::{
    DispatchCaptureMeta, MAX_PASS_CAPTURE_BYTES, ObservedBindPlan, ObservedBufferBinding,
    ObservedStageSnapshot, SESSION_STATE, advance_frame_for_test,
    begin_op_scope_if_window_open, capture_window_open, claim_bind_window,
    plan_and_record_pass_capture, reserved_quota_for_test, set_frame_budget_for_test,
    test_pipeline_id,
};

fn dispatch_meta() -> DispatchCaptureMeta {
    DispatchCaptureMeta {
        dispatch_kind: v1::DispatchKind::Dispatch,
        dispatch_args: vec![1, 1, 1],
        topology: 0,
        quad_bits: 0,
        stencil_ref: 0,
        blend_constants: Vec::new(),
        pso_state_hash: 0x42,
        graphics_state: None,
    }
}

fn enable_budget_session(session_id: u64, max_samples_per_pipeline: u32) {
    super::on_session_change(&vesuvite_perf_format::recorder::InputCaptureState {
        generation: 1,
        session_id,
        config: Some(v1::PipelineInputConfig {
            enabled: true,
            max_samples_per_pipeline,
            max_pass_bytes: MAX_PASS_CAPTURE_BYTES,
            max_staging_pool_bytes: 0,
            max_host_backlog_bytes: 0,
            hash_filter: Vec::new(),
            pair_selection: String::new(),
        }),
        blob_dir: None,
    });
}

fn record_unseen(
    host: &Host,
    mock: &'static MockMicroCaptureBackend,
    list: &HostList,
    pipeline_name: &str,
    shader_hash: &str,
    byte_len: u64,
) -> bool {
    let Some(scope) = begin_op_scope_if_window_open(list.id(), list.unnamed()) else {
        return false;
    };
    let pid = test_pipeline_id(pipeline_name);
    let Some(ctx) = claim_bind_window(list.id(), list.unnamed(), pid, pipeline_name, [shader_hash]) else {
        return false;
    };
    let src_buf = BufferId::from_parts(pid as u32, 1);
    let mut plan = ObservedBindPlan::from_context(ctx);
    plan.stages = vec![ObservedStageSnapshot {
        stage: v1::ShaderStageKind::Compute,
        shader_hash: shader_hash.to_owned(),
    }];
    plan.buffers = vec![ObservedBufferBinding {
        stage: v1::ShaderStageKind::Compute,
        source: v1::BindingSourceKind::RootCbv,
        root_slot: 0,
        table_slot_offset: 0,
        writable_uav: false,
        title_gpu_va: 0x2000,
        buffer: src_buf,
        byte_offset: 0,
        byte_len,
        dxgi_format: 0,
        alias_barrier_needed: false,
        vb_stride: 0,
        buffer_shift: 0,
        buffer_stride: 0,
    }];
    let ok = plan_and_record_pass_capture(host, mock, list, list.unnamed(), plan, dispatch_meta());
    drop(scope);
    ok
}

#[test]
fn env_parsers_validate_positive_integers() {
    assert_eq!(parse_max_per_frame_str("6"), Some(6));
    assert_eq!(parse_max_per_frame_str(" 12 "), Some(12));
    assert_eq!(parse_max_per_frame_str("0"), None);
    assert_eq!(parse_max_per_frame_str("bad"), None);

    assert_eq!(parse_max_dirty_bytes_str("32"), Some(32 * 1024 * 1024));
    assert_eq!(parse_max_dirty_bytes_str("0"), None);
    assert_eq!(parse_max_dirty_bytes_str("-1"), None);
}

#[test]
fn multiple_unseen_pipelines_capture_same_frame_up_to_count_cap() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    enable_budget_session(3001, 0);
    advance_frame_for_test(10);
    let list = HostList::new(CmdListHandle::from_parts(3001, 1));

    // Default budget allows 6 unseen pipelines in the exact same frame without waiting 1000ms.
    for i in 0..DEFAULT_MAX_CAPTURES_PER_FRAME {
        let name = format!("unseen_{i}");
        let hash = format!("aa{i:014x}");
        assert!(
            record_unseen(&host, mock, &list, &name, &hash, 4096),
            "pipeline {i} must capture on frame 10"
        );
    }
    assert!(!capture_window_open(), "7th capture blocked once count cap reached");
    assert!(!record_unseen(&host, mock, &list, "unseen_6", "aa00000000000006", 4096));

    // Advancing frame resets the budget and lets the 7th unseen pipeline capture immediately.
    advance_frame_for_test(1);
    assert!(capture_window_open());
    assert!(record_unseen(&host, mock, &list, "unseen_6", "aa00000000000006", 4096));

    // Already-captured pipelines never re-capture or consume budget in steady state.
    for i in 0..=DEFAULT_MAX_CAPTURES_PER_FRAME {
        let name = format!("unseen_{i}");
        let hash = format!("aa{i:014x}");
        assert!(
            !record_unseen(&host, mock, &list, &name, &hash, 4096),
            "seen pipeline {i} must not re-capture when max_samples_per_pipeline=0"
        );
    }
    let state = SESSION_STATE.lock().unwrap();
    assert_eq!(state.frame_budget.frame_captures, 1, "seen pipelines must not consume frame budget");
    drop(state);

    list.reset();
    drop(host);
}

#[test]
fn dirty_byte_budget_defers_overflow_and_never_starves_heavy_pass() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    enable_budget_session(3002, 0);
    set_frame_budget_for_test(FrameBudget::new(6, DEFAULT_MAX_DIRTY_BYTES_PER_FRAME));
    advance_frame_for_test(20);
    let list = HostList::new(CmdListHandle::from_parts(3002, 1));

    let mib = 1024 * 1024u64;
    // 20 MiB fits on frame 20.
    assert!(record_unseen(&host, mock, &list, "p_20m", "bb00000000000001", 20 * mib));
    assert!(capture_window_open(), "12 MiB still left in frame 20 budget");

    // 16 MiB would push frame 20 to 36 MiB > 32 MiB -> deferred without marking pipeline seen.
    assert!(!record_unseen(&host, mock, &list, "p_16m", "bb00000000000002", 16 * mib));
    assert_eq!(reserved_quota_for_test(test_pipeline_id("p_16m")), 0);
    assert!(capture_window_open(), "smaller pass can still fit remaining 12 MiB");

    // 12 MiB fills frame 20 exactly (20 + 12 = 32 MiB) and closes the frame window.
    assert!(record_unseen(&host, mock, &list, "p_12m", "bb00000000000003", 12 * mib));
    assert!(!capture_window_open(), "32 MiB dirty budget spent");

    // Next frame: a heavy 48 MiB pass (>32 MiB) is allowed when frame_captures == 0 (never starved).
    advance_frame_for_test(1);
    assert!(capture_window_open());
    assert!(record_unseen(&host, mock, &list, "p_48m", "bb00000000000004", 48 * mib));
    assert!(!capture_window_open(), "heavy pass marks frame dirty budget spent");
    assert!(!record_unseen(&host, mock, &list, "p_small", "bb00000000000005", 4096));

    // Following frame captures both previously deferred 16 MiB pass and small pass.
    advance_frame_for_test(1);
    assert!(record_unseen(&host, mock, &list, "p_16m", "bb00000000000002", 16 * mib));
    assert!(record_unseen(&host, mock, &list, "p_small", "bb00000000000005", 4096));

    list.reset();
    drop(host);
}

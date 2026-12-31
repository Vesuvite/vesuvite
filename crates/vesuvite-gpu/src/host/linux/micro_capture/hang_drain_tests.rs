use std::path::PathBuf;
use std::sync::Arc;

use vesuvite_gpu_abi::{BufferId, CmdListHandle};
use vesuvite_perf_format::{
    BlobStore, content_hash, read_capture_strict_bytes_with_blob_store, recorder,
    resolve_blob_dir, v1, validate_pipeline_inputs_with_store,
};

use super::super::{Host, HostList, InFlightSubmit};
use super::test_support::{MockMicroCaptureBackend, SessionTestGuard};
use super::{
    DispatchCaptureMeta, MAX_PASS_CAPTURE_BYTES, ObservedBindPlan, ObservedBufferBinding,
    ObservedStageSnapshot, StagedSliceKind, begin_op_scope_if_window_open,
    capture_window_open, claim_bind_window, plan_and_record_pass_capture, reserved_quota_for_test,
    test_pipeline_id,
};

struct TempCapture {
    dir: PathBuf,
    path: PathBuf,
    _guard: recorder::RecorderGuard,
}

impl TempCapture {
    fn start(tag: &str, hash_filter: Vec<String>, max_samples_per_pipeline: u32) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("vesuvite-mc-hang-{tag}-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("capture.veprof");
        let header = v1::RunHeader {
            pipeline_inputs: Some(v1::PipelineInputConfig {
                enabled: true,
                max_samples_per_pipeline,
                max_pass_bytes: MAX_PASS_CAPTURE_BYTES,
                max_staging_pool_bytes: 0,
                max_host_backlog_bytes: 0,
                hash_filter,
                pair_selection: String::new(),
            }),
            ..Default::default()
        };
        let guard = recorder::init_path(&path, header).expect("start recorder");
        Self { dir, path, _guard: guard }
    }

    fn session_id(&self) -> u64 {
        self._guard.session_id()
    }

    fn blob_store(&self) -> BlobStore {
        BlobStore::new(resolve_blob_dir(Some(&self.path)).expect("blob dir"))
    }
}

impl Drop for TempCapture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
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

fn record_targeted(
    host: &Host,
    mock: &'static MockMicroCaptureBackend,
    list: &HostList,
    pipeline_name: &str,
    shader_hash: &str,
    payload: &[u8],
) -> bool {
    assert!(capture_window_open(), "targeted filter must keep window open");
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
        title_gpu_va: 0x1000,
        buffer: src_buf,
        byte_offset: 0,
        byte_len: payload.len() as u64,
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
fn hang_drain_persists_in_flight_capture_and_prevents_double_drain() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let hub = Arc::clone(host.micro_capture_hub());
    let temp = TempCapture::start(
        "stall",
        vec!["5cf00dc39042edaf".to_owned()],
        0,
    );
    let sid = temp.session_id();
    let list = HostList::new(CmdListHandle::from_parts(2101, 1));
    let payload = vec![0xABu8; 128];

    assert!(record_targeted(
        &host,
        mock,
        &list,
        "hang_pipe",
        "5cf00dc39042edaf",
        &payload,
    ));
    let mut flight = InFlightSubmit {
        fence_val: 99,
        submission: 42,
        ..Default::default()
    };
    list.take_micro_captures_for_failed_submit(&mut flight);
    assert_eq!(flight.micro_captures.len(), 1);
    let staging_id = flight.micro_captures[0].staging.as_ref().expect("staging lease").buffer();
    let StagedSliceKind::Buffer { staging_offset, .. } = flight.micro_captures[0].slices[0].kind else {
        panic!("expected buffer slice");
    };
    mock.write_buffer(staging_id, staging_offset as usize, &payload);
    host.in_flight.lock().unwrap().entries.push_back(flight);

    host.hang_drain_micro_captures();
    assert!(
        host.in_flight.lock().unwrap().entries[0].micro_captures.is_empty(),
        "hang-drain must take in-flight captures"
    );
    assert!(
        hub.idle_staging_buffers().is_empty(),
        "hang-drain must never recycle staging buffers"
    );
    assert_eq!(
        reserved_quota_for_test(test_pipeline_id("hang_pipe")),
        0,
        "quota slot released after drain"
    );

    // Second stall call must be a safe no-op without double-draining or panicking.
    host.hang_drain_micro_captures();
    assert_eq!(recorder::session_id(), 0, "veprof finalized by hang-drain");

    let bytes = std::fs::read(&temp.path).expect("read finalized veprof");
    let store = temp.blob_store();
    let read = read_capture_strict_bytes_with_blob_store(
        &bytes,
        vesuvite_perf_format::StrictReadLimits::default(),
        Some(store.clone()),
    )
    .expect("strict read hang-drained veprof");
    let validated =
        validate_pipeline_inputs_with_store(&read.capture, Some(store)).expect("validate inputs");
    assert_eq!(validated.samples.len(), 1);
    assert_eq!(validated.samples[0].submission_id, 42);
    assert_eq!(validated.samples[0].bindings.len(), 1);
    assert_eq!(validated.samples[0].bindings[0].blob_sha256, content_hash(&payload));
    assert_eq!(read.capture.footers.last().expect("footer").stop_reason, "hang_drain");
    let _ = sid;

    host.in_flight.lock().unwrap().entries.clear();
    drop(host);
}

#[test]
fn targeted_hash_filter_captures_consecutive_dispatches_before_reap() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let temp = TempCapture::start(
        "targeted",
        vec!["0a5ecfee6b79e13b".to_owned(), "5cf00dc39042edaf".to_owned()],
        0,
    );
    let list = HostList::new(CmdListHandle::from_parts(2102, 1));
    let payload_a = vec![0x11u8; 64];
    let payload_b = vec![0x22u8; 64];

    assert!(record_targeted(
        &host,
        mock,
        &list,
        "first_pipe",
        "0a5ecfee6b79e13b",
        &payload_a,
    ));
    assert!(record_targeted(
        &host,
        mock,
        &list,
        "second_pipe",
        "5cf00dc39042edaf",
        &payload_b,
    ));

    let mut flight = InFlightSubmit {
        fence_val: 100,
        submission: 77,
        ..Default::default()
    };
    list.take_micro_captures_for_failed_submit(&mut flight);
    assert_eq!(flight.micro_captures.len(), 2, "both targeted dispatches captured in same submission/window");
    for (cap, payload) in flight.micro_captures.iter().zip([&payload_a, &payload_b]) {
        let staging_id = cap.staging.as_ref().expect("staging lease").buffer();
        let StagedSliceKind::Buffer { staging_offset, .. } = cap.slices[0].kind else {
            panic!("expected buffer slice");
        };
        mock.write_buffer(staging_id, staging_offset as usize, payload);
    }
    host.in_flight.lock().unwrap().entries.push_back(flight);
    host.hang_drain_micro_captures();

    let bytes = std::fs::read(&temp.path).expect("read veprof");
    let store = temp.blob_store();
    let read = read_capture_strict_bytes_with_blob_store(
        &bytes,
        vesuvite_perf_format::StrictReadLimits::default(),
        Some(store.clone()),
    )
    .expect("strict read");
    let validated =
        validate_pipeline_inputs_with_store(&read.capture, Some(store)).expect("validate");
    assert_eq!(validated.samples.len(), 2);
    assert_eq!(validated.samples[0].bindings[0].blob_sha256, content_hash(&payload_a));
    assert_eq!(validated.samples[1].bindings[0].blob_sha256, content_hash(&payload_b));

    host.in_flight.lock().unwrap().entries.clear();
    drop(host);
}

#[test]
fn hang_drain_with_zero_in_flight_captures_still_finalizes_veprof() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let temp = TempCapture::start(
        "empty",
        vec!["5cf00dc39042edaf".to_owned()],
        0,
    );
    let sid = temp.session_id();
    assert_ne!(sid, 0, "active veprof session required");
    assert!(host.in_flight.lock().unwrap().entries.is_empty());

    host.hang_drain_micro_captures();
    assert_eq!(recorder::session_id(), 0, "veprof finalized even with 0 in-flight captures");

    let bytes = std::fs::read(&temp.path).expect("read finalized veprof");
    let read = vesuvite_perf_format::read_capture_strict_bytes(&bytes)
        .expect("strict read finalized empty veprof");
    assert_eq!(read.capture.footers.last().expect("footer").stop_reason, "hang_drain");
    assert!(read.capture.pipeline_inputs.is_empty());

    drop(host);
}

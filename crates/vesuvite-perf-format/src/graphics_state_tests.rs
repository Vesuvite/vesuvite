use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier, MutexGuard};
use std::thread;
use std::time::Duration;

use flate2::Compression;
use flate2::write::GzEncoder;
use prost::Message;

use crate::reader::{
    ReadError, read_capture_strict_bytes, read_capture_strict_file, validate_pipeline_inputs,
};
use crate::recorder::{
    PipelineInputSubmission, Publish, RECORDER_UNIT_LOCK, begin_drain_for, finish_for, init_path,
    record_pipeline_input_for, session_id, wait_draining_timeout,
};
use crate::v1::{
    BindingSourceKind, BlendStateSnapshot, BoundResourceInput, Capture, DepthStencilStateSnapshot,
    DispatchKind, FORMAT, GraphicsPipelineStateSnapshot, InputLayoutElementSnapshot,
    PipelineInputBlob, PipelineInputConfig, PipelineInputSample, RasterizerStateSnapshot,
    RenderTargetBlendSnapshot, ResourceKind, RunFooter, RunHeader, ShaderStageKind,
    StageInputSnapshot, StencilOpSnapshot, StringEntry,
};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct RecorderTestGuard {
    _lock: MutexGuard<'static, ()>,
}

impl RecorderTestGuard {
    fn acquire() -> Self {
        let lock = RECORDER_UNIT_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let active = session_id();
        if active != 0 {
            let _ = finish_for(active, "test_pre_cleanup");
        }
        assert!(wait_draining_timeout(Duration::from_secs(5)));
        Self { _lock: lock }
    }
}

impl Drop for RecorderTestGuard {
    fn drop(&mut self) {
        let active = session_id();
        if active != 0 {
            let _ = finish_for(active, "test_post_cleanup");
        }
        let _ = wait_draining_timeout(Duration::from_secs(5));
    }
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "veprof_gfx_state_{tag}_{}_{}",
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn input_enabled_header() -> RunHeader {
    RunHeader {
        git_commit: "gfx-state-test".into(),
        pipeline_inputs: Some(PipelineInputConfig {
            enabled: true,
            max_samples_per_pipeline: 8,
            max_pass_bytes: 10 << 20,
            max_staging_pool_bytes: 64 << 20,
            max_host_backlog_bytes: 0,
            hash_filter: Vec::new(),
            pair_selection: String::new(),
        }),
        ..Default::default()
    }
}

fn sample_graphics_state() -> GraphicsPipelineStateSnapshot {
    GraphicsPipelineStateSnapshot {
        blend: Some(BlendStateSnapshot {
            alpha_to_coverage: false,
            independent_blend: true,
            targets: vec![
                RenderTargetBlendSnapshot {
                    blend_enable: false,
                    logic_op_enable: false,
                    src_blend: 1,
                    dst_blend: 0,
                    blend_op: 1,
                    src_blend_alpha: 1,
                    dst_blend_alpha: 0,
                    blend_op_alpha: 1,
                    logic_op: 4,
                    write_mask: 0x0f,
                },
                RenderTargetBlendSnapshot {
                    blend_enable: true,
                    logic_op_enable: false,
                    src_blend: 5,
                    dst_blend: 6,
                    blend_op: 1,
                    src_blend_alpha: 2,
                    dst_blend_alpha: 3,
                    blend_op_alpha: 2,
                    logic_op: 0,
                    write_mask: 0x07,
                },
            ],
        }),
        sample_mask: 0,
        rasterizer: Some(RasterizerStateSnapshot {
            fill_mode: 3,
            cull_mode: 3,
            front_ccw: true,
            depth_bias: -1000,
            depth_bias_clamp: 0.25,
            slope_scaled_depth_bias: -1.5,
            depth_clip_enable: true,
            forced_sample_count: 0,
            conservative_raster: 0,
        }),
        depth_stencil: Some(DepthStencilStateSnapshot {
            depth_enable: false,
            depth_write_mask: 0,
            depth_func: 4,
            stencil_enable: true,
            stencil_read_mask: 0xff,
            stencil_write_mask: 0x0f,
            front: Some(StencilOpSnapshot {
                fail_op: 1,
                depth_fail_op: 2,
                pass_op: 3,
                func: 8,
            }),
            back: Some(StencilOpSnapshot {
                fail_op: 1,
                depth_fail_op: 1,
                pass_op: 4,
                func: 6,
            }),
            depth_bounds_test_enable: true,
        }),
        input_layout: vec![
            InputLayoutElementSnapshot {
                semantic_name: "POSITION".into(),
                semantic_index: 0,
                dxgi_format: 6,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            InputLayoutElementSnapshot {
                semantic_name: "NORMAL".into(),
                semantic_index: 0,
                dxgi_format: 10,
                input_slot: 0,
                aligned_byte_offset: 12,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            InputLayoutElementSnapshot {
                semantic_name: "TEXCOORD".into(),
                semantic_index: 2,
                dxgi_format: 16,
                input_slot: 1,
                aligned_byte_offset: 0,
                input_slot_class: 1,
                instance_data_step_rate: 1,
            },
        ],
        index_strip_cut: 2,
        topology_type: 3,
        num_render_targets: 4,
        rt_formats: vec![28, 0, 87, 0],
        depth_format: 45,
        sample_count: 1,
        sample_quality: 0,
    }
}

fn make_submission(graphics_state: Option<GraphicsPipelineStateSnapshot>) -> PipelineInputSubmission {
    let blob = PipelineInputBlob::from_bytes(b"gfx-state-vertex-payload".to_vec());
    PipelineInputSubmission {
        pipeline_name: "pso_graphics_state".into(),
        stage_shader_hashes: vec!["1111222233334444".into(), "5555666677778888".into()],
        unsupported_details: Vec::new(),
        sample: PipelineInputSample {
            timestamp_ns: 42_000,
            frame_index: 9,
            submission_id: 3,
            list_id: 2,
            pipeline_id: 0x600D_F00D,
            dispatch_kind: DispatchKind::DrawIndexed as i32,
            dispatch_args: vec![36, 1, 0, 0, 0],
            topology: 4,
            quad_bits: 0x0f,
            pass_captured_bytes: blob.byte_len,
            stages: vec![
                StageInputSnapshot {
                    stage: ShaderStageKind::Vertex as i32,
                    user_data: vec![1, 2],
                    inline_dwords: 2,
                    ..Default::default()
                },
                StageInputSnapshot {
                    stage: ShaderStageKind::Pixel as i32,
                    user_data: vec![3],
                    inline_dwords: 1,
                    ..Default::default()
                },
            ],
            bindings: vec![BoundResourceInput {
                stage: ShaderStageKind::Vertex as i32,
                source: BindingSourceKind::VertexBuffer as i32,
                resource_kind: ResourceKind::Buffer as i32,
                root_slot: 0,
                title_gpu_va: 0x1000_0000,
                byte_len: blob.byte_len,
                blob_sha256: blob.sha256.clone(),
                vb_stride: 24,
                ..Default::default()
            }],
            stencil_ref: 0x3a,
            blend_constants: vec![0.0, 0.25, 0.5, 1.0],
            pso_state_hash: 0xCAFE_BABE_1234_5678,
            graphics_state,
            ..Default::default()
        },
        blobs: vec![blob],
    }
}

fn make_capture_with_graphics_state(
    graphics_state: Option<GraphicsPipelineStateSnapshot>,
) -> Capture {
    let blob = PipelineInputBlob::from_bytes(b"gfx-state-capture-payload".to_vec());
    Capture {
        format: FORMAT,
        headers: vec![input_enabled_header()],
        strings: vec![
            StringEntry {
                id: 1,
                value: "pso_graphics_state".into(),
            },
            StringEntry {
                id: 2,
                value: "1111222233334444".into(),
            },
        ],
        input_blobs: vec![blob.clone()],
        pipeline_inputs: vec![PipelineInputSample {
            timestamp_ns: 100,
            frame_index: 1,
            submission_id: 1,
            list_id: 1,
            pipeline_id: 0x600D_F00D,
            pipeline_name_id: 1,
            sample_index: 0,
            dispatch_kind: DispatchKind::Draw as i32,
            dispatch_args: vec![3, 1, 0, 0],
            topology: 4,
            pass_captured_bytes: blob.byte_len,
            stages: vec![StageInputSnapshot {
                stage: ShaderStageKind::Vertex as i32,
                shader_hash_id: 2,
                user_data: vec![7],
                inline_dwords: 1,
            }],
            bindings: vec![BoundResourceInput {
                stage: ShaderStageKind::Vertex as i32,
                source: BindingSourceKind::VertexBuffer as i32,
                resource_kind: ResourceKind::Buffer as i32,
                title_gpu_va: 0x2000_0000,
                byte_len: blob.byte_len,
                blob_sha256: blob.sha256,
                ..Default::default()
            }],
            stencil_ref: 5,
            blend_constants: vec![1.0, 0.0, 0.0, 1.0],
            pso_state_hash: 0x1234,
            graphics_state,
            ..Default::default()
        }],
        footers: vec![RunFooter {
            end_unix_ms: 1000,
            stop_reason: "done".into(),
            input_samples_written: 1,
            input_blobs_written: 1,
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn gzip_bytes(raw: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(raw).expect("gzip write");
    enc.finish().expect("gzip finish")
}

fn push_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8 & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[test]
fn populated_graphics_state_round_trips_strict_file() {
    let _lock = RecorderTestGuard::acquire();
    let tmp = TempDirGuard::new("roundtrip");
    let path = tmp.join("populated.veprof");

    let guard = init_path(&path, input_enabled_header()).expect("init capture");
    let sid = guard.session_id();
    let expected_gs = sample_graphics_state();

    assert_eq!(
        record_pipeline_input_for(sid, make_submission(Some(expected_gs.clone()))),
        Publish::Accepted
    );
    assert_eq!(finish_for(sid, "done"), Ok(true));
    drop(guard);

    let read = read_capture_strict_file(&path).expect("strict read populated graphics_state");
    assert!(read.finished);
    assert!(!read.truncated);
    validate_pipeline_inputs(&read.capture).expect("validate populated graphics_state");
    assert_eq!(read.capture.pipeline_inputs.len(), 1);
    let sample = &read.capture.pipeline_inputs[0];
    assert_eq!(sample.stencil_ref, 0x3a);
    assert_eq!(sample.blend_constants, vec![0.0, 0.25, 0.5, 1.0]);
    assert_eq!(sample.pso_state_hash, 0xCAFE_BABE_1234_5678);
    assert_eq!(sample.graphics_state, Some(expected_gs));
}

#[test]
fn legacy_sample_without_graphics_state_round_trips_as_none() {
    let _lock = RecorderTestGuard::acquire();
    let tmp = TempDirGuard::new("legacy");
    let path = tmp.join("legacy.veprof");

    let guard = init_path(&path, input_enabled_header()).expect("init legacy capture");
    let sid = guard.session_id();
    assert_eq!(
        record_pipeline_input_for(sid, make_submission(None)),
        Publish::Accepted
    );
    assert_eq!(finish_for(sid, "done"), Ok(true));
    drop(guard);

    let read = read_capture_strict_file(&path).expect("strict read legacy file");
    validate_pipeline_inputs(&read.capture).expect("validate legacy file");
    assert_eq!(read.capture.pipeline_inputs.len(), 1);
    assert_eq!(read.capture.pipeline_inputs[0].graphics_state, None);

    let legacy_cap = make_capture_with_graphics_state(None);
    let parsed = read_capture_strict_bytes(&gzip_bytes(&legacy_cap.encode_to_vec()))
        .expect("strict read legacy bytes");
    assert_eq!(parsed.capture.pipeline_inputs.len(), 1);
    assert_eq!(parsed.capture.pipeline_inputs[0].graphics_state, None);
}

#[test]
fn oversized_graphics_state_rejected_by_recorder_and_strict_reader() {
    let _lock = RecorderTestGuard::acquire();
    let tmp = TempDirGuard::new("oversized");
    let path = tmp.join("oversized.veprof");

    let guard = init_path(&path, input_enabled_header()).expect("init capture");
    let sid = guard.session_id();

    let mut too_many_rt_formats = sample_graphics_state();
    too_many_rt_formats.rt_formats = vec![28; 9];

    let mut too_many_num_rts = sample_graphics_state();
    too_many_num_rts.num_render_targets = 9;

    let mut too_many_blend_targets = sample_graphics_state();
    too_many_blend_targets.blend = Some(BlendStateSnapshot {
        alpha_to_coverage: false,
        independent_blend: true,
        targets: vec![RenderTargetBlendSnapshot::default(); 9],
    });

    let mut too_many_input_layout = sample_graphics_state();
    too_many_input_layout.input_layout = (0..65)
        .map(|i| InputLayoutElementSnapshot {
            semantic_name: format!("ATTR_{i}"),
            semantic_index: i,
            dxgi_format: 6,
            ..Default::default()
        })
        .collect();

    let mut oversized_semantic = sample_graphics_state();
    oversized_semantic.input_layout[0].semantic_name = "S".repeat(257);

    let cases: [(&str, u64, GraphicsPipelineStateSnapshot); 5] = [
        ("graphics_state_rt_formats", 8, too_many_rt_formats),
        ("graphics_state_num_render_targets", 8, too_many_num_rts),
        ("graphics_state_blend_targets", 8, too_many_blend_targets),
        ("graphics_state_input_layout", 64, too_many_input_layout),
        ("graphics_state_semantic_name", 256, oversized_semantic),
    ];

    for (expected_kind, expected_limit, bad_gs) in cases {
        assert_eq!(
            record_pipeline_input_for(sid, make_submission(Some(bad_gs.clone()))),
            Publish::Failed,
            "recorder must reject {expected_kind}"
        );

        let cap = make_capture_with_graphics_state(Some(bad_gs));
        assert!(
            matches!(
                validate_pipeline_inputs(&cap),
                Err(ReadError::InvalidSample { sample_index: 0, .. })
            ),
            "post-decode validator must reject {expected_kind}"
        );

        let gz = gzip_bytes(&cap.encode_to_vec());
        assert!(
            matches!(
                read_capture_strict_bytes(&gz),
                Err(ReadError::LimitExceeded { kind, limit })
                    if kind == expected_kind && limit == expected_limit
            ),
            "strict wire precheck must reject {expected_kind}"
        );
    }

    assert_eq!(finish_for(sid, "done"), Ok(true));
    drop(guard);

    let read = read_capture_strict_file(&path).expect("empty valid capture still reads");
    assert!(read.capture.pipeline_inputs.is_empty());
}

#[test]
fn strict_reader_rejects_malformed_and_split_graphics_state_wire() {
    let base_cap = make_capture_with_graphics_state(None);
    let mut bad_wire_sample = base_cap.pipeline_inputs[0].encode_to_vec();
    push_varint(&mut bad_wire_sample, (20u64 << 3) | 0);
    push_varint(&mut bad_wire_sample, 1);
    let mut raw_cap = Capture {
        pipeline_inputs: Vec::new(),
        ..base_cap.clone()
    }
    .encode_to_vec();
    push_varint(&mut raw_cap, (13u64 << 3) | 2);
    push_varint(&mut raw_cap, bad_wire_sample.len() as u64);
    raw_cap.extend_from_slice(&bad_wire_sample);
    assert!(matches!(
        read_capture_strict_bytes(&gzip_bytes(&raw_cap)),
        Err(ReadError::CorruptProtobuf(_))
    ));

    let half_gs = GraphicsPipelineStateSnapshot {
        rt_formats: vec![28; 5],
        ..Default::default()
    }
    .encode_to_vec();
    let mut split_sample = base_cap.pipeline_inputs[0].encode_to_vec();
    for _ in 0..2 {
        push_varint(&mut split_sample, (20u64 << 3) | 2);
        push_varint(&mut split_sample, half_gs.len() as u64);
        split_sample.extend_from_slice(&half_gs);
    }
    let mut split_cap = Capture {
        pipeline_inputs: Vec::new(),
        ..base_cap
    }
    .encode_to_vec();
    push_varint(&mut split_cap, (13u64 << 3) | 2);
    push_varint(&mut split_cap, split_sample.len() as u64);
    split_cap.extend_from_slice(&split_sample);
    assert!(matches!(
        read_capture_strict_bytes(&gzip_bytes(&split_cap)),
        Err(ReadError::LimitExceeded {
            kind: "graphics_state_rt_formats",
            limit: 8,
        })
    ));
}

#[test]
fn finish_for_signal_writes_valid_footer_and_gzip_trailer() {
    let _lock = RecorderTestGuard::acquire();
    let tmp = TempDirGuard::new("signal_finish");
    let path = tmp.join("signal.veprof");

    let guard = init_path(&path, input_enabled_header()).expect("init signal capture");
    let sid = guard.session_id();
    let expected_gs = sample_graphics_state();

    assert_eq!(
        record_pipeline_input_for(sid, make_submission(Some(expected_gs.clone()))),
        Publish::Accepted
    );
    assert_eq!(finish_for(sid, "signal"), Ok(true));
    drop(guard);

    let read = read_capture_strict_file(&path).expect("strict read after finish_for(signal)");
    assert!(read.finished);
    assert!(!read.truncated);
    assert_eq!(read.capture.footers.len(), 1);
    assert_eq!(read.capture.footers[0].stop_reason, "signal");
    assert_eq!(read.capture.footers[0].input_samples_written, 1);
    validate_pipeline_inputs(&read.capture).expect("validate capture after signal finish");
    assert_eq!(read.capture.pipeline_inputs.len(), 1);
    assert_eq!(read.capture.pipeline_inputs[0].graphics_state, Some(expected_gs));
}

#[test]
fn wait_draining_timeout_handles_idle_timeout_and_wakeup() {
    let _lock = RecorderTestGuard::acquire();
    assert!(wait_draining_timeout(Duration::ZERO));

    let tmp = TempDirGuard::new("wait_drain");
    let path = tmp.join("wait_drain.veprof");
    let guard = init_path(&path, input_enabled_header()).expect("init drain capture");
    let sid = guard.session_id();

    let drain = begin_drain_for(sid).expect("begin drain");
    assert!(!wait_draining_timeout(Duration::from_millis(20)));

    let barrier = Arc::new(Barrier::new(2));
    let thread_barrier = Arc::clone(&barrier);
    let finisher = thread::spawn(move || {
        thread_barrier.wait();
        drain.finish("signal")
    });

    barrier.wait();
    assert!(wait_draining_timeout(Duration::from_secs(5)));
    finisher
        .join()
        .expect("finisher thread did not panic")
        .expect("drain finish succeeded");
    drop(guard);

    let read = read_capture_strict_file(&path).expect("strict read after drained finish");
    assert!(read.finished);
    assert_eq!(read.capture.footers.len(), 1);
    assert_eq!(read.capture.footers[0].stop_reason, "signal");
}

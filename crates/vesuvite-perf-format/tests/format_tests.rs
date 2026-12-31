use std::borrow::Cow;
use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use flate2::write::GzEncoder;
use flate2::{Compression, Crc};
use prost::Message;
use vesuvite_perf_format::v1::{
    BarrierSiteCount, BindingSourceKind, BoundResourceInput, Capture, CounterDef, CounterKind,
    CounterSample, DispatchKind, FramePhase, FrameSample, LtoStats, MemorySnapshot,
    PipelineInputBlob, PipelineInputConfig, PipelineInputSample, PlacedArenaStats,
    PrepPhaseBreakdown, QueueKind, ResourceKind, RunFooter, RunHeader, Set0UploadStats,
    ShaderStageKind, ShaderTimingBlock, ShaderTimingEntry, SlowFrameRecord, StageInputSnapshot,
    StringEntry, SubsystemSnapshot, TransferStats, UnsupportedBinding, UnsupportedBindingReason,
    VkMemPools,
};
use vesuvite_perf_format::recorder::Publish;
use vesuvite_perf_format::{
    BLOB_DIR_ENV, BlobPutOutcome, BlobStore, CaptureField, CaptureWriter, CounterReporter, FORMAT,
    Interner, MAX_HOST_INPUT_BACKLOG_BYTES, PREP_PHASE_NAMES, PROTO3_MAX_FIELD_NUMBER,
    PipelineInputSubmission, ReadError, Registry, SlowRing, StrictReadLimits, StringTable,
    WriterThread, content_hash, elapsed_ns, finish, init_path, is_recording, read_capture_bytes,
    read_capture_file, read_capture_strict_bytes, read_capture_strict_bytes_with_blob_store,
    read_capture_strict_bytes_with_limits, read_capture_strict_file,
    read_capture_strict_file_with_blob_store, read_capture_strict_file_with_limits,
    read_capture_strict_reader, record_counters, record_frame, record_memory,
    record_pipeline_input_for, record_shader_timings, record_subsystem, registry, resolve_blob_dir,
    session_blob_dir_for, update_header, validate_pipeline_inputs,
    validate_pipeline_inputs_with_store,
};

static RECORDER_TEST_LOCK: Mutex<()> = Mutex::new(());

fn sample_frame(idx: u64, frame_us: u64) -> FrameSample {
    let phases = [
        10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140,
    ];
    FrameSample {
        frame_index: idx,
        timestamp_ns: idx * 16_666_666,
        phase: FramePhase::FramePhase3d as i32,
        frame_us,
        prep_us: 1_050,
        submit_us: 300,
        sync_us: 400,
        reap_us: 150,
        present_wait_us: 500,
        in_flight: 2,
        exec_calls: 12,
        desc_writes: 512,
        draws: 340,
        dispatches: 28,
        prep_phases: Some(PrepPhaseBreakdown::from_array(phases)),
        cpu_us: frame_us / 2,
        card_us: frame_us / 2,
    }
}

fn sample_memory(ts: u64) -> MemorySnapshot {
    MemorySnapshot {
        timestamp_ns: ts,
        rss_mb: 4096,
        pss_mb: 3900,
        anon_mb: 2800,
        anon_huge_mb: 512,
        title_va_mb: 8192,
        vram_mb: 6144,
        vram_budget_mb: 12288,
        vkmem: Some(VkMemPools {
            streamed_mb: 100,
            textures_mb: 2500,
            copies_mb: 64,
            fed_heap_mb: 512,
            ray_tracing_mb: 256,
            bind_mb: 32,
            upload_mb: 128,
            read_back_mb: 16,
            alias_pool_mb: 1024,
            other_mb: 48,
        }),
        slabs: 42,
        slab_used_mb: 3100,
        slab_spare_mb: 400,
        placed: Some(PlacedArenaStats {
            count: 16,
            mb: 1024,
            made: 20,
            placed: 180,
            taken_out: 12,
            alive_count: 14,
            alive_mb: 896,
            closes_nothing_sent: 3,
        }),
        non_local_mb: 256,
        slab_spare_count: 5,
    }
}

#[test]
fn full_round_trip_all_message_types() {
    let mut env_flags = HashMap::new();
    env_flags.insert("VSV_VEPROF".into(), "test.veprof".into());

    let header = RunHeader {
        git_commit: "deadbeef".into(),
        gpu_name: "RTX 4090".into(),
        driver_version: "570.0".into(),
        vulkan_version: "1.4.303".into(),
        os: "linux".into(),
        arch: "x86_64".into(),
        card_budget_mb: 24576,
        placed_arenas: true,
        card_times: true,
        display_mode: "windowed".into(),
        start_unix_ms: 1_700_000_000_000,
        env_flags,
        build_profile: "release".into(),
        ..Default::default()
    };

    let mut labels = HashMap::new();
    labels.insert("queue".into(), "direct".into());
    let counter_def = CounterDef {
        id: 0,
        name_id: 1,
        unit_id: 2,
        kind: CounterKind::Counter as i32,
        labels,
    };
    let counter_sample = CounterSample {
        timestamp_ns: 1_000_000,
        raw_values: vec![42],
    };
    let frame = sample_frame(7, 16_500);
    let mem = sample_memory(2_000_000);
    let subsys = SubsystemSnapshot {
        timestamp_ns: 3_000_000,
        vk_set0_upload: Some(Set0UploadStats {
            holds: 10,
            wait_ns_sum: 1000,
            wait_ns_max: 250,
            held_ns_sum: 5000,
            held_ns_max: 900,
            staged_batches: 33,
            staged_bytes: 65536,
            upload_grows: 1,
        }),
        lto: Some(LtoStats {
            queued: 12,
            swapped: 10,
            failed: 0,
            dropped_full: 1,
            link_ms: 480,
        }),
        barrier_sites: vec![BarrierSiteCount {
            site_name_id: 3,
            calls: 99,
            ended_pass: 4,
            back_to_back: 2,
            img: 50,
            buf: 30,
            mem: 10,
            lay: 9,
        }],
        transfers: Some(TransferStats {
            small_sends_count: 15,
            small_sends_bytes: 4096,
            readbacks_count: 2,
            readbacks_bytes: 8192,
        }),
    };
    let shaders = ShaderTimingBlock {
        timestamp_ns: 4_000_000,
        window_id: 1,
        frame_start: 0,
        frame_end: 60,
        entries: vec![ShaderTimingEntry {
            shader_name_id: 4,
            queue_kind: QueueKind::Compute as i32,
            gpu_us_total: 12345,
            invocations: 60,
            longest_us: 420,
            overlapped: 0,
        }],
    };
    let slow = SlowFrameRecord {
        frame_index: 7,
        timestamp_ns: frame.timestamp_ns,
        phase: frame.phase,
        frame_us: 90_000,
        threshold_us: 50_000,
        sample: Some(frame),
        trigger_sync_us: 400,
        trigger_present_wait_us: 500,
        trigger_prep_us: 1_050,
        trigger_desc_writes: 512,
        trigger_reason_id: 5,
    };
    let footer = RunFooter {
        end_unix_ms: 1_700_000_010_000,
        total_frames: 60,
        dropped_messages: 0,
        stop_reason: "normal".into(),
        ..Default::default()
    };

    let mut writer = CaptureWriter::new(Vec::new()).unwrap();
    writer.write(CaptureField::Header(header.clone())).unwrap();
    for (id, val) in [
        (1, "vk_draws"),
        (2, "ops"),
        (3, "flush_barrier"),
        (4, "cs_cull_0x1234"),
        (5, "frame"),
    ] {
        writer
            .write(CaptureField::String(StringEntry {
                id,
                value: val.into(),
            }))
            .unwrap();
    }
    writer
        .write(CaptureField::CounterDef(counter_def.clone()))
        .unwrap();
    writer
        .write(CaptureField::CounterSample(counter_sample.clone()))
        .unwrap();
    writer.write(CaptureField::Frame(frame)).unwrap();
    writer.write(CaptureField::Memory(mem)).unwrap();
    writer
        .write(CaptureField::Subsystem(subsys.clone()))
        .unwrap();
    writer
        .write(CaptureField::ShaderTiming(shaders.clone()))
        .unwrap();
    writer.write(CaptureField::SlowFrame(slow)).unwrap();
    writer.write(CaptureField::Footer(footer.clone())).unwrap();
    let bytes = writer.finish().unwrap();

    let read = read_capture_bytes(&bytes).unwrap();
    assert!(!read.truncated);
    assert!(read.finished);
    assert_eq!(read.capture.format, FORMAT);
    assert_eq!(read.capture.headers, vec![header]);
    assert_eq!(read.capture.counter_defs, vec![counter_def]);
    assert_eq!(read.capture.counter_samples, vec![counter_sample]);
    assert_eq!(read.capture.frames, vec![frame]);
    assert_eq!(
        read.capture.frames[0]
            .prep_phases
            .as_ref()
            .unwrap()
            .to_array(),
        frame.prep_phases.as_ref().unwrap().to_array()
    );
    assert_eq!(PREP_PHASE_NAMES.len(), 14);
    assert_eq!(read.capture.memory_snapshots, vec![mem]);
    assert_eq!(read.capture.subsystem_snapshots, vec![subsys]);
    assert_eq!(read.capture.shader_timings, vec![shaders]);
    assert_eq!(read.capture.slow_frames, vec![slow]);
    assert_eq!(read.capture.footers, vec![footer]);
    assert_eq!(read.strings.resolve(1), Some("vk_draws"));
    assert_eq!(read.strings.resolve(4), Some("cs_cull_0x1234"));
    assert_eq!(read.strings.resolve(0), None);
}

#[test]
fn truncated_stream_crash_recovery() {
    let mut writer = CaptureWriter::new(Vec::new()).unwrap();
    writer
        .write(CaptureField::Header(RunHeader {
            git_commit: "abc123".into(),
            ..Default::default()
        }))
        .unwrap();

    let mut checkpoint_after_5 = 0usize;
    for i in 0..10u64 {
        writer
            .write(CaptureField::Frame(sample_frame(i, 16_000 + i)))
            .unwrap();
        if i == 4 {
            checkpoint_after_5 = writer.get_ref().len();
        }
    }
    writer
        .write(CaptureField::Memory(sample_memory(999)))
        .unwrap();
    let full = writer.finish().unwrap();

    let no_trailer = &full[..full.len() - 4];
    let r_no_trailer = read_capture_bytes(no_trailer).unwrap();
    assert!(r_no_trailer.truncated);
    assert!(!r_no_trailer.finished);
    assert_eq!(r_no_trailer.capture.headers.len(), 1);
    assert_eq!(r_no_trailer.capture.frames.len(), 10);
    assert_eq!(r_no_trailer.capture.memory_snapshots.len(), 1);

    let mid_stream = &full[..checkpoint_after_5];
    let r_mid = read_capture_bytes(mid_stream).unwrap();
    assert!(r_mid.truncated);
    assert!(!r_mid.finished);
    assert_eq!(r_mid.capture.headers.len(), 1);
    assert_eq!(r_mid.capture.frames.len(), 5);
    assert_eq!(r_mid.capture.frames[4].frame_index, 4);

    let mid_deflate = &full[..checkpoint_after_5 + 5];
    let r_partial = read_capture_bytes(mid_deflate).unwrap();
    assert!(r_partial.truncated);
    assert!(r_partial.capture.frames.len() >= 5);
    assert_eq!(r_partial.capture.frames[0].frame_index, 0);
    assert_eq!(r_partial.capture.frames[4].frame_index, 4);

    assert!(matches!(
        read_capture_bytes(b"not-gzip"),
        Err(ReadError::InvalidMagic)
    ));
}

#[test]
fn slow_ring_filtering_eviction_and_reasons() {
    let mut ring = SlowRing::with_capacity(50_000, 3);
    assert!(!ring.offer(&sample_frame(1, 49_999)));
    assert!(!ring.offer(&sample_frame(2, 50_000)));
    assert!(ring.is_empty());

    let mut f_prep = sample_frame(3, 60_000);
    f_prep.prep_us = 45_000;
    assert!(ring.offer(&f_prep));

    let mut f_sync = sample_frame(4, 80_000);
    f_sync.sync_us = 65_000;
    assert!(ring.offer(&f_sync));

    let mut f_present = sample_frame(5, 70_000);
    f_present.present_wait_us = 55_000;
    assert!(ring.offer(&f_present));

    assert_eq!(ring.len(), 3);
    assert!(!ring.offer(&sample_frame(6, 55_000)));

    let mut f_submit = sample_frame(7, 90_000);
    f_submit.submit_us = 70_000;
    assert!(ring.offer(&f_submit));
    assert_eq!(ring.len(), 3);

    let mut interner = Interner::new();
    let snap = ring.snapshot(&mut interner);
    let table = StringTable::from_entries(&interner.take_new());

    assert_eq!(snap.len(), 3);
    assert_eq!(snap[0].frame_index, 7);
    assert_eq!(snap[1].frame_index, 4);
    assert_eq!(snap[2].frame_index, 5);
    assert_eq!(table.resolve(snap[0].trigger_reason_id), Some("submit"));
    assert_eq!(table.resolve(snap[1].trigger_reason_id), Some("sync"));
    assert_eq!(
        table.resolve(snap[2].trigger_reason_id),
        Some("present_wait")
    );

    let mut ring2 = SlowRing::with_capacity(10_000, 4);
    let mut f_reap = sample_frame(10, 40_000);
    f_reap.reap_us = 35_000;
    ring2.offer(&f_reap);
    let f_unattrib = sample_frame(11, 30_000);
    ring2.offer(&f_unattrib);
    let snap2 = ring2.snapshot(&mut interner);
    let entries2 = interner.take_new();
    let mut table2 = table;
    for e in entries2 {
        table2.insert(e.id, e.value);
    }
    assert_eq!(table2.resolve(snap2[0].trigger_reason_id), Some("reap"));
    assert_eq!(table2.resolve(snap2[1].trigger_reason_id), Some("frame"));
}

#[test]
fn interner_deduplication_and_string_table() {
    let mut interner = Interner::new();
    let a1 = interner.intern("alpha");
    let b1 = interner.intern("beta");
    let a2 = interner.intern("alpha");
    assert_eq!(a1, 1);
    assert_eq!(b1, 2);
    assert_eq!(a2, 1);
    assert_eq!(interner.intern_opt(""), 0);

    let first = interner.take_new();
    assert_eq!(first.len(), 2);
    assert!(interner.take_new().is_empty());

    let c1 = interner.intern("gamma");
    assert_eq!(c1, 3);
    let second = interner.take_new();
    assert_eq!(second.len(), 1);
    assert_eq!(second[0].id, 3);
    assert_eq!(second[0].value, "gamma");

    let mut table = StringTable::from_entries(&first);
    for e in second {
        table.insert(e.id, e.value);
    }
    assert_eq!(table.resolve(0), None);
    assert_eq!(table.resolve(1), Some("alpha"));
    assert_eq!(table.resolve(2), Some("beta"));
    assert_eq!(table.resolve(3), Some("gamma"));
    assert_eq!(table.resolve_or(99, "missing"), "missing");
}

#[test]
fn counter_registry_and_incremental_reporter() {
    let reg = Registry::new();
    let c1 = reg.counter_with_unit("draws", &[("b", "2"), ("a", "1")], "count");
    let c1_dup = reg.counter_with_unit("draws", &[("a", "1"), ("b", "2")], "ignored");
    c1.add(5);
    c1_dup.inc();
    assert_eq!(c1.get(), 6);

    let g1 = reg.gauge_with_unit("vram_mb", &[], "MiB");
    g1.set(4096);
    assert_eq!(g1.get(), 4096);

    let mut interner = Interner::new();
    let mut reporter = CounterReporter::new();
    let r1 = reporter.report(&reg, &mut interner, 1000);
    assert_eq!(r1.defs.len(), 2);
    assert_eq!(r1.sample.raw_values, vec![6, 4096]);

    let c2 = reg.counter("barriers", &[]);
    c2.add(99);
    let r2 = reporter.report(&reg, &mut interner, 2000);
    assert_eq!(r2.defs.len(), 1);
    assert_eq!(r2.defs[0].id, 2);
    assert_eq!(r2.sample.raw_values, vec![6, 4096, 99]);

    let table = StringTable::from_entries(&interner.take_new());
    assert_eq!(table.resolve(r1.defs[0].name_id), Some("draws"));
    assert_eq!(table.resolve(r1.defs[0].unit_id), Some("count"));
    assert_eq!(table.resolve(r2.defs[0].unit_id), None);
}

#[test]
fn writer_thread_round_trip() {
    let wt = WriterThread::spawn(Vec::new()).unwrap();
    let tx = wt.sender();
    assert!(tx.try_send(CaptureField::Frame(sample_frame(0, 12_000))));
    assert!(tx.try_send(CaptureField::Frame(sample_frame(1, 13_000))));
    drop(tx);
    let bytes = wt
        .finish(RunFooter {
            end_unix_ms: 123,
            total_frames: 2,
            dropped_messages: 0,
            stop_reason: "done".into(),
            ..Default::default()
        })
        .unwrap();
    let read = read_capture_bytes(&bytes).unwrap();
    assert!(!read.truncated);
    assert!(read.finished);
    assert_eq!(read.capture.frames.len(), 2);
    assert_eq!(read.capture.footers[0].total_frames, 2);
}

#[test]
fn recorder_disabled_noop_and_end_to_end_file() {
    let _lock = RECORDER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    finish("cleanup");
    assert!(!is_recording());
    assert_eq!(elapsed_ns(), 0);

    update_header(RunHeader::default());
    record_frame(sample_frame(1, 100_000));
    record_memory(sample_memory(10));
    record_subsystem(
        Set0UploadStats::default(),
        LtoStats::default(),
        &[("noop_site", 1, 0, 0, 1, 0, 0, 0)],
        TransferStats::default(),
        20,
    );
    record_shader_timings(
        0,
        0,
        1,
        30,
        &[vesuvite_perf_format::recorder::ShaderRow { name: "noop_shader".into(), queue: QueueKind::Direct, gpu_us_total: 10, invocations: 1, longest_us: 10, overlapped: 0 }],
    );
    record_counters(40);

    let tmp_path = std::env::temp_dir().join(format!(
        "veprof_test_{}_{}.veprof",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));

    let counter = registry().counter("veprof_test_counter", &[("scope", "e2e")]);
    counter.add(77);

    let guard = init_path(
        &tmp_path,
        RunHeader {
            git_commit: "e2e-sha".into(),
            gpu_name: "TestGPU".into(),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(is_recording());

    update_header(RunHeader {
        git_commit: "e2e-sha".into(),
        gpu_name: "TestGPU-Updated".into(),
        ..Default::default()
    });
    record_frame(sample_frame(1, 16_000));
    let mut slow = sample_frame(2, 75_000);
    slow.sync_us = 60_000;
    record_frame(slow);
    record_memory(sample_memory(elapsed_ns()));
    record_subsystem(
        Set0UploadStats {
            holds: 3,
            ..Default::default()
        },
        LtoStats {
            swapped: 2,
            ..Default::default()
        },
        &[("vk_barrier_draw", 8, 1, 0, 4, 4, 0, 0)],
        TransferStats {
            small_sends_count: 5,
            ..Default::default()
        },
        elapsed_ns(),
    );
    record_shader_timings(
        1,
        1,
        2,
        elapsed_ns(),
        &[vesuvite_perf_format::recorder::ShaderRow { name: "ps_main_0xabcd".into(), queue: QueueKind::Direct, gpu_us_total: 500, invocations: 10, longest_us: 80, overlapped: 0 }],
    );
    record_counters(elapsed_ns());

    finish("e2e_done");
    assert!(!is_recording());
    drop(guard);
    finish("idempotent_second_call");

    let read = read_capture_file(&tmp_path).unwrap();
    let _ = std::fs::remove_file(&tmp_path);

    assert!(!read.truncated);
    assert!(read.finished);
    assert_eq!(read.capture.headers.len(), 2);
    assert_eq!(read.capture.headers[1].gpu_name, "TestGPU-Updated");
    assert_eq!(read.capture.frames.len(), 2);
    assert_eq!(read.capture.memory_snapshots.len(), 1);
    assert_eq!(read.capture.subsystem_snapshots.len(), 1);
    assert_eq!(read.capture.shader_timings.len(), 1);
    assert_eq!(read.capture.slow_frames.len(), 1);
    assert_eq!(read.capture.footers.len(), 1);
    assert_eq!(read.capture.footers[0].total_frames, 2);
    assert_eq!(read.capture.footers[0].stop_reason, "e2e_done");

    let barrier_id = read.capture.subsystem_snapshots[0].barrier_sites[0].site_name_id;
    assert_eq!(read.strings.resolve(barrier_id), Some("vk_barrier_draw"));
    let shader_id = read.capture.shader_timings[0].entries[0].shader_name_id;
    assert_eq!(read.strings.resolve(shader_id), Some("ps_main_0xabcd"));
    let reason_id = read.capture.slow_frames[0].trigger_reason_id;
    assert_eq!(read.strings.resolve(reason_id), Some("sync"));
    assert!(
        read.capture
            .counter_defs
            .iter()
            .any(|d| read.strings.resolve(d.name_id) == Some("veprof.dropped_messages")),
        "expected veprof.dropped_messages gauge def in capture"
    );
}

#[test]
fn slow_frames_stream_immediately_without_finish() {
    let _guard = RECORDER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    finish("cleanup");
    let tmp_path = std::env::temp_dir().join(format!(
        "veprof_live_slow_{}_{}.veprof",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _rec_guard = init_path(&tmp_path, RunHeader::default()).unwrap();
    let mut slow_frame = sample_frame(42, 95_000);
    slow_frame.prep_us = 70_000;
    record_frame(slow_frame);
    record_counters(elapsed_ns());

    let mut salvaged = None;
    for _ in 0..50 {
        if let Ok(bytes) = std::fs::read(&tmp_path)
            && !bytes.is_empty()
            && let Ok(parsed) = read_capture_bytes(&bytes)
            && !parsed.capture.slow_frames.is_empty()
            && !parsed.capture.counter_samples.is_empty()
        {
            salvaged = Some(parsed);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    finish("test_cleanup");
    let _ = std::fs::remove_file(&tmp_path);

    let read = salvaged.expect("slow frame and counter sample should be streamed before finish");
    assert!(!read.finished);
    assert_eq!(read.capture.slow_frames[0].frame_index, 42);
    assert_eq!(
        read.strings
            .resolve(read.capture.slow_frames[0].trigger_reason_id),
        Some("prep")
    );
}

#[test]
fn proto_descriptor_lint() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let proto_root = manifest_dir.join("../../proto");
    let fds = protox::compile(["vesuvite/perf/v1/capture.proto"], [&proto_root]).unwrap();
    let file = fds
        .file
        .iter()
        .find(|f| f.package.as_deref() == Some("vesuvite.perf.v1"))
        .expect("vesuvite.perf.v1 file descriptor present");
    let capture = file
        .message_type
        .iter()
        .find(|m| m.name.as_deref() == Some("Capture"))
        .expect("Capture message present");
    assert_eq!(capture.field.len(), 15);
    for field in &capture.field {
        let num = field.number.unwrap();
        if num == 1 {
            assert_eq!(field.name.as_deref(), Some("format"));
            assert_eq!(field.label, Some(1));
        } else {
            assert!(
                (2..=15).contains(&num),
                "unexpected Capture field number {num}"
            );
            assert_eq!(
                field.label,
                Some(3),
                "Capture field {num} must be repeated for append-only merging"
            );
            assert_eq!(
                field.r#type,
                Some(11),
                "Capture field {num} must be a length-delimited message"
            );
        }
    }

    const UINT64: i32 = 4;
    const BOOL: i32 = 8;
    const MESSAGE: i32 = 11;
    const UINT32: i32 = 13;
    let field_types = |name: &str| -> Vec<(i32, String, i32)> {
        file.message_type
            .iter()
            .find(|m| m.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("{name} message present"))
            .field
            .iter()
            .map(|f| (f.number.unwrap(), f.name.clone().unwrap(), f.r#type.unwrap()))
            .collect()
    };
    let expect = |fields: &[(i32, &str, i32)]| -> Vec<(i32, String, i32)> {
        fields.iter().map(|&(num, name, ty)| (num, name.to_owned(), ty)).collect()
    };
    assert_eq!(
        field_types("CpuProfileEntry"),
        expect(&[
            (1, "thread_name_id", UINT32),
            (2, "tid", UINT32),
            (3, "module_name_id", UINT32),
            (4, "symbol_name_id", UINT32),
            (5, "function_offset", UINT64),
            (6, "samples", UINT64),
        ])
    );
    assert_eq!(
        field_types("CpuProfileBlock"),
        expect(&[
            (1, "start_ns", UINT64),
            (2, "end_ns", UINT64),
            (3, "sample_period_ns", UINT64),
            (4, "lost_samples", UINT64),
            (5, "threads_sampled", UINT32),
            (6, "threads_unavailable", UINT32),
            (7, "entries", MESSAGE),
        ])
    );
    assert_eq!(
        field_types("RunHeader")[14..],
        expect(&[
            (15, "breadcrumbs", BOOL),
            (16, "cpu_profile", BOOL),
            (17, "cpu_profile_hz", UINT32),
        ])
    );
}

fn push_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8 & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn gzip_raw(raw: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(raw).expect("write gzip");
    enc.finish().expect("finish gzip")
}

fn gzip_member_with_fhcrc(raw: &[u8], corrupt_fhcrc: bool) -> Vec<u8> {
    let std_gz = gzip_raw(raw);
    let deflate_and_trailer = &std_gz[10..];
    let mut out = Vec::new();
    out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x1e, 0, 0, 0, 0, 0, 0xff]);
    let fextra = [b'V', b'E', 2, 0, 0xAA, 0xBB];
    out.extend_from_slice(&(fextra.len() as u16).to_le_bytes());
    out.extend_from_slice(&fextra);
    out.extend_from_slice(b"cap.veprof\0");
    out.extend_from_slice(b"hdr comment\0");
    let mut hcrc = Crc::new();
    hcrc.update(&out);
    let mut crc16 = (hcrc.sum() & 0xffff) as u16;
    if corrupt_fhcrc {
        crc16 ^= 0x0001;
    }
    out.extend_from_slice(&crc16.to_le_bytes());
    out.extend_from_slice(deflate_and_trailer);
    out
}

struct ShortChunkReader<'a> {
    data: &'a [u8],
    pos: usize,
    max_chunk: usize,
}

impl<'a> ShortChunkReader<'a> {
    fn new(data: &'a [u8], max_chunk: usize) -> Self {
        Self {
            data,
            pos: 0,
            max_chunk,
        }
    }
}

impl Read for ShortChunkReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let take = (self.data.len() - self.pos)
            .min(buf.len())
            .min(self.max_chunk);
        buf[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
        self.pos += take;
        Ok(take)
    }
}

fn minimal_valid_capture_raw() -> Vec<u8> {
    let cap = Capture {
        format: FORMAT,
        headers: vec![RunHeader {
            git_commit: "strict-sha".into(),
            ..Default::default()
        }],
        frames: vec![sample_frame(1, 16_000)],
        footers: vec![RunFooter {
            end_unix_ms: 1000,
            total_frames: 1,
            stop_reason: "done".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    cap.encode_to_vec()
}

fn valid_input_capture_struct() -> Capture {
    let buf_blob = PipelineInputBlob::from_bytes(b"vertex-buffer-bytes".to_vec());
    let tex_blob = PipelineInputBlob::from_bytes(vec![0x77u8; 64]);
    Capture {
        format: FORMAT,
        headers: vec![RunHeader {
            git_commit: "input-sha".into(),
            pipeline_inputs: Some(PipelineInputConfig {
                enabled: true,
                max_samples_per_pipeline: 3,
                max_pass_bytes: 10 << 20,
                max_staging_pool_bytes: 64 << 20,
                max_host_backlog_bytes: 128 << 20,
                hash_filter: vec!["deadbeef".into()],
                pair_selection: String::new(),
            }),
            ..Default::default()
        }],
        strings: vec![
            StringEntry {
                id: 1,
                value: "cs_lighting".into(),
            },
            StringEntry {
                id: 2,
                value: "deadbeef01234567".into(),
            },
            StringEntry {
                id: 3,
                value: "arena_or_private_cbv".into(),
            },
        ],
        input_blobs: vec![buf_blob.clone(), tex_blob.clone()],
        pipeline_inputs: vec![PipelineInputSample {
            timestamp_ns: 500,
            frame_index: 2,
            submission_id: 11,
            list_id: 4,
            pipeline_id: 0x1010,
            pipeline_name_id: 1,
            sample_index: 0,
            dispatch_kind: DispatchKind::Dispatch as i32,
            dispatch_args: vec![16, 8, 1],
            topology: 0,
            quad_bits: 0,
            pass_captured_bytes: buf_blob.byte_len + tex_blob.byte_len,
            truncated_by_pass_cap: false,
            stages: vec![StageInputSnapshot {
                stage: ShaderStageKind::Compute as i32,
                shader_hash_id: 2,
                user_data: vec![1, 2, 3],
                inline_dwords: 3,
            }],
            bindings: vec![
                BoundResourceInput {
                    stage: ShaderStageKind::Compute as i32,
                    source: BindingSourceKind::RootSrv as i32,
                    resource_kind: ResourceKind::Buffer as i32,
                    root_slot: 0,
                    table_slot_offset: 0,
                    writable_uav: false,
                    title_gpu_va: 0x10000,
                    byte_offset: 0,
                    byte_len: buf_blob.byte_len,
                    blob_sha256: buf_blob.sha256.clone(),
                    dxgi_format: 0,
                    width: 0,
                    height: 0,
                    depth_or_layers: 0,
                    mip_level: 0,
                    array_slice: 0,
                    row_pitch: 0,
                    sample_count: 0,
                    original_layout: 0,
                    sampler_words: Vec::new(),
                    view_mip_count: 0,
                    view_layer_count: 0,
                    view_dxgi_format: 0,
                    vb_stride: 0,
                    buffer_shift: 0,
                    buffer_stride: 0,
                    plane_slice: 0,
                    resource_mip_levels: 0,
                    view_component_mapping: 0,
                },
                BoundResourceInput {
                    stage: ShaderStageKind::Compute as i32,
                    source: BindingSourceKind::TableSrv as i32,
                    resource_kind: ResourceKind::Texture2d as i32,
                    root_slot: 1,
                    table_slot_offset: 2,
                    writable_uav: false,
                    title_gpu_va: 0x20000,
                    byte_offset: 0,
                    byte_len: tex_blob.byte_len,
                    blob_sha256: tex_blob.sha256.clone(),
                    dxgi_format: 28,
                    width: 4,
                    height: 4,
                    depth_or_layers: 1,
                    mip_level: 0,
                    array_slice: 0,
                    row_pitch: 16,
                    sample_count: 1,
                    original_layout: 1,
                    sampler_words: Vec::new(),
                    view_mip_count: 1,
                    view_layer_count: 1,
                    view_dxgi_format: 0,
                    vb_stride: 0,
                    buffer_shift: 0,
                    buffer_stride: 0,
                    plane_slice: 0,
                    resource_mip_levels: 0,
                    view_component_mapping: 0,
                },
                BoundResourceInput {
                    stage: ShaderStageKind::Compute as i32,
                    source: BindingSourceKind::TableSampler as i32,
                    resource_kind: ResourceKind::Sampler as i32,
                    root_slot: 2,
                    table_slot_offset: 0,
                    writable_uav: false,
                    title_gpu_va: 0,
                    byte_offset: 0,
                    byte_len: 0,
                    blob_sha256: Vec::new(),
                    dxgi_format: 0,
                    width: 0,
                    height: 0,
                    depth_or_layers: 0,
                    mip_level: 0,
                    array_slice: 0,
                    row_pitch: 0,
                    sample_count: 0,
                    original_layout: 0,
                    sampler_words: vec![0x11, 0x22, 0x33, 0x44],
                    view_mip_count: 0,
                    view_layer_count: 0,
                    view_dxgi_format: 0,
                    vb_stride: 0,
                    buffer_shift: 0,
                    buffer_stride: 0,
                    plane_slice: 0,
                    resource_mip_levels: 0,
                    view_component_mapping: 0,
                },
            ],
            unsupported_bindings: vec![UnsupportedBinding {
                stage: ShaderStageKind::Compute as i32,
                source: BindingSourceKind::TableCbv as i32,
                root_slot: 1,
                table_slot_offset: 5,
                reason: UnsupportedBindingReason::UnprovenBufferBacking as i32,
                title_gpu_va: 0x30000,
                requested_bytes: 256,
                dxgi_format: 0,
                sample_count: 0,
                detail_id: 3,
            }],
            stencil_ref: 0,
            blend_constants: Vec::new(),
            pso_state_hash: 0,
            graphics_state: None,
            depth_bounds: Vec::new(),
            raster_area: None,
            pair: None,
            touched_heap_slots: None,
            records: None,
            null_heap_slots: Vec::new(),
        }],
        footers: vec![RunFooter {
            end_unix_ms: 2000,
            total_frames: 0,
            stop_reason: "done".into(),
            input_samples_written: 1,
            input_blobs_written: 2,
            input_bytes_written: buf_blob.byte_len + tex_blob.byte_len,
            ..Default::default()
        }],
        ..Default::default()
    }
}

#[test]
fn strict_reader_valid_multi_member_gzip_and_fhcrc() {
    let part1 = Capture {
        format: FORMAT,
        headers: vec![RunHeader {
            git_commit: "m1".into(),
            ..Default::default()
        }],
        frames: vec![sample_frame(1, 16_000)],
        ..Default::default()
    }
    .encode_to_vec();
    let part2 = Capture {
        frames: vec![sample_frame(2, 16_500)],
        footers: vec![RunFooter {
            end_unix_ms: 999,
            total_frames: 2,
            stop_reason: "ok".into(),
            ..Default::default()
        }],
        ..Default::default()
    }
    .encode_to_vec();

    let mut combined = gzip_member_with_fhcrc(&part1, false);
    combined.extend_from_slice(&gzip_raw(&part2));

    let read = read_capture_strict_bytes(&combined).expect("valid multi-member with FHCRC");
    assert!(!read.truncated);
    assert!(read.finished);
    assert_eq!(read.capture.frames.len(), 2);

    let tmp_path = std::env::temp_dir().join(format!(
        "veprof_strict_mm_{}_{}.veprof",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&tmp_path, &combined).expect("write temp file");
    let from_file = read_capture_strict_file(&tmp_path).expect("strict file read");
    assert_eq!(from_file.capture.frames.len(), 2);

    let too_small = StrictReadLimits {
        max_compressed_bytes: (combined.len() - 1) as u64,
        ..Default::default()
    };
    assert!(matches!(
        read_capture_strict_file_with_limits(&tmp_path, too_small),
        Err(ReadError::LimitExceeded {
            kind: "compressed_bytes",
            ..
        })
    ));
    let exact_stream = StrictReadLimits {
        max_compressed_bytes: combined.len() as u64,
        ..Default::default()
    };
    let streamed_ok = read_capture_strict_reader(ShortChunkReader::new(&combined, 7), exact_stream)
        .expect("short-read streaming succeeds at exact compressed limit");
    assert_eq!(streamed_ok.capture.frames.len(), 2);
    assert!(matches!(
        read_capture_strict_reader(ShortChunkReader::new(&combined, 7), too_small),
        Err(ReadError::LimitExceeded {
            kind: "compressed_bytes",
            ..
        })
    ));
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn strict_reader_rejects_gzip_corruption_and_verifies_salvage_crc_behavior() {
    assert!(matches!(
        read_capture_strict_bytes(b""),
        Err(ReadError::InvalidMagic)
    ));
    assert!(matches!(
        read_capture_strict_bytes(b"not-gzip"),
        Err(ReadError::InvalidMagic)
    ));

    let raw = minimal_valid_capture_raw();
    let valid_gz = gzip_raw(&raw);

    let bad_fhcrc = gzip_member_with_fhcrc(&raw, true);
    assert!(matches!(
        read_capture_strict_bytes(&bad_fhcrc),
        Err(ReadError::CorruptGzip(_))
    ));

    let mut bad_crc = valid_gz.clone();
    let len = bad_crc.len();
    bad_crc[len - 8] ^= 0x01;
    assert!(matches!(
        read_capture_strict_bytes(&bad_crc),
        Err(ReadError::CorruptGzip(_))
    ));
    let salvaged_crc = read_capture_bytes(&bad_crc).expect("salvage ignores trailer CRC");
    assert_eq!(salvaged_crc.capture.frames.len(), 1);

    let mut bad_isize = valid_gz.clone();
    bad_isize[len - 4] ^= 0x01;
    assert!(matches!(
        read_capture_strict_bytes(&bad_isize),
        Err(ReadError::CorruptGzip(_))
    ));
    let salvaged_isize = read_capture_bytes(&bad_isize).expect("salvage ignores trailer ISIZE");
    assert_eq!(salvaged_isize.capture.frames.len(), 1);

    let truncated_trailer = &valid_gz[..len - 3];
    assert!(matches!(
        read_capture_strict_bytes(truncated_trailer),
        Err(ReadError::TruncatedStream(_))
    ));

    let mut trailing_garbage = valid_gz.clone();
    trailing_garbage.extend_from_slice(b"junk");
    assert!(matches!(
        read_capture_strict_bytes(&trailing_garbage),
        Err(ReadError::CorruptGzip(_))
    ));

    let mut corrupt_second = valid_gz.clone();
    let mut m2 = gzip_raw(b"second-member");
    let m2_mid = m2.len() / 2;
    m2[m2_mid] ^= 0xff;
    corrupt_second.extend_from_slice(&m2);
    assert!(matches!(
        read_capture_strict_bytes(&corrupt_second),
        Err(ReadError::CorruptGzip(_) | ReadError::TruncatedStream(_))
    ));

    let mut bomb_raw = Vec::new();
    push_varint(&mut bomb_raw, (1u64 << 3) | 0);
    push_varint(&mut bomb_raw, 1);
    push_varint(&mut bomb_raw, (99u64 << 3) | 2);
    push_varint(&mut bomb_raw, 512 * 1024);
    bomb_raw.resize(bomb_raw.len() + 512 * 1024, 0u8);
    let bomb_gz = gzip_raw(&bomb_raw);
    let inflated_cap = StrictReadLimits {
        max_inflated_bytes: 32 * 1024,
        ..Default::default()
    };
    assert!(matches!(
        read_capture_strict_bytes_with_limits(&bomb_gz, inflated_cap),
        Err(ReadError::LimitExceeded {
            kind: "inflated_bytes",
            limit: 32768
        })
    ));
}

#[test]
fn strict_reader_rejects_protobuf_wire_violations() {
    let mut wrong_format_wire = Vec::new();
    push_varint(&mut wrong_format_wire, (1u64 << 3) | 2);
    push_varint(&mut wrong_format_wire, 1);
    wrong_format_wire.push(1);
    assert!(matches!(
        read_capture_strict_bytes(&gzip_raw(&wrong_format_wire)),
        Err(ReadError::CorruptProtobuf(_))
    ));

    let mut wrong_frame_wire = Vec::new();
    push_varint(&mut wrong_frame_wire, (1u64 << 3) | 0);
    push_varint(&mut wrong_frame_wire, 1);
    push_varint(&mut wrong_frame_wire, (6u64 << 3) | 0);
    push_varint(&mut wrong_frame_wire, 42);
    assert!(matches!(
        read_capture_strict_bytes(&gzip_raw(&wrong_frame_wire)),
        Err(ReadError::CorruptProtobuf(_))
    ));

    let mut overflow_varint = Vec::new();
    push_varint(&mut overflow_varint, (1u64 << 3) | 0);
    overflow_varint.extend_from_slice(&[0x80; 9]);
    overflow_varint.push(0x02);
    assert!(matches!(
        read_capture_strict_bytes(&gzip_raw(&overflow_varint)),
        Err(ReadError::CorruptProtobuf(_))
    ));

    let mut field_too_large = Vec::new();
    push_varint(&mut field_too_large, (1u64 << 3) | 0);
    push_varint(&mut field_too_large, 1);
    push_varint(
        &mut field_too_large,
        ((PROTO3_MAX_FIELD_NUMBER + 1) << 3) | 0,
    );
    push_varint(&mut field_too_large, 1);
    assert!(matches!(
        read_capture_strict_bytes(&gzip_raw(&field_too_large)),
        Err(ReadError::CorruptProtobuf(_))
    ));

    let mut field_zero = Vec::new();
    push_varint(&mut field_zero, 0);
    assert!(matches!(
        read_capture_strict_bytes(&gzip_raw(&field_zero)),
        Err(ReadError::CorruptProtobuf(_))
    ));

    let mut narrowed_format = Vec::new();
    push_varint(&mut narrowed_format, (1u64 << 3) | 0);
    push_varint(&mut narrowed_format, (1u64 << 32) | 1);
    assert!(matches!(
        read_capture_strict_bytes(&gzip_raw(&narrowed_format)),
        Err(ReadError::CorruptProtobuf(_))
    ));

    let mut bad_version = Vec::new();
    push_varint(&mut bad_version, (1u64 << 3) | 0);
    push_varint(&mut bad_version, 3);
    assert!(matches!(
        read_capture_strict_bytes(&gzip_raw(&bad_version)),
        Err(ReadError::UnsupportedFormat(3))
    ));
}

#[test]
fn strict_reader_precheck_defeats_amplification_on_all_fields() {
    let base_prefix = Capture {
        format: FORMAT,
        headers: vec![RunHeader::default()],
        ..Default::default()
    }
    .encode_to_vec();
    let base_suffix = Capture {
        footers: vec![RunFooter::default()],
        ..Default::default()
    }
    .encode_to_vec();

    let mut shader_entries = Vec::with_capacity(20_000);
    for _ in 0..10_000 {
        shader_entries.extend_from_slice(&[0x2a, 0x00]);
    }
    let mut shader_bomb = base_prefix.clone();
    push_varint(&mut shader_bomb, (9u64 << 3) | 2);
    push_varint(&mut shader_bomb, shader_entries.len() as u64);
    shader_bomb.extend_from_slice(&shader_entries);
    shader_bomb.extend_from_slice(&base_suffix);
    let tight_mem = StrictReadLimits {
        max_decoded_mem_bytes: 64 * 1024,
        ..Default::default()
    };
    assert!(matches!(
        read_capture_strict_bytes_with_limits(&gzip_raw(&shader_bomb), tight_mem),
        Err(ReadError::LimitExceeded {
            kind: "decoded_mem_bytes",
            limit: 65536
        })
    ));

    let mut frame_bomb = base_prefix.clone();
    for _ in 0..2_000 {
        frame_bomb.extend_from_slice(&[0x32, 0x00]);
    }
    frame_bomb.extend_from_slice(&base_suffix);
    assert!(matches!(
        read_capture_strict_bytes_with_limits(&gzip_raw(&frame_bomb), tight_mem),
        Err(ReadError::LimitExceeded {
            kind: "decoded_mem_bytes",
            ..
        })
    ));

    let mut barrier_entries = Vec::with_capacity(4_000);
    for _ in 0..2_000 {
        barrier_entries.extend_from_slice(&[0x22, 0x00]);
    }
    let mut subsys_bomb = base_prefix.clone();
    push_varint(&mut subsys_bomb, (8u64 << 3) | 2);
    push_varint(&mut subsys_bomb, barrier_entries.len() as u64);
    subsys_bomb.extend_from_slice(&barrier_entries);
    subsys_bomb.extend_from_slice(&base_suffix);
    assert!(matches!(
        read_capture_strict_bytes_with_limits(&gzip_raw(&subsys_bomb), tight_mem),
        Err(ReadError::LimitExceeded {
            kind: "decoded_mem_bytes",
            ..
        })
    ));

    let mut packed_vals = Vec::new();
    push_varint(&mut packed_vals, (2u64 << 3) | 2);
    push_varint(&mut packed_vals, 12_000);
    packed_vals.resize(packed_vals.len() + 12_000, 0x00);
    let mut counter_bomb = base_prefix.clone();
    push_varint(&mut counter_bomb, (5u64 << 3) | 2);
    push_varint(&mut counter_bomb, packed_vals.len() as u64);
    counter_bomb.extend_from_slice(&packed_vals);
    counter_bomb.extend_from_slice(&base_suffix);
    assert!(matches!(
        read_capture_strict_bytes_with_limits(&gzip_raw(&counter_bomb), tight_mem),
        Err(ReadError::LimitExceeded {
            kind: "decoded_mem_bytes",
            ..
        })
    ));

    let mut many_bindings = Vec::with_capacity(65_537 * 2);
    for _ in 0..65_537 {
        many_bindings.extend_from_slice(&[0x7a, 0x00]);
    }
    let mut sample_cap_bomb = base_prefix.clone();
    push_varint(&mut sample_cap_bomb, (13u64 << 3) | 2);
    push_varint(&mut sample_cap_bomb, many_bindings.len() as u64);
    sample_cap_bomb.extend_from_slice(&many_bindings);
    sample_cap_bomb.extend_from_slice(&base_suffix);
    assert!(matches!(
        read_capture_strict_bytes(&gzip_raw(&sample_cap_bomb)),
        Err(ReadError::LimitExceeded {
            kind: "bindings_per_sample",
            limit: 65_536,
        })
    ));

    let mut mid_bindings = Vec::with_capacity(4_000);
    for _ in 0..2_000 {
        mid_bindings.extend_from_slice(&[0x7a, 0x00]);
    }
    let mut sample_mem_bomb = base_prefix;
    push_varint(&mut sample_mem_bomb, (13u64 << 3) | 2);
    push_varint(&mut sample_mem_bomb, mid_bindings.len() as u64);
    sample_mem_bomb.extend_from_slice(&mid_bindings);
    sample_mem_bomb.extend_from_slice(&base_suffix);
    assert!(matches!(
        read_capture_strict_bytes_with_limits(&gzip_raw(&sample_mem_bomb), tight_mem),
        Err(ReadError::LimitExceeded {
            kind: "decoded_mem_bytes",
            ..
        })
    ));
}

#[test]
fn strict_reader_validates_pipeline_input_shapes_blobs_and_footer() {
    let valid = valid_input_capture_struct();
    let gz = gzip_raw(&valid.encode_to_vec());
    let parsed = read_capture_strict_bytes(&gz).expect("valid input capture");
    let validated = validate_pipeline_inputs(&parsed.capture).expect("validated inputs");
    assert_eq!(validated.samples.len(), 1);
    assert_eq!(
        validated.blob_bytes(&content_hash(b"vertex-buffer-bytes")),
        Some(b"vertex-buffer-bytes".as_slice())
    );

    let mut hollow = valid.clone();
    hollow.pipeline_inputs[0].bindings.clear();
    hollow.pipeline_inputs[0].unsupported_bindings.clear();
    hollow.pipeline_inputs[0].stages[0].user_data.clear();
    hollow.pipeline_inputs[0].stages[0].inline_dwords = 0;
    assert!(matches!(
        read_capture_strict_bytes(&gzip_raw(&hollow.encode_to_vec())),
        Err(ReadError::InvalidSample { .. })
    ));

    let mut bad_inline = valid.clone();
    bad_inline.pipeline_inputs[0].stages[0].inline_dwords = 9;
    assert!(matches!(
        read_capture_strict_bytes(&gzip_raw(&bad_inline.encode_to_vec())),
        Err(ReadError::InvalidSample { .. })
    ));

    let mut gap_idx = valid.clone();
    let mut second = gap_idx.pipeline_inputs[0].clone();
    second.sample_index = 2;
    gap_idx.pipeline_inputs.push(second);
    assert!(matches!(
        read_capture_strict_bytes(&gzip_raw(&gap_idx.encode_to_vec())),
        Err(ReadError::InvalidSample { .. })
    ));

    let mut missing_blob = valid.clone();
    missing_blob.input_blobs.remove(0);
    assert!(matches!(
        read_capture_strict_bytes(&gzip_raw(&missing_blob.encode_to_vec())),
        Err(ReadError::MissingBlob {
            sample_index: 0,
            binding_index: 0,
            ..
        })
    ));

    let mut bad_hash = valid.clone();
    bad_hash.input_blobs[0].data[0] ^= 0xff;
    assert!(matches!(
        read_capture_strict_bytes(&gzip_raw(&bad_hash.encode_to_vec())),
        Err(ReadError::InvalidBlob { .. })
    ));

    let mut no_footer = valid.clone();
    no_footer.footers.clear();
    let no_footer_gz = gzip_raw(&no_footer.encode_to_vec());
    assert!(matches!(
        read_capture_strict_bytes(&no_footer_gz),
        Err(ReadError::IncompleteCapture(_))
    ));
    let relaxed = StrictReadLimits {
        require_footer: false,
        ..Default::default()
    };
    assert!(matches!(
        read_capture_strict_bytes_with_limits(&no_footer_gz, relaxed),
        Err(ReadError::IncompleteCapture(_))
    ));
}

#[test]
fn salvage_reader_survives_malformed_input_submessage() {
    let mut raw = Capture {
        format: FORMAT,
        headers: vec![RunHeader {
            git_commit: "salvage".into(),
            ..Default::default()
        }],
        frames: vec![sample_frame(10, 16_000)],
        ..Default::default()
    }
    .encode_to_vec();

    let corrupt_payload = [0xffu8, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
    push_varint(&mut raw, (12u64 << 3) | 2);
    push_varint(&mut raw, corrupt_payload.len() as u64);
    raw.extend_from_slice(&corrupt_payload);

    push_varint(&mut raw, (13u64 << 3) | 2);
    push_varint(&mut raw, corrupt_payload.len() as u64);
    raw.extend_from_slice(&corrupt_payload);

    raw.extend_from_slice(
        &Capture {
            frames: vec![sample_frame(11, 17_000)],
            footers: vec![RunFooter {
                end_unix_ms: 500,
                total_frames: 2,
                stop_reason: "ok".into(),
                ..Default::default()
            }],
            ..Default::default()
        }
        .encode_to_vec(),
    );

    let gz = gzip_raw(&raw);
    let salvaged = read_capture_bytes(&gz).expect("salvage reader survives corrupt input submessages");
    assert!(salvaged.truncated);
    assert!(salvaged.finished);
    assert_eq!(salvaged.capture.frames.len(), 2);
    assert_eq!(salvaged.capture.frames[0].frame_index, 10);
    assert_eq!(salvaged.capture.frames[1].frame_index, 11);

    assert!(matches!(
        read_capture_strict_bytes(&gz),
        Err(ReadError::CorruptProtobuf(_))
    ));
}

#[test]
fn validate_pipeline_inputs_keys_sample_index_strictly_by_pipeline_id() {
    let mut cap = valid_input_capture_struct();
    cap.strings.push(StringEntry {
        id: 10,
        value: "renamed_pipeline".into(),
    });
    cap.strings.push(StringEntry {
        id: 11,
        value: "cafebabe87654321".into(),
    });

    let base = cap.pipeline_inputs[0].clone();
    cap.pipeline_inputs.clear();

    for idx in 0..3u32 {
        let mut a = base.clone();
        a.pipeline_id = 0x1111;
        a.sample_index = idx;
        cap.pipeline_inputs.push(a);

        let mut b = base.clone();
        b.pipeline_id = 0x2222;
        b.sample_index = idx;
        cap.pipeline_inputs.push(b);
    }

    for (idx, (name_id, hash_id)) in [(1u32, 2u32), (10, 11), (0, 2)].into_iter().enumerate() {
        let mut c = base.clone();
        c.pipeline_id = 0x3333;
        c.pipeline_name_id = name_id;
        c.stages[0].shader_hash_id = hash_id;
        c.sample_index = idx as u32;
        cap.pipeline_inputs.push(c);
    }

    let gz = gzip_raw(&cap.encode_to_vec());
    let parsed = read_capture_strict_bytes(&gz).expect("valid per-pipeline_id indices");
    let validated = validate_pipeline_inputs(&parsed.capture).expect("validated");
    assert_eq!(validated.samples.len(), 9);

    let mut bad_reset = cap.clone();
    let mut dup_zero = base;
    dup_zero.pipeline_id = 0x3333;
    dup_zero.pipeline_name_id = 10;
    dup_zero.sample_index = 0;
    bad_reset.pipeline_inputs.push(dup_zero);
    assert!(matches!(
        validate_pipeline_inputs(&bad_reset),
        Err(ReadError::InvalidSample { .. })
    ));
    assert!(matches!(
        read_capture_strict_bytes(&gzip_raw(&bad_reset.encode_to_vec())),
        Err(ReadError::InvalidSample { .. })
    ));
}

#[test]
fn strict_reader_and_validator_reject_oversized_sha256_before_hex_format() {
    let huge_bad_hash = vec![0xABu8; 256 * 1024];

    let mut cap_blob = valid_input_capture_struct();
    cap_blob.input_blobs[0].sha256 = huge_bad_hash.clone();
    match validate_pipeline_inputs(&cap_blob) {
        Err(ReadError::InvalidBlob { hash_hex, .. }) => {
            assert!(
                hash_hex.len() <= 80,
                "invalid blob hash_hex must be bounded, got len {}",
                hash_hex.len()
            );
        }
        other => panic!("expected InvalidBlob, got {other:?}"),
    }
    match read_capture_strict_bytes(&gzip_raw(&cap_blob.encode_to_vec())) {
        Err(ReadError::InvalidBlob { hash_hex, .. }) => {
            assert!(
                hash_hex.len() <= 80,
                "strict reader invalid blob hash_hex must be bounded, got len {}",
                hash_hex.len()
            );
        }
        other => panic!("expected InvalidBlob from strict reader, got {other:?}"),
    }

    let mut cap_binding = valid_input_capture_struct();
    cap_binding.pipeline_inputs[0].bindings[0].blob_sha256 = huge_bad_hash.clone();
    match validate_pipeline_inputs(&cap_binding) {
        Err(ReadError::InvalidBlob { hash_hex, .. }) => {
            assert!(hash_hex.len() <= 80);
        }
        other => panic!("expected InvalidBlob on binding, got {other:?}"),
    }
    match read_capture_strict_bytes(&gzip_raw(&cap_binding.encode_to_vec())) {
        Err(ReadError::InvalidBlob { hash_hex, .. }) => {
            assert!(hash_hex.len() <= 80);
        }
        other => panic!("expected InvalidBlob on binding in strict reader, got {other:?}"),
    }

    let mut cap_zero_len = valid_input_capture_struct();
    cap_zero_len.pipeline_inputs[0].bindings[2].blob_sha256 = huge_bad_hash;
    match validate_pipeline_inputs(&cap_zero_len) {
        Err(ReadError::InvalidBlob { hash_hex, .. }) => {
            assert!(hash_hex.len() <= 80);
        }
        other => panic!("expected InvalidBlob on zero-len binding, got {other:?}"),
    }
}

#[test]
fn strict_reader_enforces_vec_capacity_and_validation_map_memory_limits() {
    let counter_cap = Capture {
        format: FORMAT,
        headers: vec![RunHeader::default()],
        counter_samples: vec![CounterSample {
            timestamp_ns: 1,
            raw_values: vec![1u64; 1025],
        }],
        footers: vec![RunFooter::default()],
        ..Default::default()
    };
    let counter_gz = gzip_raw(&counter_cap.encode_to_vec());
    let between_linear_and_pow2 = StrictReadLimits {
        max_decoded_mem_bytes: 12_000,
        ..Default::default()
    };
    assert!(matches!(
        read_capture_strict_bytes_with_limits(&counter_gz, between_linear_and_pow2),
        Err(ReadError::LimitExceeded {
            kind: "decoded_mem_bytes",
            limit: 12_000
        })
    ));
    let covers_pow2 = StrictReadLimits {
        max_decoded_mem_bytes: 32_000,
        ..Default::default()
    };
    let parsed_counter =
        read_capture_strict_bytes_with_limits(&counter_gz, covers_pow2).expect("fits pow2 cap");
    assert_eq!(parsed_counter.capture.counter_samples[0].raw_values.len(), 1025);

    let mut map_heavy = Capture {
        format: FORMAT,
        headers: vec![RunHeader {
            pipeline_inputs: Some(PipelineInputConfig {
                enabled: true,
                max_samples_per_pipeline: 3,
                ..Default::default()
            }),
            ..Default::default()
        }],
        footers: vec![RunFooter::default()],
        ..Default::default()
    };
    for i in 1..=256u32 {
        map_heavy.strings.push(StringEntry {
            id: i,
            value: format!("h{i}"),
        });
        let blob = PipelineInputBlob::from_bytes(i.to_le_bytes().to_vec());
        map_heavy.pipeline_inputs.push(PipelineInputSample {
            timestamp_ns: u64::from(i),
            frame_index: 1,
            submission_id: 1,
            list_id: 1,
            pipeline_id: u64::from(i),
            pipeline_name_id: 0,
            sample_index: 0,
            dispatch_kind: DispatchKind::Dispatch as i32,
            dispatch_args: vec![1, 1, 1],
            pass_captured_bytes: blob.byte_len,
            stages: vec![StageInputSnapshot {
                stage: ShaderStageKind::Compute as i32,
                shader_hash_id: i,
                user_data: vec![i],
                inline_dwords: 1,
            }],
            bindings: vec![BoundResourceInput {
                stage: ShaderStageKind::Compute as i32,
                source: BindingSourceKind::RootSrv as i32,
                resource_kind: ResourceKind::Buffer as i32,
                byte_len: blob.byte_len,
                blob_sha256: blob.sha256.clone(),
                ..Default::default()
            }],
            ..Default::default()
        });
        map_heavy.input_blobs.push(blob);
    }
    let map_heavy_gz = gzip_raw(&map_heavy.encode_to_vec());
    let mut lo = 1u64;
    let mut hi = 4 * 1024 * 1024u64;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let lim = StrictReadLimits {
            max_decoded_mem_bytes: mid,
            ..Default::default()
        };
        if read_capture_strict_bytes_with_limits(&map_heavy_gz, lim).is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let min_accepted = lo;
    let raw_struct_lower_bound = (map_heavy.input_blobs.len()
        * std::mem::size_of::<PipelineInputBlob>()
        + map_heavy.pipeline_inputs.len() * std::mem::size_of::<PipelineInputSample>()
        + map_heavy.strings.len() * std::mem::size_of::<StringEntry>()) as u64;
    assert!(
        min_accepted > raw_struct_lower_bound + 32 * 1024,
        "budget threshold {min_accepted} must include Vec capacity + validation map overhead above {raw_struct_lower_bound}"
    );
    let below_threshold = StrictReadLimits {
        max_decoded_mem_bytes: min_accepted - 1,
        ..Default::default()
    };
    assert!(matches!(
        read_capture_strict_bytes_with_limits(&map_heavy_gz, below_threshold),
        Err(ReadError::LimitExceeded {
            kind: "decoded_mem_bytes",
            ..
        })
    ));
}

#[test]
fn salvage_reader_survives_malformed_run_header_pipeline_inputs() {
    let mut env_flags = HashMap::new();
    env_flags.insert("VSV_PROFILE".into(), "series-x".into());
    let legacy_header = RunHeader {
        git_commit: "salvage-hdr-sha".into(),
        gpu_name: "RTX 4090".into(),
        driver_version: "570.1".into(),
        card_budget_mb: 24576,
        env_flags,
        build_profile: "release".into(),
        ..Default::default()
    };
    let mut header_bytes = legacy_header.encode_to_vec();
    let corrupt_cfg = [0xffu8; 11];
    push_varint(&mut header_bytes, (14u64 << 3) | 2);
    push_varint(&mut header_bytes, corrupt_cfg.len() as u64);
    header_bytes.extend_from_slice(&corrupt_cfg);

    let mut raw = Capture {
        format: FORMAT,
        ..Default::default()
    }
    .encode_to_vec();
    push_varint(&mut raw, (2u64 << 3) | 2);
    push_varint(&mut raw, header_bytes.len() as u64);
    raw.extend_from_slice(&header_bytes);
    raw.extend_from_slice(
        &Capture {
            frames: vec![sample_frame(20, 16_000), sample_frame(21, 16_500)],
            footers: vec![RunFooter {
                end_unix_ms: 900,
                total_frames: 2,
                stop_reason: "normal".into(),
                ..Default::default()
            }],
            ..Default::default()
        }
        .encode_to_vec(),
    );

    let gz = gzip_raw(&raw);
    let salvaged =
        read_capture_bytes(&gz).expect("salvage reader strips corrupt RunHeader.pipeline_inputs");
    assert!(salvaged.truncated);
    assert!(salvaged.finished);
    assert_eq!(salvaged.capture.headers.len(), 1);
    assert_eq!(salvaged.capture.headers[0], legacy_header);
    assert!(salvaged.capture.headers[0].pipeline_inputs.is_none());
    assert_eq!(salvaged.capture.frames.len(), 2);
    assert_eq!(salvaged.capture.frames[0].frame_index, 20);
    assert_eq!(salvaged.capture.frames[1].frame_index, 21);
    assert_eq!(salvaged.capture.footers.len(), 1);
    assert_eq!(salvaged.capture.footers[0].stop_reason, "normal");

    assert!(matches!(
        read_capture_strict_bytes(&gz),
        Err(ReadError::CorruptProtobuf(_))
    ));
}

struct W13StateFields {
    view_dxgi_format: u32,
    vb_stride: u32,
    buffer_shift: u32,
    stencil_ref: u32,
    blend_constants: Vec<f32>,
    pso_state_hash: u64,
}

fn w13_submission(fields: &W13StateFields) -> PipelineInputSubmission {
    let blob = PipelineInputBlob::from_bytes(b"w13-vertex-bytes".to_vec());
    PipelineInputSubmission {
        pipeline_name: "ps_w13".into(),
        stage_shader_hashes: vec!["feedf00d".into()],
        unsupported_details: Vec::new(),
        sample: PipelineInputSample {
            timestamp_ns: 10,
            frame_index: 3,
            submission_id: 5,
            list_id: 2,
            pipeline_id: 0x5150,
            dispatch_kind: DispatchKind::Dispatch as i32,
            dispatch_args: vec![4, 2, 1],
            pass_captured_bytes: blob.byte_len,
            stages: vec![StageInputSnapshot {
                stage: ShaderStageKind::Compute as i32,
                user_data: vec![9],
                inline_dwords: 1,
                ..Default::default()
            }],
            bindings: vec![BoundResourceInput {
                stage: ShaderStageKind::Compute as i32,
                source: BindingSourceKind::RootSrv as i32,
                resource_kind: ResourceKind::Buffer as i32,
                title_gpu_va: 0x9000,
                byte_len: blob.byte_len,
                blob_sha256: blob.sha256.clone(),
                view_dxgi_format: fields.view_dxgi_format,
                vb_stride: fields.vb_stride,
                buffer_shift: fields.buffer_shift,
                ..Default::default()
            }],
            stencil_ref: fields.stencil_ref,
            blend_constants: fields.blend_constants.clone(),
            pso_state_hash: fields.pso_state_hash,
            ..Default::default()
        },
        blobs: vec![blob],
    }
}

fn w13_record_and_read(fields: &W13StateFields) -> PipelineInputSample {
    let tmp_path = std::env::temp_dir().join(format!(
        "veprof_w13_{}_{}.veprof",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let guard = init_path(
        &tmp_path,
        RunHeader {
            git_commit: "w13-sha".into(),
            pipeline_inputs: Some(PipelineInputConfig {
                enabled: true,
                max_samples_per_pipeline: 3,
                max_pass_bytes: 10 << 20,
                max_staging_pool_bytes: 64 << 20,
                max_host_backlog_bytes: 0,
                hash_filter: Vec::new(),
                pair_selection: String::new(),
            }),
            ..Default::default()
        },
    )
    .expect("init w13 capture");
    assert_eq!(
        record_pipeline_input_for(guard.session_id(), w13_submission(fields)),
        Publish::Accepted
    );
    finish("w13_done");
    drop(guard);
    let read = read_capture_strict_file(&tmp_path).expect("strict read w13 capture");
    let _ = std::fs::remove_file(&tmp_path);
    validate_pipeline_inputs(&read.capture).expect("validated w13 inputs");
    assert_eq!(read.capture.pipeline_inputs.len(), 1);
    let sample = read.capture.pipeline_inputs[0].clone();
    assert_eq!(sample.pipeline_id, 0x5150);
    assert_eq!(sample.dispatch_args, vec![4, 2, 1]);
    assert_eq!(sample.stages.len(), 1);
    assert_eq!(sample.bindings.len(), 1);
    sample
}

fn assert_w13_fields(sample: &PipelineInputSample, fields: &W13StateFields) {
    let b = &sample.bindings[0];
    assert_eq!(b.view_dxgi_format, fields.view_dxgi_format);
    assert_eq!(b.vb_stride, fields.vb_stride);
    assert_eq!(b.buffer_shift, fields.buffer_shift);
    assert_eq!(sample.stencil_ref, fields.stencil_ref);
    assert_eq!(sample.blend_constants, fields.blend_constants);
    assert_eq!(sample.pso_state_hash, fields.pso_state_hash);
}

#[test]
fn w13_recorder_round_trips_additive_state_fields_and_defaults() {
    let _lock = RECORDER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    finish("cleanup");

    let populated = W13StateFields {
        view_dxgi_format: 41,
        vb_stride: 32,
        buffer_shift: 4,
        stencil_ref: 0x7f,
        blend_constants: vec![0.25, 0.5, -0.75, 1.0],
        pso_state_hash: 0xDEAD_BEEF_0123_4567,
    };
    let sample = w13_record_and_read(&populated);
    assert_w13_fields(&sample, &populated);

    let defaults = W13StateFields {
        view_dxgi_format: 0,
        vb_stride: 0,
        buffer_shift: 0,
        stencil_ref: 0,
        blend_constants: Vec::new(),
        pso_state_hash: 0,
    };
    let sample = w13_record_and_read(&defaults);
    assert_w13_fields(&sample, &defaults);

    let tmp_path = std::env::temp_dir().join(format!(
        "veprof_w13_reject_{}.veprof",
        std::process::id()
    ));
    let guard = init_path(
        &tmp_path,
        RunHeader {
            pipeline_inputs: Some(PipelineInputConfig {
                enabled: true,
                max_samples_per_pipeline: 3,
                ..Default::default()
            }),
            ..Default::default()
        },
    )
    .expect("init w13 reject capture");
    let too_many = W13StateFields {
        blend_constants: vec![0.0; 5],
        ..defaults
    };
    assert_eq!(
        record_pipeline_input_for(guard.session_id(), w13_submission(&too_many)),
        Publish::Failed
    );
    finish("w13_reject_done");
    drop(guard);
    let _ = std::fs::remove_file(&tmp_path);
}

fn w13_capture_with_sample_tail(tail: &[u8]) -> Vec<u8> {
    let mut cap = valid_input_capture_struct();
    let sample = cap.pipeline_inputs.remove(0);
    let mut raw = cap.encode_to_vec();
    let mut sample_wire = sample.encode_to_vec();
    sample_wire.extend_from_slice(tail);
    push_varint(&mut raw, (13u64 << 3) | 2);
    push_varint(&mut raw, sample_wire.len() as u64);
    raw.extend_from_slice(&sample_wire);
    gzip_raw(&raw)
}

fn w13_fixed32_blend(out: &mut Vec<u8>, count: usize) {
    for i in 0..count {
        push_varint(out, (18u64 << 3) | 5);
        out.extend_from_slice(&(i as f32).to_le_bytes());
    }
}

#[test]
fn w13_strict_reader_prechecks_blend_constants_and_new_binding_scalars() {
    assert_eq!(MAX_HOST_INPUT_BACKLOG_BYTES, 256 * 1024 * 1024);

    let mut unpacked4 = Vec::new();
    w13_fixed32_blend(&mut unpacked4, 4);
    let read = read_capture_strict_bytes(&w13_capture_with_sample_tail(&unpacked4))
        .expect("four unpacked fixed32 blend constants are accepted");
    assert_eq!(
        read.capture.pipeline_inputs[0].blend_constants,
        vec![0.0, 1.0, 2.0, 3.0]
    );

    let mut packed4 = Vec::new();
    push_varint(&mut packed4, (18u64 << 3) | 2);
    push_varint(&mut packed4, 16);
    for v in [1.0f32, 0.5, 0.25, 0.125] {
        packed4.extend_from_slice(&v.to_le_bytes());
    }
    let read = read_capture_strict_bytes(&w13_capture_with_sample_tail(&packed4))
        .expect("four packed blend constants are accepted");
    assert_eq!(
        read.capture.pipeline_inputs[0].blend_constants,
        vec![1.0, 0.5, 0.25, 0.125]
    );

    let mut wrong_wire = Vec::new();
    push_varint(&mut wrong_wire, (18u64 << 3) | 0);
    push_varint(&mut wrong_wire, 1);
    assert!(matches!(
        read_capture_strict_bytes(&w13_capture_with_sample_tail(&wrong_wire)),
        Err(ReadError::CorruptProtobuf(_))
    ));

    let mut fixed64_wire = Vec::new();
    push_varint(&mut fixed64_wire, (18u64 << 3) | 1);
    fixed64_wire.extend_from_slice(&[0u8; 8]);
    assert!(matches!(
        read_capture_strict_bytes(&w13_capture_with_sample_tail(&fixed64_wire)),
        Err(ReadError::CorruptProtobuf(_))
    ));

    let mut unaligned = Vec::new();
    push_varint(&mut unaligned, (18u64 << 3) | 2);
    push_varint(&mut unaligned, 6);
    unaligned.extend_from_slice(&[0u8; 6]);
    assert!(matches!(
        read_capture_strict_bytes(&w13_capture_with_sample_tail(&unaligned)),
        Err(ReadError::CorruptProtobuf(_))
    ));

    let mut packed5 = Vec::new();
    push_varint(&mut packed5, (18u64 << 3) | 2);
    push_varint(&mut packed5, 20);
    packed5.extend_from_slice(&[0u8; 20]);
    assert!(matches!(
        read_capture_strict_bytes(&w13_capture_with_sample_tail(&packed5)),
        Err(ReadError::LimitExceeded {
            kind: "blend_constants_per_sample",
            limit: 4
        })
    ));

    let mut mixed5 = Vec::new();
    w13_fixed32_blend(&mut mixed5, 4);
    push_varint(&mut mixed5, (18u64 << 3) | 2);
    push_varint(&mut mixed5, 4);
    mixed5.extend_from_slice(&[0u8; 4]);
    assert!(matches!(
        read_capture_strict_bytes(&w13_capture_with_sample_tail(&mixed5)),
        Err(ReadError::LimitExceeded {
            kind: "blend_constants_per_sample",
            limit: 4
        })
    ));

    for (fnum, wire) in [(17u64, 2u64), (19, 2)] {
        let mut bad_scalar = Vec::new();
        push_varint(&mut bad_scalar, (fnum << 3) | wire);
        push_varint(&mut bad_scalar, 1);
        bad_scalar.push(0);
        assert!(matches!(
            read_capture_strict_bytes(&w13_capture_with_sample_tail(&bad_scalar)),
            Err(ReadError::CorruptProtobuf(_))
        ));
    }

    for bfield in [23u64, 24, 25] {
        let mut binding = Vec::new();
        push_varint(&mut binding, (bfield << 3) | 2);
        push_varint(&mut binding, 1);
        binding.push(0);
        let mut bad_binding = Vec::new();
        push_varint(&mut bad_binding, (15u64 << 3) | 2);
        push_varint(&mut bad_binding, binding.len() as u64);
        bad_binding.extend_from_slice(&binding);
        assert!(matches!(
            read_capture_strict_bytes(&w13_capture_with_sample_tail(&bad_binding)),
            Err(ReadError::CorruptProtobuf(_))
        ));
    }
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "veprof_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct BlobDirEnvGuard {
    prev: Option<std::ffi::OsString>,
}

impl BlobDirEnvGuard {
    fn set(val: Option<&str>) -> Self {
        let prev = std::env::var_os(BLOB_DIR_ENV);
        // Caller holds RECORDER_TEST_LOCK to serialize environment mutations.
        unsafe {
            match val {
                Some(v) => std::env::set_var(BLOB_DIR_ENV, v),
                None => std::env::remove_var(BLOB_DIR_ENV),
            }
        }
        Self { prev }
    }
}

impl Drop for BlobDirEnvGuard {
    fn drop(&mut self) {
        unsafe {
            match &self.prev {
                Some(v) => std::env::set_var(BLOB_DIR_ENV, v),
                None => std::env::remove_var(BLOB_DIR_ENV),
            }
        }
    }
}

#[test]
fn blob_store_put_sharded_atomic_skip_present_and_hash_mismatch() {
    let tmp = TempDirGuard::new("blob_put");
    let store = BlobStore::new(tmp.path());
    assert_eq!(store.root(), tmp.path());

    let data = b"shared-cross-capture-blob-payload".to_vec();
    let hash = content_hash(&data);
    let hex = vesuvite_perf_format::format_hash_hex(&hash);
    let expected_sharded = tmp.path().join(&hex[..2]).join(format!("{hex}.bin"));
    let expected_flat = tmp.path().join(format!("{hex}.bin"));
    assert_eq!(store.sharded_path(&hash), expected_sharded);
    assert_eq!(store.flat_path(&hash), expected_flat);

    assert_eq!(
        store.put(&hash, &data).expect("first put writes"),
        BlobPutOutcome::Written
    );
    assert_eq!(std::fs::read(&expected_sharded).expect("read sharded"), data);

    let shard_entries: Vec<String> = std::fs::read_dir(expected_sharded.parent().unwrap())
        .expect("read shard dir")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(shard_entries, vec![format!("{hex}.bin")]);

    let meta_before = std::fs::metadata(&expected_sharded).expect("meta before");
    assert_eq!(
        store.put(&hash, &data).expect("second put skips"),
        BlobPutOutcome::AlreadyPresent
    );
    let meta_after = std::fs::metadata(&expected_sharded).expect("meta after");
    assert_eq!(
        meta_before.modified().expect("mtime before"),
        meta_after.modified().expect("mtime after")
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(meta_before.ino(), meta_after.ino());
    }

    let (pb_hash, pb_outcome) = store.put_bytes(&data).expect("put_bytes existing");
    assert_eq!(pb_hash, hash);
    assert_eq!(pb_outcome, BlobPutOutcome::AlreadyPresent);

    let other = b"second-unique-blob".to_vec();
    let (other_hash, other_outcome) = store.put_bytes(&other).expect("put_bytes new");
    assert_eq!(other_hash, content_hash(&other));
    assert_eq!(other_outcome, BlobPutOutcome::Written);

    let mut wrong_hash = hash;
    wrong_hash[0] ^= 0xff;
    let err = store
        .put(&wrong_hash, &data)
        .expect_err("hash mismatch must fail closed");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(!store.sharded_path(&wrong_hash).exists());

    let flat_only = b"legacy-flat-blob-bytes".to_vec();
    let flat_hash = content_hash(&flat_only);
    std::fs::write(store.flat_path(&flat_hash), &flat_only).expect("write flat blob");
    assert_eq!(
        store.put(&flat_hash, &flat_only).expect("flat hit skips"),
        BlobPutOutcome::AlreadyPresent
    );
    assert!(!store.sharded_path(&flat_hash).exists());
}

#[test]
fn blob_store_stat_and_get_verified_sharded_flat_and_fail_closed() {
    let tmp = TempDirGuard::new("blob_get");
    let store = BlobStore::new(tmp.path());

    let missing_hash = content_hash(b"never-written");
    assert_eq!(store.stat(&missing_hash).expect("stat missing"), None);
    assert!(matches!(
        store.get_verified(&missing_hash, 13),
        Err(ReadError::MissingBlob { .. })
    ));

    let sharded_data = b"verified-sharded-payload".to_vec();
    let (sharded_hash, outcome) = store.put_bytes(&sharded_data).expect("put sharded");
    assert_eq!(outcome, BlobPutOutcome::Written);
    assert_eq!(
        store.stat(&sharded_hash).expect("stat sharded"),
        Some(sharded_data.len() as u64)
    );
    assert_eq!(
        store
            .get_verified(&sharded_hash, sharded_data.len() as u64)
            .expect("get sharded"),
        sharded_data
    );
    assert!(matches!(
        store.get_verified(&sharded_hash, sharded_data.len() as u64 + 1),
        Err(ReadError::InvalidBlob { .. })
    ));

    let mut corrupted = sharded_data.clone();
    corrupted[0] ^= 0x55;
    std::fs::write(store.sharded_path(&sharded_hash), &corrupted).expect("corrupt sharded");
    assert!(matches!(
        store.get_verified(&sharded_hash, corrupted.len() as u64),
        Err(ReadError::InvalidBlob { .. })
    ));

    let flat_data = b"verified-flat-fallback".to_vec();
    let flat_hash = content_hash(&flat_data);
    std::fs::write(store.flat_path(&flat_hash), &flat_data).expect("write flat");
    assert_eq!(
        store.stat(&flat_hash).expect("stat flat"),
        Some(flat_data.len() as u64)
    );
    assert_eq!(
        store
            .get_verified(&flat_hash, flat_data.len() as u64)
            .expect("get flat"),
        flat_data
    );

    let mut corrupted_flat = flat_data.clone();
    corrupted_flat[1] ^= 0xaa;
    std::fs::write(store.flat_path(&flat_hash), &corrupted_flat).expect("corrupt flat");
    assert!(matches!(
        store.get_verified(&flat_hash, corrupted_flat.len() as u64),
        Err(ReadError::InvalidBlob { .. })
    ));
}

#[test]
fn resolve_blob_dir_env_precedence_and_veprof_sibling() {
    let _lock = RECORDER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env_unset = BlobDirEnvGuard::set(None);

    let capture_path = Path::new("/tmp/veprof_captures/run_01.veprof");
    assert_eq!(
        resolve_blob_dir(Some(capture_path)),
        Some(PathBuf::from("/tmp/veprof_captures/blobs"))
    );
    assert_eq!(resolve_blob_dir(Some(Path::new("bare.veprof"))), None);
    assert_eq!(resolve_blob_dir(None), None);

    {
        let _env_empty = BlobDirEnvGuard::set(Some(""));
        assert_eq!(
            resolve_blob_dir(Some(capture_path)),
            Some(PathBuf::from("/tmp/veprof_captures/blobs"))
        );
    }

    {
        let _env_override = BlobDirEnvGuard::set(Some("/var/cache/vesuvite-blobs"));
        assert_eq!(
            resolve_blob_dir(Some(capture_path)),
            Some(PathBuf::from("/var/cache/vesuvite-blobs"))
        );
        assert_eq!(
            resolve_blob_dir(None),
            Some(PathBuf::from("/var/cache/vesuvite-blobs"))
        );
    }
}

#[test]
fn external_blob_recorder_and_reader_round_trip_and_fail_closed() {
    let _lock = RECORDER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    finish("cleanup");
    let _env_unset = BlobDirEnvGuard::set(None);

    let tmp = TempDirGuard::new("ext_roundtrip");
    let veprof_path = tmp.path().join("capture.veprof");
    let blob_dir = tmp.path().join("blobs");
    let store = BlobStore::new(&blob_dir);

    let payload_a = b"external-vertex-buffer-payload-a".to_vec();
    let payload_b = b"external-constant-buffer-payload-b".to_vec();
    let (hash_a, outcome_a) = store.put_bytes(&payload_a).expect("put a");
    let (hash_b, outcome_b) = store.put_bytes(&payload_b).expect("put b");
    assert_eq!(outcome_a, BlobPutOutcome::Written);
    assert_eq!(outcome_b, BlobPutOutcome::Written);

    let guard = init_path(
        &veprof_path,
        RunHeader {
            git_commit: "ext-blob-sha".into(),
            pipeline_inputs: Some(PipelineInputConfig {
                enabled: true,
                max_samples_per_pipeline: 4,
                max_pass_bytes: 10 << 20,
                max_staging_pool_bytes: 64 << 20,
                max_host_backlog_bytes: 0,
                hash_filter: Vec::new(),
                pair_selection: String::new(),
            }),
            ..Default::default()
        },
    )
    .expect("init external blob capture");
    let sid = guard.session_id();
    assert_eq!(session_blob_dir_for(sid), Some(blob_dir.clone()));
    assert_eq!(session_blob_dir_for(0), None);
    assert_eq!(session_blob_dir_for(sid.wrapping_add(1)), None);

    let ext_submission = PipelineInputSubmission {
        pipeline_name: "cs_ext_blobs".into(),
        stage_shader_hashes: vec!["abcdef01".into()],
        unsupported_details: Vec::new(),
        sample: PipelineInputSample {
            timestamp_ns: 100,
            frame_index: 1,
            submission_id: 1,
            list_id: 1,
            pipeline_id: 0xAA01,
            dispatch_kind: DispatchKind::Dispatch as i32,
            dispatch_args: vec![1, 1, 1],
            pass_captured_bytes: (payload_a.len() + payload_b.len()) as u64,
            stages: vec![StageInputSnapshot {
                stage: ShaderStageKind::Compute as i32,
                user_data: vec![1, 2],
                inline_dwords: 2,
                ..Default::default()
            }],
            bindings: vec![
                BoundResourceInput {
                    stage: ShaderStageKind::Compute as i32,
                    source: BindingSourceKind::RootSrv as i32,
                    resource_kind: ResourceKind::Buffer as i32,
                    title_gpu_va: 0x1000,
                    byte_len: payload_a.len() as u64,
                    blob_sha256: hash_a.to_vec(),
                    ..Default::default()
                },
                BoundResourceInput {
                    stage: ShaderStageKind::Compute as i32,
                    source: BindingSourceKind::RootCbv as i32,
                    resource_kind: ResourceKind::Buffer as i32,
                    title_gpu_va: 0x2000,
                    byte_len: payload_b.len() as u64,
                    blob_sha256: hash_b.to_vec(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        },
        blobs: Vec::new(),
    };
    assert_eq!(
        record_pipeline_input_for(sid, ext_submission),
        Publish::Accepted
    );

    let missing_hash = content_hash(b"not-written-to-store");
    let missing_submission = PipelineInputSubmission {
        pipeline_name: "cs_missing_ext".into(),
        stage_shader_hashes: vec!["abcdef02".into()],
        unsupported_details: Vec::new(),
        sample: PipelineInputSample {
            timestamp_ns: 200,
            frame_index: 1,
            submission_id: 2,
            list_id: 1,
            pipeline_id: 0xAA02,
            dispatch_kind: DispatchKind::Dispatch as i32,
            dispatch_args: vec![1, 1, 1],
            pass_captured_bytes: 20,
            stages: vec![StageInputSnapshot {
                stage: ShaderStageKind::Compute as i32,
                user_data: vec![3],
                inline_dwords: 1,
                ..Default::default()
            }],
            bindings: vec![BoundResourceInput {
                stage: ShaderStageKind::Compute as i32,
                source: BindingSourceKind::RootSrv as i32,
                resource_kind: ResourceKind::Buffer as i32,
                title_gpu_va: 0x3000,
                byte_len: 20,
                blob_sha256: missing_hash.to_vec(),
                ..Default::default()
            }],
            ..Default::default()
        },
        blobs: Vec::new(),
    };
    assert_eq!(
        record_pipeline_input_for(sid, missing_submission),
        Publish::Accepted
    );

    finish("ext_done");
    drop(guard);

    let read = read_capture_strict_file(&veprof_path).expect("auto-resolved strict file read");
    assert!(read.capture.input_blobs.is_empty());
    assert_eq!(read.capture.pipeline_inputs.len(), 1);
    let footer = &read.capture.footers[0];
    assert_eq!(footer.input_samples_written, 1);
    assert_eq!(footer.input_blobs_written, 0);
    assert_eq!(footer.input_blobs_deduped, 0);
    assert_eq!(footer.input_bytes_written, 0);
    assert_eq!(footer.input_dropped_readback_failed, 1);

    assert!(matches!(
        validate_pipeline_inputs(&read.capture),
        Err(ReadError::MissingBlob { .. })
    ));
    assert!(matches!(
        read_capture_strict_file_with_blob_store(
            &veprof_path,
            StrictReadLimits::default(),
            None
        ),
        Err(ReadError::MissingBlob { .. })
    ));

    let raw_bytes = std::fs::read(&veprof_path).expect("read raw veprof bytes");
    assert!(matches!(
        read_capture_strict_bytes(&raw_bytes),
        Err(ReadError::MissingBlob { .. })
    ));
    let from_bytes = read_capture_strict_bytes_with_blob_store(
        &raw_bytes,
        StrictReadLimits::default(),
        Some(store.clone()),
    )
    .expect("strict bytes with explicit store");
    assert_eq!(from_bytes.capture.pipeline_inputs.len(), 1);

    let validated = validate_pipeline_inputs_with_store(&read.capture, Some(store.clone()))
        .expect("validate with store");
    assert_eq!(validated.blob_bytes(&hash_a), None);
    assert_eq!(validated.blob_len(&hash_a), Some(payload_a.len() as u64));
    assert_eq!(validated.blob_len(&hash_b), Some(payload_b.len() as u64));
    assert_eq!(validated.external_blob_count(), 2);
    assert_eq!(validated.total_blob_count(), 2);
    assert!(matches!(
        validated.read_blob(&hash_a).expect("read ext a"),
        Some(Cow::Owned(ref bytes)) if bytes == &payload_a
    ));
    assert!(matches!(
        validated.read_blob(&hash_b).expect("read ext b"),
        Some(Cow::Owned(ref bytes)) if bytes == &payload_b
    ));
    assert_eq!(validated.read_blob(&[0u8; 32]).expect("read unknown"), None);

    let mut corrupt_a = payload_a.clone();
    corrupt_a[0] ^= 0xff;
    std::fs::write(store.sharded_path(&hash_a), &corrupt_a).expect("corrupt a");
    assert!(matches!(
        validated.read_blob(&hash_a),
        Err(ReadError::InvalidBlob { .. })
    ));

    std::fs::write(store.sharded_path(&hash_a), &payload_a[..4]).expect("truncate a");
    assert!(matches!(
        validate_pipeline_inputs_with_store(&read.capture, Some(store.clone())),
        Err(ReadError::InvalidBlob { .. })
    ));

    std::fs::remove_file(store.sharded_path(&hash_a)).expect("remove a");
    assert!(matches!(
        validate_pipeline_inputs_with_store(&read.capture, Some(store)),
        Err(ReadError::MissingBlob { .. })
    ));
    assert!(matches!(
        read_capture_strict_file(&veprof_path),
        Err(ReadError::MissingBlob { .. })
    ));

    let inline_cap = valid_input_capture_struct();
    let inline_hash = inline_cap.input_blobs[0].sha256.clone();
    let inline_expected = inline_cap.input_blobs[0].data.clone();
    let inline_validated =
        validate_pipeline_inputs_with_store(&inline_cap, None).expect("inline compat");
    assert_eq!(inline_validated.external_blob_count(), 0);
    assert_eq!(inline_validated.total_blob_count(), inline_cap.input_blobs.len());
    assert_eq!(
        inline_validated.blob_len(&inline_hash),
        Some(inline_expected.len() as u64)
    );
    assert_eq!(
        inline_validated.blob_bytes(&inline_hash),
        Some(inline_expected.as_slice())
    );
    assert!(matches!(
        inline_validated.read_blob(&inline_hash).expect("read inline"),
        Some(Cow::Borrowed(bytes)) if bytes == inline_expected.as_slice()
    ));
}

fn resource_heap_sample_and_blobs() -> (PipelineInputBlob, PipelineInputBlob, Capture) {
    let tex_blob = PipelineInputBlob::from_bytes(vec![0x5Au8; 64]);
    let buf_blob = PipelineInputBlob::from_bytes(b"resource-heap-buffer-bytes".to_vec());
    let cap = Capture {
        format: FORMAT,
        headers: vec![RunHeader {
            git_commit: "rheap-sha".into(),
            pipeline_inputs: Some(PipelineInputConfig {
                enabled: true,
                max_samples_per_pipeline: 4,
                max_pass_bytes: 10 << 20,
                max_staging_pool_bytes: 64 << 20,
                max_host_backlog_bytes: 128 << 20,
                hash_filter: Vec::new(),
                pair_selection: String::new(),
            }),
            ..Default::default()
        }],
        strings: vec![
            StringEntry {
                id: 1,
                value: "cs_bindless_heap".into(),
            },
            StringEntry {
                id: 2,
                value: "a1b2c3d4e5f60718".into(),
            },
            StringEntry {
                id: 3,
                value: "unmapped_heap_descriptor".into(),
            },
        ],
        input_blobs: vec![tex_blob.clone(), buf_blob.clone()],
        pipeline_inputs: vec![PipelineInputSample {
            timestamp_ns: 777,
            frame_index: 5,
            submission_id: 9,
            list_id: 3,
            pipeline_id: 0xBEEF,
            pipeline_name_id: 1,
            sample_index: 0,
            dispatch_kind: DispatchKind::Dispatch as i32,
            dispatch_args: vec![8, 4, 1],
            pass_captured_bytes: tex_blob.byte_len + buf_blob.byte_len,
            stages: vec![StageInputSnapshot {
                stage: ShaderStageKind::Compute as i32,
                shader_hash_id: 2,
                user_data: vec![42, 1337],
                inline_dwords: 2,
            }],
            bindings: vec![
                BoundResourceInput {
                    stage: ShaderStageKind::Compute as i32,
                    source: BindingSourceKind::ResourceHeap as i32,
                    resource_kind: ResourceKind::Texture2d as i32,
                    root_slot: 0,
                    table_slot_offset: 42,
                    writable_uav: false,
                    title_gpu_va: 0x1000_0000,
                    byte_offset: 0,
                    byte_len: tex_blob.byte_len,
                    blob_sha256: tex_blob.sha256.clone(),
                    dxgi_format: 28,
                    width: 4,
                    height: 4,
                    depth_or_layers: 1,
                    mip_level: 0,
                    array_slice: 0,
                    row_pitch: 16,
                    sample_count: 1,
                    original_layout: 1,
                    sampler_words: Vec::new(),
                    view_mip_count: 1,
                    view_layer_count: 1,
                    view_dxgi_format: 29,
                    vb_stride: 0,
                    buffer_shift: 0,
                    buffer_stride: 0,
                    plane_slice: 0,
                    resource_mip_levels: 0,
                    view_component_mapping: 0,
                },
                BoundResourceInput {
                    stage: ShaderStageKind::Compute as i32,
                    source: BindingSourceKind::ResourceHeap as i32,
                    resource_kind: ResourceKind::Buffer as i32,
                    root_slot: 0,
                    table_slot_offset: 1337,
                    writable_uav: true,
                    title_gpu_va: 0x2000_0000,
                    byte_offset: 16,
                    byte_len: buf_blob.byte_len,
                    blob_sha256: buf_blob.sha256.clone(),
                    dxgi_format: 0,
                    width: 0,
                    height: 0,
                    depth_or_layers: 0,
                    mip_level: 0,
                    array_slice: 0,
                    row_pitch: 0,
                    sample_count: 0,
                    original_layout: 0,
                    sampler_words: Vec::new(),
                    view_mip_count: 0,
                    view_layer_count: 0,
                    view_dxgi_format: 0,
                    vb_stride: 0,
                    buffer_shift: 2,
                    buffer_stride: 0,
                    plane_slice: 0,
                    resource_mip_levels: 0,
                    view_component_mapping: 0,
                },
            ],
            unsupported_bindings: vec![UnsupportedBinding {
                stage: ShaderStageKind::Compute as i32,
                source: BindingSourceKind::ResourceHeap as i32,
                root_slot: 0,
                table_slot_offset: 4096,
                reason: UnsupportedBindingReason::UnresolvedBacking as i32,
                title_gpu_va: 0x3000_0000,
                requested_bytes: 128,
                dxgi_format: 0,
                sample_count: 0,
                detail_id: 3,
            }],
            ..Default::default()
        }],
        footers: vec![RunFooter {
            end_unix_ms: 3000,
            total_frames: 0,
            stop_reason: "done".into(),
            input_samples_written: 1,
            input_blobs_written: 2,
            input_bytes_written: tex_blob.byte_len + buf_blob.byte_len,
            ..Default::default()
        }],
        ..Default::default()
    };
    (tex_blob, buf_blob, cap)
}

fn write_capture_with_writer(cap: &Capture) -> Vec<u8> {
    let mut writer = CaptureWriter::new(Vec::new()).expect("create writer");
    for h in &cap.headers {
        writer.write(CaptureField::Header(h.clone())).expect("write header");
    }
    for s in &cap.strings {
        writer.write(CaptureField::String(s.clone())).expect("write string");
    }
    for b in &cap.input_blobs {
        writer.write(CaptureField::InputBlob(b.clone())).expect("write blob");
    }
    for p in &cap.pipeline_inputs {
        writer
            .write(CaptureField::PipelineInput(p.clone()))
            .expect("write pipeline input");
    }
    for f in &cap.footers {
        writer.write(CaptureField::Footer(f.clone())).expect("write footer");
    }
    writer.finish().expect("finish capture")
}

#[test]
fn resource_heap_inline_and_external_blob_store_round_trip() {
    let defaults = StrictReadLimits::default();
    assert_eq!(defaults.max_bindings_per_sample, 65_536);
    assert_eq!(defaults.max_unsupported_per_sample, 65_536);

    let (tex_blob, buf_blob, inline_cap) = resource_heap_sample_and_blobs();
    let inline_bytes = write_capture_with_writer(&inline_cap);
    let parsed_inline =
        read_capture_strict_bytes(&inline_bytes).expect("strict read inline ResourceHeap capture");
    let validated_inline = validate_pipeline_inputs_with_store(&parsed_inline.capture, None)
        .expect("validate inline ResourceHeap capture");
    assert_eq!(validated_inline.samples.len(), 1);
    let sample = &validated_inline.samples[0];
    assert_eq!(sample.bindings.len(), 2);
    assert_eq!(sample.bindings[0].source, BindingSourceKind::ResourceHeap as i32);
    assert_eq!(sample.bindings[0].root_slot, 0);
    assert_eq!(sample.bindings[0].table_slot_offset, 42);
    assert_eq!(sample.bindings[0].view_dxgi_format, 29);
    assert_eq!(sample.bindings[1].source, BindingSourceKind::ResourceHeap as i32);
    assert_eq!(sample.bindings[1].root_slot, 0);
    assert_eq!(sample.bindings[1].table_slot_offset, 1337);
    assert!(sample.bindings[1].writable_uav);
    assert_eq!(sample.bindings[1].buffer_shift, 2);
    assert_eq!(sample.unsupported_bindings.len(), 1);
    assert_eq!(
        sample.unsupported_bindings[0].source,
        BindingSourceKind::ResourceHeap as i32
    );
    assert_eq!(sample.unsupported_bindings[0].root_slot, 0);
    assert_eq!(sample.unsupported_bindings[0].table_slot_offset, 4096);
    assert!(matches!(
        validated_inline
            .read_blob(&tex_blob.sha256)
            .expect("read inline tex"),
        Some(Cow::Borrowed(bytes)) if bytes == tex_blob.data.as_slice()
    ));
    assert!(matches!(
        validated_inline
            .read_blob(&buf_blob.sha256)
            .expect("read inline buf"),
        Some(Cow::Borrowed(bytes)) if bytes == buf_blob.data.as_slice()
    ));

    let tmp = TempDirGuard::new("resource_heap_ext");
    let store = BlobStore::new(tmp.path().join("blobs"));
    let (tex_hash, tex_out) = store.put_bytes(&tex_blob.data).expect("put tex blob");
    let (buf_hash, buf_out) = store.put_bytes(&buf_blob.data).expect("put buf blob");
    assert_eq!(tex_out, BlobPutOutcome::Written);
    assert_eq!(buf_out, BlobPutOutcome::Written);

    let mut ext_cap = inline_cap.clone();
    ext_cap.input_blobs.clear();
    let ext_bytes = write_capture_with_writer(&ext_cap);
    let parsed_ext = read_capture_strict_bytes_with_blob_store(
        &ext_bytes,
        StrictReadLimits::default(),
        Some(store.clone()),
    )
    .expect("strict read external ResourceHeap capture");
    let validated_ext = validate_pipeline_inputs_with_store(&parsed_ext.capture, Some(store))
        .expect("validate external ResourceHeap capture");
    assert_eq!(validated_ext.external_blob_count(), 2);
    assert!(matches!(
        validated_ext.read_blob(&tex_hash).expect("read ext tex"),
        Some(Cow::Owned(ref bytes)) if bytes == &tex_blob.data
    ));
    assert!(matches!(
        validated_ext.read_blob(&buf_hash).expect("read ext buf"),
        Some(Cow::Owned(ref bytes)) if bytes == &buf_blob.data
    ));
    assert!(matches!(
        validate_pipeline_inputs_with_store(&parsed_ext.capture, None),
        Err(ReadError::MissingBlob {
            sample_index: 0,
            binding_index: 0,
            ..
        })
    ));

    let mut dense_cap = inline_cap;
    dense_cap.input_blobs = vec![buf_blob.clone()];
    dense_cap.pipeline_inputs[0].pass_captured_bytes = buf_blob.byte_len;
    dense_cap.pipeline_inputs[0].bindings = (0..5_000u32)
        .map(|slot| BoundResourceInput {
            stage: ShaderStageKind::Compute as i32,
            source: BindingSourceKind::ResourceHeap as i32,
            resource_kind: ResourceKind::Buffer as i32,
            root_slot: 0,
            table_slot_offset: slot,
            byte_len: buf_blob.byte_len,
            blob_sha256: buf_blob.sha256.clone(),
            ..Default::default()
        })
        .collect();
    let dense_bytes = write_capture_with_writer(&dense_cap);
    let parsed_dense = read_capture_strict_bytes(&dense_bytes)
        .expect("5000 ResourceHeap bindings fit raised default limit");
    assert_eq!(parsed_dense.capture.pipeline_inputs[0].bindings.len(), 5_000);
}

#[test]
fn resource_heap_validation_rejects_bad_slot_missing_blob_and_zero_geometry() {
    let (_tex_blob, _buf_blob, base) = resource_heap_sample_and_blobs();

    let mut bad_binding_slot = base.clone();
    bad_binding_slot.pipeline_inputs[0].bindings[0].root_slot = 1;
    assert!(matches!(
        validate_pipeline_inputs_with_store(&bad_binding_slot, None),
        Err(ReadError::InvalidSample {
            sample_index: 0,
            ref reason,
        }) if reason.contains("ResourceHeap") && reason.contains("root_slot")
    ));
    assert!(matches!(
        read_capture_strict_bytes(&gzip_raw(&bad_binding_slot.encode_to_vec())),
        Err(ReadError::InvalidSample { sample_index: 0, .. })
    ));

    let mut bad_unsup_slot = base.clone();
    bad_unsup_slot.pipeline_inputs[0].unsupported_bindings[0].root_slot = 3;
    assert!(matches!(
        validate_pipeline_inputs_with_store(&bad_unsup_slot, None),
        Err(ReadError::InvalidSample {
            sample_index: 0,
            ref reason,
        }) if reason.contains("ResourceHeap") && reason.contains("root_slot")
    ));
    assert!(matches!(
        read_capture_strict_bytes(&gzip_raw(&bad_unsup_slot.encode_to_vec())),
        Err(ReadError::InvalidSample { sample_index: 0, .. })
    ));

    let tmp = TempDirGuard::new("resource_heap_missing_blob");
    let store = BlobStore::new(tmp.path().join("blobs"));
    let mut missing_ext = base.clone();
    missing_ext.input_blobs.clear();
    assert!(matches!(
        validate_pipeline_inputs_with_store(&missing_ext, Some(store.clone())),
        Err(ReadError::MissingBlob {
            sample_index: 0,
            binding_index: 0,
            ..
        })
    ));
    assert!(matches!(
        read_capture_strict_bytes_with_blob_store(
            &gzip_raw(&missing_ext.encode_to_vec()),
            StrictReadLimits::default(),
            Some(store),
        ),
        Err(ReadError::MissingBlob {
            sample_index: 0,
            binding_index: 0,
            ..
        })
    ));

    for zero_field in 0..4u8 {
        let mut zero_geom = base.clone();
        let tex = &mut zero_geom.pipeline_inputs[0].bindings[0];
        match zero_field {
            0 => tex.width = 0,
            1 => tex.height = 0,
            2 => tex.depth_or_layers = 0,
            _ => tex.row_pitch = 0,
        }
        assert!(matches!(
            validate_pipeline_inputs_with_store(&zero_geom, None),
            Err(ReadError::InvalidSample { sample_index: 0, .. })
        ));
    }
}

#[test]
fn resource_heap_recorder_accepts_valid_and_rejects_nonzero_root_slot() {
    let _lock = RECORDER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    finish("cleanup");
    let _env_unset = BlobDirEnvGuard::set(None);

    let tmp = TempDirGuard::new("resource_heap_rec");
    let veprof_path = tmp.path().join("rheap.veprof");

    let guard = init_path(
        &veprof_path,
        RunHeader {
            git_commit: "rheap-rec-sha".into(),
            pipeline_inputs: Some(PipelineInputConfig {
                enabled: true,
                max_samples_per_pipeline: 4,
                max_pass_bytes: 10 << 20,
                max_staging_pool_bytes: 64 << 20,
                max_host_backlog_bytes: 0,
                hash_filter: Vec::new(),
                pair_selection: String::new(),
            }),
            ..Default::default()
        },
    )
    .expect("init resource heap capture");
    let sid = guard.session_id();

    let tex_blob = PipelineInputBlob::from_bytes(vec![0x33u8; 64]);
    let buf_blob = PipelineInputBlob::from_bytes(b"rec-resource-heap-buf".to_vec());
    let valid_sub = PipelineInputSubmission {
        pipeline_name: "cs_rheap_rec".into(),
        stage_shader_hashes: vec!["0123456789abcdef".into()],
        unsupported_details: vec!["heap_slot_unresolved".into()],
        sample: PipelineInputSample {
            timestamp_ns: 900,
            frame_index: 2,
            submission_id: 4,
            list_id: 1,
            pipeline_id: 0xCAFE,
            dispatch_kind: DispatchKind::Dispatch as i32,
            dispatch_args: vec![2, 2, 1],
            pass_captured_bytes: tex_blob.byte_len + buf_blob.byte_len,
            stages: vec![StageInputSnapshot {
                stage: ShaderStageKind::Compute as i32,
                user_data: vec![7],
                inline_dwords: 1,
                ..Default::default()
            }],
            bindings: vec![
                BoundResourceInput {
                    stage: ShaderStageKind::Compute as i32,
                    source: BindingSourceKind::ResourceHeap as i32,
                    resource_kind: ResourceKind::Texture2d as i32,
                    root_slot: 0,
                    table_slot_offset: 99,
                    title_gpu_va: 0x4000_0000,
                    byte_len: tex_blob.byte_len,
                    blob_sha256: tex_blob.sha256.clone(),
                    dxgi_format: 28,
                    width: 4,
                    height: 4,
                    depth_or_layers: 1,
                    row_pitch: 16,
                    sample_count: 1,
                    original_layout: 1,
                    view_mip_count: 1,
                    view_layer_count: 1,
                    ..Default::default()
                },
                BoundResourceInput {
                    stage: ShaderStageKind::Compute as i32,
                    source: BindingSourceKind::ResourceHeap as i32,
                    resource_kind: ResourceKind::Buffer as i32,
                    root_slot: 0,
                    table_slot_offset: 17,
                    writable_uav: true,
                    title_gpu_va: 0x5000_0000,
                    byte_len: buf_blob.byte_len,
                    blob_sha256: buf_blob.sha256.clone(),
                    ..Default::default()
                },
            ],
            unsupported_bindings: vec![UnsupportedBinding {
                stage: ShaderStageKind::Compute as i32,
                source: BindingSourceKind::ResourceHeap as i32,
                root_slot: 0,
                table_slot_offset: 256,
                reason: UnsupportedBindingReason::UnresolvedBacking as i32,
                title_gpu_va: 0x6000_0000,
                requested_bytes: 64,
                ..Default::default()
            }],
            ..Default::default()
        },
        blobs: vec![tex_blob.clone(), buf_blob.clone()],
    };

    assert_eq!(
        record_pipeline_input_for(sid, valid_sub.clone()),
        Publish::Accepted
    );

    let mut bad_binding = valid_sub.clone();
    bad_binding.sample.bindings[0].root_slot = 1;
    assert_eq!(
        record_pipeline_input_for(sid, bad_binding),
        Publish::Failed
    );

    let mut bad_unsup = valid_sub;
    bad_unsup.sample.unsupported_bindings[0].root_slot = 2;
    assert_eq!(
        record_pipeline_input_for(sid, bad_unsup),
        Publish::Failed
    );

    finish("resource_heap_done");
    drop(guard);

    let read = read_capture_strict_file(&veprof_path).expect("strict read recorded ResourceHeap");
    let validated = validate_pipeline_inputs_with_store(&read.capture, None)
        .expect("validate recorded ResourceHeap");
    assert_eq!(validated.samples.len(), 1);
    let sample = &validated.samples[0];
    assert_eq!(sample.bindings.len(), 2);
    assert_eq!(sample.bindings[0].source, BindingSourceKind::ResourceHeap as i32);
    assert_eq!(sample.bindings[0].root_slot, 0);
    assert_eq!(sample.bindings[0].table_slot_offset, 99);
    assert_eq!(sample.bindings[1].source, BindingSourceKind::ResourceHeap as i32);
    assert_eq!(sample.bindings[1].root_slot, 0);
    assert_eq!(sample.bindings[1].table_slot_offset, 17);
    assert_eq!(sample.unsupported_bindings.len(), 1);
    assert_eq!(
        sample.unsupported_bindings[0].source,
        BindingSourceKind::ResourceHeap as i32
    );
    assert_eq!(sample.unsupported_bindings[0].root_slot, 0);
    assert_eq!(sample.unsupported_bindings[0].table_slot_offset, 256);
    assert_eq!(
        validated.blob_bytes(&tex_blob.sha256),
        Some(tex_blob.data.as_slice())
    );
    assert_eq!(
        validated.blob_bytes(&buf_blob.sha256),
        Some(buf_blob.data.as_slice())
    );
}

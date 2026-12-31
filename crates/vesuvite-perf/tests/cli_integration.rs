use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;
use vesuvite_perf::{
    FrameWindow, diff_captures, export_perfetto, query_metrics, run_from_args_to_writer, summarize,
    top_shaders,
};
use vesuvite_perf_format::v1::{
    BarrierSiteCount, FramePhase, FrameSample, LtoStats, MemorySnapshot, PlacedArenaStats,
    PrepPhaseBreakdown, QueueKind, RunFooter, RunHeader, Set0UploadStats, ShaderTimingBlock,
    ShaderTimingEntry, SlowFrameRecord, SubsystemSnapshot, TransferStats, VkMemPools,
};
use vesuvite_perf_format::{
    CaptureField, CaptureWriter, Interner, PREP_PHASE_NAMES, read_capture_file,
};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn temp_file(stem: &str, ext: &str) -> PathBuf {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("veprof_test_{pid}_{id}_{stem}.{ext}"))
}

struct FixtureOpts {
    commit: &'static str,
    frame_us_base: u64,
    prep_us_base: u64,
    vram_mb: u64,
    rss_mb: u64,
    upload_grows: u64,
    slabs: u64,
    slab_used_mb: u64,
    placed_count: u64,
    placed_mb: u64,
    lto_swapped: u64,
    lto_link_ms: u64,
    include_shaders: bool,
    include_footer: bool,
    truncate_tail_bytes: usize,
}

impl Default for FixtureOpts {
    fn default() -> Self {
        Self {
            commit: "056e3331deadbeef",
            frame_us_base: 40_000,
            prep_us_base: 10_000,
            vram_mb: 11_107,
            rss_mb: 14_989,
            upload_grows: 7,
            slabs: 82,
            slab_used_mb: 3_730,
            placed_count: 8,
            placed_mb: 16,
            lto_swapped: 42,
            lto_link_ms: 1_250,
            include_shaders: true,
            include_footer: true,
            truncate_tail_bytes: 0,
        }
    }
}

fn build_fixture(path: &Path, opts: &FixtureOpts) {
    let mut raw = Vec::new();
    {
        let mut writer = CaptureWriter::new(&mut raw).expect("create writer");
        let mut interner = Interner::new();

        let site_draw = interner.intern("draw_barrier");
        let site_copy = interner.intern("copy_barrier");
        let sh_a = interner.intern("cs_8bbcbda6008eaa37");
        let sh_b = interner.intern("cs_17af15c4015cb4b6");
        let sh_c = interner.intern("ps_59b1ba494f18c894");
        let reason_sync = interner.intern("sync_stall");
        let reason_prep = interner.intern("prep_spike");

        writer
            .write(CaptureField::Header(RunHeader {
                git_commit: opts.commit.to_string(),
                gpu_name: "NVIDIA GeForce RTX 4090".to_string(),
                driver_version: "570.124".to_string(),
                vulkan_version: "1.4.303".to_string(),
                os: "linux".to_string(),
                arch: "x86_64".to_string(),
                card_budget_mb: 10240,
                placed_arenas: opts.placed_count > 0,
                card_times: opts.include_shaders,
                display_mode: "Headless 4K Ultra RTGI".to_string(),
                start_unix_ms: 1_796_860_800_000,
                env_flags: HashMap::from([("VSV_VK_STATS".to_string(), "1".to_string())]),
                build_profile: "release".to_string(),
                ..Default::default()
            }))
            .expect("write header");

        for entry in interner.take_new() {
            writer
                .write(CaptureField::String(entry))
                .expect("write string");
        }

        for i in 1u64..=24 {
            let phase = if i <= 4 {
                FramePhase::Menu
            } else {
                FramePhase::FramePhase3d
            };
            let spike = if i == 22 { 35_000 } else { 0 };
            let frame_us = opts.frame_us_base + (i % 5) * 500 + spike;
            let prep_us = opts.prep_us_base + (i % 4) * 200;
            let mut phase_us = [0u64; 14];
            for (p_idx, slot) in phase_us.iter_mut().enumerate() {
                *slot = 100 + (p_idx as u64 + 1) * 50;
            }
            let ts_ns = 1_000_000_000 + i * 40_000_000;
            writer
                .write(CaptureField::Frame(FrameSample {
                    frame_index: i,
                    timestamp_ns: ts_ns,
                    phase: phase as i32,
                    frame_us,
                    prep_us,
                    submit_us: 1_800,
                    sync_us: 2_500 + if i == 22 { 25_000 } else { 0 },
                    reap_us: 600,
                    present_wait_us: 1_200,
                    in_flight: 2,
                    exec_calls: 14,
                    desc_writes: 3_200,
                    draws: 1_450,
                    dispatches: 310,
                    prep_phases: Some(PrepPhaseBreakdown::from_array(phase_us)),
                    cpu_us: frame_us - 1_000,
                    card_us: frame_us - 2_000,
                }))
                .expect("write frame");
        }

        for snap_idx in 0u64..4 {
            let ts_ns = 1_000_000_000 + (snap_idx + 1) * 240_000_000;
            writer
                .write(CaptureField::Memory(MemorySnapshot {
                    timestamp_ns: ts_ns,
                    rss_mb: opts.rss_mb - (3 - snap_idx) * 20,
                    pss_mb: opts.rss_mb - 400,
                    anon_mb: 8_200 + snap_idx * 10,
                    anon_huge_mb: 480 + snap_idx * 2,
                    title_va_mb: 18_500,
                    vram_mb: opts.vram_mb - (3 - snap_idx) * 15,
                    vram_budget_mb: 10_240,
                    vkmem: Some(VkMemPools {
                        streamed_mb: 2_400,
                        textures_mb: 3_100,
                        copies_mb: 128,
                        fed_heap_mb: 512,
                        ray_tracing_mb: 1_024,
                        bind_mb: 64,
                        upload_mb: 256,
                        read_back_mb: 32,
                        alias_pool_mb: 768,
                        other_mb: 16,
                    }),
                    slabs: opts.slabs,
                    slab_used_mb: opts.slab_used_mb,
                    slab_spare_mb: 256,
                    placed: Some(PlacedArenaStats {
                        count: opts.placed_count,
                        mb: opts.placed_mb,
                        made: opts.placed_count + 2,
                        placed: opts.placed_count,
                        taken_out: 2,
                        alive_count: opts.placed_count,
                        alive_mb: opts.placed_mb,
                        closes_nothing_sent: 1,
                    }),
                    non_local_mb: 512,
                    slab_spare_count: 2,
                }))
                .expect("write memory");

            writer
                .write(CaptureField::Subsystem(SubsystemSnapshot {
                    timestamp_ns: ts_ns,
                    vk_set0_upload: Some(Set0UploadStats {
                        holds: 120 + snap_idx * 10,
                        wait_ns_sum: 450_000,
                        wait_ns_max: 85_000,
                        held_ns_sum: 900_000,
                        held_ns_max: 140_000,
                        staged_batches: 48,
                        staged_bytes: 16_777_216,
                        upload_grows: opts.upload_grows,
                    }),
                    lto: Some(LtoStats {
                        queued: 60,
                        swapped: opts.lto_swapped,
                        failed: 1,
                        dropped_full: 0,
                        link_ms: opts.lto_link_ms,
                    }),
                    barrier_sites: vec![
                        BarrierSiteCount {
                            site_name_id: site_draw,
                            calls: 950,
                            ended_pass: 120,
                            back_to_back: 12,
                            img: 400,
                            buf: 500,
                            mem: 50,
                            lay: 220,
                        },
                        BarrierSiteCount {
                            site_name_id: site_copy,
                            calls: 310,
                            ended_pass: 40,
                            back_to_back: 3,
                            img: 200,
                            buf: 110,
                            mem: 0,
                            lay: 100,
                        },
                    ],
                    transfers: Some(TransferStats {
                        small_sends_count: 4_000,
                        small_sends_bytes: 32_000_000,
                        readbacks_count: 15,
                        readbacks_bytes: 512_000,
                    }),
                }))
                .expect("write subsystem");
        }

        if opts.include_shaders {
            writer
                .write(CaptureField::ShaderTiming(ShaderTimingBlock {
                    timestamp_ns: 1_000_000_000 + 10 * 40_000_000,
                    window_id: 1,
                    frame_start: 5,
                    frame_end: 14,
                    entries: vec![
                        ShaderTimingEntry {
                            shader_name_id: sh_a,
                            queue_kind: QueueKind::Compute as i32,
                            gpu_us_total: 16_500,
                            invocations: 200,
                            longest_us: 950,
                            overlapped: 0,
                        },
                        ShaderTimingEntry {
                            shader_name_id: sh_b,
                            queue_kind: QueueKind::Compute as i32,
                            gpu_us_total: 11_000,
                            invocations: 150,
                            longest_us: 720,
                            overlapped: 0,
                        },
                    ],
                }))
                .expect("write shader block 1");

            writer
                .write(CaptureField::ShaderTiming(ShaderTimingBlock {
                    timestamp_ns: 1_000_000_000 + 20 * 40_000_000,
                    window_id: 2,
                    frame_start: 15,
                    frame_end: 24,
                    entries: vec![
                        ShaderTimingEntry {
                            shader_name_id: sh_a,
                            queue_kind: QueueKind::Compute as i32,
                            gpu_us_total: 18_000,
                            invocations: 210,
                            longest_us: 1_100,
                            overlapped: 0,
                        },
                        ShaderTimingEntry {
                            shader_name_id: sh_c,
                            queue_kind: QueueKind::Direct as i32,
                            gpu_us_total: 9_500,
                            invocations: 90,
                            longest_us: 640,
                            overlapped: 0,
                        },
                    ],
                }))
                .expect("write shader block 2");
        }

        writer
            .write(CaptureField::SlowFrame(SlowFrameRecord {
                frame_index: 22,
                timestamp_ns: 1_000_000_000 + 22 * 40_000_000,
                phase: FramePhase::FramePhase3d as i32,
                frame_us: opts.frame_us_base + 36_000,
                threshold_us: 50_000,
                sample: None,
                trigger_sync_us: 27_500,
                trigger_present_wait_us: 1_200,
                trigger_prep_us: opts.prep_us_base,
                trigger_desc_writes: 3_200,
                trigger_reason_id: reason_sync,
            }))
            .expect("write slow frame 1");

        writer
            .write(CaptureField::SlowFrame(SlowFrameRecord {
                frame_index: 12,
                timestamp_ns: 1_000_000_000 + 12 * 40_000_000,
                phase: FramePhase::FramePhase3d as i32,
                frame_us: opts.frame_us_base + 14_000,
                threshold_us: 50_000,
                sample: None,
                trigger_sync_us: 2_500,
                trigger_present_wait_us: 1_200,
                trigger_prep_us: opts.prep_us_base + 8_000,
                trigger_desc_writes: 4_100,
                trigger_reason_id: reason_prep,
            }))
            .expect("write slow frame 2");

        if opts.include_footer {
            writer
                .write(CaptureField::Footer(RunFooter {
                    end_unix_ms: 1_796_860_810_000,
                    total_frames: 24,
                    dropped_messages: 3,
                    stop_reason: "normal".to_string(),
                    ..Default::default()
                }))
                .expect("write footer");
            writer.finish().expect("finish gzip");
        } else {
            writer.flush().expect("flush gzip");
        }
    }

    if opts.truncate_tail_bytes > 0 && raw.len() > opts.truncate_tail_bytes {
        raw.truncate(raw.len() - opts.truncate_tail_bytes);
    }
    fs::write(path, raw).expect("write fixture file");
}

#[test]
fn summary_text_json_and_window() {
    let path = temp_file("summary", "veprof");
    build_fixture(&path, &FixtureOpts::default());

    let mut text_out = Vec::new();
    run_from_args_to_writer(["veprof", "summary", path.to_str().unwrap()], &mut text_out)
        .expect("summary text");
    let text = String::from_utf8(text_out).unwrap();
    assert!(text.contains("NVIDIA GeForce RTX 4090"));
    assert!(text.contains("Whole-3D (20 frames"));
    assert!(text.contains("Steady-Tail (last 25%) (5 frames"));
    assert!(text.contains("draw_barrier"));
    assert!(text.contains("sync_stall"));
    for phase in PREP_PHASE_NAMES {
        assert!(text.contains(phase), "missing prep phase {phase}");
    }

    let mut json_out = Vec::new();
    run_from_args_to_writer(
        [
            "veprof",
            "summary",
            path.to_str().unwrap(),
            "--window",
            "10..20",
            "--json",
        ],
        &mut json_out,
    )
    .expect("summary json");
    let parsed: Value = serde_json::from_slice(&json_out).expect("valid summary json");
    assert_eq!(parsed["whole_3d"]["frame_count"], 20);
    assert_eq!(parsed["steady_tail"]["frame_count"], 11);
    assert_eq!(parsed["steady_tail"]["prep_phases"].as_array().unwrap().len(), 14);
    assert_eq!(parsed["header"]["finished"], true);
    assert_eq!(parsed["header"]["dropped_messages"], 3);

    let cap = read_capture_file(&path).unwrap();
    let tail_win: FrameWindow = "tail:6".parse().unwrap();
    let tail_rep = summarize(&cap, Some(&tail_win));
    assert_eq!(tail_rep.steady_tail.frame_count, 6);
    assert_eq!(tail_rep.steady_tail.frame_start, 19);
    assert_eq!(tail_rep.steady_tail.frame_end, 24);

    assert!("20..10".parse::<FrameWindow>().is_err());
    assert!("tail:0".parse::<FrameWindow>().is_err());
    assert!("bogus".parse::<FrameWindow>().is_err());

    let _ = fs::remove_file(&path);
}

#[test]
fn query_formats_metrics_and_errors() {
    let path = temp_file("query", "veprof");
    build_fixture(&path, &FixtureOpts::default());

    let mut tbl = Vec::new();
    run_from_args_to_writer(
        [
            "veprof",
            "query",
            path.to_str().unwrap(),
            "--metric",
            "frame_ms,prep.open_uses,vram_mb,vkmem.Streamed,placed.count,set0.upload_grows,lto.link_ms",
            "--metric",
            "transfers.small_sends_bytes",
        ],
        &mut tbl,
    )
    .expect("query table");
    let tbl_str = String::from_utf8(tbl).unwrap();
    assert!(tbl_str.contains("frame_ms"));
    assert!(tbl_str.contains("prep.open_uses"));
    assert!(tbl_str.contains("vkmem.Streamed"));
    assert!(tbl_str.contains("transfers.small_sends_bytes"));

    let mut csv_out = Vec::new();
    run_from_args_to_writer(
        [
            "veprof",
            "query",
            path.to_str().unwrap(),
            "--metric",
            "frame_ms,fps",
            "--window",
            "5..=14",
            "--format",
            "csv",
        ],
        &mut csv_out,
    )
    .expect("query csv");
    let csv_str = String::from_utf8(csv_out).unwrap();
    let lines: Vec<&str> = csv_str.lines().collect();
    assert_eq!(lines[0], "metric,count,min,p50,p95,p99,max,mean,last");
    assert_eq!(lines.len(), 3);
    assert!(lines[1].starts_with("frame_ms,10,"));

    let mut json_out = Vec::new();
    run_from_args_to_writer(
        [
            "veprof",
            "query",
            path.to_str().unwrap(),
            "--metric",
            "rss_mb,set0.wait_max_us",
            "--format",
            "json",
        ],
        &mut json_out,
    )
    .expect("query json");
    let rows: Value = serde_json::from_slice(&json_out).expect("valid query json");
    assert_eq!(rows.as_array().unwrap().len(), 2);
    assert_eq!(rows[0]["metric"], "rss_mb");
    assert_eq!(rows[1]["metric"], "set0.wait_max_us");

    let cap = read_capture_file(&path).unwrap();
    let err = query_metrics(&cap, &["not_a_real_metric".to_string()], None).unwrap_err();
    assert!(err.to_string().contains("unknown metric"));

    let _ = fs::remove_file(&path);
}

#[test]
fn diff_table_and_markdown_ledger_row() {
    let base_path = temp_file("diff_base", "veprof");
    let cand_path = temp_file("diff_cand", "veprof");
    build_fixture(
        &base_path,
        &FixtureOpts {
            commit: "99898c700000",
            frame_us_base: 42_000,
            prep_us_base: 11_500,
            vram_mb: 11_298,
            rss_mb: 15_237,
            upload_grows: 78,
            ..FixtureOpts::default()
        },
    );
    build_fixture(&cand_path, &FixtureOpts::default());

    let mut tbl = Vec::new();
    run_from_args_to_writer(
        [
            "veprof",
            "diff",
            base_path.to_str().unwrap(),
            cand_path.to_str().unwrap(),
        ],
        &mut tbl,
    )
    .expect("diff table");
    let tbl_str = String::from_utf8(tbl).unwrap();
    assert!(tbl_str.contains("Whole-3D FPS"));
    assert!(tbl_str.contains("Steady-Tail FPS"));
    assert!(tbl_str.contains("Peak VRAM"));
    assert!(tbl_str.contains("set0.upload_grows"));

    let mut md = Vec::new();
    run_from_args_to_writer(
        [
            "veprof",
            "diff",
            base_path.to_str().unwrap(),
            cand_path.to_str().unwrap(),
            "--markdown",
            "--label",
            "Gate D `gdA`",
        ],
        &mut md,
    )
    .expect("diff markdown");
    let md_str = String::from_utf8(md).unwrap();
    assert!(md_str.contains("| Metric | Base | Candidate | Delta | % Change |"));
    assert!(md_str.contains("| Date | Gate / Run | Commit | Mode & Flags | FPS (Steady) |"));

    let base_cap = read_capture_file(&base_path).unwrap();
    let cand_cap = read_capture_file(&cand_path).unwrap();
    let rep = diff_captures(&base_cap, &cand_cap, None, Some("Gate D `gdA`"));
    let pipe_count = rep.ledger_row.chars().filter(|&c| c == '|').count();
    assert_eq!(pipe_count, 11, "ledger row must have exactly 10 columns: {}", rep.ledger_row);
    assert!(rep.ledger_row.contains("| **Gate D `gdA`** |"));
    assert!(rep.ledger_row.contains("| `056e3331` |"));
    assert!(rep.ledger_row.contains("`--card-budget=10240`"));
    assert!(rep.ledger_row.contains("`VSV_PLACED_ARENAS=1`"));
    assert!(rep.ledger_row.contains("`VSV_CARD_TIMES=1`"));
    assert!(rep.ledger_row.contains("`11,107 MiB`"));
    assert!(rep.ledger_row.contains("`14,989 MiB` RSS peak"));
    assert!(rep.ledger_row.contains("`78→7`"));

    let _ = fs::remove_file(&base_path);
    let _ = fs::remove_file(&cand_path);
}

#[test]
fn top_shaders_ranking_window_json_and_empty() {
    let path = temp_file("shaders", "veprof");
    build_fixture(&path, &FixtureOpts::default());

    let mut json_out = Vec::new();
    run_from_args_to_writer(
        [
            "veprof",
            "top-shaders",
            path.to_str().unwrap(),
            "--n",
            "2",
            "--json",
        ],
        &mut json_out,
    )
    .expect("top-shaders json");
    let parsed: Value = serde_json::from_slice(&json_out).expect("valid shaders json");
    let entries = parsed["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0]["shader"], "cs_8bbcbda6008eaa37");
    assert_eq!(entries[0]["gpu_us_total"], 34_500);
    assert_eq!(entries[0]["longest_us"], 1_100);
    // Menu frames just before frame 5 may have sent work into the first block, so only the second is exact.
    assert_eq!((&parsed["blocks_3d"], &parsed["frames_3d"]), (&1.into(), &10.into()));
    assert_eq!(entries[1]["shader"], "ps_59b1ba494f18c894");

    let cap = read_capture_file(&path).unwrap();
    let win: FrameWindow = "15..24".parse().unwrap();
    let windowed = top_shaders(&cap, 10, Some(&win));
    assert_eq!(windowed.blocks_matched, 1);
    assert_eq!(windowed.entries.len(), 2);
    assert_eq!(windowed.entries[0].shader, "cs_8bbcbda6008eaa37");
    assert_eq!(windowed.entries[1].shader, "ps_59b1ba494f18c894");

    let empty_path = temp_file("shaders_empty", "veprof");
    build_fixture(
        &empty_path,
        &FixtureOpts {
            include_shaders: false,
            ..FixtureOpts::default()
        },
    );
    let mut empty_out = Vec::new();
    run_from_args_to_writer(
        ["veprof", "top-shaders", empty_path.to_str().unwrap()],
        &mut empty_out,
    )
    .expect("empty top-shaders");
    assert!(String::from_utf8(empty_out).unwrap().contains("No shader timing blocks"));

    let _ = fs::remove_file(&path);
    let _ = fs::remove_file(&empty_path);
}

#[test]
fn export_perfetto_contains_expected_tracks_and_events() {
    let path = temp_file("perfetto_in", "veprof");
    let out_path = temp_file("perfetto_out", "json");
    build_fixture(&path, &FixtureOpts::default());

    let mut cli_out = Vec::new();
    run_from_args_to_writer(
        [
            "veprof",
            "export",
            path.to_str().unwrap(),
            "--format",
            "perfetto",
            "--out",
            out_path.to_str().unwrap(),
        ],
        &mut cli_out,
    )
    .expect("export perfetto");

    let bytes = fs::read(&out_path).expect("read exported trace");
    let parsed: Value = serde_json::from_slice(&bytes).expect("valid trace json");
    assert_eq!(parsed["displayTimeUnit"], "ms");
    let events = parsed["traceEvents"].as_array().expect("traceEvents array");

    let has_meta = |name: &str, label: &str| {
        events.iter().any(|e| {
            e["ph"] == "M" && e["name"] == name && e["args"]["name"] == label
        })
    };
    assert!(has_meta("process_name", "Vesuvite"));
    assert!(has_meta("thread_name", "Frame"));
    assert!(has_meta("thread_name", "Prep Phases"));
    assert!(has_meta("thread_name", "GPU Shaders"));
    assert!(has_meta("thread_name", "Memory"));
    assert!(has_meta("thread_name", "Subsystems"));

    assert!(events.iter().any(|e| e["ph"] == "X" && e["name"] == "Frame #5"));
    assert!(events.iter().any(|e| e["ph"] == "X" && e["cat"] == "frame.stage" && e["name"] == "prep"));
    for phase in PREP_PHASE_NAMES {
        assert!(
            events.iter().any(|e| e["ph"] == "X" && e["cat"] == "prep" && e["name"] == phase),
            "missing perfetto prep phase span {phase}"
        );
    }
    assert!(events.iter().any(|e| e["ph"] == "X" && e["cat"] == "gpu.shader" && e["name"] == "cs_8bbcbda6008eaa37"));
    assert!(events.iter().any(|e| e["ph"] == "C" && e["name"] == "Memory" && e["args"]["vram_mb"].is_u64()));
    assert!(events.iter().any(|e| e["ph"] == "C" && e["name"] == "Subsystems" && e["args"]["upload_grows"].is_u64()));
    assert!(events.iter().any(|e| e["ph"] == "i" && e["cat"] == "slow_frame" && e["args"]["trigger_reason"] == "sync_stall"));

    let cap = read_capture_file(&path).unwrap();
    let win: FrameWindow = "20..24".parse().unwrap();
    let windowed_bytes = export_perfetto(&cap, Some(&win)).expect("windowed export");
    let windowed_val: Value = serde_json::from_slice(&windowed_bytes).unwrap();
    let w_events = windowed_val["traceEvents"].as_array().unwrap();
    assert!(!w_events.iter().any(|e| e["name"] == "Frame #5"));
    assert!(w_events.iter().any(|e| e["name"] == "Frame #20"));

    let mut frame_spans: Vec<(u64, u64)> = events
        .iter()
        .filter(|e| e["ph"] == "X" && e["cat"] == "frame")
        .map(|e| (e["ts"].as_u64().unwrap(), e["dur"].as_u64().unwrap()))
        .collect();
    assert!(frame_spans.len() >= 2);
    for pair in frame_spans.windows(2) {
        assert!(
            pair[1].0 >= pair[0].0 + pair[0].1,
            "overlapping frame slices: {:?} vs {:?}",
            pair[0],
            pair[1]
        );
    }
    frame_spans.clear();

    let _ = fs::remove_file(&path);
    let _ = fs::remove_file(&out_path);
}

#[test]
fn windowed_summary_subtracts_baseline_subsystem_counters_and_diff_uses_mb_per_frame() {
    let path = temp_file("window_delta", "veprof");
    build_fixture(&path, &FixtureOpts::default());
    let cap = read_capture_file(&path).unwrap();

    let full = summarize(&cap, None);
    let win: FrameWindow = "15..24".parse().unwrap();
    let windowed = summarize(&cap, Some(&win));

    assert!(
        windowed.subsystems.vk_set0_upload.holds < full.subsystems.vk_set0_upload.holds,
        "windowed holds {} should be strictly less than cumulative {}",
        windowed.subsystems.vk_set0_upload.holds,
        full.subsystems.vk_set0_upload.holds
    );
    assert!(
        windowed.subsystems.transfers.small_sends_bytes < full.subsystems.transfers.small_sends_bytes
    );

    let diff = diff_captures(&cap, &cap, Some(&win), Some("self"));
    assert!(
        diff.rows
            .iter()
            .any(|r| r.metric == "small_sends" && r.unit == "MB/frame")
    );
    assert!(
        diff.rows
            .iter()
            .any(|r| r.metric == "readbacks" && r.unit == "MB/frame")
    );

    let _ = fs::remove_file(&path);
}

#[test]
fn truncated_capture_handled_cleanly_by_summary_and_query() {
    let path = temp_file("truncated", "veprof");
    build_fixture(
        &path,
        &FixtureOpts {
            include_footer: false,
            truncate_tail_bytes: 24,
            ..FixtureOpts::default()
        },
    );

    let cap = read_capture_file(&path).expect("salvage truncated capture");
    assert!(cap.truncated);
    assert!(!cap.finished);
    assert!(!cap.capture.frames.is_empty());

    let rep = summarize(&cap, None);
    assert!(rep.header.truncated);
    assert!(!rep.header.finished);
    assert!(rep.whole_3d.frame_count > 0);

    let rows = query_metrics(&cap, &["frame_ms".to_string(), "vram_mb".to_string()], None)
        .expect("query truncated capture");
    assert_eq!(rows.len(), 2);
    assert!(rows[0].count > 0);

    let _ = fs::remove_file(&path);
}

#[test]
fn stats_helpers_and_window_bounds() {
    use vesuvite_perf::stats::{DistStats, fmt_u64_commas, unix_ms_to_ymd};

    assert_eq!(unix_ms_to_ymd(0), "—");
    assert_eq!(unix_ms_to_ymd(1_796_860_800_000), "2026-12-10");
    assert_eq!(unix_ms_to_ymd(1_709_164_800_000), "2024-02-29");
    assert_eq!(fmt_u64_commas(11_107), "11,107");
    assert_eq!(fmt_u64_commas(999), "999");

    let st = DistStats::from_samples(&[10.0, 20.0, 30.0, 40.0, 50.0]);
    assert_eq!(st.count, 5);
    assert_eq!(st.min, 10.0);
    assert_eq!(st.p50, 30.0);
    assert_eq!(st.max, 50.0);
    assert_eq!(st.mean, 30.0);
    assert_eq!(st.last, 50.0);

    assert_eq!(
        "10..".parse::<FrameWindow>().unwrap(),
        FrameWindow::Range {
            start: Some(10),
            end: None
        }
    );
    assert_eq!(
        "..20".parse::<FrameWindow>().unwrap(),
        FrameWindow::Range {
            start: None,
            end: Some(20)
        }
    );
    assert_eq!(
        "..=20".parse::<FrameWindow>().unwrap(),
        FrameWindow::Range {
            start: None,
            end: Some(20)
        }
    );
}

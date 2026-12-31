mod common;

use common::{CpuRow, Fixture, TempCapture, assert_near, cpu};
use serde_json::Value;
use vesuvite_perf_format::v1::{FramePhase, RunHeader};

/// Loading for the first second (100 frames), then 20 3D frames of 100 ms.
fn profiled_run() -> Fixture {
    Fixture::new(RunHeader {
        cpu_profile: true,
        cpu_profile_hz: 1_000,
        ..RunHeader::default()
    })
    .frames(100, FramePhase::Menu, 10)
    .frames(20, FramePhase::FramePhase3d, 100)
}

fn profiled() -> TempCapture {
    profiled_run()
        .cpu(0, 900, &[cpu("main", 1, "load_assets", 800)])
        .cpu(
            900,
            1500,
            &[cpu("main", 1, "load_assets", 90), cpu("main", 1, "prep", 30)],
        )
        .cpu(
            1500,
            2250,
            &[
                cpu("main", 1, "prep", 60),
                cpu("worker", 2, "decode", 40),
                cpu("worker", 3, "decode", 30),
                cpu("worker", 3, "prep", 5),
            ],
        )
        .cpu(
            2250,
            3000,
            &[
                cpu("main", 1, "prep", 90),
                cpu("worker", 2, "decode", 20),
                CpuRow {
                    offset: 0xbeef,
                    ..cpu("worker", 2, "", 10)
                },
            ],
        )
        .write()
}

fn column<'a>(rows: &'a Value, key: &str) -> Vec<&'a str> {
    let rows = rows.as_array().expect("rows");
    rows.iter().map(|e| e[key].as_str().unwrap()).collect()
}

#[test]
fn ranks_by_the_3d_window_by_default() {
    let cap = profiled();
    let r = cap.json("top-cpu", &[]);
    assert_eq!(r["ranked_by"], "3d");
    assert_eq!(r["hz"], 1_000);
    assert_eq!((&r["blocks_recorded"], &r["blocks_matched"]), (&4.into(), &4.into()));
    assert_eq!(r["total_frames"], 120);
    assert_eq!((&r["blocks_3d"], &r["frames_3d"]), (&2.into(), &15.into()));
    assert_eq!((&r["total_samples"], &r["samples_3d"]), (&1175.into(), &255.into()));
    assert_eq!(r["lost_samples"], 12);
    assert_eq!(r["threads_unavailable"], 2);
    assert_eq!(r["unique_functions"], 4);
    assert_eq!(r["approx"], false);
    assert_eq!(r["threads"], Value::Array(vec![]));
    assert_near(&r["cpu_ms_per_3d_frame"], 17.0);

    assert_eq!(column(&r["entries"], "symbol"), ["prep", "decode", "", "load_assets"]);
    let prep = &r["entries"][0];
    assert_eq!(prep["module"], "vesuvite");
    assert_eq!(prep["main_thread"], "main");
    assert_eq!(prep["other_threads"], 1);
    assert_eq!(prep["samples"], 185);
    assert_near(&prep["cpu_ms_total"], 185.0);
    assert_near(&prep["cpu_ms_3d_total"], 155.0);
    assert_near(&prep["ms_per_3d_frame"], 155.0 / 15.0);
    assert_near(&prep["pct_samples"], 15_500.0 / 255.0);
    assert_eq!(r["entries"][2]["function_offset"], 0xbeef);

    let text = cap.run("top-cpu", &["--n", "3"]);
    assert!(text.contains(
        "Rate: 1000 Hz   Blocks: 4   Samples: 1175   Frames: 120   Lost samples: 12   Threads unavailable: 2"
    ));
    assert!(text.contains("Ranked by: samples in the 3D window"));
    assert!(text.contains("blocked or waiting does not appear"));
    assert!(text.contains("main +1"));
    assert!(text.contains("+0xbeef"), "a missing symbol shows its offset");
    assert!(!text.contains("load_assets"), "--n cuts the list");
}

#[test]
fn by_thread_merges_tids_that_share_a_name() {
    let cap = profiled();
    let r = cap.json("top-cpu", &["--by-thread", "--n", "1"]);
    assert_eq!(column(&r["threads"], "thread"), ["main", "worker"]);
    let worker = &r["threads"][1];
    assert_eq!(worker["tids"], 2);
    assert_eq!(worker["samples"], 105);
    assert_near(&worker["ms_per_3d_frame"], 7.0);
    assert_eq!(column(&worker["functions"], "symbol"), ["decode"]);
    assert_eq!(worker["functions"][0]["samples"], 90);

    let text = cap.run("top-cpu", &["--by-thread"]);
    assert!(text.contains("#1 main (1 tid): 3D 10.000 ms/frame"));
    assert!(text.contains("#2 worker (2 tids): 3D 7.000 ms/frame, total 105.00 ms"));
}

#[test]
fn a_window_selects_the_blocks_it_overlaps() {
    let cap = profiled();
    let loading = cap.json("top-cpu", &["--window", "1..80"]);
    assert_eq!((&loading["blocks_matched"], &loading["total_frames"]), (&1.into(), &90.into()));
    assert_eq!(loading["ranked_by"], "all");
    assert_eq!(loading["frames_3d"], 0);
    assert_eq!(column(&loading["entries"], "symbol"), ["load_assets"]);

    // Frame 106 runs from 1.5 s to 1.6 s, so only the third block overlaps it.
    let one = cap.json("top-cpu", &["--window", "106..106"]);
    assert_eq!(one["blocks_matched"], 1);
    assert_eq!(one["total_samples"], 135);

    let whole = cap.json("top-cpu", &["--window", "1..120"]);
    assert_eq!(whole["entries"][0]["symbol"], "load_assets");
    let text = cap.run("top-cpu", &["--window", "1..80"]);
    assert!(text.contains("Ranked by: samples of all matched blocks"));
    assert!(text.contains("Window 1..80: every block that overlaps it is counted whole."));
    assert!(text.contains("n/a (no 3D frames in the sampled blocks)"));

    let outside = cap.run("top-cpu", &["--window", "500..600"]);
    assert!(outside.contains("No CPU samples in this --window"));
}

/// Frames 98..=103 have no sample, so 0.97 s to 1.3 s is unknown.
#[test]
fn a_block_in_a_sample_gap_is_not_exact_3d() {
    let gap = || profiled_run().drop_samples(98, 103);
    let late = || cpu("main", 1, "prep", 160);
    let r = gap()
        .cpu(1100, 1400, &[cpu("main", 1, "load_assets", 280)])
        .cpu(1400, 3000, &[late()])
        .write()
        .json("top-cpu", &[]);
    assert_eq!((&r["blocks_3d"], &r["frames_3d"]), (&1.into(), &16.into()));
    assert_eq!(r["approx"], false);
    assert_eq!(r["entries"][0]["symbol"], "prep");
    assert_near(&r["entries"][0]["ms_per_3d_frame"], 10.0);

    let only = gap().cpu(1100, 3000, &[late()]).write();
    assert_eq!(only.json("top-cpu", &[])["approx"], true);
}

#[test]
fn only_mixed_blocks_are_marked_approx() {
    let cap = profiled_run()
        .cpu(500, 2000, &[cpu("main", 1, "prep", 100)])
        .write();
    let r = cap.json("top-cpu", &[]);
    assert_eq!((&r["approx"], &r["frames_3d"]), (&true.into(), &10.into()));
    assert_near(&r["entries"][0]["ms_per_3d_frame"], 10.0);
    let text = cap.run("top-cpu", &[]);
    assert!(text.contains("~10.000") && text.contains("[approx]"));
    assert!(text.contains("approx: no CPU block is proven 3D only"));
}

#[test]
fn summary_gets_a_short_hotspot_section() {
    let cap = profiled();
    let text = cap.run("summary", &[]);
    assert!(text.contains("--- Top CPU Hotspots ---"));
    assert!(text.contains("1. main (1 tid): 3D 10.000 ms/frame"));
    assert!(text.contains("Top Functions:"));

    let threads = ["t1", "t2", "t3", "t4", "t5"];
    let symbols = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"];
    let rows: Vec<CpuRow> = symbols
        .iter()
        .enumerate()
        .map(|(i, s)| cpu(threads[i % 5], i as u32 % 5, s, 100 - i as u64))
        .collect();
    let many = profiled_run().cpu(1500, 3000, &rows).write();
    let json = &many.json("summary", &[])["cpu"];
    assert_eq!(json["entries"].as_array().unwrap().len(), 10);
    assert_eq!(column(&json["threads"], "thread"), ["t1", "t2", "t3"]);
}

#[test]
fn captures_without_samples_say_how_to_record_them() {
    let never = Fixture::new(RunHeader::default()).write();
    let text = never.run("top-cpu", &[]);
    assert!(text.contains("No CPU samples in this capture"));
    assert!(text.contains("vesuvite run --veprof <PATH> --cpu-profile"));
    assert!(!never.run("summary", &[]).contains("Hotspots"));
    assert!(never.json("summary", &[])["cpu"].is_null());
    let json = never.json("top-cpu", &["--by-thread"]);
    assert_eq!((&json["profiler_enabled"], &json["total_samples"]), (&false.into(), &0.into()));

    let refused = profiled_run().cpu(0, 900, &[]).write();
    let text = refused.run("top-cpu", &["--by-thread"]);
    assert!(text.contains("the CPU profiler was on but recorded none"));
    assert!(text.contains("Lost samples: 3   Threads unavailable: 2"));
}

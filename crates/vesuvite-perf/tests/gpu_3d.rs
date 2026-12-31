mod common;

use common::{Fixture, TempCapture, assert_near};
use vesuvite_perf_format::v1::{FramePhase, RunHeader};

/// 1,700 loading frames, then 120 3D frames where `cs_heavy` costs 2 ms each.
fn diluted() -> TempCapture {
    timed_run()
        .gpu(1, 1000, &[("cs_loading", 2_000_000)])
        .gpu(1000, 1690, &[("cs_loading", 1_000_000)])
        .gpu(1690, 1720, &[("cs_loading", 500_000), ("cs_heavy", 40_000)])
        .gpu(1720, 1770, &[("cs_heavy", 100_000), ("cs_light", 5_050)])
        .gpu(1770, 1820, &[("cs_heavy", 102_000), ("cs_light", 5_050)])
        .write()
}

fn timed_run() -> Fixture {
    Fixture::new(RunHeader {
        card_times: true,
        ..RunHeader::default()
    })
    .frames(1700, FramePhase::Menu, 10)
    .frames(120, FramePhase::FramePhase3d, 100)
}

#[test]
fn loading_frames_do_not_dilute_the_3d_cost() {
    let cap = diluted();
    let r = cap.json("top-shaders", &[]);
    assert_eq!(r["ranked_by"], "3d");
    assert_eq!(r["blocks_3d"], 2);
    assert_eq!(r["frames_3d"], 101, "frame 1770 is in two blocks but counts once");
    assert_eq!(r["approx"], false);
    assert_near(&r["gpu_ms_3d_total"], 212.1);
    assert_near(&r["gpu_ms_per_3d_frame"], 2.1);

    let heavy = &r["entries"][0];
    assert_eq!(heavy["shader"], "cs_heavy");
    assert_near(&heavy["gpu_ms_3d_total"], 202.0);
    assert_near(&heavy["ms_per_3d_frame"], 2.0);
    assert_eq!(r["entries"][1]["shader"], "cs_light");
    assert_eq!(r["entries"][2]["shader"], "cs_loading");
    assert_near(&r["entries"][2]["ms_per_3d_frame"], 0.0);

    // These fields keep their whole-capture meaning for the launcher.
    assert_eq!(r["blocks_matched"], 5);
    assert_eq!(r["total_frames"], 1824);
    assert_eq!(heavy["gpu_us_total"], 242_000);
    assert_near(&heavy["avg_gpu_ms_per_frame"], 242.0 / 1824.0);

    let text = cap.run("top-shaders", &[]);
    assert!(text.contains("3D GPU: 2.100 ms/frame over 101 frames (2 of 5 blocks"));
    assert!(text.contains("Ranked by: 3D ms/frame"));
    assert!(text.contains("3D ms/frame") && text.contains("GPU Total"));
    assert!(!text.contains("approx"));
}

/// A loading dispatch reaped after the block rollover is in a block whose own frames are all 3D.
#[test]
fn leaked_loading_work_does_not_rank_as_exact_3d() {
    let leaked = |in_flight| {
        timed_run()
            .in_flight(1705, in_flight)
            .gpu(1, 1703, &[("cs_loading", 9_000_000)])
            .gpu(1703, 1710, &[("cs_loading", 800_000), ("cs_heavy", 16_000)])
            .gpu(1710, 1760, &[("cs_heavy", 102_000)])
    };
    let r = leaked(1).write().json("top-shaders", &[]);
    assert_eq!((&r["blocks_3d"], &r["frames_3d"]), (&1.into(), &51.into()));
    assert_eq!(r["approx"], false);
    assert_eq!(r["entries"][0]["shader"], "cs_heavy");
    assert_near(&r["entries"][0]["ms_per_3d_frame"], 2.0);
    assert_near(&r["entries"][1]["gpu_ms_3d_total"], 0.0);

    // Ten batches in flight reach back from frame 1710 to loading, so nothing is exact.
    let deep = leaked(0).in_flight(1708, 10).write();
    let r = deep.json("top-shaders", &[]);
    assert_eq!((&r["approx"], &r["blocks_3d"]), (&true.into(), &3.into()));
    let text = deep.run("top-shaders", &[]);
    assert!(text.contains("loading work may be counted"));
}

#[test]
fn text_says_what_the_times_cover() {
    let cap = diluted();
    for command in ["top-shaders", "summary"] {
        let text = cap.run(command, &[]);
        assert!(text.contains("summed over all queues, so they can exceed wall time"));
        assert!(text.contains("counts in the frame its GPU result came back"));
        assert!(!text.contains("counted whole"));
        let text = cap.run(command, &["--window", "1771..1820"]);
        assert!(text.contains("Window 1771..1820: every block that overlaps it is counted whole."));
    }
}

#[test]
fn a_window_ranks_by_its_own_total_and_filters_blocks() {
    let cap = diluted();
    let all = cap.json("top-shaders", &["--window", "1..1820"]);
    assert_eq!(all["ranked_by"], "all");
    assert_eq!(all["entries"][0]["shader"], "cs_loading");
    assert_eq!(all["frames_3d"], 101);

    let late = cap.json("top-shaders", &["--window", "1771..1820"]);
    assert_eq!(late["blocks_matched"], 1);
    assert_eq!(late["frames_3d"], 51);
    assert_near(&late["entries"][0]["ms_per_3d_frame"], 2.0);

    let loading = cap.json("top-shaders", &["--window", "1..900"]);
    assert_eq!(loading["frames_3d"], 0);
    assert_eq!(loading["ranked_by"], "all");
}

#[test]
fn mixed_blocks_alone_are_marked_approx() {
    let cap = timed_run()
        .gpu(1, 1690, &[("cs_loading", 9_000_000)])
        .gpu(1691, 1720, &[("cs_heavy", 40_000)])
        .write();
    let r = cap.json("top-shaders", &[]);
    assert_eq!(r["approx"], true);
    assert_eq!((&r["blocks_3d"], &r["frames_3d"]), (&1.into(), &20.into()));
    assert_near(&r["entries"][0]["ms_per_3d_frame"], 2.0);

    for command in ["top-shaders", "summary"] {
        let text = cap.run(command, &[]);
        assert!(text.contains("~2.000 ms/frame over 20 frames"), "{text}");
        assert!(text.contains("[approx]") && text.contains("approx: no timed block is proven 3D only"));
    }
}

#[test]
fn without_3d_frames_the_total_ranks_and_the_3d_cells_say_so() {
    let cap = Fixture::new(RunHeader::default())
        .frames(100, FramePhase::Menu, 10)
        .gpu(1, 100, &[("cs_small", 10), ("cs_loading", 900)])
        .write();
    let r = cap.json("top-shaders", &[]);
    assert_eq!(r["ranked_by"], "all");
    assert_eq!(r["frames_3d"], 0);
    assert_eq!(r["entries"][0]["shader"], "cs_loading");
    let text = cap.run("top-shaders", &[]);
    assert!(text.contains("3D GPU: n/a (no 3D frames in the timed blocks)"));
    assert!(cap.run("summary", &[]).contains("GPU total, no 3D frames timed"));
}

#[test]
fn summary_shows_the_gpu_section_only_with_timings() {
    let cap = diluted();
    let text = cap.run("summary", &[]);
    assert!(text.contains("GPU 3D:       2.100 ms/frame over 101 frames"));
    assert!(text.contains("GPU total:    3752.10 ms"));
    assert!(text.contains("1. cs_heavy [compute]  3D 2.000 ms/frame  total 242.00 ms"));
    let json = cap.json("summary", &["--window", "1..1820"]);
    assert_eq!(json["gpu"]["entries"][0]["shader"], "cs_heavy");
    assert_eq!(json["gpu"]["ranked_by"], "3d");

    let without = timed_run().write();
    assert!(!without.run("summary", &[]).contains("GPU Shaders"));
    assert!(without.json("summary", &[])["gpu"].is_null());
    assert!(
        without
            .run("top-shaders", &[])
            .contains("No shader timing blocks")
    );
}

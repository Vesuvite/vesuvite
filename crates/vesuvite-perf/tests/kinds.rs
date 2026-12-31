//! The card's time by kind of work, ahead of the ranked rows.

mod common;

use common::{Fixture, TempCapture, assert_near};
use vesuvite_perf_format::v1::{FramePhase, RunHeader};

const A: &str = "compute 00000000000000aa";

fn capture(rows: &[(&str, u64)]) -> TempCapture {
    let header = RunHeader { card_times: true, ..RunHeader::default() };
    Fixture::new(header).frames(100, FramePhase::FramePhase3d, 20).gpu(1, 50, rows).gpu(51, 100, rows).write()
}

fn split() -> TempCapture {
    capture(&[
        ("list start, before a draw or dispatch", 1_000),
        (A, 100_000),
        ("draws: vertex 1 + pixel 2", 50_000),
        ("barrier: memory, after compute 00000000000000aa", 25_000),
        ("barrier: layout 2560x1440 D32_SFLOAT, all commands, after draws: vertex 1 + pixel 2", 50_000),
        ("clear: depth 2560x1440 D32_SFLOAT, after compute 00000000000000aa", 10_000),
        ("layer: indirect clamp, after compute 00000000000000aa", 5_000),
    ])
}

#[test]
fn each_kind_of_work_has_its_total_per_3d_frame() {
    let r = split().json("top-shaders", &["--n", "1"]);
    let kinds = &r["kinds"];
    let of = |kind: &str| kinds["entries"].as_array().unwrap().iter().find(|e| e["kind"] == kind).cloned().unwrap_or_else(|| panic!("no {kind}"));
    for (kind, ms) in [("shader compute", 2.0), ("draws", 1.0), ("barriers", 1.5), ("clears", 0.2), ("layer", 0.1), ("list heads", 0.02)] {
        assert_near(&of(kind)["ms_per_3d_frame"], ms);
    }
    assert_eq!(kinds["entries"].as_array().unwrap().len(), 6, "a kind with no row is left out");
    assert_eq!(kinds["split"], true);
    assert_near(&kinds["barriers_per_frame"], 0.04);
    assert_near(&kinds["barriers_all_commands_per_frame"], 0.02);
    assert_near(&kinds["barriers_layout_per_frame"], 0.02);
    assert_eq!(r["entries"].as_array().unwrap().len(), 1, "the kinds cover all rows and not only those listed");
}

#[test]
fn both_reports_print_the_kinds_ahead_of_the_rows() {
    let cap = split();
    for command in ["top-shaders", "summary"] {
        let text = cap.run(command, &[]);
        let at = |what: &str| text.find(what).unwrap_or_else(|| panic!("{command}: no {what:?} in\n{text}"));
        assert!(at("By kind of work:") < at(A), "{text}");
        assert!(at("barriers") < at("Barrier commands per frame"), "{text}");
    }
}

#[test]
fn a_capture_from_before_the_split_reads_and_says_what_its_rows_hold() {
    let cap = capture(&[(A, 100_000), ("layer: DLSS upscaling", 5_000)]);
    let r = cap.json("top-shaders", &[]);
    assert_eq!(r["kinds"]["split"], false);
    assert_eq!(r["entries"][0]["overlapped"], 0);
    assert_near(&r["entries"][0]["ms_per_3d_frame"], 2.0);
    let text = cap.run("top-shaders", &[]);
    assert!(text.contains("shader rows also hold what was recorded behind them"), "{text}");
    assert!(!text.contains("Barrier commands per frame"), "{text}");
}

//! `vesuvite prof --json` is written by `vesuvite-perf` and read by the launcher's own types: a field on one side only is red here.

use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;
use vesuvite_perf::crowding::Span;
use vesuvite_perf::kinds::{KindEntry, KindReport};
use vesuvite_perf::summary::{BarrierSiteSummary, PrepPhaseStat, SlowFrameSummary};
use vesuvite_perf::{
    CardState, CpuCrowding, CpuFunctionEntry, CpuThreadEntry, InputSummary, PairSummary, RankScope,
    ShaderRankEntry, SummaryReport, TopCpuReport, TopShadersReport,
};
use vesuvite_perf_format::{JudgedPair, v1};

use super::{parse_summary, parse_top_shaders};

/// A list without an element or an empty option would hide the fields below it.
fn assert_filled(path: &str, value: &Value) {
    match value {
        Value::Null => panic!("{path} is null: fill it"),
        Value::Array(items) => {
            assert!(!items.is_empty(), "{path} is empty: fill it");
            for (i, item) in items.iter().enumerate() {
                assert_filled(&format!("{path}[{i}]"), item);
            }
        }
        Value::Object(fields) => {
            for (name, field) in fields {
                assert_filled(&format!("{path}.{name}"), field);
            }
        }
        _ => {}
    }
}

/// What the launcher reads and writes again is what `vesuvite-perf` wrote, field by field.
fn assert_same<T: Serialize + DeserializeOwned>(theirs: &impl Serialize, read: fn(&str) -> Result<T, String>) -> T {
    let theirs = serde_json::to_value(theirs).unwrap();
    assert_filled("report", &theirs);
    let ours = read(&theirs.to_string()).unwrap();
    assert_alike(&serde_json::to_value(&ours).unwrap(), &theirs, "report");
    ours
}

fn assert_alike(ours: &Value, theirs: &Value, path: &str) {
    match (ours, theirs) {
        (Value::Object(a), Value::Object(b)) => {
            let (a_names, b_names): (Vec<_>, Vec<_>) = (a.keys().collect(), b.keys().collect());
            assert_eq!(a_names, b_names, "fields differ at {path}: the launcher's, then vesuvite-perf's");
            for (name, field) in a {
                assert_alike(field, &b[name], &format!("{path}.{name}"));
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_alike(x, y, &format!("{path}[{i}]"));
            }
        }
        _ => assert_eq!(ours, theirs, "values differ at {path}"),
    }
}

fn filled_top() -> TopShadersReport {
    TopShadersReport {
        blocks_matched: 2,
        total_frames: 30,
        total_gpu_us: 160_000,
        unique_shaders: 9,
        ranked_by: RankScope::ThreeD,
        blocks_3d: 1,
        frames_3d: 20,
        gpu_ms_3d_total: 120.0,
        gpu_ms_per_3d_frame: 6.0,
        approx: true,
        kinds: KindReport {
            entries: vec![KindEntry { kind: "barriers".into(), gpu_ms_total: 3.0, ms_per_3d_frame: 0.15, invocations_per_frame: 210.5 }],
            split: true,
            barriers_per_frame: 210.5,
            barriers_all_commands_per_frame: 12.0,
            barriers_layout_per_frame: 31.0,
            overlapped_per_frame: 44.0,
            shader_stretches_per_frame: 900.0,
        },
        entries: vec![ShaderRankEntry {
            rank: 3,
            shader: "abcd".into(),
            queue: "direct".into(),
            gpu_us_total: 12_000,
            gpu_ms_total: 12.0,
            avg_gpu_ms_per_frame: 0.4,
            pct_gpu_time: 7.5,
            invocations: 30,
            longest_us: 900,
            longest_ms: 0.9,
            gpu_ms_3d_total: 9.0,
            ms_per_3d_frame: 0.45,
            overlapped: 11,
        }],
    }
}

fn filled_inputs() -> InputSummary {
    let report = v1::PairCaptureReport {
        selection: "listed".into(),
        prepass_draws: 1,
        gbuffer_draws: 2,
        recorded_draws: 3,
        not_recorded: vec![v1::PairReasonCount { reason: "too big".into(), draws: 4 }],
        pairs: 5,
        geometry_only_pairs: 6,
        meshes: 7,
        wanted_meshes: 8,
        listed: vec![v1::ListedDraw { pipeline: "a - b".into(), draws: 9, kept: true, reason: "late".into(), work: 10 }],
    };
    let judged = JudgedPair {
        pair_id: 1,
        mesh_gpu_va: 2,
        prepass: Some(3),
        gbuffer: Some(4),
        problems: vec!["no depth".into()],
        geometry_only: true,
        changed_buffers: 5,
        other_meshlets: true,
    };
    InputSummary {
        samples: 12,
        blob_mb: 3.5,
        dropped: vec![("submission failed".into(), 2)],
        records: Some(v1::RecordsCaptureReport { asked: 1, whole: 2, incomplete: 3, refused: 4, modules_refused: 5, probes_failed: 6, code_missing: 7 }),
        pairs: Some(PairSummary { report: Some(report), judged: vec![judged], usable: 1, usable_geometry_only: 2, usable_meshes: 3 }),
    }
}

pub(super) fn filled_summary() -> SummaryReport {
    let span = |median| Some(Span { min: 1, median, max: 99 });
    let function = || CpuFunctionEntry { rank: 1, ..Default::default() };
    let mut report = SummaryReport {
        crowding: Some(CpuCrowding { queued_ms_per_frame: 0.5, queued_pct: 4.0, crowded: true }),
        card_state: Some(CardState { clock_mhz: span(2), memory_clock_mhz: span(3), temperature_c: span(4), power_w: span(5), others_memory_mb: span(6) }),
        slow_frames: vec![SlowFrameSummary::default()],
        gpu: Some(filled_top()),
        cpu: Some(TopCpuReport {
            entries: vec![function()],
            threads: vec![CpuThreadEntry { functions: vec![function()], ..Default::default() }],
            ..Default::default()
        }),
        inputs: Some(filled_inputs()),
        ..Default::default()
    };
    report.header.capture_inputs_filter = vec!["abcd".into()];
    report.whole_3d.prep_phases = vec![PrepPhaseStat::default()];
    report.steady_tail.prep_phases = vec![PrepPhaseStat::default()];
    report.subsystems.top_barrier_sites = vec![BarrierSiteSummary::default()];
    report
}

#[test]
fn the_launcher_reads_every_field_of_a_summary() {
    let ours = assert_same(&filled_summary(), parse_summary);
    let inputs = ours.inputs.unwrap();
    assert_eq!((inputs.records.unwrap().refused, inputs.pairs.unwrap().judged[0].prepass), (4, Some(3)));
}

#[test]
fn the_launcher_reads_every_field_of_a_shader_ranking() {
    let ours = assert_same(&filled_top(), parse_top_shaders);
    assert_eq!((ours.ranked_by.as_str(), ours.entries[0].overlapped, ours.kinds.entries[0].invocations_per_frame), ("3d", 11, 210.5));
}

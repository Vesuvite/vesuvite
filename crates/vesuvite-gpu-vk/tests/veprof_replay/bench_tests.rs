use super::super::executor::bench_run::Window;
use super::super::executor::run_plan_once;
use super::super::executor::tests::plan;
use super::super::pipeline_state::MESH_INDIRECT_RECORD_BYTES;
use super::super::types::BufferUploadPlan;
use super::*;

fn config(vars: &[(&str, &str)]) -> Result<BenchConfig, String> {
    BenchConfig::parse(|name| vars.iter().find(|v| v.0 == name).map(|v| v.1.to_owned()))
}

fn micros(us: &[u64]) -> Vec<Duration> {
    us.iter().copied().map(Duration::from_micros).collect()
}

fn timings(warm: &[u64], cold: Option<&[u64]>) -> BenchTimings {
    BenchTimings {
        picks: Vec::new(),
        window: Window { from: std::time::UNIX_EPOCH, to: std::time::UNIX_EPOCH, analysis: None },
        warm: micros(warm),
        cold_l2: cold.map(micros),
        invocations: StageInvocations { counted: super::super::executor::work_done::Counted::Invocations, first_stage: 64, pixel: Some(0) },
        loop_report_zero: true,
        faults_zero: true,
    }
}

fn row(id: &str, warm: u64, split: Option<Result<Measured, String>>) -> Row {
    let full = Measured::of(&timings(&[warm], Some(&[2 * warm]))).unwrap();
    Row { case_id: CaseId(id.into()), combo: StageCombo::MeshPixel, dims: "4x1x1".into(), full, cleared_depth: None, split, images: Vec::new() }
}

fn report(rows: Vec<Row>) -> Report {
    Report {
        device: "gpu".into(),
        captures: vec!["a.veprof".into()],
        float_contract: "Exact".into(),
        schedule: BenchSchedule { warmup: 5, iters: 30, cold_l2: true, ahead_mib: 0 },
        captured_samples: 9,
        rows,
        failed: vec![(CaseId("f".into()), "lost".into())],
        excluded: vec![(CaseId("e".into()), "truncated".into())],
    }
    .new_sorted()
}

#[test]
fn stats_are_nearest_rank_and_ignore_order() {
    let spans: Vec<u64> = (1..=100).rev().map(|n| n * 1000).collect();
    assert_eq!(Stats::of(&micros(&spans)), Some(Stats { p50_ms: 50.0, min_ms: 1.0, p95_ms: 95.0 }));
    assert_eq!(Stats::of(&micros(&[3000, 1000, 2000])), Some(Stats { p50_ms: 2.0, min_ms: 1.0, p95_ms: 3.0 }));
    assert_eq!(Stats::of(&micros(&[500])), Some(Stats { p50_ms: 0.5, min_ms: 0.5, p95_ms: 0.5 }));
    assert_eq!(Stats::of(&[]), None);
}

#[test]
fn config_defaults_and_overrides() {
    let c = config(&[]).unwrap();
    assert_eq!(c.schedule, BenchSchedule { warmup: 5, iters: 30, cold_l2: true, ahead_mib: 0 });
    assert!(c.enabled && !c.split_mesh && c.json.is_none());
    let c = config(&[(ENV_BENCH, "1"), (ENV_ITERS, "7"), (ENV_COLD_L2, "0"), (ENV_SPLIT_MESH, "1"), (ENV_JSON, "o.json")]).unwrap();
    assert_eq!((c.schedule.iters, c.schedule.cold_l2, c.split_mesh, c.json), (7, false, true, Some("o.json".into())));
    assert!(!config(&[(ENV_BENCH, "0")]).unwrap().enabled);
}

#[test]
fn config_rejects_values_it_would_have_to_guess() {
    for (name, bad) in [
        (ENV_BENCH, "yes"),
        (ENV_ITERS, "0"),
        (ENV_ITERS, "10001"),
        (ENV_ITERS, "many"),
        (ENV_COLD_L2, "2"),
        (ENV_SPLIT_MESH, ""),
        (ENV_JSON, " "),
        (ENV_VEPROF_REPEATS, "3"),
        (ENV_VEPROF_DIFF_REPORT, "x.json"),
    ] {
        let e = config(&[(name, bad)]).unwrap_err();
        assert!(e.contains(name), "{name}={bad:?}: {e}");
    }
}

#[test]
fn a_run_that_hit_a_loop_cap_or_fault_is_no_measurement() {
    assert!(Measured::of(&BenchTimings { loop_report_zero: false, ..timings(&[1], None) }).is_err());
    assert!(Measured::of(&BenchTimings { faults_zero: false, ..timings(&[1], None) }).is_err());
    assert!(Measured::of(&timings(&[], None)).is_err());
}

#[test]
fn json_names_every_time_and_every_unmeasured_case() {
    let mesh = Measured::of(&timings(&[100], None)).unwrap();
    let json = report(vec![row("fast", 1000, Some(Err("no mesh".into()))), row("slow", 4000, Some(Ok(mesh)))]).to_json();
    let (slow, fast) = (&json["pipelines"][0], &json["pipelines"][1]);
    assert_eq!((&slow["case_id"], &fast["case_id"]), (&json!("slow"), &json!("fast")));
    assert_eq!((&slow["warm_p50_ms"], &slow["cold_l2_p50_ms"]), (&json!(4.0), &json!(8.0)));
    assert_eq!((&slow["kind"], &slow["dimensions"]), (&json!("mesh_pixel"), &json!("4x1x1")));
    assert_eq!(slow["mesh_only"]["warm_p50_ms"], json!(0.1));
    assert!(slow["mesh_only"].get("cold_l2_p50_ms").is_none() && slow.get("split_reason").is_none());
    assert_eq!(fast["split_reason"], json!("no mesh"));
    assert_eq!((&json["iters"], &json["selected"], &json["captured_samples"]), (&json!(30), &json!(4), &json!(9)));
    assert_eq!(json["failed"][0], json!({ "case_id": "f", "reason": "lost" }));
    assert_eq!(json["excluded"][0], json!({ "case_id": "e", "reason": "truncated" }));
}

#[test]
fn table_is_slowest_first_and_flags_unshaded_pixels() {
    let table = report(vec![row("fast", 1000, None), row("slow", 4000, Some(Err("why".into())))]).table();
    let at = |s: &str| table.find(s).unwrap_or_else(|| panic!("{s:?} missing in {table}"));
    assert!(at(" slow\n") < at("split_reason: why") && at("split_reason: why") < at(" fast\n"));
    assert!(table.contains("no pixel was shaded") && table.contains("FAILED f: lost") && table.contains("EXCLUDED e: truncated"));
}

#[test]
fn tokens_select_by_hash_prefix_or_combo_and_must_match() {
    let id = |s: &str| CaseId(s.into());
    let (cs, gfx) = ("sweep0:cs.00000000deadbeef#0", "sweep0:ms.1111111111111111+ps.2222222222222222#0");
    let ids = [(id(cs), Some(StageCombo::Compute)), (id(gfx), None)];
    let pick = |tokens: &[&str]| select(&tokens.iter().map(|t| t.to_string()).collect::<Vec<_>>(), &ids);
    assert_eq!(pick(&[]).unwrap().len(), 2);
    for token in ["compute", "0x00000000DEADBEEF", "deadbeef", "sweep0:cs."] {
        assert_eq!(pick(&[token]).unwrap(), BTreeSet::from([id(cs)]), "{token}");
    }
    assert_eq!(pick(&["2222222222222222"]).unwrap(), BTreeSet::from([id(gfx)]));
    for token in ["2222222", "vertex_pixel", "3333333333333333"] {
        assert!(pick(&["compute", token]).unwrap_err().contains(token));
    }
}

#[test]
fn dimensions_read_direct_and_indirect_work() {
    let direct = plan(StageCombo::Compute, ReplayDispatch::ComputeDirect { groups: [120, 68, 1] }, Vec::new());
    assert_eq!(dimensions(&direct), "120x68x1");
    let dispatch = ReplayDispatch::MeshIndirect {
        args_buf_idx: 0,
        count_buf_idx: None,
        stride: MESH_INDIRECT_RECORD_BYTES,
        max_count: 3,
        effective_count: 3,
    };
    let mut mesh = plan(StageCombo::MeshPixel, dispatch, Vec::new());
    mesh.viewport_extent = Some([64, 32]);
    let words = [5u32, 1, 1, 6, 1, 1, 7, 1, 1];
    let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    mesh.buffers.push(BufferUploadPlan { key: "args".into(), bytes, writable: false, usage_flags: 0, title_gpu_va: 0 });
    assert_eq!(dimensions(&mesh), "5x1x1 + 2 more @64x32");
    mesh.buffers.clear();
    assert!(dimensions(&mesh).contains("unreadable"));
}

/// `run_plan_once` on the cases `VSV_VEPROF_ONLY` selects; atomics may order some outputs differently, so those are only counted.
#[test]
#[ignore = "replays captured shaders on the RTX 4090"]
fn run_plan_once_is_clean_on_the_rtx_4090() {
    let replay = ReplayEnvConfig::from_process_env(ReplayMode::Diff).unwrap();
    let Session { inputs, dev, profiles, cov, .. } = Session::open(&replay);
    let (validated, strings) = (inputs.validated(), inputs.string_tables());
    let (mut changed, mut stable) = (0, 0);
    for sample in &cov.plan.admitted {
        let plan = cov.replay_plan(sample, TARGET, &validated, &strings, &profiles).unwrap();
        let bundle = build_bench_pipeline(&dev, &plan, false).unwrap();
        let [first, second] = [(); 2].map(|()| run_plan_once(&dev, &plan, &bundle).unwrap());
        for run in [&first, &second] {
            assert!(run.loop_report_zero && run.faults_zero, "{}", plan.case_id);
        }
        changed += usize::from(first.changed_from_baseline);
        stable += usize::from(first.outputs == second.outputs);
    }
    println!("{} cases: {changed} changed an output, {stable} repeated it exactly", cov.plan.admitted.len());
    assert!(changed > 0);
}

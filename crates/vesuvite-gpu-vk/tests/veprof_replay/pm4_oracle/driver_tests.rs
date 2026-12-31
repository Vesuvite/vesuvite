use std::cell::Cell;

use super::super::super::diff::OutputClass;
use super::super::super::executor::tests::plan;
use super::super::super::types::{CaseExecutionResult, ReplayDispatch, StageCombo};
use super::super::exec::NativePart;
use super::super::plan_report::PLAN_REPORT_KIND;
use super::super::report::ORACLE_REPORT_KIND;
use super::*;

fn executed(bytes: &[u8], loop_report_zero: bool) -> TargetRun {
    let result = CaseExecutionResult {
        case_id: CaseId("c".into()),
        target: PLAN_TARGET,
        stage_waves: BTreeMap::new(),
        output_blake3: String::new(),
        total_output_bytes: bytes.len() as u64,
        changed_from_baseline: true,
        repeats_matched: true,
        loop_report_zero,
        faults_zero: true,
        loop_report_instrumented: true,
        recorded: None,
    };
    let output = TypedOutput {
        key: "k".into(),
        class: OutputClass::Buffer,
        format: ash::vk::Format::UNDEFINED,
        aspect: ash::vk::ImageAspectFlags::empty(),
        bytes: bytes.to_vec(),
    };
    TargetRun::Executed { result, outputs: vec![output] }
}

fn bytes_of(runs: &mut BTreeMap<TargetId, TargetRun>) -> Vec<Vec<u8>> {
    outputs(runs).map(|o| o.bytes.clone()).collect()
}

fn launch() -> NativeLaunch {
    use vesuvite_shader::HwStage;
    use vesuvite_shader::native::{ComputeIo, NativeProgram, StageIo};
    super::super::program::launch_program(NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 1,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [1; 3] }),
        code: 0xbf81_0000_u32.to_le_bytes().to_vec(),
    })
    .unwrap()
}

#[test]
fn only_two_values_choose_a_mode_and_a_typo_stops_the_run() {
    assert_eq!((plan_only(None), plan_only(Some("0")), plan_only(Some("1"))), (Ok(false), Ok(false), Ok(true)));
    for typo in ["", "true", "yes", " 1", "01"] {
        assert!(plan_only(Some(typo)).is_err(), "{typo:?}");
    }
}

#[test]
fn the_first_gpu_failure_ends_every_later_native_submission() {
    let (launch, plan) = (launch(), plan(StageCombo::Compute, ReplayDispatch::ComputeDirect { groups: [1; 3] }, Vec::new()));
    let case = NativeCase { launch: &launch, buffers: vec![], tables: vec![], relocs: vec![], parts: vec![NativePart { groups: [1; 3], user_data: [0; 16] }] };
    let bound = BoundCase { case, readback: Vec::new(), notes: BindingNotes::default() };
    let failures = [
        NativeFailure::VmFault { addr: 0x1000, status: 1 },
        NativeFailure::LateVmFault { addr: 0x1000, status: 1 },
        NativeFailure::Hang("fence".into()),
        NativeFailure::Quarantined("earlier".into()),
    ];
    for failure in failures {
        let submitted = Cell::new(0);
        let mut runner = NativeRunner {
            run: |_: &NativeCase<'_>, _: &[usize]| {
                submitted.set(submitted.get() + 1);
                // The harmless device error must not stop the run; the second case's second run fails for good.
                match submitted.get() {
                    1 => Err(NativeFailure::Device("no memory".into())),
                    2 => Ok(Vec::new()),
                    _ => Err(failure.clone()),
                }
            },
            stopped: None,
        };
        let mut execute = |id: &str| runner.execute(OracleTier::Untouched, &CaseId(id.into()), &plan, &bound);
        assert_eq!(execute("a"), NativeOutcome::Failed("device: no memory".into()));
        assert_eq!(execute("b"), NativeOutcome::Failed(failure.to_string()));
        for id in ["c", "d"] {
            match execute(id) {
                NativeOutcome::Failed(why) => assert!(why.starts_with("not run: stopped after b: "), "{why}"),
                other => panic!("{other:?}"),
            }
        }
        assert_eq!(submitted.get(), 3, "{failure}");
    }
}

#[test]
fn a_fault_in_either_tier_ends_both() {
    let (launch, plan) = (launch(), plan(StageCombo::Compute, ReplayDispatch::ComputeDirect { groups: [1; 3] }, Vec::new()));
    let case = NativeCase { launch: &launch, buffers: vec![], tables: vec![], relocs: vec![], parts: vec![] };
    let bound = BoundCase { case, readback: Vec::new(), notes: BindingNotes::default() };
    let hang = || NativeFailure::Hang("fence".into());
    let order = [("a", OracleTier::Untouched), ("b", OracleTier::Untouched), ("c", OracleTier::RewrittenMad), ("d", OracleTier::RewrittenMad)];
    // Each case that ends well submits twice, so submission 3 is the first of "b" and submission 5 that of "c".
    for (failing, submissions, tier, later) in [
        (3, 3, OracleTier::Untouched, "not run: stopped after untouched b: hang: fence"),
        (5, 5, OracleTier::RewrittenMad, "not run: stopped after c: hang: fence"),
    ] {
        let submitted = Cell::new(0);
        let run = |_: &NativeCase<'_>, _: &[usize]| {
            submitted.set(submitted.get() + 1);
            if submitted.get() == failing { Err(hang()) } else { Ok(Vec::new()) }
        };
        let mut runner = NativeRunner { run, stopped: None };
        let last = order.map(|(id, tier)| runner.execute(tier, &CaseId(id.into()), &plan, &bound)).into_iter().next_back();
        assert_eq!((last, submitted.get()), (Some(NativeOutcome::Failed(later.into())), submissions));
        runner.settle(OracleTier::RewrittenMad, "the last case", || panic!("the queue is closed"));
        assert_eq!(runner.stopped.map(|s| s.tier), Some(tier));
    }

    let mut runner = NativeRunner { run: |_: &NativeCase<'_>, _: &[usize]| panic!("nothing may be submitted"), stopped: None };
    runner.settle(OracleTier::Untouched, "the last case", || Ok(()));
    assert_eq!(runner.stopped, None);
    runner.settle(OracleTier::Untouched, "the last case", || Err(hang()));
    let outcome = runner.execute(OracleTier::RewrittenMad, &CaseId("c".into()), &plan, &bound);
    assert_eq!(outcome, NativeOutcome::Failed("not run: stopped after untouched the last case: hang: fence".into()));
}

#[test]
fn a_case_runs_twice_and_reports_whether_the_runs_agree() {
    let launch = launch();
    let plan = plan(StageCombo::Compute, ReplayDispatch::ComputeDirect { groups: [1; 3] }, Vec::new());
    let case = NativeCase { launch: &launch, buffers: vec![], tables: vec![], relocs: vec![], parts: vec![] };
    let bound = BoundCase { case, readback: Vec::new(), notes: BindingNotes::default() };
    for (second, want) in [(7, true), (8, false)] {
        let mut next = [7, second].into_iter();
        let run = |_: &NativeCase<'_>, _: &[usize]| Ok(vec![vec![next.next().expect("two runs")]]);
        let outcome = NativeRunner { run, stopped: None }.execute(OracleTier::Untouched, &CaseId("a".into()), &plan, &bound);
        assert_eq!(outcome, NativeOutcome::Executed { outputs: vec![], stable: want });
    }
}

#[test]
fn cases_that_may_hang_are_never_submitted() {
    let runs = |run| BTreeMap::from([(PLAN_TARGET, executed(&[1], true)), (TargetId::RadvW32, run)]);
    let took = |w32| GpuTimes::from([(PLAN_TARGET, Some(Duration::from_millis(3))), (TargetId::RadvW32, w32)]);
    let quick = took(Some(MAX_RADV_TIME));
    assert_eq!(hang_risk(&runs(executed(&[1], true)), &quick, MAX_RADV_TIME), None);
    assert!(matches!(hang_risk(&runs(executed(&[1], false)), &quick, MAX_RADV_TIME), Some(NativeOutcome::Failed(w)) if w.contains("hit its loop cap")));
    assert!(matches!(hang_risk(&runs(TargetRun::ExecFailed("lost".into())), &quick, MAX_RADV_TIME), Some(NativeOutcome::Failed(_))));
    let too_slow = |times: GpuTimes| match hang_risk(&runs(executed(&[1], true)), &times, MAX_RADV_TIME) {
        Some(NativeOutcome::Skipped(r @ SkipReason::TooSlow(_))) => r.to_string(),
        other => panic!("{other:?}"),
    };
    assert!(too_slow(took(Some(Duration::from_millis(501)))).starts_with("too_slow: GPU time") && too_slow(took(Some(Duration::from_millis(501)))).contains("501ms"));
    assert!(too_slow(took(None)).contains("no GPU time"), "an unmeasured target fails closed");
    assert!(too_slow(GpuTimes::new()).contains("no GPU time"));
}

#[test]
fn rewritten_code_gets_a_quarter_of_the_time() {
    let runs = BTreeMap::from([(PLAN_TARGET, executed(&[1], true)), (TargetId::RadvW32, executed(&[1], true))]);
    let risk = |tier, ms: Option<u64>| {
        let times = GpuTimes::from([(PLAN_TARGET, Some(Duration::from_millis(1))), (TargetId::RadvW32, ms.map(Duration::from_millis))]);
        hang_risk(&runs, &times, radv_time_limit(tier))
    };
    assert_eq!(radv_time_limit(OracleTier::Untouched), Duration::from_millis(500));
    assert_eq!((risk(OracleTier::RewrittenMad, Some(125)), risk(OracleTier::Untouched, Some(126))), (None, None));
    for ms in [Some(126), None] {
        assert!(matches!(risk(OracleTier::RewrittenMad, ms), Some(NativeOutcome::Skipped(SkipReason::TooSlow(_)))), "{ms:?}");
    }
}

#[test]
fn only_a_program_refused_for_a_rewritable_opcode_reaches_the_rewriter() {
    let mad = SkipReason::UnsupportedOpcode("v_mad_f32 at 0x40: removed".into());
    let launch = || {
        let launch = launch();
        let addresses = Addresses::of(&launch).unwrap();
        RewrittenLaunch { launch, addresses, stats: RewriteStats { v_mad_f32: 1, ..RewriteStats::default() } }
    };
    assert_eq!(rewritten_twin(&mad, || Ok(Some(launch()))).unwrap().unwrap().stats.v_mad_f32, 1);
    let refused = SkipReason::LaunchState("x".into());
    assert_eq!(rewritten_twin(&mad, || Err(refused.clone())).unwrap().unwrap_err(), refused);
    assert_eq!(rewritten_twin(&mad, || Ok(None)).unwrap().unwrap_err().key(), "mad_rewrite", "a candidate never vanishes");
    let bvh = SkipReason::UnsupportedOpcode("image_bvh_intersect_ray at 0x40: x".into());
    for other in [bvh, SkipReason::ForbiddenInstruction("v_mad_f32 at 0x40: x".into())] {
        assert!(rewritten_twin(&other, || panic!("{other} is no candidate")).is_none());
    }
}

#[test]
fn a_case_whose_program_was_not_refused_is_no_candidate() {
    let ids = ["s:cs.000000000000000a#0", "s:cs.000000000000000b#0"].map(|s| CaseId(s.into()));
    let of = |binding| Planned { id: &ids[0], sample: None, groups: Vec::new(), binding };
    let others = [of(Ok(BindingNotes::default())), of(Err(SkipReason::NotAdmitted("v_mad_f32 at 0x40".into())))];
    assert!(candidates(&others).is_empty());
}

#[test]
fn outputs_past_the_budget_come_back_from_disk_unchanged() {
    let store = OutputStore::new(8).unwrap();
    let runs = |b: u8| BTreeMap::from([(PLAN_TARGET, executed(&[b; 3], true)), (TargetId::RadvW32, executed(&[b + 1; 3], true))]);
    let first = store.keep(runs(1), GpuTimes::new()).unwrap();
    let second = store.keep(runs(5), GpuTimes::new()).unwrap();
    assert_eq!((first.spilled.len(), second.spilled.len()), (0, 2));
    let mut second = store.load(second).unwrap();
    assert_eq!(bytes_of(&mut second), [vec![5; 3], vec![6; 3]]);
    assert_eq!(bytes_of(&mut store.load(first).unwrap()), [vec![1; 3], vec![2; 3]]);
}

fn planned(id: &str, skip: Option<SkipReason>) -> PlannedCase {
    PlannedCase {
        case_id: CaseId(id.into()),
        shader_hash: format!("{:016x}", shader_hash(&CaseId(id.into()))),
        dispatch_kind: "Dispatch".into(),
        groups: Vec::new(),
        binding: skip.is_none().then(BindingNotes::default),
        skip: skip.as_ref().map(SkipRecord::of),
    }
}

#[test]
fn a_plan_only_report_counts_every_case_and_never_reads_as_an_executed_one() {
    let opcode = |name: &str| SkipReason::UnsupportedOpcode(format!("{name} at 0x40: removed"));
    let cases = vec![
        planned("s:cs.0000000000000001#0", None),
        planned("s:cs.0000000000000001#1", Some(opcode("v_mad_f32"))),
        planned("s:cs.0000000000000002#0", Some(opcode("v_mad_f32"))),
        planned("s:cs.0000000000000003#0", Some(opcode("image_bvh_intersect_ray"))),
        planned("s:cs.0000000000000004#0", Some(SkipReason::NotAdmitted("truncated".into()))),
    ];
    let rewritten = [1, 2].map(|i| PlannedRewrite {
        rewrite: Some(RewriteStats { v_mad_f32: 1, ..RewriteStats::default() }),
        case: PlannedCase { skip: None, binding: Some(BindingNotes::default()), ..cases[i].clone() },
    });
    let new = |totals, cases| PlanReport::new(Vec::new(), "cafe".into(), Vec::new(), totals, cases, rewritten.to_vec());
    let totals = |total_compute, eligible| OracleTotals { total_samples: 9, total_compute, eligible };
    let r = new(totals(5, 4), cases.clone()).unwrap();
    assert_eq!((r.bindable, r.distinct_shaders.len(), r.distinct_bindable_shaders.len()), (1, 4, 1));
    let unsupported = &r.refused_opcodes["gfx1036_unsupported_opcode"];
    assert_eq!(*unsupported, BTreeMap::from([("image_bvh_intersect_ray".to_owned(), 1), ("v_mad_f32".to_owned(), 2)]));
    assert!(new(totals(6, 5), cases.clone()).is_err(), "a sample without a case");
    assert!(new(totals(5, 5), cases).is_err(), "the admission disagrees");

    assert_ne!(PLAN_REPORT_KIND, ORACLE_REPORT_KIND);
    let json = serde_json::to_string(&r).unwrap();
    assert!(serde_json::from_str::<OracleReport>(&json).is_err());
    assert_eq!(serde_json::from_str::<PlanReport>(&json).unwrap(), r);
    assert!(r.format_summary().starts_with("=== PLAN ONLY"));
}

#[test]
fn a_translation_failure_fails_a_plan_that_never_ran() {
    let id = |s: &str| CaseId(s.into());
    let known = [id("s:cs.000000000000000a#1"), id("s:cs.000000000000000a#10"), id("s:vs.000000000000000b#0")];
    let failures = ["case s:cs.000000000000000a#10 on radv_w64: boom", "s:cs.000000000000000a#10: no witness", "blob read failed"].map(String::from);
    let (by_case, unattributed) = attribute_hard_failures(&failures, known.iter());
    assert_eq!(by_case, BTreeMap::from([(known[1].clone(), failures[..2].to_vec())]), "#1 is not #10");
    assert_eq!(unattributed, failures[2..]);

    let cases = vec![planned("s:cs.0000000000000001#0", None), planned("s:cs.0000000000000002#0", Some(SkipReason::TranslationFailed("boom".into())))];
    let totals = OracleTotals { total_samples: 2, total_compute: 2, eligible: 1 };
    let r = PlanReport::new(Vec::new(), "cafe".into(), Vec::new(), totals, cases, Vec::new()).unwrap();
    assert_eq!(r.failure_reasons(), ["1 translation_failed case(s)"]);
    assert_eq!(r.with_unattributed_hard_failures(unattributed).failure_reasons().len(), 2);
}

#[test]
fn a_second_amd_gpu_is_refused() {
    assert_eq!(same_gpu("0000:0c:00.0", "0000:0c:00.0"), Ok(()));
    assert!(same_gpu("0000:03:00.0", "0000:0c:00.0").unwrap_err().contains("0000:03:00.0"));
}

#[test]
fn compute_samples_are_selected_by_id_whether_admitted_or_not() {
    let id = |s: &str| CaseId(s.into());
    let excluded = |r| SampleDisposition::Excluded { reason: r };
    let reason = ExclusionReason::MissingRequiredBinding;
    let dispositions = BTreeMap::from([
        (id("s:cs.000000000000000a#0"), excluded(reason)),
        (id("s:cs.000000000000000b#0"), excluded(reason)),
        (id("s:vs.000000000000000a+ps.000000000000000b#0"), excluded(reason)),
    ]);
    let plan = FrozenCoveragePlan { total_samples: 3, dispositions, admitted: vec![], excluded_counts: BTreeMap::new(), cache_witness_ids: BTreeMap::new() };
    let picked = |f: &[&str]| compute_cases(&plan, &f.iter().map(|s| s.to_string()).collect::<Vec<_>>()).map(|c| c.len());
    assert_eq!((picked(&[]), picked(&["compute"]), picked(&["s:cs.000000000000000b"])), (Ok(2), Ok(2), Ok(1)));
    assert!(picked(&["s:vs"]).is_err());
    assert_eq!(shader_hash(&id("s:cs.000000000000000b#3")), 0xb);
}

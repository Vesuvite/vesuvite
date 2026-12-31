use ash::vk;

use super::super::super::diff::OutputClass;
use super::super::super::types::{CaseExecutionResult, NullViewEvidence};
use super::super::bind::NullView;
use super::super::compare::{BufferView, DivergentKind};
use super::*;

const KEY: &str = "cs.uav0";

fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn buffer(key: &str, w: &[u32]) -> TypedOutput {
    TypedOutput {
        key: key.into(),
        class: OutputClass::Buffer,
        format: vk::Format::UNDEFINED,
        aspect: vk::ImageAspectFlags::empty(),
        bytes: words(w),
    }
}

fn image(format: vk::Format, w: &[u32]) -> TypedOutput {
    TypedOutput { class: OutputClass::StorageImage, format, aspect: vk::ImageAspectFlags::COLOR, ..buffer(KEY, w) }
}

fn run_with(target: TargetId, outputs: Vec<TypedOutput>, changed: bool, clean: bool) -> TargetRun {
    TargetRun::Executed {
        result: CaseExecutionResult {
            case_id: CaseId("cap0:cs.0000000000000010#0".into()),
            target,
            stage_waves: BTreeMap::new(),
            output_blake3: format!("{:?}", outputs.iter().map(|o| &o.bytes).collect::<Vec<_>>()),
            total_output_bytes: outputs.iter().map(|o| o.bytes.len() as u64).sum(),
            changed_from_baseline: changed,
            repeats_matched: true,
            loop_report_zero: true,
            faults_zero: clean,
            loop_report_instrumented: true,
            recorded: None,
        },
        outputs,
    }
}

/// One run per target in `REQUIRED_TARGETS` order: rtx4090_w32, radv_w64, radv_w32.
pub fn runs(outputs: [Vec<TypedOutput>; 3]) -> BTreeMap<TargetId, TargetRun> {
    REQUIRED_TARGETS.into_iter().zip(outputs).map(|(t, o)| (t, run_with(t, o, true, true))).collect()
}

pub fn native(outputs: Vec<TypedOutput>) -> NativeOutcome {
    NativeOutcome::Executed { outputs, stable: true }
}

/// Initial bytes no test output equals, and one untyped view over each output.
fn inputs_for(outcome: &NativeOutcome) -> CaseInputs {
    let outputs = match outcome {
        NativeOutcome::Executed { outputs, .. } => &outputs[..],
        _ => &[],
    };
    CaseInputs {
        initial: outputs.iter().map(|o| (o.key.clone(), vec![0xa5; o.bytes.len()])).collect(),
        views: outputs.iter().map(|o| (o.key.clone(), vec![BufferView { format: None, start: 0, end: o.bytes.len() }])).collect(),
        binding: None,
    }
}

pub fn judge(id: &str, outcome: &NativeOutcome, runs: &BTreeMap<TargetId, TargetRun>) -> OracleCase {
    build_case(CaseId(id.into()), 0x10, "Dispatch".into(), outcome, &inputs_for(outcome), runs)
}

/// `judge` of one buffer whose initial bytes are `before`.
fn judge_from(before: &[u32], outcome: &NativeOutcome, runs: &BTreeMap<TargetId, TargetRun>) -> OracleCase {
    let inputs = CaseInputs { initial: BTreeMap::from([(KEY.to_owned(), words(before))]), ..inputs_for(outcome) };
    build_case(CaseId("i".into()), 1, "Dispatch".into(), outcome, &inputs, runs)
}

pub fn buffer_case(id: &str, native_words: &[u32], v2: [&[u32]; 3]) -> OracleCase {
    judge(id, &native(vec![buffer(KEY, native_words)]), &runs(v2.map(|w| vec![buffer(KEY, w)])))
}

pub fn skipped(id: &str, reason: SkipReason) -> OracleCase {
    judge(id, &NativeOutcome::Skipped(reason), &BTreeMap::new())
}

fn capture() -> SweepCaptureInfo {
    SweepCaptureInfo { tag: "cap0".into(), path: "/tmp/a.veprof".into(), byte_len: 9, sha256: "ab".into(), samples: 20, blobs: 3 }
}

pub fn report(totals: [usize; 3], cases: Vec<OracleCase>) -> Result<OracleReport, String> {
    report_with(totals, cases, Vec::new())
}

pub fn report_with(totals: [usize; 3], cases: Vec<OracleCase>, rewritten: Vec<RewrittenCase>) -> Result<OracleReport, String> {
    let [total_samples, total_compute, eligible] = totals;
    let totals = OracleTotals { total_samples, total_compute, eligible };
    OracleReport::new(vec![capture()], "cafe".into(), "gfx1036 test".into(), totals, cases, rewritten)
}

#[test]
fn exact_match_needs_every_target_byte_identical() {
    let w: &[u32] = &[7, 1f32.to_bits(), f32::NAN.to_bits()];
    let c = buffer_case("a", w, [w; 3]);
    assert_eq!(c.verdict, OracleVerdict::ExactMatch);
    assert_eq!((c.native_vs.len(), c.v2_pairs.len(), c.native_agrees_with().len()), (3, 3, 3));
    assert_eq!(c.shader_hash, "0000000000000010");
    assert!(!c.relies_on_float_plausible_words());
}

#[test]
fn one_ulp_float_buffer_is_within_tolerance_and_labelled_heuristic() {
    let one = 1f32.to_bits();
    let c = buffer_case("a", &[one, 9], [&[one + 1, 9], &[one, 9], &[one, 9]]);
    assert_eq!(c.verdict, OracleVerdict::WithinTolerance);
    assert_eq!(c.v2_strict_verdict, Some(CaseDiffVerdict::Divergent));
    assert!(c.relies_on_float_plausible_words());
    let o = &c.native_vs[&TargetId::Rtx4090W32].outputs[0];
    assert!(!o.strict.passed());
    let w = &o.buffer.as_ref().unwrap().untyped_words;
    assert_eq!((w.exact, w.float_plausible, w.divergent, w.worst_float_plausible_ulp), (1, 1, 0, 1));
    assert_eq!(o.first_differences, [WordDifference { byte_offset: 0, lhs: one, rhs: one + 1 }]);
    let r = report([1, 1, 1], vec![c]).unwrap();
    assert!(!r.has_failures());
    assert!(r.format_summary().contains("float-plausible word heuristic: 1"), "{}", r.format_summary());
}

#[test]
fn image_tolerance_is_the_harness_codec_and_integer_images_stay_exact() {
    let case = |format, n: u32, v: u32| judge("a", &native(vec![image(format, &[n])]), &runs([v; 3].map(|w| vec![image(format, &[w])])));
    let near = case(vk::Format::R32_SFLOAT, 1f32.to_bits(), 1.0005f32.to_bits());
    assert_eq!(near.verdict, OracleVerdict::WithinTolerance);
    assert!(!near.relies_on_float_plausible_words());
    let far = case(vk::Format::R32_SFLOAT, 1f32.to_bits(), 1.5f32.to_bits());
    assert_eq!(far.verdict, OracleVerdict::V2VsNativeDivergent);
    let uint = case(vk::Format::R32_UINT, 1f32.to_bits(), 1f32.to_bits() + 1);
    assert_eq!(uint.verdict, OracleVerdict::V2VsNativeDivergent);
    assert!(uint.native_vs[&TargetId::RadvW64].outputs[0].buffer.is_none());
}

#[test]
fn integer_difference_is_not_masked_by_float_drift_around_it() {
    let one = 1f32.to_bits();
    let c = buffer_case("cap0:x#0", &[one, one, 41, 0], [&[one + 1, one, 42, 0]; 3]);
    assert_eq!(c.verdict, OracleVerdict::V2VsNativeDivergent);
    let w = c.native_vs[&TargetId::RadvW32].outputs[0].buffer.clone().unwrap().untyped_words;
    assert_eq!((w.exact, w.float_plausible, w.divergent), (2, 1, 1));
    assert_eq!(w.first_divergent, [WordDifference { byte_offset: 8, lhs: 41, rhs: 42 }]);
    assert_eq!(w.divergent_by_kind, BTreeMap::from([(DivergentKind::Untyped, 1)]));

    let r = report([1, 1, 1], vec![c]).unwrap();
    assert!(r.has_failures());
    assert_eq!(r.divergent_cases, [CaseId("cap0:x#0".into())]);
    let s = r.format_summary();
    for want in ["V2_VS_NATIVE_DIVERGENT cap0:x#0", "output cs.uav0", "+0x8: native=0x00000029", "radv_w32=0x0000002a"] {
        assert!(s.contains(want), "missing {want:?} in\n{s}");
    }
}

#[test]
fn split_lists_the_side_native_agrees_with() {
    let c = buffer_case("a", &[5], [&[6], &[5], &[5]]);
    assert_eq!(c.verdict, OracleVerdict::NativeAndV2Split);
    assert_eq!(c.native_agrees_with(), [TargetId::RadvW64, TargetId::RadvW32]);
    let r = report([1, 1, 1], vec![c]).unwrap();
    assert!(r.has_failures());
    assert!(r.format_summary().contains(r#"native agrees with ["radv_w64", "radv_w32"]"#));
}

#[test]
fn native_disagreeing_with_one_agreeing_target_is_divergent() {
    let at = |v: f32| v.to_bits();
    let c = buffer_case("a", &[at(1.0)], [&[at(1.0015)], &[at(1.0008)], &[at(1.0008)]]);
    assert_eq!(c.verdict, OracleVerdict::V2VsNativeDivergent);
    assert_eq!(c.native_agrees_with(), [TargetId::RadvW64, TargetId::RadvW32]);
}

#[test]
fn unstable_native_and_failed_sides_get_their_own_verdicts() {
    let out = || vec![buffer(KEY, &[5])];
    let clean = runs([out(), out(), out()]);
    let unstable = judge("u", &NativeOutcome::Executed { outputs: out(), stable: false }, &clean);
    assert_eq!(unstable.verdict, OracleVerdict::NativeUnstable);

    let failed = judge("n", &NativeOutcome::Failed("ring reset".into()), &clean);
    assert_eq!((failed.verdict, failed.native_error.as_deref()), (OracleVerdict::NativeFailed, Some("ring reset")));

    let mut crashed = runs([out(), out(), out()]);
    crashed.insert(TargetId::RadvW32, TargetRun::ExecFailed("device lost".into()));
    let crashed = judge("v", &native(out()), &crashed);
    assert_eq!(crashed.verdict, OracleVerdict::V2Failed);
    assert_eq!(crashed.targets[&TargetId::RadvW32].exec_error.as_deref(), Some("device lost"));
    assert_eq!(crashed.native_vs.len(), 2);

    let mut faulted = runs([out(), out(), out()]);
    faulted.insert(TargetId::RadvW64, run_with(TargetId::RadvW64, out(), true, false));
    assert_eq!(judge("f", &native(out()), &faulted).verdict, OracleVerdict::V2Failed);
    let mut missing = runs([out(), out(), out()]);
    missing.remove(&TargetId::Rtx4090W32);
    assert_eq!(judge("m", &native(out()), &missing).verdict, OracleVerdict::V2Failed);
    assert_eq!(judge("e", &native(out()), &BTreeMap::new()).verdict, OracleVerdict::V2Failed);

    for bad in [failed, crashed] {
        let good = buffer_case("good", &[1], [&[1]; 3]);
        assert!(report([2, 2, 2], vec![good, bad]).unwrap().has_failures());
    }
}

#[test]
fn inert_needs_both_sides_unwritten_and_never_counts_as_a_match() {
    let out = || vec![buffer(KEY, &[5])];
    let untouched: BTreeMap<_, _> = REQUIRED_TARGETS.into_iter().map(|t| (t, run_with(t, out(), false, true))).collect();
    let judge_from = |native_out: Vec<TypedOutput>, runs: &BTreeMap<TargetId, TargetRun>| judge_from(&[5], &native(native_out), runs);
    let inert = judge_from(out(), &untouched);
    assert_eq!(inert.verdict, OracleVerdict::Inert);
    assert_eq!(judge_from(vec![buffer(KEY, &[6])], &untouched).verdict, OracleVerdict::V2VsNativeDivergent);
    let wrote = runs([vec![buffer(KEY, &[6])], vec![buffer(KEY, &[6])], vec![buffer(KEY, &[6])]]);
    assert_eq!(judge_from(out(), &wrote).verdict, OracleVerdict::V2VsNativeDivergent);

    let none = runs([vec![], vec![], vec![]]);
    assert_eq!(judge("n", &native(vec![]), &none).verdict, OracleVerdict::Inert);
    let dropped = judge("d", &native(vec![]), &runs([out(), out(), out()]));
    assert_eq!(dropped.verdict, OracleVerdict::V2VsNativeDivergent);
    assert!(dropped.native_vs[&TargetId::RadvW32].structural_failures[0].contains("keys differ"));

    let r = report([1, 1, 1], vec![inert]).unwrap();
    assert_eq!((r.executed, r.verdict_counts[&OracleVerdict::Inert], r.verdict_counts[&OracleVerdict::ExactMatch]), (1, 1, 0));
    assert!(r.failure_reasons()[0].contains("conclusive"));
}

#[test]
fn a_target_that_left_an_output_unwritten_diverges_even_below_tolerance() {
    let one = 1f32.to_bits();
    let outs = |w: u32| vec![buffer(KEY, &[w])];
    // The other targets and native moved the value by one float step, which the word heuristic accepts.
    let c = judge_from(&[one], &native(outs(one + 1)), &runs([outs(one), outs(one + 1), outs(one + 1)]));
    assert_eq!(c.verdict, OracleVerdict::NativeAndV2Split);
    assert_eq!(c.native_agrees_with(), [TargetId::RadvW64, TargetId::RadvW32]);
    let s = report([1, 1, 1], vec![c]).unwrap();
    assert!(s.has_failures());
    let want = "one-sided write i cs.uav0: native wrote, rtx4090_w32 left the initial bytes; BELOW tolerance";
    assert!(s.format_summary().contains(want), "{}", s.format_summary());

    let c = judge_from(&[one], &native(outs(one)), &runs([outs(one + 1), outs(one + 1), outs(one + 1)]));
    assert_eq!(c.verdict, OracleVerdict::V2VsNativeDivergent, "only v2 wrote");
}

#[test]
fn agreement_over_a_null_view_nobody_proved_is_no_pass() {
    let case = |evidence, may_hide_writes, v2: u32| {
        let outcome = native(vec![buffer(KEY, &[5])]);
        let view = NullView { entry: "root table 1 entry 3 (Uav)".into(), may_hide_writes, evidence };
        let binding = Some(BindingNotes { null_views: vec![view], ..BindingNotes::default() });
        let inputs = CaseInputs { binding, ..inputs_for(&outcome) };
        build_case(CaseId("z".into()), 1, "Dispatch".into(), &outcome, &inputs, &runs([v2; 3].map(|w| vec![buffer(KEY, &[w])])))
    };
    for evidence in [NullViewEvidence::Unrecorded, NullViewEvidence::GuestViewNotNull] {
        for may_hide_writes in [true, false] {
            assert_eq!(case(evidence, may_hide_writes, 5).verdict, OracleVerdict::UnprovenNullView);
        }
    }
    assert_eq!(case(NullViewEvidence::Unrecorded, true, 6).verdict, OracleVerdict::V2VsNativeDivergent);
    let r = report([1, 1, 1], vec![case(NullViewEvidence::Unrecorded, true, 5)]).unwrap();
    assert!(r.failure_reasons()[0].contains("conclusive"), "alone it proves nothing: {:?}", r.failure_reasons());
    assert!(r.format_summary().contains("root table 1 entry 3 (Uav)"));
}

#[test]
fn repeats_that_differ_are_unstable_and_any_other_doubt_is_a_failure() {
    let out = || vec![buffer(KEY, &[5])];
    let with = |edit: fn(&mut CaseExecutionResult)| {
        let mut all = runs([out(), out(), out()]);
        let Some(TargetRun::Executed { result, .. }) = all.get_mut(&TargetId::RadvW32) else { panic!("an executed run") };
        result.repeats_matched = false;
        edit(result);
        judge("u", &native(out()), &all)
    };
    let unstable = with(|_| ());
    assert_eq!((unstable.verdict, unstable.v2_strict_verdict), (OracleVerdict::V2Unstable, Some(CaseDiffVerdict::Failed)));
    assert_eq!(with(|r| r.faults_zero = false).verdict, OracleVerdict::V2Failed);
    assert_eq!(with(|r| r.loop_report_zero = false).verdict, OracleVerdict::V2Failed);
    let good = buffer_case("good", &[1], [&[1]; 3]);
    let r = report([2, 2, 2], vec![good, unstable.clone()]).unwrap();
    assert_eq!(r.failure_reasons(), ["1 v2_unstable case(s)"], "native repeated itself, so v2 alone is in doubt");
    assert!(r.format_summary().contains(r#"repeats differ on ["radv_w32"]"#));
    let mut all = runs([out(), out(), out()]);
    let Some(TargetRun::Executed { result, .. }) = all.get_mut(&TargetId::RadvW32) else { panic!("an executed run") };
    result.repeats_matched = false;
    let both = judge("b", &NativeOutcome::Executed { outputs: out(), stable: false }, &all);
    assert_eq!(both.verdict, OracleVerdict::NativeUnstable, "the guest itself depends on execution order");
    assert!(report([1, 1, 1], vec![unstable]).unwrap().has_failures(), "it is no pass");
}

#[test]
fn a_translation_failure_fails_the_run_and_has_its_own_count() {
    let failed = skipped("t", SkipReason::TranslationFailed("case t on radv_w64: attestation".into()));
    assert_eq!(failed.verdict, OracleVerdict::TranslationFailed);
    let cases = || vec![buffer_case("a", &[1], [&[1]; 3]), skipped("n", SkipReason::NotAdmitted("x".into())), failed.clone()];
    let r = report([5, 3, 1], cases()).unwrap();
    assert_eq!((r.executed, r.skipped, r.translation_failed, r.skip_counts.get("translation_failed")), (1, 1, 1, None));
    assert_eq!(r.failure_reasons(), ["1 translation_failed case(s)"]);
    assert!(r.format_summary().contains("translation_failed t: case t on radv_w64: attestation"));
    assert!(report([5, 3, 2], cases()).is_err(), "the failure is not eligible");

    let good = || report([1, 1, 1], vec![buffer_case("a", &[1], [&[1]; 3])]).unwrap();
    let unknown = good().with_unattributed_hard_failures(vec!["blob read failed".into()]);
    assert!(!good().has_failures() && unknown.has_failures());
    let unplanned = skipped("p", SkipReason::ReplayPlan("radv_w64: x".into()));
    assert!(report([2, 2, 2], vec![buffer_case("a", &[1], [&[1]; 3]), unplanned]).unwrap().has_failures());
}

#[test]
fn missing_or_mis_sized_initial_bytes_fail_the_case() {
    let out = || vec![buffer(KEY, &[5])];
    let v2 = runs([out(), out(), out()]);
    for (initial, want) in [(BTreeMap::new(), "no initial bytes"), (BTreeMap::from([(KEY.to_owned(), vec![0; 8])]), "8 initial bytes")] {
        let c = build_case(CaseId("i".into()), 1, "Dispatch".into(), &native(out()), &CaseInputs { initial, ..CaseInputs::default() }, &v2);
        assert_eq!(c.verdict, OracleVerdict::NativeFailed);
        assert!(c.native_error.unwrap().contains(want));
    }
}

#[test]
fn shape_mismatch_diverges_without_word_classes() {
    let c = buffer_case("a", &[1, 2], [&[1]; 3]);
    assert_eq!(c.verdict, OracleVerdict::V2VsNativeDivergent);
    let o = &c.native_vs[&TargetId::RadvW32].outputs[0];
    assert!(o.buffer.is_none() && o.strict.failures[0].contains("shape"));
    assert!(report([1, 1, 1], vec![c]).unwrap().format_summary().contains("shape"));
}

#[test]
fn report_counts_skips_by_reason_and_round_trips() {
    let r = report(
        [20, 4, 3],
        vec![
            buffer_case("a", &[1], [&[1]; 3]),
            skipped("b", SkipReason::NotAdmitted("no blobs: x".into())),
            skipped("c", SkipReason::Dispatch("indirect".into())),
            skipped("d", SkipReason::Dispatch("zero groups".into())),
        ],
    )
    .unwrap();
    assert_eq!((r.executed, r.skipped, r.native_failed, r.distinct_shaders_executed.len()), (1, 3, 0, 1));
    assert_eq!(r.skip_counts, BTreeMap::from([("dispatch".to_owned(), 2), ("not_admitted".to_owned(), 1)]));
    assert_eq!(r.cases[1].skip.as_ref().unwrap().detail, "no blobs: x");
    assert!(!r.has_failures(), "{:?}", r.failure_reasons());
    let s = r.format_summary();
    for want in ["total=20 compute=4 eligible=3", "executed=1/4 skipped=3", "skipped dispatch: 2", "  d: zero groups"] {
        assert!(s.contains(want), "missing {want:?} in\n{s}");
    }
    let back: OracleReport = serde_json::from_str(&r.to_json().unwrap()).unwrap();
    assert_eq!(back, r);
}

#[test]
fn constructor_refuses_denominators_that_do_not_sum() {
    let cases = || vec![buffer_case("a", &[1], [&[1]; 3]), skipped("b", SkipReason::NotAdmitted("x".into()))];
    assert!(report([5, 2, 1], cases()).is_ok());
    for (totals, want) in [
        ([5, 3, 2], "!= total_compute 3"),
        ([5, 1, 0], "!= total_compute 1"),
        ([5, 2, 2], "eligible 2 + not_admitted 1"),
        ([1, 2, 1], "> total_samples 1"),
    ] {
        let e = report(totals, cases()).unwrap_err();
        assert!(e.contains(want), "{e}");
    }
    let twice = vec![buffer_case("a", &[1], [&[1]; 3]), buffer_case("a", &[1], [&[1]; 3])];
    assert!(report([2, 2, 2], twice).unwrap_err().contains("recorded twice"));
    let mut unexplained = cases();
    unexplained[1].skip = None;
    assert!(report([5, 2, 2], unexplained).is_err());
}

#[test]
fn tampered_counts_and_empty_runs_are_failures() {
    let good = report([1, 1, 1], vec![buffer_case("a", &[1], [&[1]; 3])]).unwrap();
    assert!(!good.has_failures());
    let stop = Stop { tier: OracleTier::Untouched, after: "b: hang".into() };
    let stopped = good.clone().with_native_run("Checked".into(), Some(stop));
    assert_eq!(stopped.failure_reasons(), ["native submission ended after b: hang"]);
    let mut tampered = good.clone();
    tampered.verdict_counts.insert(OracleVerdict::Inert, 1);
    assert!(tampered.failure_reasons().iter().any(|r| r.contains("do not tally")));
    let mut hidden = good;
    hidden.cases[0].verdict = OracleVerdict::V2VsNativeDivergent;
    assert!(hidden.denominator_errors().iter().any(|r| r.contains("divergent")));
    for (totals, cases) in [([3, 0, 0], vec![]), ([3, 1, 1], vec![skipped("s", SkipReason::Dispatch("x".into()))])] {
        assert!(report(totals, cases).unwrap().failure_reasons().contains(&"zero cases executed natively".to_owned()));
    }
}

#[test]
fn verdict_names_match_serde_and_cover_all() {
    let names: BTreeSet<&str> = OracleVerdict::ALL.into_iter().map(OracleVerdict::as_str).collect();
    assert_eq!(names.len(), OracleVerdict::ALL.len());
    for v in OracleVerdict::ALL {
        assert_eq!(serde_json::to_string(&v).unwrap(), format!("\"{}\"", v.as_str()));
    }
}

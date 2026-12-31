use std::collections::BTreeSet;

use ash::vk;

use super::super::super::types::{AdmissionSummaryManifest, CaseExecutionResult, REQUIRED_TARGETS, StageCombo, TargetId};
use super::super::{
    CaseDiffEntry, OutputClass, PinnedCaptureDigest, PinnedDiffExpectation, SweepCaptureInfo, TargetRun, TypedOutput, build_case_diff_entry,
};
use super::*;

pub const CS0: &str = "cap0:cs.0000000000000010#0";
pub const CS1: &str = "cap0:cs.0000000000000010#1";

/// One case whose targets write `values` and report `changed`, both in `REQUIRED_TARGETS` order.
pub fn case(id: &str, values: [f32; 3], changed: [bool; 3], clean: bool) -> CaseDiffEntry {
    let runs: BTreeMap<TargetId, TargetRun> = REQUIRED_TARGETS
        .into_iter()
        .zip(values.into_iter().zip(changed))
        .map(|(target, (value, changed))| {
            let result = CaseExecutionResult {
                case_id: CaseId(id.into()),
                target,
                stage_waves: BTreeMap::new(),
                output_blake3: format!("{value}"),
                total_output_bytes: 4,
                changed_from_baseline: changed,
                repeats_matched: true,
                loop_report_zero: true,
                faults_zero: clean,
                loop_report_instrumented: true,
                recorded: None,
            };
            let output = TypedOutput {
                key: "rt0".into(),
                class: OutputClass::ColorAttachment,
                format: vk::Format::R32_SFLOAT,
                aspect: vk::ImageAspectFlags::COLOR,
                bytes: value.to_le_bytes().to_vec(),
            };
            (target, TargetRun::Executed { result, outputs: vec![output] })
        })
        .collect();
    build_case_diff_entry(CaseId(id.into()), StageCombo::Compute, "Dispatch".into(), &runs)
}

pub fn exact(id: &str) -> CaseDiffEntry {
    case(id, [1.0; 3], [true; 3], true)
}

pub fn inert(id: &str) -> CaseDiffEntry {
    case(id, [1.0; 3], [false; 3], true)
}

/// A pinned sweep that admitted exactly `cases` and excluded `excluded`.
pub fn sweep(cases: Vec<CaseDiffEntry>, excluded: &[(ExclusionReason, usize)]) -> DiffSweepReport {
    let excluded_by_reason: BTreeMap<ExclusionReason, usize> = excluded.iter().copied().collect();
    let summary = AdmissionSummaryManifest {
        total_samples: cases.len() + excluded_by_reason.values().sum::<usize>(),
        admitted_by_stage_combo: BTreeMap::from([(StageCombo::Compute, cases.len())]),
        excluded_by_reason,
    };
    let capture = SweepCaptureInfo { tag: "cap0".into(), path: "a.veprof".into(), byte_len: 10, sha256: "00".repeat(32), samples: 5, blobs: 1 };
    DiffSweepReport::new(vec![capture], "11".repeat(32), "22".repeat(32), BTreeMap::new(), summary, Vec::new(), cases)
        .with_run_context(true, Vec::new())
}

/// The pin `report` satisfies, requiring every case it ran.
fn pin(report: &DiffSweepReport) -> PinnedDiffExpectation {
    PinnedDiffExpectation {
        pinned_captures: BTreeMap::from([("cap0".into(), PinnedCaptureDigest { byte_len: 10, sha256: "00".repeat(32) })]),
        expected_shader_catalog_sha256: "11".repeat(32),
        expected_pipeline_catalog_sha256: "22".repeat(32),
        expected_total_samples: report.admission_summary.total_samples,
        required_cases_by_kind: BTreeMap::from([(
            StageCombo::Compute,
            report.cases.iter().map(|c| c.case_id.clone()).collect::<BTreeSet<_>>(),
        )]),
    }
}

/// The failures of `report`, which must not depend on whether the run is pinned.
fn failures(report: &DiffSweepReport) -> Vec<String> {
    let pinned = report.failure_reasons(Some(&pin(report)));
    let unpinned = report.clone().with_run_context(false, report.only_filters.clone()).failure_reasons(None);
    assert_eq!(pinned, unpinned);
    pinned
}

#[test]
fn an_undeclared_exclusion_fails_pinned_and_unpinned_sweeps() {
    assert_eq!(failures(&sweep(vec![exact(CS0)], &[])), Vec::<String>::new());
    let one = sweep(vec![exact(CS0)], &[(ExclusionReason::UnprovenBufferShift, 1)]);
    assert_eq!(failures(&one), ["exclusion budget exceeded for unproven_buffer_shift: 1 > budget 0"]);
}

#[test]
fn a_declared_budget_passes_at_n_and_fails_at_n_plus_one() {
    let budget = ExclusionBudget::parse("truncated_by_pass_cap=3").unwrap();
    let with = |n| sweep(vec![exact(CS0)], &[(ExclusionReason::TruncatedByPassCap, n)]).with_exclusion_budget(budget.clone());
    assert_eq!(failures(&with(3)), Vec::<String>::new());
    assert_eq!(failures(&with(4)), ["exclusion budget exceeded for truncated_by_pass_cap: 4 > budget 3"]);
    let other = sweep(vec![exact(CS0)], &[(ExclusionReason::HasUnsupportedBindings, 1)]).with_exclusion_budget(budget.clone());
    assert_eq!(failures(&other), ["exclusion budget exceeded for has_unsupported_bindings: 1 > budget 0"]);

    let json = with(3).to_json().unwrap();
    let back: DiffSweepReport = serde_json::from_str(&json).unwrap();
    assert_eq!(back.exclusion_budget, budget);
}

#[test]
fn the_summary_lists_admitted_and_exclusions_largest_first() {
    let report = sweep(vec![exact(CS0)], &[(ExclusionReason::TruncatedByPassCap, 2), (ExclusionReason::UnprovenBufferShift, 7)])
        .with_exclusion_budget(ExclusionBudget::parse("truncated_by_pass_cap=2").unwrap());
    let text = report.format_summary();
    assert!(text.contains("admitted 1/10"), "{text}");
    let at = |needle: &str| text.find(needle).unwrap_or_else(|| panic!("{needle}: {text}"));
    assert!(at("excluded unproven_buffer_shift: 7 (budget 0)") < at("excluded truncated_by_pass_cap: 2 (budget 2)"), "{text}");
    assert!(text.contains("declared exclusion budget: {\"truncated_by_pass_cap\":2}"), "{text}");
}

#[test]
fn a_filtered_run_answers_only_for_the_excluded_samples_it_names() {
    let filtered = sweep(vec![exact(CS0)], &[(ExclusionReason::TruncatedByPassCap, 2)]).with_run_context(false, vec![CS0.into()]);
    let unchecked = filtered.failure_reasons(None);
    assert!(unchecked.len() == 1 && unchecked[0].contains("never checked"), "{unchecked:?}");

    let outside = filtered.clone().with_only_excluded_matches(BTreeMap::new());
    assert_eq!(outside.failure_reasons(None), Vec::<String>::new());
    assert!(outside.format_summary().contains("excluded truncated_by_pass_cap: 2"), "exclusions outside the filter stay visible");

    let inside = filtered
        .with_only_excluded_matches(BTreeMap::from([(ExclusionReason::TruncatedByPassCap, vec![CaseId(CS1.into())])]))
        .with_exclusion_budget(ExclusionBudget::parse("truncated_by_pass_cap=2").unwrap());
    let errs = inside.failure_reasons(None);
    assert!(errs.len() == 1 && errs[0].contains("1 sample(s) excluded for truncated_by_pass_cap") && errs[0].contains(CS1), "{errs:?}");
}

#[test]
fn only_a_clean_agreeing_case_that_no_target_changed_is_inert() {
    assert_eq!(inert(CS0).verdict, CaseDiffVerdict::Inert);
    assert_eq!(case(CS0, [1.0, 1.00001, 1.0], [false; 3], true).verdict, CaseDiffVerdict::Inert);
    assert_eq!(case(CS0, [1.0, 1.5, 1.0], [false; 3], true).verdict, CaseDiffVerdict::Divergent);
    assert_eq!(case(CS0, [1.0; 3], [false; 3], false).verdict, CaseDiffVerdict::Failed);
    for changed in [[true, false, false], [false, true, false], [false, false, true], [true, true, false]] {
        assert_eq!(case(CS0, [1.0; 3], changed, true).verdict, CaseDiffVerdict::ExactMatch, "{changed:?}");
        assert_eq!(case(CS0, [1.0, 1.00001, 1.0], changed, true).verdict, CaseDiffVerdict::WithinTolerance, "{changed:?}");
    }
}

#[test]
fn an_inert_case_is_tallied_apart_and_fails_where_a_pin_requires_it() {
    let mixed = sweep(vec![exact(CS0), inert(CS1)], &[]);
    assert_eq!((mixed.exact_match_cases, mixed.within_tolerance_cases, mixed.inert_cases), (1, 0, 1));
    assert_eq!(mixed.clone().with_run_context(false, Vec::new()).failure_reasons(None), Vec::<String>::new());
    assert_eq!(mixed.failure_reasons(Some(&pin(&mixed))), [format!("required compute case {CS1} did not pass (verdict Inert)")]);
    let text = mixed.format_summary();
    assert!(text.contains("exact_match=1 within_tolerance=0 inert=1") && text.contains(&format!("inert: {CS1}")), "{text}");
    assert!(mixed.to_json().unwrap().contains("\"verdict\": \"inert\""));

    let mut hidden = mixed;
    hidden.inert_cases = 0;
    assert!(hidden.failure_reasons(None).iter().any(|e| e.contains("tallies do not match")));
}

#[test]
fn an_all_inert_sweep_fails() {
    let all = sweep(vec![inert(CS0), inert(CS1)], &[]);
    let want = "all 2 executed case(s) are inert: no target changed any output";
    assert_eq!(all.clone().with_run_context(false, Vec::new()).failure_reasons(None), [want]);
    assert!(all.failure_reasons(Some(&pin(&all))).iter().any(|e| e == want));
    let filtered = all.with_run_context(false, vec!["compute".into()]).with_only_excluded_matches(BTreeMap::new());
    assert_eq!(filtered.failure_reasons(None), [want]);
}

#[test]
fn a_case_whose_loops_nobody_watched_has_no_clean_verdict() {
    let unwatched = |values: [f32; 3], changed: bool, clean: bool| {
        let runs = REQUIRED_TARGETS.into_iter().zip(values).map(|(target, value)| {
            let result = CaseExecutionResult {
                case_id: CaseId(CS0.into()),
                target,
                stage_waves: BTreeMap::new(),
                output_blake3: format!("{value}"),
                total_output_bytes: 4,
                changed_from_baseline: changed,
                repeats_matched: true,
                loop_report_zero: true,
                faults_zero: clean,
                loop_report_instrumented: target != TargetId::RadvW32,
                recorded: None,
            };
            let output = TypedOutput { key: "rt0".into(), class: OutputClass::ColorAttachment, format: vk::Format::R32_SFLOAT, aspect: vk::ImageAspectFlags::COLOR, bytes: value.to_le_bytes().to_vec() };
            (target, TargetRun::Executed { result, outputs: vec![output] })
        });
        build_case_diff_entry(CaseId(CS0.into()), StageCombo::Compute, "Dispatch".into(), &runs.collect())
    };
    for (values, changed) in [([1.0; 3], true), ([1.0, 1.00001, 1.0], true), ([1.0; 3], false)] {
        assert_eq!(unwatched(values, changed, true).verdict, CaseDiffVerdict::LoopsNotWatched, "{values:?} {changed}");
    }
    assert_eq!(unwatched([1.0, 1.5, 1.0], true, true).verdict, CaseDiffVerdict::Divergent, "a difference is said first");
    assert_eq!(unwatched([1.0; 3], true, false).verdict, CaseDiffVerdict::Failed);
    let report = sweep(vec![unwatched([1.0; 3], true, true)], &[]);
    assert_eq!((report.loops_not_watched_cases, report.exact_match_cases), (1, 0));
    assert!(report.failure_reasons(None).iter().any(|why| why.starts_with("loops not watched in 1 case(s)")));
    assert!(report.format_summary().contains("loops_not_watched=1"));
}

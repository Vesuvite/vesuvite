use super::super::bind::BindingNotes;
use super::super::plan_report::PlanReport;
use super::super::report::tests::{buffer_case, judge, native, report, report_with, runs, skipped};
use super::super::report::{NativeOutcome, OracleReport, OracleTotals};
use super::*;

fn opcode(name: &str) -> SkipReason {
    SkipReason::UnsupportedOpcode(format!("{name} at 0x40: removed in RDNA2/gfx1036"))
}

fn stats(mad: usize) -> Option<RewriteStats> {
    Some(RewriteStats { v_mad_f32: mad, v_mac_f32: 2, v_madak_f32: 1, scratch_vgpr: Some(9), stub_bytes: 28 * (mad + 3) })
}

fn bound(case: OracleCase) -> RewrittenCase {
    RewrittenCase { rewrite: stats(4), case: OracleCase { binding: Some(BindingNotes::default()), ..case } }
}

fn refused(id: &str, reason: SkipReason) -> RewrittenCase {
    RewrittenCase { rewrite: None, case: skipped(id, reason) }
}

fn too_slow(id: &str) -> RewrittenCase {
    bound(skipped(id, SkipReason::TooSlow("GPU time 126ms".into())))
}

fn exact(id: &str) -> RewrittenCase {
    bound(buffer_case(id, &[7], [&[7]; 3]))
}

fn within(id: &str) -> RewrittenCase {
    let one = 1f32.to_bits();
    bound(buffer_case(id, &[one, 9], [&[one + 3, 9], &[one, 9], &[one + 1, 9]]))
}

fn divergent(id: &str) -> RewrittenCase {
    let two = 2f32.to_bits();
    bound(buffer_case(id, &[two, 41], [&[two + 500_000, 42]; 3]))
}

/// One comparable case and four candidates, among cases that are none.
fn untouched() -> Vec<OracleCase> {
    let mut cases = vec![
        buffer_case("cap0:cs.a#0", &[1], [&[1]; 3]),
        skipped("cap0:cs.f#0", opcode("image_bvh_intersect_ray")),
        skipped("cap0:cs.g#0", opcode("v_mad_legacy_f32")),
        skipped("cap0:cs.h#0", SkipReason::ForbiddenInstruction("v_mad_f32 at 0x40: x".into())),
    ];
    let opcodes = ["v_mad_f32", "v_mac_f32", "v_madak_f32", "v_mad_f32"];
    cases.extend(opcodes.iter().zip(["b", "c", "d", "e"]).map(|(op, id)| skipped(&format!("cap0:cs.{id}#0"), opcode(op))));
    cases
}

fn tiered(rewritten: Vec<RewrittenCase>) -> Result<OracleReport, String> {
    report_with([20, 8, 8], untouched(), rewritten)
}

fn four(b: RewrittenCase) -> Vec<RewrittenCase> {
    assert_eq!(b.case.case_id.0, "cap0:cs.b#0");
    vec![b, within("cap0:cs.c#0"), refused("cap0:cs.d#0", SkipReason::MadRewrite("v_madak_f32 at 0x40: SDWA".into())), too_slow("cap0:cs.e#0")]
}

fn json(r: &OracleReport) -> serde_json::Map<String, serde_json::Value> {
    serde_json::from_str(&r.to_json().unwrap()).unwrap()
}

#[test]
fn the_three_unsupported_opcodes_alone_make_a_candidate() {
    let picked: Vec<_> = untouched().iter().filter(|c| c.skip.as_ref().is_some_and(is_candidate)).map(|c| c.case_id.0.clone()).collect();
    assert_eq!(picked, ["cap0:cs.b#0", "cap0:cs.c#0", "cap0:cs.d#0", "cap0:cs.e#0"]);
    for tier in [OracleTier::Untouched, OracleTier::RewrittenMad] {
        assert_eq!(serde_json::to_string(&tier).unwrap(), format!("\"{}\"", tier.as_str()));
    }
}

#[test]
fn every_candidate_ends_in_one_bucket_and_the_report_round_trips() {
    let r = tiered(four(exact("cap0:cs.b#0"))).unwrap();
    let t = &r.rewritten_mad;
    assert_eq!((t.candidates, t.rewritten, t.bound, t.executed, t.skipped, t.native_failed), (4, 3, 3, 2, 2, 0));
    assert_eq!((t.exact_match, t.within_tolerance, t.divergent), (1, 1, 0));
    assert_eq!(t.skip_counts, BTreeMap::from([("mad_rewrite".to_owned(), 1), ("too_slow".to_owned(), 1)]));
    assert_eq!((t.distinct_shaders.len(), t.distinct_shaders_executed.len()), (1, 1));
    assert_eq!(r.failure_reasons(), Vec::<String>::new());
    let section = &json(&r)["rewritten_mad"];
    assert_eq!(section["tier"], "rewritten_mad");
    assert!(section["label"].as_str().unwrap().contains("not untouched silicon truth"));
    assert_eq!(section["cases"][0]["rewrite"]["v_mad_f32"], 4);
    let back: OracleReport = serde_json::from_str(&r.to_json().unwrap()).unwrap();
    assert_eq!(back, r);
    assert!(back.denominator_errors().is_empty());
}

#[test]
fn the_untouched_tier_reads_the_same_whatever_the_rewritten_one_found() {
    let failed = |id: &str| bound(judge(id, &NativeOutcome::Failed("hang".into()), &runs([vec![], vec![], vec![]])));
    let reports = [exact("cap0:cs.b#0"), divergent("cap0:cs.b#0"), failed("cap0:cs.b#0")].map(|b| tiered(four(b)).unwrap());
    let untouched_part = |r: &OracleReport| {
        let mut fields = json(r);
        assert!(fields.remove("rewritten_mad").is_some());
        let summary = r.format_summary();
        let (before, _) = summary.split_once("\n=== tier rewritten_mad: BINARY-REWRITTEN").expect("a heading of its own");
        (fields, before.to_owned())
    };
    assert_eq!(untouched_part(&reports[0]), untouched_part(&reports[1]));
    assert_eq!(untouched_part(&reports[0]), untouched_part(&reports[2]));
    let r = &reports[1];
    assert_eq!((r.executed, r.skipped, r.native_failed, r.divergent_cases.len()), (1, 7, 0, 0));
    assert_eq!(r.skip_counts["gfx1036_unsupported_opcode"], 6);
    assert_eq!(r.refused_opcodes["gfx1036_unsupported_opcode"]["v_mad_f32"], 2);
    assert_eq!(r.verdict_counts[&OracleVerdict::V2VsNativeDivergent], 0);
}

#[test]
fn a_tier_that_is_not_exactly_the_candidates_is_refused() {
    let b = || exact("cap0:cs.b#0");
    let edited = |edit: fn(&mut Vec<RewrittenCase>)| {
        let mut cases = four(b());
        edit(&mut cases);
        tiered(cases).unwrap_err()
    };
    let refusals = [
        (edited(|c| drop(c.pop())), "untouched candidate cap0:cs.e#0 is missing"),
        (edited(|c| c.push(c[0].clone())), "recorded twice"),
        (edited(|c| c.push(exact("cap0:cs.a#0"))), "no untouched candidate"),
        (edited(|c| c.push(exact("cap0:cs.f#0"))), "no untouched candidate"),
        (edited(|c| c[0].case.shader_hash = "00".into()), "no untouched candidate"),
        (edited(|c| c[0].rewrite = None), "bound without a rewrite"),
        (edited(|c| c[0].rewrite = Some(RewriteStats::default())), "no rewritten instruction"),
        (edited(|c| c[0].case.binding = None), "neither bound nor skipped"),
        (edited(|c| c[2].case.verdict = OracleVerdict::TranslationFailed), "!= candidates 4"),
        (edited(|c| c[0].case.verdict = OracleVerdict::Skipped), "is skipped with skip record None"),
    ];
    for (error, want) in refusals {
        assert!(error.contains(want) && error.contains("rewritten_mad: "), "{want:?} not in {error}");
    }
}

#[test]
fn tampered_tier_counts_are_caught() {
    let good = tiered(four(exact("cap0:cs.b#0"))).unwrap();
    let edits: [fn(&mut RewrittenReport); 16] = [
        |t| t.tier = OracleTier::Untouched,
        |t| t.label = "native".into(),
        |t| t.candidates += 1,
        |t| t.rewritten += 1,
        |t| t.bound += 1,
        |t| t.executed += 1,
        |t| t.skipped -= 1,
        |t| t.native_failed += 1,
        |t| t.exact_match += 1,
        |t| t.within_tolerance -= 1,
        |t| t.divergent += 1,
        |t| t.skip_counts.clear(),
        |t| *t.verdict_counts.get_mut(&OracleVerdict::Inert).unwrap() += 1,
        |t| t.distinct_shaders_executed.clear(),
        |t| t.cases[0].case.verdict = OracleVerdict::V2VsNativeDivergent,
        |t| drop(t.cases.pop()),
    ];
    for (i, edit) in edits.into_iter().enumerate() {
        let mut r = good.clone();
        edit(&mut r.rewritten_mad);
        let errors = r.denominator_errors();
        assert!(!errors.is_empty() && errors.iter().all(|e| e.starts_with("rewritten_mad: ")), "edit {i}: {errors:?}");
        assert!(r.has_failures(), "edit {i}");
    }
}

#[test]
fn each_failure_of_the_tier_fails_the_run_under_its_own_prefix() {
    let id = "cap0:cs.b#0";
    let failed = NativeOutcome::Failed("hang".into());
    let v2_failed = judge(id, &native(vec![]), &BTreeMap::new());
    let cases = [
        (divergent(id), "rewritten_mad: 1 v2_vs_native_divergent case(s)"),
        (bound(buffer_case(id, &[5], [&[6], &[5], &[5]])), "rewritten_mad: 1 native_and_v2_split case(s)"),
        (bound(v2_failed), "rewritten_mad: 1 v2_failed case(s)"),
        (bound(judge(id, &failed, &BTreeMap::new())), "rewritten_mad: 1 native_failed case(s)"),
        (RewrittenCase { rewrite: stats(1), ..refused(id, SkipReason::ReplayPlan("x".into())) }, "rewritten_mad: 1 admitted case(s) without a replay plan"),
    ];
    for (b, want) in cases {
        assert_eq!(tiered(four(b)).unwrap().failure_reasons(), [want]);
    }
    let good = || tiered(four(exact(id))).unwrap();
    let stop = |tier| Some(Stop { tier, after: "x: hang".into() });
    let stopped = |tier| good().with_native_run("Checked".into(), stop(tier)).failure_reasons();
    assert_eq!(stopped(OracleTier::RewrittenMad), ["rewritten_mad: native submission ended after x: hang"]);
    assert_eq!(stopped(OracleTier::Untouched), ["native submission ended after x: hang"]);
    let nothing = "bcde".chars().map(|c| too_slow(&format!("cap0:cs.{c}#0"))).collect();
    assert_eq!(tiered(nothing).unwrap().failure_reasons(), ["rewritten_mad: zero cases executed natively"]);
}

#[test]
fn a_run_without_a_candidate_passes_and_says_zero() {
    let r = report([1, 1, 1], vec![buffer_case("a", &[1], [&[1]; 3])]).unwrap();
    assert!(!r.has_failures(), "{:?}", r.failure_reasons());
    let s = r.format_summary();
    assert!(s.contains("=== tier rewritten_mad: ") && s.contains("candidates=0 rewritten=0 bound=0 executed=0"), "{s}");
    assert!(!s.contains("native_rewritten_mad"), "{s}");
}

#[test]
fn the_summary_shows_one_row_per_candidate_and_the_coverage_it_adds() {
    let summary = tiered(four(divergent("cap0:cs.b#0"))).unwrap().format_summary();
    println!("{summary}");
    let (_, tier) = summary.split_once("\n=== tier rewritten_mad: ").unwrap();
    let row = |id: &str| {
        let line = tier.lines().find(|l| l.trim_start().starts_with(id) && l.contains(" | ")).unwrap_or_else(|| panic!("no row {id} in\n{tier}"));
        line.split('|').map(str::trim).collect::<Vec<_>>()
    };
    assert_eq!(row("case"), ["case", "shader", "rewritten ops", "verdict", "vs rtx4090_w32", "vs radv_w64", "vs radv_w32"]);
    let bad = "DIVERGENT, 500000 ulp, 2 divergent word(s)";
    assert_eq!(row("cap0:cs.b#0"), ["cap0:cs.b#0", "0000000000000010", "mad=4 mac=2 madak=1", "v2_vs_native_divergent", bad, bad, bad]);
    assert_eq!(row("cap0:cs.c#0")[3..], ["within_tolerance", "within, 3 ulp", "exact", "within, 1 ulp"]);
    assert_eq!(row("cap0:cs.d#0")[2..], ["none", "skipped: mad_rewrite", "-", "-", "-"]);
    assert_eq!(row("cap0:cs.e#0")[2..4], ["mad=4 mac=2 madak=1", "skipped: too_slow"]);
    for want in [
        "V2_VS_NATIVE_DIVERGENT cap0:cs.b#0",
        "native_rewritten_mad agrees with []",
        "native_rewritten_mad vs rtx4090_w32: Divergent",
        "+0x4: native_rewritten_mad=0x00000029",
        "coverage before, tier untouched:     executed=1 conclusive=1 shaders=1 of 8 compute cases",
        "coverage after, tier rewritten_mad: executed=2 conclusive=2 shaders=1 on top, so 3 of 8 compute cases and 1 shaders ran in some tier",
        "FAILURE: rewritten_mad: 1 v2_vs_native_divergent case(s)",
    ] {
        assert!(tier.contains(want), "missing {want:?} in\n{tier}");
    }
}

#[test]
fn image_and_missing_write_differences_reach_the_table() {
    let compared = |a: &[u32], b: &[u32]| buffer_case("x", a, [b; 3]).native_vs[&REQUIRED_TARGETS[0]].clone();
    let mut c = compared(&[1f32.to_bits()], &[2]);
    c.outputs[0].buffer = None;
    (c.outputs[0].strict.max_rel_err, c.outputs[0].strict.max_lsb_err) = (0.25, 3);
    assert_eq!(agreement_cell(&c), "DIVERGENT, rel 2.5e-1, 3 lsb");
    let unwritten = compared(&[0xa5a5_a5a5], &[7]);
    assert_eq!(agreement_cell(&unwritten), "DIVERGENT, 1 divergent word(s), 1 one-sided write(s)");
    c.structural_failures = vec!["keys differ".into()];
    c.outputs.clear();
    assert_eq!(agreement_cell(&c), "DIVERGENT, other outputs");
}

#[test]
fn a_plan_holds_every_candidate_of_its_untouched_cases() {
    let planned = |id: &str, skip: Option<SkipReason>| PlannedCase {
        case_id: CaseId(id.into()),
        shader_hash: id.into(),
        dispatch_kind: "Dispatch".into(),
        groups: Vec::new(),
        binding: skip.is_none().then(BindingNotes::default),
        skip: skip.as_ref().map(SkipRecord::of),
    };
    let untouched = [planned("a", None), planned("b", Some(opcode("v_mad_f32"))), planned("c", Some(opcode("v_mac_f32"))), planned("d", Some(opcode("s_dcache_wb")))];
    let good = || {
        let refused = PlannedRewrite { rewrite: None, case: planned("c", Some(SkipReason::MadRewrite("SDWA".into()))) };
        vec![PlannedRewrite { rewrite: stats(4), case: planned("b", None) }, refused]
    };
    let new = |rewritten| {
        let totals = OracleTotals { total_samples: 4, total_compute: 4, eligible: 4 };
        PlanReport::new(Vec::new(), "cafe".into(), Vec::new(), totals, untouched.to_vec(), rewritten)
    };
    let r = new(good()).unwrap();
    let t = &r.rewritten_mad;
    assert_eq!((r.bindable, t.candidates, t.rewritten, t.bindable), (1, 2, 1, 1));
    assert_eq!((t.distinct_shaders.len(), t.distinct_bindable_shaders.len(), t.skip_counts["mad_rewrite"]), (2, 1, 1));
    assert!(r.failure_reasons().is_empty());
    let s = r.format_summary();
    assert!(s.contains("candidate b shader=b rewritten ops: mad=4 mac=2 madak=1") && s.contains("BINARY-REWRITTEN"), "{s}");
    let back: PlanReport = serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
    assert_eq!(back, r);

    let mut unplanned = good();
    unplanned[1].case = planned("c", Some(SkipReason::ReplayPlan("x".into())));
    assert_eq!(new(unplanned).unwrap().failure_reasons(), ["rewritten_mad: 1 replay_plan case(s)"]);
    let edits: [fn(&mut Vec<PlannedRewrite>); 4] =
        [|c| drop(c.pop()), |c| c.push(c[0].clone()), |c| c[0].case.case_id = CaseId("a".into()), |c| c[0].rewrite = None];
    for (i, edit) in edits.into_iter().enumerate() {
        let mut cases = good();
        edit(&mut cases);
        assert!(new(cases).unwrap_err().starts_with("rewritten_mad: "), "edit {i}");
    }
}

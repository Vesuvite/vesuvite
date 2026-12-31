use super::super::super::types::ExclusionReason;
use super::super::coverage::tests::{CS0, CS1, case, exact, inert, sweep};
use super::*;

/// `case` as a program with a loop ends without its report.
fn unwatched(case: CaseDiffEntry) -> CaseDiffEntry {
    CaseDiffEntry { verdict: CaseDiffVerdict::LoopsNotWatched, ..case }
}

fn first(cases: Vec<CaseDiffEntry>) -> DiffSweepReport {
    let mut report = sweep(cases, &[]);
    // As the sweep itself writes it.
    report.apply_cert_verdict(None);
    report
}

fn second(cases: Vec<CaseDiffEntry>) -> DiffSweepReport {
    first(cases).with_watched_loops(true)
}

fn red(a: &DiffSweepReport, b: &DiffSweepReport, why: &str) {
    let joined = join(a, b);
    assert!(joined.failures.iter().any(|f| f.contains(why)), "{why:?} in {:?}", joined.failures);
    assert!(joined.text().contains(": RED ==="));
}

#[test]
fn two_clean_turns_are_one_clean_sweep() {
    let joined = join(&first(vec![unwatched(exact(CS0)), exact(CS1)]), &second(vec![exact(CS0), exact(CS1)]));
    assert_eq!(joined, Joined { verdicts: BTreeMap::from([("ExactMatch".into(), 2)]), watched_later: 1, ..Default::default() });
    assert!(joined.text().contains(": CLEAN ==="), "{}", joined.text());
    let near = |watched| if watched { case(CS0, [1.0, 1.00001, 1.0], [true; 3], true) } else { unwatched(exact(CS0)) };
    let joined = join(&first(vec![near(false)]), &second(vec![near(true)]));
    // The watched run gave other bytes, so it says nothing of the first one's loops.
    assert!(joined.text().contains(": NOT PROVEN ===") && !joined.text().contains("CLEAN"), "{}", joined.text());
    assert_eq!((joined.failures.len(), joined.verdicts, joined.other_bytes.len(), joined.not_proven), (0, BTreeMap::from([("NotProven".into(), 1)]), 1, vec![CaseId(CS0.into())]));
}

#[test]
fn other_bytes_leave_only_loops_nobody_watched_unproven() {
    let near = case(CS0, [1.0, 1.00001, 1.0], [true; 3], true);
    let joined = join(&first(vec![exact(CS0)]), &second(vec![near.clone()]));
    assert_eq!((joined.failures.len(), joined.other_bytes.len(), joined.not_proven.len()), (0, 1, 0), "the first turn's own verdict stands");
    let far = case(CS0, [1.0, 1.5, 1.0], [true; 3], true);
    let joined = join(&first(vec![unwatched(exact(CS0))]), &second(vec![far]));
    assert!(joined.not_proven.is_empty() && joined.text().contains(": RED ==="), "a difference is said first");
    let both = join(&first(vec![unwatched(exact(CS0)), unwatched(exact(CS1))]), &second(vec![near, exact(CS1)]));
    assert_eq!(both.verdicts, BTreeMap::from([("ExactMatch".into(), 1), ("NotProven".into(), 1)]));
}

#[test]
fn a_case_missing_in_either_turn_is_red() {
    let (one, both) = (vec![exact(CS0)], vec![exact(CS0), exact(CS1)]);
    red(&first(both.clone()), &second(one.clone()), &format!("{CS1} is missing in the second turn"));
    red(&first(one.clone()), &second(both), &format!("{CS1} is missing in the first turn"));
    red(&first(one.clone()), &second(vec![exact(CS1)]), "no case is in both turns");
    red(&first(vec![exact(CS0), exact(CS0)]), &second(one), "stands there twice");
}

#[test]
fn a_red_turn_makes_both_red() {
    let far = || case(CS0, [1.0, 1.5, 1.0], [true; 3], true);
    let faulty = || case(CS0, [1.0; 3], [true; 3], false);
    for (bad, name) in [(far(), "Divergent"), (faulty(), "Failed")] {
        red(&first(vec![bad.clone()]), &second(vec![exact(CS0)]), &format!("{CS0} is {name} in the first turn"));
        red(&first(vec![unwatched(exact(CS0))]), &second(vec![bad.clone()]), &format!("{CS0} is {name} in the second turn"));
        red(&first(vec![exact(CS0)]), &second(vec![bad]), &format!("{CS0} is {name} in the second turn"));
    }
    red(&first(vec![unwatched(exact(CS0))]), &second(vec![unwatched(exact(CS0))]), "is LoopsNotWatched in the second turn");
    red(&first(vec![unwatched(inert(CS0))]), &second(vec![inert(CS0)]), "all 1 cases are inert");
    let mut hard = first(vec![exact(CS0)]);
    hard.translation_hard_failures.push("no module".into());
    red(&hard, &second(vec![exact(CS0)]), "first turn: 1 translation hard failure(s)");
    let mut noted = second(vec![exact(CS0)]);
    noted.cert_verdict_failures.push("something the run itself said".into());
    red(&first(vec![exact(CS0)]), &noted, "second turn: something the run itself said");
}

#[test]
fn only_two_turns_over_the_same_recording_are_joined() {
    let (a, b) = (first(vec![exact(CS0)]), second(vec![exact(CS0)]));
    red(&a, &a, "the second report is of a run with VSV_REPLAY_WATCH_LOOPS=0");
    red(&b, &a, "the first report is of a run with VSV_REPLAY_WATCH_LOOPS=1");
    let mut other = b.clone();
    other.captures[0].sha256 = "77".repeat(32);
    red(&a, &other, "different recordings");
    let mut other = b.clone();
    other.pipeline_catalog_sha256 = "77".repeat(32);
    red(&a, &other, "different catalogs");
    let mut other = b;
    other.admission_summary.excluded_by_reason.insert(ExclusionReason::TruncatedByPassCap, 1);
    red(&a, &other, "different admissions");
}

#[test]
fn the_reports_are_read_as_the_sweeps_write_them() {
    let folder = std::env::temp_dir().join(format!("two-turns-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let write = |name: &str, report: &DiffSweepReport| {
        let to = folder.join(name);
        std::fs::write(&to, report.to_json().unwrap()).unwrap();
        to.display().to_string()
    };
    let (a, b) = (write("a.json", &first(vec![unwatched(exact(CS0))])), write("b.json", &second(vec![exact(CS0)])));
    assert_eq!(read(&format!("{a}:{b}")).unwrap().failures, Vec::<String>::new());
    assert!(!read(&format!("{b}:{a}")).unwrap().failures.is_empty(), "the order says which is which");
    for wrong in [a.clone(), format!("{a}:"), format!("{a}:{b}:{b}"), format!("{a}:{b}x")] {
        assert!(read(&wrong).is_err(), "{wrong}");
    }
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn the_switch_is_0_or_1() {
    assert_eq!([None, Some("0"), Some("1")].map(watch_loops), [Ok(false), Ok(false), Ok(true)]);
    assert!(watch_loops(Some("yes")).is_err() && watch_loops(Some("")).is_err());
}

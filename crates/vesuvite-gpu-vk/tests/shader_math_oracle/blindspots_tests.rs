//! CPU tests of the blind-spot sweep selection.

use super::corpus_diff::blindspots::*;
use super::corpus_diff::*;

fn outcome(verdict: Verdict) -> Outcome {
    Outcome { hash: 1, offset: 0, name: String::new(), stratum: "s".into(), variant: 0, seed: 1, runs: Vec::new(), writes: String::new(), verdict, complete: Vec::new() }
}

#[test]
fn heap_direct_sweeps_need_an_observed_direct_read() {
    let exact = [outcome(Verdict::Exact)];
    assert_eq!(sweep_failures(Blindspot::HeapDirectWave64, &exact, &[], false).len(), 1, "exact outputs that no direct slot changed verify nothing direct");
    assert!(sweep_failures(Blindspot::HeapDirectWave64, &exact, &[1], false).is_empty());
    assert!(sweep_failures(Blindspot::ConsoleWave32, &exact, &[], false).is_empty());
    assert_eq!(sweep_failures(Blindspot::ConsoleWave32, &[outcome(Verdict::Incomplete("lost".into()))], &[], false).len(), 1, "an incomplete variant fails");
}

#[test]
fn direct_slots_sit_below_the_title_null_and_off_every_table() {
    let d = Layout::DIRECT;
    assert_eq!(d.heap().title, d.title_null());
    assert!(d.direct_slots().all(|s| s != NULL_SLOT && s < d.title_null() && !d.is_live(s)));
    assert_eq!(*d.direct_slots().end() + 1, d.title_null());
    assert_eq!(Layout::TABLES.direct_slots().count(), 0);
    assert_eq!((Layout::TABLES.title_null(), Layout::TABLES.first_live(), Layout::TABLES.loop_slot()), (1, 4, 3));
    assert_eq!(crate::oracle::with_translator(64, Some(d.heap()), crate::oracle::HeapLimits::current).title + 2, d.loop_slot());
}

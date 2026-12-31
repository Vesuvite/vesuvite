//! The check of late packets on top levels: what [`live_top`] gives a late packet, held against its call.

use super::*;
use crate::packets::check::late::{Late, checking, no_difference, one_difference};
use crate::packets::check::put::{How, puts};
use crate::test_child::WaitingList;

const AT: u64 = 0x6_7300_0000;

fn top(gpu: u64) -> Arc<Structure> {
    structure(true, gpu, 4096, None)
}

#[test]
fn a_top_level_built_again_in_place_is_the_one_of_the_call() {
    if !checking("rt::linux::moves::tests::check::a_top_level_built_again_in_place_is_the_one_of_the_call") {
        return;
    }
    let store = BlasStoreRef::global();
    store.insert(AT, top(0x500));
    let late = Late::call();
    store.insert(AT, top(0x500));
    assert_eq!(late.run(|| live_top(Some(AT))).ok().map(|s| s.gpu), Some(0x500));
    no_difference();
}

#[test]
fn a_top_level_that_moved_since_the_call_is_told() {
    if !checking("rt::linux::moves::tests::check::a_top_level_that_moved_since_the_call_is_told") {
        return;
    }
    let store = BlasStoreRef::global();
    store.insert(AT, top(0x500));
    let late = Late::call();
    store.insert(AT, top(0x900));
    for _ in 0..2 {
        assert_eq!(late.run(|| live_top(Some(AT))).ok().map(|s| s.gpu), Some(0x900));
    }
    one_difference("structure_at_address", &["list 7, recording 21, packet 1 (Epoch)", "at the call 0x500", "at the run 0x900", "address 0x673000000"]);
}

#[test]
fn a_top_level_that_went_since_the_call_is_told() {
    if !checking("rt::linux::moves::tests::check::a_top_level_that_went_since_the_call_is_told") {
        return;
    }
    let store = BlasStoreRef::global();
    store.insert(AT, top(0x500));
    let late = Late::call();
    drop(store.remove_range(AT, AT + 1));
    assert!(late.run(|| live_top(Some(AT))).is_err());
    one_difference("structure_at_address", &["at the call 0x500", "at the run nothing"]);
}

/// The title's build or copy in `list` of a top level where nothing was; `between` runs once the lists have run ahead of it.
fn appears<R>(list: &WaitingList, how: How, between: impl FnOnce() -> R) -> R {
    let _puts = puts(how, list.this());
    let plan = match how {
        How::Build => Plan::builds(&[build(AT, true, 8)], false, false, |_| Some(1024)),
        How::Copy => Plan::copy(AT, Some(&top(0x900)), None, 1024, false),
    };
    let planned = plan.go_ahead();
    assert!(crate::list::pending().is_none(), "every list ran ahead of it");
    let between = between();
    BlasStoreRef::global().insert(AT, top(0x500));
    planned.recorded();
    between
}

fn finds(late: &Late) {
    assert_eq!(late.run(|| live_top(Some(AT))).ok().map(|s| s.gpu), Some(0x500));
}

/// A packet of `reads` recorded between the lists' run and the top level that `builds` puts there by `how`.
fn between(reads: &WaitingList, builds: &WaitingList, how: How) -> Late {
    appears(builds, how, || {
        reads.records();
        Late::of(reads)
    })
}

fn lists() -> [WaitingList; 2] {
    [WaitingList::new(), WaitingList::new()]
}

/// So many cases are explained, and none differs.
fn is_explained(count: u32) {
    no_difference();
    let line = crate::packets::check::late::last_line().0;
    assert!(line.contains(&format!("top_level_built_at_the_address_since_its_call_and_sent_before_it={count},")), "{line}");
}

fn alone(name: &str) -> bool {
    checking(&format!("rt::linux::moves::tests::check::{name}"))
}

/// The number of the recording of `list`, as a line names it.
fn named(list: &WaitingList) -> String {
    let (_, recording) = crate::list::sheet_of(list.this()).expect("a sheet");
    format!("recording {recording}")
}

#[test]
fn a_top_level_of_an_earlier_submission_is_explained() {
    if !alone("a_top_level_of_an_earlier_submission_is_explained") {
        return;
    }
    let [reads, builds] = lists();
    let late = between(&reads, &builds, How::Build);
    WaitingList::sends(&[&builds]);
    finds(&late);
    is_explained(1);
}

#[test]
fn a_top_level_of_a_list_before_it_in_the_submission_is_explained_then() {
    if !alone("a_top_level_of_a_list_before_it_in_the_submission_is_explained_then") {
        return;
    }
    let [reads, builds] = lists();
    let late = between(&reads, &builds, How::Copy);
    finds(&late);
    is_explained(0);
    // The check runs the last one first.
    WaitingList::sends(&[&builds, &reads]);
    is_explained(1);
}

#[test]
fn a_top_level_of_a_list_behind_it_in_the_submission_differs() {
    if !alone("a_top_level_of_a_list_behind_it_in_the_submission_differs") {
        return;
    }
    let [reads, builds] = lists();
    let late = between(&reads, &builds, How::Copy);
    let by = named(&builds);
    finds(&late);
    finds(&late);
    WaitingList::sends(&[&reads, &builds]);
    one_difference("structure_at_address", &["at the call nothing", "at the run 0x500", "put there by a copy in list ", &by, "sent later or not yet"]);
}

#[test]
fn a_top_level_of_a_later_submission_differs() {
    if !alone("a_top_level_of_a_later_submission_differs") {
        return;
    }
    let [reads, builds] = lists();
    let late = between(&reads, &builds, How::Build);
    finds(&late);
    WaitingList::sends(&[&reads]);
    WaitingList::sends(&[&builds]);
    one_difference("structure_at_address", &["put there by a build in list ", "sent later or not yet"]);
}

#[test]
fn a_top_level_of_a_list_never_sent_differs() {
    if !alone("a_top_level_of_a_list_never_sent_differs") {
        return;
    }
    let [reads, builds] = lists();
    let late = between(&reads, &builds, How::Build);
    let by = named(&builds);
    builds.resets(true);
    finds(&late);
    WaitingList::sends(&[&reads]);
    // Its next recording is another.
    builds.records();
    WaitingList::sends(&[&builds]);
    one_difference("structure_at_address", &["put there by a build in list ", &by, "sent later or not yet"]);
}

#[test]
fn a_top_level_built_again_in_place_by_a_list_sent_before_is_explained() {
    if !alone("a_top_level_built_again_in_place_by_a_list_sent_before_is_explained") {
        return;
    }
    let [reads, builds] = lists();
    let late = between(&reads, &builds, How::Build);
    let again = WaitingList::new();
    {
        let _puts = puts(How::Build, again.this());
        BlasStoreRef::global().insert(AT, top(0x500));
    }
    WaitingList::sends(&[&again]);
    finds(&late);
    is_explained(1);
}

#[test]
fn a_reader_never_sent_is_judged_by_nothing_and_counted() {
    if !alone("a_reader_never_sent_is_judged_by_nothing_and_counted") {
        return;
    }
    let [reads, builds] = lists();
    finds(&between(&reads, &builds, How::Build));
    reads.resets(true);
    is_explained(0);
    let line = crate::packets::check::late::last_line().0;
    assert!(line.contains("new_top_level_found_by_a_list_never_sent=1]"), "{line}");
}

#[test]
fn a_packet_from_before_the_lists_ran_ahead_differs_whatever_was_sent() {
    if !alone("a_packet_from_before_the_lists_ran_ahead_differs_whatever_was_sent") {
        return;
    }
    let [reads, builds] = lists();
    // It should have run with the others; its list holds another when the top level comes.
    let late = Late::of(&reads);
    appears(&builds, How::Build, || reads.records());
    WaitingList::sends(&[&builds]);
    finds(&late);
    one_difference("top_level_the_lists_did_not_run_ahead_of", &["put there by a build in list ", "sent earlier; the packet was recorded before the lists ran ahead of it, and did not run then"]);
}

#[test]
fn a_top_level_that_no_list_ran_ahead_of_differs() {
    if !alone("a_top_level_that_no_list_ran_ahead_of_differs") {
        return;
    }
    let [reads, builds] = lists();
    let late = Late::of(&reads);
    let _puts = puts(How::Build, builds.this());
    BlasStoreRef::global().insert(AT, top(0x500));
    finds(&late);
    one_difference("top_level_the_lists_did_not_run_ahead_of", &["no list ran ahead of it"]);
}

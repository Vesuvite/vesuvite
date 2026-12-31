use super::{
    HostList, InFlightQueue, InFlightSubmit, ListRuns, OwnedBuffer, REPEATS, Repeat, RunSlot, StagedGfx, drain_ready,
    note_repeat, pop_retired_cmds, push_retired_staged, retire_ready, unsettled_failed_flight,
};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use vesuvite_gpu_abi::{BufferId, CmdListHandle};
use crate::reclaim::Reclaimed;

fn cmd(index: u32) -> CmdListHandle {
    CmdListHandle::from_parts(index, 1)
}

fn buf(index: u32) -> OwnedBuffer {
    OwnedBuffer::new(BufferId::from_parts(index, 1))
}

const AGAIN_SYNCS: Repeat = Repeat { syncs: true, again: true, worked: false };

fn released_again(list: CmdListHandle, repeat: Repeat) -> HostList {
    let l = HostList::new_released(list);
    l.mark(repeat);
    l
}

#[test]
fn closed_spare_starts_released_and_new_open_list_does_not() {
    assert!(HostList::new_released(cmd(1)).released());
    assert!(!HostList::new(cmd(2)).released());
}

#[test]
fn repeat_reads_back_every_mark() {
    let l = HostList::new(cmd(1));
    for bits in 0u8..8 {
        let r = Repeat { syncs: bits & 1 != 0, again: bits & 2 != 0, worked: bits & 4 != 0 };
        l.mark(r);
        let back = l.repeat();
        assert_eq!((back.syncs, back.again, back.worked), (r.syncs, r.again, r.worked));
    }
}

#[test]
fn release_drops_the_recording_and_open_rearms_with_a_fresh_id() {
    let l = HostList::new(cmd(3));
    l.end_at_write();
    l.mark(Repeat { syncs: true, again: true, worked: true });
    l.hold(Box::new(5u32));
    l.hold_bda_chunk(buf(9));
    assert!(l.first_use(7));
    assert!(!l.untouched());
    let recorded_id = l.id();

    l.release();
    assert!(l.released());
    assert_ne!(l.id(), recorded_id);
    assert!(l.untouched());
    assert!(!l.ends_at_write());
    let r = l.repeat();
    assert!(!r.syncs && !r.again && !r.worked);
    let mut flight = InFlightSubmit::default();
    l.take_for_flight(&mut flight);
    assert!(flight.retained.is_empty() && flight.lives.is_empty());
    assert!(l.first_use(7), "release forgets first uses");

    let released_id = l.id();
    l.open();
    assert!(!l.released());
    assert_ne!(l.id(), released_id);
}

#[test]
fn submission_consumes_the_list_until_reset() {
    let l = HostList::new(cmd(4));
    l.hold(Box::new(1u8));
    l.mark(AGAIN_SYNCS);
    l.end_at_write();
    l.note_submitted(5);
    assert!(l.released());
    assert!(ListRuns::plan(&[&l]).runs(&[&l]).is_empty());

    let submitted_id = l.id();
    l.reset();
    assert!(!l.released());
    assert_ne!(l.id(), submitted_id);
    assert!(l.untouched());
    assert!(!l.ends_at_write());
    assert!(!l.repeat().again);
    assert_eq!(l.live_serial(), 0, "a reset list is not live until it records");
    let mut flight = InFlightSubmit::default();
    l.take_for_flight(&mut flight);
    assert!(flight.retained.is_empty() && flight.lives.is_empty());

    l.hold(Box::new(2u8));
    let serial = l.live_serial();
    assert_ne!(serial, 0);
    let mut flight = InFlightSubmit::default();
    l.take_for_flight(&mut flight);
    assert_eq!((flight.retained.len(), flight.lives.len()), (1, 1));
    assert_eq!(l.live_serial(), 0);
    assert!(crate::reclaim::HOST.is_live(serial));
    drop(flight);
    assert!(!crate::reclaim::HOST.is_live(serial));
}

#[test]
fn a_repeated_hold_is_answered_only_for_a_live_list_and_until_its_reset() {
    let l = HostList::new(cmd(8));
    let copy = crate::shadow::window_for_test(0x7020_0000, 0x1000);
    assert!(l.hold_copy(&copy));
    assert!(!l.hold_copy(&copy));
    assert_eq!(l.deferred.lock().unwrap().copies_held.len(), 1);

    l.take_for_flight(&mut InFlightSubmit { submission: 1, ..InFlightSubmit::default() });
    assert_eq!(l.live_serial(), 0, "its flight took the live mark");
    assert!(!l.hold_copy(&copy), "still held");
    assert_ne!(l.live_serial(), 0, "naming it again makes the recording live");

    l.reset();
    assert!(l.hold_copy(&copy), "a new recording holds it anew");
    assert_eq!(l.deferred.lock().unwrap().copies_held.len(), 1);
    l.release();
}

#[test]
fn live_begins_on_first_recording_and_once_per_recording() {
    let l = HostList::new(cmd(7));
    assert_eq!(l.live_serial(), 0);
    l.open();
    l.close();
    assert_eq!(l.live_serial(), 0, "an empty open and close never goes live");
    l.touch();
    let serial = l.live_serial();
    assert_ne!(serial, 0);
    assert!(!l.untouched());
    l.begin_live();
    let _ = l.cmd();
    l.hold(Box::new(0u8));
    assert_eq!(l.live_serial(), serial, "a live recording keeps its serial");
    l.end_live();
    assert!(!crate::reclaim::HOST.is_live(serial));
    let _ = l.cmd();
    assert_eq!(l.live_serial(), 0, "cmd() is a pure handle accessor and never begins a recording");
    l.touch();
    let again = l.live_serial();
    assert!(again > serial && crate::reclaim::HOST.is_live(again), "touch() makes the next recording live");
    l.release();
    assert!(!crate::reclaim::HOST.is_live(again));
}

#[test]
fn bda_chunk_holds_are_deduped_and_move_to_the_flight_whole() {
    let l = HostList::new(cmd(5));
    let (a, b) = (buf(11), buf(12));
    l.hold_bda_chunk(a.clone());
    l.hold_bda_chunk(a.clone());
    l.hold_bda_chunk(b.clone());
    assert_eq!(a.strong_count(), 2);
    assert_eq!(b.strong_count(), 2);
    assert!(l.first_use(99));

    let mut first = InFlightSubmit::default();
    l.take_for_flight(&mut first);
    assert!(!first.retained.is_empty());
    assert_eq!(a.strong_count(), 2);
    assert_eq!(b.strong_count(), 2);
    assert!(l.first_use(99), "take_for_flight forgets first uses");

    l.reset();
    l.hold_bda_chunk(a.clone());
    assert_eq!(a.strong_count(), 3, "the next recording holds the chunk again");
    let mut second = InFlightSubmit::default();
    l.take_for_flight(&mut second);
    assert!(!second.retained.is_empty());
    l.reset();

    drop(first);
    assert_eq!(a.strong_count(), 2);
    assert_eq!(b.strong_count(), 1);
    drop(second);
    assert_eq!(a.strong_count(), 1);
}

#[test]
fn plan_skips_released_lists_and_runs_each_command_list_once() {
    let a = HostList::new(cmd(1));
    let spare = HostList::new_released(cmd(2));
    let c = HostList::new(cmd(3));
    let same_cmd = HostList::new(cmd(3));
    let named = [&a, &spare, &a, &c, &same_cmd];
    let plan = ListRuns::plan(&named);
    assert_eq!(plan.slots, vec![RunSlot::List(0), RunSlot::List(3)]);
    assert_eq!(plan.released, 1);
    assert_eq!(plan.duplicates, 2);
    assert_eq!(plan.syncs(), 0);
    let runs = plan.runs(&named);
    assert_eq!(runs.len(), 2);
    assert!(std::ptr::eq(runs[0], &a));
    assert!(std::ptr::eq(runs[1], &c));
}

#[test]
fn repeated_title_list_with_syncs_keeps_its_sync_in_place() {
    let a = HostList::new(cmd(1));
    let setup = released_again(cmd(2), AGAIN_SYNCS);
    let setup2 = released_again(cmd(3), AGAIN_SYNCS);
    let c = HostList::new(cmd(4));
    let plan = ListRuns::plan(&[&a, &setup, &setup2, &c]);
    assert_eq!(plan.slots, vec![RunSlot::List(0), RunSlot::Sync, RunSlot::List(3)]);
    assert_eq!(plan.released, 2);
    assert_eq!(plan.syncs(), 1);
}

#[test]
fn repeat_sync_needs_both_again_and_syncs() {
    let no_syncs = released_again(cmd(1), Repeat { syncs: false, again: true, worked: true });
    let first_time = released_again(cmd(2), Repeat { syncs: true, again: false, worked: false });
    let plan = ListRuns::plan(&[&no_syncs, &first_time]);
    assert!(plan.slots.is_empty());
    assert_eq!(plan.released, 2);
}

#[test]
fn all_released_batch_plans_no_list_runs() {
    let x = HostList::new_released(cmd(1));
    let y = released_again(cmd(2), AGAIN_SYNCS);
    let quiet = ListRuns::plan(&[&x]);
    assert!(quiet.slots.is_empty());
    assert!(quiet.runs(&[&x]).is_empty());
    let synced = ListRuns::plan(&[&x, &y]);
    assert_eq!(synced.slots, vec![RunSlot::Sync]);
    assert!(synced.runs(&[&x, &y]).is_empty());
    assert_eq!(ListRuns::plan(&[]), ListRuns::default());
}

#[test]
fn only_an_unsettled_failed_flight_goes_to_the_reaper() {
    let flight = |fence_val| InFlightSubmit { fence_val, ..InFlightSubmit::default() };
    assert!(unsettled_failed_flight(flight(7), false).is_some_and(|f| f.fence_val == 7));
    assert!(unsettled_failed_flight(flight(7), true).is_none());
    assert!(unsettled_failed_flight(flight(0), false).is_none());
}

#[test]
fn sync_only_repeat_runs_just_its_sync_and_is_counted() {
    let setup = released_again(cmd(1), AGAIN_SYNCS);
    let next = HostList::new(cmd(2));
    let plan = ListRuns::plan(&[&setup, &next]);
    assert_eq!(plan.slots, vec![RunSlot::Sync, RunSlot::List(1)]);
    assert_eq!(plan.repeats, vec![(true, false)]);
}

#[test]
fn worked_repeat_is_counted_and_keeps_its_sync() {
    let worked = released_again(cmd(1), Repeat { syncs: true, again: true, worked: true });
    let quiet = released_again(cmd(2), Repeat { syncs: false, again: true, worked: true });
    let plan = ListRuns::plan(&[&worked, &quiet]);
    assert_eq!(plan.slots, vec![RunSlot::Sync]);
    assert_eq!(plan.released, 2);
    assert_eq!(plan.repeats, vec![(true, true), (false, true)]);
}

#[test]
fn first_submission_is_not_a_repeat() {
    let fresh = HostList::new(cmd(1));
    fresh.mark(Repeat { syncs: true, again: false, worked: false });
    let plan = ListRuns::plan(&[&fresh]);
    assert_eq!(plan.slots, vec![RunSlot::List(0)]);
    assert!(plan.repeats.is_empty());
}

#[test]
fn borrowed_list_submitted_again_re_records_its_sync() {
    let l = HostList::new(cmd(6));
    l.mark(Repeat { syncs: true, again: false, worked: false });
    assert_eq!(ListRuns::plan(&[&l]).slots, vec![RunSlot::List(0)]);
    l.note_submitted(3);
    assert!(l.released(), "a borrowed list stays with the title list, released by its submission");
    l.mark(Repeat { syncs: true, again: true, worked: true });
    let plan = ListRuns::plan(&[&l]);
    assert_eq!(plan.slots, vec![RunSlot::Sync]);
    assert_eq!(plan.released, 1);
    assert!(plan.runs(&[&l]).is_empty());
}

#[test]
fn note_repeat_counts_all_syncs_and_worked() {
    let before = REPEATS.each_ref().map(|c| c.load(Ordering::Relaxed));
    note_repeat(crate::queues::GRAPHICS, true, false);
    note_repeat(crate::queues::GRAPHICS, false, true);
    let after = REPEATS.each_ref().map(|c| c.load(Ordering::Relaxed));
    assert!(after[0] >= before[0] + 2);
    assert!(after[1] > before[1]);
    assert!(after[2] > before[2]);
}

struct DropCounter(Arc<AtomicUsize>);

impl Drop for DropCounter {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

/// A counted owner retired into `reclaim::HOST` now, with no queue to wait for, and the last serial given after it: at or above its ticket's stamp.
fn retire_counted(dropped: &Arc<AtomicUsize>) -> u64 {
    let host = &crate::reclaim::HOST;
    crate::reclaim::release(host.retire_now([0; 3], [Reclaimed::boxed(DropCounter(Arc::clone(dropped)))]).ready);
    host.report().serial
}

/// Releases what `reclaim::HOST` gives back with no queue moved.
fn sweep_host() {
    crate::reclaim::release(crate::reclaim::HOST.reap([0; 3]).ready);
}

/// Whether `serial` alone holds back what was retired at or below `recording` in the shared `reclaim::HOST`: no other list that old is live, and none can become so (serials only grow); then its end releases it on this thread.
fn only_holder(serial: u64, recording: u64) -> bool {
    let host = &crate::reclaim::HOST;
    host.report().oldest == Some(serial) && (serial + 1..=recording).all(|s| !host.is_live(s))
}

#[test]
fn staged_gfx_holds_resources_until_merge_flight_completes_even_if_sparse_advances_fence() {
    let dropped = Arc::new(AtomicUsize::new(0));
    let staged = StagedGfx::new();
    staged.push_held(cmd(31), vec![Box::new(DropCounter(Arc::clone(&dropped)))]);
    staged.push_held(cmd(32), vec![Box::new(DropCounter(Arc::clone(&dropped)))]);
    let serial = staged.live_serial();
    assert_ne!(serial, 0);
    assert!(crate::reclaim::HOST.is_live(serial));

    let retired = Arc::new(AtomicUsize::new(0));
    let recording = retire_counted(&retired);
    sweep_host();
    assert_eq!(retired.load(Ordering::SeqCst), 0, "the staged batch's serial holds it");

    let batch = staged.take_held();
    assert!(staged.is_empty());
    assert_eq!(batch.live_serial(), serial);
    assert_eq!(batch.handles(), vec![cmd(31), cmd(32)]);
    assert_eq!(dropped.load(Ordering::SeqCst), 0);
    assert!(crate::reclaim::HOST.is_live(serial));

    let mut flight = InFlightSubmit { fence_val: 12, submission: 1, ..InFlightSubmit::default() };
    batch.attach_to_flight(&mut flight);
    let in_flight = Mutex::new(InFlightQueue { entries: VecDeque::from([flight]), ..InFlightQueue::default() });

    let (ready_early, _) = drain_ready(&mut in_flight.lock().unwrap(), 11);
    assert!(ready_early.is_empty(), "unrelated sparse submit at fence 11 must not retire merge flight 12");
    assert_eq!(dropped.load(Ordering::SeqCst), 0);
    assert!(crate::reclaim::HOST.is_live(serial));
    sweep_host();
    assert_eq!(retired.load(Ordering::SeqCst), 0);

    let only = only_holder(serial, recording);
    let (ready, _) = drain_ready(&mut in_flight.lock().unwrap(), 12);
    assert_eq!(ready.len(), 1);
    let _ = retire_ready(&in_flight, ready, |_| {}, |_, _| {}, |_, _| {});
    assert_eq!(dropped.load(Ordering::SeqCst), 2);
    assert!(!crate::reclaim::HOST.is_live(serial));
    if only {
        assert_eq!(retired.load(Ordering::SeqCst), 1, "the flight's end releases what its serial held");
    }
}

#[test]
fn staged_gfx_separate_holds_resources_until_separate_fence_completes() {
    let dropped = Arc::new(AtomicUsize::new(0));
    let staged = StagedGfx::new();
    staged.push_held(cmd(41), vec![Box::new(DropCounter(Arc::clone(&dropped)))]);
    staged.push_held(cmd(42), vec![Box::new(DropCounter(Arc::clone(&dropped)))]);
    let serial = staged.live_serial();
    assert_ne!(serial, 0);
    assert!(crate::reclaim::HOST.is_live(serial));

    let retired = Arc::new(AtomicUsize::new(0));
    let recording = retire_counted(&retired);

    let batch = staged.take_held();
    let mut retired_cmds = VecDeque::new();
    push_retired_staged(&mut retired_cmds, 20, batch);
    assert_eq!(retired_cmds.len(), 2);
    assert_eq!(dropped.load(Ordering::SeqCst), 0);
    assert!(crate::reclaim::HOST.is_live(serial));

    let (early_cmds, early_held) = pop_retired_cmds(&mut retired_cmds, 19);
    assert!(early_cmds.is_empty());
    assert!(early_held.is_empty());
    assert_eq!(dropped.load(Ordering::SeqCst), 0);
    assert!(crate::reclaim::HOST.is_live(serial));
    sweep_host();
    assert_eq!(retired.load(Ordering::SeqCst), 0);

    let (done_cmds, done_held) = pop_retired_cmds(&mut retired_cmds, 20);
    assert_eq!(done_cmds, vec![cmd(41), cmd(42)]);
    assert!(retired_cmds.is_empty());
    assert_eq!(dropped.load(Ordering::SeqCst), 0);
    assert!(crate::reclaim::HOST.is_live(serial));
    sweep_host();
    assert_eq!(retired.load(Ordering::SeqCst), 0);

    let only = only_holder(serial, recording);
    drop(done_held);
    assert_eq!(dropped.load(Ordering::SeqCst), 2);
    assert!(!crate::reclaim::HOST.is_live(serial));
    if only {
        assert_eq!(retired.load(Ordering::SeqCst), 1, "the batch's end releases what its serial held");
    }
}

#[test]
fn host_and_slot_reclaim_wait_for_live_hostlist_past_close_and_unrelated_submits() {
    let spare = HostList::new_released(cmd(50));
    assert_eq!(spare.live_serial(), 0, "idle released host list must not hold a live serial");

    let list = HostList::new(cmd(51));
    assert_eq!(list.live_serial(), 0, "a new host list is live only once it records");
    list.touch();
    let serial = list.live_serial();
    assert_ne!(serial, 0);
    assert!(crate::reclaim::HOST.is_live(serial));

    let retired = Arc::new(AtomicUsize::new(0));
    let recording = retire_counted(&retired);

    let slot_epoch = crate::reclaim::ReclaimEpoch::<Reclaimed>::with_kinds(Reclaimed::kind);
    let slot_live = slot_epoch.begin();
    let slot_dropped = Arc::new(AtomicUsize::new(0));
    let slot_item = Reclaimed::boxed(DropCounter(Arc::clone(&slot_dropped)));
    assert!(slot_epoch.retire_now([10, 0, 0], [slot_item]).ready.is_empty());

    list.close();
    assert_eq!(list.live_serial(), serial, "close must never end the host list live guard");
    assert!(crate::reclaim::HOST.is_live(serial));
    sweep_host();
    assert_eq!(retired.load(Ordering::SeqCst), 0);
    assert!(slot_epoch.reap([24, 0, 0]).ready.is_empty());
    assert_eq!(slot_dropped.load(Ordering::SeqCst), 0);

    let mut flight = InFlightSubmit { fence_val: 25, submission: 2, ..InFlightSubmit::default() };
    list.take_for_flight(&mut flight);
    assert_eq!(list.live_serial(), 0, "take_for_flight transfers live ownership to the flight");
    assert!(crate::reclaim::HOST.is_live(serial));

    let in_flight = Mutex::new(InFlightQueue { entries: VecDeque::from([flight]), ..InFlightQueue::default() });
    let (early, _) = drain_ready(&mut in_flight.lock().unwrap(), 24);
    assert!(early.is_empty());
    assert!(crate::reclaim::HOST.is_live(serial));
    sweep_host();
    assert_eq!(retired.load(Ordering::SeqCst), 0);
    assert!(slot_epoch.reap([24, 0, 0]).ready.is_empty());
    assert_eq!(slot_dropped.load(Ordering::SeqCst), 0);

    let only = only_holder(serial, recording);
    let (ready, _) = drain_ready(&mut in_flight.lock().unwrap(), 25);
    assert_eq!(ready.len(), 1);
    let _ = retire_ready(&in_flight, ready, |_| {}, |_, _| {}, |_, _| {});
    assert!(!crate::reclaim::HOST.is_live(serial));
    if only {
        assert_eq!(retired.load(Ordering::SeqCst), 1, "the flight's end releases what the list held");
    }
    crate::reclaim::release(slot_epoch.end(slot_live).ready);
    assert_eq!(slot_dropped.load(Ordering::SeqCst), 1);

    let unsubmitted = HostList::new(cmd(52));
    unsubmitted.hold(Box::new(1u8));
    let s1 = unsubmitted.live_serial();
    assert!(crate::reclaim::HOST.is_live(s1));
    unsubmitted.reset();
    assert!(!crate::reclaim::HOST.is_live(s1), "reset ends unsubmitted live guard");
    assert_eq!(unsubmitted.live_serial(), 0);
    unsubmitted.touch();
    let s2 = unsubmitted.live_serial();
    assert!(s2 > s1 && crate::reclaim::HOST.is_live(s2));
    unsubmitted.release();
    assert_eq!(unsubmitted.live_serial(), 0);
    assert!(!crate::reclaim::HOST.is_live(s2));
    unsubmitted.open();
    assert_eq!(unsubmitted.live_serial(), 0);
    unsubmitted.begin_live();
    let s3 = unsubmitted.live_serial();
    assert!(s3 > s2 && crate::reclaim::HOST.is_live(s3));
    drop(unsubmitted);
    assert!(!crate::reclaim::HOST.is_live(s3));
}

#[test]
fn a_list_opened_live_lets_go_at_close_only_if_it_named_nothing() {
    let empty = HostList::new(cmd(820));
    empty.open_live();
    let serial = empty.live_serial();
    assert!(serial != 0 && crate::reclaim::HOST.is_live(serial));
    let _ = empty.unnamed();
    empty.close();
    assert_eq!(empty.live_serial(), 0);
    assert!(!crate::reclaim::HOST.is_live(serial));

    let looked_up = HostList::new(cmd(821));
    looked_up.open_live();
    let serial = looked_up.live_serial();
    let _ = looked_up.recording();
    assert_eq!(looked_up.live_serial(), serial, "the first lookup keeps the serial from the opening");
    looked_up.close();
    assert_eq!(looked_up.live_serial(), serial, "a lookup alone keeps the list live past close");
    looked_up.release();
    assert!(!crate::reclaim::HOST.is_live(serial));
}

#[test]
fn an_empty_last_part_lets_go_while_the_first_part_in_flight_keeps_the_serial_live() {
    let first = HostList::new(cmd(822));
    first.open_live();
    first.touch();
    let serial = first.live_serial();
    let last = HostList::new(cmd(823));
    last.go_on_live(&first);
    assert_eq!(last.live_serial(), serial, "both parts are live from the reset on");
    first.close();
    let mut flight = InFlightSubmit::default();
    first.take_for_flight(&mut flight);
    last.close();
    assert_eq!(last.live_serial(), 0);
    assert!(crate::reclaim::HOST.is_live(serial), "the first part is still on the card");
    drop(flight);
    assert!(!crate::reclaim::HOST.is_live(serial));
}

#[test]
fn a_part_after_one_that_named_nothing_keeps_the_serial_if_it_goes_on_before_the_close() {
    let first = HostList::new(cmd(824));
    first.open_live();
    let serial = first.live_serial();
    let last = HostList::new(cmd(825));
    last.go_on_live(&first);
    first.close();
    assert_eq!((first.live_serial(), last.live_serial()), (0, serial));
    assert!(crate::reclaim::HOST.is_live(serial));
    let faults = super::hostlist_ops::CUT_NOT_LIVE.get();
    let late = HostList::new(cmd(826));
    late.go_on_live(&first);
    assert!(super::hostlist_ops::CUT_NOT_LIVE.get() > faults, "a part that goes on after the close is a fault");
    assert!(late.live_serial() > serial);
}

/// What the title lets go between two parts of a list goes once the second part's flight has landed; alone in its process, where no other list is live.
#[test]
fn a_ticket_taken_between_two_parts_waits_for_the_flight_of_the_second() {
    const NAME: &str = "host::linux::hostlist_lifecycle_tests::a_ticket_taken_between_two_parts_waits_for_the_flight_of_the_second";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_CUT_LIVE", NAME, |_| ()) {
        return;
    }
    let host = &crate::reclaim::HOST;
    let reached = |ticket| crate::frame::Reached::of(host, [0; 3]).covers(ticket);
    let (first, second) = (HostList::new(cmd(827)), HostList::new(cmd(828)));
    first.open_live();
    first.touch();
    second.go_on_live(&first);
    first.close();
    let ticket = host.ticket([0; 3]);
    second.touch();
    second.close();
    let (mut early, mut late) = (InFlightSubmit::default(), InFlightSubmit::default());
    first.take_for_flight(&mut early);
    drop(early);
    assert!(!reached(&ticket), "the second part waits still");
    second.take_for_flight(&mut late);
    assert!(!reached(&ticket), "the second part is on the card");
    drop(late);
    assert!(reached(&ticket));

    first.reset();
    first.open_live();
    first.touch();
    let ticket = host.ticket([0; 3]);
    assert!(!reached(&ticket));
    first.reset();
    first.open_live();
    assert!(reached(&ticket), "a recording never sent ends at the reset");
}

fn oldest_pinned(lists: &[&HostList]) -> Option<u64> {
    lists.iter().map(|l| l.live_serial()).filter(|&s| s != 0).min()
}

#[test]
fn idle_preallocated_hostlists_do_not_pin_the_host_epoch() {
    let idle: Vec<HostList> = (0..96).map(|i| HostList::new(cmd(600 + i))).collect();
    for (i, l) in idle.iter().enumerate() {
        match i % 3 {
            0 => l.close(),
            1 => l.reset(),
            _ => {}
        }
    }
    let idle_refs: Vec<&HostList> = idle.iter().collect();
    assert!(idle.iter().all(|l| l.live_serial() == 0), "idle pool lists hold no live serial");
    assert_eq!(oldest_pinned(&idle_refs), None);

    let dropped = Arc::new(AtomicUsize::new(0));
    let touched = HostList::new(cmd(700));
    touched.hold(Box::new(DropCounter(Arc::clone(&dropped))));
    let serial = touched.live_serial();
    assert_ne!(serial, 0);
    assert!(crate::reclaim::HOST.is_live(serial));
    assert!(crate::reclaim::HOST.frontier() <= serial);
    let all: Vec<&HostList> = idle.iter().chain(std::iter::once(&touched)).collect();
    assert_eq!(oldest_pinned(&all), Some(serial));

    let retired = Arc::new(AtomicUsize::new(0));
    let recording = retire_counted(&retired);
    assert!(recording >= serial);

    touched.close();
    for l in &idle {
        l.close();
    }
    assert_eq!(touched.live_serial(), serial, "a touched list stays live past close");
    assert!(idle.iter().all(|l| l.live_serial() == 0));
    sweep_host();
    assert_eq!(retired.load(Ordering::SeqCst), 0, "the touched list holds it");

    let mut flight = InFlightSubmit { fence_val: 31, submission: 3, ..InFlightSubmit::default() };
    touched.take_for_flight(&mut flight);
    assert_eq!(touched.live_serial(), 0);
    assert!(crate::reclaim::HOST.is_live(serial), "the flight holds the live serial until it completes");
    let in_flight = Mutex::new(InFlightQueue { entries: VecDeque::from([flight]), ..InFlightQueue::default() });
    let (early, _) = drain_ready(&mut in_flight.lock().unwrap(), 30);
    assert!(early.is_empty());
    assert!(crate::reclaim::HOST.is_live(serial));
    assert_eq!(dropped.load(Ordering::SeqCst), 0);

    let only = only_holder(serial, recording);
    let (ready, _) = drain_ready(&mut in_flight.lock().unwrap(), 31);
    assert_eq!(ready.len(), 1);
    let _ = retire_ready(&in_flight, ready, |_| {}, |_, _| {}, |_, _| {});
    assert!(!crate::reclaim::HOST.is_live(serial));
    assert_eq!(dropped.load(Ordering::SeqCst), 0, "recording retains items until reset");
    touched.reset();
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
    assert_eq!(oldest_pinned(&all), None);
    if only {
        assert_eq!(retired.load(Ordering::SeqCst), 1, "the idle lists hold nothing back");
    }

    let by_reset = HostList::new(cmd(701));
    by_reset.touch();
    let s = by_reset.live_serial();
    by_reset.close();
    assert!(crate::reclaim::HOST.is_live(s));
    by_reset.reset();
    assert!(!crate::reclaim::HOST.is_live(s), "reset unpins an unsubmitted touched list");
    assert_eq!(by_reset.live_serial(), 0);

    let by_release = HostList::new(cmd(702));
    by_release.touch();
    let s = by_release.live_serial();
    by_release.close();
    by_release.release();
    assert!(!crate::reclaim::HOST.is_live(s), "release unpins an unsubmitted touched list");

    let by_drop = HostList::new(cmd(703));
    by_drop.touch();
    let s = by_drop.live_serial();
    by_drop.close();
    drop(by_drop);
    assert!(!crate::reclaim::HOST.is_live(s), "drop unpins an unsubmitted touched list");
}

#[test]
fn global_sync_wait_only_hostlists_do_not_pin_the_host_epoch() {
    let boot: Vec<HostList> = (0..4).map(|i| HostList::new(cmd(800 + i))).collect();
    for l in &boot {
        let _ = l.cmd();
        l.close();
    }
    let boot_refs: Vec<&HostList> = boot.iter().collect();
    assert!(boot.iter().all(|l| l.live_serial() == 0 && l.untouched()), "global-only lists stay unlive");
    assert_eq!(oldest_pinned(&boot_refs), None);

    let touched = HostList::new(cmd(804));
    let _ = touched.cmd();
    touched.touch();
    let serial = touched.live_serial();
    assert_ne!(serial, 0);
    touched.close();
    assert_eq!(touched.live_serial(), serial, "a resource-touching list stays live past close");
    assert!(crate::reclaim::HOST.is_live(serial));
    let all: Vec<&HostList> = boot.iter().chain(std::iter::once(&touched)).collect();
    assert_eq!(oldest_pinned(&all), Some(serial));

    let retired = Arc::new(AtomicUsize::new(0));
    let recording = retire_counted(&retired);
    sweep_host();
    assert_eq!(retired.load(Ordering::SeqCst), 0, "the touched list holds it");

    let mut flight = InFlightSubmit { fence_val: 42, submission: 4, ..InFlightSubmit::default() };
    touched.take_for_flight(&mut flight);
    assert!(crate::reclaim::HOST.is_live(serial), "the flight holds the serial until it completes");
    let only = only_holder(serial, recording);
    let in_flight = Mutex::new(InFlightQueue { entries: VecDeque::from([flight]), ..InFlightQueue::default() });
    let (ready, _) = drain_ready(&mut in_flight.lock().unwrap(), 42);
    let _ = retire_ready(&in_flight, ready, |_| {}, |_, _| {}, |_, _| {});
    assert!(!crate::reclaim::HOST.is_live(serial));
    if only {
        assert_eq!(retired.load(Ordering::SeqCst), 1, "the boot lists hold nothing back");
    }
}

#[derive(Clone, Copy, Debug)]
enum Step {
    Completed,
    Reap,
    Sweep,
    Begin,
    Name,
    End,
    Unfind,
    Retire,
    Gpu,
}

const SUBMITTED: [u64; 3] = [5, 0, 0];

#[derive(Default)]
struct Replay {
    host: crate::reclaim::ReclaimEpoch<Reclaimed>,
    gpu: [u64; 3],
    completed: [u64; 3],
    list: u64,
    named: bool,
    unfindable: bool,
    freed: usize,
    uaf: bool,
}

impl Replay {
    fn free(&mut self, ready: Vec<Reclaimed>) {
        for _ in crate::reclaim::in_release_order(ready) {
            self.freed += 1;
            self.uaf |= self.named && self.host.is_live(self.list);
        }
    }

    fn step(&mut self, step: Step) {
        match step {
            Step::Completed => self.completed = self.gpu,
            Step::Reap => {
                let ready = self.host.reap(self.completed).ready;
                self.free(ready);
            }
            Step::Sweep => {
                let ready = self.host.reap(self.gpu).ready;
                self.free(ready);
            }
            Step::Begin => self.list = self.host.begin(),
            Step::Name => self.named |= !self.unfindable,
            Step::End => {
                let ready = self.host.end(self.list).ready;
                self.free(ready);
            }
            Step::Unfind => self.unfindable = true,
            Step::Retire => {
                let ready = self.host.retire_now(SUBMITTED, [Reclaimed::Buffer(BufferId::from_parts(1, 1))]).ready;
                self.free(ready);
            }
            Step::Gpu => self.gpu = SUBMITTED,
        }
    }
}

fn replay_all(gpu: [u64; 3]) -> (usize, usize, usize) {
    let sweep = [Step::Completed, Step::Reap, Step::Sweep];
    let list = [Step::Begin, Step::Name, Step::End];
    let retire = [Step::Unfind, Step::Retire];
    let busy = [Step::Gpu];
    let threads: Vec<&[Step]> = if gpu == SUBMITTED { vec![&sweep, &list, &retire] } else { vec![&sweep, &list, &retire, &busy] };
    let all = crate::reclaim::tests::schedules(&threads);
    let (mut uaf, mut leaked) = (0, 0);
    for order in &all {
        let mut r = Replay { gpu, host: crate::reclaim::ReclaimEpoch::with_kinds(Reclaimed::kind), ..Replay::default() };
        for _ in 0..7 {
            let serial = r.host.begin();
            drop(r.host.end(serial));
        }
        drop(r.host.reap(gpu));
        for &step in order {
            r.step(step);
        }
        r.step(Step::Gpu);
        r.step(Step::Sweep);
        assert!(r.freed <= 1, "{order:?} freed twice");
        assert_eq!(r.host.report().kinds.iter().sum::<usize>(), 1 - r.freed, "{order:?}: the per-kind count");
        uaf += usize::from(r.uaf);
        leaked += usize::from(r.freed == 0);
    }
    (all.len(), uaf, leaked)
}

#[test]
fn every_sweep_retire_and_list_interleaving_frees_once_and_never_while_named() {
    assert_eq!(replay_all([5, 0, 0]), (560, 0, 0), "GPU idle");
    assert_eq!(replay_all([4, 0, 0]), (5_040, 0, 0), "GPU one batch behind");
}

#[test]
fn alias_refresh_triggers_once_then_suppresses_repeats_without_write() {
    let l = HostList::new(cmd(30));
    let (a1, src, src2) = (101, 201, 202);
    assert!(l.alias_refresh_key_for_test(a1, src));
    assert!(!l.alias_refresh_key_for_test(a1, src));
    assert!(l.alias_refresh_key_for_test(a1, src2));
    assert!(!l.alias_refresh_key_for_test(a1, src2));
}

#[test]
fn alias_refresh_is_not_suppressed_by_intervening_direct_read() {
    const READ: u32 = 0x40 | 0x80;
    const WRITE: u32 = 0x4;
    let l = HostList::new(cmd(31));
    let (a1, src) = (102, 203);
    assert!(l.alias_refresh_key_for_test(a1, src));
    assert!(!l.alias_refresh_key_for_test(a1, src));
    l.uses_key_for_test(src, WRITE);
    l.uses_key_for_test(src, READ);
    assert!(l.alias_refresh_key_for_test(a1, src));
    assert!(!l.alias_refresh_key_for_test(a1, src));
}

#[test]
fn alias_refresh_updates_every_alias_after_one_source_write() {
    const WRITE: u32 = 0x8;
    let l = HostList::new(cmd(32));
    let (a1, a2, src) = (103, 104, 204);
    assert!(l.alias_refresh_key_for_test(a1, src));
    assert!(l.alias_refresh_key_for_test(a2, src));
    assert!(!l.alias_refresh_key_for_test(a1, src));
    assert!(!l.alias_refresh_key_for_test(a2, src));
    l.uses_key_for_test(src, WRITE);
    assert!(l.alias_refresh_key_for_test(a1, src));
    assert!(l.alias_refresh_key_for_test(a2, src));
    assert!(!l.alias_refresh_key_for_test(a1, src));
    assert!(!l.alias_refresh_key_for_test(a2, src));
}

#[test]
fn alias_refresh_respects_barrier_stated_written_flag() {
    let l = HostList::new(cmd(33));
    let (a1, src) = (105, 205);
    assert!(l.alias_refresh_key_for_test(a1, src));
    l.stated_key_for_test(src, false);
    assert!(!l.alias_refresh_key_for_test(a1, src));
    l.stated_key_for_test(src, true);
    assert!(l.alias_refresh_key_for_test(a1, src));
    assert!(!l.alias_refresh_key_for_test(a1, src));
}

#[test]
fn alias_refresh_resets_after_take_for_flight_and_release() {
    let l = HostList::new(cmd(34));
    let (a1, src) = (106, 206);
    assert!(l.alias_refresh_key_for_test(a1, src));
    assert!(!l.alias_refresh_key_for_test(a1, src));

    let mut flight = InFlightSubmit::default();
    l.take_for_flight(&mut flight);
    assert!(l.alias_refresh_key_for_test(a1, src));
    assert!(!l.alias_refresh_key_for_test(a1, src));

    l.release();
    assert!(l.alias_refresh_key_for_test(a1, src));
    assert!(!l.alias_refresh_key_for_test(a1, src));
}

#[test]
fn t_r1_replay_keeps_retained_alive_until_all_flights_retire_and_list_resets() {
    let l = HostList::new(cmd(950));
    let arc = Arc::new(0x1234_5678u64);
    let shadow = crate::shadow::window_for_test(0x7000_0000, 0x1000);
    let bda = buf(951);
    let held_drops = Arc::new(AtomicUsize::new(0));
    let cb_fired = Arc::new(AtomicUsize::new(0));

    l.retain_arc(&arc);
    l.retain_arc(&arc);
    assert!(l.hold_copy(&shadow));
    assert!(!l.hold_copy(&shadow));
    l.hold_bda_chunk(bda.clone());
    l.hold(Box::new(DropCounter(Arc::clone(&held_drops))));
    {
        let cb = Arc::clone(&cb_fired);
        l.deferred.lock().unwrap().retain.on_release(move || {
            cb.fetch_add(1, Ordering::SeqCst);
        });
    }

    assert_eq!(Arc::strong_count(&arc), 2);
    assert_eq!(Arc::strong_count(&shadow), 3, "the test, the list's retain set and its table of held copies");
    assert_eq!(bda.strong_count(), 2);
    assert_eq!(held_drops.load(Ordering::SeqCst), 0);
    assert_eq!(cb_fired.load(Ordering::SeqCst), 0);

    let mut flight1 = InFlightSubmit { fence_val: 100, submission: 1, ..InFlightSubmit::default() };
    l.take_for_flight(&mut flight1);
    let mut flight2 = InFlightSubmit { fence_val: 101, submission: 2, ..InFlightSubmit::default() };
    l.take_for_flight(&mut flight2);
    assert!(!flight1.retained.is_empty());
    assert!(!flight2.retained.is_empty());

    let in_flight = Mutex::new(InFlightQueue {
        entries: VecDeque::from([flight1, flight2]),
        ..InFlightQueue::default()
    });

    let (ready1, _) = drain_ready(&mut in_flight.lock().unwrap(), 100);
    assert_eq!(ready1.len(), 1);
    let _ = retire_ready(&in_flight, ready1, |_| {}, |_, _| {}, |_, _| {});
    assert_eq!(Arc::strong_count(&arc), 2, "retained arc must survive flight 1 during replay");
    assert_eq!(Arc::strong_count(&shadow), 3, "held shadow must survive flight 1 during replay");
    assert_eq!(bda.strong_count(), 2, "bda chunk must survive flight 1 during replay");
    assert_eq!(held_drops.load(Ordering::SeqCst), 0);
    assert_eq!(cb_fired.load(Ordering::SeqCst), 0);

    l.reset();
    assert_eq!(Arc::strong_count(&arc), 2, "flight 2 still holds retained arc after reset");
    assert_eq!(Arc::strong_count(&shadow), 2, "flight 2 still holds shadow after reset");
    assert_eq!(bda.strong_count(), 2, "flight 2 still holds bda chunk after reset");
    assert_eq!(held_drops.load(Ordering::SeqCst), 0);
    assert_eq!(cb_fired.load(Ordering::SeqCst), 0);

    let (ready2, _) = drain_ready(&mut in_flight.lock().unwrap(), 101);
    assert_eq!(ready2.len(), 1);
    let _ = retire_ready(&in_flight, ready2, |_| {}, |_, _| {}, |_, _| {});
    assert_eq!(Arc::strong_count(&arc), 1);
    assert_eq!(Arc::strong_count(&shadow), 1);
    assert_eq!(bda.strong_count(), 1);
    assert_eq!(held_drops.load(Ordering::SeqCst), 1);
    assert_eq!(cb_fired.load(Ordering::SeqCst), 1);

    let l2 = HostList::new(cmd(952));
    let arc2 = Arc::new(0xabcd_ef01u64);
    let shadow2 = crate::shadow::window_for_test(0x7010_0000, 0x1000);
    let bda2 = buf(953);
    let held_drops2 = Arc::new(AtomicUsize::new(0));
    let cb_fired2 = Arc::new(AtomicUsize::new(0));
    l2.retain_arc(&arc2);
    assert!(l2.hold_copy(&shadow2));
    l2.hold_bda_chunk(bda2.clone());
    l2.hold(Box::new(DropCounter(Arc::clone(&held_drops2))));
    {
        let cb = Arc::clone(&cb_fired2);
        l2.deferred.lock().unwrap().retain.on_release(move || {
            cb.fetch_add(1, Ordering::SeqCst);
        });
    }

    let mut f1 = InFlightSubmit { fence_val: 200, submission: 3, ..InFlightSubmit::default() };
    l2.take_for_flight(&mut f1);
    let mut f2 = InFlightSubmit { fence_val: 201, submission: 4, ..InFlightSubmit::default() };
    l2.take_for_flight(&mut f2);

    let q2 = Mutex::new(InFlightQueue {
        entries: VecDeque::from([f1, f2]),
        ..InFlightQueue::default()
    });
    let (ready_both, _) = drain_ready(&mut q2.lock().unwrap(), 201);
    assert_eq!(ready_both.len(), 2);
    let _ = retire_ready(&q2, ready_both, |_| {}, |_, _| {}, |_, _| {});
    assert_eq!(Arc::strong_count(&arc2), 2, "unreset list keeps retained arc alive after both flights finish");
    assert_eq!(Arc::strong_count(&shadow2), 3, "its retain set and its table of held copies, until the reset");
    assert_eq!(bda2.strong_count(), 2);
    assert_eq!(held_drops2.load(Ordering::SeqCst), 0);
    assert_eq!(cb_fired2.load(Ordering::SeqCst), 0);

    l2.reset();
    assert_eq!(Arc::strong_count(&arc2), 1);
    assert_eq!(Arc::strong_count(&shadow2), 1);
    assert_eq!(bda2.strong_count(), 1);
    assert_eq!(held_drops2.load(Ordering::SeqCst), 1);
    assert_eq!(cb_fired2.load(Ordering::SeqCst), 1);
}

#[test]
fn defer_read_back_staging_buffer_survives_first_flight_during_replay_until_all_flights_and_reset() {
    let l1 = HostList::new(cmd(960));
    l1.defer_read_back(BufferId::from_parts(960, 1), 0x1000 as *mut u8, super::BackRows::lines(64, 2, 64));
    let weak1 = Arc::downgrade(&l1.deferred.lock().unwrap().backs[0].0.0);
    assert_eq!(weak1.strong_count(), 2, "staging buffer is retained in RecordingRetain and queued in backs");

    let mut f1 = InFlightSubmit { fence_val: 300, submission: 10, ..InFlightSubmit::default() };
    l1.take_for_flight(&mut f1);
    assert_eq!(f1.backs.len(), 1);
    assert_eq!(weak1.strong_count(), 2);

    let mut f2 = InFlightSubmit { fence_val: 301, submission: 11, ..InFlightSubmit::default() };
    l1.take_for_flight(&mut f2);
    assert!(f2.backs.is_empty(), "only the CPU readback effect moves to flight 1");
    assert!(!f2.retained.is_empty());

    let q1 = Mutex::new(InFlightQueue { entries: VecDeque::from([f1, f2]), ..InFlightQueue::default() });
    let (ready1, _) = drain_ready(&mut q1.lock().unwrap(), 300);
    assert_eq!(ready1.len(), 1);
    let _ = retire_ready(&q1, ready1, |_| {}, |_, _| {}, |_, _| {});
    assert_eq!(weak1.strong_count(), 1, "staging buffer must survive flight 1 retirement during replay");
    assert!(weak1.upgrade().is_some());

    l1.reset();
    assert_eq!(weak1.strong_count(), 1, "flight 2 still holds staging buffer after list reset");
    assert!(weak1.upgrade().is_some());

    let (ready2, _) = drain_ready(&mut q1.lock().unwrap(), 301);
    assert_eq!(ready2.len(), 1);
    let _ = retire_ready(&q1, ready2, |_| {}, |_, _| {}, |_, _| {});
    assert_eq!(weak1.strong_count(), 0, "staging buffer drops once flight 2 retires after reset");
    assert!(weak1.upgrade().is_none());

    let l2 = HostList::new(cmd(961));
    l2.defer_read_back(BufferId::from_parts(961, 1), 0x2000 as *mut u8, super::BackRows::lines(64, 2, 64));
    let weak2 = Arc::downgrade(&l2.deferred.lock().unwrap().backs[0].0.0);
    let mut g1 = InFlightSubmit { fence_val: 400, submission: 12, ..InFlightSubmit::default() };
    l2.take_for_flight(&mut g1);
    let mut g2 = InFlightSubmit { fence_val: 401, submission: 13, ..InFlightSubmit::default() };
    l2.take_for_flight(&mut g2);

    let q2 = Mutex::new(InFlightQueue { entries: VecDeque::from([g1, g2]), ..InFlightQueue::default() });
    let (ready_both, _) = drain_ready(&mut q2.lock().unwrap(), 401);
    assert_eq!(ready_both.len(), 2);
    let _ = retire_ready(&q2, ready_both, |_| {}, |_, _| {}, |_, _| {});
    assert_eq!(weak2.strong_count(), 1, "unreset list retains staging buffer after both flights retire");
    assert!(weak2.upgrade().is_some());

    l2.reset();
    assert_eq!(weak2.strong_count(), 0, "reset releases staging buffer after all flights retired");
    assert!(weak2.upgrade().is_none());
}

mod record_faults {
    use super::cmd;
    use crate::host::linux::{
        ExecBatch, FAILED_SUBMITS, Host, HostList, MockDomainBackend, POISONED_BATCH, RecordFault, Sender,
    };
    use vesuvite_gpu_abi::{CmdFault, CmdListHandle, HostBackend};
    use std::sync::atomic::Ordering;

    fn submits(b: &dyn HostBackend) -> u64 {
        b.submitted_values().iter().sum()
    }

    fn poisoned_batch_row() -> u64 {
        vesuvite_core::faults::snapshot()
            .iter()
            .find(|r| r.subsystem == "gpu.list" && r.name == "poisoned_batch")
            .map_or(0, |r| r.count)
    }

    #[test]
    fn first_fault_wins_and_reset_clears_it() {
        let l = HostList::new(cmd(1201));
        assert_eq!(l.fault_with(None), None);
        let rec = l.recording();
        rec.fail(RecordFault::MissingDepth);
        rec.fail(RecordFault::CopyRange);
        l.fail(RecordFault::CloseFailed);
        assert_eq!(l.fault_with(None), Some(RecordFault::MissingDepth), "the first fault is kept");
        l.reset();
        assert_eq!(l.fault_with(None), None, "reset reopens an unpoisoned recording");
        l.recording().fail(RecordFault::MissingColor { slot: 3 });
        assert_eq!(l.fault_with(None), Some(RecordFault::MissingColor { slot: 3 }));
        l.release();
        assert_eq!(l.fault_with(None), None, "release clears the fault with the rest of the recording");
    }

    #[test]
    fn open_failure_poisons_the_list() {
        let b = FaultBackend::new();
        let l = HostList::new_released(cmd(1202));
        b.open_fails.store(true, Ordering::SeqCst);
        l.open_with(Some(b));
        assert!(!l.released());
        assert_eq!(l.fault_with(Some(b)), Some(RecordFault::OpenFailed));
        b.open_fails.store(false, Ordering::SeqCst);
        l.open_with(Some(b));
        assert_eq!(l.fault_with(Some(b)), None, "a good open starts a clean recording");
    }

    #[test]
    fn poisoned_list_refuses_the_batch_and_counts_failed_submits() {
        let mock = MockDomainBackend::new([0, 1, 2], true, false);
        let host = Host::create_with_backend(mock).expect("mock host");

        let control = HostList::new(cmd(1203));
        let _ = control.recording().cmd();
        let before = submits(mock);
        assert!(host.execute_inner(ExecBatch::Borrowed(&[&control]), 0, crate::queues::GRAPHICS, Sender::Title).is_ok());
        host.flush_submit_worker();
        assert!(submits(mock) > before, "control: a clean recording reaches queue_submit");

        let l = HostList::new(cmd(1204));
        let _ = l.recording().cmd();
        l.recording().fail(RecordFault::MissingResource);
        let failed = FAILED_SUBMITS.load(Ordering::Relaxed);
        let poisoned = POISONED_BATCH.get();
        let before = submits(mock);
        assert!(host.execute_inner(ExecBatch::Borrowed(&[&l]), 0, crate::queues::GRAPHICS, Sender::Title).is_ok());
        host.flush_submit_worker();
        assert_eq!(submits(mock), before, "a poisoned batch never reaches queue_submit");
        assert!(FAILED_SUBMITS.load(Ordering::Relaxed) > failed);
        assert!(POISONED_BATCH.get() > poisoned);
        assert!(poisoned_batch_row() > 0, "the X1 gpu.list/poisoned_batch row is registered");
        assert!(l.released(), "the refused list is released, not left half-sent");
        assert_eq!(l.fault_with(None), None);
        host.quiesce_for_shutdown();
    }

    #[test]
    fn arena_oom_poisons_the_list_and_refuses_its_batch() {
        let mock = MockDomainBackend::new([0, 1, 2], true, false);
        let host = Host::create_with_backend(mock).expect("mock host");
        let l = HostList::new(cmd(1207));
        let _ = l.recording().cmd();
        l.recording().fail(RecordFault::ArenaOom);
        l.recording().fail(RecordFault::MissingResource);
        assert_eq!(l.fault_with(None), Some(RecordFault::ArenaOom), "the arena fault is kept");
        let failed = FAILED_SUBMITS.load(Ordering::Relaxed);
        let poisoned = POISONED_BATCH.get();
        let before = submits(mock);
        assert!(host.execute_inner(ExecBatch::Borrowed(&[&l]), 0, crate::queues::GRAPHICS, Sender::Title).is_ok());
        host.flush_submit_worker();
        assert_eq!(submits(mock), before, "an arena-poisoned batch never reaches queue_submit");
        assert!(FAILED_SUBMITS.load(Ordering::Relaxed) > failed, "counted as a failed submit");
        assert!(POISONED_BATCH.get() > poisoned);
        assert!(l.released(), "the refused list is released, not left half-sent");
        host.quiesce_for_shutdown();
    }

    #[test]
    fn backend_latched_fault_poisons_through_cmd_fault() {
        let b = FaultBackend::new();
        let l = HostList::new(cmd(1205));
        let other = HostList::new(cmd(1206));
        *b.latched.lock().unwrap() = Some((cmd(1205), CmdFault::MissingDepth));
        assert_eq!(l.fault_with(Some(b)), Some(RecordFault::Backend(CmdFault::MissingDepth)));
        assert_eq!(other.fault_with(Some(b)), None, "the latch is per command list");
        l.fail(RecordFault::CloseFailed);
        assert_eq!(l.fault_with(Some(b)), Some(RecordFault::CloseFailed), "a host fault reads first");
        l.release();

        let host = Host::create_with_backend(b).expect("mock host");
        let sent = HostList::new(cmd(1205));
        let _ = sent.recording().cmd();
        let failed = FAILED_SUBMITS.load(Ordering::Relaxed);
        let before = submits(b);
        assert!(host.execute_inner(ExecBatch::Borrowed(&[&sent]), 0, crate::queues::GRAPHICS, Sender::Title).is_ok());
        host.flush_submit_worker();
        assert_eq!(submits(b), before, "the backend-latched list is refused at execute");
        assert!(FAILED_SUBMITS.load(Ordering::Relaxed) > failed);
        assert!(sent.released());
        host.quiesce_for_shutdown();
    }

    struct FaultBackend {
        inner: &'static MockDomainBackend,
        open_fails: std::sync::atomic::AtomicBool,
        latched: std::sync::Mutex<Option<(CmdListHandle, CmdFault)>>,
    }

    impl FaultBackend {
        fn new() -> &'static Self {
            Box::leak(Box::new(Self {
                inner: MockDomainBackend::new([0, 1, 2], true, false),
                open_fails: std::sync::atomic::AtomicBool::new(false),
                latched: std::sync::Mutex::new(None),
            }))
        }
    }

    mod delegate {
        use super::FaultBackend;
        use vesuvite_gpu_abi::*;
        use std::path::Path;
        use std::sync::atomic::Ordering;

        impl HostBackend for FaultBackend {
            fn open_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
                if self.open_fails.load(Ordering::SeqCst) {
                    return Err(BackendError::Other("open refused".into()));
                }
                self.inner.open_cmd_list(cmd)
            }
            fn cmd_fault(&self, cmd: CmdListHandle) -> Option<CmdFault> {
                self.latched.lock().unwrap().filter(|&(c, _)| c == cmd).map(|(_, f)| f)
            }
        fn capabilities(&self) -> DeviceCapabilities { self.inner.capabilities() }
        fn format_supports_rt_uav(&self, format: DxgiFormat) -> bool { self.inner.format_supports_rt_uav(format) }
        fn format_supports_typed_uav_load(&self, format: DxgiFormat) -> bool { self.inner.format_supports_typed_uav_load(format) }
        fn video_memory_info(&self) -> Option<VideoMemoryInfo> { self.inner.video_memory_info() }
        fn device_removed_reason(&self) -> Option<String> { self.inner.device_removed_reason() }
        fn set_buffer_debug_name(&self, buffer: BufferId, name: &str) { self.inner.set_buffer_debug_name(buffer, name) }
        fn set_image_debug_name(&self, image: ImageId, name: &str) { self.inner.set_image_debug_name(image, name) }
        fn set_pipeline_debug_name(&self, pipeline: PipelineId, name: &str) { self.inner.set_pipeline_debug_name(pipeline, name) }
        fn flush_debug_messages(&self) { self.inner.flush_debug_messages() }
        fn wait_idle(&self) { self.inner.wait_idle() }
        fn create_heap(&self, kind: MemoryKind, pool: MemoryPool, size: u64, allow_textures: bool) -> BackendResult<HeapId> { self.inner.create_heap(kind, pool, size, allow_textures) }
        fn destroy_heap(&self, heap: HeapId) { self.inner.destroy_heap(heap) }
        fn create_buffer(&self, kind: MemoryKind, pool: MemoryPool, size: u64, uav: bool, accel_struct: bool) -> BackendResult<BufferId> { self.inner.create_buffer(kind, pool, size, uav, accel_struct) }
        fn create_placed_buffer(&self, heap: HeapId, offset: u64, size: u64, uav: bool) -> BackendResult<BufferId> { self.inner.create_placed_buffer(heap, offset, size, uav) }
        fn create_reserved_buffer(&self, size: u64, initial_state: u32) -> BackendResult<BufferId> { self.inner.create_reserved_buffer(size, initial_state) }
        fn destroy_buffer(&self, buffer: BufferId) { self.inner.destroy_buffer(buffer) }
        fn buffer_gpu_address(&self, buffer: BufferId) -> u64 { self.inner.buffer_gpu_address(buffer) }
        fn buffer_mapped_ptr(&self, buffer: BufferId) -> Option<*mut u8> { self.inner.buffer_mapped_ptr(buffer) }
        fn buffer_desc(&self, buffer: BufferId) -> ResourceDesc { self.inner.buffer_desc(buffer) }
        fn queue_bind_sparse(&self, queue: QueueKind, ops: &[SparseBindOp], wait_fence: Option<(FenceHandle, u64)>, signal_fence: Option<(FenceHandle, u64)>) -> BackendResult<()> { self.inner.queue_bind_sparse(queue, ops, wait_fence, signal_fence) }
        fn create_image(&self, pool: MemoryPool, desc: &ResourceDesc, initial_layout: u32, castable_formats: &[DxgiFormat], clear_value: Option<ClearValue>) -> BackendResult<ImageId> { self.inner.create_image(pool, desc, initial_layout, castable_formats, clear_value) }
        fn create_placed_image(&self, heap: HeapId, offset: u64, desc: &ResourceDesc, initial_layout: u32, castable_formats: &[DxgiFormat], clear_value: Option<ClearValue>) -> BackendResult<ImageId> { self.inner.create_placed_image(heap, offset, desc, initial_layout, castable_formats, clear_value) }
        fn alloc_streamed_image(&self, desc: &ResourceDesc, initial_state: u32, may_grow: bool) -> BackendResult<(ImageId, StreamedAllocInfo)> { self.inner.alloc_streamed_image(desc, initial_state, may_grow) }
        fn streamed_allocator_stats(&self) -> Option<StreamedStats> { self.inner.streamed_allocator_stats() }
        fn destroy_image(&self, image: ImageId) { self.inner.destroy_image(image) }
        fn image_desc(&self, image: ImageId) -> ResourceDesc { self.inner.image_desc(image) }
        fn resource_allocation_info(&self, desc: &ResourceDesc) -> (u64, u64) { self.inner.resource_allocation_info(desc) }
        fn alias_requirements(&self, desc: &ResourceDesc, castable_formats: &[DxgiFormat]) -> Option<(u64, u64, u32)> { self.inner.alias_requirements(desc, castable_formats) }
        fn copyable_footprints(&self, desc: &ResourceDesc, first_sub: u32, num_subs: u32, base_offset: u64, out: &mut [PlacedSubresourceFootprint]) -> u64 { self.inner.copyable_footprints(desc, first_sub, num_subs, base_offset, out) }
        fn create_descriptor_heap(&self, kind: DescHeapKind, count: u32) -> BackendResult<(DescHeapHandle, DescHeapInfo)> { self.inner.create_descriptor_heap(kind, count) }
        fn clear_final_slots(&self, slots: &[u32]) { self.inner.clear_final_slots(slots); }
        fn destroy_descriptor_heap(&self, heap: DescHeapHandle) { self.inner.destroy_descriptor_heap(heap) }
        fn write_cbv(&self, heap: DescHeapHandle, slot: u32, desc: &CbvDesc) { self.inner.write_cbv(heap, slot, desc) }
        fn write_srv_buffer(&self, heap: DescHeapHandle, slot: u32, buffer: BufferId, desc: &BufferSrvDesc) { self.inner.write_srv_buffer(heap, slot, buffer, desc) }
        fn write_srv_image(&self, heap: DescHeapHandle, slot: u32, image: ImageId, desc: &ImageSrvDesc) { self.inner.write_srv_image(heap, slot, image, desc) }
        fn write_srv_accel_struct(&self, heap: DescHeapHandle, slot: u32, tlas_gpu_va: u64) -> bool { self.inner.write_srv_accel_struct(heap, slot, tlas_gpu_va) }
        fn write_uav_buffer(&self, heap: DescHeapHandle, slot: u32, buffer: BufferId, desc: &BufferUavDesc) { self.inner.write_uav_buffer(heap, slot, buffer, desc) }
        fn write_uav_image(&self, heap: DescHeapHandle, slot: u32, image: ImageId, desc: &ImageUavDesc) { self.inner.write_uav_image(heap, slot, image, desc) }
        fn write_null_srv(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat) { self.inner.write_null_srv(heap, slot, dimension, format) }
        fn write_null_uav(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat) { self.inner.write_null_uav(heap, slot, dimension, format) }
        fn write_sampler(&self, heap: DescHeapHandle, slot: u32, desc: &SamplerDesc) { self.inner.write_sampler(heap, slot, desc) }
        fn create_graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> BackendResult<PipelineId> { self.inner.create_graphics_pipeline(desc) }
        fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> BackendResult<PipelineId> { self.inner.create_compute_pipeline(desc) }
        fn destroy_pipeline(&self, pipeline: PipelineId) { self.inner.destroy_pipeline(pipeline) }
        fn pipeline_cache_set_dir(&self, dir: &Path) { self.inner.pipeline_cache_set_dir(dir) }
        fn pipeline_cache_flush(&self) { self.inner.pipeline_cache_flush() }
        fn create_command_signature(&self, kind: IndirectKind, byte_stride: u32) -> BackendResult<CmdSigHandle> { self.inner.create_command_signature(kind, byte_stride) }
        fn destroy_command_signature(&self, sig: CmdSigHandle) { self.inner.destroy_command_signature(sig) }
        fn create_cmd_list(&self, queue: QueueKind, initially_open: bool) -> BackendResult<CmdListHandle> { self.inner.create_cmd_list(queue, initially_open) }
        fn close_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> { self.inner.close_cmd_list(cmd) }
        fn destroy_cmd_list(&self, cmd: CmdListHandle) { self.inner.destroy_cmd_list(cmd) }
        fn create_helper_cmd_list(&self, queue: QueueKind) -> BackendResult<CmdListHandle> { self.inner.create_helper_cmd_list(queue) }
        fn open_helper_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> { self.inner.open_helper_cmd_list(cmd) }
        fn create_fence(&self, initial_value: u64) -> BackendResult<FenceHandle> { self.inner.create_fence(initial_value) }
        fn destroy_fence(&self, fence: FenceHandle) { self.inner.destroy_fence(fence) }
        fn fence_completed_value(&self, fence: FenceHandle) -> u64 { self.inner.fence_completed_value(fence) }
        fn fence_wait_cpu(&self, fence: FenceHandle, value: u64, timeout_ns: u64) -> BackendResult<bool> { self.inner.fence_wait_cpu(fence, value, timeout_ns) }
        fn queue_submit(&self, queue: QueueKind, lists: &[CmdListHandle], waits: &[(FenceHandle, u64)], signals: &[(FenceHandle, u64)]) -> BackendResult<()> { self.inner.queue_submit(queue, lists, waits, signals) }
        fn reserve_submit(&self, queue: QueueKind) -> BackendResult<SubmitReservation> { self.inner.reserve_submit(queue) }
        fn queue_submit_reserved(&self, reserved: Vec<SubmitReservation>, lists: &[CmdListHandle], waits: &[(FenceHandle, u64)], signals: &[(FenceHandle, u64)]) -> BackendResult<()> { self.inner.queue_submit_reserved(reserved, lists, waits, signals) }
        fn queue_submit_reserved_with_accept(&self, reserved: Vec<SubmitReservation>, lists: &[CmdListHandle], waits: &[(FenceHandle, u64)], signals: &[(FenceHandle, u64)], on_accepted: &mut dyn FnMut()) -> BackendResult<()> { self.inner.queue_submit_reserved_with_accept(reserved, lists, waits, signals, on_accepted) }
        fn queue_signal(&self, queue: QueueKind, fence: FenceHandle, value: u64) -> BackendResult<()> { self.inner.queue_signal(queue, fence, value) }
        fn queue_wait(&self, queue: QueueKind, fence: FenceHandle, value: u64) -> BackendResult<()> { self.inner.queue_wait(queue, fence, value) }
        fn queue_clock(&self, queue: QueueKind) -> Option<(u64, u64)> { self.inner.queue_clock(queue) }
        fn submitted_values(&self) -> [u64; 3] { self.inner.submitted_values() }
        fn completed_values(&self) -> [u64; 3] { self.inner.completed_values() }
        fn cmd_barrier(&self, cmd: CmdListHandle, globals: &[GlobalBarrier], textures: &[TextureBarrier], buffers: &[BufferBarrier]) { self.inner.cmd_barrier(cmd, globals, textures, buffers) }
        fn cmd_legacy_barriers(&self, cmd: CmdListHandle, barriers: &[LegacyBarrier]) { self.inner.cmd_legacy_barriers(cmd, barriers) }
        fn cmd_set_render_targets(&self, cmd: CmdListHandle, color: &[(ImageId, RtvDesc)], depth: Option<(ImageId, DsvDesc)>) { self.inner.cmd_set_render_targets(cmd, color, depth) }
        fn cmd_clear_rtv(&self, cmd: CmdListHandle, image: ImageId, desc: &RtvDesc, rgba: [f32; 4], rects: &[Rect]) { self.inner.cmd_clear_rtv(cmd, image, desc, rgba, rects) }
        fn cmd_clear_dsv(&self, cmd: CmdListHandle, image: ImageId, desc: &DsvDesc, flags: u32, depth: f32, stencil: u8, rects: &[Rect]) { self.inner.cmd_clear_dsv(cmd, image, desc, flags, depth, stencil, rects) }
        fn cmd_set_viewports(&self, cmd: CmdListHandle, viewports: &[Viewport]) { self.inner.cmd_set_viewports(cmd, viewports) }
        fn cmd_set_scissors(&self, cmd: CmdListHandle, rects: &[Rect]) { self.inner.cmd_set_scissors(cmd, rects) }
        fn cmd_set_blend_factor(&self, cmd: CmdListHandle, factor: [f32; 4]) { self.inner.cmd_set_blend_factor(cmd, factor) }
        fn cmd_set_stencil_ref(&self, cmd: CmdListHandle, reference: u32) { self.inner.cmd_set_stencil_ref(cmd, reference) }
        fn cmd_set_depth_bounds(&self, cmd: CmdListHandle, min: f32, max: f32) { self.inner.cmd_set_depth_bounds(cmd, min, max) }
        fn cmd_set_primitive_topology(&self, cmd: CmdListHandle, topology: u32) { self.inner.cmd_set_primitive_topology(cmd, topology) }
        fn cmd_set_pipeline(&self, cmd: CmdListHandle, pipeline: PipelineId) { self.inner.cmd_set_pipeline(cmd, pipeline) }
        fn cmd_set_descriptor_heaps(&self, cmd: CmdListHandle, view_heap: Option<DescHeapHandle>, sampler_heap: Option<DescHeapHandle>) { self.inner.cmd_set_descriptor_heaps(cmd, view_heap, sampler_heap) }
        fn cmd_set_root_constants(&self, cmd: CmdListHandle, compute: bool, param_idx: u32, values: &[u32], dest_offset: u32) { self.inner.cmd_set_root_constants(cmd, compute, param_idx, values, dest_offset) }
        fn cmd_set_vertex_buffers(&self, cmd: CmdListHandle, start_slot: u32, views: &[VertexBufferView]) { self.inner.cmd_set_vertex_buffers(cmd, start_slot, views) }
        fn cmd_set_index_buffer(&self, cmd: CmdListHandle, view: Option<IndexBufferView>) { self.inner.cmd_set_index_buffer(cmd, view) }
        fn cmd_draw_instanced(&self, cmd: CmdListHandle, vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32) -> bool { self.inner.cmd_draw_instanced(cmd, vertex_count, instance_count, start_vertex, start_instance) }
        fn cmd_draw_indexed_instanced(&self, cmd: CmdListHandle, index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32, start_instance: u32) -> bool { self.inner.cmd_draw_indexed_instanced(cmd, index_count, instance_count, start_index, base_vertex, start_instance) }
        fn cmd_dispatch(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) { self.inner.cmd_dispatch(cmd, x, y, z) }
        fn cmd_dispatch_mesh(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) -> bool { self.inner.cmd_dispatch_mesh(cmd, x, y, z) }
        fn cmd_execute_indirect(&self, cmd: CmdListHandle, sig: CmdSigHandle, max_count: u32, arg_buf: BufferId, arg_offset: u64, count_buf: Option<(BufferId, u64)>) { self.inner.cmd_execute_indirect(cmd, sig, max_count, arg_buf, arg_offset, count_buf) }
        fn cmd_copy_buffer_region(&self, cmd: CmdListHandle, dst: BufferId, dst_offset: u64, src: BufferId, src_offset: u64, bytes: u64) { self.inner.cmd_copy_buffer_region(cmd, dst, dst_offset, src, src_offset, bytes) }
        fn cmd_copy_image_whole(&self, cmd: CmdListHandle, dst: ImageId, src: ImageId) { self.inner.cmd_copy_image_whole(cmd, dst, src) }
        fn cmd_copy_buffer_whole(&self, cmd: CmdListHandle, dst: BufferId, src: BufferId) { self.inner.cmd_copy_buffer_whole(cmd, dst, src) }
        fn cmd_copy_texture_region(&self, cmd: CmdListHandle, dst: &TextureCopyLocation, dst_xyz: [u32; 3], src: &TextureCopyLocation, src_box: Option<Box3d>) { self.inner.cmd_copy_texture_region(cmd, dst, dst_xyz, src, src_box) }
        fn cmd_resolve_subresource(&self, cmd: CmdListHandle, dst: ImageId, dst_sub: u32, src: ImageId, src_sub: u32, format: DxgiFormat) { self.inner.cmd_resolve_subresource(cmd, dst, dst_sub, src, src_sub, format) }
        fn cmd_write_buffer_immediate(&self, cmd: CmdListHandle, buffer: BufferId, offset: u64, value: u32, bottom_of_pipe: bool) { self.inner.cmd_write_buffer_immediate(cmd, buffer, offset, value, bottom_of_pipe) }
        fn create_query_pool(&self, kind: QueryKind, count: u32) -> BackendResult<QueryPoolHandle> { self.inner.create_query_pool(kind, count) }
        fn destroy_query_pool(&self, pool: QueryPoolHandle) { self.inner.destroy_query_pool(pool) }
        fn cmd_begin_query(&self, cmd: CmdListHandle, pool: QueryPoolHandle, kind: QueryKind, index: u32) { self.inner.cmd_begin_query(cmd, pool, kind, index) }
        fn cmd_end_query(&self, cmd: CmdListHandle, pool: QueryPoolHandle, kind: QueryKind, index: u32) { self.inner.cmd_end_query(cmd, pool, kind, index) }
        fn cmd_write_timestamp(&self, cmd: CmdListHandle, pool: QueryPoolHandle, index: u32) { self.inner.cmd_write_timestamp(cmd, pool, index) }
        fn cmd_resolve_query_data(&self, cmd: CmdListHandle, pool: QueryPoolHandle, kind: QueryKind, start: u32, count: u32, dst: BufferId, dst_offset: u64) { self.inner.cmd_resolve_query_data(cmd, pool, kind, start, count, dst, dst_offset) }
        fn cmd_sum_counts(&self, cmd: CmdListHandle, dst: BufferId, sums: &[CountSum], pieces: &[CountPiece]) -> bool { self.inner.cmd_sum_counts(cmd, dst, sums, pieces) }
        fn query_refusals(&self) -> QueryRefusals { self.inner.query_refusals() }
        fn cmd_begin_event(&self, cmd: CmdListHandle, name: &str) { self.inner.cmd_begin_event(cmd, name) }
        fn cmd_end_event(&self, cmd: CmdListHandle) { self.inner.cmd_end_event(cmd) }
        fn cmd_set_marker(&self, cmd: CmdListHandle, name: &str) { self.inner.cmd_set_marker(cmd, name) }
        fn cmd_clamp_indirect(&self, cmd: CmdListHandle, params: &IndirectClampParams, src_args_va: u64, count_va: u64, dst_args_va: u64, budget_va: u64) { self.inner.cmd_clamp_indirect(cmd, params, src_args_va, count_va, dst_args_va, budget_va) }
        fn cmd_card_compare(&self, cmd: CmdListHandle, desc: &CardComparePassDesc) { self.inner.cmd_card_compare(cmd, desc) }
        fn cmd_card_fetch(&self, cmd: CmdListHandle, desc: &CardFetchPassDesc) { self.inner.cmd_card_fetch(cmd, desc) }
        fn cmd_draw_depth_plane(&self, cmd: CmdListHandle, twin: ImageId, depth: ImageId, depth_format: DxgiFormat, sixteen_bit_steps: bool) { self.inner.cmd_draw_depth_plane(cmd, twin, depth, depth_format, sixteen_bit_steps) }
        fn cmd_present_plane(&self, cmd: CmdListHandle, back: ImageId, back_size: [u32; 2], back_format: DxgiFormat, src: ImageId, src_format: DxgiFormat, blend: bool, exposure_mul: f32, paper_white_nits: f32, flags: u32) { self.inner.cmd_present_plane(cmd, back, back_size, back_format, src, src_format, blend, exposure_mul, paper_white_nits, flags) }
        fn cmd_nis_sharpen(&self, cmd: CmdListHandle, src: ImageId, dst: ImageId, format: DxgiFormat, config_words: &[u32; 28], width: u32, height: u32, hdr: bool) -> BackendResult<()> { self.inner.cmd_nis_sharpen(cmd, src, dst, format, config_words, width, height, hdr) }
        fn cmd_rt_decode_indices(&self, cmd: CmdListHandle, triangles: u32, swap: bool, bias: u32, src_va: u64, dst_va: u64) { self.inner.cmd_rt_decode_indices(cmd, triangles, swap, bias, src_va, dst_va) }
        fn cmd_rt_decode_positions(&self, cmd: CmdListHandle, vertices: u32, stride: u32, header_va: u64, src_va: u64, dst_va: u64) { self.inner.cmd_rt_decode_positions(cmd, vertices, stride, header_va, src_va, dst_va) }
        fn cmd_rt_build_instances(&self, cmd: CmdListHandle, params: &RtInstancesPassDesc) { self.inner.cmd_rt_build_instances(cmd, params) }
        fn cmd_rt_copy_triangles(&self, cmd: CmdListHandle, params: &RtTrianglesPassDesc) { self.inner.cmd_rt_copy_triangles(cmd, params) }
        fn cmd_rt_copy_pool(&self, cmd: CmdListHandle, dst_offset: u32, src_offset: u32, dwords: u32, pool_va: u64) { self.inner.cmd_rt_copy_pool(cmd, dst_offset, src_offset, dwords, pool_va) }
        fn rt_prebuild_info(&self, inputs: &AccelStructInputs, flags: u32) -> BackendResult<AccelStructPrebuildInfo> { self.inner.rt_prebuild_info(inputs, flags) }
        fn create_accel_struct(&self, level: AccelStructLevel, buffer: BufferId, offset: u64, size: u64) -> BackendResult<AccelStructHandle> { self.inner.create_accel_struct(level, buffer, offset, size) }
        fn destroy_accel_struct(&self, accel: AccelStructHandle) { self.inner.destroy_accel_struct(accel) }
        fn accel_struct_gpu_address(&self, accel: AccelStructHandle) -> u64 { self.inner.accel_struct_gpu_address(accel) }
        fn cmd_build_accel_struct(&self, cmd: CmdListHandle, dst: AccelStructHandle, src: Option<AccelStructHandle>, inputs: &AccelStructInputs, flags: u32, scratch_va: u64, postbuild: Option<(BufferId, u64)>) { self.inner.cmd_build_accel_struct(cmd, dst, src, inputs, flags, scratch_va, postbuild) }
        fn cmd_copy_accel_struct(&self, cmd: CmdListHandle, dst: AccelStructHandle, src: AccelStructHandle, mode: AccelStructCopyMode) { self.inner.cmd_copy_accel_struct(cmd, dst, src, mode) }
        fn cmd_emit_accel_struct_postbuild_info(&self, cmd: CmdListHandle, accel: AccelStructHandle, kind: RtPostbuildInfoKind, dst: BufferId, dst_offset: u64) { self.inner.cmd_emit_accel_struct_postbuild_info(cmd, accel, kind, dst, dst_offset) }
        fn cmd_build_accel_structs(&self, cmd: CmdListHandle, builds: &[AccelStructBuild<'_>]) { self.inner.cmd_build_accel_structs(cmd, builds) }
        fn cmd_write_accel_struct_compacted_sizes(&self, cmd: CmdListHandle, accels: &[AccelStructHandle], dst: BufferId, dst_offset: u64) { self.inner.cmd_write_accel_struct_compacted_sizes(cmd, accels, dst, dst_offset) }
        fn hdr_display_info(&self) -> Option<[f32; 3]> { self.inner.hdr_display_info() }
        fn create_swapchain(&self, width: u32, height: u32, format: DxgiFormat, hdr10: bool) -> BackendResult<SwapchainHandle> { self.inner.create_swapchain(width, height, format, hdr10) }
        fn resize_swapchain(&self, swapchain: SwapchainHandle, width: u32, height: u32, format: DxgiFormat, hdr10: bool) -> BackendResult<()> { self.inner.resize_swapchain(swapchain, width, height, format, hdr10) }
        fn destroy_swapchain(&self, swapchain: SwapchainHandle) { self.inner.destroy_swapchain(swapchain) }
        fn swapchain_acquire_next(&self, swapchain: SwapchainHandle) -> BackendResult<(u32, ImageId)> { self.inner.swapchain_acquire_next(swapchain) }
        fn swapchain_bind_writer(&self, swapchain: SwapchainHandle, image_index: u32, cmd: CmdListHandle) -> BackendResult<()> { self.inner.swapchain_bind_writer(swapchain, image_index, cmd) }
        fn swapchain_present(&self, swapchain: SwapchainHandle, image_index: u32, tearing: bool, frame_id: u64) -> BackendResult<PresentStatus> { self.inner.swapchain_present(swapchain, image_index, tearing, frame_id) }
        fn swapchain_client_size(&self, swapchain: SwapchainHandle) -> Option<[u32; 2]> { self.inner.swapchain_client_size(swapchain) }
        fn swapchain_dpi(&self, swapchain: SwapchainHandle) -> Option<(u32, u32)> { self.inner.swapchain_dpi(swapchain) }
        fn swapchain_toggle_fullscreen(&self, swapchain: SwapchainHandle) { self.inner.swapchain_toggle_fullscreen(swapchain) }
        fn upscaler_prepare(&self) -> UpscalerCaps { self.inner.upscaler_prepare() }
        fn upscaler_create(&self, cmd: CmdListHandle, desc: &UpscalerCreateDesc) -> BackendResult<UpscalerHandle> { self.inner.upscaler_create(cmd, desc) }
        fn upscaler_evaluate(&self, cmd: CmdListHandle, handle: UpscalerHandle, eval: &UpscalerEvalDesc) -> BackendResult<()> { self.inner.upscaler_evaluate(cmd, handle, eval) }
        fn upscaler_destroy(&self, handle: UpscalerHandle) { self.inner.upscaler_destroy(handle) }
        fn framegen_caps(&self) -> FrameGenCaps { self.inner.framegen_caps() }
        fn framegen_create(&self, cmd: CmdListHandle, desc: &FrameGenCreateDesc) -> BackendResult<FrameGenHandle> { self.inner.framegen_create(cmd, desc) }
        fn framegen_evaluate(&self, cmd: CmdListHandle, handle: FrameGenHandle, eval: &FrameGenEvalDesc) -> BackendResult<()> { self.inner.framegen_evaluate(cmd, handle, eval) }
        fn framegen_destroy(&self, handle: FrameGenHandle) { self.inner.framegen_destroy(handle) }
        fn reflex_set_sleep_mode(&self, swapchain: Option<SwapchainHandle>, low_latency: bool, boost: bool, min_interval_us: u32) -> bool { self.inner.reflex_set_sleep_mode(swapchain, low_latency, boost, min_interval_us) }
        fn reflex_sleep(&self, swapchain: Option<SwapchainHandle>, frame_id: u64) -> bool { self.inner.reflex_sleep(swapchain, frame_id) }
        fn reflex_set_marker(&self, swapchain: Option<SwapchainHandle>, frame_id: u64, kind: LatencyMarkerKind) -> bool { self.inner.reflex_set_marker(swapchain, frame_id, kind) }
        }
    }
}

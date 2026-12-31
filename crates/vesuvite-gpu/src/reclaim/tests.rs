use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use vesuvite_gpu_abi::QueueKind;

use super::{EpochReport, KINDS, QueueSlot, ReclaimEpoch, Reclaimed, in_release_order, live_too_long, release};

fn ready(reaped: super::Reaped<u32>) -> Vec<u32> {
    reaped.ready
}

#[test]
fn queue_slots_index_the_completed_vector() {
    assert_eq!(QueueSlot::ALL.map(QueueSlot::index), [0, 1, 2]);
    assert_eq!(QueueSlot::of_kind(QueueKind::Graphics, false), QueueSlot::Gfx);
    assert_eq!(QueueSlot::of_kind(QueueKind::Compute, false), QueueSlot::Compute);
    assert_eq!(QueueSlot::of_kind(QueueKind::Copy, false), QueueSlot::Copy);
}

#[test]
fn in_order_slot_reap_gives_back_in_retire_order() {
    let epoch = ReclaimEpoch::<u32>::new();
    assert!(ready(epoch.retire(epoch.ticket([1, 0, 0]), 1)).is_empty());
    assert!(ready(epoch.retire(epoch.ticket([2, 0, 0]), 2)).is_empty());
    assert!(ready(epoch.retire(epoch.ticket([3, 0, 0]), 3)).is_empty());
    assert_eq!(ready(epoch.reap([1, 0, 0])), vec![1]);
    assert_eq!(ready(epoch.reap([3, 0, 0])), vec![2, 3]);
    assert_eq!(epoch.report().waiting, 0);
}

#[test]
fn out_of_order_slots_reap_independently() {
    let epoch = ReclaimEpoch::<u32>::new();
    let _ = epoch.retire(epoch.ticket([5, 0, 0]), 10);
    let _ = epoch.retire(epoch.ticket([0, 0, 3]), 11);
    let _ = epoch.retire(epoch.ticket([0, 4, 0]), 12);
    let _ = epoch.retire(epoch.ticket([5, 4, 3]), 13);
    assert_eq!(ready(epoch.reap([0, 0, 3])), vec![11]);
    assert_eq!(ready(epoch.reap([0, 4, 0])), vec![12]);
    assert_eq!(epoch.completed(), [0, 4, 3]);
    assert_eq!(ready(epoch.reap([5, 0, 0])), vec![10, 13]);
    assert_eq!(epoch.report().waiting, 0);
}

#[test]
fn completed_never_goes_back() {
    let epoch = ReclaimEpoch::<u32>::new();
    let _ = epoch.reap([7, 7, 7]);
    let _ = epoch.reap([1, 2, 3]);
    assert_eq!(epoch.completed(), [7, 7, 7]);
    assert_eq!(ready(epoch.retire(epoch.ticket([7, 7, 7]), 1)), vec![1]);
    assert!(ready(epoch.retire(epoch.ticket([8, 0, 0]), 2)).is_empty());
}

#[test]
fn a_slot_that_stays_behind_never_reaps() {
    let epoch = ReclaimEpoch::<u32>::new();
    let _ = epoch.retire(epoch.ticket([1, 1, 1]), 1);
    for gfx in 1..100 {
        assert!(ready(epoch.reap([gfx, gfx, 0])).is_empty());
    }
    assert_eq!(ready(epoch.reap([0, 0, 1])), vec![1]);
}

#[test]
fn merged_compute_aliases_graphics() {
    let epoch = ReclaimEpoch::<u32>::new();
    let submitted = QueueSlot::fold([6, 0, 2], true);
    assert_eq!(submitted, [6, 6, 2]);
    assert_eq!(QueueSlot::of_kind(QueueKind::Compute, true), QueueSlot::Gfx);
    let _ = epoch.retire(epoch.ticket(submitted), 1);
    assert!(ready(epoch.reap(QueueSlot::fold([5, 99, 2], true))).is_empty());
    assert_eq!(ready(epoch.reap(QueueSlot::fold([6, 0, 2], true))), vec![1]);
    assert_eq!(QueueSlot::fold([6, 1, 2], false), [6, 1, 2]);
}

#[test]
fn a_live_list_holds_back_what_ended_after_it_was_made_live() {
    let epoch = ReclaimEpoch::<u32>::new();
    let early = epoch.retire(epoch.ticket([0; 3]), 1);
    assert_eq!(early.ready, vec![1]);
    let a = epoch.begin();
    let b = epoch.begin();
    let held = epoch.retire(epoch.ticket([0; 3]), 2);
    assert!(held.ready.is_empty());
    assert_eq!(epoch.backlog().waiting(), 1);
    assert_eq!(epoch.backlog().oldest.map(|o| (o.serial, o.span)), Some((a, b - a)));
    assert!(ready(epoch.end(b)).is_empty());
    let c = epoch.begin();
    assert!(c > b);
    assert_eq!(ready(epoch.end(a)), vec![2]);
    let _ = epoch.end(c);
    assert_eq!(epoch.report(), EpochReport { waiting: 0, live: 0, oldest: None, serial: c, kinds: [0; KINDS] });
}

#[test]
fn a_list_made_live_after_the_ticket_does_not_hold_it_back() {
    let epoch = ReclaimEpoch::<u32>::new();
    let a = epoch.begin();
    let ticket = epoch.ticket([0; 3]);
    let later = epoch.begin();
    let _ = epoch.retire(ticket, 1);
    assert_eq!(ready(epoch.end(a)), vec![1]);
    let _ = epoch.end(later);
}

#[test]
fn lists_and_queues_both_gate() {
    let epoch = ReclaimEpoch::<u32>::new();
    let live = epoch.begin();
    let _ = epoch.retire(epoch.ticket([2, 0, 0]), 1);
    assert!(ready(epoch.reap([2, 0, 0])).is_empty());
    assert_eq!(ready(epoch.end(live)), vec![1]);
    let live = epoch.begin();
    let _ = epoch.retire(epoch.ticket([3, 0, 0]), 2);
    assert!(ready(epoch.end(live)).is_empty());
    assert_eq!(epoch.report().waiting, 1);
    assert_eq!(ready(epoch.reap([3, 0, 0])), vec![2]);
}

#[test]
fn racing_tickets_keep_lists_in_stamp_order() {
    let epoch = ReclaimEpoch::<u32>::new();
    let early = epoch.ticket([0; 3]);
    let a = epoch.begin();
    let late = epoch.ticket([0; 3]);
    let _ = epoch.retire(late, 1);
    let _ = epoch.retire(early, 2);
    assert!(ready(epoch.reap([0; 3])).is_empty());
    assert_eq!(ready(epoch.end(a)), vec![1, 2]);
}

#[test]
fn staged_view_grace_is_preserved_through_the_host_epoch() {
    struct Counted(Arc<AtomicUsize>);
    impl Drop for Counted {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let dropped = Arc::new(AtomicUsize::new(0));
    let epoch = host_epoch();
    let list = epoch.begin();
    let items = (0..3).map(|_| Reclaimed::boxed(Counted(Arc::clone(&dropped))));
    let held = epoch.retire_now([0; 3], items);
    assert!(held.ready.is_empty());
    assert_eq!(epoch.report().waiting, 3);
    assert_eq!(epoch.report().kinds[0], 3);
    assert_eq!(dropped.load(Ordering::SeqCst), 0);
    let given = epoch.end(list);
    assert_eq!(given.ready.len(), 3);
    release(given.ready);
    assert_eq!(dropped.load(Ordering::SeqCst), 3);
    assert_eq!(epoch.report().kinds, [0; KINDS]);
}

fn host_epoch() -> ReclaimEpoch<Reclaimed> {
    ReclaimEpoch::with_kinds(Reclaimed::kind)
}

#[test]
fn a_waiting_item_of_the_host_epoch_keeps_its_size() {
    let (item, entry) = (24, 56);
    assert_eq!(size_of::<Reclaimed>(), item);
    assert_eq!(size_of::<(super::EpochTicket, Reclaimed)>(), entry);
}

#[test]
fn retire_now_stamps_the_ticket_under_its_own_lock() {
    let epoch = ReclaimEpoch::<u32>::new();
    let a = epoch.begin();
    let held = epoch.retire_now([0; 3], [1]);
    assert!(held.ready.is_empty(), "the list live at the retire holds it");
    let later = epoch.begin();
    assert_eq!(ready(epoch.end(a)), vec![1], "a list made live after the retire does not");
    let _ = epoch.end(later);
    assert_eq!(ready(epoch.retire_now([0; 3], [2, 3])), vec![2, 3], "nothing live, no queue to wait for: given back at once");
    let _ = epoch.reap([4, 0, 0]);
    assert_eq!(ready(epoch.retire_now([4, 0, 0], [5])), vec![5]);
    assert!(ready(epoch.retire_now([5, 0, 0], [6])).is_empty());
}

#[test]
fn the_lock_is_free_while_items_are_collected_and_while_they_are_dropped() {
    struct Checked(&'static ReclaimEpoch<Reclaimed>, Arc<AtomicUsize>);
    impl Drop for Checked {
        fn drop(&mut self) {
            assert!(self.0.inner.try_lock().is_ok(), "dropped under the epoch's lock");
            self.1.fetch_add(1, Ordering::SeqCst);
        }
    }
    static EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::with_kinds(Reclaimed::kind);
    let dropped = Arc::new(AtomicUsize::new(0));
    let list = EPOCH.begin();
    let items = (0..40).map(|_| {
        assert!(EPOCH.inner.try_lock().is_ok(), "the caller's iterator ran under the epoch's lock");
        Reclaimed::boxed(Checked(&EPOCH, Arc::clone(&dropped)))
    });
    assert!(EPOCH.retire_now([0; 3], items).ready.is_empty());
    let ticket = EPOCH.ticket([0; 3]);
    let more = (0..2).map(|_| {
        assert!(EPOCH.inner.try_lock().is_ok());
        Reclaimed::boxed(Checked(&EPOCH, Arc::clone(&dropped)))
    });
    assert!(EPOCH.retire_all(ticket, more).ready.is_empty());
    assert_eq!(EPOCH.report().kinds[0], 42);
    release(EPOCH.end(list).ready);
    assert_eq!(dropped.load(Ordering::SeqCst), 42);
    assert_eq!(EPOCH.report().waiting, 0);
}

#[test]
fn heaps_are_released_last_and_every_kind_is_counted_while_it_waits() {
    use vesuvite_gpu_abi::{AccelStructHandle, BufferId, HeapId, ImageId, PipelineId};
    let epoch = host_epoch();
    let list = epoch.begin();
    let items = [
        Reclaimed::Heap(HeapId::from_parts(1, 1)),
        Reclaimed::Image(ImageId::from_parts(2, 1)),
        Reclaimed::boxed(()),
        Reclaimed::Buffer(BufferId::from_parts(3, 1)),
        Reclaimed::AccelStruct(AccelStructHandle::from_parts(4, 1)),
        Reclaimed::Pipeline(PipelineId::from_parts(5, 1)),
        Reclaimed::Object(crate::host::Unsent(Box::new(()))),
        Reclaimed::Heap(HeapId::from_parts(6, 1)),
    ];
    assert!(epoch.retire_now([0; 3], items).ready.is_empty());
    assert_eq!(epoch.report().kinds, [1, 1, 1, 1, 1, 1, 2]);
    assert_eq!(epoch.report().waiting, 8);
    let order: Vec<usize> = in_release_order(epoch.end(list).ready).iter().map(Reclaimed::kind).collect();
    assert_eq!(order, [0, 1, 2, 3, 4, 5, 6, 6]);
    assert_eq!(epoch.report().kinds, [0; KINDS]);
}

#[test]
fn live_handle_begins_once_and_ends_on_drop() {
    let mut live = super::Live::default();
    assert_eq!(live.serial(), 0);
    let serial = live.begin();
    assert_ne!(serial, 0);
    assert_eq!(live.begin(), serial);
    assert!(super::HOST.report().serial >= serial);
    live.end();
    assert_eq!(live.serial(), 0);
    let again = live.begin();
    assert!(again > serial);
    drop(live);
}

/// Every interleaving of `threads`' steps, each thread's in its own order.
pub(crate) fn schedules<S: Copy>(threads: &[&[S]]) -> Vec<Vec<S>> {
    fn go<S: Copy>(threads: &[&[S]], at: &mut [usize], order: &mut Vec<S>, all: &mut Vec<Vec<S>>) {
        let mut any = false;
        for t in 0..threads.len() {
            if let Some(&step) = threads[t].get(at[t]) {
                any = true;
                order.push(step);
                at[t] += 1;
                go(threads, at, order, all);
                at[t] -= 1;
                order.pop();
            }
        }
        if !any {
            all.push(order.clone());
        }
    }
    let mut all = Vec::new();
    go(threads, &mut vec![0; threads.len()], &mut Vec::new(), &mut all);
    all
}

#[test]
fn schedules_are_every_interleaving() {
    assert_eq!(schedules::<u8>(&[&[1, 2], &[3]]), [vec![1, 2, 3], vec![1, 3, 2], vec![3, 1, 2]]);
    assert_eq!(schedules::<u8>(&[&[0; 4], &[0; 3], &[0; 2]]).len(), 1_260);
}

#[test]
fn the_frontier_is_the_oldest_live_serial_or_the_next_to_be_given() {
    let epoch = ReclaimEpoch::<u32>::new();
    assert_eq!(epoch.frontier(), 1);
    let a = epoch.begin();
    let b = epoch.begin();
    assert_eq!(epoch.frontier(), a);
    let _ = epoch.end(a);
    assert_eq!(epoch.frontier(), b);
    let _ = epoch.end(b);
    assert_eq!(epoch.frontier(), b + 1, "no list live: the next serial, not u64::MAX");
    assert_eq!(epoch.report().frontier(), b + 1);
    assert_eq!(epoch.ticket([0; 3]).recording(), b);
}

#[test]
fn a_newer_live_list_never_blocks_what_retired_before_it_began() {
    let epoch = ReclaimEpoch::<u32>::new();
    let a = epoch.begin();
    assert!(epoch.retire_now([0; 3], [1]).ready.is_empty());
    let b = epoch.begin();
    assert!(b > a);
    assert_eq!(ready(epoch.end(a)), vec![1], "the newer list is still live");
    assert!(epoch.is_live(b));
    assert_eq!(epoch.backlog().waiting(), 0);
    let _ = epoch.end(b);
}

#[test]
fn backlog_stays_bounded_under_overlapping_list_waves() {
    let epoch = ReclaimEpoch::<u32>::new();
    let mut previous = epoch.begin();
    let mut most = 0;
    for wave in 0..1_000_u32 {
        let next = epoch.begin();
        let _ = epoch.retire_now([0; 3], [wave]);
        most = most.max(epoch.backlog().waiting());
        let given = ready(epoch.end(previous));
        assert_eq!(given, wave.checked_sub(1).into_iter().collect::<Vec<_>>(), "wave {wave}: only the wave before it is given back");
        assert!(epoch.backlog().waiting() <= 1);
        previous = next;
    }
    assert_eq!(ready(epoch.end(previous)), vec![999]);
    assert!(most <= 2, "{most} waited at once");
    assert_eq!(epoch.report().waiting, 0);
}

#[test]
fn an_older_live_list_pins_only_what_retired_after_it_became_live() {
    let epoch = ReclaimEpoch::<u32>::new();
    assert_eq!(ready(epoch.retire_now([0; 3], [0])), vec![0], "nothing live yet");
    let a = epoch.begin();
    for item in 1..=5 {
        assert!(epoch.retire_now([0; 3], [item]).ready.is_empty());
    }
    let b = epoch.begin();
    assert!(ready(epoch.end(b)).is_empty(), "a list that began later pins nothing the older one does not");
    assert_eq!(epoch.backlog().listed, 5);
    assert_eq!(ready(epoch.end(a)), vec![1, 2, 3, 4, 5]);
    assert_eq!(epoch.backlog().waiting(), 0);
}

#[test]
fn backlog_splits_listed_from_queued() {
    let epoch = ReclaimEpoch::<u32>::new();
    let live = epoch.begin();
    let _ = epoch.retire_now([2, 0, 0], [1, 2, 3]);
    let held = epoch.backlog();
    assert_eq!((held.listed, held.queued, held.waiting()), (3, 0, 3));
    let after = epoch.end(live);
    assert!(after.ready.is_empty());
    let left = epoch.backlog();
    assert_eq!((left.listed, left.queued, left.waiting()), (0, 3, 3));
    assert!(left.oldest.is_none());
    assert_eq!(ready(epoch.reap([2, 0, 0])), vec![1, 2, 3]);
    assert_eq!(epoch.backlog(), super::Backlog::default());
}

#[test]
fn the_oldest_live_list_reports_its_age_and_serial_span() {
    let epoch = ReclaimEpoch::<u32>::new();
    assert!(epoch.backlog().oldest.is_none());
    let start = std::time::Instant::now();
    let a = epoch.begin_at(start);
    let _ = epoch.begin_at(start + std::time::Duration::from_secs(1));
    let _ = epoch.begin_at(start + std::time::Duration::from_secs(2));
    let oldest = epoch.backlog().oldest.expect("a list is live");
    assert_eq!((oldest.serial, oldest.span, oldest.since), (a, 2, start));
    assert_eq!(oldest.age_at(start + std::time::Duration::from_secs(5)), std::time::Duration::from_secs(5));
    assert_eq!(oldest.age_at(start), std::time::Duration::ZERO);
    assert!(oldest.age() < std::time::Duration::from_secs(2), "high serial velocity is not age");
    let _ = epoch.end(a);
    let next = epoch.backlog().oldest.expect("two lists are live");
    assert_eq!((next.serial, next.span, next.since), (a + 1, 1, start + std::time::Duration::from_secs(1)));
}

#[test]
fn the_frontier_never_goes_down() {
    let epoch = ReclaimEpoch::<u32>::new();
    let mut live: Vec<u64> = Vec::new();
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut last = epoch.frontier();
    for _ in 0..10_000 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        if live.is_empty() || seed % 3 != 0 {
            live.push(epoch.begin());
        } else {
            let _ = epoch.end(live.swap_remove((seed >> 8) as usize % live.len()));
        }
        let report = epoch.report();
        let frontier = epoch.frontier();
        assert!(frontier >= last, "{frontier} < {last}");
        assert!(frontier <= report.serial + 1);
        assert_eq!(report.frontier(), frontier);
        assert!(live.iter().all(|&s| s >= frontier));
        last = frontier;
    }
}

#[test]
fn a_shared_serial_is_live_until_its_last_holder_lets_go() {
    let epoch = ReclaimEpoch::<u32>::new();
    let a = epoch.begin();
    assert!(epoch.share(a) && epoch.share(a));
    assert!(epoch.retire_now([0; 3], [1]).ready.is_empty());
    assert!(ready(epoch.end(a)).is_empty());
    assert!(ready(epoch.end(a)).is_empty());
    assert!(epoch.is_live(a));
    assert_eq!((epoch.report().live, epoch.frontier()), (1, a), "one serial, however many hold it");
    assert_eq!(ready(epoch.end(a)), vec![1]);
    assert!(!epoch.is_live(a));
    assert!(!epoch.share(a), "an ended serial never lives again");
    assert!(ready(epoch.end(a)).is_empty());
}

#[test]
fn a_list_live_for_over_five_seconds_is_named_and_a_younger_one_is_not() {
    let epoch = ReclaimEpoch::<u32>::new();
    let start = Instant::now();
    assert!(live_too_long(&epoch.backlog(), start).is_none());
    let old = epoch.begin_at(start);
    let _ = epoch.begin_at(start + Duration::from_secs(4));
    let at = |s: u64| live_too_long(&epoch.backlog(), start + Duration::from_secs(s)).map(|o| o.serial);
    assert_eq!(at(5), None);
    assert_eq!(at(6), Some(old));
    let _ = epoch.end(old);
    assert_eq!(at(6), None, "the next oldest is 2 s old");
}

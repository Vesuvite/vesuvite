//! A recording's life through the title's own calls, on host lists with no backend behind them.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::time::Duration;

use vesuvite_gpu_abi::CmdListHandle;

use super::*;
use crate::list::detach::{IDLE, Idle};
use crate::list::{Detached, LIST_IIDS, cut_list, detach, detach_parts, settle};
use crate::list::waiting::{FOLLOW_AT, PART};
use crate::object::S_OK;
use crate::packets::Packet;
use crate::packets::kinds::Topology;
use crate::reclaim::HOST;

/// Held by the tests that take from [`IDLE`] or give lists waiting packets.
static GLOBAL: Mutex<()> = Mutex::new(());

pub(in crate::list) fn global() -> MutexGuard<'static, ()> {
    GLOBAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn handle() -> CmdListHandle {
    static NEXT: AtomicU64 = AtomicU64::new(0xb300);
    CmdListHandle::from_parts(NEXT.fetch_add(1, Ordering::Relaxed) as u32, 1)
}

/// Gives the next `count` cuts and submissions a host list to take.
pub(in crate::list) fn idle(count: usize) {
    let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    idle.extend((0..count).map(|_| Idle(Box::new(HostList::new_released(handle())))));
}

/// Whether this is the child of its own that test `name` runs in: its list is open for long, and nothing let go meanwhile in the same process would go.
fn alone(name: &str) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_LIST_ALONE", &format!("list::work::tests::{name}"), |_| ())
}

/// A title list as its creation leaves it.
pub(in crate::list) struct TitleList(pub(in crate::list) This);

impl TitleList {
    pub(in crate::list) fn new() -> Self {
        let list = Box::new(List::new(0, Some(HostList::new(handle())), std::ptr::null()));
        let mut out: This = std::ptr::null();
        assert_eq!(crate::object::hand_out(crate::object::LIST, list, &LIST_IIDS[0], &LIST_IIDS, &raw mut out), S_OK);
        Self(out)
    }

    pub(in crate::list) fn work(&self) -> &Arc<Work> {
        &list_of(self.0).expect("a list").work
    }

    fn live(&self) -> u64 {
        self.work().lock().host_list().expect("a host list").live_serial()
    }

    /// Work on the card in the current host list.
    fn record(&self) {
        let rec = self.work().lock();
        let _ = rec.recording_list().expect("a host list").recording().cmd();
    }

    /// Closed, and its packets run, whoever ran them.
    pub(in crate::list) fn close(&self) {
        self.close_only();
        settle(self.0);
    }

    /// The title's call alone: a worker may still run the packets.
    pub(in crate::list) fn close_only(&self) {
        assert_eq!(crate::list::create::close(self.0), S_OK);
    }

    pub(in crate::list) fn reset(&self) {
        assert_eq!(crate::list::create::reset(self.0, std::ptr::dangling(), std::ptr::null()), S_OK);
    }
}

impl Drop for TitleList {
    fn drop(&mut self) {
        assert_eq!(crate::list::create::list_release(self.0), 0);
    }
}

/// Appends a packet that holds `n`.
fn append(work: &Work, n: u32) {
    work.append(|stream| stream.push(Topology { topology: n }));
}

/// The numbers of the packets run, in order.
#[derive(Clone, Default)]
struct Ran(Arc<Mutex<Vec<u32>>>);

impl Ran {
    fn run(&self, mut packets: Packets) {
        while let Some(packet) = packets.next() {
            match packet {
                Packet::Topology(packet) => self.0.lock().unwrap().push(packet.topology),
                Packet::Epoch(_) => {}
                packet => panic!("a {:?} packet", packet.kind()),
            }
        }
    }

    /// Settles recording `serial` as [`settle`] does, with the numbers kept in place of a run.
    fn settle(&self, work: &Work, serial: u64) -> bool {
        settle_work(work, serial, |_, packets| self.run(packets))
    }

    fn numbers(&self) -> Vec<u32> {
        self.0.lock().unwrap().clone()
    }
}

#[test]
fn a_table_the_title_binds_in_a_list_that_is_not_live_is_counted() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_TABLE_NOT_LIVE", "list::work::tests::a_table_the_title_binds_in_a_list_that_is_not_live_is_counted", |_| ()) {
        return;
    }
    let table = Box::leak(Box::new([0u128; 2])).as_ptr() as u64;
    let layout = crate::tablefill::test_tables::layout(1, [&[], &[], &[0]]);
    let counted = || vesuvite_core::faults::snapshot_nonzero().iter().filter(|f| f.name == "fill_before_live").map(|f| f.count).sum::<u64>();
    let list = TitleList::new();
    for (n, set) in (1..).zip([crate::list::state::compute_table as extern "win64" fn(This, u32, u64), crate::list::state::graphics_table]) {
        list.reset();
        crate::tablefill::filled(table, layout);
        set(list.0, 0, table);
        assert_eq!(counted(), n - 1, "live from the reset on");
        list.work().lock().host_list().expect("a host list").close();
        assert_eq!(list.live(), 0);
        for _ in 0..64 {
            crate::tablefill::filled(table, layout);
            set(list.0, 0, table);
        }
        assert_eq!(counted(), n, "one bind in 64 looks");
    }
}

#[test]
fn a_list_is_live_from_its_making_and_each_reset_and_an_empty_one_lets_go_at_close() {
    let _global = global();
    let list = TitleList::new();
    let made = list.live();
    assert!(made != 0 && HOST.is_live(made));
    assert_eq!(list.work().stage(), Stage::Open);
    list.close();
    assert_eq!(list.live(), 0);
    assert!(!HOST.is_live(made));
    assert_eq!(list.work().stage(), Stage::Done);

    let before = list.work().serial();
    list.reset();
    let serial = list.live();
    assert!(serial > made && HOST.is_live(serial));
    assert!(list.work().serial() > before);
    assert_eq!(list.work().stage(), Stage::Open);
    list.record();
    list.close();
    assert_eq!(list.live(), serial, "a list with work keeps the serial of its reset");

    list.reset();
    assert!(!HOST.is_live(serial), "a reset before any submission ends what was recorded");
    assert!(list.live() > serial);
}

#[test]
fn a_release_lets_go_of_the_recording_open_or_closed_whoever_holds_its_work() {
    let _global = global();
    for closed in [false, true] {
        let list = TitleList::new();
        list.record();
        let serial = list.live();
        if closed {
            list.close();
        }
        let work = list.work().clone();
        let asked = work.serial();
        assert!(HOST.is_live(serial));
        drop(list);
        assert!(!HOST.is_live(serial), "closed {closed}");
        assert_eq!(work.stage(), Stage::Done);
        assert!(!settle_work(&work, asked, |_, _| panic!("nothing is left to run")));
        assert!(work.lock().host_list().is_none());
        let id = work.id;
        drop(work);
        // Another test that settles all lists holds each of them while it looks for packets; the entry goes with the last hold.
        let since = std::time::Instant::now();
        while lists().contains_key(&id) && since.elapsed().as_secs() < 20 {
            std::thread::yield_now();
        }
        assert!(!lists().contains_key(&id));
    }
}

/// A title value no other test waits for.
fn word() -> u64 {
    Box::leak(Box::new(0u64)) as *const u64 as u64
}

#[test]
fn a_wait_cuts_the_list_and_both_parts_hold_the_serial_of_the_reset() {
    let _global = global();
    let list = TitleList::new();
    let serial = list.live();
    list.record();
    idle(1);
    crate::list::waits::wait_value64(list.0, word(), 7, 1, 0);
    settle(list.0);
    assert_eq!(list.live(), serial);
    assert!(cut_list(list.0));
    // Nothing recorded since: joins the waits before the part.
    crate::list::waits::wait_value64(list.0, word(), 7, 2, 0);
    list.close();
    assert_eq!(list.live(), 0, "the last part is empty");
    assert!(HOST.is_live(serial), "the first part still holds it");

    idle(1);
    let mut parts = detach_parts(&[list.0]);
    let sizes: Vec<_> = parts.iter().map(|(waits, taken, order)| (waits.len(), taken.len(), order.clone())).collect();
    assert_eq!(sizes, [(0, 1, vec![0]), (2, 1, vec![0])]);
    assert!(!cut_list(list.0));
    let last = parts.pop();
    drop(last);
    assert!(HOST.is_live(serial));
    drop(parts);
    assert!(!HOST.is_live(serial));
}

#[test]
fn a_value_write_a_wait_has_named_ends_its_part_and_the_next_joins_it() {
    let _global = global();
    let at = word();
    let waiter = TitleList::new();
    crate::list::waits::wait_value64(waiter.0, at, 7, 1, 0);
    settle(waiter.0);
    assert!(cut_list(waiter.0), "a wait before any work stands before the list");

    let list = TitleList::new();
    let serial = list.live();
    list.record();
    idle(1);
    crate::list::waits::write64(list.0, at, 1, 0, 0);
    crate::list::waits::write64(list.0, at, 2, 0, 0);
    settle(list.0);
    {
        let rec = list.work().lock();
        assert_eq!((rec.earlier.len(), rec.gate.len()), (1, 0));
        assert!(rec.earlier[0].host.ends_at_write());
        assert!(rec.host_list().is_some_and(HostList::untouched), "the second write joined the part before");
    }
    assert_eq!(list.live(), serial);
    list.record();
    list.close();
    assert!(!cut_list(list.0));
    idle(1);
    let (taken, order) = detach(&[list.0, list.0]);
    assert_eq!((taken.len(), order), (2, vec![0, 1, 0, 1]), "a list named twice is taken once");
    drop(taken);
    assert!(!HOST.is_live(serial));
}

#[test]
fn a_list_sent_again_without_a_reset_is_marked_as_run_and_not_live() {
    let _global = global();
    let marks = |taken: &[Detached]| {
        let repeat = taken[0].host().repeat();
        (repeat.syncs, repeat.again, repeat.worked)
    };
    for work in [true, false] {
        let list = TitleList::new();
        // What `sync_wait` counts; its barrier needs a device.
        list_of(list.0).expect("a list").syncs.fetch_add(1, Ordering::Relaxed);
        if work {
            list.record();
        }
        list.close();
        idle(2);
        let (first, _) = detach(&[list.0]);
        assert_eq!(marks(&first), (true, false, false));
        assert_eq!(list.live(), 0, "the spare host list is not live");
        settle(list.0);
        let (second, _) = detach(&[list.0]);
        assert_eq!(marks(&second), (true, true, work));
        assert!(second[0].host().released());

        list.reset();
        list.record();
        list.close();
        idle(1);
        let (third, _) = detach(&[list.0]);
        assert_eq!(marks(&third), (false, false, false), "a reset starts over");
    }
}

#[test]
fn a_submission_in_place_holds_each_list_once_and_names_it_as_often_as_the_title() {
    let _global = global();
    let (a, b) = (TitleList::new(), TitleList::new());
    for list in [&a, &b] {
        list.record();
        list.close();
    }
    {
        let named = borrow(&[b.0, a.0, std::ptr::null(), b.0]);
        let hosts = named.hosts();
        assert_eq!(hosts.len(), 3);
        assert!(std::ptr::eq(hosts[0], hosts[2]) && !std::ptr::eq(hosts[0], hosts[1]));
        assert!(hosts[0].repeat().again && !hosts[1].repeat().again);
        named.tables_done();
    }
    assert!(!a.work().lock().waits(), "the recordings are free again");
}

/// What was let go while an empty list is open goes at the list's Close; alone in its process, where no other list is live.
#[test]
fn what_retired_while_an_empty_list_was_open_goes_at_its_close() {
    const NAME: &str = "list::work::tests::what_retired_while_an_empty_list_was_open_goes_at_its_close";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_LIST_LIVE", NAME, |_| ()) {
        return;
    }
    struct Gone(Arc<AtomicUsize>);
    impl Drop for Gone {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let gone = Arc::new(AtomicUsize::new(0));
    let retire = || crate::frame::retire(Gone(gone.clone()));
    let list = TitleList::new();
    for round in 0..2 {
        retire();
        assert_eq!(gone.load(Ordering::SeqCst), round, "the open list holds it");
        list.close();
        assert_eq!(gone.load(Ordering::SeqCst), round + 1);
        list.reset();
    }
    list.record();
    retire();
    list.close();
    assert_eq!(gone.load(Ordering::SeqCst), 2, "a list with work holds it past its close");
    list.reset();
    assert_eq!(gone.load(Ordering::SeqCst), 3);
}

/// The same through the title's calls: a list cut at a wait, and one reset without being sent.
#[test]
fn a_ticket_taken_between_the_parts_of_a_cut_list_waits_for_the_last() {
    const NAME: &str = "list::work::tests::a_ticket_taken_between_the_parts_of_a_cut_list_waits_for_the_last";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_LIST_PARTS", NAME, |_| ()) {
        return;
    }
    let reached = |ticket| crate::frame::Reached::of(&HOST, [0; 3]).covers(ticket);
    let list = TitleList::new();
    list.record();
    idle(2);
    crate::list::waits::wait_value64(list.0, word(), 7, 1, 0);
    settle(list.0);
    let ticket = HOST.ticket([0; 3]);
    list.record();
    list.close();
    let mut parts = detach_parts(&[list.0]);
    assert_eq!(parts.len(), 2);
    drop(parts.remove(0));
    assert!(!reached(&ticket), "the part behind the wait has not run");
    drop(parts);
    assert!(reached(&ticket));

    list.reset();
    list.record();
    idle(1);
    crate::list::waits::wait_value64(list.0, word(), 7, 1, 0);
    settle(list.0);
    list.record();
    let ticket = HOST.ticket([0; 3]);
    assert!(!reached(&ticket));
    list.reset();
    assert!(reached(&ticket), "a recording never sent ends at the reset, all its parts");
}

#[test]
fn waiting_packets_run_once_in_order_open_or_closed() {
    let _global = global();
    let list = TitleList::new();
    let (work, ran) = (list.work(), Ran::default());
    append(work, 1);
    append(work, 2);
    let waiting = pending().expect("the list holds packets");
    assert_eq!(waiting.serials().collect::<Vec<_>>(), [work.serial()]);
    assert!(!waiting.done());
    assert!(ran.settle(work, work.serial()));
    assert!(waiting.done() && pending().is_none());
    assert_eq!(work.stage(), Stage::Open, "the title may go on");
    append(work, 3);
    assert!(waiting.done() && pending().is_some(), "what comes later is not what waited then");
    work.closed();
    assert!(ran.settle(work, work.serial()));
    assert_eq!(work.stage(), Stage::Done);
    assert!(!ran.settle(work, work.serial()));
    assert_eq!(ran.numbers(), [1, 2, 3]);
}

#[test]
fn a_packet_appended_while_a_closed_list_runs_runs_too() {
    let _global = global();
    let list = TitleList::new();
    let (work, ran) = (list.work(), Ran::default());
    append(work, 1);
    work.closed();
    settle_work(work, work.serial(), |_, packets| {
        if ran.numbers().is_empty() {
            append(work, 2);
        }
        assert!(work.holds(), "what is being run has not run");
        ran.run(packets);
    });
    assert_eq!((ran.numbers(), work.holds(), work.stage()), (vec![1, 2], false, Stage::Done));
}

#[test]
fn a_settle_of_all_lists_takes_once_from_one_whose_title_never_stops() {
    let _global = global();
    for closes in [false, true] {
        let list = TitleList::new();
        let (work, ran) = (list.work(), Ran::default());
        append(work, 1);
        append(work, 2);
        let before = pending().expect("the list holds packets");
        let mut takes = 0;
        settle_each(Cause::Object, |work, serial| {
            settle_work(work, serial, |_, packets| {
                takes += 1;
                assert!(takes < 100 && !before.done());
                append(work, 2 + takes);
                if closes {
                    work.closed();
                }
                ran.run(packets);
            });
        });
        assert_eq!((takes, ran.numbers()), (1, vec![1, 2]), "only what waited then, though the title closes the list meanwhile");
        assert!(before.done() && work.holds() && pending().is_some_and(|now| !now.done()));
        assert_eq!(work.stage(), if closes { Stage::Closed } else { Stage::Open });
        work.closed();
        ran.settle(work, work.serial());
        assert_eq!((ran.numbers(), work.stage(), pending().is_none()), (vec![1, 2, 3], Stage::Done, true));
    }
}

#[test]
fn a_thread_that_settles_a_list_another_runs_waits_for_it() {
    if !alone("a_thread_that_settles_a_list_another_runs_waits_for_it") {
        return;
    }
    let list = TitleList::new();
    let (work, ran) = (list.work().clone(), Ran::default());
    append(&work, 1);
    work.closed();
    let (entered, on_entry) = mpsc::channel();
    let (go, on_go) = mpsc::channel::<()>();
    let first = {
        let (work, ran) = (work.clone(), ran.clone());
        std::thread::spawn(move || {
            settle_work(&work, work.serial(), |_, packets| {
                entered.send(()).unwrap();
                on_go.recv_timeout(Duration::from_secs(10)).unwrap();
                ran.run(packets);
            })
        })
    };
    on_entry.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(work.stage(), Stage::Claimed);
    assert!(pending().is_some_and(|lists| !lists.done()));
    let second = {
        let (work, ran) = (work.clone(), ran.clone());
        std::thread::spawn(move || (ran.settle(&work, work.serial()), ran.numbers()))
    };
    std::thread::sleep(Duration::from_millis(20));
    assert!(!second.is_finished());
    go.send(()).unwrap();
    assert!(first.join().unwrap());
    assert_eq!(second.join().unwrap(), (false, vec![1]), "it ran nothing, and the packet had run when it returned");
    assert_eq!(work.stage(), Stage::Done);
}

#[test]
fn a_settle_meant_for_the_recording_before_a_reset_leaves_the_next_alone() {
    let _global = global();
    let list = TitleList::new();
    let (work, ran) = (list.work(), Ran::default());
    let old = work.serial();
    append(work, 1);
    let waiting = pending().expect("the list holds a packet");
    list.reset();
    assert!(waiting.done(), "a reset drops what nobody ran");
    append(work, 2);
    assert!(waiting.done(), "the next recording is another one");
    assert!(!ran.settle(work, old));
    assert!(work.holds());
    assert!(ran.settle(work, work.serial()));
    assert_eq!(ran.numbers(), [2]);
}

#[test]
fn a_settle_that_waited_past_a_reset_leaves_the_next_recording_alone() {
    if !alone("a_settle_that_waited_past_a_reset_leaves_the_next_recording_alone") {
        return;
    }
    let list = TitleList::new();
    let (work, ran) = (list.work().clone(), Ran::default());
    append(&work, 1);
    let old = work.serial();
    let held = work.lock();
    let waiter = {
        let (work, ran) = (work.clone(), ran.clone());
        std::thread::spawn(move || ran.settle(&work, old))
    };
    std::thread::sleep(Duration::from_millis(20));
    drop(held);
    list.reset();
    append(&work, 2);
    let first = waiter.join().unwrap();
    assert!(work.holds(), "the second recording's packet waits still");
    assert_eq!(ran.numbers(), if first { vec![1] } else { vec![] });
    assert!(ran.settle(&work, work.serial()));
}

#[test]
fn a_job_of_the_recording_before_does_not_wait_for_a_long_run_of_the_next() {
    if !alone("a_job_of_the_recording_before_does_not_wait_for_a_long_run_of_the_next") {
        return;
    }
    const WAIT: Duration = Duration::from_secs(10);
    let list = TitleList::new();
    let (work, ran) = (list.work().clone(), Ran::default());
    append(&work, 1);
    let old = work.serial();
    list.reset();
    append(&work, 2);
    let (entered, on_entry) = mpsc::channel();
    let (go, on_go) = mpsc::channel::<()>();
    let long = {
        let (work, ran) = (work.clone(), ran.clone());
        std::thread::spawn(move || {
            settle_work(&work, work.serial(), |_, packets| {
                entered.send(()).unwrap();
                on_go.recv_timeout(2 * WAIT).unwrap();
                ran.run(packets);
            })
        })
    };
    on_entry.recv_timeout(WAIT).unwrap();
    let (done, on_done) = mpsc::channel();
    let late = {
        let (work, ran) = (work.clone(), ran.clone());
        std::thread::spawn(move || {
            work.failed(old, "a job of the recording before", Instant::now() + 2 * WAIT);
            done.send(ran.settle(&work, old)).unwrap();
        })
    };
    let first = on_done.recv_timeout(WAIT);
    go.send(()).unwrap();
    late.join().unwrap();
    assert!(long.join().unwrap());
    assert_eq!(first, Ok(false), "it left while the next recording ran");
    assert_eq!((ran.numbers(), work.holds()), (vec![2], false));
}

#[test]
fn settling_all_lists_passes_over_one_released_meanwhile() {
    let _global = global();
    let (first, second) = (TitleList::new(), TitleList::new());
    append(first.work(), 1);
    append(second.work(), 2);
    let id = second.work().id;
    let (mut second, ran, mut asked) = (Some(second), Ran::default(), 0);
    settle_each(Cause::Object, |work, serial| {
        asked += 1;
        ran.settle(work, serial);
        drop(second.take());
    });
    assert_eq!(asked, 2);
    assert_eq!(ran.numbers(), [1], "the oldest recording first; the released list's packet was dropped");
    assert!(pending().is_none());
    assert!(!lists().contains_key(&id));
    settle_all(Cause::Object);
    let counted = take_settled()[Cause::Object as usize];
    assert!(counted.found >= 1 && counted.calls > counted.found && counted.ns >= counted.longest_ns && counted.longest_ns > 0, "{counted:?}");
}

/// Appends calls to `work` until a job is due, `most` at most; how many it took.
fn until_due(work: &Work, most: u32) -> Option<u32> {
    (1..=most).find(|&n| work.append(|stream| stream.push(Topology { topology: n })))
}

#[test]
fn what_a_job_puts_back_counts_for_the_next_which_waits_until_nobody_has_the_recording() {
    if !alone("what_a_job_puts_back_counts_for_the_next_which_waits_until_nobody_has_the_recording") {
        return;
    }
    let ran = AtomicU64::new(0);
    // Of the first part one packet is the number of the last change.
    let part = PART as u32 - 1;
    for more in [0, 40, 1_000] {
        let list = TitleList::new();
        let work = list.work().clone();
        assert_eq!(until_due(&work, 2 * FOLLOW_AT), Some(FOLLOW_AT));
        assert_eq!(until_due(&work, more), None, "a recording has one job");
        std::thread::scope(|scope| {
            let (go, on_go) = mpsc::channel::<()>();
            let (has, on_has) = mpsc::channel();
            let mut asker = Some((has, on_go));
            let job = settle_as(&work, work.serial(), true, |_, mut packets| {
                while packets.next().is_some() {
                    ran.fetch_add(1, Ordering::Relaxed);
                }
                let (has, on_go) = asker.take().expect("the job lets go after the part");
                let asked = &work;
                scope.spawn(move || {
                    let _rec = asked.lock();
                    has.send(()).unwrap();
                    on_go.recv_timeout(Duration::from_secs(20)).unwrap();
                });
                while work.wanted.load(Ordering::SeqCst) == 0 {
                    std::thread::yield_now();
                }
            });
            assert!(job);
            on_has.recv_timeout(Duration::from_secs(20)).unwrap();
            assert_eq!(until_due(&work, 10), None, "none while a thread has the recording");
            // As one handed over just before: it has nothing to run, and does not make those that wait look taken.
            work.stream().job = Job::About;
            assert!(!settle_as(&work, work.serial(), true, |_, _| panic!("another thread has the recording")));
            assert_eq!((until_due(&work, 10), work.stream().job), (None, Job::None));
            go.send(()).unwrap();
        });
        assert_eq!(work.wanted.load(Ordering::SeqCst), 0);
        // What waits: all but the part, and the twenty appended meanwhile.
        let left = (FOLLOW_AT + more - part).min(FOLLOW_AT) + 20;
        assert_eq!(until_due(&work, 2 * FOLLOW_AT), Some(FOLLOW_AT.saturating_sub(left).max(1)), "{more} more");
        list.reset();
    }
    assert_eq!(ran.into_inner(), 3 * PART as u64);
}

/// The refusal of every host list of a recording, as its submission asks for it.
fn faults(list: &TitleList) -> Vec<Option<RecordFault>> {
    list.work().lock().hosts().map(|host| host.fault_with(None)).collect()
}

#[test]
fn a_run_that_panics_fails_the_recording_before_another_thread_gets_at_it() {
    if !alone("a_run_that_panics_fails_the_recording_before_another_thread_gets_at_it") {
        return;
    }
    let list = TitleList::new();
    let (work, ran) = (list.work().clone(), Ran::default());
    list.record();
    idle(1);
    crate::list::waits::wait_value64(list.0, word(), 7, 1, 0);
    settle(list.0);
    append(&work, 1);
    let (entered, on_entry) = mpsc::channel();
    let (go, on_go) = mpsc::channel::<()>();
    let worker = {
        let work = work.clone();
        std::thread::spawn(move || {
            settle_work(&work, work.serial(), |_, _| {
                entered.send(()).unwrap();
                on_go.recv_timeout(Duration::from_secs(10)).unwrap();
                panic!("a packet that breaks");
            })
        })
    };
    on_entry.recv_timeout(Duration::from_secs(10)).unwrap();
    append(&work, 2);
    work.closed();
    let submission = {
        let (work, ran) = (work.clone(), ran.clone());
        std::thread::spawn(move || (ran.settle(&work, work.serial()), work.stage()))
    };
    go.send(()).unwrap();
    assert!(worker.join().is_err());
    assert_eq!(submission.join().unwrap(), (false, Stage::Failed));
    assert_eq!(ran.numbers(), [0; 0], "nobody runs the rest");
    assert!(!work.holds());
    assert_eq!(faults(&list), [Some(RecordFault::PacketsLost); 2], "every part is refused");

    append(&work, 3);
    assert!(!ran.settle(&work, work.serial()) && !work.holds(), "what comes later goes too");
    list.close();
    assert_eq!(work.stage(), Stage::Failed);
    idle(1);
    let (taken, _) = detach(&[list.0]);
    assert!(taken.iter().all(|part| part.host().fault_with(None) == Some(RecordFault::PacketsLost)));
    drop(taken);

    list.reset();
    append(&work, 4);
    assert!(ran.settle(&work, work.serial()), "a reset begins anew");
    assert_eq!((ran.numbers(), faults(&list)), (vec![4], vec![None]));
}

#[test]
fn a_recording_no_thread_will_run_fails_and_one_that_ran_or_was_reset_does_not() {
    let _global = global();
    let list = TitleList::new();
    let (work, ran) = (list.work(), Ran::default());
    append(work, 1);
    work.closed();
    let old = work.serial();
    let waiting = pending().expect("the list holds a packet");
    work.failed(old, "the pool stopped", Instant::now());
    assert_eq!((work.stage(), faults(&list)), (Stage::Failed, vec![Some(RecordFault::PacketsLost)]));
    assert!(waiting.done() && !ran.settle(work, old));

    list.reset();
    append(work, 2);
    work.failed(old, "a job of the recording before", Instant::now());
    assert_eq!(work.stage(), Stage::Open);
    work.closed();
    assert!(ran.settle(work, work.serial()));
    work.failed(work.serial(), "a job whose work another thread did", Instant::now());
    assert_eq!((work.stage(), faults(&list), ran.numbers()), (Stage::Done, vec![None], vec![2]));
}

#[test]
fn a_thread_that_holds_a_recording_may_settle_only_its_own_list() {
    const KEY: &str = "VSV_TEST_LIST_STOP";
    const NAME: &str = "list::work::tests::a_thread_that_holds_a_recording_may_settle_only_its_own_list";
    if let Ok(case) = std::env::var(KEY) {
        let (own, other) = (TitleList::new(), TitleList::new());
        let _held = own.work().lock();
        settle(own.0);
        println!("own list settled");
        match case.as_str() {
            "other" => settle(other.0),
            "all" => settle_all(Cause::Rays),
            "again" => drop(own.work().lock()),
            _ => drop(borrow(&[other.0])),
        }
        println!("not stopped");
        return;
    }
    for (case, why) in [
        ("other", "asked for another list's"),
        ("all", "asked for all lists'"),
        ("again", "by a thread that holds one"),
        ("borrow", "submitted by a thread that holds a recording"),
    ] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        let out = child.args(["--exact", NAME, "--nocapture"]).env(KEY, case).output().expect("the child runs");
        let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(stdout.contains("own list settled"), "{case}: {stdout}\n{stderr}");
        assert!(!out.status.success() && !stdout.contains("not stopped") && stderr.contains(why), "{case}: {stdout}\n{stderr}");
    }
}

/// Hundreds of lists a frame go through these on the title's submit thread, each several times.
#[test]
fn a_submission_moves_pointers_and_no_host_lists_or_states() {
    use crate::list::detach::{Detached, Idle};
    assert!(size_of::<HostList>() > 1024 && size_of::<crate::draw::State>() > 1024);
    assert_eq!([size_of::<Detached>(), size_of::<Idle>(), size_of::<crate::list::Part>()], [40, 8, 32]);
}

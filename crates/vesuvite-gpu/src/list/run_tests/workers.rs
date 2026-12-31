//! Lists that the workers run (`VSV_LIST_WORKERS`): what they record, and who runs what when lists are sent, reset, released or broken meanwhile.

mod follow;
mod frame_line;
mod still;

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use super::log::{BREAKS, SLOW, SLOW_FOR};
use super::*;
use crate::host::RecordFault;
use crate::list::job::{ListJob, settle_submitted};
use crate::workers::{self, Job, Pool, Ran};

const WAIT: Duration = Duration::from_secs(20);

/// Something of the title's that its threads hand each other.
struct Across<T>(T);
// SAFETY: the title's objects may be used from any thread; the tests use each list on one thread at a time, as the title must.
unsafe impl<T> Send for Across<T> {}
// SAFETY: as above; what is shared is only read.
unsafe impl<T> Sync for Across<T> {}

impl<T> Across<T> {
    fn get(&self) -> &T {
        &self.0
    }

    fn take(self) -> T {
        self.0
    }
}

/// The backend, in a child of the test `name` with `threads` list workers.
fn with_workers(name: &str, threads: usize) -> Option<Log> {
    let log = isolated_with(&format!("workers::{name}"), |child| {
        child.env("VSV_LIST_WORKERS", threads.to_string());
    })?;
    assert_eq!(workers::count(), threads);
    Some(log)
}

fn cmd(list: &TitleList) -> CmdListHandle {
    list.work().lock().host_list().expect("a host list").unnamed()
}

fn fault(list: &TitleList) -> Option<RecordFault> {
    list.work().lock().host_list().expect("a host list").fault_with(None)
}

/// A recording that can be told from every other: a topology and stencil reference `n`.
fn record(list: &TitleList, n: u32) {
    state::topology(list.0, 4);
    state::stencil_ref(list.0, n);
}

fn recorded(n: u32) -> [String; 3] {
    ["set_primitive_topology (4,)".to_owned(), format!("set_stencil_ref ({n},)"), "close ()".to_owned()]
}

/// The title's Close, its job handed to `pool` in place of the process's.
fn close_into(pool: &Pool, list: &TitleList) {
    push(list.0, packet::Close {});
    list.work().closed();
    assert!(pool.hand(ListJob::of(list.work())));
}

/// Keeps a worker until it is let go.
struct Gate {
    begun: mpsc::Sender<()>,
    open: Arc<AtomicBool>,
}

impl Job for Gate {
    fn number(&self) -> u64 {
        u64::MAX
    }

    fn run(&self, _on_worker: bool) -> Ran {
        self.begun.send(()).expect("the test waits");
        let since = std::time::Instant::now();
        while !self.open.load(Ordering::Acquire) && since.elapsed() < WAIT {
            std::thread::sleep(Duration::from_millis(1));
        }
        Ran::Did
    }

    fn failed(&self, why: &str, _until: std::time::Instant) {
        panic!("{why}");
    }

    fn what(&self) -> String {
        "gate".to_owned()
    }
}

/// A gate and the flag that opens it; the receiver hears when a worker stands in it.
fn gate() -> (Arc<Gate>, Arc<AtomicBool>, mpsc::Receiver<()>) {
    let open = Arc::new(AtomicBool::new(false));
    let (begun, on_begin) = mpsc::channel();
    (Arc::new(Gate { begun, open: open.clone() }), open, on_begin)
}

/// A pool of one worker, which stays in a [`Gate`] until the flag is set.
fn held_pool() -> (Pool, Arc<AtomicBool>) {
    let pool = Pool::start(1);
    let (gate, open, on_begin) = gate();
    assert!(pool.hand(gate));
    on_begin.recv_timeout(WAIT).expect("the worker takes the gate");
    (pool, open)
}

/// The numbers of `lists` lists' calls, drawn from `of` steps.
fn drawn(lists: u32, of: usize) -> Vec<Vec<usize>> {
    let mut seed = 0x2D2D_u64;
    let mut next = move |below: usize| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as usize % below
    };
    (0..lists).map(|_| (0..8 + next(24)).map(|_| next(of)).collect()).collect()
}

/// `commands` with the buffers and images made while lists ran, those from `FIRST_MADE` on, numbered as they come up in the list: their own numbers go by who was first.
fn renumbered(commands: Vec<Vec<String>>) -> Vec<Vec<String>> {
    let mut made: Vec<u64> = Vec::new();
    let mut line = |line: String| {
        let mut out = String::new();
        let mut rest = line.as_str();
        while let Some(at) = ["BufferId(", "ImageId("].iter().filter_map(|id| rest.find(id).map(|at| at + id.len())).min() {
            let end = at + rest[at..].find(')').expect("a number's end");
            let id: u64 = rest[at..end].parse().expect("a number");
            out.push_str(&rest[..at]);
            if id as u32 >= FIRST_MADE {
                let place = made.iter().position(|&known| known == id).unwrap_or_else(|| {
                    made.push(id);
                    made.len() - 1
                });
                out.push_str(&format!("made {place}"));
            } else {
                out.push_str(&rest[at..end]);
            }
            rest = &rest[end..];
        }
        out + rest
    };
    commands.into_iter().map(|part| part.into_iter().map(&mut line).collect()).collect()
}

const FIRST_MADE: u32 = 5_000;

#[test]
fn lists_closed_on_eight_threads_and_sent_in_another_order_record_what_they_do_in_place() {
    let Some(log) = with_workers("lists_closed_on_eight_threads_and_sent_in_another_order_record_what_they_do_in_place", 4) else { return };
    const LISTS: u32 = 300;
    const THREADS: usize = 8;
    crate::rootsize::hooked();
    let title = Title::new();
    let mut steps = state_steps(title);
    steps.extend(work_steps(title));
    steps.push(step("wait", move |l| waits::wait_value(l, title.word, 7, 3, 0xFF, 0), |_| ()));
    steps.push(step("write a wait has named", move |l| write64(l, title.word, 9, 0, 0), |_| ()));
    // From here on every list finds the address waited for, whatever ran before it.
    let first = TitleList::new();
    waits::wait_value(first.0, title.word, 7, 3, 0xFF, 0);
    settle(first.0);
    let calls = drawn(LISTS, steps.len());
    let make = |k: usize| {
        let list = TitleList::new();
        calls[k].iter().for_each(|&call| (steps[call].title)(list.0));
        list
    };
    let told = |list: &TitleList| {
        let said = said(log, &list.work().lock());
        (renumbered(said.commands), said.parts, said.waits, said.state)
    };
    log.number_from(FIRST_MADE);
    let _ = take_indirect_by_reason();
    let in_place: Vec<_> = (0..LISTS as usize)
        .map(|k| {
            let list = make(k);
            settle(list.0);
            list.close();
            told(&list)
        })
        .collect();
    let refused = take_indirect_by_reason();
    let _ = workers::take_counts();

    let (sent, to_send) = mpsc::channel::<Across<(usize, TitleList)>>();
    let make = Across(make);
    std::thread::scope(|scope| {
        for thread in 0..THREADS {
            let (sent, make) = (sent.clone(), &make);
            scope.spawn(move || {
                for k in (thread..LISTS as usize).step_by(THREADS) {
                    let list = make.get()(k);
                    list.close_only();
                    sent.send(Across((k, list))).expect("the submission waits");
                }
            });
        }
        drop(sent);
        let mut compared = 0;
        loop {
            let mut batch: Vec<_> = (0..16).map_while(|_| to_send.recv_timeout(WAIT).ok()).map(Across::take).collect();
            if batch.is_empty() {
                break;
            }
            batch.reverse();
            settle_submitted(&batch.iter().map(|(_, list)| list.0).collect::<Vec<_>>());
            for (k, list) in batch {
                assert_eq!(list.work().stage(), Stage::Done);
                assert_eq!(told(&list), in_place[k], "list {k}: {:?}", calls[k].iter().map(|&call| steps[call].name).collect::<Vec<_>>());
                compared += 1;
            }
        }
        assert_eq!(compared, LISTS);
    });
    assert_eq!(take_indirect_by_reason(), refused);
    workers::stop();
    let done = workers::take_counts().expect("workers");
    // A job of the first round that was out of the line as its list was settled may count itself in the second.
    assert!(done.jobs + done.nothing >= u64::from(LISTS) && done.failed == 0 && done.jobs > done.helped, "{done:?}");
    println!("lists compared: {LISTS} of {} kinds of calls; {done:?}", steps.len());
}

#[test]
fn lists_reset_released_or_sent_while_workers_run_them_run_each_recording_once_or_not_at_all() {
    let Some(log) = with_workers("lists_reset_released_or_sent_while_workers_run_them_run_each_recording_once_or_not_at_all", 4) else { return };
    const THREADS: u32 = 8;
    const ROUNDS: u32 = 400;
    let dropped = AtomicU32::new(0);
    std::thread::scope(|scope| {
        for thread in 0..THREADS {
            let dropped = &dropped;
            scope.spawn(move || {
                for round in 0..ROUNDS {
                    let n = |part: u32| thread << 16 | round << 2 | part;
                    let list = TitleList::new();
                    let cmd = cmd(&list);
                    record(&list, n(0));
                    list.close_only();
                    if round % 3 == 0 {
                        settle_submitted(&[list.0]);
                        assert_eq!(log.take(cmd), recorded(n(0)));
                    }
                    if round % 4 != 0 {
                        list.reset();
                        let before = log.take(cmd);
                        assert!(before.is_empty() || before == recorded(n(0)), "{before:?}");
                        dropped.fetch_add(u32::from(before.is_empty() && round % 3 != 0), Ordering::Relaxed);
                        record(&list, n(1));
                        list.close_only();
                    }
                    if round % 5 == 0 {
                        drop(list);
                        let last = log.take(cmd);
                        assert!([recorded(n(0)), recorded(n(1))].iter().any(|all| last == *all) || last.is_empty(), "{last:?}");
                    } else if round % 4 != 0 {
                        settle_submitted(&[list.0]);
                        assert_eq!((list.work().stage(), log.take(cmd)), (Stage::Done, recorded(n(1)).to_vec()));
                        assert_eq!(fault(&list), None);
                    }
                }
            });
        }
    });
    assert!(pending().is_none());
    workers::stop();
    assert_eq!(workers::take_counts().expect("workers").failed, 0);
    println!("recordings: {}, dropped by a reset before their turn: {}", THREADS * ROUNDS, dropped.into_inner());
}

/// The worker sleeps in the list that named the buffer, before the packet that does.
#[test]
fn a_release_waits_for_the_worker_inside_a_closed_list_that_named_the_buffer() {
    let Some(_log) = with_workers("a_release_waits_for_the_worker_inside_a_closed_list_that_named_the_buffer", 1) else { return };
    let memory = Box::leak(vec![0u64; 1024].into_boxed_slice()).as_ptr() as u64;
    let from = crate::resource::test_buffer_at(memory + 0x1000, 0x800);
    let (mut inside, mut tries) = (0, 0);
    while inside < 3 {
        tries += 1;
        assert!(tries < 100, "{inside} releases met the worker inside its list");
        let to = crate::resource::test_buffer_at(memory, 8);
        let list = TitleList::new();
        state::stencil_ref(list.0, SLOW);
        crate::list::copy::copy_buffer_region(list.0, to, 0, from, 0, 8);
        list.close_only();
        while !matches!(list.work().stage(), Stage::Claimed | Stage::Done) {
            std::thread::yield_now();
        }
        inside += u32::from(list.work().stage() == Stage::Claimed);
        crate::list::named::tests::release(to);
        assert_eq!(list.work().stage(), Stage::Done, "the packet that names the buffer ran before the buffer went");
        assert_eq!(crate::shadow::extent(memory), None);
    }
    let text = crate::list::named::take_text(|n| n as f64);
    assert!(text.contains("to_8=[over=") && !text.contains("under_way=0.00,viewed=0.00,long=0.00],to_1024"), "{text}");
}

#[test]
fn a_job_left_in_the_line_past_its_submission_reset_or_release_finds_nothing() {
    let Some(log) = isolated("workers::a_job_left_in_the_line_past_its_submission_reset_or_release_finds_nothing") else { return };
    let (pool, open) = held_pool();
    let (list, gone) = (TitleList::new(), TitleList::new());
    let (cmd, gone_cmd) = (cmd(&list), cmd(&gone));
    record(&list, 1);
    close_into(&pool, &list);
    settle(list.0);
    assert_eq!(log.take(cmd), recorded(1), "the submission runs it while its job waits");
    list.reset();
    record(&list, 2);
    close_into(&pool, &list);
    list.reset();
    record(&list, 3);
    close_into(&pool, &list);
    record(&gone, 4);
    close_into(&pool, &gone);
    let kept = Arc::downgrade(gone.work());
    drop(gone);
    assert!(kept.upgrade().is_some(), "its job holds the recording's shell");
    let numbers = [list.work().serial()];
    pool.first(&numbers);
    open.store(true, Ordering::Release);
    pool.stop(WAIT);
    assert!(kept.upgrade().is_none());
    assert_eq!((log.take(cmd), log.take(gone_cmd)), (recorded(3).to_vec(), Vec::new()));
    let done = pool.take_counts();
    assert_eq!((done.jobs, done.nothing, done.failed), (2, 3, 0), "the gate and the last recording: {done:?}");
}

#[test]
fn a_list_that_breaks_on_a_worker_is_refused_and_the_worker_goes_on() {
    let Some(log) = with_workers("a_list_that_breaks_on_a_worker_is_refused_and_the_worker_goes_on", 2) else { return };
    let lists: Vec<TitleList> = (0..40).map(|_| TitleList::new()).collect();
    let cmds: Vec<CmdListHandle> = lists.iter().map(cmd).collect();
    let _ = workers::take_counts();
    let broken = |k: usize| k % 4 == 1;
    for (k, list) in lists.iter().enumerate() {
        state::topology(list.0, 4);
        state::stencil_ref(list.0, if broken(k) { BREAKS } else { k as u32 });
        list.close_only();
    }
    // The counts below are of jobs: none may break in the submission's own run instead.
    let since = std::time::Instant::now();
    while lists.iter().enumerate().any(|(k, list)| broken(k) && list.work().stage() != Stage::Failed) {
        assert!(since.elapsed() < WAIT);
        std::thread::sleep(Duration::from_millis(1));
    }
    settle_submitted(&lists.iter().map(|list| list.0).collect::<Vec<_>>());
    for (k, list) in lists.iter().enumerate() {
        let said = log.take(cmds[k]);
        if broken(k) {
            assert_eq!((list.work().stage(), fault(list)), (Stage::Failed, Some(RecordFault::PacketsLost)));
            assert_eq!(said, recorded(k as u32)[..1], "nobody ran the rest");
        } else {
            assert_eq!((list.work().stage(), fault(list)), (Stage::Done, None));
            assert_eq!(said, recorded(k as u32));
        }
    }
    assert_eq!(workers::count(), 2);
    let again = &lists[1];
    again.reset();
    let _ = log.take(cmds[1]);
    record(again, 7);
    again.close_only();
    settle_submitted(&[again.0]);
    assert_eq!((again.work().stage(), fault(again), log.take(cmds[1])), (Stage::Done, None, recorded(7).to_vec()));
    workers::stop();
    let done = workers::take_counts().expect("workers");
    assert_eq!((done.jobs + done.nothing, done.failed), (31, 10), "{done:?}");
}

#[test]
fn a_stop_runs_the_lists_that_wait_and_later_ones_run_at_their_close() {
    let Some(log) = with_workers("a_stop_runs_the_lists_that_wait_and_later_ones_run_at_their_close", 2) else { return };
    let lists: Vec<TitleList> = (0..200).map(|_| TitleList::new()).collect();
    let cmds: Vec<CmdListHandle> = lists.iter().map(cmd).collect();
    for (k, list) in lists.iter().enumerate() {
        record(list, k as u32);
        list.close_only();
    }
    // As the host's end does, through its own door.
    crate::host::quiesce_for_shutdown();
    assert_eq!(workers::count(), 0);
    for (k, list) in lists.iter().enumerate() {
        assert_eq!((list.work().stage(), log.take(cmds[k])), (Stage::Done, recorded(k as u32).to_vec()));
    }
    lists[0].reset();
    let _ = log.take(cmds[0]);
    record(&lists[0], 9);
    lists[0].close_only();
    assert_eq!((lists[0].work().stage(), log.take(cmds[0])), (Stage::Done, recorded(9).to_vec()), "in the title's Close");
}

#[test]
fn a_list_whose_turn_never_came_is_refused() {
    let Some(log) = isolated("workers::a_list_whose_turn_never_came_is_refused") else { return };
    let (pool, open) = held_pool();
    let list = TitleList::new();
    let cmd = cmd(&list);
    record(&list, 1);
    close_into(&pool, &list);
    pool.stop(Duration::from_millis(20));
    assert_eq!((list.work().stage(), fault(&list)), (Stage::Failed, Some(RecordFault::PacketsLost)));
    settle(list.0);
    assert!(log.take(cmd).is_empty() && pending().is_none());
    open.store(true, Ordering::Release);
}

#[test]
fn a_stop_ends_while_another_thread_holds_the_recording_of_a_job_that_waits() {
    let Some(log) = isolated("workers::a_stop_ends_while_another_thread_holds_the_recording_of_a_job_that_waits") else { return };
    let (pool, open) = held_pool();
    let list = TitleList::new();
    let cmd = cmd(&list);
    record(&list, 1);
    close_into(&pool, &list);
    std::thread::scope(|scope| {
        let held = list.work().lock();
        let (stopped, on_stop) = mpsc::channel();
        let pool = &pool;
        scope.spawn(move || {
            pool.stop(Duration::from_millis(20));
            stopped.send(()).expect("the test waits");
        });
        let ended = on_stop.recv_timeout(WAIT);
        drop(held);
        ended.expect("the stop waits for nobody without end");
    });
    assert_eq!(list.work().stage(), Stage::Closed, "it is left to its submission");
    settle(list.0);
    assert_eq!((list.work().stage(), fault(&list), log.take(cmd)), (Stage::Done, None, recorded(1).to_vec()));
    open.store(true, Ordering::Release);
}

#[test]
fn a_list_that_breaks_in_its_submissions_own_run_is_refused_and_the_next_one_runs() {
    let Some(log) = with_workers("a_list_that_breaks_in_its_submissions_own_run_is_refused_and_the_next_one_runs", 1) else { return };
    let (broken, sound) = (TitleList::new(), TitleList::new());
    let (broken_cmd, sound_cmd) = (cmd(&broken), cmd(&sound));
    record(&broken, BREAKS);
    record(&sound, 2);
    // As between a worker's taking a job and its run: closed, and the line has no job of it.
    for list in [&broken, &sound] {
        push(list.0, packet::Close {});
        list.work().closed();
    }
    settle_submitted(&[broken.0, sound.0]);
    assert_eq!((broken.work().stage(), fault(&broken)), (Stage::Failed, Some(RecordFault::PacketsLost)));
    assert_eq!(log.take(broken_cmd), recorded(BREAKS)[..1], "nobody runs the rest");
    assert_eq!((sound.work().stage(), fault(&sound), log.take(sound_cmd)), (Stage::Done, None, recorded(2).to_vec()));
    broken.reset();
    let _ = log.take(broken_cmd);
    record(&broken, 3);
    broken.close();
    assert_eq!((broken.work().stage(), fault(&broken), log.take(broken_cmd)), (Stage::Done, None, recorded(3).to_vec()));
}

#[test]
fn the_reports_line_says_what_the_workers_did() {
    if let Some(_log) = with_workers("the_reports_line_says_what_the_workers_did", 1) {
        let list = TitleList::new();
        record(&list, 1);
        list.close();
        workers::stop();
        let line = packets_line(1.0).expect("a list was closed");
        assert!(line.contains(" workers=[lists=") && line.contains(" submission=[lists="), "{line}");
        assert!(line.contains(",sizes=[changes=0,while_held=0,kept=0,most=0,old=0,early=0]] "), "{line}");
        println!("{line}");
    }
}

#[test]
fn the_waits_line_tells_a_late_list_from_one_that_stood_in_the_queue_and_from_a_long_one() {
    let Some(_log) = with_workers("the_waits_line_tells_a_late_list_from_one_that_stood_in_the_queue_and_from_a_long_one", 1) else { return };
    const PAUSE: Duration = Duration::from_millis(30);
    let _ = timeline::take();
    let recorded = |phase: &'static str, reference: u32| {
        let list = TitleList::new();
        let before = crate::cardzones::title_records(Some("before its first draw"));
        state::stencil_ref(list.0, reference);
        crate::cardzones::title_records(Some(phase));
        state::draw(list.0, 3, 1, 0, 0);
        crate::cardzones::title_records(Some("after it"));
        state::draw(list.0, 3, 1, 0, 0);
        crate::cardzones::title_records(before);
        list
    };
    let held = |test: &dyn Fn()| {
        let (gate, open, on_begin) = gate();
        assert!(workers::hand(gate));
        on_begin.recv_timeout(WAIT).expect("the worker takes the gate");
        test();
        open.store(true, Ordering::Release);
    };
    held(&|| {
        let list = recorded("late", 1);
        list.close_only();
        settle(list.0);
    });
    held(&|| {
        let list = recorded("queued", 1);
        list.close_only();
        std::thread::sleep(PAUSE);
        settle(list.0);
    });
    let list = recorded("long", SLOW);
    list.close_only();
    let since = std::time::Instant::now();
    while list.work().stage() != Stage::Claimed {
        assert!(since.elapsed() < WAIT);
        std::hint::spin_loop();
    }
    settle(list.0);
    settle(list.0);
    // Two frames on, the first one's span is through.
    crate::queue::present_for_test();
    crate::queue::present_for_test();
    recorded("next", 1).close_only();

    let kept = timeline::take();
    let of = |phase: &str| *kept.dearest.iter().find(|w| w.phase == Some(phase)).unwrap_or_else(|| panic!("{phase}: {:?}", kept.dearest));
    let ns = |time: Duration| time.as_nanos() as u64;
    let (late, queued, long) = (of("late"), of("queued"), of("long"));
    assert_eq!((late.run.cause, queued.run.cause, long.run.cause), (Cause::Submission, Cause::Submission, Cause::Worker));
    assert!(queued.run.began - queued.closed >= ns(PAUSE) && queued.sent - queued.closed >= ns(PAUSE), "{queued:?}");
    assert!(late.sent - late.closed < queued.sent - queued.closed, "{late:?} {queued:?}");
    assert!(long.run.ended - long.run.began >= ns(SLOW_FOR) && long.cost > 0, "{long:?}");
    assert_eq!(kept.dearest.len(), 3, "a list sent again costs nothing: {:?}", kept.dearest);
    assert!(kept.dearest.is_sorted_by(|a, b| a.cost >= b.cost));
    assert_eq!((kept.frames, kept.strays), (1, 0));
    assert!(kept.busy_ns >= ns(SLOW_FOR) && kept.span_ns >= ns(SLOW_FOR + PAUSE) && kept.busy_ns < kept.span_ns, "{} of {}", kept.busy_ns, kept.span_ns);

    let again = recorded("printed", SLOW);
    again.close_only();
    settle(again.0);
    let line = waits_lines().into_iter().next().expect("a list was waited for");
    assert!(line.contains("phase=\"printed\""), "{line}");
    assert!(line.contains(",ahead_packets=0,ahead_ms=0.00,") && line.contains(" followed=[packets=0.0,ms=0.00,let_go=0.00] "), "{line}");
    println!("{line}");
}

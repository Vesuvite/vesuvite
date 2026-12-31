//! Workers that go after a list the title still records: the same commands in the same order however the two threads fall, and the recording for whoever needs it meanwhile.

use std::time::Instant;

use super::*;
use crate::list::waiting::{FOLLOW_AT, PART};

/// The calls of a long list.
const LONG: u32 = 8_000;

/// Numbers from a seed.
struct Drawn(u64);

impl Drawn {
    fn next(&mut self, below: u32) -> u32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32 % below
    }
}

fn spin(time: Duration) {
    let since = Instant::now();
    while since.elapsed() < time {
        std::hint::spin_loop();
    }
}

/// Call `n` of a list, each with a command that no other has; none of the numbers that break or slow the backend.
fn call(list: &TitleList, n: u32) {
    if n % 3 == 0 { state::topology(list.0, 100 + n) } else { state::stencil_ref(list.0, 10_000 + n) }
}

fn said_by(n: u32) -> String {
    if n % 3 == 0 { format!("set_primitive_topology ({},)", 100 + n) } else { format!("set_stencil_ref ({},)", 10_000 + n) }
}

/// What the first `calls` calls and a Close record.
fn all_of(calls: u32) -> Vec<String> {
    (0..calls).map(said_by).chain(["close ()".to_owned()]).collect()
}

#[track_caller]
fn same_commands(got: &[String], want: &[String], what: &str) {
    if got != want {
        let at = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
        panic!("{what}: {} commands for {}, the first other one at {at}: {:?} for {:?}", got.len(), want.len(), got.get(at), want.get(at));
    }
}

/// How the title's thread goes about its calls.
#[derive(Clone, Copy, Debug)]
enum Pace {
    Fast,
    Slow,
    Bursts,
}

impl Pace {
    fn after(self, n: u32) {
        match self {
            Self::Fast => {}
            Self::Slow => spin(Duration::from_nanos(900)),
            Self::Bursts if n % 1_100 == 1_099 => std::thread::sleep(Duration::from_micros(400)),
            Self::Bursts => {}
        }
    }
}

/// Records `calls` calls, and before some of them asks for the recording as the title's own calls do; those add a command of their own.
fn long_list(list: &TitleList, seed: u32, calls: u32, pace: Pace) {
    let backend = crate::backend::require_backend();
    let mut drawn = Drawn(u64::from(seed));
    for n in 0..calls {
        if drawn.next(900) == 0 {
            match drawn.next(4) {
                0 => drop(with_recording(list.0, |host, _| backend.cmd_set_stencil_ref(host.unnamed(), 50_000 + n % 7_000)).expect("one of our lists")),
                1 => with_state(list.0, |host, _| backend.cmd_set_stencil_ref(host.unnamed(), 20_000 + n)),
                2 => settle_all(Cause::Object),
                _ => settle(list.0),
            }
        }
        call(list, n);
        pace.after(n);
    }
}

#[test]
fn a_followed_list_records_what_it_does_at_its_close() {
    let Some(log) = with_workers("follow::a_followed_list_records_what_it_does_at_its_close", 8) else { return };
    const ROUNDS: u32 = 200;
    let (mut ahead, mut let_go) = (0, 0);
    for round in 0..ROUNDS {
        let pace = [Pace::Fast, Pace::Slow, Pace::Bursts][round as usize % 3];
        let (list, twin) = (TitleList::new(), TitleList::new());
        // Nobody follows the twin: its packets run at its Close and at the calls that need them.
        twin.work().unfollowed();
        long_list(&twin, round, LONG, Pace::Fast);
        push(twin.0, packet::Close {});
        twin.work().closed();
        settle(twin.0);
        let _ = timeline::take();
        let meanwhile = Arc::new(AtomicBool::new(false));
        std::thread::scope(|scope| {
            let done = meanwhile.clone();
            // Another of the title's threads that has all lists run, in some rounds.
            if round % 4 == 1 {
                scope.spawn(move || {
                    while !done.load(Ordering::Acquire) {
                        settle_all(Cause::Object);
                        std::thread::sleep(Duration::from_micros(300));
                    }
                });
            }
            long_list(&list, round, LONG, pace);
            list.close_only();
            meanwhile.store(true, Ordering::Release);
        });
        settle_submitted(&[list.0]);
        assert_eq!((list.work().stage(), fault(&list), list.work().holds()), (Stage::Done, None, false));
        let (got, want) = (log.take(cmd(&list)), log.take(cmd(&twin)));
        assert!(want.len() > LONG as usize);
        same_commands(&got, &want, &format!("round {round}, {pace:?}"));
        let kept = timeline::take();
        (ahead, let_go) = (ahead + kept.ahead.packets, let_go + kept.let_go);
    }
    assert!(pending().is_none());
    workers::stop();
    let (calls, done) = (u64::from(ROUNDS * LONG), workers::take_counts().expect("workers"));
    println!("{ROUNDS} lists of {LONG} calls: {ahead} of {calls} packets ran ahead of the Close, {let_go} times a worker let go; {done:?}");
    assert!(done.failed == 0 && ahead > calls / 10 && let_go > 0);
}

#[test]
fn a_followed_list_closed_reset_or_released_at_any_point_runs_each_recording_once_or_not_at_all() {
    let Some(log) = with_workers("follow::a_followed_list_closed_reset_or_released_at_any_point_runs_each_recording_once_or_not_at_all", 4) else { return };
    const THREADS: u32 = 6;
    const ROUNDS: u32 = 200;
    let whole = all_of(3_000);
    let begun = AtomicU32::new(0);
    let prefix = |got: &[String], calls: u32, what: &str| {
        let calls = calls as usize;
        let open = got.len() <= calls;
        same_commands(&got[..got.len().min(calls)], &whole[..got.len().min(calls)], what);
        assert!(open || got[calls..] == ["close ()"], "{what}");
        begun.fetch_add(u32::from(!got.is_empty()), Ordering::Relaxed);
    };
    std::thread::scope(|scope| {
        for thread in 0..THREADS {
            let (whole, prefix) = (&whole, &prefix);
            scope.spawn(move || {
                let mut drawn = Drawn(u64::from(thread) + 77);
                for round in 0..ROUNDS {
                    let what = format!("thread {thread}, round {round}");
                    let pace = [Pace::Fast, Pace::Slow, Pace::Bursts][drawn.next(3) as usize];
                    let mut record = |list: &TitleList| {
                        let calls = drawn.next(3_000);
                        for n in 0..calls {
                            call(list, n);
                            pace.after(n);
                        }
                        (calls, drawn.next(2) == 0)
                    };
                    let list = TitleList::new();
                    let cmd = cmd(&list);
                    let (calls, closed) = record(&list);
                    if closed {
                        list.close_only();
                    }
                    if round % 3 == 0 {
                        drop(list);
                        prefix(&log.take(cmd), calls, &what);
                        continue;
                    }
                    list.reset();
                    prefix(&log.take(cmd), calls, &what);
                    let (calls, _) = record(&list);
                    list.close_only();
                    settle_submitted(&[list.0]);
                    assert_eq!((list.work().stage(), fault(&list)), (Stage::Done, None), "{what}");
                    let got = log.take(cmd);
                    assert_eq!(got.last().map(String::as_str), Some("close ()"), "{what}");
                    same_commands(&got[..got.len() - 1], &whole[..calls as usize], &what);
                }
            });
        }
    });
    assert!(pending().is_none());
    workers::stop();
    assert_eq!(workers::take_counts().expect("workers").failed, 0);
    println!("recordings reset or released: {}, of them begun: {}", THREADS * ROUNDS, begun.into_inner());
}

#[test]
fn short_lists_are_through_while_both_workers_follow_long_ones() {
    let Some(log) = with_workers("follow::short_lists_are_through_while_both_workers_follow_long_ones", 2) else { return };
    let (open, sent) = (AtomicU32::new(0), AtomicBool::new(false));
    std::thread::scope(|scope| {
        for _ in 0..2 {
            let (open, sent) = (&open, &sent);
            scope.spawn(move || {
                let list = TitleList::new();
                let since = Instant::now();
                let mut calls = 0;
                while calls < 2 * LONG || !sent.load(Ordering::Acquire) {
                    assert!(since.elapsed() < WAIT);
                    call(&list, calls % 40_000);
                    calls += 1;
                    spin(Duration::from_nanos(700));
                    if calls == LONG {
                        open.fetch_add(1, Ordering::AcqRel);
                    }
                }
                list.close_only();
                settle_submitted(&[list.0]);
                let want: Vec<String> = (0..calls).map(|n| said_by(n % 40_000)).chain(["close ()".to_owned()]).collect();
                same_commands(&log.take(cmd(&list)), &want, "a long list");
            });
        }
        let since = Instant::now();
        while open.load(Ordering::Acquire) < 2 {
            assert!(since.elapsed() < WAIT);
            std::thread::yield_now();
        }
        let mut longest = Duration::ZERO;
        for batch in 0..10u32 {
            let lists: Vec<TitleList> = (0..10).map(|_| TitleList::new()).collect();
            for (k, list) in lists.iter().enumerate() {
                record(list, batch << 8 | k as u32);
                list.close_only();
            }
            let sent = Instant::now();
            settle_submitted(&lists.iter().map(|list| list.0).collect::<Vec<_>>());
            longest = longest.max(sent.elapsed());
            for (k, list) in lists.iter().enumerate() {
                assert_eq!((list.work().stage(), log.take(cmd(list))), (Stage::Done, recorded(batch << 8 | k as u32).to_vec()));
            }
        }
        println!("100 short lists while two long ones were open: the longest submission of ten took {longest:?}");
        sent.store(true, Ordering::Release);
    });
    workers::stop();
    assert_eq!(workers::take_counts().expect("workers").failed, 0);
}

#[test]
fn a_call_that_needs_the_recording_waits_for_one_part_while_the_title_records_on() {
    let Some(log) = with_workers("follow::a_call_that_needs_the_recording_waits_for_one_part_while_the_title_records_on", 1) else { return };
    let _ = timeline::take();
    let list = TitleList::new();
    let (over, calls) = (AtomicBool::new(false), AtomicU32::new(0));
    let (mut ahead, mut let_go) = (0, 0);
    let (mut longest_lock, mut longest_settle, mut asks) = (Duration::ZERO, Duration::ZERO, 0);
    std::thread::scope(|scope| {
        let (writer, over, calls) = (Across(&list), &over, &calls);
        scope.spawn(move || {
            let since = Instant::now();
            while !over.load(Ordering::Acquire) && since.elapsed() < WAIT {
                let n = calls.load(Ordering::Relaxed);
                call(writer.get(), n % 40_000);
                calls.store(n + 1, Ordering::Release);
                // Slower than the backend's notes, or what waits grows without end.
                spin(Duration::from_micros(2));
            }
        });
        // The writer never stops, so a call that ran after it to the end would not come back; nor would one that a worker kept from the recording.
        let since = Instant::now();
        for round in 0.. {
            let kept = timeline::take();
            (ahead, let_go) = (ahead + kept.ahead.packets, let_go + kept.let_go);
            // On a loaded machine a call may not meet the worker for a while.
            if round >= 300 && let_go > 0 || since.elapsed() > WAIT / 2 {
                break;
            }
            // A settle takes all that waits, so a job comes only where enough calls lie between two asks; the ask then falls now here and now there into its run.
            let (from, apart) = (calls.load(Ordering::Acquire), FOLLOW_AT + round * 37 % FOLLOW_AT);
            while calls.load(Ordering::Acquire) - from < apart && since.elapsed() <= WAIT / 2 {
                std::hint::spin_loop();
            }
            asks += 1;
            let asked = Instant::now();
            if round % 2 == 0 {
                drop(list.work().lock());
                longest_lock = longest_lock.max(asked.elapsed());
            } else {
                settle_all(Cause::Object);
                longest_settle = longest_settle.max(asked.elapsed());
            }
        }
        assert!(!over.swap(true, Ordering::AcqRel));
    });
    let calls = calls.into_inner();
    list.close_only();
    settle_submitted(&[list.0]);
    let want: Vec<String> = (0..calls).map(|n| said_by(n % 40_000)).chain(["close ()".to_owned()]).collect();
    same_commands(&log.take(cmd(&list)), &want, "the list");
    println!("{calls} calls, {ahead} packets ahead of the Close; a worker let go {let_go} times; the longest wait for the recording {longest_lock:?} (parts of {PART} packets), the longest settle of all lists {longest_settle:?}");
    assert!(let_go > 0 && ahead > 0);
    workers::stop();
    let done = workers::take_counts().expect("workers");
    let jobs = done.jobs + done.nothing;
    println!("{jobs} jobs for {asks} calls that asked for the recording");
    assert!(jobs <= u64::from(asks + calls / FOLLOW_AT) + 2, "no more than one for each that asked, and one for each {FOLLOW_AT} calls: {done:?}");
}

/// A list with `calls` calls, held in the line behind a gate that keeps the only worker.
fn behind_a_gate(calls: u32) -> (TitleList, Arc<AtomicBool>) {
    let (gate, open, on_begin) = gate();
    assert!(workers::hand(gate));
    on_begin.recv_timeout(WAIT).expect("the worker takes the gate");
    let list = TitleList::new();
    (0..calls).for_each(|n| call(&list, n));
    (list, open)
}

#[test]
fn a_recording_has_one_job_open_or_closed_and_its_submission_finds_it() {
    let Some(log) = with_workers("follow::a_recording_has_one_job_open_or_closed_and_its_submission_finds_it", 1) else { return };
    let _ = workers::take_counts();
    let (list, open) = behind_a_gate(LONG);
    list.close_only();
    settle_submitted(&[list.0]);
    assert_eq!((list.work().stage(), log.take(cmd(&list))), (Stage::Done, all_of(LONG)), "run here, the worker stands in the gate");
    open.store(true, Ordering::Release);
    let line = {
        // Its worker has the first calls behind it when the title closes it.
        let list = TitleList::new();
        let before = crate::cardzones::title_records(Some("followed"));
        (0..FOLLOW_AT).for_each(|n| call(&list, n));
        let since = Instant::now();
        while list.work().holds() {
            assert!(since.elapsed() < WAIT);
            std::thread::yield_now();
        }
        state::draw(list.0, 3, 1, 0, 0);
        crate::cardzones::title_records(before);
        state::stencil_ref(list.0, SLOW);
        list.close_only();
        settle_submitted(&[list.0]);
        assert_eq!(list.work().stage(), Stage::Done);
        waits_lines().into_iter().next().expect("a list was waited for")
    };
    // Beside the calls: the name and the number of the last change.
    assert!(line.contains("phase=\"followed\"") && line.contains(&format!(",ahead_packets={},", FOLLOW_AT + 2)), "{line}");
    println!("{line}");
    let short = TitleList::new();
    (0..FOLLOW_AT - 1).for_each(|n| call(&short, n));
    std::thread::sleep(Duration::from_millis(20));
    assert!(log.take(cmd(&short)).is_empty(), "too few for a worker");
    short.close_only();
    settle_submitted(&[short.0]);
    workers::stop();
    let done = workers::take_counts().expect("workers");
    assert_eq!((done.jobs + done.nothing, done.helped >= 1, done.failed), (5, true, 0), "the gate, one job each, and two of the list whose worker had caught up: {done:?}");
}

#[test]
fn a_list_that_breaks_while_the_title_records_it_is_refused_and_no_worker_comes_again() {
    let Some(log) = with_workers("follow::a_list_that_breaks_while_the_title_records_it_is_refused_and_no_worker_comes_again", 2) else { return };
    let _ = workers::take_counts();
    let list = TitleList::new();
    let cmd = cmd(&list);
    (0..FOLLOW_AT).for_each(|n| if n == 300 { state::stencil_ref(list.0, BREAKS) } else { call(&list, n) });
    let since = Instant::now();
    while list.work().stage() != Stage::Failed {
        assert!(since.elapsed() < WAIT);
        std::thread::sleep(Duration::from_millis(1));
    }
    (0..LONG).for_each(|n| call(&list, n));
    list.close_only();
    settle_submitted(&[list.0]);
    assert_eq!((list.work().stage(), fault(&list), list.work().holds()), (Stage::Failed, Some(RecordFault::PacketsLost), false));
    same_commands(&log.take(cmd), &all_of(300)[..300], "nobody runs the rest");
    list.reset();
    let _ = log.take(cmd);
    (0..LONG).for_each(|n| call(&list, n));
    list.close_only();
    settle_submitted(&[list.0]);
    assert_eq!((list.work().stage(), fault(&list)), (Stage::Done, None));
    same_commands(&log.take(cmd), &all_of(LONG), "a reset begins anew");
    workers::stop();
    assert_eq!(workers::take_counts().expect("workers").failed, 1);
}

#[test]
fn a_stop_gives_an_open_lists_job_back_and_its_close_runs_the_list() {
    let Some(log) = with_workers("follow::a_stop_gives_an_open_lists_job_back_and_its_close_runs_the_list", 1) else { return };
    let (list, open) = behind_a_gate(LONG);
    let closed = TitleList::new();
    (0..LONG).for_each(|n| call(&closed, n));
    closed.close_only();
    // Past its limit, for the gate keeps the worker.
    workers::stop();
    assert_eq!((list.work().stage(), fault(&list)), (Stage::Open, None));
    assert_eq!((closed.work().stage(), fault(&closed)), (Stage::Failed, Some(RecordFault::PacketsLost)), "as a closed list whose turn never came");
    call(&list, LONG);
    list.close_only();
    assert_eq!((list.work().stage(), fault(&list)), (Stage::Done, None), "in the title's Close");
    same_commands(&log.take(cmd(&list)), &all_of(LONG + 1), "the open list");
    open.store(true, Ordering::Release);
}

#[test]
fn no_worker_follows_where_late_packets_are_checked_or_there_is_none() {
    for (env, value) in [("VSV_PACKET_CHECK", "1"), ("VSV_LIST_WORKERS", "0")] {
        let test = "workers::follow::no_worker_follows_where_late_packets_are_checked_or_there_is_none";
        let setup = |child: &mut std::process::Command| {
            child.env("VSV_LIST_WORKERS", "4").env(env, value);
        };
        let Some(log) = isolated_with(test, setup) else { continue };
        let checked = crate::packets::check::on();
        let list = TitleList::new();
        (0..LONG).for_each(|n| call(&list, n));
        std::thread::sleep(Duration::from_millis(30));
        assert!(log.take(cmd(&list)).is_empty() && list.work().holds());
        list.close_only();
        assert_eq!(list.work().stage(), if checked { Stage::Closed } else { Stage::Done });
        settle_submitted(&[list.0]);
        same_commands(&log.take(cmd(&list)), &all_of(LONG), "the list");
        return;
    }
}

/// What an append took before workers went after open lists: its steps without the count of calls, behind a call as the title's.
struct Before {
    waiting: std::sync::Mutex<(crate::packets::Stream, Option<&'static str>, Option<u64>)>,
    holds: AtomicBool,
}

#[inline(never)]
extern "win64" fn quad_mask_before(list: *const Before, mask: u64) {
    // SAFETY: the caller's own.
    let Some(list) = (unsafe { list.as_ref() }) else { return };
    let phase = crate::cardzones::title_phase();
    let mut waiting = list.waiting.lock().unwrap_or_else(|e| e.into_inner());
    if waiting.1.map(str::as_ptr) != phase.map(str::as_ptr) {
        waiting.1 = phase;
        waiting.0.push(packet::Phase { name: phase });
    }
    let number = asof::number();
    if waiting.2 != Some(number) {
        waiting.2 = Some(number);
        waiting.0.push(packet::Epoch { number });
    }
    waiting.0.push(packet::QuadMask { mask });
    if !list.holds.load(Ordering::Relaxed) {
        list.holds.store(true, Ordering::SeqCst);
    }
}

/// Printed only: a call's append into a list that nobody follows, into one that a worker does, and as it was before workers did.
#[test]
fn time_of_an_append_is_printed() {
    let Some(log) = with_workers("follow::time_of_an_append_is_printed", 2) else { return };
    const CALLS: u32 = 5_448;
    const ROUNDS: u32 = 200;
    let time = |mut round: Box<dyn FnMut() -> Duration + '_>| {
        let mut took: Vec<f64> = (0..ROUNDS).map(|_| round().as_nanos() as f64 / f64::from(CALLS)).collect();
        took.sort_by(f64::total_cmp);
        (took[0], took[ROUNDS as usize / 2])
    };
    let view = Box::leak(vec![0u64; 1 << 14].into_boxed_slice()).as_ptr() as u64;
    let into = |followed: bool, views: bool| {
        let list = TitleList::new();
        if !followed {
            list.work().unfollowed();
        }
        let started = Instant::now();
        if views {
            (0..CALLS).for_each(|n| state::compute_view(list.0, 0, view + 8 * u64::from(std::hint::black_box(n))));
        } else {
            (0..CALLS).for_each(|n| state::quad_mask(list.0, u64::from(std::hint::black_box(n))));
        }
        let took = started.elapsed();
        list.close_only();
        settle_submitted(&[list.0]);
        let _ = log.take(cmd(&list));
        took
    };
    let before = || {
        let list = Before { waiting: Default::default(), holds: AtomicBool::new(false) };
        let started = Instant::now();
        (0..CALLS).for_each(|n| quad_mask_before(&raw const list, u64::from(std::hint::black_box(n))));
        started.elapsed()
    };
    for (what, (best, median)) in [
        ("as it was before", time(Box::new(before))),
        ("into a list nobody follows", time(Box::new(|| into(false, false)))),
        ("into a list a worker follows", time(Box::new(|| into(true, false)))),
        ("of a root view into a list nobody follows", time(Box::new(|| into(false, true)))),
    ] {
        println!("append, {what}: best {best:.1} ns, median {median:.1} ns a call (optimised: {})", !cfg!(debug_assertions));
    }
}

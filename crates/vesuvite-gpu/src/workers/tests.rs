use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::ThreadId;
use std::time::Instant;

use super::*;

/// The longest a test may take on a loaded machine.
const LIMIT: Duration = Duration::from_secs(60);

/// `test`, ended as failed after [`LIMIT`].
fn in_time(test: impl FnOnce() + Send + 'static) {
    let (done, ended) = channel();
    let thread = std::thread::spawn(move || {
        test();
        let _ = done.send(());
    });
    match ended.recv_timeout(LIMIT) {
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("no end after {LIMIT:?}"),
        _ => {
            if let Err(payload) = thread.join() {
                std::panic::resume_unwind(payload);
            }
        }
    }
}

type Act = Box<dyn Fn(&Probe) -> Ran + Send + Sync>;

/// A job that notes what was done to it.
struct Probe {
    number: u64,
    act: Act,
    runs: AtomicU32,
    by: Mutex<Option<ThreadId>>,
    failed: Mutex<Vec<String>>,
}

impl Job for Probe {
    fn number(&self) -> u64 {
        self.number
    }

    fn run(&self, _on_worker: bool) -> Ran {
        self.runs.fetch_add(1, Ordering::SeqCst);
        *self.by.lock().unwrap() = Some(std::thread::current().id());
        (self.act)(self)
    }

    fn failed(&self, why: &str, _until: Instant) {
        self.failed.lock().unwrap().push(why.to_owned());
    }

    fn what(&self) -> String {
        format!("probe {}", self.number)
    }
}

impl Probe {
    fn new(number: u64, act: impl Fn(&Probe) -> Ran + Send + Sync + 'static) -> Arc<Self> {
        Arc::new(Self { number, act: Box::new(act), runs: AtomicU32::new(0), by: Mutex::new(None), failed: Mutex::new(Vec::new()) })
    }

    fn runs(&self) -> u32 {
        self.runs.load(Ordering::SeqCst)
    }

    fn failures(&self) -> Vec<String> {
        self.failed.lock().unwrap().clone()
    }
}

/// A job that says it began and then stays until it is let go.
fn gate(number: u64) -> (Arc<Probe>, Receiver<()>, Sender<()>) {
    let (began, begun) = channel();
    let (go, wait) = channel();
    let wait = Mutex::new(wait);
    let probe = Probe::new(number, move |_| {
        let _ = began.send(());
        let _ = wait.lock().unwrap().recv();
        Ran::Did
    });
    (probe, begun, go)
}

/// Jobs that note their number in `order` as they run.
fn noting(order: &Arc<Mutex<Vec<u64>>>, number: u64) -> Arc<Probe> {
    let order = Arc::clone(order);
    Probe::new(number, move |probe| {
        order.lock().unwrap().push(probe.number);
        Ran::Did
    })
}

#[test]
fn ten_thousand_jobs_from_eight_threads_run_once_each() {
    in_time(|| {
        let pool = Pool::start(4);
        let jobs: Vec<_> = (0..10_000).map(|n| Probe::new(n, |_| Ran::Did)).collect();
        let helped = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for mine in jobs.chunks(1_250) {
                let (pool, helped) = (&pool, &helped);
                s.spawn(move || {
                    for batch in mine.chunks(25) {
                        for job in batch {
                            assert!(pool.hand(Arc::<Probe>::clone(job)));
                        }
                        let numbers: Vec<u64> = batch.iter().rev().map(|job| job.number).collect();
                        pool.first(&numbers);
                        helped.fetch_add(pool.help(&numbers[..12]), Ordering::SeqCst);
                    }
                });
            }
        });
        pool.stop(LIMIT);
        assert!(jobs.iter().all(|job| job.runs() == 1 && job.failures().is_empty()));
        let counts = pool.take_counts();
        assert_eq!((counts.jobs, counts.nothing, counts.failed), (10_000, 0, 0));
        assert_eq!(counts.helped as usize, helped.into_inner());
        assert!(counts.busy_ns.len() == 4 && counts.wait_longest_ns <= counts.wait_ns);
        assert_eq!(pool.take_counts().jobs, 0, "counts are taken once");
    });
}

#[test]
fn one_worker_keeps_the_order_and_first_changes_it() {
    in_time(|| {
        let pool = Pool::start(1);
        let order = Arc::default();
        let (holder, begun, go) = gate(0);
        assert!(pool.hand(holder));
        begun.recv().unwrap();
        for number in 1..=6 {
            assert!(pool.hand(noting(&order, number)));
        }
        pool.first(&[0, 5, 3, 5, 99]);
        go.send(()).unwrap();
        pool.stop(LIMIT);
        assert_eq!(*order.lock().unwrap(), [5, 3, 1, 2, 4, 6]);
    });
}

#[test]
fn first_while_workers_take_jobs_loses_none() {
    in_time(|| {
        let pool = Pool::start(3);
        let jobs: Vec<_> = (0..5_000).map(|n| Probe::new(n, |_| Ran::Did)).collect();
        std::thread::scope(|s| {
            s.spawn(|| jobs.iter().for_each(|job| assert!(pool.hand(Arc::<Probe>::clone(job)))));
            for step in [7, 11] {
                let (pool, jobs) = (&pool, &jobs);
                s.spawn(move || {
                    let mut at = 0;
                    while jobs.iter().any(|job| job.runs() == 0) {
                        let numbers: Vec<u64> = (0..20).map(|i| (at + i * step) % 5_000).collect();
                        pool.first(&numbers);
                        at += 131;
                    }
                });
            }
        });
        pool.stop(LIMIT);
        assert!(jobs.iter().all(|job| job.runs() == 1));
    });
}

#[test]
fn a_submitter_runs_what_nobody_began_and_leaves_what_runs() {
    in_time(|| {
        let pool = Pool::start(1);
        let order = Arc::default();
        let (holder, begun, go) = gate(1);
        assert!(pool.hand(holder.clone()));
        begun.recv().unwrap();
        let rest: Vec<_> = (2..=4).map(|n| noting(&order, n)).collect();
        for job in &rest {
            assert!(pool.hand(Arc::<Probe>::clone(job)));
        }
        assert_eq!(pool.help(&[1, 4, 2, 77]), 2);
        assert_eq!(*order.lock().unwrap(), [4, 2]);
        let me = Some(std::thread::current().id());
        assert!(*rest[2].by.lock().unwrap() == me && *rest[0].by.lock().unwrap() == me);
        assert_eq!(pool.help(&[4, 2]), 0, "what ran is gone from the line");
        go.send(()).unwrap();
        pool.stop(LIMIT);
        assert_eq!(*order.lock().unwrap(), [4, 2, 3]);
        assert_ne!(*rest[1].by.lock().unwrap(), me);
        let counts = pool.take_counts();
        assert_eq!((counts.jobs, counts.helped, holder.runs()), (4, 2, 1));
    });
}

#[test]
fn a_job_done_elsewhere_counts_as_nothing() {
    in_time(|| {
        let pool = Pool::start(1);
        assert!(pool.hand(Probe::new(1, |_| Ran::Nothing)));
        pool.stop(LIMIT);
        let counts = pool.take_counts();
        assert_eq!((counts.jobs, counts.nothing, counts.wait_ns), (0, 1, 0));
    });
}

/// Fails at everything a pool asks of it.
struct Hopeless(AtomicU32);

impl Job for Hopeless {
    fn number(&self) -> u64 {
        1_000
    }

    fn run(&self, _on_worker: bool) -> Ran {
        panic!("no run")
    }

    fn failed(&self, _why: &str, _until: Instant) {
        self.0.fetch_add(1, Ordering::SeqCst);
        panic!("no failure either")
    }

    fn what(&self) -> String {
        panic!("no name")
    }
}

#[test]
fn a_panicking_job_fails_and_its_thread_lives_on() {
    in_time(|| {
        let pool = Pool::start(1);
        let bad = |number| Probe::new(number, |probe| panic!("packet {} is bad", probe.number));
        let (before, first, after) = (Probe::new(1, |_| Ran::Did), bad(2), Probe::new(3, |_| Ran::Did));
        let hopeless = Arc::new(Hopeless(AtomicU32::new(0)));
        for job in [before.clone() as Arc<dyn Job>, first.clone(), hopeless.clone(), after.clone()] {
            assert!(pool.hand(job));
        }
        while after.runs() == 0 {
            std::thread::yield_now();
        }
        assert_eq!(pool.count(), 1);
        assert_eq!(first.failures(), ["packet 2 is bad"]);
        assert_eq!(hopeless.0.load(Ordering::SeqCst), 1);
        assert_eq!(*before.by.lock().unwrap(), *after.by.lock().unwrap(), "the same thread goes on");

        let (holder, begun, go) = gate(4);
        assert!(pool.hand(holder));
        begun.recv().unwrap();
        let here = bad(5);
        assert!(pool.hand(here.clone()));
        assert_eq!(pool.help(&[5]), 1, "nothing unwinds into the submission");
        assert_eq!(here.failures(), ["packet 5 is bad"]);
        go.send(()).unwrap();
        pool.stop(LIMIT);
        assert_eq!(pool.take_counts().failed, 3);
    });
}

#[test]
fn a_stop_runs_a_full_line_and_then_takes_nothing() {
    in_time(|| {
        let pool = Pool::start(2);
        let jobs: Vec<_> = (0..500)
            .map(|n| {
                Probe::new(n, |_| {
                    std::thread::sleep(Duration::from_micros(50));
                    Ran::Did
                })
            })
            .collect();
        for job in &jobs {
            assert!(pool.hand(Arc::<Probe>::clone(job)));
        }
        std::thread::scope(|s| {
            s.spawn(|| pool.stop(LIMIT));
            pool.stop(LIMIT);
            assert!(jobs.iter().all(|job| job.runs() == 1), "every caller of a stop waits for its end");
        });
        let late = Probe::new(500, |_| Ran::Did);
        assert!(!pool.hand(late.clone()));
        assert_eq!((pool.count(), pool.help(&[500]), late.runs()), (0, 0, 0));
        assert_eq!(Arc::strong_count(&late), 1, "a refused job is not kept");
    });
}

#[test]
fn a_stop_ends_although_a_job_does_not() {
    in_time(|| {
        let pool = Pool::start(1);
        let (stuck, begun, go) = gate(1);
        assert!(pool.hand(stuck.clone()));
        begun.recv().unwrap();
        let waits = Probe::new(2, |_| Ran::Did);
        assert!(pool.hand(waits.clone()));
        pool.stop(Duration::from_millis(50));
        assert_eq!((waits.runs(), waits.failures().len()), (0, 1), "given back");
        assert!(stuck.failures().is_empty(), "still running");
        go.send(()).unwrap();
    });
}

#[test]
fn a_worker_may_stop_its_own_pool() {
    in_time(|| {
        let pool = Arc::new(Pool::start(1));
        let (held, waits) = (Arc::clone(&pool), Probe::new(2, |_| Ran::Did));
        let (ready, go) = channel::<()>();
        let go = Mutex::new(go);
        let (done, ended) = channel();
        assert!(pool.hand(Probe::new(1, move |_| {
            go.lock().unwrap().recv().unwrap();
            held.stop(LIMIT);
            done.send(()).unwrap();
            Ran::Did
        })));
        assert!(pool.hand(waits.clone()));
        ready.send(()).unwrap();
        ended.recv().unwrap();
        assert_eq!((waits.runs(), waits.failures().len()), (0, 1), "its only thread was the one that stopped it");
    });
}

#[test]
fn no_workers_take_no_jobs() {
    in_time(|| {
        let pool = Pool::start(0);
        let job = Probe::new(1, |_| Ran::Did);
        assert!(!pool.hand(job.clone()));
        pool.first(&[1]);
        assert_eq!((pool.count(), pool.help(&[1]), job.runs()), (0, 0, 0));
        pool.stop(LIMIT);
    });
}

#[test]
fn a_hand_over_at_any_moment_of_falling_asleep_wakes_a_worker() {
    in_time(|| {
        for workers in [1, 3] {
            let pool = Pool::start(workers);
            let ran = Arc::new(AtomicU64::new(0));
            for number in 0..20_000u64 {
                let its = Arc::clone(&ran);
                assert!(pool.hand(Probe::new(number, move |_| {
                    its.fetch_add(1, Ordering::SeqCst);
                    Ran::Did
                })));
                while ran.load(Ordering::SeqCst) <= number {
                    std::hint::spin_loop();
                }
                let pause = Duration::from_nanos(number * 97 % 12_000);
                let since = Instant::now();
                while since.elapsed() < pause {
                    std::hint::spin_loop();
                }
            }
        }
    });
}

#[cfg(target_os = "linux")]
#[test]
fn an_idle_worker_costs_no_processor_time() {
    fn cpu_ns() -> u64 {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: writes the local timespec.
        assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) }, 0);
        ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
    }
    in_time(|| {
        let pool = Pool::start(1);
        let (said, times) = channel();
        let look = |number| {
            let said = said.clone();
            Probe::new(number, move |_| {
                said.send(cpu_ns()).unwrap();
                Ran::Did
            })
        };
        assert!(pool.hand(look(1)));
        let before = times.recv().unwrap();
        std::thread::sleep(Duration::from_millis(300));
        assert!(pool.hand(look(2)));
        let used = times.recv().unwrap() - before;
        println!("an idle worker used {} us in 300 ms", used / 1_000);
        assert!(used < 30_000_000, "{used} ns in 300 ms");
    });
}

#[test]
fn the_environment_is_one_number_of_threads_or_refused() {
    for (value, count) in [("0", Some(0)), ("8", Some(8)), (" 4 ", Some(4)), ("64", Some(64)), ("", None)] {
        assert_eq!(asked(Some(OsStr::new(value))), Ok(count), "{value:?}");
    }
    assert_eq!(asked(None), Ok(None));
    for value in ["65", "-1", "on", "4.5", "4x", " ", "8,11", "8,8", "8,"] {
        assert!(asked(Some(OsStr::new(value))).is_err(), "{value:?}");
    }
}

#[test]
fn unset_and_refused_give_the_number_of_the_processors_and_0_gives_none() {
    let run = |value: Option<&str>, processors| {
        let said = Said::default();
        let given = tracing::subscriber::with_default(said.clone(), || for_the_run(value.map(OsStr::new), processors));
        let said = said.0.lock().unwrap().join("\n");
        (given, said)
    };
    for (processors, count) in [(24, 8), (16, 8), (12, 6), (4, 2), (2, 2), (1, 2), (128, 8)] {
        let not_set = format!("not set: {count} of {processors} processors");
        assert_eq!(run(None, processors), ((count, not_set.clone()), String::new()));
        assert_eq!(run(Some(""), processors).0.0, count);
        for value in ["65", "8 or so"] {
            let ((given, why), said) = run(Some(value), processors);
            assert_eq!((given, why), (count, format!("refused, so as {not_set}")), "{value:?}");
            assert!(said.contains("VSV_LIST_WORKERS is refused and counts as") && said.contains(&not_set), "{said}");
        }
        assert_eq!(run(Some("0"), processors), ((0, "set to 0".to_owned()), String::new()));
        assert_eq!(run(Some("12"), processors).0.0, 12);
    }
}

/// The errors and warnings said on this thread.
#[derive(Clone, Default)]
pub(crate) struct Said(pub(crate) Arc<Mutex<Vec<String>>>);

impl tracing::Subscriber for Said {
    fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
        *meta.level() <= tracing::Level::WARN
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        struct Text(String);
        impl tracing::field::Visit for Text {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                use std::fmt::Write as _;
                let _ = write!(self.0, "{field}={value:?} ");
            }
        }
        let mut text = Text(String::new());
        event.record(&mut text);
        self.0.lock().unwrap().push(text.0);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

#[test]
fn a_run_gets_the_workers_it_asks_for_and_the_processors_number_unasked() {
    let unasked = unasked(processors());
    let cases = [(Some("9"), 9), (Some("0 "), 0), (None, unasked), (Some("8 or so"), unasked)];
    for (value, wanted) in cases {
        let key = format!("VSV_TEST_WORKERS_OF_{}", value.map_or(0, str::len));
        let name = "workers::tests::a_run_gets_the_workers_it_asks_for_and_the_processors_number_unasked";
        // A child is asked about its own case alone.
        if std::env::vars_os().any(|(name, _)| name != key.as_str() && name.to_string_lossy().starts_with("VSV_TEST_WORKERS_OF_")) {
            continue;
        }
        let child = crate::test_child::run_in_isolated_child_with(&key, name, |child| {
            child.env_remove(ENV);
            value.into_iter().for_each(|value| {
                child.env(ENV, value);
            });
        });
        if child {
            let said = Said::default();
            let count = tracing::subscriber::with_default(said.clone(), count);
            assert_eq!((count, on()), (wanted, wanted > 0));
            let said = said.0.lock().unwrap();
            assert_eq!(said.iter().filter(|said| said.contains("VSV_LIST_WORKERS is refused")).count(), usize::from(value == Some("8 or so")), "{said:?}");
            stop();
            return;
        }
    }
}

/// Printed only: from the hand-over to the start of the job, and what the hand-over costs its caller.
#[test]
fn the_time_from_hand_to_run() {
    fn show(name: &str, mut ns: Vec<u64>) {
        ns.sort_unstable();
        let at = |part: usize| ns[(ns.len() - 1) * part / 100] as f64 / 1_000.0;
        println!("{name}: median {:.1} us, p90 {:.1}, p99 {:.1}, longest {:.1} ({} jobs)", at(50), at(90), at(99), at(100), ns.len());
    }
    fn timed(pool: &Pool, number: u64, work: Duration, starts: &Sender<u64>) -> u64 {
        let (handed, starts) = (Instant::now(), starts.clone());
        assert!(pool.hand(Probe::new(number, move |_| {
            let began = Instant::now();
            starts.send((began - handed).as_nanos() as u64).unwrap();
            while began.elapsed() < work {
                std::hint::spin_loop();
            }
            Ran::Did
        })));
        handed.elapsed().as_nanos() as u64
    }
    in_time(|| {
        let pool = Pool::start(8);
        let (starts, started) = channel();
        let mut calls = Vec::new();
        for number in 0..1_000 {
            std::thread::sleep(Duration::from_micros(300));
            calls.push(timed(&pool, number, Duration::ZERO, &starts));
        }
        show("idle pool, hand to run", started.iter().take(1_000).collect());
        show("idle pool, the call", calls);

        pool.take_counts();
        let calls: Vec<u64> = (0..200).map(|number| timed(&pool, number, Duration::from_micros(500), &starts)).collect();
        show("busy pool (200 jobs of 500 us at once, 8 threads), hand to run", started.iter().take(200).collect());
        show("busy pool, the call", calls);
        pool.stop(LIMIT);
        println!("{:?}", pool.take_counts());
    });
}

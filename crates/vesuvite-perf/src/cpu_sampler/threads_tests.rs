use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;

use super::*;
use crate::cpu_sampler::perf_event::probe;

const HZ: u32 = 999;

/// A thread that burns CPU time on request and answers with its CPU clock.
struct Burner {
    tid: u32,
    requests: Sender<Duration>,
    used: Receiver<Duration>,
    thread: JoinHandle<()>,
}

fn thread_cpu_time() -> Duration {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: writes one timespec into a live local.
    let result = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) };
    assert_eq!(result, 0);
    Duration::new(time.tv_sec as u64, time.tv_nsec as u32)
}

/// Some 100 us without a system call. Reading the clock is one: a thread that does nothing else spends half its time in the kernel, and those ticks are neither samples nor losses where `kernel.perf_event_paranoid` is 2 and the event leaves the kernel out.
fn in_our_own_code() {
    for n in 0..100_000u32 {
        std::hint::black_box(n);
    }
}

impl Burner {
    fn start() -> Self {
        let (requests, todo) = channel::<Duration>();
        let (done, used) = channel();
        let (tid_out, tid) = channel();
        let thread = std::thread::spawn(move || {
            // SAFETY: gettid has no preconditions.
            tid_out.send(unsafe { libc::gettid() } as u32).unwrap();
            for budget in todo {
                let end = thread_cpu_time() + budget;
                while thread_cpu_time() < end {
                    in_our_own_code();
                }
                done.send(thread_cpu_time()).unwrap();
            }
        });
        Self {
            tid: tid.recv().unwrap(),
            requests,
            used,
            thread,
        }
    }

    fn burn(&self, millis: u64) -> Duration {
        self.requests.send(Duration::from_millis(millis)).unwrap();
        self.used.recv().unwrap()
    }

    fn exit(self) {
        drop(self.requests);
        self.thread.join().unwrap();
    }
}

/// Only `burner` is sampled, into a ring of one page that holds about 170 samples.
fn sampling(burner: &Burner, lost_counter: bool) -> Threads {
    let supported = probe(HZ).unwrap_or_else(|error| panic!("perf events must work here: {error}"));
    assert!(supported.lost_counter, "these tests need Linux 6.0");
    let settings = EventSettings {
        ring_bytes: 4096,
        lost_counter,
        ..supported
    };
    let mut threads = Threads::new(0, settings);
    threads.attach(burner.tid).unwrap();
    assert_eq!(threads.live.len(), 1);
    threads
}

fn samples(window: &RawWindow) -> u64 {
    window.counts.values().sum()
}

#[track_caller]
fn assert_accounts_for(ticks: u64, used: Duration) {
    let expected = used.as_secs_f64() * f64::from(HZ);
    let ratio = ticks as f64 / expected;
    assert!(
        (0.9..1.1).contains(&ratio),
        "{ticks} samples and losses, but {used:?} of CPU time"
    );
}

#[test]
fn a_ring_that_overflows_before_the_thread_exits_reports_its_losses() {
    let burner = Burner::start();
    let mut threads = sampling(&burner, true);
    let used = burner.burn(600);
    let tid = burner.tid;
    burner.exit();
    threads.retire(tid);
    let window = threads.take_window();
    assert!(window.lost_samples > 300, "{} lost", window.lost_samples);
    assert_accounts_for(samples(&window) + window.lost_samples, used);
    assert_eq!(threads.take_window().lost_samples, 0);
}

#[test]
fn a_ring_that_overflows_before_the_sampler_stops_reports_its_losses() {
    let burner = Burner::start();
    let mut threads = sampling(&burner, true);
    let used = burner.burn(600);
    threads.disable_all();
    threads.drain();
    let window = threads.take_window();
    assert!(window.lost_samples > 300, "{} lost", window.lost_samples);
    assert_accounts_for(samples(&window) + window.lost_samples, used);
    burner.exit();
}

#[test]
fn a_loss_that_also_has_a_lost_record_is_counted_once() {
    for lost_counter in [true, false] {
        let burner = Burner::start();
        let mut threads = sampling(&burner, lost_counter);
        burner.burn(400);
        threads.drain();
        let first = threads.take_window();
        // The drained ring now takes a LOST record in front of the next sample.
        let used = burner.burn(100);
        threads.drain();
        let second = threads.take_window();
        // Without the counter, the loss is only known once that record arrives.
        assert_eq!(first.lost_samples > 0, lost_counter);
        let lost = first.lost_samples + second.lost_samples;
        assert!(lost > 100, "{lost} lost");
        assert_accounts_for(samples(&first) + samples(&second) + lost, used);
        burner.exit();
    }
}

#[test]
fn samples_that_name_another_thread_are_dropped_and_counted() {
    let burner = Burner::start();
    let mut threads = sampling(&burner, true);
    let tid = burner.tid;
    threads.live.get_mut(&tid).unwrap().identity.tid = tid + 1;
    burner.burn(50);
    threads.drain();
    let window = threads.take_window();
    assert_eq!(samples(&window), 0);
    assert!(window.lost_samples > 20, "{} dropped", window.lost_samples);
    burner.exit();
}

#[test]
fn a_first_scan_that_samples_no_thread_is_an_error() {
    let mut settings = probe(HZ).expect("perf events on the test host");
    // Above every `kernel.perf_event_max_sample_rate`, so the kernel refuses each event.
    settings.hz = u32::MAX;
    let mut threads = Threads::new(0, settings);
    let error = threads.attach_first().expect_err("no event can open");
    assert!(matches!(error, CpuSamplerError::Open { .. }), "{error}");

    settings.hz = HZ;
    let mut threads = Threads::new(0, settings);
    threads.attach_first().expect("the same scan with a usable rate");
    assert!(threads.descriptors().count() > 0);
}

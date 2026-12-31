//! One `slow_frame:` line per frame over [`SLOW`], with what the kernel's memory management did around it.
//!
//! The counters are the whole system's. The present thread only compares two times; a worker reads `/proc`.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::time::{Duration, Instant};

const SLOW: Duration = Duration::from_millis(80);
const BASELINE_EVERY: Duration = Duration::from_millis(250);
const BASELINES: usize = 32;
const QUEUE: usize = 32;
const LINES_PER_WINDOW: u32 = 4;
const LINE_WINDOW: Duration = Duration::from_secs(1);

/// Nanoseconds from [`EPOCH`] to the last present, 0 while monitoring is off.
static LAST_PRESENT_NS: AtomicU64 = AtomicU64::new(0);
static EPOCH: OnceLock<Instant> = OnceLock::new();
static WORKER: OnceLock<Option<SyncSender<SlowFrame>>> = OnceLock::new();
/// Slow frames and their microseconds that found the worker's queue full.
static UNQUEUED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[derive(Clone, Copy, Debug)]
struct SlowFrame {
    frame: u64,
    start: Instant,
    took: Duration,
}

/// Running totals since boot; `None` is one the kernel does not give.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Totals {
    memstall_us: Option<u64>,
    compact_stall: Option<u64>,
    allocstall: Option<u64>,
    thp_fallback: Option<u64>,
}

impl Totals {
    fn read() -> Self {
        let file = |path| std::fs::read_to_string(path).unwrap_or_default();
        Self::parse(&file("/proc/pressure/memory"), &file("/proc/vmstat"))
    }

    fn parse(pressure: &str, vmstat: &str) -> Self {
        let mut totals = Self {
            memstall_us: pressure
                .lines()
                .find_map(|l| l.strip_prefix("some "))
                .and_then(|l| l.split_whitespace().find_map(|f| f.strip_prefix("total=")))
                .and_then(|v| v.parse().ok()),
            ..Self::default()
        };
        for line in vmstat.lines() {
            let Some((name, value)) = line.split_once(' ') else { continue };
            let slot = match name {
                "compact_stall" => &mut totals.compact_stall,
                "thp_fault_fallback" => &mut totals.thp_fallback,
                _ if name.starts_with("allocstall") => &mut totals.allocstall,
                _ => continue,
            };
            if let Ok(value) = value.trim().parse::<u64>() {
                *slot = Some(slot.unwrap_or(0) + value);
            }
        }
        totals
    }

    fn since(&self, before: &Self) -> Self {
        let delta = |now: Option<u64>, then: Option<u64>| Some(now?.saturating_sub(then?));
        Self {
            memstall_us: delta(self.memstall_us, before.memstall_us),
            compact_stall: delta(self.compact_stall, before.compact_stall),
            allocstall: delta(self.allocstall, before.allocstall),
            thp_fallback: delta(self.thp_fallback, before.thp_fallback),
        }
    }

    fn complete(&self) -> bool {
        self.memstall_us.is_some()
            && self.compact_stall.is_some()
            && self.allocstall.is_some()
            && self.thp_fallback.is_some()
    }
}

#[derive(Default)]
struct Baselines(VecDeque<(Instant, Totals)>);

impl Baselines {
    fn push(&mut self, at: Instant, totals: Totals) {
        if self.0.len() == BASELINES {
            self.0.pop_front();
        }
        self.0.push_back((at, totals));
    }

    /// The newest sample from before `start`, else the oldest there is, so a sample taken inside the frame hides nothing.
    fn before(&self, start: Instant) -> Option<&(Instant, Totals)> {
        self.0.iter().rev().find(|(at, _)| *at <= start).or_else(|| self.0.front())
    }
}

#[derive(Default)]
struct Limiter {
    window: Option<Instant>,
    lines: u32,
    skipped: u64,
    skipped_time: Duration,
}

impl Limiter {
    fn allow(&mut self, now: Instant, took: Duration) -> bool {
        if self.window.is_none_or(|at| now.saturating_duration_since(at) >= LINE_WINDOW) {
            self.window = Some(now);
            self.lines = 0;
        }
        self.lines += 1;
        if self.lines <= LINES_PER_WINDOW {
            return true;
        }
        self.skip(1, took);
        false
    }

    fn skip(&mut self, frames: u64, time: Duration) {
        self.skipped += frames;
        self.skipped_time += time;
    }

    /// The frames without a line, once their window is over.
    fn take_skipped(&mut self, now: Instant) -> Option<(u64, Duration)> {
        let over = self.window.is_none_or(|at| now.saturating_duration_since(at) >= LINE_WINDOW);
        (self.skipped > 0 && over).then(|| (std::mem::take(&mut self.skipped), std::mem::take(&mut self.skipped_time)))
    }
}

fn format_line(f: &SlowFrame, delta: &Totals, window: Option<Duration>) -> String {
    let show = |v: Option<u64>| v.map_or_else(|| "na".to_owned(), |v| v.to_string());
    format!(
        "slow_frame: frame={} ms={:.1} memstall_us={} compact_stall={} allocstall={} thp_fallback={} window_ms={}",
        f.frame,
        f.took.as_secs_f64() * 1e3,
        show(delta.memstall_us),
        show(delta.compact_stall),
        show(delta.allocstall),
        show(delta.thp_fallback),
        show(window.map(|w| w.as_millis() as u64)),
    )
}

/// The frame that ends at `now`, if it was slow; the first after monitoring came on has no start.
fn slow_since(last_ns: u64, now_ns: u64) -> Option<Duration> {
    let took = Duration::from_nanos(now_ns.saturating_sub(last_ns));
    (last_ns != 0 && took > SLOW).then_some(took)
}

/// Called at each present; `monitoring` off costs one store and starts nothing.
pub(super) fn presented(frame: u64, now: Instant, monitoring: bool) {
    if !monitoring {
        LAST_PRESENT_NS.store(0, Ordering::Relaxed);
        return;
    }
    let now_ns = now.saturating_duration_since(*EPOCH.get_or_init(|| now)).as_nanos() as u64 + 1;
    let last_ns = LAST_PRESENT_NS.swap(now_ns, Ordering::Relaxed);
    let Some(worker) = WORKER.get_or_init(start_worker) else { return };
    let Some(took) = slow_since(last_ns, now_ns) else { return };
    let start = now.checked_sub(took).unwrap_or(now);
    if worker.try_send(SlowFrame { frame, start, took }).is_err() {
        UNQUEUED[0].fetch_add(1, Ordering::Relaxed);
        UNQUEUED[1].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
    }
}

fn start_worker() -> Option<SyncSender<SlowFrame>> {
    let (tx, rx) = sync_channel(QUEUE);
    match std::thread::Builder::new().name("vesuvite-slow-frame".into()).spawn(move || work(&rx)) {
        Ok(_) => Some(tx),
        Err(err) => {
            tracing::warn!(%err, "slow_frame: no worker thread; slow frames get no line in this run");
            None
        }
    }
}

fn work(frames: &Receiver<SlowFrame>) {
    let mut baselines = Baselines::default();
    let mut limiter = Limiter::default();
    let mut told_incomplete = false;
    loop {
        let slow = match frames.recv_timeout(BASELINE_EVERY) {
            Ok(slow) => Some(slow),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => return,
        };
        let now = Instant::now();
        if slow.is_some() || LAST_PRESENT_NS.load(Ordering::Relaxed) != 0 {
            let totals = Totals::read();
            if !totals.complete() && !told_incomplete {
                told_incomplete = true;
                tracing::warn!(?totals, "slow_frame: /proc/pressure/memory or /proc/vmstat lacks a counter; it prints as na");
            }
            if let Some(slow) = slow
                && limiter.allow(now, slow.took)
            {
                let before = baselines.before(slow.start);
                let delta = before.map(|(_, then)| totals.since(then)).unwrap_or_default();
                let window = before.map(|(at, _)| now.saturating_duration_since(*at));
                tracing::info!("{}", format_line(&slow, &delta, window));
            }
            baselines.push(now, totals);
        } else {
            baselines.0.clear();
        }
        let [lost, lost_us] = UNQUEUED.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
        limiter.skip(lost, Duration::from_micros(lost_us));
        if let Some((frames, time)) = limiter.take_skipped(now) {
            tracing::info!("slow_frame_skipped: frames={frames} ms={:.1}", time.as_secs_f64() * 1e3);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PRESSURE: &str = "some avg10=0.43 avg60=5.51 avg300=8.96 total=558932805\nfull avg10=0.41 avg60=5.45 avg300=8.84 total=353068667\n";
    const VMSTAT: &str = "allocstall_dma 0\nallocstall_normal 129450\nallocstall_movable 1917725\ncompact_stall 1661954\ncompact_fail 1533102\nthp_fault_fallback 4193235\nthp_fault_fallback_charge 7\n";

    fn totals(n: u64) -> Totals {
        Totals { memstall_us: Some(n), compact_stall: Some(n), allocstall: Some(n), thp_fallback: Some(n) }
    }

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn parses_the_some_line_and_sums_every_zone() {
        let t = Totals::parse(PRESSURE, VMSTAT);
        assert_eq!(t.memstall_us, Some(558_932_805));
        assert_eq!(t.compact_stall, Some(1_661_954));
        assert_eq!(t.allocstall, Some(129_450 + 1_917_725));
        assert_eq!(t.thp_fallback, Some(4_193_235));
    }

    #[test]
    fn a_counter_the_kernel_lacks_is_na_not_zero() {
        let now = Totals::parse("", "allocstall_normal 5\ncompact_stall x\n");
        assert!(!now.complete());
        let before = Totals { allocstall: Some(2), ..Totals::default() };
        let f = SlowFrame { frame: 9, start: Instant::now(), took: ms(120) };
        assert_eq!(
            format_line(&f, &now.since(&before), Some(ms(300))),
            "slow_frame: frame=9 ms=120.0 memstall_us=na compact_stall=na allocstall=3 thp_fallback=na window_ms=300"
        );
    }

    #[test]
    fn the_delta_starts_at_the_last_sample_before_the_frame() {
        let t0 = Instant::now();
        let mut b = Baselines::default();
        assert!(b.before(t0).is_none());
        for i in 0..4 {
            b.push(t0 + ms(250 * i), totals(10 * i));
        }
        let (at, then) = b.before(t0 + ms(400)).unwrap();
        assert_eq!((*at, totals(100).since(then)), (t0 + ms(250), totals(90)));
        for i in 4..40 {
            b.push(t0 + ms(250 * i), totals(10 * i));
        }
        assert_eq!(b.0.len(), BASELINES);
        assert_eq!(b.before(t0).unwrap().1, totals(80), "a frame older than every sample takes the oldest");
    }

    #[test]
    fn only_a_frame_over_the_limit_with_a_known_start_is_slow() {
        let at = |n: u64| ms(n).as_nanos() as u64;
        assert_eq!(slow_since(0, at(500)), None);
        assert_eq!(slow_since(at(100), at(180)), None);
        assert_eq!(slow_since(at(100), at(181)), Some(ms(81)));
    }

    #[test]
    fn frames_past_the_line_limit_are_counted() {
        let t0 = Instant::now();
        let mut l = Limiter::default();
        let printed = (0..7).filter(|_| l.allow(t0, ms(100))).count();
        assert_eq!(printed, LINES_PER_WINDOW as usize);
        assert_eq!(l.take_skipped(t0 + ms(500)), None);
        l.skip(2, ms(50));
        assert_eq!(l.take_skipped(t0 + LINE_WINDOW), Some((5, ms(350))));
        assert_eq!(l.take_skipped(t0 + LINE_WINDOW), None);
        assert!(l.allow(t0 + LINE_WINDOW, ms(100)));
    }

    #[test]
    fn this_kernel_gives_running_totals() {
        let before = Totals::read();
        assert!(before.compact_stall.is_some() || before.allocstall.is_some(), "{before:?}");
        let after = Totals::read();
        assert!(after.allocstall >= before.allocstall);
    }
}

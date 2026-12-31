//! The CPU time of the prepares: unlike their wall time it does not grow when other programs take the cores.

use super::execute::PrepPhase;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static TOTAL_NS: AtomicU64 = AtomicU64::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);
/// By phase, counted only while the card is timed: every lap then asks the kernel for this thread's clock.
static PHASE_NS: [AtomicU64; PrepPhase::N] = [const { AtomicU64::new(0) }; PrepPhase::N];

#[derive(Clone, Copy)]
struct Running {
    began: u64,
    last: u64,
    by_phase: bool,
}

thread_local! {
    static RUNNING: Cell<Option<Running>> = const { Cell::new(None) };
}

/// This thread's CPU time; `None` where the system does not tell.
pub(crate) fn now_ns() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: `t` is a timespec for the call to fill.
        let ok = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) } == 0;
        ok.then(|| t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64)
    }
    #[cfg(not(target_os = "linux"))]
    None
}

pub(super) fn begin(by_phase: bool) {
    RUNNING.set(now_ns().map(|t| Running { began: t, last: t, by_phase }));
}

pub(super) fn lap(phase: PrepPhase) {
    if let Some(run) = RUNNING.get().filter(|r| r.by_phase)
        && let Some(now) = now_ns()
    {
        PHASE_NS[phase as usize].fetch_add(now.saturating_sub(run.last), Relaxed);
        RUNNING.set(Some(Running { last: now, ..run }));
    }
}

pub(super) fn end() {
    if let Some(run) = RUNNING.take()
        && let Some(now) = now_ns()
    {
        TOTAL_NS.fetch_add(now.saturating_sub(run.began), Relaxed);
        CALLS.fetch_add(1, Relaxed);
    }
}

/// The line since the last one, ms a frame; `None` when no prepare ended.
pub(crate) fn take_line(frames: u64) -> Option<String> {
    let calls = CALLS.swap(0, Relaxed);
    let total = TOTAL_NS.swap(0, Relaxed);
    let phases: [u64; PrepPhase::N] = std::array::from_fn(|i| PHASE_NS[i].swap(0, Relaxed));
    if calls == 0 || frames == 0 {
        return None;
    }
    let ms = |ns: u64| ns as f64 / 1e6 / frames as f64;
    let parts: Vec<String> =
        PrepPhase::NAMES.iter().zip(phases).filter(|&(_, ns)| ns > 0).map(|(name, ns)| format!("{name}={:.2}", ms(ns))).collect();
    let parts = if parts.is_empty() { "by phase only with card times".to_owned() } else { parts.join(" ") };
    Some(format!("prep_cpu: calls={:.1} ms per frame={:.2} [{parts}]", calls as f64 / frames as f64, ms(total)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prepare_counts_its_cpu_time_and_not_the_time_it_slept() {
        let _ = take_line(1);
        begin(true);
        let until = now_ns().expect("linux") + 3_000_000;
        while now_ns().expect("linux") < until {}
        lap(PrepPhase::Ask);
        std::thread::sleep(std::time::Duration::from_millis(30));
        lap(PrepPhase::Behind);
        end();
        let line = take_line(1).expect("one prepare ended");
        let ms = |key: &str| -> f64 {
            let at = line.find(key).unwrap_or_else(|| panic!("{key} in {line}")) + key.len();
            line[at..].chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect::<String>().parse().expect("a number")
        };
        assert!(ms("[ask=") >= 3.0, "{line}");
        assert!(!line.contains("behind=") || ms("behind=") < 15.0, "the 30 ms asleep are not counted: {line}");
    }
}

//! Time inside `vkQueueSubmit2`, apart from the layer's own work around it.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// What the driver took for the submits since the last [`SubmitClock::take`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SubmitWindow {
    pub(crate) calls: u64,
    pub(crate) cmd_bufs: u64,
    pub(crate) ns: u64,
    pub(crate) ns_max: u64,
}

pub(crate) struct SubmitClock {
    calls: AtomicU64,
    cmd_bufs: AtomicU64,
    ns: AtomicU64,
    ns_max: AtomicU64,
}

pub(crate) static SUBMIT_CLOCK: SubmitClock = SubmitClock::new();

thread_local! {
    static LAST_CALL: std::cell::Cell<Option<(Instant, Duration)>> = const { std::cell::Cell::new(None) };
}

/// When this thread's last submit called the driver, and how long that took.
pub(crate) fn last_call() -> Option<(Instant, Duration)> {
    LAST_CALL.get()
}

impl SubmitClock {
    const fn new() -> Self {
        Self { calls: AtomicU64::new(0), cmd_bufs: AtomicU64::new(0), ns: AtomicU64::new(0), ns_max: AtomicU64::new(0) }
    }

    pub(super) fn note(&self, cmd_bufs: usize, called: Instant, took: Duration) {
        LAST_CALL.set(Some((called, took)));
        let ns = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.cmd_bufs.fetch_add(cmd_bufs as u64, Ordering::Relaxed);
        self.ns.fetch_add(ns, Ordering::Relaxed);
        self.ns_max.fetch_max(ns, Ordering::Relaxed);
    }

    /// The window so far, starting the next one; a submit noted meanwhile may split across the two.
    pub(crate) fn take(&self) -> SubmitWindow {
        SubmitWindow {
            calls: self.calls.swap(0, Ordering::Relaxed),
            cmd_bufs: self.cmd_bufs.swap(0, Ordering::Relaxed),
            ns: self.ns.swap(0, Ordering::Relaxed),
            ns_max: self.ns_max.swap(0, Ordering::Relaxed),
        }
    }
}

const SUMMARY_EVERY_MS: u64 = 5_000;

/// Says every five seconds what the driver took for the submits, and what the command pools hold.
pub(crate) fn log_summary() {
    static START: OnceLock<Instant> = OnceLock::new();
    static SAID_MS: AtomicU64 = AtomicU64::new(0);
    let now = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let said = SAID_MS.load(Ordering::Relaxed);
    if now.saturating_sub(said) < SUMMARY_EVERY_MS || SAID_MS.compare_exchange(said, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let sent = SUBMIT_CLOCK.take();
    let [pools_keep, pools_let_go, let_go] = crate::cmd::pool_totals();
    tracing::info!(
        target: "vesuvite_gpu_vk::lat",
        "queue submit summary: calls={} cmd_bufs={} driver_ms={:.2} driver_max_ms={:.2}; command pools have room for {pools_keep} commands, since the start {pools_let_go} gave up room for {let_go}",
        sent.calls,
        sent.cmd_bufs,
        sent.ns as f64 / 1e6,
        sent.ns_max as f64 / 1e6,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_sums_its_submits_and_ends_when_taken() {
        let clock = SubmitClock::new();
        let called = Instant::now();
        clock.note(3, called, Duration::from_nanos(50));
        clock.note(0, called, Duration::from_nanos(200));
        clock.note(4, called, Duration::from_nanos(10));
        assert_eq!(last_call(), Some((called, Duration::from_nanos(10))));
        assert_eq!(clock.take(), SubmitWindow { calls: 3, cmd_bufs: 7, ns: 260, ns_max: 200 });
        assert_eq!(clock.take(), SubmitWindow::default());
    }
}

//! Process-wide HostBackend registration seam.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::{self, ThreadId};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::HostBackend;
use vesuvite_gpu_abi::backend::DeviceFate;
use vesuvite_gpu_abi::parity::{
    DrainOutcome, IncompleteReason, LeaseTracker, ParityBackendFinalize, ParityGate, ParityLease,
    ParityReport, ParitySink, Validator, build_report, global_leases,
};

static BACKEND: OnceLock<&'static dyn HostBackend> = OnceLock::new();
type QuiesceHook = fn();
static QUIESCE_HOST: OnceLock<QuiesceHook> = OnceLock::new();
static SHUT: AtomicBool = AtomicBool::new(false);
static HOST_QUIESCED: QuiesceGate = QuiesceGate::new();

pub fn install_backend(backend: Box<dyn HostBackend>) {
    let leaked: &'static dyn HostBackend = Box::leak(backend);
    #[cfg(target_os = "linux")]
    leaked.swapchain_screen_by(|| vesuvite_win32_linux::wsi_sdl3::screen().map(|screen| (screen.refresh, screen.name)));
    let _ = BACKEND.set(leaked);
}

pub(crate) fn register_shutdown_quiesce(hook: QuiesceHook) {
    let _ = QUIESCE_HOST.set(hook);
}

pub fn backend() -> Option<&'static dyn HostBackend> {
    BACKEND.get().copied()
}

pub fn require_backend() -> &'static dyn HostBackend {
    BACKEND
        .get()
        .copied()
        .expect("HostBackend not installed via vesuvite_gpu::install_backend")
}

struct ParityCounterTriple {
    witness: FaultCounter,
    fault: FaultCounter,
    incomplete: FaultCounter,
}

impl ParityCounterTriple {
    const fn new(subsystem: &'static str) -> Self {
        Self {
            witness: FaultCounter::new(FaultKind::Count, subsystem, "witness")
                .what("parity validator clean observation count"),
            fault: FaultCounter::new(FaultKind::Invariant, subsystem, "fault")
                .what("parity validator invariant fault count"),
            incomplete: FaultCounter::new(FaultKind::Count, subsystem, "incomplete")
                .what("parity validator incomplete observation count"),
        }
    }

    fn register(&'static self) {
        self.witness.register();
        self.fault.register();
        self.incomplete.register();
    }
}

static HOST_PARITY_REPLACEMENT: ParityCounterTriple =
    ParityCounterTriple::new(Validator::Replacement.subsystem());
static HOST_PARITY_HEAP: ParityCounterTriple =
    ParityCounterTriple::new(Validator::Heap.subsystem());
static HOST_PARITY_INDIRECT: ParityCounterTriple =
    ParityCounterTriple::new(Validator::Indirect.subsystem());
static HOST_PARITY_WAR: ParityCounterTriple =
    ParityCounterTriple::new(Validator::War.subsystem());
static HOST_PARITY_TLAS: ParityCounterTriple =
    ParityCounterTriple::new(Validator::Tlas.subsystem());

static HOST_PARITY_GATE: ParityGate = ParityGate::new();

fn register_host_parity_counters() {
    HOST_PARITY_REPLACEMENT.register();
    HOST_PARITY_HEAP.register();
    HOST_PARITY_INDIRECT.register();
    HOST_PARITY_WAR.register();
    HOST_PARITY_TLAS.register();
}

fn host_counter_triple(v: Validator) -> Option<&'static ParityCounterTriple> {
    match v {
        Validator::Replacement => Some(&HOST_PARITY_REPLACEMENT),
        Validator::Heap => Some(&HOST_PARITY_HEAP),
        Validator::Indirect => Some(&HOST_PARITY_INDIRECT),
        Validator::War => Some(&HOST_PARITY_WAR),
        Validator::Tlas => Some(&HOST_PARITY_TLAS),
        Validator::View | Validator::Linkage | Validator::Pso | Validator::Sampler => None,
    }
}

struct HostParitySink;

static HOST_PARITY_SINK: HostParitySink = HostParitySink;

impl ParitySink for HostParitySink {
    fn record_witness(&self, v: Validator) {
        match host_counter_triple(v) {
            Some(triple) => {
                triple.witness.hit();
            }
            None => {
                vesuvite_core::invariant_failed!(
                    "parity.host",
                    "unexpected_validator",
                    "validator={} witness routed to host parity sink",
                    v.key()
                );
            }
        }
    }

    fn record_fault(&self, v: Validator, code: &'static str, detail: &str) {
        match host_counter_triple(v) {
            Some(triple) => {
                vesuvite_core::faults::invariant_failed(&triple.fault, format_args!("{code}: {detail}"));
            }
            None => {
                vesuvite_core::invariant_failed!(
                    "parity.host",
                    "unexpected_validator",
                    "validator={} fault code={code} routed to host parity sink: {detail}",
                    v.key()
                );
            }
        }
    }

    fn record_fault_quiet(&self, v: Validator, code: &'static str, detail: &str) {
        match host_counter_triple(v) {
            Some(triple) => {
                triple.fault.hit();
            }
            None => {
                vesuvite_core::invariant_failed!(
                    "parity.host",
                    "unexpected_validator",
                    "validator={} fault code={code} routed to host parity sink: {detail}",
                    v.key()
                );
            }
        }
    }

    fn record_incomplete(&self, v: Validator, reason: IncompleteReason, detail: &str) {
        match host_counter_triple(v) {
            Some(triple) => {
                let nth = triple.incomplete.hit();
                if should_warn_pow2(nth) {
                    tracing::warn!(
                        subsystem = v.subsystem(),
                        validator = v.key(),
                        reason = reason.as_str(),
                        nth,
                        "parity incomplete: {detail} (said at each count that doubles)"
                    );
                }
            }
            None => {
                vesuvite_core::invariant_failed!(
                    "parity.host",
                    "unexpected_validator",
                    "validator={} incomplete reason={} routed to host parity sink: {detail}",
                    v.key(),
                    reason.as_str()
                );
            }
        }
    }
}

#[inline]
pub(crate) fn parity_enabled() -> bool {
    HOST_PARITY_GATE.is_enabled_with_init(register_host_parity_counters)
}

#[allow(dead_code)]
pub(crate) fn parity_sink() -> &'static dyn ParitySink {
    &HOST_PARITY_SINK
}

#[allow(dead_code)]
#[inline]
pub(crate) fn parity_try_lease() -> Option<ParityLease<'static>> {
    if !parity_enabled() {
        return None;
    }
    global_leases().try_acquire()
}

trait BackendExit {
    fn flush_workers(&self) -> bool;
    fn shutdown(&self, fate: DeviceFate);
    fn parity_register_counters(&self) {}
    fn parity_finalize_for_shutdown(&self) -> ParityBackendFinalize {
        ParityBackendFinalize::default()
    }
}

impl BackendExit for dyn HostBackend {
    fn flush_workers(&self) -> bool {
        HostBackend::flush_workers(self)
    }

    fn shutdown(&self, fate: DeviceFate) {
        self.teardown_device(fate);
    }

    fn parity_register_counters(&self) {
        HostBackend::parity_register_counters(self);
    }

    fn parity_finalize_for_shutdown(&self) -> ParityBackendFinalize {
        HostBackend::parity_finalize_for_shutdown(self)
    }
}

enum QuiesceState {
    Idle,
    Running(ThreadId),
    Done,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuiesceOutcome {
    Completed,
    Failed,
    Reentered,
}

struct QuiesceGate {
    state: Mutex<QuiesceState>,
    done: Condvar,
}

struct FinishQuiesce<'a> {
    gate: &'a QuiesceGate,
    completed: bool,
}

impl Drop for FinishQuiesce<'_> {
    fn drop(&mut self) {
        let end = if self.completed { QuiesceState::Done } else { QuiesceState::Failed };
        *self.gate.lock() = end;
        self.gate.done.notify_all();
    }
}

impl QuiesceGate {
    const fn new() -> Self {
        Self { state: Mutex::new(QuiesceState::Idle), done: Condvar::new() }
    }

    fn lock(&self) -> MutexGuard<'_, QuiesceState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs `f` on the first caller; other threads block until it ended, the owner thread re-entering gets `Reentered`.
    fn run_once(&self, f: impl FnOnce()) -> QuiesceOutcome {
        let me = thread::current().id();
        let mut state = self.lock();
        loop {
            match *state {
                QuiesceState::Done => return QuiesceOutcome::Completed,
                QuiesceState::Failed => return QuiesceOutcome::Failed,
                QuiesceState::Running(owner) if owner == me => return QuiesceOutcome::Reentered,
                QuiesceState::Running(_) => {
                    state = self.done.wait(state).unwrap_or_else(PoisonError::into_inner);
                }
                QuiesceState::Idle => break,
            }
        }
        *state = QuiesceState::Running(me);
        drop(state);
        let mut finish = FinishQuiesce { gate: self, completed: false };
        f();
        finish.completed = true;
        QuiesceOutcome::Completed
    }
}

fn flush_workers_with<T: BackendExit + ?Sized>(
    host_quiesced: &QuiesceGate,
    quiesce: impl FnOnce(),
    b: Option<&T>,
) -> bool {
    let host_outcome = host_quiesced.run_once(quiesce);
    if host_outcome != QuiesceOutcome::Completed {
        return false;
    }
    b.is_none_or(T::flush_workers)
}

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ParityShutdownOutcome {
    shutdown_incomplete: bool,
    report_emitted: bool,
    note: Option<String>,
}

fn push_shutdown_note(slot: &mut Option<String>, msg: &str) {
    if msg.is_empty() {
        return;
    }
    match slot {
        Some(existing) => {
            existing.push_str("; ");
            existing.push_str(msg);
        }
        None => *slot = Some(msg.to_owned()),
    }
}

fn fault_snapshot_entries() -> Vec<(String, String, u64)> {
    vesuvite_core::faults::snapshot()
        .into_iter()
        .map(|entry| (entry.subsystem.to_owned(), entry.name.to_owned(), entry.count))
        .collect()
}

fn format_parity_rows(report: &ParityReport) -> String {
    let mut out = String::new();
    for (idx, row) in report.rows.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        let _ = write!(
            out,
            "{}[status={} witness={} fault={} incomplete={}]",
            row.validator,
            row.status.label(),
            row.witness,
            row.fault,
            row.incomplete
        );
    }
    out
}

fn emit_parity_report(report: &ParityReport) {
    let summary = report.format_summary();
    let rows = format_parity_rows(report);
    let has_faults = report.has_faults();
    let shutdown_note = report.shutdown_note.as_deref().unwrap_or("");
    tracing::info!(
        target: "vesuvite.parity",
        shutdown_incomplete = report.shutdown_incomplete,
        shutdown_note,
        has_faults,
        rows = %rows,
        "parity shutdown report\n{summary}"
    );
}

#[allow(clippy::too_many_arguments)]
fn shutdown_once_with_parity<T: BackendExit + ?Sized>(
    flag: &AtomicBool,
    host_quiesced: &QuiesceGate,
    fate: DeviceFate,
    quiesce: impl FnOnce(),
    b: Option<&T>,
    parity_enabled: bool,
    leases: &LeaseTracker,
    snapshot_entries: impl FnOnce() -> Vec<(String, String, u64)>,
    mut on_report: impl FnMut(&ParityReport),
) -> ParityShutdownOutcome {
    // Check TLS lease before host quiesce (which can call wait_idle under queue locks) and before claiming SHUT.
    if parity_enabled && leases.current_thread_holds_lease() {
        let note = "reentrant shutdown while calling thread holds an active parity lease";
        vesuvite_core::invariant_failed!(
            "parity.shutdown",
            "reentrant_lease_holder",
            "thread={:?} called shutdown while holding an active parity lease; skipping quiesce and teardown",
            thread::current().id()
        );
        tracing::warn!(
            target: "vesuvite.parity",
            shutdown_incomplete = true,
            reason = "reentrant_lease_holder",
            "{note}"
        );
        return ParityShutdownOutcome {
            shutdown_incomplete: true,
            report_emitted: false,
            note: Some(note.to_owned()),
        };
    }

    let outcome = host_quiesced.run_once(quiesce);
    if fate == DeviceFate::Destroy && outcome != QuiesceOutcome::Completed {
        return ParityShutdownOutcome::default();
    }
    if flag.swap(true, Ordering::AcqRel) {
        return ParityShutdownOutcome::default();
    }
    if !parity_enabled {
        if let Some(b) = b {
            b.shutdown(fate);
        }
        return ParityShutdownOutcome::default();
    }

    let mut shutdown_incomplete = false;
    let mut shutdown_note = None;
    if outcome != QuiesceOutcome::Completed {
        shutdown_incomplete = true;
        push_shutdown_note(&mut shutdown_note, "host quiesce did not complete");
    }

    let mut workers_flushed = true;
    if let Some(b) = b {
        b.parity_register_counters();
        workers_flushed = b.flush_workers();
    }

    if leases.begin_drain() == DrainOutcome::ReentrantSameThread {
        shutdown_incomplete = true;
        push_shutdown_note(&mut shutdown_note, "reentrant parity lease drain on shutdown thread");
    }

    if let Some(b) = b {
        let finalized = b.parity_finalize_for_shutdown();
        if finalized.incomplete {
            shutdown_incomplete = true;
            match finalized.note.as_deref() {
                Some(note) if !note.is_empty() => push_shutdown_note(&mut shutdown_note, note),
                _ => push_shutdown_note(&mut shutdown_note, "backend parity finalize incomplete"),
            }
        } else {
            if let Some(note) = finalized.note.as_deref() {
                push_shutdown_note(&mut shutdown_note, note);
            }
            if !workers_flushed {
                shutdown_incomplete = true;
                push_shutdown_note(&mut shutdown_note, "backend worker flush did not complete");
            }
        }
        b.shutdown(fate);
    }

    let entries = snapshot_entries();
    let report = build_report(&entries, shutdown_incomplete, shutdown_note);
    on_report(&report);
    ParityShutdownOutcome {
        shutdown_incomplete: report.shutdown_incomplete,
        report_emitted: true,
        note: report.shutdown_note,
    }
}

#[cfg(test)]
fn shutdown_once_with<T: BackendExit + ?Sized>(
    flag: &AtomicBool,
    host_quiesced: &QuiesceGate,
    fate: DeviceFate,
    quiesce: impl FnOnce(),
    b: Option<&T>,
) {
    let leases = LeaseTracker::new();
    let _ = shutdown_once_with_parity(
        flag,
        host_quiesced,
        fate,
        quiesce,
        b,
        false,
        &leases,
        Vec::new,
        |_| {},
    );
}

#[cfg(test)]
fn shutdown_once<T: BackendExit + ?Sized>(flag: &AtomicBool, b: Option<&T>) {
    shutdown_once_with(flag, &QuiesceGate::new(), DeviceFate::Destroy, || {}, b);
}

fn quiesce_host() {
    if let Some(hook) = QUIESCE_HOST.get().copied() {
        hook();
    } else {
        crate::host::quiesce_for_shutdown();
    }
}

/// Drains host producers (once), then the backend's own workers, so a following cache save sees no live writers.
pub fn flush_backend_workers() -> bool {
    flush_workers_with(&HOST_QUIESCED, quiesce_host, backend())
}

pub fn shutdown_backend() {
    let enabled = parity_enabled();
    let _ = shutdown_once_with_parity(
        &SHUT,
        &HOST_QUIESCED,
        DeviceFate::Destroy,
        quiesce_host,
        backend(),
        enabled,
        global_leases(),
        fault_snapshot_entries,
        emit_parity_report,
    );
}

pub fn quiesce_backend_for_exit() {
    let enabled = parity_enabled();
    let _ = shutdown_once_with_parity(
        &SHUT,
        &HOST_QUIESCED,
        DeviceFate::KeepForProcessExit,
        quiesce_host,
        backend(),
        enabled,
        global_leases(),
        fault_snapshot_entries,
        emit_parity_report,
    );
}

#[cfg(test)]
mod tests {
    use std::panic::{self, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::sync::{Barrier, Mutex};
    use std::thread;
    use std::time::Duration;

    use vesuvite_gpu_abi::backend::DeviceFate;
    use vesuvite_gpu_abi::parity::{
        ALL_VALIDATORS, LeaseTracker, ParityBackendFinalize, ParityReport, RowStatus, Validator,
    };

    use super::{
        BackendExit, QuiesceGate, QuiesceOutcome, flush_workers_with, shutdown_once,
        shutdown_once_with, shutdown_once_with_parity,
    };

    struct CountingShutdown(AtomicUsize);

    impl BackendExit for CountingShutdown {
        fn flush_workers(&self) -> bool {
            true
        }

        fn shutdown(&self, _fate: DeviceFate) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct OrderedShutdown(Mutex<Vec<&'static str>>);

    impl OrderedShutdown {
        fn push(&self, step: &'static str) {
            self.0.lock().unwrap().push(step);
        }
    }

    impl BackendExit for OrderedShutdown {
        fn flush_workers(&self) -> bool {
            self.push("flush");
            true
        }

        fn shutdown(&self, _fate: DeviceFate) {
            self.push("backend");
        }
    }

    struct FateShutdown(Mutex<Vec<DeviceFate>>);

    impl BackendExit for FateShutdown {
        fn flush_workers(&self) -> bool {
            true
        }

        fn shutdown(&self, fate: DeviceFate) {
            self.0.lock().unwrap().push(fate);
        }
    }

    #[test]
    fn shutdown_backend_is_idempotent() {
        let flag = AtomicBool::new(false);
        let target = CountingShutdown(AtomicUsize::new(0));
        shutdown_once(&flag, Some(&target));
        shutdown_once(&flag, Some(&target));
        shutdown_once(&flag, Some(&target));
        assert_eq!(target.0.load(Ordering::SeqCst), 1);

        let none_flag = AtomicBool::new(false);
        shutdown_once::<CountingShutdown>(&none_flag, None);
        shutdown_once(&none_flag, Some(&target));
        assert_eq!(target.0.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn shutdown_quiesce_runs_before_backend_shutdown_once() {
        let flag = AtomicBool::new(false);
        let host = QuiesceGate::new();
        let target = OrderedShutdown(Mutex::new(Vec::new()));
        let fate = DeviceFate::Destroy;
        shutdown_once_with(&flag, &host, fate, || target.push("quiesce"), Some(&target));
        shutdown_once_with(&flag, &host, fate, || target.push("quiesce"), Some(&target));
        assert_eq!(*target.0.lock().unwrap(), vec!["quiesce", "backend"]);
    }

    #[test]
    fn flush_quiesces_host_first_and_exit_does_not_quiesce_again() {
        let flag = AtomicBool::new(false);
        let host = QuiesceGate::new();
        let target = OrderedShutdown(Mutex::new(Vec::new()));
        assert!(flush_workers_with(&host, || target.push("quiesce"), Some(&target)));
        assert!(flush_workers_with(&host, || target.push("quiesce"), Some(&target)));
        let fate = DeviceFate::KeepForProcessExit;
        shutdown_once_with(&flag, &host, fate, || target.push("quiesce"), Some(&target));
        assert_eq!(*target.0.lock().unwrap(), vec!["quiesce", "flush", "flush", "backend"]);
    }

    #[test]
    fn flush_without_a_backend_still_quiesces_the_host() {
        let host = QuiesceGate::new();
        let ran = AtomicUsize::new(0);
        let flushed = flush_workers_with::<CountingShutdown>(
            &host,
            || {
                ran.fetch_add(1, Ordering::SeqCst);
            },
            None,
        );
        assert!(flushed);
        assert_eq!(ran.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn concurrent_flush_waits_for_in_flight_host_quiesce() {
        let gate = QuiesceGate::new();
        let shut = AtomicBool::new(false);
        let events = OrderedShutdown(Mutex::new(Vec::new()));
        let drains = AtomicUsize::new(0);
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (flushed_tx, flushed_rx) = mpsc::channel();
        let a_backend = CountingShutdown(AtomicUsize::new(0));

        thread::scope(|s| {
            let (gate, shut, events, drains, a_backend) = (&gate, &shut, &events, &drains, &a_backend);
            s.spawn(move || {
                let hook = || {
                    drains.fetch_add(1, Ordering::SeqCst);
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    events.push("drain_done");
                };
                shutdown_once_with(shut, gate, DeviceFate::Destroy, hook, Some(a_backend));
            });
            entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();

            s.spawn(move || {
                let second_drain = || {
                    drains.fetch_add(1, Ordering::SeqCst);
                };
                let flushed = flush_workers_with(gate, second_drain, Some(events));
                flushed_tx.send(flushed).unwrap();
            });
            assert_eq!(flushed_rx.recv_timeout(Duration::from_millis(100)), Err(RecvTimeoutError::Timeout));
            assert!(events.0.lock().unwrap().is_empty());

            release_tx.send(()).unwrap();
            assert_eq!(flushed_rx.recv_timeout(Duration::from_secs(5)), Ok(true));
        });

        assert_eq!(*events.0.lock().unwrap(), vec!["drain_done", "flush"]);
        assert_eq!(drains.load(Ordering::SeqCst), 1);
        assert_eq!(a_backend.0.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn quiesce_gate_reentry_on_the_owner_thread_does_not_deadlock() {
        let gate = QuiesceGate::new();
        let ran = AtomicUsize::new(0);
        let target = OrderedShutdown(Mutex::new(Vec::new()));
        let mut inner = None;
        let mut reentrant_flush = None;
        let outer = gate.run_once(|| {
            ran.fetch_add(1, Ordering::SeqCst);
            inner = Some(gate.run_once(|| {
                ran.fetch_add(1, Ordering::SeqCst);
            }));
            reentrant_flush = Some(flush_workers_with(&gate, || {}, Some(&target)));
        });
        assert_eq!(outer, QuiesceOutcome::Completed);
        assert_eq!(inner, Some(QuiesceOutcome::Reentered));
        assert_eq!(reentrant_flush, Some(false));
        assert_eq!(ran.load(Ordering::SeqCst), 1);
        assert!(target.0.lock().unwrap().is_empty());
    }

    #[test]
    fn quiesce_gate_releases_waiters_when_the_drain_panics() {
        let gate = QuiesceGate::new();
        let target = OrderedShutdown(Mutex::new(Vec::new()));
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (waiter_tx, waiter_rx) = mpsc::channel();

        thread::scope(|s| {
            let (gate, target) = (&gate, &target);
            let owner = s.spawn(move || {
                panic::catch_unwind(AssertUnwindSafe(|| {
                    gate.run_once(|| {
                        entered_tx.send(()).unwrap();
                        release_rx.recv().unwrap();
                        panic!("drain failed");
                    })
                }))
            });
            entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();

            s.spawn(move || {
                let waited = gate.run_once(|| panic!("a waiter must never run the drain"));
                waiter_tx.send(waited).unwrap();
            });
            assert_eq!(waiter_rx.recv_timeout(Duration::from_millis(100)), Err(RecvTimeoutError::Timeout));

            release_tx.send(()).unwrap();
            assert_eq!(waiter_rx.recv_timeout(Duration::from_secs(5)), Ok(QuiesceOutcome::Failed));
            assert!(owner.join().unwrap().is_err());

            let ran = AtomicUsize::new(0);
            let later = gate.run_once(|| {
                ran.fetch_add(1, Ordering::SeqCst);
            });
            assert_eq!(later, QuiesceOutcome::Failed);
            assert_eq!(ran.load(Ordering::SeqCst), 0);
            assert!(!flush_workers_with(gate, || {}, Some(target)));
            assert!(target.0.lock().unwrap().is_empty());
        });
    }

    #[test]
    fn exit_quiesce_keeps_the_device_and_shares_the_once_guard() {
        let flag = AtomicBool::new(false);
        let host = QuiesceGate::new();
        let target = FateShutdown(Mutex::new(Vec::new()));
        shutdown_once_with(&flag, &host, DeviceFate::KeepForProcessExit, || {}, Some(&target));
        shutdown_once_with(&flag, &host, DeviceFate::Destroy, || {}, Some(&target));
        assert_eq!(*target.0.lock().unwrap(), vec![DeviceFate::KeepForProcessExit]);

        let flag = AtomicBool::new(false);
        let host = QuiesceGate::new();
        let target = FateShutdown(Mutex::new(Vec::new()));
        shutdown_once_with(&flag, &host, DeviceFate::Destroy, || {}, Some(&target));
        shutdown_once_with(&flag, &host, DeviceFate::KeepForProcessExit, || {}, Some(&target));
        assert_eq!(*target.0.lock().unwrap(), vec![DeviceFate::Destroy]);
    }

    #[test]
    fn destructive_shutdown_refuses_to_run_after_failed_or_reentered_host_drain_while_exit_quiesce_remains_available() {
        let flag = AtomicBool::new(false);
        let gate = QuiesceGate::new();
        let target = FateShutdown(Mutex::new(Vec::new()));
        let failed = panic::catch_unwind(AssertUnwindSafe(|| gate.run_once(|| panic!("drain failed"))));
        assert!(failed.is_err());
        shutdown_once_with(&flag, &gate, DeviceFate::Destroy, || {}, Some(&target));
        assert!(target.0.lock().unwrap().is_empty());
        assert!(!flag.load(Ordering::SeqCst));
        shutdown_once_with(&flag, &gate, DeviceFate::KeepForProcessExit, || {}, Some(&target));
        assert_eq!(*target.0.lock().unwrap(), vec![DeviceFate::KeepForProcessExit]);
        assert!(flag.load(Ordering::SeqCst));

        let flag = AtomicBool::new(false);
        let gate = QuiesceGate::new();
        let target = FateShutdown(Mutex::new(Vec::new()));
        let mut reentered_flag = None;
        let mut reentered_shutdowns = None;
        let outer = gate.run_once(|| {
            shutdown_once_with(&flag, &gate, DeviceFate::Destroy, || panic!("reentry must not drain"), Some(&target));
            reentered_flag = Some(flag.load(Ordering::SeqCst));
            reentered_shutdowns = Some(target.0.lock().unwrap().len());
        });
        assert_eq!(outer, QuiesceOutcome::Completed);
        assert_eq!(reentered_flag, Some(false));
        assert_eq!(reentered_shutdowns, Some(0));
        shutdown_once_with(&flag, &gate, DeviceFate::Destroy, || {}, Some(&target));
        assert_eq!(*target.0.lock().unwrap(), vec![DeviceFate::Destroy]);
    }

    struct ParityTestBackend {
        steps: Mutex<Vec<&'static str>>,
        register_calls: AtomicUsize,
        flush_calls: AtomicUsize,
        finalize_calls: AtomicUsize,
        shutdown_calls: AtomicUsize,
        flush_ok: bool,
        finalize_result: ParityBackendFinalize,
    }

    impl ParityTestBackend {
        fn clean() -> Self {
            Self {
                steps: Mutex::new(Vec::new()),
                register_calls: AtomicUsize::new(0),
                flush_calls: AtomicUsize::new(0),
                finalize_calls: AtomicUsize::new(0),
                shutdown_calls: AtomicUsize::new(0),
                flush_ok: true,
                finalize_result: ParityBackendFinalize::default(),
            }
        }

        fn push(&self, step: &'static str) {
            self.steps.lock().unwrap().push(step);
        }
    }

    impl BackendExit for ParityTestBackend {
        fn flush_workers(&self) -> bool {
            self.flush_calls.fetch_add(1, Ordering::SeqCst);
            self.push("flush");
            self.flush_ok
        }

        fn shutdown(&self, _fate: DeviceFate) {
            self.shutdown_calls.fetch_add(1, Ordering::SeqCst);
            self.push("shutdown");
        }

        fn parity_register_counters(&self) {
            self.register_calls.fetch_add(1, Ordering::SeqCst);
            self.push("register");
        }

        fn parity_finalize_for_shutdown(&self) -> ParityBackendFinalize {
            self.finalize_calls.fetch_add(1, Ordering::SeqCst);
            self.push("finalize");
            self.finalize_result.clone()
        }
    }

    #[test]
    fn parity_flush_racing_shutdown_reports_once_after_drain() {
        let reports: Mutex<Vec<ParityReport>> = Mutex::new(Vec::new());
        let flush_only_gate = QuiesceGate::new();
        let flush_only_backend = ParityTestBackend::clean();
        assert!(flush_workers_with(&flush_only_gate, || {}, Some(&flush_only_backend)));
        assert!(reports.lock().unwrap().is_empty(), "ordinary flush must emit 0 parity reports");
        assert_eq!(flush_only_backend.flush_calls.load(Ordering::SeqCst), 1);
        assert_eq!(flush_only_backend.finalize_calls.load(Ordering::SeqCst), 0);

        let flag = AtomicBool::new(false);
        let host_quiesced = QuiesceGate::new();
        let leases = LeaseTracker::new();
        let backend = ParityTestBackend::clean();
        let witness_count = AtomicU64::new(0);
        let lease_ready = Barrier::new(2);
        let race_start = Barrier::new(3);
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (report_tx, report_rx) = mpsc::channel::<()>();

        thread::scope(|s| {
            let (flag, host_quiesced, leases, backend, witness_count, reports) =
                (&flag, &host_quiesced, &leases, &backend, &witness_count, &reports);
            let (lease_ready, race_start) = (&lease_ready, &race_start);

            s.spawn(move || {
                let lease = leases.try_acquire().expect("worker acquires isolated parity lease");
                lease_ready.wait();
                release_rx.recv().expect("worker receives lease release");
                witness_count.fetch_add(3, Ordering::Relaxed);
                drop(lease);
            });

            lease_ready.wait();

            let report_tx_a = report_tx.clone();
            s.spawn(move || {
                race_start.wait();
                shutdown_once_with_parity(
                    flag,
                    host_quiesced,
                    DeviceFate::Destroy,
                    || backend.push("quiesce"),
                    Some(backend),
                    true,
                    leases,
                    || {
                        vec![(
                            Validator::Replacement.subsystem().to_owned(),
                            "witness".to_owned(),
                            witness_count.load(Ordering::Relaxed),
                        )]
                    },
                    |report| {
                        reports.lock().unwrap().push(report.clone());
                        let _ = report_tx_a.send(());
                    },
                )
            });

            s.spawn(move || {
                race_start.wait();
                assert!(flush_workers_with(host_quiesced, || {}, Some(backend)));
            });

            s.spawn(move || {
                race_start.wait();
                shutdown_once_with_parity(
                    flag,
                    host_quiesced,
                    DeviceFate::KeepForProcessExit,
                    || backend.push("quiesce"),
                    Some(backend),
                    true,
                    leases,
                    || {
                        vec![(
                            Validator::Replacement.subsystem().to_owned(),
                            "witness".to_owned(),
                            witness_count.load(Ordering::Relaxed),
                        )]
                    },
                    |report| {
                        reports.lock().unwrap().push(report.clone());
                        let _ = report_tx.send(());
                    },
                )
            });

            while !leases.is_draining() {
                thread::yield_now();
            }
            assert!(
                report_rx.try_recv().is_err(),
                "shutdown must wait for active parity leases before emitting report"
            );
            assert_eq!(
                backend.shutdown_calls.load(Ordering::SeqCst),
                0,
                "backend teardown must wait until parity leases drain"
            );

            release_tx.send(()).expect("signal worker to drop lease");
            report_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("winning shutdown emits report after lease drops");
        });

        let emitted = reports.lock().unwrap();
        assert_eq!(emitted.len(), 1, "exactly one final report across flush and racing shutdowns");
        let report = &emitted[0];
        assert!(!report.shutdown_incomplete);
        assert_eq!(report.rows.len(), ALL_VALIDATORS.len());
        for (row, validator) in report.rows.iter().zip(ALL_VALIDATORS.iter()) {
            assert_eq!(row.validator, validator.key());
            if *validator == Validator::Replacement {
                assert_eq!(row.witness, 3);
                assert_eq!(row.fault, 0);
                assert_eq!(row.incomplete, 0);
                assert_eq!(row.status, RowStatus::Clean);
            } else {
                assert_eq!((row.witness, row.fault, row.incomplete), (0, 0, 0));
                assert_eq!(row.status, RowStatus::Unseen);
            }
        }
        assert_eq!(backend.register_calls.load(Ordering::SeqCst), 1);
        assert_eq!(backend.finalize_calls.load(Ordering::SeqCst), 1);
        assert_eq!(backend.shutdown_calls.load(Ordering::SeqCst), 1);
        let steps = backend.steps.lock().unwrap();
        let pos_register = steps.iter().position(|&s| s == "register").unwrap();
        let pos_finalize = steps.iter().position(|&s| s == "finalize").unwrap();
        let pos_shutdown = steps.iter().position(|&s| s == "shutdown").unwrap();
        assert!(pos_register < pos_finalize && pos_finalize < pos_shutdown);
    }

    #[test]
    fn parity_shutdown_reentrant_from_lease_holder_does_not_deadlock() {
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let worker = thread::spawn(move || {
            let flag = AtomicBool::new(false);
            let host_quiesced = QuiesceGate::new();
            let leases = LeaseTracker::new();
            let backend = ParityTestBackend::clean();
            let quiesce_calls = AtomicUsize::new(0);
            let reports: Mutex<Vec<ParityReport>> = Mutex::new(Vec::new());

            let lease = leases.try_acquire().expect("calling thread holds active lease");
            for fate in [DeviceFate::Destroy, DeviceFate::KeepForProcessExit] {
                let outcome = shutdown_once_with_parity(
                    &flag,
                    &host_quiesced,
                    fate,
                    || {
                        quiesce_calls.fetch_add(1, Ordering::SeqCst);
                    },
                    Some(&backend),
                    true,
                    &leases,
                    Vec::new,
                    |report| reports.lock().unwrap().push(report.clone()),
                );
                assert!(outcome.shutdown_incomplete, "reentrant shutdown must surface shutdown_incomplete");
                assert!(!outcome.report_emitted, "reentrant shutdown must not claim the final report");
                assert!(outcome.note.is_some());
                assert_eq!(quiesce_calls.load(Ordering::SeqCst), 0, "quiesce must not run under held lease");
                assert!(!flag.load(Ordering::SeqCst), "SHUT must not be claimed under held lease");
                assert_eq!(backend.shutdown_calls.load(Ordering::SeqCst), 0);
                assert!(!leases.is_draining());
                assert!(reports.lock().unwrap().is_empty());
            }

            drop(lease);
            let clean = shutdown_once_with_parity(
                &flag,
                &host_quiesced,
                DeviceFate::Destroy,
                || {
                    quiesce_calls.fetch_add(1, Ordering::SeqCst);
                },
                Some(&backend),
                true,
                &leases,
                Vec::new,
                |report| reports.lock().unwrap().push(report.clone()),
            );
            assert!(!clean.shutdown_incomplete);
            assert!(clean.report_emitted);
            assert_eq!(quiesce_calls.load(Ordering::SeqCst), 1);
            assert!(flag.load(Ordering::SeqCst));
            assert_eq!(backend.shutdown_calls.load(Ordering::SeqCst), 1);
            assert_eq!(reports.lock().unwrap().len(), 1);
            assert_eq!(reports.lock().unwrap()[0].rows.len(), ALL_VALIDATORS.len());
            done_tx.send(()).unwrap();
        });

        done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("reentrant shutdown from active lease holder deadlocked");
        worker.join().unwrap();
    }
}

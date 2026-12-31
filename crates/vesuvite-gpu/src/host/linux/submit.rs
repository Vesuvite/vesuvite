#[allow(unused_imports)]
use super::*;

use vesuvite_gpu_abi::{BackendError, HangGate, HangReason, SubmitReservation};

use crate::queues::{QueueEdges, QueueMode};
use crate::reclaim::QueueSlot;

static SUBMIT_COALESCED: AtomicU64 = AtomicU64::new(0);

pub(super) static POISONED_HELPER: vesuvite_core::FaultCounter =
    vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Fault, "gpu.list", "poisoned_helper")
        .what("Host helper list refused before submit because a recording call on it was refused");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HelperRefused {
    Close,
    Poisoned,
}

/// Whether closed helper list `cmd` has a backend-refused recording: then it is discarded and counted, and must not be submitted.
pub(super) fn refuse_poisoned_helper(backend: &dyn HostBackend, cmd: CmdListHandle, list: &'static str) -> bool {
    let Some(fault) = backend.cmd_fault(cmd) else {
        return false;
    };
    backend.discard_cmd_list(cmd);
    FAILED_SUBMITS.fetch_add(1, Ordering::Relaxed);
    let n = POISONED_HELPER.hit();
    if vesuvite_core::should_warn_pow2(n) {
        tracing::error!(
            list,
            ?fault,
            hits = n,
            "host: a helper list was poisoned and not submitted (logged at power-of-two hits)"
        );
    }
    true
}

/// Closes recorded helper list `cmd` and admits it for submit only if it closed with no refused recording; the caller frees a refused one.
pub(super) fn admit_helper(backend: &dyn HostBackend, cmd: CmdListHandle, list: &'static str) -> Result<(), HelperRefused> {
    if let Err(e) = backend.close_cmd_list(cmd) {
        tracing::warn!(list, error = %e, "host: a helper list would not close");
        return Err(HelperRefused::Close);
    }
    if refuse_poisoned_helper(backend, cmd, list) {
        return Err(HelperRefused::Poisoned);
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[inline]
fn thread_cpu_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: clock_gettime writes to the valid local timespec.
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) } == 0 {
        (ts.tv_sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec as u64)
    } else {
        0
    }
}

#[cfg(not(target_os = "linux"))]
#[inline]
fn thread_cpu_ns() -> u64 {
    0
}

const MAX_COALESCED_OPS: usize = 16;
const MAX_COALESCED_LISTS: usize = 64;

pub(super) fn async_submit_env_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VSV_ASYNC_SUBMIT")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    })
}

pub(super) struct QueuedSubmit {
    pub(super) queue: QueueKind,
    pub(super) lists: Vec<CmdListHandle>,
    pub(super) wait_timeline: Option<u64>,
    pub(super) wait_copy: Option<u64>,
    pub(super) signal_value: u64,
    pub(super) is_copy: bool,
    pub(super) can_coalesce: bool,
    pub(super) reservations: Vec<SubmitReservation>,
    pub(super) live: Vec<crate::reclaim::Live>,
}

pub(super) fn can_coalesce_submit(base: &QueuedSubmit, next: &QueuedSubmit, merged_ops: usize) -> bool {
    if merged_ops >= MAX_COALESCED_OPS || !base.can_coalesce || !next.can_coalesce {
        return false;
    }
    if base.is_copy || next.is_copy {
        return false;
    }
    if base.queue != QueueKind::Graphics || next.queue != QueueKind::Graphics {
        return false;
    }
    if let (Some(a), Some(b)) = (base.reservations.first(), next.reservations.first())
        && (a.book_id() != b.book_id() || a.line() != b.line())
    {
        return false;
    }
    if next.signal_value <= base.signal_value {
        return false;
    }
    if let Some(next_wait) = next.wait_timeline
        && next_wait > base.wait_timeline.unwrap_or(0)
    {
        return false;
    }
    if let Some(next_copy) = next.wait_copy
        && next_copy > base.wait_copy.unwrap_or(0)
    {
        return false;
    }
    if base.lists.len().saturating_add(next.lists.len()) > MAX_COALESCED_LISTS {
        return false;
    }
    !next.lists.iter().any(|h| base.lists.contains(h))
}

struct SubmitWorkerInner {
    queue: VecDeque<QueuedSubmit>,
    busy: bool,
    closed: bool,
    gfx_enqueued: u64,
    copy_enqueued: u64,
    gfx_processed: u64,
    copy_processed: u64,
    gfx_err: Option<(u64, String, bool)>,
    copy_err: Option<(u64, String, bool)>,
}

impl SubmitWorkerInner {
    fn prior_err_for(
        &self,
        is_copy: bool,
        wait_timeline: Option<u64>,
        wait_copy: Option<u64>,
    ) -> Option<&(u64, String, bool)> {
        let own = if is_copy { &self.copy_err } else { &self.gfx_err };
        if let Some(err) = own {
            return Some(err);
        }
        if let Some(w) = wait_timeline
            && let Some(err) = &self.gfx_err
            && err.0 <= w
        {
            return Some(err);
        }
        if let Some(w) = wait_copy
            && let Some(err) = &self.copy_err
            && err.0 <= w
        {
            return Some(err);
        }
        None
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SubmittedFence {
    pub(super) fence_val: u64,
    pub(super) line: u8,
    pub(super) serial: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct QueueDomainState {
    pub(super) enqueued: u64,
    pub(super) processed: u64,
    pub(super) failed_from: u64,
}

impl QueueDomainState {
    pub(super) const fn idle() -> Self {
        Self { enqueued: 0, processed: u64::MAX, failed_from: u64::MAX }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WorkerDomainState {
    pub(super) gfx: QueueDomainState,
    pub(super) copy: QueueDomainState,
}

impl WorkerDomainState {
    pub(super) const fn idle() -> Self {
        Self { gfx: QueueDomainState::idle(), copy: QueueDomainState::idle() }
    }
}

#[derive(Clone, Copy)]
pub(super) struct SubmitAccept<'a>(&'a AtomicBool);

impl SubmitAccept<'_> {
    pub(super) fn mark_accepted(&self) {
        self.0.store(true, Ordering::Release);
    }
}

struct SubmitWorkerShared {
    inner: Mutex<SubmitWorkerInner>,
    cv_work: Condvar,
    cv_done: Condvar,
    gfx_enqueued: AtomicU64,
    copy_enqueued: AtomicU64,
    gfx_processed: AtomicU64,
    copy_processed: AtomicU64,
    gfx_failed_from: AtomicU64,
    copy_failed_from: AtomicU64,
    has_err: AtomicBool,
}

struct WorkerPanicGuard<'a> {
    shared: &'a SubmitWorkerShared,
    active_job: Option<(bool, u64, u64)>,
    active_accepted: &'a AtomicBool,
    with_terminal_publish: &'a (dyn Fn(&mut dyn FnMut()) + Send + Sync),
    on_err: &'a (dyn Fn(&str) + Send + Sync),
    armed: bool,
}

impl Drop for WorkerPanicGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let msg = "submit worker panicked".to_owned();
        let active_accepted = self.active_accepted.load(Ordering::Acquire);
        let mut dropped: Vec<QueuedSubmit> = Vec::new();
        let mut max_gfx_proc = 0u64;
        let mut max_copy_proc = 0u64;
        (self.with_terminal_publish)(&mut || {
            let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.closed = true;
            let mut max_gfx = inner.gfx_processed;
            let mut max_copy = inner.copy_processed;
            if let Some((is_copy, first_signal, signal_value)) = self.active_job.take() {
                if is_copy {
                    if !active_accepted {
                        self.shared.copy_failed_from.fetch_min(first_signal, Ordering::Release);
                        inner.copy_err.get_or_insert((first_signal, msg.clone(), false));
                    }
                    max_copy = max_copy.max(signal_value);
                } else {
                    if !active_accepted {
                        self.shared.gfx_failed_from.fetch_min(first_signal, Ordering::Release);
                        inner.gfx_err.get_or_insert((first_signal, msg.clone(), false));
                    }
                    max_gfx = max_gfx.max(signal_value);
                }
            }
            dropped = inner.queue.drain(..).collect();
            for qj in &dropped {
                if qj.is_copy {
                    self.shared.copy_failed_from.fetch_min(qj.signal_value, Ordering::Release);
                    inner.copy_err.get_or_insert((qj.signal_value, msg.clone(), false));
                    max_copy = max_copy.max(qj.signal_value);
                } else {
                    self.shared.gfx_failed_from.fetch_min(qj.signal_value, Ordering::Release);
                    inner.gfx_err.get_or_insert((qj.signal_value, msg.clone(), false));
                    max_gfx = max_gfx.max(qj.signal_value);
                }
            }
            if inner.gfx_err.is_none() {
                inner.gfx_err = Some((inner.gfx_enqueued.saturating_add(1), msg.clone(), false));
            }
            if inner.copy_err.is_none() {
                inner.copy_err = Some((inner.copy_enqueued.saturating_add(1), msg.clone(), false));
            }
            self.shared.has_err.store(true, Ordering::Release);
            self.shared.cv_work.notify_all();
            self.shared.cv_done.notify_all();
            max_gfx_proc = max_gfx;
            max_copy_proc = max_copy;
        });
        drop(dropped);
        {
            let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.gfx_processed = inner.gfx_processed.max(max_gfx_proc);
            self.shared.gfx_processed.store(inner.gfx_processed, Ordering::Release);
            inner.copy_processed = inner.copy_processed.max(max_copy_proc);
            self.shared.copy_processed.store(inner.copy_processed, Ordering::Release);
            inner.busy = false;
            self.shared.cv_work.notify_all();
            self.shared.cv_done.notify_all();
        }
        (self.on_err)(&msg);
    }
}

fn clone_submit_err(err: &(u64, String, bool)) -> BackendError {
    if err.2 {
        BackendError::DeviceLost(err.1.clone())
    } else {
        BackendError::Other(err.1.clone())
    }
}

pub(super) struct SubmitWorker {
    shared: Arc<SubmitWorkerShared>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    disabled_no_reservation: AtomicBool,
}

impl SubmitWorker {
    fn new_shared() -> Arc<SubmitWorkerShared> {
        Self::new_shared_from(0, 0)
    }

    fn new_shared_from(gfx_base: u64, copy_base: u64) -> Arc<SubmitWorkerShared> {
        Arc::new(SubmitWorkerShared {
            inner: Mutex::new(SubmitWorkerInner {
                queue: VecDeque::new(),
                busy: false,
                closed: false,
                gfx_enqueued: gfx_base,
                copy_enqueued: copy_base,
                gfx_processed: gfx_base,
                copy_processed: copy_base,
                gfx_err: None,
                copy_err: None,
            }),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
            gfx_enqueued: AtomicU64::new(gfx_base),
            copy_enqueued: AtomicU64::new(copy_base),
            gfx_processed: AtomicU64::new(gfx_base),
            copy_processed: AtomicU64::new(copy_base),
            gfx_failed_from: AtomicU64::new(u64::MAX),
            copy_failed_from: AtomicU64::new(u64::MAX),
            has_err: AtomicBool::new(false),
        })
    }

    pub(super) fn disabled() -> Self {
        Self {
            shared: Self::new_shared(),
            thread: Mutex::new(None),
            disabled_no_reservation: AtomicBool::new(false),
        }
    }

    pub(super) fn disable_no_reservation(&self) {
        if !self.disabled_no_reservation.swap(true, Ordering::AcqRel) {
            tracing::info!("async submit disabled: backend has no submit reservation");
        }
    }

    pub(super) fn can_accept_async(&self) -> bool {
        !self.disabled_no_reservation.load(Ordering::Acquire) && self.is_running()
    }

    #[cfg(test)]
    pub(super) fn spawn<F>(exec: F) -> Self
    where
        F: Fn(&mut QueuedSubmit) -> BackendResult<()> + Send + Sync + 'static,
    {
        Self::spawn_with_base_and_notify(0, 0, move |job, _accept| exec(job), || {})
    }

    #[cfg(test)]
    pub(super) fn spawn_with_base_and_notify<F, N>(gfx_base: u64, copy_base: u64, exec: F, on_err: N) -> Self
    where
        F: Fn(&mut QueuedSubmit, SubmitAccept<'_>) -> BackendResult<()> + Send + Sync + 'static,
        N: Fn() + Send + Sync + 'static,
    {
        Self::spawn_with_hooks(gfx_base, copy_base, exec, |publish_inner| publish_inner(), move |_| on_err(), |_| ())
    }

    /// `on_idle` runs behind a job when no other waits, and asks what it is given whether that is still so.
    pub(super) fn spawn_with_hooks<F, P, N, I>(
        gfx_base: u64,
        copy_base: u64,
        exec: F,
        with_terminal_publish: P,
        on_err: N,
        on_idle: I,
    ) -> Self
    where
        F: Fn(&mut QueuedSubmit, SubmitAccept<'_>) -> BackendResult<()> + Send + Sync + 'static,
        P: Fn(&mut dyn FnMut()) + Send + Sync + 'static,
        N: Fn(&str) + Send + Sync + 'static,
        I: Fn(&dyn Fn() -> bool) + Send + 'static,
    {
        let shared = Self::new_shared_from(gfx_base, copy_base);
        let worker_shared = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("vsv-vk-submit".to_owned())
            .spawn(move || {
                frame_thread();
                Self::worker_loop(worker_shared, exec, with_terminal_publish, on_err, on_idle);
            })
            .ok();
        Self { shared, thread: Mutex::new(handle), disabled_no_reservation: AtomicBool::new(false) }
    }

    fn worker_loop<F, P, N, I>(shared: Arc<SubmitWorkerShared>, exec: F, with_terminal_publish: P, on_err: N, on_idle: I)
    where
        I: Fn(&dyn Fn() -> bool),
        F: Fn(&mut QueuedSubmit, SubmitAccept<'_>) -> BackendResult<()>,
        P: Fn(&mut dyn FnMut()) + Send + Sync,
        N: Fn(&str) + Send + Sync,
    {
        let active_accepted = AtomicBool::new(false);
        let mut guard = WorkerPanicGuard {
            shared: &shared,
            active_job: None,
            active_accepted: &active_accepted,
            with_terminal_publish: &with_terminal_publish,
            on_err: &on_err,
            armed: true,
        };
        let mut last_cpu_ns = thread_cpu_ns();
        loop {
            let (mut job, first_signal, merged_ops, skipped_err) = {
                let mut inner = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(mut first) = inner.queue.pop_front() {
                        inner.busy = true;
                        let first_signal = first.signal_value;
                        let skipped_err = inner
                            .prior_err_for(first.is_copy, first.wait_timeline, first.wait_copy)
                            .map(clone_submit_err);
                        let mut merged = 0usize;
                        if skipped_err.is_none() {
                            while let Some(next) = inner.queue.front() {
                                if !can_coalesce_submit(&first, next, merged + 1) {
                                    break;
                                }
                                let Some(mut next) = inner.queue.pop_front() else {
                                    break;
                                };
                                first.lists.extend_from_slice(&next.lists);
                                first.signal_value = next.signal_value;
                                first.reservations.append(&mut next.reservations);
                                first.live.append(&mut next.live);
                                merged += 1;
                            }
                        }
                        break (first, first_signal, merged, skipped_err);
                    }
                    inner.busy = false;
                    shared.cv_done.notify_all();
                    if inner.closed {
                        guard.armed = false;
                        return;
                    }
                    inner = shared.cv_work.wait(inner).unwrap_or_else(|e| e.into_inner());
                }
            };
            active_accepted.store(false, Ordering::Release);
            guard.active_job = Some((job.is_copy, first_signal, job.signal_value));
            if merged_ops > 0 {
                SUBMIT_COALESCED.fetch_add(merged_ops as u64, Ordering::Relaxed);
            }
            let res = match skipped_err {
                Some(e) => {
                    if job.is_copy {
                        shared.copy_failed_from.fetch_min(first_signal, Ordering::Release);
                    } else {
                        shared.gfx_failed_from.fetch_min(first_signal, Ordering::Release);
                    }
                    job.reservations.clear();
                    Err(e)
                }
                None => {
                    let res = exec(&mut job, SubmitAccept(&active_accepted));
                    if res.is_ok() {
                        active_accepted.store(true, Ordering::Release);
                    } else if job.is_copy {
                        shared.copy_failed_from.fetch_min(first_signal, Ordering::Release);
                    } else {
                        shared.gfx_failed_from.fetch_min(first_signal, Ordering::Release);
                    }
                    job.reservations.clear();
                    res
                }
            };
            let err_msg = res.as_ref().err().map(ToString::to_string);
            job.live.clear();
            let mut res = Some(res);
            let mut finish_inner = || {
                let mut inner = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
                let res = res.take().expect("worker result consumed once");
                if job.is_copy {
                    if let Err(e) = res {
                        let lost = matches!(e, BackendError::DeviceLost(_));
                        inner.copy_err.get_or_insert((first_signal, e.to_string(), lost));
                        shared.has_err.store(true, Ordering::Release);
                    }
                    inner.copy_processed = inner.copy_processed.max(job.signal_value);
                    shared.copy_processed.store(inner.copy_processed, Ordering::Release);
                } else {
                    if let Err(e) = res {
                        let lost = matches!(e, BackendError::DeviceLost(_));
                        inner.gfx_err.get_or_insert((first_signal, e.to_string(), lost));
                        shared.has_err.store(true, Ordering::Release);
                    }
                    inner.gfx_processed = inner.gfx_processed.max(job.signal_value);
                    shared.gfx_processed.store(inner.gfx_processed, Ordering::Release);
                }
                guard.active_job = None;
                if inner.queue.is_empty() {
                    inner.busy = false;
                }
                shared.cv_done.notify_all();
            };
            if err_msg.is_some() {
                with_terminal_publish(&mut finish_inner);
            } else {
                finish_inner();
                let idle = || {
                    let inner = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
                    inner.queue.is_empty() && !inner.closed
                };
                if idle() {
                    on_idle(&idle);
                }
            }
            let now = thread_cpu_ns();
            let dt = now.saturating_sub(last_cpu_ns);
            last_cpu_ns = now;
            if dt > 0 {
                PROF_SUBMIT_CPU_NS.fetch_add(dt, Ordering::Relaxed);
            }
            if let Some(msg) = err_msg {
                on_err(&msg);
            }
        }
    }

    pub(super) fn domain_state(&self) -> WorkerDomainState {
        let gfx_processed = self.shared.gfx_processed.load(Ordering::Acquire);
        let gfx_failed_from = self.shared.gfx_failed_from.load(Ordering::Acquire);
        let gfx_enqueued = self.shared.gfx_enqueued.load(Ordering::Acquire);
        let copy_processed = self.shared.copy_processed.load(Ordering::Acquire);
        let copy_failed_from = self.shared.copy_failed_from.load(Ordering::Acquire);
        let copy_enqueued = self.shared.copy_enqueued.load(Ordering::Acquire);
        WorkerDomainState {
            gfx: QueueDomainState {
                enqueued: gfx_enqueued,
                processed: gfx_processed,
                failed_from: gfx_failed_from,
            },
            copy: QueueDomainState {
                enqueued: copy_enqueued,
                processed: copy_processed,
                failed_from: copy_failed_from,
            },
        }
    }

    pub(super) fn is_running(&self) -> bool {
        self.thread.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    pub(super) fn enqueue_or_return(&self, job: QueuedSubmit) -> Result<(), (QueuedSubmit, BackendError)> {
        let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.closed {
            drop(inner);
            return Err((job, BackendError::Other("submit worker shut down".into())));
        }
        if let Some(err) = inner.prior_err_for(job.is_copy, job.wait_timeline, job.wait_copy) {
            let err = clone_submit_err(err);
            drop(inner);
            return Err((job, err));
        }
        if job.is_copy {
            inner.copy_enqueued = inner.copy_enqueued.max(job.signal_value);
            self.shared.copy_enqueued.store(inner.copy_enqueued, Ordering::Release);
        } else {
            inner.gfx_enqueued = inner.gfx_enqueued.max(job.signal_value);
            self.shared.gfx_enqueued.store(inner.gfx_enqueued, Ordering::Release);
        }
        inner.queue.push_back(job);
        self.shared.cv_work.notify_one();
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn enqueue(&self, job: QueuedSubmit) -> BackendResult<()> {
        self.enqueue_or_return(job).map_err(|(job, e)| {
            drop(job);
            e
        })
    }

    pub(super) fn note_sync_gfx(&self, value: u64) {
        let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.gfx_enqueued = inner.gfx_enqueued.max(value);
        self.shared.gfx_enqueued.store(inner.gfx_enqueued, Ordering::Release);
        inner.gfx_processed = inner.gfx_processed.max(value);
        self.shared.gfx_processed.store(inner.gfx_processed, Ordering::Release);
        self.shared.cv_done.notify_all();
    }

    pub(super) fn note_sync_copy(&self, value: u64) {
        let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.copy_enqueued = inner.copy_enqueued.max(value);
        self.shared.copy_enqueued.store(inner.copy_enqueued, Ordering::Release);
        inner.copy_processed = inner.copy_processed.max(value);
        self.shared.copy_processed.store(inner.copy_processed, Ordering::Release);
        self.shared.cv_done.notify_all();
    }

    pub(super) fn flush_gfx_upto(&self, target: u64) -> BackendResult<()> {
        if target == 0
            || (self.shared.gfx_processed.load(Ordering::Acquire) >= target
                && !self.shared.has_err.load(Ordering::Acquire))
        {
            return Ok(());
        }
        let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        while inner.gfx_processed < target.min(inner.gfx_enqueued)
            && !(inner.closed && !inner.busy && inner.queue.is_empty())
        {
            inner = self.shared.cv_done.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
        if let Some(ref err) = inner.gfx_err
            && err.0 <= target
        {
            return Err(clone_submit_err(err));
        }
        Ok(())
    }

    pub(super) fn flush_copy_upto(&self, target: u64) -> BackendResult<()> {
        if target == 0
            || (self.shared.copy_processed.load(Ordering::Acquire) >= target
                && !self.shared.has_err.load(Ordering::Acquire))
        {
            return Ok(());
        }
        let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        while inner.copy_processed < target.min(inner.copy_enqueued)
            && !(inner.closed && !inner.busy && inner.queue.is_empty())
        {
            inner = self.shared.cv_done.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
        if let Some(ref err) = inner.copy_err
            && err.0 <= target
        {
            return Err(clone_submit_err(err));
        }
        Ok(())
    }

    pub(super) fn flush_all(&self) {
        let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        while !inner.queue.is_empty() || inner.busy {
            inner = self.shared.cv_done.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub(super) fn flush_all_checked(
        &self,
        is_copy: bool,
        wait_timeline: Option<u64>,
        wait_copy: Option<u64>,
    ) -> BackendResult<()> {
        let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        while !inner.queue.is_empty() || inner.busy {
            #[cfg(test)]
            test_gate::signal(test_gate::SignalSite::FlushWait);
            inner = self.shared.cv_done.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
        if let Some(err) = inner.prior_err_for(is_copy, wait_timeline, wait_copy) {
            return Err(clone_submit_err(err));
        }
        Ok(())
    }

    pub(super) fn shutdown(&self) {
        let dropped: Vec<QueuedSubmit> = {
            let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.closed = true;
            let dropped: Vec<QueuedSubmit> = inner.queue.drain(..).collect();
            self.shared.cv_work.notify_all();
            self.shared.cv_done.notify_all();
            dropped
        };
        drop(dropped);
        {
            let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            while inner.busy {
                inner = self.shared.cv_done.wait(inner).unwrap_or_else(|e| e.into_inner());
            }
        }
        if let Some(handle) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

impl Drop for SubmitWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// The host timeline a slot's batches run on: one graphics timeline for the graphics and compute slots ([`QueueMode::Merged`]), and the copy queue's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Timeline {
    Graphics,
    Copy,
}

pub(super) const fn timeline_of(slot: QueueSlot) -> Timeline {
    match slot {
        QueueSlot::Gfx | QueueSlot::Compute => Timeline::Graphics,
        QueueSlot::Copy => Timeline::Copy,
    }
}

/// The graphics timeline value a submission behind `edges` waits for. A copy edge needs no wait of its own: every graphics batch waits for the copy batches sent before it (`wait_copy`), and is chained behind the one before it.
pub(super) fn graphics_after(edges: QueueEdges, mode: QueueMode) -> u64 {
    debug_assert_eq!(mode, QueueMode::Merged, "the Linux host runs compute on its graphics timeline");
    QueueSlot::ALL
        .into_iter()
        .filter(|&slot| timeline_of(mode.route(slot_kind(slot))) == Timeline::Graphics)
        .map(|slot| edges.get(slot))
        .max()
        .unwrap_or(0)
}

const fn slot_kind(slot: QueueSlot) -> QueueKind {
    match slot {
        QueueSlot::Gfx => QueueKind::Graphics,
        QueueSlot::Compute => QueueKind::Compute,
        QueueSlot::Copy => QueueKind::Copy,
    }
}

/// A list that generates, which the driver took.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameGenSent {
    /// The value of the host's graphics timeline behind it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fence_val: u64,
    /// False when the host ended for good before it could note the list: what the list uses is the card's all the same.
    pub(crate) host_goes_on: bool,
}

pub(super) fn hang_reason_for(e: &BackendError) -> HangReason {
    match e {
        BackendError::DeviceLost(_) => HangReason::DeviceLost,
        _ => HangReason::Error,
    }
}

impl Host {
    /// The graphics timeline value a submission behind `edges` waits for ([`graphics_after`]).
    pub(super) fn timeline_after(&self, edges: QueueEdges) -> u64 {
        debug_assert!(
            edges.get(QueueSlot::Copy) <= self.copy_fence_value.load(Ordering::Acquire),
            "a copy edge past the copy batches sent"
        );
        graphics_after(edges, crate::queues::mode())
    }

    fn dump_backend_unless_lost(&self, reason: HangReason) {
        if reason != HangReason::DeviceLost {
            self.backend.dump_gpu_hang_diagnostics_for(reason);
        }
    }

    fn summarize_submit_err<T>(&self, res: BackendResult<T>) -> BackendResult<T> {
        if let Err(e) = &res {
            self.dump_in_flight_summary(hang_reason_for(e));
        }
        res
    }

    fn async_submit_enabled(&self) -> bool {
        !self.is_shutting_down()
            && async_submit_env_on()
            && !sync_submit_on()
            && !capture_world_on()
            && !crate::capture::is_dumping_now()
            && !crate::capture::dump_frame_active()
            && !self.hang_latch.lost_latched()
            && !self.terminal_failed_hint.load(Ordering::Acquire)
    }

    fn get_or_start_submit_worker(&self) -> &SubmitWorker {
        self.submit_worker.get_or_init(|| {
            let backend = self.backend;
            let fence = self.fence;
            let copy_fence = self.copy_fence;
            let in_flight = Arc::clone(&self.in_flight);
            let notify = Arc::clone(&self.in_flight_notify);
            let journal_gate = Arc::clone(&self.journal_gate);
            let terminal_failed_hint = Arc::clone(&self.terminal_failed_hint);
            let hang_latch = Arc::clone(&self.hang_latch);
            let [failed_pool, idle_pool] = [0, 1].map(|_| Arc::clone(&self.helper_pool));
            #[cfg(test)]
            let test_failure_hook = Arc::clone(&self.test_failure_hook);
            #[cfg(test)]
            let test_skip_terminal_latch = Arc::clone(&self.test_skip_terminal_latch);
            let gfx_base = self.fence_value.load(Ordering::Acquire);
            let copy_base = self.copy_fence_value.load(Ordering::Acquire);
            SubmitWorker::spawn_with_hooks(
                gfx_base,
                copy_base,
                move |job, accept| {
                    let taken = crate::cardzones::late::taken();
                    let mut wait_buf = [(fence, 0u64); 2];
                    let mut wait_len = 0usize;
                    if let Some(value) = job.wait_timeline {
                        wait_buf[wait_len] = (fence, value);
                        wait_len += 1;
                    }
                    if let Some(value) = job.wait_copy {
                        wait_buf[wait_len] = (copy_fence, value);
                        wait_len += 1;
                    }
                    let signal_fence = if job.is_copy { copy_fence } else { fence };
                    let reservations = std::mem::take(&mut job.reservations);
                    let joined = reservations.len() as u64;
                    let st = Instant::now();
                    let res = backend.queue_submit_reserved_with_accept(
                        reservations,
                        &job.lists,
                        &wait_buf[..wait_len],
                        &[(signal_fence, job.signal_value)],
                        &mut || accept.mark_accepted(),
                    );
                    PROF_EXEC_SUBMIT_NS.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    if res.is_ok() && !job.is_copy {
                        crate::cardzones::late::given_to_driver(taken, job.signal_value, joined);
                    }
                    if let Err(e) = &res
                        && let Some(h) = host_if_initialized()
                    {
                        h.dump_in_flight_summary(hang_reason_for(e));
                    }
                    res
                },
                move |publish_inner: &mut dyn FnMut()| {
                    let mut gate = journal_gate.lock().unwrap_or_else(|e| e.into_inner());
                    gate.mark_terminal_failed(&terminal_failed_hint);
                    publish_inner();
                },
                move |msg| {
                    helper_lists::end_ahead(&failed_pool, backend);
                    {
                        let _q = in_flight.lock().unwrap_or_else(|e| e.into_inner());
                        notify.notify_all();
                    }
                    #[cfg(test)]
                    if test_skip_terminal_latch.load(Ordering::Acquire) {
                        return;
                    }
                    let _ = hang_latch.gate(HangReason::DeviceLost);
                    #[cfg(not(test))]
                    fail(format_args!("async submit worker failed: {msg}"));
                    #[cfg(test)]
                    {
                        let hook = test_failure_hook.lock().unwrap_or_else(|e| e.into_inner()).clone();
                        if let Some(cb) = hook {
                            cb(msg);
                        } else if let Some(f) = FAILURE_HOOK.get() {
                            f(msg);
                        } else {
                            tracing::error!(error = %msg, "host: async submit worker terminal failure");
                        }
                    }
                },
                move |idle| helper_lists::open_ahead(&idle_pool, backend, idle),
            )
        })
    }

    pub(super) fn submit_worker_domain_state(&self) -> WorkerDomainState {
        match self.submit_worker.get() {
            Some(worker) => worker.domain_state(),
            None => WorkerDomainState::idle(),
        }
    }

    #[allow(dead_code)]
    pub(super) fn failed_gfx_from(&self) -> u64 {
        self.submit_worker_domain_state().gfx.failed_from
    }

    fn try_reserve_async(
        &self,
        queue: QueueKind,
    ) -> BackendResult<Option<(&SubmitWorker, SubmitReservation)>> {
        if let Some(worker) = self.submit_worker.get()
            && !worker.can_accept_async()
        {
            return Ok(None);
        }
        match self.backend.reserve_submit(queue) {
            Ok(reservation) => {
                let worker = self.get_or_start_submit_worker();
                if worker.can_accept_async() {
                    Ok(Some((worker, reservation)))
                } else {
                    drop(reservation);
                    Ok(None)
                }
            }
            Err(BackendError::Unsupported(_)) => {
                let worker = self.submit_worker.get_or_init(SubmitWorker::disabled);
                worker.disable_no_reservation();
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    pub(super) fn flush_submit_worker(&self) {
        if let Some(worker) = self.submit_worker.get() {
            worker.flush_all();
        }
    }

    fn flush_submit_worker_checked(
        &self,
        is_copy: bool,
        wait_timeline: Option<u64>,
        wait_copy: Option<u64>,
    ) -> BackendResult<()> {
        match self.submit_worker.get() {
            Some(worker) => worker.flush_all_checked(is_copy, wait_timeline, wait_copy),
            None => Ok(()),
        }
    }

    fn note_sync_gfx(&self, value: u64) {
        if let Some(worker) = self.submit_worker.get() {
            worker.note_sync_gfx(value);
        }
    }

    fn note_sync_copy(&self, value: u64) {
        if let Some(worker) = self.submit_worker.get() {
            worker.note_sync_copy(value);
        }
    }

    pub(super) fn flush_submit_gfx_upto(&self, value: u64) -> BackendResult<()> {
        match self.submit_worker.get() {
            Some(worker) => worker.flush_gfx_upto(value),
            None => Ok(()),
        }
    }

    pub(super) fn flush_submit_copy_upto(&self, value: u64) -> BackendResult<()> {
        match self.submit_worker.get() {
            Some(worker) => worker.flush_copy_upto(value),
            None => Ok(()),
        }
    }

    pub(super) fn wait_fence_lists(&self, value: u64, lists: &[&HostList]) -> bool {
        if self.is_shutting_down() {
            return false;
        }
        if let Err(e) = self.flush_submit_gfx_upto(value) {
            if self.is_shutting_down() {
                return false;
            }
            let reason = hang_reason_for(&e);
            let gate = self.hang_latch.gate(reason);
            if gate == HangGate::Dump {
                tracing::error!(fence = value, error = %e, "host: async submit failed before wait_fence");
            }
            self.dump_backend_unless_lost(reason);
            self.emit_in_flight_summary(reason, gate);
            return false;
        }
        let mut ok = true;
        if !self.is_shutting_down() && self.completed_fence_value() < value {
            let mut warned = false;
            loop {
                if self.is_shutting_down() {
                    return false;
                }
                match self.backend.fence_wait_cpu(self.fence, value, 10_000_000_000) {
                    Ok(true) => break,
                    Ok(false) => {
                        if !warned {
                            warned = true;
                            let reason = HangReason::Stall { fence: self.fence, value };
                            let gate = self.hang_latch.gate(reason);
                            if gate == HangGate::Dump {
                                tracing::error!(fence = value, completed = self.completed_fence_value(), lists = lists.len(), "host: wait_fence stalled >10s");
                                for (i, l) in lists.iter().enumerate() {
                                    let pipes = l.pipeline_names();
                                    tracing::error!(list_index = i, count = pipes.len(), ?pipes, "host: stalled list pipelines");
                                }
                            }
                            self.backend.dump_gpu_hang_diagnostics_for(reason);
                            self.emit_in_flight_summary(reason, gate);
                        }
                    }
                    Err(e) => {
                        let reason = hang_reason_for(&e);
                        let gate = self.hang_latch.gate(reason);
                        if gate == HangGate::Dump {
                            tracing::error!(fence = value, error = %e, "host: fence_wait_cpu error");
                        }
                        self.dump_backend_unless_lost(reason);
                        self.emit_in_flight_summary(reason, gate);
                        ok = false;
                        break;
                    }
                }
            }
        }
        ok
    }

    pub(super) fn submit_graphics_raw(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        wait_copy: bool,
        track_gfx_work: bool,
    ) -> BackendResult<u64> {
        self.submit_graphics_tagged(queue, lists, wait_copy, track_gfx_work, SubmitSource::Other)
    }

    pub(super) fn submit_graphics_tagged(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        wait_copy: bool,
        track_gfx_work: bool,
        source: SubmitSource,
    ) -> BackendResult<u64> {
        self.submit_graphics_after(queue, lists, wait_copy, track_gfx_work, source, 0)
    }

    pub(super) fn submit_graphics_after(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        wait_copy: bool,
        track_gfx_work: bool,
        source: SubmitSource,
        after: u64,
    ) -> BackendResult<u64> {
        self.submit_graphics_after_tracked(queue, lists, wait_copy, track_gfx_work, source, after)
            .map(|s| s.fence_val)
    }

    fn enqueue_with_terminal_gate(&self, worker: &SubmitWorker, job: QueuedSubmit) -> BackendResult<()> {
        let res = {
            let gate = self.journal_gate.lock().unwrap_or_else(|e| e.into_inner());
            if gate.terminal_failed {
                Err((job, BackendError::Other("host terminal failure".into())))
            } else {
                worker.enqueue_or_return(job)
            }
        };
        match res {
            Ok(()) => Ok(()),
            Err((job, e)) => {
                drop(job);
                Err(e)
            }
        }
    }

    pub(super) fn submit_graphics_after_tracked(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        wait_copy: bool,
        track_gfx_work: bool,
        source: SubmitSource,
        after: u64,
    ) -> BackendResult<SubmittedFence> {
        let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_shutting_down() {
            return Err(BackendError::Other("host shutting down".into()));
        }
        if self.is_terminal_failed_locked() {
            return Err(BackendError::Other("host terminal failure".into()));
        }
        let cur = self.fence_value.load(Ordering::Acquire);
        let mut last_q = self.last_queue.lock().unwrap_or_else(|e| e.into_inner());
        let plan = plan_gfx_submit(GfxSubmitInput {
            queue,
            cur,
            after,
            pending_copy: self.copy_fence_value.load(Ordering::Acquire),
            waited_copy: self.gfx_waited_copy.load(Ordering::Acquire),
            wait_copy,
            track_gfx_work,
        });
        if plan.after_clamped {
            tracing::error!(after, cur, "submit_graphics_after: after exceeded submitted timeline value; clamped to cur");
        }
        let use_async = self.async_submit_enabled()
            && !lists.is_empty()
            && matches!(source, SubmitSource::Main | SubmitSource::Staged);
        if use_async
            && let Some((worker, reservation)) = self.summarize_submit_err(self.try_reserve_async(queue))?
        {
            let line = reservation.line();
            let serial = reservation.serial();
            let mut live = crate::reclaim::Live::default();
            live.begin();
            let job = QueuedSubmit {
                queue,
                lists: lists.to_vec(),
                wait_timeline: plan.wait_timeline,
                wait_copy: plan.wait_copy_value,
                signal_value: plan.next,
                is_copy: false,
                can_coalesce: queue == QueueKind::Graphics,
                reservations: vec![reservation],
                live: vec![live],
            };
            #[cfg(test)]
            test_gate::pause(test_gate::Site::BeforeAsyncEnqueue);
            self.summarize_submit_err(self.enqueue_with_terminal_gate(worker, job))?;
            self.fence_value.store(plan.next, Ordering::Release);
            if let Some(value) = plan.new_gfx_submitted {
                self.gfx_submitted_value.store(value, Ordering::Release);
            }
            if let Some(value) = plan.new_waited_copy {
                self.gfx_waited_copy.store(value, Ordering::Release);
            }
            *last_q = (Some(queue), false);
            SUBMIT_TALLY.note(source);
            return Ok(SubmittedFence { fence_val: plan.next, line, serial });
        }
        self.summarize_submit_err(self.flush_submit_worker_checked(false, plan.wait_timeline, plan.wait_copy_value))?;
        if self.is_terminal_failed_locked() {
            return Err(BackendError::Other("host terminal failure".into()));
        }
        let mut wait_buf = [(self.fence, 0u64); 2];
        let mut wait_len = 0usize;
        if let Some(value) = plan.wait_timeline {
            wait_buf[wait_len] = (self.fence, value);
            wait_len += 1;
        }
        if let Some(value) = plan.wait_copy_value {
            wait_buf[wait_len] = (self.copy_fence, value);
            wait_len += 1;
        }
        let st = Instant::now();
        let submit_res = self.backend.queue_submit(queue, lists, &wait_buf[..wait_len], &[(self.fence, plan.next)]);
        PROF_EXEC_SUBMIT_NS.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.summarize_submit_err(submit_res)?;
        let line = queue as usize as u8;
        let serial = self.backend.submitted_values()[queue as usize];
        self.note_sync_gfx(plan.next);
        self.fence_value.store(plan.next, Ordering::Release);
        if let Some(value) = plan.new_gfx_submitted {
            self.gfx_submitted_value.store(value, Ordering::Release);
        }
        if let Some(value) = plan.new_waited_copy {
            self.gfx_waited_copy.store(value, Ordering::Release);
        }
        *last_q = (Some(queue), false);
        SUBMIT_TALLY.note(source);
        Ok(SubmittedFence { fence_val: plan.next, line, serial })
    }

    /// `Ok`: the driver has the list, whatever became of the host behind it. An error: it never took it, or, with the device lost, may have.
    pub(crate) fn submit_frame_generation(
        &self,
        list: CmdListHandle,
        extra: (FenceHandle, u64),
        bracket_and_record: impl FnOnce(&mut crate::resource::LayoutTxn) -> bool,
    ) -> BackendResult<FrameGenSent> {
        let _exec_guard = self.lock_execute();
        if self.is_terminal_failed_locked() {
            return Err(BackendError::Other("host terminal failure".into()));
        }
        let mut txn = crate::resource::LayoutTxn::new(crate::resource::LayoutTxn::next_id());
        if !bracket_and_record(&mut txn) {
            txn.finish();
            return Err(BackendError::Other("frame generation record failed".into()));
        }
        let _submit_guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_shutting_down() || self.is_terminal_failed_locked() {
            txn.finish();
            return Err(BackendError::Other("host shutting down or terminal failure".into()));
        }
        let cur = self.fence_value.load(Ordering::Acquire);
        let pending_copy = self.copy_fence_value.load(Ordering::Acquire);
        let waited_copy = self.gfx_waited_copy.load(Ordering::Acquire);
        let plan = plan_gfx_submit(GfxSubmitInput {
            queue: QueueKind::Graphics,
            cur,
            after: 0,
            pending_copy,
            waited_copy,
            wait_copy: true,
            track_gfx_work: true,
        });
        if let Err(e) = self.summarize_submit_err(self.flush_submit_worker_checked(
            true,
            plan.wait_timeline.or((cur > 0).then_some(cur)),
            plan.wait_copy_value.or((pending_copy > 0).then_some(pending_copy)),
        )) {
            txn.finish();
            return Err(e);
        }
        if self.is_terminal_failed_locked() {
            txn.finish();
            return Err(BackendError::Other("host terminal failure".into()));
        }
        let mut wait_buf = [(self.fence, 0u64); 2];
        let mut wait_len = 0usize;
        if let Some(value) = plan.wait_timeline {
            wait_buf[wait_len] = (self.fence, value);
            wait_len += 1;
        }
        if let Some(value) = plan.wait_copy_value {
            wait_buf[wait_len] = (self.copy_fence, value);
            wait_len += 1;
        }
        let st = Instant::now();
        let submit_res = self.backend.queue_submit(
            QueueKind::Graphics,
            &[list],
            &wait_buf[..wait_len],
            &[(self.fence, plan.next), extra],
        );
        PROF_EXEC_SUBMIT_NS.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if let Err(e) = self.summarize_submit_err(submit_res) {
            txn.finish();
            return Err(e);
        }
        let host_goes_on = self.accept_layout_through(&mut txn, 0);
        txn.finish();
        #[cfg(test)]
        test_gate::pause(test_gate::Site::FgAfterAcceptBeforeFencePublish);
        self.note_sync_gfx(plan.next);
        self.fence_value.store(plan.next, Ordering::Release);
        if let Some(value) = plan.new_gfx_submitted {
            self.gfx_submitted_value.store(value, Ordering::Release);
        }
        if let Some(value) = plan.new_waited_copy {
            self.gfx_waited_copy.store(value, Ordering::Release);
        }
        *self.last_queue.lock().unwrap_or_else(|e| e.into_inner()) = (Some(QueueKind::Graphics), false);
        SUBMIT_TALLY.note(SubmitSource::Other);
        Ok(FrameGenSent { fence_val: plan.next, host_goes_on })
    }

    pub(crate) fn submit(&self, queue: QueueKind, lists: &[CmdListHandle]) -> BackendResult<u64> {
        self.submit_as(queue, lists, SubmitSource::Other)
    }

    pub(super) fn submit_as(&self, queue: QueueKind, lists: &[CmdListHandle], source: SubmitSource) -> BackendResult<u64> {
        self.submit_graphics_tagged(queue, lists, true, true, source)
    }

    /// An ExecuteCommandLists batch: behind every graphics submission before it (gfx->gfx, kept for good) and `after`, and behind copy batches sent before it ([`plan_gfx_submit`]).
    pub(super) fn submit_as_after(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        source: SubmitSource,
        after: u64,
    ) -> BackendResult<SubmittedFence> {
        self.submit_graphics_after_tracked(queue, lists, true, true, source, after)
    }

    pub(super) fn wait_copy_fence(&self, value: u64) {
        if value == 0 || self.is_shutting_down() {
            return;
        }
        if let Err(e) = self.flush_submit_copy_upto(value) {
            if self.is_shutting_down() {
                return;
            }
            let reason = hang_reason_for(&e);
            let gate = self.hang_latch.gate(reason);
            if gate == HangGate::Dump {
                tracing::error!(copy_fence = value, error = %e, "host: async copy submit failed before wait");
            }
            self.dump_backend_unless_lost(reason);
            self.emit_in_flight_summary(reason, gate);
            return;
        }
        if self.backend.fence_completed_value(self.copy_fence) >= value {
            return;
        }
        let reason = match self.backend.fence_wait_cpu(self.copy_fence, value, 5_000_000_000) {
            Ok(true) => return,
            Ok(false) => HangReason::Stall { fence: self.copy_fence, value },
            Err(e) => {
                let reason = hang_reason_for(&e);
                let gate = self.hang_latch.gate(reason);
                if gate == HangGate::Dump {
                    tracing::error!(copy_fence = value, error = %e, "host: copy fence_wait_cpu error");
                }
                self.dump_backend_unless_lost(reason);
                self.emit_in_flight_summary(reason, gate);
                return;
            }
        };
        let gate = self.hang_latch.gate(reason);
        if gate == HangGate::Dump {
            tracing::error!(copy_fence = value, completed = self.backend.fence_completed_value(self.copy_fence), "host: copy fence wait stalled >5s");
        }
        self.backend.dump_gpu_hang_diagnostics_for(reason);
        self.emit_in_flight_summary(reason, gate);
    }

    #[inline]
    pub(super) fn has_unwaited_copy(&self) -> bool {
        self.copy_fence_value.load(Ordering::Acquire) > self.gfx_waited_copy.load(Ordering::Acquire)
    }

    pub(super) fn take_copy_submit(&self, fence_val: u64) -> SubmittedFence {
        let mut last = self.last_copy_submit.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(sub) = last.as_ref()
            && sub.fence_val == fence_val
        {
            return last.take().unwrap_or_default();
        }
        SubmittedFence { fence_val, line: 0, serial: 0 }
    }

    pub(super) fn submit_copy(
        &self,
        cmd: CmdListHandle,
        phase_count: usize,
        had_leading_waw: bool,
    ) -> BackendResult<Option<u64>> {
        let submitted = self.submit_copy_tracked(cmd, phase_count, had_leading_waw)?;
        if let Some(s) = submitted {
            *self.last_copy_submit.lock().unwrap_or_else(|e| e.into_inner()) = Some(s);
            Ok(Some(s.fence_val))
        } else {
            Ok(None)
        }
    }

    pub(super) fn submit_copy_tracked(
        &self,
        cmd: CmdListHandle,
        phase_count: usize,
        had_leading_waw: bool,
    ) -> BackendResult<Option<SubmittedFence>> {
        if refuse_poisoned_helper(self.backend, cmd, "copy") {
            return Err(BackendError::Other("poisoned copy list".into()));
        }
        let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_shutting_down() {
            return Err(BackendError::Other("host shutting down".into()));
        }
        if self.is_terminal_failed_locked() {
            return Err(BackendError::Other("host terminal failure".into()));
        }
        let sparse_sent = self.sparse_fence_value.load(Ordering::Acquire);
        let sparse_waited = self.sparse_waited_by_copy.load(Ordering::Acquire);
        let prior_gfx_value = self.gfx_submitted_value.load(Ordering::Acquire);
        let pending_copy = self.copy_fence_value.load(Ordering::Acquire);
        let waited_copy = self.gfx_waited_copy.load(Ordering::Acquire);
        let has_unwaited_copy = pending_copy > waited_copy;
        let plan = plan_copy_sync(CopySyncInput {
            phase_count,
            sparse_sent,
            sparse_waited,
            prior_gfx_value,
            has_unwaited_copy,
        });
        if !plan.submit_copy {
            return Ok(None);
        }
        let next_copy = pending_copy + 1;
        let wait_timeline = plan.combined_gfx_wait();
        let wait_copy = (plan.leading_waw_barrier && !had_leading_waw).then_some(pending_copy);
        if self.async_submit_enabled()
            && let Some((worker, reservation)) = self.summarize_submit_err(self.try_reserve_async(QueueKind::Copy))?
        {
            let line = reservation.line();
            let serial = reservation.serial();
            let mut live = crate::reclaim::Live::default();
            live.begin();
            let job = QueuedSubmit {
                queue: QueueKind::Copy,
                lists: vec![cmd],
                wait_timeline,
                wait_copy,
                signal_value: next_copy,
                is_copy: true,
                can_coalesce: false,
                reservations: vec![reservation],
                live: vec![live],
            };
            self.summarize_submit_err(self.enqueue_with_terminal_gate(worker, job))?;
            SUBMIT_TALLY.note(SubmitSource::Copy);
            if plan.gfx_wait_copy {
                self.copy_fence_value.store(next_copy, Ordering::Release);
            }
            if let Some(sv) = plan.wait_sparse {
                self.sparse_waited_by_copy.fetch_max(sv, Ordering::Release);
            }
            return Ok(Some(SubmittedFence { fence_val: next_copy, line, serial }));
        }
        self.summarize_submit_err(self.flush_submit_worker_checked(true, wait_timeline, wait_copy))?;
        if self.is_terminal_failed_locked() {
            return Err(BackendError::Other("host terminal failure".into()));
        }
        let mut wait_buf = [(self.fence, 0u64); 2];
        let mut wait_len = 0usize;
        if let Some(gfx_wait) = wait_timeline {
            wait_buf[wait_len] = (self.fence, gfx_wait);
            wait_len += 1;
        }
        if let Some(copy_wait) = wait_copy {
            wait_buf[wait_len] = (self.copy_fence, copy_wait);
            wait_len += 1;
        }
        let st = Instant::now();
        let submit_res = self.backend.queue_submit(
            QueueKind::Copy,
            &[cmd],
            &wait_buf[..wait_len],
            &[(self.copy_fence, next_copy)],
        );
        PROF_EXEC_SUBMIT_NS.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.summarize_submit_err(submit_res)?;
        let line = QueueKind::Copy as usize as u8;
        let serial = self.backend.submitted_values()[QueueKind::Copy as usize];
        self.note_sync_copy(next_copy);
        SUBMIT_TALLY.note(SubmitSource::Copy);
        if plan.gfx_wait_copy {
            self.copy_fence_value.store(next_copy, Ordering::Release);
        }
        if let Some(sv) = plan.wait_sparse {
            self.sparse_waited_by_copy.fetch_max(sv, Ordering::Release);
        }
        Ok(Some(SubmittedFence { fence_val: next_copy, line, serial }))
    }

    pub(crate) fn bind_sparse(&self, queue: QueueKind, ops: &[vesuvite_gpu_abi::SparseBindOp]) -> BackendResult<u64> {
        let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_shutting_down() {
            return Err(BackendError::Other("host shutting down".into()));
        }
        if self.is_terminal_failed_locked() {
            return Err(BackendError::Other("host terminal failure".into()));
        }
        let mut cur = self.fence_value.load(Ordering::Acquire);
        let mut last_q = self.last_queue.lock().unwrap_or_else(|e| e.into_inner());
        let pending_copy = self.copy_fence_value.load(Ordering::Acquire);
        let waited_copy = self.gfx_waited_copy.load(Ordering::Acquire);
        let need_bridge = sparse_needs_copy_bridge(pending_copy, waited_copy);
        self.summarize_submit_err(self.flush_submit_worker_checked(
            false,
            (cur > 0).then_some(cur),
            need_bridge.then_some(pending_copy),
        ))?;
        if self.is_terminal_failed_locked() {
            return Err(BackendError::Other("host terminal failure".into()));
        }
        if need_bridge {
            let bridge_v = cur + 1;
            let mut wait_buf = [(self.fence, 0u64); 2];
            let mut wait_len = 0usize;
            if cur > 0 {
                wait_buf[wait_len] = (self.fence, cur);
                wait_len += 1;
            }
            wait_buf[wait_len] = (self.copy_fence, pending_copy);
            wait_len += 1;
            let bridge_res =
                self.backend.queue_submit(QueueKind::Graphics, &[], &wait_buf[..wait_len], &[(self.fence, bridge_v)]);
            self.summarize_submit_err(bridge_res)?;
            self.note_sync_gfx(bridge_v);
            SUBMIT_TALLY.note(SubmitSource::Bridge);
            self.fence_value.store(bridge_v, Ordering::Release);
            self.gfx_submitted_value.store(bridge_v, Ordering::Release);
            self.gfx_waited_copy.store(pending_copy, Ordering::Release);
            *last_q = (Some(QueueKind::Graphics), false);
            cur = bridge_v;
        }
        let next = cur + 1;
        let wait = (cur > 0).then_some((self.fence, cur));
        self.summarize_submit_err(self.backend.queue_bind_sparse(queue, ops, wait, Some((self.fence, next))))?;
        self.note_sync_gfx(next);
        SUBMIT_TALLY.note(SubmitSource::Sparse);
        self.fence_value.store(next, Ordering::Release);
        self.sparse_fence_value.store(next, Ordering::Release);
        *last_q = (Some(queue), true);
        Ok(next)
    }

    /// Closes a recorded graphics helper list and stages it ahead of the next submission; a refused one is never staged and `held` comes back.
    pub(super) fn submit_cmd_async<H: Send + 'static>(&self, cmd: CmdListHandle, held: H, list: &'static str) -> Result<(), H> {
        self.stage_helper_into(&STAGED_GFX, cmd, held, list)
    }

    fn stage_helper_into<H: Send + 'static>(
        &self,
        staged: &StagedGfx,
        cmd: CmdListHandle,
        held: H,
        list: &'static str,
    ) -> Result<(), H> {
        match admit_helper(self.backend, cmd, list) {
            Ok(()) => {
                staged.push_held(cmd, vec![Box::new(held)]);
                Ok(())
            }
            Err(HelperRefused::Close) => {
                self.backend.destroy_cmd_list(cmd);
                Err(held)
            }
            Err(HelperRefused::Poisoned) => {
                self.release_helper_list(QueueKind::Graphics, cmd);
                Err(held)
            }
        }
    }

    pub(super) fn retire_cmds_tracked(&self, submitted: SubmittedFence, cmds: &[CmdListHandle]) {
        if cmds.is_empty() {
            return;
        }
        let pushed = {
            let mut retired = self.retired_cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
            if retired.closed {
                false
            } else {
                retired
                    .entries
                    .extend(cmds.iter().map(|&cmd| RetiredCmdEntry { submitted, cmd, held: Vec::new() }));
                self.retired_pending.fetch_add(cmds.len(), Ordering::AcqRel);
                true
            }
        };
        if pushed {
            self.notify_reaper();
        }
    }

    pub(super) fn retire_cmds_at(&self, v: u64, cmds: &[CmdListHandle]) {
        self.retire_cmds_tracked(SubmittedFence { fence_val: v, line: 0, serial: 0 }, cmds);
    }

    pub(super) fn retire_staged_tracked(&self, submitted: SubmittedFence, staged: StagedBatch) {
        if staged.cmds.is_empty() {
            drop(staged.live);
            return;
        }
        let late = {
            let mut retired = self.retired_cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
            if retired.closed {
                Some(staged)
            } else {
                let added = staged.cmds.len();
                push_retired_staged_tracked(&mut retired.entries, submitted, staged);
                self.retired_pending.fetch_add(added, Ordering::AcqRel);
                None
            }
        };
        if let Some(staged) = late {
            drop(staged);
        } else {
            self.notify_reaper();
        }
    }

    pub(super) fn retire_copy_cmd_tracked(
        &self,
        submitted: SubmittedFence,
        cmd: CmdListHandle,
        held: Vec<OwnedBuffer>,
    ) {
        let late = {
            let mut retired = self.retired_copy_cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
            if retired.closed {
                Some(held)
            } else {
                retired.entries.push_back(RetiredCmdEntry { submitted, cmd, held });
                self.retired_pending.fetch_add(1, Ordering::AcqRel);
                None
            }
        };
        if let Some(held) = late {
            drop(held);
        } else {
            self.notify_reaper();
        }
    }

    pub(super) fn destroy_staged(&self, mut staged: StagedBatch) {
        let mut no_signals = Vec::new();
        let mut gpu_writes = staged.access.take_raw_gpu_writes();
        drain_failed_signals_and_gpu_writes(
            &mut no_signals,
            &mut gpu_writes,
            |_, _| {},
            |sh, addr, len| sh.copy_back_done(&[(addr, addr.saturating_add(len))]),
        );
        for item in staged.cmds {
            self.backend.destroy_cmd_list(item.cmd);
            drop(item.held);
        }
        drop(staged.live);
    }

    pub(super) fn submit_closed_async(&self, mut staged: StagedBatch) -> BackendResult<u64> {
        if staged.cmds.is_empty() {
            let mut no_signals = Vec::new();
            let mut gpu_writes = staged.access.take_raw_gpu_writes();
            drain_failed_signals_and_gpu_writes(
                &mut no_signals,
                &mut gpu_writes,
                |_, _| {},
                |sh, addr, len| sh.copy_back_done(&[(addr, addr.saturating_add(len))]),
            );
            drop(staged.live);
            return Ok(0);
        }
        let handles = staged.handles();
        match self.submit_graphics_after_tracked(QueueKind::Graphics, &handles, false, false, SubmitSource::Staged, 0) {
            Ok(s) => {
                self.push_staged_retiring(s, staged);
                Ok(s.fence_val)
            }
            Err(e) => {
                self.destroy_staged(staged);
                Err(e)
            }
        }
    }
}

pub(super) fn push_retired_staged_tracked(
    retired: &mut VecDeque<RetiredCmdEntry<crate::reclaim::Retired>>,
    submitted: SubmittedFence,
    staged: StagedBatch,
) {
    if staged.cmds.is_empty() {
        drop(staged.live);
        return;
    }
    let mut live = staged.live;
    let last = staged.cmds.len() - 1;
    for (i, mut item) in staged.cmds.into_iter().enumerate() {
        if i == last
            && let Some(guard) = live.take()
            && guard.serial() != 0
        {
            item.held.push(Box::new(guard));
        }
        retired.push_back(RetiredCmdEntry { submitted, cmd: item.cmd, held: item.held });
    }
}

#[cfg(test)]
pub(super) fn push_retired_staged(
    retired: &mut VecDeque<(u64, CmdListHandle, Vec<crate::reclaim::Retired>)>,
    v: u64,
    staged: StagedBatch,
) {
    if staged.cmds.is_empty() {
        drop(staged.live);
        return;
    }
    let mut live = staged.live;
    let last = staged.cmds.len() - 1;
    for (i, mut item) in staged.cmds.into_iter().enumerate() {
        if i == last
            && let Some(guard) = live.take()
            && guard.serial() != 0
        {
            item.held.push(Box::new(guard));
        }
        retired.push_back((v, item.cmd, item.held));
    }
}

#[cfg(test)]
mod timeline_tests {
    use super::{
        MAX_COALESCED_LISTS, MAX_COALESCED_OPS, QueueEdges, QueueMode, QueueSlot, QueuedSubmit, SubmitWorker,
        Timeline, can_coalesce_submit, graphics_after, timeline_of,
    };
    use vesuvite_gpu_abi::{BackendError, CmdListHandle, QueueKind};
    use std::sync::{Arc, Condvar, Mutex};

    fn cmd(n: u32) -> CmdListHandle {
        CmdListHandle::from_parts(n, 1)
    }

    fn gfx_job(lists: &[u32], wait_timeline: Option<u64>, wait_copy: Option<u64>, signal_value: u64) -> QueuedSubmit {
        QueuedSubmit {
            queue: QueueKind::Graphics,
            lists: lists.iter().map(|&n| cmd(n)).collect(),
            wait_timeline,
            wait_copy,
            signal_value,
            is_copy: false,
            can_coalesce: true,
            reservations: Vec::new(),
            live: Vec::new(),
        }
    }

    fn copy_job(list: u32, wait_timeline: Option<u64>, signal_value: u64) -> QueuedSubmit {
        QueuedSubmit {
            queue: QueueKind::Copy,
            lists: vec![cmd(list)],
            wait_timeline,
            wait_copy: None,
            signal_value,
            is_copy: true,
            can_coalesce: false,
            reservations: Vec::new(),
            live: Vec::new(),
        }
    }

    #[test]
    fn merged_slots_wait_on_the_graphics_timeline_and_copy_on_its_own() {
        assert_eq!(timeline_of(QueueSlot::Gfx), Timeline::Graphics);
        assert_eq!(timeline_of(QueueSlot::Compute), Timeline::Graphics);
        assert_eq!(timeline_of(QueueSlot::Copy), Timeline::Copy);
        let mut edges = QueueEdges::on(QueueSlot::Gfx, 4);
        edges.raise(QueueEdges::on(QueueSlot::Compute, 11));
        edges.raise(QueueEdges::on(QueueSlot::Copy, 99));
        assert_eq!(graphics_after(edges, QueueMode::Merged), 11, "compute edge on the graphics timeline; copy not");
        assert_eq!(graphics_after(QueueEdges::NONE, QueueMode::Merged), 0);
    }

    #[test]
    fn the_worker_is_idle_only_when_no_job_waits_and_a_failed_job_leaves_it_to_no_one() {
        use std::sync::atomic::{AtomicU64, Ordering};

        let (go, gate) = std::sync::mpsc::channel::<()>();
        let (idle_says, idle) = std::sync::mpsc::channel();
        let gate = Mutex::new(gate);
        let ran = Arc::new(AtomicU64::new(0));
        let counts = Arc::clone(&ran);
        let worker = SubmitWorker::spawn_with_hooks(
            0,
            0,
            move |job, _accept| {
                gate.lock().unwrap().recv().unwrap();
                ran.fetch_add(1, Ordering::SeqCst);
                if job.signal_value == 9 { Err(BackendError::InvalidHandle("a test's")) } else { Ok(()) }
            },
            |publish_inner| publish_inner(),
            |_| (),
            move |still| idle_says.send((counts.load(Ordering::SeqCst), still())).unwrap(),
        );
        // On two queues, so that none joins the one before.
        worker.enqueue(gfx_job(&[1], None, None, 1)).unwrap();
        worker.enqueue(copy_job(10, None, 1)).unwrap();
        worker.enqueue(gfx_job(&[2], None, None, 2)).unwrap();
        (0..3).for_each(|_| go.send(()).unwrap());
        assert_eq!(idle.recv_timeout(std::time::Duration::from_secs(30)).unwrap(), (3, true), "behind the last");
        let failed = worker.enqueue(gfx_job(&[3], None, None, 9));
        go.send(()).unwrap();
        assert!(failed.is_ok());
        worker.shutdown();
        assert!(idle.try_recv().is_err(), "a device that refuses is asked for nothing more");
    }

    #[test]
    fn submit_worker_preserves_strict_fifo_monotonic_timelines_and_drains_on_shutdown() {
        let log: Arc<Mutex<Vec<(bool, Vec<u32>, u64)>>> = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let log_w = Arc::clone(&log);
        let gate_w = Arc::clone(&gate);
        let worker = SubmitWorker::spawn(move |job| {
            let (mu, cv) = &*gate_w;
            let mut open = mu.lock().unwrap();
            while !*open {
                open = cv.wait(open).unwrap();
            }
            drop(open);
            let ids: Vec<u32> = job.lists.iter().map(|h| h.index()).collect();
            log_w.lock().unwrap().push((job.is_copy, ids, job.signal_value));
            Ok(())
        });

        worker.enqueue(gfx_job(&[1], None, None, 1)).unwrap();
        worker.enqueue(gfx_job(&[2, 3], Some(1), None, 2)).unwrap();
        worker.enqueue(copy_job(10, Some(2), 1)).unwrap();
        worker.enqueue(gfx_job(&[4], Some(2), Some(1), 3)).unwrap();
        worker.enqueue(gfx_job(&[5], Some(3), None, 4)).unwrap();

        {
            let (mu, cv) = &*gate;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        worker.flush_all();
        worker.shutdown();

        let recorded = log.lock().unwrap();
        let flattened: Vec<(bool, u32)> = recorded
            .iter()
            .flat_map(|(is_copy, ids, _)| ids.iter().map(move |&id| (*is_copy, id)))
            .collect();
        assert_eq!(
            flattened,
            vec![(false, 1), (false, 2), (false, 3), (true, 10), (false, 4), (false, 5)],
            "strict FIFO order across graphics and copy submits"
        );
        let gfx_signals: Vec<u64> = recorded.iter().filter(|r| !r.0).map(|r| r.2).collect();
        assert!(gfx_signals.windows(2).all(|w| w[0] < w[1]), "graphics signals strictly monotonic: {gfx_signals:?}");
        assert_eq!(gfx_signals.last().copied(), Some(4));
        assert!(worker.enqueue(gfx_job(&[9], Some(4), None, 5)).is_err(), "closed worker rejects new jobs");
    }

    #[test]
    fn submit_worker_coalesces_compatible_gfx_batches_while_blocking_hazards() {
        let a = gfx_job(&[1, 2], Some(10), Some(2), 11);
        let dep_on_a = gfx_job(&[3], Some(11), None, 12);
        assert!(!can_coalesce_submit(&a, &dep_on_a, 1), "job waiting on prior signal must not coalesce");
        let newer_gfx_wait = gfx_job(&[3], Some(12), None, 13);
        assert!(!can_coalesce_submit(&a, &newer_gfx_wait, 1), "newer gfx wait must not coalesce");
        let unwaited_base = gfx_job(&[1], None, None, 1);
        let waited_next = gfx_job(&[2], Some(1), None, 2);
        assert!(!can_coalesce_submit(&unwaited_base, &waited_next, 1), "wait on unwaited base signal must not coalesce");
        let b_same = gfx_job(&[3], Some(10), None, 12);
        assert!(can_coalesce_submit(&a, &b_same, 1), "independent batch with equal wait coalesces");
        let b_earlier = gfx_job(&[3], Some(9), Some(2), 12);
        assert!(can_coalesce_submit(&a, &b_earlier, 1), "independent batch with earlier wait coalesces");
        let b_none = gfx_job(&[3], None, None, 12);
        assert!(can_coalesce_submit(&a, &b_none, 1), "independent batch with no wait coalesces");
        assert!(!can_coalesce_submit(&a, &b_same, MAX_COALESCED_OPS), "respects op cap");
        let dup = gfx_job(&[2, 4], Some(10), None, 12);
        assert!(!can_coalesce_submit(&a, &dup, 1), "never duplicates a ONE_TIME_SUBMIT list");
        let newer_copy = gfx_job(&[3], Some(10), Some(3), 12);
        assert!(!can_coalesce_submit(&a, &newer_copy, 1), "newer copy wait breaks coalescing");
        let non_mono = gfx_job(&[3], Some(10), None, 11);
        assert!(!can_coalesce_submit(&a, &non_mono, 1), "signal value must strictly increase");
        let copy = copy_job(9, Some(10), 3);
        assert!(!can_coalesce_submit(&a, &copy, 1), "copy submits never coalesce with gfx");
        let huge = gfx_job(&(100..(100 + MAX_COALESCED_LISTS as u32)).collect::<Vec<_>>(), Some(10), None, 12);
        assert!(!can_coalesce_submit(&a, &huge, 1), "respects list cap");
    }

    #[test]
    fn submit_worker_sync_after_async_flushes_without_deadlock() {
        let worker = SubmitWorker::spawn(|_| Ok(()));
        worker.enqueue(gfx_job(&[1], None, None, 5)).unwrap();
        worker.flush_all_checked(false, Some(5), None).unwrap();
        worker.note_sync_gfx(6);
        assert!(worker.flush_gfx_upto(6).is_ok());
        assert!(worker.flush_gfx_upto(7).is_ok());
        worker.enqueue(copy_job(10, Some(6), 3)).unwrap();
        worker.flush_all_checked(true, Some(6), Some(3)).unwrap();
        worker.note_sync_copy(4);
        assert!(worker.flush_copy_upto(4).is_ok());
        assert!(worker.flush_copy_upto(5).is_ok());
        worker.shutdown();
    }

    #[test]
    fn submit_worker_latches_non_device_lost_errors_and_fails_fast() {
        let executed = Arc::new(Mutex::new(Vec::<(bool, u64)>::new()));
        let executed_w = Arc::clone(&executed);
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let gate_w = Arc::clone(&gate);
        let worker = SubmitWorker::spawn(move |job| {
            let (mu, cv) = &*gate_w;
            let mut open = mu.lock().unwrap();
            while !*open {
                open = cv.wait(open).unwrap();
            }
            drop(open);
            executed_w.lock().unwrap().push((job.is_copy, job.signal_value));
            if !job.is_copy && job.signal_value == 2 {
                Err(BackendError::Other("simulated submit error".into()))
            } else {
                Ok(())
            }
        });
        worker.enqueue(gfx_job(&[1], None, None, 1)).unwrap();
        worker.enqueue(gfx_job(&[2], Some(1), None, 2)).unwrap();
        worker.enqueue(gfx_job(&[3], Some(2), None, 3)).unwrap();
        worker.enqueue(copy_job(10, Some(2), 1)).unwrap();
        {
            let (mu, cv) = &*gate;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        assert!(worker.flush_gfx_upto(1).is_ok());
        assert!(matches!(worker.flush_gfx_upto(2), Err(BackendError::Other(_))));
        assert!(matches!(worker.flush_gfx_upto(3), Err(BackendError::Other(_))));
        assert!(matches!(worker.flush_copy_upto(1), Err(BackendError::Other(_))));
        assert!(matches!(worker.enqueue(gfx_job(&[4], Some(3), None, 4)), Err(BackendError::Other(_))));
        assert!(matches!(worker.enqueue(copy_job(11, Some(3), 2)), Err(BackendError::Other(_))));
        assert!(matches!(worker.flush_all_checked(false, Some(3), None), Err(BackendError::Other(_))));
        assert_eq!(*executed.lock().unwrap(), vec![(false, 1), (false, 2)]);
        worker.shutdown();
    }

    #[test]
    fn submit_worker_flush_propagates_errors_without_stalling() {
        let worker = SubmitWorker::spawn(|job| {
            if job.signal_value == 2 {
                Err(BackendError::DeviceLost("simulated".into()))
            } else {
                Ok(())
            }
        });
        let mut first = gfx_job(&[1], None, None, 1);
        first.can_coalesce = false;
        let mut second = gfx_job(&[2], Some(1), None, 2);
        second.can_coalesce = false;
        worker.enqueue(first).unwrap();
        worker.enqueue(second).unwrap();
        assert!(worker.flush_gfx_upto(1).is_ok());
        assert!(matches!(worker.flush_gfx_upto(2), Err(BackendError::DeviceLost(_))));
        worker.shutdown();
    }
}

#[cfg(test)]
pub(super) use t_r2_domain_tests::MockDomainBackend;

#[cfg(test)]
mod t_r2_domain_tests {
    use std::collections::{HashMap, VecDeque};
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex};

    use vesuvite_gpu_abi::{
        AccelStructBuild, AccelStructCopyMode, AccelStructHandle, AccelStructInputs, AccelStructLevel,
        AccelStructPrebuildInfo, BackendError, BackendResult, Box3d, BufferBarrier, BufferId, BufferSrvDesc,
        BufferUavDesc, CardComparePassDesc, CardFetchPassDesc, CbvDesc, ClearValue, CmdListHandle, CmdSigHandle,
        ComputePipelineDesc, CountPiece, CountSum, DescHeapHandle, DescHeapInfo, DescHeapKind, DeviceCapabilities,
        DsvDesc, DxgiFormat, FenceHandle, FrameGenCaps, FrameGenCreateDesc, FrameGenEvalDesc, FrameGenHandle,
        GlobalBarrier, GraphicsPipelineDesc, HeapId, HostBackend, ImageId, ImageSrvDesc, ImageUavDesc,
        IndexBufferView, IndirectClampParams, IndirectKind, LatencyMarkerKind, LegacyBarrier, MemoryKind, MemoryPool,
        PipelineId, PlacedSubresourceFootprint, PresentStatus, QueryKind, QueryPoolHandle, QueryRefusals, QueueKind,
        Rect, ReservationBook, ResourceDesc, RtInstancesPassDesc, RtPostbuildInfoKind, RtTrianglesPassDesc, RtvDesc,
        SamplerDesc, SparseBindOp, StreamedAllocInfo, StreamedStats, SubmitReservation, SwapchainHandle,
        TextureBarrier, TextureCopyLocation, UpscalerCaps, UpscalerCreateDesc, UpscalerEvalDesc, UpscalerHandle,
        VertexBufferView, VideoMemoryInfo, Viewport,
    };

    use super::{Host, QueuedSubmit, SubmitSource, SubmitWorker};
    use crate::frame::Reached;
    use crate::reclaim::ReclaimEpoch;

    static NEXT_MOCK_BOOK_ID: AtomicU64 = AtomicU64::new(10_000);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum MockBatchState {
        Pending,
        Submitted(Option<(FenceHandle, u64)>),
        Reached,
    }

    struct MockBatch {
        serial: u64,
        begun_after: u64,
        state: MockBatchState,
    }

    #[derive(Default)]
    struct MockQueueLine {
        submitted: u64,
        returned: u64,
        completed: u64,
        covered: u64,
        batches: VecDeque<MockBatch>,
    }

    impl MockQueueLine {
        fn reserve(&mut self) -> u64 {
            let begun_after = self.returned;
            self.submitted += 1;
            let serial = self.submitted;
            self.batches.push_back(MockBatch { serial, begun_after, state: MockBatchState::Pending });
            serial
        }

        fn batch_mut(&mut self, serial: u64) -> Option<&mut MockBatch> {
            let idx = usize::try_from(serial.checked_sub(self.completed + 1)?).ok()?;
            let batch = self.batches.get_mut(idx)?;
            debug_assert_eq!(batch.serial, serial);
            Some(batch)
        }

        fn advance_returned(&mut self) {
            let mut next = self.returned + 1;
            while next <= self.submitted {
                if next > self.completed {
                    let Some(batch) = self.batch_mut(next) else {
                        break;
                    };
                    if matches!(batch.state, MockBatchState::Pending) {
                        break;
                    }
                }
                self.returned = next;
                next += 1;
            }
        }

        fn commit(&mut self, serial: u64, signal: Option<(FenceHandle, u64)>) {
            if let Some(batch) = self.batch_mut(serial) {
                batch.state = MockBatchState::Submitted(signal);
            }
            self.advance_returned();
        }

        fn cancel(&mut self, serial: u64) {
            if let Some(batch) = self.batch_mut(serial) {
                batch.state = MockBatchState::Reached;
            }
            self.advance_returned();
            self.pop_completed();
        }

        fn pop_completed(&mut self) {
            while let Some(front) = self.batches.front()
                && (matches!(front.state, MockBatchState::Reached)
                    || (!matches!(front.state, MockBatchState::Pending) && front.serial <= self.covered))
            {
                self.completed = front.serial;
                self.batches.pop_front();
            }
        }

        fn advance(&mut self, progress: &mut impl FnMut(FenceHandle) -> Option<u64>) -> u64 {
            for batch in self.batches.iter_mut() {
                if let MockBatchState::Submitted(Some((fence, value))) = batch.state
                    && progress(fence).is_some_and(|reached| reached >= value)
                {
                    batch.state = MockBatchState::Reached;
                    self.covered = self.covered.max(batch.begun_after);
                }
            }
            self.pop_completed();
            self.completed
        }

        fn lose(&mut self) -> u64 {
            self.batches.clear();
            self.completed = self.submitted;
            self.covered = self.submitted;
            self.returned = self.submitted;
            self.completed
        }
    }

    struct MockFenceBook {
        id: u64,
        owner: [usize; 3],
        lines: [Mutex<MockQueueLine>; 3],
    }

    impl MockFenceBook {
        fn new(owner: [usize; 3]) -> Arc<Self> {
            Arc::new(Self {
                id: NEXT_MOCK_BOOK_ID.fetch_add(1, Ordering::Relaxed),
                owner,
                lines: Default::default(),
            })
        }

        fn reserve_token(self: &Arc<Self>, queue: QueueKind) -> SubmitReservation {
            let line = self.owner[queue as usize];
            let serial = self.lines[line].lock().unwrap().reserve();
            SubmitReservation::new(Arc::clone(self) as Arc<dyn ReservationBook>, queue, line as u8, serial)
        }

        fn values(&self, mut read: impl FnMut(&mut MockQueueLine) -> u64) -> [u64; 3] {
            let mut by_line = [None; 3];
            std::array::from_fn(|slot| {
                let owner = self.owner[slot];
                *by_line[owner].get_or_insert_with(|| read(&mut self.lines[owner].lock().unwrap()))
            })
        }
    }

    impl ReservationBook for MockFenceBook {
        fn book_id(&self) -> u64 {
            self.id
        }

        fn commit(&self, line: u8, serials: &[u64], tracked: Option<(FenceHandle, u64)>) {
            let mut qline = self.lines[line as usize].lock().unwrap();
            for &serial in serials {
                qline.commit(serial, tracked);
            }
        }

        fn cancel(&self, line: u8, serial: u64) {
            self.lines[line as usize].lock().unwrap().cancel(serial);
        }
    }

    struct RecordedBatch {
        queue: QueueKind,
        serials: Vec<u64>,
        tracked: Option<(FenceHandle, u64)>,
    }

    pub(in super::super) struct MockDomainBackend {
        book: Arc<MockFenceBook>,
        next_fence: AtomicU32,
        next_cmd_list: AtomicU32,
        fence_values: Mutex<HashMap<FenceHandle, u64>>,
        device_lost: AtomicBool,
        support_reservation: bool,
        auto_signal_sync: AtomicBool,
        fail_signals: Mutex<Vec<u64>>,
        fail_fence_signals: Mutex<Vec<(FenceHandle, u64)>>,
        gate_open: (Mutex<bool>, Condvar),
        submit_entered: (Mutex<usize>, Condvar),
        reserved_batches: Mutex<Vec<RecordedBatch>>,
        submit_log: Mutex<Vec<(bool, Vec<CmdListHandle>, Vec<(FenceHandle, u64)>, Vec<(FenceHandle, u64)>)>>,
        sync_submits: AtomicUsize,
        failed_submits: AtomicUsize,
        mapped_buffers: Mutex<HashMap<BufferId, usize>>,
        after_accept_hook: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
    }

    impl MockDomainBackend {
        pub(in super::super) fn new(owner: [usize; 3], gate_initially_open: bool, support_reservation: bool) -> &'static Self {
            Box::leak(Box::new(Self {
                book: MockFenceBook::new(owner),
                next_fence: AtomicU32::new(1),
                next_cmd_list: AtomicU32::new(9000),
                fence_values: Mutex::new(HashMap::new()),
                device_lost: AtomicBool::new(false),
                support_reservation,
                auto_signal_sync: AtomicBool::new(false),
                fail_signals: Mutex::new(Vec::new()),
                fail_fence_signals: Mutex::new(Vec::new()),
                gate_open: (Mutex::new(gate_initially_open), Condvar::new()),
                submit_entered: (Mutex::new(0), Condvar::new()),
                reserved_batches: Mutex::new(Vec::new()),
                submit_log: Mutex::new(Vec::new()),
                sync_submits: AtomicUsize::new(0),
                failed_submits: AtomicUsize::new(0),
                mapped_buffers: Mutex::new(HashMap::new()),
                after_accept_hook: Mutex::new(None),
            }))
        }

        pub(in super::super) fn set_auto_signal_sync(&self, on: bool) {
            self.auto_signal_sync.store(on, Ordering::Release);
        }

        pub(in super::super) fn set_after_accept_hook(&self, hook: impl Fn() + Send + Sync + 'static) {
            *self.after_accept_hook.lock().unwrap() = Some(Box::new(hook));
        }

        fn run_after_accept_hook(&self) {
            let hook = self.after_accept_hook.lock().unwrap().take();
            if let Some(hook) = hook {
                hook();
            }
        }

        fn map_buffer(&self, id: BufferId, ptr: *mut u8) {
            self.mapped_buffers.lock().unwrap().insert(id, ptr as usize);
        }

        pub(in super::super) fn open_gate(&self) {
            let (mu, cv) = &self.gate_open;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }

        fn wait_for_entered(&self, count: usize) {
            let (mu, cv) = &self.submit_entered;
            let mut seen = mu.lock().unwrap();
            while *seen < count {
                seen = cv.wait(seen).unwrap();
            }
        }

        pub(in super::super) fn set_fence(&self, fence: FenceHandle, value: u64) {
            self.fence_values.lock().unwrap().insert(fence, value);
        }

        pub(in super::super) fn fail_on_signal(&self, signal_value: u64) {
            self.fail_signals.lock().unwrap().push(signal_value);
        }

        fn fail_on_fence_signal(&self, fence: FenceHandle, signal_value: u64) {
            self.fail_fence_signals.lock().unwrap().push((fence, signal_value));
        }

        pub(in super::super) fn set_device_lost(&self) {
            self.device_lost.store(true, Ordering::SeqCst);
        }

        pub(in super::super) fn sync_submit_count(&self) -> usize {
            self.sync_submits.load(Ordering::SeqCst)
        }

        pub(in super::super) fn failed_submit_count(&self) -> usize {
            self.failed_submits.load(Ordering::SeqCst)
        }

        fn reserved_count(&self) -> usize {
            self.reserved_batches.lock().unwrap().len()
        }
    }

    impl HostBackend for MockDomainBackend {
        fn capabilities(&self) -> DeviceCapabilities {
            DeviceCapabilities::default()
        }
        fn format_supports_rt_uav(&self, _format: DxgiFormat) -> bool {
            false
        }
        fn format_supports_typed_uav_load(&self, _format: DxgiFormat) -> bool {
            false
        }
        fn video_memory_info(&self) -> Option<VideoMemoryInfo> {
            None
        }
        fn device_removed_reason(&self) -> Option<String> {
            self.device_lost.load(Ordering::Acquire).then(|| "device lost".into())
        }
        fn set_buffer_debug_name(&self, _buffer: BufferId, _name: &str) {}
        fn set_image_debug_name(&self, _image: ImageId, _name: &str) {}
        fn set_pipeline_debug_name(&self, _pipeline: PipelineId, _name: &str) {}
        fn flush_debug_messages(&self) {}
        fn wait_idle(&self) {}
        fn create_heap(&self, _kind: MemoryKind, _pool: MemoryPool, _size: u64, _allow_textures: bool) -> BackendResult<HeapId> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_heap(&self, _heap: HeapId) {}
        fn create_buffer(&self, _kind: MemoryKind, _pool: MemoryPool, _size: u64, _uav: bool, _accel_struct: bool) -> BackendResult<BufferId> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn create_placed_buffer(&self, _heap: HeapId, _offset: u64, _size: u64, _uav: bool) -> BackendResult<BufferId> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn create_reserved_buffer(&self, _size: u64, _initial_state: u32) -> BackendResult<BufferId> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_buffer(&self, _buffer: BufferId) {}
        fn buffer_gpu_address(&self, _buffer: BufferId) -> u64 {
            0
        }
        fn buffer_mapped_ptr(&self, buffer: BufferId) -> Option<*mut u8> {
            self.mapped_buffers.lock().unwrap().get(&buffer).copied().map(|p| p as *mut u8)
        }
        fn buffer_desc(&self, _buffer: BufferId) -> ResourceDesc {
            ResourceDesc::default()
        }
        fn queue_bind_sparse(&self, _queue: QueueKind, _ops: &[SparseBindOp], _wait_fence: Option<(FenceHandle, u64)>, _signal_fence: Option<(FenceHandle, u64)>) -> BackendResult<()> {
            Ok(())
        }
        fn create_image(&self, _pool: MemoryPool, _desc: &ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<ClearValue>) -> BackendResult<ImageId> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn create_placed_image(&self, _heap: HeapId, _offset: u64, _desc: &ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<ClearValue>) -> BackendResult<ImageId> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn alloc_streamed_image(&self, _desc: &ResourceDesc, _initial_state: u32, _may_grow: bool) -> BackendResult<(ImageId, StreamedAllocInfo)> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn streamed_allocator_stats(&self) -> Option<StreamedStats> {
            None
        }
        fn destroy_image(&self, _image: ImageId) {}
        fn image_desc(&self, _image: ImageId) -> ResourceDesc {
            ResourceDesc::default()
        }
        fn resource_allocation_info(&self, _desc: &ResourceDesc) -> (u64, u64) {
            (0, 0)
        }
        fn alias_requirements(&self, _desc: &ResourceDesc, _castable_formats: &[DxgiFormat]) -> Option<(u64, u64, u32)> {
            None
        }
        fn copyable_footprints(&self, _desc: &ResourceDesc, _first_sub: u32, _num_subs: u32, _base_offset: u64, _out: &mut [PlacedSubresourceFootprint]) -> u64 {
            0
        }
        fn create_descriptor_heap(&self, _kind: DescHeapKind, _count: u32) -> BackendResult<(DescHeapHandle, DescHeapInfo)> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn clear_final_slots(&self, _slots: &[u32]) {}
        fn destroy_descriptor_heap(&self, _heap: DescHeapHandle) {}
        fn write_cbv(&self, _heap: DescHeapHandle, _slot: u32, _desc: &CbvDesc) {}
        fn write_srv_buffer(&self, _heap: DescHeapHandle, _slot: u32, _buffer: BufferId, _desc: &BufferSrvDesc) {}
        fn write_srv_image(&self, _heap: DescHeapHandle, _slot: u32, _image: ImageId, _desc: &ImageSrvDesc) {}
        fn write_srv_accel_struct(&self, _heap: DescHeapHandle, _slot: u32, _tlas_gpu_va: u64) -> bool {
            false
        }
        fn write_uav_buffer(&self, _heap: DescHeapHandle, _slot: u32, _buffer: BufferId, _desc: &BufferUavDesc) {}
        fn write_uav_image(&self, _heap: DescHeapHandle, _slot: u32, _image: ImageId, _desc: &ImageUavDesc) {}
        fn write_null_srv(&self, _heap: DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {}
        fn write_null_uav(&self, _heap: DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {}
        fn write_sampler(&self, _heap: DescHeapHandle, _slot: u32, _desc: &SamplerDesc) {}
        fn create_graphics_pipeline(&self, _desc: &GraphicsPipelineDesc) -> BackendResult<PipelineId> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn create_compute_pipeline(&self, _desc: &ComputePipelineDesc) -> BackendResult<PipelineId> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_pipeline(&self, _pipeline: PipelineId) {}
        fn pipeline_cache_set_dir(&self, _dir: &Path) {}
        fn pipeline_cache_flush(&self) {}
        fn create_command_signature(&self, _kind: IndirectKind, _byte_stride: u32) -> BackendResult<CmdSigHandle> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_command_signature(&self, _sig: CmdSigHandle) {}
        fn create_cmd_list(&self, _queue: QueueKind, _initially_open: bool) -> BackendResult<CmdListHandle> {
            let idx = self.next_cmd_list.fetch_add(1, Ordering::Relaxed);
            Ok(CmdListHandle::from_parts(idx, 1))
        }
        fn open_cmd_list(&self, _cmd: CmdListHandle) -> BackendResult<()> {
            Ok(())
        }
        fn close_cmd_list(&self, _cmd: CmdListHandle) -> BackendResult<()> {
            Ok(())
        }
        fn destroy_cmd_list(&self, _cmd: CmdListHandle) {}
        fn create_helper_cmd_list(&self, _queue: QueueKind) -> BackendResult<CmdListHandle> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn open_helper_cmd_list(&self, _cmd: CmdListHandle) -> BackendResult<()> {
            Ok(())
        }
        fn create_fence(&self, initial_value: u64) -> BackendResult<FenceHandle> {
            let idx = self.next_fence.fetch_add(1, Ordering::Relaxed);
            let h = FenceHandle::from_parts(idx, 1);
            self.fence_values.lock().unwrap().insert(h, initial_value);
            Ok(h)
        }
        fn destroy_fence(&self, fence: FenceHandle) {
            self.fence_values.lock().unwrap().remove(&fence);
        }
        fn fence_completed_value(&self, fence: FenceHandle) -> u64 {
            self.fence_values.lock().unwrap().get(&fence).copied().unwrap_or(0)
        }
        fn fence_wait_cpu(&self, fence: FenceHandle, value: u64, _timeout_ns: u64) -> BackendResult<bool> {
            if self.device_lost.load(Ordering::Acquire) {
                return Err(BackendError::DeviceLost("mock lost".into()));
            }
            Ok(self.fence_completed_value(fence) >= value)
        }
        fn queue_submit(&self, queue: QueueKind, lists: &[CmdListHandle], waits: &[(FenceHandle, u64)], signals: &[(FenceHandle, u64)]) -> BackendResult<()> {
            self.sync_submits.fetch_add(1, Ordering::SeqCst);
            let line = self.book.owner[queue as usize];
            let serial = self.book.lines[line].lock().unwrap().reserve();
            if self.device_lost.load(Ordering::Acquire) {
                self.book.cancel(line as u8, serial);
                return Err(BackendError::DeviceLost("mock lost".into()));
            }
            for &(fence, val) in signals {
                if self.fail_signals.lock().unwrap().contains(&val)
                    || self.fail_fence_signals.lock().unwrap().contains(&(fence, val))
                {
                    self.failed_submits.fetch_add(1, Ordering::SeqCst);
                    self.book.cancel(line as u8, serial);
                    return Err(BackendError::Other(format!("simulated sync submit failure at {val}")));
                }
            }
            self.book.commit(line as u8, &[serial], signals.first().copied());
            self.submit_log
                .lock()
                .unwrap()
                .push((false, lists.to_vec(), waits.to_vec(), signals.to_vec()));
            if self.auto_signal_sync.load(Ordering::Acquire) {
                let mut fvals = self.fence_values.lock().unwrap();
                for &(fence, val) in signals {
                    let entry = fvals.entry(fence).or_insert(0);
                    *entry = (*entry).max(val);
                }
            }
            self.run_after_accept_hook();
            Ok(())
        }
        fn reserve_submit(&self, queue: QueueKind) -> BackendResult<SubmitReservation> {
            if !self.support_reservation {
                return Err(BackendError::Unsupported("submit reservation".into()));
            }
            if self.device_lost.load(Ordering::Acquire) {
                return Err(BackendError::DeviceLost("mock lost".into()));
            }
            Ok(self.book.reserve_token(queue))
        }
        fn queue_submit_reserved(&self, reserved: Vec<SubmitReservation>, lists: &[CmdListHandle], waits: &[(FenceHandle, u64)], signals: &[(FenceHandle, u64)]) -> BackendResult<()> {
            self.queue_submit_reserved_with_accept(reserved, lists, waits, signals, &mut || {})
        }
        fn queue_submit_reserved_with_accept(&self, reserved: Vec<SubmitReservation>, lists: &[CmdListHandle], waits: &[(FenceHandle, u64)], signals: &[(FenceHandle, u64)], on_accepted: &mut dyn FnMut()) -> BackendResult<()> {
            let Some(first) = reserved.first() else {
                if lists.is_empty() && waits.is_empty() && signals.is_empty() {
                    on_accepted();
                    return Ok(());
                }
                return Err(BackendError::InvalidArgument("missing reservation".into()));
            };
            let queue = first.queue();
            let expected_line = self.book.owner[queue as usize] as u8;
            for r in &reserved {
                let owner_line = self.book.owner[r.queue() as usize] as u8;
                if r.book_id() != self.book.id || r.line() != owner_line || r.line() != expected_line {
                    drop(reserved);
                    return Err(BackendError::InvalidHandle("foreign reservation"));
                }
            }
            {
                let (mu, cv) = &self.submit_entered;
                *mu.lock().unwrap() += 1;
                cv.notify_all();
            }
            {
                let (mu, cv) = &self.gate_open;
                let mut open = mu.lock().unwrap();
                while !*open {
                    open = cv.wait(open).unwrap();
                }
            }
            let tracked = signals.last().copied();
            if self.device_lost.load(Ordering::Acquire) {
                drop(reserved);
                return Err(BackendError::DeviceLost("mock lost".into()));
            }
            if let Some((fence, val)) = tracked
                && (self.fail_signals.lock().unwrap().contains(&val)
                    || self.fail_fence_signals.lock().unwrap().contains(&(fence, val)))
            {
                self.failed_submits.fetch_add(1, Ordering::SeqCst);
                drop(reserved);
                return Err(BackendError::Other(format!("simulated submit failure at {val}")));
            }
            let mut serials = Vec::with_capacity(reserved.len());
            for r in reserved {
                let (_, line, serial) = r.into_commit_parts();
                assert_eq!(line, expected_line);
                serials.push(serial);
            }
            serials.sort_unstable();
            self.book.commit(expected_line, &serials, tracked);
            self.submit_log
                .lock()
                .unwrap()
                .push((true, lists.to_vec(), waits.to_vec(), signals.to_vec()));
            on_accepted();
            self.reserved_batches.lock().unwrap().push(RecordedBatch { queue, serials, tracked });
            self.run_after_accept_hook();
            Ok(())
        }
        fn queue_signal(&self, _queue: QueueKind, _fence: FenceHandle, _value: u64) -> BackendResult<()> {
            Ok(())
        }
        fn queue_wait(&self, _queue: QueueKind, _fence: FenceHandle, _value: u64) -> BackendResult<()> {
            Ok(())
        }
        fn queue_clock(&self, _queue: QueueKind) -> Option<(u64, u64)> {
            None
        }
        fn submitted_values(&self) -> [u64; 3] {
            self.book.values(|line| line.submitted)
        }
        fn completed_values(&self) -> [u64; 3] {
            if self.device_lost.load(Ordering::Acquire) {
                return self.book.values(MockQueueLine::lose);
            }
            let vals = self.fence_values.lock().unwrap().clone();
            let mut progress = |fence: FenceHandle| vals.get(&fence).copied();
            self.book.values(|line| line.advance(&mut progress))
        }
        fn cmd_barrier(&self, _cmd: CmdListHandle, _globals: &[GlobalBarrier], _textures: &[TextureBarrier], _buffers: &[BufferBarrier]) {}
        fn cmd_legacy_barriers(&self, _cmd: CmdListHandle, _barriers: &[LegacyBarrier]) {}
        fn cmd_set_render_targets(&self, _cmd: CmdListHandle, _color: &[(ImageId, RtvDesc)], _depth: Option<(ImageId, DsvDesc)>) {}
        fn cmd_clear_rtv(&self, _cmd: CmdListHandle, _image: ImageId, _desc: &RtvDesc, _rgba: [f32; 4], _rects: &[Rect]) {}
        fn cmd_clear_dsv(&self, _cmd: CmdListHandle, _image: ImageId, _desc: &DsvDesc, _flags: u32, _depth: f32, _stencil: u8, _rects: &[Rect]) {}
        fn cmd_set_viewports(&self, _cmd: CmdListHandle, _viewports: &[Viewport]) {}
        fn cmd_set_scissors(&self, _cmd: CmdListHandle, _rects: &[Rect]) {}
        fn cmd_set_blend_factor(&self, _cmd: CmdListHandle, _factor: [f32; 4]) {}
        fn cmd_set_stencil_ref(&self, _cmd: CmdListHandle, _reference: u32) {}
        fn cmd_set_depth_bounds(&self, _cmd: CmdListHandle, _min: f32, _max: f32) {}
        fn cmd_set_primitive_topology(&self, _cmd: CmdListHandle, _topology: u32) {}
        fn cmd_set_pipeline(&self, _cmd: CmdListHandle, _pipeline: PipelineId) {}
        fn cmd_set_descriptor_heaps(&self, _cmd: CmdListHandle, _view_heap: Option<DescHeapHandle>, _sampler_heap: Option<DescHeapHandle>) {}
        fn cmd_set_root_constants(&self, _cmd: CmdListHandle, _compute: bool, _param_idx: u32, _values: &[u32], _dest_offset: u32) {}
        fn cmd_set_vertex_buffers(&self, _cmd: CmdListHandle, _start_slot: u32, _views: &[VertexBufferView]) {}
        fn cmd_set_index_buffer(&self, _cmd: CmdListHandle, _view: Option<IndexBufferView>) {}
        fn cmd_draw_instanced(&self, _cmd: CmdListHandle, _vertex_count: u32, _instance_count: u32, _start_vertex: u32, _start_instance: u32) -> bool {
            true
        }
        fn cmd_draw_indexed_instanced(&self, _cmd: CmdListHandle, _index_count: u32, _instance_count: u32, _start_index: u32, _base_vertex: i32, _start_instance: u32) -> bool {
            true
        }
        fn cmd_dispatch(&self, _cmd: CmdListHandle, _x: u32, _y: u32, _z: u32) {}
        fn cmd_dispatch_mesh(&self, _cmd: CmdListHandle, _x: u32, _y: u32, _z: u32) -> bool {
            true
        }
        fn cmd_execute_indirect(&self, _cmd: CmdListHandle, _sig: CmdSigHandle, _max_count: u32, _arg_buf: BufferId, _arg_offset: u64, _count_buf: Option<(BufferId, u64)>) {}
        fn cmd_copy_buffer_region(&self, _cmd: CmdListHandle, _dst: BufferId, _dst_offset: u64, _src: BufferId, _src_offset: u64, _bytes: u64) {}
        fn cmd_copy_image_whole(&self, _cmd: CmdListHandle, _dst: ImageId, _src: ImageId) {}
        fn cmd_copy_buffer_whole(&self, _cmd: CmdListHandle, _dst: BufferId, _src: BufferId) {}
        fn cmd_copy_texture_region(&self, _cmd: CmdListHandle, _dst: &TextureCopyLocation, _dst_xyz: [u32; 3], _src: &TextureCopyLocation, _src_box: Option<Box3d>) {}
        fn cmd_resolve_subresource(&self, _cmd: CmdListHandle, _dst: ImageId, _dst_sub: u32, _src: ImageId, _src_sub: u32, _format: DxgiFormat) {}
        fn cmd_write_buffer_immediate(&self, _cmd: CmdListHandle, _buffer: BufferId, _offset: u64, _value: u32, _bottom_of_pipe: bool) {}
        fn create_query_pool(&self, _kind: QueryKind, _count: u32) -> BackendResult<QueryPoolHandle> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_query_pool(&self, _pool: QueryPoolHandle) {}
        fn cmd_begin_query(&self, _cmd: CmdListHandle, _pool: QueryPoolHandle, _kind: QueryKind, _index: u32) {}
        fn cmd_end_query(&self, _cmd: CmdListHandle, _pool: QueryPoolHandle, _kind: QueryKind, _index: u32) {}
        fn cmd_write_timestamp(&self, _cmd: CmdListHandle, _pool: QueryPoolHandle, _index: u32) {}
        fn cmd_resolve_query_data(&self, _cmd: CmdListHandle, _pool: QueryPoolHandle, _kind: QueryKind, _start: u32, _count: u32, _dst: BufferId, _dst_offset: u64) {}
        fn cmd_sum_counts(&self, _cmd: CmdListHandle, _dst: BufferId, _sums: &[CountSum], _pieces: &[CountPiece]) -> bool {
            false
        }
        fn query_refusals(&self) -> QueryRefusals {
            QueryRefusals::default()
        }
        fn cmd_begin_event(&self, _cmd: CmdListHandle, _name: &str) {}
        fn cmd_end_event(&self, _cmd: CmdListHandle) {}
        fn cmd_set_marker(&self, _cmd: CmdListHandle, _name: &str) {}
        fn cmd_clamp_indirect(&self, _cmd: CmdListHandle, _params: &IndirectClampParams, _src_args_va: u64, _count_va: u64, _dst_args_va: u64, _budget_va: u64) {}
        fn cmd_card_compare(&self, _cmd: CmdListHandle, _desc: &CardComparePassDesc) {}
        fn cmd_card_fetch(&self, _cmd: CmdListHandle, _desc: &CardFetchPassDesc) {}
        fn cmd_draw_depth_plane(&self, _cmd: CmdListHandle, _twin: ImageId, _depth: ImageId, _depth_format: DxgiFormat, _sixteen_bit_steps: bool) {}
        fn cmd_present_plane(&self, _cmd: CmdListHandle, _back: ImageId, _back_size: [u32; 2], _back_format: DxgiFormat, _src: ImageId, _src_format: DxgiFormat, _blend: bool, _exposure_mul: f32, _paper_white_nits: f32, _flags: u32) {}
        fn cmd_nis_sharpen(&self, _cmd: CmdListHandle, _src: ImageId, _dst: ImageId, _format: DxgiFormat, _config_words: &[u32; 28], _width: u32, _height: u32, _hdr: bool) -> BackendResult<()> {
            Ok(())
        }
        fn cmd_rt_decode_indices(&self, _cmd: CmdListHandle, _triangles: u32, _swap: bool, _bias: u32, _src_va: u64, _dst_va: u64) {}
        fn cmd_rt_decode_positions(&self, _cmd: CmdListHandle, _vertices: u32, _stride: u32, _header_va: u64, _src_va: u64, _dst_va: u64) {}
        fn cmd_rt_build_instances(&self, _cmd: CmdListHandle, _params: &RtInstancesPassDesc) {}
        fn cmd_rt_copy_triangles(&self, _cmd: CmdListHandle, _params: &RtTrianglesPassDesc) {}
        fn cmd_rt_copy_pool(&self, _cmd: CmdListHandle, _dst_offset: u32, _src_offset: u32, _dwords: u32, _pool_va: u64) {}
        fn rt_prebuild_info(&self, _inputs: &AccelStructInputs, _flags: u32) -> BackendResult<AccelStructPrebuildInfo> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn create_accel_struct(&self, _level: AccelStructLevel, _buffer: BufferId, _offset: u64, _size: u64) -> BackendResult<AccelStructHandle> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_accel_struct(&self, _accel: AccelStructHandle) {}
        fn accel_struct_gpu_address(&self, _accel: AccelStructHandle) -> u64 {
            0
        }
        fn cmd_build_accel_struct(&self, _cmd: CmdListHandle, _dst: AccelStructHandle, _src: Option<AccelStructHandle>, _inputs: &AccelStructInputs, _flags: u32, _scratch_va: u64, _postbuild: Option<(BufferId, u64)>) {}
        fn cmd_copy_accel_struct(&self, _cmd: CmdListHandle, _dst: AccelStructHandle, _src: AccelStructHandle, _mode: AccelStructCopyMode) {}
        fn cmd_emit_accel_struct_postbuild_info(&self, _cmd: CmdListHandle, _accel: AccelStructHandle, _kind: RtPostbuildInfoKind, _dst: BufferId, _dst_offset: u64) {}
        fn cmd_build_accel_structs(&self, _cmd: CmdListHandle, _builds: &[AccelStructBuild<'_>]) {}
        fn cmd_write_accel_struct_compacted_sizes(&self, _cmd: CmdListHandle, _accels: &[AccelStructHandle], _dst: BufferId, _dst_offset: u64) {}
        fn hdr_display_info(&self) -> Option<[f32; 3]> {
            None
        }
        fn create_swapchain(&self, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> BackendResult<SwapchainHandle> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn resize_swapchain(&self, _swapchain: SwapchainHandle, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> BackendResult<()> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_swapchain(&self, _swapchain: SwapchainHandle) {}
        fn swapchain_acquire_next(&self, _swapchain: SwapchainHandle) -> BackendResult<(u32, ImageId)> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn swapchain_bind_writer(&self, _swapchain: SwapchainHandle, _image_index: u32, _cmd: CmdListHandle) -> BackendResult<()> {
            Ok(())
        }
        fn swapchain_present(&self, _swapchain: SwapchainHandle, _image_index: u32, _tearing: bool, _frame_id: u64) -> BackendResult<PresentStatus> {
            Ok(PresentStatus::Ok)
        }
        fn swapchain_client_size(&self, _swapchain: SwapchainHandle) -> Option<[u32; 2]> {
            None
        }
        fn swapchain_dpi(&self, _swapchain: SwapchainHandle) -> Option<(u32, u32)> {
            None
        }
        fn swapchain_toggle_fullscreen(&self, _swapchain: SwapchainHandle) {}
        fn upscaler_prepare(&self) -> UpscalerCaps {
            UpscalerCaps::default()
        }
        fn upscaler_create(&self, _cmd: CmdListHandle, _desc: &UpscalerCreateDesc) -> BackendResult<UpscalerHandle> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn upscaler_evaluate(&self, _cmd: CmdListHandle, _handle: UpscalerHandle, _eval: &UpscalerEvalDesc) -> BackendResult<()> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn upscaler_destroy(&self, _handle: UpscalerHandle) {}
        fn framegen_caps(&self) -> FrameGenCaps {
            FrameGenCaps::default()
        }
        fn framegen_create(&self, _cmd: CmdListHandle, _desc: &FrameGenCreateDesc) -> BackendResult<FrameGenHandle> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn framegen_evaluate(&self, _cmd: CmdListHandle, _handle: FrameGenHandle, _eval: &FrameGenEvalDesc) -> BackendResult<()> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn framegen_destroy(&self, _handle: FrameGenHandle) {}
        fn reflex_set_sleep_mode(&self, _swapchain: Option<SwapchainHandle>, _low_latency: bool, _boost: bool, _min_interval_us: u32) -> bool {
            false
        }
        fn reflex_sleep(&self, _swapchain: Option<SwapchainHandle>, _frame_id: u64) -> bool {
            false
        }
        fn reflex_set_marker(&self, _swapchain: Option<SwapchainHandle>, _frame_id: u64, _kind: LatencyMarkerKind) -> bool {
            false
        }
    }

    fn cmd(n: u32) -> CmdListHandle {
        CmdListHandle::from_parts(n, 1)
    }

    struct DropFlag(Arc<AtomicUsize>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn t_r2_a_reservation_visible_immediately_in_submitted_values() {
        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        let host = Host::create_with_backend(mock).expect("mock host");

        let gfx_sig = host
            .submit_graphics_tagged(QueueKind::Graphics, &[cmd(1)], false, true, SubmitSource::Main)
            .expect("enqueue gfx");
        assert_eq!(gfx_sig, 1);
        assert_eq!(mock.submitted_values(), [1, 0, 0]);
        assert_eq!(mock.completed_values(), [0, 0, 0]);
        assert_eq!(mock.reserved_count(), 0);

        let copy_sig = host.submit_copy(cmd(2), 1, true).expect("enqueue copy").expect("copy submitted");
        assert_eq!(copy_sig, 1);
        assert_eq!(mock.submitted_values(), [1, 0, 1]);
        assert_eq!(mock.reserved_count(), 0);

        mock.open_gate();
        host.flush_submit_worker();
        assert_eq!(mock.reserved_count(), 2);
        mock.set_fence(host.fence, 1);
        mock.set_fence(host.copy_fence, 1);
        assert_eq!(mock.completed_values(), [1, 0, 1]);
        host.quiesce_for_shutdown();
    }

    #[test]
    fn t_r2_b_enqueue_to_publication_ordering_holds_retired_object_until_serial_completes() {
        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        let host = Host::create_with_backend(mock).expect("mock host");
        let epoch: ReclaimEpoch<DropFlag> = ReclaimEpoch::new();
        let dropped = Arc::new(AtomicUsize::new(0));

        host.submit_graphics_tagged(QueueKind::Graphics, &[cmd(1)], false, true, SubmitSource::Main)
            .expect("enqueue");
        let ticket = epoch.ticket(mock.submitted_values());
        let held = epoch.retire_now(mock.submitted_values(), [DropFlag(Arc::clone(&dropped))]);
        assert!(held.ready.is_empty());
        assert_eq!(dropped.load(Ordering::SeqCst), 0);
        assert!(!Reached::of(&epoch, mock.completed_values()).covers(&ticket));

        let reaped_before_submit = epoch.reap(mock.completed_values());
        assert!(reaped_before_submit.ready.is_empty());
        assert_eq!(dropped.load(Ordering::SeqCst), 0);

        mock.open_gate();
        host.flush_submit_worker();
        assert_eq!(mock.reserved_count(), 1);
        let reaped_before_fence = epoch.reap(mock.completed_values());
        assert!(reaped_before_fence.ready.is_empty());
        assert_eq!(dropped.load(Ordering::SeqCst), 0);

        mock.set_fence(host.fence, 1);
        let completed = mock.completed_values();
        assert_eq!(completed, [1, 0, 0]);
        assert!(Reached::of(&epoch, completed).covers(&ticket));
        let reaped = epoch.reap(completed);
        assert_eq!(reaped.ready.len(), 1);
        drop(reaped.ready);
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
        host.quiesce_for_shutdown();
    }

    #[test]
    fn t_r2_c_worker_failure_cancels_reservation_and_releases_waiting_items_in_order() {
        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        mock.fail_on_signal(2);
        let host = Host::create_with_backend(mock).expect("mock host");
        let epoch: ReclaimEpoch<u32> = ReclaimEpoch::new();

        host.submit_graphics_tagged(QueueKind::Graphics, &[cmd(1)], false, true, SubmitSource::Main)
            .expect("enqueue job 1");
        assert!(epoch.retire_now(mock.submitted_values(), [1]).ready.is_empty());
        host.submit_graphics_tagged(QueueKind::Graphics, &[cmd(2)], false, true, SubmitSource::Main)
            .expect("enqueue job 2");
        assert!(epoch.retire_now(mock.submitted_values(), [2]).ready.is_empty());
        assert_eq!(mock.submitted_values(), [2, 0, 0]);

        mock.open_gate();
        host.flush_submit_worker();
        assert_eq!(mock.reserved_count(), 1);
        assert_eq!(mock.completed_values(), [0, 0, 0]);
        assert!(epoch.reap(mock.completed_values()).ready.is_empty());

        mock.set_fence(host.fence, 1);
        assert_eq!(mock.completed_values(), [2, 0, 0]);
        assert_eq!(epoch.reap(mock.completed_values()).ready, vec![1, 2]);
        assert_eq!(epoch.report().waiting, 0);
        host.quiesce_for_shutdown();

        let mock_first_fail = MockDomainBackend::new([0, 1, 2], true, true);
        mock_first_fail.fail_on_signal(1);
        let host2 = Host::create_with_backend(mock_first_fail).expect("mock host2");
        let epoch2: ReclaimEpoch<u32> = ReclaimEpoch::new();
        host2
            .submit_graphics_tagged(QueueKind::Graphics, &[cmd(10)], false, true, SubmitSource::Main)
            .expect("enqueue failing job");
        assert!(epoch2.retire_now(mock_first_fail.submitted_values(), [10]).ready.is_empty());
        host2.flush_submit_worker();
        assert_eq!(mock_first_fail.completed_values(), [1, 0, 0]);
        assert_eq!(epoch2.reap(mock_first_fail.completed_values()).ready, vec![10]);
        host2.quiesce_for_shutdown();
    }

    #[test]
    fn t_r2_d_coalesced_pair_commits_both_serials_on_one_submit() {
        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        let fence = mock.create_fence(0).unwrap();
        let epoch: ReclaimEpoch<u32> = ReclaimEpoch::new();
        let worker = SubmitWorker::spawn(move |job| {
            let reservations = std::mem::take(&mut job.reservations);
            mock.queue_submit_reserved(reservations, &job.lists, &[], &[(fence, job.signal_value)])
        });

        let r0 = mock.reserve_submit(QueueKind::Graphics).unwrap();
        worker
            .enqueue(QueuedSubmit {
                queue: QueueKind::Graphics,
                lists: vec![cmd(1)],
                wait_timeline: None,
                wait_copy: None,
                signal_value: 1,
                is_copy: false,
                can_coalesce: false,
                reservations: vec![r0],
                live: Vec::new(),
            })
            .unwrap();
        mock.wait_for_entered(1);

        let r1 = mock.reserve_submit(QueueKind::Graphics).unwrap();
        assert_eq!(mock.submitted_values(), [2, 0, 0]);
        assert!(epoch.retire_now(mock.submitted_values(), [101]).ready.is_empty());
        worker
            .enqueue(QueuedSubmit {
                queue: QueueKind::Graphics,
                lists: vec![cmd(2)],
                wait_timeline: None,
                wait_copy: None,
                signal_value: 2,
                is_copy: false,
                can_coalesce: true,
                reservations: vec![r1],
                live: Vec::new(),
            })
            .unwrap();

        let r2 = mock.reserve_submit(QueueKind::Graphics).unwrap();
        assert_eq!(mock.submitted_values(), [3, 0, 0]);
        assert!(epoch.retire_now(mock.submitted_values(), [102]).ready.is_empty());
        worker
            .enqueue(QueuedSubmit {
                queue: QueueKind::Graphics,
                lists: vec![cmd(3)],
                wait_timeline: None,
                wait_copy: None,
                signal_value: 3,
                is_copy: false,
                can_coalesce: true,
                reservations: vec![r2],
                live: Vec::new(),
            })
            .unwrap();

        mock.open_gate();
        worker.flush_all();
        {
            let batches = mock.reserved_batches.lock().unwrap();
            assert_eq!(batches.len(), 2, "compatible pair must coalesce into one submit");
            assert_eq!(batches[0].serials, vec![1]);
            assert_eq!(batches[1].serials, vec![2, 3]);
            assert_eq!(batches[1].tracked, Some((fence, 3)));
        }

        mock.set_fence(fence, 2);
        assert_eq!(mock.completed_values(), [1, 0, 0]);
        assert!(epoch.reap(mock.completed_values()).ready.is_empty());

        mock.set_fence(fence, 3);
        assert_eq!(mock.completed_values(), [3, 0, 0]);
        assert_eq!(epoch.reap(mock.completed_values()).ready, vec![101, 102]);
        worker.shutdown();
    }

    #[test]
    fn t_r2_e_aliased_compute_reserves_on_graphics_line_matching_completed_values() {
        let mock = MockDomainBackend::new([0, 0, 2], false, true);
        let host = Host::create_with_backend(mock).expect("mock host");
        let epoch: ReclaimEpoch<u32> = ReclaimEpoch::new();

        host.submit_graphics_tagged(QueueKind::Graphics, &[cmd(1)], false, true, SubmitSource::Main)
            .expect("enqueue gfx");
        assert_eq!(mock.submitted_values(), [1, 1, 0]);

        host.submit_graphics_tagged(QueueKind::Compute, &[cmd(2)], false, false, SubmitSource::Main)
            .expect("enqueue aliased compute");
        assert_eq!(mock.submitted_values(), [2, 2, 0]);
        assert!(epoch.retire_now(mock.submitted_values(), [77]).ready.is_empty());

        mock.open_gate();
        host.flush_submit_worker();
        {
            let batches = mock.reserved_batches.lock().unwrap();
            assert_eq!(batches.len(), 2);
            assert_eq!((batches[0].queue, &batches[0].serials[..]), (QueueKind::Graphics, &[1][..]));
            assert_eq!((batches[1].queue, &batches[1].serials[..]), (QueueKind::Compute, &[2][..]));
        }

        mock.set_fence(host.fence, 1);
        assert_eq!(mock.completed_values(), [1, 1, 0]);
        assert!(epoch.reap(mock.completed_values()).ready.is_empty());

        mock.set_fence(host.fence, 2);
        assert_eq!(mock.completed_values(), [2, 2, 0]);
        assert_eq!(epoch.reap(mock.completed_values()).ready, vec![77]);
        host.quiesce_for_shutdown();
    }

    #[test]
    fn t_r2_f_shutdown_with_queued_jobs_cancels_pending_reservations_and_releases_everything() {
        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host")));
        let epoch: ReclaimEpoch<u32> = ReclaimEpoch::new();

        host.submit_graphics_tagged(QueueKind::Graphics, &[cmd(1)], false, true, SubmitSource::Main)
            .expect("enqueue job 1");
        assert!(epoch.retire_now(mock.submitted_values(), [1]).ready.is_empty());
        mock.wait_for_entered(1);

        host.submit_graphics_tagged(QueueKind::Graphics, &[cmd(2)], false, true, SubmitSource::Main)
            .expect("enqueue job 2");
        assert!(epoch.retire_now(mock.submitted_values(), [2]).ready.is_empty());
        host.submit_graphics_tagged(QueueKind::Graphics, &[cmd(3)], false, true, SubmitSource::Main)
            .expect("enqueue job 3");
        assert!(epoch.retire_now(mock.submitted_values(), [3]).ready.is_empty());
        assert_eq!(mock.submitted_values(), [3, 0, 0]);

        let shutdown_thread = std::thread::spawn(move || host.quiesce_for_shutdown());
        while mock.book.lines[0]
            .lock()
            .unwrap()
            .batches
            .iter()
            .filter(|b| b.state == MockBatchState::Reached)
            .count()
            < 2
        {
            std::thread::yield_now();
        }
        mock.open_gate();
        shutdown_thread.join().expect("shutdown thread");

        assert_eq!(mock.reserved_count(), 1, "queued jobs 2 and 3 must be dropped and cancelled on shutdown");
        assert_eq!(mock.completed_values(), [0, 0, 0], "in-flight job 1 has not signaled fence yet");

        mock.set_fence(host.fence, 1);
        assert_eq!(mock.completed_values(), [3, 0, 0]);
        assert_eq!(epoch.reap(mock.completed_values()).ready, vec![1, 2, 3]);
        assert_eq!(epoch.report().waiting, 0);
    }

    #[test]
    fn t_r2_f_shutdown_drains_and_cancels_unstarted_queued_jobs_without_executing_them() {
        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        let fence = mock.create_fence(0).unwrap();
        let epoch: ReclaimEpoch<u32> = ReclaimEpoch::new();
        let worker = Arc::new(SubmitWorker::spawn(move |job| {
            let reservations = std::mem::take(&mut job.reservations);
            mock.queue_submit_reserved(reservations, &job.lists, &[], &[(fence, job.signal_value)])
        }));

        let r1 = mock.reserve_submit(QueueKind::Graphics).unwrap();
        worker
            .enqueue(QueuedSubmit {
                queue: QueueKind::Graphics,
                lists: vec![cmd(1)],
                wait_timeline: None,
                wait_copy: None,
                signal_value: 1,
                is_copy: false,
                can_coalesce: false,
                reservations: vec![r1],
                live: Vec::new(),
            })
            .unwrap();
        assert!(epoch.retire_now(mock.submitted_values(), [1]).ready.is_empty());
        mock.wait_for_entered(1);

        let r2 = mock.reserve_submit(QueueKind::Graphics).unwrap();
        worker
            .enqueue(QueuedSubmit {
                queue: QueueKind::Graphics,
                lists: vec![cmd(2)],
                wait_timeline: Some(1),
                wait_copy: None,
                signal_value: 2,
                is_copy: false,
                can_coalesce: false,
                reservations: vec![r2],
                live: Vec::new(),
            })
            .unwrap();
        assert!(epoch.retire_now(mock.submitted_values(), [2]).ready.is_empty());

        let r3 = mock.reserve_submit(QueueKind::Graphics).unwrap();
        worker
            .enqueue(QueuedSubmit {
                queue: QueueKind::Graphics,
                lists: vec![cmd(3)],
                wait_timeline: Some(2),
                wait_copy: None,
                signal_value: 3,
                is_copy: false,
                can_coalesce: false,
                reservations: vec![r3],
                live: Vec::new(),
            })
            .unwrap();
        assert!(epoch.retire_now(mock.submitted_values(), [3]).ready.is_empty());
        assert_eq!(mock.submitted_values(), [3, 0, 0]);

        let worker_s = Arc::clone(&worker);
        let shutdown_thread = std::thread::spawn(move || worker_s.shutdown());
        while mock.book.lines[0].lock().unwrap().batches.iter().filter(|b| b.state == MockBatchState::Reached).count() < 2 {
            std::thread::yield_now();
        }
        mock.open_gate();
        shutdown_thread.join().expect("shutdown thread");

        assert_eq!(mock.reserved_count(), 1, "queued jobs 2 and 3 must be dropped and cancelled on shutdown");
        mock.set_fence(fence, 1);
        assert_eq!(mock.completed_values(), [3, 0, 0]);
        assert_eq!(epoch.reap(mock.completed_values()).ready, vec![1, 2, 3]);
        assert_eq!(epoch.report().waiting, 0);
    }

    #[test]
    fn t_r2_g_device_lost_completes_everything_and_releases_all_waiting_items() {
        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        let host = Host::create_with_backend(mock).expect("mock host");
        let epoch: ReclaimEpoch<u32> = ReclaimEpoch::new();

        host.submit_graphics_tagged(QueueKind::Graphics, &[cmd(1)], false, true, SubmitSource::Main)
            .expect("enqueue gfx 1");
        host.submit_graphics_tagged(QueueKind::Graphics, &[cmd(2)], false, true, SubmitSource::Main)
            .expect("enqueue gfx 2");
        host.submit_copy(cmd(3), 1, true).expect("enqueue copy").expect("copy submitted");
        assert_eq!(mock.submitted_values(), [2, 0, 1]);

        assert!(epoch.retire_now(mock.submitted_values(), [10, 20, 30]).ready.is_empty());
        assert_eq!(mock.completed_values(), [0, 0, 0]);
        assert!(epoch.reap(mock.completed_values()).ready.is_empty());

        mock.set_device_lost();
        assert_eq!(mock.completed_values(), [2, 0, 1]);
        assert_eq!(epoch.reap(mock.completed_values()).ready, vec![10, 20, 30]);
        assert_eq!(epoch.report().waiting, 0);

        mock.open_gate();
        host.quiesce_for_shutdown();
    }

    #[test]
    fn unsupported_reserve_submit_disables_async_and_uses_sync_submit() {
        let mock = MockDomainBackend::new([0, 1, 2], true, false);
        let host = Host::create_with_backend(mock).expect("mock host");

        host.submit_graphics_tagged(QueueKind::Graphics, &[cmd(1)], false, true, SubmitSource::Main)
            .expect("sync gfx 1");
        host.submit_graphics_tagged(QueueKind::Graphics, &[cmd(2)], false, true, SubmitSource::Main)
            .expect("sync gfx 2");
        host.submit_copy(cmd(3), 1, true).expect("sync copy").expect("copy submitted");

        assert_eq!(mock.reserved_count(), 0);
        assert_eq!(mock.sync_submits.load(Ordering::SeqCst), 3);
        assert_eq!(mock.submitted_values(), [2, 0, 1]);
        host.quiesce_for_shutdown();
    }

    #[test]
    fn rejected_async_submit_retires_in_flight_submit_and_fires_release_callbacks_in_order() {
        // A lost device or a reaper closes whatever capture session is open.
        let _capture = crate::cardzones::veprof_test_lock();
        use super::{InFlightSubmit, OwnedBuffer};
        use vesuvite_gpu_abi::RecordingRetain;
        use std::time::Duration;

        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        mock.fail_on_signal(2);
        let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host")));
        host.set_test_skip_terminal_latch(true);
        host.ensure_reaper_started();

        let mut src1 = Box::new([0xAAu8; 256]);
        let mut src2 = Box::new([0xBBu8; 256]);
        let mut dst1 = Box::new([0x11u8; 16]);
        let mut dst2 = Box::new([0x55u8; 16]);
        let rb1 = BufferId::from_parts(901, 1);
        let rb2 = BufferId::from_parts(902, 1);
        mock.map_buffer(rb1, src1.as_mut_ptr());
        mock.map_buffer(rb2, src2.as_mut_ptr());

        let order = Arc::new((Mutex::new(Vec::<u32>::new()), Condvar::new()));
        let arc1 = Arc::new(101u64);
        let arc2 = Arc::new(202u64);

        let s1 = host
            .submit_as_after(QueueKind::Graphics, &[cmd(1)], SubmitSource::Main, 0)
            .expect("enqueue flight 1");
        assert_eq!((s1.fence_val, s1.line, s1.serial), (1, 0, 1));
        let mut f1 = InFlightSubmit {
            fence_val: s1.fence_val,
            line: s1.line,
            serial: s1.serial,
            submission: 1,
            backs: vec![(OwnedBuffer::new(rb1), dst1.as_mut_ptr() as usize, super::BackRows::lines(16, 1, 16))],
            ..InFlightSubmit::default()
        };
        {
            let mut rec = RecordingRetain::new();
            rec.retain(&arc1);
            let ord = Arc::clone(&order);
            rec.on_release(move || {
                let (mu, cv) = &*ord;
                mu.lock().unwrap().push(1);
                cv.notify_all();
            });
            f1.retain(rec.flight_ref());
            rec.reset();
        }

        let s2 = host
            .submit_as_after(QueueKind::Graphics, &[cmd(2)], SubmitSource::Main, 0)
            .expect("enqueue flight 2");
        assert_eq!((s2.fence_val, s2.line, s2.serial), (2, 0, 2));
        let mut f2 = InFlightSubmit {
            fence_val: s2.fence_val,
            line: s2.line,
            serial: s2.serial,
            submission: 2,
            backs: vec![(OwnedBuffer::new(rb2), dst2.as_mut_ptr() as usize, super::BackRows::lines(16, 1, 16))],
            ..InFlightSubmit::default()
        };
        {
            let mut rec = RecordingRetain::new();
            rec.retain(&arc2);
            let ord = Arc::clone(&order);
            rec.on_release(move || {
                let (mu, cv) = &*ord;
                mu.lock().unwrap().push(2);
                cv.notify_all();
            });
            f2.retain(rec.flight_ref());
            rec.reset();
        }

        {
            let mut q = host.in_flight.lock().unwrap();
            q.entries.push_back(f1);
            q.entries.push_back(f2);
        }
        host.in_flight_notify.notify_all();

        mock.open_gate();
        assert!(host.flush_submit_gfx_upto(1).is_ok());
        assert!(matches!(host.flush_submit_gfx_upto(2), Err(BackendError::Other(_))));

        host.reap_in_flight();
        assert!(order.0.lock().unwrap().is_empty(), "rejected flight 2 must wait behind accepted flight 1");
        assert_eq!(Arc::strong_count(&arc1), 2);
        assert_eq!(Arc::strong_count(&arc2), 2);

        mock.set_fence(host.fence, 1);
        host.in_flight_notify.notify_all();
        {
            let (mu, cv) = &*order;
            let guard = mu.lock().unwrap();
            let (guard, timeout) = cv.wait_timeout_while(guard, Duration::from_secs(5), |v| v.len() < 2).unwrap();
            assert!(!timeout.timed_out(), "reaper must drain accepted flight 1 and rejected flight 2 in order");
            assert_eq!(*guard, vec![1, 2]);
        }
        assert!(host.in_flight.lock().unwrap().entries.is_empty());
        assert_eq!(Arc::strong_count(&arc1), 1);
        assert_eq!(Arc::strong_count(&arc2), 1);
        assert_eq!(&*dst1, &[0xAAu8; 16], "accepted flight 1 readback must land");
        assert_eq!(&*dst2, &[0x55u8; 16], "rejected flight 2 must not land unexecuted GPU readback");
        host.quiesce_for_shutdown();

        let mock2 = MockDomainBackend::new([0, 1, 2], false, true);
        mock2.fail_on_signal(1);
        let host2: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock2).expect("mock host2")));
        host2.set_test_skip_terminal_latch(true);
        host2.ensure_reaper_started();

        let mut src_fail = Box::new([0xCCu8; 256]);
        let mut dst_fail = Box::new([0x33u8; 16]);
        let rb_fail = BufferId::from_parts(903, 1);
        mock2.map_buffer(rb_fail, src_fail.as_mut_ptr());

        let arc_fail = Arc::new(303u64);
        let done_fail = Arc::new((Mutex::new(false), Condvar::new()));
        let sf = host2
            .submit_as_after(QueueKind::Graphics, &[cmd(10)], SubmitSource::Main, 0)
            .expect("enqueue failing flight 1");
        assert_eq!((sf.fence_val, sf.line, sf.serial), (1, 0, 1));
        let mut ff = InFlightSubmit {
            fence_val: sf.fence_val,
            line: sf.line,
            serial: sf.serial,
            submission: 1,
            backs: vec![(OwnedBuffer::new(rb_fail), dst_fail.as_mut_ptr() as usize, super::BackRows::lines(16, 1, 16))],
            ..InFlightSubmit::default()
        };
        {
            let mut rec = RecordingRetain::new();
            rec.retain(&arc_fail);
            let done = Arc::clone(&done_fail);
            rec.on_release(move || {
                let (mu, cv) = &*done;
                *mu.lock().unwrap() = true;
                cv.notify_all();
            });
            ff.retain(rec.flight_ref());
            rec.reset();
        }
        host2.in_flight.lock().unwrap().entries.push_back(ff);
        host2.in_flight_notify.notify_all();

        mock2.open_gate();
        {
            let (mu, cv) = &*done_fail;
            let guard = mu.lock().unwrap();
            let (guard, timeout) = cv.wait_timeout_while(guard, Duration::from_secs(5), |d| !*d).unwrap();
            assert!(!timeout.timed_out(), "reaper must drain rejected flight 1 without fence signal");
            assert!(*guard);
        }
        assert_eq!(mock2.fence_completed_value(host2.fence), 0);
        assert!(host2.in_flight.lock().unwrap().entries.is_empty());
        assert_eq!(Arc::strong_count(&arc_fail), 1);
        assert_eq!(&*dst_fail, &[0x33u8; 16], "rejected flight 1 must not land unexecuted GPU readback");
        host2.quiesce_for_shutdown();
    }

    #[test]
    fn submit_worker_panic_clears_busy_cancels_queued_reservations_and_wakes_waiters() {
        use std::time::Duration;

        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        let notify_hits = Arc::new(AtomicUsize::new(0));
        let notify_w = Arc::clone(&notify_hits);
        let entered = Arc::new((Mutex::new(false), Condvar::new()));
        let entered_w = Arc::clone(&entered);
        let release_panic = Arc::new((Mutex::new(false), Condvar::new()));
        let release_w = Arc::clone(&release_panic);

        let worker = Arc::new(SubmitWorker::spawn_with_base_and_notify(
            0,
            0,
            move |_job, _accept| {
                {
                    let (mu, cv) = &*entered_w;
                    *mu.lock().unwrap() = true;
                    cv.notify_all();
                }
                {
                    let (mu, cv) = &*release_w;
                    let mut go = mu.lock().unwrap();
                    while !*go {
                        go = cv.wait(go).unwrap();
                    }
                }
                panic!("simulated worker panic");
            },
            move || {
                notify_w.fetch_add(1, Ordering::SeqCst);
            },
        ));

        let r1 = mock.reserve_submit(QueueKind::Graphics).unwrap();
        worker
            .enqueue(QueuedSubmit {
                queue: QueueKind::Graphics,
                lists: vec![cmd(1)],
                wait_timeline: None,
                wait_copy: None,
                signal_value: 1,
                is_copy: false,
                can_coalesce: false,
                reservations: vec![r1],
                live: Vec::new(),
            })
            .unwrap();
        {
            let (mu, cv) = &*entered;
            let mut inside = mu.lock().unwrap();
            while !*inside {
                inside = cv.wait(inside).unwrap();
            }
        }

        let r2 = mock.reserve_submit(QueueKind::Graphics).unwrap();
        worker
            .enqueue(QueuedSubmit {
                queue: QueueKind::Graphics,
                lists: vec![cmd(2)],
                wait_timeline: Some(1),
                wait_copy: None,
                signal_value: 2,
                is_copy: false,
                can_coalesce: false,
                reservations: vec![r2],
                live: Vec::new(),
            })
            .unwrap();
        let r3 = mock.reserve_submit(QueueKind::Graphics).unwrap();
        worker
            .enqueue(QueuedSubmit {
                queue: QueueKind::Graphics,
                lists: vec![cmd(3)],
                wait_timeline: Some(2),
                wait_copy: None,
                signal_value: 3,
                is_copy: false,
                can_coalesce: false,
                reservations: vec![r3],
                live: Vec::new(),
            })
            .unwrap();
        assert_eq!(mock.submitted_values(), [3, 0, 0]);
        assert_eq!(mock.completed_values(), [0, 0, 0]);

        let w_flush = Arc::clone(&worker);
        let flush_all_done = Arc::new((Mutex::new(false), Condvar::new()));
        let flush_all_sig = Arc::clone(&flush_all_done);
        let flush_all_thread = std::thread::spawn(move || {
            w_flush.flush_all();
            let (mu, cv) = &*flush_all_sig;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        });

        let w_upto = Arc::clone(&worker);
        let flush_upto_thread = std::thread::spawn(move || w_upto.flush_gfx_upto(3));

        {
            let (mu, cv) = &*release_panic;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }

        {
            let (mu, cv) = &*flush_all_done;
            let guard = mu.lock().unwrap();
            let (guard, timeout) = cv.wait_timeout_while(guard, Duration::from_secs(5), |done| !*done).unwrap();
            assert!(!timeout.timed_out(), "flush_all must wake after worker panic");
            assert!(*guard);
        }
        flush_all_thread.join().expect("flush_all thread");
        let upto_res = flush_upto_thread.join().expect("flush_upto thread");
        assert!(matches!(upto_res, Err(BackendError::Other(_))));
        assert_eq!(mock.completed_values(), [3, 0, 0], "all reservations must cancel on worker panic");
        assert!(notify_hits.load(Ordering::SeqCst) >= 1, "worker panic must notify error listener");
        assert!(
            worker
                .enqueue(QueuedSubmit {
                    queue: QueueKind::Graphics,
                    lists: vec![cmd(4)],
                    wait_timeline: Some(3),
                    wait_copy: None,
                    signal_value: 4,
                    is_copy: false,
                    can_coalesce: false,
                    reservations: Vec::new(),
                    live: Vec::new(),
                })
                .is_err()
        );
        worker.shutdown();
    }

    #[test]
    fn mixed_queue_rejected_gfx_waits_for_in_flight_copy_before_retiring_helper_and_uploads() {
        // A lost device or a reaper closes whatever capture session is open.
        let _capture = crate::cardzones::veprof_test_lock();
        use super::{InFlightSubmit, OwnedBuffer};
        use vesuvite_gpu_abi::RecordingRetain;
        use std::time::Duration;

        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host")));
        host.set_test_skip_terminal_latch(true);
        mock.fail_on_fence_signal(host.fence, 1);
        host.ensure_reaper_started();

        let copy_cmd = cmd(501);
        let copy_val = host
            .submit_copy(copy_cmd, 1, true)
            .expect("enqueue copy")
            .expect("copy submitted");
        let copy_sub = host.take_copy_submit(copy_val);
        assert_eq!((copy_sub.fence_val, copy_sub.line, copy_sub.serial), (1, 2, 1));

        let gfx_sub = host
            .submit_as_after(QueueKind::Graphics, &[cmd(502)], SubmitSource::Main, 0)
            .expect("enqueue gfx");
        assert_eq!((gfx_sub.fence_val, gfx_sub.line, gfx_sub.serial), (1, 0, 1));

        let mut src = Box::new([0xDDu8; 256]);
        let mut dst = Box::new([0x44u8; 16]);
        let rb = BufferId::from_parts(950, 1);
        mock.map_buffer(rb, src.as_mut_ptr());

        let upload_arc = Arc::new(700u64);
        let released = Arc::new((Mutex::new(false), Condvar::new()));
        let mut flight = InFlightSubmit {
            fence_val: gfx_sub.fence_val,
            line: gfx_sub.line,
            serial: gfx_sub.serial,
            copy_fence_value: copy_sub.fence_val,
            copy_line: copy_sub.line,
            copy_serial: copy_sub.serial,
            submission: 1,
            copy_cmd: Some(copy_cmd),
            backs: vec![(OwnedBuffer::new(rb), dst.as_mut_ptr() as usize, super::BackRows::lines(16, 1, 16))],
            ..InFlightSubmit::default()
        };
        {
            let mut rec = RecordingRetain::new();
            rec.retain(&upload_arc);
            let rel = Arc::clone(&released);
            rec.on_release(move || {
                let (mu, cv) = &*rel;
                *mu.lock().unwrap() = true;
                cv.notify_all();
            });
            flight.retain(rec.flight_ref());
            rec.reset();
        }
        assert!(host.publish_in_flight(flight));

        mock.open_gate();
        assert!(host.flush_submit_copy_upto(1).is_ok());
        assert!(matches!(host.flush_submit_gfx_upto(1), Err(BackendError::Other(_))));
        assert_eq!(mock.completed_values(), [1, 0, 0]);

        host.reap_in_flight();
        assert_eq!(host.in_flight.lock().unwrap().entries.len(), 1, "flight must wait for running copy upload");
        assert!(host.helper_pool.lock().unwrap().take(QueueKind::Copy).is_none(), "copy_cmd must not return early");
        assert_eq!(Arc::strong_count(&upload_arc), 2, "upload FlightRef must stay alive while copy runs");
        assert!(!*released.0.lock().unwrap());

        mock.set_fence(host.copy_fence, 1);
        {
            let (mu, cv) = &*released;
            let guard = mu.lock().unwrap();
            let (guard, timeout) = cv.wait_timeout_while(guard, Duration::from_secs(5), |done| !*done).unwrap();
            assert!(!timeout.timed_out(), "reaper must retire mixed-queue flight once copy serial completes");
            assert!(*guard);
        }
        assert!(host.in_flight.lock().unwrap().entries.is_empty());
        assert_eq!(host.helper_pool.lock().unwrap().take(QueueKind::Copy), Some(copy_cmd));
        assert_eq!(Arc::strong_count(&upload_arc), 1);
        assert_eq!(&*dst, &[0x44u8; 16], "rejected gfx submit must not land unexecuted readback");
        host.quiesce_for_shutdown();
    }

    #[test]
    fn rejected_staged_async_submits_drain_retired_cmd_lists_without_stranding() {
        // A lost device or a reaper closes whatever capture session is open.
        let _capture = crate::cardzones::veprof_test_lock();
        use super::StagedGfx;
        use std::time::Duration;

        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host")));
        host.set_test_skip_terminal_latch(true);
        mock.fail_on_fence_signal(host.fence, 1);
        host.ensure_reaper_started();

        let dropped = Arc::new(AtomicUsize::new(0));
        let make_batch = |c: u32, d: &Arc<AtomicUsize>| {
            let staged = StagedGfx::new();
            staged.push_held(cmd(c), vec![Box::new(DropFlag(Arc::clone(d)))]);
            staged.take_held()
        };
        let v1 = host.submit_closed_async(make_batch(601, &dropped)).expect("enqueue staged 1");
        let v2 = host.submit_closed_async(make_batch(602, &dropped)).expect("enqueue staged 2");
        assert_eq!((v1, v2), (1, 2));
        assert_eq!(host.in_flight.lock().unwrap().staged_retiring.len(), 2);

        mock.open_gate();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while dropped.load(Ordering::SeqCst) < 2 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(dropped.load(Ordering::SeqCst), 2, "rejected staged batches must release owners");
        assert!(host.in_flight.lock().unwrap().staged_retiring.is_empty());
        assert!(host.retired_cmd_lists.lock().unwrap().entries.is_empty());
        assert!(!host.has_pending_retired());
        assert_eq!(mock.fence_completed_value(host.fence), 0);
        host.quiesce_for_shutdown();

        let mock2 = MockDomainBackend::new([0, 1, 2], false, true);
        let host2: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock2).expect("mock host2")));
        host2.set_test_skip_terminal_latch(true);
        mock2.fail_on_fence_signal(host2.fence, 2);

        let dropped2 = Arc::new(AtomicUsize::new(0));
        assert_eq!(host2.submit_closed_async(make_batch(611, &dropped2)).expect("enqueue staged 1"), 1);
        assert_eq!(host2.submit_closed_async(make_batch(612, &dropped2)).expect("enqueue staged 2"), 2);
        assert_eq!(host2.submit_closed_async(make_batch(613, &dropped2)).expect("enqueue staged 3"), 3);

        mock2.open_gate();
        assert!(host2.flush_submit_gfx_upto(1).is_ok());
        assert!(matches!(host2.flush_submit_gfx_upto(2), Err(BackendError::Other(_))));

        host2.reap_in_flight();
        assert_eq!(host2.in_flight.lock().unwrap().staged_retiring.len(), 3, "must wait for accepted batch 1");
        assert_eq!(dropped2.load(Ordering::SeqCst), 0);

        mock2.set_fence(host2.fence, 1);
        // The worker rejects batch 3 on its own time.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while (!host2.in_flight.lock().unwrap().staged_retiring.is_empty() || host2.has_pending_retired()) && std::time::Instant::now() < deadline {
            host2.reap_in_flight();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(host2.in_flight.lock().unwrap().staged_retiring.is_empty());
        assert!(host2.retired_cmd_lists.lock().unwrap().entries.is_empty());
        assert!(!host2.has_pending_retired());
        assert_eq!(dropped2.load(Ordering::SeqCst), 3, "accepted and following rejected batches must all drain");
        host2.quiesce_for_shutdown();
    }

    #[test]
    fn rejected_standalone_copy_submits_drain_retired_copy_cmd_lists_without_stranding() {
        // A lost device or a reaper closes whatever capture session is open.
        let _capture = crate::cardzones::veprof_test_lock();
        use super::OwnedBuffer;
        use std::time::Duration;

        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host")));
        host.set_test_skip_terminal_latch(true);
        mock.fail_on_fence_signal(host.copy_fence, 1);
        host.ensure_reaper_started();

        let c1 = cmd(701);
        let c2 = cmd(702);
        let s1 = host.submit_copy_tracked(c1, 1, true).expect("enqueue copy 1").expect("copy 1");
        host.retire_copy_cmd_tracked(s1, c1, vec![OwnedBuffer::new(BufferId::from_parts(801, 1))]);
        let s2 = host.submit_copy_tracked(c2, 1, true).expect("enqueue copy 2").expect("copy 2");
        host.retire_copy_cmd_tracked(s2, c2, vec![OwnedBuffer::new(BufferId::from_parts(802, 1))]);
        assert_eq!(host.retired_copy_cmd_lists.lock().unwrap().entries.len(), 2);

        mock.open_gate();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while host.has_pending_retired() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(host.retired_copy_cmd_lists.lock().unwrap().entries.is_empty(), "rejected copies must drain");
        assert!(!host.has_pending_retired());
        assert_eq!(mock.fence_completed_value(host.copy_fence), 0);
        let mut returned = Vec::new();
        while let Some(h) = host.helper_pool.lock().unwrap().take(QueueKind::Copy) {
            returned.push(h);
        }
        assert_eq!(returned.len(), 2);
        host.quiesce_for_shutdown();

        let mock2 = MockDomainBackend::new([0, 1, 2], false, true);
        let host2: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock2).expect("mock host2")));
        mock2.fail_on_fence_signal(host2.copy_fence, 2);

        let ca = cmd(711);
        let cb = cmd(712);
        let cc = cmd(713);
        let sa = host2.submit_copy_tracked(ca, 1, true).expect("enqueue copy a").expect("copy a");
        host2.retire_copy_cmd_tracked(sa, ca, vec![OwnedBuffer::new(BufferId::from_parts(811, 1))]);
        let sb = host2.submit_copy_tracked(cb, 1, true).expect("enqueue copy b").expect("copy b");
        host2.retire_copy_cmd_tracked(sb, cb, vec![OwnedBuffer::new(BufferId::from_parts(812, 1))]);
        let sc = host2.submit_copy_tracked(cc, 1, true).expect("enqueue copy c").expect("copy c");
        host2.retire_copy_cmd_tracked(sc, cc, vec![OwnedBuffer::new(BufferId::from_parts(813, 1))]);

        mock2.open_gate();
        assert!(host2.flush_submit_copy_upto(1).is_ok());
        assert!(matches!(host2.flush_submit_copy_upto(2), Err(BackendError::Other(_))));

        host2.sweep_retired();
        assert_eq!(host2.retired_copy_cmd_lists.lock().unwrap().entries.len(), 3, "must wait for accepted copy 1");

        mock2.set_fence(host2.copy_fence, 1);
        // The worker rejects copy c on its own time.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while host2.has_pending_retired() && std::time::Instant::now() < deadline {
            host2.sweep_retired();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(host2.retired_copy_cmd_lists.lock().unwrap().entries.is_empty());
        assert!(!host2.has_pending_retired());
        host2.quiesce_for_shutdown();
    }

    #[test]
    fn submit_worker_panic_after_vulkan_acceptance_preserves_active_batch_and_cancels_queued() {
        use super::{InFlightSubmit, OwnedBuffer};
        use vesuvite_gpu_abi::RecordingRetain;

        let mock = MockDomainBackend::new([0, 1, 2], true, true);
        let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host")));
        host.set_test_skip_terminal_latch(true);
        let accepted_entered = Arc::new((Mutex::new(false), Condvar::new()));
        let accepted_entered_w = Arc::clone(&accepted_entered);
        let release_panic = Arc::new((Mutex::new(false), Condvar::new()));
        let release_panic_w = Arc::clone(&release_panic);
        mock.set_after_accept_hook(move || {
            {
                let (mu, cv) = &*accepted_entered_w;
                *mu.lock().unwrap() = true;
                cv.notify_all();
            }
            {
                let (mu, cv) = &*release_panic_w;
                let mut go = mu.lock().unwrap();
                while !*go {
                    go = cv.wait(go).unwrap();
                }
            }
            panic!("simulated backend post-commit unwind before return");
        });
        let _ = host.get_or_start_submit_worker();

        let mut src1 = Box::new([0xAAu8; 256]);
        let mut src2 = Box::new([0xBBu8; 256]);
        let mut src3 = Box::new([0xCCu8; 256]);
        let mut dst1 = Box::new([0x11u8; 16]);
        let mut dst2 = Box::new([0x22u8; 16]);
        let mut dst3 = Box::new([0x33u8; 16]);
        let rb1 = BufferId::from_parts(961, 1);
        let rb2 = BufferId::from_parts(962, 1);
        let rb3 = BufferId::from_parts(963, 1);
        mock.map_buffer(rb1, src1.as_mut_ptr());
        mock.map_buffer(rb2, src2.as_mut_ptr());
        mock.map_buffer(rb3, src3.as_mut_ptr());

        let arc1 = Arc::new(1u64);
        let arc2 = Arc::new(2u64);
        let arc3 = Arc::new(3u64);

        let s1 = host.submit_as_after(QueueKind::Graphics, &[cmd(801)], SubmitSource::Main, 0).expect("enqueue 1");
        {
            let (mu, cv) = &*accepted_entered;
            let mut inside = mu.lock().unwrap();
            while !*inside {
                inside = cv.wait(inside).unwrap();
            }
        }
        let s2 = host.submit_as_after(QueueKind::Graphics, &[cmd(802)], SubmitSource::Main, 0).expect("enqueue 2");
        let s3 = host.submit_as_after(QueueKind::Graphics, &[cmd(803)], SubmitSource::Main, 0).expect("enqueue 3");

        for (sub, idx, rb, dst, arc) in [
            (s1, 1u64, rb1, dst1.as_mut_ptr() as usize, &arc1),
            (s2, 2u64, rb2, dst2.as_mut_ptr() as usize, &arc2),
            (s3, 3u64, rb3, dst3.as_mut_ptr() as usize, &arc3),
        ] {
            let mut flight = InFlightSubmit {
                fence_val: sub.fence_val,
                line: sub.line,
                serial: sub.serial,
                submission: idx,
                backs: vec![(OwnedBuffer::new(rb), dst, super::BackRows::lines(16, 1, 16))],
                ..InFlightSubmit::default()
            };
            let mut rec = RecordingRetain::new();
            rec.retain(arc);
            flight.retain(rec.flight_ref());
            rec.reset();
            assert!(host.publish_in_flight(flight));
        }

        {
            let (mu, cv) = &*release_panic;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        host.flush_submit_worker();

        assert!(host.flush_submit_gfx_upto(1).is_ok(), "accepted active batch must stay Ok across unwind");
        assert!(matches!(host.flush_submit_gfx_upto(2), Err(BackendError::Other(_))));
        assert!(matches!(host.flush_submit_gfx_upto(3), Err(BackendError::Other(_))));
        assert_eq!(host.submit_worker_domain_state().gfx.failed_from, 2);

        host.reap_in_flight();
        assert_eq!(host.in_flight.lock().unwrap().entries.len(), 3, "must wait for accepted batch 1 GPU fence");
        assert_eq!(Arc::strong_count(&arc1), 2);
        assert_eq!(Arc::strong_count(&arc2), 2);
        assert_eq!(Arc::strong_count(&arc3), 2);

        mock.set_fence(host.fence, 1);
        host.reap_in_flight();
        assert!(host.in_flight.lock().unwrap().entries.is_empty());
        assert_eq!(Arc::strong_count(&arc1), 1);
        assert_eq!(Arc::strong_count(&arc2), 1);
        assert_eq!(Arc::strong_count(&arc3), 1);
        assert_eq!(&*dst1, &[0xAAu8; 16], "accepted batch 1 readback must land despite post-submit unwind");
        assert_eq!(&*dst2, &[0x22u8; 16], "cancelled batch 2 must not land unexecuted readback");
        assert_eq!(&*dst3, &[0x33u8; 16], "cancelled batch 3 must not land unexecuted readback");
        host.quiesce_for_shutdown();
    }

    static STARTED_TEST_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

    fn make_test_texture(id: u32, layout: u32) -> Arc<crate::resource::HostTexture> {
        crate::resource::HostTexture::test_with_shape(
            ImageId::from_parts(id, 1),
            vesuvite_gpu_abi::ImageShape {
                mips: 1,
                layers: 1,
                guest_planes: 1,
                host_aspects: vesuvite_gpu_abi::HostAspects::Color,
                split_ds_layouts: true,
            },
            layout,
        )
    }

    #[test]
    fn t4a_2_failed_submit_leaves_committed_journal_unchanged() {
        use super::{ExecBatch, HostList, Sender};

        let _started_guard = STARTED_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let mock = MockDomainBackend::new([0, 1, 2], true, false);
        mock.fail_on_signal(1);
        let host = Host::create_with_backend(mock).expect("mock host");
        let tex = make_test_texture(2001, crate::barriers::LAYOUT_COMMON);
        let list = HostList::new(cmd(2001));
        list.stated(&tex, crate::barriers::WHOLE, 2, true);

        let before_overlap = crate::resource::LAYOUT_TXN_OVERLAP.get();
        let res = host.execute_inner(ExecBatch::Borrowed(&[&list]), 0, crate::queues::GRAPHICS, Sender::Title);
        assert!(res.is_ok());
        assert_eq!(mock.sync_submits.load(Ordering::SeqCst), 1, "mock backend must receive the failing submit");
        assert_eq!(mock.failed_submits.load(Ordering::SeqCst), 1, "mock backend must return Err on the failing submit");
        assert!(mock.submit_log.lock().unwrap().is_empty(), "failing submit must not succeed");
        assert_eq!(tex.committed_snapshot(), vec![crate::barriers::LAYOUT_COMMON]);
        assert_eq!(tex.layouts(), vec![(crate::barriers::WHOLE, crate::barriers::LAYOUT_COMMON)]);
        assert_eq!(crate::resource::LAYOUT_TXN_OVERLAP.get(), before_overlap);
        host.quiesce_for_shutdown();
    }

    #[test]
    fn t4a_3_per_list_commits_accepted_prefix_and_stages_repeated_list_twice() {
        use super::{HostList, InFlightSubmit, SideSendBatch, SubmissionPhases, stage_ordered_runs};

        let mock = MockDomainBackend::new([0, 1, 2], true, false);
        mock.set_auto_signal_sync(true);
        mock.fail_on_signal(3);
        let host = Host::create_with_backend(mock).expect("mock host");

        let tex_side = make_test_texture(3001, crate::barriers::LAYOUT_COMMON);
        let tex_run1 = make_test_texture(3002, crate::barriers::LAYOUT_COMMON);
        let tex_run2 = make_test_texture(3003, crate::barriers::LAYOUT_COMMON);
        let tex_behind = make_test_texture(3004, crate::barriers::LAYOUT_UNDEFINED);

        let list1 = HostList::new(cmd(3011));
        list1.stated(&tex_run1, crate::barriers::WHOLE, 2, true);
        let list2 = HostList::new(cmd(3012));
        list2.stated(&tex_run2, crate::barriers::WHOLE, 3, true);

        let mut txn = crate::resource::LayoutTxn::new(3001);
        let mut phases = SubmissionPhases::new();
        tex_side.stage(&mut txn, phases.side_phase(), crate::barriers::WHOLE, 6);
        let ordered = vec![(cmd(3011), Some(&list1)), (cmd(3012), Some(&list2))];
        stage_ordered_runs(&ordered, &mut phases, &mut txn);
        let mut moved = Vec::new();
        let _ = crate::copyback::bracket_sources(&[&tex_behind], &mut moved, &mut txn, phases.behind_phase());

        let mut flight = InFlightSubmit {
            submission: 3001,
            side_cmd: Some(cmd(3010)),
            behind_cmd: Some(cmd(3013)),
            ..InFlightSubmit::default()
        };
        let mut side = SideSendBatch::default();
        let res = host.run_per_list(&mut flight, &mut side, &ordered, 0, None, &mut txn, &phases);
        txn.finish();

        assert!(res.is_err(), "run 2 (signal 3) must fail");
        assert_eq!(tex_side.committed_snapshot(), vec![6], "side must commit");
        assert_eq!(tex_run1.committed_snapshot(), vec![2], "run 1 must commit");
        assert_eq!(tex_run2.committed_snapshot(), vec![crate::barriers::LAYOUT_COMMON], "failed run 2 must drop");
        assert_eq!(
            tex_behind.committed_snapshot(),
            vec![crate::barriers::LAYOUT_UNDEFINED],
            "unsubmitted behind must drop"
        );
        host.quiesce_for_shutdown();

        let mock2 = MockDomainBackend::new([0, 1, 2], true, false);
        mock2.set_auto_signal_sync(true);
        mock2.fail_on_signal(3);
        let host2 = Host::create_with_backend(mock2).expect("mock host2");

        let tex_rep = make_test_texture(3005, crate::barriers::LAYOUT_COMMON);
        let list_a = HostList::new(cmd(3021));
        list_a.stated(&tex_rep, crate::barriers::WHOLE, 2, true);
        let list_b = HostList::new(cmd(3022));
        list_b.stated(&tex_rep, crate::barriers::WHOLE, 6, true);

        let ordered_rep = vec![(cmd(3021), Some(&list_a)), (cmd(3022), Some(&list_b)), (cmd(3021), Some(&list_a))];
        let mut txn_rep = crate::resource::LayoutTxn::new(3002);
        let mut phases_rep = SubmissionPhases::new();
        stage_ordered_runs(&ordered_rep, &mut phases_rep, &mut txn_rep);
        assert_eq!(
            tex_rep.layouts_in(Some(&txn_rep)),
            vec![(crate::barriers::WHOLE, 2)],
            "second appearance of list_a overrides list_b in staged view"
        );
        assert_eq!(tex_rep.committed_snapshot(), vec![crate::barriers::LAYOUT_COMMON]);

        let mut flight_rep = InFlightSubmit { submission: 3002, ..InFlightSubmit::default() };
        let mut side_rep = SideSendBatch::default();
        let res_rep = host2.run_per_list(&mut flight_rep, &mut side_rep, &ordered_rep, 0, None, &mut txn_rep, &phases_rep);
        txn_rep.finish();
        assert!(res_rep.is_err(), "third run fails");
        assert_eq!(tex_rep.committed_snapshot(), vec![6], "first list_a then list_b committed; second list_a dropped");

        let mock3 = MockDomainBackend::new([0, 1, 2], true, false);
        mock3.set_auto_signal_sync(true);
        let host3 = Host::create_with_backend(mock3).expect("mock host3");
        let mut txn_rep2 = crate::resource::LayoutTxn::new(3003);
        let mut phases_rep2 = SubmissionPhases::new();
        stage_ordered_runs(&ordered_rep, &mut phases_rep2, &mut txn_rep2);
        let mut flight_rep2 = InFlightSubmit { submission: 3003, ..InFlightSubmit::default() };
        let mut side_rep2 = SideSendBatch::default();
        assert!(host3
            .run_per_list(&mut flight_rep2, &mut side_rep2, &ordered_rep, 0, None, &mut txn_rep2, &phases_rep2)
            .is_ok());
        txn_rep2.finish();
        assert_eq!(tex_rep.committed_snapshot(), vec![2], "when second appearance succeeds, its delta commits");

        host2.quiesce_for_shutdown();
        host3.quiesce_for_shutdown();
    }

    #[test]
    fn t4a_9_worker_non_lost_error_triggers_on_failure_latches_lost_and_stops_next_execute() {
        use super::{ExecBatch, HostList, Sender};

        let _started_guard = STARTED_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        mock.fail_on_signal(1);
        let host = Host::create_with_backend(mock).expect("mock host");

        let failure_calls = Arc::new((Mutex::new(Vec::<String>::new()), Condvar::new()));
        let fc_w = Arc::clone(&failure_calls);
        host.set_test_failure_hook(move |msg| {
            let (mu, cv) = &*fc_w;
            mu.lock().unwrap().push(msg.to_owned());
            cv.notify_all();
        });

        let tex1 = make_test_texture(9001, crate::barriers::LAYOUT_COMMON);
        let list1 = HostList::new(cmd(9011));
        list1.stated(&tex1, crate::barriers::WHOLE, 2, true);
        assert!(host.execute_inner(ExecBatch::Borrowed(&[&list1]), 0, crate::queues::GRAPHICS, Sender::Title).is_ok());
        assert_eq!(tex1.committed_snapshot(), vec![2], "txn 1 was accepted at enqueue");

        mock.open_gate();
        assert!(matches!(host.flush_submit_gfx_upto(1), Err(BackendError::Other(_))));

        {
            let (mu, cv) = &*failure_calls;
            let guard = mu.lock().unwrap();
            let (guard, timeout) =
                cv.wait_timeout_while(guard, std::time::Duration::from_secs(5), |v| v.is_empty()).unwrap();
            assert!(!timeout.timed_out(), "on_failure must be invoked on non-lost worker error");
            assert_eq!(guard.len(), 1);
        }
        assert!(host.hang_latch.lost_latched(), "hang_latch must latch lost per D-R4-4(a)");
        assert!(host.is_terminal_failed_locked(), "journal_gate must record terminal_failed");

        let submits_before = mock.submit_log.lock().unwrap().len();
        let tex2 = make_test_texture(9002, crate::barriers::LAYOUT_COMMON);
        let list2 = HostList::new(cmd(9012));
        list2.stated(&tex2, crate::barriers::WHOLE, 6, true);
        assert!(host.execute_inner(ExecBatch::Borrowed(&[&list2]), 0, crate::queues::GRAPHICS, Sender::Title).is_ok());
        assert_eq!(tex2.committed_snapshot(), vec![crate::barriers::LAYOUT_COMMON], "next execute_inner must return early");
        assert_eq!(mock.submit_log.lock().unwrap().len(), submits_before, "next execute_inner must not submit");
        assert!(host.submit_graphics_after(QueueKind::Graphics, &[cmd(9013)], false, true, SubmitSource::Main, 0).is_err());

        host.quiesce_for_shutdown();
    }

    #[test]
    fn t4a_9b_terminal_failure_during_staging_and_bracket_discards_txn_without_commit() {
        use super::{ExecBatch, HostList, Sender, test_gate};
        use std::sync::Barrier;

        let _started_guard = STARTED_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        mock.fail_on_signal(1);
        let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host")));
        let failure_hits = Arc::new(AtomicUsize::new(0));
        let fh_w = Arc::clone(&failure_hits);
        host.set_test_failure_hook(move |_| {
            fh_w.fetch_add(1, Ordering::SeqCst);
        });

        let _ = host
            .submit_as_after(QueueKind::Graphics, &[cmd(9101)], SubmitSource::Main, 0)
            .expect("enqueue failing job 1");

        let tex = make_test_texture(9102, crate::barriers::LAYOUT_COMMON);
        let tex_thread = Arc::clone(&tex);
        let arrived = Arc::new(Barrier::new(2));
        let resume = Arc::new(Barrier::new(2));
        let arrived_w = Arc::clone(&arrived);
        let resume_w = Arc::clone(&resume);

        let worker_thread = std::thread::spawn(move || {
            let _guard = test_gate::arm(test_gate::Site::Staging, arrived_w, resume_w);
            let list = HostList::new(cmd(9102));
            list.stated(&tex_thread, crate::barriers::WHOLE, 2, true);
            let _ = host.execute_inner(ExecBatch::Borrowed(&[&list]), 0, crate::queues::GRAPHICS, Sender::Title);
        });

        arrived.wait();
        mock.open_gate();
        assert!(matches!(host.flush_submit_gfx_upto(1), Err(BackendError::Other(_))));
        assert!(host.is_terminal_failed_locked());
        resume.wait();
        worker_thread.join().expect("execute_inner thread");

        assert_eq!(tex.committed_snapshot(), vec![crate::barriers::LAYOUT_COMMON]);
        assert_eq!(tex.layouts(), vec![(crate::barriers::WHOLE, crate::barriers::LAYOUT_COMMON)]);
        host.quiesce_for_shutdown();

        let mock2 = MockDomainBackend::new([0, 1, 2], false, true);
        mock2.fail_on_signal(1);
        let host2: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock2).expect("mock host2")));
        host2.set_test_failure_hook(|_| {});
        let _ = host2
            .submit_as_after(QueueKind::Graphics, &[cmd(9111)], SubmitSource::Main, 0)
            .expect("enqueue failing job 1");

        let fg_fence = mock2.create_fence(0).expect("fg fence");
        let tex_fg = make_test_texture(9112, crate::barriers::LAYOUT_UNDEFINED);
        let tex_fg_w = Arc::clone(&tex_fg);
        let arrived_fg = Arc::new(Barrier::new(2));
        let resume_fg = Arc::new(Barrier::new(2));
        let arrived_fg_w = Arc::clone(&arrived_fg);
        let resume_fg_w = Arc::clone(&resume_fg);

        let fg_thread = std::thread::spawn(move || {
            let _guard = test_gate::arm(test_gate::Site::StagingBracket, arrived_fg_w, resume_fg_w);
            host2.submit_frame_generation(cmd(9112), (fg_fence, 1), |txn| {
                let (to, from) = crate::barriers::bracket(&tex_fg_w, crate::barriers::ACCESS_COPY_SOURCE, txn, 0);
                assert_eq!(to.len(), 1);
                assert_eq!(from.len(), 1);
                assert_eq!(
                    tex_fg_w.layouts_in(Some(txn)),
                    vec![(crate::barriers::WHOLE, crate::barriers::LAYOUT_COMMON)]
                );
                assert_eq!(tex_fg_w.committed_snapshot(), vec![crate::barriers::LAYOUT_UNDEFINED]);
                true
            })
        });

        arrived_fg.wait();
        mock2.open_gate();
        assert!(matches!(host2.flush_submit_gfx_upto(1), Err(BackendError::Other(_))));
        assert!(host2.is_terminal_failed_locked());
        resume_fg.wait();

        let fg_res = fg_thread.join().expect("fg bracket thread");
        assert!(fg_res.is_err(), "submit_frame_generation must fail after terminal failure during bracket");
        assert_eq!(mock2.sync_submits.load(Ordering::SeqCst), 0);
        assert_eq!(tex_fg.committed_snapshot(), vec![crate::barriers::LAYOUT_UNDEFINED]);
        assert_eq!(tex_fg.layouts(), vec![(crate::barriers::WHOLE, crate::barriers::LAYOUT_UNDEFINED)]);

        let mut late_txn = crate::resource::LayoutTxn::new(crate::resource::LayoutTxn::next_id());
        let (to_late, _) = crate::barriers::bracket(&tex_fg, crate::barriers::ACCESS_COPY_SOURCE, &mut late_txn, 0);
        assert_eq!(to_late.len(), 1);
        assert_eq!(
            tex_fg.layouts_in(Some(&late_txn)),
            vec![(crate::barriers::WHOLE, crate::barriers::LAYOUT_COMMON)]
        );
        assert!(!host2.accept_layout_through(&mut late_txn, 0), "accept_through must refuse after terminal failure");
        late_txn.finish();
        assert_eq!(tex_fg.committed_snapshot(), vec![crate::barriers::LAYOUT_UNDEFINED]);
        assert_eq!(tex_fg.layouts(), vec![(crate::barriers::WHOLE, crate::barriers::LAYOUT_UNDEFINED)]);
        host2.quiesce_for_shutdown();
    }

    #[test]
    fn t4a_9c_terminal_failure_between_submit_ok_and_accept_replays_nothing() {
        use super::{ExecBatch, HostList, Sender, test_gate};
        use std::sync::Barrier;

        let _started_guard = STARTED_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        mock.fail_on_signal(1);
        let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host")));
        host.set_test_failure_hook(|_| {});

        let tex = make_test_texture(9201, crate::barriers::LAYOUT_COMMON);
        let tex_w = Arc::clone(&tex);
        let arrived = Arc::new(Barrier::new(2));
        let resume = Arc::new(Barrier::new(2));
        let arrived_w = Arc::clone(&arrived);
        let resume_w = Arc::clone(&resume);

        let exec_thread = std::thread::spawn(move || {
            let _guard = test_gate::arm(test_gate::Site::AfterSubmitBeforeAccept, arrived_w, resume_w);
            let list = HostList::new(cmd(9201));
            list.stated(&tex_w, crate::barriers::WHOLE, 2, true);
            let _ = host.execute_inner(ExecBatch::Borrowed(&[&list]), 0, crate::queues::GRAPHICS, Sender::Title);
        });

        arrived.wait();
        mock.open_gate();
        assert!(matches!(host.flush_submit_gfx_upto(1), Err(BackendError::Other(_))));
        assert!(host.is_terminal_failed_locked());
        resume.wait();
        exec_thread.join().expect("execute_inner thread");

        assert_eq!(tex.committed_snapshot(), vec![crate::barriers::LAYOUT_COMMON], "committed snapshot must stay unchanged");
        assert_eq!(tex.layouts(), vec![(crate::barriers::WHOLE, crate::barriers::LAYOUT_COMMON)]);
        host.quiesce_for_shutdown();
    }

    #[test]
    fn t4a_9d_enqueue_after_terminal_failure_publication_is_rejected() {
        use super::test_gate;
        use std::sync::Barrier;

        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        mock.fail_on_signal(1);
        let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host")));
        host.set_test_failure_hook(|_| {});

        let s1 = host
            .submit_as_after(QueueKind::Graphics, &[cmd(9301)], SubmitSource::Main, 0)
            .expect("enqueue failing job 1");
        assert_eq!(s1.fence_val, 1);
        mock.wait_for_entered(1);

        let arrived = Arc::new(Barrier::new(2));
        let resume = Arc::new(Barrier::new(2));
        let arrived_w = Arc::clone(&arrived);
        let resume_w = Arc::clone(&resume);

        let submit_thread = std::thread::spawn(move || {
            let _guard = test_gate::arm(test_gate::Site::BeforeAsyncEnqueue, arrived_w, resume_w);
            host.submit_graphics_after_tracked(QueueKind::Graphics, &[cmd(9302)], false, true, SubmitSource::Main, 0)
        });

        arrived.wait();
        assert_eq!(mock.submitted_values(), [2, 0, 0], "second submit holds reservation before enqueue");
        mock.open_gate();
        assert!(matches!(host.flush_submit_gfx_upto(1), Err(BackendError::Other(_))));
        assert!(host.is_terminal_failed_locked());
        resume.wait();

        let res2 = submit_thread.join().expect("second submit thread");
        assert!(res2.is_err(), "enqueue after terminal failure publication must be rejected");
        assert_eq!(mock.completed_values(), [2, 0, 0], "rejected reservation must be cancelled cleanly");
        assert_eq!(host.submit_worker_domain_state().gfx.enqueued, 1, "rejected job must never be enqueued");
        assert_eq!(host.fence_value.load(Ordering::Acquire), 1, "fence_value must not advance on rejected enqueue");
        host.quiesce_for_shutdown();
    }

    #[test]
    fn t4a_10_dlssfg_submit_ordered_after_queued_host_work() {
        use super::test_gate;
        use std::sync::Barrier;

        let _started_guard = STARTED_TEST_LOCK.write().unwrap_or_else(|e| e.into_inner());
        let started_before = super::STARTED.load(Ordering::Acquire);
        let mock = MockDomainBackend::new([0, 1, 2], false, true);
        let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host")));

        let async_cmd = cmd(1001);
        let s1 = host
            .submit_as_after(QueueKind::Graphics, &[async_cmd], SubmitSource::Main, 0)
            .expect("enqueue async host job");
        assert_eq!(s1.fence_val, 1);
        mock.wait_for_entered(1);

        let tex = make_test_texture(1002, crate::barriers::LAYOUT_UNDEFINED);
        let tex_w = Arc::clone(&tex);
        let fg_fence = host.backend().create_fence(0).expect("mock fg fence");
        let flush_wait_sig = Arc::new((Mutex::new(false), Condvar::new()));
        let flush_wait_sig_w = Arc::clone(&flush_wait_sig);
        let accept_arrived = Arc::new(Barrier::new(2));
        let accept_resume = Arc::new(Barrier::new(2));
        let accept_arrived_w = Arc::clone(&accept_arrived);
        let accept_resume_w = Arc::clone(&accept_resume);

        let fg_thread = std::thread::spawn(move || {
            let _sig_guard = test_gate::arm_signal(test_gate::SignalSite::FlushWait, flush_wait_sig_w);
            let _accept_guard =
                test_gate::arm(test_gate::Site::FgAfterAcceptBeforeFencePublish, accept_arrived_w, accept_resume_w);
            host.submit_frame_generation(cmd(1003), (fg_fence, 1), |txn| {
                let (to, from) = crate::barriers::bracket(&tex_w, crate::barriers::ACCESS_COPY_SOURCE, txn, 0);
                assert_eq!(to.len(), 1);
                assert_eq!(from.len(), 1);
                true
            })
        });

        {
            let (mu, cv) = &*flush_wait_sig;
            let guard = mu.lock().unwrap();
            let (guard, timeout) =
                cv.wait_timeout_while(guard, std::time::Duration::from_secs(5), |entered| !*entered).unwrap();
            assert!(!timeout.timed_out(), "submit_frame_generation must enter flush_submit_worker_checked wait");
            assert!(*guard);
        }
        assert_eq!(
            mock.sync_submits.load(Ordering::SeqCst),
            0,
            "submit_frame_generation must remain blocked while async worker gate is closed"
        );

        mock.open_gate();
        accept_arrived.wait();
        assert_eq!(
            tex.committed_snapshot(),
            vec![crate::barriers::LAYOUT_COMMON],
            "committed layout must already be visible before fence_value advances"
        );
        assert_eq!(
            host.fence_value.load(Ordering::Acquire),
            1,
            "fence_value must not advance before layout commit"
        );
        accept_resume.wait();

        let sent = fg_thread.join().expect("fg thread").expect("sent");
        assert_eq!((sent.fence_val, sent.host_goes_on), (2, true));
        assert_eq!(host.fence_value.load(Ordering::Acquire), 2, "host fence must advance after fg submit");
        assert_eq!(tex.committed_snapshot(), vec![crate::barriers::LAYOUT_COMMON], "bracketed delta must commit");
        assert_eq!(
            super::STARTED.load(Ordering::Acquire),
            started_before,
            "submit_frame_generation must not increment STARTED on success"
        );

        let log = mock.submit_log.lock().unwrap();
        assert_eq!(log.len(), 2, "exactly async host submit then fg submit");
        assert!(log[0].0, "first submit is the async host job");
        assert_eq!(log[0].1, vec![async_cmd]);
        assert_eq!(log[0].3, vec![(host.fence, 1)]);
        assert!(!log[1].0, "second submit is the ordered sync fg submit");
        assert_eq!(log[1].2, vec![(host.fence, 1)], "fg submit must wait on prior host fence");
        assert_eq!(log[1].3, vec![(host.fence, 2), (fg_fence, 1)], "fg submit must signal both the host's fence and its own");
        drop(log);

        let tex2 = make_test_texture(1003, crate::barriers::LAYOUT_COMMON);
        let fail_res = host.submit_frame_generation(cmd(1009), (fg_fence, 2), |txn| {
            tex2.stage(txn, 0, crate::barriers::WHOLE, 2);
            false
        });
        assert!(fail_res.is_err(), "bracket_and_record returning false must fail");
        assert_eq!(
            super::STARTED.load(Ordering::Acquire),
            started_before,
            "submit_frame_generation must not increment STARTED when bracket_and_record returns false"
        );
        assert_eq!(tex2.committed_snapshot(), vec![crate::barriers::LAYOUT_COMMON]);
        assert_eq!(host.fence_value.load(Ordering::Acquire), 2);

        host.quiesce_for_shutdown();
    }
}

#[cfg(test)]
mod helper_admission_tests {
    use super::{FAILED_SUBMITS, Host, POISONED_HELPER, StagedGfx};
    use crate::host::linux::present::fault_latch_tests::{LatchBackend, Poison};
    use vesuvite_gpu_abi::{HostBackend, QueueKind};
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    #[test]
    fn a_poisoned_staged_upload_is_discarded_and_hands_its_uploads_back_unsent() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let staged = StagedGfx::new();
        let uploads = Arc::new(());

        b.poison(Poison::Helpers);
        let cmd = host.acquire_helper_list(QueueKind::Graphics).expect("helper list");
        let failed = FAILED_SUBMITS.load(Ordering::Relaxed);
        let poisoned = POISONED_HELPER.get();
        let refused = host.stage_helper_into(&staged, cmd, uploads.clone(), "texture drain");
        let back = refused.expect_err("a poisoned helper list is never staged");
        assert!(Arc::ptr_eq(&back, &uploads), "the uploads come back to the caller for requeue, not as sent");
        assert!(staged.is_empty(), "nothing is staged for the next submission");
        assert_eq!(b.discarded(), vec![cmd], "the poisoned helper list is discarded");
        assert!(FAILED_SUBMITS.load(Ordering::Relaxed) > failed);
        assert!(POISONED_HELPER.get() > poisoned);

        b.poison(Poison::None);
        let retry = host.acquire_helper_list(QueueKind::Graphics).expect("helper list");
        assert!(host.stage_helper_into(&staged, retry, back, "texture drain").is_ok(), "the retry is staged once the poison clears");
        assert_eq!(staged.take(), vec![retry]);
        assert_eq!(Arc::strong_count(&uploads), 1, "the staged batch held the uploads until it was taken");
        assert_eq!(b.discarded(), vec![cmd], "the clean retry is not discarded");
        assert!(b.submitted().is_empty(), "staging submits nothing by itself");
        host.quiesce_for_shutdown();
    }

    #[test]
    fn a_poisoned_copy_list_is_refused_at_submit_admission() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let cmd = host.acquire_helper_list(QueueKind::Copy).expect("helper list");
        b.close_cmd_list(cmd).expect("close");
        b.poison(Poison::Helpers);
        let failed = FAILED_SUBMITS.load(Ordering::Relaxed);
        assert!(host.submit_copy_tracked(cmd, 1, true).is_err(), "a poisoned copy list is refused");
        host.flush_submit_worker();
        assert!(b.submitted().is_empty(), "the poisoned copy list never reaches queue_submit");
        assert_eq!(b.discarded(), vec![cmd]);
        assert!(FAILED_SUBMITS.load(Ordering::Relaxed) > failed);

        b.poison(Poison::None);
        let clean = host.acquire_helper_list(QueueKind::Copy).expect("helper list");
        b.close_cmd_list(clean).expect("close");
        assert!(host.submit_copy_tracked(clean, 1, true).expect("control: a clean copy list submits").is_some());
        host.flush_submit_worker();
        assert_eq!(b.submitted(), vec![clean], "control: a clean copy list reaches queue_submit");
        host.quiesce_for_shutdown();
    }

    #[test]
    fn sync_device_lost_marks_terminal_failed_while_transient_other_error_does_not() {
        // A lost device or a reaper closes whatever capture session is open.
        let _capture = crate::cardzones::veprof_test_lock();
        use super::{MockDomainBackend, SubmitSource};
        use vesuvite_gpu_abi::{BackendError, CmdListHandle};

        let mock_other = MockDomainBackend::new([0, 1, 2], true, false);
        mock_other.fail_on_signal(1);
        let host_other = Host::create_with_backend(mock_other).expect("mock host");
        let err_other = host_other.submit_graphics_after(
            QueueKind::Graphics,
            &[CmdListHandle::from_parts(9501, 1)],
            false,
            true,
            SubmitSource::Staged,
            0,
        );
        assert!(matches!(err_other, Err(BackendError::Other(_))));
        assert!(!host_other.is_terminal_failed_locked(), "transient sync error stays recoverable");
        host_other.quiesce_for_shutdown();

        let mock_lost = MockDomainBackend::new([0, 1, 2], true, false);
        mock_lost.set_device_lost();
        let host_lost = Host::create_with_backend(mock_lost).expect("mock host");
        let err_lost = host_lost.submit_graphics_after(
            QueueKind::Graphics,
            &[CmdListHandle::from_parts(9502, 1)],
            false,
            true,
            SubmitSource::Staged,
            0,
        );
        assert!(matches!(err_lost, Err(BackendError::DeviceLost(_))));
        assert!(host_lost.is_terminal_failed_locked(), "sync DeviceLost must latch terminal_failed");
        host_lost.quiesce_for_shutdown();
    }

    #[test]
    fn device_lost_from_either_fence_wait_refuses_further_batches() {
        // A lost device or a reaper closes whatever capture session is open.
        let _capture = crate::cardzones::veprof_test_lock();
        use super::{MockDomainBackend, SubmitSource};
        use vesuvite_gpu_abi::{BackendError, CmdListHandle, HangReason};

        for copy in [false, true] {
            let mock = MockDomainBackend::new([0, 1, 2], true, false);
            let host = Host::create_with_backend(mock).expect("mock host");
            mock.set_device_lost();
            if copy {
                host.hang_latch.gate(HangReason::DeviceLost);
                host.wait_copy_fence(1);
            } else {
                assert!(!host.wait_fence_lists(1, &[]));
            }

            let submitted = host.submit_graphics_tagged(
                QueueKind::Graphics,
                &[CmdListHandle::from_parts(9503, 1)],
                false,
                true,
                SubmitSource::Main,
            );
            assert!(matches!(submitted, Err(BackendError::Other(message)) if message == "host terminal failure"));
            assert_eq!(mock.sync_submit_count(), 0);
            host.quiesce_for_shutdown();
        }
    }
}

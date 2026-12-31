use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use vesuvite_gpu_abi::{BackendError, BackendResult, ImageId, PresentPacing, Shows, SwapchainHandle, Unpaced};

use super::lateness::Ways;
use super::paced::{CardSays, Paced, Told};
use super::present_halves::AtOnce;
use super::{PresentPlan, SwapchainSize};

pub(crate) const PRESENT_THREAD_NAME: &str = "vesuvite-present";
pub(super) const REPLY_TIMEOUT: Duration = Duration::from_secs(5);
pub(super) const ACQUIRE_SLICE_NS: u64 = 100_000_000;
pub(super) const ACQUIRE_BUDGET: Duration = Duration::from_secs(2);
pub(super) const RECLAIM_POLL: Duration = Duration::from_millis(8);

pub(super) trait PresentWorker: Send + Sync + 'static {
    /// Waits no longer than `until`, where one is given.
    fn acquire(&self, sc: SwapchainHandle, until: Option<Instant>) -> BackendResult<(u32, ImageId)>;
    /// Nobody took the acquired picture.
    fn let_go(&self, sc: SwapchainHandle, token: u32);
    /// Somebody takes a picture that was let go; false when it is gone.
    fn take_up(&self, sc: SwapchainHandle, token: u32) -> bool;
    fn present(&self, plan: PresentPlan);
    /// The first half of a present, all but the hand-over to the driver; the card says `mark` when it is through with it. False: it failed and is settled, or it is parked, and none behind it is to go ahead of it.
    fn prepare(&self, plan: &PresentPlan, mark: Option<u64>) -> bool;
    /// The second half. Whether the driver took it.
    fn hand_over(&self, plan: PresentPlan) -> bool;
    /// A picture the driver has at once, on the swapchain as it is.
    fn acquire_now(&self, sc: SwapchainHandle) -> AtOnce;
    /// Sleeps until the card is through with all up to `mark`; asked on a thread of its own.
    fn wait_card(&self, mark: u64, at_most: Duration) -> CardSays;
    /// When the card was through with `mark` by its own clock, once `wait_card` said that it is.
    fn card_time(&self, _mark: u64) -> Option<Instant> {
        None
    }
    /// Where the way of each pair is written down; `None` where the driver confirms no present.
    fn ways(&self) -> Option<&Mutex<Ways>> {
        None
    }
    fn resize(&self, sc: SwapchainHandle, size: SwapchainSize) -> BackendResult<()>;
    fn destroy(&self, sc: SwapchainHandle);
    /// Sends parked presents whose time has come and frees what is ready; true while either can progress without another job.
    fn reclaim(&self) -> bool;
}

struct ReplySlot<T> {
    value: Option<T>,
    abandoned: bool,
}

struct Reply<T>(Arc<(Mutex<ReplySlot<T>>, Condvar)>);

impl<T> Clone for Reply<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T> Reply<T> {
    fn new() -> Self {
        Self(Arc::new((
            Mutex::new(ReplySlot {
                value: None,
                abandoned: false,
            }),
            Condvar::new(),
        )))
    }

    fn slot(&self) -> MutexGuard<'_, ReplySlot<T>> {
        self.0.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn send(&self, value: T) -> Option<T> {
        let mut slot = self.slot();
        if slot.abandoned {
            return Some(value);
        }
        slot.value = Some(value);
        drop(slot);
        self.0.1.notify_all();
        None
    }

    /// Its caller does not wait any more.
    fn is_gone(&self) -> bool {
        self.slot().abandoned
    }

    fn wait(&self, timeout: Duration, what: &str) -> BackendResult<T> {
        let slot = self.slot();
        let (mut slot, _) = self
            .0
            .1
            .wait_timeout_while(slot, timeout, |s| s.value.is_none())
            .unwrap_or_else(|e| e.into_inner());
        match slot.value.take() {
            Some(v) => Ok(v),
            None => {
                slot.abandoned = true;
                Err(BackendError::Other(format!(
                    "{PRESENT_THREAD_NAME}: {what} gave no answer within {timeout:?}"
                )))
            }
        }
    }
}

enum Job {
    Acquire(SwapchainHandle, Option<Instant>, Reply<BackendResult<(u32, ImageId)>>),
    Present(PresentPlan),
    /// Of a frame shown with frame generation on, and when it was posted.
    Paced(PresentPlan, Instant),
    Card(Told),
    Sync(Reply<()>),
    Reclaim,
    Resize(SwapchainHandle, SwapchainSize, Reply<BackendResult<()>>),
    Destroy(SwapchainHandle, Reply<()>),
}

#[derive(Default)]
struct Inbox {
    jobs: VecDeque<Job>,
    shutdown: bool,
    /// Nobody looks into it any more.
    closed: bool,
}

struct Shared {
    inbox: Mutex<Inbox>,
    posted: Condvar,
}

impl Shared {
    /// Gives the job back when the thread has ended.
    fn post(&self, job: Job) -> Option<Job> {
        let mut inbox = self.inbox.lock().unwrap_or_else(|e| e.into_inner());
        if inbox.closed {
            return Some(job);
        }
        inbox.jobs.push_back(job);
        drop(inbox);
        self.posted.notify_one();
        None
    }
}

pub(super) struct PresentThread {
    shared: Arc<Shared>,
    handle: Mutex<Option<JoinHandle<()>>>,
    reply_timeout: Duration,
    pacing: Arc<Mutex<PresentPacing>>,
}

impl PresentThread {
    pub(super) fn for_surface(windowed: bool, worker: Arc<dyn PresentWorker>) -> BackendResult<Option<Self>> {
        if !windowed {
            return Ok(None);
        }
        Self::spawn_with(worker, REPLY_TIMEOUT).map(Some)
    }

    pub(super) fn spawn_with(worker: Arc<dyn PresentWorker>, reply_timeout: Duration) -> BackendResult<Self> {
        let shared = Arc::new(Shared {
            inbox: Mutex::new(Inbox::default()),
            posted: Condvar::new(),
        });
        let thread_shared = Arc::clone(&shared);
        let pacing = Arc::new(Mutex::new(PresentPacing::default()));
        let told = Arc::clone(&pacing);
        let handle = std::thread::Builder::new()
            .name(PRESENT_THREAD_NAME.into())
            .spawn(move || run(&thread_shared, &worker, told))
            .map_err(|e| BackendError::Other(format!("spawn {PRESENT_THREAD_NAME}: {e}")))?;
        Ok(Self {
            shared,
            handle: Mutex::new(Some(handle)),
            reply_timeout,
            pacing,
        })
    }

    fn post(&self, job: Job) -> Option<Job> {
        self.shared.post(job)
    }

    fn ask<T>(&self, job: Job, reply: Reply<T>, within: Duration, what: &str) -> BackendResult<T> {
        match self.post(job) {
            Some(_) => Err(BackendError::Other(format!("{PRESENT_THREAD_NAME}: {what} comes behind the end"))),
            None => reply.wait(within, what),
        }
    }

    /// What became of the held pictures; what counts since the last question begins anew.
    pub(super) fn pacing(&self) -> PresentPacing {
        let mut pacing = self.pacing.lock().unwrap_or_else(|e| e.into_inner());
        let told = *pacing;
        *pacing = PresentPacing { longest: Duration::ZERO, sent: Default::default(), ready: Default::default(), ..told };
        told
    }

    /// `within` bounds the whole way, also the wait behind the jobs before; the thread stops a little earlier, so that its answer still arrives.
    pub(super) fn acquire(&self, sc: SwapchainHandle, within: Option<Duration>) -> BackendResult<(u32, ImageId)> {
        let reply = Reply::new();
        let job = Job::Acquire(sc, within.map(|w| Instant::now() + w * 9 / 10), reply.clone());
        self.ask(job, reply, within.unwrap_or(self.reply_timeout), "acquire")?
    }

    #[cfg(test)]
    pub(super) fn queued(&self) -> usize {
        self.shared.inbox.lock().unwrap_or_else(|e| e.into_inner()).jobs.len()
    }

    /// Gives the plan back when the thread has ended: it is to be settled then.
    pub(super) fn present(&self, plan: PresentPlan) -> Option<PresentPlan> {
        match plan.shows {
            Shows::Uncounted => Self::plan_of(self.post(Job::Present(plan))),
            Shows::Real | Shows::Generated => self.present_paced(plan, Instant::now()),
        }
    }

    pub(super) fn present_paced(&self, plan: PresentPlan, posted: Instant) -> Option<PresentPlan> {
        Self::plan_of(self.post(Job::Paced(plan, posted)))
    }

    fn plan_of(refused: Option<Job>) -> Option<PresentPlan> {
        match refused {
            Some(Job::Present(plan) | Job::Paced(plan, _)) => Some(plan),
            _ => None,
        }
    }

    pub(super) fn sync(&self) -> BackendResult<()> {
        let reply = Reply::new();
        self.ask(Job::Sync(reply.clone()), reply, self.reply_timeout, "sync")
    }

    pub(super) fn wake_reclaim(&self) {
        self.post(Job::Reclaim);
    }

    pub(super) fn resize(&self, sc: SwapchainHandle, size: SwapchainSize) -> BackendResult<()> {
        let reply = Reply::new();
        self.ask(Job::Resize(sc, size, reply.clone()), reply, self.reply_timeout, "resize")?
    }

    pub(super) fn destroy(&self, sc: SwapchainHandle) {
        let reply = Reply::new();
        if let Err(e) = self.ask(Job::Destroy(sc, reply.clone()), reply, self.reply_timeout, "destroy") {
            tracing::warn!(error = %e, "swapchain: destroy still pending on the present thread");
        }
    }
}

impl PresentThread {
    // Idempotent and serialized: every caller waits until the present thread has exited.
    pub(super) fn stop(&self) {
        self.shared
            .inbox
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .shutdown = true;
        self.shared.posted.notify_all();
        let mut handle = self.handle.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(handle) = handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for PresentThread {
    fn drop(&mut self) {
        self.stop();
    }
}

enum Wake {
    Job(Job),
    /// The time of a held picture has come.
    Due,
    Reclaim,
    Shutdown,
}

/// Sleeps until a job, a shutdown or the time `due` arrives; with retired swapchains pending it also wakes every `RECLAIM_POLL` to reclaim.
fn next_wake(shared: &Shared, retired_pending: bool, due: Option<Instant>) -> Wake {
    let mut inbox = shared.inbox.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(job) = inbox.jobs.pop_front() {
            return Wake::Job(job);
        }
        if inbox.shutdown {
            // Under the lock that found it empty: none is left behind in it.
            inbox.closed = true;
            return Wake::Shutdown;
        }
        let left = due.map(|due| due.saturating_duration_since(Instant::now()));
        if left.is_some_and(|left| left.is_zero()) {
            return Wake::Due;
        }
        if !retired_pending && left.is_none() {
            inbox = shared.posted.wait(inbox).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        let (guard, timeout) = shared
            .posted
            .wait_timeout(inbox, left.map_or(RECLAIM_POLL, |left| if retired_pending { left.min(RECLAIM_POLL) } else { left }))
            .unwrap_or_else(|e| e.into_inner());
        inbox = guard;
        if retired_pending && timeout.timed_out() && inbox.jobs.is_empty() && !inbox.shutdown {
            return Wake::Reclaim;
        }
    }
}

fn run(shared: &Arc<Shared>, worker: &Arc<dyn PresentWorker>, told: Arc<Mutex<PresentPacing>>) {
    let inbox = Arc::clone(shared);
    let mut paced = Paced::new(worker, move |told| drop(inbox.post(Job::Card(told))), told);
    let mut due = None;
    let mut stash: Vec<(SwapchainHandle, (u32, ImageId))> = Vec::new();
    let mut retired_pending = false;
    loop {
        let job = match next_wake(shared, retired_pending, due) {
            Wake::Job(job) => job,
            Wake::Reclaim => {
                retired_pending = worker.reclaim();
                continue;
            }
            Wake::Due => {
                due = paced.go();
                continue;
            }
            Wake::Shutdown => {
                paced.drain(Unpaced::Ended);
                return;
            }
        };
        match job {
            Job::Acquire(sc, until, reply) => {
                let result = if reply.is_gone() || until.is_some_and(|t| Instant::now() >= t) {
                    // A kept picture stays kept: its caller is gone.
                    Err(BackendError::Other(format!("{PRESENT_THREAD_NAME}: too busy to acquire a further picture in time")))
                } else {
                    let kept = stash.iter().position(|(s, _)| *s == sc).map(|i| stash.swap_remove(i).1);
                    match kept.filter(|&(token, _)| worker.take_up(sc, token)) {
                        Some(kept) => Ok(kept),
                        // The title does not wait for the time of a held picture: what is held goes first, or stays only where the driver has another at once.
                        None => match paced.holds().then(|| worker.acquire_now(sc)) {
                            Some(AtOnce::Got(picture)) => Ok(picture),
                            Some(AtOnce::NoneReady) => {
                                paced.drain(Unpaced::Acquire);
                                worker.acquire(sc, until)
                            }
                            Some(AtOnce::Rebuild) => {
                                paced.drain(Unpaced::Ended);
                                worker.acquire(sc, until)
                            }
                            Some(AtOnce::Never(error)) => {
                                paced.drain(Unpaced::Ended);
                                Err(error)
                            }
                            None => worker.acquire(sc, until),
                        },
                    }
                };
                if let Some(Ok(picture)) = reply.send(result) {
                    worker.let_go(sc, picture.0);
                    stash.push((sc, picture));
                }
            }
            Job::Present(plan) => {
                paced.off();
                worker.present(plan);
            }
            Job::Paced(plan, posted) => paced.add(plan, posted),
            Job::Card(told) => paced.card(told),
            Job::Sync(reply) => {
                paced.drain(Unpaced::Ended);
                let _ = reply.send(());
            }
            Job::Reclaim => {}
            Job::Resize(sc, size, reply) => {
                paced.drain(Unpaced::Ended);
                // A kept picture outlives a refused resize; after a real one its token is gone and `take_up` says so.
                let _ = reply.send(worker.resize(sc, size));
            }
            Job::Destroy(sc, reply) => {
                paced.drain(Unpaced::Ended);
                stash.retain(|(s, _)| *s != sc);
                worker.destroy(sc);
                let _ = reply.send(());
            }
        }
        // Ahead of the parked ones, which are newer: behind the tries of the first of them the time of every held picture has come.
        due = if paced.holds() { paced.go() } else { None };
        retired_pending = worker.reclaim();
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use ash::vk::{self, Handle as _};
    use vesuvite_gpu_abi::{DxgiFormat, FenceHandle, PresentStatus};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    static SERIAL: Mutex<()> = Mutex::new(());

    #[derive(Default)]
    struct Mock {
        log: Mutex<Vec<String>>,
        stall_acquire: AtomicBool,
        reclaims: AtomicUsize,
        retired_left: AtomicUsize,
        never_drains: AtomicBool,
        gone: AtomicBool,
        drained: (Mutex<bool>, Condvar),
    }

    impl Mock {
        fn note(&self, what: String) {
            self.log.lock().unwrap().push(what);
        }
        fn log(&self) -> Vec<String> {
            self.log.lock().unwrap().clone()
        }
    }

    impl PresentWorker for Mock {
        fn let_go(&self, _: SwapchainHandle, token: u32) {
            self.note(format!("let go {token}"));
        }
        fn take_up(&self, _: SwapchainHandle, _: u32) -> bool {
            !self.gone.load(Ordering::SeqCst)
        }
        fn acquire(&self, sc: SwapchainHandle, _: Option<Instant>) -> BackendResult<(u32, ImageId)> {
            if self.stall_acquire.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(150));
            }
            let n = self.log().iter().filter(|l| l.starts_with("acquire")).count() as u32;
            self.note(format!("acquire {} on {}", n, thread_name()));
            Ok((n, ImageId::from_parts(sc.index() + n, 1)))
        }
        fn present(&self, plan: PresentPlan) {
            self.note(format!("present {} on {}", plan.image_index, thread_name()));
        }
        fn prepare(&self, plan: &PresentPlan, _: Option<u64>) -> bool {
            panic!("no picture of frame generation is posted here: {plan:?}")
        }
        fn hand_over(&self, plan: PresentPlan) -> bool {
            panic!("nothing is held here: {plan:?}")
        }
        fn acquire_now(&self, _: SwapchainHandle) -> AtOnce {
            panic!("nothing is held here")
        }
        fn wait_card(&self, _: u64, _: Duration) -> CardSays {
            panic!("nobody asks the card here")
        }
        fn resize(&self, _: SwapchainHandle, size: SwapchainSize) -> BackendResult<()> {
            self.note(format!("resize {}x{} on {}", size.width, size.height, thread_name()));
            Ok(())
        }
        fn destroy(&self, _: SwapchainHandle) {
            self.note(format!("destroy on {}", thread_name()));
        }
        fn reclaim(&self) -> bool {
            self.reclaims.fetch_add(1, Ordering::SeqCst);
            if self.never_drains.load(Ordering::SeqCst) {
                return true;
            }
            let left = self.retired_left.load(Ordering::SeqCst);
            if left == 0 {
                return false;
            }
            self.retired_left.store(left - 1, Ordering::SeqCst);
            if left == 1 {
                *self.drained.0.lock().unwrap() = true;
                self.drained.1.notify_all();
            }
            left > 1
        }
    }

    fn thread_name() -> String {
        std::thread::current().name().unwrap_or("?").to_owned()
    }

    pub(in super::super) fn plan(image_index: u32) -> PresentPlan {
        PresentPlan {
            swapchain: SwapchainHandle::from_parts(0, 1),
            vk_swapchain: vk::SwapchainKHR::from_raw(1),
            image_index,
            acquire_wait: None,
            timeline: FenceHandle::from_parts(1, 1),
            wait_value: 1,
            signal_value: 2,
            present_sem: vk::Semaphore::from_raw(5),
            present_fence: vk::Fence::null(),
            present_id: 1,
            transition: None,
            shows: vesuvite_gpu_abi::Shows::Uncounted,
            queue: vesuvite_gpu_abi::QueueKind::Graphics,
            on_its_way: Default::default(),
        }
    }

    const SIZE: SwapchainSize = SwapchainSize { width: 64, height: 32, format: DxgiFormat::R8G8B8A8_UNORM, hdr10: false };

    #[test]
    fn headless_spawns_no_present_thread() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let worker = Arc::new(Mock::default());
        let none = PresentThread::for_surface(false, worker.clone() as Arc<dyn PresentWorker>).unwrap();
        assert!(none.is_none());
        assert_eq!(Arc::strong_count(&worker), 1, "headless handed its worker to a {PRESENT_THREAD_NAME} thread");
        let some = PresentThread::for_surface(true, worker.clone() as Arc<dyn PresentWorker>).unwrap();
        some.as_ref().expect("windowed starts the thread").resize(SwapchainHandle::from_parts(0, 1), SIZE).unwrap();
        assert_eq!(Arc::strong_count(&worker), 2, "the windowed thread holds the worker");
        assert_eq!(worker.log(), vec![format!("resize 64x32 on {PRESENT_THREAD_NAME}")]);
        drop(some);
        assert_eq!(Arc::strong_count(&worker), 1, "the thread is joined on drop");
    }

    #[test]
    fn acquire_present_and_resize_run_in_order_on_the_present_thread() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let worker = Arc::new(Mock::default());
        let thread = PresentThread::spawn_with(worker.clone(), Duration::from_secs(5)).unwrap();
        let sc = SwapchainHandle::from_parts(0, 1);
        let (i0, _) = thread.acquire(sc, None).unwrap();
        thread.present(plan(i0));
        thread.resize(sc, SIZE).unwrap();
        let (i1, _) = thread.acquire(sc, None).unwrap();
        thread.present(plan(i1));
        thread.destroy(sc);
        drop(thread);
        let on = format!("on {PRESENT_THREAD_NAME}");
        assert_eq!(
            worker.log(),
            vec![
                format!("acquire 0 {on}"),
                format!("present 0 {on}"),
                format!("resize 64x32 {on}"),
                format!("acquire 1 {on}"),
                format!("present 1 {on}"),
                format!("destroy {on}"),
            ],
            "the present posted before a resize runs before it, all on the WSI thread"
        );
    }

    #[test]
    fn two_presents_queued_behind_a_busy_thread_go_out_in_their_order() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let worker = Arc::new(Mock::default());
        worker.stall_acquire.store(true, Ordering::SeqCst);
        let thread = PresentThread::spawn_with(worker.clone(), Duration::from_millis(20)).unwrap();
        assert!(thread.acquire(SwapchainHandle::from_parts(0, 1), None).is_err(), "the thread is busy");
        thread.present(plan(4));
        thread.present(plan(2));
        drop(thread);
        let presents: Vec<_> = worker.log().into_iter().filter(|l| l.starts_with("present")).collect();
        assert_eq!(presents, [4, 2].map(|i| format!("present {i} on {PRESENT_THREAD_NAME}")));
    }

    #[test]
    fn a_stalled_acquire_or_resize_times_out_without_blocking_the_title() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let worker = Arc::new(Mock::default());
        worker.stall_acquire.store(true, Ordering::SeqCst);
        let thread = PresentThread::spawn_with(worker.clone(), Duration::from_millis(20)).unwrap();
        let sc = SwapchainHandle::from_parts(0, 1);
        let err = thread.acquire(sc, None).expect_err("a stalled acquire must not block the title");
        assert!(err.to_string().contains("acquire"));
        thread.resize(sc, SIZE).expect_err("a resize behind a stalled acquire must not block either");
        drop(thread);
        assert!(worker.log().iter().any(|l| l.starts_with("resize")), "the resize still ran once the thread moved on");
    }

    #[test]
    fn an_abandoned_acquire_is_handed_to_the_next_request() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let worker = Arc::new(Mock::default());
        worker.stall_acquire.store(true, Ordering::SeqCst);
        let thread = PresentThread::spawn_with(worker.clone(), Duration::from_millis(20)).unwrap();
        let sc = SwapchainHandle::from_parts(0, 1);
        assert!(thread.acquire(sc, None).is_err());
        worker.stall_acquire.store(false, Ordering::SeqCst);
        let mut got = None;
        for _ in 0..50 {
            if let Ok(t) = thread.acquire(sc, None) {
                got = Some(t);
                break;
            }
        }
        let (index, _) = got.expect("the thread never answered");
        assert_eq!(index, 0, "the image acquired for the abandoned request is not lost");
        assert_eq!(worker.log().iter().filter(|l| l.starts_with("acquire")).count(), 1);
    }

    #[test]
    fn a_kept_picture_that_is_gone_is_not_handed_out() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let worker = Arc::new(Mock::default());
        worker.stall_acquire.store(true, Ordering::SeqCst);
        let thread = PresentThread::spawn_with(worker.clone(), Duration::from_millis(20)).unwrap();
        let sc = SwapchainHandle::from_parts(0, 1);
        assert!(thread.acquire(sc, None).is_err());
        worker.gone.store(true, Ordering::SeqCst);
        worker.stall_acquire.store(false, Ordering::SeqCst);
        let got = thread.acquire(sc, Some(Duration::from_secs(5))).unwrap();
        assert_eq!(got.0, 1, "a picture of its own, not the one that is gone");
        assert!(worker.log().contains(&"let go 0".to_owned()));
    }

    #[test]
    fn a_further_picture_is_not_waited_for_behind_a_busy_thread() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let worker = Arc::new(Mock::default());
        worker.stall_acquire.store(true, Ordering::SeqCst);
        let thread = PresentThread::spawn_with(worker.clone(), Duration::from_secs(5)).unwrap();
        let sc = SwapchainHandle::from_parts(0, 1);
        thread.post(Job::Acquire(sc, None, Reply::new()));
        let started = Instant::now();
        assert!(thread.acquire(sc, Some(Duration::from_millis(30))).is_err());
        assert!(started.elapsed() < Duration::from_millis(140), "waited {:?} behind a job of 150 ms", started.elapsed());
        drop(thread);
        assert_eq!(worker.log().iter().filter(|l| l.starts_with("acquire")).count(), 1, "nothing is acquired for a caller that is gone");
    }

    #[test]
    fn a_kept_picture_is_not_handed_out_past_the_time_and_stays_kept() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let worker = Arc::new(Mock::default());
        worker.stall_acquire.store(true, Ordering::SeqCst);
        let thread = PresentThread::spawn_with(worker.clone(), Duration::from_millis(20)).unwrap();
        let (sc, other) = (SwapchainHandle::from_parts(0, 1), SwapchainHandle::from_parts(7, 1));
        assert!(thread.acquire(sc, None).is_err(), "picture 0 comes too late and is kept");
        let late = Reply::new();
        thread.post(Job::Acquire(other, None, Reply::new()));
        thread.post(Job::Acquire(sc, Some(Instant::now() + Duration::from_millis(5)), late.clone()));
        assert!(late.wait(Duration::from_secs(5), "acquire").unwrap().is_err(), "the thread came to it after its time");
        worker.stall_acquire.store(false, Ordering::SeqCst);
        assert_eq!(thread.acquire(sc, Some(Duration::from_secs(5))).unwrap().0, 0, "the next caller has it");
    }

    #[test]
    fn retirement_that_completes_after_destroy_is_reclaimed_by_timed_wakes() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let worker = Arc::new(Mock::default());
        worker.retired_left.store(3, Ordering::SeqCst);
        let thread = PresentThread::spawn_with(worker.clone(), Duration::from_secs(5)).unwrap();
        thread.destroy(SwapchainHandle::from_parts(0, 1));
        let drained = worker.drained.0.lock().unwrap();
        let (drained, wait) = worker.drained.1.wait_timeout_while(drained, Duration::from_secs(5), |d| !*d).unwrap();
        assert!(*drained && !wait.timed_out(), "the thread went back to sleep with a retired swapchain pending");
        drop(drained);
        drop(thread);
        assert_eq!(worker.reclaims.load(Ordering::SeqCst), 3, "one reclaim after the job, two timed wakes, then an unbounded sleep");
    }

    #[test]
    fn an_empty_retired_list_costs_one_reclaim_per_job_and_no_timed_wakes() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let worker = Arc::new(Mock::default());
        let thread = PresentThread::spawn_with(worker.clone(), Duration::from_secs(5)).unwrap();
        thread.destroy(SwapchainHandle::from_parts(0, 1));
        drop(thread);
        assert_eq!(worker.reclaims.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn shutdown_interrupts_the_reclaim_wait_immediately() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let worker = Arc::new(Mock::default());
        worker.never_drains.store(true, Ordering::SeqCst);
        let thread = PresentThread::spawn_with(worker.clone(), Duration::from_secs(5)).unwrap();
        thread.destroy(SwapchainHandle::from_parts(0, 1));
        let started = std::time::Instant::now();
        drop(thread);
        assert!(started.elapsed() < Duration::from_secs(1), "joined after {:?}", started.elapsed());
    }

    #[test]
    fn sync_orders_after_prior_destroy_without_running_wsi_create() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let worker = Arc::new(Mock::default());
        let thread = PresentThread::spawn_with(worker.clone(), Duration::from_secs(5)).unwrap();
        thread.destroy(SwapchainHandle::from_parts(0, 1));
        thread.sync().expect("sync barrier must complete after prior destroy");
        drop(thread);
        let on = format!("on {PRESENT_THREAD_NAME}");
        assert_eq!(worker.log(), vec![format!("destroy {on}")]);
        assert!(worker.reclaims.load(Ordering::SeqCst) >= 2);
    }

    #[test]
    fn sync_timeout_propagates_error_to_caller() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let worker = Arc::new(Mock::default());
        worker.stall_acquire.store(true, Ordering::SeqCst);
        let thread = PresentThread::spawn_with(worker.clone(), Duration::from_millis(20)).unwrap();
        let _ = thread.acquire(SwapchainHandle::from_parts(0, 1), None);
        let err = thread.sync().expect_err("timed-out sync barrier must fail instead of proceeding out of order");
        assert!(err.to_string().contains("sync"), "{err}");
        worker.stall_acquire.store(false, Ordering::SeqCst);
        drop(thread);
    }

    #[test]
    fn wake_reclaim_nudges_idle_worker_immediately() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let worker = Arc::new(Mock::default());
        let thread = PresentThread::spawn_with(worker.clone(), Duration::from_secs(5)).unwrap();
        worker.retired_left.store(1, Ordering::SeqCst);
        thread.wake_reclaim();
        let drained = worker.drained.0.lock().unwrap();
        let (drained, wait) = worker.drained.1.wait_timeout_while(drained, Duration::from_secs(2), |d| !*d).unwrap();
        assert!(*drained && !wait.timed_out());
        drop(drained);
        drop(thread);
        assert_eq!(worker.reclaims.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_concurrent_stop_returns_only_after_the_thread_has_exited() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let worker = Arc::new(Mock::default());
        worker.stall_acquire.store(true, Ordering::SeqCst);
        let thread = Arc::new(PresentThread::spawn_with(worker.clone(), Duration::from_millis(20)).unwrap());
        assert!(thread.acquire(SwapchainHandle::from_parts(0, 1), None).is_err(), "the stalled acquire keeps the thread busy");
        let first = {
            let thread = Arc::clone(&thread);
            std::thread::spawn(move || thread.stop())
        };
        std::thread::sleep(Duration::from_millis(40));
        thread.stop();
        assert!(
            worker.log().iter().any(|l| l.starts_with("acquire")),
            "the second stop returned while the thread was still running its job"
        );
        assert!(thread.handle.lock().unwrap().is_none());
        first.join().unwrap();
    }

    #[test]
    fn timeouts_are_bounded() {
        assert!(RECLAIM_POLL < Duration::from_millis(100));
        assert!(REPLY_TIMEOUT < Duration::from_secs(60));
        assert!(ACQUIRE_SLICE_NS < u64::MAX && ACQUIRE_SLICE_NS <= 1_000_000_000);
        assert!(ACQUIRE_BUDGET < REPLY_TIMEOUT, "the thread answers before the title gives up");
        let _ = PresentStatus::Ok;
    }
}

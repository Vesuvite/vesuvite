use super::*;

type TpWorkCallback = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void);
type TpTimerCallback = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void);
type TpSimpleCallback = unsafe extern "win64" fn(*mut c_void, *mut c_void);
type Job = Box<dyn FnOnce() + Send>;

const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;

static POOL_UNAVAILABLE: FaultCounter = FaultCounter::new(FaultKind::Fault, "infra", "pool_unavailable")
    .what("threadpool or timer scheduler unavailable");

#[cfg(test)]
thread_local! {
    static FAIL_SPAWN_AFTER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static POOL_FORCED_UNAVAILABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn spawn_infra_thread(
    name: String,
    body: impl FnOnce() + Send + 'static,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    #[cfg(test)]
    {
        let inject = FAIL_SPAWN_AFTER.with(|c| match c.get() {
            Some(0) => {
                c.set(None);
                true
            }
            Some(n) => {
                c.set(Some(n - 1));
                false
            }
            None => false,
        });
        if inject {
            return Err(std::io::Error::other("injected thread spawn failure"));
        }
    }
    std::thread::Builder::new().name(name).spawn(body)
}

fn fail_pool_unavailable(reason: &str) {
    set_last_error(ERROR_NOT_ENOUGH_MEMORY);
    let nth = POOL_UNAVAILABLE.hit();
    if should_warn_pow2(nth) {
        tracing::warn!(reason, nth, "threadpool or timer scheduler unavailable");
    }
}

struct PoolQueue {
    jobs: VecDeque<Job>,
    shutdown: bool,
}

type PoolShared = (Mutex<PoolQueue>, Condvar);

struct ThreadPool {
    queue: Arc<PoolShared>,
    workers: usize,
}

fn worker_loop(shared: Arc<PoolShared>) {
    let _ = vesuvite_loader::linux::teb::init_thread_teb();
    loop {
        let job = {
            let (lock, cv) = &*shared;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = guard.jobs.pop_front() {
                    break Some(job);
                }
                if guard.shutdown {
                    break None;
                }
                guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        };
        match job {
            Some(job) => job(),
            None => return,
        }
    }
}

fn spawn_workers(queue: &Arc<PoolShared>, workers: usize) -> std::io::Result<()> {
    let mut handles = Vec::with_capacity(workers);
    for i in 0..workers {
        let shared = Arc::clone(queue);
        match spawn_infra_thread(format!("win32-tp-{i}"), move || worker_loop(shared)) {
            Ok(handle) => handles.push(handle),
            Err(err) => {
                {
                    let (lock, cv) = &**queue;
                    lock.lock().unwrap_or_else(|e| e.into_inner()).shutdown = true;
                    cv.notify_all();
                }
                for handle in handles {
                    let _ = handle.join();
                }
                return Err(err);
            }
        }
    }
    Ok(())
}

impl ThreadPool {
    fn start() -> std::io::Result<Self> {
        let queue = Arc::new((
            Mutex::new(PoolQueue {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let workers = (online_cpu_count() as usize).clamp(2, 8);
        spawn_workers(&queue, workers)?;
        Ok(ThreadPool { queue, workers })
    }

    fn try_global() -> Result<&'static Self, &'static str> {
        static POOL: OnceLock<Result<ThreadPool, String>> = OnceLock::new();
        #[cfg(test)]
        if POOL_FORCED_UNAVAILABLE.with(|c| c.get()) {
            return Err("injected pool unavailability");
        }
        POOL.get_or_init(|| {
            ThreadPool::start()
                .inspect(|pool| tracing::debug!(workers = pool.workers, "win32 threadpool started"))
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(String::as_str)
    }

    fn submit(&self, job: Job) {
        let (lock, cv) = &*self.queue;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.jobs.push_back(job);
        cv.notify_one();
    }
}

pub(crate) fn start_threadpool() -> std::io::Result<()> {
    ThreadPool::try_global()
        .map(|_| ())
        .map_err(std::io::Error::other)
}

pub(crate) fn start_timer_scheduler() -> std::io::Result<()> {
    TimerScheduler::try_global()
        .map(|_| ())
        .map_err(std::io::Error::other)
}

struct TpWork {
    callback: TpWorkCallback,
    context: usize,
    state: Mutex<(usize, usize)>,
    cv: Condvar,
}

struct TpTimerInner {
    due: Option<Instant>,
    period_ms: u32,
    running: usize,
    closed: bool,
}

struct TpTimer {
    callback: TpTimerCallback,
    context: usize,
    state: Mutex<TpTimerInner>,
    cv: Condvar,
}

struct TimerScheduler {
    timers: Arc<(Mutex<Vec<Weak<TpTimer>>>, Condvar)>,
}

impl TimerScheduler {
    fn start(pool: &'static ThreadPool) -> std::io::Result<Self> {
        let timers = Arc::new((Mutex::new(Vec::<Weak<TpTimer>>::new()), Condvar::new()));
        let shared = Arc::clone(&timers);
        spawn_infra_thread("win32-tp-timer".to_owned(), move || {
            loop {
                let now = Instant::now();
                let mut next_due: Option<Instant> = None;
                let mut to_fire: Vec<Arc<TpTimer>> = Vec::new();
                {
                    let (lock, cv) = &*shared;
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    guard.retain(|w| w.strong_count() > 0);
                    for weak in guard.iter() {
                        if let Some(t) = weak.upgrade() {
                            let mut st = t.state.lock().unwrap_or_else(|e| e.into_inner());
                            if st.closed {
                                continue;
                            }
                            if let Some(due) = st.due {
                                if due <= now {
                                    st.running += 1;
                                    if st.period_ms > 0 {
                                        st.due = Some(now + Duration::from_millis(st.period_ms as u64));
                                    } else {
                                        st.due = None;
                                    }
                                    to_fire.push(Arc::clone(&t));
                                } else {
                                    next_due = Some(match next_due {
                                        Some(prev) => prev.min(due),
                                        None => due,
                                    });
                                }
                            }
                        }
                    }
                    if to_fire.is_empty() {
                        match next_due {
                            Some(deadline) => {
                                let wait = deadline.saturating_duration_since(Instant::now());
                                let _ = cv.wait_timeout(guard, wait.max(Duration::from_millis(1)));
                            }
                            None => {
                                drop(cv.wait(guard));
                            }
                        }
                        continue;
                    }
                }
                for timer in to_fire {
                    let ptr = Arc::as_ptr(&timer) as usize;
                    let cb = timer.callback;
                    let ctx = timer.context;
                    pool.submit(Box::new(move || {
                        unsafe { cb(std::ptr::null_mut(), ctx as *mut c_void, ptr as *mut c_void) };
                        let mut st = timer.state.lock().unwrap_or_else(|e| e.into_inner());
                        st.running = st.running.saturating_sub(1);
                        if st.running == 0 {
                            timer.cv.notify_all();
                        }
                    }));
                }
            }
        })?;
        Ok(TimerScheduler { timers })
    }

    fn try_global() -> Result<&'static Self, &'static str> {
        static SCHED: OnceLock<Result<TimerScheduler, String>> = OnceLock::new();
        let pool = ThreadPool::try_global()?;
        SCHED
            .get_or_init(|| TimerScheduler::start(pool).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(String::as_str)
    }

    fn register(&self, timer: &Arc<TpTimer>) {
        let (lock, cv) = &*self.timers;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(Arc::downgrade(timer));
        cv.notify_one();
    }

    fn wake(&self) {
        let (lock, cv) = &*self.timers;
        let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        cv.notify_one();
    }
}

pub(super) unsafe extern "win64" fn create_threadpool_work(
    callback: Option<TpWorkCallback>,
    context: *mut c_void,
    _env: *mut c_void,
) -> *mut c_void {
    let Some(cb) = callback else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    if let Err(reason) = ThreadPool::try_global() {
        fail_pool_unavailable(reason);
        return std::ptr::null_mut();
    }
    let work = Arc::new(TpWork {
        callback: cb,
        context: context as usize,
        state: Mutex::new((0, 0)),
        cv: Condvar::new(),
    });
    Arc::into_raw(work) as *mut c_void
}

pub(super) unsafe extern "win64" fn submit_threadpool_work(work_ptr: *mut c_void) {
    if work_ptr.is_null() {
        return;
    }
    let pool = match ThreadPool::try_global() {
        Ok(pool) => pool,
        Err(reason) => {
            fail_pool_unavailable(reason);
            return;
        }
    };
    let work = unsafe {
        Arc::increment_strong_count(work_ptr as *const TpWork);
        Arc::from_raw(work_ptr as *const TpWork)
    };
    {
        let mut st = work.state.lock().unwrap_or_else(|e| e.into_inner());
        st.0 += 1;
    }
    let raw_ptr = work_ptr as usize;
    pool.submit(Box::new(move || {
        {
            let mut st = work.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.0 == 0 {
                return;
            }
            st.0 -= 1;
            st.1 += 1;
        }
        unsafe {
            (work.callback)(
                std::ptr::null_mut(),
                work.context as *mut c_void,
                raw_ptr as *mut c_void,
            )
        };
        let mut st = work.state.lock().unwrap_or_else(|e| e.into_inner());
        st.1 = st.1.saturating_sub(1);
        if st.0 == 0 && st.1 == 0 {
            work.cv.notify_all();
        }
    }));
}

pub(super) unsafe extern "win64" fn wait_for_threadpool_work_callbacks(
    work_ptr: *mut c_void,
    cancel_pending: i32,
) {
    if work_ptr.is_null() {
        return;
    }
    let work = unsafe { &*(work_ptr as *const TpWork) };
    let mut st = work.state.lock().unwrap_or_else(|e| e.into_inner());
    if cancel_pending != 0 {
        st.0 = 0;
    }
    while st.0 > 0 || st.1 > 0 {
        st = work.cv.wait(st).unwrap_or_else(|e| e.into_inner());
    }
}

pub(super) unsafe extern "win64" fn close_threadpool_work(work_ptr: *mut c_void) {
    if !work_ptr.is_null() {
        unsafe { drop(Arc::from_raw(work_ptr as *const TpWork)) };
    }
}

pub(super) unsafe extern "win64" fn create_threadpool_timer(
    callback: Option<TpTimerCallback>,
    context: *mut c_void,
    _env: *mut c_void,
) -> *mut c_void {
    let Some(cb) = callback else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    let sched = match TimerScheduler::try_global() {
        Ok(sched) => sched,
        Err(reason) => {
            fail_pool_unavailable(reason);
            return std::ptr::null_mut();
        }
    };
    let timer = Arc::new(TpTimer {
        callback: cb,
        context: context as usize,
        state: Mutex::new(TpTimerInner {
            due: None,
            period_ms: 0,
            running: 0,
            closed: false,
        }),
        cv: Condvar::new(),
    });
    sched.register(&timer);
    Arc::into_raw(timer) as *mut c_void
}

pub(super) unsafe extern "win64" fn set_threadpool_timer(
    timer_ptr: *mut c_void,
    due_time: *const FileTime,
    ms_period: u32,
    _ms_window_length: u32,
) {
    if timer_ptr.is_null() {
        return;
    }
    let timer = unsafe { &*(timer_ptr as *const TpTimer) };
    let deadline = if due_time.is_null() {
        None
    } else {
        let ft = unsafe { *due_time };
        let raw = (((ft.high_date_time as u64) << 32) | (ft.low_date_time as u64)) as i64;
        if raw < 0 {
            let rel_100ns = raw.unsigned_abs();
            Some(Instant::now() + Duration::from_nanos(rel_100ns.saturating_mul(100)))
        } else if raw == 0 {
            Some(Instant::now())
        } else {
            let (secs, nanos) = filetime_to_unix(ft);
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default();
            let target_ns = (secs as i128) * 1_000_000_000 + (nanos as i128);
            let now_ns = now.as_nanos() as i128;
            let delta = (target_ns - now_ns).max(0) as u64;
            Some(Instant::now() + Duration::from_nanos(delta))
        }
    };
    {
        let mut st = timer.state.lock().unwrap_or_else(|e| e.into_inner());
        st.due = deadline;
        st.period_ms = ms_period;
    }
    wake_timer_scheduler();
}

fn wake_timer_scheduler() {
    match TimerScheduler::try_global() {
        Ok(sched) => sched.wake(),
        Err(reason) => fail_pool_unavailable(reason),
    }
}

pub(super) unsafe extern "win64" fn is_threadpool_timer_set(timer_ptr: *mut c_void) -> i32 {
    if timer_ptr.is_null() {
        return 0;
    }
    let timer = unsafe { &*(timer_ptr as *const TpTimer) };
    let st = timer.state.lock().unwrap_or_else(|e| e.into_inner());
    i32::from(st.due.is_some())
}

pub(super) unsafe extern "win64" fn wait_for_threadpool_timer_callbacks(
    timer_ptr: *mut c_void,
    cancel_pending: i32,
) {
    if timer_ptr.is_null() {
        return;
    }
    let timer = unsafe { &*(timer_ptr as *const TpTimer) };
    let mut st = timer.state.lock().unwrap_or_else(|e| e.into_inner());
    if cancel_pending != 0 {
        st.due = None;
        st.period_ms = 0;
    }
    while st.running > 0 {
        st = timer.cv.wait(st).unwrap_or_else(|e| e.into_inner());
    }
}

pub(super) unsafe extern "win64" fn close_threadpool_timer(timer_ptr: *mut c_void) {
    if timer_ptr.is_null() {
        return;
    }
    let timer = unsafe { Arc::from_raw(timer_ptr as *const TpTimer) };
    {
        let mut st = timer.state.lock().unwrap_or_else(|e| e.into_inner());
        st.closed = true;
        st.due = None;
    }
    wake_timer_scheduler();
}

pub(super) unsafe extern "win64" fn try_submit_threadpool_callback(
    callback: Option<TpSimpleCallback>,
    context: *mut c_void,
    _env: *mut c_void,
) -> i32 {
    let Some(cb) = callback else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let pool = match ThreadPool::try_global() {
        Ok(pool) => pool,
        Err(reason) => {
            fail_pool_unavailable(reason);
            return 0;
        }
    };
    let ctx = context as usize;
    pool.submit(Box::new(move || {
        unsafe { cb(std::ptr::null_mut(), ctx as *mut c_void) };
    }));
    1
}

pub(super) unsafe extern "win64" fn callback_may_run_long(_instance: *mut c_void) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn disassociate_current_thread_from_callback(_instance: *mut c_void) {}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_loader::linux::teb::get_last_error;

    unsafe extern "win64" fn noop_work(_: *mut c_void, _: *mut c_void, _: *mut c_void) {}
    unsafe extern "win64" fn noop_simple(_: *mut c_void, _: *mut c_void) {}

    #[test]
    fn start_infra_starts_pool_and_timer_once() {
        crate::start_infra(crate::InfraOptions { wsi: false }).unwrap();
        let pool = ThreadPool::try_global().unwrap();
        let sched = TimerScheduler::try_global().unwrap();
        let (workers, timers) = (pool.workers, Arc::as_ptr(&sched.timers));
        assert!(workers >= 2);
        crate::start_infra(crate::InfraOptions { wsi: false }).unwrap();
        let again = ThreadPool::try_global().unwrap();
        assert!(std::ptr::eq(pool, again));
        assert_eq!(again.workers, workers);
        assert_eq!(Arc::as_ptr(&TimerScheduler::try_global().unwrap().timers), timers);
        assert!(start_threadpool().is_ok() && start_timer_scheduler().is_ok());
    }

    #[test]
    fn pool_error_makes_create_work_fail_with_not_enough_memory() {
        let before = POOL_UNAVAILABLE.get();
        POOL_FORCED_UNAVAILABLE.with(|c| c.set(true));
        set_last_error(0);
        let work = unsafe { create_threadpool_work(Some(noop_work), std::ptr::null_mut(), std::ptr::null_mut()) };
        assert!(work.is_null());
        assert_eq!(get_last_error(), ERROR_NOT_ENOUGH_MEMORY);
        set_last_error(0);
        let timer = unsafe { create_threadpool_timer(Some(noop_work), std::ptr::null_mut(), std::ptr::null_mut()) };
        assert!(timer.is_null());
        assert_eq!(get_last_error(), ERROR_NOT_ENOUGH_MEMORY);
        set_last_error(0);
        let ok = unsafe { try_submit_threadpool_callback(Some(noop_simple), std::ptr::null_mut(), std::ptr::null_mut()) };
        assert_eq!(ok, 0);
        assert_eq!(get_last_error(), ERROR_NOT_ENOUGH_MEMORY);
        POOL_FORCED_UNAVAILABLE.with(|c| c.set(false));
        assert!(POOL_UNAVAILABLE.get() >= before + 3);
        let work = unsafe { create_threadpool_work(Some(noop_work), std::ptr::null_mut(), std::ptr::null_mut()) };
        assert!(!work.is_null());
        unsafe { close_threadpool_work(work) };
    }

    #[test]
    fn failed_worker_spawn_fails_start_and_joins_spawned_workers() {
        let queue = Arc::new((
            Mutex::new(PoolQueue {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        FAIL_SPAWN_AFTER.with(|c| c.set(Some(2)));
        let err = spawn_workers(&queue, 4).unwrap_err();
        assert!(err.to_string().contains("injected"));
        assert_eq!(Arc::strong_count(&queue), 1);
        assert!(queue.0.lock().unwrap().shutdown);
    }

    #[test]
    fn failed_timer_thread_spawn_fails_scheduler_start() {
        let pool = ThreadPool::try_global().unwrap();
        FAIL_SPAWN_AFTER.with(|c| c.set(Some(0)));
        assert!(TimerScheduler::start(pool).is_err());
        assert!(FAIL_SPAWN_AFTER.with(|c| c.get()).is_none());
    }
}

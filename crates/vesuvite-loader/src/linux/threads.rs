use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};

use super::LoadedImage;
use crate::DLL_PROCESS_DETACH;

pub type Win64StartRoutine = unsafe extern "win64" fn(*mut c_void) -> u32;

const DLL_THREAD_ATTACH: u32 = 2;
const DLL_THREAD_DETACH: u32 = 3;
const DETACH_DEADLINE: Duration = Duration::from_secs(5);
const MAX_DUMP_FRAMES: usize = 40;

static LIVE_WIN64: AtomicUsize = AtomicUsize::new(0);

pub fn live_title_threads() -> usize {
    LIVE_WIN64.load(Ordering::Acquire)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuspendError {
    Running,
}

pub struct ThreadObject {
    pub exit_code: AtomicU32,
    pub exited: AtomicBool,
    pub tid: AtomicU32,
    pub suspend_count: AtomicI32,
    pub pthread_id: AtomicU64,
    name: Mutex<String>,
    priority: AtomicI32,
    registered: AtomicBool,
    counted: AtomicBool,
    start_gate: Mutex<bool>,
    start_cv: Condvar,
    exit_callbacks: Mutex<Vec<Box<dyn FnOnce() + Send>>>,
}

impl ThreadObject {
    fn new(suspended: bool, on_exit: Option<Box<dyn FnOnce() + Send>>) -> Self {
        let mut callbacks = Vec::new();
        if let Some(cb) = on_exit {
            callbacks.push(cb);
        }
        Self {
            exit_code: AtomicU32::new(0),
            exited: AtomicBool::new(false),
            tid: AtomicU32::new(0),
            suspend_count: AtomicI32::new(i32::from(suspended)),
            pthread_id: AtomicU64::new(0),
            name: Mutex::new(String::new()),
            priority: AtomicI32::new(0),
            registered: AtomicBool::new(false),
            counted: AtomicBool::new(false),
            start_gate: Mutex::new(!suspended),
            start_cv: Condvar::new(),
            exit_callbacks: Mutex::new(callbacks),
        }
    }

    pub fn name(&self) -> String {
        self.name.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn set_name(&self, name: String) {
        *self.name.lock().unwrap_or_else(|e| e.into_inner()) = name;
    }

    pub fn priority(&self) -> i32 {
        self.priority.load(Ordering::Acquire)
    }

    pub fn set_priority(&self, priority: i32) {
        self.priority.store(priority, Ordering::Release);
    }

    pub fn is_registered(&self) -> bool {
        self.registered.load(Ordering::Acquire)
    }

    pub fn mark_registered(&self) {
        self.registered.store(true, Ordering::Release);
    }

    pub fn with_live<R>(&self, f: impl FnOnce() -> R) -> Option<R> {
        let _guard = self
            .exit_callbacks
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.exited.load(Ordering::Acquire) {
            return None;
        }
        Some(f())
    }

    pub fn resume(&self) -> u32 {
        let mut open = self.start_gate.lock().unwrap_or_else(|e| e.into_inner());
        let cur = self.suspend_count.load(Ordering::Acquire);
        if cur <= 0 {
            return 0;
        }
        self.suspend_count.store(cur - 1, Ordering::Release);
        if cur == 1 {
            *open = true;
            self.start_cv.notify_all();
        }
        cur as u32
    }

    pub fn try_suspend(&self) -> Result<u32, SuspendError> {
        let open = self.start_gate.lock().unwrap_or_else(|e| e.into_inner());
        if *open {
            return Err(SuspendError::Running);
        }
        let prev = self.suspend_count.fetch_add(1, Ordering::AcqRel);
        Ok(prev.max(0) as u32)
    }

    pub fn suspend_self(&self) -> u32 {
        let mut open = self.start_gate.lock().unwrap_or_else(|e| e.into_inner());
        let prev = self.suspend_count.fetch_add(1, Ordering::AcqRel);
        *open = false;
        while !*open {
            open = self.start_cv.wait(open).unwrap_or_else(|e| e.into_inner());
        }
        prev.max(0) as u32
    }

    pub fn add_exit_callback(&self, cb: Box<dyn FnOnce() + Send>) {
        if self.exited.load(Ordering::Acquire) {
            cb();
            return;
        }
        let mut list = self
            .exit_callbacks
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.exited.load(Ordering::Acquire) {
            drop(list);
            cb();
        } else {
            list.push(cb);
        }
    }

    fn count_running(&self) {
        if !self.counted.swap(true, Ordering::AcqRel) {
            LIVE_WIN64.fetch_add(1, Ordering::AcqRel);
        }
    }

    pub fn finish(&self, code: u32) {
        let callbacks = {
            let mut list = self
                .exit_callbacks
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if self.exited.load(Ordering::Acquire) {
                return;
            }
            self.exit_code.store(code, Ordering::Release);
            self.exited.store(true, Ordering::Release);
            if self.counted.swap(false, Ordering::AcqRel) {
                LIVE_WIN64.fetch_sub(1, Ordering::AcqRel);
            }
            std::mem::take(&mut *list)
        };
        for cb in callbacks {
            cb();
        }
    }
}

struct CurrentThread {
    obj: Arc<ThreadObject>,
    adopted: bool,
}

impl Drop for CurrentThread {
    fn drop(&mut self) {
        if self.adopted && !self.obj.exited.load(Ordering::Acquire) {
            self.obj.finish(0);
        }
    }
}

thread_local! {
    static CURRENT_THREAD: std::cell::RefCell<Option<CurrentThread>> = const { std::cell::RefCell::new(None) };
}

pub fn current_or_register_thread() -> Arc<ThreadObject> {
    CURRENT_THREAD.with(|slot| {
        if let Some(cur) = slot.borrow().as_ref() {
            return Arc::clone(&cur.obj);
        }
        let obj = Arc::new(ThreadObject::new(false, None));
        let tid = unsafe { libc::syscall(libc::SYS_gettid) as u32 };
        let pthread = unsafe { libc::pthread_self() as u64 };
        obj.tid.store(tid, Ordering::Release);
        obj.pthread_id.store(pthread, Ordering::Release);
        *slot.borrow_mut() = Some(CurrentThread {
            obj: Arc::clone(&obj),
            adopted: true,
        });
        obj
    })
}

pub fn finish_current_thread(code: u32) {
    super::teb::teardown_current_thread_teb();
    let cur = CURRENT_THREAD.with(|slot| slot.borrow_mut().take());
    if let Some(cur) = cur {
        cur.obj.finish(code);
    }
}

struct ThreadBootstrap {
    entry: Win64StartRoutine,
    param: usize,
    handle_obj: Arc<ThreadObject>,
    ready: Arc<(Mutex<bool>, Condvar)>,
}

static DETACH_HOOK_ONCE: Once = Once::new();

fn ensure_detach_hook() {
    DETACH_HOOK_ONCE.call_once(|| {
        super::teb::set_thread_detach_hook(on_thread_detach);
    });
}

fn on_thread_detach() {
    notify_attached_images(DLL_THREAD_DETACH);
}

extern "C" fn thread_trampoline(arg: *mut c_void) -> *mut c_void {
    let bootstrap = unsafe { Box::from_raw(arg.cast::<ThreadBootstrap>()) };
    let _ = super::teb::init_thread_teb();
    let tid = unsafe { libc::syscall(libc::SYS_gettid) as u32 };
    bootstrap.handle_obj.tid.store(tid, Ordering::Release);
    CURRENT_THREAD.with(|slot| {
        *slot.borrow_mut() = Some(CurrentThread {
            obj: Arc::clone(&bootstrap.handle_obj),
            adopted: false,
        });
    });
    {
        let (lock, cv) = &*bootstrap.ready;
        let mut ready = lock.lock().unwrap_or_else(|e| e.into_inner());
        *ready = true;
        cv.notify_all();
    }
    {
        let mut started = bootstrap
            .handle_obj
            .start_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while !*started {
            started = bootstrap
                .handle_obj
                .start_cv
                .wait(started)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
    bootstrap.handle_obj.count_running();
    notify_attached_images(DLL_THREAD_ATTACH);
    let code = unsafe { (bootstrap.entry)(bootstrap.param as *mut c_void) };
    super::teb::teardown_current_thread_teb();
    CURRENT_THREAD.with(|slot| {
        let _ = slot.borrow_mut().take();
    });
    bootstrap.handle_obj.finish(code);
    null_mut()
}

pub fn spawn_win64_thread(
    entry: Win64StartRoutine,
    param: *mut c_void,
    stack_size: usize,
    suspended: bool,
    on_exit: Option<Box<dyn FnOnce() + Send>>,
) -> Result<Arc<ThreadObject>> {
    ensure_detach_hook();
    super::signal::install_signal_handlers();

    let handle_obj = Arc::new(ThreadObject::new(suspended, on_exit));
    let ready = Arc::new((Mutex::new(false), Condvar::new()));
    let bootstrap = Box::new(ThreadBootstrap {
        entry,
        param: param as usize,
        handle_obj: handle_obj.clone(),
        ready: ready.clone(),
    });
    let raw = Box::into_raw(bootstrap);

    let mut attr: libc::pthread_attr_t = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::pthread_attr_init(&mut attr) };
    if rc != 0 {
        unsafe { drop(Box::from_raw(raw)) };
        bail!("pthread_attr_init failed: {rc}");
    }
    let _ = unsafe { libc::pthread_attr_setstacksize(&mut attr, stack_size.max(1 << 20)) };
    let _ = unsafe { libc::pthread_attr_setdetachstate(&mut attr, libc::PTHREAD_CREATE_DETACHED) };

    let mut pthread: libc::pthread_t = 0;
    let create_rc =
        unsafe { libc::pthread_create(&mut pthread, &attr, thread_trampoline, raw.cast()) };
    unsafe { libc::pthread_attr_destroy(&mut attr) };
    if create_rc != 0 {
        unsafe { drop(Box::from_raw(raw)) };
        bail!("pthread_create failed: {create_rc}");
    }
    handle_obj
        .pthread_id
        .store(pthread as u64, Ordering::Release);

    let (lock, cv) = &*ready;
    let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
    while !*done {
        done = cv.wait(done).unwrap_or_else(|e| e.into_inner());
    }
    Ok(handle_obj)
}

struct Mapped {
    image: Arc<LoadedImage>,
    attached: bool,
    quiet: bool,
}

static IMAGES: Mutex<Vec<Mapped>> = Mutex::new(Vec::new());
static EXITING: AtomicBool = AtomicBool::new(false);

fn images() -> std::sync::MutexGuard<'static, Vec<Mapped>> {
    IMAGES.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn mapped(image: &LoadedImage) {
    ensure_detach_hook();
    let image = Arc::new(image.clone());
    let mut list = images();
    list.retain(|m| m.image.base() != image.base());
    list.push(Mapped {
        image,
        attached: false,
        quiet: false,
    });
}

pub fn unmapped(base: usize) {
    images().retain(|m| m.image.base() != base);
}

pub fn attached(base: usize) {
    ensure_detach_hook();
    {
        let mut list = images();
        if let Some(i) = list.iter().position(|m| m.image.base() == base) {
            let mut m = list.remove(i);
            m.attached = true;
            list.push(m);
        }
    }
    static AT_EXIT: Once = Once::new();
    AT_EXIT.call_once(|| unsafe {
        libc::atexit(detach_all);
    });
}

pub fn detached(base: usize) {
    if let Some(m) = images().iter_mut().find(|m| m.image.base() == base) {
        m.attached = false;
    }
}

pub fn disable_thread_calls(base: usize) -> Option<bool> {
    let mut list = images();
    let m = list.iter_mut().find(|m| m.image.base() == base)?;
    if m.image.info().tls.is_some() {
        return Some(false);
    }
    m.quiet = true;
    Some(true)
}

pub(crate) fn notify_attached_images(reason: u32) {
    if EXITING.load(Ordering::SeqCst) {
        return;
    }
    let notify: Vec<_> = images()
        .iter()
        .filter(|m| m.attached)
        .map(|m| (m.image.clone(), !m.quiet))
        .collect();
    if notify.is_empty() {
        return;
    }
    let call_one = |(image, dll_main): &(Arc<LoadedImage>, bool)| {
        unsafe { image.notify(reason, *dll_main, null_mut()) };
    };
    if reason == DLL_THREAD_ATTACH {
        notify.iter().for_each(call_one);
    } else {
        notify.iter().rev().for_each(call_one);
    }
}

static TRIPWIRE_LOCK: Mutex<()> = Mutex::new(());
static TRIPWIRE_IS_COORDINATOR: AtomicUsize = AtomicUsize::new(0);
static TRIPWIRE_CLAIM_AND_ARM: AtomicUsize = AtomicUsize::new(0);
static TRIPWIRE_END: AtomicUsize = AtomicUsize::new(0);
static TRIPWIRE_ARMED: AtomicBool = AtomicBool::new(false);

unsafe extern "C" {
    fn on_exit(f: extern "C" fn(libc::c_int, *mut c_void), arg: *mut c_void) -> libc::c_int;
}

pub fn arm_exit_tripwire(
    is_coordinator: fn() -> bool,
    claim_and_arm: fn(i32) -> bool,
    end_claimed: fn(i32) -> !,
) -> std::io::Result<()> {
    let _guard = TRIPWIRE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if TRIPWIRE_ARMED.load(Ordering::Acquire) {
        return Ok(());
    }
    TRIPWIRE_IS_COORDINATOR.store(is_coordinator as usize, Ordering::Release);
    TRIPWIRE_CLAIM_AND_ARM.store(claim_and_arm as usize, Ordering::Release);
    TRIPWIRE_END.store(end_claimed as usize, Ordering::Release);
    let rc = unsafe { on_exit(exit_tripwire, null_mut()) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        return Err(err);
    }
    TRIPWIRE_ARMED.store(true, Ordering::Release);
    Ok(())
}

extern "C" fn exit_tripwire(status: libc::c_int, _arg: *mut c_void) {
    let is_coordinator_ptr = TRIPWIRE_IS_COORDINATOR.load(Ordering::Acquire);
    let claim_and_arm_ptr = TRIPWIRE_CLAIM_AND_ARM.load(Ordering::Acquire);
    let end_ptr = TRIPWIRE_END.load(Ordering::Acquire);
    if is_coordinator_ptr == 0 || claim_and_arm_ptr == 0 || end_ptr == 0 {
        loop {
            std::thread::park();
        }
    }
    let is_coordinator =
        unsafe { std::mem::transmute::<usize, fn() -> bool>(is_coordinator_ptr) };
    let claim_and_arm =
        unsafe { std::mem::transmute::<usize, fn(i32) -> bool>(claim_and_arm_ptr) };
    let end_claimed = unsafe { std::mem::transmute::<usize, fn(i32) -> !>(end_ptr) };
    if is_coordinator() {
        end_claimed(status)
    }
    if !claim_and_arm(status) {
        loop {
            std::thread::park();
        }
    }
    vesuvite_core::invariant_failed!(
        "loader.exit",
        "raw_exit_with_live_threads",
        "status={} live_title_threads={}",
        status,
        live_title_threads()
    );
    end_claimed(status)
}

extern "C" fn detach_all() {
    if TRIPWIRE_ARMED.load(Ordering::Acquire) {
        return;
    }
    drop(std::thread::spawn(|| {
        std::thread::sleep(DETACH_DEADLINE);
        vesuvite_core::log_queue::flush();
        unsafe { libc::_exit(1) };
    }));
    detach_title_images();
}

pub fn detach_title_images() {
    let attached: Vec<_> = images()
        .iter_mut()
        .filter(|m| m.attached)
        .map(|m| {
            m.attached = false;
            m.image.clone()
        })
        .collect();
    let (dlls, exes): (Vec<_>, Vec<_>) =
        attached.into_iter().rev().partition(|i| i.info().is_dll());
    EXITING.store(true, Ordering::SeqCst);
    let images: Vec<_> = dlls.iter().chain(&exes).collect();
    if images.is_empty() {
        return;
    }
    tracing::info!(
        images = images.len(),
        "process exit: detaching title images"
    );
    with_detach_teb(|| {
        for image in images {
            unsafe {
                image.notify(
                    DLL_PROCESS_DETACH,
                    true,
                    std::ptr::without_provenance_mut(1),
                )
            };
        }
    });
}

fn with_detach_teb<R>(run: impl FnOnce() -> R) -> Option<R> {
    if let Err(err) = super::teb::try_ensure_current_thread_teb() {
        vesuvite_core::invariant_failed!(
            "loader.threads",
            "detach_teb_failed",
            "failed to initialize TEB before DLL_PROCESS_DETACH: {err}"
        );
        return None;
    }
    Some(run())
}

struct DumpSlot {
    frames: UnsafeCell<[u64; MAX_DUMP_FRAMES]>,
    count: AtomicUsize,
}

unsafe impl Sync for DumpSlot {}

static DUMP_LOCK: Mutex<()> = Mutex::new(());
static DUMP_STATE: AtomicU32 = AtomicU32::new(0);
static DUMP_TARGET_TID: AtomicI32 = AtomicI32::new(0);
static DUMP_SLOT: DumpSlot = DumpSlot {
    frames: UnsafeCell::new([0; MAX_DUMP_FRAMES]),
    count: AtomicUsize::new(0),
};

pub fn on_stack_dump_signal(ucontext: *const libc::ucontext_t) {
    if ucontext.is_null() {
        return;
    }
    let tid = unsafe { libc::syscall(libc::SYS_gettid) as i32 };
    if DUMP_TARGET_TID.load(Ordering::Acquire) != tid {
        return;
    }
    if DUMP_STATE
        .compare_exchange(1, 3, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let ctx = unsafe { super::signal::ucontext_to_win64(&*ucontext) };
    let (low, high) = super::seh::current_stack_bounds();
    let buf = unsafe { &mut *DUMP_SLOT.frames.get() };
    let n = super::seh::unwind_into(ctx, low, high, buf);
    DUMP_SLOT.count.store(n, Ordering::Release);
    DUMP_STATE.store(2, Ordering::Release);
}

pub fn dump_stacks_on_schedule() {
    let Ok(list) = std::env::var("VSV_STACKS") else {
        return;
    };
    let mut times: Vec<f64> = list
        .split(',')
        .filter_map(|t| t.trim().parse().ok())
        .collect();
    times.sort_by(f64::total_cmp);
    let start = Instant::now();
    std::thread::spawn(move || {
        for t in times {
            let at = Duration::from_secs_f64(t.max(0.0));
            std::thread::sleep(at.saturating_sub(start.elapsed()));
            dump_stacks();
        }
    });
}

pub fn dump_stacks() {
    super::signal::install_signal_handlers();
    let _guard = DUMP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pid = unsafe { libc::getpid() };
    let me = unsafe { libc::syscall(libc::SYS_gettid) as libc::pid_t };
    let Ok(entries) = std::fs::read_dir("/proc/self/task") else {
        return;
    };
    let mut tids: Vec<libc::pid_t> = entries
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.parse::<libc::pid_t>().ok())
        .filter(|&tid| tid != me)
        .collect();
    tids.sort_unstable();
    vesuvite_core::note!("vesuvite: stacks of {} threads", tids.len());
    for tid in tids {
        DUMP_SLOT.count.store(0, Ordering::Relaxed);
        DUMP_TARGET_TID.store(tid, Ordering::Release);
        DUMP_STATE.store(1, Ordering::Release);
        let rc = unsafe { libc::syscall(libc::SYS_tgkill, pid, tid, libc::SIGUSR2) };
        let mut local_frames = [0u64; MAX_DUMP_FRAMES];
        let mut n = 0usize;
        if rc == 0 {
            let deadline = Instant::now() + Duration::from_millis(50);
            while DUMP_STATE.load(Ordering::Acquire) != 2 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_micros(500));
            }
            if DUMP_STATE
                .compare_exchange(1, 0, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                while DUMP_STATE.load(Ordering::Acquire) == 3 {
                    std::hint::spin_loop();
                }
                if DUMP_STATE.load(Ordering::Acquire) == 2 {
                    n = DUMP_SLOT.count.load(Ordering::Acquire).min(MAX_DUMP_FRAMES);
                    let src = unsafe { &*DUMP_SLOT.frames.get() };
                    local_frames[..n].copy_from_slice(&src[..n]);
                }
            }
        }
        DUMP_TARGET_TID.store(0, Ordering::Release);
        DUMP_STATE.store(0, Ordering::Release);
        let name = std::fs::read_to_string(format!("/proc/self/task/{tid}/comm"))
            .map(|s| s.trim().to_owned())
            .unwrap_or_default();
        vesuvite_core::note!("  thread {tid} \"{name}\"");
        for (i, &pc) in local_frames[..n].iter().enumerate() {
            vesuvite_core::note!("    #{i:<2} {}", super::locate(pc as usize));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linux::teb;
    use std::sync::mpsc;

    const WAIT: Duration = Duration::from_secs(5);

    const CHILD_DEADLINE: Duration = Duration::from_secs(10);

    static SPAWN_SERIAL: Mutex<()> = Mutex::new(());

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        SPAWN_SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    extern "C" fn child_atexit() {
        unsafe { libc::write(1, b"ATEEXIT_RAN\n".as_ptr().cast(), 12) };
    }

    fn child_claim_and_arm(_status: i32) -> bool {
        unsafe { libc::write(1, b"CLAIMED_AND_ARMED\n".as_ptr().cast(), 18) };
        true
    }

    fn child_end(code: i32) -> ! {
        unsafe {
            libc::write(1, b"TRIPWIRE_END\n".as_ptr().cast(), 13);
            if EXITING.load(Ordering::SeqCst) {
                libc::write(1, b"DETACH_RAN\n".as_ptr().cast(), 11);
            }
            libc::_exit(code)
        }
    }

    fn run_child(test: &str, var: &str) -> (Option<i32>, String) {
        use std::io::Read;
        use std::process::Stdio;
        let mut child = std::process::Command::new(std::env::current_exe().expect("current_exe"))
            .args(["--exact", test, "--nocapture"])
            .env(var, "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn child");
        let mut stdout_pipe = child.stdout.take().expect("child stdout");
        let mut stderr_pipe = child.stderr.take().expect("child stderr");
        let stdout_reader = std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = stdout_pipe.read_to_end(&mut buf);
            buf
        });
        let stderr_reader = std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = stderr_pipe.read_to_end(&mut buf);
            buf
        });
        let pid = child.id() as libc::pid_t;
        let (done_tx, done_rx) = mpsc::channel();
        let reaper = std::thread::spawn(move || {
            let _ = done_tx.send(child.wait().expect("wait child"));
        });
        let status = match done_rx.recv_timeout(CHILD_DEADLINE) {
            Ok(status) => status,
            Err(_) => {
                unsafe { libc::kill(pid, libc::SIGKILL) };
                let _ = reaper.join();
                panic!("child {test} exceeded {CHILD_DEADLINE:?} and was killed");
            }
        };
        let _ = reaper.join();
        let stdout = stdout_reader.join().expect("stdout reader");
        let _ = stderr_reader.join();
        (
            status.code(),
            String::from_utf8_lossy(&stdout).into_owned(),
        )
    }

    #[derive(Default)]
    struct Ctx {
        phase: AtomicU32,
        prev: AtomicU32,
        obj: Mutex<Option<Arc<ThreadObject>>>,
    }

    unsafe extern "win64" fn mark_ran(param: *mut c_void) -> u32 {
        unsafe { &*param.cast::<Ctx>() }
            .phase
            .store(2, Ordering::Release);
        0
    }

    unsafe extern "win64" fn noop(_param: *mut c_void) -> u32 {
        0
    }

    unsafe extern "win64" fn suspend_self_entry(param: *mut c_void) -> u32 {
        let ctx = unsafe { &*param.cast::<Ctx>() };
        let me = current_or_register_thread();
        *ctx.obj.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&me));
        ctx.phase.store(1, Ordering::Release);
        ctx.prev.store(me.suspend_self(), Ordering::Release);
        ctx.phase.store(2, Ordering::Release);
        0
    }

    fn spawn(
        entry: Win64StartRoutine,
        ctx: &Ctx,
        suspended: bool,
    ) -> (Arc<ThreadObject>, mpsc::Receiver<()>) {
        let (tx, rx) = mpsc::channel();
        let obj = spawn_win64_thread(
            entry,
            std::ptr::from_ref(ctx).cast_mut().cast(),
            0,
            suspended,
            Some(Box::new(move || {
                let _ = tx.send(());
            })),
        )
        .expect("spawn_win64_thread");
        (obj, rx)
    }

    #[test]
    fn process_detach_runs_with_a_teb_on_a_fresh_host_thread() {
        let addr = |t: Option<*mut teb::Teb>| t.map_or(0, |t| t as usize);
        let (before, inside, gs_self, after) = std::thread::spawn(move || {
            let before = addr(teb::current_teb());
            let (inside, gs_self) = with_detach_teb(|| {
                let gs_self: usize;
                unsafe { std::arch::asm!("mov {}, gs:[0x30]", out(reg) gs_self) };
                (addr(teb::current_teb()), gs_self)
            })
            .expect("detach TEB");
            (before, inside, gs_self, addr(teb::current_teb()))
        })
        .join()
        .expect("host thread");
        assert_eq!(before, 0);
        assert_ne!(inside, 0);
        assert_eq!(inside, after);
        assert_eq!(gs_self, inside);
    }

    #[test]
    fn process_detach_skips_callbacks_and_counts_invariant_on_teb_failure() {
        let count = || {
            vesuvite_core::faults::snapshot()
                .iter()
                .find(|r| (r.subsystem, r.name) == ("loader.threads", "detach_teb_failed"))
                .map_or(0, |r| r.count)
        };
        let before = count();
        let ran = std::thread::spawn(|| {
            teb::FORCE_TEB_INIT_FAIL.with(|f| f.set(true));
            with_detach_teb(|| true)
        })
        .join()
        .expect("host thread must not panic on TEB failure");
        assert_eq!(ran, None);
        assert!(count() > before);
    }

    #[test]
    fn process_detach_cleans_up_partial_teb_on_static_tls_failure() {
        let count = || {
            vesuvite_core::faults::snapshot()
                .iter()
                .find(|r| (r.subsystem, r.name) == ("loader.threads", "detach_teb_failed"))
                .map_or(0, |r| r.count)
        };
        let fake_base = usize::MAX - 0x1000;
        teb::register_test_static_tls(fake_base, 32);
        teb::register_test_static_tls(fake_base, 48);
        let before = count();
        let (ran, teb_after, leftovers, retry) = std::thread::spawn(|| {
            teb::FORCE_STATIC_TLS_ALLOC_FAIL.with(|f| f.set(Some(1)));
            let ran = with_detach_teb(|| true);
            let teb_after = teb::current_teb().map_or(0, |t| t as usize);
            let leftovers = teb::current_thread_leftovers();
            teb::FORCE_STATIC_TLS_ALLOC_FAIL.with(|f| f.set(None));
            let retry = with_detach_teb(|| teb::current_teb().is_some());
            (ran, teb_after, leftovers, retry)
        })
        .join()
        .expect("host thread must not panic on static TLS failure");
        teb::unregister_static_tls(fake_base);
        assert_eq!(ran, None);
        assert!(count() > before);
        assert_eq!(teb_after, 0);
        assert_eq!(
            leftovers,
            (0, 0, 0),
            "(LIVE_TEBS entries, gs base, TEB key value)"
        );
        assert_eq!(retry, Some(true));
    }

    #[test]
    fn live_title_threads_counts_spawned_until_finish() {
        let _serial = serial();
        let base = live_title_threads();
        let ctx = Ctx::default();
        let (obj, exited) = spawn(suspend_self_entry, &ctx, false);
        let deadline = Instant::now() + WAIT;
        while obj.suspend_count.load(Ordering::Acquire) == 0 {
            assert!(Instant::now() < deadline, "thread never self-suspended");
            std::thread::yield_now();
        }
        assert_eq!(live_title_threads(), base + 1);
        assert_eq!(obj.resume(), 1);
        exited.recv_timeout(WAIT).expect("thread exit");
        assert_eq!(live_title_threads(), base);
        obj.finish(1);
        assert_eq!(live_title_threads(), base);

        let adopted = ThreadObject::new(false, None);
        adopted.finish(0);
        assert_eq!(live_title_threads(), base);
    }

    #[test]
    fn tripwire_parks_raw_exit_and_routes_status_to_end() {
        let (code, stdout) = run_child(
            "linux::threads::tests::tripwire_exit_child",
            "VSV_TRIPWIRE_CHILD",
        );
        assert_eq!(code, Some(7), "stdout: {stdout}");
        let armed = stdout.find("CLAIMED_AND_ARMED");
        let ended = stdout.find("TRIPWIRE_END");
        assert!(armed.is_some() && ended.is_some(), "stdout: {stdout}");
        assert!(armed < ended, "stdout: {stdout}");
        assert!(!stdout.contains("ATEEXIT_RAN"), "stdout: {stdout}");
    }

    #[test]
    fn tripwire_routes_coordinator_reentry_to_end_even_when_ending() {
        let (code, stdout) = run_child(
            "linux::threads::tests::tripwire_coordinator_reentry_child",
            "VSV_TRIPWIRE_COORDINATOR_CHILD",
        );
        assert_eq!(code, Some(0), "stdout: {stdout}");
        assert!(stdout.contains("COORDINATOR_TAIL"), "stdout: {stdout}");
        assert!(!stdout.contains("CLAIMED_AND_ARMED"), "stdout: {stdout}");
        assert!(!stdout.contains("ATEEXIT_RAN"), "stdout: {stdout}");
    }

    #[test]
    fn tripwire_coordinator_reentry_child() {
        if std::env::var_os("VSV_TRIPWIRE_COORDINATOR_CHILD").is_none() {
            return;
        }
        unsafe { libc::atexit(child_atexit) };
        assert!(
            arm_exit_tripwire(
                || true,
                |_| false,
                |_| unsafe {
                    libc::write(1, b"COORDINATOR_TAIL\n".as_ptr().cast(), 17);
                    libc::_exit(0)
                },
            )
            .is_ok()
        );
        unsafe { libc::exit(9) };
    }

    #[test]
    fn tripwire_preempts_detach_all_registered_after_arming() {
        let (code, stdout) = run_child(
            "linux::threads::tests::tripwire_then_detach_all_child",
            "VSV_TRIPWIRE_DETACH_CHILD",
        );
        assert_eq!(code, Some(7), "stdout: {stdout}");
        let armed = stdout.find("CLAIMED_AND_ARMED");
        let ended = stdout.find("TRIPWIRE_END");
        assert!(armed.is_some() && ended.is_some(), "stdout: {stdout}");
        assert!(armed < ended, "stdout: {stdout}");
        assert!(!stdout.contains("ATEEXIT_RAN"), "stdout: {stdout}");
        assert!(!stdout.contains("DETACH_RAN"), "stdout: {stdout}");
    }

    #[test]
    fn tripwire_then_detach_all_child() {
        if std::env::var_os("VSV_TRIPWIRE_DETACH_CHILD").is_none() {
            return;
        }
        unsafe { libc::atexit(child_atexit) };
        assert!(
            arm_exit_tripwire(|| false, child_claim_and_arm, child_end).is_ok()
        );
        unsafe { libc::atexit(detach_all) };
        unsafe { libc::exit(7) };
    }

    #[test]
    fn tripwire_exit_child() {
        if std::env::var_os("VSV_TRIPWIRE_CHILD").is_none() {
            return;
        }
        unsafe { libc::atexit(child_atexit) };
        assert!(
            arm_exit_tripwire(|| false, child_claim_and_arm, child_end).is_ok()
        );
        unsafe { libc::exit(7) };
    }

    #[test]
    fn tripwire_parks_raw_exit_when_already_ending() {
        let (code, stdout) = run_child(
            "linux::threads::tests::tripwire_ending_child",
            "VSV_TRIPWIRE_ENDING_CHILD",
        );
        assert_eq!(code, Some(0), "stdout: {stdout}");
        assert!(stdout.contains("COORDINATOR_DONE"), "stdout: {stdout}");
        assert!(!stdout.contains("ATEEXIT_RAN"), "stdout: {stdout}");
    }

    #[test]
    fn tripwire_ending_child() {
        if std::env::var_os("VSV_TRIPWIRE_ENDING_CHILD").is_none() {
            return;
        }
        unsafe { libc::atexit(child_atexit) };
        assert!(
            arm_exit_tripwire(|| false, |_| false, |_| unreachable!()).is_ok()
        );
        drop(std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(100));
            unsafe {
                libc::write(1, b"COORDINATOR_DONE\n".as_ptr().cast(), 17);
                libc::_exit(0)
            }
        }));
        unsafe { libc::exit(9) };
    }

    #[test]
    fn suspend_before_start_holds_entry_until_resume() {
        let _serial = serial();
        let ctx = Ctx::default();
        let (obj, exited) = spawn(mark_ran, &ctx, true);
        assert_eq!(obj.try_suspend(), Ok(1));
        assert_eq!(obj.suspend_count.load(Ordering::Acquire), 2);
        assert_eq!(obj.resume(), 2);
        assert_eq!(ctx.phase.load(Ordering::Acquire), 0);
        assert_eq!(obj.resume(), 1);
        exited.recv_timeout(WAIT).expect("thread exit");
        assert_eq!(ctx.phase.load(Ordering::Acquire), 2);
        assert_eq!(obj.suspend_count.load(Ordering::Acquire), 0);
    }

    #[test]
    fn try_suspend_on_started_thread_is_running_err() {
        let _serial = serial();
        let ctx = Ctx::default();
        let (obj, exited) = spawn(noop, &ctx, false);
        assert_eq!(obj.try_suspend(), Err(SuspendError::Running));
        assert_eq!(obj.suspend_count.load(Ordering::Acquire), 0);
        exited.recv_timeout(WAIT).expect("thread exit");
        assert_eq!(obj.try_suspend(), Err(SuspendError::Running));
    }

    #[test]
    fn self_suspend_blocks_until_resumed_from_other_thread() {
        let _serial = serial();
        let ctx = Ctx::default();
        let (obj, exited) = spawn(suspend_self_entry, &ctx, false);
        let deadline = Instant::now() + WAIT;
        while obj.suspend_count.load(Ordering::Acquire) == 0 {
            assert!(Instant::now() < deadline, "thread never self-suspended");
            std::thread::yield_now();
        }
        assert_eq!(ctx.phase.load(Ordering::Acquire), 1);
        assert_eq!(obj.try_suspend(), Ok(1));
        assert_eq!(obj.resume(), 2);
        assert_eq!(ctx.phase.load(Ordering::Acquire), 1);
        assert_eq!(obj.resume(), 1);
        exited.recv_timeout(WAIT).expect("thread exit");
        assert_eq!(ctx.phase.load(Ordering::Acquire), 2);
        assert_eq!(ctx.prev.load(Ordering::Acquire), 0);
        assert!(
            ctx.obj
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .is_some_and(|o| Arc::ptr_eq(o, &obj))
        );
    }
}

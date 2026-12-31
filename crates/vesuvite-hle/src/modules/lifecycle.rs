//! The title's life cycle. A console title is never told it is closing:
//! quitting it or launching a new game first suspends it (its suspend
//! routines run, and it has a second to save) and then ends the process.
//! Closing the title's window does the same here; a new launch then starts
//! `vesuvite` again, which waits for this process to be gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread::ThreadId;
use std::time::Duration;

#[cfg(windows)]
use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::GetCurrentProcess;
#[cfg(windows)]
use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, HMENU};
#[cfg(windows)]
use windows_sys::core::{PCSTR, PCWSTR, w};

#[cfg(not(windows))]
type HWND = *mut c_void;
#[cfg(not(windows))]
type HMENU = *mut c_void;
#[cfg(not(windows))]
type HINSTANCE = *mut c_void;
#[cfg(not(windows))]
type PCSTR = *const u8;
#[cfg(not(windows))]
type PCWSTR = *const u16;
#[cfg(not(windows))]
type WPARAM = usize;
#[cfg(not(windows))]
type LPARAM = isize;
#[cfg(not(windows))]
type LRESULT = isize;

use crate::{HleModule, hle_export};

type Routine = extern "win64" fn(quiesced: u8, context: *mut c_void);

// Port of VIctory's constrained-before-quiesced delivery. A desktop host
// does not deliver the constrained notification on a title window close.
type Registration = (usize, Routine, usize);
struct Subscribers {
    entries: Vec<Registration>,
    running: Vec<(usize, ThreadId)>,
}
struct Notifications {
    subscribers: Mutex<Subscribers>,
    done: Condvar,
}
impl Notifications {
    const fn new() -> Self {
        Self { subscribers: Mutex::new(Subscribers { entries: Vec::new(), running: Vec::new() }), done: Condvar::new() }
    }

    fn register(&self, routine: Option<Routine>, context: *mut c_void, out: *mut usize) -> u32 {
        let Some(routine) = routine else { return ERROR_INVALID_PARAMETER };
        if out.is_null() { return ERROR_INVALID_PARAMETER; }
        static NEXT: AtomicUsize = AtomicUsize::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let mut state = self.subscribers.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the title provides room for its token; publish it before the callback can run.
        unsafe { out.write(id) };
        state.entries.push((id, routine, context as usize));
        0
    }

    fn unregister(&self, id: usize) {
        let me = std::thread::current().id();
        let mut state = self.subscribers.lock().unwrap_or_else(|e| e.into_inner());
        state.entries.retain(|entry| entry.0 != id);
        while state.running.iter().any(|t| t.0 == id && t.1 != me) {
            state = self.done.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn notify(&self) {
        let ids: Vec<_> = self.subscribers.lock().unwrap_or_else(|e| e.into_inner()).entries.iter().map(|e| e.0).collect();
        let me = std::thread::current().id();
        for id in ids {
            let mut state = self.subscribers.lock().unwrap_or_else(|e| e.into_inner());
            let Some((_, routine, context)) = state.entries.iter().find(|e| e.0 == id).copied() else { continue };
            state.running.push((id, me));
            drop(state);
            routine(1, context as *mut c_void);
            let mut state = self.subscribers.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = state.running.iter().rposition(|v| *v == (id, me)) { state.running.swap_remove(i); }
            drop(state);
            self.done.notify_all();
        }
    }
}

static CONSTRAINED: Notifications = Notifications::new();
static ROUTINES: Notifications = Notifications::new();

fn constrain_then_suspend(constrained: &Notifications, suspend: &Notifications) {
    constrained.notify();
    suspend.notify();
}

#[cfg(test)]
mod suspend_tests {
    use super::*;

    #[test]
    fn constrain_precedes_quiesce_and_can_cancel_a_later_callback() {
        struct State { suspend: Notifications, cancel: usize, calls: Mutex<Vec<u8>> }
        extern "win64" fn prepare(flag: u8, ctx: *mut c_void) {
            // SAFETY: these callbacks run on this test's thread while the state lives.
            let s = unsafe { &*ctx.cast::<State>() };
            s.calls.lock().unwrap().push(flag);
            s.suspend.unregister(s.cancel);
        }
        extern "win64" fn save(flag: u8, ctx: *mut c_void) {
            // SAFETY: same caller-owned test context as `prepare`.
            unsafe { &*ctx.cast::<State>() }.calls.lock().unwrap().push(1 + flag);
        }
        let mut s = State { suspend: Notifications::new(), cancel: 0, calls: Default::default() };
        let ctx = std::ptr::from_mut(&mut s).cast();
        let constrained = Notifications::new();
        let mut id = 0;
        assert_eq!(constrained.register(Some(prepare), ctx, &mut id), 0);
        assert_eq!(s.suspend.register(Some(save), ctx, &mut s.cancel), 0);
        assert_eq!(s.suspend.register(Some(save), ctx, &mut id), 0);
        constrain_then_suspend(&constrained, &s.suspend);
        assert_eq!(*s.calls.lock().unwrap(), [1, 2]);
    }
}

/// How long the console lets suspend routines run before it ends the title.
const SUSPEND_DEADLINE: Duration = Duration::from_secs(1);

const ERROR_INVALID_PARAMETER: u32 = 87;

pub extern "win64" fn RegisterAppStateChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    ROUTINES.register(routine, context, registration)
}

pub extern "win64" fn UnregisterAppStateChangeNotification(registration: usize) {
    ROUTINES.unregister(registration);
}

pub extern "win64" fn RegisterAppConstrainedChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    CONSTRAINED.register(routine, context, registration)
}

pub extern "win64" fn UnregisterAppConstrainedChangeNotification(registration: usize) {
    CONSTRAINED.unregister(registration);
}

#[cfg(windows)]
const TITLE_PROC: PCWSTR = w!("vesuvite.wndproc");

#[cfg(not(windows))]
const TITLE_PROC_WIDE: &[u16] = &[
    b'l' as u16,
    b'a' as u16,
    b'r' as u16,
    b'p' as u16,
    b'.' as u16,
    b'w' as u16,
    b'n' as u16,
    b'd' as u16,
    b'p' as u16,
    b'r' as u16,
    b'o' as u16,
    b'c' as u16,
    0,
];

pub extern "win64" fn CreateWindowExW(
    ex_style: u32,
    class: PCWSTR,
    name: PCWSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    #[cfg(windows)]
    {
        let (x, y, width, height) = fit(parent, x, y, width, height);
        let hwnd = unsafe {
            wm::CreateWindowExW(
                ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
            )
        };
        hook(hwnd);
        hwnd
    }
    #[cfg(target_os = "linux")]
    {
        let create = crate::modules::files::host!(
            "user32.dll",
            "CreateWindowExW": extern "win64" fn(
                u32,
                PCWSTR,
                PCWSTR,
                u32,
                i32,
                i32,
                i32,
                i32,
                HWND,
                HMENU,
                HINSTANCE,
                *const c_void,
            ) -> HWND
        );
        let hwnd = create(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        );
        hook(hwnd);
        hwnd
    }
}

/// See [`CreateWindowExW`].
pub extern "win64" fn CreateWindowExA(
    ex_style: u32,
    class: PCSTR,
    name: PCSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    #[cfg(windows)]
    {
        let (x, y, width, height) = fit(parent, x, y, width, height);
        let hwnd = unsafe {
            wm::CreateWindowExA(
                ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
            )
        };
        hook(hwnd);
        hwnd
    }
    #[cfg(target_os = "linux")]
    {
        let create = crate::modules::files::host!(
            "user32.dll",
            "CreateWindowExA": extern "win64" fn(
                u32,
                PCSTR,
                PCSTR,
                u32,
                i32,
                i32,
                i32,
                i32,
                HWND,
                HMENU,
                HINSTANCE,
                *const c_void,
            ) -> HWND
        );
        let hwnd = create(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        );
        hook(hwnd);
        hwnd
    }
}

#[cfg(windows)]
fn fit(parent: HWND, x: i32, y: i32, width: i32, height: i32) -> (i32, i32, i32, i32) {
    let mut area = RECT::default();
    let known =
        unsafe { wm::SystemParametersInfoW(wm::SPI_GETWORKAREA, 0, (&raw mut area).cast(), 0) };
    let fitted = fit_into(&area, width, height);
    if !parent.is_null() || known == 0 || fitted == (width, height) {
        return (x, y, width, height);
    }
    tracing::debug!(width, height, to = ?fitted, "title window: fitted to the screen");
    let (w, h) = fitted;
    let left = area.left + (area.right - area.left - w) / 2;
    let top = area.top + (area.bottom - area.top - h) / 2;
    (left, top, w, h)
}

#[cfg(windows)]
fn fit_into(area: &RECT, width: i32, height: i32) -> (i32, i32) {
    let (aw, ah) = (area.right - area.left, area.bottom - area.top);
    if width <= 0 || height <= 0 || aw <= 0 || ah <= 0 || (width <= aw && height <= ah) {
        return (width, height);
    }
    let scale = f64::min(
        f64::from(aw) / f64::from(width),
        f64::from(ah) / f64::from(height),
    );
    (
        (f64::from(width) * scale) as i32,
        (f64::from(height) * scale) as i32,
    )
}

fn hook(hwnd: HWND) {
    if hwnd.is_null() {
        return;
    }
    #[cfg(windows)]
    {
        unsafe {
            let title = wm::GetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC);
            wm::SetPropW(hwnd, TITLE_PROC, title as *mut c_void);
            wm::SetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC, window_proc as *const () as isize);
        }
    }
    #[cfg(target_os = "linux")]
    {
        const GWLP_WNDPROC: i32 = -4;
        let get_long = crate::modules::files::host!(
            "user32.dll",
            "GetWindowLongPtrW": extern "win64" fn(HWND, i32) -> isize
        );
        let set_prop = crate::modules::files::host!(
            "user32.dll",
            "SetPropW": extern "win64" fn(HWND, PCWSTR, *mut c_void) -> i32
        );
        let set_long = crate::modules::files::host!(
            "user32.dll",
            "SetWindowLongPtrW": extern "win64" fn(HWND, i32, isize) -> isize
        );
        let title = get_long(hwnd, GWLP_WNDPROC);
        set_prop(hwnd, TITLE_PROC_WIDE.as_ptr(), title as *mut c_void);
        set_long(hwnd, GWLP_WNDPROC, window_proc as *const () as isize);
    }
    super::theme::apply(hwnd);
    detach_ime(hwnd);
}

/// Detaches the Windows IME from `hwnd` so CJK input methods (MS Pinyin,
/// Sogou, etc.) never pop up candidate boxes or intercept WASD/Shift keys
/// during gameplay. Opt out with `VSV_IME_DETACH=0`.
#[cfg(windows)]
fn detach_ime(hwnd: HWND) {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ENABLED.get_or_init(|| {
        std::env::var("VSV_IME_DETACH").ok().as_deref().map(str::trim) != Some("0")
    });
    if !enabled || hwnd.is_null() {
        return;
    }
    #[link(name = "imm32")]
    unsafe extern "system" {
        fn ImmAssociateContextEx(hwnd: HWND, himc: *mut c_void, flags: u32) -> i32;
    }
    // SAFETY: `hwnd` is a valid window handle on this thread; passing a null
    // HIMC with flags=0 detaches the IME only from this window.
    unsafe {
        let _ = ImmAssociateContextEx(hwnd, std::ptr::null_mut(), 0);
    }
}

#[cfg(not(windows))]
fn detach_ime(_hwnd: HWND) {}

extern "win64" fn window_proc(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    #[cfg(windows)]
    {
        // A user close (close button, Alt+F4, window or taskbar menu); a
        // console title never sees one, nor a WM_CLOSE from it.
        if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_CLOSE as usize {
            end_title("window closed", Box::new(|| {}));
            return 0;
        }
        // Alt or F10 puts a window into menu mode: the system runs a modal menu
        // loop on the thread that owns the window, which is the title's. The
        // title then stops (no frames, no input) until a key ends the loop, and
        // nothing shows it, since the window has no menu bar;
        // the title aborts itself about half a minute later. A console has no window
        // menu. The mouse still opens it from the title bar.
        if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_KEYMENU as usize {
            return 0;
        }
        // Alt+Enter is the layer's (a console title has no such key): the
        // window the picture is shown in becomes a borderless one over its
        // monitor, or goes back.
        if message == wm::WM_SETTINGCHANGE {
            super::theme::apply_for_setting(hwnd, lparam);
        }
        if message == wm::WM_SETFOCUS {
            detach_ime(hwnd);
        }
        if vesuvite_gpu::alt_enter(hwnd, message, wparam, lparam) {
            return 0;
        }
        if super::gameinput::mouse::handle_window_message(hwnd, message, wparam, lparam) {
            return 0;
        }
        // SAFETY: the procedure `hook` stored, called the way the system would.
        unsafe {
            let title = wm::GetPropW(hwnd, TITLE_PROC);
            if message == wm::WM_NCDESTROY {
                wm::RemovePropW(hwnd, TITLE_PROC);
            }
            let title = std::mem::transmute::<*mut c_void, wm::WNDPROC>(title);
            wm::CallWindowProcW(title, hwnd, message, wparam, lparam)
        }
    }
    #[cfg(target_os = "linux")]
    {
        const WM_CLOSE: u32 = 0x0010;
        const WM_NCDESTROY: u32 = 0x0082;
        const WM_SYSCOMMAND: u32 = 0x0112;
        const SC_CLOSE: usize = 0xF060;
        const SC_KEYMENU: usize = 0xF100;
        if message == WM_CLOSE || (message == WM_SYSCOMMAND && wparam & 0xFFF0 == SC_CLOSE) {
            end_title("window closed", Box::new(|| {}));
            return 0;
        }
        if message == WM_SYSCOMMAND && wparam & 0xFFF0 == SC_KEYMENU {
            return 0;
        }
        if vesuvite_gpu::alt_enter(hwnd, message, wparam, lparam) {
            return 0;
        }
        let get_prop = crate::modules::files::host!(
            "user32.dll",
            "GetPropW": extern "win64" fn(HWND, PCWSTR) -> *mut c_void
        );
        let remove_prop = crate::modules::files::host!(
            "user32.dll",
            "RemovePropW": extern "win64" fn(HWND, PCWSTR) -> *mut c_void
        );
        let call_proc = crate::modules::files::host!(
            "user32.dll",
            "CallWindowProcW": extern "win64" fn(*mut c_void, HWND, u32, WPARAM, LPARAM) -> LRESULT
        );
        let title = get_prop(hwnd, TITLE_PROC_WIDE.as_ptr());
        if message == WM_NCDESTROY {
            remove_prop(hwnd, TITLE_PROC_WIDE.as_ptr());
        }
        call_proc(title, hwnd, message, wparam, lparam)
    }
}

/// Why the process ends; it picks which end steps run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndWhy {
    WindowClosed,
    TitleExit,
    Terminate,
    Restart,
}

impl EndWhy {
    const fn suspends_title(self) -> bool {
        matches!(self, Self::WindowClosed | Self::Restart)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EndRequest {
    pub code: i32,
    pub reason: &'static str,
    pub why: EndWhy,
}

/// The whole end sequence gets this long before the watchdog ends the process.
const END_DEADLINE: Duration = Duration::from_secs(10);

#[cfg(all(test, target_os = "linux"))]
static TEST_END_DEADLINE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(all(not(test), target_os = "linux"))]
fn end_deadline() -> Duration {
    END_DEADLINE
}

#[cfg(all(test, target_os = "linux"))]
fn end_deadline() -> Duration {
    match TEST_END_DEADLINE_MS.load(Ordering::Acquire) {
        0 => END_DEADLINE,
        ms => Duration::from_millis(ms),
    }
}

static PROFILE_FLUSH: OnceLock<fn()> = OnceLock::new();
static TITLE_DETACH: OnceLock<fn()> = OnceLock::new();

/// Writes the profile's footer; runs last before the process ends.
pub fn set_profile_flush(f: fn()) {
    if PROFILE_FLUSH.set(f).is_err() {
        tracing::warn!("process end: profile flush already set");
    }
}

/// Detaches the title's images; runs only when the title itself exits.
pub fn set_title_detach(f: fn()) {
    if TITLE_DETACH.set(f).is_err() {
        tracing::warn!("process end: title detach already set");
    }
}

pub(crate) trait EndSteps: Sync {
    fn arm_watchdog(&self, after: Duration, code: i32);
    fn suspend_title(&self);
    fn release_input(&self);
    fn flush_workers(&self) -> bool;
    fn save_caches(&self);
    fn quiesce_device(&self);
    fn detach_images(&self);
    fn pre_exit(&self);
    fn flush_profile(&self);
    fn exit(&self, code: i32);
}

const IDLE: u8 = 0;
const RUNNING: u8 = 1;
const DONE: u8 = 2;
const RESERVING: u8 = 3;

type Then = Box<dyn FnOnce() + Send>;

/// Runs the end sequence once, on its own thread, whoever asks first.
pub(crate) struct EndCoordinator<S: EndSteps + 'static> {
    state: AtomicU8,
    winning_code: AtomicI32,
    deadline: Duration,
    coordinator_tid: Mutex<Option<ThreadId>>,
    steps: S,
}

impl<S: EndSteps + 'static> EndCoordinator<S> {
    pub(crate) const fn new(steps: S, deadline: Duration) -> Self {
        Self { state: AtomicU8::new(IDLE), winning_code: AtomicI32::new(0), deadline, coordinator_tid: Mutex::new(None), steps }
    }

    /// False if the sequence already started.
    pub(crate) fn request(&'static self, req: EndRequest) -> bool {
        self.request_with_then(req, None)
    }

    /// False if the sequence already started; `then` runs after the suspend step only when this request wins, else it is dropped. Overtakes a pending restart reservation without waiting.
    pub(crate) fn request_with_then(&'static self, req: EndRequest, then: Option<Then>) -> bool {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            if cur != IDLE && cur != RESERVING {
                return false;
            }
            match self.state.compare_exchange_weak(cur, RUNNING, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break,
                Err(seen) => cur = seen,
            }
        }
        self.spawn_or_fallback(req, then);
        true
    }

    /// Holds off other restarts while the replacement process spawns; any close may still overtake it.
    #[cfg(any(not(target_os = "linux"), test))]
    pub(crate) fn try_reserve(&self) -> bool {
        self.state.compare_exchange(IDLE, RESERVING, Ordering::AcqRel, Ordering::Acquire).is_ok()
    }

    #[cfg(any(not(target_os = "linux"), test))]
    pub(crate) fn abort_reserve(&self) {
        let _ = self.state.compare_exchange(RESERVING, IDLE, Ordering::AcqRel, Ordering::Acquire);
    }

    /// False if another request overtook the reservation; the caller then undoes what it started.
    #[cfg(test)]
    pub(crate) fn commit_reserve(&'static self, req: EndRequest) -> bool {
        self.commit_reserve_with(req, || {})
    }

    /// As `commit_reserve`, but `before_spawn` runs once the end is won, before the sequence starts; never runs if a close overtook the reservation.
    #[cfg(any(not(target_os = "linux"), test))]
    pub(crate) fn commit_reserve_with(&'static self, req: EndRequest, before_spawn: impl FnOnce()) -> bool {
        if self.state.compare_exchange(RESERVING, RUNNING, Ordering::AcqRel, Ordering::Acquire).is_err() {
            return false;
        }
        self.winning_code.store(req.code, Ordering::Release);
        before_spawn();
        self.spawn_or_fallback(req, None);
        true
    }

    fn spawn_or_fallback(&'static self, req: EndRequest, then: Option<Then>) {
        self.winning_code.store(req.code, Ordering::Release);
        // Never on the caller: it may be a worker thread that flush_workers joins.
        let spawned = std::thread::Builder::new().name("vesuvite: process end".into()).spawn(move || {
            *self.coordinator_tid.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::thread::current().id());
            self.run_sequence(req, then);
        });
        if let Err(err) = spawned {
            self.steps.arm_watchdog(self.deadline, req.code);
            vesuvite_core::invariant_failed!("hle.exit", "process_end_spawn_failed", "err={}", err);
            self.steps.pre_exit();
            self.steps.flush_profile();
            self.state.store(DONE, Ordering::Release);
            self.steps.exit(req.code);
        }
    }

    pub(crate) fn is_on_coordinator_thread(&self) -> bool {
        *self.coordinator_tid.lock().unwrap_or_else(|e| e.into_inner()) == Some(std::thread::current().id())
    }

    /// For an end requested from inside the sequence itself (a DLL detach calling exit): parking there would hang until the watchdog.
    pub(crate) fn finish_tail_reentrant(&self) {
        let code = self.winning_code.load(Ordering::Acquire);
        self.steps.pre_exit();
        self.steps.flush_profile();
        self.state.store(DONE, Ordering::Release);
        self.steps.exit(code);
    }

    fn run_sequence(&self, req: EndRequest, then: Option<Then>) {
        self.steps.arm_watchdog(self.deadline, req.code);
        tracing::info!(code = req.code, reason = req.reason, why = ?req.why, "process end: begins");
        if req.why.suspends_title() {
            self.steps.suspend_title();
        }
        if let Some(then) = then {
            then();
        }
        self.steps.release_input();
        let flushed = self.steps.flush_workers();
        if flushed {
            self.steps.save_caches();
        } else {
            // Workers may still be writing the caches; saving them now could persist a torn store.
            vesuvite_core::invariant_failed!("hle.exit", "flush_workers_failed", "reason={} why={:?}", req.reason, req.why);
        }
        self.steps.quiesce_device();
        if req.why == EndWhy::TitleExit {
            self.steps.detach_images();
        }
        self.steps.pre_exit();
        self.steps.flush_profile();
        self.state.store(DONE, Ordering::Release);
        self.steps.exit(req.code);
    }
}

struct RealSteps;

impl EndSteps for RealSteps {
    fn arm_watchdog(&self, after: Duration, code: i32) {
        #[cfg(target_os = "linux")]
        vesuvite_win32_linux::arm_exit_watchdog(after, code);
        #[cfg(not(target_os = "linux"))]
        {
            let armed = std::thread::Builder::new().name("vesuvite: exit watchdog".into()).spawn(move || {
                std::thread::sleep(after);
                tracing::error!(code, "process end: exit watchdog expired, terminating");
                crate::os::sys::terminate_current_process(code as u32)
            });
            if let Err(e) = armed {
                tracing::warn!(%e, "process end: no exit watchdog");
            }
        }
    }

    fn suspend_title(&self) {
        tracing::info!("title: constraining then suspending");
        let (done, finished) = std::sync::mpsc::channel();
        // Not on this thread: titles hand the suspend to their window thread and wait for it inside the routine.
        let spawned = std::thread::Builder::new().spawn(move || {
            vesuvite_tracy::thread_name("vesuvite: title suspend routines");
            super::placement::title_thread();
            constrain_then_suspend(&CONSTRAINED, &ROUTINES);
            let _ = done.send(());
        });
        let how = match spawned.map(|_| finished.recv_timeout(SUSPEND_DEADLINE)) {
            Ok(Ok(())) => "suspended",
            Ok(Err(_)) => "did not finish suspending in time",
            Err(_) => "no thread for the suspend routines",
        };
        tracing::info!("title: ending ({how})");
    }

    fn release_input(&self) {
        super::gameinput::shutdown();
    }

    fn flush_workers(&self) -> bool {
        vesuvite_gpu::backend::flush_backend_workers()
    }

    fn save_caches(&self) {
        vesuvite_gpu::pipeline::save_pipeline_cache();
    }

    fn quiesce_device(&self) {
        // Linux keeps the device: _exit follows, and destroying it under live driver threads crashes (F10).
        #[cfg(target_os = "linux")]
        vesuvite_gpu::backend::quiesce_backend_for_exit();
        #[cfg(not(target_os = "linux"))]
        vesuvite_gpu::backend::shutdown_backend();
    }

    fn detach_images(&self) {
        if let Some(detach) = TITLE_DETACH.get() {
            detach();
        }
    }

    fn pre_exit(&self) {
        #[cfg(target_os = "linux")]
        vesuvite_win32_linux::run_pre_exit_hook();
    }

    fn flush_profile(&self) {
        if let Some(flush) = PROFILE_FLUSH.get() {
            flush();
        }
    }

    fn exit(&self, code: i32) {
        crate::os::sys::terminate_current_process(code as u32)
    }
}

static PROCESS: EndCoordinator<RealSteps> = EndCoordinator::new(RealSteps, END_DEADLINE);

#[cfg(target_os = "linux")]
fn from_seam(pe: vesuvite_win32_linux::ProcessEnd) -> EndRequest {
    let why = if pe.suspend_title {
        EndWhy::WindowClosed
    } else if pe.detach_images {
        EndWhy::TitleExit
    } else {
        EndWhy::Terminate
    };
    EndRequest { code: pe.code, reason: pe.reason, why }
}

#[cfg(target_os = "linux")]
fn to_seam(req: EndRequest) -> vesuvite_win32_linux::ProcessEnd {
    vesuvite_win32_linux::ProcessEnd {
        code: req.code,
        reason: req.reason,
        suspend_title: req.why.suspends_title(),
        detach_images: req.why == EndWhy::TitleExit,
    }
}

#[cfg(target_os = "linux")]
fn on_seam(pe: vesuvite_win32_linux::ProcessEnd) {
    let _ = PROCESS.request(from_seam(pe));
}

/// Makes this module the process-end seam's handler and starts the exit watchdog (Linux).
pub fn install_process_end() -> std::io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        vesuvite_win32_linux::start_exit_watchdog()?;
        vesuvite_win32_linux::set_process_end_hook(on_seam);
    }
    Ok(())
}

/// Starts the end sequence (once) and returns at once.
pub fn end_process(req: EndRequest) {
    #[cfg(target_os = "linux")]
    {
        let _ = vesuvite_win32_linux::request_process_end(to_seam(req));
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = PROCESS.request(req);
    }
}

/// Starts the end sequence (once) and parks the caller until the process is gone.
pub fn end_process_and_park(req: EndRequest) -> ! {
    if PROCESS.is_on_coordinator_thread() {
        finish_reentrant_and_park(req);
    }
    #[cfg(target_os = "linux")]
    {
        vesuvite_win32_linux::end_process_and_park(to_seam(req))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = PROCESS.request(req);
        loop {
            std::thread::park();
        }
    }
}

/// Ends the process for a caller that already won the seam claim and armed the watchdog, then parks it.
pub fn end_claimed_process_and_park(req: EndRequest) -> ! {
    if PROCESS.is_on_coordinator_thread() {
        finish_reentrant_and_park(req);
    }
    #[cfg(target_os = "linux")]
    {
        let _ = vesuvite_win32_linux::dispatch_claimed_process_end(to_seam(req));
        loop {
            std::thread::park();
        }
    }
    #[cfg(not(target_os = "linux"))]
    end_process_and_park(req)
}

/// As [`end_process_and_park`], but on Linux claims the end and arms the watchdog before `before_dispatch` (diagnostic I/O that may block) runs.
pub fn end_process_and_park_after(req: EndRequest, before_dispatch: impl FnOnce()) -> ! {
    #[cfg(target_os = "linux")]
    {
        end_process_and_park_after_with_deadline(req, end_deadline(), before_dispatch)
    }
    #[cfg(not(target_os = "linux"))]
    {
        if PROCESS.is_on_coordinator_thread() {
            finish_reentrant_and_park_after(req, before_dispatch);
        }
        before_dispatch();
        end_process_and_park(req)
    }
}

#[cfg(target_os = "linux")]
fn end_process_and_park_after_with_deadline(req: EndRequest, deadline: Duration, before_dispatch: impl FnOnce()) -> ! {
    if PROCESS.is_on_coordinator_thread() {
        finish_reentrant_and_park_after(req, before_dispatch);
    }
    let (won, _) = vesuvite_win32_linux::claim_and_arm_exit_watchdog(deadline, req.code);
    before_dispatch();
    if won {
        let _ = vesuvite_win32_linux::dispatch_claimed_process_end(to_seam(req));
    }
    loop {
        std::thread::park();
    }
}

fn finish_reentrant_and_park(req: EndRequest) -> ! {
    finish_reentrant_and_park_after(req, || {})
}

fn finish_reentrant_and_park_after(req: EndRequest, before_dispatch: impl FnOnce()) -> ! {
    // Armed with the winning claim's code before anything else on this path can stall.
    #[cfg(target_os = "linux")]
    let _ = vesuvite_win32_linux::arm_exit_watchdog_for_winning_claim(end_deadline(), req.code);
    before_dispatch();
    vesuvite_core::invariant_failed!("hle.exit", "reentrant_end_on_coordinator", "reason={} code={}", req.reason, req.code);
    PROCESS.finish_tail_reentrant();
    loop {
        std::thread::park();
    }
}

/// Set to [`RELAUNCH_AUTH_STDIN`] for a replacement `vesuvite` that runs only after reading [`RELAUNCH_AUTH_BYTE`] from its stdin pipe.
const RELAUNCH_AUTH: &str = "VSV_RELAUNCH_AUTH";
const RELAUNCH_AUTH_STDIN: &str = "stdin";
const RELAUNCH_AUTH_BYTE: u8 = b'G';

/// A held claim on the restart: dropping it unused gives the claim back so the title keeps running.
pub(crate) struct RestartReservation {
    active: bool,
}

/// None if an end already won or another restart holds the reservation.
pub(crate) fn try_reserve_restart() -> Option<RestartReservation> {
    #[cfg(target_os = "linux")]
    let reserved = vesuvite_win32_linux::try_reserve_process_end();
    #[cfg(not(target_os = "linux"))]
    let reserved = PROCESS.try_reserve();
    reserved.then(|| RestartReservation { active: true })
}

impl RestartReservation {
    /// Makes `cmd` a replacement that waits for this process and runs only once [`Self::commit`] writes its stdin pipe.
    pub(crate) fn arm_command(&mut self, cmd: &mut std::process::Command) -> std::io::Result<()> {
        if !hand_over(cmd) {
            return Err(std::io::Error::other("relaunch handover failed"));
        }
        cmd.env(RELAUNCH_AUTH, RELAUNCH_AUTH_STDIN).stdin(std::process::Stdio::piped());
        Ok(())
    }

    /// Starts the end sequence and authorizes the replacement through `stdin` (the spawned child's pipe) before anything logs; false if a close overtook the reservation, which drops the pipe so the replacement exits.
    pub(crate) fn commit(mut self, req: EndRequest, stdin: Option<std::process::ChildStdin>) -> bool {
        self.active = false;
        let mut auth_err: Option<std::io::Error> = None;
        let authorize = || {
            if let Some(mut pipe) = stdin
                && let Err(err) = std::io::Write::write_all(&mut pipe, &[RELAUNCH_AUTH_BYTE])
            {
                auth_err = Some(err);
            }
        };
        #[cfg(target_os = "linux")]
        let committed = {
            if vesuvite_win32_linux::commit_process_end_reservation_with(to_seam(req), authorize) {
                PROCESS.request_with_then(req, None);
                true
            } else {
                false
            }
        };
        #[cfg(not(target_os = "linux"))]
        let committed = PROCESS.commit_reserve_with(req, authorize);
        if let Some(err) = auth_err {
            tracing::warn!(error = %err, "relaunch: replacement pipe closed before authorization");
        }
        committed
    }
}

impl Drop for RestartReservation {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        #[cfg(target_os = "linux")]
        vesuvite_win32_linux::abort_process_end_reservation();
        #[cfg(not(target_os = "linux"))]
        PROCESS.abort_reserve();
    }
}

/// True on the thread running the end sequence.
pub fn is_on_coordinator_thread() -> bool {
    PROCESS.is_on_coordinator_thread()
}

/// Starts the end sequence (once) and returns at once; `then` runs after the suspend step only if this request wins, else it is dropped unrun.
pub(crate) fn end_process_with_then(req: EndRequest, then: Option<Then>) {
    #[cfg(target_os = "linux")]
    if vesuvite_win32_linux::try_claim_process_end(to_seam(req)) {
        PROCESS.request_with_then(req, then);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = PROCESS.request_with_then(req, then);
}

/// Suspends the title as the console does when it ends it, runs `then` (once), then ends the process; returns at once.
pub(crate) fn end_title(why: &'static str, then: Then) {
    end_process_with_then(EndRequest { code: 0, reason: why, why: EndWhy::WindowClosed }, Some(then));
}

/// Set in the environment of a relaunched `vesuvite`: the process it replaces (an inherited handle on Windows, a pid on Linux).
const RELAUNCHED_FROM: &str = "VSV_RELAUNCHED_FROM";

/// Lets the `vesuvite` that `command` starts wait until this process has ended; false if it could not.
pub(crate) fn hand_over(command: &mut std::process::Command) -> bool {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
        let mut me: HANDLE = std::ptr::null_mut();
        let duplicated = unsafe {
            DuplicateHandle(
                GetCurrentProcess(),
                GetCurrentProcess(),
                GetCurrentProcess(),
                &mut me,
                0,
                1,
                DUPLICATE_SAME_ACCESS,
            )
        } != 0;
        if duplicated {
            command.env(RELAUNCHED_FROM, (me as usize).to_string());
        }
        duplicated
    }
    #[cfg(target_os = "linux")]
    {
        command.env(RELAUNCHED_FROM, std::process::id().to_string());
        true
    }
}

/// Starts `vesuvite` again with `args` (after the title has suspended); it waits until this process has ended.
pub(crate) fn relaunch(args: Vec<std::ffi::OsString>) {
    let spawned = std::env::current_exe().and_then(|exe| {
        let mut command = std::process::Command::new(exe);
        command.args(&args);
        hand_over(&mut command);
        command.spawn()
    });
    match spawned {
        Ok(child) => tracing::info!(pid = child.id(), ?args, "relaunch: started"),
        Err(e) => tracing::warn!(%e, "relaunch: failed, the title just ends"),
    }
}

/// Waits for the process this one replaces to end; true only on the first call of a relaunched `vesuvite`.
pub fn wait_for_previous() -> bool {
    static CONSUMED: AtomicBool = AtomicBool::new(false);
    if CONSUMED.swap(true, Ordering::AcqRel) {
        return false;
    }
    let needs_stdin_auth = std::env::var_os(RELAUNCH_AUTH).as_deref() == Some(std::ffi::OsStr::new(RELAUNCH_AUTH_STDIN));
    if std::env::var_os(RELAUNCH_AUTH).is_some() {
        unsafe { std::env::remove_var(RELAUNCH_AUTH) };
    }
    if needs_stdin_auth {
        let mut byte = [0u8; 1];
        let got = std::io::Read::read(&mut std::io::stdin(), &mut byte).unwrap_or(0);
        if got != 1 || byte[0] != RELAUNCH_AUTH_BYTE {
            crate::os::sys::terminate_current_process(0);
        }
    }
    let Some(raw) = std::env::var(RELAUNCHED_FROM)
        .ok()
        .and_then(|h| h.parse::<usize>().ok())
    else {
        return false;
    };
    unsafe { std::env::remove_var(RELAUNCHED_FROM) };
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
        use windows_sys::Win32::System::Threading::WaitForSingleObject;
        let handle = raw as HANDLE;
        unsafe {
            WaitForSingleObject(handle, 30_000);
            CloseHandle(handle);
        }
    }
    #[cfg(target_os = "linux")]
    {
        let pid = raw as libc::pid_t;
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while pid > 0 && std::time::Instant::now() < deadline {
            if unsafe { libc::kill(pid, 0) } != 0
                && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }
    true
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "lifecycle",
        dlls: &[
            "api-ms-win-core-psm-appnotify-*",
            "ext-ms-win-rtcore-ntuser-window-*",
        ],
        exports: vec![
            hle_export!(RegisterAppStateChangeNotification),
            hle_export!(UnregisterAppStateChangeNotification),
            hle_export!(RegisterAppConstrainedChangeNotification),
            hle_export!(UnregisterAppConstrainedChangeNotification),
            hle_export!(CreateWindowExW),
            hle_export!(CreateWindowExA),
        ],
    }
}

#[cfg(test)]
mod end_tests {
    use std::sync::{Arc, Barrier};
    use std::thread::JoinHandle;

    use super::*;

    #[derive(Default)]
    struct RecordingSteps {
        log: Mutex<Vec<&'static str>>,
        noted: Condvar,
        worker: Mutex<Option<JoinHandle<()>>>,
        flush_fails: bool,
        reenter: OnceLock<&'static EndCoordinator<RecordingSteps>>,
        reentered_on_coordinator: Mutex<Option<bool>>,
        exit_codes: Mutex<Vec<i32>>,
    }

    impl RecordingSteps {
        fn note(&self, step: &'static str) {
            self.log.lock().unwrap().push(step);
            self.noted.notify_all();
        }

        fn wait_exit(&self, within: Duration) -> Vec<&'static str> {
            let log = self.log.lock().unwrap();
            let (log, _) = self.noted.wait_timeout_while(log, within, |l| !l.contains(&"exit")).unwrap();
            log.clone()
        }
    }

    impl EndSteps for RecordingSteps {
        fn arm_watchdog(&self, _: Duration, _: i32) {
            self.note("watchdog");
        }
        fn suspend_title(&self) {
            self.note("suspend");
        }
        fn release_input(&self) {
            self.note("input");
        }
        fn flush_workers(&self) -> bool {
            let worker = self.worker.lock().unwrap().take();
            if let Some(worker) = worker {
                worker.join().unwrap();
            }
            self.note("flush");
            !self.flush_fails
        }
        fn save_caches(&self) {
            self.note("save");
        }
        fn quiesce_device(&self) {
            self.note("quiesce");
        }
        fn detach_images(&self) {
            self.note("detach");
            if let Some(end) = self.reenter.get() {
                *self.reentered_on_coordinator.lock().unwrap() = Some(end.is_on_coordinator_thread());
                assert!(!end.request(EndRequest { code: 99, reason: "reentrant", why: EndWhy::Terminate }));
                end.finish_tail_reentrant();
            }
        }
        fn pre_exit(&self) {
            self.note("pre_exit");
        }
        fn flush_profile(&self) {
            self.note("profile");
        }
        fn exit(&self, code: i32) {
            self.exit_codes.lock().unwrap().push(code);
            self.note("exit");
        }
    }

    fn coordinator() -> &'static EndCoordinator<RecordingSteps> {
        coordinator_with(RecordingSteps::default())
    }

    fn coordinator_with(steps: RecordingSteps) -> &'static EndCoordinator<RecordingSteps> {
        Box::leak(Box::new(EndCoordinator::new(steps, END_DEADLINE)))
    }

    fn noting(end: &'static EndCoordinator<RecordingSteps>, step: &'static str) -> Option<Then> {
        Some(Box::new(move || end.steps.note(step)))
    }

    #[test]
    fn restart_losing_to_plain_close_does_not_run_spawn_callback() {
        let all = ["watchdog", "suspend", "input", "flush", "save", "quiesce", "pre_exit", "profile", "exit"];
        let close_wins = coordinator();
        let spawned = Arc::new(AtomicBool::new(false));
        let spawn = {
            let spawned = spawned.clone();
            Box::new(move || spawned.store(true, Ordering::Release))
        };
        assert!(close_wins.request_with_then(req(EndWhy::WindowClosed), None));
        assert!(!close_wins.request_with_then(req(EndWhy::Restart), Some(spawn)));
        assert_eq!(close_wins.steps.wait_exit(WAIT), all);
        assert!(!spawned.load(Ordering::Acquire));

        let restart_wins = coordinator();
        assert!(restart_wins.request_with_then(req(EndWhy::Restart), noting(restart_wins, "then")));
        assert!(!restart_wins.request_with_then(req(EndWhy::Restart), noting(restart_wins, "late then")));
        assert!(!restart_wins.request_with_then(req(EndWhy::WindowClosed), None));
        let want = ["watchdog", "suspend", "then", "input", "flush", "save", "quiesce", "pre_exit", "profile", "exit"];
        assert_eq!(restart_wins.steps.wait_exit(WAIT), want);
    }

    #[test]
    fn restart_failed_spawn_aborts_reservation_and_keeps_title_running() {
        let suspending = ["watchdog", "suspend", "input", "flush", "save", "quiesce", "pre_exit", "profile", "exit"];
        let close_after = coordinator();
        assert!(close_after.try_reserve());
        close_after.abort_reserve();
        assert_eq!(close_after.state.load(Ordering::Acquire), IDLE);
        assert!(close_after.steps.log.lock().unwrap().is_empty());
        assert!(close_after.request(req(EndWhy::WindowClosed)));
        assert_eq!(close_after.steps.wait_exit(WAIT), suspending);

        let retry = coordinator();
        assert!(retry.try_reserve());
        retry.abort_reserve();
        assert!(retry.steps.log.lock().unwrap().is_empty());
        assert!(retry.try_reserve());
        assert!(retry.commit_reserve(req(EndWhy::Restart)));
        assert_eq!(retry.steps.wait_exit(WAIT), suspending);
    }

    #[test]
    fn restart_overtaken_by_close_during_spawn_fails_commit_and_runs_rollback() {
        let end = coordinator();
        assert!(end.try_reserve());
        assert!(end.request(EndRequest { code: 3, reason: "close", why: EndWhy::WindowClosed }));
        assert!(!end.commit_reserve(req(EndWhy::Restart)));
        end.abort_reserve();
        let want = ["watchdog", "suspend", "input", "flush", "save", "quiesce", "pre_exit", "profile", "exit"];
        assert_eq!(end.steps.wait_exit(WAIT), want);
        assert_eq!(*end.steps.exit_codes.lock().unwrap(), [3]);
        assert_eq!(end.state.load(Ordering::Acquire), DONE);
    }

    #[test]
    fn commit_runs_before_spawn_only_when_it_wins_and_before_the_sequence() {
        let won = coordinator();
        assert!(won.try_reserve());
        assert!(won.commit_reserve_with(req(EndWhy::Restart), || won.steps.note("authorize")));
        let want = ["authorize", "watchdog", "suspend", "input", "flush", "save", "quiesce", "pre_exit", "profile", "exit"];
        assert_eq!(won.steps.wait_exit(WAIT), want);

        let lost = coordinator();
        assert!(lost.try_reserve());
        assert!(lost.request(req(EndWhy::WindowClosed)));
        let ran = AtomicBool::new(false);
        assert!(!lost.commit_reserve_with(req(EndWhy::Restart), || ran.store(true, Ordering::Release)));
        lost.steps.wait_exit(WAIT);
        assert!(!ran.load(Ordering::Acquire));
        assert!(!lost.steps.log.lock().unwrap().contains(&"authorize"));
    }

    #[test]
    fn urgent_close_makes_progress_while_restart_holds_reservation() {
        let end = coordinator();
        let (reserved, on_reserved) = std::sync::mpsc::channel();
        let (resume, on_resume) = std::sync::mpsc::channel::<()>();
        let auth_ran = Arc::new(AtomicBool::new(false));
        let restart = {
            let auth_ran = auth_ran.clone();
            std::thread::spawn(move || {
                assert!(end.try_reserve());
                reserved.send(()).unwrap();
                on_resume.recv().unwrap();
                let restart = EndRequest { code: 5, reason: "restart", why: EndWhy::Restart };
                end.commit_reserve_with(restart, || auth_ran.store(true, Ordering::Release))
            })
        };
        on_reserved.recv().unwrap();
        assert!(end.request(EndRequest { code: 9, reason: "close", why: EndWhy::WindowClosed }));
        let want = ["watchdog", "suspend", "input", "flush", "save", "quiesce", "pre_exit", "profile", "exit"];
        assert_eq!(end.steps.wait_exit(Duration::from_secs(1)), want);
        assert!(!restart.is_finished());
        resume.send(()).unwrap();
        assert!(!restart.join().unwrap());
        assert!(!auth_ran.load(Ordering::Acquire));
        assert_eq!(*end.steps.exit_codes.lock().unwrap(), [9]);
    }

    #[test]
    fn duplicate_restart_while_reserving_is_rejected() {
        let end = coordinator();
        assert!(end.try_reserve());
        assert!(!end.try_reserve());
        assert!(end.commit_reserve(req(EndWhy::Restart)));
        assert!(!end.commit_reserve(req(EndWhy::Restart)));
        assert!(!end.try_reserve());
        let want = ["watchdog", "suspend", "input", "flush", "save", "quiesce", "pre_exit", "profile", "exit"];
        assert_eq!(end.steps.wait_exit(WAIT), want);
        assert_eq!(end.steps.exit_codes.lock().unwrap().len(), 1);
    }

    #[test]
    fn failed_worker_flush_is_counted_and_the_sequence_still_ends() {
        let count = || {
            vesuvite_core::faults::snapshot()
                .into_iter()
                .find(|r| r.subsystem == "hle.exit" && r.name == "flush_workers_failed")
                .map_or(0, |r| r.count)
        };
        let before = count();
        let end = coordinator_with(RecordingSteps { flush_fails: true, ..Default::default() });
        assert!(end.request(req(EndWhy::Terminate)));
        let want = ["watchdog", "input", "flush", "quiesce", "pre_exit", "profile", "exit"];
        let log = end.steps.wait_exit(WAIT);
        assert_eq!(log, want);
        assert!(!log.contains(&"save"), "{log:?}");
        assert!(count() > before);
    }

    #[test]
    fn reentrant_end_from_coordinator_thread_finishes_tail_without_parking() {
        let end = coordinator();
        assert!(end.steps.reenter.set(end).is_ok());
        assert!(!end.is_on_coordinator_thread());
        assert!(end.request(EndRequest { code: 7, reason: "test", why: EndWhy::TitleExit }));
        let log = end.steps.wait_exit(WAIT);
        let first_exit = log.iter().position(|s| *s == "exit").expect("the reentrant tail exits");
        let want = ["watchdog", "input", "flush", "save", "quiesce", "detach", "pre_exit", "profile", "exit"];
        assert_eq!(log[..=first_exit], want, "{log:?}");
        assert_eq!(*end.steps.reentered_on_coordinator.lock().unwrap(), Some(true));
        assert_eq!(end.steps.exit_codes.lock().unwrap().first(), Some(&7));
        assert!(!end.is_on_coordinator_thread());
    }

    const fn req(why: EndWhy) -> EndRequest {
        EndRequest { code: 0, reason: "test", why }
    }

    const WAIT: Duration = Duration::from_secs(2);

    #[test]
    fn sequence_flushes_workers_before_caches_and_quiesces_before_x1_and_profile() {
        let suspending = ["watchdog", "suspend", "input", "flush", "save", "quiesce", "pre_exit", "profile", "exit"];
        let title_exit = ["watchdog", "input", "flush", "save", "quiesce", "detach", "pre_exit", "profile", "exit"];
        let terminate = ["watchdog", "input", "flush", "save", "quiesce", "pre_exit", "profile", "exit"];
        let cases: [(EndWhy, &[&str]); 4] = [
            (EndWhy::WindowClosed, &suspending),
            (EndWhy::Restart, &suspending),
            (EndWhy::TitleExit, &title_exit),
            (EndWhy::Terminate, &terminate),
        ];
        for (why, want) in cases {
            let end = coordinator();
            assert!(end.request(req(why)));
            assert_eq!(end.steps.wait_exit(WAIT), want, "{why:?}");
        }
    }

    #[test]
    fn request_from_a_worker_the_sequence_joins_never_self_joins() {
        let end = coordinator();
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            wait.recv().unwrap();
            assert!(end.request(req(EndWhy::Terminate)));
        });
        *end.steps.worker.lock().unwrap() = Some(worker);
        go.send(()).unwrap();
        let log = end.steps.wait_exit(WAIT);
        assert_eq!(log.last(), Some(&"exit"), "{log:?}");
        assert!(end.steps.worker.lock().unwrap().is_none());
    }

    #[test]
    fn concurrent_and_repeated_requests_run_the_sequence_once() {
        let end = coordinator();
        let gate = Arc::new(Barrier::new(16));
        let racers: Vec<_> = (0..16)
            .map(|_| {
                let gate = gate.clone();
                std::thread::spawn(move || {
                    gate.wait();
                    end.request(req(EndWhy::WindowClosed))
                })
            })
            .collect();
        let started = racers.into_iter().map(|r| r.join().unwrap()).filter(|&s| s).count();
        assert_eq!(started, 1);
        end.steps.wait_exit(WAIT);
        for _ in 0..3 {
            assert!(!end.request(req(EndWhy::Terminate)));
        }
        assert_eq!(end.state.load(Ordering::Acquire), DONE);
        let log = end.steps.log.lock().unwrap().clone();
        let steps = ["watchdog", "suspend", "input", "flush", "save", "quiesce", "pre_exit", "profile", "exit"];
        assert_eq!(log.len(), steps.len(), "{log:?}");
        for step in steps {
            assert_eq!(log.iter().filter(|s| **s == step).count(), 1, "{step}: {log:?}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn seam_round_trip_keeps_code_reason_and_steps() {
        use vesuvite_win32_linux::ProcessEnd;
        for why in [EndWhy::WindowClosed, EndWhy::TitleExit, EndWhy::Terminate] {
            let r = EndRequest { code: 7, reason: "round trip", why };
            assert_eq!(from_seam(to_seam(r)), r);
        }
        assert_eq!(from_seam(to_seam(req(EndWhy::Restart))).why, EndWhy::WindowClosed);
        assert_eq!(from_seam(ProcessEnd::title_exit(3, "t")), EndRequest { code: 3, reason: "t", why: EndWhy::TitleExit });
        assert_eq!(from_seam(ProcessEnd::window_closed("w")).why, EndWhy::WindowClosed);
        assert_eq!(from_seam(ProcessEnd::terminate(5, "x")).why, EndWhy::Terminate);
    }

    #[cfg(target_os = "linux")]
    type Semaphore = Arc<(Mutex<(u64, bool)>, Condvar)>;

    #[cfg(target_os = "linux")]
    struct ChildSteps {
        hang: bool,
        semaphore: Semaphore,
        pollers: Mutex<Vec<JoinHandle<()>>>,
    }

    #[cfg(target_os = "linux")]
    fn mark(step: &str) {
        let line = format!("STEP:{step}\n");
        unsafe { libc::write(1, line.as_ptr().cast(), line.len()) };
    }

    #[cfg(target_os = "linux")]
    fn poll(semaphore: &Semaphore, started: Arc<Barrier>) {
        let (lock, cv) = &**semaphore;
        let mut started = Some(started);
        loop {
            let mut state = lock.lock().unwrap();
            if state.1 {
                return;
            }
            state.0 += 1;
            cv.notify_one();
            drop(cv.wait_timeout(state, Duration::from_millis(1)).unwrap());
            if let Some(started) = started.take() {
                started.wait();
            }
        }
    }

    #[cfg(target_os = "linux")]
    impl EndSteps for ChildSteps {
        fn arm_watchdog(&self, after: Duration, code: i32) {
            vesuvite_win32_linux::arm_exit_watchdog(after, code);
            mark("watchdog");
        }
        fn suspend_title(&self) {
            mark("suspend");
        }
        fn release_input(&self) {
            mark("input");
        }
        fn flush_workers(&self) -> bool {
            if self.hang {
                loop {
                    std::thread::park();
                }
            }
            let (lock, cv) = &*self.semaphore;
            lock.lock().unwrap().1 = true;
            cv.notify_all();
            for poller in self.pollers.lock().unwrap().drain(..) {
                poller.join().unwrap();
            }
            mark("flush");
            true
        }
        fn save_caches(&self) {
            mark("save");
        }
        fn quiesce_device(&self) {
            mark("quiesce");
        }
        fn detach_images(&self) {
            mark("detach");
        }
        fn pre_exit(&self) {
            vesuvite_win32_linux::run_pre_exit_hook();
            mark("pre_exit");
        }
        fn flush_profile(&self) {
            mark("profile");
        }
        fn exit(&self, code: i32) {
            mark("exit");
            unsafe { libc::_exit(code) }
        }
    }

    #[cfg(target_os = "linux")]
    static CHILD: OnceLock<EndCoordinator<ChildSteps>> = OnceLock::new();

    #[cfg(target_os = "linux")]
    fn on_child_seam(pe: vesuvite_win32_linux::ProcessEnd) {
        let _ = CHILD.get().expect("child coordinator").request(from_seam(pe));
    }

    #[cfg(target_os = "linux")]
    const HANG_CODE: i32 = 42;

    // The body of the children the tests below start; a plain test run returns at once.
    #[cfg(target_os = "linux")]
    #[test]
    fn end_child() {
        let Ok(mode) = std::env::var("VSV_END_CHILD") else { return };
        let hang = mode == "hang";
        let (deadline, code) = if hang { (Duration::from_millis(300), HANG_CODE) } else { (Duration::from_secs(5), 0) };
        let semaphore: Semaphore = Arc::default();
        let steps = ChildSteps { hang, semaphore: semaphore.clone(), pollers: Mutex::default() };
        let end = CHILD.get_or_init(|| EndCoordinator::new(steps, deadline));
        vesuvite_win32_linux::start_exit_watchdog().unwrap();
        vesuvite_win32_linux::set_process_end_hook(on_child_seam);
        let started = Arc::new(Barrier::new(8 + 1));
        end.steps.pollers.lock().unwrap().extend((0..8).map(|_| {
            let (semaphore, started) = (semaphore.clone(), started.clone());
            std::thread::spawn(move || poll(&semaphore, started))
        }));
        started.wait();
        let gate = Arc::new(Barrier::new(4));
        for _ in 0..4 {
            let gate = gate.clone();
            std::thread::spawn::<_, ()>(move || {
                gate.wait();
                vesuvite_win32_linux::end_process_and_park(vesuvite_win32_linux::ProcessEnd::terminate(code, "end stress"))
            });
        }
        loop {
            std::thread::park();
        }
    }

    #[cfg(target_os = "linux")]
    fn run_child(mode: &str, deadline: Duration) -> (std::process::Output, Duration) {
        use std::process::Stdio;
        let started = std::time::Instant::now();
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "modules::lifecycle::end_tests::end_child", "--nocapture", "--test-threads=1"])
            .env("VSV_END_CHILD", mode)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let pid = child.id() as libc::pid_t;
        let (done, reaped) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = done.send(child.wait_with_output());
        });
        match reaped.recv_timeout(deadline) {
            Ok(out) => (out.unwrap(), started.elapsed()),
            Err(_) => {
                unsafe { libc::kill(pid, libc::SIGKILL) };
                let out = reaped.recv().unwrap().unwrap();
                panic!(
                    "{mode} child {pid} outlived its {deadline:?} deadline; killed.\nstdout:\n{}\nstderr:\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn steps_of(stdout: &[u8]) -> Vec<String> {
        String::from_utf8_lossy(stdout)
            .lines()
            .filter_map(|l| l.find("STEP:").map(|i| l[i + 5..].to_owned()))
            .collect()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn process_end_stress_20_children() {
        use std::os::unix::process::ExitStatusExt;
        let want = ["watchdog", "input", "flush", "save", "quiesce", "pre_exit", "profile", "exit"];
        for i in 0..20 {
            let (out, _) = run_child("normal", Duration::from_secs(10));
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert_eq!(out.status.signal(), None, "child {i} killed by a signal: {stderr}");
            assert_eq!(out.status.code(), Some(0), "child {i}: {stderr}");
            assert_eq!(steps_of(&out.stdout), want, "child {i}: {stderr}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn watchdog_forces_exit_when_shutdown_hangs() {
        let (out, took) = run_child("hang", Duration::from_secs(4));
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(HANG_CODE), "{stderr}");
        let steps = steps_of(&out.stdout);
        assert!(!steps.iter().any(|s| s == "save" || s == "exit"), "{steps:?}");
        assert_eq!(steps, ["watchdog", "input"]);
        assert!(took < Duration::from_secs(3), "took {took:?}");
    }

    #[cfg(target_os = "linux")]
    fn test_child(test: &str, var: &str, mode: &str) -> std::process::Command {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", test, "--nocapture", "--test-threads=1"])
            .env(var, mode)
            .stdin(std::process::Stdio::null());
        cmd
    }

    #[cfg(target_os = "linux")]
    fn reap_within(mut child: std::process::Child, deadline: Duration, what: &str) -> std::process::ExitStatus {
        let pid = child.id() as libc::pid_t;
        let (done, reaped) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = done.send(child.wait());
        });
        match reaped.recv_timeout(deadline) {
            Ok(status) => status.unwrap(),
            Err(_) => {
                unsafe { libc::kill(pid, libc::SIGKILL) };
                let _ = reaped.recv();
                panic!("{what} child {pid} outlived its {deadline:?} deadline; killed");
            }
        }
    }

    #[cfg(target_os = "linux")]
    const RACE_CHILD: &str = "modules::lifecycle::end_tests::restart_race_child";

    // The body of the restart race's parent and grandchild; a plain test run returns at once.
    #[cfg(target_os = "linux")]
    #[test]
    fn restart_race_child() {
        let Ok(mode) = std::env::var("VSV_RESTART_RACE") else { return };
        let marker = std::path::PathBuf::from(std::env::var_os("VSV_RESTART_RACE_MARKER").unwrap());
        if mode == "grandchild" {
            if wait_for_previous() {
                std::fs::write(&marker, "PROCEEDED").unwrap();
            }
            return;
        }
        install_process_end().unwrap();
        let mut reservation = try_reserve_restart().expect("restart reserved");
        assert!(try_reserve_restart().is_none());
        assert!(try_reserve_restart().is_none());
        let mut cmd = test_child(RACE_CHILD, "VSV_RESTART_RACE", "grandchild");
        reservation.arm_command(&mut cmd).unwrap();
        #[allow(clippy::zombie_processes, reason = "outlives this process by design; init reaps it")]
        let mut grandchild = cmd.spawn().unwrap();
        std::fs::write(marker.with_extension("pid"), grandchild.id().to_string()).unwrap();
        let stdin = grandchild.stdin.take();
        assert!(stdin.is_some());
        if mode == "parent_commit" {
            assert!(reservation.commit(EndRequest { code: 0, reason: "race restart", why: EndWhy::Restart }, stdin));
        } else {
            std::thread::spawn(move || {
                let _paused_before_commit = (reservation, stdin);
                loop {
                    std::thread::park();
                }
            });
            end_process(EndRequest { code: 0, reason: "race close", why: EndWhy::WindowClosed });
        }
        loop {
            std::thread::park();
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn restart_child_aborts_when_close_exits_parent_before_commit() {
        use std::io::Read;
        use std::process::Stdio;
        for (mode, proceeds) in [("parent", false), ("parent_commit", true)] {
            let marker = std::env::temp_dir().join(format!("vesuvite-restart-race-{}-{mode}.marker", std::process::id()));
            let files = ["marker", "pid"].map(|ext| marker.with_extension(ext));
            for f in &files {
                let _ = std::fs::remove_file(f);
            }
            let started = std::time::Instant::now();
            let mut parent = test_child(RACE_CHILD, "VSV_RESTART_RACE", mode)
                .env("VSV_RESTART_RACE_MARKER", &marker)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let (sent, outputs) = std::sync::mpsc::channel();
            for mut pipe in [Box::new(parent.stdout.take().unwrap()) as Box<dyn Read + Send>, Box::new(parent.stderr.take().unwrap())] {
                let sent = sent.clone();
                std::thread::spawn(move || {
                    let mut out = Vec::new();
                    let _ = pipe.read_to_end(&mut out);
                    let _ = sent.send(out);
                });
            }
            let deadline = Duration::from_secs(10);
            let status = reap_within(parent, deadline, mode);
            let mut output = Vec::new();
            for _ in 0..2 {
                match outputs.recv_timeout(deadline.saturating_sub(started.elapsed())) {
                    Ok(out) => output.extend(out),
                    Err(_) => {
                        if let Some(pid) = std::fs::read_to_string(&files[1]).ok().and_then(|p| p.parse::<libc::pid_t>().ok()) {
                            unsafe { libc::kill(pid, libc::SIGKILL) };
                        }
                        panic!("{mode}: the grandchild still held the output pipes after {deadline:?}; killed");
                    }
                }
            }
            let output = String::from_utf8_lossy(&output);
            assert_eq!(status.code(), Some(0), "{mode}: {output}");
            let marked = std::fs::read_to_string(&files[0]).ok();
            let want = proceeds.then(|| "PROCEEDED".to_owned());
            assert_eq!(marked, want, "{mode}: {output}");
            for f in &files {
                let _ = std::fs::remove_file(f);
            }
        }
    }

    // The body of the full-pipe title exit child; a plain test run returns at once.
    #[cfg(target_os = "linux")]
    #[test]
    fn title_exit_child() {
        if std::env::var_os("VSV_TITLE_EXIT_CHILD").is_none() {
            return;
        }
        let flags = unsafe { libc::fcntl(1, libc::F_GETFL) };
        assert!(flags >= 0);
        assert_eq!(unsafe { libc::fcntl(1, libc::F_SETFL, flags | libc::O_NONBLOCK) }, 0);
        let chunk = [b'f'; 4096];
        while unsafe { libc::write(1, chunk.as_ptr().cast(), chunk.len()) } > 0 {}
        assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(libc::EAGAIN));
        assert_eq!(unsafe { libc::fcntl(1, libc::F_SETFL, flags & !libc::O_NONBLOCK) }, 0);
        vesuvite_win32_linux::start_exit_watchdog().unwrap();
        let req = EndRequest { code: 42, reason: "title exit full pipe", why: EndWhy::TitleExit };
        end_process_and_park_after_with_deadline(req, Duration::from_millis(150), || {
            let buf = [b'x'; 8192];
            unsafe {
                libc::write(1, buf.as_ptr().cast(), buf.len());
                libc::write(2, buf.as_ptr().cast(), buf.len());
            }
        })
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn title_exit_with_full_stdout_and_stderr_pipes_still_exits_via_watchdog() {
        use std::os::fd::{FromRawFd, OwnedFd};
        let mut fds = [0; 2];
        assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
        let (unread, write) = unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };
        let child = test_child("modules::lifecycle::end_tests::title_exit_child", "VSV_TITLE_EXIT_CHILD", "1")
            .stdout(write.try_clone().unwrap())
            .stderr(write)
            .spawn()
            .unwrap();
        let status = reap_within(child, Duration::from_secs(4), "full-pipe title exit");
        assert_eq!(status.code(), Some(42), "{status:?}");
        drop(unread);
    }

    #[cfg(target_os = "linux")]
    struct BlockingStderrSubscriber;

    #[cfg(target_os = "linux")]
    impl tracing::Subscriber for BlockingStderrSubscriber {
        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, _: &tracing::Event<'_>) {
            mark("event");
            let buf = [b'x'; 8192];
            unsafe { libc::write(2, buf.as_ptr().cast(), buf.len()) };
            mark("event written");
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    // The body of the full-pipe kernel exit child; a plain test run returns at once.
    #[cfg(target_os = "linux")]
    #[test]
    fn kernel_exit_full_pipe_child() {
        if std::env::var_os("VSV_KERNEL_EXIT_PIPE_CHILD").is_none() {
            return;
        }
        TEST_END_DEADLINE_MS.store(150, Ordering::Release);
        tracing::subscriber::set_global_default(BlockingStderrSubscriber).unwrap();
        let flags = unsafe { libc::fcntl(2, libc::F_GETFL) };
        assert!(flags >= 0);
        assert_eq!(unsafe { libc::fcntl(2, libc::F_SETFL, flags | libc::O_NONBLOCK) }, 0);
        let chunk = [b'f'; 4096];
        while unsafe { libc::write(2, chunk.as_ptr().cast(), chunk.len()) } > 0 {}
        assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(libc::EAGAIN));
        assert_eq!(unsafe { libc::fcntl(2, libc::F_SETFL, flags & !libc::O_NONBLOCK) }, 0);
        vesuvite_win32_linux::start_exit_watchdog().unwrap();
        crate::modules::kernel::exit(42)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn kernel_exit_with_full_stderr_pipe_still_exits_via_watchdog() {
        use std::os::fd::{FromRawFd, OwnedFd};
        let mut fds = [0; 2];
        assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
        let (unread, write) = unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };
        let child = test_child("modules::lifecycle::end_tests::kernel_exit_full_pipe_child", "VSV_KERNEL_EXIT_PIPE_CHILD", "1")
            .stdout(std::process::Stdio::piped())
            .stderr(write)
            .spawn()
            .unwrap();
        let pid = child.id() as libc::pid_t;
        let (done, reaped) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = done.send(child.wait_with_output());
        });
        let out = match reaped.recv_timeout(Duration::from_secs(4)) {
            Ok(out) => out.unwrap(),
            Err(_) => {
                unsafe { libc::kill(pid, libc::SIGKILL) };
                let _ = reaped.recv();
                panic!("full-pipe kernel exit child {pid} outlived its 4s deadline; killed");
            }
        };
        let steps = steps_of(&out.stdout);
        assert_eq!(out.status.code(), Some(42), "{:?} {steps:?}", out.status);
        assert_eq!(steps, ["event"], "the exit log must block on the full stderr pipe");
        drop(unread);
    }
}

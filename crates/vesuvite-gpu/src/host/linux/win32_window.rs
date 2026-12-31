use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::Foundation::{HWND, LPARAM, RECT};
use windows_sys::Win32::Graphics::Gdi::{
    GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Threading::GetCurrentProcessId;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GWL_EXSTYLE, GWL_STYLE, GetClientRect, GetWindowLongPtrW, GetWindowPlacement,
    GetWindowThreadProcessId, HWND_NOTOPMOST, HWND_TOP, HWND_TOPMOST, IsWindow, IsWindowVisible, PostMessageW,
    SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOOWNERZORDER, SWP_NOSIZE, SWP_NOZORDER, SetWindowLongPtrW,
    SetWindowPlacement, SetWindowPos, WA_INACTIVE, WINDOWPLACEMENT, WM_ACTIVATE, WM_SYSCHAR, WM_SYSKEYDOWN,
    WS_EX_CLIENTEDGE, WS_EX_DLGMODALFRAME, WS_EX_STATICEDGE, WS_EX_WINDOWEDGE, WS_OVERLAPPEDWINDOW,
};

const WM_APP_BORDERLESS: u32 = 0x8000 + 0x4C;
const WM_APP_WINDOWED: u32 = 0x8000 + 0x4D;

static SHOWN_IN: AtomicUsize = AtomicUsize::new(0);
static OVERSIZED_SWAPCHAIN: AtomicBool = AtomicBool::new(false);
static ON_ALT_ENTER: OnceLock<fn(bool)> = OnceLock::new();
static WINDOWED: Mutex<Option<Windowed>> = Mutex::new(None);

struct Windowed {
    hwnd: usize,
    style: isize,
    ex_style: isize,
    placement: WINDOWPLACEMENT,
    topmost: bool,
}

// SAFETY: a window handle as an integer and plain Win32 POD fields.
unsafe impl Send for Windowed {}

#[derive(Clone, Copy)]
struct Borderless {
    exact: bool,
    composed: bool,
    wine: bool,
}

impl Borderless {
    fn stays_short(self) -> bool {
        !self.exact && !self.wine && self.composed
    }
}

pub fn on_alt_enter(switched: fn(bool)) {
    let _ = ON_ALT_ENTER.set(switched);
}

pub fn set_oversized_swapchain(oversized: bool) {
    OVERSIZED_SWAPCHAIN.store(oversized, Ordering::Relaxed);
}

pub(crate) fn update_oversized_for_extent(width: u32, height: u32) {
    let hwnd = SHOWN_IN.load(Ordering::Acquire) as HWND;
    if hwnd.is_null() {
        return;
    }
    let mut monitor: MONITORINFO = unsafe { std::mem::zeroed() };
    monitor.cbSize = size_of::<MONITORINFO>() as u32;
    let oversized = unsafe { GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut monitor) != 0 }
        && {
            let mw = (monitor.rcMonitor.right - monitor.rcMonitor.left).max(0) as u32;
            let mh = (monitor.rcMonitor.bottom - monitor.rcMonitor.top).max(0) as u32;
            width > mw || height > mh
        };
    set_oversized_swapchain(oversized);
}

pub(crate) fn shown_window_alive() -> bool {
    let hwnd = SHOWN_IN.load(Ordering::Acquire) as HWND;
    !hwnd.is_null() && window_alive(hwnd)
}

pub(crate) fn clear_shown_window() {
    SHOWN_IN.store(0, Ordering::Release);
}

pub fn attach_title_window() -> Option<(usize, usize)> {
    let hinstance = unsafe { GetModuleHandleW(std::ptr::null()) } as usize;
    if hinstance == 0 {
        return None;
    }
    let current = SHOWN_IN.load(Ordering::Acquire) as HWND;
    if !current.is_null() && window_alive(current) {
        return Some((hinstance, current as usize));
    }
    let hwnd = title_window()?;
    SHOWN_IN.store(hwnd as usize, Ordering::Release);
    apply_startup_display_mode(hwnd as usize);
    Some((hinstance, hwnd as usize))
}

fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> i32 {
        let mut process = 0u32;
        unsafe {
            GetWindowThreadProcessId(hwnd, &mut process);
            if process == GetCurrentProcessId() && IsWindowVisible(hwnd) != 0 {
                *(found as *mut Option<HWND>) = Some(hwnd);
                return 0;
            }
        }
        1
    }
    let mut found: Option<HWND> = None;
    unsafe {
        let _ = EnumWindows(Some(visit), (&raw mut found) as LPARAM);
    }
    found
}

pub fn set_borderless(on: bool) -> bool {
    let hwnd = SHOWN_IN.load(Ordering::Acquire);
    if hwnd == 0 {
        return false;
    }
    let message = if on { WM_APP_BORDERLESS } else { WM_APP_WINDOWED };
    // SAFETY: posts a private app message to the presentation window's own message thread.
    unsafe { PostMessageW(hwnd as HWND, message, 0, 0) != 0 }
}

pub fn alt_enter(hwnd: *mut c_void, message: u32, wparam: usize, lparam: isize) -> bool {
    if message == WM_APP_BORDERLESS && hwnd as usize == SHOWN_IN.load(Ordering::Acquire) {
        if WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
            switch_borderless(hwnd);
        }
        return true;
    }
    if message == WM_APP_WINDOWED && hwnd as usize == SHOWN_IN.load(Ordering::Acquire) {
        if WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
            switch_borderless(hwnd);
        }
        return true;
    }
    if message == WM_ACTIVATE && hwnd as usize == SHOWN_IN.load(Ordering::Acquire) {
        let topmost = WINDOWED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|w| w.hwnd == hwnd as usize && w.topmost);
        if topmost {
            let active = (wparam & 0xFFFF) != WA_INACTIVE as usize;
            let z_after = if active { HWND_TOPMOST } else { HWND_NOTOPMOST };
            // SAFETY: Z-order update on the presentation window's own thread.
            unsafe {
                let _ = SetWindowPos(
                    hwnd,
                    z_after,
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER,
                );
            }
        }
        return false;
    }
    const ALT: isize = 1 << 29;
    const REPEAT: isize = 1 << 30;
    const VK_RETURN: usize = 0x0D;
    let enter = match message {
        WM_SYSKEYDOWN => wparam == VK_RETURN,
        WM_SYSCHAR => wparam == usize::from(b'\r'),
        _ => false,
    };
    if !enter || lparam & ALT == 0 || hwnd as usize != SHOWN_IN.load(Ordering::Acquire) {
        return false;
    }
    if message == WM_SYSKEYDOWN && lparam & REPEAT == 0 {
        switch_borderless(hwnd);
        report_key_switch(ON_ALT_ENTER.get());
    }
    true
}

pub(crate) fn shown_client_size() -> Option<[u32; 2]> {
    let hwnd = SHOWN_IN.load(Ordering::Acquire) as HWND;
    if hwnd.is_null() {
        return None;
    }
    // SAFETY: plain client-rect query on the presentation window.
    let mut rc: RECT = unsafe { std::mem::zeroed() };
    if unsafe { GetClientRect(hwnd, &mut rc) } == 0 {
        return None;
    }
    let w = (rc.right - rc.left).max(0) as u32;
    let h = (rc.bottom - rc.top).max(0) as u32;
    (w > 0 && h > 0).then_some([w, h])
}

pub(crate) fn shown_dpi() -> Option<(u32, u32)> {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetThreadDpiAwarenessContext(context: isize) -> isize;
    }
    #[link(name = "shcore")]
    unsafe extern "system" {
        fn GetDpiForMonitor(monitor: *mut c_void, kind: u32, x: *mut u32, y: *mut u32) -> i32;
    }
    const PER_MONITOR: isize = -4;
    const EFFECTIVE: u32 = 0;
    let hwnd = SHOWN_IN.load(Ordering::Acquire) as HWND;
    if hwnd.is_null() {
        return None;
    }
    // SAFETY: queries monitor DPI and client rect for this process's window and restores thread DPI context.
    unsafe {
        let was = SetThreadDpiAwarenessContext(PER_MONITOR);
        let (mut x, mut y) = (0u32, 0u32);
        let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        let asked = GetDpiForMonitor(monitor, EFFECTIVE, &mut x, &mut y);
        let mut client: RECT = std::mem::zeroed();
        let sized = GetClientRect(hwnd, &mut client);
        if was != 0 {
            SetThreadDpiAwarenessContext(was);
        }
        (asked >= 0 && y > 0 && sized != 0 && client.bottom > client.top)
            .then(|| (y, (client.bottom - client.top) as u32))
    }
}

fn window_alive(hwnd: HWND) -> bool {
    // SAFETY: `IsWindow` validates any handle without dereferencing it.
    unsafe { IsWindow(hwnd) != 0 }
}

fn apply_startup_display_mode(hwnd: usize) {
    let display_mode = std::env::var("VSV_DISPLAY_MODE")
        .or_else(|_| std::env::var("DARNER_DISPLAY_MODE"))
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    match display_mode.as_str() {
        "borderless" | "borderless-fullscreen" | "borderless_fullscreen" | "fullscreen" | "exclusive" => {
            // SAFETY: posts deferred borderless switch so it runs on the window's own thread.
            unsafe {
                let _ = PostMessageW(hwnd as HWND, WM_APP_BORDERLESS, 0, 0);
            }
            tracing::info!(mode = %display_mode, "display mode: borderless fullscreen queued at start");
        }
        "" | "windowed" => {}
        other => {
            eprintln!("VSV_DISPLAY_MODE={other}: not windowed or borderless; staying windowed");
        }
    }
}

fn report_key_switch(switched: Option<&fn(bool)>) {
    let borderless = WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).is_some();
    if let Some(switched) = switched {
        switched(borderless);
    }
}

fn switch_borderless(hwnd: HWND) {
    let was = WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).take();
    // SAFETY: called on the window's own thread with a live HWND.
    unsafe {
        if let Some(was) = was.filter(|w| w.hwnd == hwnd as usize) {
            SetWindowLongPtrW(hwnd, GWL_STYLE, was.style);
            SetWindowLongPtrW(hwnd, GWL_EXSTYLE, was.ex_style);
            let _ = SetWindowPlacement(hwnd, &was.placement);
            let (after, flags) = if was.topmost {
                (HWND_NOTOPMOST, SWP_NOMOVE | SWP_NOSIZE | SWP_NOOWNERZORDER | SWP_FRAMECHANGED)
            } else {
                (std::ptr::null_mut(), SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED)
            };
            let _ = SetWindowPos(hwnd, after, 0, 0, 0, 0, flags);
            tracing::debug!("Alt+Enter: the window is back as it was");
            return;
        }
        let mut placement: WINDOWPLACEMENT = std::mem::zeroed();
        placement.length = size_of::<WINDOWPLACEMENT>() as u32;
        let mut monitor: MONITORINFO = std::mem::zeroed();
        monitor.cbSize = size_of::<MONITORINFO>() as u32;
        if GetWindowPlacement(hwnd, &mut placement) == 0
            || GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut monitor) == 0
        {
            tracing::warn!("Alt+Enter: the window's place or its monitor is not known; the window stays as it is");
            return;
        }
        let style = GetWindowLongPtrW(hwnd, GWL_STYLE);
        let ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        let frame = WS_OVERLAPPEDWINDOW as isize;
        let edges = (WS_EX_DLGMODALFRAME | WS_EX_WINDOWEDGE | WS_EX_CLIENTEDGE | WS_EX_STATICEDGE) as isize;
        SetWindowLongPtrW(hwnd, GWL_STYLE, style & !frame);
        SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ex_style & !edges);
        let m = monitor.rcMonitor;
        let env_on = |name: &str| {
            std::env::var(name)
                .ok()
                .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
        };
        let composed = OVERSIZED_SWAPCHAIN.load(Ordering::Relaxed)
            || env_on("VSV_NO_TEARING")
            || env_on("VSV_BORDERLESS_COMPOSED");
        let short = Borderless {
            exact: env_on("VSV_BORDERLESS_EXACT"),
            composed,
            wine: super::on_wine(),
        }
        .stays_short();
        let borderless_h = if short {
            (m.bottom - m.top).saturating_sub(1)
        } else {
            m.bottom - m.top
        };
        let z_after = if short { HWND_TOPMOST } else { HWND_TOP };
        let _ = SetWindowPos(
            hwnd,
            z_after,
            m.left,
            m.top,
            m.right - m.left,
            borderless_h,
            SWP_NOOWNERZORDER | SWP_FRAMECHANGED,
        );
        *WINDOWED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Windowed {
            hwnd: hwnd as usize,
            style,
            ex_style,
            placement,
            topmost: short,
        });
        tracing::debug!(
            left = m.left,
            top = m.top,
            width = m.right - m.left,
            height = m.bottom - m.top,
            "Alt+Enter: the window covers its monitor, without a frame"
        );
    }
}

#[cfg(test)]
mod alt_enter_tests {
    use std::sync::atomic::{AtomicU8, Ordering};

    use super::{WINDOWED, WINDOWPLACEMENT, Windowed, report_key_switch};

    static GIVEN: AtomicU8 = AtomicU8::new(0);

    fn record(borderless: bool) {
        GIVEN.store(if borderless { 2 } else { 1 }, Ordering::SeqCst);
    }

    fn set_windowed(was: Option<Windowed>) {
        *WINDOWED.lock().unwrap_or_else(|e| e.into_inner()) = was;
    }

    fn a_window_before() -> Windowed {
        // SAFETY: zeroed POD struct for unit-testing mode reporting.
        let placement: WINDOWPLACEMENT = unsafe { std::mem::zeroed() };
        Windowed { hwnd: 1, style: 0, ex_style: 0, placement, topmost: false }
    }

    #[test]
    fn the_key_switch_reports_the_resulting_mode() {
        let switched: fn(bool) = record;
        set_windowed(Some(a_window_before()));
        report_key_switch(Some(&switched));
        let to_borderless = GIVEN.load(Ordering::SeqCst);
        set_windowed(None);
        report_key_switch(Some(&switched));
        let to_windowed = GIVEN.load(Ordering::SeqCst);
        GIVEN.store(0, Ordering::SeqCst);
        report_key_switch(Some(&switched));
        let after_failure = GIVEN.load(Ordering::SeqCst);
        GIVEN.store(0, Ordering::SeqCst);
        report_key_switch(None);
        let unregistered = GIVEN.load(Ordering::SeqCst);
        set_windowed(None);
        assert_eq!(to_borderless, 2);
        assert_eq!(to_windowed, 1);
        assert_eq!(after_failure, 1, "a failed switch reports the unchanged (windowed) mode");
        assert_eq!(unregistered, 0);
    }
}

#[cfg(test)]
mod borderless_tests {
    use super::Borderless;

    fn short(exact: bool, composed: bool, wine: bool) -> bool {
        Borderless { exact, composed, wine }.stays_short()
    }

    #[test]
    fn windows_keeps_a_pixel_off_only_for_composed_flip() {
        assert!(short(false, true, false));
        assert!(!short(false, false, false));
        assert!(!short(true, true, false));
    }

    #[test]
    fn wine_covers_its_monitor_exactly() {
        assert!(!short(false, true, true));
        assert!(!short(false, false, true));
        assert!(!short(true, true, true));
    }
}

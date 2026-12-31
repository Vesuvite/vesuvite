use super::*;

/// Last client position fed to the F10 dock (`f32` bits), kept because `WM_MOUSEWHEEL` carries screen coordinates.
#[cfg(windows)]
static POINTER_X: AtomicU32 = AtomicU32::new(0);
#[cfg(windows)]
static POINTER_Y: AtomicU32 = AtomicU32::new(0);
#[cfg(windows)]
static LAST_HWND: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
static CURSOR_SHOW_PENDING: AtomicBool = AtomicBool::new(false);

/// Releases Windows mouse capture when the menu opens off the window thread (e.g. gamepad chord) and wakes WndProc to unhide the cursor.
#[cfg(windows)]
pub(super) fn release_capture_for_menu() {
    if !CAPTURED.load(Ordering::Relaxed) {
        return;
    }
    CURSOR_SHOW_PENDING.store(true, Ordering::Release);
    set_capture(std::ptr::null_mut(), false);
    let hwnd = LAST_HWND.load(Ordering::Relaxed);
    if hwnd != 0 {
        unsafe {
            windows_sys::Win32::UI::WindowsAndMessaging::PostMessageW(
                hwnd as windows_sys::Win32::Foundation::HWND,
                windows_sys::Win32::UI::WindowsAndMessaging::WM_NULL,
                0,
                0,
            );
        }
    }
}

/// Feeds the F10 dock pointer from a mouse message `lparam` and remembers the client position.
#[cfg(windows)]
fn feed_pointer(lparam: isize, left_down: bool) {
    let (x, y) = lparam_client_xy(lparam);
    POINTER_X.store(x.to_bits(), Ordering::Relaxed);
    POINTER_Y.store(y.to_bits(), Ordering::Relaxed);
    vesuvite_gpu::overlay::pointer::feed_client(x, y, left_down, 0.0);
}

/// Feeds a wheel scroll to the F10 dock at the last client position.
#[cfg(windows)]
fn feed_pointer_wheel(wparam: usize) {
    let x = f32::from_bits(POINTER_X.load(Ordering::Relaxed));
    let y = f32::from_bits(POINTER_Y.load(Ordering::Relaxed));
    vesuvite_gpu::overlay::pointer::feed_client(x, y, wparam_left_down(wparam), wparam_wheel_notches(wparam));
}

/// What the open world map does with a window message: whether the mouse is let go for it (and retaken once the map closes) and whether it goes to `crate::mapmouse`.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MapRoute {
    pub(super) let_go: bool,
    pub(super) to_map: bool,
}

/// [`MapRoute`] of `message` while the map is open; with `VSV_MAP_MOUSE=wheel` (`wheel_only`) the map gets the wheel alone and the mouse is never let go.
#[cfg(windows)]
pub(super) fn map_route(wheel_only: bool, message: u32) -> MapRoute {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    if wheel_only {
        return MapRoute {
            let_go: false,
            to_map: message == wm::WM_MOUSEWHEEL,
        };
    }
    let to_map = matches!(
        message,
        wm::WM_MOUSEMOVE
            | wm::WM_LBUTTONDOWN
            | wm::WM_LBUTTONUP
            | wm::WM_RBUTTONDOWN
            | wm::WM_RBUTTONUP
            | wm::WM_MBUTTONDOWN
            | wm::WM_MBUTTONUP
            | wm::WM_XBUTTONDOWN
            | wm::WM_MOUSEWHEEL
    );
    MapRoute { let_go: true, to_map }
}

#[cfg(windows)]
pub(super) fn should_hide_pad_cursor(message: u32, lparam: isize, foreground: bool) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    message == wm::WM_SETCURSOR && foreground && (lparam as u16) == wm::HTCLIENT as u16
}

#[cfg(windows)]
pub fn handle_window_message(
    hwnd: windows_sys::Win32::Foundation::HWND,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> bool {
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTHEADER, RID_INPUT, RIM_TYPEMOUSE,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    LAST_HWND.store(hwnd as usize, Ordering::Relaxed);
    if CURSOR_SHOW_PENDING.swap(false, Ordering::AcqRel) {
        unsafe {
            while wm::ShowCursor(1) < 0 {}
        }
    }
    let menu_open = crate::settings::is_open();
    if menu_open && CAPTURED.load(Ordering::Relaxed) {
        set_capture(hwnd, false);
    }

    match route_window_message(message, menu_open, mnk_enabled(), || {
        // Fast path for high-rate captured `WM_INPUT` packets: skip `mapmouse::is_map_active()` when the 8 ms poll recently confirmed the map is closed.
        let hint_fresh = {
            let last = LAST_MAP_POLL_US.load(Ordering::Acquire);
            last != 0 && super::super::now().saturating_sub(last) <= MAP_HINT_MAX_AGE_US
        };
        if message == wm::WM_INPUT
            && CAPTURED.load(Ordering::Relaxed)
            && !MAP_RELEASED.load(Ordering::Relaxed)
            && hint_fresh
            && !MAP_OPEN_HINT.load(Ordering::Relaxed)
        {
            false
        } else {
            crate::mapmouse::is_map_active()
        }
    }) {
        WindowRoute::MenuMove => {
            feed_pointer(lparam, wparam_left_down(wparam));
            return false;
        }
        WindowRoute::MenuLeftDown => {
            feed_pointer(lparam, true);
            return false;
        }
        WindowRoute::MenuLeftUp => {
            MOUSE_BUTTONS.fetch_and(!MB_LEFT, Ordering::Relaxed);
            feed_pointer(lparam, false);
            return false;
        }
        WindowRoute::MenuWheel => {
            feed_pointer_wheel(wparam);
            return false;
        }
        WindowRoute::MenuCursor => return false,
        WindowRoute::PadOnly => {
            if CAPTURED.load(Ordering::Relaxed) {
                set_capture(hwnd, false);
            }
            let foreground = unsafe { wm::GetForegroundWindow() == hwnd };
            if should_hide_pad_cursor(message, lparam, foreground) {
                unsafe { wm::SetCursor(std::ptr::null_mut()) };
                return true;
            }
            return false;
        }
        WindowRoute::Map => {
            if !REGISTERED.load(Ordering::Relaxed) {
                register_raw_mouse(hwnd);
            }
            let route = map_route(crate::mapmouse::wheel_only(), message);
            if route.let_go && CAPTURED.load(Ordering::Relaxed) {
                set_capture(hwnd, false);
                MAP_RELEASED.store(true, Ordering::Relaxed);
            }
            if route.to_map {
                crate::mapmouse::on_message(hwnd, message, wparam, lparam);
                return false;
            }
        }
        WindowRoute::Normal => {
            if !REGISTERED.load(Ordering::Relaxed) {
                register_raw_mouse(hwnd);
            }
            if MAP_RELEASED.load(Ordering::Relaxed)
                && matches!(message, wm::WM_MOUSEMOVE | wm::WM_INPUT)
                && !menu_open
            {
                MAP_RELEASED.store(false, Ordering::Relaxed);
                set_capture(hwnd, true);
            }
        }
    }

    match message {
        wm::WM_SIZE | wm::WM_MOVE => {
            if CAPTURED.load(Ordering::Relaxed) {
                clip_cursor_to_client_center(hwnd);
            }
            false
        }
        wm::WM_KILLFOCUS => {
            MAP_RELEASED.store(false, Ordering::Relaxed);
            crate::mapmouse::on_focus_lost();
            set_capture(hwnd, false);
            false
        }
        wm::WM_ACTIVATE => {
            if (wparam & 0xFFFF) == 0 {
                MAP_RELEASED.store(false, Ordering::Relaxed);
                crate::mapmouse::on_focus_lost();
                set_capture(hwnd, false);
            } else if CAPTURED.load(Ordering::Relaxed) {
                clip_cursor_to_client_center(hwnd);
            }
            false
        }
        wm::WM_MOUSEMOVE => false,
        wm::WM_LBUTTONDOWN => {
            if REBIND_CAPTURING.load(Ordering::Relaxed) {
                return false;
            }
            if !CAPTURED.load(Ordering::Relaxed) && super::super::maps_keys() {
                set_capture(hwnd, true);
                return true;
            }
            MOUSE_BUTTONS.fetch_or(MB_LEFT, Ordering::Relaxed);
            false
        }
        wm::WM_LBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_LEFT, Ordering::Relaxed);
            false
        }
        wm::WM_RBUTTONDOWN => {
            MOUSE_BUTTONS.fetch_or(MB_RIGHT, Ordering::Relaxed);
            false
        }
        wm::WM_RBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_RIGHT, Ordering::Relaxed);
            false
        }
        wm::WM_MBUTTONDOWN => {
            if REBIND_CAPTURING.load(Ordering::Relaxed) {
                REBIND_MOUSE_VK.store(0x04, Ordering::Relaxed);
                return true;
            }
            MOUSE_BUTTONS.fetch_or(MB_MIDDLE, Ordering::Relaxed);
            false
        }
        wm::WM_MBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_MIDDLE, Ordering::Relaxed);
            false
        }
        wm::WM_XBUTTONDOWN => {
            let hi = (wparam >> 16) as u16;
            if REBIND_CAPTURING.load(Ordering::Relaxed) {
                if hi == 1 {
                    REBIND_MOUSE_VK.store(0x05, Ordering::Relaxed);
                    return true;
                } else if hi == 2 {
                    REBIND_MOUSE_VK.store(0x06, Ordering::Relaxed);
                    return true;
                }
            }
            if hi == 1 {
                MOUSE_BUTTONS.fetch_or(MB_X1, Ordering::Relaxed);
            } else if hi == 2 {
                MOUSE_BUTTONS.fetch_or(MB_X2, Ordering::Relaxed);
            }
            false
        }
        wm::WM_XBUTTONUP => {
            let hi = (wparam >> 16) as u16;
            if hi == 1 {
                MOUSE_BUTTONS.fetch_and(!MB_X1, Ordering::Relaxed);
            } else if hi == 2 {
                MOUSE_BUTTONS.fetch_and(!MB_X2, Ordering::Relaxed);
            }
            false
        }
        wm::WM_MOUSEWHEEL => {
            if CAPTURED.load(Ordering::Relaxed) {
                let delta = ((wparam >> 16) as u16) as i16;
                let signed = if WHEEL_INVERT.load(Ordering::Relaxed) {
                    -i32::from(delta)
                } else {
                    i32::from(delta)
                };
                WHEEL_ACCUM.fetch_add(signed, Ordering::Relaxed);
            }
            false
        }
        wm::WM_KEYDOWN => {
            // F10 releases capture; F5 toggles force on-foot, F6 toggles capture, F8 cycles vehicle auto-center when hooked, '[' / ']' adjust look sensitivity.
            const VK_F10: usize = 0x79;
            const VK_F5: usize = 0x74;
            const VK_F6: usize = 0x75;
            const VK_F8: usize = 0x77;
            const VK_OEM_4: usize = 0xDB;
            const VK_OEM_6: usize = 0xDD;
            let is_repeat = (lparam & (1 << 30)) != 0;
            if wparam == VK_F10 {
                set_capture(hwnd, false);
            } else if !is_repeat
                && !crate::settings::is_open()
                && !REBIND_CAPTURING.load(Ordering::Relaxed)
            {
                if wparam == VK_F5 {
                    let next = !FORCE_ON_FOOT_MODE.fetch_xor(true, Ordering::SeqCst);
                    tracing::info!(active = next, "mouse: force on-foot mode toggled (F5)");
                    return true;
                } else if wparam == VK_F6 {
                    let next = !CAPTURED.load(Ordering::Relaxed);
                    set_capture(hwnd, next);
                    return true;
                } else if wparam == VK_F8 && crate::vehicle::auto_center_hook_active()
                {
                    let next = crate::vehicle::cycle_auto_center();
                    let _ = set_vehicle_auto_center_mode(next);
                    return true;
                } else if CAPTURED.load(Ordering::Relaxed) {
                    if wparam == VK_OEM_4 {
                        let next = adjust_sensitivity(1.0 / 1.15);
                        tracing::info!(sensitivity = next, "mouse sensitivity decreased");
                        return true;
                    } else if wparam == VK_OEM_6 {
                        let next = adjust_sensitivity(1.15);
                        tracing::info!(sensitivity = next, "mouse sensitivity increased");
                        return true;
                    }
                }
            }
            false
        }
        wm::WM_INPUT => {
            if !CAPTURED.load(Ordering::Relaxed) {
                return false;
            }
            let mut raw = std::mem::MaybeUninit::<RAWINPUT>::zeroed();
            let mut size = size_of::<RAWINPUT>() as u32;
            let got = unsafe {
                GetRawInputData(
                    lparam as HRAWINPUT,
                    RID_INPUT,
                    raw.as_mut_ptr().cast(),
                    &mut size,
                    size_of::<RAWINPUTHEADER>() as u32,
                )
            };
            if got != u32::MAX {
                let raw = unsafe { raw.assume_init() };
                if raw.header.dwType == RIM_TYPEMOUSE as u32 {
                    let m = unsafe { raw.data.mouse };
                    if (m.usFlags & 1) == 0 {
                        // Relative motion
                        RAW_DX.fetch_add(m.lLastX, Ordering::Relaxed);
                        RAW_DY.fetch_add(m.lLastY, Ordering::Relaxed);
                        if m.lLastX != 0 || m.lLastY != 0 {
                            crate::vehicle::note_mouse_motion();
                        }
                        // The direct camera's share (VSV_MOUSE_CAMERA=direct; nothing otherwise).
                        if !RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed) {
                            crate::mousehook::add_motion(m.lLastX, m.lLastY);
                        }
                    }
                }
            }
            false
        }
        _ => false,
    }
}

use super::*;

pub(super) unsafe extern "win64" fn get_system_metrics(index: i32) -> i32 {
    match index {
        0 | 78 => 1920,
        1 | 79 => 1080,
        80 => 1,
        _ => 0,
    }
}

pub(super) unsafe extern "win64" fn system_parameters_info_w(
    _action: u32,
    _param: u32,
    _pv_param: *mut c_void,
    _win_ini: u32,
) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn set_cursor(cursor: usize) -> usize {
    cursor
}

pub(super) unsafe extern "win64" fn load_cursor(_instance: usize, _name: *const c_void) -> usize {
    0x1001
}

pub(super) unsafe extern "win64" fn show_cursor(show: i32) -> i32 {
    let next = if show != 0 {
        CURSOR_SHOW_COUNT.fetch_add(1, Ordering::Relaxed) + 1
    } else {
        CURSOR_SHOW_COUNT.fetch_sub(1, Ordering::Relaxed) - 1
    };
    if let Some(actor) = ensure_wsi_actor() {
        let _ = actor.tx.send(WsiCmd::ShowCursor { show: next >= 0 });
    }
    next
}

pub(super) unsafe extern "win64" fn clip_cursor(rect: *const Rect) -> i32 {
    let active = WSI.lock().ok().map(|st| st.active_hwnd).unwrap_or(0);
    if active != 0 {
        let _ = set_relative_mouse_mode(active, !rect.is_null());
    }
    1
}

pub(super) unsafe extern "win64" fn get_cursor_pos(pt: *mut Point) -> i32 {
    if pt.is_null() {
        return 0;
    }
    if let Ok(st) = WSI.lock() {
        unsafe {
            *pt = Point {
                x: st.mouse_x as i32,
                y: st.mouse_y as i32,
            };
        }
    }
    1
}

pub(super) unsafe extern "win64" fn set_cursor_pos(x: i32, y: i32) -> i32 {
    if let Ok(mut st) = WSI.lock() {
        st.mouse_x = x as f32;
        st.mouse_y = y as f32;
    }
    1
}

pub(super) unsafe extern "win64" fn get_async_key_state(vkey: i32) -> i16 {
    if !(0..256).contains(&vkey) {
        return 0;
    }
    if KEY_STATE[vkey as usize].load(Ordering::Relaxed) {
        -32768i16
    } else {
        0
    }
}

pub(super) unsafe extern "win64" fn get_keyboard_state_win(buf: *mut u8) -> i32 {
    if buf.is_null() {
        return 0;
    }
    for i in 0..256 {
        let val = if KEY_STATE[i].load(Ordering::Relaxed) {
            0x80u8
        } else {
            0u8
        };
        unsafe { *buf.add(i) = val };
    }
    1
}

pub(super) unsafe extern "win64" fn map_virtual_key_w(code: u32, map_type: u32) -> u32 {
    match map_type {
        0 => vk_to_sdl_scancode(code),
        1 | 3 => sdl_scancode_to_vk(code) as u32,
        2 => code,
        _ => 0,
    }
}

pub(super) unsafe extern "win64" fn monitor_from_window(_hwnd: usize, _flags: u32) -> usize {
    0x2001
}

pub(super) unsafe extern "win64" fn monitor_from_point(_pt: u64, _flags: u32) -> usize {
    0x2001
}

pub(super) unsafe extern "win64" fn monitor_from_rect(_rect: *const Rect, _flags: u32) -> usize {
    0x2001
}

pub(super) unsafe extern "win64" fn get_monitor_info_w(_monitor: usize, info: *mut MonitorInfo) -> i32 {
    if info.is_null() {
        return 0;
    }
    unsafe {
        (*info).rc_monitor = Rect {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        };
        (*info).rc_work = (*info).rc_monitor;
        (*info).dw_flags = 1;
    }
    1
}

pub(super) unsafe extern "win64" fn message_box_a(
    _hwnd: usize,
    text: *const c_char,
    caption: *const c_char,
    _kind: u32,
) -> i32 {
    tracing::warn!(caption = %read_cstr(caption), text = %read_cstr(text), "MessageBoxA");
    1
}

pub(super) unsafe extern "win64" fn message_box_w(
    _hwnd: usize,
    text: *const u16,
    caption: *const u16,
    _kind: u32,
) -> i32 {
    tracing::warn!(caption = %read_wstr(caption), text = %read_wstr(text), "MessageBoxW");
    1
}

pub(super) unsafe extern "win64" fn get_desktop_window() -> usize {
    0x0000_0001
}

/// A normal window, or SDL3 borderless fullscreen at the desktop mode (never an exclusive switch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayMode {
    Windowed,
    Borderless,
}

impl DisplayMode {
    /// Reads a `VSV_DISPLAY_MODE` value; the borderless spellings match the Windows host's.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "windowed" => Some(Self::Windowed),
            "borderless" | "borderless-fullscreen" | "borderless_fullscreen" | "fullscreen" | "exclusive" => {
                Some(Self::Borderless)
            }
            _ => None,
        }
    }
}

/// `VSV_DISPLAY_MODE` (then `DARNER_DISPLAY_MODE`): `Ok(None)` if unset or empty, `Err(value)` if unknown.
pub fn display_mode_from_env() -> Result<Option<DisplayMode>, String> {
    let raw = std::env::var("VSV_DISPLAY_MODE")
        .or_else(|_| std::env::var("DARNER_DISPLAY_MODE"))
        .unwrap_or_default();
    resolve_display_mode(&raw)
}

fn resolve_display_mode(raw: &str) -> Result<Option<DisplayMode>, String> {
    if raw.trim().is_empty() {
        return Ok(None);
    }
    DisplayMode::parse(raw).map(Some).ok_or_else(|| raw.trim().to_owned())
}

pub(super) static PRESENT_HWND: AtomicUsize = AtomicUsize::new(0);

/// Names the window the picture is presented to, which the menu's display mode switches.
pub fn mark_present_window(hwnd: usize) {
    if PRESENT_HWND.swap(hwnd, Ordering::AcqRel) != hwnd {
        screen::forget("another window is presented to");
    }
    if hwnd == 0 {
        return;
    }
    let asked = ensure_wsi_actor().is_some_and(|actor| actor.tx.send(WsiCmd::AskScreen).is_ok());
    if !asked {
        screen::forget("nobody can be asked about it");
        tracing::warn!(hwnd, "window: SDL's thread cannot be asked for the screen; its refresh time is not known");
    }
}

/// To be called when `hwnd` is gone.
pub(super) fn unmark_present_window(hwnd: usize) {
    if PRESENT_HWND.compare_exchange(hwnd, 0, Ordering::AcqRel, Ordering::Acquire).is_ok() {
        screen::forget("the window presented to is gone");
    }
}

/// Puts the presented window in or out of borderless fullscreen; false if none is marked or SDL refused.
pub fn set_present_window_borderless(on: bool) -> bool {
    match PRESENT_HWND.load(Ordering::Acquire) {
        0 => false,
        hwnd => set_fullscreen(hwnd, on),
    }
}

fn is_fullscreen(hwnd: usize) -> Option<bool> {
    WSI.lock().ok()?.windows.get(&hwnd).map(|rec| rec.fullscreen)
}

fn set_fullscreen_on_actor_window(api: &Sdl3Api, hwnd: usize, on: bool) -> bool {
    let Some(sdl_ptr) = window_sdl_ptr(hwnd) else {
        return false;
    };
    let ok = unsafe { (api.set_window_fullscreen)(sdl_ptr, on) };
    if ok {
        note_fullscreen(hwnd, on);
    }
    ok
}

fn note_fullscreen(hwnd: usize, on: bool) {
    if let Ok(mut st) = WSI.lock()
        && let Some(rec) = st.windows.get_mut(&hwnd)
    {
        rec.fullscreen = on;
    }
}

pub(super) fn toggle_fullscreen_on_actor(api: &Sdl3Api, hwnd: usize) -> bool {
    is_fullscreen(hwnd).is_some_and(|now| set_fullscreen_on_actor_window(api, hwnd, !now))
}

/// Sets `hwnd`'s window to borderless fullscreen (`on`) or back; true once SDL accepted it, and the state is kept only then.
pub fn set_fullscreen(hwnd: usize, on: bool) -> bool {
    if is_wsi_actor_thread() {
        return load_sdl3().is_some_and(|api| set_fullscreen_on_actor_window(api, hwnd, on));
    }
    let Some(sdl_ptr) = window_sdl_ptr(hwnd) else {
        return false;
    };
    let Some(actor) = ensure_wsi_actor() else {
        return false;
    };
    let (tx, rx) = mpsc::sync_channel(1);
    let sent = actor.tx.send(WsiCmd::SetFullscreen {
        sdl_window: sdl_ptr as usize,
        fullscreen: on,
        reply: tx,
    });
    let ok = sent.is_ok() && rx.recv().unwrap_or(false);
    if ok {
        note_fullscreen(hwnd, on);
    }
    ok
}

pub fn toggle_fullscreen(hwnd: usize) -> bool {
    is_fullscreen(hwnd).is_some_and(|now| set_fullscreen(hwnd, !now))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_mode_values_match_the_windows_host_spellings() {
        for v in ["borderless", "Borderless", " fullscreen ", "exclusive", "borderless-fullscreen", "BORDERLESS_FULLSCREEN"] {
            assert_eq!(DisplayMode::parse(v), Some(DisplayMode::Borderless), "{v:?}");
        }
        assert_eq!(DisplayMode::parse("windowed"), Some(DisplayMode::Windowed));
        assert_eq!(DisplayMode::parse(" WINDOWED\n"), Some(DisplayMode::Windowed));
        assert_eq!(DisplayMode::parse("maximized"), None);
        assert_eq!(DisplayMode::parse(""), None);
    }

    #[test]
    fn display_mode_resolution_tells_unset_from_unknown() {
        assert_eq!(resolve_display_mode(""), Ok(None));
        assert_eq!(resolve_display_mode("  "), Ok(None));
        assert_eq!(resolve_display_mode("borderless"), Ok(Some(DisplayMode::Borderless)));
        assert_eq!(resolve_display_mode("windowed"), Ok(Some(DisplayMode::Windowed)));
        assert_eq!(resolve_display_mode(" kiosk "), Err("kiosk".to_owned()));
    }

    #[test]
    fn fullscreen_requests_on_unknown_or_unmarked_windows_change_nothing() {
        assert!(!set_fullscreen(0xdead_0001, true));
        assert!(!toggle_fullscreen(0xdead_0001));
        assert_eq!(is_fullscreen(0xdead_0001), None);
        mark_present_window(0);
        assert!(!set_present_window_borderless(true));
    }

    #[test]
    fn fullscreen_state_is_kept_only_for_known_windows() {
        let hwnd = 0xdead_0002;
        note_fullscreen(hwnd, true);
        assert_eq!(is_fullscreen(hwnd), None);
    }
}

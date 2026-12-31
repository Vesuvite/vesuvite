//! How often the screen shows a picture that the presented window is on, as SDL has it. Asked on the window's own thread, when something about window or screens changes.

use super::*;

/// `SDL_DisplayMode` of SDL 3.2.
#[repr(C)]
pub(super) struct SdlDisplayMode {
    display: u32,
    format: u32,
    w: c_int,
    h: c_int,
    density: f32,
    refresh_rate: f32,
    numerator: c_int,
    denominator: c_int,
    internal: *mut c_void,
}

pub(super) struct ScreenApi {
    pub(super) display_for_window: unsafe extern "C" fn(*mut c_void) -> u32,
    pub(super) current_mode: unsafe extern "C" fn(u32) -> *const SdlDisplayMode,
    pub(super) name: Option<unsafe extern "C" fn(u32) -> *const c_char>,
}

/// The screen the presented window is on; under gamescope what gamescope's screen says.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Screen {
    /// From one picture to the next.
    pub refresh: Duration,
    pub name: String,
}

static SCREEN: Mutex<Option<Screen>> = Mutex::new(None);

/// `None` while it is not known how often it shows a picture.
pub fn screen() -> Option<Screen> {
    SCREEN.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Stores what the screen of `hwnd` is, unless another window is presented to by now; the entry before, if this one is another.
fn put(cache: &Mutex<Option<Screen>>, present: &AtomicUsize, hwnd: usize, found: Option<Screen>) -> Option<Option<Screen>> {
    let mut screen = cache.lock().unwrap_or_else(|e| e.into_inner());
    if present.load(Ordering::Acquire) != hwnd || *screen == found {
        return None;
    }
    Some(std::mem::replace(&mut *screen, found))
}

/// Nothing is known of a screen until the window presented to now was asked about.
pub(super) fn forget(why: &str) {
    if let Some(Screen { name, .. }) = SCREEN.lock().unwrap_or_else(|e| e.into_inner()).take() {
        tracing::info!(name, why, "window: its screen is not known any more");
    }
}

/// Whether an event of SDL may mean another screen or another mode of it.
pub(super) fn may_change_the_screen(kind: u32) -> bool {
    const DISPLAYS: std::ops::RangeInclusive<u32> = 0x151..=0x157;
    const SHOWN: u32 = 0x202;
    const DISPLAY_CHANGED: u32 = 0x213;
    const ENTER_FULLSCREEN: u32 = 0x217;
    const LEAVE_FULLSCREEN: u32 = 0x218;
    DISPLAYS.contains(&kind) || matches!(kind, SHOWN | DISPLAY_CHANGED | ENTER_FULLSCREEN | LEAVE_FULLSCREEN)
}

fn refresh_ns(mode: &SdlDisplayMode) -> u64 {
    if mode.numerator > 0 && mode.denominator > 0 {
        return 1_000_000_000 * mode.denominator as u64 / mode.numerator as u64;
    }
    if mode.refresh_rate.is_finite() && mode.refresh_rate >= 1.0 { (1e9 / f64::from(mode.refresh_rate)) as u64 } else { 0 }
}

pub(super) fn ask_on_actor(api: &Sdl3Api) {
    let hwnd = PRESENT_HWND.load(Ordering::Acquire);
    if hwnd == 0 {
        return;
    }
    let Some(window) = window_sdl_ptr(hwnd) else {
        if put(&SCREEN, &PRESENT_HWND, hwnd, None).is_some() {
            tracing::warn!(hwnd, "window: the one presented to is not known to SDL; nor is its screen");
        }
        return;
    };
    let found = api.screen.as_ref().and_then(|screen| unsafe {
        let display = (screen.display_for_window)(window);
        let ns = (screen.current_mode)(display).as_ref().map_or(0, refresh_ns);
        let name = screen.name.map_or(ptr::null(), |name| name(display));
        let name = if name.is_null() { "without a name".to_owned() } else { CStr::from_ptr(name).to_string_lossy().into_owned() };
        (ns != 0).then(|| Screen { refresh: Duration::from_nanos(ns), name })
    });
    static ASKED: AtomicBool = AtomicBool::new(false);
    let first = !ASKED.swap(true, Ordering::Relaxed);
    if put(&SCREEN, &PRESENT_HWND, hwnd, found.clone()).is_none() && !first {
        return;
    }
    match found {
        Some(Screen { refresh, name }) => tracing::info!(name, refresh_ms = refresh.as_secs_f64() * 1e3, hz = 1.0 / refresh.as_secs_f64(), "window: the screen it is on"),
        None => tracing::warn!("window: SDL does not say how often the screen shows a picture"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mode_is_read_where_sdl_puts_it_and_an_unknown_rate_is_none() {
        assert_eq!(std::mem::size_of::<SdlDisplayMode>(), 40);
        assert_eq!((std::mem::offset_of!(SdlDisplayMode, refresh_rate), std::mem::offset_of!(SdlDisplayMode, numerator)), (20, 24));
        let mode = |refresh_rate, numerator, denominator| SdlDisplayMode { display: 1, format: 0, w: 1, h: 1, density: 1.0, refresh_rate, numerator, denominator, internal: ptr::null_mut() };
        assert_eq!(refresh_ns(&mode(59.94, 60_000, 1_001)), 16_683_333);
        assert_eq!(refresh_ns(&mode(144.0, 0, 0)), 6_944_444);
        for unknown in [mode(0.0, 0, 0), mode(f32::NAN, 0, 1), mode(-1.0, 60, 0)] {
            assert_eq!(refresh_ns(&unknown), 0);
        }
    }

    #[test]
    fn an_answer_about_a_window_that_is_gone_is_not_kept() {
        let screen = |name: &str| Some(Screen { refresh: Duration::from_millis(4), name: name.to_owned() });
        let (cache, present) = (Mutex::new(None), AtomicUsize::new(1));
        assert_eq!(put(&cache, &present, 1, screen("a")), Some(None));
        assert_eq!(put(&cache, &present, 1, screen("a")), None, "no news");
        assert_eq!(put(&cache, &present, 1, None), Some(screen("a")), "its window is gone");
        for now in [0, 2] {
            present.store(now, Ordering::Release);
            assert_eq!(put(&cache, &present, 1, screen("a")), None, "{now}");
            assert_eq!(*cache.lock().unwrap(), None, "{now}: asked before the window changed, answered behind it");
        }
    }

    #[test]
    fn moving_to_another_screen_asks_again_and_a_mouse_does_not() {
        for kind in [0x156, 0x202, 0x213, 0x217] {
            assert!(may_change_the_screen(kind), "{kind:#x}");
        }
        for kind in [SDL_EVENT_MOUSE_MOTION, SDL_EVENT_KEY_DOWN, SDL_EVENT_WINDOW_RESIZED, SDL_EVENT_WINDOW_FOCUS_GAINED] {
            assert!(!may_change_the_screen(kind), "{kind:#x}");
        }
    }
}

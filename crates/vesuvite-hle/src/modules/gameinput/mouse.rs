//! Mouse & Keyboard support for `vesuvite` (`VSV_CONTROLS=auto|mnk|pad`): raw-input look on the right stick, buttons and wheel as pad inputs, `controls.ini` binds, click capture, the world-map mouse (`crate::mapmouse`) and the F10 dock pointer.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER, RIGHT_STICK,
    UP, VIEW, X, Y, KeyState,
};
mod table;
pub(crate) use table::*;
mod keys;
pub(crate) use keys::*;
mod store;
use store::*;
mod setters;
pub(crate) use setters::*;
mod profile;
pub(crate) use profile::*;
mod queries;
pub use queries::*;
#[cfg(windows)]
mod window;
#[cfg(windows)]
pub use window::*;
mod look;
use look::*;


#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ControlsMode {
    Auto,
    Mnk,
    Pad,
}

pub fn controls_mode() -> ControlsMode {
    static MODE: OnceLock<ControlsMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let v = std::env::var("VSV_CONTROLS")
            .or_else(|_| std::env::var("DARNER_CONTROLS"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        match v.as_str() {
            "mnk" | "kbm" | "kb" | "mouse" | "keyboard" => ControlsMode::Mnk,
            "pad" | "controller" | "gamepad" => ControlsMode::Pad,
            _ => ControlsMode::Auto,
        }
    })
}

pub fn mnk_enabled() -> bool {
    if controls_mode() == ControlsMode::Pad {
        return false;
    }
    if !STORE_INIT.load(Ordering::Acquire) {
        let _ = store();
    }
    MNK_LIVE_ENABLED.load(Ordering::Relaxed)
}

static RAW_DX: AtomicI32 = AtomicI32::new(0);
static RAW_DY: AtomicI32 = AtomicI32::new(0);
static WHEEL_ACCUM: AtomicI32 = AtomicI32::new(0);
static MOUSE_BUTTONS: AtomicU32 = AtomicU32::new(0);
static CAPTURED: AtomicBool = AtomicBool::new(false);
#[cfg(windows)]
static REGISTERED: AtomicBool = AtomicBool::new(false);
static STORE_INIT: AtomicBool = AtomicBool::new(false);
static MNK_LIVE_ENABLED: AtomicBool = AtomicBool::new(true);
static REBIND_CAPTURING: AtomicBool = AtomicBool::new(false);
static REBIND_MOUSE_VK: AtomicU8 = AtomicU8::new(0);
static CONFIG_REV: AtomicU64 = AtomicU64::new(0);
static SENS_BITS: AtomicU32 = AtomicU32::new(0);
static INVERT_Y: AtomicBool = AtomicBool::new(false);
static WHEEL_INVERT: AtomicBool = AtomicBool::new(false);
/// `lmb_melee` / `VSV_LMB_MELEE` (off by default): on foot and unarmed, LMB also presses X (needs `crate::vehicle::is_unarmed`, build 1.0.2.1).
static LMB_MELEE: AtomicBool = AtomicBool::new(false);
/// `ads_sensitivity` / `VSV_ADS_SENS` (1.0 by default): the look sensitivity multiplier while aiming a weapon on foot.
static ADS_SENS_BITS: AtomicU32 = AtomicU32::new(0);
/// Aiming a weapon on foot now (set by `mnk_pad`).
static ARMED_AIMING: AtomicBool = AtomicBool::new(false);
/// `walk_scale` / `VSV_WALK_SCALE`: the left stick length while the walk key is held.
static WALK_SCALE_BITS: AtomicU32 = AtomicU32::new(0);
const DEFAULT_WALK_SCALE: f32 = 0.4;
/// Vehicle camera auto-center mode (`vehicle_auto_center` / `VSV_VEHICLE_AUTO_CENTER`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum AutoCenterMode {
    /// Stock title behavior: auto-center vehicle camera normally.
    #[default]
    On = 0,
    /// Hold camera free for 1.5 s after mouse motion, then auto-center smoothly.
    Auto = 1,
    /// Never auto-center vehicle camera while in a vehicle.
    Off = 2,
}

impl AutoCenterMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Auto => "auto",
            Self::Off => "off",
        }
    }

    pub fn ini_value(self) -> &'static str {
        match self {
            Self::On => "1",
            Self::Auto => "auto",
            Self::Off => "0",
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Auto,
            2 => Self::Off,
            _ => Self::On,
        }
    }

    pub fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "auto" | "delay" | "pc" => Some(Self::Auto),
            "0" | "off" | "false" | "no" => Some(Self::Off),
            "1" | "on" | "true" | "yes" => Some(Self::On),
            _ => None,
        }
    }
}

static VEHICLE_AUTO_CENTER_MODE: AtomicU8 = AtomicU8::new(AutoCenterMode::On as u8);
/// `keyboard_driving` / `VSV_KEYBOARD_DRIVING` (off by default; `crate::vehicle`).
static KEYBOARD_DRIVING: AtomicBool = AtomicBool::new(false);
/// The capture was let go because the world map opened; taken back when it closes.
static MAP_RELEASED: AtomicBool = AtomicBool::new(false);
/// True while `right_stick_mouse` (default Alt) is held under `VSV_MOUSE_CAMERA=direct` to steer the Right Stick with the mouse.
static RIGHT_STICK_MOUSE_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Map-open flag cached by the 8 ms poll so high-rate `WM_INPUT` packets skip `mapmouse::is_map_active()` (50 ms staleness guard).
static MAP_OPEN_HINT: AtomicBool = AtomicBool::new(false);
static LAST_MAP_POLL_US: AtomicU64 = AtomicU64::new(0);
const MAP_HINT_MAX_AGE_US: u64 = 50_000;

pub fn right_stick_mouse_active() -> bool {
    RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed)
}

pub(crate) const MIN_SENS: f32 = 0.05;
pub(crate) const MAX_SENS: f32 = 10.0;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ControlMeta {
    pub(crate) key: &'static str,
    pub(crate) aliases: &'static [&'static str],
    pub(crate) label: &'static str,
    pub(crate) about: &'static str,
    pub(crate) default_text: &'static str,
}


/// The keys that fly an aircraft from the pilot's seat (`flight_*` in `controls.ini`), all unbound by default.
#[derive(Clone, Debug, Default, PartialEq)]
struct FlightBinds {
    throttle_up: Vec<u8>,
    throttle_down: Vec<u8>,
    yaw_left: Vec<u8>,
    yaw_right: Vec<u8>,
    pitch_down: Vec<u8>,
    pitch_up: Vec<u8>,
    roll_left: Vec<u8>,
    roll_right: Vec<u8>,
    fire: Vec<u8>,
    gear: Vec<u8>,
}

impl FlightBinds {
    fn all(&self) -> impl Iterator<Item = u8> + '_ {
        [
            &self.throttle_up,
            &self.throttle_down,
            &self.yaw_left,
            &self.yaw_right,
            &self.pitch_down,
            &self.pitch_up,
            &self.roll_left,
            &self.roll_right,
            &self.fire,
            &self.gear,
        ]
        .into_iter()
        .flatten()
        .copied()
    }

    /// Any flight key is bound: only then is the pilot's seat read and flown.
    fn any(&self) -> bool {
        self.all().next().is_some()
    }

    fn claims(&self, vk: u8) -> bool {
        self.all().any(|k| k == vk)
    }
}

const MB_LEFT: u32 = 1 << 0;
const MB_RIGHT: u32 = 1 << 1;
const MB_MIDDLE: u32 = 1 << 2;
const MB_X1: u32 = 1 << 3;
const MB_X2: u32 = 1 << 4;
#[cfg(any(windows, test))]
const MK_LBUTTON: usize = 0x0001;
#[cfg(any(target_os = "linux", test))]
const SDL_BUTTON_LMASK: u32 = 1 << 0;
#[cfg(any(windows, test))]
const WHEEL_DELTA: f32 = 120.0;
#[cfg(any(windows, test))]
const WM_SETCURSOR_MSG: u32 = 0x0020;
#[cfg(any(windows, test))]
const WM_MOUSEMOVE_MSG: u32 = 0x0200;
#[cfg(any(windows, test))]
const WM_LBUTTONDOWN_MSG: u32 = 0x0201;
#[cfg(any(windows, test))]
const WM_LBUTTONUP_MSG: u32 = 0x0202;
#[cfg(any(windows, test))]
const WM_MOUSEWHEEL_MSG: u32 = 0x020A;

/// Routing decision for a Win32 mouse/cursor message: open F10 dock takes priority over pad-only hiding and world-map routing.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WindowRoute {
    MenuMove,
    MenuLeftDown,
    MenuLeftUp,
    MenuWheel,
    MenuCursor,
    PadOnly,
    Map,
    Normal,
}

#[cfg(any(windows, test))]
pub(super) fn route_window_message(
    message: u32,
    menu_open: bool,
    mnk_on: bool,
    map_open: impl FnOnce() -> bool,
) -> WindowRoute {
    if menu_open {
        match message {
            WM_MOUSEMOVE_MSG => return WindowRoute::MenuMove,
            WM_LBUTTONDOWN_MSG => return WindowRoute::MenuLeftDown,
            WM_LBUTTONUP_MSG => return WindowRoute::MenuLeftUp,
            WM_MOUSEWHEEL_MSG => return WindowRoute::MenuWheel,
            WM_SETCURSOR_MSG if !mnk_on => return WindowRoute::MenuCursor,
            _ => {}
        }
    }
    if !mnk_on {
        return WindowRoute::PadOnly;
    }
    if !menu_open && map_open() {
        return WindowRoute::Map;
    }
    WindowRoute::Normal
}

/// Signed client `(x, y)` from a mouse message `lparam` (LOWORD / HIWORD as `i16`, negative off the client area).
#[cfg(any(windows, test))]
fn lparam_client_xy(lparam: isize) -> (f32, f32) {
    (f32::from(lparam as i16), f32::from((lparam >> 16) as i16))
}

/// Whether the left button is held per the `MK_LBUTTON` flag in a mouse message `wparam`.
#[cfg(any(windows, test))]
fn wparam_left_down(wparam: usize) -> bool {
    wparam & MK_LBUTTON != 0
}

/// Signed wheel notches from a `WM_MOUSEWHEEL` `wparam` (HIWORD as `i16`, 120 units per notch, positive away from the user).
#[cfg(any(windows, test))]
fn wparam_wheel_notches(wparam: usize) -> f32 {
    f32::from((wparam >> 16) as i16) / WHEEL_DELTA
}

/// Menu pointer sample from the SDL snapshot: SDL window units equal client pixels because windows are created without `SDL_WINDOW_HIGH_PIXEL_DENSITY`, `wheel_y` is already notches.
#[cfg(any(target_os = "linux", test))]
fn sdl_menu_pointer(x: f32, y: f32, sdl_buttons: u32, wheel_y: f32) -> (f32, f32, bool, f32) {
    (x, y, sdl_buttons & SDL_BUTTON_LMASK != 0, wheel_y)
}

#[cfg(any(target_os = "linux", test))]
fn apply_linux_menu_pointer(
    captured: bool,
    px: f32,
    py: f32,
    sdl_mb: u32,
    wheel_y: f32,
    release_capture: impl FnOnce(),
    feed: impl FnOnce(f32, f32, bool, f32),
) {
    if captured {
        release_capture();
    }
    let (x, y, left, notches) = sdl_menu_pointer(px, py, sdl_mb, wheel_y);
    feed(x, y, left, notches);
}

/// Releases mouse capture immediately when the settings menu opens (covers both F10 and gamepad chords).
pub(super) fn release_menu_capture() {
    #[cfg(target_os = "linux")]
    {
        let (_clicked_hwnd, active_hwnd, _focus_lost, _f10_pressed, _wheel_y) =
            vesuvite_win32_linux::wsi_sdl3::take_mouse_events();
        if CAPTURED.load(Ordering::Relaxed) {
            set_capture(active_hwnd as *mut std::ffi::c_void, false);
        }
        let _ = vesuvite_win32_linux::wsi_sdl3::mouse_snapshot();
    }
    #[cfg(windows)]
    {
        window::release_capture_for_menu();
    }
}

/// Polls dock pointer input and releases capture while the F10 menu is open, independent of gameplay input blocking or pad-only mode.
pub(super) fn poll_menu_pointer() {
    if !crate::settings::is_open() {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        let (_clicked_hwnd, active_hwnd, _focus_lost, _f10_pressed, wheel_y) =
            vesuvite_win32_linux::wsi_sdl3::take_mouse_events();
        let (px, py, _dx, _dy, sdl_mb) = vesuvite_win32_linux::wsi_sdl3::mouse_snapshot();
        apply_linux_menu_pointer(
            CAPTURED.load(Ordering::Relaxed),
            px,
            py,
            sdl_mb,
            wheel_y,
            || set_capture(active_hwnd as *mut std::ffi::c_void, false),
            vesuvite_gpu::overlay::pointer::feed_client,
        );
    }
    #[cfg(windows)]
    {
        window::release_capture_for_menu();
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Bindings {
    /// Virtual key code to button bit.
    buttons: Vec<(u8, u32)>,
    /// Keys or side mouse buttons that press LS + RS together (Focus / Special).
    focus_vks: Vec<u8>,
    left_trigger_vk: u8,
    right_trigger_vk: u8,
    move_up: u8,
    move_down: u8,
    move_left: u8,
    move_right: u8,
    /// Vehicle handbrake key when `keyboard_driving = 1` (default Space -> Xbox A, or Xbox X in Cinematic Camera).
    handbrake_vk: u8,
    /// Modifier held under `VSV_MOUSE_CAMERA=direct` to steer the Right Stick with the mouse (default Alt).
    right_stick_mouse_vk: u8,
    /// Held: walk (the left stick shortened to `walk_scale`); none unless `walk` or `VSV_WALK_KEY` names keys.
    walk_vks: Vec<u8>,
    /// Held while driving (`keyboard_driving`): sounds the horn (presses LS); none by default.
    horn_vks: Vec<u8>,
    /// Held while driving: radio / vehicle menu (presses D-pad Left); none by default.
    radio_vks: Vec<u8>,
    /// Held while driving: headlights (presses B); none by default.
    headlights_vks: Vec<u8>,
    /// Held: the mouse places the left / right stick (puzzle drag); none by default.
    left_drag_vks: Vec<u8>,
    right_drag_vks: Vec<u8>,
    /// Pilot-seat keys. None by default.
    flight: FlightBinds,
}


struct LiveStore {
    path: PathBuf,
    raw_text: String,
    entries: HashMap<String, String>,
    bindings: Arc<Bindings>,
    sens: f32,
    invert_y: bool,
    wheel_invert: bool,
    vehicle_auto_center: AutoCenterMode,
    keyboard_driving: bool,
    enabled: bool,
    profile: Profile,
}




pub(super) fn discard_motion() {
    RAW_DX.store(0, Ordering::Relaxed);
    RAW_DY.store(0, Ordering::Relaxed);
    WHEEL_ACCUM.store(0, Ordering::Relaxed);
    // Blocked input stops calling `mnk_pad`, which otherwise clears this; left set, the F10 Controls row would read the ADS-scaled sensitivity.
    ARMED_AIMING.store(false, Ordering::Relaxed);
    crate::mousehook::clear_motion();
    let mut f = LOOK_FILTER.lock().unwrap_or_else(|e| e.into_inner());
    f.vx = 0.0;
    f.vy = 0.0;
    f.last = None;
    f.last_motion = None;
}
/// Builds a `PadState` from PC Mouse & Keyboard when `VSV_CONTROLS=mnk` or mouse is captured.
pub(super) fn mnk_pad(keys: &[KeyState]) -> PadState {
    let cfg = load_config();
    let on = |vk: u8| -> f32 {
        if key_held(keys, vk) {
            1.0
        } else {
            0.0
        }
    };

    let direct_active = crate::mousehook::active();
    let captured = CAPTURED.load(Ordering::Relaxed);
    let map_open = crate::mapmouse::is_map_active();
    MAP_OPEN_HINT.store(map_open, Ordering::Relaxed);
    LAST_MAP_POLL_US.store(super::now(), Ordering::Release);
    let wheel_open = crate::mousehook::refresh_radial_wheel_cache();

    #[cfg(target_os = "linux")]
    {
        let (clicked_hwnd, active_hwnd, focus_lost, f10_pressed, wheel_y) =
            vesuvite_win32_linux::wsi_sdl3::take_mouse_events();
        if focus_lost || f10_pressed {
            set_capture(active_hwnd as *mut std::ffi::c_void, false);
        } else if clicked_hwnd != 0
            && !CAPTURED.load(Ordering::Relaxed)
            && !crate::settings::is_open()
            && (controls_mode() == ControlsMode::Mnk
                || !super::HOST_PAD_USED.load(Ordering::Relaxed))
        {
            set_capture(clicked_hwnd as *mut std::ffi::c_void, true);
        }
        let (_px, _py, dx, dy, sdl_mb) = vesuvite_win32_linux::wsi_sdl3::mouse_snapshot();
        if CAPTURED.load(Ordering::Relaxed) {
            if dx != 0.0 {
                RAW_DX.fetch_add(dx.round() as i32, Ordering::Relaxed);
            }
            if dy != 0.0 {
                RAW_DY.fetch_add(dy.round() as i32, Ordering::Relaxed);
            }
            if wheel_y != 0.0 {
                let delta = (wheel_y * 120.0).round() as i32;
                let signed = if WHEEL_INVERT.load(Ordering::Relaxed) {
                    -delta
                } else {
                    delta
                };
                WHEEL_ACCUM.fetch_add(signed, Ordering::Relaxed);
            }
        }
        let mut mb = 0u32;
        if sdl_mb & (1 << 0) != 0 {
            mb |= MB_LEFT;
        }
        if sdl_mb & (1 << 2) != 0 {
            mb |= MB_RIGHT;
        }
        if sdl_mb & (1 << 1) != 0 {
            mb |= MB_MIDDLE;
        }
        if sdl_mb & (1 << 3) != 0 {
            mb |= MB_X1;
        }
        if sdl_mb & (1 << 4) != 0 {
            mb |= MB_X2;
        }
        MOUSE_BUTTONS.store(mb, Ordering::Relaxed);
    }

    let captured = CAPTURED.load(Ordering::Relaxed);
    let mb = if captured {
        MOUSE_BUTTONS.load(Ordering::Relaxed)
    } else {
        0
    };

    // Where the player sits, read only when a seat feature is on.
    let force_on_foot = FORCE_ON_FOOT_MODE.load(Ordering::Relaxed);
    let seat = if !force_on_foot && (crate::vehicle::keyboard_driving() || cfg.flight.any()) {
        crate::vehicle::seat()
    } else {
        crate::vehicle::Seat::None
    };
    let driving = crate::vehicle::keyboard_driving() && seat == crate::vehicle::Seat::Driver;
    let flying = cfg.flight.any() && seat == crate::vehicle::Seat::AircraftPilot;
    let flight_mouse = flying && captured && !map_open && FLIGHT_MOUSE.load(Ordering::Relaxed);

    // Right-Stick mouse hold (default Alt) under `VSV_MOUSE_CAMERA=direct`: pauses direct camera look and steers the right stick with the mouse.
    let rs_mouse_held = direct_active
        && captured
        && cfg.right_stick_mouse_vk != 0
        && bound_vk_held(keys, mb, cfg.right_stick_mouse_vk)
        && !key_held(keys, 0x0D) // don't collide with Alt+Enter
        && !key_held(keys, 0x09); // don't collide with Alt+Tab
    // Puzzle drag (`left_stick_drag` / `right_stick_drag`): while held the mouse places that stick and it stays where left.
    let drag_ok = captured && !map_open;
    let left_drag_held = drag_ok && any_bound_vk_held(keys, mb, &cfg.left_drag_vks);
    let right_drag_held = drag_ok && any_bound_vk_held(keys, mb, &cfg.right_drag_vks);
    // The mouse is on a stick now, not the direct camera.
    let mouse_on_pad = rs_mouse_held || left_drag_held || right_drag_held || flight_mouse;
    let was_on_pad = RIGHT_STICK_MOUSE_ACTIVE.swap(mouse_on_pad, Ordering::Relaxed);
    if mouse_on_pad && !was_on_pad {
        crate::mousehook::clear_motion();
    }

    let cinematic = driving && crate::vehicle::is_cinematic_camera_active();
    let mut buttons = if flying {
        eval_flight_buttons(&cfg, keys, mb, direct_active)
    } else {
        eval_buttons(&cfg, keys, mb, driving, cinematic, direct_active)
    };

    let wheel = WHEEL_ACCUM.swap(0, Ordering::Relaxed);
    if wheel > 0 {
        buttons |= LEFT;
    } else if wheel < 0 {
        buttons |= RIGHT;
    }

    // Triggers: a mouse-button bind is read from the mouse buttons; the hard LMB/RMB claims stand only while that trigger is not bound to a mouse button.
    let bound_trigger = |vk: u8, hard_bit: u32| -> f32 {
        if bound_vk_held(keys, mb, vk) {
            1.0
        } else if !is_mouse_vk(vk) && mb & hard_bit != 0 {
            1.0
        } else {
            0.0
        }
    };
    let mut left_trigger = bound_trigger(cfg.left_trigger_vk, MB_RIGHT);
    let mut right_trigger = bound_trigger(cfg.right_trigger_vk, MB_LEFT);
    let mut left_y = on(cfg.move_up) - on(cfg.move_down);
    let mut left_x = on(cfg.move_right) - on(cfg.move_left);
    if driving {
        apply_driving_overrides(
            &cfg,
            keys,
            mb,
            wheel_open,
            cinematic,
            &mut buttons,
            &mut left_trigger,
            &mut right_trigger,
            &mut left_y,
        );
    } else if flying {
        apply_flight_overrides(
            &cfg,
            keys,
            mb,
            &mut buttons,
            &mut left_trigger,
            &mut right_trigger,
            &mut left_x,
            &mut left_y,
        );
    }

    // The world map clicks (`crate::mapmouse`): short presses of A, B, X, LB, RB and the triggers.
    let map = crate::mapmouse::pad();
    for (pressed, bit) in [
        (map.a, A),
        (map.b, B),
        (map.x, X),
        (map.left_shoulder, LEFT_SHOULDER),
        (map.right_shoulder, RIGHT_SHOULDER),
    ] {
        if pressed {
            buttons |= bit;
        }
    }
    if map.left_trigger {
        left_trigger = 1.0;
    }
    if map.right_trigger {
        right_trigger = 1.0;
    }

    // Weapon-aware extras (off unless asked): unarmed LMB melee and aiming sensitivity; the weapon is read only when one is on.
    let weapon_extras = LMB_MELEE.load(Ordering::Relaxed) || ads_multiplier() != 1.0;
    let on_foot = weapon_extras && crate::vehicle::seat() == crate::vehicle::Seat::None;
    let unarmed = if weapon_extras && on_foot { crate::vehicle::is_unarmed() } else { None };
    apply_lmb_melee(on_foot, wheel_open, mb, LMB_MELEE.load(Ordering::Relaxed), unarmed, &mut buttons);
    ARMED_AIMING.store(
        on_foot && !wheel_open && unarmed == Some(false) && left_trigger > 0.5,
        Ordering::Relaxed,
    );

    let dx = RAW_DX.swap(0, Ordering::Relaxed) as f32;
    let dy = RAW_DY.swap(0, Ordering::Relaxed) as f32;
    let sens = camera_look_sensitivity();
    let invert_y = INVERT_Y.load(Ordering::Relaxed);
    let (left_drag, right_drag) = {
        let mut d = DRAG.lock().unwrap_or_else(|e| e.into_inner());
        let range = drag_range();
        (
            advance_drag(&mut d.left, left_drag_held, dx, dy, range, invert_y),
            advance_drag(&mut d.right, right_drag_held, dx, dy, range, invert_y),
        )
    };
    // With the direct camera live the mouse turns the camera (`mousehook`), not the stick; in menus, the map, the weapon wheel and under `right_stick_mouse` it stays here.
    let (mut rx, mut ry) = if let Some(r) = right_drag {
        r
    } else if left_drag.is_some() {
        (0.0, 0.0)
    } else if flight_mouse {
        let (mx, my) = smooth_mouse_stick(dx, dy, sens, invert_y);
        left_x = stronger(left_x, mx);
        left_y = stronger(left_y, my);
        (0.0, 0.0)
    } else if !rs_mouse_held && crate::mousehook::camera_live() {
        (0.0, 0.0)
    } else if crate::mapmouse::wheel_only() && MAP_OPEN_HINT.load(Ordering::Relaxed) {
        // On the map with `VSV_MAP_MOUSE=wheel` the mouse moves nothing.
        (0.0, 0.0)
    } else {
        smooth_mouse_stick(dx, dy, sens, invert_y)
    };

    // Keyboard fallback for the right stick (I/J/K/L), normalized to the unit circle so diagonal sweeps stay circular.
    if rx == 0.0 && ry == 0.0 {
        (rx, ry) = normalize_unit_circle(on(b'L') - on(b'J'), on(b'I') - on(b'K'));
    }

    if !driving && !flying && cfg.walk_vks.iter().any(|&vk| bound_vk_held(keys, mb, vk)) {
        let scale = match WALK_SCALE_BITS.load(Ordering::Relaxed) {
            0 => DEFAULT_WALK_SCALE,
            bits => f32::from_bits(bits),
        };
        (left_x, left_y) = walk_stick(left_x, left_y, scale);
    }
    if let Some(l) = left_drag {
        (left_x, left_y) = l;
    }

    PadState {
        buttons,
        left_trigger,
        right_trigger,
        left_x,
        left_y,
        right_x: rx,
        right_y: ry,
    }
}
#[cfg(test)]
mod tests;
#[cfg(test)]
mod pointer_tests {
    use super::*;

    fn lparam(x: i16, y: i16) -> isize {
        (((y as u16 as usize) << 16) | x as u16 as usize) as isize
    }

    #[test]
    fn lparam_decodes_signed_client_coordinates() {
        assert_eq!(lparam_client_xy(lparam(640, 360)), (640.0, 360.0));
        assert_eq!(lparam_client_xy(lparam(-12, 480)), (-12.0, 480.0));
        assert_eq!(lparam_client_xy(lparam(1920, -1)), (1920.0, -1.0));
        assert_eq!(lparam_client_xy(lparam(i16::MIN, i16::MAX)), (-32768.0, 32767.0));
    }

    #[test]
    fn wparam_decodes_left_button_bit_only() {
        assert!(wparam_left_down(MK_LBUTTON));
        assert!(wparam_left_down(MK_LBUTTON | 0x0002 | 0x0010));
        assert!(!wparam_left_down(0));
        assert!(!wparam_left_down(0x0002 | 0x0004 | 0x0010));
        assert!(wparam_left_down(((-120i16 as u16 as usize) << 16) | MK_LBUTTON));
    }

    #[test]
    fn wparam_decodes_signed_wheel_notches() {
        let wheel = |delta: i16| (delta as u16 as usize) << 16;
        assert_eq!(wparam_wheel_notches(wheel(120)), 1.0);
        assert_eq!(wparam_wheel_notches(wheel(-120)), -1.0);
        assert_eq!(wparam_wheel_notches(wheel(240) | MK_LBUTTON), 2.0);
        assert_eq!(wparam_wheel_notches(wheel(-60)), -0.5);
        assert_eq!(wparam_wheel_notches(MK_LBUTTON), 0.0);
    }

    #[test]
    fn sdl_snapshot_maps_left_bit_and_passes_position_and_wheel() {
        assert_eq!(sdl_menu_pointer(10.5, -3.0, 0b001, 2.0), (10.5, -3.0, true, 2.0));
        assert_eq!(sdl_menu_pointer(0.0, 0.0, 0b110, -1.0), (0.0, 0.0, false, -1.0));
        assert_eq!(sdl_menu_pointer(5.0, 6.0, 0b111, 0.0), (5.0, 6.0, true, 0.0));
    }

    #[test]
    fn linux_menu_pointer_releases_capture_and_feeds_pointer_even_when_captured() {
        let mut released = false;
        let mut fed = None;
        apply_linux_menu_pointer(
            true,
            320.0,
            180.0,
            SDL_BUTTON_LMASK,
            -2.0,
            || released = true,
            |x, y, left, wheel| fed = Some((x, y, left, wheel)),
        );
        assert!(released);
        assert_eq!(fed, Some((320.0, 180.0, true, -2.0)));

        let mut released_again = false;
        let mut fed_again = None;
        apply_linux_menu_pointer(
            false,
            12.0,
            34.0,
            0,
            1.0,
            || released_again = true,
            |x, y, left, wheel| fed_again = Some((x, y, left, wheel)),
        );
        assert!(!released_again);
        assert_eq!(fed_again, Some((12.0, 34.0, false, 1.0)));
    }

    #[test]
    fn windows_route_prioritizes_open_menu_over_pad_only_and_world_map() {
        let never_map = || -> bool { panic!("map query must be skipped when menu owns pointer or pad-only") };
        for (mnk_on, expected_cursor) in [(false, WindowRoute::MenuCursor), (true, WindowRoute::Normal)] {
            assert_eq!(route_window_message(WM_MOUSEMOVE_MSG, true, mnk_on, never_map), WindowRoute::MenuMove);
            assert_eq!(route_window_message(WM_LBUTTONDOWN_MSG, true, mnk_on, never_map), WindowRoute::MenuLeftDown);
            assert_eq!(route_window_message(WM_LBUTTONUP_MSG, true, mnk_on, never_map), WindowRoute::MenuLeftUp);
            assert_eq!(route_window_message(WM_MOUSEWHEEL_MSG, true, mnk_on, never_map), WindowRoute::MenuWheel);
            assert_eq!(route_window_message(WM_SETCURSOR_MSG, true, mnk_on, never_map), expected_cursor);
        }
        // Non-dock messages while menu is open still skip world-map routing so clicks never leak to the map behind the dock.
        assert_eq!(route_window_message(0x0204, true, true, || true), WindowRoute::Normal);
        assert_eq!(route_window_message(WM_MOUSEMOVE_MSG, false, false, never_map), WindowRoute::PadOnly);
        assert_eq!(route_window_message(WM_SETCURSOR_MSG, false, false, never_map), WindowRoute::PadOnly);
        assert_eq!(route_window_message(WM_MOUSEMOVE_MSG, false, true, || true), WindowRoute::Map);
        assert_eq!(route_window_message(WM_LBUTTONDOWN_MSG, false, true, || true), WindowRoute::Map);
        assert_eq!(route_window_message(WM_MOUSEWHEEL_MSG, false, true, || true), WindowRoute::Map);
        assert_eq!(route_window_message(WM_MOUSEMOVE_MSG, false, true, || false), WindowRoute::Normal);
    }
}

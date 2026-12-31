//! Lock-free-allocation pointer latch bridging HLE mouse input into the F10 dock menu.

use std::sync::Mutex;

/// Latched pointer event in output pixel coordinates, preserving press-edge coordinates separately from hover position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointerEvent {
    pub x: f32,
    pub y: f32,
    pub press_x: f32,
    pub press_y: f32,
    pub down: bool,
    pub pressed: bool,
    pub wheel: f32,
    pub moved: bool,
}

#[derive(Default)]
struct Latch {
    have: bool,
    x: f32,
    y: f32,
    press_pos: Option<(f32, f32)>,
    down: bool,
    pending: bool,
    pressed: bool,
    wheel: f32,
    moved: bool,
}

static STATE: Mutex<Latch> = Mutex::new(Latch {
    have: false,
    x: 0.0,
    y: 0.0,
    press_pos: None,
    down: false,
    pending: false,
    pressed: false,
    wheel: 0.0,
    moved: false,
});

/// Feeds client-space pointer coordinates, mapping them to output pixels via compose::client_to_output.
pub fn feed_client(cx: f32, cy: f32, left_down: bool, wheel_notches: f32) {
    let Some((x, y)) = super::compose::client_to_output(cx, cy) else {
        return;
    };
    feed_output(x, y, left_down, wheel_notches);
}

/// Feeds already-mapped output-space pointer coordinates into the latch.
pub fn feed_output(x: f32, y: f32, left_down: bool, wheel_notches: f32) {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let moved = !s.have || (x - s.x).abs() > 0.25 || (y - s.y).abs() > 0.25;
    let edge_down = left_down && !s.down;
    let edge_up = !left_down && s.down;
    let wheel_nz = wheel_notches.abs() > 0.0;
    s.have = true;
    s.x = x;
    s.y = y;
    s.down = left_down;
    if edge_down {
        s.pressed = true;
        if s.press_pos.is_none() {
            s.press_pos = Some((x, y));
        }
    }
    if moved {
        s.moved = true;
    }
    s.wheel += wheel_notches;
    if moved || edge_down || edge_up || wheel_nz {
        s.pending = true;
    }
}

/// Consumes the pending pointer event if any move, button edge, or wheel scroll occurred.
pub fn take() -> Option<PointerEvent> {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if !s.pending {
        return None;
    }
    let (press_x, press_y) = s.press_pos.unwrap_or((s.x, s.y));
    let ev = PointerEvent { x: s.x, y: s.y, press_x, press_y, down: s.down, pressed: s.pressed, wheel: s.wheel, moved: s.moved };
    s.pending = false;
    s.pressed = false;
    s.press_pos = None;
    s.wheel = 0.0;
    s.moved = false;
    Some(ev)
}

/// Resets the pointer latch when the menu closes.
pub fn clear() {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    *s = Latch::default();
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn latch_preserves_press_edge_and_accumulates_wheel() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear();
        assert!(take().is_none());
        feed_output(100.0, 200.0, true, 1.0);
        feed_output(105.0, 200.0, true, 2.0);
        let ev = take().expect("latched event");
        assert_eq!(ev.x, 105.0);
        assert_eq!(ev.y, 200.0);
        assert_eq!(ev.press_x, 100.0);
        assert_eq!(ev.press_y, 200.0);
        assert!(ev.down);
        assert!(ev.pressed);
        assert!(ev.moved);
        assert_eq!(ev.wheel, 3.0);
        assert!(take().is_none());
        feed_output(105.0, 200.0, true, 0.0);
        assert!(take().is_none());
        feed_output(105.0, 200.0, false, 0.0);
        let up = take().expect("release edge");
        assert!(!up.down);
        assert!(!up.pressed);
        clear();
    }

    #[test]
    fn press_position_is_preserved_when_cursor_moves_before_take() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear();
        feed_output(100.0, 200.0, true, 0.0);
        feed_output(100.0, 300.0, true, 0.0);
        let ev = take().expect("latched press and move");
        assert!(ev.pressed);
        assert_eq!((ev.press_x, ev.press_y), (100.0, 200.0));
        assert_eq!((ev.x, ev.y), (100.0, 300.0));
        clear();
    }
}

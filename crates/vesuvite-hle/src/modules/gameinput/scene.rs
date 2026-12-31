//! What a scene run (`vesuvite run --scene`) presses on host pad slot 0: A in the menus until the world
//! is up, a short push of the right stick against the title's idle camera, and the right shoulder
//! button to dive. Without [`arm`], which only such a run calls, the host's input is not wrapped.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::{A, KeyState, PadState, RIGHT_SHOULDER, Rumbler, Source};

const PRESS_EVERY: Duration = Duration::from_secs(2);
const PRESS: Duration = Duration::from_millis(150);
const NUDGE: Duration = Duration::from_millis(200);
const NUDGE_X: f32 = 0.5;

struct Pad {
    start: Instant,
    accepting: AtomicBool,
    /// Milliseconds after `start` the nudge ends at.
    nudge_until: AtomicU64,
    diving: AtomicBool,
}

static PAD: OnceLock<Pad> = OnceLock::new();

impl Pad {
    fn new() -> Self {
        Self { start: Instant::now(), accepting: AtomicBool::new(true), nudge_until: AtomicU64::new(0), diving: AtomicBool::new(false) }
    }

    fn over(&self, mut pad: PadState, at: Duration) -> PadState {
        let into_press = Duration::from_millis((at.as_millis() % PRESS_EVERY.as_millis()) as u64);
        if self.accepting.load(Ordering::Relaxed) && at >= PRESS_EVERY && into_press < PRESS {
            pad.buttons |= A;
        }
        if at.as_millis() < u128::from(self.nudge_until.load(Ordering::Relaxed)) {
            pad.right_x = NUDGE_X;
        }
        if self.diving.load(Ordering::Relaxed) {
            pad.buttons |= RIGHT_SHOULDER;
        }
        pad
    }
}

/// Starts pressing A every two seconds. To be called before the title's first call of GameInput.
pub fn arm() {
    PAD.get_or_init(Pad::new);
}

/// The world is up: nothing more is pressed.
pub fn entered() {
    if let Some(pad) = PAD.get() {
        pad.accepting.store(false, Ordering::Relaxed);
    }
}

/// Pushes the right stick a little for a moment.
pub fn nudge() {
    if let Some(pad) = PAD.get() {
        pad.nudge_until.store((pad.start.elapsed() + NUDGE).as_millis() as u64, Ordering::Relaxed);
    }
}

/// Holds the button that dives, or lets it go.
pub fn dive(on: bool) {
    if let Some(pad) = PAD.get() {
        pad.diving.store(on, Ordering::Relaxed);
    }
}

struct Scene {
    host: Box<dyn Source>,
    pad: &'static Pad,
}

impl Source for Scene {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        let host = self.host.pad(slot);
        if slot != 0 {
            return host;
        }
        Some(self.pad.over(host.unwrap_or_default(), self.pad.start.elapsed()))
    }
    fn keys(&mut self) -> Vec<KeyState> {
        self.host.keys()
    }
    fn rumbler(&self) -> Rumbler {
        self.host.rumbler()
    }
}

pub(super) fn wrap(host: Box<dyn Source>) -> Box<dyn Source> {
    match PAD.get() {
        Some(pad) => Box::new(Scene { host, pad }),
        None => host,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_is_pressed_in_the_menus_only_and_the_stick_only_for_a_nudge() {
        let pad = Pad::new();
        let at = |ms| pad.over(PadState::default(), Duration::from_millis(ms));
        assert_eq!(at(0), PadState::default(), "a press before the title reads its pads is lost");
        assert_eq!([2_000, 2_149, 2_150, 3_999, 4_000].map(|ms| at(ms).buttons), [A, A, 0, 0, A]);
        pad.accepting.store(false, Ordering::Relaxed);
        assert_eq!(at(4_000), PadState::default());
        pad.nudge_until.store(5_200, Ordering::Relaxed);
        assert_eq!([5_000, 5_199, 5_200].map(|ms| at(ms).right_x), [NUDGE_X, NUDGE_X, 0.0]);
        pad.diving.store(true, Ordering::Relaxed);
        assert_eq!(at(6_000).buttons, RIGHT_SHOULDER);
        pad.diving.store(false, Ordering::Relaxed);
        assert_eq!(at(6_000), PadState::default());
    }
}

//! Low-latency pacing (Reflex) routed through `HostBackend` (`VK_NV_low_latency2`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Instant;

use vesuvite_gpu_abi::LatencyMarkerKind;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Mode {
    Off = 0,
    On = 1,
    Boost = 2,
}

static SWAPCHAIN: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
pub(crate) fn set_swapchain(swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>) {
    SWAPCHAIN.store(swapchain.map_or(0, vesuvite_gpu_abi::SwapchainHandle::raw), Relaxed);
}

fn current_swapchain() -> Option<vesuvite_gpu_abi::SwapchainHandle> {
    vesuvite_gpu_abi::SwapchainHandle::from_raw(SWAPCHAIN.load(Relaxed))
}

static WANTED: AtomicU8 = AtomicU8::new(Mode::On as u8);
static GIVEN: AtomicU8 = AtomicU8::new(NONE);
static ACTIVE: AtomicBool = AtomicBool::new(false);
const NONE: u8 = u8::MAX;

pub fn set(mode: Mode) {
    WANTED.store(mode as u8, Relaxed);
}

pub fn status() -> String {
    let wanted = WANTED.load(Relaxed);
    if GIVEN.load(Relaxed) != wanted {
        return vesuvite_core::i18n::text("status.reflex_next_frame").to_owned();
    }
    if wanted != Mode::Off as u8 && !ACTIVE.load(Relaxed) {
        if crate::backend::backend().is_some_and(|b| !b.capabilities().supports_low_latency) {
            return vesuvite_core::i18n::format("status.not_there", &[&"VK_NV_low_latency2"]);
        }
        return vesuvite_core::i18n::text("status.reflex_refused").to_owned();
    }
    String::new()
}

fn ensure_active() -> bool {
    let wanted = WANTED.load(Relaxed);
    if GIVEN.load(Relaxed) != wanted {
        give(wanted);
    }
    ACTIVE.load(Relaxed)
}

#[cold]
fn give(wanted: u8) {
    static GIVING: Mutex<()> = Mutex::new(());
    let _one = GIVING.lock().unwrap_or_else(PoisonError::into_inner);
    if GIVEN.load(Relaxed) == wanted {
        return;
    }
    let on = wanted != Mode::Off as u8;
    let Some(backend) = crate::backend::backend() else {
        if !on {
            ACTIVE.store(false, Relaxed);
            GIVEN.store(wanted, Relaxed);
        }
        return;
    };
    let boost = wanted == Mode::Boost as u8;
    let ok = backend.reflex_set_sleep_mode(current_swapchain(), on, boost, 0);
    let active = if !ok {
        if on {
            tracing::warn!("Reflex: HostBackend reflex_set_sleep_mode refused low latency mode");
        }
        false
    } else if on {
        tracing::info!(boost, "Reflex: low latency mode on via HostBackend");
        true
    } else {
        tracing::info!("Reflex: low latency mode off");
        false
    };
    ACTIVE.store(active, Relaxed);
    GIVEN.store(wanted, Relaxed);
}

static LAST: AtomicU64 = AtomicU64::new(0);

fn number() -> u64 {
    LAST.fetch_add(1, Relaxed) + 1
}

static TICK: AtomicU64 = AtomicU64::new(0);
static FLIPPED: AtomicU64 = AtomicU64::new(0);
static BUILT: AtomicU64 = AtomicU64::new(0);

type Frame = (u64, bool);

#[derive(Default)]
struct Submitting {
    posted: VecDeque<Frame>,
    current: Option<Frame>,
}

const POSTED: usize = 4;

fn submitting() -> std::sync::MutexGuard<'static, Submitting> {
    static SUBMITTING: OnceLock<Mutex<Submitting>> = OnceLock::new();
    SUBMITTING.get_or_init(Mutex::default).lock().unwrap_or_else(PoisonError::into_inner)
}

static SLEEPS: AtomicU64 = AtomicU64::new(0);
static SLEPT_US: AtomicU64 = AtomicU64::new(0);
static LONGEST_US: AtomicU64 = AtomicU64::new(0);
static OF_A_TICK: AtomicU64 = AtomicU64::new(0);
static OF_THEIR_OWN: AtomicU64 = AtomicU64::new(0);
static NOT_BEGUN: AtomicU64 = AtomicU64::new(0);
static NOT_RUN: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

fn driver_sleep(frame: u64) -> bool {
    crate::backend::backend().is_some_and(|b| b.reflex_sleep(current_swapchain(), frame))
}

fn mark(frame: u64, kind: LatencyMarkerKind) {
    if !crate::backend::backend().is_some_and(|b| b.reflex_set_marker(current_swapchain(), frame, kind)) {
        REFUSED.fetch_add(1, Relaxed);
    }
}

fn parse_sleep_enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn sleep_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_sleep_enabled(std::env::var("VSV_REFLEX_SLEEP").ok().as_deref());
        if !on {
            tracing::info!(
                "Reflex: pre-tick CPU sleep disabled (VSV_REFLEX_SLEEP=0); latency markers remain active"
            );
        }
        on
    })
}

pub fn tick_begin() {
    if !ensure_active() {
        return;
    }
    let frame = number();
    if sleep_enabled() {
        let _zone = vesuvite_tracy::zone!("Reflex: the driver's sleep before the game tick");
        let before = Instant::now();
        if !driver_sleep(frame) {
            REFUSED.fetch_add(1, Relaxed);
        }
        slept(before.elapsed().as_micros() as u64);
    }
    TICK.store(frame, Relaxed);
    mark(frame, LatencyMarkerKind::SimulationStart);
}

fn slept(us: u64) {
    SLEEPS.fetch_add(1, Relaxed);
    SLEPT_US.fetch_add(us, Relaxed);
    LONGEST_US.fetch_max(us, Relaxed);
}

pub fn tick_end() {
    let frame = TICK.swap(0, Relaxed);
    if frame != 0 && ensure_active() {
        mark(frame, LatencyMarkerKind::SimulationEnd);
    }
}

pub fn frame_built() {
    let frame = TICK.load(Relaxed);
    if frame != 0 && FLIPPED.swap(frame, Relaxed) != frame && BUILT.swap(frame, Relaxed) != 0 {
        NOT_BEGUN.fetch_add(1, Relaxed);
    }
}

pub fn frame_posted(token: u64) {
    let built = BUILT.swap(0, Relaxed);
    if token != 0 {
        NOT_BEGUN.fetch_add(u64::from(built != 0), Relaxed);
        return;
    }
    if !ACTIVE.load(Relaxed) {
        return;
    }
    let frame = if built != 0 { (built, true) } else { (number(), false) };
    let mut submitting = submitting();
    submitting.posted.push_back(frame);
    while submitting.posted.len() > POSTED {
        submitting.posted.pop_front();
        NOT_RUN.fetch_add(1, Relaxed);
    }
}

pub(crate) fn submit_begin() {
    if !ensure_active() {
        return;
    }
    let frame = {
        let mut submitting = submitting();
        let frame = submitting.posted.pop_front().unwrap_or_else(|| (number(), false));
        submitting.current = Some(frame);
        frame.0
    };
    mark(frame, LatencyMarkerKind::SubmitStart);
}

pub(crate) fn present_begin() -> u64 {
    if !ensure_active() {
        return 0;
    }
    let (frame, ticked) = submitting().current.take().unwrap_or_else(|| (number(), false));
    if ticked { &OF_A_TICK } else { &OF_THEIR_OWN }.fetch_add(1, Relaxed);
    mark(frame, LatencyMarkerKind::SubmitEnd);
    mark(frame, LatencyMarkerKind::PresentStart);
    PRESENTING.store(frame, Relaxed);
    frame
}

static PRESENTING: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
pub(crate) fn presenting() -> u64 {
    if ACTIVE.load(Relaxed) { PRESENTING.load(Relaxed) } else { 0 }
}

pub(crate) fn present_end(frame: u64) {
    if frame != 0 && ensure_active() {
        mark(frame, LatencyMarkerKind::PresentEnd);
    }
}

#[allow(dead_code)]
pub(crate) fn line() {
    let sleeps = SLEEPS.swap(0, Relaxed);
    let slept = SLEPT_US.swap(0, Relaxed);
    let longest = LONGEST_US.swap(0, Relaxed);
    if !ACTIVE.load(Relaxed) {
        return;
    }
    if sleeps != 0 {
        tracing::info!(
            "  Reflex: {} sleeps before a game tick since the last line, {:.1} ms on average, the longest {:.1} ms",
            sleeps,
            slept as f64 / 1e3 / sleeps as f64,
            longest as f64 / 1e3,
        );
    }
    tracing::debug!(
        "Reflex since the last line: {} sleeps before a game tick, {:.1} ms on average, the longest {:.1} ms; presents with a tick's frame number {} and with one of their own {}; built frames the render thread did not begin {} and posted ones the submit thread did not {}; calls refused {}",
        sleeps,
        slept as f64 / 1e3 / sleeps.max(1) as f64,
        longest as f64 / 1e3,
        OF_A_TICK.swap(0, Relaxed),
        OF_THEIR_OWN.swap(0, Relaxed),
        NOT_BEGUN.swap(0, Relaxed),
        NOT_RUN.swap(0, Relaxed),
        REFUSED.swap(0, Relaxed),
    );
}

#[cfg(test)]
pub(crate) mod testing {
    use super::{ACTIVE, LONGEST_US, Relaxed, SLEEPS, SLEPT_US};

    pub(crate) struct On;

    impl On {
        pub(crate) fn new() -> Self {
            ACTIVE.store(true, Relaxed);
            On
        }
    }

    impl Drop for On {
        fn drop(&mut self) {
            ACTIVE.store(false, Relaxed);
            for count in [&SLEEPS, &SLEPT_US, &LONGEST_US] {
                count.store(0, Relaxed);
            }
        }
    }

    pub(crate) fn slept(us: u64) {
        super::slept(us);
    }
}

#[cfg(test)]
mod tests {
    use super::parse_sleep_enabled;

    #[test]
    fn reflex_sleep_defaults_on_and_honors_disable_values() {
        assert!(parse_sleep_enabled(None));
        assert!(parse_sleep_enabled(Some("")));
        assert!(parse_sleep_enabled(Some("1")));
        assert!(parse_sleep_enabled(Some("true")));
        assert!(!parse_sleep_enabled(Some("0")));
        assert!(!parse_sleep_enabled(Some("off")));
        assert!(!parse_sleep_enabled(Some("FALSE")));
        assert!(!parse_sleep_enabled(Some(" no ")));
    }
}

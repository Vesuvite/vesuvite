//! F9 performance HUD mode state, frame-generation query, swapchain present counters, and GPU time figures.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// The performance HUD size: off, compact (small), or detailed (medium).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Size {
    Off = 0,
    Small = 1,
    Medium = 2,
}

impl Size {
    pub fn of(n: u32) -> Size {
        match n % 3 {
            1 => Size::Small,
            2 => Size::Medium,
            _ => Size::Off,
        }
    }
}

/// F9 cycle counter modulo 3 (UNREAD until VSV_PERF_OVERLAY is inspected).
static TOGGLES: AtomicU32 = AtomicU32::new(UNREAD);
const UNREAD: u32 = u32::MAX;

/// Serializes toggle and set_size transitions so HUD visibility and session updates stay ordered.
static SIZE_LOCK: Mutex<()> = Mutex::new(());

pub(super) fn toggles() -> u32 {
    let t = TOGGLES.load(Ordering::Acquire);
    if t != UNREAD {
        return t;
    }
    let start = match std::env::var("VSV_PERF_OVERLAY")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "" | "0" | "off" => Size::Off,
        "mini" | "small" => Size::Small,
        _ => Size::Medium,
    };
    let _ = TOGGLES.compare_exchange(UNREAD, start as u32, Ordering::AcqRel, Ordering::Acquire);
    TOGGLES.load(Ordering::Acquire)
}

/// The HUD's current size.
pub fn size() -> Size {
    Size::of(toggles())
}

/// Session counter that increments each time the HUD leaves Off while staying constant between Small and Medium.
pub(super) fn session(t: u32) -> u32 {
    t / 3
}

#[cfg(test)]
pub(super) fn session_now() -> u32 {
    session(toggles())
}

static HELD: AtomicBool = AtomicBool::new(false);

/// Tracks F9 key state and advances the HUD mode on each rising edge.
pub fn key(held: bool) {
    if HELD.swap(held, Ordering::AcqRel) != held && held {
        toggle();
    }
}

/// Advances the HUD to the next size: Off -> Small -> Medium -> Off.
pub fn toggle() {
    let _lock = SIZE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = toggles();
    let now = Size::of(t.wrapping_add(1));
    TOGGLES.store(t.wrapping_add(1), Ordering::Release);
    super::hud::sized(now);
    super::request_repaint(super::Layer::Menu);
    super::hud::hint_now();
}

/// Switches the HUD directly to `size` (used by the F10 quick-settings dock).
pub fn set_size(size: Size) {
    let _lock = SIZE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = toggles();
    let ahead = (size as u32 + 3 - t % 3) % 3;
    if ahead == 0 {
        return;
    }
    TOGGLES.store(t.wrapping_add(ahead), Ordering::Release);
    super::hud::sized(size);
    super::request_repaint(super::Layer::Menu);
    super::hud::hint_now();
}

/// Active frame-generation state: multiplier (0 when off), generator name, and AMD flag.
pub(super) fn generation() -> (u32, &'static str, bool) {
    match crate::dlssfg::running() {
        Some(g) => (
            crate::dlssfg::generated_each() + 1,
            g.name(),
            matches!(g, crate::dlssfg::Generator::Fsr | crate::dlssfg::Generator::Ditto),
        ),
        None => (0, "", false),
    }
}

static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// Records a swapchain present (title frame or generated frame) and drains deferred overlay retirements.
pub(crate) fn presented() {
    PRESENTS.fetch_add(1, Ordering::Relaxed);
    super::compose::on_presented();
}

/// Presents the driver took while frame generation is on, by its own answers.
pub(crate) fn accepted(presents: u64) {
    PRESENTS.fetch_add(presents, Ordering::Relaxed);
}

/// A present that [`accepted`] counts: only drains deferred overlay retirements.
pub(crate) fn queued() {
    super::compose::on_presented();
}

pub(crate) fn presents_count() -> u64 {
    PRESENTS.load(Ordering::Relaxed)
}

/// Per-second GPU busy percentage and copied MB/frame stored as f32 bits (NaN until populated).
static BUSY: AtomicU32 = AtomicU32::new(f32::NAN.to_bits());
static COPIED: AtomicU32 = AtomicU32::new(f32::NAN.to_bits());

/// Updates the per-second GPU busy percentage and copied MB/frame reported by the host meter.
pub(crate) fn second(busy_percent: Option<f64>, copied_mb: f64) {
    BUSY.store((busy_percent.unwrap_or(f64::NAN) as f32).to_bits(), Ordering::Relaxed);
    COPIED.store((copied_mb as f32).to_bits(), Ordering::Relaxed);
}

pub(super) fn busy_pct() -> Option<f32> {
    let v = f32::from_bits(BUSY.load(Ordering::Relaxed));
    (v.is_finite() && v >= 0.0).then_some(v)
}

/// Milliseconds a frame of timestamped work on the graphics queue, as f32 bits (NaN while card times are off).
static GPU_MEASURED: AtomicU32 = AtomicU32::new(f32::NAN.to_bits());

/// The card-time report's milliseconds a frame, or `None` when it measured nothing.
pub(crate) fn measured(ms: Option<f64>) {
    GPU_MEASURED.store((ms.unwrap_or(f64::NAN) as f32).to_bits(), Ordering::Relaxed);
}

pub(super) fn measured_ms() -> Option<f32> {
    let v = f32::from_bits(GPU_MEASURED.load(Ordering::Relaxed));
    (v.is_finite() && v >= 0.0).then_some(v)
}

/// Per-frame present hook forwarding to `hud::frame` (hidden from public docs; exercised by allocation tests).
#[doc(hidden)]
pub fn frame() {
    super::hud::frame();
}

/// Computes 1% low, 0.1% low, and longest frame durations (ms) when at least 100 samples are present.
pub(super) fn frame_lows(times: impl ExactSizeIterator<Item = f32>) -> Option<[f32; 3]> {
    let count = times.len();
    if count < 100 {
        return None;
    }
    let mut samples: Vec<_> = times.collect();
    let one = count.div_ceil(100);
    let tenth = count.div_ceil(1000);
    let descending = |a: &f32, b: &f32| b.total_cmp(a);
    samples.select_nth_unstable_by(one - 1, descending);
    let tail = &mut samples[..one];
    tail.sort_unstable_by(descending);
    Some([
        tail.iter().sum::<f32>() / one as f32,
        tail[..tenth].iter().sum::<f32>() / tenth as f32,
        tail[0],
    ])
}

#[cfg(test)]
pub(super) static TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_lows_match_the_sorted_tail_across_cutoffs_and_ties() {
        for n in [0usize, 99, 100, 101, 200, 999, 1000, 1001, 3600] {
            let mut times: Vec<_> = (0..n).map(|i| (i * 37 % 53 + 5) as f32).collect();
            let got = frame_lows(times.iter().copied());
            if n < 100 {
                assert_eq!(got, None);
                continue;
            }
            times.sort_by(|a, b| b.total_cmp(a));
            let mean = |k: usize| times[..k].iter().sum::<f32>() / k as f32;
            assert_eq!(got, Some([mean(n.div_ceil(100)), mean(n.div_ceil(1000)), times[0]]));
        }
    }

    #[test]
    fn f9_cycle_and_set_size_interleaving_preserve_state_and_sessions() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_size(Size::Off);
        let _ = super::super::take_repaint(super::super::Layer::Menu);
        assert_eq!(size(), Size::Off);

        toggle();
        assert_eq!(size(), Size::Small);
        assert!(super::super::take_repaint(super::super::Layer::Menu));
        let s1 = session_now();

        toggle();
        assert_eq!(size(), Size::Medium);
        assert!(super::super::take_repaint(super::super::Layer::Menu));
        assert_eq!(session_now(), s1);

        toggle();
        assert_eq!(size(), Size::Off);
        assert!(super::super::take_repaint(super::super::Layer::Menu));

        // Direct set_size jumps interleave cleanly with F9 toggle and ignore no-op writes.
        set_size(Size::Medium);
        assert_eq!(size(), Size::Medium);
        assert!(super::super::take_repaint(super::super::Layer::Menu));
        let s2 = session_now();
        assert!(s2 > s1);

        set_size(Size::Medium);
        assert!(!super::super::take_repaint(super::super::Layer::Menu));

        set_size(Size::Small);
        assert_eq!(size(), Size::Small);
        assert!(super::super::take_repaint(super::super::Layer::Menu));
        assert!(session_now() > s2);

        // Key edge-trigger fires once per press and ignores held repeats.
        key(false);
        key(true);
        assert_eq!(size(), Size::Medium);
        key(true);
        assert_eq!(size(), Size::Medium);
        key(false);
        key(true);
        assert_eq!(size(), Size::Off);
        key(false);
    }

    #[test]
    fn measured_gpu_time_is_absent_until_fed_and_after_clearing() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for bad in [None, Some(f64::NAN), Some(-0.5), Some(f64::INFINITY)] {
            measured(bad);
            assert_eq!(measured_ms(), None);
        }
        measured(Some(3.75));
        assert_eq!(measured_ms(), Some(3.75));
        measured(None);
        assert_eq!(measured_ms(), None);
    }
}

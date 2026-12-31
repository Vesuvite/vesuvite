//! One present of the title at a time has frame generation's turn: from before its generation until its pictures were handed over or given back. The generated picture is one and the same for all, so nobody else may write it meanwhile.

use std::sync::Condvar;

use super::*;

/// How long a present waits for the turn of another: as long as for a second picture of the swapchain. A turn that takes longer has met something slow, and then the title's thread goes on with its frame alone.
pub(super) const MOST_WAIT: Duration = Duration::from_millis(100);

#[derive(Default)]
struct Line {
    taken: bool,
    waiting: usize,
}

static LINE: Mutex<Line> = Mutex::new(Line { taken: false, waiting: 0 });
static FREE: Condvar = Condvar::new();

/// The turn, until it is dropped.
pub(super) struct Hold(());

impl Drop for Hold {
    fn drop(&mut self) {
        held(&LINE).taken = false;
        FREE.notify_all();
    }
}

/// The turn, waited for `most` at the most.
pub(super) fn take(most: Duration) -> Option<Hold> {
    let mut line = held(&LINE);
    line.waiting += 1;
    let (mut line, _) = FREE.wait_timeout_while(line, most, |line| line.taken).unwrap_or_else(|e| e.into_inner());
    line.waiting -= 1;
    if line.taken {
        return None;
    }
    line.taken = true;
    Some(Hold(()))
}

#[cfg(test)]
pub(crate) fn waiting_for_test() -> usize {
    held(&LINE).waiting
}

static STEPPED_BACK: vesuvite_core::faults::FaultCounter = vesuvite_core::faults::FaultCounter::new(vesuvite_core::faults::FaultKind::Fault, "gpu.dlssfg", "stepped_back")
    .what("a frame's pictures were handed over behind those of a later frame: the picture on the screen went back once");

/// The newest frame of the title whose pictures were handed over while frame generation is on.
static NEWEST: AtomicU64 = AtomicU64::new(0);

/// The hand-over of `frame`'s pictures: that of a present that went past comes ahead of a pair or behind it, never into it. Taken only while frame generation is on, and for no longer than the hand-over.
/// Acquired pictures must be presented, so one that was overtaken since [`overtaken`] asked still goes, and is counted: only `vkReleaseSwapchainImages` could give it back unshown.
pub(crate) fn handing_over(frame: u64) -> MutexGuard<'static, ()> {
    static HANDING: Mutex<()> = Mutex::new(());
    let handing = held(&HANDING);
    let newest = NEWEST.fetch_max(frame, Relaxed);
    if frame < newest {
        let nth = STEPPED_BACK.hit();
        if vesuvite_core::faults::should_warn_pow2(nth) {
            tracing::warn!(nth, frame, newest, "frame generation: a frame is shown behind a later one, the picture goes back once (said at powers of two)");
        }
    }
    handing
}

/// Whether a later frame than `frame` is or was handed over: asked, without a wait for a hand-over that goes on, while frame generation is on and nothing is acquired, so that the frame can be left out.
pub(crate) fn overtaken(frame: u64) -> bool {
    #[cfg(test)]
    if let Some(run) = MEANWHILE.take() {
        run();
    }
    let out = frame < NEWEST.load(Relaxed);
    if out {
        refused(Refused::Overtaken);
    }
    out
}

#[cfg(test)]
thread_local! {
    /// What another thread does before this one's next frame asks whether it was overtaken; nothing is held there but the turn.
    pub(crate) static MEANWHILE: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn stepped_back_for_test() -> u64 {
    STEPPED_BACK.get()
}

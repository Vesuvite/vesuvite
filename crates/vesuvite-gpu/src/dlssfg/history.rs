//! Whether the frame the generator saw last is the one shown before this: only then may a picture go between the two.

use super::*;

/// A frame went past that the generator did not see, or the swapchain changed under a pair.
static BROKEN: AtomicBool = AtomicBool::new(false);
/// Since the last turn began, a frame of the title was handed over.
static SHOWN: AtomicBool = AtomicBool::new(true);
/// Frames of the title the driver had refused, behind the caller's back, when the last turn began.
static REFUSED: AtomicU64 = AtomicU64::new(0);

pub(super) fn breaks() {
    BROKEN.store(true, Relaxed);
}

/// The title's own picture went to the swapchain.
pub(crate) fn real_shown() {
    SHOWN.store(true, Relaxed);
}

/// Asked once as a turn begins: whether the frame before was shown and nothing came between. `refused`: the driver's count of the title's frames.
pub(super) fn goes_on(refused: u64) -> bool {
    let (broken, shown, before) = (BROKEN.swap(false, Relaxed), SHOWN.swap(false, Relaxed), REFUSED.swap(refused, Relaxed));
    !broken && shown && before == refused
}

//! Whether a further swapchain may be made: at most one old one of a window whose pictures are not proven done stands beside the live one, whatever the reason.

use super::*;

impl SwapchainState {
    /// `done`: whether nothing of a swapchain is with the card or the window any more. The live one counts if it would stay: one that showed nothing goes at once, and must be let go, as an older one may wait for the first picture of its successor.
    pub(super) fn has_place(&self, sc: SwapchainHandle, done: impl Fn(&SwapchainEntry) -> bool) -> bool {
        let Some(live) = self.table.get(sc.index(), sc.generation()) else { return true };
        let stays = live.vk_swapchain.is_some() && (live.chains.iter().any(|c| c.held.is_some()) || !done(live));
        let window = |e: &SwapchainEntry| e.surface.as_ref().map(|s| s.generation);
        // A handle without a swapchain does not know its window any more.
        let same = |e: &SwapchainEntry| live.vk_swapchain.is_none() || window(e) == window(live);
        let old = self.retired.iter().filter(|r| r.entry.vk_swapchain.is_some() && same(&r.entry) && !done(&r.entry)).count();
        old + usize::from(stays) <= 1
    }

    /// Keeps what is wanted until there is a place, the last word wins; said once.
    pub(super) fn ask_later(&mut self, sc: SwapchainHandle, size: SwapchainSize) {
        let old: Vec<_> = self.retired.iter().map(|r| (r.entry.vk_swapchain, r.since.elapsed())).collect();
        let Ok(entry) = self.entry_mut(sc) else { return };
        if entry.asked.replace(size).is_none() {
            tracing::info!(?size, ?old, "swapchain: an old one still waits for the driver; the new one is made when that is gone, until then the size and number of pictures stay");
        }
    }

    pub(super) fn lives(&self, plan: &PresentPlan) -> bool {
        self.table.get(plan.swapchain.index(), plan.swapchain.generation()).is_some_and(|e| e.vk_swapchain == Some(plan.vk_swapchain))
    }
}

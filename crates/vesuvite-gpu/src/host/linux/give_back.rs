//! What a present acquired and cannot show goes back to the swapchain, by the tokens it holds and how they were acquired, whatever frame generation is by then.

use vesuvite_gpu_abi::{PresentStatus, Shows};

use super::pair::Backs;
use super::*;

/// What became of one acquired picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AbortOutcome {
    TransitionedAndPresented,
    RecreatedSwapchain,
    /// The backend turned it for its present, undefined.
    PresentedUnwritten,
    /// Neither: the swapchain refused it, which was said.
    Dropped,
}

/// What came of rebuilding the swapchain under a held picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Recreated {
    Yes,
    Failed,
    /// More pictures were wished for since this one was acquired: it must be presented first.
    PresentFirst,
}

/// `recreate`: only where a swapchain may be rebuilt under a held picture; where that failed, a picture without our transition is not shown.
fn abort_acquired_with(
    transition_and_submit: impl FnOnce() -> bool,
    recreate: Option<impl FnOnce() -> Recreated>,
    present: impl FnOnce() -> bool,
) -> AbortOutcome {
    let turned = transition_and_submit();
    if !turned && let Some(recreate) = recreate {
        match recreate() {
            Recreated::Yes => return AbortOutcome::RecreatedSwapchain,
            Recreated::Failed => return AbortOutcome::Dropped,
            Recreated::PresentFirst => {}
        }
    }
    match (present(), turned) {
        (true, true) => AbortOutcome::TransitionedAndPresented,
        (true, false) => AbortOutcome::PresentedUnwritten,
        (false, _) => AbortOutcome::Dropped,
    }
}

impl Host {
    /// Each picture by its present, in the order they were acquired; an out-of-date swapchain is rebuilt once, when none is held. `left`: the layout they are in, and whether what they show may go.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn give_back(&self, sc: SwapchainHandle, backs: &Backs, left: (u32, bool), extent: [u32; 2], format: DxgiFormat, frame: u64, why: &str) {
        tracing::warn!(frame, why, "host: present aborted; transitioning to DISPLAYED or recreating swapchain");
        let handing_over = backs.on.then(|| crate::dlssfg::handing_over(frame));
        let mut out_of_date = false;
        for back in backs.all() {
            let outcome = abort_acquired_with(
                || self.transition_acquired_to_displayed(sc, back.token, back.image, left.0, left.1, frame),
                // Acquired for a wish of more pictures, the swapchain is not rebuilt before all of them were presented.
                (!backs.on).then_some(|| self.recreate_swapchain_after_abort(sc, extent, format, frame)),
                || {
                    let status = self.hand_over(sc, back, frame, Shows::Uncounted);
                    out_of_date |= status == Some(PresentStatus::OutOfDate);
                    if status.is_some_and(|status| status != PresentStatus::OutOfDate) {
                        NOT_SHOWN.store(0, Ordering::Relaxed);
                    }
                    status.is_some()
                },
            );
            if matches!(outcome, AbortOutcome::PresentedUnwritten | AbortOutcome::Dropped) {
                tracing::warn!(frame, ?outcome, "host: an acquired picture went back without our transition");
            }
        }
        drop(handing_over);
        if out_of_date {
            self.rebuild_out_of_date(sc, extent, format, frame);
        }
        if backs.generated.is_some() {
            crate::dlssfg::not_shown();
        }
    }

    // `resize_swapchain` retires unconsumed acquire semaphores onto the old entry and allocates fresh ones on the new entry.
    fn recreate_swapchain_after_abort(&self, sc: SwapchainHandle, [width, height]: [u32; 2], format: DxgiFormat, frame: u64) -> Recreated {
        let hdr = crate::hdr::hdr_enabled() && self.caps.supports_hdr10;
        match self.backend.resize_swapchain(sc, width, height, format, hdr) {
            Ok(()) => Recreated::Yes,
            Err(e) => {
                self.present_failed("resize_swapchain", &e, frame);
                if crate::dlssfg::generated_each() == 0 { Recreated::Failed } else { Recreated::PresentFirst }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What was done, and what came of it, where each step succeeds as told.
    fn aborts(transition: bool, recreate: Option<Recreated>, present: bool) -> (Vec<&'static str>, AbortOutcome) {
        let did = std::cell::RefCell::new(Vec::new());
        let step = |name: &'static str, works: bool| {
            did.borrow_mut().push(name);
            works
        };
        let outcome = abort_acquired_with(|| step("transition", transition), recreate.map(|came| move || { step("recreate", true); came }), || step("present", present));
        (did.into_inner(), outcome)
    }

    #[test]
    fn a_picture_goes_back_by_the_way_it_was_acquired_for_and_the_outcome_says_how() {
        assert_eq!(aborts(true, Some(Recreated::Yes), true), (vec!["transition", "present"], AbortOutcome::TransitionedAndPresented));
        assert_eq!(aborts(false, Some(Recreated::Yes), true), (vec!["transition", "recreate"], AbortOutcome::RecreatedSwapchain));
        assert_eq!(aborts(false, Some(Recreated::Failed), true), (vec!["transition", "recreate"], AbortOutcome::Dropped));
        assert_eq!(aborts(false, Some(Recreated::PresentFirst), true), (vec!["transition", "recreate", "present"], AbortOutcome::PresentedUnwritten));
        assert_eq!(aborts(false, None, true), (vec!["transition", "present"], AbortOutcome::PresentedUnwritten));
        for (transition, recreate) in [(true, None), (false, None), (false, Some(Recreated::PresentFirst))] {
            assert_eq!(aborts(transition, recreate, false).1, AbortOutcome::Dropped, "a refused present is no present");
        }
    }
}

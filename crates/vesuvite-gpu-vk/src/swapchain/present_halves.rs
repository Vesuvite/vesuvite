//! A present in two halves for the pictures of frame generation, and what the present thread asks beside a picture it holds.

use std::sync::atomic::AtomicU64;

use vesuvite_core::should_warn_pow2;

use super::acquire::{AcquireOutcome, acquire_until};
use super::paced::CardSays;
use super::wish::Admission;
use super::*;

static CARD_UNKNOWN: AtomicU64 = AtomicU64::new(0);

impl Core {
    pub(super) fn card_done(&self) -> Option<FenceHandle> {
        *self.card_done.get_or_init(|| {
            let made = self.device.create_fence(0);
            made.inspect_err(|error| tracing::error!(%error, "swapchain: no timeline to tell when the card is through; the title's pictures are not spaced behind the generated ones")).ok()
        })
    }

    pub(super) fn prepare(&self, plan: &PresentPlan, mark: Option<u64>) -> bool {
        let mark = mark.and_then(|mark| Some((self.card_done()?, mark)));
        self.with_parked(|parked| parked.send(self, plan, mark))
    }

    pub(super) fn hand_over(&self, plan: PresentPlan) -> bool {
        let presented = self.hand_over_now(&plan);
        self.settle(&plan, &presented);
        matches!(presented, Presented::Shown(PresentStatus::Ok | PresentStatus::Suboptimal))
    }

    pub(super) fn wait_card(&self, mark: u64, at_most: Duration) -> CardSays {
        let Some(done) = self.card_done() else { return CardSays::Never };
        match self.device.fence_wait_cpu(done, mark, at_most.as_nanos() as u64) {
            Ok(true) => CardSays::Through,
            Ok(false) => CardSays::NotYet,
            Err(error) => {
                let nth = CARD_UNKNOWN.fetch_add(1, Ordering::Relaxed) + 1;
                if should_warn_pow2(nth) {
                    tracing::warn!(%error, nth, "swapchain: not known when the card is through; what is held is shown at once (said at powers of two)");
                }
                CardSays::Never
            }
        }
    }

    /// Never waits and never rebuilds.
    pub(super) fn acquire_now(&self, sc: SwapchainHandle) -> AtOnce {
        if self.device.diag.is_device_lost() {
            return AtOnce::Never(self.fault(sc, PresentFault::DeviceLost));
        }
        let (vk_sc, pooled) = {
            let mut state = self.lock_state();
            match state.admit_acquire(sc, self.wish.get().images) {
                Ok(Admission::Within(_)) => {}
                Ok(Admission::Rebuild) => return AtOnce::Rebuild,
                Err(error) => return AtOnce::Never(error),
            }
            match state.take_acquire_sem(sc, |f, v| self.device.read_fence(f).passed(v)) {
                Ok(taken) => taken,
                Err(error) => return AtOnce::Never(error),
            }
        };
        let sem = match pooled {
            Some(sem) => sem,
            None => match self.create_semaphores(1) {
                Ok(made) => made[0],
                Err(error) => return AtOnce::Never(error),
            },
        };
        let asked = acquire_until(Instant::now(), |none| unsafe { self.device.ext_swapchain.acquire_next_image(vk_sc, none, sem, vk::Fence::null()) });
        if let Ok(AcquireOutcome::Got(index)) = asked {
            let held = self.lock_state().hold_image(sc, index, sem);
            return match held {
                Ok(picture) => AtOnce::Got(picture),
                Err(error) => {
                    tracing::error!(%error, index, "swapchain: acquired image could not be held");
                    AtOnce::Never(error)
                }
            };
        }
        if !self.lock_state().return_acquire_sem(sc, sem) {
            self.destroy_semaphores(&[sem]);
        }
        AtOnce::without_a_picture(asked, |fault| {
            tracing::error!(?fault, "swapchain: acquire faulted; the swapchain is not rebuilt");
            self.fault(sc, fault)
        })
    }
}

/// What an acquire that does not wait found.
#[derive(Debug, PartialEq)]
pub(super) enum AtOnce {
    Got((u32, ImageId)),
    NoneReady,
    /// Out of date, or the wish changed: a rebuild comes first.
    Rebuild,
    /// The device or the surface is lost, or the driver failed: another try finds the same.
    Never(BackendError),
}

impl AtOnce {
    fn without_a_picture(asked: BackendResult<AcquireOutcome>, latch: impl FnOnce(PresentFault) -> BackendError) -> Self {
        match asked {
            Ok(AcquireOutcome::Got(_)) => unreachable!("a picture is held by now"),
            Ok(AcquireOutcome::OutOfDate) => Self::Rebuild,
            Ok(AcquireOutcome::Faulted(fault)) => Self::Never(latch(fault)),
            // `acquire_until`'s own word for TIMEOUT and NOT_READY; all of the driver's errors have a kind.
            Err(BackendError::Other(_)) => Self::NoneReady,
            Err(error) => Self::Never(error),
        }
    }
}

impl SwapchainManager {
    /// `None` for headless pictures, which go to no driver.
    pub fn pacing(&self) -> Option<(vesuvite_gpu_abi::PresentPacing, vesuvite_gpu_abi::ConfirmedSteps)> {
        let thread = self.thread.as_ref()?;
        let (mut pacing, steps) = self.core.through.tell(thread.pacing());
        let through = steps.through.filter(|_| self.core.present_wait.is_some());
        pacing.lateness.unknown = if self.core.present_wait.is_none() { Some("the driver confirms no present") } else { self.core.card_clock.missing() };
        Some((pacing, vesuvite_gpu_abi::ConfirmedSteps { through, ..steps }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_acquire_that_does_not_wait_tells_a_loss_and_out_of_date_from_none_ready() {
        let found = |said: vk::Result| {
            let mut asked = 0;
            let outcome = acquire_until(Instant::now(), |wait| {
                asked += 1;
                assert_eq!(wait, 0);
                Err(said)
            });
            assert_eq!(asked, 1, "{said:?}");
            let mut latched = None;
            let found = AtOnce::without_a_picture(outcome, |fault| {
                latched = Some(fault);
                fault.error()
            });
            (found, latched)
        };
        for none in [vk::Result::TIMEOUT, vk::Result::NOT_READY] {
            assert_eq!(found(none), (AtOnce::NoneReady, None));
        }
        assert_eq!(found(vk::Result::ERROR_OUT_OF_DATE_KHR), (AtOnce::Rebuild, None));
        for (lost, fault) in [(vk::Result::ERROR_DEVICE_LOST, PresentFault::DeviceLost), (vk::Result::ERROR_SURFACE_LOST_KHR, PresentFault::SurfaceLost)] {
            assert_eq!(found(lost), (AtOnce::Never(fault.error()), Some(fault)));
        }
        assert!(matches!(found(vk::Result::ERROR_OUT_OF_HOST_MEMORY), (AtOnce::Never(BackendError::OutOfMemory(_)), None)));
        assert!(matches!(found(vk::Result::ERROR_UNKNOWN), (AtOnce::Never(BackendError::Driver { .. }), None)));
    }
}

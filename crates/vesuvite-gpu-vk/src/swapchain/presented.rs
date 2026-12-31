//! What each answer of `vkQueuePresentKHR` leaves behind, by the specification's words on it and not by whether it is an error.
//!
//! The present's fence and semaphore always stay with their image's chain, and go with the swapchain when [`judge`](super::retire::judge) has the proof.

use super::*;

/// Not named by `ash` yet. No present of ours asks for timing; a layer below may still answer it.
const ERROR_PRESENT_TIMING_QUEUE_FULL_EXT: vk::Result = vk::Result::from_raw(-1000208000);

/// What became of a plan handed to the present worker.
#[derive(Clone, PartialEq, Debug)]
pub(crate) enum Presented {
    Shown(PresentStatus),
    /// Not shown, but enqueued: the image is the window's again, and the fence and the semaphore's wait complete as after a good present.
    Refused(vk::Result),
    /// No present was enqueued. The image is still acquired: it is held again and returned to WSI by the rebuild its OutOfDate status asks for. `submitted`: its batch is with the card.
    Stranded { submitted: bool, error: BackendError },
    /// The specification does not say whether a present of this answer was enqueued. The image is held as for `Stranded`.
    Unclear(vk::Result),
    /// A lost surface leaves the present enqueued too.
    Faulted(PresentFault),
}

impl Presented {
    pub(super) fn of_present(result: Result<bool, vk::Result>) -> Self {
        match result {
            Ok(false) => Self::Shown(PresentStatus::Ok),
            Ok(true) => Self::Shown(PresentStatus::Suboptimal),
            Err(
                e @ (vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT | ERROR_PRESENT_TIMING_QUEUE_FULL_EXT),
            ) => Self::Refused(e),
            Err(e @ (vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)) => {
                Self::Stranded { submitted: true, error: helpers::vk_err("vkQueuePresentKHR", e) }
            }
            Err(e) => PresentFault::of(e).map_or(Self::Unclear(e), Self::Faulted),
        }
    }

    pub(super) fn of_unsubmitted(error: BackendError) -> Self {
        match error {
            BackendError::DeviceLost(_) => Self::Faulted(PresentFault::DeviceLost),
            error => Self::Stranded { submitted: false, error },
        }
    }
}

impl SwapchainEntry {
    fn answered(&mut self, plan: &PresentPlan, presented: &Presented) {
        match *presented {
            Presented::Shown(status) => {
                self.presents += 1;
                if status != PresentStatus::Ok {
                    self.status = status;
                }
            }
            Presented::Refused(_) => self.status = PresentStatus::OutOfDate,
            Presented::Faulted(fault) => {
                self.fault.get_or_insert(fault);
            }
            Presented::Stranded { .. } | Presented::Unclear(_) => {
                let submitted = !matches!(presented, Presented::Stranded { submitted: false, .. });
                self.status = PresentStatus::OutOfDate;
                let freed = AcquireWait::After(plan.timeline, plan.signal_value);
                let pooled = self.acquire_pool.iter().position(|a| a.wait == freed);
                let Some(chain) = self.chains.get_mut(plan.image_index as usize) else { return };
                let acquire_sem = pooled.map_or(vk::Semaphore::null(), |i| self.acquire_pool.swap_remove(i).sem);
                if submitted {
                    chain.sent = if matches!(presented, Presented::Unclear(_)) { Sent::Unclear } else { Sent::Never };
                } else {
                    chain.written = plan.wait_value;
                }
                chain.held = Some(HeldImage {
                    token: 0,
                    owned: false,
                    acquire_sem,
                    acquire_waited: submitted || plan.acquire_wait.is_none(),
                    writers: Vec::new(),
                    presentable: false,
                });
            }
        }
    }
}

impl SwapchainState {
    /// Records what the worker did with `plan`, on its own swapchain, which may be retired by now.
    pub(super) fn note_presented(&mut self, plan: &PresentPlan, presented: &Presented) {
        if self.lives(plan)
            && let Ok(entry) = self.entry_mut(plan.swapchain)
        {
            return entry.answered(plan, presented);
        }
        let Some(old) = self.retired.iter_mut().find(|r| r.entry.vk_swapchain == Some(plan.vk_swapchain)) else {
            tracing::error!(?presented, image = plan.image_index, "swapchain: the answer to a present came after its swapchain was gone; it is not recorded");
            return;
        };
        old.entry.answered(plan, presented);
        // An acquire that nobody waited for is drained at the next reclaim.
        old.entry.put_down_held(|_, _, _| false);
    }
}

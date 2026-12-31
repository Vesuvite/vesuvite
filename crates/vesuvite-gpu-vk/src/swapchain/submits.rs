//! Every `vkQueueSubmit2` the swapchain makes. The raw `VkQueue` is private to `device`, so a batch only goes out on a reserved ticket.

use super::*;

/// One present batch: it waits the image's writers and its unconsumed acquire, and signals the image's timeline and present semaphore.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct PresentSubmit {
    /// The transition, where there is one, and what writes when the card is through, where that is asked.
    lists: [Option<vk::CommandBuffer>; 2],
    given: [vk::CommandBuffer; 2],
    wait: Option<(FenceHandle, u64)>,
    acquire: Option<(vk::Semaphore, vk::PipelineStageFlags2)>,
    pub(super) signal: (FenceHandle, u64),
    /// `signal`, and what says that the card is through, twice the same where nobody asks.
    signals: [(FenceHandle, u64); 2],
    present_sem: vk::Semaphore,
}

impl PresentSubmit {
    pub(super) fn of(plan: &PresentPlan) -> Self {
        Self {
            lists: [plan.transition, None],
            given: [plan.transition.unwrap_or_default(); 2],
            wait: (plan.wait_value > 0).then_some((plan.timeline, plan.wait_value)),
            acquire: plan.acquire_wait.map(|sem| (sem, vk::PipelineStageFlags2::ALL_COMMANDS)),
            signal: (plan.timeline, plan.signal_value),
            signals: [(plan.timeline, plan.signal_value); 2],
            present_sem: plan.present_sem,
        }
    }

    pub(super) fn telling(mut self, mark: Option<(FenceHandle, u64)>) -> Self {
        self.signals[1] = mark.unwrap_or(self.signal);
        self
    }

    pub(super) fn stamped(mut self, stamp: Option<vk::CommandBuffer>) -> Self {
        self.lists[1] = stamp;
        self.given[1] = stamp.unwrap_or_default();
        self
    }

    pub(super) fn batch(&self) -> Submit2<'_> {
        Submit2 {
            cmd_bufs: match self.lists {
                [Some(_), Some(_)] => &self.given,
                [Some(_), None] => &self.given[..1],
                [None, Some(_)] => &self.given[1..],
                [None, None] => &[],
            },
            waits: self.wait.as_slice(),
            signals: if self.signals[1] == self.signal { &self.signals[..1] } else { &self.signals },
            bin_waits: self.acquire.as_slice(),
            bin_signals: std::slice::from_ref(&self.present_sem),
        }
    }
}

/// The second half of a present, whose batch is with the card.
pub(super) fn hand_over_in_order(reset_fence: impl FnOnce() -> Result<(), vk::Result>, present: impl FnOnce() -> Result<bool, vk::Result>) -> Presented {
    if let Err(e) = reset_fence() {
        return match PresentFault::of(e) {
            Some(fault) => Presented::Faulted(fault),
            None => Presented::Stranded { submitted: true, error: helpers::vk_err("vkResetFences", e) },
        };
    }
    Presented::of_present(present())
}

impl Core {
    /// Submits `batch` on the graphics queue under its own batch ticket; `signal` marks it finished.
    fn submit_tracked(&self, batch: &Submit2<'_>, signal: (FenceHandle, u64)) -> BackendResult<()> {
        let ticket = self.device.reserve_batch(QueueKind::Graphics);
        self.device.submit_batch(ticket, batch, Some(signal))
    }

    pub(super) fn submit_present(&self, plan: &PresentPlan, mark: Option<(FenceHandle, u64)>) -> BackendResult<()> {
        let submit = PresentSubmit::of(plan).telling(mark).stamped(mark.filter(|_| self.present_wait.is_some()).and_then(|(_, mark)| self.stamp(mark)));
        let sent = self.submit_tracked(&submit.batch(), submit.signal);
        if let (Err(error), Some((_, mark))) = (&sent, mark) {
            self.unstamp(mark, error);
        }
        sent
    }

    /// Submits the batch that waits an unconsumed acquire semaphore and signals `timeline` to `value`.
    pub(super) fn submit_drain(&self, sem: vk::Semaphore, timeline: FenceHandle, value: u64) -> bool {
        let signal = (timeline, value);
        let acquire = (sem, vk::PipelineStageFlags2::ALL_COMMANDS);
        let batch = Submit2 {
            signals: std::slice::from_ref(&signal),
            bin_waits: std::slice::from_ref(&acquire),
            ..Submit2::default()
        };
        match self.submit_tracked(&batch, signal) {
            Ok(()) => true,
            Err(err) => {
                tracing::warn!(error = %err, "swapchain: draining a retired acquire semaphore failed; it is retried at the next reclaim");
                false
            }
        }
    }
}

//! Presents whose image's last fence is late: after a time they wait beside the present thread's jobs and not inside one.

use std::collections::VecDeque;

use super::rebuild::{Maker, renew};
use super::*;

/// One question to the driver.
pub(super) const TRY: Duration = Duration::from_millis(100);
/// Tries inside the job. They are counted and no clock is asked: while the PC stands still nothing is tried, and that is not the driver's delay.
pub(super) const MOST_TRIES: u32 = 30;
/// Tries after which it is said that a present waits.
const SLOW_TRIES: u32 = 10;
/// How long a parked present is looked at before a new swapchain is made for the window.
const PATIENCE: Duration = Duration::from_secs(5);
/// How long the title's own thread rests where there is no picture for it: nothing else may pace it then.
pub(super) const REST: Duration = Duration::from_millis(16);

/// What a present asks of the card, the window and the books.
pub(super) trait Way {
    fn lost(&self) -> bool;
    /// Waits for the fence of the image's last present.
    fn last_fence(&self, plan: &PresentPlan, at_most: Duration) -> Result<(), vk::Result>;
    fn submit(&self, plan: &PresentPlan, mark: Option<(FenceHandle, u64)>) -> BackendResult<()>;
    fn hand_over_now(&self, plan: &PresentPlan) -> Presented;
    fn settle(&self, plan: &PresentPlan, presented: &Presented);
    /// Whether its swapchain is still the live one.
    fn lives(&self, plan: &PresentPlan) -> bool;
}

/// Submitted never: its image, its acquire and its value of the timeline go back to its swapchain.
pub(super) fn given_up() -> Presented {
    Presented::of_unsubmitted(BackendError::Other("the fence of the image's last present is late, and its swapchain is not shown any more".into()))
}

/// In the order they were presented, each with its mark that keeps the swapchain. No picture can be acquired meanwhile, so there are never more than the swapchain has.
pub(super) struct Parked {
    line: VecDeque<PresentPlan>,
    /// Since when the first one waits, and after how long that is said next.
    first: Option<(Instant, Duration)>,
    /// For how long the first one was looked at in vain, and when last. A time in which the PC stood still counts as one try.
    looked: (Duration, Option<Instant>),
    patience: Duration,
}

impl Default for Parked {
    fn default() -> Self {
        Self::patient(PATIENCE)
    }
}

impl Parked {
    pub(super) fn patient(patience: Duration) -> Self {
        Self { line: VecDeque::new(), first: None, looked: (Duration::ZERO, None), patience }
    }

    fn look(&mut self, now: Instant) {
        let gap = self.looked.1.replace(now).map_or(Duration::ZERO, |last| now.saturating_duration_since(last));
        self.looked.0 += gap.min(TRY);
    }

    /// The swapchain whose first parked present was looked at for long enough.
    fn overdue(&self) -> Option<SwapchainHandle> {
        self.line.front().filter(|_| self.looked.0 >= self.patience).map(|plan| plan.swapchain)
    }

    pub(super) fn holds(&self) -> bool {
        !self.line.is_empty()
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.line.len()
    }

    /// Whether the batch of `plan` is with the card, and the picture is to be handed over next. If not, it is parked or settled.
    pub(super) fn send(&mut self, way: &impl Way, plan: &PresentPlan, mark: Option<(FenceHandle, u64)>) -> bool {
        let started = Instant::now();
        let late = if way.lost() {
            Err(Presented::Faulted(PresentFault::DeviceLost))
        } else if self.holds() {
            Ok(true)
        } else {
            Self::late(way, plan)
        };
        match late {
            Ok(true) if way.lives(plan) => {
                if !self.holds() {
                    self.first = Some((started, Duration::ZERO));
                }
                self.line.push_back(plan.clone());
                self.tell();
                false
            }
            Ok(true) => {
                way.settle(plan, &given_up());
                false
            }
            Ok(false) => Self::submit(way, plan, mark),
            Err(presented) => {
                way.settle(plan, &presented);
                false
            }
        }
    }

    fn late(way: &impl Way, plan: &PresentPlan) -> Result<bool, Presented> {
        for tried in 1..=MOST_TRIES {
            match Self::ask(way, plan, TRY) {
                Ok(true) if tried == SLOW_TRIES => {
                    tracing::warn!(image = plan.image_index, swapchain = ?plan.vk_swapchain, tried, "swapchain: the image's last present fence is still pending; the present waits for it");
                }
                Ok(true) => {}
                said => return said,
            }
        }
        Ok(true)
    }

    /// Whether the fence is still pending.
    fn ask(way: &impl Way, plan: &PresentPlan, at_most: Duration) -> Result<bool, Presented> {
        match way.last_fence(plan, at_most) {
            Ok(()) => Ok(false),
            Err(vk::Result::TIMEOUT) if way.lost() => Err(Presented::Faulted(PresentFault::DeviceLost)),
            Err(vk::Result::TIMEOUT) => Ok(true),
            Err(e) => Err(Presented::of_unsubmitted(helpers::vk_err("vkWaitForFences", e))),
        }
    }

    fn submit(way: &impl Way, plan: &PresentPlan, mark: Option<(FenceHandle, u64)>) -> bool {
        let sent = way.submit(plan, mark);
        sent.map_err(|e| way.settle(plan, &Presented::of_unsubmitted(e))).is_ok()
    }

    /// Sends all from the first on whose fence is there, without waiting; true while one is left.
    pub(super) fn go_on(&mut self, way: &impl Way) -> bool {
        while let Some(plan) = self.line.front() {
            let ready = match Self::ask(way, plan, Duration::ZERO) {
                Ok(true) => {
                    self.look(Instant::now());
                    self.tell();
                    return true;
                }
                Ok(false) => Ok(()),
                Err(presented) => Err(presented),
            };
            let plan = self.line.pop_front().expect("the first");
            self.looked = (Duration::ZERO, None);
            if let Some((since, _)) = self.first.replace((Instant::now(), TRY * MOST_TRIES)) {
                tracing::warn!(image = plan.image_index, swapchain = ?plan.vk_swapchain, waited = ?since.elapsed(), behind = self.line.len(), "swapchain: a parked present goes on");
            }
            match ready {
                Ok(()) if Self::submit(way, &plan, None) => way.settle(&plan, &way.hand_over_now(&plan)),
                Ok(()) => {}
                Err(presented) => way.settle(&plan, &presented),
            }
        }
        self.first = None;
        false
    }

    /// Takes out those of `swapchain`, which is not shown any more.
    pub(super) fn take(&mut self, swapchain: vk::SwapchainKHR) -> Vec<PresentPlan> {
        let (gone, stay): (Vec<_>, Vec<_>) = self.line.drain(..).partition(|plan| plan.vk_swapchain == swapchain);
        self.line = stay.into();
        if self.line.is_empty() {
            (self.first, self.looked) = (None, (Duration::ZERO, None));
        }
        gone
    }

    /// At once, and then whenever the time it waits has doubled.
    fn tell(&mut self) {
        let (Some((since, next)), Some(plan)) = (&mut self.first, self.line.front()) else { return };
        let waited = since.elapsed();
        if waited < *next {
            return;
        }
        *next = waited.max(TRY * MOST_TRIES) * 2;
        tracing::error!(image = plan.image_index, swapchain = ?plan.vk_swapchain, ?waited, behind = self.line.len() - 1, "swapchain: a present is parked, the driver does not signal the fence of its image's last one; the picture stands still until it does, or until a new swapchain is made, 5 s after this began and as soon as no older one waits for its fence too (said whenever the time doubles)");
    }
}

/// The way out of a picture that stands still: no acquire asks the driver meanwhile, so nobody would hear of a window that changed. A new swapchain is made for it, once, by the same admission as every other; the late one takes the one place for an old one. Not while the title holds a picture, which is of the late one.
pub(super) fn make_way<M: Maker>(parked: &Mutex<Parked>, state: &Mutex<SwapchainState>, wish: &Wish, maker: &mut M) {
    let parked = || parked.lock().unwrap_or_else(|e| e.into_inner());
    let Some(sc) = parked().overdue() else { return };
    let owned = state.lock().unwrap_or_else(|e| e.into_inner()).entry_mut(sc).map_or(1, |e| e.owned());
    if owned > 0 || !maker.has_place(sc) {
        return;
    }
    // Where that fails it is tried again only after as long.
    parked().looked = (Duration::ZERO, None);
    tracing::warn!("swapchain: a parked present did not go on; a new swapchain is made for the window");
    if let Err(error) = renew(state, wish, maker, sc) {
        tracing::error!(%error, "swapchain: no new swapchain could be made beside a parked present");
    }
}

impl Core {
    pub(super) fn parked(&self) -> std::sync::MutexGuard<'_, Parked> {
        self.parked.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Tells the title's thread too, which must not wait for the lock.
    pub(super) fn with_parked<T>(&self, act: impl FnOnce(&mut Parked) -> T) -> T {
        let mut parked = self.parked();
        let done = act(&mut parked);
        self.stands_still.store(parked.holds(), Ordering::Release);
        done
    }

    /// Whether an acquire fails at once until the driver moves.
    pub(super) fn has_none_now(&self, sc: SwapchainHandle) -> bool {
        self.stands_still.load(Ordering::Acquire) || self.lock_state().entry_mut(sc).is_ok_and(|e| e.asked.is_some())
    }

    pub(super) fn none_now() -> BackendError {
        BackendError::Other("swapchain: no picture now, a present waits for the driver".into())
    }
}

impl Way for Core {
    fn lost(&self) -> bool {
        self.device.diag.is_device_lost()
    }

    /// The image's last present must release its semaphore before it is signalled again, so a present never goes out without its fence.
    fn last_fence(&self, plan: &PresentPlan, at_most: Duration) -> Result<(), vk::Result> {
        if plan.present_fence == vk::Fence::null() {
            return Ok(());
        }
        unsafe { self.device.raw.wait_for_fences(&[plan.present_fence], true, at_most.as_nanos() as u64) }
    }

    fn submit(&self, plan: &PresentPlan, mark: Option<(FenceHandle, u64)>) -> BackendResult<()> {
        self.submit_present(plan, mark)
    }

    fn hand_over_now(&self, plan: &PresentPlan) -> Presented {
        Core::hand_over_now(self, plan)
    }

    fn settle(&self, plan: &PresentPlan, presented: &Presented) {
        Core::settle(self, plan, presented);
    }

    fn lives(&self, plan: &PresentPlan) -> bool {
        self.lock_state().lives(plan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pc_that_stood_still_was_not_a_driver_that_was_late() {
        let start = Instant::now();
        let mut parked = Parked::default();
        parked.look(start);
        parked.look(start + Duration::from_secs(60));
        assert_eq!(parked.looked.0, TRY, "one try");
        (1..=600).for_each(|i| parked.look(start + Duration::from_secs(60) + Duration::from_millis(8) * i));
        assert!(parked.looked.0 < PATIENCE, "{:?}", parked.looked.0);
        (601..=700).for_each(|i| parked.look(start + Duration::from_secs(60) + Duration::from_millis(8) * i));
        assert!(parked.looked.0 >= PATIENCE);
    }
}

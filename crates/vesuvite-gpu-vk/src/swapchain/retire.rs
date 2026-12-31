//! When a retired swapchain may be destroyed, and what waits for it.

use super::*;

pub(super) fn pool_settled(
    pool: &[AcquireSem],
    reached: impl Fn(FenceHandle, u64) -> bool,
    device_lost: bool,
) -> bool {
    pool.iter().all(|a| a.wait.settled(&reached, device_lost))
}

/// Whether the card and the window hold nothing of `entry` any more. An error of a query is never "through"; a lost device always is, or its waits had no end.
pub(super) fn card_through(
    entry: &SwapchainEntry,
    timeline: impl Fn(FenceHandle) -> FenceRead,
    present_fence: impl Fn(vk::Fence) -> Result<bool, vk::Result>,
    device_lost: bool,
) -> bool {
    let over = |fence, value| timeline(fence).over(value, device_lost);
    let signalled = |fence| fence != vk::Fence::null() && matches!(present_fence(fence), Ok(true) | Err(vk::Result::ERROR_DEVICE_LOST));
    let shown = |c: &ImageChain| match c.sent {
        _ if device_lost => true,
        Sent::Never => true,
        Sent::Surely => c.present_fence == vk::Fence::null() || signalled(c.present_fence),
        // Not even an idle queue tells: a present does not delay what comes behind it.
        Sent::Unclear => signalled(c.present_fence),
    };
    // Asked first: the thread that hands a picture over leaves its fence pending before it lets go. Also behind a lost device, as that thread may be in the driver with it.
    if entry.awaits_hand_over() {
        return false;
    }
    std::sync::atomic::fence(Ordering::Acquire);
    entry.chains.iter().all(|c| over(c.timeline, c.written) && shown(c)) && pool_settled(&entry.acquire_pool, over, device_lost)
}

/// The one proof by which a retired swapchain goes, with every fence and semaphore of its presents.
pub(super) fn judge(
    retired: &Retired,
    successor: Option<&SwapchainEntry>,
    timeline: impl Fn(FenceHandle) -> FenceRead,
    present_fence: impl Fn(vk::Fence) -> Result<bool, vk::Result>,
    has_maint1: bool,
    device_lost: bool,
) -> Blocker {
    Blocker::of(card_through(&retired.entry, timeline, present_fence, device_lost), presentation_released(retired, successor, has_maint1))
}

/// How long an unclear present may go without a proof before it is said.
pub(super) const UNPROVEN_TOLD: Duration = Duration::from_secs(2);

impl Retired {
    /// Says once that it is kept for an unclear present. Nobody waits for it: it is asked about again and again.
    pub(super) fn tell_unproven(&mut self) {
        let waited = self.since.elapsed();
        if self.told || waited < UNPROVEN_TOLD {
            return;
        }
        let unclear: Vec<usize> = self.entry.chains.iter().enumerate().filter(|(_, c)| c.sent == Sent::Unclear).map(|(i, _)| i).collect();
        if unclear.is_empty() {
            return;
        }
        self.told = true;
        tracing::error!(swapchain = ?self.entry.vk_swapchain, images = ?unclear, ?waited, "swapchain: whether these presents are over is still not proven; the old swapchain and its pictures are kept until their fences signal (said once)");
    }
}

impl SwapchainEntry {
    /// Takes every held image from its chain as the swapchain retires; `drain` submits a wait on an acquire nobody waited for yet.
    pub(super) fn put_down_held(&mut self, mut drain: impl FnMut(vk::Semaphore, FenceHandle, u64) -> bool) {
        for chain in &mut self.chains {
            let Some(held) = chain.held.take() else {
                continue;
            };
            if held.acquire_sem == vk::Semaphore::null() {
                continue;
            }
            let wait = if held.acquire_waited {
                AcquireWait::After(chain.timeline, chain.written)
            } else {
                let value = chain.written + 1;
                if drain(held.acquire_sem, chain.timeline, value) {
                    chain.written = value;
                    AcquireWait::After(chain.timeline, value)
                } else {
                    AcquireWait::Undrained(chain.timeline)
                }
            };
            self.acquire_pool.push(AcquireSem { sem: held.acquire_sem, wait });
        }
    }
}

/// Puts `entry` among the retired, with nothing of it held.
pub(super) fn retire_with(
    state: &Mutex<SwapchainState>,
    mut entry: SwapchainEntry,
    successor: Option<SwapchainHandle>,
    presented_all: bool,
    drain: impl FnMut(vk::Semaphore, FenceHandle, u64) -> bool,
) {
    entry.put_down_held(drain);
    state.lock().unwrap_or_else(|e| e.into_inner()).push_retired(entry, successor, presented_all);
}

pub(super) fn retired_presentation_done(retired: &Retired, successor: Option<&SwapchainEntry>) -> bool {
    retired.presented_all
        || successor.is_some_and(|s| s.presents >= retired.entry.chains.len() as u64)
}

pub(super) fn presentation_released(retired: &Retired, successor: Option<&SwapchainEntry>, has_maint1: bool) -> bool {
    retired.entry.vk_swapchain.is_none()
        || has_maint1
        || retired_presentation_done(retired, successor)
        || retired.idle == IdleWait::Done
}

pub(super) struct CleanupSurfaceGuard<'a> {
    state: &'a Mutex<SwapchainState>,
    retired_done: Option<&'a Condvar>,
    generation: Option<u64>,
}

impl Drop for CleanupSurfaceGuard<'_> {
    fn drop(&mut self) {
        if let Some(generation) = self.generation {
            self.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .finish_cleaning(generation);
            if let Some(cv) = self.retired_done {
                cv.notify_all();
            }
        }
    }
}

#[cfg(test)]
pub(super) fn reclaim_with(
    state: &Mutex<SwapchainState>,
    judge: impl FnMut(&Retired, Option<&SwapchainEntry>) -> Blocker,
    submit_drain: impl FnMut(&PendingDrain) -> bool,
    mut wait_present_queue: impl FnMut() -> Result<(), vk::Result>,
    cleanup: impl FnMut(SwapchainEntry),
) -> bool {
    reclaim_with_notify(state, None, None, true, judge, submit_drain, |_| wait_present_queue(), cleanup)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn reclaim_with_notify(
    state: &Mutex<SwapchainState>,
    retired_done: Option<&Condvar>,
    surface_filter: Option<u64>,
    allow_idle_wait: bool,
    mut judge: impl FnMut(&Retired, Option<&SwapchainEntry>) -> Blocker,
    mut submit_drain: impl FnMut(&PendingDrain) -> bool,
    mut wait_present_queue: impl FnMut(QueueKind) -> Result<(), vk::Result>,
    mut cleanup: impl FnMut(SwapchainEntry),
) -> bool {
    let drains = {
        let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
        if state.retired.is_empty() {
            return false;
        }
        state.pending_drains(surface_filter)
    };
    if !drains.is_empty() {
        let results: Vec<_> = drains.into_iter().map(|d| (d, submit_drain(&d))).collect();
        state.lock().unwrap_or_else(|e| e.into_inner()).settle_drains(results);
    }
    loop {
        let reclaimed = {
            let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
            state.take_reclaimable_for(surface_filter, allow_idle_wait, &mut judge)
        };
        for entry in reclaimed.ready {
            let generation = entry
                .vk_swapchain
                .is_some()
                .then(|| entry.surface.as_ref().map(|s| s.generation))
                .flatten();
            let _guard = CleanupSurfaceGuard { state, retired_done, generation };
            cleanup(entry);
        }
        let Some(claim) = reclaimed.idle_claim else {
            return reclaimed.pending;
        };
        // Only without present fences. A present-queue wait is the practical Khronos fallback without maintenance1: narrower than vkDeviceWaitIdle, not a proof the presentation engine released the images.
        SWAPCHAIN_RETIRE_QUEUE_WAITS.fetch_add(1, Ordering::Relaxed);
        let waited = wait_present_queue(claim.queue);
        let released = state.lock().unwrap_or_else(|e| e.into_inner()).settle_idle(waited, claim);
        if !released {
            SWAPCHAIN_IDLE_WAIT_FAILED.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(?waited, queue = ?claim.queue, "swapchain: the present-queue wait failed; the retired swapchain is retried at the next reclaim");
            return true;
        }
    }
}

/// Retires every live swapchain, then reclaims, idling the device between rounds; true only once no swapchain is live, retired or mid-cleanup.
pub(super) fn quiesce_with(
    state: &Mutex<SwapchainState>,
    mut retire: impl FnMut(SwapchainEntry),
    mut reclaim: impl FnMut() -> bool,
    mut wait_idle: impl FnMut(),
) -> bool {
    let live = {
        let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
        st.shutting_down = true;
        st.table.drain()
    };
    live.into_iter().for_each(&mut retire);
    let mut settled = || {
        reclaim();
        state.lock().unwrap_or_else(|e| e.into_inner()).wsi_settled()
    };
    for _ in 0..QUIESCE_ROUNDS {
        if settled() {
            return true;
        }
        wait_idle();
    }
    settled()
}

/// Holds `lock` from the table drain through the last reclaim, so no second caller sees both tables empty while retirement is mid-flight.
pub(super) fn quiesce_serialized(
    lock: &Mutex<()>,
    state: &Mutex<SwapchainState>,
    retire: impl FnMut(SwapchainEntry),
    reclaim: impl FnMut() -> bool,
    wait_idle: impl FnMut(),
) -> bool {
    let _serial = lock.lock().unwrap_or_else(|e| e.into_inner());
    quiesce_with(state, retire, reclaim, wait_idle)
}

/// Waits on the state-owned completion signal until no retired or mid-cleanup orphan remains on `generation`'s surface; fails when `budget` runs out.
pub(super) fn wait_surface_retirement(
    state: &Mutex<SwapchainState>,
    retired_done: &Condvar,
    generation: u64,
    budget: Duration,
    mut wake: impl FnMut(),
    device_lost: impl Fn() -> bool,
) -> BackendResult<()> {
    let deadline = Instant::now() + budget;
    let guard = state.lock().unwrap_or_else(|e| e.into_inner());
    if guard.shutting_down {
        return Err(BackendError::Other("swapchain manager is shutting down".into()));
    }
    if !guard.surface_busy(generation) || device_lost() {
        return Ok(());
    }
    if Instant::now() >= deadline {
        return Err(BackendError::Other(format!(
            "swapchain: the previous swapchain on this window is still retiring after {budget:?}"
        )));
    }
    drop(guard);
    wake();
    let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if guard.shutting_down {
            return Err(BackendError::Other("swapchain manager is shutting down".into()));
        }
        if !guard.surface_busy(generation) || device_lost() {
            return Ok(());
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(BackendError::Other(format!(
                "swapchain: the previous swapchain on this window is still retiring after {budget:?}"
            )));
        }
        let slice = remaining.min(SURFACE_RETIRE_WAIT_SLICE);
        let (next, _) = retired_done
            .wait_timeout_while(guard, slice, |st| {
                !st.shutting_down && st.surface_busy(generation) && !device_lost()
            })
            .unwrap_or_else(|e| e.into_inner());
        guard = next;
    }
}

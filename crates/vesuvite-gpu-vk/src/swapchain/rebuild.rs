//! Replacing a live swapchain. Vulkan retires `oldSwapchain` with the attempt, even where that fails, so a failure behind it needs another new swapchain.

use super::present_thread::ACQUIRE_BUDGET;
use super::wish::{Admission, tokens_tell};
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Want {
    pub(super) size: SwapchainSize,
    pub(super) wish: u32,
}

/// The steps of making a swapchain, each of which can fail; `finish` takes `created` away itself when it fails.
pub(super) trait Maker {
    type Plan;
    /// While one is held the device is not destroyed.
    type Alive;
    fn alive(&self) -> Option<Self::Alive>;
    /// Whether a further swapchain may stand beside what is not done yet.
    fn has_place(&mut self, sc: SwapchainHandle) -> bool;
    fn plan(&mut self, want: Want, old: Option<&Predecessor>) -> BackendResult<Self::Plan>;
    fn create(&mut self, plan: &Self::Plan, old: Option<vk::SwapchainKHR>) -> BackendResult<vk::SwapchainKHR>;
    fn images(&mut self, created: vk::SwapchainKHR) -> BackendResult<Vec<vk::Image>>;
    fn abandon(&mut self, created: vk::SwapchainKHR);
    fn finish(&mut self, plan: Self::Plan, created: vk::SwapchainKHR, images: Vec<vk::Image>) -> BackendResult<SwapchainEntry>;
    fn presented_all(&mut self, old: vk::SwapchainKHR, last_present_id: u64) -> bool;
    fn retire(&mut self, old: SwapchainEntry, successor: Option<SwapchainHandle>, presented_all: bool);
    fn discard(&mut self, unused: SwapchainEntry);
}

#[derive(Debug)]
pub(super) struct Failed {
    pub(super) error: BackendError,
    pub(super) old_retired: bool,
}

/// A rebuild that did not give what was wanted.
#[derive(Debug)]
pub(super) struct NotAsWanted {
    pub(super) error: BackendError,
    /// The handle still has a working swapchain, of the size and number from before.
    pub(super) works: bool,
    /// It was not tried: there is no place yet, and the next acquire asks again.
    pub(super) later: bool,
}

impl NotAsWanted {
    fn broken(error: BackendError) -> Self {
        Self { error, works: false, later: false }
    }
}

pub(super) fn make<M: Maker>(maker: &mut M, want: Want, old: Option<&Predecessor>) -> Result<SwapchainEntry, Failed> {
    let plan = maker.plan(want, old).map_err(|error| Failed { error, old_retired: false })?;
    let created = maker.create(&plan, old.map(|p| p.vk_swapchain));
    created
        .and_then(|created| {
            let images = maker.images(created).and_then(|images| tokens_tell(images.len()).map(|()| images));
            let images = images.inspect_err(|_| maker.abandon(created))?;
            maker.finish(plan, created, images)
        })
        .map_err(|error| Failed { error, old_retired: old.is_some() })
}

struct Before {
    old: Option<Predecessor>,
    want: Want,
    fullscreen: bool,
    last_present_id: u64,
}

impl SwapchainState {
    /// Fails while the title holds a picture that a rebuild would take from it.
    fn before_rebuild(&mut self, sc: SwapchainHandle, wish: u32) -> BackendResult<Before> {
        if self.shutting_down {
            return Err(BackendError::Other("swapchain manager is shutting down".into()));
        }
        let entry = self.entry_mut(sc)?;
        if let Some(fault) = entry.fault.filter(|&f| f != PresentFault::Unbuilt) {
            return Err(fault.error());
        }
        let owned = entry.owned();
        if owned > 0 && entry.wished(wish) {
            return Err(BackendError::InvalidArgument(format!(
                "swapchain: {owned} acquired pictures are still held; each must be presented before the swapchain is rebuilt"
            )));
        }
        Ok(Before {
            old: Predecessor::of(entry),
            want: Want { size: entry.size, wish: entry.pictures.wish },
            fullscreen: entry.fullscreen,
            last_present_id: entry.last_present_id,
        })
    }

    /// Takes the retired swapchain out of the live handle, which refuses every call until a resize makes it a new one.
    fn bury(&mut self, sc: SwapchainHandle, fault: PresentFault) -> Result<SwapchainEntry, BackendError> {
        let entry = self.entry_mut(sc)?;
        let empty = SwapchainEntry {
            surface: None,
            vk_swapchain: None,
            chains: Vec::new(),
            acquire_pool: Vec::new(),
            frame_slot: 0,
            size: entry.size,
            fullscreen: entry.fullscreen,
            status: PresentStatus::OutOfDate,
            presents: 0,
            last_present_id: 0,
            asked: None,
            is_hdr10: false,
            fault: Some(fault),
            pictures: entry.pictures,
            present_queue: entry.present_queue,
            on_its_way: Default::default(),
        };
        Ok(std::mem::replace(entry, empty))
    }
}

/// Latches why the handle has no swapchain. Counts what may still pass, and says it at the first, second, fourth .. time in a row.
fn leave_without(state: &Mutex<SwapchainState>, sc: SwapchainHandle, error: BackendError) -> NotAsWanted {
    let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(fault) = PresentFault::of_error(&error) {
        state.note_fault(sc, fault);
        tracing::error!(%error, "swapchain: no swapchain can be made any more");
        return NotAsWanted::broken(error);
    }
    state.unbuilt += 1;
    let times = state.unbuilt;
    if times.is_power_of_two() {
        tracing::error!(%error, times, "swapchain: no swapchain could be made; nothing is shown until one can, each acquire tries once (said at powers of two)");
    }
    NotAsWanted::broken(BackendError::Other(format!("swapchain: no swapchain could be made, {times} times in a row, the next acquire tries again: {error}")))
}

fn put<M: Maker>(state: &Mutex<SwapchainState>, maker: &mut M, sc: SwapchainHandle, mut new: SwapchainEntry, fullscreen: bool) -> Result<SwapchainEntry, NotAsWanted> {
    new.fullscreen = fullscreen;
    let put = {
        let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
        state.unbuilt = 0;
        state.replace_entry(sc, new)
    };
    put.map_err(|unused| {
        maker.discard(unused);
        NotAsWanted::broken(BackendError::InvalidHandle("swapchain"))
    })
}

/// The one way to replace a swapchain, for a resize and for an acquire: it holds the device from before the first question until the last thing is put away. Two attempts at most: what is wanted, and, if that cost the old swapchain, one like it.
pub(super) fn rebuild_with<M: Maker>(
    state: &Mutex<SwapchainState>,
    wish: &Wish,
    maker: &mut M,
    sc: SwapchainHandle,
    size: SwapchainSize,
) -> Result<(), NotAsWanted> {
    let Some(_alive) = maker.alive() else {
        return Err(NotAsWanted::broken(BackendError::Other("swapchain manager is shutting down".into())));
    };
    let lock = || state.lock().unwrap_or_else(|e| e.into_inner());
    let wished = wish.get();
    let want = Want { size, wish: wished.images };
    let before = lock().before_rebuild(sc, want.wish).map_err(NotAsWanted::broken)?;
    if !maker.has_place(sc) {
        lock().ask_later(sc, size);
        let error = BackendError::Other("swapchain: an old one still waits for the driver, there is no place for another yet".into());
        return Err(NotAsWanted { error, works: before.old.is_some(), later: true });
    }
    if let Ok(entry) = lock().entry_mut(sc) {
        entry.asked = None;
    }
    let presented_all = before.old.as_ref().is_some_and(|old| maker.presented_all(old.vk_swapchain, before.last_present_id));
    let Failed { error, old_retired } = match make(maker, want, before.old.as_ref()) {
        Ok(new) => {
            let old = put(state, maker, sc, new, before.fullscreen)?;
            // An empty handle's swapchain was put away when it was buried.
            if old.fault != Some(PresentFault::Unbuilt) {
                maker.retire(old, Some(sc), presented_all);
            }
            return Ok(());
        }
        Err(failed) => failed,
    };
    if want.wish != before.want.wish {
        wish.failed(wished, before.want.wish);
        tracing::error!(%error, wished = want.wish, before = before.want.wish, "swapchain: no swapchain could be made for the wished number of pictures; the wish is dropped");
    }
    let lost = PresentFault::of_error(&error);
    if !old_retired {
        let stands = lock().entry_mut(sc).is_ok_and(|e| e.fault.is_none());
        return Err(if stands && lost.is_none() { NotAsWanted { error, works: true, later: false } } else { leave_without(state, sc, error) });
    }
    let old = lock().bury(sc, lost.unwrap_or(PresentFault::Unbuilt)).map_err(NotAsWanted::broken)?;
    maker.retire(old, None, presented_all);
    if lost.is_some() {
        return Err(leave_without(state, sc, error));
    }
    tracing::warn!(%error, "swapchain: the rebuild failed and cost the old swapchain; one like the old is made");
    let again = make(maker, before.want, None).map_err(|second| leave_without(state, sc, second.error))?;
    put(state, maker, sc, again, before.fullscreen)?;
    if want == before.want {
        return Ok(());
    }
    let error = BackendError::Other(format!("swapchain: the rebuild failed ({error}); it has the size and number of pictures from before"));
    Err(NotAsWanted { error, works: true, later: false })
}

/// What a resize answers: put off is good, unless the title holds a picture that it would take for gone.
pub(super) fn resized(state: &Mutex<SwapchainState>, sc: SwapchainHandle, rebuilt: Result<(), NotAsWanted>) -> BackendResult<()> {
    match rebuilt {
        Err(put_off) if put_off.later && put_off.works && state.lock().unwrap_or_else(|e| e.into_inner()).entry_mut(sc).is_ok_and(|e| e.owned() == 0) => Ok(()),
        rebuilt => rebuilt.map_err(|e| e.error),
    }
}

/// A rebuild at the size the handle has, or was asked for; one that is only not as wanted is said and good enough to acquire from.
pub(super) fn renew<M: Maker>(state: &Mutex<SwapchainState>, wish: &Wish, maker: &mut M, sc: SwapchainHandle) -> BackendResult<()> {
    let size = state.lock().unwrap_or_else(|e| e.into_inner()).entry_mut(sc)?.wanted();
    match rebuild_with(state, wish, maker, sc, size) {
        Err(failed) if !failed.works => Err(failed.error),
        Err(failed) if !failed.later => {
            tracing::error!(error = %failed.error, ?size, "swapchain: it stays as it was, not as it was asked for");
            Ok(())
        }
        Ok(()) | Err(_) => Ok(()),
    }
}

/// Until when an acquire may wait, after the one rebuild it may need first. One with a deadline never rebuilds.
pub(super) fn admitted<M: Maker>(
    state: &Mutex<SwapchainState>,
    wish: &Wish,
    maker: &mut M,
    sc: SwapchainHandle,
    until: Option<Instant>,
) -> BackendResult<Instant> {
    let admission = state.lock().unwrap_or_else(|e| e.into_inner()).admit_acquire(sc, wish.get().images)?;
    match (admission, until) {
        (Admission::Within(budget), None) => Ok(Instant::now() + budget),
        (Admission::Within(budget), Some(until)) => {
            let now = Instant::now();
            if now >= until {
                return Err(BackendError::Other("swapchain: the time for a further picture is over".into()));
            }
            Ok(until.min(now + budget))
        }
        (Admission::Rebuild, None) => renew(state, wish, maker, sc).map(|()| Instant::now() + ACQUIRE_BUDGET),
        (Admission::Rebuild, Some(_)) => Err(BackendError::Other("swapchain: a further picture must wait for a rebuild".into())),
    }
}

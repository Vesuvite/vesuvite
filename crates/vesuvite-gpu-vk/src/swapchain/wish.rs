//! More pictures than [`SWAPCHAIN_MIN_IMAGES`], for a frame of the title that is shown as several. Without a wish nothing here changes what the swapchain does.

use super::helpers::vk_err;
use super::present_thread::ACQUIRE_BUDGET;
use super::*;

/// How long an acquire beside a held picture may wait: the frame can be shown without it, so the title does not wait long.
pub(super) const EXTRA_ACQUIRE_BUDGET: Duration = Duration::from_millis(100);

/// The wished number of pictures of every swapchain made from now on; 0 is no wish.
#[derive(Default)]
pub(super) struct Wish(Mutex<Wished>);

/// One wish; its version tells it from an equal one that came later.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) struct Wished {
    pub(super) images: u32,
    version: u64,
    /// The number no swapchain could be made for, until another is wished.
    refused: Option<u32>,
}

impl Wish {
    fn lock(&self) -> std::sync::MutexGuard<'_, Wished> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn get(&self) -> Wished {
        *self.lock()
    }

    /// True when the wish changed; an error for the number that failed last, and for more than a token can tell apart.
    pub(super) fn set(&self, images: u32) -> BackendResult<bool> {
        tokens_tell(images as usize)?;
        let mut now = self.lock();
        let wish = if images > SWAPCHAIN_MIN_IMAGES { images } else { 0 };
        if now.refused == Some(wish) {
            return Err(BackendError::Other(format!("swapchain: no swapchain could be made for {images} pictures; another wish, also none, clears this")));
        }
        now.refused = None;
        if now.images == wish {
            return Ok(false);
        }
        *now = Wished { images: wish, version: now.version + 1, refused: None };
        Ok(true)
    }

    /// Goes back to `before` unless somebody has wished anew since `tried`.
    pub(super) fn failed(&self, tried: Wished, before: u32) {
        let mut now = self.lock();
        if now.version == tried.version {
            *now = Wished { images: before, version: now.version + 1, refused: Some(tried.images) };
        }
    }
}

/// Refuses more pictures than a token has numbers for.
pub(super) fn tokens_tell(images: usize) -> BackendResult<()> {
    if images > 1 << TOKEN_INDEX_BITS {
        return Err(BackendError::InvalidArgument(format!("swapchain: {images} pictures are more than can be told apart")));
    }
    Ok(())
}

/// What to ask the driver for: `max` 0 is a surface without an upper limit.
pub(super) fn images_to_ask(wish: u32, min: u32, max: u32) -> u32 {
    let asked = SWAPCHAIN_MIN_IMAGES.max(wish).max(min);
    if max > 0 { asked.min(max) } else { asked }
}

/// What a swapchain was made for.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) struct Pictures {
    pub(super) wish: u32,
    /// The surface's own minimum, which the presentation engine may keep for itself but one.
    pub(super) surface_min: u32,
}

impl Pictures {
    /// How many the title may hold at once and still be sure of getting them.
    pub(super) fn holdable(&self, granted: u32) -> u32 {
        (granted + 1).saturating_sub(self.surface_min.max(1))
    }
}

/// One answer of the driver, for the log.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Granted {
    pub(super) pictures: Pictures,
    pub(super) surface_max: u32,
    pub(super) asked: u32,
    pub(super) granted: u32,
    pub(super) mode: Option<vk::PresentModeKHR>,
    /// Wayland leaves the size to the client, X11 names the window's.
    pub(super) client_sets_size: bool,
    pub(super) size: [u32; 2],
    /// Where its pictures are handed over.
    pub(super) queue: QueueKind,
}

/// What the next acquire of a swapchain may do.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Admission {
    Within(Duration),
    /// First a new swapchain: there is none, or the wish changed and nothing is held.
    Rebuild,
}

impl SwapchainEntry {
    /// Pictures the title has and must still present.
    pub(super) fn owned(&self) -> usize {
        self.chains.iter().filter(|c| c.held.as_ref().is_some_and(|h| h.owned)).count()
    }

    pub(super) fn wanted(&self) -> SwapchainSize {
        self.asked.unwrap_or(self.size)
    }

    pub(super) fn wished(&self, wish: u32) -> bool {
        self.pictures.wish > 0 || wish > 0
    }
}

impl SwapchainState {
    pub(super) fn is_extra(&mut self, sc: SwapchainHandle, wish: u32) -> bool {
        self.entry_mut(sc).is_ok_and(|e| e.wished(wish) && e.owned() > 0)
    }

    pub(super) fn admit_acquire(&mut self, sc: SwapchainHandle, wish: u32) -> BackendResult<Admission> {
        if self.entry_mut(sc)?.fault == Some(PresentFault::Unbuilt) {
            return Ok(Admission::Rebuild);
        }
        let entry = self.live_entry(sc)?;
        let due = entry.pictures.wish != wish || entry.asked.is_some();
        // Without a wish the title holds one picture at a time: none that it still holds would be shown.
        if entry.owned() == 0 || entry.asked.is_some() && !entry.wished(wish) {
            return Ok(if !due { Admission::Within(ACQUIRE_BUDGET) } else { Admission::Rebuild });
        }
        if !entry.wished(wish) {
            return Ok(Admission::Within(ACQUIRE_BUDGET));
        }
        if entry.asked.is_some() && entry.pictures.wish < wish {
            // It has too few pictures until the rebuild that was put off: that is no failure of the swapchain.
            return Err(Core::out_of_date());
        }
        let held = entry.chains.iter().filter(|c| c.held.is_some()).count() as u32;
        let sure = held < entry.pictures.holdable(entry.chains.len() as u32);
        Ok(Admission::Within(if sure { EXTRA_ACQUIRE_BUDGET } else { Duration::ZERO }))
    }

    /// True when the out-of-date swapchain must stay, because the title still holds a picture of it; that picture's present then says OutOfDate.
    pub(super) fn stay_for_held(&mut self, sc: SwapchainHandle, wish: u32) -> bool {
        let Ok(entry) = self.entry_mut(sc) else { return false };
        let stay = entry.wished(wish) && entry.owned() > 0;
        if stay {
            entry.status = PresentStatus::OutOfDate;
        }
        stay
    }

    fn held_by(&mut self, sc: SwapchainHandle, token: u32) -> BackendResult<Option<&mut HeldImage>> {
        let index = token as usize & ((1 << TOKEN_INDEX_BITS) - 1);
        let chain = self.entry_mut(sc)?.chains.get_mut(index);
        Ok(chain.and_then(|c| c.held.as_mut()).filter(|h| h.token == token))
    }

    /// The index behind `token`, if that very acquire's picture is still the caller's.
    pub(super) fn index_held(&mut self, sc: SwapchainHandle, token: u32) -> BackendResult<u32> {
        match self.held_by(sc, token)? {
            Some(held) if held.owned => Ok(token & ((1 << TOKEN_INDEX_BITS) - 1)),
            _ => Err(BackendError::InvalidArgument(format!(
                "swapchain: picture {token:#x} is not held: it was presented already, or the swapchain was rebuilt since"
            ))),
        }
    }

    pub(super) fn let_go(&mut self, sc: SwapchainHandle, token: u32) {
        if let Ok(Some(held)) = self.held_by(sc, token) {
            held.owned = false;
        }
    }

    pub(super) fn take_up(&mut self, sc: SwapchainHandle, token: u32) -> bool {
        if self.live_entry(sc).is_err() {
            return false;
        }
        let Ok(Some(held)) = self.held_by(sc, token) else { return false };
        held.owned = true;
        true
    }

    /// True when the last answer, or the screen it was given on, was another.
    pub(super) fn is_news(&mut self, granted: Granted, screen: Option<(Duration, String)>) -> bool {
        let now = Some((granted, screen));
        let news = self.told != now;
        self.told = now;
        news
    }
}

impl Core {
    pub(super) fn tell_granted(&self, g: Granted) {
        let screen = self.screen_by.get().and_then(|ask| ask());
        if !self.lock_state().is_news(g, screen.clone()) {
            return;
        }
        let under_gamescope = std::env::var_os("GAMESCOPE_WAYLAND_DISPLAY").is_some();
        let (refresh, screen) = match screen {
            Some((refresh, name)) => (format!("{:.2} ms ({:.0} Hz)", refresh.as_secs_f64() * 1e3, 1.0 / refresh.as_secs_f64()), name),
            None => ("not known".to_owned(), "not known".to_owned()),
        };
        tracing::info!(
            wished = g.pictures.wish,
            asked = g.asked,
            granted = g.granted,
            surface_min = g.pictures.surface_min,
            surface_max = g.surface_max,
            holdable = g.pictures.holdable(g.granted),
            mode = ?g.mode,
            client_sets_size = g.client_sets_size,
            under_gamescope,
            size = ?g.size,
            presents_on = ?g.queue,
            refresh,
            screen,
            "swapchain: pictures"
        );
        if g.pictures.wish > g.granted {
            tracing::warn!(wished = g.pictures.wish, granted = g.granted, "swapchain: fewer pictures than wished");
        }
    }

    /// The error of an acquire beside a held picture on an out-of-date swapchain.
    pub(super) fn out_of_date() -> BackendError {
        vk_err("vkAcquireNextImageKHR", vk::Result::ERROR_OUT_OF_DATE_KHR)
    }
}

impl SwapchainManager {
    pub fn screen_by(&self, ask: fn() -> Option<(Duration, String)>) {
        self.core.through.screen_by(ask);
        let _ = self.core.screen_by.set(ask);
    }

    /// Takes effect at the next create or resize, or at the next acquire while no picture is held.
    pub fn wish_images(&self, images: u32) -> BackendResult<()> {
        if self.core.wish.set(images)? {
            tracing::info!(images, "swapchain: another number of pictures is wished");
        }
        Ok(())
    }
}

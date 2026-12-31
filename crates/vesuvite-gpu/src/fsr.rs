//! AMD's FSR 3.1.4 as the host backend has it, and the stub of DittoSR, whose DX12 runtime is unavailable on Vulkan.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use vesuvite_gpu_abi::UpscalerCaps;

use crate::ffx;
use crate::object::This;

/// Consecutive unwritten FSR dispatches before giving up (~1 s at 30 fps; aligns with 1, 2, 4, 8, 16, 32 retries).
pub(crate) const UNWRITTEN_LIMIT: u32 = 32;
/// Consecutive passing title refusals before giving up (~3 s at 30 fps).
pub(crate) const PASSING_LIMIT: u32 = 90;
/// Render frames after withdrawal without a title frame reset before logging an error and probing (~2 s at 30 fps).
pub(crate) const RESET_STUCK_LIMIT: u32 = 60;
/// Once a reset appears stuck, probe FSR on every Nth dispatch so a late picture can still appear.
pub(crate) const RESCUE_STRIDE: u32 = 32;

/// The version of FSR that is ready.
static READY: OnceLock<String> = OnceLock::new();
/// Set when the current FSR selection withdrew at runtime.
static WITHDRAWN: AtomicBool = AtomicBool::new(false);
/// Selection generation, bumped only when a reset takes a new FSR try.
static GENERATION: AtomicU64 = AtomicU64::new(0);
/// Player asked for FSR again; takes effect on the next `resetting()`.
static RETRY_WISH: AtomicBool = AtomicBool::new(false);
/// Render frames elapsed while waiting for the title's reset after FSR withdrew.
static STUCK_FRAMES: AtomicU32 = AtomicU32::new(0);
/// Set once `STUCK_FRAMES` reaches `RESET_STUCK_LIMIT`; cleared at `resetting()`.
static RESET_STUCK: AtomicBool = AtomicBool::new(false);
/// Runtime withdrawal state for the current selection generation.
static STATE: Mutex<State> = Mutex::new(State { generation: 0, why: None });

struct State {
    generation: u64,
    why: Option<String>,
}

/// Readies `library`'s upscaler before the title runs, or says why it is not there.
pub fn prepare(library: ffx::Library) -> Result<String, String> {
    match library {
        ffx::Library::Ditto => Err("unavailable on Vulkan".to_owned()),
        ffx::Library::Amd => {
            let version = offered(crate::dlss::wanted(), || crate::backend::backend().map(|b| b.upscaler_prepare()))?;
            Ok(format!("FSR {}, Vulkan compute", READY.get_or_init(|| version)))
        }
    }
}

/// The version the backend has; it is not asked where the player turned upscalers off, by either word.
fn offered(wanted: bool, caps: impl FnOnce() -> Option<UpscalerCaps>) -> Result<String, String> {
    if !wanted {
        return Err("turned off by VSV_UPSCALER".to_owned());
    }
    let caps = caps().ok_or("no HostBackend")?;
    match (caps.fsr, caps.fsr_version) {
        (true, Some(version)) => Ok(version),
        (true, None) => Err("the backend names no version of its FSR".to_owned()),
        (false, _) => Err(caps.fsr_reason.unwrap_or_else(|| "the backend has no FSR and gives no reason".to_owned())),
    }
}

pub fn ready(library: ffx::Library) -> bool {
    matches!(library, ffx::Library::Amd)
        && READY.get().is_some()
        && !WITHDRAWN.load(Ordering::Acquire)
        && crate::dlss::reset_hooks_missing().is_none()
}

/// The version that is ready, if one is.
pub fn version(library: ffx::Library) -> Option<String> {
    match library {
        ffx::Library::Amd if ready(library) => READY.get().cloned(),
        _ => None,
    }
}

/// Whether the current FSR selection withdrew at runtime.
pub(crate) fn withdrawn() -> bool {
    WITHDRAWN.load(Ordering::Acquire)
}

/// Whether `generation` is the currently withdrawn FSR selection.
pub(crate) fn is_withdrawn(generation: u64) -> bool {
    WITHDRAWN.load(Ordering::Acquire) && GENERATION.load(Ordering::Acquire) == generation
}

/// Why FSR withdrew at runtime, if it did.
pub(crate) fn withdrawn_reason() -> Option<String> {
    WITHDRAWN
        .load(Ordering::Acquire)
        .then(|| STATE.lock().unwrap_or_else(|e| e.into_inner()).why.clone())
        .flatten()
}

/// Selection generation bumped when FSR is freshly chosen.
pub(crate) fn generation() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

/// Withdraws FSR for `generation`; returns true only on the first withdrawal of the current generation.
pub(crate) fn withdraw(generation: u64, why: &str) -> bool {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if s.generation != generation || s.why.is_some() {
        return false;
    }
    s.why = Some(why.to_owned());
    STUCK_FRAMES.store(0, Ordering::Relaxed);
    RESET_STUCK.store(false, Ordering::Release);
    WITHDRAWN.store(true, Ordering::Release);
    true
}

/// Counts one render frame waiting for the title's reset; returns `(frames, why)` once at `RESET_STUCK_LIMIT`.
pub(crate) fn tick_reset_watch() -> Option<(u32, String)> {
    let frames = STUCK_FRAMES.fetch_add(1, Ordering::Relaxed).saturating_add(1);
    if frames != RESET_STUCK_LIMIT {
        return None;
    }
    let s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let why = s.why.clone()?;
    RESET_STUCK.store(true, Ordering::Release);
    Some((frames, why))
}

/// Whether the title has failed to take the frame reset for `RESET_STUCK_LIMIT` frames.
pub(crate) fn reset_stuck() -> bool {
    RESET_STUCK.load(Ordering::Acquire)
}

/// Remembers or clears a wish to try FSR again on the next frame reset.
pub(crate) fn wish_retry(want: bool) {
    let set = want && READY.get().is_some() && crate::dlss::reset_hooks_missing().is_none();
    RETRY_WISH.store(set, Ordering::Release);
}

/// Whether the player asked for a fresh FSR try that awaits `resetting()`.
pub(crate) fn retry_wished() -> bool {
    RETRY_WISH.load(Ordering::Acquire)
}

/// Clears the reset watchdog and, if a fresh FSR try was wished, ends withdrawal and begins a new generation.
pub(crate) fn on_reset() -> bool {
    STUCK_FRAMES.store(0, Ordering::Relaxed);
    RESET_STUCK.store(false, Ordering::Release);
    if !RETRY_WISH.swap(false, Ordering::AcqRel) || READY.get().is_none() {
        return false;
    }
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    s.why = None;
    s.generation = s.generation.wrapping_add(1);
    GENERATION.store(s.generation, Ordering::Release);
    WITHDRAWN.store(false, Ordering::Release);
    true
}

/// FSR ready, in a test's own process.
#[cfg(test)]
pub(crate) fn ready_for_test() {
    READY.get_or_init(|| "3.1.4".to_owned());
}

/// DittoSR's context, a stub on Vulkan.
pub(crate) struct Context;

/// Refuses DittoSR's context on Vulkan.
pub(crate) fn create(_library: ffx::Library, _desc: *const u8) -> (Context, u32) {
    (Context, ffx::ERROR)
}

/// Passes DittoSR's queries back to the caller on Vulkan.
pub(crate) fn query(_ctx: &Context, _desc: *mut u8) -> Option<u32> {
    None
}

/// What the card's time in a dispatch of `library`'s upscaler goes under (`crate::cardzones`).
pub(crate) fn card_name(library: ffx::Library) -> &'static str {
    match library {
        ffx::Library::Amd => "layer: FSR upscaling",
        ffx::Library::Ditto => "layer: DittoSR upscaling",
    }
}

/// Refuses DittoSR's dispatch on Vulkan.
pub(crate) fn dispatch(_ctx: &Context, _ctx_flags: u32, _desc: *const u8, _title_list: This) -> u32 {
    ffx::ERROR
}

/// The FSR part of the upscaler's report line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() -> String {
    if let Some(why) = withdrawn_reason() {
        return format!("FSR not there ({why})");
    }
    READY.get().map_or_else(|| "FSR not there".to_owned(), |version| format!("FSR {version} there"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsr_is_what_the_backend_says_and_nobody_asks_it_where_upscalers_are_off() {
        let there = UpscalerCaps { fsr: true, fsr_version: Some("3.1.4".into()), ..UpscalerCaps::default() };
        assert_eq!(offered(true, || Some(there.clone())), Ok("3.1.4".to_owned()));
        let lacks = UpscalerCaps { fsr_reason: Some("no storage images".into()), reason: Some("DLSS's".into()), ..UpscalerCaps::default() };
        assert_eq!(offered(true, || Some(lacks)), Err("no storage images".to_owned()));
        assert!(offered(true, || Some(UpscalerCaps { fsr_version: None, ..there.clone() })).is_err());
        assert!(offered(true, || None).is_err());
        assert!(offered(false, || panic!("asked")).unwrap_err().contains("VSV_UPSCALER"));
    }

    #[test]
    fn dittosr_is_unavailable_on_vulkan_and_each_has_its_name_on_the_card() {
        assert_eq!(prepare(ffx::Library::Ditto).unwrap_err(), "unavailable on Vulkan");
        assert!(!ready(ffx::Library::Ditto));
        assert_eq!(card_name(ffx::Library::Amd), "layer: FSR upscaling");
        assert_eq!(card_name(ffx::Library::Ditto), "layer: DittoSR upscaling");
    }
}

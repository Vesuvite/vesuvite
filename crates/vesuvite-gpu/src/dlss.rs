//! Upscaler bridge replacing the title's FidelityFX upscaler via the Vulkan HostBackend.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::This;

/// Returns whether the upscaler hook is enabled (`VSV_UPSCALER` != `off`/`0`). The one reading of both words: without it no backend is asked for DLSS or FSR.
pub fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| wanted_for(std::env::var("VSV_UPSCALER").ok().as_deref()))
}

fn wanted_for(value: Option<&str>) -> bool {
    value.is_none_or(|v| {
        let v = v.trim();
        !(v.eq_ignore_ascii_case("off") || v == "0")
    })
}

#[cfg(test)]
mod wanted_tests {
    use super::wanted_for;

    #[test]
    fn upscaler_off_by_text_or_number_is_unhooked() {
        assert!(wanted_for(None));
        for off in ["off", " OFF ", "0", " 0 "] {
            assert!(!wanted_for(Some(off)), "{off:?}");
        }
        for on in ["dlss", "fsr", "dittosr", "1", "2", "3", ""] {
            assert!(wanted_for(Some(on)), "{on:?}");
        }
    }
}

/// Upscaler identifiers: title's own (TAA2), DLSS, FSR, DittoSR.
pub const OWN: u32 = 0;
pub const DLSS: u32 = 1;
pub const FSR: u32 = 2;
pub const DITTO: u32 = 3;
const DEFAULT: u32 = u32::MAX;

static ASKED_UPSCALER: AtomicU32 = AtomicU32::new(DEFAULT);
static ASKED_SCALE: AtomicU32 = AtomicU32::new(NO_SCALE);
/// No scale is set: the bits of a NaN.
const NO_SCALE: u32 = u32::MAX;
static TAKEN: AtomicU64 = AtomicU64::new(NOT_TAKEN);
const NOT_TAKEN: u64 = u64::MAX;
const UPSCALER_SHIFT: u32 = 32;
static MISSING: [OnceLock<String>; 3] = [const { OnceLock::new() }; 3];
static RESET_REQUEST: AtomicUsize = AtomicUsize::new(0);
static RENDER_THREAD: AtomicBool = AtomicBool::new(false);
static RESET_CALLBACK: AtomicBool = AtomicBool::new(false);
static PENDING: AtomicBool = AtomicBool::new(false);
/// Serialises settings changes, frame resets, FSR withdrawals and the slow path of `render_frame_begins`.
static TRANSITION: Mutex<()> = Mutex::new(());
static NOT_USED: OnceLock<String> = OnceLock::new();

/// Render-size alignment grid in pixels required by the title's mip targets.
const GRID: i32 = 16;

fn name(upscaler: u32) -> &'static str {
    match upscaler {
        DLSS => "DLSS",
        FSR => "FSR",
        DITTO => "DittoSR",
        _ => "the title's own",
    }
}

fn upscaler_of(taken: u64) -> u32 {
    (taken >> UPSCALER_SHIFT) as u32
}

fn asked_by_settings() -> Option<u32> {
    Some(ASKED_UPSCALER.load(Relaxed)).filter(|asked| *asked != DEFAULT)
}

fn pack(choice: Choice) -> u64 {
    u64::from(choice.scale.to_bits()) | u64::from(choice.upscaler) << UPSCALER_SHIFT
}

fn asked_for() -> u64 {
    pack(choice::pick().choice)
}

/// Requests an upscaler (`OWN`, `DLSS`, `FSR`, `DITTO`, or `None` for default).
pub fn ask_upscaler(which: Option<u32>) {
    let which = which.filter(|w| matches!(*w, OWN | DLSS | FSR | DITTO)).unwrap_or(DEFAULT);
    let settled = {
        let _guard = TRANSITION.lock().unwrap_or_else(|e| e.into_inner());
        let taken = TAKEN.load(Relaxed);
        let pending = choice::pick().choice.upscaler;
        let wish = which == FSR
            && taken != NOT_TAKEN
            && (upscaler_of(taken) != FSR || pending != FSR || crate::fsr::withdrawn());
        crate::fsr::wish_retry(wish);
        ASKED_UPSCALER.store(which, Relaxed);
        PENDING.store(true, Relaxed);
        let picked = choice::pick();
        (NOT_USED.get().is_some() || (!crate::fsr::retry_wished() && taken == pack(picked.choice))).then_some(picked)
    };
    say_file_missing();
    if let Some(picked) = settled {
        choice::say_picked(false, &picked);
    }
}

/// Records why an upscaler is unavailable in this run for [`status`].
pub fn missing(upscaler: u32, why: &str) {
    if let Some(slot) = upscaler.checked_sub(1).and_then(|i| MISSING.get(i as usize)) {
        let _ = slot.set(why.to_owned());
    }
}

/// Requests a render scale relative to output dimensions (snapped to [`GRID`]), or `None` for the upscaler's default.
pub fn ask_scale(scale: Option<f64>) {
    let _guard = TRANSITION.lock().unwrap_or_else(|e| e.into_inner());
    ASKED_SCALE.store(scale.map_or(NO_SCALE, |scale| (scale as f32).to_bits()), Relaxed);
    PENDING.store(true, Relaxed);
}

/// Records the title's frame-reset request address once hooked.
pub fn reset_hooked(request: usize) {
    RESET_REQUEST.store(request, Release);
}

/// Records that the title's render-thread frame begin is hooked.
pub fn render_thread_hooked() {
    RENDER_THREAD.store(true, Release);
}

/// Records that the title's frame-reset callback (`resetting()`) is hooked.
pub fn reset_callback_hooked() {
    RESET_CALLBACK.store(true, Release);
}

fn reset_hooks_missing_with(render_thread: bool, reset_request: usize, reset_callback: bool) -> Option<&'static str> {
    if !render_thread {
        Some("the title's frame-post hook is not installed")
    } else if reset_request == 0 {
        Some("the title's frame-reset request address is not hooked")
    } else if !reset_callback {
        Some("the title's frame-reset callback is not hooked")
    } else {
        None
    }
}

/// Why live frame-reset fallback cannot run, if any required hook is missing.
pub fn reset_hooks_missing() -> Option<&'static str> {
    reset_hooks_missing_with(
        RENDER_THREAD.load(Acquire),
        RESET_REQUEST.load(Acquire),
        RESET_CALLBACK.load(Acquire),
    )
}

/// Pre-check before `upscaler_mode` installs `reset_sizes` and stores `reset_request`.
pub fn fsr_hooks_missing_for(reset_request_rva: usize) -> Option<&'static str> {
    reset_hooks_missing_with(RENDER_THREAD.load(Acquire), reset_request_rva, true)
}

/// Records why no upscaler is active in this run for [`status`].
pub fn not_used(why: &str) {
    let _ = NOT_USED.set(why.to_owned());
    choice::say_if_settled();
}

/// Returns whether upscaler setting changes apply live via frame reset.
pub fn live() -> bool {
    NOT_USED.get().is_none() && reset_hooks_missing().is_none()
}

fn reset_pending(taken: u64) -> bool {
    taken != NOT_TAKEN && (taken != asked_for() || crate::fsr::retry_wished())
}

/// What the menu has to say of the upscaler in more than a line, in the help's place.
pub fn note() -> Option<String> {
    choice::words_now().note
}

/// The menu's line on the upscaler: which one answers, or what a changed setting waits for.
pub fn line() -> String {
    let taken = TAKEN.load(Relaxed);
    if NOT_USED.get().is_none() && reset_pending(taken) {
        let key = if live() && !crate::fsr::reset_stuck() {
            "status.waits_frame_reset"
        } else {
            "status.taken_next_start"
        };
        return vesuvite_core::i18n::text(key).to_owned();
    }
    choice::words_now().line
}

/// [`note`], then [`line`].
pub fn status() -> String {
    let said: Vec<String> = note().into_iter().chain(Some(line()).filter(|line| !line.is_empty())).collect();
    said.join(" ")
}

fn taken() -> u64 {
    let cur = TAKEN.load(Relaxed);
    if cur != NOT_TAKEN {
        return cur;
    }
    let (packed, first) = {
        let _guard = TRANSITION.lock().unwrap_or_else(|e| e.into_inner());
        let cur = TAKEN.load(Relaxed);
        if cur != NOT_TAKEN {
            (cur, None)
        } else {
            let picked = choice::pick();
            let packed = pack(picked.choice);
            TAKEN.store(packed, Relaxed);
            if !crate::fsr::retry_wished() {
                PENDING.store(false, Relaxed);
            }
            (packed, Some(picked))
        }
    };
    if let Some(picked) = first {
        choice::say_picked(false, &picked);
    }
    packed
}

/// Raises the title's frame-reset flag on the render thread when settings changed, and watches a stuck FSR fallback.
pub fn render_frame_begins() {
    if !PENDING.load(Relaxed) {
        return;
    }
    render_frame_begins_slow();
}

#[cold]
fn render_frame_begins_slow() {
    let (request, stuck) = {
        let _guard = TRANSITION.lock().unwrap_or_else(|e| e.into_inner());
        let request = RESET_REQUEST.load(Acquire);
        let taken = TAKEN.load(Relaxed);
        if request == 0 || !reset_pending(taken) {
            if taken != NOT_TAKEN {
                PENDING.store(false, Relaxed);
            }
            return;
        }
        let stuck = if upscaler_of(taken) == FSR && crate::fsr::withdrawn() {
            crate::fsr::tick_reset_watch()
        } else {
            None
        };
        (request, stuck)
    };
    // SAFETY: title global byte `frame_reset_request` in the mapped image.
    unsafe { (request as *mut u8).write_volatile(1) };
    if let Some((frames, why)) = stuck {
        tracing::error!(
            frames,
            why = %why,
            "FSR: the title did not take the frame reset after {frames} frames; \
             restart with another upscaler (for example VSV_UPSCALER=off)"
        );
    }
}

/// Returns the active upscaler (`OWN`, `DLSS`, `FSR`, or `DITTO`).
pub(crate) fn upscaler() -> u32 {
    upscaler_of(match TAKEN.load(Relaxed) {
        NOT_TAKEN => asked_for(),
        taken => taken,
    })
}

/// Whether DLSS answers the title's upscaler: frame generation takes its inputs there.
pub(crate) fn dlss_runs() -> bool {
    NOT_USED.get().is_none() && upscaler() == DLSS
}

/// Whether the selector finds `upscaler` there.
#[cfg(test)]
fn ready(upscaler: u32) -> bool {
    Ready::now().has(upscaler)
}

/// DLSS ready and chosen, or the title's own upscaler, in a test's own process.
#[cfg(test)]
pub(crate) fn dlss_for_test(runs: bool) {
    BACKEND_READY.store(true, Relaxed);
    ask_upscaler(Some(if runs { DLSS } else { OWN }));
    resetting();
}

/// Applies pending upscaler settings when the title begins a frame reset.
pub fn resetting() {
    reset_with(|| {});
}

fn reset_with(after_take: impl FnOnce()) {
    let (picked, changed) = {
        let _guard = TRANSITION.lock().unwrap_or_else(|e| e.into_inner());
        PENDING.store(false, Relaxed);
        let revived = crate::fsr::on_reset();
        let picked = choice::pick();
        let packed = pack(picked.choice);
        let was = TAKEN.swap(packed, Relaxed);
        (picked, was != packed || revived)
    };
    after_take();
    choice::say_picked(changed, &picked);
}

/// Withdraws FSR for `generation` with `why` and warns once on the transition.
pub(super) fn fsr_withdraw(generation: u64, why: &str) {
    let picked = {
        let _guard = TRANSITION.lock().unwrap_or_else(|e| e.into_inner());
        if !crate::fsr::withdraw(generation, why) {
            return;
        }
        PENDING.store(true, Relaxed);
        choice::pick()
    };
    choice::say_picked(false, &picked);
}

/// Returns whether the layer intercepts the title's FidelityFX upscaler path.
pub fn answers() -> bool {
    wanted() && NOT_USED.get().is_none() && upscaler_of(taken()) != OWN
}

/// Computes the render size for the given output dimensions snapped to [`GRID`].
pub fn render_size(width: i32, height: i32) -> (i32, i32) {
    size_at(f32::from_bits(taken() as u32), width, height)
}

/// The render size at `scale`, as [`render_size`] gives it once that scale is taken.
pub fn size_at(scale: f32, width: i32, height: i32) -> (i32, i32) {
    let side = |output: i32| {
        let lines = (f64::from(output) * f64::from(scale) / f64::from(GRID) + 0.5).floor() as i32;
        lines.min(output / GRID).max(1) * GRID
    };
    (side(width), side(height))
}

const FFX_OK: u32 = 0;
const FFX_ERROR: u32 = 1;
const FFX_UNKNOWN_DESCTYPE: u32 = 2;
const FFX_PARAMETER: u32 = 6;
const CREATE_UPSCALE: u64 = 0x0001_0000;
const DISPATCH_UPSCALE: u64 = 0x0001_0001;
const QUERY_PHASE_COUNT: u64 = 0x0001_0004;
const QUERY_JITTER_OFFSET: u64 = 0x0001_0005;
const QUERY_GPU_MEMORY: u64 = 0x0001_0008;
const FFX_HDR: u32 = 1 << 0;
const FFX_DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const FFX_MV_JITTERED: u32 = 1 << 2;
const FFX_DEPTH_INVERTED: u32 = 1 << 3;
const FFX_AUTO_EXPOSURE: u32 = 1 << 5;
const PRESET_M: u32 = 13;

pub(crate) fn succeeded(result: u32) -> bool {
    result & 0xFFF0_0000 != 0xBAD0_0000
}

/// NGX failure name and description from `nvsdk_ngx_defs.h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResultName {
    pub name: &'static str,
    pub meaning: &'static str,
}

/// Maps an `NVSDK_NGX_Result` failure code to its name and meaning.
pub(crate) fn result_name(result: u32) -> Option<ResultName> {
    let (name, meaning) = match result {
        0xBAD0_0000 => ("Fail", "a failure of no named kind"),
        0xBAD0_0001 => ("FeatureNotSupported", "not supported by this system, card or graphics API"),
        0xBAD0_0002 => (
            "PlatformError",
            "an error in the graphics API, the operating system or a library NGX uses, such as NvAPI",
        ),
        0xBAD0_0003 => ("FeatureAlreadyExists", "a feature with the same parameters exists already"),
        0xBAD0_0004 => ("FeatureNotFound", "no feature of this handle was found"),
        0xBAD0_0005 => ("InvalidParameter", "a parameter had the wrong value or type, or a required one was missing"),
        0xBAD0_0006 => ("ScratchBufferTooSmall", "a scratch buffer was needed, and none or too small a one was given"),
        0xBAD0_0007 => ("NotInitialized", "NGX was not initialised"),
        0xBAD0_0008 => ("UnsupportedInputFormat", "an input buffer has a format that is not supported"),
        0xBAD0_0009 => ("RWFlagMissing", "an output buffer does not allow unordered access"),
        0xBAD0_000A => ("MissingInput", "a required input was not given"),
        0xBAD0_000B => (
            "UnableToInitializeFeature",
            "the feature could not be initialised, likely because its library was not found",
        ),
        0xBAD0_000C => ("OutOfDate", "a newer driver or feature library is needed"),
        0xBAD0_000D => ("OutOfGPUMemory", "not enough GPU memory"),
        0xBAD0_000E => ("UnsupportedFormat", "a buffer has a format that is not supported"),
        0xBAD0_000F => ("UnableToWriteToAppDataPath", "NGX has no permission to write to its data folder"),
        0xBAD0_0010 => ("UnsupportedParameter", "a parameter or its value is not supported by this version"),
        0xBAD0_0011 => ("Denied", "NVIDIA has restricted the feature for this application"),
        0xBAD0_0012 => ("NotImplemented", "not implemented in this version of NGX, the driver or the feature library"),
        _ => return None,
    };
    Some(ResultName { name, meaning })
}

/// Formats an NGX result code with its name and meaning when known.
pub(crate) fn result_text(result: u32) -> String {
    match result_name(result) {
        Some(ResultName { name, meaning }) => format!("{result:#x} ({name}: {meaning})"),
        None => format!("{result:#x}"),
    }
}

/// Formats an optional `FeatureInitResult` capability value.
#[allow(dead_code)]
pub(crate) fn init_result_text(init_result: Option<i32>) -> String {
    init_result.map_or("not given".to_owned(), |result| result_text(result as u32))
}

#[cfg(test)]
mod result_tests;

static BACKEND_READY: AtomicBool = AtomicBool::new(false);
static BACKEND_NEGATE_JITTER: AtomicBool = AtomicBool::new(false);

/// Returns `VSV_DLSS_PATH`, else the first default model folder that exists.
pub(crate) fn model_folder() -> Option<String> {
    vesuvite_core::dlss_files::named()
        .or_else(|| vesuvite_core::dlss_files::defaults().into_iter().find(|d| d.is_dir()))
        .map(|d| d.display().to_string())
}

/// Parses `VSV_DLSS_PRESET` (letter A..O or integer), defaulting to preset M.
fn preset() -> u32 {
    match std::env::var("VSV_DLSS_PRESET") {
        Ok(v) => {
            let v = v.trim();
            match v.parse::<u32>() {
                Ok(n) => n,
                Err(_) => match v.to_ascii_uppercase().as_bytes() {
                    [c @ b'A'..=b'O'] => u32::from(c - b'A') + 1,
                    _ => PRESET_M,
                },
            }
        }
        Err(_) => PRESET_M,
    }
}

fn preset_name(preset: u32) -> String {
    match preset {
        1..=15 => char::from(b'A' + (preset - 1) as u8).to_string(),
        n => n.to_string(),
    }
}

mod file_missing;
use file_missing::{file_is_missing, file_note_for, say_file_missing};

mod choice;
pub use choice::{Choice, Ready, default_key, default_scale};

mod prepare;
#[allow(unused_imports)]
pub use prepare::*;

/// Records a title mode-pick detour call for diagnostics.
pub fn mode_picked(picked: u32, answered: u32) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if picked != answered && !SAID.swap(true, Relaxed) {
        tracing::debug!(picked, answered, "upscaler: the title's mode pick answered with FidelityFX in place of its own, run by DLSS or FSR");
    }
    FORCED.fetch_add(u64::from(picked != answered), Relaxed);
}

#[derive(Default)]
struct History {
    next_dispatch: AtomicU64,
}

impl History {
    fn needs_reset(&self, dispatch: u64, title_reset: bool) -> bool {
        title_reset || self.next_dispatch.load(Relaxed) != dispatch
    }

    fn skipped(&self, dispatch: u64) -> bool {
        let next = self.next_dispatch.load(Relaxed);
        next != 0 && next != dispatch
    }

    fn evaluated(&self, dispatch: u64, result: u32) {
        self.next_dispatch.store(if succeeded(result) { dispatch.wrapping_add(1) } else { 0 }, Relaxed);
    }
}

struct Feature {
    handle: vesuvite_gpu_abi::UpscalerHandle,
    history: History,
    render: [u32; 2],
    output: [u32; 2],
    auto_exposure: bool,
}

impl Drop for Feature {
    fn drop(&mut self) {
        if let Some(backend) = crate::backend::backend() {
            backend.upscaler_destroy(self.handle);
        }
        RELEASED.fetch_add(1, Relaxed);
    }
}

mod counters;
#[allow(unused_imports)]
pub use counters::*;

mod api;
#[allow(unused_imports)]
pub use api::*;

mod feature;
#[allow(unused_imports)]
pub use feature::*;

mod dispatch;
#[allow(unused_imports)]
pub use dispatch::*;

mod checks;
#[allow(unused_imports)]
pub use checks::*;

mod report;
#[allow(unused_imports)]
pub use report::*;

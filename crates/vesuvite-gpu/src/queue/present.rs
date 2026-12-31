#[allow(unused_imports)]
use super::*;
use crate::hdr::Encoding;

/// What the title says of a plane by its colour space; `None` for one we do not know.
pub(super) fn known_encoding(colour_space: u32) -> Option<Encoding> {
    match colour_space {
        SDR_COLOUR_SPACE => Some(Encoding::Sdr),
        HDR10_COLOUR_SPACE => Some(Encoding::Hdr10Pq),
        _ => None,
    }
}

/// The encoding a shown plane is taken as from here on. An unknown colour space is taken as SDR, which leaves it as it is in an SDR window; each is said once.
pub(super) fn encoding_of(plane: &Plane) -> Encoding {
    known_encoding(plane.colour_space).unwrap_or_else(|| {
        if first_seen(plane.colour_space) {
            tracing::warn!(colour_space = plane.colour_space, "present: a plane in a colour space that is neither SDR (0) nor HDR10 (12) is shown as SDR (said once for each)");
        }
        Encoding::Sdr
    })
}

pub(super) fn first_seen(colour_space: u32) -> bool {
    static SEEN: std::sync::Mutex<std::collections::BTreeSet<u32>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
    lock(&SEEN).insert(colour_space)
}

/// Selects the base plane: the first HDR10 plane with a resource (so HDR interface-first mode keeps HDR10 base), else plane 0.
pub(super) fn base_plane(planes: &[Plane]) -> usize {
    planes
        .iter()
        .position(|plane| {
            known_encoding(plane.colour_space) == Some(Encoding::Hdr10Pq)
                && plane.count > 0
                && !plane.resources.is_null()
        })
        .unwrap_or(0)
}

/// How long a present waits for its place in its queue's line ([`hold_present`]) before the line counts as stuck.
const PRESENT_STALL: std::time::Duration = std::time::Duration::from_secs(1);

/// Shows the planes' first resources over the base plane (`base_plane`, `crate::planes`), each stretched full-window from common state.
pub(super) extern "win64" fn present(
    this: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    vesuvite_tracy::title_thread_name("title: presents");
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Present);
    let _timed = crate::framewaits::call(crate::framewaits::Call::Present);
    #[cfg(feature = "diagnostics")]
    crate::copystat::present_begins();
    #[cfg(feature = "diagnostics")]
    crate::passrec::present_begins();
    // As on the console, the present goes behind what its queue holds, the CPU gate's wait included, and no wait is passed unmet.
    let (gate, made) = hold_present(this);
    release_held_at_present(crate::host::late(), &gate, PRESENT_STALL);
    #[cfg(test)]
    numbered();
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    if cfg!(feature = "diagnostics") && frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        tracing::debug!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "present: draws and dispatches since the last line, and those run on the host"
        );
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::debug!(hits, misses, "shaders: from the cache and translated so far");
        }
    }
    crate::capture::frame_drew(frame, crate::draw::drawn());
    #[cfg(feature = "diagnostics")]
    if crate::capture::listed(frame) {
        crate::capture::dump_targets(frame);
    }
    let all: &[Plane] = if planes > 0 && !plane_parameters.is_null() {
        // SAFETY: the title passes `planes` plane descriptions.
        unsafe { std::slice::from_raw_parts(plane_parameters, planes as usize) }
    } else {
        &[]
    };
    let base = base_plane(all);
    if base != 0 {
        static ONCE: AtomicBool = AtomicBool::new(false);
        if !ONCE.swap(true, Ordering::Relaxed) {
            tracing::info!(
                base,
                planes,
                "present: the plane in the HDR10 colour space is the base, the others are laid over it (said once)"
            );
        }
    }
    if let Some(plane) = all.get(base)
        && plane.count > 0
        && !plane.resources.is_null()
        // SAFETY: the plane lists `count` resources.
        && let resource = unsafe { *plane.resources }
        && let Some((texture, _)) = crate::resource::host_side(resource)
        && let Some(host) = crate::host::host()
    {
        #[cfg(feature = "diagnostics")]
        if crate::capture::listed(frame) {
            tracing::debug!(frame, resource = ?resource, layouts = ?texture.layouts(), "present: a captured frame's picture");
        }
        // The planes other than the base, in order, each by its first resource.
        let over: Vec<_> = all
            .iter()
            .enumerate()
            .filter(|&(i, plane)| i != base && plane.count > 0 && !plane.resources.is_null())
            // SAFETY: each plane lists `count` resources.
            .filter_map(|(_, plane)| crate::resource::host_copy(unsafe { *plane.resources }).map(|copy| (copy, encoding_of(plane))))
            .collect();
        let reflex = crate::reflex::present_begin();
        let _overlay_present = crate::overlay::enter_present();
        let shown = host.present((&texture, encoding_of(plane)), &over, frame, made);
        drop(_overlay_present);
        crate::reflex::present_end(reflex);
        #[cfg(feature = "diagnostics")]
        blinks(frame, resource, Some(shown));
        #[cfg(not(feature = "diagnostics"))]
        let _ = shown;
    }
    // Diagnostics: the pass recorder's frame, triggers and saves.
    #[cfg(feature = "diagnostics")]
    crate::passrec::presented(frame);
    if let Some(hook) = ON_PRESENT.get() {
        hook();
    }
    // The profiler's frame: from present to present.
    vesuvite_tracy::frame_mark();
    S_OK
}
/// Diagnostics: logs a black presented frame after a non-black one with draw counts since the previous frame.
#[cfg(feature = "diagnostics")]
pub(super) fn blinks(frame: u64, resource: This, shown: Option<bool>) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::debug!(
            frame,
            resource = ?resource,
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "present: a black frame after a frame that was not"
        );
        for d in draws {
            tracing::trace!("present: black frame {frame}, draw: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::debug!(frame, levels = ?crate::capture::recent_levels(), "present: levels six frames after the black frame");
    }
    *last = (black, drawn, last.2);
}

/// Suspend (0xb8 in newer queues): settles submitted host work when the title suspends; arguments are unused.
pub(super) extern "win64" fn suspend(_: This) -> HRESULT {
    crate::host::settle_for_suspend();
    S_OK
}

/// Resume (0xc0 in newer queues): nothing was stopped by [`suspend`], so the queue accepts work immediately.
pub(super) extern "win64" fn resume(_: This) -> HRESULT {
    S_OK
}

pub(super) extern "win64" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

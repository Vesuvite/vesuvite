//! HDR10 presentation (`VSV_HDR=1`), ported from Darner (`host/hdr.rs`, GPL-3.0-or-later).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static HDR_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Whether HDR10 output was opted in via `VSV_HDR=1`.
pub fn hdr_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VSV_HDR").is_ok_and(|v| asked_on(&v))
            || std::env::var("DARNER_HDR").is_ok_and(|v| asked_on(&v))
    })
}

/// Whether a `VSV_HDR` value asks for HDR10: `1`, the spaces around it
/// left out (a cmd line's `set VSV_HDR=1 && ...` leaves `1 `, which kept
/// HDR off with nothing said), as `VSV_HDR_PAPER_WHITE` is read.
fn asked_on(value: &str) -> bool {
    value.trim() == "1"
}

#[cfg(test)]
mod tests {
    use super::{Encoding::{Hdr10Pq, Sdr}, asked_on, plane_flags};

    #[test]
    fn a_plane_is_changed_only_where_the_swapchain_is_of_another_kind() {
        let flags = [(Sdr, Sdr), (Hdr10Pq, Hdr10Pq), (Sdr, Hdr10Pq), (Hdr10Pq, Sdr)].map(|(plane, swapchain)| plane_flags(plane, swapchain));
        assert_eq!(flags, [0, 1, 2, 4]);
    }

    #[test]
    fn hdr_is_asked_for_by_1_with_spaces_around_it() {
        // `set VSV_HDR=1 && vesuvite.exe ...` in cmd leaves `1 `.
        for v in ["1", "1 ", " 1", "\t1\r\n"] {
            assert!(asked_on(v), "{v:?} asks for HDR");
        }
        for v in ["", "0", " 0 ", "10", "on"] {
            assert!(!asked_on(v), "{v:?} does not");
        }
    }
}

/// Whether the swap chain is currently presenting in HDR10 (PQ / BT.2020).
pub fn hdr_active() -> bool {
    HDR_ACTIVE.load(Ordering::Relaxed)
}

/// SDR UI paper white brightness in nits on an HDR10 output (`VSV_HDR_PAPER_WHITE`, 80..=500, default 150).
pub fn paper_white() -> f32 {
    static NITS: OnceLock<f32> = OnceLock::new();
    *NITS.get_or_init(|| {
        std::env::var("VSV_HDR_PAPER_WHITE")
            .or_else(|_| std::env::var("DARNER_HDR_PAPER_WHITE"))
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(150.0)
            .clamp(80.0, 500.0)
    })
}

/// Host display HDR luminance `[min, max, max_full_frame]` in nits when `VSV_HDR=1` and HDR is on.
pub fn display_info() -> Option<[f32; 3]> {
    static INFO: OnceLock<Option<[f32; 3]>> = OnceLock::new();
    if !hdr_enabled() {
        return None;
    }
    let backend = crate::backend::backend()?;
    *INFO.get_or_init(|| {
        let [min, mut max, mut max_full] = backend.hdr_display_info()?;
        let override_max = std::env::var("VSV_HDR_MAX_NITS")
            .or_else(|_| std::env::var("DARNER_HDR_MAX_NITS"))
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .map(|n| n.clamp(200.0, 10_000.0));
        if let Some(m) = override_max {
            max = m;
            max_full = max_full.min(m);
        }
        Some([min, max, max_full])
    })
}

/// What the values of a picture mean, whatever format they are stored in: the title says it of each plane, the swapchain of each of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Encoding {
    /// Gamma 2.2, BT.709.
    Sdr,
    /// ST 2084 (PQ), BT.2020.
    Hdr10Pq,
}

impl Encoding {
    pub(crate) fn of_swapchain(is_hdr10: bool) -> Self {
        if is_hdr10 { Self::Hdr10Pq } else { Self::Sdr }
    }

    pub(crate) fn is_pq(self) -> bool {
        self == Self::Hdr10Pq
    }
}

/// How `present_plane.frag` takes a plane over into a swapchain: 0 and 1 as it is, without and with PQ, 2 from SDR to PQ, 4 from PQ to SDR.
pub(crate) fn plane_flags(plane: Encoding, swapchain: Encoding) -> u32 {
    match (plane, swapchain) {
        (Encoding::Sdr, Encoding::Sdr) => 0,
        (Encoding::Hdr10Pq, Encoding::Hdr10Pq) => 1,
        (Encoding::Sdr, Encoding::Hdr10Pq) => 2,
        (Encoding::Hdr10Pq, Encoding::Sdr) => 4,
    }
}

/// To be called as a present acquires: for the log and [`hdr_active`]. What composes a picture goes by the encoding kept with it.
pub(crate) fn follow(swapchain_is_hdr10: bool) {
    if HDR_ACTIVE.swap(swapchain_is_hdr10, Ordering::Relaxed) != swapchain_is_hdr10 {
        tracing::info!(hdr10 = swapchain_is_hdr10, "present: the swapchain's colour space is another from this picture on");
    }
}

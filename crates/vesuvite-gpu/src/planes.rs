//! The display planes of a present, drawn into the window's back buffer.
//!
//! The title hands the display one or two planes with each present
//! (`frame_end`): its back buffer, and, where its video settings ask for a
//! user interface of its own size (its Series S preset does), a second
//! back buffer that its HUD phase draws the whole interface into: start
//! screen, menus, map, HUD (`pass_rphase_hud_postfx_q`; with one plane it
//! draws the interface into a target of its own and lays that over its
//! back buffer itself). Each plane covers the whole screen (the placement
//! it passes is the constant 0, 0, 1, 1) whatever its size, and the
//! console's display lays them over each other.
//!
//! Here the window's back buffer is the screen: every plane is drawn over
//! all of it, stretched if it is of another size, the base plane as it is
//! and each other one, in the order the title gives them, blended over what
//! is there by its alpha. The blend takes the plane's colours as already
//! weighted by its alpha (one, one minus alpha): that is what blending
//! interface elements into a cleared target leaves in it.
//!
//! The base is the first plane, except under an HDR output mode with two
//! planes: there `frame_end` gives the interface first (sRGB, 8 bits) and
//! the scene second (HDR10 colour space, 10 bits), and the scene is the
//! base, the interface blended over it (`queue::base_plane`).
//!
//! Not read in the title: the blend its own one-plane path uses for the
//! same picture.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::OnceLock;

use crate::hdr::Encoding;

/// Live exposure offset in EV (`VSV_EXPOSURE`, -2.0 to +2.0, 0.0 = off), stored as f32 bits.
static EXPOSURE_EV: AtomicU32 = AtomicU32::new(0);

/// Sets the live exposure offset in EV (clamped to `-2.0..=2.0`, 0.0 = off).
pub fn ask_exposure(ev: f64) {
    let clamped = if ev.is_finite() { (ev as f32).clamp(-2.0, 2.0) } else { 0.0 };
    EXPOSURE_EV.store(clamped.to_bits(), Ordering::Relaxed);
}

/// Current exposure offset in EV.
pub fn exposure_ev() -> f32 {
    f32::from_bits(EXPOSURE_EV.load(Ordering::Relaxed))
}

/// Whether a non-zero exposure offset is currently active.
pub(crate) fn exposure_active() -> bool {
    exposure_ev().abs() > 1e-4
}

/// Status string for the F10 settings menu.
pub fn exposure_status() -> String {
    let ev = exposure_ev();
    if ev.abs() <= 1e-4 {
        String::new()
    } else {
        let sign_ev = format!("{ev:+.2}");
        let mul = format!("{:.2}", ev.exp2());
        vesuvite_core::i18n::format("status.exposure_active", &[&sign_ev, &mul])
    }
}

/// Computes an aspect-preserving viewport inside `buf` (`[buf_w, buf_h]`) for a window
/// client size `win` (`[win_w, win_h]`) so DWM's stretch onto 16:10 (`1920x1200`),
/// 21:9 (`3440x1440`), or 32:9 (`5120x1440`) monitors produces unstretched square pixels
/// with black letterbox/pillarbox bars (Issue #22). Returns `None` when the aspect ratio
/// already matches within 1% (all 16:9 monitors) or when `VSV_STRETCH=1` is set.
fn aspect_viewport_abi(buf: [u32; 2], win: [u32; 2]) -> Option<vesuvite_gpu_abi::Viewport> {
    if buf[0] == 0 || buf[1] == 0 || win[0] == 0 || win[1] == 0 {
        return None;
    }
    let buf_ar = buf[0] as f32 / buf[1] as f32;
    let win_ar = win[0] as f32 / win[1] as f32;
    if (win_ar - buf_ar).abs() / buf_ar < 0.01 {
        return None;
    }
    let (bw, bh) = (buf[0] as f32, buf[1] as f32);
    let (x, y, w, h) = if win_ar < buf_ar {
        let h = bh * (win_ar / buf_ar);
        (0.0, (bh - h) * 0.5, bw, h)
    } else {
        let w = bw * (buf_ar / win_ar);
        ((bw - w) * 0.5, 0.0, w, bh)
    };
    Some(vesuvite_gpu_abi::Viewport {
        top_left_x: x,
        top_left_y: y,
        width: w,
        height: h,
        min_depth: 0.0,
        max_depth: 1.0,
    })
}

fn stretch_enabled() -> bool {
    static STRETCH: OnceLock<bool> = OnceLock::new();
    *STRETCH.get_or_init(|| std::env::var("VSV_STRETCH").is_ok_and(|v| v.trim() == "1"))
}

pub(crate) fn aspect_viewport(buf: [u32; 2]) -> Option<vesuvite_gpu_abi::Viewport> {
    if stretch_enabled() {
        return None;
    }
    let win = crate::host::shown_client_size()?;
    aspect_viewport_abi(buf, win)
}

/// A picture to be drawn from, and what its values mean.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Source {
    pub(crate) image: vesuvite_gpu_abi::ImageId,
    pub(crate) format: vesuvite_gpu_abi::DxgiFormat,
    pub(crate) encoding: Encoding,
}

/// Whether a plane can be laid over an output. PQ into SDR cannot, said once: its colours are weighted by their alpha, and that change must have them without.
pub(crate) fn lays_over(plane: Encoding, output: Encoding) -> bool {
    static SAID: AtomicBool = AtomicBool::new(false);
    let can = !plane.is_pq() || output.is_pq();
    if !can && !SAID.swap(true, Ordering::Relaxed) {
        tracing::error!("present: a plane in the HDR10 colour space over the base is left out while the window is SDR (said once)");
    }
    can
}

/// `output`: what the values of `back` mean.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record(
    cmd: vesuvite_gpu_abi::CmdListHandle,
    back: vesuvite_gpu_abi::ImageId,
    size: [u32; 2],
    format: vesuvite_gpu_abi::DxgiFormat,
    output: Encoding,
    plane: Source,
    blend: bool,
) -> bool {
    let Some(backend) = crate::backend::backend() else { return false };
    let exposure_mul = if blend { 1.0f32 } else { exposure_ev().exp2() };
    let paper_white = crate::hdr::paper_white();
    let flags = crate::hdr::plane_flags(plane.encoding, output);
    backend.cmd_present_plane(cmd, back, size, format, plane.image, plane.format, blend, exposure_mul, paper_white, flags);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aspect_viewport_matches_16_9_and_letterboxes_16_10_and_21_9() {
        assert!(aspect_viewport_abi([3840, 2160], [1920, 1080]).is_none());
        assert!(aspect_viewport_abi([3840, 2160], [2560, 1440]).is_none());
        let vp = aspect_viewport_abi([3840, 2160], [1920, 1200]).unwrap();
        assert_eq!(vp.top_left_x, 0.0);
        assert!((vp.height - 1944.0).abs() < 0.5);
        assert!((vp.top_left_y - 108.0).abs() < 0.5);
        let uw = aspect_viewport_abi([3840, 2160], [3440, 1440]).unwrap();
        assert_eq!(uw.top_left_y, 0.0);
        assert!((uw.width - 2857.67).abs() < 1.0);
    }
}

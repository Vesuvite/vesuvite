//! Sharpening of the upscaled picture, one strength for whichever upscaler
//! answers the title's (the layer's settings, [`ask`]): FSR sharpens with
//! its own RCAS, given the strength in its dispatch (`crate::fsr`); DLSS
//! has no sharpening of its own, so an NVIDIA Image Scaling pass of ours in
//! its sharpen-only mode runs on DLSS's output, in the title's list where
//! the dispatch stands. With the title's own upscaler nothing is sharpened.
//!
//! The title sharpens neither: its FidelityFX dispatch asks for none (the
//! FSR object's sharpness, 0 from its constructor), and its own sharpening
//! pass runs only below upscaler mode 2, so never with TAA2 (6) or
//! FidelityFX (7). Off
//! by default, as on the console.
//!
//! # The pass ([`record`])
//!
//! NVIDIA's sources (Image Scaling SDK 1.0.3, MIT: `nis/LICENSE.txt`),
//! unchanged, `NVSharpen` with the options NVIDIA's `NISOptimizer` gives
//! sharpening alone on its own cards (DLSS runs on no other), compiled by
//! `D3DCompile` at the first pass (`crate::host::compile`, cs_5_1; NIS's
//! HLSL 5 path takes both compilers it may be, Microsoft's and Wine's
//! vkd3d-shader). NIS reads one texture and writes another; DLSS wrote the
//! title's output, so the output's first subresource is copied into a
//! texture of ours (made for its size and format, again when they change)
//! and NIS writes from that back into the output. The output stands in the
//! unordered access layout the title hands it in (`crate::dlss` `output`):
//! it is taken to the copy's layout and back around the copy, and NIS
//! writes it there. Our texture rests in the common layout, which holds
//! the shader's read, and is taken to the copy's layout and back around
//! the copy; those barriers order the copy after the previous pass's read
//! and before this one's. Root
//! signature, pipeline and the shader-visible heap of the two views are
//! ours; the title's next draw or dispatch sets its own again
//! (`crate::draw::State::after_foreign`, as after NGX).
//!
//! The mode follows the context's FFX_HDR. With it the upscaler's output
//! is linear and scene-referred (the title's tone mapping comes after it):
//! NIS's linear HDR mode, which sharpens the square root of the luminance
//! and scales the colour by the change, never below 0, and with no clamp
//! (its clamp, at 12.5, would cut the highlights the tone mapping has yet
//! to compress). Without it the input is in [0, 1], as FSR takes it: the
//! SDR mode, which adds the change to each channel, clamped to [0, 1].
//! Not known: where the title's unexposed values lie against the scale
//! NIS's linear mode is tuned for (1.0 is 80 nits, 12.5 is 1000); its edge
//! threshold and its luminance ramp are absolute, its correction relative.
//!
//! A failure (the compiler, the host's objects, a format the host cannot
//! sample or store) is said once and gives the pass up for the run: the
//! picture stays as DLSS made it.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// The strength asked for, 0 (off) to 1, as an `f32`'s bits.
static ASKED: AtomicU32 = AtomicU32::new(0);

/// Asks for a strength, 0 (off) to 1; taken at the next dispatch.
pub fn ask(strength: f64) {
    let s = if strength.is_finite() { strength.clamp(0.0, 1.0) as f32 } else { 0.0 };
    ASKED.store(s.to_bits(), Relaxed);
}

/// The strength asked for, 0 (off) to 1.
pub fn strength() -> f32 {
    f32::from_bits(ASKED.load(Relaxed))
}

const FIRST: [u32; 6] = [0; 6];

/// Why the pass was given up for the run.
static GIVEN_UP: OnceLock<String> = OnceLock::new();
/// The frame of the last DLSS evaluation ([`record`]; 0: none yet) and
/// whether it was HDR.
static LAST_DLSS: AtomicU64 = AtomicU64::new(0);
static HDR: AtomicBool = AtomicBool::new(false);
/// Passes recorded since the last report; copies of the output made since
/// the start.
static PASSES: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);

fn give_up(why: String) {
    if GIVEN_UP.set(why.clone()).is_ok() {
        tracing::warn!("sharpening: NVIDIA Image Scaling given up for the run; DLSS's picture is not sharpened: {why}");
    }
}

/// `NISConfig` (`NIS_Config.h`), the shader's constants in their order
/// (read by the shader alone, from the bytes).
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Config {
    detect_ratio: f32,
    detect_thres: f32,
    min_contrast_ratio: f32,
    ratio_norm: f32,
    contrast_boost: f32,
    eps: f32,
    sharp_start_y: f32,
    sharp_scale_y: f32,
    sharp_strength_min: f32,
    sharp_strength_scale: f32,
    sharp_limit_min: f32,
    sharp_limit_scale: f32,
    scale: [f32; 2],
    dst_norm: [f32; 2],
    src_norm: [f32; 2],
    input_viewport: [u32; 4],
    output_viewport: [u32; 4],
    reserved: [f32; 2],
}

/// The constants' 32-bit values.
const CONSTANTS: u32 = (size_of::<Config>() / 4) as u32;
const _: () = assert!(CONSTANTS == 28);

/// `NVSharpenUpdateConfig` (`NIS_Config.h`) for the whole of a `width` x
/// `height` texture, sharpness `sharpness`, linear HDR (`hdr`) or SDR.
fn config(sharpness: f32, width: u32, height: u32, hdr: bool) -> Config {
    let slider = sharpness.clamp(0.0, 1.0) - 0.5;
    // Different scales below and above the middle: 0 sharpens nothing, 1
    // not too much.
    let (max_scale, min_scale, limit_scale) = if slider >= 0.0 { (1.25, 1.25, 1.25) } else { (1.75, 1.0, 1.0) };
    let (detect_thres, min_contrast, max_contrast, start_y, end_y) =
        if hdr { (32.0 / 1024.0, 1.5, 5.0, 0.3, 0.5) } else { (64.0 / 1024.0, 2.0, 10.0, 0.45, 0.9) };
    let (strength_min, strength_max, limit_min, limit_max) = if hdr {
        (
            (0.4 + slider * min_scale * 1.1f32).max(0.0),
            2.2 + slider * max_scale * 1.8,
            (0.10 + slider * limit_scale * 0.28f32).max(0.06),
            0.6 + slider * limit_scale * 0.6,
        )
    } else {
        (
            (0.4 + slider * min_scale * 1.2f32).max(0.0),
            1.6 + slider * max_scale * 1.8,
            (0.14 + slider * limit_scale * 0.32f32).max(0.1),
            0.5 + slider * limit_scale * 0.6,
        )
    };
    let norm = [1.0 / width as f32, 1.0 / height as f32];
    Config {
        detect_ratio: 2.0 * 1127.0 / 1024.0,
        detect_thres,
        min_contrast_ratio: min_contrast,
        ratio_norm: 1.0 / (max_contrast - min_contrast),
        contrast_boost: 1.0,
        eps: 1.0 / 255.0,
        sharp_start_y: start_y,
        sharp_scale_y: 1.0 / (end_y - start_y),
        sharp_strength_min: strength_min,
        sharp_strength_scale: strength_max - strength_min,
        sharp_limit_min: limit_min,
        sharp_limit_scale: limit_max - limit_min,
        scale: [1.0, 1.0],
        dst_norm: norm,
        src_norm: norm,
        input_viewport: [0, 0, width, height],
        output_viewport: [0, 0, width, height],
        reserved: [0.0; 2],
    }
}

pub(crate) fn record(cmd: vesuvite_gpu_abi::CmdListHandle, output: vesuvite_gpu_abi::ImageId, hdr: bool) {
    use vesuvite_gpu_abi::{
        BarrierAccess, BarrierLayout, BarrierSync, DxgiFormat, ImageId, MemoryPool, ResourceDesc, SampleDesc,
        TextureBarrier, TextureCopyLocation,
    };
    static COPY: Mutex<Option<(ImageId, u32, u32, DxgiFormat)>> = Mutex::new(None);
    LAST_DLSS.store(crate::frame::current().max(1), Relaxed);
    HDR.store(hdr, Relaxed);
    let strength = strength();
    if strength <= 0.0 || GIVEN_UP.get().is_some() {
        return;
    }
    let Some(backend) = crate::backend::backend() else { return };
    let desc = backend.image_desc(output);
    if desc.dimension != 3 || desc.depth_or_array_size != 1 || desc.sample_desc.count != 1 {
        give_up(format!("the output is no plain 2D texture ({desc:?})"));
        return;
    }
    let (width, height) = (desc.width as u32, desc.height);
    let copy = {
        let mut guard = COPY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((img, w, h, fmt)) = *guard
            && (w, h, fmt) == (width, height, desc.format)
        {
            img
        } else {
            let copy_desc = ResourceDesc {
                dimension: 3,
                alignment: 0,
                width: desc.width,
                height: desc.height,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: desc.format,
                sample_desc: SampleDesc { count: 1, quality: 0 },
                layout: 0,
                flags: 0,
            };
            let made = match backend.create_image(MemoryPool::Sharpen, &copy_desc, BarrierLayout::COMMON.0, &[], None) {
                Ok(img) => img,
                Err(e) => {
                    give_up(format!("a copy of the output ({width}x{height}, format {}: {e})", desc.format.0));
                    return;
                }
            };
            MADE.fetch_add(1, Relaxed);
            *guard = Some((made, width, height, desc.format));
            made
        }
    };
    let constants = config(strength, width, height, hdr);
    const _: () = assert!(size_of::<Config>() == size_of::<[u32; 28]>());
    // SAFETY: Config is #[repr(C)] with 28 32-bit fields.
    let words: [u32; 28] = unsafe { std::mem::transmute(constants) };
    let pre = [
        TextureBarrier {
            sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
            access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::COPY_SOURCE.0],
            layout: [BarrierLayout::UNORDERED_ACCESS.0, BarrierLayout::COPY_SOURCE.0],
            image: output,
            sub: FIRST,
            discard: false,
        },
        TextureBarrier {
            sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COMMON.0, BarrierAccess::COPY_DEST.0],
            layout: [BarrierLayout::COMMON.0, BarrierLayout::COPY_DEST.0],
            image: copy,
            sub: FIRST,
            discard: false,
        },
    ];
    let post = [
        TextureBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COMPUTE_SHADING.0],
            access: [BarrierAccess::COPY_SOURCE.0, BarrierAccess::UNORDERED_ACCESS.0],
            layout: [BarrierLayout::COPY_SOURCE.0, BarrierLayout::UNORDERED_ACCESS.0],
            image: output,
            sub: FIRST,
            discard: false,
        },
        TextureBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COMPUTE_SHADING.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::SHADER_RESOURCE.0],
            layout: [BarrierLayout::COPY_DEST.0, BarrierLayout::COMMON.0],
            image: copy,
            sub: FIRST,
            discard: false,
        },
    ];
    backend.cmd_barrier(cmd, &[], &pre, &[]);
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::SubresourceIndex { image: copy, subresource: 0 },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex { image: output, subresource: 0 },
        None,
    );
    backend.cmd_barrier(cmd, &[], &post, &[]);
    if let Err(e) = backend.cmd_nis_sharpen(cmd, copy, output, desc.format, &words, width, height, hdr) {
        give_up(format!("NIS sharpen failed ({e})"));
        return;
    }
    PASSES.fetch_add(1, Relaxed);
}

/// For the settings menu: which sharpener runs, or why none.
pub fn status() -> String {
    if strength() <= 0.0 {
        return vesuvite_core::i18n::text("status.sharpen_off").to_owned();
    }
    if let Some(why) = GIVEN_UP.get() {
        return vesuvite_core::i18n::format("status.sharpen_nis_failed", &[why]);
    }
    match crate::dlss::upscaler() {
        crate::dlss::DLSS if LAST_DLSS.load(Relaxed) != 0 => {
            let mode = if HDR.load(Relaxed) {
                vesuvite_core::i18n::text("status.sharpen_mode_hdr")
            } else {
                "SDR"
            };
            vesuvite_core::i18n::format("status.sharpen_nis_mode", &[&mode])
        }
        crate::dlss::DLSS => vesuvite_core::i18n::text("status.sharpen_nis").to_owned(),
        crate::dlss::FSR => vesuvite_core::i18n::text("status.sharpen_fsr").to_owned(),
        _ => vesuvite_core::i18n::text("status.sharpen_title_unsupported").to_owned(),
    }
}

/// The report's line (diagnostics builds), once DLSS has evaluated.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if LAST_DLSS.load(Relaxed) == 0 {
        return;
    }
    tracing::debug!(
        "  sharpening (NIS on DLSS's picture) per frame: {:.2} passes; strength {:.2}; since the start {} copies of the \
         output made{}",
        PASSES.swap(0, Relaxed) as f64 / frames,
        strength(),
        MADE.load(Relaxed),
        GIVEN_UP.get().map_or(String::new(), |why| format!("; given up: {why}")),
    );
}

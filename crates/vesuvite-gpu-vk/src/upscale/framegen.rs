//! What NGX's frame generation is told: the `DLSSG.*` parameters of its creation and of one call.
//! Key names and units from NVIDIA's `nvsdk_ngx_defs_dlssg.h`, `nvsdk_ngx_helpers_dlssg_vk.h` and the DLSS-FG Programming Guide (github.com/NVIDIA/DLSS).
//! `DLSSG.RenderWidth/Height` and the order of the block after PengVIn, GPL-3.0 (`crates/pengvin-vk/src/vk/dlssg.rs`).

use super::*;

/// What one call reads and writes; it lives until the call returns, as NGX holds pointers to it.
pub(super) struct Pictures {
    pub(super) backbuffer: NgxResourceVk,
    pub(super) depth: NgxResourceVk,
    pub(super) motion_vectors: NgxResourceVk,
    pub(super) output: NgxResourceVk,
    pub(super) hudless: Option<NgxResourceVk>,
}

pub(super) fn set_create(map: &ParamMap, desc: &FrameGenCreateDesc) {
    let format = dxgi_to_vk_format(desc.color_format, false);
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", desc.width);
    map.set_u32(c"Height", desc.height);
    map.set_u32(c"DLSSG.Width", desc.width);
    map.set_u32(c"DLSSG.Height", desc.height);
    map.set_u32(c"DLSSG.BackbufferFormat", format.as_raw() as u32);
    map.set_u32(c"DLSSG.ColorBuffersHDR", u32::from(desc.hdr));
    map.set_u32(c"DLSSG.RenderWidth", desc.render_width);
    map.set_u32(c"DLSSG.RenderHeight", desc.render_height);
    map.set_u32(c"DLSSG.InternalWidth", desc.render_width);
    map.set_u32(c"DLSSG.InternalHeight", desc.render_height);
    map.set_u32(c"DLSSG.DynamicResolution", 0);
    map.set_i32(c"FreeMemOnReleaseFeature", 1);
}

/// Refuses what would make NGX read or write past a picture, or name a generated picture that is not asked for.
pub(super) fn check(desc: &FrameGenCreateDesc, eval: &FrameGenEvalDesc, pictures: &Pictures) -> BackendResult<()> {
    let bad = |why: String| Err(BackendError::InvalidArgument(format!("frame generation: {why}")));
    let (index, count) = (eval.generated_index, eval.generated_count);
    if count == 0 || count > desc.max_generated || index == 0 || index > count {
        return bad(format!("picture {index} of {count}, made for at most {}", desc.max_generated));
    }
    let output = [desc.width, desc.height];
    if [eval.width, eval.height] != output {
        return bad(format!("called for {}x{}, made for {}x{}", eval.width, eval.height, output[0], output[1]));
    }
    let used = [
        ("render size", eval.render_size, [desc.render_width, desc.render_height]),
        ("depth", eval.depth_size, pictures.depth.size()),
        ("motion vectors", eval.mv_size, pictures.motion_vectors.size()),
    ];
    for (what, [w, h], [most_w, most_h]) in used {
        if w == 0 || h == 0 || w > most_w || h > most_h {
            return bad(format!("{what} {w}x{h} of {most_w}x{most_h}"));
        }
    }
    let whole = [("backbuffer", Some(&pictures.backbuffer)), ("output", Some(&pictures.output)), ("hudless", pictures.hudless.as_ref())];
    for (what, picture) in whole {
        if let Some(size) = picture.map(NgxResourceVk::size).filter(|&size| size != output) {
            return bad(format!("{what} {}x{}, made for {}x{}", size[0], size[1], output[0], output[1]));
        }
    }
    Ok(())
}

/// Render pixels with y down, to NGX's "clip space jitter offset" with y up. The only place that converts the jitter.
fn jitter_in_clip_space(jitter: [f32; 2], render: [u32; 2]) -> [f32; 2] {
    [2.0 * jitter[0] / render[0].max(1) as f32, -2.0 * jitter[1] / render[1].max(1) as f32]
}

/// `eval` and `pictures` must outlive NGX's call: the map keeps pointers into both.
pub(super) fn set_evaluate(map: &ParamMap, desc: &FrameGenCreateDesc, eval: &FrameGenEvalDesc, pictures: &Pictures) {
    let picture = |name: &CStr, resource: Option<&NgxResourceVk>| {
        map.set_ptr(name, resource.map_or(std::ptr::null(), |r| std::ptr::from_ref(r).cast()));
    };
    picture(c"DLSSG.Backbuffer", Some(&pictures.backbuffer));
    picture(c"DLSSG.MVecs", Some(&pictures.motion_vectors));
    picture(c"DLSSG.Depth", Some(&pictures.depth));
    picture(c"DLSSG.HUDLess", pictures.hudless.as_ref());
    picture(c"DLSSG.UI", None);
    picture(c"DLSSG.UIAlpha", None);
    picture(c"DLSSG.BidirectionalDistortionField", None);
    picture(c"DLSSG.OutputInterpolated", Some(&pictures.output));
    picture(c"DLSSG.OutputReal", None);
    picture(c"DLSSG.OutputDisableInterpolation", None);
    map.set_u32(c"DLSSG.MultiFrameCount", eval.generated_count);
    map.set_u32(c"DLSSG.MultiFrameIndex", eval.generated_index);

    let m = &eval.matrices;
    for (name, matrix) in [
        (c"DLSSG.CameraViewToClip", &m.view_to_clip),
        (c"DLSSG.ClipToCameraView", &m.clip_to_view),
        (c"DLSSG.ClipToLensClip", &m.clip_to_lens_clip),
        (c"DLSSG.ClipToPrevClip", &m.clip_to_prev_clip),
        (c"DLSSG.PrevClipToClip", &m.prev_clip_to_clip),
    ] {
        map.set_ptr(name, matrix.as_ptr().cast());
    }

    let jitter = jitter_in_clip_space(eval.jitter, eval.render_size);
    map.set_f32(c"DLSSG.JitterOffsetX", jitter[0]);
    map.set_f32(c"DLSSG.JitterOffsetY", jitter[1]);
    // Pixels of the motion picture, as the guide says; the "[-1,1] range" of NVIDIA's header is wrong on 310.9.16 (`framegen_takes_vectors_in_pixels_of_their_picture`).
    map.set_f32(c"DLSSG.MvecScaleX", eval.mv_scale[0]);
    map.set_f32(c"DLSSG.MvecScaleY", eval.mv_scale[1]);
    map.set_f32(c"DLSSG.CameraPinholeOffsetX", 0.0);
    map.set_f32(c"DLSSG.CameraPinholeOffsetY", 0.0);
    for (names, vector) in [
        ([c"DLSSG.CameraPosX", c"DLSSG.CameraPosY", c"DLSSG.CameraPosZ"], eval.camera_pos),
        ([c"DLSSG.CameraUpX", c"DLSSG.CameraUpY", c"DLSSG.CameraUpZ"], eval.camera_up),
        ([c"DLSSG.CameraRightX", c"DLSSG.CameraRightY", c"DLSSG.CameraRightZ"], eval.camera_right),
        ([c"DLSSG.CameraFwdX", c"DLSSG.CameraFwdY", c"DLSSG.CameraFwdZ"], eval.camera_fwd),
    ] {
        for (name, value) in names.into_iter().zip(vector) {
            map.set_f32(name, value);
        }
    }
    map.set_f32(c"DLSSG.CameraNear", eval.camera_near);
    map.set_f32(c"DLSSG.CameraFar", eval.camera_far);
    map.set_f32(c"DLSSG.CameraFOV", eval.camera_fov);
    map.set_f32(c"DLSSG.CameraAspectRatio", eval.camera_aspect);
    map.set_u32(c"DLSSG.ColorBuffersHDR", u32::from(desc.hdr));
    map.set_u32(c"DLSSG.DepthInverted", u32::from(desc.depth_inverted));
    map.set_u32(c"DLSSG.CameraMotionIncluded", 1);
    map.set_u32(c"DLSSG.Reset", u32::from(eval.reset));
    map.set_u32(c"DLSSG.NotRenderingGameFrames", 0);
    map.set_u32(c"DLSSG.OrthoProjection", 0);
    map.set_u32(c"DLSSG.MvecDilated", 0);
    map.set_u32(c"DLSSG.MvecJittered", u32::from(eval.mv_jittered));
    map.set_u32(c"DLSSG.MenuDetectionEnabled", 0);

    let output = [eval.width, eval.height];
    let hudless = if pictures.hudless.is_some() { output } else { [0; 2] };
    for ([x, y, width, height], size) in [
        ([c"DLSSG.MVecsSubrectBaseX", c"DLSSG.MVecsSubrectBaseY", c"DLSSG.MVecsSubrectWidth", c"DLSSG.MVecsSubrectHeight"], eval.mv_size),
        ([c"DLSSG.DepthSubrectBaseX", c"DLSSG.DepthSubrectBaseY", c"DLSSG.DepthSubrectWidth", c"DLSSG.DepthSubrectHeight"], eval.depth_size),
        ([c"DLSSG.HUDLessSubrectBaseX", c"DLSSG.HUDLessSubrectBaseY", c"DLSSG.HUDLessSubrectWidth", c"DLSSG.HUDLessSubrectHeight"], hudless),
        ([c"DLSSG.InputBackbufferSubrectBaseX", c"DLSSG.InputBackbufferSubrectBaseY", c"DLSSG.InputBackbufferSubrectWidth", c"DLSSG.InputBackbufferSubrectHeight"], output),
        ([c"DLSSG.OutputInterpolatedSubrectBaseX", c"DLSSG.OutputInterpolatedSubrectBaseY", c"DLSSG.OutputInterpolatedSubrectWidth", c"DLSSG.OutputInterpolatedSubrectHeight"], output),
    ] {
        map.set_u32(x, 0);
        map.set_u32(y, 0);
        map.set_u32(width, size[0]);
        map.set_u32(height, size[1]);
    }
}

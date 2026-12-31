// This file is part of the FidelityFX SDK.
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files(the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and /or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions :
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

//! What one frame of FSR 3.1.4 does, without Vulkan: constants, clears, groups and pictures.
//! A port of `fsr3upscalerDispatch` (`ffx_fsr3upscaler.cpp`), `ffxSpdSetup` (`ffx_spd.h`) and `FsrRcasCon` (`ffx_fsr1.h`) of the FidelityFX SDK 1.1.4.

use vesuvite_gpu_abi::{UpscalerCamera, UpscalerCreateDesc, UpscalerEvalDesc};

/// `cbFSR3Upscaler`, in the order of AMD's `Fsr3UpscalerConstants`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Constants {
    pub render_size: [i32; 2],
    pub previous_frame_render_size: [i32; 2],
    pub upscale_size: [i32; 2],
    pub previous_frame_upscale_size: [i32; 2],
    pub max_render_size: [i32; 2],
    pub max_upscale_size: [i32; 2],
    pub device_to_view_depth: [f32; 4],
    pub jitter_offset: [f32; 2],
    pub previous_frame_jitter_offset: [f32; 2],
    pub motion_vector_scale: [f32; 2],
    pub downscale_factor: [f32; 2],
    /// Stays 0: only jittered vectors use it, and those are refused.
    pub motion_vector_jitter_cancellation: [f32; 2],
    pub tan_half_fov: f32,
    pub jitter_phase_count: f32,
    pub delta_time: f32,
    pub delta_pre_exposure: f32,
    pub view_space_to_meters_factor: f32,
    pub frame_index: f32,
    pub velocity_factor: f32,
    pub reactiveness_scale: f32,
    pub shading_change_scale: f32,
    pub accumulation_added_per_frame: f32,
    pub min_disocclusion_accumulation: f32,
}

/// `cbSPD`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct SpdConstants {
    pub mips: u32,
    pub num_work_groups: u32,
    pub work_group_offset: [u32; 2],
    pub render_size: [u32; 2],
}

/// `cbRCAS`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct RcasConstants {
    pub rcas_config: [u32; 4],
}

const _: () = assert!(size_of::<Constants>() == 148);
const _: () = assert!(size_of::<SpdConstants>() == 24);
const _: () = assert!(size_of::<RcasConstants>() == 16);

/// One of two pictures that change places every frame.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Of2 {
    One,
    Two,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Picture {
    Accumulation(Of2),
    Luma(Of2),
    LumaHistory(Of2),
    Upscaled(Of2),
    NewLocks,
    FrameInfo,
    /// One picture with two uses, as in AMD's code.
    FarthestDepthOrLumaInstability,
    ShadingChange,
    SpdMips,
    FarthestDepthMip1,
    DilatedReactiveMasks,
    DilatedMotionVectors,
    DilatedDepth,
    ReconstructedPreviousDepth,
    SpdCounter,
    ZeroMask,
    ZeroExposure,
    TitleColor,
    TitleDepth,
    TitleMotionVectors,
    TitleExposure,
    TitleReactiveMask,
    TitleTransparencyMask,
    TitleOutput,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Bound {
    pub picture: Picture,
    /// The one level a storage view shows; `None` is the whole picture.
    pub mip: Option<u32>,
}

/// All levels of the picture get it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ClearValue {
    Float([f32; 4]),
    Uint([u32; 4]),
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Clear {
    pub picture: Picture,
    pub value: ClearValue,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Pass {
    PrepareInputs,
    LumaPyramid,
    ShadingChangePyramid,
    ShadingChange,
    PrepareReactivity,
    LumaInstability,
    Accumulate,
    AccumulateSharp,
    Rcas,
}

/// Which of the title's numbers could not be used and have another in their place. The caller counts and says it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Replaced {
    /// Planes, field of view or metres.
    pub camera: bool,
    /// Counts as 0, 0.
    pub jitter: bool,
    /// Counts as 1.
    pub pre_exposure: bool,
    /// Counts as 0; the one that needs no reset.
    pub frame_time: bool,
}

impl Replaced {
    fn resets(self) -> bool {
        self.camera || self.jitter || self.pre_exposure
    }
}

/// Everything one dispatch of the title records.
#[derive(Clone, PartialEq, Debug)]
pub struct Frame {
    pub constants: Constants,
    pub spd: SpdConstants,
    /// Read by [`Pass::Rcas`] alone.
    pub rcas: RcasConstants,
    /// Each picture at most once, so they need no barrier among themselves.
    pub clears: Vec<Clear>,
    /// In order, each with its groups in x and y.
    pub passes: Vec<(Pass, [u32; 2])>,
    /// No history was used: asked for, the first frame, or [`Replaced::resets`].
    pub reset: bool,
    pub replaced: Replaced,
    odd: bool,
    exposure: Picture,
    reactive: Picture,
    transparency: Picture,
}

/// Nothing is recorded and the history stays as it was; the caller makes the next dispatch a reset.
#[derive(Clone, Copy, PartialEq, Debug, thiserror::Error)]
pub enum Refused {
    #[error("FSR has no shaders for a context {0}")]
    Form(&'static str),
    #[error("FSR needs a largest render size of 64 on its longer side, not {0:?}")]
    TooSmall([u32; 2]),
    #[error("render size {size:?} is not within 1x1 and the context's {max:?}")]
    RenderSize { size: [u32; 2], max: [u32; 2] },
    #[error("output size {0:?} has a side of 0")]
    OutputSize([u32; 2]),
    #[error("motion vector scale {0:?} is not finite")]
    MotionVectorScale([f32; 2]),
    #[error("sharpness {0} is not within 0 and 1")]
    Sharpness(f32),
}

/// The SPD picture is half the render size and needs 6 levels.
const MIN_LONGER_SIDE: u32 = 64;

const SUBSTITUTE_CAMERA: UpscalerCamera =
    UpscalerCamera { near: 0.1, far: 1000.0, fov: 1.0, metres: 1.0 };

/// What one frame hands to the next. The default is a context that never ran.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct History {
    constants: Constants,
    /// 0 before the first frame.
    pre_exposure: f32,
    ran: bool,
    odd: bool,
}

/// Whether the shaders built and the pictures' sizes fit such a context at all.
pub fn check_context(create: &UpscalerCreateDesc) -> Result<(), Refused> {
    let form = |wrong: bool, what| if wrong { Err(Refused::Form(what)) } else { Ok(()) };
    form(!create.hdr, "without HDR colour (flag 0x01 missing)")?;
    form(create.mv_at_output, "with motion vectors of the output's size (flag 0x02)")?;
    form(create.mv_jittered, "with jittered motion vectors (flag 0x04)")?;
    form(!create.depth_inverted, "without inverted depth (flag 0x08 missing)")?;
    let max = [create.render_width, create.render_height];
    if max[0].max(max[1]) < MIN_LONGER_SIDE {
        return Err(Refused::TooSmall(max));
    }
    Ok(())
}

impl History {
    /// The next frame and the history behind it. This one stays, for a frame that is not recorded in the end.
    pub fn next(
        &self,
        create: &UpscalerCreateDesc,
        eval: &UpscalerEvalDesc,
    ) -> Result<(History, Frame), Refused> {
        check_context(create)?;
        let render = eval.render_size;
        let max_render = [create.render_width, create.render_height];
        // Another output size is another context, so the largest is the one used; the title's 0x0 is resolved before.
        let output = [create.output_width, create.output_height];
        if !within(render, max_render) {
            return Err(Refused::RenderSize { size: render, max: max_render });
        }
        if output.contains(&0) {
            return Err(Refused::OutputSize(output));
        }
        if !eval.mv_scale.iter().all(|v| v.is_finite()) {
            return Err(Refused::MotionVectorScale(eval.mv_scale));
        }
        if !(0.0..=1.0).contains(&eval.sharpness) {
            return Err(Refused::Sharpness(eval.sharpness));
        }

        let replaced = Replaced {
            camera: !usable(&eval.camera),
            jitter: !eval.jitter.iter().all(|v| v.is_finite()),
            pre_exposure: !eval.pre_exposure.is_finite() || eval.pre_exposure < 0.0,
            frame_time: !eval.frame_ms.is_finite(),
        };
        let camera = if replaced.camera { SUBSTITUTE_CAMERA } else { eval.camera };
        let jitter = if replaced.jitter { [0.0; 2] } else { eval.jitter };
        let frame_ms = if replaced.frame_time { 0.0 } else { eval.frame_ms };
        let pre_exposure = if replaced.pre_exposure || eval.pre_exposure == 0.0 {
            1.0
        } else {
            eval.pre_exposure
        };
        let reset = eval.reset || !self.ran || replaced.resets();

        let before = &self.constants;
        let phases = jitter_phase_count(render[0], output[0]);
        let aspect = render[0] as f32 / render[1] as f32;
        let constants = Constants {
            render_size: signed(render),
            previous_frame_render_size: before.render_size,
            upscale_size: signed(output),
            previous_frame_upscale_size: before.upscale_size,
            max_render_size: signed(max_render),
            max_upscale_size: signed(output),
            device_to_view_depth: device_to_view_depth(&camera, create.depth_infinite, aspect),
            jitter_offset: jitter,
            previous_frame_jitter_offset: before.jitter_offset,
            motion_vector_scale: [0, 1].map(|i| eval.mv_scale[i] / render[i] as f32),
            downscale_factor: [0, 1].map(|i| render[i] as f32 / output[i] as f32),
            motion_vector_jitter_cancellation: [0.0; 2],
            tan_half_fov: tan_half_fov(camera.fov, aspect),
            jitter_phase_count: if reset || before.jitter_phase_count == 0.0 {
                phases as f32
            } else {
                match (phases as f32 - before.jitter_phase_count) as i32 {
                    1.. => before.jitter_phase_count + 1.0,
                    0 => before.jitter_phase_count,
                    _ => before.jitter_phase_count - 1.0,
                }
            },
            delta_time: (frame_ms / 1000.0).clamp(0.0, 1.0),
            delta_pre_exposure: if self.pre_exposure > 0.0 {
                pre_exposure / self.pre_exposure
            } else {
                1.0
            },
            view_space_to_meters_factor: if camera.metres > 0.0 { camera.metres } else { 1.0 },
            frame_index: if reset { 0.0 } else { before.frame_index + 1.0 },
            velocity_factor: 1.0,
            reactiveness_scale: 1.0,
            shading_change_scale: 1.0,
            accumulation_added_per_frame: 1.0 / 3.0,
            min_disocclusion_accumulation: -1.0 / 3.0,
        };

        let sharpen = eval.sharpness > 0.0;
        let given = |image: bool, title, zero| if image { title } else { zero };
        let frame = Frame {
            constants,
            spd: spd_constants(render),
            rcas: rcas_constants(eval.sharpness),
            clears: clears(!self.ran, reset, self.odd),
            passes: passes(render, output, sharpen),
            reset,
            replaced,
            odd: self.odd,
            exposure: if create.auto_exposure {
                Picture::FrameInfo
            } else {
                given(eval.exposure.is_some(), Picture::TitleExposure, Picture::ZeroExposure)
            },
            reactive: given(
                eval.reactive.is_some(),
                Picture::TitleReactiveMask,
                Picture::ZeroMask,
            ),
            transparency: given(
                eval.transparency.is_some(),
                Picture::TitleTransparencyMask,
                Picture::ZeroMask,
            ),
        };
        let history = History { constants, pre_exposure, ran: true, odd: !self.odd };
        Ok((history, frame))
    }
}

impl Frame {
    /// What stands behind a name of the shaders in this frame, the same in every pass; `None` for a name no pass has.
    pub fn bound(&self, name: &str) -> Option<Bound> {
        let (read, written) = if self.odd { (Of2::Two, Of2::One) } else { (Of2::One, Of2::Two) };
        let mip = |level| Some(Bound { picture: Picture::SpdMips, mip: Some(level) });
        let picture = match name {
            "r_input_color_jittered" => Picture::TitleColor,
            "r_input_depth" => Picture::TitleDepth,
            "r_input_motion_vectors" => Picture::TitleMotionVectors,
            "r_input_exposure" => self.exposure,
            "r_reactive_mask" => self.reactive,
            "r_transparency_and_composition_mask" => self.transparency,
            "rw_upscaled_output" => Picture::TitleOutput,
            "r_accumulation" => Picture::Accumulation(read),
            "rw_accumulation" => Picture::Accumulation(written),
            "r_internal_upscaled_color" => Picture::Upscaled(read),
            "rw_internal_upscaled_color" | "r_rcas_input" => Picture::Upscaled(written),
            "r_luma_history" => Picture::LumaHistory(read),
            "rw_luma_history" => Picture::LumaHistory(written),
            "r_current_luma" | "rw_current_luma" => Picture::Luma(read),
            "r_previous_luma" => Picture::Luma(written),
            "r_farthest_depth" | "rw_farthest_depth" | "r_luma_instability"
            | "rw_luma_instability" => Picture::FarthestDepthOrLumaInstability,
            "r_farthest_depth_mip1" | "rw_farthest_depth_mip1" => Picture::FarthestDepthMip1,
            "r_dilated_motion_vectors" | "rw_dilated_motion_vectors" => {
                Picture::DilatedMotionVectors
            }
            "r_dilated_depth" | "rw_dilated_depth" => Picture::DilatedDepth,
            "r_dilated_reactive_masks" | "rw_dilated_reactive_masks" => {
                Picture::DilatedReactiveMasks
            }
            "r_reconstructed_previous_nearest_depth"
            | "rw_reconstructed_previous_nearest_depth" => Picture::ReconstructedPreviousDepth,
            "r_shading_change" | "rw_shading_change" => Picture::ShadingChange,
            "rw_new_locks" => Picture::NewLocks,
            "rw_frame_info" => Picture::FrameInfo,
            "rw_spd_global_atomic" => Picture::SpdCounter,
            "r_spd_mips" => Picture::SpdMips,
            "rw_spd_mip0" => return mip(0),
            "rw_spd_mip1" => return mip(1),
            "rw_spd_mip2" => return mip(2),
            "rw_spd_mip3" => return mip(3),
            "rw_spd_mip4" => return mip(4),
            "rw_spd_mip5" => return mip(5),
            _ => return None,
        };
        Some(Bound { picture, mip: None })
    }
}

fn within(size: [u32; 2], max: [u32; 2]) -> bool {
    (0..2).all(|i| (1..=max[i]).contains(&size[i]))
}

fn signed(size: [u32; 2]) -> [i32; 2] {
    size.map(|v| v as i32)
}

fn usable(camera: &UpscalerCamera) -> bool {
    let plane = |v: f32| v.is_finite() && v > 0.0;
    plane(camera.near)
        && plane(camera.far)
        && camera.near != camera.far
        && camera.fov > 0.0
        && camera.fov < std::f32::consts::PI
        && camera.metres.is_finite()
}

/// `setupDeviceDepthToViewSpaceDepthParams` for inverted depth, the one kind that is not refused.
fn device_to_view_depth(camera: &UpscalerCamera, infinite: bool, aspect: f32) -> [f32; 4] {
    let near = camera.near.min(camera.far);
    let far = camera.near.max(camera.far);
    let q = near / (far - near);
    let (c, e) = if infinite { (f32::EPSILON, near) } else { (q, q * far) };
    let cot = (0.5 * camera.fov).cos() / (0.5 * camera.fov).sin();
    [-c, e, 1.0 / (cot / aspect), 1.0 / cot]
}

/// Half of the horizontal angle. AMD's `tan` and `atan` here are C's, in 64 bits; its `tanf` is not.
fn tan_half_fov(vertical: f32, aspect: f32) -> f32 {
    let horizontal = (f64::from(vertical / 2.0).tan() * f64::from(aspect)).atan() * 2.0;
    (horizontal as f32 * 0.5).tan()
}

/// `ffxFsr3UpscalerGetJitterPhaseCount`, whose `pow` is C's, in 64 bits.
fn jitter_phase_count(render_width: u32, output_width: u32) -> i32 {
    let ratio = f64::from(output_width as f32 / render_width as f32);
    (8.0 * (ratio * ratio)) as i32
}

fn spd_groups(render: [u32; 2]) -> [u32; 2] {
    render.map(|v| v.div_ceil(64))
}

fn spd_constants(render: [u32; 2]) -> SpdConstants {
    let groups = spd_groups(render);
    SpdConstants {
        mips: render[0].max(render[1]).ilog2().min(12),
        num_work_groups: groups[0] * groups[1],
        work_group_offset: [0; 2],
        render_size: render,
    }
}

/// `FsrRcasCon`, whose `exp2` is C's, in 64 bits. `sharpness` within 0 and 1 gives 0.25 to 1, always a normal half.
fn rcas_constants(sharpness: f32) -> RcasConstants {
    let stops = -2.0 * sharpness + 2.0;
    let linear = f64::from(-stops).exp2() as f32;
    let half = (linear.to_bits() >> 13) - ((127 - 15) << 10);
    RcasConstants { rcas_config: [linear.to_bits(), half | (half << 16), 0, 0] }
}

fn clears(first: bool, reset: bool, odd: bool) -> Vec<Clear> {
    let float = |picture, value| Clear { picture, value: ClearValue::Float(value) };
    let uint = |picture| Clear { picture, value: ClearValue::Uint([0; 4]) };
    let mut out = Vec::with_capacity(8);
    if first {
        out.extend(
            [
                Picture::Accumulation(Of2::One),
                Picture::Accumulation(Of2::Two),
                Picture::Luma(Of2::One),
                Picture::Luma(Of2::Two),
            ]
            .map(|picture| float(picture, [0.0; 4])),
        );
    } else if reset {
        let read = if odd { Of2::Two } else { Of2::One };
        out.push(float(Picture::Accumulation(read), [0.0; 4]));
    }
    if reset {
        out.push(float(Picture::FrameInfo, [-1.0, 1.0, 0.0, 0.0]));
    }
    out.push(float(Picture::SpdMips, [0.0; 4]));
    out.push(uint(Picture::SpdCounter));
    // The bits of 0.0, the far end of inverted depth.
    out.push(uint(Picture::ReconstructedPreviousDepth));
    out
}

fn passes(render: [u32; 2], output: [u32; 2], sharpen: bool) -> Vec<(Pass, [u32; 2])> {
    let eighth = |size: [u32; 2]| size.map(|v| v.div_ceil(8));
    let mut out = vec![
        (Pass::PrepareInputs, eighth(render)),
        (Pass::LumaPyramid, spd_groups(render)),
        (Pass::ShadingChangePyramid, spd_groups(render)),
        (Pass::ShadingChange, eighth(render.map(|v| v / 2))),
        (Pass::PrepareReactivity, eighth(render)),
        (Pass::LumaInstability, eighth(render)),
    ];
    if sharpen {
        out.push((Pass::AccumulateSharp, eighth(output)));
        out.push((Pass::Rcas, output.map(|v| v.div_ceil(16))));
    } else {
        out.push((Pass::Accumulate, eighth(output)));
    }
    out
}

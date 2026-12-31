//! What one frame of the title tells the generator: which feature it needs, and one call of it.

use super::*;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Made {
    pub(super) generator: Generator,
    /// All the backend is told when it makes one.
    pub(super) desc: vesuvite_gpu_abi::FrameGenCreateDesc,
}

impl Made {
    /// Whether a feature made with this does what `wanted` asks: the same in all but the render size, of which it may have been made for more.
    pub(super) fn serves(&self, wanted: &Made) -> bool {
        let (ours, asked) = (self.desc, wanted.desc);
        let alike = Made { generator: self.generator, desc: vesuvite_gpu_abi::FrameGenCreateDesc { render_width: asked.render_width, render_height: asked.render_height, ..ours } };
        alike == *wanted && ours.render_width >= asked.render_width && ours.render_height >= asked.render_height
    }
}

/// A feature is made for the whole depth picture, the most the title renders into it: another part of it filled makes no other feature.
pub(super) fn made_with(generator: Generator, inputs: &Inputs, size: [u32; 2], format: vesuvite_gpu_abi::DxgiFormat, hdr: bool, most: u32) -> Made {
    let [depth, vectors] = inputs.copies.made_for;
    let desc = vesuvite_gpu_abi::FrameGenCreateDesc {
        width: size[0],
        height: size[1],
        render_width: (depth.width as u32).max(inputs.render[0]),
        render_height: depth.height.max(inputs.render[1]),
        color_format: format,
        depth_format: depth.format,
        mv_format: vectors.format,
        hdr,
        depth_inverted: inputs.depth_inverted,
        max_generated: most,
    };
    Made { generator, desc }
}

/// Whether a picture may be made from the frame before: a feature made now has not seen it.
pub(super) fn goes_on(anew: bool, reset: bool, feature_there: bool) -> bool {
    !anew && !reset && feature_there
}

/// What one call of the backend differs in from the others of its frame.
pub(super) struct Call {
    pub(super) backbuffer: vesuvite_gpu_abi::ImageId,
    pub(super) hudless: Option<vesuvite_gpu_abi::ImageId>,
    pub(super) output: vesuvite_gpu_abi::ImageId,
    pub(super) size: [u32; 2],
    pub(super) index: u32,
    pub(super) count: u32,
    pub(super) reset: bool,
    pub(super) frame_index: u64,
}

/// The motion vectors' scale as the backend is told it: 0 is the title's word for none.
pub(super) fn scale_told(inputs: &Inputs) -> [f32; 2] {
    inputs.vectors_scale.map(|v| if v == 0.0 { 1.0 } else { v })
}

pub(super) fn told(view: &View, inputs: &Inputs, matrices: vesuvite_gpu_abi::FrameGenMatrices, of: &Call) -> vesuvite_gpu_abi::FrameGenEvalDesc {
    let [right, up, forward, position] = view.axes();
    vesuvite_gpu_abi::FrameGenEvalDesc {
        backbuffer: of.backbuffer,
        hudless: of.hudless,
        depth: inputs.copies.depth,
        motion_vectors: inputs.copies.vectors,
        output: of.output,
        width: of.size[0],
        height: of.size[1],
        render_size: inputs.render,
        depth_size: inputs.render,
        mv_size: inputs.vectors_size,
        jitter: inputs.jitter,
        mv_scale: scale_told(inputs),
        mv_jittered: inputs.vectors_jittered,
        camera_pos: position,
        camera_up: up,
        camera_right: right,
        camera_fwd: forward,
        camera_near: view.near,
        camera_far: view.far,
        camera_fov: view.fov,
        camera_aspect: view.aspect,
        matrices,
        generated_index: of.index,
        generated_count: of.count,
        reset: of.reset,
        frame_index: of.frame_index,
    }
}

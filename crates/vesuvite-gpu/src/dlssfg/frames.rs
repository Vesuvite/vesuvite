use super::*;

#[derive(Clone, Copy)]
pub(super) struct View {
    /// Rows right, up, back and position, in the world: the title looks down the negative third axis.
    pub(super) to_world: M4,
    /// Without the frame's jitter, which the title's record does not have either.
    pub(super) to_clip: M4,
    pub(super) from_clip: M4,
    pub(super) near: f32,
    pub(super) far: f32,
    pub(super) fov: f32,
    pub(super) aspect: f32,
}

impl View {
    pub(super) fn of(camera: &Camera, inputs: &Inputs) -> Option<View> {
        let m = camera.matrix;
        let axis = |i: usize| [f64::from(m[i][0]), f64::from(m[i][1]), f64::from(m[i][2])];
        let (right, up, back, at) = (axis(0), axis(1), axis(2), axis(3));
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let all = [right, up, back, at];
        if !all.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let unit = |a: [f64; 3]| (dot(a, a) - 1.0).abs() < 0.02;
        let square = |a: [f64; 3], b: [f64; 3]| dot(a, b).abs() < 0.02;
        if !(unit(right) && unit(up) && unit(back) && square(right, up) && square(up, back) && square(back, right)) {
            return None;
        }
        let (near, far) = (f64::from(camera.near.min(camera.far)), f64::from(camera.near.max(camera.far)));
        let fov = f64::from(camera.fov_degrees).to_radians();
        let aspect = f64::from(camera.aspect);
        if !(near > 0.0 && far > near && far.is_finite() && fov > 0.01 && fov < 3.1 && aspect > 0.1 && aspect < 10.0) {
            return None;
        }
        let (least, most) = (f64::from(inputs.planes[0].min(inputs.planes[1])), f64::from(inputs.planes[0].max(inputs.planes[1])));
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(b.abs());
        if !(close(near, least) && close(far, most) && close(fov, f64::from(inputs.fov))) {
            return None;
        }
        let to_world = [
            [right[0], right[1], right[2], 0.0],
            [up[0], up[1], up[2], 0.0],
            [back[0], back[1], back[2], 0.0],
            [at[0], at[1], at[2], 1.0],
        ];
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * aspect), 1.0 / (fov / 2.0).tan());
        // Depth is 1 at the near plane and 0 at the far one if inverted, else the other way round.
        let (a, b) = if inputs.depth_inverted {
            (near / (far - near), near * far / (far - near))
        } else {
            (far / (near - far), near * far / (near - far))
        };
        let to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        let from_clip = [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]];
        Some(View { to_world, to_clip, from_clip, near: near as f32, far: far as f32, fov: fov as f32, aspect: aspect as f32 })
    }

    /// This camera's space to that of `other`. The positions are subtracted first: they are thousands of metres, their difference centimetres.
    fn to_view_of(&self, other: &View) -> Option<M4> {
        let world_to_other = inverse3(&other.to_world)?;
        let mut from_here = self.to_world;
        for (at, there) in from_here[3].iter_mut().zip(other.to_world[3]).take(3) {
            *at -= there;
        }
        Some(mul(&from_here, &world_to_other))
    }

    fn clip_to_clip_of(&self, other: &View) -> Option<M4> {
        Some(mul(&mul(&self.from_clip, &self.to_view_of(other)?), &other.to_clip))
    }

    /// What NGX is told of this frame's camera and that of the frame before. With no frame before (a reset, for which NGX reads no earlier frame) nothing has moved.
    pub(super) fn matrices(&self, earlier: Option<&View>) -> Option<vesuvite_gpu_abi::FrameGenMatrices> {
        let earlier = earlier.unwrap_or(self);
        let made = vesuvite_gpu_abi::FrameGenMatrices {
            view_to_clip: single(&self.to_clip),
            clip_to_view: single(&self.from_clip),
            clip_to_lens_clip: single(&IDENTITY),
            clip_to_prev_clip: single(&self.clip_to_clip_of(earlier)?),
            prev_clip_to_clip: single(&earlier.clip_to_clip_of(self)?),
        };
        let all = [&made.view_to_clip, &made.clip_to_view, &made.clip_to_prev_clip, &made.prev_clip_to_clip];
        all.into_iter().flatten().flatten().all(|v| v.is_finite()).then_some(made)
    }

    /// Whether the title cut from `earlier` to this camera: it jumped, or looks where the frame before showed nothing.
    pub(super) fn cut_from(&self, earlier: &View) -> bool {
        /// Metres in one frame; at 30 frames a second 3,240 km/h.
        const MOST_STEP: f64 = 30.0;
        let Some(moved) = self.to_view_of(earlier) else { return true };
        let step = moved[3][..3].iter().map(|v| v * v).sum::<f64>().sqrt();
        let [x, y, z] = [-moved[2][0], -moved[2][1], -moved[2][2]];
        let shown = z < 0.0 && x.abs() * earlier.to_clip[0][0] <= -z && y.abs() * earlier.to_clip[1][1] <= -z;
        step > MOST_STEP || !shown
    }

    pub(super) fn axes(&self) -> [[f32; 3]; 4] {
        let row = |i: usize, sign: f64| [0, 1, 2].map(|j| (self.to_world[i][j] * sign) as f32);
        [row(0, 1.0), row(1, 1.0), row(2, -1.0), row(3, 1.0)]
    }
}

const IDENTITY: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

fn mul(a: &M4, b: &M4) -> M4 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..4).map(|k| a[i][k] * b[k][j]).sum()))
}

fn single(m: &M4) -> [[f32; 4]; 4] {
    m.map(|row| row.map(|v| v as f32))
}

/// The inverse of the upper three rows and columns: the title's axes are of length one only to a few digits.
fn inverse3(m: &M4) -> Option<M4> {
    let cross = |a: &[f64; 4], b: &[f64; 4]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let columns = [cross(&m[1], &m[2]), cross(&m[2], &m[0]), cross(&m[0], &m[1])];
    let det: f64 = (0..3).map(|i| m[0][i] * columns[0][i]).sum();
    if det.abs() < 1e-6 {
        return None;
    }
    let mut out = IDENTITY;
    for (j, column) in columns.iter().enumerate() {
        for (i, v) in column.iter().enumerate() {
            out[i][j] = v / det;
        }
    }
    Some(out)
}

/// The motion vector, in pixels of a picture of `size` with y down, that the camera alone gives the still thing at `depth` seen at pixel `at`: where it was, less where it is.
/// The title's vector times its scale must be this one wherever nothing but the camera moves.
pub(super) fn vector_of_camera(m: &vesuvite_gpu_abi::FrameGenMatrices, at: [f64; 2], depth: f32, size: [u32; 2]) -> Option<[f64; 2]> {
    let size = size.map(f64::from);
    let clip = [2.0 * at[0] / size[0] - 1.0, 1.0 - 2.0 * at[1] / size[1], f64::from(depth), 1.0];
    let to = |j: usize| (0..4).map(|k| clip[k] * f64::from(m.clip_to_prev_clip[k][j])).sum::<f64>();
    let (x, y, w) = (to(0), to(1), to(3));
    (w > 0.0).then(|| [(x / w + 1.0) / 2.0 * size[0] - at[0], (1.0 - y / w) / 2.0 * size[1] - at[1]])
}

pub(super) struct OwnList {
    pub(super) list: vesuvite_gpu_abi::CmdListHandle,
    /// The value of our fence behind it.
    pub(super) sent: u64,
}

impl Drop for OwnList {
    fn drop(&mut self) {
        if let Some(backend) = crate::backend::backend() {
            backend.destroy_cmd_list(self.list);
        }
    }
}

pub(super) struct Pictures {
    /// The title's frame as the generator reads it.
    pub(super) kept: vesuvite_gpu_abi::ImageId,
    pub(super) generated: vesuvite_gpu_abi::ImageId,
    pub(super) made_for: (u32, u32, u32),
}

impl Drop for Pictures {
    fn drop(&mut self) {
        if let Some(backend) = crate::backend::backend() {
            backend.destroy_image(self.kept);
            backend.destroy_image(self.generated);
        }
    }
}

pub(super) struct Feature {
    pub(super) handle: vesuvite_gpu_abi::FrameGenHandle,
    pub(super) made_for: Made,
}

impl Drop for Feature {
    fn drop(&mut self) {
        if let Some(backend) = crate::backend::backend() {
            backend.framegen_destroy(self.handle);
        }
    }
}

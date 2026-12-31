//! The camera matrices against points projected by hand, from the cameras' axes alone.

use vesuvite_gpu_abi::{FrameGenMatrices, ImageId};

use super::copies_tests::inputs;
use super::*;

const SIZE: [u32; 2] = [2560, 1440];
const ASPECT: f32 = 16.0 / 9.0;
const FAR_OUT: [f64; 3] = [8_000.0, -7_900.0, 512.0];

/// A camera at `at`, turned by `yaw` about the world's up (z) and then up by `pitch`, in radians.
pub(super) fn camera(at: [f64; 3], yaw: f64, pitch: f64, fov_degrees: f32) -> Camera {
    let (sy, cy, sp, cp) = (yaw.sin(), yaw.cos(), pitch.sin(), pitch.cos());
    let rows = [[cy, sy, 0.0], [sy * sp, -cy * sp, cp], [sy * cp, -cy * cp, -sp], at];
    let matrix = [0, 1, 2, 3].map(|i| {
        let [x, y, z] = rows[i].map(|v| v as f32);
        [x, y, z, if i == 3 { 1.0 } else { 0.0 }]
    });
    Camera { matrix, near: 0.1, far: 10_000.0, fov_degrees, aspect: ASPECT }
}

pub(super) fn view(camera: &Camera, inverted: bool) -> View {
    let copies = InputCopies { depth: ImageId::from_parts(1, 1), vectors: ImageId::from_parts(2, 1), made_for: [super::copies_tests::picture(2560, 1440, 40); 2] };
    let mut inputs = inputs(Arc::new(copies), false);
    inputs.depth_inverted = inverted;
    inputs.fov = camera.fov_degrees.to_radians();
    if inverted {
        inputs.planes.reverse();
    }
    View::of(camera, &inputs).expect("a camera")
}

/// Pixel and depth of a world point, by the axes of the title's record.
fn seen(camera: &Camera, point: [f64; 3], inverted: bool) -> ([f64; 2], f64) {
    let row = |i: usize| [0, 1, 2].map(|j| f64::from(camera.matrix[i][j]));
    let at = row(3);
    let to = [0, 1, 2].map(|i| point[i] - at[i]);
    let along = |axis: [f64; 3]| axis.iter().zip(to).map(|(a, b)| a * b).sum::<f64>();
    let (x, y, away) = (along(row(0)), along(row(1)), -along(row(2)));
    let half = (f64::from(camera.fov_degrees).to_radians() / 2.0).tan();
    let across = x / (away * half * f64::from(camera.aspect));
    let up = y / (away * half);
    let (near, far) = (f64::from(camera.near), f64::from(camera.far));
    let depth = far * (away - near) / (away * (far - near));
    let pixel = [(across + 1.0) / 2.0 * f64::from(SIZE[0]), (1.0 - up) / 2.0 * f64::from(SIZE[1])];
    (pixel, if inverted { 1.0 - depth } else { depth })
}

/// What `camera` sees at pixel offsets from its middle, `away` metres off.
fn point_before(camera: &Camera, [across, up]: [f64; 2], away: f64) -> [f64; 3] {
    let row = |i: usize, j: usize| f64::from(camera.matrix[i][j]);
    [0, 1, 2].map(|j| row(3, j) + away * (across * row(0, j) + up * row(1, j) - row(2, j)))
}

const PLACES: [[f64; 2]; 5] = [[0.0, 0.0], [0.5, 0.2], [-0.6, 0.3], [0.4, -0.35], [-0.2, -0.1]];

/// Greatest distance in pixels between where the matrices put a point in the frame before and where that camera saw it.
fn worst(now: &Camera, before: &Camera, truth: &Camera, m: &FrameGenMatrices, inverted: bool, away: &[f64]) -> f64 {
    let mut worst = 0.0f64;
    for &away in away {
        for place in PLACES {
            let point = point_before(now, place, away);
            let ((at, depth), (was, _)) = (seen(now, point, inverted), seen(before, point, inverted));
            let was = if std::ptr::eq(before, truth) { was } else { seen(truth, point, inverted).0 };
            let vector = vector_of_camera(m, at, depth as f32, SIZE).expect("in front of both");
            worst = worst.max((at[0] + vector[0] - was[0]).hypot(at[1] + vector[1] - was[1]));
        }
    }
    worst
}

fn times(v: [f64; 4], m: &[[f32; 4]; 4]) -> [f64; 4] {
    std::array::from_fn(|j| (0..4).map(|k| v[k] * f64::from(m[k][j])).sum())
}

fn over_w([x, y, z, w]: [f64; 4]) -> [f64; 3] {
    [x / w, y / w, z / w]
}

#[test]
fn a_seen_point_goes_to_its_pixel_and_depth_and_back() {
    let camera = camera(FAR_OUT, 0.7, -0.2, 50.0);
    for inverted in [true, false] {
        let m = view(&camera, inverted).matrices(None).expect("matrices");
        for away in [0.5, 7.0, 900.0] {
            for [across, up] in PLACES {
                let (pixel, depth) = seen(&camera, point_before(&camera, [across, up], away), inverted);
                let clip = over_w(times([across * away, up * away, -away, 1.0], &m.view_to_clip));
                let at = [(clip[0] + 1.0) / 2.0 * 2560.0, (1.0 - clip[1]) / 2.0 * 1440.0];
                assert!((at[0] - pixel[0]).hypot(at[1] - pixel[1]) < 1e-3, "{at:?} {pixel:?}");
                assert!((clip[2] - depth).abs() < 1e-6, "{clip:?} {depth}");
                let back = over_w(times([clip[0], clip[1], clip[2], 1.0], &m.clip_to_view));
                for (got, want) in back.into_iter().zip([across * away, up * away, -away]) {
                    assert!((got - want).abs() < 1e-3 * away.max(1.0), "{back:?} at {away}");
                }
            }
        }
    }
}

#[test]
fn inverted_depth_is_one_at_the_near_plane_and_zero_at_the_far_one() {
    let camera = camera([0.0; 3], 0.0, 0.0, 50.0);
    for (inverted, near, far) in [(true, 1.0, 0.0), (false, 0.0, 1.0)] {
        let m = view(&camera, inverted).matrices(None).expect("matrices");
        let depth = |away: f64| over_w(times([0.0, 0.0, -away, 1.0], &m.view_to_clip))[2];
        assert!((depth(0.1) - near).abs() < 1e-6 && (depth(10_000.0) - far).abs() < 1e-6, "inverted {inverted}");
    }
}

#[test]
fn the_middle_of_the_picture_stays_the_middle_whatever_the_jitter() {
    let camera = camera(FAR_OUT, 1.1, 0.1, 50.0);
    let m = view(&camera, true).matrices(None).expect("matrices");
    let clip = over_w(times([0.0, 0.0, -3.0, 1.0], &m.view_to_clip));
    assert_eq!((clip[0], clip[1]), (0.0, 0.0));
}

#[test]
fn a_point_seen_by_both_cameras_lands_where_the_frame_before_saw_it() {
    let away = [1.0, 5.0, 40.0, 800.0, 6_000.0];
    for origin in [[0.0; 3], FAR_OUT] {
        let [x, y, z] = origin;
        let before = camera(origin, 0.70, -0.10, 50.0);
        let moves = [
            camera([x + 0.03, y - 0.02, z + 0.01], 0.70, -0.10, 50.0),
            camera([x + 0.4, y + 0.9, z], 0.75, -0.08, 50.0),
            camera([x, y, z], 0.66, -0.13, 47.0),
        ];
        for now in &moves {
            for inverted in [true, false] {
                let m = view(now, inverted).matrices(Some(&view(&before, inverted))).expect("matrices");
                // Ordinary depth has few digits left far off: that is the depth picture's loss, not the matrices'.
                let away = if inverted { &away[..] } else { &away[..3] };
                let off = worst(now, &before, &before, &m, inverted, away);
                println!("by our matrices: {off:.4} pixels at most, {origin:?}, inverted {inverted}");
                assert!(off < 0.05, "{off} pixels at {origin:?}, inverted {inverted}");
            }
        }
    }
}

#[test]
fn a_camera_that_moves_to_the_right_sees_still_things_farther_right_before() {
    let before = camera(FAR_OUT, 0.0, 0.0, 50.0);
    let now = camera([FAR_OUT[0] + 0.25, FAR_OUT[1], FAR_OUT[2]], 0.0, 0.0, 50.0);
    let m = view(&now, true).matrices(Some(&view(&before, true))).expect("matrices");
    let (at, depth) = seen(&now, point_before(&now, [0.0; 2], 10.0), true);
    let [across, down] = vector_of_camera(&m, at, depth as f32, SIZE).expect("in front");
    // 0.25 m at 10 m: 0.025 of a focal length of 720 / tan 25 degrees.
    assert!((across - 0.025 * 720.0 / 25f64.to_radians().tan()).abs() < 0.05 && down.abs() < 0.01, "{across} {down}");
}

#[test]
fn there_and_back_undo_each_other() {
    let before = view(&camera(FAR_OUT, 0.70, -0.10, 50.0), true);
    let now = view(&camera([FAR_OUT[0] + 0.4, FAR_OUT[1] + 0.9, FAR_OUT[2]], 0.75, -0.08, 47.0), true);
    let m = now.matrices(Some(&before)).expect("matrices");
    for [x, y] in PLACES {
        for z in [0.1, 0.01, 0.0001] {
            let there = over_w(times([x, y, z, 1.0], &m.clip_to_prev_clip));
            let back = over_w(times([there[0], there[1], there[2], 1.0], &m.prev_clip_to_clip));
            for (got, want) in back.into_iter().zip([x, y, z]) {
                assert!((got - want).abs() < 2e-5, "{back:?} for {:?}", [x, y, z]);
            }
        }
    }
}

/// The record's positions are 32-bit floats: at 8,000 m they are steps of 0.49 mm. That is the title's, and stays.
#[test]
fn the_records_own_rounding_far_out_is_below_a_pixel_from_a_metre_on() {
    let mut most = [0.0f64; 2];
    for n in 0..200 {
        let step = f64::from(n) * 0.000_37;
        let exact = [[7_990.0 + step, -7_890.0, 512.0], [7_990.0 + 2.0 * step, -7_890.0 + step, 512.0]];
        let [before, now] = exact.map(|at| camera(at, 0.7, -0.1, 50.0));
        let m = view(&now, true).matrices(Some(&view(&before, true))).expect("matrices");
        for (most, away) in most.iter_mut().zip([1.0, 10.0]) {
            for place in PLACES {
                let (at, depth) = seen(&now, point_before(&now, place, away), true);
                // The same point from cameras an exact step apart.
                let row = |c: &Camera, i: usize| [0, 1, 2].map(|j| f64::from(c.matrix[i][j]));
                let moved = [0, 1, 2].map(|j| exact[1][j] - exact[0][j]);
                let point = point_before(&now, place, away);
                let from = [0, 1, 2].map(|j| point[j] - row(&now, 3)[j] + moved[j]);
                let along = |axis: [f64; 3]| axis.iter().zip(from).map(|(a, b)| a * b).sum::<f64>();
                let focal = 720.0 / 25f64.to_radians().tan();
                let away = -along(row(&before, 2));
                let was = [1280.0 + focal * along(row(&before, 0)) / away, 720.0 - focal * along(row(&before, 1)) / away];
                let got = vector_of_camera(&m, at, depth as f32, SIZE).expect("in front");
                *most = most.max((at[0] + got[0] - was[0]).hypot(at[1] + got[1] - was[1]));
            }
        }
    }
    println!("by the record's rounding: {:.3} pixels at 1 m, {:.3} at 10 m", most[0], most[1]);
    assert!(most[0] < 1.0 && most[1] < 0.1, "{most:?}");
}

#[test]
fn without_a_frame_before_nothing_has_moved() {
    let m = view(&camera(FAR_OUT, 0.7, -0.1, 50.0), true).matrices(None).expect("matrices");
    for matrix in [m.clip_to_prev_clip, m.prev_clip_to_clip, m.clip_to_lens_clip] {
        for (i, j) in (0..16).map(|n| (n / 4, n % 4)) {
            assert!((matrix[i][j] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-6, "{matrix:?}");
        }
    }
}

#[test]
fn a_jump_or_a_look_elsewhere_is_a_cut_and_a_fast_turn_is_not() {
    let [x, y, z] = FAR_OUT;
    let before = view(&camera(FAR_OUT, 0.7, 0.0, 50.0), true);
    let cut = |at: [f64; 3], yaw: f64, pitch: f64| view(&camera(at, yaw, pitch, 50.0), true).cut_from(&before);
    assert!(!cut(FAR_OUT, 0.7, 0.0));
    assert!(!cut([x + 3.0, y, z], 0.7 + 0.35, 0.2), "20 degrees in one frame");
    assert!(cut([x + 40.0, y, z], 0.7, 0.0));
    assert!(cut(FAR_OUT, 0.7 + std::f64::consts::PI, 0.0), "a look behind");
    assert!(cut(FAR_OUT, 0.7 + 1.2, 0.0));
    assert!(cut(FAR_OUT, 0.7, 0.6));
}

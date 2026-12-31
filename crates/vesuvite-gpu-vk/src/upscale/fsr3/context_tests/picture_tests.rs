//! Whether FSR's pictures are right: T3 to T8, T10 and T14 of FSR-SPEC.md, section 7. Each limit stands beside what the software driver gave and what the planted fault gave.

use std::time::Instant;

use super::*;
use plan::Of2;
use scene::*;

mod scene;

/// Runs `test` on a device of its own, ends it, and says how long it took.
fn on_a_card(test: impl FnOnce(&Card<'_>)) {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let (card, began) = (Card::new(&backend), Instant::now());
    test(&card);
    card.end();
    eprintln!("{}: {:.1} s", std::thread::current().name().unwrap_or("a test"), began.elapsed().as_secs_f32());
}

fn still_shot(frame: u32) -> Shot {
    Shot::take(RENDER, OUTPUT, jitter(frame), still)
}

/// T3.
#[test]
fn a_still_scene_comes_nearer_to_the_truth() {
    on_a_card(|card| {
        let truth = Picture4::truth(OUTPUT, still);
        let linear = Shot::take(RENDER, OUTPUT, [0.0; 2], still).enlarged(OUTPUT);
        let one = linear.error(&truth, everywhere);
        let run = |turn: f32| {
            let stage = Stage::new(card, RENDER, OUTPUT, OUTPUT);
            let (mut errors, mut change, mut before) = (Vec::new(), 0.0f32, None);
            for frame in 0..64 {
                stage.frame(&still_shot(frame), |eval| eval.jitter = eval.jitter.map(|j| j * turn));
                let now = stage.output();
                errors.push(now.error(&truth, everywhere));
                if let Some(before) = before.filter(|_| frame >= 33) {
                    change = change.max(now.error(&before, everywhere));
                }
                before = Some(now);
            }
            stage.free();
            (errors, change, before.expect("64 frames"))
        };
        let (errors, change, last) = run(1.0);
        let at = |frames: usize| errors[frames - 1];
        eprintln!("T3 error: one frame linear {one:.4}, FSR after 1, 8, 32, 64 frames {:.4} {:.4} {:.4} {:.4}; change in the last round {change:.4}", at(1), at(8), at(32), at(64));
        [("truth", &truth), ("one-frame-linear", &linear), ("fsr-after-64", &last), ("difference-x4", &last.difference(&truth))].into_iter().for_each(|(name, picture)| picture.save(&format!("still-{name}")));
        let (turned, turned_change, turned_last) = run(-1.0);
        eprintln!("T3 with the jitter turned: {:.4} after 64 frames, change {turned_change:.4}", turned[63]);
        turned_last.save("still-fault-jitter-turned");
        assert!(at(64) < one * STILL_PART, "{} against {one}", at(64));
        assert!(change < STILL_CHANGE, "{change}");
        assert!(turned[63] > one * STILL_PART, "the limit lets a turned jitter pass");
    });
}
/// Of the linear frame's error: 0.54, and 1.06 with the jitter turned.
const STILL_PART: f32 = 0.7;
/// 0.0074, and 0.027 with the jitter turned.
const STILL_CHANGE: f32 = 0.014;

/// What a picture of the moving square is: the error inside it, and how much of its colour lies where it was.
#[derive(Clone, Copy, Debug)]
struct Moved {
    inside: f32,
    trail: f32,
}

fn judge(picture: &Picture4, truth: &Picture4, frame: u32) -> Moved {
    let within = |at: [u32; 2], frame: u32, margin: f32| (0..2).all(|i| (corner(frame)[i] - margin..corner(frame)[i] + SIDE + margin).contains(&(at[i] as f32 + 0.5)));
    let inside = picture.error(truth, |at| within(at, frame, -2.0));
    let behind = |at: [u32; 2]| !within(at, frame, 2.0) && (1..=12).any(|past| within(at, frame - past, 0.0));
    let axis: Rgb = [0, 1, 2].map(|c| SQUARE[c] - GROUND[c]);
    let length: f32 = axis.iter().map(|a| a * a).sum();
    let (mut sum, mut count) = (0.0, 0.0);
    for at in (0..OUTPUT[1]).flat_map(|y| (0..OUTPUT[0]).map(move |x| [x, y])).filter(|&at| behind(at)) {
        let (seen, want) = (picture.rgb(at), truth.rgb(at));
        sum += ((0..3).map(|c| (seen[c] - want[c]) * axis[c]).sum::<f32>() / length).abs();
        count += 1.0;
    }
    assert!(count > 500.0, "{count} pixels behind the square");
    Moved { inside, trail: sum / count }
}

/// T5.
#[test]
fn a_moving_square_stays_sharp_and_leaves_no_trail() {
    on_a_card(|card| {
        const LAST: u32 = 35;
        let truth = Picture4::truth(OUTPUT, |at| moving(LAST, at));
        let shot = |frame, jitter| Shot::take(RENDER, OUTPUT, jitter, |at| moving(frame, at));
        let linear = shot(LAST, [0.0; 2]).enlarged(OUTPUT);
        let run = |turn: [f32; 2]| {
            let mut stage = Stage::new(card, RENDER, OUTPUT, OUTPUT);
            // Raw vectors in another unit on each axis.
            stage.eval.mv_scale = [2.0, 4.0];
            (0..=LAST).for_each(|frame| stage.frame(&shot(frame, jitter(frame)), |eval| eval.mv_scale = [0, 1].map(|i| eval.mv_scale[i] * turn[i])));
            let last = stage.output();
            stage.free();
            (judge(&last, &truth, LAST), last)
        };
        let one = judge(&linear, &truth, LAST);
        let (right, last) = run([1.0, 1.0]);
        eprintln!("T5 one frame linear {one:.4?}\nT5 FSR {right:.4?}");
        [("truth", &truth), ("one-frame-linear", &linear), ("fsr", &last), ("difference-x4", &last.difference(&truth))].into_iter().for_each(|(name, picture)| picture.save(&format!("moving-{name}")));
        let faults = [("both turned", [-1.0, -1.0]), ("x turned", [-1.0, 1.0]), ("y turned", [1.0, -1.0]), ("none", [0.0, 0.0])].map(|(what, turn)| {
            let (seen, picture) = run(turn);
            eprintln!("T5 vectors {what}: {seen:.4?}");
            picture.save(&format!("moving-fault-{}", what.replace(' ', "-")));
            (what, seen)
        });
        assert!(right.inside < SQUARE_ERROR && right.inside < one.inside, "{right:?} {one:?}");
        assert!(right.trail < TRAIL, "{right:?}");
        for (what, seen) in faults {
            assert!(seen.inside > SQUARE_ERROR && seen.trail > TRAIL, "the limit lets vectors {what} pass: {seen:?}");
        }
    });
}
/// 0.082, and with vectors turned in one axis, in both or left out at least 0.109.
const SQUARE_ERROR: f32 = 0.095;
/// 0.0075, and with those faults at least 0.0197.
const TRAIL: f32 = 0.013;

fn all_are(picture: &Picture4, value: f32) -> bool {
    picture.texels.iter().all(|t| (t[0] - value).abs() < 0.001)
}

/// T4.
#[test]
fn a_reset_uses_nothing_of_the_past() {
    on_a_card(|card| {
        let white = Shot::even(RENDER, [1.0; 3]);
        let turned = |[x, y]: [f32; 2]| still([256.0 - x, 128.0 - y]);
        // A past of so many frames, then the frame looked at.
        let run = |past: u32, other: bool, reset: bool| {
            let stage = Stage::new(card, RENDER, OUTPUT, OUTPUT);
            for frame in 0..past {
                let shot = if other { Shot::take(RENDER, OUTPUT, jitter(frame + 7), turned) } else { still_shot(frame) };
                stage.frame(&shot, |_| ());
            }
            stage.frame(&white, |eval| eval.reset = reset);
            let read = stage.own(Picture::Accumulation(stage.written(false)));
            let wrote = stage.own(Picture::Accumulation(stage.written(true)));
            let info = stage.own(Picture::FrameInfo).texels[0];
            (stage, read, wrote, info)
        };
        for past in [4, 5] {
            let (stage, read, wrote, info) = run(past, false, true);
            eprintln!("T4 reset behind {past} frames: frame info {info:?}, read {:?}, wrote {:?}", read.texels[0][0], wrote.texels[0][0]);
            assert!(all_are(&read, 0.0), "the accumulation it read, behind {past}");
            assert!(all_are(&wrote, 85.0 / 255.0), "the accumulation it wrote, behind {past}");
            for (seen, want) in info.into_iter().zip([0.0389, 0.9841, 0.5]) {
                assert!((seen - want).abs() < 0.001, "frame info {info:?} behind {past}");
            }
            assert_eq!(stage.frame_index(), 0.0);

            let (other, ..) = run(past, true, true);
            let frames = [stage.output(), other.output()];
            assert_eq!(frames[0], frames[1], "two pasts, one frame");
            let mut apart = 0.0f32;
            for frame in 0..8 {
                [&stage, &other].into_iter().for_each(|s| s.frame(&still_shot(frame), |_| ()));
                apart = apart.max(stage.output().error(&other.output(), everywhere));
            }
            eprintln!("T4 the 8 frames behind it differ by at most {apart:.5}");
            assert!(apart < AFTER_RESET, "{apart}");
            [stage, other].into_iter().for_each(Stage::free);

            let (stage, read, wrote, info) = run(past, false, false);
            eprintln!("T4 without a reset: frame info {info:?}");
            assert!(!all_are(&read, 0.0) && !all_are(&wrote, 85.0 / 255.0), "without a reset the past is there");
            assert!((info[1] - 0.9841).abs() > 0.001 && stage.frame_index() == past as f32);
            assert_ne!(stage.output(), frames[0]);
            stage.free();
        }
    });
}
/// 0 here: behind an even frame nothing of the two pasts was left.
const AFTER_RESET: f32 = 0.01;

/// T6. The title's 0x0 as output size is answered ahead of this layer.
#[test]
fn a_smaller_render_size_makes_no_jump() {
    on_a_card(|card| {
        let truth = Picture4::truth(OUTPUT, still);
        let stage = Stage::new(card, RENDER, OUTPUT, OUTPUT);
        (0..40).for_each(|frame| stage.frame(&still_shot(frame), |_| ()));
        let mut before = stage.output();
        let steady = before.error(&truth, everywhere);
        let steps: Vec<_> = (40..56)
            .map(|frame| {
                let size = if frame < 48 { [96, 48] } else { RENDER };
                stage.frame(&Shot::take(size, OUTPUT, jitter(frame), still), |_| ());
                let now = stage.output();
                let step = (now.error(&before, everywhere), now.error(&truth, everywhere));
                before = now;
                step
            })
            .collect();
        eprintln!("T6 error before {steady:.4}; change and error in each frame of 96x48 and back: {steps:.4?}");
        for (i, (change, error)) in steps.into_iter().enumerate() {
            assert!(change < JUMP && error < steady * JUMP_ERROR, "frame {i}: change {change}, error {error} against {steady}");
        }
        stage.free();
    });
}
/// 0.0082.
const JUMP: f32 = 0.012;
/// 1.08.
const JUMP_ERROR: f32 = 1.15;

fn assert_same_bytes(left: &[u8], right: &[u8], what: &str) {
    assert_eq!(left.len(), right.len(), "{what}: byte length {} against {}", left.len(), right.len());
    if let Some(at) = left.iter().zip(right).position(|(a, b)| a != b) {
        panic!("{what}: first differing byte at {at} ({} against {})", left[at], right[at]);
    }
}

/// T7. One NaN pixel in colour becomes 0 via `nan.glsl` (equal in every byte to explicit 0), staying inside its neighbourhood and clearing in 64 frames; infinity stays bit for bit and clears too.
#[test]
fn a_nan_and_an_infinite_pixel_do_not_stay() {
    on_a_card(|card| {
        let truth = Picture4::truth(OUTPUT, still);
        let near = |[x, y]: [u32; 2]| x.abs_diff(60) <= 20 && y.abs_diff(40) <= 20;
        let histories = |stage: &Stage<'_>| {
            [Of2::One, Of2::Two].into_iter().flat_map(|of| [Picture::Upscaled(of), Picture::LumaHistory(of)]).all(|own| stage.own(own).finite())
        };
        let [clean, zero, nan, infinite] = [None, Some(0.0), Some(f32::NAN), Some(f32::INFINITY)].map(|bad| {
            let stage = Stage::new(card, RENDER, OUTPUT, OUTPUT);
            (0..8).for_each(|frame| stage.frame(&still_shot(frame), |_| ()));
            let mut shot = still_shot(8);
            if let Some(bad) = bad {
                shot.colour[(20 * RENDER[0] + 30) as usize] = [bad; 3];
            }
            stage.frame(&shot, |_| ());
            let ((hit, hit_bytes), info) = (stage.output_with_bytes(), stage.own(Picture::FrameInfo).texels[0]);
            let want_finite_info = !matches!(bad, Some(v) if v.is_infinite());
            assert_eq!(info.iter().all(|v| v.is_finite()), want_finite_info, "frame info for {bad:?}: {info:?}");
            if want_finite_info {
                assert!(hit.finite() && histories(&stage), "{bad:?}: hit frame or histories non-finite");
            }
            (9..73).for_each(|frame| stage.frame(&still_shot(frame), |_| ()));
            let (last, last_bytes) = stage.output_with_bytes();
            assert!(last.finite() && histories(&stage), "{bad:?}: after 64 frames");
            let (hit_err, last_err) = (hit.error(&truth, everywhere), last.error(&truth, everywhere));
            eprintln!("T7 a pixel of {bad:?}: error {hit_err:.4} in its frame, {last_err:.4} after 64 more; frame info {info:?}");
            stage.free();
            (hit, hit_bytes, last, last_bytes, hit_err, last_err, info)
        });
        assert_same_bytes(&nan.1, &zero.1, "NaN colour pixel against explicit 0 on hit frame");
        assert_same_bytes(&nan.3, &zero.3, "NaN colour pixel against explicit 0 after 64 frames");
        assert_eq!(nan.6.map(f32::to_bits), zero.6.map(f32::to_bits), "NaN frame info differs from explicit 0");
        let (inside_hit, outside_hit) = (nan.0.worst(&clean.0, near), nan.0.worst(&clean.0, |at| !near(at)));
        let outside_last = nan.2.worst(&clean.2, |at| !near(at));
        eprintln!("T7 NaN against clean: hit inside {inside_hit:?}, outside {outside_hit:?}; after 64 outside {outside_last:?}");
        assert!(inside_hit.0 > 0.0, "the NaN pixel did not reach FSR as 0: {inside_hit:?}");
        assert!(outside_hit.0 < NAN_OUTSIDE, "NaN left its neighbourhood on its own frame: {outside_hit:?}");
        assert!(outside_last.0 < NAN_OUTSIDE, "NaN left its neighbourhood after 64 frames: {outside_last:?}");
        assert!(nan.4 < clean.4 * 1.05, "hit error {} against {}", nan.4, clean.4);
        assert!(nan.5 < clean.5 * 1.05, "after 64 {} against {}", nan.5, clean.5);
        assert!(infinite.5 < clean.5 * 1.1, "infinite {} against {}", infinite.5, clean.5);
    });
}
/// 0.0 with `nan.glsl`; 0.8989 across the whole frame without it.
const NAN_OUTSIDE: f32 = 0.001;

/// One NaN in the title's exposure texture equals explicit 0 (falling back to 1) in every byte, while a non-neutral exposure (4) visibly shifts the frame.
#[test]
fn a_nan_exposure_falls_back_to_neutral() {
    on_a_card(|card| {
        let backend = card.backend;
        let exposure = image(backend, DxgiFormat::R32_FLOAT, [1, 1], STORAGE);
        for sharpness in [0.0, 1.0] {
            let run = |on_hit: f32, after: bool| {
                let mut stage = Stage::with_auto_exposure(card, RENDER, OUTPUT, OUTPUT, false);
                stage.eval.exposure = Some(exposure);
                stage.eval.sharpness = sharpness;
                stage.upload_r32f(exposure, [1, 1], &[1.0]);
                (0..8).for_each(|frame| stage.frame(&still_shot(frame), |_| ()));
                stage.upload_r32f(exposure, [1, 1], &[on_hit]);
                stage.frame(&still_shot(8), |_| ());
                let (hit, hit_bytes) = stage.output_with_bytes();
                for own in [Of2::One, Of2::Two].into_iter().flat_map(|of| [Picture::Upscaled(of), Picture::LumaHistory(of)]) {
                    assert!(stage.own(own).finite(), "sharpness {sharpness}, {on_hit}: {own:?} on hit frame");
                }
                let last_bytes = if after {
                    stage.upload_r32f(exposure, [1, 1], &[1.0]);
                    (9..73).for_each(|frame| stage.frame(&still_shot(frame), |_| ()));
                    stage.output_with_bytes().1
                } else {
                    Vec::new()
                };
                stage.free();
                (hit, hit_bytes, last_bytes)
            };
            let (one, zero, nan, four) = (run(1.0, true), run(0.0, true), run(f32::NAN, true), run(4.0, false));
            assert_same_bytes(&nan.1, &zero.1, &format!("sharpness {sharpness}: NaN exposure against 0 on hit frame"));
            assert_same_bytes(&nan.2, &zero.2, &format!("sharpness {sharpness}: NaN exposure against 0 after 64 frames"));
            assert_same_bytes(&nan.1, &one.1, &format!("sharpness {sharpness}: NaN exposure against 1 on hit frame"));
            assert_same_bytes(&nan.2, &one.2, &format!("sharpness {sharpness}: NaN exposure against 1 after 64 frames"));
            let (shift, worst) = (four.0.error(&one.0, everywhere), four.0.worst(&one.0, everywhere));
            eprintln!("exposure 4 vs 1 (sharpness {sharpness}): error {shift:.4}, worst {worst:?}");
            assert!(worst.0 > EXPOSURE_SHIFT, "sharpness {sharpness}: exposure 4 had no effect (error {shift}, worst {worst:?})");
        }
        backend.destroy_image(exposure);
    });
}
/// 0.0151 at sharpness 0, 0.1436 at sharpness 1; 0 if exposure is ignored.
const EXPOSURE_SHIFT: f32 = 0.005;

#[test]
fn non_finite_pixels_fail_picture_comparisons() {
    let clean = Picture4::of([2, 1], |_| [0.25, 0.5, 0.75]);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut spoiled = clean.clone();
        // Put the bad value ahead of a finite pixel so a broken fold cannot overwrite it.
        spoiled.texels[0][1] = bad;
        for (what, left, right) in [("left", &spoiled, &clean), ("right", &clean, &spoiled)] {
            for (metric, call) in [
                ("error", (|a: &Picture4, b: &Picture4| { a.error(b, everywhere); }) as fn(&Picture4, &Picture4)),
                ("worst", (|a: &Picture4, b: &Picture4| { a.worst(b, everywhere); }) as fn(&Picture4, &Picture4)),
            ] {
                let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| call(left, right)));
                let err = caught.expect_err(&format!("{metric} let {bad} on {what} pass"));
                let msg = err.downcast_ref::<String>().map(String::as_str).or_else(|| err.downcast_ref::<&str>().copied()).unwrap_or("");
                assert!(msg.contains("[0, 0]"), "{metric} ({what}, {bad}) did not name the pixel: {msg:?}");
            }
        }
        assert_eq!(spoiled.error(&clean, |[x, _]| x == 1), 0.0);
        assert_eq!(spoiled.worst(&clean, |[x, _]| x == 1), (0.0, [1, 0]));
    }
}

fn on_the_rim([w, h]: [u32; 2]) -> impl Fn([u32; 2]) -> bool {
    move |[x, y]| x == 0 || y == 0 || x + 1 == w || y + 1 == h
}

/// T8.
#[test]
fn sharpening_takes_the_new_frame_and_leaves_its_rim() {
    on_a_card(|card| {
        let dark = |[x, y]: [f32; 2]| Point { colour: still([x, y]).colour.map(|c| c * 0.2), metres: 50.0, step: [0.0; 2] };
        let bright = |[x, y]: [f32; 2]| {
            let wave = 0.5 + 0.3 * (x * 0.5).sin() * (y * 0.4).cos();
            Point { colour: [wave, 0.9 - 0.4 * wave, 0.4 + 0.5 * wave], metres: 50.0, step: [0.0; 2] }
        };
        let [plain, sharp] = [0.0, 1.0].map(|strength| {
            let stage = Stage::new(card, RENDER, OUTPUT, OUTPUT);
            (0..3).for_each(|frame| stage.frame(&Shot::take(RENDER, OUTPUT, jitter(frame), dark), |eval| eval.sharpness = strength));
            stage.frame(&Shot::take(RENDER, OUTPUT, jitter(3), bright), |eval| eval.sharpness = strength);
            stage
        });
        let new = plain.own(Picture::Upscaled(plain.written(true)));
        let old = plain.own(Picture::Upscaled(plain.written(false)));
        let (out, sharpest) = (plain.output(), sharp.output());
        assert!(new.error(&old, everywhere) > 0.2, "the two frames differ plainly");
        assert_eq!(out.worst(&new, everywhere).0, 0.0, "strength 0: the new frame as it is");
        let same = sharp.own(Picture::Upscaled(sharp.written(true)));
        assert_eq!(same.worst(&new, everywhere).0, 0.0, "the frame ahead of the sharpening is the same");
        let exposure = sharp.exposure();
        let (want, wrong) = (sharpened(&new, exposure, true), sharpened(&old, exposure, true));
        let (off, fault) = (sharpest.worst(&want, everywhere), sharpest.worst(&wrong, everywhere));
        let rim = sharpest.worst(&out, on_the_rim(OUTPUT));
        eprintln!("T8 exposure {exposure}; from the reference {off:?}, from one of the old frame {fault:?}; rim from the unsharpened {rim:?}; contrast {:.4} to {:.4}", out.contrast(), sharpest.contrast());
        assert!(off.0 < SHARPENED && fault.0 > SHARPENED, "{off:?} {fault:?}");
        assert!(sharpest.contrast() > out.contrast() * 1.1);
        assert!(rim.0 < RIM, "{rim:?}");
        [plain, sharp].into_iter().for_each(Stage::free);
    });
}
/// 0.0005, the output's half floats; 0.12 at the rim with the nearest texel outside.
const SHARPENED: f32 = 0.002;
/// AMD's cheap 1/x gives 0.9968 for 1.
const RIM: f32 = 0.006;

/// T10.
#[test]
fn two_contexts_in_turn_give_what_each_gives_alone() {
    on_a_card(|card| {
        const FRAMES: u32 = 7;
        let other = |frame: u32| Shot::take(RENDER, OUTPUT, jitter(frame + 11), |at| moving(frame, at));
        let sharper = |eval: &mut UpscalerEvalDesc| eval.sharpness = 0.7;
        let alone = [false, true].map(|second| {
            let stage = Stage::new(card, RENDER, OUTPUT, OUTPUT);
            let seen: Vec<_> = (0..FRAMES)
                .map(|frame| {
                    if second { stage.frame(&other(frame), sharper) } else { stage.frame(&still_shot(frame), |_| ()) }
                    stage.output()
                })
                .collect();
            stage.free();
            seen
        });
        let [one, two] = [(); 2].map(|_| Stage::new(card, RENDER, OUTPUT, OUTPUT));
        for frame in 0..FRAMES {
            // Both in one list, and looked at only behind it.
            card.run(|list| {
                one.record(list, &still_shot(frame), |_| ());
                two.record(list, &other(frame), sharper);
            });
            [&one, &two].into_iter().for_each(Stage::constants_are_the_plans);
            for (which, stage) in [&one, &two].into_iter().enumerate() {
                assert_eq!(stage.output().worst(&alone[which][frame as usize], everywhere).0, 0.0, "context {which}, frame {frame}");
            }
        }
        assert!(alone[0][6].error(&alone[1][6], everywhere) > 0.1, "the two differ plainly");
        [one, two].into_iter().for_each(Stage::free);
    });
}

/// T14, the scene's average.
#[test]
fn partial_tiles_count_as_dark_in_the_average() {
    on_a_card(|card| {
        const LUMA: f32 = 0.5;
        for (size, part) in [([2560, 1440], 22.0 / 32.0), ([128, 72], 0.5)] {
            let stage = Stage::new(card, size, size, size);
            stage.frame(&Shot::even(size, [LUMA; 3]), |_| ());
            let average = stage.own(Picture::FrameInfo).texels[0][2];
            eprintln!("T14 {size:?}: the average of {LUMA} is {average}, {} of it", average / LUMA);
            assert!((average / LUMA - part).abs() < 0.002, "{size:?}: {average}");
            stage.free();
        }
    });
}

/// T14, the edges: sizes that fill no whole group, in a larger picture of the title's.
#[test]
fn edge_pixels_are_as_if_zero_lay_outside() {
    on_a_card(|card| {
        const SIZES: [[u32; 2]; 3] = [[125, 61], [250, 122], [264, 136]];
        let [render, output, whole] = SIZES;
        let inside = |[x, y]: [u32; 2]| x < output[0] && y < output[1];
        let world = |[x, y]: [f32; 2]| still([x * 1.02, y * 1.02]);
        for (frame, strength) in [(0, 0.0), (1, 0.0), (2, 1.0), (3, 1.0)] {
            let stage = Stage::new(card, render, output, whole);
            let shot = Shot::take(render, output, jitter(frame), world);
            stage.frame(&shot, |eval| eval.sharpness = strength);
            let (seen, exposure) = (stage.output(), stage.exposure());
            let cut = Picture4::of(output, |at| seen.rgb(at));
            let upscaled = stage.own(Picture::Upscaled(stage.written(true)));
            let first = shot.first_frame(output, exposure);
            let rim = on_the_rim(output);
            let accumulated = (upscaled.worst(&first, everywhere), upscaled.worst(&first, &rim));
            eprintln!("T14 frame {frame}: accumulate from the reference {:?}, at the rim {:?}", accumulated.0, accumulated.1);
            assert!(accumulated.0.0 < FIRST_FRAME, "{accumulated:?}");
            if strength == 0.0 {
                assert_eq!(cut.worst(&upscaled, everywhere).0, 0.0);
            } else {
                let [zero, nearest] = [true, false].map(|zero| cut.worst(&sharpened(&upscaled, exposure, zero), &rim));
                let all = cut.worst(&sharpened(&upscaled, exposure, true), everywhere);
                eprintln!("T14 frame {frame}: rcas from the reference {all:?}, at the rim {zero:?}, from one that repeats the rim {nearest:?}");
                assert!(all.0 < SHARPENED && nearest.0 > SHARPENED * 2.0, "{all:?} {nearest:?}");
            }
            let touched = (0..whole[1]).flat_map(|y| (0..whole[0]).map(move |x| [x, y])).filter(|&at| !inside(at) && seen.at(at) != [UNTOUCHED; 4]).count();
            assert_eq!(touched, 0, "texels written outside {output:?} of {whole:?}");
            stage.free();
        }
    });
}
/// 0.0007, half floats as well.
const FIRST_FRAME: f32 = 0.002;

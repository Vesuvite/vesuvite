//! The plan against what AMD's own code did, `amd_says.txt` (T2 of FSR-SPEC.md), and what it refuses or replaces.

use std::collections::{BTreeMap, BTreeSet};

use vesuvite_gpu_abi::{ImageId, UpscalerCamera, UpscalerCreateDesc, UpscalerEvalDesc, UpscalerKind};

use super::plan::*;

const AMD_SAYS: &str = include_str!("amd_says.txt");

/// One dispatch as AMD's code answered it.
struct Recorded {
    name: String,
    /// The first of its context.
    first: bool,
    create: UpscalerCreateDesc,
    eval: UpscalerEvalDesc,
    clears: Vec<(String, [u32; 4])>,
    /// Each word of `main`, `spd` and `rcas` in memory order, with its field's name.
    words: [Vec<(String, u32)>; 3],
    /// Pass, groups, and each `read` or `write` as name and picture.
    runs: Vec<(String, [u32; 3], Vec<(String, String)>)>,
}

fn word(text: &str) -> u32 {
    match text.split_once(':') {
        Some((_, bits)) => u32::from_str_radix(bits, 16).unwrap(),
        None => text.parse::<i32>().unwrap() as u32,
    }
}

fn image(index: u32) -> ImageId {
    ImageId::from_parts(index, 1)
}

fn size(x: &str, y: &str) -> [u32; 2] {
    [x.parse().unwrap(), y.parse().unwrap()]
}

/// Panics at any line it does not know, so nothing recorded is passed over.
fn recorded() -> Vec<Recorded> {
    let mut create = UpscalerCreateDesc::default();
    let mut out: Vec<Recorded> = Vec::new();
    let (mut first, mut block) = (false, None);
    for line in AMD_SAYS.lines().filter(|l| !l.starts_with('#')) {
        let t: Vec<&str> = line.split_whitespace().collect();
        if let ["context", _, "flags", flags, "maxRenderSize", rx, ry, "maxUpscaleSize", ox, oy] = t[..] {
            let flags = u32::from_str_radix(flags.trim_start_matches("0x"), 16).unwrap();
            assert_eq!(flags & !0x3f, 0, "{line}");
            let (r, o) = (size(rx, ry), size(ox, oy));
            create = UpscalerCreateDesc {
                kind: UpscalerKind::Fsr,
                render_width: r[0],
                render_height: r[1],
                output_width: o[0],
                output_height: o[1],
                hdr: flags & 0x01 != 0,
                mv_at_output: flags & 0x02 != 0,
                mv_jittered: flags & 0x04 != 0,
                depth_inverted: flags & 0x08 != 0,
                depth_infinite: flags & 0x10 != 0,
                auto_exposure: flags & 0x20 != 0,
                preset: 0,
            };
            first = true;
            continue;
        }
        if t[0] == "frame" {
            out.push(Recorded {
                name: line.to_owned(),
                first: std::mem::take(&mut first),
                create,
                eval: eval([0; 2]),
                clears: Vec::new(),
                words: Default::default(),
                runs: Vec::new(),
            });
            block = None;
            continue;
        }
        if matches!(t[0], "image" | "pass" | "created") {
            continue;
        }
        let now = out.last_mut().unwrap();
        let e = &mut now.eval;
        let f = |i: usize| f32::from_bits(word(t[i]));
        match (line.starts_with("  "), t[0]) {
            (false, "input") => {
                let ["input", "renderSize", rx, ry, "upscaleSize", ox, oy, "reset", reset, "sharpness", sharpness, "masks_and_exposure", given] = t[..] else {
                    panic!("{line}");
                };
                e.render_size = size(rx, ry);
                // The title's 0x0 is resolved before the plan is asked: `create` has the size.
                assert!([[0; 2], [create.output_width, create.output_height]].contains(&size(ox, oy)));
                e.reset = reset == "1";
                e.sharpness = sharpness.parse().unwrap();
                if given == "1" {
                    (e.exposure, e.reactive, e.transparency) = (Some(image(5)), Some(image(6)), Some(image(7)));
                }
            }
            (true, "jitter") => e.jitter = [f(1), f(2)],
            (true, "motionVectorScale") if block.is_none() => e.mv_scale = [f(1), f(2)],
            (true, "ms_preExposure_near_far_fov_metres") => {
                (e.frame_ms, e.pre_exposure) = (f(1), f(2));
                e.camera = UpscalerCamera { near: f(3), far: f(4), fov: f(5), metres: f(6) };
            }
            (false, "clear") => {
                now.clears.push((t[1].to_owned(), [2, 3, 4, 5].map(|i| word(t[i]))));
            }
            (false, "main") => block = Some(0),
            (false, "spd") => block = Some(1),
            (false, "rcas") => block = Some(2),
            (true, "rcasConfig") => now.words[2]
                .extend(t[1..].iter().map(|v| (t[0].to_owned(), u32::from_str_radix(v, 16).unwrap()))),
            (false, "run") => {
                now.runs.push((t[1].to_owned(), [2, 3, 4].map(|i| word(t[i])), Vec::new()));
            }
            (true, "read" | "write") => {
                assert_eq!((t[1].starts_with("rw_"), t[2]), (t[0] == "write", "="), "{line}");
                now.runs.last_mut().unwrap().2.push((t[1].to_owned(), t[3..].join(" ")));
            }
            (false, "returned") => assert_eq!(t[1], "0", "{line}"),
            (true, field) if now.runs.is_empty() => now.words[block.unwrap()]
                .extend(t[1..].iter().map(|v| (field.to_owned(), word(v)))),
            _ => panic!("unknown line: {line}"),
        }
    }
    out
}

fn amds_name(picture: Picture) -> String {
    let of = |name: &str, which| format!("{name}_{}", if which == Of2::One { 1 } else { 2 });
    match picture {
        Picture::Accumulation(w) => return of("accumulation", w),
        Picture::Luma(w) => return of("luma", w),
        Picture::LumaHistory(w) => return of("luma_history", w),
        Picture::Upscaled(w) => return of("upscaled", w),
        Picture::NewLocks => "new_locks",
        Picture::FrameInfo => "frame_info",
        Picture::FarthestDepthOrLumaInstability => "farthest_depth_or_luma_instability",
        Picture::ShadingChange => "shading_change",
        Picture::SpdMips => "spd_mips",
        Picture::FarthestDepthMip1 => "farthest_depth_mip1",
        Picture::DilatedReactiveMasks => "dilated_reactive_masks",
        Picture::DilatedMotionVectors => "dilated_motion_vectors",
        Picture::DilatedDepth => "dilated_depth",
        Picture::ReconstructedPreviousDepth => "reconstructed_previous_depth",
        Picture::SpdCounter => "spd_counter",
        Picture::ZeroMask => "zero_mask",
        Picture::ZeroExposure => "zero_exposure",
        Picture::TitleColor => "title_color",
        Picture::TitleDepth => "title_depth",
        Picture::TitleMotionVectors => "title_motion_vectors",
        Picture::TitleExposure => "title_exposure",
        Picture::TitleReactiveMask => "title_reactive_mask",
        Picture::TitleTransparencyMask => "title_transparency_mask",
        Picture::TitleOutput => "title_output",
    }
    .to_owned()
}

fn amds_pass(pass: Pass) -> &'static str {
    match pass {
        Pass::PrepareInputs => "prepare_inputs",
        Pass::LumaPyramid => "luma_pyramid",
        Pass::ShadingChangePyramid => "shading_change_pyramid",
        Pass::ShadingChange => "shading_change",
        Pass::PrepareReactivity => "prepare_reactivity",
        Pass::LumaInstability => "luma_instability",
        Pass::Accumulate => "accumulate",
        Pass::AccumulateSharp => "accumulate_sharp",
        Pass::Rcas => "rcas",
    }
}

fn our_clears(frame: &Frame) -> Vec<(String, [u32; 4])> {
    let bits = |value| match value {
        ClearValue::Float(v) => v.map(f32::to_bits),
        ClearValue::Uint(v) => v,
    };
    frame.clears.iter().map(|c| (amds_name(c.picture), bits(c.value))).collect()
}

fn bound_name(frame: &Frame, name: &str) -> String {
    let bound = frame.bound(name).unwrap_or_else(|| panic!("no picture for {name}"));
    let picture = amds_name(bound.picture);
    bound.mip.map_or(picture.clone(), |mip| format!("{picture} mip {mip}"))
}

/// T2. Every float is compared by its bits, with no tolerance. AMD's double clears are normalised:
/// a clear whose picture AMD clears again to the same value in the same frame is dropped.
#[test]
fn fsr3_plan_does_what_amds_code_did() {
    let frames = recorded();
    let mut history = History::default();
    let mut wrong = Vec::new();
    // Frames, words, clears, AMD's double clears, runs, pictures.
    let mut seen = [0usize; 6];
    for r in &frames {
        if r.first {
            history = History::default();
        }
        let (next, frame) = history.next(&r.create, &r.eval).unwrap();
        history = next;
        assert_eq!(frame.replaced, Replaced::default(), "{}", r.name);
        assert_eq!(frame.reset, r.first || r.eval.reset, "{}", r.name);

        // SAFETY: all three are `repr(C)` of 4-byte words without padding.
        let ours: [Vec<u32>; 3] = unsafe {
            [
                std::mem::transmute::<Constants, [u32; 37]>(frame.constants).to_vec(),
                std::mem::transmute::<SpdConstants, [u32; 6]>(frame.spd).to_vec(),
                frame.rcas.rcas_config.to_vec(),
            ]
        };
        for (amd, ours) in r.words.iter().zip(&ours) {
            assert_eq!(amd.len(), ours.len(), "{}", r.name);
            for (at, ((field, amd), ours)) in amd.iter().zip(ours).enumerate() {
                seen[1] += 1;
                if amd != ours {
                    wrong.push(format!("{}: {field}, word {at}: AMD {amd:08x}, we {ours:08x}", r.name));
                }
            }
        }

        let mut amd = r.clears.clone();
        let all = amd.len();
        let mut at = 0;
        while at < amd.len() {
            if amd[at + 1..].contains(&amd[at]) {
                amd.remove(at);
            } else {
                at += 1;
            }
        }
        seen[2] += amd.len();
        seen[3] += all - amd.len();
        let mut ours = our_clears(&frame);
        amd.sort();
        ours.sort();
        if amd != ours {
            wrong.push(format!("{}: clears: AMD {amd:x?}, we {ours:x?}", r.name));
        }

        let amd: Vec<_> = r.runs.iter().map(|(pass, groups, _)| (pass.as_str(), *groups)).collect();
        let ours: Vec<_> =
            frame.passes.iter().map(|&(pass, [x, y])| (amds_pass(pass), [x, y, 1])).collect();
        seen[4] += amd.len();
        if amd != ours {
            wrong.push(format!("{}: passes: AMD {amd:?}, we {ours:?}", r.name));
        }
        for (pass, _, pictures) in &r.runs {
            for (name, amd) in pictures {
                seen[5] += 1;
                let ours = bound_name(&frame, name);
                if *amd != ours {
                    wrong.push(format!("{}: {pass} {name}: AMD {amd}, we {ours}", r.name));
                }
            }
        }
        seen[0] += 1;
    }
    println!("[frames, words, clears, doubles dropped, runs, pictures] = {seen:?}");
    assert!(wrong.is_empty(), "{} differ:\n{}", wrong.len(), wrong.join("\n"));
    assert_eq!(seen, [15, 15 * 47, 64, 8, 109, 848]);
}

fn create() -> UpscalerCreateDesc {
    UpscalerCreateDesc {
        kind: UpscalerKind::Fsr,
        render_width: 1920,
        render_height: 1088,
        output_width: 3840,
        output_height: 2160,
        hdr: true,
        depth_inverted: true,
        auto_exposure: true,
        ..Default::default()
    }
}

fn eval(render_size: [u32; 2]) -> UpscalerEvalDesc {
    UpscalerEvalDesc {
        color: image(1),
        depth: image(2),
        motion_vectors: image(3),
        output: image(4),
        exposure: None,
        render_size,
        jitter: [0.25, -0.25],
        mv_scale: [1920.0, 1088.0],
        reset: false,
        sharpness: 0.0,
        pre_exposure: 1.0,
        reactive: None,
        transparency: None,
        frame_ms: 16.0,
        camera: UpscalerCamera { near: 0.1, far: 10000.0, fov: 0.8, metres: 1.0 },
    }
}

fn plain() -> UpscalerEvalDesc {
    eval([1920, 1088])
}

/// A context two frames old.
fn past() -> History {
    let (one, _) = History::default().next(&create(), &plain()).unwrap();
    one.next(&create(), &plain()).unwrap().0
}

fn refused(create: &UpscalerCreateDesc, eval: &UpscalerEvalDesc) -> Refused {
    let refused = past().next(create, eval).expect_err("this must be refused");
    assert!(!refused.to_string().is_empty());
    refused
}

#[test]
fn fsr3_plan_refuses_forms_without_a_shader_and_names_the_flag() {
    let of = |change: fn(&mut UpscalerCreateDesc)| {
        let mut create = create();
        change(&mut create);
        assert_eq!(check_context(&create).unwrap_err(), refused(&create, &plain()));
        refused(&create, &plain()).to_string()
    };
    assert!(of(|c| c.hdr = false).contains("0x01"));
    assert!(of(|c| c.mv_at_output = true).contains("0x02"));
    assert!(of(|c| c.mv_jittered = true).contains("0x04"));
    assert!(of(|c| c.depth_inverted = false).contains("0x08"));
    let infinite = UpscalerCreateDesc { depth_infinite: true, auto_exposure: false, ..create() };
    assert_eq!(check_context(&infinite), Ok(()));
}

#[test]
fn fsr3_plan_refuses_sizes() {
    let create = create();
    for size in [[0, 1088], [1920, 0], [0, 0], [1921, 1088], [1920, 1089]] {
        let want = Refused::RenderSize { size, max: [1920, 1088] };
        assert_eq!(refused(&create, &eval(size)), want);
    }
    for [output_width, output_height] in [[0, 2160], [3840, 0], [0, 0]] {
        let none = UpscalerCreateDesc { output_width, output_height, ..create };
        assert_eq!(refused(&none, &plain()), Refused::OutputSize([output_width, output_height]));
    }
    let small = |render_width, render_height| {
        check_context(&UpscalerCreateDesc { render_width, render_height, ..create })
    };
    assert_eq!(small(63, 63), Err(Refused::TooSmall([63, 63])));
    assert_eq!(small(64, 36), Ok(()));
    assert_eq!(small(36, 64), Ok(()));
}

#[test]
fn fsr3_plan_refuses_a_scale_and_a_sharpness_it_cannot_use() {
    let of = |change: &dyn Fn(&mut UpscalerEvalDesc)| {
        let mut eval = plain();
        change(&mut eval);
        refused(&create(), &eval)
    };
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for i in 0..2 {
            assert!(matches!(of(&|e| e.mv_scale[i] = bad), Refused::MotionVectorScale(_)));
        }
        assert!(matches!(of(&|e| e.sharpness = bad), Refused::Sharpness(_)));
    }
    assert!(matches!(of(&|e| e.sharpness = 1.5), Refused::Sharpness(_)));
}

/// `bad` must give the frame and the history that `good` gives with a reset, but for what it says was replaced.
fn replaced_as(bad: &UpscalerEvalDesc, good: &UpscalerEvalDesc, replaced: Replaced) {
    let good = UpscalerEvalDesc { reset: true, ..*good };
    let (want_history, mut want) = past().next(&create(), &good).unwrap();
    assert_eq!(want.replaced, Replaced::default());
    want.replaced = replaced;
    let (history, frame) = past().next(&create(), bad).unwrap();
    assert_eq!((&frame, &history), (&want, &want_history), "{bad:?}");
    let (_, after) = history.next(&create(), &plain()).unwrap();
    assert!(!after.reset && after.replaced == Replaced::default(), "{bad:?}");
    all_finite(&frame);
    all_finite(&after);
}

fn all_finite(frame: &Frame) {
    // SAFETY: `repr(C)` of 4-byte words without padding.
    let words = unsafe { std::mem::transmute::<Constants, [u32; 37]>(frame.constants) };
    // The first 12 are the sizes, whole numbers.
    assert!(words[12..].iter().all(|w| f32::from_bits(*w).is_finite()), "{:?}", frame.constants);
}

const NOT_FINITE: [f32; 3] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];

#[test]
fn fsr3_plan_replaces_a_camera_it_cannot_use_and_resets() {
    let stand_in = UpscalerCamera { near: 0.1, far: 1000.0, fov: 1.0, metres: 1.0 };
    let title = plain().camera;
    let mut bad = vec![
        UpscalerCamera { near: 5.0, far: 5.0, ..title },
        UpscalerCamera { fov: 0.0, ..title },
        UpscalerCamera { fov: -0.5, ..title },
        UpscalerCamera { fov: std::f32::consts::PI, ..title },
    ];
    for v in NOT_FINITE {
        bad.push(UpscalerCamera { fov: v, ..title });
        bad.push(UpscalerCamera { metres: v, ..title });
    }
    for plane in NOT_FINITE.into_iter().chain([0.0, -1.0]) {
        bad.push(UpscalerCamera { near: plane, ..title });
        bad.push(UpscalerCamera { far: plane, ..title });
    }
    for camera in bad {
        replaced_as(
            &UpscalerEvalDesc { camera, ..plain() },
            &UpscalerEvalDesc { camera: stand_in, ..plain() },
            Replaced { camera: true, ..Default::default() },
        );
    }
    for metres in [0.0, -1.0] {
        let camera = UpscalerCamera { metres, ..title };
        let (_, frame) = past().next(&create(), &UpscalerEvalDesc { camera, ..plain() }).unwrap();
        assert_eq!((frame.constants.view_space_to_meters_factor, frame.reset), (1.0, false));
        assert_eq!(frame.replaced, Replaced::default(), "AMD's own rule");
    }
}

#[test]
fn fsr3_plan_replaces_a_jitter_that_is_not_finite_and_resets() {
    let none = UpscalerEvalDesc { jitter: [0.0; 2], ..plain() };
    for v in NOT_FINITE {
        for jitter in [[v, 0.25], [0.25, v], [v, v]] {
            let bad = UpscalerEvalDesc { jitter, ..plain() };
            replaced_as(&bad, &none, Replaced { jitter: true, ..Default::default() });
            let (history, _) = past().next(&create(), &bad).unwrap();
            let (_, after) = history.next(&create(), &plain()).unwrap();
            assert_eq!(after.constants.previous_frame_jitter_offset, [0.0; 2]);
        }
    }
}

#[test]
fn fsr3_plan_replaces_a_pre_exposure_it_cannot_use_and_resets() {
    let one = UpscalerEvalDesc { pre_exposure: 1.0, ..plain() };
    for pre_exposure in NOT_FINITE.into_iter().chain([-1.0]) {
        let bad = UpscalerEvalDesc { pre_exposure, ..plain() };
        replaced_as(&bad, &one, Replaced { pre_exposure: true, ..Default::default() });
        let (history, _) = past().next(&create(), &bad).unwrap();
        let four = UpscalerEvalDesc { pre_exposure: 4.0, ..plain() };
        let (_, after) = history.next(&create(), &four).unwrap();
        assert_eq!(after.constants.delta_pre_exposure, 4.0, "against the 1 that stood in");
    }
}

#[test]
fn fsr3_plan_counts_a_frame_time_that_is_not_finite_as_0() {
    for frame_ms in NOT_FINITE {
        let (history, frame) =
            past().next(&create(), &UpscalerEvalDesc { frame_ms, ..plain() }).unwrap();
        assert_eq!(frame.replaced, Replaced { frame_time: true, ..Default::default() });
        assert_eq!((frame.constants.delta_time, frame.reset), (0.0, false));
        all_finite(&frame);
        all_finite(&history.next(&create(), &plain()).unwrap().1);
    }
    let backwards = UpscalerEvalDesc { frame_ms: -5.0, ..plain() };
    let (_, frame) = past().next(&create(), &backwards).unwrap();
    assert_eq!((frame.constants.delta_time, frame.replaced), (0.0, Replaced::default()));
}

#[test]
fn fsr3_plan_picks_the_optional_inputs() {
    let by_texture = UpscalerCreateDesc { auto_exposure: false, ..create() };
    let names = ["r_input_exposure", "r_reactive_mask", "r_transparency_and_composition_mask"];
    let of = |create: &UpscalerCreateDesc, given: [bool; 3]| {
        let id = |i: usize| given[i].then(|| image(5 + i as u32));
        let eval =
            UpscalerEvalDesc { exposure: id(0), reactive: id(1), transparency: id(2), ..plain() };
        let (_, frame) = History::default().next(create, &eval).unwrap();
        names.map(|name| frame.bound(name).unwrap().picture)
    };
    use Picture::*;
    assert_eq!(of(&create(), [true, false, false]), [FrameInfo, ZeroMask, ZeroMask]);
    assert_eq!(of(&by_texture, [false; 3]), [ZeroExposure, ZeroMask, ZeroMask]);
    assert_eq!(of(&by_texture, [true, true, false]), [TitleExposure, TitleReactiveMask, ZeroMask]);
    assert_eq!(of(&by_texture, [false, false, true]), [ZeroExposure, ZeroMask, TitleTransparencyMask]);
}

#[test]
fn fsr3_plan_clears_a_picture_at_most_once_and_keeps_the_history_it_was_asked_from() {
    let asked = [History::default(), past(), past().next(&create(), &plain()).unwrap().0];
    let mut counts = BTreeMap::new();
    for (i, history) in asked.iter().enumerate() {
        for reset in [false, true] {
            let eval = UpscalerEvalDesc { reset, ..plain() };
            let before = history.clone();
            let (_, frame) = history.next(&create(), &eval).unwrap();
            assert_eq!(*history, before);
            assert_eq!(history.next(&create(), &eval).unwrap().1, frame, "asked again, the same");
            let clears = our_clears(&frame);
            let once: BTreeSet<_> = clears.iter().map(|(picture, _)| picture).collect();
            assert_eq!(once.len(), clears.len(), "{clears:?}");
            counts.insert((i, reset), clears.len());
        }
    }
    let want = [((0, false), 8), ((0, true), 8), ((1, false), 3), ((1, true), 5), ((2, false), 3), ((2, true), 5)];
    assert_eq!(counts, BTreeMap::from(want));
    assert_eq!(History::default().next(&create(), &plain()).unwrap().1.bound("r_lanczos_lut"), None);
}

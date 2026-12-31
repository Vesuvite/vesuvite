//! What FSR gets of the same dispatch, value by value, and what it refuses. Below the recorder, so that the guard tests beside it stay as they are.

use super::super::*;

pub(super) const FITS: u32 = HDR | INVERTED | INFINITE | AUTO;
const REFUSED: &str = "FSR: refused a dispatch";

/// The choice as [`resetting`] leaves it once FSR is ready and chosen; everything behind it is the production way.
fn takes(upscaler: u32) {
    TAKEN.store(u64::from(0.5f32.to_bits()) | u64::from(upscaler) << UPSCALER_SHIFT, Relaxed);
}

/// A card without DLSS, FSR taken and the log listened to, in the child of the test `name`.
fn isolated_fsr(name: &str) -> Option<Card> {
    let card = isolated(&format!("card::fsr::{name}"), &[("VSV_DLSS_JITTER", "negate"), ("VSV_DLSS_PRESET", "k")])?;
    BACKEND_READY.store(false, Relaxed);
    takes(FSR);
    crate::test_log::listen();
    Some(card)
}

/// The code the title gets for a context, and the handle, which it always gets.
pub(super) fn asks(flags: u32) -> (u32, Made) {
    let words = [CREATE_UPSCALE, 0, u64::from(flags) | 1280 << 32, 720 | 2560 << 32, 1440, 0];
    let mut made = std::ptr::null_mut();
    let code = create_context(&raw mut made, words.as_ptr().cast(), std::ptr::null());
    assert!(!made.is_null());
    (code, Made(made))
}

pub(super) fn fits() -> Made {
    Made::new(FITS, [1280, 720], [2560, 1440])
}

pub(super) fn created_fsr() -> UpscalerCreateDesc {
    UpscalerCreateDesc {
        kind: UpscalerKind::Fsr,
        render_width: 1280,
        render_height: 720,
        output_width: 2560,
        output_height: 1440,
        hdr: true,
        depth_inverted: true,
        auto_exposure: true,
        mv_jittered: false,
        depth_infinite: true,
        mv_at_output: false,
        preset: 0,
    }
}

/// Refused: nothing told, an error for the title, a fault more; and the next dispatch is a reset.
fn is_refused(card: Card, made: &mut Made, list: &WaitingList, given: &Given, good: &Given) {
    let before = FSR_REFUSED.get() + FSR_MASK_FAILED.get();
    assert_eq!(made.dispatches(list, given), 1);
    assert_eq!(card.told(), []);
    assert_eq!(FSR_REFUSED.get() + FSR_MASK_FAILED.get(), before + 1);
    for reset in [true, false] {
        assert_eq!(made.dispatches(list, good), 0);
        assert_eq!(card.told(), [Told::Evaluate(1, UpscalerEvalDesc { reset, ..evaluated(good) })]);
    }
}

#[test]
fn a_frame_field_by_field() {
    let Some(card) = isolated_fsr("a_frame_field_by_field") else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), fits());
    assert!(!ready(DLSS) && !ready(FSR));
    crate::dlssfg::generates_for_test();
    let plain = evaluated(&given);
    assert_eq!((plain.jitter, plain.sharpness), ([0.25, -0.125], 0.0), "the title's jitter, whatever VSV_DLSS_JITTER says");
    assert_eq!(made.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Create(created_fsr()), Told::Evaluate(1, UpscalerEvalDesc { reset: true, ..plain })]);
    assert_eq!(made.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Evaluate(1, plain)]);
    assert_eq!(made.dispatches(&list, &Given { reset: true, ..given }), 0);
    assert_eq!(card.told(), [Told::Evaluate(1, UpscalerEvalDesc { reset: true, ..plain })]);

    crate::sharpen::ask(0.5);
    let others = Given { sharpen: (0, 0.0), pre_exposure: 0.0, frame_ms: 33.0, near: 0.0, far: 7.0, fov: 0.5, metres: 0.0, flags: 2, ..given };
    let camera = UpscalerCamera { near: 0.0, far: 7.0, fov: 0.5, metres: 0.0 };
    let wanted = UpscalerEvalDesc { sharpness: 0.5, pre_exposure: 1.0, frame_ms: 33.0, camera, ..plain };
    for _ in 0..2 {
        assert_eq!(made.dispatches(&list, &others), 0);
        assert_eq!(card.told(), [Told::Evaluate(1, wanted)], "the player's strength, and no Image Scaling behind it");
    }
    assert_eq!(crate::test_log::lines_with("FSR: a dispatch has FidelityFX flags FSR has no input for").len(), 1);

    let frame = crate::titlecopy::Frame::for_test(1);
    crate::list::with_state(list.this(), |host, _| {
        host.framegen.given(frame);
        crate::dlssfg::sent(&host.framegen);
    });
    assert_eq!(crate::dlssfg::taken_for_test(frame), None, "frame generation gets nothing");
    assert!(!card.commands().iter().any(|c| c.starts_with("copy_image_whole")));
    assert_eq!(crate::test_log::lines_with("DLSS"), [""; 0]);
}

#[test]
fn output_and_render_sizes() {
    let Some(card) = isolated_fsr("output_and_render_sizes") else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), fits());
    let plain = evaluated(&given);
    let unsized_output = Given { upscale: [0, 0], ..given };
    assert_eq!(made.dispatches(&list, &unsized_output), 0);
    assert_eq!(card.told(), [Told::Create(created_fsr()), Told::Evaluate(1, UpscalerEvalDesc { reset: true, ..plain })], "0x0 is the context's maximum");
    for same in [given, unsized_output] {
        assert_eq!(made.dispatches(&list, &same), 0);
        assert_eq!(card.told(), [Told::Evaluate(1, plain)], "and the same feature as the maximum written out");
    }
    assert_eq!(made.dispatches(&list, &Given { render: [960, 540], ..given }), 0);
    assert_eq!(card.told(), [Told::Evaluate(1, UpscalerEvalDesc { render_size: [960, 540], ..plain })]);

    for upscale in [[0, 1080], [1920, 0], [2561, 1440], [2560, 1441]] {
        is_refused(card, &mut made, &list, &Given { upscale, ..given }, &given);
    }
    for render in [[0, 0], [0, 720], [1280, 0], [1281, 720], [1280, 721]] {
        is_refused(card, &mut made, &list, &Given { render, ..given }, &given);
    }
    assert_eq!(FSR_REFUSED.get(), 9);
    let said = crate::test_log::lines_with(REFUSED);
    assert_eq!(said.len(), 4, "at 1, 2, 4 and 8: {said:?}");
    assert!(said[0].starts_with("WARN ") && said[0].contains("a side of the output size is 0: render 1280x720 of 1280x720, output 0x1080 of 2560x1440"), "{said:?}");

    let smaller = Given { upscale: [1920, 1080], ..given };
    assert_eq!(made.dispatches(&list, &smaller), 0);
    let wanted = UpscalerCreateDesc { output_width: 1920, output_height: 1080, ..created_fsr() };
    assert_eq!(card.told(), [Told::Create(wanted), Told::Evaluate(2, UpscalerEvalDesc { reset: true, ..plain })]);
}

#[test]
fn motion_vector_scales() {
    let Some(card) = isolated_fsr("motion_vector_scales") else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), fits());
    assert_eq!(made.dispatches(&list, &given), 0);
    card.told();
    for scale in [[0.0, 0.0], [-0.0, 3.0], [1e-30, -4096.0]] {
        assert_eq!(made.dispatches(&list, &Given { scale, ..given }), 0);
        let told = card.told();
        let [Told::Evaluate(1, eval)] = &told[..] else { panic!("{told:?}") };
        assert_eq!(eval.mv_scale.map(f32::to_bits), scale.map(f32::to_bits), "unchanged in every bit");
        assert_eq!(*eval, UpscalerEvalDesc { mv_scale: scale, ..evaluated(&given) });
    }
    for scale in [[f32::NAN, 720.0], [-1280.0, f32::NAN], [f32::INFINITY, 720.0], [-1280.0, f32::NEG_INFINITY]] {
        is_refused(card, &mut made, &list, &Given { scale, ..given }, &given);
    }
    assert!(crate::test_log::lines_with(REFUSED)[0].contains("the motion vector scale is not finite"));
}

#[test]
fn masks_absent_there_and_not_resolvable() {
    let Some(card) = isolated_fsr("masks_absent_there_and_not_resolvable") else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), fits());
    assert_eq!(made.dispatches(&list, &given), 0);
    card.told();
    let (absent, there, there_too, broken) = (std::ptr::null(), texture(61, 1), texture(61, 1), buffer());
    let mut refused = 0;
    for reactive in [absent, there, broken] {
        for transparency in [absent, there_too, broken] {
            let masked = Given { reactive, transparency, ..given };
            if reactive == broken || transparency == broken {
                is_refused(card, &mut made, &list, &masked, &given);
                refused += 1;
                continue;
            }
            assert_eq!(made.dispatches(&list, &masked), 0);
            let picture = |of: This| (!of.is_null()).then(|| image(of));
            let wanted = UpscalerEvalDesc { reactive: picture(reactive), transparency: picture(transparency), ..evaluated(&given) };
            assert_eq!(card.told(), [Told::Evaluate(1, wanted)]);
        }
    }
    assert_ne!(image(there), image(there_too));
    assert_eq!((refused, FSR_MASK_FAILED.get(), FSR_REFUSED.get()), (5, 5, 0));
    let said = crate::test_log::lines_with(REFUSED);
    assert!(said.len() == 1 && said[0].contains("input=\"transparency mask\""), "{said:?}");
}

#[test]
fn exposure_with_and_without_auto_exposure() {
    let Some(card) = isolated_fsr("exposure_with_and_without_auto_exposure") else { return };
    let (list, given) = (WaitingList::new(), Given::new());
    let (there, broken) = (Given { exposure: texture(41, 0), ..given }, Given { exposure: buffer(), ..given });
    let plain = evaluated(&given);

    let mut made = fits();
    assert_eq!(made.dispatches(&list, &given), 0);
    card.told();
    card.commands();
    assert_eq!(made.dispatches(&list, &given), 0);
    card.told();
    let commands = card.commands();
    for unread in [there, broken] {
        assert_eq!(made.dispatches(&list, &unread), 0);
        assert_eq!(card.told(), [Told::Evaluate(1, plain)], "auto exposure: not looked at");
        assert_eq!(card.commands(), commands, "nor touched");
    }
    drop(made);
    card.told();

    let mut made = Made::new(FITS & !AUTO, [1280, 720], [2560, 1440]);
    assert_eq!(made.dispatches(&list, &given), 0);
    let by_texture = UpscalerCreateDesc { auto_exposure: false, ..created_fsr() };
    assert_eq!(card.told(), [Told::Create(by_texture), Told::Evaluate(2, UpscalerEvalDesc { reset: true, ..plain })], "none given is zero exposure, not auto exposure");
    assert_eq!(made.dispatches(&list, &there), 0);
    assert_eq!(card.told(), [Told::Evaluate(2, UpscalerEvalDesc { exposure: Some(image(there.exposure)), ..plain })]);
    assert_eq!(made.dispatches(&list, &broken), 1);
    assert_eq!((card.told(), FSR_REFUSED.get(), EXPOSURE_FAILED.get()), (vec![], 1, 0));
    assert_eq!(made.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Evaluate(2, UpscalerEvalDesc { reset: true, ..plain })]);
}

#[test]
fn context_flags_without_a_shader() {
    let Some(card) = isolated_fsr("context_flags_without_a_shader") else { return };
    let (list, given) = (WaitingList::new(), Given::new());
    let refused = "upscaler: refused the title's FidelityFX context";
    let bare = UpscalerCreateDesc { auto_exposure: false, depth_infinite: false, ..created_fsr() };
    for (flags, wanted) in [
        (HDR | INVERTED, bare),
        (HDR | INVERTED | INFINITE, UpscalerCreateDesc { depth_infinite: true, ..bare }),
        (HDR | INVERTED | AUTO, UpscalerCreateDesc { auto_exposure: true, ..bare }),
        (HDR | INVERTED | 0x40, bare),
    ] {
        let (code, mut made) = asks(flags);
        assert_eq!((code, made.dispatches(&list, &given)), (0, 0));
        assert_eq!(card.told()[0], Told::Create(wanted), "{flags:#x}");
    }
    assert_eq!(crate::test_log::lines_with(refused), [""; 0]);
    card.told();

    for (flags, named) in [
        (FITS & !HDR, "without HIGH_DYNAMIC_RANGE (0x1)"),
        (FITS & !INVERTED, "without DEPTH_INVERTED (0x8)"),
        (FITS | 0x02, "with DISPLAY_RESOLUTION_MOTION_VECTORS (0x2)"),
        (FITS | JITTERED, "with MOTION_VECTORS_JITTER_CANCELLATION (0x4)"),
        (FITS | 0x180, "with flags not known here (0x180)"),
        (0x06, "without HIGH_DYNAMIC_RANGE (0x1), without DEPTH_INVERTED (0x8), with DISPLAY_RESOLUTION_MOTION_VECTORS (0x2), with MOTION_VECTORS_JITTER_CANCELLATION (0x4)"),
    ] {
        assert_eq!(fsr_flag_misfit(flags).as_deref(), Some(named));
        let (code, mut made) = asks(flags);
        assert_eq!((code, made.dispatches(&list, &given)), (1, 1), "{flags:#x}");
        assert_eq!(card.told(), []);
    }
    assert_eq!((CONTEXT_REFUSED.get(), UNANSWERED.get()), (6, 6));
    let said = crate::test_log::lines_with(refused);
    assert_eq!(said.len(), 3, "at 1, 2 and 4: {said:?}");
    assert!(said[0].starts_with("WARN ") && said[0].contains("without HIGH_DYNAMIC_RANGE (0x1)"), "{said:?}");
}

#[test]
fn a_context_while_the_titles_own_was_chosen() {
    let Some(card) = isolated_fsr("a_context_while_the_titles_own_was_chosen") else { return };
    let (list, given) = (WaitingList::new(), Given::new());
    BACKEND_READY.store(true, Relaxed);
    for (upscaler, faults) in [(OWN, 1), (DITTO, 1)] {
        takes(upscaler);
        let (code, mut made) = asks(FITS);
        assert_eq!((code, made.dispatches(&list, &given)), (1, 1), "DLSS is ready and is not taken instead");
        assert_eq!(card.told(), []);
        assert_eq!((CONTEXT_REFUSED.get(), UNANSWERED.get()), (faults, faults));
    }
    assert!(crate::test_log::lines_with("refused the title's FidelityFX context")[0].contains("the title's own upscaler was chosen"));
}

#[test]
fn what_the_card_does_not_have_or_refuses() {
    let Some(card) = isolated_fsr("what_the_card_does_not_have_or_refuses") else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), fits());
    assert_eq!(made.dispatches(&list, &given), 0);
    card.told();
    for lacks in [
        Given { color: buffer(), ..given },
        Given { depth: std::ptr::null(), ..given },
        Given { vectors: buffer(), ..given },
        Given { output: std::ptr::null(), ..given },
    ] {
        is_refused(card, &mut made, &list, &lacks, &given);
    }
    assert!(crate::test_log::lines_with(REFUSED)[0].contains("no host image for colour"));

    let plain = evaluated(&given);
    card.refuses(false, true);
    assert_eq!(made.dispatches(&list, &given), 1);
    assert_eq!((card.told(), FSR_REFUSED.get()), (vec![Told::Evaluate(1, plain)], 5));
    card.refuses(true, false);
    let other = Given { upscale: [1920, 1080], ..given };
    assert_eq!(made.dispatches(&list, &other), 1);
    let wanted = UpscalerCreateDesc { output_width: 1920, output_height: 1080, ..created_fsr() };
    assert_eq!((card.told(), FSR_REFUSED.get()), (vec![Told::Create(wanted)], 6));
    card.refuses(false, false);
    assert_eq!(made.dispatches(&list, &other), 0);
    assert_eq!(
        (card.told(), FSR_REFUSED.get()),
        (vec![Told::Create(wanted), Told::Evaluate(2, UpscalerEvalDesc { reset: true, ..plain })], 6),
        "retried and wrote output"
    );
}

#[test]
fn the_first_line_names_fsr() {
    let Some(_) = isolated_fsr("the_first_line_names_fsr") else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), fits());
    for _ in 0..2 {
        assert_eq!(made.dispatches(&list, &Given { upscale: [0, 0], ..given }), 0);
    }
    let lines = crate::test_log::lines_with("first upscaler dispatch");
    let [line] = &lines[..] else { panic!("{lines:?}") };
    for part in ["upscaler=\"FSR\" context_flags=0x39", "jitter=0.25 -0.125 jitter_passed=0.25 -0.125", "upscale=0x0"] {
        assert!(line.contains(part), "{part}: {line}");
    }
}

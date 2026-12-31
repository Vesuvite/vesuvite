//! T13 of FSR-SPEC.md: every row of the table in section 6, the words of each, and that nothing decides beside [`Ready::choose`].

use vesuvite_core::i18n::{format, text};

use super::*;
use vesuvite_gpu_abi::UpscalerKind;

const NVIDIA: Ready = Ready { dlss: true, fsr: true, ditto: false, nvidia: true, fsr_by_default: false };
const NO_FILE: Ready = Ready { dlss: false, ..NVIDIA };
const OTHER: Ready = Ready { nvidia: false, ..NO_FILE };
const NO_STORAGE: Ready = Ready { fsr: false, ..OTHER };
const FILE: &str = "DLSS needs a file.";

/// What a player on `ready` is told; the reasons are those `run.rs` and the backend give there.
fn told(ready: Ready, asked: Option<u32>) -> (Words, (bool, String)) {
    let missing = match asked.unwrap_or(DLSS) {
        DLSS if ready == NVIDIA => None,
        DLSS if ready.nvidia => Some(FILE),
        DLSS => Some("non-NVIDIA Vulkan device"),
        FSR if !ready.fsr => Some("FSR needs storage images"),
        DITTO => Some("unavailable on Vulkan"),
        _ => None,
    };
    let why = Reasons {
        file: (ready.nvidia && !ready.dlss && matches!(asked, None | Some(DLSS))).then(|| FILE.to_owned()),
        missing: missing.map(str::to_owned),
        version: ready.fsr.then(|| "3.1.4".to_owned()),
        not_used: None,
        fsr_failed: None,
    };
    (words(asked, &ready, &why), reason(asked, &ready, &why))
}

#[test]
fn every_row_of_the_table_with_both_values_of_the_constant() {
    let (own, offer, untested) = (text("status.own_answers"), text("status.fsr_can_be_chosen"), text("status.fsr_untested"));
    let gone = |upscaler: &str, why: &str| format("status.upscaler_missing", &[&upscaler, &why]);
    let (dlss, fsr) = (text("status.dlss_answers").to_owned(), format("status.fsr_version_answers", &[&"3.1.4"]));
    let not_nvidia = gone("DLSS", "non-NVIDIA Vulkan device");
    let ditto = gone("DittoSR", "unavailable on Vulkan");
    let storage = gone("FSR", "FSR needs storage images");
    let (half, two_thirds) = (0.5, 2.0 / 3.0);
    let both = [false, true];
    let choose_untested = format!("{offer} {untested}");
    let file_offer = format!("{FILE} {offer}");
    // Card, setting, constant; upscaler, scale; note, line; whether the log warns, and a part of its reason.
    type Row<'a> = (Ready, Option<u32>, &'a [bool], u32, f32, &'a str, &'a str, bool, &'a str);
    let rows: &[Row] = &[
        (NVIDIA, None, &both, DLSS, half, "", &dlss, false, "DLSS is there"),
        (NVIDIA, Some(DLSS), &both, DLSS, half, "", &dlss, false, "the settings name it"),
        (NO_FILE, None, &[false], OWN, half, &file_offer, own, false, "FSR 3.1.4 can be chosen"),
        (NO_FILE, None, &[true], FSR, two_thirds, FILE, &fsr, false, FILE),
        (NO_FILE, Some(DLSS), &both, OWN, half, FILE, own, true, FILE),
        (OTHER, None, &both, OWN, half, &choose_untested, own, false, "can be chosen; FSR is untested"),
        (OTHER, Some(DLSS), &both, OWN, half, &not_nvidia, own, true, "non-NVIDIA Vulkan device"),
        (OTHER, Some(FSR), &both, FSR, two_thirds, untested, &fsr, true, "untested on this maker's cards"),
        (NVIDIA, Some(FSR), &both, FSR, two_thirds, "", &fsr, false, "the settings name it"),
        (NO_FILE, Some(FSR), &both, FSR, two_thirds, "", &fsr, false, "the settings name it"),
        (NVIDIA, Some(OWN), &both, OWN, half, "", "", false, "the settings name it"),
        (NO_FILE, Some(OWN), &both, OWN, half, "", "", false, "the settings name it"),
        (OTHER, Some(OWN), &both, OWN, half, "", "", false, "the settings name it"),
        (NVIDIA, Some(DITTO), &both, OWN, half, &ditto, own, true, "DittoSR is not there: unavailable on Vulkan"),
        (OTHER, Some(DITTO), &both, OWN, half, &ditto, own, true, "DittoSR is not there"),
        (NO_STORAGE, Some(FSR), &both, OWN, half, &storage, own, true, "FSR needs storage images"),
        (NO_STORAGE, None, &both, OWN, half, "", own, false, "DLSS is not there"),
    ];
    for &(ready, asked, constants, upscaler, scale, note, line, warns, why) in rows {
        for &fsr_by_default in constants {
            let ready = Ready { fsr_by_default, ..ready };
            let choice = ready.choose(asked, None);
            assert_eq!((choice.upscaler, choice.scale), (upscaler, scale), "{ready:?} {asked:?}");
            let by_hand = ready.choose(asked, Some(0.77));
            assert_eq!((by_hand.upscaler, by_hand.scale), (upscaler, 0.77), "{ready:?} {asked:?}");
            let (said, log) = told(Ready { fsr_by_default, ..ready }, asked);
            assert_eq!((said.note.as_deref().unwrap_or(""), said.line.as_str()), (note, line), "{ready:?} {asked:?}");
            assert_eq!(log.0, warns, "{ready:?} {asked:?}: {}", log.1);
            assert!(log.1.contains(why), "{ready:?} {asked:?}: {}", log.1);
        }
    }
}

#[test]
fn the_default_is_named_after_what_it_is() {
    for ready in [NVIDIA, NO_FILE, OTHER, NO_STORAGE] {
        assert_eq!(default_key_for(&ready), "menu.default.dlss_or_own");
        let on = Ready { fsr_by_default: true, ..ready };
        assert_eq!(default_key_for(&on), if ready.nvidia { "menu.default.dlss_or_fsr" } else { "menu.default.dlss_or_own" });
    }
}

#[test]
fn a_run_without_the_upscalers_hooks_says_why_and_what_runs() {
    let none = Ready { dlss: false, fsr: false, ..NVIDIA };
    let why = Reasons { not_used: Some("no hook".into()), ..Reasons::default() };
    let there = format("status.not_there", &[&"no hook"]);
    let own = text("status.own_answers");
    assert_eq!(words(None, &none, &why), Words { note: None, line: format!("{own} {there}") });
    assert_eq!(words(Some(OWN), &none, &why), Words { note: None, line: there });
    let asked = words(Some(FSR), &none, &why);
    assert_eq!(asked, Words { note: Some(format("status.upscaler_missing", &[&"FSR", &"no hook"])), line: own.to_owned() });
    assert!(reason(Some(FSR), &none, &why).0);
}

/// True in a process of its own, where FSR is ready, nothing is set and the log is listened to.
fn alone(name: &str) -> bool {
    let test = format!("dlss::choice::tests::{name}");
    let inside = crate::test_child::run_in_isolated_child_with("VSV_TEST_UPSCALER_CHOICE", &test, |child| {
        child.env_remove("VSV_UPSCALER");
    });
    if inside {
        reset_hooked(Box::leak(Box::new(0u8)) as *mut u8 as usize);
        render_thread_hooked();
        reset_callback_hooked();
        crate::fsr::ready_for_test();
        crate::test_log::listen();
    }
    inside
}

/// A context as the title makes one; the code it gets and who answers it.
fn context() -> (u32, Option<UpscalerKind>) {
    let flags = u64::from(FFX_HDR | FFX_DEPTH_INVERTED | FFX_AUTO_EXPOSURE);
    let words = [CREATE_UPSCALE, 0, flags | 1280 << 32, 720 | 2560 << 32, 1440, 0];
    let mut made = std::ptr::null_mut();
    let code = create_context(&raw mut made, words.as_ptr().cast(), std::ptr::null());
    // SAFETY: the handle `create_context` has just written.
    let kind = unsafe { &*made.cast::<super::super::Context>() }.kind;
    destroy_context(&raw mut made, std::ptr::null());
    (code, kind)
}

#[test]
fn with_fsr_ready_and_nothing_set_pick_size_menu_and_context_say_the_titles_own() {
    if !alone("with_fsr_ready_and_nothing_set_pick_size_menu_and_context_say_the_titles_own") {
        return;
    }
    assert!(Ready::now().fsr && !Ready::now().dlss);
    resetting();
    assert!(!answers());
    assert_eq!((upscaler(), render_size(3840, 2160)), (OWN, (1920, 1088)));
    assert!(status().contains(text("status.own_answers")) && line() == text("status.own_answers"), "{}", status());
    assert_eq!(context(), (FFX_ERROR, None));
}

#[test]
fn the_size_the_title_gets_follows_the_upscaler_and_a_refused_wish_is_a_warning() {
    if !alone("the_size_the_title_gets_follows_the_upscaler_and_a_refused_wish_is_a_warning") {
        return;
    }
    BACKEND_READY.store(true, Relaxed);
    resetting();
    assert_eq!(default_scale(), 0.5);
    assert_eq!(render_size(3840, 2160), (1920, 1088));
    let lines = || crate::test_log::lines_with("upscaler: the settings' choice");
    let dlss = format!("INFO {AT_RESET} upscaler=\"DLSS\" scale=0.5");
    assert_eq!(lines(), [dlss], "DLSS's line is the one it always had");
    ask_upscaler(Some(FSR));
    assert_eq!(render_size(3840, 2160), (1920, 1088), "until the title's frame reset");
    assert_eq!(lines().len(), 1);
    resetting();
    assert_eq!(default_scale() as f32, 2.0 / 3.0);
    assert_eq!(render_size(3840, 2160), (2560, 1440));
    assert!(lines().len() == 2 && lines()[1].starts_with("WARN") && lines()[1].contains("untested"), "{:?}", lines());
    ask_upscaler(Some(DITTO));
    resetting();
    assert!(lines().len() == 3 && lines()[2].starts_with("WARN") && lines()[2].contains("DittoSR is not there"), "{:?}", lines());
    // What runs stays the same, so no reset comes: said at once, and once.
    BACKEND_READY.store(false, Relaxed);
    ask_upscaler(Some(DLSS));
    ask_upscaler(Some(DLSS));
    assert!(lines().len() == 4 && lines()[3].starts_with("WARN") && lines()[3].contains("DLSS is not there"), "{:?}", lines());
}

#[test]
fn no_order_of_switching_leaves_the_player_without_an_upscaler() {
    if !alone("no_order_of_switching_leaves_the_player_without_an_upscaler") {
        return;
    }
    let settings = [None, Some(OWN), Some(DLSS), Some(FSR)];
    let mut switched = 0;
    for dlss in [true, false] {
        BACKEND_READY.store(dlss, Relaxed);
        for order in 0..settings.len().pow(4) {
            TAKEN.store(NOT_TAKEN, Relaxed);
            ask_upscaler(None);
            resetting();
            let mut runs = upscaler();
            for step in 0..4 {
                let asked = settings[order / settings.len().pow(step) % settings.len()];
                ask_upscaler(asked);
                assert_eq!(upscaler(), runs, "a setting alone changes nothing before the title's reset");
                answered(runs);
                resetting();
                runs = upscaler();
                assert_eq!(runs, match asked {
                    Some(FSR) => FSR,
                    None | Some(DLSS) if dlss => DLSS,
                    _ => OWN,
                });
                answered(runs);
                switched += 1;
            }
        }
    }
    assert_eq!(switched, 2 * 256 * 4);
}

/// The title's own runs and is not told to make a context, or a context made now is answered by `runs`.
fn answered(runs: u32) {
    assert_eq!(answers(), runs != OWN);
    match runs {
        DLSS => assert_eq!(context(), (FFX_OK, Some(UpscalerKind::Dlss))),
        FSR => assert_eq!(context(), (FFX_OK, Some(UpscalerKind::Fsr))),
        _ => {}
    }
}

#[test]
fn default_fsr_on_nvidia_warns_and_shows_reason_when_withdrawn() {
    let gone = Ready { fsr: false, fsr_by_default: true, ..NO_FILE };
    let why = Reasons { file: Some(FILE.into()), missing: Some(FILE.into()), fsr_failed: Some("vram full".into()), ..Reasons::default() };
    let said = words(None, &gone, &why);
    assert_eq!(said.note.as_deref(), Some(format!("{FILE} {}", format("status.upscaler_missing", &[&"FSR", &"vram full"])).as_str()));
    assert_eq!(said.line, text("status.own_answers"));
    let (warns, log) = reason(None, &gone, &why);
    assert!(warns && log.contains("FSR is not there: vram full"), "{log}");
}

#[test]
fn reset_logs_the_choice_that_was_really_taken() {
    if !alone("reset_logs_the_choice_that_was_really_taken") {
        return;
    }
    ask_upscaler(Some(FSR));
    reset_with(|| {
        ask_upscaler(Some(OWN));
        ask_scale(Some(0.75));
    });
    assert_eq!((upscaler(), render_size(3840, 2160)), (FSR, (2560, 1440)));
    let lines = crate::test_log::lines_with(AT_RESET);
    assert_eq!(lines.len(), 1, "{lines:?}");
    let scale = format!("scale={}", f64::from(QUALITY));
    assert!(lines[0].contains("upscaler=\"FSR\"") && lines[0].contains(&scale) && !lines[0].contains("0.75"), "{lines:?}");
}

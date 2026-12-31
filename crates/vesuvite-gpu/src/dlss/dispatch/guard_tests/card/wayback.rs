//! FSR retry backoff, bounded fallback to the title's own upscaler, manual re-try, and real-call switching.

use vesuvite_core::i18n::{format, text};
use vesuvite_gpu_abi::BackendError;

use super::fsr::{FITS, asks, created_fsr, fits};
use super::super::*;

struct ResetFlag(Box<u8>);

impl ResetFlag {
    fn new() -> Self {
        let mut flag = Box::new(0u8);
        reset_hooked((&raw mut *flag) as usize);
        render_thread_hooked();
        reset_callback_hooked();
        Self(flag)
    }

    fn take(&mut self) -> bool {
        render_frame_begins();
        std::mem::replace(&mut *self.0, 0) != 0
    }
}

impl Drop for ResetFlag {
    fn drop(&mut self) {
        reset_hooked(0);
    }
}

fn isolated_wayback(name: &str, dlss_ready: bool, prepare_fsr: bool) -> Option<Card> {
    let card = isolated(&format!("card::wayback::{name}"), &[])?;
    BACKEND_READY.store(dlss_ready, Relaxed);
    if prepare_fsr {
        card.offers_fsr();
        crate::fsr::prepare(crate::ffx::Library::Amd).expect("FSR prepared");
    }
    crate::test_log::listen();
    Some(card)
}

fn start_fsr(name: &str) -> Option<(Card, ResetFlag, usize)> {
    let card = isolated_wayback(name, false, true)?;
    let reset = ResetFlag::new();
    ask_upscaler(Some(FSR));
    resetting();
    let before = crate::test_log::lines_with("upscaler: the settings' choice").len();
    assert!(Ready::now().fsr && answers() && upscaler() == FSR);
    Some((card, reset, before))
}

fn assert_handed_back(card: Card, made: &mut Made, list: &WaitingList, given: &Given, reset: &mut ResetFlag, log_before: usize, reason: &str) {
    assert!(!Ready::now().fsr, "FSR should count as not there");
    assert_eq!(made.dispatches(list, given), 1, "extra dispatch before reset fails");
    assert_eq!(card.told(), [], "withdrawn FSR does not touch the backend");
    let expected_note = format("status.upscaler_missing", &[&"FSR", &reason]);
    assert_eq!(note().as_deref(), Some(expected_note.as_str()));
    assert_eq!(line(), text("status.waits_frame_reset"));
    assert!(reset.take(), "title must be asked for a frame reset");
    resetting();
    assert!(!answers() && upscaler() == OWN);
    assert_eq!(note().as_deref(), Some(expected_note.as_str()));
    assert_eq!(line(), text("status.own_answers"));
    assert!(!reset.take(), "reset settled");
    let added = crate::test_log::lines_with("upscaler: the settings' choice")[log_before..].to_vec();
    let warns: Vec<_> = added.iter().filter(|l| l.starts_with("WARN ")).collect();
    assert_eq!(warns.len(), 1, "expected one warning in the log: {added:?}");
    assert!(warns[0].contains("upscaler=\"the title's own\"") && warns[0].contains(reason), "{warns:?}");
}

#[test]
fn fails_once_then_works() {
    let Some((card, mut reset, log_before)) = start_fsr("fails_once_then_works") else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), fits());
    card.refuse_with(Some(BackendError::OutOfMemory("vram full".into())), None);
    assert_eq!(made.dispatches(&list, &given), 1);
    assert_eq!(card.told(), [Told::Create(created_fsr())]);
    assert!(Ready::now().fsr && !reset.take());

    card.refuses(false, false);
    assert_eq!(made.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Create(created_fsr()), Told::Evaluate(1, UpscalerEvalDesc { reset: true, ..evaluated(&given) })]);
    assert_eq!(made.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Evaluate(1, evaluated(&given))]);
    assert!(Ready::now().fsr && answers() && !reset.take());
    assert_eq!(crate::test_log::lines_with("upscaler: the settings' choice").len(), log_before);
}

#[test]
fn fails_for_ever() {
    let Some((card, mut reset, log_before)) = start_fsr("fails_for_ever") else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), fits());
    let err = BackendError::OutOfMemory("vram full".into());
    card.refuse_with(Some(err.clone()), None);
    let mut attempts = Vec::new();
    for n in 1..=crate::fsr::UNWRITTEN_LIMIT {
        assert_eq!(made.dispatches(&list, &given), 1);
        let told = card.told();
        if !told.is_empty() {
            assert_eq!(told, [Told::Create(created_fsr())]);
            attempts.push(n);
        }
        if n < crate::fsr::UNWRITTEN_LIMIT {
            assert!(Ready::now().fsr && !reset.take(), "gave up early at dispatch {n}");
        }
    }
    assert_eq!(attempts, [1, 2, 4, 8, 16, 32], "creation retries must back off in powers of two");
    assert_handed_back(card, &mut made, &list, &given, &mut reset, log_before, &err.to_string());
}

#[test]
fn refuses_every_frame() {
    let Some((card, mut reset, log_before)) = start_fsr("refuses_every_frame") else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), fits());
    let err = BackendError::InvalidArgument("FSR: the output (R8G8B8A8_SRGB, 2560x1440) lacks storage write".into());
    card.refuse_with(None, Some(err.clone()));
    for n in 1..=crate::fsr::UNWRITTEN_LIMIT {
        assert_eq!(made.dispatches(&list, &given), 1);
        card.told();
        if n < crate::fsr::UNWRITTEN_LIMIT {
            assert!(Ready::now().fsr && !reset.take(), "gave up early at dispatch {n}");
        }
    }
    assert_handed_back(card, &mut made, &list, &given, &mut reset, log_before, &err.to_string());
}

#[test]
fn works_then_fails_for_ever() {
    let Some((card, mut reset, log_before)) = start_fsr("works_then_fails_for_ever") else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), fits());
    for _ in 0..3 {
        assert_eq!(made.dispatches(&list, &given), 0);
        card.told();
    }
    let err = BackendError::Other("descriptor ring exhausted".into());
    card.refuse_with(None, Some(err.clone()));
    for n in 1..=crate::fsr::UNWRITTEN_LIMIT {
        assert_eq!(made.dispatches(&list, &given), 1);
        card.told();
        if n < crate::fsr::UNWRITTEN_LIMIT {
            assert!(Ready::now().fsr && !reset.take(), "gave up early at dispatch {n}");
        }
    }
    assert_handed_back(card, &mut made, &list, &given, &mut reset, log_before, &err.to_string());
}

#[test]
fn a_success_between_failures() {
    let Some((card, mut reset, log_before)) = start_fsr("a_success_between_failures") else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), fits());
    let err = BackendError::Other("transient evaluate failure".into());
    card.refuse_with(None, Some(err.clone()));
    for _ in 1..crate::fsr::UNWRITTEN_LIMIT {
        assert_eq!(made.dispatches(&list, &given), 1);
        card.told();
    }
    assert!(Ready::now().fsr && !reset.take());

    card.refuses(false, false);
    assert_eq!(made.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Evaluate(1, UpscalerEvalDesc { reset: true, ..evaluated(&given) })]);

    card.refuse_with(None, Some(err.clone()));
    for _ in 1..crate::fsr::UNWRITTEN_LIMIT {
        assert_eq!(made.dispatches(&list, &given), 1);
        card.told();
        assert!(Ready::now().fsr && !reset.take(), "a single success must reset the count");
    }
    assert_eq!(made.dispatches(&list, &given), 1);
    card.told();
    assert_handed_back(card, &mut made, &list, &given, &mut reset, log_before, &err.to_string());
}

#[test]
fn permanent_create_failure_gives_up_at_once() {
    let Some((card, mut reset, log_before)) = start_fsr("permanent_create_failure_gives_up_at_once") else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), fits());
    let err = BackendError::Unsupported("FSR: this card's R8_UNORM cannot clear".into());
    card.refuse_with(Some(err.clone()), None);
    assert_eq!(made.dispatches(&list, &given), 1);
    assert_eq!(card.told(), [Told::Create(created_fsr())]);
    assert_handed_back(card, &mut made, &list, &given, &mut reset, log_before, &err.to_string());
}

#[test]
fn permanent_evaluate_failure_gives_up_at_once() {
    let Some((card, mut reset, log_before)) = start_fsr("permanent_evaluate_failure_gives_up_at_once") else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), fits());
    let err = BackendError::Unsupported("FSR's programs are not made".into());
    card.refuse_with(None, Some(err.clone()));
    assert_eq!(made.dispatches(&list, &given), 1);
    assert_eq!(card.told().len(), 2);
    assert_handed_back(card, &mut made, &list, &given, &mut reset, log_before, &err.to_string());
}

#[test]
fn permanent_context_flag_misfit_gives_up_at_once() {
    let Some((card, mut reset, log_before)) = start_fsr("permanent_context_flag_misfit_gives_up_at_once") else { return };
    let (list, given) = (WaitingList::new(), Given::new());
    let (code, mut made) = asks(FITS & !HDR);
    assert_eq!(code, 1);
    assert_handed_back(card, &mut made, &list, &given, &mut reset, log_before, "no FSR shaders for a context without HIGH_DYNAMIC_RANGE (0x1)");
}

#[test]
fn choosing_fsr_again_gives_it_a_new_try() {
    let Some((card, mut reset, log_before)) = start_fsr("choosing_fsr_again_gives_it_a_new_try") else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), fits());
    let err = BackendError::Unsupported("temporary failure mode".into());
    card.refuse_with(Some(err.clone()), None);
    assert_eq!(made.dispatches(&list, &given), 1);
    card.told();
    assert_handed_back(card, &mut made, &list, &given, &mut reset, log_before, &err.to_string());
    drop(made);

    card.refuses(false, false);
    ask_upscaler(Some(OWN));
    ask_upscaler(Some(FSR));
    assert!(!Ready::now().fsr, "withdrawal ends only at resetting()");
    assert_eq!(line(), text("status.waits_frame_reset"));
    assert!(reset.take(), "re-choosing FSR asks for a frame reset");
    resetting();
    assert!(Ready::now().fsr && answers() && upscaler() == FSR);
    let mut fresh = fits();
    assert_eq!(fresh.dispatches(&list, &given), 0);
    assert_eq!(
        card.told(),
        [Told::Create(created_fsr()), Told::Evaluate(1, UpscalerEvalDesc { reset: true, ..evaluated(&given) })]
    );
    assert_eq!(line(), format("status.fsr_version_answers", &[&"3.1.4"]));
}

#[test]
fn unprepared_fsr_stays_unavailable_when_chosen_again() {
    let Some(_) = isolated_wayback("unprepared_fsr_stays_unavailable_when_chosen_again", false, false) else { return };
    missing(FSR, "no storage images");
    ask_upscaler(Some(FSR));
    resetting();
    assert!(!Ready::now().fsr && !answers() && upscaler() == OWN);
    ask_upscaler(Some(OWN));
    ask_upscaler(Some(FSR));
    assert!(!Ready::now().fsr && !answers() && upscaler() == OWN);
    assert_eq!(note().as_deref(), Some(format("status.upscaler_missing", &[&"FSR", &"no storage images"]).as_str()));
}

#[test]
fn off_dlss_fsr_off_with_equal_render_scales() {
    let Some(card) = isolated_wayback("off_dlss_fsr_off_with_equal_render_scales", true, true) else { return };
    let mut reset = ResetFlag::new();
    let (list, given) = (WaitingList::new(), Given::new());
    let out = image(given.output);
    let writes_with = |told: &[Told], kind: UpscalerKind| {
        assert_eq!(told.len(), 2, "{told:?}");
        assert!(matches!(&told[0], Told::Create(desc) if desc.kind == kind), "{told:?}");
        assert!(matches!(&told[1], Told::Evaluate(_, eval) if eval.output == out && eval.reset), "{told:?}");
    };
    ask_scale(Some(0.5));
    ask_upscaler(Some(OWN));
    resetting();
    assert!(!answers() && upscaler() == OWN && render_size(3840, 2160) == (1920, 1088));

    ask_upscaler(Some(DLSS));
    assert!(reset.take(), "off -> DLSS must request frame reset even at equal render scale");
    resetting();
    assert!(answers() && upscaler() == DLSS && render_size(3840, 2160) == (1920, 1088));
    let mut dlss_ctx = Made::new(FITS, [1280, 720], [2560, 1440]);
    assert_eq!(dlss_ctx.dispatches(&list, &given), 0);
    writes_with(&card.told(), UpscalerKind::Dlss);

    ask_upscaler(Some(FSR));
    assert_eq!(dlss_ctx.dispatches(&list, &given), 0, "DLSS still writes until the reset");
    assert!(matches!(card.told().as_slice(), [Told::Evaluate(_, eval)] if eval.output == out));
    assert!(reset.take(), "DLSS -> FSR must request frame reset even at equal render scale");
    drop(dlss_ctx);
    resetting();
    assert!(answers() && upscaler() == FSR && render_size(3840, 2160) == (1920, 1088));
    let mut fsr_ctx = Made::new(FITS, [1280, 720], [2560, 1440]);
    assert_eq!(fsr_ctx.dispatches(&list, &given), 0);
    writes_with(&card.told(), UpscalerKind::Fsr);

    ask_upscaler(Some(OWN));
    assert_eq!(fsr_ctx.dispatches(&list, &given), 0, "FSR still writes until the reset");
    assert!(matches!(card.told().as_slice(), [Told::Evaluate(_, eval)] if eval.output == out));
    assert!(reset.take(), "FSR -> off must request frame reset even at equal render scale");
    drop(fsr_ctx);
    resetting();
    assert!(!answers() && upscaler() == OWN && render_size(3840, 2160) == (1920, 1088));
    assert!(!reset.take());
}

fn assert_missing_hook_hides_fsr_not_dlss(expected_reason: &str) {
    assert!(Ready::now().dlss, "DLSS's own offer must not change");
    assert!(!Ready::now().fsr, "FSR must not be offered without all reset hooks");
    ask_upscaler(Some(FSR));
    resetting();
    assert!(!answers() && upscaler() == OWN);
    assert_eq!(note().as_deref(), Some(format("status.upscaler_missing", &[&"FSR", &expected_reason]).as_str()));
    assert_eq!(line(), text("status.own_answers"));
    ask_upscaler(Some(DLSS));
    resetting();
    assert!(answers() && upscaler() == DLSS);
}

#[test]
fn missing_frame_post_hook_hides_fsr_not_dlss() {
    let Some(_) = isolated_wayback("missing_frame_post_hook_hides_fsr_not_dlss", true, true) else { return };
    let mut flag = Box::new(0u8);
    reset_hooked((&raw mut *flag) as usize);
    reset_callback_hooked();
    assert_missing_hook_hides_fsr_not_dlss("the title's frame-post hook is not installed");
    reset_hooked(0);
}

#[test]
fn missing_reset_request_hook_hides_fsr_not_dlss() {
    let Some(_) = isolated_wayback("missing_reset_request_hook_hides_fsr_not_dlss", true, true) else { return };
    render_thread_hooked();
    reset_callback_hooked();
    assert_missing_hook_hides_fsr_not_dlss("the title's frame-reset request address is not hooked");
}

#[test]
fn missing_reset_callback_hook_hides_fsr_not_dlss() {
    let Some(_) = isolated_wayback("missing_reset_callback_hook_hides_fsr_not_dlss", true, true) else { return };
    let mut flag = Box::new(0u8);
    reset_hooked((&raw mut *flag) as usize);
    render_thread_hooked();
    assert_missing_hook_hides_fsr_not_dlss("the title's frame-reset callback is not hooked");
    reset_hooked(0);
}

#[test]
fn title_never_resets_logs_error_once_and_probes_every_32nd_dispatch() {
    let Some((card, mut reset, _)) = start_fsr("title_never_resets_logs_error_once_and_probes_every_32nd_dispatch") else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), fits());
    let err = BackendError::OutOfMemory("vram full".into());
    card.refuse_with(Some(err.clone()), None);
    for _ in 0..crate::fsr::UNWRITTEN_LIMIT {
        assert_eq!(made.dispatches(&list, &given), 1);
        card.told();
    }
    assert!(!Ready::now().fsr);

    for _ in 1..crate::fsr::RESET_STUCK_LIMIT {
        assert!(reset.take());
        assert_eq!(made.dispatches(&list, &given), 1);
        assert_eq!(card.told(), []);
    }
    assert_eq!(crate::test_log::lines_with("ERROR ").len(), 0);
    assert_eq!(line(), text("status.waits_frame_reset"));

    // At frame RESET_STUCK_LIMIT: watchdog logs once, menu updates, and rescue probe bypasses backoff.
    assert!(reset.take());
    let errors = crate::test_log::lines_with("ERROR ");
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("restart") && errors[0].contains(&err.to_string()), "{errors:?}");
    assert_eq!(line(), text("status.taken_next_start"));
    assert_eq!(made.dispatches(&list, &given), 1);
    assert_eq!(card.told(), [Told::Create(created_fsr())]);

    for _ in 1..crate::fsr::RESCUE_STRIDE {
        assert!(reset.take());
        assert_eq!(made.dispatches(&list, &given), 1);
        assert_eq!(card.told(), []);
    }
    // Next 32nd dispatch succeeds and writes a late picture without undoing withdrawal.
    card.refuses(false, false);
    assert!(reset.take());
    assert_eq!(made.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Create(created_fsr()), Told::Evaluate(1, UpscalerEvalDesc { reset: true, ..evaluated(&given) })]);
    assert!(!Ready::now().fsr && reset.take(), "a late picture must not undo withdrawal");
    assert_eq!(note().as_deref(), Some(format("status.upscaler_missing", &[&"FSR", &err.to_string()]).as_str()));
    assert_eq!(line(), text("status.taken_next_start"));

    for _ in 1..crate::fsr::RESCUE_STRIDE {
        assert_eq!(made.dispatches(&list, &given), 1);
        assert_eq!(card.told(), []);
    }
    assert_eq!(made.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Evaluate(1, UpscalerEvalDesc { reset: true, ..evaluated(&given) })]);
    assert!(!Ready::now().fsr && crate::test_log::lines_with("ERROR ").len() == 1);
}

#[test]
fn two_contexts_one_failing_still_withdraws() {
    let Some((card, mut reset, log_before)) = start_fsr("two_contexts_one_failing_still_withdraws") else { return };
    let (list, given, mut failing, mut working) = (WaitingList::new(), Given::new(), fits(), fits());
    let err = BackendError::Other("context A fails".into());
    for n in 1..=crate::fsr::UNWRITTEN_LIMIT {
        card.refuse_with(None, Some(err.clone()));
        assert_eq!(failing.dispatches(&list, &given), 1);
        card.told();
        if n < crate::fsr::UNWRITTEN_LIMIT {
            assert!(Ready::now().fsr && !reset.take(), "gave up early at dispatch {n}");
            card.refuses(false, false);
            assert_eq!(working.dispatches(&list, &given), 0);
            card.told();
        }
    }
    assert_handed_back(card, &mut failing, &list, &given, &mut reset, log_before, &err.to_string());
}

#[test]
fn late_failure_after_a_new_choice_does_not_withdraw_fresh_fsr() {
    let Some((card, mut reset, _)) = start_fsr("late_failure_after_a_new_choice_does_not_withdraw_fresh_fsr") else { return };
    let (list, given, mut old) = (WaitingList::new(), Given::new(), fits());
    card.refuse_with(Some(BackendError::Unsupported("old failure".into())), None);
    assert_eq!(old.dispatches(&list, &given), 1);
    card.told();
    assert!(!Ready::now().fsr && reset.take());
    resetting();

    card.refuses(false, false);
    ask_upscaler(Some(OWN));
    ask_upscaler(Some(FSR));
    assert!(!Ready::now().fsr && reset.take());
    resetting();
    assert!(Ready::now().fsr);
    let mut fresh = fits();

    // Late permanent failure on the old context must not withdraw the freshly chosen FSR.
    card.refuse_with(Some(BackendError::Unsupported("late old failure".into())), Some(BackendError::Unsupported("late old failure".into())));
    for _ in 0..crate::fsr::UNWRITTEN_LIMIT {
        assert_eq!(old.dispatches(&list, &given), 1);
        card.told();
    }
    assert!(Ready::now().fsr && answers() && upscaler() == FSR && !reset.take());

    card.refuses(false, false);
    assert_eq!(fresh.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Create(created_fsr()), Told::Evaluate(1, UpscalerEvalDesc { reset: true, ..evaluated(&given) })]);
}

#[test]
fn late_streak_failure_after_switch_does_not_withdraw_fresh_fsr() {
    let Some((card, mut reset, _)) = start_fsr("late_streak_failure_after_switch_does_not_withdraw_fresh_fsr") else { return };
    let (list, given, mut old) = (WaitingList::new(), Given::new(), fits());
    card.refuse_with(None, Some(BackendError::Other("old eval error".into())));
    for _ in 1..crate::fsr::UNWRITTEN_LIMIT {
        assert_eq!(old.dispatches(&list, &given), 1);
        card.told();
    }
    assert!(Ready::now().fsr && !reset.take());

    ask_upscaler(Some(OWN));
    assert!(reset.take());
    resetting();
    ask_upscaler(Some(FSR));
    assert!(reset.take());
    resetting();
    let mut fresh = fits();

    for _ in 0..crate::fsr::UNWRITTEN_LIMIT {
        assert_eq!(old.dispatches(&list, &given), 1);
        card.told();
    }
    assert!(Ready::now().fsr && answers() && upscaler() == FSR && !reset.take());
    card.refuses(false, false);
    assert_eq!(fresh.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Create(created_fsr()), Told::Evaluate(2, UpscalerEvalDesc { reset: true, ..evaluated(&given) })]);
}

#[test]
fn forty_passing_refusals_then_success_keeps_fsr_and_long_streak_hands_back() {
    let Some((card, mut reset, log_before)) = start_fsr("forty_passing_refusals_then_success_keeps_fsr_and_long_streak_hands_back") else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), fits());
    assert_eq!(made.dispatches(&list, &given), 0);
    card.told();

    let bad_size = Given { render: [0, 720], ..given };
    for n in 0..40 {
        let code = if n % 2 == 0 {
            made.dispatches(&list, &bad_size)
        } else {
            dispatch(&raw mut made.0, given.words(std::ptr::null()).as_ptr().cast())
        };
        assert_eq!(code, 1);
        assert!(Ready::now().fsr && !reset.take(), "withdrew too early at passing refusal {}", n + 1);
    }
    assert_eq!(made.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Evaluate(1, UpscalerEvalDesc { reset: true, ..evaluated(&given) })]);
    assert!(Ready::now().fsr && !reset.take());

    for n in 1..=crate::fsr::PASSING_LIMIT {
        assert_eq!(made.dispatches(&list, &bad_size), 1);
        if n < crate::fsr::PASSING_LIMIT {
            assert!(Ready::now().fsr && !reset.take(), "withdrew early at passing refusal {n}");
        }
    }
    assert_handed_back(
        card,
        &mut made,
        &list,
        &given,
        &mut reset,
        log_before,
        "a side of the render size is 0: render 0x720 of 1280x720, output 2560x1440 of 2560x1440, motion vector scale -1280 720",
    );
}

#[test]
fn creation_refused_stuck_reset_errors_by_frames_alone() {
    let Some((_, mut reset, _)) = start_fsr("creation_refused_stuck_reset_errors_by_frames_alone") else { return };
    let (code, _made) = asks(FITS & !HDR);
    assert_eq!(code, 1);
    assert!(!Ready::now().fsr);

    for _ in 1..crate::fsr::RESET_STUCK_LIMIT {
        assert!(reset.take());
        assert_eq!(line(), text("status.waits_frame_reset"));
    }
    assert_eq!(crate::test_log::lines_with("ERROR ").len(), 0);

    assert!(reset.take());
    let errors = crate::test_log::lines_with("ERROR ");
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("restart") && errors[0].contains("without HIGH_DYNAMIC_RANGE (0x1)"), "{errors:?}");
    assert_eq!(line(), text("status.taken_next_start"));

    for _ in 0..10 {
        assert!(reset.take());
    }
    assert_eq!(crate::test_log::lines_with("ERROR ").len(), 1);
    assert_eq!(line(), text("status.taken_next_start"));
}

#[test]
fn fsr_chosen_again_while_reset_stuck_keeps_watch_and_isolates_new_try() {
    let Some((card, mut reset, _)) = start_fsr("fsr_chosen_again_while_reset_stuck_keeps_watch_and_isolates_new_try") else { return };
    let (list, given, mut old) = (WaitingList::new(), Given::new(), fits());
    let err = BackendError::Unsupported("vram init unsupported".into());
    card.refuse_with(Some(err.clone()), None);
    assert_eq!(old.dispatches(&list, &given), 1);
    card.told();
    assert!(!Ready::now().fsr);

    for _ in 0..20 {
        assert!(reset.take());
    }
    ask_upscaler(Some(OWN));
    ask_upscaler(Some(FSR));
    assert!(!Ready::now().fsr, "withdrawal must remain until resetting()");
    assert_eq!(note().as_deref(), Some(format("status.upscaler_missing", &[&"FSR", &err.to_string()]).as_str()));
    assert_eq!(line(), text("status.waits_frame_reset"));

    for _ in 20..crate::fsr::RESET_STUCK_LIMIT {
        assert!(reset.take());
    }
    let errors = crate::test_log::lines_with("ERROR ");
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("restart") && errors[0].contains(&err.to_string()), "{errors:?}");
    assert_eq!(line(), text("status.taken_next_start"));

    // Old context fails again while stuck: does not undo the remembered wish or log again.
    card.refuse_with(Some(BackendError::Unsupported("still broken".into())), None);
    assert_eq!(old.dispatches(&list, &given), 1);
    card.told();
    assert_eq!(crate::test_log::lines_with("ERROR ").len(), 1);

    resetting();
    assert!(Ready::now().fsr && answers() && upscaler() == FSR && !reset.take());
    assert_eq!(line(), format("status.fsr_version_answers", &[&"3.1.4"]));

    // Late failure on old context after reset cannot withdraw the freshly started generation.
    assert_eq!(old.dispatches(&list, &given), 1);
    card.told();
    assert!(Ready::now().fsr && answers() && upscaler() == FSR && !reset.take());

    card.refuses(false, false);
    let mut fresh = fits();
    assert_eq!(fresh.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Create(created_fsr()), Told::Evaluate(1, UpscalerEvalDesc { reset: true, ..evaluated(&given) })]);
}

#[test]
fn fsr_chosen_again_then_reset_gives_fresh_start() {
    let Some((card, mut reset, _)) = start_fsr("fsr_chosen_again_then_reset_gives_fresh_start") else { return };
    let (list, given, mut old) = (WaitingList::new(), Given::new(), fits());
    card.refuse_with(Some(BackendError::OutOfMemory("vram full".into())), None);
    for _ in 0..crate::fsr::UNWRITTEN_LIMIT {
        assert_eq!(old.dispatches(&list, &given), 1);
        card.told();
    }
    assert!(!Ready::now().fsr && reset.take());
    resetting();
    assert!(!answers() && upscaler() == OWN && line() == text("status.own_answers"));
    drop(old);

    ask_upscaler(Some(OWN));
    ask_upscaler(Some(FSR));
    assert!(!Ready::now().fsr && line() == text("status.waits_frame_reset") && reset.take());
    resetting();
    assert!(Ready::now().fsr && answers() && upscaler() == FSR && !reset.take());
    assert_eq!(line(), format("status.fsr_version_answers", &[&"3.1.4"]));

    card.refuses(false, false);
    let mut fresh = fits();
    assert_eq!(fresh.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Create(created_fsr()), Told::Evaluate(1, UpscalerEvalDesc { reset: true, ..evaluated(&given) })]);

    // Fresh generation has a full streak budget again.
    card.refuse_with(None, Some(BackendError::Other("new failure".into())));
    for _ in 1..crate::fsr::UNWRITTEN_LIMIT {
        assert_eq!(fresh.dispatches(&list, &given), 1);
        card.told();
        assert!(Ready::now().fsr && !reset.take());
    }
    assert_eq!(fresh.dispatches(&list, &given), 1);
    card.told();
    assert!(!Ready::now().fsr && reset.take());
}

#[test]
fn own_then_fsr_and_withdraw_before_reset_still_gives_fsr_a_fresh_try() {
    let Some((card, mut reset, _)) = start_fsr("own_then_fsr_and_withdraw_before_reset_still_gives_fsr_a_fresh_try") else { return };
    let (list, given, mut old) = (WaitingList::new(), Given::new(), fits());
    assert_eq!(old.dispatches(&list, &given), 0);
    card.told();

    // Order 1a: player picks Own then FSR before reset; old context withdraws before reset runs.
    ask_upscaler(Some(OWN));
    ask_upscaler(Some(FSR));
    card.refuse_with(Some(BackendError::Unsupported("gone".into())), Some(BackendError::Unsupported("gone".into())));
    assert_eq!(old.dispatches(&list, &given), 1);
    card.told();
    assert!(!Ready::now().fsr && reset.take());
    resetting();
    assert!(Ready::now().fsr && answers() && upscaler() == FSR && !reset.take());

    // Order 1b: reset takes Own; right in after_take player picks FSR and old withdraws.
    card.refuses(false, false);
    let mut active = fits();
    ask_upscaler(Some(OWN));
    reset_with(|| {
        ask_upscaler(Some(FSR));
        card.refuse_with(Some(BackendError::Unsupported("gone again".into())), None);
        assert_eq!(active.dispatches(&list, &given), 1);
        card.told();
    });
    assert!(!Ready::now().fsr && upscaler() == OWN && reset.take());
    resetting();
    assert!(Ready::now().fsr && answers() && upscaler() == FSR && !reset.take());

    card.refuses(false, false);
    let mut fresh = fits();
    assert_eq!(fresh.dispatches(&list, &given), 0);
    assert_eq!(card.told().len(), 2);
}

#[test]
fn concurrent_ask_fsr_and_reset_never_steals_retry_wish() {
    let Some((card, mut reset, _)) = start_fsr("concurrent_ask_fsr_and_reset_never_steals_retry_wish") else { return };
    let (list, given) = (WaitingList::new(), Given::new());
    let err = BackendError::Unsupported("failed".into());
    for round in 0..400 {
        card.refuse_with(Some(err.clone()), Some(err.clone()));
        let mut ctx = fits();
        assert_eq!(ctx.dispatches(&list, &given), 1);
        card.told();
        drop(ctx);
        ask_upscaler(Some(OWN));
        resetting();
        assert!(!Ready::now().fsr && upscaler() == OWN);

        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let b2 = std::sync::Arc::clone(&barrier);
        let t = std::thread::spawn(move || {
            b2.wait();
            ask_upscaler(Some(FSR));
        });
        barrier.wait();
        reset_with(|| {});
        t.join().unwrap();

        let runs = upscaler();
        let ready = Ready::now().fsr;
        let wish = crate::fsr::retry_wished();
        let pending = reset.take();
        assert!(
            (runs == OWN && !ready && wish && pending) || (runs == FSR && ready && !wish && !pending),
            "round {round}: torn state runs={runs} ready={ready} wish={wish} pending={pending}",
        );
        if pending {
            resetting();
        }
        assert!(Ready::now().fsr && answers() && upscaler() == FSR && !reset.take(), "round {round}");
    }
}

#[test]
fn dlss_scale_change_before_first_reset_is_taken() {
    let Some(_) = isolated_wayback("dlss_scale_change_before_first_reset_is_taken", true, false) else { return };
    let mut reset = ResetFlag::new();
    // First query locks in DLSS at default 0.5 before any resetting() ran.
    assert_eq!(render_size(3840, 2160), (1920, 1088));
    assert!(!reset.take());

    ask_scale(Some(0.75));
    assert_eq!(render_size(3840, 2160), (1920, 1088), "kept until the title's first reset");
    assert_eq!(line(), text("status.waits_frame_reset"));
    assert!(reset.take(), "scale change before first reset must request reset");

    reset_with(|| ask_scale(Some(0.625)));
    assert_eq!(render_size(3840, 2160), (2880, 1616));
    let lines = crate::test_log::lines_with("taken at the title's frame reset");
    assert!(lines.last().is_some_and(|l| l.contains("upscaler=\"DLSS\"") && l.contains("scale=0.75")), "{lines:?}");
    assert!(reset.take(), "scale change right after take must request another reset");

    resetting();
    assert_eq!(render_size(3840, 2160), (2400, 1344));
    assert!(!reset.take());
}

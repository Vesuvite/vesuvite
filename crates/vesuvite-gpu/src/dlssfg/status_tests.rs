use vesuvite_core::dlss_files::Missing;
use vesuvite_core::i18n::{format, text};
use vesuvite_gpu_abi::BackendError;

use super::status::{Standing, WhyOff, less_line};
use super::*;

const ON: Standing<'static> = Standing { asked: 1, generator: Generator::Dlss, most: Ok(1), dlss_runs: true, each: 1, short_of_memory: false, too_slow: None };

#[test]
fn each_cause_has_its_own_sentence() {
    let missing = |windows_files| WhyOff::FileMissing(Missing { folders: vec!["/opt/vesuvite/dlss".into(), "/data/dlss".into()], windows_files });
    let causes = [
        (WhyOff::OnlyDlss(Generator::Fsr), format("status.fg_only_dlss", &[&"FSR"])),
        (WhyOff::NotOnWindows, text("status.fg_not_on_windows").to_owned()),
        (WhyOff::NoCamera, text("status.fg_no_camera").to_owned()),
        (WhyOff::NotOffered("too old".to_owned()), format("status.not_there", &[&"too old"])),
        (WhyOff::GaveUpFailures, text("status.fg_off_failures").to_owned()),
        (WhyOff::GaveUpSwapchain, text("status.fg_off_swapchain").to_owned()),
        (WhyOff::GaveUpMemory, text("status.fg_off_memory").to_owned()),
    ];
    for (why, sentence) in &causes {
        let off = Standing { most: Err(why), each: 0, ..ON };
        assert_eq!((off.note().as_ref(), off.running()), (Some(sentence), None));
        assert_eq!(causes.iter().filter(|(_, other)| other == sentence).count(), 1, "{sentence}");
        assert_eq!(Standing { asked: 0, ..off }.note(), None, "nothing is said while it is off");
    }
    let plain = missing(false).text();
    for named in ["libnvidia-ngx-dlssg.so.", "/opt/vesuvite/dlss, /data/dlss", "VSV_DLSS_PATH"] {
        assert!(plain.contains(named), "{named}: {plain}");
    }
    let windows = missing(true).text();
    assert!(!plain.contains(".dll") && windows.contains(".dll"), "{windows}");
    assert!(windows.contains("libnvidia-ngx-dlssg.so.") && windows.contains("VSV_DLSS_PATH"), "{windows}");
}

#[test]
fn on_windows_it_is_refused_before_nvidias_library_is_asked() {
    assert_eq!(available_dlss(true), Err(WhyOff::NotOnWindows));
    let sentence = WhyOff::NotOnWindows.text();
    assert!(!sentence.starts_with("status.") && sentence.contains("Windows"), "{sentence}");
}

#[test]
fn without_dlss_that_is_said_unless_something_lasting_keeps_it_off() {
    let needs = Some(text("status.fg_needs_dlss").to_owned());
    let off = Standing { dlss_runs: false, each: 0, ..ON };
    assert_eq!((off.note(), off.running()), (needs, None));
    for lasts in [WhyOff::NoCamera, WhyOff::NotReadied, WhyOff::GaveUpFailures, WhyOff::NotOffered("too old".to_owned())] {
        let off = Standing { most: Err(&lasts), dlss_runs: false, each: 0, ..ON };
        assert_eq!((off.note(), off.running()), (Some(lasts.text()), None));
    }
}

#[test]
fn what_runs_is_said_and_less_than_asked_ahead_of_it() {
    let active = Some(format("status.fg_dlss_active", &[&2]));
    assert_eq!((ON.note(), ON.running()), (None, active.clone()));
    assert_eq!(Standing { each: 0, ..ON }.running(), Some(format("status.fg_next_present", &[&"DLSS"])));
    let four = Standing { asked: 3, ..ON };
    assert_eq!((four.note(), four.running()), (Some(format("status.fg_less", &[&4, &2])), active));
    let slow = Standing { too_slow: Some((60, 90)), ..ON };
    assert_eq!((slow.note(), slow.running()), (Some(format("status.fg_screen_too_slow", &[&60, &90])), ON.running()));
    assert_eq!(Standing { asked: 0, ..slow }.note(), None);
    let short = Standing { short_of_memory: true, ..ON };
    assert_eq!((short.note(), short.running()), (Some(text("status.fg_short_of_memory").to_owned()), None));
}

#[test]
fn the_menu_paints_anew_when_either_rate_of_the_slow_screen_changes() {
    let key = |too_slow| Standing { too_slow, ..ON }.key(false);
    let slow = [None, Some((60, 90)), Some((60, 91)), Some((75, 90)), Some((90, 60))];
    for (i, a) in slow.iter().enumerate() {
        for (j, b) in slow.iter().enumerate() {
            assert_eq!(key(*a) == key(*b), i == j, "{a:?} {b:?}");
        }
    }
    assert_ne!(ON.key(false), ON.key(true));
}

#[test]
fn the_log_says_once_for_each_choice_that_it_is_less() {
    let said = AtomicU32::new(0);
    assert_eq!(less_line(&said, 1, Some((1, 1))), None);
    let line = less_line(&said, 3, Some((1, 1))).expect("said");
    assert!(line.contains("4x was asked") && line.contains("limited to 2x when available"), "{line}");
    assert_eq!(less_line(&said, 3, Some((1, 1))), None);
    assert!(less_line(&said, 5, Some((1, 1))).is_some());
    assert_eq!(less_line(&said, 5, None), None, "another generator");
    assert!(less_line(&said, 5, Some((1, 1))).is_some(), "and back");
}

#[test]
fn only_want_of_memory_counts_as_that() {
    for other in [BackendError::Other("x".into()), BackendError::Driver { code: 0xBAD0_0005, message: String::new() }] {
        assert!(!Failure::of("a call", &other).memory, "{other}");
    }
    for want in [BackendError::OutOfMemory("x".into()), BackendError::Driver { code: 0xBAD0_000D, message: String::new() }] {
        assert!(Failure::of("a call", &want).memory, "{want}");
    }
}

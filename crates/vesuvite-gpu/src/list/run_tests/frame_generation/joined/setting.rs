//! The setting while the title runs: on, off, more than there is, and without DLSS.

use vesuvite_core::i18n::{format, text};

use super::*;
use crate::dlssfg::{ask, ask_generator, note, status, status_key};

fn active() -> String {
    format("status.fg_dlss_active", &[&2])
}

#[test]
fn on_and_off_take_effect_at_the_next_present_and_off_is_as_if_it_never_was() {
    let Some(title) = Title::set_up("setting::on_and_off_take_effect_at_the_next_present_and_off_is_as_if_it_never_was", false, &[]) else { return };
    assert_eq!((title.frame(), status()), (ALONE, String::new()));
    for _ in 0..3 {
        let before = crate::dlssfg::switched();
        ask(1);
        assert_eq!(status(), format("status.fg_next_present", &[&"DLSS"]));
        let waiting = status_key();
        title.going();
        assert_eq!(status(), active());
        assert_ne!(status_key(), waiting, "the open menu is told of what a present changed");
        ask(0);
        assert_eq!((title.frame(), generated_each(), status()), (ALONE, 0, String::new()));
        assert_eq!(crate::dlssfg::switched(), before + 2);
        let list = title.list(SIZE, |host| assert!(!host.framegen.any(), "no copy is recorded"));
        title.queue.submits(&[list.0]);
        title.log.stage.take();
        title.queue.presents(title.shown);
        let said = title.did().2;
        let list = writer(&said);
        assert_eq!(said, owned(&["acquire 0", &format!("bind 0 {list}"), &format!("submit {list}"), "present 0"]));
    }
}

#[test]
fn four_times_asked_gives_twice_and_says_it() {
    let Some(title) = Title::set_up("setting::four_times_asked_gives_twice_and_says_it", false, &[]) else { return };
    ask(3);
    title.going();
    assert_eq!((title.frame(), generated_each()), (PAIR, 1));
    assert_eq!(note(), Some(format("status.fg_less", &[&4, &2])));
    assert!(status().ends_with(&active()), "{}", status());
}

#[test]
fn it_waits_for_dlss_and_begins_by_itself_when_dlss_is_switched_on() {
    let Some(title) = Title::set_up("setting::it_waits_for_dlss_and_begins_by_itself_when_dlss_is_switched_on", true, &[]) else { return };
    title.going();
    crate::dlss::dlss_for_test(false);
    assert_eq!((title.frame(), generated_each()), (ALONE, 0));
    assert_eq!(status(), text("status.fg_needs_dlss"));
    assert_eq!(title.frame(), ALONE);
    crate::dlss::dlss_for_test(true);
    title.going();
    assert_eq!(status(), active());
}

#[test]
fn another_generator_is_none_and_says_so() {
    let Some(title) = Title::set_up("setting::another_generator_is_none_and_says_so", true, &[]) else { return };
    title.going();
    ask_generator(Some(2));
    assert_eq!((title.frame(), generated_each()), (ALONE, 0));
    assert_eq!(status(), format("status.fg_only_dlss", &[&"FSR"]));
    ask_generator(None);
    title.going();
}

#[test]
fn too_little_card_memory_is_said_while_it_tries_and_when_it_gave_up() {
    let Some(title) = Title::set_up("setting::too_little_card_memory_is_said_while_it_tries_and_when_it_gave_up", true, &[]) else { return };
    assert_eq!(title.frame(), ALONE);
    title.log.stage.goes_wrong(Wrong { no_memory: true, ..Wrong::default() });
    assert_eq!(title.frame().shown, 1);
    assert_eq!(status(), text("status.fg_short_of_memory"));
    (0..8).for_each(|_| assert_eq!(title.frame().shown, 1));
    assert_eq!((generated_each(), status()), (0, text("status.fg_off_memory").to_owned()));
}

#[test]
fn pictures_for_the_inputs_that_find_no_memory_end_the_tries_after_the_eighth() {
    let Some(title) = Title::set_up("setting::pictures_for_the_inputs_that_find_no_memory_end_the_tries_after_the_eighth", true, &[]) else { return };
    assert_eq!(title.frame(), ALONE);
    title.log.stage.goes_wrong(Wrong { no_memory_for: Some(34), ..Wrong::default() });
    for _ in 0..7 {
        assert_eq!((title.frame(), generated_each(), status()), (ALONE, 1, text("status.fg_short_of_memory").to_owned()));
        lands();
    }
    assert_eq!((title.frame(), status()), (ALONE, text("status.fg_off_memory").to_owned()), "the eighth");
    assert_eq!((title.frame(), generated_each(), refused("no copies")), (ALONE, 0, 8));
    assert_eq!(status(), text("status.fg_off_memory"));
}

#[test]
fn a_picture_without_the_interface_that_finds_no_memory_counts_too() {
    let Some(title) = Title::set_up("setting::a_picture_without_the_interface_that_finds_no_memory_counts_too", true, &[]) else { return };
    title.going();
    let target = crate::resource::host_resource(title.shown).expect("made");
    let lays = |host: &crate::host::HostList| crate::hudless::before_interface(crate::backend::backend().unwrap(), host, &[(target, vesuvite_gpu_abi::RtvDesc::default())], Ok(()));
    title.log.stage.goes_wrong(Wrong { no_memory_for: Some(RGBA8), ..Wrong::default() });
    for _ in 0..8 {
        title.queue.submits(&[title.list(SIZE, lays).0]);
        assert_eq!((title.present(&[title.shown]), generated_each()), (ALONE, 1));
        lands();
    }
    assert_eq!((title.frame(), generated_each(), status()), (ALONE, 0, text("status.fg_off_memory").to_owned()));
}

#[test]
fn want_of_memory_is_forgotten_when_the_next_failure_is_another() {
    let Some(title) = Title::set_up("setting::want_of_memory_is_forgotten_when_the_next_failure_is_another", true, &[]) else { return };
    assert_eq!(title.frame(), ALONE);
    title.log.stage.goes_wrong(Wrong { no_memory_for: Some(34), ..Wrong::default() });
    for _ in 0..7 {
        assert_eq!(title.frame(), ALONE);
        lands();
    }
    assert_eq!(status(), text("status.fg_short_of_memory"));
    title.log.stage.goes_wrong(Wrong { create: true, ..Wrong::default() });
    assert_eq!(title.frame().shown, 1);
    assert_eq!((title.frame(), generated_each(), status()), (ALONE, 0, text("status.fg_off_failures").to_owned()));
}

#[test]
fn inputs_that_are_only_all_in_use_never_end_it() {
    let Some(title) = Title::set_up("setting::inputs_that_are_only_all_in_use_never_end_it", true, &[]) else { return };
    title.going();
    title.log.stage.through(Some(title.log.stage.submits()));
    let busy = (0..30).filter(|_| title.frame() == ALONE).count();
    assert!(busy > 8 && refused("no copies") > 8, "{busy}");
    assert_eq!((generated_each(), note()), (1, None));
}

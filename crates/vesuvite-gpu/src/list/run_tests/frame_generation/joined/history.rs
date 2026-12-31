//! What breaks the way from one frame to the next, and what turns it all off.

use super::*;

const LONE_THEN_PAIR: [Did; 2] = [ANEW, PAIR];

#[test]
fn a_frame_of_the_title_that_was_not_shown_makes_the_next_start_anew() {
    let Some(title) = Title::set_up("history::a_frame_of_the_title_that_was_not_shown_makes_the_next_start_anew", true, &[]) else { return };
    title.going();
    // The driver says no behind the caller's back, or at once; or the pictures cannot be drawn behind the generation.
    for wrong in [Wrong { late: true, ..Wrong::default() }, Wrong { out_of_date: true, ..Wrong::default() }] {
        title.log.stage.goes_wrong(wrong);
        assert_eq!(title.frame(), PAIR);
        title.log.stage.goes_wrong(Wrong::default());
        assert_eq!([title.frame(), title.frame()], LONE_THEN_PAIR, "{wrong:?}");
    }
    let stage = title.log;
    title.log.stage.stops_at("acquire", move || stage.stage.goes_wrong(Wrong { submit: true, ..Wrong::default() }));
    assert_eq!(title.frame(), PAIR, "both go back by their presents");
    assert_eq!(refused("not shown"), 1);
    title.log.stage.goes_wrong(Wrong::default());
    assert_eq!([title.frame(), title.frame()], LONE_THEN_PAIR);
}

#[test]
fn a_window_of_another_size_shows_the_titles_own_and_the_next_starts_anew() {
    let Some(title) = Title::set_up("history::a_window_of_another_size_shows_the_titles_own_and_the_next_starts_anew", true, &[]) else { return };
    title.going();
    title.log.window_becomes([48, 48]);
    assert_eq!([title.frame(), title.frame(), title.frame()], [ANEW, ANEW, PAIR]);
    assert_eq!(counts().features, 1, "the title's picture is the same");
}

#[test]
fn the_swapchain_is_what_the_frame_is_shown_in_before_anything_is_generated_for_it() {
    let Some(title) = Title::set_up("history::the_swapchain_is_what_the_frame_is_shown_in_before_anything_is_generated_for_it", true, &[]) else { return };
    title.going();
    let title = title.shows_smaller();
    title.queue.submits(&[title.list(SIZE, |_| ()).0]);
    title.log.stage.take();
    title.queue.presents(title.shown);
    let (_, _, said) = title.did();
    let at = |what: &str| said.iter().position(|s| s == what).unwrap_or_else(|| panic!("{what} in {said:?}"));
    assert!(at("resize") < at("generate"), "{said:?}");
    assert_eq!(said.iter().filter(|s| *s == "resize").count(), 1);
}

#[test]
fn a_wish_refused_since_is_noticed_in_a_menu_too() {
    let Some(title) = Title::set_up("history::a_wish_refused_since_is_noticed_in_a_menu_too", true, &[]) else { return };
    title.going();
    title.log.stage.goes_wrong(Wrong { wish: true, ..Wrong::default() });
    // No dispatch: nothing is generated, and no second picture wanted.
    assert_eq!([title.present(&[title.shown]), title.present(&[title.shown])], [ALONE; 2]);
    assert_eq!(generated_each(), 0);
    assert_eq!(crate::dlssfg::status(), vesuvite_core::i18n::text("status.fg_off_swapchain"));
}

#[test]
fn an_out_of_date_swapchain_is_not_counted_as_one_with_too_few_pictures() {
    let Some(title) = Title::set_up("history::an_out_of_date_swapchain_is_not_counted_as_one_with_too_few_pictures", true, &[]) else { return };
    title.going();
    title.log.stage.goes_wrong(Wrong { stale_second: true, ..Wrong::default() });
    for _ in 0..130 {
        assert_eq!(title.frame(), ANEW, "one picture, and the generator goes on");
    }
    assert_eq!((refused("no second"), generated_each()), (130, 1));
    title.log.stage.goes_wrong(Wrong::default());
    assert_eq!(title.frame(), PAIR);
}

#[test]
fn the_first_feature_knows_whether_the_titles_picture_is_hdr() {
    let Some(title) = Title::set_up("history::the_first_feature_knows_whether_the_titles_picture_is_hdr", true, &[("VSV_HDR", "1")]) else { return };
    const RGB10A2: u32 = 24;
    let title = Title { shown: texture(RGB10A2, 1), ..title };
    let frame = || title.tagged_frame(&[(title.shown, 12)]);
    assert_eq!([frame(), frame(), frame()], [ALONE, ANEW, PAIR]);
    let title = Title { shown: texture(RGBA8, 1), ..title };
    assert_eq!([title.frame(), title.frame()], [ANEW, PAIR]);
    let made: Vec<bool> = title.log.stage.made().iter().map(|made| made.hdr).collect();
    assert_eq!(made, [true, false], "one feature for each, and each as the title says");
}

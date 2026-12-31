//! The two pictures of one present: acquired, written by one list, shown, and what goes wrong with them.

use super::*;
use crate::dlssfg::Between;
use crate::hdr::Encoding;
use crate::planes::Source;

struct Pair {
    log: Log,
    title: ImageId,
    between: ImageId,
}

fn sdr(image: ImageId, format: DxgiFormat) -> Source {
    Source { image, format, encoding: Encoding::Sdr }
}

impl Pair {
    fn set_up(name: &str) -> Option<Self> {
        let log = isolated(&format!("frame_generation::pair::{name}"))?;
        log.done.store(1 << 40, std::sync::atomic::Ordering::Release);
        crate::dlssfg::generates_for_test();
        log.opens_stage(SIZE);
        let picture = || crate::resource::host_resource(texture(RGBA8, 1)).expect("made");
        Some(Self { log, title: picture(), between: picture() })
    }

    /// One present with a picture between; what keeps that picture.
    fn presents(&self) -> Weak<()> {
        let kept = Arc::new(());
        let weak = Arc::downgrade(&kept);
        let between = Between { picture: sdr(self.between, DxgiFormat::R8G8B8A8_UNORM), kept };
        crate::host::host().unwrap().present_planes(sdr(self.title, DxgiFormat::R8G8B8A8_UNORM), SIZE[0], SIZE[1], &[], &[], 1, Some(&between), crate::capture::readback_of(1));
        weak
    }

    /// What was drawn into the swapchain's pictures by `list`: the pictures drawn from, in the order of the swapchain's.
    fn drawn(&self, list: u32) -> Vec<String> {
        let mut planes: Vec<String> = self.log.take(CmdListHandle::from_parts(list, 1)).into_iter().filter(|s| s.starts_with("present_plane")).collect();
        planes.sort();
        planes
    }
}

#[test]
fn both_are_acquired_bound_to_one_list_submitted_and_shown_with_the_generated_one_first() {
    let Some(pair) = Pair::set_up("both_are_acquired_bound_to_one_list_submitted_and_shown_with_the_generated_one_first") else { return };
    pair.presents();
    let said = pair.log.stage.take();
    let list = writer(&said);
    let wanted = ["acquire 0", "wish 6", "acquire 1", &format!("bind 0 {list}"), &format!("bind 1 {list}"), &format!("submit {list}"), "present 0", "present 1"];
    assert_eq!(said, owned(&wanted));
    let drawn = pair.drawn(list);
    assert_eq!(drawn.len(), 2, "{drawn:?}");
    let [first, second] = [pair.between, pair.title].map(|from| drawn.iter().position(|d| d.ends_with(&format!("{from:?})"))).unwrap_or_else(|| panic!("{from:?} in {drawn:?}")));
    assert!(first < second, "the generated picture is in the one shown first: {drawn:?}");
    let counts = crate::dlssfg::counts();
    assert_eq!((counts.real_accepted, counts.generated_accepted), (1, 1));
}

#[test]
fn without_a_second_picture_the_titles_own_is_shown_alone() {
    let Some(pair) = Pair::set_up("without_a_second_picture_the_titles_own_is_shown_alone") else { return };
    pair.log.stage.goes_wrong(Wrong { no_second: true, ..Wrong::default() });
    pair.presents();
    let said = pair.log.stage.take();
    let list = writer(&said);
    assert_eq!(said, owned(&["acquire 0", "wish 6", &format!("bind 0 {list}"), &format!("submit {list}"), "present 0"]));
    let drawn = pair.drawn(list);
    assert!(drawn.len() == 1 && drawn[0].ends_with(&format!("{:?})", pair.title)), "{drawn:?}");
    let counts = crate::dlssfg::counts();
    assert_eq!((counts.real_accepted, counts.generated_accepted), (1, 0));
}

#[test]
fn a_wish_that_was_dropped_asks_for_no_second_picture() {
    let Some(pair) = Pair::set_up("a_wish_that_was_dropped_asks_for_no_second_picture") else { return };
    pair.log.stage.goes_wrong(Wrong { wish: true, ..Wrong::default() });
    pair.presents();
    let said = pair.log.stage.take();
    assert_eq!(said.iter().filter(|s| s.starts_with("acquire")).count(), 1, "without a wish the acquire would wait two seconds: {said:?}");
    assert_eq!(said.last().unwrap(), "present 0");
}

#[test]
fn a_frame_that_cannot_be_sent_gives_both_pictures_back_by_their_presents() {
    let Some(pair) = Pair::set_up("a_frame_that_cannot_be_sent_gives_both_pictures_back_by_their_presents") else { return };
    // The lists that would turn the pictures for their present are refused too.
    pair.log.stage.goes_wrong(Wrong { submit: true, ..Wrong::default() });
    pair.presents();
    let said = pair.log.stage.take();
    assert_eq!(pair.log.stage.held(), 0, "{said:?}");
    assert!(!said.iter().any(|s| s == "resize"), "no rebuild takes a held picture: {said:?}");
    let shown: Vec<_> = said.iter().filter(|s| s.starts_with("present")).collect();
    assert_eq!(shown, ["present 0", "present 1"]);
    assert_eq!(crate::dlssfg::counts().generated_accepted, 0);
}

#[test]
fn an_out_of_date_swapchain_is_rebuilt_once_and_behind_both_presents() {
    let Some(pair) = Pair::set_up("an_out_of_date_swapchain_is_rebuilt_once_and_behind_both_presents") else { return };
    pair.log.stage.goes_wrong(Wrong { out_of_date: true, ..Wrong::default() });
    pair.presents();
    let said = pair.log.stage.take();
    assert_eq!(said[said.len() - 3..], owned(&["present 0", "present 1", "resize"]));
    let counts = crate::dlssfg::counts();
    assert_eq!((counts.real_accepted, counts.generated_accepted), (0, 0), "nothing is counted as shown");
    pair.presents();
    assert_eq!(crate::dlssfg::counts().generated_accepted, 1);
}

#[test]
fn the_generated_picture_is_kept_until_the_card_is_through_with_the_present_that_reads_it() {
    let Some(pair) = Pair::set_up("the_generated_picture_is_kept_until_the_card_is_through_with_the_present_that_reads_it") else { return };
    pair.log.stage.through(Some(0));
    let kept = pair.presents();
    let sent = pair.log.stage.submits();
    pair.log.stage.through(Some(sent - 1));
    crate::frame::reap();
    assert_eq!(kept.strong_count(), 1, "the card has not read it");
    pair.log.stage.through(Some(sent));
    crate::frame::reap();
    assert_eq!(kept.strong_count(), 0);
}

#[test]
fn what_the_driver_refuses_behind_the_callers_ok_is_queued_and_neither_accepted_nor_in_the_rate() {
    let Some(pair) = Pair::set_up("what_the_driver_refuses_behind_the_callers_ok_is_queued_and_neither_accepted_nor_in_the_rate") else { return };
    pair.log.stage.goes_wrong(Wrong { late: true, ..Wrong::default() });
    let rate = crate::overlay::perf::presents_count;
    (0..3).for_each(|_| drop(pair.presents()));
    let counts = crate::dlssfg::counts();
    assert_eq!((counts.real_queued, counts.generated_queued), (3, 3));
    assert_eq!((counts.real_accepted, counts.generated_accepted, rate()), (0, 0, 0));
    pair.log.stage.goes_wrong(Wrong::default());
    (0..3).for_each(|_| drop(pair.presents()));
    let counts = crate::dlssfg::counts();
    assert_eq!((counts.real_accepted, counts.generated_accepted, rate()), (3, 3, 6));
}

#[test]
fn both_go_back_before_an_out_of_date_swapchain_is_rebuilt() {
    let Some(pair) = Pair::set_up("both_go_back_before_an_out_of_date_swapchain_is_rebuilt") else { return };
    pair.log.stage.goes_wrong(Wrong { submit: true, out_of_date: true, ..Wrong::default() });
    pair.presents();
    let said = pair.log.stage.take();
    let went: Vec<_> = said.iter().filter(|s| s.starts_with("present") || *s == "resize").collect();
    assert_eq!(went, ["present 0", "present 1", "resize"], "{said:?}");
    assert_eq!(crate::dlssfg::counts().by_name("not shown"), 1);
}

#[test]
fn pictures_acquired_while_it_was_on_go_back_as_such_when_it_is_off_by_then() {
    let Some(pair) = Pair::set_up("pictures_acquired_while_it_was_on_go_back_as_such_when_it_is_off_by_then") else { return };
    pair.log.stage.goes_wrong(Wrong { submit: true, ..Wrong::default() });
    pair.log.stage.stops_at("acquire", crate::dlssfg::off_for_test);
    pair.presents();
    let said = pair.log.stage.take();
    let went: Vec<_> = said.iter().filter(|s| s.starts_with("present") || *s == "resize").collect();
    assert_eq!(went, ["present 0", "present 1"], "{said:?}");
}

/// A resize answers well and may be put off: until the new swapchain is there the pictures are of the old one.
#[test]
fn a_picture_is_composed_for_the_swapchain_it_is_of_and_not_for_the_one_asked_for() {
    let Some(pair) = Pair::set_up("a_picture_is_composed_for_the_swapchain_it_is_of_and_not_for_the_one_asked_for") else { return };
    let shown_in = |format: DxgiFormat, hdr10| {
        pair.log.stage.goes_wrong(Wrong { hdr10, ..Wrong::default() });
        crate::host::host().unwrap().present_planes(sdr(pair.title, format), SIZE[0], SIZE[1], &[], &[], 1, None, crate::capture::readback_of(1));
        let resized = pair.log.stage.take().iter().any(|s| s == "resize");
        (resized, pair.log.stage.flags(), crate::hdr::hdr_active())
    };
    let (sdr, hdr) = (DxgiFormat::R8G8B8A8_UNORM, DxgiFormat::R10G10B10A2_UNORM);
    // 2 takes them over into an HDR10 swapchain.
    assert_eq!(shown_in(hdr, true), (false, vec![2], true), "the swapchain is made with it");
    assert_eq!(shown_in(sdr, true), (true, vec![2], true), "put off: it is an HDR10 one still");
    assert_eq!(shown_in(sdr, false), (false, vec![0], false), "and now it is made");
    assert_eq!(shown_in(hdr, false), (true, vec![0], false), "put off the other way");
    assert_eq!(shown_in(hdr, true), (false, vec![2], true));
}

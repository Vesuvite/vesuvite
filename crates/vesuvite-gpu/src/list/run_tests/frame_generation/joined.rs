//! From the title's upscaler to the swapchain: what each present shows, and what it leaves behind.

use std::sync::atomic::{AtomicU32, Ordering};

use super::*;
use crate::dlssfg::{Camera, Dispatched, counts, dispatched, generated_each};
use crate::queue::QueueForTest;

mod proof;

/// Metres the camera stands to the right.
static AT: AtomicU32 = AtomicU32::new(0);

/// As [`Dispatched::for_test`] has its planes and angle.
fn camera() -> Option<Camera> {
    let x = AT.load(Ordering::Relaxed) as f32;
    let matrix = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [x, 0.0, 0.0, 1.0]];
    Some(Camera { matrix, near: 0.1, far: 1000.0, fov_degrees: 1f32.to_degrees(), aspect: 1.0 })
}

struct Title {
    log: Log,
    queue: &'static QueueForTest,
    depth: This,
    vectors: This,
    shown: This,
}

/// What one present did: pictures shown, and how often the generator was called.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Did {
    shown: usize,
    calls: usize,
}

const ALONE: Did = Did { shown: 1, calls: 0 };
/// The generator saw it, and its copy is not shown.
const ANEW: Did = Did { shown: 1, calls: 1 };
const PAIR: Did = Did { shown: 2, calls: 1 };

impl Title {
    fn set_up(name: &str, on: bool, more: &[(&str, &str)]) -> Option<Self> {
        let log = isolated_with(&format!("frame_generation::joined::{name}"), |child| {
            child.envs(more.iter().copied());
        })?;
        log.done.store(1 << 40, Ordering::Release);
        log.opens_stage(SIZE);
        crate::dlssfg::set_camera_source(camera);
        crate::dlssfg::ask(u32::from(on));
        crate::dlss::dlss_for_test(true);
        crate::dlssfg::prepare();
        Some(Self { log, queue: leaked(QueueForTest::new()), depth: texture(D32, 2), vectors: texture(34, 4), shown: texture(RGBA8, 1) })
    }

    fn list(&self, render: [u32; 2], also: impl FnOnce(&crate::host::HostList)) -> TitleList {
        let list = TitleList::new();
        crate::list::with_state(list.0, |host, _| {
            dispatched(host, || Dispatched { render, ..Dispatched::for_test(self.depth, self.vectors, 0.0) });
            also(host);
        });
        list.close();
        list
    }

    /// A frame with one dispatch, shown.
    fn frame(&self) -> Did {
        self.queue.submits(&[self.list(SIZE, |_| ()).0]);
        self.present(&[self.shown])
    }

    /// As [`Title::frame`], of planes with the colour spaces the title gives them.
    fn tagged_frame(&self, planes: &[(This, u32)]) -> Did {
        self.queue.submits(&[self.list(SIZE, |_| ()).0]);
        self.queue.presents_tagged(planes);
        self.did().0
    }

    fn present(&self, planes: &[This]) -> Did {
        self.queue.presents_planes(planes);
        self.did().0
    }

    /// The title presents a texture of another size from here on.
    fn shows_smaller(self) -> Self {
        let mut desc = [0u32; 14];
        (desc[0], desc[2], desc[4], desc[6]) = (3, 0x1_0000, 32, 32);
        (desc[7], desc[8], desc[9], desc[12]) = (1 | 1 << 16, RGBA8, 1, 1);
        Self { shown: test_committed_texture(&desc), ..self }
    }

    fn did(&self) -> (Did, Vec<vesuvite_gpu_abi::FrameGenEvalDesc>, Vec<String>) {
        let (said, calls) = (self.log.stage.take(), self.log.stage.calls());
        assert_eq!(self.log.stage.held(), 0, "{said:?}");
        (Did { shown: said.iter().filter(|s| s.starts_with("present")).count(), calls: calls.len() }, calls, said)
    }

    /// On, and going: the next frame has a picture ahead of it.
    fn going(&self) {
        assert_eq!([self.frame(), self.frame(), self.frame()], [ALONE, ANEW, PAIR]);
    }
}

fn refused(name: &str) -> u64 {
    counts().by_name(name)
}

#[test]
fn off_a_present_is_one_acquire_one_list_and_one_present_and_nothing_of_ours_is_made() {
    let Some(title) = Title::set_up("off_a_present_is_one_acquire_one_list_and_one_present_and_nothing_of_ours_is_made", false, &[]) else { return };
    for _ in 0..3 {
        let list = title.list(SIZE, |host| assert!(!host.framegen.any(), "no copy is recorded"));
        title.queue.submits(&[list.0]);
        title.log.stage.take();
        title.queue.presents(title.shown);
        let (did, _, said) = title.did();
        assert_eq!(did, ALONE);
        let list = writer(&said);
        assert_eq!(said, owned(&["acquire 0", &format!("bind 0 {list}"), &format!("submit {list}"), "present 0"]));
    }
    assert_eq!((generated_each(), counts()), (0, Default::default()));
}

#[test]
fn every_frame_is_shown_and_from_the_third_on_one_goes_ahead_of_it() {
    let Some(title) = Title::set_up("every_frame_is_shown_and_from_the_third_on_one_goes_ahead_of_it", true, &[]) else { return };
    title.going();
    for _ in 0..20 {
        assert_eq!(title.frame(), PAIR);
    }
    let c = counts();
    assert_eq!((c.real, c.made, c.real_accepted, c.generated_accepted, c.features), (23, 21, 23, 21, 1));
    assert_eq!((refused("none sent"), refused("anew")), (1, 1));
    assert_eq!(crate::dlssfg::status(), vesuvite_core::i18n::format("status.fg_dlss_active", &[&2]));
}

#[test]
fn the_generator_is_told_the_frames_own_pictures_and_never_writes_the_swapchains() {
    let Some(title) = Title::set_up("the_generator_is_told_the_frames_own_pictures_and_never_writes_the_swapchains", true, &[]) else { return };
    title.going();
    let target = crate::resource::host_resource(title.shown).expect("made");
    let lays = |host: &crate::host::HostList| crate::hudless::before_interface(crate::backend::backend().unwrap(), host, &[(target, vesuvite_gpu_abi::RtvDesc::default())], Ok(()));
    title.queue.submits(&[title.list(SIZE, lays).0]);
    title.queue.presents(title.shown);
    let (did, calls, _) = title.did();
    assert_eq!(did, PAIR);
    let call = &calls[0];
    assert!(!call.reset);
    let hudless = call.hudless.expect("the copy made ahead of the interface");
    let own = [call.backbuffer, call.output, hudless, call.depth, call.motion_vectors];
    for (i, picture) in own.iter().enumerate() {
        assert!(!own[..i].contains(picture) && *picture != target && !title.log.stage.shows(*picture), "{own:?}");
    }

    // The interface in a plane of its own: the shown picture is without it.
    title.queue.submits(&[title.list(SIZE, |_| ()).0]);
    title.queue.presents_planes(&[title.shown, texture(RGBA8, 1)]);
    let (did, calls, _) = title.did();
    assert_eq!((did, calls[0].hudless), (PAIR, Some(calls[0].backbuffer)));
}

#[test]
fn a_bypassed_frame_is_shown_alone_takes_its_inputs_and_the_one_behind_it_starts_anew() {
    let Some(title) = Title::set_up("a_bypassed_frame_is_shown_alone_takes_its_inputs_and_the_one_behind_it_starts_anew", true, &[("VSV_CAPTURE_FRAMES", "4,7,8,9,10,11,12,13,14,15,16")]) else { return };
    title.going();
    assert_eq!([title.frame(), title.frame(), title.frame()], [ALONE, ANEW, PAIR]);
    for _ in 7..=16 {
        assert_eq!(title.frame(), ALONE);
    }
    assert_eq!([title.frame(), title.frame()], [ANEW, PAIR], "the inputs of the bypassed ones are not in the way");
    assert_eq!((refused("bypassed"), refused("no copies"), refused("gone")), (11, 0, 0));
}

#[test]
fn a_gap_a_cut_and_a_changed_size_show_the_titles_own_once() {
    let Some(title) = Title::set_up("a_gap_a_cut_and_a_changed_size_show_the_titles_own_once", true, &[]) else { return };
    title.going();
    assert_eq!(title.present(&[title.shown]), ALONE, "no dispatch");
    assert_eq!([title.frame(), title.frame()], [ANEW, PAIR]);
    AT.store(500, Ordering::Relaxed);
    assert_eq!([title.frame(), title.frame()], [ANEW, PAIR], "the camera jumped");
    let small = title.shows_smaller();
    assert_eq!([small.frame(), small.frame()], [ANEW, PAIR], "another size, another feature");
    assert_eq!((counts().features, small.log.stage.made().len()), (2, 2));
}

#[test]
fn a_changing_render_size_makes_no_other_feature_and_no_gap() {
    let Some(title) = Title::set_up("a_changing_render_size_makes_no_other_feature_and_no_gap", true, &[]) else { return };
    // Small at first: a feature made for no more than that would have to go.
    for wanted in [ALONE, ANEW, PAIR] {
        title.queue.submits(&[title.list([32, 32], |_| ()).0]);
        assert_eq!(title.present(&[title.shown]), wanted);
    }
    for render in [[48, 48], [32, 40], [64, 64]] {
        title.queue.submits(&[title.list(render, |_| ()).0]);
        title.queue.presents(title.shown);
        let (did, calls, _) = title.did();
        assert_eq!((did, calls[0].render_size, calls[0].reset), (PAIR, render, false));
    }
    let made = title.log.stage.made();
    assert_eq!((made.len(), [made[0].render_width, made[0].render_height]), (1, SIZE));
}

#[test]
fn a_present_that_passes_a_submission_of_its_frame_is_shown_alone_and_counted_as_that() {
    let Some(title) = Title::set_up("a_present_that_passes_a_submission_of_its_frame_is_shown_alone_and_counted_as_that", true, &[]) else { return };
    title.going();
    let (queue, shown) = (title.queue, title.shown as usize);
    QueueForTest::stops_next(move || {
        std::thread::spawn(move || queue.presents(shown as This)).join().expect("presented");
    });
    title.queue.submits(&[title.list(SIZE, |_| ()).0]);
    assert_eq!(title.did().0, ALONE);
    assert_eq!((refused("underway"), refused("gone"), refused("none sent")), (1, 0, 1));
    assert_eq!([title.frame(), title.frame()], [ANEW, PAIR]);
}

#[test]
fn a_failing_generator_shows_every_frame_and_is_off_with_the_reason_after_the_eighth() {
    const WHICH: &str = "VSV_TEST_WRONG";
    for name in ["call", "feature", "recording"] {
        let Some(title) = Title::set_up("a_failing_generator_shows_every_frame_and_is_off_with_the_reason_after_the_eighth", true, &[(WHICH, name)]) else { continue };
        let which = std::env::var(WHICH).expect("a process for each");
        let wrong = Wrong { evaluate: which == "call", create: which == "feature", poison: which == "recording", ..Wrong::default() };
        assert_eq!(title.frame(), ALONE);
        title.log.stage.goes_wrong(wrong);
        for _ in 0..8 {
            assert_eq!(title.frame().shown, 1);
            assert_eq!(generated_each(), 1);
        }
        assert_eq!((counts().made, counts().features, refused("failed")), (0, 0, 8));
        title.log.stage.goes_wrong(Wrong::default());
        title.queue.presents(title.shown);
        let (did, _, said) = title.did();
        assert_eq!((did, generated_each()), (ALONE, 0));
        assert_eq!(said[0], "wish 0");
        let status = crate::dlssfg::status();
        assert_eq!(status, vesuvite_core::i18n::text("status.fg_off_failures"));
        assert_eq!([title.frame(), title.frame()], [ALONE; 2]);
        return;
    }
}

#[test]
fn a_failure_in_between_makes_the_next_frame_start_anew_and_does_not_add_up() {
    let Some(title) = Title::set_up("a_failure_in_between_makes_the_next_frame_start_anew_and_does_not_add_up", true, &[]) else { return };
    title.going();
    for _ in 0..12 {
        title.log.stage.goes_wrong(Wrong { evaluate: true, ..Wrong::default() });
        assert_eq!(title.frame().shown, 1);
        title.log.stage.goes_wrong(Wrong::default());
        assert_eq!([title.frame(), title.frame()], [ANEW, PAIR]);
    }
    assert_eq!((counts().features, generated_each()), (1, 1));
}

#[test]
fn a_refused_wish_is_off_with_the_reason_and_costs_no_frame() {
    let Some(title) = Title::set_up("a_refused_wish_is_off_with_the_reason_and_costs_no_frame", true, &[]) else { return };
    title.log.stage.goes_wrong(Wrong { wish: true, ..Wrong::default() });
    assert_eq!([title.frame(), title.frame()], [ALONE; 2]);
    assert_eq!(generated_each(), 0);
    assert_eq!(crate::dlssfg::status(), vesuvite_core::i18n::text("status.fg_off_swapchain"));
}

#[test]
fn a_swapchain_that_never_gives_a_second_picture_turns_it_off() {
    let Some(title) = Title::set_up("a_swapchain_that_never_gives_a_second_picture_turns_it_off", true, &[]) else { return };
    title.log.stage.goes_wrong(Wrong { no_second: true, ..Wrong::default() });
    let frames = (0..200).take_while(|_| title.frame().shown == 1 && generated_each() == 1).count();
    assert_eq!(frames, 122, "two frames before the first pair, then 120 without");
    assert_eq!((refused("no second"), counts().generated_accepted), (120, 0));
    assert_eq!(crate::dlssfg::status(), vesuvite_core::i18n::text("status.fg_off_swapchain"));
    assert_eq!(title.frame(), ALONE);
}

#[test]
fn nothing_a_list_uses_goes_before_the_card_is_through_also_when_it_is_switched_off() {
    let Some(title) = Title::set_up("nothing_a_list_uses_goes_before_the_card_is_through_also_when_it_is_switched_off", true, &[]) else { return };
    title.going();
    // The card stands still from here on.
    let through = title.log.stage.submits();
    title.log.stage.through(Some(through));
    title.queue.submits(&[title.list(SIZE, |_| ()).0]);
    title.queue.presents(title.shown);
    let call = title.did().1[0];
    // With every pair of input pictures at the card, a frame has none and is shown all the same.
    let frames: Vec<Did> = (0..5).map(|_| title.frame()).collect();
    assert!(frames.iter().all(|did| did.shown >= 1) && frames.last() == Some(&ALONE), "{frames:?}");
    assert!(refused("no copies") > 0);
    crate::dlssfg::given_up_for_test("the test says so");
    assert_eq!((title.frame(), generated_each()), (ALONE, 0));
    let uses = [call.backbuffer, call.output, call.depth, call.motion_vectors].map(|image| format!("{image:?}"));
    crate::frame::reap();
    let gone = title.log.stage.gone();
    assert!(!uses.iter().any(|used| gone.contains(used)) && !gone.contains(&"feature 1".to_owned()), "{gone:?}");
    title.log.stage.through(None);
    // The host lands what is through, as it does at every present of the game; its flights hold the title's lists until then.
    let gone = (0..2_000)
        .find_map(|_| {
            crate::host::reap_completed();
            crate::frame::reap();
            let gone = title.log.stage.gone();
            std::thread::sleep(std::time::Duration::from_millis(1));
            uses.iter().all(|used| gone.contains(used)).then_some(gone)
        })
        .unwrap_or_else(|| title.log.stage.gone());
    for used in uses.iter().chain([&"feature 1".to_owned()]) {
        assert_eq!(gone.iter().filter(|gone| *gone == used).count(), 1, "{used} in {gone:?}");
    }
}

/// NGX takes one call in a command list and no second without a barrier of ours between them.
#[test]
fn a_list_has_one_call_of_the_generator_at_most() {
    let Some(title) = Title::set_up("a_list_has_one_call_of_the_generator_at_most", true, &[]) else { return };
    title.going();
    (0..20).for_each(|_| assert_eq!(title.frame(), PAIR));
    assert_eq!(title.log.stage.most_calls_in_a_list(), 1);
    // The count does see two in one list.
    title.queue.submits(&[title.list(SIZE, |_| ()).0]);
    title.queue.presents(title.shown);
    let call = title.did().1[0];
    let list = vesuvite_gpu_abi::CmdListHandle::from_parts(u32::MAX, 1);
    (0..2).for_each(|_| title.log.stage.generates(list, &call).expect("taken"));
    assert_eq!(title.log.stage.most_calls_in_a_list(), 2);
}

fn lands() {
    crate::host::reap_completed();
    crate::frame::reap();
}

/// Ahead of a lost device: the title's lists are through and gone. The host's clean-up behind the loss waits for its own lock when it frees one that is not (`HostList::drop` in reap.rs, as in 0.1.0).
fn until_reaped() {
    let host = crate::host::host().unwrap();
    let there = (0..2_000).any(|_| {
        lands();
        host.all_reaped_for_test() || {
            std::thread::sleep(std::time::Duration::from_millis(1));
            false
        }
    });
    assert!(there, "not in 2 s");
}

#[test]
fn a_feature_and_pictures_that_are_replaced_stay_until_the_card_is_through_with_their_last_list() {
    let Some(title) = Title::set_up("a_feature_and_pictures_that_are_replaced_stay_until_the_card_is_through_with_their_last_list", true, &[]) else { return };
    title.going();
    title.log.stage.through(Some(title.log.stage.submits()));
    title.queue.submits(&[title.list(SIZE, |_| ()).0]);
    title.queue.presents(title.shown);
    let call = title.did().1[0];
    let last = title.log.stage.submits();
    let title = title.shows_smaller();
    assert_eq!(title.frame(), ANEW);
    assert_eq!(counts().features, 2);
    lands();
    let uses = [format!("{:?}", call.backbuffer), format!("{:?}", call.output), "feature 1".to_owned()];
    let gone = title.log.stage.gone();
    assert!(!uses.iter().any(|used| gone.contains(used)), "the card still has their list: {gone:?}");
    title.log.stage.through(None);
    assert!(last < title.log.stage.submits());
    (0..2_000).take_while(|_| !uses.iter().all(|used| title.log.stage.gone().contains(used))).for_each(|_| {
        lands();
        std::thread::sleep(std::time::Duration::from_millis(1));
    });
    let gone = title.log.stage.gone();
    assert!(uses.iter().all(|used| gone.contains(used)), "{gone:?}");
}

#[test]
fn input_pictures_are_not_written_again_before_the_generator_has_read_them() {
    let Some(title) = Title::set_up("input_pictures_are_not_written_again_before_the_generator_has_read_them", true, &[]) else { return };
    title.going();
    title.queue.submits(&[title.list(SIZE, |_| ()).0]);
    // The card is through with the title's list that filled them, and with nothing behind it.
    title.log.stage.through(Some(title.log.stage.submits()));
    title.queue.presents(title.shown);
    let read = title.did().1[0].depth;
    for _ in 0..6 {
        lands();
        title.queue.submits(&[title.list(SIZE, |_| ()).0]);
        title.queue.presents(title.shown);
        let (_, calls, _) = title.did();
        assert!(calls.iter().all(|call| call.depth != read), "another frame's depth is written over the one being read");
    }
}

#[test]
fn a_shot_asked_for_behind_the_generation_leaves_the_pair_and_takes_the_next_frame() {
    let Some(title) = Title::set_up("a_shot_asked_for_behind_the_generation_leaves_the_pair_and_takes_the_next_frame", true, &[]) else { return };
    title.going();
    let path = std::env::temp_dir().join(format!("vesuvite-shot-on-{}.png", std::process::id()));
    title.log.stage.stops_at("acquire", move || crate::capture::shoot(path));
    assert_eq!(title.frame(), PAIR);
    assert!(crate::capture::shot().is_none());
    assert_eq!(title.frame(), ALONE);
    assert!(crate::capture::shot().is_some());
    assert_eq!((refused("bypassed"), counts().made, counts().generated_queued), (1, 2, 2), "nothing is generated for a frame that is read back");
    assert_eq!([title.frame(), title.frame()], [ANEW, PAIR]);
}

mod encoding;
mod history;
mod kept;
mod setting;
mod shutdown;
mod turns;

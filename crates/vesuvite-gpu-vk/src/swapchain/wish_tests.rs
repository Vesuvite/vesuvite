use super::present_thread::ACQUIRE_BUDGET;
use super::tests::{cmd, entry, insert, sem};
use super::wish::{Admission, EXTRA_ACQUIRE_BUDGET, images_to_ask};
use super::*;

fn wished(images: u32, surface_min: u32, wish: u32) -> SwapchainEntry {
    SwapchainEntry { pictures: Pictures { wish, surface_min }, ..entry(images, true) }
}

fn pair() -> (SwapchainState, SwapchainHandle) {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, wished(6, 3, 6));
    st.hold_image(sc, 0, sem(10)).unwrap();
    st.hold_image(sc, 1, sem(11)).unwrap();
    (st, sc)
}

fn timeline(i: u32) -> FenceHandle {
    FenceHandle::from_parts(200 + i, 1)
}

#[test]
fn without_a_wish_the_driver_is_asked_for_what_it_always_was() {
    for min in 1..=8 {
        for max in std::iter::once(0).chain(min..=8) {
            let mut before = SWAPCHAIN_MIN_IMAGES.max(min);
            if max > 0 {
                before = before.min(max);
            }
            assert_eq!(images_to_ask(0, min, max), before, "min {min} max {max}");
        }
    }
    let wish = Wish::default();
    for images in 0..=3 {
        assert!(!wish.set(images).unwrap(), "{images} pictures are no wish");
        assert_eq!(wish.get().images, 0);
    }
}

#[test]
fn a_wish_stays_inside_the_surfaces_limits() {
    assert_eq!(images_to_ask(6, 3, 8), 6);
    assert_eq!(images_to_ask(6, 3, 0), 6, "0 is no upper limit");
    assert_eq!(images_to_ask(6, 2, 4), 4);
    assert_eq!(images_to_ask(6, 7, 8), 7);
}

#[test]
fn the_surfaces_minimum_says_how_many_may_be_held() {
    let holdable = |min, granted| Pictures { wish: 6, surface_min: min }.holdable(granted);
    assert_eq!(holdable(3, 6), 4);
    assert_eq!(holdable(3, 3), 1, "three pictures of a surface that needs three hold no pair");
    assert_eq!(holdable(2, 3), 2);
    assert_eq!(holdable(1, 6), 6, "headless");
}

#[test]
fn an_acquire_beside_held_pictures_waits_short_or_not_at_all() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, wished(3, 2, 6));
    assert_eq!(st.admit_acquire(sc, 6).unwrap(), Admission::Within(ACQUIRE_BUDGET));
    st.hold_image(sc, 0, sem(10)).unwrap();
    assert_eq!(st.admit_acquire(sc, 6).unwrap(), Admission::Within(EXTRA_ACQUIRE_BUDGET));
    st.hold_image(sc, 1, sem(11)).unwrap();
    assert_eq!(st.admit_acquire(sc, 6).unwrap(), Admission::Within(Duration::ZERO), "more than the surface promises is asked for once");
}

#[test]
fn without_a_wish_a_second_acquire_and_an_out_of_date_one_go_as_before() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, wished(3, 3, 0));
    st.hold_image(sc, 0, sem(10)).unwrap();
    assert_eq!(st.admit_acquire(sc, 0).unwrap(), Admission::Within(ACQUIRE_BUDGET));
    assert!(!st.stay_for_held(sc, 0), "the swapchain is rebuilt at once, whatever is held");
    assert_eq!(st.entry_mut(sc).unwrap().status, PresentStatus::Ok);
    assert_eq!(st.admit_acquire(sc, 0).unwrap(), Admission::Within(ACQUIRE_BUDGET));
}

#[test]
fn a_changed_wish_waits_until_nothing_is_held() {
    let (mut st, sc) = pair();
    for held in [2, 1] {
        assert!(matches!(st.admit_acquire(sc, 0).unwrap(), Admission::Within(_)), "{held} held");
        st.take_present(sc, held - 1, 1, true).unwrap();
    }
    assert_eq!(st.admit_acquire(sc, 0).unwrap(), Admission::Rebuild);
    assert_eq!(st.admit_acquire(sc, 6).unwrap(), Admission::Within(ACQUIRE_BUDGET), "the wish came back");
}

#[test]
fn an_out_of_date_second_acquire_leaves_the_first_picture_presentable() {
    for made_for in [6, 0] {
        let mut st = SwapchainState::new();
        let sc = insert(&mut st, wished(6, 3, made_for));
        st.hold_image(sc, 0, sem(10)).unwrap();
        assert!(st.stay_for_held(sc, 6), "also before the swapchain follows the wish");
        assert!(matches!(st.admit_acquire(sc, 6).unwrap(), Admission::Within(_)), "however often it is asked");
        let (plan, status) = st.take_present(sc, 0, 1, true).unwrap();
        assert!(plan.is_some());
        assert_eq!(status, PresentStatus::OutOfDate, "the title learns that it must resize");
        assert!(!st.stay_for_held(sc, 6), "an out-of-date acquire rebuilds now");
    }
}

#[test]
fn a_picture_acquired_again_has_another_token() {
    let (mut st, sc) = pair();
    let (first, _) = st.hold_image(sc, 2, sem(12)).unwrap();
    assert_eq!(st.index_held(sc, first).unwrap(), 2);
    st.take_present(sc, 2, 1, true).unwrap();
    assert!(st.index_held(sc, first).is_err(), "presented");
    let (again, _) = st.hold_image(sc, 2, sem(13)).unwrap();
    assert!(st.index_held(sc, first).is_err(), "the same index, held by another acquire");
    assert_eq!(st.index_held(sc, again).unwrap(), 2);
    assert!(st.index_held(sc, 2).is_err(), "a bare index is no token");
}

#[test]
fn a_picture_nobody_took_blocks_no_rebuild_until_somebody_does() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, wished(6, 3, 6));
    let (token, _) = st.hold_image(sc, 0, sem(10)).unwrap();
    st.let_go(sc, token);
    assert!(!st.stay_for_held(sc, 6) && !st.is_extra(sc, 6));
    assert!(st.index_held(sc, token).is_err());
    assert!(st.take_up(sc, token));
    assert!(st.stay_for_held(sc, 6) && st.index_held(sc, token).is_ok());
    st.take_present(sc, 0, 1, true).unwrap();
    assert!(!st.take_up(sc, token), "gone");
}

#[test]
fn a_present_the_driver_refused_leaves_a_picture_that_blocks_no_rebuild() {
    let (mut st, sc) = pair();
    let plan = st.take_present(sc, 0, 1, true).unwrap().0.unwrap();
    st.take_present(sc, 1, 1, true).unwrap();
    st.note_presented(&plan, &Presented::Stranded { submitted: true, error: BackendError::Other("x".into()) });
    assert!(st.entry_mut(sc).unwrap().chains[0].held.is_some());
    assert!(!st.stay_for_held(sc, 6));
}

#[test]
fn a_rejected_second_write_leaves_the_state_of_the_first() {
    let (mut st, sc) = pair();
    for list in [cmd(1), cmd(2)] {
        st.bind_writer(sc, 0, list).unwrap();
    }
    st.take_writer_sync(&[cmd(1)]).unwrap();
    let rejected = st.take_writer_sync(&[cmd(2)]).unwrap();
    st.restore_writer_sync(rejected.undo);
    let plan = st.take_present(sc, 0, 1, true).unwrap().0.unwrap();
    assert_eq!((plan.transition, plan.acquire_wait, plan.wait_value), (None, None, 1));
    assert_eq!(st.unwritten_presents, 0, "the good picture is shown");
}

#[test]
fn one_list_writes_both_pictures_and_waits_for_both() {
    let (mut st, sc) = pair();
    for image in 0..2 {
        st.bind_writer(sc, image, cmd(1)).unwrap();
    }
    let sync = st.take_writer_sync(&[cmd(1)]).unwrap();
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    assert_eq!(sync.bin_waits, vec![(sem(10), all), (sem(11), all)]);
    assert_eq!(sync.signals, vec![(timeline(0), 1), (timeline(1), 1)]);
    let [a, b] = [0, 1].map(|image| st.take_present(sc, image, 7, true).unwrap().0.unwrap());
    for (plan, image) in [(&a, 0), (&b, 1)] {
        assert_eq!((plan.transition, plan.acquire_wait), (None, None), "picture {image} is written");
        assert_eq!((plan.timeline, plan.wait_value, plan.signal_value), (timeline(image), 1, 2));
    }
    assert!(b.present_id > a.present_id, "both pictures of frame 7 are told apart");
    assert_eq!(st.unwritten_presents, 0);
}

#[test]
fn two_lists_write_a_picture_each_in_one_submission_or_two() {
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let (mut st, sc) = pair();
    st.bind_writer(sc, 0, cmd(1)).unwrap();
    st.bind_writer(sc, 1, cmd(2)).unwrap();
    let both = st.take_writer_sync(&[cmd(1), cmd(2)]).unwrap();
    assert_eq!(both.bin_waits, vec![(sem(10), all), (sem(11), all)]);
    st.restore_writer_sync(both.undo);

    let first = st.take_writer_sync(&[cmd(1)]).unwrap();
    assert_eq!((first.bin_waits, first.signals), (vec![(sem(10), all)], vec![(timeline(0), 1)]));
    let second = st.take_writer_sync(&[cmd(2)]).unwrap();
    st.restore_writer_sync(second.undo);
    let a = st.take_present(sc, 0, 1, true).unwrap().0.unwrap();
    let b = st.take_present(sc, 1, 1, true).unwrap().0.unwrap();
    assert_eq!(a.transition, None);
    assert_eq!(b.acquire_wait, Some(sem(11)), "the failed submission consumed nothing: the present gives the picture back");
    assert!(b.transition.is_some());
}

#[test]
fn a_picture_held_over_the_next_frame_is_shown_with_a_later_id() {
    let (mut st, sc) = pair();
    st.bind_writer(sc, 0, cmd(1)).unwrap();
    st.bind_writer(sc, 1, cmd(1)).unwrap();
    st.take_writer_sync(&[cmd(1)]).unwrap();
    let mut ids = vec![st.take_present(sc, 0, 5, true).unwrap().0.unwrap().present_id];
    st.hold_image(sc, 2, sem(12)).unwrap();
    st.bind_writer(sc, 2, cmd(2)).unwrap();
    let next = st.take_writer_sync(&[cmd(2)]).unwrap();
    assert_eq!(next.signals, vec![(timeline(2), 1)], "the next frame's list has nothing to do with the held picture");
    let late = st.take_present(sc, 1, 5, true).unwrap().0.unwrap();
    assert_eq!((late.wait_value, late.transition), (1, None));
    ids.push(late.present_id);
    ids.push(st.take_present(sc, 2, 6, true).unwrap().0.unwrap().present_id);
    assert_eq!(ids, vec![5, 6, 7]);
}

#[test]
fn a_lost_surface_refuses_the_second_picture_and_keeps_it_for_the_teardown() {
    let (mut st, sc) = pair();
    let a = st.take_present(sc, 0, 1, true).unwrap().0.unwrap();
    st.note_presented(&a, &Presented::Faulted(PresentFault::SurfaceLost));
    assert!(st.take_present(sc, 1, 1, true).is_err());
    assert!(st.admit_acquire(sc, 6).is_err());
    assert!(st.entry_mut(sc).unwrap().chains[1].held.is_some());
}

#[test]
fn the_same_answer_of_the_driver_is_told_once() {
    let mut st = SwapchainState::new();
    let pictures = Pictures { wish: 6, surface_min: 3 };
    let six = Granted { pictures, surface_max: 8, asked: 6, granted: 6, mode: None, client_sets_size: false, size: [64, 32], queue: QueueKind::Compute };
    let screen = |hz: u64| Some((Duration::from_nanos(1_000_000_000 / hz), "A".to_owned()));
    assert!(st.is_news(six, None));
    assert!(!st.is_news(six, None));
    assert!(st.is_news(six, screen(60)));
    assert!(!st.is_news(six, screen(60)));
    assert!(st.is_news(six, screen(240)), "on another screen");
    assert!(st.is_news(Granted { granted: 4, ..six }, screen(240)));
    assert!(st.is_news(Granted { size: [128, 32], ..six }, screen(240)), "resized");
}

#[test]
fn a_failure_belongs_to_the_wish_it_was_made_for() {
    let wish = Wish::default();
    wish.set(6).unwrap();
    let tried = wish.get();
    wish.set(0).unwrap();
    wish.set(6).unwrap();
    wish.failed(tried, 0);
    assert_eq!(wish.get().images, 6, "the later wish for the same number stands");
    assert!(!wish.set(6).unwrap(), "and is not refused");
    wish.failed(wish.get(), 0);
    assert_eq!(wish.get().images, 0);
    assert!(wish.set(6).is_err());
}

#[test]
fn no_question_to_the_driver_reaches_past_the_budget() {
    use super::acquire::acquire_until;
    let mut slices = Vec::new();
    let started = Instant::now();
    let none = acquire_until(started + Duration::from_millis(150), |slice| {
        slices.push(slice);
        std::thread::sleep(Duration::from_nanos(slice));
        Err(vk::Result::TIMEOUT)
    });
    assert!(none.is_err());
    assert_eq!(slices[0], 100_000_000);
    assert!(slices[1..].iter().all(|&s| s <= 50_000_000), "{slices:?} after {:?}", started.elapsed());
    let mut asked = 0;
    let _ = acquire_until(Instant::now(), |slice| {
        asked += 1;
        assert_eq!(slice, 0);
        Err(vk::Result::NOT_READY)
    });
    assert_eq!(asked, 1);
}

#[test]
fn what_happens_ahead_of_the_drivers_call_counts_against_the_deadline() {
    use super::acquire::acquire_until;
    use super::rebuild::admitted;
    let (state, sc, _) = super::rebuild_tests::live(0);
    let until = Instant::now() + Duration::from_millis(40);
    let end = admitted(&state, &Wish::default(), &mut super::rebuild_tests::Driver::new(&state, &[]), sc, Some(until)).unwrap();
    assert_eq!(end, until, "the caller's own instant, no rest of it");
    // A semaphore is made meanwhile.
    std::thread::sleep(Duration::from_millis(60));
    let mut slices = Vec::new();
    let none = acquire_until(end, |slice| {
        slices.push(slice);
        Err(vk::Result::TIMEOUT)
    });
    assert!(none.is_err());
    assert_eq!(slices, [0]);
}

#[test]
fn a_write_rejected_after_a_resize_turns_back_its_own_chain_and_no_other() {
    for early in [false, true] {
        let mut st = SwapchainState::new();
        let sc = insert(&mut st, wished(3, 3, 0));
        st.hold_image(sc, 0, sem(10)).unwrap();
        st.bind_writer(sc, 0, cmd(1)).unwrap();
        let rejected = st.take_writer_sync(&[cmd(1)]).unwrap();

        let mut new = wished(3, 3, 0);
        new.chains[0].timeline = FenceHandle::from_parts(900, 1);
        let mut old = st.replace_entry(sc, new).ok().unwrap();
        // As `Core::retire` leaves a picture whose acquire a writer is to wait for.
        let held = old.chains[0].held.take().unwrap();
        assert!(held.acquire_waited);
        old.acquire_pool.push(AcquireSem { sem: held.acquire_sem, wait: AcquireWait::After(timeline(0), 1) });
        st.hold_image(sc, 0, sem(20)).unwrap();
        st.bind_writer(sc, 0, cmd(2)).unwrap();
        st.take_writer_sync(&[cmd(2)]).unwrap();
        if early {
            st.restore_writer_sync(rejected.undo);
            st.push_retired(old, Some(sc), true);
        } else {
            st.push_retired(old, Some(sc), true);
            st.restore_writer_sync(rejected.undo);
        }

        let chain = &st.entry_mut(sc).unwrap().chains[0];
        let held = chain.held.as_ref().unwrap();
        assert_eq!((chain.written, held.acquire_waited, held.presentable), (1, true, true), "the new chain keeps its write");
        let retired = &st.retired[0].entry;
        assert_eq!(retired.chains[0].written, 0, "nothing waits for the value nobody signals");
        assert_eq!(retired.acquire_pool, [AcquireSem { sem: sem(10), wait: AcquireWait::Undrained(timeline(0)) }]);
        assert_eq!(st.pending_drains(None).len(), 1, "the acquire is drained");
        assert!(st.late_undos.is_empty());
    }
}

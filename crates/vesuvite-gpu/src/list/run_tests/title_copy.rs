//! Frame generation's copies of depth and motion vectors (`crate::dlssfg`), from the title's dispatch to its present.

use std::sync::atomic::{AtomicU32, Ordering};

use super::*;
use crate::dlssfg::{Dispatched, dispatched, taken_for_test};
use crate::hudless::Why;
use crate::queue::QueueForTest;
use crate::titlecopy::Frame;

fn set_up(name: &str) -> Option<(Log, This, This)> {
    let log = isolated(&format!("title_copy::{name}"))?;
    log.done.store(1 << 40, Ordering::Release);
    crate::dlssfg::generates_for_test();
    Some((log, texture(D32, 2), texture(34, 4)))
}

/// The first answer, a bounded number of looks long: the thread that watches values may have taken the held list and still be sending it.
fn once_sent<T>(mut asks: impl FnMut() -> Option<T>) -> Option<T> {
    (0..5_000).find_map(|_| {
        asks().or_else(|| {
            std::thread::sleep(std::time::Duration::from_millis(1));
            None
        })
    })
}

/// The title's upscaler runs in `list`.
fn upscales(list: &TitleList, depth: This, vectors: This) {
    upscales_as(list, depth, vectors, 0.0);
}

/// [`upscales`], the dispatch known again by `tag`.
fn upscales_as(list: &TitleList, depth: This, vectors: This, tag: f32) {
    crate::list::with_state(list.0, |host, _| dispatched(host, || Dispatched::for_test(depth, vectors, tag)));
}

#[test]
fn the_copy_is_ordered_against_any_use_of_the_title_before_and_behind_it() {
    let Some((log, depth, vectors)) = set_up("the_copy_is_ordered_against_any_use_of_the_title_before_and_behind_it") else { return };
    let host = crate::host::HostList::new(CmdListHandle::from_parts(0x7_0001, 1));
    let cmd = host.unnamed();
    dispatched(&host, || Dispatched::for_test(depth, vectors, 0.0));
    let said = log.take(cmd);
    let at = |what: &str| said.iter().position(|s| s.contains(what)).unwrap_or_else(|| panic!("no {what} in {said:#?}"));
    // Every stage and access of the title's, then a copy's read; and back.
    let (before, after) = (at("GlobalBarrier { sync: [1, 512], access: [0, 2048] }"), at("GlobalBarrier { sync: [512, 1], access: [2048, 0] }"));
    for title in [depth, vectors] {
        let title = crate::resource::host_resource(title).expect("made");
        let copy = said.iter().position(|s| s.starts_with("copy_image_whole") && s.ends_with(&format!("{title:?})"))).expect("a copy of it");
        assert!(before < copy && copy < after, "{said:#?}");
        assert!(!said.iter().any(|s| s.contains("TextureBarrier") && s.contains(&format!("image: {title:?}"))), "the title's layout is left alone");
    }
}

#[test]
fn a_frame_has_its_inputs_only_from_a_list_the_host_accepted() {
    let Some((_, depth, vectors)) = set_up("a_frame_has_its_inputs_only_from_a_list_the_host_accepted") else { return };
    let queue = QueueForTest::new();
    let list = TitleList::new();
    upscales(&list, depth, vectors);
    list.close();
    queue.submits(&[list.0]);
    assert!(taken_for_test(queue.presents(vectors)).is_some());

    // One list of the batch is poisoned: the host sends none of it.
    let (good, bad) = (TitleList::new(), TitleList::new());
    upscales(&good, depth, vectors);
    bad.work().lock().host_list().expect("a host list").fail(crate::host::RecordFault::PacketsLost);
    good.close();
    bad.close();
    queue.submits(&[good.0, bad.0]);
    assert!(taken_for_test(queue.presents(vectors)).is_none(), "the card never filled them");

    // Recorded, and reset without a submission.
    good.reset();
    upscales(&good, depth, vectors);
    good.close();
    good.reset();
    good.close();
    queue.submits(&[good.0]);
    assert!(taken_for_test(queue.presents(vectors)).is_none());
}

/// The title's present of `texture` on a thread of its own, which first is given its number and its open gate, then runs `between`; its frame and the tag of the inputs it is given.
fn presents_aside(queue: &'static QueueForTest, texture: This, between: impl FnOnce() + Send + 'static) -> std::thread::JoinHandle<(Frame, Option<f32>)> {
    let (texture, before) = (texture as usize, queue.posted());
    let aside = std::thread::spawn(move || {
        QueueForTest::stops_next(between);
        let frame = queue.presents(texture as This);
        (frame, tag_of(frame))
    });
    assert!(once_sent(|| (queue.posted() > before).then_some(())).is_some(), "the present was called");
    aside
}

fn tag_of(frame: Frame) -> Option<f32> {
    taken_for_test(frame).map(|(_, tag)| tag)
}

/// A closed list that ran the upscaler, known by `tag`; behind a wait for `word` if there is one.
fn upscaled(depth: This, vectors: This, tag: f32, word: Option<&AtomicU32>) -> TitleList {
    let list = TitleList::new();
    if let Some(word) = word {
        waits::wait_value(list.0, word.as_ptr() as u64, 7, 1, u32::MAX, 0);
    }
    upscales_as(&list, depth, vectors, tag);
    list.close();
    list
}

fn stores(word: &AtomicU32) {
    word.store(1, Ordering::Release);
    crate::queue::release_held(false, crate::queue::Releaser::Fence);
}

/// A title's call gives its lists to the host at once, though the card gets and ends them later: the frame's inputs are there when the present asks, whatever has landed.
#[test]
fn inputs_are_there_while_nothing_of_the_frame_has_landed() {
    let Some((log, depth, vectors)) = set_up("inputs_are_there_while_nothing_of_the_frame_has_landed") else { return };
    assert!(crate::host::late(), "as in the game");
    log.done.store(0, Ordering::Release);
    let queue: &QueueForTest = leaked(QueueForTest::new());
    let word: &AtomicU32 = leaked(AtomicU32::new(0));
    let (at_once, waits) = (upscaled(depth, vectors, 1.0, None), upscaled(depth, vectors, 2.0, Some(word)));
    queue.submits(&[at_once.0]);
    assert_eq!(tag_of(queue.presents(vectors)), Some(1.0));
    // Sent by the thread that stores the value, ahead of the present's gate.
    queue.submits(&[waits.0]);
    let shown = presents_aside(queue, vectors, || ());
    stores(word);
    assert_eq!(shown.join().expect("presented").1, Some(2.0));
}

#[test]
fn a_part_that_waits_hands_its_inputs_on_when_it_runs_and_to_its_own_frame() {
    let Some((_, depth, vectors)) = set_up("a_part_that_waits_hands_its_inputs_on_when_it_runs_and_to_its_own_frame") else { return };
    let queue: &QueueForTest = leaked(QueueForTest::new());
    let word: &AtomicU32 = leaked(AtomicU32::new(0));
    let (waits, next) = (upscaled(depth, vectors, 1.0, Some(word)), upscaled(depth, vectors, 2.0, None));
    queue.submits(&[waits.0]);
    assert_ne!(queue.holds(), 0, "it stands at the value");
    let first = presents_aside(queue, vectors, || ());
    // The next frame's list is submitted while the present of this one still waits for its line.
    queue.submits(&[next.0]);
    stores(word);
    assert_eq!(first.join().expect("presented").1, Some(1.0));
    assert_eq!(tag_of(queue.presents(vectors)), Some(2.0), "the next frame's stay for it");
}

#[test]
fn a_present_on_a_ready_queue_ahead_of_one_that_waits_on_another_has_its_own_inputs() {
    let Some((_, depth, vectors)) = set_up("a_present_on_a_ready_queue_ahead_of_one_that_waits_on_another_has_its_own_inputs") else { return };
    let [waiting, ready]: [&QueueForTest; 2] = [leaked(QueueForTest::new()), leaked(QueueForTest::new())];
    let word: &AtomicU32 = leaked(AtomicU32::new(0));
    let lists = [upscaled(depth, vectors, 1.0, Some(word)), upscaled(depth, vectors, 2.0, None), upscaled(depth, vectors, 3.0, None)];
    waiting.submits(&[lists[0].0]);
    let first = presents_aside(waiting, vectors, || ());
    ready.submits(&[lists[1].0]);
    let second = ready.presents(vectors);
    assert_eq!(tag_of(second), Some(2.0), "posted later, shown first");
    // Its next one is on the card before the waiting one goes on.
    ready.submits(&[lists[2].0]);
    stores(word);
    let (frame, tag) = first.join().expect("presented");
    assert_eq!(tag, Some(1.0));
    assert_ne!(frame, second);
    assert_eq!(tag_of(ready.presents(vectors)), Some(3.0));
}

#[test]
fn two_presents_of_one_queue_whose_threads_run_in_the_other_order_never_change_inputs() {
    let Some((_, depth, vectors)) = set_up("two_presents_of_one_queue_whose_threads_run_in_the_other_order_never_change_inputs") else { return };
    let queue: &QueueForTest = leaked(QueueForTest::new());
    let word: &AtomicU32 = leaked(AtomicU32::new(0));
    let lists = [upscaled(depth, vectors, 1.0, Some(word)), upscaled(depth, vectors, 2.0, None)];
    let (go, gone) = std::sync::mpsc::channel::<()>();
    queue.submits(&[lists[0].0]);
    let first = presents_aside(queue, vectors, move || gone.recv_timeout(std::time::Duration::from_secs(20)).expect("the second is through"));
    queue.submits(&[lists[1].0]);
    let second = presents_aside(queue, vectors, || ());
    stores(word);
    let (later, tag) = second.join().expect("presented");
    assert_eq!(tag, Some(2.0), "the first one's gate opened first, its thread sleeps");
    go.send(()).expect("it waits");
    let (earlier, tag) = first.join().expect("presented");
    assert!(later.follows(earlier));
    assert_eq!(tag, None, "a later frame was shown: its own are gone, and it has no other's");
}

#[test]
fn a_present_that_passes_a_submission_called_before_it_leaves_its_inputs_to_nobody() {
    let Some((_, depth, vectors)) = set_up("a_present_that_passes_a_submission_called_before_it_leaves_its_inputs_to_nobody") else { return };
    let queue: &QueueForTest = leaked(QueueForTest::new());
    let (late, next) = (upscaled(depth, vectors, 1.0, None), upscaled(depth, vectors, 2.0, None));
    let shown = vectors as usize;
    QueueForTest::stops_next(move || {
        let passes = std::thread::spawn(move || tag_of(queue.presents(shown as This)));
        assert_eq!(passes.join().expect("presented"), None, "the card does not have them yet");
    });
    queue.submits(&[late.0]);
    assert_eq!(queue.posted(), 1);
    queue.submits(&[next.0]);
    assert_eq!(tag_of(queue.presents(vectors)), Some(2.0));
    // Alone, they would be taken for the next frame's.
    let late = upscaled(depth, vectors, 3.0, None);
    QueueForTest::stops_next(move || {
        std::thread::spawn(move || queue.presents(shown as This)).join().expect("presented");
    });
    queue.submits(&[late.0]);
    assert_eq!(tag_of(queue.presents(vectors)), None);
}

#[test]
fn a_frame_one_submission_of_which_was_passed_by_its_present_has_no_inputs_at_all() {
    let Some((_, depth, vectors)) = set_up("a_frame_one_submission_of_which_was_passed_by_its_present_has_no_inputs_at_all") else { return };
    let queue: &QueueForTest = leaked(QueueForTest::new());
    let shown = vectors as usize;
    let (first, passed) = (upscaled(depth, vectors, 1.0, None), upscaled(depth, vectors, 2.0, None));
    queue.submits(&[first.0]);
    QueueForTest::stops_next(move || {
        let passes = std::thread::spawn(move || tag_of(queue.presents(shown as This)));
        assert_eq!(passes.join().expect("presented"), None, "the first dispatch alone looks like the whole frame");
    });
    queue.submits(&[passed.0]);
    assert_eq!(queue.posted(), 1);
    let next = upscaled(depth, vectors, 3.0, None);
    queue.submits(&[next.0]);
    assert_eq!(tag_of(queue.presents(vectors)), Some(3.0), "nothing is underway any more");
}

#[test]
fn a_first_frame_part_of_which_went_as_nobodys_has_no_inputs_at_all() {
    let Some((_, depth, vectors)) = set_up("a_first_frame_part_of_which_went_as_nobodys_has_no_inputs_at_all") else { return };
    let (late, other) = (QueueForTest::new(), QueueForTest::new());
    let lists = [1.0, 2.0, 3.0].map(|tag| upscaled(depth, vectors, tag, None));
    late.submits(&[lists[0].0]);
    assert_eq!(tag_of(other.presents(vectors)), None);
    late.submits(&[lists[1].0]);
    assert_eq!(tag_of(late.presents(vectors)), None, "its first dispatch went before it ever presented");
    late.submits(&[lists[2].0]);
    assert_eq!(tag_of(late.presents(vectors)), Some(3.0));
}

#[test]
fn inputs_submitted_on_a_queue_that_does_not_present_are_nobodys_and_counted() {
    let Some((_, depth, vectors)) = set_up("inputs_submitted_on_a_queue_that_does_not_present_are_nobodys_and_counted") else { return };
    let (other, presenting) = (QueueForTest::of_kind(2), QueueForTest::new());
    let list = upscaled(depth, vectors, 1.0, None);
    other.submits(&[list.0]);
    let before = crate::titlecopy::elsewhere_for_test();
    assert_eq!(tag_of(presenting.presents(vectors)), None);
    assert_eq!(crate::titlecopy::elsewhere_for_test(), before + 1);
    assert_eq!(tag_of(presenting.presents(vectors)), None);
}

/// The interface is laid over `shown` in `list`; the reason keeps the copy itself out of it.
fn lays(list: &TitleList, shown: vesuvite_gpu_abi::ImageId) {
    let backend = crate::backend::backend().expect("installed");
    let targets = [(shown, vesuvite_gpu_abi::RtvDesc::default())];
    crate::list::with_state(list.0, |host, _| crate::hudless::before_interface(backend, host, &targets, Err(Why::NotOneTriangle)));
}

#[test]
fn what_is_known_of_the_interface_goes_to_the_frame_the_title_submitted_it_in() {
    let Some((_, texture, _)) = set_up("what_is_known_of_the_interface_goes_to_the_frame_the_title_submitted_it_in") else { return };
    crate::hudless::tests::ON.set(true);
    let shown = crate::resource::host_resource(texture).expect("made");
    let asks = |frame: Frame| crate::hudless::for_present(shown, frame).err();
    let queue: &QueueForTest = leaked(QueueForTest::new());
    let word: &AtomicU32 = leaked(AtomicU32::new(0));
    let (good, bad, waits, next) = (TitleList::new(), TitleList::new(), TitleList::new(), TitleList::new());
    lays(&good, shown);
    good.close();
    queue.submits(&[good.0]);
    assert_eq!(asks(queue.presents(texture)), Some(Why::NotOneTriangle));

    // One list of the batch is poisoned: the host sends none of it.
    good.reset();
    lays(&good, shown);
    bad.work().lock().host_list().expect("a host list").fail(crate::host::RecordFault::PacketsLost);
    good.close();
    bad.close();
    queue.submits(&[good.0, bad.0]);
    assert_eq!(asks(queue.presents(texture)), Some(Why::NoDraw));

    waits::wait_value(waits.0, word.as_ptr() as u64, 7, 1, u32::MAX, 0);
    lays(&waits, shown);
    lays(&next, shown);
    waits.close();
    next.close();
    queue.submits(&[waits.0]);
    let first = presents_aside(queue, texture, || ());
    queue.submits(&[next.0]);
    stores(word);
    let frame = first.join().expect("presented").0;
    let own = asks(frame);
    assert_eq!(own, Some(Why::NotOneTriangle), "one draw, not two");
    assert_eq!(asks(queue.presents(texture)), Some(Why::NotOneTriangle), "the next frame's stayed for it");
}

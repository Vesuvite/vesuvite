//! Two presents at once: one owns the turn from its generation to its last hand-over.

use std::sync::Mutex;
use std::thread::JoinHandle;

use super::*;
use crate::dlssfg::{MEANWHILE, stepped_back_for_test, waiting_for_test};

static OTHER: Mutex<Option<JoinHandle<()>>> = Mutex::new(None);

/// The next frame, submitted, and its present on a thread of its own.
fn comes_in(queue: &'static QueueForTest, shown: usize, list: usize) -> JoinHandle<()> {
    queue.submits(&[list as This]);
    std::thread::spawn(move || {
        queue.presents(shown as This);
    })
}

fn until(there: impl Fn() -> bool) {
    assert!((0..5_000).any(|_| there() || { std::thread::sleep(std::time::Duration::from_millis(1)); false }), "not in 5 s");
}

/// What was generated, acquired and shown, in its order.
fn order(said: &[String]) -> Vec<&str> {
    said.iter().map(|s| s.split(' ').next().unwrap()).filter(|s| ["generate", "acquire", "present"].contains(s)).collect()
}

const A_PAIR: [&str; 5] = ["generate", "acquire", "acquire", "present", "present"];

#[test]
fn a_present_that_comes_in_behind_anothers_generation_waits_and_the_pairs_do_not_mix() {
    let Some(title) = Title::set_up("turns::a_present_that_comes_in_behind_anothers_generation_waits_and_the_pairs_do_not_mix", true, &[]) else { return };
    title.going();
    title.queue.submits(&[title.list(SIZE, |_| ()).0]);
    title.log.stage.take();
    let next = title.list(SIZE, |_| ());
    let (queue, shown, list) = (title.queue, title.shown as usize, next.0 as usize);
    title.log.stage.stops_at("acquire", move || {
        let other = comes_in(queue, shown, list);
        until(|| waiting_for_test() == 1 || other.is_finished());
        *OTHER.lock().unwrap() = Some(other);
    });
    title.queue.presents(title.shown);
    OTHER.lock().unwrap().take().expect("came in").join().expect("presented");
    let (did, _, said) = title.did();
    assert_eq!(did, Did { shown: 4, calls: 2 });
    assert_eq!(order(&said), [A_PAIR, A_PAIR].concat(), "{said:?}");
    assert_eq!(refused("went past"), 0);
}

#[test]
fn a_present_goes_past_a_turn_that_does_not_end_and_leaves_its_picture_alone() {
    let Some(title) = Title::set_up("turns::a_present_goes_past_a_turn_that_does_not_end_and_leaves_its_picture_alone", true, &[]) else { return };
    title.going();
    title.queue.submits(&[title.list(SIZE, |_| ()).0]);
    title.log.stage.take();
    let next = title.list(SIZE, |_| ());
    let (queue, shown, list) = (title.queue, title.shown as usize, next.0 as usize);
    title.log.stage.stops_at("acquire", move || comes_in(queue, shown, list).join().expect("presented"));
    title.queue.presents(title.shown);
    let (did, _, said) = title.did();
    assert_eq!(did, Did { shown: 3, calls: 1 }, "nobody wrote the picture this one shows");
    assert_eq!(order(&said), ["generate", "acquire", "acquire", "present", "acquire", "present", "present"], "{said:?}");
    assert_eq!(refused("went past"), 1);
    assert_eq!((refused("overtaken"), stepped_back_for_test()), (0, 1), "overtaken with its pictures acquired: shown behind the later one, and counted");
    assert_eq!([title.frame(), title.frame()], [ANEW, PAIR], "the generator did not see the one that went past, and its inputs are not in the way");
}

#[test]
fn a_present_that_went_past_does_not_come_between_the_two_of_a_pair() {
    let Some(title) = Title::set_up("turns::a_present_that_went_past_does_not_come_between_the_two_of_a_pair", true, &[]) else { return };
    title.going();
    title.queue.submits(&[title.list(SIZE, |_| ()).0]);
    title.log.stage.take();
    let next = title.list(SIZE, |_| ());
    let (queue, shown, list) = (title.queue, title.shown as usize, next.0 as usize);
    let log = title.log;
    title.log.stage.stops_at("present", move || {
        let other = comes_in(queue, shown, list);
        until(|| refused("went past") == 1);
        // It has its picture and would show it.
        until(|| log.stage.held() == 2);
        std::thread::sleep(std::time::Duration::from_millis(50));
        *OTHER.lock().unwrap() = Some(other);
    });
    title.queue.presents(title.shown);
    OTHER.lock().unwrap().take().expect("came in").join().expect("presented");
    let (_, _, said) = title.did();
    assert_eq!(order(&said), ["generate", "acquire", "acquire", "present", "acquire", "present", "present"], "{said:?}");
    let shown: Vec<_> = said.iter().filter(|s| s.starts_with("present")).collect();
    assert_eq!(shown[..2], ["present 0", "present 1"], "{said:?}");
}

#[test]
fn a_frame_overtaken_before_it_acquires_is_left_out_and_nothing_goes_back() {
    let Some(title) = Title::set_up("turns::a_frame_overtaken_before_it_acquires_is_left_out_and_nothing_goes_back", true, &[]) else { return };
    title.going();
    title.queue.submits(&[title.list(SIZE, |_| ()).0]);
    title.log.stage.take();
    let next = title.list(SIZE, |_| ());
    let (queue, shown, list) = (title.queue, title.shown as usize, next.0 as usize);
    // Behind its generation.
    MEANWHILE.set(Some(Box::new(move || comes_in(queue, shown, list).join().expect("presented"))));
    title.queue.presents(title.shown);
    let (did, _, said) = title.did();
    assert_eq!(did, Did { shown: 1, calls: 1 }, "{said:?}");
    assert_eq!(order(&said).into_iter().filter(|s| *s != "generate").collect::<Vec<_>>(), ["acquire", "present"], "{said:?}");
    assert_eq!((refused("went past"), refused("overtaken"), stepped_back_for_test()), (1, 1, 0));
    assert_eq!([title.frame(), title.frame()], [ANEW, PAIR]);
}

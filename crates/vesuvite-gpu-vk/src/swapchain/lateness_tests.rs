//! The way of a pair taken apart, with times of the test's.

use std::time::{Duration, Instant};

use vesuvite_gpu_abi::{Lateness, Shows};

use super::lateness::Ways;
use super::paced_tests::Worker;
use super::present_thread::tests::plan;
use super::present_thread::{PresentThread, PresentWorker};
use super::*;

/// What happens to one pair, in microseconds from the moment the card is through with the generated picture.
#[derive(Clone, Copy)]
struct Pair {
    generated_handed: i64,
    woke: i64,
    planned: u64,
    real_handed: i64,
    real_card: i64,
    /// How long each takes from when it can be seen until it is confirmed.
    ways: [i64; 2],
}

/// 0.3 ms late in waking, 0.2 in handing over, 3 behind it.
const PAIR: Pair = Pair { generated_handed: -12_000, woke: 300, planned: 16_000, real_handed: 16_500, real_card: 100, ways: [1_500, 4_500] };

struct Clock(Instant);

impl Clock {
    fn at(&self, us: i64) -> Instant {
        self.0 + Duration::from_micros((1_000_000 + us) as u64)
    }
}

/// Tells of the pair with the ids and marks `id` and `id + 1`, at `from`; `confirmed`: which of the two the driver confirms by themselves.
fn tell(ways: &mut Ways, id: u64, from: i64, pair: Pair, confirmed: [bool; 2]) {
    let clock = Clock(*START.get_or_init(Instant::now));
    let at = |us| clock.at(from + us);
    ways.follows(id, Shows::Generated, id);
    ways.handed(id, at(pair.generated_handed), Some(Duration::ZERO));
    ways.returned(id, at(pair.generated_handed + 50), true);
    ways.follows(id + 1, Shows::Real, id + 1);
    ways.through(id, Some(at(0)), at(pair.woke));
    ways.through(id + 1, Some(at(pair.real_card)), at(pair.real_card + 400));
    let [first, second] = [pair.generated_handed.max(0) + pair.ways[0], pair.real_handed.max(pair.real_card) + pair.ways[1]];
    if confirmed[0] {
        ways.confirmed(id, at(first));
    }
    ways.handed(id + 1, at(pair.real_handed), Some(Duration::from_micros(pair.planned)));
    if confirmed[1] {
        ways.confirmed(id + 1, at(second));
    }
    ways.returned(id + 1, at(pair.real_handed + 120), true);
}

static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

fn one(pair: Pair) -> Lateness {
    let mut ways = Ways::default();
    tell(&mut ways, 1, 0, pair, [true; 2]);
    let l = ways.take();
    assert_eq!((l.measured, l.missed), (1, 0));
    let first = pair.generated_handed.max(0) + pair.ways[0];
    let second = pair.real_handed.max(pair.real_card) + pair.ways[1];
    assert_eq!(l.woke_us + l.handed_us + l.card_us + l.after_us, second - first - pair.planned as i64, "the parts are the whole");
    assert_eq!(ways.take(), Lateness::default(), "since it was asked last");
    l
}

#[test]
fn each_part_is_put_where_it_belongs() {
    let l = one(PAIR);
    assert_eq!((l.woke_us, l.handed_us, l.card_us, l.after_us, l.call_us), (300, 200, 0, 3_000, 120));
    let l = one(Pair { woke: 4_000, real_handed: 20_000, ways: [1_500; 2], ..PAIR });
    assert_eq!((l.woke_us, l.handed_us, l.card_us, l.after_us), (4_000, 0, 0, 0), "our card thread");
    let l = one(Pair { real_handed: 19_300, ways: [1_500; 2], ..PAIR });
    assert_eq!((l.woke_us, l.handed_us, l.card_us, l.after_us), (300, 3_000, 0, 0), "our present thread");
    let l = one(Pair { real_card: 20_000, ways: [1_500; 2], ..PAIR });
    assert_eq!((l.woke_us, l.handed_us, l.card_us, l.card_times, l.after_us), (300, 200, 3_500, 1, 0), "its batch");
    let l = one(Pair { generated_handed: 100, ..PAIR });
    assert_eq!((l.woke_us, l.after_us), (200, 3_000), "a generated picture that is handed over behind the card");
}

#[test]
fn what_is_not_known_to_the_end_is_counted_and_spoils_no_other_pair() {
    let mut ways = Ways::default();
    tell(&mut ways, 1, 0, PAIR, [true, false]);
    tell(&mut ways, 3, 33_000, PAIR, [false, true]);
    tell(&mut ways, 5, 66_000, PAIR, [true; 2]);
    let l = ways.take();
    assert_eq!((l.measured, l.missed, l.after_us), (1, 2, 3_000));

    // The real picture of the first pair and the generated one of the second are refused: 7 and 10 are no pair.
    let at = START.get().copied().unwrap() + Duration::from_secs(1);
    for (id, shows) in [(7, Shows::Generated), (8, Shows::Real), (9, Shows::Generated), (10, Shows::Real)] {
        ways.follows(id, shows, id);
        ways.handed(id, at, Some(Duration::ZERO));
        ways.returned(id, at, id != 8 && id != 9);
        ways.through(id, Some(at), at);
        ways.confirmed(id, at);
    }
    assert_eq!(ways.take().measured, 0, "7 and 10 are of two frames");
    (0..100).for_each(|i| ways.follows(20 + i, Shows::Real, 20 + i));
    tell(&mut ways, 200, 0, PAIR, [true; 2]);
    assert_eq!(ways.take().measured, 1, "it is not full for ever");
}

#[test]
fn a_real_picture_that_did_not_go_at_its_time_is_not_measured() {
    let mut ways = Ways::default();
    let at = Instant::now();
    for (id, shows) in [(1, Shows::Generated), (2, Shows::Real)] {
        ways.follows(id, shows, id);
        ways.handed(id, at, None);
        ways.returned(id, at, true);
        ways.through(id, Some(at), at);
        ways.confirmed(id, at);
    }
    let l = ways.take();
    assert_eq!((l.measured, l.missed), (0, 0));
}

#[test]
fn the_present_thread_writes_down_the_way_of_a_held_pair() {
    let pace = Duration::from_millis(40);
    let worker = Worker::writing();
    let thread = PresentThread::spawn_with(Arc::clone(&worker) as Arc<dyn PresentWorker>, Duration::from_secs(5)).unwrap();
    let start = Instant::now().checked_sub(pace * 5).expect("the machine runs longer");
    for i in 0..5 {
        thread.present_paced(PresentPlan { shows: Shows::Real, present_id: u64::from(i) + 1, ..plan(i) }, start + pace * i);
    }
    thread.sync().unwrap();
    for (id, shows) in [(8, Shows::Generated), (9, Shows::Real)] {
        thread.present(PresentPlan { shows, present_id: id, ..plan(id as u32) });
    }
    // The card is through well behind the hand-over.
    std::thread::sleep(Duration::from_millis(20));
    // Five pictures before, then the two.
    worker.card(Some(7));
    let until = Instant::now() + Duration::from_secs(5);
    while thread.pacing().on_time == 0 && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(1));
    }
    thread.sync().unwrap();
    let ways = worker.ways().unwrap();
    let first = Instant::now();
    ways.lock().unwrap().confirmed(8, first);
    ways.lock().unwrap().confirmed(9, first + pace);
    while Instant::now() < until {
        let l = ways.lock().unwrap().take();
        if l.measured == 1 {
            let whole = l.woke_us + l.handed_us + l.card_us + l.after_us;
            assert!((19_995..=20_000).contains(&whole), "confirmed 40 ms apart, planned were 20: {l:?}");
            assert!(l.woke_us >= 900 && l.handed_us >= 0, "{l:?}");
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("the pair is not written down");
}

#[test]
fn a_refused_present_leaves_its_time_to_be_read_as_any_other() {
    let worker = Worker::writing();
    worker.refuses.store(true, Ordering::SeqCst);
    let thread = PresentThread::spawn_with(Arc::clone(&worker) as Arc<dyn PresentWorker>, Duration::from_secs(5)).unwrap();
    for (id, shows) in [(1, Shows::Generated), (2, Shows::Real)] {
        thread.present(PresentPlan { shows, present_id: id, ..plan(id as u32) });
    }
    thread.sync().unwrap();
    assert!(worker.asked.lock().unwrap().is_empty(), "both batches are under way");
    worker.card(Some(2));
    let until = Instant::now() + Duration::from_secs(5);
    while worker.asked.lock().unwrap().len() < 2 && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(*worker.asked.lock().unwrap(), [1, 2], "read, and their slots are free again");
    assert_eq!(worker.ways().unwrap().lock().unwrap().take().measured, 0);
}

#[test]
fn a_picture_that_is_left_out_has_no_time_and_stands_between_its_neighbours() {
    let worker = Worker::writing();
    let thread = PresentThread::spawn_with(Arc::clone(&worker) as Arc<dyn PresentWorker>, Duration::from_secs(5)).unwrap();
    // The real picture of the first pair and the generated one of the second are left out.
    for (id, shows, left_out) in [(1, Shows::Generated, false), (2, Shows::Real, true), (3, Shows::Generated, true), (4, Shows::Real, false)] {
        worker.leaves_out.store(left_out, Ordering::SeqCst);
        thread.present(PresentPlan { shows, present_id: id, ..plan(id as u32) });
        thread.sync().unwrap();
    }
    worker.card(Some(4));
    let until = Instant::now() + Duration::from_secs(5);
    while worker.asked.lock().unwrap().len() < 2 && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(*worker.asked.lock().unwrap(), [1, 4], "nothing went to the card for the two between");
    let mut ways = worker.ways().unwrap().lock().unwrap();
    ways.confirmed(1, Instant::now());
    ways.confirmed(4, Instant::now());
    let told = ways.take();
    assert_eq!((told.measured, told.missed), (0, 0), "1 and 4 are of two frames");
}

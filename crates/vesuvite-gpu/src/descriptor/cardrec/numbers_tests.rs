use std::sync::atomic::AtomicBool;

use super::super::slots::slots_tests::{Defer, Rig, all_of, image};
use super::super::slots::{Class, Freed, Hands};
use super::*;
use crate::descriptor::test_gate::TestGate;
use crate::frame::Reached;
use crate::reclaim::ReclaimEpoch;

const SINGLE: Class = Class::Single;

fn rig() -> Rig {
    Rig::new(256, 8)
}

fn slot(rig: &Rig) -> u32 {
    image(&rig.slots)
}

fn word(rig: &Rig, number: Number) -> u32 {
    rig.numbers.words[number.0 as usize].load(Acquire)
}

fn freed(slot: u32) -> Freed {
    Freed::Slot { slot, class: SINGLE }
}

fn shown(rig: &mut Rig) -> (Number, u32) {
    let (number, slot) = (rig.numbers.make(), slot(rig));
    rig.numbers.show(number, slot, &rig.slots);
    (number, slot)
}

fn left(rig: &mut Rig, frame: u64) -> Vec<Number> {
    let reached = rig.reached();
    rig.queue.left(&mut rig.numbers, frame, &reached)
}

#[test]
fn a_number_and_the_slot_in_it_come_back_only_after_their_ticket() {
    let mut rig = rig();
    let (number, slot) = shown(&mut rig);
    let list = rig.lists.begin();
    rig.numbers.end(number, &rig.slots);
    assert_eq!(rig.free(), []);
    assert_eq!((word(&rig, number), rig.numbers.state(number)), (slot, State::Dropped), "its list still fills from it");
    assert_ne!(rig.numbers.make(), number);
    rig.end_list(list);
    assert_eq!(rig.free(), [freed(slot)]);
    assert_eq!((word(&rig, number), rig.numbers.state(number)), (NULL_SLOT, State::Free));
    assert_eq!(rig.numbers.make(), number, "handed out again");
    assert_eq!((word(&rig, number), rig.numbers.state(number)), (NULL_SLOT, State::Waiting));
}

#[test]
fn a_number_that_moves_leaves_its_old_slot_to_the_lists_that_have_it() {
    let mut rig = rig();
    let (number, first) = shown(&mut rig);
    let list = rig.lists.begin();
    let second = slot(&rig);
    rig.numbers.show(number, second, &rig.slots);
    assert_eq!((word(&rig, number), rig.free()), (second, vec![]));
    assert!(rig.queue.take_up(&rig.slots, second));
    rig.numbers.show(number, second, &rig.slots);
    rig.end_list(list);
    assert_eq!(rig.free(), [freed(first)]);
    assert_eq!(rig.free(), [], "the same slot again is one use");
    rig.numbers.end(number, &rig.slots);
    assert_eq!(rig.free(), [freed(second)]);
}

#[test]
fn an_answer_that_keeps_leaves_the_slot_and_says_whether_to_ask() {
    let mut rig = rig();
    let number = rig.numbers.make();
    rig.numbers.not_made(number);
    assert_eq!((word(&rig, number), rig.numbers.state(number)), (NOT_MADE, State::Waiting));
    rig.numbers.keep(number);
    assert_eq!(word(&rig, number), NULL_SLOT);
    let (number, slot) = shown(&mut rig);
    rig.numbers.not_made(number);
    assert_eq!((word(&rig, number), rig.numbers.state(number)), (slot | NOT_MADE, State::Shown));
    let next = image(&rig.slots);
    rig.numbers.show(number, next, &rig.slots);
    assert_eq!(word(&rig, number), next, "made: nothing to ask");
    assert_eq!(rig.free(), [freed(slot)]);
}

#[test]
fn what_is_gone_stays_for_two_frames_and_a_ticket_and_ends_if_it_is_still_gone() {
    let mut rig = rig();
    let (number, slot) = shown(&mut rig);
    let list = rig.lists.begin();
    rig.numbers.gone(number, 10, &rig.slots);
    rig.free();
    assert_eq!(left(&mut rig, 12), [], "a list is open");
    rig.end_list(list);
    rig.numbers.gone(number, 11, &rig.slots);
    assert_eq!(left(&mut rig, 11), [], "one frame");
    assert_eq!(word(&rig, number), slot);
    assert_eq!(left(&mut rig, 12), [number], "the second answer did not start the wait again");
    assert_eq!(word(&rig, number), slot, "asked first");
    let list = rig.lists.begin();
    rig.numbers.gone(number, 12, &rig.slots);
    assert_eq!((word(&rig, number), rig.numbers.state(number)), (NULL_SLOT, State::Waiting));
    assert_eq!(rig.free(), [], "this list was filled before");
    rig.end_list(list);
    assert_eq!(rig.free(), [freed(slot)]);
}

#[test]
fn what_shows_something_again_is_not_ended_by_the_old_wait() {
    for again in [State::Shown, State::Leaving { turn: 2 }, State::Dropped] {
        let mut rig = rig();
        let (number, old) = shown(&mut rig);
        rig.numbers.gone(number, 10, &rig.slots);
        rig.free();
        let new = slot(&rig);
        rig.numbers.show(number, new, &rig.slots);
        match again {
            State::Leaving { .. } => rig.numbers.gone(number, 11, &rig.slots),
            State::Dropped => rig.numbers.end(number, &rig.slots),
            _ => {}
        }
        assert_eq!(left(&mut rig, 12), [], "{again:?}");
        assert_eq!((word(&rig, number), rig.numbers.state(number)), (new, again));
        assert!(rig.free().contains(&freed(old)));
        let later = if matches!(again, State::Leaving { .. }) { vec![number] } else { vec![] };
        assert_eq!(left(&mut rig, 13), later, "its own wait");
    }
}

#[test]
fn a_dropped_number_takes_no_answer() {
    let mut rig = rig();
    let (number, old) = shown(&mut rig);
    let list = rig.lists.begin();
    rig.numbers.end(number, &rig.slots);
    let new = slot(&rig);
    rig.numbers.show(number, new, &rig.slots);
    rig.numbers.not_made(number);
    rig.numbers.gone(number, 1, &rig.slots);
    rig.numbers.end(number, &rig.slots);
    assert_eq!((word(&rig, number), rig.numbers.state(number)), (old, State::Dropped));
    rig.end_list(list);
    assert_eq!(rig.free(), [freed(old), freed(new)], "each once, the refused one too");
    assert!(rig.numbers.make() == number && rig.numbers.make() != number, "free once");
    let refused = vesuvite_core::faults::snapshot().iter().any(|e| (e.subsystem, e.name) == ("gpu.cardrec", "number_not_live") && e.count > 0);
    assert!(refused);
}

#[test]
fn a_full_table_hands_out_the_null_number_which_shows_nothing() {
    let mut rig = rig();
    let made: Vec<Number> = (0..7).map(|_| rig.numbers.make()).collect();
    assert!(!made.contains(&NULL_NUMBER));
    let before = full().get();
    assert_eq!(rig.numbers.make(), NULL_NUMBER);
    assert!(full().get() > before);
    let slot = slot(&rig);
    rig.numbers.show(NULL_NUMBER, slot, &rig.slots);
    rig.numbers.not_made(NULL_NUMBER);
    rig.numbers.gone(NULL_NUMBER, 1, &rig.slots);
    rig.numbers.end(NULL_NUMBER, &rig.slots);
    assert_eq!((word(&rig, NULL_NUMBER), rig.free()), (NULL_SLOT, vec![freed(slot)]));
    assert_eq!(rig.numbers.make(), NULL_NUMBER, "never freed into the table");
}

/// The only test over the process's own words.
#[test]
fn the_hook_reads_the_slot_of_the_moment() {
    let rig = rig();
    let mut numbers = Numbers::new();
    let (number, slot, words) = (numbers.make(), slot(&rig), numbers.words());
    numbers.show(number, slot, &rig.slots);
    assert_eq!(moment(words, number.0), slot);
    numbers.not_made(number);
    assert_eq!(moment(words, number.0), slot | NOT_MADE);
    numbers.end(number, &rig.slots);
    assert_eq!((moment(words, NULL_NUMBER.0), moment(words, NUMBERS as u32), moment(words, u32::MAX)), (NULL_SLOT, NULL_SLOT, NULL_SLOT));
}

/// A place of the view heap and a fill that copies its record, on a thread that stops where a test says.
struct Stage {
    place: AtomicU32,
    /// Where the fill stops: 0 its list has begun, 1 it has the number, 2 it has the slot.
    stop: usize,
    gate: TestGate,
}

impl Stage {
    fn new(number: Number, stop: usize) -> Self {
        Self { place: AtomicU32::new(number.0), stop, gate: TestGate::new() }
    }

    /// The list and the slot the fill found, its list still open.
    fn fill(&self, words: &[AtomicU32], lists: &ReclaimEpoch<()>) -> (u64, u32) {
        let stops = |at| {
            if at == self.stop {
                self.gate.pause();
            }
        };
        let list = lists.begin();
        stops(0);
        let number = self.place.load(Acquire);
        stops(1);
        let slot = words[number as usize].load(Acquire) & SLOT_MASK;
        stops(2);
        (list, slot)
    }
}

#[test]
fn a_fill_stopped_anywhere_keeps_the_slot_it_finds_until_its_list_ends() {
    for change in ["moved", "gone", "ended"] {
        for stop in 0..3 {
            let mut rig = rig();
            let words = rig.numbers.words;
            let (number, old) = shown(&mut rig);
            let new = if change == "moved" { slot(&rig) } else { NULL_SLOT };
            let stage = Stage::new(number, stop);
            // Open before the fill's, so the change is behind a ticket of both.
            let earlier = rig.lists.begin();
            let lists = std::mem::take(&mut rig.lists);
            let ((list, found), while_stopped) = std::thread::scope(|scope| {
                let fill = scope.spawn(|| stage.fill(words, &lists));
                stage.gate.wait_paused();
                match change {
                    "moved" => rig.numbers.show(number, new, &rig.slots),
                    "gone" => rig.numbers.gone(number, 0, &rig.slots),
                    _ => {
                        stage.place.store(NULL_NUMBER.0, Release);
                        rig.numbers.end(number, &rig.slots);
                    }
                }
                let mut point_1 = |frame| {
                    let (reached, mut freed) = (Reached::of(&lists, [0; 3]), Vec::new());
                    for number in rig.queue.left(&mut rig.numbers, frame, &reached) {
                        rig.numbers.gone(number, frame, &rig.slots);
                    }
                    rig.queue.gather(&rig.slots);
                    rig.queue.stamp(|| lists.ticket([0; 3]));
                    rig.queue.free(&rig.slots, &mut rig.numbers, &reached, |it| freed.extend(all_of(it)));
                    freed
                };
                let mut while_stopped = point_1(0);
                let _ = lists.end(earlier);
                (2..6).for_each(|frame| while_stopped.extend(point_1(frame)));
                stage.gate.resume();
                (fill.join().unwrap(), while_stopped)
            });
            rig.lists = lists;
            assert_eq!(while_stopped, [], "{change}, stop {stop}: its list was open");
            let expected = match (change, stop) {
                ("moved", 0 | 1) => new,
                ("ended", 0) => NULL_SLOT,
                _ => old,
            };
            assert_eq!(found, expected, "{change}, stop {stop}");
            rig.end_list(list);
            let mut freed = Vec::new();
            for frame in 6..9 {
                for number in left(&mut rig, frame) {
                    rig.numbers.gone(number, frame, &rig.slots);
                }
                freed.extend(rig.free());
            }
            assert_eq!(freed, [self::freed(old)], "{change}, stop {stop}");
        }
    }
}

/// The word of a dropped number still names its slot, but a list that begins behind the ticket has no place to find that number at, so nothing waits for it.
#[test]
fn a_list_begun_after_a_number_was_dropped_finds_its_place_empty_and_keeps_nothing() {
    let mut rig = rig();
    let words = rig.numbers.words;
    let (number, slot) = shown(&mut rig);
    let stage = Stage::new(number, 0);
    let earlier = rig.lists.begin();
    stage.place.store(NULL_NUMBER.0, Release);
    rig.numbers.end(number, &rig.slots);
    assert_eq!(rig.free(), [], "the ticket is taken");
    let lists = std::mem::take(&mut rig.lists);
    let (word_then, found) = std::thread::scope(|scope| {
        let fill = scope.spawn(|| stage.fill(words, &lists));
        stage.gate.wait_paused();
        let word = word(&rig, number);
        let _ = lists.end(earlier);
        let reached = Reached::of(&lists, [0; 3]);
        let mut freed = Vec::new();
        rig.queue.free(&rig.slots, &mut rig.numbers, &reached, |it| freed.extend(all_of(it)));
        stage.gate.resume();
        assert_eq!(freed, [self::freed(slot)], "freed under the later list");
        (word, fill.join().unwrap().1)
    });
    assert_eq!((word_then, found), (slot, NULL_SLOT), "only a reader that skips the place meets the slot");
}

/// Fills find numbers at places and read their words inside a list, while the numbers move, leave, end and are given out again.
#[test]
fn a_fill_never_finds_a_slot_that_is_freed_before_its_list_ends() {
    const PLACES: usize = 5;
    /// Slots found by fills, slots freed and numbers made before the test may end: whatever the PC is busy with, it has looked at this much.
    const ENOUGH: [u32; 3] = [5_000, 2_000, 500];
    /// The bound is steps, not time: the PC stops test jobs for minutes.
    const STEPS: usize = 20_000_000;
    let Rig { slots, mut queue, mut numbers, lists, .. } = Rig::new(1024, 64);
    let words = numbers.words;
    let lives: Vec<AtomicU32> = (0..1024).map(|_| AtomicU32::new(0)).collect();
    let places: Vec<AtomicU32> = (0..PLACES).map(|_| AtomicU32::new(NULL_NUMBER.0)).collect();
    let (over, found) = (AtomicBool::new(false), AtomicU32::new(0));
    let done = std::thread::scope(|scope| {
        for thread in 0..4 {
            let (lists, lives, places, over, found) = (&lists, &lives, &places, &over, &found);
            scope.spawn(move || {
                let mut round = thread;
                while !over.load(Acquire) {
                    round += 1;
                    let list = lists.begin();
                    let word = &words[places[round % PLACES].load(Acquire) as usize];
                    let seen = [(); 3].map(|()| {
                        (0..round % 64).for_each(|_| std::hint::spin_loop());
                        let slot = word.load(Acquire) & SLOT_MASK;
                        (slot, lives[slot as usize].load(Acquire))
                    });
                    if round.is_multiple_of(8) {
                        std::thread::yield_now();
                    }
                    for (slot, life) in seen {
                        assert_eq!(lives[slot as usize].load(Acquire), life, "slot {slot} freed under a list that names it");
                        found.fetch_add(u32::from(slot != NULL_SLOT), Relaxed);
                    }
                    let _ = lists.end(list);
                }
            });
        }
        let _over = Defer(|| over.store(true, Release));
        let mut hands = Hands::new(&slots);
        let (mut step, mut made, mut ended) = (0usize, 0, 0);
        loop {
            let done = [found.load(Relaxed), ended, made];
            if done.iter().zip(ENOUGH).all(|(done, enough)| *done >= enough) || step == STEPS {
                break done;
            }
            step += 1;
            if step.is_multiple_of(16) {
                std::thread::yield_now();
            }
            let place = &places[step % PLACES];
            let number = Number(place.load(Relaxed));
            let frame = step as u64 / 16;
            match step % 11 {
                0 => {
                    let new = numbers.make();
                    made += u32::from(new != NULL_NUMBER);
                    place.store(new.0, Release);
                    numbers.end(number, &slots);
                }
                1 | 2 => numbers.gone(number, frame, &slots),
                _ => numbers.show(number, hands.take(SINGLE), &slots),
            }
            let reached = Reached::of(&lists, [0; 3]);
            for number in queue.left(&mut numbers, frame, &reached) {
                numbers.gone(number, frame, &slots);
            }
            queue.gather(&slots);
            queue.stamp(|| lists.ticket([0; 3]));
            queue.free(&slots, &mut numbers, &reached, |all| {
                for it in all_of(all) {
                    let Freed::Slot { slot, .. } = it else { unreachable!() };
                    lives[slot as usize].fetch_add(1, Release);
                    ended += 1;
                }
            });
        }
    });
    assert!(done.iter().zip(ENOUGH).all(|(done, enough)| *done >= enough), "only {done:?} of {ENOUGH:?} looked at");
}

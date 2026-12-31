//! A final set of 128 slots that runs full.

use super::tables::memory;
use super::*;
use crate::descriptor::cardrec::slots::{Class, Hands, full};
use crate::descriptor::cardrec::test_rig::STAYS;

const VIEWS: u32 = 150;

fn null(rig: &Rig, places: impl IntoIterator<Item = u32>) {
    places.into_iter().for_each(|place| rig.write(place, &View::Shader(0, None)));
}

/// The `n`-th view of 16 raw words (39, 1), one slot, or texels (10, 0), two.
fn buffer(n: u32, format: u32, flags: u32) -> View {
    let (mut resource, mut desc) = ([0; 14], [0; 16]);
    (resource[0], resource[4]) = (1, 0x2_0000);
    desc[..10].copy_from_slice(&[format, 1, 0x1688, 0, 0, 0, 16, 0, flags, 0]);
    desc[10] = STAYS as u32 + 256 * n;
    View::Placed(false, resource, desc)
}

/// Submissions until what was let go before them is free and given out again.
fn submissions(rig: &Rig) {
    (0..4).for_each(|_| rig.submit());
}

#[test]
fn every_image_shows_its_picture_again_as_slots_come_free() {
    if !alone(module_path!(), "every_image_shows_its_picture_again_as_slots_come_free") {
        return;
    }
    const AT: u64 = 0x5_A000_0000;
    let rig = &Rig::over(memory(512), 512, 128).installed();
    for n in 0..VIEWS {
        let at = AT + (u64::from(n) << 20);
        test_show(test_texture_at(at, &flat(28, UNORDERED)), image(n + 1));
        rig.write(n, &writes(at, flat(28, UNORDERED)));
    }
    let without = || (0..VIEWS).filter(|&n| rig.words(n)[5] != 0 && rig.words(n)[3] & NUMBERED != 0 && rig.recorded(n) == NULL_SLOT).collect::<Vec<_>>();
    let out = without();
    let missing = out.len();
    assert!(missing > 20 && missing < 60, "{missing}");
    assert_eq!((full().get(), rig.all.slots_waiting()), (missing as u64, [missing, 0]));
    // The first one works off what making the images noted, under each key of theirs.
    submissions(rig);
    let asked = full().get();
    submissions(rig);
    assert_eq!((full().get(), without().len()), (asked, missing), "nothing came free, nobody is asked");

    // One of those that wait is written over, and ten that have a slot.
    null(rig, [out[0]]);
    assert_eq!(rig.all.slots_waiting(), [missing - 1, 0]);
    collected(rig);
    null(rig, 0..10);
    submissions(rig);
    assert_eq!(rig.all.slots_waiting(), [missing - 11, 0]);
    let marked: Vec<u32> = collected(rig).into_iter().map(|(place, _)| place).collect();
    assert!(out[1..].iter().filter(|&&n| rig.recorded(n) != NULL_SLOT).all(|n| marked.contains(n)), "the card gets their records");
    null(rig, 10..70);
    submissions(rig);
    assert_eq!((rig.all.slots_waiting(), without()), ([0, 0], vec![]));
    for n in (70..VIEWS).filter(|&n| n != out[0]) {
        assert_eq!(rig.seen(n), shows(n + 1), "image {n}");
    }
    assert!(full().get() <= asked + 8, "a try that finds none counts, once a submission: {} {asked}", full().get());
    null(rig, 0..VIEWS);
    rig.settle();
    rig.all_given_back();
}

#[test]
fn buffer_views_get_their_slot_again_too() {
    // Raw views have a slot each, typed ones two.
    for (format, flags) in [(39, 1), (10, 0)] {
        let rig = &Rig::over(memory(512), 512, 128);
        let view = |n: u32| buffer(n, format, flags);
        (0..VIEWS).for_each(|n| rig.write(n, &view(n)));
        let without: Vec<u32> = (0..VIEWS).filter(|&n| rig.homeless(n)).collect();
        assert_eq!(rig.all.slots_waiting(), [0, without.len()]);
        assert!(without.len() > 20 && without[0] > 40, "{without:?}");
        // The first to wait is another's place by now.
        null(rig, [without[0]]);
        null(rig, 0..without[0] - 20);
        (0..6).for_each(|_| submissions(rig));
        let stands: Vec<u32> = without[1..].iter().copied().filter(|&n| !rig.homeless(n)).collect();
        assert!(stands.len() as u32 >= (without[0] - 20).min(without.len() as u32 - 1), "{} of {}", stands.len(), without.len());
        stands.iter().for_each(|&n| {
            rig.slot(n, &view(n), STAYS + 256 * u64::from(n));
        });
        // A pair for each would not fit at once.
        null(rig, (0..without[0]).chain(stands));
        (0..6).for_each(|_| submissions(rig));
        assert_eq!(rig.all.slots_waiting(), [0, 0]);
        rig.all_given_back();
    }
}

#[test]
fn many_slots_free_at_once_go_to_those_who_wait_a_few_a_submission() {
    let rig = &Rig::over(memory(512), 512, 128);
    let raw = |n: u32| buffer(n, 39, 1);
    (0..300).for_each(|n| rig.write(n, &raw(n)));
    let [_, waiting] = rig.all.slots_waiting();
    let have = 300 - waiting as u32;
    assert!(have > 80 && waiting > 100, "{have} {waiting}");
    // Nothing comes free after these.
    null(rig, 0..have);
    (0..8).for_each(|_| rig.submit());
    let left = rig.all.slots_waiting()[1];
    assert_eq!(left as u32, waiting as u32 - have, "each slot that came free is somebody's");
    rig.all_given_back();
}

#[test]
fn a_view_of_two_slots_that_finds_none_holds_nobody_up() {
    let rig = &Rig::over(memory(512), 512, 128);
    // Behind the ones that fill the set, texels wait first and raw bytes after them.
    let mut full_at = 0;
    while rig.all.slots_waiting()[1] == 0 {
        rig.write(full_at, &buffer(full_at, 39, 1));
        full_at += 1;
    }
    let first = full_at + 1;
    (first..first + 3).for_each(|n| rig.write(n, &buffer(n, 10, 0)));
    (first + 3..first + 5).for_each(|n| rig.write(n, &buffer(n, 39, 1)));
    assert_eq!(rig.all.slots_waiting(), [0, 6]);
    // Two slots that are no pair, and nothing after them.
    null(rig, [10, 40]);
    (0..8).for_each(|_| rig.submit());
    let homeless: Vec<u32> = (0..first + 5).filter(|&n| rig.homeless(n)).collect();
    assert_eq!(homeless, [first, first + 1, first + 2, first + 4]);
    assert_eq!(rig.all.slots_waiting(), [0, 4]);
    rig.all_given_back();
}

/// Views of 16 raw words until the set is full; how many have a slot. Nobody waits.
fn fill_up(rig: &Rig) -> u32 {
    let mut have = 0;
    while {
        rig.write(have, &buffer(have, 39, 1));
        !rig.homeless(have)
    } {
        have += 1;
    }
    null(rig, [have]);
    // Taken out of the queue by the next look.
    assert_eq!(rig.all.slots_waiting(), [0, 1]);
    have
}

#[test]
fn a_slot_that_is_due_goes_to_a_view_before_it_gets_null() {
    if !alone(module_path!(), "a_slot_that_is_due_goes_to_a_view_before_it_gets_null") {
        return;
    }
    const IMAGE: u64 = 0x5_A000_0000;
    let rig = &Rig::over(memory(512), 512, 128).installed();
    test_show(test_texture_at(IMAGE, &flat(28, UNORDERED)), image(1));
    let have = fill_up(rig);
    // A list has eight of them, and they have their ticket.
    let list = rig.lists.begin();
    null(rig, 0..8);
    submissions(rig);
    let done = |rig: &Rig| *rig.card.due.lock().unwrap() = Some(crate::frame::Reached::of(&rig.lists, [u64::MAX; 3]));
    done(rig);
    let (waits, counted) = (have + 1, full().get());
    rig.write(waits, &buffer(waits, 39, 1));
    assert!(rig.homeless(waits), "the list may read them all");
    assert_eq!(full().get(), counted + 1);
    let _ = rig.lists.end(list);
    done(rig);
    // With no submission in between: a buffer, an image, and one a bind asks for.
    let at = have + 2;
    rig.write(at, &buffer(at, 39, 1));
    rig.slot(at, &buffer(at, 39, 1), STAYS + 256 * u64::from(at));
    rig.write(at + 1, &writes(IMAGE, flat(28, UNORDERED)));
    assert_ne!(rig.recorded(at + 1), NULL_SLOT);
    assert!(crate::descriptor::cardrec::at_bind::slot_at_bind(&buffer(0, 39, 1), STAYS, 64).is_some());
    assert_eq!(full().get(), counted + 1, "none of them met a full set");
    rig.submit();
    assert!(!rig.homeless(waits), "what is left goes to the one that waits");
    assert_eq!(rig.all.slots_waiting(), [0, 0]);
    // Full again: a bind that gets none is no silent null.
    let mut hands = Hands::new(rig.all.slots);
    let rest: Vec<u32> = std::iter::from_fn(|| Some(hands.take(Class::Single)).filter(|&slot| slot != NULL_SLOT)).collect();
    assert_eq!(crate::descriptor::cardrec::at_bind::slot_at_bind(&buffer(1, 39, 1), STAYS, 64), None);
    assert_eq!((full().get(), rig.all.slots_waiting()), (counted + 2, [0, 0]), "the next bind asks for itself");
    rest.iter().for_each(|&slot| rig.all.slots.let_go(slot));
    drop(hands);
    null(rig, 0..at + 5);
    rig.settle();
    rig.all_given_back();
}

#[test]
fn a_set_past_three_quarters_is_said_once_with_what_is_in_it() {
    if !alone(module_path!(), "a_set_past_three_quarters_is_said_once_with_what_is_in_it") {
        return;
    }
    const IMAGE: u64 = 0x5_A000_0000;
    let rig = &Rig::over(memory(512), 512, 128).installed();
    test_show(test_texture_at(IMAGE, &flat(28, UNORDERED)), image(1));
    (0..58).for_each(|n| rig.write(n, &buffer(n, 39, 1)));
    rig.write(58, &View::Constant(STAYS, 256));
    rig.write(59, &writes(IMAGE, flat(28, UNORDERED)));
    (60..78).for_each(|n| rig.write(n, &buffer(n, 10, 0)));
    null(rig, [0]);
    assert_eq!((rig.all.slots.fill().away, rig.all.filling()), (96, None), "a pair is two, and an idle one counts");
    rig.write(78, &buffer(78, 10, 0));
    let filling = rig.all.filling().expect("past it");
    assert_eq!((filling.fill.away, filling.of, filling.kinds), (98, 128, [[1, 0], [57, 1], [0, 0], [38, 0], [0, 0], [1, 0]]));
    assert_eq!(rig.all.filling(), None, "once");
    // The idle one and forty more are freed, and one of them is taken again.
    null(rig, 1..41);
    submissions(rig);
    let by_use = |rig: &Rig| rig.all.slots.out().fold([0; 2], |[used, idle], (_, in_use, width)| if in_use { [used + width, idle] } else { [used, idle + width] });
    assert_eq!((by_use(rig), rig.all.slots.fill().away), ([57, 0], 57), "a freed slot is neither in use nor idle");
    rig.write(1, &buffer(1, 39, 1));
    assert_eq!(by_use(rig), [58, 0]);
    rig.all_given_back();
}

#[test]
fn a_freed_slot_of_a_buffer_is_nulled_where_the_set_asks_for_it_and_not_before_its_ticket() {
    for nulls in [false, true] {
        let rig = &Rig::new();
        rig.card.nulls_freed.store(nulls, std::sync::atomic::Ordering::SeqCst);
        rig.write(1, &buffer(1, 39, 1));
        let slot = rig.words(1)[vesuvite_gpu_abi::view_record::WORD_SLOT] & vesuvite_gpu_abi::view_record::SLOT_MASK;
        assert_ne!(slot, NULL_SLOT);
        submissions(rig);
        assert!(rig.card.sees(slot).is_some());
        null(rig, [1]);
        rig.submit();
        assert!(rig.card.sees(slot).is_some(), "a list may still name it");
        submissions(rig);
        assert_eq!(rig.all.slots.fill().away, 0);
        assert_eq!(rig.card.sees(slot).is_none(), nulls);
    }
}

/// One view of a texture whose image changes, in a set that is full but for the slot the view itself showed last.
#[test]
fn a_view_whose_own_old_slot_is_the_only_one_due_gets_it_and_stays_itself() {
    if !alone(module_path!(), "a_view_whose_own_old_slot_is_the_only_one_due_gets_it_and_stays_itself") {
        return;
    }
    const IMAGE: u64 = 0x5_A000_0000;
    let rig = &Rig::over(memory(512), 512, 128).installed();
    let texture = test_texture_at(IMAGE, &flat(28, UNORDERED));
    let view = writes(IMAGE, flat(28, UNORDERED));
    test_show(texture, image(1));
    rig.write(0, &view);
    let (number, own) = (rig.number(0), rig.recorded(0));
    // Another picture: a second slot, and the first is idle with its ticket.
    test_show(texture, image(2));
    rig.all.work_off();
    let second = rig.recorded(0);
    let list = rig.lists.begin();
    submissions(rig);
    let mut hands = Hands::new(rig.all.slots);
    let rest: Vec<u32> = std::iter::from_fn(|| Some(hands.take(Class::Single)).filter(|&slot| slot != NULL_SLOT)).collect();
    assert!(own != second && !rest.contains(&own) && !rest.contains(&second), "both are out");
    let _ = rig.lists.end(list);
    *rig.card.due.lock().unwrap() = Some(crate::frame::Reached::of(&rig.lists, [u64::MAX; 3]));
    let counted = full().get();

    test_show(texture, image(3));
    rig.all.work_off();
    assert_eq!((rig.number(0).0, rig.recorded(0)), (number.0, own), "its own old slot, under its own number");
    assert_eq!((rig.seen(0), rig.card.at(second)), (shows(3), shows(2)), "the new picture, and lists of before still find the last one");
    assert_eq!(crate::descriptor::view_with_key(rig.handle(0), false), (crate::descriptor::key_for(&view), Some(view)));
    assert_eq!((full().get(), rig.all.slots_waiting()), (counted, [0, 0]));

    // And the next picture meets a set with nothing due: null, named, and it waits.
    *rig.card.due.lock().unwrap() = None;
    test_show(texture, image(4));
    rig.all.work_off();
    assert_eq!((rig.recorded(0), full().get(), rig.all.slots_waiting()), (NULL_SLOT, counted + 1, [1, 0]));
    rest.iter().for_each(|&slot| rig.all.slots.let_go(slot));
    drop(hands);
    submissions(rig);
    assert_eq!((rig.seen(0), rig.all.slots_waiting()), (shows(4), [0, 0]));
    rig.all_given_back();
}

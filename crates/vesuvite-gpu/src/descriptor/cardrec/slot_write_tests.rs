//! View calls, copies and frees against a set in small: what each record names, what its slot shows, and that every use is given back.

use std::sync::atomic::{AtomicU32, Ordering::SeqCst};

use vesuvite_gpu_abi::view_record::{ADDRESS_END, SAMPLER_WORDS, unpack_sampler};

use super::super::slots::{Hands, slots_tests::Defer};
use super::super::test_rig::{AT, COPY, Card, InSlot, PLACES, Rig, STAYS};
use super::*;
#[path = "cpu_heaps_tests.rs"]
mod cpu_heaps_tests;

use crate::descriptor::{create_sampler, key_for, test_register, test_sampler_heap_at, view_with_key};

/// A placed buffer view with these format, first element, elements, stride and flags.
fn placed(unordered: bool, at: u64, [format, first, count, stride, flags]: [u32; 5]) -> View {
    let mut resource = [0; 14];
    (resource[0], resource[4]) = (1, 0x1_0000);
    let mut desc = [0; 16];
    let words = if unordered { [format, 1, first, 0, count, stride, 0, 0, flags, 0] } else { [format, 1, 0x1688, 0, first, 0, count, stride, flags, 0] };
    desc[..10].copy_from_slice(&words);
    (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
    View::Placed(unordered, resource, desc)
}

fn raw(at: u64) -> View {
    placed(false, at, [39, 0, 16, 0, 1])
}

/// 16-bit floats.
fn typed(at: u64) -> View {
    placed(false, at, [10, 0, 16, 0, 0])
}

fn texture() -> View {
    let mut resource = [0; 14];
    (resource[0], resource[4], resource[6], resource[7], resource[8]) = (3, 64, 64, 1 << 16 | 1, 28);
    let mut desc = [0; 16];
    (desc[0], desc[1], desc[2], desc[5], desc[10], desc[11]) = (28, 4, 0x1688, 1, 0x5200_0000, 5);
    View::Placed(false, resource, desc)
}

#[test]
fn every_kind_of_buffer_view_gets_a_slot_that_shows_it() {
    let rig = Rig::new();
    let views = [
        (View::Constant(AT + 256, 256), AT + 256, Kind::Constants),
        (raw(AT), AT, Kind::Raw),
        (placed(true, AT, [39, 4, 16, 0, 1]), AT + 16, Kind::Raw),
        (placed(false, AT, [0, 3, 10, 48, 0]), AT + 144, Kind::Structured),
        (placed(true, AT, [0, 3, 10, 48, 0]), AT + 144, Kind::Structured),
        (typed(AT), AT, Kind::Typed),
        (placed(true, AT, [42, 2, 100, 0, 0]), AT + 8, Kind::Typed),
    ];
    let mut slots = Vec::new();
    for (place, (view, at, kind)) in (0..).zip(&views) {
        assert_eq!(Kind::of(view), *kind);
        rig.write(place, view);
        slots.push(rig.slot(place, view, *at));
    }
    slots.sort_unstable();
    slots.dedup();
    assert_eq!(slots.len(), views.len(), "a slot each");
    for (place, view) in (20..).zip([texture(), View::Shader(0, None), View::Constant(0, 0)]) {
        rig.write(place, &view);
        assert_eq!(rig.words(place)[WORD_SLOT], NULL_SLOT);
        assert!(!rig.homeless(place), "{view:?}");
    }
    rig.all_given_back();
}

#[test]
fn an_equal_view_keeps_its_slot_and_another_one_gets_its_own_while_lists_may_read_the_old() {
    let rig = Rig::new();
    let (first, second) = (raw(AT), typed(AT));
    rig.write(3, &first);
    let slot = rig.slot(3, &first, AT);
    rig.write(3, &first);
    assert_eq!(rig.slot(3, &first, AT), slot, "nothing changed");
    let list = rig.lists.begin();
    rig.write(3, &second);
    let other = rig.slot(3, &second, AT);
    assert_ne!(other, slot);
    rig.submit();
    rig.submit();
    assert_eq!(rig.card.at(slot), Some(InSlot::Buffer(AT, 64)), "the list may still read it");
    let _ = rig.lists.end(list);
    rig.write(3, &first);
    rig.submit();
    rig.submit();
    assert_eq!((rig.card.at(other), rig.card.at(other + 1)), (None, None), "a typed pair goes null");
    assert_eq!(rig.all.slots.fill().away, 1);
    rig.all_given_back();
}

/// Whatever thread wrote a view, and wherever its record went from there, the submission of a list that names the slot finds it on the card first. No thread hands anything over.
#[test]
fn a_submission_finds_every_slot_on_the_card_that_a_record_before_it_names() {
    let rig = Rig::new();
    let views = [raw(AT), placed(false, AT, [0, 3, 10, 48, 0]), typed(AT), View::Constant(AT, 256)];
    std::thread::scope(|scope| {
        for (n, view) in (0u32..).zip(&views) {
            let rig = &rig;
            scope.spawn(move || {
                rig.write(n, view);
                rig.copy(n, 10 + n);
            });
        }
    });
    let slots = [10, 11, 12, 13].map(|place| rig.words(place)[WORD_SLOT] & SLOT_MASK);
    assert!(slots.iter().all(|&slot| slot != NULL_SLOT));
    let sees = |rig: &Rig| slots.map(|slot| rig.card.sees(slot).is_some());
    assert_eq!(sees(&rig), [false, false, true, false], "typed views, few, go at once");
    rig.all.send_slots();
    assert_eq!(sees(&rig), [true; 4]);
    rig.all_given_back();
}

/// A descriptor still on its way must not come down on the slot's next view.
#[test]
fn a_slot_is_not_given_out_again_while_its_descriptor_waits_for_a_submission_that_got_far_enough() {
    let rig = Rig::new();
    let view = raw(AT);
    rig.write(0, &view);
    let slot = rig.slot(0, &view, AT);
    rig.write(0, &texture());
    let point_1 = |n: u64| rig.all.point_1(true, || rig.lists.ticket([n, 0, 0]), &crate::frame::Reached::of(&rig.lists, [n, 0, 0]));
    // Submissions refused between their two points: all lists are done, and yet the slot stays.
    (1..5).for_each(point_1);
    assert_eq!((rig.card.sees(slot), rig.all.slots.fill().away), (None, 1));
    rig.all.send_slots();
    assert_eq!(rig.card.sees(slot), Some(InSlot::Buffer(AT, 64)));
    (5..7).for_each(point_1);
    assert_eq!(rig.all.slots.fill().away, 0);
    rig.all_given_back();
}

#[test]
fn copies_share_the_slot_until_the_last_place_is_gone() {
    const AT: u64 = STAYS;
    let rig = Rig::new();
    let view = raw(AT);
    rig.write(0, &view);
    let slot = rig.slot(0, &view, AT);
    rig.write(1, &typed(AT));
    rig.copy(0, 1);
    rig.copy(1, 2);
    rig.copy(2, 2);
    for place in [0, 1, 2] {
        assert_eq!(rig.slot(place, &view, AT), slot);
    }
    rig.write(0, &texture());
    rig.free(1);
    rig.give_back(1);
    rig.submit();
    rig.submit();
    assert_eq!(rig.slot(2, &view, AT), slot);
    assert_eq!(rig.all.slots.fill().away, 1, "one place holds it, and the typed pair is free");
    rig.copy(30, 2);
    assert_eq!(view_with_key(rig.handle(2), false), (0, None), "a copy of an empty place");
    rig.all_given_back();
}

#[test]
fn a_freed_place_keeps_its_slot_until_it_is_given_back_or_used_again() {
    let rig = Rig::new();
    let (view, next) = (typed(AT), raw(AT));
    for place in [4, 5] {
        rig.write(place, &view);
        rig.free(place);
        rig.free(place);
    }
    rig.submit();
    rig.submit();
    assert_eq!(rig.all.slots.fill().away, 4, "two pairs, held");
    rig.copy(4, 6);
    assert_eq!(view_with_key(rig.handle(6), false), (0, None), "a freed place has nothing to copy");
    rig.write(4, &next);
    rig.give_back(4);
    let slot = rig.slot(4, &next, AT);
    rig.give_back(5);
    rig.submit();
    rig.submit();
    assert_eq!(rig.all.slots.fill().away, 1);
    assert_eq!(rig.slot(4, &next, AT), slot, "given back too late to touch it");
    rig.all_given_back();
}

#[test]
fn memory_with_no_address_on_the_card_is_said_and_answered_when_it_moves() {
    let rig = Rig::new();
    let (view, other) = (raw(AT), raw(AT + 0x10_0000));
    *rig.card.odd.lock().unwrap() = Some((AT, CardAt::NotMoved(HeapName::BufferHeap)));
    rig.write(0, &view);
    rig.write(1, &other);
    rig.copy(0, 2);
    rig.write(3, &view);
    rig.write(3, &texture());
    for place in [0, 1, 2] {
        assert!(rig.homeless(place), "a size and no slot: not a view a reader may take, and not null");
    }
    rig.submit();
    assert!(rig.homeless(0), "nothing moved");
    assert_eq!(rig.all.homeless(), [HeapName::of(AT); 3], "the texture's place is none of them");
    *rig.card.odd.lock().unwrap() = Some((AT + 0x10_0000, CardAt::NotMoved(HeapName::BufferHeap)));
    rig.all.unmoved.tell(AT, AT + 0x10_0000);
    rig.submit();
    for place in [0, 2] {
        rig.slot(place, &view, AT);
    }
    assert!(rig.homeless(1));
    assert_eq!(rig.words(3)[WORD_SLOT], NULL_SLOT, "written with something else since");
    // A copy of the layer's, which then moves on and in the end is the title's own memory.
    let mut slots = Vec::new();
    for (answer, card) in [(CardAt::Copy(COPY), COPY), (CardAt::Copy(COPY + 0x100_0000), COPY + 0x100_0000), (CardAt::Final(AT + 0x10_0000), AT + 0x10_0000)] {
        *rig.card.odd.lock().unwrap() = Some((AT + 0x10_0000, answer));
        rig.all.unmoved.tell(AT, AT + 0x20_0000);
        rig.submit();
        slots.push(rig.slot(1, &other, card));
    }
    slots.dedup();
    assert_eq!(slots.len(), 3, "a slot open lists may read is not written again");
    assert_eq!(rig.all.homeless(), []);
    rig.all_given_back();
}

#[test]
fn memory_that_moves_while_its_view_is_written_is_not_missed() {
    let rig = Rig::new();
    let view = raw(AT);
    *rig.card.odd.lock().unwrap() = Some((AT, CardAt::NotMoved(HeapName::Coherent)));
    // Moved after the first question, before the place was noted: its mover found nothing.
    *rig.card.after_one.lock().unwrap() = Some(CardAt::Final(AT));
    rig.write(0, &view);
    rig.slot(0, &view, AT);
    rig.all_given_back();
}

#[test]
fn a_copy_made_between_the_look_for_moved_places_and_their_rewrite_is_not_missed() {
    for (before, after, card) in [
        (CardAt::NotMoved(HeapName::BufferHeap), CardAt::Final(AT), AT),
        (CardAt::Copy(COPY), CardAt::Copy(COPY + 0x100_0000), COPY + 0x100_0000),
    ] {
        let rig = Rig::new();
        let view = raw(AT);
        *rig.card.odd.lock().unwrap() = Some((AT, before));
        rig.write(0, &view);
        *rig.card.odd.lock().unwrap() = Some((AT, after));
        rig.all.unmoved.tell(AT, AT + 64);
        assert_eq!(rig.all.unmoved.take(), [0], "the submit thread has the source, and the target is not written yet");
        rig.copy(0, 1);
        rig.submit();
        rig.slot(1, &view, card);
        rig.all_given_back();
    }
}

#[test]
fn memory_no_record_can_name_is_not_null_either() {
    let rig = Rig::new();
    let view = View::Constant(0x7f12_3456_7000, 256);
    *rig.card.odd.lock().unwrap() = Some((ADDRESS_END, CardAt::NotMoved(HeapName::Coherent)));
    rig.write(0, &view);
    assert!(rig.homeless(0));
    *rig.card.odd.lock().unwrap() = Some((0x7f12_3456_0000, CardAt::Copy(COPY)));
    rig.all.unmoved.tell(0x7f12_3456_0000, 0x7f12_3457_0000);
    rig.submit();
    rig.slot(0, &view, COPY + 0x7000);
    *rig.card.odd.lock().unwrap() = Some((0x7f12_3456_0000, CardAt::Copy(ADDRESS_END)));
    rig.write(1, &view);
    assert!(rig.homeless(1), "a copy past the addresses of records");
    rig.all_given_back();
}

#[test]
fn a_view_the_set_refuses_or_has_no_room_for_has_no_slot_and_says_so() {
    let rig = Rig::new();
    let before = REFUSED.get();
    rig.card.refuses.store(true, SeqCst);
    for (place, view) in [(0, raw(AT)), (1, typed(AT))] {
        rig.write(place, &view);
        assert!(rig.homeless(place));
    }
    assert!(REFUSED.get() >= before + 2);
    rig.card.refuses.store(false, SeqCst);
    let mut hands = Hands::new(rig.all.slots);
    let taken: Vec<u32> = std::iter::from_fn(|| Some(hands.take(Class::Single)).filter(|&slot| slot != NULL_SLOT)).collect();
    rig.write(2, &raw(AT));
    assert!(rig.homeless(2));
    taken.iter().for_each(|&slot| rig.all.slots.let_go(slot));
    drop(hands);
    rig.all_given_back();
}

#[test]
fn a_record_nobody_counted_is_written_anew_and_a_dead_view_stays_dead() {
    let rig = Rig::new();
    let view = raw(AT);
    rig.write(0, &view);
    let slot = rig.slot(0, &view, AT);
    // The title's own copy, 32 bytes past every device call.
    store_view(rig.handle(9), rig.words(0));
    rig.copy(9, 10);
    assert_ne!(rig.slot(10, &view, AT), slot, "a use of its own");
    let outside = Box::leak(Box::new([[0u128; 2]; 2]));
    let outside = (outside.as_ptr() as u64).next_multiple_of(32);
    store_view(outside, rig.words(0));
    rig.all.copy(outside, rig.handle(11));
    rig.slot(11, &view, AT);
    rig.all.copy(rig.handle(0), outside);
    let copy: Words = read_words(outside);
    assert_eq!((copy[WORD_SLOT], copy[WORD_SIZE]), (NULL_SLOT, 64), "a place nobody counts names no slot");

    let resource = crate::resource::test_buffer_at(0x5_6100_0000, 256) as usize;
    let mut words = [0; 10];
    (words[0], words[1], words[2], words[6], words[8]) = (39, 1, 0x1688, 16, 1);
    let ended = View::Shader(resource, Some(words));
    rig.write(12, &ended);
    store_view(rig.handle(13), rig.words(12));
    crate::descriptor::forget(resource);
    rig.copy(13, 14);
    let (key, seen) = view_with_key(rig.handle(14), false);
    assert_eq!((key, seen), (key_in(&rig.words(12)).unwrap(), None));
    rig.all_given_back();
}

#[test]
pub(super) fn a_sampler_goes_to_its_place_in_the_set_wherever_it_comes_from() {
    let card: &'static Card = Rig::new().card;
    let memory: &'static [u128] = Box::leak(vec![0u128; 2100].into_boxed_slice());
    let heap: &'static crate::descriptor::Heap = Box::leak(test_sampler_heap_at(memory.as_ptr() as u64, 2090));
    test_register(heap);
    let write = |place: u32, tag: u32| {
        let view = View::Sampler([tag; 13]);
        sampler(Some(card), heap.handle(place).unwrap(), &view, key_for(&view));
        view
    };
    let said = |place: u32| unpack_sampler(read_words::<SAMPLER_WORDS>(heap.handle(place).unwrap())).unwrap();
    for (place, tag) in [(1, 0x5A3E_0001), (2047, 0x5A3E_0002)] {
        let view = write(place, tag);
        assert_eq!(said(place), (place, key_for(&view)));
        assert_eq!(card.at(place), Some(InSlot::Sampler(view)));
    }
    let (rewritten, past) = (SAMPLER_REWRITTEN.get(), SAMPLER_PAST_END.get());
    card.clear(&[1]);
    write(1, 0x5A3E_0001);
    assert_eq!(card.at(1), None, "the same sampler is not written under open lists");
    let other = write(1, 0x5A3E_0003);
    assert_eq!(card.at(1), Some(InSlot::Sampler(other)));
    assert!(SAMPLER_REWRITTEN.get() > rewritten);
    let view = write(2048, 0x5A3E_0004);
    assert_eq!(said(2048), (NULL_SLOT, key_for(&view)));
    assert_eq!(card.at(NULL_SLOT), None);
    assert!(SAMPLER_PAST_END.get() > past);

    // Through the device's calls, which find no set here: the record names its own place.
    create_sampler(std::ptr::null(), &[0x5A3E_0005; 13], heap.handle(5).unwrap());
    crate::descriptor::copy_simple(std::ptr::null(), 1, heap.handle(6).unwrap(), heap.handle(5).unwrap(), 1);
    assert_eq!((said(5).0, said(6).0), (5, 6));
    assert_eq!(said(5).1, said(6).1);
}

#[test]
fn a_place_used_again_and_held_for_picks_keeps_its_view_when_its_first_use_is_given_back() {
    let rig = Rig::new();
    let moves = |gone: bool| {
        *rig.card.odd.lock().unwrap() = gone.then_some((AT, CardAt::NotMoved(HeapName::Graphics)));
        rig.all.unmoved.tell(AT, AT + 0x1000);
        rig.submit();
    };
    for view in [raw(AT), View::Constant(AT, 256)] {
        rig.write(3, &raw(AT + 0x2000));
        rig.free(3);
        rig.write(3, &view);
        let slot = rig.slot(3, &view, AT);
        moves(true);
        assert_eq!(rig.words(3)[WORD_SIZE], 0, "{view:?}: tables filled from now on get null, the lists of then pick the old record");
        rig.give_back(3);
        assert!(rig.card.at(slot).is_some(), "{view:?}: it is what those lists see");
        moves(false);
        rig.submit();
        rig.slot(3, &view, AT);
        // The title's own end of it goes as ever.
        rig.free(3);
        rig.give_back(3);
        assert_eq!((key_in(&rig.words(3)), rig.words(3)[WORD_SLOT]), (None, NULL_SLOT), "{view:?}");
    }
    rig.all_given_back();
}

#[test]
fn writers_copies_frees_and_submissions_at_once_lose_no_slot() {
    // Alone: its writes would move the stripes other tests look at.
    let name = format!("{}::writers_copies_frees_and_submissions_at_once_lose_no_slot", module_path!().split_once("::").unwrap().1);
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_CARDREC_THREADS", &name, |_| ()) {
        return;
    }
    // More than the writers can let go between two submissions, however late those come.
    let rig = Rig::with(1 << 16);
    *rig.card.odd.lock().unwrap() = Some((AT + 0x8000, CardAt::NotMoved(HeapName::Pieces)));
    let views: Vec<View> = (0..12)
        .map(|n| match n % 3 {
            0 => raw(AT + 0x1000 * n),
            1 => typed(AT + 0x1000 * n),
            _ => View::Constant(AT + 0x1000 * n, 256),
        })
        .chain([texture()])
        .collect();
    let keys: Vec<u64> = views.iter().map(key_for).collect();
    let writers = AtomicU32::new(6);
    std::thread::scope(|scope| {
        for seed in 0..6u64 {
            let (rig, views, writers) = (&rig, &views, &writers);
            scope.spawn(move || {
                let _done = Defer(|| {
                    writers.fetch_sub(1, SeqCst);
                });
                let mut state = 0x9E37_79B9_7F4A_7C15 ^ (seed + 1);
                let mut below = |n: u64| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state % n
                };
                for _ in 0..4000 {
                    let (place, other) = (below(PLACES.into()) as u32, below(PLACES.into()) as u32);
                    match below(8) {
                        0..=3 => rig.write(place, &views[below(views.len() as u64) as usize]),
                        4 | 5 => rig.copy(place, other),
                        6 => rig.free(place),
                        _ => rig.give_back(place),
                    }
                }
            });
        }
        let (rig, writers, keys) = (&rig, &writers, &keys);
        scope.spawn(move || {
            while writers.load(SeqCst) != 0 {
                for place in 0..PLACES {
                    let (key, view) = view_with_key(rig.handle(place), false);
                    assert!(key == 0 || (keys.contains(&key) && view.is_some()), "a mix of two records");
                }
            }
        });
        let mut round = 0;
        while writers.load(SeqCst) != 0 {
            round += 1;
            let answer = if round % 2 == 0 { CardAt::Final(0) } else { CardAt::NotMoved(HeapName::Pieces) };
            *rig.card.odd.lock().unwrap() = (round % 2 != 0).then_some((AT + 0x8000, answer));
            rig.all.unmoved.tell(AT, AT + 0x10_0000);
            rig.submit();
        }
    });
    *rig.card.odd.lock().unwrap() = None;
    rig.all.unmoved.tell(0, u64::MAX);
    rig.submit();
    for place in 0..PLACES {
        let (_, Some(view)) = view_with_key(rig.handle(place), false) else { continue };
        if let Shows::Memory(shown) = shows(&view) {
            rig.slot(place, &view, shown.at);
        }
    }
    rig.all_given_back();
    assert_eq!(super::super::slots::full().get(), 0, "slot 0 above would mean a full set, not a lost view");
}

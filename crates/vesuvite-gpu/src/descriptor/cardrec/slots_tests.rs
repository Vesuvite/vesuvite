use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU32};

use vesuvite_gpu_abi::view_record::LOOP_REPORT_SLOT;

use super::*;
use crate::reclaim::ReclaimEpoch;

/// A set, its free queue and a clock of its own: lists begin and end, the card finishes batches.
pub(in super::super) struct Rig {
    pub(in super::super) slots: Slots,
    pub(in super::super) queue: FreeQueue,
    pub(in super::super) numbers: Numbers,
    pub(in super::super) lists: ReclaimEpoch<()>,
    pub(in super::super) submitted: u64,
    pub(in super::super) completed: u64,
}

impl Rig {
    pub(in super::super) fn new(slots: u32, numbers: usize) -> Self {
        let words = Vec::leak((0..numbers).map(|_| AtomicU32::new(0)).collect());
        Self {
            slots: Slots::new(slots),
            queue: FreeQueue::default(),
            numbers: Numbers::over(words),
            lists: ReclaimEpoch::new(),
            submitted: 0,
            completed: 0,
        }
    }

    pub(in super::super) fn reached(&self) -> Reached {
        Reached::of(&self.lists, [self.completed, 0, 0])
    }

    /// Point 1 without the leaving: what it freed.
    pub(in super::super) fn free(&mut self) -> Vec<Freed> {
        let (reached, mut freed) = (self.reached(), Vec::new());
        let ticket = || self.lists.ticket([self.submitted, 0, 0]);
        self.queue.gather(&self.slots);
        self.queue.stamp(ticket);
        self.queue.free(&self.slots, &mut self.numbers, &reached, |it| freed.extend(all_of(it)));
        freed
    }

    pub(in super::super) fn end_list(&self, list: u64) {
        let _ = self.lists.end(list);
    }
}

/// What `ending` ends, buffers' slots as the others.
pub(in super::super) fn all_of(ending: Ending<'_>) -> Vec<Freed> {
    match ending {
        Ending::Buffers(slots) => slots.iter().map(|&slot| single(slot)).collect(),
        Ending::Others(freed) => freed.to_vec(),
    }
}

/// A slot that shows an image.
pub(in super::super) fn image(slots: &Slots) -> u32 {
    let slot = Hands::new(slots).take(Class::Single);
    slots.shows_image(slot);
    slot
}

/// Runs at the end of its scope, a panic's too: the other threads do not wait for one that failed.
pub(in super::super) struct Defer<F: Fn()>(pub(in super::super) F);

impl<F: Fn()> Drop for Defer<F> {
    fn drop(&mut self) {
        self.0();
    }
}

fn single(slot: u32) -> Freed {
    Freed::Slot { slot, class: Class::Single }
}

/// All that `hands` can get of `class`, until the set is full.
fn all_left(hands: &mut Hands, class: Class) -> Vec<u32> {
    std::iter::from_fn(|| Some(hands.take(class)).filter(|&slot| slot != NULL_SLOT)).collect()
}

#[test]
fn a_slot_comes_back_only_after_its_ticket() {
    let mut rig = Rig::new(64, 1);
    let taken = all_left(&mut Hands::new(&rig.slots), Class::Single);
    let list = rig.lists.begin();
    rig.submitted = 3;
    rig.slots.let_go(taken[5]);
    assert_eq!(rig.free(), [], "a list may name it");
    rig.end_list(list);
    rig.completed = 2;
    assert_eq!(rig.free(), [], "the card may still read it");
    assert_eq!(Hands::new(&rig.slots).take(Class::Single), NULL_SLOT);
    rig.completed = 3;
    let reached = rig.reached();
    let mut cleared = 0;
    rig.queue.free(&rig.slots, &mut rig.numbers, &reached, |it| {
        assert_eq!(all_of(it), [single(taken[5])]);
        assert_eq!(Hands::new(&rig.slots).take(Class::Single), NULL_SLOT, "nobody gets it before it is null");
        cleared += 1;
    });
    assert_eq!(cleared, 1);
    assert_eq!(all_left(&mut Hands::new(&rig.slots), Class::Single), [taken[5]]);
}

#[test]
fn a_slot_waits_for_the_lists_begun_before_it_was_let_go_and_no_others() {
    let mut rig = Rig::new(64, 1);
    let mut hands = Hands::new(&rig.slots);
    let (a, b) = (hands.take(Class::Single), hands.take(Class::Single));
    drop(hands);
    let first = rig.lists.begin();
    rig.slots.let_go(a);
    assert_eq!(rig.free(), []);
    let second = rig.lists.begin();
    rig.slots.let_go(b);
    rig.end_list(first);
    assert_eq!(rig.free(), [single(a)]);
    rig.end_list(second);
    assert_eq!(rig.free(), [single(b)]);
}

#[test]
fn a_slot_is_in_use_until_its_last_use_is_let_go() {
    let mut rig = Rig::new(64, 1);
    let slot = Hands::new(&rig.slots).take(Class::Single);
    assert!(rig.slots.share(slot) && rig.slots.share(slot));
    for _ in 0..2 {
        rig.slots.let_go(slot);
        assert_eq!(rig.free(), []);
    }
    rig.slots.let_go(slot);
    assert_eq!(rig.free(), [single(slot)], "no list is open");
}

#[test]
fn an_idle_slot_an_equal_view_took_up_is_not_freed_by_its_old_note() {
    let mut rig = Rig::new(64, 1);
    let slot = image(&rig.slots);
    let first = rig.lists.begin();
    rig.slots.let_go(slot);
    assert_eq!(rig.free(), []);
    assert!(rig.queue.take_up(&rig.slots, slot));
    rig.end_list(first);
    assert_eq!(rig.free(), [], "in use again");

    let second = rig.lists.begin();
    rig.slots.let_go(slot);
    assert_eq!(rig.free(), []);
    assert!(rig.queue.take_up(&rig.slots, slot));
    let third = rig.lists.begin();
    rig.slots.let_go(slot);
    rig.end_list(second);
    assert_eq!(rig.free(), [], "idle again, but the third list names it and only the old ticket is reached");
    rig.end_list(third);
    assert_eq!(rig.free(), [single(slot)], "once");
    assert_eq!(rig.free(), []);
    assert!(!rig.queue.take_up(&rig.slots, slot), "free: an equal view makes another");
}

#[test]
fn an_idle_slot_of_a_buffer_is_nobodys_to_take_up_and_its_next_view_may_be_an_image() {
    let mut rig = Rig::new(64, 1);
    let slot = Hands::new(&rig.slots).take(Class::Single);
    let list = rig.lists.begin();
    rig.slots.let_go(slot);
    assert_eq!(rig.free(), []);
    assert!(!rig.queue.take_up(&rig.slots, slot) && !rig.slots.share(slot));
    rig.end_list(list);
    assert_eq!(rig.free(), [single(slot)]);
    let mut hands = Hands::new(&rig.slots);
    let next = std::iter::repeat_with(|| hands.take(Class::Single)).find(|&next| next == slot).expect("it comes round");
    rig.slots.shows_image(next);
    rig.slots.let_go(next);
    assert!(rig.queue.take_up(&rig.slots, next), "an image is found again");
    rig.slots.let_go(next);
    drop(hands);
    assert_eq!(rig.free(), [single(next)], "once, for its last note");
}

/// What one ticket covers comes back whole, and the batch behind it stays.
#[test]
fn buffers_are_freed_by_the_ticket_they_were_let_go_under() {
    let mut rig = Rig::new(4 * CHUNK, 1);
    let taken = all_left(&mut Hands::new(&rig.slots), Class::Single);
    let (early, late) = taken.split_at(100);
    let first = rig.lists.begin();
    early.iter().for_each(|&slot| rig.slots.let_go(slot));
    assert_eq!(rig.free(), []);
    let second = rig.lists.begin();
    late.iter().for_each(|&slot| rig.slots.let_go(slot));
    assert_eq!((rig.free(), rig.queue.waiting()), (vec![], taken.len()));
    rig.end_list(first);
    assert_eq!(rig.free().len(), early.len());
    assert_eq!((rig.queue.waiting(), rig.slots.fill().away as usize), (late.len(), late.len()));
    rig.end_list(second);
    assert_eq!(rig.free().len(), late.len());
    assert_eq!((rig.queue.waiting(), rig.slots.fill().away), (0, 0));
}

/// The state words of its singles, freed long ago, say idle still.
#[test]
fn a_chunk_that_turned_to_pairs_has_none_of_its_singles_out() {
    let mut rig = Rig::new(CHUNK, 1);
    let singles = all_left(&mut Hands::new(&rig.slots), Class::Single);
    singles.iter().for_each(|&slot| rig.slots.let_go(slot));
    assert_eq!((rig.slots.out().count(), rig.free().len(), rig.slots.out().count()), (singles.len(), singles.len(), 0));
    let pairs = all_left(&mut Hands::new(&rig.slots), Class::Pair);
    assert!(pairs.len() >= 30, "the one chunk is the pairs' now: {pairs:?}");
    assert!(rig.slots.out().eq(pairs.iter().map(|&slot| (slot, true, 2))), "nothing but the pairs");
}

#[test]
fn uses_nobody_has_are_refused_and_counted() {
    let mut rig = Rig::new(64, 1);
    let failed = |name| vesuvite_core::faults::snapshot().iter().filter(|e| (e.subsystem, e.name) == ("gpu.cardrec", name)).map(|e| e.count).sum::<u64>();
    let slot = Hands::new(&rig.slots).take(Class::Single);
    rig.slots.let_go(slot);
    let before = (failed("slot_shared_unused"), failed("slot_let_go_unused"));
    assert!(!rig.slots.share(slot) && !rig.slots.share(u32::MAX));
    rig.slots.let_go(slot);
    assert!(failed("slot_shared_unused") >= before.0 + 2 && failed("slot_let_go_unused") > before.1);
    assert_eq!(rig.free(), [single(slot)], "still let go once");
    assert!(rig.slots.share(NULL_SLOT) && !rig.queue.take_up(&rig.slots, NULL_SLOT));
    rig.slots.let_go(NULL_SLOT);
    assert_eq!(rig.free(), [], "the null slot is never anyone's");
}

#[test]
fn pairs_never_share_a_chunk_with_singles_and_nothing_typed_follows_a_single() {
    let mut rig = Rig::new(6 * CHUNK, 1);
    let mut hands = [Vec::new(), Vec::new()];
    let mut random = 0x2545_f491_u32;
    let (mut turned, mut classes) = (0, [None; 6]);
    for round in 0..20_000 {
        random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // Crowds of one class, then of the other, so chunks change class.
        let crowd = round / 2_500 % 2;
        let which = if random >> 28 < 14 { crowd } else { 1 - crowd };
        if random >> 16 & 7 < 5 {
            let slot = Hands::new(&rig.slots).take(Class::ALL[which]);
            if slot != NULL_SLOT {
                hands[which].push(slot);
                let class = &mut classes[(slot / CHUNK) as usize];
                turned += u32::from(class.is_some_and(|had| had != which));
                *class = Some(which);
            }
        } else if !hands[which].is_empty() {
            let slot = hands[which].swap_remove(random as usize % hands[which].len());
            rig.slots.let_go(slot);
        }
        if round % 2_500 == 0 {
            hands[1 - crowd].drain(..).for_each(|slot| rig.slots.let_go(slot));
        }
        rig.free();
        if round % 16 == 0 {
            let typed: HashSet<u32> = hands[1].iter().flat_map(|&s| [s, s + 1]).collect();
            let chunks: HashSet<u32> = typed.iter().map(|s| s / CHUNK).collect();
            assert_eq!(typed.len(), 2 * hands[1].len(), "no pair overlaps another");
            assert!(hands[1].iter().all(|s| s.is_multiple_of(2)));
            for single in &hands[0] {
                assert!(!chunks.contains(&(single / CHUNK)) && !typed.contains(&(single + 1)), "single {single}");
            }
            assert!(hands.iter().flatten().all(|&slot| slot >= FIRST_VIEW_SLOT));
        }
    }
    assert!(turned > 0, "chunks changed their class on the way");
}

#[test]
fn a_full_set_hands_out_the_null_slot() {
    let mut rig = Rig::new(2 * CHUNK, 1);
    let mut hands = Hands::new(&rig.slots);
    let singles = all_left(&mut hands, Class::Single);
    assert_eq!(singles.len(), 60 + 63, "all but slots 0 to 2 and the last of each chunk");
    assert_eq!((hands.take(Class::Single), hands.take(Class::Pair)), (NULL_SLOT, NULL_SLOT));
    drop(hands);
    singles.iter().for_each(|&slot| rig.slots.let_go(slot));
    assert_eq!(rig.free().len(), singles.len());
    let pairs = all_left(&mut Hands::new(&rig.slots), Class::Pair);
    assert_eq!(pairs.len(), 30 + 32, "a crowd of singles does not shut pairs out for good");
    assert_eq!(rig.slots.fill(), Fill { away: 124, most_away: 124 });
}

#[test]
fn no_view_gets_a_null_slot_or_the_loop_reports() {
    for class in Class::ALL {
        let mut rig = Rig::new(2 * CHUNK, 1);
        // Twice, so slots that came back are asked for as well.
        for _ in 0..2 {
            let taken = all_left(&mut Hands::new(&rig.slots), class);
            let shown: HashSet<u32> = taken.iter().flat_map(|&slot| slot..slot + class.width()).collect();
            assert!(shown.len() > 100);
            for kept in [NULL_SLOT, NULL_SLOT + 1, LOOP_REPORT_SLOT] {
                assert!(!shown.contains(&kept), "{class:?} got slot {kept}");
            }
            taken.iter().for_each(|&slot| rig.slots.let_go(slot));
            rig.free();
        }
        for kept in [NULL_SLOT + 1, LOOP_REPORT_SLOT] {
            rig.slots.let_go(kept);
            assert!(!rig.slots.share(kept) && !rig.queue.take_up(&rig.slots, kept));
        }
        assert_eq!(rig.free(), [], "none of them is anyone's to let go");
    }
}

#[test]
fn a_thread_that_ends_gives_back_what_it_did_not_hand_out() {
    let rig = Rig::new(64, 1);
    let mine = Hands::new(&rig.slots).take(Class::Single);
    assert_eq!(rig.slots.fill().away, 1);
    let rest = all_left(&mut Hands::new(&rig.slots), Class::Single);
    assert!(rest.len() == 59 && !rest.contains(&mine));
}

#[test]
fn threads_take_slots_of_the_final_set_by_themselves() {
    let taken: Vec<u32> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..4).map(|_| scope.spawn(|| (0..100).map(|_| take(Class::Single)).collect::<Vec<_>>())).collect();
        threads.into_iter().flat_map(|t| t.join().unwrap()).collect()
    });
    assert_eq!(taken.iter().collect::<HashSet<_>>().len(), 400);
    taken.iter().for_each(|&slot| slots().let_go(slot));
}

#[test]
fn a_tables_room_is_told_once_after_its_ticket() {
    let mut rig = Rig::new(64, 1);
    let list = rig.lists.begin();
    rig.slots.let_room_go(0x2b96_0000);
    assert_eq!(rig.free(), []);
    rig.end_list(list);
    assert_eq!((rig.free(), rig.free()), (vec![Freed::Room(0x2b96_0000)], vec![]));
}

/// 8 threads show slots at common places and read them inside lists, a ninth is point 1.
#[test]
fn eight_threads_get_no_slot_twice_and_lose_none_a_list_can_see() {
    const TAKES: u32 = 20_000;
    const PLACES: usize = 97;
    /// The bound is tries, not time: the PC stops test jobs for minutes.
    const TRIES: u32 = 100 * TAKES;
    let Rig { slots, mut queue, mut numbers, lists, .. } = Rig::new(4096, 1);
    let lives: Vec<AtomicU32> = (0..4096).map(|_| AtomicU32::new(0)).collect();
    let out: Vec<AtomicBool> = (0..4096).map(|_| AtomicBool::new(false)).collect();
    let places: Vec<AtomicU32> = (0..PLACES).map(|_| AtomicU32::new(NULL_SLOT)).collect();
    let done = AtomicU32::new(0);
    std::thread::scope(|scope| {
        for thread in 0..8u32 {
            let (slots, lists, lives, out, places, done) = (&slots, &lists, &lives, &out, &places, &done);
            scope.spawn(move || {
                let _done = Defer(|| { done.fetch_add(1, AcqRel); });
                let mut hands = Hands::new(slots);
                let mut random = 0x9e37_79b9_u32.wrapping_mul(thread + 1);
                let (mut taken, mut found, mut tries) = (0, 0, 0);
                while taken < TAKES && tries < TRIES {
                    tries += 1;
                    random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let class = if random >> 28 == 0 { Class::Pair } else { Class::Single };
                    let list = lists.begin();
                    let seen = places[(random >> 8) as usize % PLACES].load(Acquire);
                    let life = lives[seen as usize].load(Acquire);
                    found += u32::from(seen != NULL_SLOT);
                    let new = hands.take(class);
                    if random >> 24 & 7 == 0 {
                        std::thread::yield_now();
                    }
                    if new == NULL_SLOT {
                        std::thread::yield_now();
                    } else {
                        assert!(!out[new as usize].swap(true, AcqRel), "slot {new} handed out twice");
                        slots.let_go(places[(random >> 16) as usize % PLACES].swap(new, AcqRel));
                        taken += 1;
                    }
                    assert_eq!(lives[seen as usize].load(Acquire), life, "slot {seen} freed under a list that names it");
                    let _ = lists.end(list);
                }
                assert!(taken == TAKES && found > TAKES / 2, "{taken} taken, {found} found at places in {tries} tries");
            });
        }
        let mut point_1 = || {
            let reached = Reached::of(&lists, [0; 3]);
            queue.gather(&slots);
            queue.stamp(|| lists.ticket([0; 3]));
            queue.free(&slots, &mut numbers, &reached, |all| {
                for it in all_of(all) {
                    let Freed::Slot { slot, .. } = it else { unreachable!() };
                    lives[slot as usize].fetch_add(1, AcqRel);
                    assert!(out[slot as usize].swap(false, AcqRel));
                }
            });
        };
        while done.load(Acquire) < 8 {
            point_1();
            std::thread::yield_now();
        }
        places.iter().for_each(|place| slots.let_go(place.swap(NULL_SLOT, AcqRel)));
    });
    let reached = Reached::of(&lists, [0; 3]);
    queue.gather(&slots);
    queue.stamp(|| lists.ticket([0; 3]));
    queue.free(&slots, &mut numbers, &reached, |_| {});
    assert_eq!(slots.fill().away, 0, "every slot came back");
}

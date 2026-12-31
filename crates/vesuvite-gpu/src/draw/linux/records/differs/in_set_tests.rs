use vesuvite_gpu_abi::push_plan::What;
use vesuvite_gpu_abi::view_record::{START_SHIFT, VIEW_BYTES, start_in_descriptor};

use super::super::super::facts::{self, Facts};
use super::super::super::live_tests::{Bench, TABLE, pipeline, typed, want};
use super::super::super::report::{N, counted, faulted};
use super::super::{NEXT, TOGETHER, compare_picked};
use super::*;
use crate::descriptor::cardrec::now::ShownId;
use crate::descriptor::cardrec::test_rig::InSlot;
use crate::rt::stand;
use crate::texevents::TestRefill;

const TOP: u64 = 0x5_8500_0000;

fn alone(name: &str) -> bool {
    let alone = crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_IN_SET", &format!("draw::linux::records::differs::in_set::tests::{name}"), |_| ());
    if alone {
        crate::test_pages::faults_are_handled();
    }
    alone
}

/// Asked, wrong, cannot tell.
fn counts() -> [u64; 3] {
    [ASKED.load(Relaxed), faulted(F::SetShowsOther), CANNOT_TELL.total()]
}

fn not_asked() -> [u64; 3] {
    [&NO_SLOT, &NOT_COMPARED, &STRUCTURES].map(|n| n.load(Relaxed))
}

/// The record of 256 bytes of constants at `at` in a slot of their own, whose descriptor still waits to be sent; slot and card address too.
fn in_a_slot(b: &mut Bench, at: u64) -> (Words, u32, u64) {
    of_256_bytes(b, at, View::Constant(at, 256))
}

/// A view of a texture of the title's events at `at`, on image `n`.
fn image(at: u64, n: u32) -> View {
    let (refill, view) = TestRefill::unsent(at, 0x5_BFF0_0000, vesuvite_gpu_abi::ImageId::from_parts(n, 1));
    refill.hosted().set_sent(1);
    std::mem::forget(refill);
    view
}

fn of_256_bytes(b: &mut Bench, at: u64, view: View) -> (Words, u32, u64) {
    let card = crate::shadow::find(at, 256).expect("a copy").gpu(at);
    let mut record = b.record(&view);
    let slot = at_bind::slot_at_bind(&view, card, 256).expect("a slot");
    (record[0], record[1], record[WORD_SLOT]) = (card as u32, (card >> 32) as u32, slot | start_in_descriptor(card) << START_SHIFT);
    (record, slot, card)
}

fn ask_of(record: &Words) {
    ask("program", 0, &[((TABLE, 0u16), *record, compare(record, 0))]);
}

#[test]
fn each_answer_of_the_set_has_its_own_count() {
    if !alone("each_answer_of_the_set_has_its_own_count") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let (record, slot, card) = in_a_slot(&mut b, at);
    assert_eq!((b.rig.card.sees(slot), compare(&record, 0)), (None, Compared::Same), "in an outbox");
    ask_of(&record);
    assert_eq!(counts(), [1, 0, 0], "sent ahead of the question");
    let shows = |shown| b.rig.card.set.lock().unwrap().insert(slot, shown);
    for (n, other) in [InSlot::Buffer(card + 16, 256), InSlot::Buffer(card, 240)].into_iter().enumerate() {
        shows(other);
        ask_of(&record);
        assert_eq!(counts(), [2 + n as u64, 1 + n as u64, 0]);
    }
    b.rig.card.set.lock().unwrap().remove(&slot);
    ask_of(&record);
    assert_eq!(counts(), [4, 3, 0], "its buffer has ended, and the slot is null");
    ask("program", 0, &[(0, record, Compared::Differs("what the books said before".into()))]);
    assert_eq!(counts(), [5, 3, 1], "the books changed meanwhile");
    shows(InSlot::Buffer(card, 256));
    ask_of(&record);
    assert_eq!(counts(), [6, 3, 1]);
    b.rig.card.cannot_tell.store(true, std::sync::atomic::Ordering::SeqCst);
    ask_of(&record);
    assert_eq!((counts(), not_asked()), ([7, 3, 2], [0; 3]));
    assert!(line().contains("asked=7 ") && line().contains(" wrong=3 cannot_tell=2;"), "{}", line());
}

#[test]
fn what_is_not_asked_is_counted_by_its_reason() {
    if !alone("what_is_not_asked_is_counted_by_its_reason") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let (record, ..) = in_a_slot(&mut b, at);
    let mut bare = record;
    for none in [NULL_SLOT, UNMADE_SLOT] {
        bare[WORD_SLOT] = none;
        ask_of(&bare);
    }
    assert_eq!(not_asked(), [2, 0, 0]);
    ask("program", 0, &[(0, record, Compared::Not)]);
    assert_eq!(not_asked(), [2, 1, 0]);
    stand::rays();
    stand::build(TOP, false);
    let mut words = [0; 10];
    (words[1], words[4], words[5]) = (11, TOP as u32, (TOP >> 32) as u32);
    let structure = b.record(&View::Shader(0, Some(words)));
    assert_ne!(structure[WORD_SLOT], NULL_SLOT);
    ask_of(&structure);
    assert_eq!(not_asked(), [2, 1, 1]);
    // A table from before: its slot is another image's by now.
    let (mut old, new) = (b.record(&image(0x5_C100_0000, 1)), b.record(&image(0x5_C200_0000, 2)));
    old[WORD_SLOT] = new[WORD_SLOT];
    ask_of(&old);
    assert_eq!(not_asked(), [2, 2, 1]);
    ask("program", 0, &[(0, vesuvite_gpu_abi::view_record::null(7), Compared::Same), (1, [0; 8], Compared::Not)]);
    assert_eq!((not_asked(), counts()), ([2, 2, 1], [0; 3]), "a null view and an empty place show nothing");
}

/// Its two slots are asked about one by one.
#[test]
fn a_typed_buffer_is_asked_about_in_both_its_slots() {
    if !alone("a_typed_buffer_is_asked_about_in_both_its_slots") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let (view, other) = (typed(at, 64), typed(at + 256, 64));
    let (record, slot, _) = of_256_bytes(&mut b, at, view.clone());
    assert_eq!(compare(&record, 0), Compared::Same);
    ask_of(&record);
    assert_eq!(counts(), [2, 0, 0]);
    let shows = |slot, shown| b.rig.card.set.lock().unwrap().insert(slot, shown);
    shows(slot + 1, InSlot::Twin(other.clone()));
    ask_of(&record);
    assert_eq!(counts(), [4, 1, 0], "the twin alone");
    shows(slot, InSlot::Typed(other));
    ask_of(&record);
    assert_eq!(counts(), [6, 3, 0]);
    ask("program", 0, &[(0, record, Compared::Differs("what the books said before".into()))]);
    assert_eq!(counts(), [8, 3, 2], "the books changed meanwhile");
    shows(slot, InSlot::Typed(view.clone()));
    shows(slot + 1, InSlot::Twin(view));
    b.rig.card.cannot_tell.store(true, std::sync::atomic::Ordering::SeqCst);
    ask_of(&record);
    assert_eq!((counts(), not_asked()), ([10, 3, 4], [0; 3]));
}

#[test]
fn an_image_is_asked_about_as_the_books_have_it() {
    if !alone("an_image_is_asked_about_as_the_books_have_it") {
        return;
    }
    let mut b = Bench::new();
    let record = b.record(&image(0x5_C100_0000, 1));
    let slot = record[WORD_SLOT];
    assert_ne!((slot, compare(&record, 0)), (NULL_SLOT, Compared::Not));
    ask_of(&record);
    assert_eq!(counts(), [1, 0, 0]);
    let id = |n| InSlot::Image(ShownId::Image(vesuvite_gpu_abi::ImageId::from_parts(n, 1)));
    b.rig.card.set.lock().unwrap().insert(slot, id(2));
    ask_of(&record);
    assert_eq!(counts(), [2, 1, 0], "another image");
    ask("program", 0, &[(0, record, Compared::Differs("what the books said before".into()))]);
    assert_eq!(counts(), [3, 1, 1], "the books changed meanwhile");
    b.rig.card.set.lock().unwrap().insert(slot, id(1));
    b.rig.card.cannot_tell.store(true, std::sync::atomic::Ordering::SeqCst);
    ask_of(&record);
    assert_eq!((counts(), not_asked()), ([4, 1, 2], [0; 3]));
}

/// Both ways into the question: the entries of a compared walk, and the views of the heap as its list goes.
#[test]
fn a_compared_walk_and_its_picks_ask_the_set() {
    if !alone("a_compared_walk_and_its_picks_ask_the_set") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let (right, ..) = in_a_slot(&mut b, at);
    let (wrong, other, card) = in_a_slot(&mut b, at + 1024);
    at_bind::send_told();
    b.rig.card.set.lock().unwrap().insert(other, InSlot::Buffer(card + 256, 256));
    let table = b.table(&[right, wrong]);
    NEXT.store(((table - vesuvite_gpu_abi::graphics_heap::HELD.at) / VIEW_BYTES) as u32, Relaxed);
    let picks = pipeline(1, vec![want(TABLE, 0, What::Slot)], None);
    facts::known_for_test(&picks, Facts { picks: Some(false), ..facts::make(&picks, picks.layout.plan()) });
    let list = b.list();
    for _ in 0..crate::shader_interface::compared_one_in() {
        b.set(TABLE, &[right]);
        assert!(b.state.bind(&list, &picks, true));
    }
    assert_eq!((counts(), counted(N::Compared)), ([1, 0, 0], 1));
    compare_picked(&[&list]);
    let picked = counted(N::PickedCompared);
    assert!((2..=u64::from(TOGETHER)).contains(&picked), "{picked}");
    assert_eq!(counts(), [1 + picked, 1, 0]);
    assert_eq!((faulted(F::Differs), faulted(F::PickedDiffers)), (0, 0), "the books see nothing of it");
}

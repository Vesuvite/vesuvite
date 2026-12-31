use vesuvite_gpu_abi::view_record::{Content, pack};

use super::*;

/// Alone in its process, with the check on.
fn alone(name: &str) -> bool {
    let test = format!("descriptor::cardrec::named::tests::{name}");
    crate::test_child::run_in_isolated_child_with("VSV_TEST_NAMED", &test, |command| {
        command.env("VSV_RECORD_CHECK", "1");
    })
}

const CARD: u64 = 0x18_0000_0040;

fn memory(slot: u32) -> Words {
    pack(Content::Memory { address: CARD, size: 480, stride: 48, slot }, 9).unwrap()
}

fn counts() -> [u64; 5] {
    faults().map(FaultCounter::get)
}

/// A view of 480 bytes in `slot`, which was handed out for it.
fn a_view(slot: u32) {
    handed_out(slot);
    shows_memory(slot, CARD, 480);
}

#[test]
fn a_slot_handed_out_again_is_found_before_the_run_and_after_it() {
    if !alone("a_slot_handed_out_again_is_found_before_the_run_and_after_it") {
        return;
    }
    let list = OfList::default();
    for slot in [70, 71] {
        a_view(slot);
        list.note(|| 5, "ms + ps", [(1, 3, memory(slot), 0)].into_iter());
    }
    list.before_run();
    assert_eq!(counts(), [0; 5]);
    a_view(70);
    list.before_run();
    assert_eq!(counts(), [1, 0, 0, 0, 0]);
    let flight = list.take();
    a_view(71);
    assert_eq!(counts(), [1, 0, 0, 0, 0]);
    drop(flight);
    assert_eq!(counts(), [1, 2, 0, 0, 0]);
    list.before_run();
    list.clear();
    drop(list.take());
    assert_eq!(counts(), [1, 2, 0, 0, 0], "the next recording names nothing yet");
    assert_eq!(asked_line(), "record_check[binds=2 slots=2 slots_from_call=0 slots_before_run=4 slots_in_flight=2 slots_freed=0 kept_binds=0 slots_show_before=0]");
}

/// The new view shows the very memory the record names, so that nothing but the count tells the two apart.
#[test]
fn a_slot_handed_out_between_the_titles_call_and_the_run_is_found_at_the_run() {
    if !alone("a_slot_handed_out_between_the_titles_call_and_the_run_is_found_at_the_run") {
        return;
    }
    let list = OfList::default();
    [70, 71].into_iter().for_each(a_view);
    let at_call = [70, 71].map(|slot| handed(&memory(slot)));
    assert_eq!(at_call, [1, 1]);
    a_view(71);
    let run = |slot: u32, at_call| list.note(|| 5, "cs", [(1, 3, memory(slot), at_call)].into_iter());
    run(70, at_call[0]);
    assert_eq!(counts(), [0; 5]);
    run(71, at_call[1]);
    assert_eq!(counts(), [1, 0, 0, 0, 0]);
    run(71, 0);
    list.before_run();
    assert_eq!(counts(), [1, 0, 0, 0, 0], "said once, and nothing without the call's count");
    assert!(asked_line().contains(" slots=3 slots_from_call=2 "), "{}", asked_line());
    // What names no slot has no count.
    let unmade = memory(UNMADE_SLOT);
    assert_eq!([handed(&unmade), handed(&vesuvite_gpu_abi::view_record::null(9)), handed(&[0; VIEW_WORDS])], [0; 3]);
}

#[test]
fn without_the_check_no_slot_has_a_count() {
    let test = "descriptor::cardrec::named::tests::without_the_check_no_slot_has_a_count";
    if crate::test_child::run_in_isolated_child_with("VSV_TEST_NAMED", test, |command| {
        command.env("VSV_RECORD_CHECK", "0");
    }) {
        a_view(70);
        assert_eq!(handed(&memory(70)), 0);
    }
}

#[test]
fn a_descriptor_of_other_memory_than_the_record_says_is_found_at_the_bind() {
    if !alone("a_descriptor_of_other_memory_than_the_record_says_is_found_at_the_bind") {
        return;
    }
    let list = OfList::default();
    let note = |record| list.note(|| 5, "cs", [(1, 3, record, 0)].into_iter());
    a_view(80);
    note(memory(80));
    let image = |slot, key| pack(Content::Numbered { number: 4, slot }, key).unwrap();
    handed_out(81);
    shows_image(81, 7);
    note(image(81, 7));
    // A typed buffer's descriptor is not known here.
    handed_out(82);
    note(memory(82));
    assert_eq!(counts(), [0; 5]);
    handed_out(80);
    shows_memory(80, CARD + 16, 480);
    note(memory(80));
    assert_eq!(counts(), [1, 0, 1, 0, 0], "it shows the neighbour, and was another view's when it was named before");
    note(image(81, 8));
    assert_eq!(counts(), [1, 0, 2, 0, 0]);
}

/// The slot is kept for one other view, as it was handed out then: any other view, any other picture in it and any later life of it stay a fault.
#[test]
fn a_kept_slot_is_no_fault_for_the_view_it_is_kept_for_alone() {
    if !alone("a_kept_slot_is_no_fault_for_the_view_it_is_kept_for_alone") {
        return;
    }
    let list = OfList::default();
    let note = |slot, key| list.note(|| 5, "ps", [(1, 5, pack(Content::Numbered { number: 4, slot }, key).unwrap(), 0)].into_iter());
    let told = || (counts()[2], shown_before());
    handed_out(81);
    shows_image(81, 7);
    keeps(81, 8);
    keeps(81, 9);
    [7, 8, 9].into_iter().for_each(|key| note(81, key));
    assert_eq!(told(), (0, 2), "its own view, and the two it is kept for");
    assert!(asked_line().contains(" slots_show_before=2]"), "{}", asked_line());
    note(81, 10);
    assert_eq!(told(), (1, 2), "nobody kept it for this one");
    handed_out(82);
    shows_image(82, 7);
    note(82, 8);
    assert_eq!(told(), (2, 2), "nor this slot");
    shows_image(81, 11);
    note(81, 8);
    assert_eq!(told(), (3, 2), "it shows another picture than the one that was kept");
    handed_out(81);
    shows_image(81, 7);
    note(81, 8);
    assert_eq!(told(), (4, 2), "handed out anew");
    keeps(81, 8);
    note(81, 8);
    note(81, 9);
    assert_eq!(told(), (5, 3), "and kept anew, for that view alone");
}

#[test]
fn a_slot_is_freed_only_when_neither_a_list_nor_the_cards_view_heap_names_it() {
    if !alone("a_slot_is_freed_only_when_neither_a_list_nor_the_cards_view_heap_names_it") {
        return;
    }
    let serial = HOST.begin();
    let ticket = HOST.ticket([0; 3]);
    let list = OfList::default();
    a_view(90);
    list.note(|| serial, "ms", [(1, 3, memory(90), 0)].into_iter());
    freed(slots(), 90, &ticket);
    assert_eq!(counts(), [0, 0, 0, 1, 0]);
    let _ = HOST.end(serial);
    freed(slots(), 90, &ticket);
    assert_eq!(counts(), [0, 0, 0, 1, 0], "the list is through");

    on_card(&[(12, memory(91)), (13, memory(91))], 1);
    freed(slots(), 91, &ticket);
    assert_eq!(counts(), [0, 0, 0, 1, 1]);
    on_card(&[(12, memory(92)), (13, vesuvite_gpu_abi::view_record::null(0))], 1);
    freed(slots(), 91, &ticket);
    assert_eq!(counts(), [0, 0, 0, 1, 1], "the first submission to go had it no more");
    on_card(&[(12, memory(93))], 9);
    freed(slots(), 92, &ticket);
    assert_eq!(counts(), [0, 0, 0, 1, 2], "submissions before the ninth may read it still");
}

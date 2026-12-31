use vesuvite_gpu_abi::BufferId;

use super::*;
use CardAt::{Copy, Final, NotMoved};

#[test]
fn every_address_has_the_name_of_its_heap() {
    for (at, name) in [
        (0, HeapName::Coherent),
        (HELD.at, HeapName::ViewPool),
        (FED.at, HeapName::Graphics),
        (FED.end() - 1, HeapName::Graphics),
        (FED.end(), HeapName::Coherent),
        (5 << 30, HeapName::Coherent),
        (STREAMED.at, HeapName::Streamed),
        (PIECES.end() - 1, HeapName::Pieces),
        (ALIAS_POOL.at, HeapName::AliasPool),
        (BUFFER_HEAP.end() - 1, HeapName::BufferHeap),
        (BUFFER_HEAP.end(), HeapName::Coherent),
        (LIST_MEMORY.at, HeapName::ListMemory),
        (u64::MAX, HeapName::Coherent),
    ] {
        assert_eq!(HeapName::of(at), name, "{at:#x}");
        if !matches!(name, HeapName::Graphics) {
            assert_eq!(card_of(at, 4), NotMoved(name), "{at:#x}, and nothing was made there");
        }
    }
    for (i, heap) in HeapName::ALL.into_iter().enumerate() {
        assert_eq!(heap as usize, i, "a count for each");
    }
}

/// Through `super::insert` and `super::release`, as every range of fixed memory comes and goes.
#[test]
fn a_range_is_named_whole_from_its_making_to_its_release() {
    // Of the buffer heap's window, where no other test makes any.
    let at = BUFFER_HEAP.at + (1 << 30);
    let range = |from: u64, card: u64| crate::fixed::insert_for_test(BufferId::from_parts(0xc1, 1), card, from, 3 * PAGE);
    range(at, at);
    range(at + 3 * PAGE, at + 3 * PAGE);
    range(at + 8 * PAGE, 0xde_0000_0000);
    assert_eq!(card_of(at, 3 * PAGE), Final(at));
    assert_eq!(card_of(at + PAGE + 20, 0), Final(at + PAGE + 20));
    assert_eq!(card_of(at + 3 * PAGE - 4, 4), Final(at + 3 * PAGE - 4));
    assert_eq!(card_of(at + 3 * PAGE - 4, 8), NotMoved(HeapName::BufferHeap), "it ends in another buffer");
    assert_eq!(card_of(at + 6 * PAGE - 4, 8), NotMoved(HeapName::BufferHeap), "or in none");
    assert_eq!(card_of(at + 8 * PAGE + 70_000, 16), Copy(0xde_0000_0000 + 70_000), "where the driver put it");
    assert_eq!(card_of(at, u64::MAX), NotMoved(HeapName::BufferHeap));
    crate::fixed::release(at);
    assert_eq!(card_of(at, 4), NotMoved(HeapName::BufferHeap));
    assert_eq!(card_of(at + 3 * PAGE, 4), Final(at + 3 * PAGE), "the other stays");
}

/// The areas made at start, as `crate::areas` makes them: 64 MiB each, side by side, a new one behind them later.
#[test]
fn a_title_buffer_in_an_area_has_its_final_address() {
    use vesuvite_gpu_abi::address_map::BUFFER_AREAS;
    const UNIT: u64 = 64 << 20;
    let at = BUFFER_AREAS.at;
    assert_eq!(card_of(at + 768, 300), NotMoved(HeapName::BufferHeap));
    for area in 0..2 {
        crate::fixed::insert_for_test(BufferId::from_parts(0xc8 + area as u32, 1), at + area * UNIT, at + area * UNIT, UNIT);
    }
    for (from, len) in [(at, 1), (at + 768, 300), (at + 100 * 768, 32 << 20), (at + UNIT, 4096), (at + 2 * UNIT - 4, 4)] {
        assert_eq!(card_of(from, len), Final(from), "{from:#x}+{len:#x}");
    }
    assert_eq!(card_of(at + UNIT - 4, 8), NotMoved(HeapName::BufferHeap), "no buffer crosses an area, and no answer does");
    assert_eq!(card_of(at + 2 * UNIT, 4), NotMoved(HeapName::BufferHeap), "a place no area was made in");
    assert_eq!(card_of(at - 4, 4), NotMoved(HeapName::BufferHeap), "the title's part of the heap");
}

use vesuvite_gpu_abi::push_plan::What;
use vesuvite_gpu_abi::view_record::WORD_SLOT;

use super::super::facts::{self, Facts};
use super::super::live_tests::{Bench, TABLE, pipeline, typed, want};
use super::super::report::{F, N, counted, faulted};
use super::*;

fn alone(name: &str) -> bool {
    let alone = crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_DIFFERS", &format!("draw::linux::records::differs::tests::{name}"), |_| ());
    if alone {
        // As in the game: how far the view heap has memory is found by reads, and one of a page that is not there comes back as such.
        crate::test_pages::faults_are_handled();
    }
    alone
}

/// `view`'s record as the title's call leaves it, naming the copy the card has of its memory.
fn named(b: &mut Bench, view: &View, at: u64) -> Words {
    let copy = crate::shadow::find(at, 256).expect("a copy");
    let mut record = b.record(view);
    (record[0], record[1], record[WORD_SLOT]) = (copy.gpu(at) as u32, (copy.gpu(at) >> 32) as u32, 7);
    record
}

/// A stride a record alone says goes to another place wherever a program declares none itself.
#[test]
fn another_stride_than_the_slot_lists_have_is_a_difference() {
    if !alone("another_stride_than_the_slot_lists_have_is_a_difference") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    for (view, stride) in [(View::Constant(at, 256), 16), (typed(at, 64), 4)] {
        let record = named(&mut b, &view, at);
        assert_eq!((record[WORD_SHAPE] & STRIDE_MASK, stride_today(&view), compare(&record, 0)), (stride, stride, Compared::Same), "{view:?}");
        let mut other = record;
        other[WORD_SHAPE] = other[WORD_SHAPE] & !STRIDE_MASK | 1;
        assert!(matches!(compare(&other, 0), Compared::Differs(how) if how.contains("elements of 1 bytes")), "{view:?}");
    }
}

/// A wrong record in the view heap that no table names: found as a list goes whose program picks there, if one of its walks was compared, and counted apart from the bound ones.
#[test]
fn views_that_shaders_may_pick_are_compared_as_their_list_goes() {
    if !alone("views_that_shaders_may_pick_are_compared_as_their_list_goes") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let right = named(&mut b, &View::Constant(at, 256), at);
    let mut wrong = right;
    wrong[WORD_SHAPE] = wrong[WORD_SHAPE] & !STRIDE_MASK | 1;
    let table = b.table(&[right, wrong, right]);
    // The compare goes round the heap by some hundred places a time; here it comes to these next.
    NEXT.store(((table - HELD.at) / VIEW_BYTES) as u32, Relaxed);
    let (picks, plain) = (pipeline(1, vec![want(TABLE, 0, What::Slot)], None), pipeline(2, vec![want(TABLE, 0, What::Slot)], None));
    facts::known_for_test(&picks, Facts { picks: Some(false), ..facts::make(&picks, picks.layout.plan()) });
    let told = || (counted(N::PickedCompared), faulted(F::PickedDiffers), faulted(F::Differs));
    // As many binds as it takes for one walk to be compared.
    let binds = |b: &mut Bench, p| {
        let list = b.list();
        for _ in 0..crate::shader_interface::compared_one_in() {
            b.set(TABLE, &[right]);
            assert!(b.state.bind(&list, p, true));
        }
        list
    };
    let list = binds(&mut b, &plain);
    compare_picked(&[&list]);
    assert_eq!(told(), (0, 0, 0), "it picks nothing");
    let list = binds(&mut b, &picks);
    assert_eq!(told(), (0, 0, 0), "not before it goes");
    compare_picked(&[&list]);
    let (compared, differs, bound) = told();
    assert!(compared >= 3 && u64::from(TOGETHER) >= compared, "{compared}");
    assert_eq!((differs, bound), (1, 0));
    compare_picked(&[&list]);
    assert_eq!(told(), (compared, 1, 0), "once for each walk that was compared");
}

/// By and by it comes to every place: from the last ones that have memory back to the first, and on to a wrong record far behind the first piece, by itself. The bench's heap has memory for its first MiB alone, less than a title's: a read behind it would end this process.
#[test]
fn the_compare_goes_round_the_whole_view_heap() {
    if !alone("the_compare_goes_round_the_whole_view_heap") {
        return;
    }
    let mut b = Bench::new();
    assert_eq!(places(), (1 << 20) / VIEW_BYTES as u32);
    let last = places() - LOOKED_AT;
    let buffer = b.buffer(4096, 0x3c);
    let mut wrong = named(&mut b, &View::Constant(buffer, 256), buffer);
    wrong[WORD_SHAPE] = wrong[WORD_SHAPE] & !STRIDE_MASK | 1;
    let place = ((b.table(&[wrong]) - HELD.at) / VIEW_BYTES) as u32;
    assert!(place > 3 * LOOKED_AT, "far behind the first piece: {place}");
    NEXT.store(last, Relaxed);
    let list = b.list();
    let mut walks = 0;
    while faulted(F::PickedDiffers) == 0 {
        walks += 1;
        assert!(walks <= 2 + place / LOOKED_AT, "{walks} walks and not at place {place}: next is {}", NEXT.load(Relaxed));
        list.note_compares_picks(0);
        compare_picked(&[&list]);
        if walks == 1 {
            assert_eq!(NEXT.load(Relaxed), 0, "from the last place to the first");
        }
    }
    assert_eq!(walks, 2 + place / LOOKED_AT);
}

/// The title's bind would ask for the whole resource first and make its copy: one of the viewed bytes that is there proves nothing.
#[test]
fn a_narrower_copy_is_no_answer_while_the_whole_resource_has_none() {
    if !alone("a_narrower_copy_is_no_answer_while_the_whole_resource_has_none") {
        return;
    }
    let b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let inner = at + 1024;
    crate::shadow::register(inner as usize, inner, 256);
    let narrow = crate::shadow::find(inner, 256).expect("a copy of its own");
    let view = super::super::live_tests::structured(at, 256, 64);
    assert!(matches!(peek(at, 1280), Peeked::Unmade));
    assert_eq!(memory_today(&view), Resolved::Untold(Untold::Unmade));
    let whole = crate::shadow::find(at, 4096).expect("a copy");
    assert_eq!(memory_today(&view), Resolved::At(whole.gpu(inner), 256));
    assert_ne!(whole.gpu(inner), narrow.gpu(inner));
}

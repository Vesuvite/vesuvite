//! Counts on the simulated card: the title writes a table of 32 classes, and its program is dispatched.

use super::super::live_tests::{Bench, pipeline, structured};
use super::*;

const NAME: &str = "draw::linux::records::light_counts::tests::one_frame_in_60_says_what_the_card_has";

/// Dispatches `p` on a list of its own, which the card runs; the bytes of each copy, and the copies and barriers.
fn dispatched(b: &mut Bench, p: &HostPipeline) -> (Vec<usize>, String) {
    let backend = crate::backend::backend().expect("the simulated one");
    let list = b.list();
    b.state.dispatch_pipeline(backend, &list, list.unnamed(), p, 1, 1, 1, false);
    let order = b.backend.copies_and_barriers(list.unnamed());
    (b.backend.run_copies(list.unnamed()), order)
}

#[test]
fn one_frame_in_60_says_what_the_card_has() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_LIGHT_COUNTS", NAME, |child| {
        child.env(SETTING, "1");
    }) {
        return;
    }
    let b = &mut Bench::new();
    let title = b.buffer(4096, 0);
    let copy = crate::shadow::find(title, 4096).expect("a copy");
    // Class n has n groups in x, and 1 in y and z, which are not to be told as groups in x.
    let counts: Vec<u8> = (0..CLASSES as u32).flat_map(|n| [n, 1, 1, 0, 0, 0, 0, 0]).flat_map(u32::to_ne_bytes).collect();
    b.backend.on_card(copy.buffer, copy.offset(title) as usize, &counts);
    let [view, other] = [structured(title, 0, 256), structured(title, 0, 8)].map(|view| b.record(&view));
    let groups: Vec<u32> = (0..CLASSES as u32).collect();

    let mut records = pipeline(1, vec![], None);
    records.name = format!("[compute {PROGRAM}]");
    let another = pipeline(2, vec![], None);

    let mut table = [other; ENTRY as usize + 1];
    table[ENTRY as usize] = view;
    b.set(ROOT as u8, &table);
    assert_eq!(dispatched(b, &another).0, [0; 0], "no other program is counted");
    let counter = counter().expect("on");
    for nth in [1, 2] {
        let (copied, order) = dispatched(b, &records);
        assert_eq!((copied, order.ends_with("bcb")), (vec![BYTES], true), "{order}");
        let said = format!("light_counts: frame=0 dispatch={nth} records at={title:#x} groups={groups:?} sum=496 (expected {TILES})");
        assert_eq!(counter.settle(), [said]);
    }

    let mut next = |frames: u64, b: &mut Bench| {
        (0..frames).for_each(|_| crate::frame::begin_for_test());
        dispatched(b, &records).0
    };
    assert_eq!((next(EVERY - 1, b), next(1, b)), (vec![], vec![BYTES]));
    assert_eq!(counter.settle().len(), 1);

    table[ENTRY as usize] = other;
    b.set(ROOT as u8, &table);
    assert_eq!(next(EVERY, b), [32]);
    assert!(counter.settle()[0].ends_with("groups=[0] sum=0 (expected 4080) ONLY 1 classes in the view"));

    table[ENTRY as usize] = vesuvite_gpu_abi::view_record::null(0);
    b.set(ROOT as u8, &table);
    assert_eq!((next(EVERY, b), counter.unread.load(Relaxed)), (vec![], 1), "no view: said, and counted");
    assert_eq!(locked(&counter.free).len(), ROOMS);

    let never = Sample { room: 0, serial: 0, frame: 7, nth: 1, title, len: BYTES };
    assert!(line(&never, &[BLANK; BYTES]).ends_with("NOT COUNTED: the list never ran"));
}

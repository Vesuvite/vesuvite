//! The pager's releases of memory with textures in it, while lists hold packets or uploads wait.

use super::tests::{insert_test_entry, test_hosted, test_shape, test_view};
use super::*;

#[test]
fn textures_that_go_with_their_memory_are_counted_apart_while_lists_hold_packets() {
    const NAME: &str = "texevents::held_tests::textures_that_go_with_their_memory_are_counted_apart_while_lists_hold_packets";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_TEXEVENTS_HELD", NAME, |_| ()) {
        return;
    }
    const AT: u64 = 0x5_4000_0000;
    let enter = |at: u64| insert_test_entry(registry(), at, test_view(at, 0, 0).1, 0x4000, test_hosted(1));
    let windows = crate::streamed::Windows { cpu: 0x1000_0000, size: 0x1_0000_0000, gpu: AT as usize };
    let counted = crate::list::test_counted(|| {
        enter(AT);
        enter(AT + 0x4000);
        crate::streamed::released(windows, windows.cpu, 0x8000, crate::streamed::Release::Chunk);
        crate::streamed::released(windows, windows.cpu, 0x8000, crate::streamed::Release::Chunk);
        enter(AT);
        unmapped(AT as usize, 0x1_0000);
        unmapped(AT as usize, 0x1_0000);
    });
    let counts = |held: u64| vec![("viewed_in_chunk", [1, held, 2 * held]), ("viewed_in_block", [1, held, held])];
    assert_eq!(counted, [counts(0), counts(1)], "only those with something in them");
}

#[test]
fn a_release_drops_the_queued_uploads_of_its_memory_and_no_other() {
    const NAME: &str = "texevents::held_tests::a_release_drops_the_queued_uploads_of_its_memory_and_no_other";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_TEXEVENTS_DROPS", NAME, |_| ()) {
        return;
    }
    const AT: u64 = 0x5_4000_0000;
    let queued = |at: u64| {
        let hosted = test_hosted(1);
        insert_test_entry(registry(), at, test_view(at, 0, 0).1, 0x4000, hosted.clone());
        hosted.queued.fetch_add(1, Relaxed);
        let late = Late::new(hosted, test_shape(0x4000), at);
        with_queue(|q| q.push_upload(late.clone(), 0));
        registry().addr_bucket(at).queued_uploads.fetch_add(1, Ordering::Release);
        late
    };
    let [gone, handles, stays] = [AT, crate::mips::HANDLE | 7, AT + 0x10_0000].map(queued);
    unmapped(AT as usize, 0x1_0000);
    handle_released(crate::mips::HANDLE | 7);
    assert!([&gone, &handles].iter().all(|late| late.hosted.has_left() && matches!(*late.state(), Bytes::Dropped)));
    assert!(!stays.hosted.has_left() && matches!(*stays.state(), Bytes::Waiting(0)));
    let drained = take().expect("the dropped ones leave the queue");
    assert!(drained.uploads.len() == 2 && drained.uploads.iter().all(|upload| upload.copies().is_none()), "with no bytes to copy");
    with_queue(|q| assert_eq!(q.uploads.len(), 1));
}

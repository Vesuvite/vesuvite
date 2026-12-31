//! Buffers over one memory share its addresses. A view gets the one that holds all of it, and not the one that is looked at first and ends before.

use vesuvite_core::faults;
use vesuvite_gpu_abi::ViewWrite;

use super::index_size::covers_with;
use super::*;

/// Ranges found behind a shorter buffer, and views cut, since the start.
fn counts() -> [u64; 2] {
    ["shorter_passed_over", "view_cut"].map(|name| faults::snapshot().iter().find(|row| row.subsystem == "vk.address" && row.name == name).expect("counted from the start").count)
}

#[test]
fn a_view_of_a_draw_gets_the_buffer_that_holds_all_of_it() {
    const LONG: u64 = 256 << 10;
    /// Where the short one begins in the long one's memory: nearer to a view there than the long one, so it is looked at first whatever numbers the driver gives.
    /// (Of two at one address the higher number is first; `resource/addresses_tests.rs` has both orders.)
    const INSIDE: u64 = 64 << 10;
    // Of three indices the first alone.
    const SHORT: u64 = 1024 + 2;
    let Some(backend) = records::shared() else { return };
    let slot = backend.take_views(1);
    let heap = backend.create_heap(MemoryKind::Upload, MemoryPool::AliasPool, 2 * LONG, false).expect("a heap");
    for (turn, long_first) in [(0, true), (1, false)] {
        let make = |from, size| backend.create_placed_buffer(heap, turn * LONG + from, size, false).expect("placed");
        let (long, short) = if long_first {
            let long = make(0, LONG);
            (long, make(INSIDE, SHORT))
        } else {
            let short = make(INSIDE, SHORT);
            (make(0, LONG), short)
        };
        let at = backend.buffer_gpu_address(short);
        assert_eq!(at, backend.buffer_gpu_address(long) + INSIDE, "the driver gives one memory one address, or this test shows nothing");

        let before = counts();
        assert_eq!(backend.write_cbv_checked(backend.set(), slot, &CbvDesc { buffer_location: at, size_in_bytes: 4096 }), ViewWrite::Written);
        let constants = counts();
        assert!(constants[0] > before[0], "the constant view passed the short one");
        assert!(covers_with(backend, (long, INSIDE + 1024), 6, VertexBufferView::default()), "all three indices, two of them behind the short one");
        let index = counts();
        assert!(index[0] > constants[0], "the index view passed the short one");
        // The shader reads no vertices: that the view found the long one is seen by the count alone.
        assert!(!covers_with(backend, (long, INSIDE + 1024), 2, VertexBufferView { buffer_location: at, size_in_bytes: 4096, stride_in_bytes: 16 }), "one index is no triangle, and the short one holds that");
        let vertex = counts();
        assert!(vertex[0] > index[0], "the vertex view passed the short one");
        assert_eq!(vertex[1], before[1], "nothing is cut");
        [short, long].into_iter().for_each(|buffer| backend.destroy_buffer(buffer));
    }
    backend.destroy_heap(heap);
}

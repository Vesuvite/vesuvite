//! The piece the layer's own allocator makes, as the title's streamed buffers get theirs.

use super::*;

/// One piece of streamed geometry as the title's creation of a buffer makes it: the pager's arena, the pieces' range, `pieces::make`.
pub(super) fn piece(title: &Title) -> String {
    const ARENA: usize = 16 << 20;
    // SAFETY: new memory of ours, kept for the process.
    let arena = unsafe { libc::mmap(std::ptr::null_mut(), ARENA, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
    assert_ne!(arena, libc::MAP_FAILED);
    // The range's opening has a thread make a large buffer ahead of need.
    let before = imported(title.backend);
    vesuvite_gpu::pager::open(arena as usize, ARENA);
    vesuvite_gpu::pieces::open(PIECES.at as usize, PIECES.len as usize);
    let at = vesuvite_gpu::pieces::make(0x71, 0, arena as usize, PAGE as usize, 1).expect("a piece");
    assert!(vesuvite_gpu::pieces::holds(at, PAGE) && at + PAGE <= PIECE_AT, "{at:#x}");
    // llvmpipe gives card memory another address than the one asked.
    if !rehearsal() {
        title.card.holds(at, PAGE);
    }
    // The thread that makes buffers ahead has done what it was asked and is gone before the device is.
    assert!(vesuvite_gpu::pieces::join_worker(), "the pieces' thread did not run or did not end well");
    // The allocator's first large buffers are card memory wherever the card takes them: nothing is imported for this one.
    assert_eq!(imported(title.backend), before, "RAM was imported for the allocator's piece");
    let seen = if rehearsal() { "the card's address not asked" } else { "a live buffer there" };
    format!("the allocator's piece at {at:#x} in card memory, {seen}, its thread joined")
}

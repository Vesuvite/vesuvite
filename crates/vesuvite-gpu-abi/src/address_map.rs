//! Where the big ranges of title memory lie, above the graphics heap (`crate::graphics_heap`): one window each, fixed for the run. A heap with memory of its own on the card has the same address there.
//!
//! Nothing else may land in a window: the front end reserves the CPU side before the title runs, and a request that does not fit ends the start. What the title places itself lies in what is left, from 4 GiB upward.

use crate::graphics_heap::TitleRange;

const GIB: u64 = 1 << 30;

/// The layer's arena of streamed memory (`vesuvite_gpu::pager`), in place of the title's window.
pub const STREAMED: TitleRange = TitleRange { at: 64 * GIB, len: 24 * GIB };
/// The addresses of geometry pieces: reserved, never backed for the CPU.
pub const PIECES: TitleRange = TitleRange { at: 88 * GIB, len: 16 * GIB };
/// The title's alias pool. It asks for the sizes of all the pool's resources added up (0x142473ec8), each at addresses of its own, however few pages lie under them: 3.3 GiB at 2560x1440, and with the pixels of its targets about 7.5 at 3840x2160.
pub const ALIAS_POOL: TitleRange = TitleRange { at: 104 * GIB, len: 12 * GIB };
/// The title's write-combined heap, the memory of its buffers: what our patch of its size asks for.
pub const BUFFER_HEAP: TitleRange = TitleRange { at: 116 * GIB, len: 15 * GIB / 4 };
/// The end of the buffer heap's window, for buffers whose kind is known: areas of card memory at their own addresses (`vesuvite_gpu::areas`). Cut from the title's allocator at its first use.
pub const BUFFER_AREAS: TitleRange = TitleRange { at: BUFFER_HEAP.end() - AREAS, len: AREAS };
/// What is left in front of it is more than the console's whole heap (2,199 MiB), whose buffers now lie in the areas.
const AREAS: u64 = 3 * GIB / 2;
/// The memory command lists hand out.
pub const LIST_MEMORY: TitleRange = TitleRange { at: 127 * GIB, len: GIB / 4 };
/// What shaders reach by a raw title address (`vesuvite_shader::emit::MEMORY_PAGES`).
pub const SHADERS_REACH: u64 = 128 * GIB;

/// Every window in order, by name.
pub const WINDOWS: [(&str, TitleRange); 5] =
    [("streamed memory", STREAMED), ("geometry pieces", PIECES), ("alias pool", ALIAS_POOL), ("buffer heap", BUFFER_HEAP), ("list memory", LIST_MEMORY)];

const _: () = assert!(BUFFER_AREAS.at.is_multiple_of(64 << 20) && BUFFER_HEAP.len - BUFFER_AREAS.len >= 0x8970_0000);

const _: () = {
    let mut i = 0;
    while i < WINDOWS.len() {
        let w = WINDOWS[i].1;
        assert!(w.at.is_multiple_of(2 << 20) && w.len.is_multiple_of(2 << 20), "a window is on 2 MiB");
        // The driver's ordinary allocations fill card addresses from 64 MiB upward.
        assert!(w.at >= 32 * GIB, "a window is above what the driver hands out by itself");
        assert!(i == 0 || WINDOWS[i - 1].1.end() <= w.at, "windows do not overlap");
        assert!(w.end() <= SHADERS_REACH, "shaders reach every window");
        i += 1;
    }
};

/// The map as one line, in GiB.
pub fn line() -> String {
    let gib = |bytes: u64| bytes as f64 / GIB as f64;
    let windows: Vec<String> = WINDOWS.iter().map(|(name, w)| format!("{name} {}-{}", gib(w.at), gib(w.end()))).collect();
    format!("{}; shaders reach {}", windows.join(", "), gib(SHADERS_REACH))
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_map_reads_in_gib() {
        assert_eq!(
            super::line(),
            "streamed memory 64-88, geometry pieces 88-104, alias pool 104-116, buffer heap 116-119.75, list memory 127-127.25; shaders reach 128"
        );
    }
}

//! The title's addresses, as `crates/vesuvite-gpu-abi/src/address_map.rs` and `graphics_heap.rs` have them; a test compares the two.

pub const MIB: u64 = 1 << 20;
pub const GIB: u64 = 1 << 30;

/// The kind of memory vesuvite puts in a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Card,
    /// Card memory the CPU can write.
    CardMapped,
    Ram,
}

#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub name: &'static str,
    pub at: u64,
    pub kind: Kind,
    /// vesuvite has ordinary memory here; else a sparse buffer alone.
    pub memory: bool,
}

pub const HEAP_ROOM: (u64, u64) = (0x2001_0000, 192 * MIB);
pub const POOL_AT: u64 = 104 * GIB;
/// The alias pool's length, which vesuvite asks for in one buffer.
pub const POOL_LEN: u64 = 12 * GIB;
pub const AREAS_AT: u64 = 118 * GIB + GIB / 4;
pub const LISTS_AT: u64 = 127 * GIB;

pub const RANGES: [Range; 6] = [
    Range { name: "graphics heap, views", at: HEAP_ROOM.0, kind: Kind::Card, memory: true },
    Range { name: "graphics heap", at: 0x20b1_0000, kind: Kind::CardMapped, memory: true },
    Range { name: "geometry pieces", at: 88 * GIB, kind: Kind::Card, memory: true },
    Range { name: "alias pool", at: POOL_AT, kind: Kind::Card, memory: false },
    Range { name: "buffer areas", at: AREAS_AT, kind: Kind::CardMapped, memory: true },
    Range { name: "list memory", at: LISTS_AT, kind: Kind::Ram, memory: true },
];

/// What the process itself must be able to keep: name, first byte, length.
pub const CPU_RANGES: [(&str, u64, u64); 8] = [
    ("graphics heap (below 4 GiB)", HEAP_ROOM.0, HEAP_ROOM.1),
    ("4 to 8 GiB", 4 * GIB, 4 * GIB),
    ("streamed memory", 64 * GIB, 24 * GIB),
    ("geometry pieces", 88 * GIB, 16 * GIB),
    ("alias pool", POOL_AT, POOL_LEN),
    ("buffer heap and areas", 116 * GIB, 15 * GIB / 4),
    ("list memory", LISTS_AT, GIB / 4),
    ("64 to 128 GiB in one piece", 64 * GIB, 64 * GIB),
];

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_gpu_abi::{address_map as map, graphics_heap as heap};

    #[test]
    fn the_addresses_are_the_engines() {
        assert_eq!(RANGES.map(|r| r.at), [heap::HELD.at, heap::CARD.at, map::PIECES.at, map::ALIAS_POOL.at, map::BUFFER_AREAS.at, map::LIST_MEMORY.at]);
        let whole = |r: heap::TitleRange| (r.at, r.len);
        let ours = CPU_RANGES.map(|(_, at, len)| (at, len));
        assert_eq!(ours[0], whole(heap::ROOM));
        assert_eq!(ours[2..7], map::WINDOWS.map(|(_, r)| whole(r)));
        assert_eq!(ours[7].0 + ours[7].1, map::SHADERS_REACH);
    }

    #[test]
    fn the_needs_are_the_engines() {
        use crate::needs::*;
        use vesuvite_gpu_abi::{FINAL_VIEW_SLOTS, MAX_SAMPLER_SLOTS, RECORDS_PUSH_SIZE, records_layout, view_record};
        assert_eq!((SLOTS, SAMPLERS, PUSH_BYTES), (FINAL_VIEW_SLOTS, MAX_SAMPLER_SLOTS, RECORDS_PUSH_SIZE));
        assert_eq!((WINDOWS, WINDOW_STEP, STORAGE_STEP), (records_layout::WINDOWS, records_layout::WINDOW_STEP, view_record::DESCRIPTOR_ALIGN));
    }
}

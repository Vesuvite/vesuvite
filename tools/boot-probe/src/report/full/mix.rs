//! Which memory is tried at once: what vesuvite makes until its first picture, and more than that.

use ash::vk;

use super::{Cpu, Part, Way, part};
use crate::gpu::Gpu;
use crate::ranges::{AREAS_AT, GIB, HEAP_ROOM, Kind, LISTS_AT, MIB, POOL_LEN};

/// Memory of the driver's below the heap's buffer, where it has a memory of its own.
pub const LEAD: u64 = 128 << 10;
pub const HEAP_AT: u64 = 0x20b1_0000;
/// The heap's buffer: the title's heap without its views, and zeros behind it.
pub const HEAP_LEN: u64 = 217 * MIB;
pub const VIEWS_LEN: u64 = 11 * MIB;
/// Where one memory for both begins.
const HEAP_GRID: u64 = 0x2000_0000;
const PIECES_AT: u64 = 88 * GIB;
/// Below these a card takes the small way (`cardmem.rs`): its size, and what is free of a larger one.
const SMALL_BELOW: u64 = 14 * GIB;
const BIG_WAY_NEEDS: u64 = (123 << 30) / 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mix {
    /// `run.rs` from the graphics heap to the final set, and the first buffer for geometry, which the title asks for before its first picture. `small`: the way of a card on the shared pool.
    Start { small: bool },
    /// Section 8 of BOOT-AMD-WINDOWS.md.
    Stress,
}

/// Why vesuvite takes the small way here; `None` for the big one.
pub fn small_way(gpu: &Gpu, way: Way) -> Option<String> {
    let card = |h: &&vk::MemoryHeap| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
    let size: u64 = gpu.heaps().iter().filter(card).map(|h| h.size).sum();
    let free: u64 = gpu.heaps().iter().zip(gpu.free()).filter(|(h, _)| card(h)).map(|(_, free)| free).sum();
    let largest = gpu.limits::<vk::PhysicalDeviceMaintenance4Properties>().max_buffer_size;
    let sparse = gpu.props.limits.sparse_address_space_size;
    let core = gpu.core();
    let holes = [core.sparse_binding, core.sparse_residency_buffer, core.sparse_residency_aliased, gpu.props.sparse_properties.residency_non_resident_strict];
    if size < SMALL_BELOW {
        Some(format!("the card has {} MiB, less than 14 GiB", size >> 20))
    } else if free < BIG_WAY_NEEDS {
        Some(format!("{} MiB of the card are free, less than 12.3 GiB", free >> 20))
    } else if largest < POOL_LEN || sparse < 3 * POOL_LEN {
        Some(format!("largest buffer {} MiB, sparse address space {} MiB: no room for the alias pool of 12 GiB, three times", largest >> 20, sparse >> 20))
    } else if holes.contains(&vk::FALSE) {
        Some("no sparse buffers as the alias pool needs them".into())
    } else {
        (way == Way::Low).then(|| "way L gives a sparse buffer no address".into())
    }
}

impl Mix {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Start { .. } => "Mix 1, as vesuvite starts",
            Self::Stress => "Mix 2, stress (more than vesuvite starts with)",
        }
    }

    /// Whether the alias pool is a sparse buffer of its own.
    pub fn has_pool(self) -> bool {
        self == Self::Start { small: false }
    }

    /// What lies at the title's addresses, in the engine's order. `one_heap`: the heap and its views in one memory.
    pub fn parts(self, one_heap: bool) -> Vec<Part> {
        let mut all = heap(one_heap);
        all.extend((0..4).map(|n| part("list memory", LISTS_AT + n * 16 * MIB, 16 * MIB, if n == 0 { Kind::CardMapped } else { Kind::Ram }, Cpu::Title)));
        // Areas the CPU writes, their size, and those of the card alone.
        let (mapped, len, card) = if self == (Self::Start { small: true }) { (6, 16 * MIB, 0) } else { (4, 64 * MIB, 6) };
        all.extend((0..mapped + card).map(|n| {
            let (name, kind, cpu) = if n < mapped { ("buffer area", Kind::CardMapped, Cpu::Title) } else { ("buffer area, card alone", Kind::Card, Cpu::No) };
            part(name, AREAS_AT + n * len, len, kind, cpu)
        }));
        let pieces = if self == Self::Stress { 4 } else { 1 };
        all.extend((0..pieces).map(|n| part("geometry pieces", PIECES_AT + n * 256 * MIB, 256 * MIB, Kind::Card, Cpu::No)));
        if self == Self::Stress {
            all.push(part("geometry pieces in RAM", PIECES_AT + GIB, 128 * MIB, Kind::Ram, Cpu::Title));
        }
        all
    }

    /// Card memory the engine maps at the driver's own addresses (`memory/mapped.rs`), beside the set of all views.
    pub fn blocks(self) -> Vec<Part> {
        let sizes: &[(&str, u64)] = if self == Self::Stress { &[] } else { &[("block of tables", 72), ("block of directories", 16), ("block of uploads", 208), ("block of answers", 8), ("block of windows", 16)] };
        sizes.iter().map(|&(name, mib)| part(name, 0, mib * MIB, Kind::CardMapped, Cpu::Anywhere)).collect()
    }
}

fn heap(one_heap: bool) -> Vec<Part> {
    let views = ("graphics heap, views", HEAP_ROOM.0, VIEWS_LEN);
    let heap = ("graphics heap", HEAP_AT, HEAP_LEN);
    if one_heap {
        return vec![Part { at: HEAP_GRID, len: (HEAP_AT + HEAP_LEN - HEAP_GRID).next_multiple_of(2 * MIB), kind: Kind::CardMapped, cpu: Cpu::Anywhere, buffers: vec![views, heap] }];
    }
    vec![
        Part { at: HEAP_AT - LEAD, len: LEAD + HEAP_LEN, kind: Kind::CardMapped, cpu: Cpu::Anywhere, buffers: vec![heap] },
        Part { at: views.1, len: views.2, kind: Kind::Card, cpu: Cpu::No, buffers: vec![views] },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_gpu_abi::{address_map as map, graphics_heap as heap};

    const ALL: [Mix; 3] = [Mix::Start { small: false }, Mix::Start { small: true }, Mix::Stress];

    fn mib(parts: &[Part]) -> u64 {
        parts.iter().map(|p| p.len).sum::<u64>() >> 20
    }

    #[test]
    fn the_sizes_are_the_engines() {
        assert_eq!((HEAP_ROOM.0, VIEWS_LEN, HEAP_AT, HEAP_LEN, LEAD), (heap::HELD.at, heap::HELD.len, heap::CARD.at, heap::CARD_BYTES, heap::LEAD));
        assert_eq!((PIECES_AT, POOL_LEN), (map::PIECES.at, map::ALIAS_POOL.len));
        // Private to the engine, so read in its source.
        const AREAS: &str = include_str!("../../../../../crates/vesuvite-gpu/src/areas.rs");
        const BOOK: &str = include_str!("../../../../../crates/vesuvite-gpu/src/areas/book.rs");
        const CARD: &str = include_str!("../../../../../crates/vesuvite-gpu/src/cardmem.rs");
        const BLOCKS: &str = include_str!("../../../../../crates/vesuvite-gpu-vk/src/memory/mapped.rs");
        for (source, line) in [
            (include_str!("../../../../../crates/vesuvite-gpu/src/listmem.rs"), "const SEGMENT: usize = 16 << 20;"),
            (BOOK, "const UNIT: u64 = 64 << 20;"),
            (BOOK, "const STEP: u64 = 16 << 20;"),
            (AREAS, "const MAPPED_AT_START: u64 = 4;"),
            (AREAS, "const CARD_AT_START: u64 = 6;"),
            (AREAS, "const STEP_ON_SMALL: u64 = STEP;"),
            (AREAS, "const MAPPED_ON_SMALL: u64 = 6;"),
            (include_str!("../../../../../crates/vesuvite-gpu/src/pieces.rs"), "const LARGE: u64 = 256 << 20;"),
            (include_str!("../../../../../crates/vesuvite-gpu/src/pieces/buffers.rs"), "const STEP: u64 = 128 << 20;"),
            (CARD, "const SMALL_BELOW: u64 = 14 << 30;"),
            (CARD, "const BIG_WAY_NEEDS: u64 = (123 << 30) / 10;"),
            (BLOCKS, "Self::Tables => 72 * MIB,"),
            (BLOCKS, "Self::Directory => 16 * MIB,"),
            (BLOCKS, "Self::Upload => 208 * MIB,"),
            (BLOCKS, "Self::Answers => 8 * MIB,"),
            (BLOCKS, "Self::Windows => 16 * MIB,"),
        ] {
            assert!(source.contains(line), "{line}");
        }
    }

    #[test]
    fn every_part_lies_in_its_window_and_beside_the_others() {
        let windows = [heap::TitleRange { at: HEAP_GRID, len: 1 << 29 }, map::PIECES, map::BUFFER_AREAS, map::LIST_MEMORY];
        for (mix, one_heap) in ALL.into_iter().flat_map(|mix| [(mix, false), (mix, true)]) {
            let all = mix.parts(one_heap);
            for part in &all {
                assert!(windows.iter().any(|w| w.holds(part.at, part.len)), "{part:x?}");
                assert!(part.buffers.iter().all(|&(_, at, len)| part.at <= at && at + len <= part.at + part.len), "{part:x?}");
            }
            let mut buffers: Vec<_> = all.iter().flat_map(|p| &p.buffers).collect();
            buffers.sort_by_key(|b| b.1);
            assert!(buffers.windows(2).all(|two| two[0].1 + two[0].2 <= two[1].1));
        }
    }

    #[test]
    fn a_small_card_has_six_small_areas_and_none_of_the_cards_alone() {
        let areas = |mix: Mix| mix.parts(true).into_iter().filter(|p| p.buffers[0].0.starts_with("buffer area")).map(|p| (p.len >> 20, p.cpu)).collect::<Vec<_>>();
        assert_eq!(areas(Mix::Start { small: true }), [(16, Cpu::Title); 6]);
        let big = [[(64, Cpu::Title); 4].as_slice(), &[(64, Cpu::No); 6]].concat();
        assert_eq!(areas(Mix::Start { small: false }), big);
        assert_eq!(areas(Mix::Stress), big);
        assert_eq!(ALL.map(Mix::has_pool), [true, false, false]);
    }

    #[test]
    fn the_sums_are_known() {
        assert_eq!(ALL.map(|mix| mib(&mix.parts(true))), [230 + 64 + 640 + 256, 230 + 64 + 96 + 256, 230 + 64 + 640 + 1024 + 128]);
        assert_eq!(ALL.map(|mix| mib(&mix.blocks())), [320, 320, 0]);
        assert_eq!((heap(true)[0].len, heap(false)[0].len), (230 * MIB, 217 * MIB + LEAD));
    }
}

use vesuvite_gpu::address_map::{ALIAS_POOL, BUFFER_AREAS, BUFFER_HEAP, LIST_MEMORY, PIECES, STREAMED};
use vesuvite_gpu::graphics_heap::{ROOM, TitleRange};
use vesuvite_gpu::regions::shaders_reach;

use super::*;

const GIB: usize = 1 << 30;

/// The title's requests with no address, in its order: size, kind, XMem flags, protection (a run under Linux, 30 Dec 2026).
const ASKED: [(usize, u32, u64, u32); 7] = [
    (0x6_0000_0000, 0x2040_2000, 0x21, 0x4),
    (0x6_0000_0000, 0x2040_2000, 0x3, 0x801),
    (0x4940_0000, 0x2000_3000, 0x183, 0x2_2004),
    (BUFFER_HEAP.len as usize, 0x2000_3000, 0x283, 0x2404),
    (0x2330_0000, 0x2000_3000, 0x183, 0x2_2004),
    (0x2540_0000, 0x2000_3000, 0x183, 0x2_2004),
    (0xB90_0000, 0x4_2000, 0x7, 0x1),
];

/// Plays the start of a run: our ranges, the cushion, what lies in the way at `taken`, then the title's requests. Where they lie.
fn play(taken: &[(usize, usize)]) -> Vec<TitleRange> {
    let kept = [STREAMED, PIECES, LIST_MEMORY];
    for range in kept {
        // SAFETY: reserves addresses alone.
        assert_eq!(unsafe { VirtualAlloc(range.at as *const c_void, range.len as usize, MEM_RESERVE, PAGE_NOACCESS) } as u64, range.at);
    }
    reserve_graphics_heap().unwrap();
    reserve_alias_pool().unwrap();
    reserve_buffer_areas().unwrap();
    reserve_buffer_heap().unwrap();
    for &(at, len) in taken {
        // SAFETY: as above.
        assert_eq!(unsafe { VirtualAlloc(at as *const c_void, len, MEM_RESERVE, PAGE_NOACCESS) } as usize, at);
    }
    reserve_low4g_cushion();
    let cushion = LOW4G_CUSHION.lock().unwrap().expect("a cushion below 4 GiB");
    let mut ours = vec![TitleRange { at: cushion as u64, len: 256 << 20 }, ALIAS_POOL, BUFFER_AREAS];
    ours.extend(kept);
    ours.extend(taken.iter().map(|&(at, len)| TitleRange { at: at as u64, len: len as u64 }));
    let given: Vec<TitleRange> = ASKED
        .iter()
        .map(|&(size, kind, flags, protect)| {
            let at = XMemVirtualAlloc(std::ptr::null_mut(), size, kind, flags, protect) as u64;
            println!("{size:#x} {flags:#x}: {at:#x}");
            assert_ne!(at, 0);
            // The buffer heap's end is the areas', which are ours.
            let len = if (kind, flags, protect) == (0x2000_3000, 0x283, 0x2404) { BUFFER_HEAP.len - BUFFER_AREAS.len } else { size as u64 };
            if let Some(reach) = shaders_reach(kind, flags, protect) {
                assert!(at + len <= reach, "{at:#x}+{len:#x}: shaders do not reach it");
            }
            TitleRange { at, len }
        })
        .collect();
    assert_eq!((given[3].at, given[6].at), (BUFFER_HEAP.at, ROOM.at), "those with a place of their own");
    let mut all = ours;
    all.extend(&given);
    all.sort_by_key(|range| range.at);
    assert!(all.windows(2).all(|two| two[0].end() <= two[1].at), "nothing is handed out twice: {all:x?}");
    given
}

fn alone(name: &str) -> bool {
    const CHILD: &str = "VSV_TEST_LOWEST";
    if std::env::var_os(CHILD).is_some() {
        return true;
    }
    let path = format!("{}::{name}", module_path!().split_once("::").unwrap().1);
    let out = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", &path, "--nocapture"]).env(CHILD, "1").output().unwrap();
    let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    println!("{said}");
    assert!(out.status.success() && said.contains("1 passed"), "{said}");
    false
}

#[test]
fn the_titles_requests_lie_where_shaders_reach() {
    if alone("the_titles_requests_lie_where_shaders_reach") {
        let given = play(&[]);
        assert!(given[..3].iter().chain(&given[4..6]).all(|range| range.end() <= STREAMED.at), "in front of our ranges, as under Linux: {given:x?}");
    }
}

#[test]
fn they_do_so_with_low_addresses_taken() {
    if alone("they_do_so_with_low_addresses_taken") {
        // No room for the two of 24 GiB in front of our ranges, and none for the heaps but between these.
        let taken: Vec<(usize, usize)> = (4..64).filter(|gib| gib % 2 == 0).map(|gib| (gib * GIB + (512 << 20), 64 << 20)).collect();
        play(&taken);
    }
}

#[test]
fn the_lowest_place_is_free_long_enough_aligned_and_ends_within_the_bound() {
    // Taken to 0x10_0000, free to 0x38_0000, taken to 0x40_0000, free behind.
    let query = |at: usize| {
        let (base_address, end, state) = [(0, 0x10_0000, MEM_RESERVE), (0x10_0000, 0x38_0000, MEM_FREE), (0x38_0000, 0x40_0000, MEM_COMMIT), (0x40_0000, 0x1000_0000, MEM_FREE)].into_iter().find(|part| at < part.1)?;
        Some(RegionInfo { base_address, region_size: end - base_address, state, ..Default::default() })
    };
    let place = |last, size, alignment| free_place(0, last, size, alignment, query);
    assert_eq!(place(usize::MAX - 1, 0x28_0000, GRANULE), Some(0x10_0000));
    assert_eq!(place(usize::MAX - 1, 0x20_0000, STEP), Some(0x40_0000), "2 MiB from 0x20_0000 on are not free");
    assert_eq!(place(0x5f_ffff, 0x20_0000, STEP), Some(0x40_0000), "its last byte is the bound");
    assert_eq!(place(0x5f_fffe, 0x20_0000, STEP), None);
    assert_eq!(place(usize::MAX - 1, 0x2000_0000, GRANULE), None, "nowhere");
}

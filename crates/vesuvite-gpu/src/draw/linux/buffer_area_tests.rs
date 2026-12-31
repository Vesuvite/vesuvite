//! Title buffers in areas of card memory at their own addresses (`crate::areas`), from the title's calls to the binds.

use vesuvite_gpu_abi::address_map::BUFFER_AREAS;
use vesuvite_gpu_abi::{BufferId, CmdListHandle};

use super::tests::{AREAS, MockDrawBackend};
use super::*;
use crate::{areas, wcdemand, wcheap};

const UNIT: u64 = 64 << 20;
const ALLOCATOR: usize = 0x14_71C2_808;
/// Bind flags: a constant buffer, one shaders write; mem_flags: CPU kind 1, and with the mark that the CPU reads it back.
const CONSTANTS: u16 = 4;
const UNORDERED: u16 = 0x88;
const WRITTEN: u16 = 1;
const READ_BACK: u16 = 1 | 2 << 3;
/// CPU kinds 2 and 3: the title's coherent memory.
const COHERENT: [u16; 2] = [2, 3];

/// What the title's creation of a buffer asks the heap: the address, if an area answers.
fn create(bind: u16, mem_flags: u16, data: bool, size: u64) -> Option<u64> {
    wcheap::creating(bind, mem_flags, true, data);
    let at = areas::allocate(size, 16);
    wcheap::create_ended(true);
    at
}

fn open(small: bool, test: &str) -> bool {
    let child = crate::test_child::run_in_isolated_child_with("VSV_TEST_AREAS", &format!("draw::linux::buffer_area_tests::{test}"), |command| {
        command.env("VSV_ALIAS_SHARE", if small { "1" } else { "0" });
    });
    if child {
        let mut backend = MockDrawBackend::new();
        backend.makes_fixed = true;
        backend.makes_buffers = true;
        crate::backend::install_backend(Box::new(backend));
        wcdemand::arm(ALLOCATOR);
        assert_eq!(areas::to_cut(ALLOCATOR), None, "no areas yet");
        let said = areas::at_start().unwrap();
        let sizes = if small { "96 MiB mapped, 0 MiB card-only" } else { "256 MiB mapped, 384 MiB card-only" };
        assert!(said.contains(sizes) && said.contains("refused 0"), "{said}");
        assert_eq!(areas::to_cut(ALLOCATOR + 8), None, "another allocator of the class");
        assert_eq!(areas::to_cut(ALLOCATOR), Some((BUFFER_AREAS.len, 2 << 20)));
        areas::cut(BUFFER_AREAS.at);
    }
    child
}

#[test]
fn a_buffer_the_cpu_writes_is_bound_where_the_title_wrote_it_and_nothing_is_sent() {
    if !open(false, "a_buffer_the_cpu_writes_is_bound_where_the_title_wrote_it_and_nothing_is_sent") {
        return;
    }
    let first = create(CONSTANTS, WRITTEN, true, 300).expect("an area");
    let second = create(CONSTANTS, WRITTEN, false, 300).expect("an area");
    assert_eq!((first, second), (BUFFER_AREAS.at, BUFFER_AREAS.at + 768));
    for at in [first, second] {
        // As the title does: a lock, its stores, the unlock.
        let lock = wcheap::Lock { ptr: at as usize, size: 300, mode: 2, resource: None };
        wcheap::locked(lock);
        // SAFETY: the buffer's bytes, in the test's mapping.
        unsafe { std::ptr::write_bytes(at as *mut u8, 0x3C, 300) };
        wcheap::unlocking(lock);
        let copy = crate::shadow::find(at, 256).expect("the area's");
        assert_eq!((copy.buffer, copy.offset(at), copy.gpu(at)), (BufferId::from_parts(AREAS, 1), at - BUFFER_AREAS.at, at));
        assert!(copy.at_title_address() && !copy.uploaded() && !copy.only_the_card_has_it());
        assert!(!crate::bufobj::meets(at as usize, 300) && !crate::regions::touches_taken(at as usize, 300), "no object, no watch, nothing the submission asks about");
    }
    assert!(!crate::shadow::owned_sends_waiting());

    let list = HostList::new(CmdListHandle::from_parts(0x1c1, 1));
    let mut state = State::default();
    state.set_view(true, 0, second, 256);
    let zero = BdaBuffer { addr: 0x5A5A_0000, size_bytes: 64, _pad: 0 };
    let got = state.resolve_root_desc(&list, true, RootDescKind::Cbv, 0, true, false, zero).expect("resolved");
    assert_eq!((got.addr, u64::from(got.size_bytes)), (second, UNIT - 768));

    // A read past its title buffer, padding included, is counted, and apart from it one where no title buffer lies; one that fills its own is not.
    let counts = || crate::fixed::past_end::AREAS.counts();
    let before = counts();
    let _ = crate::shadow::find(second, 512);
    assert_eq!(counts(), before);
    let _ = crate::shadow::find(second, 516);
    let _ = crate::shadow::find(second + 512, 4);
    let bound = |size| crate::fixed::past_end::root_view(second, size, false, ("ab", 1, 0), || "a shader".to_owned());
    bound(512);
    bound(513);
    assert_eq!(counts(), [before[0] + 2, before[1] + 1, before[2] + 1, before[3] + 1]);
    crate::fixed::past_end::root_view(second + 512, 4, false, ("ab", 1, 0), || "a shader".to_owned());
    assert_eq!(counts(), [before[0] + 3, before[1] + 1, before[2] + 1, before[3] + 2]);

    // The layer's own read streams, and is counted.
    let before = vesuvite_core::wc::reads();
    let mut bytes = [0u8; 300];
    assert!(crate::host::read_into(second as *const u8, &mut bytes) && bytes == [0x3C; 300]);
    assert_eq!(vesuvite_core::wc::reads(), [before[0] + 1, before[1] + 300]);

    assert_eq!((areas::size_of(first), areas::size_of(first + 4), areas::size_of(BUFFER_AREAS.at - 1)), (Some(300), Some(0), None));
    assert_eq!((areas::left_in_title_buffer(second + 100), areas::left_in_title_buffer(second + 512)), (Some(Some(200)), Some(None)));
    assert!(areas::freed(first) && areas::size_of(first) == Some(0) && !areas::freed(BUFFER_AREAS.at - 256));
}

#[test]
fn the_creation_says_the_kind_and_a_buffer_it_does_not_say_stays_where_it_was() {
    if !open(false, "the_creation_says_the_kind_and_a_buffer_it_does_not_say_stays_where_it_was") {
        return;
    }
    let unit = |at: Option<u64>| at.map(|at| (at - BUFFER_AREAS.at) / UNIT);
    assert_eq!(unit(create(CONSTANTS, WRITTEN, true, 64)), Some(0));
    assert_eq!(unit(create(UNORDERED, WRITTEN, true, 64)), Some(1), "data and a card's writes: mapped, apart from what the card only reads");
    assert_eq!(unit(create(UNORDERED, 0, false, 64)), Some(BUFFER_AREAS.len / UNIT / 3), "the card alone: the first card-only area");
    assert_eq!(create(UNORDERED, READ_BACK, false, 64), None);
    assert_eq!(create(CONSTANTS, READ_BACK, false, 64), None);
    assert_eq!(create(0, WRITTEN | 0x980, false, 64), None, "a texture");
    assert_eq!(areas::allocate(64, 16), None, "no creation under way: a render target");
    wcheap::creating(CONSTANTS, WRITTEN, false, false);
    assert_eq!(areas::allocate(64, 16), None, "memory of the caller's");
    wcheap::create_ended(true);

    wcheap::ring_filling(true);
    assert_eq!(unit(create(CONSTANTS, WRITTEN, false, 64)), Some(0));
    assert_eq!(create(UNORDERED, WRITTEN, false, 64), None, "a ring nobody has looked at");
    wcheap::taken_rings_making(true);
    assert_eq!(unit(create(UNORDERED, WRITTEN, false, 64)), Some(1), "one the CPU writes too");
    wcheap::taken_rings_making(false);
    wcheap::object_rings_making(true);
    assert_eq!(unit(create(0x108, WRITTEN, false, 64)), Some(0), "one the card only reads, whatever its bind says");
    wcheap::object_rings_making(false);
    wcheap::ring_filling(false);
}

#[test]
fn coherent_memory_the_card_only_reads_moves_to_the_areas_and_its_writes_go_up_in_order() {
    if !open(false, "coherent_memory_the_card_only_reads_moves_to_the_areas_and_its_writes_go_up_in_order") {
        return;
    }
    let unit = |at: u64| (at - BUFFER_AREAS.at) / UNIT;
    // What the title's creation goes on with, and where it then allocates.
    let asked = |bind: u16, mem_flags: u16, data: bool| {
        let flags = wcheap::creating(bind, mem_flags, true, data);
        let at = (flags & 3 <= 1).then(|| areas::allocate(5000, 16)).flatten();
        wcheap::create_ended(true);
        (flags, at)
    };
    for kind in COHERENT {
        assert_eq!(asked(UNORDERED, kind, false), (kind, None), "the card writes it");
        assert_eq!(asked(CONSTANTS, kind | 2 << 3, false), (kind | 2 << 3, None), "the title reads it back");
        assert_eq!(asked(0, kind | 0x980, false), (kind | 0x980, None), "a texture");
        assert_eq!(wcheap::creating(CONSTANTS, kind, false, false), kind, "memory of the caller's");
        wcheap::create_ended(true);
        wcheap::ring_filling(true);
        let (flags, at) = asked(CONSTANTS, 0x1680 | kind, false);
        assert_eq!((flags, at.map(unit)), (0x1681, Some(0)), "a ring's member is written where the card reads it");
        wcheap::ring_filling(false);
    }
    assert_eq!(asked(CONSTANTS, WRITTEN, false).0, WRITTEN);
    let (flags, at) = asked(CONSTANTS, 0x1682, false);
    let at = at.expect("an area");
    assert_eq!((flags, unit(at)), (0x1681, 8), "card-only");

    let copy = crate::shadow::find(at, 256).expect("the area's");
    assert_eq!((copy.gpu(at), copy.at_title_address()), (at, true));
    assert!(!crate::bufobj::meets(at as usize, 5000), "no object, no watch");
    let lock = wcheap::Lock { ptr: at as usize, size: 5000, mode: 2, resource: None };
    let mut turns = Vec::new();
    for turn in 1..=2u8 {
        // Two submissions of one frame, a write before each.
        assert!(areas::opened_for_lock(at));
        wcheap::locked(lock);
        // SAFETY: opened for the title's store.
        unsafe { ((at + 4999) as *mut u8).write_volatile(turn) };
        wcheap::unlocking(lock);
        areas::send_written();
        assert!(crate::shadow::owned_sends_waiting());
        let sends = crate::shadow::owned_sends(u64::from(turn));
        assert_eq!(sends.iter().map(|s| (s.copy.buffer, s.dst_offset, s.len)).collect::<Vec<_>>(), [(copy.buffer, at - copy.span().0, 5000)]);
        turns.extend(sends);
    }
    let up: Vec<u8> = turns.iter().map(|s| {
        let from = crate::backend::backend().unwrap().buffer_mapped_ptr(s.upload.id()).expect("upload memory");
        // SAFETY: the send's bytes in the upload memory, held by it.
        unsafe { from.cast::<u8>().add(s.offset as usize + 4999).read_volatile() }
    }).collect();
    assert_eq!(up, [1, 2], "each submission has the bytes of its turn");

    // The layer reads the title's bytes where they lie, and streams nothing.
    let before = vesuvite_core::wc::reads();
    let mut last = [0u8; 1];
    assert!(crate::host::read_into((at + 4999) as *const u8, &mut last) && last == [2] && !crate::fixed::refuse_cpu(at, 5000, "the test"));
    assert_eq!(vesuvite_core::wc::reads(), before);
    assert!(areas::freed(at));
    assert!(!areas::cpu_reads(at, 5000));
}

#[test]
fn a_lock_on_a_card_only_buffer_is_opened_and_its_release_needs_no_registration() {
    if !open(false, "a_lock_on_a_card_only_buffer_is_opened_and_its_release_needs_no_registration") {
        return;
    }
    let at = create(UNORDERED, 0, false, 9000).expect("an area");
    let copy = crate::shadow::find(at, 256).expect("the area's");
    assert!(copy.only_the_card_has_it() && crate::fixed::refuse_cpu(at, 4, "the test"));
    let mut bytes = [0u8; 4];
    assert!(!crate::host::read_into(at as *const u8, &mut bytes), "the layer does not read it, and opens nothing");
    assert!(areas::opened_for_lock(at) && !areas::opened_for_lock(at - UNIT));
    // SAFETY: opened for the title's store.
    unsafe { ((at + 8999) as *mut u8).write_volatile(1) };
    assert!(areas::freed(at));
    crate::frame::reap();
    let again = create(UNORDERED, 0, false, 4096).expect("an area");
    assert_eq!(again, at, "nothing runs: its ticket is reached at once");
    let zeros = areas::take_zeros();
    assert_eq!(zeros.len(), 1);
    assert_eq!((zeros[0].buffer, zeros[0].base, &zeros[0].ranges[..]), (Some(BufferId::from_parts(AREAS + 8, 1)), at, &[(0, 4096)][..]));
    zeros[0].dropped();
    assert_eq!(areas::take_zeros()[0].ranges, [(0, 4096)], "a submission that never ran leaves them for the next");
    assert!(areas::take_zeros().is_empty());
}

#[test]
fn a_card_with_little_memory_maps_no_more_than_the_first_third_and_the_rest_lies_in_ram() {
    if !open(true, "a_card_with_little_memory_maps_no_more_than_the_first_third_and_the_rest_lies_in_ram") {
        return;
    }
    const STEP: u64 = 16 << 20;
    const THIRD: u64 = BUFFER_AREAS.len / 3;
    let held = |at: u64| (at - BUFFER_AREAS.at, vesuvite_core::wc::holds(at as usize));
    assert_eq!(held(create(CONSTANTS, WRITTEN, false, 300).expect("an area")), (0, true));
    // Side by side, so that each has the others behind it.
    assert_eq!(held(create(UNORDERED, WRITTEN, true, 300).expect("an area")), (STEP, true));
    // Six of 16 MiB were made at the start: these get areas of their own size, one behind the other, until the addresses for mapped memory are used up.
    let given: Vec<u64> = (0..32).map(|_| create(CONSTANTS, WRITTEN, false, UNIT / 2).expect("an area")).take_while(|&at| held(at).1).collect();
    assert!(given.len() > 6 && given.iter().all(|&at| held(at).0 + UNIT / 2 <= THIRD), "{given:x?}");
    let more = create(CONSTANTS, WRITTEN, false, UNIT / 2).expect("an area in RAM");
    assert!(held(more).0 >= THIRD && !held(more).1, "an ordinary load is right there");
    let copy = crate::shadow::find(more, 256).expect("the area's");
    assert_eq!((copy.buffer, copy.gpu(more)), (BufferId::from_parts(AREAS + ((more - BUFFER_AREAS.at) / UNIT) as u32, 1), more));
    let (alone, mapped) = held(create(UNORDERED, 0, false, 300).expect("a card-only area"));
    assert!(alone >= THIRD && !mapped);
}

/// As on Windows: as many areas as otherwise, named in the start's line, and no mapped card memory is asked for, which would be refused and counted.
#[test]
fn where_the_driver_maps_nothing_the_start_makes_its_areas_and_list_memory_in_ram_and_nothing_is_refused() {
    for (small, value, sizes) in [(false, "0", "0 MiB mapped, 256 MiB in RAM, 384 MiB card-only"), (true, "1", "0 MiB mapped, 96 MiB in RAM, 0 MiB card-only")] {
        const WAY: &str = "VSV_TEST_AREAS_IN_RAM_SMALL";
        let own = "draw::linux::buffer_area_tests::where_the_driver_maps_nothing_the_start_makes_its_areas_and_list_memory_in_ram_and_nothing_is_refused";
        let child = crate::test_child::run_in_isolated_child_with("VSV_TEST_AREAS_IN_RAM", own, |command| {
            command.env("VSV_ALIAS_SHARE", value).env(WAY, value);
        });
        if !child || std::env::var(WAY).as_deref() != Ok(value) {
            continue;
        }
        let mut backend = MockDrawBackend::new();
        (backend.makes_fixed, backend.makes_buffers, backend.ram_alone) = (true, true, true);
        crate::backend::install_backend(Box::new(backend));
        let said = areas::at_start().unwrap();
        assert!(said.contains(sizes) && said.contains("refused 0"), "small {small}: {said}");
        let bad: Vec<_> = vesuvite_core::faults::snapshot().into_iter().filter(|row| matches!(row.subsystem, "gpu.fixed" | "gpu.areas") && row.count > 0).map(|row| (row.name, row.count)).collect();
        assert!(bad.is_empty(), "{bad:?}");
        let at = create(CONSTANTS, WRITTEN, false, 300).expect("an area");
        assert!(at >= BUFFER_AREAS.at + BUFFER_AREAS.len / 3 && !vesuvite_core::wc::holds(at as usize), "RAM, where an ordinary load is right");
    }
}

/// The start asks for each in its real size, and ends by the first that fails, in the words of that range.
#[test]
fn ram_for_a_piece_that_cannot_be_had_is_named() {
    let own = "draw::linux::buffer_area_tests::ram_for_a_piece_that_cannot_be_had_is_named";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_PIECE_IN_RAM", own, |_| ()) {
        return;
    }
    let mut backend = MockDrawBackend::new();
    (backend.makes_fixed, backend.ram_alone, backend.room) = (true, true, (usize::MAX.into(), false));
    crate::backend::install_backend(Box::new(backend));
    let why = crate::pieces::ram_can_be_had().unwrap_err();
    assert!(why.starts_with("128 MiB of RAM for the title's geometry pieces at 0x1600000000") && why.contains("mock"), "{why}");
}

#[test]
fn a_heap_that_gives_up_other_bytes_ends_the_process() {
    const CHILD: &str = "VSV_TEST_AREAS_CUT";
    if std::env::var_os(CHILD).is_some() {
        areas::cut(BUFFER_AREAS.at + (2 << 20));
        unreachable!("the process ended");
    }
    let test = "draw::linux::buffer_area_tests::a_heap_that_gives_up_other_bytes_ends_the_process";
    let out = std::process::Command::new("timeout")
        .args(["-k", "5", "60"])
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{said}");
    assert!(said.contains("gave up its end at 0x1d90200000") && said.contains("the areas lie at 0x1d90000000") && said.contains("stopping"), "{said}");
}

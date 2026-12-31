//! The fed graphics heap's copy (`Shadow::fed_copy`) over the buffer a backend made at start.

use vesuvite_gpu_abi::{BufferId, GraphicsHeap, HeapId, graphics_heap::FED};

use super::tests::{DESTROYED, MockDrawBackend};
use crate::shadow::Shadow;

fn destroyed(raw: u64) -> bool {
    DESTROYED.lock().unwrap().contains(&raw)
}

#[test]
fn the_feds_copy_is_the_backends_buffer_and_dropping_it_leaves_that_alive() {
    if !crate::test_child::run_in_isolated_child_with(
        "VSV_TEST_FED_COPY",
        "draw::linux::fed_heap_tests::the_feds_copy_is_the_backends_buffer_and_dropping_it_leaves_that_alive",
        |_| (),
    ) {
        return;
    }
    let heap = GraphicsHeap { memory: HeapId::from_parts(7, 1), buffer: BufferId::from_parts(8, 1), card: FED.at, held: true, front: None, cpu: None };
    let mut backend = MockDrawBackend::new();
    backend.heap = Some(heap);
    crate::backend::install_backend(Box::new(backend));

    let error = Shadow::fed_copy(0x2cb1_0000, FED.len).err().expect("another first byte");
    assert!(error.contains("0x2cb10000+0xae00000") && error.contains("0x20b10000+0xae00000"), "{error}");
    assert!(Shadow::fed_copy(FED.at, FED.len + 1).is_err(), "longer than the title's buffer can be");

    let copy = Shadow::fed_copy(FED.at, FED.len).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((copy.buffer, copy.gpu(FED.at + 0x1234), copy.offset(FED.at + 0x1234)), (heap.buffer, FED.at + 0x1234, 0x1234));
    let (grid, at, _) = copy.on_element(FED.at + 4, 12).expect("a buffer on the elements of a 12-byte view");
    assert!(grid != heap.buffer && at % 12 == 0);
    drop(copy);
    crate::frame::reap();
    assert!(destroyed(grid.raw()), "what the copy made goes with it");
    assert!(!destroyed(heap.buffer.raw()) && !destroyed(heap.memory.raw()), "the heap stays the backend's");
}

/// The heap's memory begins with the view pool where one memory holds both.
#[test]
fn views_off_the_elements_go_by_where_the_backend_says_the_heap_begins() {
    let Ok(case) = std::env::var("VSV_TEST_HEAP_LEAD") else {
        for case in ["0x20000", "0xb10000", "0x10000", "0xb11000"] {
            let done = std::process::Command::new("timeout")
                .args(["-k", "5", "60"])
                .arg(std::env::current_exe().unwrap())
                .args(["--exact", "draw::linux::fed_heap_tests::views_off_the_elements_go_by_where_the_backend_says_the_heap_begins", "--nocapture"])
                .env("VSV_TEST_HEAP_LEAD", case)
                .output()
                .unwrap();
            let said = format!("{}{}", String::from_utf8_lossy(&done.stdout), String::from_utf8_lossy(&done.stderr));
            assert!(done.status.success() && said.contains("1 passed"), "{case}: {said}");
        }
        return;
    };
    const LINE: u64 = 1 << 16;
    let lead = u64::from_str_radix(&case[2..], 16).unwrap();
    let mut backend = MockDrawBackend::new();
    backend.heap = Some(GraphicsHeap { memory: HeapId::from_parts(7, 1), buffer: BufferId::from_parts(8, 1), card: FED.at, held: true, front: None, cpu: None });
    backend.lead = Some(lead);
    crate::backend::install_backend(Box::new(backend));
    let copy = Shadow::fed_copy(FED.at, FED.len);
    if lead < 2 * LINE || lead % LINE != 0 {
        let why = copy.err().expect("no two whole lines below the heap");
        assert!(why.contains(&format!("begins {lead:#x} bytes into its memory")), "{why}");
        return;
    }
    let copy = copy.unwrap_or_else(|e| panic!("{e}"));
    // The view's offset in the heap, off its elements, and the line its buffer begins on, from the heap's own.
    for (offset, line) in [(4, -2), (8, -1), (LINE + 4, -1), (LINE, 1), (5 * LINE, 2), (5 * LINE + 8, 1)] {
        let Some((grid, at, bytes)) = copy.on_element(FED.at + offset, 12) else { panic!("{offset:#x}: no buffer") };
        // The mock's buffers are numbered by the line of the memory they begin on.
        let begins = (u64::from(grid.index()) - 0x9000) * LINE;
        assert_eq!(begins + at, lead + offset, "{offset:#x}: other bytes of the memory");
        assert!(at % 12 == 0 && begins + bytes == lead + FED.len, "{offset:#x}");
        assert_eq!(begins as i64 - lead as i64, line * LINE as i64, "{offset:#x}");
    }
}

/// Runs `case` of [`a_heap_that_cannot_be_fed_ends_the_process`] in a process of its own: its exit code and what it said.
fn ends(case: &str) -> (Option<i32>, String) {
    let out = std::process::Command::new("timeout")
        .args(["-k", "5", "60"])
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", "draw::linux::fed_heap_tests::a_heap_that_cannot_be_fed_ends_the_process", "--nocapture"])
        .env("VSV_TEST_FED_STOP", case)
        .output()
        .unwrap();
    (out.status.code(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

/// A buffer of the heap is asked for, as the first list that uses it does before it can be sent: the process ends there, with no copy made.
#[test]
fn a_heap_that_cannot_be_fed_ends_the_process() {
    let Ok(case) = std::env::var("VSV_TEST_FED_STOP") else {
        for (case, why) in [
            ("elsewhere", "not in 0x20010000..0x2c010000"),
            ("no hooks", "hooks"),
            ("not shown", "views do not show"),
            ("in no buffer", "views do not show"),
            ("promised", "after shaders were told there is none"),
            ("no element buffer", "no buffer for 12-byte elements at 0x20b10004"),
        ] {
            let (code, said) = ends(case);
            assert_eq!(code, Some(1), "{case}: {said}");
            assert!(said.contains("stopping") && said.contains(why), "{case}: {said}");
            assert!(!said.contains("a copy was made"), "{case}: {said}");
        }
        return;
    };
    let heap = GraphicsHeap { memory: HeapId::from_parts(7, 1), buffer: BufferId::from_parts(8, 1), card: FED.at, held: true, front: None, cpu: None };
    let mut backend = MockDrawBackend::new();
    backend.heap = Some(heap);
    backend.refuses_placed = case == "no element buffer";
    crate::backend::install_backend(Box::new(backend));
    if case != "no hooks" {
        crate::heapfeed::hooked();
    }
    let at = if case == "elsewhere" { 0x2cb1_0000 } else { FED.at };
    crate::regions::reserved(at as usize, FED.len as usize, 0x2040_6000, 0x27, 0x8404, true);
    if case == "no element buffer" {
        Shadow::fed_copy(FED.at, FED.len).unwrap_or_else(|e| panic!("{e}")).on_element(FED.at + 4, 12);
    }
    // Questions end nothing.
    assert!(crate::shadow::page_uses_shadow(at + 0x1_0000, 0x1_0000));
    assert!(!crate::fixed::title_addresses_are_card_addresses(), "not fed");
    if case == "promised" {
        crate::fixed::promise_and_refuse_for_test();
    }
    if case != "in no buffer" {
        crate::shadow::register(0x5401, at, FED.len);
    }
    let copy = crate::shadow::find(at + 0x100, 256);
    println!("a copy was made: {}", copy.is_some());
}

/// Which asks outside every known title buffer the fed heap answers for.
#[test]
fn the_fed_heap_answers_for_all_of_its_own_addresses() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_HEAP_ASK", "draw::linux::fed_heap_tests::the_fed_heap_answers_for_all_of_its_own_addresses", |_| ()) {
        return;
    }
    use crate::shadow::heap_ask;
    assert_eq!(heap_ask(FED.at + 16, FED.at + 64), None, "the title has no heap yet");
    crate::regions::reserved(vesuvite_gpu_abi::graphics_heap::HELD.at as usize, 11 << 20, 0x2040_6000, 0x27, 0x1004, true);
    crate::regions::reserved(FED.at as usize, FED.len as usize, 0x2040_6000, 0x27, 0x8404, true);
    assert_eq!(heap_ask(FED.at + 16, FED.at + 64), Some(48));
    assert_eq!(heap_ask(FED.end() - 4, FED.end() + 60), Some(4), "one that runs past the end, up to it");
    assert_eq!(heap_ask(FED.at - 4, FED.at + 4), None, "one that begins in the part with no card memory");
    assert_eq!(heap_ask(FED.end(), FED.end() + 4), None);
}

/// The title's graphics heap in its memory, fed in the card's, which the CPU has mapped where this says; a list has asked for it.
fn titles_heap() -> usize {
    let [_title, card] = [FED.at, 0].map(|at| crate::test_pages::map(at, FED.len as usize, crate::test_pages::Access::Write) as usize);
    let mut backend = MockDrawBackend::new();
    backend.makes_buffers = true;
    backend.heap = Some(GraphicsHeap { memory: HeapId::from_parts(7, 1), buffer: BufferId::from_parts(8, 1), card: FED.at, held: true, front: None, cpu: std::num::NonZeroUsize::new(card) });
    crate::backend::install_backend(Box::new(backend));
    crate::heapfeed::hooked();
    let at = FED.at as usize;
    crate::titleviews::title_memory_view(at, FED.len as usize, 1, 0);
    crate::regions::reserved(at, FED.len as usize, 0x2040_6000, 0x27, 0x8404, true);
    crate::shadow::register(0x5401, FED.at, FED.len);
    assert!(crate::shadow::find(FED.at + 0x100, 256).is_some(), "a list uses the heap");
    card
}

/// A list that picks by index through records holds nothing of a view at the title's own address, and what the title wrote there a moment ago goes up with the list's submission all the same: the bytes go by the title's announcement and not by who reads them.
#[test]
fn a_picking_list_finds_what_the_title_wrote_a_moment_ago_behind_a_view_passed_over() {
    const NAME: &str = "draw::linux::fed_heap_tests::a_picking_list_finds_what_the_title_wrote_a_moment_ago_behind_a_view_passed_over";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_HEAP_PASSED", NAME, |_| ()) {
        return;
    }
    use crate::heapfeed::{Event, take_for_send, written};
    use crate::host::submitted_for_test;
    titles_heap();
    submitted_for_test(1, false);
    assert!(take_for_send(1, &[]).is_some());
    submitted_for_test(1, true);
    let records: &'static mut [[u32; 8]] = Box::leak(vec![[0; 8]; 129].into_boxed_slice());
    let heap = Box::leak(crate::descriptor::test_view_heap_at((records.as_ptr() as u64).next_multiple_of(32), 128));
    crate::descriptor::test_register(heap);
    let at = FED.at + (5 << 20);
    let (mut resource, mut view) = ([0u32; 14], [0u32; 16]);
    (resource[0], resource[4]) = (1, 256);
    (view[0], view[1], view[6]) = (42, 1, 64);
    (view[10], view[11]) = (at as u32, (at >> 32) as u32);
    crate::descriptor::create_placed_srv(std::ptr::null(), &raw const resource, &raw const view, heap.handle(70).unwrap());
    let list = crate::host::HostList::new(vesuvite_gpu_abi::CmdListHandle::from_parts(0x9000, 1));
    list.note_picks_records();
    // SAFETY: the test's mapping.
    unsafe { std::ptr::write_bytes(at as *mut u8, 7, 256) };
    written(at as usize, 256, Event::WriteBack);
    crate::descriptor::before_submission(|| vec![&list]);
    let sent = take_for_send(2, &[]).expect("a copy").0;
    assert!(sent.iter().any(|copy| (copy.at..copy.at + copy.len).contains(&(at - FED.at))), "its bytes go up");
}

/// The title's own way: its heap is asked for by a list, its flip and its write-backs come through the hooks' functions, a list is live until the card has done it.
#[test]
fn the_titles_write_backs_are_on_the_card_with_no_copy_once_it_is_done_with_the_buffer() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_HEAP_DIRECT", "draw::linux::fed_heap_tests::the_titles_write_backs_are_on_the_card_with_no_copy_once_it_is_done_with_the_buffer", |_| ()) {
        return;
    }
    use crate::heapfeed::{Event, FrameBuffer, take_for_send, turned, written};
    use crate::host::submitted_for_test;
    let card = titles_heap();
    let at = FED.at as usize;
    // The first fill goes with submission 1.
    submitted_for_test(1, false);
    let copies = |number| take_for_send(number, &[]).map_or(vec![], |(copies, _)| copies.iter().map(|q| (q.at, q.len)).collect::<Vec<_>>());
    assert_eq!(copies(1), [(0, FED.len)]);
    submitted_for_test(1, true);

    let (one, two) = ((at + (1 << 20), at + (2 << 20)), (at + (2 << 20), at + (3 << 20)));
    let flip = |filled: (usize, usize)| turned(&[one, two].map(|(from, to)| FrameBuffer { heap: 1, from, to, filled: (from, to) == filled }));
    // The title writes 256 bytes and says so; whether the card has them at once.
    let write = |at: usize, with: u8| {
        // SAFETY: both mappings hold the heap.
        unsafe { std::ptr::write_bytes(at as *mut u8, with, 256) };
        written(at, 256, Event::WriteBack);
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts((card + at - FED.at as usize) as *const u8, 256) }.iter().all(|&b| b == with)
    };
    let in_use = || vesuvite_core::faults::snapshot().iter().find(|f| f.name == "frame_buffer_in_use").map_or(0, |f| f.count);
    flip(one);
    assert!(write(one.0 + 512, 1), "on the card at once");
    // The list that reads it goes with submission 2.
    let mut list = crate::reclaim::Live::default();
    list.begin();
    submitted_for_test(2, false);
    assert_eq!(copies(2), []);
    flip(two);
    assert!(write(two.0, 2) && in_use() == 0, "the list reads the other buffer");
    flip(one);
    assert!(!write(one.0 + 512, 3) && in_use() == 1, "the card still reads the last frame of it: a copy, counted");
    submitted_for_test(3, false);
    assert_eq!(copies(3), [(one.0 as u64 - FED.at + 512, 256)]);
    // The card is done: the title may go on.
    submitted_for_test(3, true);
    list.end();
    flip(two);
    assert!(write(two.0, 4));
    flip(one);
    assert!(write(one.0 + 512, 5));
    assert_eq!((copies(4), in_use()), (vec![], 1));
}

/// Where the card has each part of the heap's room, for the records and for what fills their view heap.
#[test]
fn every_address_of_the_heaps_room_has_a_buffer_on_the_card() {
    use crate::fixed::{CardAt, HeapName, card_of, graphics_card_at};
    use vesuvite_gpu_abi::graphics_heap::{CARD, HELD, ROOM};
    for (case, has_front) in [("VSV_TEST_ROOM", true), ("VSV_TEST_ROOM_NO_FRONT", false)] {
        if !crate::test_child::run_in_isolated_child_with(case, "draw::linux::fed_heap_tests::every_address_of_the_heaps_room_has_a_buffer_on_the_card", |_| ()) {
            continue;
        }
        let (buffer, front) = (BufferId::from_parts(8, 1), BufferId::from_parts(9, 1));
        assert_eq!((graphics_card_at(FED.at), card_of(HELD.at, 4)), (None, CardAt::NotMoved(HeapName::ViewPool)), "before the backend");
        let mut backend = MockDrawBackend::new();
        backend.heap = Some(GraphicsHeap { memory: HeapId::from_parts(7, 1), buffer, card: FED.at, held: true, front: has_front.then_some(front), cpu: None });
        crate::backend::install_backend(Box::new(backend));
        let last = HELD.end() - 32;
        assert_eq!(graphics_card_at(last), has_front.then_some((front, HELD.len - 32)));
        assert_eq!(card_of(last, 32), if has_front { CardAt::Final(last) } else { CardAt::NotMoved(HeapName::ViewPool) });
        assert_eq!(card_of(last, 33), CardAt::NotMoved(HeapName::ViewPool), "a window over the seam is cut");
        for at in [FED.at, FED.at + 0x1234, CARD.end() - 1] {
            assert_eq!(graphics_card_at(at), Some((buffer, at - FED.at)));
        }
        assert_eq!(card_of(FED.end() - 4, 64), CardAt::Final(FED.end() - 4), "past the title's last byte");
        assert_eq!((graphics_card_at(ROOM.at - 1), graphics_card_at(ROOM.end())), (None, None));
        return;
    }
}

/// Windows NVIDIA refuses `< 4 GiB` capture-replay VAs (`0x20010000`, `0x20b10000`) and places the contiguous graphics heap + view heap below 4 GiB: every card address shifts uniformly and `NULL_PLACE` stays exact.
#[test]
fn relocated_graphics_heap_below_4gib_shifts_all_room_addresses_uniformly() {
    if !crate::test_child::run_in_isolated_child_with(
        "VSV_TEST_ROOM_RELOCATED",
        "draw::linux::fed_heap_tests::relocated_graphics_heap_below_4gib_shifts_all_room_addresses_uniformly",
        |_| (),
    ) {
        return;
    }
    use crate::descriptor::cardrec::{record::Record, spare};
    use crate::draw::linux::records::Table;
    use crate::fixed::{CardAt, card_of, graphics_card_at, may_go, null_table_card, sink_card, title_of_room_card, versions_card, view_heap_card, zeros_card};
    use vesuvite_gpu_abi::graphics_heap::{CARD, HELD, ROOM};
    use vesuvite_gpu_abi::interface::NULL_PLACE;
    use vesuvite_gpu_abi::view_record::{NULL_TABLE, VIEW_BYTES, WORD_ADDRESS, ZEROS};

    let (buffer, front) = (BufferId::from_parts(8, 1), BufferId::from_parts(9, 1));
    let front_base = 0x06fd_0000u64;
    let card_base = front_base + HELD.len;
    let delta = card_base.wrapping_sub(CARD.at);
    let mut backend = MockDrawBackend::new();
    backend.heap = Some(GraphicsHeap { memory: HeapId::from_parts(7, 1), buffer, card: card_base, held: true, front: Some(front), cpu: None });
    crate::backend::install_backend(Box::new(backend));

    assert_eq!(card_of(FED.at, 64), CardAt::Final(card_base));
    assert_eq!(card_of(HELD.at, 32), CardAt::Final(front_base));
    assert_eq!(graphics_card_at(HELD.at), Some((front, 0)));
    assert_eq!(graphics_card_at(FED.at + 0x1000), Some((buffer, 0x1000)));
    assert_eq!(view_heap_card(), front_base);
    assert_eq!(zeros_card(), ZEROS.at.wrapping_add(delta));
    assert_eq!(sink_card(), spare::SINK.at.wrapping_add(delta));
    assert_eq!(null_table_card(), NULL_TABLE.at.wrapping_add(delta) as u32);
    assert_eq!(versions_card(), spare::VERSIONS.at.wrapping_add(delta) as u32);
    assert_eq!(u64::from(null_table_card()) - view_heap_card(), u64::from(NULL_PLACE) * VIEW_BYTES, "shader NULL_PLACE offset lands on relocated NULL_TABLE");
    assert!(!may_go(card_base) && !may_go(front_base), "relocated heap stays for the run");
    assert_eq!(title_of_room_card(card_base + 0x40), Some(FED.at + 0x40));
    assert_eq!(title_of_room_card(front_base + 0x20), Some(HELD.at + 0x20));
    assert_eq!(title_of_room_card(ROOM.at), None, "old unmapped title VA is not in the relocated card range");

    let null_rec = Record::null(42).words();
    let null_addr = u64::from(null_rec[WORD_ADDRESS + 1]) << 32 | u64::from(null_rec[WORD_ADDRESS]);
    assert_eq!(null_addr, zeros_card(), "null record names relocated ZEROS block");
    assert_eq!(Table::absent().card, null_table_card());
    let transient = unsafe { Table::of_title(HELD.at + 0x100, 0) }.expect("transient table in HELD");
    assert_eq!(transient.card, (front_base + 0x100) as u32);
}

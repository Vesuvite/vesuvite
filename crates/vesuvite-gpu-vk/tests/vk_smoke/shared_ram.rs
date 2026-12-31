//! Shared RAM on the card (`VSV_PLACED_MAPS=off`): what a driver without placed maps, as all on Windows, gives the title. Each case is a title start in a process of its own, which switches placed maps off.
//! Planted faults (`VSV_SHARED_RAM_FAULT`) show that a case can be red; they run on llvmpipe alone.
//! `VSV_SHARED_RAM_REHEARSAL=1`, llvmpipe alone too: it can do neither the title's start nor a records pipeline (too few views), so a plain backend and card copies stand in ([`card`]). Such a run proves nothing about the start or about 64-bit addresses.

use vesuvite_core::faults;
use vesuvite_gpu::{areas, listmem, wcheap};
use vesuvite_gpu_abi::address_map::{ALIAS_POOL, BUFFER_AREAS, LIST_MEMORY, PIECES};
use vesuvite_gpu_abi::graphics_heap::ROOM;
use vesuvite_gpu_abi::{GlobalBarrier, ImportedRange};

use super::card_case::{self, mapped_as, start_numbers};
use super::*;
use card::Card;

mod allocator;
pub(crate) mod card;
mod give_back;
mod rule;
mod shader_alone;
mod stop;

const CASE: &str = "VSV_SHARED_RAM_CASE";
pub(super) const FAULT: &str = "VSV_SHARED_RAM_FAULT";
const REHEARSAL: &str = "VSV_SHARED_RAM_REHEARSAL";
const DONE: &str = "shared_ram case done:";
const PAGE: u64 = 4096;
const MIB: u64 = 1 << 20;
const AREA: u64 = 64 * MIB;
/// What a buffer alone in its area may have.
const WHOLE: u64 = AREA - (64 << 10);
const SEGMENT: u64 = 16 * MIB;
const PIECE: u64 = 128 * MIB;
/// The piece made by hand, as a full card gets one: at the end of the pieces' addresses, far from the allocator's slots.
const PIECE_AT: u64 = PIECES.at + PIECES.len - PIECE;
/// Where the title's memory in RAM lies: none of it keeps pages behind the end.
const WINDOWS: [(u64, u64); 3] = [(BUFFER_AREAS.at, BUFFER_AREAS.len), (LIST_MEMORY.at, LIST_MEMORY.len), (PIECES.at, PIECES.len)];
/// Where in a page the card writes its 1 KiB.
const CARD_AT: u64 = 1536;

#[test]
fn the_titles_start_with_shared_ram_imports_all_it_makes() {
    in_a_start_of_its_own("start");
}

#[test]
fn the_card_reads_what_the_cpu_wrote_at_the_titles_address() {
    in_a_start_of_its_own("cpu_to_card");
}

#[test]
fn the_card_writes_beside_the_cpus_bytes_in_one_page() {
    in_a_start_of_its_own("card_to_cpu");
}

#[test]
fn memory_given_back_while_the_card_works_comes_back_at_its_address() {
    in_a_start_of_its_own("give_back");
}

#[test]
fn a_device_that_ends_with_memory_held_gives_the_pages_back() {
    in_a_start_of_its_own("end_held");
}

pub(super) fn planted() -> Option<String> {
    std::env::var(FAULT).ok()
}

/// A planted fault never reaches a real card: every device this process can see is llvmpipe.
pub(super) fn only_llvmpipe() {
    let inst = VkInstance::new(&[]).expect("instance");
    let all = unsafe { inst.instance.enumerate_physical_devices() }.expect("devices");
    assert!(!all.is_empty(), "no device");
    for device in all {
        let properties = unsafe { inst.instance.get_physical_device_properties(device) };
        let name = properties.device_name_as_c_str().expect("a name").to_string_lossy().into_owned();
        assert!(name.contains("llvmpipe"), "{FAULT} is for llvmpipe alone, and here is {name}");
    }
}

fn rehearsal() -> bool {
    std::env::var_os(REHEARSAL).is_some()
}

fn in_a_start_of_its_own(case: &str) {
    if card_case::refused_here() {
        return;
    }
    let fault = planted();
    if fault.is_some() || rehearsal() {
        only_llvmpipe();
    }
    let mut child = card_case::child("50");
    child
        .args(["--exact", "shared_ram::case_in_a_process_of_its_own", "--nocapture", "--test-threads=1"])
        .env(CASE, case)
        .env("VSV_VK_REQUIRE_DEVICE", "1")
        .env("VSV_TEST_ISOLATED", "1")
        .env_remove("VSV_VK_DESTROY_DEVICE_AT_EXIT")
        .env_remove("VSV_ALIAS_SHARE")
        .env("VSV_PLACED_MAPS", "off");
    if fault.as_deref() == Some("switch") {
        child.env_remove("VSV_PLACED_MAPS");
    }
    card_case::may_submit();
    let out = child.output().expect("the case's process");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    if out.status.code() == Some(card_case::STOPPED_EXIT) {
        print!("{text}");
    }
    card_case::passed_on(out.status);
    assert!(out.status.success(), "{case}: {}\n{text}", out.status);
    assert!(!text.contains("SKIPPED ") && !text.contains("NOTHING CHECKED"), "{case}: something was not checked\n{text}");
    let done = format!("{DONE} {case}:");
    assert!(text.contains(&done) && text.contains("ended: "), "{case} did not run to its end:\n{text}");
    text.lines().filter(|l| ["IMPORTED", DONE, "card: ", "ended: "].iter().any(|k| l.contains(k))).for_each(|l| println!("{l}"));
}

#[test]
fn case_in_a_process_of_its_own() {
    let Ok(case) = std::env::var(CASE) else { return };
    card_case::worker();
    if planted().is_some() || rehearsal() {
        only_llvmpipe();
    }
    let said = match case.as_str() {
        "start" => start(),
        "cpu_to_card" => cpu_to_card(),
        "card_to_cpu" => card_to_cpu(),
        "give_back" => give_back::run(),
        "end_held" => end_held(),
        other => panic!("no case {other}"),
    };
    let what = if rehearsal() { " REHEARSAL on llvmpipe, not the title's start:" } else { "" };
    println!("{DONE} {case}:{what} {said}");
}

pub(crate) fn reserve(at: u64, len: u64) {
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED_NOREPLACE;
    let got = unsafe { libc::mmap(at as *mut _, len as usize, libc::PROT_NONE, flags, -1, 0) };
    assert_eq!(got as u64, at, "{at:#x}+{len:#x} is taken: {}", std::io::Error::last_os_error());
}

fn imported(backend: &VulkanBackend) -> (u64, u64) {
    let stats = backend.memory_stats().expect("counted");
    (stats.imported_count, stats.imported_bytes)
}

fn fault_count(subsystem: &str, name: &str) -> u64 {
    faults::snapshot().iter().find(|row| row.subsystem == subsystem && row.name == name).map_or(0, |row| row.count)
}

/// No buffer lies at another address, and none was refused: without placed maps the start asks for no mapped card memory.
fn fixed_memory_has_no_faults() {
    let bad: Vec<_> = faults::snapshot().into_iter().filter(|row| row.subsystem == "gpu.fixed" && row.count > 0).map(|row| (row.name, row.count)).collect();
    assert!(bad.is_empty(), "fixed memory's fault counts: {bad:?}");
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().expect("four"))).collect()
}

pub(crate) fn word(i: usize, seed: u32) -> u32 {
    (i as u32).wrapping_mul(0x9E37_79B1).rotate_left(7) ^ seed.wrapping_mul(0x0101_0101)
}

/// The title's memory at `at`, written or read by the CPU at the title's address.
fn cpu<'a>(at: u64, len: u64) -> &'a mut [u32] {
    assert!(mapped_as(at, len, "rw"), "{at:#x}+{len:#x} is not memory of the CPU's");
    unsafe { std::slice::from_raw_parts_mut(at as *mut u32, len as usize / 4) }
}

fn fill_title(at: u64, len: u64, seed: u32) {
    cpu(at, len).iter_mut().enumerate().for_each(|(i, w)| *w = word(i, seed));
    vesuvite_core::wc::fence();
}

/// Words that are not the pattern of `seed`, whose word `first` is the first of `got`.
pub(crate) fn wrong(got: &[u32], first: usize, seed: u32) -> usize {
    got.iter().enumerate().filter(|&(i, &w)| w != word(first + i, seed)).count()
}

struct Title {
    backend: &'static VulkanBackend,
    /// Each alone in an area of its own.
    buffers: Vec<u64>,
    piece: ImportedRange,
    card: Card,
}

fn create_buffer(size: u64) -> u64 {
    wcheap::creating(4, 1, true, false);
    let at = areas::allocate(size, 16).expect("an area has room");
    wcheap::create_ended(true);
    at
}

/// The card address of the title buffer at `at`, by the area's own buffer.
fn on_card(backend: &VulkanBackend, at: u64) -> (BufferId, u64) {
    let (buffer, offset) = areas::on_card(at).expect("in an area");
    assert!(offset + WHOLE.min(AREA - offset) <= AREA);
    assert_eq!(backend.buffer_gpu_address(buffer) + offset, at, "the card has the buffer at the title's address");
    (buffer, offset)
}

fn make_piece(backend: &VulkanBackend) -> ImportedRange {
    let piece = backend.create_fixed(PIECE_AT as *mut u8, PIECE, MemoryKind::Shared).expect("a piece in RAM");
    assert_eq!((piece.gpu_va, piece.len, backend.buffer_gpu_address(piece.buffer)), (PIECE_AT, PIECE, PIECE_AT));
    assert_eq!(backend.buffer_mapped_ptr(piece.buffer), Some(PIECE_AT as *mut u8));
    piece
}

/// The title's start as `vesuvite` runs it, up to the areas, then buffers until four areas are full and one stands behind them, and a geometry piece in RAM.
fn title() -> Title {
    assert_eq!(std::env::var("VSV_PLACED_MAPS").as_deref(), Ok("off"), "the switch VSV_PLACED_MAPS=off is not on: nothing here was checked");
    if !rehearsal() {
        vesuvite_gpu::shader_interface::read_at_start().expect("the switches of the shader interface");
    }
    for (at, len) in [(ROOM.at, ROOM.len), (ALIAS_POOL.at, ALIAS_POOL.len)].into_iter().chain(WINDOWS) {
        reserve(at, len);
    }
    let made = if rehearsal() {
        VulkanBackend::new(WindowSurfaceDesc::Headless).expect("a backend")
    } else {
        VulkanBackend::new_for_title(WindowSurfaceDesc::Headless).expect("the title's start")
    };
    vesuvite_gpu::install_backend(Box::new(made));
    let backend: &'static dyn HostBackend = vesuvite_gpu::backend::backend().expect("installed");
    // SAFETY: the backend installed above.
    let backend = unsafe { &*std::ptr::from_ref(backend).cast::<VulkanBackend>() };
    card_case::watch_backend(backend);
    if planted().as_deref() == Some("stuck") {
        card_case::watch_nothing_idle();
        panic!("planted: a card that does not get idle");
    }
    println!("{}", card_case::on_the_named_card(backend.device_name(), &backend.driver()));
    assert!(backend.placed_arena_alignment().is_none(), "the device was made with placed maps");
    assert_eq!(backend.records_refusal(), None, "the start's gate refused");
    if !rehearsal() {
        let heap = vesuvite_gpu::fixed::graphics_heap_at_start();
        assert!(heap.contains("= title address"), "{heap}");
    }
    assert_eq!(imported(backend), (0, 0), "nothing is imported before the title's memory is made");

    if planted().as_deref() != Some("import") {
        listmem::open(LIST_MEMORY.at as usize).expect("list memory");
    }
    assert_eq!(imported(backend), (4, 4 * SEGMENT), "four segments of list memory, imported");
    assert!(mapped_as(LIST_MEMORY.at, 4 * SEGMENT, "rw") && mapped_as(LIST_MEMORY.at + 4 * SEGMENT, LIST_MEMORY.len - 4 * SEGMENT, "---p"));
    println!("IMPORTED list memory: 4 x {} MiB at {:#x}", SEGMENT / MIB, LIST_MEMORY.at);

    let said = areas::at_start().expect("the areas");
    let made = imported(backend);
    // The start's step behind the areas, where RAM is the way.
    vesuvite_gpu::pieces::ram_can_be_had().expect("RAM for geometry pieces");
    assert_eq!(imported(backend), made, "the question for the pieces leaves nothing behind");
    let (card_way, at_start) = if rehearsal() { (start_numbers::LINE_SMALL, start_numbers::RAM_AREAS_SMALL) } else { (start_numbers::LINE_WITH_ROOM, start_numbers::RAM_AREAS_WITH_ROOM) };
    assert!(said.contains(card_way) && said.contains("refused 0"), "not the way expected (a card with little room left takes another): {said}");
    let lists = imported(backend);
    println!("{}", vesuvite_gpu::fixed::alias_pool_at_start().expect("the alias pool's question"));
    assert_eq!(imported(backend), lists, "the alias pool imports nothing");
    // The last gate of the start, which llvmpipe cannot pass.
    if !rehearsal() {
        println!("{}", vesuvite_gpu::shader_interface::stands().expect("the start stands"));
    }
    let area_bytes = |backend: &VulkanBackend| imported(backend).1 - 4 * SEGMENT;
    assert_eq!(lists.0, 4 + at_start, "the start makes its areas of what the CPU writes in RAM");
    let mut buffers = Vec::new();
    let mut seen = Vec::new();
    for _ in 0..4 {
        buffers.push(create_buffer(WHOLE));
        seen.push((imported(backend).0 - 4, area_bytes(backend) / MIB));
    }
    println!("areas after each buffer (count, MiB): {seen:?}, {said}");
    let areas_made = imported(backend).0 - 4;
    if !rehearsal() {
        assert_eq!(seen, start_numbers::AREAS_AFTER_BUFFERS, "the 4 areas of the start hold a buffer each");
        assert_eq!(fault_count("gpu.areas", "made_in_play"), start_numbers::MADE_IN_PLAY);
    }
    assert_eq!(fault_count("gpu.areas", "no_room"), 0);
    println!("IMPORTED areas: {areas_made} areas, {} MiB, buffers at {buffers:x?}", area_bytes(backend) / MIB);

    let before = imported(backend);
    let piece = make_piece(backend);
    // As the layer zeroes a new buffer of pieces.
    cpu(PIECE_AT, PIECE).fill(0);
    assert_eq!(imported(backend), (before.0 + 1, before.1 + PIECE), "the piece is imported too");
    println!("IMPORTED piece: {} MiB at {:#x}", PIECE / MIB, PIECE_AT);
    fixed_memory_has_no_faults();
    let mut card = Card::new(backend);
    for &at in &buffers {
        card.knows(at, AREA, on_card(backend, at).0);
    }
    card.knows(PIECE_AT, PIECE, piece.buffer);
    Title { backend, buffers, piece, card }
}

/// Every range the cases use: the four buffers, the four list segments, the piece.
fn regions(title: &Title) -> Vec<(u64, u64)> {
    let lists = (0..4).map(|i| (LIST_MEMORY.at + i * SEGMENT, SEGMENT));
    let all: Vec<_> = title.buffers.iter().map(|&at| (at, WHOLE)).chain(lists).chain([(PIECE_AT, PIECE)]).collect();
    assert_eq!(all.len(), 9);
    all
}

/// The first and the last page of each.
fn pages(title: &Title) -> Vec<u64> {
    regions(title).into_iter().flat_map(|(at, len)| [at, at + len - PAGE]).collect()
}

/// Pages the card reads: all 18, in a rehearsal without the 8 of list memory, whose buffers have no number to copy by.
fn readable_pages() -> usize {
    if rehearsal() { 10 } else { 18 }
}

fn start() -> String {
    let title = title();
    for &at in &title.buffers {
        on_card(title.backend, at);
    }
    for (at, len) in regions(&title) {
        title.card.holds(at, len);
    }
    title.card.refuses(PIECE_AT - PIECE);
    let allocated = allocator::piece(&title);
    let held = imported(title.backend);
    card_case::end(title.backend, &WINDOWS);
    format!("9 ranges have live buffers at the title's addresses; {allocated}; imported {held:?}")
}

fn cpu_to_card() -> String {
    let title = title();
    let pages = pages(&title);
    for (i, &at) in pages.iter().enumerate() {
        fill_title(at, PAGE, i as u32 + 1);
    }
    if planted().as_deref() == Some("byte") {
        cpu(pages[7], PAGE)[100] ^= 0x100;
    }
    let mut checked = 0;
    for (i, &at) in pages.iter().enumerate() {
        let Some(got) = title.card.read(at) else { continue };
        assert_eq!((got.len(), wrong(&got, 0, i as u32 + 1)), (1024, 0), "page {i} at {at:#x}: the card does not read what the CPU wrote");
        checked += 1;
        stop::planted_after(checked);
    }
    assert_eq!(checked, readable_pages());
    card_case::end(title.backend, &WINDOWS);
    format!("{checked} pages of 18 read by the card as written")
}

fn card_to_cpu() -> String {
    let title = title();
    let pages = pages(&title);
    for (i, &at) in pages.iter().enumerate() {
        fill_title(at, PAGE, i as u32 + 1);
    }
    let shift = if planted().as_deref() == Some("write") { 16 } else { 0 };
    let (first, last) = (CARD_AT as usize / 4, CARD_AT as usize / 4 + 256);
    let mut checked = 0;
    for (i, &at) in pages.iter().enumerate() {
        let pattern = 0xC0DE_0000 + (i as u32) * 0x1000;
        if !title.card.write(at + CARD_AT + shift, pattern) {
            continue;
        }
        let got = cpu(at, PAGE).to_vec();
        let cards = got[first..last].iter().enumerate().filter(|&(n, &w)| w != pattern + n as u32).count();
        let ours = wrong(&got[..first], 0, i as u32 + 1) + wrong(&got[last..], last, i as u32 + 1);
        assert_eq!((cards, ours), (0, 0), "page {i} at {at:#x}: wrong words of the card's 1 KiB, and of the CPU's 3 KiB beside it");
        assert_eq!(title.card.read(at), Some(got), "page {i} at {at:#x}: the card sees the page as the CPU does");
        checked += 1;
    }
    assert_eq!(checked, readable_pages());
    card_case::end(title.backend, &WINDOWS);
    format!("{checked} pages of 18: 1 KiB of the card's and 3 KiB of the CPU's right in each")
}

fn end_held() -> String {
    let title = title();
    let mut checked = 0;
    for (i, &at) in pages(&title).iter().enumerate() {
        fill_title(at, PAGE, i as u32 + 1);
        let Some(got) = title.card.read(at) else { continue };
        assert_eq!(wrong(&got, 0, i as u32 + 1), 0, "{at:#x}");
        checked += 1;
    }
    assert_eq!(checked, readable_pages());
    let held: Vec<(u64, u64)> = regions(&title).into_iter().map(|(at, len)| (at, if len == WHOLE { AREA } else { len })).collect();
    assert!(held.iter().all(|&(at, len)| mapped_as(at, len, "rw")));
    let memories = imported(title.backend).0;
    assert!(memories >= 9, "all of it is still held: {memories}");
    if planted().as_deref() == Some("held") {
        card_case::pages_are_back(&held);
    }
    card_case::end(title.backend, &WINDOWS);
    format!("shut down with {memories} memories held: pages back, addresses kept")
}

//! The title's graphics heap takes its card address before any other card memory (`VulkanBackend::new_for_title`). Card addresses are a process's own, so each case runs in a fresh process.

use ash::vk;
use vesuvite_gpu_abi::graphics_heap::{CARD, CARD_BYTES, GraphicsHeap, HELD, LEAD, ROOM};

use super::*;
use crate::card_case;
use crate::radv_boot::logs;

const CASE: &str = "VSV_TEST_GRAPHICS_HEAP_CASE";
const DONE: &str = "graphics heap case done:";
const LINE: u64 = 64 << 10;
/// By way L the view pool and the heap are one memory, on whole 2 MiB around the two: the bytes of it below the heap, and all of it.
const ONE_AT: u64 = HELD.at & !((2 << 20) - 1);
const ONE_LEAD: u64 = CARD.at - ONE_AT;
const ONE_LEN: u64 = (CARD.at + CARD_BYTES).next_multiple_of(2 << 20) - ONE_AT;

/// Runs `case` in a process of its own; what it printed.
pub(super) fn fresh_process(case: &str) -> String {
    let out = super::card_case::child("60")
        .args(["--exact", "graphics_heap::case_in_a_fresh_process", "--nocapture", "--test-threads=1"])
        .env(CASE, case)
        .output()
        .expect("the case's process");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    super::card_case::passed_on(out.status);
    assert!(out.status.success(), "{case}: {}\n{text}", out.status);
    let done = text.lines().find(|l| l.contains(DONE)).unwrap_or_else(|| panic!("{case} did not run to its end:\n{text}"));
    println!("{done}");
    // The end of the case's device, as the card runner asks for it.
    text.lines().filter(|l| l.starts_with("ended: ")).for_each(|l| println!("{l}"));
    text
}

#[test]
fn case_in_a_fresh_process() {
    let Ok(case) = std::env::var(CASE) else { return };
    card_case::worker();
    logs::listen();
    let said = match case.as_str() {
        "start" => start(),
        "way" => way(),
        "refused" => refused(),
        "earlier" => earlier(),
        "whole" => whole(),
        "card_only" => card_only(),
        "tools" => tools(),
        "map" => address_map::map(),
        "alias" => address_map::alias(),
        "shared" => address_map::shared(),
        "areas" => buffer_areas::with_room(),
        "areas_small" => buffer_areas::with_little(),
        other => panic!("no case {other}"),
    };
    println!("{DONE} {case}: {said}");
}

fn way() -> String {
    let _bare = bare();
    format!("way L: {}", logs::way_l())
}

/// Whether this device gives the title's addresses by way L, as a process of its own found.
pub(super) fn found_way_l() -> bool {
    fresh_process("way").contains("way L: true")
}

#[test]
fn five_fresh_starts_have_the_heap_at_the_titles_address() {
    for _ in 0..5 {
        fresh_process("start");
    }
}

#[test]
fn a_refused_address_puts_the_heap_elsewhere_and_it_works() {
    fresh_process("refused");
}

#[test]
fn card_memory_allocated_before_the_heap_stops_the_start_and_is_named() {
    fresh_process("earlier");
}

#[test]
fn all_192_mib_from_the_first_byte_can_have_memory_at_the_titles_address_if_taken_first() {
    fresh_process("whole");
}

#[test]
fn card_only_memory_at_a_chosen_address_starts_zeroed_and_keeps_what_the_card_writes() {
    fresh_process("card_only");
}

#[test]
fn backends_that_run_no_title_make_no_heap() {
    fresh_process("tools");
}

fn word(i: usize, seed: u32) -> u32 {
    (i as u32).wrapping_mul(0x9E37_79B1).rotate_left(7) ^ seed
}

fn copy(backend: &VulkanBackend, dst: (BufferId, u64), src: (BufferId, u64), len: u64) {
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create_cmd_list");
    backend.cmd_copy_buffer_region(cmd, dst.0, dst.1, src.0, src.1, len);
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    backend.destroy_cmd_list(cmd);
}

/// The buffer's `len` bytes from `at`, by the card.
pub(super) fn fill(backend: &VulkanBackend, dst: BufferId, at: u64, len: u64, seed: u32) {
    let upload = backend.create_buffer(MemoryKind::Upload, MemoryPool::Upload, len, false, false).expect("upload");
    let words = backend.buffer_mapped_ptr(upload).expect("mapped").cast::<u32>();
    for (i, w) in unsafe { std::slice::from_raw_parts_mut(words, len as usize / 4) }.iter_mut().enumerate() {
        *w = word(i, seed);
    }
    copy(backend, (dst, at), (upload, 0), len);
    backend.destroy_buffer(upload);
}

/// Wrong words in `len` bytes of `src` from `from`, whose first word is word `first` of the pattern.
pub(super) fn wrong_words(backend: &VulkanBackend, src: BufferId, from: u64, len: u64, first: usize, seed: u32) -> usize {
    let back = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, len, false, false).expect("readback");
    let at = backend.buffer_mapped_ptr(back).expect("mapped").cast::<u32>();
    let words = unsafe { std::slice::from_raw_parts_mut(at, len as usize / 4) };
    words.fill(0xDEAD_BEEF);
    copy(backend, (back, 0), (src, from), len);
    let wrong = words.iter().enumerate().filter(|&(i, &w)| w != word(first + i, seed)).count();
    backend.destroy_buffer(back);
    wrong
}

/// Asks for a buffer at `at`, which the heap has: the driver must put it elsewhere, and by way L it must refuse, naming the address.
fn taken(backend: &VulkanBackend, at: u64) {
    match backend.create_fixed(at as *mut u8, LINE, MemoryKind::Card) {
        Ok(other) => {
            assert!(!logs::way_l() && other.gpu_va != at, "{at:#x} was still free: got {:#x}", other.gpu_va);
            backend.release_fixed(other.buffer);
        }
        Err(error) => assert!(logs::way_l() && error.to_string().contains(&format!("{at:#x}")), "{at:#x}: {error}"),
    }
}

fn check_heap(backend: &VulkanBackend, heap: &GraphicsHeap) {
    assert_eq!(backend.buffer_gpu_address(heap.buffer), heap.card);
    let lead = backend.graphics_heap_lead().expect("the heap's lead");
    assert_eq!(lead, if logs::way_l() { ONE_LEAD } else { LEAD }, "bytes of the memory below the heap");
    fill(backend, heap.buffer, 0, CARD.len, 0x1111);
    assert_eq!(wrong_words(backend, heap.buffer, 0, CARD.len, 0, 0x1111), 0, "all of the heap");
    let behind = CARD_BYTES - CARD.len;
    let back = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, behind, false, false).expect("readback");
    copy(backend, (back, 0), (heap.buffer, CARD.len), behind);
    let words = unsafe { std::slice::from_raw_parts(backend.buffer_mapped_ptr(back).expect("mapped").cast::<u32>(), behind as usize / 4) };
    assert!(words.iter().all(|&w| w == 0), "zeros right behind it, for a read past the end of a table");
    backend.destroy_buffer(back);
    // As `Shadow::on_element` makes them for 12-byte typed views.
    for from in [lead - LINE, lead + LINE] {
        let len = lead + CARD.len - from;
        let grid = backend.create_placed_buffer(heap.memory, from, len, true).expect("a buffer on another 64 KiB line of the heap's memory");
        let (skip, first) = (lead.saturating_sub(from), from.saturating_sub(lead) as usize / 4);
        assert_eq!(wrong_words(backend, grid, skip, 1 << 20, first, 0x1111), 0, "the heap through a buffer from line {from:#x}");
        backend.destroy_buffer(grid);
    }
    cpu_writes(backend, heap);
}

/// What the CPU writes into the heap is what a list submitted after it reads, with no barrier but the submission: in the buffer, and in one placed over the same memory.
fn cpu_writes(backend: &VulkanBackend, heap: &GraphicsHeap) {
    let Some(cpu) = heap.cpu else { return };
    let lead = backend.graphics_heap_lead().expect("the heap's lead");
    let (at, len) = (CARD.len / 2 - 4096, 1 << 20);
    for seed in [0x2222, 0x3333, 0x4444] {
        // A list has read the bytes before.
        let _ = wrong_words(backend, heap.buffer, at, len, 0, seed);
        let words = unsafe { std::slice::from_raw_parts_mut((cpu.get() + at as usize) as *mut u32, len as usize / 4) };
        for (i, w) in words.iter_mut().enumerate() {
            *w = word(i, seed);
        }
        unsafe { std::arch::x86_64::_mm_sfence() };
        assert_eq!(wrong_words(backend, heap.buffer, at, len, 0, seed), 0, "the CPU's bytes on the card");
        let grid = backend.create_placed_buffer(heap.memory, LINE, lead + CARD.len - LINE, true).expect("a buffer on another line");
        assert_eq!(wrong_words(backend, grid, lead - LINE + at, len, 0, seed), 0, "and through a buffer on another line");
        backend.destroy_buffer(grid);
    }
    let first = 0x1111;
    assert_eq!(wrong_words(backend, heap.buffer, 0, at, 0, first) + wrong_words(backend, heap.buffer, at + len, 1 << 20, ((at + len) / 4) as usize, first), 0, "nothing beside them");
}

/// What the CPU writes into the heap's spare room before anything was submitted is there for good, with zeros around it.
fn written_before_the_first_submission(backend: &VulkanBackend, heap: &GraphicsHeap) {
    let cpu = heap.cpu.expect("this card's memory is mapped").get();
    let (at, len) = (CARD.len - (7 << 20) + (64 << 10), 32 << 10);
    // SAFETY: inside the mapping.
    let words = unsafe { std::slice::from_raw_parts_mut((cpu + at as usize) as *mut u32, len as usize / 4) };
    words.iter_mut().enumerate().for_each(|(i, w)| *w = word(i, 0x7777));
    unsafe { std::arch::x86_64::_mm_sfence() };
    for _ in 0..2 {
        let back = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, CARD.len, false, false).expect("readback");
        copy(backend, (back, 0), (heap.buffer, 0), CARD.len);
        let got = unsafe { std::slice::from_raw_parts(backend.buffer_mapped_ptr(back).expect("mapped").cast::<u32>(), CARD.len as usize / 4) };
        let (first, last) = (at as usize / 4, (at + len) as usize / 4);
        assert!(got[first..last].iter().enumerate().all(|(i, &w)| w == word(i, 0x7777)), "what was written stays");
        assert!(got[..first].iter().chain(&got[last..]).all(|&w| w == 0), "zeros everywhere else");
        backend.destroy_buffer(back);
    }
}

fn start() -> String {
    let started = std::time::Instant::now();
    // As a start that leaves the interface to the card: the small buffer it is tried with is gone before the heap takes its place.
    let backend = VulkanBackend::new_for_title(WindowSurfaceDesc::Headless).expect("the start");
    let ms = started.elapsed().as_millis();
    assert_eq!(backend.records_refusal(), None, "{}", backend.driver());
    let heap = backend.graphics_heap().expect("made at start");
    written_before_the_first_submission(&backend, &heap);
    check_heap(&backend, &heap);
    if heap.at_title_address() {
        for at in [CARD.at, CARD.at + CARD.len / 2, CARD.end() - LINE, CARD.at + CARD_BYTES - LINE] {
            taken(&backend, at);
        }
    }
    let front = heap.front.expect("the view pool has memory at its own address");
    assert_eq!(backend.buffer_gpu_address(front), HELD.at);
    let zeros = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, HELD.len, false, false).expect("readback");
    copy(&backend, (zeros, 0), (front, 0), HELD.len);
    let words = unsafe { std::slice::from_raw_parts(backend.buffer_mapped_ptr(zeros).expect("mapped").cast::<u32>(), HELD.len as usize / 4) };
    assert!(words.iter().all(|&w| w == 0), "zeros before anyone writes it");
    backend.destroy_buffer(zeros);
    fill(&backend, front, 0, HELD.len, 0x5555);
    assert_eq!(wrong_words(&backend, front, 0, HELD.len, 0, 0x5555), 0, "all of the view pool");
    assert_eq!(wrong_words(&backend, heap.buffer, 0, 4096, 0, 0x1111), 0, "and the heap behind it is not touched");
    if heap.held {
        for at in [HELD.at, HELD.end() - LINE] {
            taken(&backend, at);
        }
    }
    let mapped = backend.memory_stats().expect("counted").mapped;
    let blocks = mapped.blocks.iter().map(|b| b.taken).sum::<u64>() >> 20;
    let heaps = if logs::way_l() { ONE_LEN } else { LEAD + CARD_BYTES + HELD.len };
    assert!(blocks == 0 || mapped.held_before == heaps, "only the heap comes before the mapped blocks: {}", mapped.held_before);
    let said = format!("then {blocks} MiB of mapped blocks ({} refused), card {:#x}, held {}, the CPU writes it: {}, start {ms} ms, {}", mapped.refused, heap.card, heap.held, heap.cpu.is_some(), backend.driver());
    assert!(heap.at_title_address() && heap.held, "{said}");
    said
}

/// The parts of a start up to the heap, on a device nothing was allocated on.
pub(super) fn bare() -> (Arc<VkDevice>, Arc<MemoryManager>) {
    let device = VkDevice::new(VkInstance::new(&[]).expect("instance"), &[]).expect("device");
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    (device, memory)
}

/// Takes card addresses with a buffer that gets no memory.
pub(super) fn occupy(device: &VkDevice, at: u64, len: u64) -> vk::Buffer {
    let mut ask = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(at);
    let info = vk::BufferCreateInfo::default()
        .size(len)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
        .flags(vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY)
        .push_next(&mut ask);
    unsafe { device.raw.create_buffer(&info, None) }.expect("the address is free")
}

fn refused() -> String {
    let (device, memory) = bare();
    if logs::way_l() {
        return refused_by_way_l(device, memory);
    }
    // The start's try of the card, before anything is taken: it says yes, takes nobody's place, and leaves every address free.
    for _ in 0..2 {
        memory.takes_title_addresses().expect("a card nobody else uses in this process");
    }
    memory.takes_memory_far_above(MemoryKind::Card).expect("as on a device whose RAM is its card memory");
    assert_eq!(device.first_card.user(), None, "the try is nobody's first card memory");
    // Another program in this process has one of them: said with the address, also by a start.
    for at in [HELD.at, CARD.at + CARD.len / 2] {
        let other = occupy(&device, at, LINE);
        let why = memory.takes_title_addresses().expect_err("taken");
        assert!(why.contains(&format!("{:#x}", if at == HELD.at { HELD.at } else { CARD.at })), "{why}");
        unsafe { device.raw.destroy_buffer(other, None) };
    }
    memory.takes_title_addresses().expect("free again");
    let others = [occupy(&device, CARD.at + CARD.len / 2, LINE), occupy(&device, HELD.at, LINE)];
    let taken = memory.take_graphics_heap().expect("a refused address is no end");
    let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
    let heap = memory.publish_graphics_heap(&resources, taken);
    assert!(!heap.at_title_address() && heap.card != 0 && !heap.held && heap.front.is_none(), "{heap:x?}");
    assert_eq!(resources.buffer_gpu_address(heap.buffer), heap.card);
    for other in others {
        unsafe { device.raw.destroy_buffer(other, None) };
    }
    format!("the heap went to {:#x}, the CPU writes it: {}", heap.card, heap.cpu.is_some())
}

/// By way L a buffer holds no address, so another owner's memory does; and there is no heap elsewhere: a taken address is an error.
fn refused_by_way_l(device: Arc<VkDevice>, memory: Arc<MemoryManager>) -> String {
    let resources = ResourceStore::new(Arc::clone(&device), Arc::clone(&memory));
    memory.takes_title_addresses().expect("a card nobody else uses in this process");
    assert_eq!(device.first_card.user(), None, "the try is nobody's first card memory");
    let at = (CARD.at + CARD.len / 2) & !(LINE - 1);
    let other = memory.create_fixed(&resources, at as *mut u8, LINE, MemoryKind::Card).expect("the other's memory");
    assert_eq!(other.gpu_va, at, "the address is not taken");
    let why = memory.takes_title_addresses().expect_err("taken");
    assert!(why.contains(&format!("{:#x}", HELD.at)), "{why}");
    let error = memory.take_graphics_heap().map(|_| ()).expect_err("no heap").to_string();
    memory.release_fixed(&resources, other.buffer);
    memory.takes_title_addresses().expect("free again");
    format!("way L: refused with {at:#x} taken: {error}")
}

fn earlier() -> String {
    let (device, memory) = bare();
    memory.create_heap(MemoryKind::Card, MemoryPool::Textures, 1 << 20, true).expect("card memory ahead of the heap");
    let error = memory.take_graphics_heap().map(|_| ()).expect_err("the start stops").to_string();
    assert!(error.contains("Textures") && error.contains("first"), "{error}");
    drop(device);
    error
}

/// On a bare device: a whole backend's own memory fills these addresses.
fn whole() -> String {
    let (device, memory) = bare();
    let resources = ResourceStore::new(device, Arc::clone(&memory));
    let all = ROOM;
    for round in ["first", "let go and taken again"] {
        let made = memory.create_fixed(&resources, all.at as *mut u8, all.len, MemoryKind::Card).expect("create_fixed");
        assert_eq!(made.gpu_va, all.at, "{round}");
        memory.release_fixed(&resources, made.buffer);
    }
    format!("{:#x}+{:#x}", all.at, all.len)
}

fn card_only() -> String {
    const AT: u64 = 64 << 30;
    const LEN: u64 = 64 << 20;
    let backend = VulkanBackend::new(WindowSurfaceDesc::Headless).expect("backend");
    let made = backend.create_fixed(AT as *mut u8, LEN, MemoryKind::Card).expect("create_fixed");
    assert_eq!((made.gpu_va, backend.buffer_mapped_ptr(made.buffer)), (AT, None), "at its address, with no CPU side");
    let back = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, LEN, false, false).expect("readback");
    let words = unsafe { std::slice::from_raw_parts_mut(backend.buffer_mapped_ptr(back).expect("mapped").cast::<u32>(), LEN as usize / 4) };
    words.fill(0xDEAD_BEEF);
    copy(&backend, (back, 0), (made.buffer, 0), LEN);
    assert!(words.iter().all(|&w| w == 0), "starts zeroed");
    backend.destroy_buffer(back);
    fill(&backend, made.buffer, 0, LEN, 0x2222);
    assert_eq!(wrong_words(&backend, made.buffer, 0, LEN, 0, 0x2222), 0);
    backend.release_fixed(made.buffer);
    format!("{AT:#x}+{LEN:#x}, zeroed, 0 wrong words")
}

fn tools() -> String {
    let compile = VulkanBackend::new_compile_only().expect("compile-only backend");
    assert!(compile.graphics_heap().is_none());
    let tool = VulkanBackend::new(WindowSurfaceDesc::Headless).expect("backend");
    assert!(tool.graphics_heap().is_none());
    "none".into()
}

//! The title's buffers in areas at their own addresses (`vesuvite_gpu::areas`), on the card, from the title's calls: each case a start of its own (`graphics_heap::fresh_process`).

use vesuvite_gpu::{areas, wcheap};
use vesuvite_gpu_abi::address_map::BUFFER_AREAS;
use vesuvite_gpu_abi::push_plan::ROOT_VIEW_TAIL;

use super::card_case::{self, start_numbers};
use super::graphics_heap::{fill, fresh_process, wrong_words};
use super::title_zero_copy::pattern_byte;
use super::*;

const UNIT: u64 = 64 << 20;
const TAIL: u64 = 64 << 10;
const STEP: u64 = 16 << 20;

#[test]
fn what_the_title_writes_at_its_address_the_card_reads_there_and_neighbours_stay_apart() {
    if placed_maps_off() && card_case::refused_here() {
        return;
    }
    let text = fresh_process("areas");
    text.lines().filter(|line| line.contains("SKIPPED")).for_each(device_gate::nothing_to_check);
}

#[test]
fn a_small_card_reads_the_same_from_small_areas_and_from_ram() {
    if placed_maps_off() && card_case::refused_here() {
        return;
    }
    fresh_process("areas_small");
}

fn open() -> (&'static VulkanBackend, String) {
    card_case::worker();
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED_NOREPLACE;
    let got = unsafe { libc::mmap(BUFFER_AREAS.at as *mut _, BUFFER_AREAS.len as usize, libc::PROT_NONE, flags, -1, 0) };
    assert_eq!(got as u64, BUFFER_AREAS.at);
    vesuvite_gpu::install_backend(Box::new(VulkanBackend::new_for_title(WindowSurfaceDesc::Headless).expect("the start")));
    let said = areas::at_start().expect("the areas");
    let backend: &'static dyn HostBackend = vesuvite_gpu::backend::backend().expect("installed");
    // SAFETY: the backend installed above.
    let backend = unsafe { &*std::ptr::from_ref(backend).cast::<VulkanBackend>() };
    card_case::watch_backend(backend);
    (backend, said)
}

fn create(bind: u16, size: u64) -> u64 {
    wcheap::creating(bind, 1, true, false);
    let at = areas::allocate(size, 16).expect("an area has room");
    wcheap::create_ended(true);
    at
}

/// Areas made after the start.
fn made_in_play() -> u64 {
    vesuvite_core::faults::snapshot().iter().find(|row| row.subsystem == "gpu.areas" && row.name == "made_in_play").map_or(0, |row| row.count)
}

/// Waits for the thread that looks for room ahead of need: it looks for a few milliseconds.
fn settled() {
    let ours = |task: std::io::Result<std::fs::DirEntry>| std::fs::read_to_string(task.unwrap().path().join("comm")).is_ok_and(|name| name.trim() == "vesuvite-areas");
    for _ in 0..1000 {
        // Before the first look: the thread names itself.
        std::thread::sleep(std::time::Duration::from_millis(20));
        if !std::fs::read_dir("/proc/self/task").unwrap().any(ours) {
            return;
        }
    }
    panic!("the thread that makes areas still runs");
}

/// The bytes of the title buffer at `at`, by the card.
fn seen(backend: &VulkanBackend, at: u64, len: u64) -> Vec<u8> {
    let (buffer, offset) = areas::on_card(at).expect("in an area");
    let into = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, len, false, false).expect("readback");
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create_cmd_list");
    backend.cmd_copy_buffer_region(cmd, into, 0, buffer, offset, len);
    let to_host = vesuvite_gpu_abi::GlobalBarrier { sync: [BarrierSync::COPY.0, BarrierSync::HOST.0], access: [BarrierAccess::COPY_DEST.0, BarrierAccess::HOST_READ.0] };
    backend.cmd_barrier(cmd, &[to_host], &[], &[]);
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    backend.destroy_cmd_list(cmd);
    let bytes = unsafe { std::slice::from_raw_parts(backend.buffer_mapped_ptr(into).expect("mapped"), len as usize) }.to_vec();
    backend.destroy_buffer(into);
    bytes
}

fn write(at: u64, len: u64, seed: usize) {
    let title = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, len as usize) };
    title.iter_mut().enumerate().for_each(|(i, byte)| *byte = pattern_byte(i + seed));
    vesuvite_core::wc::fence();
}

/// Buffers side by side and at both ends of an area: each shows the card its own bytes, zero before they are written.
fn written_buffers(backend: &VulkanBackend, len: u64) {
    let buffers = [300, 256, 100_001, len / 2].map(|len| (create(4, len), len));
    let (first, _) = buffers[0];
    assert_eq!(first, BUFFER_AREAS.at);
    let end = buffers[3].0 + buffers[3].1;
    let last = first + len - TAIL - end - 768;
    let buffers: Vec<(u64, u64)> = buffers.into_iter().chain([(create(4, last), last)]).collect();
    assert!(buffers.iter().all(|&(at, len)| at / UNIT == (at + len - 1) / UNIT && at / UNIT == first / UNIT), "one area: {buffers:x?}");
    for &(at, len) in &buffers {
        let some = len.min(1 << 20);
        assert!(seen(backend, at, some).iter().all(|&b| b == 0), "{at:#x}: zero before it is written");
    }
    for (i, &(at, len)) in buffers.iter().enumerate() {
        write(at, len, i);
    }
    for (i, &(at, len)) in buffers.iter().enumerate() {
        let some = len.min(1 << 20);
        for from in [0, len - some] {
            let bytes = seen(backend, at + from, some);
            let wrong = bytes.iter().enumerate().filter(|&(k, &b)| b != pattern_byte(k + from as usize + i)).count();
            assert_eq!(wrong, 0, "buffer {i} at {at:#x}+{from:#x}");
        }
    }
}

/// `VSV_PLACED_MAPS=off`: nothing is mapped at the title's addresses, so what these cases check of card memory the CPU writes cannot be.
pub(super) fn placed_maps_off() -> bool {
    std::env::var("VSV_PLACED_MAPS").as_deref() == Ok("off")
}

/// In place of a case then, checked: no area is mapped card memory, and a buffer the CPU writes is imported RAM that the card reads at its address. `shared_ram` has the rest.
fn in_ram_by_design(backend: &VulkanBackend, said: &str, line: &str) -> String {
    let card = card_case::on_the_named_card(backend.device_name(), &backend.driver());
    assert!(backend.placed_arena_alignment().is_none(), "the switch is on and the device has placed maps");
    assert!(said.contains(line) && said.contains("refused 0"), "{said}");
    let at = create(4, 8192);
    assert!(!vesuvite_core::wc::holds(at as usize), "{at:#x} is in the mapped window");
    let imported = backend.memory_stats().expect("counted").imported_bytes;
    assert!(imported > 0, "nothing was imported");
    write(at, 8192, 3);
    let wrong = seen(backend, at, 8192).iter().enumerate().filter(|&(k, &b)| b != pattern_byte(k + 3)).count();
    assert_eq!(wrong, 0, "{at:#x}");
    card_case::end(backend, &[(BUFFER_AREAS.at, BUFFER_AREAS.len)]);
    format!("by design with VSV_PLACED_MAPS=off: no mapped card area ({said}); a buffer at {at:#x} is in imported RAM ({} MiB imported) and the card reads it there; {card}; ended", imported >> 20)
}

/// Whether the start's line on the areas gives the card's own size as why it takes the small way, and not a switch (`VSV_ALIAS_SHARE=1`) or other programs.
fn small_by_its_size(said: &str) -> bool {
    said.contains("(a card with little memory") && !said.contains("left by other programs")
}

#[test]
fn only_the_cards_own_size_counts_as_a_small_card() {
    let line = |why: &str| format!("buffer areas   96 MiB mapped, 0 MiB card-only from 0x1d90000000 ({why}: the rest made as they are needed), refused 0");
    for small in ["a card with little memory", "a card with little memory, and the driver has no sparse memory"] {
        assert!(small_by_its_size(&line(small)), "{small}");
    }
    for other in ["as on a card with little memory, by VSV_ALIAS_SHARE=1", "a card with little memory left by other programs", "the driver has no sparse memory", "the next made as they are needed"] {
        assert!(!small_by_its_size(&line(other)), "{other}");
    }
}

pub(super) fn with_room() -> String {
    let (backend, said) = open();
    if placed_maps_off() {
        return in_ram_by_design(backend, &said, start_numbers::LINE_WITH_ROOM);
    }
    // A card small by its size takes the small way for good: what holds there is checked, without the card-only areas.
    if small_by_its_size(&said) {
        assert!(said.contains("96 MiB mapped, 0 MiB card-only") && said.contains("refused 0"), "{said}");
        written_buffers(backend, STEP);
        return format!("a small card by its size, no card-only areas: {said}");
    }
    if said.contains("a card with little memory") {
        device_gate::skip(format_args!("other programs hold so much of the card that the layer takes the way of a small one ({said}); run it again with 13 GB free"));
        return said;
    }
    assert!(said.contains("256 MiB mapped, 384 MiB card-only") && said.contains("refused 0"), "{said}");
    written_buffers(backend, UNIT);
    // The first two areas full, the third nearly, and the fourth stands behind them: with the second given back no area is made, though little is left.
    let [second, third] = [UNIT - TAIL, UNIT / 2].map(|len| create(4, len));
    let area_of = |at: u64| (at - BUFFER_AREAS.at) / UNIT;
    assert_eq!([second, third].map(area_of), [1, 2], "three of the four areas of the start");
    assert!(areas::freed(second));
    create(4, UNIT / 2 - (4 << 20));
    settled();
    assert_eq!(made_in_play(), 0, "what was given back is enough");
    // It is given again, zeroed; that uses all there is, so the next area is made before anyone asks.
    assert_eq!(create(4, UNIT - TAIL), second);
    assert!(seen(backend, second, 1 << 20).iter().all(|&b| b == 0));
    settled();
    assert_eq!(made_in_play(), 1, "what was given back is not enough any more");
    assert_eq!(area_of(create(4, 8 << 20)), 3, "what stood behind the others is next");
    settled();
    assert_eq!(made_in_play(), 1);
    let behind = seen(backend, BUFFER_AREAS.at + 4 * UNIT, ROOT_VIEW_TAIL);
    assert!(behind.iter().all(|&b| b == 0), "the new last one reads zero, for a read past the end of a table");
    // What only the card writes: two neighbours, written by the card alone, and no CPU side.
    let [a, b] = [(); 2].map(|()| create(0x88, 8192));
    for (at, seed) in [(a, 0x51), (b, 0x52)] {
        let (buffer, offset) = areas::on_card(at).expect("in an area");
        assert!(backend.buffer_mapped_ptr(buffer).is_none());
        fill(backend, buffer, offset, 8192, seed);
    }
    for (at, seed) in [(a, 0x51), (b, 0x52)] {
        let (buffer, offset) = areas::on_card(at).expect("in an area");
        assert_eq!(wrong_words(backend, buffer, offset, 8192, 0, seed), 0, "{at:#x}");
    }
    said
}

pub(super) fn with_little() -> String {
    // SAFETY: the case's process runs this thread alone so far.
    unsafe { std::env::set_var("VSV_ALIAS_SHARE", "1") };
    let (backend, said) = open();
    if placed_maps_off() {
        return in_ram_by_design(backend, &said, start_numbers::LINE_SMALL);
    }
    assert!(said.contains("96 MiB mapped, 0 MiB card-only"), "{said}");
    written_buffers(backend, STEP);
    // Mapped memory is made as it is needed, area behind area, and RAM once its addresses are used up: the card reads all at the title's addresses.
    let mut full: Vec<u64> = (0..4).map(|_| create(4, STEP - TAIL)).collect();
    assert_eq!(full, [1, 2, 3, 4].map(|i| BUFFER_AREAS.at + i * STEP));
    let mapped = |at: u64| vesuvite_core::wc::holds(at as usize);
    while full.last().is_some_and(|&at| mapped(at)) && full.len() < 16 {
        full.push(create(4, 60 << 20));
        settled();
    }
    let (ram, card) = full.split_last().expect("some");
    assert!(!mapped(*ram) && card.len() > 6 && card.iter().all(|at| at < ram), "{full:x?}");
    for (i, &at) in full.iter().enumerate() {
        write(at, STEP - TAIL, i);
        let from = at + STEP - TAIL - 4096;
        let wrong = seen(backend, from, 4096).iter().enumerate().filter(|&(k, &b)| b != pattern_byte(k + (from - at) as usize + i)).count();
        assert_eq!(wrong, 0, "buffer {i} at {at:#x}");
    }
    // A buffer of the title's coherent memory: card memory in a smaller area, at the title's address to its last byte.
    let flags = wcheap::creating(4, 2, true, false);
    let coherent = areas::allocate(15 << 20, 16).expect("an area is made");
    wcheap::create_ended(true);
    let (buffer, offset) = areas::on_card(coherent).expect("in an area");
    assert_eq!((flags, offset, backend.buffer_gpu_address(buffer)), (1, 0, coherent));
    assert!(backend.buffer_mapped_ptr(buffer).is_none());
    let last = (15 << 20) - 4096;
    fill(backend, buffer, last, 4096, 0x53);
    assert_eq!(wrong_words(backend, buffer, last, 4096, 0, 0x53), 0);
    assert!(seen(backend, coherent, 4096).iter().all(|&b| b == 0));
    said
}

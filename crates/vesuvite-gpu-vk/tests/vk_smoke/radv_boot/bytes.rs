//! Bytes both ways at the title's addresses, by the title's start and the layer's own memory: the CPU writes, the card reads by the 64-bit address (`shared_ram.comp`), writes back, and the CPU reads.
//! A rehearsal stands imported RAM in for the heap and view pool, copies instead of the shader, asks for no list memory on the card and checks no grids.

use vesuvite_gpu::{areas, wcheap};
use vesuvite_gpu_abi::address_map::{LIST_MEMORY, PIECES};
use vesuvite_gpu_abi::graphics_heap::{CARD, CARD_BYTES, HELD, TitleRange};
use vesuvite_gpu_abi::{BarrierAccess, BarrierSync, BufferId, HeapId};

use super::*;
use crate::shared_ram::card::Card;
use crate::card_case::mapped_as;
use crate::shared_ram::{word, wrong};

const PAGE: u64 = 4096;
const LINE: u64 = 64 << 10;
const SEGMENT: u64 = 16 << 20;
const PIECE: u64 = 128 << 20;
/// One title buffer: a whole area of a small card.
const BUFFER: u64 = (16 << 20) - LINE;
const BUFFERS: usize = 4;
/// View pool, heap and the zeros behind it.
const SPAN: u64 = CARD.at + CARD_BYTES - HELD.at;
/// Where in a page the card writes its 1 KiB.
const CARD_AT: u64 = 1536;

/// A range the title has: where the card has it, and where the CPU writes it.
#[derive(Clone, Copy)]
struct Region {
    name: &'static str,
    at: u64,
    len: u64,
    cpu: u64,
}

struct Heap {
    front: (BufferId, u64),
    heap: (BufferId, u64),
    /// Where the CPU has the view pool's first byte, and the heap and zeros behind it.
    cpu: u64,
    /// The heap's memory and the bytes of it below the heap's buffer; none in a rehearsal.
    memory: Option<(HeapId, u64)>,
}

fn words_at<'a>(at: u64, len: u64) -> &'a mut [u32] {
    // SAFETY: the callers give ranges of mapped memory, checked for the title's ones.
    unsafe { std::slice::from_raw_parts_mut(at as *mut u32, len as usize / 4) }
}

fn fill(at: u64, len: u64, seed: u32) {
    words_at(at, len).iter_mut().enumerate().for_each(|(i, w)| *w = word(i, seed));
    vesuvite_core::wc::fence();
}

/// `len` bytes of `src` from `from`, by one copy of the card's.
fn copied(backend: &VulkanBackend, card: &Card, src: BufferId, from: u64, len: u64) -> Vec<u32> {
    let back = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, len, false, false).expect("readback");
    let at = backend.buffer_mapped_ptr(back).expect("mapped") as u64;
    words_at(at, len).fill(0xDEAD_BEEF);
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    backend.cmd_copy_buffer_region(cmd, back, 0, src, from, len);
    card.barrier(cmd, (BarrierSync::COPY, BarrierAccess::COPY_DEST), (BarrierSync::HOST, BarrierAccess::HOST_READ));
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    backend.destroy_cmd_list(cmd);
    let words = words_at(at, len).to_vec();
    backend.destroy_buffer(back);
    words
}

fn heap_of(backend: &VulkanBackend) -> Heap {
    if rehearsal() {
        let stand = backend.create_fixed(HELD.at as *mut u8, SPAN, MemoryKind::Shared).expect("imported RAM in the heap's place");
        assert_eq!(stand.gpu_va, HELD.at);
        return Heap { front: (stand.buffer, 0), heap: (stand.buffer, CARD.at - HELD.at), cpu: HELD.at, memory: None };
    }
    let heap = backend.graphics_heap().expect("made at start");
    assert!(heap.at_title_address() && heap.held, "{heap:x?}");
    let lead = backend.graphics_heap_lead().expect("the heap's lead");
    let cpu = heap.cpu.expect("the CPU writes the heap").get() as u64 - (CARD.at - HELD.at);
    Heap { front: (heap.front.expect("the view pool"), 0), heap: (heap.buffer, 0), cpu, memory: Some((heap.memory, lead)) }
}

/// Zeros in all of the view pool and of the tail behind the heap, before anybody writes: by a copy, and their ends by address.
fn zeros(backend: &VulkanBackend, card: &Card, heap: &Heap) {
    if planted("zero") {
        words_at(heap.cpu + 4096 * 3, PAGE)[5] = 1;
        vesuvite_core::wc::fence();
    }
    let tail = TitleRange { at: CARD.end(), len: CARD_BYTES - CARD.len };
    for (name, range, (buffer, from)) in [("view pool", HELD, heap.front), ("tail", tail, (heap.heap.0, heap.heap.1 + CARD.len))] {
        let words = copied(backend, card, buffer, from, range.len);
        assert_eq!(words.iter().filter(|&&w| w != 0).count(), 0, "the {name} is not zero");
        for at in [range.at, range.end() - PAGE] {
            assert_eq!(card.read(at).expect("a live buffer"), [0; 1024], "the {name} by address at {at:#x}");
        }
    }
}

/// The title's other memory as the layer makes it: the four segments of list memory the start made, four buffers in areas, one geometry piece.
fn title_memory(backend: &'static VulkanBackend, card: &mut Card) -> (Vec<Region>, BufferId, String) {
    assert!(mapped_as(LIST_MEMORY.at, 4 * SEGMENT, "rw"), "list memory's four segments are not mapped");
    // Without placed maps the list segments' buffers have no number to copy by.
    let segments = if rehearsal() { 0 } else { 4 };
    let mut regions: Vec<Region> = (0..segments).map(|i| Region { name: "list segment", at: LIST_MEMORY.at + i * SEGMENT, len: SEGMENT, cpu: LIST_MEMORY.at + i * SEGMENT }).collect();
    let mut areas_of = std::collections::BTreeSet::new();
    for _ in 0..BUFFERS {
        wcheap::creating(4, 1, true, false);
        let at = areas::allocate(BUFFER, 16).expect("an area has room");
        wcheap::create_ended(true);
        assert!(rehearsal() || vesuvite_core::wc::holds(at as usize), "{at:#x} is not mapped card memory");
        let (buffer, offset) = areas::on_card(at).expect("in an area");
        assert_eq!(backend.buffer_gpu_address(buffer) + offset, at, "the card has the area at the title's address");
        areas_of.insert(backend.buffer_gpu_address(buffer));
        // The area's buffer starts `offset` below this one.
        card.knows(at - offset, offset + BUFFER, buffer);
        regions.push(Region { name: "area", at, len: BUFFER, cpu: at });
    }
    let piece = backend.create_fixed(PIECES.at as *mut u8, PIECE, MemoryKind::Shared).expect("a geometry piece");
    assert_eq!((piece.gpu_va, piece.len), (PIECES.at, PIECE), "the piece is not at the title's address");
    card.knows(PIECES.at, PIECE, piece.buffer);
    regions.push(Region { name: "piece", at: PIECES.at, len: PIECE, cpu: PIECES.at });
    (regions, piece.buffer, format!("buffers in {} areas", areas_of.len()))
}

/// The first and last page of each region: CPU to card, then 1 KiB of the card's back into the middle of each.
fn pages_go_both_ways(card: &Card, regions: &[Region], clock: &mut Clock) -> usize {
    let pages: Vec<(&str, u64, u64)> = regions.iter().flat_map(|r| [0, r.len - PAGE].map(|off| (r.name, r.at + off, r.cpu + off))).collect();
    for (i, &(_, _, cpu)) in pages.iter().enumerate() {
        fill(cpu, PAGE, i as u32 + 1);
    }
    if planted("byte") {
        words_at(pages[7].2, PAGE)[100] ^= 0x100;
    }
    for (i, &(name, at, _)) in pages.iter().enumerate() {
        let got = card.read(at).expect("a live buffer");
        assert_eq!((got.len(), wrong(&got, 0, i as u32 + 1)), (1024, 0), "{name} at {at:#x}: the card does not read what the CPU wrote");
    }
    clock.step("the card reads all pages, a list each");
    let shift = if planted("write") { 16 } else { 0 };
    let (first, last) = (CARD_AT as usize / 4, CARD_AT as usize / 4 + 256);
    for (i, &(name, at, cpu)) in pages.iter().enumerate() {
        let pattern = 0xC0DE_0000 + (i as u32) * 0x1000;
        assert!(card.write(at + CARD_AT + shift, pattern), "a live buffer");
        let got = words_at(cpu, PAGE).to_vec();
        let cards = got[first..last].iter().enumerate().filter(|&(n, &w)| w != pattern + n as u32).count();
        let ours = wrong(&got[..first], 0, i as u32 + 1) + wrong(&got[last..], last, i as u32 + 1);
        assert_eq!((cards, ours), (0, 0), "{name} at {at:#x}: wrong words of the card's 1 KiB, and of the CPU's 3 KiB beside it");
        assert_eq!(card.read(at), Some(got), "{name} at {at:#x}: the card sees the page as the CPU does");
    }
    pages.len()
}

/// The CPU's bytes through a buffer on each of the three grids a 12-byte view can start on.
fn three_grids(backend: &VulkanBackend, card: &Card, heap: &Heap) -> String {
    let Some((memory, lead)) = heap.memory else { return "no grids in a rehearsal".into() };
    const LEN: u64 = 1 << 20;
    let off = CARD.len / 2;
    fill(heap.cpu + (CARD.at - HELD.at) + off, LEN, 0x61);
    let mut grids = std::collections::BTreeSet::new();
    for from in [lead - LINE, lead, lead + LINE] {
        grids.insert((lead + off - from) % 12);
        let grid = backend.create_placed_buffer(memory, from, lead + CARD.len - from, true).expect("a buffer on another 64 KiB line");
        let got = copied(backend, card, grid, lead + off - from, LEN);
        assert_eq!(wrong(&got, 0, 0x61), 0, "the heap through a buffer from line {from:#x}");
        backend.destroy_buffer(grid);
    }
    assert_eq!(grids.len(), 3, "not three grids: {grids:?}");
    "3 grids of 12 bytes".into()
}

/// Prints how long the step since the last call took: on the chip this case took 48 s of its 60.
struct Clock(std::time::Instant);

impl Clock {
    fn step(&mut self, what: &str) {
        println!("bytes time: {what} {} ms", self.0.elapsed().as_millis());
        self.0 = std::time::Instant::now();
    }
}

pub(super) fn bytes() -> String {
    let mut clock = Clock(std::time::Instant::now());
    let backend = titles_start();
    clock.step("start");
    // A rehearsal can bind no records program: the card copies by the buffers it is told of.
    let mut card = Card::over(backend, !rehearsal());
    let heap = heap_of(backend);
    if rehearsal() {
        card.knows(HELD.at, SPAN, heap.heap.0);
    }
    clock.step("card program");
    zeros(backend, &card, &heap);
    clock.step("zeros");
    let (mut regions, piece, said) = title_memory(backend, &mut card);
    regions.push(Region { name: "heap", at: CARD.at, len: CARD.len, cpu: heap.cpu + (CARD.at - HELD.at) });
    regions.push(Region { name: "view pool", at: HELD.at, len: HELD.len, cpu: heap.cpu });
    clock.step("title memory");
    let pages = pages_go_both_ways(&card, &regions, &mut clock);
    clock.step("the card writes and reads again, two lists a page");
    let grids = three_grids(backend, &card, &heap);
    clock.step("grids");
    backend.release_fixed(piece);
    assert!(mapped_as(PIECES.at, PIECE, "---p"), "the piece's pages are not given back");
    end(backend, &[(PIECES.at, PIECE)]);
    format!("zeros in view pool and tail, {pages} pages both ways, {grids}; {said}")
}

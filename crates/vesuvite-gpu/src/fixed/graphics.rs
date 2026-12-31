//! The title's graphics heap at start, and whether shaders may take title addresses for card addresses.

use std::sync::atomic::{AtomicBool, Ordering::{Relaxed, SeqCst}, fence};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::{BufferId, GraphicsHeap};

use super::Heap;

static FRONT_NOT_HELD: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.fixed", "graphics_heap_front_not_held").what("starts in which the driver did not hold the card addresses before the graphics heap");

/// The title's graphics heap is not where the start put its card memory, a fault of ours: said, then the process ends.
pub(crate) fn stop(why: &str) -> ! {
    let refused = Heap::Graphics.elsewhere().hit();
    tracing::error!(why, refused, "stopping: title memory is not where its card memory is");
    eprintln!("vesuvite: {why}; stopping");
    crate::os::end_run("title memory is not at its card memory")
}

/// A shader's address in the heap's first part, whose card memory nothing fills for today's shaders: answered by a copy of the 4 MiB around it, as any title memory. None is expected (counted, said at each count that doubles).
pub(crate) fn front_asked(address: u64) {
    static ASKED: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.fixed", "graphics_heap_front_asked").what("asks for memory of the graphics heap's first part, whose bytes are not on the card");
    let asked = ASKED.hit();
    if should_warn_pow2(asked) {
        tracing::error!(address = format_args!("{address:#x}"), asked, "graphics heap: its first part was asked for on the card, answered by a copy of the memory around it");
    }
}

/// The buffer that has title address `at` of the graphics heap's room on the card, and where in it: one for the first 11 MiB, one for all behind them. `None` outside the room, and for a part the driver gave no memory at the title's address (or contiguous relocated `< 4 GiB` range).
#[allow(dead_code)]
pub(crate) fn graphics_card_at(at: u64) -> Option<(BufferId, u64)> {
    use vesuvite_gpu_abi::graphics_heap::{CARD, HELD};
    let heap = crate::backend::backend()?.graphics_heap()?;
    if HELD.holds(at, 1) {
        return Some((heap.front?, at - HELD.at));
    }
    (CARD.holds(at, 1) && (heap.at_title_address() || heap.usable_for_records())).then(|| (heap.buffer, at - CARD.at))
}

/// Live card address of [`vesuvite_gpu_abi::view_record::ZEROS`].
#[inline]
pub(crate) fn zeros_card() -> u64 {
    super::card_of::room_card_of(vesuvite_gpu_abi::view_record::ZEROS.at)
}

/// Live 32-bit card address of [`vesuvite_gpu_abi::view_record::NULL_TABLE`].
#[inline]
pub(crate) fn null_table_card() -> u32 {
    super::card_of::room_card_of(vesuvite_gpu_abi::view_record::NULL_TABLE.at) as u32
}

/// Live 32-bit card address of [`crate::descriptor::cardrec::spare::VERSIONS`].
#[inline]
pub(crate) fn versions_card() -> u32 {
    super::card_of::room_card_of(crate::descriptor::cardrec::spare::VERSIONS.at) as u32
}

/// Live card address of [`vesuvite_gpu_abi::graphics_heap::HELD`] (view heap).
#[inline]
pub(crate) fn view_heap_card() -> u64 {
    super::card_of::room_card_of(vesuvite_gpu_abi::graphics_heap::HELD.at)
}

/// Live card address of [`crate::descriptor::cardrec::spare::SINK`].
#[inline]
pub(crate) fn sink_card() -> u64 {
    super::card_of::room_card_of(crate::descriptor::cardrec::spare::SINK.at)
}

/// Whether shaders were told yes ([`title_addresses_are_card_addresses`]).
static PROMISED: AtomicBool = AtomicBool::new(false);

pub(super) fn promised() -> bool {
    PROMISED.load(Relaxed)
}

/// Whether a title address of a heap with card memory of its own is that memory's address on the card: the question shaders that use title addresses ask before they switch on. No after any refusal, whoever refused, and no until the graphics heap is fed, as its first use may still refuse. Yes is for the rest of the run: a refusal after it ends the process ([`Heap::refused`]).
pub fn title_addresses_are_card_addresses() -> bool {
    if promised() {
        return true;
    }
    let refused = || Heap::ALL.iter().map(|h| h.elsewhere().get()).sum();
    let heap = crate::backend::backend().and_then(|b| b.graphics_heap());
    let yes = hold(heap, crate::heapfeed::made(), refused());
    if yes {
        PROMISED.store(true, SeqCst);
        // One counted in between saw no promise.
        fence(SeqCst);
        if refused() != 0 {
            stop("memory at another card address than the title's, while shaders were told there is none");
        }
    }
    yes
}

#[cfg(test)]
pub(super) fn promise_for_test() {
    PROMISED.store(true, SeqCst);
}

fn hold(heap: Option<GraphicsHeap>, fed: bool, elsewhere: u64) -> bool {
    heap.is_some_and(|heap| heap.at_title_address() && heap.held) && fed && elsewhere == 0
}

/// The title's graphics heap as the backend made it at start: a card address the driver refused is counted ([`Heap::elsewhere`]) and said. The line for the start-up summary.
pub fn graphics_heap_at_start() -> String {
    let backend = crate::backend::require_backend();
    match backend.graphics_heap() {
        Some(heap) => graphics_heap_line(&heap, &backend.driver()),
        None => "graphics heap  none: this backend runs no title".to_owned(),
    }
}

fn graphics_heap_line(heap: &GraphicsHeap, driver: &str) -> String {
    use vesuvite_gpu_abi::graphics_heap::{CARD, FED, HELD};
    let title = FED.at;
    let card = heap.card;
    let mib = CARD.len >> 20;
    let kind = if heap.cpu.is_some() { "the CPU writes it" } else { "card-only" };
    let front = format!("{kind}, the {} MiB before it {}", HELD.len >> 20, if heap.front.is_some() { "at theirs" } else if heap.held { "held, with no memory" } else { "not held" });
    if !heap.held {
        let refused = FRONT_NOT_HELD.hit();
        tracing::error!(at = format_args!("{:#x}", HELD.at), len = HELD.len, driver, refused, "fixed[graphics]: the driver did not hold the card addresses before the heap (counted)");
    }
    if heap.at_title_address() {
        let refused = Heap::Graphics.elsewhere().get();
        tracing::info!(title = format_args!("{title:#x}"), card = format_args!("{card:#x}"), len = CARD.len, front_held = heap.held, front_made = heap.front.is_some(), cpu_writes = heap.cpu.is_some(), refused, "fixed[graphics]: at the title's address");
        return format!("graphics heap  card address {card:#x} = title address, {mib} MiB, {front}, refused {refused}");
    }
    if heap.usable_for_records() {
        let front_card = heap.front_card().unwrap_or(0);
        tracing::warn!(
            heap = "graphics",
            title = format_args!("{title:#x}"),
            card = format_args!("{card:#x}"),
            front_card = format_args!("{front_card:#x}"),
            len = CARD.len,
            cpu_writes = heap.cpu.is_some(),
            driver,
            "fixed[graphics]: driver refused low capture-replay; relocated contiguously below 4 GiB"
        );
        return format!("graphics heap  card address {card:#x} (relocated below 4 GiB from {title:#x}; view heap {front_card:#x}), {mib} MiB, {kind}");
    }
    let refused = Heap::Graphics.elsewhere().hit();
    tracing::error!(
        heap = "graphics",
        title = format_args!("{title:#x}"),
        card = format_args!("{card:#x}"),
        len = CARD.len,
        front_held = heap.held, front_made = heap.front.is_some(),
        cpu_writes = heap.cpu.is_some(),
        driver,
        refused,
        "fixed[graphics]: the driver refused the title's card address; the heap is at another one (counted)"
    );
    format!("graphics heap  card address REFUSED by {driver}: title {title:#x}, card {card:#x}, {mib} MiB, {front}, refused {refused}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_gpu_abi::{HeapId, graphics_heap::FED};

    fn heap(card: u64, held: bool) -> GraphicsHeap {
        GraphicsHeap { memory: HeapId::from_parts(1, 1), buffer: BufferId::from_parts(0xf4, 1), card, held, front: held.then_some(BufferId::from_parts(0xf5, 1)), cpu: std::num::NonZeroUsize::new(usize::from(held)) }
    }

    #[test]
    fn title_addresses_hold_only_with_no_refusal_of_any_kind() {
        assert!(hold(Some(heap(FED.at, true)), true, 0));
        assert!(!hold(None, true, 0), "no heap");
        assert!(!hold(Some(heap(0xde_0000_0000, true)), true, 0), "the driver refused");
        assert!(!hold(Some(heap(FED.at, false)), true, 0), "its front is anybody's");
        assert!(!hold(Some(heap(FED.at, true)), false, 0), "not fed, or not yet");
        assert!(!hold(Some(heap(FED.at, true)), true, 1), "a heap refused once");
    }

    #[test]
    fn a_refused_graphics_heap_is_counted_and_both_addresses_and_the_driver_are_said() {
        let front = FRONT_NOT_HELD.get();
        let (before, list) = (Heap::Graphics.elsewhere().get(), Heap::List.elsewhere().get());
        let line = graphics_heap_line(&heap(FED.at, true), "a driver");
        assert_eq!(Heap::Graphics.elsewhere().get(), before);
        assert_eq!(line, format!("graphics heap  card address 0x20b10000 = title address, 181 MiB, the CPU writes it, the 11 MiB before it at theirs, refused {before}"));
        let line = graphics_heap_line(&heap(0xde_0000_0000, false), "a driver 1.2");
        assert_eq!(Heap::Graphics.elsewhere().get(), before + 1);
        for part in ["REFUSED by a driver 1.2", "title 0x20b10000", "card 0xde00000000", "card-only", "not held"] {
            assert!(line.contains(part), "{part} in {line}");
        }
        assert_eq!(FRONT_NOT_HELD.get(), front + 1, "the front has a count of its own");
        assert_eq!(Heap::List.elsewhere().get(), list, "each heap has a count of its own");
        let relocated_front = 0x06fd_0000u64;
        let relocated = heap(relocated_front + vesuvite_gpu_abi::graphics_heap::HELD.len, true);
        let line = graphics_heap_line(&relocated, "NVIDIA 621.47");
        assert!(line.contains("relocated below 4 GiB") && line.contains("0x7ad0000") && line.contains("0x6fd0000"), "{line}");
        assert_eq!(Heap::Graphics.elsewhere().get(), before + 1, "valid <4 GiB relocation is not counted as refused");
    }
}

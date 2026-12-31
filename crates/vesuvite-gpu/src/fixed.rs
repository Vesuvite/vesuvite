//! Memory of the title's whose card address is its own address: one buffer over one memory object, mapped for the CPU where the title has it (`HostBackend::create_fixed`).
//!
//! What the title writes there is where the card reads it, so one permanent host copy object ([`Shadow::fixed`]) answers every ask for an address in it ([`answer`]), and nothing refreshes it, watches it or copies it back. The CPU reads and writes it at the title's address as any memory, but reads are slow (write-combined).
//!
//! A card address the driver refused is an error said and counted ([`Heap::elsewhere`]), not a stop: today's shaders go through the buffer. Shaders that take a title address for a card address ask [`title_addresses_are_card_addresses`].

use std::sync::atomic::{AtomicU64, Ordering::{Relaxed, SeqCst}, fence};
use std::sync::{Arc, Mutex};

use arc_swap::ArcSwapOption;
use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::{BackendError, BackendResult, MemoryKind};

use crate::regions::RangeSet;
use crate::shadow::Shadow;
use crate::titlepages::{self, Held, RunId};

pub(crate) mod alias;
mod card_of;
pub(crate) mod copies;
mod kept;
pub(crate) mod past_end;
mod graphics;
pub use alias::{alias_pool_at_start, pool_freed, pool_frees};
#[allow(unused_imports)]
pub(crate) use card_of::{CardAt, HeapName, card_of, may_go, room_card_of, room_card_start, title_of_room_card};
#[allow(unused_imports)]
pub(crate) use graphics::{graphics_card_at, null_table_card, sink_card, versions_card, view_heap_card, zeros_card};
pub(crate) use graphics::{front_asked, stop};
pub(crate) use kept::kept_answer;
pub use graphics::{graphics_heap_at_start, title_addresses_are_card_addresses};

/// A range with memory at its own address.
#[derive(Clone)]
struct Range {
    start: u64,
    end: u64,
    shadow: Arc<Shadow>,
    /// The CPU has the memory at the title's address too: its run in `crate::titlepages`, none for a test's.
    cpu: Option<Option<RunId>>,
}

/// Title addresses end here for shaders that use them raw: past it they read nothing (`vesuvite_shader::emit::MEMORY_PAGES`; its last page is not used).
pub const RAW_REACH: u64 = (vesuvite_shader::emit::MEMORY_PAGES as u64 - 1) << 16;

/// Every window lies where shaders reach raw, but for the page they do not use.
const _: () = {
    use vesuvite_gpu_abi::address_map::{SHADERS_REACH, WINDOWS};
    assert!(SHADERS_REACH - (1 << 16) == RAW_REACH);
    assert!(WINDOWS[WINDOWS.len() - 1].1.end() <= RAW_REACH);
};

/// Views of a range off its element grid, answered by another buffer over it ([`Shadow::on_element`]).
pub(crate) static GRID_VIEWS: AtomicU64 = AtomicU64::new(0);

/// The ranges in order. Asks take no lock: a change puts another list in its place, under [`CHANGING`].
static RANGES: ArcSwapOption<Vec<Range>> = ArcSwapOption::const_empty();
static CHANGING: Mutex<()> = Mutex::new(());
/// Where ranges ever were: an ask outside is answered from two loads a heap.
static WINDOWS: RangeSet<8> = RangeSet::new();

/// A range's buffer and memory, let go when dropped.
struct Memory(vesuvite_gpu_abi::BufferId);

impl Drop for Memory {
    fn drop(&mut self) {
        if let Some(backend) = crate::backend::backend() {
            backend.release_fixed(self.0);
        }
    }
}

/// A run of the title's pages, given back when dropped.
struct RunGoes(RunId);

impl Drop for RunGoes {
    fn drop(&mut self) {
        titlepages::retire(self.0);
    }
}

/// A heap of the title's with memory at its own card address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Heap {
    Graphics,
    List,
    Alias,
    Buffers,
    /// The buffers of streamed geometry (`crate::pieces`).
    Pieces,
}

impl Heap {
    fn name(self) -> &'static str {
        match self {
            Heap::Graphics => "graphics heap",
            Heap::List => "list memory",
            Heap::Alias => "alias pool",
            Heap::Buffers => "buffer heap",
            Heap::Pieces => "geometry pieces",
        }
    }

    const ALL: [Heap; 5] = [Heap::Graphics, Heap::List, Heap::Alias, Heap::Buffers, Heap::Pieces];

    /// Counts memory of the heap that is not at the title's address on the card. Once shaders were told that all of it is, the process ends: they cannot be taken back.
    pub(crate) fn refused(self) -> u64 {
        let refused = self.elsewhere().hit();
        // With the one in `title_addresses_are_card_addresses`: one of the two sees the other.
        fence(SeqCst);
        if graphics::promised() {
            stop(&format!("{}: memory at another card address than the title's, after shaders were told there is none", self.name()));
        }
        refused
    }

    /// How often memory of the heap was not at the title's address on the card, whoever refused it: the driver or the layer.
    pub(crate) fn elsewhere(self) -> &'static FaultCounter {
        const fn counter(name: &'static str) -> FaultCounter {
            FaultCounter::new(FaultKind::Fault, "gpu.fixed", name).what("memory of this heap that is not at the title's address on the card")
        }
        static GRAPHICS: FaultCounter = counter("graphics_heap_address_refused");
        static LIST: FaultCounter = counter("list_memory_address_refused");
        static ALIAS: FaultCounter = counter("alias_pool_address_refused");
        static BUFFERS: FaultCounter = counter("buffer_heap_address_refused");
        static PIECES: FaultCounter = counter("geometry_pieces_address_refused");
        match self {
            Heap::Graphics => &GRAPHICS,
            Heap::List => &LIST,
            Heap::Alias => &ALIAS,
            Heap::Buffers => &BUFFERS,
            Heap::Pieces => &PIECES,
        }
    }
}

static NOT_MADE: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.fixed", "not_made").what("ranges of title memory that could not be made on the card");

static CARD_ONLY_ASKED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.fixed", "cpu_access_to_card_only").what("CPU accesses refused to memory only the card has");

/// Bytes of card memory made here and mapped for the CPU: a process gets about 6 GiB of it on a 4090, however much the card has free.
static CARD_MAPPED: AtomicU64 = AtomicU64::new(0);

/// Reads of the ranges by the layer's own CPU code, and their bytes.
static CPU_READS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// What `ask` says of the range that holds `at`.
fn in_range<R>(at: u64, ask: impl FnOnce(&Range) -> R) -> Option<R> {
    if !WINDOWS.contains(at as usize, 1) {
        return None;
    }
    let ranges = RANGES.load();
    let ranges = ranges.as_ref()?;
    let next = ranges.partition_point(|r| r.start <= at);
    ranges[..next].last().filter(|r| at < r.end).map(ask)
}

/// Whether `[at, at + len)` lies in one range; a `len` of 0 asks about the byte at `at`.
#[inline]
pub(crate) fn holds(at: u64, len: u64) -> bool {
    in_range(at, |r| r.end - at >= len).unwrap_or(false)
}

/// The host copy object of the range that holds `at`.
pub(crate) fn answer(at: u64) -> Option<Arc<Shadow>> {
    in_range(at, |r| r.shadow.clone())
}

/// Whether a range that `is` meets `[at, at + len)`.
fn any_met(at: u64, len: u64, is: impl Fn(&Range) -> bool) -> bool {
    let end = at.saturating_add(len.max(1));
    RANGES.load().as_ref().is_some_and(|ranges| ranges.iter().any(|r| r.start < end && at < r.end && is(r)))
}

/// Whether the CPU has no memory at some byte of `[at, at + len)` because only the card has it: `who` is then to leave it alone (said, counted).
pub(crate) fn refuse_cpu(at: u64, len: u64, who: &'static str) -> bool {
    if !WINDOWS.meets(at as usize, len as usize) {
        return false;
    }
    let met = any_met(at, len, |r| r.cpu.is_none()) && !crate::areas::cpu_reads(at, len);
    if met {
        let refused = CARD_ONLY_ASKED.hit();
        if should_warn_pow2(refused) {
            tracing::error!(who, at = format_args!("{at:#x}"), len, refused, "fixed memory: only the card has this memory, a CPU access was refused (counted; said at each count that doubles)");
        }
    }
    met
}

/// Memory of the card's, or RAM it reads, over part of a window that its owner answers for (`crate::pieces`): no range here. Let go when dropped.
pub(crate) struct CardRange {
    pub(crate) buffer: vesuvite_gpu_abi::BufferId,
    /// Where the card has it; its owner counts it if that is not the title's address.
    pub(crate) card: u64,
    _memory: Memory,
}

/// [`CardRange`] of `kind` over `[at, at + len)`, reserved addresses of `heap`'s on 64 KiB; why not, if there is no such memory for it.
pub(crate) fn card_range(heap: Heap, at: u64, len: u64, kind: MemoryKind) -> BackendResult<CardRange> {
    let backend = crate::backend::backend().ok_or_else(|| BackendError::Other("no backend".into()))?;
    let made = backend.create_fixed(at as *mut u8, len, kind)?;
    tracing::info!(heap = heap.name(), title = format_args!("{at:#x}"), card = format_args!("{:#x}", made.gpu_va), len, ?kind, "fixed memory: a buffer made");
    Ok(CardRange { buffer: made.buffer, card: made.gpu_va, _memory: Memory(made.buffer) })
}

/// Whether what the title's CPU writes at its own addresses is RAM by the driver's nature: it maps no card memory where we say, as every one on Windows. To be asked before mapped card memory is, which it would refuse each time.
pub fn ram_is_the_way() -> bool {
    crate::backend::backend().is_some_and(|backend| backend.placed_arena_alignment().is_none())
}

/// The last range [`make`] could not make, and why.
static LAST_NOT_MADE: Mutex<Option<String>> = Mutex::new(None);

/// The range that could not be made and the reason, for the start that ends by it.
pub(crate) fn why_not_made() -> String {
    LAST_NOT_MADE.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_else(|| "no range was refused".into())
}

/// Why [`make_checked`] failed to create a fixed memory range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MakeRefused {
    /// True when the backend specifically returned `BackendError::AddressRefused`.
    pub(crate) address_refused: bool,
}

/// Makes `[at, at + len)`, a reserved range of `heap`'s on 64 KiB, memory of `kind` at that address on the card, and for the CPU unless `kind` is `Card`; answers asks for it from then on, until [`release`]. False if it could not be made (said, counted).
pub(crate) fn make(heap: Heap, at: u64, len: u64, kind: MemoryKind) -> bool {
    make_checked(heap, at, len, kind).is_ok()
}

/// [`make`], distinguishing driver card-address refusals from other allocation errors.
pub(crate) fn make_checked(heap: Heap, at: u64, len: u64, kind: MemoryKind) -> Result<(), MakeRefused> {
    let made = match crate::backend::backend() {
        _ if any_met(at, len, |_| true) => Err((false, "part of it has memory of its own already".to_owned())),
        Some(backend) => backend.create_fixed(at as *mut u8, len, kind).map_err(|e| (matches!(e, BackendError::AddressRefused(_)), e.to_string())),
        None => Err((false, "no backend".to_owned())),
    };
    let made = made.and_then(|made| {
        if kind == MemoryKind::Card {
            return Ok((made, None));
        }
        let (start, end) = (at as usize, (at + len) as usize);
        // Refused, the memory goes at once: nothing has seen it.
        let run = titlepages::register(start, end, Held::Placed, Box::new(Memory(made.buffer))).map_err(|(why, _memory)| (false, format!("its pages have an owner: {why:?}")))?;
        Ok((made, Some(Some(run))))
    });
    let (made, cpu) = match made {
        Ok(made) => made,
        Err((address_refused, error)) => {
            *LAST_NOT_MADE.lock().unwrap_or_else(|e| e.into_inner()) = Some(format!("{} {at:#x}+{len:#x}: {error}", heap.name()));
            let refused = NOT_MADE.hit();
            if should_warn_pow2(refused) {
                tracing::error!(
                    heap = heap.name(),
                    title = format_args!("{at:#x}"),
                    len,
                    ?kind,
                    error,
                    refused,
                    "fixed memory: a range could not be made (counted; said at each count that doubles)"
                );
            }
            return Err(MakeRefused { address_refused });
        }
    };
    if made.gpu_va != at {
        let refused = heap.refused();
        tracing::error!(
            heap = heap.name(),
            title = format_args!("{at:#x}"),
            card = format_args!("{:#x}", made.gpu_va),
            len,
            refused,
            "fixed memory: the driver put a range at another card address than the title's (counted)"
        );
    }
    if let Some(backend) = crate::backend::backend() {
        backend.set_buffer_debug_name(made.buffer, &format!("title memory {at:#x}+{len:#x}, {}, at its own address", heap.name()));
    }
    let shadow = Shadow::fixed(made.buffer, made.gpu_va, at, len);
    insert(if kind == MemoryKind::Card { shadow.card_only_on_its_grid() } else { shadow }, cpu);
    let ours = if kind == MemoryKind::CardMapped { len } else { 0 };
    let card_mapped_mb = (CARD_MAPPED.fetch_add(ours, Relaxed) + ours) >> 20;
    tracing::info!(heap = heap.name(), title = format_args!("{at:#x}"), card = format_args!("{:#x}", made.gpu_va), len, ?kind, card_mapped_mb, "fixed memory: a range made");
    Ok(())
}

fn insert(shadow: Shadow, cpu: Option<Option<RunId>>) {
    use vesuvite_gpu_abi::address_map::BUFFER_AREAS;
    let (start, len) = shadow.span();
    // Many ranges in one window count as one, so asks stay without a lock.
    let window = if BUFFER_AREAS.holds(start, len) { BUFFER_AREAS } else { vesuvite_gpu_abi::graphics_heap::TitleRange { at: start, len } };
    WINDOWS.add(window.at as usize, window.len as usize);
    let card = shadow.gpu(start);
    change(start, len, |ranges| {
        ranges.push(Range { start, end: start + len, shadow: Arc::new(shadow), cpu });
        // Ahead of the notice that asks for the range are answered anew.
        card_of::made(start, len, card);
    });
}

/// Changes the list, then has everything that keeps an answer for `[start, start + len)` ask again.
fn change<R>(start: u64, len: u64, with: impl FnOnce(&mut Vec<Range>) -> R) -> R {
    let out = {
        let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
        let mut ranges = RANGES.load().as_ref().map_or_else(Vec::new, |ranges| ranges.to_vec());
        let out = with(&mut ranges);
        ranges.sort_unstable_by_key(|r| r.start);
        RANGES.store(Some(Arc::new(ranges)));
        kept::changed();
        out
    };
    crate::descriptor::stage::changed(start, start + len);
    out
}

/// Answers no more asks for the range that starts at `at`; its memory goes once no view record says its address and the lists and submissions of then are done ([`crate::shadow::leave_memory`]). False if there is none.
pub fn release(at: u64) -> bool {
    let Some(len) = in_range(at, |r| (r.start == at).then_some(r.end - at)).flatten() else {
        return false;
    };
    let gone = change(at, len, |ranges| {
        card_of::gone(at, len);
        ranges.iter().position(|r| r.start == at).map(|i| ranges.remove(i))
    });
    let Some(range) = gone else { return false };
    crate::descriptor::cardrec::memory_left(at, at + len);
    match range.cpu {
        Some(Some(run)) => crate::shadow::leave_memory(len, RunGoes(run)),
        Some(None) => {}
        None => crate::shadow::leave_memory(len, Memory(range.shadow.buffer)),
    }
    true
}

/// The layer's CPU code is about to read `len` bytes at `at`: counted if they lie in a range.
#[inline]
pub(crate) fn cpu_reads(at: u64, len: u64) {
    if in_range(at, |_| ()).is_some() {
        CPU_READS[0].fetch_add(1, Relaxed);
        CPU_READS[1].fetch_add(len, Relaxed);
    }
}

/// The reads counted by [`cpu_reads`] since the start, and their bytes.
pub(crate) fn cpu_read_totals() -> [u64; 2] {
    CPU_READS.each_ref().map(|c| c.load(Relaxed))
}

/// A range over the test's own memory, on the card at `card`.
#[cfg(test)]
pub(crate) fn insert_for_test(buffer: vesuvite_gpu_abi::BufferId, card: u64, at: u64, len: u64) {
    insert(Shadow::fixed(buffer, card, at, len), Some(None));
}

/// A refusal after shaders were told that there is none.
#[cfg(test)]
pub(crate) fn promise_and_refuse_for_test() {
    graphics::promise_for_test();
    assert!(title_addresses_are_card_addresses(), "yes stays yes");
    Heap::List.refused();
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_gpu_abi::BufferId;

    #[test]
    fn a_range_answers_its_own_addresses_and_no_others() {
        const AT: u64 = 0x61_0000_0000;
        const LEN: u64 = 1 << 20;
        let buffer = BufferId::from_parts(0xf1, 1);
        insert_for_test(buffer, AT, AT, LEN);
        insert_for_test(BufferId::from_parts(0xf2, 1), AT + 4 * LEN, AT + 4 * LEN, LEN);
        let got = answer(AT + 0x1234).expect("inside");
        assert_eq!((got.buffer, got.offset(AT + 0x1234), got.gpu(AT + 0x1234), got.left(AT + 0x1234)), (buffer, 0x1234, AT + 0x1234, LEN - 0x1234));
        assert!(holds(AT, LEN) && holds(AT + LEN - 1, 1) && !holds(AT + LEN - 1, 2));
        assert!(answer(AT + LEN).is_none(), "between two ranges");
        assert!(answer(AT - 1).is_none() && answer(AT + 5 * LEN).is_none());
        let found = crate::shadow::find(AT + 0x10, 0x20).expect("every path of the binds asks here");
        assert_eq!(found.id(), got.id(), "one permanent copy object");
        assert!(found.owned() && found.only_held());
        assert!(crate::shadow::page_uses_shadow(AT + 0x1_0000, 0x1_0000));
    }

    #[test]
    fn a_range_that_goes_is_counted_once_and_its_records_are_told() {
        const NAME: &str = "fixed::tests::a_range_that_goes_is_counted_once_and_its_records_are_told";
        if !crate::test_child::run_in_isolated_child_with("VSV_TEST_RANGE_LEFT", NAME, |_| ()) {
            return;
        }
        use crate::descriptor::cardrec::{memory_left_count, moves_told};
        const AT: u64 = 0x6a_0000_0000;
        insert_for_test(BufferId::from_parts(0xf7, 1), AT, AT, 1 << 16);
        let (left, told) = (memory_left_count(), moves_told());
        assert!(!release(AT + 0x100));
        assert_eq!((memory_left_count(), moves_told()), (left, told), "nothing went");
        assert!(release(AT));
        assert_eq!(memory_left_count(), left + 1);
        assert!(moves_told() > told);
        assert!(!release(AT));
        assert_eq!(memory_left_count(), left + 1, "it went once");
    }

    #[test]
    fn a_released_range_answers_nothing_and_kept_answers_are_dropped() {
        const AT: u64 = 0x68_0000_0000;
        insert_for_test(BufferId::from_parts(0xf5, 1), AT, AT, 1 << 16);
        insert_for_test(BufferId::from_parts(0xf6, 1), AT + (1 << 16), AT + (1 << 16), 1 << 16);
        let seq = crate::descriptor::stage::seq();
        assert!(!release(AT + 0x100), "a range is named by its start");
        assert!(release(AT));
        assert!(crate::descriptor::stage::seq() > seq, "the draws' kept answers go");
        assert!(answer(AT).is_none() && !holds(AT, 1) && !release(AT));
        assert!(holds(AT + (1 << 16), 1 << 16), "its neighbour stays");
        insert_for_test(BufferId::from_parts(0xf7, 1), AT, AT, 1 << 16);
        assert_eq!(answer(AT).unwrap().buffer, BufferId::from_parts(0xf7, 1), "the same addresses again");
    }

    #[test]
    fn the_cpu_is_refused_only_where_the_card_alone_has_the_memory() {
        const AT: u64 = 0x69_0000_0000;
        insert(Shadow::fixed(BufferId::from_parts(0xf8, 1), AT, AT, 1 << 16), None);
        insert_for_test(BufferId::from_parts(0xf9, 1), AT + (1 << 16), AT + (1 << 16), 1 << 16);
        let before = CARD_ONLY_ASKED.get();
        assert!(refuse_cpu(AT + 4, 4, "test") && refuse_cpu(AT - 8, 16, "test"), "the first byte counts too");
        assert!(!refuse_cpu(AT + (1 << 16), 64, "test"), "the CPU has this one");
        assert!(!refuse_cpu(AT - 8, 8, "test") && !refuse_cpu(0x1000, 8, "test"));
        assert_eq!(CARD_ONLY_ASKED.get(), before + 2);
    }

    #[test]
    fn a_range_that_cannot_be_made_is_counted_and_answers_nothing() {
        const AT: u64 = 0x62_0000_0000;
        assert!(crate::backend::backend().is_none(), "this test needs no installed backend");
        let count = || vesuvite_core::faults::snapshot().iter().find(|e| (e.subsystem, e.name) == ("gpu.fixed", "not_made")).map_or(0, |e| e.count);
        let before = count();
        assert!(!make(Heap::List, AT, 1 << 20, MemoryKind::CardMapped));
        assert!(count() > before);
        assert!(answer(AT).is_none());
        insert_for_test(BufferId::from_parts(0xfa, 1), AT, AT, 1 << 16);
        assert!(!make(Heap::List, AT + (1 << 15), 1 << 20, MemoryKind::CardMapped), "over a range that is there");
        assert_eq!(answer(AT).unwrap().buffer, BufferId::from_parts(0xfa, 1));
    }

    #[test]
    fn reads_by_the_layer_are_counted_only_inside_a_range() {
        const AT: u64 = 0x63_0000_0000;
        insert_for_test(BufferId::from_parts(0xf3, 1), AT, AT, 1 << 16);
        let before = cpu_read_totals();
        cpu_reads(AT + 8, 64);
        cpu_reads(AT + (1 << 16), 64);
        assert_eq!(cpu_read_totals(), [before[0] + 1, before[1] + 64]);
    }
}

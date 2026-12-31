//! Where the card has title memory ([`card_of`]), for records made at every view call: a few loads and no lock.
//!
//! The answer is a place, not a promise that bytes are there: the graphics heap's are from its first use on (`crate::heapfeed::made`), a title buffer of the alias pool has memory from its creation on and zeros past its end.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use vesuvite_gpu_abi::address_map::{ALIAS_POOL, BUFFER_HEAP, LIST_MEMORY, PIECES, SHADERS_REACH, STREAMED};
use vesuvite_gpu_abi::graphics_heap::{CARD, FED, GraphicsHeap, HELD, ROOM, TitleRange};

/// Where the card has a range of title memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CardAt {
    /// At this address, for as long as the title has the memory: the title's own address.
    Final(u64),
    /// In memory of the layer's at this address, until `descriptor::cardrec::memory_moved` says otherwise ([`super::copies`]).
    Copy(u64),
    /// Nowhere yet that could be named.
    NotMoved(HeapName),
}

/// The title's heaps, for what is not at its own address on the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum HeapName {
    /// The first 11 MiB of the graphics heap: a view pool. What is there on the card is the records' to say.
    ViewPool,
    Graphics,
    Streamed,
    Pieces,
    AliasPool,
    BufferHeap,
    ListMemory,
    /// All the rest: the coherent heaps, and the program's own memory.
    Coherent,
}

impl HeapName {
    pub(crate) const ALL: [HeapName; 8] =
        [HeapName::ViewPool, HeapName::Graphics, HeapName::Streamed, HeapName::Pieces, HeapName::AliasPool, HeapName::BufferHeap, HeapName::ListMemory, HeapName::Coherent];

    pub(crate) const fn name(self) -> &'static str {
        match self {
            HeapName::ViewPool => "view_pool",
            HeapName::Graphics => "graphics",
            HeapName::Streamed => "streamed",
            HeapName::Pieces => "pieces",
            HeapName::AliasPool => "alias_pool",
            HeapName::BufferHeap => "buffer_heap",
            HeapName::ListMemory => "list_memory",
            HeapName::Coherent => "coherent",
        }
    }

    /// The heap whose addresses `at` is one of.
    pub(crate) const fn of(at: u64) -> HeapName {
        const HEAPS: [(TitleRange, HeapName); 7] = [
            (HELD, HeapName::ViewPool),
            (FED, HeapName::Graphics),
            (STREAMED, HeapName::Streamed),
            (PIECES, HeapName::Pieces),
            (ALIAS_POOL, HeapName::AliasPool),
            (BUFFER_HEAP, HeapName::BufferHeap),
            (LIST_MEMORY, HeapName::ListMemory),
        ];
        let mut i = 0;
        while i < HEAPS.len() {
            if at.wrapping_sub(HEAPS[i].0.at) < HEAPS[i].0.len {
                return HEAPS[i].1;
            }
            i += 1;
        }
        HeapName::Coherent
    }
}

/// The card address of the graphics heap's first byte ([`FED`]), and of the alias pool's; 0 while there is none.
static GRAPHICS: AtomicU64 = AtomicU64::new(0);
static ALIAS: AtomicU64 = AtomicU64::new(0);
/// Card address of the view pool ([`HELD`]) when the graphics heap is usable for records (exact or relocated below 4 GiB); 0 while none.
static VIEW_POOL: AtomicU64 = AtomicU64::new(0);

const PAGE: u64 = 64 << 10;
/// The addresses [`PAGES`] has an entry for: the buffer heap's and the lists'.
const PAGED: TitleRange = TitleRange { at: BUFFER_HEAP.at, len: SHADERS_REACH - BUFFER_HEAP.at };
/// Of the ranges made there (`super::insert`), by 64 KiB: the card's page in the low half, the range's number above it; 0 for none. 1.5 MB of addresses, of which a run touches a few pages.
static PAGES: [AtomicU64; (PAGED.len / PAGE) as usize] = [const { AtomicU64::new(0) }; (PAGED.len / PAGE) as usize];
static RANGES_MADE: AtomicU32 = AtomicU32::new(0);

const _: () = assert!(LIST_MEMORY.end() <= PAGED.end() && ALIAS_POOL.end() <= PAGED.at);

/// Populates [`GRAPHICS`] and [`VIEW_POOL`] once the backend has published its graphics heap.
fn load_graphics_heap() -> Option<GraphicsHeap> {
    let heap = crate::backend::backend().and_then(|b| b.graphics_heap())?;
    let front = if heap.usable_for_records() {
        heap.front_card().unwrap_or(0)
    } else if heap.front.is_some() {
        HELD.at
    } else {
        0
    };
    VIEW_POOL.store(front, Release);
    GRAPHICS.store(heap.card, Release);
    Some(heap)
}

/// Card address of [`ROOM`] (`HELD.at` when at title address or before backend init, or relocated `< 4 GiB` base).
#[inline]
pub(crate) fn room_card_start() -> u64 {
    let front = VIEW_POOL.load(Acquire);
    if front != 0 {
        return front;
    }
    if GRAPHICS.load(Acquire) == 0
        && let Some(heap) = load_graphics_heap()
        && let Some(front) = heap.front_card()
        && heap.usable_for_records()
    {
        return front;
    }
    ROOM.at
}

/// Maps a title address in [`ROOM`] (`HELD`, `FED`, `NULL_TABLE`, `ZEROS`, `SINK`, `VERSIONS`) to its live card address.
#[inline]
pub(crate) fn room_card_of(title_at: u64) -> u64 {
    title_at.wrapping_add(room_card_start().wrapping_sub(ROOM.at))
}

/// Inverse of [`room_card_of`]: maps a live card address inside the graphics heap's card range back to its title address in [`ROOM`].
#[inline]
pub(crate) fn title_of_room_card(card: u64) -> Option<u64> {
    let start = room_card_start();
    let off = card.checked_sub(start)?;
    (off < ROOM.len).then_some(ROOM.at + off)
}

/// Where the card has `[at, at + len)`, whole (a `len` of 0 asks about one byte).
#[inline]
pub(crate) fn card_of(at: u64, len: u64) -> CardAt {
    // Nearly every view of the title's.
    if at.wrapping_sub(FED.at) < FED.len {
        let card = GRAPHICS.load(Acquire);
        // Its memory goes on past the title's last byte, for reads rounded up.
        if card != 0 && len <= CARD.end() - at {
            let gpu = card + (at - FED.at);
            return if VIEW_POOL.load(Acquire) != 0 && card < (1u64 << 32) { CardAt::Final(gpu) } else { at_card(at, gpu) };
        }
        return graphics_asked(at, len);
    }
    // What meshes and vertex shaders read.
    if at.wrapping_sub(PIECES.at) < PIECES.len {
        return crate::pieces::buffers::card_at(at, len).map_or(CardAt::NotMoved(HeapName::Pieces), |card| at_card(at, card));
    }
    if at.wrapping_sub(ALIAS_POOL.at) < ALIAS_POOL.len {
        let card = ALIAS.load(Relaxed);
        if card != 0 && len <= ALIAS_POOL.end() - at {
            return at_card(at, card + (at - ALIAS_POOL.at));
        }
        return copied(at, len);
    }
    if at.wrapping_sub(PAGED.at) < PAGED.len {
        return paged(at, len);
    }
    elsewhere(at, len)
}

/// Whether the card's memory at `at` (title or relocated card address) may go while the title's views of it stand. The graphics heap with the view pool before it, and the alias pool's window, are the run's.
#[inline]
pub(crate) fn may_go(at: u64) -> bool {
    let front = VIEW_POOL.load(Relaxed);
    let in_relocated = front != 0 && at.wrapping_sub(front) < FED.end() - HELD.at;
    !(at.wrapping_sub(HELD.at) < FED.end() - HELD.at || in_relocated || at.wrapping_sub(ALIAS_POOL.at) < ALIAS_POOL.len)
}

fn at_card(title: u64, card: u64) -> CardAt {
    if card == title { CardAt::Final(card) } else { CardAt::Copy(card) }
}

/// In a copy of the layer's, if at all.
fn copied(at: u64, len: u64) -> CardAt {
    super::copies::at(at, len).map_or(CardAt::NotMoved(HeapName::of(at)), CardAt::Copy)
}

fn paged(at: u64, len: u64) -> CardAt {
    let page = |at: u64| PAGES.get((at.wrapping_sub(PAGED.at) / PAGE) as usize).map_or(0, |p| p.load(Acquire));
    let (first, last) = (page(at), page(at.saturating_add(len.max(1) - 1)));
    // One range has both ends, so all of it.
    if first == 0 || first >> 32 != last >> 32 {
        return copied(at, len);
    }
    at_card(at, ((first & 0xFFFF_FFFF) << 16) | (at % PAGE))
}

/// The rest of the addresses. A range made outside the windows is a test's alone, and answered all the same.
fn elsewhere(at: u64, len: u64) -> CardAt {
    if at.wrapping_sub(HELD.at) < HELD.len {
        // The heap's own answer first, which asks the backend once.
        let _ = card_of(FED.at, 1);
        let front = VIEW_POOL.load(Acquire);
        return if front != 0 && len <= HELD.end() - at { CardAt::Final(front + (at - HELD.at)) } else { CardAt::NotMoved(HeapName::ViewPool) };
    }
    let made = super::in_range(at, |r| (len <= r.end - at).then(|| r.shadow.gpu(at))).flatten();
    made.map_or_else(|| copied(at, len), |card| at_card(at, card))
}

/// The heap is made with the backend, before any title code: its address is asked once.
#[cold]
fn graphics_asked(at: u64, len: u64) -> CardAt {
    let Some(heap) = load_graphics_heap().filter(|_| len <= CARD.end() - at) else {
        return CardAt::NotMoved(HeapName::Graphics);
    };
    let gpu = heap.card + (at - FED.at);
    if heap.usable_for_records() { CardAt::Final(gpu) } else { at_card(at, gpu) }
}

/// The card has `[start, start + len)` at `card` from now on.
pub(super) fn made(start: u64, len: u64, card: u64) {
    if start == ALIAS_POOL.at && len == ALIAS_POOL.len {
        ALIAS.store(card, Relaxed);
    } else if PAGED.holds(start, len) {
        let range = u64::from(RANGES_MADE.fetch_add(1, Relaxed) + 1) << 32;
        for (i, page) in pages(start, len).iter().enumerate() {
            page.store(range | ((card >> 16) + i as u64), Release);
        }
    }
}

/// And no more.
pub(super) fn gone(start: u64, len: u64) {
    if start == ALIAS_POOL.at && len == ALIAS_POOL.len {
        ALIAS.store(0, Relaxed);
    } else if PAGED.holds(start, len) {
        pages(start, len).iter().for_each(|page| page.store(0, Release));
    }
}

fn pages(start: u64, len: u64) -> &'static [AtomicU64] {
    let from = start - PAGED.at;
    &PAGES[(from / PAGE) as usize..(from + len).div_ceil(PAGE) as usize]
}

#[cfg(test)]
#[path = "card_of_tests.rs"]
mod tests;

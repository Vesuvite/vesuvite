//! Which buffer the card has at a title address, in two loads: a plain descriptor names a buffer, and a record only says an address.
//!
//! The title's big ranges lie in fixed windows (`vesuvite_gpu_abi::address_map`), each buffer there on whole 64 KiB and alone at its addresses. So one entry a page says it. Any other address is asked of the index of all buffers (`BdaIndex`). [`Naming`](super::addresses::Naming) asks both.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}, fence};

use ash::vk::{self, Handle as _};
use vesuvite_core::faults::{FaultCounter, FaultKind};
use vesuvite_gpu_abi::address_map::{SHADERS_REACH, WINDOWS};
use vesuvite_gpu_abi::graphics_heap::ROOM;

const PAGE: u64 = 64 << 10;
/// A run has about twenty at once, and more only on a small card.
const ROOM_FOR: usize = 4096;

static FULL: FaultCounter =
    FaultCounter::new(FaultKind::Count, "vk.final_set", "no_room_for_a_buffer").what("buffers in the title's windows that found no room in the page table; their addresses are looked up in the index of all buffers");

/// A buffer over `[start, start + len)` of card addresses.
#[derive(Default)]
struct Entry {
    /// One more at the start of a change and one more behind it, so odd in between. The entry of a page may go to another buffer and come back while somebody reads it: its number alone does not tell.
    change: AtomicU32,
    buffer: AtomicU64,
    start: AtomicU64,
    len: AtomicU64,
}

/// 8 MB of addresses, of which a run touches the pages its buffers have.
pub(super) struct TitleBuffers {
    /// By page: 0, or one more than the number of its entry.
    pages: Box<[AtomicU32]>,
    entries: Box<[Entry]>,
    /// Entries nobody has. A leaf.
    free: Mutex<Vec<u32>>,
}

fn pages_of(start: u64, len: u64) -> Option<std::ops::Range<usize>> {
    let whole = len != 0 && start.is_multiple_of(PAGE) && len.is_multiple_of(PAGE);
    let inside = ROOM.holds(start, len) || WINDOWS.iter().any(|(_, window)| window.holds(start, len));
    (whole && inside).then(|| (start / PAGE) as usize..((start + len) / PAGE) as usize)
}

fn pages_of_low_heap(start: u64, len: u64) -> Option<std::ops::Range<usize>> {
    let whole = len != 0 && start != 0 && start.is_multiple_of(PAGE) && len.is_multiple_of(PAGE);
    let low = start.checked_add(len).is_some_and(|end| end <= 1u64 << 32);
    (whole && low).then(|| (start / PAGE) as usize..((start + len) / PAGE) as usize)
}

impl TitleBuffers {
    pub(super) fn new() -> Self {
        FULL.register();
        Self {
            pages: (0..SHADERS_REACH / PAGE).map(|_| AtomicU32::new(0)).collect(),
            entries: (0..ROOM_FOR).map(|_| Entry::default()).collect(),
            free: Mutex::new((1..=ROOM_FOR as u32).rev().collect()),
        }
    }

    fn free(&self) -> std::sync::MutexGuard<'_, Vec<u32>> {
        self.free.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `buffer` is there from now on. Before anyone can learn its address.
    pub(super) fn made(&self, start: u64, len: u64, buffer: vk::Buffer) {
        self.insert_pages(pages_of(start, len), start, len, buffer);
    }

    /// Registers a relocated `< 4 GiB` graphics heap buffer in the lock-free page table.
    pub(super) fn made_low_heap(&self, start: u64, len: u64, buffer: vk::Buffer) {
        self.insert_pages(pages_of_low_heap(start, len), start, len, buffer);
    }

    fn insert_pages(&self, pages: Option<std::ops::Range<usize>>, start: u64, len: u64, buffer: vk::Buffer) {
        let Some(pages) = pages else { return };
        let Some(number) = self.free().pop() else {
            FULL.hit();
            return;
        };
        let entry = &self.entries[number as usize - 1];
        // Whoever has the number is alone with it.
        let change = entry.change.load(Relaxed);
        entry.change.store(change.wrapping_add(1), Relaxed);
        fence(Release);
        for (to, value) in [(&entry.buffer, buffer.as_raw()), (&entry.start, start), (&entry.len, len)] {
            to.store(value, Relaxed);
        }
        entry.change.store(change.wrapping_add(2), Release);
        self.pages[pages].iter().for_each(|page| page.store(number, Release));
    }

    /// And no more. No descriptor of it is made any more: its owner lets it go only when no record names it.
    pub(super) fn gone(&self, start: u64, buffer: vk::Buffer) {
        let Some(number) = self.pages.get((start / PAGE) as usize).map(|page| page.load(Acquire)).filter(|&n| n != 0) else { return };
        let entry = &self.entries[number as usize - 1];
        if (entry.start.load(Relaxed), entry.buffer.load(Relaxed)) != (start, buffer.as_raw()) {
            return;
        }
        let len = entry.len.load(Relaxed);
        let pages = pages_of(start, len).or_else(|| pages_of_low_heap(start, len)).expect("as it was made");
        self.pages[pages].iter().for_each(|page| page.store(0, Release));
        self.free().push(number);
    }

    /// The buffer that has card address `at`, the byte in it, and how many it has from there.
    #[inline]
    pub(super) fn at(&self, at: u64) -> Option<(vk::Buffer, u64, u64)> {
        let page = self.pages.get((at / PAGE) as usize)?;
        let number = page.load(Acquire);
        let entry = self.entries.get((number as usize).checked_sub(1)?)?;
        let change = entry.change.load(Acquire);
        let [buffer, start, len] = [&entry.buffer, &entry.start, &entry.len].map(|from| from.load(Relaxed));
        fence(Acquire);
        // One buffer's words, and the page is still its.
        let one = change.is_multiple_of(2) && entry.change.load(Relaxed) == change && page.load(Relaxed) == number;
        let offset = at.checked_sub(start).filter(|&offset| one && offset < len)?;
        Some((vk::Buffer::from_raw(buffer), offset, len - offset))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_gpu_abi::address_map::{ALIAS_POOL, BUFFER_HEAP, PIECES};
    use vesuvite_gpu_abi::graphics_heap::CARD;

    fn buffer(n: u64) -> vk::Buffer {
        vk::Buffer::from_raw(n)
    }

    #[test]
    fn every_byte_of_a_buffer_leads_to_it_and_none_beside_it() {
        let all = TitleBuffers::new();
        let made = [(CARD.at, CARD.len, 1), (ALIAS_POOL.at, ALIAS_POOL.len, 2), (BUFFER_HEAP.at + (1 << 20), 1 << 16, 3), (PIECES.at, 128 << 20, 4)];
        for (start, len, n) in made {
            all.made(start, len, buffer(n));
        }
        for (start, len, n) in made {
            assert_eq!(all.at(start), Some((buffer(n), 0, len)));
            assert_eq!(all.at(start + len - 1), Some((buffer(n), len - 1, 1)));
            assert_eq!([all.at(start - 1), all.at(start + len)], [None; 2], "{start:#x}");
        }
        assert_eq!([all.at(0), all.at(SHADERS_REACH), all.at(u64::MAX)], [None; 3]);
    }

    #[test]
    fn a_buffer_that_went_is_not_found_and_its_place_may_be_anothers() {
        let all = TitleBuffers::new();
        let at = PIECES.at + (128 << 20);
        for n in 1..=2 * ROOM_FOR as u64 {
            all.made(at, 1 << 20, buffer(n));
            assert_eq!(all.at(at + 5), Some((buffer(n), 5, (1 << 20) - 5)));
            all.gone(at, buffer(n + 1));
            assert!(all.at(at).is_some(), "another buffer's end");
            all.gone(at, buffer(n));
            assert_eq!(all.at(at + 5), None);
        }
    }

    #[test]
    fn what_shares_its_pages_or_lies_outside_the_windows_is_left_to_the_index() {
        let all = TitleBuffers::new();
        for (start, len) in [(PIECES.at + 256, 1 << 16), (PIECES.at, 100), (1 << 32, 1 << 20), (PIECES.end() - (1 << 16), 1 << 17), (PIECES.at, 0)] {
            all.made(start, len, buffer(9));
            assert_eq!(all.at(start), None, "{start:#x}+{len:#x}");
        }
    }

    #[test]
    fn a_look_beside_a_change_finds_the_right_buffer_or_none() {
        let all = TitleBuffers::new();
        let places = [PIECES.at, PIECES.at + (64 << 20)];
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|threads| {
            threads.spawn(|| {
                for n in 0..200_000u64 {
                    let start = places[(n % 2) as usize];
                    // The buffer's number says where it lies.
                    all.made(start, 1 << 16, buffer(1 + n % 2));
                    all.gone(start, buffer(1 + n % 2));
                }
                done.store(true, Release);
            });
            for _ in 0..3 {
                threads.spawn(|| {
                    while !done.load(Acquire) {
                        for (i, start) in places.into_iter().enumerate() {
                            assert!(all.at(start + 7).is_none_or(|found| found == (buffer(1 + i as u64), 7, (1 << 16) - 7)));
                        }
                    }
                });
            }
        });
    }
}

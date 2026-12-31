//! View heaps no shader sees. The title makes one for each of its recording contexts, with a place for every binding slot: it writes a view there at each upload, and its table fills copy the record into transient tables. The title never says that such a view ended: it writes the next one over it.
//!
//! Their places count slots as the view heap's do, but the card reads only the copies, so they are never sent. They are numbered behind the view heap's, a block of numbers at a time: a place is one number everywhere, and in one order.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Mutex, MutexGuard};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

use super::places::{PLACE_BYTES, Places};
use super::shared::{self, CardRecords};

/// Places a block has numbers for: a context of the title's has 3,128.
pub(super) const BLOCK: u32 = 4096;
pub(super) const BLOCKS: usize = 512;
/// The numbers behind the view heap's.
pub(super) const PLACES: u32 = BLOCK * BLOCKS as u32;
/// Bits of a block's word that hold its count.
const COUNT_BITS: u32 = 13;
const COUNT: u64 = (1 << COUNT_BITS) - 1;

const _: () = assert!(BLOCK as u64 <= COUNT);

pub(super) static FULL: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.cardrec", "cpu_heap_unmapped").what("view heaps no shader sees that got no places: their records say slot 0");

/// Which title memory each block of places is.
pub(super) struct CpuHeaps {
    /// The place, counted from address 0, of a block's first record, and in the low bits how many it has: one word, so no reader meets half a change. 0: free.
    blocks: [AtomicU64; BLOCKS],
    /// By block, the thread that wrote a view there last; 0: none yet. For the count alone: two threads at once may miss a change.
    threads: [AtomicU64; BLOCKS],
    /// No block from here on was ever used.
    used: AtomicUsize,
    change: Mutex<()>,
}

impl CpuHeaps {
    pub(super) const fn new() -> Self {
        Self { blocks: [const { AtomicU64::new(0) }; BLOCKS], threads: [const { AtomicU64::new(0) }; BLOCKS], used: AtomicUsize::new(0), change: Mutex::new(()) }
    }

    fn changing(&self) -> MutexGuard<'_, ()> {
        self.change.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The number, behind the view heap's, of the place at `handle`; `None` in no heap. A few loads and no lock.
    #[inline]
    pub(super) fn find(&self, handle: u64) -> Option<u32> {
        let at = handle / PLACE_BYTES;
        let inside = |word: u64| at.wrapping_sub(word >> COUNT_BITS);
        let block = self.blocks[..self.used.load(Acquire)].iter().map(|b| b.load(Acquire)).enumerate().find(|&(_, word)| inside(word) < word & COUNT);
        block.filter(|_| handle.is_multiple_of(PLACE_BYTES)).map(|(n, word)| n as u32 * BLOCK + inside(word) as u32)
    }

    /// The title address of place number `n`. Expects: its heap has not ended.
    pub(super) fn handle(&self, n: u32) -> u64 {
        let word = self.blocks[(n / BLOCK) as usize].load(Acquire);
        ((word >> COUNT_BITS) + u64::from(n % BLOCK)) * PLACE_BYTES
    }

    /// Gives the `count` records at `start` places, all or none.
    fn add(&self, start: u64, count: u32) -> bool {
        let _changing = self.changing();
        let needed = count.div_ceil(BLOCK) as usize;
        let free: Vec<usize> = (0..BLOCKS).filter(|&n| self.blocks[n].load(Acquire) == 0).take(needed).collect();
        if free.len() < needed || !start.is_multiple_of(PLACE_BYTES) {
            return false;
        }
        for (part, &n) in (0u32..).zip(&free) {
            let first = part * BLOCK;
            let word = (start / PLACE_BYTES + u64::from(first)) << COUNT_BITS | u64::from(BLOCK.min(count - first));
            self.threads[n].store(0, Relaxed);
            self.blocks[n].store(word, Release);
            self.used.fetch_max(n + 1, Release);
        }
        true
    }

    /// The blocks of the `count` records at `start` are free. Expects: every place in them empty.
    fn remove(&self, start: u64, count: u32) {
        let _changing = self.changing();
        let records = start / PLACE_BYTES..start / PLACE_BYTES + u64::from(count);
        for block in &self.blocks[..self.used.load(Acquire)] {
            let word = block.load(Acquire);
            if word != 0 && records.contains(&(word >> COUNT_BITS)) {
                block.store(0, Release);
            }
        }
    }

    /// The numbers of all places, block by block.
    fn all(&self) -> impl Iterator<Item = std::ops::Range<u32>> + '_ {
        let words = self.blocks[..self.used.load(Acquire)].iter().map(|b| b.load(Acquire));
        (0u32..).zip(words).filter(|&(_, word)| word != 0).map(|(n, word)| n * BLOCK..n * BLOCK + (word & COUNT) as u32)
    }
}

/// A number of the calling thread's own among those alive.
fn this_thread() -> u64 {
    thread_local! {
        static MINE: u8 = const { 0 };
    }
    // A thread that ends counts as none.
    MINE.try_with(|mine| std::ptr::from_ref(mine) as u64).unwrap_or(0)
}

impl Places {
    /// The calling thread writes a view at `place`: counts it if another thread wrote in that context last. Nothing for a place of the view heap.
    pub(super) fn note_thread(&self, place: u32) {
        let Some(n) = place.checked_sub(self.first_cpu()) else { return };
        let (last, me) = (&self.cpu.threads[(n / BLOCK) as usize], this_thread());
        let was = last.load(Relaxed);
        if was != me {
            last.store(me, Relaxed);
            if was != 0 {
                super::report::add(super::report::N::ThreadChanges, 1);
            }
        }
    }

    /// Blocks of places outside the view heap, and how many of their places hold something.
    pub(super) fn cpu_heaps(&self) -> (usize, usize) {
        self.cpu.all().fold((0, 0), |(blocks, held), places| {
            (blocks + 1, held + places.filter(|&n| !self.is_empty(self.first_cpu() + n)).count())
        })
    }
}

impl CardRecords {
    /// The title made a heap of `count` views at `start` that no shader sees.
    pub(super) fn cpu_heap_made(&self, start: u64, count: u32) {
        // Inside the graphics heap it has places already.
        if count == 0 || self.places.find(start).is_some() || self.places.cpu.add(start, count) {
            return;
        }
        let faults = FULL.hit();
        if should_warn_pow2(faults) {
            tracing::error!(start = format_args!("{start:#x}"), count, faults, "view records: no places for a view heap no shader sees, so its records say slot 0 (counted; said at each count that doubles)");
        }
    }

    /// That heap ends, its memory after this call: lists that hold copies of its records keep the slots until their ticket.
    pub(super) fn cpu_heap_ended(&self, start: u64, count: u32) {
        for handle in (0..u64::from(count)).map(|n| start + n * PLACE_BYTES) {
            if let Some(place) = self.places.find(handle).filter(|&place| place >= self.places.first_cpu()) {
                self.emptied(place);
            }
        }
        self.places.cpu.remove(start, count);
    }
}

/// [`CardRecords::cpu_heap_made`]; the title may make one before its view heap.
pub(in crate::descriptor) fn made(start: u64, count: u32) {
    FULL.register();
    if let Some(all) = shared::made() {
        all.cpu_heap_made(start, count);
    }
}

/// [`CardRecords::cpu_heap_ended`].
pub(in crate::descriptor) fn ended(start: u64, count: u32) {
    if let Some(all) = shared::all() {
        all.cpu_heap_ended(start, count);
    }
}

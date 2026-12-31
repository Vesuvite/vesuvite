use super::*;

/// Transient pool metadata and per-page cursor marks at last kick (0 when none since release).
pub(super) struct Pool {
    base: usize,
    pub(super) page: usize,
    marks: Box<[AtomicUsize]>,
}

impl Pool {
    /// The mark of the page at `memory`, if it is a page of the pool.
    pub(super) fn mark(&self, memory: usize) -> Option<&AtomicUsize> {
        let offset = memory.wrapping_sub(self.base);
        if offset % self.page != 0 {
            return None;
        }
        self.marks.get(offset / self.page)
    }
}

/// Detour state tracking per-heap writeback ranges and transient page marks across update and render threads.
pub(super) struct Marks {
    heaps: Mutex<[(usize, usize); 3]>,
    pool: OnceLock<Pool>,
}

pub(super) static MARKS: Marks = Marks { heaps: Mutex::new([(0, 0); 3]), pool: OnceLock::new() };

impl Marks {
    /// The write-back job wrote heap `i` back from its base to `end`.
    fn job_wrote(&self, i: usize, base: usize, end: usize) {
        self.heaps.lock().unwrap_or_else(PoisonError::into_inner)[i] = (base, end);
    }

    /// End of heap `i`'s writeback range if it matched `base`, clearing the mark either way.
    fn job_end(&self, i: usize, base: usize) -> Option<usize> {
        let (of, end) = std::mem::take(&mut self.heaps.lock().unwrap_or_else(PoisonError::into_inner)[i]);
        (of == base && base != 0).then_some(end)
    }

    /// The transient pool, once the title has made it.
    pub(super) fn pool(&self, t: &HeapEvents, image: usize) -> Option<&Pool> {
        if let Some(pool) = self.pool.get() {
            return Some(pool);
        }
        let tp = &t.transient;
        // SAFETY: title globals initialized once by `transient_pool_init` before pages are handed out.
        let (base, page, count) = unsafe {
            (
                global::<usize>(image + tp.pool_base),
                global::<u32>(image + tp.page_size) as usize,
                global::<u32>(image + tp.page_count) as usize,
            )
        };
        if base == 0 || page == 0 || count == 0 {
            return None;
        }
        let marks = (0..count).map(|_| AtomicUsize::new(0)).collect();
        let _ = self.pool.set(Pool { base, page, marks });
        self.pool.get()
    }
}

/// Detour for `xmem_cache_writeback_range(address, len)`: notes explicit writeback, updates heapfeed/marks, then calls original.
pub(super) extern "win64" fn written_back(address: usize, len: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "win64" fn(usize, usize) -> u64 = unsafe { original(WRITEBACK) };
    vesuvite_gpu::note_explicit_writeback(address, len);
    if !heapfeed::on() {
        return original(address, len);
    }
    if let Some((t, image)) = TABLE.get() {
        let f = &t.frame_heaps;
        // The job writes a frame heap back from its base on, and nothing else does.
        let job = f.written_back.iter().position(|&heap| {
            // SAFETY: the title's global, eight bytes per heap.
            let base: usize = unsafe { global(image + f.base + size_of::<u64>() * heap) };
            base != 0 && base == address
        });
        if len > 0 {
            heapfeed::written(address, len, if job.is_some() { Event::WriteBackAll } else { Event::WriteBack });
        }
        if let Some(i) = job {
            MARKS.job_wrote(i, address, address + len);
        }
    }
    original(address, len)
}

/// Detour for `frameheap_flip()`: flushes un-written-back heap ranges, card-owned heaps, transient pool, then calls original.
pub(super) extern "win64" fn flipping() -> u64 {
    // SAFETY: the function as it was.
    let original: extern "win64" fn() -> u64 = unsafe { original(FLIP) };
    crate::hooks::first_flip();
    // The tick's frame is built: its number goes to the render thread.
    vesuvite_hle::reflex::frame_built();
    if !heapfeed::on() {
        return original();
    }
    if let Some((t, image)) = TABLE.get() {
        // SAFETY: table globals for this image; update thread runs flip while render thread is idle.
        unsafe { flip_ranges(t, *image) };
        let flips = FLIPS.fetch_add(1, Ordering::Relaxed) + 1;
        if flips % FLIPS_PER_LINE == 0 {
            print_seen();
        }
        let result = original();
        // SAFETY: as above; the title fills the buffers it turned to only once this has returned.
        heapfeed::turned(&unsafe { frame_buffers(t, *image) });
        return result;
    }
    original()
}

/// The buffers of the frame heaps whose memory the title writes back, as the flip left them; caller guarantees `t` matches the laid-out image at `image`.
unsafe fn frame_buffers(t: &HeapEvents, image: usize) -> Vec<heapfeed::FrameBuffer> {
    let f = &t.frame_heaps;
    let mut buffers = Vec::with_capacity(f.written_back.len() * f.buffer_slots);
    for &heap in &f.written_back {
        // SAFETY: by the contract: per heap a count, a size and the address of the buffer it fills, and `buffer_slots` addresses.
        unsafe {
            let count = (global::<u32>(image + f.counts + size_of::<u32>() * heap) as usize).min(f.buffer_slots);
            let size = global::<u32>(image + f.sizes + size_of::<u32>() * heap) as usize;
            let filled: usize = global(image + f.base + size_of::<u64>() * heap);
            for slot in 0..count {
                let from: usize = global(image + f.buffers + f.buffer_stride * heap + size_of::<u64>() * slot);
                if from != 0 && size != 0 {
                    buffers.push(heapfeed::FrameBuffer { heap, from, to: from + size, filled: from == filled });
                }
            }
        }
    }
    buffers
}

/// Frame heap buffer names by heap and slot for diagnostics.
pub(super) const FRAME_HEAP_BUFFERS: [[&str; 3]; 6] = [
    ["frame heap 0, buffer 0", "frame heap 0, buffer 1", "frame heap 0, buffer 2"],
    ["frame heap 1, buffer 0", "frame heap 1, buffer 1", "frame heap 1, buffer 2"],
    ["frame heap 2, buffer 0", "frame heap 2, buffer 1", "frame heap 2, buffer 2"],
    ["frame heap 3, buffer 0", "frame heap 3, buffer 1", "frame heap 3, buffer 2"],
    ["frame heap 4, buffer 0", "frame heap 4, buffer 1", "frame heap 4, buffer 2"],
    ["frame heap 5, buffer 0", "frame heap 5, buffer 1", "frame heap 5, buffer 2"],
];

/// Flushes frame heap ranges; caller guarantees `t` matches the laid-out image at `image`.
pub(super) unsafe fn flip_ranges(t: &HeapEvents, image: usize) {
    let f = &t.frame_heaps;
    for (i, &heap) in f.written_back.iter().enumerate() {
        // SAFETY: eight bytes per heap; low dword of state is the bottom cursor.
        let (base, state) = unsafe {
            (
                global::<usize>(image + f.base + size_of::<u64>() * heap),
                global::<u64>(image + f.state + size_of::<u64>() * heap),
            )
        };
        let start = MARKS.job_end(i, base).unwrap_or(base);
        let end = base + (state as u32) as usize;
        if base != 0 && end > start {
            heapfeed::written(start, end - start, Event::Flip);
        }
    }
    let mut cards = Vec::with_capacity(f.cards.len() * f.buffer_slots);
    for &heap in &f.cards {
        // SAFETY: u32 per heap and heap buffer slots per contract.
        unsafe {
            let count = (global::<u32>(image + f.counts + size_of::<u32>() * heap) as usize).min(f.buffer_slots);
            let size = global::<u32>(image + f.sizes + size_of::<u32>() * heap) as usize;
            for slot in 0..count {
                let buffer: usize = global(image + f.buffers + f.buffer_stride * heap + size_of::<u64>() * slot);
                if buffer != 0 && size != 0 {
                    cards.push((buffer, buffer + size));
                }
            }
        }
    }
    heapfeed::cards_own(&cards);
    // Named heap regions (frame heaps 1..=5 and gpupool) for diagnostics.
    let mut parts = Vec::with_capacity(FRAME_HEAP_BUFFERS.len() * f.buffer_slots + 1);
    for (heap, names) in FRAME_HEAP_BUFFERS.iter().enumerate().skip(1) {
        // SAFETY: by the contract, as above.
        unsafe {
            let count = (global::<u32>(image + f.counts + size_of::<u32>() * heap) as usize).min(f.buffer_slots);
            let size = global::<u32>(image + f.sizes + size_of::<u32>() * heap) as usize;
            for (slot, &name) in names.iter().enumerate().take(count) {
                let buffer: usize = global(image + f.buffers + f.buffer_stride * heap + size_of::<u64>() * slot);
                if buffer != 0 && size != 0 {
                    parts.push(heapfeed::Region { name, from: buffer, to: buffer + size });
                }
            }
        }
    }
    // SAFETY: by the contract: the gpupool region's address and size.
    let (pool, bytes) = unsafe { (global::<usize>(image + f.gpupool), global::<u64>(image + f.gpupool_size) as usize) };
    if pool != 0 && bytes != 0 {
        parts.push(heapfeed::Region { name: "the gpupool region", from: pool, to: pool + bytes });
        heapfeed::written_back_whole(pool, pool + bytes);
    }
    heapfeed::regions(&parts);
    let tp = &t.transient;
    // SAFETY: by the contract.
    let (pool, bytes) = unsafe { (global::<usize>(image + tp.pool_base), global::<u64>(image + tp.pool_size) as usize) };
    heapfeed::transient_pool((pool, pool + bytes));
    heapfeed::flipped();
}

/// The line of what the detours saw ([`SEEN`]).
pub(super) fn print_seen() {
    let n = |i: usize| SEEN[i].load(Ordering::Relaxed);
    if n(WALK_STOPPED) > 0 {
        tracing::error!(passed = n(WALK_STOPPED), "heap events: walks past their guard since the start (expected 0)");
    }
    tracing::debug!(
        "heap events: since the start: walks past their guard {}, pages or cursors outside the \
         pool {}, marks of a page's earlier lifetime {}; bytes below the trimmed cursor at the nested enqueue: \
         kicks {}, ends of phase {}; transient bytes allocated inside an async kick {}; material binds ended while a \
         material setter ran {}, waiting for a setter of the bound material {}",
        n(WALK_STOPPED),
        n(OUTSIDE),
        n(STALE_MARK),
        n(KICK_BELOW_TRIM),
        n(END_PHASE_BELOW_TRIM),
        n(ASYNC_KICK_ALLOCATED),
        n(BIND_WHILE_SETTING),
        n(BIND_WAITED),
    );
}

/// Walks freed page chains of a submit batch; caller guarantees `batch` is valid for `t` at `image`.
pub(super) unsafe fn walk_freed(t: &HeapEvents, image: usize, batch: usize, each: impl FnMut(Option<&Pool>, usize, usize)) {
    let tp = &t.transient;
    // SAFETY: by the contract.
    unsafe { walk_pages(t, image, batch, tp.entry_freed_at, tp.page_next_at, each) };
}

/// Walks one page chain (`head_at`/`next_at`) across a batch's entries; same safety contract as `walk_freed`.
pub(super) unsafe fn walk_pages(
    t: &HeapEvents,
    image: usize,
    batch: usize,
    head_at: usize,
    next_at: usize,
    mut each: impl FnMut(Option<&Pool>, usize, usize),
) {
    let tp = &t.transient;
    let pool = MARKS.pool(t, image);
    // SAFETY: by the contract, the title's global.
    let page = pool.map_or_else(|| unsafe { global::<u32>(image + tp.page_size) } as usize, |p| p.page);
    if batch == 0 || page == 0 {
        return;
    }
    // A page is on one chain at a time.
    let most = pool.map_or(WALK_GUARD, |p| p.marks.len());
    let chain = Chain { entry_next_at: tp.entry_next_at, head_at, next_at, memory_at: tp.page_memory_at };
    // SAFETY: by the contract: the batch's entries and page chains, each ending at 0, a link read only when not 0.
    let read = |at: usize| unsafe { load::<usize>(at) };
    match walk_chain(read, read(batch + tp.batch_entries_at), chain, most, |memory| each(pool, memory, page)) {
        Ok(()) => {}
        Err(Passed::Entries(n)) => {
            walk_guard_passed("a batch's entries", n, WALK_GUARD);
        }
        Err(Passed::Pages(n)) => {
            walk_guard_passed("a batch's page chains", n, most);
        }
    }
}

/// Where a walk of page chains passed its guard: the entries or the pages it had reached.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Passed {
    Entries(usize),
    Pages(usize),
}

/// The offsets of a batch's entry links and of one of their page chains.
#[derive(Clone, Copy)]
pub(super) struct Chain {
    pub(super) entry_next_at: usize,
    pub(super) head_at: usize,
    pub(super) next_at: usize,
    pub(super) memory_at: usize,
}

/// Each page's memory on the chains of the entries from `entry` on, through `read` (a title word at an address): `Err` once more than [`WALK_GUARD`] entries or `most` pages are reached (a loop in the links), the pages before it told.
pub(super) fn walk_chain(
    read: impl Fn(usize) -> usize,
    mut entry: usize,
    c: Chain,
    most: usize,
    mut each: impl FnMut(usize),
) -> Result<(), Passed> {
    let (mut entries, mut pages) = (0, 0);
    while entry != 0 {
        entries += 1;
        if entries > WALK_GUARD {
            return Err(Passed::Entries(entries));
        }
        let mut record = read(entry + c.head_at);
        while record != 0 {
            pages += 1;
            if pages > most {
                return Err(Passed::Pages(pages));
            }
            each(read(record + c.memory_at));
            record = read(record + c.next_at);
        }
        entry = read(entry + c.entry_next_at);
    }
    Ok(())
}

/// Releases each page on a batch's freed chains; same safety contract as `walk_freed`.
pub(super) unsafe fn release_freed(t: &HeapEvents, image: usize, batch: usize) {
    // SAFETY: by the contract.
    unsafe { walk_freed(t, image, batch, release_page) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    const C: Chain = Chain { entry_next_at: 0, head_at: 8, next_at: 0, memory_at: 8 };

    fn reader(words: &HashMap<usize, usize>) -> impl Fn(usize) -> usize + '_ {
        |at| words.get(&at).copied().unwrap_or(0)
    }

    #[test]
    fn a_chain_walk_tells_every_page_of_every_entry() {
        let words = HashMap::from([(0x100, 0x200), (0x108, 0x1000), (0x208, 0x2000), (0x1008, 0xa000), (0x1000, 0x1100), (0x1108, 0xb000), (0x2008, 0xc000)]);
        let mut told = Vec::new();
        assert_eq!(walk_chain(reader(&words), 0x100, C, 8, |m| told.push(m)), Ok(()));
        assert_eq!(told, [0xa000, 0xb000, 0xc000]);
    }

    #[test]
    fn a_looping_page_chain_is_an_error_not_a_quiet_stop() {
        let words = HashMap::from([(0x108, 0x1000), (0x1000, 0x1000), (0x1008, 0xa000)]);
        let mut told = 0;
        assert_eq!(walk_chain(reader(&words), 0x100, C, 4, |_| told += 1), Err(Passed::Pages(5)));
        assert_eq!(told, 4);
    }

    #[test]
    fn a_looping_entry_chain_is_an_error() {
        let words = HashMap::from([(0x100, 0x100)]);
        assert_eq!(walk_chain(reader(&words), 0x100, C, 4, |_| {}), Err(Passed::Entries(WALK_GUARD + 1)));
    }
}

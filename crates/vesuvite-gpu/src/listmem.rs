//! Memory a command list hands out (`AllocateFromCommandAllocatorX`): card memory the title writes in place and the card reads at the same address, the list's until it is reset and everything that ran it has finished.
//!
//! A pool, not a ring: lists finish out of order and some are recorded and never sent. Segments of [`SEGMENT`] bytes (`crate::fixed`), each cut into [`GRANULE`]s; a list takes [`PER_LIST`] granules at a time and hands out from them in order ([`Chunk`]). A chunk the list lets go rests until its ticket is reached (`crate::frame::retire`), then its granules are free again.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::MemoryKind;
use vesuvite_gpu_abi::address_map::LIST_MEMORY;

/// Where the range starts: its window in the address map.
pub const AT: usize = LIST_MEMORY.at as usize;
/// The range's bytes: [`SEGMENTS`] segments, reserved by the front end and backed as they are needed.
pub const LEN: usize = SEGMENTS * SEGMENT;

const SEGMENTS: usize = 16;
const SEGMENT: usize = 16 << 20;
const GRANULE: usize = 64 << 10;
const GRANULES: usize = SEGMENT / GRANULE;
const PER_LIST: usize = 4;
/// As PengVIn's `d3d12x/list.rs` `allocate_upload`: a constant view may start at any hand-out.
const LEAST_ALIGNMENT: usize = 256;

/// Segments of zeros behind the last one lists get memory from, all in RAM: a shader reads a table bound by address with no size, and wrong data of the title's may carry it that far.
const BEHIND: usize = (vesuvite_gpu_abi::push_plan::ROOT_VIEW_TAIL as usize).div_ceil(SEGMENT);

const _: () = assert!(LEN as u64 == LIST_MEMORY.len && BEHIND < SEGMENTS);

/// What [`zero`] stores at a time.
const VECTOR: usize = 32;

/// Zeroes `len` bytes with streaming stores: the memory is the card's, and what `memset` may choose (`rep stosb`) is far slower there.
///
/// # Safety
/// `[to, to + len)` is ours to write, both on [`VECTOR`] bytes, and the processor has AVX.
#[target_feature(enable = "avx")]
unsafe fn zero(to: *mut u8, len: usize) {
    use std::arch::x86_64::{__m256i, _mm_sfence, _mm256_setzero_si256, _mm256_stream_si256};
    for at in (0..len).step_by(VECTOR) {
        // SAFETY: as the function's.
        unsafe { _mm256_stream_si256(to.add(at).cast::<__m256i>(), _mm256_setzero_si256()) };
    }
    _mm_sfence();
}

static POOL: OnceLock<Arc<Pool>> = OnceLock::new();

static REFUSED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.list_memory", "refused").what("memory a list asked for and was not given");

/// The front end reserved the range at `at`, [`LEN`] bytes, right after the backend was made. The first segment is made now, not at the first ask: the card has no more memory the CPU can map once the game holds about 8 GiB that it cannot. An error if it could not be made: no list would get memory.
pub fn open(at: usize) -> Result<(), String> {
    tracing::debug!(at = format_args!("{at:#x}"), len = LEN, "list memory: its address range is reserved");
    let made = POOL.get_or_init(|| Pool::new(at, Box::new(Host))).grow();
    made.then_some(()).ok_or_else(|| format!("command lists get no memory at {at:#x}: the first {} MiB of it could not be made ({})", (1 + BEHIND) * SEGMENT >> 20, crate::fixed::why_not_made()))
}

/// Whether lists have memory of their own: [`open`] made a segment.
pub(crate) fn made() -> bool {
    POOL.get().is_some_and(|pool| !pool.lock().is_empty())
}

/// The range could not be reserved: every list's ask is refused (said, counted).
pub fn not_reserved() {
    let refused = REFUSED.hit();
    tracing::error!(
        refused,
        at = format_args!("{AT:#x}"),
        len = LEN,
        "list memory: its address range could not be reserved; lists get no memory"
    );
}

/// Granules taken from the pool the front end opened.
#[cfg(test)]
pub(crate) fn taken_for_test() -> u64 {
    POOL.get().map_or(0, |pool| pool.taken.load(Relaxed))
}

/// What the pool asks of the card.
trait Card: Send + Sync {
    /// Makes `[at, at + len)` in `kind`'s memory.
    fn range(&self, at: usize, len: usize, kind: MemoryKind) -> Result<(), crate::fixed::MakeRefused>;
    /// Whether [`crate::fixed::ram_is_the_way`]: then no segment is asked of the card's memory.
    fn ram_alone(&self) -> bool;
    /// Lets `rest` go once no list and no submission of now can read its granules.
    fn retire(&self, rest: Rest);
}

struct Host;

impl Card for Host {
    fn range(&self, at: usize, len: usize, kind: MemoryKind) -> Result<(), crate::fixed::MakeRefused> {
        crate::fixed::make_checked(crate::fixed::Heap::List, at as u64, len as u64, kind)
    }
    fn ram_alone(&self) -> bool {
        crate::fixed::ram_is_the_way()
    }
    fn retire(&self, rest: Rest) {
        crate::frame::retire(rest);
    }
}

/// A segment's granules, one bit each: set while taken.
#[derive(Clone, Copy, Default)]
struct Bits([u64; GRANULES / 64]);

impl Bits {
    fn taken(&self, i: usize) -> bool {
        self.0[i / 64] >> (i % 64) & 1 != 0
    }

    fn set(&mut self, first: usize, count: usize, on: bool) {
        for i in first..first + count {
            debug_assert_ne!(self.taken(i), on, "granule {i} taken or given twice");
            self.0[i / 64] ^= 1 << (i % 64);
        }
    }

    /// The first `count` free granules together whose first is a multiple of `step`.
    fn run(&self, count: usize, step: usize) -> Option<usize> {
        (0..=GRANULES.checked_sub(count)?).step_by(step).find(|&first| (first..first + count).all(|i| !self.taken(i)))
    }
}

struct Pool {
    at: usize,
    card: Box<dyn Card>,
    segments: Mutex<Vec<Bits>>,
    /// Of `segments`, those in RAM instead of the card's memory.
    in_ram: AtomicU64,
    /// Whether each segment made is in RAM, [`BEHIND`] more than `segments` has. Held while one is made: a driver call, with `segments` free for the lists that need none.
    making: Mutex<Vec<bool>>,
    calls: AtomicU64,
    bytes: AtomicU64,
    /// Granules taken now, the most ever, and those of them that wait for their ticket.
    taken: AtomicU64,
    peak: AtomicU64,
    waiting: AtomicU64,
}

/// Granules of a pool, free again when dropped.
pub(crate) struct Rest {
    pool: Arc<Pool>,
    first: usize,
    count: usize,
}

impl Drop for Rest {
    fn drop(&mut self) {
        self.pool.lock()[self.first / GRANULES].set(self.first % GRANULES, self.count, false);
        self.pool.waiting.fetch_sub(self.count as u64, Relaxed);
        self.pool.taken.fetch_sub(self.count as u64, Relaxed);
    }
}

/// Granules a list holds; dropped, they wait for the lists and submissions of then.
pub(crate) struct Chunk {
    pool: Arc<Pool>,
    first: usize,
    count: usize,
    /// Bytes handed out from its start.
    used: usize,
}

impl Drop for Chunk {
    fn drop(&mut self) {
        self.pool.waiting.fetch_add(self.count as u64, Relaxed);
        self.pool.card.retire(Rest { pool: self.pool.clone(), first: self.first, count: self.count });
    }
}

impl Chunk {
    /// `size` bytes on `alignment` from what is left of it: their address.
    fn take(&mut self, size: usize, alignment: usize) -> Option<usize> {
        let start = self.pool.at + self.first * GRANULE;
        let at = (start + self.used).checked_next_multiple_of(alignment)?;
        let end = at.checked_add(size)?;
        (end <= start + self.count * GRANULE).then(|| {
            self.used = end - start;
            at
        })
    }
}

impl Pool {
    fn new(at: usize, card: Box<dyn Card>) -> Arc<Self> {
        let count = || AtomicU64::new(0);
        Arc::new(Self {
            at,
            card,
            segments: Mutex::default(),
            in_ram: count(),
            making: Mutex::default(),
            calls: count(),
            bytes: count(),
            taken: count(),
            peak: count(),
            waiting: count(),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Vec<Bits>> {
        self.segments.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Zeroed memory for a list that holds `chunks`; none if the request or the pool cannot (said, counted).
    fn allocate(self: &Arc<Self>, chunks: &mut Vec<Chunk>, size: usize, alignment: usize) -> Option<usize> {
        self.calls.fetch_add(1, Relaxed);
        self.bytes.fetch_add(size as u64, Relaxed);
        let align = alignment.max(LEAST_ALIGNMENT);
        if size > SEGMENT || !align.is_power_of_two() || align > SEGMENT {
            return self.refuse(size, alignment, "over a segment, or the alignment is no power of two");
        }
        let shared = PER_LIST * GRANULE;
        let own = size.next_multiple_of(align) > shared;
        let at = chunks.last_mut().filter(|_| !own).and_then(|c| c.take(size, align)).or_else(|| {
            let count = if own { size.div_ceil(GRANULE) } else { PER_LIST };
            let mut chunk = self.chunk(count, align.div_ceil(GRANULE))?;
            let at = chunk.take(size, align);
            // The chunk handed out from stays last: one of its own goes below it.
            let place = if own { chunks.len().saturating_sub(1) } else { chunks.len() };
            chunks.insert(place, chunk);
            at
        });
        let Some(at) = at else {
            return self.refuse(size, alignment, "the pool is used up, or a segment could not be made");
        };
        // SAFETY: inside a chunk of this list's, over a segment that is mapped and written by no one else; the whole vectors end inside the chunk, whose length and hand-outs are on 256 bytes, and the title needs AVX2 itself.
        unsafe { zero(at as *mut u8, size.next_multiple_of(VECTOR)) };
        Some(at)
    }

    /// `count` free granules together, the first on `step`, from a new segment if no other has them.
    fn chunk(self: &Arc<Self>, count: usize, step: usize) -> Option<Chunk> {
        loop {
            let had = self.lock().len();
            if let Some(first) = self.find(count, step) {
                return Some(self.taken(first, count));
            }
            if !self.grow_past(had) {
                return None;
            }
        }
    }

    /// A segment more for lists, the first in the card's memory if that can be had, later ones in RAM at their addresses (both said): during play the card has none left that the CPU can map.
    fn grow(&self) -> bool {
        let had = self.lock().len();
        self.grow_past(had)
    }

    /// [`Self::grow`], unless another thread did since there were `had` segments. Lists get it once all that must lie behind it is made.
    fn grow_past(&self, had: usize) -> bool {
        let mut made = self.making.lock().unwrap_or_else(|e| e.into_inner());
        let n = self.lock().len();
        if n != had {
            return true;
        }
        // Coalesce startup shared-RAM segments into one capture-replay buffer to avoid WDDM VA-table fragmentation.
        if made.is_empty() && self.card.ram_alone() {
            let count = 1 + BEHIND;
            let total = count * SEGMENT;
            match self.card.range(self.at, total, MemoryKind::Shared) {
                Ok(()) => {
                    // SAFETY: `total` bytes just made, mapped at `self.at`, written by nobody else yet.
                    unsafe { zero(self.at as *mut u8, total) };
                    made.extend(std::iter::repeat_n(true, count));
                }
                Err(err) if err.address_refused => {
                    tracing::warn!(
                        at = format_args!("{:#x}", self.at),
                        len = total,
                        why = crate::fixed::why_not_made(),
                        "list memory: coalesced startup shared-RAM range refused by card address; falling back to per-segment ranges"
                    );
                }
                Err(_) => return false,
            }
        }
        while made.len() <= n + BEHIND {
            let Some(in_ram) = self.make(made.len()) else { return false };
            made.push(in_ram);
        }
        self.in_ram.fetch_add(u64::from(made[n]), Relaxed);
        if n != 0 {
            tracing::warn!(segments = n + 1, "list memory: the segments before are used up, lists get another in RAM");
        }
        self.lock().push(Bits::default());
        true
    }

    /// Makes segment `n` and zeroes it; whether it is in RAM. None if the range has no more or it could not be made.
    fn make(&self, n: usize) -> Option<bool> {
        let at = self.at + n * SEGMENT;
        let ram_alone = self.card.ram_alone();
        let in_ram = n < SEGMENTS && (n != 0 || ram_alone || self.card.range(at, SEGMENT, MemoryKind::CardMapped).is_err());
        if n == SEGMENTS || in_ram && self.card.range(at, SEGMENT, MemoryKind::Shared).is_err() {
            return None;
        }
        if in_ram && n == 0 && !ram_alone {
            tracing::error!(at = format_args!("{at:#x}"), "list memory: its first segment is in RAM, the card gave no memory the CPU can map");
        }
        // SAFETY: a segment just made, mapped at its address, that nobody else knows of; the title needs AVX2 itself.
        unsafe { zero(at as *mut u8, SEGMENT) };
        Some(in_ram)
    }

    fn find(&self, count: usize, step: usize) -> Option<usize> {
        self.lock().iter_mut().enumerate().find_map(|(n, bits)| {
            let first = bits.run(count, step)?;
            bits.set(first, count, true);
            Some(n * GRANULES + first)
        })
    }

    fn taken(self: &Arc<Self>, first: usize, count: usize) -> Chunk {
        let taken = self.taken.fetch_add(count as u64, Relaxed) + count as u64;
        self.peak.fetch_max(taken, Relaxed);
        Chunk { pool: self.clone(), first, count, used: 0 }
    }

    fn refuse(&self, size: usize, alignment: usize, why: &'static str) -> Option<usize> {
        let refused = REFUSED.hit();
        if should_warn_pow2(refused) {
            tracing::error!(
                size,
                alignment,
                segments = self.lock().len(),
                granules_taken = self.taken.load(Relaxed),
                granules_waiting = self.waiting.load(Relaxed),
                refused,
                why,
                "list memory: a list got none (counted; said at each count that doubles)"
            );
        }
        None
    }

    fn line(&self) -> String {
        let [reads, read_bytes] = crate::fixed::cpu_read_totals();
        let of = |c: &AtomicU64| c.load(Relaxed);
        format!(
            "list_memory: calls={} bytes={} peak_granules={} of={GRANULES} waiting_for_ticket={} segments={} in_ram={} address_refused={} \
             refused={} cpu_reads={reads} cpu_read_bytes={read_bytes}",
            of(&self.calls),
            of(&self.bytes),
            of(&self.peak),
            of(&self.waiting),
            self.lock().len(),
            of(&self.in_ram),
            crate::fixed::Heap::List.elsewhere().get(),
            REFUSED.get(),
        )
    }
}

/// `size` zeroed bytes on `alignment` (at least [`LEAST_ALIGNMENT`]) for the list that holds `chunks`.
pub(crate) fn allocate(chunks: &mut Vec<Chunk>, size: usize, alignment: usize) -> Option<usize> {
    match POOL.get() {
        Some(pool) => pool.allocate(chunks, size, alignment),
        None => {
            let refused = REFUSED.hit();
            if should_warn_pow2(refused) {
                tracing::error!(size, alignment, refused, "list memory: a list got none, no address range was reserved (counted)");
            }
            None
        }
    }
}

/// The title wrote the chunks' memory on this thread: the writes leave its write-combining buffers before the list can be sent.
pub(crate) fn written(chunks: &[Chunk]) {
    if !chunks.is_empty() {
        // SAFETY: SSE is part of x86-64.
        unsafe { std::arch::x86_64::_mm_sfence() };
    }
}

/// The memory line of every ten seconds, the counts since the start.
pub(crate) fn memory_line() {
    match POOL.get() {
        Some(pool) => tracing::info!("{}", pool.line()),
        None => tracing::error!("list_memory: no address range was reserved, refused={}", REFUSED.get()),
    }
}

#[cfg(test)]
#[path = "listmem_tests.rs"]
mod tests;

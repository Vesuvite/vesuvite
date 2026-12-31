//! Readback objects: the buffers the title creates with the readback mark
//! (bit 2 of the GPU's kind, `(mem_flags >> 3) & 2`) and a GPU-write bind,
//! in either heap: the members of the readback rings `gbuf_readback_create`
//! 0x141D40F90 makes. The GPU
//! writes them
//! (shaders through UAV views, copies into the ring's write slot), the
//! title marks the write at its recording (`gbuf_readback_mark_written`,
//! a frame stamp, no fence) and reads the member 2 to 3 frames later
//! through `gbuf_readback_try_lock` (a `tex_lock` of mode 1, a Map for
//! reading) [V].
//!
//! Each is the GPU's from its creation to its release (taken at
//! `crate::wcheap::registering`): one card buffer, never refreshed from
//! title memory, never asked about, snapshotted or compared. The ranges the
//! lists of a submission declare written in it are copied behind the
//! submission ([`copies`], in the list `super::behind` records) and land at
//! the title's address once it has run ([`land`]), as the layer's own write.
//! A read lock waits for nothing: it finds the newest copy landed, and is
//! counted by what it finds ([`locked`]).
//!
//! The CPU writes one kind of them: the vfx triangle collection's members
//! (`pass_vfx_triangle_collection_create_q`, 2000 x 4 B, GPU's kind 3),
//! into which `sub_141F79B60` copies the CPU's records while it holds the
//! read lock, before `sub_1401DB890` unlocks it; the next GPU use of the
//! member reads them [V]. So at each lock's close, title memory that differs from its state when the lock opened (a landing under it moves that) goes up whole to the card
//! ahead of the next submission ([`closing`]).

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, RwLock};
#[cfg(feature = "diagnostics")]
use std::sync::{OnceLock, Weak};

use vesuvite_gpu_abi::{BufferId, CmdListHandle, CopyBufferRegion, LegacyBarrier, MemoryKind, MemoryPool};

use super::parts::{Laps, Part};
use crate::host::{Host, HostList};
use crate::shadow::{Shadow, joined};

type HostBuffer = crate::host::OwnedBuffer;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

pub(crate) const READBACK_MEMORY_KIND: MemoryKind = MemoryKind::ReadBack;
pub(crate) const READBACK_MEMORY_POOL: MemoryPool = MemoryPool::ReadBack;
const POOL_MIN_BYTES: u64 = 4 << 10;
const POOL_MAX_BYTES: u64 = 4 << 20;
const POOL_MAX_TOTAL_BYTES: u64 = 64 << 20;
const POOL_MAX_PER_BUCKET: usize = 64;

#[inline]
fn pool_bucket_size(len: u64) -> Option<u64> {
    let want = len.max(POOL_MIN_BYTES);
    if want > POOL_MAX_BYTES {
        return None;
    }
    Some(want.next_power_of_two())
}

struct PoolEntry<B> {
    buffer: B,
    mapped_ptr: usize,
    last_submission: u64,
}

struct ReadbackSlot<B> {
    buffer: B,
    mapped_ptr: usize,
    capacity: u64,
    pooled: bool,
}

struct ReadbackPool<B> {
    buckets: BTreeMap<u64, Vec<PoolEntry<B>>>,
    retained_bytes: u64,
    hits: u64,
    misses: u64,
    recycled: u64,
}

impl<B> ReadbackPool<B> {
    const fn new() -> Self {
        Self { buckets: BTreeMap::new(), retained_bytes: 0, hits: 0, misses: 0, recycled: 0 }
    }

    fn acquire(
        &mut self,
        len: u64,
        finished: u64,
        make: impl FnOnce(u64) -> Option<(B, usize)>,
    ) -> Option<ReadbackSlot<B>> {
        if let Some(bucket) = pool_bucket_size(len) {
            if let Some(list) = self.buckets.get_mut(&bucket)
                && let Some(idx) = list.iter().position(|e| e.last_submission <= finished)
            {
                let entry = list.swap_remove(idx);
                self.retained_bytes = self.retained_bytes.saturating_sub(bucket);
                self.hits += 1;
                return Some(ReadbackSlot {
                    buffer: entry.buffer,
                    mapped_ptr: entry.mapped_ptr,
                    capacity: bucket,
                    pooled: true,
                });
            }
            self.misses += 1;
            let (buffer, mapped_ptr) = make(bucket)?;
            return Some(ReadbackSlot { buffer, mapped_ptr, capacity: bucket, pooled: true });
        }
        self.misses += 1;
        let alloc = len.max(1);
        let (buffer, mapped_ptr) = make(alloc)?;
        Some(ReadbackSlot { buffer, mapped_ptr, capacity: alloc, pooled: false })
    }

    fn recycle(&mut self, slot: ReadbackSlot<B>, submission: u64) -> Vec<B> {
        let mut evicted = Vec::new();
        if !slot.pooled || slot.capacity > POOL_MAX_TOTAL_BYTES {
            evicted.push(slot.buffer);
            return evicted;
        }
        if self.buckets.get(&slot.capacity).is_some_and(|list| list.len() >= POOL_MAX_PER_BUCKET) {
            evicted.push(slot.buffer);
            return evicted;
        }
        if self.retained_bytes.saturating_add(slot.capacity) > POOL_MAX_TOTAL_BYTES {
            for (&cap, list) in self.buckets.iter_mut().rev() {
                if cap <= slot.capacity {
                    break;
                }
                while !list.is_empty() && self.retained_bytes.saturating_add(slot.capacity) > POOL_MAX_TOTAL_BYTES {
                    let oldest_idx = list
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, e)| e.last_submission)
                        .map_or(0, |(i, _)| i);
                    let removed = list.swap_remove(oldest_idx);
                    self.retained_bytes = self.retained_bytes.saturating_sub(cap);
                    evicted.push(removed.buffer);
                }
                if self.retained_bytes.saturating_add(slot.capacity) <= POOL_MAX_TOTAL_BYTES {
                    break;
                }
            }
        }
        if self.retained_bytes.saturating_add(slot.capacity) > POOL_MAX_TOTAL_BYTES {
            evicted.push(slot.buffer);
            return evicted;
        }
        self.buckets.entry(slot.capacity).or_default().push(PoolEntry {
            buffer: slot.buffer,
            mapped_ptr: slot.mapped_ptr,
            last_submission: submission,
        });
        self.retained_bytes = self.retained_bytes.saturating_add(slot.capacity);
        self.recycled += 1;
        evicted
    }
}

static READBACK_POOL: Mutex<ReadbackPool<HostBuffer>> = Mutex::new(ReadbackPool::new());

fn acquire_pooled_slot(len: u64, start: usize) -> Option<ReadbackSlot<HostBuffer>> {
    #[cfg(not(any(debug_assertions, feature = "diagnostics")))]
    let _ = start;
    let finished = crate::host::finished();
    let mut pool = READBACK_POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.acquire(len, finished, |alloc_bytes| {
        let backend = crate::backend::backend()?;
        let buffer = backend
            .create_buffer(READBACK_MEMORY_KIND, READBACK_MEMORY_POOL, alloc_bytes, false, false)
            .ok()?;
        let Some(ptr) = backend.buffer_mapped_ptr(buffer) else {
            backend.destroy_buffer(buffer);
            return None;
        };
        #[cfg(any(debug_assertions, feature = "diagnostics"))]
        backend.set_buffer_debug_name(
            buffer,
            &format!("readback pool {:#x}+{:#x} (host-cached)", start, alloc_bytes),
        );
        add(BUFFERS, 1);
        add(BUFFER_BYTES, alloc_bytes);
        Some((crate::host::OwnedBuffer::new(buffer), ptr as usize))
    })
}

fn recycle_pooled_slot(slot: ReadbackSlot<HostBuffer>, submission: u64) {
    let evicted = READBACK_POOL.lock().unwrap_or_else(|e| e.into_inner()).recycle(slot, submission);
    drop(evicted);
}

#[cfg(feature = "diagnostics")]
fn readback_check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VSV_READBACK_CHECK").is_some_and(|v| v == "1"))
}

pub(crate) struct Readback {
    pub(crate) start: usize,
    pub(crate) len: usize,
    #[cfg(feature = "diagnostics")]
    coherent: bool,
    alive: Mutex<bool>,
    alive_flag: AtomicBool,
    #[cfg(feature = "diagnostics")]
    copy: Mutex<Weak<Shadow>>,
    in_air: Mutex<VecDeque<u64>>,
    landed_sent: AtomicU64,
    sent: AtomicU64,
    seq: AtomicU64,
    open_locks: AtomicU32,
    bracket: Mutex<Bracket>,
    #[cfg(feature = "diagnostics")]
    hash: Mutex<Option<[u8; 32]>>,
    #[cfg(feature = "diagnostics")]
    landings: AtomicU64,
    #[cfg(feature = "diagnostics")]
    reads: [AtomicU64; FOUND],
    #[cfg(feature = "diagnostics")]
    cpu_writes: AtomicU64,
    #[cfg(feature = "diagnostics")]
    verify: Mutex<Option<([u8; 32], u64, u64)>>,
    #[cfg(feature = "diagnostics")]
    verified: AtomicU64,
    #[cfg(feature = "diagnostics")]
    checked: AtomicU64,
    #[cfg(feature = "diagnostics")]
    said: AtomicBool,
}

/// What a read lock found.
#[cfg(feature = "diagnostics")]
const FOUND: usize = 4;

/// The title's open locks on one object.
#[derive(Default)]
struct Bracket {
    depth: u32,
    /// Fast hash of title memory when the outermost lock opened (or as a landing under it left it); `None`: unjudgeable.
    baseline: Option<u64>,
}

/// What a lock's close found.
#[derive(Debug, PartialEq, Eq)]
enum Close {
    NotJudged,
    Unchanged,
    Written,
}

impl Readback {
    fn new(start: usize, len: usize, coherent: bool) -> Self {
        #[cfg(not(feature = "diagnostics"))]
        let _ = coherent;
        Self {
            start,
            len,
            #[cfg(feature = "diagnostics")]
            coherent,
            alive: Mutex::new(true),
            alive_flag: AtomicBool::new(true),
            #[cfg(feature = "diagnostics")]
            copy: Mutex::new(Weak::new()),
            in_air: Mutex::default(),
            landed_sent: AtomicU64::new(0),
            sent: AtomicU64::new(0),
            seq: AtomicU64::new(0),
            open_locks: AtomicU32::new(0),
            bracket: Mutex::default(),
            #[cfg(feature = "diagnostics")]
            hash: Mutex::new(None),
            #[cfg(feature = "diagnostics")]
            landings: AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            reads: [const { AtomicU64::new(0) }; FOUND],
            #[cfg(feature = "diagnostics")]
            cpu_writes: AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            verify: Mutex::new(None),
            #[cfg(feature = "diagnostics")]
            verified: AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            checked: AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            said: AtomicBool::new(false),
        }
    }

    fn lock_bracket(&self) -> std::sync::MutexGuard<'_, Bracket> {
        self.bracket.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Title memory's fast hash, if no landing is writing it and it is readable.
    fn settled_hash(&self) -> Option<u64> {
        let seq = self.seq.load(Relaxed);
        if seq % 2 != 0 {
            return None;
        }
        fast_title_hash(self).filter(|_| self.seq.load(Relaxed) == seq)
    }

    fn lock_opened(&self) {
        let mut b = self.lock_bracket();
        b.depth += 1;
        self.open_locks.store(b.depth, Release);
        if b.depth == 1 {
            b.baseline = self.settled_hash();
        }
    }

    fn lock_closed(&self) -> Close {
        let mut b = self.lock_bracket();
        if b.depth == 0 {
            return Close::NotJudged;
        }
        b.depth -= 1;
        self.open_locks.store(b.depth, Release);
        let now = self.settled_hash();
        let before = if b.depth == 0 { b.baseline.take() } else { std::mem::replace(&mut b.baseline, now) };
        match (before, now) {
            (Some(before), Some(now)) if before == now => Close::Unchanged,
            (Some(_), Some(_)) => Close::Written,
            _ => Close::NotJudged,
        }
    }

    fn landing_begins(&self) {
        self.seq.fetch_add(1, Release);
    }

    fn landing_ends(&self) {
        if self.open_locks.load(Acquire) > 0 {
            let mut b = self.lock_bracket();
            if b.depth > 0 {
                b.baseline = fast_title_hash(self);
            }
        }
        self.seq.fetch_add(1, Release);
    }

    fn lock_alive(&self) -> std::sync::MutexGuard<'_, bool> {
        self.alive.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn copy_made(&self, shadow: &Arc<Shadow>) {
        #[cfg(feature = "diagnostics")]
        {
            *self.copy.lock().unwrap_or_else(|e| e.into_inner()) = Arc::downgrade(shadow);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = shadow;
    }

    fn acquire_slot(&self, _host: &Host) -> Option<ReadbackSlot<HostBuffer>> {
        acquire_pooled_slot(self.len as u64, self.start)
    }
}

pub(super) fn any_objects() -> bool {
    ANY.load(Relaxed)
}

/// By start; they do not overlap.
static OBJECTS: RwLock<BTreeMap<usize, Arc<Readback>>> = RwLock::new(BTreeMap::new());
/// Whether any was made (one relaxed load at every lock otherwise).
static ANY: AtomicBool = AtomicBool::new(false);

fn objects() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, Arc<Readback>>> {
    OBJECTS.read().unwrap_or_else(|e| e.into_inner())
}

fn objects_mut() -> std::sync::RwLockWriteGuard<'static, BTreeMap<usize, Arc<Readback>>> {
    OBJECTS.write().unwrap_or_else(|e| e.into_inner())
}

// ----- Counts (since the start) -----

const MADE: usize = 0; // + heap (0 write-combined, 1 coherent)
const MADE_BYTES: usize = 2; // + heap
const RELEASED: usize = 4;
const OVER: usize = 5;
const WRITER_SUBMISSIONS: usize = 6;
const COPIES: usize = 7;
const COPY_BYTES: usize = 8;
const NO_BUFFER: usize = 9;
const NO_LIST: usize = 10;
const BUFFERS: usize = 11;
const BUFFER_BYTES: usize = 12;
const LANDED: usize = 13;
const LANDED_BYTES: usize = 14;
const LATENCY_FRAMES: usize = 15;
const LATENCY_MOST: usize = 16;
const GONE: usize = 17;
const NOT_MAPPED: usize = 18;
/// Read locks: every copy sent had landed; a newer copy in the air with
/// the last landed sent up to 1, 2, 3 or more frames before; a copy in the
/// air and none landed; no copy ever sent (the GPU never wrote it).
const READ_CURRENT: usize = 19;
const READ_IN_AIR: usize = 20; // + 0..3
const READ_NOTHING: usize = 23;
const READ_NEVER: usize = 24;
const WRITE_LOCKS: usize = 25;
/// At a lock's close: title memory as the layer left it; differing (a CPU
/// write), sent up whole, and its bytes; of them with a copy in the air;
/// of them before the copy was made (sent when it is); not judged (a
/// landing under way, not readable).
const CLOSES: usize = 26;
const CLOSE_UNCHANGED: usize = 27;
const CPU_WRITES: usize = 28;
const CPU_WRITE_BYTES: usize = 29;
const CPU_WRITES_IN_AIR: usize = 30;
const CPU_WRITES_NO_COPY: usize = 31;
const CLOSE_NOT_JUDGED: usize = 32;
/// The check.
#[cfg(feature = "diagnostics")]
const C_READS: usize = 33;
#[cfg(feature = "diagnostics")]
const C_EQUAL: usize = 34;
#[cfg(feature = "diagnostics")]
const C_DIFFERENT: usize = 35;
#[cfg(feature = "diagnostics")]
const C_NOT_HASHED: usize = 36;
#[cfg(feature = "diagnostics")]
const VERIFY_COPIES: usize = 37;
#[cfg(feature = "diagnostics")]
const VERIFY_EQUAL: usize = 38;
#[cfg(feature = "diagnostics")]
const VERIFY_DIFFERENT: usize = 39;
#[cfg(feature = "diagnostics")]
const VERIFY_SKIPPED: usize = 40;
const N: usize = 41;

static EVER: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(i: usize, n: u64) {
    EVER[i].fetch_add(n, Relaxed);
}

static LOST: vesuvite_core::FaultCounter = vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Fault, "gpu.copyback", "copies_lost")
    .what("copies back of readback objects the card wrote that were not made, for want of a read-back buffer or a list: the title reads older bytes");

/// `n` copies back are not made.
fn lost(n: usize, start: usize, len: usize, why: &'static str) {
    if n == 0 {
        return;
    }
    let times = LOST.add(n as u64);
    if times <= 8 || times.is_power_of_two() {
        tracing::error!(copies = n, start = format_args!("{start:#x}"), len, times, why, "copies back: not made, the title reads older bytes (said for the first 8, then at each count that doubles)");
    }
}

/// With the check: compares asked for and not yet sent.
#[cfg(feature = "diagnostics")]
static VERIFY_WAITING: AtomicBool = AtomicBool::new(false);

// ----- Naming -----

/// The title's creation of `[start, start + len)`, a readback object, was
/// taken as the GPU's (`crate::wcheap::registering`). Another one still
/// standing over its bytes (its release not seen) is let go (counted).
pub(crate) fn created(start: usize, len: usize, coherent: bool) {
    let rb = Arc::new(Readback::new(start, len, coherent));
    #[cfg(feature = "diagnostics")]
    if readback_check_on() {
        *rb.hash.lock().unwrap_or_else(|e| e.into_inner()) = title_hash(&rb);
    }
    let end = start + len;
    let mut map = objects_mut();
    let over: Vec<usize> = map.range(..end).rev().take_while(|(s, r)| *s + r.len > start).map(|(s, _)| *s).collect();
    for s in over {
        if let Some(old) = map.remove(&s) {
            old.alive_flag.store(false, Release);
            *old.lock_alive() = false;
            add(OVER, 1);
        }
    }
    map.insert(start, rb);
    ANY.store(true, Relaxed);
    drop(map);
    add(MADE + usize::from(coherent), 1);
    add(MADE_BYTES + usize::from(coherent), len as u64);
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        heap = if coherent { "coherent" } else { "write-combined" },
        "a readback object: the GPU's, copied back behind its writers"
    );
}

/// The readback object that starts at `start`.
pub(crate) fn at(start: usize) -> Option<Arc<Readback>> {
    if !ANY.load(Relaxed) {
        return None;
    }
    objects().get(&start).cloned()
}

/// The readback object over exactly `[start, start + len)`.
pub(crate) fn of(start: usize, len: usize) -> Option<Arc<Readback>> {
    at(start).filter(|r| r.len == len)
}

/// The readback object at `start` is released (or its creation failed):
/// its name goes and copies still in the air are not written. Whether one
/// was there.
pub(crate) fn released(start: usize) -> bool {
    if !ANY.load(Relaxed) {
        return false;
    }
    let mut map = objects_mut();
    let Some(rb) = map.remove(&start) else { return false };
    rb.alive_flag.store(false, Release);
    *rb.lock_alive() = false;
    add(RELEASED, 1);
    true
}

// ----- The copies -----

/// The guest-address ranges one list declared written in a card copy.
#[derive(Clone)]
pub(crate) struct Writes {
    pub(crate) shadow: Arc<Shadow>,
    /// Sorted, nonempty intervals. Overlapping and touching intervals are joined.
    pub(crate) ranges: Vec<(usize, usize)>,
}

impl Writes {
    pub(crate) fn insert(&mut self, from: usize, to: usize) {
        let first = self.ranges.partition_point(|&(_, end)| end < from);
        let after = self.ranges.partition_point(|&(start, _)| start <= to);
        if first == after {
            self.ranges.insert(first, (from, to));
        } else {
            self.ranges[first] = (from.min(self.ranges[first].0), to.max(self.ranges[after - 1].1));
            self.ranges.drain(first + 1..after);
        }
    }
}

pub(super) struct Copy {
    rb: Arc<Readback>,
    shadow: Arc<Shadow>,
    slot: ReadbackSlot<HostBuffer>,
    submission: u64,
    ranges: Vec<(usize, usize)>,
    #[cfg(feature = "diagnostics")]
    verify: Option<([u8; 32], u64, u64)>,
}

impl Copy {
    fn bytes(&self) -> u64 {
        self.ranges.iter().map(|&(from, to)| (to - from) as u64).sum()
    }
}

/// A copy recorded behind a submission, landed once it has run.
pub(crate) struct Back {
    copy: Copy,
    /// The frame it was sent in.
    frame: u64,
}

fn merge_readback_entries<S>(
    items: impl IntoIterator<Item = (Option<Arc<Readback>>, S, Vec<(usize, usize)>)>,
) -> Vec<(Arc<Readback>, S, Vec<(usize, usize)>)> {
    let mut writes: Vec<(Arc<Readback>, S, Vec<(usize, usize)>)> = Vec::new();
    let mut index: crate::host::FastMap<usize, usize> = crate::host::FastMap::default();
    for (rb, shadow, mut ranges) in items {
        let Some(rb) = rb else { continue };
        ranges.retain_mut(|(from, to)| {
            *from = from.saturating_sub(rb.start);
            *to = to.saturating_sub(rb.start).min(rb.len);
            *from < *to
        });
        if ranges.is_empty() {
            continue;
        }
        let key = Arc::as_ptr(&rb) as usize;
        if let Some(&idx) = index.get(&key) {
            writes[idx].2.extend(ranges);
        } else {
            index.insert(key, writes.len());
            writes.push((rb, shadow, ranges));
        }
    }
    writes
}

/// The ranges of readback objects the lists of `runs` declared written
/// (`HostList::readback_writes`), joined per object generation, with one
/// read-back buffer per object; with the check,
/// the compares asked for at reads of objects this submission does not
/// write.
pub(super) fn copies(host: &Host, runs: &[&HostList], number: u64, laps: &mut Laps) -> Vec<Copy> {
    if !ANY.load(Relaxed) {
        return Vec::new();
    }
    let writes = merge_readback_entries(runs.iter().flat_map(|run| {
        run.readback_writes().into_iter().map(|Writes { shadow, ranges }| {
            let rb = shadow.readback().cloned();
            (rb, shadow, ranges)
        })
    }));
    if !writes.is_empty() {
        add(WRITER_SUBMISSIONS, 1);
    }
    laps.lap(Part::Writes);
    let mut out = Vec::with_capacity(writes.len());
    for (rb, shadow, ranges) in writes {
        if !rb.alive_flag.load(Acquire) {
            continue;
        }
        let Some(slot) = rb.acquire_slot(host) else {
            add(NO_BUFFER, 1);
            lost(1, rb.start, rb.len, "no read-back buffer");
            continue;
        };
        out.push(Copy {
            rb,
            shadow,
            slot,
            submission: number,
            ranges: joined(ranges),
            #[cfg(feature = "diagnostics")]
            verify: None,
        });
    }
    #[cfg(feature = "diagnostics")]
    if readback_check_on() && VERIFY_WAITING.swap(false, Relaxed) {
        let all: Vec<Arc<Readback>> = objects().values().cloned().collect();
        for rb in all {
            let Some(v) = rb.verify.lock().unwrap_or_else(|e| e.into_inner()).take() else { continue };
            let copy = rb.copy.lock().unwrap_or_else(|e| e.into_inner()).upgrade();
            let Some(shadow) = copy.filter(|_| !out.iter().any(|c| Arc::ptr_eq(&c.rb, &rb))) else {
                add(VERIFY_SKIPPED, 1);
                continue;
            };
            let Some(slot) = rb.acquire_slot(host) else {
                add(VERIFY_SKIPPED, 1);
                continue;
            };
            let len = rb.len;
            out.push(Copy { rb, shadow, slot, submission: number, ranges: vec![(0, len)], verify: Some(v) });
        }
    }
    laps.lap(Part::Slots);
    out
}

fn emit_readback_ranges<'a, I, F>(items: I, mut emit: F)
where
    I: IntoIterator<Item = (BufferId, BufferId, &'a [(usize, usize)])>,
    F: FnMut(BufferId, BufferId, &[CopyBufferRegion]),
{
    let mut batcher = crate::host::CopyRegionBatcher::new();
    for (dst, src, ranges) in items {
        for &(from, to) in ranges {
            if to > from {
                batcher.push(
                    dst,
                    src,
                    CopyBufferRegion { dst_offset: from as u64, src_offset: from as u64, size: (to - from) as u64 },
                    &mut emit,
                );
            }
        }
    }
    batcher.flush(&mut emit);
}

/// Each object's size, the bytes and ranges copied of it and the card's buffer they come from, for [`super::parts`].
pub(super) fn copied(copies: &[Copy]) -> Vec<(usize, u64, usize, BufferId)> {
    copies.iter().map(|c| (c.rb.len, c.bytes(), c.ranges.len(), c.shadow.buffer)).collect()
}

pub(super) fn record(list: CmdListHandle, copies: &[Copy], laps: &mut Laps) {
    if copies.is_empty() {
        return;
    }
    let Some(backend) = crate::backend::backend() else { return };
    if crate::barriers::uav_narrow() {
        crate::barriers::wait_cmd(list, crate::barriers::Wait::CopyBefore);
    } else {
        backend.cmd_legacy_barriers(list, &[LegacyBarrier::Uav { buffer: None }]);
    }
    laps.lap(Part::Barrier);
    emit_readback_ranges(
        copies.iter().map(|c| (c.slot.buffer.id(), c.shadow.buffer, c.ranges.as_slice())),
        |dst, src, regions| backend.cmd_copy_buffer_regions(list, dst, src, regions),
    );
    laps.lap(Part::Commands);
}

pub(super) fn not_recorded(copies: Vec<Copy>) {
    add(NO_LIST, copies.len() as u64);
    if let Some(first) = copies.first() {
        lost(copies.len(), first.rb.start, first.rb.len, "no list to record them in; the first of them");
    }
    for c in copies {
        recycle_pooled_slot(c.slot, 0);
    }
}

/// `copies` are recorded behind the submission `last` ends, sent in
/// `frame`: they land with it ([`land`]).
pub(super) fn recorded(last: &HostList, copies: Vec<Copy>, frame: u64) {
    if copies.is_empty() {
        return;
    }
    let mut backs = Vec::with_capacity(copies.len());
    for c in copies {
        #[cfg(feature = "diagnostics")]
        let compare = c.verify.is_some();
        #[cfg(not(feature = "diagnostics"))]
        let compare = false;
        if compare {
            #[cfg(feature = "diagnostics")]
            add(VERIFY_COPIES, 1);
        } else {
            add(COPIES, 1);
            add(COPY_BYTES, c.bytes());
            c.rb.sent.fetch_add(1, Relaxed);
            c.rb.in_air.lock().unwrap_or_else(|e| e.into_inner()).push_back(frame);
        }
        backs.push(Back { copy: c, frame });
    }
    last.defer_readback_backs(backs);
}

/// `f` over a copy of the object's title memory now; `None` if not readable.
fn with_title<R>(rb: &Readback, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        s.resize(rb.len, 0);
        crate::host::read_title(rb.start as *const u8, &mut s).then(|| f(&s))
    })
}

/// The check's hash of the object's title memory now; `None` if not readable.
#[cfg(feature = "diagnostics")]
fn title_hash(rb: &Readback) -> Option<[u8; 32]> {
    with_title(rb, |bytes| *blake3::hash(bytes).as_bytes())
}

#[cfg(test)]
thread_local! {
    static HASHED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The lock bracket's hash of the object's title memory now; `None` if not readable.
fn fast_title_hash(rb: &Readback) -> Option<u64> {
    #[cfg(test)]
    HASHED.with(|n| n.set(n.get() + 1));
    with_title(rb, fast_hash)
}

/// A 64-bit hash that notices a changed byte (four word lanes folded; for change detection, not cryptographic).
fn fast_hash(bytes: &[u8]) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    let word = |w: &[u8]| u64::from_le_bytes(w.try_into().expect("an 8-byte word"));
    let round = |acc: u64, w: u64| acc.wrapping_add(w.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
    let fold = |h: u64, w: u64| (h ^ round(0, w)).rotate_left(27).wrapping_mul(P1).wrapping_add(P2);
    let mut lanes = [P1.wrapping_add(P2), P2, 1, P1.wrapping_neg()];
    let mut blocks = bytes.chunks_exact(32);
    for block in &mut blocks {
        for (lane, w) in lanes.iter_mut().zip(block.chunks_exact(8)) {
            *lane = round(*lane, word(w));
        }
    }
    let mut h = (bytes.len() as u64).wrapping_mul(P1);
    for lane in lanes {
        h = fold(h, lane);
    }
    let mut words = blocks.remainder().chunks_exact(8);
    for w in &mut words {
        h = fold(h, word(w));
    }
    let rest = words.remainder();
    if !rest.is_empty() {
        let mut last = [0u8; 8];
        last[..rest.len()].copy_from_slice(rest);
        h = fold(h, u64::from_le_bytes(last));
    }
    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h = h.wrapping_mul(P1);
    h ^ (h >> 32)
}

fn copy_landed_ranges(src_base: *const u8, dst_base: usize, ranges: &[(usize, usize)]) {
    std::sync::atomic::fence(Acquire);
    for &(from, to) in ranges {
        if to <= from {
            continue;
        }
        let at = dst_base + from;
        let len = to - from;
        crate::watch::our_write(at, len, || {
            unsafe { crate::host::write_mapped(at as *mut u8, src_base.add(from), len) };
        });
    }
}

pub(crate) fn land(backs: Vec<Back>) {
    let _zone = vesuvite_tracy::zone!("copies back: readback objects land");
    let frame = crate::frame::current();
    for back in backs {
        let Back { copy: c, frame: sent_frame } = back;
        let rb = &c.rb;
        #[cfg(feature = "diagnostics")]
        if let Some(v) = c.verify {
            verify(&c, v);
            recycle_pooled_slot(c.slot, c.submission);
            continue;
        }
        rb.in_air.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        let waited = frame.saturating_sub(sent_frame);
        add(LATENCY_FRAMES, waited);
        EVER[LATENCY_MOST].fetch_max(waited, Relaxed);
        let alive = rb.lock_alive();
        if !*alive {
            drop(alive);
            add(GONE, 1);
            recycle_pooled_slot(c.slot, c.submission);
            continue;
        }
        let data = c.slot.mapped_ptr as *const u8;
        if data.is_null() {
            drop(alive);
            add(NOT_MAPPED, 1);
            once!("a readback object's read-back buffer could not be mapped: not written");
            recycle_pooled_slot(c.slot, c.submission);
            continue;
        }
        rb.landing_begins();
        copy_landed_ranges(data, rb.start, &c.ranges);
        #[cfg(feature = "diagnostics")]
        if readback_check_on() {
            *rb.hash.lock().unwrap_or_else(|e| e.into_inner()) = title_hash(rb);
        }
        rb.landing_ends();
        rb.landed_sent.store(sent_frame + 1, Relaxed);
        #[cfg(feature = "diagnostics")]
        rb.landings.fetch_add(1, Relaxed);
        add(LANDED, 1);
        add(LANDED_BYTES, c.bytes());
        drop(alive);
        recycle_pooled_slot(c.slot, c.submission);
    }
}

pub(crate) fn sent_up(rb: &Readback, bytes: &[u8]) {
    #[cfg(feature = "diagnostics")]
    if readback_check_on() {
        *rb.hash.lock().unwrap_or_else(|e| e.into_inner()) = Some(*blake3::hash(bytes).as_bytes());
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = bytes;
    rb.seq.fetch_add(2, Release);
}

// ----- The title's locks -----

/// `tex_lock` returned true on the readback object `rb`; `read`: mode 1
/// (`gbuf_readback_try_lock` sets it). A read finds title memory as it is,
/// the newest copy landed, and is counted by what that is; nothing waits.
pub(crate) fn locked(rb: &Readback, read: bool) {
    rb.lock_opened();
    if read {
        super::parts::read(rb.len);
    }
    if !read {
        add(WRITE_LOCKS, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::debug!(
                start = format_args!("{:#x}", rb.start),
                len = rb.len,
                "readback objects: a lock that may write on one (its close sends a CPU write up; said once; counted)"
            );
        });
        return;
    }
    let in_air = rb.in_air.lock().unwrap_or_else(|e| e.into_inner()).front().copied();
    let landed = rb.landed_sent.load(Relaxed);
    let frame = crate::frame::current();
    let found = match (landed, in_air) {
        (0, None) => {
            add(READ_NEVER, 1);
            3
        }
        (0, Some(_)) => {
            add(READ_NOTHING, 1);
            2
        }
        (_, Some(_)) => {
            let age = frame.saturating_sub(landed - 1).clamp(1, 3);
            add(READ_IN_AIR + age as usize - 1, 1);
            1
        }
        (_, None) => {
            add(READ_CURRENT, 1);
            0
        }
    };
    #[cfg(feature = "diagnostics")]
    {
        rb.reads[found].fetch_add(1, Relaxed);
        if readback_check_on() {
            check(rb, in_air.is_none(), frame);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = found;
}

/// `tex_unlock` is about to run on a lock of the readback object `rb`: title memory changed since the lock opened (landings under it move the mark) is a CPU write, sent up whole ahead of the next submission.
pub(crate) fn closing(rb: &Readback) {
    add(CLOSES, 1);
    match rb.lock_closed() {
        Close::NotJudged => {
            add(CLOSE_NOT_JUDGED, 1);
            return;
        }
        Close::Unchanged => {
            add(CLOSE_UNCHANGED, 1);
            return;
        }
        Close::Written => {}
    }
    add(CPU_WRITES, 1);
    add(CPU_WRITE_BYTES, rb.len as u64);
    #[cfg(feature = "diagnostics")]
    rb.cpu_writes.fetch_add(1, Relaxed);
    if !rb.in_air.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
        add(CPU_WRITES_IN_AIR, 1);
    }
    if !crate::shadow::readback_written(rb.start as u64) {
        add(CPU_WRITES_NO_COPY, 1);
    }
}

// ----- The check -----

/// The check at a read lock (diagnostics builds), once a frame per
/// object: title memory against what the layer last left there; and every
/// few frames, with no copy in the air, a copy behind the next submission
/// that only compares the card's bytes with title memory at this read.
#[cfg(feature = "diagnostics")]
fn check(rb: &Readback, nothing_in_air: bool, frame: u64) {
    if rb.checked.swap(frame + 1, Relaxed) == frame + 1 {
        return;
    }
    add(C_READS, 1);
    let seq = rb.seq.load(Relaxed);
    let have = if seq % 2 == 0 { title_hash(rb) } else { None };
    let Some(have) = have.filter(|_| rb.seq.load(Relaxed) == seq) else {
        add(C_NOT_HASHED, 1);
        return;
    };
    const VERIFY_EVERY: u64 = 8;
    let last = rb.verified.load(Relaxed);
    if nothing_in_air && (last == 0 || frame + 1 >= last + VERIFY_EVERY) {
        rb.verified.store(frame + 1, Relaxed);
        *rb.verify.lock().unwrap_or_else(|e| e.into_inner()) = Some((have, seq, rb.sent.load(Relaxed)));
        VERIFY_WAITING.store(true, Relaxed);
    }
    match *rb.hash.lock().unwrap_or_else(|e| e.into_inner()) {
        None => add(C_NOT_HASHED, 1),
        Some(want) if want == have => add(C_EQUAL, 1),
        Some(_) => {
            add(C_DIFFERENT, 1);
            if !rb.said.swap(true, Relaxed) {
                tracing::debug!(
                    start = format_args!("{:#x}", rb.start),
                    len = rb.len,
                    "readback objects checked: title memory at a read lock differs from what the layer last left \
                     there (said once per object)"
                );
            }
        }
    }
}

/// A copy that only compares: the card's bytes, unchanged by any landing,
/// upload or copy sent since the read, against title memory's hash then.
#[cfg(feature = "diagnostics")]
fn verify(copy: &Copy, (hash, seq, sent): ([u8; 32], u64, u64)) {
    let rb = &copy.rb;
    if !*rb.lock_alive() || rb.seq.load(Relaxed) != seq || rb.sent.load(Relaxed) != sent {
        add(VERIFY_SKIPPED, 1);
        return;
    }
    let card = {
        let data = copy.slot.mapped_ptr as *const u8;
        if data.is_null() {
            add(VERIFY_SKIPPED, 1);
            return;
        }
        std::sync::atomic::fence(Acquire);
        *blake3::hash(unsafe { std::slice::from_raw_parts(data, rb.len) }).as_bytes()
    };
    if card == hash {
        add(VERIFY_EQUAL, 1);
    } else {
        add(VERIFY_DIFFERENT, 1);
        static SAID: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if !said.contains(&rb.start) {
            said.push(rb.start);
            tracing::warn!(
                start = format_args!("{:#x}", rb.start),
                len = rb.len,
                "readback objects checked: the card's bytes differ from title memory at a read lock with no copy in \
                 the air (said once per object)"
            );
        }
    }
}

// ----- The report -----

/// The frame lines (diagnostics; `super::report`).
#[cfg(feature = "diagnostics")]
pub(super) fn report(frames: f64) {
    static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);
    let ever: [u64; N] = std::array::from_fn(|i| EVER[i].load(Relaxed));
    let d: [u64; N] = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d = std::array::from_fn(|i| ever[i] - last[i]);
        *last = ever;
        d
    };
    let per = |i: usize| d[i] as f64 / frames;
    let mb = |i: usize| d[i] as f64 / 1e6 / frames;
    // Now, by heap and size: objects, and since their making copies sent,
    // landed, read locks by what they found, CPU writes found.
    #[derive(Default)]
    struct Group {
        n: u64,
        sent: u64,
        landed: u64,
        reads: [u64; FOUND],
        cpu: u64,
    }
    let mut groups: BTreeMap<(bool, usize), Group> = BTreeMap::new();
    let mut now = [(0u64, 0u64); 2];
    for rb in objects().values() {
        let g = groups.entry((rb.coherent, rb.len)).or_default();
        g.n += 1;
        g.sent += rb.sent.load(Relaxed);
        g.landed += rb.landings.load(Relaxed);
        for (i, r) in rb.reads.iter().enumerate() {
            g.reads[i] += r.load(Relaxed);
        }
        g.cpu += rb.cpu_writes.load(Relaxed);
        let h = &mut now[usize::from(rb.coherent)];
        h.0 += 1;
        h.1 += rb.len as u64;
    }
    let landed = d[LANDED] + d[GONE] + d[NOT_MAPPED];
    tracing::debug!(
        "  copies back of readback objects (the GPU's from their creation, copied back behind the submissions that \
         write them; never refreshed or asked about): now {} in the coherent heap ({:.3} MB), {} in the write-combined \
         heap ({:.3} MB); since the start made {} / {} ({:.2} / {:.2} MB), released {}, let go under a creation over them \
         {} (expected 0). Per frame: submissions writing one {:.1}; copies {:.1} ({:.3} MB); not made: no read-back \
         buffer {:.2}, no list {:.2}; read-back buffers made {:.2} ({:.3} MB); landed {:.1} ({:.3} MB), frames from send \
         to landing mean {:.2} (most since the start {}); not written: released {:.2}, not mapped {:.2}",
        now[1].0,
        now[1].1 as f64 / 1e6,
        now[0].0,
        now[0].1 as f64 / 1e6,
        ever[MADE + 1],
        ever[MADE],
        ever[MADE_BYTES + 1] as f64 / 1e6,
        ever[MADE_BYTES] as f64 / 1e6,
        ever[RELEASED],
        ever[OVER],
        per(WRITER_SUBMISSIONS),
        per(COPIES),
        mb(COPY_BYTES),
        per(NO_BUFFER),
        per(NO_LIST),
        per(BUFFERS),
        mb(BUFFER_BYTES),
        per(LANDED),
        mb(LANDED_BYTES),
        if landed > 0 { d[LATENCY_FRAMES] as f64 / landed as f64 } else { 0.0 },
        ever[LATENCY_MOST],
        per(GONE),
        per(NOT_MAPPED),
    );
    tracing::debug!(
        "  readback objects' locks per frame: read locks {:.2}: every copy sent had landed (the newest GPU write \
         handed back) {:.2}, a newer copy in the air (the last landed handed back, its copy sent up to 1 frame before \
         {:.2}, 2 {:.2}, 3 or more {:.2}), a copy in the air and none landed {:.2}, no copy ever sent (the GPU never \
         wrote it) {:.2}; locks that may write {:.2} (since the start {}); at a lock's close {:.2}: title memory as the \
         layer left it {:.2}, a CPU write found and the object sent up whole {:.2} ({:.3} MB; of them with a copy in the \
         air {:.2}, before its card copy was made {:.2}), not judged {:.2}; the read waits for no copy (0 ms); since the \
         start {} read locks, {} with a copy in the air, {} CPU writes found",
        per(READ_CURRENT)
            + per(READ_IN_AIR)
            + per(READ_IN_AIR + 1)
            + per(READ_IN_AIR + 2)
            + per(READ_NOTHING)
            + per(READ_NEVER),
        per(READ_CURRENT),
        per(READ_IN_AIR),
        per(READ_IN_AIR + 1),
        per(READ_IN_AIR + 2),
        per(READ_NOTHING),
        per(READ_NEVER),
        per(WRITE_LOCKS),
        ever[WRITE_LOCKS],
        per(CLOSES),
        per(CLOSE_UNCHANGED),
        per(CPU_WRITES),
        mb(CPU_WRITE_BYTES),
        per(CPU_WRITES_IN_AIR),
        per(CPU_WRITES_NO_COPY),
        per(CLOSE_NOT_JUDGED),
        (READ_CURRENT..=READ_NEVER).map(|i| ever[i]).sum::<u64>(),
        (READ_IN_AIR..=READ_NOTHING).map(|i| ever[i]).sum::<u64>(),
        ever[CPU_WRITES],
    );
    for ((coherent, len), g) in &groups {
        tracing::debug!(
            "  readback objects of {len} B in the {} heap: {} now; since their making copies sent {}, landed {}; read \
             locks {} (every copy landed {}, a newer copy in the air {}, a copy in the air and none landed {}, never \
             written {}); CPU writes found at a lock's close {}",
            if *coherent { "coherent" } else { "write-combined" },
            g.n,
            g.sent,
            g.landed,
            g.reads.iter().sum::<u64>(),
            g.reads[0],
            g.reads[1],
            g.reads[2],
            g.reads[3],
            g.cpu,
        );
    }
    tracing::debug!(
        "  readback objects checked per frame, read locks judged (once a frame per \
         object) {:.2}: title memory against what the layer last left there: equal {:.2}, different {:.2}, not \
         hashed {:.2}; copies that only compare {:.2}: the card's bytes equal to title memory at the read {:.2}, \
         different {:.2} (expected 0), not judged {:.2}; since the start {} judged, {} different, {} compares, {} \
         the card different",
        per(C_READS),
        per(C_EQUAL),
        per(C_DIFFERENT),
        per(C_NOT_HASHED),
        per(VERIFY_COPIES),
        per(VERIFY_EQUAL),
        per(VERIFY_DIFFERENT),
        per(VERIFY_SKIPPED),
        ever[C_READS],
        ever[C_DIFFERENT],
        ever[VERIFY_EQUAL] + ever[VERIFY_DIFFERENT],
        ever[VERIFY_DIFFERENT],
    );
}

#[cfg(test)]
mod linux_tests {
    use super::{Close, HASHED, Readback, emit_readback_ranges, fast_hash};
    use vesuvite_gpu_abi::{BufferId, CopyBufferRegion};

    fn hashed() -> u64 {
        HASHED.with(std::cell::Cell::get)
    }

    /// A readback object over `title`, a stand-in for its title memory.
    fn over(title: &mut [u8]) -> Readback {
        Readback::new(title.as_mut_ptr() as usize, title.len(), false)
    }

    #[test]
    fn a_landing_with_no_lock_open_hashes_nothing() {
        let mut title = vec![7u8; 4096];
        let rb = over(&mut title);
        let before = hashed();
        rb.landing_begins();
        title[100] = 9;
        rb.landing_ends();
        assert_eq!(hashed(), before);
        assert_eq!(rb.seq.load(std::sync::atomic::Ordering::Relaxed), 2);
    }

    #[test]
    fn a_cpu_write_under_a_lock_is_found_at_its_close() {
        let mut title = vec![0u8; 8000];
        let rb = over(&mut title);
        rb.lock_opened();
        title[4000] = 1;
        assert_eq!(rb.lock_closed(), Close::Written);
    }

    #[test]
    fn a_lock_that_wrote_nothing_is_unchanged_and_forgotten() {
        let mut title = vec![3u8; 8000];
        let rb = over(&mut title);
        rb.lock_opened();
        assert_eq!(rb.lock_closed(), Close::Unchanged);
        assert_eq!(rb.lock_closed(), Close::NotJudged, "a close with no open lock judges nothing");
        title[0] = 4;
        rb.lock_opened();
        assert_eq!(rb.lock_closed(), Close::Unchanged, "a write before the lock opened is not this lock's");
    }

    #[test]
    fn a_landing_under_a_lock_moves_the_mark_and_a_cpu_write_after_it_is_found() {
        let mut title = vec![0u8; 4096];
        let rb = over(&mut title);
        rb.lock_opened();
        rb.landing_begins();
        title[10..20].fill(0xAA);
        let before = hashed();
        rb.landing_ends();
        assert_eq!(hashed(), before + 1, "one hash, only because a lock is open");
        assert_eq!(rb.lock_closed(), Close::Unchanged, "the landing is the layer's write");

        rb.lock_opened();
        rb.landing_begins();
        title[30] = 1;
        rb.landing_ends();
        title[40] = 2;
        assert_eq!(rb.lock_closed(), Close::Written);
    }

    #[test]
    fn a_lock_opened_during_a_landing_takes_the_landing_for_its_mark() {
        let mut title = vec![0u8; 4096];
        let rb = over(&mut title);
        rb.landing_begins();
        rb.lock_opened();
        title[5] = 1;
        rb.landing_ends();
        assert_eq!(rb.lock_closed(), Close::Unchanged);

        rb.landing_begins();
        rb.lock_opened();
        rb.landing_ends();
        title[6] = 1;
        assert_eq!(rb.lock_closed(), Close::Written);
    }

    #[test]
    fn a_close_with_no_mark_and_a_landing_under_way_judges_nothing() {
        let mut title = vec![0u8; 64];
        let rb = over(&mut title);
        rb.lock_opened();
        rb.landing_begins();
        assert_eq!(rb.lock_closed(), Close::NotJudged);
    }

    #[test]
    fn nested_locks_send_each_write_once() {
        let mut title = vec![0u8; 256];
        let rb = over(&mut title);
        rb.lock_opened();
        rb.lock_opened();
        title[1] = 1;
        assert_eq!(rb.lock_closed(), Close::Written, "the inner close finds the write");
        assert_eq!(rb.lock_closed(), Close::Unchanged, "the outer close does not send it again");
        rb.lock_opened();
        rb.lock_opened();
        assert_eq!(rb.lock_closed(), Close::Unchanged);
        title[2] = 1;
        assert_eq!(rb.lock_closed(), Close::Written);
    }

    #[test]
    fn the_fast_hash_sees_every_byte_and_the_length() {
        let bytes: Vec<u8> = (0..77u32).map(|i| (i * 7 + 1) as u8).collect();
        let whole = fast_hash(&bytes);
        for i in 0..bytes.len() {
            for flip in [1u8, 0x80] {
                let mut other = bytes.clone();
                other[i] ^= flip;
                assert_ne!(fast_hash(&other), whole, "byte {i} flipped by {flip:#x}");
            }
        }
        for len in 0..bytes.len() {
            assert_ne!(fast_hash(&bytes[..len]), fast_hash(&[&bytes[..len], &[0]].concat()), "zero extension at {len}");
        }
        assert_eq!(fast_hash(&bytes), whole);
    }

    #[test]
    fn readback_ranges_batch_per_object_and_skip_empty_ranges() {
        let rb1 = BufferId::from_parts(1, 1);
        let sh1 = BufferId::from_parts(2, 1);
        let rb2 = BufferId::from_parts(3, 1);
        let sh2 = BufferId::from_parts(4, 1);
        let r1 = [(16, 48), (64, 64), (128, 256), (96, 80)];
        let r2 = [(0, 32), (64, 96)];
        let mut batches = Vec::new();
        emit_readback_ranges([(rb1, sh1, r1.as_slice()), (rb2, sh2, r2.as_slice())], |dst, src, regions| {
            batches.push((dst, src, regions.to_vec()));
        });
        assert_eq!(
            batches,
            vec![
                (
                    rb1,
                    sh1,
                    vec![
                        CopyBufferRegion { dst_offset: 16, src_offset: 16, size: 32 },
                        CopyBufferRegion { dst_offset: 128, src_offset: 128, size: 128 },
                    ],
                ),
                (
                    rb2,
                    sh2,
                    vec![
                        CopyBufferRegion { dst_offset: 0, src_offset: 0, size: 32 },
                        CopyBufferRegion { dst_offset: 64, src_offset: 64, size: 32 },
                    ],
                ),
            ]
        );
    }

    #[test]
    fn readback_pool_uses_host_cached_readback_memory_and_recycles_by_submission() {
        use super::{POOL_MAX_BYTES, POOL_MAX_PER_BUCKET, POOL_MIN_BYTES, READBACK_MEMORY_KIND, READBACK_MEMORY_POOL, ReadbackPool, pool_bucket_size};
        use vesuvite_gpu_abi::{MemoryKind, MemoryPool};

        assert_eq!(READBACK_MEMORY_KIND, MemoryKind::ReadBack);
        assert_eq!(READBACK_MEMORY_POOL, MemoryPool::ReadBack);
        assert_eq!(pool_bucket_size(16), Some(POOL_MIN_BYTES));
        assert_eq!(pool_bucket_size(8000), Some(8192));
        assert_eq!(pool_bucket_size(POOL_MAX_BYTES), Some(POOL_MAX_BYTES));
        assert_eq!(pool_bucket_size(POOL_MAX_BYTES + 1), None);

        let mut pool: ReadbackPool<u32> = ReadbackPool::new();
        let mut next_id = 1u32;
        let s1 = pool.acquire(1024, 0, |cap| {
            let id = next_id;
            next_id += 1;
            Some((id, cap as usize))
        }).expect("first slot");
        assert_eq!(s1.buffer, 1);
        assert_eq!(s1.capacity, POOL_MIN_BYTES);
        assert!(s1.pooled);
        pool.recycle(s1, 10);

        let s2 = pool.acquire(2048, 9, |cap| {
            let id = next_id;
            next_id += 1;
            Some((id, cap as usize))
        }).expect("in-flight slot not reused early");
        assert_eq!(s2.buffer, 2);

        let s3 = pool.acquire(4096, 10, |_| panic!("must recycle completed slot")).expect("recycled slot");
        assert_eq!(s3.buffer, 1);
        assert_eq!(pool.hits, 1);
        assert_eq!(pool.misses, 2);

        let big = pool.acquire(POOL_MAX_BYTES + 4096, 100, |cap| Some((99, cap as usize))).expect("oversized");
        assert!(!big.pooled);
        assert_eq!(big.capacity, POOL_MAX_BYTES + 4096);
        pool.recycle(big, 100);
        assert!(pool.buckets.get(&(POOL_MAX_BYTES + 4096)).is_none());

        for i in 0..(POOL_MAX_PER_BUCKET + 4) {
            let slot = super::ReadbackSlot { buffer: 100 + i as u32, mapped_ptr: 0x1000, capacity: 8192, pooled: true };
            pool.recycle(slot, 1);
        }
        assert_eq!(pool.buckets.get(&8192).map(Vec::len), Some(POOL_MAX_PER_BUCKET));
        drop(s2);
        drop(s3);
    }

    #[test]
    fn readback_landing_preserves_exact_byte_fidelity_across_ranges() {
        let mut staging: Vec<u8> = (0..8192u32).map(|i| ((i.wrapping_mul(37) ^ (i >> 3)) & 0xff) as u8).collect();
        let mut title = vec![0u8; 8192];
        let ranges = [(64, 512), (2048, 2304), (7000, 8192)];
        super::copy_landed_ranges(staging.as_ptr(), title.as_mut_ptr() as usize, &ranges);
        for &(from, to) in &ranges {
            assert_eq!(&title[from..to], &staging[from..to], "exact bytes landed in [{from}, {to})");
        }
        assert!(title[..64].iter().all(|&b| b == 0), "untouched prefix preserved");
        assert!(title[512..2048].iter().all(|&b| b == 0), "untouched gap preserved");
        staging[0] ^= 0xff;
    }

    #[test]
    fn readback_pool_enforces_total_byte_budget_across_all_buckets() {
        use super::{POOL_MAX_BYTES, POOL_MAX_PER_BUCKET, POOL_MAX_TOTAL_BYTES, POOL_MIN_BYTES, ReadbackPool, ReadbackSlot};

        let mut pool: ReadbackPool<u32> = ReadbackPool::new();
        let actual_bytes = |p: &ReadbackPool<u32>| -> u64 {
            p.buckets.iter().map(|(&cap, list)| cap * list.len() as u64).sum()
        };

        let mut next_id = 1u32;
        let mut cap = POOL_MAX_BYTES;
        while cap >= POOL_MIN_BYTES {
            for sub in 0..(POOL_MAX_PER_BUCKET + 8) as u64 {
                let slot = ReadbackSlot { buffer: next_id, mapped_ptr: 0x1000, capacity: cap, pooled: true };
                next_id += 1;
                let _ = pool.recycle(slot, sub);
                assert!(
                    pool.retained_bytes <= POOL_MAX_TOTAL_BYTES,
                    "retained bytes {} exceeded 64 MiB cap {}",
                    pool.retained_bytes,
                    POOL_MAX_TOTAL_BYTES
                );
                assert_eq!(pool.retained_bytes, actual_bytes(&pool), "retained_bytes tracks exact bucket sum");
            }
            cap >>= 1;
        }
        assert_eq!(pool.buckets.get(&POOL_MIN_BYTES).map(Vec::len), Some(POOL_MAX_PER_BUCKET), "small bucket reaches raised per-bucket cap");

        let before = pool.retained_bytes;
        let reused = pool.acquire(POOL_MIN_BYTES, u64::MAX, |_| panic!("must reuse cached 4 KiB slot")).expect("cached");
        assert_eq!(pool.retained_bytes, before - POOL_MIN_BYTES, "acquire decrements retained_bytes");
        assert_eq!(pool.retained_bytes, actual_bytes(&pool));
        drop(reused);
    }

    #[test]
    fn merge_readback_writes_dedups_in_o_n_preserving_order_and_clamped_ranges() {
        use std::sync::Arc;
        use super::merge_readback_entries;

        let objs: Vec<Arc<Readback>> =
            (0..64usize).map(|i| Arc::new(Readback::new(0x1000_0000 + i * 0x1000, 0x400, false))).collect();

        let mut items: Vec<(Option<Arc<Readback>>, usize, Vec<(usize, usize)>)> = Vec::new();
        items.push((None, usize::MAX, vec![(0x2000_0000, 0x2000_0100)]));
        for round in 0..4usize {
            for (i, rb) in objs.iter().enumerate() {
                let base = 0x1000_0000 + i * 0x1000;
                items.push((
                    Some(Arc::clone(rb)),
                    i,
                    vec![(base + round * 0x100, base + round * 0x100 + 0x80), (base + 0x500, base + 0x600)],
                ));
            }
        }

        let merged = merge_readback_entries(items);
        assert_eq!(merged.len(), 64, "one entry per distinct readback object");
        for (i, (rb, tag, ranges)) in merged.iter().enumerate() {
            assert!(Arc::ptr_eq(rb, &objs[i]), "preserves first-seen order");
            assert_eq!(*tag, i);
            assert_eq!(ranges, &vec![(0x0, 0x80), (0x100, 0x180), (0x200, 0x280), (0x300, 0x380)]);
        }
    }
}

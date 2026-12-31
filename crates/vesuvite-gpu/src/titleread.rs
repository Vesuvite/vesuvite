//! Reads of title memory that say whether the range was resident: never read once released or discarded, never zero-filled on failure, and every refusal counted on X1.

use std::fmt;
use std::ptr::null_mut;
use std::sync::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release, SeqCst}, fence};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

use crate::pager::CommitMap;

/// The reader asking, which names its X1 counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Site {
    OwnedUpload,
    Readback,
    Pieces,
    TextureRuns,
    FillTable,
    HeapFeed,
    Refresh,
}

/// What a resident read came to: only `Read` may be published; a refusal found before the read leaves `dst` untouched, one found after it (and `Unreadable`) may leave bytes or a prefix there.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Readout {
    Read,
    /// Sparse absence: the pages were not committed when asked, and no release met the range.
    NotCommitted,
    /// The claim expired: a release met the range after its epoch, before or while it was read (a decommit and recommit at the same address included).
    Released,
    Discarded,
    Unreadable,
}

static UNREADABLE_OWNED_UPLOAD: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.upload", "unreadable_owned_upload").what("owned upload read failed on committed memory");
static UNREADABLE_OWNED_UNTRACKED: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.upload", "unreadable_owned_untracked")
    .what("owned upload read failed on memory no commit map or committed heap covers");
static UNREADABLE_READBACK: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.upload", "unreadable_readback").what("read-back read failed on committed memory");
static UNREADABLE_PIECES: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.upload", "unreadable_pieces").what("piece read failed on committed memory");
static UNREADABLE_TEXTURE_RUNS: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.upload", "unreadable_texture_runs").what("texture run read failed on committed memory");
static UNREADABLE_FILL_TABLE: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.upload", "unreadable_fill_table").what("fill table read failed on committed memory");
static UNREADABLE_HEAP_FEED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.upload", "unreadable_heap_feed").what("heap feed read failed on committed memory");
static UNREADABLE_REFRESH: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.upload", "unreadable_refresh").what("refresh of a title buffer's copy failed on committed memory");
static DISCARDED_TOUCH: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.upload", "discarded_touch").what("read of discarded title memory refused");
static NOT_COMMITTED: FaultCounter =
    FaultCounter::new(FaultKind::Count, "gpu.upload", "not_committed").what("read of decommitted arena pages skipped");
static RELEASED_DURING_READ: FaultCounter =
    FaultCounter::new(FaultKind::Count, "gpu.upload", "released_during_read").what("pages released while a read of them ran");

impl Site {
    const ALL: [Site; 7] = [Self::OwnedUpload, Self::Readback, Self::Pieces, Self::TextureRuns, Self::FillTable, Self::HeapFeed, Self::Refresh];

    const fn name(self) -> &'static str {
        match self {
            Self::OwnedUpload => "owned upload",
            Self::Readback => "read-back",
            Self::Pieces => "pieces",
            Self::TextureRuns => "texture runs",
            Self::FillTable => "fill table",
            Self::HeapFeed => "heap feed",
            Self::Refresh => "refresh",
        }
    }

    fn unreadable(self) -> &'static FaultCounter {
        match self {
            Self::OwnedUpload => &UNREADABLE_OWNED_UPLOAD,
            Self::Readback => &UNREADABLE_READBACK,
            Self::Pieces => &UNREADABLE_PIECES,
            Self::TextureRuns => &UNREADABLE_TEXTURE_RUNS,
            Self::FillTable => &UNREADABLE_FILL_TABLE,
            Self::HeapFeed => &UNREADABLE_HEAP_FEED,
            Self::Refresh => &UNREADABLE_REFRESH,
        }
    }
}

/// Where in title memory an unreadable read lay, first match in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RegionClass {
    WcHeap,
    Coherent,
    CommittedHeap,
    Arena,
    Owned,
    Other,
}

impl RegionClass {
    const ALL: [RegionClass; 6] = [Self::WcHeap, Self::Coherent, Self::CommittedHeap, Self::Arena, Self::Owned, Self::Other];

    fn of(at: usize, len: usize) -> Self {
        if crate::wcdemand::in_span(at, len) || crate::regions::in_wc_heap(at, len) {
            Self::WcHeap
        } else if crate::regions::in_coherent(at, len) {
            Self::Coherent
        } else if crate::regions::in_committed_heap(at, len) {
            Self::CommittedHeap
        } else if crate::pager::in_arena(at, len) {
            Self::Arena
        } else if crate::regions::owned(at, len) {
            Self::Owned
        } else {
            Self::Other
        }
    }
}

/// One unreadable read of the last [`FAULTS_KEPT`] ([`unreadable_faults`]): `wc_live` is whether a live write-combined heap allocation met it, `None` where that heap's lock was busy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UnreadableFault {
    pub(crate) seq: u64,
    pub(crate) site: Site,
    pub(crate) upload: u8,
    pub(crate) src: usize,
    pub(crate) len: usize,
    pub(crate) wc_live: Option<bool>,
    pub(crate) region: RegionClass,
    pub(crate) in_bufobj: bool,
    pub(crate) residency: Residency,
}

impl UnreadableFault {
    fn pack(&self) -> u64 {
        let wc_live = match self.wc_live {
            Some(false) => 0,
            Some(true) => 1,
            None => 2,
        };
        self.site as u64
            | u64::from(self.upload) << 8
            | wc_live << 16
            | (self.region as u64) << 24
            | u64::from(self.in_bufobj) << 32
            | (self.residency as u64) << 40
    }

    fn unpack(seq: u64, src: u64, len: u64, bits: u64) -> Option<Self> {
        let byte = |at: u32| (bits >> at) as u8 as usize;
        let wc_live = match byte(16) {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        };
        Some(Self {
            seq,
            site: *Site::ALL.get(byte(0))?,
            upload: byte(8) as u8,
            src: src as usize,
            len: len as usize,
            wc_live,
            region: *RegionClass::ALL.get(byte(24))?,
            in_bufobj: byte(32) != 0,
            residency: *Residency::ALL.get(byte(40))?,
        })
    }
}

impl fmt::Display for UnreadableFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let wc_live = self.wc_live.map_or("busy", |live| if live { "live" } else { "free" });
        write!(
            f,
            "#{} {} upload {} at {:#x}+{:#x} wc {} {:?} bufobj {} {:?}",
            self.seq,
            self.site.name(),
            self.upload,
            self.src,
            self.len,
            wc_live,
            self.region,
            self.in_bufobj,
            self.residency
        )
    }
}

/// The unreadable reads kept.
const FAULTS_KEPT: usize = 16;

/// One kept unreadable read, `[src, len, packed, seq]`, and its version: odd while one writer owns the slot.
struct FaultSlot {
    ver: AtomicU64,
    data: [AtomicU64; 4],
}

/// The last [`FAULTS_KEPT`] unreadable reads, each slot written by one writer at a time and only by a newer fault than it holds.
struct FaultRing {
    slots: [FaultSlot; FAULTS_KEPT],
    next: AtomicU64,
}

/// A slot's reads that found it being written before it is left out.
const SLOT_TRIES: usize = 64;

impl FaultRing {
    const fn new() -> Self {
        Self {
            slots: [const { FaultSlot { ver: AtomicU64::new(0), data: [const { AtomicU64::new(0) }; 4] } }; FAULTS_KEPT],
            next: AtomicU64::new(0),
        }
    }

    fn push(&self, fault: &UnreadableFault) {
        self.publish(self.reserve(), fault);
    }

    /// The next fault's sequence number, from 1.
    fn reserve(&self) -> u64 {
        self.next.fetch_add(1, Relaxed) + 1
    }

    /// Writes `fault` as number `seq` into its slot, owned alone meanwhile; a slot a newer fault took since `seq` was reserved keeps that one.
    fn publish(&self, seq: u64, fault: &UnreadableFault) {
        let slot = &self.slots[((seq - 1) % FAULTS_KEPT as u64) as usize];
        let mut ver = slot.ver.load(Relaxed);
        loop {
            if ver & 1 != 0 {
                std::hint::spin_loop();
                ver = slot.ver.load(Relaxed);
                continue;
            }
            match slot.ver.compare_exchange_weak(ver, ver + 1, Acquire, Relaxed) {
                Ok(_) => break,
                Err(now) => ver = now,
            }
        }
        fence(Release);
        if seq > slot.data[3].load(Relaxed) {
            slot.data[0].store(fault.src as u64, Relaxed);
            slot.data[1].store(fault.len as u64, Relaxed);
            slot.data[2].store(fault.pack(), Relaxed);
            slot.data[3].store(seq, Relaxed);
        }
        slot.ver.store(ver + 2, Release);
    }

    /// `slot`'s fault as one writer left it, `None` while empty or still written after [`SLOT_TRIES`] reads.
    fn read(slot: &FaultSlot) -> Option<UnreadableFault> {
        for _ in 0..SLOT_TRIES {
            let ver = slot.ver.load(Acquire);
            if ver & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let [src, len, bits, seq] = slot.data.each_ref().map(|word| word.load(Relaxed));
            fence(Acquire);
            if slot.ver.load(Relaxed) == ver {
                return if seq == 0 { None } else { UnreadableFault::unpack(seq, src, len, bits) };
            }
        }
        None
    }

    /// The faults kept, oldest first; a slot being written is left out.
    fn recent(&self) -> Vec<UnreadableFault> {
        let mut out: Vec<UnreadableFault> = self.slots.iter().filter_map(Self::read).collect();
        out.sort_by_key(|f| f.seq);
        out
    }
}

static UNREADABLE_RING: FaultRing = FaultRing::new();

/// The last unreadable reads, oldest first.
pub(crate) fn unreadable_faults() -> Vec<UnreadableFault> {
    UNREADABLE_RING.recent()
}

/// Counts a read of committed, tracked memory that failed anyway, for readers that did their own read.
pub(crate) fn note_unreadable(site: Site) {
    note_unreadable_at(site, 0, 0, 0, Residency::Committed);
}

/// Counts a failed read of `[src, src + len)` found `residency` after it, and keeps it in the fault ring; an owned upload's read of untracked memory counts apart.
pub(crate) fn note_unreadable_at(site: Site, upload: u8, src: usize, len: usize, residency: Residency) {
    let counter = if site == Site::OwnedUpload && residency == Residency::Untracked { &UNREADABLE_OWNED_UNTRACKED } else { site.unreadable() };
    let fault = UnreadableFault {
        seq: 0,
        site,
        upload,
        src,
        len,
        wc_live: crate::wcdemand::live_meets(src, len),
        region: RegionClass::of(src, len),
        in_bufobj: crate::bufobj::meets(src, len),
        residency,
    };
    UNREADABLE_RING.push(&fault);
    let nth = counter.hit();
    if should_warn_pow2(nth) {
        let recent: Vec<String> = unreadable_faults().iter().map(ToString::to_string).collect();
        tracing::error!(
            site = site.name(),
            upload,
            src = format_args!("{src:#x}"),
            len,
            residency = ?residency,
            nth,
            recent = %recent.join("; "),
            "title read: committed memory could not be read (expected 0; said at each count that doubles)"
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Residency {
    Committed,
    NotCommitted,
    Discarded,
    Untracked,
}

impl Residency {
    const ALL: [Residency; 4] = [Self::Committed, Self::NotCommitted, Self::Discarded, Self::Untracked];
}

/// Discarded pages first, then the first tracked commit map holding the whole range, then the heaps committed at their reservation.
fn residency(at: usize, len: usize) -> Residency {
    if crate::titlepages::discarded_meets(at, at.saturating_add(len)) {
        return Residency::Discarded;
    }
    match maps().find_map(|(map, _)| map.committed(at, len)) {
        Some(true) => Residency::Committed,
        Some(false) => Residency::NotCommitted,
        None if crate::regions::in_committed_heap(at, len) => Residency::Committed,
        None => Residency::Untracked,
    }
}

/// The parts of title memory `[start, end)` a tracked map does not call uncommitted, in order.
pub(crate) fn committed_in(start: usize, end: usize) -> Vec<(usize, usize)> {
    parts_of(start, end, |at, len| maps().find_map(|(map, _)| map.committed(at, len)) != Some(false))
}

/// The parts of `[start, end)` that are `there`; those that touch as one. Asked by 64 KiB, what the arena commits by, and by the page in a block that is not there whole, as the write-combined heap commits.
fn parts_of(start: usize, end: usize, there: impl Fn(usize, usize) -> bool) -> Vec<(usize, usize)> {
    const BLOCK: usize = 64 << 10;
    const PAGE: usize = 4 << 10;
    fn cut(start: usize, end: usize, step: usize, take: &mut dyn FnMut(usize, usize)) {
        let mut at = start;
        while at < end {
            let to = (at / step + 1).saturating_mul(step).min(end);
            take(at, to);
            at = to;
        }
    }
    let mut parts: Vec<(usize, usize)> = Vec::new();
    let mut add = |at: usize, to: usize| match parts.last_mut().filter(|part| part.1 == at) {
        Some(part) => part.1 = to,
        None => parts.push((at, to)),
    };
    cut(start, end, BLOCK, &mut |at, to| {
        if there(at, to - at) {
            add(at, to);
        } else {
            cut(at, to, PAGE, &mut |at, to| {
                if there(at, to - at) {
                    add(at, to);
                }
            });
        }
    });
    parts
}

fn discarded_touch(site: Site, src: usize, len: usize) -> Readout {
    let nth = DISCARDED_TOUCH.hit();
    if should_warn_pow2(nth) {
        tracing::warn!(site = site.name(), src = format_args!("{src:#x}"), len, nth, "title read: discarded memory touched; not read");
    }
    Readout::Discarded
}

fn not_committed(site: Site, src: usize, len: usize) -> Readout {
    let nth = NOT_COMMITTED.hit();
    if should_warn_pow2(nth) {
        tracing::debug!(site = site.name(), src = format_args!("{src:#x}"), len, nth, "title read: arena pages not committed; not read");
    }
    Readout::NotCommitted
}

/// The commit maps tracked at most.
const MAPS: usize = 4;
/// The commit maps whose pages carry release generations ([`track`]), and the epoch each was tracked at (`u64::MAX` while being tracked).
static TRACKED: [AtomicPtr<CommitMap>; MAPS] = [const { AtomicPtr::new(null_mut()) }; MAPS];
static TRACKED_AT: [AtomicU64; MAPS] = [const { AtomicU64::new(u64::MAX) }; MAPS];

/// The tracked maps with the epoch each was tracked at.
fn maps() -> impl Iterator<Item = (&'static CommitMap, u64)> {
    TRACKED.iter().zip(&TRACKED_AT).filter_map(|(slot, at)| {
        let map = slot.load(SeqCst);
        // SAFETY: only `&'static` maps are stored ([`track`]).
        (!map.is_null()).then(|| (unsafe { &*map }, at.load(SeqCst)))
    })
}

/// Releases over `map`'s range are dated by its pages' generations from now on, and its committed bits answer residency; lock-free, once per map.
pub(crate) fn track(map: &'static CommitMap) {
    let ptr = std::ptr::from_ref(map).cast_mut();
    for (slot, at) in TRACKED.iter().zip(&TRACKED_AT) {
        match slot.compare_exchange(null_mut(), ptr, SeqCst, SeqCst) {
            Ok(_) => return at.store(RELEASES.epoch(), SeqCst),
            Err(seen) if seen == ptr => return,
            Err(_) => {}
        }
    }
    let (start, end) = map.span();
    vesuvite_core::invariant_failed!("gpu.upload", "commit_maps_full", "no slot left to track the commit map of [{start:#x}, {end:#x}); its releases date by the untracked table");
}

/// Calls `each` on the parts of `[start, end)` no span of `spans` covers, in order, until it answers true; whether one did.
fn any_uncovered(start: usize, end: usize, spans: &[(usize, usize)], mut each: impl FnMut(usize, usize) -> bool) -> bool {
    let mut at = start;
    while at < end {
        if let Some(hi) = spans.iter().filter(|&&(lo, hi)| lo <= at && at < hi).map(|&(_, hi)| hi).max() {
            at = hi;
            continue;
        }
        let next = spans.iter().map(|&(lo, _)| lo).filter(|&lo| lo > at).min().map_or(end, |lo| lo.min(end));
        if each(at, next) {
            return true;
        }
        at = next;
    }
    false
}

const UNTRACKED_PAGE_SHIFT: u32 = 12;
const CHUNK_SHIFT: u32 = 30;
const CHUNKS: usize = 1 << 17;
const CHUNK_PAGES: usize = 1 << (CHUNK_SHIFT - UNTRACKED_PAGE_SHIFT);
/// The first address past the chunks, 1 << 47 (computed in u64 so no target's usize overflows).
const CHUNKED: u64 = (CHUNKS as u64) << CHUNK_SHIFT;

type Chunk = [AtomicU64; CHUNK_PAGES];

/// Release generations of title memory no tracked map covers: one per 1 GiB chunk for releases of whole chunks, one per 4 KiB page in a chunk's table (made on its first partial release, never freed), and from [`CHUNKED`] up the exact pages of [`High`].
struct Untracked {
    whole: [AtomicU64; CHUNKS],
    chunks: [AtomicPtr<Chunk>; CHUNKS],
    high: High,
}

/// Release generations of the 4 KiB pages from [`CHUNKED`] up, as disjoint page runs by first page: `(end page, epoch)`; asked without the lock until the first stamp.
struct High {
    any: AtomicBool,
    runs: Mutex<BTreeMap<u64, (u64, u64)>>,
}

impl High {
    const fn new() -> Self {
        Self { any: AtomicBool::new(false), runs: Mutex::new(BTreeMap::new()) }
    }

    /// The pages of the part of `[start, end)` from [`CHUNKED`] up, `[first, end)`; `None` where there is none.
    fn pages(start: usize, end: usize) -> Option<(u64, u64)> {
        let (start, end) = ((start as u64).max(CHUNKED), end as u64);
        (start < end).then(|| (start >> UNTRACKED_PAGE_SHIFT, ((end - 1) >> UNTRACKED_PAGE_SHIFT) + 1))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<u64, (u64, u64)>> {
        self.runs.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Raises every page of `[start, end)` from [`CHUNKED`] up to `epoch`: the runs it meets are split at its ends, the gaps between them filled, and neighbours of one epoch joined.
    fn stamp(&self, start: usize, end: usize, epoch: u64) {
        let Some((from, to)) = Self::pages(start, end) else { return };
        self.any.store(true, SeqCst);
        let mut runs = self.lock();
        let met: Vec<(u64, u64, u64)> = runs.range(..to).rev().take_while(|&(_, &(e, _))| e > from).map(|(&s, &(e, g))| (s, e, g)).collect();
        for &(s, e, g) in &met {
            runs.remove(&s);
            if s < from {
                runs.insert(s, (from, g));
            }
            if e > to {
                runs.insert(to, (e, g));
            }
        }
        let mut at = from;
        for &(s, e, g) in met.iter().rev() {
            let (s, e) = (s.max(from), e.min(to));
            if at < s {
                runs.insert(at, (s, epoch));
            }
            runs.insert(s, (e, g.max(epoch)));
            at = e;
        }
        if at < to {
            runs.insert(at, (to, epoch));
        }
        let first = runs.range(..from).next_back().map_or(from, |(&s, _)| s);
        let near: Vec<(u64, (u64, u64))> = runs.range(first..=to).map(|(&s, &run)| (s, run)).collect();
        let mut joined: Vec<(u64, u64, u64)> = Vec::with_capacity(near.len());
        for (s, (e, g)) in near {
            runs.remove(&s);
            match joined.last_mut() {
                Some(last) if last.1 == s && last.2 == g => last.1 = e,
                _ => joined.push((s, e, g)),
            }
        }
        for (s, e, g) in joined {
            runs.insert(s, (e, g));
        }
    }

    /// Whether a page of `[start, end)` from [`CHUNKED`] up was stamped after `epoch`.
    fn stamped_since(&self, start: usize, end: usize, epoch: u64) -> bool {
        if !self.any.load(SeqCst) {
            return false;
        }
        let Some((from, to)) = Self::pages(start, end) else { return false };
        self.lock().range(..to).rev().take_while(|&(_, &(e, _))| e > from).any(|(_, &(_, g))| g > epoch)
    }
}

impl Untracked {
    const fn new() -> Self {
        Self {
            whole: [const { AtomicU64::new(0) }; CHUNKS],
            chunks: [const { AtomicPtr::new(null_mut()) }; CHUNKS],
            high: High::new(),
        }
    }

    /// Calls `each(chunk, from, to)` for the parts of `[start, end)` below [`CHUNKED`], chunk by chunk, until it answers true; whether one did.
    fn chunked(start: usize, end: usize, mut each: impl FnMut(usize, u64, u64) -> bool) -> bool {
        let (mut at, end) = (start as u64, (end as u64).min(CHUNKED));
        while at < end {
            let chunk = (at >> CHUNK_SHIFT) as usize;
            let to = end.min((chunk as u64 + 1) << CHUNK_SHIFT);
            if each(chunk, at, to) {
                return true;
            }
            at = to;
        }
        false
    }

    /// The 4 KiB pages of chunk `[from, to)` as a range of its table.
    fn pages(from: u64, to: u64) -> std::ops::RangeInclusive<usize> {
        let page = |at: u64| (at >> UNTRACKED_PAGE_SHIFT) as usize & (CHUNK_PAGES - 1);
        page(from)..=page(to - 1)
    }

    fn table(&self, chunk: usize) -> &'static Chunk {
        let slot = &self.chunks[chunk];
        let mut table = slot.load(SeqCst);
        if table.is_null() {
            // SAFETY: an all-zero AtomicU64 is a valid 0.
            let fresh = Box::into_raw(unsafe { Box::<Chunk>::new_zeroed().assume_init() });
            table = match slot.compare_exchange(null_mut(), fresh, SeqCst, SeqCst) {
                Ok(_) => fresh,
                Err(won) => {
                    // SAFETY: `fresh` was never shared.
                    drop(unsafe { Box::from_raw(fresh) });
                    won
                }
            };
        }
        // SAFETY: tables are installed once and never freed.
        unsafe { &*table }
    }

    fn stamp(&self, start: usize, end: usize, epoch: u64) {
        self.high.stamp(start, end, epoch);
        Self::chunked(start, end, |chunk, from, to| {
            if from & ((1 << CHUNK_SHIFT) - 1) == 0 && to - from == 1 << CHUNK_SHIFT {
                self.whole[chunk].fetch_max(epoch, SeqCst);
            } else {
                for page in &self.table(chunk)[Self::pages(from, to)] {
                    page.fetch_max(epoch, SeqCst);
                }
            }
            false
        });
    }

    fn stamped_since(&self, start: usize, end: usize, epoch: u64) -> bool {
        if self.high.stamped_since(start, end, epoch) {
            return true;
        }
        Self::chunked(start, end, |chunk, from, to| {
            if self.whole[chunk].load(SeqCst) > epoch {
                return true;
            }
            let table = self.chunks[chunk].load(SeqCst);
            // SAFETY: tables are installed once and never freed.
            !table.is_null() && unsafe { &*table }[Self::pages(from, to)].iter().any(|page| page.load(SeqCst) > epoch)
        })
    }
}

/// A release's stamp is visible to every [`ReleaseLog::since`] that starts after its [`ReleaseLog::note`] returns, and the released content changes only after that.
static UNTRACKED: Untracked = Untracked::new();

/// The releases of title memory by epoch: their count, dated per page in the tracked maps' generations and in [`UNTRACKED`] elsewhere, and the releases in progress.
struct ReleaseLog {
    epoch: AtomicU64,
    next_flight: AtomicU64,
    flights: AtomicUsize,
    in_flight: Mutex<Vec<(u64, usize, usize)>>,
}

impl ReleaseLog {
    const fn new() -> Self {
        Self { epoch: AtomicU64::new(0), next_flight: AtomicU64::new(0), flights: AtomicUsize::new(0), in_flight: Mutex::new(Vec::new()) }
    }

    /// Lists `[start, end)` as being released until [`Self::end_flight`], and notes it; the id is the entry's own.
    fn begin_flight(&self, start: usize, end: usize) -> u64 {
        let id = self.next_flight.fetch_add(1, SeqCst);
        if start < end {
            self.in_flight.lock().unwrap_or_else(|e| e.into_inner()).push((id, start, end));
            self.flights.fetch_add(1, SeqCst);
            self.note(start, end);
        }
        id
    }

    /// Notes the release again, then drops entry `id`: a claim that took its epoch inside the flight sees one of the two.
    fn end_flight(&self, id: u64, start: usize, end: usize) {
        if start >= end {
            return;
        }
        self.note(start, end);
        self.in_flight.lock().unwrap_or_else(|e| e.into_inner()).retain(|&(at, _, _)| at != id);
        self.flights.fetch_sub(1, Release);
    }

    fn flight_meets(&self, start: usize, end: usize) -> bool {
        if self.flights.load(Acquire) == 0 {
            return false;
        }
        self.in_flight.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(_, a, b)| a < end && start < b)
    }

    fn epoch(&self) -> u64 {
        self.epoch.load(SeqCst)
    }

    /// Takes the next epoch and stamps it on every page of `[start, end)`: the tracked maps' over their spans, [`UNTRACKED`]'s over the rest.
    fn note(&self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        let epoch = self.epoch.fetch_add(1, SeqCst) + 1;
        let (mut spans, mut n) = ([(0, 0); MAPS], 0);
        for (map, _) in maps() {
            map.stamp(start, end, epoch);
            spans[n] = map.span();
            n += 1;
        }
        any_uncovered(start, end, &spans[..n], |from, to| {
            UNTRACKED.stamp(from, to, epoch);
            false
        });
    }

    /// Whether a page of `[start, end)` was stamped after `epoch` or a release meeting it is in progress; a map tracked after `epoch` is asked of [`UNTRACKED`] too (a note may have missed it).
    fn since(&self, epoch: u64, start: usize, end: usize) -> bool {
        if start >= end {
            return false;
        }
        if self.flight_meets(start, end) {
            return true;
        }
        fence(SeqCst);
        if self.epoch.load(SeqCst) <= epoch {
            return false;
        }
        let (mut spans, mut n) = ([(0, 0); MAPS], 0);
        for (map, tracked_at) in maps() {
            if map.stamped_since(start, end, epoch) {
                return true;
            }
            if tracked_at <= epoch {
                spans[n] = map.span();
                n += 1;
            }
        }
        any_uncovered(start, end, &spans[..n], |from, to| UNTRACKED.stamped_since(from, to, epoch))
    }
}

static RELEASES: ReleaseLog = ReleaseLog::new();

/// The number of title releases, decommits and discards noted so far; taken where a claim on title memory begins, it dates what [`released_since`] asks.
pub(crate) fn release_epoch() -> u64 {
    RELEASES.epoch()
}

/// Title memory `[start, end)` is released, decommitted, discarded or handed back: noted before its bytes go, so a read or claim running across it is refused.
pub(crate) fn note_release(start: usize, end: usize) {
    RELEASES.note(start, end);
}

/// A release of title memory in progress: its range reads as released until the guard drops, which is after the bytes are gone and the release is noted again.
pub(crate) struct ReleaseGuard {
    id: u64,
    start: usize,
    end: usize,
}

/// Starts releasing `[start, end)`: noted now, and held as in progress (a claim taken meanwhile is refused as released) until the guard drops, which notes it again first.
pub(crate) fn begin_release(start: usize, end: usize) -> ReleaseGuard {
    ReleaseGuard { id: RELEASES.begin_flight(start, end), start, end }
}

impl Drop for ReleaseGuard {
    fn drop(&mut self) {
        RELEASES.end_flight(self.id, self.start, self.end);
    }
}

/// Whether a release noted after `epoch` met a page of `[start, end)` (4 KiB pages, or a tracked map's), or one meeting it is in progress.
pub(crate) fn released_since(epoch: u64, start: usize, end: usize) -> bool {
    RELEASES.since(epoch, start, end)
}

fn released_during_read(site: Site, src: usize, len: usize) -> Readout {
    let nth = RELEASED_DURING_READ.hit();
    if should_warn_pow2(nth) {
        tracing::debug!(site = site.name(), src = format_args!("{src:#x}"), len, nth, "title read: pages released since the claim began; not used");
    }
    Readout::Released
}

/// The one claim check order: an expired claim, then discarded or uncommitted pages (a hole only if no release met the range since, asked after the residency), are refused before `src` is touched; a release met while reading is `Released`, never `NotCommitted` or `Read`.
fn read_with(
    src: usize,
    dst: &mut [u8],
    site: Site,
    upload: u8,
    mut check: impl FnMut(usize, usize) -> Residency,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
    mut released: impl FnMut(usize, usize) -> bool,
) -> Readout {
    if dst.is_empty() {
        return Readout::Read;
    }
    let (len, end) = (dst.len(), src.saturating_add(dst.len()));
    if released(src, end) {
        return released_during_read(site, src, len);
    }
    match check(src, len) {
        Residency::Discarded => return discarded_touch(site, src, len),
        Residency::NotCommitted if released(src, end) => return released_during_read(site, src, len),
        Residency::NotCommitted => return not_committed(site, src, len),
        Residency::Committed | Residency::Untracked => {}
    }
    let read = read(src, dst);
    if released(src, end) {
        return released_during_read(site, src, len);
    }
    if read {
        return Readout::Read;
    }
    match check(src, len) {
        Residency::Discarded => discarded_touch(site, src, len),
        Residency::NotCommitted => released_during_read(site, src, len),
        residency @ (Residency::Committed | Residency::Untracked) => {
            note_unreadable_at(site, upload, src, len, residency);
            Readout::Unreadable
        }
    }
}

/// [`read_with`] under the claim taken at `epoch`, checked against the process release log.
fn read_with_since(
    epoch: u64,
    src: usize,
    dst: &mut [u8],
    site: Site,
    upload: u8,
    check: impl FnMut(usize, usize) -> Residency,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Readout {
    read_with(src, dst, site, upload, check, read, |start, end| released_since(epoch, start, end))
}

/// Reads title memory `[src, src + dst.len())` into `dst` unless it is released or discarded before or while it reads; publish `dst` only on `Read`.
pub(crate) fn read_resident(src: usize, dst: &mut [u8], site: Site) -> Readout {
    read_resident_since(release_epoch(), src, dst, site)
}

/// [`read_resident`] that also refuses a release noted after `epoch` ([`release_epoch`], taken where the caller's claim on the range began), before `src` is touched where the claim had already expired.
pub(crate) fn read_resident_since(epoch: u64, src: usize, dst: &mut [u8], site: Site) -> Readout {
    read_resident_tagged(epoch, src, dst, site, 0)
}

/// [`read_resident_since`] whose failure the fault ring keeps with the caller's `upload` kind.
pub(crate) fn read_resident_tagged(epoch: u64, src: usize, dst: &mut [u8], site: Site, upload: u8) -> Readout {
    read_with_since(epoch, src, dst, site, upload, residency, |at, into| crate::host::read_title(at as *const u8, into))
}

#[cfg(test)]
pub(crate) static UNREADABLE_OWNED_TEST_GATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    const FILL: u8 = 0xA5;

    fn run(site: Site, checks: &[Residency], reads: bool) -> (Readout, [u8; 8], usize) {
        run_released(site, checks, reads, &[false])
    }

    /// `released` answers the claim checks in order, the last repeating: before the read, then after it.
    fn run_released(site: Site, checks: &[Residency], reads: bool, released: &[bool]) -> (Readout, [u8; 8], usize) {
        let mut dst = [FILL; 8];
        let (seen, calls, asked) = (Cell::new(0), Cell::new(0), Cell::new(0));
        let out = read_with(
            0x1000,
            &mut dst,
            site,
            0,
            |_, _| {
                let now = seen.get();
                seen.set(now + 1);
                checks[now.min(checks.len() - 1)]
            },
            |_, into| {
                calls.set(calls.get() + 1);
                if reads {
                    into.fill(0);
                }
                reads
            },
            |_, _| {
                let now = asked.get();
                asked.set(now + 1);
                released[now.min(released.len() - 1)]
            },
        );
        (out, dst, calls.get())
    }

    #[test]
    fn not_committed_range_is_never_read_nor_zero_filled() {
        let (before, unreadable) = (NOT_COMMITTED.get(), UNREADABLE_OWNED_UPLOAD.get());
        let (out, dst, reads) = run(Site::OwnedUpload, &[Residency::NotCommitted], true);
        assert_eq!(out, Readout::NotCommitted);
        assert_eq!((reads, dst), (0, [FILL; 8]));
        assert!(NOT_COMMITTED.get() > before);
        assert_eq!(UNREADABLE_OWNED_UPLOAD.get(), unreadable, "a skipped read is not a fault");
        assert_eq!(run(Site::OwnedUpload, &[Residency::NotCommitted], true).0, Readout::NotCommitted);
        let mut empty = [0u8; 0];
        assert_eq!(
            read_with(0x1000, &mut empty, Site::OwnedUpload, 0, |_, _| Residency::NotCommitted, |_, _| true, |_, _| true),
            Readout::Read
        );
    }

    #[test]
    fn a_release_while_the_read_ran_is_refused_even_after_the_pages_came_back() {
        let (before, unreadable) = (RELEASED_DURING_READ.get(), UNREADABLE_PIECES.get());
        let (out, _, reads) = run_released(Site::Pieces, &[Residency::Committed], true, &[false, true]);
        assert_eq!((out, reads), (Readout::Released, 1), "decommitted and committed again at the same address: not a read");
        let (out, _, _) = run_released(Site::Pieces, &[Residency::Committed, Residency::NotCommitted], false, &[false, true]);
        assert_eq!(out, Readout::Released, "decommitted while read and still so");
        let (out, _, _) = run_released(Site::Pieces, &[Residency::Untracked], false, &[false, true]);
        assert_eq!(out, Readout::Released, "a released range the commit map does not track, even where the read failed");
        assert!(RELEASED_DURING_READ.get() >= before + 3);
        assert_eq!(UNREADABLE_PIECES.get(), unreadable, "a release is not a fault");
        let (out, _, _) = run_released(Site::Pieces, &[Residency::Committed, Residency::Discarded], false, &[false]);
        assert_eq!(out, Readout::Discarded, "discarded while read: its zeros are not bytes");
        assert_eq!(run_released(Site::Pieces, &[Residency::Committed], true, &[false]).0, Readout::Read);
    }

    #[test]
    fn expired_claim_is_rejected_before_reading_source() {
        let at = 0x7A5F_0000_0000usize;
        let before = RELEASED_DURING_READ.get();
        let epoch = release_epoch();
        note_release(at + 0x800, at + 0x1800);
        let mut dst = [FILL; 8];
        let out = read_with_since(
            epoch,
            at + 0xff8,
            &mut dst,
            Site::TextureRuns,
            0,
            |_, _| panic!("must not ask residency under an expired claim"),
            |_, _| panic!("must not dereference expired claim"),
        );
        assert_eq!(out, Readout::Released);
        assert_eq!(dst, [FILL; 8], "dst untouched");
        assert!(RELEASED_DURING_READ.get() > before);
        let mut beside = [FILL; 8];
        let out = read_with_since(epoch, at + 0x2000, &mut beside, Site::TextureRuns, 0, |_, _| Residency::Committed, |_, into| {
            into.fill(1);
            true
        });
        assert_eq!((out, beside), (Readout::Read, [1; 8]), "a release of the page below leaves the claim valid");
    }

    #[test]
    fn release_and_recommit_during_read_returns_released_not_not_committed() {
        // The fault counters are the process's: no other test may read title memory beside this one.
        if !crate::test_child::run_in_isolated_child_with("VSV_TEST_TITLE_READ", "titleread::tests::release_and_recommit_during_read_returns_released_not_not_committed", |_| ()) {
            return;
        }
        let at = 0x7A60_0000_0000usize;
        let (released, sparse, unreadable) = (RELEASED_DURING_READ.get(), NOT_COMMITTED.get(), UNREADABLE_TEXTURE_RUNS.get());
        let epoch = release_epoch();
        let mut dst = [FILL; 8];
        let out = read_with_since(epoch, at, &mut dst, Site::TextureRuns, 0, |_, _| Residency::Committed, |src, into| {
            note_release(src, src + 0x1000);
            into.fill(9);
            true
        });
        assert_eq!(out, Readout::Released, "released and committed again while read: a stale claim, not a read");
        assert!(RELEASED_DURING_READ.get() > released);
        assert_eq!(NOT_COMMITTED.get(), sparse, "a release is not sparse absence");
        let mut dst = [FILL; 8];
        let out = read_with_since(release_epoch(), at, &mut dst, Site::TextureRuns, 0, |_, _| Residency::NotCommitted, |_, _| panic!("not committed: not read"));
        assert_eq!((out, dst), (Readout::NotCommitted, [FILL; 8]), "sparse absence with no release stays NotCommitted");
        assert!(NOT_COMMITTED.get() > sparse);
        assert_eq!(UNREADABLE_TEXTURE_RUNS.get(), unreadable, "neither is a fault");
    }

    #[test]
    fn release_during_not_committed_residency_check_returns_released_not_hole() {
        let at = 0x7A61_0000_0000usize;
        let released = RELEASED_DURING_READ.get();
        let epoch = release_epoch();
        let mut dst = [FILL; 8];
        let out = read_with_since(
            epoch,
            at,
            &mut dst,
            Site::TextureRuns,
            0,
            |src, len| {
                note_release(src, src + len);
                Residency::NotCommitted
            },
            |_, _| panic!("not committed: not read"),
        );
        assert_eq!((out, dst), (Readout::Released, [FILL; 8]), "released inside the residency check: a stale claim, not a hole");
        assert!(RELEASED_DURING_READ.get() > released);
    }

    #[test]
    fn a_fault_after_a_copied_prefix_is_unreadable_never_read() {
        let before = UNREADABLE_REFRESH.get();
        let mut dst = [FILL; 8];
        let out = read_with(
            0x1000,
            &mut dst,
            Site::Refresh,
            0,
            |_, _| Residency::Committed,
            |_, into| {
                into[..3].fill(7);
                false
            },
            |_, _| false,
        );
        assert_eq!(out, Readout::Unreadable, "a prefix landed before the fault: the caller must not publish it");
        assert_eq!(&dst[3..], &[FILL; 5]);
        assert_eq!(UNREADABLE_REFRESH.get(), before + 1);
    }

    #[test]
    fn ten_thousand_releases_elsewhere_never_refuse_an_unrelated_claim() {
        let at = 0x7A64_0000_0000usize;
        let epoch = release_epoch();
        assert!(!released_since(epoch, at, at + 0x1000), "nothing released");
        for i in 0..10_000 {
            note_release(at + (i + 1) * 0x1000, at + (i + 1) * 0x1000 + 1);
        }
        assert!(release_epoch() >= epoch + 10_000);
        assert!(!released_since(epoch, at, at + 0x1000), "far more releases than a ring holds, none on this page: still valid");
        assert!(released_since(epoch, at + 0x1000, at + 0x1001), "the first of them");
        assert!(released_since(epoch, at + 10_000 * 0x1000, at + 10_000 * 0x1000 + 8), "the last of them");
        note_release(at + 0xfff, at + 0x1000);
        assert!(released_since(epoch, at, at + 1), "a release of the page's last byte dates the page");
        assert!(!released_since(release_epoch(), at, at + 10_001 * 0x1000), "nothing since now");
    }

    #[test]
    fn a_release_one_page_beside_is_not_released() {
        let at = 0x7A65_0000_0000usize;
        let epoch = release_epoch();
        note_release(at + 0x3000, at + 0x4000);
        note_release(at + 0x3000, at + 0x3000);
        assert!(!released_since(epoch, at + 0x2000, at + 0x3000), "ending where the release starts");
        assert!(!released_since(epoch, at + 0x4000, at + 0x5000), "starting where it ends");
        assert!(released_since(epoch, at + 0x2fff, at + 0x3001));
        assert!(!released_since(release_epoch(), at + 0x3000, at + 0x4000), "released before a claim taken now");
    }

    #[test]
    fn radix_whole_chunk_and_beyond_47_bits_stamp() {
        let chunk = 0x7A80_0000_0000usize;
        let index = chunk >> CHUNK_SHIFT;
        let epoch = release_epoch();
        note_release(chunk, chunk + (1 << CHUNK_SHIFT));
        assert!(UNTRACKED.chunks[index].load(SeqCst).is_null(), "a whole chunk takes its one stamp, no page table");
        assert!(UNTRACKED.whole[index].load(SeqCst) > epoch);
        assert!(released_since(epoch, chunk + 0x1234_5678, chunk + 0x1234_5679));
        assert!(!released_since(epoch, chunk - 0x1000, chunk), "the chunk below");
        assert!(!released_since(epoch, chunk + (1 << CHUNK_SHIFT), chunk + (1 << CHUNK_SHIFT) + 1), "the chunk above");
        let top = CHUNKED as usize;
        assert!(!released_since(epoch, top + 0x1000, top + 0x2000));
        note_release(top - 0x1000, top + 0x10_0000);
        assert!(released_since(epoch, top - 0x10, top - 0x8), "the part below 1 << 47 dates its page");
        assert!(released_since(epoch, top + 0xf_f000, top + 0x10_0000), "the last page of the part from 1 << 47");
        assert!(!released_since(epoch, top + 0x10_0000, top + 0x10_1000), "the page past the release");
        assert!(!released_since(epoch, usize::MAX - 8, usize::MAX), "a page far above it");
        assert!(!released_since(epoch, top - 0x2000, top - 0x1000), "the page below the release");
    }

    #[test]
    fn pages_from_47_bits_are_stamped_alone() {
        let at = CHUNKED as usize + 0x5A_0000_0000;
        let epoch = release_epoch();
        note_release(at + 0x10, at + 0x20);
        assert!(released_since(epoch, at, at + 1), "the page released");
        assert!(!released_since(epoch, at + 0x1000, at + 0x2000), "the page above it");
        assert!(!released_since(epoch, at - 0x1000, at), "the page below it");
        assert!(!released_since(epoch, at + (1 << 40), at + (1 << 40) + 0x1000), "a page far away");
        let later = release_epoch();
        note_release(at - 0x1000, at + 0x3000);
        assert!(released_since(later, at, at + 1) && released_since(later, at + 0x2fff, at + 0x3000) && released_since(later, at - 1, at));
        assert!(!released_since(later, at + 0x3000, at + 0x4000), "ending where the page above starts");
        let huge = release_epoch();
        note_release(at + (1 << 41), at + (1 << 44));
        assert!(released_since(huge, at + (1 << 44) - 8, at + (1 << 44)), "a release of 2^32 pages dates its last page");
        assert!(!released_since(huge, at + (1 << 44), at + (1 << 44) + 8), "the page past it");
        assert!(!released_since(huge, at + (1 << 41) - 0x1000, at + (1 << 41)), "the page below that release");
        assert!(!released_since(huge, at, at + 0x3000), "the earlier pages keep their older epochs");
    }

    #[test]
    fn high_runs_split_raise_fill_and_join() {
        let high = High::new();
        let page = |n: u64| (CHUNKED + (n << UNTRACKED_PAGE_SHIFT)) as usize;
        assert!(!high.stamped_since(page(0), page(100), 0), "nothing stamped");
        high.stamp(page(10), page(20), 5);
        high.stamp(page(15), page(30), 3);
        high.stamp(page(0), page(5), 7);
        let runs = |high: &High| high.lock().iter().map(|(&s, &(e, g))| (s, e, g)).collect::<Vec<_>>();
        let p = |n: u64| (CHUNKED >> UNTRACKED_PAGE_SHIFT) + n;
        assert_eq!(runs(&high), vec![(p(0), p(5), 7), (p(10), p(20), 5), (p(20), p(30), 3)], "an older stamp never lowers a page");
        assert!(high.stamped_since(page(19), page(20), 4) && !high.stamped_since(page(20), page(21), 4));
        assert!(!high.stamped_since(page(5), page(10), 0), "the gap");
        high.stamp(page(3), page(25), 5);
        assert_eq!(runs(&high), vec![(p(0), p(5), 7), (p(5), p(25), 5), (p(25), p(30), 3)], "the gap filled and runs of one epoch joined");
        high.stamp(page(0), page(5), 7);
        high.stamp(page(0), page(30), 7);
        assert_eq!(runs(&high), vec![(p(0), p(30), 7)]);
        high.stamp(0, page(0), 9);
        assert!(!high.stamped_since(0, page(0), 0), "below 1 << 47 is the chunks'");
    }

    fn test_map() -> &'static CommitMap {
        static MAP: std::sync::OnceLock<&'static CommitMap> = std::sync::OnceLock::new();
        MAP.get_or_init(|| {
            let map: &'static CommitMap = Box::leak(Box::new(CommitMap::new(0x7A70_0000_0000, 0x1000, 64)));
            track(map);
            track(map);
            map
        })
    }

    #[test]
    fn tracked_map_parts_use_map_generations_untracked_parts_use_the_table() {
        let map = test_map();
        let (base, end) = map.span();
        assert_eq!(maps().filter(|(m, _)| std::ptr::eq(*m, map)).count(), 1, "tracked once");
        let epoch = release_epoch();
        note_release(base - 0x1000, base + 0x1000);
        assert!(map.stamped_since(base, base + 1, epoch), "the map's part dates the map's page");
        assert!(UNTRACKED.stamped_since(base - 0x1000, base, epoch), "the part below the map dates the untracked table");
        assert!(!UNTRACKED.stamped_since(base, base + 0x1000, epoch), "the map's part is not stamped twice");
        assert!(released_since(epoch, base - 8, base) && released_since(epoch, base, base + 8));
        assert!(!released_since(epoch, base + 0x1000, base + 0x2000));
        note_release(end - 0x1000, end + 0x1000);
        assert!(released_since(epoch, end - 1, end + 1), "both parts across the map's end");
        assert!(!UNTRACKED.stamped_since(end - 0x1000, end, epoch) && UNTRACKED.stamped_since(end, end + 0x1000, epoch));
    }

    #[test]
    fn a_range_is_cut_where_pages_are_not_there() {
        const K: usize = 1 << 10;
        let gone = |blocks: &'static [usize]| move |at: usize, len: usize| {
            assert!(len > 0 && at / (64 * K) == (at + len - 1) / (64 * K), "within one block");
            !blocks.contains(&(at / (64 * K)))
        };
        assert_eq!(parts_of(70 * K, 400 * K, gone(&[])), [(70 * K, 400 * K)]);
        assert_eq!(parts_of(70 * K, 400 * K, gone(&[3])), [(70 * K, 192 * K), (256 * K, 400 * K)]);
        assert_eq!(parts_of(70 * K, 400 * K, gone(&[1, 6])), [(128 * K, 384 * K)]);
        assert_eq!(parts_of(70 * K, 100 * K, gone(&[1])), []);
        assert_eq!(parts_of(70 * K, 70 * K, gone(&[])), []);
        // A page of the write-combined heap.
        let page = |at: usize, len: usize| !(at < 84 * K && at + len > 80 * K);
        assert_eq!(parts_of(70 * K, 400 * K, page), [(70 * K, 80 * K), (84 * K, 400 * K)]);
    }

    #[test]
    fn a_freed_tracked_range_is_not_committed_without_reading() {
        let map = test_map();
        let (base, _) = map.span();
        let at = base + 0x8000;
        assert!(map.commit_range(at, 0x2000, |_, _| true));
        assert_eq!(residency(at, 0x2000), Residency::Committed);
        let guard = begin_release(at, at + 0x2000);
        assert!(map.decommit_range(at, 0x2000, || true));
        drop(guard);
        let mut dst = [FILL; 8];
        let out = read_with_since(release_epoch(), at + 0x1000, &mut dst, Site::OwnedUpload, 0, residency, |_, _| panic!("freed: not read"));
        assert_eq!((out, dst), (Readout::NotCommitted, [FILL; 8]));
    }

    fn read_not_committed(epoch: u64, at: usize) -> Readout {
        let mut dst = [FILL; 8];
        read_with_since(epoch, at, &mut dst, Site::TextureRuns, 0, |_, _| Residency::NotCommitted, |_, _| panic!("not committed: not read"))
    }

    #[test]
    fn claim_taken_while_a_release_is_in_progress_is_released_until_it_ends() {
        let at = 0x7A62_0000_0000usize;
        let guard = begin_release(at, at + 0x1000);
        let epoch = release_epoch();
        assert_eq!(read_not_committed(epoch, at + 0x10), Readout::Released, "taken after the first note, inside the release");
        assert_eq!(read_not_committed(epoch, at + 0x1000), Readout::NotCommitted, "beside the release");
        drop(guard);
        assert_eq!(read_not_committed(epoch, at + 0x10), Readout::Released, "the second note postdates the claim");
        assert_eq!(read_not_committed(release_epoch(), at + 0x10), Readout::NotCommitted, "a claim taken after the release ended sees the hole");
    }

    #[test]
    fn overlapping_releases_end_one_entry_each() {
        let at = 0x7A63_0000_0000usize;
        let (outer, inner) = (begin_release(at, at + 0x2000), begin_release(at + 0x1000, at + 0x3000));
        drop(outer);
        let epoch = release_epoch();
        assert!(released_since(epoch, at + 0x2800, at + 0x2801), "the other release is still in progress");
        assert!(!released_since(epoch, at, at + 0x1000), "the ended one no longer holds its own range");
        drop(inner);
        assert!(!released_since(release_epoch(), at, at + 0x3000));
        drop(begin_release(at, at));
        assert!(!released_since(release_epoch(), at, at + 0x3000), "an empty range is no release");
    }

    #[test]
    fn process_release_log_dates_reads_by_epoch() {
        let at = 0x7A5E_0000_0000usize;
        let epoch = release_epoch();
        note_release(at, at + 0x1000);
        assert!(released_since(epoch, at + 0x800, at + 0x801));
        assert!(release_epoch() > epoch);
        let empty = release_epoch();
        note_release(at + 0x5000, at + 0x5000);
        assert!(!released_since(empty, at + 0x5000, at + 0x6000), "an empty range is not a release");
    }

    #[test]
    fn committed_read_failure_is_x1_fault_not_zeros() {
        let before = UNREADABLE_READBACK.get();
        let (out, dst, reads) = run(Site::Readback, &[Residency::Committed], false);
        assert_eq!(out, Readout::Unreadable);
        assert_eq!((reads, dst), (1, [FILL; 8]), "the failed read left dst as it was");
        assert_eq!(UNREADABLE_READBACK.get(), before + 1);
        assert_eq!(UNREADABLE_READBACK.kind(), FaultKind::Fault);
        let (out, dst, _) = run(Site::Readback, &[Residency::Untracked], false);
        assert_eq!((out, dst), (Readout::Unreadable, [FILL; 8]), "an untracked range that fails is a fault too, on the site's own counter");
        assert_eq!(UNREADABLE_READBACK.get(), before + 2);
        assert_eq!(run(Site::Readback, &[Residency::Committed], true).0, Readout::Read);
        assert_eq!(UNREADABLE_READBACK.get(), before + 2);
    }

    #[test]
    fn owned_upload_untracked_failure_counts_its_own_counter() {
        let _gate = UNREADABLE_OWNED_TEST_GATE.lock().unwrap_or_else(|e| e.into_inner());
        let (owned, untracked) = (UNREADABLE_OWNED_UPLOAD.get(), UNREADABLE_OWNED_UNTRACKED.get());
        let (out, dst, _) = run(Site::OwnedUpload, &[Residency::Untracked], false);
        assert_eq!((out, dst), (Readout::Unreadable, [FILL; 8]));
        assert!(UNREADABLE_OWNED_UNTRACKED.get() > untracked, "untracked memory counts apart");
        assert_eq!(UNREADABLE_OWNED_UNTRACKED.kind(), FaultKind::Fault);
        let (out, _, _) = run(Site::OwnedUpload, &[Residency::Committed], false);
        assert_eq!(out, Readout::Unreadable);
        assert!(UNREADABLE_OWNED_UPLOAD.get() > owned, "committed memory keeps the owned upload counter");
    }

    #[test]
    fn unreadable_fault_ring_keeps_the_last_16_with_fields() {
        let ring = FaultRing::new();
        assert!(ring.recent().is_empty());
        let fault = |i: usize| UnreadableFault {
            seq: 0,
            site: Site::ALL[i % Site::ALL.len()],
            upload: i as u8,
            src: 0x7A90_0000_0000 + i * 0x1000,
            len: i + 1,
            wc_live: [Some(false), Some(true), None][i % 3],
            region: RegionClass::ALL[i % RegionClass::ALL.len()],
            in_bufobj: i % 2 == 1,
            residency: Residency::ALL[i % Residency::ALL.len()],
        };
        for i in 0..20 {
            ring.push(&fault(i));
        }
        let kept = ring.recent();
        assert_eq!(kept.len(), FAULTS_KEPT);
        for (n, got) in kept.iter().enumerate() {
            let i = n + 4;
            assert_eq!(*got, UnreadableFault { seq: i as u64 + 1, ..fault(i) }, "the {i}th fault, every field");
        }
        assert!(kept[0].to_string().contains("at 0x7a9000004000+0x5"));
    }

    #[test]
    fn a_writer_paused_across_the_ring_wrapping_never_overwrites_a_newer_fault() {
        let ring = FaultRing::new();
        let fault = |i: usize| UnreadableFault {
            seq: 0,
            site: Site::ALL[i % Site::ALL.len()],
            upload: i as u8,
            src: 0x7A92_0000_0000 + i * 0x1000,
            len: i + 1,
            wc_live: [Some(false), Some(true), None][i % 3],
            region: RegionClass::ALL[i % RegionClass::ALL.len()],
            in_bufobj: i % 2 == 1,
            residency: Residency::ALL[i % Residency::ALL.len()],
        };
        let paused = ring.reserve();
        assert_eq!(paused, 1);
        for i in 2..=FAULTS_KEPT {
            ring.push(&fault(i));
        }
        let late = ring.reserve();
        ring.publish(paused, &fault(1));
        assert_eq!(ring.recent().first(), Some(&UnreadableFault { seq: 1, ..fault(1) }), "its slot still free: the paused fault lands");
        ring.publish(late, &fault(late as usize));
        ring.publish(paused, &fault(1));
        let kept = ring.recent();
        assert_eq!(kept.len(), FAULTS_KEPT);
        assert_eq!(kept.last(), Some(&UnreadableFault { seq: late, ..fault(late as usize) }), "the newer fault keeps the slot, every field its own");
        assert!(kept.iter().all(|f| f.seq != 1), "the older one is never written over it");
        for got in &kept {
            assert_eq!(*got, UnreadableFault { seq: got.seq, ..fault(got.seq as usize) }, "no record mixes two writers' fields");
        }
    }

    #[test]
    fn concurrent_writers_wrapping_the_ring_publish_whole_records() {
        let ring = FaultRing::new();
        let fault = |i: u64| UnreadableFault {
            seq: 0,
            site: Site::ALL[i as usize % Site::ALL.len()],
            upload: i as u8,
            src: i as usize * 0x1000,
            len: i as usize,
            wc_live: None,
            region: RegionClass::Other,
            in_bufobj: false,
            residency: Residency::Committed,
        };
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..2_000 {
                        let seq = ring.reserve();
                        ring.publish(seq, &fault(seq));
                    }
                });
            }
            scope.spawn(|| {
                for _ in 0..2_000 {
                    for got in ring.recent() {
                        assert_eq!(got, UnreadableFault { seq: got.seq, ..fault(got.seq) }, "a record of one writer");
                    }
                }
            });
        });
        let kept: Vec<u64> = ring.recent().iter().map(|f| f.seq).collect();
        assert_eq!(kept, (8_000 - FAULTS_KEPT as u64 + 1..=8_000).collect::<Vec<_>>(), "each slot ends with the newest fault for it");
    }

    #[test]
    fn a_failed_read_lands_in_the_process_fault_ring() {
        let src = 0x7A91_0000_1000usize;
        note_unreadable_at(Site::Pieces, 3, src, 0x20, Residency::Untracked);
        let kept = unreadable_faults();
        let got = kept.iter().rev().find(|f| f.src == src).expect("kept");
        assert_eq!((got.site, got.upload, got.len, got.residency, got.region, got.in_bufobj), (Site::Pieces, 3, 0x20, Residency::Untracked, RegionClass::Other, false));
    }

    #[test]
    fn release_during_read_is_counted_not_faulted() {
        let (before, unreadable) = (RELEASED_DURING_READ.get(), UNREADABLE_TEXTURE_RUNS.get());
        let (out, dst, reads) = run(Site::TextureRuns, &[Residency::Committed, Residency::NotCommitted], false);
        assert_eq!(out, Readout::Released, "committed when asked, gone after the read failed: released, not sparse");
        assert_eq!((reads, dst), (1, [FILL; 8]));
        assert!(RELEASED_DURING_READ.get() > before);
        assert_eq!(RELEASED_DURING_READ.kind(), FaultKind::Count);
        assert_eq!(UNREADABLE_TEXTURE_RUNS.get(), unreadable);
    }

    #[test]
    fn discarded_touch_is_fault_without_read() {
        let (before, unreadable) = (DISCARDED_TOUCH.get(), UNREADABLE_FILL_TABLE.get());
        let (out, dst, reads) = run(Site::FillTable, &[Residency::Discarded], true);
        assert_eq!(out, Readout::Discarded);
        assert_eq!((reads, dst), (0, [FILL; 8]));
        assert!(DISCARDED_TOUCH.get() > before);
        assert_eq!(DISCARDED_TOUCH.kind(), FaultKind::Fault);
        let (out, dst, reads) = run(Site::FillTable, &[Residency::Committed, Residency::Discarded], false);
        assert_eq!((out, reads, dst), (Readout::Discarded, 1, [FILL; 8]), "discarded during the read");
        assert_eq!(UNREADABLE_FILL_TABLE.get(), unreadable);
        note_unreadable(Site::FillTable);
        assert_eq!(UNREADABLE_FILL_TABLE.get(), unreadable + 1);
    }
}

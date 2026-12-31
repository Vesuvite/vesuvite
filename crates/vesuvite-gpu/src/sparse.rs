//! Buffers whose card memory follows their use: ray tracing's structure memory and positions'
//! pool (`crate::rt`), named by addresses that must not change but used in a part of their size.
//!
//! A [`Sparse`] is a D3D12 reserved buffer (`CreateReservedResource`): its address range is its
//! whole size, and card memory is mapped into it chunk by chunk, a chunk a whole number of
//! 64 KiB tiles (`ID3D12CommandQueue::UpdateTileMappings`, whose ranges count "in tiles (not
//! bytes)"; a reserved resource may "have tiles from multiple heaps"). The memory of a chunk is
//! a piece of a heap of `crate::heaps` (kind `Card`, [`crate::heaps::Tiles`]), counted in the
//! memory account (`crate::hostmem`, the pool of the buffer's [`Class`]) while the chunk holds
//! it and back in the heaps when it does not. A buffer's layout is row-major, reserved or not, so its bytes
//! are where a whole buffer's are.
//!
//! Reserved resources need tiled resources tier 1 (`D3D12_FEATURE_D3D12_OPTIONS`); below it
//! they "cannot be used, not even for buffers". There, or where the creation fails,
//! [`Sparse::new`] makes nothing and the caller makes the buffer whole.
//!
//! "Mappings start off all NULL when a resource is initially created", and on tier 1 "GPU
//! reads or writes to NULL mappings are undefined": nothing may touch a chunk that is not
//! mapped. So what uses bytes of a buffer holds a [`Span`] of them ([`Sparse::span`]): each
//! chunk it touches counts one more user, and a chunk with no memory takes its piece then, at
//! the call, so that a want of heap memory is known where the work can still be refused. The
//! span's drop counts the users down. A chunk is unmapped (no memory), taken (its piece, the
//! mapping not yet on a queue) or mapped. A taken chunk whose users go to none gives its piece
//! back at once: nothing on a queue maps it. A mapped chunk with no user for [`IDLE_US`] is
//! unmapped: a structure freed and another built in its place a frame later costs no queue
//! operation.
//!
//! Acceleration structures (the ray-tracing specification, "Acceleration structure memory
//! restrictions"): "if a tile is ever mapped into an ASB and a non-ASB simultaneously ... this
//! is an error", so a piece is in one buffer at a time: it goes back to the heaps only after
//! its mapping to NULL has run ([`send`]), and a buffer that ends maps its chunks to NULL
//! before its pieces go. "Mapping a tile into or out of an acceleration structure invalidates
//! that tile's contents": a chunk is mapped before the first build into it, and unmapped only
//! with no user, so with no structure that lies in it.
//!
//! The queue operations ([`send`], from `Host::submit` beside the layer's other sends, ahead of
//! the submission's lists and under the execution lock): every taken chunk is mapped, on the
//! graphics queue, the send marked so that every compute submission from here on goes behind
//! it; every chunk to be unmapped is mapped to NULL there, behind every compute flight in the
//! air, and its piece goes back once the submission has finished (`crate::host::retire`). All
//! of a buffer's mappings go to the one queue, so they run in the order they were decided. A
//! span taken while a list is recorded has its chunks mapped at the start of the next
//! submission, whichever it is, ahead of that submission's lists; the list is submitted then or
//! later, behind the mapping in the graphics queue's order or by the compute queue's wait for
//! the sends.
//!
//! Lock order: [`SPARSE`] is taken under any of `crate::rt`'s locks (a span dropped with a
//! structure's record, a range of the positions' pool, what a top level holds or what a heap
//! slot shows, under the lock of what held it), never before one; under it only the heaps'
//! lock is taken (a chunk's piece taken or given back), and under that the list of what was
//! made (`crate::made`, a new heap). The execution lock is held around [`send`]; `Host::bind_sparse` takes the submission lock, never under [`SPARSE`]; nothing is retired under it.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use vesuvite_core::{FaultCounter, FaultKind};
use vesuvite_gpu_abi::{BufferId, HeapId, QueueKind, SparseBindOp};

/// D3D12's tile.
const TILE: u64 = 65536;

/// How long a mapped chunk stands with no user before it is unmapped, in microseconds.
const IDLE_US: u64 = 2_000_000;

/// What a buffer is for, for the counts.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// The positions' pool.
    Positions = 0,
    /// The title's structure memory.
    Structures = 1,
    /// The title's alias pool (`crate::fixed::alias`).
    AliasPool = 2,
}

/// How many [`Class`]es there are.
const CLASSES: usize = 3;

impl Class {
    /// The pool of the memory account its chunks' memory is counted in.
    fn pool(self) -> crate::hostmem::Pool {
        match self {
            Class::Positions | Class::Structures => crate::hostmem::Pool::RayTracing,
            Class::AliasPool => crate::hostmem::Pool::AliasPool,
        }
    }

    /// The least tiled resources tier a buffer of it is reserved at: where nothing touches a
    /// chunk that is not mapped, the first; where a read may (a view past the end of its title
    /// buffer), the second.
    fn tier(self) -> i32 {
        match self {
            Class::Positions | Class::Structures => 1,
            Class::AliasPool => 2,
        }
    }
}

struct DropBuffer(BufferId);

impl Drop for DropBuffer {
    fn drop(&mut self) {
        if let Some(h) = crate::host::host() {
            h.retire_buffer(self.0);
        } else if let Some(b) = crate::backend::backend() {
            b.destroy_buffer(self.0);
        }
    }
}

/// A reserved buffer, mapped where it is used. Its memory is let go when the last holder drops
/// it: the owner and every [`Span`] of it.
pub(crate) struct Sparse {
    id: u64,
    resource: BufferId,
    width: u64,
    /// A chunk's bytes: whole tiles.
    chunk: u64,
    class: Class,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Sparse {}
// SAFETY: as above.
unsafe impl Sync for Sparse {}

/// Chunks `first` to `last` of a [`Sparse`] in use: mapped from the next submission on, and not
/// unmapped while the span is held.
pub(crate) struct Span {
    sparse: Arc<Sparse>,
    first: u32,
    last: u32,
}

/// Where a chunk's mapping stands.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Residency {
    /// Not mapped, its piece kept for a user (it waits in `to_map`).
    Unbound,
    /// Its mapping is in the [`send`] under way.
    Binding,
    /// Mapped.
    Bound,
    /// Its mapping to NULL is in the [`send`] under way.
    Unbinding,
    /// A map or unmap of it returned an error after the queue may have run it: mapped again from `to_map` while used, else unmapped again.
    Uncertain,
}

/// A run of heap tiles a chunk is mapped to: [`crate::heaps::Tiles`], or a stand-in in tests.
trait TileRun {
    fn heap(&self) -> HeapId;
    fn at(&self) -> u64;
}

impl TileRun for crate::heaps::Tiles {
    fn heap(&self) -> HeapId {
        crate::heaps::Tiles::heap(self)
    }

    fn at(&self) -> u64 {
        crate::heaps::Tiles::at(self)
    }
}

/// A chunk with memory: its users, its piece, its mapping, and since when ([`crate::host::now_us`]) it has had no user.
struct Chunk<T> {
    users: u32,
    tiles: T,
    state: Residency,
    idle_at: Option<u64>,
    /// Its piece was named in a sent bind: it goes back only through retirement, never at once.
    sent: bool,
}

/// A buffer alive, by its id: its chunks with memory, by index. `dead`: its owner and spans are
/// gone; its mapped chunks are mapped to NULL at the next [`send`], then it goes.
struct Entry<T> {
    resource: BufferId,
    /// Other reserved buffers that show the same memory, each from that many tiles on: a chunk is mapped in all of them at once.
    others: Vec<(BufferId, u32)>,
    chunk: u64,
    width: u64,
    class: Class,
    chunks: BTreeMap<u32, Chunk<T>>,
    dead: bool,
}

/// The buffers alive and the next [`send`]'s work: chunks to map, chunks gone idle (oldest first), buffers ended, pieces let go to retire.
struct Registry<T> {
    buffers: BTreeMap<u64, Entry<T>>,
    next: u64,
    to_map: BTreeSet<(u64, u32)>,
    idle: VecDeque<(u64, u64, u32)>,
    dead: Vec<u64>,
    back: Vec<T>,
}

static SPARSE: Mutex<Registry<crate::heaps::Tiles>> = Mutex::new(Registry::new());

fn registry() -> std::sync::MutexGuard<'static, Registry<crate::heaps::Tiles>> {
    SPARSE.lock().unwrap_or_else(|e| e.into_inner())
}

static PENDING_NOW: AtomicBool = AtomicBool::new(false);
static NEXT_IDLE_US: AtomicU64 = AtomicU64::new(u64::MAX);

static BIND_FAILED: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.sparse", "bind_failed")
    .what("sparse map sends that returned an error; their chunks are kept uncertain and mapped again");
static UNBIND_FAILED: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.sparse", "unbind_failed")
    .what("sparse unmap sends that returned an error; their chunks keep their pieces and are unmapped again");

#[inline]
fn send_due(pending_now: bool, next_idle_us: u64, now_us: u64) -> bool {
    pending_now || (next_idle_us != u64::MAX && now_us >= next_idle_us)
}

impl<T> Registry<T> {
    const fn new() -> Self {
        Registry {
            buffers: BTreeMap::new(),
            next: 0,
            to_map: BTreeSet::new(),
            idle: VecDeque::new(),
            dead: Vec::new(),
            back: Vec::new(),
        }
    }

    /// A new buffer with no chunk; its id.
    fn add(&mut self, resource: BufferId, chunk: u64, width: u64, class: Class) -> u64 {
        let id = self.next;
        self.next += 1;
        self.buffers.insert(id, Entry { resource, others: Vec::new(), chunk, width, class, chunks: BTreeMap::new(), dead: false });
        id
    }

    fn pending_now(&self) -> bool {
        !self.to_map.is_empty() || !self.dead.is_empty() || !self.back.is_empty()
    }

    fn sync_pending_with(&self, pending_now: bool) {
        let next_idle = self.idle.front().map_or(u64::MAX, |&(at, _, _)| at.saturating_add(IDLE_US));
        NEXT_IDLE_US.store(next_idle, Ordering::Release);
        PENDING_NOW.store(pending_now, Ordering::Release);
    }
}

/// Chunk `k` of a buffer of `class` gives up its `bytes`: its piece at once if no bind named it, else into `back` for the next [`send`] to retire.
fn let_go<T>(k: Chunk<T>, class: Class, bytes: u64, back: &mut Vec<T>) {
    HELD[class as usize].fetch_sub(bytes, Ordering::Relaxed);
    if k.sent {
        back.push(k.tiles);
        PENDING_NOW.store(true, Ordering::Release);
    }
}

/// The device's tiled resources tier, asked once (-1: not yet).
static TIER: AtomicI32 = AtomicI32::new(-1);

/// Per [`Class`]: reserved buffers alive, their bytes, bytes of chunks with memory, chunks
/// mapped; buffers made whole in place of reserved ones and spans refused for want of heap
/// memory, since the start; chunks mapped and unmapped since the last report.
static BUFFERS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static RESERVED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static HELD: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static MAPPED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static WHOLE: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static REFUSED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static MAPS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static UNMAPS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];

/// The device's tiled resources tier (0 where it is not known).
fn tier() -> i32 {
    let known = TIER.load(Ordering::Relaxed);
    if known >= 0 {
        return known;
    }
    let mut tier = crate::backend::backend().map_or(0, |b| b.capabilities().tiled_resources_tier as i32);
    if tier >= 1 && std::env::var_os("VSV_RT_WHOLE").is_some() {
        tier = 0;
    }
    TIER.store(tier, Ordering::Relaxed);
    tier
}

/// A buffer of `class` was made whole where a reserved one was asked for (counted).
pub(crate) fn whole(class: Class) {
    WHOLE[class as usize].fetch_add(1, Ordering::Relaxed);
}

impl Sparse {
    /// A reserved buffer of `size` bytes (on `chunk`, whole tiles) starting in `state`, with
    /// unordered access, nothing mapped. `None` below the tiled resources tier its class needs
    /// ([`Class::tier`]) or where it cannot be made (said once): the caller makes the buffer
    /// whole.
    pub(crate) fn new(size: u64, chunk: u64, state: u32, class: Class) -> Option<Arc<Sparse>> {
        let backend = crate::backend::backend()?;
        if tier() < class.tier() || chunk == 0 || !chunk.is_multiple_of(TILE) {
            return None;
        }
        let width = size.max(1).next_multiple_of(chunk);
        if width / chunk > u64::from(u32::MAX) {
            return None;
        }
        let Ok(resource) = backend.create_reserved_buffer(width, state) else {
            return None;
        };
        let id = registry().add(resource, chunk, width, class);
        BUFFERS[class as usize].fetch_add(1, Ordering::Relaxed);
        RESERVED[class as usize].fetch_add(width, Ordering::Relaxed);
        Some(Arc::new(Sparse { id, resource, width, chunk, class }))
    }

    /// `resource`, a reserved buffer of `size` bytes (on `chunk`) that its maker placed, and `others` that show its bytes from so many tiles on; all of them go with it.
    pub(crate) fn over(resource: BufferId, others: Vec<(BufferId, u32)>, size: u64, chunk: u64, class: Class) -> Arc<Sparse> {
        let id = {
            let mut r = registry();
            let id = r.add(resource, chunk, size, class);
            r.buffers.get_mut(&id).expect("just added").others = others;
            id
        };
        BUFFERS[class as usize].fetch_add(1, Ordering::Relaxed);
        RESERVED[class as usize].fetch_add(size, Ordering::Relaxed);
        Arc::new(Sparse { id, resource, width: size, chunk, class })
    }

    /// The buffer (its width the size asked for, on its chunk).
    pub(crate) fn resource(&self) -> BufferId {
        self.resource
    }

    /// A span of the `len` bytes at `at` (from its start): every chunk they touch counts a user
    /// more, and one with no memory takes a piece of a heap now. `None` (counted, said once)
    /// where a piece cannot be had: nothing is taken. `None` too for bytes past its end (not
    /// reached: its users' ranges lie in it).
    pub(crate) fn span(self: &Arc<Self>, at: u64, len: u64) -> Option<Span> {
        if at >= self.width {
            return None;
        }
        let end = (at + len.max(1)).min(self.width);
        let (first, last) = ((at / self.chunk) as u32, ((end - 1) / self.chunk) as u32);
        let mut r = registry();
        let take = || crate::heaps::tiles(crate::heaps::Kind::Card, self.class.pool(), self.chunk);
        if !hold(&mut r, self.id, first, last, take) {
            return None;
        }
        if !r.to_map.is_empty() {
            PENDING_NOW.store(true, Ordering::Release);
        }
        Some(Span { sparse: self.clone(), first, last })
    }
}

/// Chunks `first` to `last` of buffer `id` count a user more, new ones taking a piece from `take`; false (nothing held) if one cannot.
fn hold<T>(r: &mut Registry<T>, id: u64, first: u32, last: u32, mut take: impl FnMut() -> Option<T>) -> bool {
    let Registry { buffers, to_map, .. } = &mut *r;
    let Some(entry) = buffers.get_mut(&id) else { return false };
    for c in first..=last {
        if let Some(k) = entry.chunks.get_mut(&c) {
            k.users += 1;
            k.idle_at = None;
            if matches!(k.state, Residency::Unbinding | Residency::Uncertain) {
                to_map.insert((id, c));
            }
            continue;
        }
        if let Some(tiles) = take() {
            entry.chunks.insert(c, Chunk { users: 1, tiles, state: Residency::Unbound, idle_at: None, sent: false });
            to_map.insert((id, c));
            HELD[entry.class as usize].fetch_add(entry.chunk, Ordering::Relaxed);
            continue;
        }
        let (class, bytes) = (entry.class, entry.chunk);
        if c > first {
            release(r, id, first, c - 1, crate::host::now_us());
        }
        REFUSED[class as usize].fetch_add(1, Ordering::Relaxed);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                bytes,
                "no heap memory for a chunk of a reserved buffer: what would use it is refused (said once, counted)"
            );
        });
        return false;
    }
    true
}

impl Drop for Sparse {
    /// Its unbound chunks give their pieces back now; the rest are unmapped at the next [`send`], then the buffer goes.
    fn drop(&mut self) {
        let ended = end(&mut registry(), self.id);
        // (a submission running now may have used it)
        for resource in ended {
            if let Some(host) = crate::host::host() {
                host.retire_buffer(resource);
            } else if let Some(b) = crate::backend::backend() {
                b.destroy_buffer(resource);
            }
        }
    }
}

/// Buffer `id`'s owner is gone: its buffers if no chunk may be mapped, else none and it waits dead for [`send`].
fn end<T>(r: &mut Registry<T>, id: u64) -> Vec<BufferId> {
    let Registry { buffers, to_map, dead, back, .. } = r;
    let Some(entry) = buffers.get_mut(&id) else { return Vec::new() };
    let unbound: Vec<u32> = entry.chunks.iter().filter(|(_, k)| k.state == Residency::Unbound).map(|(&c, _)| c).collect();
    for c in unbound {
        to_map.remove(&(id, c));
        if let Some(k) = entry.chunks.remove(&c) {
            let_go(k, entry.class, entry.chunk, back);
        }
    }
    let class = entry.class as usize;
    if entry.chunks.is_empty() {
        RESERVED[class].fetch_sub(entry.width, Ordering::Relaxed);
        BUFFERS[class].fetch_sub(1, Ordering::Relaxed);
        return buffers.remove(&id).map_or_else(Vec::new, Entry::all);
    }
    entry.dead = true;
    dead.push(id);
    PENDING_NOW.store(true, Ordering::Release);
    Vec::new()
}

impl Span {
    /// Its chunks: the buffer's id, the first and the last.
    pub(crate) fn chunks(&self) -> (u64, u32, u32) {
        (self.sparse.id, self.first, self.last)
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        release(&mut registry(), self.sparse.id, self.first, self.last, crate::host::now_us());
    }
}

/// Chunks `first` to `last` of buffer `id` count a user less; an unused one is let go if unbound ([`let_go`]), left to an unbinding commit, else idle from `now`.
fn release<T>(r: &mut Registry<T>, id: u64, first: u32, last: u32, now: u64) {
    let Registry { buffers, to_map, idle, back, .. } = r;
    let Some(entry) = buffers.get_mut(&id) else { return };
    for c in first..=last {
        let Some(k) = entry.chunks.get_mut(&c) else { continue };
        k.users = k.users.saturating_sub(1);
        if k.users > 0 {
            continue;
        }
        match k.state {
            Residency::Unbound => {
                to_map.remove(&(id, c));
                if let Some(k) = entry.chunks.remove(&c) {
                    let_go(k, entry.class, entry.chunk, back);
                }
            }
            Residency::Binding | Residency::Bound | Residency::Uncertain => {
                k.idle_at = Some(now);
                let was_empty = idle.is_empty();
                idle.push_back((now, id, c));
                if was_empty {
                    NEXT_IDLE_US.store(now.saturating_add(IDLE_US), Ordering::Release);
                }
            }
            Residency::Unbinding => {}
        }
    }
}

/// A planned [`send`]: its binds, the chunks they move (unmaps with their prior state), the idle entries taken, the ended buffers.
#[derive(Default)]
struct SparseTxn {
    maps: Vec<SparseBindOp>,
    unmaps: Vec<SparseBindOp>,
    binding: Vec<(u64, u32)>,
    unbinding: Vec<(u64, u32, Residency)>,
    idled: Vec<(u64, u64, u32)>,
    dead: Vec<u64>,
}

/// A commit's result: pieces and buffers to retire, chunks whose bind failed.
struct Committed<T> {
    back: Vec<T>,
    ended: Vec<BufferId>,
    failed_maps: u32,
    failed_unmaps: u32,
    pending_now: bool,
}

/// The chunks a [`send`] could not map or unmap: kept and sent again at the next one.
#[must_use]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SparseSent {
    pub failed_maps: u32,
    pub failed_unmaps: u32,
}

#[cfg(test)]
thread_local! {
    static TEST_SEND_OVERRIDE: std::cell::Cell<Option<SparseSent>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_test_send_override<R>(sent: SparseSent, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<SparseSent>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_SEND_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = TEST_SEND_OVERRIDE.with(|slot| slot.replace(Some(sent)));
    let _reset = Reset(prev);
    f()
}

pub(crate) fn has_pending_maps() -> bool {
    !registry().to_map.is_empty()
}

impl<T> Entry<T> {
    fn all(self) -> Vec<BufferId> {
        std::iter::once(self.resource).chain(self.others.into_iter().map(|o| o.0)).collect()
    }
}

/// The ops that map chunk `c` of `e` to `tiles`, or to NULL, in each of its buffers.
fn bind_ops<'a, T: TileRun>(e: &'a Entry<T>, c: u32, tiles: Option<&T>) -> impl Iterator<Item = SparseBindOp> + 'a {
    let count = (e.chunk / TILE) as u32;
    let heap = tiles.map(|t| (t.heap(), (t.at() / TILE) as u32));
    let first = c * count;
    std::iter::once((e.resource, 0)).chain(e.others.iter().copied()).filter_map(move |(buffer, from)| {
        // What of the chunk lies before the buffer's first tile.
        let before = from.saturating_sub(first);
        (before < count).then(|| SparseBindOp {
            buffer,
            tile_offset: first + before - from,
            tile_count: count - before,
            heap: heap.map(|(heap, at)| (heap, at + before)),
        })
    })
}

/// Marks the next [`send`]'s chunks `Binding` or `Unbinding` and collects their binds; no count, piece or buffer changes.
fn plan<T: TileRun>(r: &mut Registry<T>, now: u64) -> SparseTxn {
    let mut txn = SparseTxn::default();
    let Registry { buffers, to_map, idle, dead, .. } = r;
    to_map.retain(|&(id, c)| {
        let Some(e) = buffers.get_mut(&id).filter(|e| !e.dead) else { return false };
        let Some(k) = e.chunks.get_mut(&c) else { return false };
        match k.state {
            Residency::Unbound | Residency::Uncertain => {
                k.state = Residency::Binding;
                k.sent = true;
                txn.binding.push((id, c));
                txn.maps.extend(bind_ops(e, c, Some(&e.chunks[&c].tiles)));
                true
            }
            Residency::Bound => false,
            Residency::Binding | Residency::Unbinding => true,
        }
    });
    while let Some(&(at, id, c)) = idle.front() {
        if at.saturating_add(IDLE_US) > now {
            break;
        }
        idle.pop_front();
        let Some(e) = buffers.get_mut(&id).filter(|e| !e.dead) else { continue };
        let Some(k) = e.chunks.get_mut(&c) else { continue };
        if !matches!(k.state, Residency::Bound | Residency::Uncertain) || k.users != 0 || k.idle_at != Some(at) {
            continue;
        }
        txn.unbinding.push((id, c, k.state));
        k.state = Residency::Unbinding;
        txn.idled.push((at, id, c));
        txn.unmaps.extend(bind_ops(e, c, None));
    }
    for id in std::mem::take(dead) {
        let Some(e) = buffers.get_mut(&id) else { continue };
        let mut moved = Vec::new();
        for (&c, k) in e.chunks.iter_mut() {
            if matches!(k.state, Residency::Bound | Residency::Uncertain) {
                moved.push((c, k.state));
                k.state = Residency::Unbinding;
            }
        }
        for (c, was) in moved {
            txn.unbinding.push((id, c, was));
            txn.unmaps.extend(bind_ops(e, c, None));
        }
        txn.dead.push(id);
    }
    txn
}

/// Applies a planned [`send`] given whether its unmaps and maps succeeded; failed chunks keep their pieces, turn uncertain and are queued again.
fn commit<T>(r: &mut Registry<T>, txn: SparseTxn, unmapped: bool, mapped: bool, now: u64) -> Committed<T> {
    let mut done = Committed {
        back: Vec::new(),
        ended: Vec::new(),
        failed_maps: 0,
        failed_unmaps: 0,
        pending_now: false,
    };
    let Registry { buffers, to_map, idle, dead, back, .. } = &mut *r;
    done.back.append(back);
    if unmapped {
        for &(id, c, was) in &txn.unbinding {
            let Some(e) = buffers.get_mut(&id) else { continue };
            let Some(k) = e.chunks.get_mut(&c).filter(|k| k.state == Residency::Unbinding) else { continue };
            let class = e.class as usize;
            if was == Residency::Bound {
                MAPPED[class].fetch_sub(1, Ordering::Relaxed);
            }
            UNMAPS[class].fetch_add(1, Ordering::Relaxed);
            if k.users > 0 {
                k.state = Residency::Unbound;
                continue;
            }
            if let Some(k) = e.chunks.remove(&c) {
                done.back.push(k.tiles);
                HELD[class].fetch_sub(e.chunk, Ordering::Relaxed);
            }
        }
        for &id in &txn.dead {
            let Some(e) = buffers.get(&id) else { continue };
            if !e.chunks.is_empty() {
                dead.push(id);
                continue;
            }
            let class = e.class as usize;
            RESERVED[class].fetch_sub(e.width, Ordering::Relaxed);
            BUFFERS[class].fetch_sub(1, Ordering::Relaxed);
            if let Some(e) = buffers.remove(&id) {
                done.ended.extend(e.all());
            }
        }
    } else {
        for &(id, c, was) in &txn.unbinding {
            let Some(e) = buffers.get_mut(&id) else { continue };
            let class = e.class as usize;
            let Some(k) = e.chunks.get_mut(&c).filter(|k| k.state == Residency::Unbinding) else { continue };
            k.state = Residency::Uncertain;
            if was == Residency::Bound {
                MAPPED[class].fetch_sub(1, Ordering::Relaxed);
            }
            if k.users == 0 {
                to_map.remove(&(id, c));
            }
            done.failed_unmaps += 1;
        }
        for &(at, id, c) in txn.idled.iter().rev() {
            let Some(k) = buffers.get_mut(&id).and_then(|e| e.chunks.get_mut(&c)) else { continue };
            if k.users == 0 {
                k.idle_at = Some(at);
                idle.push_front((at, id, c));
            }
        }
        dead.extend_from_slice(&txn.dead);
        UNBIND_FAILED.hit();
    }
    for &(id, c) in &txn.binding {
        let Some(e) = buffers.get_mut(&id) else { continue };
        let Some(k) = e.chunks.get_mut(&c).filter(|k| k.state == Residency::Binding) else { continue };
        if !mapped {
            k.state = Residency::Uncertain;
            to_map.insert((id, c));
            done.failed_maps += 1;
            continue;
        }
        k.state = Residency::Bound;
        to_map.remove(&(id, c));
        let class = e.class as usize;
        MAPPED[class].fetch_add(1, Ordering::Relaxed);
        MAPS[class].fetch_add(1, Ordering::Relaxed);
        if k.users == 0 {
            k.idle_at = Some(now);
            idle.push_back((now, id, c));
        }
    }
    if !mapped {
        BIND_FAILED.hit();
    }
    done.pending_now = r.pending_now() || !unmapped || done.failed_maps > 0;
    r.sync_pending_with(done.pending_now);
    done
}

/// Maps taken chunks and unmaps idle and ended ones ahead of the submission being prepared (under the execution lock); failures retry next call.
pub(crate) fn send(host: &crate::host::Host) -> SparseSent {
    #[cfg(test)]
    if let Some(sent) = TEST_SEND_OVERRIDE.with(std::cell::Cell::get) {
        return sent;
    }
    let pending_now = PENDING_NOW.load(Ordering::Acquire);
    let next_idle = NEXT_IDLE_US.load(Ordering::Acquire);
    if !pending_now && next_idle == u64::MAX {
        return SparseSent::default();
    }
    let now = crate::host::now_us();
    if !send_due(pending_now, next_idle, now) {
        return SparseSent::default();
    }
    let txn = plan(&mut registry(), now);
    let sent = |ops: &[SparseBindOp], what: &str| {
        ops.is_empty()
            || host
                .bind_sparse(QueueKind::Graphics, ops)
                .inspect_err(|e| tracing::debug!(error = %e, ops = ops.len(), what, "sparse bind failed"))
                .is_ok()
    };
    let unmapped = sent(&txn.unmaps, "unmap");
    let mapped = sent(&txn.maps, "map");
    let done = commit(&mut registry(), txn, unmapped, mapped, crate::host::now_us());
    if !done.back.is_empty() || !done.ended.is_empty() {
        let ended: Vec<DropBuffer> = done.ended.into_iter().map(DropBuffer).collect();
        crate::host::retire((ended, done.back));
    }
    SparseSent { failed_maps: done.failed_maps, failed_unmaps: done.failed_unmaps }
}

/// A class's counts for the ray-tracing report.
#[cfg(feature = "diagnostics")]
pub(crate) struct Counts {
    /// The device's tiled resources tier (0: none, or not asked yet).
    pub(crate) tier: i32,
    /// Reserved buffers alive, their bytes, bytes with memory (chunks taken or mapped), chunks
    /// mapped.
    pub(crate) buffers: u64,
    pub(crate) reserved: u64,
    pub(crate) held: u64,
    pub(crate) mapped: u64,
    /// Since the start: buffers made whole in place of reserved ones, spans refused for want
    /// of heap memory.
    pub(crate) whole: u64,
    pub(crate) refused: u64,
    /// Since the last report: chunks mapped, unmapped.
    pub(crate) maps: u64,
    pub(crate) unmaps: u64,
}

/// [`Counts`] of `class` (the report takes those since the last).
#[cfg(feature = "diagnostics")]
pub(crate) fn counts(class: Class) -> Counts {
    let i = class as usize;
    let get = |a: &[AtomicU64; CLASSES]| a[i].load(Ordering::Relaxed);
    Counts {
        tier: TIER.load(Ordering::Relaxed).max(0),
        buffers: get(&BUFFERS),
        reserved: get(&RESERVED),
        held: get(&HELD),
        mapped: get(&MAPPED),
        whole: get(&WHOLE),
        refused: get(&REFUSED),
        maps: MAPS[i].swap(0, Ordering::Relaxed),
        unmaps: UNMAPS[i].swap(0, Ordering::Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::{Class, IDLE_US, Registry, Residency, TILE, TileRun, commit, end, hold, plan, release, send_due};
    use vesuvite_gpu_abi::{BufferId, HeapId};

    #[derive(Debug, PartialEq, Eq)]
    struct FakeTiles(u32);

    impl TileRun for FakeTiles {
        fn heap(&self) -> HeapId {
            HeapId::from_parts(7, 1)
        }

        fn at(&self) -> u64 {
            u64::from(self.0) * TILE
        }
    }

    const T0: u64 = 1_000_000;

    fn buffer(r: &mut Registry<FakeTiles>, n: u32, class: Class) -> u64 {
        r.add(BufferId::from_parts(n, 1), TILE, 8 * TILE, class)
    }

    fn hold_new(r: &mut Registry<FakeTiles>, id: u64, first: u32, last: u32, next: &mut u32) {
        let took = hold(r, id, first, last, || {
            *next += 1;
            Some(FakeTiles(*next))
        });
        assert!(took);
    }

    fn state(r: &Registry<FakeTiles>, id: u64, c: u32) -> Option<Residency> {
        r.buffers.get(&id)?.chunks.get(&c).map(|k| k.state)
    }

    fn tiles(r: &Registry<FakeTiles>, id: u64, c: u32) -> Option<u32> {
        r.buffers.get(&id)?.chunks.get(&c).map(|k| k.tiles.0)
    }

    fn bind_all(r: &mut Registry<FakeTiles>, now: u64) {
        let txn = plan(r, now);
        let done = commit(r, txn, true, true, now);
        assert_eq!((done.failed_maps, done.failed_unmaps), (0, 0));
    }

    #[test]
    fn sparse_send_skips_mutex_while_idle_chunks_are_cooling_down() {
        assert!(!send_due(false, u64::MAX, 1_000_000));
        assert!(send_due(true, u64::MAX, 1_000_000));
        let due = 10_000u64 + IDLE_US;
        assert!(!send_due(false, due, due - 1));
        assert!(send_due(false, due, due));
        assert!(send_due(false, due, due + 500));
    }

    #[test]
    fn failed_map_leaves_chunk_uncertain_and_queued_for_retry() {
        let (mut r, mut next) = (Registry::new(), 0);
        let id = buffer(&mut r, 1, Class::Structures);
        hold_new(&mut r, id, 0, 1, &mut next);
        let txn = plan(&mut r, T0);
        assert_eq!(txn.maps.len(), 2);
        assert_eq!(state(&r, id, 0), Some(Residency::Binding));
        assert!(r.to_map.contains(&(id, 0)), "a chunk being bound stays queued until its commit");
        let done = commit(&mut r, txn, true, false, T0);
        assert_eq!(done.failed_maps, 2);
        assert!(done.back.is_empty());
        for c in 0..=1 {
            assert_eq!(state(&r, id, c), Some(Residency::Uncertain));
            assert!(r.to_map.contains(&(id, c)));
            assert_eq!(tiles(&r, id, c), Some(c + 1));
        }
        let txn = plan(&mut r, T0 + 1);
        assert_eq!(txn.maps.len(), 2, "uncertain chunks are mapped again");
        assert_eq!(txn.maps[1].heap, Some((HeapId::from_parts(7, 1), 2)));
        let done = commit(&mut r, txn, true, true, T0 + 1);
        assert_eq!(done.failed_maps, 0);
        assert_eq!(state(&r, id, 1), Some(Residency::Bound));
        assert!(r.to_map.is_empty());
    }

    #[test]
    fn failed_unmap_keeps_tiles_uncertain_and_requeues_idle() {
        let (mut r, mut next) = (Registry::new(), 0);
        let id = buffer(&mut r, 1, Class::Structures);
        hold_new(&mut r, id, 0, 0, &mut next);
        bind_all(&mut r, T0);
        release(&mut r, id, 0, 0, T0 + 5);
        let txn = plan(&mut r, T0 + 5 + IDLE_US);
        assert_eq!(txn.unmaps.len(), 1);
        assert_eq!(txn.unmaps[0].heap, None);
        assert_eq!(state(&r, id, 0), Some(Residency::Unbinding));
        r.idle.push_back((T0 + 9, id, 3));
        let done = commit(&mut r, txn, false, true, T0 + 5 + IDLE_US);
        assert_eq!(done.failed_unmaps, 1);
        assert!(done.back.is_empty(), "tiles never go back on a failed unmap");
        assert_eq!(state(&r, id, 0), Some(Residency::Uncertain), "the queue may have run the unmap");
        assert_eq!(tiles(&r, id, 0), Some(1));
        assert_eq!(r.idle.front(), Some(&(T0 + 5, id, 0)), "requeued ahead of younger idle entries");
        assert_eq!(r.buffers[&id].chunks[&0].idle_at, Some(T0 + 5));
        let txn = plan(&mut r, T0 + 5 + IDLE_US);
        assert_eq!(txn.unmaps.len(), 1, "the unmap is retried");
    }

    #[test]
    fn ok_unmap_hands_tiles_to_retire_only_after_commit() {
        let (mut r, mut next) = (Registry::new(), 0);
        let id = buffer(&mut r, 1, Class::Positions);
        hold_new(&mut r, id, 2, 2, &mut next);
        bind_all(&mut r, T0);
        release(&mut r, id, 2, 2, T0);
        let txn = plan(&mut r, T0 + IDLE_US);
        assert_eq!(txn.unmaps.len(), 1);
        assert_eq!(tiles(&r, id, 2), Some(1), "the plan leaves the piece with its chunk");
        let done = commit(&mut r, txn, true, true, T0 + IDLE_US);
        assert_eq!(done.back, vec![FakeTiles(1)]);
        assert_eq!(state(&r, id, 2), None);
        assert!(done.ended.is_empty());
    }

    #[test]
    fn span_during_unbinding_requeues_map_and_keeps_tiles() {
        let (mut r, mut next) = (Registry::new(), 0);
        let id = buffer(&mut r, 1, Class::Structures);
        hold_new(&mut r, id, 0, 0, &mut next);
        bind_all(&mut r, T0);
        release(&mut r, id, 0, 0, T0);
        let txn = plan(&mut r, T0 + IDLE_US);
        assert_eq!(txn.unmaps.len(), 1);
        hold_new(&mut r, id, 0, 0, &mut next);
        assert_eq!(next, 1, "an unbinding chunk takes no new piece");
        assert!(r.to_map.contains(&(id, 0)));
        let done = commit(&mut r, txn, true, true, T0 + IDLE_US);
        assert!(done.back.is_empty());
        assert_eq!(state(&r, id, 0), Some(Residency::Unbound));
        assert_eq!(tiles(&r, id, 0), Some(1));
        let txn = plan(&mut r, T0 + IDLE_US + 1);
        assert_eq!(txn.maps.len(), 1, "the chunk is mapped again");
        assert_eq!(state(&r, id, 0), Some(Residency::Binding));
    }

    #[test]
    fn span_drop_after_raced_unbinding_ok_does_not_free_tiles_before_retire() {
        let (mut r, mut next) = (Registry::new(), 0);
        let id = buffer(&mut r, 1, Class::Structures);
        hold_new(&mut r, id, 0, 0, &mut next);
        bind_all(&mut r, T0);
        release(&mut r, id, 0, 0, T0);
        let txn = plan(&mut r, T0 + IDLE_US);
        assert_eq!(txn.unmaps.len(), 1);
        hold_new(&mut r, id, 0, 0, &mut next);
        let done = commit(&mut r, txn, true, true, T0 + IDLE_US);
        assert!(done.back.is_empty());
        assert_eq!(state(&r, id, 0), Some(Residency::Unbound));
        release(&mut r, id, 0, 0, T0 + IDLE_US + 1);
        assert_eq!(state(&r, id, 0), None);
        assert!(!r.to_map.contains(&(id, 0)));
        assert_eq!(r.back, vec![FakeTiles(1)], "an unmapped piece waits for retirement, not the heap");
        let txn = plan(&mut r, T0 + IDLE_US + 2);
        assert!(txn.maps.is_empty() && txn.unmaps.is_empty());
        let done = commit(&mut r, txn, true, true, T0 + IDLE_US + 2);
        assert_eq!(done.back, vec![FakeTiles(1)], "the next send hands it to fence-keyed retirement");
        assert!(r.back.is_empty());
    }

    #[test]
    fn failed_unmap_with_raced_span_marks_uncertain_and_remaps_on_next_plan() {
        let (mut r, mut next) = (Registry::new(), 0);
        let id = buffer(&mut r, 1, Class::Structures);
        hold_new(&mut r, id, 0, 0, &mut next);
        bind_all(&mut r, T0);
        release(&mut r, id, 0, 0, T0);
        let txn = plan(&mut r, T0 + IDLE_US);
        assert_eq!(txn.unmaps.len(), 1);
        hold_new(&mut r, id, 0, 0, &mut next);
        assert!(r.to_map.contains(&(id, 0)));
        let done = commit(&mut r, txn, false, true, T0 + IDLE_US);
        assert_eq!(done.failed_unmaps, 1);
        assert!(done.back.is_empty());
        assert_eq!(state(&r, id, 0), Some(Residency::Uncertain));
        assert!(r.to_map.contains(&(id, 0)), "the raced span's remap is kept");
        assert!(r.idle.is_empty(), "a used chunk is not requeued idle");
        let txn = plan(&mut r, T0 + IDLE_US + 1);
        assert!(txn.unmaps.is_empty());
        assert_eq!(txn.maps.len(), 1, "an uncertain chunk with a user is mapped again");
        assert_eq!(txn.maps[0].heap, Some((HeapId::from_parts(7, 1), 1)));
        assert_eq!(state(&r, id, 0), Some(Residency::Binding));
        let done = commit(&mut r, txn, true, true, T0 + IDLE_US + 1);
        assert_eq!(done.failed_maps, 0);
        assert_eq!(state(&r, id, 0), Some(Residency::Bound));
        assert!(r.to_map.is_empty());
    }

    #[test]
    fn span_acquired_after_failed_unmap_queues_remap() {
        let (mut r, mut next) = (Registry::new(), 0);
        let id = buffer(&mut r, 1, Class::Structures);
        hold_new(&mut r, id, 0, 0, &mut next);
        bind_all(&mut r, T0);
        release(&mut r, id, 0, 0, T0);
        let txn = plan(&mut r, T0 + IDLE_US);
        assert_eq!(txn.unmaps.len(), 1);
        let done = commit(&mut r, txn, false, true, T0 + IDLE_US);
        assert_eq!(done.failed_unmaps, 1);
        assert_eq!(state(&r, id, 0), Some(Residency::Uncertain));
        assert!(!r.to_map.contains(&(id, 0)), "an unused chunk is not queued for a map");
        hold_new(&mut r, id, 0, 0, &mut next);
        assert_eq!(next, 1, "an uncertain chunk takes no new piece");
        assert!(r.to_map.contains(&(id, 0)), "the new user queues the remap");
        let txn = plan(&mut r, T0 + IDLE_US + 1);
        assert!(txn.unmaps.is_empty());
        assert_eq!(txn.maps.len(), 1, "the chunk is mapped again");
        assert_eq!(txn.maps[0].heap, Some((HeapId::from_parts(7, 1), 1)));
        assert_eq!(state(&r, id, 0), Some(Residency::Binding));
        let done = commit(&mut r, txn, true, true, T0 + IDLE_US + 1);
        assert_eq!(done.failed_maps, 0);
        assert_eq!(state(&r, id, 0), Some(Residency::Bound));
        assert!(r.to_map.is_empty());
    }

    #[test]
    fn failed_unmap_after_raced_span_dropped_retries_the_unmap() {
        let (mut r, mut next) = (Registry::new(), 0);
        let id = buffer(&mut r, 1, Class::Structures);
        hold_new(&mut r, id, 0, 0, &mut next);
        bind_all(&mut r, T0);
        release(&mut r, id, 0, 0, T0);
        let txn = plan(&mut r, T0 + IDLE_US);
        hold_new(&mut r, id, 0, 0, &mut next);
        release(&mut r, id, 0, 0, T0 + IDLE_US);
        let done = commit(&mut r, txn, false, true, T0 + IDLE_US);
        assert_eq!(done.failed_unmaps, 1);
        assert!(done.back.is_empty() && r.back.is_empty(), "tiles never go back on a failed unmap");
        assert_eq!(state(&r, id, 0), Some(Residency::Uncertain));
        assert!(!r.to_map.contains(&(id, 0)), "an unused chunk is not mapped again");
        assert_eq!(r.idle.front(), Some(&(T0, id, 0)));
        let txn = plan(&mut r, T0 + IDLE_US + 1);
        assert!(txn.maps.is_empty());
        assert_eq!(txn.unmaps.len(), 1, "the unmap is retried");
        let done = commit(&mut r, txn, true, true, T0 + IDLE_US + 1);
        assert_eq!(done.back, vec![FakeTiles(1)]);
        assert_eq!(state(&r, id, 0), None);
    }

    #[test]
    fn release_never_frees_tiles_of_a_binding_or_uncertain_chunk() {
        let (mut r, mut next) = (Registry::new(), 0);
        let id = buffer(&mut r, 1, Class::Structures);
        hold_new(&mut r, id, 0, 1, &mut next);
        release(&mut r, id, 1, 1, T0);
        assert_eq!(state(&r, id, 1), None, "an unbound chunk gives its piece back at once");
        assert!(r.back.is_empty(), "a piece no bind named skips retirement");
        assert!(!r.to_map.contains(&(id, 1)));
        let txn = plan(&mut r, T0);
        release(&mut r, id, 0, 0, T0);
        assert_eq!(state(&r, id, 0), Some(Residency::Binding));
        assert_eq!(r.idle.back(), Some(&(T0, id, 0)));
        let done = commit(&mut r, txn, true, false, T0);
        assert_eq!(done.failed_maps, 1);
        assert_eq!(state(&r, id, 0), Some(Residency::Uncertain));
        hold_new(&mut r, id, 0, 0, &mut next);
        release(&mut r, id, 0, 0, T0 + 1);
        assert_eq!(state(&r, id, 0), Some(Residency::Uncertain));
        assert_eq!(tiles(&r, id, 0), Some(1));
        assert!(end(&mut r, id).is_empty(), "an uncertain chunk keeps its buffer until it is unmapped");
        assert_eq!(state(&r, id, 0), Some(Residency::Uncertain));
    }

    #[test]
    fn dead_buffer_with_failed_unmap_stays_dead_and_retries() {
        let (mut r, mut next) = (Registry::new(), 0);
        let id = buffer(&mut r, 4, Class::Structures);
        hold_new(&mut r, id, 0, 1, &mut next);
        bind_all(&mut r, T0);
        release(&mut r, id, 0, 1, T0);
        assert!(end(&mut r, id).is_empty());
        assert_eq!(r.dead, vec![id]);
        let txn = plan(&mut r, T0 + 1);
        assert_eq!(txn.unmaps.len(), 2);
        assert!(r.dead.is_empty());
        let done = commit(&mut r, txn, false, true, T0 + 1);
        assert_eq!(done.failed_unmaps, 2);
        assert!(done.back.is_empty() && done.ended.is_empty());
        assert!(r.buffers[&id].dead);
        assert_eq!(r.dead, vec![id]);
        assert_eq!(state(&r, id, 1), Some(Residency::Uncertain));
        let txn = plan(&mut r, T0 + 2);
        assert_eq!(txn.unmaps.len(), 2, "the dead buffer's unmaps are retried");
        let done = commit(&mut r, txn, true, true, T0 + 2);
        assert_eq!(done.ended, vec![BufferId::from_parts(4, 1)]);
        assert_eq!(done.back, vec![FakeTiles(1), FakeTiles(2)]);
        assert!(r.buffers.is_empty() && r.dead.is_empty());
    }

    #[test]
    fn a_chunk_is_mapped_in_every_buffer_that_shows_it_from_that_buffers_first_tile_on() {
        let (mut r, mut next) = (Registry::new(), 0);
        let id = buffer(&mut r, 1, Class::AliasPool);
        let other = |n| BufferId::from_parts(n, 1);
        r.buffers.get_mut(&id).unwrap().others = vec![(other(20), 1), (other(21), 2)];
        hold_new(&mut r, id, 0, 0, &mut next);
        hold_new(&mut r, id, 3, 3, &mut next);
        let txn = plan(&mut r, T0);
        let count = (r.buffers[&id].chunk / TILE) as u32;
        let shown: Vec<_> = txn.maps.iter().map(|op| (op.buffer, op.tile_offset, op.tile_count, op.heap.unwrap().1)).collect();
        let main = other(1);
        assert_eq!(shown[0], (main, 0, count, 1));
        assert_eq!(shown[shown.len() - 3..], [(main, 3 * count, count, 2), (other(20), 3 * count - 1, count, 2), (other(21), 3 * count - 2, count, 2)]);
        // The first chunk begins before the others do.
        let first: Vec<_> = shown[1..shown.len() - 3].to_vec();
        assert_eq!(first, [(other(20), 1), (other(21), 2)].into_iter().filter(|&(_, n)| n < count).map(|(b, n)| (b, 0, count - n, 1 + n)).collect::<Vec<_>>());
        let done = commit(&mut r, txn, true, true, T0);
        assert_eq!((done.failed_maps, state(&r, id, 0)), (0, Some(Residency::Bound)));
    }

    #[test]
    fn failed_map_keeps_chunks_owed_and_pending_now_for_retry() {
        let (mut r, mut next) = (Registry::new(), 0);
        let id = buffer(&mut r, 9, Class::Positions);
        hold_new(&mut r, id, 0, 1, &mut next);
        let txn = plan(&mut r, T0);
        assert_eq!(txn.maps.len(), 2);
        let done = commit(&mut r, txn, true, false, T0);
        assert_eq!(done.failed_maps, 2);
        assert!(done.pending_now, "failed map must keep PENDING_NOW armed for next submission");
        assert!(r.pending_now(), "failed chunks must remain queued in registry pending state");
        assert!(send_due(done.pending_now, u64::MAX, T0));
        for c in 0..=1 {
            assert_eq!(state(&r, id, c), Some(Residency::Uncertain));
            assert!(r.to_map.contains(&(id, c)));
        }
        let retry = plan(&mut r, T0 + 1);
        assert_eq!(retry.maps.len(), 2);
        let done = commit(&mut r, retry, true, true, T0 + 1);
        assert_eq!(done.failed_maps, 0);
        assert!(!done.pending_now);
        assert!(!r.pending_now());
        assert!(r.to_map.is_empty());
    }
}

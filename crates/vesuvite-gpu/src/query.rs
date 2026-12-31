//! Query heaps, and the title's occlusion queries on the host GPU.
//!
//! A title heap keeps one answer per query ([`Answers`]). The title's
//! occlusion queries run as host queries in segments ([`OnList`]): at every
//! title Begin or End the host query open on the host list is ended, and if
//! title queries are still open a new one is begun, so at most one host
//! occlusion query is active at a time although the title nests them
//! (Vulkan forbids two active queries of one type). Each segment's count is
//! added to every title query open for it, and the title's `ResolveQueryData` stores the answers into its buffer: on Windows when the resolving list has run, on Linux on the card in the list's order (`crate::list` `resolve_queries`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::list::releases::{Keeps, Released};
use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUERY_HEAP, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x0d9658ae,
        0xed45,
        0x469e,
        [0xa6, 0x1d, 0x97, 0x0e, 0xc5, 0x83, 0xca, 0xb4],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// D3D12 query types.
pub(crate) const OCCLUSION: u32 = 0;
pub(crate) const BINARY_OCCLUSION: u32 = 1;
pub(crate) const TIMESTAMP: u32 = 2;
pub(crate) const PIPELINE_STATISTICS: u32 = 3;
/// D3D12's occlusion heap type.
const HEAP_OCCLUSION: u32 = 0;

/// The answer of an occlusion query the host could not count at all: a million samples, visible to every test (counted by reason).
pub(crate) const OLD: u64 = 1 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Desc {
    kind: u32,
    count: u32,
    nodes: u32,
}

/// A heap's answers on the card, one u64 per query ([`OLD`] until counted, as on Windows). Held by the heap and by every host list whose work names them, until it is reset.
pub(crate) struct Answers {
    buffer: vesuvite_gpu_abi::BufferId,
}

impl Drop for Answers {
    fn drop(&mut self) {
        if let Some(backend) = crate::backend::backend() {
            backend.destroy_buffer(self.buffer);
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: Desc,
    answers: Arc<Answers>,
}

impl object::Titles for Heap {
    fn released(&self) -> Released {
        // Mapped memory of the card's.
        Released { what: "query_heap", keeps: Keeps { ram: 0, card: 8 * u64::from(self.desc.count) }, ..Released::default() }
    }
}

/// Our query heap behind `this`, if it is one.
fn heap<'a>(this: This) -> Option<&'a Heap> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes an object of ours; its table says which.
    let ours = unsafe { &*this }.table() == FUNCTIONS.0.as_ptr();
    // SAFETY: a heap of ours.
    ours.then(|| unsafe { &*this.cast::<Heap>() })
}

/// The occlusion heap behind `this` and query `index` in it, if the layer
/// answers it (an occlusion heap, `index` in it).
fn occlusion<'a>(this: This, index: u32) -> Option<&'a Heap> {
    let heap = heap(this).filter(|h| h.desc.kind == HEAP_OCCLUSION)?;
    if index >= heap.desc.count {
        count(C_BEYOND, 1);
        return None;
    }
    Some(heap)
}

/// Device method.
pub(crate) extern "win64" fn create(
    _: This,
    desc: *const Desc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "query heap: created");
    let answers = {
        let Some(backend) = crate::backend::backend() else {
            return crate::object::E_OUTOFMEMORY;
        };
        let words = desc.count.max(1) as usize;
        let made = backend.create_buffer(
            vesuvite_gpu_abi::MemoryKind::CardMapped,
            vesuvite_gpu_abi::MemoryPool::Bind,
            words as u64 * 8,
            true,
            false,
        );
        let buffer = match made.map(|b| (b, backend.buffer_mapped_ptr(b))) {
            Ok((buffer, Some(at))) => {
                // SAFETY: the new buffer's mapping, `words` u64s long and 8-aligned; no GPU work names it yet.
                unsafe { std::slice::from_raw_parts_mut(at.cast::<u64>(), words) }.fill(OLD);
                buffer
            }
            Ok((buffer, None)) => {
                backend.destroy_buffer(buffer);
                tracing::error!(?desc, "query heap: its answers' buffer is not mapped");
                return crate::object::E_OUTOFMEMORY;
            }
            Err(e) => {
                tracing::error!(error = %e, ?desc, "query heap: no buffer for its answers, on the card or in RAM");
                return crate::object::E_OUTOFMEMORY;
            }
        };
        backend.set_buffer_debug_name(buffer, "title query heap answers");
        Answers { buffer }
    };
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        answers: Arc::new(answers),
    });
    object::hand_out(QUERY_HEAP, heap, iid, &HEAP_IIDS, out)
}

/// An occlusion heap of `count` queries, as the title makes one.
#[cfg(test)]
pub(crate) fn test_occlusion_heap(count: u32) -> This {
    let mut heap: This = std::ptr::null_mut();
    let desc = Desc { kind: HEAP_OCCLUSION, count, nodes: 0 };
    assert_eq!(create(std::ptr::null_mut(), &raw const desc, &HEAP_IIDS[0], &raw mut heap), 0);
    heap
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUERY_HEAP,
        iid,
        object::is(iid, &HEAP_IIDS).then_some(this),
        out,
    )
}
extern "win64" fn release(this: This) -> u32 {
    object::release_titles::<Heap>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<QUERY_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

/// A title `ResolveQueryData(heap, kind, first, n)` is recorded: counted.
pub(crate) fn resolving(kind: u32, n: u32) {
    count(C_RESOLVES + type_place(kind), 1);
    count(C_RESOLVED + type_place(kind), u64::from(n));
}

/// A title resolve was not recorded (no list, no buffer, past its end, or no host copy of it): counted.
pub(crate) fn resolve_refused() {
    count(C_RESOLVE_REFUSED, 1);
}

/// Host queries a chunk of a list's slots holds.
const CHUNK: u32 = 512;

/// A host list's occlusion queries (`crate::host::HostList::queries`).
#[derive(Default)]
pub(crate) struct OnList {
    state: std::sync::Mutex<Queries>,
    /// A title query is open on the list: its draws are told
    /// ([`drawn`]).
    open: std::sync::atomic::AtomicBool,
}

impl OnList {
    pub(crate) fn open(&self) -> bool {
        self.open.load(Ordering::Relaxed)
    }
    fn state(&self) -> std::sync::MutexGuard<'_, Queries> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[derive(Default)]
struct Queries {
    /// Host query heaps and the buffers their counts are resolved into, kept over resets.
    chunks: Vec<Chunk>,
    /// Slots taken since the reset, from the first chunk's first on.
    used: u32,
    /// The title queries open on the list.
    open: Vec<Open>,
    /// The host slot of the segment open now.
    segment: Option<u32>,
    /// Answers the list's steps name, each once.
    held: Vec<Arc<Answers>>,
    /// Slots below this are resolved into their chunks' buffers.
    copied: u32,
    /// Answers to sum on the card at the next resolve or the close, at most one per query.
    sums: Vec<Sum>,
}

/// An answer to write on the card: `base` (the answer so far when `None`) plus the counts of `slots`.
#[derive(Clone, Debug)]
struct Sum {
    answers: Arc<Answers>,
    index: u32,
    base: Option<u64>,
    slots: Vec<u32>,
}

impl std::fmt::Debug for Answers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "answers {:?}", self.buffer)
    }
}

/// Adds `next` to the sums pending: a base overwrites what came before for its query, else its slots go on that query's sum.
fn add_sum(sums: &mut Vec<Sum>, next: Sum) {
    match sums.iter_mut().find(|s| Arc::ptr_eq(&s.answers, &next.answers) && s.index == next.index) {
        Some(s) if next.base.is_some() => *s = next,
        Some(s) => s.slots.extend(next.slots),
        None => sums.push(next),
    }
}

/// Query `o`'s steps so far go on the pending sums: from zero if it was begun on this list, then its segments' counts.
fn flush_sum(sums: &mut Vec<Sum>, o: &mut Open) {
    let base = std::mem::take(&mut o.fresh).then_some(0);
    let slots = std::mem::take(&mut o.slots);
    if base.is_some() || !slots.is_empty() {
        add_sum(sums, Sum { answers: o.answers.clone(), index: o.index, base, slots });
    }
}

/// The card work of `sums` for one answers buffer: each run of consecutive slots in one chunk is one piece of that chunk's counts (`back`).
fn count_sums(
    sums: &[Sum],
    back: impl Fn(usize) -> vesuvite_gpu_abi::BufferId,
) -> (Vec<vesuvite_gpu_abi::CountSum>, Vec<vesuvite_gpu_abi::CountPiece>) {
    let mut out = Vec::with_capacity(sums.len());
    let mut pieces: Vec<vesuvite_gpu_abi::CountPiece> = Vec::new();
    for s in sums {
        let start = pieces.len() as u32;
        let mut last: Option<u32> = None;
        for &slot in &s.slots {
            let (chunk, at) = ((slot / CHUNK) as usize, slot % CHUNK);
            let joins = last.is_some_and(|prev| prev + 1 == slot) && at != 0 && pieces.len() as u32 > start;
            match pieces.last_mut() {
                Some(p) if joins => p.words += 1,
                _ => pieces.push(vesuvite_gpu_abi::CountPiece { src: back(chunk), offset: u64::from(at) * 8, words: 1 }),
            }
            last = Some(slot);
        }
        out.push(vesuvite_gpu_abi::CountSum {
            dst_offset: u64::from(s.index) * 8,
            base: s.base,
            pieces: start..pieces.len() as u32,
        });
    }
    (out, pieces)
}

struct Chunk {
    pool: vesuvite_gpu_abi::QueryPoolHandle,
    back: vesuvite_gpu_abi::BufferId,
}

impl Drop for Chunk {
    fn drop(&mut self) {
        if let Some(backend) = crate::backend::backend() {
            backend.destroy_buffer(self.back);
            backend.destroy_query_pool(self.pool);
        }
    }
}

/// A title query open on a host list.
pub(crate) struct Open {
    answers: Arc<Answers>,
    index: u32,
    /// The title's draws while it was open, and those that reached the
    /// host.
    draws: u64,
    recorded: u64,
    /// The host slots of its segments on this list whose steps are not
    /// recorded yet ([`Queries::flush`]).
    slots: Vec<u32>,
    /// Begun on this list, its step from zero not recorded yet.
    fresh: bool,
    segments: u32,
    /// It was begun in an earlier part of its title list ([`hand_over`]).
    cut: bool,
    /// A segment could not be had for it (no host slot).
    lost: bool,
}

impl Open {
    fn new(answers: Arc<Answers>, index: u32) -> Self {
        Self { answers, index, draws: 0, recorded: 0, slots: Vec::new(), fresh: true, segments: 0, cut: false, lost: false }
    }
}

impl Queries {
    fn hold(&mut self, answers: &Arc<Answers>) {
        if !self.held.iter().any(|a| Arc::ptr_eq(a, answers)) {
            self.held.push(answers.clone());
        }
    }

    fn flush(&mut self, _list: &crate::host::HostList, o: &mut Open) {
        flush_sum(&mut self.sums, o);
    }

    /// Query `index` of `answers` gets the old answer (it could not be counted), after what the list did for it before.
    fn put_old(&mut self, list: &crate::host::HostList, answers: &Arc<Answers>, index: u32) {
        let _ = list;
        add_sum(&mut self.sums, Sum { answers: answers.clone(), index, base: Some(OLD), slots: Vec::new() });
    }

    /// Resolves the ended segments' slots into their chunks' buffers and records the pending sums on the card, in the list's order.
    fn record_sums(&mut self, list: &crate::host::HostList) {
        let Some(backend) = crate::backend::backend() else { return };
        let cmd = list.recording().cmd();
        let end = self.segment.unwrap_or(self.used);
        let mut lo = self.copied;
        while lo < end {
            let chunk = lo / CHUNK;
            let hi = end.min((chunk + 1) * CHUNK);
            let c = &self.chunks[chunk as usize];
            backend.cmd_resolve_query_data(
                cmd,
                c.pool,
                vesuvite_gpu_abi::QueryKind::Occlusion,
                lo % CHUNK,
                hi - lo,
                c.back,
                u64::from(lo % CHUNK) * 8,
            );
            lo = hi;
        }
        self.copied = self.copied.max(end);
        let mut sums = std::mem::take(&mut self.sums);
        while let Some(first) = sums.first().map(|s| s.answers.clone()) {
            let (these, rest): (Vec<Sum>, Vec<Sum>) = sums.into_iter().partition(|s| Arc::ptr_eq(&s.answers, &first));
            sums = rest;
            let (out, pieces) = count_sums(&these, |chunk| self.chunks[chunk].back);
            if !backend.cmd_sum_counts(cmd, first.buffer, &out, &pieces) {
                count(C_SUM_FAILED, these.len() as u64);
            }
        }
    }

    /// Ends the open segment, if any: its count goes to every open query.
    fn end_segment(&mut self, list: &crate::host::HostList) {
        let Some(slot) = self.segment.take() else { return };
        let chunk = &self.chunks[(slot / CHUNK) as usize];
        if let Some(backend) = crate::backend::backend() {
            backend.cmd_end_query(list.recording().cmd(), chunk.pool, vesuvite_gpu_abi::QueryKind::Occlusion, slot % CHUNK);
        }
        for q in &mut self.open {
            q.segments += 1;
            q.slots.push(slot);
        }
    }

    /// Begins a segment for the open queries, if there are any.
    fn begin_segment(&mut self, list: &crate::host::HostList) {
        if self.open.is_empty() {
            return;
        }
        let slot = self.used;
        if (slot / CHUNK) as usize >= self.chunks.len() {
            match chunk() {
                Some(c) => self.chunks.push(c),
                None => {
                    for q in &mut self.open {
                        q.lost = true;
                    }
                    return;
                }
            }
        }
        self.used += 1;
        count(C_SEGMENTS, 1);
        #[cfg(feature = "diagnostics")]
        SLOTS_MOST.fetch_max(u64::from(self.used), Ordering::Relaxed);
        let chunk = &self.chunks[(slot / CHUNK) as usize];
        if let Some(backend) = crate::backend::backend() {
            backend.cmd_begin_query(list.recording().cmd(), chunk.pool, vesuvite_gpu_abi::QueryKind::Occlusion, slot % CHUNK);
        }
        self.segment = Some(slot);
    }
}

/// Why query `q`, no longer open, cannot be answered by its count: no host slot for some segment, or no draw of it reached the host.
fn uncounted(q: &Open) -> Option<usize> {
    if q.lost {
        Some(C_NO_SLOT)
    } else if q.draws > 0 && q.recorded == 0 {
        Some(C_NONE_DRAWN)
    } else {
        None
    }
}

/// Query `q`, no longer open on `list`, is answered: the old answer if the host could not count it (counted by reason).
fn finish(qs: &mut Queries, list: &crate::host::HostList, q: &Open) {
    if q.segments > 1 {
        count(C_SPLIT, 1);
    }
    if q.cut {
        count(C_CUT, 1);
    }
    if q.recorded < q.draws && q.recorded > 0 {
        count(C_SOME_DROPPED, 1);
    }
    if let Some(why) = uncounted(q) {
        count(why, 1);
        qs.put_old(list, &q.answers, q.index);
    }
}

/// A chunk of host slots: an occlusion heap and a mapped read-back buffer.
fn chunk() -> Option<Chunk> {
    let backend = crate::backend::backend()?;
    let pool = match backend.create_query_pool(vesuvite_gpu_abi::QueryKind::Occlusion, CHUNK) {
        Ok(pool) => pool,
        Err(e) => {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(error = %e, "occlusion queries: no host query pool, the title's queries answer a million samples"));
            return None;
        }
    };
    let back = match backend.create_buffer(
        vesuvite_gpu_abi::MemoryKind::Card,
        vesuvite_gpu_abi::MemoryPool::Bind,
        u64::from(CHUNK) * 8,
        true,
        false,
    ) {
        Ok(back) => back,
        Err(e) => {
            backend.destroy_query_pool(pool);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(error = %e, "occlusion queries: no card buffer for host query counts, the title's queries answer a million samples"));
            return None;
        }
    };
    count(C_CHUNKS, 1);
    backend.set_buffer_debug_name(back, "host occlusion query counts");
    Some(Chunk { pool, back })
}

/// The title's `BeginQuery(heap, kind, index)` on host list `list`.
pub(crate) fn begin(list: &crate::host::HostList, heap: This, kind: u32, index: u32) {
    count(C_BEGINS + type_place(kind), 1);
    if kind != OCCLUSION {
        return;
    }
    let Some(heap) = occlusion(heap, index) else { return };
    let mut q = list.queries().state();
    q.hold(&heap.answers);
    q.end_segment(list);
    // Begun again while open: what it counted so far is not its answer.
    if let Some(at) = q.open.iter().position(|o| Arc::ptr_eq(&o.answers, &heap.answers) && o.index == index) {
        q.open.remove(at);
        count(C_TWICE, 1);
    }
    if !q.open.is_empty() {
        count(C_NESTED, 1);
        DEEPEST.fetch_max(q.open.len() as u64 + 1, Ordering::Relaxed);
    }
    q.open.push(Open::new(heap.answers.clone(), index));
    q.begin_segment(list);
    list.queries().open.store(true, Ordering::Relaxed);
}

/// The title's `EndQuery(heap, kind, index)` on host list `list`.
pub(crate) fn end(list: &crate::host::HostList, heap: This, kind: u32, index: u32) {
    count(C_ENDS + type_place(kind), 1);
    if kind != OCCLUSION {
        return;
    }
    let Some(heap) = occlusion(heap, index) else { return };
    let mut q = list.queries().state();
    q.hold(&heap.answers);
    match q.open.iter().position(|o| Arc::ptr_eq(&o.answers, &heap.answers) && o.index == index) {
        None => {
            // Begun on another list, or not at all: not counted here.
            count(C_UNBEGUN, 1);
            q.put_old(list, &heap.answers, index);
        }
        Some(at) => {
            q.end_segment(list);
            let mut o = q.open.remove(at);
            q.flush(list, &mut o);
            finish(&mut q, list, &o);
            q.begin_segment(list);
        }
    }
    list.queries().open.store(!q.open.is_empty(), Ordering::Relaxed);
}

/// A title draw on `list` (`ran`: recorded on the host), with title
/// queries open there: they note it. `what` describes the host pipeline
/// and targets it drew with (diagnostics).
pub(crate) fn drawn(list: &crate::host::HostList, ran: bool, what: impl FnOnce() -> String) {
    if !list.queries().open() {
        return;
    }
    let mut q = list.queries().state();
    if q.open.is_empty() {
        return;
    }
    for o in &mut q.open {
        o.draws += 1;
        o.recorded += u64::from(ran);
    }
    drop(q);
    count(C_DRAWS, 1);
    if !ran {
        count(C_DRAWS_DROPPED, 1);
    }
    #[cfg(feature = "diagnostics")]
    {
        *INSIDE.lock().unwrap_or_else(|e| e.into_inner()).entry(what()).or_default() += 1;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = what;
}

/// Records `work`, a draw of the layer's own, into `list` outside the
/// title's queries: the open segment ends before it and another begins
/// after, so no query counts its samples.
pub(crate) fn outside(list: &crate::host::HostList, work: impl FnOnce()) {
    if !list.queries().open() {
        return work();
    }
    list.queries().state().end_segment(list);
    work();
    list.queries().state().begin_segment(list);
}

/// `list` is closed where its title list waits for a memory value
/// (`crate::list` `cut`): the open segment ends there, and the open
/// queries go on in the next part ([`take_over`]).
pub(crate) fn hand_over(list: &crate::host::HostList) -> Vec<Open> {
    let mut q = list.queries().state();
    q.end_segment(list);
    list.queries().open.store(false, Ordering::Relaxed);
    let mut open = std::mem::take(&mut q.open);
    for o in &mut open {
        q.flush(list, o);
        o.cut = true;
    }
    open
}

/// The queries `open` of the part before `list` go on in it.
pub(crate) fn take_over(list: &crate::host::HostList, open: Vec<Open>) {
    if open.is_empty() {
        return;
    }
    let mut q = list.queries().state();
    for o in &open {
        q.hold(&o.answers);
    }
    q.open = open;
    q.begin_segment(list);
    list.queries().open.store(true, Ordering::Relaxed);
}

/// Before `list` closes: its open segment ends, queries the title list ends with open get the old answer (no part follows, [`hand_over`]), and the pending sums are recorded on the card.
pub(crate) fn close(list: &crate::host::HostList) {
    let mut q = list.queries().state();
    if q.used == q.copied && q.open.is_empty() && q.sums.is_empty() {
        return;
    }
    q.end_segment(list);
    list.queries().open.store(false, Ordering::Relaxed);
    for mut o in std::mem::take(&mut q.open) {
        count(C_OPEN_AT_CLOSE, 1);
        q.flush(list, &mut o);
        q.put_old(list, &o.answers, o.index);
    }
    q.record_sums(list);
}

/// The title's `ResolveQueryData(heap, OCCLUSION, first, n)` into title memory at `dst`: ended queries' answers summed on the card, then copied into the destination's host copy. False: not an occlusion heap of the layer's.
pub(crate) fn resolve_on_card(list: &crate::host::HostList, this: This, first: u32, n: u32, dst: u64) -> bool {
    let Some(heap) = heap(this).filter(|h| h.desc.kind == HEAP_OCCLUSION) else {
        return false;
    };
    let end = first.saturating_add(n);
    let inside = end.min(heap.desc.count);
    count(C_RESOLVED_BEYOND, u64::from(end - inside.max(first)));
    if inside <= first {
        return true;
    }
    let Some(backend) = crate::backend::backend() else {
        resolve_refused();
        return true;
    };
    {
        let mut q = list.queries().state();
        q.hold(&heap.answers);
        q.record_sums(list);
    }
    let len = u64::from(inside - first) * 8;
    let Some(to) = crate::shadow::find(dst, len).filter(|to| to.left(dst) >= len) else {
        count(C_RESOLVE_NO_COPY, 1);
        return true;
    };
    to.refresh(list, dst, len, crate::askwhy::Ask::sized(crate::askwhy::Who::CopyDest, len));
    to.gpu_writes(list, dst, len);
    crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
    backend.cmd_copy_buffer_region(list.recording().cmd(), to.buffer, to.offset(dst), heap.answers.buffer, u64::from(first) * 8, len);
    crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
    true
}

/// `list` is reset: its slots are free, the answers it held let go.
pub(crate) fn reset(list: &crate::host::HostList) {
    let mut q = list.queries().state();
    q.used = 0;
    q.segment = None;
    q.open.clear();
    q.held.clear();
    q.copied = 0;
    q.sums.clear();
    list.queries().open.store(false, Ordering::Relaxed);
}

// The counters: always on; the release line and the diagnostics report each read what came since they last looked.
const C_BEGINS: usize = 0;
const C_ENDS: usize = 5;
const C_RESOLVES: usize = 10;
const C_RESOLVED: usize = 15;
const C_BEYOND: usize = 20;
const C_RESOLVED_BEYOND: usize = 21;
const C_NESTED: usize = 22;
const C_SEGMENTS: usize = 23;
const C_SPLIT: usize = 24;
const C_CUT: usize = 25;
const C_OPEN_AT_CLOSE: usize = 26;
const C_UNBEGUN: usize = 27;
const C_NONE_DRAWN: usize = 28;
const C_NO_SLOT: usize = 29;
const C_RESOLVE_REFUSED: usize = 30;
const C_TWICE: usize = 31;
const C_SOME_DROPPED: usize = 32;
#[cfg(feature = "diagnostics")]
const C_BANDS: usize = 33;
#[cfg(feature = "diagnostics")]
const C_LATE: usize = 37;
const C_DRAWS: usize = 38;
const C_DRAWS_DROPPED: usize = 39;
const C_CHUNKS: usize = 40;
const C_RESOLVE_NO_COPY: usize = 41;
const C_SUM_FAILED: usize = 42;
const COUNTERS: usize = 43;

static C: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

/// The deepest nesting since the release line last looked.
static DEEPEST: AtomicU64 = AtomicU64::new(0);

/// The most slots one host list took (since the last report).
#[cfg(feature = "diagnostics")]
static SLOTS_MOST: AtomicU64 = AtomicU64::new(0);

/// The host pipelines and targets of draws inside queries, by description
/// (since the last report).
#[cfg(feature = "diagnostics")]
static INSIDE: std::sync::Mutex<std::collections::BTreeMap<String, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

fn count(at: usize, n: u64) {
    C[at].fetch_add(n, Ordering::Relaxed);
}

/// The counts since `seen` was last brought up to them.
fn since(seen: &[AtomicU64; COUNTERS]) -> [u64; COUNTERS] {
    std::array::from_fn(|i| {
        let now = C[i].load(Ordering::Relaxed);
        now.wrapping_sub(seen[i].swap(now, Ordering::Relaxed))
    })
}

/// The title's occlusion queries since the release line last looked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Release {
    pub(crate) begins: u64,
    pub(crate) ends: u64,
    pub(crate) resolves: u64,
    pub(crate) segments: u64,
    pub(crate) cut: u64,
    pub(crate) deepest: u64,
    /// Old answers (a million samples) by reason: open at the title list's close, ended without a begin on the list, no draw of it reached the host, no host slot.
    pub(crate) old: [u64; 4],
    pub(crate) twice: u64,
    pub(crate) some_dropped: u64,
    pub(crate) draws: u64,
    pub(crate) draws_dropped: u64,
    pub(crate) beyond: u64,
    pub(crate) refused: u64,
    pub(crate) no_copy: u64,
    pub(crate) sums_failed: u64,
}

impl Release {
    /// Whether any answer was not the measured count, or not written.
    pub(crate) fn dishonest(&self) -> bool {
        self.old.iter().any(|&n| n != 0) || self.refused != 0 || self.no_copy != 0 || self.sums_failed != 0 || self.some_dropped != 0
    }
}

/// [`Release`] since the last take.
pub(crate) fn take_release() -> Release {
    static SEEN: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
    let c = since(&SEEN);
    let all = |from: usize| c[from..from + 5].iter().sum();
    Release {
        begins: c[C_BEGINS + OCCLUSION as usize],
        ends: c[C_ENDS + OCCLUSION as usize],
        resolves: all(C_RESOLVES),
        segments: c[C_SEGMENTS],
        cut: c[C_CUT],
        deepest: DEEPEST.swap(0, Ordering::Relaxed),
        old: [c[C_OPEN_AT_CLOSE], c[C_UNBEGUN], c[C_NONE_DRAWN], c[C_NO_SLOT]],
        twice: c[C_TWICE],
        some_dropped: c[C_SOME_DROPPED],
        draws: c[C_DRAWS],
        draws_dropped: c[C_DRAWS_DROPPED],
        beyond: c[C_BEYOND] + c[C_RESOLVED_BEYOND],
        refused: c[C_RESOLVE_REFUSED],
        no_copy: c[C_RESOLVE_NO_COPY],
        sums_failed: c[C_SUM_FAILED],
    }
}

/// A query type's place among the counters of each kind: the four types,
/// then the rest.
fn type_place(kind: u32) -> usize {
    match kind {
        OCCLUSION | BINARY_OCCLUSION | TIMESTAMP | PIPELINE_STATISTICS => kind as usize,
        _ => 4,
    }
}

/// The report's line (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    static SEEN: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
    let c = since(&SEEN);
    let per = |i: usize| c[i] as f64 / frames;
    let types = |from: usize| {
        format!(
            "occlusion {:.1}, binary {:.1}, timestamp {:.1}, statistics {:.1}, other {:.1}",
            per(from),
            per(from + 1),
            per(from + 2),
            per(from + 3),
            per(from + 4)
        )
    };
    let mut inside: Vec<(String, u64)> =
        std::mem::take(&mut *INSIDE.lock().unwrap_or_else(|e| e.into_inner())).into_iter().collect();
    inside.sort_by(|a, b| b.1.cmp(&a.1));
    let shown: Vec<String> =
        inside.iter().take(6).map(|(what, n)| format!("{:.1} [{what}]", *n as f64 / frames)).collect();
    tracing::debug!(
        "  occlusion queries on the host, per frame: begins {}; ends {}; resolves {} of queries {}; outside the \
         heap's count: begun or ended {:.1}, resolved {:.1}; nesting: begins with another open {:.1}, deepest {}; \
         segments {:.1}; queries in more than one segment {:.1}, spanning a cut {:.1}; not counted (old answer): \
         open at a host list's close {:.1}, ended without a begin on the list {:.1}, no title draw reached the host \
         {:.1}, no host slot {:.1}, begun again while open {:.1}; queries with some draws dropped {:.1}; resolves \
         not recorded {:.1}, with no host copy of the destination {:.1}; sums not recorded {:.1}; answers stored by \
         value: 0 {:.1}, 1-16 {:.1}, 17-1023 {:.1}, 1024 or more {:.1}, with the ending list not landed {:.1}; host \
         slots at most {} a list, chunks made {:.1}; draws inside {:.1} (dropped {:.1}), by host pipeline: {}",
        types(C_BEGINS),
        types(C_ENDS),
        types(C_RESOLVES),
        types(C_RESOLVED),
        per(C_BEYOND),
        per(C_RESOLVED_BEYOND),
        per(C_NESTED),
        DEEPEST.load(Ordering::Relaxed),
        per(C_SEGMENTS),
        per(C_SPLIT),
        per(C_CUT),
        per(C_OPEN_AT_CLOSE),
        per(C_UNBEGUN),
        per(C_NONE_DRAWN),
        per(C_NO_SLOT),
        per(C_TWICE),
        per(C_SOME_DROPPED),
        per(C_RESOLVE_REFUSED),
        per(C_RESOLVE_NO_COPY),
        per(C_SUM_FAILED),
        per(C_BANDS),
        per(C_BANDS + 1),
        per(C_BANDS + 2),
        per(C_BANDS + 3),
        per(C_LATE),
        SLOTS_MOST.swap(0, Ordering::Relaxed),
        per(C_CHUNKS),
        per(C_DRAWS),
        per(C_DRAWS_DROPPED),
        if shown.is_empty() { "none".to_owned() } else { shown.join(", ") },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn answers() -> Arc<Answers> {
        Arc::new(Answers { buffer: vesuvite_gpu_abi::BufferId::from_parts(900, 1) })
    }

    fn back(chunk: usize) -> vesuvite_gpu_abi::BufferId {
        vesuvite_gpu_abi::BufferId::from_parts(chunk as u32, 7)
    }

    /// What the card leaves in `out` after each list's sums run in turn, as `cmd_sum_counts` defines them, from the slots' `counts`.
    fn run(lists: &[Vec<Sum>], counts: &[u64], out: &mut [u64]) {
        for sums in lists {
            let (cs, pieces) = count_sums(sums, back);
            for s in &cs {
                let at = (s.dst_offset / 8) as usize;
                let mut v = s.base.unwrap_or(out[at]);
                for p in &pieces[s.pieces.start as usize..s.pieces.end as usize] {
                    let chunk = (0..8).find(|&c| back(c) == p.src).expect("a chunk's buffer");
                    let first = chunk * CHUNK as usize + (p.offset / 8) as usize;
                    v += counts[first..first + p.words as usize].iter().sum::<u64>();
                }
                out[at] = v;
            }
        }
    }

    #[test]
    fn an_open_query_handed_to_the_next_part_counts_both_parts_from_zero() {
        let a = answers();
        let counts: Vec<u64> = (0..2 * CHUNK as u64).map(|i| i % 7 + 1).collect();
        let mut o = Open::new(a.clone(), 3);
        o.slots = vec![0, 1, 2];
        let mut first_part = Vec::new();
        flush_sum(&mut first_part, &mut o);
        assert_eq!(first_part[0].base, Some(0), "begun in the first part: from zero");
        o.cut = true;
        o.slots = vec![CHUNK - 1, CHUNK, CHUNK + 1];
        let mut second_part = Vec::new();
        flush_sum(&mut second_part, &mut o);
        assert_eq!(second_part[0].base, None, "the next part adds onto the first part's count");
        let mut out = [123u64; 4];
        run(&[first_part, second_part], &counts, &mut out);
        let want: u64 = [0, 1, 2, CHUNK - 1, CHUNK, CHUNK + 1].iter().map(|&s| counts[s as usize]).sum();
        assert_eq!(out[3], want);
        assert_eq!(out[0], 123, "other answers untouched");
    }

    #[test]
    fn a_query_ended_twice_before_a_resolve_keeps_the_later_answer() {
        let a = answers();
        let counts = vec![5u64; 16];
        let mut sums = Vec::new();
        add_sum(&mut sums, Sum { answers: a.clone(), index: 0, base: Some(0), slots: vec![0, 1] });
        add_sum(&mut sums, Sum { answers: a.clone(), index: 1, base: Some(0), slots: vec![2] });
        add_sum(&mut sums, Sum { answers: a.clone(), index: 0, base: None, slots: vec![3] });
        assert_eq!(sums.len(), 2, "one sum per query, so the card never sums a word twice in one call");
        let mut out = [0u64; 2];
        run(&[sums.clone()], &counts, &mut out);
        assert_eq!(out, [15, 5]);
        add_sum(&mut sums, Sum { answers: a.clone(), index: 0, base: Some(0), slots: vec![4] });
        add_sum(&mut sums, Sum { answers: a.clone(), index: 1, base: Some(OLD), slots: Vec::new() });
        let mut out = [0u64; 2];
        run(&[sums], &counts, &mut out);
        assert_eq!(out, [5, OLD], "begun again: the earlier count is not its answer; uncounted: the old answer");
    }

    #[test]
    fn pieces_join_runs_of_slots_and_split_at_chunk_ends() {
        let a = answers();
        let sums = [Sum { answers: a, index: 2, base: None, slots: vec![1, 2, 3, 7, CHUNK - 1, CHUNK, CHUNK + 1] }];
        let (cs, pieces) = count_sums(&sums, back);
        let shape: Vec<(u32, u64, u32)> = pieces.iter().map(|p| (p.src.index(), p.offset, p.words)).collect();
        assert_eq!(shape, vec![(0, 8, 3), (0, 56, 1), (0, u64::from(CHUNK - 1) * 8, 1), (1, 0, 2)]);
        assert_eq!(cs[0].pieces, 0..4);
        assert_eq!(cs[0].dst_offset, 16);
    }

    #[test]
    fn only_uncountable_queries_get_the_old_answer() {
        let mut o = Open::new(answers(), 0);
        assert_eq!(uncounted(&o), None, "no draws: a measured 0");
        o.draws = 4;
        o.recorded = 1;
        assert_eq!(uncounted(&o), None, "some draws recorded: their count");
        o.recorded = 0;
        assert_eq!(uncounted(&o), Some(C_NONE_DRAWN));
        o.lost = true;
        assert_eq!(uncounted(&o), Some(C_NO_SLOT));
    }
}

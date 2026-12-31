//! Decision 6: immutable copies; bytes the CPU may not write in place go up as [`ShadowCopyOp`]s on the graphics side list.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use vesuvite_gpu_abi::{BufferId, CopyBufferRegion};

use super::{Landed, PAGE, Shadow};
use crate::host::{CopySpans, FastMap};
use crate::titleread::Readout;

/// Staging upload memory was unavailable for a hazardous CPU write; caller must settle and retry instead of writing in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StagingOom;

/// What keeps an op's source bytes alive until its copy ran.
pub(crate) enum OpSource {
    Slab(Arc<crate::titleslab::ImportedSlab>),
    Piece { buffer: crate::staging::HostBuffer, arena: Option<usize> },
    /// The card upload ring's reservation, committed with the side list (`Host::commit_side_send`).
    Ring,
}

/// One GPU copy into a copy's buffer, recorded on the graphics side list.
pub(crate) struct ShadowCopyOp {
    pub(crate) dst: BufferId,
    pub(crate) dst_offset: u64,
    pub(crate) src: BufferId,
    pub(crate) src_offset: u64,
    pub(crate) size: u64,
    pub(crate) source: OpSource,
}

/// The ops of one side list: landed once its submission finished, unless abandoned.
pub(crate) struct OpBatchState {
    submission: AtomicU64,
    abandoned: AtomicBool,
}

impl OpBatchState {
    fn new() -> Self {
        Self {
            submission: AtomicU64::new(u64::MAX),
            abandoned: AtomicBool::new(false),
        }
    }

    fn abandoned(&self) -> bool {
        self.abandoned.load(Ordering::Acquire)
    }

    fn landed(&self, finished: u64) -> bool {
        !self.abandoned() && finished >= self.submission.load(Ordering::Acquire)
    }
}

/// An op's bytes: offsets `[lo, hi)` of the copy from source bytes mapped at `at`; `slab` if the GPU reads them from title memory when it runs; `sum` the zero-copy check's checksum taken when queued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Source {
    lo: usize,
    hi: usize,
    at: usize,
    slab: bool,
    sum: Option<u64>,
}

/// A piece of what a snapshot of the copy reads: offsets `[off, off + n)` from `at`; of a slab op, its batch.
struct Read {
    at: usize,
    off: usize,
    n: usize,
    slab: Option<Arc<OpBatchState>>,
}

/// A copy's bytes put in by one batch's ops: their spans and sources.
struct StagedRun {
    state: Arc<OpBatchState>,
    spans: CopySpans,
    sources: Vec<Source>,
}

impl StagedRun {
    /// Its ops may still be on their way: neither landed nor abandoned.
    fn unlanded(&self, finished: u64) -> bool {
        !self.state.abandoned() && !self.state.landed(finished)
    }
}

/// A copy's ops not known landed, in queue order.
#[derive(Default)]
pub(crate) struct Staged(Vec<StagedRun>);

struct Queue {
    ops: Vec<ShadowCopyOp>,
    state: Option<Arc<OpBatchState>>,
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue {
    ops: Vec::new(),
    state: None,
});

static STAGING: Mutex<crate::staging::Staging> = Mutex::new(crate::staging::Staging::new(
    "staged bytes of title buffers' copies",
    staging_made,
));

/// Since the start: staged ops/bytes, slab ops/bytes, unstaged writes/bytes, merge settles, abandoned ops/bytes, memory made/bytes, slab reads restaged/bytes/unstaged.
pub(crate) static STAGE_STATS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

const STAGED_OPS: usize = 0;
const STAGED_BYTES: usize = 1;
const SLAB_OPS: usize = 2;
const SLAB_BYTES: usize = 3;
const UNSTAGED: usize = 4;
const UNSTAGED_BYTES: usize = 5;
const MERGE_SETTLES: usize = 6;
const ABANDONED_OPS: usize = 7;
const ABANDONED_BYTES: usize = 8;
const MADE: usize = 9;
const MADE_BYTES: usize = 10;
const RESTAGED: usize = 11;
const RESTAGED_BYTES: usize = 12;
const RESTAGE_FAILED: usize = 13;

fn staging_made(_arena: bool, bytes: u64) {
    STAGE_STATS[MADE].fetch_add(1, Ordering::Relaxed);
    STAGE_STATS[MADE_BYTES].fetch_add(bytes, Ordering::Relaxed);
}

fn said(n: u64) -> bool {
    n <= 16 || n.is_multiple_of(4096)
}

#[cfg(test)]
thread_local! {
    static FORCE_CUT_OOM: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn with_forced_oom_after<R>(allow: usize, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<usize>);
    impl Drop for Reset {
        fn drop(&mut self) {
            FORCE_CUT_OOM.with(|c| c.set(self.0));
        }
    }
    let prev = FORCE_CUT_OOM.with(|c| c.replace(Some(allow)));
    let _reset = Reset(prev);
    f()
}

/// Upload memory for `len` bytes, made with no lock held where none is free.
fn cut(len: u64) -> Option<crate::staging::Piece> {
    #[cfg(test)]
    if FORCE_CUT_OOM.with(|c| match c.get() {
        Some(0) => true,
        Some(n) => {
            c.set(Some(n - 1));
            false
        }
        None => false,
    }) {
        return None;
    }
    let mut made = None;
    loop {
        let mut staging = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        match staging.cut_from(len, &mut made) {
            Ok(piece) => {
                drop(staging);
                drop(made);
                return Some(piece);
            }
            Err(want) => {
                drop(staging);
                drop(made.take());
                made = Some(want.make()?);
            }
        }
    }
}

/// What staging title bytes came to ([`Shadow::stage`]).
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage {
    Queued,
    /// No upload memory could be made.
    NoMemory,
    /// The title read was refused (`crate::titleread`): nothing queued, the piece given back.
    Refused(Readout),
}

/// Reads `len` title bytes at `title` into `piece`, whose bytes are never published unless this is `Read`.
fn read_into_piece(piece: &crate::staging::Piece, title: usize, len: usize) -> Readout {
    // SAFETY: the piece's upload mapping, `len` bytes at least, not title memory.
    let into = unsafe { std::slice::from_raw_parts_mut(piece.data, len) };
    crate::titleread::read_resident(title, into, crate::titleread::Site::Refresh)
}

thread_local! {
    static REFRESH_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
thread_local! {
    static TEST_READ: std::cell::Cell<Option<fn(usize, &mut [u8]) -> Readout>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with this thread's refresh reads of title memory done by `read` instead.
#[cfg(test)]
pub(crate) fn with_test_read<R>(read: fn(usize, &mut [u8]) -> Readout, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<fn(usize, &mut [u8]) -> Readout>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_READ.with(|c| c.set(self.0));
        }
    }
    let _reset = Reset(TEST_READ.with(|c| c.replace(Some(read))));
    f()
}

/// Reads title bytes at `title` into `into`, a mapping the GPU reads, through this thread's scratch: `into` takes them only on `Read`, so a refused read never leaves a prefix there.
pub(super) fn read_published(title: usize, into: &mut [u8]) -> Readout {
    #[cfg(test)]
    if let Some(read) = TEST_READ.with(std::cell::Cell::get) {
        return read_published_with(into, |scratch| read(title, scratch));
    }
    read_published_with(into, |scratch| crate::titleread::read_resident(title, scratch, crate::titleread::Site::Refresh))
}

fn read_published_with(into: &mut [u8], read: impl FnOnce(&mut [u8]) -> Readout) -> Readout {
    REFRESH_SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        if scratch.len() < into.len() {
            scratch.resize(into.len(), 0);
        }
        let staged = &mut scratch[..into.len()];
        let out = read(staged);
        if out == Readout::Read {
            into.copy_from_slice(staged);
        }
        out
    })
}

/// A piece cut and never queued goes back to its arena; its buffer is dropped once the staging lock is let go.
fn unused(piece: crate::staging::Piece) {
    let buffer = STAGING.lock().unwrap_or_else(|e| e.into_inner()).unused(piece);
    drop(buffer);
}

/// Queues `op`: the state of the batch the next side list takes.
fn enqueue(op: ShadowCopyOp) -> Arc<OpBatchState> {
    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    q.ops.push(op);
    q.state
        .get_or_insert_with(|| Arc::new(OpBatchState::new()))
        .clone()
}

/// The zero-copy checks of `runs` (in queue order) whose ops landed by `finished` and whose bytes no later op puts over; checks overlapped so are voided (counted).
fn landed_checks(runs: &[StagedRun], finished: u64) -> Vec<Source> {
    let mut checks = Vec::new();
    for (i, run) in runs.iter().enumerate().filter(|(_, run)| run.state.landed(finished)) {
        for (j, s) in run.sources.iter().enumerate().filter(|(_, s)| s.sum.is_some()) {
            let overlapped = run.sources[j + 1..]
                .iter()
                .chain(runs[i + 1..].iter().flat_map(|r| r.sources.iter()))
                .any(|t| t.lo < s.hi && t.hi > s.lo);
            if overlapped {
                crate::finals::zero_copy::voided();
                continue;
            }
            checks.push(*s);
        }
    }
    checks
}

impl Shadow {
    /// Whether the GPU ever wrote the copy's buffer (shader writes declared, or a [`ShadowCopyOp`] queued); sticky.
    pub(crate) fn ever_gpu_written(&self) -> bool {
        self.ever_gpu_written.load(Ordering::Acquire)
    }

    pub(super) fn note_gpu_written(&self) {
        if !self.ever_gpu_written.load(Ordering::Relaxed) {
            self.ever_gpu_written.store(true, Ordering::Release);
        }
    }

    /// Whether a list that writes the copy's buffer went with a submission, told in the order they run ([`Self::note_sent_written`]); sticky.
    pub(crate) fn sent_written(&self) -> bool {
        self.sent_written.load(Ordering::Acquire)
    }

    /// A list that writes it is next in the submission being prepared.
    pub(crate) fn note_sent_written(&self) {
        self.sent_written.store(true, Ordering::Release);
    }

    fn staged(&self) -> std::sync::MutexGuard<'_, Staged> {
        self.staged.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Lets go of landed runs; the pages an abandoned run covered are noted never copied, so the next refresh takes them.
    pub(super) fn staged_settle(&self) {
        if !self.ever_gpu_written() {
            return;
        }
        let finished = crate::host::finished();
        let mut forgotten = Vec::new();
        let checks = {
            let mut staged = self.staged();
            let checks = if crate::finals::zero_copy::on() { landed_checks(&staged.0, finished) } else { Vec::new() };
            staged.0.retain(|run| {
                if run.state.abandoned() {
                    forgotten.extend(run.sources.iter().map(|s| (s.lo, s.hi)));
                    return false;
                }
                !run.state.landed(finished)
            });
            checks
        };
        let start = self.start as usize;
        for (lo, hi) in forgotten {
            self.forget_pages(lo, hi);
            self.held.forget(start + lo, start + hi);
        }
        for s in checks {
            if let Some(sum) = s.sum {
                crate::finals::zero_copy::landed(sum, start + s.lo, self.data as usize + s.lo, s.hi - s.lo);
            }
        }
    }

    /// Shader writes or a flight's card copy declared at title `[address, address + len)`: zero-copy checks under them say nothing any more.
    pub(super) fn void_zero_copy_checks(&self, address: usize, len: usize) {
        if !crate::finals::zero_copy::on() || !self.ever_gpu_written() {
            return;
        }
        let (lo, hi) = self.inside(address, len);
        if lo >= hi {
            return;
        }
        for run in self.staged().0.iter_mut() {
            for s in run.sources.iter_mut().filter(|s| s.sum.is_some() && s.lo < hi && s.hi > lo) {
                s.sum = None;
                crate::finals::zero_copy::voided();
            }
        }
    }

    /// Offsets `[lo, hi)` of the copy are not what refreshes noted: their pages are taken again.
    pub(super) fn forget_pages(&self, lo: usize, hi: usize) {
        if lo >= hi {
            return;
        }
        let start = self.start as usize;
        let base = start / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        for page in (start + lo) / PAGE..=(start + hi - 1) / PAGE {
            if let Some(at) = copied.get_mut(page - base) {
                *at = 0;
            }
        }
    }

    /// Whether an op into offsets `[lo, hi)` has not landed yet.
    pub(super) fn staged_meets(&self, lo: usize, hi: usize) -> bool {
        if !self.ever_gpu_written() || lo >= hi {
            return false;
        }
        let finished = crate::host::finished();
        self.staged()
            .0
            .iter()
            .any(|run| run.unlanded(finished) && run.spans.meets(lo as u64, hi as u64))
    }

    /// Whether in-place CPU writes to `[lo, hi)` race the GPU: an unfinished submission reads the copy (FL=1), or an op is unlanded.
    pub(super) fn cpu_write_hazard(&self, lo: usize, hi: usize) -> bool {
        self.read_in.load(Ordering::Acquire) > crate::host::finished() || self.staged_meets(lo, hi)
    }

    fn note_staged(&self, state: Arc<OpBatchState>, source: Source) {
        self.note_gpu_written();
        let mut staged = self.staged();
        let run = match staged.0.last_mut() {
            Some(run) if Arc::ptr_eq(&run.state, &state) => run,
            _ => {
                staged.0.push(StagedRun {
                    state,
                    spans: CopySpans::default(),
                    sources: Vec::new(),
                });
                staged.0.last_mut().expect("just pushed")
            }
        };
        run.spans.add(source.lo as u64, source.hi as u64);
        run.sources.push(source);
    }

    pub(crate) fn is_pooled(&self) -> bool {
        self.pool_heap.is_some()
    }

    /// Stages title bytes at `title` into offsets `[lo, hi)` through upload memory of exactly those bytes; a refused read queues nothing and gives the piece back.
    pub(super) fn stage(&self, lo: usize, hi: usize, title: *const u8) -> Stage {
        let len = hi - lo;
        let Some(piece) = cut(len as u64) else {
            return Stage::NoMemory;
        };
        let read = read_into_piece(&piece, title as usize, len);
        if read != Readout::Read {
            unused(piece);
            return Stage::Refused(read);
        }
        let crate::staging::Piece {
            buffer,
            offset,
            data,
            arena,
        } = piece;
        let op = ShadowCopyOp {
            dst: self.buffer,
            dst_offset: lo as u64,
            src: buffer.id(),
            src_offset: offset,
            size: len as u64,
            source: OpSource::Piece { buffer, arena },
        };
        let state = enqueue(op);
        self.note_staged(state, Source { lo, hi, at: data as usize, slab: false, sum: None });
        STAGE_STATS[STAGED_OPS].fetch_add(1, Ordering::Relaxed);
        STAGE_STATS[STAGED_BYTES].fetch_add(len as u64, Ordering::Relaxed);
        Stage::Queued
    }

    /// Writes title bytes at `title` into offsets `[lo, hi)`: in place where safe, else staged ([`Shadow::stage`]); refuses direct writes on staging OOM. A refused read (`crate::titleread`) queues and writes nothing, and the caller notes nothing copied.
    pub(super) fn cpu_write(&self, lo: usize, hi: usize, title: *const u8) -> Result<Landed, StagingOom> {
        self.cpu_write_with(lo, hi, title, |lo, hi, title| self.stage(lo, hi, title))
    }

    fn cpu_write_with(
        &self,
        lo: usize,
        hi: usize,
        title: *const u8,
        stage: impl FnOnce(usize, usize, *const u8) -> Stage,
    ) -> Result<Landed, StagingOom> {
        if lo >= hi {
            return Ok(Landed::Copied(0));
        }
        let ordered = self.staged_meets(lo, hi);
        let in_flight = self.read_in.load(Ordering::Acquire) > crate::host::finished();
        if ordered || in_flight {
            match stage(lo, hi, title) {
                Stage::Queued => return Ok(Landed::Copied(hi - lo)),
                Stage::Refused(read) => return Ok(Landed::of(read, hi - lo)),
                Stage::NoMemory => {}
            }
            let n = STAGE_STATS[UNSTAGED].fetch_add(1, Ordering::Relaxed) + 1;
            STAGE_STATS[UNSTAGED_BYTES].fetch_add((hi - lo) as u64, Ordering::Relaxed);
            if said(n) {
                tracing::warn!(
                    copy = self.id,
                    at = format_args!("{:#x}", self.start as usize + lo),
                    len = hi - lo,
                    ordered,
                    in_flight,
                    unstaged = n,
                    "shadow: no upload memory to stage a hazardous write; refusing direct write (counted)"
                );
            }
            return Err(StagingOom);
        }
        debug_assert!(!self.data.is_null(), "a copy without a mapping is owned, and its refreshes copy nothing");
        // SAFETY: `[lo, hi)` lies inside the mapping (the callers cut ranges to the buffer), which is ours and not title memory.
        let into = unsafe { std::slice::from_raw_parts_mut(self.data.add(lo), hi - lo) };
        let landed = Landed::of(read_published(title as usize, into), hi - lo);
        if landed.bytes().is_some() {
            self.war_cpu_write(lo, hi);
        }
        Ok(landed)
    }

    /// A GPU copy from title slab `slab` (`src` at `src_offset`) to offsets `[lo, lo + len)` of the copy.
    pub(super) fn queue_slab(
        &self,
        lo: usize,
        len: usize,
        src: BufferId,
        src_offset: u64,
        slab: Arc<crate::titleslab::ImportedSlab>,
    ) {
        if len == 0 {
            return;
        }
        let bytes = slab.host_ptr as usize + src_offset as usize;
        let sum = crate::finals::zero_copy::on().then(|| crate::finals::zero_copy::queued(bytes, len)).flatten();
        let op = ShadowCopyOp {
            dst: self.buffer,
            dst_offset: lo as u64,
            src,
            src_offset,
            size: len as u64,
            source: OpSource::Slab(slab),
        };
        let state = enqueue(op);
        self.note_staged(state, Source { lo, hi: lo + len, at: bytes, slab: true, sum });
        STAGE_STATS[SLAB_OPS].fetch_add(1, Ordering::Relaxed);
        STAGE_STATS[SLAB_BYTES].fetch_add(len as u64, Ordering::Relaxed);
    }

    /// What a snapshot of `[lo, hi)` reads: the mapping, or the latest unlanded op's source where one puts bytes.
    fn reads(&self, lo: usize, hi: usize) -> Vec<Read> {
        let data = self.data as usize;
        let mut pieces = vec![Read { at: data + lo, off: lo, n: hi - lo, slab: None }];
        if !self.ever_gpu_written() || lo >= hi {
            return pieces;
        }
        let finished = crate::host::finished();
        for run in self.staged().0.iter().filter(|run| run.unlanded(finished)) {
            for s in &run.sources {
                let (a2, b2) = (s.lo.max(lo), s.hi.min(hi));
                if a2 >= b2 {
                    continue;
                }
                let mut next = Vec::with_capacity(pieces.len() + 2);
                for p in pieces {
                    let end = p.off + p.n;
                    if end <= a2 || p.off >= b2 {
                        next.push(p);
                        continue;
                    }
                    if p.off < a2 {
                        next.push(Read { at: p.at, off: p.off, n: a2 - p.off, slab: p.slab.clone() });
                    }
                    let (x, y) = (p.off.max(a2), end.min(b2));
                    let slab = s.slab.then(|| run.state.clone());
                    next.push(Read { at: s.at + (x - s.lo), off: x, n: y - x, slab });
                    if end > b2 {
                        next.push(Read { at: p.at + (b2 - p.off), off: b2, n: end - b2, slab: p.slab });
                    }
                }
                pieces = next;
            }
        }
        pieces
    }

    /// `(address, offset, bytes)` a snapshot of `[lo, hi)` reads: the mapping, or an unlanded op's source where it puts bytes.
    pub(super) fn snapshot_sources(&self, lo: usize, hi: usize) -> Vec<(usize, usize, usize)> {
        self.reads(lo, hi).into_iter().map(|r| (r.at, r.off, r.n)).collect()
    }

    /// Before a snapshot of `[lo, hi)` is noted: where it would read an unlanded slab op's title bytes, which the GPU reads only when the op runs, those bytes are staged now, so the snapshot and the GPU see the same ones.
    pub(super) fn stage_slab_reads(&self, lo: usize, hi: usize) {
        let slab_reads: Vec<Read> = self.reads(lo, hi).into_iter().filter(|r| r.slab.is_some()).collect();
        if slab_reads.is_empty() {
            return;
        }
        for r in self.restage_queued(slab_reads) {
            match self.stage(r.off, r.off + r.n, r.at as *const u8) {
                Stage::Queued => {
                    STAGE_STATS[RESTAGED].fetch_add(1, Ordering::Relaxed);
                    STAGE_STATS[RESTAGED_BYTES].fetch_add(r.n as u64, Ordering::Relaxed);
                }
                Stage::NoMemory => self.restage_failed(r.off, r.n),
                Stage::Refused(_) => {}
            }
        }
    }

    /// The slab ops of `reads` not yet taken by a side list read upload memory from now on; one whose title read is refused stays a slab op, its piece given back. Returns the reads of ops already taken.
    fn restage_queued(&self, reads: Vec<Read>) -> Vec<Read> {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(state) = q.state.clone() else {
            return reads;
        };
        let (queued, taken): (Vec<Read>, Vec<Read>) =
            reads.into_iter().partition(|r| r.slab.as_ref().is_some_and(|s| Arc::ptr_eq(s, &state)));
        let mut moved = Vec::new();
        for op in q.ops.iter_mut().filter(|op| op.dst == self.buffer) {
            let (lo, hi) = (op.dst_offset as usize, (op.dst_offset + op.size) as usize);
            let OpSource::Slab(slab) = &op.source else {
                continue;
            };
            if !queued.iter().any(|r| r.off < hi && r.off + r.n > lo) {
                continue;
            }
            let title = slab.host_ptr as usize + op.src_offset as usize;
            let Some(piece) = cut(op.size) else {
                self.restage_failed(lo, hi - lo);
                continue;
            };
            if read_into_piece(&piece, title, hi - lo) != Readout::Read {
                unused(piece);
                continue;
            }
            let crate::staging::Piece { buffer, offset, data, arena } = piece;
            op.src = buffer.id();
            op.src_offset = offset;
            op.source = OpSource::Piece { buffer, arena };
            moved.push((Source { lo, hi, at: title, slab: true, sum: None }, data as usize));
            STAGE_STATS[RESTAGED].fetch_add(1, Ordering::Relaxed);
            STAGE_STATS[RESTAGED_BYTES].fetch_add(op.size, Ordering::Relaxed);
        }
        let mut staged = self.staged();
        if let Some(run) = staged.0.iter_mut().find(|run| Arc::ptr_eq(&run.state, &state)) {
            for (was, data) in moved {
                if let Some(s) = run
                    .sources
                    .iter_mut()
                    .find(|s| s.slab && (s.lo, s.hi, s.at) == (was.lo, was.hi, was.at))
                {
                    *s = Source { at: data, slab: false, sum: None, ..was };
                }
            }
        }
        taken
    }

    /// No upload memory for a slab read under a snapshot: the GPU reads those title bytes when its op runs (counted, said).
    fn restage_failed(&self, lo: usize, len: usize) {
        let n = STAGE_STATS[RESTAGE_FAILED].fetch_add(1, Ordering::Relaxed) + 1;
        if said(n) {
            tracing::warn!(
                copy = self.id,
                at = format_args!("{:#x}", self.start as usize + lo),
                len,
                unstaged = n,
                "shadow: no upload memory to stage a slab read under a snapshot; the GPU reads title memory when it runs (counted)"
            );
        }
    }

    /// Whether a merge would write under an unlanded op: the caller settles the flights instead (counted).
    pub(super) fn merge_meets_staged(&self, ranges: &[(usize, usize)]) -> bool {
        let start = self.start as usize;
        if !ranges
            .iter()
            .any(|&(a, e)| self.staged_meets(a - start, e - start))
        {
            return false;
        }
        STAGE_STATS[MERGE_SETTLES].fetch_add(1, Ordering::Relaxed);
        true
    }
}

/// This side list's card upload ring reservation: buffer, mapping, offset, bytes and bytes used.
pub(crate) struct RingSlice {
    pub(crate) buffer: BufferId,
    pub(crate) ptr: *mut u8,
    pub(crate) base: u64,
    pub(crate) len: u64,
    pub(crate) used: u64,
}

/// A side list's [`ShadowCopyOp`]s: committed with its submission or abandoned (counted); a drop abandons them as submitted.
#[derive(Default)]
pub(crate) struct ShadowOpBatch {
    ops: Vec<ShadowCopyOp>,
    state: Option<Arc<OpBatchState>>,
    carded: Vec<(Arc<Shadow>, Vec<(usize, usize)>)>,
    submission: u64,
    ended: bool,
}

impl ShadowOpBatch {
    /// The queued ops, for submission `submission`'s side list.
    pub(crate) fn take(submission: u64) -> Self {
        let (ops, state) = {
            let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            (std::mem::take(&mut q.ops), q.state.take())
        };
        if let Some(state) = &state {
            state.submission.store(submission, Ordering::Release);
        }
        let released = STAGING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .trim(crate::host::finished(), crate::host::now_ms());
        drop(released);
        Self {
            ops,
            state,
            carded: Vec::new(),
            submission,
            ended: false,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    pub(crate) fn len(&self) -> usize {
        self.ops.len()
    }

    /// Sends card side `shadow`'s `ranges` through `ring`, else staging pieces; unplaced ranges are re-dirtied (counted).
    pub(crate) fn stage_card(
        &mut self,
        shadow: Arc<Shadow>,
        ranges: Vec<(usize, usize)>,
        ring: &mut Option<RingSlice>,
    ) -> (u64, u64) {
        let (mut count, mut bytes) = (0u64, 0u64);
        let mut sent = Vec::with_capacity(ranges.len());
        let size = shadow.card.as_ref().map_or(0, |c| c.size as usize);
        for &(a, b) in ranges.iter().filter(|&&(a, b)| b > a && b <= size) {
            let len = (b - a) as u64;
            // SAFETY: `[a, b)` lies in the card side's CPU mapping (`data`), which only the submitting thread writes.
            let from = unsafe { shadow.data.add(a) };
            let ringed = ring.as_mut().filter(|r| r.used + len <= r.len).map(|r| {
                let at = r.base + r.used;
                // SAFETY: the reservation holds `len` more bytes at `at`.
                unsafe {
                    std::ptr::copy_nonoverlapping(from, r.ptr.add(at as usize), len as usize)
                };
                r.used += len;
                (r.buffer, at, OpSource::Ring)
            });
            let placed = ringed.or_else(|| {
                let piece = cut(len)?;
                // SAFETY: the piece maps `len` bytes at least.
                unsafe { std::ptr::copy_nonoverlapping(from, piece.data, len as usize) };
                let crate::staging::Piece {
                    buffer,
                    offset,
                    arena,
                    ..
                } = piece;
                Some((buffer.id(), offset, OpSource::Piece { buffer, arena }))
            });
            let Some((src, src_offset, source)) = placed else {
                shadow.card_changed(a, b);
                let n = STAGE_STATS[UNSTAGED].fetch_add(1, Ordering::Relaxed) + 1;
                STAGE_STATS[UNSTAGED_BYTES].fetch_add(len, Ordering::Relaxed);
                if said(n) {
                    tracing::warn!(
                        copy = shadow.id,
                        len,
                        unstaged = n,
                        "shadow: no upload memory for a card side's send; sent again next submission (counted)"
                    );
                }
                continue;
            };
            self.ops.push(ShadowCopyOp {
                dst: shadow.buffer,
                dst_offset: a as u64,
                src,
                src_offset,
                size: len,
                source,
            });
            sent.push((a, b));
            count += 1;
            bytes += len;
        }
        super::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
        super::CARD_STATS[1].fetch_add(count, Ordering::Relaxed);
        if !sent.is_empty() {
            shadow.note_gpu_written();
            self.carded.push((shadow, sent));
        }
        (count, bytes)
    }

    /// The ops' WAR reads of upload memory, for the WAR diagnostics: `(buffer, from, to)` of each piece.
    pub(crate) fn piece_reads(&self) -> impl Iterator<Item = (BufferId, u64, u64)> + '_ {
        self.ops
            .iter()
            .filter_map(|op| match &op.source {
                OpSource::Piece { buffer, .. } => {
                    Some((buffer.id(), op.src_offset, op.src_offset + op.size))
                }
                _ => None,
            })
    }

    /// Each op's destination and source, buffer and offset, and its bytes.
    pub(crate) fn copy_sides(&self) -> impl Iterator<Item = ((BufferId, u64), (BufferId, u64), u64)> + '_ {
        self.ops
            .iter()
            .filter(|op| op.size > 0)
            .map(|op| ((op.dst, op.dst_offset), (op.src, op.src_offset), op.size))
    }

    /// Records the ops in order, calling `waw` between ops whose destinations overlap; returns regions and bytes.
    pub(crate) fn record(
        &self,
        mut copy: impl FnMut(BufferId, BufferId, &[CopyBufferRegion]),
        mut waw: impl FnMut(),
    ) -> (u64, u64) {
        record_ops(&self.ops, &mut copy, &mut waw)
    }

    /// The ops, their arena pieces taken by submission `number`.
    fn finish(&mut self, number: u64) -> Vec<ShadowCopyOp> {
        self.ended = true;
        let ops = std::mem::take(&mut self.ops);
        let mut staging = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        for op in &ops {
            if let OpSource::Piece { arena, .. } = &op.source {
                staging.taken(*arena, number);
            }
        }
        ops
    }

    /// The side list went out: retains committed source owners into `into` until the side list flight completes.
    pub(crate) fn commit(mut self, into: &mut vesuvite_gpu_abi::RecordingRetain) {
        let ops = self.finish(self.submission);
        self.carded.clear();
        if !ops.is_empty() {
            into.retain_owned(ops);
        }
    }

    /// The side list never ran: card ranges are re-dirtied, covered pages retaken later; counted and said.
    pub(crate) fn abandon(mut self, why: &'static str, submitted: bool) -> u64 {
        self.abandon_in_place(why, submitted)
    }

    fn abandon_in_place(&mut self, why: &'static str, submitted: bool) -> u64 {
        if let Some(state) = &self.state {
            state.abandoned.store(true, Ordering::Release);
        }
        for (shadow, ranges) in std::mem::take(&mut self.carded) {
            for (a, b) in ranges {
                shadow.card_changed(a, b);
            }
        }
        let ops = self.finish(if submitted { self.submission } else { 0 });
        let bytes: u64 = ops.iter().map(|op| op.size).sum();
        let n = STAGE_STATS[ABANDONED_OPS].fetch_add(ops.len() as u64, Ordering::Relaxed)
            + ops.len() as u64;
        STAGE_STATS[ABANDONED_BYTES].fetch_add(bytes, Ordering::Relaxed);
        if !ops.is_empty() {
            tracing::error!(
                why,
                ops = ops.len(),
                bytes,
                submission = self.submission,
                abandoned = n,
                "shadow: a side list's copies into title buffers' copies never ran; re-sent or retaken (counted)"
            );
        }
        if submitted && !ops.is_empty() {
            crate::frame::retire(ops);
        }
        n
    }
}

impl Drop for ShadowOpBatch {
    fn drop(&mut self) {
        if !self.ended && (!self.ops.is_empty() || !self.carded.is_empty()) {
            self.abandon_in_place("dropped before its side list was committed", true);
        }
    }
}

fn record_ops(
    ops: &[ShadowCopyOp],
    copy: &mut impl FnMut(BufferId, BufferId, &[CopyBufferRegion]),
    waw: &mut impl FnMut(),
) -> (u64, u64) {
    let mut batcher = crate::host::CopyRegionBatcher::new();
    let mut written: FastMap<BufferId, CopySpans> = FastMap::default();
    let (mut count, mut bytes) = (0u64, 0u64);
    for op in ops.iter().filter(|op| op.size > 0) {
        let end = op.dst_offset.saturating_add(op.size);
        if written
            .get(&op.dst)
            .is_some_and(|spans| spans.meets(op.dst_offset, end))
        {
            batcher.flush(copy);
            waw();
            written.clear();
        }
        written.entry(op.dst).or_default().add(op.dst_offset, end);
        batcher.push(
            op.dst,
            op.src,
            CopyBufferRegion {
                dst_offset: op.dst_offset,
                src_offset: op.src_offset,
                size: op.size,
            },
            copy,
        );
        count += 1;
        bytes += op.size;
    }
    batcher.flush(copy);
    (count, bytes)
}

#[cfg(test)]
pub(crate) fn test_ops(dst: BufferId, sizes: &[u64]) -> ShadowOpBatch {
    let ops = sizes
        .iter()
        .scan(0u64, |at, &size| {
            let op = ShadowCopyOp {
                dst,
                dst_offset: *at,
                src: dst,
                src_offset: *at,
                size,
                source: OpSource::Ring,
            };
            *at += size;
            Some(op)
        })
        .collect();
    ShadowOpBatch {
        ops,
        state: None,
        carded: Vec::new(),
        submission: 0,
        ended: false,
    }
}

#[cfg(test)]
pub(crate) fn test_slab_ops(dst: BufferId, slab: Arc<crate::titleslab::ImportedSlab>) -> ShadowOpBatch {
    let src = slab.buffer;
    ShadowOpBatch {
        ops: vec![ShadowCopyOp {
            dst,
            dst_offset: 0,
            src,
            src_offset: 0,
            size: 16,
            source: OpSource::Slab(slab),
        }],
        state: None,
        carded: Vec::new(),
        submission: 0,
        ended: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shadow::Refreshed;
    use std::sync::OnceLock;

    const FAULTED: Refreshed = Refreshed { bytes: 0, faulted: true, skipped: false };

    static SERIAL: Mutex<()> = Mutex::new(());

    /// The calling test, alone in a process of its own: every submission of the process takes the one queue these tests look into. `None` in the parent, once the child passed.
    fn serial() -> Option<std::sync::MutexGuard<'static, ()>> {
        let thread = std::thread::current();
        // On the main thread tests run one after another.
        let name = thread.name().filter(|&name| name != "main");
        if name.is_some_and(|name| !crate::test_child::run_in_isolated_child_with("VSV_TEST_STAGED_OPS", name, |_| ())) {
            return None;
        }
        let guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        static SEEDED: OnceLock<()> = OnceLock::new();
        SEEDED.get_or_init(|| {
            let len = crate::staging::TEST_ARENA as usize;
            let data = Box::leak(vec![0u8; len].into_boxed_slice()).as_mut_ptr();
            let mut staging = STAGING.lock().unwrap();
            let piece = staging
                .cut_with(16, crate::staging::test_arena(0x7100, data))
                .ok()
                .unwrap();
            staging.taken(piece.arena, 0);
        });
        drop(ShadowOpBatch::take(0));
        Some(guard)
    }

    fn title(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8 + 1).collect()
    }

    fn shadow(id: u32, held: &mut [u8], title: &[u8]) -> Shadow {
        Shadow::new(
            BufferId::from_parts(id, 1),
            held.as_mut_ptr(),
            0,
            title.as_ptr() as u64,
            held.len() as u64,
        )
    }

    fn in_flight(s: &Shadow) {
        s.read_in
            .store(crate::host::finished() + 1000, Ordering::Release);
    }

    fn read(at: usize, n: usize) -> Vec<u8> {
        // SAFETY: tests read pieces of their own live buffers.
        unsafe { std::slice::from_raw_parts(at as *const u8, n) }.to_vec()
    }

    #[test]
    fn fl1_cpu_write_under_a_gpu_read_keeps_the_old_bytes_and_stages_the_new() {
        let Some(_g) = serial() else { return };
        let title = title(256);
        let mut held = vec![0xaau8; 256];
        let s = shadow(0x7101, &mut held, &title);
        in_flight(&s);
        let start = s.start as usize;
        assert_eq!(s.copy(start + 16, start + 48), Ok(Landed::Copied(32)));
        assert!(
            held.iter().all(|&b| b == 0xaa),
            "the GPU's flight still reads the bytes from before"
        );
        let sources = s.snapshot_sources(0, 64);
        assert_eq!(
            sources
                .iter()
                .map(|&(_, off, n)| (off, n))
                .collect::<Vec<_>>(),
            [(0, 16), (16, 32), (48, 16)]
        );
        assert_eq!(sources[0].0, held.as_ptr() as usize);
        assert_eq!(
            read(sources[1].0, 32),
            title[16..48],
            "a snapshot reads the staged bytes from the op's source"
        );
        let ops = ShadowOpBatch::take(u64::MAX - 1);
        assert_eq!(ops.ops.len(), 1);
        let op = &ops.ops[0];
        assert_eq!((op.dst, op.dst_offset, op.size), (s.buffer, 16, 32));
        assert!(s.cpu_write_hazard(20, 30));
        ops.commit(&mut vesuvite_gpu_abi::RecordingRetain::new());
    }

    #[test]
    fn staged_bytes_are_the_dirty_ranges_only() {
        let Some(_g) = serial() else { return };
        let title = title(1 << 16);
        let mut held = vec![0u8; 1 << 16];
        let s = shadow(0x7102, &mut held, &title);
        in_flight(&s);
        let start = s.start as usize;
        assert_eq!(s.copy(start + 0x100, start + 0x180), Ok(Landed::Copied(0x80)));
        assert_eq!(s.copy(start + 0x8000, start + 0x8010), Ok(Landed::Copied(0x10)));
        let ops = ShadowOpBatch::take(u64::MAX - 1);
        let staged: Vec<(u64, u64)> = ops.ops.iter().map(|op| (op.dst_offset, op.size)).collect();
        assert_eq!(staged, [(0x100, 0x80), (0x8000, 0x10)]);
        let (regions, bytes) = ops.record(
            |_, _, _| {},
            || panic!("disjoint ranges need no WAW barrier"),
        );
        assert_eq!((regions, bytes), (2, 0x90));
        ops.commit(&mut vesuvite_gpu_abi::RecordingRetain::new());
    }

    #[test]
    fn nothing_in_flight_writes_in_place_and_queues_nothing() {
        let Some(_g) = serial() else { return };
        let title = title(128);
        let mut held = vec![0u8; 128];
        let s = shadow(0x7103, &mut held, &title);
        s.read_in.store(0, Ordering::Release);
        let start = s.start as usize;
        assert_eq!(s.copy(start, start + 128), Ok(Landed::Copied(128)));
        assert_eq!(held, title);
        assert!(!s.ever_gpu_written());
        assert!(ShadowOpBatch::take(0).is_empty());
    }

    #[test]
    fn a_write_behind_an_unlanded_op_is_staged_to_keep_the_order() {
        let Some(_g) = serial() else { return };
        let title = title(128);
        let mut held = vec![0u8; 128];
        let s = shadow(0x7104, &mut held, &title);
        in_flight(&s);
        let start = s.start as usize;
        assert_eq!(s.copy(start, start + 64), Ok(Landed::Copied(64)));
        let first = ShadowOpBatch::take(u64::MAX - 1);
        s.read_in.store(0, Ordering::Release);
        assert_eq!(s.copy(start + 32, start + 96), Ok(Landed::Copied(64)));
        assert!(
            held.iter().all(|&b| b == 0),
            "an in-place write would land under the earlier op"
        );
        let second = ShadowOpBatch::take(u64::MAX - 1);
        assert_eq!(
            second
                .ops
                .iter()
                .map(|op| (op.dst_offset, op.size))
                .collect::<Vec<_>>(),
            [(32, 64)]
        );
        let sources = s.snapshot_sources(0, 128);
        assert_eq!(
            sources
                .iter()
                .map(|&(_, off, n)| (off, n))
                .collect::<Vec<_>>(),
            [(0, 32), (32, 32), (64, 32), (96, 32)]
        );
        assert_eq!(read(sources[0].0, 32), title[..32]);
        assert_eq!(
            sources[2].0,
            sources[1].0 + 32,
            "the later op's bytes win where both put some"
        );
        assert_eq!(read(sources[1].0, 64), title[32..96]);
        assert_eq!(sources[3].0, held.as_ptr() as usize + 96);
        first.commit(&mut vesuvite_gpu_abi::RecordingRetain::new());
        second.commit(&mut vesuvite_gpu_abi::RecordingRetain::new());
    }

    #[test]
    fn ever_gpu_written_is_sticky_past_landing() {
        let Some(_g) = serial() else { return };
        let title = title(64);
        let mut held = vec![0u8; 64];
        let s = shadow(0x7105, &mut held, &title);
        assert!(!s.ever_gpu_written());
        in_flight(&s);
        let start = s.start as usize;
        assert_eq!(s.copy(start, start + 64), Ok(Landed::Copied(64)));
        assert!(s.ever_gpu_written());
        let ops = ShadowOpBatch::take(0);
        ops.commit(&mut vesuvite_gpu_abi::RecordingRetain::new());
        s.staged_settle();
        assert!(s.staged().0.is_empty(), "landed runs are let go");
        assert!(
            !s.cpu_write_hazard(0, 64)
                || s.read_in.load(Ordering::Acquire) > crate::host::finished()
        );
        assert!(s.ever_gpu_written());
        assert_eq!(s.snapshot_sources(0, 64), [(held.as_ptr() as usize, 0, 64)]);
    }

    #[test]
    fn abandoned_ops_are_counted_and_their_pages_retaken() {
        let Some(_g) = serial() else { return };
        let title = title(256);
        let mut held = vec![0u8; 256];
        let s = shadow(0x7106, &mut held, &title);
        s.copied.lock().unwrap().iter_mut().for_each(|at| *at = 7);
        in_flight(&s);
        let start = s.start as usize;
        assert_eq!(s.copy(start + 8, start + 24), Ok(Landed::Copied(16)));
        let before = STAGE_STATS[ABANDONED_OPS].load(Ordering::Relaxed);
        let ops = ShadowOpBatch::take(u64::MAX - 1);
        assert!(ops.abandon("test", false) > before);
        assert_eq!(s.snapshot_sources(0, 32), [(held.as_ptr() as usize, 0, 32)]);
        assert!(
            !s.cpu_write_hazard(8, 24)
                || s.read_in.load(Ordering::Acquire) > crate::host::finished()
        );
        s.staged_settle();
        assert!(
            s.copied.lock().unwrap().iter().all(|&at| at == 0),
            "the next refresh takes the pages again"
        );
    }

    #[test]
    fn an_abandoned_card_send_is_dirty_again() {
        let Some(_g) = serial() else { return };
        let title = title(128);
        let mut held = vec![0x55u8; 128];
        let mut s = shadow(0x7107, &mut held, &title);
        s.card = Some(super::super::Card {
            staging: BufferId::from_parts(0x7108, 1),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            size: 128,
            dirty_queued: AtomicBool::new(false),
            self_weak: OnceLock::new(),
        });
        let s = Arc::new(s);
        let mut ops = ShadowOpBatch::take(u64::MAX - 1);
        assert_eq!(
            ops.stage_card(s.clone(), vec![(16, 48)], &mut None),
            (1, 32)
        );
        assert!(
            matches!(ops.ops[0].source, OpSource::Piece { .. }),
            "no ring: a piece of staging memory, never the CPU side"
        );
        ops.abandon("test", false);
        assert_eq!(*s.card.as_ref().unwrap().dirty.lock().unwrap(), [(16, 48)]);
    }

    #[test]
    fn a_slab_op_is_read_from_the_slab_until_it_lands() {
        let Some(_g) = serial() else { return };
        let _slabs = crate::titleslab::TEST_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut title = title(128);
        let mut held = vec![0u8; 64];
        let s = Shadow::new(
            BufferId::from_parts(0x710a, 1),
            held.as_mut_ptr(),
            0,
            0x10_0000,
            64,
        );
        let slab = crate::titleslab::test_slab(0x710b, title.as_mut_ptr(), 128);
        s.queue_slab(4, 16, slab.buffer, 40, slab.clone());
        assert!(s.ever_gpu_written());
        let sources = s.snapshot_sources(0, 32);
        assert_eq!(sources[1], (title.as_ptr() as usize + 40, 4, 16));
        assert_eq!(read(sources[1].0, 16), title[40..56]);
        let ops = ShadowOpBatch::take(u64::MAX - 1);
        assert!(matches!(&ops.ops[0].source, OpSource::Slab(held) if Arc::ptr_eq(held, &slab)));
        assert_eq!(
            (ops.ops[0].src, ops.ops[0].src_offset, ops.ops[0].size),
            (slab.buffer, 40, 16)
        );
        ops.commit(&mut vesuvite_gpu_abi::RecordingRetain::new());
    }

    fn slab_shadow(id: u32, held: &mut [u8]) -> Shadow {
        Shadow::new(BufferId::from_parts(id, 1), held.as_mut_ptr(), 0, 0x10_0000, held.len() as u64)
    }

    #[test]
    fn a_queued_slab_op_under_a_snapshot_reads_staged_bytes_the_title_cannot_change() {
        let Some(_g) = serial() else { return };
        let _slabs = crate::titleslab::TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut title = title(128);
        let mut held = vec![0u8; 64];
        let s = slab_shadow(0x710c, &mut held);
        let slab = crate::titleslab::test_slab(0x710d, title.as_mut_ptr(), 128);
        s.queue_slab(4, 16, slab.buffer, 40, slab.clone());
        s.stage_slab_reads(0, 32);
        let sources = s.snapshot_sources(0, 32);
        assert_eq!(sources.iter().map(|&(_, off, n)| (off, n)).collect::<Vec<_>>(), [(0, 4), (4, 16), (20, 12)]);
        assert_ne!(sources[1].0, title.as_ptr() as usize + 40, "the snapshot no longer reads title memory");
        let taken = title[40..56].to_vec();
        title[40..56].fill(0xee);
        assert_eq!(read(sources[1].0, 16), taken, "a title write after the snapshot leaves the staged bytes alone");
        let ops = ShadowOpBatch::take(u64::MAX - 1);
        assert_eq!(ops.ops.len(), 1, "the queued op was re-sourced, not overlaid");
        let op = &ops.ops[0];
        assert!(matches!(op.source, OpSource::Piece { .. }));
        assert_ne!(op.src, slab.buffer);
        assert_eq!((op.dst, op.dst_offset, op.size), (s.buffer, 4, 16));
        ops.commit(&mut vesuvite_gpu_abi::RecordingRetain::new());
    }

    #[test]
    fn a_taken_slab_op_under_a_snapshot_is_overlaid_by_staged_bytes() {
        let Some(_g) = serial() else { return };
        let _slabs = crate::titleslab::TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut title = title(128);
        let mut held = vec![0u8; 64];
        let s = slab_shadow(0x710e, &mut held);
        let slab = crate::titleslab::test_slab(0x710f, title.as_mut_ptr(), 128);
        s.queue_slab(8, 32, slab.buffer, 0, slab.clone());
        let first = ShadowOpBatch::take(u64::MAX - 1);
        s.stage_slab_reads(16, 24);
        let sources = s.snapshot_sources(16, 24);
        assert_eq!(sources.len(), 1);
        let taken = title[8..16].to_vec();
        title[8..16].fill(0xdd);
        assert_eq!(read(sources[0].0, 8), taken, "the snapshot reads the overlay's staged bytes");
        let second = ShadowOpBatch::take(u64::MAX - 1);
        assert_eq!(second.ops.iter().map(|op| (op.dst_offset, op.size)).collect::<Vec<_>>(), [(16, 8)]);
        assert!(matches!(second.ops[0].source, OpSource::Piece { .. }));
        assert_eq!(
            s.snapshot_sources(8, 16).iter().map(|&(at, _, _)| at).collect::<Vec<_>>(),
            [title.as_ptr() as usize],
            "outside the snapshot the earlier slab op still reads the slab"
        );
        first.commit(&mut vesuvite_gpu_abi::RecordingRetain::new());
        second.commit(&mut vesuvite_gpu_abi::RecordingRetain::new());
    }

    #[test]
    fn snapshots_over_landed_or_staged_bytes_restage_nothing() {
        let Some(_g) = serial() else { return };
        let title = title(64);
        let mut held = vec![0u8; 64];
        let s = shadow(0x7110, &mut held, &title);
        in_flight(&s);
        let start = s.start as usize;
        assert_eq!(s.copy(start, start + 32), Ok(Landed::Copied(32)));
        let before = STAGE_STATS[RESTAGED].load(Ordering::Relaxed);
        s.stage_slab_reads(0, 64);
        assert_eq!(STAGE_STATS[RESTAGED].load(Ordering::Relaxed), before);
        let ops = ShadowOpBatch::take(u64::MAX - 1);
        assert_eq!(ops.len(), 1);
        ops.commit(&mut vesuvite_gpu_abi::RecordingRetain::new());
    }

    fn run(submission: u64, sources: &[(usize, usize, Option<u64>)]) -> StagedRun {
        let state = Arc::new(OpBatchState::new());
        state.submission.store(submission, Ordering::Release);
        StagedRun {
            state,
            spans: CopySpans::default(),
            sources: sources.iter().map(|&(lo, hi, sum)| Source { lo, hi, at: 0, slab: true, sum }).collect(),
        }
    }

    #[test]
    fn landed_checks_take_landed_slab_ops_no_later_op_covers() {
        let runs = [
            run(5, &[(0, 16, Some(1)), (32, 48, Some(2)), (64, 80, None)]),
            run(6, &[(8, 24, None)]),
            run(9, &[(96, 112, Some(3))]),
        ];
        let checks = landed_checks(&runs, 6);
        assert_eq!(checks.iter().map(|s| (s.lo, s.sum)).collect::<Vec<_>>(), [(32, Some(2))]);
        let all = landed_checks(&runs, 9);
        assert_eq!(all.iter().map(|s| s.lo).collect::<Vec<_>>(), [32, 96]);
        runs[0].state.abandoned.store(true, Ordering::Release);
        assert_eq!(landed_checks(&runs, 9).iter().map(|s| s.lo).collect::<Vec<_>>(), [96]);
    }

    #[test]
    fn overlapping_destinations_get_a_waw_barrier_between_them() {
        let dst = BufferId::from_parts(0x7109, 1);
        let mut ops = test_ops(dst, &[16, 16]);
        ops.ops.push(ShadowCopyOp {
            dst,
            dst_offset: 8,
            src: dst,
            src_offset: 64,
            size: 16,
            source: OpSource::Ring,
        });
        let mut log = Vec::new();
        let log = std::cell::RefCell::new(&mut log);
        let (regions, bytes) = ops.record(
            |_, _, r: &[CopyBufferRegion]| log.borrow_mut().push(r.len()),
            || log.borrow_mut().push(0),
        );
        assert_eq!((regions, bytes), (3, 48));
        assert_eq!(**log.borrow(), [2, 0, 1]);
        ops.commit(&mut vesuvite_gpu_abi::RecordingRetain::new());
    }

    #[test]
    fn commit_returns_slab_and_piece_owners_without_premature_frame_retire() {
        let Some(_g) = serial() else { return };
        let _slabs = crate::titleslab::TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut slab_bytes = title(128);
        let piece_bytes = title(64);
        let mut held_buf = vec![0u8; 64];
        let s = slab_shadow(0x7111, &mut held_buf);
        let slab = crate::titleslab::test_slab(0x7112, slab_bytes.as_mut_ptr(), 128);
        s.queue_slab(0, 16, slab.buffer, 0, slab.clone());
        assert_eq!(s.stage(16, 48, piece_bytes.as_ptr()), Stage::Queued);
        let ops = ShadowOpBatch::take(u64::MAX - 1);
        assert_eq!(ops.ops.len(), 2);
        assert!(matches!(&ops.ops[0].source, OpSource::Slab(owner) if Arc::ptr_eq(owner, &slab)));
        let piece_buf = match &ops.ops[1].source {
            OpSource::Piece { buffer, .. } => buffer.clone(),
            _ => panic!("expected staged piece op"),
        };
        let piece_before_reset = piece_buf.strong_count();
        let mut retain = vesuvite_gpu_abi::RecordingRetain::new();
        ops.commit(&mut retain);
        assert_eq!(retain.len(), 1);
        crate::frame::reap();
        assert_eq!(Arc::strong_count(&slab), 2, "commit must retain owners into RecordingRetain instead of frame::retire");
        assert_eq!(piece_buf.strong_count(), piece_before_reset);
        retain.reset();
        assert_eq!(Arc::strong_count(&slab), 1);
        assert_eq!(piece_buf.strong_count(), piece_before_reset - 1);
    }

    #[test]
    fn t_r3_shadow_commit_keeps_slab_and_piece_alive_until_side_flight_ref_drops() {
        fn assert_send_sync<T: Send + Sync + 'static>() {}
        assert_send_sync::<ShadowCopyOp>();

        let Some(_g) = serial() else { return };
        let _slabs = crate::titleslab::TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut slab_bytes = title(128);
        let piece_bytes = title(64);
        let mut held_buf = vec![0u8; 64];
        let s = slab_shadow(0x7116, &mut held_buf);
        let slab = crate::titleslab::test_slab(0x7117, slab_bytes.as_mut_ptr(), 128);
        s.queue_slab(0, 16, slab.buffer, 0, slab.clone());
        assert_eq!(s.stage(16, 48, piece_bytes.as_ptr()), Stage::Queued);
        let batch = ShadowOpBatch::take(u64::MAX - 1);
        let piece_buf = match &batch.ops[1].source {
            OpSource::Piece { buffer, .. } => buffer.clone(),
            _ => panic!("expected staged piece op"),
        };
        let piece_before_commit = piece_buf.strong_count();

        let mut side_retain = vesuvite_gpu_abi::RecordingRetain::new();
        batch.commit(&mut side_retain);
        let flight_ref = side_retain.flight_ref();
        assert!(!flight_ref.is_empty());
        side_retain.reset();
        drop(side_retain);

        assert_eq!(Arc::strong_count(&slab), 2, "slab must stay alive while side flight_ref is held");
        assert_eq!(piece_buf.strong_count(), piece_before_commit, "piece must stay alive while side flight_ref is held");
        crate::frame::reap();
        assert_eq!(Arc::strong_count(&slab), 2, "frame::reap must not drop slab before side flight completes");
        assert_eq!(piece_buf.strong_count(), piece_before_commit);

        drop(flight_ref);
        assert_eq!(Arc::strong_count(&slab), 1, "dropping side flight_ref must release slab immediately");
        assert_eq!(piece_buf.strong_count(), piece_before_commit - 1, "dropping side flight_ref must release piece immediately");

        let mut empty_retain = vesuvite_gpu_abi::RecordingRetain::new();
        ShadowOpBatch::take(0).commit(&mut empty_retain);
        assert!(empty_retain.is_empty());
        assert!(empty_retain.flight_ref().is_empty());
    }

    #[test]
    fn staging_oom_under_in_flight_gpu_read_refuses_direct_write_and_returns_retryable_err() {
        let Some(_g) = serial() else { return };
        let title = title(128);
        let mut held = vec![0xaau8; 128];
        let s = shadow(0x7113, &mut held, &title);
        in_flight(&s);
        let before_ops = STAGE_STATS[UNSTAGED].load(Ordering::Relaxed);
        let before_bytes = STAGE_STATS[UNSTAGED_BYTES].load(Ordering::Relaxed);
        // SAFETY: `title` holds 128 bytes.
        let src = unsafe { title.as_ptr().add(16) };
        assert_eq!(s.cpu_write_with(16, 48, src, |_, _, _| Stage::NoMemory), Err(StagingOom));
        assert!(held.iter().all(|&b| b == 0xaa), "direct write must not happen under in-flight GPU read");
        assert_eq!(STAGE_STATS[UNSTAGED].load(Ordering::Relaxed), before_ops + 1);
        assert_eq!(STAGE_STATS[UNSTAGED_BYTES].load(Ordering::Relaxed), before_bytes + 32);
        s.read_in.store(0, Ordering::Release);
        assert_eq!(s.cpu_write_with(16, 48, src, |_, _, _| Stage::NoMemory), Ok(Landed::Copied(32)));
        assert_eq!(&held[16..48], &title[16..48]);
    }

    /// A copy of title memory the read refuses (below the lowest readable address).
    fn unreadable_shadow(id: u32, held: &mut [u8]) -> Shadow {
        Shadow::new(BufferId::from_parts(id, 1), held.as_mut_ptr(), 0, 0x2000, held.len() as u64)
    }

    #[test]
    fn a_refused_read_stages_nothing_gives_its_piece_back_and_notes_no_page() {
        let Some(_g) = serial() else { return };
        let mut held = vec![0xaau8; 2 * PAGE];
        let s = unreadable_shadow(0x7118, &mut held);
        in_flight(&s);
        let waiting = STAGING.lock().unwrap().waiting();
        assert_eq!(s.stage(0, 64, 0x2000 as *const u8), Stage::Refused(Readout::Unreadable));
        assert_eq!(STAGING.lock().unwrap().waiting(), waiting, "the piece went back to its arena");
        assert_eq!(s.copy_stale(0x2000, 0x2000 + 2 * PAGE, 9, &[]), Ok(FAULTED), "refused runs count no bytes and report the fault");
        assert!(s.copied.lock().unwrap().iter().all(|&t| t == 0), "no page noted copied: the next refresh takes them");
        assert_eq!(s.copy(0x2000, 0x2100), Ok(Landed::Faulted));
        assert_eq!(STAGING.lock().unwrap().waiting(), waiting);
        assert!(!s.ever_gpu_written(), "nothing staged");
        let ops = ShadowOpBatch::take(u64::MAX - 1);
        assert_eq!(ops.len(), 0, "no op queued from a refused read");
        ops.commit(&mut vesuvite_gpu_abi::RecordingRetain::new());
        s.read_in.store(0, Ordering::Release);
        assert_eq!(s.cpu_write(0, 64, 0x2000 as *const u8), Ok(Landed::Faulted), "in place: refused too");
        assert_eq!(s.copy_stale(0x2000, 0x2000 + PAGE, 9, &[]), Ok(FAULTED));
        assert!(s.copied.lock().unwrap().iter().all(|&t| t == 0));
        assert!(held.iter().all(|&b| b == 0xaa), "nothing read, nothing written");
    }

    fn prefix_then_fault(_: usize, into: &mut [u8]) -> Readout {
        into[..2].copy_from_slice(&[0xDE, 0xAD]);
        Readout::Unreadable
    }

    fn released_mid_read(_: usize, into: &mut [u8]) -> Readout {
        into.fill(0x11);
        Readout::Released
    }

    #[test]
    fn a_refused_in_place_read_leaves_no_prefix_in_the_mapping_the_gpu_reads() {
        let Some(_g) = serial() else { return };
        let title = title(128);
        let mut held = vec![0xaau8; 128];
        let s = shadow(0x711b, &mut held, &title);
        // SAFETY: `title` holds 128 bytes.
        let src = unsafe { title.as_ptr().add(16) };
        assert_eq!(with_test_read(prefix_then_fault, || s.cpu_write(16, 48, src)), Ok(Landed::Faulted));
        assert_eq!(with_test_read(released_mid_read, || s.cpu_write(16, 48, src)), Ok(Landed::Skipped));
        assert!(held.iter().all(|&b| b == 0xaa), "no byte of a refused read reached the mapping");
        let start = s.start as usize;
        assert_eq!(with_test_read(prefix_then_fault, || s.copy_stale(start, start + 128, 3, &[])), Ok(FAULTED));
        assert!(s.copied.lock().unwrap().iter().all(|&t| t == 0), "a faulted page stays stale");
        assert!(held.iter().all(|&b| b == 0xaa));
        assert_eq!(s.cpu_write(16, 48, src), Ok(Landed::Copied(32)));
        assert_eq!(&held[16..48], &title[16..48]);
    }

    #[test]
    fn a_refused_restage_keeps_the_slab_op_and_gives_its_piece_back() {
        let Some(_g) = serial() else { return };
        let _slabs = crate::titleslab::TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut held = vec![0u8; 64];
        let s = slab_shadow(0x7119, &mut held);
        let slab = crate::titleslab::test_slab(0x711a, 0x2000 as *mut u8, 128);
        s.queue_slab(4, 16, slab.buffer, 40, slab.clone());
        let waiting = STAGING.lock().unwrap().waiting();
        s.stage_slab_reads(0, 32);
        assert_eq!(STAGING.lock().unwrap().waiting(), waiting, "the piece went back to its arena");
        assert_eq!(s.snapshot_sources(4, 20), [(0x2000 + 40, 4, 16)], "the snapshot still reads the slab");
        let ops = ShadowOpBatch::take(u64::MAX - 1);
        assert_eq!(ops.ops.len(), 1);
        assert!(matches!(&ops.ops[0].source, OpSource::Slab(owner) if Arc::ptr_eq(owner, &slab)), "not re-sourced to an unread piece");
        assert_eq!((ops.ops[0].src, ops.ops[0].src_offset), (slab.buffer, 40));
        ops.commit(&mut vesuvite_gpu_abi::RecordingRetain::new());
    }

    #[test]
    fn staging_oom_under_unlanded_staged_op_refuses_direct_write_and_does_not_deadlock_under_copied_lock() {
        let Some(_g) = serial() else { return };
        let title = title(128);
        let mut held = vec![0xaau8; 128];
        let s = shadow(0x7114, &mut held, &title);
        in_flight(&s);
        let start = s.start as usize;
        assert_eq!(s.copy(start, start + 64), Ok(Landed::Copied(64)));
        let first = ShadowOpBatch::take(u64::MAX - 1);
        s.read_in.store(0, Ordering::Release);
        let _copied_guard = s.copied.lock().unwrap();
        // SAFETY: `title` holds 128 bytes.
        let src = unsafe { title.as_ptr().add(16) };
        assert_eq!(s.cpu_write_with(16, 48, src, |_, _, _| Stage::NoMemory), Err(StagingOom));
        drop(_copied_guard);
        assert!(held.iter().all(|&b| b == 0xaa), "direct write must not happen under an unlanded staged op");
        first.commit(&mut vesuvite_gpu_abi::RecordingRetain::new());
    }

    #[test]
    fn abandoned_staged_run_invalidates_final_held_coverage() {
        let Some(_g) = serial() else { return };
        let title = title(256);
        let mut held = vec![0u8; 256];
        let s = shadow(0x7115, &mut held, &title);
        in_flight(&s);
        let start = s.start as usize;
        let from = start + 32;
        let to = start + 160;
        crate::finals::make(crate::finals::Class::WcHeap, from, to, from, "test");
        let first = crate::finals::refresh(&s.held, from, to, crate::finals::Path::Refresh, |a, b| s.copy(a, b).map(Landed::bytes));
        assert_eq!(first, Ok(Some((Vec::new(), 128))));
        let skipped = crate::finals::refresh(&s.held, from, to, crate::finals::Path::Refresh, |a, b| s.copy(a, b).map(Landed::bytes));
        assert_eq!(skipped, Ok(Some((Vec::new(), 0))));
        let ops = ShadowOpBatch::take(u64::MAX - 1);
        assert_eq!(ops.len(), 1);
        ops.abandon("test", false);
        s.staged_settle();
        let mut recopied = Vec::new();
        let retried = crate::finals::refresh(&s.held, from, to, crate::finals::Path::Refresh, |a, b| {
            recopied.push((a, b));
            s.copy(a, b).map(Landed::bytes)
        });
        assert_eq!(retried, Ok(Some((Vec::new(), 128))));
        assert_eq!(recopied, vec![(from, to)]);
        let retry_ops = ShadowOpBatch::take(u64::MAX - 1);
        assert_eq!(retry_ops.len(), 1);
        retry_ops.commit(&mut vesuvite_gpu_abi::RecordingRetain::new());
        crate::finals::end(from, to, crate::finals::Ended::BufferReleased);
    }
}

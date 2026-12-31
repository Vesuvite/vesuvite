use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use vesuvite_core::faults::{FaultCounter, FaultKind};
use vesuvite_gpu_abi::{
    BdaBuffer, BufferId, CmdListHandle, DrawCall, DrawRecord, DxgiFormat,
    HostBackend, IndexBufferView,
    IndirectKind, MemoryKind, MemoryPool, PipelineId, Rect,
    VertexBufferView, Viewport,
};
use vesuvite_shader::RootType;
use vesuvite_shader::emit_spirv::RootDescKind;

use super::{IndexView, VertexView};
use crate::askwhy::{Ask, Who};
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

const BDA_CHUNK_BYTES: usize = 4 << 20;
const BDA_LOCAL_BYTES: usize = 64 << 10;
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

struct BdaChunk {
    buf: crate::host::OwnedBuffer,
    ptr: *mut u8,
    gpu: u64,
    len: usize,
    used: usize,
    /// False once its block was full: the card then reads it over the bus.
    on_card: bool,
}

unsafe impl Send for BdaChunk {}

struct BdaChunks {
    current: Option<BdaChunk>,
    /// Filled chunks behind the batches submitted when they filled.
    filled: crate::reclaim::ReclaimEpoch<BdaChunk>,
    /// Past their tickets; one goes again once no list holds it (`HostList::hold_bda_chunk`).
    free: Vec<BdaChunk>,
}

impl BdaChunks {
    fn new(first: BdaChunk) -> Self {
        Self { current: Some(first), filled: crate::reclaim::ReclaimEpoch::new(), free: Vec::new() }
    }

    /// Retires the filled current chunk behind `submitted`; a chunk of at least `len` bytes whose ticket `completed` reached and no list holds, one on the card first.
    fn turn(&mut self, len: usize, submitted: [u64; 3], completed: [u64; 3]) -> Option<BdaChunk> {
        if let Some(old) = self.current.take() {
            let reaped = self.filled.retire(self.filled.ticket(submitted), old);
            self.free.extend(reaped.ready);
        }
        self.free.extend(self.filled.reap(completed).ready);
        let fits = |c: &BdaChunk| c.buf.strong_count() == 1 && c.len >= len;
        let at = self.free.iter().position(|c| fits(c) && c.on_card).or_else(|| self.free.iter().position(fits))?;
        let mut chunk = self.free.swap_remove(at);
        chunk.used = 0;
        Some(chunk)
    }
}

struct BdaArena {
    chunks: std::sync::Mutex<BdaChunks>,
}

/// The BDA upload arena could not give a recording call its bytes; the list is poisoned through [`arena_oom`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ArenaOom;

/// Which recording call ran out of arena bytes, for [`arena_oom`]'s counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ArenaSite {
    CbvStaging,
}

static ARENA_CREATE_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.arena", "create_failed").what("BDA upload arena could not be made");
static ARENA_CBV_STAGING_OOM: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.arena", "cbv_staging_oom")
    .what("constant view refused: no arena bytes to stage it");
static ARENA_DESTINATION_MISSING: FaultCounter =
    FaultCounter::new(FaultKind::Invariant, "gpu.arena", "destination_missing")
        .what("arena bytes held by the list name no buffer");

impl ArenaSite {
    fn counter(self) -> &'static FaultCounter {
        match self {
            Self::CbvStaging => &ARENA_CBV_STAGING_OOM,
        }
    }
}

/// Poisons `list` with `RecordFault::ArenaOom` and counts `site`: its batch is refused at execute.
pub(crate) fn arena_oom(list: &HostList, site: ArenaSite) {
    list.fail(crate::host::RecordFault::ArenaOom);
    let nth = site.counter().hit();
    if vesuvite_core::faults::should_warn_pow2(nth) {
        tracing::error!(?site, nth, "draw: BDA upload arena out of bytes, list poisoned and its batch refused");
    }
}

/// Counts arena bytes the list holds that [`HostList::bda_destination`] cannot name.
pub(super) fn note_destination_missing() {
    vesuvite_core::faults::invariant_failed(
        &ARENA_DESTINATION_MISSING,
        format_args!("arena bytes held by the list have no destination buffer"),
    );
}

unsafe impl Send for BdaArena {}
unsafe impl Sync for BdaArena {}

static BDA_ARENA: OnceLock<Option<BdaArena>> = OnceLock::new();
static CMD_SIGS: OnceLock<std::sync::RwLock<crate::host::FastMap<(u32, u32), vesuvite_gpu_abi::CmdSigHandle>>> =
    OnceLock::new();

impl BdaArena {
    fn get() -> Result<&'static Self, ArenaOom> {
        BDA_ARENA.get_or_init(Self::create).as_ref().ok_or(ArenaOom)
    }

    /// A mapped upload buffer of `len` bytes: the buffer, its CPU pointer and its card address.
    ///
    /// On the card where the CPU can map it (ReBAR): every shader starts by reading these bytes, over PCIe otherwise. The CPU only writes them, since reads of that memory are uncached.
    fn mapped(len: usize, name: &str) -> Option<(crate::host::OwnedBuffer, *mut u8, u64)> {
        let backend = crate::backend::backend()?;
        let raw = backend
            .create_buffer(MemoryKind::UploadCard, MemoryPool::Bind, len as u64, true, false)
            .ok()?;
        let Some(ptr) = backend.buffer_mapped_ptr(raw) else {
            backend.destroy_buffer(raw);
            return None;
        };
        backend.set_buffer_debug_name(raw, name);
        Some((crate::host::OwnedBuffer::new(raw), ptr, backend.buffer_gpu_address(raw)))
    }

    fn make_chunk(len: usize) -> Option<BdaChunk> {
        let (buf, ptr, gpu) = Self::mapped(len, "bda upload chunk")?;
        let on_card = crate::backend::backend()?.buffer_on_card(buf.id());
        Some(BdaChunk { buf, ptr, gpu, len, used: 0, on_card })
    }

    fn create() -> Option<Self> {
        let made = Self::make_chunk(BDA_CHUNK_BYTES).map(|first| Self { chunks: std::sync::Mutex::new(BdaChunks::new(first)) });
        if made.is_none() {
            ARENA_CREATE_FAILED.hit();
            tracing::error!("draw: BDA upload arena could not be made, every bind is refused");
        }
        made
    }

    /// `len` bytes (rounded up to 16) of the current chunk, held by `list` until its submits retire.
    fn alloc_bytes(&self, list: &HostList, len: usize) -> Result<(*mut u8, u64), ArenaOom> {
        let aligned = len.max(16).next_multiple_of(16);
        let (ptr, gpu, buf) = {
            let mut guard = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
            let need_new = guard.current.as_ref().is_none_or(|c| c.used + aligned > c.len);
            if need_new {
                let backend = crate::backend::backend().ok_or(ArenaOom)?;
                let recycled = guard.turn(aligned, backend.submitted_values(), backend.completed_values());
                guard.current = recycled.or_else(|| Self::make_chunk(aligned.max(BDA_CHUNK_BYTES)));
            }
            let Some(chunk) = guard.current.as_mut() else { return Err(ArenaOom) };
            let off = chunk.used;
            chunk.used += aligned;
            (unsafe { chunk.ptr.add(off) }, chunk.gpu + off as u64, chunk.buf.clone())
        };
        list.hold_bda_chunk(buf);
        Ok((ptr, gpu))
    }
}

struct BdaLocal {
    list_id: u64,
    ptr: *mut u8,
    gpu: u64,
    used: usize,
    cap: usize,
    /// An arena allocation for `list_id` failed: every later reservation for that list fails without asking again.
    pub(super) oom: bool,
}

unsafe impl Send for BdaLocal {}

impl Default for BdaLocal {
    fn default() -> Self {
        Self { list_id: 0, ptr: std::ptr::null_mut(), gpu: 0, used: 0, cap: 0, oom: false }
    }
}

impl BdaLocal {
    fn clear(&mut self) {
        *self = Self::default();
    }

    /// `bytes` (rounded up to 16) for one bind of list `list_id`: from the local block, or fresh bytes from `alloc`.
    pub(super) fn reserve_with(
        &mut self,
        list_id: u64,
        bytes: usize,
        mut alloc: impl FnMut(usize) -> Option<(*mut u8, u64)>,
    ) -> Result<(*mut u8, u64), ArenaOom> {
        if self.list_id != list_id {
            self.clear();
            self.list_id = list_id;
        }
        if self.oom {
            return Err(ArenaOom);
        }
        if bytes == 0 {
            return Ok((std::ptr::null_mut(), 0));
        }
        let need = bytes.next_multiple_of(16);
        if need > BDA_LOCAL_BYTES / 2 {
            let Some((ptr, gpu)) = alloc(need) else {
                self.oom = true;
                return Err(ArenaOom);
            };
            return Ok((ptr, gpu));
        }
        if self.used.checked_add(need).is_some_and(|end| end <= self.cap) {
            let off = self.used;
            self.used += need;
            return Ok((unsafe { self.ptr.add(off) }, self.gpu + off as u64));
        }
        let Some((ptr, gpu)) = alloc(BDA_LOCAL_BYTES) else {
            self.oom = true;
            return Err(ArenaOom);
        };
        self.ptr = ptr;
        self.gpu = gpu;
        self.used = need;
        self.cap = BDA_LOCAL_BYTES;
        Ok((ptr, gpu))
    }

    /// `len` raw bytes (at least 16) for `list`, under the terminal-failure latch of [`Self::reserve_with`].
    pub(super) fn alloc_bytes(
        &mut self,
        arena: &BdaArena,
        list: &HostList,
        len: usize,
    ) -> Result<(*mut u8, u64), ArenaOom> {
        self.reserve_with(list.id(), len.max(16), |n| arena.alloc_bytes(list, n).ok())
    }
}

static DUMP_BIND_TOTAL_NS: AtomicU64 = AtomicU64::new(0);
static DUMP_REFRESH_VIEW_NS: AtomicU64 = AtomicU64::new(0);
static DUMP_REFRESH_CALLS: AtomicU64 = AtomicU64::new(0);
static DUMP_RECORD_DRAW_NS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
#[repr(usize)]
enum DumpCount {
    RefreshBuffer,
    RefreshTexture,
    RefreshPlaced,
    RefreshConstant,
}

static DUMP_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[inline]
fn dump_count(dumping: bool, c: DumpCount, n: u64) {
    if dumping {
        DUMP_COUNTS[c as usize].fetch_add(n, Ordering::Relaxed);
    }
}

struct DumpTimer(Option<(std::time::Instant, &'static AtomicU64)>);

impl DumpTimer {
    #[inline]
    fn start(slot: &'static AtomicU64) -> Self {
        Self(crate::capture::is_dumping_now().then(|| (std::time::Instant::now(), slot)))
    }
}

impl Drop for DumpTimer {
    #[inline]
    fn drop(&mut self) {
        if let Some((t0, slot)) = self.0 {
            slot.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

pub(crate) fn reset_dump_cpu_stats() {
    DUMP_BIND_TOTAL_NS.store(0, Ordering::Relaxed);
    DUMP_REFRESH_VIEW_NS.store(0, Ordering::Relaxed);
    DUMP_REFRESH_CALLS.store(0, Ordering::Relaxed);
    DUMP_RECORD_DRAW_NS.store(0, Ordering::Relaxed);
    for c in &DUMP_COUNTS {
        c.store(0, Ordering::Relaxed);
    }
}

pub(crate) fn log_dump_cpu_stats(frame: u64) {
    let bind_ns = DUMP_BIND_TOTAL_NS.load(Ordering::Relaxed);
    let refresh_ns = DUMP_REFRESH_VIEW_NS.load(Ordering::Relaxed);
    let refresh_calls = DUMP_REFRESH_CALLS.load(Ordering::Relaxed);
    let record_draw_ns = DUMP_RECORD_DRAW_NS.load(Ordering::Relaxed);
    let n = |c: DumpCount| DUMP_COUNTS[c as usize].load(Ordering::Relaxed);
    tracing::info!(
        frame,
        bind_total_ms = format_args!("{:.3}", bind_ns as f64 / 1e6),
        refresh_view_ms = format_args!("{:.3}", refresh_ns as f64 / 1e6),
        refresh_calls,
        record_draw_ms = format_args!("{:.3}", record_draw_ns as f64 / 1e6),
        refresh_buffer = n(DumpCount::RefreshBuffer),
        refresh_texture = n(DumpCount::RefreshTexture),
        refresh_placed = n(DumpCount::RefreshPlaced),
        refresh_constant = n(DumpCount::RefreshConstant),
        "draw: dumped frame CPU breakdown"
    );
}

static DRAWN: AtomicU64 = AtomicU64::new(0);
static DISPATCHED: AtomicU64 = AtomicU64::new(0);
/// Why a draw, dispatch or indirect execution the title asked for was not recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DropReason {
    DispatchNoPipeline,
    DispatchPipelineMissing,
    DispatchNotCompute,
    DispatchBind,
    DispatchTooWide,
    MeshPrepare,
    DrawPrepare,
    DrawIndexedPrepare,
    IndirectNoPipeline,
    IndirectUnsupportedKind,
    IndirectPipelineMissing,
    IndirectKindMismatch,
    IndirectArguments,
    IndirectCount,
    IndirectSignature,
    IndirectBind,
}

impl DropReason {
    const ALL: [Self; 16] = [
        Self::DispatchNoPipeline,
        Self::DispatchPipelineMissing,
        Self::DispatchNotCompute,
        Self::DispatchBind,
        Self::DispatchTooWide,
        Self::MeshPrepare,
        Self::DrawPrepare,
        Self::DrawIndexedPrepare,
        Self::IndirectNoPipeline,
        Self::IndirectUnsupportedKind,
        Self::IndirectPipelineMissing,
        Self::IndirectKindMismatch,
        Self::IndirectArguments,
        Self::IndirectCount,
        Self::IndirectSignature,
        Self::IndirectBind,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::DispatchNoPipeline => "dispatch_no_pipeline",
            Self::DispatchPipelineMissing => "dispatch_pipeline_missing",
            Self::DispatchNotCompute => "dispatch_not_compute",
            Self::DispatchBind => "dispatch_bind",
            Self::DispatchTooWide => "dispatch_too_wide",
            Self::MeshPrepare => "mesh_prepare",
            Self::DrawPrepare => "draw_prepare",
            Self::DrawIndexedPrepare => "draw_indexed_prepare",
            Self::IndirectNoPipeline => "indirect_no_pipeline",
            Self::IndirectUnsupportedKind => "indirect_unsupported_kind",
            Self::IndirectPipelineMissing => "indirect_pipeline_missing",
            Self::IndirectKindMismatch => "indirect_kind_mismatch",
            Self::IndirectArguments => "indirect_arguments",
            Self::IndirectCount => "indirect_count",
            Self::IndirectSignature => "indirect_signature",
            Self::IndirectBind => "indirect_bind",
        }
    }
}

macro_rules! drop_counters {
    ($($variant:ident => $what:literal,)*) => {
        [$(FaultCounter::new(FaultKind::Fault, "gpu.draw", DropReason::$variant.name()).what($what),)*]
    };
}

static DROPPED: [FaultCounter; DropReason::ALL.len()] = drop_counters![
    DispatchNoPipeline => "dispatch dropped: no pipeline bound",
    DispatchPipelineMissing => "dispatch dropped: pipeline missing",
    DispatchNotCompute => "dispatch dropped: pipeline is not compute",
    DispatchBind => "dispatch dropped: bind failed",
    DispatchTooWide => "dispatch dropped: its program reads records, and it has more groups than the card takes in an axis",
    MeshPrepare => "mesh draw dropped: prepare failed",
    DrawPrepare => "draw dropped: prepare failed",
    DrawIndexedPrepare => "indexed draw dropped: prepare failed",
    IndirectNoPipeline => "indirect dropped: no pipeline bound",
    IndirectUnsupportedKind => "indirect dropped: unsupported kind",
    IndirectPipelineMissing => "indirect dropped: pipeline missing",
    IndirectKindMismatch => "indirect dropped: kind mismatch",
    IndirectArguments => "indirect dropped: arguments unreadable",
    IndirectCount => "indirect dropped: count unreadable",
    IndirectSignature => "indirect dropped: signature unsupported",
    IndirectBind => "indirect dropped: bind failed",
];

/// Last value drained by [`take_dropped_by_reason`], per reason.
static LAST_DROPPED: [AtomicU64; DropReason::ALL.len()] = [const { AtomicU64::new(0) }; DropReason::ALL.len()];

/// Counts one dropped draw, dispatch or indirect execution under `why`.
pub(crate) fn count_dropped(why: DropReason) {
    DROPPED[why as usize].hit();
}

/// Counts `why` and answers `false`, for an indirect execution that was not recorded.
fn refuse(why: DropReason) -> bool {
    count_dropped(why);
    false
}

/// Per-reason counts since the last call, in [`DropReason::ALL`] order.
fn take_dropped_by_reason() -> [u64; DropReason::ALL.len()] {
    std::array::from_fn(|i| {
        let cur = DROPPED[i].get();
        let prev = LAST_DROPPED[i].fetch_max(cur, Ordering::AcqRel);
        cur.saturating_sub(prev)
    })
}

/// `name=count` for each non-zero count, comma separated.
fn nonzero_counts<'a>(counts: impl IntoIterator<Item = (&'a str, u64)>) -> String {
    let mut out = String::new();
    for (name, n) in counts.into_iter().filter(|&(_, n)| n != 0) {
        if !out.is_empty() {
            out.push(',');
        }
        out.push_str(&format!("{name}={n}"));
    }
    out
}

/// The `fps_telemetry` fields for the window's drops: `dropped=[..]` per reason, `indirect_refused=[..]` per list-level reason.
fn drop_report_line(dropped: &[u64; DropReason::ALL.len()], refused: &[u64; crate::list::IndirectRefusal::ALL.len()]) -> String {
    let dropped = nonzero_counts(DropReason::ALL.iter().map(|r| r.name()).zip(dropped.iter().copied()));
    let refused = nonzero_counts(crate::list::IndirectRefusal::ALL.iter().map(|r| r.name()).zip(refused.iter().copied()));
    format!("dropped=[{dropped}] indirect_refused=[{refused}]")
}

/// Drains the draw-level and list-level drop counters into the `fps_telemetry` fields.
pub(crate) fn take_drop_report() -> String {
    drop_report_line(&take_dropped_by_reason(), &crate::list::take_indirect_by_reason())
}

pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);

pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

pub(crate) fn take_frame() -> Vec<String> {
    Vec::new()
}

pub(crate) fn take_dropped() -> u64 {
    take_dropped_by_reason().iter().sum()
}

pub(crate) fn dropped_now() -> u64 {
    DROPPED
        .iter()
        .zip(&LAST_DROPPED)
        .map(|(c, last)| c.get().saturating_sub(last.load(Ordering::Relaxed)))
        .sum()
}

pub(crate) fn quad_variant_translated(_first: bool, _stores: bool) {}
pub(crate) fn quad_variant_made(_stage: bool) {}

#[cfg(feature = "diagnostics")]
pub(crate) fn window_report(_frames: f64) {}

#[cfg(feature = "diagnostics")]
pub(crate) fn input_report(_frames: f64) {}

#[derive(Clone, Debug)]
struct InlineList<T: Copy + Default, const N: usize> {
    inline: [T; N],
    len: usize,
    spill: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for InlineList<T, N> {
    fn default() -> Self {
        Self { inline: [T::default(); N], len: 0, spill: Vec::new() }
    }
}

impl<T: Copy + Default + PartialEq, const N: usize> PartialEq for InlineList<T, N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + Default + Eq, const N: usize> Eq for InlineList<T, N> {}

impl<T: Copy + Default, const N: usize> InlineList<T, N> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        if self.len <= N { &self.inline[..self.len] } else { &self.spill }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
        self.spill.clear();
    }

    #[inline]
    fn push(&mut self, value: T) {
        if self.len < N {
            self.inline[self.len] = value;
            self.len += 1;
        } else {
            if self.len == N {
                self.spill.clear();
                self.spill.extend_from_slice(&self.inline[..N]);
            }
            self.spill.push(value);
            self.len += 1;
        }
    }

    fn copy_from_slice(&mut self, src: &[T]) {
        self.clear();
        if src.len() <= N {
            self.inline[..src.len()].copy_from_slice(src);
        } else {
            self.spill.extend_from_slice(src);
        }
        self.len = src.len();
    }

    #[inline]
    fn truncate(&mut self, new_len: usize) {
        if new_len >= self.len {
            return;
        }
        if self.len > N {
            if new_len <= N {
                self.inline[..new_len].copy_from_slice(&self.spill[..new_len]);
                self.spill.clear();
            } else {
                self.spill.truncate(new_len);
            }
        }
        self.len = new_len;
    }
}

struct InlineOwned<T, const N: usize> {
    inline: [Option<T>; N],
    len: usize,
    spill: Vec<Option<T>>,
}

impl<T, const N: usize> Default for InlineOwned<T, N> {
    fn default() -> Self {
        Self { inline: std::array::from_fn(|_| None), len: 0, spill: Vec::new() }
    }
}

impl<T, const N: usize> InlineOwned<T, N> {
    #[inline]
    fn clear(&mut self) {
        let in_n = self.len.min(N);
        for slot in &mut self.inline[..in_n] {
            *slot = None;
        }
        self.spill.clear();
        self.len = 0;
    }

    #[inline]
    fn push(&mut self, value: Option<T>) {
        if self.len < N {
            self.inline[self.len] = value;
            self.len += 1;
        } else {
            if self.len == N {
                self.spill.clear();
                for slot in &mut self.inline[..N] {
                    self.spill.push(slot.take());
                }
            }
            self.spill.push(value);
            self.len += 1;
        }
    }

    #[inline]
    fn get(&self, index: usize) -> Option<&T> {
        if index >= self.len {
            return None;
        }
        if self.len <= N {
            self.inline[index].as_ref()
        } else {
            self.spill[index].as_ref()
        }
    }
}

#[derive(Default)]
struct PendingDrawRecord {
    vb_start: Option<u32>,
    vb_views: InlineList<VertexBufferView, 8>,
    index_buffer: Option<Option<IndexBufferView>>,
}

impl PendingDrawRecord {
    #[inline]
    fn is_empty(&self) -> bool {
        self.vb_start.is_none() && self.index_buffer.is_none()
    }

    fn clear(&mut self) {
        self.vb_start = None;
        self.vb_views.clear();
        self.index_buffer = None;
    }

    fn stage_vertex_buffers(&mut self, start_slot: u32, views: &[VertexBufferView]) {
        self.vb_views.copy_from_slice(views);
        self.vb_start = Some(start_slot);
    }

    fn stage_index_buffer(&mut self, view: Option<IndexBufferView>) {
        self.index_buffer = Some(view);
    }

    fn flush(&mut self, backend: &dyn HostBackend, cmd: CmdListHandle, call: DrawCall) -> bool {
        let vertex_buffers = self.vb_start.map(|start| (start, self.vb_views.as_slice()));
        let record = DrawRecord { vertex_buffers, index_buffer: self.index_buffer, call };
        if record.is_empty() {
            self.clear();
            return true;
        }
        let _t_rd = DumpTimer::start(&DUMP_RECORD_DRAW_NS);
        let ok = backend.cmd_record_draw(cmd, &record);
        self.clear();
        ok
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Backing {
    Shadow { ptr: usize, generation: u64 },
    #[default]
    Unresolved,
}

#[derive(Clone, PartialEq, Eq, Debug, Default)]
struct ResolveKey {
    opened: u64,
    memo_gen: u64,
    vbs: InlineList<(u64, u32, u32), 8>,
    ib: Option<(u64, u32, u32)>,
    backing: InlineList<Backing, 9>,
}

#[derive(Clone, Copy, Debug, Default)]
struct ResolvedShadowMeta {
    address: u64,
    size: u32,
    fed: bool,
}

#[derive(Default)]
struct ResolvedInputs {
    key: ResolveKey,
    vb_views: InlineList<VertexBufferView, 8>,
    ib_view: Option<IndexBufferView>,
    vb_backing_len: usize,
    vb_valid: bool,
    ib_valid: bool,
    vb_shadow_meta: InlineList<ResolvedShadowMeta, 8>,
    vb_shadows: InlineOwned<std::sync::Arc<crate::shadow::Shadow>, 8>,
    vb_refreshed_backings: InlineList<Backing, 8>,
    ib_shadow_meta: Option<ResolvedShadowMeta>,
    ib_shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
    ib_refreshed_backing: Option<Backing>,
}

impl ResolvedInputs {
    fn invalidate(&mut self) {
        self.vb_valid = false;
        self.ib_valid = false;
        self.key.vbs.clear();
        self.key.ib = None;
        self.key.backing.clear();
        self.vb_views.clear();
        self.ib_view = None;
        self.vb_backing_len = 0;
        self.vb_shadow_meta.clear();
        self.vb_shadows.clear();
        self.vb_refreshed_backings.clear();
        self.ib_shadow_meta = None;
        self.ib_shadow = None;
        self.ib_refreshed_backing = None;
    }

    fn invalidate_ib(&mut self) {
        self.ib_valid = false;
        self.key.ib = None;
        self.ib_view = None;
        self.ib_shadow_meta = None;
        self.ib_shadow = None;
        if self.key.backing.len() > self.vb_backing_len {
            self.key.backing.truncate(self.vb_backing_len);
        }
    }

    fn ib_backing(&self) -> Option<Backing> {
        if self.key.ib.is_some() && self.key.backing.len() > self.vb_backing_len {
            Some(self.key.backing.as_slice()[self.vb_backing_len])
        } else {
            None
        }
    }
}

#[derive(Default)]
struct EmittedInputs {
    vb_list_id: u64,
    vb_views: InlineList<VertexBufferView, 8>,
    ib_list_id: u64,
    ib_view: Option<IndexBufferView>,
}

impl EmittedInputs {
    fn clear(&mut self) {
        self.vb_list_id = 0;
        self.vb_views.clear();
        self.ib_list_id = 0;
        self.ib_view = None;
    }
}

#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    Table(u64),
    Constants(Vec<u32>),
    View(u64, u64),
}

const LINUX_MEMO_SLOTS: usize = 64;

#[derive(Default)]
struct LinuxMemo {
    slots: Vec<Option<(u64, u64, std::sync::Arc<crate::shadow::Shadow>)>>,
    filled: usize,
    seq: u64,
    frame: u64,
    generation: u64,
}

impl LinuxMemo {
    fn clear(&mut self) {
        if self.filled > 0 {
            self.slots.iter_mut().for_each(|s| *s = None);
            self.filled = 0;
            self.generation = self.generation.wrapping_add(1);
        }
    }

    #[inline]
    fn generation(&self) -> u64 {
        self.generation
    }

    fn sync(&mut self, seq: u64, frame: u64) {
        if seq != self.seq || frame != self.frame {
            self.clear();
            self.seq = seq;
            self.frame = frame;
        }
    }

    #[inline]
    fn slot_index(address: u64, len: u64) -> usize {
        let h = (address ^ (address >> 17) ^ len.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h >> 58) as usize) % LINUX_MEMO_SLOTS
    }

    fn peek(&self, address: u64, len: u64) -> Option<&std::sync::Arc<crate::shadow::Shadow>> {
        if let Some(fed) = crate::heapfeed::copy_holding(address, len) {
            return Some(fed);
        }
        if self.slots.is_empty() {
            return None;
        }
        let i = Self::slot_index(address, len);
        match &self.slots[i] {
            Some((a, l, shadow)) if *a == address && *l == len => Some(shadow),
            _ => None,
        }
    }

    fn find(&mut self, address: u64, len: u64) -> Option<&std::sync::Arc<crate::shadow::Shadow>> {
        if let Some(fed) = crate::heapfeed::copy_holding(address, len) {
            return Some(fed);
        }
        let seq = crate::descriptor::stage::seq();
        let frame = crate::frame::current();
        self.sync(seq, frame);
        if self.slots.is_empty() {
            self.slots.resize_with(LINUX_MEMO_SLOTS, || None);
        }
        let i = Self::slot_index(address, len);
        if !matches!(&self.slots[i], Some((a, l, _)) if *a == address && *l == len) {
            let found = crate::shadow::find(address, len)?;
            if self.slots[i].is_none() {
                self.filled += 1;
            }
            self.slots[i] = Some((address, len, found));
            self.generation = self.generation.wrapping_add(1);
        } else if let Some((_, _, shadow)) = &self.slots[i] {
            shadow.used_again();
        }
        self.slots[i].as_ref().map(|(_, _, shadow)| shadow)
    }
}

fn dynamic_heap_access(used: &[vesuvite_shader::UsedResource]) -> Option<vesuvite_gpu_abi::DynamicHeapAccess> {
    let m = vesuvite_shader::FssmDynamicHeapAccess::from_used_slice(used)?;
    Some(vesuvite_gpu_abi::DynamicHeapAccess::from_parts(m.to_flags(), m.dynamic_table_mask))
}

/// How a bind decides whether a stage needs the per-list heap buffer refresh (`VSV_FSSM_HEAP_REFRESH`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum HeapRefreshMode {
    /// Narrow by FSSM metadata when it is known, else the translator's shifts/strides rule.
    Fssm,
    /// Refresh for every stage, whatever the metadata says (`VSV_FSSM_HEAP_REFRESH=always`).
    Always,
}

impl HeapRefreshMode {
    fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some(v) if v.eq_ignore_ascii_case("always") => Self::Always,
            _ => Self::Fssm,
        }
    }
}

fn heap_refresh_mode() -> HeapRefreshMode {
    static MODE: OnceLock<HeapRefreshMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("VSV_FSSM_HEAP_REFRESH").ok();
        let mode = HeapRefreshMode::parse(raw.as_deref());
        match (mode, raw) {
            (HeapRefreshMode::Always, _) => {
                tracing::info!("VSV_FSSM_HEAP_REFRESH=always: every stage refreshes heap buffers per list")
            }
            (HeapRefreshMode::Fssm, Some(v)) => {
                tracing::warn!(value = %v, "VSV_FSSM_HEAP_REFRESH: unknown value, expected \"always\"")
            }
            (HeapRefreshMode::Fssm, None) => {}
        }
        mode
    })
}

/// Decides (needs_heap_buffers, heap_buffer_stores) for one stage; only known, unreplaced FSSM metadata may narrow below the translator's shifts/strides rule.
///
/// The one thing the title's metadata tells of a replaced stage is that it stores to no buffer it picks by index: a replacement writes only where the console's program does (`shaders/replace/README.md`), and reaches the buffers it writes through the table lists, whose views are declared by themselves.
fn stage_heap_buffer_needs(
    mode: HeapRefreshMode,
    root_srvs: &[u8],
    used: &[vesuvite_shader::UsedResource],
    lists: bool,
    stores: bool,
    replaced: bool,
) -> (bool, bool) {
    if mode == HeapRefreshMode::Always {
        return (true, stores);
    }
    let has_strides = root_srvs.contains(&vesuvite_shader::emit::SLOT_STRIDES);
    let has_shifts = root_srvs.contains(&vesuvite_shader::emit::SLOT_SHIFTS);
    let known = dynamic_heap_access(used).filter(|acc| acc.known);
    let picks_to_store = |acc: &vesuvite_gpu_abi::DynamicHeapAccess| acc.uav_any || (!lists && acc.dynamic_table_uav);
    let Some(acc) = known.filter(|_| !replaced) else {
        let conservative = has_strides || has_shifts;
        return (conservative, conservative && stores && known.is_none_or(|acc| picks_to_store(&acc)));
    };
    let direct_read = acc.read_buffer || acc.uav_any || has_strides;
    let unlisted_dyn_read = !lists && acc.dynamic_table_read;
    (direct_read || unlisted_dyn_read, stores && picks_to_store(&acc))
}

#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    heaps: [usize; 2],
    graphics_roots: Vec<Root>,
    compute_roots: Vec<Root>,
    vertex_buffers: Vec<Option<VertexView>>,
    index_buffer: Option<IndexView>,
    targets: Vec<crate::descriptor::TargetRef>,
    depth: crate::descriptor::TargetRef,
    target_views: Vec<(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::RtvDesc)>,
    depth_view: Option<(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::DsvDesc)>,
    target_resources: Vec<usize>,
    depth_resource: usize,
    depth_state: u32,
    /// The bound depth texture and its twin, if its stencil may be in either ([`crate::resource::stencil_home`]).
    depth_twin: Option<crate::resource::TrackedStencil>,
    /// The list, its [`HostList::stencil_gen`] and whether a draw wrote, when the bound stencil was last brought to the depth image.
    stencil_ready: Option<(u64, u64, bool)>,
    /// The list told that its draws have `depth_twin` as their target.
    stencil_target_of: Option<u64>,
    targets_noted: bool,
    topology: u32,
    quad_mask: Option<u64>,
    viewports: Vec<Viewport>,
    scissors: Vec<Rect>,
    blend_factor: Option<[f32; 4]>,
    stencil_ref: Option<u32>,
    depth_bounds: Option<(f32, f32)>,
    emitted_blend: Option<[u32; 4]>,
    emitted_stencil: Option<u32>,
    emitted_bounds: Option<(u32, u32)>,
    noted_pipelines: crate::host::FastSet<PipelineId>,
    bound_pipeline: [Option<PipelineId>; 2],
    /// By record that the list refreshed ([`State::refresh_view`]): whether that is enough for a stage that stores, too.
    seen_refresh: crate::host::FastMap<u64, bool>,
    seen_refresh_list_id: u64,
    seen_refresh_seq: u64,
    bda_local: BdaLocal,
    /// By root slot: the table, what describes it, and of a filled one what its layout said then.
    table_described: [Vec<(u64, crate::tablefill::Described, u32)>; 2],
    memo: LinuxMemo,
    vb_bound: Option<(u64, u64, u64, u64)>,
    ib_bound: Option<(u64, u64, u64, u64)>,
    vb_shadows: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    ib_shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
    resolved_inputs: ResolvedInputs,
    emitted_inputs: EmittedInputs,
    pending: PendingDrawRecord,
    cmd_sigs: Vec<((u32, u32), vesuvite_gpu_abi::CmdSigHandle)>,
    records: records::Records,
}

impl Drop for State {
    fn drop(&mut self) {
        self.tables_done();
    }
}

impl State {
    pub(crate) fn current_pipeline(&self) -> usize {
        self.pipeline
    }

}

mod state;
#[allow(unused_imports)]
pub use state::*;

mod words;
#[allow(unused_imports)]
pub use words::*;

mod refresh;
#[allow(unused_imports)]
pub use refresh::*;

mod tables;
#[allow(unused_imports)]
pub use tables::*;

mod bind;
mod order;
#[cfg(test)]
mod order_tests;
mod pair_key;
#[allow(unused_imports)]
pub use bind::*;

mod prepare;
#[allow(unused_imports)]
pub use prepare::*;
mod records;
pub(crate) use records::{OfPipeline, compare_picked};
pub(crate) use records::report as records_report;
#[cfg(test)]
pub(crate) use records::live_tests::binds_root_view;

mod draw;
#[allow(unused_imports)]
pub use draw::*;

mod depth;
#[allow(unused_imports)]
pub use depth::*;

mod globals;
#[allow(unused_imports)]
pub(super) use globals::*;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod mixed_stage_tests;

#[cfg(test)]
mod list_memory_tests;

#[cfg(test)]
mod fed_heap_tests;
#[cfg(test)]
mod alias_pool_tests;
#[cfg(test)]
mod buffer_area_tests;
#[cfg(test)]
mod title_list_tests;
#[cfg(test)]
mod named_copies_tests;
#[cfg(test)]
mod pieces_tests;
#[cfg(test)]
mod packet_check_tests;
#[cfg(test)]
mod released_handle_tests;
#[cfg(test)]
mod left_address_tests;

#[cfg(test)]
mod drop_reason_tests;

#[cfg(test)]
mod handover_tests;
#[cfg(test)]
mod held_release_tests;
#[cfg(test)]
mod quad_mask_tests;

#[cfg(test)]
mod arena_tests {
    use vesuvite_core::faults::FaultKind;
    use vesuvite_gpu_abi::{BufferId};

    use super::{
        ARENA_CBV_STAGING_OOM, ARENA_CREATE_FAILED, ARENA_DESTINATION_MISSING,
        ArenaOom, ArenaSite,
        BDA_CHUNK_BYTES, BDA_LOCAL_BYTES, BdaChunk, BdaChunks, BdaLocal, arena_oom,
    };
    use crate::host::{HostList, OwnedBuffer};
    use crate::reclaim::QueueSlot;

    fn chunk(n: u32, len: usize) -> BdaChunk {
        let buf = OwnedBuffer::new(BufferId::from_parts(n, 1));
        BdaChunk { buf, ptr: std::ptr::null_mut(), gpu: u64::from(n) << 32, len, used: len, on_card: true }
    }

    fn turned(chunks: &mut BdaChunks, len: usize, submitted: [u64; 3], completed: [u64; 3]) -> Option<u32> {
        let got = chunks.turn(len, submitted, completed)?;
        assert_eq!(got.used, 0, "a chunk goes again from its start");
        let index = got.buf.id().index();
        chunks.current = Some(got);
        Some(index)
    }

    #[test]
    fn a_filled_chunk_waits_for_every_queue_slot_of_its_ticket() {
        for behind in [[4, 2, 7], [5, 1, 7], [5, 2, 6]] {
            let mut chunks = BdaChunks::new(chunk(1, BDA_CHUNK_BYTES));
            assert_eq!(turned(&mut chunks, 16, [5, 2, 7], behind), None, "a slot behind at {behind:?}");
            chunks.current = Some(chunk(2, BDA_CHUNK_BYTES));
            assert_eq!(turned(&mut chunks, 16, [6, 3, 8], [5, 2, 7]), Some(1));
        }
    }

    #[test]
    fn a_list_holding_a_chunk_keeps_it_past_its_ticket() {
        let mut chunks = BdaChunks::new(chunk(1, BDA_CHUNK_BYTES));
        let held = chunks.current.as_ref().map(|c| c.buf.clone());
        assert_eq!(turned(&mut chunks, 16, [1, 0, 0], [1, 0, 0]), None, "an FL=1 flight still holds chunk 1");
        chunks.current = Some(chunk(2, BDA_CHUNK_BYTES));
        drop(held);
        assert_eq!(turned(&mut chunks, 16, [2, 0, 0], [1, 0, 0]), Some(1));
    }

    #[test]
    fn a_chunk_on_the_card_goes_again_before_one_in_ram() {
        let ram = BdaChunk { on_card: false, ..chunk(1, BDA_CHUNK_BYTES) };
        let mut chunks = BdaChunks::new(ram);
        assert_eq!(turned(&mut chunks, 16, [1, 0, 0], [0, 0, 0]), None);
        chunks.current = Some(chunk(2, BDA_CHUNK_BYTES));
        assert_eq!(turned(&mut chunks, 16, [2, 0, 0], [2, 0, 0]), Some(2), "both are free");
        assert_eq!(turned(&mut chunks, 16, [3, 0, 0], [2, 0, 0]), Some(1), "RAM serves while the card's chunk is busy");
    }

    #[test]
    fn fl1_overlap_reuses_a_chunk_only_after_the_frame_that_filled_it_ran() {
        let mut chunks = BdaChunks::new(chunk(1, BDA_CHUNK_BYTES));
        let mut next = 2;
        let mut flights: Vec<OwnedBuffer> = Vec::new();
        for frame in 1..=8u64 {
            let filled = chunks.current.as_ref().map(|c| c.buf.clone()).into_iter();
            flights.extend(filled);
            let submitted = QueueSlot::fold([frame, 0, frame], true);
            let completed = QueueSlot::fold([frame - 1, 0, frame - 1], true);
            if flights.len() > 1 {
                flights.remove(0);
            }
            let in_flight = flights.last().map(OwnedBuffer::id);
            match turned(&mut chunks, 16, submitted, completed) {
                Some(index) => {
                    assert_ne!(Some(BufferId::from_parts(index, 1)), in_flight, "frame {frame} reused its own chunk");
                }
                None => {
                    chunks.current = Some(chunk(next, BDA_CHUNK_BYTES));
                    next += 1;
                }
            }
        }
        assert!(next <= 4, "two chunks alternate once the queues keep up, made {}", next - 1);
    }

    #[test]
    fn a_small_free_chunk_does_not_serve_a_larger_ask() {
        let mut chunks = BdaChunks::new(chunk(1, 1024));
        assert_eq!(turned(&mut chunks, 4096, [0; 3], [0; 3]), None);
        chunks.current = Some(chunk(2, 8192));
        assert_eq!(turned(&mut chunks, 512, [0; 3], [0; 3]), Some(1));
    }

    const BASE: u64 = 0x10_0000;

    /// A fake arena: hands out consecutive bytes of `mem` and records each ask.
    struct Fake {
        mem: Vec<u8>,
        next: usize,
        asks: Vec<usize>,
        fail: bool,
    }

    impl Fake {
        fn new() -> Self {
            Self { mem: vec![0; BDA_LOCAL_BYTES * 4], next: 0, asks: Vec::new(), fail: false }
        }

        fn alloc(&mut self, n: usize) -> Option<(*mut u8, u64)> {
            self.asks.push(n);
            if self.fail {
                return None;
            }
            let off = self.next;
            self.next += n;
            assert!(self.next <= self.mem.len(), "fake arena exhausted");
            Some((unsafe { self.mem.as_mut_ptr().add(off) }, BASE + off as u64))
        }
    }

    fn reserve(local: &mut BdaLocal, fake: &mut Fake, list: u64, bytes: usize) -> Result<(*mut u8, u64), ArenaOom> {
        local.reserve_with(list, bytes, |n| fake.alloc(n))
    }

    #[test]
    fn reserve_takes_one_block_for_the_whole_bind() {
        let mut fake = Fake::new();
        let mut local = BdaLocal::default();
        let a = reserve(&mut local, &mut fake, 7, 200).expect("first bind");
        assert_eq!(fake.asks, [BDA_LOCAL_BYTES], "one local block for the list");
        assert_eq!(a.1, BASE);
        let b = reserve(&mut local, &mut fake, 7, 100).expect("second bind");
        assert_eq!(fake.asks.len(), 1, "the next bind carves the same local block");
        assert_eq!(b.1, BASE + 208, "the bytes before it rounded up to 16");
        let big = BDA_LOCAL_BYTES / 2 + 16;
        reserve(&mut local, &mut fake, 7, big).expect("large bind");
        assert_eq!(fake.asks, [BDA_LOCAL_BYTES, big], "a large bind takes its exact size");
        let d = reserve(&mut local, &mut fake, 7, 16).expect("after the large bind");
        assert_eq!(d.1, BASE + 320, "a dedicated block leaves the local one in place");
        let e = reserve(&mut local, &mut fake, 8, 16).expect("another list");
        assert_eq!(fake.asks.len(), 3, "another list never shares the local block");
        assert_ne!(e.1, BASE + 336);
        reserve(&mut local, &mut fake, 8, 0).expect("an empty bind");
        assert_eq!(fake.asks.len(), 3, "an empty bind asks for nothing");
    }

    #[test]
    fn reserve_chains_a_fresh_block_when_the_local_one_is_short() {
        let mut fake = Fake::new();
        let mut local = BdaLocal::default();
        let half = BDA_LOCAL_BYTES / 2;
        reserve(&mut local, &mut fake, 1, half).expect("half a block is not dedicated");
        reserve(&mut local, &mut fake, 1, half - 16).expect("fits the rest");
        assert_eq!(fake.asks, [BDA_LOCAL_BYTES]);
        let short = reserve(&mut local, &mut fake, 1, 32).expect("chains");
        assert_eq!(fake.asks, [BDA_LOCAL_BYTES, BDA_LOCAL_BYTES], "16 bytes left, a fresh local block");
        assert_eq!(short.1, BASE + BDA_LOCAL_BYTES as u64);
        let tail = reserve(&mut local, &mut fake, 1, 16).expect("from the fresh block");
        assert_eq!(tail.1, BASE + BDA_LOCAL_BYTES as u64 + 32, "the old block's tail is abandoned");
    }

    #[test]
    fn failed_alloc_is_terminal_for_its_list() {
        let mut fake = Fake::new();
        let mut local = BdaLocal::default();
        fake.fail = true;
        assert_eq!(reserve(&mut local, &mut fake, 3, 64).err(), Some(ArenaOom));
        assert!(local.oom);
        fake.fail = false;
        assert_eq!(reserve(&mut local, &mut fake, 3, 64).err(), Some(ArenaOom), "latched for the list");
        assert_eq!(reserve(&mut local, &mut fake, 3, 0).err(), Some(ArenaOom), "even an empty bind");
        assert_eq!(fake.asks.len(), 1, "a latched list never asks the arena again");
        reserve(&mut local, &mut fake, 4, 64).expect("a fresh recording starts unlatched");
        assert!(!local.oom);
        fake.fail = true;
        let big = BDA_LOCAL_BYTES / 2 + 16;
        let failed = reserve(&mut local, &mut fake, 4, big).err();
        assert_eq!(failed, Some(ArenaOom), "a failed dedicated block latches too");
        local.clear();
        assert!(!local.oom, "clear drops the latch");
    }

    #[test]
    fn arena_counters_have_unique_names() {
        let all = [
            &ARENA_CREATE_FAILED,
            &ARENA_CBV_STAGING_OOM,
            &ARENA_DESTINATION_MISSING,
        ];
        let mut names = std::collections::BTreeSet::new();
        for c in all {
            assert_eq!(c.subsystem(), "gpu.arena");
            assert!(names.insert(c.name()), "{}", c.name());
        }
        assert_eq!(ARENA_DESTINATION_MISSING.kind(), FaultKind::Invariant);
        assert_eq!(ArenaSite::CbvStaging.counter().kind(), FaultKind::Fault);
    }

    #[test]
    fn arena_oom_poisons_the_list_and_counts_its_site() {
        let list = HostList::new(vesuvite_gpu_abi::CmdListHandle::from_parts(1301, 1));
        let before = ARENA_CBV_STAGING_OOM.get();
        arena_oom(&list, ArenaSite::CbvStaging);
        assert_eq!(list.fault_with(None), Some(crate::host::RecordFault::ArenaOom));
        assert!(ARENA_CBV_STAGING_OOM.get() > before);
        list.release();
    }
}

#[cfg(test)]
mod drop_report_tests {
    use super::*;
    use crate::list::IndirectRefusal;

    #[test]
    fn every_reason_has_its_own_slot_and_a_unique_name() {
        let mut names = std::collections::BTreeSet::new();
        for (i, why) in DropReason::ALL.iter().enumerate() {
            assert_eq!(*why as usize, i, "{}", why.name());
            assert!(names.insert(why.name()), "{}", why.name());
        }
        assert_eq!(DROPPED.len(), DropReason::ALL.len());
        for (i, why) in DropReason::ALL.iter().enumerate() {
            assert_eq!(DROPPED[i].name(), why.name());
        }
    }

    #[test]
    fn the_line_lists_only_non_zero_reasons() {
        let none = drop_report_line(&[0; DropReason::ALL.len()], &[0; IndirectRefusal::ALL.len()]);
        assert_eq!(none, "dropped=[] indirect_refused=[]");
        let mut dropped = [0; DropReason::ALL.len()];
        dropped[DropReason::DrawPrepare as usize] = 3;
        dropped[DropReason::IndirectBind as usize] = 1;
        let mut refused = [0; IndirectRefusal::ALL.len()];
        refused[IndirectRefusal::MeshX as usize] = 2;
        refused[IndirectRefusal::RootArguments as usize] = 5;
        assert_eq!(
            drop_report_line(&dropped, &refused),
            "dropped=[draw_prepare=3,indirect_bind=1] indirect_refused=[root_arguments=5,mesh_x=2]"
        );
    }

    #[test]
    fn counted_drops_drain_per_reason_and_the_total_matches() {
        let _guard = crate::list::COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ = take_drop_report();
        count_dropped(DropReason::DispatchBind);
        count_dropped(DropReason::DispatchBind);
        assert!(!refuse(DropReason::IndirectCount));
        crate::list::count_indirect_refused(IndirectRefusal::RootArguments);
        assert_eq!(dropped_now(), 3);
        assert_eq!(
            take_drop_report(),
            "dropped=[dispatch_bind=2,indirect_count=1] indirect_refused=[root_arguments=1]"
        );
        assert_eq!(dropped_now(), 0);
        count_dropped(DropReason::MeshPrepare);
        assert_eq!(take_dropped(), 1);
        assert_eq!(take_drop_report(), "dropped=[] indirect_refused=[]");
    }
}

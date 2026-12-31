use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use vesuvite_gpu_abi::parity::{IncompleteReason, ParitySink, Validator};
use vesuvite_gpu_abi::{
    AccelBuildOutcome, AccelStructBuild, AccelStructBuildFlags, AccelStructCopyMode,
    AccelStructHandle, AccelStructInputs, AccelStructLevel, BarrierAccess, BarrierSync,
    BlasGeomSig, BufferId, CmdListHandle, DescHeapHandle, DxgiFormat, GlobalBarrier, MemoryKind,
    MemoryPool, QueueKind, RtInstancesPassDesc, RtTriangleGeometry, RtTrianglesPassDesc,
    blas_geom_sigs, rt_update_compatible,
};

use super::POSITION_COUNTS_AT;
use crate::askwhy::{Ask, Who};
use crate::host::{HostList, OwnedBuffer};
use crate::list::asof::Answers;
use crate::packets::check::at as check;

const POOL_MB: u64 = 512;
const POSITION_COUNTS: u32 = 16;
const COUNTS_DWORDS: u32 = POSITION_COUNTS_AT + POSITION_COUNTS;
const MOST_GEOMETRIES: u32 = 4096;
const MOST_POST_ASKS: u32 = 16;
const ALLOW_UPDATE: u32 = AccelStructBuildFlags::ALLOW_UPDATE.0;
const ALLOW_COMPACTION: u32 = AccelStructBuildFlags::ALLOW_COMPACTION.0;
const PERFORM_UPDATE: u32 = AccelStructBuildFlags::PERFORM_UPDATE.0;

fn trace_ops() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VSV_TRACE_OPS").is_ok_and(|v| v == "1"))
}

fn emit_barrier(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    list: CmdListHandle,
    src_sync: u32,
    src_access: u32,
    dst_sync: u32,
    dst_access: u32,
) {
    let _asker = crate::frameorder::asking("ray tracing build");
    let barrier = GlobalBarrier { sync: [src_sync, dst_sync], access: [src_access, dst_access] };
    backend.cmd_barrier(list, &[barrier], &[], &[]);
}

fn pool_bytes_from(env_val: Option<&str>) -> u64 {
    let mb = env_val
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| (1..4096).contains(&mb))
        .unwrap_or(POOL_MB);
    mb << 20
}

fn pool_bytes() -> u64 {
    pool_bytes_from(std::env::var("VSV_RT_POSITIONS_MB").ok().as_deref())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PositionsPool {
    _buf: BufferId,
    gpu: u64,
    size: u64,
}

impl PositionsPool {
    fn bda(self) -> (u64, u32) {
        (self.gpu, self.size.min(u64::from(u32::MAX)) as u32)
    }
}

fn init_positions_pool(
    need_pool: bool,
    pool_size: impl FnOnce() -> u64,
    alloc: impl FnOnce(u64) -> Option<(BufferId, u64)>,
) -> Option<Option<PositionsPool>> {
    if !need_pool {
        return Some(None);
    }
    let size = pool_size();
    let (buf, gpu) = alloc(size)?;
    Some(Some(PositionsPool { _buf: buf, gpu, size }))
}

struct Ready {
    empty: AccelStructHandle,
    empty_buf: BufferId,
    empty_gpu: u64,
    counts_buf: BufferId,
    counts_gpu: u64,
    counts_ptr: usize,
    positions_pool: Option<PositionsPool>,
}

impl Ready {
    fn pool_resident(&self) -> bool {
        self.positions_pool.is_some()
    }

    fn pool_gpu(&self) -> Option<u64> {
        self.positions_pool.map(|p| p.gpu)
    }

    fn pool_bda(&self) -> Option<(u64, u32)> {
        self.positions_pool.map(PositionsPool::bda)
    }
}

static READY: OnceLock<Option<Ready>> = OnceLock::new();

fn ready() -> Option<&'static Ready> {
    if !crate::bvh::hooked() {
        return None;
    }
    READY
        .get_or_init(|| {
            let r = make_ready();
            if r.is_none() {
                tracing::warn!("host ray tracing: off on HostBackend");
            }
            r
        })
        .as_ref()
}

fn made() -> Option<&'static Ready> {
    READY.get().and_then(Option::as_ref)
}

fn make_ready() -> Option<Ready> {
    let backend = crate::backend::backend()?;
    let caps = backend.capabilities();
    if caps.raytracing_tier < 11 {
        tracing::warn!(tier = caps.raytracing_tier, "host ray tracing: needs tier 1.1");
        return None;
    }
    let need_pool = crate::shader_replace::positions_need_pool(&caps);
    let mut made = Bootstrap { backend, buffers: Vec::new(), empty: None, kept: false };
    let positions_pool = init_positions_pool(need_pool, pool_bytes, |size| {
        let buf = made.buffer(MemoryKind::Card, size, false)?;
        let gpu = backend.buffer_gpu_address(buf);
        backend.set_buffer_debug_name(buf, "host ray tracing: the positions' pool");
        Some((buf, gpu))
    })?;
    if positions_pool.is_none() {
        tracing::info!("host ray tracing: positions pool retired (0 bytes allocated)");
    }

    let counts_bytes = u64::from(COUNTS_DWORDS) * 4;
    let counts_buf = made.buffer(MemoryKind::Shared, counts_bytes, false)?;
    let counts_gpu = backend.buffer_gpu_address(counts_buf);
    let counts_ptr = backend.buffer_mapped_ptr(counts_buf).map_or(0, |ptr| ptr as usize);
    if counts_ptr != 0 {
        unsafe { std::ptr::write_bytes(counts_ptr as *mut u8, 0, counts_bytes as usize) };
    }
    backend.set_buffer_debug_name(counts_buf, "host ray tracing counts");

    let empty_inputs = AccelStructInputs::TopLevel { num_instances: 0, instance_descs_va: 0 };
    let info = backend.rt_prebuild_info(&empty_inputs, 0).ok()?;
    let empty_size = checked_aligned_as_size(info.result_data_max_size)?;
    let scratch_size = info.scratch_data_size.max(256).next_multiple_of(256);
    let empty_buf = made.buffer(MemoryKind::Card, empty_size, true)?;
    let empty = backend.create_accel_struct(AccelStructLevel::TopLevel, empty_buf, 0, empty_size).ok()?;
    made.empty = Some(empty);
    let empty_gpu = backend.accel_struct_gpu_address(empty);
    let scratch_buf = made.buffer(MemoryKind::Card, scratch_size + 256, false)?;
    let scratch_va = backend.buffer_gpu_address(scratch_buf).next_multiple_of(256);
    let Some(host) = crate::host::host() else {
        tracing::warn!("host ray tracing: no host graphics timeline for the empty top level's bootstrap build; off");
        return None;
    };
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).ok()?;
    backend.cmd_build_accel_struct(cmd, empty, None, &empty_inputs, 0, scratch_va, None);
    let line = HostTimeline { host, backend };
    if let Err(error) = bootstrap_on_timeline(&line, cmd, scratch_buf) {
        tracing::warn!(%error, "host ray tracing: the empty top level's bootstrap build was not submitted; off");
        return None;
    }
    made.buffers.retain(|&b| b != scratch_buf);
    made.kept = true;
    *ranges() = positions_pool.map(|p| Pool::new(p.size));

    Some(Ready { empty, empty_buf, empty_gpu, counts_buf, counts_gpu, counts_ptr, positions_pool })
}

/// What [`make_ready`] has made so far, destroyed unless kept.
struct Bootstrap {
    backend: &'static dyn vesuvite_gpu_abi::HostBackend,
    buffers: Vec<BufferId>,
    empty: Option<AccelStructHandle>,
    kept: bool,
}

impl Bootstrap {
    fn buffer(&mut self, kind: MemoryKind, size: u64, accel: bool) -> Option<BufferId> {
        let buf = self.backend.create_buffer(kind, MemoryPool::RayTracing, size, true, accel).ok()?;
        self.buffers.push(buf);
        Some(buf)
    }
}

impl Drop for Bootstrap {
    fn drop(&mut self) {
        if self.kept {
            return;
        }
        if let Some(empty) = self.empty.take() {
            self.backend.destroy_accel_struct(empty);
        }
        for buf in self.buffers.drain(..) {
            self.backend.destroy_buffer(buf);
        }
    }
}

/// What the bootstrap needs of the host graphics timeline; it has no wait, so the bootstrap cannot stall the device.
trait BootTimeline {
    fn submit(&self, cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<u64>;
    fn destroy_cmd(&self, cmd: CmdListHandle);
    fn retire_cmd(&self, cmd: CmdListHandle);
    fn retire_buffer(&self, buf: BufferId);
    fn close(&self, cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()>;
}

struct HostTimeline {
    host: &'static crate::host::Host,
    backend: &'static dyn vesuvite_gpu_abi::HostBackend,
}

/// A bootstrap list the queue has run past: destroyed when the host epoch releases it.
struct SpentList {
    backend: &'static dyn vesuvite_gpu_abi::HostBackend,
    cmd: CmdListHandle,
}

impl Drop for SpentList {
    fn drop(&mut self) {
        self.backend.destroy_cmd_list(self.cmd);
    }
}

impl BootTimeline for HostTimeline {
    fn submit(&self, cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<u64> {
        self.host.submit(QueueKind::Graphics, &[cmd])
    }

    fn destroy_cmd(&self, cmd: CmdListHandle) {
        self.backend.destroy_cmd_list(cmd);
    }

    fn retire_cmd(&self, cmd: CmdListHandle) {
        crate::host::retire(SpentList { backend: self.backend, cmd });
    }

    fn retire_buffer(&self, buf: BufferId) {
        self.host.retire_buffer(buf);
    }

    fn close(&self, cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> {
        self.backend.close_cmd_list(cmd)
    }
}

/// Closes and submits the bootstrap list on the host graphics timeline and returns its value. Every later graphics batch is chained behind it, so no first trace runs before it, and the list and its scratch go back when the epoch has run it, with no wait on the CPU or the device. An `Err` means nothing was submitted and the list is already destroyed; the caller still owns the scratch.
fn bootstrap_on_timeline(line: &impl BootTimeline, cmd: CmdListHandle, scratch: BufferId) -> vesuvite_gpu_abi::BackendResult<u64> {
    if let Err(error) = line.close(cmd) {
        line.destroy_cmd(cmd);
        return Err(error);
    }
    match line.submit(cmd) {
        Ok(value) => {
            line.retire_cmd(cmd);
            line.retire_buffer(scratch);
            Ok(value)
        }
        Err(error) => {
            line.destroy_cmd(cmd);
            Err(error)
        }
    }
}

pub(crate) struct Range {
    at: u64,
    len: u64,
}

impl Drop for Range {
    fn drop(&mut self) {
        if let Some(p) = ranges().as_mut() {
            let retire_at = crate::host::started().saturating_add(1);
            p.retired.push_back((retire_at, self.at, self.len));
        }
    }
}

struct Runs(BTreeMap<u64, u64>);

impl Runs {
    fn new(len: u64) -> Self {
        Self(BTreeMap::from([(0, len)]))
    }

    fn take(&mut self, len: u64) -> Option<u64> {
        let (&at, &free) = self.0.iter().find(|e| *e.1 >= len)?;
        self.0.remove(&at);
        if free > len {
            self.0.insert(at + len, free - len);
        }
        Some(at)
    }

    fn give(&mut self, at: u64, len: u64) {
        let (mut from, mut n) = (at, len);
        if let Some((&before, &l)) = self.0.range(..at).next_back()
            && before + l == at
        {
            self.0.remove(&before);
            from = before;
            n += l;
        }
        if let Some(l) = self.0.remove(&(at + len)) {
            n += l;
        }
        self.0.insert(from, n);
    }
}

struct Pool {
    free: Runs,
    retired: std::collections::VecDeque<(u64, u64, u64)>,
    used: u64,
}

impl Pool {
    fn new(size: u64) -> Self {
        Self { free: Runs::new(size), retired: std::collections::VecDeque::new(), used: 0 }
    }

    fn sweep(&mut self) {
        let done = crate::host::finished();
        while self.retired.front().is_some_and(|&(v, _, _)| v <= done) {
            if let Some((_, at, len)) = self.retired.pop_front() {
                self.free.give(at, len);
                self.used = self.used.saturating_sub(len);
            }
        }
    }
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

fn ranges() -> std::sync::MutexGuard<'static, Option<Pool>> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}

fn allocate_range(len: u64) -> Option<Arc<Range>> {
    let len = len.max(16).next_multiple_of(16);
    let mut p = ranges();
    let p = p.as_mut()?;
    p.sweep();
    let at = p.free.take(len)?;
    p.used += len;
    Some(Arc::new(Range { at, len }))
}

struct PostBuild {
    buf: BufferId,
    data: *const u64,
}

unsafe impl Send for PostBuild {}
unsafe impl Sync for PostBuild {}

impl PostBuild {
    fn zeroed(backend: &dyn vesuvite_gpu_abi::HostBackend, slots: u64) -> Option<Arc<Self>> {
        let buf = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::RayTracing, 8 * slots, false, false).ok()?;
        let Some(ptr) = backend.buffer_mapped_ptr(buf) else {
            backend.destroy_buffer(buf);
            return None;
        };
        unsafe { std::ptr::write_bytes(ptr, 0, (8 * slots) as usize) };
        Some(Arc::new(Self { buf, data: ptr.cast() }))
    }
}

impl Drop for PostBuild {
    fn drop(&mut self) {
        if let Some(h) = crate::host::host() {
            h.retire_buffer(self.buf);
        } else if let Some(backend) = crate::backend::backend() {
            backend.destroy_buffer(self.buf);
        }
    }
}

struct Block {
    buf: OwnedBuffer,
    gpu: u64,
    len: u64,
}

#[derive(Default)]
struct Blocks {
    by_gpu: BTreeMap<u64, Block>,
    title: BTreeSet<u64>,
}

static BLOCKS: Mutex<Blocks> = Mutex::new(Blocks { by_gpu: BTreeMap::new(), title: BTreeSet::new() });

fn blocks() -> std::sync::MutexGuard<'static, Blocks> {
    BLOCKS.lock().unwrap_or_else(|e| e.into_inner())
}

struct AccelOwned {
    handle: AccelStructHandle,
    backing: OwnedBuffer,
    /// A prebuilt structure's range of a slab, given back when the last holder drops it.
    _lease: Option<Arc<slabs::Lease>>,
    /// What the lists sent so far leave in it.
    memory: unrun::Memory,
}

impl Drop for AccelOwned {
    fn drop(&mut self) {
        if let Some(h) = crate::host::host() {
            h.retire_accel_struct(self.handle);
        } else if let Some(backend) = crate::backend::backend() {
            backend.destroy_accel_struct(self.handle);
        }
    }
}

struct Structure {
    owned: Arc<AccelOwned>,
    gpu: u64,
    top: bool,
    flags: u32,
    /// The bytes it needs: its full build's, an update's source's, a copy's.
    size: u64,
    /// The bytes its acceleration structure was made with, at least `size`.
    cap: u64,
    range: Option<Arc<Range>>,
    /// Where the card writes the compacted size of the full build it stands on, kept through its updates.
    post: Option<(Arc<PostBuild>, u32)>,
    /// That compacted size once read (0 before), kept when the list that builds it retires.
    compacted: AtomicU64,
    holds: Vec<Arc<Structure>>,
    blas_sigs: Option<Arc<[BlasGeomSig]>>,
    /// The structure it was updated or copied from.
    made_from: Option<unrun::Source>,
    /// For a bottom level the layer can build again ([`unrun`]).
    recipe: Option<Arc<unrun::Recipe>>,
    life: unrun::Life,
}

impl Structure {
    /// What a packet finds of it: the card address, and where its instances' positions lie in the pool.
    fn told(&self) -> check::What {
        [self.gpu, self.range.as_ref().map_or(u64::MAX, |r| r.at)]
    }

    /// The size a compaction copy recorded now compacts it to: the kept size, else the card's once written; no more than `size`.
    fn compacted_size(&self) -> Option<u64> {
        let mut n = self.compacted.load(Ordering::Acquire);
        if n == 0
            && let Some((pb, slot)) = self.post.as_ref()
        {
            n = unsafe { pb.data.add(*slot as usize).read_volatile() };
            if n != 0 {
                self.compacted.store(n, Ordering::Release);
            }
        }
        (n > 0).then_some(n).and_then(checked_aligned_as_size).filter(|&n| n <= self.size)
    }

    /// The post-build slot and kept compacted size a build carries: its own slot, else an update's source's.
    fn carried(own: Option<(Arc<PostBuild>, u32)>, from: Option<&Structure>) -> (Option<(Arc<PostBuild>, u32)>, u64) {
        match (own, from) {
            (Some(post), _) => (Some(post), 0),
            (None, Some(from)) => (from.post.clone(), from.compacted.load(Ordering::Acquire)),
            (None, None) => (None, 0),
        }
    }
}

/// A structure held by the list that builds it: its compacted size is kept when the list retires.
struct Retiring(Arc<Structure>);

impl Drop for Retiring {
    fn drop(&mut self) {
        let _ = self.0.compacted_size();
    }
}

const CARD_CHUNK_MIN: u64 = 2 << 20;
const CARD_POOL_MAX_BYTES: u64 = 64 << 20;
const UPLOAD_CHUNK_MIN: u64 = 64 << 10;
const UPLOAD_POOL_MAX_BYTES: u64 = 8 << 20;
const TEMP_POOL_MAX_COUNT: usize = 32;

struct PooledBuffer {
    id: BufferId,
    gpu: u64,
    ptr: usize,
    cap: u64,
    upload: bool,
}

struct TempSubPool {
    free: Vec<PooledBuffer>,
    pending: VecDeque<(u64, PooledBuffer)>,
    cached_bytes: u64,
    max_bytes: u64,
    max_count: usize,
}

impl TempSubPool {
    const fn new(max_bytes: u64, max_count: usize) -> Self {
        Self {
            free: Vec::new(),
            pending: VecDeque::new(),
            cached_bytes: 0,
            max_bytes,
            max_count,
        }
    }

    fn push_free_or_retire(&mut self, buf: PooledBuffer, retire: &mut Vec<BufferId>) {
        if self.free.len() + self.pending.len() < self.max_count
            && self.cached_bytes.saturating_add(buf.cap) <= self.max_bytes
        {
            self.cached_bytes += buf.cap;
            self.free.push(buf);
        } else {
            retire.push(buf.id);
        }
    }

    fn sweep(&mut self, done: u64, retire: &mut Vec<BufferId>) {
        while self.pending.front().is_some_and(|&(v, _)| v <= done) {
            if let Some((_, buf)) = self.pending.pop_front() {
                self.cached_bytes = self.cached_bytes.saturating_sub(buf.cap);
                self.push_free_or_retire(buf, retire);
            }
        }
    }

    fn take_free(&mut self, need: u64) -> Option<PooledBuffer> {
        let best = self
            .free
            .iter()
            .enumerate()
            .filter(|(_, b)| b.cap >= need)
            .min_by_key(|(_, b)| b.cap)
            .map(|(i, _)| i)?;
        let buf = self.free.swap_remove(best);
        self.cached_bytes = self.cached_bytes.saturating_sub(buf.cap);
        Some(buf)
    }

    fn release(&mut self, buf: PooledBuffer, tag: u64, done: u64, retire: &mut Vec<BufferId>) {
        if tag <= done {
            self.push_free_or_retire(buf, retire);
        } else if self.free.len() + self.pending.len() < self.max_count
            && self.cached_bytes.saturating_add(buf.cap) <= self.max_bytes
        {
            self.cached_bytes += buf.cap;
            self.pending.push_back((tag, buf));
        } else {
            retire.push(buf.id);
        }
    }
}

struct TempPool {
    card: TempSubPool,
    upload: TempSubPool,
}

static TEMP_POOL: Mutex<TempPool> = Mutex::new(TempPool {
    card: TempSubPool::new(CARD_POOL_MAX_BYTES, TEMP_POOL_MAX_COUNT),
    upload: TempSubPool::new(UPLOAD_POOL_MAX_BYTES, TEMP_POOL_MAX_COUNT),
});

fn retire_buffers(ids: Vec<BufferId>) {
    if ids.is_empty() {
        return;
    }
    if let Some(h) = crate::host::host() {
        for id in ids {
            h.retire_buffer(id);
        }
    } else if let Some(b) = crate::backend::backend() {
        for id in ids {
            b.destroy_buffer(id);
        }
    }
}

fn take_temp_buf(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    need: u64,
    upload: bool,
) -> Option<PooledBuffer> {
    let mut retire = Vec::new();
    let cached = {
        let mut pool = TEMP_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let done = crate::host::finished();
        let sub = if upload { &mut pool.upload } else { &mut pool.card };
        sub.sweep(done, &mut retire);
        sub.take_free(need)
    };
    retire_buffers(retire);
    if let Some(buf) = cached {
        return Some(buf);
    }
    let min_chunk = if upload { UPLOAD_CHUNK_MIN } else { CARD_CHUNK_MIN };
    let alloc_size = if need <= min_chunk {
        min_chunk
    } else {
        need.checked_next_power_of_two().unwrap_or_else(|| need.next_multiple_of(4096))
    };
    let kind = if upload { MemoryKind::Upload } else { MemoryKind::Card };
    let id = backend.create_buffer(kind, MemoryPool::RayTracing, alloc_size, !upload, false).ok()?;
    let ptr = if upload {
        let Some(p) = backend.buffer_mapped_ptr(id) else {
            backend.destroy_buffer(id);
            return None;
        };
        p as usize
    } else {
        0
    };
    let gpu = backend.buffer_gpu_address(id);
    Some(PooledBuffer { id, gpu, ptr, cap: alloc_size, upload })
}

fn return_temp_bufs(bufs: Vec<PooledBuffer>) {
    if bufs.is_empty() {
        return;
    }
    let mut retire = Vec::new();
    {
        let mut pool = TEMP_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let tag = crate::host::started();
        let done = crate::host::finished();
        pool.card.sweep(done, &mut retire);
        pool.upload.sweep(done, &mut retire);
        for buf in bufs {
            let sub = if buf.upload { &mut pool.upload } else { &mut pool.card };
            sub.release(buf, tag, done, &mut retire);
        }
    }
    retire_buffers(retire);
}

struct PooledBufferGuard(Option<PooledBuffer>);

impl PooledBufferGuard {
    fn new(buf: PooledBuffer) -> Self {
        Self(Some(buf))
    }
}

impl Drop for PooledBufferGuard {
    fn drop(&mut self) {
        if let Some(buf) = self.0.take() {
            return_temp_bufs(vec![buf]);
        }
    }
}

struct PooledTempBufs(Vec<PooledBuffer>);

impl Drop for PooledTempBufs {
    fn drop(&mut self) {
        return_temp_bufs(std::mem::take(&mut self.0));
    }
}

struct BatchArena {
    upload: bool,
    active: Option<(PooledBuffer, u64)>,
    used: Vec<PooledBuffer>,
}

impl BatchArena {
    fn new(upload: bool) -> Self {
        Self { upload, active: None, used: Vec::new() }
    }

    fn alloc(
        &mut self,
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        size: u64,
        align: u64,
    ) -> Option<(u64, *mut u8)> {
        let size = size.max(1);
        let align = align.max(1);
        if let Some((ref buf, ref mut cursor)) = self.active {
            let aligned_va = (buf.gpu + *cursor).next_multiple_of(align);
            let off = aligned_va - buf.gpu;
            if off.checked_add(size).is_some_and(|end| end <= buf.cap) {
                *cursor = off + size;
                let ptr = if self.upload {
                    (buf.ptr as *mut u8).wrapping_add(off as usize)
                } else {
                    std::ptr::null_mut()
                };
                return Some((aligned_va, ptr));
            }
        }
        let need = size.checked_add(align)?;
        let buf = take_temp_buf(backend, need, self.upload)?;
        let aligned_va = buf.gpu.next_multiple_of(align);
        let off = aligned_va - buf.gpu;
        if off.checked_add(size).is_none_or(|end| end > buf.cap) {
            return_temp_bufs(vec![buf]);
            return None;
        }
        let ptr = if self.upload {
            (buf.ptr as *mut u8).wrapping_add(off as usize)
        } else {
            std::ptr::null_mut()
        };
        if let Some((prev, _)) = self.active.replace((buf, off + size)) {
            self.used.push(prev);
        }
        Some((aligned_va, ptr))
    }

    fn drain_into(&mut self, out: &mut Vec<PooledBuffer>) {
        if let Some((buf, _)) = self.active.take() {
            out.push(buf);
        }
        out.append(&mut self.used);
    }
}

impl Drop for BatchArena {
    fn drop(&mut self) {
        let mut bufs = Vec::new();
        self.drain_into(&mut bufs);
        return_temp_bufs(bufs);
    }
}

struct BlasTable {
    generation: u64,
    entries: u32,
    _tbl_buf: Option<Arc<PooledBufferGuard>>,
    _cpy_buf: Option<Arc<PooledBufferGuard>>,
    tbl_va: u64,
    cpy_va: u64,
    holds: Vec<Arc<Structure>>,
    title_blas_addrs: Option<Vec<u64>>,
}

impl BlasTable {
    /// The instances that name the bottom level of `row` are left out where a list that has not run yet builds them: its card address becomes 0, that of no instance.
    fn leave_out(&self, row: usize) {
        let Some(rows) = self._tbl_buf.as_ref().and_then(|b| b.0.as_ref()).filter(|b| b.ptr != 0 && row < self.entries as usize) else { return };
        // SAFETY: row `row` of the mapped table ([`blas_table`]), which this holds.
        unsafe { (rows.ptr as *mut u64).add(row * 2 + 1).write_volatile(0) };
    }
}

struct BlasSnapshot {
    generation: u64,
    rows: Vec<(u64, u64, u32)>,
    holds: Vec<Arc<Structure>>,
    title_blas_addrs: Option<Vec<u64>>,
}

struct BlasStoreRef<'a> {
    map: &'a Mutex<BTreeMap<u64, Arc<Structure>>>,
    generation: &'a AtomicU64,
    table: &'a Mutex<Option<Arc<BlasTable>>>,
}

impl<'a> BlasStoreRef<'a> {
    fn global() -> BlasStoreRef<'static> {
        BlasStoreRef { map: &MAP, generation: &BLAS_GEN, table: &BLAS_TABLE }
    }

    // Caller holds `self.map` to preserve MAP -> BLAS_TABLE lock order.
    fn invalidate_locked(&self, _map: &BTreeMap<u64, Arc<Structure>>) -> Option<Arc<BlasTable>> {
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.table.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    fn insert(&self, dest: u64, new_s: Arc<Structure>) -> Option<Arc<Structure>> {
        let new_is_blas = !new_s.top;
        let bottom = new_is_blas.then_some(new_s.gpu);
        let (old_s, evicted) = {
            let mut m = self.map.lock().unwrap_or_else(|e| e.into_inner());
            check::TOPS.changed(dest, new_s.top.then(|| new_s.told()));
            let old_s = m.insert(dest, new_s);
            let old_is_blas = old_s.as_ref().is_some_and(|s| !s.top);
            let evicted = if new_is_blas || old_is_blas { self.invalidate_locked(&m) } else { None };
            (old_s, evicted)
        };
        drop(evicted);
        moves::note_bottom(old_s.as_deref(), bottom);
        old_s
    }

    fn remove(&self, dest: u64) -> Option<Arc<Structure>> {
        let (removed, evicted) = {
            let mut m = self.map.lock().unwrap_or_else(|e| e.into_inner());
            let removed = m.remove(&dest);
            check::TOPS.changed(dest, None);
            let evicted = if removed.as_ref().is_some_and(|s| !s.top) { self.invalidate_locked(&m) } else { None };
            (removed, evicted)
        };
        drop(evicted);
        moves::note_bottom(removed.as_deref(), None);
        removed
    }

    /// Where `s` stands at `dest`, `back` stands from now on, or nothing. Whether that was so.
    fn stands_again(&self, dest: u64, s: &Arc<Structure>, back: Option<Arc<Structure>>) -> bool {
        let gpu = back.as_ref().filter(|b| !b.top).map(|b| b.gpu);
        let (_gone, _evicted) = {
            let mut m = self.map.lock().unwrap_or_else(|e| e.into_inner());
            if !m.get(&dest).is_some_and(|now| Arc::ptr_eq(now, s)) {
                return false;
            }
            check::TOPS.changed(dest, back.as_ref().filter(|b| b.top).map(|b| b.told()));
            let gone = match back {
                Some(back) => m.insert(dest, back),
                None => m.remove(&dest),
            };
            (gone, if !s.top || gpu.is_some() { self.invalidate_locked(&m) } else { None })
        };
        moves::note_bottom(Some(s), gpu);
        true
    }

    /// Removes those of `these` that still stand where they did, under one lock.
    fn remove_these(&self, these: &[(u64, Arc<Structure>)]) -> Vec<(u64, Arc<Structure>)> {
        let (removed, evicted) = {
            let mut m = self.map.lock().unwrap_or_else(|e| e.into_inner());
            let mut removed = Vec::new();
            for (dest, s) in these {
                if m.get(dest).is_some_and(|now| Arc::ptr_eq(now, s)) {
                    removed.extend(m.remove(dest).map(|s| (*dest, s)));
                    check::TOPS.changed(*dest, None);
                }
            }
            let evicted = if removed.iter().any(|(_, s)| !s.top) { self.invalidate_locked(&m) } else { None };
            (removed, evicted)
        };
        drop(evicted);
        removed.iter().for_each(|(_, s)| moves::note_bottom(Some(s), None));
        removed
    }

    fn remove_range(&self, start: u64, end: u64) -> Vec<(u64, Arc<Structure>)> {
        let (removed, evicted) = {
            let mut m = self.map.lock().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<u64> = m.range(start..end).map(|(&k, _)| k).collect();
            let removed: Vec<(u64, Arc<Structure>)> =
                keys.into_iter().filter_map(|k| m.remove(&k).map(|s| (k, s))).collect();
            removed.iter().for_each(|&(k, _)| check::TOPS.changed(k, None));
            let evicted = if removed.iter().any(|(_, s)| !s.top) { self.invalidate_locked(&m) } else { None };
            (removed, evicted)
        };
        drop(evicted);
        for (_, s) in &removed {
            moves::note_bottom(Some(s), None);
        }
        removed
    }

    fn cached(&self, need_addrs: bool) -> Option<Arc<BlasTable>> {
        let generation = self.generation.load(Ordering::Acquire);
        let guard = self.table.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .filter(|c| c.generation == generation && (!need_addrs || c.title_blas_addrs.is_some()))
            .cloned()
    }

    fn capture(&self, capture_addrs: bool) -> BlasSnapshot {
        let (generation, rows, holds) = {
            let m = self.map.lock().unwrap_or_else(|e| e.into_inner());
            let generation = self.generation.load(Ordering::Acquire);
            let (rows, holds) = blas_rows(&m);
            (generation, rows, holds)
        };
        let title_blas_addrs = capture_addrs.then(|| rows.iter().map(|&(k, _, _)| k).collect());
        BlasSnapshot { generation, rows, holds, title_blas_addrs }
    }

    fn publish(&self, candidate: Arc<BlasTable>, need_addrs: bool) -> Arc<BlasTable> {
        let (result, dropped) = {
            let mut guard = self.table.lock().unwrap_or_else(|e| e.into_inner());
            let current = self.generation.load(Ordering::Acquire);
            if current != candidate.generation {
                (candidate, None)
            } else if let Some(existing) = guard.as_ref()
                && existing.generation == candidate.generation
                && (!need_addrs || existing.title_blas_addrs.is_some())
            {
                (existing.clone(), Some(candidate))
            } else {
                let old = guard.replace(candidate.clone());
                (candidate, old)
            }
        };
        drop(dropped);
        result
    }

    fn get_or_build(
        &self,
        capture_addrs: bool,
        build: impl FnOnce(BlasSnapshot) -> Option<BlasTable>,
    ) -> Option<Arc<BlasTable>> {
        if let Some(hit) = self.cached(capture_addrs) {
            return Some(hit);
        }
        let snap = self.capture(capture_addrs);
        let built = Arc::new(build(snap)?);
        Some(self.publish(built, capture_addrs))
    }
}

static MAP: Mutex<BTreeMap<u64, Arc<Structure>>> = Mutex::new(BTreeMap::new());
/// The compacted sizes the title asked its builds for, by the title address it reads each at: a list's copy from there finds the one that stood at its call.
static POST_MAP: Answers<usize, (Arc<PostBuild>, u32)> = Answers::new();
static BLAS_GEN: AtomicU64 = AtomicU64::new(1);
static BLAS_TABLE: Mutex<Option<Arc<BlasTable>>> = Mutex::new(None);
static BUILDS: AtomicU64 = AtomicU64::new(0);
static BLAS_BUILDS: AtomicU64 = AtomicU64::new(0);
static TLAS_BUILDS: AtomicU64 = AtomicU64::new(0);
static LIVE_TLAS_BINDS: AtomicU64 = AtomicU64::new(0);
static COPIES: AtomicU64 = AtomicU64::new(0);
static AS_REUSED: AtomicU64 = AtomicU64::new(0);
static AS_PLACED: AtomicU64 = AtomicU64::new(0);
static AS_UNPLACED: AtomicU64 = AtomicU64::new(0);
static AS_MISPLACED: AtomicU64 = AtomicU64::new(0);
static AS_LARGER: AtomicU64 = AtomicU64::new(0);
static AS_REHOMED: AtomicU64 = AtomicU64::new(0);
static PREBUILT_PLACED: AtomicU64 = AtomicU64::new(0);
static PREBUILT_IN_PLACE: AtomicU64 = AtomicU64::new(0);
static PREBUILT_FAILED: AtomicU64 = AtomicU64::new(0);
static TLAS_REFUSED: AtomicU64 = AtomicU64::new(0);
static AS_BUILD_SKIPS: AtomicU64 = AtomicU64::new(0);
static UPDATES_WITHOUT: AtomicU64 = AtomicU64::new(0);
static COMPACT_DOWNGRADES: AtomicU64 = AtomicU64::new(0);
static COMPACT_UNFLAGGED: AtomicU64 = AtomicU64::new(0);
static REFUSALS: [AtomicU64; Reason::COUNT] = [const { AtomicU64::new(0) }; Reason::COUNT];
static EMPTY_BINDS: [AtomicU64; EmptyBind::COUNT] = [const { AtomicU64::new(0) }; EmptyBind::COUNT];
static POOL_FAILURES: AtomicU64 = AtomicU64::new(0);
static MISALIGNED_GEOMETRIES: AtomicU64 = AtomicU64::new(0);
static WALKS_BOUND: AtomicU64 = AtomicU64::new(0);
static WALKS_UNBUILT: AtomicU64 = AtomicU64::new(0);
static FORGOTTEN_BLAS: [AtomicU64; ForgetCause::COUNT] = [const { AtomicU64::new(0) }; ForgetCause::COUNT];
static FORGOTTEN_TLAS: [AtomicU64; ForgetCause::COUNT] = [const { AtomicU64::new(0) }; ForgetCause::COUNT];

/// The dword at `index` of a mapped counts buffer, as the GPU last made it visible.
fn counts_dword(base: usize, index: u32) -> Option<u32> {
    (base != 0 && index < COUNTS_DWORDS).then(|| unsafe { std::ptr::read_volatile((base as *const u32).add(index as usize)) })
}

/// Instances the instance pass found no host structure for, read from the counts buffer the GPU adds to.
fn instance_misses() -> Option<u32> {
    counts_dword(made()?.counts_ptr, vesuvite_shader::emit::sites::RT_COUNTS)
}

/// Counts a positions-pool allocation that failed, so the structure built without its positions is seen.
fn note_pool_failure(what: &str, bytes: u64) {
    let n = POOL_FAILURES.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(failures = n, bytes, pool_mb = pool_bytes() >> 20, "host ray tracing: the positions' pool has no room for the {what}; raise VSV_RT_POSITIONS_MB");
    }
}

/// Counts a bottom-level build refused because one of its inputs breaks the Vulkan alignment rules.
fn note_misaligned(g: &RtTriangleGeometry) {
    let n = MISALIGNED_GEOMETRIES.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            refused = n,
            vb = format_args!("{:#x}", g.vertex_buffer_va),
            ib = format_args!("{:#x}", g.index_buffer_va),
            tf = format_args!("{:#x}", g.transform_va),
            format = g.vertex_format.0,
            "host ray tracing: refused a bottom-level build whose vertices, indices or transform are misaligned"
        );
    }
}

/// Bytes an index of the format takes; 0 for none, the vertices then read in threes.
fn index_size(format: DxgiFormat) -> u32 {
    match format {
        DxgiFormat::R32_UINT => 4,
        DxgiFormat::R16_UINT => 2,
        _ => 0,
    }
}

/// Whether a build may read the geometry in place: vertex data aligned to its component (VUID-03711), indices to their size (03712), the Transform3x4 to 16 bytes (03810).
fn geometry_aligned(g: &RtTriangleGeometry) -> bool {
    let component = component(g.vertex_format.0).unwrap_or(4);
    let index = u64::from(index_size(g.index_format).max(1));
    g.vertex_buffer_va.is_multiple_of(component) && g.index_buffer_va.is_multiple_of(index) && g.transform_va.is_multiple_of(16)
}

/// The 16-byte-aligned address the triangles pass reads from and the byte bias into it.
fn split_bias(va: u64) -> (u64, u32) {
    (va & !15, (va & 15) as u32)
}

/// The triangles pass for one geometry; a geometry with no positions still writes its area's offsets.
fn triangles_pass(g: &RtTriangleGeometry, geometry: u32, geometries: u32, first: u32, out_va: u64) -> RtTrianglesPassDesc {
    let triangles = if g.has_required_buffers() { g.primitive_count() } else { 0 };
    let (vb_va, vbias) = split_bias(g.vertex_buffer_va);
    let (ib_va, ibias) = split_bias(g.index_buffer_va);
    let (tf_va, tbias) = split_bias(g.transform_va);
    RtTrianglesPassDesc {
        triangles,
        first,
        geometry,
        geometries,
        format: g.vertex_format.0,
        stride: g.vertex_stride as u32,
        vertices: g.vertex_count,
        vbias,
        index_size: index_size(g.index_format),
        ibias,
        transform: u32::from(g.transform_va != 0),
        tbias,
        threads: 0,
        vb_va,
        ib_va,
        tf_va,
        out_va,
    }
}

pub(super) fn note_as_build_skip() -> u64 {
    AS_BUILD_SKIPS.fetch_add(1, Ordering::Relaxed) + 1
}

/// Where a build or copy at a title destination goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Placed {
    /// Into the acceleration structure standing there (at a home, the one made in its range).
    Standing,
    /// Into a new one at this offset of the destination's block.
    At(u64),
    /// A prebuilt structure with no home: into a new one in a new range of the layer's slabs, its destination's [`Home`] from then on.
    Leased,
    /// Into a new one of another level in its home's range.
    Remade,
    /// Larger than its home (bytes or triangle positions): into a new one in a new range of the layer's slabs with new positions, its destination's [`Home`] from then on; the old home is retired, so what was recorded with it traces it until the card is done.
    Rehomed,
    /// Refused: the destination is in no block of ours, or the title gave it no range.
    Unplaced,
    /// Refused: the destination's offset in its block is not on 256 bytes.
    Misplaced(u64),
    /// Refused: the host's size is larger than the range the title gave it.
    Larger(u64),
}

/// Where a structure of `need` bytes and level `top` goes: the one standing at its destination (level, bytes made with) when it is of the level and holds it, else a new one where the title's range there (offset in its block, bytes; [`find_block_offset`]) holds it, else refused.
pub(super) fn placement(standing: Option<(bool, u64)>, top: bool, need: u64, range: impl FnOnce() -> Option<(u64, u64)>) -> Placed {
    if standing.is_some_and(|(level, cap)| level == top && cap >= need) {
        return Placed::Standing;
    }
    match range() {
        None | Some((_, 0)) => Placed::Unplaced,
        Some((offset, _)) if !offset.is_multiple_of(256) => Placed::Misplaced(offset),
        Some((_, avail)) if need > avail => Placed::Larger(avail),
        Some((offset, _)) => Placed::At(offset),
    }
}

/// Where a structure of `need` bytes, `positions` bytes of triangle positions and level `top` goes at a destination with a home (its level, its range's bytes, its positions' bytes) or a prebuilt one with none: one that fits its home stays at its address; one larger than its home's range or positions moves to a new home whole; a prebuilt one without a home takes one. None is refused for want of room.
pub(super) fn prebuilt_placement(home: Option<(bool, u64, Option<u64>)>, top: bool, need: u64, positions: u64) -> Placed {
    match home {
        None => Placed::Leased,
        Some((_, len, held)) if need > len || held.is_some_and(|held| positions > held) => Placed::Rehomed,
        Some((level, ..)) if level == top => Placed::Standing,
        Some(_) => Placed::Remade,
    }
}

/// A prebuilt structure's destination's card address and triangle positions while its builds fit them, until the title frees its memory ([`forget`]): the slab range leased for it, the acceleration structure made over all of it, and a bottom level's positions. A refused build ends the structure, not its home, so a top level recorded before a rebuild there and run after it traces the bytes at the address it was given; a build larger than it moves to a new home ([`Placed::Rehomed`]) and the old one waits for the card, so no top level ever reads another's bytes at its address.
struct Home {
    lease: Arc<slabs::Lease>,
    owned: Arc<AccelOwned>,
    gpu: u64,
    top: bool,
    positions: Option<Arc<Range>>,
}

impl Home {
    /// Its level, its range's bytes and its positions' bytes, as [`prebuilt_placement`] asks.
    fn sizes(&self) -> (bool, u64, Option<u64>) {
        (self.top, self.lease.len, self.positions.as_ref().map(|r| r.len))
    }
}

static HOMES: Mutex<BTreeMap<u64, Home>> = Mutex::new(BTreeMap::new());

fn homes() -> std::sync::MutexGuard<'static, BTreeMap<u64, Home>> {
    HOMES.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a build or copy writes at its destination's home ([`place_home`]).
struct Homed {
    owned: Arc<AccelOwned>,
    gpu: u64,
    /// The bytes its acceleration structure was made with: its home's range.
    cap: u64,
    how: Placed,
    /// Its home's triangle positions; `None` for none asked, or none the pool had room for.
    positions: Option<Arc<Range>>,
    /// The home a [`Placed::Rehomed`] build left, for the caller to retire once the card is done with it.
    left: Option<Home>,
}

/// The structure a build or copy of `need` bytes, `positions` bytes of triangle positions (0: none, or a top level) and level `top` writes at `dest`'s home ([`prebuilt_placement`]). A new home's range comes from `lease`, an acceleration structure over all of a range from `make` (handle, address), and a home's positions from `allocate` when it has none. `Err`: what could not be made; the home stays as it was.
#[allow(clippy::too_many_arguments)]
fn place_home(
    homes: &mut BTreeMap<u64, Home>,
    dest: u64,
    top: bool,
    need: u64,
    positions: u64,
    lease: impl FnOnce(u64) -> Option<Arc<slabs::Lease>>,
    make: impl FnOnce(&slabs::Lease) -> Option<(AccelStructHandle, u64)>,
    allocate: impl FnOnce(u64) -> Option<Arc<Range>>,
) -> Result<Homed, Placed> {
    let standing = homes.get(&dest).map(Home::sizes);
    let placed = prebuilt_placement(standing, top, need, positions);
    let over = |lease: &Arc<slabs::Lease>| {
        let (handle, gpu) = make(lease)?;
        Some((Arc::new(AccelOwned { handle, backing: lease.buf.clone(), _lease: Some(lease.clone()), memory: unrun::Memory::default() }), gpu))
    };
    let mut left = None;
    let home = match placed {
        Placed::Standing => homes.get_mut(&dest).ok_or(Placed::Unplaced)?,
        Placed::Remade => {
            let home = homes.get_mut(&dest).ok_or(Placed::Unplaced)?;
            let (owned, gpu) = over(&home.lease).ok_or(Placed::Remade)?;
            *home = Home { lease: home.lease.clone(), owned, gpu, top, positions: None };
            home
        }
        Placed::Leased | Placed::Rehomed => {
            let lease = lease(need).ok_or(placed)?;
            let (owned, gpu) = over(&lease).ok_or(placed)?;
            let fresh = Home { lease, owned, gpu, top, positions: None };
            match homes.entry(dest) {
                std::collections::btree_map::Entry::Occupied(mut e) => {
                    left = Some(e.insert(fresh));
                    e.into_mut()
                }
                std::collections::btree_map::Entry::Vacant(e) => e.insert(fresh),
            }
        }
        why => return Err(why),
    };
    if home.positions.is_none() && positions > 0 {
        home.positions = allocate(positions);
    }
    Ok(Homed { owned: home.owned.clone(), gpu: home.gpu, cap: home.lease.len, how: placed, positions: home.positions.clone(), left })
}

/// The triangle positions' bytes a build of `inputs` needs: each geometry's offset and two counts, and 36 bytes a triangle; 0 for a top level or no triangles.
fn positions_need(inputs: &AccelStructInputs, pool_resident: bool) -> u64 {
    if !pool_resident {
        return 0;
    }
    let AccelStructInputs::BottomLevel { geometries } = inputs else { return 0 };
    let tris: u64 = geometries.iter().map(|g| u64::from(g.primitive_count())).sum();
    if tris > 0 { 4 * (geometries.len() as u64 + 2) + 36 * tris } else { 0 }
}

const AS_ALIGN: u64 = 256;

/// The bytes a structure of the driver's `raw` result size takes: at least one and a whole number of the 256-byte units its address is made on; what a prebuild answers and a build needs.
pub(super) fn checked_aligned_as_size(raw: u64) -> Option<u64> {
    raw.max(AS_ALIGN).checked_next_multiple_of(AS_ALIGN)
}

/// The bytes a build needs: an update's source's (Vulkan takes an update of a compacted structure at its compacted size), else the full build's; `None` when that size has no aligned size.
pub(super) fn build_need(source: Option<u64>, full: u64) -> Option<u64> {
    source.map_or_else(|| checked_aligned_as_size(full), Some)
}

/// The three sizes a prebuild answers the title: the result size the build is placed by ([`build_need`]), the build's scratch (at least 256 when something is built) and the update's scratch; `None` when the result size has no aligned size.
fn prebuild_answer(info: &vesuvite_gpu_abi::AccelStructPrebuildInfo) -> Option<[u64; 3]> {
    let scratch = if info.result_data_max_size > 0 { info.scratch_data_size.max(AS_ALIGN) } else { info.scratch_data_size };
    Some([build_need(None, info.result_data_max_size)?, scratch, info.update_scratch_data_size])
}

/// Counts and says a build or copy refused for want of room at its destination; nothing else is made for it.
pub(super) fn note_unplaced(why: Placed, dest: u64, need: u64, top: bool, what: &str) -> u64 {
    let counter = match why {
        Placed::Unplaced => &AS_UNPLACED,
        Placed::Misplaced(_) => &AS_MISPLACED,
        Placed::Larger(_) => &AS_LARGER,
        Placed::Standing | Placed::At(_) | Placed::Leased | Placed::Remade | Placed::Rehomed => return 0,
    };
    if top {
        TLAS_REFUSED.fetch_add(1, Ordering::Relaxed);
    } else {
        census_ended(dest, match why {
            Placed::Misplaced(_) => Ended::Misplaced,
            Placed::Larger(_) => Ended::Larger,
            _ => Ended::Unplaced,
        });
    }
    let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            dest = format_args!("{dest:#x}"),
            need,
            top,
            ?why,
            refused = n,
            "host ray tracing: {what} has no room at its destination in the title's structure memory; refused"
        );
    }
    n
}

/// A bottom level's triangle positions as [`place`] found them.
enum Positions {
    /// Its home's ([`Homed::positions`]).
    Homed(Option<Arc<Range>>),
    /// No home, or a top level: the caller's to find.
    Unhomed,
}

/// What [`place`] gives a build or copy: the acceleration structure it writes, its address, the bytes it was made with, and a bottom level's positions.
struct Placement {
    owned: Arc<AccelOwned>,
    gpu: u64,
    cap: u64,
    positions: Positions,
}

/// The acceleration structure a build or copy of `need` bytes (and a bottom level's `positions` bytes of triangle positions) writes at `dest`: at its home, or a prebuilt one's new home ([`place_home`]), else in the title's block ([`placement`]); `None` when refused (counted).
#[allow(clippy::too_many_arguments)]
fn place(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    dest: u64,
    top: bool,
    need: u64,
    positions: u64,
    standing: Option<&Arc<Structure>>,
    prebuilt: bool,
    what: &str,
) -> Option<Placement> {
    let level = if top { AccelStructLevel::TopLevel } else { AccelStructLevel::BottomLevel };
    let make = |backing: &OwnedBuffer, offset: u64, size: u64| match backend.create_accel_struct(level, backing.id(), offset, size) {
        Ok(handle) => Some((handle, backend.accel_struct_gpu_address(handle))),
        Err(error) => {
            let skips = note_as_build_skip();
            if skips.is_power_of_two() {
                tracing::warn!(dest = format_args!("{dest:#x}"), need, top, skips, ?error, "host ray tracing: create_accel_struct failed; {what} skipped");
            }
            None
        }
    };
    let homed = {
        let mut homes = homes();
        (prebuilt || homes.contains_key(&dest)).then(|| {
            let lease = |need| {
                let lease = slabs::Lease::take(backend, need);
                if lease.is_none() {
                    let n = PREBUILT_FAILED.fetch_add(1, Ordering::Relaxed) + 1;
                    if n.is_power_of_two() {
                        tracing::warn!(dest = format_args!("{dest:#x}"), need, top, failed = n, "host ray tracing: no slab buffer for a prebuilt structure; {what} skipped");
                    }
                }
                lease
            };
            let allocate = |len| {
                let range = allocate_range(len);
                if range.is_none() {
                    note_pool_failure("triangle positions", len);
                }
                range
            };
            place_home(&mut homes, dest, top, need, positions, lease, |l: &slabs::Lease| make(&l.buf, l.at, l.len), allocate)
        })
    };
    let placed = match homed {
        Some(Ok(homed)) => {
            let counter = match (homed.how, prebuilt) {
                (Placed::Standing, true) => &PREBUILT_IN_PLACE,
                (Placed::Standing, false) => &AS_REUSED,
                (Placed::Rehomed, _) => &AS_REHOMED,
                _ => &PREBUILT_PLACED,
            };
            counter.fetch_add(1, Ordering::Relaxed);
            if let Some(left) = homed.left {
                crate::host::retire(left);
            }
            let positions = if top { Positions::Unhomed } else { Positions::Homed(homed.positions) };
            return Some(Placement { owned: homed.owned, gpu: homed.gpu, cap: homed.cap, positions });
        }
        Some(Err(why)) => why,
        None => {
            let mut backing = None;
            let placed = placement(standing.map(|s| (s.top, s.cap)), top, need, || {
                find_block_offset(dest).map(|(buf, offset, avail)| {
                    backing = Some(buf);
                    (offset, avail)
                })
            });
            match (placed, standing, backing) {
                (Placed::Standing, Some(s), _) => {
                    AS_REUSED.fetch_add(1, Ordering::Relaxed);
                    return Some(Placement { owned: s.owned.clone(), gpu: s.gpu, cap: s.cap, positions: Positions::Unhomed });
                }
                (Placed::At(offset), _, Some(backing)) => {
                    let (handle, gpu) = make(&backing, offset, need)?;
                    AS_PLACED.fetch_add(1, Ordering::Relaxed);
                    let owned = Arc::new(AccelOwned { handle, backing, _lease: None, memory: unrun::Memory::default() });
                    return Some(Placement { owned, gpu, cap: need, positions: Positions::Unhomed });
                }
                (why, ..) => why,
            }
        }
    };
    note_unplaced(placed, dest, need, top, what);
    None
}

/// The size a copy of `src` in `mode` (1: compact) compacts it to, if it does.
fn compacted(src: &Structure, mode: u32) -> Option<u64> {
    if mode == 1 && (src.flags & ALLOW_COMPACTION) != 0 { src.compacted_size() } else { None }
}

/// The bytes a copy of `src` in `mode` (1: compact) needs, with its compacted size when it compacts; a compaction whose size is not known is a full-size clone, counted and said.
fn copy_size(src: &Structure, mode: u32) -> (Option<u64>, u64) {
    let compact = compacted(src, mode);
    if mode == 1 && compact.is_none() {
        if (src.flags & ALLOW_COMPACTION) == 0 {
            COMPACT_UNFLAGGED.fetch_add(1, Ordering::Relaxed);
        } else {
            let downgrades = COMPACT_DOWNGRADES.fetch_add(1, Ordering::Relaxed) + 1;
            if downgrades.is_power_of_two() {
                tracing::warn!(downgrades, size = src.size, "host ray tracing: a compaction copy whose compacted size the card has not written is a full-size clone");
            }
        }
    }
    (compact, compact.unwrap_or(src.size))
}

/// Why a build, copy or prebuild the title asked for was not made; each reason has its own count in the live status.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Reason {
    DestUnreadable,
    HeaderRefused,
    Description,
    Geometries,
    PostAsks,
    Prebuild,
    Placement,
    Scratch,
    InstanceSource,
    InstanceRange,
    BlasTable,
    InstanceOut,
    GeometryInput,
    CopySource,
    BatchLost,
    BackendBuild,
}

impl Reason {
    const COUNT: usize = Reason::BackendBuild as usize + 1;

    /// Counts and says (at powers of two) a refusal at title address `at`; returns the count.
    pub(super) fn note(self, at: u64) -> u64 {
        let n = REFUSALS[self as usize].fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(at = format_args!("{at:#x}"), reason = ?self, refused = n, "host ray tracing: refused what the title asked for");
        }
        n
    }

    pub(super) fn total(self) -> u64 {
        REFUSALS[self as usize].load(Ordering::Relaxed)
    }
}

/// Why a shader-visible top level bound the empty one.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) enum EmptyBind {
    NoTitle,
    Unbuilt,
    NotTop,
}

impl EmptyBind {
    const COUNT: usize = EmptyBind::NotTop as usize + 1;

    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::NoTitle => "NoTitle",
            Self::Unbuilt => "Unbuilt",
            Self::NotTop => "NotTop",
        }
    }

    pub(super) fn note(self) -> u64 {
        EMPTY_BINDS[self as usize].fetch_add(1, Ordering::Relaxed) + 1
    }

    pub(super) fn total(self) -> u64 {
        EMPTY_BINDS[self as usize].load(Ordering::Relaxed)
    }
}

/// The top level standing at `title`, else why the empty one is bound instead.
fn live_top(title: Option<u64>) -> Result<Arc<Structure>, EmptyBind> {
    of_live_top(title, Arc::clone)
}

/// What `take` takes of the top level standing at `title`, under the table's lock: it may be the last to have it a moment later.
fn of_live_top<R>(title: Option<u64>, take: impl FnOnce(&Arc<Structure>) -> R) -> Result<R, EmptyBind> {
    let title = title.ok_or(EmptyBind::NoTitle)?;
    let map = MAP.lock().unwrap_or_else(|e| e.into_inner());
    let found = map.get(&title);
    check::TOPS.looked(title, found.filter(|s| s.top).map(|s| s.told()));
    match found {
        Some(s) if s.top => Ok(take(s)),
        Some(_) => Err(EmptyBind::NotTop),
        None => Err(EmptyBind::Unbuilt),
    }
}

/// The structure at `dest` is refused for `why` (counted) and ends: a failed build never leaves the previous one standing.
fn refuse(dest: u64, why: Reason) -> Option<Arc<Structure>> {
    why.note(dest);
    if why != Reason::Placement {
        census_ended(dest, Ended::Refused(why));
    }
    gone(dest)
}

/// How a bottom level the instances may still name came to end, kept only under `VSV_RT_MISS_CENSUS=1`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ended {
    Forgot(ForgetCause),
    Refused(Reason),
    Unplaced,
    Misplaced,
    Larger,
}

/// Why an instance's bottom level address is not a bottom level the instances' table resolves.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Miss {
    Top,
    Interior,
    Ended(Ended),
    Unknown,
}

const CENSUS_ENDED_MAX: usize = 1 << 16;
const CENSUS_WORST: usize = 8;
const CENSUS_WORST_TRACKED: usize = 1 << 12;
const CENSUS_CHUNK: u64 = 4096;
const INSTANCE_BYTES: u64 = 64;
const INSTANCE_MASK_AT: usize = 51;
const INSTANCE_FLAGS_AT: usize = 55;
const INSTANCE_AS_AT: usize = 56;
const INSTANCE_VALID_FLAGS: u8 = 0x0F;
const INSTANCE_FORCE_OPAQUE: u8 = 0x04;
const INSTANCE_FORCE_NON_OPAQUE: u8 = 0x08;

/// The bottom levels that ended (by title address) and what the instances of the top levels built named that no structure stands at.
#[derive(Default)]
struct Census {
    ended: BTreeMap<u64, Ended>,
    ended_overflow: u64,
    scans: u64,
    instances: u64,
    empty_instances: u64,
    misses: u64,
}

/// One top level's instances, tallied: the empty ones (address 0, which the instances pass skips) apart from the misses.
#[derive(Default, Debug, PartialEq, Eq)]
struct Tally {
    instances: u64,
    empty: u64,
    kinds: BTreeMap<String, u64>,
    worst: BTreeMap<u64, (u64, Miss)>,
    worst_dropped: u64,
}

impl Tally {
    fn misses(&self) -> u64 {
        self.kinds.values().sum()
    }

    /// The most named addresses no structure stands at, as `address:count:kind`.
    fn worst_said(&self) -> String {
        let mut by_count: Vec<(&u64, &(u64, Miss))> = self.worst.iter().collect();
        by_count.sort_by(|a, b| b.1.0.cmp(&a.1.0).then(a.0.cmp(b.0)));
        by_count.iter().take(CENSUS_WORST).map(|(addr, (n, miss))| format!("{addr:#x}:{n}:{miss:?}")).collect::<Vec<_>>().join(" ")
    }
}

impl Census {
    const fn new() -> Self {
        Self { ended: BTreeMap::new(), ended_overflow: 0, scans: 0, instances: 0, empty_instances: 0, misses: 0 }
    }

    fn end(&mut self, addr: u64, why: Ended) {
        if self.ended.len() >= CENSUS_ENDED_MAX && !self.ended.contains_key(&addr) {
            self.ended_overflow += 1;
            return;
        }
        self.ended.insert(addr, why);
    }

    /// `None` when the non-empty `addr` is a bottom level the table resolves, else why it is not.
    fn classify(&self, standing: &BTreeMap<u64, Arc<Structure>>, addr: u64) -> Option<Miss> {
        match standing.get(&addr) {
            Some(s) if s.top => return Some(Miss::Top),
            Some(_) => return None,
            None => {}
        }
        if let Some(why) = self.ended.get(&addr) {
            return Some(Miss::Ended(*why));
        }
        match standing.range(..addr).next_back() {
            Some((&at, s)) if addr - at < s.size.max(1) => Some(Miss::Interior),
            _ => Some(Miss::Unknown),
        }
    }

    /// Adds `addrs` to `into`; no more than [`CENSUS_WORST_TRACKED`] distinct missed addresses are kept, the rest counted in `worst_dropped`.
    fn tally(&self, standing: &BTreeMap<u64, Arc<Structure>>, addrs: impl IntoIterator<Item = u64>, into: &mut Tally) {
        for addr in addrs {
            into.instances += 1;
            if addr == 0 {
                into.empty += 1;
                continue;
            }
            let Some(miss) = self.classify(standing, addr) else { continue };
            *into.kinds.entry(format!("{miss:?}")).or_default() += 1;
            if into.worst.len() >= CENSUS_WORST_TRACKED && !into.worst.contains_key(&addr) {
                into.worst_dropped += 1;
            } else {
                into.worst.entry(addr).or_insert((0, miss)).0 += 1;
            }
        }
    }
}

static CENSUS: Mutex<Census> = Mutex::new(Census::new());

/// Whether `VSV_RT_MISS_CENSUS=1` asks for the instance census.
fn census_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VSV_RT_MISS_CENSUS").is_ok_and(|v| v == "1"))
}

fn census_ended(addr: u64, why: Ended) {
    if census_on() {
        CENSUS.lock().unwrap_or_else(|e| e.into_inner()).end(addr, why);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TlasInstanceObservation {
    CpuObserved([u8; 64]),
    Unreadable,
    GpuProduced,
}

fn read_instance_desc_chunks(h: &Header, mut each: impl FnMut(&[[u8; 64]])) -> bool {
    let mut descs = Vec::new();
    let mut first = 0u64;
    while first < u64::from(h.count) {
        let n = (u64::from(h.count) - first).min(CENSUS_CHUNK);
        descs.resize(n as usize, [0u8; 64]);
        crate::fixed::cpu_reads(h.descs.wrapping_add(first * INSTANCE_BYTES), n * INSTANCE_BYTES);
        if !crate::host::read_into(h.descs.wrapping_add(first * INSTANCE_BYTES) as *const u8, descs.as_flattened_mut()) {
            return false;
        }
        each(&descs);
        first += n;
    }
    true
}

/// Hands `each` the bottom level addresses a top level's instances name, read from the title's memory at most [`CENSUS_CHUNK`] instances at a time; `false` when the memory stops being readable.
fn read_instance_chunks(h: &Header, mut each: impl FnMut(&[u64])) -> bool {
    let mut addrs = Vec::new();
    read_instance_desc_chunks(h, |descs| {
        addrs.clear();
        addrs.extend(descs.iter().map(|i| u64::from_le_bytes(i[INSTANCE_AS_AT..INSTANCE_AS_AT + 8].try_into().unwrap_or_default())));
        each(&addrs);
    })
}

fn validate_tlas_instances(
    records: &[TlasInstanceObservation],
    blas_title_addrs: &[u64],
    sink: &dyn ParitySink,
) {
    validate_tlas_instances_from(0, records, blas_title_addrs, sink);
}

fn validate_tlas_instances_from(
    base: usize,
    records: &[TlasInstanceObservation],
    blas_title_addrs: &[u64],
    sink: &dyn ParitySink,
) {
    for (offset, obs) in records.iter().enumerate() {
        let idx = base + offset;
        match obs {
            TlasInstanceObservation::Unreadable => {
                sink.record_incomplete(Validator::Tlas, IncompleteReason::UnreadableInput, &format!("instance={idx} unreadable"));
            }
            TlasInstanceObservation::GpuProduced => {
                sink.record_incomplete(Validator::Tlas, IncompleteReason::GpuProducedInput, &format!("instance={idx} gpu_produced"));
            }
            TlasInstanceObservation::CpuObserved(raw) => {
                sink.record_witness(Validator::Tlas);
                let blas_addr = u64::from_le_bytes(raw[INSTANCE_AS_AT..INSTANCE_AS_AT + 8].try_into().unwrap_or_default());
                for entry in 0..12usize {
                    let off = entry * 4;
                    let val = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap_or_default());
                    if !val.is_finite() {
                        sink.record_fault(
                            Validator::Tlas,
                            "tlas_non_finite_transform",
                            &format!("source=cpu_observed instance={idx} entry={entry} value={val} blas={blas_addr:#x}"),
                        );
                        break;
                    }
                }
                let mask = raw[INSTANCE_MASK_AT];
                if blas_addr != 0 && mask == 0 {
                    sink.record_fault(
                        Validator::Tlas,
                        "tlas_zero_instance_mask",
                        &format!("source=cpu_observed instance={idx} mask=0 blas={blas_addr:#x}"),
                    );
                }
                let flags = raw[INSTANCE_FLAGS_AT];
                let unknown = flags & !INSTANCE_VALID_FLAGS;
                if unknown != 0 {
                    sink.record_fault(
                        Validator::Tlas,
                        "tlas_unknown_flags",
                        &format!("source=cpu_observed instance={idx} flags={flags:#x} unknown={unknown:#x} blas={blas_addr:#x}"),
                    );
                }
                let force_both = INSTANCE_FORCE_OPAQUE | INSTANCE_FORCE_NON_OPAQUE;
                if (flags & force_both) == force_both {
                    sink.record_fault(
                        Validator::Tlas,
                        "tlas_conflicting_force_flags",
                        &format!("source=cpu_observed instance={idx} flags={flags:#x} blas={blas_addr:#x}"),
                    );
                }
                if blas_addr != 0 && blas_title_addrs.binary_search(&blas_addr).is_err() {
                    sink.record_fault(
                        Validator::Tlas,
                        "tlas_unbuilt_or_missing_blas",
                        &format!("source=cpu_observed instance={idx} blas={blas_addr:#x} table_len={}", blas_title_addrs.len()),
                    );
                }
            }
        }
    }
}

fn shadow_gpu_produced(s: &crate::shadow::Shadow) -> bool {
    let title_bytes = s.writes_stay() || s.uploaded() || s.at_title_address();
    s.writes_pending() || s.only_the_card_has_it() || (s.owned() && !s.at_title_address()) || (title_bytes && s.ever_gpu_written())
}

fn validate_tlas_build_instances(
    list: &HostList,
    h: &Header,
    table: &BlasTable,
    sink: &dyn ParitySink,
) {
    let byte_len = u64::from(h.count) * INSTANCE_BYTES;
    let gpu_produced = list.fill_place(h.descs, byte_len) == crate::host::Placement::Card
        || crate::shadow::find(h.descs, byte_len).is_some_and(|s| shadow_gpu_produced(&s));
    validate_tlas_build_instances_with(gpu_produced, h, table, sink);
}

fn validate_tlas_build_instances_with(
    gpu_produced: bool,
    h: &Header,
    table: &BlasTable,
    sink: &dyn ParitySink,
) {
    if gpu_produced {
        validate_tlas_instances(&[TlasInstanceObservation::GpuProduced], &[], sink);
        return;
    }
    let Some(blas_addrs) = table.title_blas_addrs.as_deref() else {
        validate_tlas_instances(&[TlasInstanceObservation::Unreadable], &[], sink);
        return;
    };
    let mut obs = Vec::new();
    let mut base = 0usize;
    let readable = read_instance_desc_chunks(h, |descs| {
        obs.clear();
        obs.extend(descs.iter().copied().map(TlasInstanceObservation::CpuObserved));
        validate_tlas_instances_from(base, &obs, blas_addrs, sink);
        base += descs.len();
    });
    if !readable {
        validate_tlas_instances_from(base, &[TlasInstanceObservation::Unreadable], blas_addrs, sink);
    }
}

/// Under `VSV_RT_MISS_CENSUS=1`, streams the instances of the top level `h` (whose source range the caller has validated) and says the non-empty bottom level addresses no structure stands at, by why (the first sixteen scans with a miss, then at powers of two); empty instances are counted apart.
fn census_instances(h: &Header) {
    if !census_on() || h.count == 0 {
        return;
    }
    let mut t = Tally::default();
    read_instance_chunks(h, |addrs| {
        let standing = MAP.lock().unwrap_or_else(|e| e.into_inner());
        let census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        census.tally(&standing, addrs.iter().copied(), &mut t);
    });
    let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    census.instances += t.instances;
    census.empty_instances += t.empty;
    let missed = t.misses();
    if missed == 0 {
        return;
    }
    census.misses += missed;
    census.scans += 1;
    if census.scans <= 16 || census.scans.is_power_of_two() {
        tracing::warn!(
            scans_with_misses = census.scans,
            instances = t.instances,
            empty = t.empty,
            declared = h.count,
            missed,
            kinds = ?t.kinds,
            worst = %t.worst_said(),
            worst_dropped = t.worst_dropped,
            ended_tracked = census.ended.len(),
            ended_overflow = census.ended_overflow,
            total_instances = census.instances,
            total_empty_instances = census.empty_instances,
            total_misses = census.misses,
            "host ray tracing: miss census, instances naming no standing bottom level"
        );
    }
}

/// Runs `f` on the title's recording list `list`; a list that is not ours, or has no host list, refuses every `dests` (counted) and returns `None`.
pub(super) fn recorded<R>(
    list: usize,
    dests: &[u64],
    f: impl FnOnce(&HostList, &mut crate::draw::State) -> R,
) -> Option<R> {
    let done = crate::list::with_recording(list as crate::object::This, f);
    if done.is_none() {
        drop(dests.iter().map(|&dest| refuse(dest, Reason::BatchLost)).collect::<Vec<_>>());
    }
    done
}

/// The structure at `dest` ends (a refused build or copy), its [`Home`] kept: the slots that show a top level are remade, a bottom level leaves the instances' table.
fn gone(dest: u64) -> Option<Arc<Structure>> {
    let s = BlasStoreRef::global().remove(dest)?;
    if s.top {
        remake_shown(dest);
    }
    Some(s)
}

/// Why the title memory under structures was given back; each cause has its own count of the bottom and top levels it ended.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) enum ForgetCause {
    Released,
    ArenaFreed,
    BlockFreed,
    Unowned,
}

impl ForgetCause {
    const COUNT: usize = ForgetCause::Unowned as usize + 1;

    fn counter(self, top: bool) -> &'static AtomicU64 {
        if top { &FORGOTTEN_TLAS[self as usize] } else { &FORGOTTEN_BLAS[self as usize] }
    }

    pub(super) fn total(self, top: bool) -> u64 {
        self.counter(top).load(Ordering::Relaxed)
    }

    /// Counts `n` structures ended for this cause and says every cause's totals when the bottom levels' count reaches or passes a power of two.
    fn note(self, top: bool, n: u64) {
        let before = self.counter(top).fetch_add(n, Ordering::Relaxed);
        let total = before.saturating_add(n);
        if !top && crosses_power_of_two(before, total) {
            tracing::info!(
                cause = ?self,
                blas = total,
                released_blas = Self::Released.total(false),
                arena_freed_blas = Self::ArenaFreed.total(false),
                block_freed_blas = Self::BlockFreed.total(false),
                unowned_blas = Self::Unowned.total(false),
                released_tlas = Self::Released.total(true),
                arena_freed_tlas = Self::ArenaFreed.total(true),
                block_freed_tlas = Self::BlockFreed.total(true),
                unowned_tlas = Self::Unowned.total(true),
                "host ray tracing: structures ended with the title memory under them"
            );
        }
    }
}

/// Whether some power of two lies in `(before, after]`: a count that grew by more than one reaches a milestone it jumped over.
fn crosses_power_of_two(before: u64, after: u64) -> bool {
    after.checked_ilog2() > before.checked_ilog2()
}

/// Streamed memory's release ends the structures in `[start, start + len)` ([`forget_for`]).
fn forget(start: u64, len: u64) {
    forget_for(ForgetCause::Released, start, len);
}

/// Every structure in `[start, start + len)` ends with the title memory under it, with its [`Home`] and the compacted-size answers kept there; counted by `cause`.
fn forget_for(cause: ForgetCause, start: u64, len: u64) {
    let end = start.saturating_add(len.max(1));
    let removed = BlasStoreRef::global().remove_range(start, end);
    let unhomed: Vec<Home> = {
        let mut h = homes();
        let keys: Vec<u64> = h.range(start..end).map(|(&k, _)| k).collect();
        keys.into_iter().filter_map(|k| h.remove(&k)).collect()
    };
    drop(unhomed);
    POST_MAP.remove(start as usize..end as usize);
    unrun::unwanted(start, end);
    let tops = removed.iter().filter(|(_, s)| s.top).count() as u64;
    let bottoms = removed.len() as u64 - tops;
    if tops > 0 {
        cause.note(true, tops);
    }
    if bottoms > 0 {
        cause.note(false, bottoms);
    }
    for (addr, _) in removed.iter().filter(|(_, s)| !s.top) {
        census_ended(*addr, Ended::Forgot(cause));
    }
    for (title, _) in removed.iter().filter(|(_, s)| s.top) {
        remake_shown(*title);
    }
}

/// The instances' table a top level recorded now resolves its bottom levels by: (title address, card address, triangle positions' offset or `u32::MAX`), with the structures it names.
fn blas_rows(m: &BTreeMap<u64, Arc<Structure>>) -> (Vec<(u64, u64, u32)>, Vec<Arc<Structure>>) {
    m.iter()
        .filter(|(_, s)| !s.top)
        .map(|(&k, s)| ((k, s.gpu, s.range.as_ref().map_or(u32::MAX, |r| r.at as u32)), s.clone()))
        .unzip()
}

fn blas_table(backend: &'static dyn vesuvite_gpu_abi::HostBackend) -> Option<Arc<BlasTable>> {
    let capture_addrs = crate::backend::parity_enabled();
    BlasStoreRef::global().get_or_build(capture_addrs, |snap| {
        let entries = snap.rows.len() as u32;
        let table_bytes = (snap.rows.len().max(1) * 16) as u64;
        let copies_bytes = (snap.rows.len().max(1) * 4) as u64;
        let tbl_pooled = take_temp_buf(backend, table_bytes, true)?;
        let cpy_pooled = match take_temp_buf(backend, copies_bytes, true) {
            Some(b) => b,
            None => {
                return_temp_bufs(vec![tbl_pooled]);
                return None;
            }
        };
        let tbl_ptr = tbl_pooled.ptr as *mut u8;
        for (idx, &(k, gpu, _)) in snap.rows.iter().enumerate() {
            unsafe {
                tbl_ptr.add(idx * 16).cast::<u64>().write(k);
                tbl_ptr.add(idx * 16 + 8).cast::<u64>().write(gpu);
            }
        }
        let cpy_ptr = cpy_pooled.ptr as *mut u8;
        for (idx, &(_, _, off)) in snap.rows.iter().enumerate() {
            unsafe { cpy_ptr.add(idx * 4).cast::<u32>().write(off) };
        }
        let tbl_va = tbl_pooled.gpu;
        let cpy_va = cpy_pooled.gpu;
        let tbl_buf = Arc::new(PooledBufferGuard::new(tbl_pooled));
        let cpy_buf = Arc::new(PooledBufferGuard::new(cpy_pooled));
        Some(BlasTable {
            generation: snap.generation,
            entries,
            _tbl_buf: Some(tbl_buf),
            _cpy_buf: Some(cpy_buf),
            tbl_va,
            cpy_va,
            holds: snap.holds,
            title_blas_addrs: snap.title_blas_addrs,
        })
    })
}

/// The compacted-size destinations the build at `d` asks for; more than [`MOST_POST_ASKS`] asks, or one the title's memory does not hold, refuse the build.
fn post_asks(d: u64) -> Result<Vec<u64>, Reason> {
    let (Some(n), Some(at)) = (read::<u32>(d + 0x30), read::<u64>(d + 0x38)) else { return Err(Reason::PostAsks) };
    if n > MOST_POST_ASKS {
        return Err(Reason::PostAsks);
    }
    let mut asks = Vec::new();
    for p in 0..u64::from(n) {
        let (Some(dest), Some(kind)) = (read::<u64>(at + p * 16), read::<u32>(at + p * 16 + 8)) else { return Err(Reason::PostAsks) };
        if dest != 0 && kind == 0 {
            asks.push(dest);
        }
    }
    Ok(asks)
}

/// What stands at `title` as a top level changed, or was built again: every slot that shows it is made anew. Expects: the table of structures says so already.
fn remake_shown(title: u64) {
    crate::descriptor::cardrec::changed(crate::descriptor::cardrec::now::Key::Structure(title));
}

fn read<T: Copy + Default>(at: u64) -> Option<T> {
    if at == 0 {
        return None;
    }
    let mut v = T::default();
    let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut v).cast::<u8>(), size_of::<T>()) };
    crate::fixed::cpu_reads(at, size_of::<T>() as u64);
    crate::host::read_into(at as *const u8, bytes).then_some(v)
}

fn component(format: u32) -> Option<u64> {
    match format {
        2 | 6 | 16 | 24 => Some(4),
        10 | 11 | 13 | 34 | 35 | 37 => Some(2),
        28 | 31 | 49 | 51 => Some(1),
        _ => None,
    }
}

fn vertex_bytes(format: u32) -> u64 {
    match format {
        2 => 16,
        6 => 12,
        16 | 10 | 11 | 13 => 8,
        24 | 28 | 31 | 34 | 35 | 37 => 4,
        _ => 2,
    }
}

struct Header {
    top: bool,
    flags: u32,
    count: u32,
    descs: u64,
}

fn header(at: u64) -> Option<Header> {
    let kind: u32 = read(at)?;
    let flags: u32 = read(at + 4)?;
    let count: u32 = read(at + 8)?;
    let layout: u32 = read(at + 12)?;
    let descs: u64 = read(at + 16)?;
    if layout != 0 || kind > 1 {
        return None;
    }
    Some(Header { top: kind == 0, flags: flags & 0x3F, count, descs })
}

/// A geometry description (56 bytes) read once: the host geometry with every address the build sets standing in, and the title's side the build reads.
#[derive(Clone, Debug, PartialEq)]
struct Described {
    geo: RtTriangleGeometry,
    transform: u64,
    ib: u64,
    vb: u64,
    index_format: u32,
    vertex_format: u32,
    stride: u64,
    swap: bool,
}

fn describe_geometry(g: u64, stand_in: u64) -> Option<Described> {
    let kind: u32 = read(g)?;
    if kind != 0 {
        return None;
    }
    let flags: u32 = read(g + 4)?;
    let transform: u64 = read(g + 8)?;
    let index_format: u32 = read(g + 16)?;
    let vertex_format: u32 = read(g + 20)?;
    let indices: u32 = read(g + 24)?;
    let vertices: u32 = read(g + 28)?;
    let ib: u64 = read(g + 32)?;
    let vb: u64 = read(g + 40)?;
    let stride_word: u64 = read(g + 48)?;
    let stride = stride_word & 0x7FFF;
    let align = component(vertex_format)?;
    if vertices > 0 && !stride.is_multiple_of(align) {
        return None;
    }
    let (vf, vs) = if vertex_format == 16 { (DxgiFormat::R32G32B32_FLOAT, 12) } else { (DxgiFormat(vertex_format), stride) };
    let (ifmt, icount) = match index_format {
        0 => (DxgiFormat::UNKNOWN, indices),
        57 | 42 => (DxgiFormat(index_format), indices),
        53 => (DxgiFormat::R16_UINT, indices / 3 * 3),
        _ => return None,
    };
    let geo = RtTriangleGeometry {
        transform_va: if transform != 0 { stand_in } else { 0 },
        index_format: ifmt,
        vertex_format: vf,
        index_count: icount,
        vertex_count: vertices,
        index_buffer_va: if ib != 0 { stand_in } else { 0 },
        vertex_buffer_va: if vertices > 0 { stand_in } else { 0 },
        vertex_stride: vs,
        flags: flags & 3,
    };
    Some(Described { geo, transform, ib, vb, index_format, vertex_format, stride, swap: (stride_word & 0x8000) != 0 })
}

/// The host inputs the title's at `h` describe, every address the build sets standing in as `stand_in`, with the geometries read: what a prebuild answers and what a build is placed by, so the title is told the size of what the host builds. `Err`: why the host does not build it (more than [`MOST_GEOMETRIES`] geometries is refused whole, never clipped).
fn described(h: &Header, stand_in: u64) -> Result<(AccelStructInputs, Vec<Described>), Reason> {
    if h.top {
        let instance_descs_va = if h.count > 0 { stand_in } else { 0 };
        return Ok((AccelStructInputs::TopLevel { num_instances: h.count, instance_descs_va }, Vec::new()));
    }
    if h.count > MOST_GEOMETRIES {
        return Err(Reason::Geometries);
    }
    let descs = (0..u64::from(h.count))
        .map(|i| describe_geometry(h.descs + i * 56, stand_in))
        .collect::<Option<Vec<_>>>()
        .ok_or(Reason::Description)?;
    let geometries = descs.iter().map(|d| d.geo.clone()).collect();
    Ok((AccelStructInputs::BottomLevel { geometries }, descs))
}

pub(crate) fn prebuild(inputs: u64, _stream: u64) -> Option<[u64; 3]> {
    let ready = ready()?;
    let backend = crate::backend::backend()?;
    let sized = header(inputs).ok_or(Reason::HeaderRefused).and_then(|h| {
        let (described_inputs, _) = described(&h, ready.empty_gpu)?;
        let info = backend.rt_prebuild_info(&described_inputs, h.flags & !PERFORM_UPDATE).map_err(|_| Reason::Prebuild)?;
        prebuild_answer(&info).ok_or(Reason::Prebuild)
    });
    match sized {
        Ok(answer) => Some(answer),
        Err(why) => {
            why.note(inputs);
            Some([0; 3])
        }
    }
}

pub(crate) fn block(size: u64, title: impl FnOnce(u64) -> u64) -> u64 {
    if ready().is_none() {
        return title(size);
    }
    let Some(backend) = crate::backend::backend() else {
        return title(size);
    };
    let Some(alloc_size) = checked_aligned_as_size(size) else {
        tracing::warn!(size, "host ray tracing: a structure block too large to align; left to the title");
        return title(size);
    };
    let Some((buf, gpu)) = slabs::structure_buffer(backend, alloc_size, "host ray tracing: structure memory") else {
        let at = title(size);
        if at != 0 {
            blocks().title.insert(at);
        }
        return at;
    };
    blocks().by_gpu.insert(gpu, Block { buf, gpu, len: size });
    gpu
}

/// The title's free of structure memory (`xmem_free_bvh`), on its thread with no lock of ours held.
pub(crate) fn freed(at: u64) -> bool {
    if at == 0 || made().is_none() {
        return true;
    }
    if crate::bvh::in_arena(at) {
        let handed = crate::bvh::handed_out(at);
        if handed != 0 {
            moves::before_free(at, handed);
            forget_for(ForgetCause::ArenaFreed, at, handed);
            return true;
        }
    }
    let removed = {
        let mut b = blocks();
        let block = b.by_gpu.remove(&at);
        if block.is_none() {
            b.title.remove(&at);
        }
        block
    };
    match removed {
        Some(block) => {
            moves::before_free(at, block.len);
            forget_for(ForgetCause::BlockFreed, at, block.len);
            false
        }
        None => {
            moves::before_free(at, 1);
            forget_for(ForgetCause::Unowned, at, 1);
            true
        }
    }
}

mod batch;
#[allow(unused_imports)]
pub use batch::*;

mod hooks;
mod moves;
pub(crate) use moves::take_moves;
#[cfg(test)]
pub(crate) use moves::tests::PostedSize;
mod order;
mod picks;
mod runs;
use runs::*;
mod slabs;
pub(crate) mod unrun;
#[allow(unused_imports)]
pub use hooks::*;

#[cfg(test)]
pub(crate) mod stand;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod bootstrap_tests {
    use std::cell::RefCell;

    use super::*;
    use vesuvite_gpu_abi::{BackendError, BackendResult};

    #[derive(Debug, PartialEq, Eq)]
    enum Call {
        Close,
        Submit,
        DestroyCmd,
        RetireCmd,
        RetireBuffer,
    }

    struct Fake {
        calls: RefCell<Vec<Call>>,
        close: bool,
        submit: Option<u64>,
    }

    impl Fake {
        fn new(close: bool, submit: Option<u64>) -> Self {
            Self { calls: RefCell::new(Vec::new()), close, submit }
        }
    }

    impl BootTimeline for Fake {
        fn submit(&self, _cmd: CmdListHandle) -> BackendResult<u64> {
            self.calls.borrow_mut().push(Call::Submit);
            self.submit.ok_or_else(|| BackendError::DeviceLost("lost".into()))
        }

        fn destroy_cmd(&self, _cmd: CmdListHandle) {
            self.calls.borrow_mut().push(Call::DestroyCmd);
        }

        fn retire_cmd(&self, _cmd: CmdListHandle) {
            self.calls.borrow_mut().push(Call::RetireCmd);
        }

        fn retire_buffer(&self, _buf: BufferId) {
            self.calls.borrow_mut().push(Call::RetireBuffer);
        }

        fn close(&self, _cmd: CmdListHandle) -> BackendResult<()> {
            self.calls.borrow_mut().push(Call::Close);
            if self.close { Ok(()) } else { Err(BackendError::Other("close".into())) }
        }
    }

    fn cmd() -> CmdListHandle {
        CmdListHandle::from_parts(1, 1)
    }

    fn scratch() -> BufferId {
        BufferId::from_parts(2, 1)
    }

    #[test]
    fn a_submitted_bootstrap_returns_its_timeline_value_and_retires_instead_of_destroying() {
        let line = Fake::new(true, Some(7));
        assert_eq!(bootstrap_on_timeline(&line, cmd(), scratch()).ok(), Some(7));
        assert_eq!(*line.calls.borrow(), [Call::Close, Call::Submit, Call::RetireCmd, Call::RetireBuffer]);
    }

    #[test]
    fn a_refused_submit_destroys_the_list_at_once_and_leaves_the_scratch_to_the_caller() {
        let line = Fake::new(true, None);
        assert!(matches!(bootstrap_on_timeline(&line, cmd(), scratch()), Err(BackendError::DeviceLost(_))));
        assert_eq!(*line.calls.borrow(), [Call::Close, Call::Submit, Call::DestroyCmd]);
    }

    #[test]
    fn a_list_that_will_not_close_is_never_submitted() {
        let line = Fake::new(false, Some(1));
        assert!(bootstrap_on_timeline(&line, cmd(), scratch()).is_err());
        assert_eq!(*line.calls.borrow(), [Call::Close, Call::DestroyCmd]);
    }

    #[test]
    fn the_scratch_is_released_only_after_the_submit_took_the_list() {
        let line = Fake::new(true, Some(3));
        let _ = bootstrap_on_timeline(&line, cmd(), scratch());
        let calls = line.calls.borrow();
        let at = |c: &Call| calls.iter().position(|x| x == c);
        assert!(at(&Call::Submit) < at(&Call::RetireBuffer));
        assert!(!calls.contains(&Call::DestroyCmd));
    }
}

use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};

use vesuvite_gpu_abi::{
    BackendError, BufferId, CmdListHandle, HostBackend, MemoryKind, MemoryPool, PipelineId,
    ProbePipeline,
};

use super::super::FastMap;
use super::pairs::{self, Outcome, Reason};
use super::{MicroCaptureHub, RetirementState};

pub(crate) const PROBE_BITSET_BYTES: usize = 65_536;
pub(crate) const PROBE_MAX_SLOT: u32 = (PROBE_BITSET_BYTES as u32 * 8) - 1;
const PROBE_BITSET_WORDS: usize = PROBE_BITSET_BYTES / 4;
const MAX_EMPTY_PROBE_RETRIES: u32 = 2;
/// Probe buffers per side of a pair; a pipeline's buffer address is compiled in, so it keeps its lane.
const PAIR_LANES_PER_SIDE: usize = 4;
/// Lane 0 serves every capture that is not a pair.
const LANES: usize = 1 + 2 * PAIR_LANES_PER_SIDE;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DecodedTouchedSlots {
    pub(crate) slots: Vec<u32>,
    pub(crate) overflowed: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct ProbeBindContext {
    /// Which mesh of the pipeline the slots belong to; 0 when they are kept per pipeline.
    pub(crate) variant: u64,
    pub(crate) op_token: u64,
    pub(crate) session_id: u64,
    pub(crate) pipeline_id: u64,
    pub(crate) pipeline_name: String,
    pub(crate) probe_pipeline: PipelineId,
    pub(crate) probe_buffer: BufferId,
    pub(crate) readback_buffer: BufferId,
    pub(crate) zero_buffer: BufferId,
    pub(crate) title_slot_limit: u32,
    pub(crate) compute: bool,
    pub(crate) static_slots: Arc<[u32]>,
    pub(crate) verify_expected_slots: Option<Arc<[u32]>>,
    /// See [`ProbeBindRequest::empty_is_an_answer`].
    pub(crate) empty_is_an_answer: bool,
}

#[derive(Debug, Clone)]
pub(crate) enum HeapProbeBindDecision {
    RunProbe(ProbeBindContext),
    RunVerifiedSnapshot {
        slots: Arc<[u32]>,
        probe_ctx: ProbeBindContext,
    },
    Skip,
}

#[derive(Debug, Clone)]
pub(crate) struct PendingProbe {
    pub(crate) variant: u64,
    pub(crate) op_token: u64,
    pub(crate) session_id: u64,
    pub(crate) pipeline_id: u64,
    pub(crate) pipeline_name: String,
    pub(crate) buffer: BufferId,
    pub(crate) readback_buffer: BufferId,
    pub(crate) title_slot_limit: u32,
    pub(crate) static_slots: Arc<[u32]>,
    pub(crate) verify_expected_slots: Option<Arc<[u32]>>,
    pub(crate) empty_is_an_answer: bool,
    pub(crate) discarded_before_draw: bool,
}

impl PendingProbe {
    #[cfg(test)]
    pub(crate) fn from_context(ctx: ProbeBindContext) -> Self {
        Self::from_context_with(ctx, false)
    }

    pub(crate) fn from_context_pre_draw(ctx: ProbeBindContext) -> Self {
        Self::from_context_with(ctx, true)
    }

    fn from_context_with(ctx: ProbeBindContext, discarded_before_draw: bool) -> Self {
        Self {
            variant: ctx.variant,
            op_token: ctx.op_token,
            session_id: ctx.session_id,
            pipeline_id: ctx.pipeline_id,
            pipeline_name: ctx.pipeline_name,
            buffer: ctx.probe_buffer,
            readback_buffer: ctx.readback_buffer,
            title_slot_limit: ctx.title_slot_limit,
            static_slots: ctx.static_slots,
            verify_expected_slots: ctx.verify_expected_slots,
            empty_is_an_answer: ctx.empty_is_an_answer,
            discarded_before_draw,
        }
    }
}

#[derive(Clone, Debug)]
struct CachedProbePipeline {
    id: PipelineId,
    lane: usize,
    static_slots: Arc<[u32]>,
}

enum PipelineProbeEntry {
    EmptyRetries { retries: u32 },
    Probing { op_token: u64, session_id: u64, empty_retries: u32 },
    /// Places of the view heap, sorted, each once.
    Probed { slots: Vec<u32> },
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ActiveProbeToken {
    op_token: u64,
    session_id: u64,
    pipeline_id: u64,
}

#[derive(Clone, Copy, Debug)]
struct ProbeBuffers {
    bitset_buf: BufferId,
    bitset_va: u64,
    readback_buf: BufferId,
    zero_buf: BufferId,
}

/// What the retired probes of one submission found.
#[derive(Debug, Default)]
pub(crate) struct ProbeResults {
    /// Saved draws that touched a slot nobody saved, or whose probe could not be read.
    pub(crate) rejected: Vec<u64>,
    /// The exact slots each other saved draw touched, sorted.
    pub(crate) touched: Vec<(u64, Vec<u32>)>,
}

/// A pipeline, and the mesh its slots were learned for (0: any).
type SlotsKey = (u64, u64);

/// A probe pipeline that a thread is making, or could not make.
pub(super) enum ProbeBuild {
    Running,
    Failed,
}

#[derive(Default)]
pub(super) struct ProbeManager {
    session_id: u64,
    entries: FastMap<SlotsKey, PipelineProbeEntry>,
    builds: FastMap<u64, ProbeBuild>,
    /// Builds under way, those of ended sessions included.
    building: usize,
    probe_pipelines: FastMap<u64, CachedProbePipeline>,
    deferred_destroy_pipelines: Vec<PipelineId>,
    active: [Option<ActiveProbeToken>; LANES],
    buffers: [Option<ProbeBuffers>; LANES],
    backend: Option<&'static dyn HostBackend>,
}

impl ProbeManager {
    fn reset_session_if_changed(&mut self, session_id: u64) {
        if self.session_id == session_id {
            return;
        }
        self.session_id = session_id;
        self.entries.clear();
        self.builds.clear();
        self.deferred_destroy_pipelines
            .extend(self.probe_pipelines.drain().map(|(_, cached)| cached.id));
    }

    /// `Ok` once the pipeline is stored, `Err` while it is being made or if it never will be, `None` if nobody asked yet.
    pub(super) fn pair_probe_state(&mut self, session_id: u64, pipeline_id: u64) -> Option<Result<(), Reason>> {
        self.reset_session_if_changed(session_id);
        if self.probe_pipelines.contains_key(&pipeline_id) {
            return Some(Ok(()));
        }
        self.builds.get(&pipeline_id).map(|b| match b {
            ProbeBuild::Running => Err(Reason::ProbePending),
            ProbeBuild::Failed => Err(Reason::ProbeFailed),
        })
    }

    pub(super) fn note_build(&mut self, session_id: u64, pipeline_id: u64, build: ProbeBuild) {
        if self.session_id == session_id {
            self.builds.insert(pipeline_id, build);
        }
    }

    /// `false` if `limit` builds are under way.
    pub(super) fn begin_build(&mut self, pipeline_id: u64, limit: usize) -> bool {
        if self.building >= limit {
            return false;
        }
        self.building += 1;
        self.builds.insert(pipeline_id, ProbeBuild::Running);
        true
    }

    /// Ends a build; one that left no pipeline has failed.
    pub(super) fn end_build(&mut self, session_id: u64, pipeline_id: u64) {
        self.building -= 1;
        if self.session_id == session_id && matches!(self.builds.get(&pipeline_id), Some(ProbeBuild::Running)) {
            self.builds.insert(pipeline_id, ProbeBuild::Failed);
        }
    }

    pub(super) fn next_pair_lane(&mut self, side: usize) -> usize {
        let used = |lane: usize| self.probe_pipelines.values().filter(|p| p.lane == lane).count();
        let lanes = (0..PAIR_LANES_PER_SIDE).map(|n| 1 + side + 2 * n);
        lanes.min_by_key(|&l| (used(l), self.buffers[l].is_some(), l)).unwrap_or(1 + side)
    }

    /// The address of a lane's bitset, made on first use.
    pub(super) fn lane_address<'a>(
        lock: &impl Fn() -> std::sync::MutexGuard<'a, ProbeManager>,
        backend: &'static dyn HostBackend,
        lane: usize,
    ) -> Option<u64> {
        if let Some(bufs) = lock().buffers[lane] {
            return Some(bufs.bitset_va);
        }
        let bufs = allocate_probe_buffers(backend)?;
        let mut mgr = lock();
        mgr.backend = Some(backend);
        if let Some(first) = mgr.buffers[lane] {
            drop(mgr);
            destroy_probe_buffers(backend, bufs);
            return Some(first.bitset_va);
        }
        mgr.buffers[lane] = Some(bufs);
        Some(bufs.bitset_va)
    }

    pub(super) fn store_built(&mut self, session_id: u64, pipeline_id: u64, lane: usize, built: ProbePipeline) {
        if self.session_id != session_id {
            self.deferred_destroy_pipelines.push(built.id);
            return;
        }
        let mut static_slots = built.static_slots;
        static_slots.sort_unstable();
        static_slots.dedup();
        self.builds.remove(&pipeline_id);
        self.probe_pipelines.insert(pipeline_id, CachedProbePipeline { id: built.id, lane, static_slots: Arc::from(static_slots) });
    }

    fn drain_deferred_pipelines(&mut self) -> Vec<PipelineId> {
        std::mem::take(&mut self.deferred_destroy_pipelines)
    }

    fn take_probe_pipeline(&mut self, pipeline_id: u64) -> Option<PipelineId> {
        self.entries.retain(|k, _| k.0 != pipeline_id);
        self.probe_pipelines.remove(&pipeline_id).map(|cached| cached.id)
    }

    fn release_lane(&mut self, op_token: u64) {
        for lane in self.active.iter_mut().filter(|a| a.is_some_and(|a| a.op_token == op_token)) {
            *lane = None;
        }
    }

    fn owns_readback(&self, buffer: BufferId) -> bool {
        self.buffers.iter().flatten().any(|b| b.readback_buf == buffer)
    }

    fn cancel_probe(&mut self, op_token: u64, pipeline_id: u64) {
        self.release_lane(op_token);
        let probing = self.entries.iter().find_map(|(&key, e)| match e {
            PipelineProbeEntry::Probing { op_token: t, empty_retries, .. } if key.0 == pipeline_id && *t == op_token => Some((key, *empty_retries)),
            _ => None,
        });
        if let Some((key, retries)) = probing {
            if retries == 0 {
                self.entries.remove(&key);
            } else {
                self.entries.insert(key, PipelineProbeEntry::EmptyRetries { retries });
            }
        }
        pairs::fail(op_token, Reason::NotSubmitted);
    }

    fn mark_failed(&mut self, op_token: u64, session_id: u64, key: SlotsKey) {
        self.release_lane(op_token);
        if self.session_id == session_id {
            self.entries.insert(key, PipelineProbeEntry::Failed);
        }
        pairs::fail(op_token, Reason::ProbeFailed);
    }

    fn destroy_all(&mut self, backend: &dyn HostBackend) {
        self.entries.clear();
        self.builds.clear();
        self.active = [None; LANES];
        self.session_id = 0;
        for (_, cached) in self.probe_pipelines.drain() {
            backend.destroy_pipeline(cached.id);
        }
        for pid in self.deferred_destroy_pipelines.drain(..) {
            backend.destroy_pipeline(pid);
        }
        for bufs in std::mem::take(&mut self.buffers).into_iter().flatten() {
            destroy_probe_buffers(backend, bufs);
        }
    }
}

fn bit_is_set(words: &[u32], bit: u32) -> bool {
    let idx = (bit / 32) as usize;
    let mask = 1u32 << (bit % 32);
    words.get(idx).is_some_and(|&w| (w & mask) != 0)
}

pub(crate) fn decode_touched_slots(words: &[u32], title_slot_limit: u32) -> DecodedTouchedSlots {
    let overflowed = title_slot_limit > PROBE_MAX_SLOT && bit_is_set(words, PROBE_MAX_SLOT);
    let limit = title_slot_limit.min(PROBE_MAX_SLOT);
    let word_limit = (limit as usize).div_ceil(32);
    let mut slots = Vec::new();
    for (word_idx, &word) in words.iter().take(word_limit).enumerate() {
        let mut w = word;
        if w == 0 {
            continue;
        }
        let base = (word_idx as u32) * 32;
        while w != 0 {
            let slot = base + w.trailing_zeros();
            if slot < limit {
                slots.push(slot);
            }
            w &= w - 1;
        }
    }
    DecodedTouchedSlots { slots, overflowed }
}

/// Adds what another draw touched to the places `slots`, which stay sorted, each once.
pub(super) fn learn(slots: &mut Vec<u32>, touched: impl IntoIterator<Item = u32>) {
    slots.extend(touched);
    slots.sort_unstable();
    slots.dedup();
}

fn merge_static_slots(mut slots: Vec<u32>, static_slots: &[u32], title_slot_limit: u32) -> Vec<u32> {
    learn(&mut slots, static_slots.iter().copied().filter(|&s| s < title_slot_limit));
    slots
}

fn read_probe_bitset(
    backend: &dyn HostBackend,
    buffer: BufferId,
    title_slot_limit: u32,
) -> Option<DecodedTouchedSlots> {
    let ptr = backend.buffer_mapped_ptr(buffer)?;
    fence(Ordering::Acquire);
    if (ptr as usize).is_multiple_of(std::mem::align_of::<u32>()) {
        // SAFETY: probe buffer is PROBE_BITSET_BYTES long and ptr is u32-aligned.
        let words = unsafe { std::slice::from_raw_parts(ptr as *const u32, PROBE_BITSET_WORDS) };
        Some(decode_touched_slots(words, title_slot_limit))
    } else {
        // SAFETY: probe buffer is PROBE_BITSET_BYTES long in coherent host-visible memory.
        let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, PROBE_BITSET_BYTES) };
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Some(decode_touched_slots(&words, title_slot_limit))
    }
}

fn read_probe_bitset_volatile(
    backend: &dyn HostBackend,
    buffer: BufferId,
    title_slot_limit: u32,
) -> Option<DecodedTouchedSlots> {
    let ptr = backend.buffer_mapped_ptr(buffer)?;
    fence(Ordering::Acquire);
    let mut words = vec![0u32; PROBE_BITSET_WORDS];
    if (ptr as usize).is_multiple_of(std::mem::align_of::<u32>()) {
        let src = ptr as *const u32;
        for (i, dst) in words.iter_mut().enumerate() {
            // SAFETY: probe buffer is PROBE_BITSET_BYTES long, aligned, and pinned under BackendOpGuard + probe lock; volatile avoids &[u32] over GPU-writable memory.
            *dst = unsafe { std::ptr::read_volatile(src.add(i)) };
        }
    } else {
        for (i, dst) in words.iter_mut().enumerate() {
            let base = i * 4;
            // SAFETY: probe buffer is PROBE_BITSET_BYTES long and pinned; volatile byte reads avoid &[u8] over concurrently GPU-writable memory.
            let b = unsafe {
                [
                    std::ptr::read_volatile(ptr.add(base)),
                    std::ptr::read_volatile(ptr.add(base + 1)),
                    std::ptr::read_volatile(ptr.add(base + 2)),
                    std::ptr::read_volatile(ptr.add(base + 3)),
                ]
            };
            *dst = u32::from_le_bytes(b);
        }
    }
    Some(decode_touched_slots(&words, title_slot_limit))
}

fn zero_readback_buffer(backend: &dyn HostBackend, buffer: BufferId) {
    if let Some(ptr) = backend.buffer_mapped_ptr(buffer) {
        // SAFETY: readback buffer is PROBE_BITSET_BYTES long, mapped, and exclusively owned while active_probe is held.
        unsafe { std::ptr::write_bytes(ptr, 0, PROBE_BITSET_BYTES) };
    }
}

fn destroy_probe_buffers(backend: &dyn HostBackend, bufs: ProbeBuffers) {
    backend.destroy_buffer(bufs.bitset_buf);
    backend.destroy_buffer(bufs.readback_buf);
    backend.destroy_buffer(bufs.zero_buf);
}

fn allocate_probe_buffers(backend: &dyn HostBackend) -> Option<ProbeBuffers> {
    // Device-local VRAM avoids serialized PCIe atomics across host-visible system RAM (Xid 109).
    let bitset_buf = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Diagnostics, PROBE_BITSET_BYTES as u64, true, false)
        .map_err(|err| tracing::warn!(error = %err, "micro_capture: failed to allocate probe bitset buffer"))
        .ok()?;
    let bitset_va = backend.buffer_gpu_address(bitset_buf);
    if bitset_va == 0 {
        tracing::warn!("micro_capture: probe bitset buffer missing GPU VA");
        backend.destroy_buffer(bitset_buf);
        return None;
    }

    let readback_buf = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::Diagnostics, PROBE_BITSET_BYTES as u64, false, false)
        .map_err(|err| {
            tracing::warn!(error = %err, "micro_capture: failed to allocate probe readback buffer");
            backend.destroy_buffer(bitset_buf);
        })
        .ok()?;
    let Some(readback_ptr) = backend.buffer_mapped_ptr(readback_buf) else {
        tracing::warn!("micro_capture: probe readback buffer is not host mapped");
        backend.destroy_buffer(readback_buf);
        backend.destroy_buffer(bitset_buf);
        return None;
    };
    // SAFETY: readback_ptr points to PROBE_BITSET_BYTES of mapped host-visible memory.
    unsafe { std::ptr::write_bytes(readback_ptr, 0, PROBE_BITSET_BYTES) };

    let zero_buf = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Diagnostics, PROBE_BITSET_BYTES as u64, false, false)
        .map_err(|err| {
            tracing::warn!(error = %err, "micro_capture: failed to allocate probe zero buffer");
            backend.destroy_buffer(readback_buf);
            backend.destroy_buffer(bitset_buf);
        })
        .ok()?;
    let Some(zero_ptr) = backend.buffer_mapped_ptr(zero_buf) else {
        tracing::warn!("micro_capture: probe zero buffer is not host mapped");
        backend.destroy_buffer(zero_buf);
        backend.destroy_buffer(readback_buf);
        backend.destroy_buffer(bitset_buf);
        return None;
    };
    // SAFETY: zero_ptr points to PROBE_BITSET_BYTES of mapped host-visible memory.
    unsafe { std::ptr::write_bytes(zero_ptr, 0, PROBE_BITSET_BYTES) };
    Some(ProbeBuffers { bitset_buf, bitset_va, readback_buf, zero_buf })
}

struct ProbeReserveGuard<'a> {
    hub: &'a MicroCaptureHub,
    op_token: u64,
    pipeline_id: u64,
    armed: bool,
}

impl Drop for ProbeReserveGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.hub.cancel_probe(self.op_token, self.pipeline_id);
        }
    }
}

pub(super) struct ProbeBindRequest<'a> {
    pub(super) list_id: u64,
    pub(super) cmd: CmdListHandle,
    pub(super) pipeline_id: u64,
    pub(super) pipeline_name: &'a str,
    pub(super) title_slot_limit: u32,
    pub(super) compute: bool,
    /// See [`ProbeBindContext::variant`].
    pub(super) variant: u64,
    /// Of a program on records, whose probe marks only what it picks from the view heap: a draw that picks nothing, as its branch was not taken, marks nothing and has run all the same. On slot lists every read marks its slot, so nothing marked is a draw that did not run.
    pub(super) empty_is_an_answer: bool,
}

impl ProbeBindRequest<'_> {
    fn key(&self) -> SlotsKey {
        (self.pipeline_id, self.variant)
    }
}

impl MicroCaptureHub {
    pub(crate) fn reset_probe_session(&self, session_id: u64) {
        self.probe
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset_session_if_changed(session_id);
    }

    pub(crate) fn take_deferred_probe_pipelines(&self) -> Vec<PipelineId> {
        self.probe
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain_deferred_pipelines()
    }

    pub(crate) fn take_probe_pipeline(&self, pipeline_id: u64) -> Option<PipelineId> {
        self.probe.lock().unwrap_or_else(|e| e.into_inner()).take_probe_pipeline(pipeline_id)
    }

    pub(crate) fn cancel_probe(&self, op_token: u64, pipeline_id: u64) {
        self.probe.lock().unwrap_or_else(|e| e.into_inner()).cancel_probe(op_token, pipeline_id);
    }

    pub(crate) fn cancel_probes(&self, probes: &[PendingProbe]) {
        if probes.is_empty() {
            return;
        }
        let mut mgr = self.probe.lock().unwrap_or_else(|e| e.into_inner());
        for p in probes {
            mgr.cancel_probe(p.op_token, p.pipeline_id);
        }
    }

    /// Whether the probes of `pipeline_id` came to nothing for the rest of the session: no draw of it is recorded any more.
    pub(crate) fn probe_given_up(&self, session_id: u64, pipeline_id: u64) -> bool {
        let mgr = self.probe.lock().unwrap_or_else(|e| e.into_inner());
        mgr.session_id == session_id && matches!(mgr.entries.get(&(pipeline_id, 0)), Some(PipelineProbeEntry::Failed))
    }

    fn mark_probe_failed(&self, op_token: u64, session_id: u64, key: SlotsKey) {
        self.probe.lock().unwrap_or_else(|e| e.into_inner()).mark_failed(op_token, session_id, key);
    }

    pub(crate) fn complete_probes(&self, backend: &dyn HostBackend, probes: &[PendingProbe]) -> ProbeResults {
        let mut results = ProbeResults::default();
        for probe in probes {
            let key = (probe.pipeline_id, probe.variant);
            if probe.discarded_before_draw {
                if probe.verify_expected_slots.is_some() {
                    results.rejected.push(probe.op_token);
                }
                self.cancel_probe(probe.op_token, probe.pipeline_id);
                continue;
            }
            let Some(decoded) = read_probe_bitset(backend, probe.readback_buffer, probe.title_slot_limit) else {
                tracing::warn!(
                    pipeline_id = probe.pipeline_id,
                    pipeline = %probe.pipeline_name,
                    "micro_capture: probe readback buffer not mapped"
                );
                if probe.verify_expected_slots.is_some() {
                    results.rejected.push(probe.op_token);
                }
                self.cancel_probe(probe.op_token, probe.pipeline_id);
                continue;
            };
            if decoded.overflowed {
                tracing::warn!(
                    pipeline_id = probe.pipeline_id,
                    pipeline = %probe.pipeline_name,
                    title_slot_limit = probe.title_slot_limit,
                    probe_max_slot = PROBE_MAX_SLOT,
                    "micro_capture: probe bitset overflowed title_slot_limit={} (> {}); failing closed",
                    probe.title_slot_limit,
                    PROBE_MAX_SLOT
                );
                if probe.verify_expected_slots.is_some() {
                    results.rejected.push(probe.op_token);
                }
                let mut mgr = self.probe.lock().unwrap_or_else(|e| e.into_inner());
                if mgr.owns_readback(probe.readback_buffer) {
                    zero_readback_buffer(backend, probe.readback_buffer);
                }
                mgr.mark_failed(probe.op_token, probe.session_id, key);
                continue;
            }

            let actual = merge_static_slots(decoded.slots, &probe.static_slots, probe.title_slot_limit);
            if let Some(expected) = probe.verify_expected_slots.as_deref() {
                let missing_slots = actual.iter().filter(|s| expected.binary_search(s).is_err()).count();
                let mut mgr = self.probe.lock().unwrap_or_else(|e| e.into_inner());
                if mgr.owns_readback(probe.readback_buffer) {
                    zero_readback_buffer(backend, probe.readback_buffer);
                }
                mgr.release_lane(probe.op_token);
                if missing_slots == 0 {
                    tracing::info!(
                        pipeline_id = probe.pipeline_id,
                        pipeline = %probe.pipeline_name,
                        verified_slots = actual.len(),
                        expected_slots = expected.len(),
                        "micro_capture: pass2 probe verified pipeline={} verified_slots={}",
                        probe.pipeline_name,
                        actual.len()
                    );
                    results.touched.push((probe.op_token, actual));
                } else {
                    results.rejected.push(probe.op_token);
                    let mut union_len = 0;
                    if mgr.session_id == probe.session_id
                        && let Some(PipelineProbeEntry::Probed { slots }) = mgr.entries.get_mut(&key)
                    {
                        learn(slots, actual);
                        union_len = slots.len();
                    }
                    tracing::info!(
                        pipeline_id = probe.pipeline_id,
                        pipeline = %probe.pipeline_name,
                        missing_slots,
                        union_slots = union_len,
                        "micro_capture: pass2 probe coverage miss pipeline={} missing_slots={} union_slots={}",
                        probe.pipeline_name,
                        missing_slots,
                        union_len
                    );
                }
                continue;
            }

            let mut mgr = self.probe.lock().unwrap_or_else(|e| e.into_inner());
            if mgr.owns_readback(probe.readback_buffer) {
                zero_readback_buffer(backend, probe.readback_buffer);
            }
            mgr.release_lane(probe.op_token);
            let matching_retries = match mgr.entries.get(&key) {
                Some(PipelineProbeEntry::Probing { op_token, session_id, empty_retries })
                    if *op_token == probe.op_token && *session_id == probe.session_id =>
                {
                    Some(*empty_retries)
                }
                _ => None,
            };
            if mgr.session_id == probe.session_id
                && let Some(empty_retries) = matching_retries
            {
                // One mesh may touch no slot at all; a pipeline that never does was not really run.
                if actual.is_empty() && probe.variant == 0 && !probe.empty_is_an_answer {
                    let next_retries = empty_retries.saturating_add(1);
                    if next_retries <= MAX_EMPTY_PROBE_RETRIES {
                        mgr.entries.insert(
                            key,
                            PipelineProbeEntry::EmptyRetries { retries: next_retries },
                        );
                        tracing::info!(
                            pipeline_id = probe.pipeline_id,
                            pipeline = %probe.pipeline_name,
                            attempt = next_retries,
                            max_retries = MAX_EMPTY_PROBE_RETRIES,
                            "micro_capture: pass1 probe readback empty; scheduling retry"
                        );
                    } else {
                        mgr.entries.insert(key, PipelineProbeEntry::Failed);
                        tracing::warn!(
                            pipeline_id = probe.pipeline_id,
                            pipeline = %probe.pipeline_name,
                            attempts = next_retries,
                            "micro_capture: pass1 probe readback remained empty after retries; marking Failed"
                        );
                    }
                } else {
                    tracing::info!(
                        pipeline_id = probe.pipeline_id,
                        pipeline = %probe.pipeline_name,
                        touched_heap_slots = actual.len(),
                        "micro_capture: probe readback pipeline={} touched_heap_slots={}",
                        probe.pipeline_name,
                        actual.len()
                    );
                    mgr.entries.insert(key, PipelineProbeEntry::Probed { slots: actual });
                    pairs::settle(probe.op_token, Outcome::Learned);
                }
            }
        }
        results
    }

    pub(crate) fn hang_drain_probes(
        &self,
        _op_guard: &super::BackendOpGuard,
        backend: &dyn HostBackend,
        probes: &[PendingProbe],
        confirmed_device_lost: bool,
    ) -> usize {
        let mut drained = 0usize;
        for probe in probes {
            if probe.discarded_before_draw {
                continue;
            }
            if confirmed_device_lost {
                tracing::warn!(
                    pipeline_id = probe.pipeline_id,
                    pipeline_name = %probe.pipeline_name,
                    op_token = probe.op_token,
                    reason = "device_lost_memory_undefined",
                    diagnostic_only = true,
                    fence_completed = false,
                    "micro_capture: hang_drain skipped probe bitset read on confirmed device lost"
                );
                continue;
            }
            let decoded = {
                let mgr = self.probe.lock().unwrap_or_else(|e| e.into_inner());
                let live = |b: &ProbeBuffers| b.bitset_buf == probe.buffer && b.readback_buf == probe.readback_buffer;
                if !mgr.buffers.iter().flatten().any(live) {
                    tracing::warn!(
                        pipeline_id = probe.pipeline_id,
                        pipeline_name = %probe.pipeline_name,
                        op_token = probe.op_token,
                        diagnostic_only = true,
                        fence_completed = false,
                        "micro_capture: hang_drain diagnostic probe buffer no longer live"
                    );
                    continue;
                }
                read_probe_bitset_volatile(backend, probe.readback_buffer, probe.title_slot_limit)
            };
            let Some(decoded) = decoded else {
                tracing::warn!(
                    pipeline_id = probe.pipeline_id,
                    pipeline_name = %probe.pipeline_name,
                    op_token = probe.op_token,
                    diagnostic_only = true,
                    fence_completed = false,
                    "micro_capture: hang_drain diagnostic probe peek buffer not mapped"
                );
                continue;
            };
            tracing::warn!(
                pipeline_id = probe.pipeline_id,
                pipeline_name = %probe.pipeline_name,
                op_token = probe.op_token,
                diagnostic_only = true,
                fence_completed = false,
                touched_heap_slots = decoded.slots.len(),
                overflowed = decoded.overflowed,
                sample_slots = ?&decoded.slots[..decoded.slots.len().min(64)],
                "micro_capture: hang_drain diagnostic probe bitset peek from readback_buf (unverified; fence not completed; may be zero if GPU hung before emit_probe_post) pipeline={} touched_heap_slots={} overflowed={}",
                probe.pipeline_name,
                decoded.slots.len(),
                decoded.overflowed
            );
            drained += 1;
        }
        drained
    }

    pub(crate) fn destroy_probes_locked(&self, backend: &dyn HostBackend, _ret: &mut RetirementState) {
        let mut mgr = self.probe.lock().unwrap_or_else(|e| e.into_inner());
        mgr.destroy_all(backend);
        mgr.backend = None;
    }

    pub(super) fn destroy_probes_on_drop_if_needed(&self) {
        let mut mgr = self.probe.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(backend) = mgr.backend.take() {
            mgr.destroy_all(backend);
        }
    }
}

pub(crate) fn cancel_probe(op_token: u64, pipeline_id: u64) {
    if let Some(host) = super::super::host_if_initialized() {
        host.micro_capture.cancel_probe(op_token, pipeline_id);
    }
}

pub(crate) fn cancel_probes(probes: &[PendingProbe]) {
    if !probes.is_empty()
        && let Some(host) = super::super::host_if_initialized()
    {
        host.micro_capture.cancel_probes(probes);
    }
}

pub(super) fn decide_heap_probe_on<'a>(
    hub: &Arc<MicroCaptureHub>,
    backend: &'static dyn HostBackend,
    mut retire_pipeline: impl FnMut(PipelineId),
    req: ProbeBindRequest<'a>,
    stage_hashes: impl IntoIterator<Item = &'a str>,
    build_probe_pipeline: impl FnOnce(&dyn HostBackend, u64, u32) -> Result<Option<ProbePipeline>, BackendError>,
) -> HeapProbeBindDecision {
    if req.pipeline_id == 0 {
        return HeapProbeBindDecision::Skip;
    }
    let (op_token, session_id) = match super::probe_active_op_state(req.list_id, req.cmd, req.pipeline_id) {
        super::ProbeActiveOpState::Existing(ctx) => {
            return match ctx.verify_expected_slots.clone() {
                Some(slots) => HeapProbeBindDecision::RunVerifiedSnapshot { slots, probe_ctx: ctx },
                None => HeapProbeBindDecision::RunProbe(ctx),
            };
        }
        super::ProbeActiveOpState::Armed { op_token, session_id } => (op_token, session_id),
        super::ProbeActiveOpState::Unavailable => return HeapProbeBindDecision::Skip,
    };
    if !super::session_eligible_for_probe(session_id, req.pipeline_id, req.pipeline_name, stage_hashes) {
        return HeapProbeBindDecision::Skip;
    }
    let Some(_op_guard) = hub.try_enter_backend_op() else {
        return HeapProbeBindDecision::Skip;
    };

    let (retired, lane, existing_buffers, existing_pipeline, verify_slots, skip) = {
        let mut mgr = hub.probe.lock().unwrap_or_else(|e| e.into_inner());
        mgr.reset_session_if_changed(session_id);
        let retired = mgr.drain_deferred_pipelines();
        let existing = mgr.probe_pipelines.get(&req.pipeline_id).cloned();
        let lane = existing.as_ref().map_or(0, |p| p.lane);
        if mgr.active[lane].is_some() {
            (retired, lane, None, None, None, true)
        } else {
            match mgr.entries.get(&req.key()) {
                Some(PipelineProbeEntry::Probing { .. } | PipelineProbeEntry::Failed) => {
                    (retired, lane, None, None, None, true)
                }
                Some(PipelineProbeEntry::Probed { slots }) => {
                    let expected: Arc<[u32]> = Arc::from(slots.as_slice());
                    mgr.backend = Some(backend);
                    mgr.active[lane] = Some(ActiveProbeToken {
                        op_token,
                        session_id,
                        pipeline_id: req.pipeline_id,
                    });
                    (
                        retired,
                        lane,
                        mgr.buffers[lane],
                        existing,
                        Some(expected),
                        false,
                    )
                }
                None | Some(PipelineProbeEntry::EmptyRetries { .. }) => {
                    let empty_retries = match mgr.entries.get(&req.key()) {
                        Some(PipelineProbeEntry::EmptyRetries { retries }) => *retries,
                        _ => 0,
                    };
                    mgr.backend = Some(backend);
                    mgr.entries.insert(
                        req.key(),
                        PipelineProbeEntry::Probing { op_token, session_id, empty_retries },
                    );
                    mgr.active[lane] = Some(ActiveProbeToken {
                        op_token,
                        session_id,
                        pipeline_id: req.pipeline_id,
                    });
                    (
                        retired,
                        lane,
                        mgr.buffers[lane],
                        existing,
                        None,
                        false,
                    )
                }
            }
        }
    };
    for pid in retired {
        retire_pipeline(pid);
    }
    if skip {
        return HeapProbeBindDecision::Skip;
    }

    let mut reserve_guard = ProbeReserveGuard { hub, op_token, pipeline_id: req.pipeline_id, armed: true };
    let buffers = match existing_buffers {
        Some(bufs) => bufs,
        None => match allocate_probe_buffers(backend) {
            Some(bufs) => {
                let mut mgr = hub.probe.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(prev) = mgr.buffers[lane] {
                    drop(mgr);
                    destroy_probe_buffers(backend, bufs);
                    prev
                } else {
                    mgr.buffers[lane] = Some(bufs);
                    bufs
                }
            }
            None => {
                reserve_guard.armed = false;
                hub.mark_probe_failed(op_token, session_id, req.key());
                return HeapProbeBindDecision::Skip;
            }
        },
    };

    let cached_pipe = match existing_pipeline {
        Some(cached) => cached,
        None => match build_probe_pipeline(backend, buffers.bitset_va, PROBE_MAX_SLOT) {
            Ok(Some(built)) => {
                let mut static_slots = built.static_slots;
                static_slots.sort_unstable();
                static_slots.dedup();
                let cached = CachedProbePipeline {
                    id: built.id,
                    lane,
                    static_slots: Arc::from(static_slots),
                };
                let mut mgr = hub.probe.lock().unwrap_or_else(|e| e.into_inner());
                let active = ActiveProbeToken { op_token, session_id, pipeline_id: req.pipeline_id };
                if mgr.session_id == session_id && mgr.active[lane] == Some(active) {
                    mgr.probe_pipelines.insert(req.pipeline_id, cached.clone());
                    cached
                } else {
                    drop(mgr);
                    retire_pipeline(cached.id);
                    return HeapProbeBindDecision::Skip;
                }
            }
            Ok(None) => {
                tracing::warn!(pipeline_id = req.pipeline_id, pipeline = %req.pipeline_name, compute = req.compute, "micro_capture: probe pipeline descriptor unavailable");
                reserve_guard.armed = false;
                hub.mark_probe_failed(op_token, session_id, req.key());
                return HeapProbeBindDecision::Skip;
            }
            Err(err) => {
                tracing::warn!(pipeline_id = req.pipeline_id, pipeline = %req.pipeline_name, error = %err, "micro_capture: probe pipeline creation failed");
                reserve_guard.armed = false;
                hub.mark_probe_failed(op_token, session_id, req.key());
                return HeapProbeBindDecision::Skip;
            }
        },
    };

    let ctx = ProbeBindContext {
        variant: req.variant,
        op_token,
        session_id,
        pipeline_id: req.pipeline_id,
        pipeline_name: req.pipeline_name.to_owned(),
        probe_pipeline: cached_pipe.id,
        probe_buffer: buffers.bitset_buf,
        readback_buffer: buffers.readback_buf,
        zero_buffer: buffers.zero_buf,
        title_slot_limit: req.title_slot_limit,
        compute: req.compute,
        static_slots: Arc::clone(&cached_pipe.static_slots),
        verify_expected_slots: verify_slots.clone(),
        empty_is_an_answer: req.empty_is_an_answer,
    };
    let disarm_bind_capture = verify_slots.is_none();
    if !super::install_active_op_probe_ctx(op_token, ctx.clone(), Arc::downgrade(hub), disarm_bind_capture) {
        return HeapProbeBindDecision::Skip;
    }
    reserve_guard.armed = false;
    match verify_slots {
        Some(slots) => HeapProbeBindDecision::RunVerifiedSnapshot { slots, probe_ctx: ctx },
        None => HeapProbeBindDecision::RunProbe(ctx),
    }
}

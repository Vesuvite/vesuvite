#[allow(unused_imports)]
use super::*;

/// A submission's uploads ahead of its lists: copies into pieces, small sends of copies the GPU owns, heap feeds; held until the batch that records them has run.
pub(super) struct Uploads {
    pub(super) pieces: Vec<CopyUp>,
    pub(super) small: Vec<crate::shadow::OwnedSend>,
    pub(super) heap: Option<(Vec<crate::heapfeed::Queued>, BufferId)>,
    /// Zeroed ahead of the copies.
    pub(super) zeros: Vec<crate::fixed::alias::Zeros>,
    pub(super) sent: AtomicBool,
}

/// A copy's bytes on one side: the buffer, and its first byte and end.
pub(super) type Side = (BufferId, (u64, u64));

pub(super) fn side(buffer: BufferId, at: u64, len: u64) -> Side {
    (buffer, (at, at.saturating_add(len)))
}

/// The bytes a run of copies writes and reads.
#[derive(Debug, Default)]
pub(super) struct CopyBufferFootprint {
    dsts: BufferBytes,
    srcs: BufferBytes,
    pooled: bool,
}

#[cfg(test)]
impl PartialEq for CopyBufferFootprint {
    fn eq(&self, other: &Self) -> bool {
        let of = |f: &Self| (f.dsts.sorted(), f.srcs.sorted(), f.pooled);
        of(self) == of(other)
    }
}

impl CopyBufferFootprint {
    pub(super) fn record(&mut self, dst: Side, src: Side, pooled: bool) {
        self.dsts.add(dst.0, dst.1);
        self.srcs.add(src.0, src.1);
        self.pooled |= pooled;
    }

    /// Whether a copy from `src` to `dst` must wait for the copies recorded: it writes what they wrote or read, or reads what they wrote.
    pub(super) fn conflicts_with(&mut self, dst: Side, src: Side, pooled: bool) -> bool {
        (self.pooled && pooled) || self.dsts.meets(dst.0, dst.1) || self.dsts.meets(src.0, src.1) || self.srcs.meets(dst.0, dst.1)
    }

    pub(super) fn clear(&mut self) {
        self.dsts.clear();
        self.srcs.clear();
        self.pooled = false;
    }
}

/// The two sides of a planned copy, and whether it writes an alias-pool heap.
fn sides(c: &CopySpec) -> (Side, Side, bool) {
    (side(c.dst().buffer(), c.at(), c.len()), side(c.src(), c.offset(), c.len()), c.dst().is_pooled())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct UploadStats {
    pub(super) phases: usize,
    pub(super) copy_send: (u64, u64),
    pub(super) small_send: (u64, u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CopyQueueRefused {
    pub(super) why: &'static str,
}

impl std::fmt::Display for CopyQueueRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.why)
    }
}

static UPLOADS_DROPPED: AtomicU64 = AtomicU64::new(0);

impl Uploads {
    pub(super) fn new(
        pieces: Vec<CopyUp>,
        small: Vec<crate::shadow::OwnedSend>,
        heap: Option<(Vec<crate::heapfeed::Queued>, BufferId)>,
    ) -> Self {
        Self { pieces, small, heap, zeros: Vec::new(), sent: AtomicBool::new(false) }
    }

    pub(super) fn with_zeros(mut self, zeros: impl IntoIterator<Item = crate::fixed::alias::Zeros>) -> Self {
        self.zeros.extend(zeros.into_iter().filter(|z| !z.is_empty()));
        self
    }

    /// Fills `phases` with pieces, small sends, and heap feeds as copy specs in phase order; a piece copy of another class is refused.
    fn fill_specs(&self, phases: &mut [Vec<CopySpec>; 3]) -> Result<(), CopyPlanError> {
        for phase in phases.iter_mut() {
            phase.clear();
        }
        phases[0].reserve(self.pieces.len());
        for c in &self.pieces {
            phases[0].push(CopySpec::try_from_piece_copy_up(c)?);
        }
        phases[1].reserve(self.small.len());
        for s in &self.small {
            phases[1].push(CopySpec::from_owned_send(s));
        }
        if let Some((queued, buffer)) = &self.heap {
            phases[2].reserve(queued.len());
            for q in queued {
                phases[2].push(CopySpec::from_heap_queued(*buffer, q));
            }
        }
        Ok(())
    }

    /// Phases with bytes to copy or zero.
    pub(super) fn phases(&self) -> usize {
        let heap = self.heap.as_ref().is_some_and(|(q, _)| q.iter().any(|q| q.len > 0));
        usize::from(!self.zeros.is_empty()) + usize::from(self.pieces.iter().any(|c| c.len > 0)) + usize::from(self.small.iter().any(|s| s.len > 0)) + usize::from(heap)
    }

    #[cfg(test)]
    pub(super) fn buffer_footprint(&self) -> CopyBufferFootprint {
        let mut phases = [const { Vec::new() }; 3];
        self.fill_specs(&mut phases).expect("a plan");
        let [pieces, small, heap] = phases;
        let mut fp = CopyBufferFootprint::default();
        for c in pieces.iter().chain(&small).filter(|c| c.len() > 0) {
            let (dst, src, pooled) = sides(c);
            fp.record(dst, src, pooled);
        }
        for c in heap.iter().filter(|c| c.len() > 0) {
            fp.record((c.dst().buffer(), BufferBytes::WHOLE), (c.src(), BufferBytes::WHOLE), false);
        }
        fp
    }

    /// The batch recording the uploads was submitted (once; [`Self::dropped`] then says nothing).
    pub(super) fn landed(&self) {
        if !self.sent.swap(true, Ordering::AcqRel) {
            crate::pieces::sent(&self.pieces);
        }
    }

    /// The uploads never reached the card: what they would have changed on the card stays as it was. Counted and said.
    pub(super) fn dropped(&self, why: &'static str) {
        if self.sent.load(Ordering::Acquire) || self.phases() == 0 {
            return;
        }
        crate::pieces::unsent(&self.pieces, why);
        self.zeros.iter().for_each(|z| z.dropped());
        let again = self.small.iter().filter(|s| crate::shadow::never_ran(s)).count();
        let heap = self.heap.as_ref().map_or(0, |(q, _)| q.len());
        if heap != 0 {
            crate::heapfeed::unsent();
        }
        let n = UPLOADS_DROPPED.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::error!(why, pieces = self.pieces.len(), small = self.small.len(), small_sent_again = again, heap, zeros = self.zeros.iter().map(|z| z.ranges.len()).sum::<usize>(), dropped = n, "host: a submission's uploads were dropped (counted)");
    }
}

#[cfg(test)]
pub(super) fn uploads_dropped() -> u64 {
    UPLOADS_DROPPED.load(Ordering::Relaxed)
}

impl Host {
    pub(super) fn reserve_card_ring(&self, total: u64) -> Option<(BufferId, *mut u8, RingReserve)> {
        if total == 0 || total > CARD_UPLOAD_RING_MAX_BYTES {
            return None;
        }
        let completed = self.completed_fence_value();
        let picked = self.reserve_card_ring_at(total, completed);
        if let Some((id, _, res)) = &picked {
            super::war_diag::note_war_write_at(super::WarKind::CardRing, *id, res.offset, res.offset + total, completed);
        }
        picked
    }

    fn reserve_card_ring_at(&self, total: u64, completed: u64) -> Option<(BufferId, *mut u8, RingReserve)> {
        let mut old_ring: Option<CardUploadRing> = None;
        let mut guard = self.card_ring.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let cap = total.max(CARD_UPLOAD_RING_BYTES).next_power_of_two().min(CARD_UPLOAD_RING_MAX_BYTES);
            if let Some((buf_id, ptr)) = self.upload_buffer(MemoryPool::Upload, cap) {
                *guard = Some(CardUploadRing {
                    buffer: OwnedBuffer::new(buf_id),
                    ptr,
                    state: UploadRingState::new(cap),
                });
            }
        }
        if let Some(ring) = guard.as_mut() {
            if let Some(res) = ring.state.reserve(completed, total) {
                return Some((ring.buffer.id(), ring.ptr, res));
            }
            if ring.state.cap < CARD_UPLOAD_RING_MAX_BYTES {
                let next_cap = (ring.state.cap * 2)
                    .max(total.next_power_of_two())
                    .min(CARD_UPLOAD_RING_MAX_BYTES);
                if let Some((buf_id, ptr)) = self.upload_buffer(MemoryPool::Upload, next_cap) {
                    let mut fresh = CardUploadRing {
                        buffer: OwnedBuffer::new(buf_id),
                        ptr,
                        state: UploadRingState::new(next_cap),
                    };
                    let res = fresh.state.reserve(completed, total);
                    old_ring = guard.replace(fresh);
                    let picked = res.and_then(|r| guard.as_ref().map(|cur| (cur.buffer.id(), cur.ptr, r)));
                    drop(guard);
                    drop(old_ring);
                    return picked;
                }
            }
        }
        drop(guard);
        drop(old_ring);
        None
    }

    /// Records `up`'s phases into `cmd`, emitting a copy barrier between phases only when their buffers or alias-pool heaps conflict; a refused plan records nothing. Returns the union footprint of every phase.
    pub(super) fn record_uploads(&self, cmd: CmdListHandle, up: &Uploads) -> Result<(UploadStats, CopyBufferFootprint), CopyPlanError> {
        use vesuvite_gpu_abi::{BarrierAccess, BarrierSync, GlobalBarrier};
        struct UploadScratch {
            phases: [Vec<CopySpec>; 3],
            distinct_srcs: Vec<BufferId>,
            src_set: FastSet<BufferId>,
        }
        impl UploadScratch {
            fn new() -> Self {
                Self {
                    phases: [Vec::new(), Vec::new(), Vec::new()],
                    distinct_srcs: Vec::new(),
                    src_set: FastSet::default(),
                }
            }
        }
        thread_local! {
            static UPLOAD_SCRATCH: std::cell::RefCell<UploadScratch> =
                std::cell::RefCell::new(UploadScratch::new());
        }
        let between = GlobalBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_DEST.0 | BarrierAccess::COPY_SOURCE.0],
        };
        let mut stats = UploadStats::default();
        let mut prev = CopyBufferFootprint::default();
        let mut union = CopyBufferFootprint::default();
        UPLOAD_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            up.fill_specs(&mut scratch.phases)?;
            let UploadScratch { phases, distinct_srcs, src_set } = &mut *scratch;
            for (zeros, buffer) in up.zeros.iter().filter_map(|z| Some((z, z.buffer?))) {
                if !self.backend.cmd_zero_buffer(cmd, buffer, &zeros.ranges) {
                    zeros.refused();
                }
            }
            stats.phases += usize::from(!up.zeros.is_empty());
            for (phase_idx, phase) in phases.iter().enumerate() {
                if phase.is_empty() {
                    continue;
                }
                if phase_idx == 2
                    && let Some((_, heap_dst)) = &up.heap
                {
                    let heap_dst = *heap_dst;
                    distinct_srcs.clear();
                    src_set.clear();
                    let mut last_src: Option<BufferId> = None;
                    for c in phase {
                        if c.len() == 0 {
                            continue;
                        }
                        let src = c.src();
                        if last_src == Some(src) {
                            continue;
                        }
                        last_src = Some(src);
                        if distinct_srcs.len() < 8 {
                            if !distinct_srcs.contains(&src) {
                                distinct_srcs.push(src);
                            }
                        } else {
                            if src_set.is_empty() {
                                src_set.extend(distinct_srcs.iter().copied());
                            }
                            if src_set.insert(src) {
                                distinct_srcs.push(src);
                            }
                        }
                    }
                    if distinct_srcs.is_empty() {
                        continue;
                    }
                    let conflicts = stats.phases > 0
                        && (prev.dsts.has(heap_dst) || prev.srcs.has(heap_dst) || distinct_srcs.iter().any(|&src| prev.dsts.has(src)));
                    if conflicts {
                        self.backend.cmd_barrier(cmd, &[between], &[], &[]);
                        prev.clear();
                    }
                    for fp in [&mut prev, &mut union] {
                        fp.dsts.add(heap_dst, BufferBytes::WHOLE);
                        for &src in distinct_srcs.iter() {
                            fp.srcs.add(src, BufferBytes::WHOLE);
                        }
                    }
                    let heap_t0 = Instant::now();
                    let (cnt, bytes) = self.record_copy_specs(cmd, phase);
                    super::execute::record_prep_subphase(super::execute::PrepPhase::SideHeap, heap_t0.elapsed());
                    stats.phases += usize::from(cnt > 0);
                    stats.copy_send.0 += cnt;
                    stats.copy_send.1 = stats.copy_send.1.saturating_add(bytes);
                    continue;
                }
                let copies = || phase.iter().filter(|c| c.len() > 0).map(sides);
                if copies().next().is_none() {
                    continue;
                }
                if stats.phases > 0 && copies().any(|(dst, src, pooled)| prev.conflicts_with(dst, src, pooled)) {
                    self.backend.cmd_barrier(cmd, &[between], &[], &[]);
                    prev.clear();
                }
                for (dst, src, pooled) in copies() {
                    prev.record(dst, src, pooled);
                    union.record(dst, src, pooled);
                }
                let small_t0 = Instant::now();
                let (cnt, bytes) = self.record_copy_specs(cmd, phase);
                super::execute::record_prep_subphase(super::execute::PrepPhase::SideSmall, small_t0.elapsed());
                stats.phases += usize::from(cnt > 0);
                let into = if phase[0].is_small_send() { &mut stats.small_send } else { &mut stats.copy_send };
                into.0 += cnt;
                into.1 = into.1.saturating_add(bytes);
            }
            Ok((stats, union))
        })
    }

    /// Sends `up` on the copy queue ([`CopyMode::Dma`]); returns `Err` when non-empty uploads could not be recorded or submitted.
    pub(super) fn try_record_and_submit_copy_queue(&self, up: Uploads) -> Result<CopyQueueBatch, CopyQueueRefused> {
        use vesuvite_gpu_abi::{BarrierAccess, BarrierSync, GlobalBarrier};
        let mut batch = CopyQueueBatch::default();
        let phase_plan = plan_copy_sync(CopySyncInput {
            phase_count: up.phases(),
            sparse_sent: 0,
            sparse_waited: 0,
            prior_gfx_value: 0,
            has_unwaited_copy: self.has_unwaited_copy(),
        });
        if !phase_plan.submit_copy {
            return Ok(batch);
        }
        let Ok(cmd) = self.acquire_helper_list(QueueKind::Copy) else {
            up.dropped("no copy command list");
            return Err(CopyQueueRefused { why: "no copy command list" });
        };
        if phase_plan.leading_waw_barrier {
            let inter_phase = GlobalBarrier {
                sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
                access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_DEST.0],
            };
            self.backend.cmd_barrier(cmd, &[inter_phase], &[], &[]);
        }
        let stats = match self.record_uploads(cmd, &up) {
            Ok((stats, _)) => stats,
            Err(e) => {
                tracing::error!(error = %e, "host: the copy plan refused a submission's uploads; its copy list is discarded");
                self.give_back_unsent_helper(QueueKind::Copy, cmd);
                up.dropped("copy_plan");
                return Err(CopyQueueRefused { why: "copy_plan" });
            }
        };
        if stats.phases == 0 {
            self.give_back_unsent_helper(QueueKind::Copy, cmd);
            return Ok(batch);
        }
        if let Some(fault) = self.backend.cmd_fault(cmd) {
            let n = POISONED_HELPER.hit();
            if vesuvite_core::should_warn_pow2(n) {
                tracing::error!(
                    list = "copy",
                    ?fault,
                    hits = n,
                    "host: copy queue upload list was poisoned during recording; discarded (logged at power-of-two hits)"
                );
            }
            self.give_back_unsent_helper(QueueKind::Copy, cmd);
            up.dropped("poisoned copy list");
            return Err(CopyQueueRefused { why: "poisoned copy list" });
        }
        if let Err(e) = self.backend.close_cmd_list(cmd) {
            tracing::error!(error = %e, "host: copy queue upload list close failed");
            self.backend.destroy_cmd_list(cmd);
            up.dropped("copy list close failed");
            return Err(CopyQueueRefused { why: "copy list close failed" });
        }
        if let Some(fault) = self.backend.cmd_fault(cmd) {
            let n = POISONED_HELPER.hit();
            if vesuvite_core::should_warn_pow2(n) {
                tracing::error!(
                    list = "copy",
                    ?fault,
                    hits = n,
                    "host: copy queue upload list was poisoned on close; discarded (logged at power-of-two hits)"
                );
            }
            self.discard_closed_unsent(QueueKind::Copy, cmd);
            up.dropped("poisoned copy list");
            return Err(CopyQueueRefused { why: "poisoned copy list" });
        }
        match self.submit_copy(cmd, stats.phases, phase_plan.leading_waw_barrier) {
            Ok(Some(v)) => {
                up.landed();
                batch.cmd = Some(cmd);
                batch.fence_val = Some(v);
                batch.copy_send_stats = stats.copy_send;
                batch.small_send_stats = stats.small_send;
                batch.held.push(Box::new(up));
                Ok(batch)
            }
            Ok(None) => {
                self.discard_closed_unsent(QueueKind::Copy, cmd);
                up.dropped("copy submission planned away");
                Err(CopyQueueRefused { why: "copy submission planned away" })
            }
            Err(e) => {
                tracing::error!(error = %e, "host: copy queue upload submit failed");
                self.backend.destroy_cmd_list(cmd);
                up.dropped("copy submission failed");
                Err(CopyQueueRefused { why: "copy submission failed" })
            }
        }
    }

    #[cfg(test)]
    pub(super) fn record_and_submit_copy_queue(&self, up: Uploads) -> CopyQueueBatch {
        self.try_record_and_submit_copy_queue(up).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::linux::present::fault_latch_tests::{LatchBackend, Poison};

    fn id(n: u32) -> BufferId {
        BufferId::from_parts(n, 1)
    }

    fn whole(n: u32) -> Side {
        (id(n), BufferBytes::WHOLE)
    }

    fn piece(to: u32, from: u32, at: u64, len: u64) -> CopyUp {
        CopyUp { class: CopyClass::Pieces, to: id(to), from: OwnedBuffer::new(id(from)), offset: 0, at, len }
    }

    fn feed(buffer: u32, at: u64, len: u64) -> crate::heapfeed::Queued {
        crate::heapfeed::Queued { buffer: OwnedBuffer::new(id(buffer)), offset: 0, arena: None, at, len, place: 0 }
    }

    #[test]
    fn record_uploads_union_footprint_equals_buffer_footprint() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let up = Uploads::new(
            vec![piece(0x7c10, 0x7c20, 0, 64), piece(0x7c10, 0x7c20, 64, 64), piece(0x7c11, 0x7c21, 0, 0)],
            Vec::new(),
            Some((vec![feed(0x7c22, 0, 32), feed(0x7c23, 32, 0)], id(0x7c10))),
        );
        let cmd = host.acquire_helper_list(QueueKind::Copy).expect("helper list");
        let (stats, union) = host.record_uploads(cmd, &up).expect("plan accepted");
        assert_eq!(union, up.buffer_footprint(), "the union footprint is the whole submission's footprint");
        let mut expected = CopyBufferFootprint::default();
        expected.record(side(id(0x7c10), 0, 128), side(id(0x7c20), 0, 64), false);
        expected.record(whole(0x7c10), whole(0x7c22), false);
        assert_eq!(union, expected, "bytes named twice collapse and zero-length copies are left out");
        assert_eq!(stats.phases, 2, "the piece phase and the heap phase both record");
        host.give_back_unsent_helper(QueueKind::Copy, cmd);
        host.quiesce_for_shutdown();
    }

    /// Two title buffers side by side in one buffer (`crate::fixed`), written by two phases: a barrier only where they share a byte.
    #[test]
    fn two_phases_wait_for_each_other_only_over_shared_bytes() {
        let mut fp = CopyBufferFootprint::default();
        fp.record(side(id(1), 0x1_0000, 0x1_0000), side(id(2), 0, 0x1_0000), false);
        fp.record(side(id(1), 0x8_0000, 0x100), side(id(2), 0x1_0000, 0x100), false);
        let other = side(id(3), 0, 1 << 20);
        for (at, len, meets) in [(0, 0x1_0000, false), (0x2_0000, 0x6_0000, false), (0x1_ffff, 1, true), (0, 0x1_0001, true), (0x7_ffff, 2, true), (0x8_0100, 4, false), (0x1_0000, 0, false)] {
            assert_eq!(fp.conflicts_with(side(id(1), at, len), other, false), meets, "written twice: {at:#x}+{len:#x}");
            assert_eq!(fp.conflicts_with(other, side(id(1), at, len), false), meets, "read after written: {at:#x}+{len:#x}");
        }
        assert!(fp.conflicts_with(side(id(2), 0x1_00ff, 1), other, false), "written after read");
        assert!(!fp.conflicts_with(side(id(2), 0x1_0100, 1), other, false));
        assert!(!fp.conflicts_with(other, side(id(2), 0, 64), false), "read twice");
    }

    #[test]
    fn record_uploads_union_footprint_keeps_phases_before_a_barrier() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let up = Uploads::new(vec![piece(0x7c30, 0x7c40, 0, 64)], Vec::new(), Some((vec![feed(0x7c40, 0, 16)], id(0x7c30))));
        let cmd = host.acquire_helper_list(QueueKind::Copy).expect("helper list");
        let (_, mut union) = host.record_uploads(cmd, &up).expect("plan accepted");
        assert_eq!(union, up.buffer_footprint(), "a phase before the between-phase barrier stays in the union");
        assert!(union.conflicts_with(whole(0x7c30), whole(0x7c50), false), "the first phase's dst is still in the union");
        host.give_back_unsent_helper(QueueKind::Copy, cmd);
        host.quiesce_for_shutdown();
    }

    /// New title buffers of the alias pool and nothing else to send: that alone makes a side list.
    #[test]
    fn ranges_to_zero_are_a_phase_of_their_own() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let zeros = || crate::fixed::alias::Zeros { buffer: Some(id(0x7c80)), base: vesuvite_gpu_abi::address_map::ALIAS_POOL.at, ranges: vec![(0x1_0000, 0x2_0000), (0x8_0000, 0x1_0000)] };
        let up = Uploads::new(Vec::new(), Vec::new(), None).with_zeros([zeros()]);
        assert_eq!(up.phases(), 1);
        let cmd = host.acquire_helper_list(QueueKind::Copy).expect("helper list");
        let (stats, _) = host.record_uploads(cmd, &up).expect("plan accepted");
        assert_eq!(stats.phases, 1);
        assert_eq!(*b.zeroed.lock().unwrap(), [(id(0x7c80), zeros().ranges)]);
        up.landed();
        host.give_back_unsent_helper(QueueKind::Copy, cmd);
        host.quiesce_for_shutdown();
    }

    #[test]
    fn record_uploads_of_nothing_returns_an_empty_footprint() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let up = Uploads::new(vec![piece(0x7c60, 0x7c61, 0, 0)], Vec::new(), None);
        let cmd = host.acquire_helper_list(QueueKind::Copy).expect("helper list");
        let (stats, union) = host.record_uploads(cmd, &up).expect("plan accepted");
        assert_eq!(stats.phases, 0);
        assert_eq!(union, CopyBufferFootprint::default());
        host.give_back_unsent_helper(QueueKind::Copy, cmd);
        host.quiesce_for_shutdown();
    }

    #[test]
    fn record_uploads_positive_length_identity_copy_keeps_footprint_with_zero_phases() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let up = Uploads::new(vec![piece(0x7c70, 0x7c70, 0, 64)], Vec::new(), None);
        let cmd = host.acquire_helper_list(QueueKind::Copy).expect("helper list");
        let (stats, mut union) = host.record_uploads(cmd, &up).expect("plan accepted");
        assert_eq!(stats.phases, 0, "identity copy records zero regions/phases");
        assert_eq!(union, up.buffer_footprint());
        assert!(union.conflicts_with(whole(0x7c70), whole(0x7c71), false), "conflict footprint is retained");
        host.give_back_unsent_helper(QueueKind::Copy, cmd);
        host.quiesce_for_shutdown();
    }

    #[test]
    fn record_uploads_heap_fast_path_tracks_many_sources_and_conflicts_identically() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let mut heap_items = Vec::new();
        for i in 0..12u32 {
            heap_items.push(feed(0x7d00 + i, u64::from(i) * 64, 32));
            heap_items.push(feed(0x7d00 + i, u64::from(i) * 64 + 32, 32));
        }
        heap_items.push(feed(0x7dff, 0, 0));
        let up = Uploads::new(vec![piece(0x7d05, 0x7df0, 0, 64)], Vec::new(), Some((heap_items, id(0x7de0))));
        let cmd = host.acquire_helper_list(QueueKind::Copy).expect("helper list");
        let (stats, mut union) = host.record_uploads(cmd, &up).expect("plan accepted");
        assert_eq!(stats.phases, 2);
        assert_eq!(union, up.buffer_footprint(), "single-dst heap fast path matches reference footprint");
        assert!(union.conflicts_with(whole(0x7de0), whole(0x7dfe), false));
        assert!(union.conflicts_with(whole(0x7dfe), whole(0x7d0b), false) == false);
        assert!(union.conflicts_with(whole(0x7d0b), whole(0x7dfe), false), "all 12 heap sources are recorded in footprint");
        host.give_back_unsent_helper(QueueKind::Copy, cmd);
        host.quiesce_for_shutdown();
    }

    #[test]
    fn try_record_and_submit_copy_queue_refuses_poisoned_cmd_before_submit() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        b.poison(Poison::Helpers);
        let dropped_before = uploads_dropped();
        let poisoned_before = POISONED_HELPER.get();
        let up = Uploads::new(vec![piece(0x7e10, 0x7e20, 0, 64)], Vec::new(), None);
        let err = host.try_record_and_submit_copy_queue(up).err();
        assert_eq!(err, Some(CopyQueueRefused { why: "poisoned copy list" }));
        assert!(b.submitted().is_empty(), "poisoned copy list must never reach queue_submit");
        assert_eq!(b.discarded().len(), 1, "poisoned copy list must be discarded cleanly");
        assert!(uploads_dropped() > dropped_before);
        assert!(POISONED_HELPER.get() > poisoned_before);
        host.quiesce_for_shutdown();
    }

    #[test]
    fn try_record_and_submit_copy_queue_refuses_acquire_plan_close_and_submit_errors() {
        let empty_b = LatchBackend::new();
        let empty_host = Host::create_with_backend(empty_b).expect("mock host");
        let empty_up = Uploads::new(vec![piece(0x7e30, 0x7e31, 0, 0)], Vec::new(), None);
        let ok_empty = empty_host.try_record_and_submit_copy_queue(empty_up).expect("no-work uploads succeed");
        assert!(ok_empty.cmd.is_none() && ok_empty.fence_val.is_none());
        empty_host.quiesce_for_shutdown();

        let no_helper_mock = MockDomainBackend::new([0, 1, 2], true, false);
        let no_helper_host = Host::create_with_backend(no_helper_mock).expect("mock host");
        let dropped_before = uploads_dropped();
        let err = no_helper_host
            .try_record_and_submit_copy_queue(Uploads::new(vec![piece(0x7e32, 0x7e33, 0, 64)], Vec::new(), None))
            .err();
        assert_eq!(err, Some(CopyQueueRefused { why: "no copy command list" }));
        assert!(uploads_dropped() > dropped_before);
        no_helper_host.quiesce_for_shutdown();

        let plan_b = LatchBackend::new();
        let plan_host = Host::create_with_backend(plan_b).expect("mock host");
        let bad_copy = CopyUp {
            class: CopyClass::Heap,
            to: id(0x7e34),
            from: OwnedBuffer::new(id(0x7e35)),
            offset: 0,
            at: 0,
            len: 64,
        };
        let dropped_before = uploads_dropped();
        let err = plan_host.try_record_and_submit_copy_queue(Uploads::new(vec![bad_copy], Vec::new(), None)).err();
        assert_eq!(err, Some(CopyQueueRefused { why: "copy_plan" }));
        assert_eq!(plan_b.discarded().len(), 1);
        assert!(plan_b.submitted().is_empty());
        assert!(uploads_dropped() > dropped_before);
        plan_host.quiesce_for_shutdown();

        let close_b = LatchBackend::new();
        let close_host = Host::create_with_backend(close_b).expect("mock host");
        close_b.set_fail_close(true);
        let dropped_before = uploads_dropped();
        let err = close_host
            .try_record_and_submit_copy_queue(Uploads::new(vec![piece(0x7e36, 0x7e37, 0, 64)], Vec::new(), None))
            .err();
        assert_eq!(err, Some(CopyQueueRefused { why: "copy list close failed" }));
        assert_eq!(close_b.destroyed().len(), 1);
        assert!(close_b.submitted().is_empty());
        assert!(uploads_dropped() > dropped_before);
        close_host.quiesce_for_shutdown();

        let sub_b = LatchBackend::new();
        let sub_host = Host::create_with_backend(sub_b).expect("mock host");
        sub_host.shutting_down.store(true, Ordering::Release);
        let dropped_before = uploads_dropped();
        let err = sub_host
            .try_record_and_submit_copy_queue(Uploads::new(vec![piece(0x7e38, 0x7e39, 0, 64)], Vec::new(), None))
            .err();
        assert_eq!(err, Some(CopyQueueRefused { why: "copy submission failed" }));
        assert_eq!(sub_b.destroyed().len(), 1);
        assert!(sub_b.submitted().is_empty());
        assert!(uploads_dropped() > dropped_before);
        sub_host.quiesce_for_shutdown();
    }
}

use super::*;
use crate::timing::{ResolvePlan, ResolveRun, SlotBegin};
use vesuvite_gpu_abi::{CmdFault, CountPiece, CountSum};

/// Where an occlusion query's count is being taken on the host list.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum OcclusionPhase {
    /// Begun outside a pass: the host query begins inside the next one.
    Pending,
    /// The host query runs inside the current pass.
    InPass,
    /// The pass ended under it: the rest is counted by the slot's tail query, begun outside any pass.
    Tail,
}

/// What ending an occlusion query records.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum OcclusionEnd {
    Empty,
    Primary,
    Tail,
}

impl OcclusionPhase {
    pub(super) fn begun(rendering: bool) -> Self {
        if rendering { Self::InPass } else { Self::Pending }
    }

    /// A pass begins: true when the pending query begins inside it.
    pub(super) fn pass_begins(&mut self) -> bool {
        let begin = *self == Self::Pending;
        if begin {
            *self = Self::InPass;
        }
        begin
    }

    /// The pass ends: true when the query ends inside it and its tail begins after it.
    pub(super) fn pass_ends(&mut self) -> bool {
        let split = *self == Self::InPass;
        if split {
            *self = Self::Tail;
        }
        split
    }

    pub(super) fn end(self) -> OcclusionEnd {
        match self {
            Self::Pending => OcclusionEnd::Empty,
            Self::InPass => OcclusionEnd::Primary,
            Self::Tail => OcclusionEnd::Tail,
        }
    }
}

/// Whether a timestamp's slot may be reset by a command where it is written: never inside a render pass (it would split it) nor on a transfer-only family.
pub(super) fn timestamp_cmd_reset_ok(caps: crate::timing::QueueQueries, rendering: bool) -> bool {
    caps.commands && !rendering
}

/// How [`CmdManager::cmd_sum_counts`] records its sums in scratch words: pieces copied into a run per sum, halved in rounds of adds, then added onto the sum's word.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct SumPlan {
    /// (piece, first scratch word) copies.
    pub(super) copies: Vec<(usize, u64)>,
    /// Rounds of (into, from, words) adds; a barrier stands between rounds.
    pub(super) rounds: Vec<Vec<(u64, u64, u32)>>,
    /// (sum, scratch word holding its total).
    pub(super) totals: Vec<(usize, u64)>,
    pub(super) words: u64,
}

/// Plans `sums`; `None` for a piece range out of `pieces`, a word not 8-aligned or a word summed twice.
pub(super) fn plan_sums(sums: &[CountSum], pieces: &[CountPiece]) -> Option<SumPlan> {
    let mut plan = SumPlan::default();
    let mut seen = std::collections::HashSet::with_capacity(sums.len());
    for (i, sum) in sums.iter().enumerate() {
        if !sum.dst_offset.is_multiple_of(8) || !seen.insert(sum.dst_offset) {
            return None;
        }
        let range = sum.pieces.start as usize..sum.pieces.end as usize;
        let first = plan.words;
        for (piece, p) in pieces.get(range)?.iter().enumerate() {
            if p.words == 0 {
                continue;
            }
            plan.copies.push((sum.pieces.start as usize + piece, plan.words));
            plan.words += u64::from(p.words);
        }
        let mut len = plan.words - first;
        if len == 0 {
            continue;
        }
        let mut round = 0;
        while len > 1 {
            let half = len / 2;
            let kept = len - half;
            if plan.rounds.len() == round {
                plan.rounds.push(Vec::new());
            }
            plan.rounds[round].push((first, first + kept, half as u32));
            len = kept;
            round += 1;
        }
        plan.totals.push((i, first));
    }
    Some(plan)
}

#[derive(Clone, Copy)]
pub(super) struct ActiveOcclusion {
    pub(super) pool: QueryPoolHandle,
    pub(super) vk_pool: vk::QueryPool,
    pub(super) tail_pool: vk::QueryPool,
    pub(super) index: u32,
    pub(super) flags: vk::QueryControlFlags,
    pub(super) phase: OcclusionPhase,
}

impl CmdManager {
    pub fn cmd_write_buffer_immediate(
        &self,
        cmd: CmdListHandle,
        buffer: BufferId,
        offset: u64,
        value: u32,
        bottom_of_pipe: bool,
    ) {
        let Some(entry) = self.resources.get_buffer(buffer) else {
            self.fault_on(cmd, CmdFault::MissingBuffer);
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            note_no_list();
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        if bottom_of_pipe {
            let src_stage = slot
                .lazy_barriers
                .producer_stages_or(slot.queue, vk::PipelineStageFlags2::ALL_COMMANDS);
            let pinned = src_stage.contains(vk::PipelineStageFlags2::ALL_COMMANDS);
            let barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE);
            self.enqueue_lazy_memory_barrier(
                &mut slot,
                barrier,
                pinned,
                crate::prof::BarrierSite::WriteImmediate,
            );
        }
        self.flush_lazy_barriers(&mut slot, rendering::BarrierDomain::Transfer);
        self.begin_work(&mut slot, || CardWork::CopyBuffer { bytes: 4 });
        unsafe {
            self.device
                .raw
                .cmd_fill_buffer(slot.buf.work(), entry.buffer, offset, 4, value);
        }
        crate::prof::note_work();
    }

    /// `HostBackend::cmd_zero_buffer`; a range outside the buffer or off 4 bytes poisons the list.
    pub fn cmd_zero_buffer(&self, cmd: CmdListHandle, buffer: BufferId, ranges: &[(u64, u64)]) -> bool {
        let Some(entry) = self.resources.get_buffer(buffer) else {
            self.fault_on(cmd, CmdFault::MissingBuffer);
            return false;
        };
        let good = |&(at, len): &(u64, u64)| len > 0 && (at | len).is_multiple_of(4) && at.checked_add(len).is_some_and(|end| end <= entry.vk_size);
        if ranges.is_empty() || !ranges.iter().all(good) {
            self.fault_on(cmd, CmdFault::CopyGeometry);
            return false;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            note_no_list();
            return false;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        self.flush_lazy_barriers(&mut slot, rendering::BarrierDomain::Transfer);
        self.begin_work(&mut slot, || CardWork::CopyBuffer { bytes: ranges.iter().map(|r| r.1).sum() });
        let all = (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
        let fill = (vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_WRITE);
        let wait = |(src, wrote), (dst, uses)| {
            let barrier = vk::MemoryBarrier2::default().src_stage_mask(src).src_access_mask(wrote).dst_stage_mask(dst).dst_access_mask(uses);
            let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
            unsafe { self.device.raw.cmd_pipeline_barrier2(slot.buf.work(), &dep) };
        };
        wait(all, fill);
        for &(at, len) in ranges {
            unsafe { self.device.raw.cmd_fill_buffer(slot.buf.work(), entry.buffer, at, len, 0) };
        }
        wait(fill, all);
        crate::prof::note_work();
        true
    }

    pub fn cmd_begin_query(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        index: u32,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            note_no_list();
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if slot.queue == QueueKind::Copy {
            return;
        }
        let occlusion = matches!(kind, QueryKind::Occlusion | QueryKind::BinaryOcclusion);
        if occlusion {
            self.finish_occlusion(&mut slot);
        }
        let began = self.timing.begin_slot(pool, index, cmd, true);
        let Some(SlotBegin::Use { pool: vk_pool, cmd_reset, .. }) = began else {
            if began.is_none() {
                slot.latch(CmdFault::QueryRange);
            }
            return;
        };
        slot.written_queries.push((pool, index));
        if cmd_reset {
            self.end_rendering_slot(&mut slot);
            self.flush_lazy_barriers(&mut slot, rendering::BarrierDomain::Query);
            unsafe {
                self.device
                    .raw
                    .cmd_reset_query_pool(slot.buf.work(), vk_pool, index, 1);
            }
        }
        let flags = match kind {
            QueryKind::Occlusion => vk::QueryControlFlags::PRECISE,
            _ => vk::QueryControlFlags::empty(),
        };
        if occlusion {
            let phase = OcclusionPhase::begun(slot.rendering_active);
            if phase == OcclusionPhase::InPass {
                unsafe {
                    self.device
                        .raw
                        .cmd_begin_query(slot.buf.work(), vk_pool, index, flags);
                }
            }
            slot.active_occlusion = Some(ActiveOcclusion {
                pool,
                vk_pool,
                tail_pool: vk::QueryPool::null(),
                index,
                flags,
                phase,
            });
            return;
        }
        if !slot.lazy_barriers.is_empty() {
            self.flush_lazy_barriers(&mut slot, rendering::BarrierDomain::Query);
        }
        unsafe {
            self.device
                .raw
                .cmd_begin_query(slot.buf.work(), vk_pool, index, flags);
        }
    }

    pub fn cmd_end_query(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        index: u32,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            note_no_list();
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if slot.queue == QueueKind::Copy {
            return;
        }
        if matches!(kind, QueryKind::Occlusion | QueryKind::BinaryOcclusion) {
            if slot
                .active_occlusion
                .is_some_and(|q| q.pool == pool && q.index == index)
            {
                self.finish_occlusion(&mut slot);
            }
            return;
        }
        let Some((vk_pool, _)) = self.timing.get_pool(pool) else {
            slot.latch(CmdFault::QueryRange);
            return;
        };
        if !slot.lazy_barriers.is_empty() {
            self.flush_lazy_barriers(&mut slot, rendering::BarrierDomain::Query);
        }
        unsafe {
            self.device.raw.cmd_end_query(slot.buf.work(), vk_pool, index);
        }
    }

    /// Ends the occlusion query; a never-begun one is begun and ended empty so its resolve waits on an available 0.
    pub(super) fn finish_occlusion(&self, slot: &mut CmdListSlot) {
        let Some(q) = slot.active_occlusion.take() else {
            return;
        };
        let raw = &self.device.raw;
        match q.phase.end() {
            OcclusionEnd::Empty => {
                if !slot.lazy_barriers.is_empty() {
                    self.flush_lazy_barriers(slot, rendering::BarrierDomain::Query);
                }
                unsafe {
                    raw.cmd_begin_query(slot.buf.work(), q.vk_pool, q.index, q.flags);
                    raw.cmd_end_query(slot.buf.work(), q.vk_pool, q.index);
                }
            }
            OcclusionEnd::Primary => unsafe {
                raw.cmd_end_query(slot.buf.work(), q.vk_pool, q.index);
            },
            OcclusionEnd::Tail => {
                self.end_rendering_slot(slot);
                if !slot.lazy_barriers.is_empty() {
                    self.flush_lazy_barriers(slot, rendering::BarrierDomain::Query);
                }
                unsafe {
                    raw.cmd_end_query(slot.buf.work(), q.tail_pool, q.index);
                }
            }
        }
    }

    /// The pass under the occlusion query ended: counting goes on in its tail, begun outside so it spans later passes.
    pub(super) fn begin_occlusion_tail(&self, slot: &mut CmdListSlot) {
        let Some(q) = slot.active_occlusion else {
            return;
        };
        let Some(tail_pool) = self.timing.mark_tail(q.pool, q.index) else {
            self.warn_limited("occlusion query split by a render pass but its pool has no tail; later draws go uncounted");
            slot.active_occlusion = None;
            return;
        };
        unsafe {
            self.device
                .raw
                .cmd_reset_query_pool(slot.buf.work(), tail_pool, q.index, 1);
            self.device
                .raw
                .cmd_begin_query(slot.buf.work(), tail_pool, q.index, q.flags);
        }
        if let Some(active) = slot.active_occlusion.as_mut() {
            active.tail_pool = tail_pool;
        }
    }

    /// Writes a timestamp where it stands, inside a render pass too, emitting no barrier deferred past it: a slot that needs a reset no command may record here is refused (counted), never a split pass.
    pub fn cmd_write_timestamp(&self, cmd: CmdListHandle, pool: QueryPoolHandle, index: u32) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            note_no_list();
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.write_timestamp_in(&mut slot, cmd, pool, index, ListBuffer::work);
    }

    /// `buf` takes the buffer for it, and so says what the timestamp counts as.
    pub(super) fn write_timestamp_in(&self, slot: &mut CmdListSlot, cmd: CmdListHandle, pool: QueryPoolHandle, index: u32, buf: fn(&ListBuffer) -> vk::CommandBuffer) {
        let caps = self.timing.queue_queries(slot.queue);
        if !caps.timestamps {
            return;
        }
        match self.timing.begin_slot(pool, index, cmd, timestamp_cmd_reset_ok(caps, slot.rendering_active)) {
            None => slot.latch(CmdFault::QueryRange),
            Some(SlotBegin::Refused) => {
                self.warn_limited("timestamp refused: its slot needs a reset no command may record here (inside a render pass or on a transfer-only queue); it resolves as 0");
            }
            Some(SlotBegin::Use { pool: vk_pool, cmd_reset, .. }) => {
                slot.written_queries.push((pool, index));
                let buf = buf(&slot.buf);
                unsafe {
                    if cmd_reset {
                        self.device.raw.cmd_reset_query_pool(buf, vk_pool, index, 1);
                    }
                    self.device.raw.cmd_write_timestamp2(
                        buf,
                        vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                        vk_pool,
                        index,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_resolve_query_data(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        start: u32,
        count: u32,
        dst: BufferId,
        dst_offset: u64,
    ) {
        if count == 0 {
            return;
        }
        let Some(dst_entry) = self.resources.get_buffer(dst) else {
            self.fault_on(cmd, CmdFault::MissingBuffer);
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            note_no_list();
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let caps = self.timing.queue_queries(slot.queue);
        if !caps.commands {
            if kind != QueryKind::Timestamp || !caps.timestamps || dst_entry.mapped.is_none() {
                self.warn_limited("query resolve on a transfer-only queue needs timestamps into a mapped buffer; not resolved");
                return;
            }
            let Some(plan) = self.timing.record_resolve(pool, start, count) else {
                slot.latch(CmdFault::QueryRange);
                return;
            };
            self.timing.queue_host_read(cmd, &plan, start, dst, dst_offset);
            slot.resolved_queries.push((pool, start, count, plan.seq));
            return;
        }
        let Some(plan) = self.timing.record_resolve(pool, start, count) else {
            slot.latch(CmdFault::QueryRange);
            return;
        };
        self.end_rendering_slot(&mut slot);
        self.flush_lazy_barriers(&mut slot, rendering::BarrierDomain::Query);
        self.begin_work(&mut slot, || CardWork::QueryResolve);
        let label = queue_end_label(slot.queue);
        self.emit_slot_breadcrumb(&mut slot, label);
        let at = |i: u32| dst_offset + 8 * u64::from(i - start);
        for run in &plan.runs {
            match *run {
                ResolveRun::Copy(lo, hi) => unsafe {
                    self.device.raw.cmd_copy_query_pool_results(
                        slot.buf.work(),
                        plan.pool,
                        lo,
                        hi - lo,
                        dst_entry.buffer,
                        at(lo),
                        8,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    );
                },
                ResolveRun::Zero(lo, hi) => unsafe {
                    self.device.raw.cmd_fill_buffer(
                        slot.buf.work(),
                        dst_entry.buffer,
                        at(lo),
                        8 * u64::from(hi - lo),
                        0,
                    );
                },
            }
            crate::prof::note_work();
        }
        if !self.add_occlusion_tails(&mut slot, &plan, &dst_entry, dst_offset, start) {
            let (dst_stage, dst_access) =
                query_reader_masks(slot.queue, dst_entry.mapped.is_some());
            let bytes = 8 * u64::from(count);
            let size = if dst_entry.vk_size == 0 || dst_offset >= dst_entry.vk_size {
                vk::WHOLE_SIZE
            } else {
                bytes.min(dst_entry.vk_size - dst_offset)
            };
            let to_readers = vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::CLEAR)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(dst_entry.buffer)
                .offset(dst_offset)
                .size(size);
            self.enqueue_lazy_buffer_barrier(
                &mut slot,
                to_readers,
                crate::prof::BarrierSite::ResolveQuery,
            );
        }
        slot.resolved_queries.push((pool, start, count, plan.seq));
    }

    /// Records [`CountSum`]s into `dst` (see the ABI): pieces copied into scratch, halved in rounds of adds, then each total added onto its word.
    pub fn cmd_sum_counts(&self, cmd: CmdListHandle, dst: BufferId, sums: &[CountSum], pieces: &[CountPiece]) -> bool {
        if sums.is_empty() {
            return true;
        }
        let Some(plan) = plan_sums(sums, pieces) else {
            self.warn_limited("count sums refused: a piece range, a misaligned word or a word summed twice");
            return false;
        };
        let Some(dst_entry) = self.resources.get_buffer(dst).filter(|e| e.gpu_va != 0) else {
            return false;
        };
        let Some(sources) = pieces
            .iter()
            .map(|p| self.resources.get_buffer(p.src).map(|e| e.buffer))
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            note_no_list();
            return false;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if !self.timing.queue_queries(slot.queue).commands || slot.queue == QueueKind::Copy {
            return false;
        }
        let scratch = if plan.words == 0 {
            None
        } else {
            match self.query_scratch(&mut slot, (plan.words * 8).next_multiple_of(64)) {
                Some(s) => Some(s),
                None => {
                    self.warn_limited("count sums: no scratch with a GPU address; not summed");
                    return false;
                }
            }
        };
        self.end_rendering_slot(&mut slot);
        let has_accel = self.device.ext_accel_struct.is_some();
        let copy_and_compute = vk::PipelineStageFlags2::COPY
            | vk::PipelineStageFlags2::CLEAR
            | vk::PipelineStageFlags2::COMPUTE_SHADER;
        let storage =
            vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE;
        let pre_src_stage = slot
            .lazy_barriers
            .producer_stages_or(slot.queue, queue_gpu_stages(slot.queue, has_accel));
        let pre_barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(pre_src_stage)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(copy_and_compute)
            .dst_access_mask(
                vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE | storage,
            );
        self.enqueue_lazy_memory_barrier(
            &mut slot,
            pre_barrier,
            false,
            crate::prof::BarrierSite::SumCounts,
        );
        self.flush_lazy_barriers(&mut slot, rendering::BarrierDomain::Query);
        self.begin_work(&mut slot, || CardWork::Layer("occlusion count sums"));
        let raw = &self.device.raw;
        let barrier = |src_stage, src_access, dst_stage, dst_access| {
            let b = vk::MemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access);
            let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&b));
            crate::prof::note_barrier(crate::prof::BarrierSite::SumCounts, slot.buf.id(), &dep);
            unsafe {
                raw.cmd_pipeline_barrier2(slot.buf.work(), &dep);
            }
        };
        let (scratch_buf, scratch_va, base) = scratch.map_or((vk::Buffer::null(), 0, 0), |(s, off)| (s.buffer, s.gpu_va, off));
        for &(piece, word) in &plan.copies {
            let p = &pieces[piece];
            let region = vk::BufferCopy { src_offset: p.offset, dst_offset: base + 8 * word, size: 8 * u64::from(p.words) };
            unsafe { raw.cmd_copy_buffer(slot.buf.work(), sources[piece], scratch_buf, std::slice::from_ref(&region)) };
            crate::prof::note_work();
        }
        let mut wrote_base = false;
        for sum in sums {
            if let Some(value) = sum.base {
                wrote_base = true;
                unsafe {
                    raw.cmd_fill_buffer(slot.buf.work(), dst_entry.buffer, sum.dst_offset, 4, value as u32);
                    raw.cmd_fill_buffer(slot.buf.work(), dst_entry.buffer, sum.dst_offset + 4, 4, (value >> 32) as u32);
                }
                crate::prof::note_work();
            }
        }
        if !plan.rounds.is_empty() || !plan.totals.is_empty() {
            barrier(
                vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::CLEAR,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                storage,
            );
        }
        let at = |word: u64| scratch_va + base + 8 * word;
        for round in &plan.rounds {
            for &(into, from, words) in round {
                self.shaders.dispatch_query_sum(slot.buf.work(), at(into), at(from), words);
                crate::prof::note_work();
            }
            barrier(vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE, vk::PipelineStageFlags2::COMPUTE_SHADER, storage);
        }
        for &(sum, word) in &plan.totals {
            self.shaders
                .dispatch_query_sum(slot.buf.work(), dst_entry.gpu_va + sums[sum].dst_offset, at(word), 1);
            crate::prof::note_work();
        }
        let (post_src_stage, post_src_access) = match (wrote_base, !plan.totals.is_empty()) {
            (true, true) => (
                vk::PipelineStageFlags2::CLEAR | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            ),
            (true, false) => (
                vk::PipelineStageFlags2::CLEAR,
                vk::AccessFlags2::TRANSFER_WRITE,
            ),
            (false, true) => (
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            ),
            (false, false) => (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
        };
        let (dst_stage, dst_access) = query_reader_masks(slot.queue, dst_entry.mapped.is_some());
        let post_barrier = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(post_src_stage)
            .src_access_mask(post_src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(dst_entry.buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        self.enqueue_lazy_buffer_barrier(
            &mut slot,
            post_barrier,
            crate::prof::BarrierSite::SumCounts,
        );
        slot.invalidate_bindings();
        true
    }

    /// Query scratch is best effort: a refusal is the caller's local one and never latches the list.
    pub(super) fn query_scratch_with<E>(
        &self,
        slot: &mut CmdListSlot,
        need_bytes: u64,
        create: impl FnOnce(u64) -> Result<BufferId, E>,
    ) -> Option<(crate::resource::VkBufferEntry, u64)> {
        self.ensure_dispatch_scratch_with(slot, need_bytes, create)
            .ok()
            .filter(|(scratch, _)| scratch.gpu_va != 0)
    }

    fn query_scratch(
        &self,
        slot: &mut CmdListSlot,
        need_bytes: u64,
    ) -> Option<(crate::resource::VkBufferEntry, u64)> {
        self.query_scratch_with(slot, need_bytes, |bytes| self.create_dispatch_scratch(bytes))
    }

    /// Adds the tail counts of queries split by a render pass onto their resolved values in `dst`.
    fn add_occlusion_tails(
        &self,
        slot: &mut CmdListSlot,
        plan: &ResolvePlan,
        dst: &crate::resource::VkBufferEntry,
        dst_offset: u64,
        start: u32,
    ) -> bool {
        let Some(tail_pool) = plan.tail_pool.filter(|_| !plan.tails.is_empty()) else {
            return false;
        };
        let words: u64 = plan.tails.iter().map(|&(lo, hi)| u64::from(hi - lo)).sum();
        let scratch = self.query_scratch(slot, (words * 8).next_multiple_of(64));
        let Some((scratch, base)) = scratch.filter(|_| dst.gpu_va != 0) else {
            self.warn_limited("occlusion resolve: no GPU address for tail sums; split queries undercount");
            return false;
        };
        let raw = &self.device.raw;
        let mut off = base;
        for &(lo, hi) in &plan.tails {
            unsafe {
                raw.cmd_copy_query_pool_results(
                    slot.buf.work(),
                    tail_pool,
                    lo,
                    hi - lo,
                    scratch.buffer,
                    off,
                    8,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                );
            }
            off += 8 * u64::from(hi - lo);
            crate::prof::note_work();
        }
        let to_compute = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::CLEAR)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE);
        let dep_compute = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&to_compute));
        crate::prof::note_barrier(crate::prof::BarrierSite::OcclusionToCompute, slot.buf.id(), &dep_compute);
        unsafe { raw.cmd_pipeline_barrier2(slot.buf.work(), &dep_compute) };
        let mut off = base;
        for &(lo, hi) in &plan.tails {
            let dst_va = dst.gpu_va + dst_offset + 8 * u64::from(lo - start);
            self.shaders
                .dispatch_query_sum(slot.buf.work(), dst_va, scratch.gpu_va + off, hi - lo);
            crate::prof::note_work();
            off += 8 * u64::from(hi - lo);
        }
        let (dst_stage, dst_access) = query_reader_masks(slot.queue, dst.mapped.is_some());
        let to_readers = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(dst.buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        self.enqueue_lazy_buffer_barrier(
            slot,
            to_readers,
            crate::prof::BarrierSite::OcclusionToReaders,
        );
        slot.invalidate_bindings();
        true
    }

    pub fn cmd_begin_event(&self, cmd: CmdListHandle, name: &str) {
        let Some(ext) = self.device.ext_debug_utils.as_ref() else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            note_no_list();
            return;
        };
        let Ok(cstr) = CString::new(name) else {
            return;
        };
        let slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let label = vk::DebugUtilsLabelEXT::default().label_name(&cstr);
        unsafe {
            ext.cmd_begin_debug_utils_label(slot.buf.work(), &label);
        }
    }

    pub fn cmd_end_event(&self, cmd: CmdListHandle) {
        let Some(ext) = self.device.ext_debug_utils.as_ref() else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            note_no_list();
            return;
        };
        let slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            ext.cmd_end_debug_utils_label(slot.buf.work());
        }
    }

    pub fn cmd_set_marker(&self, cmd: CmdListHandle, name: &str) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            note_no_list();
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if !slot.cb.is_recording() {
            return;
        }
        self.emit_slot_breadcrumb(&mut slot, name);
        let Some(ext) = self.device.ext_debug_utils.as_ref() else {
            return;
        };
        let Ok(cstr) = CString::new(name) else {
            return;
        };
        let label = vk::DebugUtilsLabelEXT::default().label_name(&cstr);
        unsafe {
            ext.cmd_insert_debug_utils_label(slot.buf.work(), &label);
        }
    }
}

#[cfg(test)]
mod occlusion_phase_tests {
    use super::{OcclusionEnd, OcclusionPhase};

    enum Step {
        Draw(u64),
        Split,
    }

    /// Drives the phases like the recorder: (primary samples, tail samples, host queries begun, how it ends).
    fn record(rendering_at_begin: bool, steps: &[Step]) -> (u64, u64, u32, OcclusionEnd) {
        let mut rendering = rendering_at_begin;
        let mut phase = OcclusionPhase::begun(rendering);
        let mut begun = u32::from(phase == OcclusionPhase::InPass);
        let (mut primary, mut tail) = (0, 0);
        for step in steps {
            match *step {
                Step::Draw(samples) => {
                    if !rendering {
                        rendering = true;
                        begun += u32::from(phase.pass_begins());
                    }
                    match phase {
                        OcclusionPhase::InPass => primary += samples,
                        OcclusionPhase::Tail => tail += samples,
                        OcclusionPhase::Pending => panic!("a draw ran with the query still pending"),
                    }
                }
                Step::Split => {
                    if rendering {
                        rendering = false;
                        begun += u32::from(phase.pass_ends());
                    }
                }
            }
        }
        (primary, tail, begun, phase.end())
    }

    #[test]
    fn a_query_split_by_passes_counts_every_draw_across_its_segments() {
        use Step::*;
        let (primary, tail, begun, end) =
            record(true, &[Draw(256), Split, Draw(256), Split, Split, Draw(128), Draw(1)]);
        assert_eq!(primary + tail, 641, "the resolve adds the tail onto the primary");
        assert_eq!((primary, tail), (256, 385));
        assert_eq!(begun, 2, "one primary and one tail, however many splits follow");
        assert_eq!(end, OcclusionEnd::Tail);
    }

    #[test]
    fn a_query_begun_outside_a_pass_starts_in_the_first_pass() {
        use Step::*;
        let (primary, tail, begun, end) = record(false, &[Split, Draw(64), Draw(64)]);
        assert_eq!((primary, tail, begun), (128, 0, 1));
        assert_eq!(end, OcclusionEnd::Primary);
    }

    #[test]
    fn an_empty_query_is_ended_as_an_empty_begin_end_pair() {
        let (primary, tail, begun, end) = record(false, &[Step::Split]);
        assert_eq!((primary, tail, begun), (0, 0, 0));
        assert_eq!(end, OcclusionEnd::Empty, "begun and ended with no draws: available as 0");
    }

    #[test]
    fn a_tail_is_never_split_again() {
        let mut phase = OcclusionPhase::Tail;
        assert!(!phase.pass_ends());
        assert!(!phase.pass_begins());
        assert_eq!(phase, OcclusionPhase::Tail);
    }
}

#[cfg(test)]
mod sum_tests {
    use super::{SumPlan, plan_sums, timestamp_cmd_reset_ok};
    use crate::timing::QueueQueries;
    use vesuvite_gpu_abi::{BufferId, CountPiece, CountSum};

    fn piece(src: u32, word: u64, words: u32) -> CountPiece {
        CountPiece { src: BufferId::from_parts(src, 1), offset: word * 8, words }
    }

    /// Runs `plan` as the recorder does, on the CPU: copies, base fills, rounds of adds, then totals onto the words.
    fn run(plan: &SumPlan, sums: &[CountSum], pieces: &[CountPiece], src: &[Vec<u64>], dst: &mut [u64]) {
        let mut scratch = vec![0u64; plan.words as usize];
        for &(p, word) in &plan.copies {
            let piece = &pieces[p];
            let from = &src[piece.src.index() as usize][(piece.offset / 8) as usize..][..piece.words as usize];
            scratch[word as usize..][..piece.words as usize].copy_from_slice(from);
        }
        for s in sums {
            if let Some(base) = s.base {
                dst[(s.dst_offset / 8) as usize] = base;
            }
        }
        for round in &plan.rounds {
            let before = scratch.clone();
            for &(into, from, words) in round {
                for i in 0..u64::from(words) {
                    assert!(from + i >= into + u64::from(words), "an add reads a word the same round writes");
                    scratch[(into + i) as usize] += before[(from + i) as usize];
                }
            }
        }
        for &(sum, word) in &plan.totals {
            dst[(sums[sum].dst_offset / 8) as usize] += scratch[word as usize];
        }
    }

    #[test]
    fn sums_of_any_length_add_every_piece_onto_their_base() {
        let src = vec![(1..=600u64).collect::<Vec<_>>(), (1000..1600u64).collect::<Vec<_>>()];
        let pieces = vec![piece(0, 0, 1), piece(0, 4, 5), piece(1, 10, 3), piece(0, 100, 257), piece(1, 0, 0), piece(1, 500, 2)];
        let sums = vec![
            CountSum { dst_offset: 0, base: Some(0), pieces: 0..1 },
            CountSum { dst_offset: 8, base: None, pieces: 1..3 },
            CountSum { dst_offset: 24, base: Some(0), pieces: 3..5 },
            CountSum { dst_offset: 32, base: Some(1 << 20), pieces: 5..5 },
            CountSum { dst_offset: 40, base: None, pieces: 5..6 },
        ];
        let plan = plan_sums(&sums, &pieces).expect("a valid plan");
        let mut dst = vec![7u64; 6];
        run(&plan, &sums, &pieces, &src, &mut dst);
        let total = |p: &CountPiece| -> u64 { src[p.src.index() as usize][(p.offset / 8) as usize..][..p.words as usize].iter().sum() };
        assert_eq!(dst[0], total(&pieces[0]));
        assert_eq!(dst[1], 7 + total(&pieces[1]) + total(&pieces[2]), "no base: added onto the answer so far");
        assert_eq!(dst[2], 7, "not named: untouched");
        assert_eq!(dst[3], total(&pieces[3]));
        assert_eq!(dst[4], 1 << 20, "a base alone");
        assert_eq!(dst[5], 7 + total(&pieces[5]));
        assert_eq!(plan.rounds.len(), 9, "257 words halve to one in nine rounds");
    }

    #[test]
    fn a_word_summed_twice_a_misaligned_word_or_a_bad_range_is_refused() {
        let pieces = vec![piece(0, 0, 1)];
        let twice = [CountSum { dst_offset: 8, base: None, pieces: 0..1 }, CountSum { dst_offset: 8, base: Some(0), pieces: 0..0 }];
        assert!(plan_sums(&twice, &pieces).is_none());
        assert!(plan_sums(&[CountSum { dst_offset: 4, base: None, pieces: 0..1 }], &pieces).is_none());
        assert!(plan_sums(&[CountSum { dst_offset: 0, base: None, pieces: 0..2 }], &pieces).is_none());
        assert_eq!(plan_sums(&[], &pieces), Some(SumPlan::default()));
    }

    #[test]
    fn a_timestamp_inside_a_render_pass_never_records_a_reset() {
        let graphics = QueueQueries { timestamps: true, commands: true };
        let transfer = QueueQueries { timestamps: true, commands: false };
        assert!(timestamp_cmd_reset_ok(graphics, false));
        assert!(!timestamp_cmd_reset_ok(graphics, true), "a reset there would split the pass");
        assert!(!timestamp_cmd_reset_ok(transfer, false), "vkCmdResetQueryPool is illegal on a transfer-only family");
    }
}

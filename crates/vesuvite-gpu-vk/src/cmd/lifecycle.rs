use super::*;
use crate::rt::PostbuildRollback;

#[cfg(test)]
pub(super) static SLOT_LOCKS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static THREAD_SLOT_LOCKS: Cell<u64> = const { Cell::new(0) };
}

#[cfg(test)]
pub(super) fn thread_slot_locks() -> u64 {
    THREAD_SLOT_LOCKS.with(Cell::get)
}

#[cfg(test)]
thread_local! {
    pub(super) static RELEASED_RINGS: std::cell::RefCell<Vec<vk::CommandBuffer>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The first-use claims and alias rearms made by the lists admitted so far in one submit batch, in batch order.
#[derive(Default)]
pub(super) struct FirstUseBatch {
    ops: Vec<RecordedFirstUseOp>,
}

const RESUBMIT_WAIT_NS: u64 = 5_000_000_000;

/// Runs the fallible step that ends a recording, then `release`s its ring slots: a failed step leaves the recording resubmittable and its slots owned.
fn end_recording<T>(end: impl FnOnce() -> BackendResult<T>, release: impl FnOnce()) -> BackendResult<T> {
    let out = end()?;
    release();
    Ok(out)
}

/// Whether a submit that signals `value` may still run, given what its fence reached; an unknown fence is in flight.
pub(super) fn signal_in_flight(reached: Option<u64>, value: u64) -> bool {
    reached.is_none_or(|reached| reached < value)
}

pub(super) fn eds3_updates(
    prev: Option<&DynamicGraphicsState>,
    next: &DynamicGraphicsState,
    caps: crate::device::Eds3Caps,
) -> (Option<bool>, Option<vk::PolygonMode>) {
    let depth_clip = if caps.depth_clip
        && prev.is_none_or(|p| p.depth_clip_enable != next.depth_clip_enable)
    {
        Some(next.depth_clip_enable)
    } else {
        None
    };
    let polygon_mode = if caps.polygon_mode
        && prev.is_none_or(|p| p.polygon_mode != next.polygon_mode)
    {
        Some(next.polygon_mode)
    } else {
        None
    };
    (depth_clip, polygon_mode)
}

/// Whether a draw may come in a fresh recording on `queue`, and with it the draw state it relies on.
pub(super) fn needs_graphics_defaults(queue: QueueKind, helper: bool) -> bool {
    queue == QueueKind::Graphics && !helper
}

const DSV_READ_ONLY_DEPTH: u32 = 1;
const DSV_READ_ONLY_STENCIL: u32 = 2;

/// A read-only depth or stencil view masks the pipeline's writes to that plane, as D3D12 does; the masked state is the dirty key.
pub(super) fn mask_read_only_dsv(
    mut state: DynamicGraphicsState,
    depth: Option<&DsvDesc>,
) -> DynamicGraphicsState {
    let flags = depth.map_or(0, |dsv| dsv.flags);
    if flags & DSV_READ_ONLY_DEPTH != 0 {
        state.depth_write_enable = false;
    }
    if flags & DSV_READ_ONLY_STENCIL != 0 {
        state.stencil_write_mask = 0;
    }
    state
}

impl CmdListSlot {
    /// A fresh recording holds the draw state D3D12 opens a list with, but sends it only with the first graphics pipeline: sent here, it switches the card to graphics in compute-only lists too.
    pub(super) fn owe_graphics_defaults(&mut self) {
        self.dyn_defaults_dirty = needs_graphics_defaults(self.queue, self.helper);
    }

    /// A list on `queue` over `bundle`'s command buffer, `recording` when that buffer was begun.
    pub(super) fn new(queue: QueueKind, bundle: RecycledCmdPool, recording: bool) -> Self {
        CmdListSlot {
            queue,
            helper: false,
            pool: bundle.pool,
            room: bundle.room,
            buf: ListBuffer::new(bundle.buf),
            cb: if recording { CbState::Recording } else { CbState::Idle },
            rendering_active: false,
            active_render_extent: vk::Extent2D::default(),
            active_render_layers: 0,
            active_color_attachment_count: 0,
            render_targets: Vec::with_capacity(8),
            depth_target: None,
            bound_gfx: None,
            bound_gfx_handle: None,
            bound_compute: None,
            bound_compute_handle: None,
            parity_epoch: 0,
            parity_state: None,
            parity_bound_gfx: None,
            parity_bound_compute: None,
            last_dyn_state: None,
            last_depth_bias_force_unorm: None,
            primitive_restart_enabled: None,
            bound_set0_gfx: Set0Bind::Unbound,
            bound_set0_compute: Set0Bind::Unbound,
            desc_buffers_bound: false,
            gfx_push_dirty: true,
            compute_push_dirty: true,
            records_gfx: records::RecordsPush::NEW,
            records_compute: records::RecordsPush::NEW,
            last_push_range: None,
            push_seen: super::push_seen::PushSeen::NEW,
            vertex_buffers: Vec::new(),
            index_buffer: None,
            index_buffer_bound: false,
            vertex_sync: draws::VertexSync::NEW_RECORDING,
            topology: PrimitiveTopology::TRIANGLELIST.0,
            blend_constants: [0.0; 4],
            stencil_ref: 0,
            depth_bounds: (0.0, 1.0),
            dyn_defaults_dirty: false,
            active_occlusion: None,
            viewports: Vec::new(),
            scissors: Vec::new(),
            vp_dirty: false,
            scissor_dirty: false,
            dispatch_scratch: bundle.dispatch_scratch,
            dispatch_scratch_cursor: 0,
            dispatch_budget: bundle.dispatch_budget,
            dispatch_budget_zeroed: false,
            budget_back: bundle.budget_back,
            budget_back_recorded: false,
            split_dispatch_args: Vec::new(),
            written_queries: Vec::new(),
            resolved_queries: Vec::new(),
            prev_queries: Vec::new(),
            list_resets: Vec::new(),
            scratch_mem_barriers: Vec::new(),
            scratch_img_barriers: Vec::new(),
            scratch_buf_barriers: Vec::new(),
            lazy_barriers: rendering::LazyBarrierState::default(),
            watched: None,
            cmd_scope: None,
            rp_scope: None,
            last_marker_id: 0,
            retain: RecordingRetain::new(),
            first_use_ops: Vec::new(),
            depends_on_first_use: Vec::new(),
            guests: guest::Guests::NONE,
            fault: None,
        }
    }
}

pub(super) fn lock_slot_not_submitting<'a>(
    lists: &'a CmdSlotTable<CmdListSlot>,
    notify: &SubmitNotify,
    cmd: CmdListHandle,
) -> Option<CmdSlotGuard<'a>> {
    loop {
        let slot = lists.lock(cmd, cmd_parts)?;
        if !slot.cb.is_submitting() {
            return Some(slot);
        }
        let seen = notify.snapshot();
        drop(slot);
        notify.wait_changed(seen);
    }
}

pub(super) fn remove_slot_not_submitting(
    lists: &CmdSlotTable<CmdListSlot>,
    notify: &SubmitNotify,
    cmd: CmdListHandle,
) -> Option<CmdListSlot> {
    loop {
        match lists.remove_if(cmd, cmd_parts, |slot| {
            if slot.cb.is_submitting() {
                Err(notify.snapshot())
            } else {
                Ok(())
            }
        }) {
            Ok(slot) => return slot,
            Err(seen) => notify.wait_changed(seen),
        }
    }
}

impl CmdManager {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: Arc<VkDevice>,
        resources: Arc<ResourceStore>,
        descriptors: Arc<DescriptorManager>,
        pipelines: Arc<PipelineManager>,
        rt: Arc<RtManager>,
        shaders: Arc<InternalShaders>,
        timing: Arc<TimingManager>,
        prof: Arc<GpuProfiler>,
    ) -> BackendResult<Self> {
        // Its zero shows in the fault table.
        list_buffer::UNNOTED.register();
        let init_fence = device.create_fence(0)?;
        let mut fallback_fences = [FenceHandle::from_parts(0, 0); 3];
        for (i, slot) in fallback_fences.iter_mut().enumerate() {
            match device.create_fence(0) {
                Ok(f) => *slot = f,
                Err(err) => {
                    for prev in &fallback_fences[..i] {
                        device.destroy_fence(*prev);
                    }
                    device.destroy_fence(init_fence);
                    return Err(err);
                }
            }
        }
        let limits = unsafe {
            device
                .instance
                .instance
                .get_physical_device_properties(device.instance.physical_device)
                .limits
        };
        Ok(Self {
            device,
            resources,
            descriptors,
            pipelines,
            rt,
            shaders,
            timing,
            prof,
            lists: CmdSlotTable::new(),
            submit_notify: SubmitNotify::new(),
            pool_cache: Mutex::new(CmdPoolCache {
                free: [Vec::new(), Vec::new(), Vec::new()],
                deferred: VecDeque::new(),
            }),
            init_state: Mutex::new(InitCmdState {
                fence: init_fence,
                next_seq: 1,
                fallback_fences,
                fallback_seqs: [1; 3],
                last_init_seq: 0,
                queue_synced: [0; 3],
                in_flight: VecDeque::new(),
                free: Vec::new(),
            }),
            max_framebuffer_width: limits.max_framebuffer_width.max(1),
            max_framebuffer_height: limits.max_framebuffer_height.max(1),
            max_framebuffer_layers: limits.max_framebuffer_layers.max(1),
            warn_budget: AtomicU32::new(16),
        })
    }

    pub(super) fn warn_limited(&self, msg: impl std::fmt::Display) {
        if self
            .warn_budget
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .is_ok()
        {
            tracing::warn!(target: "vesuvite_gpu_vk::cmd", "{msg}");
        }
    }

    #[inline]
    pub(super) fn lock_slot(&self, cmd: CmdListHandle) -> Option<CmdSlotGuard<'_>> {
        self.lists.lock(cmd, cmd_parts)
    }

    #[inline]
    pub(super) fn with_slot_mut_locked<R>(
        &self,
        cmd: CmdListHandle,
        f: impl FnOnce(&mut CmdListSlot) -> R,
    ) -> Option<R> {
        #[cfg(test)]
        {
            SLOT_LOCKS.fetch_add(1, Ordering::Relaxed);
            THREAD_SLOT_LOCKS.with(|c| c.set(c.get() + 1));
        }
        self.lists.with_mut(cmd, cmd_parts, f)
    }

    #[inline]
    pub(super) fn with_slot_mut<R>(
        &self,
        cmd: CmdListHandle,
        f: impl FnOnce(&mut CmdListSlot) -> R,
    ) -> Option<R> {
        let _alive = self.device.try_live_read()?;
        self.with_slot_mut_locked(cmd, f)
    }

    #[inline]
    pub(super) fn get_slot(&self, cmd: CmdListHandle) -> Option<CmdSlotProxy<'_>> {
        let alive = self.device.try_live_read()?;
        self.lock_slot(cmd).map(|guard| CmdSlotProxy {
            guard: Cell::new(Some(guard)),
            _alive: Some(alive),
        })
    }

    pub(super) fn emit_slot_breadcrumb(&self, slot: &mut CmdListSlot, label: &str) -> u32 {
        if !crate::diag::breadcrumbs_enabled() {
            return 0;
        }
        // Breadcrumb buffer is EXCLUSIVE; skip vkCmdFillBuffer on a dedicated transfer queue family.
        let skip_fill = slot.rendering_active
            || (slot.queue == QueueKind::Copy && self.device.has_dedicated_copy_queue());
        let id = self
            .device
            .emit_breadcrumb_for_cmd(slot.buf.work(), slot.buf.id().as_raw(), skip_fill, label);
        slot.last_marker_id = id;
        id
    }

    pub(super) fn emit_op_breadcrumb(
        &self,
        slot: &mut CmdListSlot,
        op: crate::diag::OpKind,
        arg_va: u64,
        arg_off: u64,
        max_count: u32,
    ) {
        let id = self.emit_op_marker(slot, op);
        self.record_op_bound(slot, id, op, arg_va, arg_off, max_count);
    }

    pub(super) fn emit_op_marker(&self, slot: &mut CmdListSlot, op: crate::diag::OpKind) -> u32 {
        if !crate::diag::breadcrumbs_enabled() {
            return 0;
        }
        self.emit_slot_breadcrumb(slot, crate::diag::BoundSnap::op_label(op))
    }

    pub(super) fn record_op_bound(
        &self,
        slot: &CmdListSlot,
        id: u32,
        op: crate::diag::OpKind,
        arg_va: u64,
        arg_off: u64,
        max_count: u32,
    ) {
        if id == 0 {
            return;
        }
        let is_compute = matches!(
            op,
            crate::diag::OpKind::Dispatch | crate::diag::OpKind::IndirectDirect
        ) || (op == crate::diag::OpKind::ExecIndirect
            && slot.bound_compute_handle.is_some()
            && !slot.rendering_active);
        let words = slot.records_words(is_compute);
        let snap = crate::diag::BoundSnap {
            op,
            gfx_pso: slot.bound_gfx_handle.map_or(0, |p| p.index()),
            compute_pso: slot.bound_compute_handle.map_or(0, |p| p.index()),
            rt0: slot.render_targets.first().and_then(Option::as_ref).map_or(0, |t| t.id.raw()),
            rt_count: slot.render_targets.len().min(u8::MAX as usize) as u8,
            depth: slot.depth_target.as_ref().map_or(0, |t| t.id.raw()),
            extent: (
                slot.active_render_extent.width,
                slot.active_render_extent.height,
            ),
            globals_bda: u64::from(words[0]) | u64::from(words[1]) << 32,
            root1_bda: 0,
            root2_bda: 0,
            ud0: [words[4], words[5], words[6], words[7]],
            arg_va,
            arg_off,
            max_count,
        };
        self.device.diag.record_bound(id, snap);
    }

    pub(super) fn forbid_dedicated_copy_image_op(&self, queue: QueueKind, op: &str) -> bool {
        let forbidden = queue == QueueKind::Copy && self.device.has_dedicated_copy_queue();
        debug_assert!(
            !forbidden,
            "{op} on dedicated QueueKind::Copy violates SHARING_MODE_EXCLUSIVE image ownership"
        );
        if forbidden {
            self.warn_limited(format_args!(
                "skipping {op} on dedicated QueueKind::Copy: images are SHARING_MODE_EXCLUSIVE to graphics family"
            ));
        }
        forbidden
    }

    /// `buf`'s recording is reset, replaced or destroyed: its internal descriptor sets and postbuild query slots free once its last submit is done.
    fn release_rings(&self, buf: vk::CommandBuffer) {
        #[cfg(test)]
        RELEASED_RINGS.with(|r| r.borrow_mut().push(buf));
        self.shaders.ring_released(buf);
        self.rt.postbuild_released(buf);
    }

    /// The recording ends (reset, destroy or discard): what it still holds for a submit that never came goes back: first-use claims, list-start resets, host reads and query writes.
    fn release_recording(&self, slot: &mut CmdListSlot, cmd: CmdListHandle) {
        slot.restore_first_use_ops();
        self.cancel_list_resets(slot, cmd);
        self.timing.cancel_host_reads(cmd);
        if !slot.written_queries.is_empty() {
            let written = std::mem::take(&mut slot.written_queries);
            self.timing.cancel_written(&written);
        }
        if !slot.resolved_queries.is_empty() {
            let resolved = std::mem::take(&mut slot.resolved_queries);
            self.timing.cancel_resolved(&resolved);
        }
    }

    pub(super) fn is_submit_in_flight(&self, submit: Option<(FenceHandle, u64)>) -> bool {
        let Some((fence, value)) = submit else {
            return false;
        };
        if self.device.diag.is_device_lost() {
            return false;
        }
        signal_in_flight(crate::vk_backend::fence_progress(&self.device, fence), value)
    }

    /// Guards a submit of `slot`: it must be free of latched faults, closed, not already submitting, its internal descriptor sets its own, its last submit done, `queue` the one its guests' work is for, and each first use it relies on committed or claimed by a list earlier in `batch`.
    pub(super) fn admit_submit(
        &self,
        slot: &mut CmdListSlot,
        queue: QueueKind,
        batch: &mut FirstUseBatch,
    ) -> BackendResult<Option<PostbuildRollback>> {
        slot.guests.admit(queue)?;
        if slot.fault.is_some() {
            return Err(BackendError::InvalidArgument(
                "submit of a recording that latched a fault; record it again".to_owned(),
            ));
        }
        if !slot.first_use_ready(&batch.ops) {
            return Err(BackendError::InvalidArgument(
                "submit of a recording whose barriers rely on a first-use transition or alias rearm no earlier list in the batch or on the GPU makes; record it again".to_owned(),
            ));
        }
        if self.shaders.ring_revoked(slot.buf.id()) {
            return Err(BackendError::InvalidArgument(
                "resubmit of a finished recording whose internal descriptor sets were reused; reset it first".to_owned(),
            ));
        }
        slot.cb = match slot.cb.reserve_submit(|sig| !self.is_submit_in_flight(Some(sig))) {
            Ok(next) => next,
            Err(cb_state::CbError::StillPending((fence, value)))
                if matches!(self.device.fence_wait_cpu(fence, value, RESUBMIT_WAIT_NS), Ok(true)) =>
            {
                slot.cb
                    .complete()
                    .reserve_submit(|_| true)
                    .expect("completed command list reserves submit")
            }
            Err(e) => return Err(BackendError::InvalidArgument(e.message())),
        };
        let rollback = self.rt.postbuild_resubmit(slot.buf.id()).map_err(|()| {
            slot.cb = slot.cb.abort_submit();
            BackendError::InvalidArgument(
                "resubmit of a finished recording whose postbuild query slots were reused; reset it first".to_owned(),
            )
        })?;
        batch.ops.extend(slot.first_use_ops.iter().map(|(_, op)| op.clone()));
        Ok(rollback)
    }

    pub(super) fn destroy_pool_bundle(&self, bundle: RecycledCmdPool) {
        if let Some((buf_id, _)) = bundle.dispatch_scratch {
            self.resources.destroy_buffer(buf_id);
        }
        if let Some(buf_id) = bundle.dispatch_budget {
            self.resources.destroy_buffer(buf_id);
        }
        if let Some(buf_id) = bundle.budget_back {
            self.resources.destroy_buffer(buf_id);
        }
        unsafe {
            self.device.raw.destroy_command_pool(bundle.pool, None);
        }
        crate::prof::note_pool_destroyed(crate::prof::PoolKind::Title);
    }

    fn inspect_completed_slot(&self, slot: &mut CmdListSlot, budget_back: Option<BufferId>) {
        if slot.cb.last_submit().is_some()
            && !self.device.diag.is_device_lost()
            && slot.budget_back_recorded
        {
            self.read_budget_back(budget_back);
        }
        slot.budget_back_recorded = false;
    }

    pub(super) fn reap_deferred_retires(&self) {
        self.drain_query_host_reads();
        let mut pending = {
            let mut cache = self.pool_cache.lock().unwrap_or_else(|e| e.into_inner());
            if cache.deferred.is_empty() {
                return;
            }
            std::mem::take(&mut cache.deferred)
        };
        let lost = self.device.diag.is_device_lost();
        let mut fence_vals: Vec<(FenceHandle, Option<u64>)> = Vec::new();
        let mut fence_in_flight = |fence: FenceHandle, value: u64| {
            if lost {
                return false;
            }
            let cur = if let Some(&(_, v)) = fence_vals.iter().find(|(f, _)| *f == fence) {
                v
            } else {
                let v = crate::vk_backend::fence_progress(&self.device, fence);
                fence_vals.push((fence, v));
                v
            };
            signal_in_flight(cur, value)
        };
        let mut ready = Vec::new();
        let mut keep = VecDeque::new();
        while let Some(item) = pending.pop_front() {
            if fence_in_flight(item.fence, item.value) {
                keep.push_back(item);
            } else {
                ready.push(item);
            }
        }
        if !keep.is_empty() {
            let mut cache = self.pool_cache.lock().unwrap_or_else(|e| e.into_inner());
            if cache.deferred.is_empty() {
                cache.deferred = keep;
            } else {
                while let Some(item) = keep.pop_back() {
                    cache.deferred.push_front(item);
                }
            }
        }
        if ready.is_empty() {
            return;
        }
        let mut drop_flights = Vec::new();
        for item in &mut ready {
            if !lost && item.read_budget {
                self.read_budget_back(item.bundle.budget_back);
            }
            if !item.flight.is_empty() {
                drop_flights.push(std::mem::take(&mut item.flight));
            }
        }
        let mut overflow = Vec::new();
        {
            let mut cache = self.pool_cache.lock().unwrap_or_else(|e| e.into_inner());
            for item in ready {
                let bucket = &mut cache.free[queue_index(item.queue)];
                if bucket.len() < MAX_RECYCLED_CMD_POOLS {
                    bucket.push(item.bundle);
                } else {
                    overflow.push(item.bundle);
                }
            }
        }
        for bundle in overflow {
            self.destroy_pool_bundle(bundle);
        }
        drop(drop_flights);
    }

    pub(super) fn acquire_cmd_pool(&self, queue: QueueKind) -> BackendResult<RecycledCmdPool> {
        let cached = {
            let mut cache = self.pool_cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.free[queue_index(queue)].pop()
        };
        if let Some(mut bundle) = cached {
            let flags = bundle.room.reset();
            if let Err(e) = unsafe {
                self.device
                    .raw
                    .reset_command_pool(bundle.pool, flags)
            } {
                self.destroy_pool_bundle(bundle);
                return Err(vk_err("reset_command_pool", e));
            }
            return Ok(bundle);
        }
        let family = self.device.queue(queue).family;
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { self.device.raw.create_command_pool(&pool_info, None) }
            .map_err(|e| vk_err("create_command_pool", e))?;
        crate::prof::note_pool_created(crate::prof::PoolKind::Title);
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let buf = match unsafe { self.device.raw.allocate_command_buffers(&alloc_info) } {
            Ok(bufs) => bufs[0],
            Err(e) => {
                unsafe { self.device.raw.destroy_command_pool(pool, None) };
                crate::prof::note_pool_destroyed(crate::prof::PoolKind::Title);
                return Err(vk_err("allocate_command_buffers", e));
            }
        };
        Ok(RecycledCmdPool {
            pool,
            room: Default::default(),
            buf,
            dispatch_scratch: None,
            dispatch_budget: None,
            budget_back: None,
        })
    }

    pub(super) fn recycle_or_destroy_pool(&self, queue: QueueKind, bundle: RecycledCmdPool) {
        let overflow = {
            let mut cache = self.pool_cache.lock().unwrap_or_else(|e| e.into_inner());
            let bucket = &mut cache.free[queue_index(queue)];
            if bucket.len() < MAX_RECYCLED_CMD_POOLS {
                bucket.push(bundle);
                None
            } else {
                Some(bundle)
            }
        };
        if let Some(old) = overflow {
            self.destroy_pool_bundle(old);
        }
    }

    pub fn drain_retired_pipelines(&self) {
        let mut drained = Vec::new();
        self.lists.for_each_mut(|slot| {
            if !slot.retain.is_empty() {
                drained.push(slot.retain.take());
            }
        });
        let mut drained_flights = Vec::new();
        {
            let mut cache = self.pool_cache.lock().unwrap_or_else(|e| e.into_inner());
            for item in &mut cache.deferred {
                if !item.flight.is_empty() {
                    drained_flights.push(std::mem::take(&mut item.flight));
                }
            }
        }
        drop(drained);
        drop(drained_flights);
    }

    pub(super) fn commit_submitted_slot(&self, h: CmdListHandle, sig: Option<cb_state::Signal>) {
        self.with_slot_mut(h, |slot| {
            slot.commit_first_use_ops();
            slot.guests.submitted();
            slot.cb = slot.cb.commit_submit(sig);
            if let Some(s) = sig {
                self.shaders.ring_submitted(slot.buf.id(), s);
                self.rt.postbuild_submitted(slot.buf.id(), s);
            }
            if !slot.list_resets.is_empty() {
                let resets = std::mem::take(&mut slot.list_resets);
                self.timing.settle_list_start_resets(h, &resets, sig);
            }
            slot.prev_queries.clear();
            self.timing.submit_host_reads(h, sig);
            if !slot.written_queries.is_empty() || !slot.resolved_queries.is_empty() {
                let written = std::mem::take(&mut slot.written_queries);
                let resolved = std::mem::take(&mut slot.resolved_queries);
                self.timing.mark_queries_submitted(&written, &resolved, sig);
                slot.prev_queries.extend_from_slice(&written);
            }
        });
    }

    pub fn create_cmd_list(
        &self,
        queue: QueueKind,
        initially_open: bool,
    ) -> BackendResult<CmdListHandle> {
        self.create_list(queue, initially_open, false)
    }

    pub fn create_helper_cmd_list(&self, queue: QueueKind) -> BackendResult<CmdListHandle> {
        self.create_list(queue, true, true)
    }

    fn create_list(
        &self,
        queue: QueueKind,
        initially_open: bool,
        helper: bool,
    ) -> BackendResult<CmdListHandle> {
        let Some(_alive) = self.device.try_live_read() else {
            return Err(BackendError::DeviceLost("create_cmd_list: device shut down".into()));
        };
        let bundle = self.acquire_cmd_pool(queue)?;
        if initially_open {
            let begin = vk::CommandBufferBeginInfo::default();
            if let Err(e) = unsafe { self.device.raw.begin_command_buffer(bundle.buf, &begin) } {
                self.recycle_or_destroy_pool(queue, bundle);
                return Err(vk_err("begin_command_buffer", e));
            }
        }
        let mut slot = CmdListSlot::new(queue, bundle, initially_open);
        slot.helper = helper;
        if initially_open {
            slot.begin_parity_recording(PipelineManager::parity_enabled());
            slot.owe_graphics_defaults();
            let label = queue_begin_label(slot.queue);
            self.emit_slot_breadcrumb(&mut slot, label);
            crate::prof::inc_cmd_bufs();
            crate::prof::note_cmd_begin();
            self.begin_list_scope(&mut slot);
        }
        let handle = self.lists.insert(CmdListHandle::from_parts, slot);
        Ok(handle)
    }

    pub(super) fn apply_dynamic_graphics_state(&self, slot: &mut CmdListSlot, state: DynamicGraphicsState) {
        let depth = slot.depth_target.as_ref();
        let state = mask_read_only_dsv(state, depth.map(|t| &t.desc));
        let force_unorm = depth_bias_force_unorm(
            self.device.depth_stencil_formats.d24s8,
            depth.map(|t| &t.desc),
            || depth.map(|t| t.image.entry().desc.format),
        );
        if slot.last_dyn_state == Some(state) && slot.last_depth_bias_force_unorm == Some(force_unorm) {
            return;
        }
        let raw = &self.device.raw;
        let prev = slot.last_dyn_state;
        let (depth_clip, polygon_mode) = eds3_updates(prev.as_ref(), &state, self.device.eds3);
        unsafe {
            if let Some(ext) = self.device.ext_eds3.as_ref() {
                if let Some(enable) = depth_clip {
                    ext.cmd_set_depth_clip_enable(slot.buf.work(), enable);
                }
                if let Some(mode) = polygon_mode {
                    ext.cmd_set_polygon_mode(slot.buf.work(), mode);
                }
            }
            if prev.is_none_or(|p| p.cull_mode != state.cull_mode) {
                raw.cmd_set_cull_mode(slot.buf.work(), state.cull_mode);
            }
            if prev.is_none_or(|p| p.front_face != state.front_face) {
                raw.cmd_set_front_face(slot.buf.work(), state.front_face);
            }
            if prev.is_none_or(|p| p.depth_bias_enable != state.depth_bias_enable) {
                raw.cmd_set_depth_bias_enable(slot.buf.work(), state.depth_bias_enable);
            }
            if depth_bias_dirty(
                prev.as_ref(),
                &state,
                slot.last_depth_bias_force_unorm,
                force_unorm,
            ) {
                self.device.cmd_set_depth_bias(
                    slot.buf.work(),
                    state.depth_bias_constant,
                    state.depth_bias_clamp,
                    state.depth_bias_slope,
                    force_unorm,
                );
            }
            if prev.is_none_or(|p| p.depth_test_enable != state.depth_test_enable) {
                raw.cmd_set_depth_test_enable(slot.buf.work(), state.depth_test_enable);
            }
            if prev.is_none_or(|p| p.depth_write_enable != state.depth_write_enable) {
                raw.cmd_set_depth_write_enable(slot.buf.work(), state.depth_write_enable);
            }
            if prev.is_none_or(|p| p.depth_compare_op != state.depth_compare_op) {
                raw.cmd_set_depth_compare_op(slot.buf.work(), state.depth_compare_op);
            }
            if self.device.caps.depth_bounds
                && prev.is_none_or(|p| p.depth_bounds_test_enable != state.depth_bounds_test_enable)
            {
                raw.cmd_set_depth_bounds_test_enable(slot.buf.work(), state.depth_bounds_test_enable);
            }
            if prev.is_none_or(|p| p.stencil_test_enable != state.stencil_test_enable) {
                raw.cmd_set_stencil_test_enable(slot.buf.work(), state.stencil_test_enable);
            }
            if prev.is_none_or(|p| p.stencil_front != state.stencil_front) {
                raw.cmd_set_stencil_op(
                    slot.buf.work(),
                    vk::StencilFaceFlags::FRONT,
                    state.stencil_front.fail_op,
                    state.stencil_front.pass_op,
                    state.stencil_front.depth_fail_op,
                    state.stencil_front.compare_op,
                );
            }
            if prev.is_none_or(|p| p.stencil_back != state.stencil_back) {
                raw.cmd_set_stencil_op(
                    slot.buf.work(),
                    vk::StencilFaceFlags::BACK,
                    state.stencil_back.fail_op,
                    state.stencil_back.pass_op,
                    state.stencil_back.depth_fail_op,
                    state.stencil_back.compare_op,
                );
            }
            if prev.is_none_or(|p| p.stencil_compare_mask != state.stencil_compare_mask) {
                raw.cmd_set_stencil_compare_mask(
                    slot.buf.work(),
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    state.stencil_compare_mask,
                );
            }
            if prev.is_none_or(|p| p.stencil_write_mask != state.stencil_write_mask) {
                raw.cmd_set_stencil_write_mask(
                    slot.buf.work(),
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    state.stencil_write_mask,
                );
            }
        }
        slot.last_dyn_state = Some(state);
        slot.last_depth_bias_force_unorm = Some(force_unorm);
    }

    pub fn open_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
        self.open_list(cmd, false)
    }

    pub fn open_helper_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
        self.open_list(cmd, true)
    }

    fn open_list(&self, cmd: CmdListHandle, helper: bool) -> BackendResult<()> {
        let Some(_alive) = self.device.try_live_read() else {
            return Err(BackendError::DeviceLost("open_cmd_list: device shut down".into()));
        };
        let Some(mut slot) = lock_slot_not_submitting(&self.lists, &self.submit_notify, cmd) else {
            return Err(BackendError::InvalidHandle("cmd_list"));
        };
        let mut drop_retain = RecordingRetain::new();
        let res = self.open_slot_locked(cmd, helper, &mut slot, &mut drop_retain, |buf| self.begin_buffer(buf));
        drop(slot);
        drop(drop_retain);
        res
    }

    /// The profile's time over the whole buffer, where it is on: its timestamps are commands, so a list it times is always sent.
    fn begin_list_scope(&self, slot: &mut CmdListSlot) {
        slot.cmd_scope = self.prof.begin_cmdbuf_scope(slot.buf.id(), slot.queue);
        if slot.cmd_scope.is_some() {
            slot.buf.work();
        }
    }

    fn begin_buffer(&self, buf: vk::CommandBuffer) -> BackendResult<()> {
        let begin = vk::CommandBufferBeginInfo::default();
        unsafe { self.device.raw.begin_command_buffer(buf, &begin) }.map_err(|e| vk_err("begin_command_buffer", e))
    }

    /// `begin` is [`Self::begin_buffer`]; where it fails the list holds no recording any more.
    pub(super) fn open_slot_locked(
        &self,
        cmd: CmdListHandle,
        helper: bool,
        slot: &mut CmdListSlot,
        drop_retain: &mut RecordingRetain,
        begin: impl FnOnce(vk::CommandBuffer) -> BackendResult<()>,
    ) -> BackendResult<()> {
        self.release_recording(slot, cmd);
        let old_buf = slot.buf.id();
        if let Some((fence, value)) =
            slot.cb.pending().filter(|&s| self.is_submit_in_flight(Some(s)))
        {
            let new_bundle =
                end_recording(|| self.acquire_cmd_pool(slot.queue), || self.release_rings(old_buf))?;
            let flight = slot.retain.flight_ref();
            slot.retain.reset();
            let old_bundle = RecycledCmdPool {
                pool: std::mem::replace(&mut slot.pool, new_bundle.pool),
                room: std::mem::replace(&mut slot.room, new_bundle.room),
                buf: std::mem::replace(&mut slot.buf, ListBuffer::new(new_bundle.buf)).id(),
                dispatch_scratch: std::mem::replace(
                    &mut slot.dispatch_scratch,
                    new_bundle.dispatch_scratch,
                ),
                dispatch_budget: std::mem::replace(
                    &mut slot.dispatch_budget,
                    new_bundle.dispatch_budget,
                ),
                budget_back: std::mem::replace(&mut slot.budget_back, new_bundle.budget_back),
            };
            self.pool_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .deferred
                .push_back(DeferredCmdRetire {
                    fence,
                    value,
                    queue: slot.queue,
                    bundle: old_bundle,
                    flight,
                    read_budget: slot.budget_back_recorded,
                });
            slot.dispatch_scratch_cursor = 0;
        } else {
            let budget_back = slot.budget_back;
            self.inspect_completed_slot(slot, budget_back);
            slot.dispatch_scratch_cursor = 0;
            let (pool, flags) = (slot.pool, slot.room.reset());
            end_recording(
                || unsafe {
                    self.device
                        .raw
                        .reset_command_pool(pool, flags)
                        .map_err(|e| vk_err("reset_command_pool", e))
                },
                || self.release_rings(old_buf),
            )?;
            *drop_retain = slot.retain.take();
        }
        // Not ahead of the steps above: where one fails, the old recording can still be submitted.
        slot.cb = CbState::Idle;
        slot.guests.dropped();
        begin(slot.buf.id())?;
        slot.buf.emptied();
        slot.reset_state();
        slot.helper = helper;
        slot.cb = slot.cb.begin();
        slot.begin_parity_recording(PipelineManager::parity_enabled());
        self.record_list_start_resets(slot, cmd);
        slot.owe_graphics_defaults();
        let label = queue_begin_label(slot.queue);
        self.emit_slot_breadcrumb(slot, label);
        crate::prof::inc_cmd_bufs();
        crate::prof::note_cmd_begin();
        self.begin_list_scope(slot);
        Ok(())
    }

    pub fn close_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
        let Some(_alive) = self.device.try_live_read() else {
            return Err(BackendError::DeviceLost("close_cmd_list: device shut down".into()));
        };
        self.with_slot_mut(cmd, |slot| {
            if !slot.cb.is_recording() {
                return Ok(());
            }
            self.finish_occlusion(slot);
            self.end_rendering_slot(slot);
            self.finish_lazy_barriers_on_end(slot);
            if cfg!(feature = "diagnostics") {
                self.record_budget_back(slot);
            }
            let label = queue_end_label(slot.queue);
            self.emit_slot_breadcrumb(slot, label);
            if let Some(q_start) = slot.cmd_scope.take() {
                self.prof
                    .end_cmdbuf_scope(slot.buf.work(), slot.queue, Some(q_start));
            }
            self.finish_lazy_barriers_on_end(slot);
            self.end_watch(slot);
            slot.buf.ends();
            push_seen::forget(slot.buf.id());
            unsafe {
                self.device
                    .raw
                    .end_command_buffer(slot.buf.id())
                    .map_err(|e| vk_err("end_command_buffer", e))?;
            }
            slot.cb = slot.cb.end();
            slot.seal_parity_recording();
            Ok(())
        })
        .ok_or(BackendError::InvalidHandle("cmd_list"))?
    }

    /// The recording's first refusal, or `MissingImage` once a first-use claim its barriers relied on was given back.
    pub(crate) fn cmd_fault(&self, cmd: CmdListHandle) -> Option<vesuvite_gpu_abi::CmdFault> {
        self.with_slot_mut(cmd, |slot| {
            slot.fault
                .or_else(|| slot.first_use_revoked().then_some(vesuvite_gpu_abi::CmdFault::MissingImage))
        })
        .flatten()
    }

    /// Drops a recording the host refused to submit: a never-submitted one gives back its first-use claims, set0 pin, ring leases and query writes, turns unsubmittable, and lets go of its targets and retained objects.
    pub fn discard_cmd_list(&self, cmd: CmdListHandle) {
        // Held until the last of the pictures is let go; where the device is ending, its end drops the recording.
        let Some(_alive) = self.device.try_live_read() else {
            return;
        };
        let Some(mut slot) = lock_slot_not_submitting(&self.lists, &self.submit_notify, cmd) else {
            return;
        };
        if slot.cb.is_recording() || slot.cb.last_submit().is_some() {
            return;
        }
        self.release_recording(&mut slot, cmd);
        slot.guests.dropped();
        self.release_rings(slot.buf.id());
        slot.cb = CbState::Idle;
        slot.discard_parity_recording();
        let targets = std::mem::take(&mut slot.render_targets);
        let depth = slot.depth_target.take();
        let released = slot.retain.take();
        drop(slot);
        drop((targets, depth, released));
    }

    pub fn destroy_cmd_list(&self, cmd: CmdListHandle) {
        let Some(_alive) = self.device.try_live_read() else {
            return;
        };
        if let Some(mut slot) = remove_slot_not_submitting(&self.lists, &self.submit_notify, cmd) {
            self.release_recording(&mut slot, cmd);
            slot.guests.dropped();
            slot.discard_parity_recording();
            slot.cmd_scope = None;
            slot.rp_scope = None;
            self.release_rings(slot.buf.id());
            push_seen::forget(slot.buf.id());
            let bundle = RecycledCmdPool {
                pool: slot.pool,
                room: std::mem::take(&mut slot.room),
                buf: slot.buf.id(),
                dispatch_scratch: slot.dispatch_scratch.take(),
                dispatch_budget: slot.dispatch_budget.take(),
                budget_back: slot.budget_back.take(),
            };
            if let Some((fence, value)) =
                slot.cb.pending().filter(|&s| self.is_submit_in_flight(Some(s)))
            {
                let flight = slot.retain.flight_ref();
                slot.retain.reset();
                self.pool_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .deferred
                    .push_back(DeferredCmdRetire {
                        fence,
                        value,
                        queue: slot.queue,
                        bundle,
                        flight,
                        read_budget: slot.budget_back_recorded,
                    });
            } else {
                self.inspect_completed_slot(&mut slot, bundle.budget_back);
                let old_retain = slot.retain.take();
                self.recycle_or_destroy_pool(slot.queue, bundle);
                drop(old_retain);
            }
        }
    }

    /// Resets the last submit's not-yet-host-resettable query slots first thing, so beginning them never breaks a pass.
    fn record_list_start_resets(&self, slot: &mut CmdListSlot, cmd: CmdListHandle) {
        if !self.timing.queue_queries(slot.queue).commands || slot.prev_queries.is_empty() {
            return;
        }
        let mut prev = std::mem::take(&mut slot.prev_queries);
        self.timing
            .list_start_resets(cmd, &mut prev, &mut slot.list_resets);
        slot.prev_queries = prev;
        for &(_, vk_pool, first, count) in &slot.list_resets {
            unsafe {
                self.device
                    .raw
                    .cmd_reset_query_pool(slot.buf.work(), vk_pool, first, count);
            }
        }
    }

    /// Reads the transfer-only queues' timestamp resolves whose submits have run into their buffers.
    pub fn drain_query_host_reads(&self) {
        self.timing
            .drain_host_reads(|id| self.resources.get_buffer(id).and_then(|e| e.mapped));
    }

    /// The recording is discarded unsubmitted: its list-start resets never run.
    fn cancel_list_resets(&self, slot: &mut CmdListSlot, cmd: CmdListHandle) {
        if !slot.list_resets.is_empty() {
            let resets = std::mem::take(&mut slot.list_resets);
            self.timing
                .settle_list_start_resets(cmd, &resets, None);
        }
    }

    pub fn raw_cmd_buf(&self, cmd: CmdListHandle) -> Option<vk::CommandBuffer> {
        self.with_slot_mut(cmd, |slot| slot.buf.work())
    }

    pub fn dispatch_scratch_buffers(
        &self,
        cmd: CmdListHandle,
    ) -> Option<(Option<BufferId>, Option<BufferId>)> {
        self.with_slot_mut(cmd, |slot| {
            (
                slot.dispatch_scratch.map(|(id, _)| id),
                slot.dispatch_budget,
            )
        })
    }

    /// `what` is the layer's name for the work recorded behind this on the raw command buffer.
    pub fn end_rendering_and_invalidate(&self, cmd: CmdListHandle, what: &'static str) {
        let Some(_alive) = self.device.try_live_read() else {
            return;
        };
        self.with_slot_mut(cmd, |slot| self.begin_layer(slot, what));
    }

    pub(super) fn begin_layer(&self, slot: &mut CmdListSlot, what: &'static str) {
        self.end_rendering_slot(slot);
        self.flush_lazy_barriers(slot, rendering::BarrierDomain::Any);
        self.begin_work(slot, || CardWork::Layer(what));
        slot.invalidate_bindings();
        // The upscaler pushes what it likes, and tells nobody.
        push_seen::foreign(slot.buf.id(), what);
    }
}

#[cfg(test)]
mod read_only_dsv_tests {
    use super::*;

    fn writer() -> DynamicGraphicsState {
        DynamicGraphicsState {
            depth_test_enable: true,
            depth_write_enable: true,
            stencil_test_enable: true,
            stencil_write_mask: 0xFF,
            ..DynamicGraphicsState::default()
        }
    }

    fn dsv(flags: u32) -> DsvDesc {
        DsvDesc { flags, ..DsvDesc::default() }
    }

    #[test]
    fn writable_or_absent_dsv_keeps_the_pipeline_state() {
        assert_eq!(mask_read_only_dsv(writer(), None), writer());
        assert_eq!(mask_read_only_dsv(writer(), Some(&dsv(0))), writer());
    }

    #[test]
    fn read_only_planes_mask_only_their_own_writes() {
        let depth_ro = mask_read_only_dsv(writer(), Some(&dsv(DSV_READ_ONLY_DEPTH)));
        assert!(!depth_ro.depth_write_enable && depth_ro.depth_test_enable);
        assert_eq!(depth_ro.stencil_write_mask, 0xFF);
        let stencil_ro = mask_read_only_dsv(writer(), Some(&dsv(DSV_READ_ONLY_STENCIL)));
        assert!(stencil_ro.depth_write_enable);
        assert_eq!(stencil_ro.stencil_write_mask, 0);
        assert!(stencil_ro.stencil_test_enable);
        let both = mask_read_only_dsv(writer(), Some(&dsv(DSV_READ_ONLY_DEPTH | DSV_READ_ONLY_STENCIL)));
        assert!(!both.depth_write_enable);
        assert_eq!(both.stencil_write_mask, 0);
    }

    #[test]
    fn the_read_only_flags_change_the_dirty_key() {
        let writable = mask_read_only_dsv(writer(), Some(&dsv(0)));
        let read_only = mask_read_only_dsv(writer(), Some(&dsv(DSV_READ_ONLY_DEPTH)));
        assert_ne!(Some(writable), Some(read_only), "switching to a read-only DSV must re-emit the depth write state");
        let reader = DynamicGraphicsState { depth_write_enable: false, ..writer() };
        assert_eq!(mask_read_only_dsv(reader, Some(&dsv(0))), mask_read_only_dsv(reader, Some(&dsv(DSV_READ_ONLY_DEPTH))));
    }
}

#[cfg(test)]
mod signal_tests {
    use super::signal_in_flight;

    #[test]
    fn unknown_fence_keeps_its_submit_in_flight() {
        assert!(signal_in_flight(None, 1));
        assert!(signal_in_flight(None, 0));
    }

    #[test]
    fn reached_counter_retires_the_submit() {
        assert!(signal_in_flight(Some(4), 5));
        assert!(!signal_in_flight(Some(5), 5));
        assert!(!signal_in_flight(Some(9), 5));
    }
}

#[cfg(test)]
mod end_recording_tests {
    use super::end_recording;
    use vesuvite_gpu_abi::BackendError;
    use std::cell::Cell;

    #[test]
    fn a_failed_reopen_step_keeps_the_old_recordings_ring_slots() {
        let released = Cell::new(0u32);
        let failed = end_recording::<()>(
            || Err(BackendError::OutOfMemory("create_command_pool".into())),
            || released.set(released.get() + 1),
        );
        assert!(failed.is_err());
        assert_eq!(released.get(), 0, "a recording that survives a failed reopen keeps its ring slots");
        let order = Cell::new(Vec::new());
        let ok = end_recording(
            || {
                order.set(vec!["end"]);
                Ok(7)
            },
            || {
                let mut o = order.take();
                o.push("release");
                order.set(o);
            },
        );
        assert_eq!(ok.ok(), Some(7));
        assert_eq!(order.take(), ["end", "release"]);
    }
}

fn depth_bias_force_unorm(
    d24s8_supported: bool,
    dsv: Option<&DsvDesc>,
    image_format: impl FnOnce() -> Option<DxgiFormat>,
) -> bool {
    if d24s8_supported {
        return false;
    }
    let Some(dsv) = dsv else {
        return false;
    };
    let fmt = if dsv.format.0 != 0 {
        dsv.format
    } else {
        image_format().unwrap_or(DxgiFormat::UNKNOWN)
    };
    crate::resource::is_d24s8_dxgi(fmt)
}

fn depth_bias_dirty(
    prev_state: Option<&DynamicGraphicsState>,
    state: &DynamicGraphicsState,
    prev_force_unorm: Option<bool>,
    force_unorm: bool,
) -> bool {
    prev_force_unorm != Some(force_unorm)
        || prev_state.is_none_or(|p| {
            p.depth_bias_constant != state.depth_bias_constant
                || p.depth_bias_clamp != state.depth_bias_clamp
                || p.depth_bias_slope != state.depth_bias_slope
        })
}

#[cfg(test)]
mod depth_bias_state_tests {
    use super::{depth_bias_dirty, depth_bias_force_unorm};
    use crate::pipeline::DynamicGraphicsState;
    use vesuvite_gpu_abi::{DsvDesc, DxgiFormat};

    fn dsv(format: DxgiFormat) -> DsvDesc {
        DsvDesc { format, ..DsvDesc::default() }
    }

    #[test]
    fn force_unorm_triggers_only_for_d24s8_when_native_d24s8_is_absent() {
        let d24 = dsv(DxgiFormat(45));
        let d32 = dsv(DxgiFormat::D32_FLOAT);
        let unknown = dsv(DxgiFormat::UNKNOWN);

        assert!(!depth_bias_force_unorm(true, Some(&d24), || unreachable!()));
        assert!(!depth_bias_force_unorm(false, None, || unreachable!()));
        assert!(depth_bias_force_unorm(false, Some(&d24), || unreachable!()));
        assert!(!depth_bias_force_unorm(false, Some(&d32), || unreachable!()));
        assert!(depth_bias_force_unorm(false, Some(&unknown), || Some(DxgiFormat(45))));
        assert!(!depth_bias_force_unorm(false, Some(&unknown), || Some(DxgiFormat::D32_FLOAT)));
        assert!(!depth_bias_force_unorm(false, Some(&unknown), || None));
    }

    #[test]
    fn depth_bias_dirty_tracks_both_factors_and_force_unorm_changes() {
        let state = DynamicGraphicsState {
            depth_bias_enable: true,
            depth_bias_constant: 2.0,
            depth_bias_clamp: 0.0,
            depth_bias_slope: 1.5,
            ..DynamicGraphicsState::default()
        };
        assert!(depth_bias_dirty(None, &state, None, false));
        assert!(depth_bias_dirty(Some(&state), &state, None, false));
        assert!(!depth_bias_dirty(Some(&state), &state, Some(false), false));
        assert!(depth_bias_dirty(Some(&state), &state, Some(false), true));
        assert!(depth_bias_dirty(Some(&state), &state, Some(true), false));
        let changed = DynamicGraphicsState { depth_bias_slope: 2.0, ..state };
        assert!(depth_bias_dirty(Some(&state), &changed, Some(true), true));
    }
}

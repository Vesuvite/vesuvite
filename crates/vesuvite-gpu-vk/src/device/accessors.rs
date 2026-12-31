use super::*;
use crate::program::Program;

impl VkDevice {
    pub fn host_query_reset(&self) -> bool {
        self.has_host_query_reset
    }

    pub(crate) fn cmd_set_depth_bias(
        &self,
        cmd: vk::CommandBuffer,
        constant_factor: f32,
        clamp: f32,
        slope_factor: f32,
        force_unorm: bool,
    ) {
        if let Some(ext) = self.ext_depth_bias_control.as_ref()
            && let Some(mut rep) =
                depth_bias_representation_info(self.depth_bias_control, force_unorm)
        {
            let info = vk::DepthBiasInfoEXT::default()
                .depth_bias_constant_factor(constant_factor)
                .depth_bias_clamp(clamp)
                .depth_bias_slope_factor(slope_factor)
                .push_next(&mut rep);
            unsafe {
                (ext.fp().cmd_set_depth_bias2_ext)(cmd, &info);
            }
            return;
        }
        unsafe {
            self.raw
                .cmd_set_depth_bias(cmd, constant_factor, clamp, slope_factor);
        }
    }

    pub fn max_update_after_bind_descriptors(&self) -> u32 {
        self.max_update_after_bind_descriptors_in_all_pools
    }

    pub fn has_dedicated_copy_queue(&self) -> bool {
        self.copy_queue.family != self.graphics_queue.family
    }

    pub fn buffer_sharing_families(&self) -> Option<[u32; 2]> {
        self.has_dedicated_copy_queue()
            .then_some([self.graphics_queue.family, self.copy_queue.family])
    }

    pub fn queue(&self, kind: QueueKind) -> &QueueSlot {
        match kind {
            QueueKind::Graphics => &self.graphics_queue,
            QueueKind::Compute => {
                if self.compute_queue.family == self.graphics_queue.family
                    && self.compute_queue.index == self.graphics_queue.index
                {
                    &self.graphics_queue
                } else {
                    &self.compute_queue
                }
            }
            QueueKind::Copy => {
                if self.copy_queue.family == self.graphics_queue.family
                    && self.copy_queue.index == self.graphics_queue.index
                {
                    &self.graphics_queue
                } else if self.copy_queue.family == self.compute_queue.family
                    && self.copy_queue.index == self.compute_queue.index
                {
                    &self.compute_queue
                } else {
                    &self.copy_queue
                }
            }
        }
    }

    pub fn create_fence(&self, initial_value: u64) -> BackendResult<FenceHandle> {
        let Some(_alive) = self.try_live_read() else {
            return Err(BackendError::DeviceLost("vkCreateSemaphore: device shut down".into()));
        };
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(initial_value);
        let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        let sem = unsafe { self.raw.create_semaphore(&create_info, None) }
            .map_err(|e| vk_err("vkCreateSemaphore", e))?;
        let handle = self.fences.insert(FenceHandle::from_parts, sem);
        if crate::pipeline::PipelineManager::parity_enabled() {
            self.qfot_tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .note_semaphore_initial(sem.as_raw(), handle.generation(), initial_value);
        }
        Ok(handle)
    }

    /// Destroys `fence`, keeping its last value so batches that signalled it still read as finished. One whose value cannot be read stays until the device goes.
    pub fn destroy_fence(&self, fence: FenceHandle) {
        let Some(_alive) = self.try_live_read() else {
            return;
        };
        match self.read_fence(fence) {
            FenceRead::At(value) => self.book.tombs().bury(fence, value),
            FenceRead::Failed(_) => return,
            FenceRead::Buried(_) | FenceRead::Gone | FenceRead::Lost => {}
        }
        if let Some(sem) = self.fences.remove(fence, |h| (h.index(), h.generation())) {
            if crate::pipeline::PipelineManager::parity_enabled() {
                self.qfot_tracker
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .on_fence_destroyed(sem.as_raw(), fence.generation());
            }
            unsafe { self.raw.destroy_semaphore(sem, None) };
        }
    }

    pub fn fence_semaphore(&self, fence: FenceHandle) -> Option<vk::Semaphore> {
        self.fences.get(fence, |h| (h.index(), h.generation()))
    }

    pub fn fence_completed_value(&self, fence: FenceHandle) -> u64 {
        let Some(val) = self.fence_value_raw(fence) else {
            return 0;
        };
        self.busy_tracker.on_fence_observed(fence, val);
        val
    }

    pub fn fence_wait_cpu(
        &self,
        fence: FenceHandle,
        value: u64,
        timeout_ns: u64,
    ) -> BackendResult<bool> {
        let Some(_alive) = self.try_live_read() else {
            return Err(BackendError::DeviceLost("vkWaitSemaphores: device shut down".into()));
        };
        let sem = self
            .fence_semaphore(fence)
            .ok_or(BackendError::InvalidHandle("fence"))?;
        let sems = [sem];
        let vals = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        match unsafe { self.raw.wait_semaphores(&info, timeout_ns) } {
            Ok(()) => {
                self.busy_tracker.on_fence_observed(fence, value);
                Ok(true)
            }
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.dump_gpu_hang_diagnostics_for(vesuvite_gpu_abi::HangReason::DeviceLost);
                Err(vk_err("vkWaitSemaphores", vk::Result::ERROR_DEVICE_LOST))
            }
            Err(e) => Err(vk_err("vkWaitSemaphores", e)),
        }
    }

    /// A ticket for one batch on `kind`'s line: every tracked submit, bind and signal goes through one.
    pub fn reserve_batch(&self, kind: QueueKind) -> BatchTicket<'_> {
        self.book.reserve(kind)
    }

    pub fn fence_book_id(&self) -> u64 {
        self.book.id
    }

    /// Owned reservation token on `owner[kind]`'s line; dropping without commit cancels the serial.
    pub fn reserve_submit(&self, kind: QueueKind) -> BackendResult<SubmitReservation> {
        let Some(_alive) = self.try_live_read() else {
            return Err(BackendError::DeviceLost("reserve_submit: device shut down".into()));
        };
        Ok(self.book.reserve_token(kind))
    }

    pub(crate) fn validate_reserved_batch(
        &self,
        reserved: Vec<SubmitReservation>,
    ) -> BackendResult<Option<SubmitTicket<'static>>> {
        validate_reserved_tokens(self.book.id, self.book.owner, reserved)
    }

    /// Exclusive use of `kind`'s `VkQueue` until the turn submits or drops.
    pub fn queue_turn(&self, kind: QueueKind) -> QueueTurn<'_> {
        let slot = &self.queue(kind).queue;
        let Some(alive) = self.try_live_read() else {
            return QueueTurn {
                device: self,
                queue: kind,
                slot,
                raw: None,
                _alive: None,
                sparse_bridge: SparseBridgeWaitCache::default(),
            };
        };
        QueueTurn {
            device: self,
            queue: kind,
            slot,
            raw: Some(slot.lock().unwrap_or_else(|e| e.into_inner())),
            _alive: Some(alive),
            sparse_bridge: SparseBridgeWaitCache::default(),
        }
    }

    /// Submits `batch` under `ticket` on its own queue's turn; `tracked` must be one of `batch.signals`.
    pub fn submit_batch(
        &self,
        ticket: BatchTicket<'_>,
        batch: &Submit2<'_>,
        tracked: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        self.submit_ticket_with_accept(SubmitTicket::Local(ticket), batch, tracked, || {})
    }

    pub(crate) fn submit_ticket_with_accept(
        &self,
        ticket: SubmitTicket<'_>,
        batch: &Submit2<'_>,
        tracked: Option<(FenceHandle, u64)>,
        on_accepted: impl FnOnce(),
    ) -> BackendResult<()> {
        let queue = ticket.queue();
        let mut turn = self.queue_turn(queue);
        turn.submit2_ticket_with_accept(ticket, batch, tracked, on_accepted)
    }

    pub(crate) fn submit_ticket_with_accept_parity(
        &self,
        ticket: SubmitTicket<'_>,
        batch: &Submit2<'_>,
        tracked: Option<(FenceHandle, u64)>,
        parity_admitted: bool,
        on_accepted: impl FnOnce(),
    ) -> BackendResult<()> {
        let queue = ticket.queue();
        let qfot = if parity_admitted {
            QfotSubmitMode::Admitted { barriers: Vec::new() }
        } else {
            QfotSubmitMode::Disabled
        };
        let mut turn = self.queue_turn(queue);
        turn.submit2_ticket_with_qfot_accept(ticket, batch, tracked, qfot, |_| on_accepted())
    }

    #[cfg(test)]
    pub(crate) fn queue_owners(&self) -> [usize; 3] {
        self.book.owner
    }

    pub(crate) fn submitted_values(&self) -> [u64; 3] {
        self.book.values(|line| line.submitted)
    }

    pub(crate) fn completed_values(&self) -> [u64; 3] {
        if self.diag.is_device_lost() {
            return self.book.values(QueueLine::lose);
        }
        let mut seen: Vec<(FenceHandle, Option<u64>)> = Vec::new();
        let mut progress = |fence: FenceHandle| {
            if let Some(&(_, value)) = seen.iter().find(|(f, _)| *f == fence) {
                return value;
            }
            let value = self.fence_progress(fence);
            seen.push((fence, value));
            value
        };
        self.book.values(|line| line.advance(&mut progress))
    }

    /// What `fence` reached: its live counter, else its value when it was destroyed; None unknown (in flight).
    pub(crate) fn fence_progress(&self, fence: FenceHandle) -> Option<u64> {
        self.fence_value_raw(fence).or_else(|| self.book.tombs().value(fence))
    }

    /// Submits `batch` on `turn`'s `VkQueue`, settling `ticket` before `on_accepted` runs.
    pub(super) fn submit2_on_with_accept(
        &self,
        ticket: SubmitTicket<'_>,
        tracked: Option<(FenceHandle, u64)>,
        batch: &Submit2<'_>,
        turn: &mut QueueTurn<'_>,
        qfot: QfotSubmitMode,
        on_accepted: impl FnOnce(Option<u64>),
    ) -> BackendResult<()> {
        let kind = ticket.queue();
        let Submit2 { cmd_bufs, waits, signals, bin_waits, bin_signals } = *batch;
        let (auto_lease, bridge_leases, qfot_barriers, qfot_active, inherited_waits, inherited_pins) =
            resolve_qfot_submit_with_bridge(qfot, &mut turn.sparse_bridge, bin_waits, || {
                if crate::pipeline::PipelineManager::parity_enabled() {
                    crate::pipeline::PipelineManager::parity_try_lease()
                } else {
                    None
                }
            });
        let mut wait_pin_guard = QfotWaitPinGuard {
            device: self,
            pins: inherited_pins,
        };
        let mut qfot_waits = if qfot_active {
            let mut out = Vec::with_capacity(waits.len() + inherited_waits.len());
            out.extend(inherited_waits);
            out
        } else {
            Vec::new()
        };
        let mut qfot_signals = if qfot_active { Vec::with_capacity(signals.len()) } else { Vec::new() };
        const INLINE_SUBMIT: usize = 16;
        let wait_total = waits.len() + bin_waits.len();
        let mut wait_stack = [vk::SemaphoreSubmitInfo::default(); INLINE_SUBMIT];
        let mut wait_heap = Vec::new();
        let mut wait_len = 0usize;
        if wait_total > INLINE_SUBMIT {
            wait_heap.reserve(wait_total);
        }
        for &(fence, value) in waits {
            let sem = self
                .fence_semaphore(fence)
                .ok_or(BackendError::InvalidHandle("fence"))?;
            if qfot_active {
                qfot_waits.push(QfotTimelineOp {
                    semaphore: sem.as_raw(),
                    generation: fence.generation(),
                    value,
                    stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS.as_raw(),
                    initial_satisfied: None,
                });
            }
            let info = vk::SemaphoreSubmitInfo::default()
                .semaphore(sem)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            if wait_total > INLINE_SUBMIT {
                wait_heap.push(info);
            } else {
                wait_stack[wait_len] = info;
                wait_len += 1;
            }
        }
        for &(sem, stage) in bin_waits {
            let info = vk::SemaphoreSubmitInfo::default()
                .semaphore(sem)
                .stage_mask(stage);
            if wait_total > INLINE_SUBMIT {
                wait_heap.push(info);
            } else {
                wait_stack[wait_len] = info;
                wait_len += 1;
            }
        }
        let wait_slice = if wait_total > INLINE_SUBMIT {
            wait_heap.as_slice()
        } else {
            &wait_stack[..wait_len]
        };

        let mut cmd_stack = [vk::CommandBufferSubmitInfo::default(); INLINE_SUBMIT];
        let mut cmd_heap = Vec::new();
        if cmd_bufs.len() > INLINE_SUBMIT {
            cmd_heap.reserve(cmd_bufs.len());
            for &cb in cmd_bufs {
                cmd_heap.push(vk::CommandBufferSubmitInfo::default().command_buffer(cb));
            }
        } else {
            for (i, &cb) in cmd_bufs.iter().enumerate() {
                cmd_stack[i] = vk::CommandBufferSubmitInfo::default().command_buffer(cb);
            }
        }
        let cmd_slice = if cmd_bufs.len() > INLINE_SUBMIT {
            cmd_heap.as_slice()
        } else {
            &cmd_stack[..cmd_bufs.len()]
        };

        let signal_total = signals.len() + bin_signals.len();
        let mut signal_stack = [vk::SemaphoreSubmitInfo::default(); INLINE_SUBMIT];
        let mut signal_heap = Vec::new();
        let mut signal_len = 0usize;
        if signal_total > INLINE_SUBMIT {
            signal_heap.reserve(signal_total);
        }
        for &(fence, value) in signals {
            let sem = self
                .fence_semaphore(fence)
                .ok_or(BackendError::InvalidHandle("fence"))?;
            if qfot_active {
                qfot_signals.push(QfotTimelineOp {
                    semaphore: sem.as_raw(),
                    generation: fence.generation(),
                    value,
                    stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS.as_raw(),
                    initial_satisfied: None,
                });
            }
            let info = vk::SemaphoreSubmitInfo::default()
                .semaphore(sem)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            if signal_total > INLINE_SUBMIT {
                signal_heap.push(info);
            } else {
                signal_stack[signal_len] = info;
                signal_len += 1;
            }
        }
        for &sem in bin_signals {
            let info = vk::SemaphoreSubmitInfo::default()
                .semaphore(sem)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            if signal_total > INLINE_SUBMIT {
                signal_heap.push(info);
            } else {
                signal_stack[signal_len] = info;
                signal_len += 1;
            }
        }
        let signal_slice = if signal_total > INLINE_SUBMIT {
            signal_heap.as_slice()
        } else {
            &signal_stack[..signal_len]
        };

        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(wait_slice)
            .command_buffer_infos(cmd_slice)
            .signal_semaphore_infos(signal_slice);

        if qfot_active && !qfot_waits.is_empty() {
            self.begin_qfot_wait_capture(&mut qfot_waits, &mut wait_pin_guard.pins);
        }

        let already_lost = self.diag.is_device_lost();
        let sent = std::time::Instant::now();
        let res = unsafe { self.raw.queue_submit2(turn.vk_queue(), &[submit], vk::Fence::null()) };
        super::submit_clock::SUBMIT_CLOCK.note(cmd_bufs.len(), sent, sent.elapsed());
        super::submit_parts::inside(super::submit_parts::Part::Driver, sent);
        let q_slot = self.queue(kind);
        let q_family = q_slot.family;
        let q_index = q_slot.index;
        if res.is_ok() {
            self.submit_counts.submitted(wait_total);
        }
        let res = settle_then_accept(ticket, tracked, res, || {
            let accepted_ordinal = if qfot_active {
                let ordinal = self.next_qfot_submit_ordinal();
                let sub = QfotSubmission {
                    id: QfotSubmitId {
                        queue_family: q_family,
                        queue_index: q_index,
                        ordinal,
                    },
                    waits: qfot_waits,
                    signals: qfot_signals,
                    barriers: qfot_barriers,
                };
                self.record_qfot_submission_at(sub, crate::pipeline::PipelineManager::parity_sink());
                Some(ordinal)
            } else {
                None
            };
            on_accepted(accepted_ordinal);
        });
        drop(wait_pin_guard);
        drop(auto_lease);
        drop(bridge_leases);
        let rec = (!(already_lost && res == Err(vk::Result::ERROR_DEVICE_LOST))).then(|| {
            self.submit_record(
                kind,
                cmd_bufs,
                waits,
                signals,
                bin_waits.len(),
                bin_signals.len(),
                res,
            )
        });
        let in_flight = (res.is_ok() && !cmd_bufs.is_empty()).then_some((kind, signals));
        self.busy_tracker.record_ring_and_submit(rec, in_flight);
        match res {
            Ok(()) => {
                if !cmd_bufs.is_empty() {
                    crate::prof::inc_submits(cmd_bufs.len() as u64);
                }
                Ok(())
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                turn.dump_device_lost();
                Err(vk_err("vkQueueSubmit2", vk::Result::ERROR_DEVICE_LOST))
            }
            Err(e) => Err(vk_err("vkQueueSubmit2", e)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn submit_record(
        &self,
        kind: QueueKind,
        cmd_bufs: &[vk::CommandBuffer],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
        bin_waits: usize,
        bin_signals: usize,
        res: Result<(), vk::Result>,
    ) -> crate::diag::SubmitRecord {
        use crate::diag::{REC_CMDS, REC_SEMS, SubmitRecord};
        let mut rec = SubmitRecord {
            queue: kind as usize as u8,
            cmd_count: cmd_bufs.len() as u32,
            wait_count: waits.len() as u32,
            wait_more: waits.len().saturating_sub(REC_SEMS) as u32,
            signal_count: signals.len() as u32,
            signal_more: signals.len().saturating_sub(REC_SEMS) as u32,
            bin_waits: bin_waits as u32,
            bin_signals: bin_signals as u32,
            submit_seq: self.diag.last_submit_seq(),
            last_marker_id: self.diag.last_marker_id(),
            result_raw: res.err().map_or(0, |e| e.as_raw()),
            ..Default::default()
        };
        for (dst, cmd) in rec.cmds.iter_mut().zip(cmd_bufs.iter().take(REC_CMDS)) {
            *dst = cmd.as_raw();
        }
        for (dst, w) in rec.waits.iter_mut().zip(waits) {
            *dst = Some(*w);
        }
        for (dst, s) in rec.signals.iter_mut().zip(signals) {
            *dst = Some(*s);
        }
        rec
    }

    pub fn format_supports_rt_uav(&self, vk_fmt: vk::Format) -> bool {
        if vk_fmt == vk::Format::UNDEFINED {
            return false;
        }
        let props = unsafe {
            self.instance
                .instance
                .get_physical_device_format_properties(self.instance.physical_device, vk_fmt)
        };
        props.optimal_tiling_features.contains(
            vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::STORAGE_IMAGE,
        )
    }

    pub fn format_supports_typed_uav_load(&self, vk_fmt: vk::Format) -> bool {
        if vk_fmt == vk::Format::UNDEFINED {
            return false;
        }
        let props = unsafe {
            self.instance
                .instance
                .get_physical_device_format_properties(self.instance.physical_device, vk_fmt)
        };
        props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
            || props
                .buffer_features
                .contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER)
    }

    /// Whether a storage image (or, with `is_buffer`, texel buffer) view of `vk_fmt` can be read and written without a SPIR-V format.
    pub fn storage_without_format_support(&self, vk_fmt: vk::Format, is_buffer: bool) -> (bool, bool) {
        if vk_fmt == vk::Format::UNDEFINED {
            return (false, false);
        }
        let mut props3 = vk::FormatProperties3::default();
        let mut props2 = vk::FormatProperties2::default().push_next(&mut props3);
        unsafe {
            self.instance.instance.get_physical_device_format_properties2(
                self.instance.physical_device,
                vk_fmt,
                &mut props2,
            );
        }
        let features2 = if is_buffer { props3.buffer_features } else { props3.optimal_tiling_features };
        format_features_support_storage_without_format(
            features2,
            self.caps.storage_image_read_without_format,
            self.caps.storage_image_write_without_format,
            listed_without_shader_storage_format(vk_fmt),
            is_buffer,
        )
    }

    #[allow(dead_code)]
    pub(crate) fn link_caps(&self) -> vesuvite_gpu_abi::parity::LinkCaps {
        vesuvite_gpu_abi::parity::LinkCaps {
            maintenance4: self.maintenance4,
            independent_interpolation: self.gpl_independent_interpolation,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn parity_storage_without_format_support(
        &self,
        format: vk::Format,
        is_buffer: bool,
    ) -> (bool, bool) {
        {
            let cache = self
                .parity_format_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(&cached) = cache.get(&(format, is_buffer)) {
                return cached;
            }
        }
        let support = self.storage_without_format_support(format, is_buffer);
        self.parity_format_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert((format, is_buffer), support);
        support
    }

    #[allow(dead_code)]
    pub(crate) fn next_qfot_submit_ordinal(&self) -> u64 {
        self.submit_ordinal.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub(crate) fn begin_qfot_wait_capture(
        &self,
        waits: &mut [QfotTimelineOp],
        pins: &mut Vec<(u64, u32)>,
    ) {
        if waits.is_empty() {
            return;
        }
        self.qfot_tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .begin_wait_capture(waits, pins);
    }

    pub(crate) fn release_qfot_wait_pins(&self, pins: &[(u64, u32)]) {
        if pins.is_empty() {
            return;
        }
        self.qfot_tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .release_wait_pins(pins);
    }

    pub(crate) fn record_qfot_submission_at(
        &self,
        sub: QfotSubmission,
        sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
    ) {
        if !crate::pipeline::PipelineManager::parity_enabled() {
            return;
        }
        self.qfot_tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .record_submission(sub, sink);
    }

    #[allow(dead_code)]
    pub(crate) fn record_qfot_submission_raw(
        &self,
        queue_family: u32,
        queue_index: u32,
        waits: Vec<QfotTimelineOp>,
        signals: Vec<QfotTimelineOp>,
        barriers: Vec<QfotBarrier>,
        sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
    ) {
        if !vesuvite_gpu_abi::parity::global_parity_enabled() {
            return;
        }
        let ordinal = self.next_qfot_submit_ordinal();
        let sub = QfotSubmission {
            id: QfotSubmitId {
                queue_family,
                queue_index,
                ordinal,
            },
            waits,
            signals,
            barriers,
        };
        self.qfot_tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .record_submission(sub, sink);
    }

    #[allow(dead_code)]
    pub(crate) fn record_qfot_submission(
        &self,
        queue: QueueKind,
        waits: Vec<QfotTimelineOp>,
        signals: Vec<QfotTimelineOp>,
        barriers: Vec<QfotBarrier>,
        sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
    ) {
        if !vesuvite_gpu_abi::parity::global_parity_enabled() {
            return;
        }
        let slot = self.queue(queue);
        self.record_qfot_submission_raw(slot.family, slot.index, waits, signals, barriers, sink);
    }

    #[allow(dead_code)]
    pub(crate) fn record_qfot_submission_with(
        &self,
        queue: QueueKind,
        build: impl FnOnce(QfotSubmitId) -> QfotSubmission,
        sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
    ) {
        if !vesuvite_gpu_abi::parity::global_parity_enabled() {
            return;
        }
        let slot = self.queue(queue);
        let id = QfotSubmitId {
            queue_family: slot.family,
            queue_index: slot.index,
            ordinal: self.next_qfot_submit_ordinal(),
        };
        let sub = build(id);
        self.qfot_tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .record_submission(sub, sink);
    }

    #[allow(dead_code)]
    pub(crate) fn finalize_qfot(&self, sink: &dyn vesuvite_gpu_abi::parity::ParitySink) {
        if !crate::pipeline::PipelineManager::parity_enabled() {
            return;
        }
        self.qfot_tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .finalize(sink);
    }

    /// Names a pipeline only its creator can see yet: Vulkan wants the handle for itself while it is named.
    pub(crate) fn name_new_pipeline(&self, program: impl Into<Program>, name: impl FnOnce() -> String) {
        let program = program.into();
        if self.ext_debug_utils.is_some() && !program.is_null() {
            self.set_debug_name(program.object_type(), program.as_raw(), &name());
        }
    }

    /// Does nothing unless `VSV_NAMES` or `VSV_VK_DEBUG` switched the debug extension on.
    pub fn set_debug_name(&self, obj_type: vk::ObjectType, handle: u64, name: &str) {
        let Some(du) = &self.ext_debug_utils else {
            return;
        };
        let Ok(cname) = CString::new(name) else {
            return;
        };
        let mut info = vk::DebugUtilsObjectNameInfoEXT::default().object_name(&cname);
        info.object_type = obj_type;
        info.object_handle = handle;
        if let Err(e) = unsafe { du.set_debug_utils_object_name(&info) } {
            tracing::warn!(error = %e, name, "vkSetDebugUtilsObjectNameEXT");
        }
    }

    #[cfg(not(feature = "diagnostics"))]
    #[inline(always)]
    pub fn emit_breadcrumb_for_cmd(
        &self,
        _cmd: vk::CommandBuffer,
        _cmd_raw: u64,
        _in_rendering: bool,
        _label: &str,
    ) -> u32 {
        0
    }

    #[cfg(feature = "diagnostics")]
    pub fn emit_breadcrumb_for_cmd(
        &self,
        cmd: vk::CommandBuffer,
        cmd_raw: u64,
        in_rendering: bool,
        label: &str,
    ) -> u32 {
        if !crate::diag::breadcrumbs_enabled() {
            return 0;
        }
        let id = self.diag.next_marker_for_cmd(cmd_raw, label);
        if id == 0 {
            return 0;
        }
        if let Some(cp) = self.ext_diag_checkpoints.as_ref() {
            unsafe {
                cp.cmd_set_checkpoint(cmd, (id as usize) as *const std::ffi::c_void);
            }
        }
        // vkCmdFillBuffer is forbidden inside dynamic rendering.
        if !in_rendering {
            let buf = self.diag.buffer();
            if buf != vk::Buffer::null() {
                unsafe {
                    self.raw.cmd_fill_buffer(cmd, buf, 0, 4, id);
                }
            }
        }
        id
    }

    pub fn emit_breadcrumb(&self, cmd: vk::CommandBuffer, in_rendering: bool, label: &str) -> u32 {
        self.emit_breadcrumb_for_cmd(cmd, cmd.as_raw(), in_rendering, label)
    }

    pub fn gpu_busy_ns(&self) -> u64 {
        for fence in self.busy_tracker.pending_fences() {
            let _ = self.fence_completed_value(fence);
        }
        self.busy_tracker.total_ns()
    }

    pub fn gpu_busy_percent_and_reset(&self) -> Option<f32> {
        for fence in self.busy_tracker.pending_fences() {
            let _ = self.fence_completed_value(fence);
        }
        self.busy_tracker.take_percent_and_reset()
    }

    /// Waits for the device to go idle; a lost device is dumped (which latches it) and any other failure is logged, never dropped.
    pub fn wait_idle(&self) {
        self.wait_idle_checked();
    }

    /// [`Self::wait_idle`]; whether nothing is under way for certain: the device answered, or it is destroyed.
    pub fn wait_idle_checked(&self) -> bool {
        let Some(_alive) = self.try_live_read() else {
            return self.is_destroyed();
        };
        let res = {
            let _g = self.graphics_queue.queue.lock().unwrap_or_else(|e| e.into_inner());
            let _c = self.compute_queue.queue.lock().unwrap_or_else(|e| e.into_inner());
            let _cp = self.copy_queue.queue.lock().unwrap_or_else(|e| e.into_inner());
            let _of = self
                .optical_flow_queue
                .as_ref()
                .map(|q| q.queue.lock().unwrap_or_else(|e| e.into_inner()));
            unsafe { self.raw.device_wait_idle() }
        };
        let answered = res.is_ok();
        match idle_fault(res) {
            None => self.busy_tracker.on_wait_idle(),
            Some(fault) => {
                tracing::error!(error = %fault.error, "vkDeviceWaitIdle failed");
                if fault.lost {
                    self.dump_gpu_hang_diagnostics_for(vesuvite_gpu_abi::HangReason::DeviceLost);
                }
            }
        }
        answered
    }
}

impl VkDevice {
    /// Waits on `queue`, the one presented on, alone, under the lock `vkQueueSubmit` and `vkQueuePresentKHR` take; a shut-down device reports a loss.
    pub fn wait_present_queue_idle(&self, queue: QueueKind) -> Result<(), vk::Result> {
        let Some(_alive) = self.try_live_read() else {
            return Err(vk::Result::ERROR_DEVICE_LOST);
        };
        let queue = self.queue(queue).queue.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { self.raw.queue_wait_idle(*queue) }
    }
}

/// The formats the legacy `shaderStorageImage{Read,Write}WithoutFormat` features apply to (Vulkan "Formats Without Shader Storage Format").
fn listed_without_shader_storage_format(vk_fmt: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        vk_fmt,
        F::R8G8B8A8_UNORM
            | F::R8G8B8A8_SNORM
            | F::R8G8B8A8_UINT
            | F::R8G8B8A8_SINT
            | F::R32_UINT
            | F::R32_SINT
            | F::R32_SFLOAT
            | F::R32G32_UINT
            | F::R32G32_SINT
            | F::R32G32_SFLOAT
            | F::R32G32B32A32_UINT
            | F::R32G32B32A32_SINT
            | F::R32G32B32A32_SFLOAT
            | F::R16G16B16A16_UINT
            | F::R16G16B16A16_SINT
            | F::R16G16B16A16_SFLOAT
            | F::R16G16_SFLOAT
            | F::B10G11R11_UFLOAT_PACK32
            | F::R16_SFLOAT
            | F::R16G16B16A16_UNORM
            | F::A2B10G10R10_UNORM_PACK32
            | F::R16G16_UNORM
            | F::R8G8_UNORM
            | F::R16_UNORM
            | F::R8_UNORM
            | F::R16G16B16A16_SNORM
            | F::R16G16_SNORM
            | F::R8G8_SNORM
            | F::R16_SNORM
            | F::R8_SNORM
            | F::R16G16_SINT
            | F::R8G8_SINT
            | F::R16_SINT
            | F::R8_SINT
            | F::A2B10G10R10_UINT_PACK32
            | F::R16G16_UINT
            | F::R8G8_UINT
            | F::R16_UINT
            | F::R8_UINT
            | F::A8_UNORM_KHR
    )
}

/// Read and write support without a SPIR-V format: the format's own feature bits, or a listed storage format under the legacy device features.
fn format_features_support_storage_without_format(
    features2: vk::FormatFeatureFlags2,
    legacy_read: bool,
    legacy_write: bool,
    is_spec_listed: bool,
    is_buffer: bool,
) -> (bool, bool) {
    let storage = if is_buffer {
        vk::FormatFeatureFlags2::STORAGE_TEXEL_BUFFER
    } else {
        vk::FormatFeatureFlags2::STORAGE_IMAGE
    };
    let legacy_applies = is_spec_listed && features2.contains(storage);
    (
        features2.contains(vk::FormatFeatureFlags2::STORAGE_READ_WITHOUT_FORMAT) || (legacy_read && legacy_applies),
        features2.contains(vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT) || (legacy_write && legacy_applies),
    )
}

#[cfg(test)]
mod storage_without_format_tests {
    use super::*;

    const IMAGE: vk::FormatFeatureFlags2 = vk::FormatFeatureFlags2::STORAGE_IMAGE;
    const BUFFER: vk::FormatFeatureFlags2 = vk::FormatFeatureFlags2::STORAGE_TEXEL_BUFFER;
    const READ: vk::FormatFeatureFlags2 = vk::FormatFeatureFlags2::STORAGE_READ_WITHOUT_FORMAT;
    const WRITE: vk::FormatFeatureFlags2 = vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT;

    #[test]
    fn format_feature_bits_support_access_with_legacy_features_off() {
        for is_buffer in [false, true] {
            let storage = if is_buffer { BUFFER } else { IMAGE };
            assert_eq!(
                format_features_support_storage_without_format(storage | READ, false, false, true, is_buffer),
                (true, false)
            );
            assert_eq!(
                format_features_support_storage_without_format(storage | WRITE, false, false, false, is_buffer),
                (false, true)
            );
            assert_eq!(
                format_features_support_storage_without_format(storage | READ | WRITE, false, false, false, is_buffer),
                (true, true)
            );
        }
    }

    #[test]
    fn legacy_features_never_cover_an_unlisted_format() {
        let r64 = vk::Format::R64_UINT;
        assert!(!listed_without_shader_storage_format(r64));
        let atomic_storage = IMAGE | vk::FormatFeatureFlags2::STORAGE_IMAGE_ATOMIC;
        assert_eq!(
            format_features_support_storage_without_format(
                atomic_storage,
                true,
                true,
                listed_without_shader_storage_format(r64),
                false,
            ),
            (false, false)
        );
        assert_eq!(
            format_features_support_storage_without_format(
                atomic_storage | READ,
                true,
                true,
                listed_without_shader_storage_format(r64),
                false,
            ),
            (true, false)
        );
    }

    #[test]
    fn legacy_features_cover_a_listed_format_only_with_its_storage_bit() {
        let r32f = vk::Format::R32_SFLOAT;
        assert!(listed_without_shader_storage_format(r32f));
        assert_eq!(format_features_support_storage_without_format(IMAGE, true, false, true, false), (true, false));
        assert_eq!(format_features_support_storage_without_format(IMAGE, false, true, true, false), (false, true));
        assert_eq!(format_features_support_storage_without_format(IMAGE, true, true, true, true), (false, false));
        assert_eq!(format_features_support_storage_without_format(BUFFER, true, true, true, true), (true, true));
        assert_eq!(
            format_features_support_storage_without_format(vk::FormatFeatureFlags2::SAMPLED_IMAGE, true, true, true, false),
            (false, false)
        );
    }

    #[test]
    fn undefined_and_depth_formats_are_not_listed() {
        for f in [vk::Format::UNDEFINED, vk::Format::D32_SFLOAT, vk::Format::B8G8R8A8_UNORM, vk::Format::R64_SINT] {
            assert!(!listed_without_shader_storage_format(f), "{f:?}");
        }
    }
}

struct IdleFault {
    error: BackendError,
    lost: bool,
}

fn idle_fault(res: Result<(), vk::Result>) -> Option<IdleFault> {
    let err = res.err()?;
    Some(IdleFault { error: vk_err("vkDeviceWaitIdle", err), lost: err == vk::Result::ERROR_DEVICE_LOST })
}

#[cfg(test)]
mod wait_idle_tests {
    use super::*;

    #[test]
    fn idle_device_is_no_fault() {
        assert!(idle_fault(Ok(())).is_none());
    }

    #[test]
    fn lost_device_is_reported_as_lost() {
        let fault = idle_fault(Err(vk::Result::ERROR_DEVICE_LOST)).unwrap();
        assert!(fault.lost);
        assert!(matches!(fault.error, BackendError::DeviceLost(ref m) if m.contains("vkDeviceWaitIdle")));
    }

    #[test]
    fn other_failures_are_reported_but_do_not_latch_a_loss() {
        let fault = idle_fault(Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)).unwrap();
        assert!(!fault.lost);
        assert!(matches!(fault.error, BackendError::OutOfMemory(_)));
    }
}

pub(crate) const QFOT_DEFAULT_MAX_NODES: usize = 4096;
pub(crate) const QFOT_DEFAULT_MAX_PENDING: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct QfotSubmitId {
    pub queue_family: u32,
    pub queue_index: u32,
    pub ordinal: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct QfotResourceId {
    pub raw_handle: u64,
    pub generation: u64,
    pub is_image: bool,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum QfotRange {
    Buffer {
        offset: u64,
        size: u64,
    },
    Image {
        aspect_mask: u32,
        base_mip: u32,
        level_count: u32,
        base_layer: u32,
        layer_count: u32,
    },
}

#[allow(dead_code)]
impl QfotRange {
    pub(crate) fn overlaps(&self, other: &Self) -> bool {
        match (*self, *other) {
            (
                Self::Buffer { offset: o1, size: s1 },
                Self::Buffer { offset: o2, size: s2 },
            ) => {
                if s1 == 0 || s2 == 0 {
                    return false;
                }
                let end1 = if s1 == vk::WHOLE_SIZE {
                    u128::MAX
                } else {
                    u128::from(o1) + u128::from(s1)
                };
                let end2 = if s2 == vk::WHOLE_SIZE {
                    u128::MAX
                } else {
                    u128::from(o2) + u128::from(s2)
                };
                u128::from(o1) < end2 && u128::from(o2) < end1
            }
            (
                Self::Image {
                    aspect_mask: a1,
                    base_mip: m1,
                    level_count: l1,
                    base_layer: y1,
                    layer_count: c1,
                },
                Self::Image {
                    aspect_mask: a2,
                    base_mip: m2,
                    level_count: l2,
                    base_layer: y2,
                    layer_count: c2,
                },
            ) => {
                if (a1 & a2) == 0 || l1 == 0 || l2 == 0 || c1 == 0 || c2 == 0 {
                    return false;
                }
                let mip_end1 = if l1 == vk::REMAINING_MIP_LEVELS {
                    u64::MAX
                } else {
                    u64::from(m1) + u64::from(l1)
                };
                let mip_end2 = if l2 == vk::REMAINING_MIP_LEVELS {
                    u64::MAX
                } else {
                    u64::from(m2) + u64::from(l2)
                };
                let layer_end1 = if c1 == vk::REMAINING_ARRAY_LAYERS {
                    u64::MAX
                } else {
                    u64::from(y1) + u64::from(c1)
                };
                let layer_end2 = if c2 == vk::REMAINING_ARRAY_LAYERS {
                    u64::MAX
                } else {
                    u64::from(y2) + u64::from(c2)
                };
                u64::from(m1) < mip_end2
                    && u64::from(m2) < mip_end1
                    && u64::from(y1) < layer_end2
                    && u64::from(y2) < layer_end1
            }
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct QfotBarrier {
    pub resource: QfotResourceId,
    pub range: QfotRange,
    pub old_layout: u32,
    pub new_layout: u32,
    pub src_family: u32,
    pub dst_family: u32,
    pub executing_family: u32,
}

pub(crate) enum QfotSubmitMode {
    Auto,
    Disabled,
    Admitted {
        barriers: Vec<QfotBarrier>,
    },
}

pub(crate) fn qfot_mode_for_nested_init(parent_admitted: bool) -> QfotSubmitMode {
    if parent_admitted {
        QfotSubmitMode::Admitted { barriers: Vec::new() }
    } else {
        QfotSubmitMode::Disabled
    }
}

struct QfotWaitPinGuard<'a> {
    device: &'a VkDevice,
    pins: Vec<(u64, u32)>,
}

impl Drop for QfotWaitPinGuard<'_> {
    fn drop(&mut self) {
        if !self.pins.is_empty() {
            self.device.release_qfot_wait_pins(&self.pins);
        }
    }
}

pub(crate) fn resolve_qfot_submit_mode<L>(
    qfot: QfotSubmitMode,
    try_auto_lease: impl FnOnce() -> Option<L>,
) -> (Option<L>, Vec<QfotBarrier>, bool) {
    let mut empty_bridge = SparseBridgeWaitCache::default();
    let (lease, _, barriers, active, _, _) =
        resolve_qfot_submit_with_bridge(qfot, &mut empty_bridge, &[], try_auto_lease);
    (lease, barriers, active)
}

/// # Safety: `info.p_wait_semaphores` and its `p_next` chain must point to valid Vulkan structs for the duration of the call.
pub(crate) unsafe fn extract_sparse_timeline_waits(
    info: &vk::BindSparseInfo<'_>,
    waits: &[(FenceHandle, u64)],
) -> Result<Vec<QfotTimelineOp>, String> {
    if info.wait_semaphore_count == 0 {
        if !waits.is_empty() {
            return Err(format!(
                "sparse bind wait metadata ({}) present with wait_semaphore_count=0",
                waits.len()
            ));
        }
        return Ok(Vec::new());
    }
    if info.p_wait_semaphores.is_null() {
        return Err(format!(
            "sparse bind wait_semaphore_count={} with null p_wait_semaphores",
            info.wait_semaphore_count
        ));
    }
    let raw_sems = unsafe {
        std::slice::from_raw_parts(info.p_wait_semaphores, info.wait_semaphore_count as usize)
    };
    let mut timeline_vals: Option<&[u64]> = None;
    let mut p_next = info.p_next as *const vk::BaseInStructure<'_>;
    while !p_next.is_null() {
        let header = unsafe { &*p_next };
        if header.s_type == vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO {
            let tl = unsafe { &*(p_next as *const vk::TimelineSemaphoreSubmitInfo<'_>) };
            if tl.wait_semaphore_value_count > 0 && !tl.p_wait_semaphore_values.is_null() {
                timeline_vals = Some(unsafe {
                    std::slice::from_raw_parts(
                        tl.p_wait_semaphore_values,
                        tl.wait_semaphore_value_count as usize,
                    )
                });
            }
            break;
        }
        p_next = header.p_next;
    }
    let Some(timeline_vals) = timeline_vals else {
        return Err(format!(
            "sparse bind has {} wait semaphore(s) without TimelineSemaphoreSubmitInfo wait values",
            raw_sems.len()
        ));
    };
    if timeline_vals.len() != raw_sems.len() {
        return Err(format!(
            "sparse bind wait semaphore count ({}) differs from timeline wait value count ({})",
            raw_sems.len(),
            timeline_vals.len()
        ));
    }
    if waits.len() != raw_sems.len() {
        return Err(format!(
            "sparse bind wait semaphore count ({}) differs from fence metadata count ({})",
            raw_sems.len(),
            waits.len()
        ));
    }
    let mut out = Vec::with_capacity(raw_sems.len());
    for (idx, &raw_sem) in raw_sems.iter().enumerate() {
        let (fence, meta_val) = waits[idx];
        let submitted_val = timeline_vals[idx];
        if submitted_val != meta_val {
            return Err(format!(
                "sparse bind wait[{idx}] value mismatch: submitted={submitted_val} meta={meta_val}"
            ));
        }
        out.push(QfotTimelineOp {
            semaphore: raw_sem.as_raw(),
            generation: fence.generation(),
            value: submitted_val,
            stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS.as_raw(),
            initial_satisfied: None,
        });
    }
    Ok(out)
}

pub(crate) fn resolve_qfot_submit_with_bridge<L>(
    qfot: QfotSubmitMode,
    sparse_bridge: &mut SparseBridgeWaitCache<L>,
    bin_waits: &[(vk::Semaphore, vk::PipelineStageFlags2)],
    try_auto_lease: impl FnOnce() -> Option<L>,
) -> (
    Option<L>,
    Vec<std::rc::Rc<L>>,
    Vec<QfotBarrier>,
    bool,
    Vec<QfotTimelineOp>,
    Vec<(u64, u32)>,
) {
    match qfot {
        QfotSubmitMode::Disabled => (None, Vec::new(), Vec::new(), false, Vec::new(), Vec::new()),
        QfotSubmitMode::Auto => {
            if let Some(matched) = sparse_bridge.take_for_bin_waits(bin_waits) {
                match matched {
                    SparseBridgeMatch::Admitted { waits, pins, leases } => {
                        return (None, leases, Vec::new(), true, waits, pins);
                    }
                    SparseBridgeMatch::Denied => {
                        return (None, Vec::new(), Vec::new(), false, Vec::new(), Vec::new());
                    }
                }
            }
            let lease = try_auto_lease();
            let active = lease.is_some();
            (lease, Vec::new(), Vec::new(), active, Vec::new(), Vec::new())
        }
        QfotSubmitMode::Admitted { barriers } => {
            let (leases, waits, pins) = match sparse_bridge.take_for_bin_waits(bin_waits) {
                Some(SparseBridgeMatch::Admitted { waits, pins, leases }) => (leases, waits, pins),
                _ => (Vec::new(), Vec::new(), Vec::new()),
            };
            (None, leases, barriers, true, waits, pins)
        }
    }
}

pub(crate) enum SparseBridgeEntry<L> {
    Admitted {
        waits: Vec<QfotTimelineOp>,
        pins: Vec<(u64, u32)>,
        lease: std::rc::Rc<L>,
    },
    Denied,
}

pub(crate) enum SparseBridgeMatch<L> {
    Admitted {
        waits: Vec<QfotTimelineOp>,
        pins: Vec<(u64, u32)>,
        leases: Vec<std::rc::Rc<L>>,
    },
    Denied,
}

pub(crate) struct SparseBridgeWaitCache<L = vesuvite_gpu_abi::parity::ParityLease<'static>> {
    entries: Vec<(u64, SparseBridgeEntry<L>)>,
}

impl<L> Default for SparseBridgeWaitCache<L> {
    fn default() -> Self {
        Self { entries: Vec::new() }
    }
}

impl<L> SparseBridgeWaitCache<L> {
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn drain_all_pins(&mut self) -> Vec<(u64, u32)> {
        let mut out = Vec::new();
        for (_, entry) in self.entries.drain(..) {
            if let SparseBridgeEntry::Admitted { pins, .. } = entry {
                out.extend(pins);
            }
        }
        out
    }

    pub(crate) fn record_admitted(
        &mut self,
        bin_sem: u64,
        waits: Vec<QfotTimelineOp>,
        pins: Vec<(u64, u32)>,
        lease: std::rc::Rc<L>,
    ) {
        let entry = SparseBridgeEntry::Admitted { waits, pins, lease };
        if let Some((_, existing)) = self.entries.iter_mut().find(|(s, _)| *s == bin_sem) {
            *existing = entry;
        } else {
            self.entries.push((bin_sem, entry));
        }
    }

    pub(crate) fn record_denied(&mut self, bin_sem: u64) {
        if let Some((_, existing)) = self.entries.iter_mut().find(|(s, _)| *s == bin_sem) {
            *existing = SparseBridgeEntry::Denied;
        } else {
            self.entries.push((bin_sem, SparseBridgeEntry::Denied));
        }
    }

    pub(crate) fn take_for_bin_waits(
        &mut self,
        bin_waits: &[(vk::Semaphore, vk::PipelineStageFlags2)],
    ) -> Option<SparseBridgeMatch<L>> {
        if self.entries.is_empty() || bin_waits.is_empty() {
            return None;
        }
        let mut saw_any = false;
        let mut saw_admitted = false;
        let mut waits = Vec::new();
        let mut pins = Vec::new();
        let mut leases = Vec::new();
        for &(sem, _) in bin_waits {
            let raw = sem.as_raw();
            if let Some(pos) = self.entries.iter().position(|(s, _)| *s == raw) {
                saw_any = true;
                match self.entries.swap_remove(pos).1 {
                    SparseBridgeEntry::Admitted { waits: w, pins: p, lease } => {
                        saw_admitted = true;
                        waits.extend(w);
                        pins.extend(p);
                        leases.push(lease);
                    }
                    SparseBridgeEntry::Denied => {}
                }
            }
        }
        if !saw_any {
            None
        } else if saw_admitted {
            Some(SparseBridgeMatch::Admitted { waits, pins, leases })
        } else {
            Some(SparseBridgeMatch::Denied)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct QfotTimelineOp {
    pub semaphore: u64,
    pub generation: u32,
    pub value: u64,
    pub stage_mask: u64,
    pub initial_satisfied: Option<bool>,
}

impl QfotTimelineOp {
    #[inline]
    fn sem_key(self) -> (u64, u32) {
        (self.semaphore, self.generation)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct QfotSubmission {
    pub id: QfotSubmitId,
    pub waits: Vec<QfotTimelineOp>,
    pub signals: Vec<QfotTimelineOp>,
    pub barriers: Vec<QfotBarrier>,
}

// Sync2 first scope covers all prior work via ALL_COMMANDS/BOTTOM_OF_PIPE; second scope blocks all subsequent work via ALL_COMMANDS/TOP_OF_PIPE.
#[allow(dead_code)]
pub(crate) fn stage_scope_covers(signal_stage_mask: u64, wait_stage_mask: u64) -> bool {
    const SIGNAL_FULL: u64 = vk::PipelineStageFlags2::ALL_COMMANDS.as_raw()
        | vk::PipelineStageFlags2::BOTTOM_OF_PIPE.as_raw();
    const WAIT_FULL: u64 = vk::PipelineStageFlags2::ALL_COMMANDS.as_raw()
        | vk::PipelineStageFlags2::TOP_OF_PIPE.as_raw();
    (signal_stage_mask & SIGNAL_FULL) != 0 && (wait_stage_mask & WAIT_FULL) != 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct QfotBarrierKey {
    resource: QfotResourceId,
    range: QfotRange,
    old_layout: u32,
    new_layout: u32,
    src_family: u32,
    dst_family: u32,
}

impl QfotBarrierKey {
    fn from_barrier(b: &QfotBarrier) -> Self {
        Self {
            resource: b.resource,
            range: b.range,
            old_layout: b.old_layout,
            new_layout: b.new_layout,
            src_family: b.src_family,
            dst_family: b.dst_family,
        }
    }
}

struct QfotTrackedWait {
    op: QfotTimelineOp,
    already_satisfied: bool,
}

struct QfotNode {
    submit_id: QfotSubmitId,
    waits: Vec<QfotTrackedWait>,
    signals: Vec<QfotTimelineOp>,
    evicted_releases: Vec<QfotBarrierKey>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingTransfer {
    node: u64,
    submit_id: QfotSubmitId,
    key: QfotBarrierKey,
}

#[derive(Clone, Debug, Default)]
struct QfotEvictionEvidence {
    exact_release_evicted: bool,
    bridge_or_signal_obscured: bool,
    release_overflow_gaps: Vec<((u32, u32), u64)>,
}

#[derive(Clone, Debug)]
enum QfotWalkOutcome {
    ReachedTarget,
    Finished(QfotEvictionEvidence),
}

pub(crate) struct QfotTracker {
    next_node: u64,
    max_nodes: usize,
    max_pending: usize,
    node_order: VecDeque<u64>,
    nodes: HashMap<u64, QfotNode>,
    queue_nodes: HashMap<(u32, u32), BTreeMap<u64, Vec<u64>>>,
    signals_by_sem: HashMap<(u64, u32), BTreeMap<u64, Vec<(u64, u64)>>>,
    initial_values: HashMap<(u64, u32), u64>,
    inflight_wait_refs: HashMap<(u64, u32), usize>,
    max_evicted_signal_by_sem: HashMap<(u64, u32), u64>,
    evicted_release_keys: HashMap<QfotBarrierKey, HashMap<(u32, u32), u64>>,
    evicted_release_order: VecDeque<QfotBarrierKey>,
    evicted_release_overflow_by_queue: HashMap<(u32, u32), u64>,
    evicted_bridges_by_queue: HashMap<(u32, u32), Vec<Vec<(u64, QfotTrackedWait)>>>,
    evicted_bridge_count: usize,
    evicted_bridge_overflow_by_queue: HashMap<(u32, u32), u64>,
    pending_releases: VecDeque<PendingTransfer>,
    pending_acquires: VecDeque<PendingTransfer>,
}

impl Default for QfotTracker {
    fn default() -> Self {
        Self::new()
    }
}

#[allow(dead_code)]
impl QfotTracker {
    pub(crate) fn new() -> Self {
        Self::with_limits(QFOT_DEFAULT_MAX_NODES, QFOT_DEFAULT_MAX_PENDING)
    }

    pub(crate) fn with_limits(max_nodes: usize, max_pending: usize) -> Self {
        Self {
            next_node: 1,
            max_nodes: max_nodes.max(1),
            max_pending: max_pending.max(1),
            node_order: VecDeque::new(),
            nodes: HashMap::new(),
            queue_nodes: HashMap::new(),
            signals_by_sem: HashMap::new(),
            initial_values: HashMap::new(),
            inflight_wait_refs: HashMap::new(),
            max_evicted_signal_by_sem: HashMap::new(),
            evicted_release_keys: HashMap::new(),
            evicted_release_order: VecDeque::new(),
            evicted_release_overflow_by_queue: HashMap::new(),
            evicted_bridges_by_queue: HashMap::new(),
            evicted_bridge_count: 0,
            evicted_bridge_overflow_by_queue: HashMap::new(),
            pending_releases: VecDeque::new(),
            pending_acquires: VecDeque::new(),
        }
    }

    pub(crate) fn note_semaphore_initial(&mut self, semaphore: u64, generation: u32, initial_value: u64) {
        self.initial_values.insert((semaphore, generation), initial_value);
    }

    pub(crate) fn begin_wait_capture(
        &mut self,
        waits: &mut [QfotTimelineOp],
        pins: &mut Vec<(u64, u32)>,
    ) {
        for op in waits {
            if op.initial_satisfied.is_none() {
                let sk = op.sem_key();
                op.initial_satisfied = Some(
                    self.initial_values
                        .get(&sk)
                        .is_some_and(|&init| init >= op.value),
                );
                *self.inflight_wait_refs.entry(sk).or_insert(0) += 1;
                pins.push(sk);
            }
        }
    }

    fn sem_referenced_by_waits(&self, sk: (u64, u32)) -> bool {
        self.nodes
            .values()
            .any(|n| n.waits.iter().any(|w| w.op.sem_key() == sk))
            || self.evicted_bridges_by_queue.values().any(|slots| {
                slots
                    .iter()
                    .any(|ws| ws.iter().any(|(_, w)| w.op.sem_key() == sk))
            })
    }

    pub(crate) fn release_wait_pins(&mut self, pins: &[(u64, u32)]) {
        for &sk in pins {
            let drop_key = if let Some(cnt) = self.inflight_wait_refs.get_mut(&sk) {
                *cnt = cnt.saturating_sub(1);
                *cnt == 0
            } else {
                false
            };
            if drop_key {
                self.inflight_wait_refs.remove(&sk);
                if !self.initial_values.contains_key(&sk)
                    && !self.signals_by_sem.contains_key(&sk)
                    && !self.sem_referenced_by_waits(sk)
                {
                    self.max_evicted_signal_by_sem.remove(&sk);
                }
            }
        }
    }

    pub(crate) fn on_fence_destroyed(&mut self, semaphore: u64, generation: u32) {
        let sk = (semaphore, generation);
        self.initial_values.remove(&sk);
        if !self.inflight_wait_refs.contains_key(&sk)
            && !self.signals_by_sem.contains_key(&sk)
            && !self.sem_referenced_by_waits(sk)
        {
            self.max_evicted_signal_by_sem.remove(&sk);
        }
    }

    pub(crate) fn pending_release_count(&self) -> usize {
        self.pending_releases.len()
    }

    pub(crate) fn pending_acquire_count(&self) -> usize {
        self.pending_acquires.len()
    }

    pub(crate) fn record_submission(
        &mut self,
        sub: QfotSubmission,
        sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
    ) {
        use vesuvite_gpu_abi::parity::Validator;

        let mut releases = Vec::new();
        let mut acquires = Vec::new();
        for b in &sub.barriers {
            if b.src_family == b.dst_family {
                continue;
            }
            let src_ignored = b.src_family == vk::QUEUE_FAMILY_IGNORED;
            let dst_ignored = b.dst_family == vk::QUEUE_FAMILY_IGNORED;
            if src_ignored != dst_ignored {
                sink.record_witness(Validator::War);
                sink.record_fault(
                    Validator::War,
                    "qfot_half_ignored_family",
                    &format!(
                        "half-ignored QFOT barrier: handle={:#x} gen={} src={} dst={} exec={}",
                        b.resource.raw_handle,
                        b.resource.generation,
                        b.src_family,
                        b.dst_family,
                        b.executing_family,
                    ),
                );
                continue;
            }
            let range_is_image = matches!(b.range, QfotRange::Image { .. });
            if b.resource.is_image != range_is_image {
                sink.record_witness(Validator::War);
                sink.record_fault(
                    Validator::War,
                    "qfot_resource_range_mismatch",
                    &format!(
                        "QFOT resource kind disagrees with range: handle={:#x} is_image={} range={:?}",
                        b.resource.raw_handle, b.resource.is_image, b.range,
                    ),
                );
                continue;
            }
            if b.executing_family != sub.id.queue_family {
                sink.record_witness(Validator::War);
                sink.record_fault(
                    Validator::War,
                    "qfot_wrong_executing_family",
                    &format!(
                        "QFOT barrier executing_family {} disagrees with submission queue_family {} (src={} dst={})",
                        b.executing_family, sub.id.queue_family, b.src_family, b.dst_family,
                    ),
                );
                continue;
            }
            if b.executing_family == b.src_family {
                releases.push(QfotBarrierKey::from_barrier(b));
            } else if b.executing_family == b.dst_family {
                acquires.push(QfotBarrierKey::from_barrier(b));
            } else {
                sink.record_witness(Validator::War);
                sink.record_fault(
                    Validator::War,
                    "qfot_wrong_executing_family",
                    &format!(
                        "QFOT barrier executing_family {} matches neither src_family {} nor dst_family {}",
                        b.executing_family, b.src_family, b.dst_family,
                    ),
                );
            }
        }

        if releases.is_empty()
            && acquires.is_empty()
            && sub.waits.is_empty()
            && sub.signals.is_empty()
        {
            return;
        }

        let node_id = self.next_node;
        self.next_node = self.next_node.wrapping_add(1);
        for sig in &sub.signals {
            self.signals_by_sem
                .entry(sig.sem_key())
                .or_default()
                .entry(sig.value)
                .or_default()
                .push((node_id, sig.stage_mask));
        }
        self.queue_nodes
            .entry((sub.id.queue_family, sub.id.queue_index))
            .or_default()
            .entry(sub.id.ordinal)
            .or_default()
            .push(node_id);
        let tracked_waits: Vec<QfotTrackedWait> = sub
            .waits
            .into_iter()
            .map(|op| {
                let already_satisfied = op.initial_satisfied.unwrap_or_else(|| {
                    self.initial_values
                        .get(&op.sem_key())
                        .is_some_and(|&init| init >= op.value)
                });
                QfotTrackedWait {
                    op,
                    already_satisfied,
                }
            })
            .collect();
        self.nodes.insert(
            node_id,
            QfotNode {
                submit_id: sub.id,
                waits: tracked_waits,
                signals: sub.signals,
                evicted_releases: Vec::new(),
            },
        );
        self.node_order.push_back(node_id);

        for key in releases {
            self.pending_releases.push_back(PendingTransfer {
                node: node_id,
                submit_id: sub.id,
                key,
            });
        }
        for key in acquires {
            self.pending_acquires.push_back(PendingTransfer {
                node: node_id,
                submit_id: sub.id,
                key,
            });
        }

        self.resolve_pending_acquires(false, sink);
        self.evict_if_needed(sink);
    }

    pub(crate) fn finalize(&mut self, sink: &dyn vesuvite_gpu_abi::parity::ParitySink) {
        use vesuvite_gpu_abi::parity::{IncompleteReason, Validator};

        self.resolve_pending_acquires(true, sink);
        let acquires: Vec<PendingTransfer> = self.pending_acquires.drain(..).collect();
        for acq in acquires {
            if self.acquire_affected_by_eviction(&acq) {
                sink.record_incomplete(
                    Validator::War,
                    IncompleteReason::HistoryEvicted,
                    &format!(
                        "qfot acquire order obscured by evicted semaphore history: handle={:#x} gen={} submit={:?}",
                        acq.key.resource.raw_handle, acq.key.resource.generation, acq.submit_id,
                    ),
                );
                continue;
            }
            sink.record_witness(Validator::War);
            let detail = self.diagnose_unresolved_acquire(&acq);
            sink.record_fault(Validator::War, "qfot_unresolved_acquire", &detail);
        }
        let releases: Vec<PendingTransfer> = self.pending_releases.drain(..).collect();
        for rel in releases {
            sink.record_incomplete(
                Validator::War,
                IncompleteReason::UnresolvedDependency,
                &format!(
                    "qfot release without matching acquire: handle={:#x} gen={} src={} dst={} submit={:?}",
                    rel.key.resource.raw_handle,
                    rel.key.resource.generation,
                    rel.key.src_family,
                    rel.key.dst_family,
                    rel.submit_id,
                ),
            );
        }
    }

    fn resolve_pending_acquires(
        &mut self,
        allow_overshoot: bool,
        sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
    ) {
        if self.pending_acquires.is_empty() || self.pending_releases.is_empty() {
            return;
        }
        let mut still_pending = VecDeque::with_capacity(self.pending_acquires.len());
        while let Some(acq) = self.pending_acquires.pop_front() {
            let matched = self.pending_releases.iter().position(|rel| {
                rel.key == acq.key
                    && rel.node != acq.node
                    && self.has_execution_path(rel.node, acq.node, allow_overshoot)
            });
            if let Some(idx) = matched {
                self.pending_releases.remove(idx);
                sink.record_witness(vesuvite_gpu_abi::parity::Validator::War);
            } else {
                still_pending.push_back(acq);
            }
        }
        self.pending_acquires = still_pending;
    }

    fn has_execution_path(&self, src_node: u64, dst_node: u64, allow_overshoot: bool) -> bool {
        matches!(
            self.walk_dependencies(dst_node, Some(src_node), None, allow_overshoot),
            QfotWalkOutcome::ReachedTarget
        )
    }

    fn is_layout_mismatch(rel_key: &QfotBarrierKey, acq_key: &QfotBarrierKey) -> bool {
        rel_key.resource == acq_key.resource
            && rel_key.range == acq_key.range
            && rel_key.src_family == acq_key.src_family
            && rel_key.dst_family == acq_key.dst_family
            && (rel_key.old_layout != acq_key.old_layout
                || rel_key.new_layout != acq_key.new_layout)
    }

    fn live_releases_iter(&self) -> impl Iterator<Item = PendingTransfer> + '_ {
        self.pending_releases.iter().copied().chain(
            self.nodes.iter().flat_map(|(&node, n)| {
                n.evicted_releases.iter().map(move |&key| PendingTransfer {
                    node,
                    submit_id: n.submit_id,
                    key,
                })
            }),
        )
    }

    fn live_releases_for_resource(&self, raw_handle: u64, is_image: bool) -> Vec<PendingTransfer> {
        let mut releases: Vec<PendingTransfer> = self
            .live_releases_iter()
            .filter(|r| {
                r.key.resource.raw_handle == raw_handle && r.key.resource.is_image == is_image
            })
            .collect();
        releases.sort_unstable_by(|a, b| {
            b.submit_id
                .ordinal
                .cmp(&a.submit_id.ordinal)
                .then_with(|| b.node.cmp(&a.node))
                .then_with(|| a.submit_id.cmp(&b.submit_id))
                .then_with(|| a.key.cmp(&b.key))
        });
        releases.dedup();
        releases
    }

    fn reachable_ancestors(&self, dst_node: u64, allow_overshoot: bool) -> std::collections::HashSet<u64> {
        let mut visited = std::collections::HashSet::new();
        let _ = self.walk_dependencies_with_visited(dst_node, None, None, allow_overshoot, &mut visited);
        visited.remove(&dst_node);
        visited
    }

    fn layout_mismatch_discharges_queue_overflow(
        &self,
        acq: &PendingTransfer,
        ov_qkey: (u32, u32),
        ov_ord: u64,
    ) -> bool {
        self.live_releases_iter().any(|rel| {
            let rel_qkey = (rel.submit_id.queue_family, rel.submit_id.queue_index);
            rel.node != acq.node
                && rel_qkey == ov_qkey
                && rel.submit_id.ordinal > ov_ord
                && Self::is_layout_mismatch(&rel.key, &acq.key)
                && self.has_execution_path(rel.node, acq.node, true)
        })
    }

    fn acquire_affected_by_eviction(&self, acq: &PendingTransfer) -> bool {
        let acq_key = acq.key;
        let has_candidate_release = self
            .evicted_release_overflow_by_queue
            .keys()
            .any(|&(fam, _)| fam == acq_key.src_family)
            || self.live_releases_iter().any(|r| r.key == acq_key)
            || self.evicted_release_keys.contains_key(&acq_key);
        if !has_candidate_release {
            return false;
        }
        let QfotWalkOutcome::Finished(ev) =
            self.walk_dependencies(acq.node, None, Some(acq_key), true)
        else {
            return false;
        };
        if ev.exact_release_evicted || ev.bridge_or_signal_obscured {
            return true;
        }
        if ev.release_overflow_gaps.is_empty() {
            return false;
        }
        !ev.release_overflow_gaps
            .iter()
            .all(|&(ov_qkey, ov_ord)| {
                self.layout_mismatch_discharges_queue_overflow(acq, ov_qkey, ov_ord)
            })
    }

    fn walk_dependencies(
        &self,
        start_node: u64,
        target_node: Option<u64>,
        acq_key: Option<QfotBarrierKey>,
        allow_overshoot: bool,
    ) -> QfotWalkOutcome {
        let mut visited = std::collections::HashSet::new();
        self.walk_dependencies_with_visited(start_node, target_node, acq_key, allow_overshoot, &mut visited)
    }

    fn walk_dependencies_with_visited(
        &self,
        start_node: u64,
        target_node: Option<u64>,
        acq_key: Option<QfotBarrierKey>,
        allow_overshoot: bool,
        visited: &mut std::collections::HashSet<u64>,
    ) -> QfotWalkOutcome {
        let mut work = VecDeque::new();
        let mut ev = QfotEvictionEvidence::default();
        visited.insert(start_node);
        work.push_back(start_node);
        while let Some(cur) = work.pop_front() {
            let Some(node) = self.nodes.get(&cur) else {
                ev.bridge_or_signal_obscured = true;
                continue;
            };
            if let Some(k) = acq_key
                && node.evicted_releases.contains(&k)
            {
                ev.exact_release_evicted = true;
            }
            let qkey = (node.submit_id.queue_family, node.submit_id.queue_index);
            let live_pred = self
                .queue_nodes
                .get(&qkey)
                .and_then(|qmap| qmap.range(..node.submit_id.ordinal).next_back());
            let lower_exclusive = live_pred.map(|(&ord, _)| ord);
            let in_gap = |ord: u64| {
                ord < node.submit_id.ordinal && lower_exclusive.is_none_or(|lo| ord > lo)
            };
            if let Some(k) = acq_key {
                if self
                    .evicted_release_keys
                    .get(&k)
                    .and_then(|ordinals| ordinals.get(&qkey))
                    .is_some_and(|&ev_ord| in_gap(ev_ord))
                {
                    ev.exact_release_evicted = true;
                }
                if qkey.0 == k.src_family
                    && let Some(&ov_ord) = self.evicted_release_overflow_by_queue.get(&qkey)
                    && in_gap(ov_ord)
                    && !ev.release_overflow_gaps.contains(&(qkey, ov_ord))
                {
                    ev.release_overflow_gaps.push((qkey, ov_ord));
                }
            }
            if let Some((_, preds)) = live_pred {
                for &pred in preds {
                    if target_node == Some(pred) {
                        return QfotWalkOutcome::ReachedTarget;
                    }
                    if visited.insert(pred) {
                        work.push_back(pred);
                    }
                }
            }
            if self
                .evicted_bridge_overflow_by_queue
                .get(&qkey)
                .is_some_and(|&ev_ord| in_gap(ev_ord))
            {
                ev.bridge_or_signal_obscured = true;
            }
            let mut gap_waits: Vec<&QfotTrackedWait> = node.waits.iter().collect();
            if let Some(slots) = self.evicted_bridges_by_queue.get(&qkey) {
                for ws in slots {
                    for (ev_ord, wt) in ws {
                        if in_gap(*ev_ord) {
                            gap_waits.push(wt);
                        }
                    }
                }
            }
            for wt in gap_waits {
                if wt.already_satisfied {
                    continue;
                }
                let sk = wt.op.sem_key();
                if self
                    .max_evicted_signal_by_sem
                    .get(&sk)
                    .is_some_and(|&ev_val| ev_val >= wt.op.value)
                {
                    ev.bridge_or_signal_obscured = true;
                    continue;
                }
                let Some(sem_map) = self.signals_by_sem.get(&sk) else {
                    continue;
                };
                // During live execution only exact signal values prove ordering; overshoot signals wait until finalize when no lower intermediate signal can arrive from another queue.
                let sigs = if allow_overshoot {
                    sem_map.range(wt.op.value..).next().map(|(_, s)| s)
                } else {
                    sem_map.get(&wt.op.value)
                };
                let Some(sigs) = sigs else {
                    continue;
                };
                for &(sig_node, sig_stage_mask) in sigs {
                    if sig_node == cur || !stage_scope_covers(sig_stage_mask, wt.op.stage_mask) {
                        continue;
                    }
                    if target_node == Some(sig_node) {
                        return QfotWalkOutcome::ReachedTarget;
                    }
                    if visited.insert(sig_node) {
                        work.push_back(sig_node);
                    }
                }
            }
        }
        QfotWalkOutcome::Finished(ev)
    }

    fn record_evicted_node_release(
        &mut self,
        key: QfotBarrierKey,
        submit_id: QfotSubmitId,
        report_incomplete: bool,
        sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
    ) {
        use vesuvite_gpu_abi::parity::{IncompleteReason, Validator};

        let qkey = (submit_id.queue_family, submit_id.queue_index);
        if !self.evicted_release_keys.contains_key(&key) {
            if self.evicted_release_keys.len() >= self.max_pending {
                if let Some(oldest) = self.evicted_release_order.pop_front()
                    && let Some(oldest_ords) = self.evicted_release_keys.remove(&oldest)
                {
                    for (ov_qkey, ov_ord) in oldest_ords {
                        let entry = self
                            .evicted_release_overflow_by_queue
                            .entry(ov_qkey)
                            .or_insert(0);
                        if ov_ord > *entry {
                            *entry = ov_ord;
                        }
                        sink.record_incomplete(
                            Validator::War,
                            IncompleteReason::HistoryEvicted,
                            &format!(
                                "qfot evicted release history budget exceeded on queue {:?} through ordinal {}",
                                ov_qkey, ov_ord,
                            ),
                        );
                    }
                }
            }
            self.evicted_release_order.push_back(key);
        }
        let ord_entry = self
            .evicted_release_keys
            .entry(key)
            .or_default()
            .entry(qkey)
            .or_insert(0);
        if submit_id.ordinal > *ord_entry {
            *ord_entry = submit_id.ordinal;
        }
        if report_incomplete {
            sink.record_incomplete(
                Validator::War,
                IncompleteReason::HistoryEvicted,
                &format!(
                    "qfot pending release evicted: handle={:#x} gen={} submit={:?}",
                    key.resource.raw_handle, key.resource.generation, submit_id,
                ),
            );
        }
    }

    fn evict_if_needed(&mut self, sink: &dyn vesuvite_gpu_abi::parity::ParitySink) {
        use vesuvite_gpu_abi::parity::{IncompleteReason, Validator};

        while self.nodes.len() > self.max_nodes {
            let Some(old_id) = self.node_order.pop_front() else {
                break;
            };
            self.remove_node(old_id, sink);
        }
        if self.max_evicted_signal_by_sem.len() > self.max_nodes {
            let mut live_waits: std::collections::HashSet<(u64, u32)> = self
                .nodes
                .values()
                .flat_map(|n| n.waits.iter().map(|w| w.op.sem_key()))
                .collect();
            for slots in self.evicted_bridges_by_queue.values() {
                for ws in slots {
                    for (_, w) in ws {
                        live_waits.insert(w.op.sem_key());
                    }
                }
            }
            self.max_evicted_signal_by_sem.retain(|sk, _| {
                self.initial_values.contains_key(sk)
                    || self.inflight_wait_refs.contains_key(sk)
                    || self.signals_by_sem.contains_key(sk)
                    || live_waits.contains(sk)
            });
        }
        while self.pending_releases.len() > self.max_pending {
            if let Some(rel) = self.pending_releases.pop_front() {
                if let Some(node) = self.nodes.get_mut(&rel.node) {
                    if !node.evicted_releases.contains(&rel.key) {
                        node.evicted_releases.push(rel.key);
                    }
                    sink.record_incomplete(
                        Validator::War,
                        IncompleteReason::HistoryEvicted,
                        &format!(
                            "qfot pending release evicted from live node: handle={:#x} gen={} submit={:?}",
                            rel.key.resource.raw_handle, rel.key.resource.generation, rel.submit_id,
                        ),
                    );
                } else {
                    self.record_evicted_node_release(rel.key, rel.submit_id, true, sink);
                }
            }
        }
        while self.pending_acquires.len() > self.max_pending {
            if let Some(acq) = self.pending_acquires.pop_front() {
                sink.record_incomplete(
                    Validator::War,
                    IncompleteReason::HistoryEvicted,
                    &format!(
                        "qfot pending acquire evicted: handle={:#x} gen={} submit={:?}",
                        acq.key.resource.raw_handle, acq.key.resource.generation, acq.submit_id,
                    ),
                );
            }
        }
    }

    fn is_dead_end_bridge_wait(&self, wt: &QfotTrackedWait) -> bool {
        let sk = wt.op.sem_key();
        if self
            .max_evicted_signal_by_sem
            .get(&sk)
            .is_some_and(|&ev| ev >= wt.op.value)
        {
            return false;
        }
        let Some(sigs) = self.signals_by_sem.get(&sk).and_then(|m| m.get(&wt.op.value)) else {
            return false;
        };
        if sigs.is_empty() {
            return false;
        }
        sigs.iter().all(|&(sig_node, _)| {
            let Some(n) = self.nodes.get(&sig_node) else {
                return false;
            };
            let qkey = (n.submit_id.queue_family, n.submit_id.queue_index);
            let ord = n.submit_id.ordinal;
            n.waits.iter().all(|w| w.already_satisfied)
                && n.evicted_releases.is_empty()
                && !self.pending_releases.iter().any(|r| r.node == sig_node)
                && !self
                    .evicted_release_keys
                    .values()
                    .any(|ordinals| ordinals.get(&qkey).is_some_and(|&ev| ev < ord))
                && !self.evicted_release_overflow_by_queue.contains_key(&qkey)
                && !self
                    .evicted_bridges_by_queue
                    .get(&qkey)
                    .is_some_and(|slots| {
                        slots
                            .iter()
                            .any(|ws| ws.iter().any(|(ev_ord, _)| *ev_ord < ord))
                    })
                && !self.evicted_bridge_overflow_by_queue.contains_key(&qkey)
                && self
                    .queue_nodes
                    .get(&qkey)
                    .and_then(|qmap| qmap.range(..ord).next_back())
                    .is_none()
        })
    }

    fn remove_node(&mut self, node_id: u64, sink: &dyn vesuvite_gpu_abi::parity::ParitySink) {
        use vesuvite_gpu_abi::parity::{IncompleteReason, Validator};

        let Some(old) = self.nodes.remove(&node_id) else {
            return;
        };
        let qkey = (old.submit_id.queue_family, old.submit_id.queue_index);
        let bridge_waits: Vec<QfotTrackedWait> = old
            .waits
            .into_iter()
            .filter(|w| !w.already_satisfied)
            .collect();
        if !bridge_waits.is_empty() {
            let mut remaining = Vec::new();
            for wt in bridge_waits {
                let mut coalesced = false;
                if let Some(existing_slots) = self.evicted_bridges_by_queue.get_mut(&qkey) {
                    'slot_scan: for ws in existing_slots.iter_mut() {
                        for (ord, existing_wt) in ws.iter_mut() {
                            if existing_wt.op.sem_key() == wt.op.sem_key()
                                && existing_wt.op.value == wt.op.value
                                && existing_wt.op.stage_mask == wt.op.stage_mask
                            {
                                if old.submit_id.ordinal > *ord {
                                    *ord = old.submit_id.ordinal;
                                }
                                coalesced = true;
                                break 'slot_scan;
                            }
                        }
                    }
                }
                if !coalesced {
                    remaining.push(wt);
                }
            }
            if !remaining.is_empty() {
                if self.evicted_bridge_count < self.max_nodes {
                    let slot: Vec<(u64, QfotTrackedWait)> = remaining
                        .into_iter()
                        .map(|wt| (old.submit_id.ordinal, wt))
                        .collect();
                    self.evicted_bridges_by_queue
                        .entry(qkey)
                        .or_default()
                        .push(slot);
                    self.evicted_bridge_count += 1;
                } else if remaining.iter().any(|wt| !self.is_dead_end_bridge_wait(wt)) {
                    let entry = self.evicted_bridge_overflow_by_queue.entry(qkey).or_insert(0);
                    if old.submit_id.ordinal > *entry {
                        *entry = old.submit_id.ordinal;
                    }
                }
            }
        }
        if let Some(qmap) = self.queue_nodes.get_mut(&qkey) {
            if let Some(ids) = qmap.get_mut(&old.submit_id.ordinal) {
                ids.retain(|&id| id != node_id);
                if ids.is_empty() {
                    qmap.remove(&old.submit_id.ordinal);
                }
            }
            if qmap.is_empty() {
                self.queue_nodes.remove(&qkey);
            }
        }
        for sig in &old.signals {
            let sk = sig.sem_key();
            let ev = self.max_evicted_signal_by_sem.entry(sk).or_insert(0);
            if sig.value > *ev {
                *ev = sig.value;
            }
            if let Some(sem_map) = self.signals_by_sem.get_mut(&sk) {
                if let Some(entries) = sem_map.get_mut(&sig.value) {
                    entries.retain(|&(id, _)| id != node_id);
                    if entries.is_empty() {
                        sem_map.remove(&sig.value);
                    }
                }
                if sem_map.is_empty() {
                    self.signals_by_sem.remove(&sk);
                }
            }
        }
        for key in old.evicted_releases {
            self.record_evicted_node_release(key, old.submit_id, false, sink);
        }
        let mut kept_releases = VecDeque::with_capacity(self.pending_releases.len());
        let mut evicted_rels = Vec::new();
        while let Some(rel) = self.pending_releases.pop_front() {
            if rel.node == node_id {
                evicted_rels.push(rel);
            } else {
                kept_releases.push_back(rel);
            }
        }
        self.pending_releases = kept_releases;
        for rel in evicted_rels {
            self.record_evicted_node_release(rel.key, rel.submit_id, true, sink);
        }

        let mut kept_acquires = VecDeque::with_capacity(self.pending_acquires.len());
        while let Some(acq) = self.pending_acquires.pop_front() {
            if acq.node == node_id {
                sink.record_incomplete(
                    Validator::War,
                    IncompleteReason::HistoryEvicted,
                    &format!(
                        "qfot acquire evicted with node: handle={:#x} gen={} submit={:?}",
                        acq.key.resource.raw_handle, acq.key.resource.generation, acq.submit_id,
                    ),
                );
            } else {
                kept_acquires.push_back(acq);
            }
        }
        self.pending_acquires = kept_acquires;
    }

    fn diagnose_from_slice(&self, candidates: &[PendingTransfer], acq: &PendingTransfer, allow_exact: bool) -> Option<String> {
        if allow_exact
            && let Some(rel) = candidates.iter().find(|r| r.key == acq.key)
        {
            return Some(format!(
                "qfot acquire {:?} has matching release {:?} without qualifying execution-order path (handle={:#x} gen={})",
                acq.submit_id, rel.submit_id, acq.key.resource.raw_handle, acq.key.resource.generation,
            ));
        }
        if let Some(rel) = candidates.iter().find(|r| Self::is_layout_mismatch(&r.key, &acq.key)) {
            return Some(format!(
                "qfot acquire layout mismatch: release ({}->{}) vs acquire ({}->{}) handle={:#x}",
                rel.key.old_layout,
                rel.key.new_layout,
                acq.key.old_layout,
                acq.key.new_layout,
                acq.key.resource.raw_handle,
            ));
        }
        if let Some(rel) = candidates.iter().find(|r| {
            r.key.resource == acq.key.resource
                && r.key.src_family == acq.key.src_family
                && r.key.dst_family == acq.key.dst_family
        }) {
            return Some(format!(
                "qfot acquire range mismatch (overlap={}): release {:?} vs acquire {:?} handle={:#x}",
                rel.key.range.overlaps(&acq.key.range),
                rel.key.range,
                acq.key.range,
                acq.key.resource.raw_handle,
            ));
        }
        if let Some(rel) = candidates.iter().find(|r| r.key.resource == acq.key.resource) {
            return Some(format!(
                "qfot acquire family mismatch: release {}->{} vs acquire {}->{} handle={:#x}",
                rel.key.src_family,
                rel.key.dst_family,
                acq.key.src_family,
                acq.key.dst_family,
                acq.key.resource.raw_handle,
            ));
        }
        if let Some(rel) = candidates.iter().find(|r| {
            r.key.resource.raw_handle == acq.key.resource.raw_handle
                && r.key.resource.is_image == acq.key.resource.is_image
        }) {
            return Some(format!(
                "qfot acquire generation mismatch: release gen={} vs acquire gen={} handle={:#x}",
                rel.key.resource.generation,
                acq.key.resource.generation,
                acq.key.resource.raw_handle,
            ));
        }
        None
    }

    fn diagnose_unresolved_acquire(&self, acq: &PendingTransfer) -> String {
        let matching = self.live_releases_for_resource(
            acq.key.resource.raw_handle,
            acq.key.resource.is_image,
        );
        if !matching.is_empty() {
            let reachable_nodes = self.reachable_ancestors(acq.node, true);
            let (reachable, unreachable): (Vec<_>, Vec<_>) = matching
                .into_iter()
                .partition(|r| reachable_nodes.contains(&r.node));
            if let Some(msg) = self.diagnose_from_slice(&reachable, acq, false) {
                return msg;
            }
            if let Some(msg) = self.diagnose_from_slice(&unreachable, acq, true) {
                return msg;
            }
        }
        format!(
            "qfot acquire without matching release: handle={:#x} gen={} {}->{} submit={:?}",
            acq.key.resource.raw_handle,
            acq.key.resource.generation,
            acq.key.src_family,
            acq.key.dst_family,
            acq.submit_id,
        )
    }
}

#[allow(dead_code)]
pub(crate) fn run_qfot_if_enabled(
    gate: &vesuvite_gpu_abi::parity::ParityGate,
    build: impl FnOnce() -> QfotSubmission,
    tracker: &Mutex<QfotTracker>,
    sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
) {
    if gate.is_enabled() {
        let sub = build();
        tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .record_submission(sub, sink);
    }
}

#[cfg(test)]
mod parity_qfot_tests {
    use super::*;
    use vesuvite_gpu_abi::parity::{IncompleteReason, ParityGate, RowStatus, TestSink, Validator};

    const ALL_CMDS: u64 = vk::PipelineStageFlags2::ALL_COMMANDS.as_raw();
    const COPY_FAM: u32 = 1;
    const GFX_FAM: u32 = 0;

    fn img_res(handle: u64, generation: u64) -> QfotResourceId {
        QfotResourceId {
            raw_handle: handle,
            generation,
            is_image: true,
        }
    }

    fn img_range(base_mip: u32, level_count: u32) -> QfotRange {
        QfotRange::Image {
            aspect_mask: vk::ImageAspectFlags::COLOR.as_raw(),
            base_mip,
            level_count,
            base_layer: 0,
            layer_count: 1,
        }
    }

    fn barrier(
        resource: QfotResourceId,
        range: QfotRange,
        old_layout: u32,
        new_layout: u32,
        src_family: u32,
        dst_family: u32,
        executing_family: u32,
    ) -> QfotBarrier {
        QfotBarrier {
            resource,
            range,
            old_layout,
            new_layout,
            src_family,
            dst_family,
            executing_family,
        }
    }

    fn submit_id(queue_family: u32, queue_index: u32, ordinal: u64) -> QfotSubmitId {
        QfotSubmitId {
            queue_family,
            queue_index,
            ordinal,
        }
    }

    fn tl(semaphore: u64, value: u64, stage_mask: u64) -> QfotTimelineOp {
        QfotTimelineOp {
            semaphore,
            generation: 1,
            value,
            stage_mask,
            initial_satisfied: None,
        }
    }

    fn tl_gen(semaphore: u64, generation: u32, value: u64, stage_mask: u64) -> QfotTimelineOp {
        QfotTimelineOp {
            semaphore,
            generation,
            value,
            stage_mask,
            initial_satisfied: None,
        }
    }

    fn assert_acquire_history_evicted(
        sink: &TestSink,
        res: QfotResourceId,
        submit: QfotSubmitId,
        context: &str,
    ) {
        assert_eq!(
            sink.fault_count(Validator::War),
            0,
            "{context}: expected zero faults, got {:?}",
            sink.faults(Validator::War),
        );
        assert_eq!(
            sink.witness(Validator::War),
            0,
            "{context}: expected zero witnesses",
        );
        let expected = format!(
            "qfot acquire order obscured by evicted semaphore history: handle={:#x} gen={} submit={:?}",
            res.raw_handle, res.generation, submit,
        );
        let incompletes = sink.incompletes(Validator::War);
        assert!(
            incompletes.iter().any(|(reason, detail)| {
                *reason == IncompleteReason::HistoryEvicted && detail == &expected
            }),
            "{context}: expected acquire HistoryEvicted detail {expected:?}, got {incompletes:?}",
        );
    }

    #[test]
    fn parity_acquire_before_matching_timeline_signal() {
        let res = img_res(0x1000, 1);
        let range = img_range(0, 1);

        // 1. Clean release -> timeline signal (ALL_COMMANDS) -> acquire resolves cleanly.
        {
            let mut tracker = QfotTracker::new();
            let sink = TestSink::new();
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(COPY_FAM, 0, 1),
                    waits: vec![],
                    signals: vec![tl(0xA1, 5, ALL_CMDS)],
                    barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
                },
                &sink,
            );
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(GFX_FAM, 0, 1),
                    waits: vec![tl(0xA1, 5, ALL_CMDS)],
                    signals: vec![],
                    barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
                },
                &sink,
            );
            tracker.finalize(&sink);
            assert!(sink.witness(Validator::War) > 0);
            assert_eq!(sink.fault_count(Validator::War), 0);
            assert_eq!(sink.incomplete_count(Validator::War), 0);
            assert_eq!(sink.report().row(Validator::War).unwrap().status, RowStatus::Clean);
        }

        // 2. Acquire submitted before its matching release + signal stays pending, then resolves.
        {
            let mut tracker = QfotTracker::new();
            let sink = TestSink::new();
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(GFX_FAM, 0, 1),
                    waits: vec![tl(0xB2, 10, ALL_CMDS)],
                    signals: vec![],
                    barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
                },
                &sink,
            );
            assert_eq!(tracker.pending_acquire_count(), 1);
            assert_eq!(sink.witness(Validator::War), 0);
            assert_eq!(sink.fault_count(Validator::War), 0);

            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(COPY_FAM, 0, 2),
                    waits: vec![],
                    signals: vec![tl(0xB2, 10, ALL_CMDS)],
                    barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
                },
                &sink,
            );
            assert_eq!(tracker.pending_acquire_count(), 0);
            assert_eq!(tracker.pending_release_count(), 0);
            tracker.finalize(&sink);
            assert!(sink.witness(Validator::War) > 0);
            assert_eq!(sink.fault_count(Validator::War), 0);
            assert_eq!(sink.incomplete_count(Validator::War), 0);
        }

        // 3. Wrong resource generation cannot satisfy the acquire.
        {
            let mut tracker = QfotTracker::new();
            let sink = TestSink::new();
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(COPY_FAM, 0, 1),
                    waits: vec![],
                    signals: vec![tl(0xC3, 1, ALL_CMDS)],
                    barriers: vec![barrier(img_res(0x2000, 1), range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
                },
                &sink,
            );
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(GFX_FAM, 0, 1),
                    waits: vec![tl(0xC3, 1, ALL_CMDS)],
                    signals: vec![],
                    barriers: vec![barrier(img_res(0x2000, 2), range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
                },
                &sink,
            );
            assert_eq!(tracker.pending_acquire_count(), 1);
            tracker.finalize(&sink);
            let faults = sink.faults(Validator::War);
            assert_eq!(faults.len(), 1);
            assert_eq!(faults[0].0, "qfot_unresolved_acquire");
            assert!(faults[0].1.contains("generation mismatch"), "{}", faults[0].1);
            assert_eq!(sink.witness(Validator::War), 1);
        }

        // 4. Insufficient timeline value (signal.value < wait.value) cannot satisfy the acquire.
        {
            let mut tracker = QfotTracker::new();
            let sink = TestSink::new();
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(COPY_FAM, 0, 1),
                    waits: vec![],
                    signals: vec![tl(0xD4, 4, ALL_CMDS)],
                    barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
                },
                &sink,
            );
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(GFX_FAM, 0, 1),
                    waits: vec![tl(0xD4, 5, ALL_CMDS)],
                    signals: vec![],
                    barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
                },
                &sink,
            );
            assert_eq!(tracker.pending_acquire_count(), 1);
            tracker.finalize(&sink);
            assert_eq!(sink.fault_count(Validator::War), 1);
            assert_eq!(sink.faults(Validator::War)[0].0, "qfot_unresolved_acquire");
        }

        // 5. Wrong/empty stage scope (stage_mask == 0 or inverted TOP/BOTTOM) cannot satisfy the acquire.
        for (sig_stage, wait_stage) in [
            (0u64, ALL_CMDS),
            (ALL_CMDS, 0u64),
            (vk::PipelineStageFlags2::TOP_OF_PIPE.as_raw(), ALL_CMDS),
            (ALL_CMDS, vk::PipelineStageFlags2::BOTTOM_OF_PIPE.as_raw()),
        ] {
            let mut tracker = QfotTracker::new();
            let sink = TestSink::new();
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(COPY_FAM, 0, 1),
                    waits: vec![],
                    signals: vec![tl(0xE5, 7, sig_stage)],
                    barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
                },
                &sink,
            );
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(GFX_FAM, 0, 1),
                    waits: vec![tl(0xE5, 7, wait_stage)],
                    signals: vec![],
                    barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
                },
                &sink,
            );
            assert_eq!(tracker.pending_acquire_count(), 1);
            tracker.finalize(&sink);
            assert_eq!(sink.fault_count(Validator::War), 1);
            assert_eq!(sink.faults(Validator::War)[0].0, "qfot_unresolved_acquire");
        }

        // 6. Unrelated timeline semaphore signal cannot satisfy the acquire.
        {
            let mut tracker = QfotTracker::new();
            let sink = TestSink::new();
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(COPY_FAM, 0, 1),
                    waits: vec![],
                    signals: vec![tl(0x1111, 9, ALL_CMDS)],
                    barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
                },
                &sink,
            );
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(GFX_FAM, 0, 1),
                    waits: vec![tl(0x2222, 9, ALL_CMDS)],
                    signals: vec![],
                    barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
                },
                &sink,
            );
            tracker.finalize(&sink);
            assert_eq!(sink.fault_count(Validator::War), 1);
            assert_eq!(sink.faults(Validator::War)[0].0, "qfot_unresolved_acquire");
        }

        // 7. Mismatched range, layout, family, and half-ignored barriers fault cleanly with clear codes.
        {
            let mut tracker = QfotTracker::new();
            let sink = TestSink::new();
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(COPY_FAM, 0, 1),
                    waits: vec![],
                    signals: vec![tl(0x70, 1, ALL_CMDS)],
                    barriers: vec![
                        barrier(res, img_range(0, 2), 1, 2, COPY_FAM, GFX_FAM, COPY_FAM),
                        barrier(res, range, 1, 2, vk::QUEUE_FAMILY_IGNORED, GFX_FAM, COPY_FAM),
                        barrier(res, range, 1, 2, COPY_FAM, vk::QUEUE_FAMILY_IGNORED, COPY_FAM),
                        barrier(res, range, 1, 2, 2, 3, COPY_FAM),
                    ],
                },
                &sink,
            );
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(GFX_FAM, 0, 1),
                    waits: vec![tl(0x70, 1, ALL_CMDS)],
                    signals: vec![],
                    barriers: vec![barrier(res, img_range(0, 1), 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
                },
                &sink,
            );
            tracker.finalize(&sink);
            let faults = sink.faults(Validator::War);
            let codes: Vec<&str> = faults.iter().map(|(c, _)| *c).collect();
            assert!(codes.contains(&"qfot_half_ignored_family"), "{faults:?}");
            assert!(codes.contains(&"qfot_wrong_executing_family"), "{faults:?}");
            assert!(
                faults
                    .iter()
                    .any(|(c, d)| *c == "qfot_unresolved_acquire" && d.contains("range mismatch")),
                "{faults:?}"
            );
        }

        // Layout mismatch and src/dst family mismatch.
        {
            let mut tracker = QfotTracker::new();
            let sink = TestSink::new();
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(COPY_FAM, 0, 1),
                    waits: vec![],
                    signals: vec![tl(0x71, 1, ALL_CMDS)],
                    barriers: vec![
                        barrier(img_res(0x3000, 1), range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM),
                        barrier(img_res(0x3001, 1), range, 1, 2, COPY_FAM, 2, COPY_FAM),
                    ],
                },
                &sink,
            );
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(GFX_FAM, 0, 1),
                    waits: vec![tl(0x71, 1, ALL_CMDS)],
                    signals: vec![],
                    barriers: vec![
                        barrier(img_res(0x3000, 1), range, 1, 3, COPY_FAM, GFX_FAM, GFX_FAM),
                        barrier(img_res(0x3001, 1), range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM),
                    ],
                },
                &sink,
            );
            tracker.finalize(&sink);
            let faults = sink.faults(Validator::War);
            assert!(
                faults
                    .iter()
                    .any(|(c, d)| *c == "qfot_unresolved_acquire" && d.contains("layout mismatch")),
                "{faults:?}"
            );
            assert!(
                faults
                    .iter()
                    .any(|(c, d)| *c == "qfot_unresolved_acquire" && d.contains("family mismatch")),
                "{faults:?}"
            );
        }

        // 8. Disabled gate wrapper does not evaluate closure, does not lock tracker, and records (0, 0).
        {
            let gate = ParityGate::with_env("VSV_TEST_S0C_DISABLED_PARITY_GATE");
            let tracker = Mutex::new(QfotTracker::new());
            let sink = TestSink::new();
            let _held = tracker.lock().unwrap();
            run_qfot_if_enabled(
                &gate,
                || panic!("disabled parity gate must not evaluate submission builder"),
                &tracker,
                &sink,
            );
            assert_eq!((sink.witness(Validator::War), sink.fault_count(Validator::War)), (0, 0));
            assert_eq!(sink.incomplete_count(Validator::War), 0);
        }
    }

    #[test]
    fn parity_qfot_queue_bridging_stale_wait_and_range_overlap() {
        let res = img_res(0x4000, 1);
        let range = img_range(0, 1);

        // Release on copy ord 1 -> pure signal bridge on copy ord 2 -> pure wait on gfx ord 1 -> acquire on gfx ord 2.
        {
            let mut tracker = QfotTracker::new();
            let sink = TestSink::new();
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(COPY_FAM, 0, 1),
                    waits: vec![],
                    signals: vec![],
                    barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
                },
                &sink,
            );
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(GFX_FAM, 0, 1),
                    waits: vec![tl(0x90, 3, ALL_CMDS)],
                    signals: vec![],
                    barriers: vec![],
                },
                &sink,
            );
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(GFX_FAM, 0, 2),
                    waits: vec![],
                    signals: vec![],
                    barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
                },
                &sink,
            );
            assert_eq!(tracker.pending_acquire_count(), 1);
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(COPY_FAM, 0, 2),
                    waits: vec![],
                    signals: vec![tl(0x90, 3, ALL_CMDS)],
                    barriers: vec![],
                },
                &sink,
            );
            assert_eq!(tracker.pending_acquire_count(), 0);
            tracker.finalize(&sink);
            assert_eq!(sink.witness(Validator::War), 1);
            assert_eq!(sink.fault_count(Validator::War), 0);
        }

        // Stale wait on an earlier already-signaled value must not resolve a later release.
        {
            let mut tracker = QfotTracker::new();
            let sink = TestSink::new();
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(COPY_FAM, 0, 1),
                    waits: vec![],
                    signals: vec![tl(0x91, 1, ALL_CMDS)],
                    barriers: vec![],
                },
                &sink,
            );
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(COPY_FAM, 0, 2),
                    waits: vec![],
                    signals: vec![tl(0x91, 2, ALL_CMDS)],
                    barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
                },
                &sink,
            );
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(GFX_FAM, 0, 1),
                    waits: vec![tl(0x91, 1, ALL_CMDS)],
                    signals: vec![],
                    barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
                },
                &sink,
            );
            tracker.finalize(&sink);
            assert_eq!(sink.fault_count(Validator::War), 1);
        }

        // Same-family and both-ignored barriers are silently ignored; unpaired release is incomplete on finalize.
        {
            let mut tracker = QfotTracker::new();
            let sink = TestSink::new();
            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(GFX_FAM, 0, 1),
                    waits: vec![],
                    signals: vec![],
                    barriers: vec![
                        barrier(res, range, 1, 2, GFX_FAM, GFX_FAM, GFX_FAM),
                        barrier(res, range, 1, 2, vk::QUEUE_FAMILY_IGNORED, vk::QUEUE_FAMILY_IGNORED, GFX_FAM),
                    ],
                },
                &sink,
            );
            tracker.finalize(&sink);
            assert_eq!(sink.witness(Validator::War), 0);
            assert_eq!(sink.fault_count(Validator::War), 0);
            assert_eq!(sink.incomplete_count(Validator::War), 0);

            tracker.record_submission(
                QfotSubmission {
                    id: submit_id(COPY_FAM, 0, 1),
                    waits: vec![],
                    signals: vec![],
                    barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
                },
                &sink,
            );
            tracker.finalize(&sink);
            assert_eq!(sink.fault_count(Validator::War), 0);
            assert_eq!(sink.incompletes(Validator::War).len(), 1);
            assert_eq!(sink.incompletes(Validator::War)[0].0, IncompleteReason::UnresolvedDependency);
            // Calling finalize a second time is idempotent.
            tracker.finalize(&sink);
            assert_eq!(sink.incompletes(Validator::War).len(), 1);
        }

        // Buffer and image range overlap edge cases (WHOLE_SIZE, REMAINING_*).
        let b1 = QfotRange::Buffer { offset: 0, size: 64 };
        let b2 = QfotRange::Buffer { offset: 64, size: 64 };
        let b3 = QfotRange::Buffer { offset: 32, size: vk::WHOLE_SIZE };
        assert!(!b1.overlaps(&b2));
        assert!(b1.overlaps(&b3));
        assert!(b2.overlaps(&b3));
        assert!(!b1.overlaps(&img_range(0, 1)));
        let i_rem = QfotRange::Image {
            aspect_mask: vk::ImageAspectFlags::COLOR.as_raw(),
            base_mip: 2,
            level_count: vk::REMAINING_MIP_LEVELS,
            base_layer: 0,
            layer_count: vk::REMAINING_ARRAY_LAYERS,
        };
        assert!(!img_range(0, 2).overlaps(&i_rem));
        assert!(img_range(1, 2).overlaps(&i_rem));

        // Bounded eviction records HistoryEvicted instead of false-faulting.
        let mut tiny = QfotTracker::with_limits(2, 2);
        let evict_sink = TestSink::new();
        tiny.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl(0xF0, 1, ALL_CMDS)],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &evict_sink,
        );
        tiny.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 2),
                waits: vec![],
                signals: vec![tl(0xF0, 2, ALL_CMDS)],
                barriers: vec![],
            },
            &evict_sink,
        );
        tiny.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 3),
                waits: vec![],
                signals: vec![tl(0xF0, 3, ALL_CMDS)],
                barriers: vec![],
            },
            &evict_sink,
        );
        assert_eq!(evict_sink.fault_count(Validator::War), 0);
        assert_eq!(evict_sink.incompletes(Validator::War).len(), 1);
        assert_eq!(evict_sink.incompletes(Validator::War)[0].0, IncompleteReason::HistoryEvicted);

        // Stage scope helper recognizes ALL_COMMANDS / BOTTOM_OF_PIPE -> ALL_COMMANDS / TOP_OF_PIPE only.
        assert!(stage_scope_covers(ALL_CMDS, ALL_CMDS));
        assert!(stage_scope_covers(
            vk::PipelineStageFlags2::BOTTOM_OF_PIPE.as_raw(),
            vk::PipelineStageFlags2::TOP_OF_PIPE.as_raw(),
        ));
        assert!(!stage_scope_covers(
            vk::PipelineStageFlags2::VERTEX_SHADER.as_raw(),
            vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw(),
        ));
        assert!(!stage_scope_covers(0, ALL_CMDS));
        assert!(!stage_scope_covers(ALL_CMDS, 0));
    }

    #[test]
    fn parity_qfot_initial_progress_and_evicted_signal_never_false_prove() {
        let res = QfotResourceId { raw_handle: 0xAA, generation: 1, is_image: true };
        let range = img_range(0, 1);

        let mut tracker = QfotTracker::new();
        let sink = TestSink::new();
        tracker.note_semaphore_initial(0x70, 1, 5);
        tracker.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl(0x70, 5, ALL_CMDS)],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &sink,
        );
        tracker.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl(0x70, 6, ALL_CMDS)],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &sink,
        );
        tracker.finalize(&sink);
        assert_eq!(sink.witness(Validator::War), 1);
        assert_eq!(sink.fault_count(Validator::War), 1);

        let mut gen_tracker = QfotTracker::new();
        let gen_sink = TestSink::new();
        gen_tracker.note_semaphore_initial(0x70, 1, 5);
        gen_tracker.note_semaphore_initial(0x70, 2, 0);
        gen_tracker.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl_gen(0x70, 2, 5, ALL_CMDS)],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &gen_sink,
        );
        gen_tracker.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl_gen(0x70, 2, 5, ALL_CMDS)],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &gen_sink,
        );
        gen_tracker.finalize(&gen_sink);
        assert_eq!(gen_sink.witness(Validator::War), 1);
        assert_eq!(gen_sink.fault_count(Validator::War), 0);

        let mut ord_tracker = QfotTracker::new();
        let ord_sink = TestSink::new();
        ord_tracker.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl(0x72, 5, ALL_CMDS)],
                barriers: vec![],
            },
            &ord_sink,
        );
        ord_tracker.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 2),
                waits: vec![],
                signals: vec![tl(0x72, 6, ALL_CMDS)],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &ord_sink,
        );
        ord_tracker.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl(0x72, 5, ALL_CMDS)],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &ord_sink,
        );
        ord_tracker.finalize(&ord_sink);
        assert_eq!(ord_sink.fault_count(Validator::War), 1);

        // Finding #3 regression: cross-queue release (wait 5, signal 6) + acquire (wait 5) must stay pending until finalize so a third queue's late signal 5 exposes the unordered acquire.
        let mut xq_tracker = QfotTracker::new();
        let xq_sink = TestSink::new();
        xq_tracker.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![tl(0x73, 5, ALL_CMDS)],
                signals: vec![tl(0x73, 6, ALL_CMDS)],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &xq_sink,
        );
        xq_tracker.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl(0x73, 5, ALL_CMDS)],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &xq_sink,
        );
        assert_eq!(xq_tracker.pending_acquire_count(), 1);
        assert_eq!(xq_sink.witness(Validator::War), 0);
        xq_tracker.record_submission(
            QfotSubmission {
                id: submit_id(2, 0, 1),
                waits: vec![],
                signals: vec![tl(0x73, 5, ALL_CMDS)],
                barriers: vec![],
            },
            &xq_sink,
        );
        xq_tracker.finalize(&xq_sink);
        assert_eq!(xq_sink.fault_count(Validator::War), 1);

        // Sparse-bridge centralized queue-boundary signal on same queue orders prior release before acquire.
        let mut bridge_tracker = QfotTracker::new();
        let bridge_sink = TestSink::new();
        bridge_tracker.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &bridge_sink,
        );
        bridge_tracker.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 2),
                waits: vec![],
                signals: vec![tl(0x74, 1, ALL_CMDS)],
                barriers: vec![],
            },
            &bridge_sink,
        );
        bridge_tracker.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl(0x74, 1, ALL_CMDS)],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &bridge_sink,
        );
        bridge_tracker.finalize(&bridge_sink);
        assert_eq!(bridge_sink.witness(Validator::War), 1);
        assert_eq!(bridge_sink.fault_count(Validator::War), 0);

        // Three-queue sparse bridge chain under shutdown admission closure: Queue A release -> T1 -> Queue B bind_sparse (acquires lease) -> admission closes -> bridge submit2 inherits lease + T1 and signals T2 -> Queue C acquire.
        let mut bridge3_tracker = QfotTracker::new();
        let bridge3_sink = TestSink::new();
        let bridge_gate = std::sync::Arc::new(vesuvite_gpu_abi::parity::LeaseTracker::new());
        let mut sparse_cache = SparseBridgeWaitCache::default();
        const COMPUTE_FAM: u32 = 2;
        const BRIDGE_BIN_SEM: u64 = 0xB10D;
        bridge3_tracker.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl(0x75, 1, ALL_CMDS)],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &bridge3_sink,
        );
        let bridge_bin_sem = vk::Semaphore::from_raw(BRIDGE_BIN_SEM);
        let wait_sem_raw = vk::Semaphore::from_raw(0x75);
        let wait_sems = [wait_sem_raw];
        let wait_vals = [1u64];
        let mut tl_info = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_vals);
        let bind_info = vk::BindSparseInfo::default()
            .wait_semaphores(&wait_sems)
            .push_next(&mut tl_info);
        // F134 mismatch regressions: missing timeline info, value mismatch, and missing fence metadata must all reject without substitution.
        let bind_no_tl = vk::BindSparseInfo::default().wait_semaphores(&wait_sems);
        assert!(unsafe { extract_sparse_timeline_waits(&bind_no_tl, &[(FenceHandle::from_parts(0, 1), 1)]) }.is_err());
        assert!(unsafe { extract_sparse_timeline_waits(&bind_info, &[(FenceHandle::from_parts(0, 1), 99)]) }.is_err());
        assert!(unsafe { extract_sparse_timeline_waits(&bind_info, &[]) }.is_err());
        let extracted_waits =
            unsafe { extract_sparse_timeline_waits(&bind_info, &[(FenceHandle::from_parts(0, 1), 1)]) }
                .expect("complete paired sparse wait must parse");
        assert_eq!(extracted_waits, vec![tl(0x75, 1, ALL_CMDS)]);
        let sparse_lease = bridge_gate
            .try_acquire()
            .expect("bind_sparse acquires single lease before shutdown closes admission");
        sparse_cache.record_admitted(
            BRIDGE_BIN_SEM,
            extracted_waits,
            Vec::new(),
            std::rc::Rc::new(sparse_lease),
        );
        let bridge_gate_drain = std::sync::Arc::clone(&bridge_gate);
        let bridge_drain_thread = std::thread::spawn(move || {
            bridge_gate_drain.begin_drain();
        });
        while !bridge_gate.is_draining() {
            std::thread::yield_now();
        }
        let mut bridge_auto_probed = false;
        let (bridge_auto_lease, bridge_leases, _, bridge_active, bridge_waits, _) =
            resolve_qfot_submit_with_bridge(
                QfotSubmitMode::Auto,
                &mut sparse_cache,
                &[(bridge_bin_sem, vk::PipelineStageFlags2::ALL_COMMANDS)],
                || {
                    bridge_auto_probed = true;
                    bridge_gate.try_acquire()
                },
            );
        assert!(bridge_active, "bridge submit must remain active after admission closes under bind_sparse lease");
        assert!(!bridge_auto_probed, "bridge submit must inherit bind_sparse admission without probing Auto");
        assert!(bridge_auto_lease.is_none());
        assert_eq!(bridge_leases.len(), 1);
        assert_eq!(bridge_waits.len(), 1);
        assert_eq!(bridge_gate.active_count(), 1, "lease must remain held through bridge settlement");
        bridge3_tracker.record_submission(
            QfotSubmission {
                id: submit_id(COMPUTE_FAM, 0, 1),
                waits: bridge_waits,
                signals: vec![tl(0x76, 1, ALL_CMDS)],
                barriers: vec![],
            },
            &bridge3_sink,
        );
        drop(bridge_leases);
        bridge_drain_thread.join().unwrap();
        bridge3_tracker.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl(0x76, 1, ALL_CMDS)],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &bridge3_sink,
        );
        bridge3_tracker.finalize(&bridge3_sink);
        assert_eq!(bridge3_sink.witness(Validator::War), 1);
        assert_eq!(bridge3_sink.fault_count(Validator::War), 0);

        // Denied bind_sparse admission must also short-circuit bridge Auto without re-probing.
        let mut denied_cache = SparseBridgeWaitCache::<()>::default();
        denied_cache.record_denied(BRIDGE_BIN_SEM);
        let mut denied_probed = false;
        let (_, _, _, denied_active, denied_waits, _) = resolve_qfot_submit_with_bridge(
            QfotSubmitMode::Auto,
            &mut denied_cache,
            &[(bridge_bin_sem, vk::PipelineStageFlags2::ALL_COMMANDS)],
            || {
                denied_probed = true;
                Some(())
            },
        );
        assert!(!denied_active);
        assert!(!denied_probed);
        assert!(denied_waits.is_empty());

        // Transitive eviction regression (F132): 3-node cap with release T1=2 -> bridge(wait T1=1, signal T2=1) -> acquire(wait T2=1), then 4th submit evicts release. Finalize must report HistoryEvicted with zero faults.
        let mut transitive_evict = QfotTracker::with_limits(3, 8);
        let te_sink = TestSink::new();
        transitive_evict.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl(0x81, 2, ALL_CMDS)],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &te_sink,
        );
        transitive_evict.record_submission(
            QfotSubmission {
                id: submit_id(COMPUTE_FAM, 0, 1),
                waits: vec![tl(0x81, 1, ALL_CMDS)],
                signals: vec![tl(0x82, 1, ALL_CMDS)],
                barriers: vec![],
            },
            &te_sink,
        );
        transitive_evict.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl(0x82, 1, ALL_CMDS)],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &te_sink,
        );
        transitive_evict.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 2),
                waits: vec![],
                signals: vec![tl(0x83, 1, ALL_CMDS)],
                barriers: vec![],
            },
            &te_sink,
        );
        transitive_evict.finalize(&te_sink);
        assert_acquire_history_evicted(
            &te_sink,
            res,
            submit_id(GFX_FAM, 0, 1),
            "transitive_evict",
        );

        // Same-queue predecessor eviction regression (F132): release without signal followed by same-queue T=2 signal, acquire waits T=1, 4th submit evicts release. Finalize must report HistoryEvicted with zero faults.
        let mut same_q_evict = QfotTracker::with_limits(3, 8);
        let sq_sink = TestSink::new();
        same_q_evict.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &sq_sink,
        );
        same_q_evict.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 2),
                waits: vec![],
                signals: vec![tl(0x85, 2, ALL_CMDS)],
                barriers: vec![],
            },
            &sq_sink,
        );
        same_q_evict.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl(0x85, 1, ALL_CMDS)],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &sq_sink,
        );
        same_q_evict.record_submission(
            QfotSubmission {
                id: submit_id(COMPUTE_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl(0x86, 1, ALL_CMDS)],
                barriers: vec![],
            },
            &sq_sink,
        );
        same_q_evict.finalize(&sq_sink);
        assert_acquire_history_evicted(
            &sq_sink,
            res,
            submit_id(GFX_FAM, 0, 1),
            "same_q_evict",
        );

        // F132 negative control: evicting an unrelated Graphics signal must not hide a real mismatched-layout acquire fault when release and acquire are both still live.
        let mut unrel_evict = QfotTracker::with_limits(2, 8);
        let unrel_sink = TestSink::new();
        unrel_evict.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl(0x87, 1, ALL_CMDS)],
                barriers: vec![],
            },
            &unrel_sink,
        );
        unrel_evict.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &unrel_sink,
        );
        unrel_evict.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 2),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 3, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &unrel_sink,
        );
        unrel_evict.finalize(&unrel_sink);
        assert_eq!(
            unrel_sink.fault_count(Validator::War),
            1,
            "unrelated eviction on Graphics must not obscure a real acquire fault"
        );

        // F132 negative control 2: an unrelated evicted wait on Graphics must not hide a real mismatched-layout acquire fault (or an unsynchronized same-key acquire).
        let mut unrel_wait = QfotTracker::with_limits(3, 8);
        let uw_sink = TestSink::new();
        unrel_wait.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl(0x88, 1, ALL_CMDS)],
                signals: vec![],
                barriers: vec![],
            },
            &uw_sink,
        );
        unrel_wait.record_submission(
            QfotSubmission {
                id: submit_id(COMPUTE_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl(0x88, 1, ALL_CMDS)],
                barriers: vec![],
            },
            &uw_sink,
        );
        unrel_wait.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &uw_sink,
        );
        unrel_wait.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 2),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 3, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &uw_sink,
        );
        unrel_wait.finalize(&uw_sink);
        assert_eq!(
            uw_sink.fault_count(Validator::War),
            1,
            "unrelated evicted wait on Graphics must not obscure a real acquire fault"
        );

        // F132 pending-release-cap eviction regression: 1-release cap with 4-node history evicts release A while all 4 nodes stay live; valid acquire waiting on same-queue signal T=2 must report HistoryEvicted with zero faults.
        let mut cap_evict = QfotTracker::with_limits(4, 1);
        let cap_sink = TestSink::new();
        let res_b = img_res(0x2000, 1);
        cap_evict.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &cap_sink,
        );
        cap_evict.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 2),
                waits: vec![],
                signals: vec![tl(0x89, 2, ALL_CMDS)],
                barriers: vec![],
            },
            &cap_sink,
        );
        cap_evict.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 3),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res_b, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &cap_sink,
        );
        cap_evict.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl(0x89, 1, ALL_CMDS)],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &cap_sink,
        );
        cap_evict.finalize(&cap_sink);
        assert_acquire_history_evicted(
            &cap_sink,
            res,
            submit_id(GFX_FAM, 0, 1),
            "cap_evict: pending-release cap eviction of valid release A must not fault acquire A",
        );
        assert!(
            cap_evict.evicted_release_keys.len() <= 1,
            "evicted_release_keys must remain bounded by max_pending (F139)"
        );

        // F132/F139 release-overflow churn control: live nodes hold exact evicted keys without spending budget, and even after 20 evicted-node releases overflow max_pending=1 on Copy, retained live evidence still faults a reachable layout mismatch on res_r3 while a genuinely displaced release reports HistoryEvicted.
        let mut rel_overflow = QfotTracker::with_limits(4, 1);
        let ro_sink = TestSink::new();
        let res_r1 = img_res(0x3001, 1);
        let res_r2 = img_res(0x3002, 1);
        let res_r3 = img_res(0x3003, 1);
        rel_overflow.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res_r1, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &ro_sink,
        );
        rel_overflow.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 2),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res_r2, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &ro_sink,
        );
        rel_overflow.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 3),
                waits: vec![],
                signals: vec![tl(0xB9, 1, ALL_CMDS)],
                barriers: vec![barrier(res_r3, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &ro_sink,
        );
        assert!(
            rel_overflow.evicted_release_keys.is_empty(),
            "live graph nodes must retain exact evicted release keys without consuming evicted-node budget"
        );
        rel_overflow.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl(0xB9, 1, ALL_CMDS)],
                signals: vec![],
                barriers: vec![barrier(res_r3, range, 1, 3, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &ro_sink,
        );
        rel_overflow.finalize(&ro_sink);
        let ro_faults = ro_sink.faults(Validator::War);
        assert_eq!(
            ro_faults.len(),
            1,
            "live-node evicted releases on Copy must never suppress a layout-mismatch acquire fault: {ro_faults:?}"
        );
        assert_eq!(ro_faults[0].0, "qfot_unresolved_acquire");
        assert!(
            ro_faults[0].1.contains("layout mismatch")
                && ro_faults[0].1.contains("release (1->2) vs acquire (1->3)"),
            "{ro_faults:?}"
        );

        let mut churn = QfotTracker::with_limits(3, 1);
        let ch_sink = TestSink::new();
        for i in 1u64..=20 {
            churn.record_submission(
                QfotSubmission {
                    id: submit_id(COPY_FAM, 0, i),
                    waits: vec![],
                    signals: vec![],
                    barriers: vec![barrier(img_res(0x4000 + i, 1), range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
                },
                &ch_sink,
            );
        }
        assert_eq!(
            churn.evicted_release_keys.len(),
            1,
            "evicted-node release map must stay bounded at max_pending=1 under churn (F139)"
        );
        assert!(
            churn
                .evicted_release_overflow_by_queue
                .contains_key(&(COPY_FAM, 0)),
            "churn beyond evicted-node budget must record queue interval overflow"
        );
        churn.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 21),
                waits: vec![],
                signals: vec![tl(0xBC, 1, ALL_CMDS)],
                barriers: vec![barrier(res_r3, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &ch_sink,
        );
        churn.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 22),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(img_res(0x4999, 1), range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &ch_sink,
        );
        churn.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl(0xBC, 1, ALL_CMDS)],
                signals: vec![],
                barriers: vec![barrier(res_r3, range, 1, 3, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &ch_sink,
        );
        churn.finalize(&ch_sink);
        let ch_faults = ch_sink.faults(Validator::War);
        assert_eq!(
            ch_faults.len(),
            1,
            "retained live-node mismatch on Copy after leaving pending_releases must still emit layout-mismatch fault after evicted-node churn overflow: {ch_faults:?}"
        );
        assert_eq!(ch_faults[0].0, "qfot_unresolved_acquire");
        assert!(
            ch_faults[0].1.contains("layout mismatch")
                && ch_faults[0].1.contains("release (1->2) vs acquire (1->3)"),
            "{ch_faults:?}"
        );

        // F132 exact-precedence positive control: exact evicted release A on a live QfotNode must take precedence over a later same-range/other-layout Copy release B.
        let mut exact_prec = QfotTracker::with_limits(4, 1);
        let ep_sink = TestSink::new();
        exact_prec.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res_r3, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &ep_sink,
        );
        exact_prec.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 2),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res_r1, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &ep_sink,
        );
        exact_prec.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 3),
                waits: vec![],
                signals: vec![tl(0xBD, 1, ALL_CMDS)],
                barriers: vec![barrier(res_r3, range, 1, 3, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &ep_sink,
        );
        exact_prec.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl(0xBD, 1, ALL_CMDS)],
                signals: vec![],
                barriers: vec![barrier(res_r3, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &ep_sink,
        );
        exact_prec.finalize(&ep_sink);
        assert_acquire_history_evicted(
            &ep_sink,
            res_r3,
            submit_id(GFX_FAM, 0, 1),
            "exact_prec: exact evicted release A on a reachable live node must take precedence over layout-mismatch B",
        );

        // F132 bridge-overflow negative control 1: overflowing bridge history on Compute must not hide missing synchronization between a Copy release and Graphics acquire.
        let mut br_overflow = QfotTracker::with_limits(2, 8);
        let bo_sink = TestSink::new();
        for i in 1u64..=5 {
            br_overflow.record_submission(
                QfotSubmission {
                    id: submit_id(COMPUTE_FAM, 0, i),
                    waits: vec![tl(0xB0 + i, 1, ALL_CMDS)],
                    signals: vec![],
                    barriers: vec![],
                },
                &bo_sink,
            );
        }
        assert!(
            br_overflow
                .evicted_bridge_overflow_by_queue
                .contains_key(&(COMPUTE_FAM, 0)),
            "bridge overflow must be recorded for Compute queue"
        );
        br_overflow.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res_r3, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &bo_sink,
        );
        br_overflow.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res_r3, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &bo_sink,
        );
        br_overflow.finalize(&bo_sink);
        assert_eq!(
            bo_sink.fault_count(Validator::War),
            1,
            "bridge overflow on Compute must not hide an unsynchronized Copy -> Graphics transfer"
        );

        // F132 bridge-overflow negative control 2: 3-node cap with 4 Graphics waits on T=1, independent Compute signal of T=1, Copy release (no signal), and matching Graphics acquire must still fault.
        let mut gfx_br = QfotTracker::with_limits(3, 8);
        let gb_sink = TestSink::new();
        for i in 1u64..=4 {
            gfx_br.record_submission(
                QfotSubmission {
                    id: submit_id(GFX_FAM, 0, i),
                    waits: vec![tl(0xBA, 1, ALL_CMDS)],
                    signals: vec![],
                    barriers: vec![],
                },
                &gb_sink,
            );
        }
        gfx_br.record_submission(
            QfotSubmission {
                id: submit_id(COMPUTE_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl(0xBA, 1, ALL_CMDS)],
                barriers: vec![],
            },
            &gb_sink,
        );
        gfx_br.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res_r3, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &gb_sink,
        );
        gfx_br.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 5),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res_r3, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &gb_sink,
        );
        gfx_br.finalize(&gb_sink);
        assert_eq!(
            gb_sink.fault_count(Validator::War),
            1,
            "coalesced Graphics waits on an independent Compute timeline must not hide an unsynchronized Copy -> Graphics transfer"
        );

        // F132 distinct-wait negative control: 3-node cap with 1 evicted Graphics submit carrying 4 distinct waits counts as 1 bridge submission (no overflow), so later Compute signals + unsynchronized Copy -> Graphics acquire must still fault.
        let mut multi_wait_br = QfotTracker::with_limits(3, 8);
        let mwb_sink = TestSink::new();
        multi_wait_br.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![
                    tl(0xD1, 1, ALL_CMDS),
                    tl(0xD2, 1, ALL_CMDS),
                    tl(0xD3, 1, ALL_CMDS),
                    tl(0xD4, 1, ALL_CMDS),
                ],
                signals: vec![],
                barriers: vec![],
            },
            &mwb_sink,
        );
        multi_wait_br.record_submission(
            QfotSubmission {
                id: submit_id(COMPUTE_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl(0xD5, 1, ALL_CMDS)],
                barriers: vec![],
            },
            &mwb_sink,
        );
        multi_wait_br.record_submission(
            QfotSubmission {
                id: submit_id(COMPUTE_FAM, 0, 2),
                waits: vec![],
                signals: vec![tl(0xD6, 1, ALL_CMDS)],
                barriers: vec![],
            },
            &mwb_sink,
        );
        multi_wait_br.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res_r3, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &mwb_sink,
        );
        assert_eq!(multi_wait_br.evicted_bridge_count, 1);
        assert!(!multi_wait_br.evicted_bridge_overflow_by_queue.contains_key(&(GFX_FAM, 0)));
        multi_wait_br.record_submission(
            QfotSubmission {
                id: submit_id(COMPUTE_FAM, 0, 3),
                waits: vec![],
                signals: vec![
                    tl(0xD1, 1, ALL_CMDS),
                    tl(0xD2, 1, ALL_CMDS),
                    tl(0xD3, 1, ALL_CMDS),
                    tl(0xD4, 1, ALL_CMDS),
                ],
                barriers: vec![],
            },
            &mwb_sink,
        );
        multi_wait_br.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 2),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res_r3, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &mwb_sink,
        );
        multi_wait_br.finalize(&mwb_sink);
        assert_eq!(
            mwb_sink.fault_count(Validator::War),
            1,
            "single evicted Graphics submit with 4 distinct waits must fit in 1 bridge slot and still fault unsynchronized Copy -> Graphics transfer"
        );

        // F132 repeated multi-wait negative control: 3-node cap with 7 Graphics submits repeating the same pair of waits must deduplicate into 1 bridge slot (no overflow) and still fault unsynchronized Copy -> Graphics transfer.
        let mut pair_br = QfotTracker::with_limits(3, 8);
        let pb_sink = TestSink::new();
        for i in 1u64..=7 {
            pair_br.record_submission(
                QfotSubmission {
                    id: submit_id(GFX_FAM, 0, i),
                    waits: vec![tl(0xE1, 1, ALL_CMDS), tl(0xE2, 1, ALL_CMDS)],
                    signals: vec![],
                    barriers: vec![],
                },
                &pb_sink,
            );
        }
        assert_eq!(pair_br.evicted_bridge_count, 1);
        assert!(!pair_br.evicted_bridge_overflow_by_queue.contains_key(&(GFX_FAM, 0)));
        pair_br.record_submission(
            QfotSubmission {
                id: submit_id(COMPUTE_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl(0xE1, 1, ALL_CMDS), tl(0xE2, 1, ALL_CMDS)],
                barriers: vec![],
            },
            &pb_sink,
        );
        pair_br.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res_r3, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &pb_sink,
        );
        pair_br.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 8),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res_r3, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &pb_sink,
        );
        pair_br.finalize(&pb_sink);
        assert_eq!(
            pb_sink.fault_count(Validator::War),
            1,
            "repeated multi-wait Graphics submits satisfied by independent Compute signals must not hide an unsynchronized Copy -> Graphics transfer"
        );

        // F132 dead-end pruning positive control: 3-node cap where 3 separate evicted Compute bridge submits fill bridge storage, then Graphics wait on T=1 evicts while its live Copy signal T=1 has an exact evicted Copy release behind it; must report HistoryEvicted with zero faults.
        let mut dead_end_pos = QfotTracker::with_limits(3, 8);
        let dep_sink = TestSink::new();
        dead_end_pos.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res_r3, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &dep_sink,
        );
        for i in 1u64..=3 {
            dead_end_pos.record_submission(
                QfotSubmission {
                    id: submit_id(COMPUTE_FAM, 0, i),
                    waits: vec![tl(0xC0 + i, 1, ALL_CMDS)],
                    signals: vec![],
                    barriers: vec![],
                },
                &dep_sink,
            );
        }
        dead_end_pos.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl(0xC4, 1, ALL_CMDS)],
                signals: vec![],
                barriers: vec![],
            },
            &dep_sink,
        );
        dead_end_pos.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 2),
                waits: vec![],
                signals: vec![tl(0xC4, 1, ALL_CMDS)],
                barriers: vec![],
            },
            &dep_sink,
        );
        dead_end_pos.record_submission(
            QfotSubmission {
                id: submit_id(COMPUTE_FAM, 0, 4),
                waits: vec![],
                signals: vec![tl(0xC5, 1, ALL_CMDS)],
                barriers: vec![],
            },
            &dep_sink,
        );
        assert_eq!(dead_end_pos.evicted_bridge_count, 3);
        dead_end_pos.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 2),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res_r3, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &dep_sink,
        );
        dead_end_pos.finalize(&dep_sink);
        assert_acquire_history_evicted(
            &dep_sink,
            res_r3,
            submit_id(GFX_FAM, 0, 2),
            "dead_end_pos: evicted Graphics bridge whose live Copy signal has an exact evicted Copy release behind it must not be pruned as a dead end",
        );

        // F135 interleaving & eviction-pruning regressions: pre-submit wait capture preserves both initial-value evidence and evicted-signal history across concurrent fence destruction before post-submit recording.
        let mut retire_tracker = QfotTracker::with_limits(2, 8);
        let retire_sink = TestSink::new();
        retire_tracker.note_semaphore_initial(0x90, 1, 5);
        retire_tracker.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl(0x90, 6, ALL_CMDS)],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &retire_sink,
        );
        let mut pre_captured_waits = vec![tl(0x90, 3, ALL_CMDS)];
        let mut pre_pins = Vec::new();
        retire_tracker.begin_wait_capture(&mut pre_captured_waits, &mut pre_pins);
        assert_eq!(pre_captured_waits[0].initial_satisfied, Some(true));
        retire_tracker.on_fence_destroyed(0x90, 1);
        assert!(!retire_tracker.initial_values.contains_key(&(0x90, 1)));
        retire_tracker.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: pre_captured_waits,
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &retire_sink,
        );
        retire_tracker.release_wait_pins(&pre_pins);
        retire_tracker.finalize(&retire_sink);
        assert_eq!(
            retire_sink.fault_count(Validator::War),
            1,
            "wait already satisfied by initial value before fence retirement must not falsely match a later signal"
        );

        let mut evict_race = QfotTracker::with_limits(1, 8);
        let er_sink = TestSink::new();
        evict_race.note_semaphore_initial(0x91, 1, 0);
        evict_race.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl(0x91, 2, ALL_CMDS)],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &er_sink,
        );
        evict_race.record_submission(
            QfotSubmission {
                id: submit_id(COMPUTE_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl(0x92, 1, ALL_CMDS)],
                barriers: vec![],
            },
            &er_sink,
        );
        let mut er_waits = vec![tl(0x91, 1, ALL_CMDS)];
        let mut er_pins = Vec::new();
        evict_race.begin_wait_capture(&mut er_waits, &mut er_pins);
        evict_race.on_fence_destroyed(0x91, 1);
        assert!(
            evict_race.max_evicted_signal_by_sem.contains_key(&(0x91, 1)),
            "pinned in-flight wait must preserve evicted signal history across concurrent fence destruction"
        );
        evict_race.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: er_waits,
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &er_sink,
        );
        evict_race.release_wait_pins(&er_pins);
        evict_race.finalize(&er_sink);
        assert_acquire_history_evicted(
            &er_sink,
            res,
            submit_id(GFX_FAM, 0, 1),
            "evict_race",
        );

        let mut prune_tracker = QfotTracker::with_limits(2, 8);
        let prune_sink = TestSink::new();
        for i in 1u64..=5 {
            prune_tracker.note_semaphore_initial(0xA0 + i, 1, 0);
            prune_tracker.record_submission(
                QfotSubmission {
                    id: submit_id(COPY_FAM, 0, i),
                    waits: vec![],
                    signals: vec![tl(0xA0 + i, 1, ALL_CMDS)],
                    barriers: vec![],
                },
                &prune_sink,
            );
            prune_tracker.on_fence_destroyed(0xA0 + i, 1);
        }
        assert!(
            prune_tracker.max_evicted_signal_by_sem.len() <= 2,
            "destroyed unreferenced fences must be pruned from eviction map (got {})",
            prune_tracker.max_evicted_signal_by_sem.len()
        );

        // Nested graphics init submit must inherit parent's admission even when lease admission closes between parent admission and init submit.
        let gate = std::sync::Arc::new(vesuvite_gpu_abi::parity::LeaseTracker::new());
        let parent_lease = gate.try_acquire().expect("parent submit acquires lease");
        let gate_drain = std::sync::Arc::clone(&gate);
        let drain_thread = std::thread::spawn(move || {
            gate_drain.begin_drain();
        });
        while !gate.is_draining() {
            std::thread::yield_now();
        }
        let (_, _, auto_active) = resolve_qfot_submit_mode(QfotSubmitMode::Auto, || gate.try_acquire());
        assert!(!auto_active, "Auto mode would drop nested init once admission closes");
        let mut off_probe_called = false;
        let (_, _, off_active) = resolve_qfot_submit_mode(qfot_mode_for_nested_init(false), || {
            off_probe_called = true;
            gate.try_acquire()
        });
        assert!(!off_active);
        assert!(!off_probe_called, "Disabled nested init must not probe lease gate");
        let mut admitted_probe_called = false;
        let (_, _, nested_active) = resolve_qfot_submit_mode(qfot_mode_for_nested_init(true), || {
            admitted_probe_called = true;
            gate.try_acquire()
        });
        assert!(nested_active, "Admitted nested init must remain active under parent lease");
        assert!(!admitted_probe_called, "Admitted nested init must not re-acquire lease");
        let mut nested_tracker = QfotTracker::new();
        let nested_sink = TestSink::new();
        if nested_active {
            nested_tracker.record_submission(
                QfotSubmission {
                    id: submit_id(GFX_FAM, 0, 1),
                    waits: vec![],
                    signals: vec![tl(0x77, 1, ALL_CMDS)],
                    barriers: vec![barrier(res, range, 1, 2, GFX_FAM, COMPUTE_FAM, GFX_FAM)],
                },
                &nested_sink,
            );
        }
        nested_tracker.record_submission(
            QfotSubmission {
                id: submit_id(COMPUTE_FAM, 0, 1),
                waits: vec![tl(0x77, 1, ALL_CMDS)],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, GFX_FAM, COMPUTE_FAM, COMPUTE_FAM)],
            },
            &nested_sink,
        );
        drop(parent_lease);
        drain_thread.join().unwrap();
        nested_tracker.finalize(&nested_sink);
        assert_eq!(nested_sink.witness(Validator::War), 1);
        assert_eq!(nested_sink.fault_count(Validator::War), 0);

        let mut tiny = QfotTracker::with_limits(2, 8);
        let evict_sink = TestSink::new();
        tiny.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl(0x71, 1, ALL_CMDS)],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &evict_sink,
        );
        tiny.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 2),
                waits: vec![],
                signals: vec![tl(0x71, 2, ALL_CMDS)],
                barriers: vec![],
            },
            &evict_sink,
        );
        tiny.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 3),
                waits: vec![],
                signals: vec![tl(0x71, 3, ALL_CMDS)],
                barriers: vec![],
            },
            &evict_sink,
        );
        let acquire_sink = TestSink::new();
        tiny.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl(0x71, 1, ALL_CMDS)],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &acquire_sink,
        );
        tiny.finalize(&acquire_sink);
        assert_acquire_history_evicted(
            &acquire_sink,
            res,
            submit_id(GFX_FAM, 0, 1),
            "tiny",
        );
    }

    #[test]
    fn parity_qfot_diagnose_prefers_reachable_live_node_evicted_release() {
        let res = img_res(0x5100, 1);
        let range = img_range(0, 1);

        let mut tracker = QfotTracker::with_limits(4, 1);
        let sink = TestSink::new();
        tracker.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![tl(0xF1, 1, ALL_CMDS)],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &sink,
        );
        tracker.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 2),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 4, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &sink,
        );
        assert_eq!(tracker.pending_release_count(), 1);
        assert!(
            tracker
                .nodes
                .values()
                .any(|n| n.evicted_releases.iter().any(|k| k.old_layout == 1 && k.new_layout == 2)),
            "earlier reachable release (1->2) must reside on a live node after pending eviction"
        );
        tracker.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl(0xF1, 1, ALL_CMDS)],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 3, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &sink,
        );
        tracker.finalize(&sink);
        let faults = sink.faults(Validator::War);
        assert_eq!(faults.len(), 1, "{faults:?}");
        assert_eq!(faults[0].0, "qfot_unresolved_acquire");
        assert!(
            faults[0].1.contains("layout mismatch")
                && faults[0].1.contains("release (1->2) vs acquire (1->3)"),
            "expected diagnosis against reachable live-node release (1->2), got {:?}",
            faults[0].1
        );
        assert!(
            !faults[0].1.contains("1->4") && !faults[0].1.contains("without matching release"),
            "must not diagnose unreachable pending release (1->4) or missing release: {:?}",
            faults[0].1
        );

        let mut det = QfotTracker::with_limits(4, 1);
        let det_sink = TestSink::new();
        det.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 1),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &det_sink,
        );
        det.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 5),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 6, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &det_sink,
        );
        det.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 6),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(img_res(0x5199, 1), range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &det_sink,
        );
        det.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 3, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &det_sink,
        );
        det.finalize(&det_sink);
        let det_faults = det_sink.faults(Validator::War);
        assert_eq!(det_faults.len(), 1, "{det_faults:?}");
        assert_eq!(det_faults[0].0, "qfot_unresolved_acquire");
        assert!(
            det_faults[0].1.contains("layout mismatch")
                && det_faults[0].1.contains("release (1->6) vs acquire (1->3)"),
            "unreachable fallback must deterministically pick latest ordinal live-node release (1->6), got {:?}",
            det_faults[0].1
        );
    }

    #[test]
    fn parity_qfot_reachable_layout_mismatch_outranks_unreachable_exact_release() {
        let mut tracker = QfotTracker::with_limits(8, 1);
        let sink = TestSink::new();
        let res = img_res(0x6100, 1);
        let range = img_range(0, 1);

        tracker.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 1, 1),
                waits: vec![],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 3, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &sink,
        );
        tracker.record_submission(
            QfotSubmission {
                id: submit_id(COPY_FAM, 0, 2),
                waits: vec![],
                signals: vec![tl(0x9610, 1, ALL_CMDS)],
                barriers: vec![barrier(res, range, 1, 2, COPY_FAM, GFX_FAM, COPY_FAM)],
            },
            &sink,
        );
        assert!(
            tracker
                .nodes
                .values()
                .any(|n| n.evicted_releases.iter().any(|k| k.old_layout == 1 && k.new_layout == 3)),
            "unreachable exact release (1->3) must reside on a live node after pending eviction"
        );
        tracker.record_submission(
            QfotSubmission {
                id: submit_id(GFX_FAM, 0, 1),
                waits: vec![tl(0x9610, 1, ALL_CMDS)],
                signals: vec![],
                barriers: vec![barrier(res, range, 1, 3, COPY_FAM, GFX_FAM, GFX_FAM)],
            },
            &sink,
        );
        tracker.finalize(&sink);

        let faults = sink.faults(Validator::War);
        assert_eq!(faults.len(), 1, "{faults:?}");
        assert_eq!(faults[0].0, "qfot_unresolved_acquire");
        assert!(
            faults[0].1.contains("layout mismatch")
                && faults[0].1.contains("release (1->2) vs acquire (1->3)"),
            "reachable layout mismatch (1->2) must outrank unreachable exact release (1->3), got {:?}",
            faults[0].1
        );
    }
}

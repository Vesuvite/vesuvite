//! The resource inits a submit puts ahead of its lists.

use super::*;

pub(super) struct InitBatchGuard<'a> {
    pub(super) resources: &'a ResourceStore,
    pub(super) token: Option<u64>,
}

impl<'a> InitBatchGuard<'a> {
    fn new(resources: &'a ResourceStore, token: u64) -> Self {
        Self {
            resources,
            token: Some(token),
        }
    }

    fn mark_submitted(&mut self, fence: FenceHandle, seq: u64) {
        if let Some(token) = self.token.take() {
            self.resources.mark_init_batch_submitted(token, fence, seq);
        }
    }
}

impl Drop for InitBatchGuard<'_> {
    fn drop(&mut self) {
        if let Some(token) = self.token.take() {
            self.resources.cancel_init_batch(token);
        }
    }
}

/// Resource inits drained under the graphics `VkQueue` turn, holding the init timeline's next value.
pub(super) struct TakenInit<'a> {
    pub(super) guard: InitBatchGuard<'a>,
    pub(super) fence: FenceHandle,
    pub(super) seq: u64,
    pub(super) images: Vec<VkImageEntry>,
    pub(super) buffers: Vec<crate::resource::VkBufferEntry>,
    pub(super) recycled: Option<(vk::CommandPool, vk::CommandBuffer)>,
}

/// A recorded init batch, settled while its graphics `VkQueue` turn is still held.
pub(super) struct InitBatch<'a> {
    pub(super) guard: InitBatchGuard<'a>,
    pub(super) fence: FenceHandle,
    pub(super) seq: u64,
    pub(super) pool: vk::CommandPool,
    pub(super) buf: vk::CommandBuffer,
}

/// An init batch has taken a seq but not yet settled it; only a holder of the graphics turn can be in that window.
pub(super) fn init_in_flight(state: &InitCmdState) -> bool {
    state.next_seq != state.last_init_seq + 1
}

impl CmdManager {
    /// Puts pending resource inits on the graphics queue ahead of a submit on another `VkQueue`; one another submitter has in flight is waited out on the graphics turn.
    pub(super) fn submit_init_on_gfx(&self, parity_admitted: bool) -> BackendResult<()> {
        {
            let state = self.init_state.lock().unwrap_or_else(|e| e.into_inner());
            if !self.resources.has_pending_inits() && !init_in_flight(&state) {
                return Ok(());
            }
        }
        let turn = self.device.queue_turn(QueueKind::Graphics);
        let mut retired = Vec::new();
        let taken = {
            let mut state = self.init_state.lock().unwrap_or_else(|e| e.into_inner());
            self.take_init(&mut state, &mut retired)
        };
        let Some(taken) = taken else {
            drop(turn);
            self.destroy_init_pools(retired);
            return Ok(());
        };
        let init = match self.ready_init(taken) {
            Ok(init) => init,
            Err(e) => {
                drop(turn);
                self.destroy_init_pools(retired);
                return Err(e);
            }
        };
        let signal = (init.fence, init.seq);
        let init_buf = init.buf;
        let batch = Submit2 {
            cmd_bufs: std::slice::from_ref(&init_buf),
            signals: std::slice::from_ref(&signal),
            ..Submit2::default()
        };
        let mut post_turn = SubmitSettlement::new(move |_accepted| {
            self.destroy_init_pools(retired);
        });
        let ticket = SubmitTicket::Local(self.device.reserve_batch(QueueKind::Graphics));
        let res = {
            let mut turn = turn;
            let mut in_turn = SubmitSettlement::new(move |accepted| {
                let mut state = self.init_state.lock().unwrap_or_else(|e| e.into_inner());
                self.settle_init(&mut state, init, accepted, queue_index(QueueKind::Graphics));
            });
            let qfot_mode = crate::device::qfot_mode_for_nested_init(parity_admitted);
            let res = turn.submit2_ticket_with_qfot_accept(ticket, &batch, Some(signal), qfot_mode, |_| {
                in_turn.mark_accepted();
                post_turn.mark_accepted();
            });
            in_turn.finish();
            drop(turn);
            res
        };
        post_turn.finish();
        res
    }

    /// Drains pending inits and takes the init timeline's next value for them; the caller holds the graphics turn, which orders those values.
    pub(super) fn take_init(
        &self,
        state: &mut InitCmdState,
        retired: &mut Vec<vk::CommandPool>,
    ) -> Option<TakenInit<'_>> {
        let drained = self.resources.drain_pending_inits()?;
        let guard = InitBatchGuard::new(&self.resources, drained.token);
        let completed = self.device.fence_completed_value(state.fence);
        while let Some(&(seq, pool, buf)) = state.in_flight.front()
            && seq <= completed
        {
            state.in_flight.pop_front();
            if state.free.len() < MAX_RECYCLED_INIT_POOLS {
                state.free.push((pool, buf));
            } else {
                retired.push(pool);
            }
        }
        let seq = state.next_seq;
        state.next_seq += 1;
        Some(TakenInit {
            guard,
            fence: state.fence,
            seq,
            images: drained.images,
            buffers: drained.buffers,
            recycled: state.free.pop(),
        })
    }

    pub(super) fn destroy_init_pools(&self, pools: Vec<vk::CommandPool>) {
        for pool in pools {
            unsafe { self.device.raw.destroy_command_pool(pool, None) };
            crate::prof::note_pool_destroyed(crate::prof::PoolKind::Init);
        }
    }

    /// Records `taken`'s command buffer outside the init lock; on failure the batch is given back.
    pub(super) fn ready_init<'a>(&'a self, taken: TakenInit<'a>) -> BackendResult<InitBatch<'a>> {
        let TakenInit { guard, fence, seq, images, buffers, recycled } = taken;
        let (pool, buf) = match self.init_pool(recycled) {
            Ok(pool_buf) => pool_buf,
            Err(e) => {
                let mut state = self.init_state.lock().unwrap_or_else(|e| e.into_inner());
                Self::abandon_init(&mut state, guard, seq, None);
                return Err(e);
            }
        };
        if let Err(e) = self.record_init_cmd_buf(buf, &images, &buffers) {
            let mut state = self.init_state.lock().unwrap_or_else(|e| e.into_inner());
            Self::abandon_init(&mut state, guard, seq, Some((pool, buf)));
            return Err(e);
        }
        Ok(InitBatch { guard, fence, seq, pool, buf })
    }

    pub(super) fn init_pool(
        &self,
        recycled: Option<(vk::CommandPool, vk::CommandBuffer)>,
    ) -> BackendResult<(vk::CommandPool, vk::CommandBuffer)> {
        if let Some((pool, buf)) = recycled {
            let reset = unsafe {
                self.device
                    .raw
                    .reset_command_pool(pool, vk::CommandPoolResetFlags::empty())
            };
            if let Err(e) = reset {
                unsafe { self.device.raw.destroy_command_pool(pool, None) };
                crate::prof::note_pool_destroyed(crate::prof::PoolKind::Init);
                return Err(vk_err("reset_command_pool(init)", e));
            }
            return Ok((pool, buf));
        }
        let family = self.device.queue(QueueKind::Graphics).family;
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { self.device.raw.create_command_pool(&pool_info, None) }
            .map_err(|e| vk_err("create_command_pool(init)", e))?;
        crate::prof::note_pool_created(crate::prof::PoolKind::Init);
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        match unsafe { self.device.raw.allocate_command_buffers(&alloc_info) } {
            Ok(bufs) => Ok((pool, bufs[0])),
            Err(e) => {
                unsafe { self.device.raw.destroy_command_pool(pool, None) };
                crate::prof::note_pool_destroyed(crate::prof::PoolKind::Init);
                Err(vk_err("allocate_command_buffers(init)", e))
            }
        }
    }

    /// Settles an init batch on the graphics turn: a submitted one becomes the init every queue waits for, a refused one is given back.
    pub(super) fn settle_init(&self, state: &mut InitCmdState, init: InitBatch<'_>, ok: bool, q_idx: usize) {
        let InitBatch { mut guard, fence, seq, pool, buf } = init;
        if !ok {
            Self::abandon_init(state, guard, seq, Some((pool, buf)));
            return;
        }
        guard.mark_submitted(fence, seq);
        state.last_init_seq = seq;
        state.queue_synced[queue_index(QueueKind::Graphics)] = seq;
        state.queue_synced[q_idx] = seq;
        state.in_flight.push_back((seq, pool, buf));
    }

    /// Re-queues the batch's inits before giving its seq back, so no submitter sees the inits neither pending nor in flight.
    pub(super) fn abandon_init(
        state: &mut InitCmdState,
        guard: InitBatchGuard<'_>,
        seq: u64,
        recycle: Option<(vk::CommandPool, vk::CommandBuffer)>,
    ) {
        drop(guard);
        debug_assert_eq!(state.next_seq, seq + 1);
        state.next_seq = seq;
        state.free.extend(recycle);
    }

    pub(super) fn record_init_cmd_buf(
        &self,
        buf: vk::CommandBuffer,
        pending_imgs: &[VkImageEntry],
        pending_bufs: &[crate::resource::VkBufferEntry],
    ) -> BackendResult<()> {
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.device
                .raw
                .begin_command_buffer(buf, &begin)
                .map_err(|e| vk_err("begin_command_buffer(init)", e))?;
        }
        crate::prof::note_cmd_begin();
        if !pending_imgs.is_empty() {
            let img_barriers: Vec<vk::ImageMemoryBarrier2<'_>> = pending_imgs
                .iter()
                .map(|img| {
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                        .src_access_mask(vk::AccessFlags2::NONE)
                        .dst_stage_mask(
                            vk::PipelineStageFlags2::ALL_TRANSFER
                                | vk::PipelineStageFlags2::ALL_COMMANDS,
                        )
                        .dst_access_mask(
                            vk::AccessFlags2::TRANSFER_WRITE
                                | vk::AccessFlags2::MEMORY_READ
                                | vk::AccessFlags2::MEMORY_WRITE,
                        )
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(img.image)
                        .subresource_range(barrier_range(
                            img,
                            vk::ImageSubresourceRange {
                                aspect_mask: img.aspect,
                                base_mip_level: 0,
                                level_count: img.mip_levels,
                                base_array_layer: 0,
                                layer_count: img.array_layers,
                            },
                        ))
                })
                .collect();
            let dep = vk::DependencyInfo::default().image_memory_barriers(&img_barriers);
            crate::prof::note_barrier(crate::prof::BarrierSite::InitImages, buf, &dep);
            unsafe {
                self.device.raw.cmd_pipeline_barrier2(buf, &dep);
            }
            let zero_color = vk::ClearColorValue { uint32: [0; 4] };
            let zero_depth = vk::ClearDepthStencilValue {
                depth: 0.0,
                stencil: 0,
            };
            for img in pending_imgs {
                if !img.can_clear || img.desc.sample_desc.count > 1 {
                    continue;
                }
                let range = vk::ImageSubresourceRange {
                    aspect_mask: img.aspect,
                    base_mip_level: 0,
                    level_count: img.mip_levels,
                    base_array_layer: 0,
                    layer_count: img.array_layers,
                };
                unsafe {
                    if img
                        .aspect
                        .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
                    {
                        self.device.raw.cmd_clear_depth_stencil_image(
                            buf,
                            img.image,
                            vk::ImageLayout::GENERAL,
                            &zero_depth,
                            std::slice::from_ref(&range),
                        );
                    } else {
                        self.device.raw.cmd_clear_color_image(
                            buf,
                            img.image,
                            vk::ImageLayout::GENERAL,
                            &zero_color,
                            std::slice::from_ref(&range),
                        );
                    }
                }
                crate::prof::note_work();
            }
        }
        for b in pending_bufs {
            let fill_size = b.vk_size & !3;
            if fill_size > 0 {
                unsafe {
                    self.device
                        .raw
                        .cmd_fill_buffer(buf, b.buffer, 0, fill_size, 0);
                }
                crate::prof::note_work();
            }
        }
        let post_barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
        let post_dep =
            vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&post_barrier));
        crate::prof::note_barrier(crate::prof::BarrierSite::InitPost, buf, &post_dep);
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(buf, &post_dep);
            self.device
                .raw
                .end_command_buffer(buf)
                .map_err(|e| vk_err("end_command_buffer(init)", e))?;
        }
        Ok(())
    }
}

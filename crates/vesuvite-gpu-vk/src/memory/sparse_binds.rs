use super::*;

impl MemoryManager {
    pub(crate) fn queue_bind_sparse(
        &self,
        queue: QueueKind,
        ops: &[(vk::Buffer, u32, u32, Option<(vk::DeviceMemory, u32)>)],
        wait_fence: Option<(FenceHandle, u64)>,
        signal_fence: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        if ops.is_empty() && wait_fence.is_none() && signal_fence.is_none() {
            return Ok(());
        }
        if !self.device.has_sparse_buffer && !ops.is_empty() {
            return Err(BackendError::Unsupported(
                "sparse buffer residency not supported".into(),
            ));
        }

        let mut grouped: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)> = Vec::new();
        for &(buffer, tile_offset, tile_count, heap_opt) in ops {
            let (memory, memory_offset) = match heap_opt {
                Some((mem, heap_tile)) => (mem, u64::from(heap_tile) * SPARSE_TILE_BYTES),
                None => (vk::DeviceMemory::null(), 0),
            };
            let bind = vk::SparseMemoryBind {
                resource_offset: u64::from(tile_offset) * SPARSE_TILE_BYTES,
                size: u64::from(tile_count) * SPARSE_TILE_BYTES,
                memory,
                memory_offset,
                flags: vk::SparseMemoryBindFlags::empty(),
            };
            if let Some((_, list)) = grouped.iter_mut().find(|(b, _)| *b == buffer) {
                list.push(bind);
            } else {
                grouped.push((buffer, vec![bind]));
            }
        }

        let buffer_binds: Vec<vk::SparseBufferMemoryBindInfo<'_>> = grouped
            .iter()
            .map(|(buffer, binds)| {
                vk::SparseBufferMemoryBindInfo::default()
                    .buffer(*buffer)
                    .binds(binds)
            })
            .collect();

        let mut wait_sems = Vec::with_capacity(1);
        let mut wait_vals = Vec::with_capacity(1);
        if let Some((fence, val)) = wait_fence {
            let sem = self
                .device
                .fence_semaphore(fence)
                .ok_or(BackendError::InvalidHandle("fence"))?;
            wait_sems.push(sem);
            wait_vals.push(val);
        }

        if let Some((fence, _)) = signal_fence {
            self.device
                .fence_semaphore(fence)
                .ok_or(BackendError::InvalidHandle("fence"))?;
        }
        let bridge_sem = signal_fence
            .map(|_| self.acquire_bridge_sem())
            .transpose()?;
        let signal_sems: Vec<vk::Semaphore> = bridge_sem.into_iter().collect();
        let signal_vals = vec![0u64; signal_sems.len()];

        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_vals)
            .signal_semaphore_values(&signal_vals);
        let mut bind_info = vk::BindSparseInfo::default()
            .wait_semaphores(&wait_sems)
            .signal_semaphores(&signal_sems)
            .buffer_binds(&buffer_binds);
        if !wait_vals.is_empty() {
            bind_info = bind_info.push_next(&mut timeline_info);
        }

        let bind_queue = if queue == QueueKind::Copy && !self.device.copy_queue_supports_sparse {
            QueueKind::Graphics
        } else {
            queue
        };
        let ticket = self.device.reserve_batch(bind_queue);
        let mut turn = self.device.queue_turn(bind_queue);
        if let Err(e) = turn.bind_sparse(&bind_info, wait_fence.as_slice()) {
            if let Some(sem) = bridge_sem {
                self.park_bridge_sem(sem);
            }
            return Err(e);
        }
        let (Some(sem), Some(signal)) = (bridge_sem, signal_fence) else {
            return ticket.submit_with(None, || Ok(()));
        };
        let bridge = Submit2 {
            signals: &[signal],
            bin_waits: &[(sem, vk::PipelineStageFlags2::ALL_COMMANDS)],
            ..Submit2::default()
        };
        let bridged = turn.submit2(ticket, &bridge, Some(signal));
        match bridged {
            Ok(()) => self.release_bridge_sem(sem, signal),
            Err(_) => self.park_bridge_sem(sem),
        }
        bridged
    }

    fn acquire_bridge_sem(&self) -> BackendResult<vk::Semaphore> {
        let mut pool = self.bridge_sems.lock().unwrap_or_else(|e| e.into_inner());
        let reusable = pool.free.iter().position(|&(_, free_after)| {
            free_after
                .is_none_or(|(f, v)| self.device.fence_value_raw(f).is_some_and(|now| now >= v))
        });
        if let Some(i) = reusable {
            pool.reused += 1;
            return Ok(pool.free.swap_remove(i).0);
        }
        let sem = unsafe {
            self.device
                .raw
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
        }
        .map_err(|e| vk_err(e, "vkCreateSemaphore"))?;
        pool.created += 1;
        Ok(sem)
    }

    fn release_bridge_sem(&self, sem: vk::Semaphore, free_after: (FenceHandle, u64)) {
        let mut pool = self.bridge_sems.lock().unwrap_or_else(|e| e.into_inner());
        pool.free.push((sem, Some(free_after)));
    }

    fn park_bridge_sem(&self, sem: vk::Semaphore) {
        let mut pool = self.bridge_sems.lock().unwrap_or_else(|e| e.into_inner());
        pool.parked.push(sem);
    }

    pub fn sparse_bridge_sem_stats(&self) -> (u64, u64) {
        let pool = self.bridge_sems.lock().unwrap_or_else(|e| e.into_inner());
        (pool.created, pool.reused)
    }
}

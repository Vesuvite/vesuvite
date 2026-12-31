use super::*;
use ash::vk::Handle as _;

const STREAMED_OCCUPANCY_LOG_FRAMES: u64 = 600;

impl VulkanBackend {
    pub(super) fn format_supports_rt_uav_impl(&self, format: DxgiFormat) -> bool {
        let vk_fmt = dxgi_to_vk_format(format, is_depth_dxgi(format));
        self.device.format_supports_rt_uav(vk_fmt)
    }

    pub(super) fn format_supports_typed_uav_load_impl(&self, format: DxgiFormat) -> bool {
        let vk_fmt = dxgi_to_vk_format(format, is_depth_dxgi(format));
        self.device.format_supports_typed_uav_load(vk_fmt)
    }

    pub(super) fn set_buffer_debug_name_impl(&self, buffer: BufferId, name: &str) {
        if let Some(entry) = self.resources.get_buffer(buffer) {
            self.device
                .set_debug_name(ash::vk::ObjectType::BUFFER, entry.buffer.as_raw(), name);
        }
    }

    pub(super) fn set_image_debug_name_impl(&self, image: ImageId, name: &str) {
        if let Some(entry) = self.resources.get_image(image) {
            self.device
                .set_debug_name(ash::vk::ObjectType::IMAGE, entry.image.as_raw(), name);
        }
    }

    pub(super) fn create_buffer_impl(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        uav: bool,
        accel_struct: bool,
    ) -> BackendResult<BufferId> {
        self.resources
            .create_buffer(kind, pool, size, uav, accel_struct)
    }

    pub(super) fn alias_requirements_impl(
        &self,
        desc: &ResourceDesc,
        castable_formats: &[DxgiFormat],
    ) -> Option<(u64, u64, u32)> {
        let req = self.resources.alias_requirements(desc, castable_formats)?;
        Some((req.size, req.alignment, req.memory_type_bits))
    }

    pub(super) fn queue_bind_sparse_impl(
        &self,
        queue: QueueKind,
        ops: &[SparseBindOp],
        wait_fence: Option<(FenceHandle, u64)>,
        signal_fence: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        self.resources
            .bind_sparse(queue, ops, wait_fence, signal_fence)
    }

    pub(super) fn create_image_impl(
        &self,
        pool: MemoryPool,
        desc: &ResourceDesc,
        initial_layout: u32,
        castable_formats: &[DxgiFormat],
        clear_value: Option<ClearValue>,
    ) -> BackendResult<ImageId> {
        self.resources
            .create_image(pool, desc, initial_layout, castable_formats, clear_value)
    }

    pub(super) fn create_placed_image_impl(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &ResourceDesc,
        initial_layout: u32,
        castable_formats: &[DxgiFormat],
        clear_value: Option<ClearValue>,
    ) -> BackendResult<ImageId> {
        self.resources.create_placed_image(
            heap,
            offset,
            desc,
            initial_layout,
            castable_formats,
            clear_value,
        )
    }

    pub(super) fn alloc_streamed_image_impl(
        &self,
        desc: &ResourceDesc,
        initial_state: u32,
        may_grow: bool,
    ) -> BackendResult<(ImageId, StreamedAllocInfo)> {
        self.resources
            .alloc_streamed_image(desc, initial_state, may_grow)
    }

    pub(super) fn copyable_footprints_impl(
        &self,
        desc: &ResourceDesc,
        first_sub: u32,
        num_subs: u32,
        base_offset: u64,
        out: &mut [PlacedSubresourceFootprint],
    ) -> u64 {
        self.resources
            .copyable_footprints(desc, first_sub, num_subs, base_offset, out)
    }

    pub(super) fn write_srv_accel_struct_impl(&self, heap: DescHeapHandle, slot: u32, tlas_gpu_va: u64) -> bool {
        self.descriptors
            .write_srv_accel_struct(heap, slot, tlas_gpu_va)
    }

    pub(super) fn write_null_srv_impl(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat) {
        self.descriptors
            .write_null_srv(heap, slot, dimension, format);
    }

    pub(super) fn write_null_uav_impl(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat) {
        self.descriptors
            .write_null_uav(heap, slot, dimension, format);
    }

    pub(super) fn advance_descriptor_frame_impl(&self) {
        crate::device::submit_clock::log_summary();
        self.prof.on_frame_presented(&self.device, &self.pipelines);
        static FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if FRAMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % STREAMED_OCCUPANCY_LOG_FRAMES == 0 {
            self.log_streamed_occupancy();
        }
    }

    fn log_streamed_occupancy(&self) {
        let occ = self.memory.streamed_occupancy();
        let [general, streamed] = crate::memory::blocks_made_and_given_back();
        if occ.small.block_count == 0 && occ.large.block_count == 0 {
            return;
        }
        tracing::info!(
            target: "vesuvite_gpu_vk::memory",
            small_blocks = occ.small.block_count,
            small_used_quintiles = ?occ.small.used_quintiles,
            small_free_mib = occ.small.free_bytes >> 20,
            large_blocks = occ.large.block_count,
            large_used_quintiles = ?occ.large.used_quintiles,
            large_free_mib = occ.large.free_bytes >> 20,
            align_overflow_to_large = occ.align_overflow_to_large,
            streamed_made_and_given_back = ?streamed,
            others_made_and_given_back = ?general,
            "streamed block occupancy"
        );
    }

    pub(super) fn queue_submit_impl(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
    ) -> BackendResult<()> {
        if !lists.is_empty()
            && let Some(sync) = self.swapchain.take_writer_sync(lists)
        {
            let mut all_signals = Vec::with_capacity(signals.len() + sync.signals.len());
            // The caller's signals stay last: the list's completion is tracked on `signals.last()`.
            all_signals.extend_from_slice(&sync.signals);
            all_signals.extend_from_slice(signals);
            let res = self
                .cmd
                .queue_submit_synced(queue, lists, waits, &all_signals, &sync.bin_waits, None);
            if res.is_err() {
                self.swapchain.restore_writer_sync(sync);
            }
            return res;
        }
        self.cmd.queue_submit(queue, lists, waits, signals)
    }

    pub(super) fn reserve_submit_impl(&self, queue: QueueKind) -> BackendResult<SubmitReservation> {
        self.device.reserve_submit(queue)
    }

    pub(super) fn queue_submit_reserved_impl(
        &self,
        reserved: Vec<SubmitReservation>,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
    ) -> BackendResult<()> {
        self.queue_submit_reserved_with_accept_impl(reserved, lists, waits, signals, &mut || {})
    }

    pub(super) fn queue_submit_reserved_with_accept_impl(
        &self,
        reserved: Vec<SubmitReservation>,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
        on_accepted: &mut dyn FnMut(),
    ) -> BackendResult<()> {
        let Some(ticket) = self.device.validate_reserved_batch(reserved)? else {
            if lists.is_empty() && waits.is_empty() && signals.is_empty() {
                on_accepted();
                return Ok(());
            }
            return Err(vesuvite_gpu_abi::BackendError::InvalidArgument(
                "queue_submit_reserved requires at least one reservation".into(),
            ));
        };
        if !lists.is_empty()
            && let Some(sync) = self.swapchain.take_writer_sync(lists)
        {
            let mut all_signals = Vec::with_capacity(signals.len() + sync.signals.len());
            // The caller's signals stay last: the list's completion is tracked on `signals.last()`.
            all_signals.extend_from_slice(&sync.signals);
            all_signals.extend_from_slice(signals);
            let res = self.cmd.queue_submit_ticket_synced_with_accept(
                ticket,
                lists,
                waits,
                &all_signals,
                &sync.bin_waits,
                None,
                on_accepted,
            );
            if res.is_err() {
                self.swapchain.restore_writer_sync(sync);
            }
            return res;
        }
        self.cmd
            .queue_submit_ticket_synced_with_accept(ticket, lists, waits, signals, &[], None, on_accepted)
    }

    pub(super) fn create_swapchain_impl(
        &self,
        width: u32,
        height: u32,
        format: DxgiFormat,
        hdr10: bool,
    ) -> BackendResult<SwapchainHandle> {
        self.swapchain
            .create_swapchain(width, height, format, hdr10)
    }

    pub(super) fn resize_swapchain_impl(
        &self,
        swapchain: SwapchainHandle,
        width: u32,
        height: u32,
        format: DxgiFormat,
        hdr10: bool,
    ) -> BackendResult<()> {
        self.swapchain
            .resize_swapchain(swapchain, width, height, format, hdr10)
    }

    pub(super) fn swapchain_present_impl(
        &self,
        swapchain: SwapchainHandle,
        image_index: u32,
        tearing: bool,
        frame_id: u64,
    ) -> BackendResult<PresentStatus> {
        self.swapchain
            .present(swapchain, image_index, tearing, frame_id)
    }

    pub(super) fn reflex_set_sleep_mode_impl(
        &self,
        swapchain: Option<SwapchainHandle>,
        low_latency: bool,
        boost: bool,
        min_interval_us: u32,
    ) -> bool {
        self.upscale
            .reflex_set_sleep_mode(swapchain, low_latency, boost, min_interval_us)
    }
}

use crate::desc::{IndexBufferView, VertexBufferView};

/// Terminal draw or dispatch operation executed after input binding in a [`DrawRecord`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum DrawCall {
    #[default]
    None,
    Draw {
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchMesh {
        x: u32,
        y: u32,
        z: u32,
    },
}

/// Batched draw or dispatch transaction recorded under a single backend command-list lock.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct DrawRecord<'a> {
    pub vertex_buffers: Option<(u32, &'a [VertexBufferView])>,
    pub index_buffer: Option<Option<IndexBufferView>>,
    pub call: DrawCall,
}

impl DrawRecord<'_> {
    pub const fn is_empty(&self) -> bool {
        self.vertex_buffers.is_none()
            && self.index_buffer.is_none()
            && matches!(self.call, DrawCall::None)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::{DrawCall, DrawRecord};
    use crate::backend::{
        BackendError, BackendResult, CountPiece, CountSum, FrameGenCaps, FrameGenCreateDesc,
        FrameGenEvalDesc, HostBackend, LatencyMarkerKind, PresentStatus, QueryRefusals,
        UpscalerCaps, UpscalerCreateDesc, UpscalerEvalDesc, ViewWrite,
    };
    use crate::barrier::{
        BufferBarrier, GlobalBarrier, LegacyBarrier, SparseBindOp, TextureBarrier,
    };
    use crate::desc::{
        Box3d, ClearValue, DescHeapInfo, DescHeapKind, DeviceCapabilities, IndexBufferView,
        MemoryKind, MemoryPool, PlacedSubresourceFootprint, QueryKind, QueueKind, Rect,
        ResourceDesc, StreamedAllocInfo, StreamedStats, TextureCopyLocation, VertexBufferView,
        VideoMemoryInfo, Viewport,
    };
    use crate::format::DxgiFormat;
    use crate::handles::{
        AccelStructHandle, BufferId, CmdListHandle, CmdSigHandle, DescHeapHandle, FenceHandle,
        FrameGenHandle, HeapId, ImageId, PipelineId, QueryPoolHandle, SwapchainHandle,
        UpscalerHandle,
    };
    use crate::pipeline::{
        CardComparePassDesc, CardFetchPassDesc, ComputePipelineDesc, GraphicsPipelineDesc,
        IndirectClampParams, IndirectKind,
    };
    use crate::rt::{
        AccelStructCopyMode, AccelStructInputs, AccelStructLevel, AccelStructPrebuildInfo,
        RtInstancesPassDesc, RtPostbuildInfoKind, RtTrianglesPassDesc,
    };
    use crate::view::{CbvDesc, DsvDesc, RtvDesc, SamplerDesc};

    #[derive(Clone, PartialEq, Eq, Debug)]
    enum Call {
        SetVertexBuffers(CmdListHandle, u32, Vec<VertexBufferView>),
        SetIndexBuffer(CmdListHandle, Option<IndexBufferView>),
        DrawInstanced(CmdListHandle, u32, u32, u32, u32),
        DrawIndexedInstanced(CmdListHandle, u32, u32, u32, i32, u32),
        Dispatch(CmdListHandle, u32, u32, u32),
        DispatchMesh(CmdListHandle, u32, u32, u32),
        ExecuteIndirect(CmdListHandle, u32),
        WriteCbv(DescHeapHandle, u32, CbvDesc),
        WriteNullSrv(DescHeapHandle, u32, u32, DxgiFormat),
        WriteNullUav(DescHeapHandle, u32, u32, DxgiFormat),
        WriteSampler(DescHeapHandle, u32),
    }

    struct RecordingMock {
        calls: Mutex<Vec<Call>>,
        draw_result: AtomicBool,
    }

    impl RecordingMock {
        fn new(draw_result: bool) -> Self {
            Self {
                calls: Mutex::new(Vec::new()),
                draw_result: AtomicBool::new(draw_result),
            }
        }

        fn push(&self, call: Call) {
            self.calls.lock().unwrap().push(call);
        }

        fn take_calls(&self) -> Vec<Call> {
            std::mem::take(&mut *self.calls.lock().unwrap())
        }
    }

    macro_rules! stub_host_backend_common {
        () => {
        fn capabilities(&self) -> DeviceCapabilities {
            DeviceCapabilities::default()
        }
        fn format_supports_rt_uav(&self, _format: DxgiFormat) -> bool {
            false
        }
        fn format_supports_typed_uav_load(&self, _format: DxgiFormat) -> bool {
            false
        }
        fn video_memory_info(&self) -> Option<VideoMemoryInfo> {
            None
        }
        fn device_removed_reason(&self) -> Option<String> {
            None
        }
        fn set_buffer_debug_name(&self, _buffer: BufferId, _name: &str) {}
        fn set_image_debug_name(&self, _image: ImageId, _name: &str) {}
        fn set_pipeline_debug_name(&self, _pipeline: PipelineId, _name: &str) {}
        fn flush_debug_messages(&self) {}
        fn wait_idle(&self) {}

        fn create_heap(
            &self,
            _kind: MemoryKind,
            _pool: MemoryPool,
            _size: u64,
            _allow_textures: bool,
        ) -> BackendResult<HeapId> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_heap(&self, _heap: HeapId) {}
        fn create_buffer(
            &self,
            _kind: MemoryKind,
            _pool: MemoryPool,
            _size: u64,
            _uav: bool,
            _accel_struct: bool,
        ) -> BackendResult<BufferId> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn create_placed_buffer(
            &self,
            _heap: HeapId,
            _offset: u64,
            _size: u64,
            _uav: bool,
        ) -> BackendResult<BufferId> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn create_reserved_buffer(
            &self,
            _size: u64,
            _initial_state: u32,
        ) -> BackendResult<BufferId> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_buffer(&self, _buffer: BufferId) {}
        fn buffer_gpu_address(&self, _buffer: BufferId) -> u64 {
            0
        }
        fn buffer_mapped_ptr(&self, _buffer: BufferId) -> Option<*mut u8> {
            None
        }
        fn buffer_desc(&self, _buffer: BufferId) -> ResourceDesc {
            ResourceDesc::default()
        }
        fn queue_bind_sparse(
            &self,
            _queue: QueueKind,
            _ops: &[SparseBindOp],
            _wait_fence: Option<(FenceHandle, u64)>,
            _signal_fence: Option<(FenceHandle, u64)>,
        ) -> BackendResult<()> {
            Err(BackendError::Unsupported("mock".into()))
        }

        fn create_image(
            &self,
            _pool: MemoryPool,
            _desc: &ResourceDesc,
            _initial_layout: u32,
            _castable_formats: &[DxgiFormat],
            _clear_value: Option<ClearValue>,
        ) -> BackendResult<ImageId> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn create_placed_image(
            &self,
            _heap: HeapId,
            _offset: u64,
            _desc: &ResourceDesc,
            _initial_layout: u32,
            _castable_formats: &[DxgiFormat],
            _clear_value: Option<ClearValue>,
        ) -> BackendResult<ImageId> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn alloc_streamed_image(
            &self,
            _desc: &ResourceDesc,
            _initial_state: u32,
            _may_grow: bool,
        ) -> BackendResult<(ImageId, StreamedAllocInfo)> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn streamed_allocator_stats(&self) -> Option<StreamedStats> {
            None
        }
        fn destroy_image(&self, _image: ImageId) {}
        fn image_desc(&self, _image: ImageId) -> ResourceDesc {
            ResourceDesc::default()
        }
        fn resource_allocation_info(&self, _desc: &ResourceDesc) -> (u64, u64) {
            (0, 0)
        }
        fn alias_requirements(
            &self,
            _desc: &ResourceDesc,
            _castable_formats: &[DxgiFormat],
        ) -> Option<(u64, u64, u32)> {
            None
        }
        fn copyable_footprints(
            &self,
            _desc: &ResourceDesc,
            _first_sub: u32,
            _num_subs: u32,
            _base_offset: u64,
            _out: &mut [PlacedSubresourceFootprint],
        ) -> u64 {
            0
        }

        fn create_descriptor_heap(
            &self,
            _kind: DescHeapKind,
            _count: u32,
        ) -> BackendResult<(DescHeapHandle, DescHeapInfo)> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_descriptor_heap(&self, _heap: DescHeapHandle) {}
        fn clear_final_slots(&self, _slots: &[u32]) {}
        fn write_srv_accel_struct(
            &self,
            _heap: DescHeapHandle,
            _slot: u32,
            _tlas_gpu_va: u64,
        ) -> bool {
            false
        }

        fn create_graphics_pipeline(
            &self,
            _desc: &GraphicsPipelineDesc,
        ) -> BackendResult<PipelineId> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn create_compute_pipeline(
            &self,
            _desc: &ComputePipelineDesc,
        ) -> BackendResult<PipelineId> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_pipeline(&self, _pipeline: PipelineId) {}
        fn pipeline_cache_set_dir(&self, _dir: &std::path::Path) {}
        fn pipeline_cache_flush(&self) {}
        fn create_command_signature(
            &self,
            _kind: IndirectKind,
            _byte_stride: u32,
        ) -> BackendResult<CmdSigHandle> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_command_signature(&self, _sig: CmdSigHandle) {}

        fn create_cmd_list(
            &self,
            _queue: QueueKind,
            _initially_open: bool,
        ) -> BackendResult<CmdListHandle> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn open_cmd_list(&self, _cmd: CmdListHandle) -> BackendResult<()> {
            Ok(())
        }
        fn close_cmd_list(&self, _cmd: CmdListHandle) -> BackendResult<()> {
            Ok(())
        }
        fn destroy_cmd_list(&self, _cmd: CmdListHandle) {}
        fn create_helper_cmd_list(&self, _queue: QueueKind) -> BackendResult<CmdListHandle> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn open_helper_cmd_list(&self, _cmd: CmdListHandle) -> BackendResult<()> {
            Ok(())
        }
        fn create_fence(&self, _initial_value: u64) -> BackendResult<FenceHandle> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_fence(&self, _fence: FenceHandle) {}
        fn fence_completed_value(&self, _fence: FenceHandle) -> u64 {
            0
        }
        fn fence_wait_cpu(
            &self,
            _fence: FenceHandle,
            _value: u64,
            _timeout_ns: u64,
        ) -> BackendResult<bool> {
            Ok(true)
        }
        fn queue_submit(
            &self,
            _queue: QueueKind,
            _lists: &[CmdListHandle],
            _waits: &[(FenceHandle, u64)],
            _signals: &[(FenceHandle, u64)],
        ) -> BackendResult<()> {
            Ok(())
        }
        fn queue_signal(
            &self,
            _queue: QueueKind,
            _fence: FenceHandle,
            _value: u64,
        ) -> BackendResult<()> {
            Ok(())
        }
        fn queue_wait(
            &self,
            _queue: QueueKind,
            _fence: FenceHandle,
            _value: u64,
        ) -> BackendResult<()> {
            Ok(())
        }
        fn queue_clock(&self, _queue: QueueKind) -> Option<(u64, u64)> {
            None
        }
        fn submitted_values(&self) -> [u64; 3] {
            [0; 3]
        }
        fn completed_values(&self) -> [u64; 3] {
            [0; 3]
        }

        fn cmd_barrier(
            &self,
            _cmd: CmdListHandle,
            _globals: &[GlobalBarrier],
            _textures: &[TextureBarrier],
            _buffers: &[BufferBarrier],
        ) {
        }
        fn cmd_legacy_barriers(&self, _cmd: CmdListHandle, _barriers: &[LegacyBarrier]) {}
        fn cmd_set_render_targets(
            &self,
            _cmd: CmdListHandle,
            _color: &[(ImageId, RtvDesc)],
            _depth: Option<(ImageId, DsvDesc)>,
        ) {
        }
        fn cmd_clear_rtv(
            &self,
            _cmd: CmdListHandle,
            _image: ImageId,
            _desc: &RtvDesc,
            _rgba: [f32; 4],
            _rects: &[Rect],
        ) {
        }
        fn cmd_clear_dsv(
            &self,
            _cmd: CmdListHandle,
            _image: ImageId,
            _desc: &DsvDesc,
            _flags: u32,
            _depth: f32,
            _stencil: u8,
            _rects: &[Rect],
        ) {
        }
        fn cmd_set_viewports(&self, _cmd: CmdListHandle, _viewports: &[Viewport]) {}
        fn cmd_set_scissors(&self, _cmd: CmdListHandle, _rects: &[Rect]) {}
        fn cmd_set_blend_factor(&self, _cmd: CmdListHandle, _factor: [f32; 4]) {}
        fn cmd_set_stencil_ref(&self, _cmd: CmdListHandle, _reference: u32) {}
        fn cmd_set_depth_bounds(&self, _cmd: CmdListHandle, _min: f32, _max: f32) {}
        fn cmd_set_primitive_topology(&self, _cmd: CmdListHandle, _topology: u32) {}

        fn cmd_set_pipeline(&self, _cmd: CmdListHandle, _pipeline: PipelineId) {}
        fn cmd_set_root_constants(&self, _cmd: CmdListHandle, _compute: bool, _param_idx: u32, _values: &[u32], _dest_offset: u32) {}
        fn cmd_set_descriptor_heaps(
            &self,
            _cmd: CmdListHandle,
            _view_heap: Option<DescHeapHandle>,
            _sampler_heap: Option<DescHeapHandle>,
        ) {
        }

        fn cmd_copy_buffer_region(
            &self,
            _cmd: CmdListHandle,
            _dst: BufferId,
            _dst_offset: u64,
            _src: BufferId,
            _src_offset: u64,
            _bytes: u64,
        ) {
        }
        fn cmd_copy_image_whole(&self, _cmd: CmdListHandle, _dst: ImageId, _src: ImageId) {}
        fn cmd_copy_buffer_whole(&self, _cmd: CmdListHandle, _dst: BufferId, _src: BufferId) {}
        fn cmd_copy_texture_region(
            &self,
            _cmd: CmdListHandle,
            _dst: &TextureCopyLocation,
            _dst_xyz: [u32; 3],
            _src: &TextureCopyLocation,
            _src_box: Option<Box3d>,
        ) {
        }
        fn cmd_resolve_subresource(
            &self,
            _cmd: CmdListHandle,
            _dst: ImageId,
            _dst_sub: u32,
            _src: ImageId,
            _src_sub: u32,
            _format: DxgiFormat,
        ) {
        }
        fn cmd_write_buffer_immediate(
            &self,
            _cmd: CmdListHandle,
            _buffer: BufferId,
            _offset: u64,
            _value: u32,
            _bottom_of_pipe: bool,
        ) {
        }
        fn create_query_pool(
            &self,
            _kind: QueryKind,
            _count: u32,
        ) -> BackendResult<QueryPoolHandle> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_query_pool(&self, _pool: QueryPoolHandle) {}
        fn cmd_begin_query(
            &self,
            _cmd: CmdListHandle,
            _pool: QueryPoolHandle,
            _kind: QueryKind,
            _index: u32,
        ) {
        }
        fn cmd_end_query(
            &self,
            _cmd: CmdListHandle,
            _pool: QueryPoolHandle,
            _kind: QueryKind,
            _index: u32,
        ) {
        }
        fn cmd_write_timestamp(&self, _cmd: CmdListHandle, _pool: QueryPoolHandle, _index: u32) {}
        fn cmd_resolve_query_data(
            &self,
            _cmd: CmdListHandle,
            _pool: QueryPoolHandle,
            _kind: QueryKind,
            _start: u32,
            _count: u32,
            _dst: BufferId,
            _dst_offset: u64,
        ) {
        }
        fn cmd_sum_counts(
            &self,
            _cmd: CmdListHandle,
            _dst: BufferId,
            _sums: &[CountSum],
            _pieces: &[CountPiece],
        ) -> bool {
            false
        }
        fn query_refusals(&self) -> QueryRefusals {
            QueryRefusals::default()
        }
        fn cmd_begin_event(&self, _cmd: CmdListHandle, _name: &str) {}
        fn cmd_end_event(&self, _cmd: CmdListHandle) {}
        fn cmd_set_marker(&self, _cmd: CmdListHandle, _name: &str) {}

        fn cmd_clamp_indirect(
            &self,
            _cmd: CmdListHandle,
            _params: &IndirectClampParams,
            _src_args_va: u64,
            _count_va: u64,
            _dst_args_va: u64,
            _budget_va: u64,
        ) {
        }
        fn cmd_card_compare(&self, _cmd: CmdListHandle, _desc: &CardComparePassDesc) {}
        fn cmd_card_fetch(&self, _cmd: CmdListHandle, _desc: &CardFetchPassDesc) {}
        fn cmd_draw_depth_plane(
            &self,
            _cmd: CmdListHandle,
            _twin: ImageId,
            _depth: ImageId,
            _depth_format: DxgiFormat,
            _sixteen_bit_steps: bool,
        ) {
        }
        fn cmd_present_plane(
            &self,
            _cmd: CmdListHandle,
            _back: ImageId,
            _back_size: [u32; 2],
            _back_format: DxgiFormat,
            _src: ImageId,
            _src_format: DxgiFormat,
            _blend: bool,
            _exposure_mul: f32,
            _paper_white_nits: f32,
            _flags: u32,
        ) {
        }
        fn cmd_nis_sharpen(
            &self,
            _cmd: CmdListHandle,
            _src: ImageId,
            _dst: ImageId,
            _format: DxgiFormat,
            _config_words: &[u32; 28],
            _width: u32,
            _height: u32,
            _hdr: bool,
        ) -> BackendResult<()> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn cmd_rt_decode_indices(
            &self,
            _cmd: CmdListHandle,
            _triangles: u32,
            _swap: bool,
            _bias: u32,
            _src_va: u64,
            _dst_va: u64,
        ) {
        }
        fn cmd_rt_decode_positions(
            &self,
            _cmd: CmdListHandle,
            _vertices: u32,
            _stride: u32,
            _header_va: u64,
            _src_va: u64,
            _dst_va: u64,
        ) {
        }
        fn cmd_rt_build_instances(&self, _cmd: CmdListHandle, _params: &RtInstancesPassDesc) {}
        fn cmd_rt_copy_triangles(&self, _cmd: CmdListHandle, _params: &RtTrianglesPassDesc) {}
        fn cmd_rt_copy_pool(
            &self,
            _cmd: CmdListHandle,
            _dst_offset: u32,
            _src_offset: u32,
            _dwords: u32,
            _pool_va: u64,
        ) {
        }

        fn rt_prebuild_info(
            &self,
            _inputs: &AccelStructInputs,
            _flags: u32,
        ) -> BackendResult<AccelStructPrebuildInfo> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn create_accel_struct(
            &self,
            _level: AccelStructLevel,
            _buffer: BufferId,
            _offset: u64,
            _size: u64,
        ) -> BackendResult<AccelStructHandle> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_accel_struct(&self, _accel: AccelStructHandle) {}
        fn accel_struct_gpu_address(&self, _accel: AccelStructHandle) -> u64 {
            0
        }
        fn cmd_build_accel_struct(
            &self,
            _cmd: CmdListHandle,
            _dst: AccelStructHandle,
            _src: Option<AccelStructHandle>,
            _inputs: &AccelStructInputs,
            _flags: u32,
            _scratch_va: u64,
            _postbuild: Option<(BufferId, u64)>,
        ) {
        }
        fn cmd_copy_accel_struct(
            &self,
            _cmd: CmdListHandle,
            _dst: AccelStructHandle,
            _src: AccelStructHandle,
            _mode: AccelStructCopyMode,
        ) {
        }
        fn cmd_emit_accel_struct_postbuild_info(
            &self,
            _cmd: CmdListHandle,
            _accel: AccelStructHandle,
            _kind: RtPostbuildInfoKind,
            _dst: BufferId,
            _dst_offset: u64,
        ) {
        }
        fn cmd_write_accel_struct_compacted_sizes(
            &self,
            _cmd: CmdListHandle,
            _accels: &[AccelStructHandle],
            _dst: BufferId,
            _dst_offset: u64,
        ) {
        }

        fn hdr_display_info(&self) -> Option<[f32; 3]> {
            None
        }
        fn create_swapchain(
            &self,
            _width: u32,
            _height: u32,
            _format: DxgiFormat,
            _hdr10: bool,
        ) -> BackendResult<SwapchainHandle> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn resize_swapchain(
            &self,
            _swapchain: SwapchainHandle,
            _width: u32,
            _height: u32,
            _format: DxgiFormat,
            _hdr10: bool,
        ) -> BackendResult<()> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn destroy_swapchain(&self, _swapchain: SwapchainHandle) {}
        fn swapchain_acquire_next(
            &self,
            _swapchain: SwapchainHandle,
        ) -> BackendResult<(u32, ImageId)> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn swapchain_bind_writer(
            &self,
            _swapchain: SwapchainHandle,
            _image_index: u32,
            _cmd: CmdListHandle,
        ) -> BackendResult<()> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn swapchain_present(
            &self,
            _swapchain: SwapchainHandle,
            _image_index: u32,
            _tearing: bool,
            _frame_id: u64,
        ) -> BackendResult<PresentStatus> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn swapchain_client_size(&self, _swapchain: SwapchainHandle) -> Option<[u32; 2]> {
            None
        }
        fn swapchain_dpi(&self, _swapchain: SwapchainHandle) -> Option<(u32, u32)> {
            None
        }
        fn swapchain_toggle_fullscreen(&self, _swapchain: SwapchainHandle) {}

        fn upscaler_prepare(&self) -> UpscalerCaps {
            UpscalerCaps::default()
        }
        fn upscaler_create(
            &self,
            _cmd: CmdListHandle,
            _desc: &UpscalerCreateDesc,
        ) -> BackendResult<UpscalerHandle> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn upscaler_evaluate(
            &self,
            _cmd: CmdListHandle,
            _handle: UpscalerHandle,
            _eval: &UpscalerEvalDesc,
        ) -> BackendResult<()> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn upscaler_destroy(&self, _handle: UpscalerHandle) {}
        fn framegen_caps(&self) -> FrameGenCaps {
            FrameGenCaps::default()
        }
        fn framegen_create(
            &self,
            _cmd: CmdListHandle,
            _desc: &FrameGenCreateDesc,
        ) -> BackendResult<FrameGenHandle> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn framegen_evaluate(
            &self,
            _cmd: CmdListHandle,
            _handle: FrameGenHandle,
            _eval: &FrameGenEvalDesc,
        ) -> BackendResult<()> {
            Err(BackendError::Unsupported("mock".into()))
        }
        fn framegen_destroy(&self, _handle: FrameGenHandle) {}
        fn reflex_set_sleep_mode(
            &self,
            _swapchain: Option<SwapchainHandle>,
            _low_latency: bool,
            _boost: bool,
            _min_interval_us: u32,
        ) -> bool {
            false
        }
        fn reflex_sleep(&self, _swapchain: Option<SwapchainHandle>, _frame_id: u64) -> bool {
            false
        }
        fn reflex_set_marker(
            &self,
            _swapchain: Option<SwapchainHandle>,
            _frame_id: u64,
            _kind: LatencyMarkerKind,
        ) -> bool {
            false
        }
        };
    }

    impl HostBackend for RecordingMock {
        stub_host_backend_common!();

        fn write_cbv(&self, heap: DescHeapHandle, slot: u32, desc: &CbvDesc) {
            self.push(Call::WriteCbv(heap, slot, *desc));
        }
        fn write_null_srv(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat) {
            self.push(Call::WriteNullSrv(heap, slot, dimension, format));
        }
        fn write_null_uav(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat) {
            self.push(Call::WriteNullUav(heap, slot, dimension, format));
        }
        fn write_sampler(&self, heap: DescHeapHandle, slot: u32, _desc: &SamplerDesc) {
            self.push(Call::WriteSampler(heap, slot));
        }
        fn cmd_set_vertex_buffers(
            &self,
            cmd: CmdListHandle,
            start_slot: u32,
            views: &[VertexBufferView],
        ) {
            self.push(Call::SetVertexBuffers(cmd, start_slot, views.to_vec()));
        }
        fn cmd_set_index_buffer(&self, cmd: CmdListHandle, view: Option<IndexBufferView>) {
            self.push(Call::SetIndexBuffer(cmd, view));
        }
        fn cmd_draw_instanced(
            &self,
            cmd: CmdListHandle,
            vertex_count: u32,
            instance_count: u32,
            start_vertex: u32,
            start_instance: u32,
        ) -> bool {
            self.push(Call::DrawInstanced(
                cmd,
                vertex_count,
                instance_count,
                start_vertex,
                start_instance,
            ));
            self.draw_result.load(Ordering::Relaxed)
        }
        fn cmd_draw_indexed_instanced(
            &self,
            cmd: CmdListHandle,
            index_count: u32,
            instance_count: u32,
            start_index: u32,
            base_vertex: i32,
            start_instance: u32,
        ) -> bool {
            self.push(Call::DrawIndexedInstanced(
                cmd,
                index_count,
                instance_count,
                start_index,
                base_vertex,
                start_instance,
            ));
            self.draw_result.load(Ordering::Relaxed)
        }
        fn cmd_dispatch(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) {
            self.push(Call::Dispatch(cmd, x, y, z));
        }
        fn cmd_dispatch_mesh(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) -> bool {
            self.push(Call::DispatchMesh(cmd, x, y, z));
            self.draw_result.load(Ordering::Relaxed)
        }
        fn cmd_execute_indirect(
            &self,
            cmd: CmdListHandle,
            _sig: CmdSigHandle,
            max_count: u32,
            _arg_buf: BufferId,
            _arg_offset: u64,
            _count_buf: Option<(BufferId, u64)>,
        ) {
            self.push(Call::ExecuteIndirect(cmd, max_count));
        }
    }

    struct CheckedIndirectMock {
        calls: Mutex<Vec<(CmdListHandle, u32)>>,
        result: AtomicBool,
    }

    impl CheckedIndirectMock {
        fn new(result: bool) -> Self {
            Self {
                calls: Mutex::new(Vec::new()),
                result: AtomicBool::new(result),
            }
        }

        fn take_calls(&self) -> Vec<(CmdListHandle, u32)> {
            std::mem::take(&mut *self.calls.lock().unwrap())
        }
    }

    impl HostBackend for CheckedIndirectMock {
        stub_host_backend_common!();

        fn write_cbv(&self, _heap: DescHeapHandle, _slot: u32, _desc: &CbvDesc) {}
        fn write_null_srv(&self, _heap: DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {}
        fn write_null_uav(&self, _heap: DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {}
        fn write_sampler(&self, _heap: DescHeapHandle, _slot: u32, _desc: &SamplerDesc) {}
        fn cmd_set_vertex_buffers(&self, _cmd: CmdListHandle, _start_slot: u32, _views: &[VertexBufferView]) {}
        fn cmd_set_index_buffer(&self, _cmd: CmdListHandle, _view: Option<IndexBufferView>) {}
        fn cmd_draw_instanced(&self, _cmd: CmdListHandle, _vertex_count: u32, _instance_count: u32, _start_vertex: u32, _start_instance: u32) -> bool {
            false
        }
        fn cmd_draw_indexed_instanced(&self, _cmd: CmdListHandle, _index_count: u32, _instance_count: u32, _start_index: u32, _base_vertex: i32, _start_instance: u32) -> bool {
            false
        }
        fn cmd_dispatch(&self, _cmd: CmdListHandle, _x: u32, _y: u32, _z: u32) {}
        fn cmd_dispatch_mesh(&self, _cmd: CmdListHandle, _x: u32, _y: u32, _z: u32) -> bool {
            false
        }
        fn cmd_execute_indirect_checked(
            &self,
            cmd: CmdListHandle,
            _sig: CmdSigHandle,
            max_count: u32,
            _arg_buf: BufferId,
            _arg_offset: u64,
            _count_buf: Option<(BufferId, u64)>,
        ) -> bool {
            self.calls.lock().unwrap().push((cmd, max_count));
            max_count > 0 && self.result.load(Ordering::Relaxed)
        }
    }

    #[test]
    fn provided_cmd_record_draw_calls_in_order() {
        let cmd = CmdListHandle::from_parts(3, 1);
        let vbs = [
            VertexBufferView {
                buffer_location: 0x1000,
                size_in_bytes: 256,
                stride_in_bytes: 16,
            },
            VertexBufferView {
                buffer_location: 0x2000,
                size_in_bytes: 128,
                stride_in_bytes: 8,
            },
        ];
        let ib = IndexBufferView {
            buffer_location: 0x3000,
            size_in_bytes: 64,
            format: DxgiFormat(42),
        };

        let mock = RecordingMock::new(true);

        let empty = DrawRecord::default();
        assert!(empty.is_empty());
        assert!(mock.cmd_record_draw(cmd, &empty));
        assert!(mock.take_calls().is_empty());

        let inputs_only = DrawRecord {
            vertex_buffers: Some((1, &vbs)),
            index_buffer: Some(None),
            call: DrawCall::None,
        };
        assert!(!inputs_only.is_empty());
        assert!(mock.cmd_record_draw(cmd, &inputs_only));
        assert_eq!(
            mock.take_calls(),
            vec![
                Call::SetVertexBuffers(cmd, 1, vbs.to_vec()),
                Call::SetIndexBuffer(cmd, None),
            ]
        );

        let draw = DrawRecord {
            vertex_buffers: Some((0, &vbs)),
            index_buffer: None,
            call: DrawCall::Draw {
                vertex_count: 36,
                instance_count: 2,
                start_vertex: 4,
                start_instance: 1,
            },
        };
        assert!(mock.cmd_record_draw(cmd, &draw));
        assert_eq!(
            mock.take_calls(),
            vec![
                Call::SetVertexBuffers(cmd, 0, vbs.to_vec()),
                Call::DrawInstanced(cmd, 36, 2, 4, 1),
            ]
        );

        let draw_indexed = DrawRecord {
            vertex_buffers: Some((0, &vbs)),
            index_buffer: Some(Some(ib)),
            call: DrawCall::DrawIndexed {
                index_count: 60,
                instance_count: 3,
                start_index: 6,
                base_vertex: -2,
                start_instance: 5,
            },
        };
        assert!(mock.cmd_record_draw(cmd, &draw_indexed));
        assert_eq!(
            mock.take_calls(),
            vec![
                Call::SetVertexBuffers(cmd, 0, vbs.to_vec()),
                Call::SetIndexBuffer(cmd, Some(ib)),
                Call::DrawIndexedInstanced(cmd, 60, 3, 6, -2, 5),
            ]
        );

        let dispatch = DrawRecord {
            vertex_buffers: None,
            index_buffer: None,
            call: DrawCall::Dispatch { x: 8, y: 4, z: 2 },
        };
        assert!(mock.cmd_record_draw(cmd, &dispatch));
        assert_eq!(
            mock.take_calls(),
            vec![
                Call::Dispatch(cmd, 8, 4, 2),
            ]
        );

        let mesh = DrawRecord {
            vertex_buffers: None,
            index_buffer: None,
            call: DrawCall::DispatchMesh { x: 16, y: 1, z: 1 },
        };
        assert!(mock.cmd_record_draw(cmd, &mesh));
        assert_eq!(
            mock.take_calls(),
            vec![
                Call::DispatchMesh(cmd, 16, 1, 1),
            ]
        );

        let refusing = RecordingMock::new(false);
        assert!(!refusing.cmd_record_draw(cmd, &draw));
        assert!(!refusing.cmd_record_draw(cmd, &draw_indexed));
        assert!(refusing.cmd_record_draw(cmd, &dispatch));
        assert!(!refusing.cmd_record_draw(cmd, &mesh));
        assert!(refusing.cmd_record_draw(cmd, &inputs_only));
    }

    #[test]
    fn default_checked_writes_return_unchecked() {
        let mock = RecordingMock::new(true);
        let heap = DescHeapHandle::from_parts(4, 1);
        let cbv = CbvDesc {
            buffer_location: 0x4000,
            size_in_bytes: 256,
        };
        let sampler = SamplerDesc {
            filter: 0,
            address_u: 1,
            address_v: 1,
            address_w: 1,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 0,
            border_color: [0.0; 4],
            min_lod: 0.0,
            max_lod: f32::MAX,
        };
        assert_eq!(mock.write_cbv_checked(heap, 1, &cbv), ViewWrite::Unchecked);
        assert_eq!(mock.write_null_srv_checked(heap, 2, 4, DxgiFormat(28)), ViewWrite::Unchecked);
        assert_eq!(mock.write_null_uav_checked(heap, 3, 1, DxgiFormat(41)), ViewWrite::Unchecked);
        assert_eq!(mock.write_sampler_checked(heap, 5, &sampler), ViewWrite::Unchecked);
        assert_eq!(
            mock.take_calls(),
            [
                Call::WriteCbv(heap, 1, cbv),
                Call::WriteNullSrv(heap, 2, 4, DxgiFormat(28)),
                Call::WriteNullUav(heap, 3, 1, DxgiFormat(41)),
                Call::WriteSampler(heap, 5),
            ]
        );
        assert_eq!(mock.cmd_fault(CmdListHandle::from_parts(3, 1)), None);
    }

    #[test]
    fn default_checked_indirect_fails_closed_without_invoking_void_override() {
        let mock = RecordingMock::new(true);
        let cmd = CmdListHandle::from_parts(7, 1);
        let sig = CmdSigHandle(std::num::NonZeroU64::new(1).unwrap());
        let arg_buf = BufferId::from_parts(2, 1);

        assert!(!mock.cmd_execute_indirect_checked(cmd, sig, 1, arg_buf, 0, None));
        assert!(!mock.cmd_execute_indirect_direct_checked(cmd, sig, 1, arg_buf, 0, None));
        assert!(mock.take_calls().is_empty());

        mock.cmd_execute_indirect(cmd, sig, 1, arg_buf, 0, None);
        assert_eq!(mock.take_calls(), [Call::ExecuteIndirect(cmd, 1)]);
    }

    #[test]
    fn checked_indirect_mock_forwards_truthfully_and_routes_void_wrappers() {
        let cmd = CmdListHandle::from_parts(8, 1);
        let sig = CmdSigHandle(std::num::NonZeroU64::new(2).unwrap());
        let arg_buf = BufferId::from_parts(3, 1);

        let accepting = CheckedIndirectMock::new(true);
        assert!(accepting.cmd_execute_indirect_direct_checked(cmd, sig, 4, arg_buf, 0, None));
        assert!(!accepting.cmd_execute_indirect_direct_checked(cmd, sig, 0, arg_buf, 0, None));
        accepting.cmd_execute_indirect(cmd, sig, 2, arg_buf, 0, None);
        accepting.cmd_execute_indirect_direct(cmd, sig, 3, arg_buf, 0, None);
        assert_eq!(
            accepting.take_calls(),
            [(cmd, 4), (cmd, 0), (cmd, 2), (cmd, 3)]
        );

        let refusing = CheckedIndirectMock::new(false);
        assert!(!refusing.cmd_execute_indirect_direct_checked(cmd, sig, 4, arg_buf, 0, None));
        assert!(!refusing.cmd_execute_indirect_checked(cmd, sig, 4, arg_buf, 0, None));
        assert_eq!(refusing.take_calls(), [(cmd, 4), (cmd, 4)]);
    }
}

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use vesuvite_gpu_abi::{
    AccelStructBuild, AccelStructCopyMode, AccelStructHandle, AccelStructInputs, AccelStructLevel,
    AccelStructPrebuildInfo, BackendError, BackendResult, Box3d, BufferBarrier, BufferId, BufferSrvDesc,
    BufferUavDesc, CardComparePassDesc, CardFetchPassDesc, CbvDesc, ClearValue, CmdListHandle, CmdSigHandle,
    ComputePipelineDesc, CountPiece, CountSum, DescHeapHandle, DescHeapInfo, DescHeapKind, DeviceCapabilities,
    DsvDesc, DxgiFormat, FenceHandle, FrameGenCaps, FrameGenCreateDesc, FrameGenEvalDesc, FrameGenHandle,
    GlobalBarrier, GraphicsPipelineDesc, HeapId, HostBackend, ImageId, ImageSrvDesc, ImageUavDesc,
    IndexBufferView, IndirectClampParams, IndirectKind, LatencyMarkerKind, LegacyBarrier, MemoryKind, MemoryPool,
    PipelineId, PlacedSubresourceFootprint, PresentStatus, QueryKind, QueryPoolHandle, QueryRefusals, QueueKind,
    RecordingRetain, Rect, ReservationBook, ResourceDesc, RtInstancesPassDesc, RtPostbuildInfoKind,
    RtTrianglesPassDesc, RtvDesc, SamplerDesc, SparseBindOp, StreamedAllocInfo, StreamedStats, SubmitReservation,
    SwapchainHandle, TextureBarrier, TextureCopyLocation, UpscalerCaps, UpscalerCreateDesc, UpscalerEvalDesc,
    UpscalerHandle, VertexBufferView, VideoMemoryInfo, Viewport,
};

use super::{Host, InFlightSubmit, SubmitSource};

struct MockReservationBook {
    next_serial: AtomicU64,
    committed: AtomicUsize,
    cancelled: AtomicUsize,
    events: Option<Arc<Mutex<Vec<String>>>>,
}

impl MockReservationBook {
    fn new() -> Self {
        Self {
            next_serial: AtomicU64::new(0),
            committed: AtomicUsize::new(0),
            cancelled: AtomicUsize::new(0),
            events: None,
        }
    }

    fn with_events(events: Arc<Mutex<Vec<String>>>) -> Self {
        Self { events: Some(events), ..Self::new() }
    }
}

impl ReservationBook for MockReservationBook {
    fn book_id(&self) -> u64 {
        1
    }

    fn commit(&self, _line: u8, serials: &[u64], _tracked: Option<(FenceHandle, u64)>) {
        self.committed.fetch_add(serials.len(), Ordering::SeqCst);
    }

    fn cancel(&self, _line: u8, serial: u64) {
        self.cancelled.fetch_add(1, Ordering::SeqCst);
        if let Some(ev) = &self.events {
            ev.lock().unwrap().push(format!("cancel:{serial}"));
        }
    }
}

struct MockShutdownBackend {
    next_fence: AtomicU32,
    shut_down: AtomicBool,
    device_lost: AtomicBool,
    calls_after_shutdown: AtomicUsize,
    submit_calls: AtomicUsize,
    wait_calls: AtomicUsize,
    wait_idle_calls: AtomicUsize,
    submit_delay_ms: AtomicUsize,
    wait_entered: (Mutex<bool>, Condvar),
    submit_gate: (Mutex<bool>, Condvar),
    submit_entered: (Mutex<usize>, Condvar),
    events: Option<Arc<Mutex<Vec<String>>>>,
    book: Option<Arc<MockReservationBook>>,
}

impl MockShutdownBackend {
    fn new() -> Self {
        Self {
            next_fence: AtomicU32::new(1),
            shut_down: AtomicBool::new(false),
            device_lost: AtomicBool::new(false),
            calls_after_shutdown: AtomicUsize::new(0),
            submit_calls: AtomicUsize::new(0),
            wait_calls: AtomicUsize::new(0),
            wait_idle_calls: AtomicUsize::new(0),
            submit_delay_ms: AtomicUsize::new(0),
            wait_entered: (Mutex::new(false), Condvar::new()),
            submit_gate: (Mutex::new(true), Condvar::new()),
            submit_entered: (Mutex::new(0), Condvar::new()),
            events: None,
            book: None,
        }
    }

    fn with_book(book: Arc<MockReservationBook>) -> Self {
        Self { book: Some(book), ..Self::new() }
    }

    fn with_gated_events(book: Arc<MockReservationBook>, events: Arc<Mutex<Vec<String>>>) -> Self {
        Self {
            book: Some(book),
            events: Some(events),
            submit_gate: (Mutex::new(false), Condvar::new()),
            ..Self::new()
        }
    }

    fn open_submit_gate(&self) {
        let (mu, cv) = &self.submit_gate;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }

    fn wait_submit_entered(&self, count: usize) {
        let (mu, cv) = &self.submit_entered;
        let mut seen = mu.lock().unwrap();
        while *seen < count {
            seen = cv.wait(seen).unwrap();
        }
    }

    fn note_call(&self) {
        if self.shut_down.load(Ordering::SeqCst) {
            self.calls_after_shutdown.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn wait_until_reaper_waits(&self) {
        let (mu, cv) = &self.wait_entered;
        let mut entered = mu.lock().unwrap();
        while !*entered {
            entered = cv.wait(entered).unwrap();
        }
    }
}

impl HostBackend for MockShutdownBackend {
    fn capabilities(&self) -> DeviceCapabilities {
        self.note_call();
        DeviceCapabilities::default()
    }
    fn format_supports_rt_uav(&self, _format: DxgiFormat) -> bool {
        self.note_call();
        false
    }
    fn format_supports_typed_uav_load(&self, _format: DxgiFormat) -> bool {
        self.note_call();
        false
    }
    fn video_memory_info(&self) -> Option<VideoMemoryInfo> {
        self.note_call();
        None
    }
    fn device_removed_reason(&self) -> Option<String> {
        self.note_call();
        None
    }
    fn set_buffer_debug_name(&self, _buffer: BufferId, _name: &str) {
        self.note_call();
    }
    fn set_image_debug_name(&self, _image: ImageId, _name: &str) {
        self.note_call();
    }
    fn set_pipeline_debug_name(&self, _pipeline: PipelineId, _name: &str) {
        self.note_call();
    }
    fn flush_debug_messages(&self) {
        self.note_call();
    }
    fn wait_idle(&self) {
        self.note_call();
        self.wait_idle_calls.fetch_add(1, Ordering::SeqCst);
        if let Some(ev) = &self.events {
            ev.lock().unwrap().push("wait_idle".to_owned());
        }
    }
    fn create_heap(&self, _kind: MemoryKind, _pool: MemoryPool, _size: u64, _allow_textures: bool) -> BackendResult<HeapId> {
        self.note_call();
        Err(BackendError::Unsupported("mock".into()))
    }
    fn destroy_heap(&self, _heap: HeapId) {
        self.note_call();
    }
    fn create_buffer(&self, _kind: MemoryKind, _pool: MemoryPool, _size: u64, _uav: bool, _accel_struct: bool) -> BackendResult<BufferId> {
        self.note_call();
        Err(BackendError::Unsupported("mock".into()))
    }
    fn create_placed_buffer(&self, _heap: HeapId, _offset: u64, _size: u64, _uav: bool) -> BackendResult<BufferId> {
        self.note_call();
        Err(BackendError::Unsupported("mock".into()))
    }
    fn create_reserved_buffer(&self, _size: u64, _initial_state: u32) -> BackendResult<BufferId> {
        self.note_call();
        Err(BackendError::Unsupported("mock".into()))
    }
    fn destroy_buffer(&self, _buffer: BufferId) {
        self.note_call();
    }
    fn buffer_gpu_address(&self, _buffer: BufferId) -> u64 {
        self.note_call();
        0
    }
    fn buffer_mapped_ptr(&self, _buffer: BufferId) -> Option<*mut u8> {
        self.note_call();
        None
    }
    fn buffer_desc(&self, _buffer: BufferId) -> ResourceDesc {
        self.note_call();
        ResourceDesc::default()
    }
    fn queue_bind_sparse(&self, _queue: QueueKind, _ops: &[SparseBindOp], _wait_fence: Option<(FenceHandle, u64)>, _signal_fence: Option<(FenceHandle, u64)>) -> BackendResult<()> {
        self.note_call();
        Ok(())
    }
    fn create_image(&self, _pool: MemoryPool, _desc: &ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<ClearValue>) -> BackendResult<ImageId> {
        self.note_call();
        Err(BackendError::Unsupported("mock".into()))
    }
    fn create_placed_image(&self, _heap: HeapId, _offset: u64, _desc: &ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<ClearValue>) -> BackendResult<ImageId> {
        self.note_call();
        Err(BackendError::Unsupported("mock".into()))
    }
    fn alloc_streamed_image(&self, _desc: &ResourceDesc, _initial_state: u32, _may_grow: bool) -> BackendResult<(ImageId, StreamedAllocInfo)> {
        self.note_call();
        Err(BackendError::Unsupported("mock".into()))
    }
    fn streamed_allocator_stats(&self) -> Option<StreamedStats> {
        self.note_call();
        None
    }
    fn destroy_image(&self, _image: ImageId) {
        self.note_call();
    }
    fn image_desc(&self, _image: ImageId) -> ResourceDesc {
        self.note_call();
        ResourceDesc::default()
    }
    fn resource_allocation_info(&self, _desc: &ResourceDesc) -> (u64, u64) {
        self.note_call();
        (0, 0)
    }
    fn alias_requirements(&self, _desc: &ResourceDesc, _castable_formats: &[DxgiFormat]) -> Option<(u64, u64, u32)> {
        self.note_call();
        None
    }
    fn copyable_footprints(&self, _desc: &ResourceDesc, _first_sub: u32, _num_subs: u32, _base_offset: u64, _out: &mut [PlacedSubresourceFootprint]) -> u64 {
        self.note_call();
        0
    }
    fn create_descriptor_heap(&self, _kind: DescHeapKind, _count: u32) -> BackendResult<(DescHeapHandle, DescHeapInfo)> {
        self.note_call();
        Err(BackendError::Unsupported("mock".into()))
    }
    fn clear_final_slots(&self, _slots: &[u32]) {}
    fn destroy_descriptor_heap(&self, _heap: DescHeapHandle) {
        self.note_call();
    }
    fn write_cbv(&self, _heap: DescHeapHandle, _slot: u32, _desc: &CbvDesc) {
        self.note_call();
    }
    fn write_srv_buffer(&self, _heap: DescHeapHandle, _slot: u32, _buffer: BufferId, _desc: &BufferSrvDesc) {
        self.note_call();
    }
    fn write_srv_image(&self, _heap: DescHeapHandle, _slot: u32, _image: ImageId, _desc: &ImageSrvDesc) {
        self.note_call();
    }
    fn write_srv_accel_struct(&self, _heap: DescHeapHandle, _slot: u32, _tlas_gpu_va: u64) -> bool {
        self.note_call();
        false
    }
    fn write_uav_buffer(&self, _heap: DescHeapHandle, _slot: u32, _buffer: BufferId, _desc: &BufferUavDesc) {
        self.note_call();
    }
    fn write_uav_image(&self, _heap: DescHeapHandle, _slot: u32, _image: ImageId, _desc: &ImageUavDesc) {
        self.note_call();
    }
    fn write_null_srv(&self, _heap: DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {
        self.note_call();
    }
    fn write_null_uav(&self, _heap: DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {
        self.note_call();
    }
    fn write_sampler(&self, _heap: DescHeapHandle, _slot: u32, _desc: &SamplerDesc) {
        self.note_call();
    }
    fn create_graphics_pipeline(&self, _desc: &GraphicsPipelineDesc) -> BackendResult<PipelineId> {
        self.note_call();
        Err(BackendError::Unsupported("mock".into()))
    }
    fn create_compute_pipeline(&self, _desc: &ComputePipelineDesc) -> BackendResult<PipelineId> {
        self.note_call();
        Err(BackendError::Unsupported("mock".into()))
    }
    fn destroy_pipeline(&self, _pipeline: PipelineId) {
        self.note_call();
    }
    fn pipeline_cache_set_dir(&self, _dir: &Path) {
        self.note_call();
    }
    fn pipeline_cache_flush(&self) {
        self.note_call();
    }
    fn shutdown(&self) {
        self.shut_down.store(true, Ordering::SeqCst);
    }
    fn create_command_signature(&self, _kind: IndirectKind, _byte_stride: u32) -> BackendResult<CmdSigHandle> {
        self.note_call();
        Err(BackendError::Unsupported("mock".into()))
    }
    fn destroy_command_signature(&self, _sig: CmdSigHandle) {
        self.note_call();
    }
    fn create_cmd_list(&self, _queue: QueueKind, _initially_open: bool) -> BackendResult<CmdListHandle> {
        self.note_call();
        Err(BackendError::Unsupported("mock".into()))
    }
    fn open_cmd_list(&self, _cmd: CmdListHandle) -> BackendResult<()> {
        self.note_call();
        Ok(())
    }
    fn close_cmd_list(&self, _cmd: CmdListHandle) -> BackendResult<()> {
        self.note_call();
        Ok(())
    }
    fn destroy_cmd_list(&self, _cmd: CmdListHandle) {
        self.note_call();
    }
    fn create_helper_cmd_list(&self, _queue: QueueKind) -> BackendResult<CmdListHandle> {
        self.note_call();
        Err(BackendError::Unsupported("mock".into()))
    }
    fn open_helper_cmd_list(&self, _cmd: CmdListHandle) -> BackendResult<()> {
        self.note_call();
        Ok(())
    }
    fn create_fence(&self, _initial_value: u64) -> BackendResult<FenceHandle> {
        self.note_call();
        let idx = self.next_fence.fetch_add(1, Ordering::Relaxed);
        Ok(FenceHandle::from_parts(idx, 1))
    }
    fn destroy_fence(&self, _fence: FenceHandle) {
        self.note_call();
    }
    fn fence_completed_value(&self, _fence: FenceHandle) -> u64 {
        self.note_call();
        0
    }
    fn fence_wait_cpu(&self, _fence: FenceHandle, _value: u64, timeout_ns: u64) -> BackendResult<bool> {
        self.note_call();
        self.wait_calls.fetch_add(1, Ordering::SeqCst);
        {
            let (mu, cv) = &self.wait_entered;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        if self.device_lost.load(Ordering::Acquire) {
            return Err(BackendError::DeviceLost("mock device lost".into()));
        }
        std::thread::sleep(Duration::from_nanos(timeout_ns.min(20_000_000)));
        if self.device_lost.load(Ordering::Acquire) {
            return Err(BackendError::DeviceLost("mock device lost".into()));
        }
        Ok(false)
    }
    fn reserve_submit(&self, queue: QueueKind) -> BackendResult<SubmitReservation> {
        self.note_call();
        let Some(book) = &self.book else {
            return Err(BackendError::Unsupported("mock".into()));
        };
        if self.device_lost.load(Ordering::Acquire) {
            return Err(BackendError::DeviceLost("mock device lost".into()));
        }
        let serial = book.next_serial.fetch_add(1, Ordering::AcqRel) + 1;
        Ok(SubmitReservation::new(Arc::clone(book) as Arc<dyn ReservationBook>, queue, 0, serial))
    }
    fn queue_submit_reserved(
        &self,
        reserved: Vec<SubmitReservation>,
        _lists: &[CmdListHandle],
        _waits: &[(FenceHandle, u64)],
        _signals: &[(FenceHandle, u64)],
    ) -> BackendResult<()> {
        self.note_call();
        {
            let (mu, cv) = &self.submit_entered;
            *mu.lock().unwrap() += 1;
            cv.notify_all();
        }
        {
            let (mu, cv) = &self.submit_gate;
            let mut open = mu.lock().unwrap();
            while !*open {
                open = cv.wait(open).unwrap();
            }
        }
        if self.device_lost.load(Ordering::Acquire) {
            return Err(BackendError::DeviceLost("mock device lost".into()));
        }
        let delay = self.submit_delay_ms.load(Ordering::Acquire);
        if delay > 0 {
            std::thread::sleep(Duration::from_millis(delay as u64));
        }
        if self.device_lost.load(Ordering::Acquire) {
            return Err(BackendError::DeviceLost("mock device lost".into()));
        }
        if let Some(book) = &self.book {
            let mut serials = Vec::with_capacity(reserved.len());
            for tok in reserved {
                let (_, _, s) = tok.into_commit_parts();
                serials.push(s);
            }
            book.commit(0, &serials, None);
        }
        self.submit_calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    fn queue_submit(&self, _queue: QueueKind, _lists: &[CmdListHandle], _waits: &[(FenceHandle, u64)], _signals: &[(FenceHandle, u64)]) -> BackendResult<()> {
        self.note_call();
        if self.device_lost.load(Ordering::Acquire) {
            return Err(BackendError::DeviceLost("mock device lost".into()));
        }
        let delay = self.submit_delay_ms.load(Ordering::Acquire);
        if delay > 0 {
            std::thread::sleep(Duration::from_millis(delay as u64));
        }
        self.submit_calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    fn queue_signal(&self, _queue: QueueKind, _fence: FenceHandle, _value: u64) -> BackendResult<()> {
        self.note_call();
        Ok(())
    }
    fn queue_wait(&self, _queue: QueueKind, _fence: FenceHandle, _value: u64) -> BackendResult<()> {
        self.note_call();
        Ok(())
    }
    fn queue_clock(&self, _queue: QueueKind) -> Option<(u64, u64)> {
        self.note_call();
        None
    }
    fn submitted_values(&self) -> [u64; 3] {
        self.note_call();
        [0; 3]
    }
    fn completed_values(&self) -> [u64; 3] {
        self.note_call();
        if self.device_lost.load(Ordering::Acquire) {
            return [u64::MAX; 3];
        }
        [0; 3]
    }
    fn cmd_barrier(&self, _cmd: CmdListHandle, _globals: &[GlobalBarrier], _textures: &[TextureBarrier], _buffers: &[BufferBarrier]) {}
    fn cmd_legacy_barriers(&self, _cmd: CmdListHandle, _barriers: &[LegacyBarrier]) {}
    fn cmd_set_render_targets(&self, _cmd: CmdListHandle, _color: &[(ImageId, RtvDesc)], _depth: Option<(ImageId, DsvDesc)>) {}
    fn cmd_clear_rtv(&self, _cmd: CmdListHandle, _image: ImageId, _desc: &RtvDesc, _rgba: [f32; 4], _rects: &[Rect]) {}
    fn cmd_clear_dsv(&self, _cmd: CmdListHandle, _image: ImageId, _desc: &DsvDesc, _flags: u32, _depth: f32, _stencil: u8, _rects: &[Rect]) {}
    fn cmd_set_viewports(&self, _cmd: CmdListHandle, _viewports: &[Viewport]) {}
    fn cmd_set_scissors(&self, _cmd: CmdListHandle, _rects: &[Rect]) {}
    fn cmd_set_blend_factor(&self, _cmd: CmdListHandle, _factor: [f32; 4]) {}
    fn cmd_set_stencil_ref(&self, _cmd: CmdListHandle, _reference: u32) {}
    fn cmd_set_depth_bounds(&self, _cmd: CmdListHandle, _min: f32, _max: f32) {}
    fn cmd_set_primitive_topology(&self, _cmd: CmdListHandle, _topology: u32) {}
    fn cmd_set_pipeline(&self, _cmd: CmdListHandle, _pipeline: PipelineId) {}
    fn cmd_set_descriptor_heaps(&self, _cmd: CmdListHandle, _view_heap: Option<DescHeapHandle>, _sampler_heap: Option<DescHeapHandle>) {}
    fn cmd_set_root_constants(&self, _cmd: CmdListHandle, _compute: bool, _param_idx: u32, _values: &[u32], _dest_offset: u32) {}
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
    fn cmd_execute_indirect(&self, _cmd: CmdListHandle, _sig: CmdSigHandle, _max_count: u32, _arg_buf: BufferId, _arg_offset: u64, _count_buf: Option<(BufferId, u64)>) {}
    fn cmd_copy_buffer_region(&self, _cmd: CmdListHandle, _dst: BufferId, _dst_offset: u64, _src: BufferId, _src_offset: u64, _bytes: u64) {}
    fn cmd_copy_image_whole(&self, _cmd: CmdListHandle, _dst: ImageId, _src: ImageId) {}
    fn cmd_copy_buffer_whole(&self, _cmd: CmdListHandle, _dst: BufferId, _src: BufferId) {}
    fn cmd_copy_texture_region(&self, _cmd: CmdListHandle, _dst: &TextureCopyLocation, _dst_xyz: [u32; 3], _src: &TextureCopyLocation, _src_box: Option<Box3d>) {}
    fn cmd_resolve_subresource(&self, _cmd: CmdListHandle, _dst: ImageId, _dst_sub: u32, _src: ImageId, _src_sub: u32, _format: DxgiFormat) {}
    fn cmd_write_buffer_immediate(&self, _cmd: CmdListHandle, _buffer: BufferId, _offset: u64, _value: u32, _bottom_of_pipe: bool) {}
    fn create_query_pool(&self, _kind: QueryKind, _count: u32) -> BackendResult<QueryPoolHandle> {
        Err(BackendError::Unsupported("mock".into()))
    }
    fn destroy_query_pool(&self, _pool: QueryPoolHandle) {}
    fn cmd_begin_query(&self, _cmd: CmdListHandle, _pool: QueryPoolHandle, _kind: QueryKind, _index: u32) {}
    fn cmd_end_query(&self, _cmd: CmdListHandle, _pool: QueryPoolHandle, _kind: QueryKind, _index: u32) {}
    fn cmd_write_timestamp(&self, _cmd: CmdListHandle, _pool: QueryPoolHandle, _index: u32) {}
    fn cmd_resolve_query_data(&self, _cmd: CmdListHandle, _pool: QueryPoolHandle, _kind: QueryKind, _start: u32, _count: u32, _dst: BufferId, _dst_offset: u64) {}
    fn cmd_sum_counts(&self, _cmd: CmdListHandle, _dst: BufferId, _sums: &[CountSum], _pieces: &[CountPiece]) -> bool {
        false
    }
    fn query_refusals(&self) -> QueryRefusals {
        QueryRefusals::default()
    }
    fn cmd_begin_event(&self, _cmd: CmdListHandle, _name: &str) {}
    fn cmd_end_event(&self, _cmd: CmdListHandle) {}
    fn cmd_set_marker(&self, _cmd: CmdListHandle, _name: &str) {}
    fn cmd_clamp_indirect(&self, _cmd: CmdListHandle, _params: &IndirectClampParams, _src_args_va: u64, _count_va: u64, _dst_args_va: u64, _budget_va: u64) {}
    fn cmd_card_compare(&self, _cmd: CmdListHandle, _desc: &CardComparePassDesc) {}
    fn cmd_card_fetch(&self, _cmd: CmdListHandle, _desc: &CardFetchPassDesc) {}
    fn cmd_draw_depth_plane(&self, _cmd: CmdListHandle, _twin: ImageId, _depth: ImageId, _depth_format: DxgiFormat, _sixteen_bit_steps: bool) {}
    fn cmd_present_plane(&self, _cmd: CmdListHandle, _back: ImageId, _back_size: [u32; 2], _back_format: DxgiFormat, _src: ImageId, _src_format: DxgiFormat, _blend: bool, _exposure_mul: f32, _paper_white_nits: f32, _flags: u32) {}
    fn cmd_nis_sharpen(&self, _cmd: CmdListHandle, _src: ImageId, _dst: ImageId, _format: DxgiFormat, _config_words: &[u32; 28], _width: u32, _height: u32, _hdr: bool) -> BackendResult<()> {
        Ok(())
    }
    fn cmd_rt_decode_indices(&self, _cmd: CmdListHandle, _triangles: u32, _swap: bool, _bias: u32, _src_va: u64, _dst_va: u64) {}
    fn cmd_rt_decode_positions(&self, _cmd: CmdListHandle, _vertices: u32, _stride: u32, _header_va: u64, _src_va: u64, _dst_va: u64) {}
    fn cmd_rt_build_instances(&self, _cmd: CmdListHandle, _params: &RtInstancesPassDesc) {}
    fn cmd_rt_copy_triangles(&self, _cmd: CmdListHandle, _params: &RtTrianglesPassDesc) {}
    fn cmd_rt_copy_pool(&self, _cmd: CmdListHandle, _dst_offset: u32, _src_offset: u32, _dwords: u32, _pool_va: u64) {}
    fn rt_prebuild_info(&self, _inputs: &AccelStructInputs, _flags: u32) -> BackendResult<AccelStructPrebuildInfo> {
        Err(BackendError::Unsupported("mock".into()))
    }
    fn create_accel_struct(&self, _level: AccelStructLevel, _buffer: BufferId, _offset: u64, _size: u64) -> BackendResult<AccelStructHandle> {
        Err(BackendError::Unsupported("mock".into()))
    }
    fn destroy_accel_struct(&self, _accel: AccelStructHandle) {}
    fn accel_struct_gpu_address(&self, _accel: AccelStructHandle) -> u64 {
        0
    }
    fn cmd_build_accel_struct(&self, _cmd: CmdListHandle, _dst: AccelStructHandle, _src: Option<AccelStructHandle>, _inputs: &AccelStructInputs, _flags: u32, _scratch_va: u64, _postbuild: Option<(BufferId, u64)>) {}
    fn cmd_copy_accel_struct(&self, _cmd: CmdListHandle, _dst: AccelStructHandle, _src: AccelStructHandle, _mode: AccelStructCopyMode) {}
    fn cmd_emit_accel_struct_postbuild_info(&self, _cmd: CmdListHandle, _accel: AccelStructHandle, _kind: RtPostbuildInfoKind, _dst: BufferId, _dst_offset: u64) {}
    fn cmd_build_accel_structs(&self, _cmd: CmdListHandle, _builds: &[AccelStructBuild<'_>]) {}
    fn cmd_write_accel_struct_compacted_sizes(&self, _cmd: CmdListHandle, _accels: &[AccelStructHandle], _dst: BufferId, _dst_offset: u64) {}
    fn hdr_display_info(&self) -> Option<[f32; 3]> {
        None
    }
    fn create_swapchain(&self, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> BackendResult<SwapchainHandle> {
        Err(BackendError::Unsupported("mock".into()))
    }
    fn resize_swapchain(&self, _swapchain: SwapchainHandle, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> BackendResult<()> {
        Err(BackendError::Unsupported("mock".into()))
    }
    fn destroy_swapchain(&self, _swapchain: SwapchainHandle) {}
    fn swapchain_acquire_next(&self, _swapchain: SwapchainHandle) -> BackendResult<(u32, ImageId)> {
        Err(BackendError::Unsupported("mock".into()))
    }
    fn swapchain_bind_writer(&self, _swapchain: SwapchainHandle, _image_index: u32, _cmd: CmdListHandle) -> BackendResult<()> {
        Err(BackendError::Unsupported("mock".into()))
    }
    fn swapchain_present(&self, _swapchain: SwapchainHandle, _image_index: u32, _tearing: bool, _frame_id: u64) -> BackendResult<PresentStatus> {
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
    fn upscaler_create(&self, _cmd: CmdListHandle, _desc: &UpscalerCreateDesc) -> BackendResult<UpscalerHandle> {
        Err(BackendError::Unsupported("mock".into()))
    }
    fn upscaler_evaluate(&self, _cmd: CmdListHandle, _handle: UpscalerHandle, _eval: &UpscalerEvalDesc) -> BackendResult<()> {
        Err(BackendError::Unsupported("mock".into()))
    }
    fn upscaler_destroy(&self, _handle: UpscalerHandle) {}
    fn framegen_caps(&self) -> FrameGenCaps {
        FrameGenCaps::default()
    }
    fn framegen_create(&self, _cmd: CmdListHandle, _desc: &FrameGenCreateDesc) -> BackendResult<FrameGenHandle> {
        Err(BackendError::Unsupported("mock".into()))
    }
    fn framegen_evaluate(&self, _cmd: CmdListHandle, _handle: FrameGenHandle, _eval: &FrameGenEvalDesc) -> BackendResult<()> {
        Err(BackendError::Unsupported("mock".into()))
    }
    fn framegen_destroy(&self, _handle: FrameGenHandle) {}
    fn reflex_set_sleep_mode(&self, _swapchain: Option<SwapchainHandle>, _low_latency: bool, _boost: bool, _min_interval_us: u32) -> bool {
        false
    }
    fn reflex_sleep(&self, _swapchain: Option<SwapchainHandle>, _frame_id: u64) -> bool {
        false
    }
    fn reflex_set_marker(&self, _swapchain: Option<SwapchainHandle>, _frame_id: u64, _kind: LatencyMarkerKind) -> bool {
        false
    }
}

#[test]
fn host_quiesce_stops_async_submit_and_reaper_before_backend_shutdown() {
    // A lost device or a reaper closes whatever capture session is open.
    let _capture = crate::cardzones::veprof_test_lock();
    let mock: &'static MockShutdownBackend = Box::leak(Box::new(MockShutdownBackend::new()));
    let host: &'static Host = Box::leak(Box::new(
        Host::create_with_backend(mock).expect("mock host creation"),
    ));
    host.ensure_reaper_started();

    let first_fence = host
        .submit_graphics_tagged(
            QueueKind::Graphics,
            &[CmdListHandle::from_parts(1, 1)],
            false,
            true,
            SubmitSource::Main,
        )
        .expect("enqueue first async submit");
    assert_eq!(first_fence, 1);

    {
        let mut q = host.in_flight.lock().unwrap();
        q.entries.push_back(InFlightSubmit {
            fence_val: first_fence,
            submission: 1,
            ..InFlightSubmit::default()
        });
    }
    host.in_flight_notify.notify_one();
    mock.wait_until_reaper_waits();

    mock.submit_delay_ms.store(15, Ordering::Release);
    let second_fence = host
        .submit_graphics_tagged(
            QueueKind::Graphics,
            &[CmdListHandle::from_parts(2, 1)],
            false,
            true,
            SubmitSource::Main,
        )
        .expect("enqueue second async submit");
    assert_eq!(second_fence, 2);

    host.quiesce_for_shutdown();
    mock.shutdown();

    std::thread::sleep(Duration::from_millis(50));
    assert!(
        host.submit_graphics_tagged(
            QueueKind::Graphics,
            &[CmdListHandle::from_parts(3, 1)],
            false,
            true,
            SubmitSource::Main,
        )
        .is_err()
    );
    host.reap_in_flight();
    host.sweep_retired();
    assert!(!host.wait_fence(second_fence));

    assert!(mock.shut_down.load(Ordering::SeqCst));
    assert!(mock.submit_calls.load(Ordering::SeqCst) >= 2);
    assert!(mock.wait_calls.load(Ordering::SeqCst) >= 1);
    assert_eq!(
        mock.calls_after_shutdown.load(Ordering::SeqCst),
        0,
        "no HostBackend call may occur after HostBackend::shutdown"
    );
}

#[test]
fn t_r8_device_lost_releases_all_flight_refs_queued_submits_and_callbacks() {
    // A lost device or a reaper closes whatever capture session is open.
    let _capture = crate::cardzones::veprof_test_lock();
    let book = Arc::new(MockReservationBook::new());
    let mock: &'static MockShutdownBackend = Box::leak(Box::new(MockShutdownBackend::with_book(Arc::clone(&book))));
    let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host creation")));
    host.ensure_reaper_started();

    mock.submit_delay_ms.store(30, Ordering::Release);
    let callbacks_ran = Arc::new(AtomicUsize::new(0));
    let mut arcs = Vec::new();
    for i in 1..=3u32 {
        let fence = host
            .submit_graphics_tagged(
                QueueKind::Graphics,
                &[CmdListHandle::from_parts(100 + i, 1)],
                false,
                true,
                SubmitSource::Main,
            )
            .expect("enqueue async submit before device loss");

        let arc = Arc::new(i);
        let mut rec = RecordingRetain::new();
        rec.retain(&arc);
        let cb = Arc::clone(&callbacks_ran);
        rec.on_release(move || {
            cb.fetch_add(1, Ordering::SeqCst);
        });
        let mut flight = InFlightSubmit { fence_val: fence, submission: u64::from(i), ..InFlightSubmit::default() };
        flight.retain(rec.flight_ref());
        rec.reset();
        arcs.push(arc);
        host.in_flight.lock().unwrap().entries.push_back(flight);
    }
    assert!(arcs.iter().all(|a| Arc::strong_count(a) == 2));
    assert_eq!(callbacks_ran.load(Ordering::SeqCst), 0);

    mock.device_lost.store(true, Ordering::SeqCst);
    host.in_flight_notify.notify_all();
    host.wait_idle();
    host.reap_in_flight();

    assert!(host.in_flight.lock().unwrap().entries.is_empty(), "all in-flight entries must be drained on device lost");
    assert!(arcs.iter().all(|a| Arc::strong_count(a) == 1), "all FlightRef arcs must release on device lost");
    assert_eq!(callbacks_ran.load(Ordering::SeqCst), 3, "every OnRelease callback must run on device lost");
    let total_reserved = book.next_serial.load(Ordering::SeqCst) as usize;
    let settled = book.committed.load(Ordering::SeqCst) + book.cancelled.load(Ordering::SeqCst);
    assert_eq!(settled, total_reserved, "all queued submit reservations must commit or cancel on device lost");

    host.quiesce_for_shutdown();
    mock.shutdown();
    assert_eq!(mock.calls_after_shutdown.load(Ordering::SeqCst), 0);
}

#[test]
fn t_r8_reaper_releases_retained_refs_when_fence_wait_reports_device_lost() {
    // A lost device or a reaper closes whatever capture session is open.
    let _capture = crate::cardzones::veprof_test_lock();
    let mock: &'static MockShutdownBackend = Box::leak(Box::new(MockShutdownBackend::new()));
    let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host creation")));
    host.ensure_reaper_started();

    let fence = host
        .submit_graphics_tagged(
            QueueKind::Graphics,
            &[CmdListHandle::from_parts(201, 1)],
            false,
            true,
            SubmitSource::Main,
        )
        .expect("sync submit before device loss");
    let arc = Arc::new(99u64);
    let released = Arc::new(AtomicUsize::new(0));
    let done_signal = Arc::new((Mutex::new(false), Condvar::new()));
    let mut rec = RecordingRetain::new();
    rec.retain(&arc);
    let flag = Arc::clone(&released);
    let sig = Arc::clone(&done_signal);
    rec.on_release(move || {
        flag.fetch_add(1, Ordering::SeqCst);
        let (mu, cv) = &*sig;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    });
    let mut flight = InFlightSubmit { fence_val: fence, submission: 1, ..InFlightSubmit::default() };
    flight.retain(rec.flight_ref());
    rec.reset();

    host.in_flight.lock().unwrap().entries.push_back(flight);
    host.in_flight_notify.notify_one();
    mock.wait_until_reaper_waits();
    assert_eq!(Arc::strong_count(&arc), 2);
    assert_eq!(released.load(Ordering::SeqCst), 0);

    mock.device_lost.store(true, Ordering::SeqCst);
    {
        let (mu, cv) = &*done_signal;
        let guard = mu.lock().unwrap();
        let (guard, timeout) = cv.wait_timeout_while(guard, Duration::from_secs(5), |done| !*done).unwrap();
        assert!(!timeout.timed_out(), "reaper must release FlightRefs on DeviceLost without hanging");
        assert!(*guard);
    }
    assert!(host.in_flight.lock().unwrap().entries.is_empty());
    assert_eq!(Arc::strong_count(&arc), 1);
    assert_eq!(released.load(Ordering::SeqCst), 1);

    host.quiesce_for_shutdown();
    mock.shutdown();
    assert_eq!(mock.calls_after_shutdown.load(Ordering::SeqCst), 0);
}

#[test]
fn normal_shutdown_cancels_unstarted_waits_idle_then_releases_accepted_owners() {
    let events = Arc::new(Mutex::new(Vec::<String>::new()));
    let book = Arc::new(MockReservationBook::with_events(Arc::clone(&events)));
    let mock: &'static MockShutdownBackend =
        Box::leak(Box::new(MockShutdownBackend::with_gated_events(Arc::clone(&book), Arc::clone(&events))));
    let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host creation")));

    let mut arcs = Vec::new();
    let s1 = host
        .submit_as_after(QueueKind::Graphics, &[CmdListHandle::from_parts(301, 1)], SubmitSource::Main, 0)
        .expect("enqueue accepted flight 1");
    mock.wait_submit_entered(1);
    let s2 = host
        .submit_as_after(QueueKind::Graphics, &[CmdListHandle::from_parts(302, 1)], SubmitSource::Main, 0)
        .expect("enqueue unstarted flight 2");
    let s3 = host
        .submit_as_after(QueueKind::Graphics, &[CmdListHandle::from_parts(303, 1)], SubmitSource::Main, 0)
        .expect("enqueue unstarted flight 3");

    for (idx, submitted) in [(1u32, s1), (2, s2), (3, s3)] {
        let arc = Arc::new(idx);
        let mut rec = RecordingRetain::new();
        rec.retain(&arc);
        let ev = Arc::clone(&events);
        rec.on_release(move || {
            ev.lock().unwrap().push(format!("release:{idx}"));
        });
        let mut flight = InFlightSubmit {
            fence_val: submitted.fence_val,
            line: submitted.line,
            serial: submitted.serial,
            submission: u64::from(idx),
            ..InFlightSubmit::default()
        };
        flight.retain(rec.flight_ref());
        rec.reset();
        arcs.push(arc);
        host.in_flight.lock().unwrap().entries.push_back(flight);
    }

    let shutdown_thread = std::thread::spawn(move || host.quiesce_for_shutdown());
    while book.cancelled.load(Ordering::SeqCst) < 2 {
        std::thread::yield_now();
    }
    assert_eq!(mock.wait_idle_calls.load(Ordering::SeqCst), 0, "wait_idle waits for in-progress submit to return");
    assert!(arcs.iter().all(|a| Arc::strong_count(a) == 2), "no flight owner may release before wait_idle");

    mock.open_submit_gate();
    shutdown_thread.join().expect("shutdown thread");

    assert_eq!(mock.wait_idle_calls.load(Ordering::SeqCst), 1);
    assert_eq!(book.committed.load(Ordering::SeqCst), 1);
    assert_eq!(book.cancelled.load(Ordering::SeqCst), 2);
    assert!(host.in_flight.lock().unwrap().entries.is_empty());
    assert!(arcs.iter().all(|a| Arc::strong_count(a) == 1));

    let log = events.lock().unwrap().clone();
    let wait_pos = log.iter().position(|e| e == "wait_idle").expect("wait_idle recorded");
    let cancel2_pos = log.iter().position(|e| e == "cancel:2").expect("cancel:2 recorded");
    let cancel3_pos = log.iter().position(|e| e == "cancel:3").expect("cancel:3 recorded");
    let rel1_pos = log.iter().position(|e| e == "release:1").expect("release:1 recorded");
    let rel2_pos = log.iter().position(|e| e == "release:2").expect("release:2 recorded");
    let rel3_pos = log.iter().position(|e| e == "release:3").expect("release:3 recorded");
    assert!(cancel2_pos < wait_pos && cancel3_pos < wait_pos, "unstarted jobs cancel before wait_idle: {log:?}");
    assert!(wait_pos < rel1_pos && wait_pos < rel2_pos && wait_pos < rel3_pos, "wait_idle settles GPU before releasing owners: {log:?}");

    mock.shutdown();
    assert_eq!(mock.calls_after_shutdown.load(Ordering::SeqCst), 0);
}

#[test]
fn device_lost_shutdown_skips_wait_idle_and_releases_owners_immediately() {
    let mock: &'static MockShutdownBackend = Box::leak(Box::new(MockShutdownBackend::new()));
    let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host creation")));

    let arc = Arc::new(777u64);
    let released = Arc::new(AtomicUsize::new(0));
    let mut rec = RecordingRetain::new();
    rec.retain(&arc);
    let flag = Arc::clone(&released);
    rec.on_release(move || {
        flag.fetch_add(1, Ordering::SeqCst);
    });
    let mut flight = InFlightSubmit { fence_val: 1, submission: 1, ..InFlightSubmit::default() };
    flight.retain(rec.flight_ref());
    rec.reset();
    host.in_flight.lock().unwrap().entries.push_back(flight);

    let _ = host.hang_latch.gate(vesuvite_gpu_abi::HangReason::DeviceLost);
    host.quiesce_for_shutdown();

    assert_eq!(mock.wait_idle_calls.load(Ordering::SeqCst), 0, "device-lost shutdown must skip wait_idle");
    assert!(host.in_flight.lock().unwrap().entries.is_empty());
    assert_eq!(Arc::strong_count(&arc), 1);
    assert_eq!(released.load(Ordering::SeqCst), 1);

    mock.shutdown();
    assert_eq!(mock.calls_after_shutdown.load(Ordering::SeqCst), 0);
}

#[test]
fn late_flight_publication_after_shutdown_drain_releases_owners_immediately() {
    use super::{OwnedBuffer, StagedGfx};

    struct DropCounter(Arc<AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let book = Arc::new(MockReservationBook::new());
    let mock: &'static MockShutdownBackend = Box::leak(Box::new(MockShutdownBackend::with_book(Arc::clone(&book))));
    let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host creation")));

    let submitted_sig = Arc::new((Mutex::new(false), Condvar::new()));
    let resume_pub = Arc::new((Mutex::new(false), Condvar::new()));
    let flight_arc = Arc::new(888u64);
    let flight_released = Arc::new(AtomicUsize::new(0));
    let staged_dropped = Arc::new(AtomicUsize::new(0));

    let sub_sig_t = Arc::clone(&submitted_sig);
    let res_pub_t = Arc::clone(&resume_pub);
    let f_arc_t = Arc::clone(&flight_arc);
    let f_rel_t = Arc::clone(&flight_released);
    let stg_drop_t = Arc::clone(&staged_dropped);

    let producer = std::thread::spawn(move || {
        let s = host
            .submit_as_after(QueueKind::Graphics, &[CmdListHandle::from_parts(401, 1)], SubmitSource::Main, 0)
            .expect("submit before shutdown");
        let copy_s = host
            .submit_copy_tracked(CmdListHandle::from_parts(402, 1), 1, true)
            .expect("copy submit before shutdown")
            .expect("copy submitted");
        let staged = StagedGfx::new();
        staged.push_held(CmdListHandle::from_parts(403, 1), vec![Box::new(DropCounter(stg_drop_t))]);
        let staged_batch = staged.take_held();

        let mut rec = RecordingRetain::new();
        rec.retain(&f_arc_t);
        rec.on_release(move || {
            f_rel_t.fetch_add(1, Ordering::SeqCst);
        });
        let mut flight = InFlightSubmit {
            fence_val: s.fence_val,
            line: s.line,
            serial: s.serial,
            submission: 1,
            ..InFlightSubmit::default()
        };
        flight.retain(rec.flight_ref());
        rec.reset();
        drop(f_arc_t);

        {
            let (mu, cv) = &*sub_sig_t;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        {
            let (mu, cv) = &*res_pub_t;
            let mut go = mu.lock().unwrap();
            while !*go {
                go = cv.wait(go).unwrap();
            }
        }

        let published = host.publish_in_flight(flight);
        host.retire_staged_tracked(s, staged_batch);
        host.retire_copy_cmd_tracked(
            copy_s,
            CmdListHandle::from_parts(402, 1),
            vec![OwnedBuffer::new(BufferId::from_parts(404, 1))],
        );
        published
    });

    {
        let (mu, cv) = &*submitted_sig;
        let mut ready = mu.lock().unwrap();
        while !*ready {
            ready = cv.wait(ready).unwrap();
        }
    }

    host.quiesce_for_shutdown();
    mock.shutdown();
    assert_eq!(mock.wait_idle_calls.load(Ordering::SeqCst), 1);
    assert!(host.in_flight.lock().unwrap().closed);
    assert!(host.retired_cmd_lists.lock().unwrap().closed);
    assert!(host.retired_copy_cmd_lists.lock().unwrap().closed);
    assert_eq!(Arc::strong_count(&flight_arc), 2);
    assert_eq!(flight_released.load(Ordering::SeqCst), 0);
    assert_eq!(staged_dropped.load(Ordering::SeqCst), 0);

    {
        let (mu, cv) = &*resume_pub;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }
    let published = producer.join().expect("producer thread");

    assert!(!published, "late flight must not publish after shutdown closed the queue");
    assert!(host.in_flight.lock().unwrap().entries.is_empty(), "late flight must not be stranded in in_flight");
    assert!(host.retired_cmd_lists.lock().unwrap().entries.is_empty());
    assert!(host.retired_copy_cmd_lists.lock().unwrap().entries.is_empty());
    assert!(!host.has_pending_retired());
    assert_eq!(Arc::strong_count(&flight_arc), 1, "late flight FlightRef must release immediately");
    assert_eq!(flight_released.load(Ordering::SeqCst), 1, "late flight OnRelease must run immediately");
    assert_eq!(staged_dropped.load(Ordering::SeqCst), 1, "late staged batch owners must release immediately");
    assert_eq!(mock.calls_after_shutdown.load(Ordering::SeqCst), 0, "late release must not touch shut-down backend");
}

#[test]
fn late_publication_after_device_lost_drain_releases_owners_immediately() {
    use super::{OwnedBuffer, StagedGfx, SubmittedFence};

    let mock: &'static MockShutdownBackend = Box::leak(Box::new(MockShutdownBackend::new()));
    let host: &'static Host = Box::leak(Box::new(Host::create_with_backend(mock).expect("mock host")));
    let _ = host.hang_latch.gate(vesuvite_gpu_abi::HangReason::DeviceLost);
    host.release_on_device_lost();

    assert!(host.in_flight.lock().unwrap().closed);
    assert!(host.retired_cmd_lists.lock().unwrap().closed);
    assert!(host.retired_copy_cmd_lists.lock().unwrap().closed);

    let flight_arc = Arc::new(99u64);
    let flight_released = Arc::new(AtomicUsize::new(0));
    let flag = Arc::clone(&flight_released);
    let mut rec = RecordingRetain::new();
    rec.retain(&flight_arc);
    rec.on_release(move || {
        flag.fetch_add(1, Ordering::SeqCst);
    });
    let mut flight = InFlightSubmit {
        fence_val: 1,
        line: 0,
        serial: 1,
        submission: 1,
        ..InFlightSubmit::default()
    };
    flight.retain(rec.flight_ref());
    rec.reset();

    struct DropMark(Arc<AtomicUsize>);
    impl Drop for DropMark {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let staged_dropped = Arc::new(AtomicUsize::new(0));
    let staged = StagedGfx::new();
    staged.push_held(CmdListHandle::from_parts(411, 1), vec![Box::new(DropMark(Arc::clone(&staged_dropped)))]);
    let staged_batch = staged.take_held();

    assert!(!host.publish_in_flight(flight), "late flight must not publish after device-lost drain");
    host.retire_staged_tracked(SubmittedFence { fence_val: 1, line: 0, serial: 1 }, staged_batch);
    host.retire_copy_cmd_tracked(
        SubmittedFence { fence_val: 1, line: 2, serial: 1 },
        CmdListHandle::from_parts(412, 1),
        vec![OwnedBuffer::new(BufferId::from_parts(413, 1))],
    );

    assert!(host.in_flight.lock().unwrap().entries.is_empty());
    assert!(host.retired_cmd_lists.lock().unwrap().entries.is_empty());
    assert!(host.retired_copy_cmd_lists.lock().unwrap().entries.is_empty());
    assert!(!host.has_pending_retired());
    assert_eq!(Arc::strong_count(&flight_arc), 1);
    assert_eq!(flight_released.load(Ordering::SeqCst), 1);
    assert_eq!(staged_dropped.load(Ordering::SeqCst), 1);
}

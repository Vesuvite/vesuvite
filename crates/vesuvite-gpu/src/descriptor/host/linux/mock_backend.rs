//! A backend for the tests of made views: it answers each write as told and keeps what was written.
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};

use vesuvite_gpu_abi::{BackendError, CmdListHandle, HostBackend, MemoryKind, MemoryPool, ResourceDesc, SampleDesc, ViewFault, ViewWrite};

use super::*;

fn encode_status(status: ViewWrite) -> u8 {
    match status {
        ViewWrite::Written => 0,
        ViewWrite::Null => 1,
        ViewWrite::Failed(ViewFault::CbvUnresolved) => 4,
        ViewWrite::Failed(ViewFault::SamplerFailed) => 5,
        ViewWrite::Failed(ViewFault::SlotOutOfRange) => 6,
        ViewWrite::Failed(ViewFault::BufferMissing) => 7,
        ViewWrite::Failed(_) => 2,
        ViewWrite::Unchecked => 3,
    }
}

fn decode_status(raw: u8) -> ViewWrite {
    match raw {
        0 => ViewWrite::Written,
        1 => ViewWrite::Null,
        2 => ViewWrite::Failed(ViewFault::ViewCreateFailed),
        4 => ViewWrite::Failed(ViewFault::CbvUnresolved),
        5 => ViewWrite::Failed(ViewFault::SamplerFailed),
        6 => ViewWrite::Failed(ViewFault::SlotOutOfRange),
        7 => ViewWrite::Failed(ViewFault::BufferMissing),
        _ => ViewWrite::Unchecked,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum MockSlotDesc {
    SrvImage { image: ImageId, desc: ImageSrvDesc, meta: [u32; 2] },
    UavImage { image: ImageId, desc: ImageUavDesc, meta: [u32; 2] },
}

pub(super) struct MockImageViewBackend {
    srv_status: AtomicU8,
    uav_status: AtomicU8,
    pub(super) srv_attempts: AtomicUsize,
    pub(super) uav_attempts: AtomicUsize,
    cbv_status: AtomicU8,
    sampler_status: AtomicU8,
    pub(super) buffers_destroyed: AtomicUsize,
    pub(super) srv_buffer: Mutex<Option<BufferSrvDesc>>,
    srv_image_meta: Mutex<Vec<(u32, [u32; 2])>>,
    uav_image_meta: Mutex<Vec<(u32, [u32; 2])>>,
    srv_buffer_meta: Mutex<Vec<(u32, [u32; 2])>>,
    slot_descs: Mutex<std::collections::HashMap<u32, MockSlotDesc>>,
    /// By slot: first element, elements, format, and whether shaders write it.
    typed: Mutex<std::collections::HashMap<u32, (u64, u32, DxgiFormat, bool)>>,
    buffers_at: AtomicU64,
    cannot_tell: AtomicBool,
    image_desc: Mutex<ResourceDesc>,
    scratch: usize,
}

impl MockImageViewBackend {
    pub(super) fn new(srv: ViewWrite, uav: ViewWrite) -> Self {
        Self {
            srv_status: AtomicU8::new(encode_status(srv)),
            uav_status: AtomicU8::new(encode_status(uav)),
            srv_attempts: AtomicUsize::new(0),
            uav_attempts: AtomicUsize::new(0),
            cbv_status: AtomicU8::new(encode_status(ViewWrite::Unchecked)),
            sampler_status: AtomicU8::new(encode_status(ViewWrite::Unchecked)),
            buffers_destroyed: AtomicUsize::new(0),
            srv_buffer: Mutex::new(None),
            srv_image_meta: Mutex::new(Vec::new()),
            uav_image_meta: Mutex::new(Vec::new()),
            srv_buffer_meta: Mutex::new(Vec::new()),
            slot_descs: Mutex::new(std::collections::HashMap::new()),
            typed: Mutex::default(),
            buffers_at: AtomicU64::new(0x4000),
            cannot_tell: AtomicBool::new(false),
            image_desc: Mutex::new(ResourceDesc {
                dimension: 3,
                alignment: 0x1_0000,
                width: 64,
                height: 64,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DxgiFormat(28),
                sample_desc: SampleDesc { count: 1, quality: 0 },
                layout: 0,
                flags: 0x4,
            }),
            scratch: Box::leak(Box::new([0u8; 512])).as_mut_ptr() as usize,
        }
    }

    pub(super) fn slot_desc(&self, slot: u32) -> Option<MockSlotDesc> {
        self.slot_descs.lock().unwrap_or_else(|e| e.into_inner()).get(&slot).cloned()
    }

    pub(super) fn buffers_begin_at(&self, card: u64) {
        self.buffers_at.store(card, Ordering::Relaxed);
    }

    /// Questions about the final set have no answer.
    pub(super) fn cannot_tell(&self, cannot: bool) {
        self.cannot_tell.store(cannot, Ordering::Relaxed);
    }

    fn told<R>(&self, answer: R) -> Option<R> {
        (!self.cannot_tell.load(Ordering::Relaxed)).then_some(answer)
    }

    fn wrote_typed(&self, slot: u32, first: u64, count: u32, format: DxgiFormat, written: bool) {
        self.typed.lock().unwrap_or_else(|e| e.into_inner()).insert(slot, (first, count, format, written));
    }

    pub(super) fn set_image_desc(&self, desc: ResourceDesc) {
        *self.image_desc.lock().unwrap_or_else(|e| e.into_inner()) = desc;
    }

    pub(super) fn take_srv_image_meta(&self) -> Vec<(u32, [u32; 2])> {
        std::mem::take(&mut *self.srv_image_meta.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub(super) fn take_uav_image_meta(&self) -> Vec<(u32, [u32; 2])> {
        std::mem::take(&mut *self.uav_image_meta.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub(super) fn take_srv_buffer_meta(&self) -> Vec<(u32, [u32; 2])> {
        std::mem::take(&mut *self.srv_buffer_meta.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub(super) fn set_sampler(&self, status: ViewWrite) {
        self.sampler_status.store(encode_status(status), Ordering::Relaxed);
    }

    pub(super) fn set_cbv(&self, status: ViewWrite) {
        self.cbv_status.store(encode_status(status), Ordering::Relaxed);
    }

    pub(super) fn set_srv(&self, status: ViewWrite) {
        self.srv_status.store(encode_status(status), Ordering::Relaxed);
    }

    pub(super) fn set_uav(&self, status: ViewWrite) {
        self.uav_status.store(encode_status(status), Ordering::Relaxed);
    }
}

impl HostBackend for MockImageViewBackend {
    fn capabilities(&self) -> vesuvite_gpu_abi::DeviceCapabilities { vesuvite_gpu_abi::DeviceCapabilities::default() }
    fn format_supports_rt_uav(&self, _format: DxgiFormat) -> bool { false }
    fn format_supports_typed_uav_load(&self, _format: DxgiFormat) -> bool { false }
    fn video_memory_info(&self) -> Option<vesuvite_gpu_abi::VideoMemoryInfo> { None }
    fn device_removed_reason(&self) -> Option<String> { None }
    fn set_buffer_debug_name(&self, _buffer: BufferId, _name: &str) {}
    fn set_image_debug_name(&self, _image: ImageId, _name: &str) {}
    fn set_pipeline_debug_name(&self, _pipeline: vesuvite_gpu_abi::PipelineId, _name: &str) {}
    fn flush_debug_messages(&self) {}
    fn wait_idle(&self) {}
    fn create_heap(&self, _kind: MemoryKind, _pool: MemoryPool, _size: u64, _allow_textures: bool) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::HeapId> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_heap(&self, _heap: vesuvite_gpu_abi::HeapId) {}
    fn create_buffer(&self, _kind: MemoryKind, _pool: MemoryPool, _size: u64, _uav: bool, _accel_struct: bool) -> vesuvite_gpu_abi::BackendResult<BufferId> { Ok(BufferId::from_parts(99, 1)) }
    fn create_placed_buffer(&self, _heap: vesuvite_gpu_abi::HeapId, _offset: u64, _size: u64, _uav: bool) -> vesuvite_gpu_abi::BackendResult<BufferId> { Err(BackendError::Unsupported("mock".into())) }
    fn create_reserved_buffer(&self, _size: u64, _initial_state: u32) -> vesuvite_gpu_abi::BackendResult<BufferId> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_buffer(&self, _buffer: BufferId) {
        self.buffers_destroyed.fetch_add(1, Ordering::Relaxed);
    }
    fn buffer_gpu_address(&self, _buffer: BufferId) -> u64 { self.buffers_at.load(Ordering::Relaxed) }
    fn buffer_mapped_ptr(&self, _buffer: BufferId) -> Option<*mut u8> { Some(self.scratch as *mut u8) }
    fn buffer_desc(&self, _buffer: BufferId) -> ResourceDesc { ResourceDesc::default() }
    fn queue_bind_sparse(&self, _queue: vesuvite_gpu_abi::QueueKind, _ops: &[vesuvite_gpu_abi::SparseBindOp], _wait_fence: Option<(vesuvite_gpu_abi::FenceHandle, u64)>, _signal_fence: Option<(vesuvite_gpu_abi::FenceHandle, u64)>) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn create_image(&self, _pool: MemoryPool, _desc: &ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<vesuvite_gpu_abi::ClearValue>) -> vesuvite_gpu_abi::BackendResult<ImageId> { Err(BackendError::Unsupported("mock".into())) }
    fn create_placed_image(&self, _heap: vesuvite_gpu_abi::HeapId, _offset: u64, _desc: &ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<vesuvite_gpu_abi::ClearValue>) -> vesuvite_gpu_abi::BackendResult<ImageId> { Err(BackendError::Unsupported("mock".into())) }
    fn alloc_streamed_image(&self, _desc: &ResourceDesc, _initial_state: u32, _may_grow: bool) -> vesuvite_gpu_abi::BackendResult<(ImageId, vesuvite_gpu_abi::StreamedAllocInfo)> { Err(BackendError::Unsupported("mock".into())) }
    fn streamed_allocator_stats(&self) -> Option<vesuvite_gpu_abi::StreamedStats> { None }
    fn destroy_image(&self, _image: ImageId) {}
    fn image_desc(&self, _image: ImageId) -> ResourceDesc {
        *self.image_desc.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn resource_allocation_info(&self, _desc: &ResourceDesc) -> (u64, u64) { (0, 0) }
    fn alias_requirements(&self, _desc: &ResourceDesc, _castable_formats: &[DxgiFormat]) -> Option<(u64, u64, u32)> { None }
    fn copyable_footprints(&self, _desc: &ResourceDesc, _first_sub: u32, _num_subs: u32, _base_offset: u64, _out: &mut [vesuvite_gpu_abi::PlacedSubresourceFootprint]) -> u64 { 0 }
    fn create_descriptor_heap(&self, _kind: DescHeapKind, _count: u32) -> vesuvite_gpu_abi::BackendResult<(DescHeapHandle, vesuvite_gpu_abi::DescHeapInfo)> { Err(BackendError::Unsupported("mock".into())) }
    fn clear_final_slots(&self, _slots: &[u32]) {}
    fn destroy_descriptor_heap(&self, _heap: DescHeapHandle) {}
    fn write_cbv(&self, _heap: DescHeapHandle, _slot: u32, _desc: &CbvDesc) {}
    fn write_cbv_checked(&self, _heap: DescHeapHandle, _slot: u32, _desc: &CbvDesc) -> ViewWrite {
        decode_status(self.cbv_status.load(Ordering::Relaxed))
    }
    fn write_srv_buffer_checked(&self, _heap: DescHeapHandle, slot: u32, _buffer: BufferId, desc: &BufferSrvDesc) -> ViewWrite {
        self.wrote_typed(slot, desc.first_element, desc.num_elements, desc.format, false);
        *self.srv_buffer.lock().unwrap_or_else(|e| e.into_inner()) = Some(*desc);
        decode_status(self.srv_status.load(Ordering::Relaxed))
    }
    fn write_srv_buffer_with_meta(&self, heap: DescHeapHandle, slot: u32, buffer: BufferId, desc: &BufferSrvDesc, meta: [u32; 2]) -> ViewWrite {
        self.srv_buffer_meta.lock().unwrap_or_else(|e| e.into_inner()).push((slot, meta));
        self.write_srv_buffer_checked(heap, slot, buffer, desc)
    }
    fn write_srv_image_checked(&self, _heap: DescHeapHandle, _slot: u32, _image: ImageId, _desc: &ImageSrvDesc) -> ViewWrite {
        self.srv_attempts.fetch_add(1, Ordering::Relaxed);
        decode_status(self.srv_status.load(Ordering::Relaxed))
    }
    fn write_srv_image_with_meta(&self, heap: DescHeapHandle, slot: u32, image: ImageId, desc: &ImageSrvDesc, meta: [u32; 2]) -> ViewWrite {
        self.srv_image_meta.lock().unwrap_or_else(|e| e.into_inner()).push((slot, meta));
        let status = self.write_srv_image_checked(heap, slot, image, desc);
        if status == ViewWrite::Written {
            self.slot_descs.lock().unwrap_or_else(|e| e.into_inner()).insert(
                slot,
                MockSlotDesc::SrvImage { image, desc: *desc, meta },
            );
        }
        status
    }
    fn final_typed_is(&self, slot: u32, at: u64, len: u64, format: DxgiFormat, written: bool) -> Option<bool> {
        let typed = self.typed.lock().unwrap_or_else(|e| e.into_inner());
        self.told(typed.get(&slot).is_some_and(|&(first, count, was, writes)| {
            let (element, _) = crate::resource::element(was.0).expect("a format of a typed view");
            (at, len, format, written) == (self.buffer_gpu_address(BufferId::from_parts(1, 1)) + first * element, u64::from(count) * element, was, writes)
        }))
    }
    fn final_image_is(&self, slot: u32, image: ImageId, view: vesuvite_gpu_abi::FinalImage<'_>) -> Option<bool> {
        self.told(match (self.slot_desc(slot), view) {
            (Some(MockSlotDesc::SrvImage { image: was, desc, .. }), vesuvite_gpu_abi::FinalImage::Read(asked)) => (was, desc) == (image, *asked),
            (Some(MockSlotDesc::UavImage { image: was, desc, .. }), vesuvite_gpu_abi::FinalImage::Written(asked)) => (was, desc) == (image, *asked),
            _ => false,
        })
    }
    fn write_srv_accel_struct(&self, _heap: DescHeapHandle, _slot: u32, _tlas_gpu_va: u64) -> bool { false }
    fn write_uav_buffer_checked(&self, _heap: DescHeapHandle, slot: u32, _buffer: BufferId, desc: &BufferUavDesc) -> ViewWrite {
        self.wrote_typed(slot, desc.first_element, desc.num_elements, desc.format, true);
        decode_status(self.uav_status.load(Ordering::Relaxed))
    }
    fn write_uav_image_checked(&self, _heap: DescHeapHandle, _slot: u32, _image: ImageId, _desc: &ImageUavDesc) -> ViewWrite {
        self.uav_attempts.fetch_add(1, Ordering::Relaxed);
        decode_status(self.uav_status.load(Ordering::Relaxed))
    }
    fn write_uav_image_with_meta(&self, heap: DescHeapHandle, slot: u32, image: ImageId, desc: &ImageUavDesc, meta: [u32; 2]) -> ViewWrite {
        self.uav_image_meta.lock().unwrap_or_else(|e| e.into_inner()).push((slot, meta));
        let status = self.write_uav_image_checked(heap, slot, image, desc);
        if status == ViewWrite::Written {
            self.slot_descs.lock().unwrap_or_else(|e| e.into_inner()).insert(
                slot,
                MockSlotDesc::UavImage { image, desc: *desc, meta },
            );
        }
        status
    }
    fn write_null_srv(&self, _heap: DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {}
    fn write_null_uav(&self, _heap: DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {}
    fn write_sampler(&self, _heap: DescHeapHandle, _slot: u32, _desc: &SamplerDesc) {}
    fn write_sampler_checked(&self, _heap: DescHeapHandle, _slot: u32, _desc: &SamplerDesc) -> ViewWrite {
        decode_status(self.sampler_status.load(Ordering::Relaxed))
    }
    fn create_graphics_pipeline(&self, _desc: &vesuvite_gpu_abi::GraphicsPipelineDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PipelineId> { Err(BackendError::Unsupported("mock".into())) }
    fn create_compute_pipeline(&self, _desc: &vesuvite_gpu_abi::ComputePipelineDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PipelineId> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_pipeline(&self, _pipeline: vesuvite_gpu_abi::PipelineId) {}
    fn pipeline_cache_set_dir(&self, _dir: &std::path::Path) {}
    fn pipeline_cache_flush(&self) {}
    fn shutdown(&self) {}
    fn create_command_signature(&self, _kind: vesuvite_gpu_abi::IndirectKind, _byte_stride: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::CmdSigHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_command_signature(&self, _sig: vesuvite_gpu_abi::CmdSigHandle) {}
    fn create_cmd_list(&self, _queue: vesuvite_gpu_abi::QueueKind, _initially_open: bool) -> vesuvite_gpu_abi::BackendResult<CmdListHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn open_cmd_list(&self, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn close_cmd_list(&self, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn destroy_cmd_list(&self, _cmd: CmdListHandle) {}
    fn create_helper_cmd_list(&self, _queue: vesuvite_gpu_abi::QueueKind) -> vesuvite_gpu_abi::BackendResult<CmdListHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn open_helper_cmd_list(&self, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn create_fence(&self, _initial_value: u64) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::FenceHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_fence(&self, _fence: vesuvite_gpu_abi::FenceHandle) {}
    fn fence_completed_value(&self, _fence: vesuvite_gpu_abi::FenceHandle) -> u64 { 0 }
    fn fence_wait_cpu(&self, _fence: vesuvite_gpu_abi::FenceHandle, _value: u64, _timeout_ns: u64) -> vesuvite_gpu_abi::BackendResult<bool> { Ok(false) }
    fn queue_submit(&self, _queue: vesuvite_gpu_abi::QueueKind, _lists: &[CmdListHandle], _waits: &[(vesuvite_gpu_abi::FenceHandle, u64)], _signals: &[(vesuvite_gpu_abi::FenceHandle, u64)]) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn queue_signal(&self, _queue: vesuvite_gpu_abi::QueueKind, _fence: vesuvite_gpu_abi::FenceHandle, _value: u64) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn queue_wait(&self, _queue: vesuvite_gpu_abi::QueueKind, _fence: vesuvite_gpu_abi::FenceHandle, _value: u64) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn queue_clock(&self, _queue: vesuvite_gpu_abi::QueueKind) -> Option<(u64, u64)> { None }
    fn submitted_values(&self) -> [u64; 3] { [0; 3] }
    fn completed_values(&self) -> [u64; 3] { [0; 3] }
    fn cmd_barrier(&self, _cmd: CmdListHandle, _globals: &[vesuvite_gpu_abi::GlobalBarrier], _textures: &[vesuvite_gpu_abi::TextureBarrier], _buffers: &[vesuvite_gpu_abi::BufferBarrier]) {}
    fn cmd_legacy_barriers(&self, _cmd: CmdListHandle, _barriers: &[vesuvite_gpu_abi::LegacyBarrier]) {}
    fn cmd_set_render_targets(&self, _cmd: CmdListHandle, _color: &[(ImageId, vesuvite_gpu_abi::RtvDesc)], _depth: Option<(ImageId, vesuvite_gpu_abi::DsvDesc)>) {}
    fn cmd_clear_rtv(&self, _cmd: CmdListHandle, _image: ImageId, _desc: &vesuvite_gpu_abi::RtvDesc, _rgba: [f32; 4], _rects: &[vesuvite_gpu_abi::Rect]) {}
    fn cmd_clear_dsv(&self, _cmd: CmdListHandle, _image: ImageId, _desc: &vesuvite_gpu_abi::DsvDesc, _flags: u32, _depth: f32, _stencil: u8, _rects: &[vesuvite_gpu_abi::Rect]) {}
    fn cmd_set_viewports(&self, _cmd: CmdListHandle, _viewports: &[vesuvite_gpu_abi::Viewport]) {}
    fn cmd_set_scissors(&self, _cmd: CmdListHandle, _rects: &[vesuvite_gpu_abi::Rect]) {}
    fn cmd_set_blend_factor(&self, _cmd: CmdListHandle, _factor: [f32; 4]) {}
    fn cmd_set_stencil_ref(&self, _cmd: CmdListHandle, _reference: u32) {}
    fn cmd_set_depth_bounds(&self, _cmd: CmdListHandle, _min: f32, _max: f32) {}
    fn cmd_set_primitive_topology(&self, _cmd: CmdListHandle, _topology: u32) {}
    fn cmd_set_pipeline(&self, _cmd: CmdListHandle, _pipeline: vesuvite_gpu_abi::PipelineId) {}
    fn cmd_set_descriptor_heaps(&self, _cmd: CmdListHandle, _view_heap: Option<DescHeapHandle>, _sampler_heap: Option<DescHeapHandle>) {}
    fn cmd_set_root_constants(&self, _cmd: CmdListHandle, _compute: bool, _param_idx: u32, _values: &[u32], _dest_offset: u32) {}
    fn cmd_set_vertex_buffers(&self, _cmd: CmdListHandle, _start_slot: u32, _views: &[vesuvite_gpu_abi::VertexBufferView]) {}
    fn cmd_set_index_buffer(&self, _cmd: CmdListHandle, _view: Option<vesuvite_gpu_abi::IndexBufferView>) {}
    fn cmd_draw_instanced(&self, _cmd: CmdListHandle, _vertex_count: u32, _instance_count: u32, _start_vertex: u32, _start_instance: u32) -> bool { false }
    fn cmd_draw_indexed_instanced(&self, _cmd: CmdListHandle, _index_count: u32, _instance_count: u32, _start_index: u32, _base_vertex: i32, _start_instance: u32) -> bool { false }
    fn cmd_dispatch(&self, _cmd: CmdListHandle, _x: u32, _y: u32, _z: u32) {}
    fn cmd_dispatch_mesh(&self, _cmd: CmdListHandle, _x: u32, _y: u32, _z: u32) -> bool { false }
    fn cmd_execute_indirect(&self, _cmd: CmdListHandle, _sig: vesuvite_gpu_abi::CmdSigHandle, _max_count: u32, _arg_buf: BufferId, _arg_offset: u64, _count_buf: Option<(BufferId, u64)>) {}
    fn cmd_copy_buffer_region(&self, _cmd: CmdListHandle, _dst: BufferId, _dst_offset: u64, _src: BufferId, _src_offset: u64, _bytes: u64) {}
    fn cmd_copy_image_whole(&self, _cmd: CmdListHandle, _dst: ImageId, _src: ImageId) {}
    fn cmd_copy_buffer_whole(&self, _cmd: CmdListHandle, _dst: BufferId, _src: BufferId) {}
    fn cmd_copy_texture_region(&self, _cmd: CmdListHandle, _dst: &vesuvite_gpu_abi::TextureCopyLocation, _dst_xyz: [u32; 3], _src: &vesuvite_gpu_abi::TextureCopyLocation, _src_box: Option<vesuvite_gpu_abi::Box3d>) {}
    fn cmd_resolve_subresource(&self, _cmd: CmdListHandle, _dst: ImageId, _dst_sub: u32, _src: ImageId, _src_sub: u32, _format: DxgiFormat) {}
    fn cmd_write_buffer_immediate(&self, _cmd: CmdListHandle, _buffer: BufferId, _offset: u64, _value: u32, _bottom_of_pipe: bool) {}
    fn create_query_pool(&self, _kind: vesuvite_gpu_abi::QueryKind, _count: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::QueryPoolHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_query_pool(&self, _pool: vesuvite_gpu_abi::QueryPoolHandle) {}
    fn cmd_begin_query(&self, _cmd: CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _kind: vesuvite_gpu_abi::QueryKind, _index: u32) {}
    fn cmd_end_query(&self, _cmd: CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _kind: vesuvite_gpu_abi::QueryKind, _index: u32) {}
    fn cmd_write_timestamp(&self, _cmd: CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _index: u32) {}
    fn cmd_resolve_query_data(&self, _cmd: CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _kind: vesuvite_gpu_abi::QueryKind, _start: u32, _count: u32, _dst: BufferId, _dst_offset: u64) {}
    fn cmd_sum_counts(&self, _cmd: CmdListHandle, _dst: BufferId, _sums: &[vesuvite_gpu_abi::CountSum], _pieces: &[vesuvite_gpu_abi::CountPiece]) -> bool { false }
    fn query_refusals(&self) -> vesuvite_gpu_abi::QueryRefusals { vesuvite_gpu_abi::QueryRefusals::default() }
    fn cmd_begin_event(&self, _cmd: CmdListHandle, _name: &str) {}
    fn cmd_end_event(&self, _cmd: CmdListHandle) {}
    fn cmd_set_marker(&self, _cmd: CmdListHandle, _name: &str) {}
    fn cmd_clamp_indirect(&self, _cmd: CmdListHandle, _params: &vesuvite_gpu_abi::IndirectClampParams, _src_args_va: u64, _count_va: u64, _dst_args_va: u64, _budget_va: u64) {}
    fn cmd_retile(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::RetilePassDesc) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn cmd_card_compare(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::CardComparePassDesc) {}
    fn cmd_card_fetch(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::CardFetchPassDesc) {}
    fn cmd_draw_depth_plane(&self, _cmd: CmdListHandle, _twin: ImageId, _depth: ImageId, _depth_format: DxgiFormat, _sixteen_bit_steps: bool) {}
    fn cmd_present_plane(&self, _cmd: CmdListHandle, _back: ImageId, _back_size: [u32; 2], _back_format: DxgiFormat, _src: ImageId, _src_format: DxgiFormat, _blend: bool, _exposure_mul: f32, _paper_white_nits: f32, _flags: u32) {}
    fn cmd_nis_sharpen(&self, _cmd: CmdListHandle, _src: ImageId, _dst: ImageId, _format: DxgiFormat, _config_words: &[u32; 28], _width: u32, _height: u32, _hdr: bool) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn cmd_rt_decode_indices(&self, _cmd: CmdListHandle, _triangles: u32, _swap: bool, _bias: u32, _src_va: u64, _dst_va: u64) {}
    fn cmd_rt_decode_positions(&self, _cmd: CmdListHandle, _vertices: u32, _stride: u32, _header_va: u64, _src_va: u64, _dst_va: u64) {}
    fn cmd_rt_build_instances(&self, _cmd: CmdListHandle, _params: &vesuvite_gpu_abi::RtInstancesPassDesc) {}
    fn cmd_rt_copy_triangles(&self, _cmd: CmdListHandle, _params: &vesuvite_gpu_abi::RtTrianglesPassDesc) {}
    fn cmd_rt_copy_pool(&self, _cmd: CmdListHandle, _dst_offset: u32, _src_offset: u32, _dwords: u32, _pool_va: u64) {}
    fn rt_prebuild_info(&self, _inputs: &vesuvite_gpu_abi::AccelStructInputs, _flags: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::AccelStructPrebuildInfo> { Err(BackendError::Unsupported("mock".into())) }
    fn create_accel_struct(&self, _level: vesuvite_gpu_abi::AccelStructLevel, _buffer: BufferId, _offset: u64, _size: u64) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::AccelStructHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_accel_struct(&self, _accel: vesuvite_gpu_abi::AccelStructHandle) {}
    fn accel_struct_gpu_address(&self, _accel: vesuvite_gpu_abi::AccelStructHandle) -> u64 { 0 }
    fn cmd_build_accel_struct(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::AccelStructHandle, _src: Option<vesuvite_gpu_abi::AccelStructHandle>, _inputs: &vesuvite_gpu_abi::AccelStructInputs, _flags: u32, _scratch_va: u64, _postbuild: Option<(BufferId, u64)>) {}
    fn cmd_copy_accel_struct(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::AccelStructHandle, _src: vesuvite_gpu_abi::AccelStructHandle, _mode: vesuvite_gpu_abi::AccelStructCopyMode) {}
    fn cmd_emit_accel_struct_postbuild_info(&self, _cmd: CmdListHandle, _accel: vesuvite_gpu_abi::AccelStructHandle, _kind: vesuvite_gpu_abi::RtPostbuildInfoKind, _dst: BufferId, _dst_offset: u64) {}
    fn cmd_build_accel_structs(&self, _cmd: CmdListHandle, _builds: &[vesuvite_gpu_abi::AccelStructBuild<'_>]) {}
    fn cmd_write_accel_struct_compacted_sizes(&self, _cmd: CmdListHandle, _accels: &[vesuvite_gpu_abi::AccelStructHandle], _dst: BufferId, _dst_offset: u64) {}
    fn hdr_display_info(&self) -> Option<[f32; 3]> { None }
    fn create_swapchain(&self, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::SwapchainHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn resize_swapchain(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> vesuvite_gpu_abi::BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_swapchain(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) {}
    fn swapchain_acquire_next(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> vesuvite_gpu_abi::BackendResult<(u32, ImageId)> { Err(BackendError::Unsupported("mock".into())) }
    fn swapchain_bind_writer(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle, _image_index: u32, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
    fn swapchain_present(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle, _image_index: u32, _tearing: bool, _frame_id: u64) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PresentStatus> { Err(BackendError::Unsupported("mock".into())) }
    fn swapchain_client_size(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> Option<[u32; 2]> { None }
    fn swapchain_dpi(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> Option<(u32, u32)> { None }
    fn swapchain_toggle_fullscreen(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) {}
    fn upscaler_prepare(&self) -> vesuvite_gpu_abi::UpscalerCaps { vesuvite_gpu_abi::UpscalerCaps::default() }
    fn upscaler_create(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::UpscalerCreateDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::UpscalerHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn upscaler_evaluate(&self, _cmd: CmdListHandle, _handle: vesuvite_gpu_abi::UpscalerHandle, _eval: &vesuvite_gpu_abi::UpscalerEvalDesc) -> vesuvite_gpu_abi::BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
    fn upscaler_destroy(&self, _handle: vesuvite_gpu_abi::UpscalerHandle) {}
    fn framegen_caps(&self) -> vesuvite_gpu_abi::FrameGenCaps { vesuvite_gpu_abi::FrameGenCaps::default() }
    fn framegen_create(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::FrameGenCreateDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::FrameGenHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn framegen_evaluate(&self, _cmd: CmdListHandle, _handle: vesuvite_gpu_abi::FrameGenHandle, _eval: &vesuvite_gpu_abi::FrameGenEvalDesc) -> vesuvite_gpu_abi::BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
    fn framegen_destroy(&self, _handle: vesuvite_gpu_abi::FrameGenHandle) {}
    fn reflex_set_sleep_mode(&self, _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>, _low_latency: bool, _boost: bool, _min_interval_us: u32) -> bool { false }
    fn reflex_sleep(&self, _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>, _frame_id: u64) -> bool { false }
    fn reflex_set_marker(&self, _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>, _frame_id: u64, _kind: vesuvite_gpu_abi::LatencyMarkerKind) -> bool { false }
}

pub(super) fn texture_desc_words() -> [u32; 14] {
    let mut words = [0u32; 14];
    words[0] = 3;
    words[2] = 0x1_0000;
    words[4] = 64;
    words[6] = 64;
    words[7] = 1 | (1 << 16);
    words[8] = 28;
    words[9] = 1;
    words[12] = 0x4;
    words
}

/// A leaked mock whose image writes answer `status`.
pub(super) fn leaked_mock(status: ViewWrite) -> &'static MockImageViewBackend {
    Box::leak(Box::new(MockImageViewBackend::new(status, status)))
}

pub(super) fn heap_handle() -> DescHeapHandle {
    DescHeapHandle(std::num::NonZeroU64::new(1).unwrap())
}

static REFUSAL_GATE: Mutex<()> = Mutex::new(());

/// One test at a time that compares the counters of refused views.
pub(super) fn refusal_gate() -> std::sync::MutexGuard<'static, ()> {
    REFUSAL_GATE.lock().unwrap_or_else(|e| e.into_inner())
}

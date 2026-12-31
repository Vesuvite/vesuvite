use super::*;
use vesuvite_gpu_abi::{BackendError, CmdListHandle, DescHeapKind, HostBackend, MemoryKind, SampleDesc};
use std::sync::Mutex;

fn img_desc(dimension: u32, width: u64, height: u32, depth_or_array_size: u16, mip_levels: u16, samples: u32) -> ResourceDesc {
    ResourceDesc {
        dimension,
        alignment: 0x1_0000,
        width,
        height,
        depth_or_array_size,
        mip_levels,
        format: DxgiFormat(28),
        sample_desc: SampleDesc { count: samples, quality: 0 },
        layout: 0,
        flags: 0x4,
    }
}

fn srv(dimension: u32, most_detailed_mip: u32, mip_levels: u32, first_array_slice: u32, array_size: u32) -> ImageSrvDesc {
    ImageSrvDesc {
        format: DxgiFormat(28),
        dimension,
        component_mapping: ComponentMapping::DEFAULT,
        most_detailed_mip,
        mip_levels,
        first_array_slice,
        array_size,
        plane_slice: 0,
        resource_min_lod_clamp: 0.0,
    }
}

fn uav(dimension: u32, mip_slice: u32, first_array_slice: u32, array_size: u32) -> ImageUavDesc {
    ImageUavDesc {
        format: DxgiFormat(28),
        dimension,
        mip_slice,
        first_array_slice,
        array_size,
        plane_slice: 0,
    }
}

#[test]
fn srv_dims_pack_all_supported_dimensions_and_clamps() {
    let d1d = img_desc(2, 256, 1, 1, 5, 1);
    let w1d = pack_srv_image_dims(&d1d, &srv(2, 2, u32::MAX, 0, 1)).expect("1D");
    assert_eq!(HeapImageDims::unpack(w1d), Some(HeapImageDims { width: 256, height: 1, depth: 1, base_level: 2, last_level: 4, hw_type: HeapImageDims::HW_TYPE_1D }));

    let d1da = img_desc(2, 128, 1, 12, 4, 1);
    let w1da = pack_srv_image_dims(&d1da, &srv(3, 1, 2, 3, 5)).expect("1D_ARRAY");
    assert_eq!(HeapImageDims::unpack(w1da), Some(HeapImageDims { width: 128, height: 1, depth: 5, base_level: 1, last_level: 2, hw_type: HeapImageDims::HW_TYPE_1D_ARRAY }));
    let w1da_all = pack_srv_image_dims(&d1da, &srv(3, 0, 0, 4, u32::MAX)).expect("1D_ARRAY remaining");
    assert_eq!(HeapImageDims::unpack(w1da_all), Some(HeapImageDims { width: 128, height: 1, depth: 8, base_level: 0, last_level: 3, hw_type: HeapImageDims::HW_TYPE_1D_ARRAY }));

    let d2d = img_desc(3, 300, 15, 1, 9, 1);
    let w2d = pack_srv_image_dims(&d2d, &srv(4, 4, 10, 0, 1)).expect("2D clamped");
    assert_eq!(HeapImageDims::unpack(w2d), Some(HeapImageDims { width: 300, height: 15, depth: 1, base_level: 4, last_level: 8, hw_type: HeapImageDims::HW_TYPE_2D }));

    let d2d_thin = img_desc(3, 256, 1, 1, 6, 1);
    let w2d_thin = pack_srv_image_dims(&d2d_thin, &srv(4, 2, 3, 0, 1)).expect("2D thin mip 2");
    assert_eq!(HeapImageDims::unpack(w2d_thin), Some(HeapImageDims { width: 256, height: 1, depth: 1, base_level: 2, last_level: 4, hw_type: HeapImageDims::HW_TYPE_2D }));

    let d2d_auto = img_desc(3, 64, 32, 1, 0, 1);
    let w2d_auto = pack_srv_image_dims(&d2d_auto, &srv(4, 1, u32::MAX, 0, 1)).expect("2D auto mips");
    assert_eq!(HeapImageDims::unpack(w2d_auto), Some(HeapImageDims { width: 64, height: 32, depth: 1, base_level: 1, last_level: 6, hw_type: HeapImageDims::HW_TYPE_2D }));

    let d2da = img_desc(3, 512, 256, 16, 6, 1);
    let w2da = pack_srv_image_dims(&d2da, &srv(5, 2, 3, 4, 6)).expect("2D_ARRAY");
    assert_eq!(HeapImageDims::unpack(w2da), Some(HeapImageDims { width: 512, height: 256, depth: 6, base_level: 2, last_level: 4, hw_type: HeapImageDims::HW_TYPE_2D_ARRAY }));

    let dms = img_desc(3, 1280, 720, 1, 1, 4);
    let wms = pack_srv_image_dims(&dms, &srv(6, 0, 1, 0, 1)).expect("2D_MSAA");
    assert_eq!(HeapImageDims::unpack(wms), Some(HeapImageDims { width: 1280, height: 720, depth: 1, base_level: 0, last_level: 2, hw_type: HeapImageDims::HW_TYPE_2D_MSAA }));

    let dmsa = img_desc(3, 640, 360, 8, 1, 4);
    let wmsa = pack_srv_image_dims(&dmsa, &srv(7, 0, 1, 2, 4)).expect("2D_MSAA_ARRAY");
    assert_eq!(HeapImageDims::unpack(wmsa), Some(HeapImageDims { width: 640, height: 360, depth: 4, base_level: 0, last_level: 2, hw_type: HeapImageDims::HW_TYPE_2D_MSAA_ARRAY }));

    let d3d = img_desc(4, 128, 64, 32, 6, 1);
    let w3d = pack_srv_image_dims(&d3d, &srv(8, 2, 3, 0, 1)).expect("3D");
    assert_eq!(HeapImageDims::unpack(w3d), Some(HeapImageDims { width: 128, height: 64, depth: 32, base_level: 2, last_level: 4, hw_type: HeapImageDims::HW_TYPE_3D }));

    let dcube = img_desc(3, 256, 256, 6, 5, 1);
    let wcube = pack_srv_image_dims(&dcube, &srv(9, 1, 3, 0, 6)).expect("CUBE");
    assert_eq!(HeapImageDims::unpack(wcube), Some(HeapImageDims { width: 256, height: 256, depth: 6, base_level: 1, last_level: 3, hw_type: HeapImageDims::HW_TYPE_CUBE }));

    let dcube_arr = img_desc(3, 512, 512, 24, 6, 1);
    let wca_cubes = pack_srv_image_dims(&dcube_arr, &srv(10, 1, 4, 6, 2)).expect("CUBE_ARRAY num_cubes");
    assert_eq!(HeapImageDims::unpack(wca_cubes), Some(HeapImageDims { width: 512, height: 512, depth: 12, base_level: 1, last_level: 4, hw_type: HeapImageDims::HW_TYPE_CUBE }));
    let wca_all = pack_srv_image_dims(&dcube_arr, &srv(10, 0, u32::MAX, 6, u32::MAX)).expect("CUBE_ARRAY remaining");
    assert_eq!(HeapImageDims::unpack(wca_all), Some(HeapImageDims { width: 512, height: 512, depth: 18, base_level: 0, last_level: 5, hw_type: HeapImageDims::HW_TYPE_CUBE }));
}

#[test]
fn uav_dims_pack_single_level_and_3d_slices() {
    let d1d = img_desc(2, 64, 1, 1, 4, 1);
    assert_eq!(
        HeapImageDims::unpack(pack_uav_image_dims(&d1d, &uav(2, 2, 0, 1)).expect("1D UAV")),
        Some(HeapImageDims { width: 64, height: 1, depth: 1, base_level: 2, last_level: 2, hw_type: HeapImageDims::HW_TYPE_1D })
    );

    let d1da = img_desc(2, 64, 1, 10, 4, 1);
    assert_eq!(
        HeapImageDims::unpack(pack_uav_image_dims(&d1da, &uav(3, 1, 2, 4)).expect("1D_ARRAY UAV")),
        Some(HeapImageDims { width: 64, height: 1, depth: 4, base_level: 1, last_level: 1, hw_type: HeapImageDims::HW_TYPE_1D_ARRAY })
    );

    let d2d = img_desc(3, 256, 128, 1, 6, 1);
    assert_eq!(
        HeapImageDims::unpack(pack_uav_image_dims(&d2d, &uav(4, 3, 0, 1)).expect("2D UAV")),
        Some(HeapImageDims { width: 256, height: 128, depth: 1, base_level: 3, last_level: 3, hw_type: HeapImageDims::HW_TYPE_2D })
    );

    let d2da = img_desc(3, 128, 64, 8, 5, 1);
    assert_eq!(
        HeapImageDims::unpack(pack_uav_image_dims(&d2da, &uav(5, 1, 3, u32::MAX)).expect("2D_ARRAY UAV")),
        Some(HeapImageDims { width: 128, height: 64, depth: 5, base_level: 1, last_level: 1, hw_type: HeapImageDims::HW_TYPE_2D_ARRAY })
    );

    let d3d = img_desc(4, 64, 32, 16, 4, 1);
    assert_eq!(
        HeapImageDims::unpack(pack_uav_image_dims(&d3d, &uav(8, 1, 0, u32::MAX)).expect("3D full UAV")),
        Some(HeapImageDims { width: 64, height: 32, depth: 8, base_level: 1, last_level: 1, hw_type: HeapImageDims::HW_TYPE_3D })
    );
    assert_eq!(
        HeapImageDims::unpack(pack_uav_image_dims(&d3d, &uav(8, 1, 2, 3)).expect("3D sliced UAV")),
        Some(HeapImageDims { width: 64, height: 32, depth: 3, base_level: 1, last_level: 1, hw_type: HeapImageDims::HW_TYPE_3D })
    );
}

#[test]
fn unsupported_shapes_and_out_of_range_views_are_rejected_without_guessing_2d() {
    let d2d = img_desc(3, 64, 64, 1, 3, 1);
    for bad_dim in [0u32, 1, 11, 12, u32::MAX] {
        assert_eq!(pack_srv_image_dims(&d2d, &srv(bad_dim, 0, 1, 0, 1)), None, "srv dim {bad_dim}");
    }
    for bad_dim in [0u32, 1, 9, 10, 11, u32::MAX] {
        assert_eq!(pack_uav_image_dims(&d2d, &uav(bad_dim, 0, 0, 1)), None, "uav dim {bad_dim}");
    }
    assert_eq!(pack_srv_image_dims(&ResourceDesc::default(), &srv(4, 0, 1, 0, 1)), None);
    assert_eq!(pack_uav_image_dims(&ResourceDesc::default(), &uav(4, 0, 0, 1)), None);
    assert_eq!(pack_srv_image_dims(&img_desc(3, 64, 0, 1, 1, 1), &srv(4, 0, 1, 0, 1)), None);
    assert_eq!(pack_srv_image_dims(&d2d, &srv(4, 3, 1, 0, 1)), None);
    assert_eq!(pack_uav_image_dims(&d2d, &uav(4, 3, 0, 1)), None);
    assert_eq!(pack_srv_image_dims(&d2d, &srv(5, 0, 1, 1, 1)), None);
    assert_eq!(pack_srv_image_dims(&img_desc(3, 64, 64, 4, 1, 1), &srv(9, 0, 1, 0, 6)), None);
    assert_eq!(pack_srv_image_dims(&img_desc(3, 64, 64, 6, 1, 1), &srv(10, 0, 1, 2, u32::MAX)), None);
    assert_eq!(pack_uav_image_dims(&img_desc(4, 16, 16, 4, 3, 1), &uav(8, 2, 1, 1)), None);
    assert_eq!(pack_srv_image_dims(&img_desc(3, u64::from(HeapImageDims::MAX_WIDTH) + 1, 64, 1, 1, 1), &srv(4, 0, 1, 0, 1)), None);
    assert_eq!(pack_srv_image_dims(&img_desc(3, 64, 64, 1, 17, 1), &srv(4, 15, 2, 0, 1)), None);
    assert_eq!(pack_uav_image_dims(&img_desc(3, 64, 64, 1, 17, 1), &uav(4, 16, 0, 1)), None);
}

struct SpyMetaBackend {
    desc: ResourceDesc,
    srv_meta: Mutex<Vec<(u32, [u32; 2])>>,
    uav_meta: Mutex<Vec<(u32, [u32; 2])>>,
}

impl SpyMetaBackend {
    fn new(desc: ResourceDesc) -> Self {
        Self {
            desc,
            srv_meta: Mutex::new(Vec::new()),
            uav_meta: Mutex::new(Vec::new()),
        }
    }
}

impl HostBackend for SpyMetaBackend {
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
    fn create_heap(&self, _kind: MemoryKind, _pool: MemoryPool, _size: u64, _allow_textures: bool) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::HeapId> { Err(BackendError::Unsupported("spy".into())) }
    fn destroy_heap(&self, _heap: vesuvite_gpu_abi::HeapId) {}
    fn create_buffer(&self, _kind: MemoryKind, _pool: MemoryPool, _size: u64, _uav: bool, _accel_struct: bool) -> vesuvite_gpu_abi::BackendResult<BufferId> { Err(BackendError::Unsupported("spy".into())) }
    fn create_placed_buffer(&self, _heap: vesuvite_gpu_abi::HeapId, _offset: u64, _size: u64, _uav: bool) -> vesuvite_gpu_abi::BackendResult<BufferId> { Err(BackendError::Unsupported("spy".into())) }
    fn create_reserved_buffer(&self, _size: u64, _initial_state: u32) -> vesuvite_gpu_abi::BackendResult<BufferId> { Err(BackendError::Unsupported("spy".into())) }
    fn destroy_buffer(&self, _buffer: BufferId) {}
    fn buffer_gpu_address(&self, _buffer: BufferId) -> u64 { 0 }
    fn buffer_mapped_ptr(&self, _buffer: BufferId) -> Option<*mut u8> { None }
    fn buffer_desc(&self, _buffer: BufferId) -> ResourceDesc { ResourceDesc::default() }
    fn queue_bind_sparse(&self, _queue: vesuvite_gpu_abi::QueueKind, _ops: &[vesuvite_gpu_abi::SparseBindOp], _wait_fence: Option<(vesuvite_gpu_abi::FenceHandle, u64)>, _signal_fence: Option<(vesuvite_gpu_abi::FenceHandle, u64)>) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn create_image(&self, _pool: MemoryPool, _desc: &ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<vesuvite_gpu_abi::ClearValue>) -> vesuvite_gpu_abi::BackendResult<ImageId> { Err(BackendError::Unsupported("spy".into())) }
    fn create_placed_image(&self, _heap: vesuvite_gpu_abi::HeapId, _offset: u64, _desc: &ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<vesuvite_gpu_abi::ClearValue>) -> vesuvite_gpu_abi::BackendResult<ImageId> { Err(BackendError::Unsupported("spy".into())) }
    fn alloc_streamed_image(&self, _desc: &ResourceDesc, _initial_state: u32, _may_grow: bool) -> vesuvite_gpu_abi::BackendResult<(ImageId, vesuvite_gpu_abi::StreamedAllocInfo)> { Err(BackendError::Unsupported("spy".into())) }
    fn streamed_allocator_stats(&self) -> Option<vesuvite_gpu_abi::StreamedStats> { None }
    fn destroy_image(&self, _image: ImageId) {}
    fn image_desc(&self, _image: ImageId) -> ResourceDesc { self.desc }
    fn resource_allocation_info(&self, _desc: &ResourceDesc) -> (u64, u64) { (0, 0) }
    fn alias_requirements(&self, _desc: &ResourceDesc, _castable_formats: &[DxgiFormat]) -> Option<(u64, u64, u32)> { None }
    fn copyable_footprints(&self, _desc: &ResourceDesc, _first_sub: u32, _num_subs: u32, _base_offset: u64, _out: &mut [vesuvite_gpu_abi::PlacedSubresourceFootprint]) -> u64 { 0 }
    fn create_descriptor_heap(&self, _kind: DescHeapKind, _count: u32) -> vesuvite_gpu_abi::BackendResult<(DescHeapHandle, vesuvite_gpu_abi::DescHeapInfo)> { Err(BackendError::Unsupported("spy".into())) }
    fn clear_final_slots(&self, _slots: &[u32]) {}
    fn destroy_descriptor_heap(&self, _heap: DescHeapHandle) {}
    fn write_cbv(&self, _heap: DescHeapHandle, _slot: u32, _desc: &CbvDesc) {}
    fn write_cbv_checked(&self, _heap: DescHeapHandle, _slot: u32, _desc: &CbvDesc) -> ViewWrite {
        ViewWrite::Written
    }
    fn write_srv_image_with_meta(&self, _heap: DescHeapHandle, slot: u32, _image: ImageId, _desc: &ImageSrvDesc, meta: [u32; 2]) -> ViewWrite {
        self.srv_meta.lock().unwrap().push((slot, meta));
        ViewWrite::Written
    }
    fn write_uav_image_with_meta(&self, _heap: DescHeapHandle, slot: u32, _image: ImageId, _desc: &ImageUavDesc, meta: [u32; 2]) -> ViewWrite {
        self.uav_meta.lock().unwrap().push((slot, meta));
        ViewWrite::Written
    }
    fn write_srv_accel_struct(&self, _heap: DescHeapHandle, _slot: u32, _tlas_gpu_va: u64) -> bool { false }
    fn write_null_srv(&self, _heap: DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {}
    fn write_null_uav(&self, _heap: DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {}
    fn write_sampler(&self, _heap: DescHeapHandle, _slot: u32, _desc: &SamplerDesc) {}
    fn create_graphics_pipeline(&self, _desc: &vesuvite_gpu_abi::GraphicsPipelineDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PipelineId> { Err(BackendError::Unsupported("spy".into())) }
    fn create_compute_pipeline(&self, _desc: &vesuvite_gpu_abi::ComputePipelineDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PipelineId> { Err(BackendError::Unsupported("spy".into())) }
    fn destroy_pipeline(&self, _pipeline: vesuvite_gpu_abi::PipelineId) {}
    fn pipeline_cache_set_dir(&self, _dir: &std::path::Path) {}
    fn pipeline_cache_flush(&self) {}
    fn shutdown(&self) {}
    fn create_command_signature(&self, _kind: vesuvite_gpu_abi::IndirectKind, _byte_stride: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::CmdSigHandle> { Err(BackendError::Unsupported("spy".into())) }
    fn destroy_command_signature(&self, _sig: vesuvite_gpu_abi::CmdSigHandle) {}
    fn create_cmd_list(&self, _queue: vesuvite_gpu_abi::QueueKind, _initially_open: bool) -> vesuvite_gpu_abi::BackendResult<CmdListHandle> { Err(BackendError::Unsupported("spy".into())) }
    fn open_cmd_list(&self, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn close_cmd_list(&self, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn destroy_cmd_list(&self, _cmd: CmdListHandle) {}
    fn create_helper_cmd_list(&self, _queue: vesuvite_gpu_abi::QueueKind) -> vesuvite_gpu_abi::BackendResult<CmdListHandle> { Err(BackendError::Unsupported("spy".into())) }
    fn open_helper_cmd_list(&self, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn create_fence(&self, _initial_value: u64) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::FenceHandle> { Err(BackendError::Unsupported("spy".into())) }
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
    fn create_query_pool(&self, _kind: vesuvite_gpu_abi::QueryKind, _count: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::QueryPoolHandle> { Err(BackendError::Unsupported("spy".into())) }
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
    fn rt_prebuild_info(&self, _inputs: &vesuvite_gpu_abi::AccelStructInputs, _flags: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::AccelStructPrebuildInfo> { Err(BackendError::Unsupported("spy".into())) }
    fn create_accel_struct(&self, _level: vesuvite_gpu_abi::AccelStructLevel, _buffer: BufferId, _offset: u64, _size: u64) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::AccelStructHandle> { Err(BackendError::Unsupported("spy".into())) }
    fn destroy_accel_struct(&self, _accel: vesuvite_gpu_abi::AccelStructHandle) {}
    fn accel_struct_gpu_address(&self, _accel: vesuvite_gpu_abi::AccelStructHandle) -> u64 { 0 }
    fn cmd_build_accel_struct(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::AccelStructHandle, _src: Option<vesuvite_gpu_abi::AccelStructHandle>, _inputs: &vesuvite_gpu_abi::AccelStructInputs, _flags: u32, _scratch_va: u64, _postbuild: Option<(BufferId, u64)>) {}
    fn cmd_copy_accel_struct(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::AccelStructHandle, _src: vesuvite_gpu_abi::AccelStructHandle, _mode: vesuvite_gpu_abi::AccelStructCopyMode) {}
    fn cmd_emit_accel_struct_postbuild_info(&self, _cmd: CmdListHandle, _accel: vesuvite_gpu_abi::AccelStructHandle, _kind: vesuvite_gpu_abi::RtPostbuildInfoKind, _dst: BufferId, _dst_offset: u64) {}
    fn cmd_build_accel_structs(&self, _cmd: CmdListHandle, _builds: &[vesuvite_gpu_abi::AccelStructBuild<'_>]) {}
    fn cmd_write_accel_struct_compacted_sizes(&self, _cmd: CmdListHandle, _accels: &[vesuvite_gpu_abi::AccelStructHandle], _dst: BufferId, _dst_offset: u64) {}
    fn hdr_display_info(&self) -> Option<[f32; 3]> { None }
    fn create_swapchain(&self, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::SwapchainHandle> { Err(BackendError::Unsupported("spy".into())) }
    fn resize_swapchain(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> vesuvite_gpu_abi::BackendResult<()> { Err(BackendError::Unsupported("spy".into())) }
    fn destroy_swapchain(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) {}
    fn swapchain_acquire_next(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> vesuvite_gpu_abi::BackendResult<(u32, ImageId)> { Err(BackendError::Unsupported("spy".into())) }
    fn swapchain_bind_writer(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle, _image_index: u32, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Err(BackendError::Unsupported("spy".into())) }
    fn swapchain_present(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle, _image_index: u32, _tearing: bool, _frame_id: u64) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PresentStatus> { Err(BackendError::Unsupported("spy".into())) }
    fn swapchain_client_size(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> Option<[u32; 2]> { None }
    fn swapchain_dpi(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> Option<(u32, u32)> { None }
    fn swapchain_toggle_fullscreen(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) {}
    fn upscaler_prepare(&self) -> vesuvite_gpu_abi::UpscalerCaps { vesuvite_gpu_abi::UpscalerCaps::default() }
    fn upscaler_create(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::UpscalerCreateDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::UpscalerHandle> { Err(BackendError::Unsupported("spy".into())) }
    fn upscaler_evaluate(&self, _cmd: CmdListHandle, _handle: vesuvite_gpu_abi::UpscalerHandle, _eval: &vesuvite_gpu_abi::UpscalerEvalDesc) -> vesuvite_gpu_abi::BackendResult<()> { Err(BackendError::Unsupported("spy".into())) }
    fn upscaler_destroy(&self, _handle: vesuvite_gpu_abi::UpscalerHandle) {}
    fn framegen_caps(&self) -> vesuvite_gpu_abi::FrameGenCaps { vesuvite_gpu_abi::FrameGenCaps::default() }
    fn framegen_create(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::FrameGenCreateDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::FrameGenHandle> { Err(BackendError::Unsupported("spy".into())) }
    fn framegen_evaluate(&self, _cmd: CmdListHandle, _handle: vesuvite_gpu_abi::FrameGenHandle, _eval: &vesuvite_gpu_abi::FrameGenEvalDesc) -> vesuvite_gpu_abi::BackendResult<()> { Err(BackendError::Unsupported("spy".into())) }
    fn framegen_destroy(&self, _handle: vesuvite_gpu_abi::FrameGenHandle) {}
    fn reflex_set_sleep_mode(&self, _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>, _low_latency: bool, _boost: bool, _min_interval_us: u32) -> bool { false }
    fn reflex_sleep(&self, _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>, _frame_id: u64) -> bool { false }
    fn reflex_set_marker(&self, _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>, _frame_id: u64, _kind: vesuvite_gpu_abi::LatencyMarkerKind) -> bool { false }
}

#[test]
fn make_view_routes_image_paths_through_atomic_meta_writes() {
    let desc = img_desc(3, 256, 128, 4, 5, 1);
    let spy: &'static SpyMetaBackend = Box::leak(Box::new(SpyMetaBackend::new(desc)));
    let _guard = with_test_backend(spy);
    let heap = DescHeapHandle(std::num::NonZeroU64::new(0x5F13).unwrap());
    let image = ImageId::from_parts(0xF13, 1);
    let mut tex_words = [0u32; 14];
    tex_words[0] = 3;
    tex_words[2] = 0x1_0000;
    tex_words[4] = 256;
    tex_words[6] = 128;
    tex_words[7] = 4 | (5 << 16);
    tex_words[8] = 28;
    tex_words[9] = 1;
    tex_words[12] = 0x4;
    let placed = crate::resource::test_hosted_texture(0x5F13_0000_0000, &tex_words, image);
    let res = placed.this() as usize;

    let mut srv_words = [0u32; 10];
    srv_words[0] = 28;
    srv_words[1] = 5;
    srv_words[4] = 1;
    srv_words[5] = 3;
    srv_words[6] = 1;
    srv_words[7] = 2;
    let expected_srv = HeapImageDims::pack_raw(256, 128, 2, 1, 3, HeapImageDims::HW_TYPE_2D_ARRAY).unwrap();
    let made_srv = make_meta(&View::Shader(res, Some(srv_words)), heap, 10).expect("srv meta");
    assert_eq!(made_srv.meta, SlotMeta::Image { words: expected_srv, atomic: true });
    assert_eq!(made_srv.meta.words(), expected_srv);
    assert!(made_srv.meta.backend_written());

    let mut uav_words = [0u32; 10];
    uav_words[0] = 28;
    uav_words[1] = 5;
    uav_words[2] = 2;
    uav_words[3] = 1;
    uav_words[4] = 3;
    let expected_uav = HeapImageDims::pack_raw(256, 128, 3, 2, 2, HeapImageDims::HW_TYPE_2D_ARRAY).unwrap();
    let made_uav = make_meta(&View::Unordered(res, 0, Some(uav_words)), heap, 11).expect("uav meta");
    assert_eq!(made_uav.meta, SlotMeta::Image { words: expected_uav, atomic: true });
    assert_eq!(made_uav.meta.words(), expected_uav);
    assert!(made_uav.meta.backend_written());

    let ev_meta = write_event_srv_image_meta(spy, heap, 12, image, &srv_words).expect("event srv");
    assert_eq!(ev_meta, expected_srv);
    let bad_fault_before = view_fault_counter(ViewFault::ViewCreateFailed).get();
    let bad_rej_before = view_write_rejected_count();
    assert_eq!(write_event_srv_image_meta(spy, heap, 13, image, &[0; 10]), None);
    assert!(view_fault_counter(ViewFault::ViewCreateFailed).get() > bad_fault_before);
    assert!(view_write_rejected_count() > bad_rej_before);

    let placed_guard = crate::resource::PlacedRef::new(placed.clone());
    let resolved_placed = PlacedView::new(View::Shader(res, Some(srv_words)), Some(placed_guard));
    let made_placed = make_placed_meta(resolved_placed, heap, 14).expect("placed srv meta");
    assert_eq!(made_placed.meta, SlotMeta::Image { words: expected_srv, atomic: true });

    let srv_recorded = spy.srv_meta.lock().unwrap().clone();
    assert_eq!(srv_recorded, vec![(10, expected_srv), (12, expected_srv), (14, expected_srv)]);
    let uav_recorded = spy.uav_meta.lock().unwrap().clone();
    assert_eq!(uav_recorded, vec![(11, expected_uav)]);
}

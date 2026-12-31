//! A backend that makes no commands but notes them, with every argument, by the list they were recorded into.

use std::collections::HashMap;
use std::fmt::Debug;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use vesuvite_gpu_abi::*;

use super::stage::Stage;

pub(super) struct State {
    /// Of buffers and images, and of all else.
    next: AtomicU32,
    others: AtomicU32,
    /// Every fence's value.
    pub(super) done: AtomicU64,
    said: Mutex<HashMap<CmdListHandle, Vec<String>>>,
    /// Each buffer's mapped address, 0 for one on the card.
    mapped: Mutex<HashMap<BufferId, usize>>,
    images: Mutex<HashMap<ImageId, ResourceDesc>>,
    /// The names of the threads that waited for a fence.
    pub(super) waited: Mutex<Vec<String>>,
    pub(super) stage: Stage,
}

/// The stencil reference whose command panics.
pub(super) const BREAKS: u32 = 0xDEAD;
/// The one whose command takes [`SLOW_FOR`].
pub(super) const SLOW: u32 = 0x510;
pub(super) const SLOW_FOR: std::time::Duration = std::time::Duration::from_millis(60);

#[derive(Clone, Copy)]
pub(super) struct Log(&'static State);

impl std::ops::Deref for Log {
    type Target = State;
    fn deref(&self) -> &State {
        self.0
    }
}

impl Log {
    pub(super) fn new() -> Self {
        Self(Box::leak(Box::new(State { next: AtomicU32::new(1), others: AtomicU32::new(1), done: AtomicU64::new(0), said: Mutex::default(), mapped: Mutex::default(), images: Mutex::default(), waited: Mutex::default(), stage: Stage::default() })))
    }

    fn id(&self) -> u32 {
        self.next.fetch_add(1, Ordering::Relaxed)
    }

    fn other(&self) -> u32 {
        self.others.fetch_add(1, Ordering::Relaxed)
    }

    /// The next buffer or image made has the number `next`, so that two recordings of one thing name theirs alike.
    pub(super) fn number_from(&self, next: u32) {
        self.next.store(next, Ordering::Relaxed);
    }

    fn log(&self, cmd: CmdListHandle, what: &str, with: &dyn Debug) {
        self.said.lock().unwrap().entry(cmd).or_default().push(format!("{what} {with:?}"));
    }

    /// The swapchain has six pictures of `size`, and there is a generator.
    pub(super) fn opens_stage(&self, size: [u32; 2]) {
        let desc = ResourceDesc { dimension: 3, width: u64::from(size[0]), height: size[1], depth_or_array_size: 1, mip_levels: 1, format: DxgiFormat::R8G8B8A8_UNORM, ..ResourceDesc::default() };
        let pictures: Vec<_> = (0..6).map(|_| ImageId::from_parts(self.id(), 1)).collect();
        pictures.iter().for_each(|&image| drop(self.images.lock().unwrap().insert(image, desc)));
        self.stage.opens(pictures);
    }

    /// The window has another size, and with it the swapchain's pictures.
    pub(super) fn window_becomes(&self, size: [u32; 2]) {
        let mut images = self.images.lock().unwrap();
        for picture in self.stage.pictures() {
            let desc = images.get_mut(&picture).expect("opened");
            (desc.width, desc.height) = (u64::from(size[0]), size[1]);
        }
    }

    /// The commands recorded into `cmd` since the last call.
    pub(super) fn take(&self, cmd: CmdListHandle) -> Vec<String> {
        self.said.lock().unwrap().remove(&cmd).unwrap_or_default()
    }
}

impl HostBackend for Log {
    fn capabilities(&self) -> DeviceCapabilities { DeviceCapabilities::default() }
    fn format_supports_rt_uav(&self, _format: DxgiFormat) -> bool { false }
    fn format_supports_typed_uav_load(&self, _format: DxgiFormat) -> bool { false }
    fn video_memory_info(&self) -> Option<VideoMemoryInfo> { None }
    fn device_removed_reason(&self) -> Option<String> { None }
    fn set_buffer_debug_name(&self, _buffer: BufferId, _name: &str) {}
    fn set_image_debug_name(&self, _image: ImageId, _name: &str) {}
    fn set_pipeline_debug_name(&self, _pipeline: PipelineId, _name: &str) {}
    fn flush_debug_messages(&self) {}
    fn wait_idle(&self) {}
    fn create_heap(&self, _kind: MemoryKind, _pool: MemoryPool, _size: u64, _allow_textures: bool) -> BackendResult<HeapId> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_heap(&self, _heap: HeapId) {}
    fn create_buffer(&self, kind: MemoryKind, _pool: MemoryPool, size: u64, _uav: bool, _accel_struct: bool) -> BackendResult<BufferId> {
        let id = BufferId::from_parts(self.id(), 1);
        let at = if kind == MemoryKind::Card { 0 } else { Box::leak(vec![0u8; size as usize].into_boxed_slice()).as_mut_ptr() as usize };
        self.mapped.lock().unwrap().insert(id, at);
        Ok(id)
    }
    fn create_placed_buffer(&self, _heap: HeapId, _offset: u64, _size: u64, _uav: bool) -> BackendResult<BufferId> { Err(BackendError::Unsupported("mock".into())) }
    fn create_reserved_buffer(&self, _size: u64, _initial_state: u32) -> BackendResult<BufferId> { Err(BackendError::Unsupported("mock".into())) }
    fn create_fixed(&self, at: *mut u8, len: u64, _kind: MemoryKind) -> BackendResult<ImportedRange> { Ok(ImportedRange { buffer: BufferId::from_parts(self.id(), 1), gpu_va: at as u64, len }) }
    fn release_fixed(&self, _buffer: BufferId) {}
    fn destroy_buffer(&self, buffer: BufferId) { self.stage.destroyed(format!("{buffer:?}")) }
    fn buffer_gpu_address(&self, buffer: BufferId) -> u64 { u64::from(buffer.index()) << 32 }
    fn buffer_mapped_ptr(&self, buffer: BufferId) -> Option<*mut u8> {
        self.mapped.lock().unwrap().get(&buffer).filter(|at| **at != 0).map(|at| *at as *mut u8)
    }
    fn buffer_desc(&self, _buffer: BufferId) -> ResourceDesc { ResourceDesc::default() }
    fn queue_bind_sparse(&self, _queue: QueueKind, _ops: &[SparseBindOp], _wait_fence: Option<(FenceHandle, u64)>, _signal_fence: Option<(FenceHandle, u64)>) -> BackendResult<()> { Ok(()) }
    fn create_image(&self, pool: MemoryPool, desc: &ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<ClearValue>) -> BackendResult<ImageId> {
        if pool == MemoryPool::FrameGen && self.stage.no_memory_for() == Some(desc.format.0) {
            return Err(BackendError::OutOfMemory("a picture".into()));
        }
        let id = ImageId::from_parts(self.id(), 1);
        self.images.lock().unwrap().insert(id, *desc);
        Ok(id)
    }
    fn create_placed_image(&self, _heap: HeapId, _offset: u64, _desc: &ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<ClearValue>) -> BackendResult<ImageId> { Err(BackendError::Unsupported("mock".into())) }
    fn alloc_streamed_image(&self, desc: &ResourceDesc, _initial_state: u32, _may_grow: bool) -> BackendResult<(ImageId, StreamedAllocInfo)> {
        let id = ImageId::from_parts(self.id(), 1);
        self.images.lock().unwrap().insert(id, *desc);
        Ok((id, StreamedAllocInfo { bytes: 65_536, how: 0, saved: 0 }))
    }
    fn streamed_allocator_stats(&self) -> Option<StreamedStats> { None }
    fn destroy_image(&self, image: ImageId) { self.stage.destroyed(format!("{image:?}")) }
    fn image_desc(&self, image: ImageId) -> ResourceDesc { self.images.lock().unwrap()[&image] }
    fn resource_allocation_info(&self, _desc: &ResourceDesc) -> (u64, u64) { (0, 0) }
    fn alias_requirements(&self, _desc: &ResourceDesc, _castable_formats: &[DxgiFormat]) -> Option<(u64, u64, u32)> { None }
    fn copyable_footprints(&self, _desc: &ResourceDesc, _first_sub: u32, _num_subs: u32, _base_offset: u64, _out: &mut [PlacedSubresourceFootprint]) -> u64 { 0 }
    fn create_descriptor_heap(&self, _kind: DescHeapKind, _count: u32) -> BackendResult<(DescHeapHandle, DescHeapInfo)> { Err(BackendError::Unsupported("mock".into())) }
    fn clear_final_slots(&self, _slots: &[u32]) {}
    fn destroy_descriptor_heap(&self, _heap: DescHeapHandle) {}
    fn write_cbv(&self, _heap: DescHeapHandle, _slot: u32, _desc: &CbvDesc) {}
    fn write_srv_buffer(&self, _heap: DescHeapHandle, _slot: u32, _buffer: BufferId, _desc: &BufferSrvDesc) {}
    fn write_srv_image(&self, _heap: DescHeapHandle, _slot: u32, _image: ImageId, _desc: &ImageSrvDesc) {}
    fn write_srv_image_checked(&self, _heap: DescHeapHandle, _slot: u32, _image: ImageId, _desc: &ImageSrvDesc) -> ViewWrite { ViewWrite::Written }
    fn write_srv_accel_struct(&self, _heap: DescHeapHandle, _slot: u32, _tlas_gpu_va: u64) -> bool { false }
    fn write_uav_buffer(&self, _heap: DescHeapHandle, _slot: u32, _buffer: BufferId, _desc: &BufferUavDesc) {}
    fn write_uav_image(&self, _heap: DescHeapHandle, _slot: u32, _image: ImageId, _desc: &ImageUavDesc) {}
    fn write_null_srv(&self, _heap: DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {}
    fn write_null_uav(&self, _heap: DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {}
    fn write_sampler(&self, _heap: DescHeapHandle, _slot: u32, _desc: &SamplerDesc) {}
    fn create_graphics_pipeline(&self, _desc: &GraphicsPipelineDesc) -> BackendResult<PipelineId> { Err(BackendError::Unsupported("mock".into())) }
    fn create_compute_pipeline(&self, _desc: &ComputePipelineDesc) -> BackendResult<PipelineId> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_pipeline(&self, _pipeline: PipelineId) {}
    fn pipeline_cache_set_dir(&self, _dir: &std::path::Path) {}
    fn pipeline_cache_flush(&self) {}
    fn shutdown(&self) {}
    fn create_command_signature(&self, _kind: IndirectKind, _byte_stride: u32) -> BackendResult<CmdSigHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_command_signature(&self, _sig: CmdSigHandle) {}
    fn create_cmd_list(&self, _queue: QueueKind, _initially_open: bool) -> BackendResult<CmdListHandle> { self.stage.has_lists()?; Ok(CmdListHandle::from_parts(self.other(), 1)) }
    fn open_cmd_list(&self, _cmd: CmdListHandle) -> BackendResult<()> { Ok(()) }
    fn close_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
        self.log(cmd, "close", &());
        Ok(())
    }
    fn cmd_fault(&self, cmd: CmdListHandle) -> Option<CmdFault> { self.stage.poisoned(cmd).then_some(CmdFault::MissingImage) }
    fn discard_cmd_list(&self, _cmd: CmdListHandle) {}
    fn destroy_cmd_list(&self, cmd: CmdListHandle) { self.stage.destroyed(format!("list {}", cmd.index())) }
    fn create_helper_cmd_list(&self, _queue: QueueKind) -> BackendResult<CmdListHandle> { Ok(CmdListHandle::from_parts(self.other(), 1)) }
    fn open_helper_cmd_list(&self, _cmd: CmdListHandle) -> BackendResult<()> { Ok(()) }
    fn create_fence(&self, _initial_value: u64) -> BackendResult<FenceHandle> { Ok(FenceHandle::from_parts(self.other(), 1)) }
    fn destroy_fence(&self, fence: FenceHandle) { self.stage.destroyed(format!("fence {}", fence.index())) }
    fn fence_completed_value(&self, _fence: FenceHandle) -> u64 { self.done.load(Ordering::Acquire) }
    fn fence_wait_cpu(&self, _fence: FenceHandle, value: u64, _timeout_ns: u64) -> BackendResult<bool> {
        self.waited.lock().unwrap().push(std::thread::current().name().unwrap_or_default().to_owned());
        Ok(self.done.load(Ordering::Acquire) >= value)
    }
    fn queue_submit(&self, _queue: QueueKind, lists: &[CmdListHandle], _waits: &[(FenceHandle, u64)], _signals: &[(FenceHandle, u64)]) -> BackendResult<()> { self.stage.submit(lists) }
    fn queue_signal(&self, _queue: QueueKind, _fence: FenceHandle, _value: u64) -> BackendResult<()> { Ok(()) }
    fn queue_wait(&self, _queue: QueueKind, _fence: FenceHandle, _value: u64) -> BackendResult<()> { Ok(()) }
    fn queue_clock(&self, _queue: QueueKind) -> Option<(u64, u64)> { None }
    fn submitted_values(&self) -> [u64; 3] { [self.stage.serials()[0], 0, 0] }
    fn completed_values(&self) -> [u64; 3] { [self.stage.serials()[1], 0, 0] }
    fn cmd_barrier(&self, cmd: CmdListHandle, globals: &[GlobalBarrier], textures: &[TextureBarrier], buffers: &[BufferBarrier]) { self.log(cmd, "barrier", &(globals, textures, buffers)) }
    fn cmd_legacy_barriers(&self, cmd: CmdListHandle, barriers: &[LegacyBarrier]) { self.log(cmd, "legacy_barriers", &(barriers,)) }
    fn cmd_set_render_targets(&self, cmd: CmdListHandle, color: &[(ImageId, RtvDesc)], depth: Option<(ImageId, DsvDesc)>) { self.log(cmd, "set_render_targets", &(color, depth)) }
    fn cmd_clear_rtv(&self, cmd: CmdListHandle, image: ImageId, desc: &RtvDesc, rgba: [f32; 4], rects: &[Rect]) { self.log(cmd, "clear_rtv", &(image, desc, rgba, rects)) }
    fn cmd_clear_dsv(&self, cmd: CmdListHandle, image: ImageId, desc: &DsvDesc, flags: u32, depth: f32, stencil: u8, rects: &[Rect]) { self.log(cmd, "clear_dsv", &(image, desc, flags, depth, stencil, rects)) }
    fn cmd_set_viewports(&self, cmd: CmdListHandle, viewports: &[Viewport]) { self.log(cmd, "set_viewports", &(viewports,)) }
    fn cmd_set_scissors(&self, cmd: CmdListHandle, rects: &[Rect]) { self.log(cmd, "set_scissors", &(rects,)) }
    fn cmd_set_blend_factor(&self, cmd: CmdListHandle, factor: [f32; 4]) { self.log(cmd, "set_blend_factor", &(factor,)) }
    fn cmd_set_stencil_ref(&self, cmd: CmdListHandle, reference: u32) {
        assert_ne!(reference, BREAKS, "a command that breaks");
        if reference == SLOW {
            std::thread::sleep(SLOW_FOR);
        }
        self.log(cmd, "set_stencil_ref", &(reference,));
    }
    fn cmd_set_depth_bounds(&self, cmd: CmdListHandle, min: f32, max: f32) { self.log(cmd, "set_depth_bounds", &(min, max)) }
    fn cmd_set_primitive_topology(&self, cmd: CmdListHandle, topology: u32) { self.log(cmd, "set_primitive_topology", &(topology,)) }
    fn cmd_set_pipeline(&self, cmd: CmdListHandle, pipeline: PipelineId) { self.log(cmd, "set_pipeline", &(pipeline,)) }
    fn cmd_set_descriptor_heaps(&self, cmd: CmdListHandle, view_heap: Option<DescHeapHandle>, sampler_heap: Option<DescHeapHandle>) { self.log(cmd, "set_descriptor_heaps", &(view_heap, sampler_heap)) }
    fn cmd_set_root_constants(&self, cmd: CmdListHandle, compute: bool, param_idx: u32, values: &[u32], dest_offset: u32) { self.log(cmd, "set_root_constants", &(compute, param_idx, values, dest_offset)) }
    fn cmd_set_vertex_buffers(&self, cmd: CmdListHandle, start_slot: u32, views: &[VertexBufferView]) { self.log(cmd, "set_vertex_buffers", &(start_slot, views)) }
    fn cmd_set_index_buffer(&self, cmd: CmdListHandle, view: Option<IndexBufferView>) { self.log(cmd, "set_index_buffer", &(view,)) }
    fn cmd_draw_instanced(&self, cmd: CmdListHandle, vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32) -> bool { self.log(cmd, "draw_instanced", &(vertex_count, instance_count, start_vertex, start_instance)); true }
    fn cmd_draw_indexed_instanced(&self, cmd: CmdListHandle, index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32, start_instance: u32) -> bool { self.log(cmd, "draw_indexed_instanced", &(index_count, instance_count, start_index, base_vertex, start_instance)); true }
    fn cmd_dispatch(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) { self.log(cmd, "dispatch", &(x, y, z)) }
    fn cmd_dispatch_mesh(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) -> bool { self.log(cmd, "dispatch_mesh", &(x, y, z)); true }
    fn cmd_execute_indirect(&self, cmd: CmdListHandle, sig: CmdSigHandle, max_count: u32, arg_buf: BufferId, arg_offset: u64, count_buf: Option<(BufferId, u64)>) { self.log(cmd, "execute_indirect", &(sig, max_count, arg_buf, arg_offset, count_buf)) }
    fn cmd_copy_buffer_region(&self, cmd: CmdListHandle, dst: BufferId, dst_offset: u64, src: BufferId, src_offset: u64, bytes: u64) { self.log(cmd, "copy_buffer_region", &(dst, dst_offset, src, src_offset, bytes)) }
    fn cmd_copy_image_whole(&self, cmd: CmdListHandle, dst: ImageId, src: ImageId) { self.log(cmd, "copy_image_whole", &(dst, src)) }
    fn cmd_copy_buffer_whole(&self, cmd: CmdListHandle, dst: BufferId, src: BufferId) { self.log(cmd, "copy_buffer_whole", &(dst, src)) }
    fn cmd_copy_texture_region(&self, cmd: CmdListHandle, dst: &TextureCopyLocation, xyz: [u32; 3], src: &TextureCopyLocation, src_box: Option<Box3d>) { self.log(cmd, "copy_texture_region", &(dst, xyz, src, src_box)) }
    fn cmd_copy_texture_region_host(&self, cmd: CmdListHandle, dst: &TextureCopyLocation, xyz: [u32; 3], src: &TextureCopyLocation, src_box: Option<Box3d>) { self.log(cmd, "copy_texture_region_host", &(dst, xyz, src, src_box)) }
    fn cmd_resolve_subresource(&self, cmd: CmdListHandle, dst: ImageId, dst_sub: u32, src: ImageId, src_sub: u32, format: DxgiFormat) { self.log(cmd, "resolve_subresource", &(dst, dst_sub, src, src_sub, format)) }
    fn cmd_write_buffer_immediate(&self, cmd: CmdListHandle, buffer: BufferId, offset: u64, value: u32, bottom_of_pipe: bool) { self.log(cmd, "write_buffer_immediate", &(buffer, offset, value, bottom_of_pipe)) }
    fn create_query_pool(&self, _kind: QueryKind, _count: u32) -> BackendResult<QueryPoolHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_query_pool(&self, _pool: QueryPoolHandle) {}
    fn cmd_begin_query(&self, cmd: CmdListHandle, pool: QueryPoolHandle, kind: QueryKind, index: u32) { self.log(cmd, "begin_query", &(pool, kind, index)) }
    fn cmd_end_query(&self, cmd: CmdListHandle, pool: QueryPoolHandle, kind: QueryKind, index: u32) { self.log(cmd, "end_query", &(pool, kind, index)) }
    fn cmd_write_timestamp(&self, cmd: CmdListHandle, pool: QueryPoolHandle, index: u32) { self.log(cmd, "write_timestamp", &(pool, index)) }
    fn cmd_resolve_query_data(&self, cmd: CmdListHandle, pool: QueryPoolHandle, kind: QueryKind, start: u32, count: u32, dst: BufferId, dst_offset: u64) { self.log(cmd, "resolve_query_data", &(pool, kind, start, count, dst, dst_offset)) }
    fn cmd_sum_counts(&self, cmd: CmdListHandle, _dst: BufferId, _sums: &[CountSum], _pieces: &[CountPiece]) -> bool { self.log(cmd, "sum_counts", &()); true }
    fn query_refusals(&self) -> QueryRefusals { QueryRefusals::default() }
    fn cmd_begin_event(&self, cmd: CmdListHandle, name: &str) { self.log(cmd, "begin_event", &(name,)) }
    fn cmd_end_event(&self, cmd: CmdListHandle) { self.log(cmd, "end_event", &()) }
    fn cmd_set_marker(&self, cmd: CmdListHandle, name: &str) { self.log(cmd, "set_marker", &(name,)) }
    fn cmd_clamp_indirect(&self, cmd: CmdListHandle, _params: &IndirectClampParams, _src_args_va: u64, _count_va: u64, _dst_args_va: u64, _budget_va: u64) { self.log(cmd, "clamp_indirect", &()) }
    fn cmd_retile(&self, cmd: CmdListHandle, _desc: &RetilePassDesc) -> BackendResult<()> { self.log(cmd, "retile", &()); Ok(()) }
    fn cmd_card_compare(&self, cmd: CmdListHandle, _desc: &CardComparePassDesc) { self.log(cmd, "card_compare", &()) }
    fn cmd_card_fetch(&self, cmd: CmdListHandle, _desc: &CardFetchPassDesc) { self.log(cmd, "card_fetch", &()) }
    fn cmd_draw_depth_plane(&self, cmd: CmdListHandle, twin: ImageId, depth: ImageId, depth_format: DxgiFormat, sixteen_bit_steps: bool) { self.log(cmd, "draw_depth_plane", &(twin, depth, depth_format, sixteen_bit_steps)) }
    fn cmd_present_plane(&self, cmd: CmdListHandle, back: ImageId, back_size: [u32; 2], back_format: DxgiFormat, src: ImageId, src_format: DxgiFormat, blend: bool, exposure_mul: f32, paper_white_nits: f32, flags: u32) { self.stage.drew(flags); self.log(cmd, "present_plane", &(back, back_size, back_format, src_format, blend, exposure_mul, paper_white_nits, flags, src)) }
    fn cmd_nis_sharpen(&self, cmd: CmdListHandle, _src: ImageId, _dst: ImageId, _format: DxgiFormat, _config_words: &[u32; 28], _width: u32, _height: u32, _hdr: bool) -> BackendResult<()> { self.log(cmd, "nis_sharpen", &()); Ok(()) }
    fn cmd_rt_decode_indices(&self, cmd: CmdListHandle, triangles: u32, swap: bool, bias: u32, src_va: u64, dst_va: u64) { self.log(cmd, "rt_decode_indices", &(triangles, swap, bias, src_va, dst_va)) }
    fn cmd_rt_decode_positions(&self, cmd: CmdListHandle, vertices: u32, stride: u32, header_va: u64, src_va: u64, dst_va: u64) { self.log(cmd, "rt_decode_positions", &(vertices, stride, header_va, src_va, dst_va)) }
    fn cmd_rt_build_instances(&self, cmd: CmdListHandle, _params: &RtInstancesPassDesc) { self.log(cmd, "rt_build_instances", &()) }
    fn cmd_rt_copy_triangles(&self, cmd: CmdListHandle, _params: &RtTrianglesPassDesc) { self.log(cmd, "rt_copy_triangles", &()) }
    fn cmd_rt_copy_pool(&self, cmd: CmdListHandle, dst_offset: u32, src_offset: u32, dwords: u32, pool_va: u64) { self.log(cmd, "rt_copy_pool", &(dst_offset, src_offset, dwords, pool_va)) }
    fn rt_prebuild_info(&self, _inputs: &AccelStructInputs, _flags: u32) -> BackendResult<AccelStructPrebuildInfo> { Err(BackendError::Unsupported("mock".into())) }
    fn create_accel_struct(&self, _level: AccelStructLevel, _buffer: BufferId, _offset: u64, _size: u64) -> BackendResult<AccelStructHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_accel_struct(&self, _accel: AccelStructHandle) {}
    fn accel_struct_gpu_address(&self, _accel: AccelStructHandle) -> u64 { 0 }
    fn cmd_build_accel_struct(&self, cmd: CmdListHandle, _dst: AccelStructHandle, _src: Option<AccelStructHandle>, _inputs: &AccelStructInputs, _flags: u32, _scratch_va: u64, _postbuild: Option<(BufferId, u64)>) { self.log(cmd, "build_accel_struct", &()) }
    fn cmd_copy_accel_struct(&self, cmd: CmdListHandle, dst: AccelStructHandle, src: AccelStructHandle, mode: AccelStructCopyMode) { self.log(cmd, "copy_accel_struct", &(dst, src, mode)) }
    fn cmd_emit_accel_struct_postbuild_info(&self, cmd: CmdListHandle, accel: AccelStructHandle, kind: RtPostbuildInfoKind, dst: BufferId, dst_offset: u64) { self.log(cmd, "emit_accel_struct_postbuild_info", &(accel, kind, dst, dst_offset)) }
    fn cmd_build_accel_structs(&self, cmd: CmdListHandle, _builds: &[AccelStructBuild<'_>]) { self.log(cmd, "build_accel_structs", &()) }
    fn cmd_write_accel_struct_compacted_sizes(&self, cmd: CmdListHandle, accels: &[AccelStructHandle], dst: BufferId, dst_offset: u64) { self.log(cmd, "write_accel_struct_compacted_sizes", &(accels, dst, dst_offset)) }
    fn hdr_display_info(&self) -> Option<[f32; 3]> { std::env::var_os("VSV_HDR").map(|_| [0.0, 1000.0, 1000.0]) }
    fn create_swapchain(&self, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> BackendResult<SwapchainHandle> { self.stage.create() }
    fn resize_swapchain(&self, _swapchain: SwapchainHandle, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> BackendResult<()> { self.stage.resize() }
    fn destroy_swapchain(&self, _swapchain: SwapchainHandle) {}
    fn swapchain_wish_images(&self, images: u32) -> BackendResult<()> { self.stage.wish(images) }
    fn swapchain_acquire_next(&self, _swapchain: SwapchainHandle) -> BackendResult<(u32, ImageId)> { self.stage.acquire() }
    fn swapchain_bind_writer(&self, _swapchain: SwapchainHandle, token: u32, cmd: CmdListHandle) -> BackendResult<()> { self.stage.bind(token, cmd) }
    fn swapchain_present(&self, _swapchain: SwapchainHandle, token: u32, _tearing: bool, _frame_id: u64) -> BackendResult<PresentStatus> { self.stage.present(token) }
    fn swapchain_present_counted(&self, _swapchain: SwapchainHandle, token: u32, _frame_id: u64, shows: Shows) -> BackendResult<PresentStatus> { self.stage.present_counted(token, shows) }
    fn swapchain_answers(&self) -> PresentAnswers { self.stage.answers() }
    fn swapchain_is_hdr10(&self, _swapchain: SwapchainHandle) -> bool { self.stage.is_hdr10() }
    fn swapchain_client_size(&self, _swapchain: SwapchainHandle) -> Option<[u32; 2]> { None }
    fn swapchain_dpi(&self, _swapchain: SwapchainHandle) -> Option<(u32, u32)> { None }
    fn swapchain_toggle_fullscreen(&self, _swapchain: SwapchainHandle) {}
    fn upscaler_prepare(&self) -> UpscalerCaps { UpscalerCaps::default() }
    fn upscaler_create(&self, _cmd: CmdListHandle, _desc: &UpscalerCreateDesc) -> BackendResult<UpscalerHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn upscaler_evaluate(&self, _cmd: CmdListHandle, _handle: UpscalerHandle, _eval: &UpscalerEvalDesc) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
    fn upscaler_destroy(&self, _handle: UpscalerHandle) {}
    fn framegen_caps(&self) -> FrameGenCaps { FrameGenCaps { dlss_max_generated: 1, ..FrameGenCaps::default() } }
    fn framegen_create(&self, cmd: CmdListHandle, desc: &FrameGenCreateDesc) -> BackendResult<FrameGenHandle> { self.stage.makes(cmd, desc) }
    fn framegen_evaluate(&self, cmd: CmdListHandle, _handle: FrameGenHandle, eval: &FrameGenEvalDesc) -> BackendResult<()> { self.stage.generates(cmd, eval) }
    fn framegen_destroy(&self, handle: FrameGenHandle) { self.stage.destroyed(format!("feature {}", handle.index())) }
    fn reflex_set_sleep_mode(&self, _swapchain: Option<SwapchainHandle>, _low_latency: bool, _boost: bool, _min_interval_us: u32) -> bool { false }
    fn reflex_sleep(&self, _swapchain: Option<SwapchainHandle>, _frame_id: u64) -> bool { false }
    fn reflex_set_marker(&self, _swapchain: Option<SwapchainHandle>, _frame_id: u64, _kind: LatencyMarkerKind) -> bool { false }
}

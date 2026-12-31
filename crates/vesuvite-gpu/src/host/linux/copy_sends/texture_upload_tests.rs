//! `Host::texture_drain` and `Host::mips_send` recording 3D texture uploads, fed by the real event and mip-handle paths on a recording backend.

use std::collections::HashMap;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use vesuvite_gpu_abi::*;

use crate::descriptor::View;
use crate::host::Host;
use crate::host::linux::ring::STAGED_GFX;
use crate::texevents::{Drained, Hosted};

/// A test of a child module in a process of its own ([`isolated`]).
macro_rules! alone {
    ($name:ident, |$sim:ident, $host:ident| $body:block) => {
        #[test]
        fn $name() {
            let module = module_path!().rsplit("::").next().expect("a module");
            if let Some(($sim, $host)) = isolated(&format!("{module}::{}", stringify!($name))) {
                let _ = $sim;
                $body
            }
        }
    };
}

mod answers;
mod feed_lines;
mod filled;
mod linked;
mod lost_slots;
mod silent_places;
mod view_patches;

/// A backend call that records, closes, drops or submits a command list, in the order made.
#[derive(Clone, Debug, PartialEq)]
enum Call {
    Open(CmdListHandle),
    HelperRefused,
    Barrier { cmd: CmdListHandle, globals: Vec<GlobalBarrier>, textures: Vec<TextureBarrier>, buffers: Vec<BufferBarrier> },
    Legacy(CmdListHandle, Vec<LegacyBarrier>),
    Copy { cmd: CmdListHandle, host: bool, dst: TextureCopyLocation, xyz: [u32; 3], src: TextureCopyLocation, src_box: Option<Box3d> },
    CopyBuffer { cmd: CmdListHandle, dst: BufferId, src: BufferId, regions: Vec<CopyBufferRegion> },
    Retile { cmd: CmdListHandle, size: [u32; 3], dst_va: u64 },
    Close(CmdListHandle),
    Discard(CmdListHandle),
    Destroy(CmdListHandle),
    Submit(QueueKind, Vec<CmdListHandle>),
    Other(&'static str),
}

struct State {
    calls: Mutex<Vec<Call>>,
    next: AtomicU32,
    buffers: Mutex<HashMap<BufferId, (MemoryKind, usize)>>,
    images: Mutex<HashMap<ImageId, ResourceDesc>>,
    refuse_helpers: AtomicBool,
    fail_close: AtomicBool,
    poisoned: AtomicBool,
    refuse_submits: AtomicBool,
    /// Images no copy into is recorded for, and the lists that tried one since they were opened.
    refused_images: Mutex<std::collections::HashSet<ImageId>>,
    faulted: Mutex<std::collections::HashSet<CmdListHandle>>,
    refuse_retile: AtomicBool,
    refuse_uploads: AtomicBool,
    /// [`MemoryKind::UploadCard`], which arenas of upload memory are made of.
    refuse_card_uploads: AtomicBool,
    /// Images besides the streamed ones, castable ones and direct stencil copies among them.
    objects: AtomicBool,
    /// The last image view written to each slot, with its description as text.
    views: Mutex<HashMap<u32, (ImageId, String)>>,
    /// The title's graphics heap, with upload memory the CPU can reach and a final set 0.
    heap: std::sync::OnceLock<GraphicsHeap>,
    /// The card is done with a submission at once; else with none ever.
    finishes: AtomicBool,
    /// A final set was asked for.
    final_set: AtomicBool,
    /// The highest value a submission signalled, by fence.
    signalled: Mutex<HashMap<FenceHandle, u64>>,
}

#[derive(Clone, Copy)]
struct Sim(&'static State);

impl Deref for Sim {
    type Target = State;
    fn deref(&self) -> &State {
        self.0
    }
}

impl Sim {
    fn new() -> Self {
        Self(Box::leak(Box::new(State {
            calls: Mutex::new(Vec::new()),
            next: AtomicU32::new(1),
            buffers: Mutex::new(HashMap::new()),
            images: Mutex::new(HashMap::new()),
            refuse_helpers: AtomicBool::new(false),
            fail_close: AtomicBool::new(false),
            poisoned: AtomicBool::new(false),
            refuse_submits: AtomicBool::new(false),
            refused_images: Mutex::default(),
            faulted: Mutex::default(),
            refuse_retile: AtomicBool::new(false),
            refuse_uploads: AtomicBool::new(false),
            refuse_card_uploads: AtomicBool::new(false),
            objects: AtomicBool::new(false),
            views: Mutex::default(),
            heap: std::sync::OnceLock::new(),
            finishes: AtomicBool::new(false),
            final_set: AtomicBool::new(false),
            signalled: Mutex::default(),
        })))
    }

    fn id(&self) -> u32 {
        self.next.fetch_add(1, Ordering::Relaxed)
    }

    fn call(&self, call: Call) {
        self.calls.lock().unwrap().push(call);
    }

    /// A recording call no texture upload makes: it shows up in the sequence and fails its comparison.
    fn other(&self, name: &'static str) {
        self.call(Call::Other(name));
    }

    fn take_calls(&self) -> Vec<Call> {
        std::mem::take(&mut *self.calls.lock().unwrap())
    }

    fn kind(&self, buffer: BufferId) -> MemoryKind {
        self.buffers.lock().unwrap()[&buffer].0
    }

    fn open(&self, cmd: CmdListHandle) -> BackendResult<CmdListHandle> {
        if self.refuse_helpers.load(Ordering::Relaxed) {
            self.call(Call::HelperRefused);
            return Err(BackendError::Other("injected helper list failure".into()));
        }
        self.faulted.lock().unwrap().remove(&cmd);
        self.call(Call::Open(cmd));
        Ok(cmd)
    }
}

impl HostBackend for Sim {
    fn capabilities(&self) -> DeviceCapabilities {
        let objects = self.objects.load(Ordering::Relaxed);
        DeviceCapabilities { relaxed_format_casting: objects, has_maintenance8: objects, ..DeviceCapabilities::default() }
    }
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
        let refused = match kind {
            MemoryKind::Upload => &self.refuse_uploads,
            _ => &self.refuse_card_uploads,
        };
        if matches!(kind, MemoryKind::Upload | MemoryKind::UploadCard) && refused.load(Ordering::Relaxed) {
            return Err(BackendError::Other("injected upload memory failure".into()));
        }
        let id = BufferId::from_parts(self.id(), 1);
        let mapped = kind == MemoryKind::Upload || kind == MemoryKind::UploadCard && self.heap.get().is_some();
        let at = if mapped { Box::leak(vec![0u8; size as usize].into_boxed_slice()).as_mut_ptr() as usize } else { 0 };
        self.buffers.lock().unwrap().insert(id, (kind, at));
        Ok(id)
    }
    fn create_placed_buffer(&self, _heap: HeapId, _offset: u64, _size: u64, _uav: bool) -> BackendResult<BufferId> { Err(BackendError::Unsupported("mock".into())) }
    fn create_reserved_buffer(&self, _size: u64, _initial_state: u32) -> BackendResult<BufferId> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_buffer(&self, _buffer: BufferId) {}
    fn buffer_gpu_address(&self, buffer: BufferId) -> u64 { u64::from(buffer.index()) << 32 }
    fn buffer_mapped_ptr(&self, buffer: BufferId) -> Option<*mut u8> {
        self.buffers.lock().unwrap().get(&buffer).filter(|b| b.1 != 0).map(|b| b.1 as *mut u8)
    }
    fn buffer_desc(&self, _buffer: BufferId) -> ResourceDesc { ResourceDesc { width: 4 << 20, ..ResourceDesc::default() } }
    fn queue_bind_sparse(&self, _queue: QueueKind, _ops: &[SparseBindOp], _wait_fence: Option<(FenceHandle, u64)>, _signal_fence: Option<(FenceHandle, u64)>) -> BackendResult<()> { Ok(()) }
    fn create_image(&self, _pool: MemoryPool, desc: &ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<ClearValue>) -> BackendResult<ImageId> {
        if !self.objects.load(Ordering::Relaxed) {
            return Err(BackendError::Unsupported("mock".into()));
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
    fn destroy_image(&self, _image: ImageId) {}
    fn image_desc(&self, image: ImageId) -> ResourceDesc { self.images.lock().unwrap()[&image] }
    fn resource_allocation_info(&self, _desc: &ResourceDesc) -> (u64, u64) { (0, 0) }
    fn alias_requirements(&self, _desc: &ResourceDesc, _castable_formats: &[DxgiFormat]) -> Option<(u64, u64, u32)> { None }
    /// The footprints the layer itself answers the title with; the bytes run to the last row's full pitch, as the Vulkan backend counts them.
    fn copyable_footprints(&self, desc: &ResourceDesc, first_sub: u32, num_subs: u32, base_offset: u64, out: &mut [PlacedSubresourceFootprint]) -> u64 {
        assert_eq!(out.len(), num_subs as usize);
        let mut rows = vec![0u32; out.len()];
        crate::resource::copyable_footprints(
            std::ptr::null(),
            std::ptr::from_ref(desc).cast(),
            first_sub,
            num_subs,
            base_offset,
            out.as_mut_ptr().cast(),
            rows.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        let (last, rows) = (out.last().expect("a subresource"), rows.last().expect("a subresource"));
        last.offset + u64::from(last.footprint.row_pitch) * u64::from(*rows) * u64::from(last.footprint.depth) - base_offset
    }
    fn graphics_heap(&self) -> Option<GraphicsHeap> { self.heap.get().copied() }
    fn create_final_set(&self, slots: u32) -> BackendResult<FinalSetInfo> {
        self.final_set.store(true, Ordering::Relaxed);
        self.heap.get().map(|_| FinalSetInfo { heap: DescHeapHandle::from_parts(0x5A05, 1), slots, nulls_freed: false }).ok_or_else(|| BackendError::Unsupported("mock".into()))
    }
    fn create_descriptor_heap(&self, _kind: DescHeapKind, _count: u32) -> BackendResult<(DescHeapHandle, DescHeapInfo)> { Err(BackendError::Unsupported("mock".into())) }
    fn clear_final_slots(&self, _slots: &[u32]) {}
    fn destroy_descriptor_heap(&self, _heap: DescHeapHandle) {}
    fn write_cbv(&self, _heap: DescHeapHandle, _slot: u32, _desc: &CbvDesc) {}
    fn write_srv_buffer(&self, _heap: DescHeapHandle, _slot: u32, _buffer: BufferId, _desc: &BufferSrvDesc) {}
    fn write_srv_image(&self, _heap: DescHeapHandle, _slot: u32, _image: ImageId, _desc: &ImageSrvDesc) {}
    fn write_srv_buffer_checked(&self, _heap: DescHeapHandle, _slot: u32, _buffer: BufferId, _desc: &BufferSrvDesc) -> ViewWrite { ViewWrite::Written }
    fn write_srv_image_checked(&self, _heap: DescHeapHandle, slot: u32, image: ImageId, desc: &ImageSrvDesc) -> ViewWrite {
        self.views.lock().unwrap().insert(slot, (image, format!("{desc:?}")));
        ViewWrite::Written
    }
    fn write_uav_image_checked(&self, _heap: DescHeapHandle, slot: u32, image: ImageId, desc: &ImageUavDesc) -> ViewWrite {
        self.views.lock().unwrap().insert(slot, (image, format!("{desc:?}")));
        ViewWrite::Written
    }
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
    fn create_cmd_list(&self, _queue: QueueKind, _initially_open: bool) -> BackendResult<CmdListHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn open_cmd_list(&self, _cmd: CmdListHandle) -> BackendResult<()> { Ok(()) }
    fn close_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
        self.call(Call::Close(cmd));
        if self.fail_close.load(Ordering::Relaxed) { Err(BackendError::Other("injected close failure".into())) } else { Ok(()) }
    }
    fn cmd_fault(&self, cmd: CmdListHandle) -> Option<CmdFault> {
        (self.poisoned.load(Ordering::Relaxed) || self.faulted.lock().unwrap().contains(&cmd)).then_some(CmdFault::CopyGeometry)
    }
    fn discard_cmd_list(&self, cmd: CmdListHandle) { self.call(Call::Discard(cmd)) }
    fn destroy_cmd_list(&self, cmd: CmdListHandle) { self.call(Call::Destroy(cmd)) }
    fn create_helper_cmd_list(&self, _queue: QueueKind) -> BackendResult<CmdListHandle> { self.open(CmdListHandle::from_parts(self.id(), 1)) }
    fn open_helper_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> { self.open(cmd).map(|_| ()) }
    fn create_fence(&self, _initial_value: u64) -> BackendResult<FenceHandle> { Ok(FenceHandle::from_parts(self.id(), 1)) }
    fn destroy_fence(&self, _fence: FenceHandle) {}
    fn fence_completed_value(&self, fence: FenceHandle) -> u64 {
        if self.finishes.load(Ordering::Relaxed) { self.signalled.lock().unwrap().get(&fence).copied().unwrap_or(0) } else { 0 }
    }
    fn fence_wait_cpu(&self, fence: FenceHandle, value: u64, _timeout_ns: u64) -> BackendResult<bool> { Ok(self.fence_completed_value(fence) >= value) }
    fn queue_submit(&self, queue: QueueKind, lists: &[CmdListHandle], _waits: &[(FenceHandle, u64)], signals: &[(FenceHandle, u64)]) -> BackendResult<()> {
        if self.refuse_submits.load(Ordering::Relaxed) {
            return Err(BackendError::Other("injected submit failure".into()));
        }
        signals.iter().for_each(|&(fence, value)| {
            let _ = self.queue_signal(queue, fence, value);
        });
        self.call(Call::Submit(queue, lists.to_vec()));
        Ok(())
    }
    fn queue_signal(&self, _queue: QueueKind, fence: FenceHandle, value: u64) -> BackendResult<()> {
        let mut signalled = self.signalled.lock().unwrap();
        let highest = signalled.entry(fence).or_default();
        *highest = value.max(*highest);
        Ok(())
    }
    fn queue_wait(&self, _queue: QueueKind, _fence: FenceHandle, _value: u64) -> BackendResult<()> { Ok(()) }
    fn queue_clock(&self, _queue: QueueKind) -> Option<(u64, u64)> { None }
    fn submitted_values(&self) -> [u64; 3] { [0; 3] }
    fn completed_values(&self) -> [u64; 3] { [0; 3] }
    fn cmd_barrier(&self, cmd: CmdListHandle, globals: &[GlobalBarrier], textures: &[TextureBarrier], buffers: &[BufferBarrier]) {
        self.call(Call::Barrier { cmd, globals: globals.to_vec(), textures: textures.to_vec(), buffers: buffers.to_vec() });
    }
    fn cmd_legacy_barriers(&self, cmd: CmdListHandle, barriers: &[LegacyBarrier]) { self.call(Call::Legacy(cmd, barriers.to_vec())) }
    fn cmd_set_render_targets(&self, _cmd: CmdListHandle, _color: &[(ImageId, RtvDesc)], _depth: Option<(ImageId, DsvDesc)>) { self.other("cmd_set_render_targets") }
    fn cmd_clear_rtv(&self, _cmd: CmdListHandle, _image: ImageId, _desc: &RtvDesc, _rgba: [f32; 4], _rects: &[Rect]) { self.other("cmd_clear_rtv") }
    fn cmd_clear_dsv(&self, _cmd: CmdListHandle, _image: ImageId, _desc: &DsvDesc, _flags: u32, _depth: f32, _stencil: u8, _rects: &[Rect]) { self.other("cmd_clear_dsv") }
    fn cmd_set_viewports(&self, _cmd: CmdListHandle, _viewports: &[Viewport]) { self.other("cmd_set_viewports") }
    fn cmd_set_scissors(&self, _cmd: CmdListHandle, _rects: &[Rect]) { self.other("cmd_set_scissors") }
    fn cmd_set_blend_factor(&self, _cmd: CmdListHandle, _factor: [f32; 4]) { self.other("cmd_set_blend_factor") }
    fn cmd_set_stencil_ref(&self, _cmd: CmdListHandle, _reference: u32) { self.other("cmd_set_stencil_ref") }
    fn cmd_set_depth_bounds(&self, _cmd: CmdListHandle, _min: f32, _max: f32) { self.other("cmd_set_depth_bounds") }
    fn cmd_set_primitive_topology(&self, _cmd: CmdListHandle, _topology: u32) { self.other("cmd_set_primitive_topology") }
    fn cmd_set_pipeline(&self, _cmd: CmdListHandle, _pipeline: PipelineId) { self.other("cmd_set_pipeline") }
    fn cmd_set_descriptor_heaps(&self, _cmd: CmdListHandle, _view_heap: Option<DescHeapHandle>, _sampler_heap: Option<DescHeapHandle>) { self.other("cmd_set_descriptor_heaps") }
    fn cmd_set_root_constants(&self, _cmd: CmdListHandle, _compute: bool, _param_idx: u32, _values: &[u32], _dest_offset: u32) { self.other("cmd_set_root_constants") }
    fn cmd_set_vertex_buffers(&self, _cmd: CmdListHandle, _start_slot: u32, _views: &[VertexBufferView]) { self.other("cmd_set_vertex_buffers") }
    fn cmd_set_index_buffer(&self, _cmd: CmdListHandle, _view: Option<IndexBufferView>) { self.other("cmd_set_index_buffer") }
    fn cmd_draw_instanced(&self, _cmd: CmdListHandle, _vertex_count: u32, _instance_count: u32, _start_vertex: u32, _start_instance: u32) -> bool { self.other("cmd_draw_instanced"); false }
    fn cmd_draw_indexed_instanced(&self, _cmd: CmdListHandle, _index_count: u32, _instance_count: u32, _start_index: u32, _base_vertex: i32, _start_instance: u32) -> bool { self.other("cmd_draw_indexed_instanced"); false }
    fn cmd_dispatch(&self, _cmd: CmdListHandle, _x: u32, _y: u32, _z: u32) { self.other("cmd_dispatch") }
    fn cmd_dispatch_mesh(&self, _cmd: CmdListHandle, _x: u32, _y: u32, _z: u32) -> bool { self.other("cmd_dispatch_mesh"); false }
    fn cmd_execute_indirect(&self, _cmd: CmdListHandle, _sig: CmdSigHandle, _max_count: u32, _arg_buf: BufferId, _arg_offset: u64, _count_buf: Option<(BufferId, u64)>) { self.other("cmd_execute_indirect") }
    fn cmd_copy_buffer_region(&self, _cmd: CmdListHandle, _dst: BufferId, _dst_offset: u64, _src: BufferId, _src_offset: u64, _bytes: u64) { self.other("cmd_copy_buffer_region") }
    fn cmd_copy_buffer_regions(&self, cmd: CmdListHandle, dst: BufferId, src: BufferId, regions: &[CopyBufferRegion]) {
        self.call(Call::CopyBuffer { cmd, dst, src, regions: regions.to_vec() });
    }
    fn cmd_copy_image_whole(&self, _cmd: CmdListHandle, _dst: ImageId, _src: ImageId) { self.other("cmd_copy_image_whole") }
    fn cmd_copy_buffer_whole(&self, _cmd: CmdListHandle, _dst: BufferId, _src: BufferId) { self.other("cmd_copy_buffer_whole") }
    fn cmd_copy_texture_region(&self, cmd: CmdListHandle, dst: &TextureCopyLocation, xyz: [u32; 3], src: &TextureCopyLocation, src_box: Option<Box3d>) {
        self.call(Call::Copy { cmd, host: false, dst: *dst, xyz, src: *src, src_box });
    }
    fn cmd_copy_texture_region_host(&self, cmd: CmdListHandle, dst: &TextureCopyLocation, xyz: [u32; 3], src: &TextureCopyLocation, src_box: Option<Box3d>) {
        if let TextureCopyLocation::SubresourceIndex { image, .. } = dst
            && self.refused_images.lock().unwrap().contains(image)
        {
            self.faulted.lock().unwrap().insert(cmd);
        }
        self.call(Call::Copy { cmd, host: true, dst: *dst, xyz, src: *src, src_box });
    }
    fn cmd_resolve_subresource(&self, _cmd: CmdListHandle, _dst: ImageId, _dst_sub: u32, _src: ImageId, _src_sub: u32, _format: DxgiFormat) { self.other("cmd_resolve_subresource") }
    fn cmd_write_buffer_immediate(&self, _cmd: CmdListHandle, _buffer: BufferId, _offset: u64, _value: u32, _bottom_of_pipe: bool) { self.other("cmd_write_buffer_immediate") }
    fn create_query_pool(&self, _kind: QueryKind, _count: u32) -> BackendResult<QueryPoolHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_query_pool(&self, _pool: QueryPoolHandle) {}
    fn cmd_begin_query(&self, _cmd: CmdListHandle, _pool: QueryPoolHandle, _kind: QueryKind, _index: u32) { self.other("cmd_begin_query") }
    fn cmd_end_query(&self, _cmd: CmdListHandle, _pool: QueryPoolHandle, _kind: QueryKind, _index: u32) { self.other("cmd_end_query") }
    fn cmd_write_timestamp(&self, _cmd: CmdListHandle, _pool: QueryPoolHandle, _index: u32) { self.other("cmd_write_timestamp") }
    fn cmd_resolve_query_data(&self, _cmd: CmdListHandle, _pool: QueryPoolHandle, _kind: QueryKind, _start: u32, _count: u32, _dst: BufferId, _dst_offset: u64) { self.other("cmd_resolve_query_data") }
    fn cmd_sum_counts(&self, _cmd: CmdListHandle, _dst: BufferId, _sums: &[CountSum], _pieces: &[CountPiece]) -> bool { self.other("cmd_sum_counts"); false }
    fn query_refusals(&self) -> QueryRefusals { QueryRefusals::default() }
    fn cmd_begin_event(&self, _cmd: CmdListHandle, _name: &str) { self.other("cmd_begin_event") }
    fn cmd_end_event(&self, _cmd: CmdListHandle) { self.other("cmd_end_event") }
    fn cmd_set_marker(&self, _cmd: CmdListHandle, _name: &str) { self.other("cmd_set_marker") }
    fn cmd_clamp_indirect(&self, _cmd: CmdListHandle, _params: &IndirectClampParams, _src_args_va: u64, _count_va: u64, _dst_args_va: u64, _budget_va: u64) { self.other("cmd_clamp_indirect") }
    fn cmd_retile(&self, cmd: CmdListHandle, desc: &RetilePassDesc) -> BackendResult<()> {
        if self.refuse_retile.load(Ordering::Relaxed) {
            return Err(BackendError::Other("injected retile failure".into()));
        }
        self.call(Call::Retile { cmd, size: [desc.width, desc.height, desc.depth], dst_va: desc.dst_va });
        Ok(())
    }
    fn cmd_card_compare(&self, _cmd: CmdListHandle, _desc: &CardComparePassDesc) { self.other("cmd_card_compare") }
    fn cmd_card_fetch(&self, _cmd: CmdListHandle, _desc: &CardFetchPassDesc) { self.other("cmd_card_fetch") }
    fn cmd_draw_depth_plane(&self, _cmd: CmdListHandle, _twin: ImageId, _depth: ImageId, _depth_format: DxgiFormat, _sixteen_bit_steps: bool) { self.other("cmd_draw_depth_plane") }
    fn cmd_present_plane(&self, _cmd: CmdListHandle, _back: ImageId, _back_size: [u32; 2], _back_format: DxgiFormat, _src: ImageId, _src_format: DxgiFormat, _blend: bool, _exposure_mul: f32, _paper_white_nits: f32, _flags: u32) { self.other("cmd_present_plane") }
    fn cmd_nis_sharpen(&self, _cmd: CmdListHandle, _src: ImageId, _dst: ImageId, _format: DxgiFormat, _config_words: &[u32; 28], _width: u32, _height: u32, _hdr: bool) -> BackendResult<()> { self.other("cmd_nis_sharpen"); Ok(()) }
    fn cmd_rt_decode_indices(&self, _cmd: CmdListHandle, _triangles: u32, _swap: bool, _bias: u32, _src_va: u64, _dst_va: u64) { self.other("cmd_rt_decode_indices") }
    fn cmd_rt_decode_positions(&self, _cmd: CmdListHandle, _vertices: u32, _stride: u32, _header_va: u64, _src_va: u64, _dst_va: u64) { self.other("cmd_rt_decode_positions") }
    fn cmd_rt_build_instances(&self, _cmd: CmdListHandle, _params: &RtInstancesPassDesc) { self.other("cmd_rt_build_instances") }
    fn cmd_rt_copy_triangles(&self, _cmd: CmdListHandle, _params: &RtTrianglesPassDesc) { self.other("cmd_rt_copy_triangles") }
    fn cmd_rt_copy_pool(&self, _cmd: CmdListHandle, _dst_offset: u32, _src_offset: u32, _dwords: u32, _pool_va: u64) { self.other("cmd_rt_copy_pool") }
    fn rt_prebuild_info(&self, _inputs: &AccelStructInputs, _flags: u32) -> BackendResult<AccelStructPrebuildInfo> { Err(BackendError::Unsupported("mock".into())) }
    fn create_accel_struct(&self, _level: AccelStructLevel, _buffer: BufferId, _offset: u64, _size: u64) -> BackendResult<AccelStructHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_accel_struct(&self, _accel: AccelStructHandle) {}
    fn accel_struct_gpu_address(&self, _accel: AccelStructHandle) -> u64 { 0 }
    fn cmd_build_accel_struct(&self, _cmd: CmdListHandle, _dst: AccelStructHandle, _src: Option<AccelStructHandle>, _inputs: &AccelStructInputs, _flags: u32, _scratch_va: u64, _postbuild: Option<(BufferId, u64)>) { self.other("cmd_build_accel_struct") }
    fn cmd_copy_accel_struct(&self, _cmd: CmdListHandle, _dst: AccelStructHandle, _src: AccelStructHandle, _mode: AccelStructCopyMode) { self.other("cmd_copy_accel_struct") }
    fn cmd_emit_accel_struct_postbuild_info(&self, _cmd: CmdListHandle, _accel: AccelStructHandle, _kind: RtPostbuildInfoKind, _dst: BufferId, _dst_offset: u64) { self.other("cmd_emit_accel_struct_postbuild_info") }
    fn cmd_build_accel_structs(&self, _cmd: CmdListHandle, _builds: &[AccelStructBuild<'_>]) { self.other("cmd_build_accel_structs") }
    fn cmd_write_accel_struct_compacted_sizes(&self, _cmd: CmdListHandle, _accels: &[AccelStructHandle], _dst: BufferId, _dst_offset: u64) { self.other("cmd_write_accel_struct_compacted_sizes") }
    fn hdr_display_info(&self) -> Option<[f32; 3]> { None }
    fn create_swapchain(&self, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> BackendResult<SwapchainHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn resize_swapchain(&self, _swapchain: SwapchainHandle, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_swapchain(&self, _swapchain: SwapchainHandle) {}
    fn swapchain_acquire_next(&self, _swapchain: SwapchainHandle) -> BackendResult<(u32, ImageId)> { Err(BackendError::Unsupported("mock".into())) }
    fn swapchain_bind_writer(&self, _swapchain: SwapchainHandle, _image_index: u32, _cmd: CmdListHandle) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
    fn swapchain_present(&self, _swapchain: SwapchainHandle, _image_index: u32, _tearing: bool, _frame_id: u64) -> BackendResult<PresentStatus> { Err(BackendError::Unsupported("mock".into())) }
    fn swapchain_client_size(&self, _swapchain: SwapchainHandle) -> Option<[u32; 2]> { None }
    fn swapchain_dpi(&self, _swapchain: SwapchainHandle) -> Option<(u32, u32)> { None }
    fn swapchain_toggle_fullscreen(&self, _swapchain: SwapchainHandle) {}
    fn upscaler_prepare(&self) -> UpscalerCaps { UpscalerCaps::default() }
    fn upscaler_create(&self, _cmd: CmdListHandle, _desc: &UpscalerCreateDesc) -> BackendResult<UpscalerHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn upscaler_evaluate(&self, _cmd: CmdListHandle, _handle: UpscalerHandle, _eval: &UpscalerEvalDesc) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
    fn upscaler_destroy(&self, _handle: UpscalerHandle) {}
    fn framegen_caps(&self) -> FrameGenCaps { FrameGenCaps::default() }
    fn framegen_create(&self, _cmd: CmdListHandle, _desc: &FrameGenCreateDesc) -> BackendResult<FrameGenHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn framegen_evaluate(&self, _cmd: CmdListHandle, _handle: FrameGenHandle, _eval: &FrameGenEvalDesc) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
    fn framegen_destroy(&self, _handle: FrameGenHandle) {}
    fn reflex_set_sleep_mode(&self, _swapchain: Option<SwapchainHandle>, _low_latency: bool, _boost: bool, _min_interval_us: u32) -> bool { false }
    fn reflex_sleep(&self, _swapchain: Option<SwapchainHandle>, _frame_id: u64) -> bool { false }
    fn reflex_set_marker(&self, _swapchain: Option<SwapchainHandle>, _frame_id: u64, _kind: LatencyMarkerKind) -> bool { false }
}

/// Runs test `name` of this module in a process of its own; an error unless exactly that one test ran there and passed.
fn run_child(name: &str) -> Result<(), String> {
    let module = module_path!().split_once("::").expect("a module of the crate").1;
    let test = format!("{module}::{name}");
    let output = std::process::Command::new(std::env::current_exe().expect("the test binary"))
        .args(["--exact", &test, "--nocapture"])
        .env(CHILD, name)
        .env_remove("VSV_GPU_RETILE")
        .env_remove("VSV_GPU_DETILE")
        .output()
        .map_err(|e| format!("child test {test} not spawned: {e}"))?;
    let (stdout, stderr) = (String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    if output.status.success() && stdout.contains("1 passed; 0 failed") {
        return Ok(());
    }
    Err(format!("child test {test} did not run and pass:\nstdout:\n{stdout}\nstderr:\n{stderr}"))
}

const CHILD: &str = "VSV_TEST_TEXTURE_UPLOAD_CHILD";
const CHILD_LIMIT: Duration = Duration::from_secs(60);

/// In the child of test `name`: the backend installed and the process's host on it. In the parent: runs that child and gives nothing.
fn isolated(name: &str) -> Option<(Sim, &'static Host)> {
    if std::env::var(CHILD).as_deref() != Ok(name) {
        run_child(name).unwrap_or_else(|e| panic!("{e}"));
        return None;
    }
    std::thread::spawn(|| {
        std::thread::sleep(CHILD_LIMIT);
        eprintln!("the child test ran past {CHILD_LIMIT:?}");
        std::process::abort();
    });
    let sim = Sim::new();
    crate::backend::install_backend(Box::new(sim));
    let host = crate::host::host().expect("the host on the recording backend");
    sim.take_calls();
    Some((sim, host))
}

/// A test whose body runs in a process of its own: the backend, the host and both upload queues are process-global.
macro_rules! isolated_test {
    ($name:ident, $body:expr) => {
        #[test]
        fn $name() {
            if let Some((sim, host)) = isolated(stringify!($name)) {
                let body: fn(Sim, &'static Host) = $body;
                body(sim, host);
            }
        }
    };
}

#[test]
fn a_child_path_that_names_no_test_is_an_error() {
    let e = run_child("no_such_test").expect_err("no test ran in the child");
    assert!(e.contains("0 passed"), "{e}");
}

/// A 3D RGBA8 texture and, worked out by hand, each mip's offset in its upload and size in texels.
#[derive(Clone, Copy)]
struct Tex {
    mips: &'static [(u64, [u32; 3])],
    /// Its upload is large enough for the compute retile.
    retiled: bool,
}

const SMALL: Tex = Tex { mips: &[(0, [16, 8, 4]), (8192, [8, 4, 2]), (10240, [4, 2, 1])], retiled: false };
const LARGE: Tex = Tex { mips: &[(0, [32, 32, 16]), (131_072, [16, 16, 8])], retiled: true };
const ROW_PITCH: u32 = 256;
const SHADER_READ: u32 = ResourceState::ALL_SHADER_RESOURCE.0;
const COPY_DEST: u32 = ResourceState::COPY_DEST.0;
const COPY_SOURCE: u32 = ResourceState::COPY_SOURCE.0;

impl Tex {
    /// The title's resource description words.
    fn resource(&self) -> [u32; 14] {
        let [width, height, depth] = self.mips[0].1;
        let mut words = [0u32; 14];
        words[0] = 4;
        words[4] = width;
        words[6] = height;
        words[7] = (self.mips.len() as u32) << 16 | depth;
        words[8] = DxgiFormat::R8G8B8A8_UNORM.0;
        words[9] = 1;
        words
    }

    /// The title's placed 3D view of the levels from `first` on, at `address`.
    fn view(&self, address: u64, first: u32) -> View {
        let mut words = [0u32; 16];
        words[0] = DxgiFormat::R8G8B8A8_UNORM.0;
        words[1] = 8;
        words[4] = first;
        words[5] = self.mips.len() as u32 - first;
        (words[10], words[11]) = (address as u32, (address >> 32) as u32);
        View::Placed(false, self.resource(), words)
    }

    /// The bytes its console layout takes in title memory.
    fn title_bytes(&self) -> usize {
        let key = crate::resource::placed_desc_key(&self.resource());
        crate::texevents::handle_shape(&key, 0).expect("a console layout").layout().size as usize
    }

    /// Title memory of its own holding it, live for the process.
    fn title_memory(&self) -> usize {
        Box::leak(vec![0x5Au8; self.title_bytes()].into_boxed_slice()).as_ptr() as usize
    }

    /// The copies of every mip from `source` (the upload buffer and offset) into `image`.
    fn copies(&self, cmd: CmdListHandle, image: ImageId, source: (BufferId, u64)) -> Vec<Call> {
        let copy = |(subresource, &(offset, [width, height, depth])): (usize, &(u64, [u32; 3]))| Call::Copy {
            cmd,
            host: true,
            dst: TextureCopyLocation::SubresourceIndex { image, subresource: subresource as u32 },
            xyz: [0; 3],
            src: TextureCopyLocation::PlacedFootprint {
                buffer: source.0,
                footprint: PlacedSubresourceFootprint {
                    offset: source.1 + offset,
                    footprint: SubresourceFootprint { format: DxgiFormat::R8G8B8A8_UNORM, width, height, depth, row_pitch: ROW_PITCH },
                },
            },
            src_box: None,
        };
        self.mips.iter().enumerate().map(copy).collect()
    }
}

/// The whole of a fresh image going from UNDEFINED to the copy state, its contents dropped.
fn fresh(cmd: CmdListHandle, image: ImageId, after: BarrierSync) -> Call {
    let barrier = TextureBarrier {
        sync: [BarrierSync::ALL.0, after.0],
        access: [BarrierAccess::COMMON.0, BarrierAccess::COPY_DEST.0],
        layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::COPY_DEST.0],
        image,
        sub: [u32::MAX, 0, 0, 0, 0, 0],
        discard: true,
    };
    Call::Barrier { cmd, globals: Vec::new(), textures: vec![barrier], buffers: Vec::new() }
}

fn moved(image: ImageId, before: u32, after: u32) -> LegacyBarrier {
    LegacyBarrier::ImageTransition { image, subresource: u32::MAX, before, after }
}

fn opened(calls: &[Call]) -> CmdListHandle {
    let Some(&Call::Open(cmd)) = calls.first() else { panic!("a helper list is opened first: {calls:?}") };
    cmd
}

/// What the drain records and closes for `tex`'s upload: into a fresh image, or into one a drain filled before (`ready`).
fn drained_list(cmd: CmdListHandle, tex: Tex, image: ImageId, source: (BufferId, u64), ready: bool) -> Vec<Call> {
    let mut calls = vec![Call::Open(cmd)];
    if tex.retiled {
        let at = (u64::from(source.0.index()) << 32) + source.1;
        calls.extend(tex.mips.iter().map(|&(offset, size)| Call::Retile { cmd, size, dst_va: at + offset }));
        let written = GlobalBarrier {
            sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::COPY.0],
            access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::COPY_SOURCE.0],
        };
        calls.push(Call::Barrier { cmd, globals: vec![written], textures: Vec::new(), buffers: Vec::new() });
    }
    calls.push(if ready {
        Call::Legacy(cmd, vec![moved(image, SHADER_READ, COPY_DEST)])
    } else {
        fresh(cmd, image, BarrierSync::COPY)
    });
    calls.extend(tex.copies(cmd, image, source));
    calls.push(Call::Legacy(cmd, vec![moved(image, COPY_DEST, SHADER_READ)]));
    calls.push(Call::Close(cmd));
    calls
}

/// The next drain with an upload in it, once the texture thread has read the bytes.
fn next_drain() -> Drained {
    let until = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(drained) = crate::texevents::take()
            && !drained.uploads.is_empty()
        {
            return drained;
        }
        assert!(Instant::now() < until, "the texture thread read no upload in time");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The one upload of a drain: its texture, that texture's image, its upload memory and its place in event order.
struct One {
    hosted: Arc<Hosted>,
    image: ImageId,
    source: (BufferId, u64),
    seq: u64,
}

fn only_upload(sim: Sim, tex: Tex, drained: &Drained) -> One {
    assert_eq!(drained.uploads.len(), 1);
    let upload = &drained.uploads[0];
    let (buffer, copies) = upload.copies().expect("the levels were read and detiled");
    let source = (buffer.id(), copies[0].1.offset);
    assert_eq!(source.1 % 512, 0, "the upload starts on a texture placement");
    assert_eq!(upload.retile.is_some(), tex.retiled);
    assert_eq!(sim.kind(source.0), if tex.retiled { MemoryKind::Card } else { MemoryKind::Upload });
    let image = *upload.hosted.made().expect("the texture thread made the texture");
    let made = sim.image_desc(image);
    let [width, height, depth] = tex.mips[0].1;
    assert_eq!((made.dimension, made.width, made.height), (4, u64::from(width), height));
    assert_eq!((u32::from(made.depth_or_array_size), usize::from(made.mip_levels)), (depth, tex.mips.len()));
    One { hosted: upload.hosted.clone(), image, source, seq: upload.seq() }
}

/// Sends the helper lists staged so far, as the submission behind the drain does.
fn send_staged(host: &Host) {
    host.submit_closed_async(STAGED_GFX.take_held()).expect("the staged lists are sent");
    host.flush_submit_worker();
}

/// Drains `tex`'s upload ahead of submission `number` and sends it: it goes whole into a fresh image and is marked sent with `number`.
fn drains_into_fresh_image(sim: Sim, host: &Host, tex: Tex, number: u64, drained: Drained) {
    let one = only_upload(sim, tex, &drained);
    assert!(!one.hosted.ready());
    assert_eq!(one.hosted.test_sent(), 0);
    sim.take_calls();
    host.texture_drain(number, drained);
    send_staged(host);
    let calls = sim.take_calls();
    let cmd = opened(&calls);
    let mut expected = drained_list(cmd, tex, one.image, one.source, false);
    expected.push(Call::Submit(QueueKind::Graphics, vec![cmd]));
    assert_eq!(calls, expected);
    assert!(one.hosted.ready());
    assert_eq!(one.hosted.test_sent(), number);
}

isolated_test!(texture_drain_first_upload_of_a_3d_texture_copies_every_mip_at_its_depth, |sim, host| {
    for (tex, number) in [(SMALL, 21), (LARGE, 22)] {
        let view = tex.view(tex.title_memory() as u64, 0);
        assert!(crate::texevents::takes(&view));
        crate::texevents::placed(&view);
        drains_into_fresh_image(sim, host, tex, number, next_drain());
    }
});

isolated_test!(texture_drain_second_upload_moves_the_ready_3d_texture_from_shader_read, |sim, host| {
    let view = SMALL.view(SMALL.title_memory() as u64, 0);
    crate::texevents::placed(&view);
    drains_into_fresh_image(sim, host, SMALL, 31, next_drain());
    let (first, _) = crate::texevents::lookup(&view).expect("the placed view's texture");

    crate::texevents::placed(&view);
    let drained = next_drain();
    let one = only_upload(sim, SMALL, &drained);
    assert!(Arc::ptr_eq(&one.hosted, &first), "the same view placed again refills its texture");
    host.texture_drain(32, drained);
    send_staged(host);
    let calls = sim.take_calls();
    let cmd = opened(&calls);
    let mut expected = drained_list(cmd, SMALL, one.image, one.source, true);
    expected.push(Call::Submit(QueueKind::Graphics, vec![cmd]));
    assert_eq!(calls, expected);
    assert_eq!(first.test_sent(), 31, "readers wait for the first copy only");
});

/// Asserts a failed drain left `one` unsent and queued with the bytes it had; the next drain, holding it.
fn requeued(sim: Sim, tex: Tex, one: &One) -> Drained {
    assert!(STAGED_GFX.is_empty(), "nothing is staged for the next submission");
    assert!(!one.hosted.ready());
    assert_eq!(one.hosted.test_sent(), 0);
    let again = next_drain();
    let back = only_upload(sim, tex, &again);
    assert!(Arc::ptr_eq(&back.hosted, &one.hosted));
    assert_eq!((back.seq, back.source, back.image), (one.seq, one.source, one.image));
    again
}

isolated_test!(texture_drain_requeues_a_3d_upload_when_no_helper_list_is_made, |sim, host| {
    for tex in [SMALL, LARGE] {
        crate::texevents::placed(&tex.view(tex.title_memory() as u64, 0));
        let drained = next_drain();
        let one = only_upload(sim, tex, &drained);
        sim.take_calls();
        sim.refuse_helpers.store(true, Ordering::Relaxed);
        host.texture_drain(41, drained);
        sim.refuse_helpers.store(false, Ordering::Relaxed);
        assert_eq!(sim.take_calls(), [Call::HelperRefused]);
        let again = requeued(sim, tex, &one);
        drains_into_fresh_image(sim, host, tex, 42, again);
    }
});

isolated_test!(texture_drain_requeues_a_3d_upload_when_its_list_is_refused_at_submit, |sim, host| {
    for tex in [SMALL, LARGE] {
        for poison in [false, true] {
            crate::texevents::placed(&tex.view(tex.title_memory() as u64, 0));
            let drained = next_drain();
            let one = only_upload(sim, tex, &drained);
            sim.take_calls();
            let refusal = if poison { &sim.poisoned } else { &sim.fail_close };
            refusal.store(true, Ordering::Relaxed);
            host.texture_drain(51, drained);
            refusal.store(false, Ordering::Relaxed);
            let calls = sim.take_calls();
            let cmd = opened(&calls);
            let mut expected = drained_list(cmd, tex, one.image, one.source, false);
            expected.push(if poison { Call::Discard(cmd) } else { Call::Destroy(cmd) });
            assert_eq!(calls, expected);
            let again = requeued(sim, tex, &one);
            drains_into_fresh_image(sim, host, tex, 52, again);
        }
    }
});

/// A mip handle whose one read of the whole of `tex` has landed: its upload and its exchange are queued.
fn landed_handle(tex: Tex) -> u64 {
    use crate::mips;
    let size = tex.title_bytes() as u64;
    let handle = mips::hand_out(&mips::Range {
        kind: mips::Kind::Whole,
        texinfo: 0x1000,
        class: 0,
        desc: tex.resource(),
        first: 0,
        size,
        cpu_read: false,
        shifted: false,
        content: Some(mips::Content { path: 0x5EED, index: 1 }),
    });
    assert!(mips::wants_reads(handle));
    let at = mips::read_into(handle, 0, size) as usize;
    mips::issued(handle);
    let into = mips::destination(at, size as usize);
    assert!(matches!(into, mips::Destination::Buffer(_)));
    mips::landed(into, true);
    assert!(!mips::reads_pending(handle));
    handle
}

/// The texture the handle's entry shows, viewed from level `first`, and its image.
fn shown(tex: Tex, handle: u64, first: u32) -> (Arc<Hosted>, ImageId) {
    let (hosted, _) = crate::texevents::lookup(&tex.view(handle, first)).expect("the handle shows a texture");
    let image = *hosted.made().expect("its texture was made");
    (hosted, image)
}

/// The upload memory the first mip's copy reads, checked to be CPU-written upload memory.
fn copied_from(sim: Sim, calls: &[Call]) -> (BufferId, u64) {
    let source = calls.iter().find_map(|c| match c {
        Call::Copy { src: TextureCopyLocation::PlacedFootprint { buffer, footprint }, .. } => Some((*buffer, footprint.offset)),
        _ => None,
    });
    let source = source.expect("a copy out of a buffer");
    assert_eq!(source.1 % 512, 0, "the upload starts on a texture placement");
    assert_eq!(sim.kind(source.0), MemoryKind::Upload);
    source
}

/// Dropping level 0 keeps levels 1 and 2: each goes from `from` to one level finer in `into`.
fn kept_level_copies(cmd: CmdListHandle, from: ImageId, into: ImageId) -> [Call; 2] {
    [(1, 0), (2, 1)].map(|(source, destination)| Call::Copy {
        cmd,
        host: false,
        dst: TextureCopyLocation::SubresourceIndex { image: into, subresource: destination },
        xyz: [0; 3],
        src: TextureCopyLocation::SubresourceIndex { image: from, subresource: source },
        src_box: None,
    })
}

/// The image of `SMALL` from level 1 on is a volume of half the depth.
fn assert_from_level_1(sim: Sim, image: ImageId) {
    let made = sim.image_desc(image);
    assert_eq!((made.dimension, made.width, made.height, made.depth_or_array_size, made.mip_levels), (4, 8, 4, 2, 2));
}

isolated_test!(mips_send_uploads_a_3d_texture_then_copies_its_kept_levels_in_one_list, |sim, host| {
    let handle = landed_handle(SMALL);
    let (whole, whole_image) = shown(SMALL, handle, 0);
    crate::mips::set_levels(handle, 1);
    crate::mips::issued(handle);
    assert_eq!((whole.ready(), whole.test_sent()), (false, 0));
    sim.take_calls();
    host.mips_send(61);
    send_staged(host);

    let (kept, kept_image) = shown(SMALL, handle, 1);
    assert!(!Arc::ptr_eq(&kept, &whole), "the handle shows the texture its last exchange brought");
    assert_from_level_1(sim, kept_image);
    let calls = sim.take_calls();
    let cmd = opened(&calls);
    let mut expected = vec![Call::Open(cmd), fresh(cmd, whole_image, BarrierSync::ALL)];
    expected.extend(SMALL.copies(cmd, whole_image, copied_from(sim, &calls)));
    expected.push(Call::Legacy(cmd, vec![moved(whole_image, COPY_DEST, COPY_SOURCE)]));
    expected.push(fresh(cmd, kept_image, BarrierSync::ALL));
    expected.extend(kept_level_copies(cmd, whole_image, kept_image));
    let rest = vec![moved(whole_image, COPY_SOURCE, whole.rest()), moved(kept_image, COPY_DEST, kept.rest())];
    expected.extend([Call::Legacy(cmd, rest), Call::Close(cmd), Call::Submit(QueueKind::Graphics, vec![cmd])]);
    assert_eq!(calls, expected);
    assert_eq!((whole.rest(), kept.rest()), (SHADER_READ, SHADER_READ));
    assert_eq!((whole.ready(), whole.test_sent()), (true, 61));
    assert_eq!((kept.ready(), kept.test_sent()), (true, 61));
});

isolated_test!(mips_send_copies_kept_3d_levels_out_of_a_texture_an_earlier_submission_filled, |sim, host| {
    let handle = landed_handle(SMALL);
    let (whole, whole_image) = shown(SMALL, handle, 0);
    sim.take_calls();
    host.mips_send(71);
    send_staged(host);
    let calls = sim.take_calls();
    let cmd = opened(&calls);
    let mut expected = vec![Call::Open(cmd), fresh(cmd, whole_image, BarrierSync::ALL)];
    expected.extend(SMALL.copies(cmd, whole_image, copied_from(sim, &calls)));
    expected.push(Call::Legacy(cmd, vec![moved(whole_image, COPY_DEST, SHADER_READ)]));
    expected.extend([Call::Close(cmd), Call::Submit(QueueKind::Graphics, vec![cmd])]);
    assert_eq!(calls, expected);
    assert_eq!((whole.ready(), whole.test_sent()), (true, 71));

    crate::mips::set_levels(handle, 1);
    crate::mips::issued(handle);
    assert!(Arc::ptr_eq(&shown(SMALL, handle, 1).0, &whole), "the filled texture stays shown until the new one is sent");
    host.mips_send(72);
    send_staged(host);
    let (kept, kept_image) = shown(SMALL, handle, 1);
    assert!(!Arc::ptr_eq(&kept, &whole));
    assert_from_level_1(sim, kept_image);
    let calls = sim.take_calls();
    let cmd = opened(&calls);
    let mut expected = vec![Call::Open(cmd), Call::Legacy(cmd, vec![moved(whole_image, SHADER_READ, COPY_SOURCE)])];
    expected.push(fresh(cmd, kept_image, BarrierSync::ALL));
    expected.extend(kept_level_copies(cmd, whole_image, kept_image));
    let rest = vec![moved(whole_image, COPY_SOURCE, SHADER_READ), moved(kept_image, COPY_DEST, SHADER_READ)];
    expected.extend([Call::Legacy(cmd, rest), Call::Close(cmd), Call::Submit(QueueKind::Graphics, vec![cmd])]);
    assert_eq!(calls, expected);
    assert_eq!((whole.test_sent(), kept.test_sent()), (71, 72));
    assert!(kept.ready());
});

isolated_test!(mips_send_leaves_a_loaded_3d_texture_in_its_own_rest_state, |sim, host| {
    let memory = SMALL.title_memory();
    let handle = crate::mips::hand_out_loaded(&crate::mips::Loaded {
        texture: 0x2000,
        desc: SMALL.resource(),
        memory,
        size: SMALL.title_bytes() as u64,
        row_prefix_len: 0,
    });
    sim.take_calls();
    host.mips_send(81);
    send_staged(host);
    let (hosted, image) = shown(SMALL, handle, 0);
    let calls = sim.take_calls();
    let cmd = opened(&calls);
    let mut expected = vec![Call::Open(cmd), fresh(cmd, image, BarrierSync::ALL)];
    expected.extend(SMALL.copies(cmd, image, copied_from(sim, &calls)));
    expected.push(Call::Legacy(cmd, vec![moved(image, COPY_DEST, SHADER_READ | COPY_SOURCE)]));
    expected.extend([Call::Close(cmd), Call::Submit(QueueKind::Graphics, vec![cmd])]);
    assert_eq!(calls, expected);
    assert_eq!((hosted.ready(), hosted.test_sent()), (true, 81));
});

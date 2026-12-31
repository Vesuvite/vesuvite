use super::*;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

#[test]
fn set_pipeline_resets_quad_mask() {
    let mut state = State::default();
    state.set_quad_mask(0x0000_ffff_0000_ffff);
    assert_eq!(state.quad_mask, Some(0x0000_ffff_0000_ffff));
    assert_eq!(state.quad_bits(1), 0b0101);
    state.set_pipeline(0x1234 as This);
    assert_eq!(state.pipeline, 0x1234);
    assert_eq!(state.quad_mask, None);
    assert_eq!(state.quad_bits(1), 0xf);
}

#[test]
fn dirty_skip_flags_track_input_mutations() {
    let mut state = State::default();
    state.vb_bound = Some((1, 2, 3, 4));
    state.ib_bound = Some((1, 2, 3, 4));

    let vb = VertexView { address: 0x2000, size: 128, stride: 16 };
    state.set_vertex_buffers(0, &[vb]);
    assert!(state.vb_bound.is_none());
    state.vb_bound = Some((1, 2, 3, 4));
    state.set_vertex_buffers(0, &[vb]);
    assert!(state.vb_bound.is_some());
    state.clear_vertex_buffers(0, 1);
    assert!(state.vb_bound.is_none());

    let ib = IndexView { address: 0x3000, size: 64, format: 42 };
    state.set_index_buffer(Some(&ib));
    assert!(state.ib_bound.is_none());
    state.ib_bound = Some((1, 2, 3, 4));
    state.set_index_buffer(Some(&ib));
    assert!(state.ib_bound.is_some());
    state.set_index_buffer(None);
    assert!(state.ib_bound.is_none());
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RecordedDraw {
    cmd: CmdListHandle,
    pub(super) vertex_buffers: Option<(u32, Vec<VertexBufferView>)>,
    pub(super) index_buffer: Option<Option<IndexBufferView>>,
    call: DrawCall,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum RecordedOp {
    RecordDraw(RecordedDraw),
    RootConstants { cmd: CmdListHandle, compute: bool, param_idx: u32, values: Vec<u32>, dest_offset: u32 },
    ExecuteIndirect { cmd: CmdListHandle, direct: bool },
}

/// Buffers and heaps any mock was asked to destroy, by their raw handles.
pub(super) static DESTROYED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

/// A mock's fixed memory, and its alias pool; a buffer over the pool from another 64 KiB line on has that line added.
pub(super) const FIXED: u32 = 0xA0_0000;
/// The first buffer area's.
pub(super) const AREAS: u32 = 0xD0_0000;
pub(super) const PIECES_SLOT: u32 = 0xB0_0000;

/// The first of the buffers a mock makes.
const MADE: u32 = 0xC0_0000;

pub(super) struct MockDrawBackend {
    /// What `graphics_heap` answers; with one, buffers placed in it are made too.
    pub(super) heap: Option<vesuvite_gpu_abi::GraphicsHeap>,
    /// What it answers for the bytes below that heap; else the trait's own answer.
    pub(super) lead: Option<u64>,
    pub(super) refuses_placed: bool,
    /// Whether fixed memory is made, all of it as [`FIXED`] but for the pieces' slots, each as [`PIECES_SLOT`] and its number.
    pub(super) makes_fixed: bool,
    /// The driver maps no card memory at a chosen address, as on Windows, and refuses it where it is asked for.
    pub(super) ram_alone: bool,
    /// Whether buffers are made, in RAM and never freed.
    pub(super) makes_buffers: bool,
    buffers: std::sync::Mutex<Vec<usize>>,
    /// What the driver lacks to hold the alias pool in buffers of its own.
    pub(super) lacks_reserved: Option<&'static str>,
    /// Pieces' addresses the driver refuses: the memory lies elsewhere.
    pub(super) refuses_at: Vec<u64>,
    /// That is an error, as with shared RAM: nothing lies anywhere.
    pub(super) refuses_by_error: bool,
    /// The fixed memory asked for, areas left out, made or not.
    pub(super) asked: std::sync::Arc<std::sync::Mutex<Vec<(u64, MemoryKind)>>>,
    /// So many fixed buffers the card has memory for, and whether there is RAM for more.
    pub(super) room: (std::sync::atomic::AtomicUsize, bool),
    /// The pieces' slots with a buffer in RAM: memory of the test's at the title's address, which starts with bytes of somebody else's.
    ram: std::sync::Mutex<std::collections::BTreeSet<u32>>,
    pub(super) released: std::sync::Arc<std::sync::Mutex<Vec<BufferId>>>,
    ops: std::sync::Mutex<Vec<RecordedOp>>,
    draw_ok: AtomicBool,
    /// The graphics queue's batches submitted, and completed.
    pub(super) batches: std::sync::Arc<[AtomicU64; 2]>,
}

impl MockDrawBackend {
    pub(super) fn new() -> Self {
        Self { heap: None, lead: None, refuses_placed: false, makes_fixed: false, ram_alone: false, lacks_reserved: None, refuses_at: Vec::new(), refuses_by_error: false, asked: Default::default(), room: (usize::MAX.into(), true), ram: Default::default(), released: Default::default(), makes_buffers: false, buffers: std::sync::Mutex::new(Vec::new()), ops: std::sync::Mutex::new(Vec::new()), draw_ok: AtomicBool::new(true), batches: Default::default() }
    }

    pub(super) fn take_ops(&self) -> Vec<RecordedOp> {
        std::mem::take(&mut *self.ops.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

impl HostBackend for MockDrawBackend {
    fn capabilities(&self) -> vesuvite_gpu_abi::DeviceCapabilities { vesuvite_gpu_abi::DeviceCapabilities::default() }
    fn format_supports_rt_uav(&self, _format: DxgiFormat) -> bool { false }
    fn format_supports_typed_uav_load(&self, _format: DxgiFormat) -> bool { false }
    fn video_memory_info(&self) -> Option<vesuvite_gpu_abi::VideoMemoryInfo> { None }
    fn device_removed_reason(&self) -> Option<String> { None }
    fn set_buffer_debug_name(&self, _buffer: BufferId, _name: &str) {}
    fn set_image_debug_name(&self, _image: vesuvite_gpu_abi::ImageId, _name: &str) {}
    fn set_pipeline_debug_name(&self, _pipeline: PipelineId, _name: &str) {}
    fn flush_debug_messages(&self) {}
    fn wait_idle(&self) {}
    fn create_heap(&self, _kind: MemoryKind, _pool: MemoryPool, _size: u64, _allow_textures: bool) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::HeapId> {
        if self.makes_fixed && !self.refuses_placed { Ok(vesuvite_gpu_abi::HeapId::from_parts(0xA1, 1)) } else { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    }
    fn destroy_heap(&self, heap: vesuvite_gpu_abi::HeapId) { DESTROYED.lock().unwrap().push(heap.raw()) }
    fn graphics_heap(&self) -> Option<vesuvite_gpu_abi::GraphicsHeap> { self.heap }
    fn graphics_heap_lead(&self) -> Option<u64> { self.heap.map(|_| self.lead.unwrap_or(vesuvite_gpu_abi::graphics_heap::LEAD)) }
    fn create_buffer(&self, _kind: MemoryKind, _pool: MemoryPool, size: u64, _uav: bool, _accel_struct: bool) -> vesuvite_gpu_abi::BackendResult<BufferId> {
        if !self.makes_buffers {
            return Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()));
        }
        let mut buffers = self.buffers.lock().unwrap();
        buffers.push(vec![0u8; size as usize].leak().as_mut_ptr() as usize);
        Ok(BufferId::from_parts(MADE + buffers.len() as u32 - 1, 1))
    }
    fn create_placed_buffer(&self, heap: vesuvite_gpu_abi::HeapId, offset: u64, _size: u64, _uav: bool) -> vesuvite_gpu_abi::BackendResult<BufferId> {
        if !self.refuses_placed && self.heap.is_some_and(|h| h.memory == heap) {
            return Ok(BufferId::from_parts(0x9000 + (offset >> 16) as u32, 1));
        }
        Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
    }
    fn placed_arena_alignment(&self) -> Option<u64> {
        (self.makes_fixed && !self.ram_alone).then_some(64 << 10)
    }
    fn create_fixed(&self, at: *mut u8, len: u64, kind: MemoryKind) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::ImportedRange> {
        if !self.makes_fixed || self.ram_alone && kind == MemoryKind::CardMapped {
            return Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()));
        }
        let areas = vesuvite_gpu_abi::address_map::BUFFER_AREAS;
        if areas.holds(at as u64, len) {
            // An area: a buffer for each, and the test's own memory where the card's would be mapped.
            use crate::test_pages::Access;
            crate::test_pages::map(at as u64, len as usize, if kind == MemoryKind::Card { Access::None } else { Access::Write });
            let buffer = BufferId::from_parts(AREAS + ((at as u64 - areas.at) >> 26) as u32, 1);
            return Ok(vesuvite_gpu_abi::ImportedRange { buffer, gpu_va: at as u64, len });
        }
        let at = at as u64;
        self.asked.lock().unwrap().push((at, kind));
        let pieces = vesuvite_gpu_abi::address_map::PIECES;
        let has = match kind {
            MemoryKind::Card => self.room.0.try_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |n| if n == usize::MAX { Some(n) } else { n.checked_sub(1) }).is_ok(),
            _ => self.room.1,
        };
        if !has {
            return Err(vesuvite_gpu_abi::BackendError::OutOfMemory("mock".into()));
        }
        if self.refuses_by_error && self.refuses_at.contains(&at) {
            return Err(vesuvite_gpu_abi::BackendError::AddressRefused("mock".into()));
        }
        let buffer = if pieces.holds(at, len) { PIECES_SLOT + ((at - pieces.at) >> 28) as u32 } else { FIXED };
        if kind != MemoryKind::Card && pieces.holds(at, len) {
            // A slot of the pieces', which only this backend maps.
            crate::test_pages::map_again(at, len as usize);
            for from in [0, len / 2, len - 4096] {
                // SAFETY: the memory just mapped.
                unsafe { std::ptr::write_bytes((at + from) as *mut u8, 0xcc, 4096) };
            }
            self.ram.lock().unwrap().insert(buffer);
        }
        let gpu_va = if self.refuses_at.contains(&at) { 0xDEAD_0000_0000 } else { at };
        Ok(vesuvite_gpu_abi::ImportedRange { buffer: BufferId::from_parts(buffer, 1), gpu_va, len })
    }
    fn release_fixed(&self, buffer: BufferId) { self.released.lock().unwrap().push(buffer) }
    fn holds_reserved(&self, size: u64, count: u32) -> Result<(), String> {
        assert_eq!((size, count), (vesuvite_gpu_abi::address_map::ALIAS_POOL.len, 3));
        self.lacks_reserved.map_or(Ok(()), |lack| Err(lack.into()))
    }
    fn create_reserved_buffer_at(&self, size: u64, at: u64) -> vesuvite_gpu_abi::BackendResult<(BufferId, u64)> {
        assert_eq!((size, at), (vesuvite_gpu_abi::address_map::ALIAS_POOL.len, vesuvite_gpu_abi::address_map::ALIAS_POOL.at));
        if self.makes_fixed { Ok((BufferId::from_parts(FIXED, 1), at)) } else { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    }
    fn create_reserved_buffer(&self, size: u64, _initial_state: u32) -> vesuvite_gpu_abi::BackendResult<BufferId> {
        if !self.makes_fixed {
            return Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()));
        }
        Ok(BufferId::from_parts(FIXED + ((vesuvite_gpu_abi::address_map::ALIAS_POOL.len - size) >> 16) as u32, 1))
    }
    fn destroy_buffer(&self, buffer: BufferId) { DESTROYED.lock().unwrap().push(buffer.raw()) }
    fn buffer_gpu_address(&self, buffer: BufferId) -> u64 { buffer.index().checked_sub(MADE).map_or(0, |i| 0x70_0000_0000 + (u64::from(i) << 24)) }
    fn buffer_mapped_ptr(&self, buffer: BufferId) -> Option<*mut u8> {
        if self.ram.lock().unwrap().contains(&buffer.index()) {
            return Some((vesuvite_gpu_abi::address_map::PIECES.at + (u64::from(buffer.index() - PIECES_SLOT) << 28)) as *mut u8);
        }
        let i = buffer.index().checked_sub(MADE)?;
        self.buffers.lock().unwrap().get(i as usize).map(|&at| at as *mut u8)
    }
    fn buffer_desc(&self, _buffer: BufferId) -> vesuvite_gpu_abi::ResourceDesc { vesuvite_gpu_abi::ResourceDesc::default() }
    fn queue_bind_sparse(&self, _queue: vesuvite_gpu_abi::QueueKind, _ops: &[vesuvite_gpu_abi::SparseBindOp], _wait_fence: Option<(vesuvite_gpu_abi::FenceHandle, u64)>, _signal_fence: Option<(vesuvite_gpu_abi::FenceHandle, u64)>) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn create_image(&self, _pool: MemoryPool, _desc: &vesuvite_gpu_abi::ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<vesuvite_gpu_abi::ClearValue>) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::ImageId> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn create_placed_image(&self, _heap: vesuvite_gpu_abi::HeapId, _offset: u64, _desc: &vesuvite_gpu_abi::ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<vesuvite_gpu_abi::ClearValue>) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::ImageId> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn alloc_streamed_image(&self, _desc: &vesuvite_gpu_abi::ResourceDesc, _initial_state: u32, _may_grow: bool) -> vesuvite_gpu_abi::BackendResult<(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::StreamedAllocInfo)> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn streamed_allocator_stats(&self) -> Option<vesuvite_gpu_abi::StreamedStats> { None }
    fn destroy_image(&self, _image: vesuvite_gpu_abi::ImageId) {}
    fn image_desc(&self, _image: vesuvite_gpu_abi::ImageId) -> vesuvite_gpu_abi::ResourceDesc { vesuvite_gpu_abi::ResourceDesc::default() }
    fn resource_allocation_info(&self, _desc: &vesuvite_gpu_abi::ResourceDesc) -> (u64, u64) { (0, 0) }
    fn alias_requirements(&self, _desc: &vesuvite_gpu_abi::ResourceDesc, _castable_formats: &[DxgiFormat]) -> Option<(u64, u64, u32)> { None }
    fn copyable_footprints(&self, _desc: &vesuvite_gpu_abi::ResourceDesc, _first_sub: u32, _num_subs: u32, _base_offset: u64, _out: &mut [vesuvite_gpu_abi::PlacedSubresourceFootprint]) -> u64 { 0 }
    fn create_descriptor_heap(&self, _kind: vesuvite_gpu_abi::DescHeapKind, _count: u32) -> vesuvite_gpu_abi::BackendResult<(vesuvite_gpu_abi::DescHeapHandle, vesuvite_gpu_abi::DescHeapInfo)> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn clear_final_slots(&self, _slots: &[u32]) {}
    fn destroy_descriptor_heap(&self, _heap: vesuvite_gpu_abi::DescHeapHandle) {}
    fn write_cbv(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _desc: &vesuvite_gpu_abi::CbvDesc) {}
    fn write_srv_accel_struct(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _tlas_gpu_va: u64) -> bool { false }
    fn write_null_srv(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {}
    fn write_null_uav(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {}
    fn write_sampler(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _desc: &vesuvite_gpu_abi::SamplerDesc) {}
    fn create_graphics_pipeline(&self, _desc: &vesuvite_gpu_abi::GraphicsPipelineDesc) -> vesuvite_gpu_abi::BackendResult<PipelineId> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn create_compute_pipeline(&self, _desc: &vesuvite_gpu_abi::ComputePipelineDesc) -> vesuvite_gpu_abi::BackendResult<PipelineId> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn destroy_pipeline(&self, _pipeline: PipelineId) {}
    fn pipeline_cache_set_dir(&self, _dir: &std::path::Path) {}
    fn pipeline_cache_flush(&self) {}
    fn create_command_signature(&self, _kind: IndirectKind, _byte_stride: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::CmdSigHandle> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn destroy_command_signature(&self, _sig: vesuvite_gpu_abi::CmdSigHandle) {}
    fn create_cmd_list(&self, _queue: vesuvite_gpu_abi::QueueKind, _initially_open: bool) -> vesuvite_gpu_abi::BackendResult<CmdListHandle> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn open_cmd_list(&self, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn close_cmd_list(&self, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn destroy_cmd_list(&self, _cmd: CmdListHandle) {}
    fn create_helper_cmd_list(&self, _queue: vesuvite_gpu_abi::QueueKind) -> vesuvite_gpu_abi::BackendResult<CmdListHandle> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn open_helper_cmd_list(&self, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn create_fence(&self, _initial_value: u64) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::FenceHandle> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn destroy_fence(&self, _fence: vesuvite_gpu_abi::FenceHandle) {}
    fn fence_completed_value(&self, _fence: vesuvite_gpu_abi::FenceHandle) -> u64 { 0 }
    fn fence_wait_cpu(&self, _fence: vesuvite_gpu_abi::FenceHandle, _value: u64, _timeout_ns: u64) -> vesuvite_gpu_abi::BackendResult<bool> { Ok(true) }
    fn queue_submit(&self, _queue: vesuvite_gpu_abi::QueueKind, _lists: &[CmdListHandle], _waits: &[(vesuvite_gpu_abi::FenceHandle, u64)], _signals: &[(vesuvite_gpu_abi::FenceHandle, u64)]) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn queue_signal(&self, _queue: vesuvite_gpu_abi::QueueKind, _fence: vesuvite_gpu_abi::FenceHandle, _value: u64) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn queue_wait(&self, _queue: vesuvite_gpu_abi::QueueKind, _fence: vesuvite_gpu_abi::FenceHandle, _value: u64) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn queue_clock(&self, _queue: vesuvite_gpu_abi::QueueKind) -> Option<(u64, u64)> { None }
    fn submitted_values(&self) -> [u64; 3] { [self.batches[0].load(Ordering::Relaxed), 0, 0] }
    fn completed_values(&self) -> [u64; 3] { [self.batches[1].load(Ordering::Relaxed), 0, 0] }
    fn cmd_barrier(&self, _cmd: CmdListHandle, _globals: &[vesuvite_gpu_abi::GlobalBarrier], _textures: &[vesuvite_gpu_abi::TextureBarrier], _buffers: &[vesuvite_gpu_abi::BufferBarrier]) {}
    fn cmd_legacy_barriers(&self, _cmd: CmdListHandle, _barriers: &[vesuvite_gpu_abi::LegacyBarrier]) {}
    fn cmd_set_render_targets(&self, _cmd: CmdListHandle, _color: &[(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::RtvDesc)], _depth: Option<(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::DsvDesc)>) {}
    fn cmd_clear_rtv(&self, _cmd: CmdListHandle, _image: vesuvite_gpu_abi::ImageId, _desc: &vesuvite_gpu_abi::RtvDesc, _rgba: [f32; 4], _rects: &[Rect]) {}
    fn cmd_clear_dsv(&self, _cmd: CmdListHandle, _image: vesuvite_gpu_abi::ImageId, _desc: &vesuvite_gpu_abi::DsvDesc, _flags: u32, _depth: f32, _stencil: u8, _rects: &[Rect]) {}
    fn cmd_set_viewports(&self, _cmd: CmdListHandle, _viewports: &[Viewport]) {}
    fn cmd_set_scissors(&self, _cmd: CmdListHandle, _rects: &[Rect]) {}
    fn cmd_set_blend_factor(&self, _cmd: CmdListHandle, _factor: [f32; 4]) {}
    fn cmd_set_stencil_ref(&self, _cmd: CmdListHandle, _reference: u32) {}
    fn cmd_set_depth_bounds(&self, _cmd: CmdListHandle, _min: f32, _max: f32) {}
    fn cmd_set_primitive_topology(&self, _cmd: CmdListHandle, _topology: u32) {}
    fn cmd_set_pipeline(&self, _cmd: CmdListHandle, _pipeline: PipelineId) {}
    fn cmd_set_descriptor_heaps(&self, _cmd: CmdListHandle, _view_heap: Option<vesuvite_gpu_abi::DescHeapHandle>, _sampler_heap: Option<vesuvite_gpu_abi::DescHeapHandle>) {}
    fn cmd_set_root_constants(&self, cmd: CmdListHandle, compute: bool, param_idx: u32, values: &[u32], dest_offset: u32) {
        self.ops.lock().unwrap_or_else(|e| e.into_inner()).push(RecordedOp::RootConstants {
            cmd,
            compute,
            param_idx,
            values: values.to_vec(),
            dest_offset,
        });
    }
    fn cmd_set_vertex_buffers(&self, _cmd: CmdListHandle, _start_slot: u32, _views: &[VertexBufferView]) {}
    fn cmd_set_index_buffer(&self, _cmd: CmdListHandle, _view: Option<IndexBufferView>) {}
    fn cmd_draw_instanced(&self, _cmd: CmdListHandle, _vertex_count: u32, _instance_count: u32, _start_vertex: u32, _start_instance: u32) -> bool { self.draw_ok.load(Ordering::Relaxed) }
    fn cmd_draw_indexed_instanced(&self, _cmd: CmdListHandle, _index_count: u32, _instance_count: u32, _start_index: u32, _base_vertex: i32, _start_instance: u32) -> bool { self.draw_ok.load(Ordering::Relaxed) }
    fn cmd_dispatch(&self, _cmd: CmdListHandle, _x: u32, _y: u32, _z: u32) {}
    fn cmd_dispatch_mesh(&self, _cmd: CmdListHandle, _x: u32, _y: u32, _z: u32) -> bool { self.draw_ok.load(Ordering::Relaxed) }
    fn cmd_record_draw(&self, cmd: CmdListHandle, record: &DrawRecord<'_>) -> bool {
        let vertex_buffers = record.vertex_buffers.map(|(slot, v)| (slot, v.to_vec()));
        self.ops.lock().unwrap_or_else(|e| e.into_inner()).push(RecordedOp::RecordDraw(RecordedDraw {
            cmd,
            vertex_buffers,
            index_buffer: record.index_buffer,
            call: record.call,
        }));
        self.draw_ok.load(Ordering::Relaxed)
    }
    fn cmd_execute_indirect(&self, cmd: CmdListHandle, _sig: vesuvite_gpu_abi::CmdSigHandle, _max_count: u32, _arg_buf: BufferId, _arg_offset: u64, _count_buf: Option<(BufferId, u64)>) {
        self.ops.lock().unwrap_or_else(|e| e.into_inner()).push(RecordedOp::ExecuteIndirect { cmd, direct: false });
    }
    fn cmd_execute_indirect_direct(&self, cmd: CmdListHandle, _sig: vesuvite_gpu_abi::CmdSigHandle, _max_count: u32, _arg_buf: BufferId, _arg_offset: u64, _count_buf: Option<(BufferId, u64)>) {
        self.ops.lock().unwrap_or_else(|e| e.into_inner()).push(RecordedOp::ExecuteIndirect { cmd, direct: true });
    }
    fn cmd_copy_buffer_region(&self, _cmd: CmdListHandle, _dst: BufferId, _dst_offset: u64, _src: BufferId, _src_offset: u64, _bytes: u64) {}
    fn cmd_copy_image_whole(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::ImageId, _src: vesuvite_gpu_abi::ImageId) {}
    fn cmd_copy_buffer_whole(&self, _cmd: CmdListHandle, _dst: BufferId, _src: BufferId) {}
    fn cmd_copy_texture_region(&self, _cmd: CmdListHandle, _dst: &vesuvite_gpu_abi::TextureCopyLocation, _dst_xyz: [u32; 3], _src: &vesuvite_gpu_abi::TextureCopyLocation, _src_box: Option<vesuvite_gpu_abi::Box3d>) {}
    fn cmd_resolve_subresource(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::ImageId, _dst_sub: u32, _src: vesuvite_gpu_abi::ImageId, _src_sub: u32, _format: DxgiFormat) {}
    fn cmd_write_buffer_immediate(&self, _cmd: CmdListHandle, _buffer: BufferId, _offset: u64, _value: u32, _bottom_of_pipe: bool) {}
    fn create_query_pool(&self, _kind: vesuvite_gpu_abi::QueryKind, _count: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::QueryPoolHandle> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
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
    fn cmd_card_compare(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::CardComparePassDesc) {}
    fn cmd_card_fetch(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::CardFetchPassDesc) {}
    fn cmd_draw_depth_plane(&self, _cmd: CmdListHandle, _twin: vesuvite_gpu_abi::ImageId, _depth: vesuvite_gpu_abi::ImageId, _depth_format: DxgiFormat, _sixteen_bit_steps: bool) {}
    fn cmd_present_plane(&self, _cmd: CmdListHandle, _back: vesuvite_gpu_abi::ImageId, _back_size: [u32; 2], _back_format: DxgiFormat, _src: vesuvite_gpu_abi::ImageId, _src_format: DxgiFormat, _blend: bool, _exposure_mul: f32, _paper_white_nits: f32, _flags: u32) {}
    fn cmd_nis_sharpen(&self, _cmd: CmdListHandle, _src: vesuvite_gpu_abi::ImageId, _dst: vesuvite_gpu_abi::ImageId, _format: DxgiFormat, _config_words: &[u32; 28], _width: u32, _height: u32, _hdr: bool) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn cmd_rt_decode_indices(&self, _cmd: CmdListHandle, _triangles: u32, _swap: bool, _bias: u32, _src_va: u64, _dst_va: u64) {}
    fn cmd_rt_decode_positions(&self, _cmd: CmdListHandle, _vertices: u32, _stride: u32, _header_va: u64, _src_va: u64, _dst_va: u64) {}
    fn cmd_rt_build_instances(&self, _cmd: CmdListHandle, _params: &vesuvite_gpu_abi::RtInstancesPassDesc) {}
    fn cmd_rt_copy_triangles(&self, _cmd: CmdListHandle, _params: &vesuvite_gpu_abi::RtTrianglesPassDesc) {}
    fn cmd_rt_copy_pool(&self, _cmd: CmdListHandle, _dst_offset: u32, _src_offset: u32, _dwords: u32, _pool_va: u64) {}
    fn rt_prebuild_info(&self, _inputs: &vesuvite_gpu_abi::AccelStructInputs, _flags: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::AccelStructPrebuildInfo> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn create_accel_struct(&self, _level: vesuvite_gpu_abi::AccelStructLevel, _buffer: BufferId, _offset: u64, _size: u64) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::AccelStructHandle> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn destroy_accel_struct(&self, _accel: vesuvite_gpu_abi::AccelStructHandle) {}
    fn accel_struct_gpu_address(&self, _accel: vesuvite_gpu_abi::AccelStructHandle) -> u64 { 0 }
    fn cmd_build_accel_struct(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::AccelStructHandle, _src: Option<vesuvite_gpu_abi::AccelStructHandle>, _inputs: &vesuvite_gpu_abi::AccelStructInputs, _flags: u32, _scratch_va: u64, _postbuild: Option<(BufferId, u64)>) {}
    fn cmd_copy_accel_struct(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::AccelStructHandle, _src: vesuvite_gpu_abi::AccelStructHandle, _mode: vesuvite_gpu_abi::AccelStructCopyMode) {}
    fn cmd_emit_accel_struct_postbuild_info(&self, _cmd: CmdListHandle, _accel: vesuvite_gpu_abi::AccelStructHandle, _kind: vesuvite_gpu_abi::RtPostbuildInfoKind, _dst: BufferId, _dst_offset: u64) {}
    fn cmd_write_accel_struct_compacted_sizes(&self, _cmd: CmdListHandle, _accels: &[vesuvite_gpu_abi::AccelStructHandle], _dst: BufferId, _dst_offset: u64) {}
    fn hdr_display_info(&self) -> Option<[f32; 3]> { None }
    fn create_swapchain(&self, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::SwapchainHandle> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn resize_swapchain(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> vesuvite_gpu_abi::BackendResult<()> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn destroy_swapchain(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) {}
    fn swapchain_acquire_next(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> vesuvite_gpu_abi::BackendResult<(u32, vesuvite_gpu_abi::ImageId)> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn swapchain_bind_writer(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle, _image_index: u32, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn swapchain_present(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle, _image_index: u32, _tearing: bool, _frame_id: u64) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PresentStatus> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn swapchain_client_size(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> Option<[u32; 2]> { None }
    fn swapchain_dpi(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> Option<(u32, u32)> { None }
    fn swapchain_toggle_fullscreen(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) {}
    fn upscaler_prepare(&self) -> vesuvite_gpu_abi::UpscalerCaps { vesuvite_gpu_abi::UpscalerCaps::default() }
    fn upscaler_create(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::UpscalerCreateDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::UpscalerHandle> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn upscaler_evaluate(&self, _cmd: CmdListHandle, _handle: vesuvite_gpu_abi::UpscalerHandle, _eval: &vesuvite_gpu_abi::UpscalerEvalDesc) -> vesuvite_gpu_abi::BackendResult<()> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn upscaler_destroy(&self, _handle: vesuvite_gpu_abi::UpscalerHandle) {}
    fn framegen_caps(&self) -> vesuvite_gpu_abi::FrameGenCaps { vesuvite_gpu_abi::FrameGenCaps::default() }
    fn framegen_create(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::FrameGenCreateDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::FrameGenHandle> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn framegen_evaluate(&self, _cmd: CmdListHandle, _handle: vesuvite_gpu_abi::FrameGenHandle, _eval: &vesuvite_gpu_abi::FrameGenEvalDesc) -> vesuvite_gpu_abi::BackendResult<()> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn framegen_destroy(&self, _handle: vesuvite_gpu_abi::FrameGenHandle) {}
    fn reflex_set_sleep_mode(&self, _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>, _low_latency: bool, _boost: bool, _min_interval_us: u32) -> bool { false }
    fn reflex_sleep(&self, _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>, _frame_id: u64) -> bool { false }
    fn reflex_set_marker(&self, _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>, _frame_id: u64, _kind: vesuvite_gpu_abi::LatencyMarkerKind) -> bool { false }
}

#[derive(Clone, Copy)]
struct MockShadowEntry {
    gpu_base: u64,
    start: u64,
    ptr: usize,
    generation: u64,
    fed: bool,
}

#[derive(Default)]
struct MockInputEnv {
    shadows: std::collections::BTreeMap<u64, MockShadowEntry>,
    memo_gen: u64,
    last_seq: u64,
    last_frame: u64,
    resolve_shadow_calls: u64,
    refresh_calls: u64,
    used_again_calls: u64,
}

impl MockInputEnv {
    fn new() -> Self {
        Self::default()
    }

    fn set_shadow(&mut self, guest_addr: u64, gpu_base: u64, ptr: usize, generation: u64, fed: bool) {
        self.shadows.insert(guest_addr, MockShadowEntry { gpu_base, start: guest_addr, ptr, generation, fed });
    }
}

impl InputEnv for MockInputEnv {
    fn sync_memo(&mut self, _memo: &mut LinuxMemo, seq: u64, frame: u64) -> u64 {
        if seq != self.last_seq || frame != self.last_frame {
            self.last_seq = seq;
            self.last_frame = frame;
            self.memo_gen = self.memo_gen.wrapping_add(1);
        }
        self.memo_gen
    }

    fn memo_gen(&self, _memo: &LinuxMemo) -> u64 {
        self.memo_gen
    }

    fn peek_shadow(&mut self, _memo: &LinuxMemo, address: u64, _size: u64) -> Option<(usize, u64)> {
        self.shadows.get(&address).map(|e| (e.ptr, e.generation))
    }

    fn resolve_shadow(&mut self, _memo: &mut LinuxMemo, address: u64, _size: u64) -> Option<ResolvedShadowHit> {
        self.resolve_shadow_calls += 1;
        let e = *self.shadows.get(&address)?;
        Some(ResolvedShadowHit {
            gpu: e.gpu_base + (address - e.start),
            ptr: e.ptr,
            generation: e.generation,
            fed: e.fed,
            shadow: None,
        })
    }

    fn refresh_shadow(
        &mut self,
        _shadow: Option<&Arc<crate::shadow::Shadow>>,
        _meta: ResolvedShadowMeta,
        _list: &HostList,
        _who: Who,
    ) {
        self.refresh_calls += 1;
    }

    fn used_again_shadow(&mut self, _shadow: Option<&Arc<crate::shadow::Shadow>>, _meta: ResolvedShadowMeta) {
        self.used_again_calls += 1;
    }
}

#[test]
fn pending_record_flush_golden() {
    let backend = MockDrawBackend::new();
    let cmd = CmdListHandle::from_parts(1, 1);
    let list = HostList::new(cmd);
    let mut state = State::default();
    let mut env = MockInputEnv::new();
    env.set_shadow(0x1000, 0xA000_0000, 0x11, 1, false);
    env.set_shadow(0x2000, 0xB000_0000, 0x22, 1, false);

    state.set_vertex_buffers(0, &[VertexView { address: 0x1000, size: 128, stride: 16 }]);
    state.set_index_buffer(Some(&IndexView { address: 0x2000, size: 64, format: 42 }));

    assert!(state.prepare_inputs_with(&backend, &list, cmd, false, 0b1, 1, 1, 1, &mut env));
    assert!(state.flush_draw_call(&backend, cmd, DrawCall::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 }));
    assert!(state.pending.is_empty());
    let ops = backend.take_ops();
    assert_eq!(ops.len(), 1);
    assert_eq!(
        ops[0],
        RecordedOp::RecordDraw(RecordedDraw {
            cmd,
            vertex_buffers: Some((0, vec![VertexBufferView { buffer_location: 0xA000_0000, size_in_bytes: 128, stride_in_bytes: 16 }])),
            index_buffer: None,
            call: DrawCall::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
        })
    );

    assert!(state.prepare_inputs_with(&backend, &list, cmd, true, 0b1, 1, 1, 1, &mut env));
    assert!(state.flush_draw_call(&backend, cmd, DrawCall::DrawIndexed { index_count: 6, instance_count: 2, start_index: 0, base_vertex: -1, start_instance: 0 }));
    let ops = backend.take_ops();
    assert_eq!(ops.len(), 1);
    assert_eq!(
        ops[0],
        RecordedOp::RecordDraw(RecordedDraw {
            cmd,
            vertex_buffers: None,
            index_buffer: Some(Some(IndexBufferView { buffer_location: 0xB000_0000, size_in_bytes: 64, format: DxgiFormat(42) })),
            call: DrawCall::DrawIndexed { index_count: 6, instance_count: 2, start_index: 0, base_vertex: -1, start_instance: 0 },
        })
    );

    assert!(state.flush_draw_call(&backend, cmd, DrawCall::Dispatch { x: 4, y: 2, z: 1 }));
    let ops = backend.take_ops();
    assert_eq!(ops.len(), 1);
    assert_eq!(
        ops[0],
        RecordedOp::RecordDraw(RecordedDraw {
            cmd,
            vertex_buffers: None,
            index_buffer: None,
            call: DrawCall::Dispatch { x: 4, y: 2, z: 1 },
        })
    );

    assert!(state.flush_draw_call(&backend, cmd, DrawCall::DispatchMesh { x: 8, y: 1, z: 1 }));
    let ops = backend.take_ops();
    assert_eq!(ops.len(), 1);
    assert!(matches!(ops[0], RecordedOp::RecordDraw(ref r) if r.call == DrawCall::DispatchMesh { x: 8, y: 1, z: 1 }));

    state.flush_pending_none(&backend, cmd);
    assert!(backend.take_ops().is_empty());

    state.pending.stage_index_buffer(None);
    state.flush_pending_none(&backend, cmd);
    backend.cmd_execute_indirect(cmd, vesuvite_gpu_abi::CmdSigHandle(std::num::NonZeroU64::new(1).unwrap()), 1, BufferId::from_parts(1, 1), 0, None);
    let ops = backend.take_ops();
    assert_eq!(ops.len(), 2);
    assert!(matches!(ops[0], RecordedOp::RecordDraw(ref r) if r.index_buffer == Some(None) && r.call == DrawCall::None));
    assert_eq!(ops[1], RecordedOp::ExecuteIndirect { cmd, direct: false });

    state.set_index_buffer(None);
    state.set_vertex_buffers(0, &[VertexView { address: 0x1000, size: 64, stride: 16 }]);
    assert!(!state.prepare_inputs_with(&backend, &list, cmd, true, 0b1, 1, 1, 1, &mut env));
    assert!(state.pending.is_empty());
    let ops = backend.take_ops();
    assert_eq!(ops.len(), 1);
    assert_eq!(
        ops[0],
        RecordedOp::RecordDraw(RecordedDraw {
            cmd,
            vertex_buffers: Some((0, vec![VertexBufferView { buffer_location: 0xA000_0000, size_in_bytes: 64, stride_in_bytes: 16 }])),
            index_buffer: None,
            call: DrawCall::None,
        })
    );

    state.enter_list(list.id() + 99, 1);
    assert!(state.pending.is_empty());
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "pending DrawRecord must be flushed")]
fn enter_list_panics_on_unflushed_pending_state() {
    let mut state = State::default();
    state.enter_list(1, 1);
    state.pending.stage_index_buffer(None);
    state.enter_list(2, 1);
}

#[test]
fn resolution_reused_across_lists_for_shadow_inputs() {
    let backend = MockDrawBackend::new();
    let list1 = HostList::new(CmdListHandle::from_parts(1, 1));
    let list2 = HostList::new(CmdListHandle::from_parts(2, 1));
    let mut state = State::default();
    let mut env = MockInputEnv::new();
    env.set_shadow(0x1000, 0xA000_0000, 0x101, 1, false);
    env.set_shadow(0x2000, 0xB000_0000, 0x202, 1, false);

    state.set_vertex_buffers(0, &[VertexView { address: 0x1000, size: 128, stride: 16 }]);
    state.set_index_buffer(Some(&IndexView { address: 0x2000, size: 64, format: 42 }));

    state.enter_list(list1.id(), 1);
    assert!(state.prepare_inputs_with(&backend, &list1, list1.unnamed(), true, 0b1, 1, 1, 1, &mut env));
    assert!(state.flush_draw_call(&backend, list1.unnamed(), DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 }));
    assert_eq!(env.resolve_shadow_calls, 2);
    assert_eq!(env.refresh_calls, 2);
    let ops1 = backend.take_ops();
    assert_eq!(ops1.len(), 1);
    assert!(matches!(ops1[0], RecordedOp::RecordDraw(ref r) if r.vertex_buffers.is_some() && r.index_buffer.is_some()));

    assert!(state.prepare_inputs_with(&backend, &list1, list1.unnamed(), true, 0b1, 1, 1, 1, &mut env));
    assert!(state.flush_draw_call(&backend, list1.unnamed(), DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 }));
    assert_eq!(env.resolve_shadow_calls, 2);
    assert_eq!(env.refresh_calls, 2);
    assert_eq!(env.used_again_calls, 2);
    let ops1b = backend.take_ops();
    assert!(matches!(ops1b[0], RecordedOp::RecordDraw(ref r) if r.vertex_buffers.is_none() && r.index_buffer.is_none()));

    state.enter_list(list2.id(), 1);
    assert!(state.prepare_inputs_with(&backend, &list2, list2.unnamed(), true, 0b1, 1, 1, 1, &mut env));
    assert!(state.flush_draw_call(&backend, list2.unnamed(), DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 }));
    assert_eq!(env.resolve_shadow_calls, 2);
    assert_eq!(env.refresh_calls, 4);
    let ops2 = backend.take_ops();
    assert_eq!(ops2.len(), 1);
    assert!(matches!(ops2[0], RecordedOp::RecordDraw(ref r) if r.vertex_buffers.is_some() && r.index_buffer.is_some()));

    assert!(state.prepare_inputs_with(&backend, &list2, list2.unnamed(), true, 0b1, 1, 1, 1, &mut env));
    assert!(state.flush_draw_call(&backend, list2.unnamed(), DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 }));
    assert_eq!(env.resolve_shadow_calls, 2);
    assert_eq!(env.refresh_calls, 4);
    assert_eq!(env.used_again_calls, 4);
    let ops2b = backend.take_ops();
    assert!(matches!(ops2b[0], RecordedOp::RecordDraw(ref r) if r.vertex_buffers.is_none() && r.index_buffer.is_none()));
}

#[test]
fn same_list_reemits_and_refreshes_after_opened_change_when_views_change() {
    let backend = MockDrawBackend::new();
    let list = HostList::new(CmdListHandle::from_parts(6, 1));
    let mut state = State::default();
    let mut env = MockInputEnv::new();
    env.set_shadow(0x1000, 0xA100_0000, 0x11, 1, false);
    env.set_shadow(0x2000, 0xB100_0000, 0x22, 1, false);

    state.set_vertex_buffers(0, &[VertexView { address: 0x1000, size: 128, stride: 16 }]);
    state.set_index_buffer(Some(&IndexView { address: 0x2000, size: 64, format: 42 }));

    assert!(state.prepare_inputs_with(&backend, &list, list.unnamed(), true, 0b1, 1, 1, 1, &mut env));
    assert!(state.flush_draw_call(&backend, list.unnamed(), DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 }));
    assert_eq!(env.resolve_shadow_calls, 2);
    assert_eq!(env.refresh_calls, 2);
    let _ = backend.take_ops();

    env.set_shadow(0x1000, 0xA200_0000, 0x11, 1, false);
    env.set_shadow(0x2000, 0xB200_0000, 0x22, 1, false);

    assert!(state.prepare_inputs_with(&backend, &list, list.unnamed(), true, 0b1, 1, 1, 2, &mut env));
    assert!(state.flush_draw_call(&backend, list.unnamed(), DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 }));
    assert_eq!(env.resolve_shadow_calls, 4);
    assert_eq!(env.refresh_calls, 4);
    let ops = backend.take_ops();
    assert_eq!(ops.len(), 1);
    assert_eq!(
        ops[0],
        RecordedOp::RecordDraw(RecordedDraw {
            cmd: list.unnamed(),
            vertex_buffers: Some((0, vec![VertexBufferView { buffer_location: 0xA200_0000, size_in_bytes: 128, stride_in_bytes: 16 }])),
            index_buffer: Some(Some(IndexBufferView { buffer_location: 0xB200_0000, size_in_bytes: 64, format: DxgiFormat(42) })),
            call: DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 },
        })
    );
}

#[test]
fn same_list_refreshes_and_skips_reemit_after_opened_change_when_views_equal() {
    let backend = MockDrawBackend::new();
    let list = HostList::new(CmdListHandle::from_parts(7, 1));
    let mut state = State::default();
    let mut env = MockInputEnv::new();
    env.set_shadow(0x1000, 0xA100_0000, 0x11, 1, false);
    env.set_shadow(0x2000, 0xB100_0000, 0x22, 1, false);

    state.set_vertex_buffers(0, &[VertexView { address: 0x1000, size: 128, stride: 16 }]);
    state.set_index_buffer(Some(&IndexView { address: 0x2000, size: 64, format: 42 }));

    assert!(state.prepare_inputs_with(&backend, &list, list.unnamed(), true, 0b1, 1, 1, 1, &mut env));
    assert!(state.flush_draw_call(&backend, list.unnamed(), DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 }));
    assert_eq!(env.resolve_shadow_calls, 2);
    assert_eq!(env.refresh_calls, 2);
    let _ = backend.take_ops();

    assert!(state.prepare_inputs_with(&backend, &list, list.unnamed(), true, 0b1, 1, 1, 2, &mut env));
    assert!(state.flush_draw_call(&backend, list.unnamed(), DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 }));
    assert_eq!(env.resolve_shadow_calls, 4);
    assert_eq!(env.refresh_calls, 4);
    let ops = backend.take_ops();
    assert_eq!(ops.len(), 1);
    assert!(matches!(ops[0], RecordedOp::RecordDraw(ref r) if r.vertex_buffers.is_none() && r.index_buffer.is_none()));
}

#[test]
fn same_list_reemits_after_backing_change() {
    let backend = MockDrawBackend::new();
    let list = HostList::new(CmdListHandle::from_parts(8, 1));
    let mut state = State::default();
    let mut env = MockInputEnv::new();
    env.set_shadow(0x1000, 0xA100_0000, 0x11, 1, false);
    env.set_shadow(0x2000, 0xB100_0000, 0x22, 1, false);

    state.set_vertex_buffers(0, &[VertexView { address: 0x1000, size: 128, stride: 16 }]);
    state.set_index_buffer(Some(&IndexView { address: 0x2000, size: 64, format: 42 }));

    assert!(state.prepare_inputs_with(&backend, &list, list.unnamed(), true, 0b1, 1, 1, 1, &mut env));
    assert!(state.flush_draw_call(&backend, list.unnamed(), DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 }));
    let _ = backend.take_ops();

    env.set_shadow(0x1000, 0xA500_0000, 0x11, 2, false);
    assert!(state.prepare_inputs_with(&backend, &list, list.unnamed(), true, 0b1, 1, 1, 1, &mut env));
    assert!(state.flush_draw_call(&backend, list.unnamed(), DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 }));
    let ops = backend.take_ops();
    assert_eq!(ops.len(), 1);
    assert_eq!(
        ops[0],
        RecordedOp::RecordDraw(RecordedDraw {
            cmd: list.unnamed(),
            vertex_buffers: Some((0, vec![VertexBufferView { buffer_location: 0xA500_0000, size_in_bytes: 128, stride_in_bytes: 16 }])),
            index_buffer: None,
            call: DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 },
        })
    );

    env.set_shadow(0x2000, 0xB600_0000, 0x99, 2, false);
    assert!(state.prepare_inputs_with(&backend, &list, list.unnamed(), true, 0b1, 1, 1, 1, &mut env));
    assert!(state.flush_draw_call(&backend, list.unnamed(), DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 }));
    let ops = backend.take_ops();
    assert_eq!(ops.len(), 1);
    assert_eq!(
        ops[0],
        RecordedOp::RecordDraw(RecordedDraw {
            cmd: list.unnamed(),
            vertex_buffers: None,
            index_buffer: Some(Some(IndexBufferView { buffer_location: 0xB600_0000, size_in_bytes: 64, format: DxgiFormat(42) })),
            call: DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 },
        })
    );
}

#[test]
fn refresh_cadence_unchanged() {
    let backend = MockDrawBackend::new();
    let list1 = HostList::new(CmdListHandle::from_parts(9, 1));
    let list2 = HostList::new(CmdListHandle::from_parts(10, 1));
    let mut state = State::default();
    let mut env = MockInputEnv::new();
    env.set_shadow(0x1000, 0xA100_0000, 0x11, 1, false);
    env.set_shadow(0x1100, 0xA110_0000, 0x12, 1, true);
    env.set_shadow(0x2000, 0xB100_0000, 0x22, 1, false);

    state.set_vertex_buffers(
        0,
        &[
            VertexView { address: 0x1000, size: 128, stride: 16 },
            VertexView { address: 0x1100, size: 64, stride: 8 },
        ],
    );
    state.set_index_buffer(Some(&IndexView { address: 0x2000, size: 64, format: 42 }));

    let steps: &[(usize, u64, u64, u64, bool, bool)] = &[
        (0, 1, 1, 1, true, false),
        (0, 1, 1, 1, true, false),
        (0, 1, 1, 1, false, false),
        (0, 2, 1, 1, true, false),
        (0, 2, 1, 1, true, false),
        (0, 2, 2, 1, true, false),
        (0, 2, 2, 2, true, false),
        (1, 2, 2, 2, true, false),
        (1, 2, 2, 2, true, false),
        (1, 2, 2, 2, true, true),
        (1, 2, 2, 2, true, false),
    ];

    let mut golden_vb_bound: Option<(u64, u64, u64, u64)> = None;
    let mut golden_ib_bound: Option<(u64, u64, u64, u64)> = None;
    let mut golden_refreshes = 0u64;
    let mut golden_used_again = 0u64;
    let mut prev_list_id = 0u64;
    let lists = [&list1, &list2];

    for &(li, seq, frame, opened, indexed, change_vb) in steps {
        let list = lists[li];
        let lid = list.id();
        if lid != prev_list_id {
            state.enter_list(lid, seq);
            golden_vb_bound = None;
            golden_ib_bound = None;
            prev_list_id = lid;
        }
        if change_vb {
            state.set_vertex_buffers(
                0,
                &[
                    VertexView { address: 0x1000, size: 256, stride: 16 },
                    VertexView { address: 0x1100, size: 64, stride: 8 },
                ],
            );
            golden_vb_bound = None;
        }
        let key = (lid, seq, frame, opened);
        if golden_vb_bound == Some(key) {
            golden_used_again += 1;
        } else {
            golden_refreshes += 2;
            golden_vb_bound = Some(key);
        }
        if indexed {
            if golden_ib_bound == Some(key) {
                golden_used_again += 1;
            } else {
                golden_refreshes += 1;
                golden_ib_bound = Some(key);
            }
        }
        assert!(state.prepare_inputs_with(&backend, list, list.unnamed(), indexed, 0b11, seq, frame, opened, &mut env));
        let _ = state.flush_draw_call(&backend, list.unnamed(), DrawCall::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 });
        assert_eq!(env.refresh_calls, golden_refreshes, "step ({li}, {seq}, {frame}, {opened}, {indexed}, {change_vb})");
        assert_eq!(env.used_again_calls, golden_used_again, "step ({li}, {seq}, {frame}, {opened}, {indexed}, {change_vb})");
    }
}

struct CollidingMemoEnv {
    shadows: std::collections::HashMap<u64, MockShadowEntry>,
    slots: Vec<Option<(u64, u64)>>,
    memo_gen: u64,
    resolve_shadow_calls: u64,
    refresh_calls: u64,
    used_again_calls: u64,
}

impl CollidingMemoEnv {
    fn new() -> Self {
        Self {
            shadows: std::collections::HashMap::new(),
            slots: vec![None; LINUX_MEMO_SLOTS],
            memo_gen: 1,
            resolve_shadow_calls: 0,
            refresh_calls: 0,
            used_again_calls: 0,
        }
    }

    fn set_shadow(&mut self, addr: u64, gpu_base: u64, ptr: usize, generation: u64) {
        self.shadows.insert(addr, MockShadowEntry { start: addr, gpu_base, ptr, generation, fed: false });
    }
}

impl InputEnv for CollidingMemoEnv {
    fn sync_memo(&mut self, _memo: &mut LinuxMemo, _seq: u64, _frame: u64) -> u64 {
        self.memo_gen
    }

    fn memo_gen(&self, _memo: &LinuxMemo) -> u64 {
        self.memo_gen
    }

    fn peek_shadow(&mut self, _memo: &LinuxMemo, address: u64, size: u64) -> Option<(usize, u64)> {
        let i = LinuxMemo::slot_index(address, size);
        match self.slots[i] {
            Some((a, l)) if a == address && l == size => self.shadows.get(&address).map(|e| (e.ptr, e.generation)),
            _ => None,
        }
    }

    fn resolve_shadow(&mut self, _memo: &mut LinuxMemo, address: u64, size: u64) -> Option<ResolvedShadowHit> {
        self.resolve_shadow_calls += 1;
        let i = LinuxMemo::slot_index(address, size);
        if !matches!(self.slots[i], Some((a, l)) if a == address && l == size) {
            self.slots[i] = Some((address, size));
            self.memo_gen = self.memo_gen.wrapping_add(1);
        }
        let e = *self.shadows.get(&address)?;
        Some(ResolvedShadowHit {
            gpu: e.gpu_base + (address - e.start),
            ptr: e.ptr,
            generation: e.generation,
            fed: e.fed,
            shadow: None,
        })
    }

    fn refresh_shadow(&mut self, _shadow: Option<&Arc<crate::shadow::Shadow>>, _meta: ResolvedShadowMeta, _list: &HostList, _who: Who) {
        self.refresh_calls += 1;
    }

    fn used_again_shadow(&mut self, _shadow: Option<&Arc<crate::shadow::Shadow>>, _meta: ResolvedShadowMeta) {
        self.used_again_calls += 1;
    }
}

#[test]
fn refresh_cadence_holds_under_linux_memo_slot_collisions() {
    assert_eq!(LinuxMemo::slot_index(0x100c0, 128), 5);
    assert_eq!(LinuxMemo::slot_index(0x10300, 128), 5);

    let backend = MockDrawBackend::new();
    let list = HostList::new(CmdListHandle::from_parts(11, 1));
    let mut state = State::default();
    let mut env = CollidingMemoEnv::new();
    env.set_shadow(0x100c0, 0xC100_0000, 0x101, 1);
    env.set_shadow(0x10300, 0xC200_0000, 0x202, 1);

    state.set_vertex_buffers(
        0,
        &[
            VertexView { address: 0x100c0, size: 128, stride: 16 },
            VertexView { address: 0x10300, size: 128, stride: 16 },
        ],
    );
    state.set_index_buffer(Some(&IndexView { address: 0x100c0, size: 128, format: 42 }));

    assert!(state.prepare_inputs_with(&backend, &list, list.unnamed(), true, 0b11, 1, 1, 1, &mut env));
    assert!(state.flush_draw_call(&backend, list.unnamed(), DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 }));
    assert_eq!(env.refresh_calls, 3);
    assert_eq!(env.used_again_calls, 0);
    let _ = backend.take_ops();

    assert!(state.prepare_inputs_with(&backend, &list, list.unnamed(), true, 0b11, 1, 1, 1, &mut env));
    assert!(state.flush_draw_call(&backend, list.unnamed(), DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 }));
    assert!(env.resolve_shadow_calls > 3);
    assert_eq!(env.refresh_calls, 3);
    assert_eq!(env.used_again_calls, 3);
    let ops = backend.take_ops();
    assert!(matches!(ops[0], RecordedOp::RecordDraw(ref r) if r.vertex_buffers.is_none() && r.index_buffer.is_none()));

    assert!(state.prepare_inputs_with(&backend, &list, list.unnamed(), true, 0b11, 1, 1, 2, &mut env));
    assert!(state.flush_draw_call(&backend, list.unnamed(), DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 }));
    assert_eq!(env.refresh_calls, 6);
    assert_eq!(env.used_again_calls, 3);
}

fn view_slot() -> Box<[u8; 128]> {
    Box::new([0; 128])
}

fn bind_targets(state: &mut State, list: &HostList, targets: &[u64], depth: u64) {
    state.targets = targets.iter().map(|&handle| crate::descriptor::TargetRef::rtv(handle)).collect();
    state.depth = crate::descriptor::TargetRef::dsv(depth);
    state.apply_targets_with(&MockDrawBackend::new(), list);
}

#[test]
fn unresolvable_nonzero_rtv_poisons_the_list() {
    let list = HostList::new(CmdListHandle::from_parts(230, 1));
    let mut state = State::default();
    let unrecorded = view_slot();
    bind_targets(&mut state, &list, &[0, unrecorded.as_ptr() as u64], 0);
    assert_eq!(list.fault(), Some(crate::host::RecordFault::MissingColor { slot: 1 }));
    assert!(state.target_views.is_empty(), "no color view resolved, so none is bound");

    let list = HostList::new(CmdListHandle::from_parts(231, 1));
    let depth_view = view_slot();
    crate::descriptor::create_dsv(std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null(), depth_view.as_ptr() as u64);
    bind_targets(&mut state, &list, &[depth_view.as_ptr() as u64], 0);
    assert_eq!(list.fault(), Some(crate::host::RecordFault::MissingColor { slot: 0 }), "a depth record is no render target view");
}

#[test]
fn described_null_rtv_and_dsv_at_nonzero_handle_do_not_poison() {
    const TEXTURE_2D_RTV: [u32; 6] = [28, 4, 0, 0, 0, 0];
    const TEXTURE_2D_DSV: [u32; 6] = [45, 3, 0, 0, 0, 0];
    let list = HostList::new(CmdListHandle::from_parts(236, 1));
    let mut state = State::default();
    let (color, depth) = (view_slot(), view_slot());
    crate::descriptor::create_rtv(std::ptr::null_mut(), std::ptr::null_mut(), &TEXTURE_2D_RTV, color.as_ptr() as u64);
    crate::descriptor::create_dsv(std::ptr::null_mut(), std::ptr::null_mut(), &TEXTURE_2D_DSV, depth.as_ptr() as u64);
    bind_targets(&mut state, &list, &[color.as_ptr() as u64], depth.as_ptr() as u64);
    assert_eq!(list.fault(), None, "a described null view is a legal null binding");
    assert!(state.target_views.is_empty(), "a trailing null target binds nothing");
    assert!(state.depth_view.is_none());
    assert!(state.target_resources.is_empty() && state.depth_resource == 0);

    bind_targets(&mut state, &list, &[color.as_ptr() as u64, 0], 0);
    assert_eq!(list.fault(), None);
}

#[test]
fn zero_rtv_handle_is_a_legal_gap() {
    let list = HostList::new(CmdListHandle::from_parts(232, 1));
    let mut state = State::default();
    bind_targets(&mut state, &list, &[0, 0], 0);
    assert_eq!(list.fault(), None);
    bind_targets(&mut state, &list, &[], 0);
    assert_eq!(list.fault(), None, "no targets and no depth is a legal state");
}

#[test]
fn unresolvable_dsv_poisons_the_list() {
    let list = HostList::new(CmdListHandle::from_parts(233, 1));
    let mut state = State::default();
    let unrecorded = view_slot();
    bind_targets(&mut state, &list, &[], unrecorded.as_ptr() as u64);
    assert_eq!(list.fault(), Some(crate::host::RecordFault::MissingDepth));
    assert!(state.depth_view.is_none());

    let list = HostList::new(CmdListHandle::from_parts(234, 1));
    let color_view = view_slot();
    crate::descriptor::create_rtv(std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null(), color_view.as_ptr() as u64);
    bind_targets(&mut state, &list, &[], color_view.as_ptr() as u64);
    assert_eq!(list.fault(), Some(crate::host::RecordFault::MissingDepth), "a color record is no depth view");
}

#[test]
fn zero_dsv_handle_is_legal_no_depth() {
    let list = HostList::new(CmdListHandle::from_parts(235, 1));
    let mut state = State::default();
    bind_targets(&mut state, &list, &[0], 0);
    assert_eq!(list.fault(), None);
    assert!(state.depth_view.is_none());
}

#[test]
fn optional_budget_lookup_never_poisons_the_list() {
    let cmd = CmdListHandle::from_parts(241, 1);
    let list = HostList::new(cmd);
    let _ = list.indirect_budget_va();
    assert_eq!(list.fault_with(None), None, "the diagnostics-only lookup stays optional");
    list.release();
}

fn fault_count(subsystem: &str, name: &str) -> u64 {
    vesuvite_core::faults::snapshot()
        .into_iter()
        .find(|r| r.subsystem == subsystem && r.name == name)
        .map_or(0, |r| r.count)
}

#[test]
fn unresolved_pipeline_read_vb_refuses_draw_without_staging_zero_va() {
    let backend = MockDrawBackend::new();
    let cmd = CmdListHandle::from_parts(250, 1);
    let list = HostList::new(cmd);
    let mut state = State::default();
    let mut env = MockInputEnv::new();
    let before = fault_count("gpu.draw", "unresolved_vb");

    state.set_vertex_buffers(0, &[VertexView { address: 0xDEAD_0000, size: 128, stride: 16 }]);
    assert!(!state.prepare_inputs_with(&backend, &list, cmd, false, 0b1, 1, 1, 1, &mut env));
    assert!(state.pending.is_empty());
    assert!(fault_count("gpu.draw", "unresolved_vb") > before);
    assert_eq!(list.fault_with(None), None);
    assert_eq!(backend.take_ops(), []);

    env.set_shadow(0x1000, 0xA000_0000, 0x11, 1, false);
    state.set_vertex_buffers(
        0,
        &[
            VertexView { address: 0x1000, size: 128, stride: 16 },
            VertexView { address: 0xDEAD_1000, size: 64, stride: 8 },
        ],
    );
    assert!(state.prepare_inputs_with(&backend, &list, cmd, false, 0b01, 1, 1, 1, &mut env));
    assert!(state.flush_draw_call(&backend, cmd, DrawCall::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 }));
    let _ = backend.take_ops();

    let before_second = fault_count("gpu.draw", "unresolved_vb");
    assert!(!state.prepare_inputs_with(&backend, &list, cmd, false, 0b11, 1, 1, 1, &mut env));
    assert!(state.pending.is_empty());
    assert!(fault_count("gpu.draw", "unresolved_vb") > before_second);
    assert_eq!(backend.take_ops(), []);
}

#[test]
fn unresolved_non_pipeline_read_vb_does_not_refuse_draw() {
    let backend = MockDrawBackend::new();
    let cmd = CmdListHandle::from_parts(251, 1);
    let list = HostList::new(cmd);
    let mut state = State::default();
    let mut env = MockInputEnv::new();
    env.set_shadow(0x1000, 0xA000_0000, 0x11, 1, false);

    state.set_vertex_buffers(
        0,
        &[
            VertexView { address: 0x1000, size: 128, stride: 16 },
            VertexView { address: 0xDEAD_2000, size: 64, stride: 8 },
        ],
    );
    assert!(state.prepare_inputs_with(&backend, &list, cmd, false, 0b01, 1, 1, 1, &mut env));
    assert_eq!(list.fault_with(None), None);
    assert!(state.flush_draw_call(&backend, cmd, DrawCall::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 }));
    let ops = backend.take_ops();
    assert_eq!(ops.len(), 1);
    assert_eq!(
        ops[0],
        RecordedOp::RecordDraw(RecordedDraw {
            cmd,
            vertex_buffers: Some((
                0,
                vec![
                    VertexBufferView { buffer_location: 0xA000_0000, size_in_bytes: 128, stride_in_bytes: 16 },
                    VertexBufferView::default(),
                ],
            )),
            index_buffer: None,
            call: DrawCall::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
        })
    );

    assert!(state.prepare_inputs_with(&backend, &list, cmd, false, 0, 1, 1, 1, &mut env));
    assert!(state.flush_draw_call(&backend, cmd, DrawCall::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 }));
    let _ = backend.take_ops();
}

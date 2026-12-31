//! Allocation regression tests ensuring steady overlay compose recording, planning, and HUD frame hooks allocate zero bytes.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use vesuvite_gpu::backend::install_backend;
use vesuvite_gpu::overlay::compose::{
    ComposeState, LAYER_COUNT, LayerView, OverlayImageHandle, enter_present, on_presented, plan, record_steady,
    record_steady_for_fg,
};
use vesuvite_gpu::overlay::ui::geom::IRect;
use vesuvite_gpu::overlay::ui::surface::{Frame, OutputKey, Surface};
use vesuvite_gpu::overlay::{Layer, hud, perf, present_surface, withdraw};
use vesuvite_gpu_abi::{
    AccelStructCopyMode, AccelStructHandle, AccelStructInputs, AccelStructLevel, AccelStructPrebuildInfo,
    BackendError, BackendResult, Box3d, BufferBarrier, BufferId, CardComparePassDesc, CardFetchPassDesc, CbvDesc,
    ClearValue, CmdListHandle, CmdSigHandle, ComputePipelineDesc, CountPiece, CountSum, DescHeapHandle, DescHeapInfo,
    DescHeapKind, DeviceCapabilities, DsvDesc, DxgiFormat, FenceHandle, FrameGenCaps, FrameGenCreateDesc,
    FrameGenEvalDesc, FrameGenHandle, GlobalBarrier, GraphicsPipelineDesc, HeapId, HostBackend, ImageId,
    IndexBufferView, IndirectClampParams, IndirectKind, LatencyMarkerKind, LegacyBarrier, MemoryKind, MemoryPool,
    PipelineId, PlacedSubresourceFootprint, PresentStatus, QueryKind, QueryPoolHandle, QueryRefusals, QueueKind, Rect,
    ResourceDesc, RtInstancesPassDesc, RtPostbuildInfoKind, RtTrianglesPassDesc, RtvDesc, SamplerDesc, SparseBindOp,
    StreamedAllocInfo, StreamedStats, SwapchainHandle, TextureBarrier, TextureCopyLocation, UpscalerCaps,
    UpscalerCreateDesc, UpscalerEvalDesc, UpscalerHandle, VertexBufferView, VideoMemoryInfo, Viewport,
};

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn allocs() -> usize {
    ALLOC_COUNT.load(Ordering::SeqCst)
}

static CREATE_IMAGE_CALLS: AtomicUsize = AtomicUsize::new(0);
static CREATE_BUFFER_CALLS: AtomicUsize = AtomicUsize::new(0);
static CLEAR_RTV_CALLS: AtomicUsize = AtomicUsize::new(0);
static COPY_REGION_CALLS: AtomicUsize = AtomicUsize::new(0);
static BARRIER_CALLS: AtomicUsize = AtomicUsize::new(0);
static PRESENT_PLANE_CALLS: AtomicUsize = AtomicUsize::new(0);

struct ZeroAllocFakeBackend {
    next_img: AtomicU32,
    next_buf: AtomicU32,
    staging: Box<[u8; 65_536]>,
}

impl ZeroAllocFakeBackend {
    fn new() -> Self {
        Self {
            next_img: AtomicU32::new(10),
            next_buf: AtomicU32::new(20),
            staging: Box::new([0u8; 65_536]),
        }
    }
}

impl HostBackend for ZeroAllocFakeBackend {
    fn capabilities(&self) -> DeviceCapabilities { DeviceCapabilities::default() }
    fn format_supports_rt_uav(&self, _: DxgiFormat) -> bool { false }
    fn format_supports_typed_uav_load(&self, _: DxgiFormat) -> bool { false }
    fn video_memory_info(&self) -> Option<VideoMemoryInfo> { None }
    fn device_removed_reason(&self) -> Option<String> { None }
    fn set_buffer_debug_name(&self, _: BufferId, _: &str) {}
    fn set_image_debug_name(&self, _: ImageId, _: &str) {}
    fn set_pipeline_debug_name(&self, _: PipelineId, _: &str) {}
    fn flush_debug_messages(&self) {}
    fn wait_idle(&self) {}
    fn create_heap(&self, _: MemoryKind, _: MemoryPool, _: u64, _: bool) -> BackendResult<HeapId> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_heap(&self, _: HeapId) {}
    fn create_buffer(&self, _: MemoryKind, _: MemoryPool, size: u64, _: bool, _: bool) -> BackendResult<BufferId> {
        assert!(size <= self.staging.len() as u64, "staging size exceeds mock buffer");
        CREATE_BUFFER_CALLS.fetch_add(1, Ordering::Relaxed);
        Ok(BufferId::from_parts(self.next_buf.fetch_add(1, Ordering::Relaxed), 1))
    }
    fn create_placed_buffer(&self, _: HeapId, _: u64, _: u64, _: bool) -> BackendResult<BufferId> { Err(BackendError::Unsupported("mock".into())) }
    fn create_reserved_buffer(&self, _: u64, _: u32) -> BackendResult<BufferId> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_buffer(&self, _: BufferId) {}
    fn buffer_gpu_address(&self, _: BufferId) -> u64 { 0 }
    fn buffer_mapped_ptr(&self, _: BufferId) -> Option<*mut u8> {
        Some(self.staging.as_ptr().cast_mut())
    }
    fn buffer_desc(&self, _: BufferId) -> ResourceDesc { ResourceDesc::default() }
    fn queue_bind_sparse(&self, _: QueueKind, _: &[SparseBindOp], _: Option<(FenceHandle, u64)>, _: Option<(FenceHandle, u64)>) -> BackendResult<()> { Ok(()) }
    fn create_image(&self, _: MemoryPool, _: &ResourceDesc, _: u32, _: &[DxgiFormat], _: Option<ClearValue>) -> BackendResult<ImageId> {
        CREATE_IMAGE_CALLS.fetch_add(1, Ordering::Relaxed);
        Ok(ImageId::from_parts(self.next_img.fetch_add(1, Ordering::Relaxed), 1))
    }
    fn create_placed_image(&self, _: HeapId, _: u64, _: &ResourceDesc, _: u32, _: &[DxgiFormat], _: Option<ClearValue>) -> BackendResult<ImageId> { Err(BackendError::Unsupported("mock".into())) }
    fn alloc_streamed_image(&self, _: &ResourceDesc, _: u32, _: bool) -> BackendResult<(ImageId, StreamedAllocInfo)> { Err(BackendError::Unsupported("mock".into())) }
    fn streamed_allocator_stats(&self) -> Option<StreamedStats> { None }
    fn destroy_image(&self, _: ImageId) {}
    fn image_desc(&self, _: ImageId) -> ResourceDesc { ResourceDesc::default() }
    fn resource_allocation_info(&self, _: &ResourceDesc) -> (u64, u64) { (0, 0) }
    fn alias_requirements(&self, _: &ResourceDesc, _: &[DxgiFormat]) -> Option<(u64, u64, u32)> { None }
    fn copyable_footprints(&self, _: &ResourceDesc, _: u32, _: u32, _: u64, _: &mut [PlacedSubresourceFootprint]) -> u64 { 0 }
    fn create_descriptor_heap(&self, _: DescHeapKind, _: u32) -> BackendResult<(DescHeapHandle, DescHeapInfo)> { Err(BackendError::Unsupported("mock".into())) }
    fn clear_final_slots(&self, _slots: &[u32]) {}
    fn destroy_descriptor_heap(&self, _: DescHeapHandle) {}
    fn write_cbv(&self, _: DescHeapHandle, _: u32, _: &CbvDesc) {}
    fn write_srv_accel_struct(&self, _: DescHeapHandle, _: u32, _: u64) -> bool { false }
    fn write_null_srv(&self, _: DescHeapHandle, _: u32, _: u32, _: DxgiFormat) {}
    fn write_null_uav(&self, _: DescHeapHandle, _: u32, _: u32, _: DxgiFormat) {}
    fn write_sampler(&self, _: DescHeapHandle, _: u32, _: &SamplerDesc) {}
    fn create_graphics_pipeline(&self, _: &GraphicsPipelineDesc) -> BackendResult<PipelineId> { Err(BackendError::Unsupported("mock".into())) }
    fn create_compute_pipeline(&self, _: &ComputePipelineDesc) -> BackendResult<PipelineId> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_pipeline(&self, _: PipelineId) {}
    fn pipeline_cache_set_dir(&self, _: &std::path::Path) {}
    fn pipeline_cache_flush(&self) {}
    fn create_command_signature(&self, _: IndirectKind, _: u32) -> BackendResult<CmdSigHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_command_signature(&self, _: CmdSigHandle) {}
    fn create_cmd_list(&self, _: QueueKind, _: bool) -> BackendResult<CmdListHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn open_cmd_list(&self, _: CmdListHandle) -> BackendResult<()> { Ok(()) }
    fn close_cmd_list(&self, _: CmdListHandle) -> BackendResult<()> { Ok(()) }
    fn destroy_cmd_list(&self, _: CmdListHandle) {}
    fn create_helper_cmd_list(&self, _: QueueKind) -> BackendResult<CmdListHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn open_helper_cmd_list(&self, _: CmdListHandle) -> BackendResult<()> { Ok(()) }
    fn create_fence(&self, _: u64) -> BackendResult<FenceHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_fence(&self, _: FenceHandle) {}
    fn fence_completed_value(&self, _: FenceHandle) -> u64 { 0 }
    fn fence_wait_cpu(&self, _: FenceHandle, _: u64, _: u64) -> BackendResult<bool> { Ok(true) }
    fn queue_submit(&self, _: QueueKind, _: &[CmdListHandle], _: &[(FenceHandle, u64)], _: &[(FenceHandle, u64)]) -> BackendResult<()> { Ok(()) }
    fn queue_signal(&self, _: QueueKind, _: FenceHandle, _: u64) -> BackendResult<()> { Ok(()) }
    fn queue_wait(&self, _: QueueKind, _: FenceHandle, _: u64) -> BackendResult<()> { Ok(()) }
    fn queue_clock(&self, _: QueueKind) -> Option<(u64, u64)> { None }
    fn submitted_values(&self) -> [u64; 3] { [0; 3] }
    fn completed_values(&self) -> [u64; 3] { [0; 3] }
    fn cmd_barrier(&self, _: CmdListHandle, _: &[GlobalBarrier], _: &[TextureBarrier], _: &[BufferBarrier]) {
        BARRIER_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    fn cmd_legacy_barriers(&self, _: CmdListHandle, _: &[LegacyBarrier]) {}
    fn cmd_set_render_targets(&self, _: CmdListHandle, _: &[(ImageId, RtvDesc)], _: Option<(ImageId, DsvDesc)>) {}
    fn cmd_clear_rtv(&self, _: CmdListHandle, _: ImageId, _: &RtvDesc, _: [f32; 4], _: &[Rect]) {
        CLEAR_RTV_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    fn cmd_clear_dsv(&self, _: CmdListHandle, _: ImageId, _: &DsvDesc, _: u32, _: f32, _: u8, _: &[Rect]) {}
    fn cmd_set_viewports(&self, _: CmdListHandle, _: &[Viewport]) {}
    fn cmd_set_scissors(&self, _: CmdListHandle, _: &[Rect]) {}
    fn cmd_set_blend_factor(&self, _: CmdListHandle, _: [f32; 4]) {}
    fn cmd_set_stencil_ref(&self, _: CmdListHandle, _: u32) {}
    fn cmd_set_depth_bounds(&self, _: CmdListHandle, _: f32, _: f32) {}
    fn cmd_set_primitive_topology(&self, _: CmdListHandle, _: u32) {}
    fn cmd_set_pipeline(&self, _: CmdListHandle, _: PipelineId) {}
    fn cmd_set_descriptor_heaps(&self, _: CmdListHandle, _: Option<DescHeapHandle>, _: Option<DescHeapHandle>) {}
    fn cmd_set_root_constants(&self, _: CmdListHandle, _: bool, _: u32, _: &[u32], _: u32) {}
    fn cmd_set_vertex_buffers(&self, _: CmdListHandle, _: u32, _: &[VertexBufferView]) {}
    fn cmd_set_index_buffer(&self, _: CmdListHandle, _: Option<IndexBufferView>) {}
    fn cmd_draw_instanced(&self, _: CmdListHandle, _: u32, _: u32, _: u32, _: u32) -> bool { true }
    fn cmd_draw_indexed_instanced(&self, _: CmdListHandle, _: u32, _: u32, _: u32, _: i32, _: u32) -> bool { true }
    fn cmd_dispatch(&self, _: CmdListHandle, _: u32, _: u32, _: u32) {}
    fn cmd_dispatch_mesh(&self, _: CmdListHandle, _: u32, _: u32, _: u32) -> bool { true }
    fn cmd_execute_indirect(&self, _: CmdListHandle, _: CmdSigHandle, _: u32, _: BufferId, _: u64, _: Option<(BufferId, u64)>) {}
    fn cmd_copy_buffer_region(&self, _: CmdListHandle, _: BufferId, _: u64, _: BufferId, _: u64, _: u64) {}
    fn cmd_copy_image_whole(&self, _: CmdListHandle, _: ImageId, _: ImageId) {}
    fn cmd_copy_buffer_whole(&self, _: CmdListHandle, _: BufferId, _: BufferId) {}
    fn cmd_copy_texture_region(&self, _: CmdListHandle, _: &TextureCopyLocation, _: [u32; 3], _: &TextureCopyLocation, _: Option<Box3d>) {
        COPY_REGION_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    fn cmd_resolve_subresource(&self, _: CmdListHandle, _: ImageId, _: u32, _: ImageId, _: u32, _: DxgiFormat) {}
    fn cmd_write_buffer_immediate(&self, _: CmdListHandle, _: BufferId, _: u64, _: u32, _: bool) {}
    fn create_query_pool(&self, _: QueryKind, _: u32) -> BackendResult<QueryPoolHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_query_pool(&self, _: QueryPoolHandle) {}
    fn cmd_begin_query(&self, _: CmdListHandle, _: QueryPoolHandle, _: QueryKind, _: u32) {}
    fn cmd_end_query(&self, _: CmdListHandle, _: QueryPoolHandle, _: QueryKind, _: u32) {}
    fn cmd_write_timestamp(&self, _: CmdListHandle, _: QueryPoolHandle, _: u32) {}
    fn cmd_resolve_query_data(&self, _: CmdListHandle, _: QueryPoolHandle, _: QueryKind, _: u32, _: u32, _: BufferId, _: u64) {}
    fn cmd_sum_counts(&self, _: CmdListHandle, _: BufferId, _: &[CountSum], _: &[CountPiece]) -> bool { false }
    fn query_refusals(&self) -> QueryRefusals { QueryRefusals::default() }
    fn cmd_begin_event(&self, _: CmdListHandle, _: &str) {}
    fn cmd_end_event(&self, _: CmdListHandle) {}
    fn cmd_set_marker(&self, _: CmdListHandle, _: &str) {}
    fn cmd_clamp_indirect(&self, _: CmdListHandle, _: &IndirectClampParams, _: u64, _: u64, _: u64, _: u64) {}
    fn cmd_card_compare(&self, _: CmdListHandle, _: &CardComparePassDesc) {}
    fn cmd_card_fetch(&self, _: CmdListHandle, _: &CardFetchPassDesc) {}
    fn cmd_draw_depth_plane(&self, _: CmdListHandle, _: ImageId, _: ImageId, _: DxgiFormat, _: bool) {}
    fn cmd_present_plane(&self, _: CmdListHandle, _: ImageId, _: [u32; 2], _: DxgiFormat, _: ImageId, _: DxgiFormat, _: bool, _: f32, _: f32, _: u32) {
        PRESENT_PLANE_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    fn cmd_nis_sharpen(&self, _: CmdListHandle, _: ImageId, _: ImageId, _: DxgiFormat, _: &[u32; 28], _: u32, _: u32, _: bool) -> BackendResult<()> { Ok(()) }
    fn cmd_rt_decode_indices(&self, _: CmdListHandle, _: u32, _: bool, _: u32, _: u64, _: u64) {}
    fn cmd_rt_decode_positions(&self, _: CmdListHandle, _: u32, _: u32, _: u64, _: u64, _: u64) {}
    fn cmd_rt_build_instances(&self, _: CmdListHandle, _: &RtInstancesPassDesc) {}
    fn cmd_rt_copy_triangles(&self, _: CmdListHandle, _: &RtTrianglesPassDesc) {}
    fn cmd_rt_copy_pool(&self, _: CmdListHandle, _: u32, _: u32, _: u32, _: u64) {}
    fn rt_prebuild_info(&self, _: &AccelStructInputs, _: u32) -> BackendResult<AccelStructPrebuildInfo> { Err(BackendError::Unsupported("mock".into())) }
    fn create_accel_struct(&self, _: AccelStructLevel, _: BufferId, _: u64, _: u64) -> BackendResult<AccelStructHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_accel_struct(&self, _: AccelStructHandle) {}
    fn accel_struct_gpu_address(&self, _: AccelStructHandle) -> u64 { 0 }
    fn cmd_build_accel_struct(&self, _: CmdListHandle, _: AccelStructHandle, _: Option<AccelStructHandle>, _: &AccelStructInputs, _: u32, _: u64, _: Option<(BufferId, u64)>) {}
    fn cmd_copy_accel_struct(&self, _: CmdListHandle, _: AccelStructHandle, _: AccelStructHandle, _: AccelStructCopyMode) {}
    fn cmd_emit_accel_struct_postbuild_info(&self, _: CmdListHandle, _: AccelStructHandle, _: RtPostbuildInfoKind, _: BufferId, _: u64) {}
    fn cmd_write_accel_struct_compacted_sizes(&self, _: CmdListHandle, _: &[AccelStructHandle], _: BufferId, _: u64) {}
    fn hdr_display_info(&self) -> Option<[f32; 3]> { None }
    fn create_swapchain(&self, _: u32, _: u32, _: DxgiFormat, _: bool) -> BackendResult<SwapchainHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn resize_swapchain(&self, _: SwapchainHandle, _: u32, _: u32, _: DxgiFormat, _: bool) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
    fn destroy_swapchain(&self, _: SwapchainHandle) {}
    fn swapchain_acquire_next(&self, _: SwapchainHandle) -> BackendResult<(u32, ImageId)> { Err(BackendError::Unsupported("mock".into())) }
    fn swapchain_bind_writer(&self, _: SwapchainHandle, _: u32, _: CmdListHandle) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
    fn swapchain_present(&self, _: SwapchainHandle, _: u32, _: bool, _: u64) -> BackendResult<PresentStatus> { Err(BackendError::Unsupported("mock".into())) }
    fn swapchain_client_size(&self, _: SwapchainHandle) -> Option<[u32; 2]> { None }
    fn swapchain_dpi(&self, _: SwapchainHandle) -> Option<(u32, u32)> { None }
    fn swapchain_toggle_fullscreen(&self, _: SwapchainHandle) {}
    fn upscaler_prepare(&self) -> UpscalerCaps { UpscalerCaps::default() }
    fn upscaler_create(&self, _: CmdListHandle, _: &UpscalerCreateDesc) -> BackendResult<UpscalerHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn upscaler_evaluate(&self, _: CmdListHandle, _: UpscalerHandle, _: &UpscalerEvalDesc) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
    fn upscaler_destroy(&self, _: UpscalerHandle) {}
    fn framegen_caps(&self) -> FrameGenCaps { FrameGenCaps::default() }
    fn framegen_create(&self, _: CmdListHandle, _: &FrameGenCreateDesc) -> BackendResult<FrameGenHandle> { Err(BackendError::Unsupported("mock".into())) }
    fn framegen_evaluate(&self, _: CmdListHandle, _: FrameGenHandle, _: &FrameGenEvalDesc) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
    fn framegen_destroy(&self, _: FrameGenHandle) {}
    fn reflex_set_sleep_mode(&self, _: Option<SwapchainHandle>, _: bool, _: bool, _: u32) -> bool { false }
    fn reflex_sleep(&self, _: Option<SwapchainHandle>, _: u64) -> bool { false }
    fn reflex_set_marker(&self, _: Option<SwapchainHandle>, _: u64, _: LatencyMarkerKind) -> bool { false }
}

fn wait_background_allocs_idle() {
    let deadline = Instant::now() + Duration::from_millis(500);
    let mut stable = 0u32;
    let mut prev = allocs();
    while Instant::now() < deadline && stable < 3 {
        std::thread::sleep(Duration::from_millis(10));
        let cur = allocs();
        if cur == prev {
            stable += 1;
        } else {
            stable = 0;
            prev = cur;
        }
    }
}

#[test]
fn steady_compose_plan_record_and_hud_frame_make_zero_allocations() {
    let out = OutputKey { width: 1920, height: 1080, squeeze: (4096, 4096) };
    let fmt = DxgiFormat::R8G8B8A8_UNORM;
    let mut state = ComposeState::new();
    let mut layers = [LayerView::default(); LAYER_COUNT];
    layers[Layer::Hud as usize] = LayerView {
        shown: true,
        generation: 1,
        output: out,
        rect: Some(IRect::new(24, 24, 240, 40)),
    };
    layers[Layer::Menu as usize] = LayerView {
        shown: true,
        generation: 2,
        output: out,
        rect: Some(IRect::new(1440, 200, 456, 620)),
    };

    // Warm up the initial upload frame so subsequent compose::plan calls are steady.
    let initial = plan(&mut state, out, fmt, &layers);
    assert!(initial.create_image && initial.clear_full && initial.blend && initial.upload_count == 2);

    let before_plan = allocs();
    for _ in 0..1_000 {
        let p = black_box(plan(&mut state, out, fmt, &layers));
        assert!(p.blend && !p.create_image && p.upload_count == 0 && p.clear_count == 0);
    }
    assert_eq!(allocs() - before_plan, 0, "1,000 steady compose::plan calls must make 0 heap allocations");

    // Warm up HUD recorder so one-time initialization runs before measurement.
    for _ in 0..16 {
        hud::record_frame(16.6);
    }

    let before_hud = allocs();
    for _ in 0..1_000 {
        hud::record_frame(16.6);
    }
    assert_eq!(allocs() - before_hud, 0, "1,000 steady hud::record_frame calls must make 0 heap allocations");

    // Exercise production hud::frame while hidden (Size::Off).
    perf::set_size(perf::Size::Off);
    perf::frame();
    let before_hidden = allocs();
    for _ in 0..1_000 {
        perf::frame();
    }
    assert_eq!(allocs() - before_hidden, 0, "1,000 hidden hud::frame calls must make 0 heap allocations");

    // Exercise production hud::frame while active (Size::Small) after background paint settles.
    perf::set_size(perf::Size::Small);
    perf::frame();
    wait_background_allocs_idle();
    perf::frame();
    wait_background_allocs_idle();
    let before_active = allocs();
    for _ in 0..1_000 {
        perf::frame();
    }
    assert_eq!(allocs() - before_active, 0, "1,000 steady active hud::frame calls must make 0 heap allocations");

    // Turn HUD back off and wait for paint thread to settle before testing production compose::record.
    perf::set_size(perf::Size::Off);
    wait_background_allocs_idle();

    // Exercise production compose::record with a zero-alloc HostBackend.
    install_backend(Box::new(ZeroAllocFakeBackend::new()));
    let cmd = CmdListHandle::from_parts(1, 1);
    let back = ImageId::from_parts(1, 1);
    let mut hud_surf = Surface::new(16, 8);
    hud_surf.px.fill([200, 100, 50, 255]);
    let mut menu_surf = Surface::new(16, 16);
    menu_surf.px.fill([40, 80, 160, 220]);
    present_surface(Layer::Hud, Arc::new(Frame { output: out, at: (24, 24), surface: hud_surf, generation: 1 }));
    present_surface(Layer::Menu, Arc::new(Frame { output: out, at: (1440, 200), surface: menu_surf, generation: 2 }));

    // Warmup frame creates the overlay image, performs initial uploads, and commits displayed generations.
    {
        let _present = enter_present();
        assert!(record_steady(cmd, back, fmt, out.width, out.height));
        on_presented();
    }
    let ci0 = CREATE_IMAGE_CALLS.load(Ordering::Relaxed);
    let cb0 = CREATE_BUFFER_CALLS.load(Ordering::Relaxed);
    let cr0 = CLEAR_RTV_CALLS.load(Ordering::Relaxed);
    let cp0 = COPY_REGION_CALLS.load(Ordering::Relaxed);
    let br0 = BARRIER_CALLS.load(Ordering::Relaxed);
    let pp0 = PRESENT_PLANE_CALLS.load(Ordering::Relaxed);

    let before_record = allocs();
    for _ in 0..1_000 {
        let _present = black_box(enter_present());
        assert!(!black_box(record_steady(cmd, back, fmt, out.width, out.height)));
        on_presented();
    }
    assert_eq!(allocs() - before_record, 0, "1,000 steady production compose::record calls must make 0 heap allocations");
    assert_eq!(CREATE_IMAGE_CALLS.load(Ordering::Relaxed) - ci0, 0);
    assert_eq!(CREATE_BUFFER_CALLS.load(Ordering::Relaxed) - cb0, 0);
    assert_eq!(CLEAR_RTV_CALLS.load(Ordering::Relaxed) - cr0, 0);
    assert_eq!(COPY_REGION_CALLS.load(Ordering::Relaxed) - cp0, 0);
    assert_eq!(BARRIER_CALLS.load(Ordering::Relaxed) - br0, 2_000);
    assert_eq!(PRESENT_PLANE_CALLS.load(Ordering::Relaxed) - pp0, 1_000);

    // Warm up FG steady path to acquire the persistent overlay image handle, then assert 0 allocs for 1,000 steady FG calls.
    let mut fg_held: Option<OverlayImageHandle> = None;
    assert_eq!(record_steady_for_fg(cmd, back, fmt, out.width, out.height, &mut fg_held), (false, true));
    assert!(fg_held.is_some());
    let before_fg = allocs();
    for _ in 0..1_000 {
        let _present = black_box(enter_present());
        assert_eq!(black_box(record_steady_for_fg(cmd, back, fmt, out.width, out.height, &mut fg_held)), (false, false));
    }
    assert_eq!(allocs() - before_fg, 0, "1,000 steady production compose::record_for_fg calls must make 0 heap allocations");
    drop(fg_held);

    withdraw(Layer::Hud);
    withdraw(Layer::Menu);

    let before_hidden_present = allocs();
    for _ in 0..1_000 {
        let _present = black_box(enter_present());
        on_presented();
    }
    assert_eq!(
        allocs() - before_hidden_present,
        0,
        "1,000 hidden enter_present + on_presented calls must make 0 heap allocations"
    );
}

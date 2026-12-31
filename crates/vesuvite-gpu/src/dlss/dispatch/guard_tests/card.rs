//! A card that notes what the upscaler and the lists around it are told. Any call the dispatch has no reason for ends the test.

use std::collections::HashMap;
use std::fmt::Debug;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use vesuvite_gpu_abi::*;

mod fsr;
mod wayback;

/// What DLSS and NVIDIA Image Scaling were told, in order.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Told {
    Create(UpscalerCreateDesc),
    Evaluate(u32, UpscalerEvalDesc),
    Destroy(u32),
    Sharpen { output: ImageId, format: DxgiFormat, words: [u32; 28], size: [u32; 2], hdr: bool },
}

#[derive(Default)]
struct State {
    made: AtomicU32,
    features: AtomicU32,
    told: Mutex<Vec<Told>>,
    /// Every other command, with its arguments.
    commands: Mutex<Vec<String>>,
    images: Mutex<HashMap<ImageId, ResourceDesc>>,
    mapped: Mutex<HashMap<BufferId, usize>>,
    refuses: Mutex<[Option<BackendError>; 2]>,
    fsr: AtomicBool,
}

#[derive(Clone, Copy)]
pub(super) struct Card(&'static State);

impl Card {
    pub(super) fn new() -> Self {
        Self(Box::leak(Box::default()))
    }

    fn id(&self) -> u32 {
        self.0.made.fetch_add(1, Relaxed) + 1
    }

    fn says(&self, what: &str, with: &dyn Debug) {
        self.0.commands.lock().unwrap().push(format!("{what} {with:?}"));
    }

    /// What was told since the last call.
    pub(super) fn told(&self) -> Vec<Told> {
        std::mem::take(&mut self.0.told.lock().unwrap())
    }

    /// The other commands since the last call.
    pub(super) fn commands(&self) -> Vec<String> {
        std::mem::take(&mut self.0.commands.lock().unwrap())
    }

    /// Whether making a feature and evaluating one fail from here on.
    pub(super) fn refuses(&self, create: bool, evaluate: bool) {
        let err = |on: bool| on.then(|| BackendError::Other("refused by the test".into()));
        self.refuse_with(err(create), err(evaluate));
    }

    /// The exact errors making a feature and evaluating one return from here on.
    pub(super) fn refuse_with(&self, create: Option<BackendError>, evaluate: Option<BackendError>) {
        *self.0.refuses.lock().unwrap() = [create, evaluate];
    }

    /// Makes this card report FSR 3.1.4 as ready in `upscaler_prepare`.
    pub(super) fn offers_fsr(&self) {
        self.0.fsr.store(true, Relaxed);
    }

    fn answers(&self, call: usize) -> BackendResult<()> {
        match &self.0.refuses.lock().unwrap()[call] {
            Some(err) => Err(err.clone()),
            None => Ok(()),
        }
    }
}

macro_rules! unasked {
    ($(fn $name:ident($($of:ty),*) $(-> $gives:ty)?;)*) => {
        $(fn $name(&self $(, _: $of)*) $(-> $gives)? { panic!(concat!("the dispatch has no reason to call ", stringify!($name))) })*
    };
}

impl HostBackend for Card {
    fn capabilities(&self) -> DeviceCapabilities { DeviceCapabilities::default() }
    fn format_supports_rt_uav(&self, _: DxgiFormat) -> bool { false }
    fn format_supports_typed_uav_load(&self, _: DxgiFormat) -> bool { false }
    fn video_memory_info(&self) -> Option<VideoMemoryInfo> { None }
    fn device_removed_reason(&self) -> Option<String> { None }
    fn set_buffer_debug_name(&self, _: BufferId, _: &str) {}
    fn set_image_debug_name(&self, _: ImageId, _: &str) {}
    fn flush_debug_messages(&self) {}
    fn create_buffer(&self, kind: MemoryKind, _: MemoryPool, size: u64, _: bool, _: bool) -> BackendResult<BufferId> {
        let id = BufferId::from_parts(self.id(), 1);
        let at = if kind == MemoryKind::Card { 0 } else { Box::leak(vec![0u8; size as usize].into_boxed_slice()).as_mut_ptr() as usize };
        self.0.mapped.lock().unwrap().insert(id, at);
        Ok(id)
    }
    fn destroy_buffer(&self, _: BufferId) {}
    fn buffer_gpu_address(&self, buffer: BufferId) -> u64 { u64::from(buffer.index()) << 32 }
    fn buffer_mapped_ptr(&self, buffer: BufferId) -> Option<*mut u8> { self.0.mapped.lock().unwrap().get(&buffer).filter(|at| **at != 0).map(|at| *at as *mut u8) }
    fn buffer_desc(&self, _: BufferId) -> ResourceDesc { ResourceDesc::default() }
    fn create_image(&self, _: MemoryPool, desc: &ResourceDesc, _: u32, _: &[DxgiFormat], _: Option<ClearValue>) -> BackendResult<ImageId> {
        let id = ImageId::from_parts(self.id(), 1);
        self.0.images.lock().unwrap().insert(id, *desc);
        Ok(id)
    }
    fn alloc_streamed_image(&self, desc: &ResourceDesc, _: u32, _: bool) -> BackendResult<(ImageId, StreamedAllocInfo)> {
        let id = ImageId::from_parts(self.id(), 1);
        self.0.images.lock().unwrap().insert(id, *desc);
        Ok((id, StreamedAllocInfo { bytes: 65_536, how: 0, saved: 0 }))
    }
    fn streamed_allocator_stats(&self) -> Option<StreamedStats> { None }
    fn destroy_image(&self, _: ImageId) {}
    fn image_desc(&self, image: ImageId) -> ResourceDesc { self.0.images.lock().unwrap()[&image] }
    fn resource_allocation_info(&self, _: &ResourceDesc) -> (u64, u64) { (0, 0) }
    fn alias_requirements(&self, _: &ResourceDesc, _: &[DxgiFormat]) -> Option<(u64, u64, u32)> { None }
    fn create_cmd_list(&self, _: QueueKind, _: bool) -> BackendResult<CmdListHandle> { Ok(CmdListHandle::from_parts(self.id(), 1)) }
    fn open_cmd_list(&self, _: CmdListHandle) -> BackendResult<()> { Ok(()) }
    fn close_cmd_list(&self, _: CmdListHandle) -> BackendResult<()> { Ok(()) }
    fn destroy_cmd_list(&self, _: CmdListHandle) {}
    fn create_fence(&self, _: u64) -> BackendResult<FenceHandle> { Ok(FenceHandle::from_parts(self.id(), 1)) }
    fn destroy_fence(&self, _: FenceHandle) {}
    fn fence_completed_value(&self, _: FenceHandle) -> u64 { 1 << 40 }
    fn queue_clock(&self, _: QueueKind) -> Option<(u64, u64)> { None }
    fn submitted_values(&self) -> [u64; 3] { [0; 3] }
    fn completed_values(&self) -> [u64; 3] { [0; 3] }
    fn cmd_barrier(&self, _: CmdListHandle, globals: &[GlobalBarrier], textures: &[TextureBarrier], buffers: &[BufferBarrier]) { self.says("barrier", &(globals, textures, buffers)) }
    fn cmd_legacy_barriers(&self, _: CmdListHandle, barriers: &[LegacyBarrier]) { self.says("legacy_barriers", &barriers) }
    fn cmd_copy_image_whole(&self, _: CmdListHandle, dst: ImageId, src: ImageId) { self.says("copy_image_whole", &(dst, src)) }
    fn cmd_copy_texture_region(&self, _: CmdListHandle, dst: &TextureCopyLocation, xyz: [u32; 3], src: &TextureCopyLocation, src_box: Option<Box3d>) { self.says("copy_texture_region", &(dst, xyz, src, src_box)) }
    fn cmd_set_viewports(&self, _: CmdListHandle, a: &[Viewport]) { self.says("set_viewports", &(a,)) }
    fn cmd_set_scissors(&self, _: CmdListHandle, a: &[Rect]) { self.says("set_scissors", &(a,)) }
    fn cmd_set_blend_factor(&self, _: CmdListHandle, a: [f32; 4]) { self.says("set_blend_factor", &(a,)) }
    fn cmd_set_stencil_ref(&self, _: CmdListHandle, a: u32) { self.says("set_stencil_ref", &(a,)) }
    fn cmd_set_depth_bounds(&self, _: CmdListHandle, a: f32, b: f32) { self.says("set_depth_bounds", &(a, b,)) }
    fn cmd_set_primitive_topology(&self, _: CmdListHandle, a: u32) { self.says("set_primitive_topology", &(a,)) }
    fn cmd_set_descriptor_heaps(&self, _: CmdListHandle, a: Option<DescHeapHandle>, b: Option<DescHeapHandle>) { self.says("set_descriptor_heaps", &(a, b,)) }
    fn cmd_set_render_targets(&self, _: CmdListHandle, a: &[(ImageId, RtvDesc)], b: Option<(ImageId, DsvDesc)>) { self.says("set_render_targets", &(a, b,)) }
    fn cmd_nis_sharpen(&self, _: CmdListHandle, src: ImageId, dst: ImageId, format: DxgiFormat, words: &[u32; 28], width: u32, height: u32, hdr: bool) -> BackendResult<()> {
        assert_ne!(src, dst, "it reads our copy");
        self.0.told.lock().unwrap().push(Told::Sharpen { output: dst, format, words: *words, size: [width, height], hdr });
        Ok(())
    }
    fn upscaler_prepare(&self) -> UpscalerCaps {
        let fsr = self.0.fsr.load(Relaxed);
        UpscalerCaps { dlss: true, fsr, fsr_version: fsr.then(|| "3.1.4".into()), ..UpscalerCaps::default() }
    }
    fn upscaler_create(&self, _: CmdListHandle, desc: &UpscalerCreateDesc) -> BackendResult<UpscalerHandle> {
        self.0.told.lock().unwrap().push(Told::Create(*desc));
        self.answers(0)?;
        Ok(UpscalerHandle::from_parts(self.0.features.fetch_add(1, Relaxed) + 1, 1))
    }
    fn upscaler_evaluate(&self, _: CmdListHandle, handle: UpscalerHandle, eval: &UpscalerEvalDesc) -> BackendResult<()> {
        self.0.told.lock().unwrap().push(Told::Evaluate(handle.index(), *eval));
        self.answers(1)
    }
    fn upscaler_destroy(&self, handle: UpscalerHandle) { self.0.told.lock().unwrap().push(Told::Destroy(handle.index())) }
    unasked! {
        fn set_pipeline_debug_name(PipelineId, &str);
        fn wait_idle();
        fn create_heap(MemoryKind, MemoryPool, u64, bool) -> BackendResult<HeapId>;
        fn destroy_heap(HeapId);
        fn create_placed_buffer(HeapId, u64, u64, bool) -> BackendResult<BufferId>;
        fn create_reserved_buffer(u64, u32) -> BackendResult<BufferId>;
        fn queue_bind_sparse(QueueKind, &[SparseBindOp], Option<(FenceHandle, u64)>, Option<(FenceHandle, u64)>) -> BackendResult<()>;
        fn create_placed_image(HeapId, u64, &ResourceDesc, u32, &[DxgiFormat], Option<ClearValue>) -> BackendResult<ImageId>;
        fn copyable_footprints(&ResourceDesc, u32, u32, u64, &mut [PlacedSubresourceFootprint]) -> u64;
        fn create_descriptor_heap(DescHeapKind, u32) -> BackendResult<(DescHeapHandle, DescHeapInfo)>;
        fn clear_final_slots(&[u32]);
        fn destroy_descriptor_heap(DescHeapHandle);
        fn write_cbv(DescHeapHandle, u32, &CbvDesc);
        fn write_srv_accel_struct(DescHeapHandle, u32, u64) -> bool;
        fn write_null_srv(DescHeapHandle, u32, u32, DxgiFormat);
        fn write_null_uav(DescHeapHandle, u32, u32, DxgiFormat);
        fn write_sampler(DescHeapHandle, u32, &SamplerDesc);
        fn create_graphics_pipeline(&GraphicsPipelineDesc) -> BackendResult<PipelineId>;
        fn create_compute_pipeline(&ComputePipelineDesc) -> BackendResult<PipelineId>;
        fn destroy_pipeline(PipelineId);
        fn pipeline_cache_set_dir(&std::path::Path);
        fn pipeline_cache_flush();
        fn create_command_signature(IndirectKind, u32) -> BackendResult<CmdSigHandle>;
        fn destroy_command_signature(CmdSigHandle);
        fn create_helper_cmd_list(QueueKind) -> BackendResult<CmdListHandle>;
        fn open_helper_cmd_list(CmdListHandle) -> BackendResult<()>;
        fn fence_wait_cpu(FenceHandle, u64, u64) -> BackendResult<bool>;
        fn queue_submit(QueueKind, &[CmdListHandle], &[(FenceHandle, u64)], &[(FenceHandle, u64)]) -> BackendResult<()>;
        fn queue_signal(QueueKind, FenceHandle, u64) -> BackendResult<()>;
        fn queue_wait(QueueKind, FenceHandle, u64) -> BackendResult<()>;
        fn cmd_clear_rtv(CmdListHandle, ImageId, &RtvDesc, [f32; 4], &[Rect]);
        fn cmd_clear_dsv(CmdListHandle, ImageId, &DsvDesc, u32, f32, u8, &[Rect]);
        fn cmd_set_pipeline(CmdListHandle, PipelineId);
        fn cmd_set_root_constants(CmdListHandle, bool, u32, &[u32], u32);
        fn cmd_set_vertex_buffers(CmdListHandle, u32, &[VertexBufferView]);
        fn cmd_set_index_buffer(CmdListHandle, Option<IndexBufferView>);
        fn cmd_draw_instanced(CmdListHandle, u32, u32, u32, u32) -> bool;
        fn cmd_draw_indexed_instanced(CmdListHandle, u32, u32, u32, i32, u32) -> bool;
        fn cmd_dispatch(CmdListHandle, u32, u32, u32);
        fn cmd_dispatch_mesh(CmdListHandle, u32, u32, u32) -> bool;
        fn cmd_copy_buffer_region(CmdListHandle, BufferId, u64, BufferId, u64, u64);
        fn cmd_copy_buffer_whole(CmdListHandle, BufferId, BufferId);
        fn cmd_copy_texture_region_host(CmdListHandle, &TextureCopyLocation, [u32; 3], &TextureCopyLocation, Option<Box3d>);
        fn cmd_resolve_subresource(CmdListHandle, ImageId, u32, ImageId, u32, DxgiFormat);
        fn cmd_write_buffer_immediate(CmdListHandle, BufferId, u64, u32, bool);
        fn create_query_pool(QueryKind, u32) -> BackendResult<QueryPoolHandle>;
        fn destroy_query_pool(QueryPoolHandle);
        fn cmd_begin_query(CmdListHandle, QueryPoolHandle, QueryKind, u32);
        fn cmd_end_query(CmdListHandle, QueryPoolHandle, QueryKind, u32);
        fn cmd_write_timestamp(CmdListHandle, QueryPoolHandle, u32);
        fn cmd_resolve_query_data(CmdListHandle, QueryPoolHandle, QueryKind, u32, u32, BufferId, u64);
        fn cmd_sum_counts(CmdListHandle, BufferId, &[CountSum], &[CountPiece]) -> bool;
        fn query_refusals() -> QueryRefusals;
        fn cmd_begin_event(CmdListHandle, &str);
        fn cmd_end_event(CmdListHandle);
        fn cmd_set_marker(CmdListHandle, &str);
        fn cmd_clamp_indirect(CmdListHandle, &IndirectClampParams, u64, u64, u64, u64);
        fn cmd_card_compare(CmdListHandle, &CardComparePassDesc);
        fn cmd_card_fetch(CmdListHandle, &CardFetchPassDesc);
        fn cmd_draw_depth_plane(CmdListHandle, ImageId, ImageId, DxgiFormat, bool);
        fn cmd_present_plane(CmdListHandle, ImageId, [u32; 2], DxgiFormat, ImageId, DxgiFormat, bool, f32, f32, u32);
        fn cmd_rt_decode_indices(CmdListHandle, u32, bool, u32, u64, u64);
        fn cmd_rt_decode_positions(CmdListHandle, u32, u32, u64, u64, u64);
        fn cmd_rt_build_instances(CmdListHandle, &RtInstancesPassDesc);
        fn cmd_rt_copy_triangles(CmdListHandle, &RtTrianglesPassDesc);
        fn cmd_rt_copy_pool(CmdListHandle, u32, u32, u32, u64);
        fn rt_prebuild_info(&AccelStructInputs, u32) -> BackendResult<AccelStructPrebuildInfo>;
        fn create_accel_struct(AccelStructLevel, BufferId, u64, u64) -> BackendResult<AccelStructHandle>;
        fn destroy_accel_struct(AccelStructHandle);
        fn accel_struct_gpu_address(AccelStructHandle) -> u64;
        fn cmd_build_accel_struct(CmdListHandle, AccelStructHandle, Option<AccelStructHandle>, &AccelStructInputs, u32, u64, Option<(BufferId, u64)>);
        fn cmd_copy_accel_struct(CmdListHandle, AccelStructHandle, AccelStructHandle, AccelStructCopyMode);
        fn cmd_emit_accel_struct_postbuild_info(CmdListHandle, AccelStructHandle, RtPostbuildInfoKind, BufferId, u64);
        fn cmd_write_accel_struct_compacted_sizes(CmdListHandle, &[AccelStructHandle], BufferId, u64);
        fn hdr_display_info() -> Option<[f32; 3]>;
        fn create_swapchain(u32, u32, DxgiFormat, bool) -> BackendResult<SwapchainHandle>;
        fn resize_swapchain(SwapchainHandle, u32, u32, DxgiFormat, bool) -> BackendResult<()>;
        fn destroy_swapchain(SwapchainHandle);
        fn swapchain_acquire_next(SwapchainHandle) -> BackendResult<(u32, ImageId)>;
        fn swapchain_bind_writer(SwapchainHandle, u32, CmdListHandle) -> BackendResult<()>;
        fn swapchain_present(SwapchainHandle, u32, bool, u64) -> BackendResult<PresentStatus>;
        fn swapchain_client_size(SwapchainHandle) -> Option<[u32; 2]>;
        fn swapchain_dpi(SwapchainHandle) -> Option<(u32, u32)>;
        fn swapchain_toggle_fullscreen(SwapchainHandle);
        fn framegen_caps() -> FrameGenCaps;
        fn framegen_create(CmdListHandle, &FrameGenCreateDesc) -> BackendResult<FrameGenHandle>;
        fn framegen_evaluate(CmdListHandle, FrameGenHandle, &FrameGenEvalDesc) -> BackendResult<()>;
        fn framegen_destroy(FrameGenHandle);
        fn reflex_set_sleep_mode(Option<SwapchainHandle>, bool, bool, u32) -> bool;
        fn reflex_sleep(Option<SwapchainHandle>, u64) -> bool;
        fn reflex_set_marker(Option<SwapchainHandle>, u64, LatencyMarkerKind) -> bool;
    }
}

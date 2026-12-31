use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use vesuvite_gpu_abi::parity::{HostTableSlotOrigin, ParityBackendFinalize};

use vesuvite_gpu_abi::{
    AccelBuildOutcome, AccelStructBuild, AccelStructCopyMode, AccelStructHandle, AccelStructInputs,
    AccelStructLevel, AccelStructPrebuildInfo, Accepted, BackendResult, Box3d, BufferBarrier,
    BufferId, BufferSrvDesc,
    BufferUavDesc, CardComparePassDesc, CardFetchPassDesc, CbvDesc, ClearValue, CmdFault, CmdListHandle,
    CmdSigHandle, ComputePipelineDesc, CopyBufferRegion, CountPiece, CountSum, DescHeapHandle, DescHeapInfo,
    DescHeapKind, DetilePassDesc,
    DeviceCapabilities, DeviceFate, DrawCall, DrawRecord, DsvDesc, DxgiFormat, FenceHandle, FinalImage, FinalSetInfo, FrameGenCaps, FrameGenCreateDesc,
    FrameGenEvalDesc, FrameGenHandle, GlobalBarrier, GraphicsPipelineDesc, GraphicsPrecompileStage,
    HeapId, HostBackend,
    ImageId, ImageSrvDesc, ImageUavDesc, ImportedRange, IndexBufferView, IndirectClampParams,
    IndirectKind, LatencyMarkerKind, LegacyBarrier, MemoryKind, MemoryPool, PipelineId,
    PlacedSubresourceFootprint, PrecompileResult, PresentStatus, ProbePipeline, QueryKind, QueryPoolHandle, QueryRefusals, QueueKind, RecordsBind, Rect,
    ResourceDesc, RetilePassDesc, RtInstancesPassDesc, RtPostbuildInfoKind, RtTrianglesPassDesc,
    RtvDesc, SamplerDesc, SparseBindOp, StreamedAllocInfo, StreamedStats, SubmitReservation, SwapchainHandle,
    TextureBarrier, TextureCopyLocation, UpscalerCaps, UpscalerCreateDesc, UpscalerEvalDesc, UpscalerHandle,
    VertexBufferView, VideoMemoryInfo, ViewWrite, Viewport, VkMemoryStats, Writers,
};

use super::card_counts::{self, Work};
use super::cmd::{CmdManager, refuse_lists_call};
use super::descriptors::DescriptorManager;
use super::device::{Submit2, VkDevice};
use super::instance::{VkInstance, WindowSurfaceDesc};
use super::memory::MemoryManager;
use super::pipeline::PipelineManager;
use super::prof::GpuProfiler;
use super::resource::{ResourceStore, dxgi_to_vk_format, is_depth_dxgi};
use super::rt::RtManager;
use super::shaders::InternalShaders;
use super::swapchain::SwapchainManager;
use super::timing::TimingManager;
use super::upscale::{UpscaleManager, query_ngx_required_extensions};

mod cmds;
mod init;
mod resources;
mod shutdown;
mod sparse_offer;
pub use init::StartError;
#[cfg(test)]
mod shutdown_tests;
#[cfg(test)]
mod teardown_tests;

pub struct VulkanBackend {
    device: Arc<VkDevice>,
    memory: Arc<MemoryManager>,
    resources: Arc<ResourceStore>,
    descriptors: Arc<DescriptorManager>,
    pipelines: Arc<PipelineManager>,
    rt: Arc<RtManager>,
    shaders: Arc<InternalShaders>,
    timing: Arc<TimingManager>,
    prof: Arc<GpuProfiler>,
    cmd: Arc<CmdManager>,
    swapchain: Arc<SwapchainManager>,
    upscale: UpscaleManager,
    /// [`VulkanBackend::records_refusal`].
    records_refusal: Option<String>,
    shutdown_lock: Mutex<()>,
}

thread_local! {
    static SHUTDOWN_OWNER: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct OwnerGuard {
    prev: usize,
}

impl Drop for OwnerGuard {
    fn drop(&mut self) {
        SHUTDOWN_OWNER.set(self.prev);
    }
}

struct ShutdownGateGuard<'a> {
    _owner: OwnerGuard,
    _lock: std::sync::MutexGuard<'a, ()>,
}

struct HostTableOriginStore {
    entries: OnceLock<Mutex<HashMap<(usize, CmdListHandle), Vec<HostTableSlotOrigin>>>>,
}

impl HostTableOriginStore {
    const fn new() -> Self {
        Self {
            entries: OnceLock::new(),
        }
    }

    fn record(&self, owner: usize, cmd: CmdListHandle, origins: &[HostTableSlotOrigin]) {
        if origins.is_empty() {
            return;
        }
        let map = self.entries.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
        guard.entry((owner, cmd)).or_default().extend_from_slice(origins);
    }

    fn take(&self, owner: usize, cmd: CmdListHandle) -> Vec<HostTableSlotOrigin> {
        let Some(map) = self.entries.get() else {
            return Vec::new();
        };
        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(&(owner, cmd)).unwrap_or_default()
    }

    fn snapshot(&self, owner: usize, cmd: CmdListHandle) -> Vec<HostTableSlotOrigin> {
        let Some(map) = self.entries.get() else {
            return Vec::new();
        };
        let guard = map.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(&(owner, cmd)).cloned().unwrap_or_default()
    }

    fn remove_owner(&self, owner: usize) {
        let Some(map) = self.entries.get() else {
            return;
        };
        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|(entry_owner, _), _| *entry_owner != owner);
    }
}

static HOST_TABLE_ORIGINS: HostTableOriginStore = HostTableOriginStore::new();

fn finalize_parity_shutdown(
    parity_enabled: bool,
    flush_workers: impl FnOnce() -> bool,
    clear_origins: impl FnOnce(),
) -> ParityBackendFinalize {
    if !parity_enabled {
        return ParityBackendFinalize::default();
    }
    let drained = flush_workers();
    clear_origins();
    if drained {
        ParityBackendFinalize::default()
    } else {
        ParityBackendFinalize {
            incomplete: true,
            note: Some("vk pipeline worker drain failed or was refused".to_owned()),
        }
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        HOST_TABLE_ORIGINS.remove_owner(self.parity_origin_owner());
    }
}

#[cfg(target_os = "linux")]
#[doc(hidden)]
pub struct LiveTimelinePoller {
    stop: Arc<std::sync::atomic::AtomicBool>,
    device: Arc<VkDevice>,
    fence: FenceHandle,
    handle: Option<std::thread::JoinHandle<()>>,
    ticks: Arc<std::sync::atomic::AtomicU64>,
    tick_rx: std::sync::mpsc::Receiver<u64>,
}

#[cfg(target_os = "linux")]
impl LiveTimelinePoller {
    pub fn wait_for_tick_above(&self, min: u64, timeout: std::time::Duration) -> Option<u64> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            match self.tick_rx.recv_timeout(remaining) {
                Ok(n) if n > min => return Some(n),
                Ok(_) => {}
                Err(_) => return None,
            }
        }
    }

    pub fn ticks(&self) -> u64 {
        self.ticks.load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn is_running(&self) -> bool {
        self.handle.as_ref().is_some_and(|h| !h.is_finished())
    }
}

#[cfg(target_os = "linux")]
impl Drop for LiveTimelinePoller {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        self.device.destroy_fence(self.fence);
    }
}

#[derive(Clone)]
pub struct PipelineBinaryStoreHandle {
    pipelines: Arc<PipelineManager>,
}

impl PipelineBinaryStoreHandle {
    pub fn is_writable(&self) -> bool {
        self.pipelines.binary_store_is_writable()
    }

    pub fn identity(&self) -> Option<crate::pipeline::PipelineBinaryStoreIdentity> {
        self.pipelines.binary_store_identity()
    }

    pub fn merge_shards(
        &self,
        shard_roots: &[std::path::PathBuf],
    ) -> std::io::Result<crate::pipeline::ShardMergeStats> {
        self.pipelines.merge_binary_shards(shard_roots)
    }

    pub fn sync(&self) -> std::io::Result<()> {
        self.pipelines.sync_binary_store()
    }
}

impl VulkanBackend {
    /// Whether one live buffer holds all of `[va, va + len)` on the card. It writes nothing.
    pub fn holds_card_range(&self, va: u64, len: u64) -> bool {
        self.resources.resolve_buffer_range(va, len).is_some_and(|(_, _, have)| have >= len)
    }

    pub fn device_name(&self) -> &str {
        &self.device.instance.device_name
    }

    pub fn pipeline_binary_store_handle(&self) -> PipelineBinaryStoreHandle {
        PipelineBinaryStoreHandle {
            pipelines: Arc::clone(&self.pipelines),
        }
    }

    #[cfg(target_os = "linux")]
    #[doc(hidden)]
    pub fn spawn_live_timeline_poller(&self) -> Result<LiveTimelinePoller, String> {
        use std::sync::atomic::Ordering;
        let fence = self.device.create_fence(0).map_err(|e| format!("create timeline fence: {e}"))?;
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ticks = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let (tick_tx, tick_rx) = std::sync::mpsc::channel::<u64>();
        let spawned = std::thread::Builder::new().name("vesuvite: vk timeline poller".into()).spawn({
            let (device, stop, ticks) = (Arc::clone(&self.device), Arc::clone(&stop), Arc::clone(&ticks));
            move || {
                while !stop.load(Ordering::Acquire) {
                    match device.fence_wait_cpu(fence, 1, 5_000_000) {
                        Ok(false) => {
                            let n = ticks.fetch_add(1, Ordering::Release) + 1;
                            let _ = tick_tx.send(n);
                        }
                        // A shutdown writer holding the live lock refuses the read without destroying the device.
                        Err(_) if !device.is_destroyed() => std::thread::yield_now(),
                        Ok(true) | Err(_) => break,
                    }
                }
            }
        });
        let handle = match spawned {
            Ok(handle) => handle,
            Err(e) => {
                self.device.destroy_fence(fence);
                return Err(format!("spawn timeline poller: {e}"));
            }
        };
        Ok(LiveTimelinePoller { stop, device: Arc::clone(&self.device), fence, handle: Some(handle), ticks, tick_rx })
    }
}

impl VulkanBackend {
    fn is_shutdown_owner(&self) -> bool {
        SHUTDOWN_OWNER.get() == std::ptr::from_ref(self) as usize
    }

    fn enter_shutdown_owner(&self) -> OwnerGuard {
        OwnerGuard {
            prev: SHUTDOWN_OWNER.replace(std::ptr::from_ref(self) as usize),
        }
    }

    fn try_enter_shutdown(&self) -> Option<ShutdownGateGuard<'_>> {
        if self.is_shutdown_owner() {
            vesuvite_core::invariant_failed!(
                "vk.backend",
                "shutdown_reentered",
                "thread={:?} re-entered backend shutdown it already holds; returning instead of waiting on itself",
                std::thread::current().id()
            );
            return None;
        }
        let lock = self.shutdown_lock.lock().unwrap_or_else(|e| e.into_inner());
        Some(ShutdownGateGuard {
            _owner: self.enter_shutdown_owner(),
            _lock: lock,
        })
    }

    pub fn sparse_bridge_sem_stats(&self) -> (u64, u64) {
        self.memory.sparse_bridge_sem_stats()
    }

    // Destroys every device child in dependency order before vkDestroyDevice (VUID-vkDestroyDevice-device-05137); returns false if unsettled WSI objects block device teardown.
    pub(crate) fn destroy_device_children(&self) -> bool {
        self.cmd.drain_retired_pipelines();
        self.cmd.destroy_vk_children();
        self.upscale.destroy_vk_children();
        self.prof.destroy_vk_children();
        self.timing.destroy_vk_children();
        if !self.pipelines.destroy_pipelines() {
            return false;
        }
        self.shaders.destroy_vk_children();
        self.rt.destroy_vk_children();
        if !self.swapchain.destroy_vk_children() {
            return false;
        }
        self.descriptors.destroy_vk_children();
        self.resources.destroy_vk_children();
        self.memory.destroy_vk_children();
        true
    }

    fn parity_origin_owner(&self) -> usize {
        Arc::as_ptr(&self.cmd) as usize
    }

    #[allow(dead_code)]
    pub(crate) fn take_host_table_origins(&self, cmd: CmdListHandle) -> Vec<HostTableSlotOrigin> {
        if !PipelineManager::parity_enabled() {
            return Vec::new();
        }
        HOST_TABLE_ORIGINS.take(self.parity_origin_owner(), cmd)
    }

    #[cfg(test)]
    pub(crate) fn cmd_manager(&self) -> &Arc<CmdManager> {
        &self.cmd
    }
}

pub(crate) fn snapshot_host_table_origins_for_cmd(
    owner: usize,
    cmd: CmdListHandle,
) -> Vec<HostTableSlotOrigin> {
    if !PipelineManager::parity_enabled() {
        return Vec::new();
    }
    HOST_TABLE_ORIGINS.snapshot(owner, cmd)
}

pub(crate) fn destroy_device_at_exit_env(val: Option<&str>) -> bool {
    let Some(v) = val else {
        return true;
    };
    let t = v.trim();
    !(t == "0"
        || t.eq_ignore_ascii_case("false")
        || t.eq_ignore_ascii_case("off")
        || t.eq_ignore_ascii_case("no"))
}

/// What `fence` reached: its live counter, else its value when it was destroyed; None unknown (in flight).
pub(crate) fn fence_progress(device: &VkDevice, fence: FenceHandle) -> Option<u64> {
    device.fence_progress(fence)
}

/// Passes `ok` on and counts `work` if it was recorded.
#[inline]
fn counted(ok: bool, work: Option<Work>) -> bool {
    if let (true, Some(work)) = (ok, work) {
        card_counts::recorded(work);
    }
    ok
}

impl HostBackend for VulkanBackend {
    fn capabilities(&self) -> DeviceCapabilities {
        DeviceCapabilities { driver_floats: self.device.driver_floats(), ..self.device.caps }
    }
    fn max_compute_work_group_count(&self) -> [u32; 3] {
        self.device.caps.max_compute_work_group_count
    }
    fn graphics_pipeline_library(&self) -> bool {
        self.device.caps.graphics_pipeline_library
    }
    fn format_supports_rt_uav(&self, format: DxgiFormat) -> bool {
        self.format_supports_rt_uav_impl(format)
    }
    fn format_supports_typed_uav_load(&self, format: DxgiFormat) -> bool {
        self.format_supports_typed_uav_load_impl(format)
    }
    fn video_memory_info(&self) -> Option<VideoMemoryInfo> {
        self.memory.video_memory_info()
    }
    fn ram_taken(&self) -> Option<vesuvite_gpu_abi::RamTaken> {
        Some(self.memory.ram_taken())
    }
    fn device_removed_reason(&self) -> Option<String> {
        None
    }
    fn set_buffer_debug_name(&self, buffer: BufferId, name: &str) {
        self.set_buffer_debug_name_impl(buffer, name)
    }
    fn set_image_debug_name(&self, image: ImageId, name: &str) {
        self.set_image_debug_name_impl(image, name)
    }
    fn set_pipeline_debug_name(&self, pipeline: PipelineId, name: &str) {
        self.pipelines.note_profile_name(pipeline, || name.to_owned());
    }
    fn flush_debug_messages(&self) {
        self.device.instance.flush_debug_messages();
    }
    fn wait_idle(&self) {
        self.device.wait_idle();
    }
    fn dump_gpu_hang_diagnostics(&self) {
        self.device.dump_gpu_hang_diagnostics();
    }
    fn dump_gpu_hang_diagnostics_for(&self, reason: vesuvite_gpu_abi::HangReason) {
        self.device.dump_gpu_hang_diagnostics_for(reason);
    }
    fn gpu_busy_ns(&self) -> Option<u64> {
        Some(self.device.gpu_busy_ns())
    }
    fn gpu_busy_percent_and_reset(&self) -> Option<f32> {
        self.device.gpu_busy_percent_and_reset()
    }
    fn create_heap(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        allow_textures: bool,
    ) -> BackendResult<HeapId> {
        self.memory.create_heap(kind, pool, size, allow_textures)
    }
    fn destroy_heap(&self, heap: HeapId) {
        self.memory.destroy_heap(heap);
    }
    fn create_buffer(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        uav: bool,
        accel_struct: bool,
    ) -> BackendResult<BufferId> {
        self.create_buffer_impl(kind, pool, size, uav, accel_struct)
    }
    fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        size: u64,
        uav: bool,
    ) -> BackendResult<BufferId> {
        self.resources.create_placed_buffer(heap, offset, size, uav)
    }
    fn create_reserved_buffer(&self, size: u64, initial_state: u32) -> BackendResult<BufferId> {
        self.resources.create_reserved_buffer(size, initial_state)
    }
    fn create_reserved_buffer_at(&self, size: u64, at: u64) -> BackendResult<(BufferId, u64)> {
        self.resources.create_reserved_buffer_at(size, at)
    }
    fn holds_reserved(&self, size: u64, count: u32) -> Result<(), String> {
        sparse_offer::SparseOffer::of(&self.device).holds(size, count)
    }
    fn destroy_buffer(&self, buffer: BufferId) {
        self.resources.destroy_buffer(buffer);
    }
    fn buffer_gpu_address(&self, buffer: BufferId) -> u64 {
        self.resources.buffer_gpu_address(buffer)
    }
    fn buffer_mapped_ptr(&self, buffer: BufferId) -> Option<*mut u8> {
        self.resources.buffer_mapped_ptr(buffer)
    }
    fn buffer_on_card(&self, buffer: BufferId) -> bool {
        self.resources.buffer_on_card(buffer)
    }
    fn buffer_desc(&self, buffer: BufferId) -> ResourceDesc {
        self.resources.buffer_desc(buffer)
    }
    fn import_host_memory(&self, ptr: *mut u8, len: u64) -> BackendResult<ImportedRange> {
        self.memory.import_host(&self.resources, ptr, len)
    }
    fn release_import(&self, buffer: BufferId) {
        self.memory.release_import(&self.resources, buffer);
    }
    fn placed_arena_alignment(&self) -> Option<u64> {
        self.memory.placed_arena_alignment()
    }
    fn create_placed_arena(&self, at: *mut u8, len: u64, bytes: &[u8]) -> BackendResult<ImportedRange> {
        self.memory.create_placed_arena(&self.resources, at, len, bytes)
    }
    fn place_arena(&self, buffer: BufferId) -> BackendResult<()> {
        self.memory.place_arena(&self.resources, buffer)
    }
    fn unplace_arena(&self, buffer: BufferId) -> bool {
        self.memory.unplace_arena(&self.resources, buffer)
    }
    fn release_placed_arena(&self, buffer: BufferId) {
        self.memory.release_placed_arena(&self.resources, buffer);
    }
    fn graphics_heap(&self) -> Option<vesuvite_gpu_abi::GraphicsHeap> {
        self.memory.graphics_heap()
    }
    fn graphics_heap_lead(&self) -> Option<u64> {
        self.memory.graphics_heap_lead()
    }
    fn driver(&self) -> String {
        self.device.driver()
    }
    fn create_fixed(&self, at: *mut u8, len: u64, kind: MemoryKind) -> BackendResult<ImportedRange> {
        self.memory.create_fixed(&self.resources, at, len, kind)
    }
    fn release_fixed(&self, buffer: BufferId) {
        self.memory.release_fixed(&self.resources, buffer);
    }
    fn queue_bind_sparse(
        &self,
        queue: QueueKind,
        ops: &[SparseBindOp],
        wait_fence: Option<(FenceHandle, u64)>,
        signal_fence: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        self.queue_bind_sparse_impl(queue, ops, wait_fence, signal_fence)
    }
    fn create_image(
        &self,
        pool: MemoryPool,
        desc: &ResourceDesc,
        initial_layout: u32,
        castable_formats: &[DxgiFormat],
        clear_value: Option<ClearValue>,
    ) -> BackendResult<ImageId> {
        self.create_image_impl(pool, desc, initial_layout, castable_formats, clear_value)
    }
    fn create_placed_image(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &ResourceDesc,
        initial_layout: u32,
        castable_formats: &[DxgiFormat],
        clear_value: Option<ClearValue>,
    ) -> BackendResult<ImageId> {
        self.create_placed_image_impl(heap, offset, desc, initial_layout, castable_formats, clear_value)
    }
    fn alloc_streamed_image(
        &self,
        desc: &ResourceDesc,
        initial_state: u32,
        may_grow: bool,
    ) -> BackendResult<(ImageId, StreamedAllocInfo)> {
        self.alloc_streamed_image_impl(desc, initial_state, may_grow)
    }
    fn streamed_allocator_stats(&self) -> Option<StreamedStats> {
        self.memory.streamed_allocator_stats()
    }
    fn memory_stats(&self) -> Option<VkMemoryStats> {
        Some(self.memory.memory_stats())
    }
    fn pool_memory(&self, pool: vesuvite_gpu_abi::MemoryPool) -> [u64; 2] {
        self.memory.pool_memory(pool)
    }
    fn destroy_image(&self, image: ImageId) {
        self.resources.destroy_image(image);
    }
    fn image_desc(&self, image: ImageId) -> ResourceDesc {
        self.resources.image_desc(image)
    }
    fn resource_allocation_info(&self, desc: &ResourceDesc) -> (u64, u64) {
        self.resources.resource_allocation_info(desc)
    }
    fn alias_requirements(
        &self,
        desc: &ResourceDesc,
        castable_formats: &[DxgiFormat],
    ) -> Option<(u64, u64, u32)> {
        self.alias_requirements_impl(desc, castable_formats)
    }
    fn copyable_footprints(
        &self,
        desc: &ResourceDesc,
        first_sub: u32,
        num_subs: u32,
        base_offset: u64,
        out: &mut [PlacedSubresourceFootprint],
    ) -> u64 {
        self.copyable_footprints_impl(desc, first_sub, num_subs, base_offset, out)
    }
    fn create_descriptor_heap(
        &self,
        kind: DescHeapKind,
        count: u32,
    ) -> BackendResult<(DescHeapHandle, DescHeapInfo)> {
        self.descriptors.create_descriptor_heap(kind, count)
    }
    /// A heap is a number alone: the final set, the only one with descriptors, stays for the run.
    fn destroy_descriptor_heap(&self, _heap: DescHeapHandle) {}
    fn create_final_set(&self, slots: u32) -> BackendResult<FinalSetInfo> {
        self.descriptors.create_final_set(&self.memory, slots)
    }
    fn makes_only_pipelines(&self) -> bool {
        self.descriptors.is_compile_only()
    }
    fn check_records(&self, k_high: u32, slots: u32) -> BackendResult<()> {
        self.descriptors.check_records(k_high, slots)
    }
    fn final_buffer_is(&self, slot: u32, at: u64, len: u64) -> Option<bool> {
        self.descriptors.final_buffer_is(slot, at, len)
    }
    fn final_typed_is(&self, slot: u32, at: u64, len: u64, format: DxgiFormat, written: bool) -> Option<bool> {
        self.descriptors.final_typed_is(slot, at, len, format, written)
    }
    fn final_image_is(&self, slot: u32, image: ImageId, view: FinalImage<'_>) -> Option<bool> {
        self.descriptors.final_image_is(slot, image, view)
    }
    fn write_final_buffer(&self, slot: u32, at: u64, len: u64) -> ViewWrite {
        self.descriptors.write_final_buffer(slot, at, len)
    }
    fn write_final_buffer_later(&self, slot: u32, at: u64, len: u64) -> ViewWrite {
        self.descriptors.write_final_buffer_later(slot, at, len)
    }
    fn send_final_buffers(&self, of: Writers) -> u32 {
        self.descriptors.send_final_buffers(of)
    }
    fn clear_final_slots(&self, slots: &[u32]) {
        self.descriptors.clear_final_slots(slots);
    }

    fn let_final_buffers_go(&self, slots: &[u32]) {
        self.descriptors.let_final_buffers_go(slots);
    }
    fn keeps_heap_tables(&self) -> bool {
        self.descriptors.keeps_heap_tables()
    }
    fn write_cbv(&self, heap: DescHeapHandle, slot: u32, desc: &CbvDesc) {
        self.descriptors.write_cbv(heap, slot, desc);
    }
    fn write_srv_buffer_checked(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferSrvDesc,
    ) -> ViewWrite {
        self.descriptors.write_srv_buffer(heap, slot, buffer, desc)
    }
    fn write_srv_image_checked(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        image: ImageId,
        desc: &ImageSrvDesc,
    ) -> ViewWrite {
        self.descriptors.write_srv_image(heap, slot, image, desc)
    }
    fn write_srv_accel_struct(&self, heap: DescHeapHandle, slot: u32, tlas_gpu_va: u64) -> bool {
        self.write_srv_accel_struct_impl(heap, slot, tlas_gpu_va)
    }
    fn write_uav_buffer_checked(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferUavDesc,
    ) -> ViewWrite {
        self.descriptors.write_uav_buffer(heap, slot, buffer, desc)
    }
    fn write_uav_image_checked(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        image: ImageId,
        desc: &ImageUavDesc,
    ) -> ViewWrite {
        self.descriptors.write_uav_image(heap, slot, image, desc)
    }
    fn write_null_srv(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat) {
        self.write_null_srv_impl(heap, slot, dimension, format)
    }
    fn write_null_uav(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat) {
        self.write_null_uav_impl(heap, slot, dimension, format)
    }
    fn write_sampler(&self, heap: DescHeapHandle, slot: u32, desc: &SamplerDesc) {
        self.descriptors.write_sampler(heap, slot, desc);
    }
    fn write_cbv_checked(&self, heap: DescHeapHandle, slot: u32, desc: &CbvDesc) -> ViewWrite {
        self.descriptors.write_cbv_checked(heap, slot, desc)
    }
    fn write_null_srv_checked(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        dimension: u32,
        format: DxgiFormat,
    ) -> ViewWrite {
        self.descriptors.write_null_srv_checked(heap, slot, dimension, format)
    }
    fn write_null_uav_checked(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        dimension: u32,
        format: DxgiFormat,
    ) -> ViewWrite {
        self.descriptors.write_null_uav_checked(heap, slot, dimension, format)
    }
    fn write_sampler_checked(&self, heap: DescHeapHandle, slot: u32, desc: &SamplerDesc) -> ViewWrite {
        self.descriptors.write_sampler_checked(heap, slot, desc)
    }
    fn advance_descriptor_frame(&self) {
        self.advance_descriptor_frame_impl()
    }
    fn descriptor_frame_count(&self) -> u32 {
        self.descriptors.host_frame_count()
    }
    fn submit_counts(&self) -> vesuvite_gpu_abi::SubmitCounts {
        vesuvite_gpu_abi::SubmitCounts {
            parts_ns: self.device.submit_parts.sums(),
            ..self.device.submit_counts.read()
        }
    }
    fn take_longest_submit(&self) -> [u64; vesuvite_gpu_abi::SUBMIT_PARTS.len()] {
        self.device.submit_parts.take_longest()
    }
    fn last_driver_call(&self) -> Option<(std::time::Instant, std::time::Duration)> {
        crate::device::submit_clock::last_call()
    }
    fn create_graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> BackendResult<PipelineId> {
        self.pipelines.create_graphics_pipeline(desc)
    }
    fn warm_graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> BackendResult<()> {
        self.pipelines.warm_graphics_pipeline(desc)
    }
    fn warm_graphics_pipeline_pinned(
        &self,
        desc: &GraphicsPipelineDesc,
        pin: bool,
    ) -> BackendResult<()> {
        self.pipelines.warm_graphics_pipeline_pinned(desc, pin)
    }
    fn precompile_graphics_stage(
        &self,
        desc: &GraphicsPipelineDesc,
        stage: GraphicsPrecompileStage,
        aliases: &[(&[u8; 32], &[u8])],
    ) -> BackendResult<PrecompileResult> {
        self.pipelines.precompile_graphics_stage(desc, stage, aliases)
    }
    fn trim_pipeline_libraries(&self) -> (usize, usize) {
        self.pipelines.trim_pipeline_libraries()
    }
    fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> BackendResult<PipelineId> {
        self.pipelines.create_compute_pipeline(desc)
    }
    fn precompile_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc,
        aliases: &[(&[u8; 32], &[u8])],
    ) -> BackendResult<PrecompileResult> {
        self.pipelines.precompile_compute_pipeline(desc, aliases)
    }
    fn module_reads_view_heap(&self, spirv: &[u8]) -> Result<bool, String> {
        let words: Vec<u32> = spirv.chunks_exact(4).map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]])).collect();
        crate::pipeline::touched_places::reads_view_heap(&words)
    }
    fn create_probe_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc,
        probe_va: u64,
        probe_max_slot: u32,
    ) -> BackendResult<ProbePipeline> {
        self.pipelines
            .create_probe_compute_pipeline(desc, probe_va, probe_max_slot)
    }
    fn create_probe_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc,
        probe_va: u64,
        probe_max_slot: u32,
    ) -> BackendResult<ProbePipeline> {
        self.pipelines
            .create_probe_graphics_pipeline(desc, probe_va, probe_max_slot)
    }
    fn destroy_pipeline(&self, pipeline: PipelineId) {
        self.pipelines.destroy_pipeline(pipeline);
    }
    fn pipeline_cache_set_dir(&self, dir: &Path) {
        self.pipelines.pipeline_cache_set_dir(dir);
    }
    fn pipeline_cache_flush(&self) {
        self.pipelines.pipeline_cache_flush();
    }
    fn pipeline_cache_flush_final(&self) -> vesuvite_gpu_abi::PipelineCacheFlush {
        self.pipelines.pipeline_cache_flush_final()
    }
    fn pipeline_cache_flush_opportunistic(&self) -> vesuvite_gpu_abi::PipelineCacheFlush {
        self.pipelines.pipeline_cache_flush_opportunistic()
    }
    fn pipeline_cache_epoch(&self) -> u64 {
        self.pipelines.pipeline_cache_epoch()
    }
    fn pipeline_cache_uuid_hex(&self) -> Option<String> {
        Some(self.pipelines.pipeline_cache_uuid_hex())
    }
    fn plain_records(&self) -> bool {
        self.device.plain_final_set
    }
    fn set_compile_scope(
        &self,
        scope: vesuvite_gpu_abi::pipeline::CompileScope,
    ) -> vesuvite_gpu_abi::pipeline::CompileScope {
        super::pipeline::set_compile_scope(scope)
    }
    fn set_compile_probe(&self, on: bool) -> Option<bool> {
        self.pipelines.set_compile_probe(on)
    }
    fn pipeline_binary_batch(&self) -> Option<Box<dyn Send + '_>> {
        self.pipelines.binary_batch()
    }
    fn pipeline_binary_active(&self) -> bool {
        self.pipelines.binary_active()
    }
    fn pipeline_binary_stores_identity(
        &self,
        kind: vesuvite_gpu_abi::PipelineBinaryKind,
        digest: &[u8; 32],
    ) -> bool {
        self.pipelines.stores_identity(kind, digest)
    }
    fn pipeline_binary_has_alias(&self, alias: &[u8; 32]) -> bool {
        self.pipelines.has_alias(alias)
    }
    fn pipeline_binary_alias_keys(&self, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
        self.pipelines.alias_keys(alias)
    }
    fn pipeline_binary_bind_alias(&self, pipeline: PipelineId, alias: &[u8; 32], sidecar: &[u8]) {
        self.pipelines.bind_alias(pipeline, alias, sidecar);
    }
    fn pipeline_binary_bind_alias_desc(
        &self,
        desc: &GraphicsPipelineDesc,
        alias: &[u8; 32],
        sidecar: &[u8],
    ) {
        self.pipelines.bind_alias_desc(desc, alias, sidecar);
    }
    fn pipeline_binary_bind_keys(&self, alias: &[u8; 32], keys: &[[u8; 32]], sidecar: &[u8]) {
        self.pipelines.bind_keys(alias, keys, sidecar);
    }
    fn pipeline_binary_get_sidecar(&self, alias: &[u8; 32]) -> Option<Vec<u8>> {
        self.pipelines.get_sidecar(alias)
    }
    fn pipeline_binary_compile_optimized(&self, pipeline: PipelineId, desc: &GraphicsPipelineDesc) -> BackendResult<()> {
        self.pipelines.compile_optimized(pipeline, desc)
    }
    fn last_pipeline_from_binary(&self) -> bool {
        self.pipelines.last_pipeline_from_binary()
    }
    fn flush_workers(&self) -> bool {
        let Some(_gate) = self.try_enter_shutdown() else {
            return false;
        };
        self.pipelines.flush_and_stop_workers()
    }
    fn teardown_device(&self, fate: DeviceFate) {
        match fate {
            DeviceFate::Destroy => {
                if self.is_shutdown_owner() {
                    vesuvite_core::invariant_failed!(
                        "vk.backend",
                        "shutdown_reentered",
                        "thread={:?} requested device destroy inside its own backend shutdown; returning instead of waiting on itself",
                        std::thread::current().id()
                    );
                    return;
                }
                let _owner = self.enter_shutdown_owner();
                self.shutdown();
            }
            DeviceFate::KeepForProcessExit => {
                let Some(_gate) = self.try_enter_shutdown() else {
                    return;
                };
                let _ = self.pipelines.flush_and_stop_workers();
                let _ = self.swapchain.quiesce_for_shutdown();
                self.device.shutdown_quiesced(false, || false);
            }
        }
    }
    fn shutdown(&self) {
        self.shutdown_checked();
    }
    fn create_command_signature(
        &self,
        kind: IndirectKind,
        byte_stride: u32,
    ) -> BackendResult<CmdSigHandle> {
        self.pipelines.create_command_signature(kind, byte_stride)
    }
    fn destroy_command_signature(&self, sig: CmdSigHandle) {
        self.pipelines.destroy_command_signature(sig);
    }
    fn create_cmd_list(
        &self,
        queue: QueueKind,
        initially_open: bool,
    ) -> BackendResult<CmdListHandle> {
        self.cmd.create_cmd_list(queue, initially_open)
    }
    fn open_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
        if PipelineManager::parity_enabled() {
            let _ = HOST_TABLE_ORIGINS.take(self.parity_origin_owner(), cmd);
        }
        self.cmd.open_cmd_list(cmd)
    }
    fn close_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
        self.cmd.close_cmd_list(cmd)
    }
    fn cmd_fault(&self, cmd: CmdListHandle) -> Option<CmdFault> {
        self.cmd.cmd_fault(cmd)
    }
    fn discard_cmd_list(&self, cmd: CmdListHandle) {
        if PipelineManager::parity_enabled() {
            let _ = HOST_TABLE_ORIGINS.take(self.parity_origin_owner(), cmd);
        }
        self.cmd.discard_cmd_list(cmd);
    }
    fn destroy_cmd_list(&self, cmd: CmdListHandle) {
        if PipelineManager::parity_enabled() {
            let _ = HOST_TABLE_ORIGINS.take(self.parity_origin_owner(), cmd);
        }
        self.cmd.destroy_cmd_list(cmd);
    }
    fn create_helper_cmd_list(&self, queue: QueueKind) -> BackendResult<CmdListHandle> {
        self.cmd.create_helper_cmd_list(queue)
    }
    fn open_helper_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
        self.cmd.open_helper_cmd_list(cmd)
    }
    fn create_fence(&self, initial_value: u64) -> BackendResult<FenceHandle> {
        self.device.create_fence(initial_value)
    }
    fn destroy_fence(&self, fence: FenceHandle) {
        self.device.destroy_fence(fence);
    }
    fn fence_completed_value(&self, fence: FenceHandle) -> u64 {
        self.device.fence_completed_value(fence)
    }
    fn fence_wait_cpu(
        &self,
        fence: FenceHandle,
        value: u64,
        timeout_ns: u64,
    ) -> BackendResult<bool> {
        self.device.fence_wait_cpu(fence, value, timeout_ns)
    }
    fn queue_submit(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
    ) -> BackendResult<()> {
        self.queue_submit_impl(queue, lists, waits, signals)
    }
    fn reserve_submit(&self, queue: QueueKind) -> BackendResult<SubmitReservation> {
        self.reserve_submit_impl(queue)
    }
    fn queue_submit_reserved(
        &self,
        reserved: Vec<SubmitReservation>,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
    ) -> BackendResult<()> {
        self.queue_submit_reserved_impl(reserved, lists, waits, signals)
    }
    fn queue_submit_reserved_with_accept(
        &self,
        reserved: Vec<SubmitReservation>,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
        on_accepted: &mut dyn FnMut(),
    ) -> BackendResult<()> {
        self.queue_submit_reserved_with_accept_impl(reserved, lists, waits, signals, on_accepted)
    }
    fn queue_signal(&self, queue: QueueKind, fence: FenceHandle, value: u64) -> BackendResult<()> {
        let signal = (fence, value);
        let batch = Submit2 { signals: std::slice::from_ref(&signal), ..Submit2::default() };
        self.device.submit_batch(self.device.reserve_batch(queue), &batch, Some(signal))
    }
    fn submitted_values(&self) -> [u64; 3] {
        self.device.submitted_values()
    }
    fn completed_values(&self) -> [u64; 3] {
        let values = self.device.completed_values();
        self.cmd.drain_query_host_reads();
        values
    }
    fn queue_wait(&self, queue: QueueKind, fence: FenceHandle, value: u64) -> BackendResult<()> {
        let wait = (fence, value);
        let batch = Submit2 { waits: std::slice::from_ref(&wait), ..Submit2::default() };
        self.device.submit_batch(self.device.reserve_batch(queue), &batch, None)
    }
    fn queue_clock(&self, queue: QueueKind) -> Option<(u64, u64)> {
        self.timing.queue_clock(queue)
    }
    fn cmd_barrier(
        &self,
        cmd: CmdListHandle,
        globals: &[GlobalBarrier],
        textures: &[TextureBarrier],
        buffers: &[BufferBarrier],
    ) {
        self.cmd.cmd_barrier(cmd, globals, textures, buffers);
    }
    fn cmd_legacy_barriers(&self, cmd: CmdListHandle, barriers: &[LegacyBarrier]) {
        self.cmd.cmd_legacy_barriers(cmd, barriers);
    }
    fn cmd_set_render_targets(
        &self,
        cmd: CmdListHandle,
        color: &[(ImageId, RtvDesc)],
        depth: Option<(ImageId, DsvDesc)>,
    ) {
        self.cmd.cmd_set_render_targets(cmd, color, depth);
    }
    fn cmd_clear_rtv(
        &self,
        cmd: CmdListHandle,
        image: ImageId,
        desc: &RtvDesc,
        rgba: [f32; 4],
        rects: &[Rect],
    ) {
        self.cmd.cmd_clear_rtv(cmd, image, desc, rgba, rects);
    }
    fn cmd_clear_dsv(
        &self,
        cmd: CmdListHandle,
        image: ImageId,
        desc: &DsvDesc,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: &[Rect],
    ) {
        self.cmd_clear_dsv_impl(cmd, image, desc, flags, depth, stencil, rects)
    }
    fn cmd_set_viewports(&self, cmd: CmdListHandle, viewports: &[Viewport]) {
        self.cmd.cmd_set_viewports(cmd, viewports);
    }
    fn cmd_set_scissors(&self, cmd: CmdListHandle, rects: &[Rect]) {
        self.cmd.cmd_set_scissors(cmd, rects);
    }
    fn cmd_set_blend_factor(&self, cmd: CmdListHandle, factor: [f32; 4]) {
        self.cmd.cmd_set_blend_factor(cmd, factor);
    }
    fn cmd_set_stencil_ref(&self, cmd: CmdListHandle, reference: u32) {
        self.cmd.cmd_set_stencil_ref(cmd, reference);
    }
    fn cmd_set_depth_bounds(&self, cmd: CmdListHandle, min: f32, max: f32) {
        self.cmd.cmd_set_depth_bounds(cmd, min, max);
    }
    fn cmd_set_primitive_topology(&self, cmd: CmdListHandle, topology: u32) {
        self.cmd.cmd_set_primitive_topology(cmd, topology);
    }
    fn cmd_set_pipeline(&self, cmd: CmdListHandle, pipeline: PipelineId) {
        self.cmd.cmd_set_pipeline(cmd, pipeline);
    }
    fn cmd_bind_records(&self, cmd: CmdListHandle, bind: &RecordsBind<'_>) -> BackendResult<()> {
        self.cmd.cmd_bind_records(cmd, bind)
    }
    fn cmd_set_descriptor_heaps(&self, _: CmdListHandle, _: Option<DescHeapHandle>, _: Option<DescHeapHandle>) {
        refuse_lists_call("cmd_set_descriptor_heaps");
    }
    fn cmd_set_root_constants(&self, _: CmdListHandle, _: bool, _: u32, _: &[u32], _: u32) {
        refuse_lists_call("cmd_set_root_constants");
    }
    fn cmd_set_vertex_buffers(
        &self,
        cmd: CmdListHandle,
        start_slot: u32,
        views: &[VertexBufferView],
    ) {
        self.cmd.cmd_set_vertex_buffers(cmd, start_slot, views);
    }
    fn cmd_set_index_buffer(&self, cmd: CmdListHandle, view: Option<IndexBufferView>) {
        self.cmd.cmd_set_index_buffer(cmd, view);
    }
    fn cmd_draw_instanced(
        &self,
        cmd: CmdListHandle,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) -> bool {
        let ok = self.cmd_draw_instanced_impl(cmd, vertex_count, instance_count, start_vertex, start_instance);
        counted(ok, Some(Work::TitleDraws))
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
        let ok = self.cmd_draw_indexed_instanced_impl(cmd, index_count, instance_count, start_index, base_vertex, start_instance);
        counted(ok, Some(Work::TitleDraws))
    }
    fn cmd_dispatch(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) {
        let _ = self.cmd_record_draw(cmd, &DrawRecord { call: DrawCall::Dispatch { x, y, z }, ..DrawRecord::default() });
    }
    fn cmd_dispatch_mesh(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) -> bool {
        counted(self.cmd.cmd_dispatch_mesh(cmd, x, y, z), Some(Work::TitleDraws))
    }
    fn cmd_record_draw(&self, cmd: CmdListHandle, record: &DrawRecord<'_>) -> bool {
        counted(self.cmd_record_draw_impl(cmd, record), Work::of_call(&record.call))
    }
    fn cmd_execute_indirect(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) {
        let _ = self.cmd_execute_indirect_checked(cmd, sig, max_count, arg_buf, arg_offset, count_buf);
    }
    fn cmd_execute_indirect_checked(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) -> bool {
        let kind = self.cmd_execute_indirect_checked_impl(cmd, sig, max_count, arg_buf, arg_offset, count_buf);
        counted(kind.is_some(), kind.map(Work::of_indirect))
    }
    fn cmd_execute_indirect_direct(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) {
        let _ = self.cmd_execute_indirect_direct_checked(cmd, sig, max_count, arg_buf, arg_offset, count_buf);
    }
    fn cmd_execute_indirect_direct_checked(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) -> bool {
        let kind = self.cmd_execute_indirect_direct_checked_impl(
            cmd, sig, max_count, arg_buf, arg_offset, count_buf,
        );
        counted(kind.is_some(), kind.map(Work::of_indirect))
    }
    fn cmd_copy_buffer_region(
        &self,
        cmd: CmdListHandle,
        dst: BufferId,
        dst_offset: u64,
        src: BufferId,
        src_offset: u64,
        bytes: u64,
    ) {
        self.cmd_copy_buffer_region_impl(cmd, dst, dst_offset, src, src_offset, bytes)
    }
    fn cmd_copy_buffer_regions(
        &self,
        cmd: CmdListHandle,
        dst: BufferId,
        src: BufferId,
        regions: &[CopyBufferRegion],
    ) {
        self.cmd.cmd_copy_buffer_regions(cmd, dst, src, regions);
    }
    fn cmd_zero_buffer(&self, cmd: CmdListHandle, buffer: BufferId, ranges: &[(u64, u64)]) -> bool {
        self.cmd.cmd_zero_buffer(cmd, buffer, ranges)
    }
    fn cmd_copy_image_whole(&self, cmd: CmdListHandle, dst: ImageId, src: ImageId) {
        self.cmd.cmd_copy_image_whole(cmd, dst, src);
    }
    fn cmd_copy_buffer_whole(&self, cmd: CmdListHandle, dst: BufferId, src: BufferId) {
        self.cmd.cmd_copy_buffer_whole(cmd, dst, src);
    }
    fn cmd_copy_texture_region(
        &self,
        cmd: CmdListHandle,
        dst: &TextureCopyLocation,
        dst_xyz: [u32; 3],
        src: &TextureCopyLocation,
        src_box: Option<Box3d>,
    ) {
        self.cmd_copy_texture_region_impl(cmd, dst, dst_xyz, src, src_box)
    }
    fn cmd_copy_texture_region_host(
        &self,
        cmd: CmdListHandle,
        dst: &TextureCopyLocation,
        dst_xyz: [u32; 3],
        src: &TextureCopyLocation,
        src_box: Option<Box3d>,
    ) {
        self.cmd_copy_texture_region_host_impl(cmd, dst, dst_xyz, src, src_box)
    }
    fn cmd_resolve_subresource(
        &self,
        cmd: CmdListHandle,
        dst: ImageId,
        dst_sub: u32,
        src: ImageId,
        src_sub: u32,
        format: DxgiFormat,
    ) {
        self.cmd_resolve_subresource_impl(cmd, dst, dst_sub, src, src_sub, format)
    }
    fn cmd_write_buffer_immediate(
        &self,
        cmd: CmdListHandle,
        buffer: BufferId,
        offset: u64,
        value: u32,
        bottom_of_pipe: bool,
    ) {
        self.cmd_write_buffer_immediate_impl(cmd, buffer, offset, value, bottom_of_pipe)
    }
    fn create_query_pool(&self, kind: QueryKind, count: u32) -> BackendResult<QueryPoolHandle> {
        self.timing.create_query_pool(kind, count)
    }
    fn destroy_query_pool(&self, pool: QueryPoolHandle) {
        self.timing.destroy_query_pool(pool);
    }
    fn cmd_begin_query(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        index: u32,
    ) {
        self.cmd.cmd_begin_query(cmd, pool, kind, index);
    }
    fn cmd_end_query(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        index: u32,
    ) {
        self.cmd.cmd_end_query(cmd, pool, kind, index);
    }
    fn cmd_write_timestamp(&self, cmd: CmdListHandle, pool: QueryPoolHandle, index: u32) {
        self.cmd.cmd_write_timestamp(cmd, pool, index);
    }
    fn cmd_watch_work(&self, cmd: CmdListHandle, watch: std::sync::Arc<dyn vesuvite_gpu_abi::CardWorkWatch>) -> bool {
        self.cmd.cmd_watch_work(cmd, watch)
    }
    fn cmd_resolve_query_data(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        start: u32,
        count: u32,
        dst: BufferId,
        dst_offset: u64,
    ) {
        self.cmd_resolve_query_data_impl(cmd, pool, kind, start, count, dst, dst_offset)
    }
    fn cmd_sum_counts(&self, cmd: CmdListHandle, dst: BufferId, sums: &[CountSum], pieces: &[CountPiece]) -> bool {
        self.cmd.cmd_sum_counts(cmd, dst, sums, pieces)
    }
    fn query_refusals(&self) -> QueryRefusals {
        QueryRefusals { writes: self.timing.refused_writes(), host_reads: self.timing.unread_host_reads() }
    }
    fn create_host_read_timestamps(&self, count: u32) -> BackendResult<QueryPoolHandle> {
        self.timing.create_host_read_timestamps(count)
    }
    fn read_timestamps(&self, pool: QueryPoolHandle, start: u32, out: &mut [u64]) -> bool {
        self.timing.read_timestamps(pool, start, out)
    }
    fn cmd_begin_event(&self, cmd: CmdListHandle, name: &str) {
        self.cmd.cmd_begin_event(cmd, name);
    }
    fn cmd_end_event(&self, cmd: CmdListHandle) {
        self.cmd.cmd_end_event(cmd);
    }
    fn cmd_set_marker(&self, cmd: CmdListHandle, name: &str) {
        self.cmd.cmd_set_marker(cmd, name);
    }
    fn cmd_clamp_indirect(
        &self,
        cmd: CmdListHandle,
        params: &IndirectClampParams,
        src_args_va: u64,
        count_va: u64,
        dst_args_va: u64,
        budget_va: u64,
    ) {
        self.cmd_clamp_indirect_impl(cmd, params, src_args_va, count_va, dst_args_va, budget_va)
    }
    fn cmd_indirect_budget(&self, cmd: CmdListHandle) -> Option<u64> {
        self.cmd.cmd_indirect_budget(cmd)
    }
    fn take_indirect_tripwires(&self) -> vesuvite_gpu_abi::IndirectTripwires {
        crate::prof::take_indirect_tripwires()
    }
    fn cmd_card_compare(&self, cmd: CmdListHandle, desc: &CardComparePassDesc) {
        self.cmd.cmd_card_compare(cmd, desc);
    }
    fn cmd_card_fetch(&self, cmd: CmdListHandle, desc: &CardFetchPassDesc) {
        self.cmd.cmd_card_fetch(cmd, desc);
    }
    fn cmd_retile(&self, cmd: CmdListHandle, desc: &RetilePassDesc) -> BackendResult<()> {
        self.cmd_detile(cmd, &DetilePassDesc::from(*desc))
    }
    fn cmd_detile(&self, cmd: CmdListHandle, desc: &DetilePassDesc) -> BackendResult<()> {
        self.cmd
            .run_internal_compute(cmd, |buf| self.shaders.dispatch_detile(buf, desc))
    }
    fn cmd_draw_depth_plane(
        &self,
        cmd: CmdListHandle,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
    ) {
        self.cmd_draw_depth_plane_impl(cmd, twin, depth, depth_format, sixteen_bit_steps)
    }
    fn cmd_draw_depth_plane_sub(
        &self,
        cmd: CmdListHandle,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
        first_mip: u32,
        mip_count: u32,
        first_slice: u32,
        slice_count: u32,
    ) {
        self.cmd_draw_depth_plane_sub_impl(cmd, twin, depth, depth_format, sixteen_bit_steps, first_mip, mip_count, first_slice, slice_count)
    }
    fn cmd_present_plane(
        &self,
        cmd: CmdListHandle,
        back: ImageId,
        back_size: [u32; 2],
        back_format: DxgiFormat,
        src: ImageId,
        src_format: DxgiFormat,
        blend: bool,
        exposure_mul: f32,
        paper_white_nits: f32,
        flags: u32,
    ) {
        self.cmd_present_plane_impl(cmd, back, back_size, back_format, src, src_format, blend, exposure_mul, paper_white_nits, flags)
    }
    fn cmd_nis_sharpen(
        &self,
        cmd: CmdListHandle,
        src: ImageId,
        dst: ImageId,
        format: DxgiFormat,
        config_words: &[u32; 28],
        width: u32,
        height: u32,
        hdr: bool,
    ) -> BackendResult<()> {
        self.cmd_nis_sharpen_impl(cmd, src, dst, format, config_words, width, height, hdr)
    }
    fn cmd_rt_decode_indices(
        &self,
        cmd: CmdListHandle,
        triangles: u32,
        swap: bool,
        bias: u32,
        src_va: u64,
        dst_va: u64,
    ) {
        self.cmd_rt_decode_indices_impl(cmd, triangles, swap, bias, src_va, dst_va)
    }
    fn cmd_rt_decode_positions(
        &self,
        cmd: CmdListHandle,
        vertices: u32,
        stride: u32,
        header_va: u64,
        src_va: u64,
        dst_va: u64,
    ) {
        self.cmd_rt_decode_positions_impl(cmd, vertices, stride, header_va, src_va, dst_va)
    }
    fn cmd_rt_build_instances(&self, cmd: CmdListHandle, params: &RtInstancesPassDesc) {
        self.cmd.cmd_rt_build_instances(cmd, params);
    }
    fn cmd_rt_copy_triangles(&self, cmd: CmdListHandle, params: &RtTrianglesPassDesc) {
        self.cmd.cmd_rt_copy_triangles(cmd, params);
    }
    fn cmd_rt_copy_pool(
        &self,
        cmd: CmdListHandle,
        dst_offset: u32,
        src_offset: u32,
        dwords: u32,
        pool_va: u64,
    ) {
        self.cmd_rt_copy_pool_impl(cmd, dst_offset, src_offset, dwords, pool_va)
    }
    fn rt_prebuild_info(
        &self,
        inputs: &AccelStructInputs,
        flags: u32,
    ) -> BackendResult<AccelStructPrebuildInfo> {
        self.rt.prebuild_info(inputs, flags)
    }
    fn create_accel_struct(
        &self,
        level: AccelStructLevel,
        buffer: BufferId,
        offset: u64,
        size: u64,
    ) -> BackendResult<AccelStructHandle> {
        self.rt.create_accel_struct(level, buffer, offset, size)
    }
    fn destroy_accel_struct(&self, accel: AccelStructHandle) {
        self.rt.destroy_accel_struct(accel);
    }
    fn accel_struct_gpu_address(&self, accel: AccelStructHandle) -> u64 {
        self.rt.accel_struct_gpu_address(accel)
    }
    fn cmd_build_accel_struct(
        &self,
        cmd: CmdListHandle,
        dst: AccelStructHandle,
        src: Option<AccelStructHandle>,
        inputs: &AccelStructInputs,
        flags: u32,
        scratch_va: u64,
        postbuild: Option<(BufferId, u64)>,
    ) {
        self.cmd_build_accel_struct_impl(cmd, dst, src, inputs, flags, scratch_va, postbuild)
    }
    fn cmd_copy_accel_struct(
        &self,
        cmd: CmdListHandle,
        dst: AccelStructHandle,
        src: AccelStructHandle,
        mode: AccelStructCopyMode,
    ) {
        self.cmd.cmd_copy_accel_struct(cmd, dst, src, mode);
    }
    fn cmd_build_accel_structs_checked(
        &self,
        cmd: CmdListHandle,
        builds: &[AccelStructBuild<'_>],
    ) -> Accepted {
        self.cmd_build_accel_structs_outcomes(cmd, builds).0
    }
    fn cmd_build_accel_structs_outcomes(
        &self,
        cmd: CmdListHandle,
        builds: &[AccelStructBuild<'_>],
    ) -> (Accepted, Vec<Option<AccelBuildOutcome>>) {
        self.cmd.cmd_build_accel_structs(cmd, builds)
    }
    fn cmd_write_accel_struct_compacted_sizes(
        &self,
        cmd: CmdListHandle,
        accels: &[AccelStructHandle],
        dst: BufferId,
        dst_offset: u64,
    ) {
        self.cmd
            .cmd_write_accel_struct_compacted_sizes(cmd, accels, dst, dst_offset);
    }
    fn cmd_emit_accel_struct_postbuild_info(
        &self,
        cmd: CmdListHandle,
        accel: AccelStructHandle,
        kind: RtPostbuildInfoKind,
        dst: BufferId,
        dst_offset: u64,
    ) {
        self.cmd_emit_accel_struct_postbuild_info_impl(cmd, accel, kind, dst, dst_offset)
    }
    fn hdr_display_info(&self) -> Option<[f32; 3]> {
        self.swapchain.hdr_display_info()
    }
    fn create_swapchain(
        &self,
        width: u32,
        height: u32,
        format: DxgiFormat,
        hdr10: bool,
    ) -> BackendResult<SwapchainHandle> {
        self.create_swapchain_impl(width, height, format, hdr10)
    }
    fn resize_swapchain(
        &self,
        swapchain: SwapchainHandle,
        width: u32,
        height: u32,
        format: DxgiFormat,
        hdr10: bool,
    ) -> BackendResult<()> {
        self.resize_swapchain_impl(swapchain, width, height, format, hdr10)
    }
    fn destroy_swapchain(&self, swapchain: SwapchainHandle) {
        self.swapchain.destroy_swapchain(swapchain);
    }
    fn swapchain_wish_images(&self, images: u32) -> BackendResult<()> {
        self.swapchain.wish_images(images)
    }
    fn swapchain_acquire_next(&self, swapchain: SwapchainHandle) -> BackendResult<(u32, ImageId)> {
        self.swapchain.acquire_next(swapchain)
    }
    fn swapchain_bind_writer(
        &self,
        swapchain: SwapchainHandle,
        image_index: u32,
        cmd: CmdListHandle,
    ) -> BackendResult<()> {
        self.swapchain.bind_writer(swapchain, image_index, cmd)
    }
    fn swapchain_present(
        &self,
        swapchain: SwapchainHandle,
        image_index: u32,
        tearing: bool,
        frame_id: u64,
    ) -> BackendResult<PresentStatus> {
        self.swapchain_present_impl(swapchain, image_index, tearing, frame_id)
    }
    fn swapchain_present_counted(&self, swapchain: SwapchainHandle, image_index: u32, frame_id: u64, shows: vesuvite_gpu_abi::Shows) -> BackendResult<PresentStatus> {
        self.swapchain.present_counted(swapchain, image_index, frame_id, shows)
    }
    fn swapchain_answers(&self) -> vesuvite_gpu_abi::PresentAnswers {
        self.swapchain.answers()
    }
    fn swapchain_pacing(&self) -> Option<(vesuvite_gpu_abi::PresentPacing, vesuvite_gpu_abi::ConfirmedSteps)> {
        self.swapchain.pacing()
    }
    fn swapchain_screen_by(&self, ask: fn() -> Option<(std::time::Duration, String)>) {
        self.swapchain.screen_by(ask);
    }
    fn swapchain_client_size(&self, swapchain: SwapchainHandle) -> Option<[u32; 2]> {
        self.swapchain.client_size(swapchain)
    }
    fn swapchain_is_hdr10(&self, swapchain: SwapchainHandle) -> bool {
        self.swapchain.is_hdr10(swapchain)
    }
    fn swapchain_dpi(&self, swapchain: SwapchainHandle) -> Option<(u32, u32)> {
        self.swapchain.dpi(swapchain)
    }
    fn swapchain_toggle_fullscreen(&self, swapchain: SwapchainHandle) {
        self.swapchain.toggle_fullscreen(swapchain);
    }
    fn upscaler_prepare(&self) -> UpscalerCaps {
        self.upscale.upscaler_prepare()
    }
    fn upscaler_create(
        &self,
        cmd: CmdListHandle,
        desc: &UpscalerCreateDesc,
    ) -> BackendResult<UpscalerHandle> {
        self.upscale.upscaler_create(cmd, desc)
    }
    fn upscaler_evaluate(
        &self,
        cmd: CmdListHandle,
        handle: UpscalerHandle,
        eval: &UpscalerEvalDesc,
    ) -> BackendResult<()> {
        self.upscale.upscaler_evaluate(cmd, handle, eval)
    }
    fn upscaler_destroy(&self, handle: UpscalerHandle) {
        self.upscale.upscaler_destroy(handle);
    }
    fn framegen_caps(&self) -> FrameGenCaps {
        self.upscale.framegen_caps()
    }
    fn framegen_create(
        &self,
        cmd: CmdListHandle,
        desc: &FrameGenCreateDesc,
    ) -> BackendResult<FrameGenHandle> {
        self.upscale.framegen_create(cmd, desc)
    }
    fn framegen_evaluate(
        &self,
        cmd: CmdListHandle,
        handle: FrameGenHandle,
        eval: &FrameGenEvalDesc,
    ) -> BackendResult<()> {
        self.upscale.framegen_evaluate(cmd, handle, eval)
    }
    fn framegen_destroy(&self, handle: FrameGenHandle) {
        self.upscale.framegen_destroy(handle);
    }
    fn reflex_set_sleep_mode(
        &self,
        swapchain: Option<SwapchainHandle>,
        low_latency: bool,
        boost: bool,
        min_interval_us: u32,
    ) -> bool {
        self.reflex_set_sleep_mode_impl(swapchain, low_latency, boost, min_interval_us)
    }
    fn reflex_sleep(&self, swapchain: Option<SwapchainHandle>, frame_id: u64) -> bool {
        self.upscale.reflex_sleep(swapchain, frame_id)
    }
    fn reflex_set_marker(
        &self,
        swapchain: Option<SwapchainHandle>,
        frame_id: u64,
        kind: LatencyMarkerKind,
    ) -> bool {
        self.upscale.reflex_set_marker(swapchain, frame_id, kind)
    }
    fn parity_record_host_table_origins(
        &self,
        cmd: CmdListHandle,
        origins: &[HostTableSlotOrigin],
    ) {
        if !PipelineManager::parity_enabled() {
            return;
        }
        HOST_TABLE_ORIGINS.record(self.parity_origin_owner(), cmd, origins);
    }
    fn parity_finalize_for_shutdown(&self) -> ParityBackendFinalize {
        finalize_parity_shutdown(
            PipelineManager::parity_enabled(),
            || self.flush_workers(),
            || {
                let sink = PipelineManager::parity_sink();
                self.device.finalize_qfot(sink);
                HOST_TABLE_ORIGINS.remove_owner(self.parity_origin_owner());
            },
        )
    }
    fn parity_register_counters(&self) {
        PipelineManager::parity_register_counters();
    }
}

#[cfg(test)]
mod device_fate_tests {
    use super::teardown_tests::backend_or_skip;
    use super::*;

    #[test]
    fn teardown_keep_for_process_exit_idles_without_destroying_the_device() {
        let Some(backend) = backend_or_skip() else { return };
        assert!(backend.flush_workers(), "a clean worker flush must report true");
        assert!(backend.flush_workers(), "a repeated worker flush must stay idempotent");
        backend.teardown_device(DeviceFate::KeepForProcessExit);
        assert!(!backend.device.is_destroyed(), "KeepForProcessExit must leave VkDevice alive");
        assert!(!backend.descriptors.is_torn_down(), "KeepForProcessExit must not destroy device children");
        assert!(
            backend.create_swapchain(64, 64, DxgiFormat::R8G8B8A8_UNORM, false).is_err(),
            "KeepForProcessExit must close WSI admission"
        );
        backend.teardown_device(DeviceFate::Destroy);
        assert!(backend.device.is_destroyed(), "a later Destroy must still tear the device down");
    }

    #[test]
    fn backend_reentry_from_shutdown_owner_returns_without_deadlocking() {
        let Some(backend) = backend_or_skip() else { return };
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            {
                let _gate = backend.try_enter_shutdown().expect("the first entry takes the shutdown gate");
                assert!(backend.is_shutdown_owner());
                assert!(!backend.flush_workers(), "a re-entered worker flush must refuse");
                backend.teardown_device(DeviceFate::KeepForProcessExit);
                backend.teardown_device(DeviceFate::Destroy);
                assert!(!backend.device.is_destroyed(), "a re-entered teardown must not touch the device");
            }
            assert!(!backend.is_shutdown_owner(), "dropping the gate must clear the owner");
            assert!(backend.flush_workers(), "the gate must be reusable once released");
            backend.teardown_device(DeviceFate::Destroy);
            assert!(backend.device.is_destroyed());
            done_tx.send(()).unwrap();
        });
        done_rx
            .recv_timeout(std::time::Duration::from_secs(15))
            .expect("a re-entered backend shutdown deadlocked on shutdown_lock");
        worker.join().unwrap();
    }

    #[test]
    fn shutdown_owner_reentry_refuses_every_entry_without_touching_shutdown_lock() {
        let Some(backend) = backend_or_skip() else { return };
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            {
                let held = backend.shutdown_lock.lock().unwrap();
                let owner = backend.enter_shutdown_owner();
                assert!(backend.is_shutdown_owner());
                assert!(!backend.flush_workers(), "an owner-only re-entered flush must refuse");
                backend.teardown_device(DeviceFate::KeepForProcessExit);
                backend.teardown_device(DeviceFate::Destroy);
                assert!(!backend.device.is_destroyed(), "an owner-only re-entered Destroy must not tear down");
                drop(owner);
                drop(held);
            }
            assert!(!backend.is_shutdown_owner(), "dropping the owner guard must clear the owner");
            let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _owner = backend.enter_shutdown_owner();
                panic!("shutdown unwinds while owning");
            }));
            assert!(unwound.is_err());
            assert!(!backend.is_shutdown_owner(), "an unwound owner guard must restore the previous owner");
            backend.teardown_device(DeviceFate::Destroy);
            assert!(backend.device.is_destroyed());
            assert!(!backend.is_shutdown_owner(), "Destroy must release ownership once shutdown returns");
            done_tx.send(()).unwrap();
        });
        done_rx
            .recv_timeout(std::time::Duration::from_secs(15))
            .expect("an owner-only re-entry locked shutdown_lock it never needed");
        worker.join().unwrap();
    }

    #[test]
    fn destroy_failed_pipelines_keep_the_device_alive() {
        let Some(backend) = backend_or_skip() else { return };
        assert!(backend.flush_workers());
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            backend.pipelines.shutdown_coordinator().run_destroy(|| panic!("pipeline destroy unwinds"))
        }));
        assert!(unwound.is_err());
        assert!(!backend.pipelines.destroy_pipelines(), "DestroyFailed must report failure");
        assert!(!backend.destroy_device_children(), "a failed pipeline destroy must fail child teardown");
        backend.teardown_device(DeviceFate::Destroy);
        assert!(!backend.device.is_destroyed(), "vkDestroyDevice must not run while pipelines may be live");
        // Pipelines may still be live, so leak the device the way process exit would instead of dropping it.
        std::mem::forget(backend);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn live_timeline_poller_drop_stops_thread_and_concurrent_destroy_stays_safe() {
        let Some(backend) = backend_or_skip() else { return };
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            let poller = backend.spawn_live_timeline_poller().expect("spawn the first poller");
            assert!(poller.wait_for_tick_above(0, std::time::Duration::from_secs(5)).is_some());
            assert!(poller.is_running());
            let fence = poller.fence;
            drop(poller);
            assert!(backend.device.fence_semaphore(fence).is_none(), "Drop must destroy the tracked fence");

            let poller2 = backend.spawn_live_timeline_poller().expect("spawn the second poller");
            assert!(poller2.wait_for_tick_above(0, std::time::Duration::from_secs(5)).is_some());
            assert!(poller2.is_running(), "the second poller must be inside vkWaitSemaphores at Destroy");
            backend.teardown_device(DeviceFate::Destroy);
            assert!(backend.device.is_destroyed(), "Destroy must tear the device down under a live poller");
            loop {
                match poller2.tick_rx.recv_timeout(std::time::Duration::from_secs(5)) {
                    Ok(_) => {}
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(e) => panic!("the poller kept running after Destroy: {e}"),
                }
            }
            drop(poller2);
            done_tx.send(()).unwrap();
        });
        done_rx
            .recv_timeout(std::time::Duration::from_secs(20))
            .expect("poller Drop or a Destroy under a live poller hung");
        worker.join().unwrap();
    }

    #[cfg(target_os = "linux")]
    fn write_stdout_raw(msg: &str) {
        unsafe { libc::write(1, msg.as_ptr().cast(), msg.len()) };
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn vulkan_timeline_poller_child() {
        if std::env::var_os("VSV_VK_TIMELINE_CHILD").is_none() {
            return;
        }
        let Some(backend) = backend_or_skip() else {
            write_stdout_raw("VK_CHILD_SKIP\n");
            unsafe { libc::_exit(0) };
        };
        let poller = backend.spawn_live_timeline_poller().expect("spawn the live timeline poller");
        let tick_past = |floor: u64| {
            poller
                .wait_for_tick_above(floor, std::time::Duration::from_secs(5))
                .unwrap_or_else(|| panic!("the timeline poller stopped ticking after tick {floor}"))
        };
        tick_past(0);
        assert!(backend.flush_workers(), "a clean worker flush must report true");
        backend.teardown_device(DeviceFate::KeepForProcessExit);
        assert!(!backend.device.is_destroyed(), "KeepForProcessExit must leave VkDevice alive");
        let ticks_before = poller.ticks();
        let ticks_after = tick_past(ticks_before);
        assert!(ticks_after > ticks_before, "vkWaitSemaphores must keep looping after KeepForProcessExit");
        assert!(poller.is_running(), "the timeline poller must still be inside Vulkan at _exit");
        write_stdout_raw("VK_CHILD_OK\n");
        unsafe { libc::_exit(0) };
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn vulkan_active_timeline_poller_exits_cleanly_in_child() {
        use std::io::Read as _;
        use std::os::unix::process::ExitStatusExt as _;
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "vk_backend::device_fate_tests::vulkan_timeline_poller_child", "--nocapture"])
            .env("VSV_VK_TIMELINE_CHILD", "1")
            .stdout(std::process::Stdio::piped())
            .spawn()
            .expect("re-exec the test binary");
        let pid = child.id() as libc::pid_t;
        let mut stdout = child.stdout.take().unwrap();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let reaper = std::thread::spawn(move || {
            let mut out = String::new();
            let _ = stdout.read_to_string(&mut out);
            done_tx.send((child.wait().unwrap(), out)).unwrap();
        });
        let Ok((status, out)) = done_rx.recv_timeout(std::time::Duration::from_secs(15)) else {
            unsafe { libc::kill(pid, libc::SIGKILL) };
            reaper.join().unwrap();
            panic!("the timeline-poller child hung past 15 s at process exit");
        };
        reaper.join().unwrap();
        assert_eq!(status.signal(), None, "the child died on a signal: {status:?}\n{out}");
        assert_eq!(status.code(), Some(0), "child status {status:?}\n{out}");
        if out.contains("VK_CHILD_SKIP") {
            return crate::device_gate::skip("no Vulkan device in the child");
        }
        assert!(out.contains("VK_CHILD_OK"), "the child never reached _exit:\n{out}");
    }
}

#[cfg(test)]
mod parity_forwarding_tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use vesuvite_gpu_abi::CmdListHandle;
    use vesuvite_gpu_abi::parity::{HostTableSlotOrigin, ParityBackendFinalize};

    use super::{HostTableOriginStore, finalize_parity_shutdown};

    fn origin(slot: u32, binding: u32, element: u32) -> HostTableSlotOrigin {
        HostTableSlotOrigin {
            logical_heap_id: 7,
            logical_slot: slot,
            physical_binding: binding,
            physical_element: element,
            is_sampler: false,
        }
    }

    #[test]
    fn parity_host_table_origin_store_records_takes_and_clears_by_owner() {
        let store = HostTableOriginStore::new();
        let cmd1 = CmdListHandle::from_parts(1, 1);
        let cmd2 = CmdListHandle::from_parts(2, 1);

        store.record(100, cmd1, &[]);
        assert!(store.entries.get().is_none(), "empty record must not allocate store");

        let a = origin(10, 0, 10);
        let b = origin(11, 0, 11);
        let c = origin(20, 1, 0);
        store.record(100, cmd1, &[a]);
        store.record(100, cmd1, &[b]);
        store.record(100, cmd2, &[c]);
        store.record(200, cmd1, &[c]);

        assert_eq!(store.take(100, cmd1), vec![a, b]);
        assert!(store.take(100, cmd1).is_empty());
        assert_eq!(store.take(200, cmd1), vec![c]);

        store.record(200, cmd2, &[a]);
        store.remove_owner(100);
        assert!(store.take(100, cmd2).is_empty());
        assert_eq!(store.take(200, cmd2), vec![a]);
    }

    #[test]
    fn parity_finalize_shutdown_reports_incomplete_on_drain_failure_and_skips_when_disabled() {
        let flush_calls = AtomicUsize::new(0);
        let clear_calls = AtomicUsize::new(0);

        let off = finalize_parity_shutdown(
            false,
            || {
                flush_calls.fetch_add(1, Ordering::SeqCst);
                true
            },
            || {
                clear_calls.fetch_add(1, Ordering::SeqCst);
            },
        );
        assert_eq!(off, ParityBackendFinalize::default());
        assert_eq!(flush_calls.load(Ordering::SeqCst), 0);
        assert_eq!(clear_calls.load(Ordering::SeqCst), 0);

        let ok = finalize_parity_shutdown(
            true,
            || {
                flush_calls.fetch_add(1, Ordering::SeqCst);
                true
            },
            || {
                clear_calls.fetch_add(1, Ordering::SeqCst);
            },
        );
        assert_eq!(ok, ParityBackendFinalize::default());
        assert_eq!(flush_calls.load(Ordering::SeqCst), 1);
        assert_eq!(clear_calls.load(Ordering::SeqCst), 1);

        let failed = finalize_parity_shutdown(
            true,
            || {
                flush_calls.fetch_add(1, Ordering::SeqCst);
                false
            },
            || {
                clear_calls.fetch_add(1, Ordering::SeqCst);
            },
        );
        assert!(failed.incomplete);
        assert!(failed.note.as_deref().is_some_and(|n| !n.is_empty()));
        assert_eq!(flush_calls.load(Ordering::SeqCst), 2);
        assert_eq!(clear_calls.load(Ordering::SeqCst), 2);
    }
}

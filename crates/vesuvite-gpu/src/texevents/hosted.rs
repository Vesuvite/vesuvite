#[allow(unused_imports)]
use super::*;

/// A host texture of the registry.
///
/// The event that makes it only describes it. The texture itself is made
/// by the first that needs it ([`Hosted::texture`]): the texture thread,
/// handed the event's upload at once, before it reads the bytes; or, if
/// they come first, the drain that sends the upload or a bind or copy that
/// makes a slot showing it. Nothing of the title's call needs it: the call
/// writes a record, and the levels' footprints follow from the
/// description. Placing a texture in a heap in the title's call took 3.5
/// ms of a 20 ms stretch of the title's serial thread where many views
/// were written (a kernel trace).
pub(crate) struct Hosted {
    /// The host's description of it.
    pub(super) desc: HostDesc,
    /// The title's description it is made from ([`Shape`]'s).
    pub(super) title: [u32; 14],
    /// The texture and its bytes on the card, once made; `None` inside:
    /// the host had no memory for it.
    pub(super) made: OnceLock<Option<(HostImage, u64)>>,
    /// The kind of event that made it (not [`AGAIN`]), or [`MIP_HANDLE`].
    pub(super) kind: usize,
    /// It has had a drain: it is in the shader-read state.
    pub(super) ready: AtomicBool,
    /// The submission whose lists its first drain's copy went ahead of (0:
    /// not drained yet): a list of a submission before it may run before
    /// the copy.
    pub(super) sent: AtomicU64,
    /// Copies into it queued and not drained yet.
    pub(super) queued: std::sync::atomic::AtomicU32,
    /// Its entry left the registry (released, or replaced by a later event
    /// at its address). A
    /// mip handle's texture may be the entry of several handles at once, and
    /// leave and enter again (`crate::mips`, the kept textures): it has left
    /// when the last entry that held it has ([`Hosted::enter`],
    /// [`Hosted::leave`], under the registry's lock).
    pub(super) entry_state: std::sync::atomic::AtomicU32,
    /// The state each drain leaves it in, where every slot showing it reads
    /// it: the shader-read state ([`SHADER_READ`]); with a copy source too
    /// for a loaded handle's texture ([`Hosted::for_loaded`]).
    pub(super) rest: HostState,
    /// Whose it is and what was given to it.
    pub(super) book: Book,
    /// Frames in a row in which its work was refused; from [`REFUSALS`] on it is given up.
    pub(super) refusals: AtomicU32,
    /// The frame of the last, plus one (0: none): a frame's many submissions count once.
    pub(super) refused_in: AtomicU64,
    /// Diagnostics: the first title level from which every level's bytes
    /// were there at its last read that went into a copy
    /// (`crate::texlevels::NEVER_READ`, `NONE_THERE`), for `crate::texlevels`.
    #[cfg(feature = "diagnostics")]
    pub(super) present: std::sync::atomic::AtomicU32,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Hosted {}
// SAFETY: as above.
unsafe impl Sync for Hosted {}

/// Host textures of the registry alive, and their bytes; made and retired
/// by event kind (and those of mip handles), since the start.
pub(super) static ALIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The same by what a texture takes of its heap: up to each of
/// [`SIZES`], then more; the count and the bytes.
pub(super) static ALIVE_BY: [[AtomicU64; 2]; SIZES.len() + 1] = [const { [AtomicU64::new(0), AtomicU64::new(0)] }; SIZES.len() + 1];
/// Bounds of [`ALIVE_BY`] size classes in bytes (default alignment is at least 64 KiB).
pub(super) const SIZES: [u64; 7] = [16 << 10, 32 << 10, 64 << 10, 128 << 10, 256 << 10, 1 << 20, 4 << 20];

/// The class of [`ALIVE_BY`] a texture of `bytes` is in.
pub(super) fn size_class(bytes: u64) -> usize {
    SIZES.iter().position(|&most| bytes <= most).unwrap_or(SIZES.len())
}
pub(super) static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(super) static RETIRED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Host textures of the registry made, by who needed them first
/// ([`Maker`]), and those the host had no memory for; those made with
/// another description than the one their footprints were worked out from
/// (must be 0).
pub(super) static MADE_BY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub(super) static NOT_MADE: AtomicU64 = AtomicU64::new(0);
pub(super) static MADE_UNLIKE: AtomicU64 = AtomicU64::new(0);

/// Frames in a row in which a texture's work is refused, by itself, before it is given up.
pub(crate) const REFUSALS: u32 = 3;

/// Who needed a registry texture first and so made it.
#[derive(Clone, Copy)]
pub(crate) enum Maker {
    /// The texture thread, before it reads the levels' bytes.
    Thread = 0,
    /// A drain: its upload, or the read the texture thread had not
    /// reached.
    Drain = 1,
    /// A bind or a copy that makes a slot showing it.
    Slot = 2,
}

impl Hosted {
    /// For the levels of `shape`: described, not made yet. `None`: the
    /// description is no texture's.
    pub(super) fn make(shape: &Shape, kind: usize) -> Option<Hosted> {
        crate::host::host()?;
        let desc = crate::resource::placed_host_desc(&shape.desc)?;
        Some(Hosted {
            desc,
            title: shape.desc,
            made: OnceLock::new(),
            kind,
            ready: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            queued: Default::default(),
            entry_state: Default::default(),
            rest: SHADER_READ,
            book: Default::default(),
            refusals: Default::default(),
            refused_in: Default::default(),
            #[cfg(feature = "diagnostics")]
            present: std::sync::atomic::AtomicU32::new(crate::texlevels::NEVER_READ),
        })
    }

    /// For the levels of a mip handle's `shape` (`crate::mips`): described,
    /// not made yet. `None`: the description is no texture's.
    pub(crate) fn for_handle(shape: &Shape) -> Option<Arc<Hosted>> {
        Hosted::make(shape, MIP_HANDLE).map(Arc::new)
    }

    /// For a loaded handle's texture of `shape` (`crate::mips`): as
    /// [`Hosted::for_handle`], resting in the shader-read and copy-source
    /// states together, which a view and a copy out of it both read with
    /// no move (`crate::mips::level_image`).
    pub(crate) fn for_loaded(shape: &Shape) -> Option<Arc<Hosted>> {
        let mut hosted = Hosted::make(shape, MIP_HANDLE)?;
        hosted.rest = SHADER_READ | ResourceState::COPY_SOURCE.0;
        Some(Arc::new(hosted))
    }

    /// The state each drain leaves it in ([`Hosted::rest`]).
    pub(crate) fn rest(&self) -> HostState {
        self.rest
    }

    /// Whose it is and what was given to it.
    pub(crate) fn book(&self) -> &Book {
        &self.book
    }

    /// Frames in which its work was refused since some went.
    pub(crate) fn refusals(&self) -> u32 {
        self.refusals.load(Relaxed)
    }

    /// Refused in this frame, by itself: whether that is the frame it is given up in.
    pub(crate) fn refuse(&self) -> bool {
        let frame = crate::frame::current() + 1;
        self.refused_in.swap(frame, Relaxed) != frame && self.refusals.fetch_add(1, Relaxed) + 1 == REFUSALS
    }

    /// Its work went.
    pub(crate) fn accepted(&self) {
        self.refusals.store(0, Relaxed);
    }

    /// It is never sent again: its work was refused [`REFUSALS`] times, or was to be filled from such a texture ([`Hosted::give_up`]).
    pub(crate) fn given_up(&self) -> bool {
        self.refusals() >= REFUSALS
    }

    pub(crate) fn give_up(&self) {
        self.refusals.store(REFUSALS, Relaxed);
    }

    /// Its name and size, for a line.
    pub(crate) fn said(&self) -> String {
        self.book.said(&self.title)
    }

    /// The host's description of it.
    pub(crate) fn desc(&self) -> &HostDesc {
        &self.desc
    }

    /// A drain moved it to the shader-read state, ahead of a submission
    /// that is not yet the one readers may rely on ([`Hosted::set_sent`]
    /// is told that one): a mip handle's texture between its first upload
    /// and the completion of its level set.
    pub(crate) fn drained(&self) {
        self.ready.store(true, Relaxed);
    }

    /// Diagnostics: a read of `shape`'s levels at `address` for a copy into
    /// it found `missing` bytes of them not there: the first level from
    /// which all were there is noted ([`complete_from`]).
    #[cfg(feature = "diagnostics")]
    pub(super) fn read_for_copy(&self, address: u64, shape: &Shape, missing: u64) {
        let present = if missing == 0 { shape.held } else { complete_from(address, shape) };
        self.present.store(present, Relaxed);
    }

    fn init_texture_with(
        &self,
        by: Maker,
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        alloc: impl FnOnce(&[u32; 14]) -> Option<(HostImage, u64)>,
    ) -> Option<(HostImage, u64)> {
        let _zone = vesuvite_tracy::zone!("texture events: a host texture for the placement");
        let Some((texture, bytes)) = alloc(&self.title) else {
            NOT_MADE.fetch_add(1, Relaxed);
            return None;
        };
        let made = backend.image_desc(texture);
        let d = &self.desc;
        let unlike = (made.dimension, made.width, made.height, made.depth_or_array_size, made.mip_levels)
            != (d.dimension, d.width, d.height, d.depth_or_array_size, d.mip_levels)
            || (made.format, made.sample_desc.count) != (d.format, d.sample_desc.count);
        if unlike && MADE_UNLIKE.fetch_add(1, Relaxed) == 0 {
            tracing::error!(
                ?made,
                described = ?d,
                "texture events: a host texture was made with another description than the one its levels' \
                 footprints were worked out from (said once; counted)"
            );
        }
        ALIVE[0].fetch_add(1, Relaxed);
        ALIVE[1].fetch_add(bytes, Relaxed);
        let sized = &ALIVE_BY[size_class(bytes)];
        sized[0].fetch_add(1, Relaxed);
        sized[1].fetch_add(bytes, Relaxed);
        MADE[self.kind].fetch_add(1, Relaxed);
        MADE_BY[by as usize].fetch_add(1, Relaxed);
        Some((texture, bytes))
    }

    /// The texture, made now if none needed it before (`by`: who asks; one
    /// that asks while another makes it waits for that one's). `None`:
    /// the host had no memory for it, and has none at any later ask.
    pub(crate) fn texture(&self, by: Maker) -> Option<&HostImage> {
        self.made
            .get_or_init(|| {
                let backend = crate::backend::backend()?;
                self.init_texture_with(by, backend, crate::resource::placed_host_texture)
            })
            .as_ref()
            .map(|(texture, _)| texture)
    }

    #[cfg(test)]
    pub(crate) fn test_unmade_for_handle(shape: &Shape) -> Arc<Hosted> {
        let desc = crate::resource::placed_host_desc(&shape.desc).unwrap_or_default();
        Arc::new(Hosted {
            desc,
            title: shape.desc,
            made: OnceLock::new(),
            kind: MIP_HANDLE,
            ready: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            queued: Default::default(),
            entry_state: Default::default(),
            rest: SHADER_READ,
            book: Default::default(),
            refusals: Default::default(),
            refused_in: Default::default(),
            #[cfg(feature = "diagnostics")]
            present: std::sync::atomic::AtomicU32::new(crate::texlevels::NEVER_READ),
        })
    }

    /// The submission it was marked sent with (0: none).
    #[cfg(test)]
    pub(crate) fn test_sent(&self) -> u64 {
        self.sent.load(Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn test_was_attempted(&self) -> bool {
        self.made.get().is_some()
    }

    #[cfg(test)]
    pub(crate) fn texture_with_backend(
        &self,
        by: Maker,
        backend: &dyn vesuvite_gpu_abi::HostBackend,
    ) -> Option<&HostImage> {
        self.made
            .get_or_init(|| {
                self.init_texture_with(by, backend, |t| {
                    crate::resource::placed_host_texture_with(backend, t)
                })
            })
            .as_ref()
            .map(|(texture, _)| texture)
    }

    /// The texture if it was made.
    pub(crate) fn made(&self) -> Option<&HostImage> {
        self.made.get()?.as_ref().map(|(texture, _)| texture)
    }

    /// Its bytes on the card, if it was made.
    pub(crate) fn bytes(&self) -> Option<u64> {
        self.made.get()?.as_ref().map(|(_, bytes)| *bytes)
    }

    /// The host had no memory for it (it never will).
    pub(crate) fn unmade(&self) -> bool {
        matches!(self.made.get(), Some(None))
    }

    /// An entry of the registry holds it from now on.
    pub(super) fn enter(&self) {
        let _ = self.entry_state.fetch_update(
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
            |s| Some((((s >> 1).saturating_add(1).min(u32::MAX >> 1)) << 1) | 1),
        );
    }

    /// An entry that held it left the registry: it has left with the last.
    pub(super) fn leave(&self) {
        let _ = self.entry_state.fetch_update(
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
            |s| Some((((s >> 1).saturating_sub(1)) << 1) | 1),
        );
    }

    pub(super) fn has_left(&self) -> bool {
        self.entry_state.load(std::sync::atomic::Ordering::Acquire) == 1
    }

    /// Whether it has had a drain (it is in the shader-read state).
    pub(crate) fn ready(&self) -> bool {
        self.ready.load(Relaxed)
    }

    /// Its drain is recorded: its copy went ahead of submission `number`'s
    /// lists (the first such number is kept).
    pub(crate) fn set_sent(&self, number: u64) {
        let first = self.sent.compare_exchange(0, number, Relaxed, Relaxed).is_ok();
        self.ready.store(true, Relaxed);
        if first {
            RECORDS_TEX_SHOWN.hit();
            use crate::descriptor::cardrec::{changed, now::{Key, TextureId}};
            changed(Key::Upload(TextureId::of(self)));
        }
    }
}

static RECORDS_TEX_SHOWN: vesuvite_core::FaultCounter = vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Count, "gpu.texture", "records_tex_shown")
    .what("textures whose first copy a drain queued, of which the records that name them were told");

impl Drop for Hosted {
    fn drop(&mut self) {
        // (One that left before any needed it was never made.)
        let Some(Some((texture, bytes))) = self.made.take() else { return };
        ALIVE[0].fetch_sub(1, Relaxed);
        ALIVE[1].fetch_sub(bytes, Relaxed);
        let by = &ALIVE_BY[size_class(bytes)];
        by[0].fetch_sub(1, Relaxed);
        by[1].fetch_sub(bytes, Relaxed);
        RETIRED[self.kind].fetch_add(1, Relaxed);
        // A running submission or secondary classic set0 copy may still read it.
        if let Some(host) = crate::host::host() {
            host.retire_image(texture);
        } else if let Some(b) = crate::backend::backend() {
            b.destroy_image(texture);
        }
    }
}

#[cfg(test)]
mod streamed_bytes_tests {
    use super::*;
    use vesuvite_gpu_abi::{
        BackendError, CmdListHandle, GlobalBarrier, HostBackend, RetilePassDesc, StreamedAllocInfo,
    };

    struct CountingStreamedBackend {
        image: ImageId,
        bytes: u64,
        last_desc: Mutex<Option<ResourceDesc>>,
        alloc_streamed_calls: AtomicU64,
        resource_alloc_info_calls: AtomicU64,
    }

    impl HostBackend for CountingStreamedBackend {
        fn capabilities(&self) -> vesuvite_gpu_abi::DeviceCapabilities { vesuvite_gpu_abi::DeviceCapabilities::default() }
        fn format_supports_rt_uav(&self, _format: DxgiFormat) -> bool { false }
        fn format_supports_typed_uav_load(&self, _format: DxgiFormat) -> bool { false }
        fn video_memory_info(&self) -> Option<vesuvite_gpu_abi::VideoMemoryInfo> { None }
        fn device_removed_reason(&self) -> Option<String> { None }
        fn set_buffer_debug_name(&self, _buffer: vesuvite_gpu_abi::BufferId, _name: &str) {}
        fn set_image_debug_name(&self, _image: ImageId, _name: &str) {}
        fn set_pipeline_debug_name(&self, _pipeline: vesuvite_gpu_abi::PipelineId, _name: &str) {}
        fn flush_debug_messages(&self) {}
        fn wait_idle(&self) {}
        fn create_heap(&self, _kind: MemoryKind, _pool: MemoryPool, _size: u64, _allow_textures: bool) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::HeapId> { Err(BackendError::Unsupported("mock".into())) }
        fn destroy_heap(&self, _heap: vesuvite_gpu_abi::HeapId) {}
        fn create_buffer(&self, _kind: MemoryKind, _pool: MemoryPool, _size: u64, _uav: bool, _accel_struct: bool) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::BufferId> { Err(BackendError::Unsupported("mock".into())) }
        fn create_placed_buffer(&self, _heap: vesuvite_gpu_abi::HeapId, _offset: u64, _size: u64, _uav: bool) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::BufferId> { Err(BackendError::Unsupported("mock".into())) }
        fn create_reserved_buffer(&self, _size: u64, _initial_state: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::BufferId> { Err(BackendError::Unsupported("mock".into())) }
        fn destroy_buffer(&self, _buffer: vesuvite_gpu_abi::BufferId) {}
        fn buffer_gpu_address(&self, _buffer: vesuvite_gpu_abi::BufferId) -> u64 { 0 }
        fn buffer_mapped_ptr(&self, _buffer: vesuvite_gpu_abi::BufferId) -> Option<*mut u8> { None }
        fn buffer_desc(&self, _buffer: vesuvite_gpu_abi::BufferId) -> ResourceDesc { ResourceDesc::default() }
        fn queue_bind_sparse(&self, _queue: vesuvite_gpu_abi::QueueKind, _ops: &[vesuvite_gpu_abi::SparseBindOp], _wait_fence: Option<(vesuvite_gpu_abi::FenceHandle, u64)>, _signal_fence: Option<(vesuvite_gpu_abi::FenceHandle, u64)>) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
        fn create_image(&self, _pool: MemoryPool, _desc: &ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<vesuvite_gpu_abi::ClearValue>) -> vesuvite_gpu_abi::BackendResult<ImageId> { Err(BackendError::Unsupported("mock".into())) }
        fn create_placed_image(&self, _heap: vesuvite_gpu_abi::HeapId, _offset: u64, _desc: &ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<vesuvite_gpu_abi::ClearValue>) -> vesuvite_gpu_abi::BackendResult<ImageId> { Err(BackendError::Unsupported("mock".into())) }
        fn alloc_streamed_image(&self, desc: &ResourceDesc, _initial_state: u32, _may_grow: bool) -> vesuvite_gpu_abi::BackendResult<(ImageId, StreamedAllocInfo)> {
            self.alloc_streamed_calls.fetch_add(1, Relaxed);
            *self.last_desc.lock().unwrap_or_else(|e| e.into_inner()) = Some(*desc);
            Ok((self.image, StreamedAllocInfo { bytes: self.bytes, how: 2, saved: 16_384 }))
        }
        fn streamed_allocator_stats(&self) -> Option<vesuvite_gpu_abi::StreamedStats> { None }
        fn destroy_image(&self, _image: ImageId) {}
        fn image_desc(&self, _image: ImageId) -> ResourceDesc {
            self.last_desc.lock().unwrap_or_else(|e| e.into_inner()).unwrap_or_default()
        }
        fn resource_allocation_info(&self, _desc: &ResourceDesc) -> (u64, u64) {
            self.resource_alloc_info_calls.fetch_add(1, Relaxed);
            (self.bytes.wrapping_add(0x10_0000), 65_536)
        }
        fn alias_requirements(&self, _desc: &ResourceDesc, _castable_formats: &[DxgiFormat]) -> Option<(u64, u64, u32)> { None }
        fn copyable_footprints(&self, _desc: &ResourceDesc, _first_sub: u32, _num_subs: u32, _base_offset: u64, _out: &mut [PlacedSubresourceFootprint]) -> u64 { 0 }
        fn create_descriptor_heap(&self, _kind: vesuvite_gpu_abi::DescHeapKind, _count: u32) -> vesuvite_gpu_abi::BackendResult<(vesuvite_gpu_abi::DescHeapHandle, vesuvite_gpu_abi::DescHeapInfo)> { Err(BackendError::Unsupported("mock".into())) }
        fn clear_final_slots(&self, _slots: &[u32]) {}
        fn destroy_descriptor_heap(&self, _heap: vesuvite_gpu_abi::DescHeapHandle) {}
        fn write_cbv(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _desc: &vesuvite_gpu_abi::CbvDesc) {}
        fn write_srv_buffer(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _buffer: vesuvite_gpu_abi::BufferId, _desc: &vesuvite_gpu_abi::BufferSrvDesc) {}
        fn write_srv_image(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _image: ImageId, _desc: &vesuvite_gpu_abi::ImageSrvDesc) {}
        fn write_srv_accel_struct(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _tlas_gpu_va: u64) -> bool { false }
        fn write_uav_buffer(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _buffer: vesuvite_gpu_abi::BufferId, _desc: &vesuvite_gpu_abi::BufferUavDesc) {}
        fn write_uav_image(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _image: ImageId, _desc: &vesuvite_gpu_abi::ImageUavDesc) {}
        fn write_null_srv(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {}
        fn write_null_uav(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {}
        fn write_sampler(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _desc: &vesuvite_gpu_abi::SamplerDesc) {}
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
        fn cmd_barrier(&self, _cmd: CmdListHandle, _globals: &[GlobalBarrier], _textures: &[vesuvite_gpu_abi::TextureBarrier], _buffers: &[vesuvite_gpu_abi::BufferBarrier]) {}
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
        fn cmd_set_descriptor_heaps(&self, _cmd: CmdListHandle, _view_heap: Option<vesuvite_gpu_abi::DescHeapHandle>, _sampler_heap: Option<vesuvite_gpu_abi::DescHeapHandle>) {}
        fn cmd_set_root_constants(&self, _cmd: CmdListHandle, _compute: bool, _param_idx: u32, _values: &[u32], _dest_offset: u32) {}
        fn cmd_set_vertex_buffers(&self, _cmd: CmdListHandle, _start_slot: u32, _views: &[vesuvite_gpu_abi::VertexBufferView]) {}
        fn cmd_set_index_buffer(&self, _cmd: CmdListHandle, _view: Option<vesuvite_gpu_abi::IndexBufferView>) {}
        fn cmd_draw_instanced(&self, _cmd: CmdListHandle, _vertex_count: u32, _instance_count: u32, _start_vertex: u32, _start_instance: u32) -> bool { false }
        fn cmd_draw_indexed_instanced(&self, _cmd: CmdListHandle, _index_count: u32, _instance_count: u32, _start_index: u32, _base_vertex: i32, _start_instance: u32) -> bool { false }
        fn cmd_dispatch(&self, _cmd: CmdListHandle, _x: u32, _y: u32, _z: u32) {}
        fn cmd_dispatch_mesh(&self, _cmd: CmdListHandle, _x: u32, _y: u32, _z: u32) -> bool { false }
        fn cmd_execute_indirect(&self, _cmd: CmdListHandle, _sig: vesuvite_gpu_abi::CmdSigHandle, _max_count: u32, _arg_buf: vesuvite_gpu_abi::BufferId, _arg_offset: u64, _count_buf: Option<(vesuvite_gpu_abi::BufferId, u64)>) {}
        fn cmd_copy_buffer_region(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::BufferId, _dst_offset: u64, _src: vesuvite_gpu_abi::BufferId, _src_offset: u64, _bytes: u64) {}
        fn cmd_copy_image_whole(&self, _cmd: CmdListHandle, _dst: ImageId, _src: ImageId) {}
        fn cmd_copy_buffer_whole(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::BufferId, _src: vesuvite_gpu_abi::BufferId) {}
        fn cmd_copy_texture_region(&self, _cmd: CmdListHandle, _dst: &vesuvite_gpu_abi::TextureCopyLocation, _dst_xyz: [u32; 3], _src: &vesuvite_gpu_abi::TextureCopyLocation, _src_box: Option<vesuvite_gpu_abi::Box3d>) {}
        fn cmd_resolve_subresource(&self, _cmd: CmdListHandle, _dst: ImageId, _dst_sub: u32, _src: ImageId, _src_sub: u32, _format: DxgiFormat) {}
        fn cmd_write_buffer_immediate(&self, _cmd: CmdListHandle, _buffer: vesuvite_gpu_abi::BufferId, _offset: u64, _value: u32, _bottom_of_pipe: bool) {}
        fn create_query_pool(&self, _kind: vesuvite_gpu_abi::QueryKind, _count: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::QueryPoolHandle> { Err(BackendError::Unsupported("mock".into())) }
        fn destroy_query_pool(&self, _pool: vesuvite_gpu_abi::QueryPoolHandle) {}
        fn cmd_begin_query(&self, _cmd: CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _kind: vesuvite_gpu_abi::QueryKind, _index: u32) {}
        fn cmd_end_query(&self, _cmd: CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _kind: vesuvite_gpu_abi::QueryKind, _index: u32) {}
        fn cmd_write_timestamp(&self, _cmd: CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _index: u32) {}
        fn cmd_resolve_query_data(&self, _cmd: CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _kind: vesuvite_gpu_abi::QueryKind, _start: u32, _count: u32, _dst: vesuvite_gpu_abi::BufferId, _dst_offset: u64) {}
        fn cmd_sum_counts(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::BufferId, _sums: &[vesuvite_gpu_abi::CountSum], _pieces: &[vesuvite_gpu_abi::CountPiece]) -> bool { false }
        fn query_refusals(&self) -> vesuvite_gpu_abi::QueryRefusals { vesuvite_gpu_abi::QueryRefusals::default() }
        fn cmd_begin_event(&self, _cmd: CmdListHandle, _name: &str) {}
        fn cmd_end_event(&self, _cmd: CmdListHandle) {}
        fn cmd_set_marker(&self, _cmd: CmdListHandle, _name: &str) {}
        fn cmd_clamp_indirect(&self, _cmd: CmdListHandle, _params: &vesuvite_gpu_abi::IndirectClampParams, _src_args_va: u64, _count_va: u64, _dst_args_va: u64, _budget_va: u64) {}
        fn cmd_retile(&self, _cmd: CmdListHandle, _desc: &RetilePassDesc) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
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
        fn create_accel_struct(&self, _level: vesuvite_gpu_abi::AccelStructLevel, _buffer: vesuvite_gpu_abi::BufferId, _offset: u64, _size: u64) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::AccelStructHandle> { Err(BackendError::Unsupported("mock".into())) }
        fn destroy_accel_struct(&self, _accel: vesuvite_gpu_abi::AccelStructHandle) {}
        fn accel_struct_gpu_address(&self, _accel: vesuvite_gpu_abi::AccelStructHandle) -> u64 { 0 }
        fn cmd_build_accel_struct(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::AccelStructHandle, _src: Option<vesuvite_gpu_abi::AccelStructHandle>, _inputs: &vesuvite_gpu_abi::AccelStructInputs, _flags: u32, _scratch_va: u64, _postbuild: Option<(vesuvite_gpu_abi::BufferId, u64)>) {}
        fn cmd_copy_accel_struct(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::AccelStructHandle, _src: vesuvite_gpu_abi::AccelStructHandle, _mode: vesuvite_gpu_abi::AccelStructCopyMode) {}
        fn cmd_emit_accel_struct_postbuild_info(&self, _cmd: CmdListHandle, _accel: vesuvite_gpu_abi::AccelStructHandle, _kind: vesuvite_gpu_abi::RtPostbuildInfoKind, _dst: vesuvite_gpu_abi::BufferId, _dst_offset: u64) {}
        fn cmd_build_accel_structs(&self, _cmd: CmdListHandle, _builds: &[vesuvite_gpu_abi::AccelStructBuild<'_>]) {}
        fn cmd_write_accel_struct_compacted_sizes(&self, _cmd: CmdListHandle, _accels: &[vesuvite_gpu_abi::AccelStructHandle], _dst: vesuvite_gpu_abi::BufferId, _dst_offset: u64) {}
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

    #[test]
    fn streamed_host_texture_uses_alloc_info_bytes_without_resource_allocation_info() {
        let mut title = [0u32; 14];
        title[0] = 3;
        title[4] = 128;
        title[6] = 128;
        title[7] = (1 << 16) | 1;
        title[8] = 28;
        title[9] = 1;
        let desc = crate::resource::placed_host_desc(&title).expect("valid 2D texture desc");
        let expected_image = ImageId::from_parts(42, 1);
        let expected_bytes = 393_216u64;
        let backend = CountingStreamedBackend {
            image: expected_image,
            bytes: expected_bytes,
            last_desc: Mutex::new(None),
            alloc_streamed_calls: AtomicU64::new(0),
            resource_alloc_info_calls: AtomicU64::new(0),
        };
        let mut hosted = Hosted {
            desc,
            title,
            made: OnceLock::new(),
            kind: MIP_HANDLE,
            ready: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            queued: Default::default(),
            entry_state: Default::default(),
            rest: SHADER_READ,
            book: Default::default(),
            refusals: Default::default(),
            refused_in: Default::default(),
            #[cfg(feature = "diagnostics")]
            present: std::sync::atomic::AtomicU32::new(crate::texlevels::NEVER_READ),
        };
        let got = hosted.texture_with_backend(Maker::Thread, &backend).copied();
        assert_eq!(got, Some(expected_image));
        assert_eq!(hosted.made(), Some(&expected_image));
        assert_eq!(hosted.bytes(), Some(expected_bytes));
        assert_eq!(backend.alloc_streamed_calls.load(Relaxed), 1);
        assert_eq!(backend.resource_alloc_info_calls.load(Relaxed), 0);
        // Disarm before Drop so an unrelated process-wide backend is never called with this fake image id.
        if let Some(Some((_, bytes))) = hosted.made.take() {
            ALIVE[0].fetch_sub(1, Relaxed);
            ALIVE[1].fetch_sub(bytes, Relaxed);
            let by = &ALIVE_BY[size_class(bytes)];
            by[0].fetch_sub(1, Relaxed);
            by[1].fetch_sub(bytes, Relaxed);
        }
    }
}

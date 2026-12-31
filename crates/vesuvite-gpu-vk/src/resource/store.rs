use super::*;

/// A buffer whose addresses hold for its whole size and whose memory is bound part by part, also under other buffers.
const SPARSE: vk::BufferCreateFlags = vk::BufferCreateFlags::from_raw(
    vk::BufferCreateFlags::SPARSE_BINDING.as_raw() | vk::BufferCreateFlags::SPARSE_RESIDENCY.as_raw() | vk::BufferCreateFlags::SPARSE_ALIASED.as_raw(),
);

impl ResourceStore {
    pub fn new(device: Arc<VkDevice>, memory: Arc<MemoryManager>) -> Self {
        addresses::register();
        let dummy_zero = alloc_dummy_zero(&device, &memory);
        let title_buffers = device.plain_final_set.then(title_buffers::TitleBuffers::new);
        Self {
            title_buffers,
            device,
            memory,
            buffers: HandleTable::new(),
            images: HandleTable::new(),
            bda_index: RwLock::new(BdaIndex::default()),
            watched: AtomicBool::new(false),
            dummy_zero,
            has_pending_inits: AtomicBool::new(false),
            has_init_work: AtomicBool::new(false),
            has_deferred_init_destroys: AtomicBool::new(false),
            init_tracker: Mutex::new(InitTracker::default()),
            rt_buffer_pool: Mutex::new(RtBufferPool::new()),
            torn_down: AtomicBool::new(false),
            kept: std::sync::OnceLock::new(),
        }
    }

    fn sync_init_flags(&self, tracker: &InitTracker<DeferredInitRecord>) {
        self.has_pending_inits
            .store(tracker.has_pending(), Ordering::Release);
        self.has_init_work
            .store(tracker.has_work(), Ordering::Release);
        self.has_deferred_init_destroys
            .store(tracker.has_deferred(), Ordering::Release);
    }

    pub(crate) fn has_pending_inits(&self) -> bool {
        self.has_pending_inits.load(Ordering::Acquire)
    }

    fn is_init_fence_done(&self, device_lost: bool, fence: FenceHandle, seq: u64) -> bool {
        device_lost
            || crate::vk_backend::fence_progress(&self.device, fence)
                .is_some_and(|reached| reached >= seq)
    }

    pub(super) fn destroy_deferred_record(&self, rec: DeferredInitRecord) {
        match rec {
            DeferredInitRecord::Buffer {
                record,
                kind_override,
            } => self.destroy_buffer_record(&record, kind_override),
            DeferredInitRecord::Image(record) => self.retire_image_record(record),
        }
    }

    pub fn drain_pending_inits(&self) -> Option<DrainedInits> {
        if !self.has_pending_inits.load(Ordering::Acquire) {
            return None;
        }
        let (drained, reaped) = {
            let mut tracker = self
                .init_tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let device_lost = self.device.diag.is_device_lost();
            let reaped = tracker
                .reap_completed(|fence, seq| self.is_init_fence_done(device_lost, fence, seq));
            let drained = tracker.drain_for_recording(
                |id| self.images.with(id, image_parts, |r| r.entry),
                |id| self.buffers.with(id, buffer_parts, |r| r.entry),
            );
            self.sync_init_flags(&tracker);
            (drained, reaped)
        };
        for rec in reaped {
            self.destroy_deferred_record(rec);
        }
        drained.map(|(token, images, buffers)| DrainedInits {
            token,
            images,
            buffers,
        })
    }

    pub fn mark_init_batch_submitted(&self, token: u64, fence: FenceHandle, seq: u64) {
        let mut tracker = self
            .init_tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        tracker.mark_submitted(token, fence, seq);
        self.sync_init_flags(&tracker);
    }

    pub fn cancel_init_batch(&self, token: u64) {
        let cancelled = {
            let mut tracker = self
                .init_tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let cancelled = tracker.cancel_batch(token);
            self.sync_init_flags(&tracker);
            cancelled
        };
        for rec in cancelled {
            self.destroy_deferred_record(rec);
        }
    }

    pub fn reap_deferred_init_destroys(&self) {
        if !self.has_deferred_init_destroys.load(Ordering::Acquire) {
            return;
        }
        let reaped = {
            let mut tracker = self
                .init_tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let device_lost = self.device.diag.is_device_lost();
            let reaped = tracker
                .reap_completed(|fence, seq| self.is_init_fence_done(device_lost, fence, seq));
            self.sync_init_flags(&tracker);
            reaped
        };
        for rec in reaped {
            self.destroy_deferred_record(rec);
        }
    }

    /// An image's entry for a barrier, taking its first use ([`ImageUse`]) in the same lookup; a taken or relied-on pending first use comes with the image, so an unsubmitted claim can be given back and a recording relying on one can be checked at submit.
    pub(crate) fn image_for_barrier(&self, id: ImageId) -> Option<BarrierImage> {
        self.images.with(id, image_parts, |r| {
            let (image_use, tie) = r.take_use();
            BarrierImage {
                entry: r.entry,
                image_use,
                first_use: tie.map(|tie| (ImageRef(Arc::clone(r)), tie)),
            }
        })
    }

    /// Makes an aliased image's next barrier a handover again ([`ImageUse`]): for a live aliased `id`, the image with the rearm, which the recording commits on submit or restores if it is never submitted.
    pub(crate) fn rearm_handover(&self, id: ImageId) -> Option<(ImageRef, FirstUseRearm)> {
        self.images
            .with(id, image_parts, |r| r.rearm().map(|rearm| (ImageRef(Arc::clone(r)), rearm)))
            .flatten()
    }

    fn read_mapped_at_va<const N: usize>(&self, va: u64) -> Option<[u8; N]> {
        if va == 0 {
            return None;
        }
        let bda = self.bda_index.try_read().ok()?;
        let (base, entry, _) = bda.holding(va, N as u64)?;
        let offset = va - base;
        let ptr = entry.mapped?;
        if ptr.is_null() || offset.checked_add(N as u64).is_none_or(|end| end > entry.size) {
            return None;
        }
        let mut out = [0u8; N];
        // Volatile bytes: the CPU may be writing the mapping concurrently; the read lock keeps it allocated.
        for (i, byte) in out.iter_mut().enumerate() {
            *byte = unsafe { std::ptr::read_volatile(ptr.add(offset as usize + i)) };
        }
        Some(out)
    }

    pub fn read_mapped_u32x4_at_va(&self, va: u64) -> Option<[u32; 4]> {
        let b = self.read_mapped_at_va::<16>(va)?;
        Some(std::array::from_fn(|i| u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]])))
    }

    pub fn read_mapped_u64x4_at_va(&self, va: u64) -> Option<[u64; 4]> {
        let b = self.read_mapped_at_va::<32>(va)?;
        Some(std::array::from_fn(|i| {
            let mut w = [0u8; 8];
            w.copy_from_slice(&b[i * 8..i * 8 + 8]);
            u64::from_le_bytes(w)
        }))
    }

    pub fn va_neighbors(&self, va: u64) -> crate::diag::LiveNeighbors {
        use ash::vk::Handle as _;
        let live_hit = |base: u64, entry: BdaEntry| crate::diag::LiveHit {
            kind: crate::diag::VaKind::Buffer,
            handle: entry.buffer.as_raw(),
            base,
            size: entry.size,
            label: "buffer",
        };
        let Ok(bda) = self.bda_index.try_read() else {
            return crate::diag::LiveNeighbors {
                hit: None,
                below: None,
                above: None,
                busy: true,
            };
        };
        let hit = bda.find(va).map(|(base, entry)| live_hit(base, entry));
        let below = if hit.is_none() {
            bda.below(va).map(|(base, entry)| live_hit(base, entry))
        } else {
            None
        };
        let above = bda.above(va).map(|(base, entry)| live_hit(base, entry));
        crate::diag::LiveNeighbors {
            hit,
            below,
            above,
            busy: false,
        }
    }

    fn record_buffer_tombstone(&self, record: &BufferRecord, kind: crate::diag::VaKind) {
        use ash::vk::Handle as _;
        let entry = &record.entry;
        let size = entry.desc.width;
        if entry.gpu_va == 0 || size == 0 {
            return;
        }
        self.device.va_tombs.record(crate::diag::Tombstone {
            kind,
            handle: entry.buffer.as_raw(),
            va_start: entry.gpu_va,
            va_end: entry.gpu_va.saturating_add(size),
            label: pool_label(entry.pool),
            destroyed_at_submit_seq: self.device.diag.last_submit_seq(),
        });
    }

    pub fn dummy_zero_buffer(&self) -> (vk::Buffer, u64) {
        self.dummy_zero
            .map_or((vk::Buffer::null(), 0), |(buf, _, size)| (buf, size))
    }

    /// The device for as long as the guard lives; after its shutdown an error, said, as every call into a destroyed device is a crash.
    fn device_for_buffer(&self, size: u64) -> BackendResult<crate::device::DeviceLiveGuard<'_>> {
        self.device.try_live_read().ok_or_else(|| {
            tracing::error!(size, "a buffer was asked of a device that was shut down: refused");
            BackendError::Other("a buffer was asked of a device that was shut down".into())
        })
    }

    pub fn create_buffer(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        uav: bool,
        accel_struct: bool,
    ) -> BackendResult<BufferId> {
        self.create_buffer_impl(kind, pool, size, uav, accel_struct, true)
    }

    pub fn create_buffer_no_zero(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        uav: bool,
        accel_struct: bool,
    ) -> BackendResult<BufferId> {
        self.create_buffer_impl(kind, pool, size, uav, accel_struct, false)
    }

    pub(super) fn create_buffer_impl(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        uav: bool,
        accel_struct: bool,
        zero_init: bool,
    ) -> BackendResult<BufferId> {
        let _alive = self.device_for_buffer(size)?;
        let byte_size = size.max(1);
        let vk_size = if kind == MemoryKind::Card {
            align_up(byte_size, 4)
        } else {
            byte_size
        };
        if buffer_uses_rt_pool(kind, pool, self.device.caps.raytracing_tier, vk_size)
            && let Some(reused) = self
                .rt_buffer_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .try_pop(vk_size)
        {
            if reused.gpu_va != 0 {
                self.now_at(
                    reused.gpu_va,
                    BdaEntry {
                        buffer: reused.buffer,
                        size: byte_size,
                        mapped: reused.alloc.mapped,
                        pool,
                    },
                );
            }
            let entry = VkBufferEntry {
                buffer: reused.buffer,
                alloc: Some(reused.alloc),
                gpu_va: reused.gpu_va,
                mapped: reused.alloc.mapped,
                desc: buffer_resource_desc(byte_size, uav),
                vk_size: reused.vk_size,
                pool,
                sparse: false,
            };
            let id = self
                .buffers
                .insert(BufferId::from_parts, Arc::new(BufferRecord::new(entry)));
            return Ok(id);
        }
        let usage = self.buffer_usage(accel_struct);
        let buffer = self.create_vk_buffer(
            vk_size,
            usage,
            vk::BufferCreateFlags::empty(),
            "vkCreateBuffer",
        )?;
        let req = unsafe { self.device.raw.get_buffer_memory_requirements(buffer) };
        let token = match self.memory.allocate(kind, pool, req, true) {
            Ok(t) => t,
            Err(e) => {
                unsafe {
                    self.device.raw.destroy_buffer(buffer, None);
                }
                return Err(e);
            }
        };
        if let Err(e) = unsafe {
            self.device
                .raw
                .bind_buffer_memory(buffer, token.memory, token.offset)
        } {
            self.memory.free(token);
            unsafe {
                self.device.raw.destroy_buffer(buffer, None);
            }
            return Err(vk_err(e, "vkBindBufferMemory"));
        }
        let gpu_va = self.query_buffer_bda(buffer);
        if gpu_va != 0 {
            self.now_at(
                gpu_va,
                BdaEntry {
                    buffer,
                    size: byte_size,
                    mapped: token.mapped,
                    pool,
                },
            );
        }
        let entry = VkBufferEntry {
            buffer,
            alloc: Some(token),
            gpu_va,
            mapped: token.mapped,
            desc: buffer_resource_desc(byte_size, uav),
            vk_size,
            pool,
            sparse: false,
        };
        let id = self
            .buffers
            .insert(BufferId::from_parts, Arc::new(BufferRecord::new(entry)));
        // Only GPU-only Card buffers are GPU-zeroed; host-mapped UploadCard/CardMapped must keep CPU writes intact.
        if buffer_needs_gpu_zero_init(kind, zero_init, size, accel_struct, pool) {
            self.zero_first(id);
        }
        Ok(id)
    }

    pub fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        size: u64,
        uav: bool,
    ) -> BackendResult<BufferId> {
        let _alive = self.device_for_buffer(size)?;
        let heap_entry = self
            .memory
            .get_heap(heap)
            .ok_or(BackendError::InvalidHandle("heap"))?;
        let byte_size = size.max(1);
        let usage = self.buffer_usage(false);
        let buffer = self.create_vk_buffer(
            byte_size,
            usage,
            vk::BufferCreateFlags::empty(),
            "vkCreateBuffer(placed)",
        )?;
        let req = unsafe { self.device.raw.get_buffer_memory_requirements(buffer) };
        if let Err(e) = placement_fits(&req, &heap_entry, offset) {
            unsafe {
                self.device.raw.destroy_buffer(buffer, None);
            }
            return Err(BackendError::InvalidArgument(format!("placed buffer: {e}")));
        }
        if let Err(e) = unsafe {
            self.device
                .raw
                .bind_buffer_memory(buffer, heap_entry.memory, offset)
        } {
            unsafe {
                self.device.raw.destroy_buffer(buffer, None);
            }
            return Err(vk_err(e, "vkBindBufferMemory(placed)"));
        }
        let gpu_va = self.query_buffer_bda(buffer);
        if gpu_va != 0 {
            self.now_at(
                gpu_va,
                BdaEntry {
                    buffer,
                    size: byte_size,
                    mapped: None,
                    pool: heap_entry.pool,
                },
            );
        }
        let mapped = heap_entry.mapped.map(|p| unsafe { p.add(offset as usize) });
        let entry = VkBufferEntry {
            buffer,
            alloc: None,
            gpu_va,
            mapped,
            desc: buffer_resource_desc(byte_size, uav),
            vk_size: byte_size,
            pool: heap_entry.pool,
            sparse: false,
        };
        Ok(self
            .buffers
            .insert(BufferId::from_parts, Arc::new(BufferRecord::new(entry))))
    }

    pub(crate) fn register_imported_buffer(
        &self,
        buffer: vk::Buffer,
        alloc: AllocToken,
        gpu_va: u64,
        host_ptr: *mut u8,
        len: u64,
    ) -> BufferId {
        self.register_buffer_over(buffer, Some(alloc), MemoryPool::Copies, gpu_va, Some(host_ptr), len)
    }

    /// A buffer made elsewhere, over memory `alloc` that goes with it or over a heap's.
    pub(crate) fn register_buffer_over(
        &self,
        buffer: vk::Buffer,
        alloc: Option<AllocToken>,
        pool: MemoryPool,
        gpu_va: u64,
        mapped: Option<*mut u8>,
        len: u64,
    ) -> BufferId {
        if gpu_va != 0 {
            self.now_at(
                gpu_va,
                BdaEntry {
                    buffer,
                    size: len,
                    mapped: None,
                    pool,
                },
            );
            if let Some(all) = &self.title_buffers {
                if pool == MemoryPool::FedHeap && gpu_va < (1u64 << 32) {
                    all.made_low_heap(gpu_va, len, buffer);
                } else {
                    all.made(gpu_va, len, buffer);
                }
            }
        }
        let entry = VkBufferEntry {
            buffer,
            alloc,
            gpu_va,
            mapped,
            desc: buffer_resource_desc(len, true),
            vk_size: len,
            pool,
            sparse: false,
        };
        self.buffers
            .insert(BufferId::from_parts, Arc::new(BufferRecord::new(entry)))
    }

    /// Registers an aliasing buffer handle (same `VkDeviceMemory` as a primary buffer already indexed in `bda_index` / `title_buffers`).
    pub(crate) fn register_buffer_alias(
        &self,
        buffer: vk::Buffer,
        pool: MemoryPool,
        gpu_va: u64,
        len: u64,
    ) -> BufferId {
        let entry = VkBufferEntry {
            buffer,
            alloc: None,
            gpu_va,
            mapped: None,
            desc: buffer_resource_desc(len, true),
            vk_size: len,
            pool,
            sparse: false,
        };
        self.buffers
            .insert(BufferId::from_parts, Arc::new(BufferRecord::new(entry)))
    }

    /// Has the card zero `id` ahead of its first use.
    pub(crate) fn zero_first(&self, id: BufferId) {
        let mut tracker = self.init_tracker.lock().unwrap_or_else(|e| e.into_inner());
        tracker.push_buffer(id);
        self.sync_init_flags(&tracker);
    }

    pub(crate) fn destroy_imported_buffer(&self, id: BufferId) {
        self.destroy_buffer_as(id, Some(crate::diag::VaKind::Imported));
    }

    pub fn create_reserved_buffer(
        &self,
        size: u64,
        _initial_state: u32,
    ) -> BackendResult<BufferId> {
        let _alive = self.device_for_buffer(size)?;
        if !self.device.has_sparse_buffer {
            return Err(BackendError::Unsupported(
                "sparse buffer residency not supported".into(),
            ));
        }
        let byte_size = size.max(1);
        let usage = self.buffer_usage(true);
        let buffer = self.create_vk_buffer(byte_size, usage, SPARSE, "vkCreateBuffer(sparse)")?;
        Ok(self.register_reserved(buffer, byte_size).0)
    }

    /// `HostBackend::create_reserved_buffer_at`: where the driver refuses the address, at one of its own (why is said; the caller compares and counts).
    pub fn create_reserved_buffer_at(&self, size: u64, at: u64) -> BackendResult<(BufferId, u64)> {
        let _alive = self.device_for_buffer(size)?;
        if !self.device.has_sparse_buffer || self.device.caps.tiled_resources_tier < 2 {
            return Err(BackendError::Unsupported("sparse buffers whose unbound parts read 0 are not supported".into()));
        }
        let usage = self.buffer_usage(true);
        if self.device.has_capture_replay {
            let families = self.device.buffer_sharing_families();
            let mut ask = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(at);
            let info = vk::BufferCreateInfo::default().size(size).usage(usage).flags(SPARSE | vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY).push_next(&mut ask);
            let info = match &families {
                Some(f) => info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(f),
                None => info.sharing_mode(vk::SharingMode::EXCLUSIVE),
            };
            match unsafe { self.device.raw.create_buffer(&info, None) } {
                Ok(buffer) => return Ok(self.register_reserved(buffer, size)),
                Err(error) => tracing::warn!(at = format_args!("{at:#x}"), size, ?error, "a reserved buffer: not made at the card address asked for, trying the driver's own"),
            }
        }
        let buffer = self.create_vk_buffer(size, usage, SPARSE, "vkCreateBuffer(sparse)")?;
        Ok(self.register_reserved(buffer, size))
    }

    /// A reserved buffer in the table, and its card address.
    fn register_reserved(&self, buffer: vk::Buffer, byte_size: u64) -> (BufferId, u64) {
        let gpu_va = self.query_buffer_bda(buffer);
        if gpu_va != 0 {
            self.now_at(
                gpu_va,
                BdaEntry {
                    buffer,
                    size: byte_size,
                    mapped: None,
                    pool: MemoryPool::RayTracing,
                },
            );
            if let Some(all) = &self.title_buffers {
                all.made(gpu_va, byte_size, buffer);
            }
        }
        let entry = VkBufferEntry {
            buffer,
            alloc: None,
            gpu_va,
            mapped: None,
            desc: buffer_resource_desc(byte_size, true),
            vk_size: byte_size,
            pool: MemoryPool::RayTracing,
            sparse: true,
        };
        (self.buffers.insert(BufferId::from_parts, Arc::new(BufferRecord::new(entry))), gpu_va)
    }

    pub(super) fn destroy_buffer_views(&self, record: &BufferRecord) {
        record.views.destroy_all(|view| unsafe {
            self.device.raw.destroy_buffer_view(view, None);
        });
    }

    /// Marks the image destroyed and frees its native handles now, or when the last held [`ImageRef`] drops.
    pub(super) fn retire_image_record(&self, record: Arc<ImageRecord>) {
        record.mark_destroyed();
        let teardown = ImageTeardown {
            device: Arc::clone(&self.device),
            memory: Arc::clone(&self.memory),
        };
        if record.teardown.set(teardown).is_err() {
            debug_assert!(false, "image record retired twice");
        }
    }

    fn destroy_buffer_record(
        &self,
        record: &BufferRecord,
        kind_override: Option<crate::diag::VaKind>,
    ) {
        let tomb_kind = kind_override.unwrap_or_else(|| {
            if record
                .entry
                .alloc
                .is_some_and(|t| t.kind == MemoryKind::UploadCard)
            {
                crate::diag::VaKind::UploadCard
            } else {
                crate::diag::VaKind::Buffer
            }
        });
        self.destroy_buffer_views(record);
        if !record.entry.sparse
            && let Some(token) = record.entry.alloc
            && buffer_uses_rt_pool(
                token.kind,
                record.entry.pool,
                self.device.caps.raytracing_tier,
                record.entry.vk_size,
            )
        {
            let candidate = PooledRtBuffer {
                buffer: record.entry.buffer,
                alloc: token,
                gpu_va: record.entry.gpu_va,
                vk_size: record.entry.vk_size,
            };
            if self
                .rt_buffer_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .try_push(candidate)
                .is_none()
            {
                self.record_buffer_tombstone(
                    record,
                    kind_override.unwrap_or(crate::diag::VaKind::BufferRtPooled),
                );
                return;
            }
        }
        self.record_buffer_tombstone(record, tomb_kind);
        unsafe {
            self.device.raw.destroy_buffer(record.entry.buffer, None);
        }
        if let Some(token) = record.entry.alloc {
            self.memory.free(token);
        }
    }

    pub fn destroy_buffer(&self, id: BufferId) {
        self.destroy_buffer_as(id, None);
    }

    fn destroy_buffer_as(&self, id: BufferId, kind_override: Option<crate::diag::VaKind>) {
        if self.is_kept(id) {
            return kept::refuse_the_end("buffer");
        }
        let Some(record) = self.buffers.remove(id, buffer_parts) else {
            return;
        };
        if record.entry.gpu_va != 0 {
            let mut index = self.bda_index.write().unwrap();
            if let Some(all) = &self.title_buffers {
                all.gone(record.entry.gpu_va, record.entry.buffer);
            }
            index.remove(record.entry.gpu_va, record.entry.buffer);
        }
        let (immediate, reaped) = if self.has_init_work.load(Ordering::Acquire) {
            let mut tracker = self
                .init_tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let device_lost = self.device.diag.is_device_lost();
            let res = tracker.defer_or_take_buffer(
                id,
                DeferredInitRecord::Buffer {
                    record,
                    kind_override,
                },
                |fence, seq| self.is_init_fence_done(device_lost, fence, seq),
            );
            self.sync_init_flags(&tracker);
            res
        } else {
            (
                Some(DeferredInitRecord::Buffer {
                    record,
                    kind_override,
                }),
                Vec::new(),
            )
        };
        if let Some(rec) = immediate {
            self.destroy_deferred_record(rec);
        }
        for rec in reaped {
            self.destroy_deferred_record(rec);
        }
    }

    pub fn get_buffer(&self, id: BufferId) -> Option<VkBufferEntry> {
        self.buffers.with(id, buffer_parts, |r| r.entry)
    }

    pub fn buffer_gpu_address(&self, id: BufferId) -> u64 {
        self.get_buffer(id).map_or(0, |e| e.gpu_va)
    }

    pub fn buffer_mapped_ptr(&self, id: BufferId) -> Option<*mut u8> {
        self.get_buffer(id).and_then(|e| e.mapped)
    }

    pub fn buffer_on_card(&self, id: BufferId) -> bool {
        self.get_buffer(id).and_then(|e| e.alloc).is_some_and(|t| self.memory.is_on_card(t.kind))
    }

    pub fn buffer_desc(&self, id: BufferId) -> ResourceDesc {
        self.get_buffer(id).map_or_default(|e| e.desc)
    }

    pub fn create_image(
        &self,
        pool: MemoryPool,
        desc: &ResourceDesc,
        _initial_layout: u32,
        castable_formats: &[DxgiFormat],
        _clear_value: Option<ClearValue>,
    ) -> BackendResult<ImageId> {
        let (image, vk_format, aspect, usage, can_clear) =
            self.create_vk_image(desc, castable_formats, false)?;
        let token = match self.memory.allocate_image(pool, image) {
            Ok(t) => t,
            Err(e) => {
                unsafe {
                    self.device.raw.destroy_image(image, None);
                }
                return Err(e);
            }
        };
        if let Err(e) = unsafe {
            self.device
                .raw
                .bind_image_memory(image, token.memory, token.offset)
        } {
            self.memory.free(token);
            unsafe {
                self.device.raw.destroy_image(image, None);
            }
            return Err(vk_err(e, "vkBindImageMemory"));
        }
        let shape = vesuvite_gpu_abi::ImageShape::of(desc, false);
        let mip_levels = shape.mips;
        let array_layers = shape.layers;
        let entry = VkImageEntry {
            image,
            alloc: Some(token),
            desc: *desc,
            vk_format,
            aspect,
            usage,
            mip_levels,
            array_layers,
            swapchain_owned: false,
            can_clear,
        };
        let id = self
            .images
            .insert(ImageId::from_parts, Arc::new(ImageRecord::new(entry)));
        {
            let mut tracker = self
                .init_tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            tracker.push_image(id);
            self.sync_init_flags(&tracker);
        }
        Ok(id)
    }

    pub fn create_placed_image(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &ResourceDesc,
        initial_layout: u32,
        castable_formats: &[DxgiFormat],
        _clear_value: Option<ClearValue>,
    ) -> BackendResult<ImageId> {
        // The clear value is a hint: a placed image's memory is the title's, so no init pass clears it.
        let heap_entry = self
            .memory
            .get_heap(heap)
            .ok_or(BackendError::InvalidHandle("heap"))?;
        let (image, vk_format, aspect, usage, can_clear) =
            self.create_vk_image(desc, castable_formats, true)?;
        let req = unsafe { self.device.raw.get_image_memory_requirements(image) };
        if let Err(e) = placement_fits(&req, &heap_entry, offset) {
            unsafe {
                self.device.raw.destroy_image(image, None);
            }
            return Err(BackendError::InvalidArgument(format!("placed image: {e}")));
        }
        if let Err(e) = unsafe {
            self.device
                .raw
                .bind_image_memory(image, heap_entry.memory, offset)
        } {
            unsafe {
                self.device.raw.destroy_image(image, None);
            }
            return Err(vk_err(e, "vkBindImageMemory(placed)"));
        }
        let shape = vesuvite_gpu_abi::ImageShape::of(desc, false);
        let mip_levels = shape.mips;
        let array_layers = shape.layers;
        let entry = VkImageEntry {
            image,
            alloc: None,
            desc: *desc,
            vk_format,
            aspect,
            usage,
            mip_levels,
            array_layers,
            swapchain_owned: false,
            can_clear,
        };
        let id = self.images.insert(
            ImageId::from_parts,
            Arc::new(ImageRecord::placed(entry, initial_layout).with_backing(heap_entry.memory, offset, req.size)),
        );
        if placed_in_layout(initial_layout) {
            let mut tracker = self
                .init_tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            tracker.push_image(id);
            self.sync_init_flags(&tracker);
        }
        Ok(id)
    }

    pub fn alloc_streamed_image(
        &self,
        desc: &ResourceDesc,
        _initial_state: u32,
        may_grow: bool,
    ) -> BackendResult<(ImageId, StreamedAllocInfo)> {
        let (image, vk_format, aspect, usage, can_clear) =
            self.create_vk_image(desc, &[], false)?;
        let req = unsafe { self.device.raw.get_image_memory_requirements(image) };
        let (token, info) = match self.memory.allocate_streamed_texture(req, may_grow) {
            Ok(res) => res,
            Err(e) => {
                unsafe {
                    self.device.raw.destroy_image(image, None);
                }
                return Err(e);
            }
        };
        if let Err(e) = unsafe {
            self.device
                .raw
                .bind_image_memory(image, token.memory, token.offset)
        } {
            self.memory.free(token);
            unsafe {
                self.device.raw.destroy_image(image, None);
            }
            return Err(vk_err(e, "vkBindImageMemory(streamed)"));
        }
        let shape = vesuvite_gpu_abi::ImageShape::of(desc, false);
        let mip_levels = shape.mips;
        let array_layers = shape.layers;
        let entry = VkImageEntry {
            image,
            alloc: Some(token),
            desc: *desc,
            vk_format,
            aspect,
            usage,
            mip_levels,
            array_layers,
            swapchain_owned: false,
            can_clear,
        };
        let id = self
            .images
            .insert(ImageId::from_parts, Arc::new(ImageRecord::new(entry)));
        {
            let mut tracker = self
                .init_tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            tracker.push_image(id);
            self.sync_init_flags(&tracker);
        }
        Ok((id, info))
    }

    pub fn register_swapchain_image(
        &self,
        image: vk::Image,
        desc: ResourceDesc,
        vk_format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> ImageId {
        let entry = VkImageEntry {
            image,
            alloc: None,
            desc,
            vk_format,
            aspect: vk_format_aspect(vk_format),
            usage,
            mip_levels: vesuvite_gpu_abi::effective_mip_levels(&desc),
            array_layers: u32::from(desc.depth_or_array_size).max(1),
            swapchain_owned: true,
            can_clear: false,
        };
        self.images
            .insert(ImageId::from_parts, Arc::new(ImageRecord::new(entry)))
    }

    pub fn unregister_swapchain_image(&self, id: ImageId) {
        let Some(record) = self.images.remove(id, image_parts) else {
            return;
        };
        self.retire_image_record(record);
    }

    pub fn destroy_image(&self, id: ImageId) {
        let Some(record) = self.images.remove(id, image_parts) else {
            return;
        };
        record.mark_destroyed();
        let (immediate, reaped) = if self.has_init_work.load(Ordering::Acquire) {
            let mut tracker = self
                .init_tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let device_lost = self.device.diag.is_device_lost();
            let res = tracker.defer_or_take_image(
                id,
                DeferredInitRecord::Image(record),
                |fence, seq| self.is_init_fence_done(device_lost, fence, seq),
            );
            self.sync_init_flags(&tracker);
            res
        } else {
            (Some(DeferredInitRecord::Image(record)), Vec::new())
        };
        if let Some(rec) = immediate {
            self.destroy_deferred_record(rec);
        }
        for rec in reaped {
            self.destroy_deferred_record(rec);
        }
    }

    pub fn get_image(&self, id: ImageId) -> Option<VkImageEntry> {
        self.images.with(id, image_parts, |r| r.entry)
    }

    pub(crate) fn image_ref(&self, id: ImageId) -> Option<ImageRef> {
        ImageRef::lookup(&self.images, id)
    }

    pub fn image_desc(&self, id: ImageId) -> ResourceDesc {
        self.get_image(id).map_or_default(|e| e.desc)
    }
}

/// Whether a resource of requirements `req` may be bound at `offset` of `heap`: its memory type, alignment and range (VUID-vkBindImageMemory-memory-01047 / -memoryOffset-01048 / -size-01049 and their buffer twins).
pub(super) fn placement_fits(
    req: &vk::MemoryRequirements,
    heap: &crate::memory::HeapEntry,
    offset: u64,
) -> Result<(), String> {
    if heap.memory_type >= 32 || req.memory_type_bits & (1 << heap.memory_type) == 0 {
        return Err(format!(
            "memoryTypeBits {:#x} exclude the heap's memory type {}",
            req.memory_type_bits, heap.memory_type
        ));
    }
    if req.alignment > 0 && !offset.is_multiple_of(req.alignment) {
        return Err(format!("offset {offset:#x} is not on its alignment {:#x}", req.alignment));
    }
    if offset.checked_add(req.size).is_none_or(|end| end > heap.size) {
        return Err(format!(
            "{:#x} bytes at {offset:#x} run past the heap's {:#x}",
            req.size, heap.size
        ));
    }
    Ok(())
}

pub(super) fn pool_label(pool: MemoryPool) -> &'static str {
    match pool {
        MemoryPool::Streamed => "buf:streamed",
        MemoryPool::Textures => "buf:textures",
        MemoryPool::Copies => "buf:copies",
        MemoryPool::FedHeap => "buf:fed_heap",
        MemoryPool::Geometry => "buf:geometry",
        MemoryPool::RayTracing => "buf:ray_tracing",
        MemoryPool::Bind => "buf:bind",
        MemoryPool::FrameGen => "buf:frame_gen",
        MemoryPool::Sharpen => "buf:sharpen",
        MemoryPool::Upload => "buf:upload",
        MemoryPool::ReadBack => "buf:readback",
        MemoryPool::Diagnostics => "buf:diagnostics",
        MemoryPool::AliasPool => "buf:alias_pool",
        MemoryPool::Directory => "buf:directory",
        MemoryPool::Set0 => "buf:set0",
    }
}

#[cfg(test)]
mod image_ref_tests {
    use super::*;
    use ash::vk::Handle as _;

    #[test]
    fn image_ref_outlives_table_removal_and_reports_destroyed() {
        let entry = VkImageEntry {
            image: vk::Image::from_raw(0x1234),
            alloc: None,
            desc: ResourceDesc::default(),
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            usage: vk::ImageUsageFlags::SAMPLED,
            mip_levels: 1,
            array_layers: 1,
            swapchain_owned: false,
            can_clear: true,
        };
        let images: HandleTable<Arc<ImageRecord>> = HandleTable::new();
        let id = images.insert(ImageId::from_parts, Arc::new(ImageRecord::new(entry)));
        let held = ImageRef::lookup(&images, id).expect("live image resolves to a ref");
        assert!(!held.is_destroyed());

        let removed = images.remove(id, image_parts).expect("record is in the table");
        removed.mark_destroyed();
        drop(removed);

        assert!(ImageRef::lookup(&images, id).is_none());
        assert_eq!(Arc::strong_count(&held.0), 1);
        assert!(held.is_destroyed());
        assert_eq!(held.entry().image, vk::Image::from_raw(0x1234));
        let clone = held.clone();
        assert!(clone.is_destroyed());
    }
}

use super::*;
use std::sync::atomic::AtomicU32;

use super::address_class::Way;

/// VK_EXT_memory_priority tier of one `VkDeviceMemory`; it only orders what stays resident under over-commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MemoryPriority {
    Critical,
    General,
    Streamed,
    Cold,
}

impl MemoryPriority {
    pub(super) const fn value(self) -> f32 {
        match self {
            Self::Critical => 1.0,
            Self::General => 0.75,
            Self::Streamed => 0.5,
            Self::Cold => 0.25,
        }
    }

    /// Dedicated allocations: host-side staging is cold, targets, ray tracing and bind memory are critical.
    pub(super) fn of_allocation(kind: MemoryKind, pool: MemoryPool) -> Self {
        use MemoryPool as P;
        if is_staging_kind(kind) {
            return Self::Cold;
        }
        match pool {
            P::Upload | P::ReadBack | P::Diagnostics => Self::Cold,
            P::RayTracing | P::FedHeap | P::AliasPool | P::Bind | P::Directory | P::Set0 | P::FrameGen | P::Sharpen => Self::Critical,
            P::Streamed | P::Geometry => Self::Streamed,
            P::Textures | P::Copies => Self::General,
        }
    }

    /// Heaps hold placed resources, render targets included, so card heaps stay critical.
    pub(super) fn of_heap(kind: MemoryKind) -> Self {
        if is_staging_kind(kind) { Self::Cold } else { Self::Critical }
    }

    /// General slabs mix pools, so only the memory type's locality is known when one is made.
    pub(super) fn of_slab(device_local: bool) -> Self {
        if device_local { Self::General } else { Self::Cold }
    }
}

fn is_staging_kind(kind: MemoryKind) -> bool {
    matches!(
        kind,
        MemoryKind::Upload | MemoryKind::ReadBack | MemoryKind::Shared | MemoryKind::UploadCard
    )
}

fn is_device_local_type(mem_props: &vk::PhysicalDeviceMemoryProperties, memory_type: u32) -> bool {
    mem_props
        .memory_types
        .get(memory_type as usize)
        .is_some_and(|t| t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
}

/// Logs the first fallback and then every power of two, so a sustained OOM cannot flood the log.
pub(super) fn should_log_fallback(count: u64) -> bool {
    count.is_power_of_two()
}

/// Retries an out-of-memory allocation once after releasing spare slabs.
pub(super) fn allocate_recovering_oom(
    kind: MemoryKind,
    mut attempt: impl FnMut(MemoryKind) -> BackendResult<AllocToken>,
    release_spare: impl FnOnce() -> usize,
) -> BackendResult<AllocToken> {
    match attempt(kind) {
        Err(BackendError::OutOfMemory(_)) if release_spare() > 0 => attempt(kind),
        done => done,
    }
}

pub(super) type BucketKey = (u32, bool, bool, u8);

const fn is_general(bucket: u8) -> bool {
    matches!(bucket, BUCKET_GENERAL | BUCKET_GENERAL_DRIVERS)
}

fn bucket_key_of(slab: &Slab) -> BucketKey {
    (slab.memory_type, slab.bda, slab.mapped.is_some(), slab.bucket)
}

/// Tiered general-slab size by pool: 16-32 MiB for small/host/metadata pools to cut idle slack, 128 MiB for large pools to avoid fragmentation.
pub(super) const fn buffer_slab_size(pool: MemoryPool) -> u64 {
    match pool {
        MemoryPool::Textures
        | MemoryPool::AliasPool
        | MemoryPool::Geometry
        | MemoryPool::Streamed => BUFFER_SLAB_SIZE,
        // Structures come and go in 4 MiB pieces: after a tour 928 MiB of large slabs held 444.
        MemoryPool::RayTracing
        | MemoryPool::Upload
        | MemoryPool::FedHeap
        | MemoryPool::Copies
        | MemoryPool::FrameGen => BUFFER_SLAB_SIZE_MEDIUM,
        MemoryPool::ReadBack
        | MemoryPool::Bind
        | MemoryPool::Directory
        | MemoryPool::Set0
        | MemoryPool::Diagnostics
        | MemoryPool::Sharpen => BUFFER_SLAB_SIZE_SMALL,
    }
}

/// A range placed in a slab: the slab, the offset in it, its memory and the range's mapping.
pub(super) struct PlacedRange {
    pub(super) slab_id: u64,
    pub(super) offset: u64,
    pub(super) memory: vk::DeviceMemory,
    pub(super) mapped: Option<*mut u8>,
}

/// What freeing a range did: whether its slab is a streamed block, and the slab if it left the pool empty.
pub(super) struct Freed {
    pub(super) streamed: bool,
    pub(super) returned: Option<Slab>,
}

const STREAMED_SMALL_MAX_ALIGN: u64 = 64 << 10;

static STREAMED_ALIGN_OVERFLOW_TO_LARGE: AtomicU32 = AtomicU32::new(0);

/// Where a streamed texture lives: its own `VkDeviceMemory`, or a sub-range of a shared block of one streamed bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StreamedRoute {
    Dedicated,
    Block { bucket: u8, block_size: u64 },
}

/// Over half a large block gets its own memory so a retired texture frees its VRAM at once; small textures up to 64 KiB alignment share 16 MiB blocks.
pub(super) fn streamed_route(size: u64, align: u64) -> StreamedRoute {
    streamed_route_for(size, align, STREAMED_LARGE_BLOCK)
}

/// [`streamed_route`] were `large` the size of the large blocks.
pub(super) fn streamed_route_for(size: u64, align: u64, large: u64) -> StreamedRoute {
    if size > large / 2 {
        StreamedRoute::Dedicated
    } else if size <= STREAMED_SMALL_THRESHOLD && align <= STREAMED_SMALL_MAX_ALIGN {
        StreamedRoute::Block { bucket: BUCKET_STREAMED_SMALL, block_size: STREAMED_SMALL_BLOCK }
    } else {
        StreamedRoute::Block { bucket: BUCKET_STREAMED_LARGE, block_size: large }
    }
}

/// Live streamed blocks of one bucket: a count per used-fraction quintile (0-20%, 20-40%, .., 80-100%) and the bytes left free in them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StreamedBucketOccupancy {
    pub(crate) block_count: u32,
    pub(crate) used_quintiles: [u32; 5],
    pub(crate) free_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StreamedOccupancy {
    pub(crate) small: StreamedBucketOccupancy,
    pub(crate) large: StreamedBucketOccupancy,
    pub(crate) align_overflow_to_large: u32,
}

/// Since the start, of buffers and images, then of streamed textures and the mapped ones: blocks made, and given back.
static BLOCKS: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];

pub(crate) fn blocks_made_and_given_back() -> [[u64; 2]; 2] {
    BLOCKS.each_ref().map(|of| of.each_ref().map(|n| n.load(Ordering::Relaxed)))
}

impl SlabPoolInner {
    /// Occupancy of the small and large streamed buckets, summed over memory types.
    pub(super) fn streamed_occupancy(&self) -> (StreamedBucketOccupancy, StreamedBucketOccupancy) {
        let (mut small, mut large) = (StreamedBucketOccupancy::default(), StreamedBucketOccupancy::default());
        for slab in self.slabs.values() {
            let report = match slab.bucket {
                BUCKET_STREAMED_SMALL => &mut small,
                BUCKET_STREAMED_LARGE => &mut large,
                _ => continue,
            };
            let quintile = (u128::from(slab.used_bytes) * 5 / u128::from(slab.size.max(1))).min(4);
            report.used_quintiles[quintile as usize] += 1;
            report.block_count += 1;
            report.free_bytes += slab.size.saturating_sub(slab.used_bytes);
        }
        (small, large)
    }

    /// Places a range in the fullest slab of `key` that fits it, so part-used slabs fill and emptier ones drain and go back to the driver.
    pub(super) fn place(&mut self, key: BucketKey, size: u64, align: u64) -> Option<PlacedRange> {
        let Self { slabs, by_bucket, .. } = self;
        let ids = by_bucket.get_mut(&key)?;
        ids.sort_by_key(|id| std::cmp::Reverse(slabs.get(id).map_or(0, |s| s.used_bytes)));
        ids.iter().find_map(|&slab_id| {
            let slab = slabs.get_mut(&slab_id)?;
            let offset = slab.try_alloc(size, align)?;
            let mapped = slab.mapped.map(|p| unsafe { p.add(offset as usize) });
            Some(PlacedRange { slab_id, offset, memory: slab.memory, mapped })
        })
    }

    pub(super) fn insert(&mut self, key: BucketKey, slab: Slab) -> u64 {
        BLOCKS[usize::from(!is_general(key.3))][0].fetch_add(1, Ordering::Relaxed);
        let slab_id = self.next_slab_id;
        self.next_slab_id += 1;
        self.slabs.insert(slab_id, slab);
        self.by_bucket.entry(key).or_default().push(slab_id);
        slab_id
    }

    /// Frees a range of `slab_id`; a slab it leaves empty goes out of the pool unless [`Self::keeps_empty`] holds it as the spare. `None`: no such slab.
    pub(super) fn release(
        &mut self,
        slab_id: u64,
        offset: u64,
        size: u64,
        device_local: impl Fn(u32) -> bool,
    ) -> Option<Freed> {
        let slab = self.slabs.get_mut(&slab_id)?;
        slab.free_range(offset, size);
        let streamed = matches!(slab.bucket, BUCKET_STREAMED_LARGE | BUCKET_STREAMED_SMALL);
        if slab.alloc_count != 0 || self.keeps_empty(slab_id, device_local) {
            return Some(Freed { streamed, returned: None });
        }
        let slab = self.slabs.remove(&slab_id)?;
        BLOCKS[usize::from(!is_general(slab.bucket))][1].fetch_add(1, Ordering::Relaxed);
        if let Some(ids) = self.by_bucket.get_mut(&bucket_key_of(&slab)) {
            ids.retain(|&id| id != slab_id);
        }
        Some(Freed { streamed, returned: Some(slab) })
    }

    /// Removes every empty general slab from the pool, whatever its bucket, and hands them back to be freed.
    pub(super) fn take_spare(&mut self) -> Vec<Slab> {
        let ids: Vec<u64> = self
            .slabs
            .iter()
            .filter(|(_, s)| s.alloc_count == 0 && is_general(s.bucket))
            .map(|(&id, _)| id)
            .collect();
        let mut taken = Vec::with_capacity(ids.len());
        for id in ids {
            let Some(slab) = self.slabs.remove(&id) else { continue };
            BLOCKS[0][1].fetch_add(1, Ordering::Relaxed);
            if let Some(list) = self.by_bucket.get_mut(&bucket_key_of(&slab)) {
                list.retain(|&other| other != id);
            }
            taken.push(slab);
        }
        taken
    }

    /// Whether the empty slab `slab_id` stays: always a [`MappedBlock`]; never a streamed block; a general slab of card memory only while no other card slab is empty, one of host memory while its bucket has no other empty one.
    fn keeps_empty(&self, slab_id: u64, device_local: impl Fn(u32) -> bool) -> bool {
        let Some(slab) = self.slabs.get(&slab_id) else { return false };
        if !is_general(slab.bucket) {
            return slab.bucket >= BUCKET_MAPPED;
        }
        let on_card = device_local(slab.memory_type);
        let key = bucket_key_of(slab);
        !self.slabs.iter().any(|(&id, other)| {
            id != slab_id
                && other.alloc_count == 0
                && is_general(other.bucket)
                && if on_card { device_local(other.memory_type) } else { bucket_key_of(other) == key }
        })
    }
}

/// Where general memory comes from: the driver.
pub(super) trait Source {
    /// One memory of `size` bytes for `asked`, at an address of `class`, and its mapping.
    fn make(&self, asked: &General, class: AddressClass, size: u64, priority: MemoryPriority) -> BackendResult<(vk::DeviceMemory, Option<*mut u8>)>;
    fn end(&self, memory: vk::DeviceMemory, mapped: Option<*mut u8>);
}

impl Source for MemoryManager {
    fn make(&self, asked: &General, class: AddressClass, size: u64, priority: MemoryPriority) -> BackendResult<(vk::DeviceMemory, Option<*mut u8>)> {
        self.alloc_in_class(class, asked.pool, size, asked.memory_type, asked.need_bda, asked.want_map, priority, None)
    }

    fn end(&self, memory: vk::DeviceMemory, mapped: Option<*mut u8>) {
        // SAFETY: made by `make`, and nothing uses it.
        unsafe {
            if mapped.is_some() {
                self.device.raw.unmap_memory(memory);
            }
            self.device.free_memory(memory);
        }
    }
}

/// A request for memory of a general slab, or of its own if it is large.
pub(super) struct General {
    pub(super) kind: MemoryKind,
    pub(super) pool: MemoryPool,
    pub(super) size: u64,
    pub(super) align: u64,
    pub(super) memory_type: u32,
    pub(super) need_bda: bool,
    pub(super) want_map: bool,
    pub(super) slab_priority: MemoryPriority,
}

impl General {
    /// Cuts the range from a slab of its memory type and address class, or makes one from `source`.
    pub(super) fn place(&self, slabs: &Mutex<SlabPoolInner>, way: &Way, source: &impl Source) -> BackendResult<AllocToken> {
        let &Self { kind, pool, size, align, memory_type, need_bda, want_map, slab_priority } = self;
        let class = AddressClass::of(way, pool, need_bda);
        let token = |memory, offset, mapped, slab_id| AllocToken { memory, offset, size, mapped, slab_id, dedicated: false, pool, kind };
        let slab_size = buffer_slab_size(pool);
        if size > slab_size / 2 {
            let (memory, mapped) = source.make(self, class, size, MemoryPriority::of_allocation(kind, pool))?;
            return Ok(token(memory, 0, mapped, None));
        }

        let bucket = class.general_bucket(way, need_bda);
        let key = (memory_type, need_bda, want_map, bucket);
        let placed = slabs.lock().unwrap().place(key, size, align);
        if let Some(PlacedRange { slab_id, offset, memory, mapped }) = placed {
            return Ok(token(memory, offset, mapped, Some(slab_id)));
        }

        let slab_size = slab_size.max(align_up(size, align));
        let (memory, base) = source.make(self, class, slab_size, slab_priority)?;
        let mut slab = Slab::new(memory, slab_size, memory_type, base, need_bda, bucket);
        let Some(offset) = slab.try_alloc(size, align) else {
            source.end(memory, base);
            return Err(BackendError::OutOfMemory("fresh slab allocation failed".into()));
        };
        // SAFETY: the offset lies in the slab, which is mapped whole.
        let mapped = base.map(|p| unsafe { p.add(offset as usize) });
        let slab_id = slabs.lock().unwrap().insert(key, slab);
        Ok(token(memory, offset, mapped, Some(slab_id)))
    }
}

impl MemoryManager {
    pub fn new(device: Arc<VkDevice>) -> Self {
        let mem_props = unsafe {
            device
                .instance
                .instance
                .get_physical_device_memory_properties(device.instance.physical_device)
        };
        let rebar = detect_rebar_memory_type(&mem_props);
        let rebar_mem_type = rebar.map(|(idx, _)| idx);
        if let Some((mem_type, heap_bytes)) = rebar {
            tracing::info!(
                target: "vesuvite_gpu_vk::memory",
                mem_type,
                heap_mib = heap_bytes >> 20,
                "ReBAR UploadCard active (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT >= 1 GiB)"
            );
        } else {
            tracing::info!(
                target: "vesuvite_gpu_vk::memory",
                "ReBAR UploadCard unavailable (< 1 GiB or missing flags); falling back to Upload heap"
            );
        }
        let made = Self {
            device,
            bridge_sems: Mutex::new(BridgeSemPool::default()),
            mem_props,
            rebar_mem_type,
            way: OnceLock::new(),
            slabs: Mutex::new(SlabPoolInner {
                next_slab_id: 1,
                slabs: HashMap::new(),
                by_bucket: HashMap::new(),
            }),
            heaps: RwLock::new(HeapTableInner::new()),
            pools: PoolBooks::default(),
            imports: ImportBooks::default(),
            streamed_heaps_bytes: AtomicU64::new(0),
            streamed_taken_bytes: AtomicU64::new(0),
            streamed_block_count: AtomicU64::new(0),
            streamed_pooled_bytes: AtomicU64::new(0),
            dedicated: DedicatedBooks::default(),
            graphics: graphics_heap::GraphicsBooks::default(),
            mapped: MappedBooks::default(),
        };
        made.find_way();
        made
    }

    pub fn has_rebar_upload_card(&self) -> bool {
        self.rebar_mem_type.is_some()
    }

    pub fn rebar_memory_type(&self) -> Option<u32> {
        self.rebar_mem_type
    }

    pub fn allocate(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        req: vk::MemoryRequirements,
        need_bda: bool,
    ) -> BackendResult<AllocToken> {
        let kind = match MappedBlock::of(kind, pool) {
            Some(block) => match self.allocate_mapped(block, kind, pool, req) {
                Some(token) => return Ok(token),
                None => mapped::ram_kind(kind),
            },
            None => kind,
        };
        allocate_recovering_oom(
            kind,
            |attempt_kind| self.allocate_once(attempt_kind, pool, req, need_bda),
            || self.release_spare_slabs(),
        )
    }

    pub(super) fn release_spare_slabs(&self) -> usize {
        let spare = self.slabs.lock().unwrap().take_spare();
        let count = spare.len();
        for slab in spare {
            unsafe {
                if slab.mapped.is_some() {
                    self.device.raw.unmap_memory(slab.memory);
                }
                self.device.free_memory(slab.memory);
            }
        }
        count
    }

    fn allocate_once(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        req: vk::MemoryRequirements,
        need_bda: bool,
    ) -> BackendResult<AllocToken> {
        let (memory_type, host_visible) = self.select_memory_type(req.memory_type_bits, kind)?;
        let asked = General {
            kind,
            pool,
            size: req.size.max(1),
            align: req.alignment.max(1),
            memory_type,
            need_bda,
            want_map: host_visible && wants_mapping(kind),
            slab_priority: MemoryPriority::of_slab(is_device_local_type(&self.mem_props, memory_type)),
        };
        let token = asked.place(&self.slabs, self.way(), self)?;
        self.record_alloc(kind, pool, token.size);
        Ok(token)
    }

    pub fn allocate_streamed_texture(
        &self,
        req: vk::MemoryRequirements,
        may_grow: bool,
    ) -> BackendResult<(AllocToken, StreamedAllocInfo)> {
        let made = self.place_streamed_texture(req, may_grow)?;
        streamed_trace::placed(&made.0, req.alignment.max(1));
        Ok(made)
    }

    fn place_streamed_texture(
        &self,
        req: vk::MemoryRequirements,
        may_grow: bool,
    ) -> BackendResult<(AllocToken, StreamedAllocInfo)> {
        let size = req.size.max(1);
        let align = req.alignment.max(1);
        let (mem_type, _) = self.select_memory_type(req.memory_type_bits, MemoryKind::Card)?;

        let (bucket, block_size) = match streamed_route(size, align) {
            StreamedRoute::Block { bucket, block_size } => (bucket, block_size),
            StreamedRoute::Dedicated => {
                let (memory, _) =
                    self.alloc_raw_memory(MemoryPool::Streamed, size, mem_type, false, false, MemoryPriority::Streamed, None)?;
                self.record_alloc(MemoryKind::Card, MemoryPool::Streamed, size);
                self.streamed_heaps_bytes.fetch_add(size, Ordering::Relaxed);
                self.streamed_taken_bytes.fetch_add(size, Ordering::Relaxed);
                let token = AllocToken {
                    memory,
                    offset: 0,
                    size,
                    mapped: None,
                    slab_id: None,
                    dedicated: false,
                    pool: MemoryPool::Streamed,
                    kind: MemoryKind::Card,
                };
                let info = StreamedAllocInfo {
                    bytes: size,
                    how: 3,
                    saved: 0,
                };
                return Ok((token, info));
            }
        };
        let small = bucket == BUCKET_STREAMED_SMALL;
        if !small && size <= STREAMED_SMALL_THRESHOLD {
            STREAMED_ALIGN_OVERFLOW_TO_LARGE.fetch_add(1, Ordering::Relaxed);
        }
        let saved = if small {
            (64u64 << 10).saturating_sub(size)
        } else {
            0
        };
        let bucket_key = (mem_type, false, false, bucket);

        let placed = self.slabs.lock().unwrap().place(bucket_key, size, align);
        if let Some(PlacedRange { slab_id, offset, memory, .. }) = placed {
            self.record_alloc(MemoryKind::Card, MemoryPool::Streamed, size);
            self.streamed_taken_bytes.fetch_add(size, Ordering::Relaxed);
            self.streamed_pooled_bytes
                .fetch_add(size, Ordering::Relaxed);
            let token = AllocToken {
                memory,
                offset,
                size,
                mapped: None,
                slab_id: Some(slab_id),
                dedicated: false,
                pool: MemoryPool::Streamed,
                kind: MemoryKind::Card,
            };
            let info = StreamedAllocInfo {
                bytes: size,
                how: if small { 2 } else { 0 },
                saved,
            };
            return Ok((token, info));
        }

        let (memory, _) =
            self.alloc_raw_memory(MemoryPool::Streamed, block_size, mem_type, false, false, MemoryPriority::Streamed, None)?;
        let mut slab = Slab::new(memory, block_size, mem_type, None, false, bucket);
        let Some(offset) = slab.try_alloc(size, align) else {
            unsafe {
                self.device.free_memory(memory);
            }
            return Err(BackendError::OutOfMemory(
                "fresh streamed slab allocation failed".into(),
            ));
        };

        let slab_id = self.slabs.lock().unwrap().insert(bucket_key, slab);

        self.record_alloc(MemoryKind::Card, MemoryPool::Streamed, size);
        self.streamed_heaps_bytes
            .fetch_add(block_size, Ordering::Relaxed);
        self.streamed_block_count.fetch_add(1, Ordering::Relaxed);
        self.streamed_taken_bytes.fetch_add(size, Ordering::Relaxed);
        self.streamed_pooled_bytes
            .fetch_add(size, Ordering::Relaxed);

        let token = AllocToken {
            memory,
            offset,
            size,
            mapped: None,
            slab_id: Some(slab_id),
            dedicated: false,
            pool: MemoryPool::Streamed,
            kind: MemoryKind::Card,
        };
        let how = if !may_grow {
            1
        } else if small {
            2
        } else {
            0
        };
        Ok((
            token,
            StreamedAllocInfo {
                bytes: size,
                how,
                saved,
            },
        ))
    }

    pub fn free(&self, token: AllocToken) {
        if token.pool == MemoryPool::Streamed {
            streamed_trace::goes(&token);
        }
        self.record_free(token.kind, token.pool, token.size);
        if token.dedicated {
            self.dedicated.release();
        }

        let Some(slab_id) = token.slab_id else {
            if token.pool == MemoryPool::Streamed {
                self.streamed_heaps_bytes
                    .fetch_sub(token.size, Ordering::Relaxed);
                self.streamed_taken_bytes
                    .fetch_sub(token.size, Ordering::Relaxed);
            }
            unsafe {
                if token.mapped.is_some() {
                    self.device.raw.unmap_memory(token.memory);
                }
                self.device.free_memory(token.memory);
            }
            return;
        };

        let freed = self.slabs.lock().unwrap().release(slab_id, token.offset, token.size, |t| {
            is_device_local_type(&self.mem_props, t)
        });
        let Some(Freed { streamed, returned }) = freed else {
            return;
        };
        if streamed {
            self.streamed_taken_bytes
                .fetch_sub(token.size, Ordering::Relaxed);
            self.streamed_pooled_bytes
                .fetch_sub(token.size, Ordering::Relaxed);
        }
        let Some(slab) = returned else { return };
        if streamed {
            self.streamed_heaps_bytes.fetch_sub(slab.size, Ordering::Relaxed);
            self.streamed_block_count.fetch_sub(1, Ordering::Relaxed);
        }
        unsafe {
            if slab.mapped.is_some() {
                self.device.raw.unmap_memory(slab.memory);
            }
            self.device.free_memory(slab.memory);
        }
    }

    pub fn create_heap(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        _allow_textures: bool,
    ) -> BackendResult<HeapId> {
        if MappedBlock::of(kind, pool).is_some() {
            return Err(BackendError::InvalidArgument(format!("a heap of {kind:?} memory: the CPU maps card memory only in the blocks taken at start")));
        }
        let alloc_size = size.max(1);
        let (mem_type, host_visible) = self.select_memory_type(u32::MAX, kind)?;
        let want_map = host_visible && wants_mapping(kind);
        let (memory, mapped) = self.alloc_raw_memory(
            pool,
            alloc_size,
            mem_type,
            true,
            want_map,
            MemoryPriority::of_heap(kind),
            None,
        )?;
        self.record_alloc(kind, pool, alloc_size);
        let entry = HeapEntry {
            memory,
            size: alloc_size,
            kind,
            pool,
            mapped,
            memory_type: mem_type,
        };
        Ok(self.heaps.write().unwrap().insert(entry))
    }

    pub fn destroy_heap(&self, heap: HeapId) {
        if self.graphics_heap().is_some_and(|kept| kept.memory == heap) {
            return crate::resource::kept::refuse_the_end("memory");
        }
        let Some(entry) = self.heaps.write().unwrap().remove(heap) else {
            return;
        };
        self.record_free(entry.kind, entry.pool, entry.size);
        unsafe {
            if entry.mapped.is_some() {
                self.device.raw.unmap_memory(entry.memory);
            }
            self.device.free_memory(entry.memory);
        }
    }

    pub fn get_heap(&self, heap: HeapId) -> Option<HeapEntry> {
        self.heaps.read().unwrap().get(heap)
    }

    pub fn video_memory_info(&self) -> Option<VideoMemoryInfo> {
        if !self.device.has_memory_budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe {
            self.device
                .instance
                .instance
                .get_physical_device_memory_properties2(
                    self.device.instance.physical_device,
                    &mut props2,
                );
        }
        let mem = props2.memory_properties;
        let mut info = VideoMemoryInfo::default();
        for i in 0..(mem.memory_heap_count as usize) {
            let heap = mem.memory_heaps[i];
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                info.local_budget = info.local_budget.saturating_add(budget.heap_budget[i]);
                info.local_usage = info.local_usage.saturating_add(budget.heap_usage[i]);
                info.local_avail_res = info.local_avail_res.saturating_add(heap.size);
            } else {
                info.non_local_budget = info.non_local_budget.saturating_add(budget.heap_budget[i]);
                info.non_local_usage = info.non_local_usage.saturating_add(budget.heap_usage[i]);
                info.non_local_avail_res = info.non_local_avail_res.saturating_add(heap.size);
            }
        }
        Some(info)
    }

    pub(crate) fn streamed_occupancy(&self) -> StreamedOccupancy {
        let (small, large) = self.slabs.lock().unwrap().streamed_occupancy();
        StreamedOccupancy {
            small,
            large,
            align_overflow_to_large: STREAMED_ALIGN_OVERFLOW_TO_LARGE.load(Ordering::Relaxed),
        }
    }

    pub fn streamed_allocator_stats(&self) -> Option<StreamedStats> {
        Some(StreamedStats {
            heaps_bytes: self.streamed_heaps_bytes.load(Ordering::Relaxed),
            taken_bytes: self.streamed_taken_bytes.load(Ordering::Relaxed),
            block_count: self.streamed_block_count.load(Ordering::Relaxed),
            pooled_bytes: self.streamed_pooled_bytes.load(Ordering::Relaxed),
        })
    }

    pub(super) fn alloc_raw_memory(
        &self,
        pool: MemoryPool,
        size: u64,
        memory_type_index: u32,
        need_bda: bool,
        want_map: bool,
        priority: MemoryPriority,
        dedicated_to: Option<vk::Image>,
    ) -> BackendResult<(vk::DeviceMemory, Option<*mut u8>)> {
        let class = AddressClass::of(self.way(), pool, need_bda);
        self.alloc_in_class(class, pool, size, memory_type_index, need_bda, want_map, priority, dedicated_to)
    }

    #[expect(clippy::too_many_arguments, reason = "as alloc_raw_memory, and the class")]
    fn alloc_in_class(
        &self,
        class: AddressClass,
        pool: MemoryPool,
        size: u64,
        memory_type_index: u32,
        need_bda: bool,
        want_map: bool,
        priority: MemoryPriority,
        dedicated_to: Option<vk::Image>,
    ) -> BackendResult<(vk::DeviceMemory, Option<*mut u8>)> {
        self.note_driver_asked(memory_type_index, want_map);
        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut priority_info =
            vk::MemoryPriorityAllocateInfoEXT::default().priority(priority.value());
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(memory_type_index);
        if need_bda {
            alloc_info = alloc_info.push_next(&mut flags_info);
        }
        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().image(dedicated_to.unwrap_or_default());
        if dedicated_to.is_some() {
            alloc_info = alloc_info.push_next(&mut dedicated_info);
        }
        if self.device.has_memory_priority {
            alloc_info = alloc_info.push_next(&mut priority_info);
        }

        let allocate = || self.device.allocate_memory(&alloc_info, format_args!("memory of pool {pool:?}"));
        // SAFETY: just made, and nothing uses it.
        let give_back = |memory| unsafe { self.device.free_memory(memory) };
        let memory = address_class::in_class(class, size, "vkAllocateMemory", allocate, give_back)?;
        address_class::really_in_class(class, size, "vkAllocateMemory", || self.begins_at(memory, memory_type_index, size)).inspect_err(|_| give_back(memory))?;

        let mapped = if want_map {
            match unsafe {
                self.device
                    .raw
                    .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
            } {
                Ok(ptr) => Some(ptr.cast::<u8>()),
                Err(e) => {
                    unsafe {
                        self.device.free_memory(memory);
                    }
                    return Err(vk_err(e, "vkMapMemory"));
                }
            }
        } else {
            None
        };

        Ok((memory, mapped))
    }

    pub(super) fn select_memory_type(&self, type_bits: u32, kind: MemoryKind) -> BackendResult<(u32, bool)> {
        select_memory_type_from_props(&self.mem_props, self.rebar_mem_type, type_bits, kind)
    }

    pub(super) fn record_alloc(&self, kind: MemoryKind, pool: MemoryPool, bytes: u64) {
        self.pools.add(is_card_place(kind, self.rebar_mem_type.is_some()), pool, bytes);
    }

    pub(super) fn record_free(&self, kind: MemoryKind, pool: MemoryPool, bytes: u64) {
        self.pools.sub(is_card_place(kind, self.rebar_mem_type.is_some()), pool, bytes);
    }

    pub(super) fn note_import(&self, bytes: u64) {
        self.imports.note(bytes);
    }

    pub(super) fn note_import_released(&self, bytes: u64) {
        self.imports.release(bytes);
    }

    pub fn pool_memory(&self, pool: MemoryPool) -> [u64; 2] {
        [false, true].map(|on_card| self.pools.table(on_card)[pool as usize].load(Ordering::Relaxed))
    }

    pub(crate) fn ram_taken(&self) -> vesuvite_gpu_abi::RamTaken {
        let [bytes, begun, ended] = self.device.first_card.ram();
        vesuvite_gpu_abi::RamTaken { bytes, begun, ended }
    }

    pub fn memory_stats(&self) -> VkMemoryStats {
        let slabs = SlabTotals::of(self.slabs.lock().unwrap_or_else(|e| e.into_inner()).slabs.values(), |ty| is_device_local_type(&self.mem_props, ty));
        let (imported_count, imported_bytes) = self.imports.read();
        VkMemoryStats {
            pool_pc: self.pools.read(false),
            pool_card: self.pools.read(true),
            imported_count,
            imported_bytes,
            slab_count: slabs.count,
            slab_bytes: slabs.bytes,
            slab_used_bytes: slabs.used_bytes,
            slab_spare_count: slabs.spare_count,
            slab_spare_bytes: slabs.spare_bytes,
            slab_groups: slabs.groups,
            mapped: self.mapped_stats(),
        }
    }
}

#[cfg(test)]
#[path = "manager_tests.rs"]
mod tests;

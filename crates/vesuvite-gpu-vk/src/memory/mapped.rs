use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;

use vesuvite_gpu_abi::{MappedBlockStats, MappedCardStats};

use super::manager::{BucketKey, MemoryPriority, PlacedRange, should_log_fallback};
use super::*;

const MIB: u64 = 1 << 20;
/// What a buffer from [`MemoryManager::descriptor_buffer`] is made and bound with.
pub(crate) const DESCRIPTOR_BUFFER_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT.as_raw()
        | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);
/// Card memory that may be held when the blocks are taken: the graphics heap, which comes first.
const HELD_BEFORE_MOST: u64 = 256 * MIB;

/// Card memory the CPU maps, taken whole at start and never given back: once a process holds 8 GiB of the card, the driver has no more of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum MappedBlock {
    Tables,
    /// The descriptor buffer of final view slots: every shader of the new interface reads it first.
    Set0,
    Directory,
    Upload,
    Answers,
    /// Copies of loose title memory outside buffers.
    Windows,
}

impl MappedBlock {
    /// In the order they are taken: the dearest to lose first.
    pub(super) const ALL: [Self; 6] = [Self::Tables, Self::Set0, Self::Directory, Self::Upload, Self::Answers, Self::Windows];

    /// Those a run takes, and their bytes: [`Self::Set0`] only if it makes the final set, of `set0` bytes.
    pub(super) fn of_a_run(set0: u64) -> impl Iterator<Item = (Self, u64)> {
        Self::ALL.into_iter().map(move |block| (block, block.bytes(set0))).filter(|&(_, bytes)| bytes != 0)
    }

    /// The block a request is cut from; `None` for memory that is not mapped card memory.
    pub(super) fn of(kind: MemoryKind, pool: MemoryPool) -> Option<Self> {
        match (kind, pool) {
            (MemoryKind::CardMapped | MemoryKind::UploadCard, MemoryPool::Set0) => Some(Self::Set0),
            (MemoryKind::CardMapped, MemoryPool::Directory) => Some(Self::Directory),
            (MemoryKind::CardMapped, MemoryPool::Copies) => Some(Self::Windows),
            (MemoryKind::CardMapped, _) => Some(Self::Answers),
            (MemoryKind::UploadCard, MemoryPool::Bind) => Some(Self::Tables),
            (MemoryKind::UploadCard, _) => Some(Self::Upload),
            _ => None,
        }
    }

    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Tables => "tables",
            Self::Set0 => "set0",
            Self::Directory => "directory",
            Self::Upload => "upload",
            Self::Answers => "answers",
            Self::Windows => "windows",
        }
    }

    /// Sized on six recorded runs of 23 December 2026: at most 40 MiB of tables, 16 of directory, 199 of uploads in `cpu-fix`, 2 of answers, and in older runs 8 of windows. The final view slots have one buffer, whose `set0` bytes the device's descriptor sizes give (`descriptors::final_set_block`).
    pub(super) const fn bytes(self, set0: u64) -> u64 {
        match self {
            Self::Tables => 72 * MIB,
            Self::Set0 => set0,
            Self::Directory => 16 * MIB,
            Self::Upload => 208 * MIB,
            Self::Answers => 8 * MIB,
            Self::Windows => 16 * MIB,
        }
    }

    const fn bucket(self) -> u8 {
        BUCKET_MAPPED + self as u8
    }

    pub(super) const fn key(self, memory_type: u32) -> BucketKey {
        (memory_type, true, true, self.bucket())
    }

    /// The pool its memory is asked for: set 0's descriptor buffer has addresses of the driver's ([`AddressClass`]).
    const fn pool(self) -> MemoryPool {
        match self {
            Self::Set0 => MemoryPool::Set0,
            _ => MemoryPool::Bind,
        }
    }

    const fn priority(self) -> MemoryPriority {
        match self {
            Self::Upload => MemoryPriority::General,
            _ => MemoryPriority::Critical,
        }
    }
}

/// The RAM a request for mapped card memory goes to when its block has no room.
pub(super) const fn ram_kind(kind: MemoryKind) -> MemoryKind {
    match kind {
        MemoryKind::CardMapped => MemoryKind::Shared,
        _ => MemoryKind::Upload,
    }
}

/// The memory type of final set 0's block: one its descriptor buffer may lie in (`type_bits`, the driver's word) and that is mapped card memory by the measure of every other block.
fn set0_type(props: &vk::PhysicalDeviceMemoryProperties, type_bits: u32) -> BackendResult<u32> {
    let mut allowed = *props;
    for (i, ty) in allowed.memory_types.iter_mut().enumerate() {
        if type_bits & (1 << i) == 0 {
            ty.property_flags = vk::MemoryPropertyFlags::empty();
        }
    }
    detect_rebar_memory_type(&allowed).map(|(ty, _)| ty).ok_or_else(|| {
        let mapped = detect_rebar_memory_type(props).map(|(ty, _)| ty);
        BackendError::Unsupported(format!("final set 0 (descriptor buffer) may lie in memory types {type_bits:#x} alone, and the CPU maps card memory in none of them; elsewhere in type {mapped:?}"))
    })
}

/// The memory type `block` is taken from: `wide` for all but [`MappedBlock::Set0`], whose buffer is asked for the types it may lie in.
fn block_type(block: MappedBlock, props: &vk::PhysicalDeviceMemoryProperties, wide: u32, set0_bits: impl FnOnce() -> BackendResult<u32>) -> BackendResult<u32> {
    match block {
        MappedBlock::Set0 => set0_type(props, set0_bits()?),
        _ => Ok(wide),
    }
}

/// Memory the driver gave for a block.
pub(super) struct Taken {
    memory_type: u32,
    memory: vk::DeviceMemory,
    mapped: Option<*mut u8>,
}

#[derive(Default)]
struct BlockBooks {
    /// What the block was taken from, and so where it is looked up; empty for one that was not taken.
    memory_type: OnceLock<u32>,
    taken: AtomicU64,
    peak: AtomicU64,
    moved: AtomicU64,
    moved_bytes: AtomicU64,
}

#[derive(Default)]
pub(super) struct MappedBooks {
    /// The blocks were asked for; never set in a backend that takes none.
    open: AtomicBool,
    blocks: [BlockBooks; 6],
    refused: AtomicU64,
    held_before: AtomicU64,
    asked_after_start: AtomicU64,
    asked_while_closed: AtomicBool,
}

impl MappedBooks {
    /// Asks `driver` for each of `blocks` and pins the ones it gives in `pool`; a refused block is said and stays in RAM, only a lost device ends it.
    pub(super) fn take(
        &self,
        pool: &Mutex<SlabPoolInner>,
        blocks: impl IntoIterator<Item = (MappedBlock, u64)>,
        mut driver: impl FnMut(MappedBlock, u64) -> BackendResult<Taken>,
    ) -> BackendResult<()> {
        for (block, bytes) in blocks {
            let Taken { memory_type, memory, mapped } = match driver(block, bytes) {
                Ok(made) => made,
                Err(e @ BackendError::DeviceLost(_)) => return Err(e),
                Err(e) => {
                    self.refused.fetch_add(1, Ordering::Relaxed);
                    tracing::error!(
                        target: "vesuvite_gpu_vk::memory",
                        block = block.name(),
                        mib = bytes / MIB,
                        error = %e,
                        "mapped card memory refused at start: this block stays in RAM for the whole run, which is slower"
                    );
                    continue;
                }
            };
            let slab = Slab::new(memory, bytes, memory_type, mapped, true, block.bucket());
            pool.lock().unwrap_or_else(|e| e.into_inner()).insert(block.key(memory_type), slab);
            let books = &self.blocks[block as usize];
            books.memory_type.set(memory_type).expect("the blocks are taken once");
            books.taken.store(bytes, Ordering::Relaxed);
        }
        self.open.store(true, Ordering::Release);
        Ok(())
    }

    /// Whether a block was taken from `memory_type`.
    fn took_from(&self, memory_type: u32) -> bool {
        self.blocks.iter().any(|b| b.memory_type.get() == Some(&memory_type))
    }

    /// A range of `block` for a buffer that may lie in `type_bits`, or `None` with the move to RAM said.
    pub(super) fn place(&self, pool: &Mutex<SlabPoolInner>, block: MappedBlock, type_bits: u32, size: u64, align: u64) -> Option<PlacedRange> {
        if !self.open.load(Ordering::Acquire) {
            if !self.asked_while_closed.swap(true, Ordering::Relaxed) {
                tracing::warn!(target: "vesuvite_gpu_vk::memory", block = block.name(), size, "mapped card memory asked of a backend that has taken none: made in RAM");
            }
            return None;
        }
        let books = &self.blocks[block as usize];
        let memory_type = books.memory_type.get().copied();
        if let Some(memory_type) = memory_type.filter(|ty| type_bits & (1 << ty) == 0) {
            tracing::error!(target: "vesuvite_gpu_vk::memory", block = block.name(), size, bits = type_bits, memory_type, "mapped card memory: the buffer cannot lie in it, made in RAM");
            return None;
        }
        let (range, used) = memory_type.map_or((None, 0), |memory_type| {
            let mut pool = pool.lock().unwrap_or_else(|e| e.into_inner());
            let range = pool.place(block.key(memory_type), size, align);
            (range, pool.used_of(block.key(memory_type)))
        });
        if range.is_some() {
            books.peak.fetch_max(used, Ordering::Relaxed);
            return range;
        }
        let moved = books.moved.fetch_add(1, Ordering::Relaxed) + 1;
        let moved_bytes = books.moved_bytes.fetch_add(size, Ordering::Relaxed) + size;
        if should_log_fallback(moved) {
            let taken = books.taken.load(Ordering::Relaxed);
            tracing::warn!(
                target: "vesuvite_gpu_vk::memory",
                block = block.name(),
                size,
                used_mib = used / MIB,
                taken_mib = taken / MIB,
                moved,
                moved_mib = moved_bytes / MIB,
                "{}",
                if taken == 0 { "mapped card memory: the block was not taken at start, made in RAM" } else { "mapped card memory: the block is full, made in RAM" }
            );
        }
        None
    }

    pub(super) fn stats(&self, pool: &SlabPoolInner) -> MappedCardStats {
        let blocks = MappedBlock::ALL.map(|block| {
            let books = &self.blocks[block as usize];
            MappedBlockStats {
                name: block.name(),
                taken: books.taken.load(Ordering::Relaxed),
                used: books.memory_type.get().map_or(0, |&t| pool.used_of(block.key(t))),
                peak: books.peak.load(Ordering::Relaxed),
                moved: books.moved.load(Ordering::Relaxed),
                moved_bytes: books.moved_bytes.load(Ordering::Relaxed),
            }
        });
        MappedCardStats {
            blocks,
            refused: self.refused.load(Ordering::Relaxed),
            held_before: self.held_before.load(Ordering::Relaxed),
            asked_after_start: self.asked_after_start.load(Ordering::Relaxed),
        }
    }
}

impl SlabPoolInner {
    fn used_of(&self, key: BucketKey) -> u64 {
        self.by_bucket.get(&key).into_iter().flatten().filter_map(|id| self.slabs.get(id)).map(|s| s.used_bytes).sum()
    }
}

/// Whether so much card memory is held already that the blocks come too late in the start.
pub(super) const fn taken_late(card_held: u64) -> bool {
    card_held > HELD_BEFORE_MOST
}

/// [`MemoryManager::descriptor_buffer`]; its CPU address is the token's.
pub struct DescriptorBuffer {
    pub buffer: vk::Buffer,
    pub address: u64,
    pub on_card: bool,
    pub token: AllocToken,
}

impl MemoryManager {
    /// Takes every [`MappedBlock`], [`MappedBlock::Set0`] with `set0` bytes, 0 for a run that makes no final set; called once, before anything of size is allocated on the card.
    pub fn take_mapped_blocks(&self, set0: u64) -> BackendResult<()> {
        let Some(wide) = self.rebar_mem_type else {
            tracing::info!(target: "vesuvite_gpu_vk::memory", "mapped card memory: no resizable BAR, every block is RAM");
            return Ok(());
        };
        let held = self.pools.read(true).iter().sum::<u64>();
        self.mapped.held_before.store(held, Ordering::Relaxed);
        if taken_late(held) {
            tracing::error!(target: "vesuvite_gpu_vk::memory", held_mib = held / MIB, "mapped card memory is taken after other card memory: the driver may refuse it");
        }
        let started = std::time::Instant::now();
        self.mapped.take(&self.slabs, MappedBlock::of_a_run(set0), |block, bytes| {
            let memory_type = block_type(block, &self.mem_props, wide, || self.descriptor_buffer_types(bytes))?;
            let (memory, mapped) = self.alloc_raw_memory(block.pool(), bytes, memory_type, true, true, block.priority(), None)?;
            Ok(Taken { memory_type, memory, mapped })
        })?;
        let stats = self.memory_stats().mapped;
        let blocks: Vec<String> = stats.blocks.iter().map(|b| format!("{} {}", b.name, b.taken / MIB)).collect();
        let video = self.video_memory_info();
        tracing::info!(
            target: "vesuvite_gpu_vk::memory",
            blocks = blocks.join(", "),
            memory_type = wide,
            set0_type = self.mapped.blocks[MappedBlock::Set0 as usize].memory_type.get(),
            mib = stats.blocks.iter().map(|b| b.taken).sum::<u64>() / MIB,
            refused = stats.refused,
            held_before_mib = held / MIB,
            card_used_mib = video.map(|v| v.local_usage / MIB),
            card_budget_mib = video.map(|v| v.local_budget / MIB),
            ms = started.elapsed().as_millis() as u64,
            "mapped card memory taken at start"
        );
        Ok(())
    }

    /// The range of `block` a request gets, or `None` for RAM: always so without resizable BAR, as said at start.
    pub(super) fn allocate_mapped(&self, block: MappedBlock, kind: MemoryKind, pool: MemoryPool, req: vk::MemoryRequirements) -> Option<AllocToken> {
        self.rebar_mem_type?;
        let size = req.size.max(1);
        let PlacedRange { slab_id, offset, memory, mapped } = self.mapped.place(&self.slabs, block, req.memory_type_bits, size, req.alignment.max(1))?;
        self.record_alloc(kind, pool, size);
        Some(AllocToken { memory, offset, size, mapped, slab_id: Some(slab_id), dedicated: false, pool, kind })
    }

    /// Runs `with` on what a descriptor buffer of `size` bytes is made by.
    fn as_descriptor_buffer<R>(&self, size: u64, with: impl FnOnce(&vk::BufferCreateInfo<'_>) -> R) -> R {
        let families = self.device.buffer_sharing_families();
        let info = vk::BufferCreateInfo::default().size(size).usage(DESCRIPTOR_BUFFER_USAGE);
        let info = match &families {
            Some(f) => info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(f),
            None => info.sharing_mode(vk::SharingMode::EXCLUSIVE),
        };
        with(&info)
    }

    fn new_descriptor_buffer(&self, size: u64) -> Result<vk::Buffer, vk::Result> {
        // SAFETY: the info and what it points to live through the call.
        self.as_descriptor_buffer(size, |info| unsafe { self.device.raw.create_buffer(info, None) })
    }

    /// The memory types [`Self::descriptor_buffer`]'s buffer of `size` bytes may lie in: asked without a buffer where the device has `maintenance4`, else of one that never gets memory.
    fn descriptor_buffer_types(&self, size: u64) -> BackendResult<u32> {
        if self.device.maintenance4 {
            let mut req = vk::MemoryRequirements2::default();
            // SAFETY: the feature is on, and the info lives through the call.
            self.as_descriptor_buffer(size, |info| unsafe { self.device.raw.get_device_buffer_memory_requirements(&vk::DeviceBufferMemoryRequirements::default().create_info(info), &mut req) });
            return Ok(req.memory_requirements.memory_type_bits);
        }
        let buffer = self.new_descriptor_buffer(size).map_err(|e| vk_err(e, "vkCreateBuffer(descriptor buffer)"))?;
        // SAFETY: the buffer was just made and nothing else names it.
        unsafe {
            let bits = self.device.raw.get_buffer_memory_requirements(buffer).memory_type_bits;
            self.device.raw.destroy_buffer(buffer, None);
            Ok(bits)
        }
    }

    /// A buffer of `size` bytes a set of descriptors can be bound from, written by the CPU in place: from [`MappedBlock::Set0`], in RAM (said, counted) if that has no room, refused if no mapped card memory may hold it. Its creator destroys the buffer, then frees the token.
    pub fn descriptor_buffer(&self, size: u64) -> BackendResult<DescriptorBuffer> {
        let dev = &self.device;
        let raw = &dev.raw;
        let caps = dev.desc_buffer.as_ref().ok_or_else(|| BackendError::Unsupported("a descriptor buffer needs VK_EXT_descriptor_buffer".into()))?;
        let buffer = self.new_descriptor_buffer(size).map_err(|e| vk_err(e, "vkCreateBuffer(descriptor buffer)"))?;
        let made = (|| {
            let mut req = unsafe { raw.get_buffer_memory_requirements(buffer) };
            set0_type(&self.mem_props, req.memory_type_bits)?;
            req.alignment = req.alignment.max(caps.offset_alignment).max(1);
            let token = self.allocate(MemoryKind::CardMapped, MemoryPool::Set0, req, true)?;
            if let Err(e) = unsafe { raw.bind_buffer_memory(buffer, token.memory, token.offset) } {
                self.free(token);
                return Err(vk_err(e, "vkBindBufferMemory(descriptor buffer)"));
            }
            let address = unsafe { raw.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
            Ok(DescriptorBuffer { buffer, address, on_card: self.is_on_card(token.kind), token })
        })();
        made.inspect_err(|_| unsafe { raw.destroy_buffer(buffer, None) })
    }

    /// Counts a request to the driver for mapped card memory once the blocks are taken: none is expected.
    pub(super) fn note_driver_asked(&self, memory_type: u32, mapped: bool) {
        if !mapped || !self.mapped.open.load(Ordering::Acquire) || (self.rebar_mem_type != Some(memory_type) && !self.mapped.took_from(memory_type)) {
            return;
        }
        let ram_is_apart = self.select_memory_type(u32::MAX, MemoryKind::Upload).is_ok_and(|(t, _)| t != memory_type);
        if !ram_is_apart {
            return;
        }
        let asked = self.mapped.asked_after_start.fetch_add(1, Ordering::Relaxed) + 1;
        if should_log_fallback(asked) {
            tracing::error!(target: "vesuvite_gpu_vk::memory", asked, "mapped card memory asked of the driver after the start");
        }
    }

    pub(super) fn mapped_stats(&self) -> MappedCardStats {
        self.mapped.stats(&self.slabs.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub(crate) fn is_on_card(&self, kind: MemoryKind) -> bool {
        is_card_place(kind, self.rebar_mem_type.is_some())
    }
}

#[cfg(test)]
#[path = "mapped_tests.rs"]
mod tests;

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use ash::vk;
use vesuvite_gpu_abi::{
    BackendError, BackendResult, FenceHandle, HeapId, MemoryKind, MemoryPool, QueueKind,
    StreamedAllocInfo, StreamedStats, VideoMemoryInfo, VkMemoryStats,
};

use super::device::{Submit2, VkDevice};

mod address_class;
mod dedicated;
mod graphics_heap;
mod import;
#[cfg(target_os = "linux")]
mod low_addresses;
mod manager;
mod mapped;
mod placed;
mod sparse_binds;
mod streamed_trace;
mod tlsf;
#[cfg(test)]
mod tests;

pub(crate) use address_class::AddressClass;
#[cfg(test)]
pub(crate) use address_class::Way;
use dedicated::DedicatedBooks;
use mapped::{MappedBlock, MappedBooks};
use tlsf::*;

pub(crate) use manager::blocks_made_and_given_back;
pub(crate) use mapped::DESCRIPTOR_BUFFER_USAGE;
pub(crate) use placed::placed_maps_usable;

const BUFFER_SLAB_SIZE: u64 = 128 << 20;
const BUFFER_SLAB_SIZE_MEDIUM: u64 = 32 << 20;
const BUFFER_SLAB_SIZE_SMALL: u64 = 16 << 20;
const STREAMED_LARGE_BLOCK: u64 = vesuvite_gpu_abi::STREAMED_BLOCK;
const STREAMED_SMALL_BLOCK: u64 = 16 << 20;
const STREAMED_SMALL_THRESHOLD: u64 = 128 << 10;
const SPARSE_TILE_BYTES: u64 = 64 << 10;
const REBAR_MIN_HEAP_BYTES: u64 = 1024 * 1024 * 1024;

const TLSF_FL_COUNT: usize = 64;
const TLSF_SL_LOG2: usize = 3;
const TLSF_SL_COUNT: usize = 1 << TLSF_SL_LOG2;
const TLSF_BIN_COUNT: usize = TLSF_FL_COUNT * TLSF_SL_COUNT;
const NODE_NONE: u32 = u32::MAX;

const BUCKET_GENERAL: u8 = 0;
const BUCKET_STREAMED_LARGE: u8 = 1;
const BUCKET_STREAMED_SMALL: u8 = 2;
/// General slabs at addresses of the driver's, where way L keeps the others below 64 GiB ([`AddressClass`]).
const BUCKET_GENERAL_DRIVERS: u8 = u8::MAX;
/// The first of the [`MappedBlock`] buckets, one each.
const BUCKET_MAPPED: u8 = 3;

#[derive(Clone, Copy, Debug)]
pub struct AllocToken {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    pub size: u64,
    pub mapped: Option<*mut u8>,
    pub slab_id: Option<u64>,
    /// The only image this memory may hold is the one it was made for.
    pub dedicated: bool,
    pub pool: MemoryPool,
    pub kind: MemoryKind,
}

unsafe impl Send for AllocToken {}
unsafe impl Sync for AllocToken {}

#[derive(Clone, Copy, Debug)]
pub struct HeapEntry {
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub kind: MemoryKind,
    pub pool: MemoryPool,
    pub mapped: Option<*mut u8>,
    pub memory_type: u32,
}

unsafe impl Send for HeapEntry {}
unsafe impl Sync for HeapEntry {}

struct Slab {
    memory: vk::DeviceMemory,
    size: u64,
    memory_type: u32,
    mapped: Option<*mut u8>,
    bda: bool,
    bucket: u8,
    free_list: TlsfFreeList,
    used_bytes: u64,
    alloc_count: u32,
}

unsafe impl Send for Slab {}

impl Slab {
    fn new(
        memory: vk::DeviceMemory,
        size: u64,
        memory_type: u32,
        mapped: Option<*mut u8>,
        bda: bool,
        bucket: u8,
    ) -> Self {
        Self {
            memory,
            size,
            memory_type,
            mapped,
            bda,
            bucket,
            free_list: TlsfFreeList::new(size),
            used_bytes: 0,
            alloc_count: 0,
        }
    }

    fn try_alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        let aligned = self.free_list.try_alloc(size, align)?;
        self.used_bytes += size;
        self.alloc_count += 1;
        Some(aligned)
    }

    fn free_range(&mut self, offset: u64, size: u64) {
        self.free_list.free_range(offset, size);
        self.used_bytes = self.used_bytes.saturating_sub(size);
        self.alloc_count = self.alloc_count.saturating_sub(1);
    }
}

struct SlabPoolInner {
    next_slab_id: u64,
    slabs: HashMap<u64, Slab>,
    by_bucket: HashMap<(u32, bool, bool, u8), Vec<u64>>,
}

struct HeapSlot {
    generation: u32,
    entry: Option<HeapEntry>,
}

struct HeapTableInner {
    slots: Vec<HeapSlot>,
    free: Vec<u32>,
}

impl HeapTableInner {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
        }
    }

    fn insert(&mut self, entry: HeapEntry) -> HeapId {
        if let Some(index) = self.free.pop() {
            let slot = &mut self.slots[index as usize];
            slot.entry = Some(entry);
            HeapId::from_parts(index, slot.generation)
        } else {
            let index = self.slots.len() as u32;
            self.slots.push(HeapSlot {
                generation: 1,
                entry: Some(entry),
            });
            HeapId::from_parts(index, 1)
        }
    }

    fn get(&self, id: HeapId) -> Option<HeapEntry> {
        let slot = self.slots.get(id.index() as usize)?;
        if slot.generation == id.generation() {
            slot.entry
        } else {
            None
        }
    }

    fn remove(&mut self, id: HeapId) -> Option<HeapEntry> {
        let index = id.index() as usize;
        let slot = self.slots.get_mut(index)?;
        if slot.generation != id.generation() {
            return None;
        }
        let entry = slot.entry.take()?;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free.push(id.index());
        Some(entry)
    }
}

/// Live bytes per pool, split by whether the memory sits on the card or in host (PC) memory.
#[derive(Default)]
struct PoolBooks {
    card: [AtomicU64; MemoryPool::COUNT],
    pc: [AtomicU64; MemoryPool::COUNT],
}

impl PoolBooks {
    fn table(&self, on_card: bool) -> &[AtomicU64; MemoryPool::COUNT] {
        if on_card { &self.card } else { &self.pc }
    }

    fn add(&self, on_card: bool, pool: MemoryPool, bytes: u64) {
        self.table(on_card)[pool as usize].fetch_add(bytes, Ordering::Relaxed);
    }

    fn sub(&self, on_card: bool, pool: MemoryPool, bytes: u64) {
        self.table(on_card)[pool as usize].fetch_sub(bytes, Ordering::Relaxed);
    }

    fn read(&self, on_card: bool) -> [u64; MemoryPool::COUNT] {
        std::array::from_fn(|i| self.table(on_card)[i].load(Ordering::Relaxed))
    }
}

/// Host imports made and not released: how many and their bytes.
#[derive(Default)]
struct ImportBooks {
    count: AtomicU64,
    bytes: AtomicU64,
}

impl ImportBooks {
    fn note(&self, bytes: u64) {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    fn release(&self, bytes: u64) {
        self.count.fetch_sub(1, Ordering::Relaxed);
        self.bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    fn read(&self) -> (u64, u64) {
        (self.count.load(Ordering::Relaxed), self.bytes.load(Ordering::Relaxed))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SlabTotals {
    count: u64,
    bytes: u64,
    used_bytes: u64,
    spare_count: u64,
    spare_bytes: u64,
    /// `VkMemoryStats::slab_groups`.
    groups: [[u64; 2]; vesuvite_gpu_abi::SLAB_GROUPS.len()],
}

impl SlabTotals {
    /// A slab with no allocation left is spare: kept for reuse, holding its whole size. `on_card` says it of a memory type.
    fn of<'a>(slabs: impl IntoIterator<Item = &'a Slab>, on_card: impl Fn(u32) -> bool) -> Self {
        slabs.into_iter().fold(Self::default(), |mut t, slab| {
            let group = match slab.bucket {
                _ if !on_card(slab.memory_type) => 5,
                BUCKET_GENERAL | BUCKET_GENERAL_DRIVERS => usize::from(!slab.bda),
                BUCKET_STREAMED_SMALL => 2,
                BUCKET_STREAMED_LARGE => 3,
                BUCKET_MAPPED.. => 4,
            };
            t.groups[group][0] += slab.size;
            t.groups[group][1] += slab.used_bytes;
            t.count += 1;
            t.bytes += slab.size;
            t.used_bytes += slab.used_bytes;
            if slab.alloc_count == 0 {
                t.spare_count += 1;
                t.spare_bytes += slab.size;
            }
            t
        })
    }
}

#[derive(Default)]
struct BridgeSemPool {
    free: Vec<(vk::Semaphore, Option<(FenceHandle, u64)>)>,
    parked: Vec<vk::Semaphore>,
    created: u64,
    reused: u64,
}

pub struct MemoryManager {
    device: Arc<VkDevice>,
    bridge_sems: Mutex<BridgeSemPool>,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    rebar_mem_type: Option<u32>,
    way: OnceLock<address_class::Way>,
    slabs: Mutex<SlabPoolInner>,
    heaps: RwLock<HeapTableInner>,
    pools: PoolBooks,
    imports: ImportBooks,
    streamed_heaps_bytes: AtomicU64,
    streamed_taken_bytes: AtomicU64,
    streamed_block_count: AtomicU64,
    streamed_pooled_bytes: AtomicU64,
    dedicated: DedicatedBooks,
    graphics: graphics_heap::GraphicsBooks,
    mapped: MappedBooks,
}

impl Drop for MemoryManager {
    fn drop(&mut self) {
        self.destroy_vk_children();
    }
}

impl MemoryManager {
    // Idempotent (bridge semaphores, heaps and slabs are taken); the device must be idle and alive, and every buffer and image bound to this memory already destroyed.
    pub(crate) fn destroy_vk_children(&self) {
        let Some(_alive) = self.device.try_live_read() else {
            return;
        };
        if let Ok(mut pool) = self.bridge_sems.lock() {
            let pool = &mut *pool;
            for sem in pool.free.drain(..).map(|(s, _)| s).chain(pool.parked.drain(..)) {
                unsafe { self.device.raw.destroy_semaphore(sem, None) };
            }
        }
        self.destroy_graphics_holder();
        if let Ok(mut heaps) = self.heaps.write() {
            for slot in &mut heaps.slots {
                if let Some(entry) = slot.entry.take() {
                    unsafe {
                        if entry.mapped.is_some() {
                            self.device.raw.unmap_memory(entry.memory);
                        }
                        self.device.free_memory(entry.memory);
                    }
                }
            }
        }
        if let Ok(mut guard) = self.slabs.lock() {
            for (_, slab) in guard.slabs.drain() {
                unsafe {
                    if slab.mapped.is_some() {
                        self.device.raw.unmap_memory(slab.memory);
                    }
                    self.device.free_memory(slab.memory);
                }
            }
        }
    }
}

/// Says that a driver asked for card addresses and got none, because libdrm's own functions were not found. For where a device could not be made: from [`MemoryManager::new`] on it is said anyway.
pub fn say_lost_addresses() {
    #[cfg(target_os = "linux")]
    low_addresses::say_lost();
}

/// Whether the CPU can write so much of the card's memory in place that blocks of it are taken at start. A small window alone, as a card has without resizable BAR, does not count.
pub(crate) fn maps_card_memory(device: &VkDevice) -> bool {
    // SAFETY: a question about a device that is alive.
    let props = unsafe { device.instance.instance.get_physical_device_memory_properties(device.instance.physical_device) };
    detect_rebar_memory_type(&props).is_some()
}

fn detect_rebar_memory_type(mem_props: &vk::PhysicalDeviceMemoryProperties) -> Option<(u32, u64)> {
    use vk::MemoryPropertyFlags as F;
    let required = F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT;
    let forbidden =
        F::PROTECTED | F::DEVICE_UNCACHED_AMD | F::DEVICE_COHERENT_AMD | F::LAZILY_ALLOCATED;
    let count = (mem_props.memory_type_count as usize).min(mem_props.memory_types.len());
    let heap_count = (mem_props.memory_heap_count as usize).min(mem_props.memory_heaps.len());
    let mut best: Option<(u32, u64, bool)> = None;
    for idx in 0..count {
        let mt = mem_props.memory_types[idx];
        if !mt.property_flags.contains(required) || mt.property_flags.intersects(forbidden) {
            continue;
        }
        let heap_idx = mt.heap_index as usize;
        if heap_idx >= heap_count {
            continue;
        }
        let heap_size = mem_props.memory_heaps[heap_idx].size;
        if heap_size < REBAR_MIN_HEAP_BYTES {
            continue;
        }
        let uncached = !mt.property_flags.contains(F::HOST_CACHED);
        let replace = match best {
            None => true,
            Some((_, best_size, best_uncached)) => {
                (uncached && !best_uncached)
                    || (uncached == best_uncached && heap_size > best_size)
            }
        };
        if replace {
            best = Some((idx as u32, heap_size, uncached));
        }
    }
    best.map(|(idx, size, _)| (idx, size))
}

pub(crate) fn select_memory_type_from_props(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    rebar_mem_type: Option<u32>,
    type_bits: u32,
    kind: MemoryKind,
) -> BackendResult<(u32, bool)> {
    use vk::MemoryPropertyFlags as F;
    if kind == MemoryKind::UploadCard
        && let Some(idx) = rebar_mem_type
        && idx < mem_props.memory_type_count
        && (type_bits & (1u32 << idx)) != 0
    {
        return Ok((idx, true));
    }
    let prefs: &[(F, F)] = match kind {
        MemoryKind::Card => &[
            (F::DEVICE_LOCAL, F::HOST_VISIBLE),
            (F::DEVICE_LOCAL, F::empty()),
            (F::empty(), F::empty()),
        ],
        MemoryKind::CardMapped => &[
            (
                F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT,
                F::empty(),
            ),
            (F::HOST_VISIBLE | F::HOST_COHERENT, F::HOST_CACHED),
            (F::HOST_VISIBLE | F::HOST_COHERENT, F::empty()),
            (F::HOST_VISIBLE, F::empty()),
        ],
        MemoryKind::Upload | MemoryKind::UploadCard => &[
            (
                F::HOST_VISIBLE | F::HOST_COHERENT,
                F::DEVICE_LOCAL | F::HOST_CACHED,
            ),
            (F::HOST_VISIBLE | F::HOST_COHERENT, F::DEVICE_LOCAL),
            (F::HOST_VISIBLE | F::HOST_COHERENT, F::HOST_CACHED),
            (F::HOST_VISIBLE | F::HOST_COHERENT, F::empty()),
            (F::HOST_VISIBLE, F::empty()),
        ],
        MemoryKind::ReadBack | MemoryKind::Shared => &[
            (
                F::HOST_VISIBLE | F::HOST_CACHED | F::HOST_COHERENT,
                F::empty(),
            ),
            (F::HOST_VISIBLE | F::HOST_COHERENT, F::empty()),
        ],
    };

    let count = mem_props.memory_type_count;
    for &(required, forbidden) in prefs {
        for idx in 0..count {
            if (type_bits & (1u32 << idx)) == 0 {
                continue;
            }
            let flags = mem_props.memory_types[idx as usize].property_flags;
            if flags.contains(required) && !flags.intersects(forbidden) {
                return Ok((idx, flags.contains(F::HOST_VISIBLE)));
            }
        }
    }

    Err(BackendError::OutOfMemory(format!(
        "no matching Vulkan memory type for {kind:?} (bits=0x{type_bits:x})"
    )))
}

#[inline]
fn wants_mapping(kind: MemoryKind) -> bool {
    matches!(
        kind,
        MemoryKind::Upload
            | MemoryKind::UploadCard
            | MemoryKind::ReadBack
            | MemoryKind::Shared
            | MemoryKind::CardMapped
    )
}

#[inline]
fn is_card_place(kind: MemoryKind, has_rebar: bool) -> bool {
    matches!(kind, MemoryKind::Card | MemoryKind::CardMapped)
        || (kind == MemoryKind::UploadCard && has_rebar)
}

#[inline]
pub(crate) fn align_up(value: u64, align: u64) -> u64 {
    if align <= 1 {
        return value;
    }
    if align.is_power_of_two() {
        (value + align - 1) & !(align - 1)
    } else {
        value.div_ceil(align) * align
    }
}

#[inline]
pub(crate) fn vk_err(result: vk::Result, context: &str) -> BackendError {
    match result {
        vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
            BackendError::OutOfMemory(format!("{context}: {result:?}"))
        }
        vk::Result::ERROR_DEVICE_LOST => BackendError::DeviceLost(format!("{context}: {result:?}")),
        _ => BackendError::Driver {
            code: i64::from(result.as_raw()),
            message: format!("{context}: {result:?}"),
        },
    }
}

#[cfg(test)]
mod host_read_coherence_tests {
    use super::*;
    use vk::MemoryPropertyFlags as F;

    fn props(types: &[F]) -> vk::PhysicalDeviceMemoryProperties {
        let mut p = vk::PhysicalDeviceMemoryProperties::default();
        p.memory_type_count = types.len() as u32;
        p.memory_heap_count = 1;
        p.memory_heaps[0] = vk::MemoryHeap::default().size(8u64 << 30);
        for (i, flags) in types.iter().enumerate() {
            p.memory_types[i] = vk::MemoryType::default().property_flags(*flags).heap_index(0);
        }
        p
    }

    fn pick(types: &[F], kind: MemoryKind) -> BackendResult<(u32, bool)> {
        select_memory_type_from_props(&props(types), None, u32::MAX, kind)
    }

    #[test]
    fn readback_and_shared_never_pick_a_non_coherent_type() {
        for kind in [MemoryKind::ReadBack, MemoryKind::Shared] {
            let cached_only = [F::HOST_VISIBLE | F::HOST_CACHED, F::HOST_VISIBLE];
            assert!(pick(&cached_only, kind).is_err(), "{kind:?}");
            let picked = pick(&[F::HOST_VISIBLE | F::HOST_CACHED, F::HOST_VISIBLE | F::HOST_COHERENT], kind);
            assert_eq!(picked.unwrap(), (1, true), "{kind:?}");
        }
    }

    #[test]
    fn readback_prefers_cached_coherent_over_uncached_coherent() {
        let types = [F::HOST_VISIBLE | F::HOST_COHERENT, F::HOST_VISIBLE | F::HOST_CACHED | F::HOST_COHERENT];
        assert_eq!(pick(&types, MemoryKind::ReadBack).unwrap(), (1, true));
    }

    #[test]
    fn readback_skips_a_coherent_type_the_buffer_cannot_use() {
        let types = [F::HOST_VISIBLE | F::HOST_CACHED | F::HOST_COHERENT, F::HOST_VISIBLE | F::HOST_COHERENT];
        let picked = select_memory_type_from_props(&props(&types), None, 0b10, MemoryKind::ReadBack);
        assert_eq!(picked.unwrap(), (1, true));
        let none = select_memory_type_from_props(&props(&types), None, 0, MemoryKind::ReadBack);
        assert!(none.is_err());
    }
}

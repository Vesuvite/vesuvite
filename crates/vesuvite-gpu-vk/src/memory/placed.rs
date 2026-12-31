//! Placed ReBAR arenas (`VK_EXT_map_memory_placed`): one dedicated allocation of card memory the CPU maps, filled at the driver's address, then mapped whole over the title memory it stands for, so the title's writes land where the card reads; taken out with `VK_MEMORY_UNMAP_RESERVE_BIT_EXT`, which leaves the range reserved and inaccessible instead of a hole another mapping could take.

use std::collections::HashMap;
use std::sync::Mutex;

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::{BufferId, ImportedRange};

use super::*;
use crate::resource::ResourceStore;

mod shared;
#[cfg(target_os = "linux")]
pub(super) mod way_l;

/// What an arena's address and length are aligned to: the title's 64 KiB blocks, which every usable `minPlacedMemoryMapAlignment` divides.
pub(crate) const ARENA_GRANULE: u64 = 64 << 10;

/// Whether memory can be mapped at the title's addresses: the extension and VK_KHR_map_memory2 present, placed mapping and reserve-keeping unmapping supported, and the alignment a power of two that divides [`ARENA_GRANULE`].
pub(crate) fn placed_maps_usable(
    map_placed: bool,
    map_memory2: bool,
    unmap_reserve: bool,
    alignment: u64,
) -> bool {
    map_placed
        && map_memory2
        && unmap_reserve
        && alignment.is_power_of_two()
        && alignment <= ARENA_GRANULE
}

/// Whether `[at, at + len)` may be an arena with `bytes` of content: a whole number of [`ARENA_GRANULE`]s at a granule, no wider than it.
fn arena_range_ok(at: usize, len: u64, bytes: usize) -> BackendResult<()> {
    if at == 0 || len == 0 {
        return Err(BackendError::Unsupported("placed arena: empty".into()));
    }
    if at as u64 % ARENA_GRANULE != 0 || len % ARENA_GRANULE != 0 {
        return Err(BackendError::Unsupported(format!(
            "placed arena: {at:#x}+{len:#x} is not whole 64 KiB blocks"
        )));
    }
    if bytes as u64 > len {
        return Err(BackendError::Unsupported(format!(
            "placed arena: {bytes} bytes of content for {len}"
        )));
    }
    Ok(())
}

/// Where an arena's memory is mapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mapped {
    /// At the driver's address, where it was filled.
    Driver,
    /// Over its title memory.
    Title,
    /// Nowhere: unplaced, its title range left reserved.
    None,
    /// Not mapped at all: the title's own pages, which the memory has imported ([`shared`]) and which go with it.
    Imported,
}

#[derive(Clone, Copy, Debug)]
struct Rec {
    memory: vk::DeviceMemory,
    at: usize,
    len: u64,
    mapped: Mapped,
}

/// The live arenas by their store's address and buffer.
#[derive(Default)]
struct Books {
    live: HashMap<(usize, BufferId), Rec>,
}

impl Books {
    fn note(&mut self, key: (usize, BufferId), rec: Rec) {
        self.live.insert(key, rec);
    }

    /// The arena to place: its record if it is live and mapped at the driver's address or nowhere, marked over title memory.
    fn placing(&mut self, key: (usize, BufferId)) -> Option<Rec> {
        let rec = self.live.get_mut(&key)?;
        if matches!(rec.mapped, Mapped::Title | Mapped::Imported) {
            return None;
        }
        let was = *rec;
        rec.mapped = Mapped::Title;
        Some(was)
    }

    /// A mapping call that failed: where the arena is mapped after it.
    fn set(&mut self, key: (usize, BufferId), mapped: Mapped) {
        if let Some(rec) = self.live.get_mut(&key) {
            rec.mapped = mapped;
        }
    }

    /// The arena to unplace: its record if it is over title memory, marked mapped nowhere.
    fn unplacing(&mut self, key: (usize, BufferId)) -> Option<Rec> {
        let rec = self.live.get_mut(&key)?;
        if rec.mapped != Mapped::Title {
            return None;
        }
        rec.mapped = Mapped::None;
        Some(*rec)
    }

    fn forget(&mut self, key: (usize, BufferId)) -> Option<Rec> {
        self.live.remove(&key)
    }

    /// Arenas live and their bytes.
    fn totals(&self) -> (u64, u64) {
        (
            self.live.len() as u64,
            self.live.values().map(|r| r.len).sum(),
        )
    }
}

static BOOKS: Mutex<Option<Books>> = Mutex::new(None);

fn books<R>(f: impl FnOnce(&mut Books) -> R) -> R {
    f(BOOKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Books::default))
}

fn key(resources: &ResourceStore, buffer: BufferId) -> (usize, BufferId) {
    (std::ptr::from_ref(resources) as usize, buffer)
}

static NOT_AT_ADDRESS: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.fixed_memory", "not_at_address").what("tries to make memory at a card address that failed, whatever the reason");

/// A buffer at a chosen card address and the memory under it.
pub(super) struct FixedParts {
    pub(super) buffer: vk::Buffer,
    pub(super) memory: vk::DeviceMemory,
    pub(super) memory_type: u32,
    pub(super) kind: MemoryKind,
    /// The card address the driver gave the buffer.
    pub(super) card: u64,
}

/// A buffer the title's memory of every kind can live in, over `len` bytes; `at` asks the driver for its card address.
pub(super) fn title_buffer(dev: &VkDevice, len: u64, at: Option<u64>) -> Result<vk::Buffer, vk::Result> {
    title_buffer_over(dev, len, at, vk::ExternalMemoryHandleTypeFlags::empty())
}

/// The creation flags of a buffer that asks for a card address, or does not.
fn wish_flags(at: Option<u64>) -> vk::BufferCreateFlags {
    if at.is_some() { vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY } else { vk::BufferCreateFlags::empty() }
}

/// [`title_buffer`] for memory imported as `from`, if that is not empty.
fn title_buffer_over(dev: &VkDevice, len: u64, at: Option<u64>, from: vk::ExternalMemoryHandleTypeFlags) -> Result<vk::Buffer, vk::Result> {
    let families = dev.buffer_sharing_families();
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(from);
    let mut info = vk::BufferCreateInfo::default().size(len).usage(arena_buffer_usage(dev)).flags(wish_flags(at));
    if !from.is_empty() {
        info = info.push_next(&mut external);
    }
    info = match families {
        Some(ref families) => info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(families),
        None => info.sharing_mode(vk::SharingMode::EXCLUSIVE),
    };
    let mut ask = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(at.unwrap_or(0));
    if at.is_some() {
        info = info.push_next(&mut ask);
    }
    unsafe { dev.raw.create_buffer(&info, None) }
}

fn arena_buffer_usage(dev: &VkDevice) -> vk::BufferUsageFlags {
    let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        | vk::BufferUsageFlags::UNIFORM_BUFFER
        | vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::INDIRECT_BUFFER
        | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
        | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;
    if dev.caps.raytracing_tier > 0 {
        usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
    }
    usage
}

/// What fixed memory at `at` is counted as.
fn fixed_pool(at: u64) -> MemoryPool {
    if vesuvite_gpu_abi::address_map::PIECES.holds(at, 1) { MemoryPool::Geometry } else { MemoryPool::Copies }
}

impl MemoryManager {
    /// [`ARENA_GRANULE`] when arenas can be made: the extension enabled and a ReBAR memory type.
    pub fn placed_arena_alignment(&self) -> Option<u64> {
        (self.device.ext_map_memory2.is_some()
            && self.device.placed_map_alignment != 0
            && self.rebar_mem_type.is_some())
        .then_some(ARENA_GRANULE)
    }

    /// Arenas live and their bytes.
    pub fn placed_arena_totals(&self) -> (u64, u64) {
        books(|b| b.totals())
    }

    pub fn create_placed_arena(
        &self,
        resources: &ResourceStore,
        at: *mut u8,
        len: u64,
        bytes: &[u8],
    ) -> BackendResult<ImportedRange> {
        if self.placed_arena_alignment().is_none() {
            return Err(BackendError::Unsupported(
                "placed arena: VK_EXT_map_memory_placed over ReBAR".into(),
            ));
        }
        arena_range_ok(at as usize, len, bytes.len())?;
        let Some(mem_type) = self.rebar_mem_type else {
            return Err(BackendError::Unsupported(
                "placed arena: no ReBAR memory type".into(),
            ));
        };
        let dev = &self.device;
        let raw = &dev.raw;
        let buffer = title_buffer(dev, len, None)
            .map_err(|e| vk_err(e, "vkCreateBuffer(placed arena)"))?;
        let destroy_buffer = || unsafe { raw.destroy_buffer(buffer, None) };
        let req = unsafe { raw.get_buffer_memory_requirements(buffer) };
        if req.size > len
            || req.memory_type_bits & (1 << mem_type) == 0
            || len % req.alignment.max(1) != 0
        {
            destroy_buffer();
            return Err(BackendError::Unsupported(format!(
                "placed arena: the buffer wants {} bytes of types {:#x}, the arena is {len} of type {mem_type}",
                req.size, req.memory_type_bits
            )));
        }
        let (memory, mapped) = match self.alloc_raw_memory(
            MemoryPool::Copies,
            len,
            mem_type,
            true,
            true,
            manager::MemoryPriority::of_allocation(MemoryKind::CardMapped, MemoryPool::Copies),
            None,
        ) {
            Ok(made) => made,
            Err(e) => {
                destroy_buffer();
                return Err(e);
            }
        };
        let free_memory = || unsafe { self.device.free_memory(memory) };
        let Some(driver) = mapped else {
            destroy_buffer();
            free_memory();
            return Err(BackendError::Unsupported(
                "placed arena: the memory could not be mapped".into(),
            ));
        };
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), driver, bytes.len());
            std::ptr::write_bytes(driver.add(bytes.len()), 0, len as usize - bytes.len());
        }
        if let Err(e) = unsafe { raw.bind_buffer_memory(buffer, memory, 0) } {
            destroy_buffer();
            free_memory();
            return Err(vk_err(e, "vkBindBufferMemory(placed arena)"));
        }
        let gpu_va = unsafe {
            raw.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        self.record_alloc(MemoryKind::CardMapped, MemoryPool::Copies, len);
        let token = AllocToken {
            memory,
            offset: 0,
            size: len,
            mapped: None,
            slab_id: None,
            dedicated: false,
            pool: MemoryPool::Copies,
            kind: MemoryKind::CardMapped,
        };
        let id = resources.register_imported_buffer(buffer, token, gpu_va, at, len);
        books(|b| {
            b.note(
                key(resources, id),
                Rec {
                    memory,
                    at: at as usize,
                    len,
                    mapped: Mapped::Driver,
                },
            )
        });
        Ok(ImportedRange {
            buffer: id,
            gpu_va,
            len,
        })
    }

    pub fn place_arena(&self, resources: &ResourceStore, buffer: BufferId) -> BackendResult<()> {
        let k = key(resources, buffer);
        let Some(rec) = books(|b| b.placing(k)) else {
            return Err(BackendError::Unsupported(format!(
                "placed arena: {buffer:?} is no arena to place"
            )));
        };
        if rec.mapped == Mapped::Driver {
            unsafe { self.device.raw.unmap_memory(rec.memory) };
        }
        self.map_at(rec.memory, rec.at).inspect_err(|_| books(|b| b.set(k, Mapped::None)))
    }

    /// Maps the whole of `memory` at `at`, over a range the caller reserved.
    fn map_at(&self, memory: vk::DeviceMemory, at: usize) -> BackendResult<()> {
        let Some(map2) = self.device.ext_map_memory2.as_ref() else {
            return Err(BackendError::Unsupported("placed mapping: VK_EXT_map_memory_placed".into()));
        };
        let mut placed = vk::MemoryMapPlacedInfoEXT::default().placed_address(at as *mut std::ffi::c_void);
        let info = vk::MemoryMapInfoKHR::default()
            .flags(vk::MemoryMapFlags::PLACED_EXT)
            .memory(memory)
            .offset(0)
            .size(vk::WHOLE_SIZE)
            .push_next(&mut placed);
        let mut out = std::ptr::null_mut();
        let result = unsafe { (map2.fp().map_memory2_khr)(map2.device(), &info, &mut out) };
        result.result().map_err(|e| vk_err(e, "vkMapMemory2KHR(placed)"))?;
        if out as usize != at {
            unsafe { self.device.raw.unmap_memory(memory) };
            return Err(BackendError::Unsupported(format!("placed mapping: mapped at {out:p}, not at the title address {at:#x}")));
        }
        Ok(())
    }

    /// The memory and buffer of a fixed range, bound: `lead` bytes of memory, then the buffer's `len`; `at` asks for the buffer's card address (capture replay, as PengVIn's `vk/arena.rs` places its heaps).
    pub(super) fn fixed_parts(&self, lead: u64, len: u64, kind: MemoryKind, pool: MemoryPool, at: Option<u64>) -> BackendResult<FixedParts> {
        self.fixed_parts_with(lead, len, kind, pool, at, |info| self.device.allocate_memory(info, format_args!("fixed memory of pool {pool:?}")))
    }

    /// [`Self::fixed_parts`], its memory from `allocate`.
    pub(super) fn fixed_parts_with(
        &self,
        lead: u64,
        len: u64,
        kind: MemoryKind,
        pool: MemoryPool,
        at: Option<u64>,
        allocate: impl FnOnce(&vk::MemoryAllocateInfo<'_>) -> Result<vk::DeviceMemory, vk::Result>,
    ) -> BackendResult<FixedParts> {
        let dev = &self.device;
        let raw = &dev.raw;
        let buffer = title_buffer(dev, len, at).map_err(|e| vk_err(e, "vkCreateBuffer(fixed)"))?;
        let made = (|| {
            let req = unsafe { raw.get_buffer_memory_requirements(buffer) };
            let align = req.alignment.max(1);
            if req.size > len || !len.is_multiple_of(align) || !lead.is_multiple_of(align) {
                return Err(BackendError::Unsupported(format!("fixed memory: the buffer wants {} bytes on {} for {len} at {lead}", req.size, req.alignment)));
            }
            let memory_type = if kind == MemoryKind::CardMapped {
                self.rebar_mem_type
                    .filter(|&t| req.memory_type_bits & (1 << t) != 0)
                    .ok_or_else(|| BackendError::Unsupported("fixed memory: no card memory the CPU can map".into()))?
            } else {
                self.select_memory_type(req.memory_type_bits, kind)?.0
            };
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut priority = vk::MemoryPriorityAllocateInfoEXT::default().priority(manager::MemoryPriority::of_allocation(kind, pool).value());
            let mut info = vk::MemoryAllocateInfo::default().allocation_size(lead + len).memory_type_index(memory_type);
            // The address is asked of the buffer alone: NVIDIA refuses (out of device memory) one asked of its memory too.
            if at.is_some() {
                flags = flags.flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS | vk::MemoryAllocateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY);
            }
            info = info.push_next(&mut flags);
            if dev.has_memory_priority {
                info = info.push_next(&mut priority);
            }
            let memory = allocate(&info).map_err(|e| vk_err(e, "vkAllocateMemory(fixed)"))?;
            if let Err(e) = unsafe { raw.bind_buffer_memory(buffer, memory, lead) } {
                unsafe { self.device.free_memory(memory) };
                return Err(vk_err(e, "vkBindBufferMemory(fixed)"));
            }
            let card = unsafe { raw.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
            Ok(FixedParts { buffer, memory, memory_type, kind, card })
        })();
        made.inspect_err(|_| unsafe { raw.destroy_buffer(buffer, None) })
    }

    /// [`Self::fixed_parts`] at card address `at`, by the device's [`Way`](address_class::Way). The normal way that fails gives memory at the driver's own address (why is said; the caller compares and counts); every other way gives `at` or an error.
    fn fixed_parts_or_elsewhere(&self, at: u64, len: u64, kind: MemoryKind, pool: MemoryPool) -> BackendResult<FixedParts> {
        let asked = self.device.has_capture_replay.then_some(at);
        #[cfg(target_os = "linux")]
        let made = way_l::at_title_address(self.way(), &way_l::OnDevice { memory: self, at, len, kind, pool, a_try: false }, at);
        #[cfg(not(target_os = "linux"))]
        let made = self.fixed_parts(0, len, kind, pool, asked);
        match made {
            Err(error) if asked.is_some() && matches!(self.way(), address_class::Way::Normal { .. }) => {
                let failed = NOT_AT_ADDRESS.hit();
                if should_warn_pow2(failed) {
                    tracing::warn!(at = format_args!("{at:#x}"), len, ?kind, %error, failed, "fixed memory: not made at the card address asked for, trying the driver's own (said at each count that doubles)");
                }
                self.fixed_parts(0, len, kind, pool, None)
            }
            made => made,
        }
    }

    /// `HostBackend::create_fixed`.
    pub fn create_fixed(&self, resources: &ResourceStore, at: *mut u8, len: u64, kind: MemoryKind) -> BackendResult<ImportedRange> {
        if !matches!(kind, MemoryKind::Card | MemoryKind::CardMapped | MemoryKind::Shared) {
            return Err(BackendError::InvalidArgument(format!("fixed memory: {kind:?} is neither card memory nor RAM")));
        }
        arena_range_ok(at as usize, len, 0)?;
        let raw = &self.device.raw;
        let pool = fixed_pool(at as u64);
        if kind != MemoryKind::Card && self.device.placed_map_alignment == 0 {
            return self.create_shared(resources, at, len, kind, pool);
        }
        let FixedParts { buffer, memory, card: gpu_va, .. } = self.fixed_parts_or_elsewhere(at as u64, len, kind, pool)?;
        let cpu_side = kind != MemoryKind::Card;
        if cpu_side && let Err(e) = self.map_at(memory, at as usize) {
            unsafe {
                raw.destroy_buffer(buffer, None);
                self.device.free_memory(memory);
            }
            return Err(e);
        }
        self.record_alloc(kind, pool, len);
        let token = AllocToken { memory, offset: 0, size: len, mapped: None, slab_id: None, dedicated: false, pool, kind };
        let id = resources.register_buffer_over(buffer, Some(token), pool, gpu_va, cpu_side.then_some(at), len);
        if !cpu_side {
            resources.zero_first(id);
        }
        let mapped = if cpu_side { Mapped::Title } else { Mapped::None };
        books(|b| b.note(key(resources, id), Rec { memory, at: at as usize, len, mapped }));
        Ok(ImportedRange { buffer: id, gpu_va, len })
    }

    /// `HostBackend::release_fixed`: as an arena over title memory goes.
    pub fn release_fixed(&self, resources: &ResourceStore, buffer: BufferId) {
        self.release_placed_arena(resources, buffer);
    }

    pub fn unplace_arena(&self, resources: &ResourceStore, buffer: BufferId) -> bool {
        let Some(map2) = self.device.ext_map_memory2.as_ref() else {
            return false;
        };
        let k = key(resources, buffer);
        let Some(rec) = books(|b| b.unplacing(k)) else {
            return false;
        };
        let info = vk::MemoryUnmapInfoKHR::default()
            .flags(vk::MemoryUnmapFlagsKHR::RESERVE_EXT)
            .memory(rec.memory);
        let result = unsafe { (map2.fp().unmap_memory2_khr)(map2.device(), &info) };
        if let Err(e) = result.result() {
            books(|b| b.set(k, Mapped::Title));
            tracing::error!(
                at = format_args!("{:#x}", rec.at),
                len = rec.len,
                ?e,
                "placed arena: unmapping with the range kept reserved failed"
            );
            return false;
        }
        true
    }

    /// Lets an arena go: unplaced first, keeping its range reserved, so freeing its memory never leaves a hole in title memory; one that cannot be unplaced is kept.
    pub fn release_placed_arena(&self, resources: &ResourceStore, buffer: BufferId) {
        let k = key(resources, buffer);
        self.unplace_arena(resources, buffer);
        if books(|b| b.live.get(&k).is_some_and(|r| r.mapped == Mapped::Title)) {
            tracing::error!(
                ?buffer,
                "placed arena: kept, its memory still over title memory"
            );
            return;
        }
        let Some(rec) = books(|b| b.forget(k)) else {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::error!(
                    ?buffer,
                    "placed arena: release of a buffer that is no live arena refused"
                )
            });
            return;
        };
        if rec.mapped == Mapped::Driver {
            unsafe { self.device.raw.unmap_memory(rec.memory) };
        }
        if rec.mapped == Mapped::Imported {
            self.note_import_released(rec.len);
        }
        resources.destroy_imported_buffer(buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = ARENA_GRANULE;

    #[test]
    fn placed_maps_need_every_capability_and_an_alignment_within_a_block() {
        assert!(placed_maps_usable(true, true, true, 4096));
        assert!(placed_maps_usable(true, true, true, G));
        assert!(!placed_maps_usable(false, true, true, 4096));
        assert!(!placed_maps_usable(true, false, true, 4096));
        assert!(!placed_maps_usable(true, true, false, 4096), "no unmapping that keeps the range reserved");
        assert!(!placed_maps_usable(true, true, true, 2 * G));
        assert!(!placed_maps_usable(true, true, true, 0));
        assert!(!placed_maps_usable(true, true, true, 3 * 4096));
    }

    #[test]
    fn an_arena_is_whole_blocks_at_a_block_with_no_more_content_than_room() {
        assert!(arena_range_ok(0x10_0000, G, 100).is_ok());
        assert!(arena_range_ok(0x10_0000, 3 * G, (3 * G) as usize).is_ok());
        assert!(
            arena_range_ok(0x10_1000, G, 0).is_err(),
            "a start inside a block"
        );
        assert!(
            arena_range_ok(0x10_0000, G + 4096, 0).is_err(),
            "a part of a block at the end"
        );
        assert!(arena_range_ok(0x10_0000, G, (G + 1) as usize).is_err());
        assert!(arena_range_ok(0, G, 0).is_err());
        assert!(arena_range_ok(0x10_0000, 0, 0).is_err());
    }

    #[test]
    fn an_arena_is_placed_once_unplaced_once_and_placed_again_only_after() {
        let mut b = Books::default();
        let k = (0x5eed, BufferId::from_parts(7, 1));
        let rec = Rec {
            memory: vk::DeviceMemory::null(),
            at: 0x20_0000,
            len: 2 * G,
            mapped: Mapped::Driver,
        };
        assert!(b.placing(k).is_none(), "not an arena yet");
        b.note(k, rec);
        assert_eq!(b.totals(), (1, 2 * G));
        assert_eq!(
            b.placing(k).map(|r| r.mapped),
            Some(Mapped::Driver),
            "the driver's mapping goes first"
        );
        assert!(b.placing(k).is_none(), "placed already");
        assert_eq!(b.unplacing(k).map(|r| r.at), Some(0x20_0000));
        assert!(
            b.unplacing(k).is_none(),
            "unplaced already: nothing to unmap"
        );
        assert_eq!(
            b.placing(k).map(|r| r.mapped),
            Some(Mapped::None),
            "placed again from nowhere"
        );
        b.set(k, Mapped::None);
        assert!(
            b.unplacing(k).is_none(),
            "a placing that failed left nothing over title memory"
        );
        assert!(b.placing(k).is_some());
        assert!(b.unplacing(k).is_some());
        b.set(k, Mapped::Title);
        assert!(
            b.unplacing(k).is_some(),
            "an unmapping that failed leaves it over title memory, to be unmapped again"
        );
        b.set(k, Mapped::Imported);
        assert!(b.placing(k).is_none() && b.unplacing(k).is_none(), "the title's own pages: never mapped, so never unmapped");
        assert!(b.forget(k).is_some());
        assert!(b.forget(k).is_none());
        assert_eq!(b.totals(), (0, 0));
    }
}

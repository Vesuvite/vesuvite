//! Buffers asked for at an address: made, looked at and freed. Nothing is ever submitted to the card.

use ash::vk;

use crate::cpu;
use crate::gpu::{Gpu, failed};
use crate::needs::{Offers, SAMPLERS, SLOTS, WINDOWS};
use crate::ranges::{Kind, MIB, POOL_AT, Range};
use crate::verdict::{Outcome, Wish};

pub const LEN: u64 = 2 * MIB;
/// Memory asked for at an address starts on this: RADV puts large memory on no finer grid.
const GRID: u64 = 2 * MIB;

pub struct Device<'a> {
    pub gpu: &'a Gpu,
    pub raw: ash::Device,
    /// `VK_EXT_external_memory_host`, where it is there.
    pub host_memory: Option<ash::ext::external_memory_host::Device>,
    map2: Option<ash::khr::map_memory2::Device>,
    descriptor_buffer: Option<ash::ext::descriptor_buffer::Device>,
    /// Whether an address may be asked for.
    capture: bool,
    /// The queue's family, where it can compute.
    pub computes: Option<u32>,
}

/// A buffer and its memory; freed when dropped.
pub struct Made<'a> {
    raw: &'a ash::Device,
    buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    bytes: u64,
    pub at: u64,
    pub place: &'static str,
}

impl<'a> Made<'a> {
    /// `buffer`, still without memory.
    pub fn of(raw: &'a ash::Device, buffer: vk::Buffer) -> Self {
        Self { raw, buffer, memory: vk::DeviceMemory::null(), bytes: 0, at: 0, place: "" }
    }
}

/// How an address is asked for.
#[derive(Clone, Copy)]
pub enum How {
    /// Not at all.
    Plain,
    /// Not at all, but so that it could be asked for later.
    Replayable,
    Wished(u64, Wish),
}

impl Drop for Made<'_> {
    fn drop(&mut self) {
        unsafe {
            self.raw.destroy_buffer(self.buffer, None);
            self.raw.free_memory(self.memory, None);
        }
    }
}

pub const fn usage() -> vk::BufferUsageFlags {
    use vk::BufferUsageFlags as U;
    // As vesuvite's `arena_buffer_usage`, but for ray tracing's.
    U::from_raw(
        U::STORAGE_BUFFER.as_raw() | U::TRANSFER_SRC.as_raw() | U::TRANSFER_DST.as_raw() | U::SHADER_DEVICE_ADDRESS.as_raw() | U::UNIFORM_BUFFER.as_raw()
            | U::VERTEX_BUFFER.as_raw() | U::INDEX_BUFFER.as_raw() | U::INDIRECT_BUFFER.as_raw() | U::UNIFORM_TEXEL_BUFFER.as_raw() | U::STORAGE_TEXEL_BUFFER.as_raw(),
    )
}

impl<'a> Device<'a> {
    pub fn open(gpu: &'a Gpu, offers: &Offers) -> Result<Self, String> {
        let families = unsafe { gpu.instance.get_physical_device_queue_family_properties(gpu.physical) };
        use vk::QueueFlags as Q;
        let with = |all: Q| families.iter().position(|f| f.queue_flags.contains(all));
        let family = with(Q::GRAPHICS | Q::COMPUTE).or_else(|| with(Q::GRAPHICS)).ok_or("no graphics queue")? as u32;
        let computes = families[family as usize].queue_flags.contains(Q::COMPUTE).then_some(family);
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[1.0])];
        let has: vk::PhysicalDeviceVulkan12Features = gpu.features();
        let core = gpu.core();
        let on = vk::PhysicalDeviceFeatures {
            sparse_binding: core.sparse_binding,
            sparse_residency_buffer: core.sparse_residency_buffer,
            sparse_residency_aliased: core.sparse_residency_aliased,
            ..Default::default()
        };
        let mut v12 = vk::PhysicalDeviceVulkan12Features {
            buffer_device_address: has.buffer_device_address,
            buffer_device_address_capture_replay: has.buffer_device_address_capture_replay,
            descriptor_indexing: has.descriptor_indexing,
            descriptor_binding_partially_bound: has.descriptor_binding_partially_bound,
            ..Default::default()
        };
        let placed = offers.placed.iter().all(|i| i.there);
        let mut names = Vec::new();
        let mut e_placed = vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT::default().memory_map_placed(true).memory_unmap_reserve(true);
        let mut e_buffer = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default().descriptor_buffer(true);
        let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_features(&on).push_next(&mut v12);
        if placed {
            names.extend([vk::EXT_MAP_MEMORY_PLACED_NAME.as_ptr(), ash::khr::map_memory2::NAME.as_ptr()]);
            info = info.push_next(&mut e_placed);
        }
        if offers.descriptor_buffer {
            names.push(vk::EXT_DESCRIPTOR_BUFFER_NAME.as_ptr());
            info = info.push_next(&mut e_buffer);
        }
        let host = offers.host_memory;
        if host {
            names.push(ash::ext::external_memory_host::NAME.as_ptr());
        }
        info = info.enabled_extension_names(&names);
        let raw = unsafe { gpu.instance.create_device(gpu.physical, &info, None) }.map_err(failed("vkCreateDevice"))?;
        let map2 = placed.then(|| ash::khr::map_memory2::Device::new(&gpu.instance, &raw));
        let descriptor_buffer = offers.descriptor_buffer.then(|| ash::ext::descriptor_buffer::Device::new(&gpu.instance, &raw));
        let host_memory = host.then(|| ash::ext::external_memory_host::Device::new(&gpu.instance, &raw));
        Ok(Self { gpu, raw, host_memory, map2, descriptor_buffer, capture: offers.capture_replay, computes })
    }

    pub fn may_ask(&self) -> bool {
        self.capture
    }

    /// The memory type vesuvite takes for `kind`, or the nearest.
    pub fn memory_type(&self, bits: u32, kind: Kind) -> Option<u32> {
        use vk::MemoryPropertyFlags as F;
        let mapped = F::HOST_VISIBLE | F::HOST_COHERENT;
        let first = |all: F, none: F| {
            let types = self.gpu.types().iter().enumerate();
            types.filter(|(i, t)| bits >> i & 1 != 0 && t.property_flags.contains(all) && !t.property_flags.intersects(none)).map(|(i, _)| i as u32).next()
        };
        match kind {
            Kind::Card => first(F::DEVICE_LOCAL, F::HOST_VISIBLE).or_else(|| first(F::DEVICE_LOCAL, F::empty())),
            Kind::CardMapped => {
                let whole = self.gpu.mapped_card_type().filter(|&t| bits >> t & 1 != 0);
                whole.or_else(|| first(F::DEVICE_LOCAL | mapped, F::empty())).or_else(|| first(mapped, F::empty()))
            }
            Kind::Ram => first(mapped | F::HOST_CACHED, F::DEVICE_LOCAL).or_else(|| first(mapped | F::HOST_CACHED, F::empty())).or_else(|| first(mapped, F::empty())),
        }
    }

    /// The memory type that a buffer for `usage` gets for `kind`.
    pub fn type_for(&self, usage: vk::BufferUsageFlags, kind: Kind) -> Result<u32, String> {
        let info = vk::BufferCreateInfo::default().size(LEN).usage(usage);
        let buffer = unsafe { self.raw.create_buffer(&info, None) }.map_err(failed("vkCreateBuffer"))?;
        let bits = unsafe { self.raw.get_buffer_memory_requirements(buffer) }.memory_type_bits;
        unsafe { self.raw.destroy_buffer(buffer, None) };
        self.memory_type(bits, kind).ok_or_else(|| format!("no memory type fits ({bits:#x})"))
    }

    pub fn place(&self, memory_type: u32) -> &'static str {
        use vk::MemoryPropertyFlags as F;
        let flags = self.gpu.types()[memory_type as usize].property_flags;
        match (flags.contains(F::DEVICE_LOCAL), flags.contains(F::HOST_VISIBLE)) {
            (true, true) => "card memory, CPU-visible",
            (true, false) => "card memory",
            _ => "RAM",
        }
    }

    /// A buffer with memory, at the driver's own address or asked for at one.
    fn make(&self, kind: Kind, how: How) -> Result<Made<'_>, String> {
        self.make_by(kind, how, |_, allocate| allocate())
    }

    /// As [`Self::make`]; `around` calls the driver's allocation of the bytes it is told.
    pub fn make_by(&self, kind: Kind, how: How, around: impl FnOnce(u64, &dyn Fn() -> ash::prelude::VkResult<vk::DeviceMemory>) -> ash::prelude::VkResult<vk::DeviceMemory>) -> Result<Made<'_>, String> {
        let (ask, replayable) = match how {
            How::Plain => (None, false),
            How::Replayable => (None, true),
            How::Wished(at, wish) => (Some((at, wish)), true),
        };
        let raw = &self.raw;
        let at = |wishes: [Wish; 2]| ask.filter(|(_, wish)| wishes.contains(wish)).map(|(at, _)| at);
        let mut buffer_ask = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(at([Wish::Buffer, Wish::Both]).unwrap_or(0));
        let mut info = vk::BufferCreateInfo::default().size(LEN).usage(usage());
        if replayable {
            info = info.flags(vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY);
        }
        if buffer_ask.opaque_capture_address != 0 {
            info = info.push_next(&mut buffer_ask);
        }
        let buffer = unsafe { raw.create_buffer(&info, None) }.map_err(failed("vkCreateBuffer"))?;
        let mut made = Made::of(raw, buffer);
        let needs = unsafe { raw.get_buffer_memory_requirements(buffer) };
        let memory_type = self.memory_type(needs.memory_type_bits, kind).ok_or("no memory type fits")?;
        made.place = self.place(memory_type);
        let memory_at = at([Wish::Memory, Wish::Both]);
        let into = memory_at.map_or(0, |at| at % GRID);
        made.bytes = (into + needs.size).next_multiple_of(GRID);
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        if replayable {
            flags.flags |= vk::MemoryAllocateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY;
        }
        let mut memory_ask = vk::MemoryOpaqueCaptureAddressAllocateInfo::default().opaque_capture_address(memory_at.unwrap_or(0) - into);
        let mut info = vk::MemoryAllocateInfo::default().allocation_size(made.bytes).memory_type_index(memory_type).push_next(&mut flags);
        if memory_at.is_some() {
            info = info.push_next(&mut memory_ask);
        }
        made.memory = around(made.bytes, &|| unsafe { raw.allocate_memory(&info, None) }).map_err(failed("vkAllocateMemory"))?;
        unsafe { raw.bind_buffer_memory(buffer, made.memory, into) }.map_err(failed("vkBindBufferMemory"))?;
        made.at = self.address(buffer);
        Ok(made)
    }

    pub fn address(&self, buffer: vk::Buffer) -> u64 {
        unsafe { self.raw.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) }
    }

    /// Where the driver puts memory when nobody asks.
    pub fn own_address(&self, kind: Kind, replayable: bool) -> Result<u64, String> {
        self.make(kind, if replayable { How::Replayable } else { How::Plain }).map(|made| made.at)
    }

    /// The address that came back for a buffer with memory asked for at `asked`, and where its memory lies.
    pub fn ask(&self, range: &Range, asked: u64, wish: Wish) -> (Outcome, &'static str) {
        match self.make(range.kind, How::Wished(asked, wish)) {
            Ok(made) => (Outcome::At(made.at), made.place),
            Err(why) => (Outcome::Refused(why), "none"),
        }
    }

    /// A sparse buffer without memory, asked for at `k` + the alias pool's address: the wish is always on the buffer.
    pub fn ask_sparse(&self, k: u64) -> Outcome {
        use vk::BufferCreateFlags as F;
        let mut ask = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(k + POOL_AT);
        let aliased = if self.gpu.core().sparse_residency_aliased == vk::TRUE { F::SPARSE_ALIASED } else { F::empty() };
        let flags = F::SPARSE_BINDING | F::SPARSE_RESIDENCY | aliased | F::DEVICE_ADDRESS_CAPTURE_REPLAY;
        let info = vk::BufferCreateInfo::default().size(LEN).usage(usage()).flags(flags).push_next(&mut ask);
        match unsafe { self.raw.create_buffer(&info, None) } {
            Ok(buffer) => {
                let at = self.address(buffer);
                unsafe { self.raw.destroy_buffer(buffer, None) };
                Outcome::At(at)
            }
            Err(error) => Outcome::Refused(failed("vkCreateBuffer")(error)),
        }
    }

    /// Maps memory for the CPU at the title's address, as vesuvite does for list memory and areas, with the buffer at `card` where a wish is known; writes, reads, and takes the map away with the range still kept.
    pub fn placed(&self, at: u64, kind: Kind, card: Option<(u64, Wish)>) -> Result<String, String> {
        let map2 = self.map2.as_ref().ok_or("not offered")?;
        let made = self.make(kind, card.map_or(How::Plain, |(at, wish)| How::Wished(at, wish)))?;
        if let Some((asked, _)) = card && made.at != asked {
            return Err(format!("the buffer lies at {:#x} this time", made.at));
        }
        cpu::keep(at, made.bytes).map_err(|why| format!("this process cannot keep the address: {why}"))?;
        let first = self.map_kept(map2, &made, at);
        // Windows has two ways to hold an address; the second try finds it free.
        let (result, free_first) = match first {
            Err(why) if cfg!(windows) => {
                cpu::free(at, made.bytes)?;
                (self.map_kept(map2, &made, at).map_err(|second| format!("{why}; over a free address: {second}")), true)
            }
            other => (other, false),
        };
        let kept_after = cpu::keep(at, made.bytes).is_err();
        // Held by the map's reservation, or by the check just made.
        cpu::free(at, made.bytes).map_err(|why| format!("the range is not given back: {why}"))?;
        result?;
        if !kept_after {
            return Err("works, but after unmapping the address is free for others (vesuvite needs it kept)".into());
        }
        let way = if free_first { ", over a free address alone" } else { "" };
        Ok(format!("yes, written and read by the CPU, {}{way}{}", made.place, if card.is_some() { ", card address as asked" } else { "" }))
    }

    /// Whether memory can be mapped at an address of our choice.
    pub fn maps_placed(&self) -> bool {
        self.map2.is_some()
    }

    /// Maps the whole of `memory`, `len` bytes, at `at`, and keeps the addresses: [`Self::unmap_keeping`], then [`cpu::free`]. After an error nothing is kept.
    pub fn map_over(&self, memory: vk::DeviceMemory, at: u64, len: u64) -> Result<(), String> {
        let map2 = self.map2.as_ref().ok_or("placed maps are not offered")?;
        cpu::keep(at, len).map_err(|why| format!("this process cannot keep the address: {why}"))?;
        self.map_at(map2, memory, at).or_else(|why| {
            cpu::free(at, len)?;
            // As in `placed`: Windows has two ways to hold an address.
            if cfg!(windows) { self.map_at(map2, memory, at).map_err(|second| format!("{why}; over a free address: {second}")) } else { Err(why) }
        })
    }

    /// Takes a placed map away; its addresses stay kept.
    pub fn unmap_keeping(&self, memory: vk::DeviceMemory) -> Result<(), String> {
        let map2 = self.map2.as_ref().ok_or("placed maps are not offered")?;
        let info = vk::MemoryUnmapInfoKHR { flags: vk::MemoryUnmapFlagsKHR::from_raw(1), memory, ..Default::default() };
        unsafe { (map2.fp().unmap_memory2_khr)(map2.device(), &info) }.result().map_err(failed("vkUnmapMemory2KHR (keeping the address)"))
    }

    fn map_at(&self, map2: &ash::khr::map_memory2::Device, memory: vk::DeviceMemory, at: u64) -> Result<(), String> {
        let mut placed = vk::MemoryMapPlacedInfoEXT::default().placed_address(at as *mut _);
        let info = vk::MemoryMapInfoKHR::default().flags(vk::MemoryMapFlags::PLACED_EXT).memory(memory).size(vk::WHOLE_SIZE).push_next(&mut placed);
        let mut got = std::ptr::null_mut();
        unsafe { (map2.fp().map_memory2_khr)(map2.device(), &info, &mut got) }.result().map_err(failed("vkMapMemory2KHR"))?;
        if got as u64 != at {
            unsafe { self.raw.unmap_memory(memory) };
            return Err(format!("mapped at {got:p} instead"));
        }
        Ok(())
    }

    fn map_kept(&self, map2: &ash::khr::map_memory2::Device, made: &Made<'_>, at: u64) -> Result<(), String> {
        self.map_at(map2, made.memory, at)?;
        let ends = [0, made.bytes - 8].map(|by| (at + by) as *mut u64);
        // SAFETY: both lie in the map just made, which nobody else has.
        let same = ends.iter().enumerate().all(|(i, &end)| unsafe {
            end.write_volatile(0x5a5a_1234 + i as u64);
            end.read_volatile() == 0x5a5a_1234 + i as u64
        });
        self.unmap_keeping(made.memory)?;
        if same { Ok(()) } else { Err("other bytes came back than were written".into()) }
    }

    /// Bytes of vesuvite's set of all views in a descriptor buffer, by the driver's own layout, and what it takes; `None` without descriptor buffers.
    pub fn set_bytes(&self) -> Option<Result<(u64, u64), String>> {
        use vk::DescriptorType as T;
        let ext = self.descriptor_buffer.as_ref()?;
        let limits: vk::PhysicalDeviceDescriptorBufferPropertiesEXT = self.gpu.limits();
        let kinds = [(T::SAMPLED_IMAGE, SLOTS), (T::STORAGE_IMAGE, SLOTS), (T::STORAGE_BUFFER, SLOTS), (T::UNIFORM_TEXEL_BUFFER, SLOTS), (T::SAMPLER, SAMPLERS), (T::STORAGE_TEXEL_BUFFER, SLOTS), (T::UNIFORM_BUFFER, WINDOWS)];
        let bindings: Vec<_> = kinds.iter().enumerate().map(|(i, &(ty, count))| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(ty).descriptor_count(count).stage_flags(vk::ShaderStageFlags::ALL)).collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&bindings);
        Some(unsafe { self.raw.create_descriptor_set_layout(&info, None) }.map_err(failed("vkCreateDescriptorSetLayout")).map(|layout| {
            let bytes = unsafe { ext.get_descriptor_set_layout_size(layout) };
            unsafe { self.raw.destroy_descriptor_set_layout(layout, None) };
            // Ray structures are left out of the layout: their extension is not switched on here.
            let structures = u64::from(SLOTS) * limits.acceleration_structure_descriptor_size as u64;
            (bytes + structures, limits.max_resource_descriptor_buffer_range.min(limits.max_sampler_descriptor_buffer_range))
        }))
    }
}

impl Drop for Device<'_> {
    fn drop(&mut self) {
        unsafe { self.raw.destroy_device(None) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ranges::RANGES;

    /// llvmpipe offers no addresses to ask for and ignores a wish without a word, as RADV does with one on the buffer: every path of a try runs, and none may say yes.
    #[test]
    #[ignore = "needs llvmpipe alone: VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json"]
    fn an_ignored_wish_is_never_a_yes() {
        let _alone = cpu::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::open(0).ok().expect("a device");
        assert!(gpu.name().starts_with("llvmpipe"), "not on {}", gpu.name());
        let device = Device::open(&gpu, &crate::needs::offers(&gpu)).unwrap();
        for range in &RANGES {
            for wish in [Wish::Buffer, Wish::Memory, Wish::Both] {
                let (outcome, _) = device.ask(range, range.at, wish);
                println!("{} {}: {}", range.name, wish.words(), outcome.words(range.at));
                assert!(!outcome.is_at(range.at));
            }
        }
        println!("sparse: {}", device.ask_sparse(0).words(POOL_AT));
        // llvmpipe gives an import the RAM's own address, so here the last step is a yes, with a wish and without.
        for range in RANGES.iter().filter(|r| r.kind != Kind::Card && r.at > 1 << 32) {
            let came = device.share(range, true, |_| (), |line| println!("{line}"));
            assert_eq!(came, crate::shared::Came { ram: true, pointer: true, import: true, address: true });
        }
    }
}

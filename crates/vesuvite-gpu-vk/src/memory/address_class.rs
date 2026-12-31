//! How a device's memory gets the card addresses it must have ([`Way`], found once for each device), and which addresses a memory of ours may have by its pool ([`AddressClass`]).

use super::*;

/// Our own memory with an address ends here where the driver takes its addresses from us.
pub(super) const LOW_END: u64 = 64 << 30;

/// How the title's addresses are had on a device: [`MemoryManager::way`], one answer for everybody.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Way {
    /// The driver is asked in Vulkan's own way. `tried`: it gave the address of a try; else no driver of the process ever asked us, so there is no other way and nothing was tried.
    Normal { tried: bool },
    /// Way L: the driver takes its addresses from us (`low_addresses`), and memory by a wish lay where it should.
    L,
    /// Neither gives them, because.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code, reason = "only Linux has a second way to try"))]
    Neither(String),
}

impl Way {
    /// What a refusal of the start adds where memory does not lie at the title's address.
    pub(crate) fn beside_a_refusal(&self) -> String {
        match self {
            Self::Normal { tried: false } => "the driver does not give the address, and it never asked our function for one (amdgpu_va_range_alloc), so it cannot be had through libdrm (way L) either".into(),
            Self::Normal { tried: true } => "the driver does not give the address, though it gave the one tried at the start".into(),
            Self::L => "the driver takes its addresses from us (way L), and memory by a wish lay at the one tried at the start".into(),
            Self::Neither(why) => why.clone(),
        }
    }

    /// Whether a ray structure may lie on memory at `card`: with way L only in the driver's own upper half, as RADV sets the upper 16 bits of every structure's address itself.
    pub(crate) fn may_back_rays(&self, card: u64) -> Result<(), String> {
        if *self == Self::L && card >> 48 != 0xffff {
            return Err(format!("a ray structure on memory at {card:#x}: this driver reads it at {:#x}", card | 0xffff << 48));
        }
        Ok(())
    }
}

/// Where a memory's card address lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AddressClass {
    /// Where the driver puts it.
    Drivers,
    /// Below 64 GiB, where a record of a buffer can name it.
    Below64GiB,
}

impl AddressClass {
    /// The class of a memory of `pool`, `addressed` if buffers in it are asked for their address. RADV sets the upper bits of a ray structure's address itself, and descriptor buffers have memory types with addresses of their own.
    pub(crate) const fn of(way: &Way, pool: MemoryPool, addressed: bool) -> Self {
        match pool {
            MemoryPool::RayTracing | MemoryPool::Set0 => Self::Drivers,
            _ if matches!(way, Way::L) && addressed => Self::Below64GiB,
            _ => Self::Drivers,
        }
    }

    /// The bucket of general slabs a request is cut from: without way L there is one, as there is for memory without an address.
    pub(super) const fn general_bucket(self, way: &Way, addressed: bool) -> u8 {
        match self {
            Self::Drivers if matches!(way, Way::L) && addressed => BUCKET_GENERAL_DRIVERS,
            _ => BUCKET_GENERAL,
        }
    }
}

/// Runs `allocate`, one `vkAllocateMemory` of `bytes`, with the wish for an address below [`LOW_END`]: what it gave, then whether libdrm gave such a range, or what came instead.
fn below_64_gib<T>(bytes: u64, allocate: impl FnOnce() -> T) -> (T, Result<(), String>) {
    #[cfg(target_os = "linux")]
    {
        use low_addresses::{Taken, Wish, wishing};
        let (made, answer) = wishing(Wish::Below64GiB, bytes, allocate);
        let came = match answer {
            Ok(Taken { error: 0, .. }) => Ok(()),
            Ok(Taken { error, at, .. }) => Err(format!("libdrm's range lies at {at:#x}, answer {error}")),
            Err(seen) => Err(placed::way_l::not_taken(seen, bytes)),
        };
        (made, came)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = bytes;
        (allocate(), Err("no driver asks us for addresses on this system".into()))
    }
}

/// The memory `allocate` makes with one `vkAllocateMemory` of `bytes`, its address of `class`; one that may lie elsewhere goes to `give_back` and is an error.
pub(super) fn in_class(
    class: AddressClass,
    bytes: u64,
    context: &str,
    allocate: impl FnOnce() -> Result<vk::DeviceMemory, vk::Result>,
    give_back: impl FnOnce(vk::DeviceMemory),
) -> BackendResult<vk::DeviceMemory> {
    if class == AddressClass::Drivers {
        return allocate().map_err(|e| vk_err(e, context));
    }
    let (made, came) = below_64_gib(bytes, allocate);
    let came = came.err();
    let memory = made.map_err(|e| vk_err(e, &format!("{context}, wished below {LOW_END:#x} ({})", came.as_deref().unwrap_or("libdrm gave the range"))))?;
    let Some(came) = came else { return Ok(memory) };
    give_back(memory);
    Err(not_low(bytes, context, &came))
}

fn not_low(bytes: u64, context: &str, came: &str) -> BackendError {
    tracing::error!(target: "vesuvite_gpu_vk::memory", bytes, context, came, "memory wished below 64 GiB does not lie there: given back, the allocation fails");
    BackendError::Unsupported(format!("{context}: memory of {bytes} bytes was wished below {LOW_END:#x}: {came}"))
}

/// Compares where Vulkan says that memory of `class` begins (`address`, asked only of the low class) with where it must lie, before anybody sees it.
pub(super) fn really_in_class(class: AddressClass, bytes: u64, context: &str, address: impl FnOnce() -> BackendResult<u64>) -> BackendResult<()> {
    if class == AddressClass::Drivers {
        return Ok(());
    }
    let at = address()?;
    if at != 0 && at.checked_add(bytes).is_some_and(|end| end <= LOW_END) {
        return Ok(());
    }
    Err(not_low(bytes, context, &format!("Vulkan has it at {at:#x}")))
}

impl MemoryManager {
    /// How this device's memory gets the title's addresses: found by [`Self::new`], before any memory is made on it.
    pub(crate) fn way(&self) -> &Way {
        self.way.get().expect("found when the manager was made")
    }

    /// Finds [`Self::way`] and says it where it is not the ordinary one.
    pub(super) fn find_way(&self) {
        #[cfg(target_os = "linux")]
        let way = {
            low_addresses::say_lost();
            placed::way_l::find(low_addresses::counts().calls, &placed::way_l::OnDevice::for_the_try(self), placed::way_l::TRIED)
        };
        #[cfg(not(target_os = "linux"))]
        let way = Way::Normal { tried: false };
        match &way {
            Way::Normal { tried: false } => {}
            Way::Normal { tried: true } => tracing::info!(target: "vesuvite_gpu_vk::memory", "card addresses: this driver gives them when asked"),
            Way::L => tracing::info!(target: "vesuvite_gpu_vk::memory", "card addresses: this driver does not give them when asked; they are had through libdrm (way L)"),
            Way::Neither(why) => tracing::error!(target: "vesuvite_gpu_vk::memory", why, "card addresses: this device does not give the title's, in neither way"),
        }
        self.way.set(way).expect("found once");
    }

    /// Where Vulkan says that `memory` begins, asked of a small buffer over its first bytes, which goes at once.
    pub(super) fn begins_at(&self, memory: vk::DeviceMemory, memory_type: u32, bytes: u64) -> BackendResult<u64> {
        let raw = &self.device.raw;
        let info = vk::BufferCreateInfo::default().size(bytes.min(16)).usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        // SAFETY: the buffer is made here, nothing else names it, and it goes before the memory.
        unsafe {
            let buffer = raw.create_buffer(&info, None).map_err(|e| vk_err(e, "vkCreateBuffer(address of memory)"))?;
            let req = raw.get_buffer_memory_requirements(buffer);
            let at = if req.memory_type_bits & (1 << memory_type) == 0 || req.size > bytes {
                Err(BackendError::Unsupported(format!("memory of type {memory_type} and {bytes} bytes takes no buffer, so its address cannot be asked")))
            } else {
                raw.bind_buffer_memory(buffer, memory, 0)
                    .map(|()| raw.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)))
                    .map_err(|e| vk_err(e, "vkBindBufferMemory(address of memory)"))
            };
            raw.destroy_buffer(buffer, None);
            at
        }
    }
}

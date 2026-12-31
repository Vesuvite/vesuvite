//! The view pool and the graphics heap in one memory, by way L (`placed::way_l`): the [`LEAD`] bytes before the heap lie in the pool's range, and RADV wants its memory on 2 MiB.

use std::cell::RefCell;

use vesuvite_gpu_abi::graphics_heap::TitleRange;

use super::owner::{Ends, Owner};
use super::*;
use crate::memory::address_class::Way;
use crate::memory::placed::way_l::{Allocated, Driver, at_title_address};

const GRAIN: u64 = 2 << 20;
/// The memory: whole [`GRAIN`]s around the two.
pub(in crate::memory) const ONE: TitleRange = {
    let at = HELD.at / GRAIN * GRAIN;
    TitleRange { at, len: (CARD.at + CARD_BYTES).next_multiple_of(GRAIN) - at }
};
/// The view pool's buffer and the heap's.
pub(in crate::memory) const PARTS: [TitleRange; 2] = [HELD, TitleRange { at: CARD.at, len: CARD_BYTES }];
/// Bytes of the memory below the heap's buffer.
pub(in crate::memory) const HEAP_IN_ONE: u64 = CARD.at - ONE.at;
const _: () = assert!(HEAP_IN_ONE >= LEAD && HELD.end() <= CARD.at);

/// What a device is asked for, one step at a time.
pub(in crate::memory) trait Steps {
    type Ends: Ends;
    fn ends(&self) -> Self::Ends;
    fn buffer(&self, len: u64) -> BackendResult<vk::Buffer>;
    fn needs(&self, buffer: vk::Buffer) -> vk::MemoryRequirements;
    /// The memory type to take, of those in `bits`.
    fn memory_type(&self, bits: u32) -> BackendResult<u32>;
    /// One `vkAllocateMemory` of [`ONE`]'s bytes, and nothing else.
    fn allocate(&self, memory_type: u32) -> Allocated;
    fn bind(&self, buffer: vk::Buffer, memory: vk::DeviceMemory, offset: u64) -> BackendResult<()>;
    fn address(&self, buffer: vk::Buffer) -> u64;
}

/// Both buffers, bound, and their memory.
pub(in crate::memory) struct Pair<E: Ends> {
    pub(in crate::memory) owner: Owner<E>,
    /// As in [`PARTS`].
    pub(in crate::memory) buffers: [vk::Buffer; 2],
    pub(in crate::memory) memory: vk::DeviceMemory,
    pub(in crate::memory) memory_type: u32,
}

impl<E: Ends> Pair<E> {
    /// The memory comes from `around`, which is given its bytes and its allocation. A step that fails leaves nothing.
    pub(in crate::memory) fn new<S: Steps<Ends = E>>(steps: &S, around: impl FnOnce(u64, &dyn Fn() -> Allocated) -> Allocated) -> BackendResult<Self> {
        let mut owner = Owner::new(steps.ends());
        let mut buffers = [vk::Buffer::null(); 2];
        let mut bits = u32::MAX;
        for (buffer, part) in buffers.iter_mut().zip(PARTS) {
            *buffer = steps.buffer(part.len)?;
            owner.has_buffer(*buffer);
            let needs = steps.needs(*buffer);
            let offset = part.at - ONE.at;
            if needs.size > part.len || !offset.is_multiple_of(needs.alignment.max(1)) {
                return Err(BackendError::Unsupported(format!("graphics heap: the buffer for {:#x} wants {} bytes on {} for {} at {offset:#x} of one memory", part.at, needs.size, needs.alignment, part.len)));
            }
            bits &= needs.memory_type_bits;
        }
        let memory_type = steps.memory_type(bits)?;
        let memory = around(ONE.len, &|| steps.allocate(memory_type)).map_err(|e| vk_err(e, "vkAllocateMemory(graphics heap and view pool)"))?;
        owner.has_memory(memory);
        for (&buffer, part) in buffers.iter().zip(PARTS) {
            steps.bind(buffer, memory, part.at - ONE.at)?;
        }
        Ok(Self { owner, buffers, memory, memory_type })
    }

    /// Whether the card has both where the title has them.
    fn lies_there(&self, steps: &impl Steps) -> BackendResult<()> {
        for (&buffer, part) in self.buffers.iter().zip(PARTS) {
            lies_at(part.at, steps.address(buffer)).map_err(BackendError::Unsupported)?;
        }
        Ok(())
    }
}

/// [`Pair::new`] as what way L makes and gives back; the pair waits in `made`.
struct Making<'a, S: Steps> {
    steps: &'a S,
    kind: MemoryKind,
    made: RefCell<Option<Pair<S::Ends>>>,
}

impl<S: Steps> Driver for Making<'_, S> {
    fn make(&self, wish_on_buffer: bool, around: impl FnOnce(u64, &dyn Fn() -> Allocated) -> Allocated) -> BackendResult<FixedParts> {
        if wish_on_buffer {
            return Err(BackendError::InvalidArgument("graphics heap: one memory with the view pool is made by way L alone".into()));
        }
        let pair = Pair::new(self.steps, around)?;
        pair.lies_there(self.steps)?;
        let parts = FixedParts { buffer: pair.buffers[0], memory: pair.memory, memory_type: pair.memory_type, kind: self.kind, card: ONE.at };
        *self.made.borrow_mut() = Some(pair);
        Ok(parts)
    }

    fn give_back(&self, _parts: FixedParts) {
        drop(self.made.take());
    }
}

/// Both at the title's addresses, or an error that leaves nothing.
pub(in crate::memory) fn make<S: Steps>(way: &Way, steps: &S, kind: MemoryKind) -> BackendResult<Pair<S::Ends>> {
    let making = Making { steps, kind, made: RefCell::new(None) };
    at_title_address(way, &making, ONE.at)?;
    Ok(making.made.take().expect("way L gave back nothing it said yes to"))
}

/// The device's own driver.
pub(in crate::memory) struct OnCard<'a> {
    pub(in crate::memory) memory: &'a MemoryManager,
    pub(in crate::memory) kind: MemoryKind,
    /// It goes at once, and so is noted as nobody's.
    pub(in crate::memory) a_try: bool,
}

impl Steps for OnCard<'_> {
    type Ends = Arc<VkDevice>;

    fn ends(&self) -> Arc<VkDevice> {
        Arc::clone(&self.memory.device)
    }

    fn buffer(&self, len: u64) -> BackendResult<vk::Buffer> {
        placed::title_buffer(&self.memory.device, len, None).map_err(|e| vk_err(e, "vkCreateBuffer(graphics heap and view pool)"))
    }

    fn needs(&self, buffer: vk::Buffer) -> vk::MemoryRequirements {
        // SAFETY: a buffer of this device, just made.
        unsafe { self.memory.device.raw.get_buffer_memory_requirements(buffer) }
    }

    fn memory_type(&self, bits: u32) -> BackendResult<u32> {
        if self.kind == MemoryKind::CardMapped {
            let mapped = self.memory.rebar_mem_type.filter(|&t| bits & (1 << t) != 0);
            return mapped.ok_or_else(|| BackendError::Unsupported("graphics heap: no card memory the CPU can map".into()));
        }
        Ok(self.memory.select_memory_type(bits, self.kind)?.0)
    }

    fn allocate(&self, memory_type: u32) -> Allocated {
        let device = &self.memory.device;
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut priority = vk::MemoryPriorityAllocateInfoEXT::default().priority(manager::MemoryPriority::of_allocation(self.kind, MemoryPool::FedHeap).value());
        let mut info = vk::MemoryAllocateInfo::default().allocation_size(ONE.len).memory_type_index(memory_type).push_next(&mut flags);
        if device.has_memory_priority {
            info = info.push_next(&mut priority);
        }
        if self.a_try { device.allocate_for_a_try(&info) } else { device.allocate_memory(&info, "the graphics heap and the view pool") }
    }

    fn bind(&self, buffer: vk::Buffer, memory: vk::DeviceMemory, offset: u64) -> BackendResult<()> {
        // SAFETY: both of this device, just made; the memory holds the buffer from `offset` on.
        unsafe { self.memory.device.raw.bind_buffer_memory(buffer, memory, offset) }.map_err(|e| vk_err(e, "vkBindBufferMemory(graphics heap and view pool)"))
    }

    fn address(&self, buffer: vk::Buffer) -> u64 {
        // SAFETY: a bound buffer made for its address.
        unsafe { self.memory.device.raw.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) }
    }
}

impl TakenHeap {
    /// `pair` in memory of `kind`, its buffers at `cards` on the card.
    pub(super) fn of_one_memory(memory: &MemoryManager, pair: Pair<Arc<VkDevice>>, kind: MemoryKind, cards: [u64; 2]) -> Self {
        memory.record_alloc(kind, MemoryPool::FedHeap, ONE.len);
        let mapped = (kind == MemoryKind::CardMapped).then(|| memory.map_heap(pair.memory, ONE.len)).flatten();
        let part = |i: usize| FixedParts { buffer: pair.buffers[i], memory: pair.memory, memory_type: pair.memory_type, kind, card: cards[i] };
        Self { front: Some(part(0)), heap: part(1), bytes: ONE.len, lead: HEAP_IN_ONE, mapped, held: true, relocated_alias: false, owner: pair.owner }
    }
}

impl MemoryManager {
    /// The pair and its kind of memory, by the first kind of [`Self::heap_kinds`] the driver takes.
    fn one_memory(&self, a_try: bool) -> BackendResult<(Pair<Arc<VkDevice>>, MemoryKind)> {
        let mut last = None;
        for kind in self.heap_kinds() {
            match make(self.way(), &OnCard { memory: self, kind, a_try }, kind) {
                Ok(pair) => return Ok((pair, kind)),
                Err(error) => {
                    tracing::warn!(at = format_args!("{:#x}", ONE.at), len = ONE.len, ?kind, a_try, %error, "graphics heap: not made this way, in one memory with the view pool");
                    last = Some(error);
                }
            }
        }
        Err(last.expect("a kind was tried"))
    }

    /// Makes both and gives them back.
    pub(super) fn tries_one_memory(&self) -> Result<(), String> {
        self.one_memory(true).map(drop).map_err(|error| error.to_string())
    }

    pub(super) fn take_one_memory(&self) -> BackendResult<TakenHeap> {
        let (pair, kind) = self.one_memory(false)?;
        tracing::info!(at = format_args!("{:#x}", ONE.at), len = ONE.len, ?kind, "graphics heap: in one memory with the view pool, at the title's addresses (way L)");
        Ok(TakenHeap::of_one_memory(self, pair, kind, PARTS.map(|part| part.at)))
    }
}

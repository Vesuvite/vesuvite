//! The title's graphics heap on the card, at the title's own address (`vesuvite_gpu_abi::graphics_heap`).

use std::num::NonZeroUsize;
use std::sync::{Mutex, OnceLock};

use vesuvite_gpu_abi::address_map::BUFFER_AREAS;
use vesuvite_gpu_abi::graphics_heap::{CARD, CARD_BYTES, GraphicsHeap, HELD, LEAD};

use self::owner::Owner;
use super::address_class::Way;
use super::placed::FixedParts;
use super::*;
use crate::resource::ResourceStore;

#[cfg(target_os = "linux")]
pub(super) mod one_memory;
pub(super) mod owner;
#[cfg(test)]
mod taken_tests;
mod try_range;

#[derive(Default)]
pub(super) struct GraphicsBooks {
    /// The heap, and the bytes of its memory below its buffer.
    made: OnceLock<(GraphicsHeap, u64)>,
    /// The buffer with no memory that keeps the driver out of [`HELD`] where the view pool has none.
    holder: Mutex<Option<vk::Buffer>>,
}

/// The heap's buffer and memory, made and not yet in the resource table. Dropped, they go back to the driver.
pub struct TakenHeap {
    heap: FixedParts,
    /// Bytes of the heap's memory.
    bytes: u64,
    /// Those of them below the buffer.
    lead: u64,
    /// Where the CPU has the memory's first byte.
    mapped: Option<NonZeroUsize>,
    /// The view pool's buffer at its own address, in memory of its own or in the heap's.
    front: Option<FixedParts>,
    held: bool,
    /// `front` is one contiguous buffer covering `HELD + CARD_BYTES` and `heap` aliases `CARD_BYTES` at offset `HELD.len`.
    relocated_alias: bool,
    owner: Owner<Arc<VkDevice>>,
}

/// Contiguous bytes of `HELD` + `CARD_BYTES` when the driver refuses low `< 4 GiB` capture-replay.
const RELOCATED_BYTES: u64 = HELD.len + CARD_BYTES;

/// A title address that nothing takes at the start, and the bytes tried there: the last ones of the buffers' areas, made far later if at all.
const TRIED_BYTES: u64 = 2 << 20;
const TRIED: u64 = BUFFER_AREAS.end() - TRIED_BYTES;

/// Whether a buffer asked for at `asked` lies there, or what to say.
fn lies_at(asked: u64, card: u64) -> Result<(), String> {
    if card == asked { Ok(()) } else { Err(format!("the driver puts memory for {asked:#x} at {card:#x}")) }
}

/// Whether a driver-chosen contiguous `HELD + CARD_BYTES` allocation at `front_card` satisfies all `< 4 GiB` and 64 KiB alignment invariants.
fn relocated_range_ok(front_card: u64, bytes: u64) -> Result<(), String> {
    if front_card == 0 || !front_card.is_multiple_of(64 << 10) {
        return Err(format!("the driver puts the contiguous graphics heap at unaligned address {front_card:#x}"));
    }
    match front_card.checked_add(bytes) {
        Some(end) if end <= 1u64 << 32 => Ok(()),
        _ => Err(format!("the driver puts the contiguous graphics heap at {front_card:#x}+{bytes:#x}, above 4 GiB")),
    }
}

/// Normal-way start check: exact low capture-replay addresses first; if refused with `ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS` (e.g. Windows WDDM NVIDIA), verify high capture-replay (`far_above`) and a contiguous driver-chosen `< 4 GiB` heap (`relocated`).
fn decide_low_addresses(
    low_try: Result<(), (u64, &'static str, vk::Result)>,
    far_above: impl FnOnce() -> Result<(), String>,
    relocated: impl FnOnce() -> Result<u64, String>,
) -> Result<Option<u64>, String> {
    match low_try {
        Ok(()) => far_above().map(|()| None),
        Err((at, what, vk::Result::ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS)) => {
            far_above()?;
            let front_card = relocated().map_err(|why| {
                format!("the driver refuses the address {at:#x} of the title's {what} (ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS), and contiguous placement below 4 GiB failed: {why}")
            })?;
            Ok(Some(front_card))
        }
        Err((at, what, error)) => Err(format!(
            "the driver refuses the address {at:#x} of the title's {what} ({error}); another program in this process may have it"
        )),
    }
}

/// Whether the CPU and the card can have the same memory at an address of the title's: by a placed map, or by `share`, a try of our RAM there, asked only without one.
fn one_memory_for_both(placed: bool, share: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    if placed {
        return Ok(());
    }
    share().map_err(|error| format!("the driver maps no memory at an address that is asked for (VK_EXT_map_memory_placed and what it needs), nor does it take RAM of ours at {TRIED:#x}: {error}"))
}

/// The start's answer by the device's way to the title's addresses: what `normal` or `way_l` tried on the card, and with neither way a refusal at once.
fn by_way(way: &Way, normal: impl FnOnce() -> Result<(), String>, way_l: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    match way {
        Way::Normal { .. } => normal(),
        Way::L => way_l(),
        Way::Neither(_) => Err(beside(way, format!("the driver refuses the address {TRIED:#x}"))),
    }
}

/// A refused address and what is known of the device's way.
fn beside(way: &Way, why: String) -> String {
    format!("{why}; {}", way.beside_a_refusal())
}

#[cfg(not(target_os = "linux"))]
impl MemoryManager {
    fn tries_one_memory(&self) -> Result<(), String> {
        self.take_one_memory().map(drop).map_err(|error| error.to_string())
    }

    fn take_one_memory(&self) -> BackendResult<TakenHeap> {
        Err(BackendError::Unsupported("graphics heap: only Linux has a second way to the title's addresses".into()))
    }
}

impl MemoryManager {
    /// Whether the driver gives the title's addresses, to the card and to the CPU, without which no program finds the title's records and what they show by them. In the normal way the two below 4 GiB, which the heap takes next, are asked for without memory; one of a buffer far above with a little of it, as only then the driver says where it lies. By way L the two are made whole, as the heap takes them next. All of it goes at once and is noted nowhere. The error says what the driver did.
    pub fn takes_title_addresses(&self) -> Result<(), String> {
        let way = self.way();
        by_way(
            way,
            || {
                if !self.device.has_capture_replay {
                    return Err("the driver gives no buffer an address that is asked for (no bufferDeviceAddressCaptureReplay)".into());
                }
                self.has_one_memory_for_both()?;
                self.takes_addresses_when_asked().map_err(|why| beside(way, why))
            },
            || {
                self.has_one_memory_for_both()?;
                self.tries_one_memory().map_err(|error| beside(way, format!("the driver refuses the address {:#x} of the title's graphics heap and view heap: {error}", HELD.at)))
            },
        )
    }

    /// How the title's buffers and list memory get memory at their own addresses, for the CPU and the card.
    fn has_one_memory_for_both(&self) -> Result<(), String> {
        // 0 too where the extension is there and what it needs is not: unmapping that keeps the range, `VK_KHR_map_memory2`, an alignment that fits.
        one_memory_for_both(self.device.placed_map_alignment != 0, || {
            let range = try_range::TryRange::get(TRIED as usize, TRIED_BYTES as usize)?;
            self.takes_shared_ram(range.ptr(), TRIED_BYTES)?;
            tracing::warn!(tried = format_args!("{TRIED:#x}"), "memory at the title's own addresses: without placed maps, what the title writes is RAM that the card reads over the bus: slower");
            Ok(())
        })
    }

    /// The normal way's addresses.
    fn takes_addresses_when_asked(&self) -> Result<(), String> {
        let mut low_refused = None;
        for (at, len, what) in [(HELD.at, HELD.len, "view heap"), (CARD.at, CARD_BYTES, "graphics heap")] {
            match placed::title_buffer(&self.device, len, Some(at)) {
                Ok(buffer) => unsafe { self.device.raw.destroy_buffer(buffer, None) },
                Err(error) => {
                    low_refused = Some((at, what, error));
                    break;
                }
            }
        }
        let low_try = low_refused.map_or(Ok(()), Err);
        if let Some(front_card) = decide_low_addresses(low_try, || self.takes_memory_far_above(MemoryKind::Shared), || self.tries_relocated_below_4gib())? {
            let (at, what, _) = low_refused.expect("relocated only when low address refused");
            tracing::warn!(
                refused = format_args!("{at:#x}"),
                what,
                front_card = format_args!("{front_card:#x}"),
                heap_card = format_args!("{:#x}", front_card + HELD.len),
                bytes = RELOCATED_BYTES,
                "memory at the title's own addresses: driver refused low capture-replay; using contiguous graphics heap below 4 GiB"
            );
        }
        Ok(())
    }

    /// Temporary check (freed immediately, does not touch `first_card`) that a contiguous `HELD + CARD_BYTES` buffer without capture-replay lands below 4 GiB.
    fn tries_relocated_below_4gib(&self) -> Result<u64, String> {
        let mut last = None;
        for kind in self.heap_kinds() {
            let allocate = |info: &vk::MemoryAllocateInfo<'_>| self.device.allocate_for_a_try(info);
            match self.fixed_parts_with(0, RELOCATED_BYTES, kind, MemoryPool::Diagnostics, None, allocate) {
                Ok(parts) => {
                    unsafe {
                        self.device.raw.destroy_buffer(parts.buffer, None);
                        self.device.free_memory(parts.memory);
                    }
                    relocated_range_ok(parts.card, RELOCATED_BYTES)?;
                    return Ok(parts.card);
                }
                Err(error) => last = Some(error.to_string()),
            }
        }
        Err(last.unwrap_or_else(|| "no card memory kind available".into()))
    }

    /// The normal way's part of [`Self::takes_title_addresses`] with memory, of `kind`.
    pub fn takes_memory_far_above(&self, kind: MemoryKind) -> Result<(), String> {
        let allocate = |info: &vk::MemoryAllocateInfo<'_>| self.device.allocate_for_a_try(info);
        let parts = self.fixed_parts_with(0, TRIED_BYTES, kind, MemoryPool::Diagnostics, Some(TRIED), allocate).map_err(|error| format!("the driver refuses the address {TRIED:#x}: {error}"))?;
        unsafe {
            self.device.raw.destroy_buffer(parts.buffer, None);
            self.device.free_memory(parts.memory);
        }
        lies_at(TRIED, parts.card)
    }

    /// Takes the heap's card addresses, ahead of every other allocation of card memory: the driver fills the same addresses from below by the total allocated. An earlier allocation is an error that names it. An address the driver refuses in the normal way is not: the heap then lies at the driver's own. By way L it is.
    pub fn take_graphics_heap(&self) -> BackendResult<TakenHeap> {
        if let Some(user) = self.device.first_card.user() {
            tracing::error!(user, "graphics heap: card memory was allocated before the heap took its address; not starting");
            return Err(BackendError::InvalidArgument(format!(
                "the graphics heap must take its card address before any other card memory, but {user} was allocated first"
            )));
        }
        match self.way() {
            Way::Normal { .. } => self.take_two_memories(),
            Way::L | Way::Neither(_) => self.take_one_memory(),
        }
    }

    /// The normal way: exact title addresses (`CARD.at` + `HELD.at`) first; if low capture-replay is refused, one contiguous `< 4 GiB` allocation covering `HELD + CARD_BYTES`.
    fn take_two_memories(&self) -> BackendResult<TakenHeap> {
        if self.device.has_capture_replay
            && let Ok(heap) = self.heap_parts_at(Some(CARD.at))
        {
            let mut owner = Owner::new(Arc::clone(&self.device));
            owner.has_buffer(heap.buffer);
            owner.has_memory(heap.memory);
            if heap.card == CARD.at
                && let Some(front) = self.front_parts()
            {
                let bytes = LEAD + CARD_BYTES;
                self.record_alloc(heap.kind, MemoryPool::FedHeap, bytes);
                owner.has_buffer(front.buffer);
                owner.has_memory(front.memory);
                let mapped = (heap.kind == MemoryKind::CardMapped).then(|| self.map_heap(heap.memory, bytes)).flatten();
                return Ok(TakenHeap { heap, bytes, lead: LEAD, mapped, front: Some(front), held: true, relocated_alias: false, owner });
            }
            drop(owner);
        }
        match self.take_relocated_one_memory() {
            Ok(taken) => return Ok(taken),
            Err(error) => {
                tracing::warn!(%error, "graphics heap: contiguous relocated allocation below 4 GiB failed; falling back to unplaced heap");
            }
        }
        let mut owner = Owner::new(Arc::clone(&self.device));
        let bytes = LEAD + CARD_BYTES;
        let heap = self.heap_parts_at(None)?;
        owner.has_buffer(heap.buffer);
        owner.has_memory(heap.memory);
        self.record_alloc(heap.kind, MemoryPool::FedHeap, bytes);
        let front = self.front_parts();
        if let Some(front) = &front {
            owner.has_buffer(front.buffer);
            owner.has_memory(front.memory);
        }
        let held = front.is_some() || self.hold_card_addresses(HELD.at, HELD.len);
        let mapped = (heap.kind == MemoryKind::CardMapped).then(|| self.map_heap(heap.memory, bytes)).flatten();
        Ok(TakenHeap { heap, bytes, lead: LEAD, mapped, front, held, relocated_alias: false, owner })
    }

    /// One contiguous `< 4 GiB` allocation without capture-replay: `whole` covers `HELD + CARD_BYTES` from offset 0 and `card_buf` aliases `CARD_BYTES` at offset `HELD.len`.
    fn take_relocated_one_memory(&self) -> BackendResult<TakenHeap> {
        let mut last = None;
        for kind in self.heap_kinds() {
            match self.try_relocated_one_memory(kind) {
                Ok(taken) => {
                    tracing::warn!(
                        front_card = format_args!("{:#x}", taken.front.as_ref().map_or(0, |f| f.card)),
                        heap_card = format_args!("{:#x}", taken.heap.card),
                        len = RELOCATED_BYTES,
                        ?kind,
                        cpu_writes = taken.mapped.is_some(),
                        "graphics heap: relocated contiguously below 4 GiB (driver refused low capture-replay)"
                    );
                    return Ok(taken);
                }
                Err(error) => {
                    tracing::warn!(len = RELOCATED_BYTES, ?kind, %error, "graphics heap: relocated contiguous allocation not made this way");
                    last = Some(error);
                }
            }
        }
        Err(last.unwrap_or_else(|| BackendError::Unsupported("graphics heap: no way to make relocated heap".into())))
    }

    fn try_relocated_one_memory(&self, kind: MemoryKind) -> BackendResult<TakenHeap> {
        let mut owner = Owner::new(Arc::clone(&self.device));
        let whole = self.fixed_parts(0, RELOCATED_BYTES, kind, MemoryPool::FedHeap, None)?;
        owner.has_buffer(whole.buffer);
        owner.has_memory(whole.memory);
        relocated_range_ok(whole.card, RELOCATED_BYTES).map_err(BackendError::Unsupported)?;
        let raw = &self.device.raw;
        let card_buf = placed::title_buffer(&self.device, CARD_BYTES, None).map_err(|e| vk_err(e, "vkCreateBuffer(relocated graphics heap)"))?;
        owner.has_buffer(card_buf);
        let req = unsafe { raw.get_buffer_memory_requirements(card_buf) };
        let align = req.alignment.max(1);
        if req.size > CARD_BYTES || !HELD.len.is_multiple_of(align) || req.memory_type_bits & (1 << whole.memory_type) == 0 {
            return Err(BackendError::Unsupported(format!(
                "relocated graphics heap: alias buffer wants {} bytes on {} (types {:#x}) for {CARD_BYTES} at {:#x} of type {}",
                req.size, req.alignment, req.memory_type_bits, HELD.len, whole.memory_type
            )));
        }
        unsafe { raw.bind_buffer_memory(card_buf, whole.memory, HELD.len) }.map_err(|e| vk_err(e, "vkBindBufferMemory(relocated graphics heap)"))?;
        let heap = FixedParts { buffer: card_buf, memory: whole.memory, memory_type: whole.memory_type, kind, card: whole.card + HELD.len };
        self.record_alloc(kind, MemoryPool::FedHeap, RELOCATED_BYTES);
        let mapped = (kind == MemoryKind::CardMapped).then(|| self.map_heap(whole.memory, RELOCATED_BYTES)).flatten();
        Ok(TakenHeap { heap, bytes: RELOCATED_BYTES, lead: HELD.len, mapped, front: Some(whole), held: true, relocated_alias: true, owner })
    }

    /// Memory for the view pool at its own address; `None` (said) where the driver refuses, and nothing is left of the try.
    fn front_parts(&self) -> Option<FixedParts> {
        let made = self.device.has_capture_replay.then(|| self.fixed_parts(0, HELD.len, MemoryKind::Card, MemoryPool::FedHeap, Some(HELD.at)));
        let (card, error) = match made {
            Some(Ok(front)) if front.card == HELD.at => {
                self.record_alloc(front.kind, MemoryPool::FedHeap, HELD.len);
                return Some(front);
            }
            Some(Ok(front)) => {
                unsafe {
                    self.device.raw.destroy_buffer(front.buffer, None);
                    self.device.free_memory(front.memory);
                }
                (Some(front.card), None)
            }
            refused => (None, refused.and_then(Result::err)),
        };
        tracing::warn!(at = format_args!("{:#x}", HELD.at), len = HELD.len, ?card, ?error, "graphics heap: its first part, the view pool, has no memory on the card at the title's address");
        None
    }

    /// The heap's memory of `bytes` for the CPU to write, all of it zero: whoever writes there next, on the CPU or the card, finds nothing of ours still to come. `None` (said) if the driver refuses: every byte then goes up as a copy.
    fn map_heap(&self, memory: vk::DeviceMemory, bytes: u64) -> Option<NonZeroUsize> {
        match unsafe { self.device.raw.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
            Ok(at) => {
                // SAFETY: the mapping just made, of `bytes`, which nobody else has. No submission was made yet, so the first one sees it.
                unsafe { std::ptr::write_bytes(at.cast::<u8>(), 0, bytes as usize) };
                NonZeroUsize::new(at as usize)
            }
            Err(error) => {
                tracing::warn!(%error, len = bytes, "graphics heap: the driver does not map its memory; the title's writes all go up as copies");
                None
            }
        }
    }

    /// The kinds of memory to try for the heap: what the CPU can reach before card-only memory. A process gets none of the first while other programs hold much of the card.
    fn heap_kinds(&self) -> impl Iterator<Item = MemoryKind> {
        self.rebar_mem_type.map(|_| MemoryKind::CardMapped).into_iter().chain([MemoryKind::Card])
    }

    /// The heap's memory at `at` (or driver-chosen when `None`), by [`Self::heap_kinds`].
    fn heap_parts_at(&self, at: Option<u64>) -> BackendResult<FixedParts> {
        let mut last = None;
        for kind in self.heap_kinds() {
            match self.fixed_parts(LEAD, CARD_BYTES, kind, MemoryPool::FedHeap, at) {
                Ok(parts) => return Ok(parts),
                Err(error) => {
                    tracing::warn!(at = at.map(|at| format!("{at:#x}")), len = CARD_BYTES, ?kind, %error, "graphics heap: not made this way");
                    last = Some(error);
                }
            }
        }
        Err(last.unwrap_or_else(|| BackendError::Unsupported("graphics heap: no way to make it".into())))
    }

    /// Keeps the driver out of `[at, at + len)` with a buffer that never gets memory; false (said) if the driver refuses.
    fn hold_card_addresses(&self, at: u64, len: u64) -> bool {
        let holder = match self.device.has_capture_replay.then(|| placed::title_buffer(&self.device, len, Some(at))) {
            Some(Ok(holder)) => holder,
            refused => {
                let error = refused.and_then(Result::err);
                tracing::warn!(at = format_args!("{at:#x}"), len, ?error, "graphics heap: the driver does not hold the card addresses of its first part");
                return false;
            }
        };
        *self.graphics.holder.lock().unwrap_or_else(|e| e.into_inner()) = Some(holder);
        true
    }

    /// Puts the heap taken into the tables of heaps and buffers.
    pub fn publish_graphics_heap(&self, resources: &ResourceStore, TakenHeap { heap, bytes, lead, mapped, front, held, relocated_alias, owner }: TakenHeap) -> GraphicsHeap {
        owner.hands_over();
        let entry = |parts: &FixedParts, size| HeapEntry {
            memory: parts.memory,
            size,
            kind: parts.kind,
            pool: MemoryPool::FedHeap,
            // Said by `GraphicsHeap::cpu` alone: a buffer placed in this memory is not one the CPU fills. Freeing the memory unmaps it.
            mapped: None,
            memory_type: parts.memory_type,
        };
        let insert = |entry| self.heaps.write().unwrap_or_else(|e| e.into_inner()).insert(entry);
        let memory = insert(entry(&heap, bytes));
        let (front, buffer) = if relocated_alias {
            let whole = front.expect("relocated_alias always carries the primary contiguous buffer");
            let front_id = resources.register_buffer_over(whole.buffer, None, MemoryPool::FedHeap, whole.card, None, RELOCATED_BYTES);
            let card_id = resources.register_buffer_alias(heap.buffer, MemoryPool::FedHeap, heap.card, CARD_BYTES);
            resources.keep_for_the_run_pair(front_id, card_id);
            if mapped.is_none() {
                resources.zero_first(front_id);
            }
            (Some(front_id), card_id)
        } else {
            let front = front.map(|front| {
                let own = front.memory != heap.memory;
                if own {
                    insert(entry(&front, HELD.len));
                }
                let buffer = resources.register_buffer_over(front.buffer, None, MemoryPool::FedHeap, front.card, None, HELD.len);
                if own || mapped.is_none() {
                    resources.zero_first(buffer);
                }
                buffer
            });
            let buffer = resources.register_buffer_over(heap.buffer, None, MemoryPool::FedHeap, heap.card, None, CARD_BYTES);
            resources.keep_for_the_run(buffer);
            // Where the CPU has it, it is zero already. The card's zeroing would come with the first submission, over all the CPU wrote before that.
            if mapped.is_none() {
                resources.zero_first(buffer);
            }
            (front, buffer)
        };
        let cpu = mapped.and_then(|at| at.checked_add(lead as usize));
        self.graphics.made.get_or_init(|| (GraphicsHeap { memory, buffer, card: heap.card, held, front, cpu }, lead)).0
    }

    pub fn graphics_heap(&self) -> Option<GraphicsHeap> {
        self.graphics.made.get().map(|made| made.0)
    }

    /// `HostBackend::graphics_heap_lead`.
    pub fn graphics_heap_lead(&self) -> Option<u64> {
        self.graphics.made.get().map(|made| made.1)
    }

    pub(super) fn destroy_graphics_holder(&self) {
        if let Some(holder) = self.graphics.holder.lock().unwrap_or_else(|e| e.into_inner()).take() {
            unsafe { self.device.raw.destroy_buffer(holder, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RADV may take the address asked for as a wish alone.
    #[test]
    fn a_buffer_that_lies_elsewhere_is_a_refusal_that_says_where() {
        assert_eq!(lies_at(TRIED, TRIED), Ok(()));
        assert_eq!(lies_at(0x1000, 0x2000), Err("the driver puts memory for 0x1000 at 0x2000".into()));
    }

    #[test]
    fn the_start_goes_by_the_devices_way_and_a_refusal_says_what_is_known_of_it() {
        let asked = std::cell::Cell::new([0, 0]);
        let gate = |way: &Way, answer: Result<(), &str>| {
            asked.set([0, 0]);
            let says = |i: usize| {
                let mut tried = asked.get();
                tried[i] += 1;
                asked.set(tried);
                answer.map_err(|why| beside(way, why.to_owned()))
            };
            (by_way(way, || says(0), || says(1)), asked.get())
        };
        for (way, tried, known) in [
            (Way::Normal { tried: false }, [1, 0], "never asked our function"),
            (Way::Normal { tried: true }, [1, 0], "though it gave the one tried"),
            (Way::L, [0, 1], "takes its addresses from us (way L)"),
        ] {
            assert_eq!(gate(&way, Ok(())), (Ok(()), tried), "{way:?}");
            let (refused, asked) = gate(&way, Err("elsewhere"));
            let why = refused.expect_err("its own try failed");
            assert!(asked == tried && why.starts_with("elsewhere; ") && why.contains(known), "{way:?}: {why}");
        }
        let (refused, tried) = gate(&Way::Neither("both reasons".into()), Ok(()));
        assert_eq!((refused, tried), (Err(format!("the driver refuses the address {TRIED:#x}; both reasons")), [0, 0]), "nothing is tried again");
    }

    #[test]
    fn placed_maps_or_shared_ram_will_do_and_without_both_the_reasons_of_both_are_said() {
        let asked = std::cell::Cell::new(0);
        let gate = |placed, shares: Result<(), &str>| {
            one_memory_for_both(placed, || {
                asked.set(asked.get() + 1);
                shares.map_err(str::to_owned)
            })
        };
        assert_eq!((gate(true, Ok(())), gate(true, Err("no import"))), (Ok(()), Ok(())));
        assert_eq!(asked.get(), 0, "with placed maps nothing is tried");
        assert_eq!((gate(false, Ok(())), asked.get()), (Ok(()), 1));
        let why = gate(false, Err("no import")).expect_err("neither");
        assert!(why.contains("VK_EXT_map_memory_placed") && why.ends_with(": no import"), "{why}");
    }

    #[test]
    fn relocated_low_heap_requires_64k_alignment_and_strictly_below_4gib() {
        assert_eq!(relocated_range_ok(0x06fd_0000, RELOCATED_BYTES), Ok(()));
        assert_eq!(relocated_range_ok((1u64 << 32) - RELOCATED_BYTES, RELOCATED_BYTES), Ok(()));
        assert!(relocated_range_ok(0, RELOCATED_BYTES).is_err());
        assert!(relocated_range_ok(0x06fd_1000, RELOCATED_BYTES).is_err());
        assert!(relocated_range_ok((1u64 << 32) - RELOCATED_BYTES + 0x1_0000, RELOCATED_BYTES).is_err());
        assert!(relocated_range_ok(0xffff_b802_0001_0000, RELOCATED_BYTES).is_err());
    }

    #[test]
    fn refused_low_capture_replay_succeeds_only_when_high_and_relocated_below_4gib_pass() {
        let low_refused = Err((HELD.at, "view heap", vk::Result::ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS));
        assert_eq!(decide_low_addresses(Ok(()), || Ok(()), || unreachable!()), Ok(None));
        assert_eq!(decide_low_addresses(low_refused, || Ok(()), || Ok(0x06fd_0000)), Ok(Some(0x06fd_0000)));
        let high_fail = decide_low_addresses(low_refused, || Err("the driver refuses the address 0x1defe00000: bad".into()), || unreachable!()).unwrap_err();
        assert!(high_fail.contains("0x1defe00000"), "{high_fail}");
        let reloc_fail = decide_low_addresses(low_refused, || Ok(()), || Err("above 4 GiB".into())).unwrap_err();
        assert!(reloc_fail.contains("0x20010000") && reloc_fail.contains("above 4 GiB"), "{reloc_fail}");
        let other = decide_low_addresses(Err((CARD.at, "graphics heap", vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)), || unreachable!(), || unreachable!()).unwrap_err();
        assert!(other.contains("0x20b10000") && other.contains(&vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.to_string()), "{other}");
    }
}

//! The card memory of a case under the records interface: the title's view heap, its tables, the null table, the zeros and the host block, at the addresses the shaders have compiled in or get in 32 bits.

use ash::vk;
use vesuvite_gpu_abi::graphics_heap::HELD;
use vesuvite_gpu_abi::interface::{VIEW_HEAP_PLACES, host_block};
use vesuvite_gpu_abi::push_plan::{HOST_BLOCK_AT, PUSH_WORDS};
use vesuvite_gpu_abi::view_record::{ADDRESS_END, Content, NULL_TABLE, VIEW_BYTES, VIEW_WORDS, WORD_ADDRESS, WORD_SLOT, ZEROS, null, pack};

use super::form::{Place, RecordsForm, View, Word};

/// The upper word of every address of the ground, and what a module must be translated with (`ShaderInterface::Records`): 0 where a card gives the title's own addresses. RADV gives chosen ones from 0xffff8001_00000000 to 0xffffbfff_ffbf0000 alone (`radv_amdgpu_bo.c`), of which the middle is free.
pub const fn k_high_of(vendor: u32) -> u32 {
    if vendor == 0x1002 { 0xffff_9000 } else { 0 }
}

/// Chosen addresses of memory lie on as many bytes, where RADV wants it so.
const MEMORY_ALIGN: u64 = 2 << 20;

/// The device a ground is made on.
pub trait Card {
    fn device(&self) -> &ash::Device;
    /// A memory type of `bits` with all of `want`.
    fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32>;
    fn name(&self) -> String;
    fn vendor(&self) -> u32;
}

/// Zeros behind a buffer that is read through a root view: such a read has no bound, and nothing else of the case may answer it.
pub const OPEN_END_BYTES: u64 = 1 << 20;

pub const LOW: Stretch = Stretch { at: HELD.at, len: 16 << 20 };
pub const HIGH: Stretch = Stretch { at: NULL_TABLE.at, len: ZEROS.end() - NULL_TABLE.at };
pub const HOST_BLOCK: u64 = HELD.end();
const TABLES: u64 = HOST_BLOCK + 4096;
/// Tables in memory start on this many bytes, and hold null records up to at least so many entries.
const TABLE_ALIGN: u64 = 256;
pub const MIN_ENTRIES: usize = 1024;

const _: () = assert!(TABLES < LOW.at + LOW.len && LOW.at + LOW.len <= HIGH.at && HIGH.at + HIGH.len <= 1 << 32);

#[derive(Clone, Copy, Debug)]
pub struct Stretch {
    pub at: u64,
    pub len: u64,
}

/// The card addresses a case got: each buffer's first byte and length, and the host's own memory.
#[derive(Clone, Copy, Debug)]
pub struct Given<'a> {
    pub buffers: &'a [(u64, u64)],
    pub sink: u64,
    pub fault_ring: (u64, u32),
    /// Of the ground: [`k_high_of`].
    pub k_high: u32,
}

/// A form with addresses in it.
#[derive(Clone, Debug, PartialEq)]
pub struct Laid {
    pub push: [u32; PUSH_WORDS as usize],
    /// Bytes by title address, all inside the ground.
    pub writes: Vec<(u64, Vec<u8>)>,
    /// The words pushed for the first stage, or compute, and for the pixel stage.
    pub ranges: [std::ops::Range<u8>; 2],
}

impl Laid {
    pub fn push(&self, d: &ash::Device, cmd: vk::CommandBuffer, layout: vk::PipelineLayout) {
        for range in self.ranges.iter().filter(|r| !r.is_empty()) {
            let words = &self.push[usize::from(range.start)..usize::from(range.end)];
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            unsafe { d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::ALL, 4 * u32::from(range.start), &bytes) };
        }
    }
}

impl Given<'_> {
    fn address(&self, place: Place) -> Result<u64, String> {
        match place {
            Place::Zeros => Ok(self.held(ZEROS.at)),
            Place::Buffer { idx, at } => {
                let &(first, len) = self.buffers.get(idx).ok_or_else(|| format!("a view of missing buffer {idx}"))?;
                if at > len {
                    return Err(format!("byte {at} of buffer {idx}, which has {len}"));
                }
                Ok(first + at)
            }
        }
    }

    /// The card address of a title address of the ground.
    fn held(&self, title: u64) -> u64 {
        u64::from(self.k_high) << 32 | title
    }

    /// The record of a view. Its key is for the host alone, so it only tells the views apart.
    fn record(&self, view: View) -> Result<[u32; VIEW_WORDS], String> {
        let (content, slot) = match view {
            View::Null => return Ok(self.null()),
            View::Image { slot } => (Content::Numbered { number: slot, slot }, slot),
            View::Memory { place, bytes, stride, slot, .. } => (Content::Memory { address: self.packed(self.address(place)?), size: bytes, stride, slot }, slot),
        };
        let mut words = pack(content, u64::from(slot)).map_err(|why| format!("no record can say {view:?} at {content:x?}: {why:?}"))?;
        if self.k_high != 0 {
            let address = if let View::Memory { place, .. } = view { self.address(place)? } else { self.held(ZEROS.at) };
            (words[WORD_ADDRESS], words[WORD_ADDRESS + 1]) = (address as u32, (address >> 32) as u32);
        }
        Ok(words)
    }

    /// The engine's record takes no address past its own; with a K the same lower word stands in for it, and the address itself is written behind.
    fn packed(&self, address: u64) -> u64 {
        if self.k_high == 0 { address } else { (ADDRESS_END >> 1) | address & 0xffff_ffff }
    }

    fn null(&self) -> [u32; VIEW_WORDS] {
        let mut words = null(0);
        words[WORD_ADDRESS + 1] |= self.k_high;
        words
    }

    fn records(&self, views: &[View]) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::with_capacity(views.len() * VIEW_BYTES as usize);
        for &view in views {
            bytes.extend(self.record(view)?.iter().flat_map(|w| w.to_le_bytes()));
        }
        Ok(bytes)
    }

    fn host_block(&self) -> Vec<u8> {
        let mut block = vec![0u8; host_block::BYTES as usize];
        let mut put = |at: u32, value: &[u8]| block[at as usize..at as usize + value.len()].copy_from_slice(value);
        // No captured case traces rays or fetches positions, so the last two find zeros.
        for (at, address) in [
            (host_block::ZEROS, self.held(ZEROS.at)),
            (host_block::SINK, self.sink),
            (host_block::VIEW_HEAP, self.held(HELD.at)),
            (host_block::FAULT_RING, self.fault_ring.0),
            (host_block::RT_COUNTS, self.held(ZEROS.at)),
            (host_block::POSITIONS, self.held(ZEROS.at)),
        ] {
            put(at, &address.to_le_bytes());
        }
        put(host_block::FAULT_RING_SIZE, &self.fault_ring.1.to_le_bytes());
        block
    }
}

/// Puts `given`'s addresses wherever `form` names a place: root views, table addresses, constants, card addresses, words 0, 1 and 4 of the records. A title address is a plain word of the form and stays.
pub fn lay_out(form: &RecordsForm, given: &Given<'_>) -> Result<Laid, String> {
    let mut writes = vec![(HOST_BLOCK, given.host_block())];
    let mut tables = std::collections::BTreeMap::new();
    let mut next = TABLES;
    for (&slot, views) in &form.tables {
        let mut bytes = given.records(views)?;
        bytes.extend((views.len()..MIN_ENTRIES).flat_map(|_| given.null()).flat_map(u32::to_le_bytes));
        let end = next + bytes.len() as u64;
        if end > LOW.at + LOW.len {
            return Err(format!("the tables end at {end:#x}, their memory at {:#x}", LOW.at + LOW.len));
        }
        tables.insert(slot, next as u32);
        writes.push((next, bytes));
        next = end.next_multiple_of(TABLE_ALIGN);
    }
    for (&place, &view) in &form.picks {
        if place >= VIEW_HEAP_PLACES {
            return Err(format!("place {place} lies outside the view heap"));
        }
        writes.push((HELD.at + u64::from(place) * VIEW_BYTES, given.records(&[view])?));
    }
    let mut push = [0u32; PUSH_WORDS as usize];
    for (&at, &word) in &form.push {
        push[usize::from(at)] = match word {
            Word::Plain(word) => word,
            Word::Slot(view) => given.record(view)?[WORD_SLOT],
            Word::Low(place) => given.address(place)? as u32,
            Word::High(place) => (given.address(place)? >> 32) as u32,
            Word::Table(slot) => *tables.get(&slot).ok_or_else(|| format!("no table at root parameter {slot}"))?,
        };
    }
    let block = given.held(HOST_BLOCK);
    (push[usize::from(HOST_BLOCK_AT)], push[usize::from(HOST_BLOCK_AT) + 1]) = (block as u32, (block >> 32) as u32);
    Ok(Laid { push, writes, ranges: [form.first.clone(), form.pixel.clone()] })
}

#[derive(Clone, Copy)]
struct Block {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
}

/// The two stretches of card memory at their fixed addresses, for one case at a time.
pub struct Ground {
    blocks: [(Stretch, Block); 2],
    /// The picks of the case laid last.
    picks: Vec<(u64, usize)>,
    k_high: u32,
}

// SAFETY: the pointers name mapped card memory that lives as long as the ground, and only who has it alone writes it.
unsafe impl Send for Ground {}

impl Block {
    fn destroy(self, d: &ash::Device) {
        unsafe {
            d.destroy_buffer(self.buffer, None);
            d.free_memory(self.memory, None);
        }
    }
}

fn block(dev: &dyn Card, of: Stretch) -> Result<Block, String> {
    let d = dev.device();
    let k_high = k_high_of(dev.vendor());
    let want_at = u64::from(k_high) << 32 | of.at;
    // The wish stands on the buffer where the title's own addresses are given, on the memory with a K.
    let into = if k_high == 0 { 0 } else { of.at % MEMORY_ALIGN };
    let mut ask = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(if k_high == 0 { want_at } else { 0 });
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::TRANSFER_SRC;
    let info = vk::BufferCreateInfo::default().size(of.len).usage(usage).flags(vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY).push_next(&mut ask);
    let buffer = unsafe { d.create_buffer(&info, None) }.map_err(|e| format!("create: {e:?}"))?;
    let made = (|| {
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let want = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let kind = dev.memory_type(req.memory_type_bits, want).ok_or("no card memory the CPU can map")?;
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS | vk::MemoryAllocateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY);
        let mut memory_ask = vk::MemoryOpaqueCaptureAddressAllocateInfo::default().opaque_capture_address(want_at - into);
        let mut alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size + into).memory_type_index(kind).push_next(&mut flags);
        if k_high != 0 {
            alloc = alloc.push_next(&mut memory_ask);
        }
        let memory = unsafe { d.allocate_memory(&alloc, None) }.map_err(|e| format!("allocate: {e:?}"))?;
        let mapped = unsafe { d.bind_buffer_memory(buffer, memory, into) }
            .and_then(|()| unsafe { d.map_memory(memory, into, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) })
            .map_err(|e| format!("bind or map: {e:?}"));
        let given = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        let ptr = mapped.and_then(|ptr| if given == want_at { Ok(ptr) } else { Err(format!("the driver gave {given:#x}")) });
        ptr.map(|ptr| Block { buffer, memory, ptr: ptr.cast() }).inspect_err(|_| unsafe { d.free_memory(memory, None) })
    })();
    made.inspect_err(|_| unsafe { d.destroy_buffer(buffer, None) })
}

impl Ground {
    /// Asked for before the process has any other card memory: afterwards the addresses may be taken.
    pub fn new(dev: &dyn Card) -> Result<Self, String> {
        let make = |of: Stretch| block(dev, of).map(|made| (of, made)).map_err(|e| format!("{}: {} bytes at {:#x} for the records: {e}", dev.name(), of.len, of.at));
        let low = make(LOW)?;
        let high = make(HIGH).inspect_err(|_| low.1.destroy(dev.device()))?;
        let ground = Self { blocks: [low, high], picks: Vec::new(), k_high: k_high_of(dev.vendor()) };
        for (of, block) in &ground.blocks {
            unsafe { std::ptr::write_bytes(block.ptr, 0, of.len as usize) };
        }
        ground.nulls(HELD.at, VIEW_HEAP_PLACES as usize)?;
        ground.nulls(NULL_TABLE.at, (NULL_TABLE.len / VIEW_BYTES) as usize)?;
        Ok(ground)
    }

    /// No work of the card may use it any more.
    pub fn destroy(&self, d: &ash::Device) {
        for (_, block) in &self.blocks {
            block.destroy(d);
        }
    }

    fn write(&self, at: u64, bytes: &[u8]) -> Result<(), String> {
        let len = bytes.len() as u64;
        let home = self.blocks.iter().find(|(of, _)| of.at <= at && at + len <= of.at + of.len);
        let (of, block) = home.ok_or_else(|| format!("{len} bytes at {at:#x} lie outside the records' memory"))?;
        // SAFETY: inside the mapped block, checked above.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), block.ptr.add((at - of.at) as usize), bytes.len()) };
        Ok(())
    }

    fn nulls(&self, at: u64, count: usize) -> Result<(), String> {
        let given = Given { buffers: &[], sink: 0, fault_ring: (0, 0), k_high: self.k_high };
        let bytes: Vec<u8> = given.null().iter().flat_map(|w| w.to_le_bytes()).collect();
        self.write(at, &bytes.repeat(count))
    }

    /// Lays a case where the one before lay, which must have ended on the card; its picks are gone. The answer has the words to push.
    pub fn lay(&mut self, form: &RecordsForm, buffers: &[(u64, u64)], sink: u64, fault_ring: (u64, u32)) -> Result<Laid, String> {
        if form.k_high != self.k_high {
            return Err(format!("the case's modules were made for addresses above {:#x}_00000000, this card has the records above {:#x}_00000000", form.k_high, self.k_high));
        }
        let given = &Given { buffers, sink, fault_ring, k_high: self.k_high };
        let laid = lay_out(form, given)?;
        for (at, places) in std::mem::take(&mut self.picks) {
            self.nulls(at, places)?;
        }
        for (at, bytes) in &laid.writes {
            self.write(*at, bytes)?;
            if *at < HELD.end() {
                self.picks.push((*at, bytes.len() / VIEW_BYTES as usize));
            }
        }
        Ok(laid)
    }
}

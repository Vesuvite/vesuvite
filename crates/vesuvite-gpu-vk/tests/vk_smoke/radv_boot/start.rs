//! vesuvite's whole start on the chip (by us only the empty lists of its end), and the title's start with an address of its own taken.

use vesuvite_gpu_abi::graphics_heap::{CARD, HELD, ROOM};
use vesuvite_gpu_abi::{AccelStructLevel, BufferId};
use vesuvite_gpu_vk::StartError;

use super::*;
use crate::shared_ram::reserve;

/// Bytes of the one memory of view pool and heap below the heap's buffer, by way L.
const ONE_LEAD: u64 = 0xb1_0000;
const LINE: u64 = 64 << 10;
/// Where our own memory with an address ends by way L.
const LOW_END: u64 = 64 << 30;

pub(super) fn start() -> String {
    let backend = titles_start();
    assert!(logs::way_l(), "the device's way to the title's addresses is not L (the driver must also have called our function for that)");
    assert!(logs::said("in one memory with the view pool, at the title's addresses (way L)").is_some(), "the heap was not taken as one memory");
    let heap = backend.graphics_heap().expect("made at start");
    let front = heap.front.expect("the view pool has memory");
    assert!(heap.at_title_address() && heap.held && heap.cpu.is_some(), "{heap:x?}");
    assert_eq!((backend.buffer_gpu_address(heap.buffer), backend.buffer_gpu_address(front)), (CARD.at, HELD.at));
    assert_eq!(backend.graphics_heap_lead(), Some(ONE_LEAD), "bytes of the one memory below the heap");
    let set0 = set0_lies_in_32_bit_memory(backend);
    let low = our_memory_lies_low(backend);
    let rays = ray_structures_lie_high(backend);
    end(backend, &[]);
    format!("way L, heap {:#x} and view pool {:#x} in one memory (lead {ONE_LEAD:#x}), {set0}, {low}, {rays}", CARD.at, HELD.at)
}

/// The number a field of a log line has.
fn field(line: &str, name: &str) -> u32 {
    let from = line.split_once(&format!("{name}=")).unwrap_or_else(|| panic!("no {name} in: {line}")).1;
    from.split(' ').next().expect("a number").parse().unwrap_or_else(|_| panic!("no number for {name} in: {line}"))
}

/// The memory types a buffer of `usage` may lie in, by a buffer that never gets memory.
fn types_of(usage: vk::BufferUsageFlags) -> u32 {
    let device = VkDevice::new(VkInstance::new(&[]).expect("instance"), &[]).expect("device");
    let info = vk::BufferCreateInfo::default().size(LINE).usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
    // SAFETY: a buffer of this device, used for nothing else.
    unsafe {
        let buffer = device.raw.create_buffer(&info, None).expect("a buffer");
        let types = device.raw.get_buffer_memory_requirements(buffer).memory_type_bits;
        device.raw.destroy_buffer(buffer, None);
        types
    }
}

fn set0_lies_in_32_bit_memory(backend: &VulkanBackend) -> String {
    let line = logs::said("mapped card memory taken at start").expect("the start's line on its mapped blocks");
    let (set0, wide) = (field(&line, "set0_type"), field(&line, "memory_type"));
    // A plain set takes none of the block: bytes in use are the start's set in a descriptor buffer.
    let used = backend.memory_stats().expect("counted").mapped.blocks.iter().find(|b| b.name == "set0").expect("the block of set 0").used;
    assert!(used > 0, "the start's set 0 is not a descriptor buffer in its block");
    // RADV gives a descriptor buffer only its types with 32-bit addresses.
    let descriptors = types_of(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT);
    assert!(descriptors & (1 << set0) != 0, "set 0 lies in type {set0}, a descriptor buffer may lie in {descriptors:#x}");
    assert!(descriptors & (1 << wide) == 0, "the driver keeps no types apart for descriptor buffers ({descriptors:#x}, wide {wide})");
    format!("set 0 is a descriptor buffer of {} MiB in type {set0} (of {descriptors:#x}; other blocks in type {wide})", used >> 20)
}

fn low(backend: &VulkanBackend, buffer: BufferId, bytes: u64) -> u64 {
    let at = backend.buffer_gpu_address(buffer);
    assert!(at != 0 && at + bytes <= LOW_END, "a buffer of ours of {bytes} bytes lies at {at:#x}, not below {LOW_END:#x}");
    at
}

fn our_memory_lies_low(backend: &VulkanBackend) -> String {
    let asked = [
        (MemoryKind::Card, MemoryPool::Copies, LINE),
        (MemoryKind::Card, MemoryPool::Geometry, 8 << 20),
        (MemoryKind::Card, MemoryPool::Bind, 64 << 20),
        (MemoryKind::Card, MemoryPool::Diagnostics, LINE),
        (MemoryKind::Upload, MemoryPool::Upload, 1 << 20),
        (MemoryKind::ReadBack, MemoryPool::ReadBack, 1 << 20),
    ];
    let made: Vec<BufferId> = asked
        .iter()
        .map(|&(kind, pool, bytes)| {
            let buffer = backend.create_buffer(kind, pool, bytes, true, false).expect("a buffer of ours");
            low(backend, buffer, bytes);
            buffer
        })
        .collect();
    made.into_iter().for_each(|buffer| backend.destroy_buffer(buffer));
    format!("{} buffers of ours below 64 GiB", asked.len())
}

fn ray_structures_lie_high(backend: &VulkanBackend) -> String {
    let memory = backend.create_buffer(MemoryKind::Card, MemoryPool::RayTracing, 1 << 20, true, true).expect("memory for a ray structure");
    let structure = backend.create_accel_struct(AccelStructLevel::BottomLevel, memory, 0, 1 << 20).expect("a ray structure");
    let at = [backend.buffer_gpu_address(memory), backend.accel_struct_gpu_address(structure)];
    assert!(at.iter().all(|&at| at >> 48 == 0xffff), "a ray structure is not in the upper half: {at:#x?}");
    backend.destroy_accel_struct(structure);
    backend.destroy_buffer(memory);
    format!("a ray structure at {:#x}", at[1])
}

/// Another device of this process holds 64 KiB in the middle of the heap: the start is refused with the sentence for it, and succeeds once the memory is given back.
pub(super) fn occupied() -> String {
    reserve(ROOM.at, ROOM.len);
    the_device_asked_for();
    let at = (CARD.at + CARD.len / 2) & !(LINE - 1);
    let device = VkDevice::new(VkInstance::new(&[]).expect("instance"), &[]).expect("device");
    card_case::watch_device(&device);
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let resources = ResourceStore::new(Arc::clone(&device), Arc::clone(&memory));
    let holder = memory.create_fixed(&resources, at as *mut u8, LINE, MemoryKind::Card).expect("the occupant's memory");
    assert_eq!(holder.gpu_va, at, "the address is not taken: nothing would be tried");
    logs::nothing_wrong("with the address taken");
    let why = match VulkanBackend::new_for_title(WindowSurfaceDesc::Headless) {
        Err(StartError::NoRecords(why)) => why,
        Err(other) => panic!("another refusal: {other:?}"),
        Ok(_) => panic!("the start was not refused though {at:#x} is taken"),
    };
    println!("refused: {why}");
    let begins = format!("the driver refuses the address {:#x} of the title's graphics heap and view heap: ", HELD.at);
    let ends = "; the driver takes its addresses from us (way L), and memory by a wish lay at the one tried at the start";
    assert!(why.starts_with(&begins) && why.ends_with(ends), "not the sentence for a taken address: {why}");
    assert!(why.contains("none at the title's address 0x20000000") && why.contains("libdrm refused"), "not refused by the taken address: {why}");
    // The engine's own errors of the refused tries.
    logs::forget();
    memory.release_fixed(&resources, holder.buffer);
    drop((resources, memory));
    card_case::end_device(device);
    let backend: &'static VulkanBackend = Box::leak(Box::new(start_backend()));
    card_case::watch_backend(backend);
    assert!(backend.graphics_heap().is_some_and(|heap| heap.at_title_address()), "with the address free the start must have it");
    end(backend, &[]);
    format!("refused with {at:#x} taken, started with it free")
}

//! The addresses the later heaps are planned at (geometry pieces, alias pool, buffer heap, list memory), taken on the card beside what a start and a game take, and one memory object under two chosen addresses. Each case runs in a process of its own (`graphics_heap::fresh_process`).

use ash::vk;
use vesuvite_gpu_abi::address_map;

use super::graphics_heap::{bare, fill, fresh_process, occupy, wrong_words};
use super::*;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
const PIECES: (u64, u64) = (address_map::PIECES.at, address_map::PIECES.len);
const ALIAS: (u64, u64) = (address_map::ALIAS_POOL.at, address_map::ALIAS_POOL.len);
const BUFFERS: (u64, u64) = (address_map::BUFFER_HEAP.at, address_map::BUFFER_HEAP.len);
const LISTS: (u64, u64) = (address_map::LIST_MEMORY.at, address_map::LIST_MEMORY.len);

#[test]
#[ignore = "takes about 2 GiB of card memory, in 10 processes one after another"]
fn the_planned_addresses_are_free_on_the_card_and_the_pools_window_is_one_buffer() {
    for _ in 0..5 {
        fresh_process("map");
        fresh_process("alias");
    }
}

#[test]
fn one_memory_object_shows_the_same_bytes_at_two_chosen_addresses() {
    for _ in 0..5 {
        fresh_process("shared");
    }
}

/// The whole map at once, all of it as addresses, with ordinary card memory before and after.
pub(super) fn map() -> String {
    let (device, memory) = bare();
    let heap = memory.take_graphics_heap().expect("the graphics heap");
    let resources = ResourceStore::new(Arc::clone(&device), Arc::clone(&memory));
    assert!(memory.publish_graphics_heap(&resources, heap).at_title_address());
    let ordinary = |n: u64, bytes: u64| {
        for _ in 0..n {
            memory.create_heap(MemoryKind::Card, MemoryPool::Textures, bytes, true).expect("ordinary card memory");
        }
    };
    ordinary(1, GIB);
    ordinary(300, 64 << 10);
    let mut held: Vec<(u64, vk::Buffer)> = (0..PIECES.1 / (64 * MIB)).map(|i| PIECES.0 + i * 64 * MIB).map(|at| (at, occupy(&device, at, 64 * MIB))).collect();
    let (_, pool) = resources.create_reserved_buffer_at(ALIAS.1, ALIAS.0).expect("the window in one buffer");
    assert_eq!(pool, ALIAS.0);
    held.extend([BUFFERS, LISTS].map(|(at, len)| (at, occupy(&device, at, len))));
    ordinary(300, 64 << 10);
    ordinary(1, 256 * MIB);
    for &(at, buffer) in &held {
        let given = unsafe { device.raw.get_buffer_opaque_capture_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        assert_eq!(given, at);
        unsafe { device.raw.destroy_buffer(buffer, None) };
    }
    format!("{} addresses and the pool's window where asked", held.len())
}

/// The alias pool's window as one buffer beside a whole backend made for the title, with memory under a few of its parts: near its start, across 4 GiB and at its end. What the card writes there it reads there and, one 64 KiB line on, in a second buffer over the same memory (a 12-byte typed view's); between the parts it reads 0.
pub(super) fn alias() -> String {
    const LINE: u64 = 64 << 10;
    const PART: u64 = 2 * MIB;
    let backend = VulkanBackend::new_for_title(WindowSurfaceDesc::Headless).expect("the start");
    let (pool, card) = backend.create_reserved_buffer_at(ALIAS.1, ALIAS.0).expect("the window in one buffer");
    assert_eq!((card, backend.buffer_gpu_address(pool)), (ALIAS.0, ALIAS.0));
    let other = backend.create_reserved_buffer(ALIAS.1 - LINE, 0).expect("a second one");
    let places = [PART, 4 * GIB - PART, 4 * GIB, ALIAS.1 - PART];
    let heap = backend.create_heap(MemoryKind::Card, MemoryPool::AliasPool, PART * places.len() as u64, false).expect("memory");
    let tiles = (PART / LINE) as u32;
    let map = |mapped: bool| {
        let ops: Vec<SparseBindOp> = (0u32..)
            .zip(places)
            .flat_map(|(i, at)| {
                [(pool, 0), (other, 1)].map(|(buffer, line)| SparseBindOp { buffer, tile_offset: (at / LINE) as u32 - line, tile_count: tiles, heap: mapped.then_some((heap, i * tiles)) })
            })
            .collect();
        let fence = backend.create_fence(0).expect("fence");
        backend.queue_bind_sparse(QueueKind::Graphics, &ops, None, Some((fence, 1))).expect("bound");
        assert!(backend.fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS).expect("waited"));
        backend.destroy_fence(fence);
    };
    map(true);
    for (i, &at) in places.iter().enumerate() {
        fill(&backend, pool, at, PART, 0x3000 + i as u32);
    }
    let wrong = |buffer, line: u64| -> Vec<usize> { places.iter().enumerate().map(|(i, &at)| wrong_words(&backend, buffer, at - line, PART, 0, 0x3000 + i as u32)).collect() };
    assert_eq!((wrong(pool, 0), wrong(other, LINE)), (vec![0; 4], vec![0; 4]));
    // Writes to a part without memory go nowhere, and it reads 0: beside a part with memory, and after its memory went.
    let zeros = |from: u64| {
        let back = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, PART, false, false).expect("readback");
        let words = unsafe { std::slice::from_raw_parts_mut(backend.buffer_mapped_ptr(back).expect("mapped").cast::<u32>(), PART as usize / 4) };
        words.fill(0xDEAD_BEEF);
        let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
        backend.cmd_copy_buffer_region(cmd, back, 0, pool, from, PART);
        submit_and_wait(&backend, QueueKind::Graphics, cmd);
        backend.destroy_cmd_list(cmd);
        let all = words.iter().all(|&w| w == 0);
        backend.destroy_buffer(back);
        all
    };
    fill(&backend, pool, 2 * PART, PART, 0x77);
    assert!(zeros(2 * PART) && zeros(0));
    map(false);
    assert!(places.into_iter().all(zeros));
    for buffer in [other, pool] {
        backend.destroy_buffer(buffer);
    }
    backend.destroy_heap(heap);
    format!("{:#x}+{:#x}, 0 wrong words in {} parts, 0 read between them", ALIAS.0, ALIAS.1, places.len())
}

/// Two buffers at chosen addresses 1 GiB apart over one memory object, the second 1 MiB further into it: what the card writes through one it reads through the other.
pub(super) fn shared() -> String {
    const LEN: u64 = 16 * MIB;
    const APART: u64 = MIB;
    let (device, _memory) = bare();
    let raw = &device.raw;
    let buffer = |at: u64| {
        let mut ask = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(at);
        let info = vk::BufferCreateInfo::default()
            .size(LEN)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .flags(vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY)
            .push_next(&mut ask);
        unsafe { raw.create_buffer(&info, None) }.expect("the address is free")
    };
    let (a, b) = (buffer(ALIAS.0), buffer(ALIAS.0 + GIB));
    let back = unsafe { raw.create_buffer(&vk::BufferCreateInfo::default().size(LEN).usage(vk::BufferUsageFlags::TRANSFER_DST), None) }.unwrap();
    let props = unsafe { device.instance.instance.get_physical_device_memory_properties(device.instance.physical_device) };
    let of = |bits: u32, want: vk::MemoryPropertyFlags| {
        (0..props.memory_type_count).find(|&i| bits >> i & 1 != 0 && props.memory_types[i as usize].property_flags.contains(want)).expect("a memory type")
    };
    let alloc = |size: u64, memory_type: u32| {
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS | vk::MemoryAllocateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY);
        let info = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(memory_type).push_next(&mut flags);
        unsafe { raw.allocate_memory(&info, None) }.expect("memory")
    };
    let needs = unsafe { raw.get_buffer_memory_requirements(a) };
    let card = alloc(LEN + APART, of(needs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL));
    let back_needs = unsafe { raw.get_buffer_memory_requirements(back) };
    let ram = alloc(back_needs.size, of(back_needs.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT));
    unsafe {
        raw.bind_buffer_memory(a, card, 0).expect("the first");
        raw.bind_buffer_memory(b, card, APART).expect("the second over the same memory");
        raw.bind_buffer_memory(back, ram, 0).unwrap();
    }
    let address = |buffer| unsafe { raw.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
    assert_eq!((address(a), address(b)), (ALIAS.0, ALIAS.0 + GIB));

    let slot = &device.graphics_queue;
    let queue = unsafe { raw.get_device_queue(slot.family, slot.index) };
    let pool = unsafe { raw.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(slot.family), None) }.unwrap();
    let cmd = unsafe { raw.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)) }.unwrap()[0];
    let behind = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
    let wait = || unsafe { raw.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &behind, &[], &[]) };
    let copy = [vk::BufferCopy::default().size(LEN)];
    unsafe {
        raw.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
        raw.cmd_fill_buffer(cmd, b, 0, LEN, 0xBBBB_BBBB);
        wait();
        raw.cmd_fill_buffer(cmd, a, 0, LEN, 0xAAAA_AAAA);
        wait();
        raw.cmd_copy_buffer(cmd, b, back, &copy);
        raw.end_command_buffer(cmd).unwrap();
        let cmds = [cmd];
        let fence = raw.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        raw.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence).unwrap();
        raw.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS).expect("the card finished");
        let words = std::slice::from_raw_parts(raw.map_memory(ram, 0, LEN, vk::MemoryMapFlags::empty()).unwrap().cast::<u32>(), LEN as usize / 4);
        let split = ((LEN - APART) / 4) as usize;
        let wrong = words[..split].iter().filter(|&&w| w != 0xAAAA_AAAA).count() + words[split..].iter().filter(|&&w| w != 0xBBBB_BBBB).count();
        assert_eq!(wrong, 0, "the second buffer shows what the first wrote where they share memory, and its own bytes behind it");
        raw.destroy_fence(fence, None);
        raw.destroy_command_pool(pool, None);
        for buffer in [a, b, back] {
            raw.destroy_buffer(buffer, None);
        }
        raw.free_memory(card, None);
        raw.free_memory(ram, None);
    }
    "two chosen addresses over one memory object, 0 wrong words".into()
}

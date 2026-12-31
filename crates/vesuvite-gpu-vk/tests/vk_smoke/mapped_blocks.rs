use vesuvite_gpu_abi::{MappedBlockStats, MappedCardStats};

use super::device_gate::skip;
use super::*;

const MIB: u64 = 1 << 20;

fn mapped(backend: &VulkanBackend) -> MappedCardStats {
    backend.memory_stats().expect("the Vulkan backend counts its memory").mapped
}

fn block(backend: &VulkanBackend, name: &str) -> MappedBlockStats {
    *mapped(backend).blocks.iter().find(|b| b.name == name).expect("a block of that name")
}

/// Writes `buffer` through its mapping and has the card copy the bytes back.
fn card_reads_what_the_cpu_wrote(backend: &VulkanBackend, buffer: BufferId, bytes: u64) {
    let words = (bytes / 4) as usize;
    let back = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, bytes, false, false).unwrap();
    let to = backend.buffer_mapped_ptr(buffer).expect("mapped, on the card or in RAM").cast::<u32>();
    let from = backend.buffer_mapped_ptr(back).unwrap().cast::<u32>();
    for i in 0..words {
        unsafe { to.add(i).write((i as u32).wrapping_mul(0x9E37_79B9)) };
    }
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).unwrap();
    backend.cmd_copy_buffer_region(cmd, back, 0, buffer, 0, bytes);
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    let got = unsafe { std::slice::from_raw_parts(from, words) };
    assert!(got.iter().enumerate().all(|(i, &w)| w == (i as u32).wrapping_mul(0x9E37_79B9)));
    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(back);
}

/// Every block is taken at start, fills, moves to RAM under its own count, and is whole again once empty.
#[test]
fn mapped_blocks_are_taken_first_overflow_to_ram_and_stay() {
    let backend = create_backend();
    let start = mapped(&backend);
    if start.blocks.iter().all(|b| b.taken == 0) && start.refused == 0 {
        return skip("the device has no resizable BAR");
    }
    assert_eq!(start.held_before, 0, "nothing on the card comes before the blocks");
    if start.refused != 0 {
        return skip("other programs hold the card memory the CPU can map");
    }
    // The set's block is as large as the device's descriptors make it: 16.1 MiB for 262,144 slots on an RTX 4090.
    let set0 = start.blocks[1].taken / MIB;
    assert_eq!(start.blocks.map(|b| (b.name, b.taken / MIB)), [("tables", 72), ("set0", set0), ("directory", 16), ("upload", 208), ("answers", 8), ("windows", 16)]);
    assert_eq!(set0 == 0, backend.plain_records(), "a tool has the final set's block too; a plain set needs none");

    let users = [
        ("tables", MemoryKind::UploadCard, MemoryPool::Bind, 4 * MIB),
        ("set0", MemoryKind::CardMapped, MemoryPool::Set0, set0 * MIB),
        ("directory", MemoryKind::CardMapped, MemoryPool::Directory, 16 * MIB),
        ("upload", MemoryKind::UploadCard, MemoryPool::Upload, 16 * MIB),
        ("answers", MemoryKind::CardMapped, MemoryPool::Bind, 2 * MIB),
        ("windows", MemoryKind::CardMapped, MemoryPool::Copies, 4 * MIB),
    ];
    let users = users.map(|user| (user.3 != 0).then_some(user));
    let mut held = Vec::new();
    for (name, kind, pool, bytes) in users.into_iter().flatten() {
        let before = mapped(&backend);
        let mut first = None;
        loop {
            let buffer = backend.create_buffer(kind, pool, bytes, true, false).expect("RAM takes what the block cannot");
            held.push(buffer);
            first.get_or_insert(buffer);
            if !backend.buffer_on_card(buffer) {
                break;
            }
            assert!(held.len() < 100, "{name} never fills");
        }
        card_reads_what_the_cpu_wrote(&backend, first.unwrap(), 64 << 10);
        card_reads_what_the_cpu_wrote(&backend, *held.last().unwrap(), 64 << 10);
        let after = mapped(&backend);
        for (b, a) in before.blocks.iter().zip(&after.blocks) {
            let expected = if a.name == name { (1, bytes) } else { (b.moved, b.moved_bytes) };
            assert_eq!((a.moved, a.moved_bytes), expected, "{} while {name} is full", a.name);
        }
        assert!(block(&backend, name).used + bytes > block(&backend, name).taken);
    }
    held.drain(..).for_each(|b| backend.destroy_buffer(b));

    let empty = mapped(&backend);
    assert!(empty.blocks.iter().all(|b| b.used == 0 && b.peak == b.taken), "{empty:?}");
    for (user, taken) in users.into_iter().zip(start.blocks.map(|b| b.taken)) {
        let Some((name, kind, pool, _)) = user else { continue };
        let whole = backend.create_buffer(kind, pool, taken, true, false).unwrap();
        assert!(backend.buffer_on_card(whole), "{name} is no longer whole");
        backend.destroy_buffer(whole);
    }
    let end = mapped(&backend);
    eprintln!("{end:?}");
    assert_eq!(end.asked_after_start, 0);
    assert_eq!(end.blocks.map(|b| b.taken), start.blocks.map(|b| b.taken));
}

/// The final view slots: one descriptor buffer as large as its block, and a second one in RAM, counted.
#[test]
fn the_slots_block_holds_one_descriptor_buffer_the_cpu_writes_in_place() {
    let device = VkDevice::new(VkInstance::new(&[]).expect("instance"), &[]).expect("device");
    let Some(alignment) = device.desc_buffer.as_ref().map(|caps| caps.offset_alignment) else {
        return skip("the device has no descriptor buffers");
    };
    let memory = MemoryManager::new(Arc::clone(&device));
    memory.take_mapped_blocks(26 * MIB).expect("the blocks");
    let block = || memory.memory_stats().mapped.blocks.into_iter().find(|b| b.name == "set0").unwrap();
    if block().taken == 0 {
        return skip("no resizable BAR, or other programs hold the card memory the CPU can map");
    }
    let made = [26 * MIB, MIB].map(|size| memory.descriptor_buffer(size).expect("made"));
    assert_eq!(made.each_ref().map(|b| b.on_card), [true, false], "the first fills the block");
    for b in &made {
        assert!(b.address != 0 && b.address.is_multiple_of(alignment) && b.token.mapped.is_some_and(|p| !p.is_null()));
    }
    let full = block();
    assert_eq!((full.used, full.moved, full.moved_bytes), (26 * MIB, 1, MIB));
    for b in made {
        // SAFETY: nothing was submitted that names it.
        unsafe { device.raw.destroy_buffer(b.buffer, None) };
        memory.free(b.token);
    }
    assert_eq!(block().used, 0);
}

#[test]
fn a_compile_only_backend_takes_no_blocks() {
    let backend = VulkanBackend::new_compile_only().expect("compile-only backend");
    assert!(mapped(&backend).blocks.iter().all(|b| b.taken == 0));
    let buffer = backend.create_buffer(MemoryKind::UploadCard, MemoryPool::Bind, 4096, true, false).unwrap();
    assert!(!backend.buffer_on_card(buffer) && backend.buffer_mapped_ptr(buffer).is_some());
    backend.destroy_buffer(buffer);
}

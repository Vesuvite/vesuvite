use super::*;

const TYPE: u32 = 4;
const SET0: u64 = 17 * MIB;

fn pool() -> Mutex<SlabPoolInner> {
    Mutex::new(SlabPoolInner { next_slab_id: 1, slabs: HashMap::new(), by_bucket: HashMap::new() })
}

fn given(memory_type: u32) -> BackendResult<Taken> {
    Ok(Taken { memory_type, memory: vk::DeviceMemory::null(), mapped: None })
}

fn opened(refuse: Option<MappedBlock>) -> (MappedBooks, Mutex<SlabPoolInner>) {
    let (books, pool) = (MappedBooks::default(), pool());
    books
        .take(&pool, MappedBlock::of_a_run(SET0), |block, _| match refuse {
            Some(r) if r == block => Err(BackendError::OutOfMemory("full".into())),
            _ => given(TYPE),
        })
        .unwrap();
    (books, pool)
}

fn stats(books: &MappedBooks, pool: &Mutex<SlabPoolInner>) -> MappedCardStats {
    books.stats(&pool.lock().unwrap())
}

#[test]
fn every_mapped_request_has_a_block_and_no_other_has() {
    use MemoryPool as P;
    assert_eq!(MappedBlock::of(MemoryKind::UploadCard, P::Bind), Some(MappedBlock::Tables));
    assert_eq!(MappedBlock::of(MemoryKind::CardMapped, P::Directory), Some(MappedBlock::Directory));
    assert_eq!(MappedBlock::of(MemoryKind::CardMapped, P::Set0), Some(MappedBlock::Set0));
    assert_eq!(MappedBlock::of(MemoryKind::UploadCard, P::Upload), Some(MappedBlock::Upload));
    assert_eq!(MappedBlock::of(MemoryKind::CardMapped, P::Bind), Some(MappedBlock::Answers));
    assert_eq!(MappedBlock::of(MemoryKind::CardMapped, P::Copies), Some(MappedBlock::Windows));
    for pool in vesuvite_gpu_abi::VkMemoryStats::POOLS {
        for kind in [MemoryKind::UploadCard, MemoryKind::CardMapped] {
            assert!(MappedBlock::of(kind, pool).is_some(), "{kind:?} {pool:?}");
        }
        for kind in [MemoryKind::Card, MemoryKind::Upload, MemoryKind::ReadBack, MemoryKind::Shared] {
            assert_eq!(MappedBlock::of(kind, pool), None, "{kind:?} {pool:?}");
        }
    }
}

#[test]
fn blocks_are_asked_for_once_in_order_and_never_again() {
    let (books, pool) = (MappedBooks::default(), pool());
    let mut asked = Vec::new();
    books
        .take(&pool, MappedBlock::of_a_run(SET0), |block, _| {
            asked.push(block);
            given(TYPE)
        })
        .unwrap();
    assert_eq!(asked, MappedBlock::ALL);
    let taken = stats(&books, &pool);
    assert_eq!(taken.blocks.map(|b| b.taken), MappedBlock::ALL.map(|b| b.bytes(SET0)));
    assert_eq!(taken.blocks.iter().map(|b| b.taken).sum::<u64>(), 320 * MIB + SET0);
    assert_eq!((taken.refused, taken.asked_after_start), (0, 0));
    assert!(!taken_late(200 * MIB) && taken_late(2048 * MIB));
}

#[test]
fn a_run_without_the_final_set_takes_every_block_but_its_own_and_refuses_none() {
    let (books, pool) = (MappedBooks::default(), pool());
    books.take(&pool, MappedBlock::of_a_run(0), |_, _| given(TYPE)).unwrap();
    let taken = stats(&books, &pool);
    let expected = MappedBlock::ALL.map(|block| block.bytes(0));
    assert_eq!((taken.blocks.map(|b| b.taken), taken.refused), (expected, 0));
    assert_eq!(expected.iter().sum::<u64>(), 320 * MIB);
    assert_eq!(MappedBlock::of_a_run(SET0).map(|(block, _)| block).collect::<Vec<_>>(), MappedBlock::ALL);
}

#[test]
fn a_plain_final_set_asks_nothing_about_descriptor_buffers() {
    let (books, pool, props) = (MappedBooks::default(), pool(), rtx_4090());
    let mut taken = 0;
    books
        .take(&pool, MappedBlock::of_a_run(0), |block, _| {
            taken += 1;
            given(block_type(block, &props, 4, || panic!("a question only a descriptor buffer needs"))?)
        })
        .unwrap();
    assert_eq!((taken, books.refused.load(Ordering::Relaxed)), (5, 0));
}

#[test]
fn a_full_block_moves_to_ram_under_its_own_count_and_takes_from_no_other() {
    let (books, pool) = opened(None);
    let block = MappedBlock::Tables;
    let chunks: Vec<_> = (0..block.bytes(SET0) / (4 * MIB)).map(|_| books.place(&pool, block, 1 << TYPE, 4 * MIB, 256).expect("room")).collect();
    assert!(books.place(&pool, block, 1 << TYPE, 4 * MIB, 256).is_none());
    assert!(books.place(&pool, block, 1 << TYPE, 4 * MIB, 256).is_none());
    let full = stats(&books, &pool);
    let tables = full.blocks[block as usize];
    assert_eq!((tables.used, tables.peak, tables.moved, tables.moved_bytes), (block.bytes(SET0), block.bytes(SET0), 2, 8 * MIB));
    assert!(full.blocks.iter().filter(|b| b.name != "tables").all(|b| b.moved == 0 && b.used == 0));
    assert!(books.place(&pool, MappedBlock::Upload, 1 << TYPE, 32 * MIB, 256).is_some(), "another block has its own room");

    pool.lock().unwrap().release(chunks[3].slab_id, chunks[3].offset, 4 * MIB, |_| true).unwrap();
    let again = books.place(&pool, block, 1 << TYPE, 4 * MIB, 256).expect("room given back in the block is used again");
    assert_eq!((again.slab_id, again.offset), (chunks[3].slab_id, chunks[3].offset));
}

#[test]
fn a_refused_block_is_counted_stays_in_ram_and_leaves_the_others() {
    let (books, pool) = opened(Some(MappedBlock::Upload));
    let s = stats(&books, &pool);
    assert_eq!((s.refused, s.blocks[MappedBlock::Upload as usize].taken), (1, 0));
    assert!(books.place(&pool, MappedBlock::Upload, 1 << TYPE, MIB, 256).is_none());
    assert_eq!(stats(&books, &pool).blocks[MappedBlock::Upload as usize].moved, 1);
    for block in [MappedBlock::Tables, MappedBlock::Set0, MappedBlock::Directory, MappedBlock::Answers, MappedBlock::Windows] {
        assert!(books.place(&pool, block, 1 << TYPE, MIB, 256).is_some(), "{block:?}");
    }
}

#[test]
fn a_failed_mapping_is_a_refusal_and_a_lost_device_an_error() {
    let books = MappedBooks::default();
    let failed = || BackendError::Driver { code: -5, message: "vkMapMemory: ERROR_MEMORY_MAP_FAILED".into() };
    books.take(&pool(), MappedBlock::of_a_run(SET0), |_, _| Err(failed())).expect("the run goes on in RAM");
    assert_eq!(books.refused.load(Ordering::Relaxed), 6);
    let lost = MappedBooks::default().take(&pool(), MappedBlock::of_a_run(SET0), |_, _| Err(BackendError::DeviceLost("lost".into())));
    assert!(matches!(lost, Err(BackendError::DeviceLost(_))));
}

#[test]
fn empty_blocks_stay_when_ranges_go_and_when_the_card_is_out_of_memory() {
    let (books, pool) = opened(None);
    let mut inner = pool.lock().unwrap();
    let texture = (0, false, false, BUCKET_GENERAL);
    for _ in 0..2 {
        inner.insert(texture, Slab::new(vk::DeviceMemory::null(), 128 * MIB, 0, None, false, BUCKET_GENERAL));
    }
    drop(inner);
    for block in MappedBlock::ALL {
        let r = books.place(&pool, block, 1 << TYPE, MIB, 256).unwrap();
        let freed = pool.lock().unwrap().release(r.slab_id, r.offset, MIB, |_| true).unwrap();
        assert!(freed.returned.is_none() && !freed.streamed, "{block:?} is empty beside empty texture slabs and stays");
    }
    let taken = pool.lock().unwrap().take_spare();
    assert_eq!(taken.iter().map(|s| s.memory_type).collect::<Vec<_>>(), [0, 0], "out of memory gives back texture slabs alone");
    for block in MappedBlock::ALL {
        assert!(books.place(&pool, block, 1 << TYPE, block.bytes(SET0), 256).is_some(), "{block:?} is whole");
    }
}

#[test]
fn before_the_blocks_are_taken_everything_is_ram() {
    let (books, pool) = (MappedBooks::default(), pool());
    assert!(books.place(&pool, MappedBlock::Tables, 1 << TYPE, MIB, 256).is_none());
    assert_eq!(ram_kind(MemoryKind::UploadCard), MemoryKind::Upload);
    assert_eq!(ram_kind(MemoryKind::CardMapped), MemoryKind::Shared);
}

use vk::MemoryPropertyFlags as F;

const LOCAL: F = F::DEVICE_LOCAL;
const RAM: F = F::from_raw(F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw());
const CACHED: F = F::from_raw(RAM.as_raw() | F::HOST_CACHED.as_raw());
const MAPPED: F = F::from_raw(LOCAL.as_raw() | RAM.as_raw());
const AMD_COHERENT: F = F::from_raw(F::DEVICE_COHERENT_AMD.as_raw() | F::DEVICE_UNCACHED_AMD.as_raw());

fn table(heaps: &[u64], types: &[(F, u32)]) -> vk::PhysicalDeviceMemoryProperties {
    let mut p = vk::PhysicalDeviceMemoryProperties { memory_heap_count: heaps.len() as u32, memory_type_count: types.len() as u32, ..Default::default() };
    for (to, &size) in p.memory_heaps.iter_mut().zip(heaps) {
        *to = vk::MemoryHeap::default().size(size);
    }
    for (to, &(flags, heap)) in p.memory_types.iter_mut().zip(types) {
        *to = vk::MemoryType::default().property_flags(flags).heap_index(heap);
    }
    p
}

/// RADV with all card memory visible, `radv_physical_device_init_mem_types` of Mesa 26.3.1, as vulkaninfo shows it too: RAM is heap 0.
fn radv() -> vk::PhysicalDeviceMemoryProperties {
    let own = [(LOCAL, 1), (LOCAL, 1), (RAM, 0), (MAPPED, 1), (MAPPED, 1), (CACHED, 0), (CACHED, 0)];
    let uncached = [(LOCAL, 1), (RAM, 0), (MAPPED, 1), (CACHED, 0)].map(|(flags, heap)| (flags | AMD_COHERENT, heap));
    table(&[8 << 30, 16 << 30], &[&own[..], &uncached].concat())
}

/// Its types with `RADEON_FLAG_32BIT`, all that `radv_get_buffer_memory_requirements` leaves a descriptor buffer.
const RADV_32BIT: u32 = 1 << 1 | 1 << 4 | 1 << 6;

/// The RTX 4090's table, from vulkaninfo.
fn rtx_4090() -> vk::PhysicalDeviceMemoryProperties {
    table(&[25_757_220_864, 49_883_022_336], &[(F::empty(), 1), (LOCAL, 0), (RAM, 1), (CACHED, 1), (MAPPED, 0)])
}

/// The blocks as a start takes them on a card with `props`, whose descriptor buffers may lie in `set0_bits`.
fn started(props: &vk::PhysicalDeviceMemoryProperties, set0_bits: u32) -> (MappedBooks, Mutex<SlabPoolInner>, Vec<(MappedBlock, u32)>) {
    let (books, pool, mut asked) = (MappedBooks::default(), pool(), Vec::new());
    let (wide, _) = detect_rebar_memory_type(props).expect("mapped card memory");
    books
        .take(&pool, MappedBlock::of_a_run(SET0), |block, _| {
            let memory_type = block_type(block, props, wide, || Ok(set0_bits))?;
            asked.push((block, memory_type));
            given(memory_type)
        })
        .unwrap();
    (books, pool, asked)
}

#[test]
fn on_radv_set0_alone_is_taken_from_the_32_bit_type() {
    let (books, _, asked) = started(&radv(), RADV_32BIT);
    assert_eq!(asked, MappedBlock::ALL.map(|block| (block, if block == MappedBlock::Set0 { 4 } else { 3 })));
    assert_eq!(books.refused.load(Ordering::Relaxed), 0);
    assert!(books.took_from(3) && books.took_from(4) && !books.took_from(6));
}

#[test]
fn on_radv_set0_is_looked_up_where_it_was_taken() {
    let (books, pool, _) = started(&radv(), RADV_32BIT);
    let range = books.place(&pool, MappedBlock::Set0, RADV_32BIT, SET0, 256).expect("its own block, whole");
    assert_eq!(pool.lock().unwrap().slabs[&range.slab_id].memory_type, 4);
    let set0 = stats(&books, &pool).blocks[MappedBlock::Set0 as usize];
    assert_eq!((set0.taken, set0.used, set0.peak, set0.moved), (SET0, SET0, SET0, 0));
    for block in MappedBlock::ALL.into_iter().filter(|&b| b != MappedBlock::Set0) {
        let range = books.place(&pool, block, !RADV_32BIT, MIB, 256).expect("an ordinary buffer's block");
        assert_eq!(pool.lock().unwrap().slabs[&range.slab_id].memory_type, 3, "{block:?}");
    }
}

#[test]
fn a_buffer_that_may_not_lie_in_its_block_gets_nothing_of_it() {
    let (books, pool, _) = started(&radv(), RADV_32BIT);
    assert!(books.place(&pool, MappedBlock::Set0, !RADV_32BIT, MIB, 256).is_none());
    assert!(books.place(&pool, MappedBlock::Upload, RADV_32BIT, MIB, 256).is_none());
    assert!(stats(&books, &pool).blocks.iter().all(|b| b.used == 0));
}

#[test]
fn on_the_4090_every_block_is_taken_from_its_one_mapped_type_as_before() {
    let props = rtx_4090();
    assert_eq!(detect_rebar_memory_type(&props).map(|(ty, _)| ty), Some(4));
    for bits in [0b1_1111, 1 << 4] {
        let (books, pool, asked) = started(&props, bits);
        assert_eq!(asked, MappedBlock::ALL.map(|block| (block, 4)));
        assert!(books.place(&pool, MappedBlock::Set0, bits, SET0, 256).is_some());
    }
}

#[test]
fn no_common_type_is_a_refusal_with_its_reason() {
    let ram_alone = 1 << 6;
    let (books, pool, asked) = started(&radv(), ram_alone);
    assert!(asked.iter().all(|&(block, ty)| block != MappedBlock::Set0 && ty == 3), "the driver is not asked for it: {asked:?}");
    let s = stats(&books, &pool);
    assert_eq!((s.refused, s.blocks[MappedBlock::Set0 as usize].taken), (1, 0));
    assert!(books.place(&pool, MappedBlock::Set0, ram_alone, SET0, 256).is_none());
    assert_eq!(stats(&books, &pool).blocks[MappedBlock::Set0 as usize].moved, 1);

    let Err(BackendError::Unsupported(why)) = set0_type(&radv(), ram_alone) else { panic!("refused as unsupported") };
    // By "(descriptor buffer)" `vesuvite-gpu`'s `shader_interface::refused` sorts it as the device's.
    for part in ["final set 0 (descriptor buffer)", "types 0x40", "type Some(3)"] {
        assert!(why.contains(part), "{part}: {why}");
    }
}

use super::*;

mod priority_tests {
    use super::*;
    use MemoryPriority as P;

    #[test]
    fn tiers_are_ordered_and_in_range() {
        let values = [P::Critical, P::General, P::Streamed, P::Cold].map(P::value);
        assert_eq!(values, [1.0, 0.75, 0.5, 0.25]);
        assert!(values.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn every_card_pool_has_a_tier() {
        let tier = |pool| P::of_allocation(MemoryKind::Card, pool);
        for pool in [
            MemoryPool::RayTracing,
            MemoryPool::FedHeap,
            MemoryPool::AliasPool,
            MemoryPool::Bind,
            MemoryPool::FrameGen,
            MemoryPool::Sharpen,
        ] {
            assert_eq!(tier(pool), P::Critical, "{pool:?}");
        }
        assert_eq!(tier(MemoryPool::Textures), P::General);
        assert_eq!(tier(MemoryPool::Copies), P::General);
        assert_eq!(tier(MemoryPool::Streamed), P::Streamed);
        assert_eq!(tier(MemoryPool::Geometry), P::Streamed);
        for pool in [MemoryPool::Upload, MemoryPool::ReadBack, MemoryPool::Diagnostics] {
            assert_eq!(tier(pool), P::Cold, "{pool:?}");
        }
    }

    #[test]
    fn staging_kinds_are_cold_whatever_the_pool() {
        for kind in [MemoryKind::Upload, MemoryKind::ReadBack, MemoryKind::Shared, MemoryKind::UploadCard] {
            assert_eq!(P::of_allocation(kind, MemoryPool::RayTracing), P::Cold, "{kind:?}");
            assert_eq!(P::of_allocation(kind, MemoryPool::Textures), P::Cold, "{kind:?}");
            assert_eq!(P::of_heap(kind), P::Cold, "{kind:?}");
        }
        assert_eq!(P::of_allocation(MemoryKind::CardMapped, MemoryPool::Bind), P::Critical);
    }

    #[test]
    fn card_heaps_are_critical_for_any_pool_that_made_them() {
        assert_eq!(P::of_heap(MemoryKind::Card), P::Critical);
        assert_eq!(P::of_heap(MemoryKind::CardMapped), P::Critical);
    }

    #[test]
    fn slab_tier_follows_the_memory_type_locality() {
        assert_eq!(P::of_slab(true), P::General);
        assert_eq!(P::of_slab(false), P::Cold);
        let mut props = vk::PhysicalDeviceMemoryProperties::default();
        props.memory_type_count = 2;
        props.memory_types[0].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        props.memory_types[1].property_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        assert!(is_device_local_type(&props, 0));
        assert!(!is_device_local_type(&props, 1));
        assert!(!is_device_local_type(&props, 99));
    }

    #[test]
    fn priority_info_carries_the_tier_value() {
        let info = vk::MemoryPriorityAllocateInfoEXT::default().priority(P::Streamed.value());
        assert_eq!(info.priority, 0.5);
    }
}

mod stats_tests {
    use super::*;

    fn slab(size: u64, used: u64, allocs: u32) -> Slab {
        let mut slab = Slab::new(vk::DeviceMemory::null(), size, 0, None, false, BUCKET_GENERAL);
        slab.used_bytes = used;
        slab.alloc_count = allocs;
        slab
    }

    fn on_card(memory_type: u32) -> bool {
        memory_type == 0
    }

    #[test]
    fn blocks_are_told_apart_by_what_they_hold() {
        let of = |memory_type, bda, bucket, used| {
            let mut slab = Slab::new(vk::DeviceMemory::null(), 100, memory_type, None, bda, bucket);
            slab.used_bytes = used;
            slab
        };
        let slabs = [
            of(0, true, BUCKET_GENERAL, 10),
            of(0, false, BUCKET_GENERAL, 20),
            of(0, false, BUCKET_GENERAL, 1),
            of(0, false, BUCKET_STREAMED_SMALL, 30),
            of(0, false, BUCKET_STREAMED_LARGE, 40),
            of(0, true, BUCKET_MAPPED + 2, 50),
            of(1, true, BUCKET_GENERAL, 60),
        ];
        assert_eq!(SlabTotals::of(&slabs, on_card).groups, [[100, 10], [200, 21], [100, 30], [100, 40], [100, 50], [100, 60]]);
    }

    #[test]
    fn pool_books_split_card_from_pc_and_pool_from_pool() {
        let books = PoolBooks::default();
        books.add(true, MemoryPool::Textures, 100);
        books.add(false, MemoryPool::Textures, 30);
        books.add(false, MemoryPool::Copies, 8);
        books.sub(true, MemoryPool::Textures, 40);
        let (card, pc) = (books.read(true), books.read(false));
        assert_eq!(card[MemoryPool::Textures as usize], 60);
        assert_eq!(pc[MemoryPool::Textures as usize], 30);
        assert_eq!(pc[MemoryPool::Copies as usize], 8);
        assert_eq!(card.iter().sum::<u64>(), 60);
        assert_eq!(pc.iter().sum::<u64>(), 38);
    }

    #[test]
    fn places_follow_the_kind_and_rebar() {
        assert!(is_card_place(MemoryKind::Card, false));
        assert!(is_card_place(MemoryKind::CardMapped, false));
        assert!(!is_card_place(MemoryKind::UploadCard, false));
        assert!(is_card_place(MemoryKind::UploadCard, true));
        assert!(!is_card_place(MemoryKind::Shared, true));
        assert!(!is_card_place(MemoryKind::ReadBack, true));
    }

    #[test]
    fn empty_slabs_are_spare_and_counted_whole() {
        let slabs = [slab(128, 100, 3), slab(128, 0, 0), slab(64, 0, 0), slab(64, 64, 1)];
        assert_eq!(
            SlabTotals::of(&slabs, on_card),
            SlabTotals { count: 4, bytes: 384, used_bytes: 164, spare_count: 2, spare_bytes: 192, groups: [[0; 2], [384, 164], [0; 2], [0; 2], [0; 2], [0; 2]] }
        );
        assert_eq!(SlabTotals::of(std::iter::empty(), on_card), SlabTotals::default());
    }

    #[test]
    fn a_freed_slab_range_turns_the_slab_spare() {
        let mut s = slab(1 << 20, 0, 0);
        let offset = s.try_alloc(4096, 256).unwrap();
        assert_eq!(SlabTotals::of([&s], on_card).spare_count, 0);
        s.free_range(offset, 4096);
        assert_eq!(SlabTotals::of([&s], on_card), SlabTotals { count: 1, bytes: 1 << 20, used_bytes: 0, spare_count: 1, spare_bytes: 1 << 20, groups: [[0; 2], [1 << 20, 0], [0; 2], [0; 2], [0; 2], [0; 2]] });
    }

    #[test]
    fn import_books_track_count_and_bytes() {
        let books = ImportBooks::default();
        books.note(8192);
        books.note(4096);
        assert_eq!(books.read(), (2, 12288));
        books.release(8192);
        assert_eq!(books.read(), (1, 4096));
    }
}

mod pool_tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const CARD: u32 = 0;
    const HOST: u32 = 1;

    fn pool() -> SlabPoolInner {
        SlabPoolInner { next_slab_id: 1, slabs: HashMap::new(), by_bucket: HashMap::new() }
    }

    fn key(memory_type: u32, bucket: u8) -> BucketKey {
        (memory_type, false, false, bucket)
    }

    fn add(pool: &mut SlabPoolInner, memory_type: u32, bucket: u8, size: u64) -> u64 {
        pool.insert(key(memory_type, bucket), Slab::new(vk::DeviceMemory::null(), size, memory_type, None, false, bucket))
    }

    fn on_card(memory_type: u32) -> bool {
        memory_type == CARD
    }

    fn release(pool: &mut SlabPoolInner, r: &PlacedRange, size: u64) -> Freed {
        pool.release(r.slab_id, r.offset, size, on_card).expect("the slab is in the pool")
    }

    #[test]
    fn ranges_go_to_the_fullest_slab_that_fits() {
        let mut p = pool();
        let a = add(&mut p, CARD, BUCKET_STREAMED_LARGE, 64 * MIB);
        let b = add(&mut p, CARD, BUCKET_STREAMED_LARGE, 64 * MIB);
        let k = key(CARD, BUCKET_STREAMED_LARGE);
        let _ = p.slabs.get_mut(&b).unwrap().try_alloc(32 * MIB, 4096).unwrap();
        let r = p.place(k, 4 * MIB, 4096).unwrap();
        assert_eq!(r.slab_id, b);
        let _ = p.slabs.get_mut(&a).unwrap().try_alloc(40 * MIB, 4096).unwrap();
        assert_eq!(p.place(k, 4 * MIB, 4096).unwrap().slab_id, a);
        assert_eq!(p.place(k, 24 * MIB, 4096).unwrap().slab_id, b, "the fullest block lacks room, the next fullest takes it");
        assert!(p.place(k, 21 * MIB, 4096).is_none());
        assert!(p.place(key(HOST, BUCKET_STREAMED_LARGE), MIB, 4096).is_none());
    }

    #[test]
    fn an_emptied_streamed_block_goes_back_at_once() {
        let mut p = pool();
        let k = key(CARD, BUCKET_STREAMED_SMALL);
        let block = add(&mut p, CARD, BUCKET_STREAMED_SMALL, 16 * MIB);
        let one = p.place(k, 64 << 10, 4096).unwrap();
        let two = p.place(k, 64 << 10, 4096).unwrap();
        assert_eq!((one.slab_id, two.slab_id), (block, block));
        let freed = release(&mut p, &one, 64 << 10);
        assert!(freed.streamed && freed.returned.is_none(), "a live suballocation keeps the block");
        let freed = release(&mut p, &two, 64 << 10);
        let back = freed.returned.expect("the empty block leaves the pool");
        assert_eq!((back.size, back.alloc_count, back.used_bytes), (16 * MIB, 0, 0));
        assert!(p.slabs.is_empty());
        assert!(p.by_bucket[&k].is_empty());
        assert!(p.place(k, 64 << 10, 4096).is_none(), "nothing points at the returned block");
    }

    #[test]
    fn one_empty_card_slab_is_kept_across_every_card_bucket() {
        let mut p = pool();
        let (plain, bda) = (key(CARD, BUCKET_GENERAL), (CARD, true, false, BUCKET_GENERAL));
        add(&mut p, CARD, BUCKET_GENERAL, 128 * MIB);
        p.insert(bda, Slab::new(vk::DeviceMemory::null(), 128 * MIB, CARD, None, true, BUCKET_GENERAL));
        let a = p.place(plain, MIB, 256).unwrap();
        let b = p.place(bda, MIB, 256).unwrap();
        assert!(release(&mut p, &a, MIB).returned.is_none(), "the first empty card slab is the spare");
        let freed = release(&mut p, &b, MIB);
        assert!(!freed.streamed);
        assert_eq!(freed.returned.map(|s| s.bda), Some(true), "a second empty card slab goes back");
        assert_eq!(SlabTotals::of(p.slabs.values(), on_card).spare_count, 1);
        assert_eq!(p.place(plain, MIB, 256).map(|r| r.slab_id), Some(a.slab_id), "the spare is reused");
    }

    #[test]
    fn host_memory_keeps_one_empty_slab_per_bucket() {
        let mut p = pool();
        let k = key(HOST, BUCKET_GENERAL);
        add(&mut p, HOST, BUCKET_GENERAL, 128 * MIB);
        add(&mut p, HOST, BUCKET_GENERAL, 128 * MIB);
        add(&mut p, CARD, BUCKET_GENERAL, 128 * MIB);
        let first = p.place(k, 100 * MIB, 256).unwrap();
        let second = p.place(k, 100 * MIB, 256).unwrap();
        assert_ne!(first.slab_id, second.slab_id);
        assert!(release(&mut p, &first, 100 * MIB).returned.is_none(), "an empty card slab does not count against host memory");
        assert!(release(&mut p, &second, 100 * MIB).returned.is_some());
        assert_eq!(SlabTotals::of(p.slabs.values(), on_card).spare_count, 2);
    }

    #[test]
    fn a_full_card_pool_returns_every_empty_slab_but_one() {
        let mut p = pool();
        let k = key(CARD, BUCKET_GENERAL);
        let ranges: Vec<_> = (0..4)
            .map(|_| {
                add(&mut p, CARD, BUCKET_GENERAL, 128 * MIB);
                p.place(k, 96 * MIB, 256).unwrap()
            })
            .collect();
        assert_eq!(ranges.iter().map(|r| r.slab_id).collect::<std::collections::HashSet<_>>().len(), 4);
        let returned = ranges.iter().filter(|r| release(&mut p, r, 96 * MIB).returned.is_some()).count();
        assert_eq!(returned, 3);
        let t = SlabTotals::of(p.slabs.values(), on_card);
        assert_eq!((t.count, t.spare_count, t.spare_bytes, t.used_bytes), (1, 1, 128 * MIB, 0));
    }

    fn stream(p: &mut SlabPoolInner, dedicated: &mut u64, size: u64, align: u64) -> Option<PlacedRange> {
        let StreamedRoute::Block { bucket, block_size } = streamed_route(size, align) else {
            *dedicated += size;
            return None;
        };
        let k = key(CARD, bucket);
        if let Some(placed) = p.place(k, size, align) {
            return Some(placed);
        }
        add(p, CARD, bucket, block_size);
        p.place(k, size, align)
    }

    fn used_block(p: &mut SlabPoolInner, memory_type: u32, bucket: u8, size: u64, used: u64) {
        let id = add(p, memory_type, bucket, size);
        let _ = p.slabs.get_mut(&id).unwrap().try_alloc(used, 4096).unwrap();
    }

    #[test]
    fn a_small_texture_aligned_64k_goes_to_the_small_bucket() {
        let small = StreamedRoute::Block { bucket: BUCKET_STREAMED_SMALL, block_size: STREAMED_SMALL_BLOCK };
        let large = StreamedRoute::Block { bucket: BUCKET_STREAMED_LARGE, block_size: STREAMED_LARGE_BLOCK };
        assert_eq!(streamed_route(64 << 10, 64 << 10), small);
        assert_eq!(streamed_route(128 << 10, 4096), small);
        assert_eq!(streamed_route(64 << 10, 128 << 10), large, "alignment past 64 KiB leaves the small bucket");
        assert_eq!(streamed_route((128 << 10) + 1, 4096), large);
        let (mut p, mut dedicated) = (pool(), 0);
        let a = stream(&mut p, &mut dedicated, 48 << 10, 64 << 10).unwrap();
        let b = stream(&mut p, &mut dedicated, 48 << 10, 64 << 10).unwrap();
        assert_eq!(a.slab_id, b.slab_id, "both share one 16 MiB block");
        assert!(a.offset % (64 << 10) == 0 && b.offset % (64 << 10) == 0 && a.offset != b.offset);
        assert_eq!(p.slabs[&a.slab_id].bucket, BUCKET_STREAMED_SMALL);
        assert_eq!(p.slabs[&a.slab_id].size, 16 * MIB);
        assert_eq!(dedicated, 0);
    }

    #[test]
    fn a_texture_over_half_a_block_gets_its_own_memory_and_frees_it_whole() {
        let block = StreamedRoute::Block { bucket: BUCKET_STREAMED_LARGE, block_size: STREAMED_LARGE_BLOCK };
        assert_eq!(streamed_route(32 * MIB, 4096), block, "exactly half a block still shares it");
        for size in [32 * MIB + 1, 40 * MIB, 64 * MIB, 100 * MIB] {
            assert_eq!(streamed_route(size, 4096), StreamedRoute::Dedicated, "{size}");
        }
        let (mut p, mut dedicated) = (pool(), 0);
        assert!(stream(&mut p, &mut dedicated, 40 * MIB, 65536).is_none());
        assert_eq!(dedicated, 40 * MIB);
        assert!(p.slabs.is_empty(), "no shared block pins the big texture's memory");
        dedicated -= 40 * MIB;
        assert_eq!(dedicated, 0);
    }

    #[test]
    fn mixed_lifetimes_return_large_blocks_once_big_textures_go() {
        let (mut p, mut dedicated) = (pool(), 0);
        let mut small = Vec::new();
        for _ in 0..4 {
            assert!(stream(&mut p, &mut dedicated, 40 * MIB, 4096).is_none());
            small.push(stream(&mut p, &mut dedicated, 256 << 10, 4096).unwrap());
        }
        assert_eq!(dedicated, 160 * MIB);
        let (_, large) = p.streamed_occupancy();
        assert_eq!((large.block_count, large.free_bytes), (1, 64 * MIB - MIB), "the 256 KiB textures share one block");
        dedicated -= 4 * 40 * MIB;
        assert_eq!(dedicated, 0, "the dedicated memory is back whole");
        assert_eq!(p.streamed_occupancy().1.block_count, 1, "freeing big textures leaves the shared block alone");
        let freed: Vec<_> = small.iter().map(|r| release(&mut p, r, 256 << 10)).collect();
        assert!(freed[..3].iter().all(|f| f.returned.is_none()));
        assert_eq!(freed[3].returned.as_ref().map(|s| s.size), Some(64 * MIB), "the last small texture releases the block");
        assert_eq!(p.streamed_occupancy(), Default::default());
    }

    #[test]
    fn streamed_occupancy_reports_quintile_histogram_and_free_bytes() {
        let mut p = pool();
        for used in [MIB, 13 * MIB, 26 * MIB, 30 * MIB, 39 * MIB, 52 * MIB, 63 * MIB] {
            used_block(&mut p, CARD, BUCKET_STREAMED_LARGE, 64 * MIB, used);
        }
        used_block(&mut p, HOST, BUCKET_STREAMED_SMALL, 16 * MIB, 8 * MIB);
        used_block(&mut p, CARD, BUCKET_STREAMED_SMALL, 16 * MIB, 4 * MIB);
        used_block(&mut p, CARD, BUCKET_STREAMED_SMALL, 16 * MIB, 15 * MIB);
        used_block(&mut p, CARD, BUCKET_GENERAL, 128 * MIB, 100 * MIB);
        let (small, large) = p.streamed_occupancy();
        assert_eq!(large, StreamedBucketOccupancy { block_count: 7, used_quintiles: [1, 1, 2, 1, 2], free_bytes: 224 * MIB });
        assert_eq!(small, StreamedBucketOccupancy { block_count: 3, used_quintiles: [0, 1, 1, 0, 1], free_bytes: 21 * MIB });
    }

    #[test]
    fn releasing_an_unknown_slab_changes_nothing() {
        let mut p = pool();
        add(&mut p, CARD, BUCKET_GENERAL, 128 * MIB);
        assert!(p.release(99, 0, MIB, on_card).is_none());
        assert_eq!(p.slabs.len(), 1);
    }

    #[test]
    fn tiered_buffer_slab_sizing_by_pool_reduces_small_pool_slack_and_keeps_large_pools() {
        for pool in [
            MemoryPool::Textures,
            MemoryPool::AliasPool,
            MemoryPool::Geometry,
            MemoryPool::Streamed,
        ] {
            assert_eq!(buffer_slab_size(pool), 128 * MIB, "{pool:?}");
        }
        for pool in [
            MemoryPool::RayTracing,
            MemoryPool::Upload,
            MemoryPool::FedHeap,
            MemoryPool::Copies,
            MemoryPool::FrameGen,
        ] {
            assert_eq!(buffer_slab_size(pool), 32 * MIB, "{pool:?}");
        }
        for pool in [
            MemoryPool::ReadBack,
            MemoryPool::Bind,
            MemoryPool::Diagnostics,
            MemoryPool::Sharpen,
        ] {
            assert_eq!(buffer_slab_size(pool), 16 * MIB, "{pool:?}");
        }
        let mut p = pool();
        let readback_slab = buffer_slab_size(MemoryPool::ReadBack);
        let upload_slab = buffer_slab_size(MemoryPool::Upload);
        let tex_slab = buffer_slab_size(MemoryPool::Textures);
        let rb_id = add(&mut p, HOST, BUCKET_GENERAL, readback_slab);
        let up_id = p.insert(
            (HOST, true, false, BUCKET_GENERAL),
            Slab::new(vk::DeviceMemory::null(), upload_slab, HOST, None, true, BUCKET_GENERAL),
        );
        let tx_id = add(&mut p, CARD, BUCKET_GENERAL, tex_slab);
        assert_eq!(p.slabs[&rb_id].size, 16 * MIB);
        assert_eq!(p.slabs[&up_id].size, 32 * MIB);
        assert_eq!(p.slabs[&tx_id].size, 128 * MIB);
        assert!(20 * MIB > upload_slab / 2, "20 MiB Upload allocation goes dedicated instead of creating a 128 MiB slab");
        assert!(20 * MIB <= tex_slab / 2, "20 MiB Textures allocation stays suballocated in a 128 MiB slab");
    }
}

mod class_tests {
    use super::*;
    use ash::vk::Handle;
    use std::cell::RefCell;

    const MIB: u64 = 1 << 20;
    const CARD: u32 = 0;
    const HOST: u32 = 1;

    /// Stands for the driver: every memory it made, by its handle from 1 up, with its class and bytes.
    #[derive(Default)]
    struct Driver(RefCell<Vec<(AddressClass, u64)>>);

    impl Source for Driver {
        fn make(&self, _: &General, class: AddressClass, size: u64, _: MemoryPriority) -> BackendResult<(vk::DeviceMemory, Option<*mut u8>)> {
            let mut made = self.0.borrow_mut();
            made.push((class, size));
            Ok((vk::DeviceMemory::from_raw(made.len() as u64), None))
        }

        fn end(&self, _: vk::DeviceMemory, _: Option<*mut u8>) {
            panic!("every range fits its fresh slab");
        }
    }

    struct Rig {
        way: Way,
        slabs: Mutex<SlabPoolInner>,
        driver: Driver,
    }

    impl Rig {
        fn new(way: Way) -> Self {
            let slabs = Mutex::new(SlabPoolInner { next_slab_id: 1, slabs: HashMap::new(), by_bucket: HashMap::new() });
            Self { way, slabs, driver: Driver::default() }
        }

        fn take(&self, pool: MemoryPool, memory_type: u32, need_bda: bool, size: u64) -> AllocToken {
            let kind = if memory_type == CARD { MemoryKind::Card } else { MemoryKind::Upload };
            let asked = General { kind, pool, size, align: 256, memory_type, need_bda, want_map: false, slab_priority: MemoryPriority::General };
            asked.place(&self.slabs, &self.way, &self.driver).expect("memory")
        }

        fn class_of(&self, token: &AllocToken) -> AddressClass {
            self.driver.0.borrow()[token.memory.as_raw() as usize - 1].0
        }

        fn keys(&self) -> Vec<(BucketKey, u64)> {
            let slabs = self.slabs.lock().unwrap();
            let mut ids: Vec<_> = slabs.slabs.keys().copied().collect();
            ids.sort_unstable();
            let key_of = |id| *slabs.by_bucket.iter().find(|(_, ids)| ids.contains(&id)).expect("in a bucket").0;
            ids.into_iter().map(|id| (key_of(id), slabs.slabs[&id].size)).collect()
        }
    }

    /// The class the pool of a buffer has with way L.
    fn wanted(pool: MemoryPool) -> AddressClass {
        match pool {
            MemoryPool::RayTracing | MemoryPool::Set0 => AddressClass::Drivers,
            _ => AddressClass::Below64GiB,
        }
    }

    #[test]
    fn no_block_holds_both_classes_in_whatever_order_they_come() {
        let forwards = vesuvite_gpu_abi::VkMemoryStats::POOLS;
        let mut backwards = forwards;
        backwards.reverse();
        for order in [forwards, backwards] {
            let rig = Rig::new(Way::L);
            for memory_type in [CARD, HOST] {
                for pool in order.into_iter().chain(order) {
                    let token = rig.take(pool, memory_type, true, MIB);
                    assert!(token.slab_id.is_some());
                    assert_eq!(rig.class_of(&token), wanted(pool), "{pool:?}");
                }
            }
            let made = rig.driver.0.borrow();
            for class in [AddressClass::Drivers, AddressClass::Below64GiB] {
                assert!(made.iter().any(|m| m.0 == class), "{class:?} was never made");
            }
        }
    }

    #[test]
    fn memory_of_its_own_has_the_class_of_its_pool() {
        let rig = Rig::new(Way::L);
        for pool in vesuvite_gpu_abi::VkMemoryStats::POOLS {
            let token = rig.take(pool, CARD, true, 100 * MIB);
            assert_eq!((token.slab_id, rig.class_of(&token)), (None, wanted(pool)), "{pool:?}");
        }
    }

    #[test]
    fn memory_without_an_address_stays_the_drivers_and_in_todays_blocks() {
        let rig = Rig::new(Way::L);
        let small = rig.take(MemoryPool::Textures, CARD, false, MIB);
        let large = rig.take(MemoryPool::Textures, CARD, false, 100 * MIB);
        assert_eq!([small, large].map(|t| rig.class_of(&t)), [AddressClass::Drivers; 2]);
        assert_eq!(rig.keys(), [((CARD, false, false, BUCKET_GENERAL), 128 * MIB)]);
    }

    #[test]
    fn a_freed_ray_range_goes_to_the_next_ray_buffer_and_to_no_other() {
        let rig = Rig::new(Way::L);
        let ray = rig.take(MemoryPool::RayTracing, CARD, true, 4 * MIB);
        let freed = rig.slabs.lock().unwrap().release(ray.slab_id.unwrap(), ray.offset, ray.size, |t| t == CARD).unwrap();
        assert!(!freed.streamed && freed.returned.is_none(), "the one empty card slab is the spare");
        assert_ne!(rig.take(MemoryPool::Copies, CARD, true, 4 * MIB).memory, ray.memory);
        assert_eq!(rig.take(MemoryPool::RayTracing, CARD, true, 4 * MIB).memory, ray.memory);
    }

    #[test]
    fn an_empty_ray_slab_is_a_spare_like_any_other() {
        let rig = Rig::new(Way::L);
        let ray = rig.take(MemoryPool::RayTracing, CARD, true, MIB);
        let low = rig.take(MemoryPool::Copies, CARD, true, MIB);
        let mut slabs = rig.slabs.lock().unwrap();
        assert_eq!(SlabTotals::of(slabs.slabs.values(), |t| t == CARD).groups[0], [64 * MIB, 2 * MIB], "both count as buffers");
        let mut release = |t: AllocToken| slabs.release(t.slab_id.unwrap(), t.offset, t.size, |t| t == CARD).unwrap().returned;
        assert!(release(low).is_none());
        assert_eq!(release(ray).map(|s| s.bucket), Some(BUCKET_GENERAL_DRIVERS), "one empty card slab is enough");
        assert_eq!(slabs.take_spare().len(), 1);
        assert!(slabs.slabs.is_empty());
    }

    #[test]
    fn without_way_l_the_blocks_are_todays() {
        for way in [Way::Normal { tried: false }, Way::Normal { tried: true }, Way::Neither("why".into())] {
            let rig = Rig::new(way);
            for (pool, memory_type, need_bda, size) in [
                (MemoryPool::RayTracing, CARD, true, 4 * MIB),
                (MemoryPool::Copies, CARD, true, 4 * MIB),
                (MemoryPool::Geometry, CARD, true, 30 * MIB),
                (MemoryPool::RayTracing, CARD, true, 12 * MIB),
                (MemoryPool::Textures, CARD, false, 8 * MIB),
                (MemoryPool::RayTracing, CARD, true, 20 * MIB),
                (MemoryPool::Upload, HOST, true, 4 * MIB),
                (MemoryPool::RayTracing, HOST, true, 4 * MIB),
                (MemoryPool::ReadBack, HOST, true, 12 * MIB),
            ] {
                rig.take(pool, memory_type, need_bda, size);
            }
            assert_eq!(
                rig.keys(),
                [
                    ((CARD, true, false, 0), 32 * MIB),
                    ((CARD, true, false, 0), 128 * MIB),
                    ((CARD, false, false, 0), 128 * MIB),
                    ((HOST, true, false, 0), 32 * MIB),
                ],
                "ray and other buffers share blocks"
            );
            let made: Vec<_> = rig.driver.0.borrow().iter().map(|&(class, size)| (class, size / MIB)).collect();
            assert_eq!(made, [32, 128, 128, 20, 32, 12].map(|mib| (AddressClass::Drivers, mib)));
        }
    }
}

use super::*;

pub(super) fn test_shape(len: u64) -> Arc<Shape> {
    let layout = vesuvite_formats::texture::Layout::new(&vesuvite_formats::texture::Desc {
        dimension: vesuvite_formats::texture::Dimension::Tex2d,
        width: 64,
        height: 64,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: vesuvite_formats::texture::Swizzle::SW_64KB_S,
    })
    .unwrap();
    Arc::new(Shape {
        base: 0,
        held: 0,
        levels: 1,
        size: len as usize,
        runs: vec![(0, len)],
        len,
        desc: [0; 14],
        footprints: OnceLock::new(),
        layout,
    })
}

pub(super) fn test_hosted(sent: u64) -> Arc<Hosted> {
    Arc::new(Hosted {
        desc: HostDesc::default(),
        title: [0; 14],
        made: OnceLock::new(),
        kind: NEW,
        ready: AtomicBool::new(sent > 0),
        sent: AtomicU64::new(sent),
        queued: Default::default(),
        entry_state: Default::default(),
        rest: SHADER_READ,
        book: Default::default(),
        refusals: Default::default(),
        refused_in: Default::default(),
        #[cfg(feature = "diagnostics")]
        present: std::sync::atomic::AtomicU32::new(crate::texlevels::NEVER_READ),
    })
}

pub(super) fn test_view(addr: u64, res_tag: u32, clamp_bits: u32) -> (View, [u32; 14]) {
    let mut resource = [0u32; 14];
    resource[0] = 3;
    resource[4] = 64 + res_tag;
    resource[6] = 64;
    resource[7] = (1 << 16) | 1;
    resource[8] = 28;
    let mut desc = [0u32; 16];
    desc[0] = 28;
    desc[1] = 4;
    desc[4] = 0;
    desc[5] = 1;
    desc[7] = clamp_bits;
    desc[10] = addr as u32;
    desc[11] = (addr >> 32) as u32;
    let key = crate::resource::placed_desc_key(&resource);
    (View::Placed(false, resource, desc), key)
}

pub(super) fn insert_test_entry(reg: &ShardedRegistry, addr: u64, key: [u32; 14], len: u64, hosted: Arc<Hosted>) {
    hosted.enter();
    let entry = Entry {
        key,
        first: 0,
        serial: 1,
        kind: NEW,
        shape: test_shape(len),
        hosted,
        hash: None,
        frame: 0,
        #[cfg(feature = "diagnostics")]
        chain: Default::default(),
    };
    let mut shard = reg.addr_bucket(addr).lock.write().unwrap_or_else(|e| e.into_inner());
    if let Some(old) = shard.insert_entry(addr, entry) {
        old.hosted.leave();
    }
}

fn release_test_range(reg: &ShardedRegistry, start: u64, len: u64) -> Vec<u64> {
    let end = start.saturating_add(len);
    match len {
        0 => Vec::new(),
        1 => reg.evict_shard(addr_shard_idx(start), start, end, || ()),
        _ => (0..ADDR_SHARDS).flat_map(|s| reg.evict_shard(s, start, end, || ())).collect(),
    }
}

fn verify_registry_invariants(reg: &ShardedRegistry) {
    for (idx, bucket) in reg.addrs.iter().enumerate() {
        let a = bucket.0.lock.read().unwrap_or_else(|e| e.into_inner());
        assert_eq!(a.entries.len(), a.ordered_entries.len());
        for &addr in a.entries.keys() {
            assert!(a.ordered_entries.contains(&addr) && addr_shard_idx(addr) == idx);
        }
    }
}

#[test]
fn concurrent_reads_placements_and_evictions_keep_the_registry_whole() {
    let reg = Arc::new(ShardedRegistry::new());
    let fixtures: Arc<Vec<_>> = Arc::new((0..64u64).map(|i| {
        let addr = 0x3000_0000 + i * 0x1000;
        let (view, key) = test_view(addr, i as u32, 0);
        let hosted = test_hosted(1);
        insert_test_entry(&reg, addr, key, 0x1000, hosted.clone());
        (addr, view, key, hosted)
    }).collect());
    let threads: Vec<_> = (0..8u64).map(|tid| {
        let (reg, fixtures) = (reg.clone(), fixtures.clone());
        std::thread::spawn(move || {
            let mut seed = 0xD1B5_4A32_D192_ED03u64 ^ (tid.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            for _ in 0..8_000u64 {
                let (addr, ref view, key, ref hosted) = fixtures[(next() % 64) as usize];
                match next() % 4 {
                    0..=1 => {
                        let found = reg.lookup(view).texture;
                        assert!(found.is_err() || found.is_ok_and(|(found, _)| Arc::ptr_eq(&found, hosted)));
                    }
                    2 => drop(release_test_range(&reg, 0x3000_0000 + (next() % 64) * 0x1000, (next() % 5) * 0x1000)),
                    _ => insert_test_entry(&reg, addr, key, 0x1000, hosted.clone()),
                }
            }
        })
    }).collect();
    for t in threads {
        t.join().unwrap();
    }
    verify_registry_invariants(&reg);
}

#[test]
fn range_eviction_parity_against_btreemap_reference() {
    let reg = ShardedRegistry::new();
    let mut ref_entries: BTreeSet<u64> = BTreeSet::new();
    let addrs: Vec<u64> = vec![
        0x1000,
        0x1FFF,
        0x2000,
        0x2001,
        0x3000,
        0x10_0000,
        0x10_0FFF,
        0x10_1000,
        0x20_0000,
        crate::mips::HANDLE | 1,
        crate::mips::HANDLE | 2,
        u64::MAX - 1,
        u64::MAX,
    ];
    let mut views = BTreeMap::new();
    for (i, &addr) in addrs.iter().enumerate() {
        let (view, key) = test_view(addr, i as u32 + 1, 0);
        let hosted = test_hosted(1);
        insert_test_entry(&reg, addr, key, 0x1000, hosted.clone());
        ref_entries.insert(addr);
        views.insert(addr, (view, hosted));
    }

    // Ranges: empty, exact single-address, boundary [start, end), overlapping, mip handle, u64::MAX tail.
    let ranges: Vec<(u64, u64)> = vec![
        (0x2000, 0),
        (0x2000, 1),
        (0x1FFF, 2),
        (0x1000, 0x2000),
        (0x10_0000, 0x1000),
        (0x10_0FFF, 0x2000),
        (crate::mips::HANDLE | 1, 1),
        (u64::MAX - 1, 1),
        (u64::MAX - 1, 16),
        (0x0, 0x30_0000),
    ];
    for (start, len) in ranges {
        let mut got = release_test_range(&reg, start, len);
        got.sort_unstable();
        let expected: Vec<u64> = ref_entries.range(start..start.saturating_add(len)).copied().collect();
        ref_entries.retain(|a| !expected.contains(a));
        assert_eq!(got, expected, "evicted entries mismatch for [{start:#x}, +{len:#x})");
        for (addr, (view, hosted)) in &views {
            let there = ref_entries.contains(addr);
            assert_eq!((reg.lookup(view).texture.is_ok(), hosted.has_left()), (there, !there), "{addr:#x}");
        }
        verify_registry_invariants(&reg);
    }
}

#[test]
fn hosted_enter_leave_is_linearizable_across_threads() {
    let hosted = test_hosted(0);
    assert!(!hosted.has_left());
    hosted.enter();
    assert!(!hosted.has_left());
    hosted.enter();
    hosted.leave();
    assert!(!hosted.has_left());
    hosted.leave();
    assert!(hosted.has_left());
    hosted.enter();
    assert!(!hosted.has_left());
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let mut threads = Vec::new();
    for _ in 0..8 {
        let h = Arc::clone(&hosted);
        let b = Arc::clone(&barrier);
        threads.push(std::thread::spawn(move || {
            b.wait();
            for _ in 0..10_000 {
                h.enter();
                assert!(!h.has_left());
                h.leave();
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
    assert!(!hosted.has_left());
    hosted.leave();
    assert!(hosted.has_left());
}

#[derive(Debug, PartialEq)]
struct Put {
    host: usize,
    round: u32,
    copies: Vec<(u32, u32)>,
}

fn put(host: usize, round: u32, subs: impl IntoIterator<Item = u32>) -> Put {
    Put { host, round, copies: subs.into_iter().map(|s| (s, round)).collect() }
}

fn coalesce_puts(puts: Vec<Put>) -> (Vec<Put>, Vec<Put>) {
    coalesce_last_writes(puts, |p| p.host, |p| &mut p.copies)
}

#[test]
fn coalesce_seven_rounds_of_seven_mips_keeps_the_last_round() {
    let puts = (0..7).map(|round| put(1, round, 0..7)).collect();
    let (kept, dropped) = coalesce_puts(puts);
    assert_eq!(kept, vec![put(1, 6, 0..7)]);
    assert_eq!(dropped.len(), 6);
    assert_eq!(dropped.iter().map(|p| p.round).collect::<Vec<_>>(), [0, 1, 2, 3, 4, 5]);
}

#[test]
fn coalesce_interleaved_video_planes_keeps_the_second_round_in_event_order() {
    let puts = vec![put(1, 0, [0]), put(2, 0, [0]), put(3, 0, [0]), put(1, 1, [0]), put(2, 1, [0]), put(3, 1, [0])];
    let (kept, dropped) = coalesce_puts(puts);
    assert_eq!(kept, vec![put(1, 1, [0]), put(2, 1, [0]), put(3, 1, [0])]);
    assert_eq!(dropped.iter().map(|p| (p.host, p.round)).collect::<Vec<_>>(), [(1, 0), (2, 0), (3, 0)]);
}

#[test]
fn coalesce_partial_mips_keeps_the_newest_write_and_untouched_mips() {
    let puts = vec![put(1, 0, 2..7), put(1, 1, [3, 4]), put(1, 2, [0, 1, 2])];
    let (kept, dropped) = coalesce_puts(puts);
    assert!(dropped.is_empty());
    assert_eq!(
        kept,
        vec![
            Put { host: 1, round: 0, copies: vec![(5, 0), (6, 0)] },
            put(1, 1, [3, 4]),
            put(1, 2, [0, 1, 2]),
        ]
    );
    let puts = vec![put(1, 0, 0..3), put(1, 1, 2..7)];
    let (kept, dropped) = coalesce_puts(puts);
    assert_eq!(kept, vec![Put { host: 1, round: 0, copies: vec![(0, 0), (1, 0)] }, put(1, 1, 2..7)]);
    assert!(dropped.is_empty());
}

#[test]
fn coalesce_keeps_same_subresource_of_different_hosts() {
    let (kept, dropped) = coalesce_puts(vec![put(1, 0, [0]), put(2, 0, [0])]);
    assert_eq!(kept, vec![put(1, 0, [0]), put(2, 0, [0])]);
    assert!(dropped.is_empty());
}

#[test]
fn coalesce_empty_and_single_pass_through() {
    let (kept, dropped) = coalesce_puts(Vec::new());
    assert!(kept.is_empty() && dropped.is_empty());
    let (kept, dropped) = coalesce_puts(vec![put(1, 0, 0..7)]);
    assert_eq!(kept, vec![put(1, 0, 0..7)]);
    assert!(dropped.is_empty());
}

fn placed_tex_key(dimension: u32, width: u32, height: u32, depth_or_array: u16, mips: u16) -> [u32; 14] {
    let mut desc = [0u32; 14];
    desc[0] = dimension;
    desc[4] = width;
    desc[6] = height;
    desc[7] = (u32::from(mips) << 16) | u32::from(depth_or_array);
    desc[8] = 28;
    desc[9] = 1;
    crate::resource::placed_desc_key(&desc)
}

#[test]
fn placed_desc_from_and_make_shape_rebase_3d_depth() {
    let key = placed_tex_key(4, 64, 32, 16, 6);

    let rebased2 = crate::resource::placed_desc_from(&key, 2, 6);
    let host2 = crate::resource::placed_host_desc(&rebased2).expect("host desc first=2");
    assert_eq!(host2.dimension, 4);
    assert_eq!(host2.width, 16);
    assert_eq!(host2.height, 8);
    assert_eq!(host2.depth_or_array_size, 4);
    assert_eq!(host2.mip_levels, 4);

    let shape2 = make_shape(&key, 2, true).expect("3d shape first=2");
    assert_eq!(shape2.base, 2);
    assert_eq!(shape2.levels, 4);
    assert_eq!(shape2.desc, rebased2);
    let shape2_host = crate::resource::placed_host_desc(&shape2.desc).expect("shape2 host desc");
    assert_eq!(shape2_host.width, 16);
    assert_eq!(shape2_host.height, 8);
    assert_eq!(shape2_host.depth_or_array_size, 4);
    assert_eq!(shape2_host.mip_levels, 4);

    let rebased5 = crate::resource::placed_desc_from(&key, 5, 6);
    let host5 = crate::resource::placed_host_desc(&rebased5).expect("host desc first=5");
    assert_eq!(host5.width, 2);
    assert_eq!(host5.height, 1);
    assert_eq!(host5.depth_or_array_size, 1);
    assert_eq!(host5.mip_levels, 1);

    let shape5 = make_shape(&key, 5, true).expect("3d shape first=5");
    assert_eq!(shape5.base, 5);
    assert_eq!(shape5.levels, 1);
    assert_eq!(shape5.desc, rebased5);
    let shape5_host = crate::resource::placed_host_desc(&shape5.desc).expect("shape5 host desc");
    assert_eq!(shape5_host.depth_or_array_size, 1);
}

#[test]
fn placed_desc_from_and_make_shape_preserve_2d_array_size() {
    let key = placed_tex_key(3, 64, 32, 6, 5);

    let rebased = crate::resource::placed_desc_from(&key, 2, 5);
    let host = crate::resource::placed_host_desc(&rebased).expect("2d array host desc");
    assert_eq!(host.dimension, 3);
    assert_eq!(host.width, 16);
    assert_eq!(host.height, 8);
    assert_eq!(host.depth_or_array_size, 6);
    assert_eq!(host.mip_levels, 3);

    let shape = make_shape(&key, 2, true).expect("2d array shape first=2");
    assert_eq!(shape.base, 2);
    assert_eq!(shape.levels, 3);
    assert_eq!(shape.desc, rebased);
    let shape_host = crate::resource::placed_host_desc(&shape.desc).expect("shape host desc");
    assert_eq!(shape_host.width, 16);
    assert_eq!(shape_host.height, 8);
    assert_eq!(shape_host.depth_or_array_size, 6);
    assert_eq!(shape_host.mip_levels, 3);
}

#[test]
fn plan_take_keeps_a_later_upload_behind_an_unread_one_of_the_same_texture() {
    let (a, b) = (1, 2);
    assert_eq!(plan_take(&[(a, false), (b, true), (a, true)]), [false, true, false]);
}

#[test]
fn plan_take_takes_all_read_and_leaves_all_unread() {
    assert_eq!(plan_take(&[(1, true), (2, true), (1, true)]), [true, true, true]);
    assert_eq!(plan_take(&[(1, false), (2, false), (1, false)]), [false, false, false]);
    assert!(plan_take(&[]).is_empty());
}

/// A drain that takes the ready uploads and sends them all: their claims end at once.
fn drain_sent(q: &mut Queue) -> Vec<Pending> {
    let (taken, claimed) = take_ready(q);
    claimed.into_iter().for_each(|c| q.end_claim(c));
    taken
}

#[test]
fn a_taken_upload_keeps_its_bytes_on_the_bound_until_its_drain_ends() {
    let read = Late::new(test_hosted(0), test_shape(64), 0x1000);
    *read.state() = Bytes::Read(None, 64, None);
    let unread = Late::new(test_hosted(0), test_shape(64), 0x2000);
    let mut q = Queue::default();
    q.push_upload(read.clone(), 0);
    q.push_upload(unread.clone(), 0);
    q.bytes = 64 + 32;
    let (taken, claimed) = take_ready(&mut q);
    assert_eq!(q.bytes, 64 + 32, "the taken upload's bytes stay until it is sent or requeued");
    assert_eq!(taken.len(), 1);
    assert!(Arc::ptr_eq(&taken[0].late, &read));
    assert_eq!(claimed, [Claimed { seq: taken[0].seq, texture: Arc::as_ptr(&read.hosted) as usize, bytes: 64 }]);
    assert_eq!(q.uploads.len(), 1);
    assert!(Arc::ptr_eq(&q.uploads[0].late, &unread));
    assert!(matches!(*unread.state(), Bytes::Waiting(0)));
    claimed.into_iter().for_each(|c| q.end_claim(c));
    assert_eq!(q.bytes, 32);
    assert!(q.claimed.is_empty());
}

fn sized_late(hosted: &Arc<Hosted>, total: u64, address: u64) -> Arc<Late> {
    let shape = test_shape(64);
    assert!(shape.footprints.set(Some(Footprints { parts: Vec::new(), subresources: Vec::new(), total })).is_ok());
    Late::new(hosted.clone(), shape, address)
}

#[test]
fn repeated_drains_never_schedule_a_waiting_upload_twice() {
    let mut q = Queue::default();
    let a = sized_late(&test_hosted(0), 64, 0x1000);
    q.push_upload(a.clone(), 0);
    for _ in 0..8 {
        assert!(drain_sent(&mut q).is_empty());
    }
    assert_eq!(q.uploads.len(), 1, "drains leave the one queued upload, adding nothing");
    let admitted = q.admit().expect("the waiting upload is admitted");
    assert!(Arc::ptr_eq(&admitted, &a));
    assert!(matches!(*a.state(), Bytes::Reading(64)));
    assert_eq!(q.bytes, 64);
    for _ in 0..8 {
        assert!(drain_sent(&mut q).is_empty());
        assert!(q.admit().is_none(), "an upload being read is never handed out again");
    }
    assert_eq!(q.bytes, 64);
}

#[test]
fn a_later_upload_of_a_texture_never_takes_the_bound_ahead_of_an_older_one() {
    let mut q = Queue::default();
    let other = sized_late(&test_hosted(0), BOUND - 16, 0x1000);
    q.push_upload(other.clone(), 0);
    assert!(q.admit().is_some_and(|l| Arc::ptr_eq(&l, &other)));
    *other.state() = Bytes::Read(None, BOUND - 16, None);
    let texture = test_hosted(0);
    let older = sized_late(&texture, 64, 0x2000);
    let later = sized_late(&texture, 8, 0x2000);
    q.push_upload(older.clone(), 0);
    q.push_upload(later.clone(), 0);
    assert!(q.admit().is_none(), "the older upload does not fit and the smaller later one waits behind it");
    assert!(matches!(*later.state(), Bytes::Waiting(0)));
    assert_eq!(q.bytes, BOUND - 16);
    assert_eq!(drain_sent(&mut q).len(), 1);
    assert_eq!(q.bytes, 0);
    assert!(q.admit().is_some_and(|l| Arc::ptr_eq(&l, &older)), "the older upload is admitted first once the bound frees");
    assert!(q.admit().is_none(), "the later one waits while the older one is read");
    assert!(q.settle(&older, Bytes::Read(None, 0, None)));
    assert!(q.admit().is_some_and(|l| Arc::ptr_eq(&l, &later)));
    assert_eq!(q.bytes, 8);
}

#[test]
fn release_or_failed_read_always_refunds_the_reservation_once() {
    let mut q = Queue::default();
    let released = sized_late(&test_hosted(0), 4096, 0x1000);
    q.push_upload(released.clone(), 0);
    assert!(q.admit().is_some());
    assert_eq!(q.bytes, 4096);
    q.drop_uploads(|a| a == 0x1000);
    assert_eq!(q.bytes, 0, "a release during the read refunds its reservation");
    assert!(matches!(*released.state(), Bytes::Dropped));
    assert!(!q.settle(&released, Bytes::Read(None, 0, None)), "the read ending after the release is thrown away");
    assert_eq!(q.bytes, 0, "and refunds nothing twice");
    assert_eq!(drain_sent(&mut q).len(), 1);

    let failed = sized_late(&test_hosted(0), 512, 0x2000);
    q.push_upload(failed.clone(), 0);
    assert!(q.admit().is_some());
    assert!(q.settle(&failed, Bytes::Read(None, 0, None)));
    assert_eq!(q.bytes, 0, "a read with no copy refunds its reservation");

    let starved = sized_late(&test_hosted(0), 512, 0x3000);
    q.push_upload(starved.clone(), 0);
    assert!(q.admit().is_some_and(|l| Arc::ptr_eq(&l, &starved)));
    assert!(q.settle(&starved, Bytes::Waiting(0)));
    assert_eq!(q.bytes, 0, "a read out of upload memory refunds its reservation");
    assert!(q.admit().is_none(), "and waits for the next drain instead of spinning");
    assert_eq!(drain_sent(&mut q).len(), 1, "the drain takes the cancelled upload, not the waiting one");
    assert!(q.admit().is_some_and(|l| Arc::ptr_eq(&l, &starved)));
}

fn test_buffer() -> HostBuffer {
    crate::host::OwnedBuffer::new(vesuvite_gpu_abi::BufferId::from_parts(0x7e61, 1))
}

#[test]
fn a_retried_upload_keeps_its_reservation_and_stays_ahead_of_a_newer_one_of_the_same_texture() {
    let half = BOUND / 2 + 4096;
    for keep_bytes in [true, false] {
        let mut q = Queue::default();
        let texture = test_hosted(0);
        let first = sized_late(&texture, half, 0x1000);
        let newer = sized_late(&texture, half, 0x1000);
        q.push_upload(first.clone(), 0);
        q.push_upload(newer.clone(), 0);
        assert!(q.admit().is_some_and(|l| Arc::ptr_eq(&l, &first)));
        assert!(q.settle(&first, Bytes::Read(Some((test_buffer(), 0)), 0, None)));
        let (taken, mut claimed) = take_ready(&mut q);
        assert!(taken.len() == 1 && Arc::ptr_eq(&taken[0].late, &first));
        assert_eq!(q.bytes, half, "the drain holds the taken upload's reservation through its submission");
        assert!(q.admit().is_none(), "no upload of a texture a drain claims is admitted between its take and its retry");
        assert!(matches!(*newer.state(), Bytes::Waiting(0)));
        let c = claimed.pop().expect("the taken upload is claimed");
        let state = if keep_bytes { Bytes::Read(Some((test_buffer(), 0)), c.bytes, None) } else { Bytes::Waiting(c.bytes) };
        let retry = Late::with(texture.clone(), first.shape.clone(), 0x1000, state);
        q.requeue_claimed(Pending { late: retry.clone(), frame: 0, seq: c.seq }, Some(c));
        assert_eq!(q.bytes, half, "the failed submission's retry keeps its reservation");
        assert!(q.claimed.is_empty());
        assert!(Arc::ptr_eq(&q.uploads[0].late, &retry) && Arc::ptr_eq(&q.uploads[1].late, &newer));
        if !keep_bytes {
            assert!(q.admit().is_some_and(|l| Arc::ptr_eq(&l, &retry)), "the retry is read again on its kept reservation");
            assert!(matches!(*retry.state(), Bytes::Reading(r) if r == half));
            assert!(q.admit().is_none(), "the newer one waits behind the retry's read");
            assert!(q.settle(&retry, Bytes::Read(Some((test_buffer(), 0)), 0, None)));
            assert_eq!(q.bytes, half);
        }
        assert!(q.admit().is_none(), "the newer one does not fit beside the retry");
        let next = drain_sent(&mut q);
        assert!(next.len() == 1 && Arc::ptr_eq(&next[0].late, &retry), "the retry is copied before the newer upload");
        assert_eq!(q.bytes, 0);
        assert!(q.admit().is_some_and(|l| Arc::ptr_eq(&l, &newer)), "then the newer one is read: no deadlock");
        assert!(q.settle(&newer, Bytes::Read(Some((test_buffer(), 0)), 0, None)));
        let last = drain_sent(&mut q);
        assert!(last.len() == 1 && Arc::ptr_eq(&last[0].late, &newer));
        assert_eq!(q.bytes, 0);
    }
}

const PAGE: usize = crate::pager::PAGE;
const PAGES_AT: usize = 0x4000_0000;

fn page_byte(at: usize) -> u8 {
    (at % 255) as u8 + 1
}

/// Title memory of three pages whose middle page `hole` is: whole-run reads meeting it return `hole`, page reads elsewhere the pattern.
fn three_pages(hole: crate::titleread::Readout) -> impl Fn(usize, &mut [u8]) -> crate::titleread::Readout {
    move |src, dst| {
        let (lo, hi) = (src - PAGES_AT, src - PAGES_AT + dst.len());
        if lo < 2 * PAGE && hi > PAGE {
            return if hi - lo > PAGE { crate::titleread::Readout::NotCommitted } else { hole };
        }
        for (i, b) in dst.iter_mut().enumerate() {
            *b = page_byte(lo + i);
        }
        crate::titleread::Readout::Read
    }
}

fn dirty_pages() {
    let dirty = |_: usize, dst: &mut [u8]| {
        dst.fill(0xAA);
        crate::titleread::Readout::Read
    };
    assert!(placed::with_runs_by(PAGES_AT as u64, 3 * PAGE, &[(0, 3 * PAGE as u64)], Reader::Object, |_| (), dirty).is_some());
}

#[test]
fn an_uncommitted_page_zeros_only_itself_not_the_resident_pages_around_it() {
    for (at, len) in [(0, 3 * PAGE), (0x100, 3 * PAGE - 0x200)] {
        dirty_pages();
        let runs = [(at as u64, len as u64)];
        let read = placed::with_runs_by(PAGES_AT as u64, 3 * PAGE, &runs, Reader::Object, |b| b.to_vec(), three_pages(crate::titleread::Readout::NotCommitted));
        let (seen, _) = read.expect("an uncommitted page is no read failure");
        assert!((at..PAGE).all(|i| seen[i] == page_byte(i)), "the resident page before the hole is kept");
        assert!(seen[PAGE..2 * PAGE].iter().all(|&b| b == 0), "the uncommitted page reads as zeros");
        assert!((2 * PAGE..at + len).all(|i| seen[i] == page_byte(i)), "the resident page after the hole is kept");
        assert!(seen[..at].iter().chain(&seen[at + len..]).all(|&b| b == 0xAA), "bytes outside the run are untouched");
    }
}

static UNREADABLE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn an_unreadable_or_discarded_page_cancels_the_read() {
    let _guard = UNREADABLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for hole in [crate::titleread::Readout::Unreadable, crate::titleread::Readout::Discarded] {
        let before = unreadable_count();
        let mut called = false;
        let read = placed::with_runs_by(PAGES_AT as u64, 3 * PAGE, &[(0, 3 * PAGE as u64)], Reader::Object, |_| called = true, three_pages(hole));
        assert!(read.is_none() && !called, "{hole:?} page: no bytes are handed on, so no copy is made");
        #[cfg(feature = "diagnostics")]
        assert_eq!(unreadable_count(), before + 1, "{hole:?} page is counted in UNREADABLE");
        #[cfg(not(feature = "diagnostics"))]
        assert_eq!(unreadable_count(), before);
    }
}

#[test]
fn a_release_met_by_the_page_fallback_cancels_the_read_without_a_fault() {
    let _guard = UNREADABLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = unreadable_count();
    let mut called = false;
    let read = placed::with_runs_by(
        PAGES_AT as u64,
        3 * PAGE,
        &[(0, 3 * PAGE as u64)],
        Reader::Object,
        |_| called = true,
        three_pages(crate::titleread::Readout::Released),
    );
    assert!(read.is_none() && !called, "a page released after the whole-run read is neither zeroed nor reread from a new claim");
    let whole = placed::with_runs_by(PAGES_AT as u64, PAGE, &[(0, PAGE as u64)], Reader::Object, |_| called = true, |_, _| {
        crate::titleread::Readout::Released
    });
    assert!(whole.is_none() && !called, "a released whole run never falls back to its pages");
    assert_eq!(unreadable_count(), before, "a release is not an unreadable-read fault");
}

static RELEASED_TITLE: [u8; 3 * PAGE] = [0x5A; 3 * PAGE];

#[test]
fn a_release_and_recommit_between_the_whole_run_and_its_pages_cancels_the_read() {
    let _guard = UNREADABLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let at = RELEASED_TITLE.as_ptr() as usize;
    let before = unreadable_count();
    let claim = crate::titleread::release_epoch();
    let whole_run = std::cell::Cell::new(true);
    let read_run = |src: usize, dst: &mut [u8]| {
        if whole_run.replace(false) {
            crate::titleread::note_release(at + PAGE, at + 2 * PAGE);
            return crate::titleread::Readout::NotCommitted;
        }
        crate::titleread::read_resident_since(claim, src, dst, crate::titleread::Site::TextureRuns)
    };
    let mut called = false;
    let read = placed::with_runs_by(at as u64, 3 * PAGE, &[(0, 3 * PAGE as u64)], Reader::Object, |_| called = true, read_run);
    assert!(read.is_none() && !called, "the recommitted page is read under the run's claim and refused, not published as bytes or zeros");
    assert_eq!(unreadable_count(), before, "a release is not an unreadable-read fault");
}

static LAST_PAGE_TITLE: [u8; 3 * PAGE] = [0x3C; 3 * PAGE];

#[test]
fn a_release_met_by_the_last_pages_residency_check_cancels_the_upload() {
    let _guard = UNREADABLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let at = LAST_PAGE_TITLE.as_ptr() as usize;
    let end = at + 3 * PAGE;
    let before = unreadable_count();
    let claim = crate::titleread::release_epoch();
    let pages = std::cell::Cell::new(Vec::new());
    let read_run = |src: usize, dst: &mut [u8]| {
        if dst.len() == 3 * PAGE {
            return crate::titleread::Readout::NotCommitted;
        }
        if src + dst.len() == end {
            crate::titleread::note_release(src, end);
        }
        let out = crate::titleread::read_resident_since(claim, src, dst, crate::titleread::Site::TextureRuns);
        let mut seen = pages.take();
        seen.push(out);
        pages.set(seen);
        out
    };
    let mut called = false;
    let read = placed::with_runs_by(at as u64, 3 * PAGE, &[(0, 3 * PAGE as u64)], Reader::Object, |_| called = true, read_run);
    assert!(read.is_none() && !called, "a release met at the last page's residency check hands no bytes on: no upload is made");
    let seen = pages.take();
    let (last, earlier) = seen.split_last().expect("the run fell back to its pages");
    assert_eq!(seen.len(), (end - 1) / PAGE - at / PAGE + 1, "the release is met only at the last page");
    assert!(earlier.iter().all(|&o| o == crate::titleread::Readout::Read), "every page before it was read: {earlier:?}");
    assert_eq!(*last, crate::titleread::Readout::Released);
    assert_eq!(unreadable_count(), before, "a release is not an unreadable-read fault");
}

static DECOMMITTING_TITLE: [u8; 3 * PAGE] = [0x6B; 3 * PAGE];

#[test]
fn a_decommit_in_progress_when_claim_starts_cancels_the_page_fallback() {
    let _guard = UNREADABLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let at = DECOMMITTING_TITLE.as_ptr() as usize;
    let end = at + 3 * PAGE;
    let last = ((end - 1) / PAGE * PAGE).max(at);
    let before = unreadable_count();
    let _decommit = crate::titleread::begin_release(last, end);
    let claim = crate::titleread::release_epoch();
    let pages = std::cell::Cell::new(Vec::new());
    let read_run = |src: usize, dst: &mut [u8]| {
        if dst.len() == 3 * PAGE {
            return crate::titleread::Readout::NotCommitted;
        }
        let out = crate::titleread::read_resident_since(claim, src, dst, crate::titleread::Site::TextureRuns);
        let mut seen = pages.take();
        seen.push(out);
        pages.set(seen);
        out
    };
    let mut called = false;
    let read = placed::with_runs_by(at as u64, 3 * PAGE, &[(0, 3 * PAGE as u64)], Reader::Object, |_| called = true, read_run);
    assert!(read.is_none() && !called, "a decommit begun before the claim and still in progress hands no bytes on: no upload is made");
    let seen = pages.take();
    let (last_page, earlier) = seen.split_last().expect("the run fell back to its pages");
    assert_eq!(seen.len(), (end - 1) / PAGE - at / PAGE + 1, "the decommit is met only at the last page");
    assert!(earlier.iter().all(|&o| o == crate::titleread::Readout::Read), "every page before it was read: {earlier:?}");
    assert_eq!(*last_page, crate::titleread::Readout::Released, "a claim taken after the decommit began is still refused");
    assert_eq!(unreadable_count(), before, "a release is not an unreadable-read fault");
}

fn runs_after_dirty_read(read: impl Fn(usize, &mut [u8]) -> crate::titleread::Readout) -> Option<(Vec<u8>, u64)> {
    let dirty = |_: usize, dst: &mut [u8]| {
        dst.fill(0xAA);
        crate::titleread::Readout::Read
    };
    assert!(placed::with_runs_by(0x1000, 32, &[(0, 32)], Reader::Object, |_| (), dirty).is_some());
    placed::with_runs_by(0x1000, 32, &[(8, 16)], Reader::Object, |b| b.to_vec(), read)
}

fn unreadable_count() -> u64 {
    #[cfg(feature = "diagnostics")]
    return report::FRAME[UNREADABLE + Reader::Object as usize].load(Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    0
}

#[test]
fn uncommitted_texture_runs_read_as_counted_zeros() {
    let _guard = UNREADABLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = unreadable_count();
    let (seen, _) = runs_after_dirty_read(|_, _| crate::titleread::Readout::NotCommitted).expect("an uncommitted run is read");
    assert!(seen[8..24].iter().all(|&b| b == 0), "an unstreamed run is zeros, not the buffer's earlier bytes");
    assert!(seen[..8].iter().all(|&b| b == 0xAA) && seen[24..].iter().all(|&b| b == 0xAA), "bytes between the runs are untouched");
    assert_eq!(unreadable_count(), before, "an uncommitted run is not an unreadable-read fault");
}

#[test]
fn committed_unreadable_texture_run_is_fault() {
    let _guard = UNREADABLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for out in [crate::titleread::Readout::Unreadable, crate::titleread::Readout::Discarded] {
        let before = unreadable_count();
        assert!(runs_after_dirty_read(move |_, _| out).is_none(), "{out:?} run cancels the read instead of zeroing it");
        #[cfg(feature = "diagnostics")]
        assert_eq!(unreadable_count(), before + 1, "{out:?} run is counted in UNREADABLE");
        #[cfg(not(feature = "diagnostics"))]
        assert_eq!(unreadable_count(), before);
    }
}

use super::*;

#[test]
fn temp_sub_pool_respects_async_fence_and_best_fit() {
    let mut sub = TempSubPool::new(8 << 20, 4);
    let mut retire = Vec::new();
    let b_small = PooledBuffer {
        id: BufferId::from_parts(1, 1),
        gpu: 0x1000,
        ptr: 0,
        cap: 2 << 20,
        upload: false,
    };
    let b_large = PooledBuffer {
        id: BufferId::from_parts(2, 1),
        gpu: 0x2000,
        ptr: 0,
        cap: 4 << 20,
        upload: false,
    };
    sub.release(b_large, 5, 4, &mut retire);
    sub.release(b_small, 5, 4, &mut retire);
    assert!(retire.is_empty());
    assert!(sub.take_free(1 << 20).is_none());

    sub.sweep(4, &mut retire);
    assert!(sub.take_free(1 << 20).is_none());

    sub.sweep(5, &mut retire);
    let got = sub.take_free(1 << 20).unwrap();
    assert_eq!(got.id, BufferId::from_parts(1, 1));
    let got2 = sub.take_free(3 << 20).unwrap();
    assert_eq!(got2.id, BufferId::from_parts(2, 1));
    assert_eq!(sub.cached_bytes, 0);
}

#[test]
fn displaced_structure_survives_until_holder_drops() {
    struct Flag(Arc<std::sync::atomic::AtomicBool>);
    impl Drop for Flag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }
    let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let old = Arc::new(Flag(dropped.clone()));
    let mut map = BTreeMap::new();
    map.insert(1u64, old.clone());
    let displaced = map.insert(1, Arc::new(Flag(Arc::new(std::sync::atomic::AtomicBool::new(false))))).into_iter().collect::<Vec<_>>();
    drop(old);
    let holder: Box<dyn std::any::Any + Send + Sync> = Box::new(displaced);
    assert!(!dropped.load(Ordering::SeqCst));
    drop(holder);
    assert!(dropped.load(Ordering::SeqCst));
}

fn geometry(vb: u64, ib: u64, tf: u64, vertex_format: DxgiFormat, index_format: DxgiFormat) -> RtTriangleGeometry {
    RtTriangleGeometry {
        transform_va: tf,
        index_format,
        vertex_format,
        index_count: if index_format == DxgiFormat::UNKNOWN { 0 } else { 9 },
        vertex_count: 9,
        index_buffer_va: ib,
        vertex_buffer_va: vb,
        vertex_stride: 12,
        flags: 0,
    }
}

#[test]
fn build_inputs_follow_the_vulkan_alignment_rules() {
    let f32x3 = DxgiFormat::R32G32B32_FLOAT;
    assert!(geometry_aligned(&geometry(0x1004, 0x2002, 0x3010, f32x3, DxgiFormat::R16_UINT)));
    assert!(!geometry_aligned(&geometry(0x1002, 0, 0, f32x3, DxgiFormat::UNKNOWN)), "float vertices need 4 bytes");
    assert!(!geometry_aligned(&geometry(0x1000, 0x2002, 0, f32x3, DxgiFormat::R32_UINT)), "32-bit indices need 4 bytes");
    assert!(!geometry_aligned(&geometry(0x1000, 0, 0x3008, f32x3, DxgiFormat::UNKNOWN)), "the transform needs 16 bytes");
    assert!(geometry_aligned(&geometry(0x1001, 0, 0, DxgiFormat(28), DxgiFormat::UNKNOWN)), "8-bit components align to 1");
}

#[test]
fn triangles_pass_reads_from_aligned_bases_with_biases() {
    let g = geometry(0x1006, 0x2002, 0x3010, DxgiFormat(10), DxgiFormat::R16_UINT);
    let p = triangles_pass(&g, 1, 3, 7, 0x9000);
    assert_eq!((p.vb_va, p.vbias), (0x1000, 6));
    assert_eq!((p.ib_va, p.ibias), (0x2000, 2));
    assert_eq!((p.tf_va, p.tbias, p.transform), (0x3010, 0, 1));
    assert_eq!((p.vb_va + u64::from(p.vbias), p.ib_va + u64::from(p.ibias)), (g.vertex_buffer_va, g.index_buffer_va));
    assert_eq!((p.triangles, p.first, p.geometry, p.geometries, p.index_size), (3, 7, 1, 3, 2));
    assert_eq!(p.threads, 0, "the backend sizes the dispatch");
}

#[test]
fn a_geometry_without_positions_still_writes_its_offsets() {
    let mut empty = geometry(0, 0, 0, DxgiFormat::R32G32B32_FLOAT, DxgiFormat::UNKNOWN);
    empty.vertex_count = 0;
    assert!(empty.has_required_buffers());
    let p = triangles_pass(&empty, 2, 3, 5, 0x9000);
    assert_eq!((p.triangles, p.first, p.geometry, p.geometries), (0, 5, 2, 3));
    assert_eq!(p.transform, 0);
}

#[test]
fn nonempty_geometries_with_null_buffers_or_zero_vertices_are_rejected() {
    let stand_in = 0xABC0_0000u64;
    let raw_null_vb = geometry_desc(0, 0, 6, 0, 9, 0, 0, 12);
    let d_null_vb = describe_geometry(raw_null_vb.as_ptr() as u64, stand_in).expect("prebuild still describes null vb");
    assert!(!batch::described_has_required_buffers(&d_null_vb));

    let raw_null_ib = geometry_desc(0, 57, 6, 9, 9, 0, 0x7000, 12);
    let d_null_ib = describe_geometry(raw_null_ib.as_ptr() as u64, stand_in).expect("prebuild still describes null ib");
    assert!(!batch::described_has_required_buffers(&d_null_ib));

    let raw_zero_verts = geometry_desc(0, 57, 6, 9, 0, 0x6000, 0x7000, 12);
    let d_zero_verts = describe_geometry(raw_zero_verts.as_ptr() as u64, stand_in).expect("prebuild still describes zero verts");
    assert!(!batch::described_has_required_buffers(&d_zero_verts));

    let raw_empty = geometry_desc(0, 57, 6, 2, 0, 0, 0, 12);
    let d_empty = describe_geometry(raw_empty.as_ptr() as u64, stand_in).expect("empty geometry");
    assert!(batch::described_has_required_buffers(&d_empty));

    let raw_valid = geometry_desc(0, 57, 6, 9, 9, 0x6000, 0x7000, 12);
    let d_valid = describe_geometry(raw_valid.as_ptr() as u64, stand_in).expect("valid indexed geometry");
    assert!(batch::described_has_required_buffers(&d_valid));

    let null_ib_geo = geometry(0x1000, 0, 0, DxgiFormat::R32G32B32_FLOAT, DxgiFormat::R16_UINT);
    assert!(!null_ib_geo.has_required_buffers());
    assert_eq!(triangles_pass(&null_ib_geo, 0, 1, 0, 0x9000).triangles, 0);
}

#[test]
fn counts_reads_stay_inside_the_mapped_counts() {
    let mut cells = vec![0u32; COUNTS_DWORDS as usize];
    cells[vesuvite_shader::emit::sites::RT_COUNTS as usize] = 42;
    let base = cells.as_ptr() as usize;
    assert_eq!(counts_dword(base, vesuvite_shader::emit::sites::RT_COUNTS), Some(42));
    assert_eq!(counts_dword(base, COUNTS_DWORDS), None);
    assert_eq!(counts_dword(0, 0), None);
}

#[test]
fn walk_programs_are_said_once_each() {
    let said = Mutex::new(BTreeSet::new());
    assert!(hooks::first_of(&said, "aa"));
    assert!(!hooks::first_of(&said, "aa"));
    assert!(hooks::first_of(&said, "bb"));
}

fn structure(top: bool, flags: u32, size: u64, cap: u64, range: Option<Arc<Range>>, post: Option<(Arc<PostBuild>, u32)>) -> Arc<Structure> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let n = NEXT.fetch_add(1, Ordering::Relaxed) as u32;
    Arc::new(Structure {
        owned: Arc::new(AccelOwned { handle: AccelStructHandle::from_parts(n, 1), backing: OwnedBuffer::new(BufferId::from_parts(n, 1)), _lease: None, memory: Default::default() }),
        gpu: 0x7000_0000 + u64::from(n) * 0x1000,
        top,
        flags,
        size,
        cap,
        range,
        post,
        compacted: AtomicU64::new(0),
        holds: Vec::new(),
        blas_sigs: None,
        made_from: None,
        recipe: None,
        life: Default::default(),
    })
}

fn readback(slots: &mut [u64]) -> Arc<PostBuild> {
    Arc::new(PostBuild { buf: BufferId::from_parts(0xFFFF, 1), data: slots.as_mut_ptr().cast_const() })
}

#[test]
fn a_destination_keeps_its_structure_across_updates_and_rebuilds_that_fit() {
    let none = || -> Option<(u64, u64)> { panic!("a standing structure that holds the build is not placed again") };
    assert_eq!(placement(Some((false, 4096)), false, build_need(None, 4000).unwrap(), none), Placed::Standing, "a rebuild");
    assert_eq!(placement(Some((false, 4096)), false, build_need(Some(4096), 9000).unwrap(), none), Placed::Standing, "an update is sized by its source");
    assert_eq!(placement(Some((false, 1024)), false, build_need(Some(1024), 9000).unwrap(), none), Placed::Standing, "an update of a compacted structure keeps its bytes");
    assert_eq!(placement(Some((true, 4096)), true, 4096, none), Placed::Standing, "a top level");
    assert_eq!(placement(Some((false, 1024)), false, build_need(None, 4096).unwrap(), || Some((512, 8192))), Placed::At(512), "a full build larger than a compacted one is made anew in the title's range");
    assert_eq!(placement(Some((true, 8192)), false, 4096, || Some((0, 8192))), Placed::At(0), "another level is not reused");
    assert_eq!(build_need(None, 1000), Some(1024));
}

#[test]
fn a_build_with_no_room_at_its_destination_is_refused_and_counted() {
    assert_eq!(placement(None, false, 4096, || None), Placed::Unplaced, "in no block of ours");
    assert_eq!(placement(None, false, 4096, || Some((0, 0))), Placed::Unplaced, "a range the arena did not hand out");
    assert_eq!(placement(None, false, 4096, || Some((128, 8192))), Placed::Misplaced(128));
    assert_eq!(placement(None, false, 4096, || Some((256, 2048))), Placed::Larger(2048));
    assert_eq!(placement(Some((false, 1024)), false, 4096, || Some((0, 2048))), Placed::Larger(2048));
    let (unplaced, larger, misplaced, tops) = (
        AS_UNPLACED.load(Ordering::Relaxed),
        AS_LARGER.load(Ordering::Relaxed),
        AS_MISPLACED.load(Ordering::Relaxed),
        TLAS_REFUSED.load(Ordering::Relaxed),
    );
    assert!(note_unplaced(Placed::Unplaced, 0x1000, 4096, false, "a build") > unplaced);
    assert!(note_unplaced(Placed::Larger(2048), 0x1000, 4096, true, "a build") > larger);
    assert!(note_unplaced(Placed::Misplaced(128), 0x1000, 4096, false, "a copy") > misplaced);
    assert!(TLAS_REFUSED.load(Ordering::Relaxed) > tops);
    assert_eq!(note_unplaced(Placed::Standing, 0x1000, 4096, false, "a build"), 0, "a placed build is no refusal");
    assert_eq!(note_unplaced(Placed::At(0), 0x1000, 4096, false, "a build"), 0);
}

fn header_with(top: bool, flags: u32, count: u32, descs: u64) -> [u8; 24] {
    let mut h = [0u8; 24];
    h[0..4].copy_from_slice(&u32::from(!top).to_le_bytes());
    h[4..8].copy_from_slice(&flags.to_le_bytes());
    h[8..12].copy_from_slice(&count.to_le_bytes());
    h[16..24].copy_from_slice(&descs.to_le_bytes());
    h
}

#[allow(clippy::too_many_arguments)]
pub(super) fn geometry_desc(transform: u64, index_format: u32, vertex_format: u32, indices: u32, vertices: u32, ib: u64, vb: u64, stride: u64) -> [u8; 56] {
    let mut g = [0u8; 56];
    g[8..16].copy_from_slice(&transform.to_le_bytes());
    g[16..20].copy_from_slice(&index_format.to_le_bytes());
    g[20..24].copy_from_slice(&vertex_format.to_le_bytes());
    g[24..28].copy_from_slice(&indices.to_le_bytes());
    g[28..32].copy_from_slice(&vertices.to_le_bytes());
    g[32..40].copy_from_slice(&ib.to_le_bytes());
    g[40..48].copy_from_slice(&vb.to_le_bytes());
    g[48..56].copy_from_slice(&stride.to_le_bytes());
    g
}

#[test]
fn prebuild_and_build_size_one_reading_of_the_descriptions() {
    let stand_in = 0xABC0_0000u64;
    let mut descs = Vec::new();
    descs.extend_from_slice(&geometry_desc(0x5000, 53, 16, 301, 90, 0x6000, 0x7000, 0x8000 | 16));
    descs.extend_from_slice(&geometry_desc(0, 0, 6, 0, 33, 0, 0x7100, 12));
    let h = header_with(false, ALLOW_COMPACTION | PERFORM_UPDATE, 2, descs.as_ptr() as u64);
    let h = header(h.as_ptr() as u64).expect("a bottom level's header");
    let (inputs, described_geos) = described(&h, stand_in).expect("descriptions the host builds");
    let AccelStructInputs::BottomLevel { geometries } = inputs else { panic!("a bottom level") };
    assert_eq!(geometries, described_geos.iter().map(|d| d.geo.clone()).collect::<Vec<_>>(), "the build places by the geometries the prebuild sized");
    let packed = &described_geos[0];
    assert_eq!((packed.geo.index_format, packed.geo.index_count), (DxgiFormat::R16_UINT, 300), "the packed indices as the host decodes them");
    assert_eq!((packed.geo.vertex_format, packed.geo.vertex_stride), (DxgiFormat::R32G32B32_FLOAT, 12), "the quantised positions as the host decodes them");
    assert_eq!((packed.geo.transform_va, packed.geo.index_buffer_va, packed.geo.vertex_buffer_va), (stand_in, stand_in, stand_in));
    assert_eq!((packed.transform, packed.ib, packed.vb, packed.stride, packed.swap), (0x5000, 0x6000, 0x7000, 16, true));
    let plain = &described_geos[1];
    assert_eq!((plain.geo.transform_va, plain.geo.index_buffer_va, plain.geo.vertex_count), (0, 0, 33));

    let top = header_with(true, 0, 7, 0x9000);
    let (inputs, none) = described(&header(top.as_ptr() as u64).unwrap(), stand_in).unwrap();
    assert!(none.is_empty());
    assert!(matches!(inputs, AccelStructInputs::TopLevel { num_instances: 7, instance_descs_va } if instance_descs_va == stand_in));

    let bad = geometry_desc(0, 99, 6, 3, 3, 0x6000, 0x7000, 12);
    let h = header_with(false, 0, 1, bad.as_ptr() as u64);
    assert_eq!(described(&header(h.as_ptr() as u64).unwrap(), stand_in).err(), Some(Reason::Description), "refused by both, never sized as 0 and built");
}

static COUNTS: Mutex<()> = Mutex::new(());

fn refusals() -> Vec<u64> {
    REFUSALS.iter().map(|c| c.load(Ordering::Relaxed)).collect()
}

fn only_changed(before: &[u64], after: &[u64], by: &[(Reason, u64)]) -> bool {
    (0..Reason::COUNT).all(|i| after[i] - before[i] == by.iter().filter(|(r, _)| *r as usize == i).map(|(_, n)| n).sum::<u64>())
}

#[test]
fn a_refused_build_always_ends_the_structure_standing_at_its_destination_and_counts_its_reason() {
    let _gate = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let (blas, tlas, nothing) = (0x7_1000_0000u64, 0x7_1000_1000u64, 0x7_1000_2000u64);
    {
        let mut m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        m.insert(blas, structure(false, 0, 256, 256, None, None));
        m.insert(tlas, structure(true, 0, 256, 256, None, None));
    }
    let gen0 = BLAS_GEN.load(Ordering::Acquire);
    let before = refusals();
    assert!(refuse(blas, Reason::Scratch).is_some_and(|s| !s.top), "the previous bottom level is handed back to be held");
    assert!(!MAP.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&blas), "no stale build stays live");
    assert!(BLAS_GEN.load(Ordering::Acquire) > gen0, "the instances' table is made again");
    assert!(refuse(tlas, Reason::InstanceRange).is_some_and(|s| s.top));
    assert!(!MAP.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&tlas));
    assert!(refuse(nothing, Reason::BlasTable).is_none(), "a refusal with nothing standing is still counted");
    let after = refusals();
    assert!(only_changed(&before, &after, &[(Reason::Scratch, 1), (Reason::InstanceRange, 1), (Reason::BlasTable, 1)]));
    assert_eq!(Reason::Scratch.note(0x1000), before[Reason::Scratch as usize] + 2);
}

#[test]
fn a_batch_on_a_list_that_is_not_ours_is_counted_and_ends_every_destination() {
    let _gate = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let dests = [0x7_2000_0000u64, 0x7_2000_1000, 0x7_2000_2000];
    {
        let mut m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        m.insert(dests[0], structure(false, 0, 256, 256, None, None));
        m.insert(dests[1], structure(true, 0, 256, 256, None, None));
    }
    let before = refusals();
    let ran = recorded(0, &dests, |_, _| panic!("a null list records nothing"));
    assert!(ran.is_none());
    assert!(only_changed(&before, &refusals(), &[(Reason::BatchLost, 3)]), "every destination is one lost build");
    let m = MAP.lock().unwrap_or_else(|e| e.into_inner());
    assert!(dests.iter().all(|d| !m.contains_key(d)), "the previous builds do not stay live");
}

fn asks_at(n: u32, at: u64) -> [u8; 0x40] {
    let mut d = [0u8; 0x40];
    d[0x30..0x34].copy_from_slice(&n.to_le_bytes());
    d[0x38..0x40].copy_from_slice(&at.to_le_bytes());
    d
}

fn ask(dest: u64, kind: u32) -> [u8; 16] {
    let mut a = [0u8; 16];
    a[0..8].copy_from_slice(&dest.to_le_bytes());
    a[8..12].copy_from_slice(&kind.to_le_bytes());
    a
}

#[test]
fn post_build_asks_are_read_whole_or_the_build_is_refused() {
    let mut asks = Vec::new();
    for dest in 1..=u64::from(MOST_POST_ASKS) {
        asks.extend_from_slice(&ask(0x9000 + dest * 8, 0));
    }
    let d = asks_at(MOST_POST_ASKS, asks.as_ptr() as u64);
    let all = post_asks(d.as_ptr() as u64).expect("the most asks are read, none clipped");
    assert_eq!(all.len(), MOST_POST_ASKS as usize);
    assert_eq!(all.last(), Some(&(0x9000 + u64::from(MOST_POST_ASKS) * 8)));

    asks.extend_from_slice(&ask(0xA000, 0));
    let over = asks_at(MOST_POST_ASKS + 1, asks.as_ptr() as u64);
    assert_eq!(post_asks(over.as_ptr() as u64), Err(Reason::PostAsks), "one past the most is refused, not clipped");

    let mixed = [ask(0xB000, 1), ask(0, 0), ask(0xB100, 0)].concat();
    let d = asks_at(3, mixed.as_ptr() as u64);
    assert_eq!(post_asks(d.as_ptr() as u64), Ok(vec![0xB100]), "other kinds and empty destinations are no asks");

    assert_eq!(post_asks(asks_at(0, 0).as_ptr() as u64), Ok(Vec::new()), "no asks");
    assert_eq!(post_asks(asks_at(2, 0).as_ptr() as u64), Err(Reason::PostAsks), "asks the title's memory does not hold");
}

#[test]
fn a_bottom_level_of_more_geometries_than_the_host_builds_is_refused_whole() {
    let stand_in = 0xABC0_0000u64;
    let mut descs = Vec::new();
    for _ in 0..MOST_GEOMETRIES {
        descs.extend_from_slice(&geometry_desc(0, 0, 6, 0, 3, 0, 0x7100, 12));
    }
    let fits = header_with(false, 0, MOST_GEOMETRIES, descs.as_ptr() as u64);
    let (inputs, geos) = described(&header(fits.as_ptr() as u64).unwrap(), stand_in).expect("the most geometries are built");
    assert_eq!(geos.len(), MOST_GEOMETRIES as usize);
    assert!(matches!(inputs, AccelStructInputs::BottomLevel { geometries } if geometries.len() == MOST_GEOMETRIES as usize));

    let over = header_with(false, 0, MOST_GEOMETRIES + 1, descs.as_ptr() as u64);
    assert_eq!(described(&header(over.as_ptr() as u64).unwrap(), stand_in).err(), Some(Reason::Geometries), "never clipped to the first of them");
}

#[test]
fn an_empty_top_level_bind_says_why() {
    let _gate = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let (blas, tlas, unbuilt) = (0x7_3000_0000u64, 0x7_3000_1000u64, 0x7_3000_2000u64);
    {
        let mut m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        m.insert(blas, structure(false, 0, 256, 256, None, None));
        m.insert(tlas, structure(true, 0, 256, 256, None, None));
    }
    assert_eq!(live_top(None).err(), Some(EmptyBind::NoTitle));
    assert_eq!(live_top(Some(unbuilt)).err(), Some(EmptyBind::Unbuilt));
    assert_eq!(live_top(Some(blas)).err(), Some(EmptyBind::NotTop), "a bottom level stands where a top level was asked for");
    assert!(live_top(Some(tlas)).is_ok_and(|s| s.top));

    let before: Vec<u64> = EMPTY_BINDS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    EmptyBind::NotTop.note();
    EmptyBind::Unbuilt.note();
    EmptyBind::Unbuilt.note();
    let after: Vec<u64> = EMPTY_BINDS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    assert_eq!(
        [EmptyBind::NoTitle, EmptyBind::Unbuilt, EmptyBind::NotTop].map(|r| after[r as usize] - before[r as usize]),
        [0, 2, 1]
    );
    let mut m = MAP.lock().unwrap_or_else(|e| e.into_inner());
    m.remove(&blas);
    m.remove(&tlas);
}

#[test]
fn compacted_sizes_are_kept_at_retire_and_carried_by_updates() {
    let mut slots = vec![0u64; 2];
    let pb = readback(&mut slots);
    let built = structure(false, ALLOW_COMPACTION | ALLOW_UPDATE, 8192, 8192, None, Some((pb.clone(), 1)));
    assert_eq!(built.compacted_size(), None, "not written yet");
    unsafe { pb.data.cast_mut().add(1).write_volatile(1000) };
    drop(Retiring(built.clone()));
    unsafe { pb.data.cast_mut().add(1).write_volatile(0) };
    assert_eq!(built.compacted_size(), Some(1024), "kept when the list that built it retired");

    let (post, kept) = Structure::carried(None, Some(&built));
    assert!(post.as_ref().is_some_and(|(p, slot)| Arc::ptr_eq(p, &pb) && *slot == 1));
    assert_eq!(kept, 1000, "an update that asks no size keeps its source's");
    let (own, kept) = Structure::carried(Some((pb.clone(), 0)), Some(&built));
    assert_eq!((own.map(|(_, slot)| slot), kept), (Some(0), 0), "an update that asks has its own");
    assert_eq!(Structure::carried(None, None).1, 0);

    let downgrades = COMPACT_DOWNGRADES.load(Ordering::Relaxed);
    assert_eq!(copy_size(&built, 1), (Some(1024), 1024));
    assert_eq!(copy_size(&built, 0), (None, 8192), "a clone");
    assert_eq!(COMPACT_DOWNGRADES.load(Ordering::Relaxed), downgrades);
    let unwritten = structure(false, ALLOW_COMPACTION, 8192, 8192, None, Some((pb.clone(), 0)));
    assert_eq!(copy_size(&unwritten, 1), (None, 8192));
    assert!(COMPACT_DOWNGRADES.load(Ordering::Relaxed) > downgrades, "a full-size downgrade is counted");
    let unflagged = COMPACT_UNFLAGGED.load(Ordering::Relaxed);
    assert_eq!(copy_size(&structure(false, 0, 4096, 4096, None, None), 1), (None, 4096));
    assert!(COMPACT_UNFLAGGED.load(Ordering::Relaxed) > unflagged);
    drop((built, unwritten));
    drop(pb);
    drop(slots);
}

#[test]
fn a_freed_range_ends_every_structure_in_it() {
    let base = 0x5_0000_0000u64;
    let mut slots = vec![0u64; 1];
    let pb = readback(&mut slots);
    {
        let mut m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        for k in [base - 0x100, base, base + 0x400, base + 0xFF00, base + 0x1_0000] {
            m.insert(k, structure(false, 0, 256, 256, None, None));
        }
    }
    POST_MAP.insert(&[(base + 0x800) as usize], &(pb.clone(), 0));
    let gen0 = BLAS_GEN.load(Ordering::Acquire);
    forget(base, 0x1_0000);
    let m = MAP.lock().unwrap_or_else(|e| e.into_inner());
    assert!(m.contains_key(&(base - 0x100)) && m.contains_key(&(base + 0x1_0000)), "outside the range");
    assert!(![base, base + 0x400, base + 0xFF00].iter().any(|k| m.contains_key(k)), "every structure inside, not only its first");
    drop(m);
    assert!(POST_MAP.now((base + 0x800) as usize).is_none());
    assert!(BLAS_GEN.load(Ordering::Acquire) > gen0, "the instances' table is made again");
    let mut m = MAP.lock().unwrap_or_else(|e| e.into_inner());
    m.remove(&(base - 0x100));
    m.remove(&(base + 0x1_0000));
    drop(m);
    drop(pb);
    drop(slots);
}

fn fake_slab(whole: u64) -> Option<(OwnedBuffer, u64)> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    Some((OwnedBuffer::new(BufferId::from_parts(0x8000 + n as u32, 1)), 0x9_0000_0000 + n * whole.max(slabs::SLAB)))
}

#[test]
fn a_rehydrate_takes_a_slab_range_and_is_never_unplaced() {
    let placed = prebuilt_placement(None, false, 4096, 0);
    assert_eq!(placed, Placed::Leased, "a destination with no home takes a new range, never refused for want of a block");
    assert_eq!(note_unplaced(placed, 0xff0200000, 4096, false, "a build"), 0, "a leased build is no refusal");
    assert_eq!(note_unplaced(Placed::Remade, 0xff0200000, 4096, true, "a build"), 0, "nor one remade at its home");
    assert_eq!(note_unplaced(Placed::Rehomed, 0xff0200000, 8192, false, "a build"), 0, "nor one moved to a larger home");
    static HOME: Mutex<slabs::Slabs> = Mutex::new(slabs::Slabs::new());
    let lease = slabs::Lease::take_in(&HOME, 1000, 0, fake_slab).expect("a range of a new slab");
    assert_eq!((lease.at, lease.len), (0, 1024), "on 256 bytes");
    assert_eq!(lease.gpu % 256, 0);
    let big = slabs::Lease::take_in(&HOME, 3 << 20, 0, fake_slab).expect("a slab of its own");
    assert_eq!((big.at, big.len), (0, 3 << 20));
    let lens: Vec<u64> = HOME.lock().unwrap().by_id.values().map(|s| s.len).collect();
    assert_eq!(lens, vec![slabs::SLAB, 3 << 20], "over half a slab has a slab of its own");
    assert!(slabs::Lease::take_in(&HOME, 4 << 20, 0, |_| None).is_none(), "no buffer, no range");
}

#[test]
fn a_destination_keeps_its_home_while_builds_fit_it_and_moves_whole_when_one_is_larger() {
    assert_eq!(prebuilt_placement(Some((false, 4096, Some(900))), false, 4096, 900), Placed::Standing);
    assert_eq!(prebuilt_placement(Some((false, 4096, Some(900))), false, 2048, 300), Placed::Standing, "a smaller one fits");
    assert_eq!(prebuilt_placement(Some((false, 4096, None)), false, 4096, 900), Placed::Standing, "a home without positions takes them in place");
    assert_eq!(prebuilt_placement(Some((false, 4096, Some(900))), false, 8192, 900), Placed::Rehomed, "more bytes than its range move it, never refused");
    assert_eq!(prebuilt_placement(Some((false, 4096, Some(900))), false, 4096, 901), Placed::Rehomed, "and so do more triangle positions than its home's");
    assert_eq!(prebuilt_placement(Some((true, 4096, None)), false, 4096, 0), Placed::Remade, "another level is made again in the same range");
    assert_eq!(prebuilt_placement(Some((true, 4096, None)), false, 8192, 0), Placed::Rehomed);
}

struct Rebuilds {
    slabs: &'static Mutex<slabs::Slabs>,
    homes: BTreeMap<u64, Home>,
    map: BTreeMap<u64, Arc<Structure>>,
    made: u32,
    /// The positions' pool as the test lays it out, ranges never given back.
    pool: Runs,
    /// Homes moved from, as the host's reclaim keeps them until the card is done.
    left: Vec<Home>,
}

impl Rebuilds {
    fn new(slabs: &'static Mutex<slabs::Slabs>) -> Self {
        Self { slabs, homes: BTreeMap::new(), map: BTreeMap::new(), made: 0, pool: Runs::new(1 << 20), left: Vec::new() }
    }

    /// A build at `dest` as `record_batched` makes it: placed at its home with its positions there, then standing in the map; `Err` as it is refused.
    fn build(&mut self, dest: u64, top: bool, need: u64, positions: u64) -> Result<u64, Placed> {
        let slabs = self.slabs;
        let made = &mut self.made;
        let pool = &mut self.pool;
        let make = |l: &slabs::Lease| {
            *made += 1;
            Some((AccelStructHandle::from_parts(0x5000 + *made, 1), l.gpu))
        };
        let allocate = |len: u64| {
            let len = len.max(16).next_multiple_of(16);
            pool.take(len).map(|at| Arc::new(Range { at, len }))
        };
        let lease = |need| slabs::Lease::take_in(slabs, need, 0, fake_slab);
        let placed = place_home(&mut self.homes, dest, top, need, positions, lease, make, allocate);
        let homed = placed.inspect_err(|_| drop(self.map.remove(&dest)))?;
        self.left.extend(homed.left);
        let range = if top { None } else { homed.positions };
        let s = Structure { owned: homed.owned, gpu: homed.gpu, top, flags: 0, size: need, cap: homed.cap, range, post: None, compacted: AtomicU64::new(0), holds: Vec::new(), blas_sigs: None, made_from: None, recipe: None, life: Default::default() };
        self.map.insert(dest, Arc::new(s));
        Ok(homed.gpu)
    }

    /// The slab ranges (offset, bytes) of `dest`'s home.
    fn lease(&self, dest: u64) -> (u64, u64) {
        let l = &self.homes[&dest].lease;
        (l.at, l.len)
    }

    /// The positions' range (offset, bytes) of `dest`'s home.
    fn positions(&self, dest: u64) -> (u64, u64) {
        let r = self.homes[&dest].positions.as_ref().expect("a bottom level's positions");
        (r.at, r.len)
    }

    /// The (card address, positions' offset) a top level recorded now resolves `dest` to.
    fn row(&self, dest: u64) -> Option<(u64, u32)> {
        blas_rows(&self.map).0.into_iter().find(|r| r.0 == dest).map(|r| (r.1, r.2))
    }
}

#[test]
fn a_top_level_recorded_before_a_rebuild_and_run_after_it_traces_what_the_rebuild_wrote() {
    static HOME: Mutex<slabs::Slabs> = Mutex::new(slabs::Slabs::new());
    let dest = 0xff0_5000_0000u64;
    let mut r = Rebuilds::new(&HOME);
    let first = r.build(dest, false, 4000, 900).expect("a first rehydrate takes its home");
    let recorded_a = r.row(dest).expect("list A's top level names the bottom level");
    assert_eq!(recorded_a.0, first);

    r.map.remove(&dest);
    assert_eq!(r.row(dest), None, "a refused rebuild ends the structure");
    assert_eq!(r.build(dest, false, 4096, 900), Ok(first), "list B's rehydrate after it writes where list A's top level reads");
    assert_eq!(r.row(dest), Some(recorded_a), "list A's recorded row is what list B built, whichever list runs first");

    assert_eq!(r.build(dest, false, 1024, 300), Ok(first), "a smaller one");
    assert_eq!(r.row(dest), Some(recorded_a), "its positions stay where they were too");

    r.map.remove(&dest);
    assert_eq!(r.build(dest, false, 4096, 900), Ok(first), "the next that fits after another refusal is at the same address again");
    assert_eq!(r.row(dest), Some(recorded_a));
    assert!(r.left.is_empty(), "no home was left");
    assert_eq!(HOME.lock().unwrap().by_id.values().map(|s| s.used).collect::<Vec<_>>(), vec![4096], "one range leased, however many rebuilds that fit");
}

#[test]
fn a_larger_rebuild_moves_to_a_new_home_and_a_top_level_recorded_before_it_traces_the_old_one_until_the_card_is_done() {
    static HOME: Mutex<slabs::Slabs> = Mutex::new(slabs::Slabs::new());
    let dest = 0xff0_8000_0000u64;
    let mut r = Rebuilds::new(&HOME);
    let first = r.build(dest, false, 4096, 900).expect("a first rehydrate takes its home");
    let recorded_a = r.row(dest).unwrap();
    let (lease_a, positions_a) = (r.lease(dest), r.positions(dest));
    let held_a = blas_rows(&r.map).1;
    let used = |h: &Mutex<slabs::Slabs>| h.lock().unwrap().by_id.values().map(|s| s.used).sum::<u64>();
    let meets = |(a, al): (u64, u64), (b, bl): (u64, u64)| a < b + bl && b < a + al;

    let moved = r.build(dest, false, 8192, 900).expect("more bytes than its home's are placed, not refused");
    assert_ne!(moved, first, "at a new address");
    let recorded_b = r.row(dest).expect("the instances' table names the new home");
    assert_eq!(recorded_b.0, moved);
    let (lease_b, positions_b) = (r.lease(dest), r.positions(dest));
    assert!(!meets(lease_a, lease_b), "the new range is not the old one's: {lease_a:?} {lease_b:?}");
    assert!(!meets(positions_a, positions_b), "its positions move with it, so no old top level reads the new triangles");
    assert_eq!(recorded_b.1, positions_b.0 as u32);
    assert_eq!(r.left.len(), 1, "the old home is retired, not dropped at once");
    assert_eq!((held_a[0].gpu, held_a[0].range.as_ref().map_or(u32::MAX, |p| p.at as u32)), recorded_a,"list A's top level still holds the old structure and positions");
    assert_eq!(used(&HOME), 4096 + 8192, "the old range stays leased while anything recorded holds it");

    assert_eq!(r.build(dest, false, 8192, 900), Ok(moved), "a rebuild that fits the new home stays there");
    assert_eq!(r.build(dest, false, 2048, 100), Ok(moved), "and so does a smaller one");
    assert_eq!(r.row(dest), Some(recorded_b));
    assert_eq!(r.left.len(), 1);

    let grown = r.build(dest, false, 4096, 4096).expect("more triangle positions than its home's are placed, not refused");
    assert_ne!(grown, moved, "the structure moves with its positions, so a top level recorded before reads one pair");
    assert!(!meets(r.positions(dest), positions_b) && !meets(r.positions(dest), positions_a));
    assert!(!meets(r.lease(dest), lease_a) && !meets(r.lease(dest), lease_b));
    assert_eq!(r.left.len(), 2);
    assert_eq!(r.row(dest), Some((grown, r.positions(dest).0 as u32)));

    r.left.clear();
    assert_eq!(used(&HOME), 4096 + 4096, "the reclaimed home's range goes back once nothing recorded holds it");
    let retired_at = |h: &Mutex<slabs::Slabs>, at: u64| h.lock().unwrap().retired.iter().any(|e| e.2 == at);
    assert!(retired_at(&HOME, lease_b.0), "stamped for the card");
    assert!(!retired_at(&HOME, lease_a.0), "list A's top level still holds the first range");
    drop(held_a);
    assert!(retired_at(&HOME, lease_a.0), "given back once list A lets it go, stamped for the card");
    assert_eq!(used(&HOME), 4096);
    let stamp = crate::host::started() + 1;
    let (_, early, _, _) = HOME.lock().unwrap().take(4096, stamp - 1, fake_slab).unwrap();
    assert!(early != lease_a.0 && early != lease_b.0, "no new occupant before the card has run past both");
}

#[test]
fn a_move_with_no_new_range_leaves_the_home_as_it_was() {
    static HOME: Mutex<slabs::Slabs> = Mutex::new(slabs::Slabs::new());
    let dest = 0xff0_9000_0000u64;
    let mut r = Rebuilds::new(&HOME);
    let first = r.build(dest, false, 4096, 900).unwrap();
    let (handle, lease, positions) = (r.homes[&dest].owned.handle, r.lease(dest), r.positions(dest));
    let make = |_: &slabs::Lease| -> Option<(AccelStructHandle, u64)> { panic!("nothing is made without a range") };
    let refused = place_home(&mut r.homes, dest, false, 8192, 900, |_| None, make, |_| panic!("no positions without a home"));
    assert_eq!(refused.err(), Some(Placed::Rehomed), "what could not be made");
    assert_eq!((r.homes[&dest].owned.handle, r.homes[&dest].gpu, r.lease(dest), r.positions(dest)), (handle, first, lease, positions));
    assert_eq!(r.build(dest, false, 4096, 900), Ok(first), "the next that fits is still at its home");
}

#[test]
fn positions_are_sized_by_the_triangles_a_bottom_level_lists() {
    let f32x3 = DxgiFormat::R32G32B32_FLOAT;
    let indexed = geometry(0x1000, 0x2000, 0, f32x3, DxgiFormat::R16_UINT);
    let listed = geometry(0x1000, 0, 0, f32x3, DxgiFormat::UNKNOWN);
    let bottom = AccelStructInputs::BottomLevel { geometries: vec![indexed, listed] };
    assert_eq!(positions_need(&bottom, true), 4 * (2 + 2) + 36 * (3 + 3));
    assert_eq!(positions_need(&bottom, false), 0, "retired positions pool needs zero position bytes");
    let mut short = geometry(0x1000, 0, 0, f32x3, DxgiFormat::UNKNOWN);
    short.vertex_count = 2;
    assert_eq!(positions_need(&AccelStructInputs::BottomLevel { geometries: vec![short] }, true), 0, "no triangles, no positions");
    assert_eq!(positions_need(&AccelStructInputs::TopLevel { num_instances: 4, instance_descs_va: 0x1000 }, true), 0);
}

#[test]
fn a_home_keeps_its_range_across_levels_and_takes_positions_once() {
    static HOME: Mutex<slabs::Slabs> = Mutex::new(slabs::Slabs::new());
    let dest = 0xff0_6000_0000u64;
    let mut r = Rebuilds::new(&HOME);
    let bottom = r.build(dest, false, 2048, 0).unwrap();
    assert_eq!(r.row(dest), Some((bottom, u32::MAX)), "no triangles, no positions");
    let handle = r.homes[&dest].owned.handle;
    assert_eq!(r.build(dest, false, 2048, 500), Ok(bottom));
    assert_eq!(r.homes[&dest].owned.handle, handle, "the structure standing at its home is built again in place");
    let positions = r.row(dest).unwrap().1;
    assert_ne!(positions, u32::MAX, "a home without positions takes them");
    assert_eq!(r.build(dest, true, 2048, 0), Ok(bottom), "a top level there is made in the same range");
    assert_ne!(r.homes[&dest].owned.handle, handle, "a new acceleration structure of its level");
    assert!(r.homes[&dest].positions.is_none(), "a level change lets the bottom level's positions go");
    assert_eq!(r.row(dest), None, "a top level is no row of the instances' table");
}

#[test]
fn a_home_ends_with_the_memory_freed_under_it_and_gives_its_range_back() {
    static HOME: Mutex<slabs::Slabs> = Mutex::new(slabs::Slabs::new());
    let keep = slabs::Lease::take_in(&HOME, 256, 0, fake_slab).unwrap();
    let dest = 0xff0_7000_0000u64;
    let make = |l: &slabs::Lease| Some((AccelStructHandle::from_parts(0x6001, 1), l.gpu));
    let placed = place_home(&mut homes(), dest, false, 4096, 0, |need| slabs::Lease::take_in(&HOME, need, 0, fake_slab), make, |_| None);
    let homed = placed.expect("a home");
    assert!(homed.left.is_none() && homed.positions.is_none());
    drop(homed);
    assert!(homes().contains_key(&dest));
    assert!(HOME.lock().unwrap().retired.is_empty(), "the home holds its range though nothing else does");
    released(dest as usize - 0x100, 0x1000);
    assert!(!homes().contains_key(&dest));
    assert_eq!(HOME.lock().unwrap().retired.len(), 1, "its range waits for the card");
    drop(keep);
}

#[test]
fn a_dropped_lease_range_is_reused_only_once_its_submission_has_finished() {
    static HOME: Mutex<slabs::Slabs> = Mutex::new(slabs::Slabs::new());
    let mut s = HOME.lock().unwrap();
    let (slab, a, _, _) = s.take(4096, 0, fake_slab).unwrap();
    let (_, b, _, _) = s.take(4096, 0, fake_slab).unwrap();
    assert_eq!((a, b), (0, 4096));
    assert!(s.give(slab, a, 4096, 7).is_none(), "the slab has another lease");
    let (_, c, _, _) = s.take(4096, 6, fake_slab).unwrap();
    assert_eq!(c, 8192, "the card may still use the first range");
    let (_, d, _, _) = s.take(4096, 7, fake_slab).unwrap();
    assert_eq!(d, 0, "free once submission 7 has finished");
    assert!(s.retired.is_empty());
    drop(s);

    let lease = slabs::Lease::take_in(&HOME, 256, 0, fake_slab).unwrap();
    let at = lease.at;
    let stamp = crate::host::started() + 1;
    drop(lease);
    let mut s = HOME.lock().unwrap();
    assert_eq!(s.retired.back().map(|r| (r.0, r.2)), Some((stamp, at)), "stamped with the next submission");
    let (_, early, _, _) = s.take(256, stamp - 1, fake_slab).unwrap();
    assert_ne!(early, at);
    let (_, late, _, _) = s.take(256, stamp, fake_slab).unwrap();
    assert_eq!(late, at);
}

#[test]
fn a_slab_whose_last_lease_goes_is_released() {
    static HOME: Mutex<slabs::Slabs> = Mutex::new(slabs::Slabs::new());
    let released = slabs::SLABS_RELEASED.load(Ordering::Relaxed);
    let a = slabs::Lease::take_in(&HOME, 512, 0, fake_slab).unwrap();
    let b = slabs::Lease::take_in(&HOME, 512, 0, fake_slab).unwrap();
    drop(a);
    assert_eq!(HOME.lock().unwrap().by_id.values().map(|s| s.used).collect::<Vec<_>>(), vec![512]);
    drop(b);
    assert!(HOME.lock().unwrap().by_id.is_empty());
    assert!(slabs::SLABS_RELEASED.load(Ordering::Relaxed) > released);
}

#[test]
fn released_streamed_memory_ends_its_prebuilt_structures_and_gives_their_ranges_back() {
    static HOME: Mutex<slabs::Slabs> = Mutex::new(slabs::Slabs::new());
    let keep = slabs::Lease::take_in(&HOME, 256, 0, fake_slab).unwrap();
    let lease = slabs::Lease::take_in(&HOME, 4096, 0, fake_slab).unwrap();
    let dest = 0xff0_4000_0000u64;
    let s = Arc::new(Structure {
        owned: Arc::new(AccelOwned { handle: AccelStructHandle::from_parts(0x7777, 1), backing: lease.buf.clone(), _lease: Some(lease), memory: Default::default() }),
        gpu: 0x9_0000_0100,
        top: false,
        flags: 0,
        size: 4096,
        cap: 4096,
        range: None,
        post: None,
        compacted: AtomicU64::new(0),
        holds: Vec::new(),
        blas_sigs: None,
        made_from: None,
        recipe: None,
        life: Default::default(),
    });
    let weak = Arc::downgrade(&s);
    MAP.lock().unwrap_or_else(|e| e.into_inner()).insert(dest, s);
    released(dest as usize - 0x1000, 0x2000);
    assert!(!MAP.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&dest));
    assert!(weak.upgrade().is_none(), "nothing else held it");
    assert_eq!(HOME.lock().unwrap().retired.len(), 1, "its range waits for the card");
    drop(keep);
}

#[test]
fn apply_run_outcomes_publishes_accepted_and_invalidates_rejected_builds() {
    let _gate = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let blas_ok_dest = 0x7_4000_0000u64;
    let blas_bad_dest = 0x7_4000_1000u64;
    let tlas_ok_dest = 0x7_4000_2000u64;
    let tlas_bad_dest = 0x7_4000_3000u64;
    let post_ok_addr = 0x7_4100_0000usize;
    let post_bad_addr = 0x7_4100_0008usize;

    // A top level, which the bottom level built over it ends.
    let stale_blas_ok = structure(true, 0, 256, 256, None, None);
    let stale_blas_bad = structure(false, 0, 256, 256, None, None);
    let stale_tlas_bad = structure(true, 0, 256, 256, None, None);
    {
        let mut m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        m.insert(blas_ok_dest, stale_blas_ok.clone());
        m.insert(blas_bad_dest, stale_blas_bad.clone());
        m.insert(tlas_bad_dest, stale_tlas_bad.clone());
    }

    let mut slots = vec![0u64; 2];
    let pb = readback(&mut slots);
    let new_blas_ok = structure(false, ALLOW_COMPACTION, 512, 512, None, Some((pb.clone(), 0)));
    let new_blas_bad = structure(false, ALLOW_COMPACTION, 512, 512, None, Some((pb.clone(), 1)));
    let new_tlas_ok = structure(true, 0, 512, 512, None, None);
    let held_blas = structure(false, 0, 256, 256, None, None);
    let held_blas_weak = Arc::downgrade(&held_blas);
    let new_tlas_bad = Arc::new(Structure {
        owned: Arc::new(AccelOwned {
            handle: AccelStructHandle::from_parts(9991, 1),
            backing: OwnedBuffer::new(BufferId::from_parts(9991, 1)),
            _lease: None,
            memory: Default::default(),
        }),
        gpu: 0x7999_0000,
        top: true,
        flags: 0,
        size: 512,
        cap: 512,
        range: Some(Arc::new(Range { at: 64, len: 16 })),
        post: None,
        compacted: AtomicU64::new(0),
        holds: vec![held_blas],
        blas_sigs: None,
        made_from: None,
        recipe: None,
        life: Default::default(),
    });
    let tlas_bad_weak = Arc::downgrade(&new_tlas_bad);

    let mk_job = |dest: u64, s: Arc<Structure>, post: Option<(Arc<PostBuild>, u32)>, posts: Vec<u64>| batch::PendingBuild {
        dest,
        top: s.top,
        count: 1,
        flags: s.flags,
        handle: s.owned.handle,
        src_handle: None,
        inputs: if s.top {
            AccelStructInputs::TopLevel { num_instances: 1, instance_descs_va: 0x1000 }
        } else {
            AccelStructInputs::BottomLevel { geometries: Vec::new() }
        },
        scratch_va: 0x2000,
        post,
        posts,
        structure: s,
    };

    let jobs = vec![
        mk_job(blas_ok_dest, new_blas_ok.clone(), Some((pb.clone(), 0)), vec![post_ok_addr as u64]),
        mk_job(blas_bad_dest, new_blas_bad.clone(), Some((pb.clone(), 1)), vec![post_bad_addr as u64]),
        mk_job(tlas_ok_dest, new_tlas_ok.clone(), None, Vec::new()),
        mk_job(tlas_bad_dest, new_tlas_bad, None, Vec::new()),
    ];
    let mut accepted = vesuvite_gpu_abi::Accepted::none(4);
    accepted.accept(0);
    accepted.accept(2);

    let gen0 = BLAS_GEN.load(Ordering::Acquire);
    let before_refusals = refusals();
    let blas_before = BLAS_BUILDS.load(Ordering::Relaxed);
    let tlas_before = TLAS_BUILDS.load(Ordering::Relaxed);
    let builds_before = BUILDS.load(Ordering::Relaxed);

    let mut ended = batch::Ended::default();
    let mut remake_titles = Vec::new();
    let effects = batch::apply_run_outcomes(&jobs, &accepted, &[], &mut ended, &mut remake_titles, |_| ());

    assert_eq!(effects.accepted_indices, vec![0, 2]);
    assert_eq!(remake_titles, vec![blas_ok_dest, tlas_ok_dest]);
    assert_eq!(ended.displaced.len(), 3);
    assert!(BLAS_GEN.load(Ordering::Acquire) > gen0);
    assert!(only_changed(&before_refusals, &refusals(), &[(Reason::BackendBuild, 2)]));
    assert_eq!(BLAS_BUILDS.load(Ordering::Relaxed), blas_before + 1);
    assert_eq!(TLAS_BUILDS.load(Ordering::Relaxed), tlas_before + 1);
    assert_eq!(BUILDS.load(Ordering::Relaxed), builds_before + 2);

    {
        let m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        assert!(m.get(&blas_ok_dest).is_some_and(|s| Arc::ptr_eq(s, &new_blas_ok)));
        assert!(!m.contains_key(&blas_bad_dest), "rejected BLAS must invalidate stale MAP entry");
        assert!(m.get(&tlas_ok_dest).is_some_and(|s| Arc::ptr_eq(s, &new_tlas_ok)));
        assert!(!m.contains_key(&tlas_bad_dest), "rejected TLAS must invalidate stale MAP entry");
    }
    {
        assert!(POST_MAP.now(post_ok_addr).is_some());
        assert!(POST_MAP.now(post_bad_addr).is_none(), "rejected BLAS must not register POST_MAP");
    }

    drop(jobs);
    assert!(tlas_bad_weak.upgrade().is_some(), "rejected TLAS with instances stays alive in list holds");
    assert!(held_blas_weak.upgrade().is_some(), "rejected TLAS holds stay alive until GPU completion");
    drop(effects.holds);
    assert!(tlas_bad_weak.upgrade().is_none());
    assert!(held_blas_weak.upgrade().is_none());

    {
        let mut m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        m.remove(&blas_ok_dest);
        m.remove(&tlas_ok_dest);
    }
    POST_MAP.remove(post_ok_addr..post_ok_addr + 1);
    drop((stale_blas_ok, stale_blas_bad, stale_tlas_bad, new_blas_ok, new_blas_bad, new_tlas_ok, ended));
    drop(pb);
    drop(slots);
}

#[test]
fn rejected_item_one_of_three_retains_resources_counts_refusal_and_retries_next_batch() {
    let _gate = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let dests = [0x7_5000_0000u64, 0x7_5000_1000u64, 0x7_5000_2000u64];
    let s0 = structure(false, ALLOW_UPDATE, 1024, 4096, None, None);
    let s1 = structure(false, ALLOW_UPDATE, 1024, 4096, None, None);
    let s1_weak = Arc::downgrade(&s1);
    let s2 = structure(false, ALLOW_UPDATE, 1024, 4096, None, None);

    let mk_job = |dest: u64, s: Arc<Structure>| batch::PendingBuild {
        dest,
        top: false,
        count: 1,
        flags: s.flags,
        handle: s.owned.handle,
        src_handle: None,
        inputs: AccelStructInputs::BottomLevel { geometries: Vec::new() },
        scratch_va: 0x2000,
        post: None,
        posts: Vec::new(),
        structure: s,
    };

    let jobs = vec![
        mk_job(dests[0], s0.clone()),
        mk_job(dests[1], s1),
        mk_job(dests[2], s2.clone()),
    ];
    let mut accepted = vesuvite_gpu_abi::Accepted::none(3);
    accepted.accept(0);
    accepted.accept(2);

    let before = refusals();
    let mut ended = batch::Ended::default();
    let mut remake_titles = Vec::new();
    let effects = batch::apply_run_outcomes(&jobs, &accepted, &[], &mut ended, &mut remake_titles, |_| ());
    assert_eq!(effects.accepted_indices, vec![0, 2]);
    assert!(only_changed(&before, &refusals(), &[(Reason::BackendBuild, 1)]));

    {
        let m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        assert!(m.get(&dests[0]).is_some_and(|s| Arc::ptr_eq(s, &s0)));
        assert!(!m.contains_key(&dests[1]), "rejected item 1 must not publish into RT map");
        assert!(m.get(&dests[2]).is_some_and(|s| Arc::ptr_eq(s, &s2)));
    }

    drop(jobs);
    assert!(s1_weak.upgrade().is_some(), "BS-2: rejected item resources stay retained by the recording");
    drop(effects.holds);
    assert!(s1_weak.upgrade().is_none());

    let retry_s1 = structure(false, ALLOW_UPDATE, 1024, 4096, None, None);
    let retry_jobs = vec![mk_job(dests[1], retry_s1.clone())];
    let mut retry_accepted = vesuvite_gpu_abi::Accepted::none(1);
    retry_accepted.accept(0);
    let mut retry_ended = batch::Ended::default();
    let retry_effects = batch::apply_run_outcomes(&retry_jobs, &retry_accepted, &[], &mut retry_ended, &mut remake_titles, |_| ());
    assert_eq!(retry_effects.accepted_indices, vec![0]);
    {
        let mut m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        assert!(m.get(&dests[1]).is_some_and(|s| Arc::ptr_eq(s, &retry_s1)));
        for d in dests {
            m.remove(&d);
        }
    }
    drop((retry_effects.holds, retry_jobs, retry_ended, ended, s0, s2, retry_s1));
}

pub(super) fn batch_desc(dest: u64, top: bool, flags: u32, count: u32, descs: u64, layout: u32, post_count: u32, post_at: u64) -> [u8; 0x50] {
    let mut d = [0u8; 0x50];
    d[0..8].copy_from_slice(&dest.to_le_bytes());
    d[8..12].copy_from_slice(&u32::from(!top).to_le_bytes());
    d[12..16].copy_from_slice(&flags.to_le_bytes());
    d[16..20].copy_from_slice(&count.to_le_bytes());
    d[20..24].copy_from_slice(&layout.to_le_bytes());
    d[24..32].copy_from_slice(&descs.to_le_bytes());
    d[0x30..0x34].copy_from_slice(&post_count.to_le_bytes());
    d[0x38..0x40].copy_from_slice(&post_at.to_le_bytes());
    d
}

fn run_scanned_batch(entries: Vec<batch::BatchEntry>) -> (batch::Ended, Vec<Arc<Structure>>) {
    let keys: Vec<(u64, u64, bool)> = entries.iter().map(batch::BatchEntry::run_key).collect();
    let runs = runs::plan_build_runs(&keys);
    let mut iter = entries.into_iter();
    let mut ended = batch::Ended::default();
    let mut remake_titles = Vec::new();
    let mut published = Vec::new();
    for (run, _) in runs {
        let mut jobs = Vec::new();
        for entry in (&mut iter).take(run.len()) {
            match entry {
                batch::BatchEntry::Refuse { dest, reason, .. } => ended.refuse(dest, reason),
                batch::BatchEntry::Again { .. } => unreachable!("nothing was lost"),
                batch::BatchEntry::Build { dest, h, .. } => {
                    let s = structure(h.top, h.flags, 512, 512, None, None);
                    published.push(s.clone());
                    jobs.push(batch::PendingBuild {
                        dest,
                        top: h.top,
                        count: h.count,
                        flags: h.flags,
                        handle: s.owned.handle,
                        src_handle: None,
                        inputs: if h.top {
                            AccelStructInputs::TopLevel { num_instances: 0, instance_descs_va: 0 }
                        } else {
                            AccelStructInputs::BottomLevel { geometries: Vec::new() }
                        },
                        scratch_va: 0x2000,
                        post: None,
                        posts: Vec::new(),
                        structure: s,
                    });
                }
            }
        }
        if !jobs.is_empty() {
            let mut accepted = vesuvite_gpu_abi::Accepted::none(jobs.len());
            for i in 0..jobs.len() {
                accepted.accept(i);
            }
            let _ = batch::apply_run_outcomes(&jobs, &accepted, &[], &mut ended, &mut remake_titles, |_| ());
        }
    }
    (ended, published)
}

#[test]
fn scan_batch_entries_orders_header_and_post_refusals_with_builds() {
    let _gate = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let dest_x = 0x7_6000_0000u64;
    let dest_y = 0x7_6000_1000u64;

    // [valid BLAS for X, malformed header for X]: later refusal must invalidate earlier build.
    let stale_x = structure(false, 0, 256, 256, None, None);
    MAP.lock().unwrap_or_else(|e| e.into_inner()).insert(dest_x, stale_x.clone());
    let before = refusals();
    let mut raw_buf = Vec::new();
    raw_buf.extend_from_slice(&batch_desc(dest_x, false, 0, 0, 0, 0, 0, 0));
    raw_buf.extend_from_slice(&batch_desc(dest_x, false, 0, 0, 0, 99, 0, 0));
    let entries = batch::scan_batch_entries(raw_buf.as_ptr() as u64, 2, 0x50, false);
    assert!(MAP.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&dest_x), "scan must not refuse eagerly");
    assert!(only_changed(&before, &refusals(), &[]), "scan must not count header refusal before run order");
    assert_eq!(entries.len(), 2);
    let (_ended, _pub) = run_scanned_batch(entries);
    assert!(!MAP.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&dest_x), "later header refusal must invalidate X");
    assert!(only_changed(&before, &refusals(), &[(Reason::HeaderRefused, 1)]));

    // [malformed header for X, valid BLAS for X]: earlier refusal must not clobber later build.
    MAP.lock().unwrap_or_else(|e| e.into_inner()).insert(dest_x, stale_x.clone());
    let before = refusals();
    let mut raw_buf = Vec::new();
    raw_buf.extend_from_slice(&batch_desc(dest_x, false, 0, 0, 0, 99, 0, 0));
    raw_buf.extend_from_slice(&batch_desc(dest_x, false, 0, 0, 0, 0, 0, 0));
    let entries = batch::scan_batch_entries(raw_buf.as_ptr() as u64, 2, 0x50, false);
    let (_ended, published) = run_scanned_batch(entries);
    assert!(MAP.lock().unwrap_or_else(|e| e.into_inner()).get(&dest_x).is_some_and(|s| Arc::ptr_eq(s, &published[0])));
    assert!(only_changed(&before, &refusals(), &[(Reason::HeaderRefused, 1)]));
    MAP.lock().unwrap_or_else(|e| e.into_inner()).remove(&dest_x);

    // [valid BLAS for X, bad post_asks for X, valid TLAS for Y]: TLAS sees X invalidated before its run.
    let before = refusals();
    let mut raw_buf = Vec::new();
    raw_buf.extend_from_slice(&batch_desc(dest_x, false, 0, 0, 0, 0, 0, 0));
    raw_buf.extend_from_slice(&batch_desc(dest_x, false, 0, 0, 0, 0, MOST_POST_ASKS + 1, 0));
    raw_buf.extend_from_slice(&batch_desc(dest_y, true, 0, 0, 0, 0, 0, 0));
    let entries = batch::scan_batch_entries(raw_buf.as_ptr() as u64, 3, 0x50, false);
    let keys: Vec<(u64, u64, bool)> = entries.iter().map(batch::BatchEntry::run_key).collect();
    let runs = runs::plan_build_runs(&keys);
    assert_eq!(runs, vec![(0..1, runs::RunBarrier::None), (1..2, runs::RunBarrier::Conflict), (2..3, runs::RunBarrier::BlasToTlas)]);
    let (_ended, published) = run_scanned_batch(entries);
    {
        let mut m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!m.contains_key(&dest_x), "post_asks refusal must invalidate X before TLAS");
        assert!(m.get(&dest_y).is_some_and(|s| Arc::ptr_eq(s, &published[1])));
        m.remove(&dest_y);
    }
    assert!(only_changed(&before, &refusals(), &[(Reason::PostAsks, 1)]));

    // [valid TLAS for Y, malformed header for Y]: later header refusal must invalidate TLAS Y.
    let before = refusals();
    let mut raw_buf = Vec::new();
    raw_buf.extend_from_slice(&batch_desc(dest_y, true, 0, 0, 0, 0, 0, 0));
    raw_buf.extend_from_slice(&batch_desc(dest_y, true, 0, 0, 0, 99, 0, 0));
    let entries = batch::scan_batch_entries(raw_buf.as_ptr() as u64, 2, 0x50, false);
    let (_ended, _pub) = run_scanned_batch(entries);
    assert!(!MAP.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&dest_y));
    assert!(only_changed(&before, &refusals(), &[(Reason::HeaderRefused, 1)]));

    // [valid TLAS for Y, BLAS with bad post_asks for Y]: later BLAS refusal must still follow TLAS Y.
    let before = refusals();
    let mut raw_buf = Vec::new();
    raw_buf.extend_from_slice(&batch_desc(dest_y, true, 0, 0, 0, 0, 0, 0));
    raw_buf.extend_from_slice(&batch_desc(dest_y, false, 0, 0, 0, 0, MOST_POST_ASKS + 1, 0));
    let entries = batch::scan_batch_entries(raw_buf.as_ptr() as u64, 2, 0x50, false);
    let (_ended, _pub) = run_scanned_batch(entries);
    assert!(!MAP.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&dest_y));
    assert!(only_changed(&before, &refusals(), &[(Reason::PostAsks, 1)]));
}

#[test]
fn vulkan_full_build_downgrade_publishes_authoritative_size_and_clears_update_metadata() {
    let _gate = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let dest_no_own_post = 0x7_7000_0000u64;
    let dest_with_own_post = 0x7_7000_1000u64;
    let dest_true_update = 0x7_7000_2000u64;
    let own_post_addr = 0x7_7100_0000usize;

    let mut src_slots = vec![1024u64; 2];
    let src_pb = readback(&mut src_slots);
    let mut own_slots = vec![0u64; 1];
    let own_pb = readback(&mut own_slots);

    let src = structure(
        false,
        ALLOW_UPDATE | ALLOW_COMPACTION,
        4096,
        8192,
        None,
        Some((src_pb.clone(), 0)),
    );
    src.compacted.store(1024, Ordering::Release);

    let mk_update_job = |dest: u64, own_post: Option<(Arc<PostBuild>, u32)>, posts: Vec<u64>| {
        let (post, compacted) = Structure::carried(own_post.clone(), Some(&src));
        let candidate = Arc::new(Structure {
            owned: src.owned.clone(),
            gpu: src.gpu,
            top: false,
            flags: ALLOW_UPDATE | ALLOW_COMPACTION | PERFORM_UPDATE,
            size: src.size,
            cap: src.cap,
            range: None,
            post,
            compacted: AtomicU64::new(compacted),
            holds: Vec::new(),
            blas_sigs: None,
            made_from: None,
            recipe: None,
            life: Default::default(),
        });
        batch::PendingBuild {
            dest,
            top: false,
            count: 1,
            flags: candidate.flags,
            handle: candidate.owned.handle,
            src_handle: Some(src.owned.handle),
            inputs: AccelStructInputs::BottomLevel { geometries: Vec::new() },
            scratch_va: 0x2000,
            post: own_post,
            posts,
            structure: candidate,
        }
    };

    let jobs = vec![
        mk_update_job(dest_no_own_post, None, Vec::new()),
        mk_update_job(dest_with_own_post, Some((own_pb.clone(), 0)), vec![own_post_addr as u64]),
        mk_update_job(dest_true_update, None, Vec::new()),
    ];
    let mut accepted = vesuvite_gpu_abi::Accepted::none(3);
    accepted.accept(0);
    accepted.accept(1);
    accepted.accept(2);
    let outcomes = vec![
        Some(AccelBuildOutcome { size: 6144, is_update: false }),
        Some(AccelBuildOutcome { size: 7168, is_update: false }),
        Some(AccelBuildOutcome { size: 2048, is_update: true }),
    ];

    let mut ended = batch::Ended::default();
    let mut remake_titles = Vec::new();
    let effects = batch::apply_run_outcomes(&jobs, &accepted, &outcomes, &mut ended, &mut remake_titles, |_| ());
    assert_eq!(effects.accepted_indices, vec![0, 1, 2]);

    {
        let mut m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        let pub0 = m.remove(&dest_no_own_post).expect("downgraded build without own post must publish");
        assert_eq!(pub0.size, 6144);
        assert_eq!(pub0.flags & PERFORM_UPDATE, 0);
        assert_eq!(pub0.compacted.load(Ordering::Acquire), 0);
        assert!(pub0.post.is_none());
        assert_eq!(pub0.compacted_size(), None);
        assert_eq!(copy_size(&pub0, 1), (None, 6144));

        let pub1 = m.remove(&dest_with_own_post).expect("downgraded build with own post must publish");
        assert_eq!(pub1.size, 7168);
        assert_eq!(pub1.flags & PERFORM_UPDATE, 0);
        assert_eq!(pub1.compacted.load(Ordering::Acquire), 0);
        assert!(pub1.post.as_ref().is_some_and(|(p, slot)| Arc::ptr_eq(p, &own_pb) && *slot == 0));

        let pub2 = m.remove(&dest_true_update).expect("true update must publish");
        assert_eq!(pub2.size, 2048);
        assert_ne!(pub2.flags & PERFORM_UPDATE, 0);
        assert_eq!(pub2.compacted.load(Ordering::Acquire), 1024);
        assert!(pub2.post.as_ref().is_some_and(|(p, slot)| Arc::ptr_eq(p, &src_pb) && *slot == 0));
    }

    POST_MAP.remove(own_post_addr..own_post_addr + 1);
    drop((effects.holds, jobs, ended, src));
    drop((src_pb, own_pb, src_slots, own_slots));
}

fn prebuild_info(result: u64) -> vesuvite_gpu_abi::AccelStructPrebuildInfo {
    vesuvite_gpu_abi::AccelStructPrebuildInfo { result_data_max_size: result, scratch_data_size: 64, update_scratch_data_size: 32 }
}

#[test]
fn a_prebuild_answers_the_size_a_build_is_placed_by() {
    let cases = [(4224u64, 4352u64), (2944, 3072), (0, 256), (1, 256), (128, 256), (256, 256), (257, 512), (512, 512)];
    for (raw, aligned) in cases {
        let answered = prebuild_answer(&prebuild_info(raw)).expect("a size with an aligned size")[0];
        assert_eq!(answered, aligned, "raw {raw}");
        assert_eq!(Some(answered), build_need(None, raw), "raw {raw}: prebuild and build agree");
        assert_eq!(Some(answered), checked_aligned_as_size(raw));
        assert!(answered >= raw.max(256) && answered % 256 == 0, "raw {raw}");
        let none = || -> Option<(u64, u64)> { panic!("a block the prebuild sized holds the build") };
        assert_eq!(placement(Some((false, answered)), false, build_need(None, raw).unwrap(), none), Placed::Standing, "raw {raw}");
    }
}

#[test]
fn a_prebuild_that_answered_the_raw_size_would_have_been_refused_as_larger() {
    for raw in [4224u64, 2944] {
        assert_eq!(placement(Some((false, raw)), false, build_need(None, raw).unwrap(), || Some((0, raw))), Placed::Larger(raw), "raw {raw}");
    }
}

#[test]
fn the_sizing_helper_refuses_what_has_no_aligned_size_and_the_scratch_keeps_its_floor() {
    assert_eq!(checked_aligned_as_size(u64::MAX - 255), Some(u64::MAX - 255));
    assert_eq!(checked_aligned_as_size(0xFFFF_FFFF_FFFF_FF00), Some(0xFFFF_FFFF_FFFF_FF00));
    assert_eq!(checked_aligned_as_size(u64::MAX - 254), None);
    assert_eq!(checked_aligned_as_size(u64::MAX), None);
    assert_eq!(build_need(None, u64::MAX), None, "never a size below the request");
    assert_eq!(build_need(Some(4096), u64::MAX), Some(4096), "an update is sized by its source whatever the full build asks");
    assert_eq!(prebuild_answer(&prebuild_info(u64::MAX - 254)), None);
    assert_eq!(prebuild_answer(&prebuild_info(4224)), Some([4352, 256, 32]));
    assert_eq!(prebuild_answer(&prebuild_info(0)), Some([256, 64, 32]), "nothing to build keeps its scratch as asked");
}

#[test]
fn a_compaction_answer_with_no_aligned_size_is_no_compaction() {
    let s = structure(false, 0, 4096, 4096, None, None);
    s.compacted.store(u64::MAX - 254, Ordering::Release);
    assert_eq!(s.compacted_size(), None);
    s.compacted.store(1000, Ordering::Release);
    assert_eq!(s.compacted_size(), Some(1024));
}

#[test]
fn a_bulk_release_that_jumps_over_a_power_of_two_is_a_milestone() {
    assert!(crosses_power_of_two(0, 1), "landing on one");
    assert!(crosses_power_of_two(0, 3), "0 to 3 passes 1 and 2");
    assert!(crosses_power_of_two(3, 5), "3 to 5 passes 4");
    assert!(crosses_power_of_two(3, 4));
    assert!(crosses_power_of_two(5, 1000), "passing several at once");
    assert!(!crosses_power_of_two(4, 7), "between 4 and 8");
    assert!(!crosses_power_of_two(5, 5), "nothing ended");
    assert!(!crosses_power_of_two(0, 0));
    assert!(crosses_power_of_two(u64::MAX >> 1, u64::MAX));
}

#[test]
fn every_forget_cause_counts_the_levels_it_ended_apart() {
    let base = 0x7_0000_0000u64;
    let causes = [ForgetCause::ArenaFreed, ForgetCause::BlockFreed, ForgetCause::Unowned];
    let before: Vec<(u64, u64)> = causes.iter().map(|c| (c.total(false), c.total(true))).collect();
    let released = (ForgetCause::Released.total(false), ForgetCause::Released.total(true));
    {
        let mut m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        for (i, _) in causes.iter().enumerate() {
            let at = base + (i as u64) * 0x1_0000;
            m.insert(at, structure(false, 0, 256, 256, None, None));
            m.insert(at + 0x100, structure(false, 0, 256, 256, None, None));
            m.insert(at + 0x200, structure(true, 0, 256, 256, None, None));
        }
    }
    for (i, cause) in causes.iter().enumerate() {
        forget_for(*cause, base + (i as u64) * 0x1_0000, 0x1000);
    }
    for (i, cause) in causes.iter().enumerate() {
        assert_eq!((cause.total(false) - before[i].0, cause.total(true) - before[i].1), (2, 1), "{cause:?}");
    }
    assert_eq!((ForgetCause::Released.total(false), ForgetCause::Released.total(true)), released, "another cause's count is untouched");
    forget_for(ForgetCause::Unowned, base, 1);
    assert_eq!(ForgetCause::Unowned.total(false) - before[2].0, 2, "a range with no structure counts nothing");
    forget(base + 0x9_0000, 0x1000);
    assert_eq!(ForgetCause::Released.total(false), released.0, "a released range with no structure counts nothing either");
}

fn standing_blas(at: &[u64], size: u64) -> BTreeMap<u64, Arc<Structure>> {
    at.iter().map(|&a| (a, structure(false, 0, size, size, None, None))).collect()
}

#[test]
fn the_census_names_why_an_instance_has_no_bottom_level() {
    let mut standing = standing_blas(&[0x10_0000, 0x20_0000], 4096);
    standing.insert(0x30_0000, structure(true, 0, 4096, 4096, None, None));
    let mut census = Census::new();
    census.end(0x40_0000, Ended::Larger);
    census.end(0x50_0000, Ended::Forgot(ForgetCause::Released));
    census.end(0x60_0000, Ended::Refused(Reason::Scratch));
    assert_eq!(census.classify(&standing, 0x10_0000), None);
    assert_eq!(census.classify(&standing, 0x30_0000), Some(Miss::Top));
    assert_eq!(census.classify(&standing, 0x40_0000), Some(Miss::Ended(Ended::Larger)));
    assert_eq!(census.classify(&standing, 0x50_0000), Some(Miss::Ended(Ended::Forgot(ForgetCause::Released))));
    assert_eq!(census.classify(&standing, 0x60_0000), Some(Miss::Ended(Ended::Refused(Reason::Scratch))));
    assert_eq!(census.classify(&standing, 0x10_0100), Some(Miss::Interior));
    assert_eq!(census.classify(&standing, 0x10_1000), Some(Miss::Unknown), "one past its bytes");
    assert_eq!(census.classify(&standing, 0x70_0000), Some(Miss::Unknown));
    census.end(0x10_0000, Ended::Larger);
    assert_eq!(census.classify(&standing, 0x10_0000), None, "a standing structure is a hit whatever ended before it");
}

#[test]
fn the_census_tallies_misses_by_kind_and_address() {
    let standing = standing_blas(&[0x10_0000], 4096);
    let mut census = Census::new();
    census.end(0x40_0000, Ended::Larger);
    let mut t = Tally::default();
    census.tally(&standing, [0x10_0000, 0x40_0000, 0x40_0000, 0x40_0000, 0x70_0000, 0, 0x10_0000], &mut t);
    assert_eq!(t.instances, 7);
    assert_eq!(t.empty, 1);
    assert_eq!(t.misses(), 4, "an empty instance is skipped by the GPU lookup, not a miss");
    assert_eq!(t.kinds.get("Ended(Larger)"), Some(&3));
    assert_eq!(t.kinds.get("Unknown"), Some(&1));
    assert_eq!(t.kinds.len(), 2);
    assert_eq!(t.worst_said().split(' ').next(), Some("0x400000:3:Ended(Larger)"), "the most named address first");
    let mut hits = Tally::default();
    census.tally(&standing, [0x10_0000; 3], &mut hits);
    assert_eq!((hits.misses(), hits.empty, hits.instances), (0, 0, 3));
}

#[test]
fn empty_instances_are_counted_apart_and_never_as_misses() {
    let standing = standing_blas(&[0x10_0000], 4096);
    let census = Census::new();
    let mut t = Tally::default();
    census.tally(&standing, [0u64; 5], &mut t);
    assert_eq!((t.instances, t.empty, t.misses()), (5, 5, 0));
    assert!(t.worst.is_empty() && t.kinds.is_empty());
    census.tally(&standing, [0, 0x70_0000], &mut t);
    assert_eq!((t.instances, t.empty, t.misses()), (7, 6, 1), "tallies add up across chunks");
}

#[test]
fn the_tally_keeps_a_bounded_set_of_missed_addresses() {
    let standing = standing_blas(&[], 4096);
    let census = Census::new();
    let over = 10u64;
    let mut t = Tally::default();
    census.tally(&standing, (0..CENSUS_WORST_TRACKED as u64 + over).map(|i| 0x100_0000 + i * 256), &mut t);
    assert_eq!(t.worst.len(), CENSUS_WORST_TRACKED);
    assert_eq!(t.worst_dropped, over);
    assert_eq!(t.misses(), CENSUS_WORST_TRACKED as u64 + over, "the kinds still count every miss");
    census.tally(&standing, [0x100_0000], &mut t);
    assert_eq!(t.worst.get(&0x100_0000).map(|w| w.0), Some(2), "a tracked address keeps counting");
    assert_eq!(t.worst_dropped, over);
}

#[test]
fn the_census_keeps_a_bounded_set_of_ended_addresses() {
    let mut census = Census::new();
    for i in 0..CENSUS_ENDED_MAX as u64 {
        census.end(0x1000 + i * 256, Ended::Unplaced);
    }
    assert_eq!((census.ended.len(), census.ended_overflow), (CENSUS_ENDED_MAX, 0));
    census.end(0x1000, Ended::Larger);
    assert_eq!((census.ended.len(), census.ended_overflow), (CENSUS_ENDED_MAX, 0), "a known address is updated in place");
    assert_eq!(census.ended.get(&0x1000), Some(&Ended::Larger));
    census.end(0xFFFF_0000, Ended::Unplaced);
    assert_eq!((census.ended.len(), census.ended_overflow), (CENSUS_ENDED_MAX, 1), "a new one past the bound is counted, not kept");
}

#[test]
fn the_instances_addresses_are_streamed_from_each_descriptor_in_bounded_chunks() {
    let count = CENSUS_CHUNK as usize * 2 + 3;
    let mut raw = vec![0u8; count * INSTANCE_BYTES as usize];
    for i in 0..count {
        let at = i * INSTANCE_BYTES as usize + INSTANCE_AS_AT;
        raw[at..at + 8].copy_from_slice(&(0x1000_0000u64 + i as u64 * 256).to_le_bytes());
    }
    let h = Header { top: true, flags: 0, count: count as u32, descs: raw.as_ptr() as u64 };
    let mut lens = Vec::new();
    let mut all = Vec::new();
    assert!(read_instance_chunks(&h, |chunk| {
        lens.push(chunk.len());
        all.extend_from_slice(chunk);
    }));
    assert_eq!(lens, [CENSUS_CHUNK as usize, CENSUS_CHUNK as usize, 3], "no chunk is larger than the bound");
    assert_eq!(all.len(), count);
    assert_eq!((all[0], all[CENSUS_CHUNK as usize - 1], all[CENSUS_CHUNK as usize], all[count - 1]), (0x1000_0000, 0x1000_0000 + (CENSUS_CHUNK - 1) * 256, 0x1000_0000 + CENSUS_CHUNK * 256, 0x1000_0000 + (count as u64 - 1) * 256));
    let mut called = false;
    assert!(!read_instance_chunks(&Header { top: true, flags: 0, count: 2, descs: 0 }, |_| called = true), "unreadable memory is reported");
    assert!(!called, "and names nothing");
}

#[test]
fn the_census_is_off_without_its_variable_and_records_nothing() {
    if census_on() {
        return;
    }
    census_ended(0xDEAD_0000, Ended::Larger);
    assert!(!CENSUS.lock().unwrap_or_else(|e| e.into_inner()).ended.contains_key(&0xDEAD_0000));
    let (scans, instances) = {
        let c = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        (c.scans, c.instances)
    };
    census_instances(&Header { top: true, flags: 0, count: 1, descs: 0 });
    let c = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!((c.scans, c.instances), (scans, instances));
}

const IDENTITY_3X4: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

fn instance_desc(transform: [f32; 12], mask: u8, flags: u8, blas_addr: u64) -> [u8; 64] {
    let mut raw = [0u8; 64];
    for (i, val) in transform.iter().enumerate() {
        raw[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }
    raw[INSTANCE_MASK_AT] = mask;
    raw[INSTANCE_FLAGS_AT] = flags;
    raw[INSTANCE_AS_AT..INSTANCE_AS_AT + 8].copy_from_slice(&blas_addr.to_le_bytes());
    raw
}

fn synthetic_blas_table(snap: BlasSnapshot) -> BlasTable {
    BlasTable {
        generation: snap.generation,
        entries: snap.rows.len() as u32,
        _tbl_buf: None,
        _cpy_buf: None,
        tbl_va: 0x8000_0000 + snap.generation * 0x1000,
        cpy_va: 0x8100_0000 + snap.generation * 0x1000,
        holds: snap.holds,
        title_blas_addrs: snap.title_blas_addrs,
    }
}

#[test]
fn parity_tlas_disabled_clean_and_violations() {
    use vesuvite_gpu_abi::parity::{ParityGate, RowStatus, TestSink};

    let disabled_gate = ParityGate::with_env("VSV_PARITY_TLAS_DISABLED_UNIT_TEST");
    let disabled_sink = TestSink::new();
    disabled_gate.run_if_enabled(
        || panic!("register_local must not run when disabled"),
        || {
            validate_tlas_instances(&[], &[], &disabled_sink);
            panic!("TLAS parity closure must not run when disabled");
        },
    );
    assert_eq!((disabled_sink.witness(Validator::Tlas), disabled_sink.fault_count(Validator::Tlas)), (0, 0));
    assert_eq!(disabled_sink.incomplete_count(Validator::Tlas), 0);

    let blas_addrs = [0x10_0000u64, 0x20_0000];
    let clean_sink = TestSink::new();
    let clean_records = [
        TlasInstanceObservation::CpuObserved(instance_desc(IDENTITY_3X4, 0xFF, 0x05, 0x10_0000)),
        TlasInstanceObservation::CpuObserved(instance_desc(IDENTITY_3X4, 0x01, 0x0A, 0x20_0000)),
        TlasInstanceObservation::CpuObserved([0u8; 64]),
    ];
    validate_tlas_instances(&clean_records, &blas_addrs, &clean_sink);
    assert_eq!(clean_sink.witness(Validator::Tlas), 3);
    assert_eq!(clean_sink.fault_count(Validator::Tlas), 0);
    assert_eq!(clean_sink.incomplete_count(Validator::Tlas), 0);
    assert_eq!(clean_sink.report().row(Validator::Tlas).unwrap().status, RowStatus::Clean);

    let empty_sink = TestSink::new();
    validate_tlas_instances(
        &[
            TlasInstanceObservation::CpuObserved(instance_desc(IDENTITY_3X4, 0, 0, 0)),
            TlasInstanceObservation::CpuObserved(instance_desc(IDENTITY_3X4, 0xFF, 0, 0)),
        ],
        &[],
        &empty_sink,
    );
    assert_eq!(empty_sink.witness(Validator::Tlas), 2);
    assert_eq!(empty_sink.fault_count(Validator::Tlas), 0);

    let mut nan_tf = IDENTITY_3X4;
    nan_tf[5] = f32::NAN;
    let nan_sink = TestSink::new();
    validate_tlas_instances(&[TlasInstanceObservation::CpuObserved(instance_desc(nan_tf, 0xFF, 0, 0x10_0000))], &blas_addrs, &nan_sink);
    assert_eq!(nan_sink.witness(Validator::Tlas), 1);
    let nan_faults = nan_sink.faults(Validator::Tlas);
    assert_eq!(nan_faults.len(), 1);
    assert_eq!(nan_faults[0].0, "tlas_non_finite_transform");
    assert!(nan_faults[0].1.contains("source=cpu_observed") && nan_faults[0].1.contains("entry=5") && nan_faults[0].1.contains("blas=0x100000"));

    let mut inf_tf = IDENTITY_3X4;
    inf_tf[11] = f32::INFINITY;
    let mut neg_inf_tf = IDENTITY_3X4;
    neg_inf_tf[0] = f32::NEG_INFINITY;
    let inf_sink = TestSink::new();
    validate_tlas_instances(
        &[
            TlasInstanceObservation::CpuObserved(instance_desc(inf_tf, 0xFF, 0, 0x10_0000)),
            TlasInstanceObservation::CpuObserved(instance_desc(neg_inf_tf, 0xFF, 0, 0x20_0000)),
        ],
        &blas_addrs,
        &inf_sink,
    );
    assert_eq!(inf_sink.witness(Validator::Tlas), 2);
    let inf_faults = inf_sink.faults(Validator::Tlas);
    assert_eq!(inf_faults.len(), 2);
    assert_eq!(inf_faults[0].0, "tlas_non_finite_transform");
    assert!(inf_faults[0].1.contains("source=cpu_observed") && inf_faults[0].1.contains("entry=11"));
    assert_eq!(inf_faults[1].0, "tlas_non_finite_transform");
    assert!(inf_faults[1].1.contains("source=cpu_observed") && inf_faults[1].1.contains("entry=0"));

    let mask_sink = TestSink::new();
    validate_tlas_instances(&[TlasInstanceObservation::CpuObserved(instance_desc(IDENTITY_3X4, 0, 0, 0x10_0000))], &blas_addrs, &mask_sink);
    assert_eq!(mask_sink.witness(Validator::Tlas), 1);
    let mask_faults = mask_sink.faults(Validator::Tlas);
    assert_eq!(mask_faults.len(), 1);
    assert_eq!(mask_faults[0].0, "tlas_zero_instance_mask");
    assert!(mask_faults[0].1.contains("source=cpu_observed") && mask_faults[0].1.contains("mask=0") && mask_faults[0].1.contains("blas=0x100000"));

    let unknown_flags_sink = TestSink::new();
    validate_tlas_instances(&[TlasInstanceObservation::CpuObserved(instance_desc(IDENTITY_3X4, 0xFF, 0x11, 0x10_0000))], &blas_addrs, &unknown_flags_sink);
    assert_eq!(unknown_flags_sink.witness(Validator::Tlas), 1);
    let uf = unknown_flags_sink.faults(Validator::Tlas);
    assert_eq!(uf.len(), 1);
    assert_eq!(uf[0].0, "tlas_unknown_flags");
    assert!(uf[0].1.contains("source=cpu_observed") && uf[0].1.contains("flags=0x11") && uf[0].1.contains("unknown=0x10"));

    let conflict_sink = TestSink::new();
    validate_tlas_instances(&[TlasInstanceObservation::CpuObserved(instance_desc(IDENTITY_3X4, 0xFF, 0x0C, 0x10_0000))], &blas_addrs, &conflict_sink);
    assert_eq!(conflict_sink.witness(Validator::Tlas), 1);
    let cf = conflict_sink.faults(Validator::Tlas);
    assert_eq!(cf.len(), 1);
    assert_eq!(cf[0].0, "tlas_conflicting_force_flags");
    assert!(cf[0].1.contains("source=cpu_observed") && cf[0].1.contains("flags=0xc"));

    let missing_sink = TestSink::new();
    validate_tlas_instances(&[TlasInstanceObservation::CpuObserved(instance_desc(IDENTITY_3X4, 0xFF, 0, 0x99_0000))], &blas_addrs, &missing_sink);
    assert_eq!(missing_sink.witness(Validator::Tlas), 1);
    let mf = missing_sink.faults(Validator::Tlas);
    assert_eq!(mf.len(), 1);
    assert_eq!(mf[0].0, "tlas_unbuilt_or_missing_blas");
    assert!(mf[0].1.contains("source=cpu_observed") && mf[0].1.contains("blas=0x990000"));

    let said = Mutex::new(BTreeMap::new());
    let bind_sink = TestSink::new();
    hooks::record_tlas_bind_parity(Some(0x30_0000), "deadbeef", 0, None, &said, &bind_sink);
    assert_eq!((bind_sink.witness(Validator::Tlas), bind_sink.fault_count(Validator::Tlas)), (1, 0));
    hooks::record_tlas_bind_parity(None, "shader_a", 2, Some(EmptyBind::NoTitle), &said, &bind_sink);
    hooks::record_tlas_bind_parity(None, "shader_a", 2, Some(EmptyBind::NoTitle), &said, &bind_sink);
    hooks::record_tlas_bind_parity(Some(0xdead_1000), "shader_a", 3, Some(EmptyBind::Unbuilt), &said, &bind_sink);
    hooks::record_tlas_bind_parity(Some(0xbeef_2000), "shader_b", 1, Some(EmptyBind::NotTop), &said, &bind_sink);
    assert_eq!(bind_sink.witness(Validator::Tlas), 5);
    let bf = bind_sink.faults(Validator::Tlas);
    assert_eq!(bf.len(), 4);
    assert_eq!(bf[0].0, "tlas_empty_bind");
    assert!(bf[0].1.contains("shader=shader_a") && bf[0].1.contains("view=2") && bf[0].1.contains("title=none") && bf[0].1.contains("reason=NoTitle"));
    assert_eq!(bf[1], bf[0]);
    assert_eq!(bf[2].0, "tlas_empty_bind");
    assert!(bf[2].1.contains("shader=shader_a") && bf[2].1.contains("view=3") && bf[2].1.contains("title=0xdead1000") && bf[2].1.contains("reason=Unbuilt"));
    assert_eq!(bf[3].0, "tlas_empty_bind");
    assert!(bf[3].1.contains("shader=shader_b") && bf[3].1.contains("view=1") && bf[3].1.contains("title=0xbeef2000") && bf[3].1.contains("reason=NotTop"));
    assert!(!hooks::first_empty_bind(&said, "shader_a", 2, EmptyBind::NoTitle));
    assert!(hooks::first_empty_bind(&said, "shader_a", 2, EmptyBind::Unbuilt));

    let unreadable_sink = TestSink::new();
    validate_tlas_instances(&[TlasInstanceObservation::Unreadable], &blas_addrs, &unreadable_sink);
    assert_eq!((unreadable_sink.witness(Validator::Tlas), unreadable_sink.fault_count(Validator::Tlas)), (0, 0));
    let ui = unreadable_sink.incompletes(Validator::Tlas);
    assert_eq!(ui.len(), 1);
    assert_eq!(ui[0].0, IncompleteReason::UnreadableInput);
    assert_eq!(unreadable_sink.report().row(Validator::Tlas).unwrap().status, RowStatus::Incomplete);

    let gpu_sink = TestSink::new();
    validate_tlas_instances(&[TlasInstanceObservation::GpuProduced], &blas_addrs, &gpu_sink);
    assert_eq!((gpu_sink.witness(Validator::Tlas), gpu_sink.fault_count(Validator::Tlas)), (0, 0));
    let gi = gpu_sink.incompletes(Validator::Tlas);
    assert_eq!(gi.len(), 1);
    assert_eq!(gi[0].0, IncompleteReason::GpuProducedInput);
    assert_eq!(gpu_sink.report().row(Validator::Tlas).unwrap().status, RowStatus::Incomplete);

    let mut backing = vec![0u8; 64];
    let shadow = Arc::new(crate::shadow::Shadow::mapped_for_test(
        BufferId::from_parts(0x4444, 1),
        backing.as_mut_ptr(),
        0x50_0000,
        64,
    ));
    assert!(!shadow_gpu_produced(&shadow));
    shadow.mark_pending_unwatched_for_test(0x50_0000, 64, 1);
    assert!(shadow_gpu_produced(&shadow));
    let at_title = Arc::new(crate::shadow::Shadow::fixed(BufferId::from_parts(0x4445, 1), 0x60_0000, 0x60_0000, 1 << 16));
    assert!(!shadow_gpu_produced(&at_title), "the title's own memory holds the CPU's bytes until a program writes them");
    at_title.gpu_writes(&HostList::new(vesuvite_gpu_abi::CmdListHandle::from_parts(0x4445, 1)), 0x60_0000, 64);
    assert!(shadow_gpu_produced(&at_title));

    let raw_inst = instance_desc(IDENTITY_3X4, 0xFF, 0, 0x10_0000);
    let table_with_addrs = synthetic_blas_table(BlasSnapshot {
        generation: 1,
        rows: vec![(0x10_0000, 0x7000_1000, u32::MAX)],
        holds: Vec::new(),
        title_blas_addrs: Some(vec![0x10_0000]),
    });
    let build_sink = TestSink::new();
    validate_tlas_build_instances_with(
        false,
        &Header { top: true, flags: 0, count: 1, descs: raw_inst.as_ptr() as u64 },
        &table_with_addrs,
        &build_sink,
    );
    assert_eq!((build_sink.witness(Validator::Tlas), build_sink.fault_count(Validator::Tlas), build_sink.incomplete_count(Validator::Tlas)), (1, 0, 0));
    let unreadable_build_sink = TestSink::new();
    validate_tlas_build_instances_with(
        false,
        &Header { top: true, flags: 0, count: 1, descs: 0 },
        &table_with_addrs,
        &unreadable_build_sink,
    );
    assert_eq!(unreadable_build_sink.incompletes(Validator::Tlas)[0].0, IncompleteReason::UnreadableInput);
    let gpu_build_sink = TestSink::new();
    validate_tlas_build_instances_with(
        true,
        &Header { top: true, flags: 0, count: 1, descs: raw_inst.as_ptr() as u64 },
        &table_with_addrs,
        &gpu_build_sink,
    );
    assert_eq!(gpu_build_sink.incompletes(Validator::Tlas)[0].0, IncompleteReason::GpuProducedInput);
}

#[test]
fn parity_blas_snapshot_reused_across_rebuild() {
    use vesuvite_gpu_abi::parity::TestSink;

    let map = Mutex::new(BTreeMap::new());
    let generation = AtomicU64::new(1);
    let table = Mutex::new(None);
    let store = BlasStoreRef { map: &map, generation: &generation, table: &table };

    let blas1 = structure(false, 0, 256, 256, None, None);
    let blas2 = structure(false, 0, 512, 512, None, None);
    let tlas0 = structure(true, 0, 256, 256, None, None);
    let blas1_weak = Arc::downgrade(&blas1);
    let blas2_weak = Arc::downgrade(&blas2);
    store.insert(0x2000, blas2.clone());
    store.insert(0x1000, blas1.clone());
    store.insert(0x3000, tlas0);

    let off_snap = store.capture(false);
    assert!(off_snap.title_blas_addrs.is_none());
    drop(off_snap);

    let snap_a = store.get_or_build(true, |snap| Some(synthetic_blas_table(snap))).expect("snapshot A");
    let snap_a_hit = store.get_or_build(true, |_| panic!("cache hit must return original immutable Arc")).expect("cache hit");
    assert!(Arc::ptr_eq(&snap_a, &snap_a_hit));
    assert_eq!(snap_a.title_blas_addrs.as_deref(), Some([0x1000u64, 0x2000].as_slice()));
    assert_eq!(snap_a.holds.len(), 2);
    assert!(Arc::ptr_eq(&snap_a.holds[0], &blas1));
    assert!(Arc::ptr_eq(&snap_a.holds[1], &blas2));

    let stale_capture = store.capture(true);
    assert_eq!(stale_capture.generation, snap_a.generation);
    let stale_candidate = Arc::new(synthetic_blas_table(stale_capture));

    let blas1_rebuilt = structure(false, 0, 256, 256, None, None);
    let tlas_replacing_blas2 = structure(true, 0, 512, 512, None, None);
    let blas3 = structure(false, 0, 1024, 1024, None, None);
    let gen_before_blas_replace = generation.load(Ordering::Acquire);
    let old1 = store.insert(0x1000, blas1_rebuilt.clone());
    assert!(old1.as_ref().is_some_and(|s| Arc::ptr_eq(s, &blas1)));
    assert!(generation.load(Ordering::Acquire) > gen_before_blas_replace);
    assert!(store.cached(true).is_none());

    let gen_before_blas_to_tlas = generation.load(Ordering::Acquire);
    let old2 = store.insert(0x2000, tlas_replacing_blas2);
    assert!(old2.as_ref().is_some_and(|s| Arc::ptr_eq(s, &blas2)));
    assert!(generation.load(Ordering::Acquire) > gen_before_blas_to_tlas);
    store.insert(0x4000, blas3.clone());
    drop((old1, old2, blas1, blas2));

    let snap_b = store.get_or_build(true, |snap| Some(synthetic_blas_table(snap))).expect("snapshot B");
    assert!(snap_b.generation > snap_a.generation);
    assert_eq!(snap_b.title_blas_addrs.as_deref(), Some([0x1000u64, 0x4000].as_slice()));
    assert_eq!(snap_b.holds.len(), 2);
    assert!(Arc::ptr_eq(&snap_b.holds[0], &blas1_rebuilt));
    assert!(Arc::ptr_eq(&snap_b.holds[1], &blas3));

    assert_eq!(snap_a.title_blas_addrs.as_deref(), Some([0x1000u64, 0x2000].as_slice()));
    assert!(blas1_weak.upgrade().is_some_and(|s| Arc::ptr_eq(&snap_a.holds[0], &s)));
    assert!(blas2_weak.upgrade().is_some_and(|s| Arc::ptr_eq(&snap_a.holds[1], &s)));

    let stale_returned = store.publish(stale_candidate.clone(), true);
    assert!(Arc::ptr_eq(&stale_returned, &stale_candidate));
    let still_b = store.cached(true).expect("stale builder must not overwrite published snapshot B");
    assert!(Arc::ptr_eq(&still_b, &snap_b));
    assert_eq!(still_b.generation, snap_b.generation);
    assert_eq!(still_b.title_blas_addrs.as_deref(), Some([0x1000u64, 0x4000].as_slice()));

    let inst_referencing_old_blas2 = [TlasInstanceObservation::CpuObserved(instance_desc(IDENTITY_3X4, 0xFF, 0, 0x2000))];
    let sink_a = TestSink::new();
    validate_tlas_instances(&inst_referencing_old_blas2, snap_a.title_blas_addrs.as_deref().unwrap(), &sink_a);
    assert_eq!((sink_a.witness(Validator::Tlas), sink_a.fault_count(Validator::Tlas)), (1, 0));
    let sink_b = TestSink::new();
    validate_tlas_instances(&inst_referencing_old_blas2, snap_b.title_blas_addrs.as_deref().unwrap(), &sink_b);
    assert_eq!((sink_b.witness(Validator::Tlas), sink_b.fault_count(Validator::Tlas)), (1, 1));
    assert_eq!(sink_b.faults(Validator::Tlas)[0].0, "tlas_unbuilt_or_missing_blas");

    let gen_before_tlas_only = generation.load(Ordering::Acquire);
    store.insert(0x5000, structure(true, 0, 256, 256, None, None));
    assert_eq!(generation.load(Ordering::Acquire), gen_before_tlas_only);
    assert!(store.cached(true).is_some_and(|c| Arc::ptr_eq(&c, &snap_b)));
    assert!(store.remove(0x5000).is_some_and(|s| s.top));
    assert_eq!(generation.load(Ordering::Acquire), gen_before_tlas_only);
    assert!(store.cached(true).is_some_and(|c| Arc::ptr_eq(&c, &snap_b)));

    assert!(store.remove(0x1000).is_some_and(|s| !s.top));
    assert!(generation.load(Ordering::Acquire) > gen_before_tlas_only);
    assert!(store.cached(true).is_none());

    let snap_c = store.get_or_build(true, |snap| Some(synthetic_blas_table(snap))).expect("snapshot C");
    assert_eq!(snap_c.title_blas_addrs.as_deref(), Some([0x4000u64].as_slice()));
    let gen_before_range = generation.load(Ordering::Acquire);
    let removed = store.remove_range(0x4000, 0x4100);
    assert_eq!(removed.len(), 1);
    assert!(generation.load(Ordering::Acquire) > gen_before_range);
    assert!(store.cached(true).is_none());

    drop((snap_a, snap_a_hit, stale_candidate, stale_returned));
    assert!(blas1_weak.upgrade().is_none());
    assert!(blas2_weak.upgrade().is_none());
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum RtMockOp {
    DecodePositions { vertices: u32, stride: u32, header_va: u64, src_va: u64, dst_va: u64 },
    DecodeIndices { triangles: u32, swap: bool, bias: u32, src_va: u64, dst_va: u64 },
    BuildInstances { count: u32, array_va: u64 },
    CopyTriangles { geometry: u32, triangles: u32, out_va: u64 },
    CopyAccel { dst: AccelStructHandle, src: AccelStructHandle, mode: AccelStructCopyMode },
    CopyPool { dst_offset: u32, src_offset: u32, dwords: u32, pool_va: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BufferAllocRec {
    kind: MemoryKind,
    pool: MemoryPool,
    size: u64,
    accel: bool,
}

pub(super) struct MockRtBackend {
    /// What a full build takes, and whether no structure can be made.
    pub(super) build_size: AtomicU64,
    pub(super) no_structures: std::sync::atomic::AtomicBool,
    caps: vesuvite_gpu_abi::DeviceCapabilities,
    next_id: AtomicU64,
    allocs: Mutex<Vec<BufferAllocRec>>,
    ops: Mutex<Vec<RtMockOp>>,
    mapped: Mutex<BTreeMap<BufferId, Vec<u8>>>,
}

impl MockRtBackend {
    pub(super) fn new(caps: vesuvite_gpu_abi::DeviceCapabilities) -> Self {
        Self {
            build_size: AtomicU64::new(256),
            no_structures: Default::default(),
            caps,
            next_id: AtomicU64::new(1),
            allocs: Mutex::new(Vec::new()),
            ops: Mutex::new(Vec::new()),
            mapped: Mutex::new(BTreeMap::new()),
        }
    }

    fn take_ops(&self) -> Vec<RtMockOp> {
        std::mem::take(&mut *self.ops.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn allocs(&self) -> Vec<BufferAllocRec> {
        self.allocs.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl vesuvite_gpu_abi::HostBackend for MockRtBackend {
    fn capabilities(&self) -> vesuvite_gpu_abi::DeviceCapabilities { self.caps }
    fn format_supports_rt_uav(&self, _format: DxgiFormat) -> bool { false }
    fn format_supports_typed_uav_load(&self, _format: DxgiFormat) -> bool { false }
    fn video_memory_info(&self) -> Option<vesuvite_gpu_abi::VideoMemoryInfo> { None }
    fn device_removed_reason(&self) -> Option<String> { None }
    fn set_buffer_debug_name(&self, _buffer: BufferId, _name: &str) {}
    fn set_image_debug_name(&self, _image: vesuvite_gpu_abi::ImageId, _name: &str) {}
    fn set_pipeline_debug_name(&self, _pipeline: vesuvite_gpu_abi::PipelineId, _name: &str) {}
    fn flush_debug_messages(&self) {}
    fn wait_idle(&self) {}
    fn create_heap(&self, _kind: MemoryKind, _pool: MemoryPool, _size: u64, _allow_textures: bool) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::HeapId> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn destroy_heap(&self, _heap: vesuvite_gpu_abi::HeapId) {}
    fn create_buffer(&self, kind: MemoryKind, pool: MemoryPool, size: u64, _uav: bool, accel: bool) -> vesuvite_gpu_abi::BackendResult<BufferId> {
        let id = BufferId::from_parts(self.next_id.fetch_add(1, Ordering::Relaxed) as u32, 1);
        self.allocs.lock().unwrap_or_else(|e| e.into_inner()).push(BufferAllocRec { kind, pool, size, accel });
        if matches!(kind, MemoryKind::Shared | MemoryKind::Upload | MemoryKind::ReadBack | MemoryKind::CardMapped) {
            self.mapped.lock().unwrap_or_else(|e| e.into_inner()).insert(id, vec![0u8; size.min(64 << 10) as usize]);
        }
        Ok(id)
    }
    fn create_placed_buffer(&self, _heap: vesuvite_gpu_abi::HeapId, _offset: u64, _size: u64, _uav: bool) -> vesuvite_gpu_abi::BackendResult<BufferId> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn create_reserved_buffer(&self, _size: u64, _initial_state: u32) -> vesuvite_gpu_abi::BackendResult<BufferId> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn destroy_buffer(&self, buffer: BufferId) {
        self.mapped.lock().unwrap_or_else(|e| e.into_inner()).remove(&buffer);
    }
    fn buffer_gpu_address(&self, buffer: BufferId) -> u64 {
        0x1_0000_0000u64 + u64::from(buffer.index()) * 0x10_0000
    }
    fn buffer_mapped_ptr(&self, buffer: BufferId) -> Option<*mut u8> {
        self.mapped.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&buffer).map(|v| v.as_mut_ptr())
    }
    fn buffer_desc(&self, _buffer: BufferId) -> vesuvite_gpu_abi::ResourceDesc { vesuvite_gpu_abi::ResourceDesc::default() }
    fn queue_bind_sparse(&self, _queue: QueueKind, _ops: &[vesuvite_gpu_abi::SparseBindOp], _wait_fence: Option<(vesuvite_gpu_abi::FenceHandle, u64)>, _signal_fence: Option<(vesuvite_gpu_abi::FenceHandle, u64)>) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn create_image(&self, _pool: MemoryPool, _desc: &vesuvite_gpu_abi::ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<vesuvite_gpu_abi::ClearValue>) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::ImageId> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn create_placed_image(&self, _heap: vesuvite_gpu_abi::HeapId, _offset: u64, _desc: &vesuvite_gpu_abi::ResourceDesc, _initial_layout: u32, _castable_formats: &[DxgiFormat], _clear_value: Option<vesuvite_gpu_abi::ClearValue>) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::ImageId> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn alloc_streamed_image(&self, _desc: &vesuvite_gpu_abi::ResourceDesc, _initial_state: u32, _may_grow: bool) -> vesuvite_gpu_abi::BackendResult<(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::StreamedAllocInfo)> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn streamed_allocator_stats(&self) -> Option<vesuvite_gpu_abi::StreamedStats> { None }
    fn destroy_image(&self, _image: vesuvite_gpu_abi::ImageId) {}
    fn image_desc(&self, _image: vesuvite_gpu_abi::ImageId) -> vesuvite_gpu_abi::ResourceDesc { vesuvite_gpu_abi::ResourceDesc::default() }
    fn resource_allocation_info(&self, _desc: &vesuvite_gpu_abi::ResourceDesc) -> (u64, u64) { (0, 0) }
    fn alias_requirements(&self, _desc: &vesuvite_gpu_abi::ResourceDesc, _castable_formats: &[DxgiFormat]) -> Option<(u64, u64, u32)> { None }
    fn copyable_footprints(&self, _desc: &vesuvite_gpu_abi::ResourceDesc, _first_sub: u32, _num_subs: u32, _base_offset: u64, _out: &mut [vesuvite_gpu_abi::PlacedSubresourceFootprint]) -> u64 { 0 }
    fn create_descriptor_heap(&self, kind: vesuvite_gpu_abi::DescHeapKind, count: u32) -> vesuvite_gpu_abi::BackendResult<(DescHeapHandle, vesuvite_gpu_abi::DescHeapInfo)> {
        let h = DescHeapHandle(std::num::NonZeroU64::new(self.next_id.fetch_add(1, Ordering::Relaxed)).unwrap());
        Ok((h, vesuvite_gpu_abi::DescHeapInfo { gpu_base: 0x3_0000_0000, descriptor_stride: 32, count, kind }))
    }
    fn clear_final_slots(&self, _slots: &[u32]) {}
    fn destroy_descriptor_heap(&self, _heap: DescHeapHandle) {}
    fn write_cbv(&self, _heap: DescHeapHandle, _slot: u32, _desc: &vesuvite_gpu_abi::CbvDesc) {}
    fn write_srv_accel_struct(&self, _heap: DescHeapHandle, _slot: u32, _tlas_gpu_va: u64) -> bool { false }
    fn write_null_srv(&self, _heap: DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {}
    fn write_null_uav(&self, _heap: DescHeapHandle, _slot: u32, _dimension: u32, _format: DxgiFormat) {}
    fn write_sampler(&self, _heap: DescHeapHandle, _slot: u32, _desc: &vesuvite_gpu_abi::SamplerDesc) {}
    fn create_graphics_pipeline(&self, _desc: &vesuvite_gpu_abi::GraphicsPipelineDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PipelineId> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn create_compute_pipeline(&self, _desc: &vesuvite_gpu_abi::ComputePipelineDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PipelineId> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn destroy_pipeline(&self, _pipeline: vesuvite_gpu_abi::PipelineId) {}
    fn pipeline_cache_set_dir(&self, _dir: &std::path::Path) {}
    fn pipeline_cache_flush(&self) {}
    fn create_command_signature(&self, _kind: vesuvite_gpu_abi::IndirectKind, _byte_stride: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::CmdSigHandle> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn destroy_command_signature(&self, _sig: vesuvite_gpu_abi::CmdSigHandle) {}
    fn create_cmd_list(&self, _queue: QueueKind, _initially_open: bool) -> vesuvite_gpu_abi::BackendResult<CmdListHandle> {
        Ok(CmdListHandle::from_parts(self.next_id.fetch_add(1, Ordering::Relaxed) as u32, 1))
    }
    fn open_cmd_list(&self, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn close_cmd_list(&self, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn destroy_cmd_list(&self, _cmd: CmdListHandle) {}
    fn create_helper_cmd_list(&self, _queue: QueueKind) -> vesuvite_gpu_abi::BackendResult<CmdListHandle> {
        Ok(CmdListHandle::from_parts(self.next_id.fetch_add(1, Ordering::Relaxed) as u32, 1))
    }
    fn open_helper_cmd_list(&self, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn create_fence(&self, _initial_value: u64) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::FenceHandle> {
        Ok(vesuvite_gpu_abi::FenceHandle::from_parts(self.next_id.fetch_add(1, Ordering::Relaxed) as u32, 1))
    }
    fn destroy_fence(&self, _fence: vesuvite_gpu_abi::FenceHandle) {}
    fn fence_completed_value(&self, _fence: vesuvite_gpu_abi::FenceHandle) -> u64 { 0 }
    fn fence_wait_cpu(&self, _fence: vesuvite_gpu_abi::FenceHandle, _value: u64, _timeout_ns: u64) -> vesuvite_gpu_abi::BackendResult<bool> { Ok(true) }
    fn queue_submit(&self, _queue: QueueKind, _lists: &[CmdListHandle], _waits: &[(vesuvite_gpu_abi::FenceHandle, u64)], _signals: &[(vesuvite_gpu_abi::FenceHandle, u64)]) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn queue_signal(&self, _queue: QueueKind, _fence: vesuvite_gpu_abi::FenceHandle, _value: u64) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn queue_wait(&self, _queue: QueueKind, _fence: vesuvite_gpu_abi::FenceHandle, _value: u64) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn queue_clock(&self, _queue: QueueKind) -> Option<(u64, u64)> { None }
    fn submitted_values(&self) -> [u64; 3] { [0; 3] }
    fn completed_values(&self) -> [u64; 3] { [0; 3] }
    fn cmd_barrier(&self, _cmd: CmdListHandle, _globals: &[GlobalBarrier], _textures: &[vesuvite_gpu_abi::TextureBarrier], _buffers: &[vesuvite_gpu_abi::BufferBarrier]) {}
    fn cmd_legacy_barriers(&self, _cmd: CmdListHandle, _barriers: &[vesuvite_gpu_abi::LegacyBarrier]) {}
    fn cmd_set_render_targets(&self, _cmd: CmdListHandle, _color: &[(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::RtvDesc)], _depth: Option<(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::DsvDesc)>) {}
    fn cmd_clear_rtv(&self, _cmd: CmdListHandle, _image: vesuvite_gpu_abi::ImageId, _desc: &vesuvite_gpu_abi::RtvDesc, _rgba: [f32; 4], _rects: &[vesuvite_gpu_abi::Rect]) {}
    fn cmd_clear_dsv(&self, _cmd: CmdListHandle, _image: vesuvite_gpu_abi::ImageId, _desc: &vesuvite_gpu_abi::DsvDesc, _flags: u32, _depth: f32, _stencil: u8, _rects: &[vesuvite_gpu_abi::Rect]) {}
    fn cmd_set_viewports(&self, _cmd: CmdListHandle, _viewports: &[vesuvite_gpu_abi::Viewport]) {}
    fn cmd_set_scissors(&self, _cmd: CmdListHandle, _rects: &[vesuvite_gpu_abi::Rect]) {}
    fn cmd_set_blend_factor(&self, _cmd: CmdListHandle, _factor: [f32; 4]) {}
    fn cmd_set_stencil_ref(&self, _cmd: CmdListHandle, _reference: u32) {}
    fn cmd_set_depth_bounds(&self, _cmd: CmdListHandle, _min: f32, _max: f32) {}
    fn cmd_set_primitive_topology(&self, _cmd: CmdListHandle, _topology: u32) {}
    fn cmd_set_pipeline(&self, _cmd: CmdListHandle, _pipeline: vesuvite_gpu_abi::PipelineId) {}
    fn cmd_set_descriptor_heaps(&self, _cmd: CmdListHandle, _view_heap: Option<DescHeapHandle>, _sampler_heap: Option<DescHeapHandle>) {}
    fn cmd_set_root_constants(&self, _cmd: CmdListHandle, _compute: bool, _param_idx: u32, _values: &[u32], _dest_offset: u32) {}
    fn cmd_set_vertex_buffers(&self, _cmd: CmdListHandle, _start_slot: u32, _views: &[vesuvite_gpu_abi::VertexBufferView]) {}
    fn cmd_set_index_buffer(&self, _cmd: CmdListHandle, _view: Option<vesuvite_gpu_abi::IndexBufferView>) {}
    fn cmd_draw_instanced(&self, _cmd: CmdListHandle, _vertex_count: u32, _instance_count: u32, _start_vertex: u32, _start_instance: u32) -> bool { true }
    fn cmd_draw_indexed_instanced(&self, _cmd: CmdListHandle, _index_count: u32, _instance_count: u32, _start_index: u32, _base_vertex: i32, _start_instance: u32) -> bool { true }
    fn cmd_dispatch(&self, _cmd: CmdListHandle, _x: u32, _y: u32, _z: u32) {}
    fn cmd_dispatch_mesh(&self, _cmd: CmdListHandle, _x: u32, _y: u32, _z: u32) -> bool { true }
    fn cmd_execute_indirect(&self, _cmd: CmdListHandle, _sig: vesuvite_gpu_abi::CmdSigHandle, _max_count: u32, _arg_buf: BufferId, _arg_offset: u64, _count_buf: Option<(BufferId, u64)>) {}
    fn cmd_copy_buffer_region(&self, _cmd: CmdListHandle, _dst: BufferId, _dst_offset: u64, _src: BufferId, _src_offset: u64, _bytes: u64) {}
    fn cmd_copy_image_whole(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::ImageId, _src: vesuvite_gpu_abi::ImageId) {}
    fn cmd_copy_buffer_whole(&self, _cmd: CmdListHandle, _dst: BufferId, _src: BufferId) {}
    fn cmd_copy_texture_region(&self, _cmd: CmdListHandle, _dst: &vesuvite_gpu_abi::TextureCopyLocation, _dst_xyz: [u32; 3], _src: &vesuvite_gpu_abi::TextureCopyLocation, _src_box: Option<vesuvite_gpu_abi::Box3d>) {}
    fn cmd_resolve_subresource(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::ImageId, _dst_sub: u32, _src: vesuvite_gpu_abi::ImageId, _src_sub: u32, _format: DxgiFormat) {}
    fn cmd_write_buffer_immediate(&self, _cmd: CmdListHandle, _buffer: BufferId, _offset: u64, _value: u32, _bottom_of_pipe: bool) {}
    fn create_query_pool(&self, _kind: vesuvite_gpu_abi::QueryKind, _count: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::QueryPoolHandle> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn destroy_query_pool(&self, _pool: vesuvite_gpu_abi::QueryPoolHandle) {}
    fn cmd_begin_query(&self, _cmd: CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _kind: vesuvite_gpu_abi::QueryKind, _index: u32) {}
    fn cmd_end_query(&self, _cmd: CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _kind: vesuvite_gpu_abi::QueryKind, _index: u32) {}
    fn cmd_write_timestamp(&self, _cmd: CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _index: u32) {}
    fn cmd_resolve_query_data(&self, _cmd: CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _kind: vesuvite_gpu_abi::QueryKind, _start: u32, _count: u32, _dst: BufferId, _dst_offset: u64) {}
    fn cmd_sum_counts(&self, _cmd: CmdListHandle, _dst: BufferId, _sums: &[vesuvite_gpu_abi::CountSum], _pieces: &[vesuvite_gpu_abi::CountPiece]) -> bool { false }
    fn query_refusals(&self) -> vesuvite_gpu_abi::QueryRefusals { vesuvite_gpu_abi::QueryRefusals::default() }
    fn cmd_begin_event(&self, _cmd: CmdListHandle, _name: &str) {}
    fn cmd_end_event(&self, _cmd: CmdListHandle) {}
    fn cmd_set_marker(&self, _cmd: CmdListHandle, _name: &str) {}
    fn cmd_clamp_indirect(&self, _cmd: CmdListHandle, _params: &vesuvite_gpu_abi::IndirectClampParams, _src_args_va: u64, _count_va: u64, _dst_args_va: u64, _budget_va: u64) {}
    fn cmd_card_compare(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::CardComparePassDesc) {}
    fn cmd_card_fetch(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::CardFetchPassDesc) {}
    fn cmd_draw_depth_plane(&self, _cmd: CmdListHandle, _twin: vesuvite_gpu_abi::ImageId, _depth: vesuvite_gpu_abi::ImageId, _depth_format: DxgiFormat, _sixteen_bit_steps: bool) {}
    fn cmd_present_plane(&self, _cmd: CmdListHandle, _back: vesuvite_gpu_abi::ImageId, _back_size: [u32; 2], _back_format: DxgiFormat, _src: vesuvite_gpu_abi::ImageId, _src_format: DxgiFormat, _blend: bool, _exposure_mul: f32, _paper_white_nits: f32, _flags: u32) {}
    fn cmd_nis_sharpen(&self, _cmd: CmdListHandle, _src: vesuvite_gpu_abi::ImageId, _dst: vesuvite_gpu_abi::ImageId, _format: DxgiFormat, _config_words: &[u32; 28], _width: u32, _height: u32, _hdr: bool) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
    fn cmd_rt_decode_indices(&self, _cmd: CmdListHandle, triangles: u32, swap: bool, bias: u32, src_va: u64, dst_va: u64) {
        self.ops.lock().unwrap_or_else(|e| e.into_inner()).push(RtMockOp::DecodeIndices { triangles, swap, bias, src_va, dst_va });
    }
    fn cmd_rt_decode_positions(&self, _cmd: CmdListHandle, vertices: u32, stride: u32, header_va: u64, src_va: u64, dst_va: u64) {
        self.ops.lock().unwrap_or_else(|e| e.into_inner()).push(RtMockOp::DecodePositions { vertices, stride, header_va, src_va, dst_va });
    }
    fn cmd_rt_build_instances(&self, _cmd: CmdListHandle, params: &RtInstancesPassDesc) {
        self.ops.lock().unwrap_or_else(|e| e.into_inner()).push(RtMockOp::BuildInstances { count: params.count, array_va: params.array_va });
    }
    fn cmd_rt_copy_triangles(&self, _cmd: CmdListHandle, params: &RtTrianglesPassDesc) {
        self.ops.lock().unwrap_or_else(|e| e.into_inner()).push(RtMockOp::CopyTriangles { geometry: params.geometry, triangles: params.triangles, out_va: params.out_va });
    }
    fn cmd_rt_copy_pool(&self, _cmd: CmdListHandle, dst_offset: u32, src_offset: u32, dwords: u32, pool_va: u64) {
        self.ops.lock().unwrap_or_else(|e| e.into_inner()).push(RtMockOp::CopyPool { dst_offset, src_offset, dwords, pool_va });
    }
    fn rt_prebuild_info(&self, _inputs: &AccelStructInputs, _flags: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::AccelStructPrebuildInfo> {
        Ok(vesuvite_gpu_abi::AccelStructPrebuildInfo { result_data_max_size: self.build_size.load(Ordering::Relaxed), scratch_data_size: 256, update_scratch_data_size: 256 })
    }
    fn create_accel_struct(&self, _level: AccelStructLevel, _buffer: BufferId, _offset: u64, _size: u64) -> vesuvite_gpu_abi::BackendResult<AccelStructHandle> {
        if self.no_structures.load(Ordering::Relaxed) {
            return Err(vesuvite_gpu_abi::BackendError::OutOfMemory("mock".into()));
        }
        Ok(AccelStructHandle::from_parts(self.next_id.fetch_add(1, Ordering::Relaxed) as u32, 1))
    }
    fn destroy_accel_struct(&self, _accel: AccelStructHandle) {}
    fn accel_struct_gpu_address(&self, accel: AccelStructHandle) -> u64 {
        0x2_0000_0000u64 + u64::from(accel.index()) * 0x1000
    }
    fn cmd_build_accel_struct(&self, _cmd: CmdListHandle, _dst: AccelStructHandle, _src: Option<AccelStructHandle>, _inputs: &AccelStructInputs, _flags: u32, _scratch_va: u64, _postbuild: Option<(BufferId, u64)>) {}
    fn cmd_build_accel_structs_checked(&self, _cmd: CmdListHandle, builds: &[AccelStructBuild<'_>]) -> vesuvite_gpu_abi::Accepted {
        let mut accepted = vesuvite_gpu_abi::Accepted::none(builds.len());
        (0..builds.len()).for_each(|i| accepted.accept(i));
        accepted
    }
    fn cmd_copy_accel_struct(&self, _cmd: CmdListHandle, dst: AccelStructHandle, src: AccelStructHandle, mode: AccelStructCopyMode) {
        self.ops.lock().unwrap_or_else(|e| e.into_inner()).push(RtMockOp::CopyAccel { dst, src, mode });
    }
    fn cmd_emit_accel_struct_postbuild_info(&self, _cmd: CmdListHandle, _accel: AccelStructHandle, _kind: vesuvite_gpu_abi::RtPostbuildInfoKind, _dst: BufferId, _dst_offset: u64) {}
    fn cmd_write_accel_struct_compacted_sizes(&self, _cmd: CmdListHandle, _accels: &[AccelStructHandle], _dst: BufferId, _dst_offset: u64) {}
    fn hdr_display_info(&self) -> Option<[f32; 3]> { None }
    fn create_swapchain(&self, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::SwapchainHandle> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn resize_swapchain(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> vesuvite_gpu_abi::BackendResult<()> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn destroy_swapchain(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) {}
    fn swapchain_acquire_next(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> vesuvite_gpu_abi::BackendResult<(u32, vesuvite_gpu_abi::ImageId)> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn swapchain_bind_writer(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle, _image_index: u32, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn swapchain_present(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle, _image_index: u32, _tearing: bool, _frame_id: u64) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PresentStatus> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn swapchain_client_size(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> Option<[u32; 2]> { None }
    fn swapchain_dpi(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> Option<(u32, u32)> { None }
    fn swapchain_toggle_fullscreen(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) {}
    fn upscaler_prepare(&self) -> vesuvite_gpu_abi::UpscalerCaps { vesuvite_gpu_abi::UpscalerCaps::default() }
    fn upscaler_create(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::UpscalerCreateDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::UpscalerHandle> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn upscaler_evaluate(&self, _cmd: CmdListHandle, _handle: vesuvite_gpu_abi::UpscalerHandle, _eval: &vesuvite_gpu_abi::UpscalerEvalDesc) -> vesuvite_gpu_abi::BackendResult<()> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn upscaler_destroy(&self, _handle: vesuvite_gpu_abi::UpscalerHandle) {}
    fn framegen_caps(&self) -> vesuvite_gpu_abi::FrameGenCaps { vesuvite_gpu_abi::FrameGenCaps::default() }
    fn framegen_create(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::FrameGenCreateDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::FrameGenHandle> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn framegen_evaluate(&self, _cmd: CmdListHandle, _handle: vesuvite_gpu_abi::FrameGenHandle, _eval: &vesuvite_gpu_abi::FrameGenEvalDesc) -> vesuvite_gpu_abi::BackendResult<()> { Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into())) }
    fn framegen_destroy(&self, _handle: vesuvite_gpu_abi::FrameGenHandle) {}
    fn reflex_set_sleep_mode(&self, _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>, _low_latency: bool, _boost: bool, _min_interval_us: u32) -> bool { false }
    fn reflex_sleep(&self, _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>, _frame_id: u64) -> bool { false }
    fn reflex_set_marker(&self, _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>, _frame_id: u64, _kind: vesuvite_gpu_abi::LatencyMarkerKind) -> bool { false }
}

fn minimal_compute_spv_bytes(extra_caps: &[u32]) -> Vec<u8> {
    use vesuvite_shader::emit_spirv::types::{cap as spv_cap, op as spv_op};
    let push_inst = |w: &mut Vec<u32>, op: u32, ops: &[u32]| {
        w.push((((ops.len() + 1) as u32) << 16) | op);
        w.extend_from_slice(ops);
    };
    let mut w = vec![0x0723_0203u32, 0x0001_0600, 0, 16, 0];
    push_inst(&mut w, u32::from(spv_op::CAPABILITY), &[spv_cap::SHADER]);
    for &c in extra_caps {
        push_inst(&mut w, u32::from(spv_op::CAPABILITY), &[c]);
    }
    push_inst(&mut w, u32::from(spv_op::MEMORY_MODEL), &[0, 1]);
    push_inst(&mut w, u32::from(spv_op::ENTRY_POINT), &[5, 3, u32::from_le_bytes(*b"main"), 0]);
    push_inst(&mut w, u32::from(spv_op::EXECUTION_MODE), &[3, 17, 8, 8, 1]);
    push_inst(&mut w, u32::from(spv_op::TYPE_VOID), &[1]);
    push_inst(&mut w, u32::from(spv_op::TYPE_FUNCTION), &[2, 1]);
    push_inst(&mut w, u32::from(spv_op::FUNCTION), &[1, 3, 0, 2]);
    push_inst(&mut w, u32::from(spv_op::LABEL), &[4]);
    push_inst(&mut w, u32::from(spv_op::RETURN), &[]);
    push_inst(&mut w, u32::from(spv_op::FUNCTION_END), &[]);
    w.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn pool_missing_fault_count() -> u64 {
    vesuvite_core::faults::snapshot()
        .into_iter()
        .find(|e| e.subsystem == "gpu.globals" && e.name == "pool_missing")
        .map_or(0, |e| e.count)
}

#[test]
fn positions_pool_retired_zeroes_need_placement_bda_and_homes() {
    let f32x3 = DxgiFormat::R32G32B32_FLOAT;
    let bottom = AccelStructInputs::BottomLevel {
        geometries: vec![geometry(0x1000, 0x2000, 0, f32x3, DxgiFormat::R16_UINT)],
    };
    assert!(positions_need(&bottom, true) > 0);
    assert_eq!(positions_need(&bottom, false), 0);

    let retired = init_positions_pool(
        false,
        || panic!("pool_size must not run when retired"),
        |_| panic!("pool buffer must not be allocated when retired"),
    )
    .expect("retired init succeeds");
    assert_eq!(retired, None);
    let retired_ready = Ready {
        empty: AccelStructHandle::from_parts(1, 1),
        empty_buf: BufferId::from_parts(1, 1),
        empty_gpu: 0x3000_0000,
        counts_buf: BufferId::from_parts(2, 1),
        counts_gpu: 0x4000_0000,
        counts_ptr: 0,
        positions_pool: retired,
    };
    assert!(!retired_ready.pool_resident());
    assert_eq!(retired_ready.pool_gpu(), None);
    assert_eq!(retired_ready.pool_bda(), None);
    assert_eq!(hooks::resolve_instance_bda(retired_ready.positions_pool, None), (0, 0));

    let resident = init_positions_pool(true, || pool_bytes_from(Some("128")), |size| {
        assert_eq!(size, 128 << 20);
        Some((BufferId::from_parts(9, 1), 0x8000_0000))
    })
    .expect("resident init succeeds")
    .expect("resident pool present");
    let resident_ready = Ready { positions_pool: Some(resident), ..retired_ready };
    assert!(resident_ready.pool_resident());
    assert_eq!(resident_ready.pool_gpu(), Some(0x8000_0000));
    assert_eq!(resident_ready.pool_bda(), Some((0x8000_0000, 128 << 20)));
    let range = Range { at: 0x400, len: 64 };
    assert_eq!(hooks::resolve_instance_bda(resident_ready.positions_pool, Some(&range)), (0x8000_0400, 64));
    assert_eq!(hooks::resolve_instance_bda(resident_ready.positions_pool, None), (0x8000_0000, 128 << 20));

    static RETIRED_SLABS: Mutex<slabs::Slabs> = Mutex::new(slabs::Slabs::new());
    let mut local_homes: BTreeMap<u64, Home> = BTreeMap::new();
    let dest = 0xff0_A000_0000u64;
    let homed = place_home(
        &mut local_homes,
        dest,
        false,
        4096,
        positions_need(&bottom, false),
        |need| slabs::Lease::take_in(&RETIRED_SLABS, need, 0, fake_slab),
        |l| Some((AccelStructHandle::from_parts(7001, 1), l.gpu)),
        |_| panic!("retired pool must never allocate positions for a home"),
    )
    .expect("home placed with positions=0");
    assert!(homed.positions.is_none());
    assert!(local_homes[&dest].positions.is_none());
    let rebuilt = place_home(
        &mut local_homes,
        dest,
        false,
        4096,
        positions_need(&bottom, false),
        |_| panic!("fitting rebuild reuses standing home"),
        |_| panic!("fitting rebuild reuses accel struct"),
        |_| panic!("retired pool must never allocate positions on rebuild"),
    )
    .expect("standing home reused");
    assert_eq!(rebuilt.how, Placed::Standing);
    assert!(rebuilt.positions.is_none());

    let (scratch_va, no_range) = batch::resolve_tlas_instance_array(
        None,
        256,
        None,
        |_| panic!("retired pool must not allocate pool range for TLAS"),
        || Some(0x5555_0000),
    )
    .expect("retired TLAS gets transient scratch array_va");
    assert_eq!(scratch_va, 0x5555_0000);
    assert!(no_range.is_none());

    let (pool_va, some_range) = batch::resolve_tlas_instance_array(
        Some(0x8000_0000),
        256,
        None,
        |len| Some(Arc::new(Range { at: 0x200, len })),
        || panic!("resident pool must not use transient scratch for TLAS"),
    )
    .expect("resident TLAS allocates from pool");
    assert_eq!(pool_va, 0x8000_0200);
    assert_eq!(some_range.as_ref().map(|r| (r.at, r.len)), Some((0x200, 256)));
}

#[test]
fn copy_passes_skip_pool_ops_when_retired_while_keeping_decode_and_accel_copy() {
    let backend = MockRtBackend::new(vesuvite_gpu_abi::DeviceCapabilities::default());
    let cmd = CmdListHandle::from_parts(1, 1);
    let stand_in = 0xABC0_0000u64;
    let raw_quant = geometry_desc(0, 53, 16, 9, 9, 0x6000, 0x7000, 0x8000 | 16);
    let d_quant = describe_geometry(raw_quant.as_ptr() as u64, stand_in).expect("quantised + packed geometry");

    for pool_gpu in [None, Some(0x9000_0000u64)] {
        let mut next_card = 0xD000_0000u64;
        let mut barrier_flushes = 0u32;
        let (geos, decoded) = batch::prepare_blas_geometries(
            &backend,
            cmd,
            std::slice::from_ref(&d_quant),
            |addr, _| Some(0xB000_0000 + addr),
            |_| Some(64),
            |size, align| {
                let va = next_card.next_multiple_of(align);
                next_card = va + size;
                Some(va)
            },
            || barrier_flushes += 1,
        );
        let geos = geos.expect("decode geometry inputs");
        assert!(decoded, "rt_decode_* must run in both retired and resident modes");
        assert_eq!(barrier_flushes, 2);

        let blas_range = pool_gpu.map(|_| Arc::new(Range { at: 0x100, len: 512 }));
        let s = structure(false, 0, 4096, 4096, blas_range.clone(), None);
        let job = batch::PendingBuild {
            dest: 0x7_9000_0000,
            top: false,
            count: 1,
            flags: 0,
            handle: s.owned.handle,
            src_handle: None,
            inputs: AccelStructInputs::BottomLevel { geometries: geos },
            scratch_va: 0x2000,
            post: None,
            posts: Vec::new(),
            structure: s,
        };
        let ran_tri_copy = batch::emit_copy_triangles_for_run(&backend, cmd, pool_gpu, &[job], &[0]);

        let dst_range = blas_range.map(|_| (0x100u64, 512u64, Arc::new(Range { at: 0x500, len: 512 })));
        let pool_copy = hooks::plan_pool_copy(pool_gpu, dst_range.as_ref());
        let src_h = AccelStructHandle::from_parts(10, 1);
        let dst_h = AccelStructHandle::from_parts(11, 1);
        let ran_pool_copy = hooks::emit_copy_accel_and_pool(&backend, cmd, dst_h, src_h, AccelStructCopyMode::Compact, pool_copy);

        let ops = backend.take_ops();
        let dec_pos = ops.iter().filter(|op| matches!(op, RtMockOp::DecodePositions { .. })).count();
        let dec_idx = ops.iter().filter(|op| matches!(op, RtMockOp::DecodeIndices { .. })).count();
        let tri_copies: Vec<_> = ops.iter().filter(|op| matches!(op, RtMockOp::CopyTriangles { .. })).collect();
        let accel_copies = ops.iter().filter(|op| matches!(op, RtMockOp::CopyAccel { .. })).count();
        let pool_copies: Vec<_> = ops.iter().filter(|op| matches!(op, RtMockOp::CopyPool { .. })).collect();

        assert_eq!((dec_pos, dec_idx, accel_copies), (1, 1, 1));
        if let Some(base) = pool_gpu {
            assert!(ran_tri_copy);
            assert!(ran_pool_copy);
            assert_eq!(tri_copies, vec![&RtMockOp::CopyTriangles { geometry: 0, triangles: 3, out_va: base + 0x100 }]);
            assert_eq!(pool_copies, vec![&RtMockOp::CopyPool { dst_offset: 0x500, src_offset: 0x100, dwords: 128, pool_va: base }]);
        } else {
            assert!(!ran_tri_copy);
            assert!(!ran_pool_copy);
            assert!(tri_copies.is_empty(), "cmd_rt_copy_triangles must be skipped when pool is retired");
            assert!(pool_copies.is_empty(), "cmd_rt_copy_pool must be skipped when pool is retired");
        }
    }

    let same_offset = (0x100u64, 512u64, Arc::new(Range { at: 0x100, len: 512 }));
    assert_eq!(hooks::plan_pool_copy(Some(0x9000_0000), Some(&same_offset)), None);
    let diff_offset = (0x100u64, 512u64, Arc::new(Range { at: 0x300, len: 512 }));
    assert_eq!(hooks::plan_pool_copy(None, Some(&diff_offset)), None);
}

#[test]
fn packed_indices_of_a_piece_that_is_no_more_refuse_the_build() {
    let backend = MockRtBackend::new(vesuvite_gpu_abi::DeviceCapabilities::default());
    let raw = geometry_desc(0, 53, 6, 9, 9, 0x6000, 0x7000, 12);
    let geometry = describe_geometry(raw.as_ptr() as u64, 0xABC0_0000).expect("packed geometry");
    let build = |len: Option<u64>| {
        let mut asked = Vec::new();
        let (made, decoded) = batch::prepare_blas_geometries(
            &backend,
            CmdListHandle::from_parts(1, 1),
            std::slice::from_ref(&geometry),
            |addr, len| {
                asked.push((addr, len));
                Some(0xB000_0000 + addr)
            },
            |_| len,
            |_, _| Some(0xD000_0000),
            || (),
        );
        (made.is_some(), decoded, asked.contains(&(0x6000, len.unwrap_or(16))))
    };
    assert_eq!(build(Some(64)), (true, true, true));
    assert_eq!(build(None), (false, false, false), "nothing of them is read or decoded");
}

#[test]
fn refused_blas_after_decode_still_reports_decoded_for_host_compute_lost() {
    let backend = MockRtBackend::new(vesuvite_gpu_abi::DeviceCapabilities::default());
    let cmd = CmdListHandle::from_parts(1, 1);
    let stand_in = 0xABC0_0000u64;
    let raw_g0 = geometry_desc(0, 0, 16, 0, 9, 0, 0x6000, 16);
    let raw_g1 = geometry_desc(0, 0, 6, 0, 9, 0, 0x9000, 12);
    let d_g0 = describe_geometry(raw_g0.as_ptr() as u64, stand_in).expect("format-16 geometry");
    let d_g1 = describe_geometry(raw_g1.as_ptr() as u64, stand_in).expect("second geometry");
    let mut next_card = 0xD000_0000u64;
    let mut barrier_flushes = 0u32;
    let (geos, decoded) = batch::prepare_blas_geometries(
        &backend,
        cmd,
        &[d_g0, d_g1],
        |addr, _| (addr < 0x9000).then_some(0xB000_0000 + addr),
        |_| Some(64),
        |size, align| {
            let va = next_card.next_multiple_of(align);
            next_card = va + size;
            Some(va)
        },
        || barrier_flushes += 1,
    );
    assert!(geos.is_none(), "second geometry failure must refuse BLAS");
    assert!(decoded, "decode before refusal must still report decoded=true so ran_compute/host_compute_lost runs");
    assert_eq!(barrier_flushes, 1);
    let ops = backend.take_ops();
    assert_eq!(ops.iter().filter(|op| matches!(op, RtMockOp::DecodePositions { .. })).count(), 1);
}

#[test]
fn pool_bytes_preserves_vesuvite_rt_positions_mb_on_resident_path() {
    assert_eq!(pool_bytes_from(None), POOL_MB << 20);
    assert_eq!(pool_bytes_from(Some("64")), 64 << 20);
    assert_eq!(pool_bytes_from(Some(" 256 ")), 256 << 20);
    assert_eq!(pool_bytes_from(Some("1")), 1 << 20);
    assert_eq!(pool_bytes_from(Some("4095")), 4095 << 20);
    assert_eq!(pool_bytes_from(Some("0")), POOL_MB << 20);
    assert_eq!(pool_bytes_from(Some("4096")), POOL_MB << 20);
    assert_eq!(pool_bytes_from(Some("invalid")), POOL_MB << 20);
}

#[test]
fn mixed_catalog_and_toggle_direction_pool_residency_parity() {
    if let Ok(scenario) = std::env::var("VSV_TEST_RT_POOL_SCENARIO") {
        let caps = vesuvite_gpu_abi::DeviceCapabilities {
            raytracing_tier: 11,
            rt_position_fetch: scenario != "no_cap",
            storage_image_read_without_format: false,
            storage_image_write_without_format: true,
            ..Default::default()
        };
        let backend = Box::new(MockRtBackend::new(caps));
        let backend_ptr: *const MockRtBackend = &*backend;
        crate::backend::install_backend(backend);
        crate::shader_replace::open().expect("shader_replace::open");

        let want_pool = match scenario.as_str() {
            "all_pf_on" | "toggle_back_on" => false,
            "mixed_missing_pf" | "mixed_refused_pf" | "toggle_off" | "no_cap" => true,
            other => panic!("unexpected scenario: {other}"),
        };
        assert_eq!(crate::shader_replace::positions_need_pool(&caps), want_pool, "scenario={scenario}");

        let ready = READY.get_or_init(make_ready).as_ref().expect("make_ready succeeds");
        assert_eq!(ready.pool_resident(), want_pool, "scenario={scenario}");
        assert_eq!(ranges().is_some(), want_pool, "scenario={scenario}");

        let f32x3 = DxgiFormat::R32G32B32_FLOAT;
        let bottom = AccelStructInputs::BottomLevel {
            geometries: vec![geometry(0x1000, 0x2000, 0, f32x3, DxgiFormat::R16_UINT)],
        };
        if want_pool {
            let expected_mb = std::env::var("VSV_RT_POSITIONS_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(POOL_MB);
            let expected_bytes = expected_mb << 20;
            let (gpu, size) = pool_bda().expect("pool_bda must be Some when pool is resident");
            assert_ne!(gpu, 0);
            assert_eq!(u64::from(size), expected_bytes);
            assert_eq!(pool(), Some(gpu));
            assert!(positions_need(&bottom, ready.pool_resident()) > 0);
            let allocs = unsafe { &*backend_ptr }.allocs();
            assert!(
                allocs.iter().any(|a| a.kind == MemoryKind::Card && a.pool == MemoryPool::RayTracing && a.size == expected_bytes && !a.accel),
                "expected positions pool card allocation of {expected_bytes} bytes for {scenario}, got {allocs:?}"
            );
        } else {
            assert_eq!(pool_bda(), None, "pool_bda must be None when pool is retired");
            assert_eq!(pool(), None);
            assert_eq!(positions_need(&bottom, ready.pool_resident()), 0);
            let allocs = unsafe { &*backend_ptr }.allocs();
            assert!(
                !allocs.iter().any(|a| a.kind == MemoryKind::Card && a.pool == MemoryPool::RayTracing && !a.accel && a.size >= (1 << 20)),
                "retired pool must allocate 0 bytes for positions pool in {scenario}, got {allocs:?}"
            );
        }

        let mut host = vesuvite_shader::emit::HostShader {
            stage: vesuvite_shader::HwStage::Cs,
            user_data: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
            lds_meetings: [0; 2],
        };
        let applied = crate::shader_replace::apply("08e50a381bf0a55d", "compute", &mut host);
        assert!(applied.is_some(), "replacement must apply in {scenario}");
        let expects_slot_pool = matches!(scenario.as_str(), "toggle_off" | "no_cap");
        assert_eq!(host.root_uavs.contains(&crate::rt::SLOT_POOL), expects_slot_pool, "scenario={scenario}");
        assert_eq!(pool_missing_fault_count(), 0, "pool_missing must stay 0 in {scenario}");
        println!("RT_POOL_OK:{scenario}:{:02x?}", crate::shader_replace::replace_hash());
        return;
    }

    let base_spv = minimal_compute_spv_bytes(&[]);
    let pf_spv = minimal_compute_spv_bytes(&[5391]);
    let pf_fmt_spv = minimal_compute_spv_bytes(&[5391, vesuvite_shader::emit_spirv::types::cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT]);

    let make_dir = |tag: &str| {
        let dir = std::env::temp_dir().join(format!("vesuvite-rt-pool-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("rt-position-fetch")).unwrap();
        dir
    };

    let write_shader = |dir: &std::path::Path, hash: &str, pf: Option<&[u8]>| {
        std::fs::write(dir.join(format!("{hash}.compute.spv")), &base_spv).unwrap();
        std::fs::write(dir.join(format!("{hash}.compute.views")), "0 1 32 positions\n").unwrap();
        if let Some(bytes) = pf {
            std::fs::write(dir.join("rt-position-fetch").join(format!("{hash}.compute.spv")), bytes).unwrap();
        }
    };

    let run_scenario = |scenario: &str, dir: &std::path::Path, pf_env: Option<&str>, mb_env: Option<&str>| -> String {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([
            "--exact",
            "rt::linux::tests::mixed_catalog_and_toggle_direction_pool_residency_parity",
            "--nocapture",
        ])
        .env("VSV_TEST_RT_POOL_SCENARIO", scenario)
        .env("VSV_SHADER_REPLACE", dir)
        .env_remove("VSV_RT_POSITION_FETCH")
        .env_remove("VSV_RT_POSITIONS_MB");
        if let Some(v) = pf_env {
            cmd.env("VSV_RT_POSITION_FETCH", v);
        }
        if let Some(v) = mb_env {
            cmd.env("VSV_RT_POSITIONS_MB", v);
        }
        let out = cmd.output().expect("spawn scenario subprocess");
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "scenario {scenario} failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
        stdout
            .lines()
            .find(|l| l.starts_with(&format!("RT_POOL_OK:{scenario}:")))
            .unwrap_or_else(|| panic!("missing marker for {scenario}:\n{stdout}"))
            .to_owned()
    };

    let dir_all_pf = make_dir("all-pf");
    write_shader(&dir_all_pf, "08e50a381bf0a55d", Some(&pf_spv));
    let marker_on = run_scenario("all_pf_on", &dir_all_pf, Some("1"), Some("96"));
    let marker_off = run_scenario("toggle_off", &dir_all_pf, Some("0"), Some("96"));
    let marker_no_cap = run_scenario("no_cap", &dir_all_pf, Some("1"), Some("96"));
    let marker_back_on = run_scenario("toggle_back_on", &dir_all_pf, Some("1"), Some("96"));
    let _ = std::fs::remove_dir_all(&dir_all_pf);

    let hash_of = |line: &str| line.rsplit(':').next().unwrap().to_owned();
    assert_ne!(hash_of(&marker_on), hash_of(&marker_off), "PF on vs off must isolate store identity");
    assert_eq!(hash_of(&marker_off), hash_of(&marker_no_cap), "VSV_RT_POSITION_FETCH=0 matches !rt_position_fetch");
    assert_eq!(hash_of(&marker_on), hash_of(&marker_back_on), "toggle back to PF on restores exact store identity");

    let dir_mixed_missing = make_dir("mixed-missing");
    write_shader(&dir_mixed_missing, "08e50a381bf0a55d", Some(&pf_spv));
    write_shader(&dir_mixed_missing, "0fa0a1fcb90a8d21", None);
    let _ = run_scenario("mixed_missing_pf", &dir_mixed_missing, Some("1"), Some("64"));
    let _ = std::fs::remove_dir_all(&dir_mixed_missing);

    let dir_mixed_refused = make_dir("mixed-refused");
    write_shader(&dir_mixed_refused, "08e50a381bf0a55d", Some(&pf_spv));
    write_shader(&dir_mixed_refused, "41d9434155880e8a", Some(&pf_fmt_spv));
    let _ = run_scenario("mixed_refused_pf", &dir_mixed_refused, Some("1"), Some("64"));
    let _ = std::fs::remove_dir_all(&dir_mixed_refused);
}

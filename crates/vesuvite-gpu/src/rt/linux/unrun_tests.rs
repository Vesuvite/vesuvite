//! A batch with builds is refused: nothing that relies on them reaches the card.

use super::*;
use crate::host::test_card::{Card, refused};

const PIECES: u64 = 0x9_0000_0000;

fn structure(n: u32, top: bool, recipe: Option<Arc<Recipe>>) -> Arc<Structure> {
    Arc::new(Structure {
        owned: Arc::new(AccelOwned {
            handle: AccelStructHandle::from_parts(0x5A00 + n, 1),
            backing: OwnedBuffer::new(BufferId::from_parts(0x5A00 + n, 1)),
            _lease: None,
            memory: Memory::default(),
        }),
        gpu: 0x7600_0000 + u64::from(n) * 0x1000,
        top,
        flags: 0,
        size: 4096,
        cap: 4096,
        range: None,
        post: None,
        compacted: AtomicU64::new(0),
        holds: Vec::new(),
        blas_sigs: None,
        made_from: None,
        recipe,
        life: Life::default(),
    })
}

/// `s` as the next build in the same memory.
fn rebuilt(s: &Structure) -> Arc<Structure> {
    let next = structure(0xFFF, s.top, s.recipe.clone());
    let mut next = Arc::into_inner(next).unwrap();
    next.owned = s.owned.clone();
    next.gpu = s.gpu;
    Arc::new(next)
}

/// `s` updated in place.
fn updated(s: &Arc<Structure>) -> Arc<Structure> {
    let mut next = Arc::into_inner(rebuilt(s)).unwrap();
    next.blas_sigs = s.blas_sigs.clone();
    next.made_from = Some(Source::of(s));
    Arc::new(next)
}

/// The instances' table of these, its rows in memory of the test's.
fn table(holds: &[&Arc<Structure>]) -> Arc<BlasTable> {
    let rows: Vec<u64> = holds.iter().enumerate().flat_map(|(i, s)| [0x100 * i as u64, s.gpu]).collect();
    let ptr = rows.leak().as_mut_ptr() as usize;
    let buffer = PooledBuffer { id: BufferId::from_parts(0x5AF0, 1), gpu: 0, ptr, cap: 0, upload: true };
    let holds: Vec<_> = holds.iter().map(|&s| s.clone()).collect();
    Arc::new(BlasTable { generation: 0, entries: holds.len() as u32, _tbl_buf: Some(Arc::new(PooledBufferGuard::new(buffer))), _cpy_buf: None, tbl_va: 0, cpy_va: 0, holds, title_blas_addrs: None })
}

/// The card addresses in its rows.
fn rows(table: &BlasTable) -> Vec<u64> {
    let ptr = table._tbl_buf.as_ref().unwrap().0.as_ref().unwrap().ptr as *const u64;
    // SAFETY: the rows of a table a test or a build made.
    (0..table.entries as usize).map(|row| unsafe { ptr.add(row * 2 + 1).read_volatile() }).collect()
}

/// A list that uses these, as a recording notes them; builds stand in the table from then on.
fn list(n: u32, uses: Vec<Use>) -> HostList {
    let list = HostList::new(CmdListHandle::from_parts(0x5B00 + n, 1));
    let _ = list.recording().cmd();
    for used in uses {
        let stood = match &used {
            Use::Writes { dest, structure, .. } => BlasStoreRef::global().insert(*dest, structure.0.clone()),
            _ => None,
        };
        list.uses_structure(used.over(stood.as_ref()));
    }
    list
}

fn stands(dest: u64) -> Option<Arc<Structure>> {
    MAP.lock().unwrap().get(&dest).cloned()
}

#[test]
fn a_list_recorded_before_the_refusal_does_not_trace_what_was_never_built() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_UNRUN", "rt::linux::unrun::tests::a_list_recorded_before_the_refusal_does_not_trace_what_was_never_built", |_| ()) {
        return;
    }
    let card = Card::new();
    let (top, bottom) = (0x6_8100_0000, 0x6_8100_1000);
    let (t, b, still) = (structure(1, true, None), structure(2, false, None), structure(6, false, None));
    let builds = refused(list(1, vec![Use::writes(bottom, &b, None), Use::names(&table(&[&b])), Use::writes(top, &t, None)]));
    let traces = list(2, vec![Use::reads(&t)]);
    let updates = list(3, vec![Use::reads(&b), Use::writes(bottom, &updated(&b), None)]);
    let instances = table(&[&still, &b]);
    let names = list(4, vec![Use::names(&instances), Use::writes(top + 0x100, &structure(3, true, None), None)]);
    let other = list(5, vec![Use::reads(&structure(4, true, None))]);
    assert!(!card.runs(&[&builds]));
    assert!(stands(top).is_none(), "a view of it shows the empty one");
    assert!(!card.runs(&[&traces]), "it traces a top level never built");
    assert!(!card.runs(&[&updates]), "it updates a bottom level never built");
    assert!(stands(bottom).is_none(), "nor does the update stand");
    assert_eq!(rows(&instances), [still.gpu, b.gpu]);
    assert!(card.runs(&[&names]), "its top level only may name one never built");
    assert_eq!(rows(&instances), [still.gpu, 0], "which is no instance's any more");
    assert!(stands(top + 0x100).is_some());
    assert!(card.runs(&[&other]), "others run");
}

#[test]
fn a_build_that_runs_in_the_memory_makes_it_whole() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_UNRUN", "rt::linux::unrun::tests::a_build_that_runs_in_the_memory_makes_it_whole", |_| ()) {
        return;
    }
    let card = Card::new();
    let top = 0x6_8200_0000;
    let t = structure(11, true, None);
    let next = rebuilt(&t);
    let first = refused(list(11, vec![Use::writes(top, &t, None)]));
    // The next frame's, recorded before the first is refused.
    let second = list(12, vec![Use::writes(top, &next, None)]);
    let traces = list(13, vec![Use::reads(&next)]);
    assert!(!card.runs(&[&first]));
    assert!(stands(top).is_some_and(|s| Arc::ptr_eq(&s, &next)), "the later build stands");
    assert!(card.runs(&[&second, &traces]), "built ahead of its reader in one batch");
    assert!(card.runs(&[&list(14, vec![Use::reads(&next)])]), "and for all that follow");
    assert!(!t.owned.memory.is_lost());
}

#[test]
fn a_lost_still_bottom_level_is_built_again_with_the_next_top_level() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_UNRUN", "rt::linux::unrun::tests::a_lost_still_bottom_level_is_built_again_with_the_next_top_level", |_| ()) {
        return;
    }
    let card = Card::new();
    let pieces = crate::pieces::buffers_for_test::live_pieces(PIECES, 3);
    let recipe = |vb: u64| {
        let geo = RtTriangleGeometry { transform_va: 0, index_format: DxgiFormat::UNKNOWN, vertex_format: DxgiFormat::R32G32B32_FLOAT, index_count: 0, vertex_count: 3, index_buffer_va: 0, vertex_buffer_va: 1, vertex_stride: 12, flags: 0 };
        let descs = [Described { geo: geo.clone(), transform: 0, ib: 0, vb, index_format: 0, vertex_format: 6, stride: 12, swap: false }];
        Recipe::of(ALLOW_COMPACTION, 1, &AccelStructInputs::BottomLevel { geometries: vec![geo] }, &descs)
    };
    assert!(recipe(0x1234_0000).is_none(), "what lies in no piece may move: the title builds it");
    let dests: [u64; 5] = std::array::from_fn(|i| 0x6_8300_0000 + i as u64 * 0x1000);
    let of = |i: usize, vb: u64| structure(20 + i as u32, false, Some(recipe(vb).expect("in a piece")));
    let built = [of(0, pieces[0]), of(1, pieces[1]), of(2, pieces[2]), structure(23, false, None)];
    let uses = built.iter().zip(dests).map(|(s, dest)| Use::writes(dest, s, None)).collect();
    assert!(!card.runs(&[&refused(list(21, uses))]));
    let build = |dest: u64, top: bool| BatchEntry::Build { dest, h: Header { top, flags: 0, count: 0, descs: 0 }, source: 0, posts: Vec::new() };
    assert!(again(&[build(0x6_8300_F000, false)]).0.is_empty(), "with no top level nothing is");
    // The title copies the first to another place, lets go of the second's memory and of the third's geometry.
    assert!(copy_wanted(dests[4], dests[0]));
    assert!(!copy_wanted(dests[4], dests[3]), "not one that waits");
    forget(dests[1], 0x1000);
    crate::pieces::buffers_for_test::release(pieces[2]);
    let left_out = LEFT_OUT.get();
    let top = [build(0x6_8300_F000, true)];
    let (batch, _) = again(&top);
    let mut got: Vec<u64> = batch.iter().map(BatchEntry::dest).collect();
    got.sort_unstable();
    assert_eq!(got, [dests[0], dests[4]]);
    assert_eq!(LEFT_OUT.get(), left_out + 1);
    assert!(batch.iter().all(|entry| !entry.run_key().2), "bottom levels, ahead of the top one");
    // The first is built, the other was refused: it is tried again, some frames later.
    BlasStoreRef::global().insert(dests[0], structure(24, false, None));
    let asked = || Asked(wanted_now().iter().map(|(&dest, one)| (dest, one.clone())).collect());
    // Another batch had asked for them too, on another thread.
    let other = asked();
    built_again(&asked());
    built_again(&other);
    assert!(stands(dests[0]).is_some());
    assert!(again(&top).0.is_empty());
    TRY_AT.store(0, Ordering::Relaxed);
    assert_eq!(again(&top).0.iter().map(BatchEntry::dest).collect::<Vec<_>>(), [dests[4]]);
    // Its memory goes between the asking and the build.
    let before = asked();
    forget(dests[4], 0x1000);
    let mut layers = Arc::into_inner(structure(25, false, None)).unwrap();
    layers.life = Life::of_layer(true);
    BlasStoreRef::global().insert(dests[4], Arc::new(layers));
    built_again(&before);
    assert!(stands(dests[4]).is_none());
    assert!(again(&top).0.is_empty());
}

#[test]
fn a_refused_update_leaves_the_pose_of_before_and_refuses_nothing() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_UNRUN", "rt::linux::unrun::tests::a_refused_update_leaves_the_pose_of_before_and_refuses_nothing", |_| ()) {
        return;
    }
    let card = Card::new();
    let dest = 0x6_8500_0000;
    let sig = |prims| BlasGeomSig { prim_count: prims, ..Default::default() };
    let with = |s: Arc<Structure>, prims| {
        let mut s = Arc::into_inner(s).unwrap();
        s.blas_sigs = Some(Arc::from([sig(prims)]));
        Arc::new(s)
    };
    let first = with(structure(41, false, None), 7);
    assert!(card.runs(&[&list(41, vec![Use::writes(dest, &first, None)])]));
    // Three frames recorded ahead, the first of them refused: an endless chain if each refused the next.
    let mut last = first.clone();
    let frames: Vec<HostList> = (0..3)
        .map(|i| {
            let next = updated(&last);
            let uses = vec![Use::reads(&last), Use::writes(dest, &next, None), Use::names(&table(&[&next]))];
            last = next;
            list(42 + i, uses)
        })
        .collect();
    let [one, two, three] = <[HostList; 3]>::try_from(frames).ok().unwrap();
    assert!(!card.runs(&[&refused(one)]));
    assert!(stands(dest).is_some_and(|s| Arc::ptr_eq(&s, &last)) && !first.owned.memory.is_lost());
    assert!(card.runs(&[&two]) && card.runs(&[&three]));
    // Another geometry in its place never ran: what is there is not it.
    let other = with(rebuilt(&first), 9);
    let update = updated(&other);
    let lists = [list(45, vec![Use::writes(dest, &other, None)]), list(46, vec![Use::reads(&other), Use::writes(dest, &update, None)])];
    let [other, after] = lists;
    assert!(!card.runs(&[&refused(other)]));
    assert!(stands(dest).is_none(), "the update recorded meanwhile goes with it, so that none is recorded from it");
    assert!(!card.runs(&[&after]));
    // The first geometry once more, refused too: its older build is still what the memory has.
    let again = with(rebuilt(&first), 7);
    assert!(!card.runs(&[&refused(list(47, vec![Use::writes(dest, &again, None)]))]));
    assert!(stands(dest).is_some_and(|s| Arc::ptr_eq(&s, &again)));
    let update = updated(&again);
    assert!(card.runs(&[&list(48, vec![Use::reads(&again), Use::writes(dest, &update, None)])]), "and is updated on");
}

/// A title list and its host list, through the calls of the title's builder.
struct Recorded(crate::test_child::WaitingList);

impl Recorded {
    fn new() -> Self {
        Self(crate::test_child::WaitingList::new())
    }

    fn this(&self) -> usize {
        self.0.this() as usize
    }

    fn with<R>(&self, f: impl FnOnce(&HostList) -> R) -> R {
        crate::list::with_recording(self.0.this(), |list, _| f(list)).expect("ours")
    }

    /// Builds of (destination, top, flags, geometry).
    fn builds(&self, builds: &[(u64, bool, u32, &[u8; 56])]) {
        let descs: Vec<u8> = builds.iter().flat_map(|&(dest, top, flags, geometry)| super::super::tests::batch_desc(dest, top, flags, u32::from(!top), geometry.as_ptr() as u64, 0, 0, 0)).collect();
        built(self.this(), builds.len() as u32, descs.as_ptr());
    }

    fn sent(&self) {
        self.with(|list| {
            refuse_lost(&[list]);
            assert_eq!(list.fault_with(None), None);
            sent(&[list]);
        });
    }

    fn refused(&self) {
        self.with(never_ran);
    }
}

/// The backend under the calls of the title's builder, for the rest of the process.
fn titles_calls() -> &'static super::super::tests::MockRtBackend {
    let caps = vesuvite_gpu_abi::DeviceCapabilities { raytracing_tier: 11, rt_position_fetch: true, ..Default::default() };
    let mock = Box::new(super::super::tests::MockRtBackend::new(caps));
    let backend: *const super::super::tests::MockRtBackend = &*mock;
    crate::backend::install_backend(mock);
    crate::bvh::hooked_for_test();
    assert!(ready().is_some());
    // SAFETY: installed for good.
    unsafe { &*backend }
}

/// Lists the title records and then drops or records anew.
#[test]
fn a_list_never_sent_leaves_what_the_memory_has() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_UNRUN", "rt::linux::unrun::tests::a_list_never_sent_leaves_what_the_memory_has", |_| ()) {
        return;
    }
    let backend = titles_calls();
    backend.build_size.store(1024, Ordering::Relaxed);
    let one = super::super::tests::geometry_desc(0, 0, 6, 0, 0, 0, 0x7777_0000, 12);
    let mut other = one;
    // Opaque.
    other[4] = 1;
    let room = || block(1024, |_| 0);
    let now = |dest: u64| stands(dest).expect("stands");
    let same = |dest: u64, s: &Arc<Structure>| stands(dest).is_some_and(|now| Arc::ptr_eq(&now, s));
    let records = |builds: &[(u64, bool, u32, &[u8; 56])]| {
        let list = Recorded::new();
        list.builds(builds);
        list
    };
    let traces = |s: &Arc<Structure>| {
        let list = Recorded::new();
        list.with(|l| {
            l.uses_structure(Use::reads(s));
            l.hold(Box::new(s.clone()));
        });
        list
    };
    // A bottom level of each geometry, or a top level, in one memory all the time.
    for (top, first, second) in [(true, &one, &one), (false, &one, &one), (false, &one, &other)] {
        let dest = room();
        // Nothing ran there yet.
        let a = records(&[(dest, top, 0, first)]);
        a.0.resets(true);
        assert!(stands(dest).is_none());
        // Never sent, and another is.
        a.builds(&[(dest, top, 0, first)]);
        let b = records(&[(dest, top, 0, second)]);
        let good = now(dest);
        b.sent();
        let copy = room();
        let c = Recorded::new();
        copied(c.this(), copy, dest, 0);
        let copied = now(copy);
        a.0.resets(true);
        assert!(same(dest, &good) && same(copy, &copied), "the build that ran, and what was recorded from it");
        c.sent();
        traces(&good).sent();
        let (names, instances) = (Recorded::new(), table(&[&good]));
        names.with(|l| l.uses_structure(Use::names(&instances)));
        names.sent();
        assert_eq!(rows(&instances), [good.gpu]);
        // The next frame's, never sent: the one of before stands again, and is traced and copied.
        for list in [&a, &Recorded::new()] {
            list.builds(&[(dest, top, 0, first)]);
            assert!(!same(dest, &good));
            list.0.resets(true);
            assert!(same(dest, &good), "the frame of before");
        }
        // Two lists ahead on what stands, let go in either order; then one of them sent.
        for order in [[0, 1], [1, 0]] {
            let lists = [first, second].map(|geometry| records(&[(dest, top, 0, geometry)]));
            let [_, last] = &lists;
            let of_last = now(dest);
            lists[order[0]].0.resets(true);
            assert_eq!(same(dest, &of_last), order[0] == 0, "{last}", last = last.this());
            assert!(stands(dest).is_some(), "what the other list builds");
            lists[order[1]].0.resets(true);
            assert!(same(dest, &good), "what the memory has, order {order:?}");
        }
        let ahead = records(&[(dest, top, 0, second)]);
        let of_ahead = now(dest);
        records(&[(dest, top, 0, first)]).0.resets(true);
        assert!(same(dest, &of_ahead), "its list still waits");
        ahead.sent();
        assert!(same(dest, &of_ahead));
        traces(&of_ahead).sent();
        let good = of_ahead;
        // Twice in one list, and sent after a list of another geometry was let go.
        let twice = records(&[(dest, top, 0, first)]);
        twice.builds(&[(dest, top, 0, second)]);
        drop(twice);
        assert!(stands(dest).is_some_and(|s| Arc::ptr_eq(&s.owned, &good.owned) && s.blas_sigs == good.blas_sigs));
        traces(&now(dest)).sent();
    }
    // What was recorded from one that never ran is refused, and leaves the table.
    let (dest, copy) = (room(), room());
    records(&[(dest, false, 0, &one)]).sent();
    let a = records(&[(dest, false, 0, &other)]);
    let c = Recorded::new();
    copied(c.this(), copy, dest, 0);
    assert!(stands(copy).is_some());
    let t = traces(&now(dest));
    a.0.resets(true);
    assert!(stands(copy).is_none() && stands(dest).is_some_and(|s| !s.owned.memory.is_lost()));
    for list in [&c, &t] {
        list.with(|l| {
            refuse_lost(&[l]);
            assert_eq!(l.fault_with(None), Some(RecordFault::StructureLost));
        });
    }
}

/// The title's own calls: what they build and read is noted, and what the layer builds again is recorded.
#[test]
fn the_titles_builds_and_copies_outlive_a_refused_list() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_UNRUN", "rt::linux::unrun::tests::the_titles_builds_and_copies_outlive_a_refused_list", |_| ()) {
        return;
    }
    let backend = titles_calls();
    let pieces = crate::pieces::buffers_for_test::live_pieces(PIECES, 1);
    // Of no triangles, so that nothing of them is read; the first lies in a piece, the other in memory that may change.
    let [still, moving] = [pieces[0], 0x7777_0000].map(|vb| super::super::tests::geometry_desc(0, 0, 6, 0, 0, 0, vb, 12));
    let room = |bytes: u64| block(bytes, |_| 0);
    backend.build_size.store(1024, Ordering::Relaxed);
    const UPDATES: u32 = ALLOW_UPDATE | ALLOW_COMPACTION;

    // A moving bottom level, compacted, then updated in the smaller room each frame.
    let (source, compact, top) = (room(1024), room(256), room(1024));
    let frame = Recorded::new();
    frame.builds(&[(source, false, UPDATES, &moving)]);
    let compacts = |source: u64| {
        // As the card and the title do: a compacted size, asked for.
        let was = stands(source).unwrap_or_else(|| panic!("refused: {:?}", REFUSALS.each_ref().map(|n| n.load(Ordering::Relaxed))));
        was.compacted.store(256, Ordering::Release);
    };
    compacts(source);
    copied(frame.this(), compact, source, 1);
    frame.builds(&[(top, true, 0, &moving)]);
    frame.sent();
    let update = |list: &Recorded, dest| list.builds(&[(dest, false, ALLOW_UPDATE | PERFORM_UPDATE, &moving)]);
    let place = |dest| stands(dest).map(|s| s.gpu);
    let there = place(compact).expect("in the smaller room");
    // Each way a shader gets a top level.
    let heap = DescHeapHandle(std::num::NonZeroU64::new(1).unwrap());
    let ways: [fn(&HostList, u64, DescHeapHandle); 3] = [
        |list, top, _| assert!(super::super::structure(list, Some(top), "", 0).is_some()),
        |list, top, _| assert!(super::super::structure_bda(list, Some(top), "", 0).is_some()),
        |list, top, heap| drop(super::super::show_on(list, top, heap, 0)),
    ];
    let traces = ways.map(|way| {
        let traces = Recorded::new();
        traces.with(|list| way(list, top, heap));
        traces
    });
    let next = Recorded::new();
    update(&next, compact);
    next.builds(&[(top, true, 0, &moving)]);
    next.refused();
    assert_eq!(place(compact), Some(there), "the pose of before");
    assert!(stands(top).is_none());
    for traces in &traces {
        traces.with(|list| {
            refuse_lost(&[list]);
            assert_eq!(list.fault_with(None), Some(RecordFault::StructureLost), "it traces the top level that is lost");
        });
    }
    let next = Recorded::new();
    update(&next, compact);
    assert!(stands(compact).is_some_and(|s| s.made_from.is_some()), "an update as ever");
    next.sent();

    // Its compaction is refused: the next update builds it whole, and there is no room for that in the title's.
    let (source, compact) = (room(1024), room(256));
    let frame = Recorded::new();
    frame.builds(&[(source, false, UPDATES, &moving)]);
    frame.sent();
    compacts(source);
    let copy = Recorded::new();
    copied(copy.this(), compact, source, 1);
    copy.builds(&[(top, true, 0, &moving)]);
    copy.refused();
    assert!(stands(compact).is_none() && stands(source).is_some());
    let next = Recorded::new();
    update(&next, compact);
    assert!(stands(compact).is_some_and(|s| s.made_from.is_none()) && homes().contains_key(&compact), "in the layer's own memory");
    next.sent();
    let next = Recorded::new();
    update(&next, compact);
    assert!(stands(compact).is_some_and(|s| s.made_from.is_some()));
    next.sent();

    // A list the title records and never sends: what it builds is not there either.
    let unsent = room(1024);
    let list = Recorded::new();
    list.builds(&[(unsent, false, 0, &moving)]);
    assert!(stands(unsent).is_some());
    list.0.resets(true);
    assert!(stands(unsent).is_none(), "recorded anew");
    list.builds(&[(unsent, false, 0, &moving)]);
    drop(list);
    assert!(stands(unsent).is_none(), "let go");
    let list = Recorded::new();
    list.builds(&[(unsent, false, 0, &moving)]);
    list.sent();
    list.0.resets(true);
    assert!(stands(unsent).is_some_and(|s| !s.owned.memory.is_lost()), "sent, then recorded anew");

    // A still one that never ran, while a list that may name it is recorded already.
    let dest = room(1024);
    let frame = Recorded::new();
    frame.builds(&[(dest, false, 0, &still)]);
    let gpu = place(dest).unwrap();
    let ahead = Recorded::new();
    let ahead_top = room(1024);
    let instance = [0u8; 64];
    let header = super::super::tests::batch_desc(ahead_top, true, 0, 1, instance.as_ptr() as u64, 0, 0, 0);
    built(ahead.this(), 1, header.as_ptr());
    let instances = BLAS_TABLE.lock().unwrap().clone().expect("made for the top level with an instance");
    assert!(rows(&instances).contains(&gpu));
    frame.refused();
    ahead.sent();
    assert!(!rows(&instances).contains(&gpu) && rows(&instances).contains(&0), "its row is emptied");
    assert!(stands(dest).is_none());
    // The next top level brings it back, as soon as there is memory.
    backend.no_structures.store(true, Ordering::Relaxed);
    Recorded::new().builds(&[(top, true, 0, &still)]);
    assert!(stands(dest).is_none());
    backend.no_structures.store(false, Ordering::Relaxed);
    TRY_AT.store(0, Ordering::Relaxed);
    // The title drops the list that brings it back, and does not know what else was on it.
    let dropped = Recorded::new();
    dropped.builds(&[(top, true, 0, &still)]);
    assert!(stands(dest).is_some());
    drop(dropped);
    assert!(stands(dest).is_none());
    // The title lets go of the memory while it is built, and puts one of its own there: that stays.
    let (batch, asked) = super::again(&[BatchEntry::Build { dest: top, h: Header { top: true, flags: 0, count: 0, descs: 0 }, source: 0, posts: Vec::new() }]);
    assert_eq!(batch.len(), 1);
    asked.0[0].1.let_go.store(true, Ordering::Release);
    let own = Recorded::new();
    own.builds(&[(dest, false, 0, &moving)]);
    built_again(&asked);
    assert!(stands(dest).is_some(), "the title's own");
    drop(own);
    asked.0[0].1.let_go.store(false, Ordering::Release);
    wanted(dest, Some(asked.0[0].1.recipe.clone()));
    let again = Recorded::new();
    again.builds(&[(top, true, 0, &still)]);
    // Named by a list recorded later and sent before.
    let sooner = Recorded::new();
    built(sooner.this(), 1, header.as_ptr());
    let instances = BLAS_TABLE.lock().unwrap().clone().unwrap();
    let gpu = place(dest).unwrap();
    assert!(rows(&instances).contains(&gpu));
    sooner.sent();
    assert!(!rows(&instances).contains(&gpu), "not built yet");
    again.sent();
    assert!(stands(dest).is_some_and(|s| !s.owned.memory.is_lost()));
    assert!(stands(dest).is_some_and(|s| s.recipe.is_some()));
    assert_eq!(WANTED_NOW.load(Ordering::Relaxed), 0);
}

#[test]
fn a_size_the_card_never_wrote_reads_as_the_full_size() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_UNRUN", "rt::linux::unrun::tests::a_size_the_card_never_wrote_reads_as_the_full_size", |_| ()) {
        return;
    }
    let card = Card::new();
    let mut slots = [0u64, 0, 1024];
    let post = Arc::new(PostBuild { buf: BufferId::from_parts(0x5AFF, 1), data: slots.as_mut_ptr().cast_const() });
    let mut title = [7u64; 3];
    let to: [usize; 3] = std::array::from_fn(|i| &raw mut title[i] as usize);
    let dest = 0x6_8400_0000;
    drop(list(34, (0..3).map(|i| Use::size(to[i], &post, i as u32)).collect()));
    assert_eq!(title, [7; 3], "a list never sent writes nothing to the title");
    let mut waits = Arc::into_inner(structure(32, false, None)).unwrap();
    (waits.size, waits.post) = (8192, Some((post.clone(), 1)));
    let waits = list(30, vec![Use::writes(dest + 0x1000, &Arc::new(waits), None)]);
    let lost = refused(list(31, vec![Use::writes(dest, &structure(31, false, None), Some(&(post.clone(), 0)))]));
    assert!(!card.runs(&[&lost]));
    assert_eq!(unsafe { post.data.read_volatile() }, 4096, "a list that copies it later gives the title the full size");
    let sizes = (0..3).map(|i| Use::size(to[i], &post, i as u32)).collect();
    assert!(!card.runs(&[&refused(list(33, sizes))]));
    let read: [u64; 3] = std::array::from_fn(|i| unsafe { (to[i] as *const u64).read_volatile() });
    assert_eq!(read, [4096, 8192, 1024], "lost, not yet run, and written by the card");
    drop(waits);
}

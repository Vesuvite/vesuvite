//! A shader reaches the view the title names, at the byte it names: table entries pushed and in memory, picks, joins, strides,
//! starts, twins. What has no form is refused by name.
use super::super::super::super::host::DescFlags;
use super::super::super::super::wave::build::{Build, args, cmp_lt, edge_id};
use super::world::{OUT, OUT_VIEW, Place, ROOT, Shows, World, entry, load, made, plan, raw, root, settle, store};
use super::*;
use vesuvite_gpu_abi::interface::{NULL_PLACE, VIEW_HEAP_PLACES};
use vesuvite_gpu_abi::push_plan::What;

const PERSISTENT: Place = (Some(0), 7);
const TRANSIENT: Place = (Some(1), 5);
const PICKED: Place = (None, 1000);

fn none(_: &mut Module, _: &mut V2Options, _: &mut RouteRequest) {}

fn view(at: Place, address: u64, size: u32, stride: u32) -> (Place, Shows) {
    (at, Shows::Memory { address, size, stride })
}

fn lane(b: &mut Build) -> ValueId {
    b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)))
}

fn number(b: &mut Build, k: u32) -> ValueId {
    b.value(0, Ty::U32, Op::Bits(k.into()))
}

fn pick(b: &mut Build, index: ValueId, kind: ResourceType) -> ValueId {
    b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Heap { index, kind }))
}

fn at(index: Option<ValueId>, offset: Option<ValueId>, constant: i32) -> Address {
    Address::Offset { index, offset, soffset: None, constant }
}

/// Runs `b` over `world` in some lanes: each reads the dwords `reads` names (view, first byte, how many) and writes `writes`.
fn does(b: Build, world: &World, what: &str, reads: impl Fn(u64) -> Vec<(Place, u64, u64)>, writes: impl Fn(u64) -> Vec<(Place, u64, u32)>) -> WavePlan {
    let plan = made(b, world.k_high, none);
    for lane in [0, 3, 31] {
        let did = world.records(&plan, lane);
        let mut read: Vec<(Place, u64)> = reads(lane).into_iter().flat_map(|(place, byte, n)| world.read(place, byte, n)).collect();
        (read.sort_unstable(), read.dedup());
        assert!(!read.is_empty() && !did.writes.is_empty(), "{what}: lane {lane} does nothing");
        assert_eq!((did.reads, did.writes), (read, writes(lane)), "{what}, lane {lane}");
    }
    plan
}

/// [`does`] of a program that copies `n` dwords from where `from` says to the front of the output.
fn copies(b: Build, world: &World, what: &str, n: u64, from: impl Fn(u64) -> (Place, u64)) -> WavePlan {
    let read = |lane| { let (place, byte) = from(lane); vec![(place, byte, n)] };
    does(b, world, what, read, |lane| { let (place, byte) = from(lane); world.copied(place, byte, n, 0) })
}

/// Loads, stores and atomics by index, offset and constant, of views that start anywhere on their descriptor's 16 bytes.
#[test]
fn raw_accesses_reach_the_bytes_they_name() {
    for place in [PERSISTENT, TRANSIENT] {
        for start in [0u64, 4, 8, 12] {
            for (indexed, k_high) in [(false, 0), (true, 0), (true, 5)] {
                let mut b = Build::cs(Width::W32, [32, 1, 1]);
                let (l, two) = (lane(&mut b), number(&mut b, 2));
                let bytes = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[l, two])));
                let srv = entry(&mut b, place.0.unwrap(), place.1, ResourceType::Srv);
                let uav = entry(&mut b, 1, 9, ResourceType::Uav);
                let address = |constant| at(indexed.then_some(l), (!indexed).then_some(bytes), constant);
                let words = load(&mut b, srv, Ty::V(Scalar::U32, 3), 4, |a| a.address = address(4));
                b.effect(0, |after| raw(after, MemOp::Store, uav, 0, &[words], None, |a| a.address = address(16)));
                b.effect(0, |after| raw(after, MemOp::Atomic { op: AtomicOp::Add, returns: false }, uav, 0, &[l], None, |a| a.address = address(8)));
                store(&mut b, l, 0);
                let views = [OUT_VIEW, view(place, 0x2134_5670 + start, 4096, 20), view((Some(1), 9), 0xF_4000_0000 + start, 4096, 48)];
                let world = World { views: views.to_vec(), k_high };
                let uav = (Some(1), 9);
                let element = |lane: u64, stride: u64| lane * if indexed { stride } else { 4 };
                let writes = |lane: u64| {
                    let words = (0..3).map(|k| (uav, element(lane, 48) + 16 + 4 * k, world.word(place, element(lane, 20) + 4 + 4 * k)));
                    words.chain([(uav, element(lane, 48) + 8, lane as u32), (OUT, 0, lane as u32)]).collect()
                };
                does(b, &world, &format!("{place:?} from {start}, by index: {indexed}"), |lane| vec![(place, element(lane, 20) + 4, 3)], writes);
            }
        }
    }
}

/// A view may start 13 bytes into its descriptor: the start is added before the dword is cut.
#[test]
fn a_view_that_starts_off_4_bytes_keeps_its_bytes() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let srv = entry(&mut b, 1, TRANSIENT.1, ResourceType::Srv);
    let word = load(&mut b, srv, Ty::U32, 7, |_| {});
    store(&mut b, word, 0);
    let records = made(b, 0, none);
    let world = World::of(&[OUT_VIEW, view(TRANSIENT, 0x2134_567D, 64, 1)]);
    // Byte 7 of the view is byte 20 of the descriptor.
    assert_eq!(world.records(&records, 0).writes, [(OUT, 0, world.word(TRANSIENT, 7))]);
}

/// The slot, the stride and the start of a view picked by the lane's own number, and of one at a literal place.
#[test]
fn a_pick_reads_its_record_in_the_heap() {
    for literal in [true, false] {
        for constants in [true, false] {
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let (l, k) = (lane(&mut b), number(&mut b, PICKED.1));
            let index = if literal { k } else { b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l, k]))) };
            let picked = pick(&mut b, index, if constants { ResourceType::Cbv } else { ResourceType::Srv });
            let words = load(&mut b, picked, Ty::V(Scalar::U32, 2), 8, |a| if !constants { a.address = at(Some(l), None, 8) });
            store(&mut b, words, 0);
            let start = if constants { 0 } else { 4 };
            let mut views = vec![OUT_VIEW];
            views.extend([0, 3, 31].map(|lane| view((None, PICKED.1 + lane), 0x2200_0000 + u64::from(lane) * 0x2000 + start, 8192, 16 + 4 * lane)));
            let world = World::of(&views);
            let from = |lane: u64| {
                let picked = if literal { 0 } else { lane };
                ((None, PICKED.1 + picked as u32), 8 + if constants { 0 } else { lane * (16 + 4 * picked) })
            };
            // The two dwords of the constants share a row.
            let read = |lane| { let (place, byte) = from(lane); vec![if constants { (place, 0, 4) } else { (place, byte, 2) }] };
            let write = |lane| { let (place, byte) = from(lane); world.copied(place, byte, 2, 0) };
            let records = does(b, &world, &format!("literal: {literal}, constants: {constants}"), read, write);
            let words = &plan(&records).words;
            assert!(words.iter().all(|w| w.entry == 40), "a pick is no table entry: {words:?}");
        }
    }
}

/// The program declares no stride of what it picks, so it takes the view's: of a constant view a row, as the host writes it into the record.
#[test]
fn a_constant_view_that_is_picked_is_read_by_rows() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let (l, k, one) = (lane(&mut b), number(&mut b, PICKED.1), number(&mut b, 1));
    let element = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l, one])));
    let picked = pick(&mut b, k, ResourceType::Srv);
    let word = load(&mut b, picked, Ty::U32, 4, |a| a.address = at(Some(element), None, 4));
    store(&mut b, word, 0);
    let world = World::of(&[OUT_VIEW, view(PICKED, 0x2200_0100, 1024, vesuvite_gpu_abi::CONSTANT_STRIDE)]);
    copies(b, &world, "constants", 1, |lane| (PICKED, 16 * (lane + 1) + 4));
}

/// Places behind the heap are the title's own memory; they show nothing.
#[test]
fn a_pick_outside_the_heap_reads_zeros() {
    for index in [VIEW_HEAP_PLACES - 1, VIEW_HEAP_PLACES, NULL_PLACE, u32::MAX - 31] {
        for literal in [true, false] {
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let (l, k) = (lane(&mut b), number(&mut b, index));
            let index = if literal { k } else { b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l, k]))) };
            let picked = pick(&mut b, index, ResourceType::Srv);
            let word = load(&mut b, picked, Ty::U32, 0, |_| {});
            store(&mut b, word, 0);
            let records = made(b, 0, none);
            for lane in [0, 31] {
                assert_eq!(World::of(&[OUT_VIEW]).records(&records, lane).writes, [(OUT, 0, 0)], "{index:?}, lane {lane}");
            }
        }
    }
}

/// A view chosen from a table entry and a pick keeps slot, start and stride of the one taken.
#[test]
fn a_chosen_view_keeps_its_stride_and_start() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let (l, two, k) = (lane(&mut b), number(&mut b, 2), number(&mut b, PICKED.1));
    let low = b.value(0, Ty::BOOL, cmp_lt(l, two));
    let (table, picked) = (entry(&mut b, 1, TRANSIENT.1, ResourceType::Srv), pick(&mut b, k, ResourceType::Srv));
    let chosen = b.value(0, Ty::Desc(DescKind::Buffer), Op::Select { condition: low, yes: table, no: picked });
    let word = load(&mut b, chosen, Ty::U32, 4, |a| a.address = at(Some(l), None, 4));
    store(&mut b, word, 0);
    let world = World::of(&[OUT_VIEW, view(TRANSIENT, 0x2134_5674, 1024, 24), view(PICKED, 0x3134_567C, 1024, 12)]);
    copies(b, &world, "select", 1, |lane| if lane < 2 { (TRANSIENT, 24 * lane + 4) } else { (PICKED, 12 * lane + 4) });
}

/// The same through a branch, whose join may also have an arm without a view.
#[test]
fn a_view_joined_from_two_blocks_keeps_its_stride_and_start() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let (l, two, k) = (lane(&mut b), number(&mut b, 2), number(&mut b, PICKED.1));
    let low = b.value(0, Ty::BOOL, cmp_lt(l, two));
    let (table, picked) = (entry(&mut b, 1, TRANSIENT.1, ResourceType::Srv), pick(&mut b, k, ResourceType::Srv));
    let [yes, no, join] = [(); 3].map(|_| b.block());
    b.branch(0, low, yes, no);
    for arm in [yes, no] {
        b.effect_phi(arm);
        b.jump(arm, join);
    }
    b.effect_phi(join);
    let chosen = ValueId(b.m.values.len() as u32);
    let arms = vec![(edge_id(yes, 0), DescriptorArm::Bound(table)), (edge_id(no, 0), DescriptorArm::Bound(picked))];
    b.m.values.push(Value { offset: 0, ty: Ty::Desc(DescKind::Buffer), op: Op::DescriptorPhi(arms), guard: None });
    b.m.blocks[join].instructions.insert(1, chosen);
    let got = b.effect(join, |after| raw(after, MemOp::Load, chosen, 4, &[], Some(Ty::U32), |a| a.address = at(Some(l), None, 4)));
    let word = b.value(join, Ty::U32, Op::Loaded(EffectId(got)));
    let out = entry(&mut b, 1, OUT.1, ResourceType::Uav);
    b.effect(join, |after| raw(after, MemOp::Store, out, 0, &[word], None, |_| {}));
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(yes))], no: vec![StructuredNode::Block(BlockId(no))], merge: BlockId(join) },
        StructuredNode::Return(BlockId(join)),
    ];
    let world = World::of(&[OUT_VIEW, view(TRANSIENT, 0x2134_5674, 1024, 24), view(PICKED, 0x3134_567C, 1024, 12)]);
    copies(b, &world, "phi", 1, |lane| if lane < 2 { (TRANSIENT, 24 * lane + 4) } else { (PICKED, 12 * lane + 4) });
}

/// A table entry named by one of two literals is one of two entries.
#[test]
fn an_index_chosen_from_literals_names_each_of_them() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let (l, two, near, far) = (lane(&mut b), number(&mut b, 2), number(&mut b, 5), number(&mut b, 6));
    let low = b.value(0, Ty::BOOL, cmp_lt(l, two));
    let index = b.value(0, Ty::U32, Op::Select { condition: low, yes: near, no: far });
    let table = ResourceProvenance::Table { slot: 1, index, kind: ResourceType::Srv, bounds: TableBounds::Header };
    let chosen = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(table));
    let word = load(&mut b, chosen, Ty::U32, 4, |a| a.address = at(Some(l), None, 4));
    store(&mut b, word, 0);
    let world = World::of(&[OUT_VIEW, view(TRANSIENT, 0x2134_5674, 1024, 24), view((Some(1), 6), 0x3134_567C, 1024, 12)]);
    let records = copies(b, &world, "index", 1, |lane| if lane < 2 { (TRANSIENT, 24 * lane + 4) } else { ((Some(1), 6), 12 * lane + 4) });
    assert_eq!(plan(&records).words.iter().map(|w| w.entry).collect::<Vec<_>>(), [5, 6, 40]);
}

/// Bytes of a root view by offset and constant, a half word among them.
#[test]
fn a_root_view_is_read_by_its_address() {
    for k_high in [0, 3] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let (l, two, k) = (lane(&mut b), number(&mut b, 2), number(&mut b, 48));
        let bytes = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[l, two])));
        let view_of = root(&mut b);
        let words = load(&mut b, view_of, Ty::V(Scalar::U32, 3), 20, |a| a.address = Address::Offset { index: None, offset: Some(bytes), soffset: Some(k), constant: 20 });
        let fixed = load(&mut b, view_of, Ty::V(Scalar::U32, 4), 32, |a| a.space = MemSpace::Scalar);
        let byte = load(&mut b, view_of, Ty::U32, 7, |a| a.flags.byte = true);
        store(&mut b, words, 0);
        store(&mut b, fixed, 16);
        store(&mut b, byte, 32);
        let world = World { views: vec![OUT_VIEW, view(ROOT, 0x15_8000_0010, 4096, 1)], k_high };
        let writes = |lane: u64| [world.copied(ROOT, 4 * lane + 68, 3, 0), world.copied(ROOT, 32, 4, 16), vec![(OUT, 32, world.word(ROOT, 4) >> 24)]].concat();
        does(b, &world, "root view", |lane| vec![(ROOT, 4 * lane + 68, 3), (ROOT, 32, 4), (ROOT, 4, 1)], writes);
    }
}

/// The title checks fixed offsets of a root view against the 2^32 - 1 records it gives it: nothing is left to compare. A check
/// that says no stays one.
#[test]
fn the_titles_check_of_a_fixed_offset_folds() {
    for (records, reads) in [(u32::MAX, true), (16, false)] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let [low, high] = [records, 0].map(|k| number(&mut b, k));
        let offset = b.value(0, Ty::U64, Op::Bits(32));
        let end = b.value(0, Ty::U64, Op::Compose(vec![low, high]));
        let inside = b.value(0, Ty::BOOL, cmp_lt(offset, end));
        let view_of = root(&mut b);
        let word = load(&mut b, view_of, Ty::U32, 32, |a| a.guard = Some(inside));
        store(&mut b, word, 0);
        let records = made(b, 0, none);
        let guarded = records.module().values.iter().any(|v| matches!(&v.op, Op::Mem(a) if a.op == MemOp::Load && a.guard.is_some()));
        assert_eq!(guarded, !reads);
        let world = World::of(&[OUT_VIEW, view(ROOT, 0x15_8000_0000, 4096, 1)]);
        assert_eq!(world.records(&records, 0).writes, [(OUT, 0, if reads { world.word(ROOT, 32) } else { 0 })]);
    }
}

/// A lane left out may hold any offset, and nobody checks it: it must not read at all.
#[test]
fn a_lane_left_out_does_not_read_a_root_view() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let (l, two, wild) = (lane(&mut b), number(&mut b, 2), number(&mut b, 0x7FFF_0000));
    let low = b.value(0, Ty::BOOL, cmp_lt(l, two));
    let bytes = b.value(0, Ty::U32, Op::Select { condition: low, yes: two, no: wild });
    let view_of = root(&mut b);
    let word = load(&mut b, view_of, Ty::U32, 0, |a| {
        a.address = at(None, Some(bytes), 0);
        a.guard = Some(low);
    });
    store(&mut b, word, 0);
    let records = made(b, 0, none);
    let world = World::of(&[OUT_VIEW, view(ROOT, 0x15_8000_0000, 4096, 1)]);
    assert_eq!(world.records(&records, 0).writes, [(OUT, 0, world.word(ROOT, 0))]);
    let left_out = world.records(&records, 9);
    assert_eq!((left_out.writes, left_out.reads), (vec![(OUT, 0, 0)], vec![]));
}

/// The halves of a pair each have their own view, start and stride.
#[test]
fn lane_pairs_reach_the_bytes_of_both_halves() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let (l, k, two) = (lane(&mut b), number(&mut b, PICKED.1), number(&mut b, 2));
    let index = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l, k])));
    let bytes = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[l, two])));
    let picked = pick(&mut b, index, ResourceType::Srv);
    let word = load(&mut b, picked, Ty::U32, 4, |a| a.address = at(Some(l), None, 4));
    let out = entry(&mut b, 1, OUT.1, ResourceType::Uav);
    b.effect(0, |after| raw(after, MemOp::Store, out, 0, &[word], None, |a| a.address = at(None, Some(bytes), 0)));
    let m = b.m;
    let records = lane_pairs_routed(m.values, |m, o, _| settle(m, o, 0));
    let mut views = vec![OUT_VIEW];
    views.extend((0..128).map(|lane| view((None, PICKED.1 + lane), 0x2200_0000 + u64::from(lane) * 0x1004, 4096, 4 + 4 * (lane % 4))));
    let world = World::of(&views);
    for lane in [0, 7, 31] {
        let halves = [lane, lane + 32].map(|l| ((None, PICKED.1 + l as u32), l * (4 + 4 * (l % 4)) + 4));
        let did = world.records(&records, lane);
        assert_eq!(did.reads, halves, "lane {lane}");
        assert_eq!(did.writes, [0, 1].map(|half| (OUT, 4 * (lane + 32 * half), world.word(halves[half as usize].0, halves[half as usize].1))), "lane {lane}");
    }
}

/// A shader that writes buffers and has a device barrier may still read what it never writes through a plain view.
#[test]
fn a_plain_view_stays_plain() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let l = lane(&mut b);
    let srv = entry(&mut b, 1, TRANSIENT.1, ResourceType::Srv);
    let word = load(&mut b, srv, Ty::U32, 0, |a| a.address = at(Some(l), None, 0));
    store(&mut b, word, 0);
    let plain = |p: &WavePlan| p.host().mem_meta.mem_plan.values().filter(|plan| plan.relaxed_view.is_some()).count();
    let records = made(b, 0, none);
    assert_eq!(plain(&records), 1);
    let uniform = |p: &WavePlan| {
        let slots = p.module().values.iter().filter_map(|v| match &v.op {
            Op::Mem(a) => match a.address {
                Address::BufferSlot { slot, .. } => Some(p.host().mem_meta.desc_flags[slot.index()].contains(DescFlags::UNIFORM_SLOT)),
                _ => None,
            },
            _ => None,
        });
        slots.collect::<Vec<_>>()
    };
    assert_eq!(uniform(&records), [true; 2]);
}

/// The highest root slot goes to memory whole when a stage asks for more words than it has; the rest is pushed.
#[test]
fn a_table_that_does_not_fit_is_read_in_memory_whole() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let mut views = vec![OUT_VIEW];
    for k in 0..70u32 {
        // 60 entries of table 1 and 10 constants of it, 2 words each: more than 64 words.
        let constants = k >= 60;
        let place = 100 + k;
        let view_of = entry(&mut b, 1, place, if constants { ResourceType::Cbv } else { ResourceType::Srv });
        let word = load(&mut b, view_of, Ty::U32, 16, |a| if constants { a.space = MemSpace::Scalar });
        store(&mut b, word, 4 * k as i32);
        views.push(view((Some(1), place), 0x2134_5000 + u64::from(k) * 0x100, 256, 4));
    }
    let m = b.m;
    let p = compute_with(m.values.clone(), |into, o, _| {
        into.blocks = m.blocks.clone();
        settle(into, o, 0);
    });
    let plan = plan(&p);
    assert_eq!((plan.words.len(), plan.persistent, plan.left_in_memory), (10, None, 71), "only checks, and the output view");
    assert!(plan.words.iter().all(|w| w.what == What::Check { end: 20 }));
    let world = World::of(&views);
    let wrote = world.records(&p, 0).writes;
    for (k, wrote) in wrote.iter().enumerate() {
        assert_eq!(*wrote, (OUT, 4 * k as u64, world.word((Some(1), 100 + k as u32), 16)));
    }
    assert_eq!(wrote.len(), 70);
}

/// What the interface has no form for, by the name it is refused with.
#[test]
fn what_has_no_form_is_refused_by_name() {
    let descriptor = |b: &mut Build, p| b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(p));
    let refusal = |make: &dyn Fn(&mut Build)| {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        make(&mut b);
        let m = b.m;
        let made = try_compute_with(m.values.clone(), |into, o, _| {
            into.blocks = m.blocks.clone();
            settle(into, o, 0);
        });
        match made {
            Err(V2Error::Refused(r)) => r.obligation,
            Err(e) => panic!("{e:?}"),
            Ok(_) => "",
        }
    };
    let read = |b: &mut Build, view: ValueId| {
        let word = load(b, view, Ty::U32, 0, |_| {});
        store(b, word, 0);
    };
    let root_of = |kind| ResourceProvenance::Root { slot: 2, kind };
    assert_eq!(refusal(&|b| { let v = entry(b, 1, 5, ResourceType::Srv); read(b, v) }), "");
    assert_eq!(
        refusal(&|b| {
            let index = lane(b);
            let v = descriptor(b, ResourceProvenance::Table { slot: 1, index, kind: ResourceType::Srv, bounds: TableBounds::Header });
            read(b, v)
        }),
        "records: table entry at a computed index"
    );
    assert_eq!(refusal(&|b| { let v = entry(b, 1, 65_536, ResourceType::Srv); read(b, v) }), "records: table entry past 65,535");
    assert_eq!(refusal(&|b| { let v = descriptor(b, root_of(ResourceType::Srv)); read(b, v) }), "");
    assert_eq!(
        refusal(&|b| {
            let (v, l) = (descriptor(b, root_of(ResourceType::Srv)), lane(b));
            let word = load(b, v, Ty::U32, 0, |a| a.address = at(Some(l), None, 0));
            store(b, word, 0);
        }),
        "records: root view read by index or by format"
    );
    assert_eq!(refusal(&|b| { let v = descriptor(b, root_of(ResourceType::Cbv)); read(b, v) }), "records: root view used as constants");
    assert_eq!(
        refusal(&|b| {
            let (v, l) = (descriptor(b, root_of(ResourceType::Uav)), lane(b));
            b.effect(0, |after| raw(after, MemOp::Store, v, 0, &[l], None, |_| {}));
        }),
        "records: root view that is written"
    );
    assert_eq!(
        refusal(&|b| {
            let address = b.value(0, Ty::U64, Op::Bits(0x1000));
            let l = lane(b);
            b.effect(0, |after| super::super::super::super::wave::build::global_store(after, address, l));
        }),
        "records: memory at an address read from data"
    );
    for word in [DescWord::BufferRecords, DescWord::BufferAddress(1)] {
        assert_eq!(
            refusal(&|b| {
                let v = descriptor(b, root_of(ResourceType::Srv));
                let fact = b.value(0, Ty::U32, Op::DescWord { desc: v, word });
                store(b, fact, 0);
            }),
            "records: size or address of a root view read as data"
        );
    }
}

/// How many records a view has and where the title put it, read as data: of entries, joins of them, picks; 0 for what is no buffer.
#[test]
fn facts_of_a_view_are_what_the_title_wrote() {
    let words = [DescWord::BufferRecords, DescWord::BufferAddress(0), DescWord::BufferAddress(1)];
    for k_high in [0, 3] {
        for (what, facts) in [("persistent", &words[..]), ("transient", &words), ("select", &words), ("pick", &words[..1]), ("literal pick", &words[..1])] {
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let (l, two, k) = (lane(&mut b), number(&mut b, 2), number(&mut b, PICKED.1));
            let desc = match what {
                "persistent" => entry(&mut b, 0, PERSISTENT.1, ResourceType::Srv),
                "transient" => entry(&mut b, 1, TRANSIENT.1, ResourceType::Srv),
                "select" => {
                    let low = b.value(0, Ty::BOOL, cmp_lt(l, two));
                    let [yes, no] = [entry(&mut b, 0, PERSISTENT.1, ResourceType::Srv), entry(&mut b, 1, TRANSIENT.1, ResourceType::Srv)];
                    b.value(0, Ty::Desc(DescKind::Buffer), Op::Select { condition: low, yes, no })
                }
                "pick" => {
                    let index = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l, k])));
                    pick(&mut b, index, ResourceType::Srv)
                }
                _ => pick(&mut b, k, ResourceType::Srv),
            };
            for (at, &word) in facts.iter().enumerate() {
                let fact = b.value(0, Ty::U32, Op::DescWord { desc, word });
                store(&mut b, fact, 4 * at as i32);
            }
            let records = made(b, k_high, none);
            let memory = |place, address, stride| view(place, address, 4800, stride);
            let picks = |shows: &dyn Fn(Place, u64, u32) -> (Place, Shows)| (0..32).map(|i| shows((None, PICKED.1 + i), 0x2200_0004 + 0x2000 * u64::from(i), 4 * i)).collect::<Vec<_>>();
            let full = [vec![OUT_VIEW, memory(PERSISTENT, 0x15_2134_567C, 48), memory(TRANSIENT, 0x2134_5670, 0)], picks(&memory)].concat();
            let images = |place: Place, _: u64, _: u32| (place, Shows::Image);
            let none_of_it = [vec![OUT_VIEW, (PERSISTENT, Shows::Image), (TRANSIENT, Shows::Image)], picks(&images)].concat();
            for (views, empty) in [(full, false), (none_of_it, true), (vec![OUT_VIEW], true)] {
                let world = World { views, k_high };
                for lane in [0, 3, 31] {
                    let shown = match what {
                        "persistent" => [100, 0x2134_567C, 0x15],
                        "select" if lane < 2 => [100, 0x2134_567C, 0x15],
                        "transient" | "select" => [4800, 0x2134_5670, 0],
                        "pick" => [4800 / (4 * lane as u32).max(1), 0, 0],
                        _ => [4800, 0, 0],
                    };
                    let writes: Vec<_> = (0..facts.len()).map(|k| (OUT, 4 * k as u64, if empty { 0 } else { shown[k] })).collect();
                    assert_eq!(world.records(&records, lane).writes, writes, "{what}, lane {lane}");
                }
            }
        }
    }
}

/// Both places that take the card's offset: a table in memory lies past it, and a view's title address is without it.
#[test]
fn a_card_offset_is_another_lowering_of_the_same_program() {
    // Memory at the second lies past the addresses a record holds (`ADDRESS_END`): that module is made but not run.
    for (fact, k, runs) in [(false, 0xa, true), (true, 0xa, true), (false, 0x2d5b, false), (true, 0x2d5b, false)] {
        let program = |k_high| {
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let srv = entry(&mut b, 0, PERSISTENT.1, ResourceType::Srv);
            let word = if fact { b.value(0, Ty::U32, Op::DescWord { desc: srv, word: DescWord::BufferAddress(1) }) } else { load(&mut b, srv, Ty::U32, 4, |_| {}) };
            store(&mut b, word, 0);
            let p = made(b, k_high, none);
            let subtracts = p.module().values.iter().filter(|v| matches!(v.op, Op::Int(IntOp::Sub, _))).count();
            let world = World { views: vec![OUT_VIEW, view(PERSISTENT, 0x15_2134_5670, 64, 4)], k_high };
            (super::super::super::Emitter.encode(&p).unwrap().words, subtracts, (k_high == 0 || runs).then(|| world.records(&p, 0).writes))
        };
        let [plain, moved] = [0, k].map(program);
        assert_ne!(plain.0, moved.0, "fact: {fact}");
        assert_eq!((plain.1, moved.1), (0, usize::from(fact)));
        assert!(plain.2.is_some() && moved.2.is_some() == runs);
        assert!(!runs || plain.2 == moved.2, "fact: {fact}: {:?} {:?}", plain.2, moved.2);
    }
}

/// 16-bit floats a shader reads as integers come through the view's twin, one slot further.
#[test]
fn half_views_are_read_through_the_twin() {
    let p = super::texels_code_const::cluster_a_with(|m, o| settle(m, o, 0));
    let values = &p.module().values;
    let twin = |slot: ValueId| matches!(&values[slot.index()].op, Op::Int(IntOp::Add, a) if a.as_slice().iter().any(|k| values[k.index()].op == Op::Bits(1)));
    let handles = values.iter().filter_map(|v| match v.op {
        Op::Host(HostOp::BindHandle { slot, key }) => Some((matches!(key, HandleKey::TypedBuffer { .. }), twin(slot))),
        _ => None,
    });
    let mut handles: Vec<(bool, bool)> = handles.collect();
    (handles.sort_unstable(), handles.dedup());
    assert_eq!(handles, [(false, false), (true, true)], "the typed buffer's halves, not the image");
    checked_and_valid(&p, &super::super::super::Emitter.encode(&p).unwrap());
}

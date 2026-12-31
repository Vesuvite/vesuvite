use super::super::testkit::*;
use crate::ResourceType;
use crate::v2::cfg::Terminator;
use crate::v2::ir::*;

#[test]
fn dead_vcc_and_scc_writes_are_removed() {
    let mut b = Build::new(Width::W64);
    let x = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let scc = b.add(0, Ty::BOOL, Op::Int(IntOp::CarryOut, Args::new(&[x, y])));
    let lane = b.add(
        0,
        Ty::BOOL,
        Op::Int(
            IntOp::Cmp {
                op: CmpOp::Lt,
                signed: false,
            },
            Args::new(&[x, y]),
        ),
    );
    let vcc = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[lane])));
    let sum = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[x, y])));
    let ok = b.add(
        0,
        Ty::BOOL,
        Op::Int(
            IntOp::Cmp {
                op: CmpOp::Eq,
                signed: false,
            },
            Args::new(&[sum, y]),
        ),
    );
    let (t, f) = (b.block(), b.block());
    b.term(
        0,
        Terminator::If {
            condition: ok,
            yes: edge(t),
            no: edge(f),
        },
    );
    let _ = (scc, vcc);
    b.run(false);
    assert_eq!(b.count(|op| matches!(op, Op::Int(IntOp::CarryOut, _))), 0);
    assert_eq!(b.count(|op| matches!(op, Op::Mask(MaskOp::Ballot, _))), 0);
    assert_eq!(b.count(|op| matches!(op, Op::Int(IntOp::Cmp { .. }, _))), 1);
    assert_eq!(b.count(|op| matches!(op, Op::Int(IntOp::Add, _))), 1);
}

#[test]
fn descriptor_arms_and_edges_preserved() {
    for optional in [false, true] {
        let mut b = Build::new(Width::W32);
        let effect = b.add(0, Ty::Effect, Op::EntryEffect);
        let cond = b.add(0, Ty::BOOL, Op::Input(Input::UserSgpr(0)));
        let idx = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let zero = b.bits(0, Ty::U32, 0);
        let sum = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[idx, zero])));
        let root = b.add(
            0,
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Table {
                slot: 1,
                index: sum,
                kind: ResourceType::Srv,
                bounds: TableBounds::Header,
            }),
        );
        let (yes, merge) = (b.block(), b.block());
        b.term(
            0,
            Terminator::If {
                condition: cond,
                yes: edge(yes),
                no: edge(merge),
            },
        );
        b.term(yes, Terminator::Jump(edge(merge)));
        let yes_effect = b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), effect)]));
        b.add(
            merge,
            Ty::Effect,
            Op::Phi(vec![(from(0, 1), effect), (from(yes, 0), yes_effect)]),
        );
        b.add(
            merge,
            Ty::Desc(DescKind::Buffer),
            Op::DescriptorPhi(vec![
                (from(0, 1), DescriptorArm::Bound(root)),
                (from(yes, 0), DescriptorArm::Pending("unresolved table")),
            ]),
        );
        b.run(optional);
        let phis: Vec<_> =
            b.m.values
                .iter()
                .filter_map(|v| match &v.op {
                    Op::DescriptorPhi(arms) => Some(arms.clone()),
                    _ => None,
                })
                .collect();
        assert_eq!(phis.len(), 1);
        let arms = &phis[0];
        assert_eq!(arms.len(), 2);
        assert_eq!(arms[0].0, from(0, 1));
        assert_eq!(
            arms[1],
            (from(yes, 0), DescriptorArm::Pending("unresolved table"))
        );
        let DescriptorArm::Bound(bound) = arms[0].1 else {
            panic!("bound arm lost");
        };
        // Provenance index operands are opaque: the Add(idx, 0) the table names survives.
        let Op::Descriptor(ResourceProvenance::Table { index, slot: 1, .. }) = b.op(bound)
        else {
            panic!("descriptor rewritten: {:?}", b.op(bound));
        };
        assert!(matches!(b.op(*index), Op::Int(IntOp::Add, _)));
        assert!(matches!(b.m.blocks[0].terminator, Terminator::If { .. }));
    }
}

#[test]
fn rewrites_cover_guard_and_edge_exec() {
    let mut b = Build::new(Width::W64);
    let cond = b.add(0, Ty::BOOL, Op::Input(Input::UserSgpr(0)));
    let narrow = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, EXEC])));
    let x = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let (t, f) = (b.block(), b.block());
    b.term(
        0,
        Terminator::If {
            condition: cond,
            yes: crate::v2::cfg::Edge {
                to: crate::v2::cfg::BlockId(t),
                exec: ExecMask(narrow),
            },
            no: edge(f),
        },
    );
    b.m.blocks[t].exec = ExecMask(narrow);
    let y = b.add(t, Ty::U32, Op::Int(IntOp::Not, Args::new(&[x])));
    b.m.values[y.index()].guard = Some(ExecMask(narrow));
    let k = b.add(
        t,
        Ty::BOOL,
        Op::Int(
            IntOp::Cmp {
                op: CmpOp::Eq,
                signed: false,
            },
            Args::new(&[y, x]),
        ),
    );
    let (u, w) = (b.block(), b.block());
    b.term(
        t,
        Terminator::If {
            condition: k,
            yes: edge(u),
            no: edge(w),
        },
    );
    b.run(false);
    assert_eq!(b.count(|op| matches!(op, Op::Mask(MaskOp::And, _))), 0);
    let exec = b.m.blocks[t].exec.0;
    assert!(matches!(b.op(exec), Op::EntryExec));
    let Terminator::If { yes, .. } = &b.m.blocks[0].terminator else {
        panic!()
    };
    assert_eq!(yes.exec.0, exec);
    let not =
        b.m.values
            .iter()
            .find(|v| matches!(v.op, Op::Int(IntOp::Not, _)))
            .unwrap();
    assert_eq!(not.guard, Some(ExecMask(exec)));
}

fn io(after: ValueId, op: IoOp, lanes: ValueId) -> Op {
    Op::Io(Box::new(IoAccess {
        after: EffectId(after),
        op,
        lanes: ExecMask(lanes),
        guard: None,
    }))
}

#[test]
fn empty_load_forwards_the_effect_and_zeros_its_result() {
    let mut b = Build::new(Width::W64);
    let entry = b.add(0, Ty::Effect, Op::EntryEffect);
    let empty = b.bits(0, Ty::Mask, 0);
    let mut load = access(MemOp::Load, MemSpace::Global, entry, empty);
    load.result = Some(Ty::U32);
    let read = b.add(0, Ty::Effect, Op::Mem(Box::new(load)));
    let x = b.add(0, Ty::U32, Op::Loaded(EffectId(read)));
    let mut store = access(MemOp::Store, MemSpace::Global, read, EXEC);
    store.data = Args::new(&[x]);
    b.add(0, Ty::Effect, Op::Mem(Box::new(store)));
    b.run(false);
    let Op::Mem(write) = &b.m.values.last().unwrap().op else { panic!("store") };
    assert_eq!(b.op(write.after.0), &Op::EntryEffect);
    assert_eq!(b.op(write.data.as_slice()[0]), &Op::Bits(0));
}

#[test]
fn dead_end_of_program_kill_and_false_guarded_store_are_spliced() {
    let mut b = Build::new(Width::W64);
    b.m.stage = crate::HwStage::Ps;
    let entry = b.add(0, Ty::Effect, Op::EntryEffect);
    let wqm = b.add(0, Ty::Mask, Op::Mask(MaskOp::Wqm, Args::new(&[EXEC])));
    let killed = b.add(0, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[EXEC, wqm])));
    let kill = b.add(0, Ty::Effect, io(entry, IoOp::Kill { condition: None }, killed));
    let never = b.bits(0, Ty::BOOL, 0);
    let mut guarded = access(MemOp::Store, MemSpace::Global, kill, EXEC);
    guarded.guard = Some(never);
    let store = b.add(0, Ty::Effect, Op::Mem(Box::new(guarded)));
    let empty = b.bits(0, Ty::Mask, 0);
    let barrier = b.add(0, Ty::Effect, io(store, IoOp::Barrier { scope: BarrierScope::Workgroup }, empty));
    b.add(0, Ty::Effect, Op::Mem(Box::new(access(MemOp::Store, MemSpace::Global, barrier, EXEC))));
    b.run(false);
    assert_eq!(b.count(|op| matches!(op, Op::Io(io) if matches!(io.op, IoOp::Kill { .. }))), 0);
    let stores: Vec<&MemAccess> = b
        .m.values
        .iter()
        .filter_map(|v| match &v.op {
            Op::Mem(a) => Some(&**a),
            _ => None,
        })
        .collect();
    assert_eq!(stores.len(), 1, "the false-guarded store is gone, the live one stays");
    let Op::Io(bar) = b.op(stores[0].after.0) else {
        panic!("a wave-level barrier is never dropped: {:?}", b.op(stores[0].after.0))
    };
    assert!(matches!(bar.op, IoOp::Barrier { .. }));
    assert_eq!(b.op(bar.after.0), &Op::EntryEffect, "the chain skips both dead effects");
}

/// `old = UserSgpr(0); w = writelane(PrimMask, 10, old); [w2 = writelane(UserSgpr(2), <lane2>, w)];
/// r = readlane(w2 or w, <read>); if r == 0`: the PS SGPR spill of the primitive mask.
fn spill(read: Option<u64>, lane2: Option<Option<u64>>, extra_use: bool) -> (Build, ValueId, ValueId) {
    let mut b = Build::new(Width::W64);
    let old = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let prim = b.add(0, Ty::U32, Op::Sys(SysValue::PrimMask));
    let ten = b.bits(0, Ty::U32, 10);
    let w = b.add(0, Ty::U32, Op::Lane(LaneOp::Write, Args::new(&[prim, ten, old])));
    let mut vec = w;
    if let Some(l2) = lane2 {
        let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
        let l = match l2 {
            Some(k) => b.bits(0, Ty::U32, k),
            None => b.add(0, Ty::U32, Op::Input(Input::UserSgpr(3))),
        };
        vec = b.add(0, Ty::U32, Op::Lane(LaneOp::Write, Args::new(&[y, l, w])));
    }
    let lane = match read {
        Some(k) => b.bits(0, Ty::U32, k),
        None => b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1))),
    };
    let r = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[vec, lane])));
    let zero = b.bits(0, Ty::U32, 0);
    let data = if extra_use { b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[r, w]))) } else { r };
    let eq = CmpOp::Eq;
    let c = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: eq, signed: false }, Args::new(&[data, zero])));
    let (t, f) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: c, yes: edge(t), no: edge(f) });
    (b, w, prim)
}

fn prim_live(b: &Build) -> bool {
    b.count(|op| matches!(op, Op::Sys(SysValue::PrimMask))) == 1
}

#[test]
fn unread_lane_writes_forward_to_the_old_register() {
    let (mut b, ..) = spill(Some(3), None, false);
    super::run(&mut b.m).unwrap();
    assert!(!prim_live(&b), "lane 10 is never read, so the spill of PrimMask is dead");
    assert_eq!(b.count(|op| matches!(op, Op::Lane(LaneOp::Write, _))), 0);
    let (mut b, ..) = spill(Some(10), Some(Some(10)), false);
    super::run(&mut b.m).unwrap();
    assert!(!prim_live(&b), "lane 10 is overwritten before the read");
    assert_eq!(b.count(|op| matches!(op, Op::Lane(LaneOp::Write, _))), 1);
    let (mut b, ..) = spill(Some(3), Some(Some(7)), false);
    super::run(&mut b.m).unwrap();
    assert!(!prim_live(&b), "a write of another lane passes the register on");
}

#[test]
fn observable_lane_writes_stay() {
    for (read, lane2, extra, why) in [
        (Some(10), None, false, "lane 10 is read"),
        (None, None, false, "a non-constant read lane may be 10"),
        (Some(3), Some(None), false, "a non-constant write lane passes lane 10 through"),
        (Some(10), Some(Some(7)), false, "lane 10 survives a write of lane 7"),
        (Some(3), None, true, "the register is read as data"),
    ] {
        let (mut b, w, _) = spill(read, lane2, extra);
        super::run(&mut b.m).unwrap();
        assert!(prim_live(&b), "{why}");
        assert!(matches!(b.op(w), Op::Lane(LaneOp::Write, _)), "{why}");
    }
}

/// `0 -> 1: p1 = phi(x, p2); if c -> 2 else 3; 2, 3 -> 4: p2 = phi(p1, x | y); if c -> 1 else 5: store p2`:
/// neither phi is trivial alone, but the web {p1, p2} merges only `x`.
#[test]
fn a_phi_web_merging_one_outside_value_is_that_value() {
    for (guest, other) in [(Width::W32, false), (Width::W64, false), (Width::W32, true), (Width::W64, true)] {
        let mut b = Build::new(guest);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let x = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let c = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[x, y])));
        let (h, a, z, j, exit) = (b.block(), b.block(), b.block(), b.block(), b.block());
        b.term(0, Terminator::Jump(edge(h)));
        let eh = b.add(h, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        let p1 = b.add(h, Ty::U32, Op::Phi(vec![(from(0, 0), x)]));
        b.term(h, Terminator::If { condition: c, yes: edge(a), no: edge(z) });
        let ea = b.add(a, Ty::Effect, Op::Phi(vec![(from(h, 0), eh)]));
        let ez = b.add(z, Ty::Effect, Op::Phi(vec![(from(h, 1), eh)]));
        b.term(a, Terminator::Jump(edge(j)));
        b.term(z, Terminator::Jump(edge(j)));
        let ej = b.add(j, Ty::Effect, Op::Phi(vec![(from(a, 0), ea), (from(z, 0), ez)]));
        let p2 = b.add(j, Ty::U32, Op::Phi(vec![(from(a, 0), p1), (from(z, 0), if other { y } else { x })]));
        b.term(j, Terminator::If { condition: c, yes: edge(h), no: edge(exit) });
        for (phi, arm) in [(eh, ej), (p1, p2)] {
            if let Op::Phi(arms) = &mut b.m.values[phi.index()].op {
                arms.push((from(j, 0), arm));
            }
        }
        let ex = b.add(exit, Ty::Effect, Op::Phi(vec![(from(j, 1), ej)]));
        let mut store = access(MemOp::Store, MemSpace::Global, ex, EXEC);
        store.address = Address::Pointer { address: b.add(exit, Ty::U64, Op::Input(Input::UserSgpr(2))), offset: None, constant: 0 };
        store.data = Args::new(&[p2]);
        b.add(exit, Ty::Effect, Op::Mem(Box::new(store)));
        b.run(false);
        let phis = b.m.values.iter().filter(|v| v.ty == Ty::U32 && matches!(v.op, Op::Phi(_))).count();
        assert_eq!(phis, if other { 2 } else { 0 }, "{guest:?} other={other}");
    }
}

/// `l = s_buffer_load u32[n] @constant` read through `Extract`s of `live`, xored into an LDS store; `tweak` edits the access.
fn wide_load(n: u8, constant: i32, live: &[u8], tweak: impl FnOnce(&mut Build, &mut MemAccess)) -> Build {
    let mut b = Build::new(Width::W32);
    b.m.lds_bytes = 256;
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let k = b.bits(0, Ty::U32, 2);
    let kind = ResourceType::Cbv;
    let d = b.add(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: k, kind, bounds: TableBounds::Header }));
    let mut a = access(MemOp::Load, MemSpace::Scalar, e0, EXEC);
    a.descriptor = Some(d);
    a.result = Some(Ty::V(Scalar::U32, n));
    a.address = Address::Offset { index: None, offset: None, soffset: None, constant };
    tweak(&mut b, &mut a);
    let mem = b.add(0, Ty::Effect, Op::Mem(Box::new(a)));
    let l = b.add(0, Ty::V(Scalar::U32, n), Op::Loaded(EffectId(mem)));
    let mut acc = b.bits(0, Ty::U32, 0);
    for &i in live {
        let x = b.add(0, Ty::U32, Op::Extract { value: l, index: i });
        acc = b.add(0, Ty::U32, Op::Int(IntOp::Xor, Args::new(&[acc, x])));
    }
    let addr = b.bits(0, Ty::U32, 0);
    let mut st = access(MemOp::Store, MemSpace::Lds, mem, EXEC);
    st.address = Address::Lds { address: addr, offsets: [0, 0] };
    st.data = Args::new(&[if live.is_empty() { l } else { acc }]);
    b.add(0, Ty::Effect, Op::Mem(Box::new(st)));
    b
}

/// Runs the split, checks IR and ordered facts, and returns every scalar load's `(constant, result)` in block order.
fn split(b: &mut Build) -> (bool, Vec<(i32, Ty)>) {
    let tree = super::Tree::of(&b.m);
    let mut facts = super::super::verify::Facts::of(&b.m);
    let did = super::split_scalar_loads(&mut b.m, &tree, &mut facts).expect("split");
    b.m.verify().expect("ir verify");
    super::super::verify::advance(&b.m, &mut facts).expect("split reads are witnessed");
    let loads = b.m.blocks[0]
        .instructions
        .iter()
        .filter_map(|&id| match b.op(id) {
            Op::Mem(a) if a.space == MemSpace::Scalar => match a.address {
                Address::Offset { constant, .. } => Some((constant, a.result.expect("load result"))),
                _ => None,
            },
            _ => None,
        })
        .collect();
    (did, loads)
}

#[test]
fn a_wide_scalar_load_splits_to_its_live_dwords() {
    let mut b = wide_load(16, 64, &[0, 1, 12], |_, _| {});
    assert_eq!(split(&mut b), (true, vec![(64, Ty::V(Scalar::U32, 2)), (112, Ty::U32)]));
    let mut b = wide_load(8, 0, &[5], |_, _| {});
    assert_eq!(split(&mut b), (true, vec![(20, Ty::U32)]));
    let mut b = wide_load(16, 0, &[0, 1, 2, 3, 4], |_, _| {});
    assert_eq!(split(&mut b), (true, vec![(0, Ty::V(Scalar::U32, 4)), (16, Ty::U32)]));
    let extracts: Vec<(Ty, u8)> = b
        .m.values
        .iter()
        .filter_map(|v| match v.op {
            Op::Extract { value, index } => Some((b.m.values[value.index()].ty, index)),
            _ => None,
        })
        .collect();
    assert_eq!(extracts, (0..4).map(|i| (Ty::V(Scalar::U32, 4), i)).collect::<Vec<_>>(), "dword 4 reads the u32 load whole");
}

#[test]
fn a_wide_scalar_load_that_must_stay_whole_never_splits() {
    let none = |_: &mut Build, _: &mut MemAccess| {};
    let cases: Vec<(&str, Build)> = vec![
        ("glc", wide_load(16, 0, &[0], |_, a| a.flags.glc = true)),
        ("guarded", wide_load(16, 0, &[0], |b, a| a.guard = Some(b.bits(0, Ty::BOOL, 1)))),
        ("descriptorless pointer", wide_load(16, 0, &[0], |b, a| {
            a.descriptor = None;
            a.address = Address::Pointer { address: b.add(0, Ty::U64, Op::Input(Input::UserSgpr(2))), offset: None, constant: 0 };
        })),
        ("offset overflow", wide_load(8, i32::MAX - 4, &[5], none)),
        ("whole-vector read", wide_load(8, 0, &[], none)),
        ("every dword read", wide_load(8, 0, &[0, 1, 2, 3, 4, 5, 6, 7], none)),
    ];
    for (why, mut b) in cases {
        let tree = super::Tree::of(&b.m);
        let mut facts = super::super::verify::Facts::of(&b.m);
        assert!(!super::split_scalar_loads(&mut b.m, &tree, &mut facts).expect("split"), "{why}");
    }
    let mut b = wide_load(16, 0, &[0], none);
    let lds_store = ValueId(b.m.values.len() as u32 - 1);
    let uav = b.add(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 9, kind: ResourceType::Uav }));
    let mut st = access(MemOp::Store, MemSpace::Buffer, lds_store, EXEC);
    st.descriptor = Some(uav);
    st.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
    st.data = Args::new(&[b.bits(0, Ty::U32, 0)]);
    b.add(0, Ty::Effect, Op::Mem(Box::new(st)));
    let tree = super::Tree::of(&b.m);
    let mut facts = super::super::verify::Facts::of(&b.m);
    assert!(!super::split_scalar_loads(&mut b.m, &tree, &mut facts).expect("split"), "F533: a UAV buffer write demotes it");
}

#[test]
fn a_code_constant_read_stays_live_on_empty_lanes_but_not_under_an_empty_guard() {
    let mut b = Build::new(Width::W32);
    let entry = b.add(0, Ty::Effect, Op::EntryEffect);
    let zero = b.bits(0, Ty::Mask, 0);
    let read = |space| MemAccess { result: Some(Ty::U32), ..access(MemOp::Load, space, entry, zero) };
    let table = b.add(0, Ty::Effect, Op::Mem(Box::new(read(MemSpace::CodeConst))));
    let global = b.add(0, Ty::Effect, Op::Mem(Box::new(read(MemSpace::Global))));
    let guarded = b.add(0, Ty::Effect, Op::Mem(Box::new(MemAccess { guard: Some(zero), lanes: ExecMask(EXEC), ..read(MemSpace::CodeConst) })));
    assert!(!super::effect_is_dead(&b.m, table), "F484: the emitter reads the table whatever the lanes");
    assert!(super::effect_is_dead(&b.m, global));
    assert!(super::effect_is_dead(&b.m, guarded));
}

#[test]
fn dead_lane_read_does_not_block_unread_lane_write_in_single_compaction() {
    let mut b = Build::new(Width::W64);
    let entry = b.add(0, Ty::Effect, Op::EntryEffect);
    let base = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let v0 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let v1 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    let l0 = b.bits(0, Ty::U32, 0);
    let l1 = b.bits(0, Ty::U32, 1);
    let w0 = b.add(0, Ty::U32, Op::Lane(LaneOp::Write, Args::new(&[v0, l0, base])));
    let w1 = b.add(0, Ty::U32, Op::Lane(LaneOp::Write, Args::new(&[v1, l1, w0])));
    let _dead_read = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[w1, l1])));
    let live_read = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[w1, l0])));
    let st = MemAccess { data: Args::new(&[live_read]), ..access(MemOp::Store, MemSpace::Global, entry, EXEC) };
    b.add(0, Ty::Effect, Op::Mem(Box::new(st)));
    let tree = super::Tree::of(&b.m);
    let mut state = super::super::fold::SettleState::new();
    let res = super::run_tracked(&mut b.m, &tree, &mut state).expect("dce");
    assert!(res.compacted && !res.dirty.is_empty());
    assert_eq!(b.count(|op| matches!(op, Op::Lane(LaneOp::Write, _))), 1);
    b.m.verify().expect("ir verify");
}

#[test]
fn no_wide_scalar_loads_latch_stays_open_while_ineligible_wide_load_exists() {
    let mut b = wide_load(16, 64, &[0, 1], |b, a| {
        a.guard = Some(b.bits(0, Ty::BOOL, 1));
    });
    let tree = super::Tree::of(&b.m);
    let mut facts = super::super::verify::Facts::of(&b.m);
    let mut state = super::super::fold::SettleState::new();
    assert!(!super::split_scalar_loads_with_state(&mut b.m, &tree, &mut facts, &mut state).expect("guarded"));
    assert!(!state.no_wide_scalar_loads(), "guarded wide scalar load must not latch no_wide_scalar_loads");
    for v in &mut b.m.values {
        if let Op::Mem(a) = &mut v.op
            && a.space == MemSpace::Scalar
        {
            a.guard = None;
        }
    }
    assert!(
        super::split_scalar_loads_with_state(&mut b.m, &tree, &mut facts, &mut state).expect("unguarded"),
        "wide scalar load must split with same SettleState once guard clears"
    );
    b.m.verify().expect("ir verify");

    let mut empty = Build::new(Width::W32);
    let entry = empty.add(0, Ty::Effect, Op::EntryEffect);
    let mut load = access(MemOp::Load, MemSpace::Scalar, entry, EXEC);
    load.result = Some(Ty::U32);
    empty.add(0, Ty::Effect, Op::Mem(Box::new(load)));
    let etree = super::Tree::of(&empty.m);
    let mut efacts = super::super::verify::Facts::of(&empty.m);
    let mut estate = super::super::fold::SettleState::new();
    assert!(!super::split_scalar_loads_with_state(&mut empty.m, &etree, &mut efacts, &mut estate).expect("narrow"));
    assert!(estate.no_wide_scalar_loads(), "module with zero wide scalar loads latches no_wide_scalar_loads");
}

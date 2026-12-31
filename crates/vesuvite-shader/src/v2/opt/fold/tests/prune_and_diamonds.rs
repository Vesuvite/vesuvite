use super::*;

fn desc_root(b: &mut Build) -> ValueId {
    b.add(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv }))
}

/// One `prune_empty_skips` round under E's checked facts, which must still hold afterwards.
fn prune_round(b: &mut Build) -> super::super::Pruned {
    use super::super::super::verify::{Facts, check};
    let mut facts = Facts::of(&b.m);
    check(&b.m, &mut facts).expect("input verifies");
    let r = super::super::prune_empty_skips(&mut b.m, &mut facts).expect("prune");
    if let super::super::Pruned::Blocks(remap) = &r {
        facts.renumber(remap);
    }
    check(&b.m, &mut facts).expect("prune keeps the IR and F266 descriptor arms consistent");
    r
}

fn phi_edges(b: &Build, v: ValueId) -> Vec<(usize, usize)> {
    match b.op(v) {
        Op::Phi(a) => a.iter().map(|(e, _)| (e.from.0, e.successor)).collect(),
        Op::DescriptorPhi(a) => a.iter().map(|(e, _)| (e.from.0, e.successor)).collect(),
        op => panic!("{op:?}"),
    }
}

/// `0: if bit -> 1 else 2; 1: store -> 2; 2: effect/value/descriptor phis over (0.1, 1.0)`.
fn constant_skip(bit: u64) -> (Build, [ValueId; 3]) {
    use crate::v2::cfg::{BlockId, StructuredNode};
    let mut b = Build::new(Width::W32);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let d = desc_root(&mut b);
    let cond = b.bits(0, Ty::BOOL, bit);
    let (then, join) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: cond, yes: edge(then), no: edge(join) });
    b.term(then, Terminator::Jump(edge(join)));
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(then))], no: vec![], merge: BlockId(join) },
        StructuredNode::Return(BlockId(join)),
    ];
    let e1 = b.add(then, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let n = b.add(then, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, id])));
    let e1 = b.add(then, Ty::Effect, store(e1, n, EXEC));
    let ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(0, 1), e0), (from(then, 0), e1)]));
    let p = b.add(join, Ty::U32, Op::Phi(vec![(from(0, 1), id), (from(then, 0), n)]));
    let dp = b.add(
        join,
        Ty::Desc(DescKind::Buffer),
        Op::DescriptorPhi(vec![(from(0, 1), DescriptorArm::Pending("skip")), (from(then, 0), DescriptorArm::Bound(d))]),
    );
    b.add(join, Ty::Effect, store(ej, p, EXEC));
    (b, [ej, p, dp])
}

#[test]
fn a_taken_constant_branch_trims_its_empty_dead_arm_from_every_phi_kind() {
    let (mut b, phis) = constant_skip(1);
    assert_eq!(prune_round(&mut b), super::super::Pruned::Edges, "no block is removed");
    assert!(matches!(b.m.blocks[0].terminator, Terminator::Jump(e) if e.to.0 == 1));
    for phi in phis {
        assert_eq!(phi_edges(&b, phi), vec![(1, 0)], "{:?}", b.op(phi));
    }
    assert!(matches!(b.op(phis[2]), Op::DescriptorPhi(a) if matches!(a[0].1, DescriptorArm::Bound(_))));
}

#[test]
fn an_untaken_constant_branch_removes_its_arm_and_renumbers_the_live_edge() {
    let (mut b, _) = constant_skip(0);
    let super::super::Pruned::Blocks(remap) = prune_round(&mut b) else { panic!("the arm block goes") };
    assert_eq!(remap, vec![0, 0, 1]);
    assert_eq!(b.m.blocks.len(), 2);
    assert!(matches!(b.m.blocks[0].terminator, Terminator::Jump(e) if e.to.0 == 1));
    let phis: Vec<ValueId> = b.m.blocks[1].instructions.iter().copied().filter(|v| matches!(b.op(*v), Op::Phi(_) | Op::DescriptorPhi(_))).collect();
    assert_eq!(phis.len(), 3);
    for phi in phis {
        assert_eq!(phi_edges(&b, phi), vec![(0, 0)], "{:?}", b.op(phi));
    }
    assert_eq!(b.count(|op| matches!(op, Op::DescriptorPhi(a) if matches!(a[0].1, DescriptorArm::Pending("skip")))), 1);
}

/// `0: x = s0 | s1; if <outer>(x) -> 1 else 4; 1: if <inner>(x) -> 2 else 3; 2: store -> 3; 3: -> 4`.
fn nested_tests(outer: (CmpOp, u64), inner: (CmpOp, u64)) -> Build {
    use crate::v2::cfg::{BlockId, StructuredNode};
    let mut b = Build::new(Width::W32);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let s0 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let s1 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let x = b.add(0, Ty::U32, Op::Int(IntOp::Or, Args::new(&[s0, s1])));
    let cmp = |b: &mut Build, at: usize, (op, k): (CmpOp, u64)| {
        let k = b.bits(at, Ty::U32, k);
        b.add(at, Ty::BOOL, Op::Int(IntOp::Cmp { op, signed: true }, Args::new(&[x, k])))
    };
    let c0 = cmp(&mut b, 0, outer);
    let (head, then, merge, exit) = (b.block(), b.block(), b.block(), b.block());
    b.term(0, Terminator::If { condition: c0, yes: edge(head), no: edge(exit) });
    let e1 = b.add(head, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let c1 = cmp(&mut b, head, inner);
    b.term(head, Terminator::If { condition: c1, yes: edge(then), no: edge(merge) });
    b.term(then, Terminator::Jump(edge(merge)));
    b.term(merge, Terminator::Jump(edge(exit)));
    let e2 = b.add(then, Ty::Effect, Op::Phi(vec![(from(head, 0), e1)]));
    let st = b.add(then, Ty::Effect, store(e2, x, EXEC));
    let e3 = b.add(merge, Ty::Effect, Op::Phi(vec![(from(head, 1), e1), (from(then, 0), st)]));
    b.add(exit, Ty::Effect, Op::Phi(vec![(from(0, 1), e0), (from(merge, 0), e3)]));
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![
                StructuredNode::If { header: BlockId(head), yes: vec![StructuredNode::Block(BlockId(then))], no: vec![], merge: BlockId(merge) },
                StructuredNode::Block(BlockId(merge)),
            ],
            no: vec![],
            merge: BlockId(exit),
        },
        StructuredNode::Return(BlockId(exit)),
    ];
    b
}

fn inner_branch_constant(b: &Build) -> Option<u64> {
    match b.m.blocks[1].terminator {
        Terminator::If { condition, .. } => match b.op(condition) {
            Op::Bits(k) => Some(*k),
            _ => None,
        },
        Terminator::Jump(e) => Some(u64::from(e.to.0 == 2)),
        _ => panic!(),
    }
}

#[test]
fn sign_clear_test_folds_with_inverted_polarity_under_a_sign_set_path() {
    let neg = (CmpOp::Lt, 0);
    let nonneg = (CmpOp::Gt, u64::from(u32::MAX));
    let mut b = nested_tests(neg, nonneg);
    assert!(super::super::fold_branch_paths(&mut b.m));
    assert_eq!(inner_branch_constant(&b), Some(0), "x < 0 holds, so !(x < 0) never takes yes");
    let mut b = nested_tests(nonneg, neg);
    assert!(super::super::fold_branch_paths(&mut b.m));
    assert_eq!(inner_branch_constant(&b), Some(0), "!(x < 0) holds, so x < 0 never takes yes");
    let mut b = nested_tests(neg, neg);
    assert!(super::super::fold_branch_paths(&mut b.m));
    assert_eq!(inner_branch_constant(&b), Some(1));
    assert_eq!(prune_round(&mut b), super::super::Pruned::Edges, "the never-taken inner merge edge goes");
    assert!(matches!(b.m.blocks[1].terminator, Terminator::Jump(e) if e.to.0 == 2));
}

#[test]
fn zero_test_folds_with_inverted_polarity_and_never_shares_the_sign_atom() {
    let zero = (CmpOp::Eq, 0);
    let mut b = nested_tests(zero, zero);
    assert!(super::super::fold_branch_paths(&mut b.m));
    assert_eq!(inner_branch_constant(&b), Some(1), "x == 0 on the path takes the inner yes");
    let mut b = nested_tests(zero, (CmpOp::Gt, u64::from(u32::MAX)));
    assert!(!super::super::fold_branch_paths(&mut b.m), "x == 0 and the sign bit are different atoms");
    assert_eq!(inner_branch_constant(&b), None);
    let mut b = nested_tests((CmpOp::Lt, 0), zero);
    assert!(!super::super::fold_branch_paths(&mut b.m), "a set sign bit is not a proof of x != 0 in this logic");
    assert_eq!(inner_branch_constant(&b), None);
}

/// `0: if Bits(1) -> 1 else 2; 1: -> 2; 2: p = phi(0.1 k0, 1.0 k1); if p < 0 -> 3 else 4; 3: store -> 4`.
fn cascade() -> Build {
    use crate::v2::cfg::{BlockId, StructuredNode};
    let mut b = Build::new(Width::W32);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let k0 = b.bits(0, Ty::U32, 0);
    let k1 = b.bits(0, Ty::U32, 0x8000_0000);
    let c0 = b.bits(0, Ty::BOOL, 1);
    let (arm, mid, then, exit) = (b.block(), b.block(), b.block(), b.block());
    b.term(0, Terminator::If { condition: c0, yes: edge(arm), no: edge(mid) });
    b.term(arm, Terminator::Jump(edge(mid)));
    let e1 = b.add(arm, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let em = b.add(mid, Ty::Effect, Op::Phi(vec![(from(0, 1), e0), (from(arm, 0), e1)]));
    let p = b.add(mid, Ty::U32, Op::Phi(vec![(from(0, 1), k0), (from(arm, 0), k1)]));
    let zero = b.bits(mid, Ty::U32, 0);
    let c1 = b.add(mid, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: true }, Args::new(&[p, zero])));
    b.term(mid, Terminator::If { condition: c1, yes: edge(then), no: edge(exit) });
    b.term(then, Terminator::Jump(edge(exit)));
    let et = b.add(then, Ty::Effect, Op::Phi(vec![(from(mid, 0), em)]));
    let st = b.add(then, Ty::Effect, store(et, p, EXEC));
    b.add(exit, Ty::Effect, Op::Phi(vec![(from(mid, 1), em), (from(then, 0), st)]));
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(arm))], no: vec![], merge: BlockId(mid) },
        StructuredNode::If { header: BlockId(mid), yes: vec![StructuredNode::Block(BlockId(then))], no: vec![], merge: BlockId(exit) },
        StructuredNode::Return(BlockId(exit)),
    ];
    b
}

#[test]
fn prune_rounds_reach_a_branch_only_settling_the_first_trim_makes_constant() {
    let mut b = cascade();
    b.run(false);
    assert_eq!(branches(&b), 0, "trim, settle p to k1, fold p < 0, trim again: {:#?}", b.m.blocks);
}

/// `0: c = Any(x); if c -> 1 else 2; 1: q = phi(0.0 a) -> 2; 2: phi(0.1 e0, 1.0 e0); p = phi(0.1 nv, 1.0 q)`, with
/// `merge_extra` added to the merge.
fn pass_through_diamond(merge_extra: impl FnOnce(&mut Build, usize)) -> (Build, ValueId, [ValueId; 3]) {
    use crate::v2::cfg::{BlockId, StructuredNode};
    let mut b = Build::new(Width::W32);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let a = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let nv = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let lt = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[a, nv])));
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[lt])));
    let c = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[x])));
    let (arm, join) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: c, yes: edge(arm), no: edge(join) });
    b.term(arm, Terminator::Jump(edge(join)));
    let e1 = b.add(arm, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let q = b.add(arm, Ty::U32, Op::Phi(vec![(from(0, 0), a)]));
    let ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(0, 1), e0), (from(arm, 0), e1)]));
    let p = b.add(join, Ty::U32, Op::Phi(vec![(from(0, 1), nv), (from(arm, 0), q)]));
    merge_extra(&mut b, join);
    b.add(join, Ty::Effect, store(ej, p, EXEC));
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(arm))], no: vec![], merge: BlockId(join) },
        StructuredNode::Return(BlockId(join)),
    ];
    (b, p, [c, a, nv])
}

#[test]
fn a_pass_through_diamond_becomes_a_header_select() {
    use super::super::super::verify::{Facts, check};
    let (mut b, _, [c, a, nv]) = pass_through_diamond(|_, _| {});
    let mut facts = Facts::of(&b.m);
    let remap = super::super::if_convert_diamonds(&mut b.m).expect("convert").expect("converted");
    facts.renumber(&remap);
    check(&b.m, &mut facts).expect("converted module verifies");
    assert_eq!(b.m.blocks.len(), 2);
    assert!(matches!(b.m.blocks[0].terminator, Terminator::Jump(e) if e.to.0 == 1));
    let p = b.m.blocks[1].instructions.iter().copied().find(|v| b.m.values[v.index()].ty == Ty::U32).expect("value phi");
    let Op::Phi(arms) = b.op(p) else { panic!("{:?}", b.op(p)) };
    let &[(e, s)] = arms.as_slice() else { panic!("{arms:?}") };
    assert_eq!((e.from.0, e.successor), (0, 0));
    assert_eq!(b.op(s), &Op::Select { condition: c, yes: a, no: nv });
    assert_eq!(b.count(|op| matches!(op, Op::Phi(a) if a.len() == 2)), 0, "the effect phi keeps one arm");
}

#[test]
fn a_diamond_stays_when_its_merge_holds_a_descriptor_or_an_owed_value() {
    let (mut desc, ..) = pass_through_diamond(|b, join| {
        let d = desc_root(b);
        b.add(join, Ty::Desc(DescKind::Buffer), Op::DescriptorPhi(vec![(from(0, 1), DescriptorArm::Bound(d)), (from(1, 0), DescriptorArm::Bound(d))]));
    });
    assert_eq!(super::super::if_convert_diamonds(&mut desc.m).expect("convert"), None);
    let (mut refused, p, _) = pass_through_diamond(|_, _| {});
    let r = refused.add(0, Ty::U32, Op::Refused("words"));
    let Op::Phi(arms) = &mut refused.m.values[p.index()].op else { panic!() };
    arms[0].1 = r;
    assert_eq!(super::super::if_convert_diamonds(&mut refused.m).expect("convert"), None, "a refused arm's discharge reads the branch");
}

/// [`pass_through_diamond`] whose merge also joins flag `f = phi(0.1 true, 1.0 false)`, then branches on `f`
/// (`branch_on_flag`) or on the header's `c` into a storing arm `3` before exit `4`.
fn flag_diamond(branch_on_flag: bool) -> Build {
    use crate::v2::cfg::{BlockId, StructuredNode};
    let mut flag = None;
    let (mut b, p, [c, ..]) = pass_through_diamond(|b, join| {
        let (t, f) = (b.add(0, Ty::BOOL, Op::Bits(1)), b.add(0, Ty::BOOL, Op::Bits(0)));
        flag = Some(b.add(join, Ty::BOOL, Op::Phi(vec![(from(0, 1), t), (from(1, 0), f)])));
    });
    let join = 2;
    let sj = *b.m.blocks[join].instructions.last().expect("merge store");
    let (then, exit) = (b.block(), b.block());
    let condition = if branch_on_flag { flag.expect("flag") } else { c };
    b.term(join, Terminator::If { condition, yes: edge(then), no: edge(exit) });
    b.term(then, Terminator::Jump(edge(exit)));
    let et = b.add(then, Ty::Effect, Op::Phi(vec![(from(join, 0), sj)]));
    let st = b.add(then, Ty::Effect, store(et, p, EXEC));
    b.add(exit, Ty::Effect, Op::Phi(vec![(from(join, 1), sj), (from(then, 0), st)]));
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(1))], no: vec![], merge: BlockId(join) },
        StructuredNode::If { header: BlockId(join), yes: vec![StructuredNode::Block(BlockId(then))], no: vec![], merge: BlockId(exit) },
        StructuredNode::Return(BlockId(exit)),
    ];
    b
}

#[test]
fn a_diamond_stays_when_its_merge_joins_a_branch_flag() {
    let mut flagged_w64 = flag_diamond(true);
    flagged_w64.m.guest = Width::W64;
    flagged_w64.m.verify().expect("w64 flag diamond verifies");
    assert_eq!(super::super::if_convert_diamonds(&mut flagged_w64.m).expect("convert"), None, "W64 path proofs resolve the flag per merge edge");
    let mut flagged_owed = flag_diamond(true);
    flagged_owed.add(0, Ty::U32, Op::Refused("owed"));
    assert_eq!(super::super::if_convert_diamonds(&mut flagged_owed.m).expect("convert"), None, "owed W32 keeps branch flags for discharge");
    let mut flagged_w32 = flag_diamond(true);
    assert!(super::super::if_convert_diamonds(&mut flagged_w32.m).expect("convert").is_some(), "pure non-owed W32 if-converts branch flags");
    let mut unread = flag_diamond(false);
    unread.m.guest = Width::W64;
    assert!(super::super::if_convert_diamonds(&mut unread.m).expect("convert").is_some(), "a flag no branch reads becomes a select");
}

#[test]
fn same_condition_select_cycles_resolve_to_nothing() {
    let mut b = Build::new(Width::W32);
    let c = b.add(0, Ty::BOOL, Op::Input(Input::UserSgpr(0)));
    let n = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let own = b.add(0, Ty::U32, Op::Select { condition: c, yes: n, no: n });
    b.m.values[own.index()].op = Op::Select { condition: c, yes: own, no: n };
    let s1 = b.add(0, Ty::U32, Op::Select { condition: c, yes: n, no: n });
    let s2 = b.add(0, Ty::U32, Op::Select { condition: c, yes: s1, no: n });
    b.m.values[s1.index()].op = Op::Select { condition: c, yes: s2, no: n };
    let len = b.m.values.len();
    assert!(super::super::specialize_select_arms(&mut b.m, false).0.is_empty(), "F444: a cycle neither overflows nor rewrites");
    assert_eq!(b.m.values.len(), len, "no copies are left behind");
}

#[test]
fn w7a_scalar_predicated_mask_any_folds_only_when_wave_nonempty() {
    let mut b = Build::new(Width::W64);
    b.m.stage = HwStage::Ms;
    b.m.workgroup_size = Some([128, 1, 1]);
    let p = unknown_bool(&mut b, 0, 1);
    let z = b.add(0, Ty::Mask, Op::Bits(0));
    let sel = b.add(0, Ty::Mask, Op::Select { condition: p, yes: EXEC, no: z });
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[sel])));
    let (y, n) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: any, yes: edge(y), no: edge(n) });
    assert!(super::super::fold_predicated_mask_any(&mut b.m), "wave-nonempty Select(P, EntryExec, 0) folds to P");
    let Terminator::If { condition, .. } = b.m.blocks[0].terminator else { panic!() };
    assert_eq!(condition, p);
    let mut neg = Build::new(Width::W64);
    let np = unknown_bool(&mut neg, 0, 1);
    let lane = neg.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k3 = neg.bits(0, Ty::U32, 3);
    let lt = cmp(&mut neg, CmpOp::Lt, false, lane, k3);
    let partial = neg.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[lt])));
    let nz = neg.add(0, Ty::Mask, Op::Bits(0));
    let nsel = neg.add(0, Ty::Mask, Op::Select { condition: np, yes: partial, no: nz });
    let nany = neg.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[nsel])));
    let (ny, nn) = (neg.block(), neg.block());
    neg.term(0, Terminator::If { condition: nany, yes: edge(ny), no: edge(nn) });
    assert!(!super::super::fold_predicated_mask_any(&mut neg.m), "potentially empty mask must not fold Mask(Any)");
}

#[test]
fn w7a_predicated_mask_any_refuses_buffer_load_and_lanebit_conditions() {
    use crate::v2::ir::{DescKind, EffectId};
    let mut buf = Build::new(Width::W64);
    buf.m.stage = HwStage::Vs;
    let e0 = buf.add(0, Ty::Effect, Op::EntryEffect);
    let off = buf.bits(0, Ty::U32, 0);
    let desc = buf.add(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv }));
    let ld = buf.add(0, Ty::Effect, Op::Mem(Box::new(MemAccess {
        after: EffectId(e0), op: MemOp::Load, space: MemSpace::Buffer, descriptor: Some(desc), sampler: None,
        address: Address::Offset { index: None, offset: Some(off), soffset: None, constant: 0 }, data: Args::new(&[]),
        result: Some(Ty::U32), format: None, dmask: 0, flags: Default::default(), lanes: ExecMask(EXEC), guard: None, view: None,
    })));
    let val = buf.add(0, Ty::U32, Op::Loaded(EffectId(ld)));
    let cond = cmp(&mut buf, CmpOp::Eq, false, val, off);
    let z = buf.add(0, Ty::Mask, Op::Bits(0));
    let sel = buf.add(0, Ty::Mask, Op::Select { condition: cond, yes: EXEC, no: z });
    let any = buf.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[sel])));
    let (y, n) = (buf.block(), buf.block());
    buf.term(0, Terminator::If { condition: any, yes: edge(y), no: edge(n) });
    assert!(!super::super::fold_predicated_mask_any(&mut buf.m), "Buffer load condition must not replace Mask(Any)");

    let mut lb = Build::new(Width::W64);
    lb.m.stage = HwStage::Cs;
    lb.m.workgroup_size = Some([64, 1, 1]);
    let u = unknown_bool(&mut lb, 0, 0);
    let lz = lb.add(0, Ty::Mask, Op::Bits(0));
    let flat = lb.add(0, Ty::Mask, Op::Select { condition: u, yes: EXEC, no: lz });
    let bit = lb.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[flat])));
    let lsel = lb.add(0, Ty::Mask, Op::Select { condition: bit, yes: EXEC, no: lz });
    let lany = lb.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[lsel])));
    let (ly, ln) = (lb.block(), lb.block());
    lb.term(0, Terminator::If { condition: lany, yes: edge(ly), no: edge(ln) });
    assert!(!super::super::fold_predicated_mask_any(&mut lb.m), "Mask(LaneBit) condition must not replace Mask(Any)");
}

#[test]
fn w7a_reconstructs_amdgcn_split_mask_loop_break() {
    let mut b = Build::new(Width::W64);
    let lane = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.bits(0, Ty::U32, 4);
    let lt = cmp(&mut b, CmpOp::Lt, false, lane, k4);
    let m_exit = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[lt])));
    let lo = b.add(0, Ty::U32, Op::Mask(MaskOp::Half { high: false }, Args::new(&[EXEC])));
    let hi = b.add(0, Ty::U32, Op::Mask(MaskOp::Half { high: true }, Args::new(&[EXEC])));
    let pair = b.add(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![lo, hi]));
    let bits = b.add(0, Ty::U64, Op::Bitcast(pair));
    let ebits = b.add(0, Ty::U64, Op::Mask(MaskOp::ToBits, Args::new(&[m_exit])));
    let rem_bits = b.add(0, Ty::U64, Op::Int(IntOp::AndN2, Args::new(&[bits, ebits])));
    let rem = b.add(0, Ty::Mask, Op::Mask(MaskOp::FromBits, Args::new(&[rem_bits])));
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[rem])));
    let (y, n) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: any, yes: edge(y), no: edge(n) });
    assert!(super::super::reconstruct_split_masks(&mut b.m), "split Compose(Half_lo, Half_hi) AndN2 reconstructs to Mask(AndN2)");
    let Terminator::If { condition, .. } = b.m.blocks[0].terminator else { panic!() };
    let Op::Mask(MaskOp::Any, a) = b.op(condition) else { panic!("{:?}", b.op(condition)) };
    assert!(matches!(b.op(a.as_slice()[0]), Op::Mask(MaskOp::AndN2, _)));
}

#[test]
fn w7a_split_mask_cmp_keeps_u64_when_non_target_reader_survives() {
    let mut b = Build::new(Width::W64);
    let lane = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.bits(0, Ty::U32, 4);
    let lt = cmp(&mut b, CmpOp::Lt, false, lane, k4);
    let m_exit = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[lt])));
    let lo = b.add(0, Ty::U32, Op::Mask(MaskOp::Half { high: false }, Args::new(&[EXEC])));
    let hi = b.add(0, Ty::U32, Op::Mask(MaskOp::Half { high: true }, Args::new(&[EXEC])));
    let pair = b.add(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![lo, hi]));
    let bits = b.add(0, Ty::U64, Op::Bitcast(pair));
    let ebits = b.add(0, Ty::U64, Op::Mask(MaskOp::ToBits, Args::new(&[m_exit])));
    let rem_bits = b.add(0, Ty::U64, Op::Int(IntOp::AndN2, Args::new(&[bits, ebits])));
    let z64 = b.bits(0, Ty::U64, 0);
    let nz = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[rem_bits, z64])));
    let rem_v2 = b.add(0, Ty::V(Scalar::U32, 2), Op::Bitcast(rem_bits));
    let rem_lo = b.add(0, Ty::U32, Op::Extract { value: rem_v2, index: 0 });
    let ff1 = b.add(0, Ty::U32, Op::Int(IntOp::FindLsb, Args::new(&[rem_lo])));
    let _rd = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[lane, ff1])));
    let (y, n) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: nz, yes: edge(y), no: edge(n) });
    assert!(!super::super::reconstruct_split_masks(&mut b.m), "Cmp(u, 0) must not rewrite when u still feeds FindLsb");
    assert!(matches!(b.op(nz), Op::Int(IntOp::Cmp { op: CmpOp::Lg, .. }, _)));
}

#[test]
fn w7a_if_convert_diamonds_bottom_up_with_select_hoist() {
    use crate::v2::cfg::{BlockId, StructuredNode};
    use super::super::super::verify::{Facts, check};
    let mut b = Build::new(Width::W32);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let c1 = b.add(0, Ty::BOOL, Op::Input(Input::UserSgpr(0)));
    let c2 = b.add(0, Ty::BOOL, Op::Input(Input::UserSgpr(1)));
    let a = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    let bv = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(3)));
    let cv = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(4)));
    let (outer_arm, inner_arm, inner_join, outer_join) = (b.block(), b.block(), b.block(), b.block());
    b.term(0, Terminator::If { condition: c1, yes: edge(outer_arm), no: edge(outer_join) });
    let e_oa = b.add(outer_arm, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    b.term(outer_arm, Terminator::If { condition: c2, yes: edge(inner_arm), no: edge(inner_join) });
    let e_ia = b.add(inner_arm, Ty::Effect, Op::Phi(vec![(from(outer_arm, 0), e_oa)]));
    let q = b.add(inner_arm, Ty::U32, Op::Phi(vec![(from(outer_arm, 0), a)]));
    b.term(inner_arm, Terminator::Jump(edge(inner_join)));
    let e_ij = b.add(inner_join, Ty::Effect, Op::Phi(vec![(from(outer_arm, 1), e_oa), (from(inner_arm, 0), e_ia)]));
    let p_in = b.add(inner_join, Ty::U32, Op::Phi(vec![(from(outer_arm, 1), bv), (from(inner_arm, 0), q)]));
    b.term(inner_join, Terminator::Jump(edge(outer_join)));
    let e_oj = b.add(outer_join, Ty::Effect, Op::Phi(vec![(from(0, 1), e0), (from(inner_join, 0), e_ij)]));
    let p_out = b.add(outer_join, Ty::U32, Op::Phi(vec![(from(0, 1), cv), (from(inner_join, 0), p_in)]));
    b.add(outer_join, Ty::Effect, store(e_oj, p_out, EXEC));
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![
                StructuredNode::If { header: BlockId(outer_arm), yes: vec![StructuredNode::Block(BlockId(inner_arm))], no: vec![], merge: BlockId(inner_join) },
                StructuredNode::Block(BlockId(inner_join)),
            ],
            no: vec![],
            merge: BlockId(outer_join),
        },
        StructuredNode::Return(BlockId(outer_join)),
    ];
    let mut facts = Facts::of(&b.m);
    let remap = super::super::if_convert_diamonds(&mut b.m).expect("convert").expect("both nested diamonds convert");
    facts.renumber(&remap);
    check(&b.m, &mut facts).expect("nested converted module verifies");
    assert!(!super::super::regions_have_if(&b.m.regions), "both inner and outer diamonds must collapse bottom-up");
}

#[test]
fn cfg_reach_exact_on_nested_loops_and_diamonds() {
    let mut b = Build::new(Width::W32);
    let cond = b.bits(0, Ty::BOOL, 1);
    let init = b.bits(0, Ty::U32, 0);
    let one = b.bits(0, Ty::U32, 1);
    let (outer, inner, latch, join, tail) = (b.block(), b.block(), b.block(), b.block(), b.block());
    b.term(0, Terminator::Jump(edge(outer)));
    b.term(outer, Terminator::If { condition: cond, yes: edge(inner), no: edge(join) });
    b.term(inner, Terminator::If { condition: cond, yes: edge(inner), no: edge(latch) });
    b.term(latch, Terminator::Jump(edge(outer)));
    b.term(join, Terminator::Jump(edge(tail)));
    let outer_phi = b.add(outer, Ty::U32, Op::Phi(vec![(from(0, 0), init), (from(latch, 0), one)]));
    let pre_val = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[init, one])));
    let in_val = b.add(inner, Ty::U32, Op::Int(IntOp::Add, Args::new(&[outer_phi, one])));
    let cr = super::super::CfgReach::of(&b.m).expect("small CFG builds CfgReach");
    assert!(cr.reaches(0, tail) && cr.reaches(outer, latch) && cr.reaches(latch, outer) && cr.reaches(inner, outer));
    assert!(!cr.reaches(outer, 0) && !cr.reaches(join, outer) && !cr.reaches(tail, inner));
    let deps = super::super::Deps::of(&b.m, Some(cr.clone()), None, None);
    assert!(deps.cfg_reach.is_some(), "every dependency of valid SSA follows the CFG");
    let loops = super::super::Loops::with_cfg_reach(Some(cr));
    let arms = vec![(from(0, 0), init), (from(latch, 0), one)];
    assert!(loops.invariant_across(&b.m, &arms, pre_val));
    assert!(!loops.invariant_across(&b.m, &arms, in_val));
    let (bl, _, _) = counted_loop();
    let bl_deps = super::super::Deps::of(&bl.m, super::super::CfgReach::of(&bl.m), None, None);
    assert!(bl_deps.cfg_reach.is_none(), "an unplaced blind lane op disables CFG pruning");
}


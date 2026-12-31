use super::*;
use crate::v2::contracts::RELEASED;

#[derive(Clone, Copy, PartialEq)]
enum Body {
    /// A store under `x` and a `Select(LaneBit(x), n, old)` register write.
    Masked,
    /// The store runs under the outer EXEC, so an empty `x` still writes.
    WideStore,
    /// A workgroup barrier no later barrier follows, which an empty wave may meet.
    Barrier,
    /// A workgroup barrier with another past the merge, which an empty wave must still skip.
    LaterBarrier,
    /// The register is written unmasked, so the merge sees `n`, not the skip value.
    Unmasked,
    /// 6eea's shape: a descriptor-bound scalar load under `x` feeds `n`, then a barrier no later barrier follows.
    ScalarRead,
    /// As `ScalarRead` through a raw pointer, which an empty `x` could still dereference.
    RawScalarRead,
}

/// `0: x = EXEC & Ballot(id < 3); if Any(x) -> 1 else 2; 1: body -> 2; 2: p = phi(0.1 id, 1.0 r); store p under EXEC`.
fn skip_diamond(body: Body) -> Build {
    use crate::v2::cfg::{BlockId, StructuredNode};
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k = b.bits(0, Ty::U32, 3);
    let cmp = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[id, k])));
    let vcc = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[cmp])));
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[x])));
    let (then, join) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: any, yes: edge(then), no: edge(join) });
    b.term(then, Terminator::Jump(edge(join)));
    b.m.blocks[then].exec = ExecMask(x);
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(then))], no: vec![], merge: BlockId(join) },
        StructuredNode::Return(BlockId(join)),
    ];
    let e1 = b.add(then, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let (e1, base) = if matches!(body, Body::ScalarRead | Body::RawScalarRead) {
        let mut load = access(MemOp::Load, MemSpace::Scalar, e1, x);
        if body == Body::ScalarRead {
            let table = b.add(then, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Cbv }));
            load.descriptor = Some(table);
            load.address = Address::Offset { index: None, offset: None, soffset: None, constant: 24 };
        } else {
            let pointer = b.add(0, Ty::U64, Op::Input(Input::UserSgpr(0)));
            load.address = Address::Pointer { address: pointer, offset: None, constant: 24 };
        }
        load.result = Some(Ty::U32);
        let read = b.add(then, Ty::Effect, Op::Mem(Box::new(load)));
        (read, b.add(then, Ty::U32, Op::Loaded(EffectId(read))))
    } else {
        (e1, id)
    };
    let n = b.add(then, Ty::U32, Op::Int(IntOp::Add, Args::new(&[base, k])));
    let lanes = if body == Body::WideStore { EXEC } else { x };
    let e1 = if matches!(body, Body::Barrier | Body::LaterBarrier | Body::ScalarRead | Body::RawScalarRead) {
        let bar = IoAccess { after: EffectId(e1), op: IoOp::Barrier { scope: BarrierScope::Workgroup }, lanes: ExecMask(x), guard: None };
        b.add(then, Ty::Effect, Op::Io(Box::new(bar)))
    } else {
        b.add(then, Ty::Effect, store(e1, n, lanes))
    };
    let r = if body == Body::Unmasked {
        n
    } else {
        let bit = b.add(then, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
        b.add(then, Ty::U32, Op::Select { condition: bit, yes: n, no: id })
    };
    let ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(0, 1), e0), (from(then, 0), e1)]));
    let p = b.add(join, Ty::U32, Op::Phi(vec![(from(0, 1), id), (from(then, 0), r)]));
    let ej = b.add(join, Ty::Effect, store(ej, p, EXEC));
    if body == Body::LaterBarrier {
        let bar = IoAccess { after: EffectId(ej), op: IoOp::Barrier { scope: BarrierScope::Workgroup }, lanes: ExecMask(EXEC), guard: None };
        b.add(join, Ty::Effect, Op::Io(Box::new(bar)));
    }
    b
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Steer {
    /// The branch runs under `x`; its arm stores under `x` and writes `Select(LaneBit(x), n, id)`.
    Masked,
    /// The branch header runs under the wider EXEC.
    WideHeader,
    /// The arm stores under EXEC.
    WideStore,
    /// The arm writes `n` unmasked and the merge is stored under EXEC.
    Diverging,
    /// The arm writes `n` unmasked and the merge is stored under `x`.
    DivergingNarrow,
}

/// 1250's shape: `0: x = EXEC & Ballot(id < 3); if Any(x) -> 1 else 2; 1: f = id + 3 -> 2;
/// 2 (EXEC x): p = phi(0.1 refused, 1.0 f); if p != 0 -> 3 else 4; 3: store, r -> 4; 4: q = phi(2.1 id, 3.0 r); store q`.
fn steered(steer: Steer) -> Build {
    use crate::v2::cfg::{BlockId, StructuredNode};
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let root = b.add(0, Ty::U32, Op::Refused(WORDS));
    let k3 = b.bits(0, Ty::U32, 3);
    let below = cmp(&mut b, CmpOp::Lt, false, id, k3);
    let vcc = ballot(&mut b, 0, below);
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[x])));
    let [fill, head, arm, join] = [(); 4].map(|_| b.block());
    b.term(0, Terminator::If { condition: any, yes: edge(fill), no: edge(head) });
    b.m.blocks[fill].exec = ExecMask(x);
    let ef = b.add(fill, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let f = b.add(fill, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k3])));
    b.term(fill, Terminator::Jump(edge(head)));
    if steer != Steer::WideHeader {
        b.m.blocks[head].exec = ExecMask(x);
    }
    let eh = b.add(head, Ty::Effect, Op::Phi(vec![(from(0, 1), e0), (from(fill, 0), ef)]));
    let p = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 1), root), (from(fill, 0), f)]));
    let zero = b.bits(head, Ty::U32, 0);
    let nonzero = b.add(head, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[p, zero])));
    b.term(head, Terminator::If { condition: nonzero, yes: edge(arm), no: edge(join) });
    b.m.blocks[arm].exec = ExecMask(x);
    let ea = b.add(arm, Ty::Effect, Op::Phi(vec![(from(head, 0), eh)]));
    let n = b.add(arm, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, id])));
    let ea = b.add(arm, Ty::Effect, store(ea, n, if steer == Steer::WideStore { EXEC } else { x }));
    let r = if matches!(steer, Steer::Diverging | Steer::DivergingNarrow) {
        n
    } else {
        let bit = b.add(arm, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
        b.add(arm, Ty::U32, Op::Select { condition: bit, yes: n, no: id })
    };
    b.term(arm, Terminator::Jump(edge(join)));
    let ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(head, 1), eh), (from(arm, 0), ea)]));
    let q = b.add(join, Ty::U32, Op::Phi(vec![(from(head, 1), id), (from(arm, 0), r)]));
    b.add(join, Ty::Effect, store(ej, q, if steer == Steer::DivergingNarrow { x } else { EXEC }));
    let block = |k: usize| StructuredNode::Block(BlockId(k));
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![block(fill)], no: vec![], merge: BlockId(head) },
        StructuredNode::If { header: BlockId(head), yes: vec![block(arm)], no: vec![], merge: BlockId(join) },
        StructuredNode::Return(BlockId(join)),
    ];
    b
}

#[test]
fn a_refused_arm_steering_a_branch_whose_exec_is_empty_on_its_route_is_unread() {
    for steer in [Steer::Masked, Steer::DivergingNarrow] {
        let mut b = steered(steer);
        optimize(&mut b, false).unwrap_or_else(|e| panic!("{steer:?}: {e:?}"));
        assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0, "{steer:?}");
    }
    for steer in [Steer::WideHeader, Steer::WideStore, Steer::Diverging] {
        assert_eq!(obligation(optimize(&mut steered(steer), false)), WORDS, "{steer:?}: the branch acts on live lanes");
    }
}

#[test]
fn sibling_grid_bounds_jointly_refute_a_mask() {
    let mut b = skip_diamond(Body::Unmasked);
    let [a, c, d, e, f] = [1, 2, 4, 8, 16].map(|k| b.bits(0, Ty::Mask, k));
    let mut bin = |op, x, y| b.add(0, Ty::Mask, Op::Mask(op, Args::new(&[x, y])));
    let cf = bin(MaskOp::Or, c, f);
    let df = bin(MaskOp::Or, d, f);
    let left = bin(MaskOp::Or, cf, a);
    let middle = bin(MaskOp::Or, df, a);
    let right = bin(MaskOp::Or, cf, e);
    let possible = bin(MaskOp::AndN2, left, middle);
    let impossible = bin(MaskOp::AndN2, possible, right);
    let tree = super::super::Tree::of(&b.m);
    assert!(super::super::empty_masks(&mut b.m, &tree));
    assert!(matches!(b.m.values[possible.index()].op, Op::Mask(..)));
    assert!(matches!(b.m.values[impossible.index()].op, Op::Bits(0)));
}

#[test]
fn grid_bounds_on_successive_branches_force_only_the_implied_edge() {
    for sign in [false, true] {
        let mut b = Build::new(Width::W32);
        let ty = if sign { Ty::U32 } else { Ty::Mask };
        let [a, c, d, e, f] = [1, 2, 4, 8, 16].map(|k| b.bits(0, ty, k));
        let zero = b.bits(0, Ty::U32, 0);
        let mut test = |x, y, z| {
            let or = |a, b| {
                let args = Args::new(&[a, b]);
                if sign { Op::Int(IntOp::Or, args) } else { Op::Mask(MaskOp::Or, args) }
            };
            let xy = b.add(0, ty, or(x, y));
            let xyz = b.add(0, ty, or(xy, z));
            let op = if sign {
                Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: true }, Args::new(&[xyz, zero]))
            } else {
                Op::Mask(MaskOp::Any, Args::new(&[xyz]))
            };
            b.add(0, Ty::BOOL, op)
        };
        let tests = [test(c, f, a), test(d, f, a), test(c, f, e)];
        let blocks = branch_chain(&mut b, &tests);
        let Terminator::If { yes, no, .. } = &mut b.m.blocks[blocks[1]].terminator else { unreachable!() };
        std::mem::swap(yes, no);
        super::super::fold_branch_paths(&mut b.m);
        assert_eq!(condition(&b, blocks[1]), tests[1]);
        assert_eq!(b.op(condition(&b, blocks[2])), &Op::Bits(1));
    }
}

#[test]
fn empty_skip_repairs_the_merge_even_without_flattening() {
    let mut b = skip_diamond(Body::Unmasked);
    let Terminator::If { condition, .. } = b.m.blocks[0].terminator else { unreachable!() };
    b.m.values[condition.index()].op = Op::Bits(0);
    b.run(false);
    assert_eq!(branches(&b), 0);
    assert_eq!(b.m.blocks.len(), 2);
}

#[test]
fn execz_skip_over_a_masked_body_flattens_into_one_block() {
    let mut b = skip_diamond(Body::Masked);
    b.run(true);
    assert_eq!(branches(&b), 0, "the skip branch is elided");
    assert_eq!(b.m.blocks.len(), 1, "the jump chain merges into the entry");
    assert_eq!(b.count(|op| matches!(op, Op::Phi(_))), 0);
    let stores: Vec<_> = b.m.values.iter().filter_map(|v| match &v.op {
        Op::Mem(a) => Some((a.lanes.0, a.data.as_slice()[0])),
        _ => None,
    }).collect();
    assert_eq!(stores.len(), 2, "both stores survive");
    // A whole compute group's `EXEC & Ballot(c)` is the ballot alone.
    assert!(matches!(b.op(stores[0].0), Op::Mask(MaskOp::Ballot, _)), "the body store keeps its lanes");
    let Op::Select { condition, .. } = b.op(stores[1].1) else {
        panic!("the merge value is the lane select: {:?}", b.op(stores[1].1))
    };
    assert!(matches!(b.op(*condition), Op::Mask(MaskOp::LaneBit, _)), "emit lowers the lane bit");
    let mut kept = skip_diamond(Body::Masked);
    kept.run(false);
    assert_eq!(branches(&kept), 1, "not without the optional transforms");
}

/// PS: `if Any(x) { l = Read(v, Select(Any(g), FindLsb(g), 0)); scalar load at l under x }`, `x = Wqm(EXEC) & Ballot(v < 3)`,
/// `g` = `x`, or `x & Ballot(v < 2)` if `narrow`.
fn first_lane_skip(narrow: bool) -> Build {
    use crate::v2::cfg::{BlockId, StructuredNode};
    let mut b = Build::new(Width::W64);
    b.m.stage = HwStage::Ps;
    b.m.workgroup_size = None;
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let coord = b.add(0, Ty::F32, Op::Sys(SysValue::FragCoord(0)));
    let v = b.add(0, Ty::U32, Op::Bitcast(coord));
    let [k2, k3, zero] = [2, 3, 0].map(|k| b.bits(0, Ty::U32, k));
    let wqm = b.add(0, Ty::Mask, Op::Mask(MaskOp::Wqm, Args::new(&[EXEC])));
    let c = cmp(&mut b, CmpOp::Lt, false, v, k3);
    let vcc = ballot(&mut b, 0, c);
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[wqm, vcc])));
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[x])));
    let (then, join) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: any, yes: edge(then), no: edge(join) });
    b.term(then, Terminator::Jump(edge(join)));
    b.m.blocks[then].exec = ExecMask(x);
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(then))], no: vec![], merge: BlockId(join) },
        StructuredNode::Return(BlockId(join)),
    ];
    let e1 = effect_phi(&mut b, then, vec![(from(0, 0), e0)]);
    let (g, any_g) = if narrow {
        let c2 = b.add(then, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[v, k2])));
        let vcc2 = ballot(&mut b, then, c2);
        let g = b.add(then, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[x, vcc2])));
        (g, b.add(then, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[g]))))
    } else {
        (x, any)
    };
    let lsb = b.add(then, Ty::U32, Op::Mask(MaskOp::FindLsb, Args::new(&[g])));
    let lane = b.add(then, Ty::U32, Op::Select { condition: any_g, yes: lsb, no: zero });
    let read = b.add(then, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[v, lane])));
    let table = b.add(then, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Cbv }));
    let mut load = access(MemOp::Load, MemSpace::Scalar, e1, x);
    load.descriptor = Some(table);
    load.address = Address::Offset { index: None, offset: None, soffset: Some(read), constant: 0 };
    load.result = Some(Ty::U32);
    let e1 = b.add(then, Ty::Effect, Op::Mem(Box::new(load)));
    effect_phi(&mut b, join, vec![(from(0, 1), e0), (from(then, 0), e1)]);
    b
}

/// The empty-case lane of the module's one first-lane read.
fn first_lane_fallback(b: &Build) -> Op {
    let reads: Vec<&Args> = b.m.values.iter().filter_map(|v| match &v.op {
        Op::Lane(LaneOp::Read, a) => Some(a),
        _ => None,
    }).collect();
    let &[a] = reads.as_slice() else { panic!("one read stays: {reads:?}") };
    let Op::Select { no, .. } = b.op(a.as_slice()[1]) else { panic!("the lane stays a first-lane select: {:?}", b.op(a.as_slice()[1])) };
    b.op(*no).clone()
}

#[test]
fn a_flattened_skip_reads_its_first_lane_fallback_from_a_running_lane() {
    let mut b = first_lane_skip(false);
    b.run(true);
    assert_eq!(branches(&b), 0, "the skip branch is elided");
    let Op::Mask(MaskOp::FindLsb, a) = first_lane_fallback(&b) else { panic!("{:?}", first_lane_fallback(&b)) };
    assert_eq!(b.op(a.as_slice()[0]), &Op::EntryExec, "an empty x reads the first lane the host runs");
    let mut narrow = first_lane_skip(true);
    narrow.run(true);
    assert_eq!(branches(&narrow), 0, "the skip branch is elided");
    assert_eq!(first_lane_fallback(&narrow), Op::Bits(0), "an inner mask may be empty while x is not");
}

/// The block under the skip of `skip_diamond`, with `work` more additions in a chain and `fetches` buffer reads.
fn loaded_skip(body: Body, work: usize, fetches: usize) -> Build {
    let mut b = skip_diamond(body);
    let block = b.m.blocks.iter().position(|blk| blk.exec.0 != EXEC && !blk.instructions.is_empty()).expect("the masked block");
    let (x, one) = (b.m.blocks[block].exec.0, b.bits(0, Ty::U32, 1));
    let mut chain = one;
    for _ in 0..work {
        chain = b.add(block, Ty::U32, Op::Int(IntOp::Add, Args::new(&[chain, one])));
    }
    let entry = b.m.blocks[0].instructions[0];
    for _ in 0..fetches {
        let mut load = access(MemOp::Load, MemSpace::Buffer, entry, x);
        load.result = Some(Ty::U32);
        b.add(block, Ty::Effect, Op::Mem(Box::new(load)));
    }
    b
}

#[test]
fn a_skip_over_much_arithmetic_stays() {
    let dropped = |body, work, fetches| {
        let mut b = loaded_skip(body, work, fetches);
        b.m.stage = HwStage::Cs;
        super::super::elide_skip_branches(&mut b.m)
    };
    assert!(dropped(Body::Masked, 8, 0), "a short block is cheaper flat");
    assert_eq!(dropped(Body::Masked, 60, 0), !RELEASED.keep_skips, "arithmetic no lane wants is skipped");
    assert_eq!(dropped(Body::Masked, 60, 2), !RELEASED.keep_skips, "outside of loops its fetches do not matter");
    assert!(dropped(Body::Barrier, 200, 0), "an empty wave meets the barrier where that is proven to be right");
}

#[test]
fn the_stage_and_a_loop_of_fetches_decide_which_large_blocks_keep_their_branch() {
    let worth = |stage, fetches, in_loop| {
        let mut b = loaded_skip(Body::Masked, 60, fetches);
        b.m.stage = stage;
        let block = b.m.blocks.iter().position(|blk| blk.exec.0 != EXEC && !blk.instructions.is_empty()).expect("the masked block");
        super::super::skip_cost::worth_a_branch(&b.m, &[block], in_loop)
    };
    for stage in [HwStage::Cs, HwStage::Ps] {
        assert!(worth(stage, 0, true) && worth(stage, 1, false), "{stage:?}");
        assert_eq!(worth(stage, 1, true), stage == HwStage::Ps, "{stage:?}: few waves wait for one fetch after the other");
    }
    assert!(!worth(HwStage::Ms, 0, false), "every wave of a mesh stage needs its one large block");
}

#[test]
fn execz_skip_stays_when_an_empty_exec_could_still_act() {
    for body in [Body::WideStore, Body::LaterBarrier, Body::Unmasked, Body::RawScalarRead] {
        let mut b = skip_diamond(body);
        b.run(true);
        assert_eq!(branches(&b), 1, "the skip guards the body");
    }
}

/// 203f's shape after Rule 4: `0: x = EXEC & Ballot(id < 3); if Any(x) -> 1 else 2; 1: store n under x -> 2;
/// 2: p = phi(0.1 id, 1.0 n); s = Select(LaneBit(EXEC \ x), id + id, p); store s under EXEC`, and `p` under EXEC if `leak`.
fn unread_merge(leak: bool) -> Build {
    let mut b = skip_diamond(Body::Unmasked);
    let join = 2;
    let p = b.m.blocks[join].instructions[1];
    let e = b.m.blocks[join].instructions.pop().expect("merge store");
    let id = b.m.values.iter().position(|v| matches!(v.op, Op::Sys(SysValue::LocalId(0)))).map(|i| ValueId(i as u32)).expect("id");
    let x = b.m.blocks[1].exec.0;
    let outside = b.add(join, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[EXEC, x])));
    let bit = b.add(join, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[outside])));
    let other = b.add(join, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, id])));
    let s = b.add(join, Ty::U32, Op::Select { condition: bit, yes: other, no: p });
    let Op::Mem(stored) = &mut b.m.values[e.index()].op else { panic!("merge store") };
    stored.data = Args::new(&[s]);
    b.m.blocks[join].instructions.push(e);
    if leak {
        b.add(join, Ty::Effect, store(e, p, EXEC));
    }
    b
}

#[test]
fn skip_snapshot_survives_rejection_and_expires_when_an_edge_changes() {
    for leak in [false, true] {
        let mut b = unread_merge(leak);
        let mut regions = std::mem::take(&mut b.m.regions);
        let mut skips = super::super::Skips::of(&b.m);
        let p = b.m.blocks[2].instructions[1];
        let x = b.m.blocks[1].exec.0;
        assert_eq!(skips.read_within(&b.m, &[p], x), !leak);
        assert!(skips.reads.is_some());
        assert_eq!(skips.walk(&mut b.m, &mut regions), !leak);
        assert_eq!(skips.reads.is_some(), leak);
    }
}

#[test]
fn execz_skip_flattens_over_a_merge_phi_read_only_within_its_skip_mask() {
    let mut b = unread_merge(false);
    assert!(super::super::elide_skip_branches(&mut b.m), "an empty x observes no merge lane");
    assert_eq!(branches(&b), 0);
    let mut leak = unread_merge(true);
    assert!(!super::super::elide_skip_branches(&mut leak.m), "the merge is stored on lanes outside x");
    assert_eq!(branches(&leak), 1);
}

#[test]
fn execz_skip_over_a_descriptor_bound_scalar_read_and_a_barrier_flattens() {
    let mut b = skip_diamond(Body::ScalarRead);
    b.run(true);
    assert_eq!(branches(&b), 0, "a bounds-checked scalar read on an empty x touches nothing");
    let scalar = |op: &Op| matches!(op, Op::Mem(a) if a.space == MemSpace::Scalar && a.descriptor.is_some());
    assert_eq!(b.count(scalar), 1, "the read stays, now unconditional");
    let mut raw = skip_diamond(Body::RawScalarRead);
    raw.run(true);
    assert_eq!(branches(&raw), 1, "a raw-pointer scalar read could fault on an empty x");
}

#[test]
fn execz_skip_over_a_barrier_no_later_barrier_follows_flattens() {
    let mut b = skip_diamond(Body::Barrier);
    b.run(true);
    assert_eq!(branches(&b), 0, "an empty wave meets no later barrier");
    assert_eq!(b.count(|op| matches!(op, Op::Io(io) if matches!(io.op, IoOp::Barrier { .. }))), 1);
}

/// 2da4's shape: `0: if Any(x) -> ih else merge; ih: if Any(x & y) -> t else j; t: good -> j;
/// j: d = DescriptorPhi(ih.1 skip, t.0 Bound(good)), store DescWord(d) under x -> merge; merge: store id`.
fn outer_skip_over_a_descriptor_merge(skip: DescriptorArm) -> Build {
    use crate::v2::cfg::{BlockId, StructuredNode};
    const DESC: Ty = Ty::Desc(DescKind::Buffer);
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k = b.bits(0, Ty::U32, 3);
    let below = cmp(&mut b, CmpOp::Lt, false, id, k);
    let vcc = ballot(&mut b, 0, below);
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let any_x = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[x])));
    let [ih, t, j, merge] = [(); 4].map(|_| b.block());
    b.term(0, Terminator::If { condition: any_x, yes: edge(ih), no: edge(merge) });
    b.m.blocks[ih].exec = ExecMask(x);
    let eh = effect_phi(&mut b, ih, vec![(from(0, 0), e0)]);
    let one = b.bits(0, Ty::U32, 1);
    let c = cmp(&mut b, CmpOp::Lt, false, id, one);
    let c = ballot(&mut b, ih, c);
    let y = b.add(ih, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[x, c])));
    let any_y = b.add(ih, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[y])));
    b.term(ih, Terminator::If { condition: any_y, yes: edge(t), no: edge(j) });
    b.m.blocks[t].exec = ExecMask(y);
    let et = effect_phi(&mut b, t, vec![(from(ih, 0), eh)]);
    let good = b.add(t, DESC, Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv }));
    b.term(t, Terminator::Jump(edge(j)));
    b.m.blocks[j].exec = ExecMask(x);
    let ej = effect_phi(&mut b, j, vec![(from(ih, 1), eh), (from(t, 0), et)]);
    let d = b.add(j, DESC, Op::DescriptorPhi(vec![(from(ih, 1), skip), (from(t, 0), DescriptorArm::Bound(good))]));
    let w = b.add(j, Ty::U32, Op::DescWord { desc: d, word: DescWord::BufferRecords });
    let ej = b.add(j, Ty::Effect, store(ej, w, x));
    b.term(j, Terminator::Jump(edge(merge)));
    let em = effect_phi(&mut b, merge, vec![(from(0, 1), e0), (from(j, 0), ej)]);
    b.add(merge, Ty::Effect, store(em, id, EXEC));
    let block = |k: usize| StructuredNode::Block(BlockId(k));
    let inner = StructuredNode::If { header: BlockId(ih), yes: vec![block(t)], no: vec![], merge: BlockId(j) };
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![inner, block(j)], no: vec![], merge: BlockId(merge) },
        StructuredNode::Return(BlockId(merge)),
    ];
    b
}

#[test]
fn execz_skip_over_a_pending_descriptor_merge_flattens_but_a_dead_arm_blocks_it() {
    let mut b = outer_skip_over_a_descriptor_merge(DescriptorArm::Pending(WORDS));
    assert_eq!(branches(&b), 2);
    optimize(&mut b, true).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(branches(&b), 1, "the outer skip flattens; the inner one guards its descriptor merge");
    assert_eq!(b.count(|op| matches!(op, Op::DescriptorPhi(a) if matches!(a[0].1, DescriptorArm::Pending(WORDS)))), 1, "Bind still sees the pending arm");
    let route = crate::v2::contracts::WaveModel::IndependentHalves;
    let mut dead = outer_skip_over_a_descriptor_merge(DescriptorArm::Dead(DeadArm { route }));
    optimize(&mut dead, true).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(branches(&dead), 2, "an empty x could reach the arm certified dead");
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Region {
    /// Dpp, swizzle and lane reads feed a store under `x`, then a barrier; no loop.
    Lanes,
    /// A `c = 0..25` loop stores a lane read under `x`; a barrier precedes it.
    Counted,
    /// As `Counted`, but the loop leaves on `c + 1 == id`, which no constant states.
    VaryingBound,
    /// As `Counted`, but the loop stores under EXEC, so an empty `x` still writes.
    WideStore,
    /// a00c's waterfall: `g = phi(x & Ballot(id < 2), rest)` through a `ToBits`/`FromBits` phi, staying while `Any(rest)`.
    Drain,
    /// As `Drain`, but the loop enters with EXEC.
    DrainExecEntry,
    /// As `Drain`, but the loop stays while `Any(Ballot(id < 2))`.
    DrainFreshStay,
    /// As `Drain`, but the bits phi's back arm is `ToBits(rest | EXEC)`.
    DrainBitsEscape,
}

/// 2da4/b8f3's shape: `0: x = EXEC & Ballot(id < 3); if Any(x) -> 1 else 6; 1: lane ops, barrier;
/// loop 2..5 (store under x, c = phi(0, c + 1), leave on c + 1 == bound) -> 7 -> 6; 6: return`.
pub(super) fn skip_region(region: Region) -> Build {
    use crate::v2::cfg::{BlockId, StructuredNode};
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k = b.bits(0, Ty::U32, 3);
    let zero = b.bits(0, Ty::U32, 0);
    let below = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[id, k])));
    let vcc = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[below])));
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[x])));
    let [pre, join] = [(); 2].map(|_| b.block());
    b.term(0, Terminator::If { condition: any, yes: edge(pre), no: edge(join) });
    b.m.blocks[pre].exec = ExecMask(x);
    let e1 = b.add(pre, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let dpp = LaneOp::Dpp { ctrl: DppCtrl::RowShr(1), row_mask: 15, bank_mask: 15, bound_ctrl: true, fetch_inactive: false };
    let shifted = b.add(pre, Ty::U32, Op::Lane(dpp, Args::new(&[id, id])));
    let swizzled = b.add(pre, Ty::U32, Op::Lane(LaneOp::Swizzle(0x1f), Args::new(&[shifted])));
    let read = b.add(pre, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[swizzled, zero])));
    let bar = IoAccess { after: EffectId(e1), op: IoOp::Barrier { scope: BarrierScope::Workgroup }, lanes: ExecMask(x), guard: None };
    let e1 = b.add(pre, Ty::Effect, Op::Io(Box::new(bar)));
    let block = |k: usize| StructuredNode::Block(BlockId(k));
    if region == Region::Lanes {
        let st = b.add(pre, Ty::Effect, store(e1, read, x));
        b.term(pre, Terminator::Jump(edge(join)));
        b.add(join, Ty::Effect, Op::Phi(vec![(from(0, 1), e0), (from(pre, 0), st)]));
        b.m.regions = vec![
            StructuredNode::If { header: BlockId(0), yes: vec![block(pre)], no: vec![], merge: BlockId(join) },
            StructuredNode::Return(BlockId(join)),
        ];
        return b;
    }
    if matches!(region, Region::Drain | Region::DrainExecEntry | Region::DrainFreshStay | Region::DrainBitsEscape) {
        return drain_region(b, region, [pre, join], [e0, e1, id, x]);
    }
    let [head, body, cont, brk, after] = [(); 5].map(|_| b.block());
    for blk in [head, body, cont, brk, after] {
        b.m.blocks[blk].exec = ExecMask(x);
    }
    b.term(pre, Terminator::Jump(edge(head)));
    let eh = b.add(head, Ty::Effect, Op::Phi(vec![(from(pre, 0), e1)]));
    let c = b.add(head, Ty::U32, Op::Phi(vec![(from(pre, 0), zero)]));
    b.term(head, Terminator::Jump(edge(body)));
    let eb = b.add(body, Ty::Effect, Op::Phi(vec![(from(head, 0), eh)]));
    let st = b.add(body, Ty::Effect, store(eb, read, if region == Region::WideStore { EXEC } else { x }));
    let one = b.bits(body, Ty::U32, 1);
    let c1 = b.add(body, Ty::U32, Op::Int(IntOp::Add, Args::new(&[c, one])));
    let bound = if region == Region::VaryingBound { id } else { b.bits(body, Ty::U32, 25) };
    let done = b.add(body, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[c1, bound])));
    b.term(body, Terminator::If { condition: done, yes: edge(brk), no: edge(cont) });
    let ec = b.add(cont, Ty::Effect, Op::Phi(vec![(from(body, 1), st)]));
    b.term(cont, Terminator::Continue(edge(head)));
    let ek = b.add(brk, Ty::Effect, Op::Phi(vec![(from(body, 0), st)]));
    b.term(brk, Terminator::Break(edge(after)));
    let ea = b.add(after, Ty::Effect, Op::Phi(vec![(from(brk, 0), ek)]));
    b.term(after, Terminator::Jump(edge(join)));
    b.add(join, Ty::Effect, Op::Phi(vec![(from(0, 1), e0), (from(after, 0), ea)]));
    for (phi, next) in [(eh, ec), (c, c1)] {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms.push((from(cont, 0), next));
    }
    let test = StructuredNode::If {
        header: BlockId(body),
        yes: vec![StructuredNode::Break(BlockId(brk))],
        no: vec![],
        merge: BlockId(cont),
    };
    let looped = StructuredNode::Loop {
        header: BlockId(head),
        body: vec![test, StructuredNode::Continue(BlockId(cont))],
        exit: vec![],
        continuing: BlockId(cont),
        merge: BlockId(after),
    };
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![block(pre), looped, block(after)], no: vec![], merge: BlockId(join) },
        StructuredNode::Return(BlockId(join)),
    ];
    b
}

/// `skip_region`'s drain tail: `pre` jumps into loop `head..body` that reads `id` from `g`'s first lane, stores
/// under `hit = g & Ballot(r == id)` and stays while `Any(FromBits(bits) & !hit)`; it leaves through `after` to `join`.
fn drain_region(mut b: Build, region: Region, [pre, join]: [usize; 2], [e0, e1, id, x]: [ValueId; 4]) -> Build {
    use crate::v2::cfg::{BlockId, StructuredNode};
    let k2 = b.bits(pre, Ty::U32, 2);
    let below = b.add(pre, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[id, k2])));
    let fresh = ballot(&mut b, pre, below);
    let entry = if region == Region::DrainExecEntry { EXEC } else { b.add(pre, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[x, fresh]))) };
    let t0 = b.add(pre, Ty::U64, Op::Mask(MaskOp::ToBits, Args::new(&[entry])));
    let [head, body, cont, brk, after] = [(); 5].map(|_| b.block());
    b.term(pre, Terminator::Jump(edge(head)));
    let eh = b.add(head, Ty::Effect, Op::Phi(vec![(from(pre, 0), e1)]));
    let g = b.add(head, Ty::Mask, Op::Phi(vec![(from(pre, 0), entry)]));
    let bits = b.add(head, Ty::U64, Op::Phi(vec![(from(pre, 0), t0)]));
    let f = b.add(head, Ty::Mask, Op::Mask(MaskOp::FromBits, Args::new(&[bits])));
    b.term(head, Terminator::Jump(edge(body)));
    let eb = b.add(body, Ty::Effect, Op::Phi(vec![(from(head, 0), eh)]));
    let any = b.add(body, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[g])));
    let first = b.add(body, Ty::U32, Op::Mask(MaskOp::FindLsb, Args::new(&[g])));
    let zero = b.bits(body, Ty::U32, 0);
    let lane = b.add(body, Ty::U32, Op::Select { condition: any, yes: first, no: zero });
    let r = b.add(body, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[id, lane])));
    let eq = b.add(body, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[r, id])));
    let same = ballot(&mut b, body, eq);
    let hit = b.add(body, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[g, same])));
    let st = b.add(body, Ty::Effect, store(eb, id, hit));
    let rest = b.add(body, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[f, hit])));
    let stay = b.add(body, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[if region == Region::DrainFreshStay { fresh } else { rest }])));
    let back = if region == Region::DrainBitsEscape { b.add(body, Ty::Mask, Op::Mask(MaskOp::Or, Args::new(&[rest, EXEC]))) } else { rest };
    let tb = b.add(body, Ty::U64, Op::Mask(MaskOp::ToBits, Args::new(&[back])));
    b.term(body, Terminator::If { condition: stay, yes: edge(cont), no: edge(brk) });
    for (blk, exec) in [(head, g), (body, g), (cont, rest), (brk, rest), (after, x)] {
        b.m.blocks[blk].exec = ExecMask(exec);
    }
    let ec = b.add(cont, Ty::Effect, Op::Phi(vec![(from(body, 0), st)]));
    b.term(cont, Terminator::Continue(edge(head)));
    let ek = b.add(brk, Ty::Effect, Op::Phi(vec![(from(body, 1), st)]));
    b.term(brk, Terminator::Break(edge(after)));
    let ea = b.add(after, Ty::Effect, Op::Phi(vec![(from(brk, 0), ek)]));
    b.term(after, Terminator::Jump(edge(join)));
    b.add(join, Ty::Effect, Op::Phi(vec![(from(0, 1), e0), (from(after, 0), ea)]));
    for (phi, next) in [(eh, ec), (g, rest), (bits, tb)] {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms.push((from(cont, 0), next));
    }
    let block = |k: usize| StructuredNode::Block(BlockId(k));
    let test = StructuredNode::If { header: BlockId(body), yes: vec![], no: vec![StructuredNode::Break(BlockId(brk))], merge: BlockId(cont) };
    let looped = StructuredNode::Loop {
        header: BlockId(head),
        body: vec![test, StructuredNode::Continue(BlockId(cont))],
        exit: vec![],
        continuing: BlockId(cont),
        merge: BlockId(after),
    };
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![block(pre), looped, block(after)], no: vec![], merge: BlockId(join) },
        StructuredNode::Return(BlockId(join)),
    ];
    b
}

#[test]
fn execz_skip_over_a_drain_loop_whose_stay_mask_is_within_x_flattens() {
    use crate::v2::wave::barriers::BarrierPlan;
    let mut b = skip_region(Region::Drain);
    b.run(true);
    assert_eq!(branches(&b), 1, "only the drain loop's own exit test is left");
    assert_eq!(barriers(&b), 1, "every wave now meets the barrier");
    let Op::Mask(MaskOp::FindLsb, a) = first_lane_fallback(&b) else { panic!("{:?}", first_lane_fallback(&b)) };
    assert_eq!(b.op(a.as_slice()[0]), &Op::EntryExec, "an empty loop mask reads the first lane the host runs");
    BarrierPlan::plan(&b.m).unwrap_or_else(|e| panic!("the barrier is now workgroup-uniform: {e:?}"));
    for region in [Region::DrainExecEntry, Region::DrainFreshStay, Region::DrainBitsEscape] {
        let mut kept = skip_region(region);
        kept.run(true);
        assert_eq!(branches(&kept), 2, "{region:?}: an empty x could still loop");
    }
}

#[test]
fn subsets_follow_loop_phis_and_bit_round_trips_but_not_an_escaping_or() {
    let mut b = Build::new(Width::W64);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k = b.bits(0, Ty::U32, 3);
    let c = cmp(&mut b, CmpOp::Lt, false, id, k);
    let vcc = ballot(&mut b, 0, c);
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let inner = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[x, vcc])));
    let l = b.block();
    let slot = ValueId(u32::MAX);
    let shrink = b.add(l, Ty::Mask, Op::Phi(vec![(from(0, 0), inner), (from(l, 0), slot)]));
    let bits = b.add(l, Ty::U64, Op::Phi(vec![(from(0, 0), slot), (from(l, 0), slot)]));
    let f = b.add(l, Ty::Mask, Op::Mask(MaskOp::FromBits, Args::new(&[bits])));
    let leaving = b.add(l, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[f, vcc])));
    let tb = b.add(l, Ty::U64, Op::Mask(MaskOp::ToBits, Args::new(&[leaving])));
    let grow = b.add(l, Ty::Mask, Op::Phi(vec![(from(0, 0), inner), (from(l, 0), slot)]));
    let widened = b.add(l, Ty::Mask, Op::Mask(MaskOp::Or, Args::new(&[grow, EXEC])));
    let t0 = b.add(0, Ty::U64, Op::Mask(MaskOp::ToBits, Args::new(&[inner])));
    for (phi, arm, next) in [(shrink, 1, leaving), (bits, 0, t0), (bits, 1, tb), (grow, 1, widened)] {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms[arm].1 = next;
    }
    let sub = super::super::subsets(&b.m, 0, &[l], x);
    for v in [inner, shrink, bits, f, leaving, tb] {
        assert!(sub.contains(&v), "{v:?} {:?} ⊆ x", b.op(v));
    }
    assert!(!sub.contains(&grow) && !sub.contains(&widened), "phi(x', Or(phi, EntryExec)) escapes x");
}

fn barriers(b: &Build) -> usize {
    b.count(|op| matches!(op, Op::Io(io) if matches!(io.op, IoOp::Barrier { .. })))
}

#[test]
fn execz_skip_over_pure_lane_ops_flattens() {
    let mut b = skip_region(Region::Lanes);
    b.run(true);
    assert_eq!(branches(&b), 0, "a lane op on an empty x only reads registers");
    assert_eq!(b.count(|op| matches!(op, Op::Lane(..))), 3, "the lane ops stay, now unconditional");
    assert_eq!(barriers(&b), 1);
}

#[test]
fn execz_skip_over_a_counted_loop_and_a_barrier_flattens() {
    let mut b = skip_region(Region::Counted);
    b.run(true);
    assert_eq!(branches(&b), 1, "only the loop's own exit test is left");
    assert!(b.m.blocks.iter().any(|blk| matches!(blk.terminator, Terminator::Continue(_))), "the loop stays");
    assert_eq!(barriers(&b), 1, "every wave now meets the barrier");
}

#[test]
fn execz_skip_stays_over_an_uncounted_loop_or_a_wide_store() {
    for region in [Region::VaryingBound, Region::WideStore] {
        let mut b = skip_region(region);
        b.run(true);
        assert_eq!(branches(&b), 2, "{region:?}: the skip guards the loop");
    }
}


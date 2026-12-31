//! Stale-word, steering, empty-launch, halves waterfall, and broadcast sample tests.
use super::*;
use crate::v2::cfg::{BlockId, StructuredNode};

/// How the stale-flag reader's `If` region runs.
#[derive(Clone, Copy, PartialEq)]
enum FlagArm {
    /// Lane-free reads only: EXEC is empty wherever the stale word is read.
    Inert,
    /// The arm narrows EXEC to `EXEC & Ballot(id < 3)` into the merge, whose EXEC is the phi of both.
    Narrowed,
    /// The arm writes memory.
    Store,
    /// The arm is a loop.
    Loop,
    /// The skip mask does not cover EXEC, so lanes may run the reader.
    Live,
}

/// 73644c6a0b7b5b35 @0x3090: `0: if u < 1 -> 2 else 1; 1: ld = load -> 2; 2: w = phi(0.0 Refused, 1.0 ld),
/// f = phi(0.0 0, 1.0 1); g = EXEC & Select(f == 0, EXEC, Ballot(id < 3)); if Any(g) -> 6 else 3;
/// 3: if Bitcast(Bitcast(w & 1<<20)) == 0 -> 4 else 5; 4: (arm) -> 5; 5: k = phi(3.1 0, 4.0 1); store k under EXEC;
/// if ToBits(EXEC & Ballot(k == 1)) == 0 -> 6 else tail: store -> 6`.
fn stale_flag(arm: FlagArm) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let refused = b.value(0, Ty::U32, Op::Refused("descriptor words used as data"));
    let u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let [zero, one, three, nine] = [0, 1, 3, 9].map(|k| b.value(0, Ty::U32, Op::Bits(k)));
    let id = b.value(0, Ty::U32, Op::Sys(crate::v2::ir::SysValue::LocalId(0)));
    let below = b.value(0, Ty::BOOL, cmp_lt(u, one));
    // The region's EXEC may be empty, unlike a launched wave's.
    let some = b.value(0, Ty::BOOL, cmp_lt(u, nine));
    let exec = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[some])));
    let [load, join, reader, body, merge, exit] = [(); 6].map(|_| b.block());
    let latch = (arm == FlagArm::Loop).then(|| b.block());
    for k in [load, join, reader, body, merge, exit].into_iter().chain(latch) {
        b.effect_phi(k);
    }
    for k in [join, reader, body, merge].into_iter().chain(latch) {
        b.m.blocks[k].exec = ExecMask(exec);
    }
    b.branch(0, below, join, load);
    let d = b.value(load, desc(), root(0));
    let e = b.effect(load, |after| buffer_load(after, d, zero, ValueId(0), true));
    let ld = b.value(load, Ty::U32, Op::Loaded(EffectId(e)));
    b.jump(load, join);
    let w = b.phi(join, Ty::U32);
    b.set_phi(w, vec![(edge_id(0, 0), refused), (edge_id(load, 0), ld)]);
    let f = b.phi(join, Ty::U32);
    b.set_phi(f, vec![(edge_id(0, 0), zero), (edge_id(load, 0), one)]);
    let is_zero = b.value(join, Ty::BOOL, cmp_eq(f, zero));
    let lane = b.value(join, Ty::BOOL, cmp_lt(id, three));
    let other = b.value(join, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lane])));
    let (yes, no) = if arm == FlagArm::Live { (other, exec) } else { (exec, other) };
    let sm = b.value(join, Ty::Mask, Op::Select { condition: is_zero, yes, no });
    let g = b.value(join, Ty::Mask, Op::Mask(MaskOp::And, args(&[exec, sm])));
    let any = b.value(join, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[g])));
    b.branch(join, any, exit, reader);
    let bit = b.value(reader, Ty::U32, Op::Bits(1 << 20));
    let masked = b.value(reader, Ty::U32, Op::Int(IntOp::And, args(&[w, bit])));
    let float = b.value(reader, Ty::F32, Op::Bitcast(masked));
    let cast = b.value(reader, Ty::U32, Op::Bitcast(float));
    let clear = b.value(reader, Ty::BOOL, cmp_eq(cast, zero));
    b.branch(reader, clear, body, merge);
    match arm {
        FlagArm::Store => {
            b.effect(body, |after| global_store(after, zero, one));
        }
        FlagArm::Loop => {
            let latch = latch.unwrap();
            b.branch(body, below, latch, merge);
            b.jump(latch, body);
        }
        _ => {
            let d = b.value(body, desc(), root(1));
            b.effect(body, |after| buffer_load(after, d, zero, ValueId(0), true));
        }
    }
    if arm != FlagArm::Loop {
        b.jump(body, merge);
    }
    if arm == FlagArm::Narrowed {
        let sub = b.value(body, Ty::Mask, Op::Mask(MaskOp::And, args(&[exec, other])));
        if let Terminator::Jump(e) = &mut b.m.blocks[body].terminator {
            e.exec = ExecMask(sub);
        }
        let phi = b.phi(merge, Ty::Mask);
        b.set_phi(phi, vec![(edge_id(reader, 1), exec), (edge_id(body, 0), sub)]);
        b.m.blocks[merge].exec = ExecMask(phi);
    }
    let k = b.phi(merge, Ty::U32);
    let out = usize::from(arm == FlagArm::Loop);
    b.set_phi(k, vec![(edge_id(reader, 1), zero), (edge_id(body, out), one)]);
    let merge_exec = b.m.blocks[merge].exec;
    b.effect(merge, |after| match global_store(after, zero, k) {
        Op::Mem(mut a) => {
            a.lanes = merge_exec;
            Op::Mem(a)
        }
        op => op,
    });
    let tail = b.block();
    b.effect_phi(tail);
    let is_one = b.value(merge, Ty::BOOL, cmp_eq(k, one));
    let voted = b.value(merge, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[is_one])));
    let exec = b.m.blocks[merge].exec.0;
    let live = b.value(merge, Ty::Mask, Op::Mask(MaskOp::And, args(&[exec, voted])));
    let bits = b.value(merge, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[live])));
    let none = b.value(merge, Ty::U64, Op::Bits(0));
    let quiet = b.value(merge, Ty::BOOL, cmp_eq(bits, none));
    b.branch(merge, quiet, exit, tail);
    b.effect(tail, |after| global_store(after, one, one));
    b.jump(tail, exit);
    b.close_effect_phis();
    let body_nodes = match arm {
        FlagArm::Loop => vec![StructuredNode::Loop {
            header: BlockId(body),
            body: vec![StructuredNode::Continue(BlockId(latch.unwrap()))],
            exit: Vec::new(),
            continuing: BlockId(latch.unwrap()),
            merge: BlockId(merge),
        }],
        _ => vec![StructuredNode::Block(BlockId(body))],
    };
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: Vec::new(), no: vec![StructuredNode::Block(BlockId(load))], merge: BlockId(join) },
        StructuredNode::If {
            header: BlockId(join),
            yes: Vec::new(),
            no: vec![
                StructuredNode::If { header: BlockId(reader), yes: body_nodes, no: Vec::new(), merge: BlockId(merge) },
                StructuredNode::If { header: BlockId(merge), yes: Vec::new(), no: vec![StructuredNode::Block(BlockId(tail))], merge: BlockId(exit) },
            ],
            merge: BlockId(exit),
        },
        StructuredNode::Return(BlockId(exit)),
    ];
    b.m.verify().unwrap();
    (b.m, w)
}

#[test]
fn a_stale_word_branched_on_only_under_empty_exec_is_never_read() {
    let route_of = |arm| {
        let (m, w) = stale_flag(arm);
        route(&m, &Placement::of(&m), w, edge_id(0, 0))
    };
    let reader = Err(Some(Observed::Branch { block: 3 }));
    assert_eq!(route_of(FlagArm::Inert), Ok(()), "f = 0 makes g = EXEC, so the reader runs only with EXEC empty and its arms act on nothing");
    assert_eq!(route_of(FlagArm::Narrowed), Ok(()), "the merge's EXEC phi is empty whichever arm ran");
    assert_eq!(route_of(FlagArm::Store), reader, "a write in the arm is not inert");
    assert_eq!(route_of(FlagArm::Loop), reader, "a loop in the arm is not acyclic");
    assert_eq!(route_of(FlagArm::Live), reader, "lanes outside Ballot(id < 3) run the reader");
}

/// `0: s = u < 1 -> 1; 1: c = u < i; if c -> 2 else 3; 2: -> 1; 3: if s -> 4 else 5; 4, 5 -> 6;
/// 6: p = phi(4 u, 5 i)`, branching on `c` at 3 when `looped`: only `s`, defined once, steers.
#[test]
fn a_condition_redefined_in_a_loop_never_steers_a_phi() {
    let steer = |looped: bool| {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let id = b.value(0, Ty::U32, Op::Sys(crate::v2::ir::SysValue::LocalId(0)));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let s = b.value(0, Ty::BOOL, cmp_lt(u, one));
        let [head, latch, out, yes, no, join] = [(); 6].map(|_| b.block());
        for k in [head, latch, out, yes, no, join] {
            b.effect_phi(k);
        }
        b.jump(0, head);
        let c = b.value(head, Ty::BOOL, cmp_lt(u, id));
        b.branch(head, c, latch, out);
        b.jump(latch, head);
        b.branch(out, if looped { c } else { s }, yes, no);
        b.jump(yes, join);
        b.jump(no, join);
        let p = b.phi(join, Ty::U32);
        b.set_phi(p, vec![(edge_id(yes, 0), u), (edge_id(no, 0), id)]);
        b.close_effect_phis();
        b.m.verify().unwrap();
        let place = Placement::of(&b.m);
        let scope = Scope::of(&b.m, &place);
        let arms = Steer::of(&b.m, &scope).0.remove(&p);
        arms.map(|a| a.into_iter().flat_map(|(_, o)| o).map(|(c, _)| c).collect::<Vec<_>>())
    };
    assert!(cyclic_blocks(&Build::cs(Width::W32, [32, 1, 1]).m).iter().all(|&c| !c));
    assert_eq!(steer(false).map(|c| c.into_iter().all(|c| c == ValueId(5))), Some(true), "s at 3 decides which arm p took");
    assert_eq!(steer(true), None, "c has one instance per iteration, so a fact about it may name another");
}

/// What the `-1/0` VGPR flag holds where the stale SGPRs arrive.
#[derive(Clone, Copy, PartialEq)]
enum StaleFlag {
    Clear,
    Set,
    Unknown,
}

/// 0ae69044bfd15035 b166.0: `0: if u < 1 -> 1 else 2; 1: -> 3 (stale); 2: ld = s_load -> 3;
/// 3: w = phi(1 Refused, 2 ld), f = phi(1 stale, 2 -1); if Any(AndN2(e, e & Ballot(f == -1))) -> 7 else 4;
/// 4: if w & 256 == 0 -> 6 else 5; 5: y = Select(LaneBit(e), 1, 0) -> 6; 6: g = phi(4.0 0, 5.0 y); s_load(rfl(g)) -> 7`,
/// every block from 3 on under `e = Ballot(u < 9)`.
fn stale_sgpr(stale: StaleFlag) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let refused = b.value(0, Ty::U32, Op::Refused("descriptor words used as data"));
    let u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let [zero, one, nine, bit, set] = [0, 1, 9, 256, u32::MAX as u64].map(|k| b.value(0, Ty::U32, Op::Bits(k)));
    let below = b.value(0, Ty::BOOL, cmp_lt(u, one));
    let some = b.value(0, Ty::BOOL, cmp_lt(u, nine));
    let e = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[some])));
    let at_stale = match stale {
        StaleFlag::Clear => zero,
        StaleFlag::Set => set,
        StaleFlag::Unknown => b.value(0, Ty::U32, Op::Input(Input::UserSgpr(2))),
    };
    let [skip, load, join, reader, write, merge, exit] = [(); 7].map(|_| b.block());
    for k in [skip, load, join, reader, write, merge, exit] {
        b.effect_phi(k);
    }
    for k in [join, reader, write, merge] {
        b.m.blocks[k].exec = ExecMask(e);
    }
    b.branch(0, below, skip, load);
    b.jump(skip, join);
    let d = b.value(load, desc(), root(0));
    let ld_e = b.effect(load, |after| buffer_load(after, d, zero, ValueId(0), true));
    let ld = b.value(load, Ty::U32, Op::Loaded(EffectId(ld_e)));
    b.jump(load, join);
    let w = b.phi(join, Ty::U32);
    b.set_phi(w, vec![(edge_id(skip, 0), refused), (edge_id(load, 0), ld)]);
    let f = b.phi(join, Ty::U32);
    b.set_phi(f, vec![(edge_id(skip, 0), at_stale), (edge_id(load, 0), set)]);
    let is_set = b.value(join, Ty::BOOL, cmp_eq(f, set));
    let voted = b.value(join, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[is_set])));
    let vcc = b.value(join, Ty::Mask, Op::Mask(MaskOp::And, args(&[e, voted])));
    let rest = b.value(join, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[e, vcc])));
    let any = b.value(join, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[rest])));
    b.branch(join, any, exit, reader);
    let masked = b.value(reader, Ty::U32, Op::Int(IntOp::And, args(&[w, bit])));
    let clear = b.value(reader, Ty::BOOL, cmp_eq(masked, zero));
    b.branch(reader, clear, merge, write);
    let lane = b.value(write, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[e])));
    let y = b.value(write, Ty::U32, Op::Select { condition: lane, yes: one, no: zero });
    b.jump(write, merge);
    let g = b.phi(merge, Ty::U32);
    b.set_phi(g, vec![(edge_id(reader, 0), zero), (edge_id(write, 0), y)]);
    let first = b.value(merge, Ty::U32, Op::Lane(crate::v2::ir::LaneOp::Read, args(&[g, zero])));
    let d = b.value(merge, desc(), root(1));
    b.effect(merge, |after| buffer_load(after, d, first, ValueId(0), true));
    b.jump(merge, exit);
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(skip))], no: vec![StructuredNode::Block(BlockId(load))], merge: BlockId(join) },
        StructuredNode::If {
            header: BlockId(join),
            yes: Vec::new(),
            no: vec![
                StructuredNode::If { header: BlockId(reader), yes: Vec::new(), no: vec![StructuredNode::Block(BlockId(write))], merge: BlockId(merge) },
                StructuredNode::Block(BlockId(merge)),
            ],
            merge: BlockId(exit),
        },
        StructuredNode::Return(BlockId(exit)),
    ];
    b.m.verify().unwrap();
    (b.m, w)
}

#[test]
fn a_stale_sgpr_behind_a_clear_flag_steers_nothing_once_exec_is_empty() {
    let route_of = |stale| {
        let (m, w) = stale_sgpr(stale);
        route(&m, &Placement::of(&m), w, edge_id(1, 0))
    };
    assert_eq!(route_of(StaleFlag::Clear), Ok(()), "f = 0 leaves EXEC empty in the reader, so y = Select(LaneBit(e), 1, 0) is 0 like the other arm");
    let reader = Err(Some(Observed::Branch { block: 4 }));
    assert_eq!(route_of(StaleFlag::Set), reader, "f = -1 lets the reader run in e's lanes");
    assert_eq!(route_of(StaleFlag::Unknown), reader, "an unknown flag proves no lane of e idle");
}

/// 73644c6a0b7b5b35 b120.0: `stale_flag(Inert)` up to its merge `k = phi(reader.1 0, body.0 1)`, then `depth` nested
/// ifs `h: n = m & Ballot(id < i); if Any(n) -> a -> j else j; j: m' = phi(h.1 m, a.0 n)` from `m = base` (EXEC, or
/// an unrelated `Ballot(v < 5)`), and `store k under m'` at the innermost `j`.
fn stale_flag_nested(depth: usize, from_exec: bool) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let refused = b.value(0, Ty::U32, Op::Refused("descriptor words used as data"));
    let u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let v = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let [zero, one, three, five, nine] = [0, 1, 3, 5, 9].map(|k| b.value(0, Ty::U32, Op::Bits(k)));
    let id = b.value(0, Ty::U32, Op::Sys(crate::v2::ir::SysValue::LocalId(0)));
    let below = b.value(0, Ty::BOOL, cmp_lt(u, one));
    let some = b.value(0, Ty::BOOL, cmp_lt(u, nine));
    let exec = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[some])));
    let few = b.value(0, Ty::BOOL, cmp_lt(v, five));
    let unrelated = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[few])));
    let [load, join, reader, body, merge] = [(); 5].map(|_| b.block());
    for k in [load, join, reader, body, merge] {
        b.effect_phi(k);
    }
    for k in [join, reader, body, merge] {
        b.m.blocks[k].exec = ExecMask(exec);
    }
    b.branch(0, below, join, load);
    let d = b.value(load, desc(), root(0));
    let e = b.effect(load, |after| buffer_load(after, d, zero, ValueId(0), true));
    let ld = b.value(load, Ty::U32, Op::Loaded(EffectId(e)));
    b.jump(load, join);
    let w = b.phi(join, Ty::U32);
    b.set_phi(w, vec![(edge_id(0, 0), refused), (edge_id(load, 0), ld)]);
    let f = b.phi(join, Ty::U32);
    b.set_phi(f, vec![(edge_id(0, 0), zero), (edge_id(load, 0), one)]);
    let is_zero = b.value(join, Ty::BOOL, cmp_eq(f, zero));
    let lane = b.value(join, Ty::BOOL, cmp_lt(id, three));
    let other = b.value(join, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lane])));
    let sm = b.value(join, Ty::Mask, Op::Select { condition: is_zero, yes: exec, no: other });
    let g = b.value(join, Ty::Mask, Op::Mask(MaskOp::And, args(&[exec, sm])));
    let any = b.value(join, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[g])));
    let bit = b.value(reader, Ty::U32, Op::Bits(1 << 20));
    let masked = b.value(reader, Ty::U32, Op::Int(IntOp::And, args(&[w, bit])));
    let clear = b.value(reader, Ty::BOOL, cmp_eq(masked, zero));
    b.branch(reader, clear, body, merge);
    let d1 = b.value(body, desc(), root(1));
    b.effect(body, |after| buffer_load(after, d1, zero, ValueId(0), true));
    b.jump(body, merge);
    let k = b.phi(merge, Ty::U32);
    b.set_phi(k, vec![(edge_id(reader, 1), zero), (edge_id(body, 0), one)]);
    let (mut h, mut mask) = (merge, if from_exec { exec } else { unrelated });
    let mut chain = Vec::new();
    for i in 0..depth {
        let [arm, j] = [(); 2].map(|_| b.block());
        b.effect_phi(arm);
        b.effect_phi(j);
        let bound = b.value(h, Ty::U32, Op::Bits(i as u64 + 2));
        let c = b.value(h, Ty::BOOL, cmp_lt(id, bound));
        let vote = b.value(h, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c])));
        let n = b.value(h, Ty::Mask, Op::Mask(MaskOp::And, args(&[mask, vote])));
        let any = b.value(h, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[n])));
        b.branch(h, any, arm, j);
        b.m.blocks[arm].exec = ExecMask(n);
        b.jump(arm, j);
        let next = b.phi(j, Ty::Mask);
        b.set_phi(next, vec![(edge_id(h, 1), mask), (edge_id(arm, 0), n)]);
        b.m.blocks[j].exec = ExecMask(next);
        chain.push(StructuredNode::If { header: BlockId(h), yes: vec![StructuredNode::Block(BlockId(arm))], no: Vec::new(), merge: BlockId(j) });
        (h, mask) = (j, next);
    }
    let exit = b.block();
    b.effect_phi(exit);
    b.branch(join, any, exit, reader);
    b.effect(h, |after| match global_store(after, zero, k) {
        Op::Mem(mut a) => {
            a.lanes = ExecMask(mask);
            Op::Mem(a)
        }
        op => op,
    });
    b.jump(h, exit);
    b.close_effect_phis();
    let mut inner = vec![StructuredNode::If { header: BlockId(reader), yes: vec![StructuredNode::Block(BlockId(body))], no: Vec::new(), merge: BlockId(merge) }];
    inner.extend(chain);
    inner.push(StructuredNode::Block(BlockId(h)));
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: Vec::new(), no: vec![StructuredNode::Block(BlockId(load))], merge: BlockId(join) },
        StructuredNode::If { header: BlockId(join), yes: Vec::new(), no: inner, merge: BlockId(exit) },
        StructuredNode::Return(BlockId(exit)),
    ];
    b.m.verify().unwrap();
    (b.m, w)
}

#[test]
fn a_stale_steered_value_stored_under_a_mask_phi_chain_of_empty_exec_is_never_read() {
    let route_of = |depth, from_exec| {
        let (m, w) = stale_flag_nested(depth, from_exec);
        route(&m, &Placement::of(&m), w, edge_id(0, 0))
    };
    assert_eq!(route_of(1, true), Ok(()), "one phi below the empty EXEC");
    assert_eq!(route_of(8, true), Ok(()), "each mask phi whose taken arm is empty is empty, however deep the chain");
    for depth in [1, 8] {
        assert!(
            matches!(route_of(depth, false), Err(Some(Observed::Read { .. }))),
            "a chain from Ballot(v < 5) may hold lanes that store the steered k ({depth})"
        );
    }
}

/// 6695d7f5e3f6d351 b17.0: `0: if u < 1 -> 2 else 1; 1: ld = load -> 2; 2: w = phi(0.0 Refused, 1.0 ld),
/// f = phi(0.0 0, 1.0 1); g = AndN2(base, Ballot(f == ~0)); if Any(g) -> 5 else 3; 3: if w & 1 == 0 -> 4 else 5;
/// 4: store -> 5`, `base` being `Wqm(EntryExec)` when `launched` else `Ballot(v < 3)`, built as `stage`.
fn empty_launch(launched: bool, stage: HwStage) -> (Module, ValueId) {
    let mut b = Build::ps(Width::W64);
    b.m.stage = stage;
    let refused = b.value(0, Ty::U32, Op::Refused("descriptor words used as data"));
    let u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let v = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let [zero, one, three, ones] = [0, 1, 3, 0xFFFF_FFFF].map(|k| b.value(0, Ty::U32, Op::Bits(k)));
    let below = b.value(0, Ty::BOOL, cmp_lt(u, one));
    let [load, join, reader, body, exit] = [(); 5].map(|_| b.block());
    for k in [load, join, reader, body, exit] {
        b.effect_phi(k);
    }
    b.branch(0, below, join, load);
    let d = b.value(load, desc(), root(0));
    let e = b.effect(load, |after| buffer_load(after, d, zero, ValueId(0), true));
    let ld = b.value(load, Ty::U32, Op::Loaded(EffectId(e)));
    b.jump(load, join);
    let w = b.phi(join, Ty::U32);
    b.set_phi(w, vec![(edge_id(0, 0), refused), (edge_id(load, 0), ld)]);
    let f = b.phi(join, Ty::U32);
    b.set_phi(f, vec![(edge_id(0, 0), zero), (edge_id(load, 0), one)]);
    let base = match launched {
        true => b.value(join, Ty::Mask, Op::Mask(MaskOp::Wqm, args(&[ValueId(0)]))),
        false => {
            let c = b.value(join, Ty::BOOL, cmp_lt(v, three));
            b.value(join, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c])))
        }
    };
    let neg = b.value(join, Ty::BOOL, cmp_eq(f, ones));
    let voted = b.value(join, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[neg])));
    let g = b.value(join, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[base, voted])));
    let any = b.value(join, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[g])));
    b.branch(join, any, exit, reader);
    let masked = b.value(reader, Ty::U32, Op::Int(IntOp::And, args(&[w, one])));
    let clear = b.value(reader, Ty::BOOL, cmp_eq(masked, zero));
    b.branch(reader, clear, body, exit);
    b.effect(body, |after| global_store(after, zero, one));
    b.jump(body, exit);
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, w)
}

#[test]
fn a_read_only_a_wave_launched_with_no_lane_could_reach_is_never_read() {
    let route_of = |launched, stage| {
        let (m, w) = empty_launch(launched, stage);
        route(&m, &Placement::of(&m), w, edge_id(0, 0))
    };
    let reader = Err(Some(Observed::Branch { block: 3 }));
    assert_eq!(route_of(true, HwStage::Ps), Ok(()), "f = 0 makes g = Wqm(EntryExec), never empty in a launched PS wave");
    assert_eq!(route_of(true, HwStage::Cs), Ok(()), "a launched CS wave holds a lane too");
    assert_eq!(route_of(false, HwStage::Ps), reader, "Ballot(v < 3) may be empty");
    assert_eq!(route_of(true, HwStage::Vs), reader, "an NGG wave may launch with EXEC empty");
}

/// db07933e964ee6d6 b204..b207: `0: e = Ballot(u < 9); if Any(e) -> 1 else 2; 1: ld = load -> 2; 2: w = phi(0.1
/// Refused, 1.0 ld) -> 3; 3: P = phi(2 entry, 4 R), lo/hi = phi(2 Half(entry), 4 Half(R)); sel = P & Ballot(Read(w,
/// first of P) == w) -> 4 under sel; 4: R = AndN2(FromBits(Compose[lo, hi]), sel); if Any(R) -> 3 else 5`, with
/// `entry` = `e` or the lane-varying `Ballot(id < 3)`.
fn halves_waterfall(entry_empty: bool) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let refused = b.value(0, Ty::U32, Op::Refused("descriptor words used as data"));
    let u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let [zero, three, nine] = [0, 3, 9].map(|k| b.value(0, Ty::U32, Op::Bits(k)));
    let id = b.value(0, Ty::U32, Op::Sys(crate::v2::ir::SysValue::LocalId(0)));
    let some = b.value(0, Ty::BOOL, cmp_lt(u, nine));
    let e = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[some])));
    let any_e = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[e])));
    let [load, join, head, body, exit] = [(); 5].map(|_| b.block());
    for k in [load, join, head, body, exit] {
        b.effect_phi(k);
    }
    b.branch(0, any_e, load, join);
    let d = b.value(load, desc(), root(0));
    let ld_effect = b.effect(load, |after| buffer_load(after, d, zero, ValueId(0), true));
    let ld = b.value(load, Ty::U32, Op::Loaded(EffectId(ld_effect)));
    b.jump(load, join);
    let w = b.phi(join, Ty::U32);
    b.set_phi(w, vec![(edge_id(0, 1), refused), (edge_id(load, 0), ld)]);
    let entry = match entry_empty {
        true => e,
        false => {
            let lane = b.value(join, Ty::BOOL, cmp_lt(id, three));
            b.value(join, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lane])))
        }
    };
    let half = |b: &mut Build, at: usize, x: ValueId, high: bool| b.value(at, Ty::U32, Op::Mask(MaskOp::Half { high }, args(&[x])));
    let (lo0, hi0) = (half(&mut b, join, entry, false), half(&mut b, join, entry, true));
    b.jump(join, head);
    let p = b.phi(head, Ty::Mask);
    let lo = b.phi(head, Ty::U32);
    let hi = b.phi(head, Ty::U32);
    b.m.blocks[head].exec = ExecMask(p);
    let any_p = b.value(head, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[p])));
    let first = b.value(head, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[p])));
    let lane = b.value(head, Ty::U32, Op::Select { condition: any_p, yes: first, no: zero });
    let r = b.value(head, Ty::U32, Op::Lane(crate::v2::ir::LaneOp::Read, args(&[w, lane])));
    let same = b.value(head, Ty::BOOL, cmp_eq(r, w));
    let vote = b.value(head, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[same])));
    let sel = b.value(head, Ty::Mask, Op::Mask(MaskOp::And, args(&[p, vote])));
    b.jump(head, body);
    if let Terminator::Jump(edge) = &mut b.m.blocks[head].terminator {
        edge.exec = ExecMask(sel);
    }
    b.m.blocks[body].exec = ExecMask(sel);
    let words = b.value(body, Ty::V(crate::v2::ir::Scalar::U32, 2), Op::Compose(vec![lo, hi]));
    let wide = b.value(body, Ty::U64, Op::Bitcast(words));
    let rest = b.value(body, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[wide])));
    let next = b.value(body, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[rest, sel])));
    let (lo1, hi1) = (half(&mut b, body, next, false), half(&mut b, body, next, true));
    let again = b.value(body, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[next])));
    b.branch(body, again, head, exit);
    b.set_phi(p, vec![(edge_id(join, 0), entry), (edge_id(body, 0), next)]);
    b.set_phi(lo, vec![(edge_id(join, 0), lo0), (edge_id(body, 0), lo1)]);
    b.set_phi(hi, vec![(edge_id(join, 0), hi0), (edge_id(body, 0), hi1)]);
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, w)
}

#[test]
fn flag_idiom_stale_arm_unread_through_halves_rebuilt_waterfall_exec() {
    let routed = |entry_empty| {
        let (m, w) = halves_waterfall(entry_empty);
        RouteSession::new(&m, &Placement::of(&m)).routed_away(w, edge_id(0, 1))
    };
    assert!(routed(true), "the waterfall's words move with its EXEC phi, which starts empty where Any(e) is false");
    assert!(!routed(false), "a waterfall entered with Ballot(id < 3) reads the stale word");
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Broadcast {
    /// `Read(x, Any(l) ? lsb(l) : 0)` with `l ⊆ base`, `x`'s clean lanes.
    Guarded,
    /// `Read(x, lsb(l))`: an empty `l` reads an unknown lane.
    Bare,
    /// `l` not within `base`.
    Outside,
}

/// 7364 b206: `0: if u < 1 -> 2 else 1; 1: ld = load -> 2; 2: w = phi(0.0 Refused, 1.0 ld); x = Select(LaneBit(base),
/// 0, w); l = ...; r = Read(x, i); sample(heap[r]) under l & Ballot(v < 5)`, an implicit-lod sample reading quads.
fn broadcast_sample(shape: Broadcast) -> (Module, ValueId) {
    use crate::v2::ir::{Address, LodMode, SampleKind};
    let mut b = Build::ps(Width::W64);
    let refused = b.value(0, Ty::U32, Op::Refused("descriptor words used as data"));
    let u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let v = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let [zero, one, three, five] = [0, 1, 3, 5].map(|k| b.value(0, Ty::U32, Op::Bits(k)));
    let below = b.value(0, Ty::BOOL, cmp_lt(u, one));
    let [load, join, exit] = [(); 3].map(|_| b.block());
    for k in [load, join, exit] {
        b.effect_phi(k);
    }
    b.branch(0, below, join, load);
    let d = b.value(load, desc(), root(0));
    let e = b.effect(load, |after| buffer_load(after, d, zero, ValueId(0), true));
    let ld = b.value(load, Ty::U32, Op::Loaded(EffectId(e)));
    b.jump(load, join);
    let w = b.phi(join, Ty::U32);
    b.set_phi(w, vec![(edge_id(0, 0), refused), (edge_id(load, 0), ld)]);
    let ballot = |b: &mut Build, k: ValueId| {
        let c = b.value(join, Ty::BOOL, cmp_lt(v, k));
        b.value(join, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c])))
    };
    let base = ballot(&mut b, three);
    let in_base = b.value(join, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[base])));
    let x = b.value(join, Ty::U32, Op::Select { condition: in_base, yes: zero, no: w });
    let vote = ballot(&mut b, one);
    let l = match shape {
        Broadcast::Outside => vote,
        _ => b.value(join, Ty::Mask, Op::Mask(MaskOp::And, args(&[base, vote]))),
    };
    let first = b.value(join, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[l])));
    let i = match shape {
        Broadcast::Bare => first,
        _ => {
            let any = b.value(join, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[l])));
            b.value(join, Ty::U32, Op::Select { condition: any, yes: first, no: zero })
        }
    };
    let r = b.value(join, Ty::U32, Op::Lane(crate::v2::ir::LaneOp::Read, args(&[x, i])));
    let shape2 = crate::v2::ir::ImageShape { dim: crate::v2::ir::ImageDim::D2, arrayed: false, msaa: false };
    let image = b.value(join, Ty::Desc(DescKind::Image(shape2)), Op::Descriptor(ResourceProvenance::Heap { index: r, kind: ResourceType::Srv }));
    let sampler = b.value(join, Ty::Desc(DescKind::Sampler), Op::Descriptor(ResourceProvenance::ImmediateSampler([0; 4])));
    let coord = b.value(join, Ty::F32, Op::Bits(0));
    let some = ballot(&mut b, five);
    let lanes = b.value(join, Ty::Mask, Op::Mask(MaskOp::And, args(&[l, some])));
    b.effect(join, |after| match buffer_load(after, image, zero, lanes, false) {
        Op::Mem(mut a) => {
            a.op = MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Implicit, clamp: false });
            a.space = MemSpace::Image;
            a.sampler = Some(sampler);
            a.address = Address::Image { coords: vec![coord, coord], offset: None, bias: None, compare: None, lod: None, gradients: Vec::new() };
            a.result = Some(Ty::F32);
            Op::Mem(a)
        }
        op => op,
    });
    b.jump(join, exit);
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, w)
}

#[test]
fn a_lane_read_at_the_first_lane_of_a_clean_mask_is_clean_in_every_lane_unless_the_mask_is_empty() {
    let route_of = |shape| {
        let (m, w) = broadcast_sample(shape);
        route(&m, &Placement::of(&m), w, edge_id(0, 0))
    };
    assert_eq!(route_of(Broadcast::Guarded), Ok(()), "the sample's quads lie in l, empty wherever the read is not clean");
    assert!(route_of(Broadcast::Bare).is_err(), "lsb of an empty l reads a lane the proof cannot name");
    assert!(route_of(Broadcast::Outside).is_err(), "the first lane of l may lie outside base and hold w");
}

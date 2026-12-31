use super::*;

/// How `traversal`'s loop store and back-edge lanes relate to the header's EXEC phi `X`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Leak {
    /// The store runs under `X` and the back edge keeps lanes within the rewrite mask.
    None,
    /// The store runs under EXEC, wider than `X`.
    WideStore,
    /// The back edge carries lanes `Ballot(q < 5)` past the rewrite mask into `X`.
    BackEdge,
}

/// 0fa0's BVH traversal: `X = phi(x0, xb)`, `p = phi(Select(LaneBit(x0), id, stale), Select(LaneBit(y), id + 3, p))`
/// with `y = EXEC & Ballot(q < 3)` (not within `x0`, so Rule 4 proves neither select), a store of `p` under `X`,
/// and `xb = y` unless the back edge leaks.
fn traversal(root: impl Fn(&mut Build, ValueId) -> ValueId, leak: Leak) -> Build {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (k, k5) = (b.bits(0, Ty::U32, 3), b.bits(0, Ty::U32, 5));
    let stale = root(&mut b, id);
    let ballot_lt = |b: &mut Build, at: usize, v: ValueId, k: ValueId| {
        let c = b.add(at, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[v, k])));
        b.add(at, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])))
    };
    let vcc0 = ballot_lt(&mut b, 0, id, k5);
    let x0 = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc0])));
    let bit0 = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x0])));
    let s0 = b.add(0, Ty::U32, Op::Select { condition: bit0, yes: id, no: stale });
    let (head, exit) = (b.block(), b.block());
    b.term(0, Terminator::Jump(edge(head)));
    let slot = ValueId(u32::MAX);
    let eh = b.add(head, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let x = b.add(head, Ty::Mask, Op::Phi(vec![(from(0, 0), x0)]));
    let p = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), s0)]));
    let q = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), id)]));
    let f = b.add(head, Ty::F32, Op::Bitcast(p));
    let st = b.add(head, Ty::Effect, store(eh, f, if leak == Leak::WideStore { EXEC } else { x }));
    let vcc = ballot_lt(&mut b, head, q, k);
    let y = b.add(head, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let n = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k])));
    let bit = b.add(head, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[y])));
    let s1 = b.add(head, Ty::U32, Op::Select { condition: bit, yes: n, no: p });
    let xb = if leak == Leak::BackEdge { ballot_lt(&mut b, head, q, k5) } else { y };
    let again = b.add(head, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[id, k])));
    b.term(head, Terminator::If { condition: again, yes: edge(head), no: edge(exit) });
    let one = b.bits(0, Ty::U32, 1);
    let q1 = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[q, one])));
    for (phi, next) in [(x, xb), (p, s1), (q, q1), (eh, st)] {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms.push((from(head, 0), next));
        arms.retain(|&(_, a)| a != slot);
    }
    b.add(exit, Ty::Effect, Op::Phi(vec![(from(head, 1), st)]));
    b
}

#[test]
fn a_stale_pc_loop_phi_of_two_selects_read_under_its_exec_phi_is_dropped() {
    let pcs = |b: &Build| b.count(|op| matches!(op, Op::Sys(SysValue::Pc(_))));
    for optional in [false, true] {
        let mut b = traversal(pc_address, Leak::None);
        b.run(optional);
        assert_eq!(pcs(&b), 0, "optional {optional}: X's lanes hold a fresh p on entry and stay within y on the back edge");
        for leak in [Leak::WideStore, Leak::BackEdge] {
            let mut kept = traversal(pc_address, leak);
            kept.run(optional);
            assert_eq!(pcs(&kept), 1, "optional {optional}: {leak:?} lets the store read the stale address");
        }
    }
}

#[test]
fn a_live_refused_loop_phi_read_outside_its_fresh_lanes_still_refuses() {
    let refused = |b: &mut Build, _: ValueId| b.add(0, Ty::U32, Op::Refused(WORDS));
    let mut b = traversal(refused, Leak::None);
    optimize(&mut b, false).unwrap_or_else(|e| panic!("the stale refused arm is never read: {e:?}"));
    for leak in [Leak::WideStore, Leak::BackEdge] {
        let mut kept = traversal(refused, leak);
        assert_eq!(obligation(optimize(&mut kept, false)), WORDS, "{leak:?}");
    }
}

/// How `complement_loop` reads its loop register after the loop.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Exit {
    /// `Select(LaneBit(x), k, q)` under EXEC: lanes in `x` take `k`, the rest hold a fresh `q`.
    Closed,
    /// `q` itself under EXEC, stale on `x`.
    Bare,
    /// `Select(LaneBit(z), k, q)` with `z` unrelated to `x`: lanes in `x \ z` read the stale `q`.
    Other,
}

/// 0fa0's Pc-hi web: `s = Select(LaneBit(x), stale, id)` holds the stale address as its `yes` arm, so it is fresh
/// only outside `x`; loop `q = phi(s, Select(LaneBit(y), id + 3, q))` (or the stale address itself on `y` when
/// `tamper`) keeps that, and the exit reads `q` per `exit`.
fn complement_loop(tamper: bool, exit: Exit) -> Build {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (k3, k5) = (b.bits(0, Ty::U32, 3), b.bits(0, Ty::U32, 5));
    let stale = pc_address(&mut b, id);
    let c0 = cmp(&mut b, CmpOp::Lt, false, id, k5);
    let vcc0 = ballot(&mut b, 0, c0);
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc0])));
    let bitx = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
    let s = b.add(0, Ty::U32, Op::Select { condition: bitx, yes: stale, no: id });
    let c2 = cmp(&mut b, CmpOp::Gt, false, id, k3);
    let vcc2 = ballot(&mut b, 0, c2);
    let z = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc2])));
    let bitz = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[z])));
    let (head, out) = (b.block(), b.block());
    b.term(0, Terminator::Jump(edge(head)));
    let slot = ValueId(u32::MAX);
    let eh = b.add(head, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let q = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), s)]));
    let qc = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), id)]));
    let int_cmp = |b: &mut Build, op: CmpOp, p: ValueId, q: ValueId| {
        b.add(head, Ty::BOOL, Op::Int(IntOp::Cmp { op, signed: false }, Args::new(&[p, q])))
    };
    let c = int_cmp(&mut b, CmpOp::Lt, qc, k3);
    let vcc = ballot(&mut b, head, c);
    let y = b.add(head, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let bity = b.add(head, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[y])));
    let n = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k3])));
    let q2 = b.add(head, Ty::U32, Op::Select { condition: bity, yes: if tamper { stale } else { n }, no: q });
    let one = b.bits(0, Ty::U32, 1);
    let qc1 = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[qc, one])));
    let again = int_cmp(&mut b, CmpOp::Eq, qc, k5);
    b.term(head, Terminator::If { condition: again, yes: edge(head), no: edge(out) });
    for (phi, next) in [(q, q2), (qc, qc1), (eh, eh)] {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms.push((from(head, 0), next));
        arms.retain(|&(_, a)| a != slot);
    }
    let ex = b.add(out, Ty::Effect, Op::Phi(vec![(from(head, 1), eh)]));
    let r = match exit {
        Exit::Closed => b.add(out, Ty::U32, Op::Select { condition: bitx, yes: k5, no: q }),
        Exit::Bare => q,
        Exit::Other => b.add(out, Ty::U32, Op::Select { condition: bitz, yes: k5, no: q }),
    };
    let f = b.add(out, Ty::F32, Op::Bitcast(r));
    b.add(out, Ty::Effect, store(ex, f, EXEC));
    b
}

#[test]
fn a_stale_pc_yes_arm_kept_through_a_loop_phi_is_dropped_where_only_its_complement_lanes_are_read() {
    let pcs = |b: &Build| b.count(|op| matches!(op, Op::Sys(SysValue::Pc(_))));
    for optional in [false, true] {
        let mut b = complement_loop(false, Exit::Closed);
        b.run(optional);
        assert_eq!(pcs(&b), 0, "optional {optional}: q is fresh outside x on entry and on every back edge, and x reads k");
    }
}

/// 6d7f's starvation: a Rule 4 select taken in the same snapshot does not keep Rule 12 from dropping the Pc web.
#[test]
fn a_stale_pc_web_is_dropped_in_a_snapshot_where_rule_4_also_rewrites() {
    let mut b = complement_loop(false, Exit::Closed);
    let id = (0..b.m.values.len()).map(|i| ValueId(i as u32)).find(|&v| matches!(b.op(v), Op::Sys(SysValue::LocalId(0)))).expect("id");
    let k7 = b.bits(0, Ty::U32, 7);
    let c = cmp(&mut b, CmpOp::Lt, false, id, k7);
    let vcc = ballot(&mut b, 0, c);
    let w = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[w])));
    let sel = b.add(0, Ty::U32, Op::Select { condition: bit, yes: k7, no: id });
    let f = b.add(0, Ty::F32, Op::Bitcast(sel));
    let e0 = (0..b.m.values.len()).map(|i| ValueId(i as u32)).find(|&v| matches!(b.op(v), Op::EntryEffect)).expect("entry");
    let st = b.add(0, Ty::Effect, store(e0, f, w));
    for v in b.m.values.iter_mut().filter(|v| v.ty == Ty::Effect) {
        if let Op::Phi(arms) = &mut v.op {
            arms.iter_mut().filter(|(_, a)| *a == e0).for_each(|(_, a)| *a = st);
        }
    }
    assert!(!super::super::stale_roots(&b.m, &super::super::Users::of(&b.m)).is_empty(), "the web starts carried");
    assert!(super::super::elide_masked_selects(&mut b.m));
    assert!(matches!(b.op(sel), Op::Select { yes, no, .. } if yes == no), "Rule 4 takes the select read only under w");
    assert!(super::super::stale_roots(&b.m, &super::super::Users::of(&b.m)).is_empty(), "Rule 12 drops the web in the same call");
}

#[test]
fn a_stale_pc_yes_arm_read_on_its_own_lanes_still_refuses() {
    let pcs = |b: &Build| b.count(|op| matches!(op, Op::Sys(SysValue::Pc(_))));
    for optional in [false, true] {
        for (tamper, exit) in [(false, Exit::Bare), (false, Exit::Other), (true, Exit::Closed)] {
            let mut kept = complement_loop(tamper, exit);
            kept.run(optional);
            assert_eq!(pcs(&kept), 1, "optional {optional}: tamper {tamper} {exit:?} reads the stale address on some lane");
        }
    }
}

/// How `sticky_loop` departs from 41d9's shape.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sticky {
    /// Lanes of `x0` take a fresh value once they run the loop and keep it after dropping out of `X`.
    None,
    /// The exit store runs under EXEC, wider than `x0`.
    WideRead,
    /// `X` enters as `x0 & Ballot(id < 2)`, so lanes of `x0` outside it never take a fresh value.
    NarrowEntry,
    /// The rewrite runs under `y = X & Ballot(q < 3)`, so lanes of `X` outside `y` keep the stale value.
    NarrowRewrite,
}

/// 41d9's Pc web: `X = phi(entry, y)`, `p = phi(stale, s)`, `s = Select(LaneBit(X), id + 3, p)` with `y = X &
/// Ballot(q < 3)`; the exit stores `s` under `x0`. Lanes once in `X` stay fresh as `X` shrinks (`Lit::Diff`).
fn sticky_loop(root: impl Fn(&mut Build, ValueId) -> ValueId, sticky: Sticky) -> Build {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (k2, k3, k5) = (b.bits(0, Ty::U32, 2), b.bits(0, Ty::U32, 3), b.bits(0, Ty::U32, 5));
    let stale = root(&mut b, id);
    let c0 = cmp(&mut b, CmpOp::Lt, false, id, k5);
    let vcc0 = ballot(&mut b, 0, c0);
    let x0 = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc0])));
    let entry = if sticky == Sticky::NarrowEntry {
        let c = cmp(&mut b, CmpOp::Lt, false, id, k2);
        let vcc = ballot(&mut b, 0, c);
        b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[x0, vcc])))
    } else {
        x0
    };
    let (head, out) = (b.block(), b.block());
    b.term(0, Terminator::Jump(edge(head)));
    let slot = ValueId(u32::MAX);
    let eh = b.add(head, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let x = b.add(head, Ty::Mask, Op::Phi(vec![(from(0, 0), entry)]));
    let p = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), stale)]));
    let q = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), id)]));
    b.m.blocks[head].exec = ExecMask(x);
    let c = b.add(head, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[q, k3])));
    let vcc = ballot(&mut b, head, c);
    let y = b.add(head, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[x, vcc])));
    let n = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k3])));
    let rewrite = if sticky == Sticky::NarrowRewrite { y } else { x };
    let bit = b.add(head, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[rewrite])));
    let s = b.add(head, Ty::U32, Op::Select { condition: bit, yes: n, no: p });
    let one = b.bits(0, Ty::U32, 1);
    let q1 = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[q, one])));
    let again = b.add(head, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[y])));
    b.term(head, Terminator::If { condition: again, yes: edge(head), no: edge(out) });
    for (phi, next) in [(x, y), (p, s), (q, q1), (eh, eh)] {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms.push((from(head, 0), next));
        arms.retain(|&(_, a)| a != slot);
    }
    let ex = b.add(out, Ty::Effect, Op::Phi(vec![(from(head, 1), eh)]));
    let f = b.add(out, Ty::F32, Op::Bitcast(s));
    b.add(out, Ty::Effect, store(ex, f, if sticky == Sticky::WideRead { EXEC } else { x0 }));
    b
}

#[test]
fn a_stale_pc_kept_by_lanes_that_left_a_shrinking_loop_mask_is_dropped_where_only_once_active_lanes_read() {
    let pcs = |b: &Build| b.count(|op| matches!(op, Op::Sys(SysValue::Pc(_))));
    for optional in [false, true] {
        let mut b = sticky_loop(pc_address, Sticky::None);
        b.run(optional);
        assert_eq!(pcs(&b), 0, "optional {optional}: every lane of x0 ran the rewrite once and kept its value since");
    }
}

#[test]
fn a_stale_pc_read_on_lanes_a_shrinking_loop_never_rewrote_still_refuses() {
    let pcs = |b: &Build| b.count(|op| matches!(op, Op::Sys(SysValue::Pc(_))));
    for optional in [false, true] {
        for sticky in [Sticky::WideRead, Sticky::NarrowEntry, Sticky::NarrowRewrite] {
            let mut kept = sticky_loop(pc_address, sticky);
            kept.run(optional);
            assert_eq!(pcs(&kept), 1, "optional {optional}: {sticky:?} reads the stale address on some lane");
        }
    }
}

/// A store of `id` under `op(EXEC, Ballot(Bits(k)))` in `stage` with a `group`-thread workgroup.
fn constant_ballot(stage: HwStage, group: u32, k: u64, op: MaskOp) -> Build {
    let mut b = Build::new(Width::W64);
    b.m.stage = stage;
    b.m.workgroup_size = Some([group, 1, 1]);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let c = b.bits(0, Ty::BOOL, k);
    let vcc = ballot(&mut b, 0, c);
    let lanes = b.add(0, Ty::Mask, Op::Mask(op, Args::new(&[EXEC, vcc])));
    b.add(0, Ty::Effect, store(e0, id, lanes));
    b
}

fn store_lanes(b: &Build) -> ValueId {
    b.m.values.iter().find_map(|v| match &v.op {
        Op::Mem(a) => Some(a.lanes.0),
        _ => None,
    }).expect("the store survives")
}

#[test]
fn a_true_ballot_of_a_whole_compute_wave_is_every_lane() {
    let mut b = constant_ballot(HwStage::Ms, 128, 1, MaskOp::And);
    b.run(false);
    assert_eq!(store_lanes(&b), EXEC, "And(EXEC, Ballot(true)) is EXEC in a whole-wave mesh group");
    assert_eq!(b.count(|op| matches!(op, Op::Mask(MaskOp::Ballot, _))), 0);
    for (stage, group) in [(HwStage::Ps, 64), (HwStage::Cs, 48), (HwStage::Vs, 64)] {
        let mut kept = constant_ballot(stage, group, 1, MaskOp::And);
        kept.run(false);
        assert_eq!(kept.count(|op| matches!(op, Op::Bits(k) if *k == u64::MAX)), 0, "{stage:?} {group}: absent or helper lanes stay clear");
    }
}

/// CascadeShadows' S# waterfall in a whole-wave mesh group: `X = phi(x0, X ^ y)`, `y = X & Ballot(c)`, `p = phi(stale, s)`,
/// `s = Select(LaneBit(y), id + 3, p)` while `Any(X ^ y)`; the exit stores `s` under `x0`, or EXEC if `wide`.
fn settled_waterfall(settled: bool, wide: bool) -> Build {
    let mut b = Build::new(Width::W64);
    b.m.stage = HwStage::Ms;
    b.m.workgroup_size = Some([128, 1, 1]);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (k3, k5) = (b.bits(0, Ty::U32, 3), b.bits(0, Ty::U32, 5));
    let stale = b.add(0, Ty::U32, Op::Refused(WORDS));
    let c0 = cmp(&mut b, CmpOp::Lt, false, id, k5);
    let vcc0 = ballot(&mut b, 0, c0);
    let x0 = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc0])));
    let (head, out) = (b.block(), b.block());
    b.term(0, Terminator::Jump(edge(head)));
    let eh = b.add(head, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let x = b.add(head, Ty::Mask, Op::Phi(vec![(from(0, 0), x0)]));
    let p = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), stale)]));
    b.m.blocks[head].exec = ExecMask(x);
    let c = if settled { b.bits(head, Ty::BOOL, 1) } else { cmp(&mut b, CmpOp::Lt, false, id, k3) };
    let vcc = ballot(&mut b, head, c);
    let y = b.add(head, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[x, vcc])));
    let n = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k3])));
    let bit = b.add(head, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[y])));
    let s = b.add(head, Ty::U32, Op::Select { condition: bit, yes: n, no: p });
    let rest = b.add(head, Ty::Mask, Op::Mask(MaskOp::Xor, Args::new(&[x, y])));
    let again = b.add(head, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[rest])));
    b.term(head, Terminator::If { condition: again, yes: edge(head), no: edge(out) });
    for (phi, next) in [(x, rest), (p, s), (eh, eh)] {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms.push((from(head, 0), next));
    }
    let ex = b.add(out, Ty::Effect, Op::Phi(vec![(from(head, 1), eh)]));
    let f = b.add(out, Ty::F32, Op::Bitcast(s));
    b.add(out, Ty::Effect, store(ex, f, if wide { EXEC } else { x0 }));
    b
}

#[test]
fn a_waterfall_whose_compare_settled_true_rewrites_every_lane_it_enters_with() {
    for optional in [false, true] {
        let mut b = settled_waterfall(true, false);
        optimize(&mut b, optional).unwrap_or_else(|e| panic!("optional {optional}: one pass rewrites every lane of x0: {e:?}"));
        assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0, "optional {optional}");
        for (settled, wide) in [(true, true), (false, false)] {
            let mut kept = settled_waterfall(settled, wide);
            assert_eq!(obligation(optimize(&mut kept, optional)), WORDS, "optional {optional}: settled {settled} wide {wide}");
        }
    }
}

/// How `quad_swizzle` departs from 101b's shape.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Quad {
    /// `m = Ballot((mbcnt + (WaveInGroup << 6)) >> s < bound)`, `s` a phi of 2 and 3; swizzle 60 read under `m & p`.
    Lanes,
    /// As `Lanes` with `LocalId` for the lane index and a constant shift of 2.
    LocalId,
    /// Swizzle 0x18, whose `and_mask` drops lane bit 2.
    CrossQuad,
    /// `m = Ballot(LocalId >> 1 < bound)`: pairs, not quads.
    Pairs,
    /// `m = Ballot(LocalId + 1 < bound)`.
    Offset,
    /// The swizzle is stored under EXEC.
    WideReader,
}

/// 101b's quad-per-primitive shape in a whole-wave mesh group: `s = Select(LaneBit(m), id + 3, R)` read only by an
/// intra-quad `ds_swizzle` whose result is stored under `m & Ballot(id < 7)`.
fn quad_swizzle(quad: Quad) -> Build {
    let mut b = Build::new(Width::W64);
    b.m.stage = HwStage::Ms;
    b.m.workgroup_size = Some([128, 1, 1]);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let stale = b.add(0, Ty::U32, Op::Refused(MERGED));
    let bound = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let [k0, k1, k2, k3, k6, k7] = [0, 1, 2, 3, 6, 7].map(|k| b.bits(0, Ty::U32, k));
    let local = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let id = if quad == Quad::Lanes {
        let lo_all = b.bits(0, Ty::Mask, u64::from(u32::MAX));
        let hi_all = b.bits(0, Ty::Mask, u64::from(u32::MAX) << 32);
        let lo = b.add(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: false }, Args::new(&[lo_all, k0])));
        let lane = b.add(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: true }, Args::new(&[hi_all, lo])));
        let wave = b.add(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
        let base = b.add(0, Ty::U32, Op::Int(IntOp::Shl, Args::new(&[wave, k6])));
        b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[lane, base])))
    } else {
        local
    };
    let (key, e) = match quad {
        Quad::Lanes => {
            let (l, r, next) = (b.block(), b.block(), b.block());
            let flip = b.add(0, Ty::BOOL, Op::Input(Input::UserSgpr(1)));
            b.term(0, Terminator::If { condition: flip, yes: edge(l), no: edge(r) });
            b.term(l, Terminator::Jump(edge(next)));
            b.term(r, Terminator::Jump(edge(next)));
            let el = b.add(l, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
            let er = b.add(r, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
            let e = b.add(next, Ty::Effect, Op::Phi(vec![(from(l, 0), el), (from(r, 0), er)]));
            use crate::v2::cfg::{BlockId, StructuredNode};
            b.m.regions = vec![
                StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(l))], no: vec![StructuredNode::Block(BlockId(r))], merge: BlockId(next) },
                StructuredNode::Return(BlockId(next)),
            ];
            let s = b.add(next, Ty::U32, Op::Phi(vec![(from(l, 0), k2), (from(r, 0), k3)]));
            let k31 = b.bits(next, Ty::U32, 31);
            let s = b.add(next, Ty::U32, Op::Int(IntOp::And, Args::new(&[s, k31])));
            (b.add(next, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[id, s]))), e)
        }
        Quad::Pairs => (b.add(0, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[id, k1]))), e0),
        Quad::Offset => (b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k1]))), e0),
        _ => (b.add(0, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[id, k2]))), e0),
    };
    let at = b.m.blocks.len() - 1;
    let c = b.add(at, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[key, bound])));
    let m = ballot(&mut b, at, c);
    let bit = b.add(at, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m])));
    let n = b.add(at, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k3])));
    let s = b.add(at, Ty::U32, Op::Select { condition: bit, yes: n, no: stale });
    let offset = if quad == Quad::CrossQuad { 0x18 } else { 60 };
    let u = b.add(at, Ty::U32, Op::Lane(LaneOp::Swizzle(offset), Args::new(&[s])));
    let below = b.add(at, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[local, k7])));
    let p = ballot(&mut b, at, below);
    let lanes = if quad == Quad::WideReader { EXEC } else { b.add(at, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[m, p]))) };
    b.add(at, Ty::Effect, store(e, u, lanes));
    b
}

#[test]
fn a_stale_arm_read_by_an_intra_quad_swizzle_within_a_quad_uniform_mask_is_discharged() {
    for quad in [Quad::Lanes, Quad::LocalId] {
        let mut b = quad_swizzle(quad);
        optimize(&mut b, false).unwrap_or_else(|e| panic!("{quad:?}: every swizzle source shares its reader's quad: {e:?}"));
        assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0, "{quad:?}");
    }
    for quad in [Quad::CrossQuad, Quad::Pairs, Quad::Offset, Quad::WideReader] {
        assert_eq!(obligation(optimize(&mut quad_swizzle(quad), false)), MERGED, "{quad:?}: some read lane may be stale");
    }
}

#[test]
fn intra_quad_swizzles_keep_lane_bits_2_to_4() {
    for (offset, intra) in [(0x1c, true), (0x3c, true), (0x5c, true), (0x1f, true), (0x8000 | 0xe4, true), (0x18, false), (0x7c, true), (0x9c, false), (0x101f, false), (0x0c1f, true), (0x141f, false)] {
        assert_eq!(super::super::is_intra_quad_swizzle(offset), intra, "{offset:#x}");
    }
}

#[test]
fn a_false_ballot_is_empty_in_every_stage() {
    for stage in [HwStage::Ps, HwStage::Cs, HwStage::Ms, HwStage::Vs] {
        let mut b = constant_ballot(stage, 48, 0, MaskOp::Or);
        b.run(false);
        assert_eq!(store_lanes(&b), EXEC, "{stage:?}: Or(EXEC, Ballot(false)) is EXEC");
        assert_eq!(b.count(|op| matches!(op, Op::Mask(MaskOp::Ballot, _))), 0, "{stage:?}");
    }
}

#[test]
fn a_stale_refused_register_of_a_shrinking_loop_is_discharged_only_on_once_active_lanes() {
    let refused = |b: &mut Build, _: ValueId| b.add(0, Ty::U32, Op::Refused(WORDS));
    let mut b = sticky_loop(refused, Sticky::None);
    optimize(&mut b, false).unwrap_or_else(|e| panic!("lanes of x0 never read the refused arm: {e:?}"));
    for sticky in [Sticky::WideRead, Sticky::NarrowEntry, Sticky::NarrowRewrite] {
        let mut kept = sticky_loop(refused, sticky);
        assert_eq!(obligation(optimize(&mut kept, false)), WORDS, "{sticky:?}");
    }
}

#[test]
fn a_lane_difference_holds_when_empty_within_an_in_mask_or_a_wider_difference() {
    let b = sticky_loop(pc_address, Sticky::None);
    let m = &b.m;
    let find = |f: &dyn Fn(&Op) -> bool| (0..m.values.len() as u32).map(ValueId).filter(|&v| f(&m.values[v.index()].op)).collect::<Vec<_>>();
    let x0 = find(&|op| matches!(op, Op::Mask(MaskOp::And, args) if args.as_slice()[0] == EXEC))[0];
    let x = find(&|op| matches!(op, Op::Phi(arms) if arms[0].1 == x0))[0];
    let y = find(&|op| matches!(op, Op::Mask(MaskOp::And, args) if args.as_slice()[0] == x))[0];
    let users = super::super::Users::of(m);
    let place = super::super::Placement::of(m);
    let masks = super::super::SelectMasks::of(m);
    let w = super::super::Within::new(m, &users, &place, &masks);
    let within = |lits: Vec<super::super::Lit>| super::super::Fresh::Within(lits);
    use super::super::Lit::{Diff, In};
    assert!(super::super::holds(&w, Diff(x0, x0), &within(vec![])), "a ⊆ a leaves no lane");
    assert!(super::super::holds(&w, Diff(x0, y), &within(vec![In(x0)])), "within an In of a");
    assert!(super::super::holds(&w, Diff(x0, x), &within(vec![Diff(x0, y)])), "a \\ x ⊆ a \\ y as y ⊆ x");
    assert!(!super::super::holds(&w, Diff(x0, y), &within(vec![Diff(x0, x)])), "a \\ y may hold lanes of x \\ y");
    assert!(!super::super::holds(&w, Diff(x0, y), &within(vec![In(y)])), "lanes of x0 outside y are not listed");
    assert_eq!(within(vec![In(x), Diff(x0, x)]).saturated(&w), within(vec![In(x0), In(x), Diff(x0, x)]), "In(p) ∪ a \\ p ⊇ a");
    assert_eq!(within(vec![In(y), Diff(x0, x)]).saturated(&w), within(vec![In(y), Diff(x0, x)]), "y leaves x \\ y uncovered");
}

#[test]
fn a_dominating_mask_phi_stands_for_itself_on_a_later_edge() {
    let b = complement_loop(false, Exit::Closed);
    let x = (0..b.m.values.len() as u32).map(ValueId).find(|&v| matches!(b.m.values[v.index()].op, Op::Mask(MaskOp::And, _))).expect("x");
    let p = ValueId(b.m.values.len() as u32);
    let mut m = b.m;
    m.values.push(m.values[x.index()].clone());
    m.values[p.index()].op = Op::Phi(vec![(from(0, 0), x)]);
    assert_eq!(super::super::edge_mask(&m, p, from(0, 0)), x, "its own edge takes its arm");
    assert_eq!(super::super::edge_mask(&m, p, from(1, 1)), p, "another block's edge sees the phi's value");
}

#[test]
fn a_stale_refused_yes_arm_read_on_its_own_lanes_still_refuses() {
    let mut b = complement_loop(false, Exit::Closed);
    let pc = (0..b.m.values.len()).find(|&i| matches!(b.m.values[i].op, Op::Sys(SysValue::Pc(_)))).expect("pc root");
    b.m.values[pc].op = Op::Refused(WORDS);
    optimize(&mut b, false).unwrap_or_else(|e| panic!("lanes in x never read the refused arm: {e:?}"));
    for (tamper, exit) in [(false, Exit::Bare), (true, Exit::Closed)] {
        let mut kept = complement_loop(tamper, exit);
        let pc = (0..kept.m.values.len()).find(|&i| matches!(kept.m.values[i].op, Op::Sys(SysValue::Pc(_)))).expect("pc root");
        kept.m.values[pc].op = Op::Refused(WORDS);
        assert_eq!(obligation(optimize(&mut kept, false)), WORDS, "tamper {tamper} {exit:?}");
    }
}

fn counted_loop_under_skip(early_continue: bool) -> (Build, ValueId) {
    use crate::v2::cfg::{BlockId, StructuredNode};
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let [zero, one, k3, bound] = [0, 1, 3, 16].map(|k| b.bits(0, Ty::U32, k));
    let below = cmp(&mut b, CmpOp::Lt, false, id, k3);
    let vcc = ballot(&mut b, 0, below);
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[x])));
    let skip_flag = unknown_bool(&mut b, 0, 0);
    let [pre, head, body, cont, brk, after, join] = [(); 7].map(|_| b.block());
    for blk in [pre, head, body, cont, brk, after] {
        b.m.blocks[blk].exec = ExecMask(x);
    }
    b.term(0, Terminator::If { condition: any, yes: edge(pre), no: edge(join) });
    let ep = b.add(pre, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    b.term(pre, Terminator::Jump(edge(head)));
    let eh = b.add(head, Ty::Effect, Op::Phi(vec![(from(pre, 0), ep)]));
    let c = b.add(head, Ty::U32, Op::Phi(vec![(from(pre, 0), zero)]));
    let c1 = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[c, one])));
    let (eb, cont_arms, early_node) = if early_continue {
        let [guard, early_cont] = [b.block(), b.block()];
        b.m.blocks[guard].exec = ExecMask(x);
        b.m.blocks[early_cont].exec = ExecMask(x);
        b.term(head, Terminator::Jump(edge(guard)));
        let eg = b.add(guard, Ty::Effect, Op::Phi(vec![(from(head, 0), eh)]));
        b.term(guard, Terminator::If { condition: skip_flag, yes: edge(early_cont), no: edge(body) });
        let ee = b.add(early_cont, Ty::Effect, Op::Phi(vec![(from(guard, 0), eg)]));
        b.term(early_cont, Terminator::Continue(edge(cont)));
        let eb = b.add(body, Ty::Effect, Op::Phi(vec![(from(guard, 1), eg)]));
        let early_if = StructuredNode::If {
            header: BlockId(guard),
            yes: vec![StructuredNode::Continue(BlockId(early_cont))],
            no: vec![],
            merge: BlockId(body),
        };
        (eb, vec![(from(early_cont, 0), ee)], Some(early_if))
    } else {
        b.term(head, Terminator::Jump(edge(body)));
        (b.add(body, Ty::Effect, Op::Phi(vec![(from(head, 0), eh)])), vec![], None)
    };
    let st = b.add(body, Ty::Effect, store(eb, id, x));
    let done = b.add(body, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[c1, bound])));
    b.term(body, Terminator::If { condition: done, yes: edge(brk), no: edge(cont) });
    let mut ec_arms = cont_arms;
    ec_arms.push((from(body, 1), st));
    let ec = b.add(cont, Ty::Effect, Op::Phi(ec_arms));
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
    let exit_if = StructuredNode::If {
        header: BlockId(body),
        yes: vec![StructuredNode::Break(BlockId(brk))],
        no: vec![],
        merge: BlockId(cont),
    };
    let mut loop_body = Vec::new();
    if let Some(early_if) = early_node {
        loop_body.push(early_if);
    }
    loop_body.extend([exit_if, StructuredNode::Continue(BlockId(cont))]);
    let looped = StructuredNode::Loop {
        header: BlockId(head),
        body: loop_body,
        exit: vec![],
        continuing: BlockId(cont),
        merge: BlockId(after),
    };
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(pre)), looped, StructuredNode::Block(BlockId(after))],
            no: vec![],
            merge: BlockId(join),
        },
        StructuredNode::Return(BlockId(join)),
    ];
    b.m.verify().unwrap();
    (b, x)
}

#[test]
fn bounded_loops_rejects_counted_exit_after_conditional_continue() {
    use crate::v2::cfg::StructuredNode;
    let (mut early, x_early) = counted_loop_under_skip(true);
    let StructuredNode::If { yes: early_yes, .. } = &early.m.regions[0] else { panic!() };
    assert!(!super::super::bounded_loops(&early.m, early_yes, &super::super::Subsets::just(x_early)));
    early.run(true);
    assert_eq!(branches(&early), 3, "conditional continue before exit keeps outer skip");

    let (mut plain, x_plain) = counted_loop_under_skip(false);
    let StructuredNode::If { yes: plain_yes, .. } = &plain.m.regions[0] else { panic!() };
    assert!(super::super::bounded_loops(&plain.m, plain_yes, &super::super::Subsets::just(x_plain)));
    plain.run(true);
    assert_eq!(branches(&plain), 1, "unconditional counted exit allows outer skip flattening");
}


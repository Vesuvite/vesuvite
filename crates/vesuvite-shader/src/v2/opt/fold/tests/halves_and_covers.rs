use super::*;

/// A header phi `a = Phi(0, y)` whose back arm is this iteration's `y` (`varying`: `Ballot(id < q)`, `q` a counter; else entry-defined).
fn back_arm_mask(varying: bool) -> (Build, ValueId, ValueId) {
    let mut b = Build::new(Width::W64);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let [zero, one] = [0, 1].map(|k| b.bits(0, Ty::U32, k));
    let none = b.bits(0, Ty::Mask, 0);
    let fixed = cmp(&mut b, CmpOp::Lt, false, id, one);
    let fixed = ballot(&mut b, 0, fixed);
    let (head, exit) = (b.block(), b.block());
    b.term(0, Terminator::Jump(edge(head)));
    let slot = ValueId(u32::MAX);
    let q = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), zero), (from(head, 0), slot)]));
    let a = b.add(head, Ty::Mask, Op::Phi(vec![(from(0, 0), none), (from(head, 0), slot)]));
    let lt = |b: &mut Build, p: ValueId, r: ValueId| b.add(head, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[p, r])));
    let y = if varying {
        let c = lt(&mut b, id, q);
        ballot(&mut b, head, c)
    } else {
        fixed
    };
    let q1 = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[q, one])));
    let again = lt(&mut b, q1, id);
    b.term(head, Terminator::If { condition: again, yes: edge(head), no: edge(exit) });
    for (phi, next) in [(q, q1), (a, y)] {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms[1].1 = next;
    }
    (b, a, y)
}

#[test]
fn implies_through_a_back_arm_needs_a_loop_invariant_bound() {
    let (b, a, y) = back_arm_mask(false);
    assert!(super::super::implies(&b.m, a, y, super::super::IMPLY_DEPTH), "a loop-invariant y bounds every iteration");
    let (b, a, y) = back_arm_mask(true);
    assert!(!super::super::implies(&b.m, a, y, super::super::IMPLY_DEPTH), "a is the previous iteration's y, not this one's");
}

/// e4a9f58e3acfcf7b @0x23f8: waterfall `w = Phi(m, Ballot(d) & w)` in an outer loop feeding `m`; `inside` defines `m` per iteration.
fn waterfall_in_an_outer_loop(inside: bool) -> (Build, ValueId, ValueId) {
    let mut b = Build::new(Width::W64);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (outer, inner, latch, exit) = (b.block(), b.block(), b.block(), b.block());
    b.term(0, Terminator::Jump(edge(outer)));
    let slot = ValueId(u32::MAX);
    let p = b.add(outer, Ty::Mask, Op::Phi(vec![(from(0, 0), EXEC), (from(latch, 0), slot)]));
    let fresh = |b: &mut Build, at: usize, k: u64, under: ValueId| {
        let q = b.bits(at, Ty::U32, k);
        let c = cmp(b, CmpOp::Lt, false, id, q);
        let c = ballot(b, at, c);
        b.add(at, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[c, under])))
    };
    let outer_m = fresh(&mut b, outer, 3, p);
    b.term(outer, Terminator::Jump(edge(inner)));
    let w = b.add(inner, Ty::Mask, Op::Phi(vec![(from(outer, 0), outer_m), (from(inner, 0), slot)]));
    let m = if inside { fresh(&mut b, inner, 5, p) } else { outer_m };
    let next = fresh(&mut b, inner, 7, w);
    let again = unknown_bool(&mut b, inner, 1);
    b.term(inner, Terminator::If { condition: again, yes: edge(inner), no: edge(latch) });
    let more = unknown_bool(&mut b, latch, 2);
    b.term(latch, Terminator::If { condition: more, yes: edge(outer), no: edge(exit) });
    for (phi, arm) in [(p, w), (w, next)] {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms[1].1 = arm;
    }
    (b, w, m)
}

#[test]
fn a_waterfall_inside_an_outer_loop_stays_within_its_entry_mask() {
    let (b, w, m) = waterfall_in_an_outer_loop(false);
    assert!(super::super::implies(&b.m, w, m, super::super::IMPLY_DEPTH), "m is defined before the waterfall it bounds");
    let (b, w, m) = waterfall_in_an_outer_loop(true);
    assert!(!super::super::implies(&b.m, w, m, super::super::IMPLY_DEPTH), "an m redefined per iteration bounds no earlier w");
}

/// `head` (exec `e = phi(EXEC, e & ~fixed)`): `a = phi(0, y)`, `y = Ballot(ReadFirst(id) < 1)` under `e`.
fn read_first_ballot(narrowing: bool) -> (Build, ValueId, ValueId) {
    let mut b = Build::new(Width::W64);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let one = b.bits(0, Ty::U32, 1);
    let none = b.bits(0, Ty::Mask, 0);
    let fixed = cmp(&mut b, CmpOp::Lt, false, id, one);
    let fixed = ballot(&mut b, 0, fixed);
    let (head, exit) = (b.block(), b.block());
    b.term(0, Terminator::Jump(edge(head)));
    let slot = ValueId(u32::MAX);
    let e = b.add(head, Ty::Mask, Op::Phi(vec![(from(0, 0), EXEC), (from(head, 0), slot)]));
    if narrowing {
        b.m.blocks[head].exec = ExecMask(e);
    }
    let a = b.add(head, Ty::Mask, Op::Phi(vec![(from(0, 0), none), (from(head, 0), slot)]));
    let r = b.add(head, Ty::U32, Op::Lane(LaneOp::ReadFirst, Args::new(&[id])));
    let c = b.add(head, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[r, one])));
    let y = ballot(&mut b, head, c);
    let e1 = b.add(head, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[e, fixed])));
    let again = unknown_bool(&mut b, head, 1);
    b.term(head, Terminator::If { condition: again, yes: edge(head), no: edge(exit) });
    for (phi, next) in [(e, e1), (a, y)] {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms[1].1 = next;
    }
    (b, a, y)
}

#[test]
fn a_read_first_ballot_varies_with_its_loop_exec() {
    let (b, a, y) = read_first_ballot(false);
    assert!(super::super::implies(&b.m, a, y, super::super::IMPLY_DEPTH), "under a fixed exec ReadFirst names one lane every iteration");
    let (b, a, y) = read_first_ballot(true);
    assert!(!super::super::implies(&b.m, a, y, super::super::IMPLY_DEPTH), "ReadFirst reads the narrowing loop exec, so y varies");
}

#[test]
fn a_refused_descriptor_phi_arm_never_becomes_a_constant() {
    const DESC: Ty = Ty::Desc(DescKind::Buffer);
    let mut b = Build::new(Width::W64);
    let stale = b.add(0, DESC, Op::Refused(WORDS));
    let good = b.add(0, DESC, Op::Input(Input::UserSgpr(4)));
    let k = unknown_bool(&mut b, 0, 1);
    let (y, j) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: k, yes: edge(y), no: edge(j) });
    b.term(y, Terminator::Jump(edge(j)));
    let phi = b.add(j, DESC, Op::Phi(vec![(from(0, 1), stale), (from(y, 0), good)]));
    assert!(!crate::v2::opt::discharge_refused_arms(&mut b.m, &mut super::super::SettleState::new()));
    assert!(matches!(b.op(phi), Op::Phi(arms) if arms[0].1 == stale));
    assert_eq!(b.count(|op| matches!(op, Op::Bits(_))), 1);
}

#[test]
fn implies_sees_through_same_type_retype_chains() {
    let mut b = Build::new(Width::W64);
    let (c, d) = (unknown_bool(&mut b, 0, 1), unknown_bool(&mut b, 0, 2));
    let p = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])));
    let t = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[d])));
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[p, t])));
    let x1 = b.add(0, Ty::Mask, Op::Bitcast(x));
    let x2 = b.add(0, Ty::Mask, Op::Bitcast(x1));
    let p1 = b.add(0, Ty::Mask, Op::Bitcast(p));
    assert!(super::super::implies(&b.m, x2, p1, 4));
    assert!(!super::super::implies(&b.m, p1, x2, 4));
    assert!(!super::super::implies(&b.m, x2, t, 4));
}

#[test]
fn a_loop_mask_narrowing_through_and_stays_within_its_entry() {
    for narrows in [true, false] {
        let mut b = Build::new(Width::W64);
        let (c, d) = (unknown_bool(&mut b, 0, 1), unknown_bool(&mut b, 0, 2));
        let e = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])));
        let other = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[d])));
        let head = b.block();
        b.term(0, Terminator::Jump(edge(head)));
        b.term(head, Terminator::Jump(edge(head)));
        let phi = b.add(head, Ty::Mask, Op::Phi(vec![(from(0, 0), e), (from(head, 0), ValueId(u32::MAX))]));
        let op = if narrows { MaskOp::And } else { MaskOp::Or };
        let back = b.add(head, Ty::Mask, Op::Mask(op, Args::new(&[phi, other])));
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms[1].1 = back;
        assert_eq!(super::super::implies(&b.m, phi, e, super::super::IMPLY_DEPTH), narrows, "narrows {narrows}");
        assert!(!super::super::implies(&b.m, phi, other, super::super::IMPLY_DEPTH), "the entry arm is not within the bound");
    }
}

#[test]
fn mask_round_trips_through_its_halves_fold() {
    for (guest, matched) in [(Width::W64, true), (Width::W64, false), (Width::W32, true)] {
        let mut b = Build::new(guest);
        let c = unknown_bool(&mut b, 0, 1);
        let m = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])));
        let other = b.add(0, Ty::Mask, Op::Mask(MaskOp::Not, Args::new(&[m])));
        let lo = b.add(0, Ty::U32, Op::Mask(MaskOp::Half { high: false }, Args::new(&[m])));
        let bits = if guest == Width::W32 {
            lo
        } else {
            let hi = b.add(0, Ty::U32, Op::Mask(MaskOp::Half { high: true }, Args::new(&[if matched { m } else { other }])));
            let pair = b.add(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![lo, hi]));
            b.add(0, Ty::U64, Op::Bitcast(pair))
        };
        let back = b.add(0, Ty::Mask, Op::Mask(MaskOp::FromBits, Args::new(&[bits])));
        let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[back])));
        let (y, n) = (b.block(), b.block());
        b.term(0, Terminator::If { condition: any, yes: edge(y), no: edge(n) });
        b.run(false);
        let Terminator::If { condition, .. } = b.m.blocks[0].terminator else { panic!() };
        let Op::Mask(MaskOp::Any, a) = b.op(condition) else { panic!("{:?}", b.op(condition)) };
        let tested = a.as_slice()[0];
        assert_eq!(matches!(b.op(tested), Op::Mask(MaskOp::Ballot, _)), matched, "{guest:?} matched {matched}");
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Halves {
    /// Every leaf is `0` or the matching half of `m`.
    Matched,
    /// One high leaf is a half of `Not(m)`.
    ForeignHigh,
    /// One low slot holds `m`'s high half.
    SwappedHalf,
    /// The high phi lists its edges in the other order.
    ReorderedEdges,
}

/// 7364's shape: `j1: lo/hi = phi(a: 0, bb: Half(m))`, `j2: phi(j1: j1's, c: 0)`, `f = FromBits(Bitcast(Compose[lo, hi]))`,
/// read as five nested `And(_, o)` so the decode runs at the last implies depth.
fn nested_halves(shape: Halves) -> (Build, ValueId, ValueId) {
    let mut b = Build::new(Width::W64);
    let (k1, k2, k3, k4) = (unknown_bool(&mut b, 0, 1), unknown_bool(&mut b, 0, 2), unknown_bool(&mut b, 0, 3), unknown_bool(&mut b, 0, 4));
    let m = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[k1])));
    let o = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[k2])));
    let not_m = b.add(0, Ty::Mask, Op::Mask(MaskOp::Not, Args::new(&[m])));
    let zero = b.bits(0, Ty::U32, 0);
    let [a, bb, j1, c, j2] = [(); 5].map(|_| b.block());
    b.term(0, Terminator::If { condition: k3, yes: edge(a), no: edge(bb) });
    b.term(a, Terminator::Jump(edge(j1)));
    let half = |b: &mut Build, high: bool, x: ValueId| b.add(bb, Ty::U32, Op::Mask(MaskOp::Half { high }, Args::new(&[x])));
    let lo = half(&mut b, shape == Halves::SwappedHalf, m);
    let hi = half(&mut b, true, if shape == Halves::ForeignHigh { not_m } else { m });
    b.term(bb, Terminator::Jump(edge(j1)));
    let p1lo = b.add(j1, Ty::U32, Op::Phi(vec![(from(a, 0), zero), (from(bb, 0), lo)]));
    let hi_arms = if shape == Halves::ReorderedEdges {
        vec![(from(bb, 0), hi), (from(a, 0), zero)]
    } else {
        vec![(from(a, 0), zero), (from(bb, 0), hi)]
    };
    let p1hi = b.add(j1, Ty::U32, Op::Phi(hi_arms));
    b.term(j1, Terminator::If { condition: k4, yes: edge(c), no: edge(j2) });
    b.term(c, Terminator::Jump(edge(j2)));
    let p2lo = b.add(j2, Ty::U32, Op::Phi(vec![(from(j1, 1), p1lo), (from(c, 0), zero)]));
    let p2hi = b.add(j2, Ty::U32, Op::Phi(vec![(from(j1, 1), p1hi), (from(c, 0), zero)]));
    let pair = b.add(j2, Ty::V(Scalar::U32, 2), Op::Compose(vec![p2lo, p2hi]));
    let word = b.add(j2, Ty::U64, Op::Bitcast(pair));
    let mut f = b.add(j2, Ty::Mask, Op::Mask(MaskOp::FromBits, Args::new(&[word])));
    for _ in 0..5 {
        f = b.add(j2, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[f, o])));
    }
    (b, f, m)
}

/// e4a9f58e3acfcf7b's merge of two waterfalls: `0: if k -> a else bb; a: lo/hi = Half(m) -> j; bb: lo'/hi' = Half(m)
/// (or `Half(o)` for the high word when `foreign`) -> j; j: exec = FromBits(Bitcast(Compose[phi(lo, lo'), phi(hi, hi')]))`.
fn merged_halves(foreign: bool) -> Build {
    let mut b = Build::new(Width::W64);
    let (k1, k2, k3) = (unknown_bool(&mut b, 0, 1), unknown_bool(&mut b, 0, 2), unknown_bool(&mut b, 0, 3));
    let m = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[k1])));
    let o = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[k2])));
    let [a, bb, j] = [(); 3].map(|_| b.block());
    b.term(0, Terminator::If { condition: k3, yes: edge(a), no: edge(bb) });
    let half = |b: &mut Build, at: usize, high: bool, x: ValueId| b.add(at, Ty::U32, Op::Mask(MaskOp::Half { high }, Args::new(&[x])));
    let (lo, hi) = (half(&mut b, a, false, m), half(&mut b, a, true, m));
    let (lo2, hi2) = (half(&mut b, bb, false, m), half(&mut b, bb, true, if foreign { o } else { m }));
    b.term(a, Terminator::Jump(edge(j)));
    b.term(bb, Terminator::Jump(edge(j)));
    let plo = b.add(j, Ty::U32, Op::Phi(vec![(from(a, 0), lo), (from(bb, 0), lo2)]));
    let phi = b.add(j, Ty::U32, Op::Phi(vec![(from(a, 0), hi), (from(bb, 0), hi2)]));
    let pair = b.add(j, Ty::V(Scalar::U32, 2), Op::Compose(vec![plo, phi]));
    let word = b.add(j, Ty::U64, Op::Bitcast(pair));
    let f = b.add(j, Ty::Mask, Op::Mask(MaskOp::FromBits, Args::new(&[word])));
    let after = b.block();
    b.term(j, Terminator::Jump(edge(after)));
    b.m.blocks[after].exec = ExecMask(f);
    b
}

#[test]
fn a_mask_rebuilt_from_phis_of_its_own_halves_is_that_mask() {
    let exec_of = |foreign| {
        let mut b = merged_halves(foreign);
        b.run(false);
        let ret = b.m.blocks.iter()
            .find(|block| matches!(block.terminator, Terminator::Return))
            .expect("the diamond reaches a return");
        b.op(ret.exec.0).clone()
    };
    assert!(matches!(exec_of(false), Op::Mask(MaskOp::Ballot, _)), "both arms halve m, so the rebuilt mask is m: {:?}", exec_of(false));
    assert!(matches!(exec_of(true), Op::Mask(MaskOp::FromBits, _)), "a high word of o is not m's: {:?}", exec_of(true));
}

#[test]
fn a_mask_rebuilt_from_phi_trees_of_its_halves_stays_within_it() {
    const PROOF_DEPTH: u32 = 6;
    for (shape, within) in [(Halves::Matched, true), (Halves::ReorderedEdges, true), (Halves::ForeignHigh, false), (Halves::SwappedHalf, false)] {
        let (b, f, m) = nested_halves(shape);
        assert_eq!(super::super::implies(&b.m, f, m, PROOF_DEPTH), within, "{shape:?}");
    }
}

/// adc5's loop: `p = phi(0: l0, head: AndN2(FromBits(halves(p)), sel))`, with `l0` (or a mask redefined per pass) as the bound.
fn halves_loop(varying: bool) -> (Build, ValueId, ValueId) {
    let mut b = Build::new(Width::W64);
    let (k1, k2) = (unknown_bool(&mut b, 0, 1), unknown_bool(&mut b, 0, 2));
    let l0 = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[k1])));
    let (head, exit) = (b.block(), b.block());
    b.term(0, Terminator::Jump(edge(head)));
    let slot = ValueId(u32::MAX);
    let p = b.add(head, Ty::Mask, Op::Phi(vec![(from(0, 0), l0), (from(head, 0), slot)]));
    let lo = b.add(head, Ty::U32, Op::Mask(MaskOp::Half { high: false }, Args::new(&[p])));
    let hi = b.add(head, Ty::U32, Op::Mask(MaskOp::Half { high: true }, Args::new(&[p])));
    let pair = b.add(head, Ty::V(Scalar::U32, 2), Op::Compose(vec![lo, hi]));
    let word = b.add(head, Ty::U64, Op::Bitcast(pair));
    let back = b.add(head, Ty::Mask, Op::Mask(MaskOp::FromBits, Args::new(&[word])));
    let sel = b.add(head, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[k2])));
    let next = b.add(head, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[back, sel])));
    let bound = if varying {
        let k = unknown_bool(&mut b, head, 4);
        b.add(head, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[k])))
    } else {
        l0
    };
    let again = unknown_bool(&mut b, head, 3);
    b.term(head, Terminator::If { condition: again, yes: edge(head), no: edge(exit) });
    let Op::Phi(arms) = &mut b.m.values[p.index()].op else { unreachable!() };
    arms[1].1 = next;
    (b, p, bound)
}

#[test]
fn a_loop_mask_narrowed_through_its_own_halves_stays_within_its_entry() {
    let (b, p, l0) = halves_loop(false);
    assert!(super::super::implies(&b.m, p, l0, super::super::IMPLY_DEPTH), "each pass keeps a subset of the last");
    let (b, p, bound) = halves_loop(true);
    assert!(!super::super::implies(&b.m, p, bound, super::super::IMPLY_DEPTH), "a bound redefined per pass proves nothing by induction");
}

/// 7364 b203..b213: `outer: P = phi(0: base, latch: R1), lo1/hi1 = phi(Half(base), Half(R1)); s1 = P & Ballot(k1) ->
/// inner: Q = phi(outer: s1, inner: R2), lo2/hi2 = phi(Half(s1), Half(R2)); s2 = Q & Ballot(k2);
/// R2 = AndN2(FromBits(lo2, hi2), s2); if .. -> inner else latch; latch: R1 = AndN2(FromBits(lo1, hi1), s1)`.
fn nested_halves_waterfalls(varying: bool) -> (Build, ValueId, ValueId) {
    let mut b = Build::new(Width::W64);
    let k0 = unknown_bool(&mut b, 0, 1);
    let base = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[k0])));
    let [outer, inner, latch, exit] = [(); 4].map(|_| b.block());
    b.term(0, Terminator::Jump(edge(outer)));
    let slot = ValueId(u32::MAX);
    let half = |b: &mut Build, at: usize, high: bool, x: ValueId| b.add(at, Ty::U32, Op::Mask(MaskOp::Half { high }, Args::new(&[x])));
    let rebuilt = |b: &mut Build, at: usize, lo: ValueId, hi: ValueId| {
        let pair = b.add(at, Ty::V(Scalar::U32, 2), Op::Compose(vec![lo, hi]));
        let word = b.add(at, Ty::U64, Op::Bitcast(pair));
        b.add(at, Ty::Mask, Op::Mask(MaskOp::FromBits, Args::new(&[word])))
    };
    let (blo, bhi) = (half(&mut b, 0, false, base), half(&mut b, 0, true, base));
    let p = b.add(outer, Ty::Mask, Op::Phi(vec![(from(0, 0), base), (from(latch, 0), slot)]));
    let lo1 = b.add(outer, Ty::U32, Op::Phi(vec![(from(0, 0), blo), (from(latch, 0), slot)]));
    let hi1 = b.add(outer, Ty::U32, Op::Phi(vec![(from(0, 0), bhi), (from(latch, 0), slot)]));
    let k1 = unknown_bool(&mut b, outer, 2);
    let v1 = b.add(outer, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[k1])));
    let s1 = b.add(outer, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[p, v1])));
    let (slo, shi) = (half(&mut b, outer, false, s1), half(&mut b, outer, true, s1));
    b.term(outer, Terminator::Jump(edge(inner)));
    let q = b.add(inner, Ty::Mask, Op::Phi(vec![(from(outer, 0), s1), (from(inner, 0), slot)]));
    let lo2 = b.add(inner, Ty::U32, Op::Phi(vec![(from(outer, 0), slo), (from(inner, 0), slot)]));
    let hi2 = b.add(inner, Ty::U32, Op::Phi(vec![(from(outer, 0), shi), (from(inner, 0), slot)]));
    let k2 = unknown_bool(&mut b, inner, 3);
    let v2 = b.add(inner, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[k2])));
    let s2 = b.add(inner, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[q, v2])));
    let back2 = rebuilt(&mut b, inner, lo2, hi2);
    let r2 = b.add(inner, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[back2, s2])));
    let (rlo2, rhi2) = (half(&mut b, inner, false, r2), half(&mut b, inner, true, r2));
    let again = unknown_bool(&mut b, inner, 4);
    b.term(inner, Terminator::If { condition: again, yes: edge(inner), no: edge(latch) });
    let back1 = rebuilt(&mut b, latch, lo1, hi1);
    let r1 = b.add(latch, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[back1, s1])));
    let (rlo1, rhi1) = (half(&mut b, latch, false, r1), half(&mut b, latch, true, r1));
    let more = unknown_bool(&mut b, latch, 5);
    b.term(latch, Terminator::If { condition: more, yes: edge(outer), no: edge(exit) });
    for (phi, arm) in [(p, r1), (lo1, rlo1), (hi1, rhi1), (q, r2), (lo2, rlo2), (hi2, rhi2)] {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms[1].1 = arm;
    }
    let bound = match varying {
        true => {
            let k = unknown_bool(&mut b, outer, 6);
            b.add(outer, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[k])))
        }
        false => base,
    };
    (b, q, bound)
}

#[test]
fn a_waterfall_nested_in_a_halves_waterfall_stays_within_the_outer_entry() {
    const PROOF_DEPTH: u32 = 6;
    let (b, q, base) = nested_halves_waterfalls(false);
    assert!(super::super::implies(&b.m, q, base, PROOF_DEPTH), "each inner pass keeps a subset of an outer pass within base");
    let (b, q, bound) = nested_halves_waterfalls(true);
    assert!(!super::super::implies(&b.m, q, bound, PROOF_DEPTH), "a bound redefined per outer pass proves nothing");
}

#[test]
fn covered_shares_diamond_mask_dag_queries() {
    let mut b = Build::new(Width::W64);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k = b.bits(0, Ty::U32, 3);
    let cmp = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[id, k])));
    let u = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[cmp])));
    let mut x = EXEC;
    for _ in 0..super::super::COVER_DEPTH {
        x = b.add(0, Ty::Mask, Op::Mask(MaskOp::Or, Args::new(&[x, x])));
    }
    let loops = super::super::Loops::default();
    assert!(!super::super::implies_union_id(&b.m, &loops, x, loops.cover_id(&[u]), super::super::COVER_DEPTH), "EXEC is not within a ballot");
    let steps = loops.steps.get();
    assert!(steps <= 8 * (super::super::COVER_DEPTH as usize + 1), "{steps} evaluations for a diamond Or chain");
    assert!(super::super::implies_union_id(&b.m, &loops, x, loops.cover_id(&[EXEC]), super::super::COVER_DEPTH), "the chain is EXEC");
    assert!(!super::super::implies_union_id(&b.m, &loops, x, loops.cover_id(&[u]), super::super::COVER_DEPTH), "a cached refusal stays refused");
}

/// `may_imply` holds for every provable mask pair of `m` at every depth.
fn may_imply_covers_every_proof(m: &Module) {
    let loops = super::super::Loops::default();
    let masks: Vec<ValueId> = (0..m.values.len() as u32).map(ValueId).filter(|v| m.values[v.index()].ty == Ty::Mask).collect();
    for &a in &masks {
        for &u in &masks {
            for d in 0..=super::super::COVER_DEPTH {
                if super::super::implies_in(m, &loops, a, u, d) {
                    assert!(super::super::may_imply(m, &loops, a, u, d), "{a:?} ⊆ {u:?} at depth {d} but may_imply refused");
                }
            }
        }
    }
}

#[test]
fn may_imply_never_refuses_a_provable_pair() {
    let mut b = Build::new(Width::W64);
    let l = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let a = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let raw = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let m31 = b.bits(0, Ty::U32, 31);
    let k = b.add(0, Ty::U32, Op::Int(IntOp::And, Args::new(&[raw, m31])));
    let shl = b.add(0, Ty::U32, Op::Int(IntOp::Shl, Args::new(&[a, k])));
    let lshr = b.add(0, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[l, k])));
    let scaled = cmp(&mut b, CmpOp::Lt, false, l, shl);
    let scaled = ballot(&mut b, 0, scaled);
    let lane = cmp(&mut b, CmpOp::Gt, false, a, lshr);
    let lane = ballot(&mut b, 0, lane);
    let either = b.add(0, Ty::Mask, Op::Mask(MaskOp::Or, Args::new(&[scaled, EXEC])));
    let both = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[lane, either])));
    let _ = b.add(0, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[both, scaled])));
    let _ = b.add(0, Ty::Mask, Op::Mask(MaskOp::Wqm, Args::new(&[both])));
    let loops = super::super::Loops::default();
    assert!(super::super::implies_in(&b.m, &loops, scaled, lane, super::super::IMPLY_DEPTH), "the shift rule proves it");
    assert!(super::super::may_imply(&b.m, &loops, scaled, lane, super::super::IMPLY_DEPTH), "the shift rule keys meet");
    assert!(!super::super::may_imply(&b.m, &loops, lane, scaled, super::super::IMPLY_DEPTH), "unrelated lane tests share no leaf");
    may_imply_covers_every_proof(&b.m);
    for varying in [false, true] {
        may_imply_covers_every_proof(&back_arm_mask(varying).0.m);
    }
    for narrowing in [false, true] {
        may_imply_covers_every_proof(&read_first_ballot(narrowing).0.m);
    }
    for shape in [Halves::Matched, Halves::ReorderedEdges, Halves::ForeignHigh, Halves::SwappedHalf] {
        may_imply_covers_every_proof(&nested_halves(shape).0.m);
    }
    for varying in [false, true] {
        may_imply_covers_every_proof(&halves_loop(varying).0.m);
    }
}

/// Pairs `m` refutes by leaf names, each checked against a search that names nothing.
fn refuted_pairs(m: &Module) -> usize {
    let (plain, named) = (super::super::Loops::default(), super::super::Loops::default());
    let _frozen = named.freeze(m, &super::super::Dominance::forward(m));
    let masks: Vec<ValueId> = (0..m.values.len() as u32).map(ValueId).filter(|v| m.values[v.index()].ty == Ty::Mask).collect();
    let mut refuted = 0;
    for (&a, &u) in masks.iter().flat_map(|a| masks.iter().map(move |u| (a, u))) {
        refuted += usize::from(named.refuted(a, u, &[]) == Some(true));
        for d in 0..=super::super::COVER_DEPTH {
            let at = format!("{a:?} in {u:?} at depth {d}");
            assert_eq!(super::super::implies_in(m, &named, a, u, d), super::super::implies_in(m, &plain, a, u, d), "implies: {at}");
            assert_eq!(super::super::matters(m, &named, a, u, d), super::super::matters(m, &plain, a, u, d), "matters: {at}");
        }
        let bare = |loops: &super::super::Loops| super::super::within_bare(m, loops, a, u, loops.cover_id(&[u]));
        assert_eq!(bare(&named), bare(&plain), "within_bare: {a:?} in {u:?}");
    }
    refuted
}

#[test]
fn leaf_names_refute_only_unprovable_pairs() {
    for varying in [false, true] {
        assert_ne!(refuted_pairs(&back_arm_mask(varying).0.m), 0);
        assert_ne!(refuted_pairs(&halves_loop(varying).0.m), 0);
        assert_ne!(refuted_pairs(&nested_halves_waterfalls(varying).0.m), 0);
        let _ = refuted_pairs(&read_first_ballot(varying).0.m);
    }
    for shape in [Halves::Matched, Halves::ReorderedEdges, Halves::ForeignHigh, Halves::SwappedHalf] {
        assert_ne!(refuted_pairs(&nested_halves(shape).0.m), 0, "{shape:?}");
    }
}

/// `x ⊆ x ∪ (b \\ b)` names `x` only through an operand that the smaller `b \\ b` stands in for.
#[test]
fn a_mask_covers_the_operand_its_leaf_names_leave_out() {
    let mut b = Build::new(Width::W64);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let [m1, m2, m3, m4] = [1, 2, 3, 4].map(|k| {
        let k = b.bits(0, Ty::U32, k);
        let c = cmp(&mut b, CmpOp::Eq, false, id, k);
        ballot(&mut b, 0, c)
    });
    let mut mask = |op, p, q| b.add(0, Ty::Mask, Op::Mask(op, Args::new(&[p, q])));
    let inner = mask(MaskOp::And, m2, m3);
    let x = mask(MaskOp::And, m1, inner);
    let none = mask(MaskOp::AndN2, m4, m4);
    let either = mask(MaskOp::Or, x, none);
    b.m.verify().expect("ir verify");
    let loops = super::super::Loops::default();
    let _frozen = loops.freeze(&b.m, &super::super::Dominance::forward(&b.m));
    assert_eq!(loops.refuted(either, x, &[]), Some(true), "no direct proof");
    assert!(super::super::within_bare(&b.m, &loops, either, x, loops.cover_id(&[x])));
    assert_ne!(refuted_pairs(&b.m), 0);
}

/// `n` chained adds over an input `x`, read first by `head`.
fn add_chain(n: usize) -> (Build, ValueId, ValueId) {
    let mut b = Build::new(Width::W64);
    let x = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let one = b.bits(0, Ty::U32, 1);
    let head = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[x, one])));
    let mut at = head;
    for _ in 0..n {
        at = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[at, one])));
    }
    (b, x, head)
}

#[test]
fn a_follow_closure_past_the_reader_budget_is_wide_and_spreads_upstream() {
    let (b, x, head) = add_chain(super::super::READER_BUDGET);
    let users = super::super::Users::of(&b.m);
    let (_, u_kind) = super::super::must_fail_and_kinds(&b.m, &users, &super::super::BranchReads::default());
    let mut wide = super::super::Wide::new(b.m.values.len());
    assert!(wide.test(&b.m, &users, &u_kind, head), "{} followed readers pass the budget", super::super::READER_BUDGET);
    assert_eq!(wide.bound[x.index()], super::super::WIDE_OVER, "x reaches head's whole closure");
    let (b, _, head) = add_chain(super::super::READER_BUDGET - 2);
    let users = super::super::Users::of(&b.m);
    let (_, u_kind) = super::super::must_fail_and_kinds(&b.m, &users, &super::super::BranchReads::default());
    let mut wide = super::super::Wide::new(b.m.values.len());
    assert!(!wide.test(&b.m, &users, &u_kind, head), "a closure within the budget is walked");
}

/// `v_{k+1} = Select(LaneBit(Ballot(id == k)), y, v_k)` for `k < n`, `v_n` exported under the mask `lanes` builds
/// from the last ballot; returns the selects.
fn masked_select_chain(n: usize, lanes: impl FnOnce(&mut Build, ValueId) -> ValueId) -> (Build, Vec<ValueId>) {
    let mut b = Build::new(Width::W64);
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let yes = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let mut v = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let (mut selects, mut last) = (Vec::new(), EXEC);
    for k in 0..n {
        let kk = b.bits(0, Ty::U32, k as u64);
        let c = cmp(&mut b, CmpOp::Eq, false, id, kk);
        last = ballot(&mut b, 0, c);
        let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[last])));
        v = b.add(0, Ty::U32, Op::Select { condition: bit, yes, no: v });
        selects.push(v);
    }
    let lanes = lanes(&mut b, last);
    export_u32(&mut b, 0, effect, v, lanes);
    (b, selects)
}

#[test]
fn a_deep_masked_select_chain_keeps_route_covers_within_the_extra_cap() {
    const N: usize = 1000;
    let other = |b: &mut Build, _: ValueId| {
        let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k = b.bits(0, Ty::U32, N as u64);
        let c = cmp(b, CmpOp::Eq, false, id, k);
        ballot(b, 0, c)
    };
    // Under the last select's lanes, a select reaches them within its own mask or the first `EXTRA_CAP` its route adds.
    let reach = super::super::EXTRA_CAP + 1;
    let cases: [(&str, Box<dyn FnOnce(&mut Build, ValueId) -> ValueId>, usize); 3] = [
        ("the last select's lanes", Box::new(|_, last| last), reach),
        ("EXEC", Box::new(|_, _| EXEC), 0),
        ("a ballot no select takes", Box::new(other), 0),
    ];
    for (name, lanes, elided) in cases {
        let (mut b, selects) = masked_select_chain(N, lanes);
        let m = &b.m;
        let (users, place, masks) = (super::super::Users::of(m), super::super::Placement::of(m), super::super::SelectMasks::of(m));
        let mut w = super::super::Within::new(m, &users, &place, &masks);
        for (k, &s) in selects.iter().enumerate().rev() {
            let Op::Select { condition, .. } = m.values[s.index()].op else { unreachable!() };
            let within = masks.any_mask(m, condition, |x| super::super::readers_within(&mut w, s, x));
            assert_eq!(within, N - k <= elided, "{name}: select {k}");
        }
        let probes = w.probes.get();
        assert!(probes <= N * super::super::EXTRA_CAP, "{name}: {probes} extra masks examined over {N} walks");
        assert_eq!(super::super::elide_masked_selects(&mut b.m), elided > 0, "{name}");
        assert_eq!(b.count(|op| matches!(op, Op::Select { yes, no, .. } if yes == no)), elided, "{name}");
    }
}

/// `s0 = Select(LaneBit(x), y, v)`, `s1 = Select(LaneBit(p \ q), y, s0)` with `x = Ballot(id == 0)`, `p = Ballot(id < 8)`
/// and `q` either `x` or `Ballot(id == 3)`; with `then`, `s2 = Select(LaneBit(t), y, s1)` for `t = Ballot(id == 5)`
/// is exported under `t`, else `s1` under `p`.
fn and_n2_cover(q_is_x: bool, then: bool) -> Build {
    let mut b = Build::new(Width::W64);
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let v = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lane_ballot = |b: &mut Build, op: CmpOp, k: u64| {
        let k = b.bits(0, Ty::U32, k);
        let c = cmp(b, op, false, id, k);
        ballot(b, 0, c)
    };
    let x = lane_ballot(&mut b, CmpOp::Eq, 0);
    let p = lane_ballot(&mut b, CmpOp::Lt, 8);
    let q = if q_is_x { x } else { lane_ballot(&mut b, CmpOp::Eq, 3) };
    let z = b.add(0, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[p, q])));
    let select = |b: &mut Build, mask: ValueId, no: ValueId| {
        let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[mask])));
        b.add(0, Ty::U32, Op::Select { condition: bit, yes: y, no })
    };
    let s0 = select(&mut b, x, v);
    let s1 = select(&mut b, z, s0);
    if then {
        let t = lane_ballot(&mut b, CmpOp::Eq, 5);
        let s2 = select(&mut b, t, s1);
        export_u32(&mut b, 0, effect, s2, t);
    } else {
        export_u32(&mut b, 0, effect, s1, p);
    }
    b
}

#[test]
fn an_and_n2_route_cover_grows_only_when_its_growth_matters() {
    for (q_is_x, then, taken, why) in [
        (true, false, 1, "p \\ x with x in the cover grows p, which holds the export lanes"),
        (false, false, 0, "p \\ q with q outside the cover never grows p"),
        (true, true, 3, "p never meets t, so the cover is decided on t alone"),
    ] {
        let mut b = and_n2_cover(q_is_x, then);
        super::super::elide_masked_selects(&mut b.m);
        assert_eq!(b.count(|op| matches!(op, Op::Select { yes, no, .. } if yes == no)), taken, "{why}");
    }
}

#[test]
fn pc_delta_folds_to_exact_constant_without_leaking_base() {
    for (a, b_off) in [(0x34u32, 0x10u32), (0x10u32, 0x34u32), (0x20u32, 0x20u32)] {
        let mut b = Build::new(Width::W64);
        let pc_b = b.add(0, Ty::U64, Op::Sys(SysValue::Pc(b_off)));
        let v_b = b.add(0, Ty::V(Scalar::U32, 2), Op::Bitcast(pc_b));
        let lo_b = b.add(0, Ty::U32, Op::Extract { value: v_b, index: 0 });
        let hi_b = b.add(0, Ty::U32, Op::Extract { value: v_b, index: 1 });
        let pc_a = b.add(0, Ty::U64, Op::Sys(SysValue::Pc(a)));
        let v_a = b.add(0, Ty::V(Scalar::U32, 2), Op::Bitcast(pc_a));
        let lo_a = b.add(0, Ty::U32, Op::Extract { value: v_a, index: 0 });
        let hi_a = b.add(0, Ty::U32, Op::Extract { value: v_a, index: 1 });
        let lo = b.add(0, Ty::U32, Op::Int(IntOp::Sub, Args::new(&[lo_a, lo_b])));
        let borrow = b.add(0, Ty::BOOL, Op::Int(IntOp::BorrowOut, Args::new(&[lo_a, lo_b])));
        let borrow_cast = b.add(0, Ty::BOOL, Op::Bitcast(borrow));
        let hi = b.add(0, Ty::U32, Op::Int(IntOp::SubBorrow, Args::new(&[hi_a, hi_b, borrow_cast])));
        let effect = b.add(0, Ty::Effect, Op::EntryEffect);
        let live = b.add(0, Ty::Mask, Op::EntryExec);
        let f_lo = b.add(0, Ty::F32, Op::Bitcast(lo));
        let f_hi = b.add(0, Ty::F32, Op::Bitcast(hi));
        b.add(
            0,
            Ty::Effect,
            Op::Io(Box::new(IoAccess {
                after: EffectId(effect),
                op: IoOp::Export {
                    target: ExportTarget::Mrt(0),
                    format: ExportFormat::Full32,
                    data: vec![f_lo, f_hi],
                    channels: 2,
                    done: true,
                    valid_mask: true,
                    slot: None,
                },
                lanes: ExecMask(live),
                guard: None,
            })),
        );
        optimize(&mut b, false).expect("opt");
        let m = &b.m;
        let expected = u64::from(a).wrapping_sub(u64::from(b_off));
        assert!(
            !m.values.iter().any(|v| matches!(v.op, Op::Sys(SysValue::Pc(_)))),
            "a={a:#x} b={b_off:#x}: Pc values must be dead after folding Pc(a) - Pc(b)"
        );
        let exported: Vec<u64> = m
            .values
            .iter()
            .find_map(|v| match &v.op {
                Op::Io(io) => match &io.op {
                    IoOp::Export { data, .. } => Some(
                        data.iter()
                            .map(|&d| match m.values[d.index()].op {
                                Op::Bits(k) => k,
                                ref other => panic!("expected folded Bits, got {other:?}"),
                            })
                            .collect(),
                    ),
                    _ => None,
                },
                _ => None,
            })
            .expect("export");
        assert_eq!(exported, vec![expected & 0xFFFF_FFFF, expected >> 32], "a={a:#x} b={b_off:#x}");
    }
}


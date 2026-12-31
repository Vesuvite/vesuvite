use super::*;

/// `export(readlane(x + 3, s_ff1(lanes)))` (lane 63 of an empty word holds no known value), read in block 0 or behind `if Any(guard)`; shapes: launch mask, unguarded live ballot, ballot guarded by its own `Any`, ballot guarded by another mask's `Any`.
fn first_of_live(shape: u8) -> (Module, ValueId) {
    let mut b = Build::ps(Width::W64);
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lt = b.value(0, Ty::BOOL, cmp_lt(x, user));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    let live = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
    let lanes = if shape == 0 { ValueId(0) } else { live };
    let w = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[lanes])));
    let index = ff1_lane(&mut b, 0, w);
    let at = if shape >= 2 {
        let guard = if shape == 2 { live } else { ballot };
        let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[guard])));
        let (body, exit) = (b.block(), b.block());
        b.branch(0, any, body, exit);
        b.jump(body, exit);
        b.effect_phi(body);
        b.effect_phi(exit);
        body
    } else {
        0
    };
    let three = b.value(0, Ty::U32, Op::Bits(3));
    let source = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x, three])));
    let read = b.value(at, Ty::U32, Op::Lane(LaneOp::Read, args(&[source, index])));
    b.effect(at, |after| export(after, read));
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, read)
}

#[test]
fn pixel_first_of_live_lanes_needs_a_mask_no_running_half_leaves_empty() {
    for (shape, never_empty) in [(0, true), (1, false), (2, true), (3, false)] {
        let (m, read) = first_of_live(shape);
        let p = pinned_read(&m, read).map(|p| p.empty);
        assert_eq!(p, never_empty.then_some(None), "shape {shape}");
        assert_eq!(admitted(&m, read), never_empty, "shape {shape}: {:?}", Dependence::analyze(&m, Mode::Halves).obstacles);
    }
}

/// Wave64 compute `x = lane; for i < user { x = readlane(x + lane, 63); lds[lane] = x }`: the read feeds its own source.
fn loop_carried_readlane(size: u32) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [size, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let (body, exit) = (b.block(), b.block());
    b.jump(0, body);
    b.effect_phi(body);
    let x = b.phi(body, Ty::U32);
    let i = b.phi(body, Ty::U32);
    let y = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[x, lane])));
    let k63 = b.value(body, Ty::U32, Op::Bits(63));
    let read = b.value(body, Ty::U32, Op::Lane(LaneOp::Read, args(&[y, k63])));
    let two = b.value(body, Ty::U32, Op::Bits(2));
    let slot = b.value(body, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(body, |after| lds_store(after, slot, read));
    let one = b.value(body, Ty::U32, Op::Bits(1));
    let next = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    let again = b.value(body, Ty::BOOL, cmp_lt(next, user));
    b.branch(body, again, body, exit);
    b.set_phi(x, vec![(edge_id(0, 0), lane), (edge_id(body, 0), read)]);
    b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(body, 0), next)]);
    b.effect_phi(exit);
    b.close_effect_phis();
    b.m.lds_bytes = size * 4;
    b.m.verify().unwrap();
    (b.m, read)
}

#[test]
fn a_cross_lane_read_fed_back_into_its_own_source_is_still_an_origin() {
    let (m, read) = loop_carried_readlane(64);
    let dep = Dependence::analyze(&m, Mode::Halves);
    assert!(
        dep.obstacles.contains(&Obstacle { site: Site::Value(read), kind: Cross::ReadLane }),
        "lane 63 of the other half feeds every next iteration: {:?}",
        dep.obstacles
    );
    let exchanged = FxSet::from_iter([read]);
    let dep = Dependence::analyze_with(&m, Mode::Halves, &exchanged);
    assert!(dep.obstacles.iter().all(|o| o.kind == Cross::Alias), "exchanging the read settles the loop: {:?}", dep.obstacles);
}

#[test]
fn waterfall_exec_rebuilt_from_its_halves_is_launched() {
    let (m, p, head) = waterfall(false);
    assert!(never_empty(&m, p, head), "the loop EXEC runs its own block");
    assert!(launched_mask(&m, p), "each 32-bit half returns to its own lanes");
    let (m, p, _) = waterfall(true);
    assert!(!launched_mask(&m, p), "lanes 32..63 composed into lanes 0..31 are not the launched halves");
}

/// db07 @0x59b8: block `d` runs under EXEC `s`, then `b` (dominated by `d`) under a narrowing of `s`; `bypass` adds an edge around `d`.
fn read_under_dominating_exec(bypass: bool) -> (Module, ValueId, usize) {
    let mut b = Build::ps(Width::W64);
    let s = live_lanes(&mut b, 0);
    let (d, inner, join) = (b.block(), b.block(), b.block());
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let c = b.value(0, Ty::BOOL, cmp_eq(user, zero));
    if bypass {
        b.branch(0, c, d, inner);
    } else {
        b.jump(0, d);
    }
    b.jump(d, inner);
    let narrower = live_lanes(&mut b, 0);
    let narrower = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[s, narrower])));
    b.m.blocks[d].exec = ExecMask(s);
    b.m.blocks[inner].exec = ExecMask(narrower);
    b.jump(inner, join);
    for at in [d, inner, join] {
        b.effect_phi(at);
    }
    b.close_effect_phis();
    b.m.verify().unwrap_or_else(|e| panic!("{e:?}"));
    (b.m, s, inner)
}

#[test]
fn a_dominating_block_exec_is_never_empty_below_it() {
    let (m, s, inner) = read_under_dominating_exec(false);
    assert!(never_empty(&m, s, inner), "every invocation running `inner` ran `d` under EXEC `s` since `s` was defined");
    let (m, s, inner) = read_under_dominating_exec(true);
    assert!(!never_empty(&m, s, inner), "an edge around `d` reaches `inner` with `s` possibly empty");
}

#[test]
fn launched_diamonds_share_closed_proofs_but_keep_depth_and_cycle_context() {
    let mut b = Build::ps(Width::W64);
    let mut root = ValueId(0);
    let condition = b.value(0, Ty::BOOL, Op::Bits(1));
    for _ in 0..24 {
        root = b.value(0, Ty::Mask, Op::Select { condition, yes: root, no: root });
    }
    let mut proof = LaunchProof::default();
    assert!(launched_within(&b.m, root, 0, &mut proof));
    assert_eq!(proof.steps, 25);
    assert!(!launched_within(&b.m, root, 32, &mut proof));
    proof.open = vec![(condition, 0); LAUNCHED_DEPTH - 1];
    assert!(!launched_within(&b.m, root, 0, &mut proof));
    let all = b.value(0, Ty::Mask, Op::Bits(u64::MAX));
    let arm = b.value(0, Ty::Mask, Op::Bitcast(all));
    let mut cycle = LaunchProof::default();
    cycle.open.push((all, 0));
    assert!(launched_within(&b.m, arm, 0, &mut cycle));
    cycle.open[0] = (condition, 0);
    assert!(!launched_within(&b.m, arm, 0, &mut cycle));
}

/// db07 @0xdf0: the waterfall EXEC narrows through `Select(c, live, 0)` (`s_cselect_b64 s, live, 0`).
#[test]
fn a_mask_select_of_launched_arms_is_launched() {
    let mut b = Build::ps(Width::W64);
    let s = live_lanes(&mut b, 0);
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let c = b.value(0, Ty::BOOL, cmp_eq(user, zero));
    let (none, all) = (b.value(0, Ty::Mask, Op::Bits(0)), b.value(0, Ty::Mask, Op::Bits(u64::MAX)));
    let kept = b.value(0, Ty::Mask, Op::Select { condition: c, yes: s, no: none });
    let widened = b.value(0, Ty::Mask, Op::Select { condition: c, yes: s, no: all });
    b.m.verify().unwrap_or_else(|e| panic!("{e:?}"));
    assert!(launched_mask(&b.m, kept), "either arm names only launched lanes");
    assert!(!launched_mask(&b.m, widened), "an all-lanes arm names lanes 32..63");
}

/// 4536: `if Any(s)` enters a loop whose exit block reads `s`; `guard`:`Some(true)` branches on `Any(s)`, `Some(false)` on `Any` of another mask, `None` jumps.
fn read_behind_loop(guard: Option<bool>) -> (Module, ValueId, usize) {
    let mut b = Build::ps(Width::W64);
    let s = live_lanes(&mut b, 0);
    let other = live_lanes(&mut b, 0);
    let (into, head, after, skip) = (b.block(), b.block(), b.block(), b.block());
    match guard {
        Some(own) => {
            let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[if own { s } else { other }])));
            b.branch(0, any, into, skip);
        }
        None => b.jump(0, into),
    }
    b.jump(into, head);
    let more = b.value(head, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[other])));
    b.branch(head, more, head, after);
    b.jump(after, skip);
    for at in [into, head, after, skip] {
        b.effect_phi(at);
    }
    b.close_effect_phis();
    b.m.verify().unwrap_or_else(|e| panic!("{e:?}"));
    (b.m, s, after)
}

#[test]
fn a_dominating_any_guard_proves_a_mask_past_a_loop_header() {
    let (m, s, after) = read_behind_loop(Some(true));
    assert!(never_empty(&m, s, after), "every path into the loop took `if Any(s)`");
    for guard in [Some(false), None] {
        let (m, s, after) = read_behind_loop(guard);
        assert!(!never_empty(&m, s, after), "{guard:?}");
    }
}

/// The lifted `s_wqm_b64` of `y` in block `at`; `mul` replaces the 15 that whole-quad fill needs.
fn lifted_wqm(b: &mut Build, at: usize, y: ValueId, mul: u64, swap: bool) -> ValueId {
    let w = |b: &mut Build, op| b.value(at, Ty::U64, op);
    let (k1, k2) = (b.value(at, Ty::U32, Op::Bits(1)), b.value(at, Ty::U32, Op::Bits(2)));
    let (quads, k) = (w(b, Op::Bits(0x1111_1111_1111_1111)), w(b, Op::Bits(mul)));
    let order = |x: ValueId, y: ValueId| if swap { args(&[y, x]) } else { args(&[x, y]) };
    let s1 = w(b, Op::Int(IntOp::Lshr, args(&[y, k1])));
    let r = w(b, Op::Int(IntOp::Or, order(y, s1)));
    let s2 = w(b, Op::Int(IntOp::Lshr, args(&[r, k2])));
    let r2 = w(b, Op::Int(IntOp::Or, order(r, s2)));
    let q = w(b, Op::Int(IntOp::And, order(r2, quads)));
    w(b, Op::Int(IntOp::Mul, order(q, k)))
}

#[test]
fn lifted_wqm_is_recognized_only_as_whole_quad_fill() {
    let mut b = Build::ps(Width::W64);
    let y = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[ValueId(0)])));
    for (mul, swap, ok) in [(15, false, true), (15, true, true), (7, false, false)] {
        let x = lifted_wqm(&mut b, 0, y, mul, swap);
        assert_eq!(wqm_source(&b.m, x), ok.then_some(y), "mul={mul} swap={swap}");
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KillAll {
    Proved,
    /// The kill-all path's flag arm is a branch condition that path saw false.
    FlagMayFail,
    NoGuard,
    /// The surviving path's EXEC is a ballot, not a cover of the live lanes.
    Uncovered,
    NotWqm,
}

/// 00c0 @0x830 / 0038 @0x1c40: live words `lo`/`hi` and EXEC join at `join` with a kill-all flag routing to `exit`; `read` runs behind `live & !sub != 0`.
fn kill_all_read(case: KillAll) -> (Module, ValueId, usize, ValueId) {
    let mut b = Build::ps(Width::W64);
    let [normal, kill, split, kill_a, kill_b, keep, join, run, read, exit] = std::array::from_fn(|_| b.block());
    let cond = |b: &mut Build, at: usize, sgpr: u8| {
        let user = b.value(at, Ty::U32, Op::Input(Input::UserSgpr(sgpr)));
        let zero = b.value(at, Ty::U32, Op::Bits(0));
        b.value(at, Ty::BOOL, cmp_eq(user, zero))
    };
    let half = |b: &mut Build, at: usize, x: ValueId, high: bool| b.value(at, Ty::U32, Op::Mask(MaskOp::Half { high }, args(&[x])));
    let (zero_b, one_b) = (b.value(0, Ty::BOOL, Op::Bits(0)), b.value(0, Ty::BOOL, Op::Bits(1)));
    let wqm0 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Wqm, args(&[ValueId(0)])));
    let (lo0, hi0) = (half(&mut b, 0, ValueId(0), false), half(&mut b, 0, ValueId(0), true));
    let c0 = cond(&mut b, 0, 1);
    b.branch(0, c0, normal, kill);
    b.jump(normal, join);
    let killed = live_lanes(&mut b, kill);
    let live = b.value(kill, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[ValueId(0), killed])));
    let (lo2, hi2) = (half(&mut b, kill, live, false), half(&mut b, kill, live, true));
    let c1 = cond(&mut b, kill, 2);
    b.branch(kill, c1, kill_a, split);
    let c2 = cond(&mut b, split, 3);
    match case {
        KillAll::FlagMayFail => b.branch(split, c2, keep, kill_b),
        _ => b.branch(split, c2, kill_b, keep),
    }
    b.jump(kill_a, join);
    b.jump(kill_b, join);
    let kept = match case {
        KillAll::Uncovered => live_lanes(&mut b, keep),
        _ => wqm0,
    };
    b.jump(keep, join);
    let [exec, lo, hi, flag] = [Ty::Mask, Ty::U32, Ty::U32, Ty::BOOL].map(|ty| b.phi(join, ty));
    let [en, ea, eb, ek] = [normal, kill_a, kill_b, keep].map(|from| edge_id(from, 0));
    b.set_phi(exec, vec![(en, wqm0), (ea, killed), (eb, killed), (ek, kept)]);
    b.set_phi(lo, vec![(en, lo0), (ea, lo2), (eb, lo2), (ek, lo2)]);
    b.set_phi(hi, vec![(en, hi0), (ea, hi2), (eb, hi2), (ek, hi2)]);
    b.set_phi(flag, vec![(en, zero_b), (ea, one_b), (eb, c2), (ek, zero_b)]);
    b.branch(join, flag, exit, run);
    let pair = b.value(run, Ty::V(Scalar::U32, 2), Op::Compose(vec![lo, hi]));
    let word = b.value(run, Ty::U64, Op::Bitcast(pair));
    let ballot = live_lanes(&mut b, run);
    let sub = b.value(run, Ty::Mask, Op::Mask(MaskOp::And, args(&[exec, ballot])));
    let sub = b.value(run, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[sub])));
    let g = b.value(run, Ty::U64, Op::Int(IntOp::AndN2, args(&[word, sub])));
    let zero = b.value(run, Ty::U64, Op::Bits(0));
    let nz = b.value(run, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, args(&[g, zero])));
    match case {
        KillAll::NoGuard => b.jump(run, read),
        _ => b.branch(run, nz, read, exit),
    }
    let wq = lifted_wqm(&mut b, read, g, if case == KillAll::NotWqm { 7 } else { 15 }, false);
    let wq = b.value(read, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[wq])));
    let e2 = b.value(read, Ty::Mask, Op::Mask(MaskOp::And, args(&[exec, wq])));
    let e2 = b.value(read, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[e2])));
    let s = b.value(read, Ty::U64, Op::Int(IntOp::And, args(&[g, e2])));
    let index = ff1_lane(&mut b, read, s);
    for at in [normal, kill, split, kill_a, kill_b, keep, join, run, read, exit] {
        b.effect_phi(at);
    }
    b.close_effect_phis();
    b.m.verify().unwrap_or_else(|e| panic!("{case:?}: {e:?}"));
    (b.m, s, read, index)
}

#[test]
fn a_kill_all_flag_path_never_reaches_a_live_and_exec_first_lane_read() {
    let (m, s, read, index) = kill_all_read(KillAll::Proved);
    assert_eq!(index_lanes(&m, index), Some((LaneSet::Bit(s), Some(s), 63)), "`ff1_64(live & exec) & 63` names the first lane of its own word");
    assert!(launched_mask(&m, s));
    assert!(!never_empty(&m, s, read), "no half-level proof: the guard is a whole-wave word compare");
    assert!(wave_nonempty(&m, s, read), "the kill-all path's flag is its own taken branch, so every reaching path keeps `live ⊆ exec`");
    for case in [KillAll::FlagMayFail, KillAll::NoGuard, KillAll::Uncovered, KillAll::NotWqm] {
        let (m, s, read, _) = kill_all_read(case);
        assert!(!wave_nonempty(&m, s, read), "{case:?}");
    }
}

/// `y < user1` over the covered lanes: a mask independent of [`live_lanes`].
fn other_lanes(b: &mut Build, at: usize) -> ValueId {
    let y = b.value(at, Ty::U32, Op::Sys(SysValue::FragCoord(1)));
    let user = b.value(at, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let lt = b.value(at, Ty::BOOL, cmp_lt(y, user));
    let ballot = b.value(at, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    b.value(at, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PerPath {
    Proved,
    /// The kill-all arm reaches the read: its `killed` may be empty.
    NoFlag,
    /// The untouched arm's set is a fresh ballot that `e` does not cover.
    Uncovered,
}

/// accdc6 @0x4ec: `s = e & Wqm(w)` with `e = Wqm(live)` the dominating EXEC; `w` is `live`, or a `killed ⊆ live` that took `Any(killed)`, with the kill-all arm flagged away.
fn per_path_read(case: PerPath) -> (Module, ValueId, usize) {
    let mut b = Build::ps(Width::W64);
    let [top, kill, alive, dead, keep, join, read, exit] = std::array::from_fn(|_| b.block());
    let cond = |b: &mut Build, at: usize, sgpr: u8| {
        let user = b.value(at, Ty::U32, Op::Input(Input::UserSgpr(sgpr)));
        let zero = b.value(at, Ty::U32, Op::Bits(0));
        b.value(at, Ty::BOOL, cmp_eq(user, zero))
    };
    let (no, yes) = (b.value(0, Ty::BOOL, Op::Bits(0)), b.value(0, Ty::BOOL, Op::Bits(1)));
    let live = live_lanes(&mut b, 0);
    let e = b.value(0, Ty::Mask, Op::Mask(MaskOp::Wqm, args(&[live])));
    b.jump(0, top);
    let c0 = cond(&mut b, top, 1);
    b.branch(top, c0, kill, keep);
    let ballot = live_lanes(&mut b, kill);
    let killed = b.value(kill, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[live, ballot])));
    let any = b.value(kill, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[killed])));
    b.branch(kill, any, alive, dead);
    b.jump(alive, join);
    b.jump(dead, join);
    let kept = if case == PerPath::Uncovered { other_lanes(&mut b, keep) } else { live };
    b.jump(keep, join);
    let [w, flag] = [Ty::Mask, Ty::BOOL].map(|ty| b.phi(join, ty));
    let (ea, ed, ek) = (edge_id(alive, 0), edge_id(dead, 0), edge_id(keep, 0));
    b.set_phi(w, vec![(ea, killed), (ed, killed), (ek, kept)]);
    b.set_phi(flag, vec![(ea, no), (ed, if case == PerPath::NoFlag { no } else { yes }), (ek, no)]);
    b.branch(join, flag, exit, read);
    let wq = b.value(read, Ty::Mask, Op::Mask(MaskOp::Wqm, args(&[w])));
    let s = b.value(read, Ty::Mask, Op::Mask(MaskOp::And, args(&[e, wq])));
    for at in [top, kill, alive, dead, keep, join, read] {
        b.m.blocks[at].exec = ExecMask(e);
    }
    for at in [top, kill, alive, dead, keep, join, read, exit] {
        b.effect_phi(at);
    }
    b.close_effect_phis();
    b.m.verify().unwrap_or_else(|err| panic!("{case:?}: {err:?}"));
    (b.m, s, read)
}

#[test]
fn each_path_may_prove_its_read_set_nonempty_by_its_own_witness() {
    let (m, s, read) = per_path_read(PerPath::Proved);
    assert!(!never_empty(&m, s, read));
    assert!(wave_nonempty(&m, s, read), "the kept arm holds `e`, the surviving kill arm holds `killed != 0`, the kill-all arm exits");
    for case in [PerPath::NoFlag, PerPath::Uncovered] {
        let (m, s, read) = per_path_read(case);
        assert!(!wave_nonempty(&m, s, read), "{case:?}");
    }
}

/// 061f @0x2a00: `read` joins `j` (two arms of `r`, which only `f == false` enters) and `skip`; `x` is `g` on `skip`, else `q`'s `m`, which is `0` exactly where `f` is set.
fn fact_above_join_read(flagged: bool) -> (Module, ValueId, usize, usize, [(ValueId, bool); 2]) {
    let mut b = Build::ps(Width::W64);
    let [p, a1, a2, q, r, r1, r2, j, skip, k, exit] = std::array::from_fn(|_| b.block());
    let cond = |b: &mut Build, at: usize, sgpr: u8| {
        let user = b.value(at, Ty::U32, Op::Input(Input::UserSgpr(sgpr)));
        let zero = b.value(at, Ty::U32, Op::Bits(0));
        b.value(at, Ty::BOOL, cmp_eq(user, zero))
    };
    let (no, yes) = (b.value(0, Ty::BOOL, Op::Bits(0)), b.value(0, Ty::BOOL, Op::Bits(1)));
    let empty = b.value(0, Ty::Mask, Op::Bits(0));
    let g = live_lanes(&mut b, 0);
    let nz = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[g])));
    b.branch(0, nz, p, exit);
    let c1 = cond(&mut b, p, 1);
    b.branch(p, c1, a1, a2);
    b.jump(a1, q);
    b.jump(a2, q);
    let [mq, f] = [Ty::Mask, Ty::BOOL].map(|ty| b.phi(q, ty));
    b.set_phi(mq, vec![(edge_id(a1, 0), g), (edge_id(a2, 0), empty)]);
    b.set_phi(f, vec![(edge_id(a1, 0), no), (edge_id(a2, 0), if flagged { yes } else { no })]);
    b.branch(q, f, skip, r);
    let c2 = cond(&mut b, r, 2);
    b.branch(r, c2, r1, r2);
    b.jump(r1, j);
    b.jump(r2, j);
    b.jump(j, k);
    b.jump(skip, k);
    let x = b.phi(k, Ty::Mask);
    b.set_phi(x, vec![(edge_id(j, 0), mq), (edge_id(skip, 0), g)]);
    let s = b.value(k, Ty::Mask, Op::Mask(MaskOp::And, args(&[g, x])));
    for at in [p, a1, a2, q, r, r1, r2, j, skip, k, exit] {
        b.effect_phi(at);
    }
    b.close_effect_phis();
    b.m.verify().unwrap_or_else(|err| panic!("{flagged}: {err:?}"));
    (b.m, s, k, j, [(f, false), (nz, true)])
}

#[test]
fn a_branch_outcome_above_a_join_still_holds_inside_it() {
    let (m, s, k, j, want) = fact_above_join_read(true);
    let mut facts = Vec::new();
    PathProof::of(&m).entry_facts(j, &mut facts);
    assert_eq!(facts, want, "`f == false` and `Any(g)` above the join; neither `c2` arm is a fact");
    assert!(wave_nonempty(&m, s, k), "`m` is empty only on the flagged arm, which never enters the join");
    let (m, s, k, ..) = fact_above_join_read(false);
    assert!(!wave_nonempty(&m, s, k), "unflagged, the empty arm reaches the read");
}

/// WQM is monotone: `x ⊆ y` gives `Wqm(x) ⊆ Wqm(y)` for masks and lifted `s_wqm` words alike.
#[test]
fn wqm_of_a_subset_is_within_wqm_of_its_superset() {
    let mut b = Build::ps(Width::W64);
    let x = live_lanes(&mut b, 0);
    let other = other_lanes(&mut b, 0);
    let y = b.value(0, Ty::Mask, Op::Mask(MaskOp::Or, args(&[x, other])));
    let wx = b.value(0, Ty::Mask, Op::Mask(MaskOp::Wqm, args(&[x])));
    let wy = b.value(0, Ty::Mask, Op::Mask(MaskOp::Wqm, args(&[y])));
    let bits = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[x])));
    let lifted = lifted_wqm(&mut b, 0, bits, 15, false);
    let w_other = b.value(0, Ty::Mask, Op::Mask(MaskOp::Wqm, args(&[other])));
    let proof = PathProof::of(&b.m);
    let within = |a: ValueId, c: ValueId| proof.within(a, c, View::Wave, &Path::default(), SUBSET_DEPTH);
    assert!(within(wx, wy) && within(lifted, wy), "x ⊆ x | other");
    assert!(!within(wy, wx), "x | other ⊄ x");
    assert!(!within(wx, w_other) && !within(lifted, w_other), "two unrelated ballots");
}

#[test]
fn unlaunched_high_at_memoizes_deep_mask_dags_and_enforces_depth_and_node_caps() {
    use super::super::unlaunched::{UNLAUNCHED_DEPTH, UNLAUNCHED_NODES};

    let mut b = Build::cs(Width::W64, [32, 1, 1]);
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero32 = b.value(0, Ty::U32, Op::Bits(0));
    let one32 = b.value(0, Ty::U32, Op::Bits(1));
    let cond = b.value(0, Ty::BOOL, cmp_eq(user, zero32));

    // 64-level binary diamond DAG of Or/Select/And where neither side short-circuits.
    let mut mask = ValueId(0);
    let mut launched_dag = ValueId(0);
    for i in 0..64 {
        mask = match i % 3 {
            0 => b.value(0, Ty::Mask, Op::Mask(MaskOp::Or, args(&[mask, mask]))),
            1 => b.value(0, Ty::Mask, Op::Select { condition: cond, yes: mask, no: mask }),
            _ => {
                let inv = b.value(0, Ty::Mask, Op::Mask(MaskOp::Not, args(&[mask])));
                let both_inv = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[inv, inv])));
                b.value(0, Ty::Mask, Op::Mask(MaskOp::Not, args(&[both_inv])))
            }
        };
        if i < 24 {
            launched_dag = if i % 2 == 0 {
                b.value(0, Ty::Mask, Op::Mask(MaskOp::Or, args(&[launched_dag, launched_dag])))
            } else {
                b.value(0, Ty::Mask, Op::Select { condition: cond, yes: launched_dag, no: launched_dag })
            };
        }
    }
    let lb = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mask])));
    let sel = b.value(0, Ty::U32, Op::Select { condition: lb, yes: one32, no: zero32 });
    let lb_launched = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[launched_dag])));
    let sel_launched = b.value(0, Ty::U32, Op::Select { condition: lb_launched, yes: one32, no: zero32 });

    // Mutual recursion `value(LaneBit) <-> high_at(Ballot)` shares `UNLAUNCHED_DEPTH`.
    let mut cur_mask = ValueId(0);
    let mut within_depth_lb = lb;
    for step in 0..UNLAUNCHED_DEPTH {
        let cur_lb = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[cur_mask])));
        if step == (UNLAUNCHED_DEPTH / 2).saturating_sub(4) {
            within_depth_lb = cur_lb;
        }
        cur_mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[cur_lb])));
    }
    let over_depth_lb = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[cur_mask])));

    // Shallow balanced tree exceeding `UNLAUNCHED_NODES` distinct mask nodes.
    let mut level: Vec<ValueId> = (0..UNLAUNCHED_NODES + 64).map(|_| b.value(0, Ty::Mask, Op::Bits(0))).collect();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        for pair in level.chunks(2) {
            let v = match pair {
                [l, r] => b.value(0, Ty::Mask, Op::Mask(MaskOp::Or, args(&[*l, *r]))),
                [only] => *only,
                _ => unreachable!(),
            };
            next.push(v);
        }
        level = next;
    }
    let over_nodes_lb = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[level[0]])));
    let over_nodes_sel = b.value(0, Ty::U32, Op::Select { condition: over_nodes_lb, yes: one32, no: zero32 });

    b.m.verify().unwrap();
    assert_eq!(unlaunched(&b.m, lb), Some(0));
    assert_eq!(unlaunched(&b.m, sel), Some(0));
    assert!(zero_where_unlaunched(&b.m, sel_launched));
    assert!(!zero_where_unlaunched(&b.m, sel));
    assert_eq!(unlaunched(&b.m, within_depth_lb), Some(0));
    assert_eq!(unlaunched(&b.m, over_depth_lb), None);
    assert_eq!(unlaunched(&b.m, over_nodes_lb), None);
    assert_eq!(unlaunched(&b.m, over_nodes_sel), None);
}

#[test]
fn unlaunched_high_at_poisons_high_memo_on_broken_phi_recurrence_and_keeps_valid_phi() {
    for broken in [true, false] {
        let mut b = Build::cs(Width::W64, [32, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let again = b.value(0, Ty::BOOL, cmp_eq(user, zero));
        let lt = b.value(0, Ty::BOOL, cmp_lt(lid, user));
        let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
        let (head, exit) = (b.block(), b.block());
        b.jump(0, head);
        b.effect_phi(head);
        let p = b.phi(head, Ty::Mask);
        let next = if broken {
            b.value(head, Ty::Mask, Op::Mask(MaskOp::Not, args(&[p])))
        } else {
            b.value(head, Ty::Mask, Op::Mask(MaskOp::And, args(&[p, ballot])))
        };
        let root_mask = if broken {
            b.value(head, Ty::Mask, Op::Mask(MaskOp::Or, args(&[p, next])))
        } else {
            p
        };
        let lb = b.value(head, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[root_mask])));
        b.branch(head, again, head, exit);
        b.set_phi(p, vec![(edge_id(0, 0), ValueId(0)), (edge_id(head, 0), next)]);
        b.effect_phi(exit);
        b.close_effect_phis();
        b.m.verify().unwrap();
        assert_eq!(unlaunched(&b.m, lb), (!broken).then_some(0), "broken={broken}");
    }
}

/// 33babb577a893ce0: `post::simplify` rewrites a negated flag arm to `HostOp::BoolLogic::Not` before `lane_seal`.
fn negated_flag_diamond(contradict: bool) -> (Module, ValueId, usize) {
    use crate::v2::ir::BoolOp;

    let mut b = Build::ps(Width::W64);
    let [b28, b30, b31, b32, b33, b34, b35, b88, b36, b37, exit] = std::array::from_fn(|_| b.block());
    let cond = |b: &mut Build, at: usize, sgpr: u8| {
        let user = b.value(at, Ty::U32, Op::Input(Input::UserSgpr(sgpr)));
        let zero = b.value(at, Ty::U32, Op::Bits(0));
        b.value(at, Ty::BOOL, cmp_eq(user, zero))
    };
    let (zero_b, one_b) = (b.value(0, Ty::BOOL, Op::Bits(0)), b.value(0, Ty::BOOL, Op::Bits(1)));
    let empty = b.value(0, Ty::Mask, Op::Bits(0));
    let g = live_lanes(&mut b, 0);
    let any_g = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[g])));
    let c1 = cond(&mut b, 0, 1);
    let c2 = cond(&mut b, 0, 2);
    b.branch(0, any_g, b28, exit);
    for at in [b28, b30, b31, b32, b33, b34, b35, b88, b36, b37, exit] {
        b.effect_phi(at);
    }
    b.branch(b28, c1, b30, b31);
    b.jump(b30, b32);
    b.jump(b31, b32);
    let [v1028, v267_base] = [Ty::BOOL, Ty::Mask].map(|ty| b.phi(b32, ty));
    let v1044 = if contradict { zero_b } else { one_b };
    b.set_phi(v1028, vec![(edge_id(b30, 0), v1044), (edge_id(b31, 0), one_b)]);
    b.set_phi(v267_base, vec![(edge_id(b30, 0), empty), (edge_id(b31, 0), g)]);
    b.branch(b32, c2, b33, b34);
    b.jump(b33, b35);
    let v1404 = b.value(b34, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: v1028, rhs: None }));
    b.jump(b34, b35);
    let [v1029, v267] = [Ty::BOOL, Ty::Mask].map(|ty| b.phi(b35, ty));
    b.set_phi(v1029, vec![(edge_id(b33, 0), zero_b), (edge_id(b34, 0), v1404)]);
    b.set_phi(v267, vec![(edge_id(b33, 0), g), (edge_id(b34, 0), v267_base)]);
    b.branch(b35, v1029, b88, b36);
    b.jump(b88, b37);
    b.jump(b36, b37);
    let v1030 = b.phi(b37, Ty::Mask);
    b.set_phi(v1030, vec![(edge_id(b88, 0), g), (edge_id(b36, 0), v267)]);
    let s = b.value(b37, Ty::Mask, Op::Mask(MaskOp::And, args(&[g, v1030])));
    b.jump(b37, exit);
    b.close_effect_phis();
    b.m.verify().unwrap_or_else(|e| panic!("contradict={contradict}: {e:?}"));
    (b.m, s, b37)
}

#[test]
fn bool_logic_not_flag_diamond_proves_wave_nonempty_and_rejects_feasible_empty() {
    let (m, s, b37) = negated_flag_diamond(true);
    assert!(wave_nonempty(&m, s, b37), "`Not(v1028)` rules out the `b30` empty-mask arm");
    let (m, s, b37) = negated_flag_diamond(false);
    assert!(!wave_nonempty(&m, s, b37), "when `v1044 = 1`, `Not(1) == false` reaches the empty-mask arm");
}

#[test]
fn bool_logic_and_or_branch_facts_prove_wave_nonempty_and_preserve_soundness() {
    use crate::v2::ir::BoolOp;

    for (mode, want) in [(0u8, true), (1, false), (2, true), (3, false)] {
        let mut b = Build::ps(Width::W64);
        let [body, exit] = std::array::from_fn(|_| b.block());
        let g = live_lanes(&mut b, 0);
        let any_g = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[g])));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let extra = b.value(0, Ty::BOOL, cmp_eq(user, zero));
        let (cond, take_yes) = match mode {
            0 => (b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: any_g, rhs: Some(extra) })), true),
            1 => (b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: any_g, rhs: Some(extra) })), false),
            2 => {
                let not_any = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: any_g, rhs: None }));
                (b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: not_any, rhs: Some(extra) })), false)
            }
            _ => (b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: any_g, rhs: Some(extra) })), true),
        };
        if take_yes {
            b.branch(0, cond, body, exit);
        } else {
            b.branch(0, cond, exit, body);
        }
        b.jump(body, exit);
        for at in [body, exit] {
            b.effect_phi(at);
        }
        b.close_effect_phis();
        b.m.verify().unwrap();
        assert_eq!(never_empty(&b.m, g, body), want, "conjunctive mode={mode} never_empty");
        assert_eq!(wave_nonempty(&b.m, g, body), want, "conjunctive mode={mode} wave_nonempty");
    }

    for (or_mode, sound) in [(false, true), (false, false), (true, true), (true, false)] {
        let mut b = Build::ps(Width::W64);
        let [p, a1, a2, q, read, skip, exit] = std::array::from_fn(|_| b.block());
        let (zero_b, one_b) = (b.value(0, Ty::BOOL, Op::Bits(0)), b.value(0, Ty::BOOL, Op::Bits(1)));
        let empty = b.value(0, Ty::Mask, Op::Bits(0));
        let g = live_lanes(&mut b, 0);
        let any_g = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[g])));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let zero32 = b.value(0, Ty::U32, Op::Bits(0));
        let c1 = b.value(0, Ty::BOOL, cmp_eq(user, zero32));
        b.branch(0, any_g, p, exit);
        for at in [p, a1, a2, q, read, skip, exit] {
            b.effect_phi(at);
        }
        b.branch(p, c1, a1, a2);
        b.jump(a1, q);
        b.jump(a2, q);
        let [mq, f, other] = [Ty::Mask, Ty::BOOL, Ty::BOOL].map(|ty| b.phi(q, ty));
        b.set_phi(mq, vec![(edge_id(a1, 0), g), (edge_id(a2, 0), empty)]);
        b.set_phi(f, vec![(edge_id(a1, 0), zero_b), (edge_id(a2, 0), one_b)]);
        b.set_phi(other, vec![(edge_id(a1, 0), one_b), (edge_id(a2, 0), if sound { one_b } else { zero_b })]);
        if or_mode {
            let nf = b.value(q, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: f, rhs: None }));
            let no = b.value(q, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: other, rhs: None }));
            let cond = b.value(q, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: nf, rhs: Some(no) }));
            b.branch(q, cond, read, skip);
        } else {
            let cond = b.value(q, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: f, rhs: Some(other) }));
            b.branch(q, cond, skip, read);
        }
        let s = b.value(read, Ty::Mask, Op::Mask(MaskOp::And, args(&[g, mq])));
        b.jump(read, exit);
        b.jump(skip, exit);
        b.close_effect_phis();
        b.m.verify().unwrap();
        assert_eq!(wave_nonempty(&b.m, s, read), sound, "or_mode={or_mode} sound={sound}");
    }
}

#[test]
fn post_host_ops_preserve_dead_when_empty_helper_only_and_half_ff1() {
    use crate::v2::ir::BoolOp;

    for wider in [false, true] {
        let mut b = Build::ps(Width::W64);
        let s = live_lanes(&mut b, 0);
        let idx = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[s])));
        let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(1)));
        let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, idx])));
        let cmp = b.value(0, Ty::BOOL, cmp_eq(read, x));
        let gate_mask = if wider { ValueId(0) } else { s };
        let lbit = b.value(0, Ty::BOOL, Op::Host(HostOp::LaneBit { mask: gate_mask, half: 0 }));
        let gated = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: lbit, rhs: Some(cmp) }));
        let (one, zero) = (b.value(0, Ty::U32, Op::Bits(1)), b.value(0, Ty::U32, Op::Bits(0)));
        let out = b.value(0, Ty::U32, Op::Select { condition: gated, yes: one, no: zero });
        b.effect(0, |after| export(after, out));
        b.m.verify().unwrap();
        assert_eq!(dead_when_empty(&b.m, read, s), !wider, "BoolLogic::And(LaneBit) wider={wider}");
    }

    for (wqm_export, guard_taint) in [(false, false), (true, false), (false, true)] {
        let mut b = Build::ps(Width::W64);
        let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let lt = b.value(0, Ty::BOOL, cmp_lt(x, user));
        let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
        let wqm = b.value(0, Ty::Mask, Op::Mask(MaskOp::Wqm, args(&[ValueId(0)])));
        let e = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[wqm, ballot])));
        let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[e])));
        let helpers = b.value(0, Ty::Mask, Op::Mask(MaskOp::Helpers, args(&[])));
        let covered = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[ValueId(0), helpers])));
        let zero_f = b.value(0, Ty::F32, Op::Bits(0));
        let (h, join) = (b.block(), b.block());
        b.branch(0, any, h, join);
        b.m.blocks[h].exec = ExecMask(e);
        b.effect_phi(h);
        b.effect_phi(join);
        let s = b.value(h, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), e])));
        let idx = b.value(h, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[s])));
        let y = b.value(h, Ty::U32, Op::Sys(SysValue::FragCoord(1)));
        let read = b.value(h, Ty::U32, Op::Lane(LaneOp::Read, args(&[y, idx])));
        let read_f = b.value(h, Ty::F32, Op::Bitcast(read));
        b.jump(h, join);
        let p = b.phi(join, Ty::F32);
        b.set_phi(p, vec![(edge_id(0, 1), zero_f), (edge_id(h, 0), read_f)]);
        let abs_v = b.value(join, Ty::F32, Op::Host(HostOp::FpSignMod { value: p, abs: true, neg: false }));
        let ftz_v = b.value(join, Ty::F32, Op::Host(HostOp::Ftz32 { value: abs_v, inline: true, pos_zero: true, nonneg: true }));
        let cl_v = b.value(join, Ty::F32, Op::Host(HostOp::Clamp01 { value: ftz_v, dx10: true, flush_subnorm: true }));
        let out_u = b.value(join, Ty::U32, Op::Bitcast(cl_v));
        let nz_u = b.value(join, Ty::U32, Op::Bits(0));
        let cond_b = b.value(join, Ty::BOOL, cmp_eq(out_u, nz_u));
        let not_b = b.value(join, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: cond_b, rhs: None }));
        let lanes = if wqm_export { wqm } else { covered };
        b.effect(join, |after| match export(after, out_u) {
            Op::Io(mut io) => {
                io.lanes = ExecMask(lanes);
                if guard_taint {
                    io.guard = Some(not_b);
                }
                Op::Io(io)
            }
            _ => unreachable!(),
        });
        b.close_effect_phis();
        b.m.verify().unwrap();
        assert_eq!(
            helper_only_when_empty(&b.m, read, s),
            !wqm_export && !guard_taint,
            "wqm_export={wqm_export} guard_taint={guard_taint}"
        );
    }

    let mut b = Build::ps(Width::W64);
    let s = live_lanes(&mut b, 0);
    let lo = b.value(0, Ty::U32, Op::Mask(MaskOp::Half { high: false }, args(&[s])));
    let hi = b.value(0, Ty::U32, Op::Mask(MaskOp::Half { high: true }, args(&[s])));
    let (zero, none, k32, k63, k31) = (
        b.value(0, Ty::U32, Op::Bits(0)),
        b.value(0, Ty::U32, Op::Bits(u64::from(u32::MAX))),
        b.value(0, Ty::U32, Op::Bits(32)),
        b.value(0, Ty::U32, Op::Bits(63)),
        b.value(0, Ty::U32, Op::Bits(31)),
    );
    let l = b.value(0, Ty::U32, Op::Int(IntOp::FindLsb, args(&[lo])));
    let h = b.value(0, Ty::U32, Op::Int(IntOp::FindLsb, args(&[hi])));
    let h = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[h, k32])));
    let hz = b.value(0, Ty::BOOL, cmp_eq(hi, zero));
    let upper = b.value(0, Ty::U32, Op::Select { condition: hz, yes: none, no: h });
    let lz = b.value(0, Ty::BOOL, cmp_eq(lo, zero));
    let f = b.value(0, Ty::U32, Op::Select { condition: lz, yes: upper, no: l });
    let idx63 = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[f, k63])));
    let idx31 = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[f, k31])));
    b.m.verify().unwrap();
    assert_eq!(index_lanes(&b.m, idx63), Some((LaneSet::First(s), Some(s), 63)));
    assert_eq!(index_lanes(&b.m, idx31), None);
}

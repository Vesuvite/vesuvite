//! Split-sampler, one-hot dispatch, session reuse, demand, and backward refutation tests.
use super::*;

/// adc5c689b0552cc2 @0x26f8:`0: a = EXEC & Ballot(id < 3); if Any(a) -> 1 else 2; 1: d1 = heap -> 2;
/// 2: s1 = phi(0.1 Pending, 1.0 d1); r = AndN2(EXEC, a) (or `Ballot(id < 5)` when `!rest`); if Any(r) -> 3 else 4;
/// 3: s2 = Select(LaneBit(r), heap, s1) -> 4; 4: s = phi(2.1 s1, 3.0 s2); load(s) under EXEC`, or under `looped`
/// a settled waterfall's `sel = P & Ballot(true)` in `5: P = phi(4 EXEC, 6 R); R = P ^ sel; if Any(R) -> 6 -> 5 else 7`.
/// With `vote`, the loaded value is voted on: `if Any(EXEC & Ballot(ld < 7)) -> store` (or `Any(Ballot(..))` unmasked).
fn split_sampler(rest: bool, looped: bool, vote: Option<Vote>) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let sampler = Ty::Desc(DescKind::Sampler);
    let heap = |b: &mut Build, at: usize, k: u64| {
        let index = b.value(at, Ty::U32, Op::Bits(k));
        b.value(at, sampler, Op::Descriptor(ResourceProvenance::Heap { index, kind: ResourceType::Sampler }))
    };
    let id = b.value(0, Ty::U32, Op::Sys(crate::v2::ir::SysValue::LocalId(0)));
    let below = |b: &mut Build, k: u64| {
        let k = b.value(0, Ty::U32, Op::Bits(k));
        let c = b.value(0, Ty::BOOL, cmp_lt(id, k));
        b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c])))
    };
    let x = below(&mut b, 3);
    let a = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), x])));
    let any_a = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[a])));
    let five = below(&mut b, 5);
    let [loads, mid, other, join] = [(); 4].map(|_| b.block());
    for k in [loads, mid, other, join] {
        b.effect_phi(k);
    }
    b.branch(0, any_a, loads, mid);
    let d1 = heap(&mut b, loads, 1);
    b.jump(loads, mid);
    let s1 = b.phi(mid, sampler);
    b.m.values[s1.index()].op = Op::DescriptorPhi(vec![
        (edge_id(0, 1), DescriptorArm::Pending("descriptor from an unresolved uniform load")),
        (edge_id(loads, 0), DescriptorArm::Bound(d1)),
    ]);
    let r = match rest {
        true => b.value(mid, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[ValueId(0), a]))),
        false => five,
    };
    let any_r = b.value(mid, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[r])));
    b.branch(mid, any_r, other, join);
    let d2 = heap(&mut b, other, 65);
    let in_r = b.value(other, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[r])));
    let s2 = b.value(other, sampler, Op::Select { condition: in_r, yes: d2, no: s1 });
    b.jump(other, join);
    let s = b.phi(join, sampler);
    b.m.values[s.index()].op = Op::DescriptorPhi(vec![
        (edge_id(mid, 1), DescriptorArm::Bound(s1)),
        (edge_id(other, 0), DescriptorArm::Bound(s2)),
    ]);
    let zero = b.value(join, Ty::U32, Op::Bits(0));
    if !looped {
        let lanes = match vote {
            Some(Vote::LaneMerge { .. }) => r,
            _ => ValueId(0),
        };
        let e = b.effect(join, |after| buffer_load(after, s, zero, lanes, false));
        if let Some(Vote::LaneMerge { inside }) = vote {
            let ld = b.value(join, Ty::U32, Op::Loaded(EffectId(e)));
            let l = if inside { r } else { below(&mut b, 7) };
            let in_l = b.value(join, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[l])));
            let merged = b.value(join, Ty::U32, Op::Select { condition: in_l, yes: ld, no: zero });
            b.effect(join, |after| global_store(after, zero, merged));
        } else if let Some(Vote::Waterfall) = vote {
            let ld = b.value(join, Ty::U32, Op::Loaded(EffectId(e)));
            let [head, latch, exit] = [(); 3].map(|_| b.block());
            for k in [head, latch, exit] {
                b.effect_phi(k);
            }
            b.jump(join, head);
            let p = b.phi(head, Ty::Mask);
            let has = b.value(head, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[p])));
            let lsb = b.value(head, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[p])));
            let lane = b.value(head, Ty::U32, Op::Select { condition: has, yes: lsb, no: zero });
            let u = b.value(head, Ty::U32, Op::Lane(crate::v2::ir::LaneOp::Read, args(&[ld, lane])));
            let same = b.value(head, Ty::BOOL, cmp_eq(u, ld));
            let ballot = b.value(head, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[same])));
            let sel = b.value(head, Ty::Mask, Op::Mask(MaskOp::And, args(&[p, ballot])));
            let d = b.value(head, sampler, Op::Descriptor(ResourceProvenance::Heap { index: u, kind: ResourceType::Sampler }));
            b.effect(head, |after| buffer_load(after, d, zero, sel, false));
            let rem = b.value(head, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[p, sel])));
            let more = b.value(head, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[rem])));
            b.branch(head, more, latch, exit);
            b.jump(latch, head);
            b.set_phi(p, vec![(edge_id(join, 0), ValueId(0)), (edge_id(latch, 0), rem)]);
        } else if let Some(vote) = vote {
            let ld = b.value(join, Ty::U32, Op::Loaded(EffectId(e)));
            let seven = b.value(join, Ty::U32, Op::Bits(7));
            let c = b.value(join, Ty::BOOL, cmp_lt(ld, seven));
            let ballot = b.value(join, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c])));
            let voted = match vote {
                Vote::Exec => b.value(join, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot]))),
                _ => ballot,
            };
            let any = b.value(join, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[voted])));
            let [reader, exit] = [(); 2].map(|_| b.block());
            b.effect_phi(reader);
            b.effect_phi(exit);
            b.branch(join, any, reader, exit);
            b.effect(reader, |after| global_store(after, zero, zero));
            b.jump(reader, exit);
        }
        b.close_effect_phis();
        b.m.verify().unwrap();
        return (b.m, s1);
    }
    let [head, latch, exit] = [(); 3].map(|_| b.block());
    for k in [head, latch, exit] {
        b.effect_phi(k);
    }
    b.jump(join, head);
    let p = b.phi(head, Ty::Mask);
    let yes = b.value(head, Ty::BOOL, Op::Bits(1));
    let all = b.value(head, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[yes])));
    let sel = b.value(head, Ty::Mask, Op::Mask(MaskOp::And, args(&[p, all])));
    b.effect(head, |after| buffer_load(after, s, zero, sel, false));
    let rem = b.value(head, Ty::Mask, Op::Mask(MaskOp::Xor, args(&[p, sel])));
    let more = b.value(head, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[rem])));
    b.branch(head, more, latch, exit);
    b.jump(latch, head);
    b.set_phi(p, vec![(edge_id(join, 0), ValueId(0)), (edge_id(latch, 0), rem)]);
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, s1)
}

/// Which lanes of `Ballot(ld < 7)` the vote branches on.
#[derive(Clone, Copy)]
enum Vote {
    /// `EXEC & Ballot`: only lanes whose sampler was the heap one.
    Exec,
    /// The whole ballot.
    Unmasked,
    /// A waterfall over the loaded value: `5: P = phi(4 EXEC, 6 R); u = readlane(ld, Any(P) ? lsb(P) : 0);
    /// sel = P & Ballot(u == ld); load(heap[u]) under sel; R = AndN2(P, sel); if Any(R) -> 6 -> 5 else 7`.
    Waterfall,
    /// MS sample merge: `load(s)` under `r`, then `store Select(LaneBit(l), ld, 0)` under EXEC, `l = r` when `inside`
    /// else `Ballot(id < 7)`.
    LaneMerge { inside: bool },
}

fn split_unread(rest: bool, looped: bool, vote: Option<Vote>) -> bool {
    let (m, phi) = split_sampler(rest, looped, vote);
    let w = Witness::DeadAccess { phi, edge: edge_id(0, 1) };
    let hit = witnesses(&m).contains(&w);
    assert!(!hit || verify(&m, w));
    hit
}

#[test]
fn a_vote_on_a_load_through_the_heap_sampler_never_observes_the_pending_one() {
    assert!(split_unread(true, false, Some(Vote::Exec)), "EXEC lanes all took the heap sampler, so EXEC & Ballot(ld < 7) is clean");
    assert!(!split_unread(true, false, Some(Vote::Unmasked)), "the ballot alone is not proven to stay within EXEC");
    assert!(!split_unread(false, false, Some(Vote::Exec)), "lanes outside Ballot(id < 5) load through the pending sampler");
}

#[test]
fn a_waterfall_over_a_load_through_the_heap_sampler_reads_only_clean_lanes() {
    assert!(split_unread(true, false, Some(Vote::Waterfall)), "every lane the waterfall reads lies within EXEC, whose lanes took the heap sampler");
    assert!(!split_unread(false, false, Some(Vote::Waterfall)), "lanes outside Ballot(id < 5) feed the pending sampler's load to the readlane");
}

#[test]
fn a_lane_merge_of_a_sample_in_its_clean_lanes_never_reads_the_pending_sampler() {
    assert!(split_unread(false, false, Some(Vote::LaneMerge { inside: true })), "the merge takes the sample only in r, where it is clean");
    assert!(!split_unread(false, false, Some(Vote::LaneMerge { inside: false })), "lanes of Ballot(id < 7) outside r take the sample");
}

#[test]
fn a_pending_sampler_reaches_no_lane_once_the_rest_of_exec_selects_another() {
    let unread = |rest, looped| split_unread(rest, looped, None);
    assert!(unread(true, false), "EXEC = a | AndN2(EXEC, a) with a empty: every lane takes the heap sampler or none runs");
    assert!(unread(true, true), "a settled waterfall reads in lanes within EXEC");
    assert!(!unread(false, false), "lanes outside Ballot(id < 5) keep the pending sampler");
    assert!(!unread(false, true), "lanes outside Ballot(id < 5) keep the pending sampler in the waterfall too");
}

/// 39f0e9aeb156a61c: a structurizer dispatch with more leaves than `DISJUNCTS` meets its index flags away, yet every
/// leaf sets one flag that skips the reader.
#[test]
fn one_hot_dispatch_past_the_disjunct_cap_routes_the_arm_away() {
    for k in [4, 5, 8] {
        let (m, p, _) = one_hot_dispatch(k, Leaf::OneHot);
        assert!(proven(&m, p), "{k} leaves");
    }
}

#[test]
fn descriptor_demand_is_shared_and_stops_only_at_impossible_paths() {
    for last in [Leaf::OneHot, Leaf::Zero, Leaf::Opaque] {
        let (m, p, _, edge) = flag_set_before_the_arm(last);
        let place = Placement::of(&m);
        let cx = Cx::new(&m, &place);
        assert!(cx.descriptor_demand(0).is_none());
        let live = cx.descriptor_demand(32).unwrap();
        assert_eq!(live.contains(&(p, edge)), last != Leaf::OneHot);
        assert_eq!(live.contains(&(p, edge)), route(&m, &place, p, edge).is_err());
    }
}

#[test]
fn dead_edges_name_each_edge_once_however_many_phis_it_discharges() {
    let (e, f) = (edge_id(2, 0), edge_id(3, 0));
    let ws = [(1, e), (2, e), (3, f), (4, e)].map(|(p, edge)| Witness::DeadAccess { phi: ValueId(p), edge });
    let edges: Vec<EdgeId> = dead_edges(WaveModel::LanePairs, &ws).into_iter().map(|d| d.edge).collect();
    assert_eq!(edges, vec![e, f], "certify re-verifies every witness on a requested edge, so a repeat squares the work");
}

#[test]
fn one_session_answers_every_arm_as_a_fresh_one_and_builds_each_index_once() {
    for last in [Leaf::OneHot, Leaf::Zero] {
        let (m, p, reader) = one_hot_dispatch(5, last);
        let place = Placement::of(&m);
        let session = RouteSession::new(&m, &place);
        let (bound, pending) = (edge_id(1, 0), edge_id(2, 0));
        assert_eq!(route(&m, &place, p, pending).is_ok(), last == Leaf::OneHot);
        for e in [bound, pending, bound, pending] {
            assert_eq!(session.route(p, e), route(&m, &place, p, e), "{e:?}: one flow's refutation leaks into the next");
        }
        assert_eq!(session.unread_route(p, ValueId(0)), unread_route(&m, &place, p, ValueId(0)));
        let cx = &session.cx;
        let built = [cx.preds.get().map(|v| v.as_ptr() as usize), cx.users.get().map(|v| v.as_ptr() as usize)];
        assert!(built.iter().all(Option::is_some) && cx.uniform.get().is_some(), "routing the arms builds every index");
        assert!(arm_flow(&session, p).refuted(reader, &[p]) == (last == Leaf::OneHot));
        assert_eq!([cx.preds.get().map(|v| v.as_ptr() as usize), cx.users.get().map(|v| v.as_ptr() as usize)], built);
    }
}

#[test]
fn a_dispatch_leaf_setting_no_flag_reaches_the_reader() {
    let (m, p, _) = one_hot_dispatch(5, Leaf::Zero);
    assert!(!proven(&m, p), "the last leaf clears every flag");
}

#[test]
fn a_dispatch_leaf_with_an_opaque_flag_reaches_the_reader() {
    let (m, p, _) = one_hot_dispatch(5, Leaf::Opaque);
    assert!(!proven(&m, p), "the last leaf's own flag is lane data");
}

/// `join -> H: x = phi(join fresh, M p), h_j = phi(join 0, M g_j or h_j); H: if h_1 -> L else .. else R: load(x) -> L;`
/// `L: one-hot dispatch to M: if c -> H else exit`: the stale `p` reaches `R` only with every held flag clear.
fn one_hot_loop(reset: bool) -> (Module, ValueId) {
    let k = 5;
    let (mut b, p, _, join) = flagged(Ty::BOOL, 0, 1);
    let [head, latch, exit] = [(); 3].map(|_| b.block());
    for x in [head, latch, exit] {
        b.effect_phi(x);
    }
    let fresh = b.value(join, desc(), root(1));
    let off = b.value(join, Ty::BOOL, Op::Bits(0));
    b.jump(join, head);
    let held: Vec<ValueId> = (0..k).map(|_| b.phi(head, Ty::BOOL)).collect();
    let x = b.phi(head, desc());
    let reader = past_flags(&mut b, head, &held, latch);
    let zero = b.value(reader, Ty::U32, Op::Bits(0));
    b.effect(reader, |after| buffer_load(after, x, zero, ValueId(0), false));
    b.jump(reader, latch);
    let (merge, flags) = one_hot_chain(&mut b, latch, k, Leaf::OneHot);
    let c = unknown(&mut b, merge, 2);
    b.branch(merge, c, head, exit);
    let back = edge_id(merge, 0);
    b.m.values[x.index()].op = Op::DescriptorPhi(vec![
        (edge_id(join, 0), DescriptorArm::Bound(fresh)),
        (back, DescriptorArm::Bound(p)),
    ]);
    for (&h, &g) in held.iter().zip(&flags) {
        b.set_phi(h, vec![(edge_id(join, 0), off), (back, if reset { g } else { h })]);
    }
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, p)
}

#[test]
fn a_stale_value_refed_by_the_latch_stays_unread_while_the_latch_resets_the_dispatch() {
    let (m, p) = one_hot_loop(true);
    assert!(proven(&m, p), "every later iteration holds one flag that skips the reader");
    let (m, p) = one_hot_loop(false);
    assert!(!proven(&m, p), "held flags stay clear, so the second iteration reads the stale p");
}

fn arm_flow<'a>(session: &'a RouteSession<'a>, p: ValueId) -> Flow<'a> {
    Flow::new(&session.cx, Some((p, edge_id(2, 0))), None, Rc::new(Paths(vec![Facts::default()])))
}

#[test]
fn a_refutation_past_its_state_budget_or_after_control_taint_keeps_the_observation() {
    let (m, p, reader) = one_hot_dispatch(5, Leaf::OneHot);
    let place = Placement::of(&m);
    let session = RouteSession::new(&m, &place);
    let flow = arm_flow(&session, p);
    assert!(!flow.refute_within(reader, &[p], 1, usize::MAX), "walk budget");
    assert!(!flow.refute_within(reader, &[p], usize::MAX, 1), "flow budget");
    assert!(flow.refute.get().unwrap().dead.borrow().is_empty(), "an unfinished walk proves no state dead");
    assert!(flow.refuted(reader, &[p]));
    assert!(!flow.refute.get().unwrap().dead.borrow().is_empty());
    flow.controlled.set(true);
    assert!(!flow.refuted(reader, &[p]), "taint by control escapes a data-only walk");
    let (m, p, reader) = one_hot_dispatch(5, Leaf::Zero);
    let place = Placement::of(&m);
    let session = RouteSession::new(&m, &place);
    assert!(!arm_flow(&session, p).refuted(reader, &[p]), "the walk reaches the pending arm");
}

/// 39f0e9aeb156a61c: the arm edge's own flag literal, fixed by a phi before the arm, skips the reader; the walk must map
/// it across the arm edge and on to entry instead of stopping there.
#[test]
fn a_flag_fixed_before_the_arm_edge_refutes_the_reader() {
    let (m, p, _, arm) = flag_set_before_the_arm(Leaf::OneHot);
    let place = Placement::of(&m);
    assert_eq!(route(&m, &place, p, arm), Ok(()), "both paths into P set F");
    let witness = Witness::DeadAccess { phi: p, edge: arm };
    assert_eq!(witnesses(&m), [witness]);
    assert!(verify(&m, witness));
    for (a, why) in [(Leaf::Zero, "A clears F"), (Leaf::Opaque, "A's F is lane data")] {
        let (m, p, _, arm) = flag_set_before_the_arm(a);
        let place = Placement::of(&m);
        assert!(route(&m, &place, p, arm).is_err(), "{why}");
        assert!(witnesses(&m).is_empty(), "{why}");
        assert!(!verify(&m, Witness::DeadAccess { phi: p, edge: arm }), "{why}");
    }
}

#[test]
fn a_walk_past_the_arm_edge_keeps_the_observation_past_its_state_budget() {
    let (m, p, reader, arm) = flag_set_before_the_arm(Leaf::OneHot);
    let place = Placement::of(&m);
    let session = RouteSession::new(&m, &place);
    let flow = || Flow::new(&session.cx, Some((p, arm)), None, Rc::new(Paths(vec![Facts::default()])));
    let f = flow();
    assert!(!f.refute_within(reader, &[p], 2, usize::MAX), "walk budget spent on the first state past the arm");
    assert!(!flow().refute_within(reader, &[p], usize::MAX, 2), "flow budget spent on the first state past the arm");
    assert!(f.refute.get().unwrap().dead.borrow().is_empty(), "an unfinished walk proves no state dead");
    assert!(f.refute_within(reader, &[p], 3, usize::MAX), "reader, join and P: every path into P sets F");
    let f = flow();
    f.controlled.set(true);
    assert!(!f.refuted(reader, &[p]), "taint by control escapes a data-only walk past the arm too");
}

/// The guard-free Bool phi placed in `b`.
fn bool_phi(m: &Module, b: usize) -> ValueId {
    let is = |&&id: &&ValueId| matches!(m.values[id.index()].op, Op::Phi(_)) && m.values[id.index()].ty == Ty::BOOL;
    *m.blocks[b].instructions.iter().find(is).expect("a Bool phi")
}

#[test]
fn lits_across_maps_phis_adds_conditions_and_shares_unchanged_lits() {
    let (m, p, _, arm) = flag_set_before_the_arm(Leaf::OneHot);
    let place = Placement::of(&m);
    let session = RouteSession::new(&m, &place);
    let flow = Flow::new(&session.cx, Some((p, arm)), None, Rc::new(Paths(vec![Facts::default()])));
    let (pend, join) = (arm.from.0, m.blocks[arm.from.0].terminator.edges().next().unwrap().to.0);
    let (flag, f) = (bool_phi(&m, join), bool_phi(&m, pend));
    let Terminator::If { condition: h, .. } = m.blocks[pend - 1].terminator else { panic!("B branches on h") };
    let bnd = pend + 1;
    let lits = |l: &[(ValueId, bool)]| -> Lits { Rc::from(l) };
    let mut scratch = vec![(ValueId(0), true)];
    let mut across = |b: usize, e: EdgeId, l: &Lits| flow.cx.lits_across(b, e, l, &mut scratch);
    let none = lits(&[]);
    assert!(Rc::ptr_eq(&across(join, arm, &none).unwrap(), &none), "no lits and no branch: nothing new");
    let kept = lits(&[(f, true)]);
    assert!(Rc::ptr_eq(&across(join, arm, &kept).unwrap(), &kept), "a phi of another block stays and is shared");
    assert_eq!(*across(join, arm, &lits(&[(flag, false)])).unwrap(), [(f, false)], "a phi of b takes its arm over e");
    assert_eq!(*across(join, edge_id(bnd, 0), &lits(&[(flag, false)])).unwrap(), [], "a constant arm that agrees is checked off");
    assert_eq!(across(join, edge_id(bnd, 0), &lits(&[(flag, true)])), None, "a constant arm that disagrees contradicts");
    assert_eq!(*across(pend, edge_id(pend - 1, 0), &lits(&[(f, true)])).unwrap(), [(h, true)], "the arm and the branch agree once");
    assert_eq!(across(pend, edge_id(pend - 1, 0), &lits(&[(f, false)])), None, "the arm wanted against the branch contradicts");
    let shared = across(pend - 1, edge_id(0, 0), &none).unwrap();
    assert!(Rc::ptr_eq(&shared, &none), "a branch on a non-phi adds nothing and shares the input");
}

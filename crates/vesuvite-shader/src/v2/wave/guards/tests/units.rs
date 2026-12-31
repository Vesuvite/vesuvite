//! Unit tests for sorted facts, path widening, merging, caching, and liveness pruning.
use super::*;
use crate::v2::cfg::{BlockId, Edge};
use std::collections::{BTreeMap, BTreeSet};

/// A class with flag `k` set to `bit`, `c` clean, and phi `p` having taken `arm`.
fn armed(bit: u64, arm: u32) -> Facts {
    Facts {
        flags: VecMap(vec![(ValueId(1), bit)]),
        clean: VecSet::one(ValueId(2)),
        arms: VecMap(vec![(ValueId(3), ValueId(100 + arm))]),
        ..Facts::default()
    }
}

fn tainted(p: Paths) -> State {
    State { taint: VecMap(vec![(ValueId(9), Rc::new(p))]), control: VecMap::default() }
}

/// A class drawn from `seed` over values 0..6: the facts as sorted vectors and as the ordered maps they stand for.
#[allow(clippy::type_complexity)]
fn drawn(seed: &mut u64) -> (Facts, [BTreeMap<ValueId, u64>; 3], [BTreeSet<ValueId>; 3]) {
    let mut next = || {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    };
    let mut maps: [BTreeMap<ValueId, u64>; 3] = Default::default();
    let mut sets: [BTreeSet<ValueId>; 3] = Default::default();
    for _ in 0..next() % 8 {
        let (k, v, which) = (ValueId((next() % 6) as u32), next() % 2, next() % 6);
        match which {
            0..3 => {
                maps[which as usize].insert(k, v);
            }
            _ => {
                sets[which as usize - 3].insert(k);
            }
        }
    }
    let map = |m: &BTreeMap<ValueId, u64>| VecMap(m.iter().map(|(&k, &v)| (k, v)).collect());
    let set = |s: &BTreeSet<ValueId>| VecSet::of(s.iter().rev().copied());
    let f = Facts {
        flags: map(&maps[0]),
        lanes: VecMap(maps[1].iter().map(|(&k, &v)| (k, Known { within: (v == 1).then_some(ValueId(5)), bits: v })).collect()),
        arms: VecMap(maps[2].iter().map(|(&k, &v)| (k, ValueId(v as u32))).collect()),
        nonempty: set(&sets[0]),
        empty: set(&sets[1]),
        clean: set(&sets[2]),
    };
    (f, maps, sets)
}

#[test]
fn sorted_vector_facts_keep_the_ordered_map_semantics() {
    let agree = |a: &BTreeMap<ValueId, u64>, b: &BTreeMap<ValueId, u64>| a.iter().all(|(k, v)| b.get(k) == Some(v));
    let shared = |a: &BTreeMap<ValueId, u64>, b: &BTreeMap<ValueId, u64>| -> Vec<(ValueId, u64)> {
        a.iter().filter(|(k, v)| b.get(k) == Some(v)).map(|(&k, &v)| (k, v)).collect()
    };
    let mut seed = 7u64;
    for _ in 0..4000 {
        let ((f, fm, fs), (g, gm, gs)) = (drawn(&mut seed), drawn(&mut seed));
        let but_arms = agree(&fm[0], &gm[0]) && agree(&fm[1], &gm[1]) && (0..3).all(|i| fs[i].is_subset(&gs[i]));
        assert_eq!(f.weaker_but_arms(&g), but_arms, "{f:?} {g:?}");
        assert_eq!(f.weaker(&g), but_arms && agree(&fm[2], &gm[2]), "{f:?} {g:?}");
        let met = f.meet(&g);
        assert_eq!(met.flags.0, shared(&fm[0], &gm[0]));
        assert_eq!(met.arms.iter().map(|(k, v)| (k, v.0 as u64)).collect::<Vec<_>>(), shared(&fm[2], &gm[2]));
        assert_eq!(met.clean.0, fs[2].intersection(&gs[2]).copied().collect::<Vec<_>>());
        assert!(met.weaker(&f) && met.weaker(&g), "the meet holds on the paths of both");
        assert_eq!(f == g, fm == gm && fs == gs, "equality is the maps'");
        let keep = |v: ValueId| v.0 % 3 != 0;
        let mentions = fm.iter().flat_map(|m| m.keys()).chain(fs.iter().flatten()).any(|&k| !keep(k))
            || fm[1].values().any(|&v| v == 1 && !keep(ValueId(5)))
            || fm[2].values().any(|&v| !keep(ValueId(v as u32)));
        assert_eq!(f.mentions(keep), mentions, "{f:?}");
        let mut kept = f.clone();
        kept.retain(keep);
        assert!(!kept.mentions(keep) && kept.weaker(&f), "{kept:?}");
        assert_eq!(kept.clean.0, fs[2].iter().copied().filter(|&k| keep(k)).collect::<Vec<_>>());
        let mut grown = f.clone();
        grown.flags.extend(g.flags.iter());
        let mut want = fm[0].clone();
        want.extend(gm[0].iter());
        assert_eq!(grown.flags.0, want.into_iter().collect::<Vec<_>>(), "a later entry replaces an earlier");
        let mut absent = f.clone();
        g.flags.iter().for_each(|(k, v)| absent.flags.insert_absent(k, v));
        let mut want = gm[0].clone();
        want.extend(fm[0].iter());
        assert_eq!(absent.flags.0, want.into_iter().collect::<Vec<_>>(), "insert_absent keeps an existing entry");
    }
}

#[test]
fn a_session_walks_each_mask_for_launched_masks_once_with_the_same_answer() {
    let mut hits = 0;
    for m in [dispatch(Flag::Skips, false, false).0, one_hot_dispatch(5, Leaf::OneHot).0, flag_set_before_the_arm(Leaf::OneHot).0] {
        let place = Placement::of(&m);
        let cx = Cx::new(&m, &place);
        for x in (0..m.values.len() as u32).map(ValueId).filter(|x| m.values[x.index()].ty == Ty::Mask) {
            let want = launched_within(&m, x, LAUNCH_DEPTH);
            let first = cx.launched(x);
            assert_eq!(*first, *want, "{x:?}");
            assert!(Rc::ptr_eq(&first, &cx.launched(x)), "the second query reuses the first walk");
            hits += usize::from(!want.is_empty());
        }
    }
    assert!(hits > 0, "some mask holds a launched mask");
}

#[test]
fn classes_apart_only_in_arms_merge_before_disjuncts_meet_away_flags_and_clean_lanes() {
    let p = Paths::of((0..6).map(|i| armed(i % 2, i as u32)));
    assert_eq!(p.0.len(), 2, "six classes over two flag values keep the two apart: {p:?}");
    for f in &p.0 {
        assert!(f.clean.contains(&ValueId(2)), "clean lanes survive the merge");
        assert!(f.arms.is_empty(), "arms the merged classes disagree on lapse");
    }
    assert_ne!(p.0[0].flags, p.0[1].flags, "the flag still splits the classes");
}

/// adc5c689b0552cc2: MS loops whose phis keep taking new arms changed block states past `WIDEN_AFTER`, widening every
/// pending sampler to all paths and refusing all 8 MS gameplay witnesses.
#[test]
fn churning_arms_lapse_before_any_taint_widens_to_all_paths() {
    let old = tainted(Paths(vec![armed(0, 0)]));
    let mut w = Widening { changes: WIDEN_AFTER, armless: false };
    let joined = w.join(&old, &tainted(Paths(vec![armed(0, 1)])));
    let f = &joined.taint.get(&ValueId(9)).expect("joined taints 9").0;
    assert_eq!(f.len(), 1, "{f:?}");
    assert_eq!(f[0], Facts { arms: VecMap::default(), ..armed(0, 0) }, "arms lapse, flags and clean lanes stay");
    assert!(w.armless && w.changes == 0, "{w:?}");
    assert_eq!(w.join(&joined, &tainted(Paths(vec![armed(0, 2)]))), joined, "an armless block never changes on new arms");
    let mut w = Widening { changes: WIDEN_AFTER, armless: true };
    let widened = w.join(&joined, &tainted(Paths(vec![armed(1, 3)])));
    assert_eq!(**widened.taint.get(&ValueId(9)).expect("widened taints 9"), Paths(vec![Facts::default()]), "a block still changing once armless widens");
}

#[test]
fn merged_taint_maps_keep_the_ordered_map_join() {
    let mut seed = 11u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed >> 33
    };
    let pool: Vec<Rc<Paths>> = (0..3).map(|i| Rc::new(Paths(vec![armed(i, i as u32)]))).collect();
    for _ in 0..2000 {
        let mut draw = || -> BTreeMap<ValueId, Rc<Paths>> {
            (0..next() % 6).map(|_| (ValueId((next() % 8) as u32), pool[(next() % 3) as usize].clone())).collect()
        };
        let (a, b) = (draw(), draw());
        let vec_of = |m: &BTreeMap<ValueId, Rc<Paths>>| VecMap(m.iter().map(|(&k, p)| (k, p.clone())).collect());
        let mut calls = Vec::new();
        let got = merged(&vec_of(&a), &vec_of(&b), |x, y| {
            calls.push((Rc::as_ptr(x), Rc::as_ptr(y)));
            Rc::new(x.union(y))
        });
        let mut want = a.clone();
        let mut want_calls = Vec::new();
        for (&k, y) in &b {
            let joined = match want.get(&k) {
                Some(x) if Rc::ptr_eq(x, y) => continue,
                Some(x) => {
                    want_calls.push((Rc::as_ptr(x), Rc::as_ptr(y)));
                    Rc::new(x.union(y))
                }
                None => y.clone(),
            };
            want.insert(k, joined);
        }
        assert_eq!(got.keys().collect::<Vec<_>>(), want.keys().copied().collect::<Vec<_>>(), "{a:?} {b:?}");
        assert!(got.entries().zip(&want).all(|((_, x), (_, y))| x == y), "{a:?} {b:?}");
        assert_eq!(calls, want_calls, "unions run once per key both hold apart, in key order");
    }
}

#[test]
fn classes_where_shares_paths_it_keeps_whole_and_clones_only_a_strict_subset() {
    let (m, ..) = flag_set_before_the_arm(Leaf::OneHot);
    let place = Placement::of(&m);
    let cx = Cx::new(&m, &place);
    let p = Rc::new(Paths(vec![armed(0, 0), armed(1, 1), armed(0, 2)]));
    let bit = |proof: &Proof<'_>| proof.facts.flags.get(&ValueId(1)).copied();
    assert!(Rc::ptr_eq(&classes_where(&m, &cx, &p, |_| true).unwrap(), &p), "all kept: the same paths");
    assert_eq!(classes_where(&m, &cx, &p, |_| false), None, "none kept");
    let zeros = classes_where(&m, &cx, &p, |proof| bit(proof) == Some(0)).unwrap();
    assert_eq!(*zeros, Paths::of([armed(0, 0), armed(0, 2)]), "the first dropped class splits the kept ones in order");
    let tail = classes_where(&m, &cx, &p, |proof| bit(proof) == Some(1)).unwrap();
    assert_eq!(*tail, Paths::of([armed(1, 1)]));
}

/// The containment answers one `Cx` keeps for every class are never one that a class's own facts decide.
#[test]
fn a_mask_select_answers_each_class_by_its_own_condition() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let c = unknown(&mut b, 0, 3);
    let none = b.value(0, Ty::Mask, Op::Bits(0));
    let picked = b.value(0, Ty::Mask, Op::Select { condition: c, yes: ValueId(0), no: none });
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[picked])));
    b.close_effect_phis();
    b.m.verify().unwrap();
    let place = Placement::of(&b.m);
    let shared = Cx::new(&b.m, &place);
    for bit in [None, Some(1), Some(0), Some(1), None] {
        let mut facts = Facts::default();
        facts.flags.insert(any, 0);
        facts.flags.extend(bit.map(|k| (c, k)));
        for cx in [&shared, &Cx::new(&b.m, &place)] {
            let proof = Proof { m: &b.m, cx, facts: &facts };
            assert_eq!(proof.launch_empty(), bit == Some(1), "EXEC lies in the select only where {bit:?} picks it");
        }
    }
}

/// 39f0e9aeb156a61c: `flagged`, `join: if f -> skip else R: load(p)`, then `tail` blocks no value of the arm reaches.
#[test]
fn a_dead_value_stops_its_flow_at_its_last_reader_however_long_the_tail() {
    let (mut b, p, f, join) = flagged(Ty::BOOL, 0, 1);
    let [reader, skip] = [(); 2].map(|_| b.block());
    for x in [reader, skip] {
        b.effect_phi(x);
    }
    b.branch(join, f, skip, reader);
    let zero = b.value(reader, Ty::U32, Op::Bits(0));
    b.effect(reader, |after| buffer_load(after, p, zero, ValueId(0), false));
    let merge = b.block();
    b.effect_phi(merge);
    b.jump(reader, merge);
    b.jump(skip, merge);
    chain(&mut b, merge, 300);
    b.close_effect_phis();
    b.m.verify().unwrap();
    let (ok, visits) = routed_visits(&b.m, p, edge_id(2, 0));
    assert!(ok, "f skips the only reader");
    assert!(visits <= 2, "{visits} blocks run past p's last reader");
}

/// Where the arm's only reader sits, `gap` blocks past its join.
#[derive(Clone, Copy, Debug)]
enum LateUse {
    BlockExec,
    EdgeExec,
    Condition,
    BackEdgeArm,
    Switch,
}

/// `flagged`, a phi `f` at its join with a lane-data pending arm, `gap` blocks, then the one use `how` of `f` (or of the
/// descriptor phi `p` for `BackEdgeArm`). Returns the module and the routed phi.
fn late_use(how: LateUse, gap: usize) -> (Module, ValueId) {
    let (mut b, p, _, join) = flagged(Ty::BOOL, 0, 1);
    let (ty, bound, pending) = match how {
        LateUse::BlockExec | LateUse::EdgeExec => {
            let bits = b.value(0, Ty::U32, Op::Bits(0xF));
            (Ty::Mask, ValueId(0), b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[bits]))))
        }
        LateUse::Switch => (Ty::U32, b.value(0, Ty::U32, Op::Bits(0)), b.value(0, Ty::U32, Op::Input(Input::UserSgpr(3)))),
        _ => (Ty::BOOL, b.value(0, Ty::BOOL, Op::Bits(0)), unknown(&mut b, 0, 3)),
    };
    let f = b.phi(join, ty);
    b.set_phi(f, vec![(edge_id(1, 0), bound), (edge_id(2, 0), pending)]);
    let at = chain(&mut b, join, gap);
    let [then, alt, exit] = [(); 3].map(|_| b.block());
    for x in [then, alt, exit] {
        b.effect_phi(x);
    }
    b.jump(alt, exit);
    let routed = match how {
        LateUse::BackEdgeArm => p,
        _ => f,
    };
    match how {
        LateUse::BlockExec => {
            b.jump(at, then);
            b.m.blocks[then].exec = ExecMask(f);
            b.jump(then, alt);
        }
        LateUse::EdgeExec => {
            b.jump(at, then);
            b.jump(then, alt);
            if let Terminator::Jump(e) = &mut b.m.blocks[then].terminator {
                e.exec = ExecMask(f);
            }
        }
        LateUse::Condition => {
            b.jump(at, then);
            b.branch(then, f, alt, exit);
        }
        LateUse::Switch => {
            b.jump(at, then);
            let to = |x: usize| Edge { to: BlockId(x), exec: ExecMask(ValueId(0)) };
            b.m.blocks[then].terminator = Terminator::Switch { selector: f, default: to(exit), cases: vec![(1, to(alt))] };
        }
        LateUse::BackEdgeArm => {
            let fresh = b.value(at, desc(), root(1));
            b.jump(at, then);
            let x = b.phi(then, desc());
            let zero = b.value(then, Ty::U32, Op::Bits(0));
            b.effect(then, |after| buffer_load(after, x, zero, ValueId(0), false));
            let c = unknown(&mut b, then, 4);
            b.branch(then, c, then, alt);
            b.m.values[x.index()].op =
                Op::DescriptorPhi(vec![(edge_id(at, 0), DescriptorArm::Bound(fresh)), (edge_id(then, 0), DescriptorArm::Bound(p))]);
        }
    }
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, routed)
}

#[test]
fn a_value_read_only_far_past_its_join_is_still_observed_there() {
    for how in [LateUse::BlockExec, LateUse::EdgeExec, LateUse::Condition, LateUse::BackEdgeArm, LateUse::Switch] {
        for gap in [0, 1, 40] {
            let (m, routed) = late_use(how, gap);
            let (ok, _) = routed_visits(&m, routed, edge_id(2, 0));
            assert!(!ok, "{how:?} after {gap} blocks reads the arm");
        }
    }
}

#[test]
fn lane_value_caps_depth_and_memoizes_cmp_bitcast_select_dags() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lane_bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
    let fallback_b = b.value(0, Ty::BOOL, Op::Bits(0));
    let seed_u = b.value(0, Ty::U32, Op::Bits(7));
    let seed_b = b.value(0, Ty::BOOL, Op::Bits(1));
    let unk_b = unknown(&mut b, 0, 0);

    // Bitcast chain hitting exact `PROOF_DEPTH` and one step past it.
    let mut bc = seed_u;
    let mut bc_at_cap = seed_u;
    for step in 0..=PROOF_DEPTH {
        let next_ty = if step % 2 == 0 { Ty::F32 } else { Ty::U32 };
        bc = b.value(0, next_ty, Op::Bitcast(bc));
        if step + 1 == PROOF_DEPTH {
            bc_at_cap = bc;
        }
    }
    let bc_past_cap = bc;

    // 64-level diamond DAG of `Cmp` and `Select` over both known and unknown leaves.
    let mut known_dag = seed_b;
    let mut unknown_dag = unk_b;
    let mut dag_at_cap = seed_b;
    let mut dag_past_cap = seed_b;
    for i in 0..64usize {
        known_dag = if i % 2 == 0 {
            b.value(0, Ty::BOOL, cmp_eq(known_dag, known_dag))
        } else {
            b.value(0, Ty::BOOL, Op::Select { condition: lane_bit, yes: known_dag, no: fallback_b })
        };
        unknown_dag = b.value(0, Ty::BOOL, cmp_eq(unknown_dag, unknown_dag));
        if i + 1 == PROOF_DEPTH as usize {
            dag_at_cap = known_dag;
        } else if i + 1 == PROOF_DEPTH as usize + 1 {
            dag_past_cap = known_dag;
        }
    }

    // Shallow balanced `Cmp` tree with more than `LANE_VALUE_NODES` distinct internal nodes.
    let mut level: Vec<ValueId> = (0..LANE_VALUE_NODES + 64).map(|_| b.value(0, Ty::BOOL, Op::Bits(1))).collect();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        for pair in level.chunks(2) {
            let v = match pair {
                [l, r] => b.value(0, Ty::BOOL, cmp_eq(*l, *r)),
                [only] => *only,
                _ => unreachable!(),
            };
            next.push(v);
        }
        level = next;
    }
    let over_nodes = level[0];

    b.m.verify().unwrap();
    let place = Placement::of(&b.m);
    let cx = Cx::new(&b.m, &place);
    let facts = Facts::default();
    let proof = Proof { m: &b.m, cx: &cx, facts: &facts };
    let lanes = Some(ValueId(0));

    assert_eq!(proof.lane_value(bc_at_cap, lanes), Some(7));
    assert_eq!(proof.lane_value(bc_past_cap, lanes), None);
    assert_eq!(proof.lane_value(dag_at_cap, lanes), Some(1));
    assert_eq!(proof.lane_value(dag_past_cap, lanes), None);
    assert_eq!(proof.lane_value(known_dag, lanes), None);
    assert_eq!(proof.lane_value(unknown_dag, lanes), None);

    let mut memo = FxMap::default();
    assert_eq!(proof.lane_value_inner(known_dag, lanes, 128, &mut memo), Some(1));
    assert_eq!(memo.len(), 64);

    let mut unknown_memo = FxMap::default();
    assert_eq!(proof.lane_value_inner(unknown_dag, lanes, 128, &mut unknown_memo), None);
    assert_eq!(unknown_memo.len(), 65);

    let mut budget_memo = FxMap::default();
    assert_eq!(proof.lane_value_inner(over_nodes, None, 32, &mut budget_memo), None);
    assert!(budget_memo.len() >= LANE_VALUE_NODES && budget_memo.len() <= LANE_VALUE_NODES + 32);
}

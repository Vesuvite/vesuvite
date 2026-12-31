use super::*;

#[test]
fn nonempty_proof_matches_wave_nonempty() {
    let mut b = Build::new(Width::W32);
    let a = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, EXEC])));
    let any_a = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[a])));
    let (yes, no, merge) = (b.block(), b.block(), b.block());
    b.term(0, Terminator::If { condition: any_a, yes: edge(yes), no: edge(no) });
    b.term(yes, Terminator::Jump(edge(merge)));
    b.term(no, Terminator::Jump(edge(merge)));
    let tree = super::super::super::Tree::of(&b.m);
    let loops = super::super::Loops::with_tree(&b.m, &tree);
    let mut proof = super::super::NonemptyProof::new(&b.m, &tree.dom, tree.cyclic(&b.m), &loops);
    for blk in [0, yes, no, merge] {
        for mask in [EXEC, a] {
            assert_eq!(
                proof.wave_nonempty(mask, blk),
                super::super::super::super::wave::dependence::wave_nonempty(&b.m, mask, blk),
                "mask={mask:?} blk={blk}"
            );
        }
    }
}

/// `feasible` / `within` replays and the fixed-root tallies shared across one proof's queries answer exactly as a
/// fresh proof per query does, in either query order.
#[test]
fn nonempty_proof_reuse_matches_fresh_proofs() {
    let mut b = Build::new(Width::W32);
    let a = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, EXEC])));
    let any_a = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[a])));
    let (yes, no, merge, inner, skip, end) = (b.block(), b.block(), b.block(), b.block(), b.block(), b.block());
    b.term(0, Terminator::If { condition: any_a, yes: edge(yes), no: edge(no) });
    b.term(yes, Terminator::Jump(edge(merge)));
    b.term(no, Terminator::Jump(edge(merge)));
    let z = b.add(0, Ty::Mask, Op::Bits(0));
    let p = b.add(merge, Ty::Mask, Op::Phi(vec![(from(yes, 0), a), (from(no, 0), z)]));
    let any_p = b.add(merge, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[p])));
    b.term(merge, Terminator::If { condition: any_p, yes: edge(inner), no: edge(skip) });
    b.term(inner, Terminator::Jump(edge(end)));
    b.term(skip, Terminator::Jump(edge(end)));
    let tree = super::super::super::Tree::of(&b.m);
    let loops = super::super::Loops::with_tree(&b.m, &tree);
    let queries: Vec<(ValueId, usize)> =
        [0, yes, no, merge, inner, skip, end].into_iter().flat_map(|blk| [EXEC, a, p].map(|mask| (mask, blk))).collect();
    let fresh: Vec<bool> = queries
        .iter()
        .map(|&(mask, blk)| super::super::NonemptyProof::new(&b.m, &tree.dom, tree.cyclic(&b.m), &loops).wave_nonempty(mask, blk))
        .collect();
    for order in [false, true] {
        let mut proof = super::super::NonemptyProof::new(&b.m, &tree.dom, tree.cyclic(&b.m), &loops);
        let mut idx: Vec<usize> = (0..queries.len()).collect();
        if order {
            idx.reverse();
        }
        for i in idx {
            let (mask, blk) = queries[i];
            assert_eq!(proof.wave_nonempty(mask, blk), fresh[i], "mask={mask:?} blk={blk} reversed={order}");
            assert_eq!(proof.wave_nonempty(mask, blk), fresh[i], "repeat mask={mask:?} blk={blk}");
        }
    }
    assert!(fresh.iter().any(|&ok| ok) && fresh.iter().any(|&ok| !ok), "queries cover both answers");
}

/// Feasibility memos kept over a renumbering give a fresh proof's answers and step charges; a changed fact drops them.
#[test]
fn nonempty_cache_keeps_path_memos_only_while_branch_facts_match() {
    let build = |pad: usize, flipped: bool| {
        let mut b = Build::new(Width::W32);
        for i in 0..pad {
            b.add(0, Ty::U32, Op::Bits(100 + i as u64));
        }
        let (c0, c1) = (unknown_bool(&mut b, 0, 0), unknown_bool(&mut b, 0, 1));
        let a = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, EXEC])));
        let z = b.add(0, Ty::Mask, Op::Bits(0));
        let (off, on) = (b.bits(0, Ty::BOOL, 0), b.bits(0, Ty::BOOL, 1));
        let [yes, no, merge, inner, skip] = [(); 5].map(|_| b.block());
        b.term(0, Terminator::If { condition: c0, yes: edge(yes), no: edge(no) });
        b.term(yes, Terminator::Jump(edge(merge)));
        b.term(no, Terminator::Jump(edge(merge)));
        let mask = b.add(merge, Ty::Mask, Op::Phi(vec![(from(yes, 0), a), (from(no, 0), z)]));
        let (l, r) = if flipped { (off, on) } else { (on, off) };
        let taken = b.add(merge, Ty::BOOL, Op::Phi(vec![(from(yes, 0), l), (from(no, 0), r)]));
        let both = b.add(merge, Ty::BOOL, Op::Select { condition: taken, yes: on, no: off });
        b.term(merge, Terminator::If { condition: both, yes: edge(inner), no: edge(skip) });
        b.term(inner, Terminator::If { condition: c1, yes: edge(skip), no: edge(skip) });
        b.m.verify().expect("ir verify");
        (b, mask, [yes, no, merge, inner, skip])
    };
    let run = |cache, pad, flipped| {
        let (b, mask, blocks) = build(pad, flipped);
        let tree = super::super::super::Tree::of(&b.m);
        let loops = super::super::Loops::with_tree(&b.m, &tree);
        let mut proof = super::super::NonemptyProof::from_cache(&b.m, &tree.dom, tree.cyclic(&b.m), &loops, cache);
        let kept = proof.trie.len();
        let answers = blocks.map(|blk| (proof.wave_nonempty(mask, blk), proof.steps));
        (answers, kept, proof.into_cache())
    };
    let (first, _, mut cache) = run(super::super::NonemptyCache::default(), 0, false);
    assert!(first.iter().any(|a| a.0) && first.iter().any(|a| !a.0), "{first:?}");
    let grown = cache.trie.len();
    assert!(grown > 1);
    cache.invalidate();
    let (renumbered, kept, mut cache) = run(cache, 40, false);
    assert_eq!((renumbered, kept), (run(super::super::NonemptyCache::default(), 40, false).0, grown));
    cache.invalidate();
    let (changed, kept, mut cache) = run(cache, 40, true);
    assert_eq!((changed, kept), (run(super::super::NonemptyCache::default(), 40, true).0, 1));
    assert_ne!(changed, renumbered);
    cache.invalidate_cfg();
    assert_eq!(run(cache, 40, true).1, 1, "a CFG edit drops the memos even when the facts read back alike");
}

#[test]
fn nonempty_proof_starved_within_implies_and_replay_parity() {
    let mut b = Build::new(Width::W64);
    let id = local_id(&mut b);
    let (k0, k1, k2) = (b.bits(0, Ty::U32, 0), b.bits(0, Ty::U32, 1), b.bits(0, Ty::U32, 2));
    let c0 = cmp(&mut b, CmpOp::Eq, false, id, k0);
    let c1 = cmp(&mut b, CmpOp::Eq, false, id, k1);
    let c2 = cmp(&mut b, CmpOp::Eq, false, id, k2);
    let m0 = ballot(&mut b, 0, c0);
    let m1 = ballot(&mut b, 0, c1);
    let m2 = ballot(&mut b, 0, c2);
    let p = b.add(0, Ty::Mask, Op::Mask(MaskOp::Or, Args::new(&[m1, m2])));
    let a = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[p, m0])));
    let tree = super::super::super::Tree::of(&b.m);
    let loops = super::super::Loops::with_tree(&b.m, &tree);
    let mut proof = super::super::NonemptyProof::new(&b.m, &tree.dom, tree.cyclic(&b.m), &loops);
    let mut path = super::super::NePath::default();
    path.sized(b.m.blocks.len(), b.m.values.len());
    path.nodes.push(0);

    // Starved `within_search` still returns `true` via `implies_in`; must not cache `max_starved_left`.
    proof.steps = 2;
    proof.starved = 0;
    assert!(proof.within(a, m0, super::super::NeView::Wave, &mut path, super::super::NE_SUBSET_DEPTH));
    assert!(proof.starved > 0, "sub-searches starved before implies_in fallback");
    let true_key = super::super::ne_within_key(0, a, m0, super::super::NeView::Wave, super::super::NE_SUBSET_DEPTH);
    assert_eq!(proof.withins.get(&true_key).and_then(|c| c.max_starved_left), None);
    proof.steps = 2;
    assert!(proof.within(a, m0, super::super::NeView::Wave, &mut path, super::super::NE_SUBSET_DEPTH));

    // Starved `within_search` returning `false` records `max_starved_left` and replays identically for `left <= max`.
    proof.steps = 2;
    let s_before = proof.starved;
    assert!(!proof.within(a, m2, super::super::NeView::Wave, &mut path, super::super::NE_SUBSET_DEPTH));
    assert!(proof.starved > s_before);
    let false_key = super::super::ne_within_key(0, a, m2, super::super::NeView::Wave, super::super::NE_SUBSET_DEPTH);
    assert_eq!(proof.withins.get(&false_key).and_then(|c| c.max_starved_left), Some(2));
    for budget in [2, 1, 0] {
        let mut fresh = super::super::NonemptyProof::new(&b.m, &tree.dom, tree.cyclic(&b.m), &loops);
        let mut fpath = super::super::NePath::default();
        fpath.sized(b.m.blocks.len(), b.m.values.len());
        fpath.nodes.push(0);
        fresh.steps = budget;
        let f_ok = fresh.within(a, m2, super::super::NeView::Wave, &mut fpath, super::super::NE_SUBSET_DEPTH);

        proof.steps = budget;
        let s0 = proof.starved;
        let c_ok = proof.within(a, m2, super::super::NeView::Wave, &mut path, super::super::NE_SUBSET_DEPTH);
        assert_eq!(c_ok, f_ok, "budget={budget}");
        assert_eq!(proof.steps, 0, "budget={budget}");
        assert!(proof.starved > s0, "budget={budget}");
    }
    proof.steps = super::super::NE_PATH_STEPS;
    let s0 = proof.starved;
    assert!(!proof.within(a, m2, super::super::NeView::Wave, &mut path, super::super::NE_SUBSET_DEPTH));
    assert_eq!(proof.starved, s0);
    assert!(proof.withins.get(&false_key).and_then(|c| c.done).is_some());

    // Starved `feasible` records `max_starved_left` and replays identically.
    let mut fb = Build::new(Width::W32);
    let c0 = unknown_bool(&mut fb, 0, 0);
    let c1 = unknown_bool(&mut fb, 0, 1);
    let (yes, no, merge, inner, skip) = (fb.block(), fb.block(), fb.block(), fb.block(), fb.block());
    fb.term(0, Terminator::If { condition: c0, yes: edge(yes), no: edge(no) });
    fb.term(yes, Terminator::Jump(edge(merge)));
    fb.term(no, Terminator::Jump(edge(merge)));
    let phi = fb.add(merge, Ty::BOOL, Op::Phi(vec![(from(yes, 0), c0), (from(no, 0), c1)]));
    fb.term(merge, Terminator::If { condition: phi, yes: edge(inner), no: edge(skip) });
    let ftree = super::super::super::Tree::of(&fb.m);
    let floops = super::super::Loops::with_tree(&fb.m, &ftree);
    let mut fproof = super::super::NonemptyProof::new(&fb.m, &ftree.dom, ftree.cyclic(&fb.m), &floops);
    let mut dpath = super::super::NePath::default();
    dpath.sized(fb.m.blocks.len(), fb.m.values.len());
    fproof.push_entry_facts(inner, &mut dpath);
    fproof.steps = 0;
    fproof.starved = 0;
    assert!(fproof.feasible(&mut dpath, super::super::NE_FEASIBLE_DEPTH));
    assert!(fproof.starved > 0);
    fproof.steps = 0;
    let s0 = fproof.starved;
    assert!(fproof.feasible(&mut dpath, super::super::NE_FEASIBLE_DEPTH));
    assert_eq!(fproof.steps, 0);
    assert!(fproof.starved > s0);
    fproof.steps = super::super::NE_PATH_STEPS;
    let s0 = fproof.starved;
    assert!(fproof.feasible(&mut dpath, super::super::NE_FEASIBLE_DEPTH));
    assert_eq!(fproof.starved, s0);
    dpath.unwind((0, 0));
}

#[test]
fn rule4_cached_worklist_matches_fresh_including_pending_wakeup_and_mask_dirty() {
    // Subtest 1: `pending` true -> false wakeup across arena compaction (`remove`) + settled select skip.
    let build_pending = || {
        let mut b = Build::new(Width::W64);
        let effect = b.add(0, Ty::Effect, Op::EntryEffect);
        let id = local_id(&mut b);
        let k0 = b.bits(0, Ty::U32, 0);
        let cx = cmp(&mut b, CmpOp::Eq, false, id, k0);
        let x = ballot(&mut b, 0, cx);
        let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
        let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let v = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
        let refused = b.add(0, Ty::U32, Op::Refused("pending"));
        let s_wide = b.add(0, Ty::U32, Op::Select { condition: bit, yes: y, no: v });
        let mut cur = s_wide;
        for _ in 0..=super::super::READER_BUDGET {
            cur = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[cur, k0])));
        }
        export_u32(&mut b, 0, effect, cur, x);
        let s_settled = b.add(0, Ty::U32, Op::Select { condition: bit, yes: y, no: v });
        export_u32(&mut b, 0, effect, s_settled, EXEC);
        (b, refused, s_wide, s_settled)
    };
    let (mut cached, refused_c, s_wide_c, s_settled_c) = build_pending();
    let (mut fresh, refused_f, _, _) = build_pending();
    let c_tree = super::super::super::Tree::of(&cached.m);
    let f_tree = super::super::super::Tree::of(&fresh.m);
    let mut state = super::super::SettleState::new();
    assert!(!super::super::elide_masked_selects_with_state(&mut cached.m, &c_tree, &mut state));
    assert!(!super::super::elide_masked_selects_with_tree(&mut fresh.m, &f_tree));
    let mut dead_c = vec![false; cached.m.values.len()];
    dead_c[refused_c.index()] = true;
    super::super::super::remove(&mut cached.m, &dead_c).unwrap();
    state.note_mutation();
    let mut dead_f = vec![false; fresh.m.values.len()];
    dead_f[refused_f.index()] = true;
    super::super::super::remove(&mut fresh.m, &dead_f).unwrap();
    assert!(super::super::elide_masked_selects_with_state(&mut cached.m, &c_tree, &mut state));
    assert!(super::super::elide_masked_selects_with_tree(&mut fresh.m, &f_tree));
    assert!(cached.m.values.iter().map(|v| &v.op).eq(fresh.m.values.iter().map(|v| &v.op)));
    let shifted_wide = ValueId(s_wide_c.0 - 1);
    let shifted_settled = ValueId(s_settled_c.0 - 1);
    assert!(matches!(cached.op(shifted_wide), Op::Select { yes, no, .. } if yes == no));
    assert!(matches!(cached.op(shifted_settled), Op::Select { yes, no, .. } if yes != no));

    // Subtest 2: `mask_dirty` invalidates settled selects and `Loops` so newly covered select elides.
    let build_mask_dirty = || {
        let mut b = Build::new(Width::W64);
        let effect = b.add(0, Ty::Effect, Op::EntryEffect);
        let id = local_id(&mut b);
        let k0 = b.bits(0, Ty::U32, 0);
        let cx = cmp(&mut b, CmpOp::Eq, false, id, k0);
        let x = ballot(&mut b, 0, cx);
        let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
        let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let v = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
        let s = b.add(0, Ty::U32, Op::Select { condition: bit, yes: y, no: v });
        let m_exp = b.add(0, Ty::Mask, Op::Mask(MaskOp::Or, Args::new(&[EXEC, x])));
        export_u32(&mut b, 0, effect, s, m_exp);
        (b, s, x, m_exp)
    };
    let (mut cached, s_c, x_c, m_exp_c) = build_mask_dirty();
    let (mut fresh, _, x_f, m_exp_f) = build_mask_dirty();
    let c_tree = super::super::super::Tree::of(&cached.m);
    let f_tree = super::super::super::Tree::of(&fresh.m);
    let mut state = super::super::SettleState::new();
    assert!(!super::super::elide_masked_selects_with_state(&mut cached.m, &c_tree, &mut state));
    assert!(!super::super::elide_masked_selects_with_tree(&mut fresh.m, &f_tree));
    cached.m.values[m_exp_c.index()].op = Op::Mask(MaskOp::And, Args::new(&[EXEC, x_c]));
    state.note_mutation();
    fresh.m.values[m_exp_f.index()].op = Op::Mask(MaskOp::And, Args::new(&[EXEC, x_f]));
    assert!(super::super::elide_masked_selects_with_state(&mut cached.m, &c_tree, &mut state));
    assert!(super::super::elide_masked_selects_with_tree(&mut fresh.m, &f_tree));
    assert!(cached.m.values.iter().map(|v| &v.op).eq(fresh.m.values.iter().map(|v| &v.op)));
    assert!(matches!(cached.op(s_c), Op::Select { yes, no, .. } if yes == no));
}

/// `p` as a wave-uniform `Cmp(Eq, x, 0)` over `x`, branching on `Any(Select(p, EXEC, 0))`; true when that folds to `p`.
fn predicated_any_folds(uniform: impl FnOnce(&mut Build) -> ValueId) -> bool {
    let mut b = Build::new(Width::W64);
    b.m.stage = HwStage::Ms;
    b.m.workgroup_size = Some([128, 1, 1]);
    let p = uniform(&mut b);
    let z = b.add(0, Ty::Mask, Op::Bits(0));
    let sel = b.add(0, Ty::Mask, Op::Select { condition: p, yes: EXEC, no: z });
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[sel])));
    let (y, n) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: any, yes: edge(y), no: edge(n) });
    super::super::fold_predicated_mask_any(&mut b.m)
        && matches!(b.m.blocks[0].terminator, Terminator::If { condition, .. } if condition == p)
}

fn eq_zero(b: &mut Build, x: ValueId) -> ValueId {
    let zero = b.bits(0, Ty::U32, 0);
    cmp(b, CmpOp::Eq, false, x, zero)
}

#[test]
fn strict_uniform_accepts_wave_level_scalars_and_uniform_lane_reads() {
    let mut b = Build::new(Width::W64);
    let varying = local_id(&mut b);
    let sgpr = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let first = b.add(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, Args::new(&[varying])));
    let lsb = b.add(0, Ty::U32, Op::Mask(MaskOp::FindLsb, Args::new(&[EXEC])));
    let c = cmp(&mut b, CmpOp::Lt, false, varying, sgpr);
    let ballot = ballot(&mut b, 0, c);
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[ballot])));
    let at_sgpr = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[varying, sgpr])));
    let at_lsb = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[varying, lsb])));
    let at_own = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[sgpr, varying])));
    let at_first = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[varying, first])));
    let uniform = |v: ValueId| super::super::strict_uniform(&b.m, v, &mut FxMap::default());
    let cases = [
        (first, "ReadFirst"),
        (lsb, "FindLsb"),
        (any, "Any"),
        (at_sgpr, "Read at an SGPR"),
        (at_lsb, "Read at FindLsb"),
        (at_first, "Read at ReadFirst"),
    ];
    for (v, what) in cases {
        assert!(uniform(v), "{what} of a varying source is wave-uniform");
    }
    assert!(!uniform(at_own), "Read at a lane-varying index varies");
    assert!(!uniform(varying), "LocalId varies");
    assert!(!uniform(c), "a compare of a varying value varies");
}

#[test]
fn predicated_mask_any_folds_on_wave_level_uniform_conditions() {
    assert!(predicated_any_folds(|b| {
        let v = local_id(b);
        let first = b.add(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, Args::new(&[v])));
        eq_zero(b, first)
    }), "ReadFirst");
    assert!(predicated_any_folds(|b| {
        let lsb = b.add(0, Ty::U32, Op::Mask(MaskOp::FindLsb, Args::new(&[EXEC])));
        eq_zero(b, lsb)
    }), "FindLsb");
    assert!(predicated_any_folds(|b| {
        let v = local_id(b);
        let k = b.bits(0, Ty::U32, 3);
        let c = cmp(b, CmpOp::Lt, false, v, k);
        let m = ballot(b, 0, c);
        b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[m])))
    }), "Any");
    assert!(predicated_any_folds(|b| {
        let v = local_id(b);
        let lane = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let read = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[v, lane])));
        eq_zero(b, read)
    }), "Read at a uniform lane");
    assert!(!predicated_any_folds(|b| {
        let v = local_id(b);
        let lane = local_id(b);
        let read = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[v, lane])));
        eq_zero(b, read)
    }), "Read at a lane-varying index stays");
}

#[test]
fn compare_of_constant_armed_select_folds_to_its_condition() {
    let mut b = Build::new(Width::W32);
    let c = unknown_bool(&mut b, 0, 0);
    let (k7, k9) = (b.bits(0, Ty::U32, 7), b.bits(0, Ty::U32, 9));
    let s = b.add(0, Ty::U32, Op::Select { condition: c, yes: k7, no: k9 });
    let same = b.add(0, Ty::U32, Op::Select { condition: c, yes: k9, no: k9 });
    let eq = cmp(&mut b, CmpOp::Eq, false, s, k7);
    let ne = cmp(&mut b, CmpOp::Neq, false, k7, s);
    let never = cmp(&mut b, CmpOp::Eq, false, same, k7);
    let (x, y) = (b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1))), b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2))));
    let read = b.add(0, Ty::U32, Op::Select { condition: eq, yes: x, no: y });
    let tree = super::super::Tree::of(&b.m);
    assert!(super::super::run(&mut b.m, &tree).unwrap());
    assert_eq!(b.op(read), &Op::Select { condition: c, yes: x, no: y }, "Select(c, k, _) == k is c");
    assert!(matches!(b.op(ne), Op::Select { condition, .. } if *condition == c), "k != Select(c, k, _) is !c");
    assert_eq!(b.op(never), &Op::Bits(0), "no arm equals k");
}

#[test]
fn lane_bit_select_arms_collapse_under_implied_masks() {
    let mut b = Build::new(Width::W32);
    let v = local_id(&mut b);
    let (k1, k2) = (b.bits(0, Ty::U32, 1), b.bits(0, Ty::U32, 2));
    let (c1, c2) = (cmp(&mut b, CmpOp::Gt, false, v, k1), cmp(&mut b, CmpOp::Gt, false, v, k2));
    let wide = ballot(&mut b, 0, c1);
    let other = ballot(&mut b, 0, c2);
    let narrow = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[wide, other])));
    let lb_wide = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[wide])));
    let lb_narrow = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[narrow])));
    let [p, q, r, s] = [3, 4, 5, 6].map(|i| b.add(0, Ty::U32, Op::Input(Input::UserSgpr(i))));
    let inner = b.add(0, Ty::U32, Op::Select { condition: lb_wide, yes: p, no: q });
    let outer = b.add(0, Ty::U32, Op::Select { condition: lb_narrow, yes: inner, no: r });
    let inner_no = b.add(0, Ty::U32, Op::Select { condition: lb_narrow, yes: p, no: q });
    let outer_no = b.add(0, Ty::U32, Op::Select { condition: lb_wide, yes: s, no: inner_no });
    let kept = b.add(0, Ty::U32, Op::Select { condition: lb_wide, yes: inner_no, no: r });
    let tree = super::super::Tree::of(&b.m);
    assert!(super::super::run(&mut b.m, &tree).unwrap());
    assert_eq!(b.op(outer), &Op::Select { condition: lb_narrow, yes: p, no: r }, "narrow ⊆ wide: the yes arm takes the inner yes");
    assert_eq!(b.op(outer_no), &Op::Select { condition: lb_wide, yes: s, no: q }, "narrow ⊆ wide: outside wide the inner takes no");
    assert_eq!(b.op(kept), &Op::Select { condition: lb_wide, yes: inner_no, no: r }, "wide ⊄ narrow: the arm stays");
}

#[test]
fn walk_budget_verdict_is_root_only_and_never_poisons_extra_covered_ancestors() {
    let mut b = Build::new(Width::W64);
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = local_id(&mut b);
    let k0 = b.bits(0, Ty::U32, 0);
    let k1 = b.bits(0, Ty::U32, 1);
    let cmp_x = cmp(&mut b, CmpOp::Eq, false, id, k0);
    let cmp_other = cmp(&mut b, CmpOp::Eq, false, id, k1);
    let m_x = ballot(&mut b, 0, cmp_x);
    let m_other = ballot(&mut b, 0, cmp_other);
    let c_other = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m_other])));
    let s_anc_direct = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let s_anc_covered = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    let guarded = b.add(0, Ty::U32, Op::Select { condition: c_other, yes: k0, no: s_anc_covered });
    let s_mid = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[s_anc_direct, guarded])));
    let mut cur = s_mid;
    let mut chain = Vec::new();
    for _ in 0..super::super::READER_BUDGET + 4 {
        cur = b.add(0, Ty::U32, Op::Select { condition: c_other, yes: cur, no: k0 });
        chain.push(cur);
    }
    export_u32(&mut b, 0, effect, cur, m_x);
    let users = super::super::Users::of(&b.m);
    let place = super::super::Placement::of(&b.m);
    let masks = super::super::SelectMasks::of(&b.m);
    let mut w = super::super::Within::new(&b.m, &users, &place, &masks);
    assert!(!super::super::readers_within(&mut w, s_mid, m_x), "chain past READER_BUDGET stops with Budget");
    assert_eq!(w.verdicts.get(&(s_mid, m_x)), Some(&super::super::Verdict::Budget));
    for &node in &chain {
        assert_eq!(w.verdicts.get(&(node, m_x)), None, "Budget must be root-only");
    }
    assert!(!super::super::readers_within(&mut w, s_anc_direct, m_x));
    assert_eq!(w.verdicts.get(&(s_anc_direct, m_x)), Some(&super::super::Verdict::Budget));
    assert_eq!(w.verdicts.get(&(s_mid, m_x)), Some(&super::super::Verdict::Budget), "never escalated to Refused");
    assert!(
        super::super::readers_within(&mut w, s_anc_covered, m_x),
        "non-empty extra m_other must still prove through a Budget node"
    );
}

#[test]
fn strict_uniform_class_sibling_order_independent_for_select_and_immune() {
    use super::super::{BufferWrites, StrictUni, StrictUniformScratch, strict_uniform_class};
    for precache_select in [false, true] {
        for select_first in [false, true] {
            let mut b = Build::new(Width::W64);
            let id = local_id(&mut b);
            let (k0, k1) = (b.bits(0, Ty::U32, 0), b.bits(0, Ty::U32, 1));
            let c_var = cmp(&mut b, CmpOp::Eq, false, id, k0);
            let sel = b.add(0, Ty::U32, Op::Select { condition: c_var, yes: k0, no: k1 });
            let args = if select_first { [sel, id] } else { [id, sel] };
            let add = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&args)));
            let mut scratch = StrictUniformScratch::default();
            if precache_select {
                assert_eq!(
                    strict_uniform_class(&b.m, sel, &BufferWrites::default(), &mut scratch),
                    StrictUni::VaryingSelectDependent,
                    "precache_select={precache_select} select_first={select_first}"
                );
            }
            assert_eq!(
                strict_uniform_class(&b.m, add, &BufferWrites::default(), &mut scratch),
                StrictUni::VaryingSelectImmune,
                "precache_select={precache_select} select_first={select_first}"
            );
            assert_eq!(
                strict_uniform_class(&b.m, add, &BufferWrites::default(), &mut scratch),
                StrictUni::VaryingSelectImmune,
                "cached repeat precache_select={precache_select} select_first={select_first}"
            );
        }
    }
}

#[test]
fn strict_uniform_class_direct_and_behind_select_diamond_is_select_immune() {
    use super::super::{BufferWrites, StrictUni, StrictUniformScratch, strict_uniform_class};
    for two_hop in [false, true] {
        for select_first in [false, true] {
            let mut b = Build::new(Width::W64);
            let id = local_id(&mut b);
            let c_uni = unknown_bool(&mut b, 0, 0);
            let (k0, k1) = (b.bits(0, Ty::U32, 0), b.bits(0, Ty::U32, 1));
            let sel = b.add(0, Ty::U32, Op::Select { condition: c_uni, yes: id, no: k0 });
            let direct = if two_hop { b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k1]))) } else { id };
            let args = if select_first { [sel, direct] } else { [direct, sel] };
            let add = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&args)));
            let mut scratch = StrictUniformScratch::default();
            assert_eq!(
                strict_uniform_class(&b.m, add, &BufferWrites::default(), &mut scratch),
                StrictUni::VaryingSelectImmune,
                "two_hop={two_hop} select_first={select_first}"
            );
            assert_eq!(
                strict_uniform_class(&b.m, add, &BufferWrites::default(), &mut scratch),
                StrictUni::VaryingSelectImmune,
                "cached repeat two_hop={two_hop} select_first={select_first}"
            );
            assert_eq!(
                strict_uniform_class(&b.m, sel, &BufferWrites::default(), &mut scratch),
                StrictUni::VaryingSelectDependent,
                "select remains select-dependent two_hop={two_hop} select_first={select_first}"
            );
        }
    }
}

#[test]
fn strict_uniform_class_nested_select_does_not_poison_intermediate_node() {
    use super::super::{BufferWrites, StrictUni, StrictUniformScratch, strict_uniform_class};
    for precache_inner in [false, true] {
        for select_first in [false, true] {
            let mut b = Build::new(Width::W64);
            let id_inner = local_id(&mut b);
            let id_outer = local_id(&mut b);
            let c_uni = unknown_bool(&mut b, 0, 0);
            let (k0, k1) = (b.bits(0, Ty::U32, 0), b.bits(0, Ty::U32, 1));
            let c_var = cmp(&mut b, CmpOp::Eq, false, id_inner, k0);
            let inner_sel = b.add(0, Ty::U32, Op::Select { condition: c_var, yes: k0, no: k1 });
            let args = if select_first { [inner_sel, id_outer] } else { [id_outer, inner_sel] };
            let mid = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&args)));
            let outer_sel = b.add(0, Ty::U32, Op::Select { condition: c_uni, yes: mid, no: k0 });
            let mut scratch = StrictUniformScratch::default();
            if precache_inner {
                assert_eq!(
                    strict_uniform_class(&b.m, inner_sel, &BufferWrites::default(), &mut scratch),
                    StrictUni::VaryingSelectDependent,
                    "precache_inner={precache_inner} select_first={select_first}"
                );
            }
            assert_eq!(
                strict_uniform_class(&b.m, outer_sel, &BufferWrites::default(), &mut scratch),
                StrictUni::VaryingSelectDependent,
                "precache_inner={precache_inner} select_first={select_first}"
            );
            assert_eq!(
                strict_uniform_class(&b.m, mid, &BufferWrites::default(), &mut scratch),
                StrictUni::VaryingSelectImmune,
                "mid must not be poisoned by outer_sel precache_inner={precache_inner} select_first={select_first}"
            );
            assert_eq!(
                strict_uniform_class(&b.m, mid, &BufferWrites::default(), &mut scratch),
                StrictUni::VaryingSelectImmune,
                "cached mid repeat precache_inner={precache_inner} select_first={select_first}"
            );
        }
    }
}


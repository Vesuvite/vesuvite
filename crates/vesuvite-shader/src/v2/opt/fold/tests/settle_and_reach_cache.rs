use super::*;

#[test]
fn uniform_cache_matches_fresh_wave_uniform_across_cycles_and_cone_fallback() {
    let mut b = Build::new(Width::W64);
    let u0 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k1 = b.bits(0, Ty::U32, 1);
    let var = local_id(&mut b);
    let u_sum = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[u0, k1])));
    let v_sum = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[u0, var])));
    let first = b.add(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, Args::new(&[var])));
    let c_u = cmp(&mut b, CmpOp::Eq, false, u_sum, k1);
    let c_v = cmp(&mut b, CmpOp::Eq, false, v_sum, k1);
    let m_u = ballot(&mut b, 0, c_u);
    let m_v = ballot(&mut b, 0, c_v);
    let lb_u = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m_u])));
    let lb_v = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m_v])));
    let head = b.block();
    let exit = b.block();
    b.term(0, Terminator::Jump(edge(head)));
    let phi_u = b.add(head, Ty::U32, Op::Phi(vec![]));
    let phi_v = b.add(head, Ty::U32, Op::Phi(vec![]));
    let next_u = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[phi_u, first])));
    let next_v = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[phi_v, var])));
    b.term(head, Terminator::If { condition: lb_u, yes: edge(head), no: edge(exit) });
    b.m.values[phi_u.index()].op = Op::Phi(vec![(from(0, 0), u_sum), (from(head, 0), next_u)]);
    b.m.values[phi_v.index()].op = Op::Phi(vec![(from(0, 0), u_sum), (from(head, 0), next_v)]);
    let _sel_v = b.add(exit, Ty::U32, Op::Select { condition: lb_v, yes: phi_u, no: u0 });
    let fresh = super::super::WaveUniform::of(&b.m);
    let mut cache = super::super::UniformCache::default();
    for pass in 0..2 {
        for i in 0..b.m.values.len() {
            let v = ValueId(i as u32);
            assert_eq!(cache.uniform(&b.m, v), fresh.uniform(v), "pass={pass} v={v:?}");
        }
    }
    assert!(cache.full.is_none(), "small cones stay demand-driven");
    b.m.values[v_sum.index()].op = Op::Bits(0);
    cache.clear();
    let fresh2 = super::super::WaveUniform::of(&b.m);
    for i in 0..b.m.values.len() {
        let v = ValueId(i as u32);
        assert_eq!(cache.uniform(&b.m, v), fresh2.uniform(v), "after clear v={v:?}");
    }
    let mut cur = u0;
    for _ in 0..super::super::UNIFORM_CONE + 16 {
        cur = b.add(exit, Ty::U32, Op::Int(IntOp::Add, Args::new(&[cur, k1])));
    }
    cache.clear();
    let fresh3 = super::super::WaveUniform::of(&b.m);
    assert_eq!(cache.uniform(&b.m, cur), fresh3.uniform(cur));
    assert!(cache.uniform(&b.m, cur));
    assert!(cache.full.is_some(), "cone past UNIFORM_CONE falls back to WaveUniform::of");
}

#[test]
fn rule4_settled_persists_for_unrelated_selects_and_unsettles_elided_no_cone() {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = local_id(&mut b);
    let k0 = b.bits(0, Ty::U32, 0);
    let k1 = b.bits(0, Ty::U32, 1);
    let k2 = b.bits(0, Ty::U32, 2);
    let c0 = cmp(&mut b, CmpOp::Eq, false, id, k0);
    let c1 = cmp(&mut b, CmpOp::Eq, false, id, k1);
    let c2 = cmp(&mut b, CmpOp::Eq, false, id, k2);
    let m0 = ballot(&mut b, 0, c0);
    let m1 = ballot(&mut b, 0, c1);
    let m2 = ballot(&mut b, 0, c2);
    let bit0 = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m0])));
    let u0 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let loop_cond = cmp(&mut b, CmpOp::Eq, false, u0, k0);
    let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let n = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    let store_u32 = |b: &mut Build, blk: usize, after: ValueId, val: ValueId, lanes: ValueId| {
        let st = MemAccess { data: Args::new(&[val]), ..access(MemOp::Store, MemSpace::Global, after, lanes) };
        b.add(blk, Ty::Effect, Op::Mem(Box::new(st)))
    };
    let s_unrelated = b.add(0, Ty::U32, Op::Select { condition: bit0, yes: y, no: n });
    let e1 = store_u32(&mut b, 0, e0, s_unrelated, EXEC);
    let head = b.block();
    let exit = b.block();
    b.term(0, Terminator::Jump(edge(head)));
    let eh = b.add(head, Ty::Effect, Op::Phi(vec![(from(0, 0), e1)]));
    let m1_cyc = b.add(head, Ty::Mask, Op::Phi(vec![(from(0, 0), m1)]));
    let m1_next = b.add(head, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[m1_cyc, m2])));
    let bit1_cyc = b.add(head, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m1_cyc])));
    let s_inner = b.add(head, Ty::U32, Op::Select { condition: bit0, yes: y, no: n });
    let s_outer = b.add(head, Ty::U32, Op::Select { condition: bit1_cyc, yes: y, no: s_inner });
    let e2 = store_u32(&mut b, head, eh, s_outer, m1_cyc);
    let e3 = store_u32(&mut b, head, e2, s_inner, m0);
    b.term(head, Terminator::If { condition: loop_cond, yes: edge(head), no: edge(exit) });
    b.m.values[eh.index()].op = Op::Phi(vec![(from(0, 0), e1), (from(head, 0), e3)]);
    b.m.values[m1_cyc.index()].op = Op::Phi(vec![(from(0, 0), m1), (from(head, 0), m1_next)]);
    b.add(exit, Ty::Effect, Op::Phi(vec![(from(head, 1), e3)]));
    let tree = super::super::super::Tree::of(&b.m);
    let mut state = super::super::SettleState::new();
    let r1 = super::super::elide_masked_selects_tracked(&mut b.m, &tree, &mut state);
    assert!(r1.rewrote);
    assert!(matches!(b.op(s_outer), Op::Select { yes, no, .. } if yes == no), "s_outer elides in pass 1");
    assert!(matches!(b.op(s_inner), Op::Select { yes, no, .. } if yes != no), "s_inner blocked by cyclic s_outer in pass 1");
    assert_eq!(state.rule4_settled[s_unrelated.index()], 1, "unrelated select remains settled");
    assert_eq!(state.rule4_settled[s_inner.index()], 0, "elided s_outer unsettles its no-arm cone");
    let _ = super::super::local_with_state(&mut b.m, &tree, &mut state);
    assert_eq!(state.rule4_settled[s_unrelated.index()], 1, "trivial select fold keeps unrelated select settled");
    assert_eq!(state.rule4_settled[s_inner.index()], 0);
    let dce_res = super::super::super::dce::run_tracked(&mut b.m, &tree, &mut state).expect("dce");
    assert!(dce_res.compacted && dce_res.dirty.is_empty());
    assert_eq!(state.rule4_settled_count, 1, "pure compaction remaps unrelated settled select");
    let r2 = super::super::elide_masked_selects_tracked(&mut b.m, &tree, &mut state);
    assert!(r2.rewrote, "s_inner elides in pass 2 after s_outer is folded and swept");
    b.m.verify().expect("ir verify");
}

#[test]
fn wide_test_memoization_matches_exact_closure_across_chains_diamonds_and_boundary() {
    let mut b = Build::new(Width::W32);
    let root = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k1 = b.bits(0, Ty::U32, 1);
    // Overlapping diamond whose shared tail has 150 nodes: naive upper-bound sum exceeds 256, exact union is 153.
    let left = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[root, k1])));
    let right = b.add(0, Ty::U32, Op::Int(IntOp::Xor, Args::new(&[root, k1])));
    let mut tail = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[left, right])));
    let mut tail_nodes = vec![tail];
    for _ in 1..150 {
        tail = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[tail, k1])));
        tail_nodes.push(tail);
    }
    // Long chain crossing READER_BUDGET = 256: node 0 has 257 nodes (wide), node 1 has 256 nodes (narrow).
    let chain_root = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let mut chain = vec![chain_root];
    let mut cur = chain_root;
    for _ in 0..super::super::READER_BUDGET {
        cur = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[cur, k1])));
        chain.push(cur);
    }
    let users = super::super::super::Users::of(&b.m);
    let (_, u_kind) = super::super::must_fail_and_kinds(&b.m, &users, &super::super::BranchReads::default());
    let exact = |v: ValueId| -> bool {
        let mut fresh = super::super::Wide::new(b.m.values.len());
        fresh.test(&b.m, &users, &u_kind, v)
    };
    let mut rev_wide = super::super::Wide::new(b.m.values.len());
    for &v in tail_nodes.iter().rev() {
        assert!(!rev_wide.test(&b.m, &users, &u_kind, v));
    }
    assert!(!rev_wide.test(&b.m, &users, &u_kind, left));
    assert!(!rev_wide.test(&b.m, &users, &u_kind, right));
    assert!(!rev_wide.test(&b.m, &users, &u_kind, root), "diamond overlap must resolve to exact 153 <= 256");
    for &v in chain.iter().rev() {
        assert_eq!(rev_wide.test(&b.m, &users, &u_kind, v), exact(v), "reverse chain parity at {v:?}");
    }
    assert!(rev_wide.test(&b.m, &users, &u_kind, chain[0]), "257 reachable nodes is wide");
    assert!(!rev_wide.test(&b.m, &users, &u_kind, chain[1]), "256 reachable nodes is narrow");
    let mut fwd_wide = super::super::Wide::new(b.m.values.len());
    for &v in &chain {
        assert_eq!(fwd_wide.test(&b.m, &users, &u_kind, v), exact(v), "forward chain parity at {v:?}");
    }
}

#[test]
fn local_fold_sparse_worklist_handles_multihop_aliases_and_loop_back_edges() {
    for warm_users in [false, true] {
        let mut b = Build::new(Width::W32);
        let c = unknown_bool(&mut b, 0, 0);
        let x = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
        let k0 = b.bits(0, Ty::U32, 0);
        let k3 = b.bits(0, Ty::U32, 3);
        let k4 = b.bits(0, Ty::U32, 4);
        let k9 = b.bits(0, Ty::U32, 9);
        // Loop header before body so back-edge value has higher id and forces round >= 1 worklist wakeup.
        let head = b.block();
        let exit = b.block();
        b.term(0, Terminator::Jump(edge(head)));
        let phi = b.add(head, Ty::U32, Op::Phi(vec![]));
        let alias = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[phi, k0])));
        let w = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[k3, k4])));
        let sel = b.add(head, Ty::U32, Op::Select { condition: c, yes: w, no: k9 });
        let cmp_eq = b.add(head, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[sel, w])));
        let picked = b.add(head, Ty::U32, Op::Select { condition: cmp_eq, yes: x, no: y });
        let inner_sel = b.add(head, Ty::U32, Op::Select { condition: c, yes: x, no: y });
        let outer_sel = b.add(head, Ty::U32, Op::Select { condition: c, yes: inner_sel, no: x });
        let back = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[x, k0])));
        b.term(head, Terminator::If { condition: c, yes: edge(head), no: edge(exit) });
        b.m.values[phi.index()].op = Op::Phi(vec![(from(0, 0), x), (from(head, 0), back)]);
        let out = b.add(exit, Ty::U32, Op::Int(IntOp::Add, Args::new(&[alias, k0])));
        let use_both = b.add(exit, Ty::U32, Op::Int(IntOp::Add, Args::new(&[out, outer_sel])));
        let tree = super::super::super::Tree::of(&b.m);
        let mut state = super::super::SettleState::new();
        if warm_users {
            let _ = state.get_users(&b.m);
        }
        let (dirty, _) = super::super::local_with_state(&mut b.m, &tree, &mut state);
        assert!(!dirty.is_empty(), "warm_users={warm_users}");
        assert_eq!(b.op(picked), &Op::Select { condition: c, yes: x, no: y }, "warm_users={warm_users}");
        assert_eq!(b.op(use_both), &Op::Int(IntOp::Add, Args::new(&[x, x])), "warm_users={warm_users}");
        b.m.verify().expect("ir verify");
    }
}

#[test]
fn cfg_reach_lazy_dag_matches_exact_reachability_past_dense_cap() {
    let mut b = Build::new(Width::W32);
    let cond = unknown_bool(&mut b, 0, 0);
    // Build > MAX_CFG_REACH_DENSE_SCCS blocks with a diamond split and a loop SCC.
    let n_extra = super::super::MAX_CFG_REACH_DENSE_SCCS + 16;
    let mut prev = 0usize;
    let mut blocks = vec![0usize];
    for _ in 0..n_extra {
        let next = b.block();
        blocks.push(next);
        b.m.blocks[prev].terminator = Terminator::Jump(edge(next));
        prev = next;
    }
    let split = blocks[10];
    let left = blocks[11];
    let right = b.block();
    let join = blocks[12];
    b.term(split, Terminator::If { condition: cond, yes: edge(left), no: edge(right) });
    b.term(right, Terminator::Jump(edge(join)));
    let loop_h = blocks[50];
    let loop_b = blocks[51];
    let loop_exit = blocks[52];
    b.term(loop_b, Terminator::If { condition: cond, yes: edge(loop_h), no: edge(loop_exit) });
    let cr = super::super::CfgReach::of(&b.m).expect("large CFG uses lazy condensed DAG");
    assert!(cr.bits.is_empty(), "past dense SCC cap uses lazy DAG rows");
    for (a, c, want) in [
        (0, prev, true),
        (prev, 0, false),
        (split, join, true),
        (left, right, false),
        (right, left, false),
        (loop_b, loop_h, true),
        (loop_h, loop_exit, true),
        (loop_exit, loop_h, false),
    ] {
        assert_eq!(cr.reaches(a, c), want, "forward reaches({a}, {c})");
    }
}

#[test]
fn rule4_all_within_failed_caches_shared_wide_failure_and_multi_ballot_grouping() {
    let mut b = Build::new(Width::W64);
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = local_id(&mut b);
    let k0 = b.bits(0, Ty::U32, 0);
    let k1 = b.bits(0, Ty::U32, 1);
    let k2 = b.bits(0, Ty::U32, 2);
    let cx = cmp(&mut b, CmpOp::Eq, false, id, k0);
    let cz = cmp(&mut b, CmpOp::Eq, false, id, k2);
    let m1 = ballot(&mut b, 0, cx);
    let m2 = ballot(&mut b, 0, cx);
    let m3 = ballot(&mut b, 0, cz);
    let bit1 = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m1])));
    let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let n = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    // Two wide selects sharing one wide chain ending in a non-m1 ballot store (must fail all_within and cache).
    let s1 = b.add(0, Ty::U32, Op::Select { condition: bit1, yes: y, no: n });
    let s2 = b.add(0, Ty::U32, Op::Select { condition: bit1, yes: y, no: n });
    let mut cur = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[s1, s2])));
    for _ in 0..=super::super::READER_BUDGET {
        cur = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[cur, k1])));
    }
    let st1 = MemAccess { data: Args::new(&[cur]), ..access(MemOp::Store, MemSpace::Global, effect, m3) };
    let e1 = b.add(0, Ty::Effect, Op::Mem(Box::new(st1)));
    // Multi-ballot select on `cx` read under `m2` (second ballot of same BoolKey) must elide.
    let s_multi = b.add(0, Ty::U32, Op::Select { condition: cx, yes: y, no: n });
    let st2 = MemAccess { data: Args::new(&[s_multi]), ..access(MemOp::Store, MemSpace::Global, e1, m2) };
    b.add(0, Ty::Effect, Op::Mem(Box::new(st2)));

    let users = super::super::super::Users::of(&b.m);
    let place = super::super::super::Placement::of(&b.m);
    let masks = super::super::SelectMasks::of(&b.m);
    let mut w = super::super::Within::new(&b.m, &users, &place, &masks);
    let before_s2 = w.wide_steps;
    assert!(!super::super::readers_within(&mut w, s2, m1));
    let used_s2 = before_s2 - w.wide_steps;
    assert!(used_s2 > super::super::READER_BUDGET, "first wide failure walks full chain");
    let before_s1 = w.wide_steps;
    assert!(!super::super::readers_within(&mut w, s1, m1));
    assert!(before_s1 - w.wide_steps <= 2, "second wide select hits cached ALL_WITHIN_FAILED at shared join");

    let tree = super::super::super::Tree::of(&b.m);
    let mut state = super::super::SettleState::new();
    let res = super::super::elide_masked_selects_tracked(&mut b.m, &tree, &mut state);
    assert!(res.rewrote, "multi-ballot select elides via grouped BoolKey");
    assert!(matches!(b.op(s_multi), Op::Select { yes, no, .. } if yes == no));
    assert!(matches!(b.op(s1), Op::Select { yes, no, .. } if yes != no));
    assert!(matches!(b.op(s2), Op::Select { yes, no, .. } if yes != no));
    assert_eq!(state.rule4_settled[s1.index()], 1);
    assert_eq!(state.rule4_settled[s2.index()], 1);
    b.m.verify().expect("ir verify");
}

#[test]
fn rule4_settled_persists_across_dirty_loads_and_dce_compaction() {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = local_id(&mut b);
    let k0 = b.bits(0, Ty::U32, 0);
    let cx = cmp(&mut b, CmpOp::Eq, false, id, k0);
    let mx = ballot(&mut b, 0, cx);
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[mx])));
    let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let n = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    let s_settled = b.add(0, Ty::U32, Op::Select { condition: bit, yes: y, no: n });
    let st1 = MemAccess { data: Args::new(&[s_settled]), ..access(MemOp::Store, MemSpace::Global, e0, EXEC) };
    let e1 = b.add(0, Ty::Effect, Op::Mem(Box::new(st1)));
    // A dead empty-lanes store after `e1` whose DCE splice mutates the effect chain without touching `s_settled`.
    let empty = b.bits(0, Ty::Mask, 0);
    let dead_st = MemAccess { data: Args::new(&[y]), ..access(MemOp::Store, MemSpace::Global, e1, empty) };
    let e2 = b.add(0, Ty::Effect, Op::Mem(Box::new(dead_st)));
    let live_st = MemAccess { data: Args::new(&[n]), ..access(MemOp::Store, MemSpace::Global, e2, EXEC) };
    b.add(0, Ty::Effect, Op::Mem(Box::new(live_st)));
    let tree = super::super::super::Tree::of(&b.m);
    let mut state = super::super::SettleState::new();
    let r1 = super::super::elide_masked_selects_tracked(&mut b.m, &tree, &mut state);
    assert!(!r1.rewrote);
    assert_eq!(state.rule4_settled[s_settled.index()], 1);
    let dce_res = super::super::super::dce::run_tracked(&mut b.m, &tree, &mut state).expect("dce");
    assert!(dce_res.compacted && !dce_res.dirty.is_empty());
    assert_eq!(
        state.rule4_settled_count, 1,
        "splicing a dead store must not walk Ty::Effect chains to unsettle unrelated selects"
    );
    b.m.verify().expect("ir verify");
}

#[test]
fn rule4_settled_clears_on_dirty_writes_so_select_elides_after_wide_store_drops_read() {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = local_id(&mut b);
    let k0 = b.bits(0, Ty::U32, 0);
    let cx = cmp(&mut b, CmpOp::Eq, false, id, k0);
    let mx = ballot(&mut b, 0, cx);
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[mx])));
    let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let n = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    let s = b.add(0, Ty::U32, Op::Select { condition: bit, yes: y, no: n });
    // Narrow store inside `mx` plus a wide store under `EXEC` that initially blocks Rule 4 elision.
    let narrow_st = MemAccess { data: Args::new(&[s]), ..access(MemOp::Store, MemSpace::Global, e0, mx) };
    let e1 = b.add(0, Ty::Effect, Op::Mem(Box::new(narrow_st)));
    let wide_st = MemAccess { data: Args::new(&[s]), ..access(MemOp::Store, MemSpace::Global, e1, EXEC) };
    let e2 = b.add(0, Ty::Effect, Op::Mem(Box::new(wide_st)));
    let tree = super::super::super::Tree::of(&b.m);
    let mut state = super::super::SettleState::new();
    let r1 = super::super::elide_masked_selects_tracked(&mut b.m, &tree, &mut state);
    assert!(!r1.rewrote);
    assert_eq!(state.rule4_settled[s.index()], 1, "wide store initially settles select");
    // Rewrite the wide store so it no longer reads `s`, notifying via Dirty::WRITES (matching local_fold/gvn).
    if let Op::Mem(ref mut a) = b.m.values[e2.index()].op {
        a.data = Args::new(&[y]);
    }
    state.note_dirty_with_seeds(&b.m, super::super::Dirty::WRITES, false, &[e2]);
    assert_eq!(state.rule4_settled_count, 0, "Dirty::WRITES must clear rule4_settled");
    let r2 = super::super::elide_masked_selects_tracked(&mut b.m, &tree, &mut state);
    assert!(r2.rewrote, "select must elide once wide store stops reading it");
    assert!(matches!(b.op(s), Op::Select { yes, no, .. } if yes == no));
    b.m.verify().expect("ir verify");
}

#[test]
fn elide_masked_selects_is_strictly_whole_select_with_mixed_readers() {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = local_id(&mut b);
    let k0 = b.bits(0, Ty::U32, 0);
    let cx = cmp(&mut b, CmpOp::Eq, false, id, k0);
    let mx = ballot(&mut b, 0, cx);
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[mx])));
    let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let n = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    let s = b.add(0, Ty::U32, Op::Select { condition: bit, yes: y, no: n });
    let narrow_st = MemAccess { data: Args::new(&[s]), ..access(MemOp::Store, MemSpace::Global, e0, mx) };
    let e1 = b.add(0, Ty::Effect, Op::Mem(Box::new(narrow_st)));
    let wide_st = MemAccess { data: Args::new(&[s]), ..access(MemOp::Store, MemSpace::Global, e1, EXEC) };
    let e2 = b.add(0, Ty::Effect, Op::Mem(Box::new(wide_st)));
    let tree = super::super::super::Tree::of(&b.m);
    let mut state = super::super::SettleState::new();
    let res = super::super::elide_masked_selects_tracked(&mut b.m, &tree, &mut state);
    assert!(!res.rewrote, "mixed narrow and wide readers must not trigger partial elision");
    assert!(matches!(b.op(s), Op::Select { yes, no, .. } if *yes == y && *no == n));
    assert!(matches!(b.op(e1), Op::Mem(a) if a.data.as_slice() == [s]));
    assert!(matches!(b.op(e2), Op::Mem(a) if a.data.as_slice() == [s]));
    b.m.verify().expect("ir verify");
}

#[test]
fn rule4_reaches_exec_short_circuits_wide_exec_store_without_false_rejecting_covered_extras() {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = local_id(&mut b);
    let k0 = b.bits(0, Ty::U32, 0);
    let k1 = b.bits(0, Ty::U32, 1);
    let cx = cmp(&mut b, CmpOp::Eq, false, id, k0);
    let mx = ballot(&mut b, 0, cx);
    let bit_x = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[mx])));
    let rest = b.add(0, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[EXEC, mx])));
    let bit_rest = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[rest])));
    let bit_exec = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[EXEC])));
    let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let n = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    let s_wide = b.add(0, Ty::U32, Op::Select { condition: bit_x, yes: y, no: n });
    let mut cur = s_wide;
    for _ in 0..=super::super::READER_BUDGET {
        cur = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[cur, k1])));
    }
    let e1 = b.add(0, Ty::Effect, Op::Mem(Box::new(MemAccess { data: Args::new(&[cur]), ..access(MemOp::Store, MemSpace::Global, e0, EXEC) })));
    let s_extra = b.add(0, Ty::U32, Op::Select { condition: bit_x, yes: y, no: n });
    let merged = b.add(0, Ty::U32, Op::Select { condition: bit_rest, yes: y, no: s_extra });
    let e2 = b.add(0, Ty::Effect, Op::Mem(Box::new(MemAccess { data: Args::new(&[merged]), ..access(MemOp::Store, MemSpace::Global, e1, EXEC) })));
    let s_exec = b.add(0, Ty::U32, Op::Select { condition: bit_exec, yes: y, no: n });
    b.add(0, Ty::Effect, Op::Mem(Box::new(MemAccess { data: Args::new(&[s_exec]), ..access(MemOp::Store, MemSpace::Global, e2, EXEC) })));

    let users = super::super::super::Users::of(&b.m);
    let place = super::super::super::Placement::of(&b.m);
    let masks = super::super::SelectMasks::of(&b.m);
    let mut w = super::super::Within::new(&b.m, &users, &place, &masks);
    let before = w.wide_steps;
    assert!(!super::super::readers_within(&mut w, s_wide, mx));
    assert_eq!(before - w.wide_steps, 0, "reaches_exec short-circuits wide EXEC store in O(1)");
    assert!(super::super::readers_within(&mut w, s_extra, mx), "extra cover from Select.no must still prove");
    assert!(super::super::readers_within(&mut w, s_exec, EXEC), "x == EXEC must still prove");
}


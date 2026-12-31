use super::*;
use super::super::preserve_mask::{collect_all_loop_headers, mask_sub_ext};

#[test]
fn w18_one_sided_rendezvous_elides_guarded_vgpr_select_and_preserves_unsafe_cases() {
    // Case 1: 1-sided Mask(Any(exec_inner)) RendezvousIf with 5 merge phis:
    //   (a) guarded VGPR Select(LaneBit(exec_inner), rf, hdr_vgpr)             -> MUST ELIDE
    //   (b) Extract(Select(LaneBit(sub_mask), vec, Compose([hdr_ex, ...])), 0) -> MUST ELIDE
    //   (c) unguarded SGPR/ReadFirst def rf                                    -> MUST NOT ELIDE (sunk Select)
    //   (d) Ty::Mask phi                                                       -> MUST NOT ELIDE (sunk Select)
    //   (e) Select(LaneBit(other_mask), rf, hdr_bad) where other_mask ⊈ exec   -> MUST NOT ELIDE (sunk Select)
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let u0 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let u1 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let k7 = b.value(0, Ty::U32, Op::Bits(7));
    let k11 = b.value(0, Ty::U32, Op::Bits(11));
    let k13 = b.value(0, Ty::U32, Op::Bits(13));
    let hdr_vgpr = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k7])));
    let hdr_ex = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k11])));
    let hdr_sgpr = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[u0, k13])));
    let hdr_bad = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k13])));
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, u0));
    let bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred])));
    let exec_in = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bal])));
    let other_pred = b.value(0, Ty::BOOL, cmp_lt(lid, u1));
    let other_bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[other_pred])));
    let other_mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), other_bal])));
    let cond = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[exec_in])));
    let (yes_b, merge_b) = (b.block(), b.block());
    b.branch(0, cond, yes_b, merge_b);

    b.effect_phi(yes_b);
    let rf = b.value(yes_b, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid])));
    let lb_exec = b.value(yes_b, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[exec_in])));
    let vgpr_guarded = b.value(
        yes_b,
        Ty::U32,
        Op::Select { condition: lb_exec, yes: rf, no: hdr_vgpr },
    );
    let sub_mask = b.value(yes_b, Ty::Mask, Op::Mask(MaskOp::And, args(&[exec_in, other_bal])));
    let lb_sub = b.value(yes_b, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[sub_mask])));
    let new_vec = b.value(yes_b, Ty::V(Scalar::U32, 2), Op::Compose(vec![rf, rf]));
    let old_vec = b.value(yes_b, Ty::V(Scalar::U32, 2), Op::Compose(vec![hdr_ex, k7]));
    let vec_sel = b.value(
        yes_b,
        Ty::V(Scalar::U32, 2),
        Op::Select { condition: lb_sub, yes: new_vec, no: old_vec },
    );
    let ex_guarded = b.value(yes_b, Ty::U32, Op::Extract { value: vec_sel, index: 0 });
    let lb_other = b.value(yes_b, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[other_mask])));
    let bad_vgpr = b.value(
        yes_b,
        Ty::U32,
        Op::Select { condition: lb_other, yes: rf, no: hdr_bad },
    );
    b.jump(yes_b, merge_b);

    b.effect_phi(merge_b);
    let p_vgpr = b.phi(merge_b, Ty::U32);
    let p_ex = b.phi(merge_b, Ty::U32);
    let p_sgpr = b.phi(merge_b, Ty::U32);
    let p_mask = b.phi(merge_b, Ty::Mask);
    let p_bad = b.phi(merge_b, Ty::U32);
    b.set_phi(p_vgpr, vec![(edge_id(0, 1), hdr_vgpr), (edge_id(yes_b, 0), vgpr_guarded)]);
    b.set_phi(p_ex, vec![(edge_id(0, 1), hdr_ex), (edge_id(yes_b, 0), ex_guarded)]);
    b.set_phi(p_sgpr, vec![(edge_id(0, 1), hdr_sgpr), (edge_id(yes_b, 0), rf)]);
    b.set_phi(p_mask, vec![(edge_id(0, 1), ValueId(0)), (edge_id(yes_b, 0), sub_mask)]);
    b.set_phi(p_bad, vec![(edge_id(0, 1), hdr_bad), (edge_id(yes_b, 0), bad_vgpr)]);
    let lb_m = b.value(merge_b, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[p_mask])));
    let s1 = b.value(merge_b, Ty::U32, Op::Int(IntOp::Add, args(&[p_vgpr, p_ex])));
    let s2 = b.value(merge_b, Ty::U32, Op::Int(IntOp::Add, args(&[p_sgpr, p_bad])));
    let sum = b.value(merge_b, Ty::U32, Op::Select { condition: lb_m, yes: s1, no: s2 });
    let off = b.value(merge_b, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
    b.effect(merge_b, |a| lds_store(a, off, sum));
    b.m.lds_bytes = 512;
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(yes_b))],
            no: Vec::new(),
            merge: BlockId(merge_b),
        },
        StructuredNode::Return(BlockId(merge_b)),
    ];
    b.close_effect_phis();
    b.m.verify().unwrap();

    let opts = crate::v2::contracts::V2Options { disable_opt: true, ..options(split_target()) };
    let plan = WavePlan::seal(Wave.lower(on_records(b.m), opts).unwrap());
    assert_eq!(plan.model(), WaveModel::SplitExchange);
    assert_eq!(plan.host().lowered_rendezvous.len(), 1);
    assert!(plan.host().lowered_rendezvous[0].after_yes.is_none(), "1-sided after collapse");
    let take_yes = plan.host().lowered_rendezvous[0].take_yes;
    let m = plan.module();
    let yes_arm = |phi_id: ValueId| -> ValueId {
        match &m.values[phi_id.index()].op {
            Op::Phi(arms) => arms
                .iter()
                .find_map(|&(e, a)| (e.from == BlockId(yes_b)).then_some(a))
                .expect("yes arm"),
            other => panic!("expected Phi at {phi_id:?}, got {other:?}"),
        }
    };
    let is_take_yes_select = |v: ValueId, expected_no: ValueId| {
        matches!(
            m.values[v.index()].op,
            Op::Select { condition, no, .. } if condition == take_yes && no == expected_no
        )
    };
    assert_eq!(yes_arm(p_vgpr), vgpr_guarded, "guarded VGPR Select(LaneBit(exec_inner), _, hdr) must elide");
    assert_eq!(yes_arm(p_ex), ex_guarded, "Extract of guarded vector Compose(_, hdr) must elide");
    assert!(is_take_yes_select(yes_arm(p_sgpr), hdr_sgpr), "unguarded SGPR/ReadFirst must NOT elide");
    assert!(is_take_yes_select(yes_arm(p_mask), ValueId(0)), "Ty::Mask phi must NOT elide");
    assert!(is_take_yes_select(yes_arm(p_bad), hdr_bad), "unrelated LaneBit(other_mask) must NOT elide");
    assert!(plan.host().verify().is_ok());
    encode_and_validate(&plan, "w18_elision_positive_and_negative");

    // Case 2 (Negative soundness): outer 1-sided Mask(Any(exec_outer)) enclosing an inner 2-sided
    // RendezvousIf whose after_yes zero-phi feeds the outer merge phi with a non-zero hdr_val.
    // Must NOT elide the outer merge Select because visitor waves observe 0 from inner after_yes!
    let mut b2 = Build::cs(Width::W64, [128, 1, 1]);
    let lid = b2.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let wave = b2.value(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
    let u0 = b2.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let u1 = b2.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let two = b2.value(0, Ty::U32, Op::Bits(2));
    let k9 = b2.value(0, Ty::U32, Op::Bits(9));
    let hdr_val = b2.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k9])));
    let pred = b2.value(0, Ty::BOOL, cmp_lt(lid, u0));
    let bal = b2.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred])));
    let exec_out = b2.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bal])));
    let outer_cond = b2.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[exec_out])));
    let (outer_yes, inner_yes, inner_no, inner_merge, outer_merge) =
        (b2.block(), b2.block(), b2.block(), b2.block(), b2.block());
    b2.branch(0, outer_cond, outer_yes, outer_merge);

    b2.effect_phi(outer_yes);
    let lb_out = b2.value(outer_yes, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[exec_out])));
    let inner_cond = b2.value(outer_yes, Ty::BOOL, cmp_eq(wave, u1));
    b2.branch(outer_yes, inner_cond, inner_yes, inner_no);

    b2.effect_phi(inner_yes);
    let rf_y = b2.value(inner_yes, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid])));
    let sel_y = b2.value(inner_yes, Ty::U32, Op::Select { condition: lb_out, yes: rf_y, no: hdr_val });
    b2.jump(inner_yes, inner_merge);

    b2.effect_phi(inner_no);
    let k40 = b2.value(inner_no, Ty::U32, Op::Bits(40));
    let rl_n = b2.value(inner_no, Ty::U32, Op::Lane(LaneOp::Read, args(&[lid, k40])));
    let sel_n = b2.value(inner_no, Ty::U32, Op::Select { condition: lb_out, yes: rl_n, no: hdr_val });
    b2.jump(inner_no, inner_merge);

    b2.effect_phi(inner_merge);
    let inner_phi = b2.phi(inner_merge, Ty::U32);
    b2.set_phi(inner_phi, vec![(edge_id(inner_yes, 0), sel_y), (edge_id(inner_no, 0), sel_n)]);
    b2.jump(inner_merge, outer_merge);

    b2.effect_phi(outer_merge);
    let outer_phi = b2.phi(outer_merge, Ty::U32);
    b2.set_phi(outer_phi, vec![(edge_id(0, 1), hdr_val), (edge_id(inner_merge, 0), inner_phi)]);
    let off = b2.value(outer_merge, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
    b2.effect(outer_merge, |a| lds_store(a, off, outer_phi));
    b2.m.lds_bytes = 512;
    b2.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![
                StructuredNode::If {
                    header: BlockId(outer_yes),
                    yes: vec![StructuredNode::Block(BlockId(inner_yes))],
                    no: vec![StructuredNode::Block(BlockId(inner_no))],
                    merge: BlockId(inner_merge),
                },
                StructuredNode::Block(BlockId(inner_merge)),
            ],
            no: Vec::new(),
            merge: BlockId(outer_merge),
        },
        StructuredNode::Return(BlockId(outer_merge)),
    ];
    b2.close_effect_phis();
    b2.m.verify().unwrap();

    let opts2 = crate::v2::contracts::V2Options { disable_opt: true, ..options(split_target()) };
    let plan2 = WavePlan::seal(Wave.lower(on_records(b2.m), opts2).unwrap());
    assert_eq!(plan2.host().lowered_rendezvous.len(), 2);
    assert!(plan2.host().lowered_rendezvous[0].after_yes.is_none(), "outer collapses to 1-sided");
    assert!(plan2.host().lowered_rendezvous[1].after_yes.is_some(), "inner stays 2-sided");
    let outer_take_yes = plan2.host().lowered_rendezvous[0].take_yes;
    let m2 = plan2.module();
    let outer_arm = match &m2.values[outer_phi.index()].op {
        Op::Phi(arms) => arms
            .iter()
            .find_map(|&(e, a)| (e.from == BlockId(inner_merge)).then_some(a))
            .expect("inner_merge arm"),
        other => panic!("expected Phi at outer_phi, got {other:?}"),
    };
    assert!(
        matches!(
            m2.values[outer_arm.index()].op,
            Op::Select { condition, no, .. } if condition == outer_take_yes && no == hdr_val
        ),
        "outer merge phi reading inner 2-sided zero-phi MUST NOT elide Select(outer_take_yes, _, hdr_val)"
    );
    assert!(plan2.host().verify().is_ok());
    encode_and_validate(&plan2, "w18_nested_two_sided_zero_phi_blocks_elision");
}

#[test]
fn w18_collapsed_empty_arm_inside_rendezvous_loop_does_not_escape() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let (head, body, brk, if_hdr, if_yes, if_empty, if_merge, cont, loop_merge) = (
        b.block(),
        b.block(),
        b.block(),
        b.block(),
        b.block(),
        b.block(),
        b.block(),
        b.block(),
        b.block(),
    );
    b.jump(0, head);

    b.effect_phi(head);
    let acc = b.phi(head, Ty::U32);
    b.jump(head, body);

    b.effect_phi(body);
    let pred_brk = b.value(body, Ty::BOOL, cmp_lt(acc, user));
    let bal_brk = b.value(body, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred_brk])));
    let cond_brk = b.value(body, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[bal_brk])));
    b.branch(body, cond_brk, brk, if_hdr);

    b.effect_phi(brk);
    b.m.blocks[brk].terminator = Terminator::Break(Edge { to: BlockId(loop_merge), exec: ExecMask(ValueId(0)) });

    b.effect_phi(if_hdr);
    let pred_if = b.value(if_hdr, Ty::BOOL, cmp_lt(lid, acc));
    let bal_if = b.value(if_hdr, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred_if])));
    let inner_mask = b.value(if_hdr, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bal_if])));
    let cond_if = b.value(if_hdr, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[inner_mask])));
    b.branch(if_hdr, cond_if, if_yes, if_empty);

    b.effect_phi(if_yes);
    b.m.blocks[if_yes].exec = ExecMask(inner_mask);
    let rf = b.value(if_yes, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid])));
    b.jump(if_yes, if_merge);

    // Empty jump-only arm whose block exec references `inner_mask` defined in `if_hdr`.
    b.effect_phi(if_empty);
    b.m.blocks[if_empty].exec = ExecMask(inner_mask);
    b.jump(if_empty, if_merge);

    b.effect_phi(if_merge);
    let merged = b.phi(if_merge, Ty::U32);
    b.set_phi(merged, vec![(edge_id(if_yes, 0), rf), (edge_id(if_empty, 0), acc)]);
    b.jump(if_merge, cont);

    b.effect_phi(cont);
    let next = b.value(cont, Ty::U32, Op::Int(IntOp::Add, args(&[merged, k1])));
    b.m.blocks[cont].terminator = Terminator::Continue(Edge { to: BlockId(head), exec: ExecMask(ValueId(0)) });
    b.set_phi(acc, vec![(edge_id(0, 0), lid), (edge_id(cont, 0), next)]);

    b.effect_phi(loop_merge);
    let out_v = b.phi(loop_merge, Ty::U32);
    b.set_phi(out_v, vec![(edge_id(brk, 0), acc)]);
    let addr = b.value(loop_merge, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k2])));
    b.effect(loop_merge, |a| lds_store(a, addr, out_v));
    b.m.lds_bytes = 512;
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![
                StructuredNode::If {
                    header: BlockId(body),
                    yes: vec![StructuredNode::Break(BlockId(brk))],
                    no: Vec::new(),
                    merge: BlockId(if_hdr),
                },
                StructuredNode::If {
                    header: BlockId(if_hdr),
                    yes: vec![StructuredNode::Block(BlockId(if_yes))],
                    no: vec![StructuredNode::Block(BlockId(if_empty))],
                    merge: BlockId(if_merge),
                },
                StructuredNode::Block(BlockId(if_merge)),
                StructuredNode::Continue(BlockId(cont)),
            ],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(loop_merge),
        },
        StructuredNode::Return(BlockId(loop_merge)),
    ];
    b.close_effect_phis();
    b.m.verify().unwrap();

    let opts = crate::v2::contracts::V2Options { disable_opt: true, ..options(split_target()) };
    let plan = WavePlan::seal(Wave.lower(on_records(b.m), opts).unwrap());
    assert_eq!(plan.model(), WaveModel::SplitExchange);
    assert_eq!(plan.host().lowered_rendezvous_loops.len(), 1);
    assert_eq!(plan.host().lowered_rendezvous.len(), 1);
    assert!(plan.host().lowered_rendezvous[0].after_yes.is_none(), "empty arm must collapse to 1-sided");
    assert!(plan.host().verify().is_ok());
    encode_and_validate(&plan, "w18_collapsed_empty_arm_inside_rendezvous_loop_does_not_escape");
}

#[test]
fn w18_mask_sub_ext_shared_failing_subtree_does_not_elide_select() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let u0 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let u1 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let k7 = b.value(0, Ty::U32, Op::Bits(7));
    let hdr_val = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k7])));
    let pred_inner = b.value(0, Ty::BOOL, cmp_lt(lid, u0));
    let bal_inner = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred_inner])));
    let exec_inner = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bal_inner])));
    let pred_other = b.value(0, Ty::BOOL, cmp_lt(lid, u1));
    let unrelated_mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred_other])));
    let shared_fail = b.value(0, Ty::Mask, Op::Mask(MaskOp::Or, args(&[unrelated_mask, exec_inner])));
    let top_mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[shared_fail, shared_fail])));
    let cond = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[exec_inner])));
    let (yes_blk, merge_blk) = (b.block(), b.block());
    b.branch(0, cond, yes_blk, merge_blk);

    b.effect_phi(yes_blk);
    let lb = b.value(yes_blk, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[top_mask])));
    let rf = b.value(yes_blk, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid])));
    let sel = b.value(yes_blk, Ty::U32, Op::Select { condition: lb, yes: rf, no: hdr_val });
    b.jump(yes_blk, merge_blk);

    b.effect_phi(merge_blk);
    let merged = b.phi(merge_blk, Ty::U32);
    b.set_phi(merged, vec![(edge_id(0, 1), hdr_val), (edge_id(yes_blk, 0), sel)]);
    let off = b.value(merge_blk, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k2])));
    b.effect(merge_blk, |a| lds_store(a, off, merged));
    b.m.lds_bytes = 512;
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(yes_blk))],
            no: Vec::new(),
            merge: BlockId(merge_blk),
        },
        StructuredNode::Return(BlockId(merge_blk)),
    ];
    b.close_effect_phis();
    b.m.verify().unwrap();

    let mut def_block = vec![None; b.m.values.len()];
    for (bi, blk) in b.m.blocks.iter().enumerate() {
        for &id in &blk.instructions {
            def_block[id.index()] = Some(bi);
        }
    }
    let dom = Dominance::forward(&b.m);
    let empty = FxSet::default();
    assert!(
        !mask_sub_ext(&b.m, top_mask, exec_inner, &empty, &empty, &def_block, &dom, b.m.blocks.len(), &empty),
        "shared failing mask subtree must not produce a false subset proof"
    );

    let opts = crate::v2::contracts::V2Options { disable_opt: true, ..options(split_target()) };
    let plan = WavePlan::seal(Wave.lower(on_records(b.m), opts).unwrap());
    assert_eq!(plan.host().lowered_rendezvous.len(), 1);
    assert!(plan.host().lowered_rendezvous[0].after_yes.is_none());
    let take_yes = plan.host().lowered_rendezvous[0].take_yes;
    let m = plan.module();
    let yes_arm = match &m.values[merged.index()].op {
        Op::Phi(arms) => arms
            .iter()
            .find_map(|&(e, a)| (e.from == BlockId(yes_blk)).then_some(a))
            .expect("yes_blk arm"),
        other => panic!("expected Phi at merged, got {other:?}"),
    };
    assert!(
        matches!(
            m.values[yes_arm.index()].op,
            Op::Select { condition, no, .. } if condition == take_yes && no == hdr_val
        ),
        "Select(take_yes, _, hdr_val) must survive when shared mask subtree fails subset proof"
    );
    assert!(plan.host().verify().is_ok());
    encode_and_validate(&plan, "w18_mask_sub_ext_shared_failing_subtree_does_not_elide_select");
}

#[test]
fn w18_mask_sub_ext_loop_carried_phi_backedge_keeps_hdr_val() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let u0 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let m0 = b.value(0, Ty::Mask, Op::Bits(0));
    let (head, body, brk, if_hdr, if_yes, if_merge, cont, loop_merge) = (
        b.block(),
        b.block(),
        b.block(),
        b.block(),
        b.block(),
        b.block(),
        b.block(),
        b.block(),
    );
    b.jump(0, head);

    b.effect_phi(head);
    let iter = b.phi(head, Ty::U32);
    let mask_phi = b.phi(head, Ty::Mask);
    let hdr_val = b.phi(head, Ty::U32);
    b.jump(head, body);

    b.effect_phi(body);
    let done = b.value(body, Ty::BOOL, cmp_eq(iter, u0));
    b.branch(body, done, brk, if_hdr);

    b.effect_phi(brk);
    b.m.blocks[brk].terminator = Terminator::Break(Edge { to: BlockId(loop_merge), exec: ExecMask(ValueId(0)) });

    b.effect_phi(if_hdr);
    let shifted = b.value(if_hdr, Ty::U32, Op::Int(IntOp::Add, args(&[lid, iter])));
    let pred_if = b.value(if_hdr, Ty::BOOL, cmp_lt(shifted, u0));
    let bal_if = b.value(if_hdr, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred_if])));
    let exec_inner = b.value(if_hdr, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bal_if])));
    let cond_if = b.value(if_hdr, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[exec_inner])));
    b.branch(if_hdr, cond_if, if_yes, if_merge);

    b.effect_phi(if_yes);
    let lb_prev = b.value(if_yes, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mask_phi])));
    let rf = b.value(if_yes, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid])));
    let sel = b.value(if_yes, Ty::U32, Op::Select { condition: lb_prev, yes: rf, no: hdr_val });
    b.jump(if_yes, if_merge);

    b.effect_phi(if_merge);
    let merged = b.phi(if_merge, Ty::U32);
    b.set_phi(merged, vec![(edge_id(if_hdr, 1), hdr_val), (edge_id(if_yes, 0), sel)]);
    b.jump(if_merge, cont);

    b.effect_phi(cont);
    let next_iter = b.value(cont, Ty::U32, Op::Int(IntOp::Add, args(&[iter, k1])));
    b.m.blocks[cont].terminator = Terminator::Continue(Edge { to: BlockId(head), exec: ExecMask(ValueId(0)) });
    b.set_phi(iter, vec![(edge_id(0, 0), k0), (edge_id(cont, 0), next_iter)]);
    b.set_phi(mask_phi, vec![(edge_id(0, 0), m0), (edge_id(cont, 0), exec_inner)]);
    b.set_phi(hdr_val, vec![(edge_id(0, 0), lid), (edge_id(cont, 0), merged)]);

    b.effect_phi(loop_merge);
    let out_v = b.phi(loop_merge, Ty::U32);
    b.set_phi(out_v, vec![(edge_id(brk, 0), hdr_val)]);
    let addr = b.value(loop_merge, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k2])));
    b.effect(loop_merge, |a| lds_store(a, addr, out_v));
    b.m.lds_bytes = 512;
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![
                StructuredNode::If {
                    header: BlockId(body),
                    yes: vec![StructuredNode::Break(BlockId(brk))],
                    no: Vec::new(),
                    merge: BlockId(if_hdr),
                },
                StructuredNode::If {
                    header: BlockId(if_hdr),
                    yes: vec![StructuredNode::Block(BlockId(if_yes))],
                    no: Vec::new(),
                    merge: BlockId(if_merge),
                },
                StructuredNode::Block(BlockId(if_merge)),
                StructuredNode::Continue(BlockId(cont)),
            ],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(loop_merge),
        },
        StructuredNode::Return(BlockId(loop_merge)),
    ];
    b.close_effect_phis();
    b.m.verify().unwrap();

    let mut def_block = vec![None; b.m.values.len()];
    for (bi, blk) in b.m.blocks.iter().enumerate() {
        for &id in &blk.instructions {
            def_block[id.index()] = Some(bi);
        }
    }
    let dom = Dominance::forward(&b.m);
    let empty = FxSet::default();
    let mut loop_headers = FxSet::default();
    collect_all_loop_headers(&b.m.regions, &mut loop_headers);
    assert!(
        !mask_sub_ext(&b.m, mask_phi, exec_inner, &empty, &empty, &def_block, &dom, b.m.blocks.len(), &loop_headers),
        "loop-carried phi backedge must not be equated with current iteration's exec_inner"
    );

    let opts = crate::v2::contracts::V2Options { disable_opt: true, ..options(split_target()) };
    let plan = WavePlan::seal(Wave.lower(on_records(b.m), opts).unwrap());
    assert_eq!(plan.host().lowered_rendezvous_loops.len(), 0, "outer loop must stay workgroup-uniform");
    assert_eq!(plan.host().lowered_rendezvous.len(), 1);
    assert!(plan.host().lowered_rendezvous[0].after_yes.is_none());
    let take_yes = plan.host().lowered_rendezvous[0].take_yes;
    let m = plan.module();
    let yes_arm = match &m.values[merged.index()].op {
        Op::Phi(arms) => arms
            .iter()
            .find_map(|&(e, a)| (e.from == BlockId(if_yes)).then_some(a))
            .expect("if_yes arm"),
        other => panic!("expected Phi at merged, got {other:?}"),
    };
    assert!(
        matches!(
            m.values[yes_arm.index()].op,
            Op::Select { condition, no, .. } if condition == take_yes && no == hdr_val
        ),
        "wave whose mask went nonempty -> empty must keep hdr_val via Select(take_yes, _, hdr_val)"
    );
    assert!(plan.host().verify().is_ok());
    encode_and_validate(&plan, "w18_mask_sub_ext_loop_carried_phi_backedge_keeps_hdr_val");
}

use super::*;
use crate::HwStage;
use crate::v2::cfg::{Block, Edge};
use crate::v2::certify::{Remap, rekey_route_blocks};
use crate::v2::contracts::{Convergence, EntryFp32Mode, Refusal, WaveLowering, WaveModel, WavePlan};
use crate::v2::wave::barriers::{BarrierPlan, Uniformity, Visit};
use crate::v2::wave::build::*;
use crate::v2::wave::dependence::PinnedReads;
use crate::v2::wave::{Fp32Plan, RoutePlan, Wave};

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

pub(in crate::v2) fn host_from(m: Module) -> HostModule {
    let physical = m.workgroup_size;
    HostModule {
        module: m, width: Width::W32, model: WaveModel::Native(Width::W32), physical, chunks: 1, converges: true,
        scratch: None, lowered_rendezvous: Vec::new(), lowered_rendezvous_loops: Vec::new(),
        half_origin: Vec::new(), high_twin: FxMap::default(), lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(), mem_meta: Default::default(), lowering_meta: Default::default(),
    }
}

pub(super) fn dummy_plan(stage: HwStage) -> WavePlan {
    let mut b = if stage == HwStage::Ps { Build::ps(Width::W32) } else { Build::cs(Width::W32, [32, 1, 1]) };
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    if stage == HwStage::Ps { b.effect(0, |a| export(a, zero)); } else { b.m.lds_bytes = 4; b.effect(0, |a| lds_store(a, zero, zero)); }
    WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, false))).unwrap())
}

fn build_do_while(stage: HwStage, bound: Op, nested: bool) -> (Module, BlockId, Vec<BlockId>) {
    let mut b = if stage == HwStage::Ps { Build::ps(Width::W32) } else { Build::cs(Width::W32, [32, 1, 1]) };
    if stage != HwStage::Ps { b.m.lds_bytes = 4; }
    let blks: Vec<usize> = (0..if nested { 9 } else { 6 }).map(|_| b.block()).collect();
    let [head, body, brk, cont, merge, latch] = [blks[0], blks[1], blks[2], blks[3], blks[4], blks[5]];
    let (zero, one, bound_v) = (b.value(0, Ty::U32, Op::Bits(0)), b.value(0, Ty::U32, Op::Bits(1)), b.value(0, Ty::U32, bound));
    b.jump(0, head);
    let i = b.phi(head, Ty::U32);
    b.jump(head, body);
    let next = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    b.jump(latch, cont);
    let (test_blk, stay_to, steered) = if nested {
        let [skip, inner, inner_m] = [blks[6], blks[7], blks[8]];
        let fw = b.value(body, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let flag = b.value(body, Ty::BOOL, cmp_eq(fw, zero));
        b.branch(body, flag, skip, inner);
        b.jump(skip, latch); b.jump(inner_m, latch);
        (inner, inner_m, vec![BlockId(body), BlockId(inner)])
    } else { (body, latch, vec![BlockId(body)]) };
    let stay = b.value(test_blk, Ty::BOOL, cmp_lt(next, bound_v));
    b.branch(test_blk, stay, stay_to, brk);
    let to = |t: usize| Edge { to: BlockId(t), exec: ExecMask(ValueId(0)) };
    b.m.blocks[brk].terminator = Terminator::Break(to(merge));
    b.m.blocks[cont].terminator = Terminator::Continue(to(head));
    b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)]);
    for &k in &blks { b.effect_phi(k); }
    if stage == HwStage::Ps { b.effect(merge, |a| export(a, next)); } else { b.effect(merge, |a| lds_store(a, zero, next)); }
    b.close_effect_phis();
    let exit = |test: usize, mg: usize| StructuredNode::If {
        header: BlockId(test), yes: Vec::new(), no: vec![StructuredNode::Break(BlockId(brk))], merge: BlockId(mg),
    };
    let mut body_nodes = vec![if nested {
        StructuredNode::If {
            header: BlockId(body), yes: vec![StructuredNode::Block(BlockId(blks[6]))],
            no: vec![exit(blks[7], blks[8]), StructuredNode::Block(BlockId(blks[8]))], merge: BlockId(latch),
        }
    } else { exit(body, latch) }];
    body_nodes.extend([StructuredNode::Block(BlockId(latch)), StructuredNode::Continue(BlockId(cont))]);
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop { header: BlockId(head), body: body_nodes, exit: Vec::new(), continuing: BlockId(cont), merge: BlockId(merge) },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.verify().unwrap();
    (b.m, BlockId(head), steered)
}

fn build_three_block_loop(header_if: bool) -> (Module, BlockId) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    b.m.lds_bytes = 4;
    let [head, cont, merge] = [b.block(), b.block(), b.block()];
    let (zero, one, bound) = (b.value(0, Ty::U32, Op::Bits(0)), b.value(0, Ty::U32, Op::Bits(1)), b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0))));
    b.jump(0, head);
    let i = b.phi(head, Ty::U32);
    let n = b.value(cont, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    let stored = if header_if {
        let stay = b.value(head, Ty::BOOL, cmp_lt(i, bound));
        b.branch(head, stay, cont, merge);
        b.m.blocks[cont].terminator = Terminator::Continue(Edge { to: BlockId(head), exec: ExecMask(ValueId(0)) });
        b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), n)]);
        i
    } else {
        b.jump(head, cont);
        let done = b.value(cont, Ty::BOOL, cmp_eq(n, bound));
        b.branch(cont, done, merge, head);
        b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(cont, 1), n)]);
        n
    };
    for k in [head, cont, merge] { b.effect_phi(k); }
    b.effect(merge, |a| lds_store(a, zero, stored));
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop { header: BlockId(head), body: vec![StructuredNode::Continue(BlockId(cont))], exit: Vec::new(), continuing: BlockId(cont), merge: BlockId(merge) },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.verify().unwrap();
    (b.m, BlockId(if header_if { head } else { cont }))
}

pub(super) fn build_loop_with_early_continue(early_to_header: bool) -> (Module, BlockId, BlockId, BlockId) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    b.m.lds_bytes = 4;
    let [head, guard, early_cont, body, brk, cont, merge, latch] = [(); 8].map(|_| b.block());
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let bound = b.value(0, Ty::U32, Op::Bits(16));
    let flag_word = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let flag = b.value(0, Ty::BOOL, cmp_eq(flag_word, zero));
    b.jump(0, head);
    let i = b.phi(head, Ty::U32);
    let next = b.value(head, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    b.jump(head, guard);
    b.branch(guard, flag, early_cont, body);
    let to = |t: usize| Edge { to: BlockId(t), exec: ExecMask(ValueId(0)) };
    b.m.blocks[early_cont].terminator = Terminator::Continue(to(if early_to_header { head } else { cont }));
    let stay = b.value(body, Ty::BOOL, cmp_lt(next, bound));
    b.branch(body, stay, latch, brk);
    b.jump(latch, cont);
    b.m.blocks[brk].terminator = Terminator::Break(to(merge));
    b.m.blocks[cont].terminator = Terminator::Continue(to(head));
    let mut arms = vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)];
    if early_to_header {
        arms.push((edge_id(early_cont, 0), zero));
    }
    b.set_phi(i, arms);
    for k in [head, guard, early_cont, body, brk, cont, merge, latch] { b.effect_phi(k); }
    b.effect(merge, |a| lds_store(a, zero, next));
    b.close_effect_phis();
    let early_if = StructuredNode::If {
        header: BlockId(guard), yes: vec![StructuredNode::Continue(BlockId(early_cont))], no: Vec::new(), merge: BlockId(body),
    };
    let exit_if = StructuredNode::If {
        header: BlockId(body), yes: Vec::new(), no: vec![StructuredNode::Break(BlockId(brk))], merge: BlockId(latch),
    };
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![early_if, exit_if, StructuredNode::Block(BlockId(latch)), StructuredNode::Continue(BlockId(cont))],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.verify().unwrap();
    (b.m, BlockId(head), BlockId(cont), BlockId(body))
}

fn assert_pass_refused<T>(res: Result<T, V2Error>, expected_obligation: Option<&str>) {
    let Err(V2Error::Refused(Refusal { phase: Phase::Wave, pass: Some(PASS_NAME), obligation, .. })) = res else {
        panic!("expected post::loop_caps refusal");
    };
    if let Some(want) = expected_obligation { assert_eq!(obligation, want); }
}

pub(super) fn assert_report_remap(host: &mut HostModule, head: BlockId, blocks: &BlockRemap) {
    let before = host.module.blocks.len();
    host.module.normalize_edges_verified().unwrap();
    assert_eq!(host.module.blocks.len(), before);
    let mut route = RoutePlan {
        model: WaveModel::Native(Width::W32), pin: Some(Width::W32), remap: Remap::Identity, physical: Some([32, 1, 1]),
        convergence: Convergence::Maximal, quad_derivatives: false, dead: Vec::new(), pairs: None, exchange: None,
        barriers: BarrierPlan { visits: vec![(ValueId(1), Visit::Loop { header: head, trip: ValueId(0) })], elided: Vec::new() },
        fp32: Fp32Plan { mode: EntryFp32Mode::Unconstrained, sites: Vec::new(), software: Vec::new() },
        native_lds: Default::default(), refused_first: None, choice: None, zero_init_workgroup_memory: false, pinned: PinnedReads::default(), threads: Default::default(),
    };
    rekey_route_blocks(&mut route, blocks).unwrap();
    assert_eq!(route.barriers.visits, vec![(ValueId(1), Visit::Loop { header: head, trip: ValueId(0) })]);
    host.verify().unwrap();
    verify_loop_caps(host).unwrap();
}

#[test]
fn caps_dynamic_loop_and_populates_loop_cap_guards() {
    for (stage, expected_limit) in [(HwStage::Cs, 4096), (HwStage::Ps, 128)] {
        let (m, head, steered) = build_do_while(stage, Op::Input(Input::UserSgpr(0)), false);
        let (guest_values, plan) = (m.values.len(), dummy_plan(stage));
        let mut host = host_from(m);
        let expected_offset = detail::loop_offset(&host.module, head);
        let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, guest_values);
        let remap = run(&mut host, &ctx).unwrap();
        assert!(host.lowering_meta.loop_caps_lowered && remap.blocks.is_identity() && remap.values.new_len() == host.module.values.len());
        assert_eq!(host.lowering_meta.loop_cap_guards, vec![LoopCapGuard { offset: expected_offset, limit: expected_limit, has_report: false }]);
        assert!(host.module.blocks[head.0].instructions.iter().any(|&v| matches!(host.module.values[v.index()].op, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, _))));
        let Terminator::If { condition, .. } = host.module.blocks[steered[0].0].terminator else { panic!() };
        assert!(matches!(host.module.values[condition.index()].op, Op::Host(HostOp::BoolLogic { op: BoolOp::And, .. })));
        host.verify().unwrap();
        verify_loop_caps(&host).unwrap();
    }
}

#[test]
fn caps_dynamic_loop_with_report_slot_emits_host_loop_report_and_remaps_blocks() {
    let (m, head, _) = build_do_while(HwStage::Cs, Op::Input(Input::UserSgpr(0)), false);
    let (guest_values, old_blocks, plan) = (m.values.len(), m.blocks.len(), dummy_plan(HwStage::Cs));
    let mut host = host_from(m);
    let expected_offset = detail::loop_offset(&host.module, head);
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let policy = LoopPolicy { report_slot: Some(5), ..LoopPolicy::DEFAULT };
    let remap = run_with_policy(&mut host, &ctx, policy).unwrap();
    assert!(host.lowering_meta.loop_caps_lowered && !remap.blocks.is_identity() && host.module.blocks.len() == old_blocks + 4);
    assert_eq!(host.lowering_meta.loop_cap_guards, vec![LoopCapGuard { offset: expected_offset, limit: 4096, has_report: true }]);
    let reports: Vec<_> = host.module.values.iter().filter_map(|v| match v.op {
        Op::Host(HostOp::LoopReport { slot, offset, .. }) => Some((slot, offset)), _ => None,
    }).collect();
    assert_eq!(reports, vec![(5, expected_offset)]);
    assert_report_remap(&mut host, head, &remap.blocks);

    // Case B: `Terminator::If` directly on header splits cleanly and preserves loop header remap.
    let (wm, wh) = build_three_block_loop(true);
    let (w_old, mut w_host) = (wm.blocks.len(), host_from(wm));
    let w_remap = run_with_policy(&mut w_host, &ctx, policy).unwrap();
    assert!(w_host.module.blocks.len() == w_old + 4 && w_remap.blocks.loop_header(wh) == Some(wh) && w_remap.blocks.exit(wh) != Some(wh));
    assert_report_remap(&mut w_host, wh, &w_remap.blocks);
}

#[test]
fn skips_counted_loops_zero_limit_and_serial_loops() {
    let assert_noop = |mut h: HostModule, ctx: &PostCtx<'_>, pol: LoopPolicy| {
        assert!(run_with_policy(&mut h, ctx, pol).unwrap().is_identity());
        assert!(h.lowering_meta.loop_caps_lowered && h.lowering_meta.loop_cap_guards.is_empty());
        h.verify().unwrap();
    };
    let plan = dummy_plan(HwStage::Cs);
    let (counted_m, _, _) = build_do_while(HwStage::Cs, Op::Bits(16), false);
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, counted_m.values.len());
    assert_noop(host_from(counted_m), &ctx, LoopPolicy::DEFAULT);
    let (dyn_m, _, _) = build_do_while(HwStage::Cs, Op::Input(Input::UserSgpr(0)), false);
    assert_noop(host_from(dyn_m), &ctx, LoopPolicy { limit: 0, report_slot: None });

    let (serial_m, _) = colliding_lds_store(128, false, false);
    let mut target = caps(Width::W32, true);
    target.zero_init_workgroup_memory = true;
    let mut opts = paired(target);
    opts.disable_opt = true;
    let sp = WavePlan::seal(Wave.lower(serial_m, opts).unwrap());
    assert_eq!(sp.model(), WaveModel::LanePairs);
    let sh = crate::v2::wave::lower::lower(crate::v2::wave::lower::clone_module(sp.guest()), sp.execution(), sp.route()).unwrap();
    assert!(sh.lowered_serial_stores.iter().any(|s| s.header.is_some()));
    let sctx = PostCtx::new(sp.execution(), sp.route(), 48 * 1024, &NO_UNIFORMITY, sp.guest().values.len());
    assert_noop(sh, &sctx, LoopPolicy::DEFAULT);
}

#[test]
fn steers_nested_exit_path_and_latch_exit() {
    let plan = dummy_plan(HwStage::Cs);
    let (nested_m, _, steered) = build_do_while(HwStage::Cs, Op::Input(Input::UserSgpr(0)), true);
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, nested_m.values.len());
    let mut nh = host_from(nested_m);
    run_with_policy(&mut nh, &ctx, LoopPolicy::DEFAULT).unwrap();
    assert_eq!((nh.lowering_meta.loop_cap_guards.len(), steered.len()), (1, 2));
    for &blk in &steered {
        assert!(matches!(nh.module.blocks[blk.0].terminator, Terminator::If { condition, .. }
            if matches!(nh.module.values[condition.index()].op, Op::Host(HostOp::BoolLogic { op: BoolOp::And, .. }))));
    }
    nh.verify().unwrap();

    let (latch_m, cont) = build_three_block_loop(false);
    let mut lh = host_from(latch_m);
    run_with_policy(&mut lh, &ctx, LoopPolicy::DEFAULT).unwrap();
    assert_eq!(lh.lowering_meta.loop_cap_guards.len(), 1);
    assert!(matches!(lh.module.blocks[cont.0].terminator, Terminator::If { condition, .. }
        if matches!(lh.module.values[condition.index()].op, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, .. }))));
    lh.verify().unwrap();
}

#[test]
fn verify_loop_caps_rejects_non_exit_and_inverted_polarity_steering() {
    let plan = dummy_plan(HwStage::Cs);
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, 0);
    let unsteer = |h: &mut HostModule, blk: BlockId| -> ValueId {
        let Terminator::If { condition, .. } = h.module.blocks[blk.0].terminator else { panic!() };
        let (orig, hit) = match &h.module.values[condition.index()].op {
            Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs, rhs: Some(hit) }) => (*lhs, *hit),
            Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs, rhs: Some(stay) }) => {
                let Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: hit, rhs: None }) = &h.module.values[stay.index()].op else { panic!() };
                (*lhs, *hit)
            }
            _ => panic!(),
        };
        if let Terminator::If { condition, .. } = &mut h.module.blocks[blk.0].terminator { *condition = orig; }
        hit
    };
    let reject = |m: Module, pol: LoopPolicy, tweak: &dyn Fn(&mut HostModule)| {
        let mut h = host_from(m);
        run_with_policy(&mut h, &ctx, pol).unwrap();
        tweak(&mut h);
        h.module.verify().unwrap();
        assert_pass_refused(verify_loop_caps(&h), Some("loop cap guard lacks steered loop cap"));
    };
    let (m, _, steered) = build_do_while(HwStage::Cs, Op::Input(Input::UserSgpr(0)), false);
    reject(m, LoopPolicy { report_slot: Some(5), ..LoopPolicy::DEFAULT }, &|h| { unsteer(h, steered[0]); });
    for idx in [1usize, 0usize] {
        let (m, _, steered) = build_do_while(HwStage::Cs, Op::Input(Input::UserSgpr(0)), true);
        reject(m, LoopPolicy::DEFAULT, &|h| { unsteer(h, steered[idx]); });
    }
    let (m, _, steered) = build_do_while(HwStage::Cs, Op::Input(Input::UserSgpr(0)), false);
    reject(m, LoopPolicy::DEFAULT, &|h| { let hit = unsteer(h, steered[0]); detail::steer_exit(h, steered[0], true, hit, 0); });
    let (m, cont) = build_three_block_loop(false);
    reject(m, LoopPolicy::DEFAULT, &|h| { let hit = unsteer(h, cont); detail::steer_exit(h, cont, false, hit, 0); });
}

#[test]
fn h13_refuses_infinite_loop_malformed_report_and_invalid_placements() {
    let plan = dummy_plan(HwStage::Cs);
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, 0);
    let e0 = ExecMask(ValueId(0));
    let v = |offset, ty, op| Value { offset, ty, op, guard: None };
    let inf = Module {
        stage: HwStage::Cs, guest: Width::W32, entry: BlockId(0), workgroup_size: Some([32, 1, 1]),
        lds_bytes: 0, private_words: 0, code_consts: None, interface: Interface::default(),
        blocks: vec![
            Block::new(e0, vec![ValueId(0), ValueId(1), ValueId(2)], Terminator::Jump(Edge { to: BlockId(1), exec: e0 })),
            Block::new(e0, vec![ValueId(3)], Terminator::Jump(Edge { to: BlockId(2), exec: e0 })),
            Block::new(e0, vec![ValueId(4)], Terminator::Continue(Edge { to: BlockId(1), exec: e0 })),
            Block::new(e0, Vec::new(), Terminator::Return),
        ],
        values: vec![
            v(0, Ty::Mask, Op::EntryExec), v(0, Ty::U32, Op::Bits(0)), v(0, Ty::U32, Op::Bits(1)),
            v(4, Ty::U32, Op::Phi(vec![(edge_id(0, 0), ValueId(1)), (edge_id(2, 0), ValueId(4))])),
            v(8, Ty::U32, Op::Int(IntOp::Add, args(&[ValueId(3), ValueId(2)]))),
        ],
        regions: vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Loop { header: BlockId(1), body: vec![StructuredNode::Continue(BlockId(2))], exit: Vec::new(), continuing: BlockId(2), merge: BlockId(3) },
            StructuredNode::Return(BlockId(3)),
        ],
    };
    inf.verify().unwrap();
    assert_pass_refused(run_with_policy(&mut host_from(inf), &ctx, LoopPolicy::DEFAULT), Some("loop has no exit test to cap"));

    let mut bad_after = Build::cs(Width::W32, [32, 1, 1]);
    let zero = bad_after.value(0, Ty::U32, Op::Bits(0));
    bad_after.value(0, Ty::Effect, Op::Host(HostOp::LoopReport { after: EffectId(zero), slot: 5, offset: 0 }));
    assert!(matches!(host_from(bad_after.m).verify(), Err(V2Error::Invalid(Invalid::Type(_)))));
    let mut bad_res = Build::cs(Width::W32, [32, 1, 1]);
    bad_res.value(0, Ty::U32, Op::Host(HostOp::LoopReport { after: EffectId(ValueId(1)), slot: 5, offset: 0 }));
    assert!(matches!(host_from(bad_res.m).verify(), Err(V2Error::Invalid(Invalid::Type(_)))));

    let (m, _, _) = build_do_while(HwStage::Cs, Op::Input(Input::UserSgpr(0)), false);
    let mut unlowered = host_from(m);
    assert_pass_refused(verify_loop_caps(&unlowered), None);
    run_with_policy(&mut unlowered, &ctx, LoopPolicy::DEFAULT).unwrap();
    for (has_report, limit) in [(true, 4096), (false, 999), (false, 0)] {
        unlowered.lowering_meta.loop_cap_guards[0] = LoopCapGuard { has_report, limit, ..unlowered.lowering_meta.loop_cap_guards[0] };
        assert_pass_refused(verify_loop_caps(&unlowered), None);
    }

    let check_bad_report = |m: Module, offset: u32| {
        let mut h = host_from(m);
        h.lowering_meta.loop_caps_lowered = true;
        h.lowering_meta.loop_cap_guards.push(LoopCapGuard { offset, limit: 16, has_report: true });
        h.module.verify().unwrap();
        assert_pass_refused(verify_loop_caps(&h), None);
    };
    let mut in_entry = Build::cs(Width::W32, [32, 1, 1]);
    in_entry.effect(0, |a| Op::Host(HostOp::LoopReport { after: a, slot: 5, offset: 0 }));
    check_bad_report(in_entry.m, 0);
    let mut non_if = Build::cs(Width::W32, [32, 1, 1]);
    let body = non_if.block();
    non_if.jump(0, body);
    non_if.effect_phi(body);
    non_if.effect(body, |a| Op::Host(HostOp::LoopReport { after: a, slot: 5, offset: 4 }));
    non_if.close_effect_phis();
    non_if.m.regions = vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(body))];
    check_bad_report(non_if.m, 4);

    let (m, head, _) = build_do_while(HwStage::Cs, Op::Input(Input::UserSgpr(0)), false);
    let mut bogus = host_from(m);
    run_with_policy(&mut bogus, &ctx, LoopPolicy { report_slot: Some(5), ..LoopPolicy::DEFAULT }).unwrap();
    let Terminator::Jump(e) = bogus.module.blocks[head.0].terminator else { panic!() };
    let fake = detail::push_val(&mut bogus, 0, Ty::BOOL, Op::Bits(1));
    bogus.module.blocks[head.0].instructions.push(fake);
    if let Terminator::If { condition, .. } = &mut bogus.module.blocks[e.to.0].terminator { *condition = fake; } else { panic!() }
    bogus.module.verify().unwrap();
    assert_pass_refused(verify_loop_caps(&bogus), Some("loop report must be guarded by loop cap hit"));
}

fn oracle_holds(rel: CmpOp, signed: bool, a: u32, b: u32) -> bool {
    let o = if signed { (a as i32).cmp(&(b as i32)) } else { a.cmp(&b) };
    match rel {
        CmpOp::False => false,
        CmpOp::True => true,
        CmpOp::Lt => o.is_lt(),
        CmpOp::Eq => o.is_eq(),
        CmpOp::Le => o.is_le(),
        CmpOp::Gt => o.is_gt(),
        CmpOp::Lg => o.is_ne(),
        CmpOp::Ge => o.is_ge(),
        _ => unreachable!(),
    }
}

#[test]
fn counted_wrapping_matches_oracle_across_modes_boundaries_and_large_counts() {
    for m in 2u64..=32 {
        for a in 1..m {
            for lo in 1..m {
                for hi in lo..m {
                    let expected = (1..=m).find(|&t| {
                        let r = (t * a) % m;
                        lo <= r && r <= hi
                    });
                    assert_eq!(counted::first_hit(a, m, lo, hi), expected, "a={a} m={m} lo={lo} hi={hi}");
                }
            }
        }
    }

    for bad in [CmpOp::Ordered, CmpOp::Unordered, CmpOp::Nlt] {
        for signed in [false, true] {
            for stays in [false, true] {
                assert_eq!(counted::count_wrapping(0, 0, 1, bad, signed, 1, stays), None);
            }
        }
    }

    let rels = [CmpOp::False, CmpOp::True, CmpOp::Lt, CmpOp::Eq, CmpOp::Le, CmpOp::Gt, CmpOp::Lg, CmpOp::Ge];
    let vals = [0u32, 1, 5, 0x7fff_ffff, 0x8000_0000, 0x8000_0001, u32::MAX - 1, u32::MAX];
    let steps = [0u32, 1, 2, 3, 6, 0x8000_0000, u32::MAX - 1, u32::MAX];
    let aheads = [0u32, 1, u32::MAX];
    const SIM_LIMIT: u32 = 32;
    for &rel in &rels {
        for signed in [false, true] {
            for stays in [false, true] {
                for &start in &vals {
                    for &ahead in &aheads {
                        for &step in &steps {
                            for &k in &vals {
                                let got = counted::count_wrapping(start, ahead, step, rel, signed, k, stays);
                                let mut c = start;
                                let mut brute = None;
                                for n in 1..=SIM_LIMIT {
                                    if oracle_holds(rel, signed, c.wrapping_add(ahead), k) != stays {
                                        brute = Some(n);
                                        break;
                                    }
                                    c = c.wrapping_add(step);
                                }
                                if brute.is_some() {
                                    assert_eq!(got, brute, "start={start:#x} ahead={ahead:#x} step={step:#x} k={k:#x} rel={rel:?} signed={signed} stays={stays}");
                                } else if let Some(n) = got {
                                    assert!(n > SIM_LIMIT, "expected > {SIM_LIMIT}, got {n}");
                                    let x_exit = start.wrapping_add((n - 1).wrapping_mul(step)).wrapping_add(ahead);
                                    let x_prev = start.wrapping_add((n - 2).wrapping_mul(step)).wrapping_add(ahead);
                                    assert_ne!(oracle_holds(rel, signed, x_exit, k), stays);
                                    assert_eq!(oracle_holds(rel, signed, x_prev, k), stays);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    assert_eq!(counted::count_wrapping(0, 1, 1, CmpOp::Lt, false, 1 << 21, true), Some(1 << 21));
    assert_eq!(counted::count_wrapping(0, 1, 1, CmpOp::Lt, false, u32::MAX, true), Some(u32::MAX));
    assert_eq!(counted::count_wrapping(0, 0, 1, CmpOp::Eq, false, u32::MAX, false), None);
    assert_eq!(counted::count_wrapping(0, 0, 2, CmpOp::Lg, false, 5, true), None);
    assert_eq!(counted::count_wrapping(10, 0, 6, CmpOp::Eq, false, 4, false), Some(1u32 << 31));
    assert_eq!(counted::count_wrapping(5, 0, u32::MAX, CmpOp::Gt, true, 0, true), Some(6));
    assert_eq!(counted::count_wrapping(0x7fff_fffe, 0, 2, CmpOp::Ge, true, 0, true), Some(2));
    assert_eq!(counted::count_wrapping(0x8000_0001, 0, u32::MAX, CmpOp::Lt, true, 0, true), Some(3));

    let (big_m, head, steered) = build_do_while(HwStage::Cs, Op::Bits(1 << 21), false);
    let cont = match &big_m.regions[1] {
        StructuredNode::Loop { continuing, .. } => *continuing,
        _ => panic!(),
    };
    assert_eq!(counted::passes(&big_m, head, cont, steered[0], false), Some(1 << 21));
}

#[test]
fn plan_caps_does_not_skip_counted_exit_after_conditional_continue() {
    let plan = dummy_plan(HwStage::Cs);
    for early_to_header in [false, true] {
        let (m, head, cont, body) = build_loop_with_early_continue(early_to_header);
        assert_eq!(counted::passes(&m, head, cont, body, false), Some(16));
        let mut host = host_from(m);
        let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, host.module.values.len());
        run_with_policy(&mut host, &ctx, LoopPolicy::DEFAULT).unwrap();
        assert_eq!(host.lowering_meta.loop_cap_guards.len(), 1, "early_to_header={early_to_header}");
        assert_eq!(host.lowering_meta.loop_cap_guards[0].limit, 4096);
        host.verify().unwrap();
        verify_loop_caps(&host).unwrap();
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::v2) enum GuardedCountedValue {
    Counter,
    Increment,
    Test,
}

pub(in crate::v2) fn counted_proof_fixture(
    reset_backedge: bool,
    guarded: Option<GuardedCountedValue>,
) -> (HostModule, BlockId, BlockId, BlockId) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    b.m.lds_bytes = 4;
    let [head, test, brk, latch, cont, merge] = [(); 6].map(|_| b.block());
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let bound = b.value(0, Ty::U32, Op::Bits(16));
    let empty = b.value(0, Ty::Mask, Op::Bits(0));
    let counter = b.phi(head, Ty::U32);
    let next = b.value(head, Ty::U32, Op::Int(IntOp::Add, args(&[counter, one])));
    let condition = b.value(test, Ty::BOOL, cmp_lt(counter, bound));
    if let Some(guarded) = guarded {
        let id = match guarded {
            GuardedCountedValue::Counter => counter,
            GuardedCountedValue::Increment => next,
            GuardedCountedValue::Test => condition,
        };
        b.m.values[id.index()].guard = Some(ExecMask(empty));
    }
    b.jump(0, head);
    b.jump(head, test);
    b.branch(test, condition, latch, brk);
    let edge = |to| Edge { to: BlockId(to), exec: ExecMask(ValueId(0)) };
    b.m.blocks[brk].terminator = Terminator::Break(edge(merge));
    b.m.blocks[cont].terminator = Terminator::Continue(edge(head));
    let mut arms = vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)];
    let latch_node = if reset_backedge {
        let reset = b.block();
        let flag_word = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let flag = b.value(latch, Ty::BOOL, cmp_eq(flag_word, zero));
        b.branch(latch, flag, reset, cont);
        b.m.blocks[reset].terminator = Terminator::Continue(edge(head));
        arms.push((edge_id(reset, 0), zero));
        StructuredNode::If {
            header: BlockId(latch),
            yes: vec![StructuredNode::Continue(BlockId(reset))],
            no: Vec::new(),
            merge: BlockId(cont),
        }
    } else {
        b.jump(latch, cont);
        StructuredNode::Block(BlockId(latch))
    };
    b.set_phi(counter, arms);
    for block in 1..b.m.blocks.len() {
        b.effect_phi(block);
    }
    b.effect(merge, |after| lds_store(after, zero, counter));
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![
                StructuredNode::If {
                    header: BlockId(test),
                    yes: Vec::new(),
                    no: vec![StructuredNode::Break(BlockId(brk))],
                    merge: BlockId(latch),
                },
                latch_node,
                StructuredNode::Continue(BlockId(cont)),
            ],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    let host = host_from(b.m);
    host.verify().unwrap();
    (host, BlockId(head), BlockId(cont), BlockId(test))
}

#[test]
fn plan_caps_requires_a_single_backedge_and_unguarded_counted_values() {
    use GuardedCountedValue::{Counter, Increment, Test};

    let (plain, head, cont, test) = counted_proof_fixture(false, None);
    assert_eq!(counted::passes(&plain.module, head, cont, test, false), Some(17));
    assert!(detail::plan_caps(&plain, 4096, 4096).unwrap().is_empty());

    let (resetting, head, cont, test) = counted_proof_fixture(true, None);
    assert!(Dominance::forward(&resetting.module).dominates(test.0, cont.0));
    assert_eq!(counted::passes(&resetting.module, head, cont, test, false), Some(17));
    assert_eq!(detail::plan_caps(&resetting, 4096, 4096).unwrap().len(), 1);

    for guarded in [Counter, Increment, Test] {
        let (host, head, cont, test) = counted_proof_fixture(false, Some(guarded));
        assert_eq!(counted::passes(&host.module, head, cont, test, false), None, "{guarded:?}");
        assert_eq!(detail::plan_caps(&host, 4096, 4096).unwrap().len(), 1, "{guarded:?}");
    }
}

#[test]
fn plan_caps_still_caps_counted_loops_whose_passes_exceed_limit() {
    for (stage, stage_limit) in [(HwStage::Ps, 128u32), (HwStage::Cs, 4096u32)] {
        let plan = dummy_plan(stage);
        let (over_m, _, _) = build_do_while(stage, Op::Bits(5000), false);
        let mut over_host = host_from(over_m);
        let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, over_host.module.values.len());
        run_with_policy(&mut over_host, &ctx, LoopPolicy::DEFAULT).unwrap();
        assert_eq!(over_host.lowering_meta.loop_cap_guards.len(), 1, "{stage:?} over=5000");
        assert_eq!(over_host.lowering_meta.loop_cap_guards[0].limit, stage_limit);
        over_host.verify().unwrap();
        verify_loop_caps(&over_host).unwrap();

        let (at_m, _, _) = build_do_while(stage, Op::Bits(u64::from(PROVEN_COUNTED_LOOP_LIMIT)), false);
        let mut at_host = host_from(at_m);
        run_with_policy(&mut at_host, &ctx, LoopPolicy::DEFAULT).unwrap();
        assert!(at_host.lowering_meta.loop_cap_guards.is_empty(), "{stage:?} exact counted limit");
        at_host.verify().unwrap();
        verify_loop_caps(&at_host).unwrap();
    }
}

#[test]
fn default_policy_allows_proven_ps_counted_loops_up_to_4096_and_caps_dynamic_and_custom() {
    let plan = dummy_plan(HwStage::Ps);
    let run_ps = |bound: Op, policy: LoopPolicy| {
        let (m, _, _) = build_do_while(HwStage::Ps, bound, false);
        let mut host = host_from(m);
        let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, host.module.values.len());
        run_with_policy(&mut host, &ctx, policy).unwrap();
        host.verify().unwrap();
        verify_loop_caps(&host).unwrap();
        host.lowering_meta.loop_cap_guards
    };

    for passes in [256u64, 512, u64::from(PROVEN_COUNTED_LOOP_LIMIT)] {
        assert!(run_ps(Op::Bits(passes), LoopPolicy::DEFAULT).is_empty(), "ps proven passes={passes}");
    }
    let dyn_guards = run_ps(Op::Input(Input::UserSgpr(0)), LoopPolicy::DEFAULT);
    assert_eq!(dyn_guards.len(), 1);
    assert_eq!(dyn_guards[0].limit, 128);

    let custom = LoopPolicy { limit: 64, report_slot: None };
    let over_custom = run_ps(Op::Bits(256), custom);
    assert_eq!(over_custom.len(), 1);
    assert_eq!(over_custom[0].limit, 64);
    assert!(run_ps(Op::Bits(64), custom).is_empty());
}

#[test]
fn mark_pinned_cap_values_pins_counter_hit_steering_and_report() {
    let plan = dummy_plan(HwStage::Cs);
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, 0);

    let (m, head, steered) = build_do_while(HwStage::Cs, Op::Input(Input::UserSgpr(0)), false);
    let unlowered = host_from(m);
    let mut unlowered_kept = vec![false; unlowered.module.values.len()];
    mark_pinned_cap_values(&unlowered, &mut unlowered_kept);
    assert!(unlowered_kept.iter().all(|&k| !k));

    let mut host = unlowered;
    let policy = LoopPolicy { report_slot: Some(5), ..LoopPolicy::DEFAULT };
    run_with_policy(&mut host, &ctx, policy).unwrap();
    let mut kept = vec![false; host.module.values.len()];
    mark_pinned_cap_values(&host, &mut kept);

    let cont = match &host.module.regions[1] {
        StructuredNode::Loop { continuing, .. } => *continuing,
        _ => panic!(),
    };
    let (count, next, hit) = host.module.blocks[head.0]
        .instructions
        .iter()
        .find_map(|&v| detail::cap_hit_parts(&host.module, head, cont, v).map(|(c, n, _)| (c, n, v)))
        .expect("cap hit in loop header");
    assert!(kept[count.index()] && kept[next.index()] && kept[hit.index()]);

    let Terminator::If { condition: steer_and, .. } = host.module.blocks[steered[0].0].terminator else { panic!() };
    let Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: orig_cond, rhs: Some(steer_not) }) =
        &host.module.values[steer_and.index()].op
    else {
        panic!();
    };
    assert!(kept[steer_and.index()] && kept[steer_not.index()] && !kept[orig_cond.index()]);

    let rep = (0..host.module.values.len())
        .find(|&i| matches!(host.module.values[i].op, Op::Host(HostOp::LoopReport { .. })))
        .expect("loop report");
    assert!(kept[rep]);

    let (nested_m, _, nested_steered) = build_do_while(HwStage::Cs, Op::Input(Input::UserSgpr(0)), true);
    let mut nh = host_from(nested_m);
    run_with_policy(&mut nh, &ctx, LoopPolicy::DEFAULT).unwrap();
    let mut nkept = vec![false; nh.module.values.len()];
    mark_pinned_cap_values(&nh, &mut nkept);
    for &blk in &nested_steered {
        let Terminator::If { condition, .. } = nh.module.blocks[blk.0].terminator else { panic!() };
        assert!(nkept[condition.index()]);
    }

    let (latch_m, latch_cont) = build_three_block_loop(false);
    let mut lh = host_from(latch_m);
    run_with_policy(&mut lh, &ctx, LoopPolicy::DEFAULT).unwrap();
    let mut lkept = vec![false; lh.module.values.len()];
    mark_pinned_cap_values(&lh, &mut lkept);
    let Terminator::If { condition: steer_or, .. } = lh.module.blocks[latch_cont.0].terminator else { panic!() };
    let Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: latch_orig, rhs: Some(latch_hit) }) =
        &lh.module.values[steer_or.index()].op
    else {
        panic!();
    };
    assert!(lkept[steer_or.index()] && lkept[latch_hit.index()] && !lkept[latch_orig.index()]);
}

#[test]
fn lowered_rendezvous_loop_cap_steers_break_capture_block_and_continuing() {
    use crate::v2::host::{LoweredRendezvousLoop, ScratchBounds};
    use crate::v2::wave::exchange::ChunkGeometry;
    let edge = |from: usize, successor: usize| EdgeId { from: BlockId(from), successor };
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let entry_cond = b.value(0, Ty::BOOL, Op::Bits(1));
    let k0 = b.value(0, Ty::F32, Op::Bits(0));
    let live_neg0 = b.value(0, Ty::F32, Op::Bits(u64::from((-0.0f32).to_bits())));
    let cond_in = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero_u = b.value(0, Ty::U32, Op::Bits(0));
    let [head, body_if, brk, after_brk, cont, merge] = [(); 6].map(|_| b.block());
    b.jump(0, head);
    let act_h = b.phi(head, Ty::BOOL);
    let latch_h = b.phi(head, Ty::F32);
    b.jump(head, body_if);
    let stay_in_loop = b.value(body_if, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[cond_in, zero_u])));
    b.branch(body_if, stay_in_loop, after_brk, brk);

    // Converted break capture block: latches real live-out (-0.0) and clears active.
    let not_act = b.value(brk, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: act_h, rhs: None }));
    let act_cleared = b.value(brk, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: act_h, rhs: Some(not_act) }));
    let latched = b.value(brk, Ty::F32, Op::Select { condition: act_h, yes: live_neg0, no: latch_h });
    b.jump(brk, after_brk);

    let act_m = b.phi(after_brk, Ty::BOOL);
    let latch_m = b.phi(after_brk, Ty::F32);
    b.set_phi(act_m, vec![(edge(body_if, 0), act_h), (edge(brk, 0), act_cleared)]);
    b.set_phi(latch_m, vec![(edge(body_if, 0), latch_h), (edge(brk, 0), latched)]);
    b.jump(after_brk, cont);

    let wg_cont = b.value(cont, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: act_m, rhs: Some(act_m) }));
    b.branch(cont, wg_cont, head, merge);
    b.set_phi(act_h, vec![(edge(0, 0), entry_cond), (edge(cont, 0), act_m)]);
    b.set_phi(latch_h, vec![(edge(0, 0), k0), (edge(cont, 0), latch_m)]);
    let out_phi = b.phi(merge, Ty::F32);
    b.set_phi(out_phi, vec![(edge(cont, 1), latch_m)]);
    for blk in [head, body_if, brk, after_brk, cont, merge] { b.effect_phi(blk); }
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![
                StructuredNode::If {
                    header: BlockId(body_if),
                    yes: Vec::new(),
                    no: vec![StructuredNode::Block(BlockId(brk))],
                    merge: BlockId(after_brk),
                },
                StructuredNode::Block(BlockId(after_brk)),
                StructuredNode::Continue(BlockId(cont)),
            ],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.verify().unwrap();

    let mut host = host_from(b.m);
    host.model = WaveModel::SplitExchange;
    host.chunks = 2;
    host.physical = Some([64, 1, 1]);
    host.scratch = Some(ScratchBounds { geometry: ChunkGeometry::new(64, 32, 64).unwrap(), cap: 1024 });
    host.lowered_rendezvous_loops.push(LoweredRendezvousLoop {
        header: BlockId(head),
        continuing: BlockId(cont),
        merge: BlockId(merge),
        blocks: vec![BlockId(head), BlockId(body_if), BlockId(brk), BlockId(after_brk), BlockId(cont)],
        breaks: vec![(BlockId(brk), BlockId(after_brk))],
        merge_overrides: Vec::new(),
        active_header: act_h,
        active_continuing: act_m,
        one_barrier: true,
        per_wave_vote: false,
    });
    let plan = dummy_plan(HwStage::Cs);
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, 0);
    run_with_policy(&mut host, &ctx, LoopPolicy::DEFAULT).unwrap();
    host.verify().unwrap();
    verify_loop_caps(&host).unwrap();

    let hit = host.module.blocks[head]
        .instructions
        .iter()
        .copied()
        .find(|&v| detail::is_cap_hit(&host.module, BlockId(head), BlockId(cont), v).is_some())
        .expect("cap hit in loop header");
    // Both the break-guard If (body_if -> brk) and continuing (cont -> merge) must be steered by hit,
    // so when hit==true the wave takes brk (latching live_neg0 instead of Bits(0)) and exits cont.
    let Terminator::If { condition: guard_cond, no: guard_no, .. } = host.module.blocks[body_if].terminator else { panic!() };
    let Terminator::If { condition: cont_cond, .. } = host.module.blocks[cont].terminator else { panic!() };
    assert_eq!(guard_no.to, BlockId(brk));
    assert_ne!(guard_cond, stay_in_loop, "break capture guard must be steered on cap hit");
    assert_ne!(cont_cond, wg_cont, "continuing exit must stay steered as termination backstop");
    let Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: g_orig, rhs: Some(g_not) }) =
        &host.module.values[guard_cond.index()].op
    else {
        panic!("expected stay_in_loop && !hit on break capture guard");
    };
    assert_eq!(*g_orig, stay_in_loop);
    assert_eq!(host.module.values[g_not.index()].op, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: hit, rhs: None }));
    assert_eq!(
        host.module.values[latched.index()].op,
        Op::Select { condition: act_h, yes: live_neg0, no: latch_h },
        "break capture block preserves real live-out (-0.0) latch"
    );
    let mut kept = vec![false; host.module.values.len()];
    mark_pinned_cap_values(&host, &mut kept);
    assert!(kept[hit.index()] && kept[guard_cond.index()] && kept[cont_cond.index()]);
}

#[test]
fn lowered_rendezvous_loop_cap_steers_rv_if_arm_and_capture_predicate() {
    use crate::v2::host::{LoweredRendezvousIf, LoweredRendezvousLoop, ScratchBounds};
    use crate::v2::wave::exchange::ChunkGeometry;
    let edge = |from: usize, successor: usize| EdgeId { from: BlockId(from), successor };
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let entry_cond = b.value(0, Ty::BOOL, Op::Bits(1));
    let k0 = b.value(0, Ty::F32, Op::Bits(0));
    let live_neg0 = b.value(0, Ty::F32, Op::Bits(u64::from((-0.0f32).to_bits())));
    let cond_in = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let arm_in = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let zero_u = b.value(0, Ty::U32, Op::Bits(0));
    let [head, rv_hdr, yes_if, brk, after_brk, after_yes, no_body, rv_merge, cont, merge] =
        [(); 10].map(|_| b.block());
    b.jump(0, head);
    let act_h = b.phi(head, Ty::BOOL);
    let latch_h = b.phi(head, Ty::F32);
    b.jump(head, rv_hdr);
    let arm_cond = b.value(rv_hdr, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[arm_in, zero_u])));
    let take_yes = b.value(rv_hdr, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: act_h, rhs: Some(arm_cond) }));
    let not_arm = b.value(rv_hdr, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: arm_cond, rhs: None }));
    let take_no = b.value(rv_hdr, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: act_h, rhs: Some(not_arm) }));
    let wg_yes = b.value(rv_hdr, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: take_yes, rhs: Some(take_yes) }));
    let wg_no = b.value(rv_hdr, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: take_no, rhs: Some(take_no) }));
    b.branch(rv_hdr, wg_yes, yes_if, after_yes);
    let stay_in_loop = b.value(yes_if, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[cond_in, zero_u])));
    b.branch(yes_if, stay_in_loop, after_brk, brk);
    let not_ty = b.value(brk, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: take_yes, rhs: None }));
    let act_cleared = b.value(brk, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: act_h, rhs: Some(not_ty) }));
    let latched = b.value(brk, Ty::F32, Op::Select { condition: take_yes, yes: live_neg0, no: latch_h });
    b.jump(brk, after_brk);
    let act_y = b.phi(after_brk, Ty::BOOL);
    let latch_y = b.phi(after_brk, Ty::F32);
    b.set_phi(act_y, vec![(edge(yes_if, 0), act_h), (edge(brk, 0), act_cleared)]);
    b.set_phi(latch_y, vec![(edge(yes_if, 0), latch_h), (edge(brk, 0), latched)]);
    b.jump(after_brk, after_yes);
    let act_ay = b.phi(after_yes, Ty::BOOL);
    let latch_ay = b.phi(after_yes, Ty::F32);
    b.set_phi(act_ay, vec![(edge(rv_hdr, 1), act_h), (edge(after_brk, 0), act_y)]);
    b.set_phi(latch_ay, vec![(edge(rv_hdr, 1), latch_h), (edge(after_brk, 0), latch_y)]);
    b.branch(after_yes, wg_no, no_body, rv_merge);
    b.jump(no_body, rv_merge);
    let act_m = b.phi(rv_merge, Ty::BOOL);
    let latch_m = b.phi(rv_merge, Ty::F32);
    b.set_phi(act_m, vec![(edge(after_yes, 1), act_ay), (edge(no_body, 0), act_ay)]);
    b.set_phi(latch_m, vec![(edge(after_yes, 1), latch_ay), (edge(no_body, 0), latch_ay)]);
    b.jump(rv_merge, cont);
    let wg_cont = b.value(cont, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: act_m, rhs: Some(act_m) }));
    b.branch(cont, wg_cont, head, merge);
    b.set_phi(act_h, vec![(edge(0, 0), entry_cond), (edge(cont, 0), act_m)]);
    b.set_phi(latch_h, vec![(edge(0, 0), k0), (edge(cont, 0), latch_m)]);
    let out_phi = b.phi(merge, Ty::F32);
    b.set_phi(out_phi, vec![(edge(cont, 1), latch_m)]);
    for blk in [head, rv_hdr, yes_if, brk, after_brk, after_yes, no_body, rv_merge, cont, merge] { b.effect_phi(blk); }
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![
                StructuredNode::If {
                    header: BlockId(rv_hdr),
                    yes: vec![
                        StructuredNode::If {
                            header: BlockId(yes_if),
                            yes: Vec::new(),
                            no: vec![StructuredNode::Block(BlockId(brk))],
                            merge: BlockId(after_brk),
                        },
                        StructuredNode::Block(BlockId(after_brk)),
                    ],
                    no: Vec::new(),
                    merge: BlockId(after_yes),
                },
                StructuredNode::If { header: BlockId(after_yes), yes: vec![StructuredNode::Block(BlockId(no_body))], no: Vec::new(), merge: BlockId(rv_merge) },
                StructuredNode::Block(BlockId(rv_merge)),
                StructuredNode::Continue(BlockId(cont)),
            ],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.verify().unwrap();

    let mut host = host_from(b.m);
    host.model = WaveModel::SplitExchange;
    host.chunks = 2;
    host.physical = Some([64, 1, 1]);
    host.scratch = Some(ScratchBounds { geometry: ChunkGeometry::new(64, 32, 64).unwrap(), cap: 1024 });
    host.lowered_rendezvous.push(LoweredRendezvousIf {
        header: BlockId(rv_hdr), yes_entry: BlockId(yes_if), no_entry: BlockId(no_body),
        merge: BlockId(rv_merge), after_yes: Some(BlockId(after_yes)),
        yes_blocks: vec![BlockId(yes_if), BlockId(brk), BlockId(after_brk)], no_blocks: vec![BlockId(no_body)],
        take_yes, take_no, one_barrier: true, per_wave_vote: false,
    });
    host.lowered_rendezvous_loops.push(LoweredRendezvousLoop {
        header: BlockId(head), continuing: BlockId(cont), merge: BlockId(merge),
        blocks: [head, rv_hdr, yes_if, brk, after_brk, after_yes, no_body, rv_merge, cont].map(BlockId).to_vec(),
        breaks: vec![(BlockId(brk), BlockId(after_brk))], merge_overrides: Vec::new(),
        active_header: act_h, active_continuing: act_m, one_barrier: true, per_wave_vote: false,
    });
    let plan = dummy_plan(HwStage::Cs);
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, 0);
    run_with_policy(&mut host, &ctx, LoopPolicy::DEFAULT).unwrap();
    host.verify().unwrap();
    verify_loop_caps(&host).unwrap();

    let hit = host.module.blocks[head]
        .instructions
        .iter()
        .copied()
        .find(|&v| detail::is_cap_hit(&host.module, BlockId(head), BlockId(cont), v).is_some())
        .expect("cap hit in loop header");
    let Terminator::If { condition: rv_cond, .. } = host.module.blocks[rv_hdr].terminator else { panic!() };
    assert!(detail::forces_dir(&host.module, rv_cond, hit, true), "rv_hdr must steer into capture arm on cap hit");
    let Op::Select { condition: latch_cond, .. } = host.module.values[latched.index()].op else { panic!() };
    assert!(
        rendezvous::eval_forced(&host.module, latch_cond, &[act_h], hit, true, 8),
        "capture select predicate must cover every still-active wave on cap hit"
    );
    assert!(
        rendezvous::eval_forced(&host.module, act_cleared, &[act_h], hit, false, 8),
        "active update must clear every still-active wave on cap hit"
    );
}

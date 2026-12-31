use super::tests::{
    add_hot_pressure, block_of, low_cfg, make_chain, native_host, root_buf_desc, run_with_cfg, vec4_buf_load,
};
use super::*;
use crate::ResourceType;
use crate::v2::cfg::{BlockId, Edge, StructuredNode, Terminator};
use crate::v2::contracts::{LoopPolicy, WaveLowering, WavePlan};
use crate::v2::host::{DescFlags, DescRepr, HostMemMeta, MemEmitPlan, RelaxedView};
use crate::v2::opt::post::tests::conservative_mem_plans;
use crate::v2::opt::post::{PostCtx, dom_children, loop_caps};
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::*;

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

fn native_plan() -> WavePlan {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    b.effect(0, |a| lds_store(a, lid, lid));
    b.m.lds_bytes = 128;
    WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, true))).unwrap())
}

fn u32_buf_load(after: EffectId, desc: ValueId, offset: ValueId) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Load,
        space: MemSpace::Buffer,
        descriptor: Some(desc),
        sampler: None,
        address: Address::Offset { index: None, offset: Some(offset), soffset: None, constant: 0 },
        data: Args::new(&[]),
        result: Some(Ty::U32),
        format: None,
        dmask: 0x1,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

fn pos_in_block(host: &HostModule, block: usize, id: ValueId) -> Option<usize> {
    host.module.blocks[block].instructions.iter().position(|&x| x == id)
}

#[test]
fn remat_preserves_lowered_loop_caps_under_high_pressure() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    b.m.lds_bytes = 256;
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let bound = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let wide_pre = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![lid, k2]));

    let [head, body, brk, cont, merge, latch] = [(); 6].map(|_| b.block());
    for blk in [head, body, brk, cont, merge, latch] {
        b.effect_phi(blk);
    }
    b.jump(0, head);
    let iv = b.phi(head, Ty::U32);
    b.jump(head, body);
    let iv_next = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[iv, k1])));
    add_hot_pressure(&mut b, body, lid, 24);
    let stay = b.value(body, Ty::BOOL, cmp_lt(iv_next, bound));
    b.branch(body, stay, latch, brk);
    b.jump(latch, cont);

    let to = |t: usize| Edge { to: BlockId(t), exec: ExecMask(ValueId(0)) };
    b.m.blocks[brk].terminator = Terminator::Break(to(merge));
    b.m.blocks[cont].terminator = Terminator::Continue(to(head));
    b.set_phi(iv, vec![(edge_id(0, 0), k0), (edge_id(cont, 0), iv_next)]);

    let w0 = b.value(merge, Ty::U32, Op::Extract { value: wide_pre, index: 0 });
    let out = b.value(merge, Ty::U32, Op::Int(IntOp::Add, args(&[w0, iv_next])));
    b.effect(merge, |a| lds_store(a, lid, out));
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![
                StructuredNode::If {
                    header: BlockId(body),
                    yes: Vec::new(),
                    no: vec![StructuredNode::Break(BlockId(brk))],
                    merge: BlockId(latch),
                },
                StructuredNode::Block(BlockId(latch)),
                StructuredNode::Continue(BlockId(cont)),
            ],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.verify().unwrap();

    let mut host = native_host(b);
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, 0);
    let policy = LoopPolicy { report_slot: Some(3), ..LoopPolicy::DEFAULT };
    loop_caps::run_with_policy(&mut host, &ctx, policy).unwrap();
    loop_caps::verify_loop_caps(&host).unwrap();

    let Terminator::If { condition: cap_steered, .. } = host.module.blocks[body].terminator else {
        panic!("expected steered loop exit if");
    };
    let Op::Host(HostOp::BoolLogic { op: BoolOp::And, rhs: Some(cap_stay), .. }) =
        host.module.values[cap_steered.index()].op
    else {
        panic!("expected steered loop cap BoolLogic::And");
    };
    let Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: cap_hit, rhs: None }) =
        host.module.values[cap_stay.index()].op
    else {
        panic!("expected steered loop cap BoolLogic::Not");
    };
    let Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, cmp_args) =
        &host.module.values[cap_hit.index()].op
    else {
        panic!("expected loop cap hit Cmp::Eq");
    };
    let cap_next = cmp_args.as_slice()[0];
    let Op::Int(IntOp::Add, add_args) = &host.module.values[cap_next.index()].op else {
        panic!("expected loop cap next Add");
    };
    let cap_count = add_args.as_slice()[0];
    let cap_report = host
        .module
        .values
        .iter()
        .enumerate()
        .find_map(|(i, v)| matches!(v.op, Op::Host(HostOp::LoopReport { .. })).then_some(ValueId(i as u32)))
        .expect("expected lowered LoopReport");

    let cap_vals = [cap_count, cap_next, cap_hit, cap_stay, cap_steered, cap_report];
    let cap_blocks_before: Vec<Option<usize>> = cap_vals.iter().map(|&v| block_of(&host, v)).collect();

    let pinned = PinnedSet::compute(&host, &ctx);
    for &v in &cap_vals {
        assert!(pinned.is_value(v), "PinnedSet must pin loop_caps value {v:?}");
    }

    let cfg = low_cfg();
    let dom = Dominance::forward(&host.module);
    let children = dom_children(host.module.blocks.len(), host.module.entry.0, &dom);
    let before = PressureState::analyze(&host, &ctx, &dom, cfg);
    assert!(before.global_peak_total > cfg.trigger_total_dwords);

    let hr = run_with_dom_and_config(&mut host, &ctx, &dom, &children, cfg).unwrap();
    host.verify().unwrap();
    loop_caps::verify_loop_caps(&host).unwrap();

    for (&v, &orig_blk) in cap_vals.iter().zip(&cap_blocks_before) {
        let kept = hr.values.kept(v).expect("loop_caps value must remain kept");
        assert_eq!(block_of(&host, kept), orig_blk, "loop_caps value {v:?} must stay in its block");
    }
    assert_eq!(
        host.module
            .values
            .iter()
            .filter(|v| matches!(v.op, Op::Host(HostOp::LoopReport { .. })))
            .count(),
        1
    );
}

#[test]
fn intra_sched_linear_batch_sinks_multiple_loads_and_pure_chains() {
    let (mut b, lid, _sgpr) = make_chain(2);
    let cbv = root_buf_desc(&mut b, 0, 0, ResourceType::Cbv);
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let k10 = b.value(0, Ty::U32, Op::Bits(10));

    // Load bundle B0 is live-out to b1 so it sinks to block end past later effects and retargets b1's effect phi.
    let e0 = b.effect(0, |a| vec4_buf_load(a, cbv, lid));
    let ld0 = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(e0)));

    // Chained load bundles B1 -> B2 where B2 pulls proj1 into its addr_cone and B1 sinks ahead of B2 at the same anchor.
    let off1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k10])));
    let e1 = b.effect(0, |a| u32_buf_load(a, cbv, off1));
    let ld1 = b.value(0, Ty::U32, Op::Loaded(EffectId(e1)));
    let proj1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[ld1, k1])));
    let e2 = b.effect(0, |a| vec4_buf_load(a, cbv, proj1));
    let ld2 = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(e2)));

    // Multi-user pure ALU DAG p0 -> p1 -> p2 (with p0 feeding both p1 and p2) sinking past the filler.
    let p0 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k1])));
    let p1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[p0, k2])));
    let p2 = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![p0, p1]));

    add_hot_pressure(&mut b, 0, lid, 20);
    let filler_store = *b.m.blocks[0].instructions.last().unwrap();

    let x0 = b.value(0, Ty::U32, Op::Extract { value: ld2, index: 0 });
    let x1 = b.value(0, Ty::U32, Op::Extract { value: ld2, index: 1 });
    let x2 = b.value(0, Ty::U32, Op::Extract { value: ld2, index: 2 });
    let x3 = b.value(0, Ty::U32, Op::Extract { value: ld2, index: 3 });
    let s01 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x0, x1])));
    let s23 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x2, x3])));
    let s_ld2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[s01, s23])));
    let p2_0 = b.value(0, Ty::U32, Op::Extract { value: p2, index: 0 });
    let comb = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[s_ld2, p2_0])));
    let end_store = b.effect(0, |a| lds_store(a, lid, comb));

    let b1_x0 = b.value(1, Ty::U32, Op::Extract { value: ld0, index: 0 });
    b.effect(1, |a| lds_store(a, lid, b1_x0));
    b.close_effect_phis();

    let mut host = native_host(b);
    host.verify().unwrap();
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, 0);
    let cfg = low_cfg();
    let dom = Dominance::forward(&host.module);
    let pressure = PressureState::analyze(&host, &ctx, &dom, cfg);
    let pinned = PinnedSet::compute(&host, &ctx);

    assert!(intra_sched::run(&mut host, &pinned, &pressure, &cfg));
    host.verify().unwrap();

    let pos = |v: ValueId| pos_in_block(&host, 0, v).expect("value present in block 0");
    let pos_filler = pos(filler_store);
    let pos_end_store = pos(end_store);
    assert!(pos(e0) > pos_end_store, "e0 must sink past end_store to become the new block tail effect");
    assert!(pos(e0) < pos(ld0));

    assert!(pos(off1) > pos_filler, "B1 must sink past filler_store");
    assert!(pos(off1) < pos(e1) && pos(e1) < pos(ld1));
    assert!(pos(ld1) < pos(proj1) && pos(proj1) < pos(e2) && pos(e2) < pos(ld2));
    assert!(pos(ld2) < pos(s01));

    assert!(pos(p0) > pos_filler, "pure ALU chain must sink past filler_store");
    assert!(pos(p0) < pos(p1) && pos(p1) < pos(p2) && pos(p2) < pos(p2_0));

    let b1_eff_phi = host.module.blocks[1]
        .instructions
        .iter()
        .copied()
        .find(|&id| host.module.values[id.index()].ty == Ty::Effect)
        .expect("block 1 effect phi");
    let Op::Phi(arms) = &host.module.values[b1_eff_phi.index()].op else {
        panic!("expected effect phi in block 1");
    };
    assert_eq!(arms.len(), 1);
    assert_eq!(arms[0].1, e0, "block 1 effect phi must retarget to new tail e0");
}

/// A GLC read is no clobber, so a plain load may sink below one, where only the coherent view still serves it.
#[test]
fn a_plain_load_sunk_below_a_glc_read_reads_the_coherent_view_again() {
    for (glc, view) in [(true, RelaxedView::Early), (false, RelaxedView::Early), (true, RelaxedView::Unsynced), (false, RelaxedView::Unsynced)] {
        let (mut b, lid, off) = make_chain(3);
        let [srv, uav] = [(ResourceType::Srv, 0), (ResourceType::Uav, 1)].map(|(kind, n)| {
            let index = b.value(0, Ty::U32, Op::Bits(n));
            let bounds = TableBounds::Header;
            b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index, bounds, kind }))
        });
        let store = |a: EffectId, data: ValueId| {
            let Op::Mem(mut m) = u32_buf_load(a, uav, off) else { unreachable!() };
            (m.op, m.data, m.result) = (MemOp::Store, args(&[data]), None);
            Op::Mem(m)
        };
        if view == RelaxedView::Unsynced {
            b.effect(0, |a| store(a, off));
        }
        let load = b.effect(0, |a| {
            let Op::Mem(mut m) = vec4_buf_load(a, srv, off) else { unreachable!() };
            if view == RelaxedView::Unsynced {
                (m.space, m.flags.unsynced) = (MemSpace::Scalar, true);
            }
            Op::Mem(m)
        });
        let loaded = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(load)));
        add_hot_pressure(&mut b, 1, lid, 20);
        let flag = b.effect(1, |a| {
            let Op::Mem(mut m) = u32_buf_load(a, uav, off) else { unreachable!() };
            m.flags.glc = glc;
            Op::Mem(m)
        });
        let seen = b.value(1, Ty::U32, Op::Loaded(EffectId(flag)));
        b.effect(1, |a| lds_store(a, lid, seen));
        let mut acc = seen;
        for index in 0..4 {
            let x = b.value(2, Ty::U32, Op::Extract { value: loaded, index });
            acc = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[acc, x])));
        }
        b.effect(2, |a| store(a, acc));
        b.close_effect_phis();

        let mut host = native_host(b);
        let n = host.module.values.len();
        let mut mem_plan = conservative_mem_plans(&host.module);
        mem_plan.insert(load, MemEmitPlan { relaxed_view: Some(view), ..Default::default() });
        let (mut desc_repr, mut desc_flags) = (vec![None; n], vec![DescFlags::NONE; n]);
        (desc_repr[srv.index()], desc_repr[uav.index()]) = (Some(DescRepr::Slot), Some(DescRepr::Slot));
        desc_flags[srv.index()] = DescFlags::READ_ONLY;
        host.mem_meta = HostMemMeta { sealed: true, desc_repr, desc_flags, mem_plan, ..Default::default() };
        let (.., remap) = run_with_cfg(&mut host, low_cfg());
        let kept = remap.values.kept(load).unwrap();
        assert_eq!(block_of(&host, kept), Some(2), "glc {glc} {view:?}: the load sinks");
        let want = (!glc).then_some(view);
        assert_eq!(host.mem_meta.mem_plan[&kept].relaxed_view, want, "glc {glc} {view:?}");
    }
}

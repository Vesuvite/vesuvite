use super::*;
use crate::HwStage;
use crate::v2::cfg::{Edge, StructuredNode, Terminator};
use crate::v2::contracts::{WaveLowering, WavePlan};
use crate::v2::host::{HalfOrigin, MemEmitPlan};
use crate::v2::ir::{
    EffectId, ExecMask, ExportFormat, ExportTarget, Input, IoAccess, LaneOp, SysValue, Width,
};
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::{Build, args, caps, cmp_lt, edge_id, export, global_store, lds_load, lds_store, options, paired};
use crate::v2::wave::lower::{clone_module, lower};

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

fn native_host(b: Build, physical: Option<[u32; 3]>) -> HostModule {
    HostModule {
        module: b.m, width: Width::W32, model: WaveModel::Native(Width::W32), physical, chunks: 1,
        converges: true, scratch: None,
        lowered_rendezvous: Vec::new(), lowered_rendezvous_loops: Vec::new(), half_origin: Vec::new(),
        high_twin: FxMap::default(), lowered_serial_stores: Vec::new(), lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(), lowering_meta: Default::default(),
    }
}

fn native_plan() -> WavePlan {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    b.effect(0, |a| lds_store(a, lid, lid));
    b.m.lds_bytes = 128;
    WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, true))).unwrap())
}

#[test]
fn lower_predicates_materializes_ballot_and_mask_ops_on_mem() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let p1 = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let p2 = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p1])));
    let m2 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p2])));
    let m_andn2 = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[m1, m2])));
    let m_xor = b.value(0, Ty::Mask, Op::Mask(MaskOp::Xor, args(&[m_andn2, m1])));
    let lb = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m_xor])));
    let val = b.value(0, Ty::U32, Op::Select { condition: lb, yes: lid, no: k4 });
    let st = b.effect(0, |a| {
        let mut op = lds_store(a, k4, val);
        if let Op::Mem(m) = &mut op {
            m.lanes = ExecMask(m_xor);
        }
        op
    });
    b.m.values[st.index()].guard = Some(ExecMask(m2));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let old_values = b.m.values.len();
    let mut host = native_host(b, Some([32, 1, 1]));
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, old_values);
    let remap = run(&mut host, &ctx).unwrap();

    assert!(host.lowering_meta.predicates_lowered);
    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();
    assert!(!host.module.blocks.iter().flat_map(|blk| &blk.instructions).any(|&id| {
        matches!(host.module.values[id.index()].op, Op::Mask(MaskOp::LaneBit, _))
    }));
    let Op::Mem(a) = &host.module.values[st.index()].op else { panic!("expected Mem") };
    let pred = a.guard.expect("Mem must have lowered guard");
    assert_eq!(host.module.values[pred.index()].ty, Ty::BOOL);
    assert!(host.module.values[st.index()].guard.is_none());
    let Op::Select { condition, .. } = host.module.values[val.index()].op else { panic!("expected Select") };
    assert_ne!(condition, lb);
    assert_eq!(remap.values.old_len(), old_values);
    assert_eq!(remap.values.new_len(), host.module.values.len());
    assert!(remap.blocks.is_identity());
    for i in 0..old_values {
        assert_eq!(remap.values.kept(ValueId(i as u32)), Some(ValueId(i as u32)));
    }
}

#[test]
fn lower_predicates_handles_cyclic_mask_phi_in_loop() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let p0 = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let m0 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p0])));
    let hdr = b.block();
    let cont = b.block();
    let merge = b.block();
    b.jump(0, hdr);
    b.effect_phi(hdr);
    let m_phi = b.phi(hdr, Ty::Mask);
    let lb = b.value(hdr, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m_phi])));
    let sel = b.value(hdr, Ty::U32, Op::Select { condition: lb, yes: lid, no: k4 });
    let st = b.effect(hdr, |a| {
        let mut op = lds_store(a, k4, sel);
        if let Op::Mem(m) = &mut op {
            m.lanes = ExecMask(m_phi);
        }
        op
    });
    b.branch(hdr, lb, cont, merge);
    b.effect_phi(cont);
    let m_next = b.value(cont, Ty::Mask, Op::Mask(MaskOp::And, args(&[m_phi, m0])));
    b.m.blocks[cont].terminator = Terminator::Continue(Edge { to: BlockId(hdr), exec: ExecMask(ValueId(0)) });
    b.effect_phi(merge);
    b.set_phi(m_phi, vec![(edge_id(0, 0), m0), (edge_id(cont, 0), m_next)]);
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(hdr),
            body: vec![StructuredNode::Continue(BlockId(cont))],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let old_values = b.m.values.len();
    let mut host = native_host(b, Some([32, 1, 1]));
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, old_values);
    run(&mut host, &ctx).unwrap();

    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();
    let bool_phi = host.module.blocks[hdr]
        .instructions
        .iter()
        .copied()
        .find(|&id| host.module.values[id.index()].ty == Ty::BOOL && matches!(host.module.values[id.index()].op, Op::Phi(_)))
        .expect("header must contain lowered Ty::BOOL Op::Phi");
    let Op::Mem(a) = &host.module.values[st.index()].op else { panic!("expected Mem") };
    assert_eq!(a.guard, Some(bool_phi));
    assert!(host.module.values[st.index()].guard.is_none());
}

#[test]
fn lower_predicates_pixel_shader_falls_back_to_host_lane_bit() {
    let mut b = Build::ps(Width::W32);
    let addr = b.value(0, Ty::U64, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let p = b.value(0, Ty::BOOL, cmp_lt(k1, k2));
    let m = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p])));
    let lb = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m])));
    let val = b.value(0, Ty::U32, Op::Select { condition: lb, yes: k1, no: k2 });
    let st = b.effect(0, |a| {
        let mut op = global_store(a, addr, val);
        if let Op::Mem(mem) = &mut op {
            mem.lanes = ExecMask(m);
        }
        op
    });
    b.m.verify().unwrap();

    let old_values = b.m.values.len();
    let mut host = native_host(b, None);
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 0, &NO_UNIFORMITY, old_values);
    run(&mut host, &ctx).unwrap();

    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();
    assert_eq!(host.module.values[lb.index()].op, Op::Host(HostOp::LaneBit { mask: m, half: 0 }));
    let Op::Mem(a) = &host.module.values[st.index()].op else { panic!("expected Mem") };
    let g = a.guard.expect("PS Mem must have lowered guard");
    assert_eq!(host.module.values[g.index()].op, Op::Host(HostOp::LaneBit { mask: m, half: 0 }));
    assert!(host.module.values[st.index()].guard.is_none());
}

fn reachable_values(m: &Module, root: ValueId) -> Vec<ValueId> {
    let mut seen = FxSet::default();
    let mut stack = vec![root];
    let mut out = Vec::new();
    while let Some(v) = stack.pop() {
        if seen.insert(v) {
            out.push(v);
            m.values[v.index()].op.for_each_operand(|u| stack.push(u));
        }
    }
    out
}

fn reachable_bool_values(m: &Module, root: ValueId) -> Vec<ValueId> {
    let mut seen = FxSet::default();
    let mut stack = vec![root];
    let mut out = Vec::new();
    while let Some(v) = stack.pop() {
        if seen.insert(v) {
            out.push(v);
            if !matches!(m.values[v.index()].op, Op::Host(HostOp::LaneBit { .. })) {
                m.values[v.index()].op.for_each_operand(|u| stack.push(u));
            }
        }
    }
    out
}

fn high_mem_after(host: &HostModule, lo_eff: ValueId) -> ValueId {
    host.module
        .values
        .iter()
        .enumerate()
        .find_map(|(i, v)| {
            let id = ValueId(i as u32);
            matches!(&v.op, Op::Mem(a) if a.after == EffectId(lo_eff))
                .then_some(id)
        })
        .expect("high-half Mem chained after low-half Mem")
}

fn paired_shared_mem_case() -> (HostModule, ValueId, ValueId, ValueId, ValueId) {
    let mut b = Build::cs(Width::W64, [48, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k31 = b.value(0, Ty::U32, Op::Bits(31));
    let k40 = b.value(0, Ty::U32, Op::Bits(40));
    let p_hi_only = b.value(0, Ty::BOOL, cmp_lt(k31, lane));
    let p_lt40 = b.value(0, Ty::BOOL, cmp_lt(lane, k40));
    let b1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p_hi_only])));
    let b2 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p_lt40])));
    let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[b1, b2])));
    let cnt = b.value(0, Ty::U32, Op::Mask(MaskOp::Count, args(&[mask])));
    let lb = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mask])));
    let val = b.value(0, Ty::U32, Op::Select { condition: lb, yes: cnt, no: lane });
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let st = b.effect(0, |a| {
        let mut op = lds_store(a, slot, val);
        if let Op::Mem(m) = &mut op {
            m.lanes = ExecMask(mask);
        }
        op
    });
    let st_unmasked = b.effect(0, |a| lds_store(a, slot, lane));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let plan = WavePlan::seal(Wave.lower(clone_module(&b.m), paired(caps(Width::W32, true))).unwrap());
    assert_eq!(plan.execution().model, WaveModel::LanePairs);
    let mut host = lower(b.m, plan.execution(), plan.route()).unwrap();
    host.verify().unwrap();
    let old_values = host.module.values.len();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, old_values);
    run(&mut host, &ctx).unwrap();
    (host, st, st_unmasked, lb, val)
}

#[test]
fn lower_predicates_lane_pairs_respects_half_and_lane_exists() {
    let (host, st, st_unmasked, lb, val) = paired_shared_mem_case();
    assert!(host.lowering_meta.single_owner_values);
    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();
    assert!(!host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::LaneExists { .. }))));

    let st_hi = high_mem_after(&host, st);
    assert_eq!(host.origin_of(st).map(|o| o.owner), Some(SliceOwner::Slice(0)));
    assert_eq!(host.origin_of(st_hi).map(|o| o.owner), Some(SliceOwner::Slice(1)));
    let Op::Mem(a_lo) = &host.module.values[st.index()].op else { panic!("expected low Mem") };
    let pred_lo = a_lo.guard.expect("low-half LanePairs Mem must have lowered guard");
    let Op::Mem(a_hi) = &host.module.values[st_hi.index()].op else { panic!("expected high Mem") };
    let pred_hi = a_hi.guard.expect("high-half LanePairs Mem must have lowered guard");
    assert_ne!(pred_hi, pred_lo);
    assert_eq!(host.origin_of(pred_hi).map(|o| o.owner), Some(SliceOwner::Slice(1)));
    let hi_reach = reachable_bool_values(&host.module, pred_hi);
    assert!(hi_reach.iter().any(|&v| {
        matches!(host.module.values[v.index()].op, Op::Host(HostOp::LogicalIndex { half: 1 }))
    }));
    let lo_reach = reachable_bool_values(&host.module, pred_lo);
    assert!(!lo_reach.iter().any(|&v| {
        host.origin_of(v).is_some_and(|o| o.owner == SliceOwner::Slice(1))
            || matches!(host.module.values[v.index()].op, Op::Host(HostOp::LogicalIndex { half: 1 }))
    }));

    let st_unmasked_hi = high_mem_after(&host, st_unmasked);
    assert_eq!(host.origin_of(st_unmasked).map(|o| o.owner), Some(SliceOwner::Slice(0)));
    assert_eq!(host.origin_of(st_unmasked_hi).map(|o| o.owner), Some(SliceOwner::Slice(1)));
    let Op::Mem(au_lo) = &host.module.values[st_unmasked.index()].op else { panic!("expected low Mem") };
    let u_lo = au_lo.guard.expect("low-half unmasked Mem must have lowered guard");
    assert_eq!(host.module.values[u_lo.index()].op, Op::Bits(1));
    let Op::Mem(au_hi) = &host.module.values[st_unmasked_hi.index()].op else { panic!("expected high Mem") };
    let u_hi = au_hi.guard.expect("partial-WG high-half unmasked Mem must have lowered guard");
    assert!(reachable_values(&host.module, u_hi).iter().any(|&v| {
        matches!(host.module.values[v.index()].op, Op::Host(HostOp::LogicalIndex { half: 1 }))
    }));

    let Op::Select { condition: c_lo, .. } = host.module.values[val.index()].op else { panic!("expected Select") };
    assert_ne!(c_lo, lb);
    let Op::Select { condition: c_hi, .. } = host.module.values[host.high_of(val).index()].op else {
        panic!("expected high Select");
    };
    assert_ne!(c_hi, host.high_of(lb));
    assert_ne!(c_hi, c_lo);
    assert_eq!(host.origin_of(c_hi).map(|o| o.owner), Some(SliceOwner::Slice(1)));
}

#[test]
fn lower_predicates_h13_negative_invariants() {
    let mk_host = |flagged: bool, setup: fn(&mut Build, ValueId)| -> HostModule {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        setup(&mut b, k0);
        b.m.lds_bytes = 64;
        let mut h = native_host(b, Some([32, 1, 1]));
        h.lowering_meta.predicates_lowered = flagged;
        h
    };
    let bad_half = mk_host(false, |b, k0| {
        b.value(0, Ty::BOOL, Op::Host(HostOp::LaneBit { mask: ValueId(0), half: 1 }));
        b.effect(0, |a| lds_store(a, k0, k0));
    });
    assert!(bad_half.verify().is_err(), "HostOp::LaneBit half=1 outside LanePairs must fail verify");

    let bad_guard_ty = mk_host(false, |b, k0| {
        b.effect(0, |a| {
            let mut op = lds_store(a, k0, k0);
            if let Op::Mem(m) = &mut op {
                m.guard = Some(k0);
            }
            op
        });
    });
    assert!(bad_guard_ty.verify().is_err(), "non-BOOL Mem.guard must fail verify");

    let unflagged = mk_host(false, |b, k0| {
        b.effect(0, |a| lds_store(a, k0, k0));
    });
    assert!(verify_lowered_predicates(&unflagged).is_err(), "predicates_lowered == false must fail");

    let surviving_lb = mk_host(true, |b, k0| {
        b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
        b.effect(0, |a| lds_store(a, k0, k0));
    });
    assert!(verify_lowered_predicates(&surviving_lb).is_err(), "surviving MaskOp::LaneBit must fail");

    let surviving_vguard = mk_host(true, |b, k0| {
        let st = b.effect(0, |a| lds_store(a, k0, k0));
        b.m.values[st.index()].guard = Some(ExecMask(ValueId(0)));
    });
    assert!(verify_lowered_predicates(&surviving_vguard).is_err(), "surviving v.guard on Mem must fail");

    let (mut unlowered_mask, st_unlowered) = {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let (lid, k4) = (b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0))), b.value(0, Ty::U32, Op::Bits(4)));
        let p = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
        let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p])));
        let st = b.effect(0, |a| {
            let mut op = lds_store(a, k4, lid);
            if let Op::Mem(m) = &mut op { m.lanes = ExecMask(ballot); }
            op
        });
        b.m.lds_bytes = 64;
        let mut h = native_host(b, Some([32, 1, 1]));
        h.lowering_meta.predicates_lowered = true;
        (h, st)
    };
    assert!(verify_lowered_predicates(&unlowered_mask).is_err(), "unlowered non-implied mask must fail");
    unlowered_mask.mem_meta.mem_plan.insert(st_unlowered, MemEmitPlan { already_guarded: true, ..Default::default() });
    assert!(verify_lowered_predicates(&unlowered_mask).is_ok(), "already_guarded Mem must pass verify_lowered_predicates");

    let (mut paired_host, st, pred_lo, pred_hi) = {
        let mut b = Build::cs(Width::W64, [48, 1, 1]);
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        let pred_lo = b.value(0, Ty::BOOL, Op::Bits(1));
        let pred_hi = b.value(0, Ty::BOOL, Op::Bits(1));
        let st = b.effect(0, |a| {
            let mut op = lds_store(a, k0, k0);
            if let Op::Mem(m) = &mut op { m.guard = Some(pred_lo); }
            op
        });
        b.m.lds_bytes = 64;
        let n = b.m.values.len();
        let mut half_origin = vec![HalfOrigin { guest: None, owner: SliceOwner::Shared }; n];
        half_origin[pred_lo.index()].owner = SliceOwner::Slice(0);
        half_origin[pred_hi.index()].owner = SliceOwner::Slice(1);
        let mut high_twin = FxMap::default();
        high_twin.insert(pred_lo, pred_hi);
        let mut h = HostModule {
            module: b.m, width: Width::W32, model: WaveModel::LanePairs, physical: Some([32, 1, 1]),
            chunks: 1, converges: true, scratch: None,
            lowered_rendezvous: Vec::new(), lowered_rendezvous_loops: Vec::new(), half_origin,
            high_twin, lowered_serial_stores: Vec::new(), lowered_serial_atomics: Vec::new(),
            mem_meta: Default::default(), lowering_meta: Default::default(),
        };
        h.lowering_meta.predicates_lowered = true;
        (h, st, pred_lo, pred_hi)
    };
    verify_lowered_predicates(&paired_host).unwrap();
    paired_host.high_twin.remove(&pred_lo).expect("high twin");
    assert!(verify_lowered_predicates(&paired_host).is_err(), "missing high twin on shared Mem guard must fail");
    if let Op::Mem(a) = &mut paired_host.module.values[st.index()].op { a.guard = Some(pred_hi); }
    assert!(verify_lowered_predicates(&paired_host).is_err(), "high-slice guard on shared Mem must fail");
}

#[test]
fn lower_predicates_handles_io_guards_and_negative_invariants() {
    let mut b = Build::ps(Width::W32);
    let (k1, k2) = (b.value(0, Ty::U32, Op::Bits(1)), b.value(0, Ty::U32, Op::Bits(2)));
    let p = b.value(0, Ty::BOOL, cmp_lt(k1, k2));
    let m = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p])));
    let kill = b.effect(0, |after| Op::Io(Box::new(IoAccess { after, op: IoOp::Kill { condition: Some(p) }, lanes: ExecMask(ValueId(0)), guard: None })));
    let demote = b.effect(0, |after| Op::Io(Box::new(IoAccess { after, op: IoOp::Demote, lanes: ExecMask(m), guard: None })));
    let exp_uncond = b.effect(0, |a| export(a, k1));
    let exp_pred = b.effect(0, |a| {
        let mut op = export(a, k2);
        if let Op::Io(io) = &mut op { io.lanes = ExecMask(m); }
        op
    });
    b.m.values[exp_pred.index()].guard = Some(ExecMask(m));
    b.m.verify().unwrap();

    let mut host = native_host(b, None);
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 0, &NO_UNIFORMITY, host.module.values.len());
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();

    let io_guard = |h: &HostModule, id: ValueId| match &h.module.values[id.index()].op {
        Op::Io(io) => io.guard,
        _ => panic!("expected Op::Io"),
    };
    assert!(io_guard(&host, exp_uncond).is_none());
    let g_kill = io_guard(&host, kill).expect("kill must have lowered guard");
    assert_eq!(host.module.values[g_kill.index()].op, Op::Host(HostOp::LaneBit { mask: ValueId(0), half: 0 }));
    let g_demote = io_guard(&host, demote).expect("demote must have lowered guard");
    assert_eq!(host.module.values[g_demote.index()].op, Op::Host(HostOp::LaneBit { mask: m, half: 0 }));
    assert_eq!(io_guard(&host, exp_pred), Some(g_demote));
    assert!(host.module.values[exp_pred.index()].guard.is_none());

    if let Op::Io(io) = &mut host.module.values[exp_pred.index()].op { io.guard = None; }
    assert!(verify_lowered_predicates(&host).is_err(), "missing io.guard for non-implied Io must fail");
    if let Op::Io(io) = &mut host.module.values[exp_pred.index()].op { io.guard = Some(k1); }
    assert!(verify_lowered_predicates(&host).is_err(), "non-BOOL io.guard must fail");
    if let Op::Io(io) = &mut host.module.values[exp_pred.index()].op { io.guard = Some(g_demote); }
    host.module.values[exp_pred.index()].guard = Some(ExecMask(m));
    assert!(verify_lowered_predicates(&host).is_err(), "surviving v.guard on Io must fail");
    host.module.values[exp_pred.index()].guard = None;
    verify_lowered_predicates(&host).unwrap();
}

#[test]
fn lower_predicates_single_owner_lane_pairs_and_host_lane_bit() {
    let plan = {
        let mut p = Build::cs(Width::W64, [48, 1, 1]);
        let lane = p.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k40 = p.value(0, Ty::U32, Op::Bits(40));
        let cond = p.value(0, Ty::BOOL, cmp_lt(lane, k40));
        let mask = p.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[cond])));
        let cnt = p.value(0, Ty::U32, Op::Mask(MaskOp::Count, args(&[mask])));
        let two = p.value(0, Ty::U32, Op::Bits(2));
        let slot = p.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        p.effect(0, |a| lds_store(a, slot, cnt));
        p.m.lds_bytes = 256;
        WavePlan::seal(Wave.lower(p.m, paired(caps(Width::W32, true))).unwrap())
    };
    assert_eq!(plan.execution().model, WaveModel::LanePairs);

    let mut b = Build::new(HwStage::Ms, Width::W64, Some([48, 1, 1]));
    b.m.interface.mesh = Some((64, 64, 1));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let p = b.value(0, Ty::BOOL, cmp_lt(user, k4));
    let sb = b.value(0, Ty::V(crate::v2::ir::Scalar::U32, 4), Op::Host(HostOp::SubgroupBallot { pred: p }));
    let bl = b.value(0, Ty::U32, Op::Extract { value: sb, index: 0 });
    let pair64 = b.value(0, Ty::U64, Op::Compose(vec![bl, bl]));
    let m_ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[pair64])));
    let word64 = b.value(0, Ty::U64, Op::Bits(0x5555));
    let m_word = b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[word64])));
    let lb_lo = b.value(0, Ty::BOOL, Op::Host(HostOp::LaneBit { mask: m_ballot, half: 0 }));
    let lb_hi = b.value(0, Ty::BOOL, Op::Host(HostOp::LaneBit { mask: m_ballot, half: 1 }));
    let lb_word = b.value(0, Ty::BOOL, Op::Host(HostOp::LaneBit { mask: m_word, half: 1 }));
    let sel_lo = b.value(0, Ty::U32, Op::Select { condition: lb_lo, yes: user, no: k4 });
    let sel_hi = b.value(0, Ty::U32, Op::Select { condition: lb_hi, yes: user, no: k4 });
    let sel_word = b.value(0, Ty::U32, Op::Select { condition: lb_word, yes: user, no: k4 });
    let idx1 = b.value(0, Ty::U32, Op::Host(HostOp::LogicalIndex { half: 1 }));
    let k48 = b.value(0, Ty::U32, Op::Bits(48));
    let pre_guard = b.value(0, Ty::BOOL, cmp_lt(idx1, k48));
    let st_pre = b.effect(0, |a| {
        let mut op = lds_store(a, k4, sel_hi);
        if let Op::Mem(m) = &mut op { m.guard = Some(pre_guard); }
        op
    });
    b.m.values[st_pre.index()].guard = Some(ExecMask(ValueId(0)));
    let kill_hi = b.effect(0, |after| Op::Io(Box::new(IoAccess {
        after, op: IoOp::Kill { condition: Some(pre_guard) }, lanes: ExecMask(ValueId(0)), guard: None,
    })));
    let demote_hi = b.effect(0, |after| Op::Io(Box::new(IoAccess {
        after, op: IoOp::Demote, lanes: ExecMask(ValueId(0)), guard: None,
    })));
    let exp_blk = b.block();
    let merge = b.block();
    b.branch(0, pre_guard, exp_blk, merge);
    b.effect_phi(exp_blk);
    let mesh_exp = b.effect(exp_blk, |after| Op::Io(Box::new(IoAccess {
        after,
        op: IoOp::Export {
            target: ExportTarget::Pos(0),
            format: ExportFormat::Full32,
            data: vec![sel_word; 4],
            channels: 0xf,
            done: true,
            valid_mask: false,
            slot: Some(idx1),
        },
        lanes: ExecMask(ValueId(0)),
        guard: Some(pre_guard),
    })));
    b.jump(exp_blk, merge);
    b.effect_phi(merge);
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(exp_blk))],
            no: Vec::new(),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let n = b.m.values.len();
    let mut half_origin = vec![HalfOrigin { guest: None, owner: SliceOwner::Shared }; n];
    for id in [lb_lo, sel_lo] {
        half_origin[id.index()].owner = SliceOwner::Slice(0);
    }
    for id in [lb_hi, lb_word, sel_hi, sel_word, idx1, pre_guard, st_pre, kill_hi, demote_hi, mesh_exp] {
        half_origin[id.index()].owner = SliceOwner::Slice(1);
    }
    let mut host = HostModule {
        module: b.m, width: Width::W32, model: WaveModel::LanePairs, physical: plan.execution().physical,
        chunks: 1, converges: true, scratch: None,
        lowered_rendezvous: Vec::new(), lowered_rendezvous_loops: Vec::new(), half_origin,
        high_twin: FxMap::default(), lowered_serial_stores: Vec::new(), lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(), lowering_meta: Default::default(),
    };
    host.lowering_meta.single_owner_values = true;
    host.verify().unwrap();

    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, n);
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();

    assert!(!host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::LaneExists { .. }))));
    let Op::Select { condition: c_lo, .. } = host.module.values[sel_lo.index()].op else { panic!("expected Select") };
    assert_eq!(c_lo, p);
    let Op::Select { condition: c_hi, .. } = host.module.values[sel_hi.index()].op else { panic!("expected Select") };
    assert_ne!(c_hi, lb_hi);
    assert!(reachable_values(&host.module, c_hi).iter().any(|&v| {
        matches!(host.module.values[v.index()].op, Op::Host(HostOp::LogicalIndex { half: 1 }))
    }));
    let Op::Select { condition: c_word, .. } = host.module.values[sel_word.index()].op else { panic!("expected Select") };
    assert_eq!(c_word, lb_word);
    assert_eq!(host.module.values[lb_word.index()].op, Op::Host(HostOp::LaneBit { mask: m_word, half: 1 }));
    let Op::Mem(a) = &host.module.values[st_pre.index()].op else { panic!("expected Mem") };
    assert_eq!(a.guard, Some(pre_guard));
    assert!(host.module.values[st_pre.index()].guard.is_none());
    let io_guard = |h: &HostModule, id: ValueId| match &h.module.values[id.index()].op {
        Op::Io(io) => io.guard,
        _ => panic!("expected Op::Io"),
    };
    assert!(io_guard(&host, kill_hi).is_none());
    assert_eq!(io_guard(&host, mesh_exp), Some(pre_guard));
    let g_demote = io_guard(&host, demote_hi).expect("demote_hi must have lowered guard");
    assert!(reachable_values(&host.module, g_demote).iter().any(|&v| {
        matches!(host.module.values[v.index()].op, Op::Host(HostOp::LogicalIndex { half: 1 }))
    }));

    host.module.values[lb_lo.index()].op = Op::Host(HostOp::LaneExists { half: 0 });
    assert!(verify_lowered_predicates(&host).is_err(), "HostOp::LaneExists must fail single-owner verify");
}

#[test]
fn lower_predicates_chains_multiple_lane_bits_with_batched_subst() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let k12 = b.value(0, Ty::U32, Op::Bits(12));
    let p1 = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let p2 = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let p3 = b.value(0, Ty::BOOL, cmp_lt(lid, k12));
    let m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p1])));
    let lb1 = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m1])));
    let m2 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lb1])));
    let m_p2 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p2])));
    let m3 = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m2, m_p2])));
    let lb2 = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m3])));
    let m_p3 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p3])));
    let m4 = b.value(0, Ty::Mask, Op::Select { condition: lb2, yes: m3, no: m_p3 });
    let lb3 = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m4])));
    let val = b.value(0, Ty::U32, Op::Select { condition: lb3, yes: lid, no: k4 });
    let st = b.effect(0, |a| {
        let mut op = lds_store(a, k4, val);
        if let Op::Mem(m) = &mut op {
            m.lanes = ExecMask(m4);
        }
        op
    });
    b.m.values[st.index()].guard = Some(ExecMask(m2));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let old_values = b.m.values.len();
    let mut host = native_host(b, Some([32, 1, 1]));
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, old_values);
    run(&mut host, &ctx).unwrap();

    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();
    assert_eq!(host.module.values[m2.index()].op, Op::Mask(MaskOp::Ballot, args(&[p1])));
    let Op::Select { condition, .. } = host.module.values[val.index()].op else { panic!("expected Select") };
    assert_eq!(host.module.values[condition.index()].ty, Ty::BOOL);
    let cond_reach = reachable_values(&host.module, condition);
    for lb in [lb1, lb2, lb3] {
        assert!(!cond_reach.contains(&lb));
    }
    for p in [p1, p2, p3] {
        assert!(cond_reach.contains(&p));
    }
    let Op::Mem(a) = &host.module.values[st.index()].op else { panic!("expected Mem") };
    let pred = a.guard.expect("Mem must have lowered guard");
    assert!(host.module.values[st.index()].guard.is_none());
    let pred_reach = reachable_values(&host.module, pred);
    for lb in [lb1, lb2, lb3] {
        assert!(!pred_reach.contains(&lb));
    }
    for p in [p1, p2, p3] {
        assert!(pred_reach.contains(&p));
    }
}

#[test]
fn lower_predicates_elides_trivial_bool_phi_in_materialize_join() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let p = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let cond = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let then_blk = b.block();
    let else_blk = b.block();
    let merge = b.block();
    let hdr = b.block();
    let cont = b.block();
    let exit_blk = b.block();

    b.branch(0, cond, then_blk, else_blk);
    b.effect_phi(then_blk);
    let m_yes = b.value(then_blk, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p])));
    b.jump(then_blk, merge);

    b.effect_phi(else_blk);
    let m_no = b.value(else_blk, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p])));
    let full_mask = b.value(else_blk, Ty::Mask, Op::Bits(u64::from(u32::MAX)));
    b.jump(else_blk, merge);

    b.effect_phi(merge);
    let m_phi = b.phi(merge, Ty::Mask);
    let m_const_phi = b.phi(merge, Ty::Mask);
    b.set_phi(m_phi, vec![(edge_id(then_blk, 0), m_yes), (edge_id(else_blk, 0), m_no)]);
    b.set_phi(m_const_phi, vec![(edge_id(then_blk, 0), ValueId(0)), (edge_id(else_blk, 0), full_mask)]);
    let lb = b.value(merge, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m_phi])));
    let sel = b.value(merge, Ty::U32, Op::Select { condition: lb, yes: lid, no: k4 });
    let st1 = b.effect(merge, |a| {
        let mut op = lds_store(a, k4, sel);
        if let Op::Mem(m) = &mut op {
            m.lanes = ExecMask(m_phi);
        }
        op
    });
    let st2 = b.effect(merge, |a| {
        let mut op = lds_store(a, k8, sel);
        if let Op::Mem(m) = &mut op {
            m.lanes = ExecMask(m_const_phi);
        }
        op
    });
    b.jump(merge, hdr);

    b.effect_phi(hdr);
    let m_loop = b.phi(hdr, Ty::Mask);
    let st_loop = b.effect(hdr, |a| {
        let mut op = lds_store(a, k4, lid);
        if let Op::Mem(m) = &mut op {
            m.lanes = ExecMask(m_loop);
        }
        op
    });
    b.branch(hdr, p, cont, exit_blk);
    b.effect_phi(cont);
    b.m.blocks[cont].terminator = Terminator::Continue(Edge { to: BlockId(hdr), exec: ExecMask(ValueId(0)) });
    b.effect_phi(exit_blk);
    b.set_phi(m_loop, vec![(edge_id(merge, 0), m_phi), (edge_id(cont, 0), m_loop)]);
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(then_blk))],
            no: vec![StructuredNode::Block(BlockId(else_blk))],
            merge: BlockId(merge),
        },
        StructuredNode::Block(BlockId(merge)),
        StructuredNode::Loop {
            header: BlockId(hdr),
            body: vec![StructuredNode::Continue(BlockId(cont))],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(exit_blk),
        },
        StructuredNode::Return(BlockId(exit_blk)),
    ];
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let old_values = b.m.values.len();
    let mut host = native_host(b, Some([32, 1, 1]));
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, old_values);
    run(&mut host, &ctx).unwrap();

    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();
    let Op::Select { condition, .. } = host.module.values[sel.index()].op else { panic!("expected Select") };
    assert_eq!(condition, p);
    let Op::Mem(a1) = &host.module.values[st1.index()].op else { panic!("expected Mem") };
    assert_eq!(a1.guard, Some(p));
    let Op::Mem(a2) = &host.module.values[st2.index()].op else { panic!("expected Mem") };
    let g2 = a2.guard.expect("const-phi Mem must have lowered guard");
    assert_eq!(host.module.values[g2.index()].op, Op::Bits(1));
    let Op::Mem(al) = &host.module.values[st_loop.index()].op else { panic!("expected Mem") };
    assert_eq!(al.guard, Some(p));
    for g in [p, g2] {
        assert!(!reachable_values(&host.module, g).iter().any(|&v| matches!(host.module.values[v.index()].op, Op::Phi(_))));
    }
}

#[test]
fn lower_predicates_preserves_lane_bits_only_on_lane_consumer_slices() {
    let mut b = Build::cs(Width::W32, [40, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let k12 = b.value(0, Ty::U32, Op::Bits(12));
    let p_lane = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let p_unrel = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let p_mem = b.value(0, Ty::BOOL, cmp_lt(lid, k12));
    let m_lane = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p_lane])));
    let m_unrel = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p_unrel])));
    let m_mem = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p_mem])));

    let then_blk = b.block();
    let else_blk = b.block();
    let merge = b.block();
    b.branch(0, p_lane, then_blk, else_blk);

    b.effect_phi(then_blk);
    let lb_exec = b.value(then_blk, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
    let v_then = b.value(then_blk, Ty::U32, Op::Select { condition: lb_exec, yes: lid, no: k4 });
    b.jump(then_blk, merge);

    b.effect_phi(else_blk);
    let lb_chain = b.value(else_blk, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m_lane])));
    let v_else = b.value(else_blk, Ty::U32, Op::Select { condition: lb_chain, yes: k8, no: k4 });
    b.jump(else_blk, merge);

    b.effect_phi(merge);
    let phi_v = b.phi(merge, Ty::U32);
    b.set_phi(phi_v, vec![(edge_id(then_blk, 0), v_then), (edge_id(else_blk, 0), v_else)]);
    let lane_read = b.value(merge, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[phi_v])));

    let lb_mem = b.value(merge, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m_mem])));
    let addr_mem = b.value(merge, Ty::U32, Op::Select { condition: lb_mem, yes: k4, no: k8 });
    let ld = b.effect(merge, |a| lds_load(a, addr_mem));
    let loaded = b.value(merge, Ty::U32, Op::Loaded(EffectId(ld)));
    let lane_loaded = b.value(merge, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[loaded])));

    let lb_unrel = b.value(merge, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m_unrel])));
    let unrel_sel = b.value(merge, Ty::U32, Op::Select { condition: lb_unrel, yes: lane_read, no: lane_loaded });
    let st = b.effect(merge, |a| {
        let mut op = lds_store(a, k4, unrel_sel);
        if let Op::Mem(m) = &mut op {
            m.lanes = ExecMask(m_unrel);
        }
        op
    });
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(then_blk))],
            no: vec![StructuredNode::Block(BlockId(else_blk))],
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let old_values = b.m.values.len();
    let mut host = native_host(b, Some([40, 1, 1]));
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, old_values);
    run(&mut host, &ctx).unwrap();

    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();

    assert_eq!(host.module.values[lb_exec.index()].op, Op::Host(HostOp::LaneBit { mask: ValueId(0), half: 0 }));
    assert_eq!(host.module.values[lb_chain.index()].op, Op::Host(HostOp::LaneBit { mask: m_lane, half: 0 }));
    let Op::Select { condition: c_then, .. } = host.module.values[v_then.index()].op else { panic!("expected Select") };
    assert_eq!(c_then, lb_exec);
    let Op::Select { condition: c_else, .. } = host.module.values[v_else.index()].op else { panic!("expected Select") };
    assert_eq!(c_else, lb_chain);

    let Op::Select { condition: c_unrel, .. } = host.module.values[unrel_sel.index()].op else { panic!("expected Select") };
    assert_eq!(c_unrel, p_unrel);
    let Op::Mem(a) = &host.module.values[st.index()].op else { panic!("expected Mem") };
    assert_eq!(a.guard, Some(p_unrel));

    // Backward slice stops at Loaded/Mem, so `lb_mem` is not preserved and folds to `p_mem`.
    let Op::Select { condition: c_mem, .. } = host.module.values[addr_mem.index()].op else { panic!("expected Select") };
    assert_eq!(c_mem, p_mem);
}

#[test]
fn partial_compute_wave_consumer_select_lane_bit_preserves_dead_when_empty_proof() {
    use crate::v2::emit_spirv::Emitter;

    for nested_wider_select in [false, true] {
        let mut b = Build::cs(Width::W32, [40, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        let k1 = b.value(0, Ty::U32, Op::Bits(1));
        let k4 = b.value(0, Ty::U32, Op::Bits(4));
        let k8 = b.value(0, Ty::U32, Op::Bits(8));
        let p = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
        let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p])));
        let s = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
        let lane = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[s])));
        let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lid, lane])));
        let payload = if nested_wider_select {
            // `t` can hold lanes outside `s`, so `dead_when_empty` must walk past the inner
            // `Select(LaneBit(t), read, 0)` and rely on the outer `LaneBit(s)` witness.
            let pt = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
            let bt = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pt])));
            let t = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bt])));
            let lb_t = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[t])));
            let inner = b.value(0, Ty::U32, Op::Select { condition: lb_t, yes: read, no: k0 });
            b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[inner, k1])))
        } else {
            read
        };
        let lb_s = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[s])));
        let guarded = b.value(0, Ty::U32, Op::Select { condition: lb_s, yes: payload, no: k0 });
        b.effect(0, |a| lds_store(a, k0, guarded));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();

        let plan = WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, true))).unwrap_or_else(|e| {
            panic!("nested_wider_select={nested_wider_select}: Select(LaneBit(s), ..., 0) lost dead_when_empty proof: {e:?}")
        }));
        plan.host().verify().unwrap();
        let enc = plan.emit(&Emitter).expect("emit valid SPIR-V");
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.view().words, "vulkan1.3").expect("spirv-val");
        }
    }
}

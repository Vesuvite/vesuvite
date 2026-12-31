use super::*;
use crate::ResourceType;
use crate::v2::contracts::{WaveLowering, WavePlan};
use crate::v2::ir::{
    BarrierScope, DescKind, DppCtrl, FxSet, Input, IoOp, MemOp, QuadPerm, ResourceProvenance,
    TableBounds,
};
use crate::v2::wave::Wave;
use crate::v2::wave::build::*;
use crate::v2::wave::dependence::{WwmStep, wwm_reduction};
use crate::v2::wave::lower::lane_pairs::verify_single_owner_postconditions;

fn lower_host(m: Module, pair_lanes: bool) -> (HostModule, Option<PairPlan>, BarrierPlan) {
    let mut target = caps(Width::W32, true);
    target.zero_init_workgroup_memory = true;
    let mut o = options(target);
    o.pair_lanes = pair_lanes;
    let plan = WavePlan::seal(Wave.lower(on_records(m), o).unwrap());
    let pairs = plan.guest_route().pairs.clone();
    let barriers = plan.guest_route().barriers.clone();
    (
        super::super::lower(
            super::super::clone_module(plan.guest()),
            plan.guest_execution(),
            plan.guest_route(),
        )
        .unwrap(),
        pairs,
        barriers,
    )
}

fn eval_div(n: u32, d: u32) -> u32 {
    match plan_udiv_const(d) {
        ConstDiv::One => n,
        ConstDiv::Shift(s) => n >> s,
        ConstDiv::MulShift { magic, shift } => (((u64::from(n) * u64::from(magic)) >> 32) as u32) >> shift,
        ConstDiv::MulAddShift { magic_lo, shift_minus_one } => {
            let t = ((u64::from(n) * u64::from(magic_lo)) >> 32) as u32;
            (((n - t) >> 1) + t) >> shift_minus_one
        }
    }
}

#[test]
fn const_udiv_plan_is_exact_across_divisors() {
    for d in [1u32, 2, 3, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 48, 64, 96, 100, 128, 255, 256, 1024] {
        for &n in &[0u32, 1, d.saturating_sub(1), d, d.saturating_add(1), d.saturating_mul(2).saturating_sub(1), 65535, u32::MAX - 1, u32::MAX] {
            assert_eq!(eval_div(n, d), n / d, "n={n} d={d}");
        }
    }
}

#[test]
fn class_a_vote_any_lowers_ballot_and_masked_ballot_to_subgroup_any_bool() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k5 = b.value(0, Ty::U32, Op::Bits(5));
    let p = b.value(0, Ty::BOOL, cmp_lt(lid, k5));
    let bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p])));
    let any1 = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[bal])));
    let masked = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bal])));
    let any2 = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[masked])));
    let sel1 = b.value(0, Ty::U32, Op::Select { condition: any1, yes: lid, no: k5 });
    let sel2 = b.value(0, Ty::U32, Op::Select { condition: any2, yes: sel1, no: k5 });
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    b.effect(0, |a| lds_store(a, zero, sel2));
    b.m.lds_bytes = 64;
    b.m.verify().unwrap();

    let (mut host, _, _) = lower_host(b.m, false);
    assert_eq!(host.model, WaveModel::Native(Width::W32));
    assert!(host.lowering_meta.single_owner_values);
    assert!(!lower_post_seal_reductions(&mut host).unwrap());
    assert!(lower_post_seal_vote_any(&mut host).unwrap());
    assert!(matches!(host.module.values[any1.index()].op, Op::Host(HostOp::SubgroupAnyBool { pred }) if pred == p));
    assert!(matches!(host.module.values[any2.index()].op, Op::Host(HostOp::SubgroupAnyBool { .. })));
    assert!(host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::LaneBit { half: 0, .. }))));
    host.verify().unwrap();
}

#[test]
fn class_b_reductions_lower_to_subgroup_reduce_on_native_w32() {
    let steps = [
        WwmStep::Dpp16(DppCtrl::Quad(QuadPerm([1, 0, 3, 2]))),
        WwmStep::Dpp16(DppCtrl::Quad(QuadPerm([2, 3, 0, 1]))),
        WwmStep::Dpp8([4, 5, 6, 7, 0, 1, 2, 3]),
        WwmStep::Dpp16(DppCtrl::RowRor(8)),
        WwmStep::Permlanex16,
    ];
    let (m, _, read) = wwm_reduction(IntOp::Add, 0, true, &steps);
    assert!(dependence::reductions(&m).contains_key(&read));
    let (mut host, _, _) = lower_host(m, false);
    assert!(host.converges);
    assert!(host.lowering_meta.single_owner_values);
    assert!(lower_post_seal_reductions(&mut host).unwrap());
    assert!(!lower_post_seal_vote_any(&mut host).unwrap());
    assert!(host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::SubgroupReduce { op: IntOp::Add, .. }))));
    host.verify().unwrap();
}

#[test]
fn class_c_leader_broadcast_lowers_with_logical_index_and_workgroup_barriers() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let idx = b.value(0, Ty::U32, Op::Bits(0));
    let desc = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table {
        slot: 1, index: idx, kind: ResourceType::Uav, bounds: TableBounds::Static(1),
    }));
    let load = b.effect(0, |a| buffer_load(a, desc, zero, ValueId(0), false));
    let val = b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
    let eq0 = b.value(0, Ty::BOOL, cmp_eq(val, zero));
    let bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq0])));
    let active = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bal])));
    let cond = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[active])));
    let yes = b.block();
    let merge = b.block();
    b.branch(0, cond, yes, merge);
    b.effect_phi(yes);
    b.effect(yes, barrier);
    b.jump(yes, merge);
    b.effect_phi(merge);
    b.effect(merge, |a| {
        let Op::Mem(mut st) = buffer_load(a, desc, zero, ValueId(0), false) else { unreachable!() };
        st.op = MemOp::Store;
        st.data = args(&[lid]);
        st.result = None;
        Op::Mem(st)
    });
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(yes))], no: Vec::new(), merge: BlockId(merge) },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.verify().unwrap();

    let (host, pairs, barriers) = lower_host(b.m, true);
    let bcasts = barriers.broadcast_loads(&host.module);
    assert!(bcasts.contains(&load), "UAV read-before-write must be planned as a leader broadcast");
    assert!(host.lowering_meta.single_owner_values);
    assert!(host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::LeaderBroadcastStore { slot: 0, .. }))));
    assert!(host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::LeaderBroadcastLoad { slot: 0, .. }))));
    assert!(host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::LogicalIndex { half: 0 }))));
    verify_single_owner_postconditions(&host, pairs.as_ref(), &FxSet::default(), &bcasts).unwrap();
}

#[test]
fn class_c_looped_broadcast_emits_two_workgroup_barriers_and_non_pow2_local_ids_verify() {
    let mut b = Build::cs(Width::W64, [12, 16, 1]);
    let lx = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let ly = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(1)));
    let lz = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(2)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let limit = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let desc = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table {
        slot: 1, index: zero, kind: ResourceType::Uav, bounds: TableBounds::Static(1),
    }));
    let hdr = b.block();
    let body = b.block();
    let yes = b.block();
    let latch = b.block();
    let exit = b.block();
    b.jump(0, hdr);
    b.effect_phi(hdr);
    let iv = b.phi(hdr, Ty::U32);
    let keep = b.value(hdr, Ty::BOOL, cmp_lt(iv, limit));
    b.branch(hdr, keep, body, exit);
    b.effect_phi(body);
    let load = b.effect(body, |a| buffer_load(a, desc, zero, ValueId(0), false));
    let val = b.value(body, Ty::U32, Op::Loaded(EffectId(load)));
    let cond = b.value(body, Ty::BOOL, cmp_eq(val, zero));
    b.branch(body, cond, yes, latch);
    b.effect_phi(yes);
    b.effect(yes, barrier);
    b.jump(yes, latch);
    b.effect_phi(latch);
    let next = b.value(latch, Ty::U32, Op::Int(IntOp::Add, args(&[iv, one])));
    b.m.blocks[latch].terminator = Terminator::Continue(Edge { to: BlockId(hdr), exec: ExecMask(ValueId(0)) });
    b.effect_phi(exit);
    let first = b.value(exit, Ty::U32, Op::Lane(crate::v2::ir::LaneOp::ReadFirst, args(&[lx])));
    let s1 = b.value(exit, Ty::U32, Op::Int(IntOp::Add, args(&[first, ly])));
    let s2 = b.value(exit, Ty::U32, Op::Int(IntOp::Add, args(&[s1, lz])));
    b.effect(exit, |a| {
        let Op::Mem(mut st) = buffer_load(a, desc, zero, ValueId(0), false) else { unreachable!() };
        st.op = MemOp::Store;
        st.data = args(&[s2]);
        st.result = None;
        Op::Mem(st)
    });
    b.set_phi(iv, vec![(edge_id(0, 0), zero), (edge_id(latch, 0), next)]);
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(hdr),
            body: vec![
                StructuredNode::If { header: BlockId(body), yes: vec![StructuredNode::Block(BlockId(yes))], no: Vec::new(), merge: BlockId(latch) },
                StructuredNode::Continue(BlockId(latch)),
            ],
            exit: Vec::new(),
            continuing: BlockId(latch),
            merge: BlockId(exit),
        },
        StructuredNode::Return(BlockId(exit)),
    ];
    b.m.verify().unwrap();

    let (host, _, barriers) = lower_host(b.m, true);
    assert_eq!(barriers.fences(&host.module).get(&load), Some(&2));
    let guest_bars = host.module.values.iter().filter(|v| matches!(&v.op, Op::Io(io) if matches!(io.op, IoOp::Barrier { scope: BarrierScope::Workgroup }))).count();
    let host_bars = host.module.values.iter().filter(|v| matches!(v.op, Op::Host(HostOp::WorkgroupBarrier { slot: None, scope: HostScope::Workgroup, .. }))).count();
    assert_eq!(guest_bars, 1, "1 guest barrier");
    assert_eq!(host_bars, 2, "2 looped leader-broadcast host workgroup barriers");
    assert!(host.module.values.iter().any(|v| matches!(v.op, Op::Int(IntOp::MulHi { signed: false }, _))));
    assert!(!host.module.values.iter().any(|v| matches!(v.op, Op::Sys(SysValue::LocalId(_)))));
    host.verify().unwrap();
}

#[test]
fn end_to_end_lane_pairs_single_owner_pipeline_and_wave0_lane_exists() {
    let mut b = Build::cs(Width::W64, [96, 1, 1]);
    let lid_x = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let wave_id = b.value(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
    let ginfo = b.value(0, Ty::U32, Op::Sys(SysValue::GroupInfo));
    let u0 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid_x, u0));
    let bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred])));
    let launch = b.value(0, Ty::Mask, Op::Mask(MaskOp::Launch, args(&[])));
    let combined = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[bal, launch])));
    let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[combined])));
    let mb_lo = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: false }, args(&[combined, zero])));
    let mb_hi = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: true }, args(&[combined, mb_lo])));
    let sel = b.value(0, Ty::U32, Op::Select { condition: bit, yes: mb_hi, no: wave_id });
    let mix = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sel, ginfo])));
    let add = b.effect(0, |a| lds_atomic_add(a, zero, mix));
    let old = b.value(0, Ty::U32, Op::Loaded(EffectId(add)));
    let off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid_x, k2])));
    let ld = b.effect(0, |a| lds_load(a, off));
    let lv = b.value(0, Ty::U32, Op::Loaded(EffectId(ld)));
    let out = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[old, lv])));
    b.effect(0, |a| lds_store(a, off, out));
    b.m.lds_bytes = 512;
    b.m.verify().unwrap();

    let (host, pairs, barriers) = lower_host(b.m, true);
    let pairs = pairs.unwrap();
    let coalesced_set: FxSet<ValueId> = pairs.coalesced.iter().copied().collect();
    let bcasts = barriers.broadcast_loads(&host.module);

    assert!(host.lowering_meta.single_owner_values);
    assert!(host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::LogicalIndex { half: 1 }))));
    assert!(host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::GuestLaneId { half: 1 }))));
    assert!(!host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::LaneExists { .. }))));
    assert!(!host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::PairBallot { .. }))));
    assert!(!host.module.values.iter().any(|v| matches!(v.op, Op::Mask(MaskOp::LaneBit | MaskOp::Mbcnt { .. } | MaskOp::Launch, _))));

    verify_single_owner_postconditions(&host, Some(&pairs), &coalesced_set, &bcasts).unwrap();
}

#[test]
fn negative_verifier_rejects_half1_on_native_and_reduce_without_convergence() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    b.effect(0, |a| lds_store(a, zero, lid));
    b.m.lds_bytes = 64;
    b.m.verify().unwrap();

    let (mut host, _, _) = lower_host(b.m, false);
    host.module.values[lid.index()].op = Op::Host(HostOp::LogicalIndex { half: 1 });
    assert!(host.verify().is_err(), "half: 1 on Native must be rejected");

    host.module.values[lid.index()].op = Op::Host(HostOp::SubgroupReduce { op: IntOp::Add, value: zero });
    host.converges = false;
    assert!(host.verify().is_err(), "SubgroupReduce with converges == false must be rejected");
}

#[test]
fn entry_block_linear_pass_lowers_multiple_sys_and_lane_pair_masks() {
    let mut b = Build::cs(Width::W64, [20, 4, 1]);
    let lx = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let ly = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(1)));
    let lz = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(2)));
    let wave_id = b.value(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
    let ginfo = b.value(0, Ty::U32, Op::Sys(SysValue::GroupInfo));
    let u0 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let p1 = b.value(0, Ty::BOOL, cmp_lt(lx, u0));
    let p2 = b.value(0, Ty::BOOL, cmp_lt(ly, u0));
    let bal1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p1])));
    let bal2 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p2])));
    let launch = b.value(0, Ty::Mask, Op::Mask(MaskOp::Launch, args(&[])));
    let m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[bal1, launch])));
    let m2 = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[bal2, m1])));
    let bit1 = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m1])));
    let bit2 = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m2])));
    let mb_lo = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: false }, args(&[m2, zero])));
    let mb_hi = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: true }, args(&[m2, mb_lo])));
    let sel1 = b.value(0, Ty::U32, Op::Select { condition: bit1, yes: mb_hi, no: wave_id });
    let sel2 = b.value(0, Ty::U32, Op::Select { condition: bit2, yes: sel1, no: ginfo });
    let sum1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sel2, ly])));
    let sum2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sum1, lz])));
    let off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lx, k2])));
    b.effect(0, |a| lds_store(a, off, sum2));
    b.m.lds_bytes = 512;
    b.m.verify().unwrap();

    let (mut host, pairs, barriers) = lower_host(b.m, true);
    let pairs = pairs.expect("lane pairs plan");
    let coalesced_set: FxSet<ValueId> = pairs.coalesced.iter().copied().collect();
    let bcasts = barriers.broadcast_loads(&host.module);

    assert_eq!(host.model, WaveModel::LanePairs);
    assert!(host.module.blocks[0].instructions.iter().any(|&id| matches!(host.module.values[id.index()].op, Op::Host(HostOp::LogicalIndex { half: 0 }))));
    assert!(host.module.blocks[0].instructions.iter().any(|&id| matches!(host.module.values[id.index()].op, Op::Host(HostOp::LogicalIndex { half: 1 }))));
    assert!(!host.module.values.iter().any(|v| matches!(v.op, Op::Sys(SysValue::LocalId(_) | SysValue::WaveInGroup | SysValue::GroupInfo))));
    assert!(!host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::LaneExists { .. } | HostOp::PairBallot { .. }))));
    assert!(!host.module.values.iter().any(|v| matches!(v.op, Op::Mask(MaskOp::LaneBit | MaskOp::Mbcnt { .. } | MaskOp::Launch, _))));
    verify_single_owner_postconditions(&host, Some(&pairs), &coalesced_set, &bcasts).unwrap();
    assert!(!lower_wave_ops_with(&mut host, None, Some(&pairs)).unwrap());
}

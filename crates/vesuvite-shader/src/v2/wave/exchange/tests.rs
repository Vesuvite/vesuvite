use super::super::build::*;
use super::super::dependence::Reach;
use super::super::select;
use super::*;
use crate::HwStage;
use crate::ResourceType;
use crate::v2::cfg::StructuredNode;
use crate::v2::contracts::{ComputeLimits, Convergence, WaveModel};
use crate::v2::ir::{EffectId, Input, IntOp, LaneOp, MaskOp, SysValue, Ty};

mod corpus_budget;
mod emission;
mod publish;
mod record_fields;
mod rendezvous;

fn plan_of(m: &Module) -> Result<ExchangePlan, V2Error> {
    let (u, barriers) = BarrierPlan::plan(m)?;
    ExchangePlan::plan(m, &caps(Width::W32, false), &u, &barriers)
}

fn site(plan: &ExchangePlan, v: ValueId) -> ExchangeSite {
    *plan.sites.iter().find(|s| s.value == v).expect("site")
}

#[test]
fn f265_sparse_lanes_publish_every_lane_and_exec() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U64, Op::Input(Input::UserSgpr(0)));
    let bits = b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[user])));
    let sparse = b.value(
        0,
        Ty::Mask,
        Op::Mask(MaskOp::And, args(&[ValueId(0), bits])),
    );
    let body = b.block();
    b.m.blocks[body].exec = ExecMask(sparse);
    b.jump(0, body);
    b.effect_phi(body);
    let first = b.value(body, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
    let two = b.value(body, Ty::U32, Op::Bits(2));
    let slot = b.value(body, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(body, |after| lds_store(after, slot, first));
    b.close_effect_phis();
    b.m.verify().unwrap();
    let plan = plan_of(&b.m).unwrap();
    let s = site(&plan, first);
    assert_eq!(s.exchange, Exchange::FirstLane { dwords: 1 });
    assert_eq!(s.exec, ExecMask(sparse));
    assert_eq!((s.offset, s.bytes, plan.slot_bytes, plan.bytes), (0, 16, 16, 32 + 64 * 4));
    assert_eq!(s.visit, Visit::Once);
    assert!(!s.trailing);
}

/// `do { first = readfirstlane(lane); left &= ~ballot(lane == first) } while any(left); lds[lane] = first`.
fn waterfall(size: u32) -> (Module, ValueId, ValueId) {
    let mut b = Build::cs(Width::W64, [size, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let header = b.block();
    b.jump(0, header);
    b.effect_phi(header);
    let left = b.phi(header, Ty::Mask);
    b.m.blocks[header].exec = ExecMask(left);
    let first = b.value(header, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
    let eq = b.value(header, Ty::BOOL, cmp_eq(lane, first));
    let done = b.value(header, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
    let next = b.value(
        header,
        Ty::Mask,
        Op::Mask(MaskOp::AndN2, args(&[left, done])),
    );
    let any = b.value(header, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[next])));
    let exit = b.block();
    let latch = b.block();
    b.branch(header, any, latch, exit);
    b.effect_phi(latch);
    b.jump(latch, header);
    b.effect_phi(exit);
    b.effect(exit, |after| lds_store(after, slot, first));
    b.m.lds_bytes = 4 * size;
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(header),
            body: vec![StructuredNode::Continue(BlockId(latch))],
            exit: vec![],
            continuing: BlockId(latch),
            merge: BlockId(exit),
        },
        StructuredNode::Return(BlockId(exit)),
    ];
    b.set_phi(
        left,
        vec![(edge_id(0, 0), ValueId(0)), (edge_id(latch, 0), next)],
    );
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, first, any)
}

#[test]
fn f265_unequal_waterfall_trips_agree_through_exchanged_condition() {
    let (m, first, any) = waterfall(64);
    let plan = plan_of(&m).unwrap();
    let loop_visit = Visit::Loop {
        header: BlockId(1),
        trip: any,
    };
    for v in [first, any] {
        let s = site(&plan, v);
        assert_eq!(s.visit, loop_visit);
        assert!(!s.trailing, "2-slot ping-pong alternates slots without trailing barriers");
    }
    assert_eq!(site(&plan, first).exchange, Exchange::FirstLane { dwords: 1 });
    assert_eq!(site(&plan, any).exchange, Exchange::MaskWords);
    assert_eq!((plan.slot_bytes, plan.per_wave, plan.bytes), (16, 32, 32 + 64 * 4));
    let target = caps(Width::W32, false);
    assert_eq!(
        select(&m, &options(target)).unwrap().model,
        WaveModel::SplitExchange
    );
}

#[test]
fn f265_waterfall_in_multi_wave_group_refused() {
    let (m, ..) = waterfall(128);
    let Err(V2Error::Refused(r)) = plan_of(&m) else {
        panic!("per-wave trip counts differ across the workgroup");
    };
    assert_eq!(r.obligation, "divergent exchange loop nests or has no plain latch");
}

fn lds_pair(load_private: bool) -> (Module, ValueId, ValueId) {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let store = b.effect(0, |after| lds_store(after, slot, lane));
    let at = if load_private { slot } else { zero };
    let load = b.effect(0, |after| lds_load(after, at));
    let r = b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
    let out = b.value(0, Ty::U32, Op::Bits(256));
    let dst = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[slot, out])));
    b.effect(0, |after| lds_store(after, dst, r));
    b.m.verify().unwrap();
    (b.m, store, load)
}

#[test]
fn f510_cross_half_lds_conflict_is_fenced() {
    let (m, _, load) = lds_pair(false);
    let plan = plan_of(&m).unwrap();
    assert_eq!(site(&plan, load).exchange, Exchange::Fenced);
}

/// One LDS access whose lanes conflict at one address: `v(lane)` the stored or added value.
fn same_address(atomic: bool) -> Module {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    if atomic {
        let add = b.effect(0, |after| lds_atomic_add(after, zero, lane));
        let r = b.value(0, Ty::U32, Op::Loaded(EffectId(add)));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        let four = b.value(0, Ty::U32, Op::Bits(4));
        let dst = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[slot, four])));
        b.effect(0, |after| lds_store(after, dst, r));
    } else {
        b.effect(0, |after| lds_store(after, zero, lane));
    }
    b.m.lds_bytes = 4 + 256;
    b.m.verify().unwrap();
    b.m
}

#[test]
fn f510_same_address_lds_atomics_refuse_the_split_while_plain_stores_order_it() {
    let m = same_address(true);
    let Err(V2Error::Refused(r)) = plan_of(&m) else {
        panic!("a returning atomic's lane order is observable: Vulkan orders no two invocations of one access");
    };
    assert_eq!(r.obligation, "split halves cannot keep lane order within one LDS access");
    let route = select(&m, &options(caps(Width::W32, true))).unwrap();
    assert_eq!(route.model, WaveModel::LanePairs, "lane pairs keep the guest lane order");

    let m = same_address(false);
    let store = (0..m.values.len())
        .map(|i| ValueId(i as u32))
        .find(|&v| matches!(&m.values[v.index()].op, Op::Mem(a) if a.op == MemOp::Store))
        .unwrap();
    let Err(V2Error::Refused(r)) = plan_of(&m) else {
        panic!("without maximal reconvergence the waterfall's elected store need not reconverge");
    };
    assert_eq!(r.obligation, "split halves cannot keep lane order within one LDS access");
    let plan = maximal_plan_of(&m).unwrap();
    assert_eq!(plan.ordered_lds, vec![store]);
    assert!(plan.site(store).is_none(), "an ordered store is serialized in lowering, not exchanged");
    assert!(plan.rendezvous.is_empty() && plan.rendezvous_loops.is_empty(), "one guest wave reaches every barrier");
    let route = select(&m, &options(caps(Width::W32, true))).unwrap();
    assert_eq!((route.model, route.convergence), (WaveModel::SplitExchange, Convergence::Maximal));
    assert_eq!(select(&m, &paired(caps(Width::W32, true))).unwrap().model, WaveModel::LanePairs);
}

fn maximal_plan_of(m: &Module) -> Result<ExchangePlan, V2Error> {
    let (u, barriers) = BarrierPlan::plan(m)?;
    ExchangePlan::plan(m, &caps(Width::W32, true), &u, &barriers)
}

#[test]
fn w13_ordered_lds_store_in_a_divergent_arm_is_covered_by_a_rendezvous() {
    for pair in [false, true] {
        let (m, store) = colliding_lds_store(128, pair, true);
        let plan = maximal_plan_of(&m).unwrap_or_else(|e| panic!("pair={pair}: {e:?}"));
        assert_eq!(plan.ordered_lds, vec![store], "pair={pair}");
        assert_eq!(plan.rendezvous.len(), 1, "pair={pair}: the chunk barriers sit in a wave-divergent arm");
        assert_eq!(plan.rendezvous[0].yes_blocks, vec![BlockId(1)], "pair={pair}");
        assert_eq!(plan.vote_bytes, 16, "pair={pair}");
    }
    let (m, store) = colliding_lds_store(64, true, false);
    assert_eq!(maximal_plan_of(&m).unwrap().ordered_lds, vec![store], "a ds_write2 pair is ordered too");
}

/// `lds[lane << 2] = readlane(lane, k)` for `k` either `readfirstlane(lane)` or the lane-varying `lane + user`.
fn read_lane(agreed_index: bool) -> (Module, ValueId, ValueId) {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k = if agreed_index {
        b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])))
    } else {
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lane, user])))
    };
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lane, k])));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(0, |after| lds_store(after, slot, read));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();
    (b.m, k, read)
}

#[test]
fn w13_readlane_downgrades_to_lane_scalar_once_its_index_agrees() {
    let (m, k, read) = read_lane(true);
    let unexchanged = Dependence::analyze(&m, Mode::Halves);
    assert_ne!(unexchanged.reach[k.index()], Reach::Uniform, "each half's first lane differs before the exchange");
    assert!(
        unexchanged.obstacles.contains(&super::super::dependence::Obstacle { site: Site::Value(read), kind: Cross::ReadLane }),
        "the read is classified before its index agrees"
    );
    let plan = plan_of(&m).unwrap();
    assert_eq!(site(&plan, k).exchange, Exchange::FirstLane { dwords: 1 });
    assert_eq!(site(&plan, read).exchange, Exchange::LaneScalar { dwords: 1 });
    assert!(plan.slot_bytes < plan.geometry.scratch_bytes(Exchange::Lanes { dwords: 1 }), "no 64-lane publication");
    let (u, barriers) = BarrierPlan::plan(&m).unwrap();
    let seeded = ExchangePlan::plan_with(&m, &caps(Width::W32, false), &u, &barriers, Some(&unexchanged), FloatContract::Exact).unwrap();
    assert_eq!(seeded, plan, "a caller's halves analysis seeds the same plan");
    let agnostic = Dependence::analyze(&m, Mode::Agnostic);
    let ignored = ExchangePlan::plan_with(&m, &caps(Width::W32, false), &u, &barriers, Some(&agnostic), FloatContract::Exact).unwrap();
    assert_eq!(ignored, plan, "a non-halves seed is ignored");
}

#[test]
fn w13_readlane_of_a_varying_index_keeps_publishing_every_lane() {
    let (m, k, read) = read_lane(false);
    assert!(Dependence::analyze(&m, Mode::Halves).varying[k.index()]);
    let plan = plan_of(&m).unwrap();
    assert_eq!(site(&plan, read).exchange, Exchange::Lanes { dwords: 1 });
}

#[test]
fn f265_disjoint_lds_needs_no_exchange() {
    let (m, ..) = lds_pair(true);
    let plan = plan_of(&m).unwrap();
    assert!(plan.sites.is_empty());
    let target = caps(Width::W32, false);
    let route = select(&m, &options(target)).unwrap();
    assert_eq!(
        route.model,
        WaveModel::IndependentHalves,
        "lane-local all the way"
    );
    assert!(route.exchange.is_none());
}

/// `ds_write2_b32` (offsets 0, 4) over 256 lanes at `12 * x` (or `4 * x` when `!stride12`), `x = LocalId(0) + (base << 8)`; `base` is the group id, or in `in_loop` a uniform counter with a barrier after the store.
fn fft_store(in_loop: bool, stride12: bool) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [256, 1, 1]);
    b.m.lds_bytes = 32768;
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let group = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let [zero, one, two, three, eight] = [0, 1, 2, 3, 8].map(|c| b.value(0, Ty::U32, Op::Bits(c)));
    let (block, base, exit) = if in_loop {
        let header = b.block();
        let exit = b.block();
        b.jump(0, header);
        b.effect_phi(header);
        (header, b.phi(header, Ty::U32), Some(exit))
    } else {
        (0, group, None)
    };
    let int = |b: &mut Build, op: IntOp, x: ValueId, y: ValueId| b.value(block, Ty::U32, Op::Int(op, args(&[x, y])));
    let hi = int(&mut b, IntOp::Shl, base, eight);
    let x = int(&mut b, IntOp::Add, lane, hi);
    let address = if stride12 {
        let x4 = int(&mut b, IntOp::Shl, x, two);
        let x8 = int(&mut b, IntOp::Shl, x, three);
        int(&mut b, IntOp::Add, x4, x8)
    } else {
        int(&mut b, IntOp::Shl, x, two)
    };
    let data = b.value(block, Ty::V(Scalar::U32, 2), Op::Compose(vec![lane, base]));
    let store = b.effect(block, |after| {
        let Op::Mem(mut a) = lds_store(after, address, data) else { unreachable!() };
        a.address = Address::Lds { address, offsets: [0, 4] };
        Op::Mem(a)
    });
    if let Some(exit) = exit {
        b.effect(block, barrier);
        let next = int(&mut b, IntOp::Add, base, one);
        let more = b.value(block, Ty::BOOL, cmp_lt(next, user));
        b.branch(block, more, block, exit);
        b.set_phi(base, vec![(edge_id(0, 0), zero), (edge_id(block, 0), next)]);
        b.effect_phi(exit);
    }
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, store)
}

#[test]
fn w14_stride12_ds_write2_lanes_are_private_without_ordering() {
    let wide = |maximal: bool| TargetCaps {
        compute: ComputeLimits::stage_limits(true, 32768, 1024, 1024, false, 16384, 128, 128),
        ..caps(Width::W32, maximal)
    };
    let plan_wide = |m: &Module, maximal: bool| {
        let (u, barriers) = BarrierPlan::plan(m)?;
        ExchangePlan::plan(m, &wide(maximal), &u, &barriers)
    };
    for in_loop in [false, true] {
        let (m, store) = fft_store(in_loop, true);
        let plan = plan_wide(&m, false).unwrap_or_else(|e| panic!("in_loop={in_loop}: {e:?}"));
        assert!(plan.ordered_lds.is_empty(), "in_loop={in_loop}: 12-byte lane slots hold both dwords");
        assert!(plan.site(store).is_none(), "in_loop={in_loop}");
        assert!(plan_wide(&m, true).unwrap().ordered_lds.is_empty(), "in_loop={in_loop}");
    }
    let (m, store) = fft_store(false, false);
    assert_eq!(plan_wide(&m, true).unwrap().ordered_lds, vec![store], "lane 0's second dword is lane 1's first");
}

/// `lds[lane << 2] = readlane(lane, k)` with `k` loaded at offset 0 of a root CBV, or of a UAV the shader also writes.
fn loaded_lane_index(writable: bool) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let kind = if writable { ResourceType::Uav } else { ResourceType::Cbv };
    let d = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind }));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let load = b.effect(0, |after| buffer_load(after, d, zero, ValueId(0), false));
    let k = b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lane, k])));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(0, |after| lds_store(after, slot, read));
    if writable {
        b.effect(0, |after| {
            let Op::Mem(mut a) = buffer_load(after, d, slot, ValueId(0), false) else { unreachable!() };
            a.op = MemOp::Store;
            a.data = args(&[lane]);
            a.result = None;
            Op::Mem(a)
        });
    }
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();
    (b.m, read)
}

#[test]
fn w14_readlane_of_a_stable_loaded_index_publishes_only_the_target_lane() {
    let (m, read) = loaded_lane_index(false);
    assert_eq!(site(&plan_of(&m).unwrap(), read).exchange, Exchange::LaneScalar { dwords: 1 });
    let (m, read) = loaded_lane_index(true);
    assert_eq!(
        site(&plan_of(&m).unwrap(), read).exchange,
        Exchange::Lanes { dwords: 1 },
        "a UAV the dispatch writes may change between the halves' loads"
    );
}

#[test]
fn w14_readlane_of_a_sparse_exec_loaded_index_stays_lanes() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let d = b.value(
        0,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: ResourceType::Cbv }),
    );
    let lt = b.value(0, Ty::BOOL, cmp_lt(lane, user));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    let sparse = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[sparse])));
    let (taken, merge) = (b.block(), b.block());
    b.m.blocks[taken].exec = ExecMask(sparse);
    b.branch(0, any, taken, merge);
    b.effect_phi(taken);
    // Load covers `taken`'s whole block EXEC, but `sparse` is a proper subset of lanes:
    // excluded lanes evaluate to 0 under `Ctx::guarded`, so `LaneScalar` would be unsound.
    let load = b.effect(taken, |after| buffer_load(after, d, zero, sparse, false));
    let k = b.value(taken, Ty::U32, Op::Loaded(EffectId(load)));
    let read = b.value(taken, Ty::U32, Op::Lane(LaneOp::Read, args(&[lane, k])));
    let slot = b.value(taken, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(taken, |after| {
        let Op::Mem(mut a) = lds_store(after, slot, read) else { unreachable!() };
        a.lanes = ExecMask(sparse);
        Op::Mem(a)
    });
    b.jump(taken, merge);
    b.effect_phi(merge);
    b.m.lds_bytes = 256;
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(taken))],
            no: Vec::new(),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.close_effect_phis();
    b.m.verify().unwrap();
    assert_eq!(
        site(&plan_of(&b.m).unwrap(), read).exchange,
        Exchange::Lanes { dwords: 1 },
        "sparse-EXEC load is guarded per lane and must not classify as Exchange::LaneScalar"
    );
}

/// `first = readfirstlane(lane); if !any(ballot(lane < user)) {} else { lds[lane << 2] = first + 1 }`; with `escape` the arm's sum reaches a merge store through a phi.
fn negated_skip(escape: bool) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let [zero, one, two, out] = [0, 1, 2, 256].map(|c| b.value(0, Ty::U32, Op::Bits(c)));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let first = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
    let lt = b.value(0, Ty::BOOL, cmp_lt(lane, user));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mask])));
    let bfalse = b.value(0, Ty::BOOL, Op::Bits(0));
    let btrue = b.value(0, Ty::BOOL, Op::Bits(1));
    let none = b.value(0, Ty::BOOL, Op::Select { condition: any, yes: bfalse, no: btrue });
    let (taken, merge) = (b.block(), b.block());
    b.m.blocks[taken].exec = ExecMask(mask);
    b.branch(0, none, merge, taken);
    b.effect_phi(taken);
    let x = b.value(taken, Ty::U32, Op::Int(IntOp::Add, args(&[first, one])));
    b.effect(taken, |after| {
        let Op::Mem(mut a) = lds_store(after, slot, x) else { unreachable!() };
        a.lanes = ExecMask(mask);
        Op::Mem(a)
    });
    b.jump(taken, merge);
    b.effect_phi(merge);
    if escape {
        let phi = b.phi(merge, Ty::U32);
        b.set_phi(phi, vec![(edge_id(0, 0), zero), (edge_id(taken, 0), x)]);
        let dst = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[slot, out])));
        b.effect(merge, |after| lds_store(after, dst, phi));
    }
    b.m.lds_bytes = 512;
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: Vec::new(),
            no: vec![StructuredNode::Block(BlockId(taken))],
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, any)
}

#[test]
fn w14_negated_branch_only_any_downgrades_once_its_arm_agrees() {
    let (m, any) = negated_skip(false);
    let unexchanged = Dependence::analyze(&m, Mode::Halves);
    assert!(
        unexchanged.obstacles.iter().any(|o| o.site == Site::Value(any)),
        "the arm reads `readfirstlane` before it is exchanged"
    );
    let plan = plan_of(&m).unwrap();
    assert_eq!(site(&plan, any).exchange, Exchange::SubgroupAny, "`!any` only steers the skip branch");
    let (m, any) = negated_skip(true);
    let plan = plan_of(&m).unwrap();
    assert_eq!(site(&plan, any).exchange, Exchange::MaskWords, "the arm's sum escapes to lanes outside the mask");
}

/// The first program of the corpus container whose digest (bytes 4..12, little-endian) is `digest`.
pub(in crate::v2) fn corpus_program(digest: u64) -> Option<(Vec<u8>, crate::NativeProgram)> {
    let path = std::env::var("TEST_CORPUS")
        .unwrap_or_else(|_| format!("{}/.cache/vesuvite/cache/pipelines/created-shaders.bin", std::env::var("HOME").expect("HOME or TEST_CORPUS names the corpus")));
    let data = std::fs::read(path).ok()?;
    let mut off = 8;
    while off + 4 <= data.len() {
        let len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        let rec = &data[off + 4..(off + 4 + len).min(data.len())];
        off += 4 + len;
        if rec.get(4..12).map(|b| u64::from_le_bytes(b.try_into().unwrap())) == Some(digest) {
            let c = crate::Container::parse(rec).ok()?;
            let p = crate::native_programs(c.part(crate::FourCC::DXIL)?.data).ok()?.into_iter().next()?;
            return Some((rec.to_vec(), p));
        }
    }
    None
}

/// 22338086ea4c5364's scans feed `v_readlane ..., 63` back into its own source through loop phis; the exchange agrees on them, and Wave32 runs lane pairs because one of its LDS accesses needs the guest's lane order.
#[test]
#[ignore = "needs the local created-shaders.bin corpus"]
fn corpus_scan_with_a_loop_carried_readlane_agrees_on_wave_control() {
    struct Tap(Option<(WaveModel, Option<super::super::RouteRefusal>)>);
    impl crate::v2::driver::Observer for Tap {
        fn planned(&mut self, plan: &crate::v2::contracts::WavePlan) {
            self.0 = Some((plan.model(), plan.route().refused_first));
        }
    }
    let Some((container, p)) = corpus_program(0x9737_e8cd_94e6_4638) else {
        return;
    };
    let route = |width| {
        let mut tap = Tap(None);
        crate::v2::driver::run(&container, &p, options(caps(width, true)), &mut tap).unwrap_or_else(|e| panic!("{width:?}: {e:?}"));
        tap.0.expect("a translated program has a route")
    };
    assert_eq!(route(Width::W64), (WaveModel::Native(Width::W64), None));
    let (model, refused) = route(Width::W32);
    assert_eq!(model, WaveModel::LanePairs);
    let refused = refused.expect("the exchange is tried first");
    assert_eq!((refused.obligation, refused.offset), ("split halves cannot keep lane order within one LDS access", Some(0x7a4)));
}

#[test]
fn split_exchange_refuses_unordered_global_alias_and_oversized_scratch() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    b.effect(0, |after| {
        let Op::Mem(mut a) = global_store(after, zero, lane) else { unreachable!() };
        a.space = MemSpace::Flat;
        Op::Mem(a)
    });
    b.m.verify().unwrap();
    assert!(plan_of(&b.m).is_err(), "Flat intra-instruction store alias must stay refused");
    let (mut m, ..) = waterfall(64);
    m.lds_bytes = caps(Width::W32, false).compute.shared_bytes;
    let Err(V2Error::Refused(r)) = plan_of(&m) else {
        panic!("scratch must fit");
    };
    assert_eq!(r.obligation, "exchange scratch exceeds shared memory");
}

#[test]
fn f511_scratch_fits_the_device_shared_memory_not_an_assumed_48_kib() {
    let (mut m, ..) = waterfall(64);
    let scratch = plan_of(&m).unwrap().bytes;
    let (u, barriers) = BarrierPlan::plan(&m).unwrap();
    let mut target = caps(Width::W32, true);
    target.compute = ComputeLimits::device(true, ComputeLimits::CORE_SHARED_BYTES);
    m.lds_bytes = ComputeLimits::CORE_SHARED_BYTES - scratch;
    let at_core = ExchangePlan::plan(&m, &target, &u, &barriers);
    assert!(at_core.is_ok(), "guest LDS + scratch exactly at the core 16 KiB: {at_core:?}");
    m.lds_bytes += 16;
    let Err(V2Error::Refused(r)) = ExchangePlan::plan(&m, &target, &u, &barriers) else {
        panic!("a 16 KiB device cannot hold guest LDS + scratch");
    };
    assert_eq!(r.obligation, "exchange scratch exceeds shared memory");
    assert_eq!(select(&m, &options(target)).unwrap().model, WaveModel::LanePairs);
    target.compute = ComputeLimits::device(true, 64 * 1024);
    assert!(ExchangePlan::plan(&m, &target, &u, &barriers).is_ok(), "RADV's 64 KiB holds it");
    assert_eq!(select(&m, &options(target)).unwrap().model, WaveModel::SplitExchange);
}

/// `m` sealed and emitted as a split exchange on a maximal Wave32 host: the trace certifies it and spirv-val passes.
fn emitted(m: Module) -> (crate::v2::contracts::WavePlan, Vec<u32>) {
    use crate::v2::contracts::{LoopPolicy, V2Options, WaveLowering, WavePlan};
    let opts = V2Options { loops: LoopPolicy { limit: 0, report_slot: None }, ..options(caps(Width::W32, true)) };
    let plan = WavePlan::seal(super::super::Wave.lower(on_records(m), opts).unwrap());
    assert_eq!(plan.model(), WaveModel::SplitExchange);
    assert_eq!(plan.execution().pinned, Some(Width::W32), "each guest wave runs as two full Wave32 subgroups");
    assert_eq!(plan.execution().physical, plan.module().workgroup_size, "the split keeps every guest invocation");
    let out = plan.emit(&crate::v2::emit_spirv::Emitter).unwrap_or_else(|e| panic!("{e:?}"));
    let words = out.view().words.to_vec();
    (plan, words)
}

fn opcodes(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let n = ((words[i] >> 16) as usize).max(1);
        out.push((words[i] as u16, words[i + 1..i + n].to_vec()));
        i += n;
    }
    out
}

fn exchange_steps(plan: &crate::v2::contracts::WavePlan) -> usize {
    use crate::v2::schedule::Action;
    plan.schedule().blocks.iter().flat_map(|b| &b.steps).filter(|s| matches!(s.action, Action::Exchange { .. })).count()
}

/// Builtins the module decorates (`OpDecorate %v BuiltIn b`).
fn builtins(words: &[u32]) -> Vec<u32> {
    opcodes(words).into_iter().filter(|(o, a)| *o == 71 && a.get(1) == Some(&11)).map(|(_, a)| a[2]).collect()
}

fn stage_target(max_wg_x: u32, max_inv: u32, cs_shared: u32, ms_full: bool, ms_shared: u32, ms_x: u32, ms_inv: u32) -> TargetCaps {
    let mut t = caps(Width::W32, true);
    t.compute = crate::v2::contracts::ComputeLimits::stage_limits(
        true, cs_shared, max_wg_x, max_inv, ms_full, ms_shared, ms_x, ms_inv,
    );
    t
}

fn emitted_with(m: Module, target: TargetCaps) -> (crate::v2::contracts::WavePlan, crate::v2::contracts::Encoded) {
    use crate::v2::contracts::SpirvEmitter;
    let opts = options(target);
    let plan = crate::v2::contracts::WavePlan::seal(
        crate::v2::contracts::CertifiedRoute::certify_selected(on_records(m), opts).unwrap(),
    );
    assert_eq!(plan.execution().model, WaveModel::SplitExchange);
    let enc = crate::v2::emit_spirv::Emitter.encode(&plan).unwrap();
    plan.check_emission(&enc).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap_or_else(|e| panic!("{e}"));
    }
    (plan, enc)
}

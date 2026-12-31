use super::*;
use super::super::exchange_sites::{bool_and_after_phis, bool_and_end, bool_not_end, leading_phi_count};
use super::super::ordered_lds::is_workgroup_fence;

#[test]
fn w13_rendezvous_bool_helpers_emit_bool_logic_not_select() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let t = b.value(0, Ty::BOOL, Op::Bits(1));
    let f = b.value(0, Ty::BOOL, Op::Bits(0));
    let next = b.block();
    b.jump(0, next);
    b.effect_phi(next);
    let p = b.phi(next, Ty::BOOL);
    b.set_phi(p, vec![(edge_id(0, 0), t)]);
    b.close_effect_phis();
    let mut m = b.m;
    let not = bool_not_end(&mut m, BlockId(0), 0, t);
    let and = bool_and_end(&mut m, BlockId(0), 0, t, f);
    let early = bool_and_after_phis(&mut m, BlockId(next), 0, p, t);
    assert_eq!(m.values[not.index()].op, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: t, rhs: None }));
    assert_eq!(m.values[and.index()].op, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: t, rhs: Some(f) }));
    assert_eq!(m.values[early.index()].op, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: p, rhs: Some(t) }));
    assert_eq!(m.blocks[next].instructions.get(leading_phi_count(&m, BlockId(next))), Some(&early), "right after the phis");
    assert!(m.values.iter().all(|v| v.ty != Ty::BOOL || !matches!(v.op, Op::Select { .. })));
    m.verify().unwrap();
}

fn ordered_lds_plan(size: u32, pair: bool, divergent: bool, disable_opt: bool) -> (WavePlan, ValueId) {
    let (m, store) = colliding_lds_store(size, pair, divergent);
    let opts = crate::v2::contracts::V2Options { disable_opt, ..options(split_target()) };
    (WavePlan::seal(Wave.lower(on_records(m), opts).unwrap_or_else(|e| panic!("{e:?}"))), store)
}

#[test]
fn w13_ordered_lds_store_lowers_to_chunk_ordered_elected_waterfalls_and_validates() {
    for (size, pair, divergent) in [(64, false, false), (64, true, false), (128, false, true), (128, true, true)] {
        let name = format!("size={size} pair={pair} divergent={divergent}");
        let (plan, store) = ordered_lds_plan(size, pair, divergent, true);
        assert_eq!(plan.model(), WaveModel::SplitExchange, "{name}");
        assert_eq!(plan.execution().convergence, crate::v2::contracts::Convergence::Maximal, "{name}");
        assert_eq!(plan.route().exchange.as_ref().unwrap().ordered_lds, vec![store], "{name}");
        plan.host().verify().unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let m = plan.module();
        let count = |pred: &dyn Fn(&Op) -> bool| m.values.iter().filter(|v| pred(&v.op)).count();
        let mut store_blocks = Vec::new();
        for (bi, blk) in m.blocks.iter().enumerate() {
            for &id in &blk.instructions {
                let Op::Mem(a) = &m.values[id.index()].op else { continue };
                let Address::Lds { address, .. } = a.address else { continue };
                assert!(a.op == MemOp::Store && a.guard.is_none() && m.values[id.index()].guard.is_none(), "{name}");
                assert!(matches!(m.values[a.lanes.0.index()].op, Op::EntryExec), "{name}: the elected lane writes for its round");
                assert!(
                    matches!(m.values[address.index()].op, Op::Host(HostOp::SubgroupBroadcast { .. })),
                    "{name}: at the source lane's address"
                );
                store_blocks.push(BlockId(bi));
            }
        }
        assert_eq!(store_blocks.len(), 2, "{name}: one elected store per chunk");
        // Every SubgroupBroadcast inside an ordered-LDS waterfall must be strictly guarded by a header `SubgroupAnyBool(rem)` check
        // so idle chunks and visitor waves never pass undefined BallotFindLsb(0)/BallotFindMsb(0) lanes to OpGroupNonUniformBroadcast.
        for (bi, blk) in m.blocks.iter().enumerate() {
            if blk.instructions.iter().any(|id| matches!(m.values[id.index()].op, Op::Host(HostOp::SubgroupBroadcast { .. }))) {
                let body_id = BlockId(bi);
                let guarded = m.blocks.iter().any(|pred| {
                    matches!(
                        pred.terminator,
                        Terminator::If { condition, yes, .. }
                            if yes.to == body_id
                                && matches!(m.values[condition.index()].op, Op::Host(HostOp::SubgroupAnyBool { .. }))
                    )
                });
                assert!(guarded, "{name}: SubgroupBroadcast block {bi} must be guarded by SubgroupAnyBool(rem)");
            }
        }
        assert_eq!(count(&|op| matches!(op, Op::Host(HostOp::Elect))), 2, "{name}");
        let subgroup = count(&|op| matches!(op, Op::Host(HostOp::WorkgroupBarrier { scope: HostScope::Subgroup, .. })));
        let workgroup = count(&|op| matches!(op, Op::Host(HostOp::WorkgroupBarrier { scope: HostScope::Workgroup, .. })));
        assert_eq!(subgroup, 1, "{name}: only chunk 0's entry handoff; every other edge is a workgroup fence");
        assert!(workgroup >= 2, "{name}: chunk 0 lands before chunk 1, and both before what follows");
        let msb = count(&|op| matches!(op, Op::Host(HostOp::BallotFindMsb { .. })));
        let local = count(&|op| matches!(op, Op::Host(HostOp::SubgroupLocalId)));
        if pair {
            assert!(msb == 0 && local == 2, "{name}: partially overlapping pairs retire one lane per round, lowest first");
        } else {
            assert!(msb == 2 && local == 0, "{name}: a dword key retires at its highest lane");
        }
        for &(chunk, lanes) in &[(0u64, 0xFFFF_FFFFu64), (1, 0xFFFF_FFFF_0000_0000)] {
            let has = m.values.iter().any(|v| v.ty == Ty::Mask && v.op == Op::Bits(lanes));
            assert!(has, "{name}: chunk {chunk} lane mask");
        }
        if divergent {
            let r = &plan.host().lowered_rendezvous;
            assert_eq!(r.len(), 1, "{name}");
            for b in &store_blocks {
                assert!(r[0].yes_blocks.contains(b), "{name}: the waterfall stays in its rendezvous arm");
            }
        }
        assert!(!m.values.iter().any(|v| v.ty == Ty::BOOL && matches!(v.op, Op::Select { .. })), "{name}");
        encode_and_validate(&plan, &name);
        let (optimized, _) = ordered_lds_plan(size, pair, divergent, false);
        encode_and_validate(&optimized, &format!("{name} optimized"));
    }
}

/// What precedes the colliding ordered LDS store in its block.
#[derive(Clone, Copy, Debug, PartialEq)]
enum OrderedEntry {
    Plain,
    Fenced,
    GuardedFence,
    FenceThenLoad,
}

/// `lds[(lane & 1) << 2] = lane` after `entry`, optionally read back from the same address right after.
fn entry_ordered_lds(entry: OrderedEntry, read_back: bool) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, one])));
    let address = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[slot, two])));
    let eight = b.value(0, Ty::U32, Op::Bits(8));
    if entry != OrderedEntry::Plain {
        let fence = b.effect(0, barrier);
        if entry == OrderedEntry::GuardedFence {
            b.m.values[fence.index()].guard = Some(b.m.blocks[0].exec);
        }
        if entry == OrderedEntry::FenceThenLoad {
            b.effect(0, |after| lds_load(after, eight));
        }
    }
    let store = b.effect(0, |after| lds_store(after, address, lane));
    if read_back {
        let load = b.effect(0, |after| lds_load(after, address));
        b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
    }
    b.m.lds_bytes = 16;
    b.m.verify().unwrap();
    (b.m, store)
}

/// Regression 2: a read-back waits on the last chunk's merge fence; a fenced entry needs no subgroup handoff.
#[test]
fn w14_ordered_lds_read_back_waits_on_the_final_fence_and_fenced_entries_skip_the_handoff() {
    let opts = crate::v2::contracts::V2Options { disable_opt: true, ..options(split_target()) };
    let lower = |entry: OrderedEntry, read_back: bool| {
        let (m, store) = entry_ordered_lds(entry, read_back);
        let plan = WavePlan::seal(Wave.lower(on_records(m), opts).unwrap_or_else(|e| panic!("{entry:?} read_back={read_back}: {e:?}")));
        assert_eq!(plan.model(), WaveModel::SplitExchange, "{entry:?} read_back={read_back}");
        assert_eq!(plan.route().exchange.as_ref().unwrap().ordered_lds, vec![store], "{entry:?} read_back={read_back}");
        plan
    };

    let plan = lower(OrderedEntry::Plain, true);
    let m = plan.module();
    let leading = |insts: &[ValueId]| insts.iter().copied().find(|i| !matches!(m.values[i.index()].op, Op::Phi(_)));
    let wg_fence = |v: ValueId| {
        m.values[v.index()].guard.is_none()
            && matches!(m.values[v.index()].op, Op::Host(HostOp::WorkgroupBarrier { scope: HostScope::Workgroup, slot: None, .. }))
    };
    let merges = m.blocks.iter().filter_map(|b| leading(&b.instructions)).filter(|&v| wg_fence(v)).count();
    assert!(merges >= 2, "each chunk's merge block starts with an unguarded workgroup barrier");
    let (block, load) = m
        .blocks
        .iter()
        .enumerate()
        .find_map(|(bi, b)| {
            b.instructions.iter().copied().find_map(|i| match &m.values[i.index()].op {
                Op::Mem(a) if a.op == MemOp::Load && matches!(a.address, Address::Lds { .. }) => Some((bi, a.after.0)),
                _ => None,
            })
        })
        .expect("the read-back load");
    let bar_final = leading(&m.blocks[block].instructions).filter(|&v| wg_fence(v)).expect("the read-back sits in the last merge block");
    let mut e = load;
    while e != bar_final {
        match m.values[e.index()].op {
            Op::Host(HostOp::WorkgroupBarrier { after, .. }) => e = after.0,
            ref other => panic!("read-back load chained through {other:?} before the final fence"),
        }
    }
    encode_and_validate(&plan, "read-back");

    for (entry, handoffs) in [(OrderedEntry::Plain, 1), (OrderedEntry::Fenced, 0), (OrderedEntry::FenceThenLoad, 1)] {
        let plan = lower(entry, false);
        let count = |scope: HostScope| {
            plan.module()
                .values
                .iter()
                .filter(|v| matches!(v.op, Op::Host(HostOp::WorkgroupBarrier { scope: s, .. }) if s == scope))
                .count()
        };
        assert_eq!(count(HostScope::Subgroup), handoffs, "{entry:?}: subgroup handoffs");
        assert!(count(HostScope::Workgroup) >= 2, "{entry:?}: both chunks land behind workgroup fences");
        encode_and_validate(&plan, &format!("{entry:?}"));
    }
    let (guarded_m, _) = entry_ordered_lds(OrderedEntry::GuardedFence, false);
    let guarded_fence = guarded_m
        .values
        .iter()
        .enumerate()
        .find_map(|(i, v)| matches!(v.op, Op::Io(ref io) if matches!(io.op, IoOp::Barrier { .. })).then_some(ValueId(i as u32)))
        .expect("the guarded guest barrier");
    assert!(!is_workgroup_fence(&guarded_m, guarded_fence), "a guarded barrier is never an entry workgroup fence");
    assert_eq!(obligation(Wave.lower(on_records(guarded_m), opts)), "guarded barrier");
}

#[test]
fn w13_returning_lds_atomic_self_hazard_still_refuses_the_split() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let add = b.effect(0, |after| lds_atomic_add(after, zero, lane));
    let old = b.value(0, Ty::U32, Op::Loaded(EffectId(add)));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(0, |after| lds_store(after, slot, old));
    b.m.lds_bytes = 260;
    b.m.verify().unwrap();
    let (u, barriers) = crate::v2::wave::barriers::BarrierPlan::plan(&b.m).unwrap();
    let refused = ExchangePlan::plan(&b.m, &split_target(), &u, &barriers);
    assert_eq!(obligation(refused), "split halves cannot keep lane order within one LDS access");
    let plan = WavePlan::seal(Wave.lower(on_records(b.m), options(split_target())).unwrap());
    assert_eq!(plan.model(), WaveModel::LanePairs, "only lane pairs keep a returning atomic's lane order");
    assert!(plan.route().exchange.is_none());
}

#[test]
fn known_mask_lowers_to_pure_ssa_and_validates_with_zero_barriers() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let u0 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let u1 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let comp = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![u0, u1]));
    let bc = b.value(0, Ty::U64, Op::Bitcast(comp));
    let mk = b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[bc])));
    let lsb_entry = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[ValueId(0)])));
    let hi = b.value(0, Ty::U32, Op::Mask(MaskOp::Half { high: true }, args(&[mk])));
    let cnt = b.value(0, Ty::U32, Op::Mask(MaskOp::Count, args(&[mk])));
    let lsb = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[mk])));
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mk])));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let any_u = b.value(0, Ty::U32, Op::Select { condition: any, yes: one, no: zero });
    let s1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lsb_entry, hi])));
    let s2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[cnt, lsb])));
    let s3 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[s1, s2])));
    let s4 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[s3, any_u])));
    b.effect(0, |a| lds_store(a, off, s4));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();
    let plan = WavePlan::seal(Wave.lower(on_records(b.m), options(split_target())).unwrap());
    assert_eq!(plan.model(), WaveModel::SplitExchange);
    assert!(plan.host().verify().is_ok());
    assert_eq!(
        plan.module().values.iter().filter(|v| matches!(v.op, Op::Host(HostOp::WorkgroupBarrier { .. }))).count(),
        0,
        "KnownMask must emit zero WG barriers"
    );
    let enc = Emitter.encode(&plan).unwrap();
    plan.check_emission(&enc).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
}

#[test]
fn per_wave_vote_fuses_two_sided_mask_any_rendezvous_and_stays_two_bit_above_four_waves() {
    let make_two_sided = |wg_x: u32| {
        let mut b = Build::cs(Width::W64, [wg_x, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let wg = b.value(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let lane_p1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lane, one])));
        let pred = b.value(0, Ty::BOOL, cmp_lt(lane, user));
        let bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred])));
        let cond = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[bal])));
        let (yes_b, no_b, merge_b) = (b.block(), b.block(), b.block());
        b.branch(0, cond, yes_b, no_b);
        b.effect_phi(yes_b);
        let rf_y = b.value(yes_b, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane_p1])));
        b.jump(yes_b, merge_b);
        b.effect_phi(no_b);
        let rf_n = b.value(no_b, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
        b.jump(no_b, merge_b);
        b.effect_phi(merge_b);
        let p = b.phi(merge_b, Ty::U32);
        b.set_phi(p, vec![(edge_id(yes_b, 0), rf_y), (edge_id(no_b, 0), rf_n)]);
        let off = b.value(merge_b, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        let sum = b.value(merge_b, Ty::U32, Op::Int(IntOp::Add, args(&[p, wg])));
        b.effect(merge_b, |a| lds_store(a, off, sum));
        b.m.lds_bytes = wg_x * 4;
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(yes_b))],
                no: vec![StructuredNode::Block(BlockId(no_b))],
                merge: BlockId(merge_b),
            },
            StructuredNode::Return(BlockId(merge_b)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap();
        b.m
    };
    let target = |zero_init: bool| TargetCaps {
        zero_init_workgroup_memory: zero_init,
        compute: ComputeLimits::stage_limits(true, 32768, 1024, 1024, false, 16384, 128, 128),
        ..caps(Width::W32, true)
    };
    let header_bars = |p: &WavePlan| {
        p.module().blocks[0]
            .instructions
            .iter()
            .filter(|&&id| matches!(p.module().values[id.index()].op, Op::Host(HostOp::WorkgroupBarrier { .. })))
            .count()
    };
    // W = 4 (256 threads): fuses VotePublish with MaskWords ScratchStore -> 1 barrier (zero_init=true), 2 barriers (zero_init=false).
    for (zero_init, expected_hdr_bars) in [(false, 2usize), (true, 1usize)] {
        let plan = WavePlan::seal(Wave.lower(on_records(make_two_sided(256)), options(target(zero_init))).unwrap());
        assert_eq!(plan.model(), WaveModel::SplitExchange);
        assert!(plan.host().vote_per_wave(), "W=4 two-sided Mask(Any) must enable per_wave_vote");
        assert!(plan.host().verify().is_ok());
        assert_eq!(header_bars(&plan), expected_hdr_bars, "zero_init={zero_init}: fused header barrier count");
        let enc = Emitter.encode(&plan).unwrap();
        plan.check_emission(&enc).unwrap();
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
        }
    }
    // Negative: W = 8 (512 threads > 4 guest waves) must stay on 2-bit vote encoding (no per_wave_vote).
    let big = WavePlan::seal(Wave.lower(on_records(make_two_sided(512)), options(target(true))).unwrap());
    assert_eq!(big.model(), WaveModel::SplitExchange);
    assert!(!big.host().vote_per_wave(), "W=8 must stay on 2-bit vote encoding");
    assert!(big.host().verify().is_ok());
    assert_eq!(header_bars(&big), 2, "unfused zero_init=true keeps scratch barrier + vote barrier");
    let enc = Emitter.encode(&big).unwrap();
    big.check_emission(&enc).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
}

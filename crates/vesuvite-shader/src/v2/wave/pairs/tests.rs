use super::*;
use crate::v2::contracts::{Convergence, Remap, WaveLowering, WaveModel};
use crate::v2::ir::{AtomicOp, Input, IntOp, LaneOp, MaskOp, MemAccess, SysValue, Ty};
use crate::v2::wave::build::*;
use crate::v2::wave::dependence::{Mode, lane_private};
use crate::v2::wave::{Wave, select};

/// Guest lane index within the workgroup for physical invocation `t`, as the emitter's `logical_index` builds it.
const fn logical_index(t: u32, high: bool) -> u32 {
    (t / 32) * 64 + (t % 32) + if high { 32 } else { 0 }
}

/// Logical `LocalId` of a flat guest index.
const fn logical_coords(index: u32, dims: [u32; 3]) -> [u32; 3] {
    let x = dims[0];
    let xy = dims[0] * dims[1];
    [index % x, (index / x) % dims[1], index / xy]
}

/// 128 threads; every lane stores `readlane(x, user)`, which crosses the Wave64 halves.
fn witness() -> Build {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lane, user])));
    let lt = b.value(0, Ty::BOOL, cmp_lt(lane, user));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    let low = b.value(
        0,
        Ty::U32,
        Op::Mask(MaskOp::Half { high: false }, args(&[ballot])),
    );
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[read, low])));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(0, |after| lds_store(after, slot, sum));
    b.m.verify().unwrap();
    b
}

#[test]
fn f262_128_thread_witness_pairs_onto_64_physical_threads() {
    let b = witness();
    let target = caps(Width::W32, true);
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    assert!(!dep.independent());
    let plan = PairPlan::plan(&b.m, &target, &dep).unwrap();
    assert_eq!(plan.physical, [64, 1, 1]);
    let route = select(&b.m, &paired(target)).unwrap();
    assert_eq!(route.model, WaveModel::LanePairs);
    assert_eq!(route.pin, Some(Width::W32));
    let certified = Wave.lower(b.m, paired(target)).unwrap();
    let e = crate::v2::contracts::WavePlan::seal(certified);
    let e = e.execution();
    assert_eq!(e.model, WaveModel::LanePairs);
    assert_eq!(e.remap, Remap::PairBy32);
    assert_eq!(e.physical, Some([64, 1, 1]));
    assert_eq!(e.logical, Some([128, 1, 1]));
    assert_eq!(e.effective, Width::W32);
    assert_eq!(e.pinned, Some(Width::W32));
    assert_eq!(e.convergence, Convergence::Maximal);
}

#[test]
fn f262_refused_without_maximal_reconvergence() {
    let b = witness();
    let target = caps(Width::W32, false);
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    let Err(V2Error::Refused(r)) = PairPlan::plan(&b.m, &target, &dep) else {
        panic!("pairs must refuse without maximal reconvergence");
    };
    assert_eq!(r.obligation, "lane pairs require maximal reconvergence");
    let chosen = select(&b.m, &options(target)).map(|r| r.model);
    assert!(!matches!(chosen, Ok(WaveModel::LanePairs)), "{chosen:?}");
}

#[test]
fn compute_pairs_admit_a_partial_last_wave64_and_mark_its_absent_halves() {
    let mut b = witness();
    let target = caps(Width::W32, true);
    b.m.workgroup_size = Some([0, 1, 1]);
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    assert!(PairPlan::plan(&b.m, &target, &dep).is_err());
    for (size, physical, low, high) in [
        ([32, 4, 1], 64, false, false),
        ([8, 6, 1], 32, false, true),
        ([96, 1, 1], 64, false, true),
        ([80, 1, 1], 64, true, true),
        ([16, 1, 1], 32, true, true),
    ] {
        b.m.workgroup_size = Some(size);
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        let plan = PairPlan::plan(&b.m, &target, &dep).unwrap();
        assert_eq!(plan.physical, [physical, 1, 1], "{size:?}");
        assert_eq!((plan.may_be_absent(false), plan.may_be_absent(true)), (low, high), "{size:?}");
        for t in 0..physical {
            for h in [false, true] {
                let exists = logical_index(t, h) < plan.lanes();
                assert!(exists || plan.may_be_absent(h), "{size:?}: t={t} high={h}");
            }
        }
    }
}

/// 128 threads run `old = atomic_add(lds[address], 1)` and store `old` to their own slot.
fn returning_atomic(address: impl FnOnce(&mut Build, ValueId) -> ValueId, returns: bool) -> Build {
    lds_atomic(address, AtomicOp::Add, returns)
}

/// `returning_atomic` for any `op`; a compare-swap carries `[src, cmp]` as `ds_cmpst_rtn_b32` lifts it.
fn lds_atomic(address: impl FnOnce(&mut Build, ValueId) -> ValueId, op: AtomicOp, returns: bool) -> Build {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let at = address(&mut b, lane);
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let cmp = (op == AtomicOp::CmpSwap).then(|| b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1))));
    let rmw = b.effect(0, |after| {
        let Op::Mem(mut a) = lds_store(after, at, one) else { unreachable!() };
        a.op = MemOp::Atomic { op, returns };
        if let Some(cmp) = cmp {
            a.data = args(&[one, cmp]);
        }
        a.result = returns.then_some(Ty::U32);
        Op::Mem(a)
    });
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let k = b.value(0, Ty::U32, Op::Bits(512));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[slot, k])));
    let data = if returns { b.value(0, Ty::U32, Op::Loaded(crate::v2::ir::EffectId(rmw))) } else { lane };
    b.effect(0, |after| lds_store(after, slot, data));
    b.m.lds_bytes = 1024;
    b.m.verify().unwrap();
    b
}

/// The one returning atomic of `b`.
fn rmw(b: &Build) -> ValueId {
    let i = b.m.values.iter().position(|v| matches!(&v.op, Op::Mem(a) if matches!(a.op, MemOp::Atomic { .. })));
    ValueId(i.unwrap() as u32)
}

/// F387 through one elected serial loop: every 4-byte returning LDS atomic other than a coalesced add.
const SERIAL: [AtomicOp; 7] = [AtomicOp::CmpSwap, AtomicOp::Swap, AtomicOp::UMin, AtomicOp::SMax, AtomicOp::Sub, AtomicOp::Or, AtomicOp::Inc];

#[test]
fn f387_shared_returning_lds_atomics_serialize_in_guest_lane_order() {
    let target = caps(Width::W32, true);
    let shared = |b: &mut Build, _| b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    for op in SERIAL {
        let b = lds_atomic(shared, op, true);
        assert!(serializable(&b.m, rmw(&b)), "{op:?}");
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        let plan = PairPlan::plan(&b.m, &target, &dep).unwrap_or_else(|e| panic!("{op:?}: {e:?}"));
        assert_eq!(plan.serial, [rmw(&b)], "{op:?}");
        assert!(plan.coalesced.is_empty(), "{op:?}");
        assert_eq!(plan.ordered, plan.serial, "{op:?}: the serial loop still keeps low before high");
        assert_eq!(select(&b.m, &paired(target)).unwrap().model, WaveModel::LanePairs, "{op:?}");
    }
    let mut wide = lds_atomic(shared, AtomicOp::CmpSwap, true);
    let at = rmw(&wide);
    if let Op::Mem(a) = &mut wide.m.values[at.index()].op {
        a.result = Some(Ty::S(crate::v2::ir::Scalar::U64));
    }
    assert!(!serializable(&wide.m, at), "a 64-bit LDS atomic does not serialize");
    let dep = Dependence::analyze(&wide.m, Mode::Halves);
    let Err(V2Error::Refused(r)) = PairPlan::plan(&wide.m, &target, &dep) else {
        panic!("a 64-bit shared returning LDS atomic keeps F387");
    };
    assert_eq!(r.obligation, "lane pairs cannot order an order-dependent atomic's lanes");
    let b = returning_atomic(shared, false);
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    let plan = PairPlan::plan(&b.m, &target, &dep).unwrap();
    assert_eq!(plan.ordered.len(), 1, "a non-returning atomic only orders the halves");
    let own = |b: &mut Build, lane: ValueId| {
        let two = b.value(0, Ty::U32, Op::Bits(2));
        b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])))
    };
    let b = returning_atomic(own, true);
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    assert!(PairPlan::plan(&b.m, &target, &dep).is_ok(), "a lane-private returning atomic has no lane order to keep");
}

#[test]
fn non_returning_order_dependent_lds_atomics_refuse_pairs_while_order_free_ones_and_stores_pair() {
    let target = caps(Width::W32, true);
    let shared = |b: &mut Build, _| b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    for op in [AtomicOp::CmpSwap, AtomicOp::Swap, AtomicOp::Inc, AtomicOp::Dec] {
        let b = lds_atomic(shared, op, false);
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        let Err(V2Error::Refused(r)) = PairPlan::plan(&b.m, &target, &dep) else {
            panic!("{op:?}: halves race, so a shared non-returning {op:?} would lose guest lane order");
        };
        assert_eq!(r.obligation, "lane pairs cannot order an order-dependent atomic's lanes", "{op:?}");
        assert_ne!(select(&b.m, &options(target)).map(|r| r.model).ok(), Some(WaveModel::LanePairs), "{op:?}");
    }
    for op in [AtomicOp::Add, AtomicOp::Sub, AtomicOp::And, AtomicOp::Or, AtomicOp::Xor, AtomicOp::SMin, AtomicOp::UMin, AtomicOp::SMax, AtomicOp::UMax] {
        let b = lds_atomic(shared, op, false);
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        let plan = PairPlan::plan(&b.m, &target, &dep).unwrap_or_else(|e| panic!("{op:?}: {e:?}"));
        assert_eq!(plan.ordered, [rmw(&b)], "{op:?}");
        assert!(plan.coalesced.is_empty() && plan.serial.is_empty(), "{op:?}");
    }
    let own = |b: &mut Build, lane: ValueId| {
        let two = b.value(0, Ty::U32, Op::Bits(2));
        b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])))
    };
    let b = lds_atomic(own, AtomicOp::CmpSwap, false);
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    let plan = PairPlan::plan(&b.m, &target, &dep).unwrap();
    assert!(plan.ordered.is_empty(), "a lane-private compare-swap has no lane order to keep");
}

#[test]
fn plain_multi_lane_lds_stores_within_a_half_stay_accepted() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let at = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    b.effect(0, |after| lds_store(after, at, one));
    b.m.lds_bytes = 1024;
    b.m.verify().unwrap();
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    let plan = PairPlan::plan(&b.m, &caps(Width::W32, true), &dep).unwrap();
    assert_eq!(plan.ordered.len(), 1, "halves stay ordered");
    assert!(plan.coalesced.is_empty() && plan.serial.is_empty());
    assert_eq!(plan.stores, plan.ordered, "F510: lanes of a half storing one dword never race; one elected invocation stores");
    assert!(plan.joint(plan.stores[0]));
}

#[test]
fn returning_lds_adds_coalesce_at_uniform_and_lane_varying_addresses_while_other_ops_serialize() {
    let target = caps(Width::W32, true);
    let uniform = |b: &mut Build, _| b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    // `(lane & 1) << 2`: lanes share two dwords, which a waterfall over the active addresses serves one at a time.
    let varying = |b: &mut Build, lane: ValueId| {
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let bit = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, one])));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[bit, two])))
    };
    for (name, b) in [("uniform", returning_atomic(uniform, true)), ("varying", returning_atomic(varying, true))] {
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        let plan = PairPlan::plan(&b.m, &target, &dep).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(plan.coalesced, [rmw(&b)], "{name}");
        assert_eq!(plan.ordered, plan.coalesced, "{name}: the joint step still keeps low before high");
        assert!(plan.serial.is_empty(), "{name}: a returning add stays on the coalesced hot path");
        assert_eq!(select(&b.m, &paired(target)).unwrap().model, WaveModel::LanePairs, "{name}");
    }
    for op in SERIAL {
        let b = lds_atomic(varying, op, true);
        assert!(!coalescable(&b.m, rmw(&b)), "{op:?}");
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        let plan = PairPlan::plan(&b.m, &target, &dep).unwrap_or_else(|e| panic!("{op:?}: {e:?}"));
        assert_eq!((plan.serial.as_slice(), plan.coalesced.as_slice()), ([rmw(&b)].as_slice(), [].as_slice()), "{op:?}");
    }
    for address in [&uniform as &dyn Fn(&mut Build, ValueId) -> ValueId, &varying] {
        let mut wide = returning_atomic(address, true);
        let at = rmw(&wide);
        if let Op::Mem(a) = &mut wide.m.values[at.index()].op {
            a.result = Some(Ty::S(crate::v2::ir::Scalar::U64));
        }
        let dep = Dependence::analyze(&wide.m, Mode::Halves);
        assert!(!coalescable(&wide.m, at), "only 32-bit adds coalesce");
        assert!(PairPlan::plan(&wide.m, &target, &dep).is_err());
    }
}

/// 128 threads run `old = atomic_op(mem[user_sgpr], 1)` in `space` and store `old` to their own global slot.
fn shared_device_atomic(space: crate::v2::ir::MemSpace, op: AtomicOp) -> Build {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let at = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let rmw = b.effect(0, |after| {
        let Op::Mem(mut a) = global_store(after, at, one) else { unreachable!() };
        a.op = MemOp::Atomic { op, returns: true };
        a.space = space;
        a.result = Some(Ty::U32);
        Op::Mem(a)
    });
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let old = b.value(0, Ty::U32, Op::Loaded(crate::v2::ir::EffectId(rmw)));
    b.effect(0, |after| global_store(after, slot, old));
    b.m.verify().unwrap();
    b
}

#[test]
fn device_returning_atomics_pair_without_lane_order_while_lds_and_flat_keep_f387() {
    use crate::v2::ir::MemSpace;
    let target = caps(Width::W32, true);
    for space in [MemSpace::Global, MemSpace::Buffer, MemSpace::Image] {
        for op in [AtomicOp::Add, AtomicOp::CmpSwap, AtomicOp::UMax] {
            let b = shared_device_atomic(space, op);
            let dep = Dependence::analyze(&b.m, Mode::Halves);
            let plan = PairPlan::plan(&b.m, &target, &dep)
                .unwrap_or_else(|e| panic!("{space:?} {op:?}: hardware gives device atomics no lane order: {e:?}"));
            assert!(plan.ordered.is_empty(), "{space:?} {op:?}: nothing to order between the halves");
            let route = select(&b.m, &options(target)).unwrap();
            assert_eq!(route.model, WaveModel::LanePairs, "{space:?} {op:?}");
        }
    }
    let b = shared_device_atomic(MemSpace::Flat, AtomicOp::Add);
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    let Err(V2Error::Refused(r)) = PairPlan::plan(&b.m, &target, &dep) else {
        panic!("a flat atomic may hit LDS, so it keeps F387's lane order");
    };
    assert_eq!(r.obligation, "lane pairs cannot order an order-dependent atomic's lanes");
}

#[test]
fn ds_cmpst_rtn_on_lane_private_lds_pairs_and_shared_or_overlapping_serialize() {
    let target = caps(Width::W32, true);
    let shift = |b: &mut Build, lane: ValueId, k: u64| {
        let k = b.value(0, Ty::U32, Op::Bits(k));
        b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, k])))
    };
    // `V_IN_OFF = LocalId(0) << 2`, the gfx1036 matrix's `ds_cmpst_rtn_b32` address.
    let mut b = lds_atomic(|b, lane| shift(b, lane, 2), AtomicOp::CmpSwap, true);
    let lane = ValueId(b.m.values.iter().position(|v| v.op == Op::Sys(SysValue::LocalId(0))).unwrap() as u32);
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lane, user])));
    let slot = shift(&mut b, lane, 2);
    b.effect(0, |after| lds_store(after, slot, read));
    b.m.verify().unwrap();
    let Op::Mem(a) = &b.m.values.iter().find(|v| matches!(&v.op, Op::Mem(a) if matches!(a.op, MemOp::Atomic { .. }))).unwrap().op else {
        unreachable!()
    };
    assert_eq!(a.data.as_slice().len(), 2);
    assert!(lane_private(&b.m, a), "a compare-swap touches one dword per lane, not src + cmp");
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    let plan = PairPlan::plan(&b.m, &target, &dep).unwrap();
    assert!(plan.ordered.is_empty(), "{:?}", plan.ordered);
    assert_eq!(select(&b.m, &paired(target)).unwrap().model, WaveModel::LanePairs);
    assert!(plan.serial.is_empty(), "a lane-private compare-swap needs no serial loop");
    let serial = |b: Build| {
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        let plan = PairPlan::plan(&b.m, &target, &dep).unwrap_or_else(|e| panic!("{e:?}"));
        plan.serial == [rmw(&b)]
    };
    let shared = |b: &mut Build, _| b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    assert!(serial(lds_atomic(shared, AtomicOp::CmpSwap, true)));
    // Stride 2 under a 4-byte element: neighbouring lanes share bytes.
    assert!(serial(lds_atomic(|b, lane| shift(b, lane, 1), AtomicOp::CmpSwap, true)));
}

#[test]
fn mesh_pairs_still_need_complete_wave64_groups() {
    let mut b = witness();
    b.m.stage = HwStage::Ms;
    b.m.workgroup_size = Some([96, 1, 1]);
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    let Err(V2Error::Refused(r)) = PairPlan::plan(&b.m, &caps(Width::W32, true), &dep) else {
        panic!("a partial mesh group must refuse");
    };
    assert_eq!(r.obligation, "lane pairs need complete Wave64 groups");
}

#[test]
fn uniform_values_are_shared_and_varying_ones_duplicated() {
    let b = witness();
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    let plan = PairPlan::plan(&b.m, &caps(Width::W32, true), &dep).unwrap();
    let shared: Vec<_> = (0..b.m.values.len()).filter(|&i| plan.shared[i]).collect();
    let op = |i: usize| &b.m.values[i].op;
    for i in shared {
        assert!(
            !matches!(
                op(i),
                Op::Sys(SysValue::LocalId(_)) | Op::Mask(MaskOp::Ballot, _)
            ),
            "{:?}",
            op(i)
        );
    }
    let read =
        b.m.values
            .iter()
            .position(|v| matches!(v.op, Op::Lane(LaneOp::Read, _)))
            .unwrap();
    let half =
        b.m.values
            .iter()
            .position(|v| matches!(v.op, Op::Mask(MaskOp::Half { .. }, _)))
            .unwrap();
    assert!(
        plan.shared[read] && plan.shared[half],
        "wave scalars combine halves once"
    );
    assert!(
        plan.ordered.is_empty(),
        "lane-private stores need no ordering"
    );
}

#[test]
fn logical_lanes_and_coordinates_round_trip() {
    let dims = [16, 4, 2];
    let mut seen = [false; 128];
    for t in 0..64 {
        for high in [false, true] {
            let i = logical_index(t, high);
            assert!(!std::mem::replace(&mut seen[i as usize], true));
            assert_eq!(i % 64 >= 32, high);
            assert_eq!(i / 64, t / 32);
        }
    }
    assert!(seen.iter().all(|&s| s));
    assert_eq!(logical_coords(0, dims), [0, 0, 0]);
    assert_eq!(logical_coords(17, dims), [1, 1, 0]);
    assert_eq!(logical_coords(127, dims), [15, 3, 1]);
}

#[test]
fn f537_route_level_loop_varying_ds_write2_requires_handoff_in_lane_pairs() {
    use crate::v2::WavePlan;
    use crate::v2::certify::CertifiedRoute;
    use crate::v2::cfg::{BlockId, StructuredNode};
    use crate::v2::contracts::{
        ComputeLimits, LoopPolicy, SpirvEmitter, SpirvProfile, TargetCaps, V2Options,
    };
    use crate::v2::emit_spirv::Emitter;
    use crate::v2::ir::{Address, ExecMask, Input, IntOp, MemAccess, MemFlags, MemOp, MemSpace, Scalar, SysValue};
    let build_case = |loop_varying: bool| {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        b.m.lds_bytes = 1024;
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let stride = b.value(0, Ty::U32, Op::Bits(132));
        let l4 = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        let inv_and = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[user, one])));
        let inv_base = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[inv_and, stride])));
        let header = b.block();
        let body = b.block();
        let cont = b.block();
        let exit = b.block();
        b.jump(0, header);
        b.effect_phi(header);
        let i = b.phi(header, Ty::U32);
        b.jump(header, body);
        b.effect_phi(body);
        let base = if loop_varying {
            let i_and_1 = b.value(body, Ty::U32, Op::Int(IntOp::And, args(&[i, one])));
            b.value(body, Ty::U32, Op::Int(IntOp::Mul, args(&[i_and_1, stride])))
        } else {
            inv_base
        };
        let addr = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[l4, base])));
        let v2 = b.value(body, Ty::V(Scalar::U32, 2), Op::Compose(vec![lane, i]));
        let w = b.effect(body, |after| {
            Op::Mem(Box::new(MemAccess {
                after,
                op: MemOp::Store,
                space: MemSpace::Lds,
                descriptor: None,
                sampler: None,
                address: Address::Lds { address: addr, offsets: [0, 256] },
                data: args(&[v2]),
                result: None,
                format: None,
                dmask: 0,
                flags: MemFlags::default(),
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: None,
            }))
        });
        let next = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
        let more = b.value(body, Ty::BOOL, cmp_lt(next, user));
        b.branch(body, more, cont, exit);
        b.effect_phi(cont);
        b.jump(cont, header);
        b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)]);
        b.effect_phi(exit);
        b.close_effect_phis();
        b.m.regions = vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Loop {
                header: BlockId(header),
                body: vec![StructuredNode::Block(BlockId(body)), StructuredNode::Continue(BlockId(cont))],
                exit: vec![],
                continuing: BlockId(cont),
                merge: BlockId(exit),
            },
            StructuredNode::Return(BlockId(exit)),
        ];
        b.m.verify().unwrap();
        (b.m, w)
    };
    let opts = V2Options {
        loops: LoopPolicy { limit: 0, report_slot: None },
        ..V2Options::for_tests(TargetCaps {
            profile: SpirvProfile::new(true, false, true, false, false, false),
            compute: ComputeLimits::stage_limits(true, 32768, 1024, 1024, false, 16384, 128, 128),
            ..TargetCaps::for_tests(Width::W32)
        })
    };
    let (m_bad, w_bad) = build_case(true);
    let plan_bad = WavePlan::seal(CertifiedRoute::certify_selected(on_records(m_bad), opts).unwrap());
    let pairs_bad = plan_bad.route().pairs.as_ref().expect("loop-varying ds_write2 falls back to LanePairs");
    assert!(pairs_bad.ordered.contains(&w_bad), "LanePairs must classify temporal-hazard ds_write2 as ordered");
    assert!(pairs_bad.stores.contains(&w_bad), "LanePairs must route temporal-hazard ds_write2 through serial_store handoff");
    plan_bad.host().verify().unwrap();
    let out_bad = Emitter.encode(&plan_bad).unwrap();
    plan_bad.check_emission(&out_bad).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&out_bad.words, "vulkan1.3").unwrap_or_else(|e| panic!("{e}"));
    }
    let (m_inv, w_inv) = build_case(false);
    let dep_inv = Dependence::analyze(&m_inv, Mode::Halves);
    let pairs_inv = PairPlan::plan(&m_inv, &opts.target, &dep_inv).unwrap();
    assert!(!pairs_inv.ordered.contains(&w_inv), "loop-invariant ds_write2 stays lane-private");
}

fn int(b: &mut Build, block: usize, op: IntOp, x: ValueId, y: ValueId) -> ValueId {
    b.value(block, Ty::U32, Op::Int(op, args(&[x, y])))
}

fn bits(b: &mut Build, c: u64) -> ValueId {
    b.value(0, Ty::U32, Op::Bits(c))
}

/// The FFT passes' `(x << 2) + (x << 3)` = `12 * x` dword-triple index with `x = lane + (base << 8)`.
fn fft_address(b: &mut Build, block: usize, lane: ValueId, base: ValueId) -> ValueId {
    let (two, three, eight) = (bits(b, 2), bits(b, 3), bits(b, 8));
    let hi = int(b, block, IntOp::Shl, base, eight);
    let x = int(b, block, IntOp::Add, lane, hi);
    let x4 = int(b, block, IntOp::Shl, x, two);
    let x8 = int(b, block, IntOp::Shl, x, three);
    int(b, block, IntOp::Add, x4, x8)
}

/// One LDS store per guest lane (`LocalId(dim)`) at `address(lane, user)`: a dword, or a `ds_write2` of two dwords at `pair`.
fn lds_lane_store(
    size: [u32; 3],
    dim: u8,
    address: impl FnOnce(&mut Build, ValueId, ValueId) -> ValueId,
    pair: Option<[u16; 2]>,
) -> (Build, ValueId) {
    let mut b = Build::cs(Width::W64, size);
    b.m.lds_bytes = 32768;
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(dim)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let at = address(&mut b, lane, user);
    let store = match pair {
        Some(offsets) => {
            let v2 = b.value(0, Ty::V(crate::v2::ir::Scalar::U32, 2), Op::Compose(vec![lane, user]));
            b.effect(0, |after| {
                let Op::Mem(mut a) = lds_store(after, at, v2) else { unreachable!() };
                a.address = Address::Lds { address: at, offsets };
                Op::Mem(a)
            })
        }
        None => b.effect(0, |after| lds_store(after, at, lane)),
    };
    b.m.verify().unwrap();
    (b, store)
}

fn mem(b: &Build, x: ValueId) -> &MemAccess {
    let Op::Mem(a) = &b.m.values[x.index()].op else { panic!("{x:?} is no memory access") };
    a
}

/// `x` runs as an elected serial-store waterfall; plain LDS stores are only ever ordered through one.
fn waterfall(b: &Build, x: ValueId) -> bool {
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    let plan = PairPlan::plan(&b.m, &caps(Width::W32, true), &dep).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(plan.ordered.contains(&x), plan.stores.contains(&x), "an ordered plain LDS store is a serial store");
    plan.ordered.contains(&x)
}

#[test]
fn affine_injective_lds_stores_skip_the_serial_store_waterfall() {
    let fft = |b: &mut Build, lane, user| fft_address(b, 0, lane, user);
    // ddff4833: `ds_write2_b32 v, a, b offset1:1` at `12 * (LocalId(0) + (wg << 8))` over 256 threads.
    let (b, x) = lds_lane_store([256, 1, 1], 0, fft, Some([0, 4]));
    assert!(!lane_private(&b.m, mem(&b, x)), "affine lane keys cannot scale a uniform base: this is the new proof's case");
    assert!(!waterfall(&b, x), "12-byte lane stride holds both 4-byte elements");
    // 811d22a5: the same pass along `LocalId(1)` of a [1, 256, 1] group.
    let (b, x) = lds_lane_store([1, 256, 1], 1, fft, Some([0, 4]));
    assert!(!waterfall(&b, x));
    // `ds_write2st64_b32 v, a, b offset1:12` at `12 * x + 8`: the second element lands 3072 bytes on, past every lane's first.
    let st64 = |b: &mut Build, lane, user| {
        let x = fft_address(b, 0, lane, user);
        let eight = bits(b, 8);
        int(b, 0, IntOp::Add, x, eight)
    };
    let (b, x) = lds_lane_store([256, 1, 1], 0, st64, Some([0, 3072]));
    assert!(!waterfall(&b, x));
    // A butterfly permutation `user + ((lane & 7) << 5 | (lane >> 3) << 2)`.
    let butterfly = |b: &mut Build, lane, user| {
        let (seven, three, five, two) = (bits(b, 7), bits(b, 3), bits(b, 5), bits(b, 2));
        let lo = int(b, 0, IntOp::And, lane, seven);
        let lo = int(b, 0, IntOp::Shl, lo, five);
        let hi = int(b, 0, IntOp::Lshr, lane, three);
        let hi = int(b, 0, IntOp::Shl, hi, two);
        let index = int(b, 0, IntOp::Or, lo, hi);
        int(b, 0, IntOp::Add, user, index)
    };
    let (b, x) = lds_lane_store([64, 1, 1], 0, butterfly, None);
    assert!(!lane_private(&b.m, mem(&b, x)));
    assert!(!waterfall(&b, x), "a bit permutation of the lane is injective with a 4-byte stride");
    // `16 * (lane + user)` with `ds_write2` offsets 0 and 8: two dwords per 16-byte lane slot.
    let wide = |b: &mut Build, lane, user| {
        let sixteen = bits(b, 16);
        let x = int(b, 0, IntOp::Add, lane, user);
        int(b, 0, IntOp::Mul, x, sixteen)
    };
    let (b, x) = lds_lane_store([128, 1, 1], 0, wide, Some([0, 8]));
    assert!(!waterfall(&b, x));
    // `((lane + (user << 6)) & 63) << 2`: the uniform part's six low zero bits never reach the mask.
    let aligned = |b: &mut Build, lane, user| {
        let (six, mask, two) = (bits(b, 6), bits(b, 63), bits(b, 2));
        let hi = int(b, 0, IntOp::Shl, user, six);
        let x = int(b, 0, IntOp::Add, lane, hi);
        let x = int(b, 0, IntOp::And, x, mask);
        int(b, 0, IntOp::Shl, x, two)
    };
    let (b, x) = lds_lane_store([64, 1, 1], 0, aligned, None);
    assert!(!lane_private(&b.m, mem(&b, x)));
    assert!(!waterfall(&b, x));
}

#[test]
fn overlapping_or_wrapping_lds_lane_addresses_keep_the_serial_store_waterfall() {
    let scaled = |k: u64| {
        move |b: &mut Build, lane, user| {
            let k = bits(b, k);
            let x = int(b, 0, IntOp::Add, lane, user);
            int(b, 0, IntOp::Mul, x, k)
        }
    };
    let (b, x) = lds_lane_store([64, 1, 1], 0, scaled(2), None);
    assert!(waterfall(&b, x), "a 2-byte lane stride under a 4-byte store overlaps the next lane");
    let (b, x) = lds_lane_store([64, 1, 1], 0, scaled(4), Some([0, 4]));
    assert!(waterfall(&b, x), "lane 0's second element is lane 1's first");
    let (b, x) = lds_lane_store([64, 1, 1], 0, scaled(0x0800_0000), None);
    assert!(waterfall(&b, x), "lane 32's address wraps mod 2^32 onto lane 0's");
    let (b, x) = lds_lane_store([64, 1, 1], 0, scaled(4), None);
    assert!(!waterfall(&b, x), "control: the same stride with one element per lane is disjoint");
    // `((lane + user) & 63) << 2`: `user` may carry into the masked bits, so lanes may meet.
    let unaligned = |b: &mut Build, lane, user| {
        let (mask, two) = (bits(b, 63), bits(b, 2));
        let x = int(b, 0, IntOp::Add, lane, user);
        let x = int(b, 0, IntOp::And, x, mask);
        int(b, 0, IntOp::Shl, x, two)
    };
    let (b, x) = lds_lane_store([64, 1, 1], 0, unaligned, None);
    assert!(waterfall(&b, x));
}

/// F537 through the affine proof: a 12-byte lane stride in a loop whose uniform base is `12 * i` (loop-varying) or `user` (invariant).
#[test]
fn f537_affine_lds_store_with_a_loop_varying_base_keeps_the_waterfall_unless_a_barrier_separates_visits() {
    let build = |loop_varying: bool, with_barrier: bool| {
        let mut b = Build::cs(Width::W64, [256, 1, 1]);
        b.m.lds_bytes = 32768;
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let zero = bits(&mut b, 0);
        let one = bits(&mut b, 1);
        let header = b.block();
        let exit = b.block();
        b.jump(0, header);
        b.effect_phi(header);
        let i = b.phi(header, Ty::U32);
        let at = if loop_varying {
            let (x, twelve) = (int(&mut b, header, IntOp::Add, lane, i), bits(&mut b, 12));
            int(&mut b, header, IntOp::Mul, x, twelve)
        } else {
            fft_address(&mut b, header, lane, user)
        };
        let v2 = b.value(header, Ty::V(crate::v2::ir::Scalar::U32, 2), Op::Compose(vec![lane, i]));
        let w = b.effect(header, |after| {
            let Op::Mem(mut a) = lds_store(after, at, v2) else { unreachable!() };
            a.address = Address::Lds { address: at, offsets: [0, 4] };
            Op::Mem(a)
        });
        if with_barrier {
            b.effect(header, barrier);
        }
        let next = int(&mut b, header, IntOp::Add, i, one);
        let more = b.value(header, Ty::BOOL, cmp_lt(next, user));
        b.branch(header, more, header, exit);
        b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(header, 0), next)]);
        b.effect_phi(exit);
        b.close_effect_phis();
        b.m.verify().unwrap();
        (b, w)
    };
    let (b, w) = build(true, false);
    assert!(waterfall(&b, w), "F537: lanes of the next visit write where other lanes of this visit wrote");
    let (b, w) = build(true, true);
    assert!(!waterfall(&b, w), "a barrier after the store separates visits");
    let (b, w) = build(false, false);
    assert!(!waterfall(&b, w), "a loop-invariant base keeps visits on the same bytes per lane");
}

#[test]
fn mulhi_and_mad24_transpose_lds_store_is_lane_private_and_colliding_quotient_is_not() {
    let transpose = |b: &mut Build, lx: ValueId, _user: ValueId| {
        let ly = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(1)));
        let four = bits(b, 4);
        let y16 = int(b, 0, IntOp::Shl, ly, four);
        let tid = int(b, 0, IntOp::Add, lx, y16);
        let magic = bits(b, 3435973837);
        let hi = int(b, 0, IntOp::MulHi { signed: false }, tid, magic);
        let q = int(b, 0, IntOp::Lshr, hi, four);
        let twenty = bits(b, 20);
        let q20 = int(b, 0, IntOp::Mul24 { signed: false }, q, twenty);
        let r = int(b, 0, IntOp::Sub, tid, q20);
        let idx = b.value(0, Ty::U32, Op::Int(IntOp::Mad24 { signed: false }, args(&[r, twenty, q])));
        int(b, 0, IntOp::Shl, idx, four)
    };
    let (b, w) = lds_lane_store([16, 16, 1], 0, transpose, None);
    assert!(!waterfall(&b, w), "bijective MulHi/Mad24 20-wide transpose is lane-private");

    let colliding = |b: &mut Build, lx: ValueId, _user: ValueId| {
        let ly = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(1)));
        let four = bits(b, 4);
        let two = bits(b, 2);
        let y16 = int(b, 0, IntOp::Shl, ly, four);
        let tid = int(b, 0, IntOp::Add, lx, y16);
        let magic = bits(b, 3435973837);
        let hi = int(b, 0, IntOp::MulHi { signed: false }, tid, magic);
        let q = int(b, 0, IntOp::Lshr, hi, four);
        int(b, 0, IntOp::Shl, q, two)
    };
    let (b, w) = lds_lane_store([16, 16, 1], 0, colliding, None);
    assert!(waterfall(&b, w), "quotient alone collides across 20 lanes and must stay serialized");
}

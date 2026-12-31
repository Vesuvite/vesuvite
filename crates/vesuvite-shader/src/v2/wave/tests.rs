mod fp32;
mod graphics;

use super::build::*;
use super::dependence::Cross;
use super::*;
use crate::HwStage;
use crate::v2::contracts::WavePlan;

fn lane_local(b: &mut Build) -> ValueId {
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lane, user])))
}

#[test]
fn native_width_first_and_pins_only_when_supported() {
    let mut b = Build::cs(Width::W32, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let first = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(0, |after| lds_store(after, slot, first));
    b.m.verify().unwrap();
    let mut target = caps(Width::W32, true);
    let plan = select(&b.m, &options(target)).unwrap();
    assert_eq!(
        (plan.model, plan.pin),
        (WaveModel::Native(Width::W32), Some(Width::W32))
    );
    target.pin32_stages = 0;
    let plan = select(&b.m, &options(target)).unwrap();
    assert_eq!(
        (plan.model, plan.pin),
        (WaveModel::Native(Width::W32), None)
    );
    target.default_width = Width::W64;
    assert!(
        select(&b.m, &options(target)).is_err(),
        "unpinnable width-sensitive Wave32 on Wave64"
    );
    target.pin32_stages = 1 << HwStage::Cs as u32;
    let plan = select(&b.m, &options(target)).unwrap();
    assert_eq!(
        (plan.model, plan.pin),
        (WaveModel::Native(Width::W32), Some(Width::W32))
    );
    let route = Wave.lower(on_records(b.m), options(target)).unwrap();
    let e = WavePlan::seal(route).execution().clone();
    assert_eq!((e.effective, e.pinned), (Width::W32, Some(Width::W32)));
}

#[test]
fn f227_local_wave32_runs_unpinned_on_wave64() {
    let mut b = Build::ps(Width::W32);
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x, user])));
    b.effect(0, |after| export(after, sum));
    b.m.verify().unwrap();
    let mut target = caps(Width::W64, true);
    target.pin32_stages = 0;
    let plan = select(&b.m, &options(target)).unwrap();
    assert_eq!((plan.model, plan.pin), (WaveModel::WidthIndependent, None));
    let e = WavePlan::seal(Wave.lower(on_records(b.m), options(target)).unwrap())
        .execution()
        .clone();
    assert_eq!(
        (e.model, e.effective, e.pinned),
        (WaveModel::WidthIndependent, Width::W64, None)
    );
}

/// Wave64 guest: `if any(lane < user) { lds[lane] = half_hi(ballot) + mbcnt + readlane(lane, user) }`, then `lds[lane] = lane` or a bpermute.
fn wave_wide(size: [u32; 3], permute: bool) -> Module {
    let mut b = Build::cs(Width::W64, size);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let lt = b.value(0, Ty::BOOL, cmp_lt(lane, user));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[ballot])));
    let body = b.block();
    let exit = b.block();
    b.branch(0, any, body, exit);
    b.jump(body, exit);
    let hi = b.value(body, Ty::U32, Op::Mask(MaskOp::Half { high: true }, args(&[ballot])));
    let below = b.value(body, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: false }, args(&[ballot, user])));
    let read = b.value(body, Ty::U32, Op::Lane(LaneOp::Read, args(&[lane, user])));
    let sum = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[hi, below])));
    let sum = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[sum, read])));
    b.effect_phi(body);
    b.effect(body, |after| lds_store(after, slot, sum));
    b.effect_phi(exit);
    let data = if permute {
        b.value(exit, Ty::U32, Op::Lane(LaneOp::Bpermute, args(&[slot, lane])))
    } else {
        lane
    };
    b.effect(exit, |after| lds_store(after, slot, data));
    b.close_effect_phis();
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();
    b.m
}

#[test]
fn wave64_group_within_one_half_runs_as_one_subgroup() {
    let target = caps(Width::W32, true);
    for size in [[32, 1, 1], [25, 1, 1], [4, 4, 2], [1, 1, 1]] {
        let m = wave_wide(size, false);
        let dep = Dependence::analyze(&m, Mode::Halves);
        assert!(dep.independent(), "{size:?}: {:?}", dep.obstacles);
        let plan = select(&m, &options(target)).unwrap();
        assert_eq!((plan.model, plan.remap), (WaveModel::IndependentHalves, Remap::IndependentHalves));
    }
    let mut b = Build::cs(Width::W64, [32, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lt = b.value(0, Ty::BOOL, cmp_lt(lane, user));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    let hi = b.value(0, Ty::U32, Op::Mask(MaskOp::Half { high: true }, args(&[ballot])));
    let below = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: false }, args(&[ballot, user])));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[hi, below])));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(0, |after| lds_store(after, slot, sum));
    b.m.lds_bytes = 128;
    b.m.verify().unwrap();
    assert_eq!(emits(b.m, target), WaveModel::IndependentHalves);
    for size in [[64, 1, 1], [33, 1, 1], [8, 8, 1]] {
        assert!(!Dependence::analyze(&wave_wide(size, false), Mode::Halves).independent(), "{size:?}");
    }
    let permuted = Dependence::analyze(&wave_wide([32, 1, 1], true), Mode::Halves);
    assert!(permuted.obstacles.iter().any(|o| o.kind == Cross::Permute), "{:?}", permuted.obstacles);
}

/// shader_math_oracle `ms_ballot_code`: a Wave64 lane's `mbcnt_hi(m, mbcnt_lo(m, 0))` rank adds `popcount(m.lo)` in the high half, which only the other Wave32 subgroup holds.
#[test]
fn ms_full_ballot_rank_is_guest_wide_and_never_runs_as_halves() {
    let mut b = Build::new(HwStage::Ms, Width::W64, Some([128, 1, 1]));
    let ticket = lane_local(&mut b);
    let k128 = b.value(0, Ty::U32, Op::Bits(128));
    let lt = b.value(0, Ty::BOOL, cmp_lt(ticket, k128));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let lo = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: false }, args(&[ballot, zero])));
    let rank = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: true }, args(&[ballot, lo])));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[ticket, two])));
    b.effect(0, |after| lds_store(after, slot, rank));
    b.m.lds_bytes = 512;
    b.m.verify().unwrap();
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    assert!(
        dep.obstacles.iter().any(|o| o.site == dependence::Site::Value(lo) && o.kind == Cross::Mbcnt),
        "the high half's mbcnt_lo counts the low subgroup's lanes: {:?}",
        dep.obstacles
    );
    let plan = select(&b.m, &options(caps(Width::W32, true))).unwrap();
    assert_ne!(plan.model, WaveModel::IndependentHalves, "host-width ranks 0..31 are no Wave64 execution");
}

/// `x = bpermute(((lane & group) | (sel & 7)) << 2, lane)` stored per lane, as the lifter builds DPP8.
fn dpp8_gather(size: [u32; 3], group: u64) -> Module {
    let mut b = Build::cs(Width::W64, size);
    let k = |b: &mut Build, c: u64| b.value(0, Ty::U32, Op::Bits(c));
    let all = b.value(0, Ty::Mask, Op::Bits(u64::MAX));
    let zero = k(&mut b, 0);
    let lo = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: false }, args(&[all, zero])));
    let lane = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: true }, args(&[all, lo])));
    let (keep, seven, sel, two) = (k(&mut b, group), k(&mut b, 7), k(&mut b, 0o67452301), k(&mut b, 2));
    let base = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, keep])));
    let pick = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[sel, seven])));
    let from = b.value(0, Ty::U32, Op::Int(IntOp::Or, args(&[base, pick])));
    let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[from, two])));
    let x = b.value(0, Ty::U32, Op::Lane(LaneOp::Bpermute, args(&[addr, lane])));
    let local = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[local, two])));
    b.effect(0, |after| lds_store(after, slot, x));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();
    b.m
}

#[test]
fn dpp8_lane_gathers_stay_inside_their_half() {
    let target = caps(Width::W32, true);
    for size in [[64, 1, 1], [32, 1, 1], [1, 1, 1]] {
        let m = dpp8_gather(size, u64::from(!7u32));
        let dep = Dependence::analyze(&m, Mode::Halves);
        assert!(dep.independent(), "{size:?}: {:?}", dep.obstacles);
        assert_eq!(select(&m, &options(target)).unwrap().model, WaveModel::IndependentHalves);
    }
    let wide = Dependence::analyze(&dpp8_gather([64, 1, 1], u64::from(!63u32)), Mode::Halves);
    assert!(wide.obstacles.iter().any(|o| o.kind == Cross::Permute), "{:?}", wide.obstacles);
}

#[test]
fn wave32_guest_pins_32_on_a_wave64_host_that_can() {
    let mut b = Build::cs(Width::W32, [8, 4, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[ValueId(0)])));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let v = b.value(0, Ty::U32, Op::Select { condition: any, yes: one, no: zero });
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(0, |after| lds_store(after, slot, v));
    b.m.verify().unwrap();
    let mut target = caps(Width::W64, true);
    let cs = 1 << (HwStage::Cs as u32);
    target.pin32_stages = 0;
    target.pin64_stages = cs;
    assert!(select(&b.m, &options(target)).is_err(), "pin64 says nothing about pin32");
    target.pin32_stages = cs;
    let plan = select(&b.m, &options(target)).unwrap();
    assert_eq!((plan.model, plan.pin), (WaveModel::Native(Width::W32), Some(Width::W32)));
}

fn emits(m: Module, target: TargetCaps) -> WaveModel {
    let plan = WavePlan::seal(Wave.lower(on_records(m), options(target)).unwrap());
    let model = plan.execution().model;
    if crate::spirv_val::is_available_for("vulkan1.3") {
        plan.emit(&crate::v2::emit_spirv::Emitter).unwrap();
    }
    model
}

#[test]
fn wave64_guests_take_halves_and_keep_guest_lane_positions() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let high = b.value(0, Ty::U64, Op::Bits(0xFFFF_FFFF_0000_0000));
    let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[high])));
    let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mask])));
    let (one, zero) = (
        b.value(0, Ty::U32, Op::Bits(1)),
        b.value(0, Ty::U32, Op::Bits(0)),
    );
    let v = b.value(
        0,
        Ty::U32,
        Op::Select {
            condition: bit,
            yes: one,
            no: zero,
        },
    );
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(0, |after| lds_store(after, slot, v));
    b.m.lds_bytes = 512;
    b.m.verify().unwrap();
    assert!(Dependence::analyze(&b.m, Mode::Agnostic).independent());
    let mut target = caps(Width::W32, true);
    target.pin32_stages = 0;
    let plan = select(&b.m, &options(target)).unwrap();
    assert_eq!(
        (plan.model, plan.remap, plan.pin),
        (WaveModel::IndependentHalves, Remap::IndependentHalves, None),
        "a guest-positioned mask needs the guest half, which width independence drops"
    );
    assert_eq!(emits(b.m, target), WaveModel::IndependentHalves);
}

fn fp_mode(flush_input: bool, flush_output: bool, rounding: Rounding) -> FpMode {
    FpMode {
        precision: Precision::Single,
        rounding,
        nan: NanPolicy::PreservePayload,
        flush_input,
        flush_output,
        absolute: [false; 3],
        negate: [false; 3],
        negate_hi: [false; 3],
        scale: Scale::One,
        clamp: false,
        legacy: false,
        ieee: true,
        dx10_clamp: true,
    }
}

#[test]
fn selected_route_matches_independent_certification() {
    let opts = options(caps(Width::W32, true));
    let make = || Build::cs(Width::W64, [32, 1, 1]).m;
    let route = analyze_route(&make(), &opts).unwrap();
    assert_eq!(route.dependence.as_ref().unwrap().mode, Mode::Halves);
    let public = WavePlan::seal(CertifiedRoute::certify(make(), opts, route.plan.request()).unwrap());
    let selected = WavePlan::seal(Wave.lower(on_records(make()), opts).unwrap());
    assert_eq!(selected.execution(), public.execution());
    assert_eq!(selected.route().barriers, public.route().barriers);
    assert_eq!(selected.route().fp32, public.route().fp32);
}

#[test]
fn route_request_carries_the_plan() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let v = lane_local(&mut b);
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(0, |after| lds_store(after, slot, v));
    b.effect(0, barrier);
    b.m.verify().unwrap();
    let plan = select(&b.m, &options(caps(Width::W64, true))).unwrap();
    let req = plan.request();
    assert_eq!(req.model, WaveModel::Native(Width::W64));
    assert_eq!(req.barriers.0.len(), 1);
    assert_eq!(req.fp32_mode, plan.fp32.mode);
    assert!(Wave.lower(on_records(b.m), options(caps(Width::W64, true))).is_ok());
}

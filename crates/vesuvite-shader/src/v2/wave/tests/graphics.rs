use super::super::dependence::Reach;
use super::*;

fn ballot_bit(b: &mut Build, lane: ValueId) -> ValueId {
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lt = b.value(0, Ty::BOOL, cmp_lt(lane, user));
    let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mask])));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    b.value(
        0,
        Ty::U32,
        Op::Select {
            condition: bit,
            yes: one,
            no: zero,
        },
    )
}

#[test]
fn f263_graphics_halves_admit_lane_local_masks_and_in_half_shuffles() {
    let mut b = Build::ps(Width::W64);
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let v = ballot_bit(&mut b, x);
    b.effect(0, |after| export(after, v));
    b.m.verify().unwrap();
    let target = caps(Width::W32, true);
    assert!(Dependence::analyze(&b.m, Mode::Halves).independent());
    let plan = select(&b.m, &options(target)).unwrap();
    assert_eq!(
        (plan.model, plan.remap),
        (WaveModel::IndependentHalves, Remap::IndependentHalves)
    );
    assert_eq!(emits(b.m, target), WaveModel::IndependentHalves);

    let swizzled = |mut b: Build, lane: ValueId| {
        let v = b.value(0, Ty::U32, Op::Lane(LaneOp::Swizzle(0x041F), args(&[lane])));
        (b, v)
    };
    let mut g = Build::ps(Width::W64);
    let x = g.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let (mut g, v) = swizzled(g, x);
    g.effect(0, |after| export(after, v));
    g.m.verify().unwrap();
    assert_eq!(emits(g.m, target), WaveModel::IndependentHalves, "a xor-1 swizzle stays in its 32-lane half");

    let mut g = Build::ps(Width::W64);
    let x = g.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let v = g.value(0, Ty::U32, Op::Lane(LaneOp::Bpermute, args(&[x, x])));
    g.effect(0, |after| export(after, v));
    g.m.verify().unwrap();
    assert_eq!(select(&g.m, &options(target)).unwrap().model, WaveModel::LowHalfLaunched);
    let plan = WavePlan::seal(Wave.lower(on_records(g.m), options(target)).unwrap());
    let Err(V2Error::Refused(r)) = plan.emit(&crate::v2::emit_spirv::Emitter) else {
        panic!("a graphics permute to any lane may read a lane the host never runs");
    };
    assert_eq!(r.obligation, "fetch-inactive bpermute may read a lane the host never runs");

    let mut c = Build::cs(Width::W64, [128, 1, 1]);
    let lane = c.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (mut c, v) = swizzled(c, lane);
    let two = c.value(0, Ty::U32, Op::Bits(2));
    let slot = c.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    c.effect(0, |after| lds_store(after, slot, v));
    c.m.verify().unwrap();
    let plan = select(&c.m, &options(target)).unwrap();
    assert_eq!(plan.model, WaveModel::IndependentHalves);
    assert_eq!(plan.physical, Some([128, 1, 1]));
}

/// a6e1 @0x3254: `readlane(x, Any(Wqm(exec)) ? FindLsb(Wqm(exec)) : 0)` may name a helper the halves never prove covered.
fn wqm_first_read(b: &mut Build, x: ValueId) -> ValueId {
    let wqm = b.value(0, Ty::Mask, Op::Mask(MaskOp::Wqm, args(&[ValueId(0)])));
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[wqm])));
    let lsb = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[wqm])));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let lane = b.value(0, Ty::U32, Op::Select { condition: any, yes: lsb, no: zero });
    b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, lane])))
}

/// Opcodes of an emitted module; asserts spirv-val (when installed) and no `OpTypeFloat 64`.
fn checked_opcodes(plan: &WavePlan) -> Vec<u16> {
    let out = plan.emit(&crate::v2::emit_spirv::Emitter).unwrap();
    let words = &out.view().words;
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(words, "vulkan1.3").unwrap();
    }
    let (mut ops, mut i) = (Vec::new(), 5);
    while i < words.len() {
        assert!(!(words[i] as u16 == 22 && words.get(i + 2) == Some(&64)), "no Float64");
        ops.push(words[i] as u16);
        i += ((words[i] >> 16) as usize).max(1);
    }
    ops
}

#[test]
fn wave64_pixel_first_lane_reads_run_low_half_launched_on_wave32() {
    let target = caps(Width::W32, true);
    let build = || {
        let mut b = Build::ps(Width::W64);
        let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
        let read = wqm_first_read(&mut b, x);
        let first = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[x])));
        let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[read, first])));
        b.effect(0, |after| export(after, sum));
        b.m.verify().unwrap();
        b.m
    };
    let m = build();
    assert!(!Dependence::analyze(&m, Mode::Halves).independent(), "the halves cannot prove the helper read");
    let plan = select(&m, &options(target)).unwrap();
    assert_eq!((plan.model, plan.remap, plan.pin), (WaveModel::LowHalfLaunched, Remap::Identity, None), "a fixed Wave32 host needs no pin");
    let refusal = |r: Result<CertifiedRoute, V2Error>| match r {
        Err(V2Error::Refused(r)) => r.obligation,
        _ => "certified",
    };
    let wide = refusal(CertifiedRoute::certify(build(), options(caps(Width::W64, true)), plan.request()));
    assert_eq!(wide, "uncertified lane remapping", "a Wave64 host launches lanes 32..63");
    let mut c = Build::cs(Width::W64, [32, 1, 1]);
    let lane = c.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    c.effect(0, |after| lds_store(after, lane, lane));
    c.m.lds_bytes = 128;
    let mut creq = select(&c.m, &options(target)).unwrap().request();
    creq.model = WaveModel::LowHalfLaunched;
    creq.remap = Remap::Identity;
    assert_eq!(refusal(CertifiedRoute::certify(c.m, options(target), creq)), "uncertified lane remapping", "compute has its own partial-wave routes");
    let plan = WavePlan::seal(Wave.lower(on_records(m), options(target)).unwrap());
    assert_eq!(plan.model(), WaveModel::LowHalfLaunched);
    checked_opcodes(&plan);
}

/// 4536 @0x36b8: whole-wave `v_cndmask v, -1, x, exec` then `v_readlane v, 32` reads the identity lane 32 holds.
#[test]
fn low_half_launched_reads_of_lane_32_need_a_pinned_value() {
    const BROADCAST: u16 = 337;
    const SHUFFLE: u16 = 345;
    let target = caps(Width::W32, true);
    for pinned in [true, false] {
        let mut b = Build::ps(Width::W64);
        let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let v = if pinned {
            let on = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
            let ones = b.value(0, Ty::U32, Op::Bits(u64::from(u32::MAX)));
            b.value(0, Ty::U32, Op::Select { condition: on, yes: x, no: ones })
        } else {
            b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x, user])))
        };
        let k32 = b.value(0, Ty::U32, Op::Bits(32));
        let high = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[v, k32])));
        let first = wqm_first_read(&mut b, x);
        let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[first, high])));
        b.effect(0, |after| export(after, sum));
        b.m.verify().unwrap();
        assert_eq!(select(&b.m, &options(target)).unwrap().model, WaveModel::LowHalfLaunched, "pinned {pinned}");
        let lowered = Wave.lower(on_records(b.m), options(target));
        if !pinned {
            let Err(V2Error::Refused(r)) = lowered else {
                panic!("lane 32 holds FragCoord + user, which no host lane computes");
            };
            assert_eq!(r.obligation, "read of a never-launched lane whose value no host lane computes");
            continue;
        }
        let plan = WavePlan::seal(lowered.unwrap());
        assert_eq!(plan.route().pinned.constants.get(&high), Some(&u64::from(u32::MAX)));
        let ops = checked_opcodes(&plan);
        assert_eq!(ops.iter().filter(|&&o| o == BROADCAST || o == SHUFFLE).count(), 1, "only the first-lane read is a subgroup read");
    }
}

#[test]
fn graphics_halves_admit_exec_waterfalls_but_refuse_read_lane() {
    let target = caps(Width::W32, true);
    let mut b = Build::ps(Width::W64);
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let first = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[x])));
    let eq = b.value(0, Ty::BOOL, cmp_eq(x, first));
    let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mask])));
    let lsb = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[mask])));
    let picked = b.value(
        0,
        Ty::U32,
        Op::Select {
            condition: any,
            yes: lsb,
            no: user,
        },
    );
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[picked, first])));
    b.effect(0, |after| export(after, sum));
    b.m.verify().unwrap();
    let plan = select(&b.m, &options(target)).unwrap();
    assert_eq!(
        (plan.model, plan.remap),
        (WaveModel::IndependentHalves, Remap::IndependentHalves)
    );
    assert_eq!(emits(b.m, target), WaveModel::IndependentHalves);

    let mut g = Build::ps(Width::W64);
    let x = g.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let user = g.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let read = g.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, user])));
    g.effect(0, |after| export(after, read));
    g.m.verify().unwrap();
    let dep = Dependence::analyze(&g.m, Mode::Halves);
    assert_eq!(
        dep.obstacles.iter().map(|o| o.kind).collect::<Vec<_>>(),
        [Cross::ReadLane]
    );
    let plan = WavePlan::seal(Wave.lower(on_records(g.m), options(target)).unwrap());
    assert_eq!(plan.model(), WaveModel::LowHalfLaunched);
    let Err(V2Error::Refused(r)) = plan.emit(&crate::v2::emit_spirv::Emitter) else {
        panic!("a graphics readlane of any lane may name one the host never runs");
    };
    assert_eq!(r.obligation, "lane read of a pixel lane the host may not run");
}

#[test]
fn graphics_halves_emit_lifted_readfirstlane_waterfalls() {
    let target = caps(Width::W32, true);
    let mut b = Build::ps(Width::W64);
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let exec = b.m.blocks[0].exec.0;
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[exec])));
    let lsb = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[exec])));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let lane = b.value(0, Ty::U32, Op::Select { condition: any, yes: lsb, no: zero });
    let first = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, lane])));
    let eq = b.value(0, Ty::BOOL, cmp_eq(x, first));
    let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
    let picked = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[mask, exec])));
    let next = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[picked])));
    let again = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, next])));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[first, again])));
    b.effect(0, |after| export(after, sum));
    b.m.verify().unwrap();
    let plan = select(&b.m, &options(target)).unwrap();
    assert_eq!(
        (plan.model, plan.remap),
        (WaveModel::IndependentHalves, Remap::IndependentHalves)
    );
    assert_eq!(emits(b.m, target), WaveModel::IndependentHalves);
}

/// `more = (u64(lo(exec), hi(exec)) & !bits(ballot(x < user))) != 0`: a loop's lane bookkeeping kept as SGPR data; branches on or exports `more`.
fn exec_bits_branch(swizzled: bool, branch: bool) -> Module {
    let mut b = Build::ps(Width::W64);
    let mut x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    if swizzled {
        x = b.value(0, Ty::U32, Op::Lane(LaneOp::Swizzle(0x041F), args(&[x])));
    }
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let exec = b.m.blocks[0].exec.0;
    let lo = b.value(0, Ty::U32, Op::Mask(MaskOp::Half { high: false }, args(&[exec])));
    let hi = b.value(0, Ty::U32, Op::Mask(MaskOp::Half { high: true }, args(&[exec])));
    let pair = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![lo, hi]));
    let live = b.value(0, Ty::U64, Op::Bitcast(pair));
    let lt = b.value(0, Ty::BOOL, cmp_lt(x, user));
    let done = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    let done = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[done])));
    let left = b.value(0, Ty::U64, Op::Int(IntOp::AndN2, args(&[live, done])));
    let zero = b.value(0, Ty::U64, Op::Bits(0));
    let more = b.value(
        0,
        Ty::BOOL,
        Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, args(&[left, zero])),
    );
    if branch {
        let body = b.block();
        let exit = b.block();
        b.branch(0, more, body, exit);
        b.effect_phi(body);
        b.effect(body, |after| export(after, x));
        b.jump(body, exit);
        b.effect_phi(exit);
        b.close_effect_phis();
    } else {
        let v = b.value(0, Ty::U32, Op::Select { condition: more, yes: x, no: user });
        b.effect(0, |after| export(after, v));
    }
    b.m.verify().unwrap();
    b.m
}

#[test]
fn graphics_halves_emit_exec_masks_kept_as_data() {
    let target = caps(Width::W32, true);
    let plan = select(&exec_bits_branch(false, true), &options(target)).unwrap();
    assert_eq!((plan.model, plan.remap), (WaveModel::IndependentHalves, Remap::IndependentHalves));
    assert_eq!(emits(exec_bits_branch(false, false), target), WaveModel::IndependentHalves);
    for branch in [false, true] {
        let plan = select(&exec_bits_branch(true, branch), &options(target)).unwrap();
        assert_eq!(plan.model, WaveModel::IndependentHalves, "a ballot of in-half shuffled data stays half-local");
    }
    assert_eq!(emits(exec_bits_branch(true, false), target), WaveModel::IndependentHalves);
}

#[test]
fn f263_killed_lanes_feed_quad_reads_only_inside_their_half() {
    let mut b = Build::ps(Width::W64);
    let x = b.value(0, Ty::F32, Op::Sys(SysValue::FragCoord(0)));
    let quad = LaneOp::Dpp {
        ctrl: DppCtrl::Quad(QuadPerm([1, 0, 3, 2])),
        row_mask: 0xF,
        bank_mask: 0xF,
        bound_ctrl: false,
        fetch_inactive: false,
    };
    let swap = b.value(0, Ty::F32, Op::Lane(quad, args(&[x, x])));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let kill = b.value(0, Ty::BOOL, cmp_lt(zero, user));
    b.effect(0, |after| {
        Op::Io(Box::new(IoAccess {
            after,
            op: IoOp::Kill {
                condition: Some(kill),
            },
            lanes: ExecMask(ValueId(0)),
            guard: None,
        }))
    });
    b.effect(0, |after| export(after, swap));
    b.m.verify().unwrap();
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    assert!(dep.independent(), "{:?}", dep.obstacles);
    assert_eq!(dep.reach[swap.index()], Reach::Quad);
    let plan = select(&b.m, &options(caps(Width::W32, true))).unwrap();
    assert_eq!(plan.model, WaveModel::IndependentHalves);
    assert!(plan.quad_derivatives);
}

/// Opcodes of the entry module a halves route emits (spirv-val runs when installed).
fn halves_opcodes(m: Module) -> Vec<u16> {
    let plan = WavePlan::seal(Wave.lower(on_records(m), options(caps(Width::W32, true))).unwrap());
    assert_eq!(plan.execution().model, WaveModel::IndependentHalves);
    let out = plan.emit(&crate::v2::emit_spirv::Emitter).unwrap();
    let words = &out.view().words;
    let mut ops = Vec::new();
    let mut i = 5;
    while i < words.len() {
        ops.push(words[i] as u16);
        i += ((words[i] >> 16) as usize).max(1);
    }
    ops
}

#[test]
fn pixel_pinned_and_unlaunched_reads_emit_without_a_collective() {
    const BROADCAST: u16 = 337;
    const SHUFFLE: u16 = 345;
    for peel in [false, true] {
        let mut b = Build::ps(Width::W64);
        let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let wqm = b.value(0, Ty::Mask, Op::Mask(MaskOp::Wqm, args(&[ValueId(0)])));
        let lt = b.value(0, Ty::BOOL, cmp_lt(x, user));
        let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
        let m = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[wqm, ballot])));
        let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m])));
        let mut w = b.value(0, Ty::U32, Op::Select { condition: bit, yes: user, no: x });
        if peel {
            let k = b.value(0, Ty::U32, Op::Bits(80));
            w = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[w, k])));
        }
        let all = b.value(0, Ty::Mask, Op::Bits(u64::MAX));
        let on = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), all])));
        let on = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[on])));
        let identity = b.value(0, Ty::U32, Op::Bits(0));
        let v = b.value(0, Ty::U32, Op::Select { condition: on, yes: x, no: identity });
        let k32 = b.value(0, Ty::U32, Op::Bits(32));
        let high = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[v, k32])));
        let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[m])));
        let lsb = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[m])));
        let lane = b.value(0, Ty::U32, Op::Select { condition: any, yes: lsb, no: k32 });
        let first = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[w, lane])));
        let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[first, high])));
        b.effect(0, |after| export(after, sum));
        b.m.verify().unwrap();
        // F384: an empty `m` reads lane 32, which holds `FragCoord + 80`: neither a known constant nor an unspecified input.
        if peel {
            let plan = WavePlan::seal(Wave.lower(on_records(b.m), options(caps(Width::W32, true))).unwrap());
            assert_eq!(plan.model(), WaveModel::LowHalfLaunched);
            assert!(plan.emit(&crate::v2::emit_spirv::Emitter).is_err(), "peel: the empty-mask read refuses");
            continue;
        }
        if crate::spirv_val::is_available_for("vulkan1.3") {
            let ops = halves_opcodes(b.m);
            assert!(!ops.contains(&BROADCAST) && !ops.contains(&SHUFFLE), "no subgroup read");
        }
    }
}

/// e18931c72af42e46: a 32-thread Wave64 group's whole-wave `v_cndmask v, 0, x, exec`, a `v_add_f32` step, then `v_readlane v, 32`; `bump` makes lane 32 hold `x + 5`.
fn compute_unlaunched_read(bump: bool) -> Module {
    let mut b = Build::cs(Width::W64, [32, 1, 1]);
    b.m.lds_bytes = 128;
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let launched = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
    let identity = b.value(0, Ty::U32, Op::Bits(0));
    let mut v = b.value(0, Ty::U32, Op::Select { condition: launched, yes: x, no: identity });
    if bump {
        let five = b.value(0, Ty::U32, Op::Bits(5));
        let all = b.value(0, Ty::BOOL, Op::Bits(1));
        let bumped = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x, five])));
        v = b.value(0, Ty::U32, Op::Select { condition: all, yes: bumped, no: v });
    }
    let mode = fp_mode(false, false, Rounding::NearestEven);
    let vf = b.value(0, Ty::F32, Op::Bitcast(v));
    let sum = b.value(0, Ty::F32, Op::Fp(FpOp::Add, args(&[vf, vf]), mode));
    let k32 = b.value(0, Ty::U32, Op::Bits(32));
    let high = b.value(0, Ty::F32, Op::Lane(LaneOp::Read, args(&[sum, k32])));
    let high = b.value(0, Ty::U32, Op::Bitcast(high));
    let four = b.value(0, Ty::U32, Op::Bits(4));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[x, four])));
    b.effect(0, |after| lds_store(after, slot, high));
    b.m.verify().unwrap();
    b.m
}

/// A Wave64 pixel program with the shader_math_oracle PS frame: root constants s0..s3, a table with one UAV at s4, CBV s[6:7], one `SV_Target`.
fn oracle_ps(words: &[u32]) -> (Vec<u8>, crate::NativeProgram) {
    use crate::{ResourceType, RootParam, RootType, StageIo, UsedResource};
    let param = |root, sgprs, user_data, slot| RootParam { root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot };
    let used = |kind, root, dwords, user_data, slot| UsedResource { kind, root, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords, user_data, slot };
    let native = crate::NativeProgram {
        stage: HwStage::Ps,
        wave64: true,
        vgprs: 64,
        layout: vec![param(RootType::Constants, 4, 0, 0), param(RootType::Table, 1, 4, 1), param(RootType::Descriptor, 2, 6, 2)],
        used: vec![used(ResourceType::Uav, RootType::Table, 4, 4, 1), used(ResourceType::Cbv, RootType::Descriptor, 0, 6, 2)],
        io: StageIo::Ps { inputs: Vec::new(), input_addr: 0x0300, db_shader_control: 0, patches: Vec::new() },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut osg1 = Vec::new();
    for w in [1u32, 8, 0, 8 + 32, 0, 64, 1, 0] {
        osg1.extend(w.to_le_bytes());
    }
    osg1.extend([0x0f, 0, 0, 0, 0, 0, 0, 0]);
    osg1.extend(b"SV_Target\0");
    let mut c = b"DXBC".to_vec();
    c.extend([0; 16]);
    c.extend([1, 0, 0, 0]);
    c.extend(((0x24 + 8 + osg1.len()) as u32).to_le_bytes());
    c.extend(1u32.to_le_bytes());
    c.extend(0x24u32.to_le_bytes());
    c.extend(b"OSG1");
    c.extend((osg1.len() as u32).to_le_bytes());
    c.extend(osg1);
    (c, native)
}

/// `s5 = 0; s_load_dwordx4 s[12:15], s[4:5]`: the UAV the programs write, in as many dwords as shader_math_oracle takes to build it from a root address.
const LOAD_UAV: [u32; 6] = [0xBE85_0380, 0xF408_0302, 0xFA00_0000, 0xBF80_0000, 0xBF80_0000, 0xBF80_0000];

/// shader_math_oracle `ps_wide_latch_code_cap(cap)`: a WQM loop of `readlane(tag, ff1(live & exec))` whose trip count is the wave's widest `x + y - 7`, then ticketed stores below `cap`.
fn oracle_ps_wide_latch(cap: u32) -> Vec<u32> {
    let mut w = vec![
        0xBE92047E, 0xBEFE0A7E, 0x7E040F00, 0x7E060F01, 0x34080683, 0x38080902, 0x7E0A02FF, 0x00005000, 0x380A0905, 0x4A0C0702,
        0x7D820C87, 0x4E0E0C87, 0x020C0E80, 0xBE940380, 0x878A7E12, 0xBE95140A, 0xD7600016, 0x02002B05, 0x7E100216, 0x80148114,
        0x7D820C14, 0xBF87FFF8, 0xBEFE0412, 0x7E120214, LOAD_UAV[0], LOAD_UAV[1], LOAD_UAV[2], LOAD_UAV[3], LOAD_UAV[4], LOAD_UAV[5],
        0x7E160281, 0x7E180280, 0xE0C85000, 0x80030B0C, 0xBF8C0000, 0x7D8816FF, cap, 0xBE98246A, 0xBF880009, 0x34141684,
    ];
    w.extend([0xE0701010, 0x8003020A, 0xE0701014, 0x8003030A, 0xE0701018, 0x8003090A, 0xE070101C, 0x8003080A]);
    w.extend([0xBEFE0418, 0xF800180F, 0x08090302, 0xBF810000]);
    w
}

/// shader_math_oracle `ps_readfirstlane_demote_code`: kill `x == 7` (all-dead waves export null), then `readlane(tag, ff1(live))` and `readfirstlane` under WQM.
const ORACLE_PS_READFIRSTLANE_DEMOTE: [u32; 55] = [
    0xBE92047E, 0xBEFE0A7E, 0x7E040F00, 0x7E060F01, 0x34080683, 0x38080902, 0x7E0A02FF, 0x00006000, 0x380A0905, 0x7E0C02FF,
    0x00007000, 0x380C0906, 0x7DA40487, 0x8A927E12, 0xBF840025, 0xBEFE0A12, 0x878A7E12, 0xBE95140A, 0xD7600016, 0x02002B05,
    0x7E100216, 0x7E2E0506, 0x7E120217, 0xBEFE0412, LOAD_UAV[0], LOAD_UAV[1], LOAD_UAV[2], LOAD_UAV[3], LOAD_UAV[4], LOAD_UAV[5],
    0x7E160281, 0x7E180280, 0xE0C85000, 0x80030B0C, 0xBF8C0000, 0x7D8816FF, 0x00000100, 0xBE98246A, 0xBF880009, 0x34141684,
    0xE0701010, 0x8003020A, 0xE0701014, 0x8003030A, 0xE0701018, 0x8003080A, 0xE070101C, 0x8003090A, 0xBEFE0418, 0xF800180F,
    0x09080302, 0xBF810000, 0xF8001890, 0x00000000, 0xBF810000,
];

/// The route and pin an oracle pixel program translates with on `target`, or its refusal and `Mode::Halves` obstacles.
fn oracle_ps_route(words: &[u32], target: TargetCaps) -> (Result<(WaveModel, Option<Width>), V2Error>, Vec<String>) {
    struct Tap(Option<(WaveModel, Option<Width>)>);
    impl crate::v2::driver::Observer for Tap {
        fn planned(&mut self, plan: &WavePlan) {
            self.0 = Some((plan.model(), plan.execution().pinned));
        }
    }
    let (container, native) = oracle_ps(words);
    let mut tap = Tap(None);
    let out = crate::v2::driver::run(&container, &native, options(target), &mut tap);
    let obstacles = match &out {
        Ok(o) => {
            assert!(crate::spirv_val::is_available_for("vulkan1.3"), "the oracle witnesses need spirv-val");
            crate::spirv_val::validate_words(&o.view().words, "vulkan1.3").expect("spirv-val");
            Vec::new()
        }
        Err(_) => crate::v2::inspect::inspect(&container, &native, options(target), &Default::default()).obstacles,
    };
    (out.map(|_| tap.0.expect("a translated program has a route")), obstacles)
}

/// shader_math_oracle PS Wave64 witnesses: an `s_ff1` read of the launch mask, or of a mask whose per-half `Any` guards the read, names a lane in every running half.
#[test]
fn oracle_ps_wave64_first_of_live_lanes_run_as_unpinned_halves() {
    let nv = caps(Width::W32, true);
    let mut radv = caps(Width::W64, true);
    radv.pin32_stages |= 1 << HwStage::Ps as u32;
    radv.pin64_stages = radv.pin32_stages;
    for (name, words) in [("wide_latch", oracle_ps_wide_latch(256)), ("overflow_guard", oracle_ps_wide_latch(4))] {
        let (route, obstacles) = oracle_ps_route(&words, nv);
        assert_eq!(route.ok(), Some((WaveModel::IndependentHalves, None)), "{name}: {obstacles:?}");
        let (route, _) = oracle_ps_route(&words, radv);
        assert_eq!(route.ok(), Some((WaveModel::Native(Width::W64), Some(Width::W64))), "{name}: RADV may run a fragment stage at 32 unpinned");
    }
    let (container, native) = oracle_ps(&ORACLE_PS_READFIRSTLANE_DEMOTE);
    let obstacles = crate::v2::inspect::inspect(&container, &native, options(nv), &Default::default()).obstacles;
    assert!(
        obstacles.len() == 1 && obstacles[0].contains("@0x54"),
        "the guarded s_ff1 read at 0x48 is admitted; only the WQM readfirstlane at 0x54 remains: {obstacles:?}"
    );
    let (route, _) = oracle_ps_route(&ORACLE_PS_READFIRSTLANE_DEMOTE, nv);
    assert_eq!(route.ok(), Some((WaveModel::LowHalfLaunched, None)), "a WQM readfirstlane may name a helper of lanes 0..31, as on a Wave64 host");
}

/// RADV host64 ran `Native(W64)` with 32 invocations: `Broadcast(v, 32)` read an invocation that does not exist (unstable); host32 halves read lane `32 & 31`.
#[test]
fn compute_reads_of_never_launched_lanes_emit_the_constant_on_both_host_widths() {
    const BROADCAST: u16 = 337;
    const SHUFFLE: u16 = 345;
    for (host, model) in [(Width::W64, WaveModel::Native(Width::W64)), (Width::W32, WaveModel::IndependentHalves)] {
        let m = compute_unlaunched_read(false);
        let read = (0..m.values.len())
            .map(|i| ValueId(i as u32))
            .find(|&id| matches!(m.values[id.index()].op, Op::Lane(LaneOp::Read, _)))
            .unwrap();
        let plan = WavePlan::seal(Wave.lower(on_records(m), options(caps(host, true))).unwrap());
        assert_eq!(plan.model(), model, "{host:?}");
        assert_eq!(plan.route().pinned.constants.get(&read), Some(&0), "{host:?}: lane 32 holds the whole-wave zero");
        let out = plan.emit(&crate::v2::emit_spirv::Emitter).unwrap();
        let words = &out.view().words;
        let mut i = 5;
        while i < words.len() {
            let op = words[i] as u16;
            assert!(op != BROADCAST && op != SHUFFLE, "{host:?}: no subgroup read of a lane no invocation holds");
            i += ((words[i] >> 16) as usize).max(1);
        }
        let err = Wave.lower(on_records(compute_unlaunched_read(true)), options(caps(host, true))).err();
        assert!(err.is_some(), "{host:?}: lane 32 holds LocalId + 5, which no host lane computes");
    }
}

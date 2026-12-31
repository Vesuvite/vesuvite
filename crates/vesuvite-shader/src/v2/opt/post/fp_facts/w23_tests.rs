use super::*;
use crate::HwStage;
use crate::v2::cfg::{Block, BlockId, EdgeId, StructuredNode, Terminator};
use crate::v2::ir::{
    Address, Args, CmpOp, CvtOp, DppCtrl, EffectId, ExecMask, FpMode, HostOp, ImageOp, Input,
    IntOp, Interface, LaneOp, LodMode, MemAccess, MemFlags, MemOp, MemSpace, MixDst, MixSel,
    MixSrc, NanPolicy, Rounding, SampleKind, Scale, ShuffleKind, Ty, Value, Width,
};

fn fp_mode() -> FpMode {
    FpMode {
        precision: Precision::Single,
        rounding: Rounding::NearestEven,
        nan: NanPolicy::PreservePayload,
        flush_input: false,
        flush_output: false,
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

fn ids(a: &[u32]) -> Args {
    Args::new(&a.iter().map(|&i| ValueId(i)).collect::<Vec<_>>())
}

fn fp_with(fop: FpOp, a: &[u32], edit: impl FnOnce(&mut FpMode)) -> Op {
    let mut m = fp_mode();
    edit(&mut m);
    Op::Fp(fop, ids(a), m)
}

fn fp(fop: FpOp, a: &[u32]) -> Op {
    fp_with(fop, a, |_| {})
}

fn legacy(fop: FpOp, a: &[u32]) -> Op {
    fp_with(fop, a, |m| m.legacy = true)
}

fn val(ty: Ty, op: Op) -> Value {
    Value { offset: 0, ty, op, guard: None }
}

fn k(x: f32) -> Value {
    val(Ty::F32, Op::Bits(u64::from(x.to_bits())))
}

fn raw_module(values: Vec<Value>) -> Module {
    let body = (0..values.len() as u32).map(ValueId).collect();
    Module {
        stage: HwStage::Cs,
        guest: Width::W32,
        entry: BlockId(0),
        workgroup_size: Some([32, 1, 1]),
        blocks: vec![Block::new(ExecMask(ValueId(0)), body, Terminator::Return)],
        values,
        regions: vec![StructuredNode::Return(BlockId(0))],
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    }
}

#[test]
fn may_be_inf_roots_and_propagation_through_dataflow_ops() {
    let (e0, e1) = (EdgeId { from: BlockId(0), successor: 0 }, EdgeId { from: BlockId(0), successor: 1 });
    let mut values = vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::Effect, Op::EntryEffect),
    ];
    let mut add = |v| {
        let id = values.len() as u32;
        values.push(v);
        id
    };
    let x = add(val(Ty::F32, Op::Input(Input::UserSgpr(0))));
    let y = add(val(Ty::F32, Op::Input(Input::UserSgpr(1))));
    let cond = add(val(Ty::BOOL, Op::Input(Input::UserSgpr(2))));
    let lane = add(val(Ty::U32, Op::Bits(0)));
    let zero = add(k(0.0));
    let one = add(k(1.0));
    let two = add(k(2.0));
    let sign_xor = add(val(Ty::U32, Op::Bits(0x8000_0000)));
    let f32_pos_inf = add(val(Ty::F32, Op::Bits(0x7f80_0000)));
    let f32_neg_inf = add(val(Ty::F32, Op::Bits(0xff80_0000)));
    let f32_nan = add(val(Ty::F32, Op::Bits(0x7fc0_0000)));
    let u32_f32_inf = add(val(Ty::U32, Op::Bits(0x7f80_0000)));
    let u32_not_f32_inf = add(val(Ty::U32, Op::Bits(0x0000_7c00)));
    let f16_inf = add(val(Ty::F16, Op::Bits(0x7c00)));
    let f16x2_lo_inf = add(val(Ty::F16X2, Op::Bits(0x3c00_7c00)));
    let f16x2_hi_inf = add(val(Ty::F16X2, Op::Bits(0xfc00_3c00)));
    let f16x2_fin = add(val(Ty::F16X2, Op::Bits(0x3c00_3c00)));

    let r_log2 = add(val(Ty::F32, fp(FpOp::Log2, &[x])));
    let r_rcp = add(val(Ty::F32, fp(FpOp::Rcp, &[x])));
    let r_rcp_iflag = add(val(Ty::F32, fp(FpOp::RcpIflag, &[x])));
    let r_rsq = add(val(Ty::F32, fp(FpOp::Rsq, &[x])));
    let r_exp2 = add(val(Ty::F32, fp(FpOp::Exp2, &[x])));
    let r_div_scale = add(val(Ty::F32, fp(FpOp::DivScale { numerator: true, flag: false }, &[x, y, x])));
    let r_div_flag = add(val(Ty::BOOL, fp(FpOp::DivScale { numerator: true, flag: true }, &[x, y, x])));
    let r_div_fmas = add(val(Ty::F32, fp(FpOp::DivFmas, &[x, y, one])));
    let r_div_fixup = add(val(Ty::F32, fp(FpOp::DivFixup, &[x, y, one])));
    let r_guarded = add(Value {
        offset: 0,
        ty: Ty::F32,
        op: fp(FpOp::Rcp, &[two]),
        guard: Some(ExecMask(ValueId(0))),
    });

    let p_bitcast = add(val(Ty::U32, Op::Bitcast(ValueId(r_rcp))));
    let p_sign_mask = add(val(Ty::U32, Op::Int(IntOp::Xor, ids(&[p_bitcast, sign_xor]))));
    let p_select = add(val(Ty::F32, Op::Select { condition: ValueId(cond), yes: ValueId(one), no: ValueId(r_log2) }));
    let p_phi = add(val(Ty::F32, Op::Phi(vec![(e0, ValueId(one)), (e1, ValueId(p_select))])));
    let p_min = add(val(Ty::F32, fp(FpOp::Min, &[p_phi, one])));
    let p_max = add(val(Ty::F32, fp(FpOp::Max, &[r_rsq, zero])));
    let p_sign_mod = add(val(Ty::F32, Op::Host(HostOp::FpSignMod { value: ValueId(r_exp2), abs: true, neg: true })));
    let p_ftz = add(val(Ty::F32, Op::Host(HostOp::Ftz32 { value: ValueId(r_rcp), inline: true, pos_zero: false, nonneg: false })));
    let p_bcast = add(val(Ty::F32, Op::Host(HostOp::SubgroupBroadcast { value: ValueId(r_rcp), lane: ValueId(lane) })));
    let p_shfl = add(val(Ty::F32, Op::Host(HostOp::Shuffle { kind: ShuffleKind::Xor, value: ValueId(r_rcp), lane: ValueId(lane) })));
    let p_pair = add(val(Ty::F32, Op::Host(HostOp::PairRead { lo: ValueId(one), hi: ValueId(r_rcp), lane: None, exec: None })));
    let p_lane_rf = add(val(Ty::F32, Op::Lane(LaneOp::ReadFirst, ids(&[r_rcp]))));
    let p_lane_dpp = add(val(Ty::F32, Op::Lane(LaneOp::Dpp { ctrl: DppCtrl::RowMirror, row_mask: 0xf, bank_mask: 0xf, bound_ctrl: false, fetch_inactive: false }, ids(&[one, r_rcp]))));
    let p_cvt = add(val(Ty::F32, Op::Cvt(CvtOp::Float, ids(&[f16_inf]), fp_mode())));
    let p_sqrt = add(val(Ty::F32, fp(FpOp::Sqrt, &[r_exp2])));

    // Compose/Extract per-lane precision: lane 0 is non-Inf unknown (`x`), lane 1 is Inf (`r_rcp`).
    let comp = add(val(Ty::V(Scalar::F32, 2), Op::Compose(vec![ValueId(x), ValueId(r_rcp)])));
    let ext_non_inf = add(val(Ty::F32, Op::Extract { value: ValueId(comp), index: 0 }));
    let ext_inf = add(val(Ty::F32, Op::Extract { value: ValueId(comp), index: 1 }));
    // Multi-arm ordering: comp2 gets marked via lane 1 first, then lane 0 (`p_phi`) becomes Inf later.
    let comp2 = add(val(Ty::V(Scalar::F32, 2), Op::Compose(vec![ValueId(p_phi), ValueId(r_rcp)])));
    let ext_late = add(val(Ty::F32, Op::Extract { value: ValueId(comp2), index: 0 }));

    let m = raw_module(values);
    let nv = analyze_nv_float(&m, FloatContract::NvObservation);
    for id in [
        f32_pos_inf, f32_neg_inf, u32_f32_inf, f16_inf, f16x2_lo_inf, f16x2_hi_inf,
        r_log2, r_rcp, r_rcp_iflag, r_rsq, r_exp2, r_div_scale, r_div_fmas, r_div_fixup, r_guarded,
        p_bitcast, p_sign_mask, p_select, p_phi, p_min, p_max, p_sign_mod, p_ftz, p_bcast, p_shfl,
        p_pair, p_lane_rf, p_lane_dpp, p_cvt, p_sqrt, comp, ext_inf, ext_late,
    ] {
        assert!(nv.may_be_inf(ValueId(id)), "v{id} should be may_be_inf");
    }
    for id in [x, y, one, two, f32_nan, u32_not_f32_inf, f16x2_fin, r_div_flag, ext_non_inf] {
        assert!(!nv.may_be_inf(ValueId(id)), "v{id} should NOT be may_be_inf");
    }
    // Fail-closed for OOB and FloatContract::Exact.
    assert!(nv.may_be_inf(ValueId(9999)));
    let exact = analyze_nv_float(&m, FloatContract::Exact);
    assert!(exact.may_be_inf(ValueId(one)));
    assert!(exact.may_be_inf(ValueId(x)));
}

#[test]
fn may_be_inf_blocked_by_finite_clamp_and_not_propagated_through_arith() {
    let mut values = vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::Effect, Op::EntryEffect),
    ];
    let mut add = |v| {
        let id = values.len() as u32;
        values.push(v);
        id
    };
    let x = add(val(Ty::F32, Op::Input(Input::UserSgpr(0))));
    let y = add(val(Ty::F32, Op::Input(Input::UserSgpr(1))));
    let zero = add(k(0.0));
    let one = add(k(1.0));
    let two = add(k(2.0));
    let h2 = add(val(Ty::F16X2, Op::Input(Input::UserSgpr(2))));
    let unit = add(val(Ty::F32, fp_with(FpOp::Add, &[x, y], |m| m.clamp = true)));

    let rcp_nz = add(val(Ty::F32, fp(FpOp::Rcp, &[two])));
    let log2_pos_nz = add(val(Ty::F32, fp(FpOp::Log2, &[two])));
    let rcp_clamped = add(val(Ty::F32, fp_with(FpOp::Rcp, &[x], |m| m.clamp = true)));
    let exp2_unit = add(val(Ty::F32, fp(FpOp::Exp2, &[unit])));

    let rcp_x = add(val(Ty::F32, fp(FpOp::Rcp, &[x])));
    let clamped_host = add(val(Ty::F32, Op::Host(HostOp::Clamp01 { value: ValueId(rcp_x), dx10: true, flush_subnorm: false })));
    let cvt_clamped = add(val(Ty::F32, Op::Cvt(CvtOp::Float, ids(&[rcp_x]), FpMode { clamp: true, ..fp_mode() })));
    let max_clamped = add(val(Ty::F32, fp_with(FpOp::Max, &[rcp_x, zero], |m| m.clamp = true)));
    let min_max_unit = {
        let lo = add(val(Ty::F32, fp(FpOp::Max, &[rcp_x, zero])));
        add(val(Ty::F32, fp(FpOp::Min, &[lo, one])))
    };

    // Arithmetic ops MUST NOT propagate may_be_inf (normalize(v) = v * rsq(dot(v, v))).
    let rsq_x = add(val(Ty::F32, fp(FpOp::Rsq, &[x])));
    let prod_norm = add(val(Ty::F32, legacy(FpOp::Mul, &[y, rsq_x])));
    let downstream_mul = add(val(Ty::F32, fp(FpOp::Mul, &[prod_norm, y])));
    let downstream_add = add(val(Ty::F32, fp(FpOp::Add, &[rcp_x, y])));
    let downstream_sub = add(val(Ty::F32, fp(FpOp::Sub, &[rcp_x, y])));
    let downstream_mad = add(val(Ty::F32, fp(FpOp::Mad, &[rcp_x, y, one])));
    let downstream_fma = add(val(Ty::F32, fp(FpOp::Fma, &[rcp_x, y, one])));
    let mix = MixSel { src: [MixSrc::F32; 3], dst: MixDst::F32, flush_half: false };
    let downstream_mix = add(val(Ty::F32, Op::Fp(FpOp::FmaMix(mix), ids(&[rcp_x, y, one]), fp_mode())));
    let downstream_dot2 = add(val(Ty::F32, fp(FpOp::Dot2 { flush_half: false }, &[h2, h2, rcp_x])));

    let nv = NvFloat::of_module(&raw_module(values));
    assert!(nv.may_be_inf(ValueId(rcp_x)));
    assert!(nv.may_be_inf(ValueId(rsq_x)));
    for blocked in [
        rcp_nz, log2_pos_nz, rcp_clamped, exp2_unit, clamped_host, cvt_clamped, max_clamped,
        min_max_unit, prod_norm, downstream_mul, downstream_add, downstream_sub, downstream_mad,
        downstream_fma, downstream_mix, downstream_dot2,
    ] {
        assert!(!nv.may_be_inf(ValueId(blocked)), "v{blocked} should NOT be may_be_inf");
    }
}

#[test]
fn zero_tests_finite_domain_waiver_inf_guards_not_nan_and_lever_4a() {
    let buf_load = Op::Mem(Box::new(MemAccess {
        after: EffectId(ValueId(1)),
        op: MemOp::Load,
        space: MemSpace::Buffer,
        descriptor: None,
        sampler: None,
        address: Address::None,
        data: Args::new(&[]),
        result: Some(Ty::F32),
        format: None,
        dmask: 1,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }));
    let mut values = vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::Effect, Op::EntryEffect),
    ];
    let mut add = |v| {
        let id = values.len() as u32;
        values.push(v);
        id
    };
    let x = add(val(Ty::F32, Op::Input(Input::UserSgpr(0))));
    let y = add(val(Ty::F32, Op::Input(Input::UserSgpr(1))));
    let z = add(val(Ty::F32, Op::Input(Input::UserSgpr(2))));
    let load_eff = add(val(Ty::Effect, buf_load));
    let ld = add(val(Ty::F32, Op::Loaded(EffectId(ValueId(load_eff)))));
    let zero = add(k(0.0));
    let half = add(k(0.5));
    let neg_two = add(k(-2.0));
    let pos_inf = add(val(Ty::F32, Op::Bits(0x7f80_0000)));

    // 1. Bare inputs/loads: LegacyMul/LegacyMad/LegacyFma -> 0 tests even with observed zero sign.
    let fin_mul = add(val(Ty::F32, legacy(FpOp::Mul, &[x, ld])));
    add(val(Ty::F32, fp(FpOp::Rcp, &[fin_mul])));
    let fin_mad = add(val(Ty::F32, legacy(FpOp::Mad, &[x, ld, z])));
    add(val(Ty::F32, fp(FpOp::Rcp, &[fin_mad])));
    let fin_fma = add(val(Ty::F32, legacy(FpOp::Fma, &[x, ld, z])));
    add(val(Ty::F32, fp(FpOp::Rcp, &[fin_fma])));
    // Partner-finite LegacyFma with observed zero sign -> 0 (fixes SIGN_ONLY-ignored-on-Fma bug).
    let fma_partner_fin = add(val(Ty::F32, legacy(FpOp::Fma, &[neg_two, x, z])));
    add(val(Ty::F32, fp(FpOp::Rcp, &[fma_partner_fin])));

    // 2. pow(0, 0) idiom: Log2 -> LegacyMul -> Exp2 keeps x == 0 guard.
    let log2_y = add(val(Ty::F32, fp(FpOp::Log2, &[y])));
    let pow_mul = add(val(Ty::F32, legacy(FpOp::Mul, &[x, log2_y])));
    add(val(Ty::F32, fp(FpOp::Exp2, &[pow_mul])));

    // 3. 0 * rcp(0), 0 * rsq(0), 0 * +Inf keep zero-wins guard.
    let rcp_0 = add(val(Ty::F32, fp(FpOp::Rcp, &[zero])));
    let mul_rcp_0 = add(val(Ty::F32, legacy(FpOp::Mul, &[zero, rcp_0])));
    let rsq_0 = add(val(Ty::F32, fp(FpOp::Rsq, &[zero])));
    let mul_rsq_0 = add(val(Ty::F32, legacy(FpOp::Mul, &[zero, rsq_0])));
    let mul_inf = add(val(Ty::F32, legacy(FpOp::Mul, &[zero, pos_inf])));

    // 4. NOT_NAN soundness: LegacyMul(x, rsq(y)) where y is NOT NONNEG MUST NOT get LEVER_4B.
    let rsq_y = add(val(Ty::F32, fp(FpOp::Rsq, &[y])));
    let mul_rsq_y = add(val(Ty::F32, legacy(FpOp::Mul, &[x, rsq_y])));
    add(val(Ty::F32, fp(FpOp::Exp2, &[mul_rsq_y])));
    let nn_x = add(val(Ty::F32, fp(FpOp::Max, &[x, zero])));
    let mul_nn_rsq_y = add(val(Ty::F32, legacy(FpOp::Mul, &[nn_x, rsq_y])));
    add(val(Ty::F32, fp(FpOp::Exp2, &[mul_nn_rsq_y])));
    let rcp_x = add(val(Ty::F32, fp(FpOp::Rcp, &[x])));
    let nn_rcp_x = add(val(Ty::F32, fp(FpOp::Max, &[rcp_x, zero])));
    let mul_both_inf_nan = add(val(Ty::F32, legacy(FpOp::Mul, &[nn_rcp_x, rsq_y])));
    add(val(Ty::F32, fp(FpOp::Exp2, &[mul_both_inf_nan])));

    // 5. lever_4a: LegacyMul(-2.0, v0) with observed zero sign keeps SIGN_ONLY.
    let mul_4a = add(val(Ty::F32, legacy(FpOp::Mul, &[neg_two, x])));
    add(val(Ty::F32, fp(FpOp::Rcp, &[mul_4a])));

    // 6. Inf-producing LegacyMul whose consumer absorbs NaN still elides zero-wins guard.
    let rcp_y = add(val(Ty::F32, fp(FpOp::Rcp, &[y])));
    let mul_absorbed = add(val(Ty::F32, legacy(FpOp::Mul, &[x, rcp_y])));
    add(val(Ty::F32, fp(FpOp::Max, &[mul_absorbed, half])));

    let nv = NvFloat::of_module(&raw_module(values));

    for id in [fin_mul, fin_mad, fin_fma, fma_partner_fin, mul_absorbed] {
        assert_eq!(nv.legacy_zero_tests(ValueId(id)), [false, false], "v{id}");
        assert!(!nv.legacy_sign_only(ValueId(id)), "v{id}");
        assert!(!nv.legacy_lever_4b(ValueId(id)), "v{id}");
    }
    assert_eq!(nv.legacy_zero_tests(ValueId(pow_mul)), [true, false]);
    assert!(!nv.legacy_sign_only(ValueId(pow_mul)));
    assert_eq!(nv.legacy_zero_tests(ValueId(mul_rcp_0)), [true, false]);
    assert_eq!(nv.legacy_zero_tests(ValueId(mul_rsq_0)), [true, false]);
    assert_eq!(nv.legacy_zero_tests(ValueId(mul_inf)), [true, false]);

    assert_eq!(nv.legacy_zero_tests(ValueId(mul_rsq_y)), [true, false]);
    assert!(!nv.legacy_lever_4b(ValueId(mul_rsq_y)));
    assert_eq!(nv.legacy_zero_tests(ValueId(mul_nn_rsq_y)), [true, false]);
    assert!(!nv.legacy_lever_4b(ValueId(mul_nn_rsq_y)));
    assert_eq!(nv.legacy_zero_tests(ValueId(mul_both_inf_nan)), [true, true]);
    assert!(!nv.legacy_lever_4b(ValueId(mul_both_inf_nan)));

    assert!(nv.legacy_sign_only(ValueId(mul_4a)));
    assert_eq!(nv.legacy_zero_tests(ValueId(mul_4a)), [false, true]);
}

#[test]
fn unconditional_single_factor_inf_masking_with_observed_zero_sign() {
    let mut values = vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::Effect, Op::EntryEffect),
    ];
    let mut add = |v| {
        let id = values.len() as u32;
        values.push(v);
        id
    };
    let x = add(val(Ty::F32, Op::Input(Input::UserSgpr(0))));
    let y = add(val(Ty::F32, Op::Input(Input::UserSgpr(1))));
    let z = add(val(Ty::F32, Op::Input(Input::UserSgpr(2))));
    let rcp_x = add(val(Ty::F32, fp(FpOp::Rcp, &[x])));
    let rsq_y = add(val(Ty::F32, fp(FpOp::Rsq, &[y])));

    let mul_fin_rsq = add(val(Ty::F32, legacy(FpOp::Mul, &[x, rsq_y])));
    add(val(Ty::F32, fp(FpOp::Rcp, &[mul_fin_rsq])));
    let mul_rcp_fin = add(val(Ty::F32, legacy(FpOp::Mul, &[rcp_x, y])));
    add(val(Ty::F32, fp(FpOp::Rcp, &[mul_rcp_fin])));
    let mad_fin_rsq = add(val(Ty::F32, legacy(FpOp::Mad, &[x, rsq_y, z])));
    add(val(Ty::F32, fp(FpOp::Rcp, &[mad_fin_rsq])));
    let fma_fin_rcp = add(val(Ty::F32, legacy(FpOp::Fma, &[x, rcp_x, z])));
    add(val(Ty::F32, fp(FpOp::Rcp, &[fma_fin_rcp])));
    let mul_both_inf = add(val(Ty::F32, legacy(FpOp::Mul, &[rcp_x, rsq_y])));
    add(val(Ty::F32, fp(FpOp::Rcp, &[mul_both_inf])));

    let nv = NvFloat::of_module(&raw_module(values));
    for id in [mul_fin_rsq, mul_rcp_fin, mad_fin_rsq, fma_fin_rcp, mul_both_inf] {
        assert!(!nv.is_zero_sign_unobserved(ValueId(id)), "v{id} should have observed zero sign");
        assert!(!nv.legacy_sign_only(ValueId(id)), "v{id}");
        assert!(!nv.legacy_lever_4b(ValueId(id)), "v{id}");
    }
    assert_eq!(nv.legacy_zero_tests(ValueId(mul_fin_rsq)), [true, false]);
    assert_eq!(nv.legacy_zero_tests(ValueId(mul_rcp_fin)), [false, true]);
    assert_eq!(nv.legacy_zero_tests(ValueId(mad_fin_rsq)), [true, false]);
    assert_eq!(nv.legacy_zero_tests(ValueId(fma_fin_rcp)), [true, false]);
    assert_eq!(nv.legacy_zero_tests(ValueId(mul_both_inf)), [true, true]);
}

#[test]
fn guarded_consumers_ignore_or_propagate_zero_sign_unless_observing() {
    let mut values = vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::Effect, Op::EntryEffect),
    ];
    let mut add = |v| {
        let id = values.len() as u32;
        values.push(v);
        id
    };
    let x = add(val(Ty::F32, Op::Input(Input::UserSgpr(0))));
    let y = add(val(Ty::F32, Op::Input(Input::UserSgpr(1))));
    let g = add(val(Ty::Mask, Op::Input(Input::UserSgpr(2))));
    let zero = add(k(0.0));
    let guarded = |ty, op| Value { offset: 0, ty, op, guard: Some(ExecMask(ValueId(g))) };

    let v_exp2 = add(val(Ty::F32, fp(FpOp::Add, &[x, y])));
    add(guarded(Ty::F32, fp(FpOp::Exp2, &[v_exp2])));

    let v_cmp = add(val(Ty::F32, fp(FpOp::Add, &[x, y])));
    add(guarded(Ty::BOOL, fp(FpOp::Cmp(CmpOp::Gt), &[v_cmp, zero])));

    let v_prop_ok = add(val(Ty::F32, fp(FpOp::Add, &[x, y])));
    let g_add_ok = add(guarded(Ty::F32, fp(FpOp::Add, &[v_prop_ok, y])));
    add(guarded(Ty::F32, fp(FpOp::Exp2, &[g_add_ok])));

    let v_img = add(val(Ty::F32, fp(FpOp::Add, &[x, y])));
    add(guarded(
        Ty::Effect,
        Op::Mem(Box::new(MemAccess {
            after: EffectId(ValueId(1)),
            op: MemOp::Image(ImageOp::Sample {
                kind: SampleKind::Plain,
                lod: LodMode::Implicit,
                clamp: false,
            }),
            space: MemSpace::Image,
            descriptor: None,
            sampler: None,
            address: Address::Image {
                coords: vec![ValueId(v_img)],
                offset: None,
                bias: None,
                compare: None,
                lod: None,
                gradients: vec![],
            },
            data: Args::new(&[]),
            result: Some(Ty::F32),
            format: None,
            dmask: 1,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        })),
    ));

    let v_prop_obs = add(val(Ty::F32, fp(FpOp::Add, &[x, y])));
    let g_add_obs = add(guarded(Ty::F32, fp(FpOp::Add, &[v_prop_obs, y])));
    add(guarded(Ty::F32, fp(FpOp::Rcp, &[g_add_obs])));

    let v_rcp = add(val(Ty::F32, fp(FpOp::Add, &[x, y])));
    add(guarded(Ty::F32, fp(FpOp::Rcp, &[v_rcp])));

    let v_store = add(val(Ty::F32, fp(FpOp::Add, &[x, y])));
    add(guarded(
        Ty::Effect,
        Op::Mem(Box::new(MemAccess {
            after: EffectId(ValueId(1)),
            op: MemOp::Store,
            space: MemSpace::Buffer,
            descriptor: None,
            sampler: None,
            address: Address::None,
            data: Args::new(&[ValueId(v_store)]),
            result: None,
            format: None,
            dmask: 1,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        })),
    ));

    let nv = NvFloat::of_module(&raw_module(values));
    for id in [v_exp2, v_cmp, v_prop_ok, v_img] {
        assert!(nv.is_zero_sign_unobserved(ValueId(id)), "v{id} should be zsu");
    }
    for id in [v_prop_obs, v_rcp, v_store, g] {
        assert!(!nv.is_zero_sign_unobserved(ValueId(id)), "v{id} must stay observed");
    }
}

#[test]
fn sqrt_is_marked_unless_its_argument_is_non_negative_or_nan() {
    let (e0, e1) = (EdgeId { from: BlockId(0), successor: 0 }, EdgeId { from: BlockId(0), successor: 1 });
    let mut values = vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::Effect, Op::EntryEffect),
    ];
    let mut add = |v| {
        let id = values.len() as u32;
        values.push(v);
        id
    };
    let sqrt = |a: u32| val(Ty::F32, fp(FpOp::Sqrt, &[a]));
    let sqrt_with = |a: u32, abs: bool, neg: bool| {
        val(Ty::F32, fp_with(FpOp::Sqrt, &[a], |m| (m.absolute[0], m.negate[0]) = (abs, neg)))
    };
    let x = add(val(Ty::F32, Op::Input(Input::UserSgpr(0))));
    let y = add(val(Ty::F32, Op::Input(Input::UserSgpr(1))));
    let cond = add(val(Ty::BOOL, Op::Input(Input::UserSgpr(2))));
    let h = add(val(Ty::F16, Op::Input(Input::UserSgpr(3))));
    let hh = add(val(Ty::F16X2, Op::Input(Input::UserSgpr(4))));
    let zero = add(k(0.0));
    let one = add(k(1.0));
    let abs_mask = add(val(Ty::U32, Op::Bits(0x7fff_ffff)));
    let xx = add(val(Ty::F32, fp(FpOp::Mul, &[x, x])));
    let yy = add(val(Ty::F32, legacy(FpOp::Mul, &[y, y])));

    let s_x = add(sqrt(x));
    let s_neg_abs = add(sqrt_with(x, true, true));
    let s_neg_xx = add(sqrt_with(xx, false, true));
    let one_minus = add(val(Ty::F32, fp(FpOp::Sub, &[one, xx])));
    let s_one_minus = add(sqrt(one_minus));
    let one_minus_mad = add(val(Ty::F32, fp_with(FpOp::Mad, &[x, x, one], |m| m.negate[0] = true)));
    let s_one_minus_mad = add(sqrt(one_minus_mad));
    let xy = add(val(Ty::F32, fp(FpOp::Mul, &[x, y])));
    let s_xy = add(sqrt(xy));
    let xx_plus_y = add(val(Ty::F32, fp(FpOp::Mad, &[x, x, y])));
    let s_xx_plus_y = add(sqrt(xx_plus_y));
    // 1 / -0.0 = -Inf, and the multiply hides the marker, so only the missing `Rcp` rule keeps this marked.
    let rcp_xx = add(val(Ty::F32, fp(FpOp::Rcp, &[xx])));
    let ratio = add(val(Ty::F32, fp(FpOp::Mul, &[yy, rcp_xx])));
    let s_ratio = add(sqrt(ratio));
    let sel_bad = add(val(Ty::F32, Op::Select { condition: ValueId(cond), yes: ValueId(xx), no: ValueId(y) }));
    let s_sel_bad = add(sqrt(sel_bad));
    // `acc` and `next` need each other: a least fixpoint leaves the loop unproven.
    let next_id = s_sel_bad + 2;
    let acc = add(val(Ty::F32, Op::Phi(vec![(e0, ValueId(xx)), (e1, ValueId(next_id))])));
    let next = add(val(Ty::F32, fp(FpOp::Mad, &[y, y, acc])));
    assert_eq!(next, next_id);
    let s_loop = add(sqrt(next));
    let s_guarded = add(Value { guard: Some(ExecMask(ValueId(0))), ..sqrt(xx) });
    let s_clamp_ieee = add(val(Ty::F32, fp_with(FpOp::Sqrt, &[x], |m| (m.clamp, m.dx10_clamp) = (true, false))));
    // `sqrt(sqrt(-1))` is in domain at the outer root, so only propagation through the NaN-keeping clamp marks it.
    let ieee_clamp = |m: &mut FpMode| (m.clamp, m.dx10_clamp) = (true, false);
    let p_clamp_ieee = add(val(Ty::F32, fp_with(FpOp::Sqrt, &[s_x], ieee_clamp)));
    let p_max_clamp_ieee = add(val(Ty::F32, fp_with(FpOp::Max, &[s_x, y], ieee_clamp)));
    let clamp01 = |dx10| val(Ty::F32, Op::Host(HostOp::Clamp01 { value: ValueId(s_x), dx10, flush_subnorm: false }));
    let p_host_clamp_ieee = add(clamp01(false));
    let host_clamp = add(clamp01(true));
    let p_clamp = add(val(Ty::F32, fp_with(FpOp::Sqrt, &[s_x], |m| m.clamp = true)));
    let packed = FpMode { precision: Precision::PackedHalf, absolute: [true; 3], negate_hi: [true, false, false], ..fp_mode() };
    let s_packed = add(val(Ty::F16X2, Op::Fp(FpOp::Sqrt, ids(&[hh]), packed)));
    let p_sel = add(val(Ty::F32, Op::Select { condition: ValueId(cond), yes: ValueId(one), no: ValueId(s_x) }));
    let p_max = add(val(Ty::F32, fp(FpOp::Max, &[p_sel, y])));

    let s_abs = add(sqrt_with(x, true, false));
    let s_xx = add(sqrt(xx));
    let neg_neg = add(val(Ty::F32, fp_with(FpOp::Mul, &[x, x], |m| m.negate = [true, true, false])));
    let s_neg_neg = add(sqrt(neg_neg));
    let dot_mad = add(val(Ty::F32, fp(FpOp::Mad, &[y, y, xx])));
    let s_dot_mad = add(sqrt(dot_mad));
    let dot_fma = add(val(Ty::F32, fp(FpOp::Fma, &[y, y, xx])));
    let s_dot_fma = add(sqrt(dot_fma));
    let dot_add = add(val(Ty::F32, fp_with(FpOp::Add, &[xx, yy], |m| m.scale = Scale::Half)));
    let s_dot_add = add(sqrt(dot_add));
    let max0 = add(val(Ty::F32, fp(FpOp::Max, &[x, zero])));
    let s_max0 = add(sqrt(max0));
    let min_sq = add(val(Ty::F32, fp(FpOp::Min, &[xx, yy])));
    let s_min_sq = add(sqrt(min_sq));
    let sel = add(val(Ty::F32, Op::Select { condition: ValueId(cond), yes: ValueId(xx), no: ValueId(one) }));
    let phi = add(val(Ty::F32, Op::Phi(vec![(e0, ValueId(sel)), (e1, ValueId(yy))])));
    let s_phi = add(sqrt(phi));
    let word = add(val(Ty::U32, Op::Bitcast(ValueId(xx))));
    let back = add(val(Ty::F32, Op::Bitcast(ValueId(word))));
    let ftz = add(val(Ty::F32, Op::Host(HostOp::Ftz32 { value: ValueId(back), inline: true, pos_zero: false, nonneg: false })));
    let s_ftz = add(sqrt(ftz));
    let host_abs = add(val(Ty::F32, Op::Host(HostOp::FpSignMod { value: ValueId(x), abs: true, neg: false })));
    let s_host_abs = add(sqrt(host_abs));
    let x_word = add(val(Ty::U32, Op::Bitcast(ValueId(x))));
    let abs_word = add(val(Ty::U32, Op::Int(IntOp::And, ids(&[x_word, abs_mask]))));
    let abs_back = add(val(Ty::F32, Op::Bitcast(ValueId(abs_word))));
    let s_abs_back = add(sqrt(abs_back));
    let half = FpMode { precision: Precision::Half, ..fp_mode() };
    let hsq = add(val(Ty::F16, Op::Fp(FpOp::Mul, ids(&[h, h]), half)));
    let s_half = add(val(Ty::F16, Op::Fp(FpOp::Sqrt, ids(&[hsq]), half)));
    let widened = add(val(Ty::F32, Op::Cvt(CvtOp::Float, ids(&[hsq]), fp_mode())));
    let s_widened = add(sqrt(widened));
    let s_sqrt = add(sqrt(s_x));
    let s_clamp = add(val(Ty::F32, fp_with(FpOp::Sqrt, &[x], |m| m.clamp = true)));

    let nv = NvFloat::of_module(&raw_module(values));
    for id in [
        s_x, s_neg_abs, s_neg_xx, s_one_minus, s_one_minus_mad, s_xy, s_xx_plus_y, s_ratio, s_sel_bad,
        s_loop, s_guarded, s_clamp_ieee, s_packed, p_sel, p_max, s_sqrt, p_clamp_ieee, p_max_clamp_ieee,
        p_host_clamp_ieee,
    ] {
        assert!(nv.may_be_inf(ValueId(id)), "v{id} should be marked");
    }
    for id in [
        s_abs, s_xx, s_neg_neg, s_dot_mad, s_dot_fma, s_dot_add, s_max0, s_min_sq, s_phi, s_ftz,
        s_host_abs, s_abs_back, s_half, s_widened, s_clamp, p_clamp, host_clamp,
    ] {
        assert!(!nv.may_be_inf(ValueId(id)), "v{id} should NOT be marked");
    }
}

#[test]
fn legacy_mul_by_sqrt_keeps_the_partner_zero_test_only_for_a_possibly_negative_argument() {
    let mut values = vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::Effect, Op::EntryEffect),
    ];
    let mut add = |v| {
        let id = values.len() as u32;
        values.push(v);
        id
    };
    let x = add(val(Ty::F32, Op::Input(Input::UserSgpr(0))));
    let y = add(val(Ty::F32, Op::Input(Input::UserSgpr(1))));
    let sqrt_x = add(val(Ty::F32, fp(FpOp::Sqrt, &[x])));
    let xx = add(val(Ty::F32, fp(FpOp::Mul, &[x, x])));
    let sqrt_xx = add(val(Ty::F32, fp(FpOp::Sqrt, &[xx])));
    // Rcp observes both NaN and the zero sign, so no consumer absorbs the test.
    let by_sqrt_x = add(val(Ty::F32, legacy(FpOp::Mul, &[y, sqrt_x])));
    add(val(Ty::F32, fp(FpOp::Rcp, &[by_sqrt_x])));
    let by_sqrt_xx = add(val(Ty::F32, legacy(FpOp::Mul, &[y, sqrt_xx])));
    add(val(Ty::F32, fp(FpOp::Rcp, &[by_sqrt_xx])));

    let by_x = add(val(Ty::F32, legacy(FpOp::Mul, &[y, x])));
    add(val(Ty::F32, fp(FpOp::Rcp, &[by_x])));

    let nv = NvFloat::of_module(&raw_module(values));
    assert_eq!(nv.legacy_zero_tests(ValueId(by_sqrt_x)), [true, false]);
    assert!(!nv.legacy_sign_only(ValueId(by_sqrt_x)) && !nv.legacy_lever_4b(ValueId(by_sqrt_x)));
    // An in-domain root adds no test beyond what an unmarked factor gets.
    assert_eq!(nv.legacy_zero_tests(ValueId(by_sqrt_xx)), nv.legacy_zero_tests(ValueId(by_x)));
}

use super::*;
use crate::HwStage;
use crate::v2::cfg::{Block, BlockId, EdgeId, StructuredNode, Terminator};
use crate::v2::ir::{
    AccessRole, Address, Args, CompType, CvtOp, DescKind, EffectId, ExecMask, FpMode, Input,
    Interface, MemAccess, MemFlags, MemOp, MemSpace, NanPolicy, OriginKey, Rounding, Scale, Ty,
    Value, ViewKey, Width,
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
fn lever_4b_fires_for_same_sign_ge_one_and_mad_no_neg_zero_but_blocks_observed_underflow() {
    let unorm_load = Op::Mem(Box::new(MemAccess {
        after: EffectId(ValueId(1)),
        op: MemOp::Load,
        space: MemSpace::Buffer,
        descriptor: None,
        sampler: None,
        address: Address::None,
        data: Args::new(&[]),
        result: Some(Ty::F32),
        format: Some(50),
        dmask: 1,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: Some(ViewKey {
            origin: OriginKey::Heap,
            kind: DescKind::TypedBuffer,
            comp: CompType::Unorm,
            role: AccessRole::Read,
        }),
    }));
    let v32 = |op| val(Ty::F32, op);
    let values = vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::Effect, Op::EntryEffect),
        v32(Op::Input(Input::UserSgpr(0))),
        v32(Op::Input(Input::UserSgpr(1))),
        v32(Op::Input(Input::UserSgpr(2))),
        k(0.0),
        val(Ty::Effect, unorm_load),
        v32(Op::Loaded(EffectId(ValueId(6)))),
        v32(fp(FpOp::Rcp, &[2])),
        v32(fp(FpOp::Rcp, &[3])),
        v32(fp(FpOp::Max, &[8, 5])),
        v32(fp(FpOp::Max, &[9, 5])),
        v32(fp(FpOp::Min, &[8, 5])),
        v32(fp(FpOp::Min, &[9, 5])),
        v32(fp(FpOp::Exp2, &[10])),
        v32(fp(FpOp::Sqrt, &[10])),
        // v16: same-sign NONNEG Inf-producing LegacyMul -> LEVER_4B.
        v32(legacy(FpOp::Mul, &[10, 11])),
        // v17: same-sign NONPOS Inf-producing LegacyMul -> LEVER_4B.
        v32(legacy(FpOp::Mul, &[12, 13])),
        // v18: opposite-sign Inf-producing LegacyMul (observed output) -> NO LEVER_4B.
        v32(legacy(FpOp::Mul, &[10, 12])),
        // v19: GE_ONE (Exp2(nonneg), not FINITE) + NOT_NAN opposite-sign + flush_input -> LEVER_4B.
        v32(fp_with(FpOp::Mul, &[14, 13], |m| {
            m.legacy = true;
            m.flush_input = true;
        })),
        // v20: GE_ONE + NOT_NAN WITHOUT flush_input LegacyMul -> NO LEVER_4B.
        v32(legacy(FpOp::Mul, &[14, 13])),
        // v21: LegacyMad with NOT_NAN opposite-sign Inf factors + no_neg_zero (unorm) addend -> LEVER_4B.
        v32(legacy(FpOp::Mad, &[10, 13, 7])),
        // v22: LegacyMad with NOT_NAN opposite-sign Inf factors + unknown addend -> NO LEVER_4B.
        v32(legacy(FpOp::Mad, &[10, 13, 4])),
        // v23: LegacyMad with Sqrt addend (sqrt(-0.0) == -0.0!) -> NO LEVER_4B.
        v32(legacy(FpOp::Mad, &[10, 13, 15])),
        // v24: LegacyMad with no_neg_zero addend under RTN -> NO LEVER_4B.
        v32(fp_with(FpOp::Mad, &[10, 13, 7], |m| {
            m.legacy = true;
            m.rounding = Rounding::Negative;
        })),
        // v25: Negative witness: GE_ONE + flush_input with possibly-NaN partner -> NO LEVER_4B.
        v32(fp_with(FpOp::Mul, &[14, 9], |m| {
            m.legacy = true;
            m.flush_input = true;
        })),
        // v26: Negative witness: LegacyMad with unorm addend but possibly-NaN Inf factors -> NO LEVER_4B.
        v32(legacy(FpOp::Mad, &[8, 9, 7])),
        // v27: Finite-domain witness: bare non-Inf inputs elide zero tests altogether.
        v32(legacy(FpOp::Mul, &[2, 3])),
    ];
    let d = NvFloat::of_module(&raw_module(values));

    assert!(d.legacy_lever_4b(ValueId(16)));
    assert!(d.legacy_lever_4b(ValueId(17)));
    assert!(!d.legacy_lever_4b(ValueId(18)));
    assert!(d.legacy_lever_4b(ValueId(19)));
    assert!(!d.legacy_lever_4b(ValueId(20)));
    assert!(d.legacy_lever_4b(ValueId(21)));
    assert!(!d.legacy_lever_4b(ValueId(22)));
    assert!(!d.legacy_lever_4b(ValueId(23)));
    assert!(!d.legacy_lever_4b(ValueId(24)));
    assert!(!d.legacy_lever_4b(ValueId(25)));
    assert!(!d.legacy_lever_4b(ValueId(26)));
    assert_eq!(d.legacy_zero_tests(ValueId(27)), [false, false]);
    assert!(!d.legacy_lever_4b(ValueId(27)));
}

#[test]
fn clamp_and_no_neg_zero_add_mad_absorb_zero_sign_but_clamp_rcp_does_not() {
    let v32 = |op| val(Ty::F32, op);
    let values = vec![
        val(Ty::Mask, Op::EntryExec),
        v32(Op::Input(Input::UserSgpr(0))),
        v32(Op::Input(Input::UserSgpr(1))),
        val(Ty::U32, Op::Input(Input::UserSgpr(2))),
        v32(Op::Cvt(CvtOp::FromInt { signed: true }, ids(&[3]), fp_mode())),
        v32(fp(FpOp::Exp2, &[1])),
        v32(fp(FpOp::Sqrt, &[1])),
        // v7 -> Add.clamp -> Rcp: clamp absorbs -0.0 so zsu(v7) == true.
        v32(fp(FpOp::Add, &[1, 2])),
        v32(fp_with(FpOp::Add, &[7, 1], |m| m.clamp = true)),
        v32(fp(FpOp::Rcp, &[8])),
        // v10 -> Cvt(Float).clamp -> Rcp: clamp absorbs -0.0 so zsu(v10) == true.
        v32(fp(FpOp::Add, &[1, 2])),
        v32(Op::Cvt(CvtOp::Float, ids(&[10]), FpMode { clamp: true, ..fp_mode() })),
        v32(fp(FpOp::Rcp, &[11])),
        // v13 -> Rcp.clamp -> Rcp: Rcp(-0.0) == -Inf vs +Inf BEFORE clamp, so zsu(v13) == false.
        v32(fp(FpOp::Add, &[1, 2])),
        v32(fp_with(FpOp::Rcp, &[13], |m| m.clamp = true)),
        v32(fp(FpOp::Rcp, &[14])),
        // v16 -> Add(v16, FromInt) -> Rcp: FromInt is no_neg_zero so zsu(v16) == true.
        v32(fp(FpOp::Add, &[1, 2])),
        v32(fp(FpOp::Add, &[16, 4])),
        v32(fp(FpOp::Rcp, &[17])),
        // v19 -> Mad(v19, unknown, Exp2) -> Rcp: Exp2 is no_neg_zero so zsu(v19) == true.
        v32(fp(FpOp::Add, &[1, 2])),
        v32(fp(FpOp::Mad, &[19, 2, 5])),
        v32(fp(FpOp::Rcp, &[20])),
        // v22 -> Mad(v22, unknown, Sqrt) -> Rcp: Sqrt can be -0.0 so zsu(v22) == false.
        v32(fp(FpOp::Add, &[1, 2])),
        v32(fp(FpOp::Mad, &[22, 2, 6])),
        v32(fp(FpOp::Rcp, &[23])),
        // v25 -> Add(v25, |unknown|) -> Rcp: abs without neg is no_neg_zero so zsu(v25) == true.
        v32(fp(FpOp::Add, &[1, 2])),
        v32(fp_with(FpOp::Add, &[25, 1], |m| m.absolute[1] = true)),
        v32(fp(FpOp::Rcp, &[26])),
    ];
    let d = NvFloat::of_module(&raw_module(values));

    assert!(d.is_zero_sign_unobserved(ValueId(7)));
    assert!(d.is_zero_sign_unobserved(ValueId(10)));
    assert!(!d.is_zero_sign_unobserved(ValueId(13)));
    assert!(d.is_zero_sign_unobserved(ValueId(16)));
    assert!(d.is_zero_sign_unobserved(ValueId(19)));
    assert!(!d.is_zero_sign_unobserved(ValueId(22)));
    assert!(d.is_zero_sign_unobserved(ValueId(25)));
}

#[test]
fn dot_product_fma_addend_and_no_neg_zero_expansions() {
    let e0 = EdgeId { from: BlockId(0), successor: 0 };
    let e1 = EdgeId { from: BlockId(0), successor: 1 };
    let v32 = |op| val(Ty::F32, op);
    let values = vec![
        val(Ty::Mask, Op::EntryExec),                                                // v0
        v32(Op::Input(Input::UserSgpr(0))),                                          // v1: x
        v32(Op::Input(Input::UserSgpr(1))),                                          // v2: y
        k(0.0),                                                                      // v3: +0.0
        v32(fp(FpOp::Min, &[1, 3])),                                                 // v4: Min(x, 0) (NONPOS, NOT_NAN)
        v32(fp(FpOp::Min, &[2, 3])),                                                 // v5: Min(y, 0) (NONPOS, NOT_NAN)
        v32(fp(FpOp::Exp2, &[4])),                                                   // v6: Exp2(Min(x,0)) (UNIT|NONNEG, no_neg_zero, !NONZERO)
        v32(fp(FpOp::Exp2, &[5])),                                                   // v7: Exp2(Min(y,0)) (UNIT|NONNEG, no_neg_zero, !NONZERO)
        v32(fp(FpOp::Max, &[1, 3])),                                                 // v8: Max(x, 0) (NONNEG, can be -0.0)
        v32(fp(FpOp::Max, &[2, 3])),                                                 // v9: Max(y, 0) (NONNEG, can be -0.0)
        v32(fp(FpOp::Sqrt, &[8])),                                                   // v10: Sqrt(Max(x,0)) (NONNEG, can be -0.0)
        // v11 -> Fma(y, y, v11) -> Rcp: dot-self addend absorbs -0.0 (NOT_NAN opposite-sign factors -> LEVER_4B).
        v32(legacy(FpOp::Mul, &[8, 5])),                                             // v11
        v32(fp(FpOp::Fma, &[2, 2, 11])),                                             // v12
        v32(fp(FpOp::Rcp, &[12])),                                                   // v13
        // v14 -> Fma(y, y, v14) under RTN -> Rcp: RTN does NOT absorb -0.0.
        v32(legacy(FpOp::Mul, &[1, 2])),                                             // v14
        v32(fp_with(FpOp::Fma, &[2, 2, 14], |m| m.rounding = Rounding::Negative)),   // v15
        v32(fp(FpOp::Rcp, &[15])),                                                   // v16
        // v17 -> Fma(v6, v7, v17) -> Rcp: same-sign no_neg_zero factors absorb -0.0.
        v32(legacy(FpOp::Mul, &[1, 2])),                                             // v17
        v32(fp(FpOp::Fma, &[6, 7, 17])),                                             // v18
        v32(fp(FpOp::Rcp, &[18])),                                                   // v19
        // v20 -> Fma(Sqrt(Max(x,0)), v7, v20) -> Rcp: Sqrt(-0.0)*v7 = -0.0, MUST NOT absorb.
        v32(legacy(FpOp::Mul, &[1, 2])),                                             // v20
        v32(fp(FpOp::Fma, &[10, 7, 20])),                                            // v21
        v32(fp(FpOp::Rcp, &[21])),                                                   // v22
        // v23 -> LegacyMad(Max(x,0), Max(y,0), v23) -> Rcp: legacy same-sign forces +0.0, absorbs -0.0.
        v32(legacy(FpOp::Mul, &[1, 2])),                                             // v23
        v32(legacy(FpOp::Mad, &[8, 9, 23])),                                         // v24
        v32(fp(FpOp::Rcp, &[24])),                                                   // v25
        // v26 = Sub(x, x) (no_neg_zero), v27 = Add(x, -x) (no_neg_zero), v28 = Phi([v6, v7]) (no_neg_zero).
        v32(fp(FpOp::Sub, &[1, 1])),                                                 // v26
        v32(fp_with(FpOp::Add, &[1, 1], |m| m.negate[1] = true)),                    // v27
        v32(Op::Phi(vec![(e0, ValueId(6)), (e1, ValueId(7))])),                      // v28
        // v29..v37: Add(v_cur, no_neg_zero) -> Rcp proves no_neg_zero for Sub(x,x), Add(x,-x), Phi.
        v32(fp(FpOp::Add, &[1, 2])),                                                 // v29
        v32(fp(FpOp::Add, &[29, 26])),                                               // v30
        v32(fp(FpOp::Rcp, &[30])),                                                   // v31
        v32(fp(FpOp::Add, &[1, 2])),                                                 // v32
        v32(fp(FpOp::Add, &[32, 27])),                                               // v33
        v32(fp(FpOp::Rcp, &[33])),                                                   // v34
        v32(fp(FpOp::Add, &[1, 2])),                                                 // v35
        v32(fp(FpOp::Add, &[35, 28])),                                               // v36
        v32(fp(FpOp::Rcp, &[36])),                                                   // v37
        // v38 = Mul(v6, v7) (no_neg_zero) vs v39 = Mul(Max(x,0), v7) (can be -0.0).
        v32(fp(FpOp::Mul, &[6, 7])),                                                 // v38
        v32(fp(FpOp::Mul, &[8, 7])),                                                 // v39
        v32(fp(FpOp::Add, &[1, 2])),                                                 // v40
        v32(fp(FpOp::Add, &[40, 38])),                                               // v41
        v32(fp(FpOp::Rcp, &[41])),                                                   // v42
        v32(fp(FpOp::Add, &[1, 2])),                                                 // v43
        v32(fp(FpOp::Add, &[43, 39])),                                               // v44
        v32(fp(FpOp::Rcp, &[44])),                                                   // v45
        v32(fp(FpOp::Rcp, &[1])),                                                    // v46: rcp(x)
        v32(fp(FpOp::Rcp, &[2])),                                                    // v47: rcp(y)
        v32(fp(FpOp::Max, &[46, 3])),                                                // v48: Max(rcp(x), 0) (may_be_inf)
        v32(fp(FpOp::Min, &[47, 3])),                                                // v49: Min(rcp(y), 0) (may_be_inf)
        // v50 -> Fma(y, y, v50) -> Rcp: Inf-producing NOT_NAN opposite-sign factors -> LEVER_4B.
        v32(legacy(FpOp::Mul, &[48, 49])),                                           // v50
        v32(fp(FpOp::Fma, &[2, 2, 50])),                                             // v51
        v32(fp(FpOp::Rcp, &[51])),                                                   // v52
    ];
    let d = NvFloat::of_module(&raw_module(values));

    assert!(d.is_zero_sign_unobserved(ValueId(11)));
    assert_eq!(d.legacy_zero_tests(ValueId(11)), [false, false]);
    assert!(d.is_zero_sign_unobserved(ValueId(50)));
    assert!(d.legacy_lever_4b(ValueId(50)));
    assert!(!d.is_zero_sign_unobserved(ValueId(14)));
    assert!(d.is_zero_sign_unobserved(ValueId(17)));
    assert!(!d.is_zero_sign_unobserved(ValueId(20)));
    assert!(d.is_zero_sign_unobserved(ValueId(23)));
    assert!(d.is_zero_sign_unobserved(ValueId(29)));
    assert!(d.is_zero_sign_unobserved(ValueId(32)));
    assert!(d.is_zero_sign_unobserved(ValueId(35)));
    assert!(d.is_zero_sign_unobserved(ValueId(40)));
    assert!(!d.is_zero_sign_unobserved(ValueId(43)));
}

#[test]
fn w22_legacy_mul_mad_fma_absorption_and_producer_finiteness_with_negative_witnesses() {
    use crate::v2::ir::{HostOp, IntOp};
    let v32 = |op| val(Ty::F32, op);
    let m_half_clamp = FpMode { precision: Precision::Half, clamp: true, dx10_clamp: true, ..fp_mode() };
    let values = vec![
        val(Ty::Mask, Op::EntryExec),                                       // v0
        v32(Op::Input(Input::UserSgpr(0))),                                 // v1: x (unknown)
        v32(Op::Input(Input::UserSgpr(1))),                                 // v2: y (unknown)
        k(0.0),                                                             // v3: +0.0
        k(-1.0),                                                            // v4: -1.0 (NONPOS|NONZERO)
        k(2.0),                                                             // v5: +2.0 (FINITE|NONZERO|NONNEG)
        val(Ty::F16, Op::Input(Input::UserSgpr(2))),                        // v6: h_in
        val(Ty::F16, Op::Fp(FpOp::Add, ids(&[6, 6]), m_half_clamp)),        // v7: clamped F16 (UNIT|NONNEG)
        v32(Op::Cvt(CvtOp::Float, ids(&[7]), fp_mode())),                   // v8: F32 from clamped F16 (UNIT|NONNEG)
        val(Ty::U32, Op::Bits(16)),                                         // v9: shift 16
        val(Ty::F16X2, Op::Compose(vec![ValueId(7), ValueId(7)])),          // v10: F16X2 of clamped F16
        val(Ty::U32, Op::Bitcast(ValueId(10))),                             // v11: u32 bits
        val(Ty::U32, Op::Int(IntOp::Lshr, ids(&[11, 9]))),                  // v12: hi16 >> 16
        v32(Op::Cvt(CvtOp::FromHalfBits, ids(&[12]), fp_mode())),           // v13: F32 from hi16 (UNIT|NONNEG)
        // v14: LegacyMul(v8, v13) -> both finite UNIT -> 0 zero tests!
        v32(legacy(FpOp::Mul, &[8, 13])),                                   // v14
        // v15: LegacyMad(rcp(x), rcp(y), -1.0).clamp (dx10_clamp, NONPOS|NONZERO addend) -> 0 zero tests!
        v32(fp(FpOp::Rcp, &[1])),                                           // v15: rcp(x) (may_be_inf)
        v32(fp(FpOp::Rcp, &[2])),                                           // v16: rcp(y) (may_be_inf)
        v32(fp_with(FpOp::Mad, &[15, 16, 4], |m| {
            m.legacy = true;
            m.clamp = true;
            m.dx10_clamp = true;
        })),                                                                // v17
        // v18: NEGATIVE witness: LegacyMad(rcp(x), rcp(y), +2.0).clamp -> positive addend MUST keep zero tests!
        v32(fp_with(FpOp::Mad, &[15, 16, 5], |m| {
            m.legacy = true;
            m.clamp = true;
            m.dx10_clamp = true;
        })),                                                                // v18
        // v19: LegacyFma(rcp(x), rcp(y), -1.0).clamp -> 0 zero tests!
        v32(fp_with(FpOp::Fma, &[15, 16, 4], |m| {
            m.legacy = true;
            m.clamp = true;
            m.dx10_clamp = true;
        })),                                                                // v19
        // v20 -> Max(v20, x).clamp (dx10_clamp) -> Exp2: Max.clamp absorbs NaN for any partner!
        v32(legacy(FpOp::Mul, &[15, 16])),                                  // v20
        v32(fp_with(FpOp::Max, &[20, 1], |m| {
            m.clamp = true;
            m.dx10_clamp = true;
        })),                                                                // v21
        v32(fp(FpOp::Exp2, &[21])),                                         // v22
        // v23 -> Clamp01(v23, dx10=true) -> Rcp: HostOp::Clamp01 absorbs both NaN and -0.0!
        v32(legacy(FpOp::Mul, &[15, 16])),                                  // v23
        v32(Op::Host(HostOp::Clamp01 { value: ValueId(23), dx10: true, flush_subnorm: false })), // v24
        v32(fp(FpOp::Rcp, &[24])),                                          // v25
        // v26: NEGATIVE witness: Max(x, -Inf) is NOT_NAN (NOT FINITE) -> LegacyMul(v27, y) MUST keep zero tests (0*Inf)!
        k(f32::NEG_INFINITY),                                               // v26
        v32(fp(FpOp::Max, &[1, 26])),                                       // v27: NOT_NAN, may_be_inf
        v32(legacy(FpOp::Mul, &[27, 2])),                                   // v28
        // v29: pow(0, 0) idiom exp2(LegacyMul(x, log2(y))) tests x == 0 ([true, false] since zsu & !inf(x))!
        v32(fp(FpOp::Log2, &[2])),                                          // v29
        v32(legacy(FpOp::Mul, &[1, 29])),                                   // v30
        v32(fp(FpOp::Exp2, &[30])),                                         // v31
        // v32: LegacyMul(Exp2(Min(x, 0)), +2.0) with observed zero sign: partner_finite + pos_zero_product -> 0 tests, no SIGN_ONLY!
        v32(fp(FpOp::Min, &[1, 3])),                                        // v32: NONPOS
        v32(fp(FpOp::Exp2, &[32])),                                         // v33: UNIT|NONNEG, no_neg_zero
        v32(legacy(FpOp::Mul, &[33, 5])),                                   // v34
        // v35: Ldexp(v8, 4) -> FINITE; LegacyMul(v36, v8) -> 0 zero tests!
        val(Ty::U32, Op::Bits(4)),                                          // v35
        v32(fp(FpOp::Ldexp, &[8, 35])),                                     // v36
        v32(legacy(FpOp::Mul, &[36, 8])),                                   // v37
        // v38: NEGATIVE witness: Min(v38, +2.0).clamp does NOT absorb NaN (Min(NaN, 2) = 2 -> clamp = 1 != 0)!
        v32(legacy(FpOp::Mul, &[15, 16])),                                  // v38
        v32(fp_with(FpOp::Min, &[38, 5], |m| {
            m.clamp = true;
            m.dx10_clamp = true;
        })),                                                                // v39
        v32(fp(FpOp::Exp2, &[39])),                                         // v40
    ];
    let d = NvFloat::of_module(&raw_module(values));

    assert_eq!(d.legacy_zero_tests(ValueId(14)), [false, false]);
    assert_eq!(d.legacy_zero_tests(ValueId(17)), [false, false]);
    assert_eq!(d.legacy_zero_tests(ValueId(18)), [true, true]);
    assert_eq!(d.legacy_zero_tests(ValueId(19)), [false, false]);
    assert_eq!(d.legacy_zero_tests(ValueId(20)), [false, false]);
    assert_eq!(d.legacy_zero_tests(ValueId(23)), [false, false]);
    assert!(!d.legacy_sign_only(ValueId(23)));
    assert_eq!(d.legacy_zero_tests(ValueId(28)), [false, true]);
    assert_eq!(d.legacy_zero_tests(ValueId(30)), [true, false]);
    assert_eq!(d.legacy_zero_tests(ValueId(34)), [false, false]);
    assert!(!d.legacy_sign_only(ValueId(34)));
    assert_eq!(d.legacy_zero_tests(ValueId(37)), [false, false]);
    assert_eq!(d.legacy_zero_tests(ValueId(38)), [true, true]);
}

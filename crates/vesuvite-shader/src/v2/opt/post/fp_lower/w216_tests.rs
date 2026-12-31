use super::eval_tests::{base_build, eval_block, fp_mode, run_lower, sink_f32};
use super::*;
use crate::v2::cfg::{BlockId, StructuredNode};
use crate::v2::ir::{
    AccessRole, Address, CodeConsts, CompType, DescKind, EffectId, ExecMask, FpHelperKind, Input, MemAccess, MemFlags,
    MemOp, MemSpace, OriginKey, SysValue, ViewKey,
};
use crate::v2::wave::build::{Build, cmp_lt, lds_store};

fn nv_cfg(entry_mode: EntryFp32Mode) -> FpLowerConfig {
    FpLowerConfig { entry_mode, contract: FloatContract::NvObservation, native_half: true, radv_aco_exact: false, half_rounding: false }
}

fn exact_cfg(entry_mode: EntryFp32Mode) -> FpLowerConfig {
    FpLowerConfig { entry_mode, contract: FloatContract::Exact, native_half: false, radv_aco_exact: false, half_rounding: false }
}

fn sink_u32(b: &mut Build, v: ValueId) {
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    b.effect(0, |a| lds_store(a, zero, v));
}

fn sink_bool(b: &mut Build, v: ValueId) {
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let u = b.value(0, Ty::U32, Op::Select { condition: v, yes: one, no: zero });
    sink_u32(b, u);
}

fn unorm_load_f32(b: &mut Build) -> ValueId {
    let eff = b.effect(0, |after| {
        Op::Mem(Box::new(MemAccess {
            after,
            op: MemOp::Load,
            space: MemSpace::Buffer,
            descriptor: None,
            sampler: None,
            address: Address::None,
            data: Args::new(&[]),
            result: Some(Ty::V(Scalar::F32, 4)),
            format: Some(50),
            dmask: 0xf,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: Some(ViewKey {
                origin: OriginKey::Heap,
                kind: DescKind::TypedBuffer,
                comp: CompType::Unorm,
                role: AccessRole::Read,
            }),
        }))
    });
    let vec = b.value(0, Ty::V(Scalar::F32, 4), Op::Loaded(EffectId(eff)));
    b.value(0, Ty::F32, Op::Extract { value: vec, index: 0 })
}

fn has_op(host: &HostModule, pred: impl Fn(&Op) -> bool) -> bool {
    host.module.values.iter().any(|v| pred(&v.op))
}

fn count_op(host: &HostModule, pred: impl Fn(&Op) -> bool) -> usize {
    host.module.values.iter().filter(|v| pred(&v.op)).count()
}

fn ulp_distance(a: f32, b: f32) -> u32 {
    let ua = a.to_bits();
    let ub = b.to_bits();
    if (ua & 0x7fff_ffff) == 0 && (ub & 0x7fff_ffff) == 0 {
        return 0;
    }
    if (ua >> 31) != (ub >> 31) {
        return (ua & 0x7fff_ffff).saturating_add(ub & 0x7fff_ffff);
    }
    ua.abs_diff(ub)
}

#[test]
fn ftz32_pos0_and_signed_caches_stay_strictly_isolated() {
    let mut m_in = fp_mode(Precision::Single);
    m_in.flush_input = true;

    // pos_zero consumer (Cmp) BEFORE signed consumers (Rcp and stored Sin) in the same block.
    let mut b = base_build();
    let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let cmp = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[x, y]), m_in));
    let rcp = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[x]), m_in));
    let sin = b.value(0, Ty::F32, Op::Fp(FpOp::Sin, Args::new(&[x]), m_in));
    sink_bool(&mut b, cmp);
    sink_f32(&mut b, rcp);
    sink_f32(&mut b, sin);

    let host = run_lower(b, nv_cfg(EntryFp32Mode::Preserve));
    assert_eq!(count_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == x)), 1);
    assert!(has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, pos_zero: false, .. }) if *value == x)));
    assert!(!has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, pos_zero: true, .. }) if *value == x)));

    let neg_sub = 0x8000_0001u32;
    let mut inputs = FxMap::default();
    inputs.insert(x, u64::from(neg_sub));
    inputs.insert(y, u64::from(0.0f32.to_bits()));
    assert_eq!(eval_block(&host, &inputs, cmp), 0);
    assert_eq!(eval_block(&host, &inputs, rcp) as u32, f32::NEG_INFINITY.to_bits());
    assert_eq!(eval_block(&host, &inputs, sin) as u32, (-0.0f32).to_bits());

    // Reverse order: signed consumer FIRST, pos_zero consumer SECOND reuses the single signed FTZ32.
    let mut b_rev = base_build();
    let xr = b_rev.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let yr = b_rev.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let rcp_r = b_rev.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[xr]), m_in));
    let cmp_r = b_rev.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[xr, yr]), m_in));
    sink_f32(&mut b_rev, rcp_r);
    sink_bool(&mut b_rev, cmp_r);

    let host_rev = run_lower(b_rev, nv_cfg(EntryFp32Mode::Preserve));
    assert_eq!(count_op(&host_rev, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == xr)), 1);
    assert!(has_op(&host_rev, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, pos_zero: false, .. }) if *value == xr)));

    // Cross-block hoisting: all-pos0 hoists pos_zero:true; mixed hoists pos_zero:false.
    for mixed in [false, true] {
        let mut bm = base_build();
        let lid = bm.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k1 = bm.value(0, Ty::U32, Op::Bits(1));
        let cond = bm.value(0, Ty::BOOL, cmp_lt(lid, k1));
        let xv = bm.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let yv = bm.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let tb = bm.block();
        let eb = bm.block();
        let mb = bm.block();
        bm.branch(0, cond, tb, eb);
        bm.effect_phi(tb);
        bm.effect_phi(eb);
        let c1 = bm.value(tb, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[xv, yv]), m_in));
        let one = bm.value(tb, Ty::U32, Op::Bits(1));
        let zu = bm.value(tb, Ty::U32, Op::Bits(0));
        let u1 = bm.value(tb, Ty::U32, Op::Select { condition: c1, yes: one, no: zu });
        bm.effect(tb, |a| lds_store(a, zu, u1));
        if mixed {
            let r2 = bm.value(eb, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[xv]), m_in));
            let u2 = bm.value(eb, Ty::U32, Op::Bitcast(r2));
            let zu2 = bm.value(eb, Ty::U32, Op::Bits(0));
            bm.effect(eb, |a| lds_store(a, zu2, u2));
        } else {
            let c2 = bm.value(eb, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), Args::new(&[xv, yv]), m_in));
            let one2 = bm.value(eb, Ty::U32, Op::Bits(1));
            let zu2 = bm.value(eb, Ty::U32, Op::Bits(0));
            let u2 = bm.value(eb, Ty::U32, Op::Select { condition: c2, yes: one2, no: zu2 });
            bm.effect(eb, |a| lds_store(a, zu2, u2));
        }
        bm.jump(tb, mb);
        bm.jump(eb, mb);
        bm.effect_phi(mb);
        bm.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(tb))],
                no: vec![StructuredNode::Block(BlockId(eb))],
                merge: BlockId(mb),
            },
            StructuredNode::Return(BlockId(mb)),
        ];
        bm.close_effect_phis();
        let host_m = run_lower(bm, nv_cfg(EntryFp32Mode::Preserve));
        assert_eq!(count_op(&host_m, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == xv)), 1);
        assert!(has_op(&host_m, |op| matches!(
            op,
            Op::Host(HostOp::Ftz32 { value, pos_zero, .. }) if *value == xv && *pos_zero == !mixed
        )));
    }
}

#[test]
fn unit_partner_exemption_and_negative_soundness_cases() {
    let cfg_u = nv_cfg(EntryFp32Mode::Unconstrained);
    let mut m_io = fp_mode(Precision::Single);
    m_io.flush_input = true;
    m_io.flush_output = true;

    // Mul(x, unorm) under Unconstrained + NvObs elides input and output FTZ32.
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let u = unorm_load_f32(&mut b);
        let p = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, u]), m_io));
        sink_f32(&mut b, p);
        let host = run_lower(b, cfg_u);
        assert!(!has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))));
    }

    // W22 waiver: Mul(x, FromInt) elides input FTZ under Unconstrained + NvObs, while Preserve keeps input FTZ.
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let ui = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let big = b.value(0, Ty::F32, Op::Cvt(CvtOp::FromInt { signed: false }, Args::new(&[ui]), fp_mode(Precision::Single)));
        let p = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, big]), m_io));
        sink_f32(&mut b, p);
        let host_u = run_lower(b, cfg_u);
        assert!(!has_op(&host_u, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == x)));

        let mut b_p = base_build();
        let xp = b_p.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let uip = b_p.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let bigp = b_p.value(0, Ty::F32, Op::Cvt(CvtOp::FromInt { signed: false }, Args::new(&[uip]), fp_mode(Precision::Single)));
        let pp = b_p.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[xp, bigp]), m_io));
        sink_f32(&mut b_p, pp);
        let host_p = run_lower(b_p, nv_cfg(EntryFp32Mode::Preserve));
        assert!(has_op(&host_p, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == xp)));
        let mut inputs = FxMap::default();
        inputs.insert(xp, 1);
        inputs.insert(uip, 1u64 << 31);
        assert_eq!(eval_block(&host_p, &inputs, pp) as u32, 0);
    }

    // LegacyMul(x, unorm) lowers to native FMul under W23 waiver, while LegacyMul(x, 0.5) keeps SIGN_ONLY (+0.0).
    {
        let mut m_leg = m_io;
        m_leg.legacy = true;
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let u = unorm_load_f32(&mut b);
        let p = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, u]), m_leg));
        sink_f32(&mut b, p);
        let host = run_lower(b, cfg_u);
        assert!(!has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == x)));
        let mut inputs = FxMap::default();
        inputs.insert(x, 0x8000_0000);
        inputs.insert(u, u64::from(0.5f32.to_bits()));
        assert_eq!(eval_block(&host, &inputs, p) as u32, (-0.0f32).to_bits());

        let mut bk = base_build();
        let xk = bk.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let half = bk.value(0, Ty::F32, Op::Bits(u64::from(0.5f32.to_bits())));
        let pk = bk.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[xk, half]), m_leg));
        sink_f32(&mut bk, pk);
        let host_k = run_lower(bk, cfg_u);
        assert!(!has_op(&host_k, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == xk)));
        let mut in_k = FxMap::default();
        in_k.insert(xk, 0x8000_0000);
        assert_eq!(eval_block(&host_k, &in_k, pk) as u32, 0.0f32.to_bits());
    }

    // Mul(x, unorm) with Scale::Two + flush_output elides SW scale flush under Unconstrained + NvObs.
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let u = unorm_load_f32(&mut b);
        let mut m_s2 = m_io;
        m_s2.scale = Scale::Two;
        let p = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, u]), m_s2));
        sink_f32(&mut b, p);
        let host = run_lower(b, cfg_u);
        assert!(!has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))));
        assert!(!has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Nlt), _, _))));
    }
}

#[test]
fn rcp_and_rsq_never_use_pos0_ftz_even_when_zero_sign_unobserved() {
    let cfg_p = nv_cfg(EntryFp32Mode::Preserve);
    let mut m_in = fp_mode(Precision::Single);
    m_in.flush_input = true;

    for fop in [FpOp::Rcp, FpOp::Rsq] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let r = b.value(0, Ty::F32, Op::Fp(fop, Args::new(&[x]), m_in));
        let zero = b.value(0, Ty::F32, Op::Bits(0));
        let cmp = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), Args::new(&[r, zero]), fp_mode(Precision::Single)));
        sink_bool(&mut b, cmp);

        let host = run_lower(b, cfg_p);
        assert!(
            has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, pos_zero: false, .. }) if *value == x)),
            "{fop:?} must emit sign-preserving Ftz32"
        );
        assert!(
            !has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, pos_zero: true, .. }) if *value == x)),
            "{fop:?} must NEVER emit pos_zero Ftz32"
        );
        let mut inputs = FxMap::default();
        inputs.insert(x, 0x8000_0001);
        assert_eq!(eval_block(&host, &inputs, r) as u32, f32::NEG_INFINITY.to_bits());
        assert_eq!(eval_block(&host, &inputs, cmp), 1);
    }
}

#[test]
fn non_subnormal_propagation_code_const_and_clamp01_flush() {
    let cfg_u = nv_cfg(EntryFp32Mode::Unconstrained);
    let cfg_p = nv_cfg(EntryFp32Mode::Preserve);
    let mut m_in = fp_mode(Precision::Single);
    m_in.flush_input = true;

    // Mul(known_flushed, GE_ONE) skips downstream FTZ at Cmp.
    {
        let mut b = base_build();
        let u = unorm_load_f32(&mut b);
        let two = b.value(0, Ty::F32, Op::Bits(u64::from(2.0f32.to_bits())));
        let prod = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[u, two]), fp_mode(Precision::Single)));
        let z = b.value(0, Ty::F32, Op::Bits(0));
        let cmp = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[prod, z]), m_in));
        sink_bool(&mut b, cmp);
        let host = run_lower(b, cfg_p);
        assert!(!has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))));
    }

    // Same-sign Add(nonneg_flushed, nonneg_flushed) skips downstream FTZ; opposite-sign Add keeps FTZ.
    for opposite in [false, true] {
        let mut b = base_build();
        let a = unorm_load_f32(&mut b);
        let c = unorm_load_f32(&mut b);
        let mut m_add = fp_mode(Precision::Single);
        m_add.negate[1] = opposite;
        let sum = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[a, c]), m_add));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
        let cmp = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[sum, y]), m_in));
        sink_bool(&mut b, cmp);
        let host = run_lower(b, cfg_p);
        assert_eq!(has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == sum)), opposite);
    }

    // CodeConst load skips downstream FTZ iff all code_consts words are non-subnormal.
    for has_sub in [false, true] {
        let mut b = base_build();
        b.m.code_consts = Some(CodeConsts {
            base: 0,
            words: if has_sub { Box::new([0x3f80_0000, 1]) } else { Box::new([0x3f80_0000, 0x0000_0000]) },
        });
        let addr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let eff = b.effect(0, |after| {
            Op::Mem(Box::new(MemAccess {
                after,
                op: MemOp::Load,
                space: MemSpace::CodeConst,
                descriptor: None,
                sampler: None,
                address: Address::Offset { index: None, offset: Some(addr), soffset: None, constant: 0 },
                data: Args::new(&[]),
                result: Some(Ty::F32),
                format: None,
                dmask: 1,
                flags: MemFlags::default(),
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: None,
            }))
        });
        let loaded = b.value(0, Ty::F32, Op::Loaded(EffectId(eff)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let cmp = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[loaded, y]), m_in));
        sink_bool(&mut b, cmp);
        let host = run_lower(b, cfg_p);
        assert_eq!(
            has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == loaded)),
            has_sub
        );
    }

    // 2-op Clamp01 flush: clamped Add feeding a flushing Min uses Clamp01 { flush_subnorm: true } and zero Ftz32.
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let mut m_c = fp_mode(Precision::Single);
        m_c.clamp = true;
        m_c.flush_output = true;
        let clamped = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m_c));
        let one = b.value(0, Ty::F32, Op::Bits(u64::from(1.0f32.to_bits())));
        let min = b.value(0, Ty::F32, Op::Fp(FpOp::Min, Args::new(&[clamped, one]), m_in));
        sink_f32(&mut b, min);
        let host = run_lower(b, cfg_u);
        assert!(has_op(&host, |op| matches!(op, Op::Host(HostOp::Clamp01 { flush_subnorm: true, .. }))));
        assert!(!has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == clamped)));
        let mut inputs = FxMap::default();
        inputs.insert(x, 1);
        inputs.insert(y, 0);
        assert_eq!(eval_block(&host, &inputs, clamped) as u32, 0);
        assert_eq!(eval_block(&host, &inputs, min) as u32, 0);
    }
}

#[test]
fn native_glsl_sin_cos_emits_fp_sin_passes_near_axis_and_skips_neg_zero_when_unobserved() {
    let cfg_u = nv_cfg(EntryFp32Mode::Unconstrained);
    let samples: [f32; 16] = [
        0.0,
        -0.0,
        0.0001,
        0.125,
        -0.125,
        0.2499999,
        0.25,
        -0.25,
        -0.2500001,
        0.5,
        -0.5,
        0.5000001,
        1.0e8,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for (fop, cos) in [(FpOp::Sin, false), (FpOp::Cos, true)] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let r = b.value(0, Ty::F32, Op::Fp(fop, Args::new(&[x]), fp_mode(Precision::Single)));
        sink_f32(&mut b, r);

        let host = run_lower(b, cfg_u);
        assert!(!has_op(&host, |op| matches!(op, Op::Fp(FpOp::Sin, _, _))));
        assert!(has_op(&host, |op| matches!(op, Op::Fp(FpOp::Fma, _, _))));
        assert!(!has_op(&host, |op| matches!(op, Op::Host(HostOp::FpHelper { kind: FpHelperKind::Trig32 { .. }, .. }))));
        if !cos {
            assert!(has_op(&host, |op| matches!(op, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, _))));
        }

        for &val in &samples {
            let mut inputs = FxMap::default();
            inputs.insert(x, u64::from(val.to_bits()));
            let got = f32::from_bits(eval_block(&host, &inputs, r) as u32);
            if !val.is_finite() {
                assert!(got.is_nan(), "{fop:?}({val}) expected NaN, got {got}");
                continue;
            }
            if val == 0.0 {
                let want = if cos { 1.0f32 } else { val };
                assert_eq!(got.to_bits(), want.to_bits(), "{fop:?}({val})");
                continue;
            }
            let frac = f64::from(val) - f64::from(val).round_ties_even();
            let want = if cos {
                if frac.abs() == 0.25 { 0.0f32 } else { (std::f64::consts::TAU * frac).cos() as f32 }
            } else if frac == 0.0 || frac.abs() == 0.5 {
                0.0f32
            } else {
                (std::f64::consts::TAU * frac).sin() as f32
            };
            let ulp = ulp_distance(got, want);
            assert!(ulp <= 2, "{fop:?}({val}): got={got} want={want} ulp={ulp}");
        }
    }

    // Sin with zero_sign_unobserved skips the -0.0 integer compare + select.
    let mut b_zsu = base_build();
    let x = b_zsu.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let s = b_zsu.value(0, Ty::F32, Op::Fp(FpOp::Sin, Args::new(&[x]), fp_mode(Precision::Single)));
    let zero = b_zsu.value(0, Ty::F32, Op::Bits(0));
    let cmp = b_zsu.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[s, zero]), fp_mode(Precision::Single)));
    sink_bool(&mut b_zsu, cmp);
    let host_zsu = run_lower(b_zsu, cfg_u);
    assert!(!has_op(&host_zsu, |op| matches!(op, Op::Fp(FpOp::Sin, _, _))));
    assert!(has_op(&host_zsu, |op| matches!(op, Op::Fp(FpOp::Fma, _, _))));
    assert!(!has_op(&host_zsu, |op| matches!(op, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, _))));
}

#[test]
fn fp_sign_mod_emitted_under_nv_obs_and_exact_keeps_bitwise_path() {
    for (abs, neg) in [(true, false), (false, true), (true, true)] {
        let build = || {
            let mut b = base_build();
            let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
            let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
            let mut m = fp_mode(Precision::Single);
            m.absolute[0] = abs;
            m.negate[0] = neg;
            let r = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m));
            sink_f32(&mut b, r);
            (b, x, y, r)
        };

        let (b_nv, x_nv, y_nv, r_nv) = build();
        let host_nv = run_lower(b_nv, nv_cfg(EntryFp32Mode::Unconstrained));
        assert!(has_op(&host_nv, |op| matches!(
            op,
            Op::Host(HostOp::FpSignMod { value, abs: a, neg: n }) if *value == x_nv && *a == abs && *n == neg
        )));
        assert!(!has_op(&host_nv, |op| matches!(op, Op::Int(IntOp::And | IntOp::Xor, _))));

        let (b_ex, x_ex, y_ex, r_ex) = build();
        let host_ex = run_lower(b_ex, exact_cfg(EntryFp32Mode::Preserve));
        assert!(!has_op(&host_ex, |op| matches!(op, Op::Host(HostOp::FpSignMod { .. }))));
        assert!(has_op(&host_ex, |op| matches!(op, Op::Int(IntOp::And | IntOp::Xor, _))));

        for x_val in [-3.5f32, 3.5f32, -0.0f32, 0.0f32] {
            let mut in_nv = FxMap::default();
            in_nv.insert(x_nv, u64::from(x_val.to_bits()));
            in_nv.insert(y_nv, u64::from(1.0f32.to_bits()));
            let mut in_ex = FxMap::default();
            in_ex.insert(x_ex, u64::from(x_val.to_bits()));
            in_ex.insert(y_ex, u64::from(1.0f32.to_bits()));
            assert_eq!(eval_block(&host_nv, &in_nv, r_nv), eval_block(&host_ex, &in_ex, r_ex));
        }
    }
}

#[test]
fn ftz32_signed_bit_exact_and_nonneg_flag_preserves_negative_zero() {
    let cfg_p = nv_cfg(EntryFp32Mode::Preserve);
    let mut m_in = fp_mode(Precision::Single);
    m_in.flush_input = true;

    // Unknown signed Ftz32 (nonneg: false, pos_zero: false) preserves exact sign, normals, inf, and NaN payload.
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[x]), m_in));
        sink_f32(&mut b, r);
        let host = run_lower(b, cfg_p);
        let ftz_id = host
            .module
            .values
            .iter()
            .enumerate()
            .find_map(|(i, v)| {
                matches!(
                    v.op,
                    Op::Host(HostOp::Ftz32 { value, inline: true, pos_zero: false, nonneg: false }) if value == x
                )
                .then_some(ValueId(i as u32))
            })
            .expect("signed nonneg=false Ftz32");
        for (inp, want) in [
            (0x8000_0001u32, 0x8000_0000u32),
            (0x0000_0001, 0x0000_0000),
            (0x8000_0000, 0x8000_0000),
            (0x0000_0000, 0x0000_0000),
            (f32::MIN_POSITIVE.to_bits(), f32::MIN_POSITIVE.to_bits()),
            ((-f32::MIN_POSITIVE).to_bits(), (-f32::MIN_POSITIVE).to_bits()),
            ((-3.25f32).to_bits(), (-3.25f32).to_bits()),
            (f32::INFINITY.to_bits(), f32::INFINITY.to_bits()),
            (f32::NEG_INFINITY.to_bits(), f32::NEG_INFINITY.to_bits()),
            (0x7fc0_0001, 0x7fc0_0001),
            (0xffc0_1234, 0xffc0_1234),
        ] {
            let mut inputs = FxMap::default();
            inputs.insert(x, u64::from(inp));
            assert_eq!(eval_block(&host, &inputs, ftz_id) as u32, want, "input={inp:#010x}");
        }
    }

    // NONNEG value (Max(x, -0.0) or Sqrt-like nonneg) emits nonneg: true Ftz32 and preserves -0.0 on signed path.
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let nz = b.value(0, Ty::F32, Op::Bits(u64::from((-0.0f32).to_bits())));
        let nn = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[nz, x]), fp_mode(Precision::Single)));
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[nn]), m_in));
        sink_f32(&mut b, r);
        let host = run_lower(b, cfg_p);
        let ftz_id = host
            .module
            .values
            .iter()
            .enumerate()
            .find_map(|(i, v)| {
                matches!(
                    v.op,
                    Op::Host(HostOp::Ftz32 { value, inline: true, pos_zero: false, nonneg: true }) if value == nn
                )
                .then_some(ValueId(i as u32))
            })
            .expect("signed nonneg=true Ftz32");
        for (inp, want) in [
            (0x8000_0000u32, 0x8000_0000u32),
            (0x0000_0000, 0x0000_0000),
            (0x0000_0001, 0x0000_0000),
            (f32::MIN_POSITIVE.to_bits(), f32::MIN_POSITIVE.to_bits()),
            ((2.5f32).to_bits(), (2.5f32).to_bits()),
            (f32::INFINITY.to_bits(), f32::INFINITY.to_bits()),
        ] {
            let mut inputs = FxMap::default();
            inputs.insert(x, u64::from(inp));
            assert_eq!(eval_block(&host, &inputs, ftz_id) as u32, want, "nonneg signed input={inp:#010x}");
        }
        let mut neg_zero_in = FxMap::default();
        neg_zero_in.insert(x, u64::from((-0.0f32).to_bits()));
        assert_eq!(eval_block(&host, &neg_zero_in, r) as u32, f32::NEG_INFINITY.to_bits());
    }

    // NONNEG value feeding pos_zero site (dynamic Cmp) emits 2-op (pos_zero: true, nonneg: true) Ftz32.
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let z = b.value(0, Ty::F32, Op::Bits(0));
        let nn = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[x, z]), fp_mode(Precision::Single)));
        let cmp = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[nn, y]), m_in));
        sink_bool(&mut b, cmp);
        let host = run_lower(b, cfg_p);
        assert!(has_op(&host, |op| matches!(
            op,
            Op::Host(HostOp::Ftz32 { value, inline: true, pos_zero: true, nonneg: true }) if *value == nn
        )));
    }
}

#[test]
fn lever_4b_lowering_same_sign_ge_one_and_mad_addend() {
    let cfg_u = nv_cfg(EntryFp32Mode::Unconstrained);
    let mut leg = fp_mode(Precision::Single);
    leg.legacy = true;

    // Same-sign NONNEG LegacyMul lowers with Lever 4b (Cmp(Lg)) instead of 2-test Cmp(Eq).
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let z = b.value(0, Ty::F32, Op::Bits(0));
        let rx = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[x]), fp_mode(Precision::Single)));
        let ry = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[y]), fp_mode(Precision::Single)));
        let a = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[rx, z]), fp_mode(Precision::Single)));
        let c = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[ry, z]), fp_mode(Precision::Single)));
        let prod = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[a, c]), leg));
        sink_f32(&mut b, prod);
        let host = run_lower(b, cfg_u);
        assert!(has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Lg), _, _))));
        assert!(!has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Eq), _, _))));
        let mut inputs = FxMap::default();
        inputs.insert(rx, u64::from(0.0f32.to_bits()));
        inputs.insert(ry, u64::from(f32::INFINITY.to_bits()));
        assert_eq!(eval_block(&host, &inputs, prod) as u32, 0.0f32.to_bits());
    }

    // LegacyMad with NOT_NAN opposite-sign factors + no_neg_zero (unorm) addend lowers with Lever 4b.
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let z = b.value(0, Ty::F32, Op::Bits(0));
        let rx = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[x]), fp_mode(Precision::Single)));
        let ry = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[y]), fp_mode(Precision::Single)));
        let a = b.value(0, Ty::F32, Op::Fp(FpOp::Min, Args::new(&[rx, z]), fp_mode(Precision::Single)));
        let c = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[ry, z]), fp_mode(Precision::Single)));
        let u = unorm_load_f32(&mut b);
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::Mad, Args::new(&[a, c, u]), leg));
        sink_f32(&mut b, r);
        let host = run_lower(b, cfg_u);
        assert!(has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Lg), _, _))));
        assert!(!has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Eq), _, _))));
        let mut inputs = FxMap::default();
        inputs.insert(rx, u64::from((-f32::MIN_POSITIVE).to_bits()));
        inputs.insert(ry, u64::from(f32::MIN_POSITIVE.to_bits()));
        inputs.insert(u, u64::from(0.0f32.to_bits()));
        assert_eq!(eval_block(&host, &inputs, r) as u32, 0.0f32.to_bits());
    }

    // GE_ONE + NOT_NAN + flush_input LegacyMul lowers with Lever 4b and skips explicit FTZ under FlushToZero.
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let z = b.value(0, Ty::F32, Op::Bits(0));
        let nn = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[x, z]), fp_mode(Precision::Single)));
        let np = b.value(0, Ty::F32, Op::Fp(FpOp::Min, Args::new(&[y, z]), fp_mode(Precision::Single)));
        let ge1 = b.value(0, Ty::F32, Op::Fp(FpOp::Exp2, Args::new(&[nn]), fp_mode(Precision::Single)));
        let mut leg_in = leg;
        leg_in.flush_input = true;
        let prod = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[ge1, np]), leg_in));
        sink_f32(&mut b, prod);
        let host = run_lower(b, nv_cfg(EntryFp32Mode::FlushToZero));
        assert!(has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Lg), _, _))));
        assert!(!has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))));
    }
}

#[test]
fn no_double_ftz_on_flushed_min_or_ge_one_mul() {
    let cfg_p = nv_cfg(EntryFp32Mode::Preserve);
    let mut m_io = fp_mode(Precision::Single);
    m_io.flush_input = true;
    m_io.flush_output = true;

    // Min with flush_input + flush_output flushes inputs only, never emitting a second Ftz32 on its result.
    let mut b = base_build();
    let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let mn = b.value(0, Ty::F32, Op::Fp(FpOp::Min, Args::new(&[x, y]), m_io));
    sink_f32(&mut b, mn);
    let host = run_lower(b, cfg_p);
    assert_eq!(count_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))), 2);
    assert!(!has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == mn)));

    // Mul(x, 2.0) with flush_input + flush_output flushes x only, skipping output Ftz32.
    let mut b2 = base_build();
    let x2 = b2.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let two = b2.value(0, Ty::F32, Op::Bits(u64::from(2.0f32.to_bits())));
    let p2 = b2.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x2, two]), m_io));
    sink_f32(&mut b2, p2);
    let host2 = run_lower(b2, cfg_p);
    assert_eq!(count_op(&host2, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))), 1);
}

#[test]
fn fused_ftz_legacy_mul_mad_fma_bit_exact_and_no_standalone_factor_ftz() {
    let cfg_u = nv_cfg(EntryFp32Mode::Preserve);
    let mut leg_in = fp_mode(Precision::Single);
    leg_in.legacy = true;
    leg_in.flush_input = true;

    let sub_pos = 0x0000_0001u32;
    let sub_neg = 0x8000_0001u32;
    let big = 0x7f00_0000u32; // 2^127
    let inf = f32::INFINITY.to_bits();
    let nan = 0x7fc0_0001u32;
    let pz = 0x0000_0000u32;
    let nz = 0x8000_0000u32;
    let flt_min = f32::MIN_POSITIVE.to_bits();
    let neg_flt_min = (-f32::MIN_POSITIVE).to_bits();

    for fop in [FpOp::Mul, FpOp::Mad, FpOp::Fma] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let z = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
        let a = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[x]), fp_mode(Precision::Single)));
        let c = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[y]), fp_mode(Precision::Single)));
        let args = if fop == FpOp::Mul { Args::new(&[a, c]) } else { Args::new(&[a, c, z]) };
        let r = b.value(0, Ty::F32, Op::Fp(fop, args, leg_in));
        sink_f32(&mut b, r);
        let host = run_lower(b, cfg_u);

        assert!(
            !has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == a || *value == c)),
            "{fop:?} must fuse factor Ftz32 into zero-test"
        );
        assert_eq!(count_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Nlt), _, _))), 2);

        let eval = |a_b: u32, b_b: u32, c_b: u32| -> u32 {
            let mut inputs = FxMap::default();
            inputs.insert(a, u64::from(a_b));
            inputs.insert(c, u64::from(b_b));
            inputs.insert(z, u64::from(c_b));
            eval_block(&host, &inputs, r) as u32
        };

        let c_add = 5.0f32.to_bits();
        let zero_out = if fop == FpOp::Mul { pz } else { c_add };
        for sub in [sub_pos, sub_neg] {
            assert_eq!(eval(sub, inf, c_add), zero_out, "{fop:?} sub*inf");
            assert_eq!(eval(inf, sub, c_add), zero_out, "{fop:?} inf*sub");
            assert_eq!(eval(sub, nan, c_add), zero_out, "{fop:?} sub*nan");
            assert_eq!(eval(nan, sub, c_add), zero_out, "{fop:?} nan*sub");
            assert_eq!(eval(sub, big, c_add), zero_out, "{fop:?} sub*2^127");
            assert_eq!(eval(big, sub, c_add), zero_out, "{fop:?} 2^127*sub");
        }
        assert!(f32::from_bits(eval(nan, 2.0f32.to_bits(), c_add)).is_nan(), "{fop:?} nan*2");
        assert_eq!(eval(pz, inf, c_add), zero_out, "{fop:?} +0*inf");
        assert_eq!(eval(nz, inf, c_add), zero_out, "{fop:?} -0*inf");
        assert_eq!(eval(neg_flt_min, flt_min, nz), nz, "{fop:?} preserves -0.0 underflow");
        assert_eq!(
            eval((-2.0f32).to_bits(), 3.0f32.to_bits(), 1.0f32.to_bits()),
            if fop == FpOp::Mul { (-6.0f32).to_bits() } else { (-5.0f32).to_bits() }
        );
    }

    // Fused abs/neg reuses FAbs(a) when mode.absolute[0] is set and skips FAbs when nonneg.
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let zero = b.value(0, Ty::F32, Op::Bits(0));
        let a = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[x]), fp_mode(Precision::Single)));
        let ry = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[y]), fp_mode(Precision::Single)));
        let nn_y = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[ry, zero]), fp_mode(Precision::Single)));
        let mut m = leg_in;
        m.absolute[0] = true;
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[a, nn_y]), m));
        sink_f32(&mut b, r);
        let host = run_lower(b, cfg_u);
        assert_eq!(count_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))), 0);
        assert_eq!(
            count_op(&host, |op| matches!(op, Op::Host(HostOp::FpSignMod { abs: true, neg: false, .. }))),
            1
        );
        let mut inputs = FxMap::default();
        inputs.insert(a, u64::from((-2.0f32).to_bits()));
        inputs.insert(ry, u64::from(3.0f32.to_bits()));
        assert_eq!(eval_block(&host, &inputs, r) as u32, 6.0f32.to_bits());
        inputs.insert(a, u64::from(sub_neg));
        inputs.insert(ry, u64::from(inf));
        assert_eq!(eval_block(&host, &inputs, r) as u32, pz);
    }

    // Multi-block fusable legacy factors do NOT trigger cross-block shared_ftz hoisting.
    {
        let mut bm = base_build();
        let lid = bm.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k1 = bm.value(0, Ty::U32, Op::Bits(1));
        let cond = bm.value(0, Ty::BOOL, cmp_lt(lid, k1));
        let xv = bm.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let yv = bm.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let xa = bm.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[xv]), fp_mode(Precision::Single)));
        let ya = bm.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[yv]), fp_mode(Precision::Single)));
        let tb = bm.block();
        let eb = bm.block();
        let mb = bm.block();
        bm.branch(0, cond, tb, eb);
        bm.effect_phi(tb);
        bm.effect_phi(eb);
        let p1 = bm.value(tb, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[xa, ya]), leg_in));
        let u1 = bm.value(tb, Ty::U32, Op::Bitcast(p1));
        let zu1 = bm.value(tb, Ty::U32, Op::Bits(0));
        bm.effect(tb, |a| lds_store(a, zu1, u1));
        let p2 = bm.value(eb, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[xa, ya]), leg_in));
        let u2 = bm.value(eb, Ty::U32, Op::Bitcast(p2));
        let zu2 = bm.value(eb, Ty::U32, Op::Bits(0));
        bm.effect(eb, |a| lds_store(a, zu2, u2));
        bm.jump(tb, mb);
        bm.jump(eb, mb);
        bm.effect_phi(mb);
        bm.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(tb))],
                no: vec![StructuredNode::Block(BlockId(eb))],
                merge: BlockId(mb),
            },
            StructuredNode::Return(BlockId(mb)),
        ];
        bm.close_effect_phis();
        let host_m = run_lower(bm, cfg_u);
        assert_eq!(count_op(&host_m, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))), 0);
    }
}

#[test]
fn lever_4b_kept_for_flushed_factors_and_dot_self_fma_addend() {
    let cfg_u = nv_cfg(EntryFp32Mode::Unconstrained);
    let mut leg_in = fp_mode(Precision::Single);
    leg_in.legacy = true;
    leg_in.flush_input = true;

    // Both factors known flushed + NOT_NAN (Floor(Max/Min)) + dot-self Fma(y, y, lmul) -> zsu == true -> LEVER_4B (3 ops).
    let mut b = base_build();
    let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let z = b.value(0, Ty::F32, Op::Bits(0));
    let rx = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[x]), fp_mode(Precision::Single)));
    let ry = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[y]), fp_mode(Precision::Single)));
    let nn = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[rx, z]), fp_mode(Precision::Single)));
    let np = b.value(0, Ty::F32, Op::Fp(FpOp::Min, Args::new(&[ry, z]), fp_mode(Precision::Single)));
    let fa = b.value(0, Ty::F32, Op::Fp(FpOp::Floor, Args::new(&[nn]), fp_mode(Precision::Single)));
    let fb = b.value(0, Ty::F32, Op::Fp(FpOp::Floor, Args::new(&[np]), fp_mode(Precision::Single)));
    let lmul = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[fa, fb]), leg_in));
    let dot = b.value(0, Ty::F32, Op::Fp(FpOp::Fma, Args::new(&[y, y, lmul]), fp_mode(Precision::Single)));
    sink_f32(&mut b, dot);

    let host = run_lower(b, cfg_u);
    assert!(has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Lg), _, _))));
    assert!(!has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Nlt), _, _))));
    assert!(!has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Eq), _, _))));
    assert_eq!(count_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))), 0);
}

#[test]
fn omod_unsign_zero_skipped_when_zero_sign_unobserved_and_kept_when_observed() {
    let cfg_u = nv_cfg(EntryFp32Mode::Unconstrained);
    let mut m_s2 = fp_mode(Precision::Single);
    m_s2.scale = Scale::Two;

    // Zero sign unobserved (feeds Cmp): skips omod_unsign_zero completely (zero IntOp::Cmp).
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let scaled = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m_s2));
        let z = b.value(0, Ty::F32, Op::Bits(0));
        let cmp = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[scaled, z]), fp_mode(Precision::Single)));
        sink_bool(&mut b, cmp);
        let host = run_lower(b, cfg_u);
        assert!(!has_op(&host, |op| matches!(op, Op::Int(IntOp::Cmp { .. }, _))));
        let mut inputs = FxMap::default();
        inputs.insert(x, u64::from(1.5f32.to_bits()));
        inputs.insert(y, u64::from(0.5f32.to_bits()));
        assert_eq!(eval_block(&host, &inputs, scaled) as u32, 4.0f32.to_bits());
    }

    // Zero sign observed (sunk directly to store): keeps omod_unsign_zero so (-0.0) * 2 = +0.0.
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let scaled = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m_s2));
        sink_f32(&mut b, scaled);
        let host = run_lower(b, cfg_u);
        assert!(has_op(&host, |op| matches!(op, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, _))));
        let mut inputs = FxMap::default();
        inputs.insert(x, u64::from((-0.0f32).to_bits()));
        inputs.insert(y, u64::from((-0.0f32).to_bits()));
        assert_eq!(eval_block(&host, &inputs, scaled) as u32, 0.0f32.to_bits());
    }

    // Scale::Two + flush_output elides SW scale flush under Unconstrained + NvObs and preserves it under Preserve.
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let z = b.value(0, Ty::F32, Op::Bits(0));
        let mut m_sf = m_s2;
        m_sf.flush_output = true;
        let scaled = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, z]), m_sf));
        let mut m_cmp = fp_mode(Precision::Single);
        m_cmp.flush_input = true;
        let cmp = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[scaled, z]), m_cmp));
        sink_bool(&mut b, cmp);
        let host = run_lower(b, cfg_u);
        assert!(!has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Nlt), _, _))));
        assert!(!has_op(&host, |op| matches!(op, Op::Int(IntOp::Cmp { .. }, _))));
        assert!(!has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))));
    }
}

#[test]
fn cvt_from_int_byte_nibble_and_sign_clamp_propagate_facts_and_non_subnormal() {
    let cfg_u = nv_cfg(EntryFp32Mode::Unconstrained);
    let mut m_in = fp_mode(Precision::Single);
    m_in.flush_input = true;
    let mut m_io = m_in;
    m_io.flush_output = true;
    let mut m_leg = m_in;
    m_leg.legacy = true;

    let mut b = base_build();
    let u0 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let u1 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
    let fi_u = b.value(0, Ty::F32, Op::Cvt(CvtOp::FromInt { signed: false }, Args::new(&[u0]), fp_mode(Precision::Single)));
    let fi_s = b.value(0, Ty::F32, Op::Cvt(CvtOp::FromInt { signed: true }, Args::new(&[u1]), fp_mode(Precision::Single)));
    let fb = b.value(0, Ty::F32, Op::Cvt(CvtOp::FromByte(1), Args::new(&[u0]), fp_mode(Precision::Single)));
    let fnib = b.value(0, Ty::F32, Op::Cvt(CvtOp::FromNibbleOffset, Args::new(&[u1]), fp_mode(Precision::Single)));
    let nv = NvFloat::of_module(&b.m);
    for v in [fi_u, fi_s, fb, fnib] {
        assert!(nv.is_known_finite(v) && nv.is_known_b60(v));
    }
    assert!(nv.is_known_nonneg(fi_u) && nv.is_known_nonneg(fb));
    assert!(!nv.is_known_nonneg(fi_s) && !nv.is_known_nonneg(fnib));
    assert!(nv.is_known_unit(fnib) && !nv.is_known_unit(fb));

    let z = b.value(0, Ty::F32, Op::Bits(0));
    let leg_fb = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[fb, fi_u]), m_leg));
    let c_fi = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[fi_s, z]), m_in));
    let c_fb = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[fb, z]), m_in));
    let c_nib = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[fnib, z]), m_in));
    let sum_same = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[fi_s, fi_s]), fp_mode(Precision::Single)));
    let c_sum = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[sum_same, z]), m_in));
    let diff_same = b.value(0, Ty::F32, Op::Fp(FpOp::Sub, Args::new(&[x, x]), fp_mode(Precision::Single)));
    let c_diff = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[diff_same, z]), m_in));
    sink_f32(&mut b, leg_fb);
    for c in [c_fi, c_fb, c_nib, c_sum, c_diff] {
        sink_bool(&mut b, c);
    }

    let host = run_lower(b, cfg_u);
    assert!(!has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))));
    assert!(!has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Eq | CmpOp::Nlt), _, _))));

    let mut bu = base_build();
    let xu = bu.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let uu = bu.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let nib_u = bu.value(0, Ty::F32, Op::Cvt(CvtOp::FromNibbleOffset, Args::new(&[uu]), fp_mode(Precision::Single)));
    let unit_mul = bu.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[xu, nib_u]), m_io));
    sink_f32(&mut bu, unit_mul);
    let host_u = run_lower(bu, cfg_u);
    assert!(!has_op(&host_u, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == xu)));

    let mut b2 = base_build();
    let u2 = b2.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let raw = b2.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let fi = b2.value(0, Ty::F32, Op::Cvt(CvtOp::FromInt { signed: true }, Args::new(&[u2]), fp_mode(Precision::Single)));
    let sm = b2.value(0, Ty::F32, Op::Host(HostOp::FpSignMod { value: fi, abs: true, neg: false }));
    let cl = b2.value(0, Ty::F32, Op::Host(HostOp::Clamp01 { value: sm, dx10: true, flush_subnorm: false }));
    let cl_raw = b2.value(0, Ty::F32, Op::Host(HostOp::Clamp01 { value: raw, dx10: true, flush_subnorm: false }));
    let ftz = b2.value(0, Ty::F32, Op::Host(HostOp::Ftz32 { value: raw, inline: true, pos_zero: false, nonneg: false }));
    sink_f32(&mut b2, cl);
    sink_f32(&mut b2, cl_raw);
    sink_f32(&mut b2, ftz);
    b2.m.verify().unwrap();
    let nv2 = NvFloat::of_module(&b2.m);
    assert!(nv2.is_known_nonneg(sm) && nv2.is_known_finite(sm));
    assert!(nv2.is_known_unit(cl) && nv2.is_known_nonneg(cl));
    let ff = FlushFacts::of(&b2.m, &nv2, EntryFp32Mode::Unconstrained, true, false);
    assert!(ff.known[fi.index()] && ff.known[sm.index()] && ff.known[cl.index()] && ff.known[ftz.index()]);
    assert!(!ff.known[cl_raw.index()]);
}

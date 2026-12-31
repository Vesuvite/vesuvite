use super::eval_tests::{base_build, eval_block, f16_to_f32_bits, fp_mode, run_lower, sink_f16, sink_f32};
use super::*;
use crate::v2::certify::Execution;
use crate::v2::contracts::{WaveLowering, WaveModel, WavePlan};
use crate::v2::ir::{
    AccessRole, Address, CompType, DescKind, EffectId, ExecMask, FpHelperKind, Input, IntRound, MemAccess, MemFlags,
    MemOp, MemSpace, MixDst, MixSel, MixSrc, OriginKey, SysValue, ViewKey, Width,
};
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::{Build, caps, lds_store, options};

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

fn nv_cfg(entry_mode: EntryFp32Mode, native_half: bool) -> FpLowerConfig {
    FpLowerConfig { entry_mode, contract: FloatContract::NvObservation, native_half, radv_aco_exact: false, half_rounding: false }
}

fn exact_cfg(entry_mode: EntryFp32Mode, native_half: bool) -> FpLowerConfig {
    FpLowerConfig { entry_mode, contract: FloatContract::Exact, native_half, radv_aco_exact: false, half_rounding: false }
}

fn sink_u32(b: &mut Build, v: ValueId) {
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    b.effect(0, |a| lds_store(a, zero, v));
}

fn sink_f16x2(b: &mut Build, v: ValueId) {
    let u = b.value(0, Ty::U32, Op::Bitcast(v));
    sink_u32(b, u);
}

fn sink_bool(b: &mut Build, v: ValueId) {
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let u = b.value(0, Ty::U32, Op::Select { condition: v, yes: one, no: zero });
    sink_u32(b, u);
}

fn run_lower_allow_f64(b: Build, lower_cfg: FpLowerConfig) -> HostModule {
    let mut host = HostModule {
        module: b.m,
        width: Width::W32,
        model: WaveModel::Native(Width::W32),
        physical: Some([32, 1, 1]),
        chunks: 1,
        converges: true,
        scratch: None,
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin: Vec::new(),
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    };
    host.verify().unwrap();
    let mut bc = Build::cs(Width::W32, [32, 1, 1]);
    let lid = bc.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    bc.effect(0, |a| lds_store(a, lid, lid));
    bc.m.lds_bytes = 128;
    let plan = WavePlan::seal(Wave.lower(bc.m, options(caps(Width::W32, true))).unwrap());
    let mut exec: Execution = plan.execution().clone();
    exec.fp32_mode = lower_cfg.entry_mode;
    let ctx = PostCtx::new(&exec, plan.route(), 16384, &NO_UNIFORMITY, host.module.values.len());
    run_with_config(&mut host, &ctx, lower_cfg, None).unwrap();
    host.verify().unwrap();
    host
}

fn has_ftz(host: &HostModule) -> bool {
    host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::Ftz32 { .. })))
}

fn has_op(host: &HostModule, pred: impl Fn(&Op) -> bool) -> bool {
    host.module.values.iter().any(|v| pred(&v.op))
}

fn flush_mode(precision: Precision) -> FpMode {
    let mut m = fp_mode(precision);
    m.flush_input = true;
    m.flush_output = true;
    m
}

#[test]
fn stored_arithmetic_keeps_required_ftz32_across_entry_modes() {
    let m = flush_mode(Precision::Single);
    let mut m_clamp = m;
    m_clamp.clamp = true;

    let mut b = base_build();
    let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let z = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
    let p0 = b.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(3)));
    let p1 = b.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(4)));
    let u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(5)));

    let r_add = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m_clamp));
    let r_sub = b.value(0, Ty::F32, Op::Fp(FpOp::Sub, Args::new(&[x, y]), m));
    let r_mul = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, y]), m));
    let r_fma = b.value(0, Ty::F32, Op::Fp(FpOp::Fma, Args::new(&[x, y, z]), m));
    let r_mad = b.value(0, Ty::F32, Op::Fp(FpOp::Mad, Args::new(&[x, y, z]), m));
    let r_min = b.value(0, Ty::F32, Op::Fp(FpOp::Min, Args::new(&[x, y]), m));
    let r_max = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[x, y]), m));
    let r_min3 = b.value(0, Ty::F32, Op::Fp(FpOp::Min3, Args::new(&[x, y, z]), m));
    let r_max3 = b.value(0, Ty::F32, Op::Fp(FpOp::Max3, Args::new(&[x, y, z]), m));
    let r_med3 = b.value(0, Ty::F32, Op::Fp(FpOp::Med3, Args::new(&[x, y, z]), m));
    let r_exp2 = b.value(0, Ty::F32, Op::Fp(FpOp::Exp2, Args::new(&[x]), m));
    let r_dot2 = b.value(0, Ty::F32, Op::Fp(FpOp::Dot2 { flush_half: false }, Args::new(&[p0, p1, z]), m));
    let sel_f32 = MixSel { src: [MixSrc::F32, MixSrc::Lo16, MixSrc::F32], dst: MixDst::F32, flush_half: false };
    let r_mix = b.value(0, Ty::F32, Op::Fp(FpOp::FmaMix(sel_f32), Args::new(&[x, u, z]), m));
    let r_f2h = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[x]), m));
    let r_f2f = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[x]), m));

    for v in [r_add, r_sub, r_mul, r_fma, r_mad, r_min, r_max, r_min3, r_max3, r_med3, r_exp2, r_dot2, r_mix, r_f2f] {
        sink_f32(&mut b, v);
    }
    sink_f16(&mut b, r_f2h);

    let host_unconst = run_lower(b, nv_cfg(EntryFp32Mode::Unconstrained, true));
    assert!(has_ftz(&host_unconst), "Unconstrained + NvObs must flush stored FP arithmetic");
    assert!(has_op(&host_unconst, |op| matches!(op, Op::Host(HostOp::Clamp01 { flush_subnorm: false, .. }))));

    for (label, lower_cfg) in [
        ("Unconstrained + Exact", exact_cfg(EntryFp32Mode::Unconstrained, false)),
        ("Preserve + NvObs", nv_cfg(EntryFp32Mode::Preserve, false)),
    ] {
        let mut b2 = base_build();
        let a = b2.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let c = b2.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let r = b2.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[a, c]), m));
        sink_f32(&mut b2, r);
        let host = run_lower(b2, lower_cfg);
        assert!(has_ftz(&host), "{label} must keep explicit FTZ32 on Add");
    }
}

#[test]
fn unconstrained_nv_keeps_ftz32_on_sensitive_ops_and_sinks() {
    let cfg_u = nv_cfg(EntryFp32Mode::Unconstrained, true);
    let mut m_in = fp_mode(Precision::Single);
    m_in.flush_input = true;

    for fop in [FpOp::FrexpMant, FpOp::Rsq, FpOp::Log2, FpOp::Sqrt] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let r = b.value(0, Ty::F32, Op::Fp(fop, Args::new(&[x]), m_in));
        sink_f32(&mut b, r);
        assert!(has_ftz(&run_lower(b, cfg_u)), "{fop:?} must keep input FTZ32 under Unconstrained + NvObs");
    }
    let rounding = [FpOp::Floor, FpOp::Ceil, FpOp::Trunc, FpOp::RoundEven];
    let dropped = [FpOp::Rcp, FpOp::RcpIflag, FpOp::Fract, FpOp::Sin, FpOp::Cos];
    for fop in rounding.into_iter().chain(dropped) {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let r = b.value(0, Ty::F32, Op::Fp(fop, Args::new(&[x]), m_in));
        sink_f32(&mut b, r);
        let host = run_lower(b, cfg_u);
        assert!(!has_ftz(&host), "{fop:?} elides input FTZ32 under Unconstrained + NvObs");
    }

    // FrexpExp, Ldexp and Cube* keep it; Cmp drops it.
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let r = b.value(0, Ty::U32, Op::Fp(FpOp::FrexpExp, Args::new(&[x]), m_in));
        sink_u32(&mut b, r);
        assert!(has_ftz(&run_lower(b, cfg_u)), "FrexpExp must keep input FTZ32");
    }
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let e = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::Ldexp, Args::new(&[x, e]), m_in));
        sink_f32(&mut b, r);
        assert!(has_ftz(&run_lower(b, cfg_u)), "Ldexp must keep input FTZ32");
    }
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let r = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), Args::new(&[x, y]), m_in));
        sink_bool(&mut b, r);
        assert!(!has_ftz(&run_lower(b, cfg_u)), "Cmp of two runtime values drops input FTZ32");
    }
    for fop in [FpOp::CubeId, FpOp::CubeSc, FpOp::CubeTc, FpOp::CubeMa] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let z = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
        let r = b.value(0, Ty::F32, Op::Fp(fop, Args::new(&[x, y, z]), m_in));
        sink_f32(&mut b, r);
        assert!(has_ftz(&run_lower(b, cfg_u)), "{fop:?} must keep input FTZ32");
    }

    // Sensitive CvtOps: ToInt(Floor), F32->F64, F64->F32 (flush_output), Pack*
    // (Trunc & Nearest map ±subnormal to 0 identically and elide Ftz32.)
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let r = b.value(0, Ty::U32, Op::Cvt(CvtOp::ToInt { signed: true, round: IntRound::Floor }, Args::new(&[x]), m_in));
        sink_u32(&mut b, r);
        assert!(has_ftz(&run_lower(b, cfg_u)), "ToInt(Floor) must keep input FTZ32");
    }
    for round in [IntRound::Trunc, IntRound::Nearest] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let r = b.value(0, Ty::U32, Op::Cvt(CvtOp::ToInt { signed: true, round }, Args::new(&[x]), m_in));
        sink_u32(&mut b, r);
        assert!(!has_ftz(&run_lower(b, cfg_u)), "ToInt({round:?}) elides unnecessary input FTZ32");
    }
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let r = b.value(0, Ty::F64, Op::Cvt(CvtOp::Float, Args::new(&[x]), m_in));
        let lo = b.value(0, Ty::U32, Op::Extract { value: r, index: 0 });
        sink_u32(&mut b, lo);
        assert!(has_ftz(&run_lower_allow_f64(b, cfg_u)), "F32->F64 must keep input FTZ32");
    }
    {
        let mut b = base_build();
        let d = b.value(0, Ty::F64, Op::Input(Input::UserSgpr(0)));
        let mut m_out = fp_mode(Precision::Single);
        m_out.flush_output = true;
        let r = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[d]), m_out));
        sink_f32(&mut b, r);
        assert!(has_ftz(&run_lower_allow_f64(b, cfg_u)), "F64->F32 must keep explicit output FTZ32");
    }
    for (name, cop, out_ty) in [
        ("PackRtz", CvtOp::PackRtz, Ty::F16X2),
        ("PackNorm", CvtOp::PackNorm { signed: false }, Ty::U32),
        ("PackInt", CvtOp::PackInt { signed: true }, Ty::U32),
        ("PackU8", CvtOp::PackU8, Ty::U32),
    ] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let r = b.value(0, out_ty, Op::Cvt(cop, Args::new(&[x, y]), m_in));
        if out_ty == Ty::F16X2 {
            sink_f16x2(&mut b, r);
        } else {
            sink_u32(&mut b, r);
        }
        assert!(has_ftz(&run_lower(b, cfg_u)), "{name} must keep input FTZ32");
    }

    // Scalar Add elides post32 output FTZ32 under Unconstrained + NvObs.
    let mut m_out = fp_mode(Precision::Single);
    m_out.flush_output = true;
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let s = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m_out));
        let u = b.value(0, Ty::U32, Op::Bitcast(s));
        let mask = b.value(0, Ty::U32, Op::Bits(0x00ff_ffff));
        let obs = b.value(0, Ty::U32, Op::Int(IntOp::And, Args::new(&[u, mask])));
        sink_u32(&mut b, obs);
        assert!(!has_ftz(&run_lower(b, cfg_u)), "scalar Add elides output FTZ32 under Unconstrained+NvObs");
    }
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let s = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m_out));
        let k = b.value(0, Ty::U32, Op::Bits(0x090));
        let cls = b.value(0, Ty::BOOL, Op::Fp(FpOp::Class, Args::new(&[s, k]), fp_mode(Precision::Single)));
        sink_bool(&mut b, cls);
        assert!(!has_ftz(&run_lower(b, cfg_u)), "scalar Add->Class elides output FTZ32 under Unconstrained+NvObs");
    }
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let s = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m_out));
        let z = b.value(0, Ty::F32, Op::Bits(0));
        let cmp = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[s, z]), fp_mode(Precision::Single)));
        sink_bool(&mut b, cmp);
        assert!(!has_ftz(&run_lower(b, cfg_u)), "scalar Add->Cmp elides output FTZ32 under Unconstrained+NvObs");
    }
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let s = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m_out));
        let u = b.value(0, Ty::U32, Op::Bitcast(s));
        let sign = b.value(0, Ty::U32, Op::Bits(0x8000_0000));
        let neg = b.value(0, Ty::U32, Op::Int(IntOp::Xor, Args::new(&[u, sign])));
        sink_u32(&mut b, neg);
        assert!(!has_ftz(&run_lower(b, cfg_u)), "scalar Add->Xor elides output FTZ32 under Unconstrained+NvObs");
    }

    // Preserve + NvObs fuses legacy factor FTZ into Cmp(Nlt) with addend Ftz32; Unconstrained + NvObs fuses factor FTZ for Inf-producing partners.
    let cfg_p = nv_cfg(EntryFp32Mode::Preserve, true);
    let mut m_leg = fp_mode(Precision::Single);
    m_leg.legacy = true;
    m_leg.flush_input = true;
    for inf_op in [FpOp::Log2, FpOp::Rcp] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let z = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
        let inf_src = b.value(0, Ty::F32, Op::Fp(inf_op, Args::new(&[y]), fp_mode(Precision::Single)));
        let p = b.value(0, Ty::F32, Op::Fp(FpOp::Mad, Args::new(&[x, inf_src, z]), m_leg));
        sink_f32(&mut b, p);
        let host = run_lower(b, cfg_p);
        assert!(has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == z)));
        assert!(!has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == x)));
        assert!(has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Nlt), _, _))));
        let mut inputs = FxMap::default();
        inputs.insert(x, 1);
        if inf_op == FpOp::Rcp {
            inputs.insert(y, 0);
        } else {
            inputs.insert(inf_src, u64::from(f32::NEG_INFINITY.to_bits()));
        }
        inputs.insert(z, u64::from(3.0f32.to_bits()));
        assert_eq!(eval_block(&host, &inputs, p) as u32, 3.0f32.to_bits());
    }
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let inf_src = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[y]), fp_mode(Precision::Single)));
        let p = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, inf_src]), m_leg));
        sink_f32(&mut b, p);
        let host = run_lower(b, cfg_u);
        assert!(!has_ftz(&host), "Unconstrained + NvObs LegacyMul(x, Rcp(y)) fuses factor FTZ into Cmp(Nlt)");
        assert!(has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Nlt), _, _))));
        let mut inputs = FxMap::default();
        inputs.insert(x, 0);
        inputs.insert(y, 0);
        assert_eq!(eval_block(&host, &inputs, p) as u32, 0);
        inputs.insert(x, 1);
        assert_eq!(eval_block(&host, &inputs, p) as u32, 0);
    }
}

#[test]
fn flush_facts_eliminates_ftz32_at_sensitive_sites_for_proven_non_subnormals() {
    let cfg_u = nv_cfg(EntryFp32Mode::Unconstrained, true);
    let mut m_cmp = fp_mode(Precision::Single);
    m_cmp.flush_input = true;

    let cases: [(&str, fn(&mut Build) -> ValueId); 8] = [
        ("Sqrt", |b| {
            let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
            b.value(0, Ty::F32, Op::Fp(FpOp::Sqrt, Args::new(&[x]), fp_mode(Precision::Single)))
        }),
        ("Rsq", |b| {
            let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
            b.value(0, Ty::F32, Op::Fp(FpOp::Rsq, Args::new(&[x]), fp_mode(Precision::Single)))
        }),
        ("Log2", |b| {
            let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
            b.value(0, Ty::F32, Op::Fp(FpOp::Log2, Args::new(&[x]), fp_mode(Precision::Single)))
        }),
        ("CubeId", |b| {
            let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
            let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
            let z = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
            b.value(0, Ty::F32, Op::Fp(FpOp::CubeId, Args::new(&[x, y, z]), fp_mode(Precision::Single)))
        }),
        ("Cos", |b| {
            let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
            b.value(0, Ty::F32, Op::Fp(FpOp::Cos, Args::new(&[x]), fp_mode(Precision::Single)))
        }),
        ("Rcp(B60)", |b| {
            let u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
            let b32 = b.value(0, Ty::F32, Op::Cvt(CvtOp::FromInt { signed: false }, Args::new(&[u]), fp_mode(Precision::Single)));
            b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[b32]), fp_mode(Precision::Single)))
        }),
        ("NONZERO", |b| {
            let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
            let eps = b.value(0, Ty::F32, Op::Bits(u64::from(1.0e-4f32.to_bits())));
            let mut cm = fp_mode(Precision::Single);
            cm.clamp = true;
            let c = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, x]), cm));
            b.value(0, Ty::F32, Op::Fp(FpOp::Mad, Args::new(&[c, c, eps]), fp_mode(Precision::Single)))
        }),
        ("UNORM load extract", |b| {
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
        }),
    ];

    for (name, make_val) in cases {
        let mut b = base_build();
        let v = make_val(&mut b);
        let zero = b.value(0, Ty::F32, Op::Bits(0));
        let cmp = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[v, zero]), m_cmp));
        sink_bool(&mut b, cmp);
        let host = run_lower(b, cfg_u);
        assert!(!has_ftz(&host), "{name} should be known non-subnormal and avoid FTZ32 at Cmp");
    }
}

#[test]
fn lever_4b_legacy_mul_mad_and_legacy_fma_semantic_eval() {
    let lower_cfg = nv_cfg(EntryFp32Mode::Unconstrained, true);
    let mut leg = fp_mode(Precision::Single);
    leg.legacy = true;

    let eval_legacy = |fop: FpOp, a_bits: u32, b_bits: u32, c_bits: u32| -> u32 {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let z = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
        let a = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[x]), fp_mode(Precision::Single)));
        let c = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[y]), fp_mode(Precision::Single)));
        let args = if fop == FpOp::Mul { Args::new(&[a, c]) } else { Args::new(&[a, c, z]) };
        let r = b.value(0, Ty::F32, Op::Fp(fop, args, leg));
        sink_f32(&mut b, r);
        let host = run_lower(b, lower_cfg);
        assert!(has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Eq), _, _))));
        assert!(!has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Lg), _, _))));
        let mut inputs = FxMap::default();
        inputs.insert(a, u64::from(a_bits));
        inputs.insert(c, u64::from(b_bits));
        inputs.insert(z, u64::from(c_bits));
        eval_block(&host, &inputs, r) as u32
    };

    let eval_lever_4b = |fop: FpOp, a_bits: u32, b_bits: u32, c_bits: u32| -> u32 {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let z = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
        let ninf_k = b.value(0, Ty::F32, Op::Bits(u64::from(f32::NEG_INFINITY.to_bits())));
        let a = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[x, ninf_k]), fp_mode(Precision::Single)));
        let c = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[y, ninf_k]), fp_mode(Precision::Single)));
        let args = if fop == FpOp::Mul { Args::new(&[a, c]) } else { Args::new(&[a, c, z]) };
        let r = b.value(0, Ty::F32, Op::Fp(fop, args, leg));
        let zero = b.value(0, Ty::F32, Op::Bits(0));
        let sign_insensitive =
            b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Neq), Args::new(&[r, zero]), fp_mode(Precision::Single)));
        sink_bool(&mut b, sign_insensitive);
        let host = run_lower(b, lower_cfg);
        assert!(has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Lg), _, _))));
        assert!(!has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Eq), _, _))));
        let mut inputs = FxMap::default();
        inputs.insert(x, u64::from(a_bits));
        inputs.insert(y, u64::from(b_bits));
        inputs.insert(z, u64::from(c_bits));
        eval_block(&host, &inputs, r) as u32
    };

    let inf = f32::INFINITY.to_bits();
    let ninf = f32::NEG_INFINITY.to_bits();
    let nan = 0x7fc0_0001u32;
    let pz = 0x0000_0000u32;
    let nz = 0x8000_0000u32;

    // Regression (022926508d7aa8ba 0x026c): unproven legacy Mul/Mad preserves NaN * non_zero = NaN.
    assert!(f32::from_bits(eval_legacy(FpOp::Mul, nan, 2.0f32.to_bits(), 0)).is_nan());
    assert!(f32::from_bits(eval_legacy(FpOp::Mul, 2.0f32.to_bits(), nan, 0)).is_nan());
    assert_eq!(eval_legacy(FpOp::Mul, nan, pz, 0), pz);
    assert_eq!(eval_legacy(FpOp::Mul, pz, nan, 0), pz);
    assert_eq!(eval_legacy(FpOp::Mul, pz, inf, 0), pz);
    assert_eq!(eval_legacy(FpOp::Mul, inf, pz, 0), pz);
    assert_eq!(eval_legacy(FpOp::Mul, nz, 3.0f32.to_bits(), 0), pz);
    assert_eq!(eval_legacy(FpOp::Mul, (-2.0f32).to_bits(), 3.0f32.to_bits(), 0), (-6.0f32).to_bits());
    assert_eq!(eval_legacy(FpOp::Mul, ninf, 2.0f32.to_bits(), 0), ninf);

    assert!(f32::from_bits(eval_legacy(FpOp::Mad, nan, 2.0f32.to_bits(), 4.0f32.to_bits())).is_nan());
    assert_eq!(eval_legacy(FpOp::Mad, pz, inf, 5.0f32.to_bits()), 5.0f32.to_bits());
    assert_eq!(eval_legacy(FpOp::Mad, nz, 3.0f32.to_bits(), nz), pz);
    assert_eq!(eval_legacy(FpOp::Mad, (-2.0f32).to_bits(), 3.0f32.to_bits(), 1.0f32.to_bits()), (-5.0f32).to_bits());

    // Proven NOT_NAN factors fire Lever 4b and preserve all non-NaN legacy semantics.
    assert_eq!(eval_lever_4b(FpOp::Mul, pz, inf, 0), pz);
    assert_eq!(eval_lever_4b(FpOp::Mul, inf, pz, 0), pz);
    assert_eq!(eval_lever_4b(FpOp::Mul, nz, 3.0f32.to_bits(), 0), pz);
    assert_eq!(eval_lever_4b(FpOp::Mul, (-2.0f32).to_bits(), 3.0f32.to_bits(), 0), (-6.0f32).to_bits());
    assert_eq!(eval_lever_4b(FpOp::Mul, ninf, 2.0f32.to_bits(), 0), ninf);
    assert_eq!(eval_lever_4b(FpOp::Mad, pz, inf, 5.0f32.to_bits()), 5.0f32.to_bits());
    assert_eq!(eval_lever_4b(FpOp::Mad, nz, 3.0f32.to_bits(), nz), pz);
    assert_eq!(eval_lever_4b(FpOp::Mad, (-2.0f32).to_bits(), 3.0f32.to_bits(), 1.0f32.to_bits()), (-5.0f32).to_bits());

    // Single-factor FINITE narrowing with zero_sign_unobserved uses 1 Cmp(Eq) and preserves NaN.
    {
        let mut b = base_build();
        let u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let fin = b.value(0, Ty::F32, Op::Cvt(CvtOp::FromInt { signed: true }, Args::new(&[u]), fp_mode(Precision::Single)));
        let y_inf = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[y]), fp_mode(Precision::Single)));
        let prod = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[fin, y_inf]), leg));
        let one = b.value(0, Ty::F32, Op::Bits(u64::from(1.0f32.to_bits())));
        let out = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[prod, one]), fp_mode(Precision::Single)));
        sink_f32(&mut b, out);
        let host = run_lower(b, lower_cfg);
        assert_eq!(host.module.values.iter().filter(|v| matches!(v.op, Op::Fp(FpOp::Cmp(CmpOp::Eq), _, _))).count(), 1);
        assert!(!has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Lg), _, _))));
        let eval_one = |u_val: u32, y_bits: u32| -> u32 {
            let mut inputs = FxMap::default();
            inputs.insert(u, u64::from(u_val));
            inputs.insert(y_inf, u64::from(y_bits));
            eval_block(&host, &inputs, out) as u32
        };
        assert!(f32::from_bits(eval_one(2, nan)).is_nan());
        assert_eq!(eval_one(0, inf), 1.0f32.to_bits());
        assert_eq!(eval_one(0, nan), 1.0f32.to_bits());
        assert_eq!(eval_one((-2i32) as u32, 3.0f32.to_bits()), (-5.0f32).to_bits());
    }

    // LegacyFma keeps Cmp(Eq) path: (-FLT_MIN)*FLT_MIN + (-0.0) underflows to -0.0 (bit 0x8000_0000).
    let flt_min = f32::MIN_POSITIVE.to_bits();
    let neg_flt_min = (-f32::MIN_POSITIVE).to_bits();
    assert_eq!(eval_legacy(FpOp::Fma, neg_flt_min, flt_min, nz), nz);
    assert_eq!(eval_legacy(FpOp::Fma, pz, inf, nz), pz);
    assert_eq!(eval_legacy(FpOp::Fma, 2.0f32.to_bits(), 3.0f32.to_bits(), 1.0f32.to_bits()), 7.0f32.to_bits());
}

#[test]
fn legacy_mul_preserves_observed_negative_zero_after_underflow() {
    let mut b = base_build();
    let mode = fp_mode(Precision::Single);
    let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let neg_inf = b.value(0, Ty::F32, Op::Bits(u64::from(f32::NEG_INFINITY.to_bits())));
    let a = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[x, neg_inf]), mode));
    let c = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[y, neg_inf]), mode));
    let prod =
        b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[a, c]), FpMode { legacy: true, ..mode }));
    sink_f32(&mut b, prod);

    let host = run_lower(b, nv_cfg(EntryFp32Mode::Unconstrained, true));
    let mut inputs = FxMap::default();
    inputs.insert(x, u64::from((-f32::MIN_POSITIVE).to_bits()));
    inputs.insert(y, u64::from(f32::MIN_POSITIVE.to_bits()));
    assert_eq!(eval_block(&host, &inputs, prod), u64::from((-0.0f32).to_bits()));
}

#[test]
fn multiply_flushes_finite_subnormal_inputs_before_they_can_normalize() {
    // Exact (Unconstrained + Preserve) and NvObs (Preserve) flush scalar Mul/Mad/Fma subnormal inputs.
    for (label, cfg) in [
        ("Exact+Unconstrained", exact_cfg(EntryFp32Mode::Unconstrained, false)),
        ("Exact+Preserve", exact_cfg(EntryFp32Mode::Preserve, false)),
        ("NvObs+Preserve", nv_cfg(EntryFp32Mode::Preserve, true)),
    ] {
        for legacy in [true, false] {
            for fop in [FpOp::Mul, FpOp::Mad, FpOp::Fma] {
                let mut b = base_build();
                let tiny = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
                let large = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
                let args = if fop == FpOp::Mul { Args::new(&[tiny, large]) } else { Args::new(&[tiny, large, tiny]) };
                let mode = FpMode { legacy, flush_input: true, ..fp_mode(Precision::Single) };
                let prod = b.value(0, Ty::F32, Op::Fp(fop, args, mode));
                sink_f32(&mut b, prod);
                let host = run_lower(b, cfg);
                if cfg.contract == FloatContract::Exact {
                    assert!(
                        has_ftz(&host)
                            || has_op(&host, |op| matches!(op, Op::Host(HostOp::FpHelper { .. }))),
                        "{label} {fop:?} legacy={legacy} must keep exact input FTZ32"
                    );
                } else {
                    let mut inputs = FxMap::default();
                    inputs.insert(tiny, 1);
                    inputs.insert(large, 0x7f00_0000);
                    assert_eq!(eval_block(&host, &inputs, prod), 0, "{label} {fop:?} legacy={legacy}");
                }
            }
        }
    }
    // W22 owner waiver: Unconstrained + NvObs elides SW input-FTZ32 on scalar Mul/Mad/Fma,
    // while keeping mixed-precision FmaMix and Dot2 input-FTZ32 intact.
    let cfg_u = nv_cfg(EntryFp32Mode::Unconstrained, true);
    for legacy in [true, false] {
        for fop in [FpOp::Mul, FpOp::Mad, FpOp::Fma] {
            let mut b = base_build();
            let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
            let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
            let z = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
            let args = if fop == FpOp::Mul { Args::new(&[x, y]) } else { Args::new(&[x, y, z]) };
            let mode = FpMode { legacy, flush_input: true, ..fp_mode(Precision::Single) };
            let prod = b.value(0, Ty::F32, Op::Fp(fop, args, mode));
            sink_f32(&mut b, prod);
            let host = run_lower(b, cfg_u);
            assert!(!has_ftz(&host), "Unconstrained+NvObs scalar {fop:?} legacy={legacy} must elide input FTZ32");
        }
    }
    // Mixed-precision FmaMix and Dot2 keep input FTZ32 under Unconstrained + NvObs.
    let m_in = FpMode { flush_input: true, ..fp_mode(Precision::Single) };
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let z = b.value(0, Ty::F32, Op::Bits(0));
        let sel = MixSel { src: [MixSrc::F32, MixSrc::F32, MixSrc::F32], dst: MixDst::F32, flush_half: false };
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::FmaMix(sel), Args::new(&[x, y, z]), m_in));
        sink_f32(&mut b, r);
        let host = run_lower(b, cfg_u);
        assert!(has_ftz(&host), "FmaMix must keep F32 input FTZ32 under Unconstrained + NvObs");
        let mut inputs = FxMap::default();
        inputs.insert(x, 1);
        inputs.insert(y, 0x7f00_0000);
        assert_eq!(eval_block(&host, &inputs, r), 0);
    }
    {
        let mut b = base_build();
        let p0 = b.value(0, Ty::F16X2, Op::Bits(0));
        let p1 = b.value(0, Ty::F16X2, Op::Bits(0));
        let acc = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::Dot2 { flush_half: false }, Args::new(&[p0, p1, acc]), m_in));
        sink_f32(&mut b, r);
        let host = run_lower(b, cfg_u);
        assert!(has_ftz(&host), "Dot2 must keep F32 accumulator input FTZ32 under Unconstrained + NvObs");
        let mut inputs = FxMap::default();
        inputs.insert(acc, 1);
        assert_eq!(eval_block(&host, &inputs, r), 0);
    }
}

#[test]
fn legacy_zero_test_flushes_subnormal_against_unknown_partner_with_hardware_ftz() {
    let mut b = base_build();
    let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let y_inf = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[y]), fp_mode(Precision::Single)));
    let mode = FpMode { legacy: true, flush_input: true, ..fp_mode(Precision::Single) };
    let prod = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, y_inf]), mode));
    sink_f32(&mut b, prod);

    let host = run_lower(b, nv_cfg(EntryFp32Mode::FlushToZero, true));
    let mut inputs = FxMap::default();
    inputs.insert(x, 1);
    inputs.insert(y, 0);
    assert_eq!(eval_block(&host, &inputs, prod), 0);
}

#[test]
fn omod_flushes_both_subnormal_signs_before_upscaling() {
    for scale in [Scale::Two, Scale::Four] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let zero = b.value(0, Ty::F32, Op::Bits(0));
        let mode = FpMode { scale, flush_output: true, ..fp_mode(Precision::Single) };
        let scaled = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, zero]), mode));
        let as_half = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[scaled]), fp_mode(Precision::Half)));
        sink_f16(&mut b, as_half);
        let host = run_lower(b, nv_cfg(EntryFp32Mode::Preserve, true));

        for bits in [0x0060_0000, 0x8060_0000] {
            let mut inputs = FxMap::default();
            inputs.insert(x, bits);
            assert_eq!(eval_block(&host, &inputs, scaled), 0, "{scale:?}, input {bits:#010x}");
        }
    }
}

#[test]
fn anti_fold_aware_native_h2f_fma_mix_and_dot2() {
    let lower_cfg = nv_cfg(EntryFp32Mode::Unconstrained, true);
    let q_in = 1.0001f32.to_bits();

    // H2F: Input uses native CvtOp::Float; F32->F16->F32 round-trip uses HalfBitsToF32 and quantizes 1.0001 -> 1.0.
    {
        let mut b = base_build();
        let h = b.value(0, Ty::F16, Op::Input(Input::UserSgpr(0)));
        let r = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[h]), fp_mode(Precision::Single)));
        sink_f32(&mut b, r);
        let host = run_lower(b, lower_cfg);
        assert!(has_op(&host, |op| matches!(op, Op::Cvt(CvtOp::Float, _, _))));
        assert!(!has_op(&host, |op| matches!(op, Op::Host(HostOp::FpHelper { kind: FpHelperKind::HalfBitsToF32, .. }))));
        let mut inputs = FxMap::default();
        inputs.insert(h, 0x3e00);
        assert_eq!(eval_block(&host, &inputs, r) as u32, f16_to_f32_bits(0x3e00));
    }
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let h = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[x]), fp_mode(Precision::Half)));
        let r = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[h]), fp_mode(Precision::Single)));
        sink_f32(&mut b, r);
        let host = run_lower(b, lower_cfg);
        assert!(has_op(&host, |op| matches!(op, Op::Host(HostOp::FpHelper { kind: FpHelperKind::HalfBitsToF32, .. }))));
        let mut inputs = FxMap::default();
        inputs.insert(x, u64::from(q_in));
        let got = eval_block(&host, &inputs, r) as u32;
        assert_eq!(got, 1.0f32.to_bits());
        assert_ne!(got, q_in);
    }

    // FmaMix: Input Lo16 uses native CvtOp::Float; F32->F16 round-trip uses emit_h2f_bits (CvtOp::FromInt).
    let sel = MixSel { src: [MixSrc::Lo16, MixSrc::F32, MixSrc::F32], dst: MixDst::F32, flush_half: false };
    {
        let mut b = base_build();
        let h = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let one = b.value(0, Ty::F32, Op::Bits(u64::from(1.0f32.to_bits())));
        let zero = b.value(0, Ty::F32, Op::Bits(0));
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::FmaMix(sel), Args::new(&[h, one, zero]), fp_mode(Precision::Single)));
        sink_f32(&mut b, r);
        let host = run_lower(b, lower_cfg);
        assert!(has_op(&host, |op| matches!(op, Op::Cvt(CvtOp::Float, _, _))));
        assert!(!has_op(&host, |op| matches!(op, Op::Cvt(CvtOp::FromInt { .. }, _, _))));
        let mut inputs = FxMap::default();
        inputs.insert(h, 0x3e00);
        assert_eq!(eval_block(&host, &inputs, r) as u32, 1.5f32.to_bits());
    }
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let h = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[x]), fp_mode(Precision::Half)));
        let hz = b.value(0, Ty::F16, Op::Bits(0));
        let pair = b.value(0, Ty::F16X2, Op::Compose(vec![h, hz]));
        let u = b.value(0, Ty::U32, Op::Bitcast(pair));
        let one = b.value(0, Ty::F32, Op::Bits(u64::from(1.0f32.to_bits())));
        let zero = b.value(0, Ty::F32, Op::Bits(0));
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::FmaMix(sel), Args::new(&[u, one, zero]), fp_mode(Precision::Single)));
        sink_f32(&mut b, r);
        let host = run_lower(b, lower_cfg);
        assert!(has_op(&host, |op| matches!(op, Op::Cvt(CvtOp::FromInt { signed: false }, _, _))));
        let mut inputs = FxMap::default();
        inputs.insert(x, u64::from(q_in));
        let got = eval_block(&host, &inputs, r) as u32;
        assert_eq!(got, 1.0f32.to_bits());
        assert_ne!(got, q_in);
    }

    // Dot2: Input F16X2 uses native CvtOp::Float; F32->F16 round-trip / PackRtz uses emit_h2f_bits.
    {
        let mut b = base_build();
        let p0 = b.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(0)));
        let p1 = b.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(1)));
        let acc = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::Dot2 { flush_half: false }, Args::new(&[p0, p1, acc]), fp_mode(Precision::Single)));
        sink_f32(&mut b, r);
        let host = run_lower(b, lower_cfg);
        assert!(has_op(&host, |op| matches!(op, Op::Cvt(CvtOp::Float, _, _))));
        assert!(!has_op(&host, |op| matches!(op, Op::Cvt(CvtOp::FromInt { .. }, _, _))));
        let mut inputs = FxMap::default();
        inputs.insert(p0, 0x4000_3e00);
        inputs.insert(p1, 0x3c00_4000);
        inputs.insert(acc, u64::from(1.0f32.to_bits()));
        assert_eq!(eval_block(&host, &inputs, r) as u32, 6.0f32.to_bits());
    }
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let h = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[x]), fp_mode(Precision::Half)));
        let hz = b.value(0, Ty::F16, Op::Bits(0));
        let p0 = b.value(0, Ty::F16X2, Op::Compose(vec![h, hz]));
        let one_pair = b.value(0, Ty::F16X2, Op::Bits(0x0000_3c00));
        let zero = b.value(0, Ty::F32, Op::Bits(0));
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::Dot2 { flush_half: false }, Args::new(&[p0, one_pair, zero]), fp_mode(Precision::Single)));
        sink_f32(&mut b, r);
        let host = run_lower(b, lower_cfg);
        assert!(has_op(&host, |op| matches!(op, Op::Cvt(CvtOp::FromInt { signed: false }, _, _))));
        let mut inputs = FxMap::default();
        inputs.insert(x, u64::from(q_in));
        let got = eval_block(&host, &inputs, r) as u32;
        assert_eq!(got, 1.0f32.to_bits());
        assert_ne!(got, q_in);
    }
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let p0 = b.value(0, Ty::F16X2, Op::Cvt(CvtOp::PackRtz, Args::new(&[x, y]), fp_mode(Precision::Half)));
        let p1 = b.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(2)));
        let acc = b.value(0, Ty::F32, Op::Bits(0));
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::Dot2 { flush_half: false }, Args::new(&[p0, p1, acc]), fp_mode(Precision::Single)));
        sink_f32(&mut b, r);
        let host = run_lower(b, lower_cfg);
        assert!(has_op(&host, |op| matches!(op, Op::Cvt(CvtOp::FromInt { signed: false }, _, _))));
    }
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
fn nv_observation_trig32_inline_semantic_eval_and_exact_keeps_helper() {
    let samples: [f32; 14] = [
        0.0,
        -0.0,
        0.125,
        -0.125,
        0.25,
        -0.25,
        0.5,
        -0.5,
        1.3,
        -2.7,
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

        let host_nv = run_lower(b, nv_cfg(EntryFp32Mode::Unconstrained, true));
        assert!(
            !has_op(&host_nv, |op| matches!(op, Op::Host(HostOp::FpHelper { kind: FpHelperKind::Trig32 { .. }, .. }))),
            "NvObs {fop:?} must emit zero Trig32 helpers"
        );
        for &val in &samples {
            let mut memo = FxMap::default();
            memo.insert(x, u64::from(val.to_bits()));
            let got = f32::from_bits(eval_block(&host_nv, &memo, r) as u32);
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

        let mut b_ex = base_build();
        let x_ex = b_ex.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let r_ex = b_ex.value(0, Ty::F32, Op::Fp(fop, Args::new(&[x_ex]), fp_mode(Precision::Single)));
        sink_f32(&mut b_ex, r_ex);
        let host_ex = run_lower(b_ex, exact_cfg(EntryFp32Mode::Unconstrained, false));
        assert!(
            has_op(&host_ex, |op| matches!(
                op,
                Op::Host(HostOp::FpHelper { kind: FpHelperKind::Trig32 { cos: c }, .. }) if *c == cos
            )),
            "Exact {fop:?} must keep Trig32 helper"
        );
    }
}

#[test]
fn w22_cmp_ftz_threshold_and_bit_sign_mod_semantics() {
    let mut m_in = fp_mode(Precision::Single);
    m_in.flush_input = true;
    let cfg_u = nv_cfg(EntryFp32Mode::Unconstrained, false);
    let samples: [u32; 10] = [
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // +min_subnorm
        0x8000_0001, // -min_subnorm
        0x007f_ffff, // +max_subnorm
        0x807f_ffff, // -max_subnorm
        0x0080_0000, // +FLT_MIN
        0x8080_0000, // -FLT_MIN
        0x7f80_0000, // +Inf
        0x7fc0_0001, // qNaN
    ];
    let ops = [
        CmpOp::Gt, CmpOp::Ge, CmpOp::Lt, CmpOp::Le, CmpOp::Ngt, CmpOp::Nge, CmpOp::Nlt, CmpOp::Nle,
        CmpOp::Eq, CmpOp::Nlg, CmpOp::Lg, CmpOp::Neq,
    ];
    let ref_cmp = |op: CmpOp, a: f32, b: f32| -> bool {
        let ord = !a.is_nan() && !b.is_nan();
        match op {
            CmpOp::Gt => a > b,
            CmpOp::Ge => a >= b,
            CmpOp::Lt => a < b,
            CmpOp::Le => a <= b,
            CmpOp::Ngt => !(a > b),
            CmpOp::Nge => !(a >= b),
            CmpOp::Nlt => !(a < b),
            CmpOp::Nle => !(a <= b),
            CmpOp::Eq => a == b,
            CmpOp::Nlg => !ord || a == b,
            CmpOp::Lg => ord && a != b,
            CmpOp::Neq => a != b,
            _ => unreachable!(),
        }
    };
    let ftz = |u: u32| -> f32 {
        if u & 0x7f80_0000 == 0 { f32::from_bits(u & 0x8000_0000) } else { f32::from_bits(u) }
    };
    for op in ops {
        for swap in [false, true] {
            let mut b = base_build();
            let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
            let z = b.value(0, Ty::F32, Op::Bits(0));
            let args = if swap { [z, x] } else { [x, z] };
            let r = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(op), Args::new(&args), m_in));
            sink_bool(&mut b, r);
            let host = run_lower(b, cfg_u);
            assert!(!has_ftz(&host), "Cmp({op:?}, swap={swap}) vs 0.0 must elide Ftz32");
            for &bits in &samples {
                let mut inputs = FxMap::default();
                inputs.insert(x, u64::from(bits));
                let got = eval_block(&host, &inputs, r) != 0;
                let fx = ftz(bits);
                let want = if swap { ref_cmp(op, 0.0, fx) } else { ref_cmp(op, fx, 0.0) };
                assert_eq!(got, want, "Cmp({op:?}, swap={swap}) bits={bits:#010x}");
            }
        }
    }
    // Normal constant compare elides Ftz32 completely.
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let one = b.value(0, Ty::F32, Op::Bits(u64::from(1.0f32.to_bits())));
        let r = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), Args::new(&[x, one]), m_in));
        sink_bool(&mut b, r);
        assert!(!has_ftz(&run_lower(b, cfg_u)), "Cmp vs normal const 1.0 must elide Ftz32");
    }
    // Standalone Bitcast(And(Bitcast(f), 0x7fff_ffff)) lowers to FpSignMod under NvObservation.
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let u = b.value(0, Ty::U32, Op::Bitcast(x));
        let mask = b.value(0, Ty::U32, Op::Bits(0x7fff_ffff));
        let masked = b.value(0, Ty::U32, Op::Int(IntOp::And, Args::new(&[u, mask])));
        let abs_f = b.value(0, Ty::F32, Op::Bitcast(masked));
        sink_f32(&mut b, abs_f);
        let host = run_lower(b, cfg_u);
        assert!(has_op(&host, |op| matches!(op, Op::Host(HostOp::FpSignMod { abs: true, neg: false, .. }))));
        let mut inputs = FxMap::default();
        inputs.insert(x, u64::from((-3.25f32).to_bits()));
        assert_eq!(eval_block(&host, &inputs, abs_f) as u32, 3.25f32.to_bits());
    }
    // ULP spacing theorem: Add(x, -1.0) is known non-subnormal; Rsq(x*x) uses 2-op pos_zero nonneg Ftz32.
    {
        let cfg_p = nv_cfg(EntryFp32Mode::Preserve, false);
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let neg1 = b.value(0, Ty::F32, Op::Bits(u64::from((-1.0f32).to_bits())));
        let sum = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, neg1]), fp_mode(Precision::Single)));
        let cmp = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), Args::new(&[sum, y]), m_in));
        sink_bool(&mut b, cmp);
        assert!(!has_op(&run_lower(b, cfg_p), |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == sum)));

        let mut b2 = base_build();
        let v = b2.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let z = b2.value(0, Ty::F32, Op::Bits(0));
        let u = b2.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[v, z]), fp_mode(Precision::Single)));
        let sq = b2.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[u, u]), fp_mode(Precision::Single)));
        let r = b2.value(0, Ty::F32, Op::Fp(FpOp::Rsq, Args::new(&[sq]), m_in));
        sink_f32(&mut b2, r);
        assert!(has_op(&run_lower(b2, cfg_p), |op| matches!(
            op,
            Op::Host(HostOp::Ftz32 { value, pos_zero: true, nonneg: true, .. }) if *value == sq
        )));
    }
}

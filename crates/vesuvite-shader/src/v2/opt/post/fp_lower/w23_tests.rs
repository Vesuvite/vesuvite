use super::eval_tests::{base_build, eval_block, fp_mode, run_lower, sink_f32};
use super::*;
use crate::v2::certify::Execution;
use crate::v2::contracts::{RELEASED, WaveLowering, WaveModel, WavePlan};
use crate::v2::ir::{FpHelperKind, Input, MixDst, MixSel, MixSrc, SysValue, Width};
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::{Build, caps, lds_store, options};

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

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

fn flush_io() -> FpMode {
    let mut m = fp_mode(Precision::Single);
    m.flush_input = true;
    m.flush_output = true;
    m
}

#[test]
fn w23_unconstrained_nv_elides_post32_clamp_scale_rounding_and_zsu_selects() {
    let cfg_u = nv_cfg(EntryFp32Mode::Unconstrained);
    let m_io = flush_io();

    // Post32 output FTZ32 and Mad intermediate product FTZ32 are elided on scalar arithmetic and F32->F32 Cvt.
    {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let z = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
        for r in [
            b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m_io)),
            b.value(0, Ty::F32, Op::Fp(FpOp::Sub, Args::new(&[x, y]), m_io)),
            b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, y]), m_io)),
            b.value(0, Ty::F32, Op::Fp(FpOp::Mad, Args::new(&[x, y, z]), m_io)),
            b.value(0, Ty::F32, Op::Fp(FpOp::Fma, Args::new(&[x, y, z]), m_io)),
            b.value(0, Ty::F32, Op::Fp(FpOp::Exp2, Args::new(&[x]), m_io)),
            b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[x]), m_io)),
        ] {
            sink_f32(&mut b, r);
        }
        let host = run_lower(b, cfg_u);
        assert!(!has_ftz(&host), "Unconstrained + NvObs must elide post32 output FTZ32");
    }

    // Unobservable Clamp01 flush is elided when feeding a store, but absorbed when feeding a Min that keeps its input flush.
    {
        let mut m_clamp = m_io;
        m_clamp.clamp = true;

        let mut b_store = base_build();
        let x = b_store.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b_store.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let cl = b_store.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m_clamp));
        sink_f32(&mut b_store, cl);
        let host_store = run_lower(b_store, cfg_u);
        assert!(!has_ftz(&host_store));
        assert!(has_op(&host_store, |op| matches!(op, Op::Host(HostOp::Clamp01 { flush_subnorm: false, .. }))));

        let mut b_min = base_build();
        let x2 = b_min.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y2 = b_min.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let cl2 = b_min.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x2, y2]), m_clamp));
        let one = b_min.value(0, Ty::F32, Op::Bits(u64::from(1.0f32.to_bits())));
        let min = b_min.value(0, Ty::F32, Op::Fp(FpOp::Min, Args::new(&[cl2, one]), m_io));
        sink_f32(&mut b_min, min);
        let host_min = run_lower(b_min, cfg_u);
        assert!(!has_ftz(&host_min), "Clamp01 must absorb Min's input flush without standalone Ftz32");
        assert!(has_op(&host_min, |op| matches!(op, Op::Host(HostOp::Clamp01 { flush_subnorm: true, .. }))));
        let mut inputs = FxMap::default();
        inputs.insert(x2, 1);
        inputs.insert(y2, 0);
        assert_eq!(eval_block(&host_min, &inputs, min) as u32, 0);
    }

    // Scale::Two / Four / Half elides SW scale flush under Unconstrained + NvObs.
    for scale in [Scale::Two, Scale::Four, Scale::Half] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let mut ms = m_io;
        ms.scale = scale;
        let scaled = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), ms));
        sink_f32(&mut b, scaled);
        let host = run_lower(b, cfg_u);
        assert!(!has_ftz(&host), "{scale:?} must elide Ftz32 under Unconstrained + NvObs");
        assert!(!has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Nlt), _, _))));
    }

    // Floor, Ceil, Trunc, RoundEven elide input FTZ32 under Unconstrained + NvObs.
    for fop in [FpOp::Floor, FpOp::Ceil, FpOp::Trunc, FpOp::RoundEven] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let r = b.value(0, Ty::F32, Op::Fp(fop, Args::new(&[x]), m_io));
        sink_f32(&mut b, r);
        let host = run_lower(b, cfg_u);
        assert!(!has_ftz(&host), "{fop:?} must elide input FTZ32 under Unconstrained + NvObs");
    }

    // Min/Max/Min3/Max3/Med3 with zero_sign_unobserved elide input FTZ32 even when subnormal_observed.
    for fop in [FpOp::Min, FpOp::Max, FpOp::Min3, FpOp::Max3, FpOp::Med3] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let z = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
        let args = if matches!(fop, FpOp::Min | FpOp::Max) { Args::new(&[x, y]) } else { Args::new(&[x, y, z]) };
        let sel = b.value(0, Ty::F32, Op::Fp(fop, args, m_io));
        let k0 = b.value(0, Ty::F32, Op::Bits(0));
        let cmp = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[sel, k0]), fp_mode(Precision::Single)));
        sink_bool(&mut b, cmp);
        let host = run_lower(b, cfg_u);
        assert!(!has_ftz(&host), "{fop:?} with zsu must elide input FTZ32 under Unconstrained + NvObs");
    }

    // Finite-domain LegacyMul and LegacyMad emit zero factor FTZ32 and zero fused Cmp(Nlt).
    let mut m_leg = m_io;
    m_leg.legacy = true;
    for fop in [FpOp::Mul, FpOp::Mad] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let z = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
        let args = if fop == FpOp::Mul { Args::new(&[x, y]) } else { Args::new(&[x, y, z]) };
        let r = b.value(0, Ty::F32, Op::Fp(fop, args, m_leg));
        sink_f32(&mut b, r);
        let host = run_lower(b, cfg_u);
        assert!(!has_ftz(&host), "finite-domain Legacy {fop:?} must emit zero Ftz32");
        assert!(!has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Nlt), _, _))));
    }
}

#[test]
fn w23_unconstrained_nv_keeps_zsu_false_selects_fma_mix_dot2_f64_and_inf_legacy_mul() {
    let cfg_u = nv_cfg(EntryFp32Mode::Unconstrained);
    let m_io = flush_io();

    // Min/Max/Med3 feeding Rcp/Rsq (!zsu) keep input FTZ32 and leave which zero wins to the host.
    for consumer in [FpOp::Rcp, FpOp::Rsq] {
        for sel_op in [FpOp::Min, FpOp::Max, FpOp::Med3] {
            let mut b = base_build();
            let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
            let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
            let one = b.value(0, Ty::F32, Op::Bits(u64::from(1.0f32.to_bits())));
            let args = if sel_op == FpOp::Med3 { Args::new(&[x, y, one]) } else { Args::new(&[x, y]) };
            let sel = b.value(0, Ty::F32, Op::Fp(sel_op, args, m_io));
            let r = b.value(0, Ty::F32, Op::Fp(consumer, Args::new(&[sel]), m_io));
            sink_f32(&mut b, r);
            let host = run_lower(b, cfg_u);
            assert!(
                has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, pos_zero: false, .. }) if *value == x)),
                "{sel_op:?} -> {consumer:?} must keep signed input FTZ32"
            );
            assert_eq!(
                !has_op(&host, |op| matches!(op, Op::Int(IntOp::And | IntOp::Or, _))),
                RELEASED.exact_minmax,
                "{sel_op:?} -> {consumer:?} settles which zero wins only where the card's own form is switched off"
            );
            let mut inputs = FxMap::default();
            inputs.insert(x, 0x8000_0001);
            inputs.insert(y, 0x8000_0000);
            assert_eq!(eval_block(&host, &inputs, r) as u32, f32::NEG_INFINITY.to_bits());
        }
    }

    // FmaMix and Dot2 keep input and observed output FTZ32 intact under Unconstrained + NvObs.
    {
        let mut b = base_build();
        let a = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let x = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let c = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
        let sel = MixSel { src: [MixSrc::F32, MixSrc::F32, MixSrc::Lo16], dst: MixDst::F32, flush_half: false };
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::FmaMix(sel), Args::new(&[a, x, c]), m_io));
        sink_f32(&mut b, r);
        let host = run_lower(b, cfg_u);
        assert!(has_ftz(&host));
        let mut inputs = FxMap::default();
        inputs.insert(a, 0x0040_0000);
        inputs.insert(x, 0x7e80_0000);
        inputs.insert(c, 0);
        assert_eq!(eval_block(&host, &inputs, r) as u32, 0);
    }
    {
        let mut b = base_build();
        let p0 = b.value(0, Ty::F16X2, Op::Bits(0));
        let p1 = b.value(0, Ty::F16X2, Op::Bits(0));
        let acc = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let mut m_out = fp_mode(Precision::Single);
        m_out.flush_output = true;
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::Dot2 { flush_half: false }, Args::new(&[p0, p1, acc]), m_out));
        sink_f32(&mut b, r);
        let host = run_lower(b, cfg_u);
        assert!(has_ftz(&host), "Dot2 must keep observed output FTZ32 under Unconstrained + NvObs");
        let mut inputs = FxMap::default();
        inputs.insert(acc, 1);
        assert_eq!(eval_block(&host, &inputs, r) as u32, 0);
    }

    // F64 -> F32 keeps output FTZ32 under Unconstrained + NvObs.
    {
        let mut b = base_build();
        let d = b.value(0, Ty::F64, Op::Input(Input::UserSgpr(0)));
        let mut m_out = fp_mode(Precision::Single);
        m_out.flush_output = true;
        let r = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[d]), m_out));
        sink_f32(&mut b, r);
        let host = run_lower_allow_f64(b, cfg_u);
        assert!(has_ftz(&host), "F64 -> F32 must keep output FTZ32 under Unconstrained + NvObs");
    }

    // Rcp / Rsq / Log2 -> LegacyMul / LegacyMad / LegacyFma keep zero-wins and factor FTZ32.
    let mut m_leg = m_io;
    m_leg.legacy = true;
    for inf_op in [FpOp::Rcp, FpOp::Rsq, FpOp::Log2] {
        for fop in [FpOp::Mul, FpOp::Mad, FpOp::Fma] {
            let mut b = base_build();
            let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
            let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
            let z = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
            let inf_src = b.value(0, Ty::F32, Op::Fp(inf_op, Args::new(&[y]), fp_mode(Precision::Single)));
            let args = if fop == FpOp::Mul { Args::new(&[x, inf_src]) } else { Args::new(&[x, inf_src, z]) };
            let r = b.value(0, Ty::F32, Op::Fp(fop, args, m_leg));
            sink_f32(&mut b, r);
            let host = run_lower(b, cfg_u);
            assert!(
                has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Nlt), _, _)))
                    || has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, .. }) if *value == x)),
                "{inf_op:?} -> Legacy {fop:?} must preserve factor FTZ32"
            );
            let want = if fop == FpOp::Mul { 0.0f32.to_bits() } else { 3.0f32.to_bits() };
            for sub in [0x0000_0001u32, 0x8000_0001u32] {
                let mut inputs = FxMap::default();
                inputs.insert(x, u64::from(sub));
                inputs.insert(y, 0);
                inputs.insert(z, u64::from(3.0f32.to_bits()));
                assert_eq!(eval_block(&host, &inputs, r) as u32, want, "{inf_op:?} -> Legacy {fop:?} sub={sub:#x}");
            }
        }
    }
}

#[test]
fn w23_exact_and_preserve_stay_bit_exact_with_zero_elision() {
    let m_io = flush_io();

    for (label, lower_cfg) in [
        ("Exact+Unconstrained", exact_cfg(EntryFp32Mode::Unconstrained)),
        ("Exact+Preserve", exact_cfg(EntryFp32Mode::Preserve)),
        ("NvObs+Preserve", nv_cfg(EntryFp32Mode::Preserve)),
    ] {
        // Add keeps output FTZ32.
        {
            let mut b = base_build();
            let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
            let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
            let r = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m_io));
            sink_f32(&mut b, r);
            let host = run_lower(b, lower_cfg);
            assert!(has_ftz(&host), "{label} Add must keep FTZ32");
        }

        // Sqrt, Floor, Ceil, Min (even with zsu) keep input FTZ32.
        for fop in [FpOp::Sqrt, FpOp::Floor, FpOp::Ceil, FpOp::Min] {
            let mut b = base_build();
            let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
            let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
            let args = if fop == FpOp::Min { Args::new(&[x, y]) } else { Args::new(&[x]) };
            let r = b.value(0, Ty::F32, Op::Fp(fop, args, m_io));
            let k0 = b.value(0, Ty::F32, Op::Bits(0));
            let cmp = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[r, k0]), fp_mode(Precision::Single)));
            sink_bool(&mut b, cmp);
            let host = run_lower(b, lower_cfg);
            assert!(has_ftz(&host), "{label} {fop:?} must keep input FTZ32");
        }

        // Bare LegacyMul keeps exact helper (Exact) or signed input FTZ32 preserving zero sign (Preserve+NvObs).
        {
            let mut b = base_build();
            let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
            let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
            let mut m_leg = m_io;
            m_leg.legacy = true;
            let r = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, y]), m_leg));
            sink_f32(&mut b, r);
            let host = run_lower(b, lower_cfg);
            if lower_cfg.contract == FloatContract::Exact {
                assert!(has_op(&host, |op| matches!(op, Op::Host(HostOp::FpHelper { kind: FpHelperKind::LegacyMul(_), .. }))));
            } else {
                assert!(!has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Nlt), _, _))));
                assert!(has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { value, pos_zero: false, .. }) if *value == x)));
                let mut inputs = FxMap::default();
                inputs.insert(x, 1);
                inputs.insert(y, 0x7f00_0000);
                assert_eq!(eval_block(&host, &inputs, r) as u32, 0);
                inputs.insert(x, u64::from((-0.0f32).to_bits()));
                inputs.insert(y, u64::from((-f32::MIN_POSITIVE).to_bits()));
                assert_eq!(eval_block(&host, &inputs, r) as u32, 0.0f32.to_bits());
                inputs.insert(y, u64::from(3.0f32.to_bits()));
                assert_eq!(eval_block(&host, &inputs, r) as u32, (-0.0f32).to_bits());
            }
        }

        // Inf-producing LegacyMul(x, Rcp(y)) keeps exact helper (Exact) or fused factor FTZ32 Cmp(Nlt) (Preserve+NvObs).
        {
            let mut b = base_build();
            let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
            let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
            let inf_y = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[y]), fp_mode(Precision::Single)));
            let mut m_leg = m_io;
            m_leg.legacy = true;
            let r = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, inf_y]), m_leg));
            sink_f32(&mut b, r);
            let host = run_lower(b, lower_cfg);
            if lower_cfg.contract == FloatContract::Exact {
                assert!(has_op(&host, |op| matches!(op, Op::Host(HostOp::FpHelper { kind: FpHelperKind::LegacyMul(_), .. }))));
            } else {
                assert!(has_op(&host, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Nlt), _, _))));
                let mut inputs = FxMap::default();
                inputs.insert(x, 1);
                inputs.insert(y, 0);
                assert_eq!(eval_block(&host, &inputs, r) as u32, 0);
            }
        }
    }
}

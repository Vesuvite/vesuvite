//! `v_sin`/`v_cos` on a `host_isa_rdna2_aco` `Exact` host: a contractible `Sin`/`Cos` of `x * 2pi` that ACO folds to the bare opcode.
use super::super::super::super::ir::FpHelperKind;
use super::super::super::helpers::fixture::plan_float;
use super::build::Build;
use super::*;
use std::f64::consts::TAU;

const FTZ: EntryFp32Mode = EntryFp32Mode::FlushToZero;
const PRESERVE: EntryFp32Mode = EntryFp32Mode::Preserve;
const SUBNORMAL: u32 = 0x0000_4000;
const TRIG: [FpOp; 2] = [FpOp::Sin, FpOp::Cos];

fn trig32(fop: FpOp, m: FpMode) -> Module {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let x = load_f32(&mut b, 0x1000);
    let r = b.value(0, Ty::F32, Op::Fp(fop, Args::new(&[x]), m));
    store_f32(&mut b, 0x2000, r);
    b.m.verify().unwrap();
    b.m
}

fn compile(m: Module, fp32: EntryFp32Mode, float: FloatContract, radv: bool) -> (Vec<u32>, FxSet<HelperKey>) {
    compile_module_helpers(m, EmitCfg { fp32, float, native_half: true, radv, disable_opt: false }).unwrap()
}

fn radv(m: Module, fp32: EntryFp32Mode) -> Vec<u32> {
    let (words, helpers) = compile(m, fp32, FloatContract::Exact, true);
    assert!(!helpers.iter().any(|k| matches!(k, HelperKey::Trig32 { .. })), "bare trig keeps the polynomial helper");
    assert!(!has_float64(&words));
    words
}

fn turns(fop: FpOp, x: f64) -> f64 {
    if fop == FpOp::Cos { (TAU * x).cos() } else { (TAU * x).sin() }
}

fn close(got: u32, want: f64, tol: f64, label: &str) {
    let got = f64::from(f32::from_bits(got));
    assert!((got - want).abs() <= tol, "{label}: got {got}, want {want}");
}

#[test]
fn bare_trig32_evaluates_turns_and_specials() {
    for fop in TRIG {
        for (fp32, flush) in [(FTZ, true), (PRESERVE, true), (PRESERVE, false)] {
            let words = radv(trig32(fop, mode(flush, flush)), fp32);
            let eval = |bits: u32| fp_cutover::eval_spv(&words, &[bits]);
            let label = format!("{fop:?} {fp32:?} flush={flush}");
            for x in [0.1f32, -0.1, 0.25, -0.25, 0.4, 0.5, 0.75, 1.0, 1.3, -1.7] {
                close(eval(x.to_bits()), turns(fop, f64::from(x)), 2e-6, &label);
            }
            for zero in [0u32, 0x8000_0000] {
                let want = if fop == FpOp::Cos { 1.0f32.to_bits() } else { zero };
                assert_eq!(eval(zero), want, "{label} zero {zero:#x}");
                let got = eval(zero | SUBNORMAL);
                if fop == FpOp::Cos || flush {
                    assert_eq!(got, want, "{label} subnormal");
                } else {
                    let want = f64::from(f32::from_bits(zero | SUBNORMAL)) * TAU;
                    close(got, want, f64::from(f32::from_bits(1)) * 2.0, &label);
                    assert_ne!(got & 0x7fff_ffff, 0, "{label}: a preserving guest keeps the subnormal");
                }
            }
            for special in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert!(f32::from_bits(eval(special.to_bits())).is_nan(), "{label} {special}");
            }
        }
    }
}

#[test]
fn bare_trig32_applies_modifiers_omod_and_clamp() {
    for fop in TRIG {
        for fp32 in [FTZ, PRESERVE] {
            let run = |m: FpMode, x: f32| fp_cutover::eval_spv(&radv(trig32(fop, m), fp32), &[x.to_bits()]);
            let base = mode(true, true);
            let label = format!("{fop:?} {fp32:?}");
            let mut m = base;
            (m.absolute[0], m.negate[0]) = (true, true);
            close(run(m, 0.15), turns(fop, -0.15), 2e-6, &label);
            close(run(m, -0.15), turns(fop, -0.15), 2e-6, &label);
            let mut m = base;
            m.scale = Scale::Two;
            close(run(m, 0.6), 2.0 * turns(fop, 0.6), 4e-6, &label);
            assert!(f32::from_bits(run(m, f32::NAN)).is_nan(), "{label}: omod keeps the NaN");
            let mut m = base;
            (m.clamp, m.dx10_clamp) = (true, true);
            close(run(m, 0.6), turns(fop, 0.6).clamp(0.0, 1.0), 2e-6, &label);
            close(run(m, 0.1), turns(fop, 0.1).clamp(0.0, 1.0), 2e-6, &label);
            assert_eq!(run(m, f32::NAN), 0, "{label}: DX10 clamp sends NaN to zero");
            m.dx10_clamp = false;
            assert!(f32::from_bits(run(m, f32::INFINITY)).is_nan(), "{label}: a plain clamp keeps the NaN");
        }
    }
}

#[test]
fn bare_trig16_evaluates_turns_and_specials() {
    for fop in TRIG {
        for (flush, scale) in [(false, Scale::One), (true, Scale::One), (false, Scale::Two)] {
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let x = load_f16(&mut b, 0x1000);
            let mut m = mode(flush, flush);
            m.precision = Precision::Half;
            m.scale = scale;
            let r = b.value(0, Ty::F16, Op::Fp(fop, Args::new(&[x]), m));
            store_f16(&mut b, 0x2000, r);
            b.m.verify().unwrap();
            let words = radv(b.m, FTZ);
            let label = format!("{fop:?}16 flush={flush} {scale:?}");
            let k = if scale == Scale::Two { 2.0 } else { 1.0 };
            for x in [0.125f32, -0.25, 0.375, 0.75, -1.0] {
                let h = fp_cutover::eval_spv(&words, &[u32::from(fp_cutover::f32_to_half_rne(x.to_bits()))]);
                close(fp_cutover::half_to_f32_bits(h as u16), k * turns(fop, f64::from(x)), 8e-3, &label);
            }
            for special in [0x7e01u32, 0x7c00, 0xfc00] {
                let h = fp_cutover::eval_spv(&words, &[special]);
                assert!(h & 0x7fff > 0x7c00, "{label} {special:#x}: got {h:#x}");
            }
        }
    }
}

#[test]
fn other_hosts_keep_their_own_trig() {
    for fop in TRIG {
        let key = HelperKey::Trig32 { cos: fop == FpOp::Cos };
        let m = || trig32(fop, mode(true, true));
        for fp32 in [FTZ, PRESERVE] {
            assert!(compile(m(), fp32, FloatContract::Exact, false).1.contains(&key), "{fop:?} {fp32:?}: non-RDNA2 Exact");
        }
        let nv = |radv| compile(m(), FTZ, FloatContract::NvObservation, radv);
        assert!(!nv(false).1.contains(&key), "{fop:?}: NvObservation inlines its own polynomial");
        assert_eq!(nv(false).0, nv(true).0, "{fop:?}: the ACO fact is inert under NvObservation");
    }
}

#[test]
fn trig_turns_stays_contractible_and_pins_the_guest_multiply() {
    let p = plan_float(FTZ, FloatContract::Exact, true);
    for (out, cos) in [(Ty::F32, false), (Ty::F32, true), (Ty::F16, false), (Ty::F16, true)] {
        let mut c = ctx(&p);
        let ty = if out == Ty::F16 { c.scalar(Scalar::F16) } else { c.s.f32() };
        let (a, b) = (c.s.id(), c.s.id());
        let guest = c.bin(op::F_MUL, ty, a, b);
        let negated = c.o(op::F_NEGATE, ty, &[guest]);
        c.fp_helper(FpHelperKind::TrigTurns { cos }, &[(negated, out)], out).unwrap();
        assert_eq!(c.f.no_contraction, vec![guest], "{out:?} cos={cos}: only the guest multiply is exact");
    }
}

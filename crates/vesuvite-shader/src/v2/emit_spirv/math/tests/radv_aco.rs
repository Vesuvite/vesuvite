//! W14 RADV ACO lane: `Exact` on a `host_isa_rdna2_aco` host emits the native ops ACO selects (`radv_isa_probe.rs`).
use super::super::super::helpers::fixture::plan_float;
use super::build::Build;
use super::*;

const FTZ: EntryFp32Mode = EntryFp32Mode::FlushToZero;
const PRESERVE: EntryFp32Mode = EntryFp32Mode::Preserve;

fn entry_mode(fp32: EntryFp32Mode) -> FpMode {
    let f = fp32 == FTZ;
    mode(f, f)
}

fn validate(c: Ctx, label: &str) {
    let enc = c.run().unwrap_or_else(|e| panic!("{label}: {e:?}"));
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap_or_else(|e| panic!("{label}: {e}"));
    }
}

fn build_unary_f32(fop: FpOp, m: FpMode) -> Module {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let x = load_f32(&mut b, 0x1000);
    let r = b.value(0, Ty::F32, Op::Fp(fop, Args::new(&[x]), m));
    store_f32(&mut b, 0x2000, r);
    b.m.verify().unwrap();
    b.m
}

const TRANSCENDENTALS: [FpOp; 6] = [FpOp::Rcp, FpOp::RcpIflag, FpOp::Rsq, FpOp::Sqrt, FpOp::Log2, FpOp::Exp2];

#[test]
fn preserve_transcendentals_keep_exact_bodies() {
    for fop in TRANSCENDENTALS {
        let (words, helpers) = compile_module_helpers(
            build_unary_f32(fop, entry_mode(PRESERVE)),
            EmitCfg { fp32: PRESERVE, float: FloatContract::Exact, native_half: false, radv: true, disable_opt: false },
        )
        .unwrap();
        assert!(!has_float64(&words), "Preserve {fop:?}: no Float64");
        let expected = match fop {
            FpOp::Rcp | FpOp::RcpIflag => Some(HelperKey::Rcp32),
            FpOp::Rsq => Some(HelperKey::Rsq32),
            FpOp::Sqrt => Some(HelperKey::Sqrt32),
            FpOp::Log2 => Some(HelperKey::Log2_32),
            FpOp::Exp2 => None,
            _ => unreachable!(),
        };
        if let Some(key) = expected {
            assert!(helpers.contains(&key), "Preserve {fop:?}: keeps {key:?}");
        }
    }
    for (label, float) in [("non-RADV", FloatContract::Exact), ("NvObservation", FloatContract::NvObservation)] {
        let (_, helpers) = compile_module_helpers(
            build_unary_f32(FpOp::RcpIflag, entry_mode(FTZ)),
            EmitCfg { fp32: FTZ, float, native_half: false, radv: false, disable_opt: false },
        )
        .unwrap();
        assert!(helpers.contains(&HelperKey::Rcp32), "{label} RcpIflag: keeps Rcp32 helper");
    }
}

fn lane_pairs_plan() -> WavePlan {
    use crate::v2::contracts::WaveLowering;
    use crate::v2::ir::SysValue;
    use crate::v2::wave::{Wave, build::*};
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k63 = b.value(0, Ty::U32, Op::Bits(63));
    let cross = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lane, k63])));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(0, |after| lds_store(after, slot, cross));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();
    let mut opts = options(caps(Width::W32, true));
    opts.pair_lanes = true;
    let plan = WavePlan::seal(Wave.lower(b.m, opts).unwrap());
    assert_eq!(plan.execution().model, crate::v2::WaveModel::LanePairs);
    plan
}

#[test]
fn bfe_width_zero_and_const_bfm_under_lane_pairs_avoid_shift32() {
    let lp = lane_pairs_plan();
    for width_lit in [0u32, 32u32] {
        for signed in [false, true] {
            let mut c = ctx(&lp);
            let x = c.s.id();
            let off = c.uc(4);
            let w = c.uc(width_lit);
            let before = insts(&c.f.words).len();
            let res = c.bfe(x, off, w, signed);
            let ops = insts(&c.f.words)[before..].to_vec();
            assert_ne!(res, c.uc(0), "width={width_lit} signed={signed}: LanePairs emits distinct root");
            assert!(
                !ops.iter().any(|(o, _)| matches!(
                    *o,
                    op::SHIFT_LEFT_LOGICAL | op::SHIFT_RIGHT_ARITHMETIC | op::SHIFT_RIGHT_LOGICAL
                )),
                "width={width_lit} signed={signed}: must not emit shift-by-32 UB: {ops:?}"
            );
        }
    }
    let mut c = ctx(&lp);
    let wd = c.uc(5);
    let off = c.uc(3);
    let res = c.int(IntOp::Bfm, &[(wd, Ty::U32), (off, Ty::U32)], Ty::U32).unwrap();
    let want_const = c.uc(((1u32 << 5) - 1) << 3);
    assert_ne!(res, want_const, "const Bfm under LanePairs emits distinct root");
}

#[test]
fn non_radv_exact_keeps_helpers_and_f16_repair() {
    for fop in [FpOp::Mul, FpOp::Mad, FpOp::Fma] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let a = load_f32(&mut b, 0x1000);
        let c = load_f32(&mut b, 0x1004);
        let d = load_f32(&mut b, 0x1008);
        let mut m = entry_mode(FTZ);
        m.legacy = true;
        let args = if fop == FpOp::Mul { vec![a, c] } else { vec![a, c, d] };
        let r = b.value(0, Ty::F32, Op::Fp(fop, Args::new(&args), m));
        store_f32(&mut b, 0x2000, r);
        b.m.verify().unwrap();
        let (words, helpers) = compile_module_helpers(
            b.m,
            EmitCfg { fp32: FTZ, float: FloatContract::Exact, native_half: true, radv: false, disable_opt: false },
        )
        .unwrap();
        let has_legacy = helpers.iter().any(|k| match fop {
            FpOp::Mul => matches!(k, HelperKey::LegacyMul(_)),
            FpOp::Mad => matches!(k, HelperKey::LegacyMad(_, false)),
            FpOp::Fma => matches!(k, HelperKey::LegacyMad(_, true)),
            _ => false,
        });
        assert!(has_legacy, "non-RADV legacy {fop:?}: keeps exact legacy helper");
        assert!(!has_float64(&words));
    }
    for fop in [FpOp::Rcp, FpOp::RcpIflag, FpOp::Rsq, FpOp::Sqrt, FpOp::Log2] {
        let (words, helpers) = compile_module_helpers(
            build_unary_f32(fop, entry_mode(FTZ)),
            EmitCfg { fp32: FTZ, float: FloatContract::Exact, native_half: true, radv: false, disable_opt: false },
        )
        .unwrap();
        let key = match fop {
            FpOp::Rcp | FpOp::RcpIflag => HelperKey::Rcp32,
            FpOp::Rsq => HelperKey::Rsq32,
            FpOp::Sqrt => HelperKey::Sqrt32,
            FpOp::Log2 => HelperKey::Log2_32,
            _ => unreachable!(),
        };
        assert!(helpers.contains(&key), "non-RADV {fop:?}: keeps {key:?}");
        if fop == FpOp::Log2 {
            assert!(has_ftz_in_words(&words), "non-RADV Log2: explicit input flush");
        }
    }
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let x = load_f32(&mut b, 0x1000);
    let r = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[x]), mode(false, false)));
    store_f16(&mut b, 0x2000, r);
    b.m.verify().unwrap();
    let (words, helpers) = compile_module_helpers(
        b.m,
        EmitCfg { fp32: PRESERVE, float: FloatContract::Exact, native_half: true, radv: false, disable_opt: false },
    )
    .unwrap();
    assert!(!helpers.contains(&HelperKey::F2H { rtz: false }), "non-RADV f32->f16: NaN path uses inline IR without F2H helper");
    assert_eq!(fp_cutover::eval_spv(&words, &[1.0f32.to_bits()]), 0x3c00, "non-RADV f32->f16: 1.0");
    assert_eq!(fp_cutover::eval_spv(&words, &[0x7fc0_2000]), 0x7e01, "non-RADV f32->f16: preserves NaN payload");
    assert!(!has_float64(&words));
}

#[test]
fn nv_cube_flushes_subnormal_ties_when_flush_input_is_set() {
    let eval_cube = |fop: FpOp, flush_input: bool, bits: [u32; 3]| -> u32 {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let a = load_f32(&mut b, 0x1000);
        let c = load_f32(&mut b, 0x1004);
        let d = load_f32(&mut b, 0x1008);
        let r = b.value(0, Ty::F32, Op::Fp(fop, Args::new(&[a, c, d]), mode(flush_input, false)));
        store_f32(&mut b, 0x2000, r);
        b.m.verify().unwrap();
        let words = compile_module(
            b.m,
            EmitCfg {
                fp32: EntryFp32Mode::Unconstrained,
                float: FloatContract::NvObservation,
                native_half: true,
                radv: false,
                disable_opt: false,
            },
        )
        .unwrap();
        assert!(!has_float64(&words));
        fp_cutover::eval_spv(&words, &bits)
    };

    let pos_sub = 0x0000_0001u32;
    let neg_sub = 0x8000_0001u32;
    let pos_sub2 = 0x0000_0002u32;
    assert_eq!(eval_cube(FpOp::CubeId, true, [pos_sub, 0, 0]), 4.0f32.to_bits());
    assert_eq!(eval_cube(FpOp::CubeId, false, [pos_sub, 0, 0]), 0.0f32.to_bits());
    assert_eq!(eval_cube(FpOp::CubeId, true, [neg_sub, 0, 0]), 4.0f32.to_bits());
    assert_eq!(eval_cube(FpOp::CubeId, false, [neg_sub, 0, 0]), 1.0f32.to_bits());
    assert_eq!(eval_cube(FpOp::CubeId, true, [0, 0, neg_sub]), 4.0f32.to_bits());
    assert_eq!(eval_cube(FpOp::CubeId, false, [0, 0, neg_sub]), 5.0f32.to_bits());

    assert_eq!(eval_cube(FpOp::CubeSc, true, [pos_sub, pos_sub2, 0]), pos_sub);
    assert_eq!(eval_cube(FpOp::CubeTc, true, [pos_sub, pos_sub2, 0]), pos_sub2 ^ 0x8000_0000);
    assert_eq!(eval_cube(FpOp::CubeSc, false, [pos_sub, pos_sub2, 0]), pos_sub);
    assert_eq!(eval_cube(FpOp::CubeTc, false, [pos_sub, pos_sub2, 0]), 0);

    assert_eq!(eval_cube(FpOp::CubeMa, true, [pos_sub, 0, 0]), 0);
    assert_eq!(eval_cube(FpOp::CubeMa, false, [pos_sub, 0, 0]), pos_sub2);
}

#[test]
fn sel_short_circuits_constant_false_outside_lane_pairs() {
    let p = plan_float(EntryFp32Mode::Unconstrained, FloatContract::NvObservation, false);
    let mut c = ctx(&p);
    let u = c.s.u32();
    let a = c.uc(11);
    let b = c.uc(22);
    let f = c.s.bc(false);
    assert_eq!(c.sel(u, f, a, b), b, "sel(false, a, b) returns b directly");
    validate(c, "sel-const-false");

    let lp = lane_pairs_plan();
    let mut c = ctx(&lp);
    let u = c.s.u32();
    let a = c.uc(11);
    let b = c.uc(22);
    let f = c.s.bc(false);
    let r = c.sel(u, f, a, b);
    assert_ne!(r, b, "LanePairs keeps OpSelect to preserve distinct roots");
}

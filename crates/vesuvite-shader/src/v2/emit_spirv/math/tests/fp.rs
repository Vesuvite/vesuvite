use super::build::Build;
use super::*;

const MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
const MODE_ROUNDING_MODE_RTE: u32 = 4462;

fn build_f32_op_module(fop: FpOp, srcs: &[Ty], m: FpMode, out: Ty) -> Module {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let mut args = Vec::with_capacity(srcs.len());
    for (i, &ty) in srcs.iter().enumerate() {
        let addr = 0x1000 + 4 * i as u64;
        args.push(match ty {
            Ty::F32 => load_f32(&mut b, addr),
            Ty::U32 => load_u32(&mut b, addr),
            _ => unreachable!(),
        });
    }
    let r = b.value(0, out, Op::Fp(fop, Args::new(&args), m));
    match out {
        Ty::F32 => store_f32(&mut b, 0x2000, r),
        Ty::F16 => store_f16(&mut b, 0x2000, r),
        Ty::U32 => store_u32(&mut b, 0x2000, r),
        Ty::BOOL => {
            let one = b.value(0, Ty::U32, Op::Bits(1));
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            let w = b.value(0, Ty::U32, Op::Select { condition: r, yes: one, no: zero });
            store_u32(&mut b, 0x2000, w);
        }
        _ => unreachable!(),
    }
    b.m.verify().unwrap();
    b.m
}

/// Owner invariant: a guest with no `*_f64` instruction declares no `Float64` under any entry mode, and pins RTE+SZINP 32.
#[test]
fn f32_guest_alu_never_emits_float64_and_pins_exact_modes() {
    let mix = |dst| FpOp::FmaMix(MixSel { src: [MixSrc::Lo16, MixSrc::F32, MixSrc::Hi16], dst, flush_half: false });
    let ops: &[(&str, FpOp, bool, &[Ty], Ty)] = &[
        ("v_add_f32", FpOp::Add, false, &[Ty::F32, Ty::F32], Ty::F32),
        ("v_sub_f32", FpOp::Sub, false, &[Ty::F32, Ty::F32], Ty::F32),
        ("v_mul_f32", FpOp::Mul, false, &[Ty::F32, Ty::F32], Ty::F32),
        ("v_min_f32", FpOp::Min, false, &[Ty::F32, Ty::F32], Ty::F32),
        ("v_max_f32", FpOp::Max, false, &[Ty::F32, Ty::F32], Ty::F32),
        ("v_fma_f32", FpOp::Fma, false, &[Ty::F32, Ty::F32, Ty::F32], Ty::F32),
        ("v_mad_f32", FpOp::Mad, false, &[Ty::F32, Ty::F32, Ty::F32], Ty::F32),
        ("v_mul_legacy_f32", FpOp::Mul, true, &[Ty::F32, Ty::F32], Ty::F32),
        ("v_mad_legacy_f32", FpOp::Mad, true, &[Ty::F32, Ty::F32, Ty::F32], Ty::F32),
        ("v_fma_legacy_f32", FpOp::Fma, true, &[Ty::F32, Ty::F32, Ty::F32], Ty::F32),
        ("v_fract_f32", FpOp::Fract, false, &[Ty::F32], Ty::F32),
        ("v_rcp_f32", FpOp::Rcp, false, &[Ty::F32], Ty::F32),
        ("v_rsq_f32", FpOp::Rsq, false, &[Ty::F32], Ty::F32),
        ("v_sqrt_f32", FpOp::Sqrt, false, &[Ty::F32], Ty::F32),
        ("v_ldexp_f32", FpOp::Ldexp, false, &[Ty::F32, Ty::U32], Ty::F32),
        ("v_fma_mix_f32", mix(MixDst::F32), false, &[Ty::U32, Ty::F32, Ty::U32], Ty::F32),
        ("v_fma_mixlo_f16", mix(MixDst::Lo16), false, &[Ty::U32, Ty::F32, Ty::U32], Ty::F16),
    ];
    for fp32 in [EntryFp32Mode::Unconstrained, EntryFp32Mode::Preserve, EntryFp32Mode::FlushToZero] {
        for &(name, fop, legacy, srcs, out) in ops {
            let flushes: &[bool] = if fp32 == EntryFp32Mode::FlushToZero { &[true] } else { &[false, true] };
            for &flush in flushes {
                let mut m = mode(flush, flush);
                m.legacy = legacy;
                let words = compile_module(
                    build_f32_op_module(fop, srcs, m, out),
                    EmitCfg { fp32, float: FloatContract::Exact, native_half: false, radv: false, disable_opt: false },
                )
                .unwrap_or_else(|e| panic!("{fp32:?} {name} flush={flush}: {e:?}"));
                let label = format!("{fp32:?} {name} flush={flush}");
                assert!(!has_float64(&words), "{label}: must never emit Float64");
                let modes: Vec<Vec<u32>> = insts(&words[5..])
                    .into_iter()
                    .filter(|(o, _)| *o == op::EXECUTION_MODE)
                    .map(|(_, a)| a[1..].to_vec())
                    .collect();
                assert!(modes.contains(&vec![MODE_ROUNDING_MODE_RTE, 32]), "{label}: RoundingModeRTE 32");
                assert!(
                    modes.contains(&vec![MODE_SIGNED_ZERO_INF_NAN_PRESERVE, 32]),
                    "{label}: SignedZeroInfNanPreserve 32"
                );
            }
        }
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let lo = load_u32(&mut b, 0x1000);
        let hi = load_u32(&mut b, 0x1004);
        let x = b.value(0, Ty::F64, Op::Compose(vec![lo, hi]));
        let mut m = mode(false, false);
        m.precision = Precision::Double;
        let r = b.value(0, Ty::F64, Op::Fp(FpOp::Add, Args::new(&[x, x]), m));
        let lo_out = b.value(0, Ty::U32, Op::Extract { value: r, index: 0 });
        store_u32(&mut b, 0x2000, lo_out);
        b.m.verify().unwrap();
        let words = compile_module(
            b.m,
            EmitCfg { fp32, float: FloatContract::Exact, native_half: false, radv: false, disable_opt: false },
        )
        .unwrap();
        assert!(has_float64(&words), "{fp32:?}: genuine v_add_f64 declares Float64");
    }
}

#[test]
fn casts_of_constants_fold_to_constants() {
    let p = plan(EntryFp32Mode::Preserve);
    let mut c = ctx(&p);
    let (f, u) = (c.s.f32(), c.s.u32());
    let k = c.uc(1.5f32.to_bits());
    let x = c.bitcast(f, k);
    assert_eq!(x, c.s.fc(1.5), "an f32 view of a u32 constant is the f32 constant");
    assert_eq!(c.bitcast(u, x), k, "and its bits are the original constant");
    let n = c.constant(Ty::F32, u64::from((-2.0f32).to_bits())).unwrap();
    assert_eq!(c.bitcast(u, n), c.uc((-2.0f32).to_bits()));
    assert!(!insts(&c.f.words).iter().any(|(o, _)| *o == op::BITCAST), "no OpBitcast of a constant");
}

#[test]
fn emit_spirv_refuses_non_canonical_fp_modes() {
    let p = plan(EntryFp32Mode::Preserve);
    let cases = [
        ("flush_input", mode(true, false)),
        ("flush_output", mode(false, true)),
        ("abs", {
            let mut m = mode(false, false);
            m.absolute[0] = true;
            m
        }),
        ("neg", {
            let mut m = mode(false, false);
            m.negate[0] = true;
            m
        }),
        ("scale", {
            let mut m = mode(false, false);
            m.scale = Scale::Two;
            m
        }),
        ("clamp", {
            let mut m = mode(false, false);
            m.clamp = true;
            m
        }),
        ("legacy", {
            let mut m = mode(false, false);
            m.legacy = true;
            m
        }),
    ];
    for (name, m) in cases {
        let mut c = ctx(&p);
        let x = c.s.fc(1.5);
        assert!(
            c.fp(FpOp::Add, &[(x, Ty::F32), (x, Ty::F32)], m, Ty::F32).is_err(),
            "fp must refuse non-canonical {name}"
        );
        assert!(
            c.cvt(CvtOp::ToInt { signed: true, round: IntRound::Trunc }, &[(x, Ty::F32)], m, Ty::U32).is_err(),
            "cvt must refuse non-canonical {name}"
        );
    }
}

/// Graphics matrix cell 927: native-half f16 source under a flushing MODE flushes on its bits, never refuses.
#[test]
fn native_half_flushes_f16_denormals_on_bits() {
    for fp32 in [EntryFp32Mode::Unconstrained, EntryFp32Mode::Preserve] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let x = load_f16(&mut b, 0x1000);
        let r = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[x]), mode(true, false)));
        store_f32(&mut b, 0x2000, r);
        b.m.verify().unwrap();
        let words = compile_module(
            b.m,
            EmitCfg { fp32, float: FloatContract::Exact, native_half: true, radv: false, disable_opt: false },
        )
        .unwrap_or_else(|e| panic!("{fp32:?} cvt: {e:?}"));
        assert!(!has_float64(&words), "{fp32:?}");
        assert_eq!(fp_cutover::eval_spv(&words, &[0x0001]), 0x0000_0000, "{fp32:?}: +denorm flushes to +0");
        assert_eq!(fp_cutover::eval_spv(&words, &[0x8001]), 0x8000_0000, "{fp32:?}: -denorm flushes to -0");

        for fop in [FpOp::Add, FpOp::Fma] {
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let x = load_f16(&mut b, 0x1000);
            let mut m = mode(true, true);
            m.precision = Precision::Half;
            let args = if fop == FpOp::Fma { vec![x, x, x] } else { vec![x, x] };
            let r = b.value(0, Ty::F16, Op::Fp(fop, Args::new(&args), m));
            store_f16(&mut b, 0x2000, r);
            b.m.verify().unwrap();
            let words = compile_module(
                b.m,
                EmitCfg { fp32, float: FloatContract::Exact, native_half: true, radv: false, disable_opt: false },
            )
            .unwrap_or_else(|e| panic!("{fp32:?} {fop:?}: {e:?}"));
            assert!(!has_float64(&words), "{fp32:?} {fop:?}");
        }
    }
}

/// `FromHalfBits` is bitwise under every contract and `native_half`; ALU f16 widening avoids `UnpackHalf2x16` on NV.
#[test]
fn from_half_bits_is_bitwise_under_every_contract() {
    let unpack = |i: &[(u16, Vec<u32>)]| i.iter().any(|(o, a)| *o == op::EXT_INST && a[3] == 62);
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for half in [false, true] {
            let label = format!("{float:?} native_half={half}");
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let x = load_u32(&mut b, 0x1000);
            let r = b.value(0, Ty::F32, Op::Cvt(CvtOp::FromHalfBits, Args::new(&[x]), mode(true, true)));
            store_f32(&mut b, 0x2000, r);
            b.m.verify().unwrap();
            let words = compile_module(
                b.m,
                EmitCfg { fp32: EntryFp32Mode::Unconstrained, float, native_half: half, radv: false, disable_opt: false },
            )
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            let i = insts(&words[5..]);
            assert!(!unpack(&i), "{label}: no UnpackHalf2x16");
            assert!(!i.iter().any(|(o, _)| *o == op::F_CONVERT), "{label}: no OpFConvert");
            assert!(!i.iter().any(|(o, a)| *o == op::CAPABILITY && a[0] == cap::FLOAT16), "{label}: no Float16");
            assert!(!has_float64(&words), "{label}: no Float64");
            // NaN payload preserved verbatim through HalfBitsToF32.
            assert_eq!(fp_cutover::eval_spv(&words, &[0x7e01]), 0x7fc0_2000, "{label}: NaN payload");

            let mut bad = Build::cs(Width::W32, [32, 1, 1]);
            let bx = load_u32(&mut bad, 0x1000);
            let br = bad.value(0, Ty::F16, Op::Cvt(CvtOp::FromHalfBits, Args::new(&[bx]), mode(false, false)));
            store_f16(&mut bad, 0x2000, br);
            assert!(bad.m.verify().is_err(), "{label}: FromHalfBits to F16 must fail IR verification");
            assert!(
                compile_module(
                    bad.m,
                    EmitCfg { fp32: EntryFp32Mode::Unconstrained, float, native_half: half, radv: false, disable_opt: false },
                )
                .is_err(),
                "{label}: FromHalfBits to F16 must be refused"
            );
        }
    }
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let x = load_f16(&mut b, 0x1000);
    let r = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[x]), mode(false, false)));
    store_f32(&mut b, 0x2000, r);
    b.m.verify().unwrap();
    let words = compile_module(
        b.m,
        EmitCfg {
            fp32: EntryFp32Mode::Unconstrained,
            float: FloatContract::NvObservation,
            native_half: false,
            radv: false,
            disable_opt: false,
        },
    )
    .unwrap();
    let i = insts(&words[5..]);
    assert!(!unpack(&i), "ALU f16 widening avoids UnpackHalf2x16 so NVVM cannot fold f16 roundtrips");
}

#[test]
fn cvt_rpi_rounds_half_up_exactly_without_a_rounded_half_add() {
    for (v, want) in [
        (0.49999997f32, 0.0f32),
        (0.5, 1.0),
        (-0.5, 0.0),
        (-0.49999997, 0.0),
        (-1.5, -1.0),
        (2.5, 3.0),
        (1.4999999, 1.0),
        (8_388_609.0, 8_388_609.0),
        (-8_388_609.0, -8_388_609.0),
    ] {
        let p = plan(EntryFp32Mode::Preserve);
        let mut c = ctx(&p);
        let x = c.s.fc(v);
        let r = c.floor_plus_half(x, false);
        let mut words = c.s.globals.clone();
        words.extend(&c.f.words);
        let got = eval_f32(&defs(&words), r);
        assert_eq!(got.to_bits(), want.to_bits(), "rpi({v:e}) = {got}, want {want}");
    }
    let p = plan(EntryFp32Mode::Preserve);
    let mut c = ctx(&p);
    let x = c.s.fc(0.49999997);
    c.cvt(CvtOp::ToInt { signed: true, round: IntRound::Nearest }, &[(x, Ty::F32)], mode(false, false), Ty::U32)
        .unwrap();
    let enc = c.run().unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
}

#[test]
fn f64_to_f32_flushes_explicitly_even_under_a_flush_to_zero_entry() {
    for fp32 in [EntryFp32Mode::FlushToZero, EntryFp32Mode::Preserve] {
        let flushes: &[bool] = if fp32 == EntryFp32Mode::FlushToZero { &[true] } else { &[false, true] };
        for &flush_out in flushes {
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let lo = load_u32(&mut b, 0x1000);
            let hi = load_u32(&mut b, 0x1004);
            let x = b.value(0, Ty::F64, Op::Compose(vec![lo, hi]));
            let r = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[x]), mode(false, flush_out)));
            store_f32(&mut b, 0x2000, r);
            b.m.verify().unwrap();
            let words = compile_module(
                b.m,
                EmitCfg { fp32, float: FloatContract::Exact, native_half: false, radv: false, disable_opt: false },
            )
            .unwrap();
            assert_eq!(has_ftz_in_words(&words), flush_out, "{fp32:?} flush_out={flush_out}");
        }
    }
}

#[test]
fn f32_to_f16_honors_round_toward_zero_and_refuses_directed_rounding() {
    let make = |rounding: Rounding| {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let x = load_f32(&mut b, 0x1000);
        let mut m = mode(false, false);
        m.rounding = rounding;
        let r = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[x]), m));
        store_f16(&mut b, 0x2000, r);
        b.m.verify().unwrap();
        b.m
    };
    let words = compile_module(
        make(Rounding::Zero),
        EmitCfg {
            fp32: EntryFp32Mode::Preserve,
            float: FloatContract::Exact,
            native_half: false,
            radv: false,
            disable_opt: false,
        },
    )
    .unwrap();
    assert!(!has_float64(&words));
    assert_eq!(fp_cutover::eval_spv(&words, &[0x3f80_1fff]) & 0xffff, 0x3c00, "RTZ rounds 1.0+eps down to 1.0");
    assert!(
        compile_module(
            make(Rounding::Positive),
            EmitCfg {
                fp32: EntryFp32Mode::Preserve,
                float: FloatContract::Exact,
                native_half: false,
                radv: false,
                disable_opt: false,
            },
        )
        .is_err()
    );
}

#[test]
fn denormal_transcendentals_stay_native_and_class_never_flushes() {
    for fp32 in [EntryFp32Mode::Preserve, EntryFp32Mode::Unconstrained] {
        for fop in [FpOp::Exp2, FpOp::Log2, FpOp::Sin, FpOp::Cos] {
            let words = compile_module(
                build_f32_op_module(fop, &[Ty::F32], mode(false, false), Ty::F32),
                EmitCfg { fp32, float: FloatContract::Exact, native_half: false, radv: false, disable_opt: false },
            )
            .unwrap();
            assert!(!has_float64(&words), "{fp32:?} {fop:?}");
        }
    }
    for fp32 in [EntryFp32Mode::FlushToZero, EntryFp32Mode::Unconstrained] {
        let words = compile_module(
            build_f32_op_module(FpOp::Class, &[Ty::F32, Ty::U32], mode(true, true), Ty::BOOL),
            EmitCfg { fp32, float: FloatContract::Exact, native_half: false, radv: false, disable_opt: false },
        )
        .unwrap();
        assert!(!has_float64(&words), "{fp32:?} Class");
        // Positive subnormal (0x0000_0001) matches class bit 7 (0x80) even under flushing MODE.
        assert_eq!(fp_cutover::eval_spv(&words, &[0x0000_0001, 0x80]), 1, "{fp32:?}: class never flushes input");
    }
}

#[test]
fn cube_ops_validate_without_float64_under_every_entry_mode() {
    for fp32 in [EntryFp32Mode::FlushToZero, EntryFp32Mode::Unconstrained, EntryFp32Mode::Preserve] {
        let flushes: &[bool] = if fp32 == EntryFp32Mode::FlushToZero { &[true] } else { &[false, true] };
        for &flush in flushes {
            for fop in [FpOp::CubeId, FpOp::CubeSc, FpOp::CubeTc, FpOp::CubeMa] {
                let words = compile_module(
                    build_f32_op_module(fop, &[Ty::F32, Ty::F32, Ty::F32], mode(flush, flush), Ty::F32),
                    EmitCfg { fp32, float: FloatContract::Exact, native_half: false, radv: false, disable_opt: false },
                )
                .unwrap_or_else(|e| panic!("{fp32:?} {fop:?} flush={flush}: {e:?}"));
                assert!(!has_float64(&words), "{fp32:?} {fop:?} flush={flush}");
            }
        }
    }
}

/// RADV w64 `fuzz_float_f16` probe lanes: a native f16 `Fma` may double-round, so `Exact` lowers via `fma16_odd`.
#[test]
fn native_f16_fma_never_trusts_a_host_f16_fma() {
    for fp32 in [EntryFp32Mode::Unconstrained, EntryFp32Mode::Preserve] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let a = load_f16(&mut b, 0x1000);
        let c = load_f16(&mut b, 0x1004);
        let d = load_f16(&mut b, 0x1008);
        let mut m = mode(false, false);
        m.precision = Precision::Half;
        let r = b.value(0, Ty::F16, Op::Fp(FpOp::Fma, Args::new(&[a, c, d]), m));
        store_f16(&mut b, 0x2000, r);
        b.m.verify().unwrap();
        let words = compile_module(
            b.m,
            EmitCfg { fp32, float: FloatContract::Exact, native_half: true, radv: false, disable_opt: false },
        )
        .unwrap();
        let all = insts(&words[5..]);
        let f16_ty = all.iter().find(|(o, a)| *o == op::TYPE_FLOAT && a[1] == 16).map(|(_, a)| a[0]);
        assert!(
            !all.iter().any(|(o, a)| *o == op::EXT_INST && Some(a[0]) == f16_ty && a[3] == glsl::FMA),
            "{fp32:?}: must not emit host f16 GLSL.Fma"
        );
        assert!(!has_float64(&words), "{fp32:?}");
    }
}

#[test]
fn unconstrained_roots_stay_native_f32_without_float64() {
    for fop in [FpOp::Sqrt, FpOp::Rsq, FpOp::Rcp] {
        let words = compile_module(
            build_f32_op_module(fop, &[Ty::F32], mode(false, true), Ty::F32),
            EmitCfg {
                fp32: EntryFp32Mode::Unconstrained,
                float: FloatContract::Exact,
                native_half: false,
                radv: false,
                disable_opt: false,
            },
        )
        .unwrap();
        assert!(!has_float64(&words), "{fop:?}");
    }
}

#[test]
fn whole_entry_validates_under_each_fp32_mode() {
    for fp32 in [
        EntryFp32Mode::Preserve,
        EntryFp32Mode::FlushToZero,
        EntryFp32Mode::Unconstrained,
    ] {
        let p = plan(fp32);
        let enc = ctx(&p).run().unwrap();
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3")
            .unwrap_or_else(|e| panic!("{fp32:?}: {e}"));
    }
}

#[test]
fn bitcast_round_trips_fold_and_repeats_reuse_only_within_a_block() {
    let p = plan(EntryFp32Mode::Preserve);
    let mut c = ctx(&p);
    let (u, f) = (c.s.u32(), c.s.f32());
    let one = c.s.fc(1.0);
    let x = c.bin(op::F_ADD, f, one, one);
    let b = c.bitcast(u, x);
    assert_eq!(c.bitcast(f, b), x, "bitcast(bitcast(x)) is x");
    assert_eq!(c.bitcast(f, x), x, "a cast to the source type is the source");
    let first = c.s.id();
    c.f.label(first);
    let b1 = c.bitcast(u, x);
    assert_eq!(c.bitcast(u, x), b1, "same block reuses the cast");
    let second = c.s.id();
    c.f.label(second);
    let b2 = c.bitcast(u, x);
    assert_ne!(b2, b1, "a cast from another block may not dominate this one");
    assert_eq!(c.bitcast(f, b2), x);
    let casts = insts(&c.f.words).iter().filter(|(o, _)| *o == op::BITCAST).count();
    assert_eq!(casts, 3);
}

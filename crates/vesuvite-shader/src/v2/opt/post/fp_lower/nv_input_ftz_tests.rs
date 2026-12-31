use super::eval_tests::{base_build, eval_block, fp_mode, run_lower, sink_f32};
use super::*;
use crate::v2::ir::{Input, MixDst, MixSel, MixSrc};
use crate::v2::wave::build::{Build, lds_store};

const SUB: u32 = 0x0040_0000;
const NSUB: u32 = 0x8040_0000;
const TINY: u32 = 0x0000_1000;
const NZERO: u32 = 0x8000_0000;
const INF: u32 = 0x7f80_0000;
const NINF: u32 = 0xff80_0000;

fn nv_cfg(entry_mode: EntryFp32Mode) -> FpLowerConfig {
    FpLowerConfig { entry_mode, contract: FloatContract::NvObservation, native_half: true, radv_aco_exact: false, half_rounding: false }
}

fn flush_io() -> FpMode {
    FpMode { flush_input: true, flush_output: true, ..fp_mode(Precision::Single) }
}

fn input(b: &mut Build, sgpr: u8) -> ValueId {
    b.value(0, Ty::F32, Op::Input(Input::UserSgpr(sgpr)))
}

fn fp(b: &mut Build, fop: FpOp, args: &[ValueId], mode: FpMode) -> ValueId {
    b.value(0, Ty::F32, Op::Fp(fop, Args::new(args), mode))
}

fn sink_bool(b: &mut Build, v: ValueId) {
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let u = b.value(0, Ty::U32, Op::Select { condition: v, yes: one, no: zero });
    b.effect(0, |a| lds_store(a, zero, u));
}

fn has_ftz(host: &HostModule) -> bool {
    host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::Ftz32 { .. })))
}

fn eval(host: &HostModule, inputs: &[(ValueId, u32)], target: ValueId) -> u32 {
    let mut map = FxMap::default();
    for &(v, bits) in inputs {
        map.insert(v, u64::from(bits));
    }
    eval_block(host, &map, target) as u32
}

fn eval_unary(fop: FpOp, x_bits: u32, entry_mode: EntryFp32Mode) -> (u32, bool) {
    let mut b = base_build();
    let x = input(&mut b, 0);
    let r = fp(&mut b, fop, &[x], flush_io());
    sink_f32(&mut b, r);
    let host = run_lower(b, nv_cfg(entry_mode));
    (eval(&host, &[(x, x_bits)], r), has_ftz(&host))
}

#[test]
fn dropped_unary_classes_read_subnormals_only_under_unconstrained_nv() {
    let pow2 = |e: i32| 2.0f32.powi(e).to_bits();
    let rows = [
        (FpOp::Rcp, SUB, pow2(127), INF),
        (FpOp::Rcp, NSUB, pow2(127) | NZERO, NINF),
        (FpOp::Fract, SUB, SUB, 0),
        (FpOp::Fract, NSUB, 0x3f7f_ffff, 0),
        (FpOp::Cos, SUB, 1.0f32.to_bits(), 1.0f32.to_bits()),
    ];
    for (fop, x, unflushed, console) in rows {
        assert_eq!(eval_unary(fop, x, EntryFp32Mode::Unconstrained), (unflushed, false), "{fop:?}({x:#x}) unconstrained");
        let (kept, ftz) = eval_unary(fop, x, EntryFp32Mode::Preserve);
        assert!(ftz, "{fop:?} keeps input FTZ32 under Preserve");
        assert_eq!(kept, console, "{fop:?}({x:#x}) preserve");
    }
    let (sin, ftz) = eval_unary(FpOp::Sin, TINY, EntryFp32Mode::Unconstrained);
    assert!(!ftz && f32::from_bits(sin).is_subnormal(), "Sin(subnormal) stays subnormal, got {sin:#x}");
    assert_eq!(eval_unary(FpOp::Sin, NZERO, EntryFp32Mode::Unconstrained).0, NZERO, "Sin(-0) stays -0");
    assert_eq!(eval_unary(FpOp::Sin, TINY, EntryFp32Mode::Preserve).0, 0);
}

#[test]
fn roots_drop_the_flush_only_for_a_proven_non_negative_argument() {
    type Arg = fn(&mut Build, ValueId) -> (ValueId, FpMode);
    let square: Arg = |b, x| (fp(b, FpOp::Mul, &[x, x], flush_io()), flush_io());
    let abs: Arg = |_, x| (x, FpMode { absolute: [true, false, false], ..flush_io() });
    let clamped: Arg = |b, x| (fp(b, FpOp::Add, &[x, x], FpMode { clamp: true, ..flush_io() }), flush_io());
    let bare: Arg = |_, x| (x, flush_io());
    let neg_abs: Arg = |_, x| (x, FpMode { absolute: [true, false, false], negate: [true, false, false], ..flush_io() });
    let neg_square: Arg = |b, x| (fp(b, FpOp::Mul, &[x, x], flush_io()), FpMode { negate: [true, false, false], ..flush_io() });
    let difference: Arg = |b, x| {
        let y = input(b, 1);
        (fp(b, FpOp::Sub, &[x, y], flush_io()), flush_io())
    };
    for fop in [FpOp::Rsq, FpOp::Log2, FpOp::Sqrt] {
        for (name, arg, drops) in [
            ("square", square, true),
            ("abs", abs, true),
            ("clamped", clamped, true),
            ("bare", bare, false),
            ("neg_abs", neg_abs, false),
            ("neg_square", neg_square, false),
            ("difference", difference, false),
        ] {
            let mut b = base_build();
            let x = input(&mut b, 0);
            let (a, mode) = arg(&mut b, x);
            let r = fp(&mut b, fop, &[a], mode);
            sink_f32(&mut b, r);
            let host = run_lower(b, nv_cfg(EntryFp32Mode::Unconstrained));
            assert_eq!(has_ftz(&host), !drops, "{fop:?}({name})");
        }
        for x in [1, SUB, 0x007f_ffff, NSUB, 0x8000_0001, 0x807f_ffff] {
            let console = match fop {
                FpOp::Sqrt => x & NZERO,
                FpOp::Rsq if x & NZERO == 0 => INF,
                _ => NINF,
            };
            assert_eq!(eval_unary(fop, x, EntryFp32Mode::Unconstrained), (console, true), "{fop:?}({x:#x})");
        }
    }
}

/// No dropped flush may turn a non-NaN console result into NaN, whatever the subnormal, its sign or the source modifiers.
#[test]
fn a_dropped_flush_never_makes_a_nan_the_console_does_not() {
    let shapes: [fn(&mut Build, ValueId) -> ValueId; 3] = [
        |_, x| x,
        |b, x| fp(b, FpOp::Add, &[x, x], FpMode { clamp: true, ..fp_mode(Precision::Single) }),
        |b, x| {
            let zero = b.value(0, Ty::F32, Op::Bits(0));
            fp(b, FpOp::Max, &[x, zero], fp_mode(Precision::Single))
        },
    ];
    let mut checked = 0;
    for fop in [FpOp::Rcp, FpOp::Rsq, FpOp::Log2, FpOp::Sqrt, FpOp::Fract, FpOp::Sin, FpOp::Cos] {
        for shape in shapes {
            for (absolute, negate) in [(false, false), (true, false), (false, true), (true, true)] {
                let mode = FpMode { absolute: [absolute, false, false], negate: [negate, false, false], ..flush_io() };
                let lower = |entry_mode| {
                    let mut b = base_build();
                    let x = input(&mut b, 0);
                    let a = shape(&mut b, x);
                    let r = fp(&mut b, fop, &[a], mode);
                    sink_f32(&mut b, r);
                    (run_lower(b, nv_cfg(entry_mode)), x, r)
                };
                let (nv, x, r) = lower(EntryFp32Mode::Unconstrained);
                let (console, cx, cr) = lower(EntryFp32Mode::Preserve);
                for magnitude in [1, 2, TINY, 0x0020_0000, SUB, 0x007f_ffff] {
                    for bits in [magnitude, magnitude | NZERO] {
                        let (got, want) = (eval(&nv, &[(x, bits)], r), eval(&console, &[(cx, bits)], cr));
                        assert!(
                            !f32::from_bits(got).is_nan() || f32::from_bits(want).is_nan(),
                            "{fop:?}({bits:#x}) abs={absolute} neg={negate}: NaN, console {want:#x}"
                        );
                        checked += 1;
                    }
                }
            }
        }
    }
    assert_eq!(checked, 7 * 3 * 4 * 12);
}

/// Exact and every entry mode read a negative subnormal root argument as `-0`; under a host-FTZ entry the host op itself flushes.
#[test]
fn roots_of_a_negative_subnormal_follow_the_console_in_every_configuration() {
    for contract in [FloatContract::Exact, FloatContract::NvObservation] {
        for entry_mode in [EntryFp32Mode::Unconstrained, EntryFp32Mode::Preserve] {
            for (fop, want) in [(FpOp::Sqrt, NZERO), (FpOp::Rsq, NINF), (FpOp::Log2, NINF)] {
                for (absolute, negate, x) in [(false, false, NSUB), (false, true, SUB), (true, true, SUB), (true, true, NSUB)] {
                    let mode = FpMode { absolute: [absolute, false, false], negate: [negate, false, false], ..flush_io() };
                    let mut b = base_build();
                    let v = input(&mut b, 0);
                    let r = fp(&mut b, fop, &[v], mode);
                    sink_f32(&mut b, r);
                    let host = run_lower(b, FpLowerConfig { contract, ..nv_cfg(entry_mode) });
                    // `log2(+0)` is `log2(-0)`, so NvObservation may flush its argument to `+0`.
                    let sign = if fop == FpOp::Log2 && contract == FloatContract::NvObservation { NZERO } else { 0 };
                    let arg = eval(&host, &[(v, x)], root_operand(&host, r));
                    assert_eq!(arg | sign, NZERO, "{contract:?} {entry_mode:?} {fop:?} argument");
                    if contract == FloatContract::NvObservation {
                        assert_eq!(eval(&host, &[(v, x)], r), want, "{contract:?} {entry_mode:?} {fop:?}({x:#x})");
                    }
                }
            }
        }
    }
}

/// The operand the lowered root behind `r` reads.
fn root_operand(host: &HostModule, r: ValueId) -> ValueId {
    let mut stack = vec![r];
    while let Some(v) = stack.pop() {
        match &host.module.values[v.index()].op {
            Op::Fp(FpOp::Sqrt | FpOp::Rsq | FpOp::Log2, args, _) | Op::Host(HostOp::FpHelper { args, .. }) => return args.as_slice()[0],
            op => op.for_each_operand(|x| stack.push(x)),
        }
    }
    panic!("no root behind {r:?}")
}

#[test]
fn in_domain_sqrt_does_not_make_its_argument_flush_its_own_result() {
    let mut b = base_build();
    let p = b.value(0, Ty::F16X2, Op::Bits(0));
    let acc = input(&mut b, 0);
    let dot = fp(&mut b, FpOp::Dot2 { flush_half: false }, &[p, p, acc], FpMode { flush_output: true, ..fp_mode(Precision::Single) });
    let r = fp(&mut b, FpOp::Sqrt, &[dot], FpMode { absolute: [true, false, false], ..flush_io() });
    sink_f32(&mut b, r);
    assert!(!has_ftz(&run_lower(b, nv_cfg(EntryFp32Mode::Unconstrained))));
}

#[test]
fn cmp_drops_the_flush_between_two_values_and_keeps_the_console_result_against_literal_zero() {
    let lower = |entry_mode, literal: Option<u32>| {
        let mut b = base_build();
        let x = input(&mut b, 0);
        let y = match literal {
            Some(w) => b.value(0, Ty::F32, Op::Bits(u64::from(w))),
            None => input(&mut b, 1),
        };
        let r = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[x, y]), flush_io()));
        sink_bool(&mut b, r);
        (run_lower(b, nv_cfg(entry_mode)), x, y, r)
    };
    let (host, x, y, r) = lower(EntryFp32Mode::Unconstrained, None);
    assert!(!has_ftz(&host));
    assert_eq!(eval(&host, &[(x, SUB), (y, 0)], r), 1);
    for entry_mode in [EntryFp32Mode::Preserve, EntryFp32Mode::FlushToZero] {
        let (host, x, y, r) = lower(entry_mode, None);
        assert!(has_ftz(&host), "{entry_mode:?}");
        assert_eq!(eval(&host, &[(x, SUB), (y, 0)], r), 0, "{entry_mode:?}");
    }
    for zero in [0, NZERO] {
        for entry_mode in [EntryFp32Mode::Unconstrained, EntryFp32Mode::Preserve, EntryFp32Mode::FlushToZero] {
            let (host, x, _, r) = lower(entry_mode, Some(zero));
            assert!(!has_ftz(&host), "literal zero needs no Ftz32");
            assert_eq!(eval(&host, &[(x, SUB)], r), 0, "{entry_mode:?} subnormal > {zero:#x}");
            assert_eq!(eval(&host, &[(x, 0x0080_0000)], r), 1, "{entry_mode:?} FLT_MIN > {zero:#x}");
        }
    }
}

#[test]
fn legacy_multiply_still_gives_zero_for_subnormal_times_infinity() {
    let leg = FpMode { legacy: true, ..flush_io() };
    let three = 3.0f32.to_bits();
    for inf_op in [FpOp::Rcp, FpOp::Rsq, FpOp::Log2] {
        for fop in [FpOp::Mul, FpOp::Mad, FpOp::Fma] {
            for swap in [false, true] {
                let mut b = base_build();
                let (x, y, z) = (input(&mut b, 0), input(&mut b, 1), input(&mut b, 2));
                let inf = fp(&mut b, inf_op, &[y], flush_io());
                let (p, q) = if swap { (inf, x) } else { (x, inf) };
                let r = if fop == FpOp::Mul { fp(&mut b, fop, &[p, q], leg) } else { fp(&mut b, fop, &[p, q, z], leg) };
                sink_f32(&mut b, r);
                let host = run_lower(b, nv_cfg(EntryFp32Mode::Unconstrained));
                let want = if fop == FpOp::Mul { 0 } else { three };
                for factor in [0, NZERO, 1, SUB, NSUB] {
                    for src in [0, NZERO, NSUB] {
                        let got = eval(&host, &[(x, factor), (y, src), (z, three)], r);
                        assert_eq!(got, want, "legacy {fop:?} {factor:#x} * {inf_op:?}({src:#x}) swap={swap}");
                    }
                }
            }
        }
    }
}

#[test]
fn results_that_lost_their_input_flush_are_no_longer_known_flushed() {
    let leg = FpMode { legacy: true, ..flush_io() };
    for producer in [FpOp::Sin, FpOp::Fract] {
        for clamp in [false, true] {
            let mut b = base_build();
            let (x, y) = (input(&mut b, 0), input(&mut b, 1));
            let s = fp(&mut b, producer, &[x], FpMode { clamp, ..flush_io() });
            let inf = fp(&mut b, FpOp::Rcp, &[y], flush_io());
            let r = fp(&mut b, FpOp::Mul, &[s, inf], leg);
            let zero = b.value(0, Ty::F32, Op::Bits(0));
            let gt = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[s, zero]), flush_io()));
            sink_f32(&mut b, r);
            sink_bool(&mut b, gt);
            let host = run_lower(b, nv_cfg(EntryFp32Mode::Unconstrained));
            let inputs = [(x, TINY), (y, 0)];
            assert_eq!(eval(&host, &inputs, r), 0, "{producer:?}(subnormal) * rcp(0) clamp={clamp}");
            assert_eq!(eval(&host, &inputs, gt), 0, "{producer:?}(subnormal) > 0 clamp={clamp}");
        }
    }
}

#[test]
fn selects_feeding_a_reciprocal_keep_their_signed_input_flush() {
    for sel in [FpOp::Min, FpOp::Max, FpOp::Med3] {
        for consumer in [FpOp::Rcp, FpOp::Rsq] {
            let mut b = base_build();
            let (x, y) = (input(&mut b, 0), input(&mut b, 1));
            let one = b.value(0, Ty::F32, Op::Bits(u64::from(1.0f32.to_bits())));
            let s = if sel == FpOp::Med3 { fp(&mut b, sel, &[x, y, one], flush_io()) } else { fp(&mut b, sel, &[x, y], flush_io()) };
            let r = fp(&mut b, consumer, &[s], flush_io());
            sink_f32(&mut b, r);
            let host = run_lower(b, nv_cfg(EntryFp32Mode::Unconstrained));
            for (x_bits, y_bits, want) in [(NSUB, NZERO, NINF), (SUB, 0, INF), (NZERO, NSUB, NINF)] {
                assert_eq!(eval(&host, &[(x, x_bits), (y, y_bits)], r), want, "{consumer:?}({sel:?}({x_bits:#x}, {y_bits:#x}))");
            }
        }
    }
}

#[test]
fn fma_mix_feeding_a_dropped_class_flushes_its_own_result() {
    let half = MixSel { src: [MixSrc::F32, MixSrc::F32, MixSrc::Lo16], dst: MixDst::F32, flush_half: false };
    let mut b = base_build();
    let (a, x) = (input(&mut b, 0), input(&mut b, 1));
    let c = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    let mix = fp(&mut b, FpOp::FmaMix(half), &[a, x, c], flush_io());
    let r = fp(&mut b, FpOp::Rcp, &[mix], flush_io());
    sink_f32(&mut b, r);
    let host = run_lower(b, nv_cfg(EntryFp32Mode::Unconstrained));
    let one = 1.0f32.to_bits();
    assert_eq!(eval(&host, &[(a, 0x0080_0000), (x, 0.5f32.to_bits()), (c, 0)], r), INF, "rcp of a subnormal mix result");
    assert_eq!(eval(&host, &[(a, SUB), (x, 0x7e80_0000), (c, 0)], r), INF, "rcp of a mix with a subnormal factor");
    assert_eq!(eval(&host, &[(a, one), (x, one), (c, 0)], r), one);
}

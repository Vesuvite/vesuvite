//! Clamps to `0..=1` under `NvObservation`, as the 4090 runs them, against the console's values.
use super::build::Build;
use super::fp_cutover::{eval_spv_nvidia, half_to_f32_bits};
use super::*;
use crate::v2::contracts::RELEASED;

const INF: u32 = 0x7f80_0000;
const NANS: [u32; 4] = [0x7fc0_0000, 0xffc0_0000, 0x7f80_0001, 0x7fc1_2345];
const NUMBERS: [u32; 16] = [
    0,
    0x8000_0000,
    1,
    0x8000_0001,
    0x0040_0000,
    0x0080_0000,
    0x3e80_0000,
    0x3f7f_ffff,
    0x3f80_0000,
    0xbf80_0000,
    0x3f80_0001,
    0x4000_0000,
    0x7f7f_ffff,
    0xff7f_ffff,
    INF,
    0xff80_0000,
];

fn compile(build: impl FnOnce(&mut Build)) -> Vec<u32> {
    compile_as(FloatContract::NvObservation, build)
}

fn compile_as(float: FloatContract, build: impl FnOnce(&mut Build)) -> Vec<u32> {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    build(&mut b);
    b.m.verify().unwrap();
    let cfg = EmitCfg { fp32: EntryFp32Mode::Unconstrained, float, native_half: true, radv: false, disable_opt: false };
    compile_module(b.m, cfg).unwrap()
}

fn values() -> impl Iterator<Item = u32> + Clone {
    NUMBERS.into_iter().chain(NANS)
}

fn flushed(w: u32) -> f32 {
    f32::from_bits(if w & INF == 0 { w & 0x8000_0000 } else { w })
}

/// `min(max(x, 0), 1)` with the console's answer for a NaN.
fn clamp(x: f32, nan: f32) -> f32 {
    if x.is_nan() { nan } else { x.max(0.0).min(1.0) }
}

/// Equal bits, with either zero for a zero.
fn same(got: u32, want: f32) -> bool {
    got == want.to_bits() || want == 0.0 && got & 0x7fff_ffff == 0
}

fn fp(b: &mut Build, op: FpOp, args: &[ValueId]) -> ValueId {
    b.value(0, Ty::F32, Op::Fp(op, Args::new(args), mode(true, true)))
}

fn literal(b: &mut Build, x: f32) -> ValueId {
    b.value(0, Ty::F32, Op::Bits(u64::from(x.to_bits())))
}

#[test]
fn the_clamp_bit_flushes_its_product_and_sends_a_nan_to_zero() {
    for (op, apply) in [(FpOp::Mul, (|a, b| a * b) as fn(f32, f32) -> f32), (FpOp::Add, |a, b| a + b)] {
        let words = compile(|b| {
            let (x, y) = (load_f32(b, 0x1000), load_f32(b, 0x1004));
            let m = FpMode { clamp: true, dx10_clamp: true, ..mode(true, true) };
            let r = b.value(0, Ty::F32, Op::Fp(op, Args::new(&[x, y]), m));
            store_f32(b, 0x2000, r);
        });
        for (x, y) in values().flat_map(|x| values().map(move |y| (x, y))) {
            let want = clamp(flushed(apply(flushed(x), flushed(y)).to_bits()), 0.0);
            let got = eval_spv_nvidia(&words, &[x, y]);
            assert!(!RELEASED.exact_minmax || same(got, want), "{op:?} {x:08x} {y:08x}: {got:08x}, console {want}");
        }
        // Switched off, the driver loses the flush of the product again and infinity times a denormal gives 1.
        let zero = op == FpOp::Mul && RELEASED.exact_minmax;
        assert_eq!(eval_spv_nvidia(&words, &[INF, 1]), if zero { 0 } else { 0x3f80_0000 }, "infinity and a denormal");
    }
}

#[test]
fn a_clamp_without_dx10_keeps_the_nan() {
    let words = compile(|b| {
        let x = load_f32(b, 0x1000);
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, x]), FpMode { clamp: true, dx10_clamp: false, ..mode(true, true) }));
        store_f32(b, 0x2000, r);
    });
    for x in NANS {
        assert!(f32::from_bits(eval_spv_nvidia(&words, &[x])).is_nan(), "{x:08x}");
    }
}

#[test]
fn a_clamp_in_two_steps_flushes_and_sends_a_nan_to_zero() {
    for (swap, product) in [(false, false), (true, false), (false, true), (true, true)] {
        let words = compile(|b| {
            let (x, y) = (load_f32(b, 0x1000), load_f32(b, 0x1004));
            let x = if product { fp(b, FpOp::Mul, &[x, y]) } else { x };
            let (zero, one) = (literal(b, 0.0), literal(b, 1.0));
            let low = fp(b, FpOp::Max, &if swap { [zero, x] } else { [x, zero] });
            let r = fp(b, FpOp::Min, &if swap { [one, low] } else { [low, one] });
            store_f32(b, 0x2000, r);
        });
        for (x, y) in values().flat_map(|x| values().map(move |y| (x, y))) {
            let v = if product { flushed((flushed(x) * flushed(y)).to_bits()) } else { flushed(x) };
            let (got, want) = (eval_spv_nvidia(&words, &[x, y]), clamp(v, 0.0));
            assert!(same(got, want), "swapped {swap}, product {product}, {x:08x} {y:08x}: {got:08x}, console {want}");
        }
    }
}

#[test]
fn the_evaluator_loses_a_nan_in_a_merged_saturate_as_the_driver_does() {
    let words = compile_as(FloatContract::Exact, |b| {
        let (x, zero, one) = (load_f32(b, 0x1000), literal(b, 0.0), literal(b, 1.0));
        let low = fp(b, FpOp::Min, &[x, one]);
        let r = fp(b, FpOp::Max, &[low, zero]);
        store_f32(b, 0x2000, r);
    });
    assert_eq!(eval_spv_nvidia(&words, &[NANS[0]]), 0, "the evaluator merges what the 4090 does");
    assert_eq!(super::fp_cutover::eval_spv(&words, &[NANS[0]]), 1.0f32.to_bits());
}

#[test]
fn a_median_of_zero_one_and_a_nan_is_the_least() {
    for order in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
        let words = compile(|b| {
            let all = [load_f32(b, 0x1000), literal(b, 0.0), literal(b, 1.0)];
            let r = fp(b, FpOp::Med3, &order.map(|i| all[i]));
            store_f32(b, 0x2000, r);
        });
        for x in values() {
            let (got, want) = (eval_spv_nvidia(&words, &[x]), clamp(flushed(x), 0.0));
            assert!(same(got, want), "{order:?} {x:08x}: {got:08x}, console {want}");
        }
    }
}

#[test]
fn minima_and_maxima_take_the_number() {
    for op in [FpOp::Min, FpOp::Max, FpOp::Min3, FpOp::Max3] {
        let three = matches!(op, FpOp::Min3 | FpOp::Max3);
        let words = compile(|b| {
            let all = [0x1000, 0x1004, 0x1008].map(|at| load_f32(b, at));
            let r = fp(b, op, &all[..if three { 3 } else { 2 }]);
            store_f32(b, 0x2000, r);
        });
        let pick = |a: f32, b: f32| if matches!(op, FpOp::Min | FpOp::Min3) { a.min(b) } else { a.max(b) };
        for (x, y) in values().flat_map(|x| values().map(move |y| (x, y))) {
            for z in [NANS[2], 0x4000_0000] {
                let want = pick(flushed(x), flushed(y));
                let want = if three { pick(want, flushed(z)) } else { want };
                let got = eval_spv_nvidia(&words, &[x, y, z]);
                assert!(same(got, want) || want.is_nan() && f32::from_bits(got).is_nan(), "{op:?} {x:08x} {y:08x} {z:08x}: {got:08x}, console {want}");
            }
        }
    }
}

#[test]
fn a_half_clamp_in_two_steps_sends_a_nan_to_zero() {
    let words = compile(|b| {
        let x = load_f32(b, 0x1000);
        let half = FpMode { precision: Precision::Half, ..mode(false, false) };
        let x = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[x]), half));
        let (zero, one) = (b.value(0, Ty::F16, Op::Bits(0)), b.value(0, Ty::F16, Op::Bits(0x3c00)));
        let low = b.value(0, Ty::F16, Op::Fp(FpOp::Max, Args::new(&[x, zero]), half));
        let r = b.value(0, Ty::F16, Op::Fp(FpOp::Min, Args::new(&[low, one]), half));
        store_f16(b, 0x2000, r);
    });
    for (x, want) in [(0x7fc0_0000, 0.0), (0, 0.0), (0xbf80_0000, 0.0), (0x3f00_0000, 0.5), (INF, 1.0), (0xff80_0000, 0.0)] {
        let got = half_to_f32_bits(eval_spv_nvidia(&words, &[x]) as u16);
        assert!(same(got, want), "{x:08x}: {got:08x}, console {want}");
    }
}

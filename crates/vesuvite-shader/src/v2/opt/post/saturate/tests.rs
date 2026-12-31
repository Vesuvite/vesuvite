use super::super::tests::host_of;
use super::*;
use crate::v2::ir::{Args, FpMode, Input, NanPolicy, Precision, Rounding, Scale, Width};
use crate::v2::wave::build::Build;

fn mode(precision: Precision) -> FpMode {
    FpMode {
        precision,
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
        ieee: false,
        dx10_clamp: true,
    }
}

/// `max(min(x, 1), 0)`, or the other order, of an input word cast to `ty`, or of its minimum with 0, which is a number.
fn clamped(ty: Ty, number: bool, contract: FloatContract, zero_last: bool) -> (HostModule, bool) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let (one, precision) = match ty {
        Ty::F16X2 => (0x3c00_3c00, Precision::PackedHalf),
        _ => (u64::from(ONE), Precision::Single),
    };
    let word = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let mut x = b.value(0, ty, Op::Bitcast(word));
    let [zero, one] = [0, one].map(|k| b.value(0, ty, Op::Bits(k)));
    let mut fp = |op, args: [ValueId; 2]| b.value(0, ty, Op::Fp(op, Args::new(&args), mode(precision)));
    if number {
        x = fp(FpOp::Min, [x, zero]);
    }
    let steps = [(FpOp::Min, one), (FpOp::Max, zero)];
    let [first, last] = if zero_last { steps } else { [steps[1], steps[0]] };
    let low = fp(first.0, [x, first.1]);
    fp(last.0, [low, last.1]);
    let mut host = host_of(b, Vec::new());
    (host.lowering_meta.fp.canonicalized, host.lowering_meta.fp.contract) = (true, contract);
    let changed = run(&mut host).unwrap();
    host.verify().unwrap();
    (host, changed)
}

#[test]
fn a_clamp_that_bounds_by_zero_first_becomes_one_operation() {
    for ty in [Ty::F32, Ty::F16X2] {
        assert!(!clamped(ty, false, FloatContract::Exact, false).1, "{ty:?}");
        let (mut host, changed) = clamped(ty, false, FloatContract::NvObservation, false);
        assert_eq!((changed, clamps(&host.module).next().is_none()), (RELEASED.exact_minmax, RELEASED.exact_minmax), "{ty:?}: nothing is left for the driver to merge");
        assert!(!run(&mut host).unwrap(), "{ty:?}: a second run finds nothing");
    }
}

#[test]
fn a_clamp_that_loses_a_nan_is_found_and_left_alone() {
    for ty in [Ty::F32, Ty::F16X2] {
        let (host, changed) = clamped(ty, false, FloatContract::NvObservation, true);
        assert!(!changed, "{ty:?}");
        assert_eq!(open_clamps(&host.module).len(), 1, "{ty:?}");
    }
    let (host, _) = clamped(Ty::F32, true, FloatContract::NvObservation, true);
    assert!(open_clamps(&host.module).is_empty(), "a minimum with a number is a number, and the saturate is right");
}

#[test]
fn unlowered_floats_are_refused() {
    let mut host = host_of(Build::cs(Width::W32, [32, 1, 1]), Vec::new());
    assert!(run(&mut host).is_err());
}

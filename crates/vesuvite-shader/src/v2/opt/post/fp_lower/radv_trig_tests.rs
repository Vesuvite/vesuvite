use super::eval_tests::{base_build, fp_mode, run_lower, sink_f16, sink_f32};
use super::*;
use crate::v2::ir::{FpHelperKind, Input};

const FTZ: EntryFp32Mode = EntryFp32Mode::FlushToZero;
const PRESERVE: EntryFp32Mode = EntryFp32Mode::Preserve;

fn cfg(entry_mode: EntryFp32Mode, contract: FloatContract, radv_aco_exact: bool) -> FpLowerConfig {
    FpLowerConfig { entry_mode, contract, native_half: true, radv_aco_exact, half_rounding: false }
}

fn lower_trig(fop: FpOp, precision: Precision, flush: bool, cfg: FpLowerConfig) -> HostModule {
    let mut b = base_build();
    let mut m = fp_mode(precision);
    (m.flush_input, m.flush_output) = (flush, flush);
    if precision == Precision::Half {
        let p = b.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(0)));
        let x = b.value(0, Ty::F16, Op::Extract { value: p, index: 0 });
        let r = b.value(0, Ty::F16, Op::Fp(fop, Args::new(&[x]), m));
        sink_f16(&mut b, r);
    } else {
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let r = b.value(0, Ty::F32, Op::Fp(fop, Args::new(&[x]), m));
        sink_f32(&mut b, r);
    }
    run_lower(b, cfg)
}

fn kinds(host: &HostModule) -> Vec<FpHelperKind> {
    let of = |v: &Value| if let Op::Host(HostOp::FpHelper { kind, .. }) = v.op { Some(kind) } else { None };
    host.module.values.iter().filter_map(of).collect()
}

fn flushes(host: &HostModule) -> bool {
    host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::Ftz32 { .. })))
}

#[test]
fn radv_exact_trig_lowers_to_the_contractible_pair() {
    for (fop, cos) in [(FpOp::Sin, false), (FpOp::Cos, true)] {
        let bare = vec![FpHelperKind::TrigTurns { cos }];
        for (entry, flush, explicit) in [(FTZ, true, false), (PRESERVE, false, false), (PRESERVE, true, true)] {
            let host = lower_trig(fop, Precision::Single, flush, cfg(entry, FloatContract::Exact, true));
            assert_eq!(kinds(&host), bare, "{fop:?} {entry:?}");
            assert_eq!(flushes(&host), explicit, "{fop:?} {entry:?}: only a mode the host lacks needs explicit flushes");
        }
        let host = lower_trig(fop, Precision::Half, false, cfg(FTZ, FloatContract::Exact, true));
        assert_eq!(kinds(&host), bare, "{fop:?} f16");
    }
}

#[test]
fn trig_keeps_the_helper_without_a_matching_host_mode() {
    for (fop, cos) in [(FpOp::Sin, false), (FpOp::Cos, true)] {
        let helper = vec![FpHelperKind::Trig32 { cos }];
        for entry in [FTZ, PRESERVE, EntryFp32Mode::Unconstrained] {
            let host = lower_trig(fop, Precision::Single, true, cfg(entry, FloatContract::Exact, false));
            assert_eq!(kinds(&host), helper, "{fop:?} {entry:?}: non-RDNA2 Exact");
        }
        let unknown = cfg(EntryFp32Mode::Unconstrained, FloatContract::Exact, true);
        assert_eq!(kinds(&lower_trig(fop, Precision::Single, true, unknown)), helper, "{fop:?}: unknown denormal mode");
    }
}

#[test]
fn verifier_rejects_trig_turns_outside_exact() {
    let mut host = lower_trig(FpOp::Sin, Precision::Single, true, cfg(FTZ, FloatContract::Exact, true));
    host.lowering_meta.fp.contract = FloatContract::NvObservation;
    assert!(host.verify().is_err());
}

#[test]
fn a_literal_argument_never_reaches_a_foldable_overflowing_multiply() {
    for (precision, ty, bits) in [(Precision::Single, Ty::F32, 0x7f7f_ffffu64), (Precision::Half, Ty::F16, 0x7bff)] {
        for negate in [false, true] {
            let mut b = base_build();
            let mut m = fp_mode(precision);
            m.negate[0] = negate;
            let x = b.value(0, ty, Op::Bits(bits));
            let r = b.value(0, ty, Op::Fp(FpOp::Sin, Args::new(&[x]), m));
            if precision == Precision::Half { sink_f16(&mut b, r) } else { sink_f32(&mut b, r) }
            let host = run_lower(b, cfg(PRESERVE, FloatContract::Exact, true));
            for v in &host.module.values {
                if let Op::Host(HostOp::FpHelper { kind: FpHelperKind::TrigTurns { .. }, args }) = &v.op {
                    let arg = &host.module.values[args.as_slice()[0].index()];
                    assert!(precision == Precision::Half && v.ty == Ty::F32 && arg.ty == Ty::F32, "{precision:?} {negate}");
                }
            }
        }
    }
}

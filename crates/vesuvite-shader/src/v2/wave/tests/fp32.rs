use super::*;

fn fp_module(modes: &[FpMode]) -> (Module, Vec<ValueId>) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let x = b.value(0, Ty::F32, Op::Bits(0x0080_0000));
    let mut ids = Vec::new();
    for &mode in modes {
        ids.push(b.value(0, Ty::F32, Op::Fp(FpOp::Add, args(&[x, x]), mode)));
    }
    b.m.verify().unwrap();
    (b.m, ids)
}

#[test]
fn f267_entry_mode_from_every_reachable_site() {
    let both = SpirvProfile::new(true, false, true, false, true, true);
    let ftz_only = SpirvProfile::new(true, false, true, false, true, false);
    let none = SpirvProfile::new(true, false, true, false, false, false);
    let console = fp_mode(false, true, Rounding::NearestEven);
    let ftz = fp_mode(true, true, Rounding::NearestEven);
    let keep = fp_mode(false, false, Rounding::NearestEven);
    let (m, ids) = fp_module(&[ftz, ftz]);
    let plan = Fp32Plan::entry(&m, both, false, FloatContract::Exact);
    assert_eq!(
        (plan.mode, plan.software),
        (EntryFp32Mode::Preserve, ids),
        "a preserving host flushes explicitly after native rounding instead of flushing early"
    );
    let plan = Fp32Plan::entry(&m, ftz_only, false, FloatContract::Exact);
    assert_eq!(
        (plan.mode, plan.software.len()),
        (EntryFp32Mode::FlushToZero, 0)
    );
    let (m, ids2) = fp_module(&[ftz, console]);
    let plan = Fp32Plan::entry(&m, both, false, FloatContract::Exact);
    assert_eq!(plan.mode, EntryFp32Mode::Preserve);
    assert_eq!(plan.software, ids2, "input flush honored in mixed mode");
    assert_eq!(Fp32Plan::entry(&m, ftz_only, false, FloatContract::Exact).mode, EntryFp32Mode::Unconstrained);
    let (m, _) = fp_module(&[keep, keep]);
    assert_eq!(Fp32Plan::entry(&m, both, false, FloatContract::Exact).mode, EntryFp32Mode::Preserve);
    let plan = Fp32Plan::entry(&m, none, false, FloatContract::Exact);
    assert_eq!(plan.mode, EntryFp32Mode::Unconstrained);
    assert_eq!(
        plan.software.len(),
        2,
        "unproved equivalence keeps software"
    );
    let (m, _) = fp_module(&[ftz, fp_mode(true, true, Rounding::Zero)]);
    let plan = Fp32Plan::entry(&m, ftz_only, false, FloatContract::Exact);
    assert_eq!(plan.mode, EntryFp32Mode::FlushToZero);
    assert_eq!(
        plan.software.len(),
        1,
        "non-RNE rounding is always explicit"
    );
}

#[test]
fn rdna2_aco_entry_prefers_ftz_only_when_every_site_flushes() {
    let both = SpirvProfile::new(true, false, true, false, true, true);
    let preserve_only = SpirvProfile::new(true, false, true, false, false, true);
    let console = fp_mode(false, true, Rounding::NearestEven);
    let ftz = fp_mode(true, true, Rounding::NearestEven);
    let keep = fp_mode(false, false, Rounding::NearestEven);
    let (m, ids) = fp_module(&[ftz, ftz]);
    let plan = Fp32Plan::entry(&m, both, true, FloatContract::Exact);
    assert_eq!((plan.mode, plan.software.len()), (EntryFp32Mode::FlushToZero, 0));
    let plan = Fp32Plan::entry(&m, both, false, FloatContract::Exact);
    assert_eq!((plan.mode, plan.software), (EntryFp32Mode::Preserve, ids), "non-ACO hosts keep Preserve");
    for mixed in [[ftz, console], [ftz, keep]] {
        let (m, _) = fp_module(&mixed);
        assert_eq!(Fp32Plan::entry(&m, both, true, FloatContract::Exact).mode, EntryFp32Mode::Preserve);
    }
    let (m, _) = fp_module(&[ftz, ftz]);
    assert_eq!(Fp32Plan::entry(&m, preserve_only, true, FloatContract::Exact).mode, EntryFp32Mode::Preserve);
    let (m, _) = fp_module(&[]);
    assert_eq!(Fp32Plan::entry(&m, both, true, FloatContract::Exact).mode, EntryFp32Mode::Unconstrained);
}

#[test]
fn nv_observation_entry_prefers_ftz_when_every_site_flushes() {
    let both = SpirvProfile::new(true, false, true, false, true, true);
    let preserve_only = SpirvProfile::new(true, false, true, false, false, true);
    let ftz = fp_mode(true, true, Rounding::NearestEven);
    let keep = fp_mode(false, false, Rounding::NearestEven);
    let (m, _) = fp_module(&[ftz, ftz]);
    let plan = Fp32Plan::entry(&m, both, false, FloatContract::NvObservation);
    assert_eq!((plan.mode, plan.software.len()), (EntryFp32Mode::FlushToZero, 0));
    let mut opts = options(caps(Width::W32, true));
    opts.float = FloatContract::NvObservation;
    let selected = select(&m, &opts).unwrap();
    assert_eq!(selected.fp32.mode, EntryFp32Mode::FlushToZero);
    let sealed = WavePlan::seal(Wave.lower(m, opts).unwrap());
    assert_eq!(sealed.route().fp32.mode, EntryFp32Mode::FlushToZero);
    let (mixed, _) = fp_module(&[ftz, keep]);
    assert_eq!(Fp32Plan::entry(&mixed, both, false, FloatContract::NvObservation).mode, EntryFp32Mode::Preserve);
    let (all_ftz, _) = fp_module(&[ftz, ftz]);
    assert_eq!(Fp32Plan::entry(&all_ftz, preserve_only, false, FloatContract::NvObservation).mode, EntryFp32Mode::Preserve);
}

#[test]
fn emulated_half_dst_fma_mix_preserves_f32_inputs_in_fp32_plan() {
    use crate::v2::ir::{MixDst, MixSel, Precision};
    let emulated_half = SpirvProfile::new(true, false, false, false, true, true);
    let native_half = SpirvProfile::new(true, false, true, false, true, true);
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let sub = b.value(0, Ty::F32, Op::Bits(u64::from(0x0040_0000u32)));
    let scale = b.value(0, Ty::F32, Op::Bits(u64::from(0x7900_0000u32)));
    let zero = b.value(0, Ty::F32, Op::Bits(0));
    let ftz = fp_mode(true, true, Rounding::NearestEven);
    let _flushing_add = b.value(0, Ty::F32, Op::Fp(FpOp::Add, args(&[sub, scale]), ftz));
    let mut mix_mode = fp_mode(false, false, Rounding::NearestEven);
    mix_mode.precision = Precision::Half;
    let mix_op = FpOp::FmaMix(MixSel {
        src: [MixSrc::F32, MixSrc::F32, MixSrc::F32],
        dst: MixDst::Lo16,
        flush_half: false,
    });
    let mix = b.value(0, Ty::F16, Op::Fp(mix_op, args(&[sub, scale, zero]), mix_mode));
    b.close_effect_phis();
    b.m.verify().unwrap();
    for profile in [emulated_half, native_half] {
        let sites = Fp32Plan::sites(&b.m, profile);
        assert!(
            sites.iter().any(|s| s.value == mix && s.flush_input == Some(false) && s.flush_output.is_none()),
            "native_half={}: half-dst FmaMix must record its preserving f32 input mode: {sites:?}",
            profile.native_half()
        );
        for float in [FloatContract::NvObservation, FloatContract::Exact] {
            let plan = Fp32Plan::entry(&b.m, profile, false, float);
            assert_eq!(
                plan.mode,
                EntryFp32Mode::Preserve,
                "native_half={} {float:?}: preserving FmaMix f32 inputs must block entry-wide FTZ32",
                profile.native_half()
            );
        }
    }
}

#[test]
fn rdna2_aco_route_certifies_ftz_entry() {
    let ftz = fp_mode(true, true, Rounding::NearestEven);
    let mut target = caps(Width::W32, true);
    target.host_isa_rdna2_aco = true;
    let (m, _) = fp_module(&[ftz, ftz]);
    let selected = select(&m, &options(target)).unwrap();
    assert_eq!(selected.fp32.mode, EntryFp32Mode::FlushToZero);
    let plan = WavePlan::seal(Wave.lower(m, options(target)).unwrap());
    assert_eq!(plan.route().fp32.mode, EntryFp32Mode::FlushToZero);
    assert!(plan.route().fp32.software.is_empty());
}

#[test]
fn f267_counts_conversions_and_skips_unreachable_and_exact_sites() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let i = b.value(0, Ty::U32, Op::Bits(7));
    let ftz = fp_mode(true, true, Rounding::NearestEven);
    let from_int = b.value(
        0,
        Ty::F32,
        Op::Cvt(CvtOp::FromInt { signed: false }, args(&[i]), ftz),
    );
    let to_int = b.value(
        0,
        Ty::U32,
        Op::Cvt(
            CvtOp::ToInt {
                signed: false,
                round: IntRound::Trunc,
            },
            args(&[from_int]),
            fp_mode(false, true, Rounding::NearestEven),
        ),
    );
    let dead = b.block();
    b.jump(dead, dead);
    b.effect_phi(dead);
    b.value(
        dead,
        Ty::F32,
        Op::Fp(
            FpOp::Add,
            args(&[from_int, from_int]),
            fp_mode(false, false, Rounding::Zero),
        ),
    );
    b.close_effect_phis();
    b.m.verify().unwrap();
    let sites = Fp32Plan::sites(
        &b.m,
        SpirvProfile::new(true, false, true, false, true, true),
    );
    assert_eq!(
        sites,
        vec![Fp32Site {
            value: to_int,
            flush_input: Some(false),
            flush_output: None,
            rounding: Rounding::NearestEven,
        }]
    );
}

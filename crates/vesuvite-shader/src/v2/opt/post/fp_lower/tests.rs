use super::*;
use crate::v2::certify::Execution;
use crate::v2::cfg::{BlockId, StructuredNode};
use crate::v2::contracts::{Refusal, WaveLowering, WaveModel, WavePlan};
use crate::v2::host::{ChunkGeometry, ScratchBounds};
use crate::v2::ir::{
    FpHelperKind, HalfHelperOp, Input, IntRound, IoOp, MixDst, MixSel, MixSrc, ScratchStoreKind, SysValue, Width,
};
use crate::v2::opt::post::fp_home;
use crate::v2::pass::PassRunner;
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::{Build, caps, cmp_lt, export, lds_store, options};

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

fn fp_mode(precision: Precision) -> FpMode {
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
        ieee: true,
        dx10_clamp: true,
    }
}

fn cfg(entry_mode: EntryFp32Mode, contract: FloatContract, native_half: bool) -> FpLowerConfig {
    FpLowerConfig { entry_mode, contract, native_half, radv_aco_exact: false, half_rounding: false }
}

fn certified(entry_mode: EntryFp32Mode) -> (Execution, WavePlan) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    b.effect(0, |a| lds_store(a, lid, lid));
    b.m.lds_bytes = 128;
    let plan = WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, true))).unwrap());
    let mut exec = plan.execution().clone();
    exec.fp32_mode = entry_mode;
    (exec, plan)
}

fn host_of(b: Build) -> HostModule {
    HostModule {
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
    }
}

fn base_build() -> Build {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    b.m.lds_bytes = 128;
    b
}

fn sink_u32(b: &mut Build, block: usize, v: ValueId) {
    let zero = b.value(block, Ty::U32, Op::Bits(0));
    b.effect(block, |a| lds_store(a, zero, v));
}

fn sink_f32(b: &mut Build, block: usize, v: ValueId) {
    let u = b.value(block, Ty::U32, Op::Bitcast(v));
    sink_u32(b, block, u);
}

fn sink_f16(b: &mut Build, block: usize, v: ValueId) {
    let hz = b.value(block, Ty::F16, Op::Bits(0));
    let pair = b.value(block, Ty::F16X2, Op::Compose(vec![v, hz]));
    let u = b.value(block, Ty::U32, Op::Bitcast(pair));
    sink_u32(b, block, u);
}

fn sink_f16x2(b: &mut Build, block: usize, v: ValueId) {
    let u = b.value(block, Ty::U32, Op::Bitcast(v));
    sink_u32(b, block, u);
}

fn sink_bool(b: &mut Build, block: usize, v: ValueId) {
    let one = b.value(block, Ty::U32, Op::Bits(1));
    let zero = b.value(block, Ty::U32, Op::Bits(0));
    let u = b.value(block, Ty::U32, Op::Select { condition: v, yes: one, no: zero });
    sink_u32(b, block, u);
}

fn run_lower_result(b: Build, lower_cfg: FpLowerConfig) -> Result<HostModule, V2Error> {
    let mut host = host_of(b);
    host.verify().unwrap();
    let (e, plan) = certified(lower_cfg.entry_mode);
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, host.module.values.len());
    run_with_config(&mut host, &ctx, lower_cfg, None)?;
    Ok(host)
}

fn run_lower(b: Build, lower_cfg: FpLowerConfig) -> HostModule {
    let host = run_lower_result(b, lower_cfg).unwrap();
    host.verify().unwrap();
    assert!(host.lowering_meta.fp.canonicalized);
    assert_eq!(host.lowering_meta.fp.entry_mode, lower_cfg.entry_mode);
    assert_eq!(host.lowering_meta.fp.contract, lower_cfg.contract);
    if !host.lowering_meta.fp.had_f64_before_lower {
        assert!(host.module.values.iter().all(|v| v.ty.scalar() != Some(Scalar::F64)));
    }
    host
}

fn has_op(host: &HostModule, pred: impl Fn(&Op) -> bool) -> bool {
    host.module.values.iter().any(|v| pred(&v.op))
}

fn count_op(host: &HostModule, pred: impl Fn(&Op) -> bool) -> usize {
    host.module.values.iter().filter(|v| pred(&v.op)).count()
}

fn is_zero_f32(host: &HostModule, id: ValueId) -> bool {
    let v = &host.module.values[id.index()];
    v.ty == Ty::F32 && v.op == Op::Bits(0)
}

#[test]
fn subnormal_observation_seeds_stored_and_exported_data() {
    fn check(host: HostModule, observed: &[ValueId], ignored: &[ValueId]) {
        host.verify().unwrap();
        let nv = NvFloat::of_module(&host.module);
        let facts = FlushFacts::of(&host.module, &nv, EntryFp32Mode::Unconstrained, true, false);
        for &v in observed {
            assert!(facts.subnormal_observed[v.index()], "unobserved data {v:?}");
        }
        for &v in ignored {
            assert!(!facts.subnormal_observed[v.index()], "observed address {v:?}");
        }
    }

    let mut b = base_build();
    let addr = b.value(0, Ty::U32, Op::Bits(0));
    let a = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let c = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let leader = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    b.effect(0, |after| {
        let Op::Mem(mut store) = lds_store(after, addr, a) else { unreachable!() };
        store.data = Args::new(&[a, c]);
        Op::Mem(store)
    });
    b.effect(0, |after| Op::Host(HostOp::LeaderBroadcastStore { after, slot: 0, value: leader }));
    check(host_of(b), &[a, c, leader], &[addr]);

    let mut b = Build::ps(Width::W32);
    let a = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let c = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    b.effect(0, |after| {
        let Op::Io(mut io) = export(after, a) else { unreachable!() };
        let IoOp::Export { data, channels, .. } = &mut io.op else { unreachable!() };
        data.push(c);
        *channels = 0b11;
        Op::Io(io)
    });
    let mut host = host_of(b);
    host.physical = None;
    check(host, &[a, c], &[]);

    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let value = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lane = b.value(0, Ty::U32, Op::Bits(0));
    b.value(0, Ty::U32, Op::Host(HostOp::ScratchStore {
        site: 0,
        slot: 0,
        kind: ScratchStoreKind::LaneScalar { src: value, lane, dwords: 1 },
    }));
    let mut host = host_of(b);
    host.physical = Some([64, 1, 1]);
    host.model = WaveModel::SplitExchange;
    host.chunks = 2;
    let geometry = ChunkGeometry::new(64, 32, 64).unwrap();
    host.scratch = Some(ScratchBounds { geometry, cap: 1024 });
    check(host, &[value], &[lane]);
}

#[test]
fn subnormal_observation_crosses_min_max_and_reaches_multiply_inputs() {
    let mode = fp_mode(Precision::Single);
    let flush_out = FpMode { flush_output: true, ..mode };
    for fop in [FpOp::Min, FpOp::Max, FpOp::Min3, FpOp::Max3, FpOp::Med3, FpOp::Mul, FpOp::Mad, FpOp::Fma] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let zero = b.value(0, Ty::F32, Op::Bits(0));
        let src = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, zero]), flush_out));
        let args = match fop {
            FpOp::Min | FpOp::Max | FpOp::Mul => Args::new(&[src, x]),
            _ => Args::new(&[src, x, zero]),
        };
        let result = b.value(0, Ty::F32, Op::Fp(fop, args, mode));
        sink_f32(&mut b, 0, result);
        let host = host_of(b);
        host.verify().unwrap();
        let nv = NvFloat::of_module(&host.module);
        let facts = FlushFacts::of(&host.module, &nv, EntryFp32Mode::Unconstrained, true, false);
        assert!(facts.subnormal_observed[src.index()], "{fop:?} observes input subnormals");
        assert!(!facts.known[src.index()], "Unconstrained+NvObs scalar Add elides output FTZ");
    }
}

#[test]
fn half_narrow_provenance_survives_modifiers_and_packed_bit_ops() {
    let mut b = base_build();
    let mode = fp_mode(Precision::Half);
    let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let half = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[x]), mode));
    let mode = FpMode { negate: [true, false, false], ..mode };
    let half = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[half]), mode));
    let half_zero = b.value(0, Ty::F16, Op::Bits(0));
    let pair = b.value(0, Ty::F16X2, Op::Compose(vec![half, half_zero]));
    let packed = b.value(0, Ty::U32, Op::Bitcast(pair));
    let shift = b.value(0, Ty::U32, Op::Bits(16));
    let hi = b.value(0, Ty::U32, Op::Int(IntOp::Shl, Args::new(&[packed, shift])));
    let lo = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[hi, shift])));
    let low_mask = b.value(0, Ty::U32, Op::Bits(0xffff));
    let masked = b.value(0, Ty::U32, Op::Int(IntOp::And, Args::new(&[low_mask, lo])));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let combined = b.value(0, Ty::U32, Op::Int(IntOp::Or, Args::new(&[zero, masked])));
    let inserted = b.value(0, Ty::U32, Op::Int(IntOp::Bfi, Args::new(&[low_mask, combined, zero])));
    let pair = b.value(0, Ty::F16X2, Op::Bitcast(inserted));
    let result = b.value(0, Ty::F16, Op::Extract { value: pair, index: 0 });
    let only_shift_count = b.value(0, Ty::U32, Op::Int(IntOp::Shl, Args::new(&[zero, packed])));
    let host = host_of(b);
    host.verify().unwrap();

    assert!(fp16_64::comes_from_f32_narrow(&host, result));
    assert!(!fp16_64::comes_from_f32_narrow(&host, only_shift_count));
}

#[test]
fn legacy_exact_emits_fp_helpers() {
    for (fop, expect_fused) in [(FpOp::Mul, None), (FpOp::Mad, Some(false)), (FpOp::Fma, Some(true))] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let z = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
        let mut m = fp_mode(Precision::Single);
        m.legacy = true;
        let args = if fop == FpOp::Mul { Args::new(&[x, y]) } else { Args::new(&[x, y, z]) };
        let r = b.value(0, Ty::F32, Op::Fp(fop, args, m));
        sink_f32(&mut b, 0, r);

        let host = run_lower(b, cfg(EntryFp32Mode::Preserve, FloatContract::Exact, false));
        match expect_fused {
            None => assert!(has_op(&host, |op| matches!(
                op,
                Op::Host(HostOp::FpHelper { kind: FpHelperKind::LegacyMul(_), .. })
            ))),
            Some(fused) => assert!(has_op(&host, |op| matches!(
                op,
                Op::Host(HostOp::FpHelper { kind: FpHelperKind::LegacyMad { fused: f, .. }, .. }) if *f == fused
            ))),
        }
    }
}

#[test]
fn legacy_nv_observation_absorbed_4a_sign_only_and_4b_general() {
    let nv_cfg = cfg(EntryFp32Mode::FlushToZero, FloatContract::NvObservation, false);

    // Absorbed: both inputs proven finite and nonzero -> bare canonical FpOp::Mul, no Select or FpHelper.
    let mut b_abs = base_build();
    let x = b_abs.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b_abs.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let eps = b_abs.value(0, Ty::F32, Op::Bits(u64::from(1.0e-4f32.to_bits())));
    let mut clamp_m = fp_mode(Precision::Single);
    clamp_m.clamp = true;
    let c0 = b_abs.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, x]), clamp_m));
    let c1 = b_abs.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[y, y]), clamp_m));
    let nz0 = b_abs.value(0, Ty::F32, Op::Fp(FpOp::Mad, Args::new(&[c0, c0, eps]), fp_mode(Precision::Single)));
    let nz1 = b_abs.value(0, Ty::F32, Op::Fp(FpOp::Mad, Args::new(&[c1, c1, eps]), fp_mode(Precision::Single)));
    let mut leg = fp_mode(Precision::Single);
    leg.legacy = true;
    let prod = b_abs.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[nz0, nz1]), leg));
    sink_f32(&mut b_abs, 0, prod);

    let host_abs = run_lower(b_abs, nv_cfg);
    assert!(matches!(host_abs.module.values[prod.index()].op, Op::Fp(FpOp::Mul, _, m) if !m.legacy));
    assert!(!has_op(&host_abs, |op| matches!(op, Op::Select { .. })));
    assert!(!has_op(&host_abs, |op| matches!(op, Op::Host(HostOp::FpHelper { .. }))));

    // 4a sign-only: one finite partner -> FpOp::Mul followed by FpOp::Add(prod, +0.0), no Select.
    let mut b_4a = base_build();
    let x = b_4a.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let k = b_4a.value(0, Ty::F32, Op::Bits(u64::from(1.5f32.to_bits())));
    let mut leg = fp_mode(Precision::Single);
    leg.legacy = true;
    let prod = b_4a.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[k, x]), leg));
    let rcp = b_4a.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[prod]), fp_mode(Precision::Single)));
    sink_f32(&mut b_4a, 0, rcp);

    let host_4a = run_lower(b_4a, nv_cfg);
    assert!(has_op(&host_4a, |op| matches!(op, Op::Fp(FpOp::Mul, _, _))));
    assert!(has_op(&host_4a, |op| {
        matches!(op, Op::Fp(FpOp::Add, a, _) if a.as_slice().iter().any(|&v| is_zero_f32(&host_4a, v)))
    }));
    assert!(!has_op(&host_4a, |op| matches!(op, Op::Select { .. })));
    assert!(!has_op(&host_4a, |op| matches!(op, Op::Host(HostOp::FpHelper { .. }))));

    // Bare finite-domain inputs lower to native FpOp::Mul under W23 waiver (no Cmp/Select/FpHelper).
    let mut b_fin = base_build();
    let x = b_fin.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b_fin.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let mut leg = fp_mode(Precision::Single);
    leg.legacy = true;
    let prod = b_fin.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, y]), leg));
    sink_f32(&mut b_fin, 0, prod);
    let host_fin = run_lower(b_fin, nv_cfg);
    assert!(matches!(host_fin.module.values[prod.index()].op, Op::Fp(FpOp::Mul, _, m) if !m.legacy));
    assert!(!has_op(&host_fin, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Eq), _, _) | Op::Select { .. })));
    assert!(!has_op(&host_fin, |op| matches!(op, Op::Host(HostOp::FpHelper { .. }))));

    // Inf-producing unproven inputs keep Cmp(Eq) + Select(zero, +0.0, prod) to preserve NaN * non_zero = NaN.
    let mut b_unk = base_build();
    let x = b_unk.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b_unk.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let rx = b_unk.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[x]), fp_mode(Precision::Single)));
    let ry = b_unk.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[y]), fp_mode(Precision::Single)));
    let prod = b_unk.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[rx, ry]), leg));
    sink_f32(&mut b_unk, 0, prod);

    let host_unk = run_lower(b_unk, nv_cfg);
    assert!(has_op(&host_unk, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Eq), _, _))));
    assert!(!has_op(&host_unk, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Lg), _, _))));
    assert!(has_op(&host_unk, |op| matches!(op, Op::Select { yes, .. } if is_zero_f32(&host_unk, *yes))));
    assert!(!has_op(&host_unk, |op| matches!(op, Op::Host(HostOp::FpHelper { .. }))));

    let proven_not_nan_product = || {
        let mut b = base_build();
        let m = fp_mode(Precision::Single);
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let zero = b.value(0, Ty::F32, Op::Bits(0));
        let rx = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[x]), m));
        let nn_x = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[rx, zero]), m));
        let nn_y = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[y, zero]), m));
        let lg_y = b.value(0, Ty::F32, Op::Fp(FpOp::Log2, Args::new(&[nn_y]), m));
        let legacy = FpMode { legacy: true, ..m };
        let prod = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[nn_x, lg_y]), legacy));
        (b, prod)
    };
    let (mut b_stored, prod) = proven_not_nan_product();
    sink_f32(&mut b_stored, 0, prod);
    let host_stored = run_lower(b_stored, nv_cfg);
    assert!(has_op(&host_stored, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Eq), _, _))));
    assert!(!has_op(&host_stored, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Lg), _, _))));

    let (mut b_4b, prod) = proven_not_nan_product();
    let exp = b_4b.value(0, Ty::F32, Op::Fp(FpOp::Exp2, Args::new(&[prod]), fp_mode(Precision::Single)));
    sink_f32(&mut b_4b, 0, exp);

    let host_4b = run_lower(b_4b, nv_cfg);
    assert!(has_op(&host_4b, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Lg), _, _))));
    assert!(!has_op(&host_4b, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Eq), _, _))));
    assert!(has_op(&host_4b, |op| matches!(op, Op::Select { no, .. } if is_zero_f32(&host_4b, *no))));
    assert!(!has_op(&host_4b, |op| matches!(op, Op::Host(HostOp::FpHelper { .. }))));

    // LegacyFma with Inf-producing partner lowers with Cmp(Eq) + Fma + Select, no FpHelper.
    let mut b_fma = base_build();
    let x = b_fma.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b_fma.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let z = b_fma.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
    let y_inf = b_fma.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[y]), fp_mode(Precision::Single)));
    let fma = b_fma.value(0, Ty::F32, Op::Fp(FpOp::Fma, Args::new(&[x, y_inf, z]), leg));
    sink_f32(&mut b_fma, 0, fma);

    let host_fma = run_lower(b_fma, nv_cfg);
    assert!(has_op(&host_fma, |op| matches!(op, Op::Fp(FpOp::Fma, _, _))));
    assert!(has_op(&host_fma, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Eq), _, _))));
    assert!(has_op(&host_fma, |op| matches!(op, Op::Select { .. })));
    assert!(!has_op(&host_fma, |op| matches!(op, Op::Host(HostOp::FpHelper { .. }))));
}

#[test]
fn omod_scales_and_clamp01_flush_subnorm() {
    for (scale, expected_bits) in [
        (Scale::Two, 2.0f32.to_bits()),
        (Scale::Four, 4.0f32.to_bits()),
        (Scale::Half, 0.5f32.to_bits()),
    ] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let mut m = fp_mode(Precision::Single);
        m.scale = scale;
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m));
        sink_f32(&mut b, 0, r);

        let host = run_lower(b, cfg(EntryFp32Mode::Preserve, FloatContract::NvObservation, false));
        assert!(has_op(&host, |op| {
            matches!(op, Op::Fp(FpOp::Mul, a, mode) if mode.scale == Scale::One
                && a.as_slice().iter().any(|&v| host.module.values[v.index()].op == Op::Bits(u64::from(expected_bits))))
        }));
        assert!(has_op(&host, |op| {
            matches!(op, Op::Select { yes, .. } if host.module.values[yes.index()].op == Op::Bits(0))
        }));
    }

    // NvObservation + FlushToZero + flush_output on unflushed result -> Clamp01 { flush_subnorm: true }.
    let mut b_flush = base_build();
    let x = b_flush.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b_flush.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let mut m = fp_mode(Precision::Single);
    m.clamp = true;
    m.dx10_clamp = true;
    m.flush_output = true;
    let r = b_flush.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m));
    sink_f32(&mut b_flush, 0, r);

    let host_flush = run_lower(b_flush, cfg(EntryFp32Mode::FlushToZero, FloatContract::NvObservation, false));
    assert!(has_op(&host_flush, |op| matches!(
        op,
        Op::Host(HostOp::Clamp01 { dx10: true, flush_subnorm: true, .. })
    )));

    // Without flush_output, flush_subnorm stays false and dx10 flag propagates.
    let mut b_no = base_build();
    let x = b_no.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b_no.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let mut m = fp_mode(Precision::Single);
    m.clamp = true;
    m.dx10_clamp = false;
    let r = b_no.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m));
    sink_f32(&mut b_no, 0, r);

    let host_no = run_lower(b_no, cfg(EntryFp32Mode::FlushToZero, FloatContract::NvObservation, false));
    assert!(has_op(&host_no, |op| matches!(
        op,
        Op::Host(HostOp::Clamp01 { dx10: false, flush_subnorm: false, .. })
    )));
}

#[test]
fn ftz32_shared_cross_block_hoist_const_fold_and_f64_to_f32_flush() {
    // Multi-block shared hoisting: unflushed f32 read in 2 blocks emits ONE shared Ftz32 after def.
    let mut b = base_build();
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let cond = b.value(0, Ty::BOOL, cmp_lt(lid, k1));
    let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let then_blk = b.block();
    let else_blk = b.block();
    let merge = b.block();
    b.branch(0, cond, then_blk, else_blk);
    b.effect_phi(then_blk);
    b.effect_phi(else_blk);
    let mut m = fp_mode(Precision::Single);
    m.flush_input = true;
    let a1 = b.value(then_blk, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, x]), m));
    sink_f32(&mut b, then_blk, a1);
    let a2 = b.value(else_blk, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, x]), m));
    sink_f32(&mut b, else_blk, a2);
    b.jump(then_blk, merge);
    b.jump(else_blk, merge);
    b.effect_phi(merge);
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(then_blk))],
            no: vec![StructuredNode::Block(BlockId(else_blk))],
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.close_effect_phis();

    let host = run_lower(b, cfg(EntryFp32Mode::Preserve, FloatContract::Exact, false));
    assert_eq!(count_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))), 1);
    let ftz_id = host
        .module
        .values
        .iter()
        .enumerate()
        .find_map(|(i, v)| matches!(v.op, Op::Host(HostOp::Ftz32 { value, .. }) if value == x).then_some(ValueId(i as u32)))
        .expect("shared Ftz32 for x");
    let entry_insts = &host.module.blocks[0].instructions;
    let def_pos = entry_insts.iter().position(|&id| id == x).unwrap();
    let ftz_pos = entry_insts.iter().position(|&id| id == ftz_id).unwrap();
    assert!(ftz_pos > def_pos);
    for add_id in [a1, a2] {
        assert!(matches!(
            host.module.values[add_id.index()].op,
            Op::Fp(FpOp::Add, a, _) if a.as_slice() == [ftz_id, ftz_id]
        ));
    }

    // Compile-time subnormal constant fold: 0x8000_0001 -> -0.0 (0x8000_0000) without Ftz32.
    let mut b_const = base_build();
    let sub = b_const.value(0, Ty::F32, Op::Bits(0x8000_0001));
    let one = b_const.value(0, Ty::F32, Op::Bits(u64::from(1.0f32.to_bits())));
    let mut m_in = fp_mode(Precision::Single);
    m_in.flush_input = true;
    let sum = b_const.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[sub, one]), m_in));
    sink_f32(&mut b_const, 0, sum);

    let host_const = run_lower(b_const, cfg(EntryFp32Mode::Preserve, FloatContract::Exact, false));
    assert_eq!(count_op(&host_const, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))), 0);
    assert!(matches!(
        host_const.module.values[sum.index()].op,
        Op::Fp(FpOp::Add, a, _) if host_const.module.values[a.as_slice()[0].index()].op == Op::Bits(0x8000_0000)
    ));

    // CvtOp::Float (F64 -> F32) with flush_output under NvObservation + FlushToZero still emits inline Ftz32.
    let mut b_f64 = base_build();
    let d = b_f64.value(0, Ty::F64, Op::Input(Input::UserSgpr(0)));
    let mut m_out = fp_mode(Precision::Single);
    m_out.flush_output = true;
    let narrowed = b_f64.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[d]), m_out));
    sink_f32(&mut b_f64, 0, narrowed);

    let host_f64 = run_lower(b_f64, cfg(EntryFp32Mode::FlushToZero, FloatContract::NvObservation, false));
    assert!(host_f64.lowering_meta.fp.had_f64_before_lower);
    assert!(has_op(&host_f64, |op| matches!(op, Op::Host(HostOp::Ftz32 { inline: true, .. }))));
}

#[test]
fn w18_bug_c1_vulkan_a2_non_arithmetic_ftz_vs_plain_add() {
    let nv_ftz = cfg(EntryFp32Mode::FlushToZero, FloatContract::NvObservation, false);
    let mut m = fp_mode(Precision::Single);
    m.flush_input = true;

    let cases: [(&str, fn(&mut Build, ValueId, ValueId, FpMode)); 7] = [
        ("Cmp(Lt)", |b, x, y, m| {
            let r = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), Args::new(&[x, y]), m));
            sink_bool(b, 0, r);
        }),
        ("Min", |b, x, y, m| {
            let r = b.value(0, Ty::F32, Op::Fp(FpOp::Min, Args::new(&[x, y]), m));
            sink_f32(b, 0, r);
        }),
        ("Floor", |b, x, _, m| {
            let r = b.value(0, Ty::F32, Op::Fp(FpOp::Floor, Args::new(&[x]), m));
            sink_f32(b, 0, r);
        }),
        ("Log2", |b, x, _, m| {
            let r = b.value(0, Ty::F32, Op::Fp(FpOp::Log2, Args::new(&[x]), m));
            sink_f32(b, 0, r);
        }),
        ("Sin", |b, x, _, m| {
            let r = b.value(0, Ty::F32, Op::Fp(FpOp::Sin, Args::new(&[x]), m));
            sink_f32(b, 0, r);
        }),
        ("ToInt", |b, x, _, m| {
            let r = b.value(
                0,
                Ty::U32,
                Op::Cvt(CvtOp::ToInt { signed: true, round: IntRound::Floor }, Args::new(&[x]), m),
            );
            sink_u32(b, 0, r);
        }),
        ("PackRtz", |b, x, y, _| {
            let mut mp = fp_mode(Precision::Half);
            mp.flush_input = true;
            let r = b.value(0, Ty::F16X2, Op::Cvt(CvtOp::PackRtz, Args::new(&[x, y]), mp));
            sink_f16x2(b, 0, r);
        }),
    ];

    for (name, emit) in cases {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        emit(&mut b, x, y, m);
        let host = run_lower(b, nv_ftz);
        assert!(
            has_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))),
            "{name} must emit explicit Ftz32 under NvObservation + FlushToZero"
        );
    }

    // Contrast: plain FpOp::Add relies on hardware FTZ under NvObservation + FlushToZero.
    let mut b_add = base_build();
    let x = b_add.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b_add.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let r = b_add.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m));
    sink_f32(&mut b_add, 0, r);
    let host_add = run_lower(b_add, nv_ftz);
    assert!(!has_op(&host_add, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))));
}

#[test]
fn h2f_bits_anti_fold_across_contracts_and_native_half() {
    for contract in [FloatContract::Exact, FloatContract::NvObservation] {
        for native_half in [false, true] {
            let mut b = base_build();
            let u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
            let r = b.value(0, Ty::F32, Op::Cvt(CvtOp::FromHalfBits, Args::new(&[u]), fp_mode(Precision::Single)));
            sink_f32(&mut b, 0, r);

            let host = run_lower(b, cfg(EntryFp32Mode::FlushToZero, contract, native_half));
            assert!(
                has_op(&host, |op| matches!(
                    op,
                    Op::Host(HostOp::FpHelper { kind: FpHelperKind::HalfBitsToF32, .. })
                )),
                "FromHalfBits must always lower to HalfBitsToF32 ({contract:?}, native_half={native_half})"
            );
        }
    }

    // Non-narrowed F16 -> F32 under native_half=true + NvObservation uses native CvtOp::Float.
    let build_f16_to_f32 = || {
        let mut b = base_build();
        let h = b.value(0, Ty::F16, Op::Input(Input::UserSgpr(0)));
        let r = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[h]), fp_mode(Precision::Single)));
        sink_f32(&mut b, 0, r);
        b
    };

    let host_nv = run_lower(build_f16_to_f32(), cfg(EntryFp32Mode::Preserve, FloatContract::NvObservation, true));
    assert!(has_op(&host_nv, |op| matches!(op, Op::Cvt(CvtOp::Float, _, _))));
    assert!(!has_op(&host_nv, |op| matches!(
        op,
        Op::Host(HostOp::FpHelper { kind: FpHelperKind::HalfBitsToF32 | FpHelperKind::H2F, .. })
    )));

    // Round-trip F32 -> F16 -> F32 under native_half=true + NvObservation keeps HalfBitsToF32 anti-fold.
    let mut b_rt = base_build();
    let f = b_rt.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let h = b_rt.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[f]), fp_mode(Precision::Half)));
    let r = b_rt.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[h]), fp_mode(Precision::Single)));
    sink_f32(&mut b_rt, 0, r);
    let host_rt = run_lower(b_rt, cfg(EntryFp32Mode::Preserve, FloatContract::NvObservation, true));
    assert!(has_op(&host_rt, |op| matches!(
        op,
        Op::Host(HostOp::FpHelper { kind: FpHelperKind::HalfBitsToF32, .. })
    )));

    let host_exact_native = run_lower(build_f16_to_f32(), cfg(EntryFp32Mode::Preserve, FloatContract::Exact, true));
    assert!(has_op(&host_exact_native, |op| matches!(op, Op::Cvt(CvtOp::Float, _, _))));
    assert!(!has_op(&host_exact_native, |op| matches!(
        op,
        Op::Host(HostOp::FpHelper { kind: FpHelperKind::HalfBitsToF32 | FpHelperKind::H2F, .. })
    )));

    for contract in [FloatContract::Exact, FloatContract::NvObservation] {
        let host_emu = run_lower(build_f16_to_f32(), cfg(EntryFp32Mode::Preserve, contract, false));
        assert!(!has_op(&host_emu, |op| matches!(
            op,
            Op::Host(HostOp::FpHelper { kind: FpHelperKind::H2F | FpHelperKind::HalfBitsToF32, .. })
        )));
        assert!(!has_op(&host_emu, |op| matches!(op, Op::Cvt(CvtOp::Float, _, _))));
        assert!(has_op(&host_emu, |op| matches!(op, Op::Cvt(CvtOp::FromInt { signed: false }, _, _))));
    }
}

#[test]
fn fma_mix_half_dst_preserves_f32_input_and_output_flushes() {
    let sel = MixSel { src: [MixSrc::F32, MixSrc::Lo16, MixSrc::F32], dst: MixDst::Lo16, flush_half: true };
    let build_mix = || {
        let mut b = base_build();
        let a = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let h = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let c = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
        let mut m = fp_mode(Precision::Single);
        m.flush_input = true;
        m.flush_output = true;
        let r = b.value(0, Ty::F16, Op::Fp(FpOp::FmaMix(sel), Args::new(&[a, h, c]), m));
        sink_f16(&mut b, 0, r);
        b
    };

    // Emulated and native-half paths both emit explicit Ftz32 for both MixSrc::F32 inputs and zero FmaMix/H2F/F2H helpers.
    for native_half in [false, true] {
        let host = run_lower(build_mix(), cfg(EntryFp32Mode::FlushToZero, FloatContract::NvObservation, native_half));
        assert_eq!(count_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))), 2);
        assert!(!has_op(&host, |op| matches!(
            op,
            Op::Host(HostOp::FpHelper {
                kind: FpHelperKind::FmaMix { .. } | FpHelperKind::H2F | FpHelperKind::F2H { .. },
                ..
            })
        )));
    }

    // Exact path flushes both f32 inputs and f16 output without emitting FmaMix/H2F/F2H helpers.
    let host_exact = run_lower(build_mix(), cfg(EntryFp32Mode::FlushToZero, FloatContract::Exact, false));
    assert_eq!(count_op(&host_exact, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))), 2);
    assert!(!has_op(&host_exact, |op| matches!(
        op,
        Op::Host(HostOp::FpHelper {
            kind: FpHelperKind::FmaMix { .. } | FpHelperKind::H2F | FpHelperKind::F2H { .. },
            ..
        })
    )));
}

#[test]
fn cube_class32_and_dot2_lowering() {
    // Cube*: canonical IR lowering emits input Ftz32 only when flush_input is set, never output Ftz32.
    for fop in [FpOp::CubeId, FpOp::CubeSc, FpOp::CubeTc, FpOp::CubeMa] {
        for (entry_mode, contract) in [
            (EntryFp32Mode::Preserve, FloatContract::Exact),
            (EntryFp32Mode::FlushToZero, FloatContract::NvObservation),
        ] {
            for flush_input in [false, true] {
                let mut b = base_build();
                let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
                let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
                let z = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
                let mut m = fp_mode(Precision::Single);
                m.flush_input = flush_input;
                m.flush_output = true;
                m.scale = Scale::Two;
                m.clamp = true;
                let r = b.value(0, Ty::F32, Op::Fp(fop, Args::new(&[x, y, z]), m));
                sink_f32(&mut b, 0, r);

                let host = run_lower(b, cfg(entry_mode, contract, false));
                assert!(!has_op(&host, |op| matches!(op, Op::Host(HostOp::FpHelper { .. }))));
                let expected_ftz = if flush_input { 3 } else { 0 };
                assert_eq!(count_op(&host, |op| matches!(op, Op::Host(HostOp::Ftz32 { .. }))), expected_ftz);
                assert!(has_op(&host, |op| matches!(op, Op::Fp(FpOp::Mul, _, _))));
                assert!(has_op(&host, |op| matches!(op, Op::Host(HostOp::Clamp01 { flush_subnorm: false, .. }))));
            }
        }
    }

    // Class32: constant mask 0x003 lowers to pure Op::Int; dynamic mask lowers to FpHelperKind::Class32.
    let mut b_const = base_build();
    let x = b_const.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let mask_nan = b_const.value(0, Ty::U32, Op::Bits(0x003));
    let cls_c = b_const.value(0, Ty::BOOL, Op::Fp(FpOp::Class, Args::new(&[x, mask_nan]), fp_mode(Precision::Single)));
    sink_bool(&mut b_const, 0, cls_c);

    let host_c = run_lower(b_const, cfg(EntryFp32Mode::Preserve, FloatContract::Exact, false));
    assert!(!has_op(&host_c, |op| matches!(op, Op::Host(HostOp::FpHelper { kind: FpHelperKind::Class32, .. }))));
    assert!(has_op(&host_c, |op| matches!(op, Op::Int(IntOp::Cmp { op: CmpOp::Gt, signed: false }, _))));

    let mut b_dyn = base_build();
    let x = b_dyn.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let dyn_mask = b_dyn.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let cls_d = b_dyn.value(0, Ty::BOOL, Op::Fp(FpOp::Class, Args::new(&[x, dyn_mask]), fp_mode(Precision::Single)));
    sink_bool(&mut b_dyn, 0, cls_d);

    let host_d = run_lower(b_dyn, cfg(EntryFp32Mode::Preserve, FloatContract::Exact, false));
    assert!(has_op(&host_d, |op| matches!(op, Op::Host(HostOp::FpHelper { kind: FpHelperKind::Class32, .. }))));

    // Dot2: lowers to explicit TwoSum IR with bitwise packed-half sign mods and zero Dot2Helper.
    let mut b_dot = base_build();
    let a = b_dot.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(0)));
    let p = b_dot.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(1)));
    let acc = b_dot.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
    let mut m = fp_mode(Precision::Single);
    m.absolute[0] = true;
    m.negate[0] = true;
    m.negate_hi[1] = true;
    m.negate[2] = true;
    let d = b_dot.value(0, Ty::F32, Op::Fp(FpOp::Dot2 { flush_half: true }, Args::new(&[a, p, acc]), m));
    sink_f32(&mut b_dot, 0, d);

    let host_dot = run_lower(b_dot, cfg(EntryFp32Mode::Preserve, FloatContract::Exact, false));
    assert!(!has_op(&host_dot, |op| matches!(op, Op::Host(HostOp::Dot2Helper { .. }))));
    assert!(!has_op(&host_dot, |op| matches!(op, Op::Host(HostOp::FpHelper { .. }))));
    assert!(has_op(&host_dot, |op| matches!(op, Op::Fp(FpOp::Mul, _, _))));
    assert!(has_op(&host_dot, |op| matches!(op, Op::Fp(FpOp::Add, _, _))));
    assert!(has_op(&host_dot, |op| matches!(op, Op::Fp(FpOp::Sub, _, _))));
    assert!(has_op(&host_dot, |op| matches!(
        op,
        Op::Int(IntOp::And, args) if args.as_slice().iter().any(|&v| host_dot.module.values[v.index()].op == Op::Bits(0x7fff_7fff))
    )));
    assert!(has_op(&host_dot, |op| matches!(
        op,
        Op::Int(IntOp::Xor, args) if args.as_slice().iter().any(|&v| host_dot.module.values[v.index()].op == Op::Bits(0x8000_0000))
    )));
}

#[test]
fn half_packed_half_and_double_lowering() {
    // Emulated Half: Add -> HalfHelperOp::Add, Class(dyn) -> Class16, Cmp -> verified Ty::BOOL.
    let build_half = || {
        let mut b = base_build();
        let h0 = b.value(0, Ty::F16, Op::Input(Input::UserSgpr(0)));
        let h1 = b.value(0, Ty::F16, Op::Input(Input::UserSgpr(1)));
        let mask = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
        let m = fp_mode(Precision::Half);
        let sum = b.value(0, Ty::F16, Op::Fp(FpOp::Add, Args::new(&[h0, h1]), m));
        let cls = b.value(0, Ty::BOOL, Op::Fp(FpOp::Class, Args::new(&[h0, mask]), m));
        let cmp = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), Args::new(&[h0, h1]), m));
        sink_f16(&mut b, 0, sum);
        sink_bool(&mut b, 0, cls);
        sink_bool(&mut b, 0, cmp);
        (b, cmp)
    };

    let (b_emu, cmp_emu) = build_half();
    let host_emu = run_lower(b_emu, cfg(EntryFp32Mode::Preserve, FloatContract::Exact, false));
    assert!(has_op(&host_emu, |op| matches!(
        op,
        Op::Host(HostOp::FpHelper { kind: FpHelperKind::Half { op: HalfHelperOp::Add, .. }, .. })
    )));
    assert!(!has_op(&host_emu, |op| matches!(op, Op::Host(HostOp::FpHelper { kind: FpHelperKind::Class16, .. }))));
    assert!(has_op(&host_emu, |op| matches!(op, Op::Int(IntOp::Shl, _))));
    assert_eq!(host_emu.module.values[cmp_emu.index()].ty, Ty::BOOL);

    // Native Half under NvObservation keeps canonical Half Add/Cmp and lowers dynamic Class without Class16 helper.
    let (b_nat, _) = build_half();
    let host_nat = run_lower(b_nat, cfg(EntryFp32Mode::Preserve, FloatContract::NvObservation, true));
    assert!(has_op(&host_nat, |op| matches!(op, Op::Fp(FpOp::Add, _, m) if m.precision == Precision::Half)));
    assert!(has_op(&host_nat, |op| matches!(op, Op::Fp(FpOp::Cmp(CmpOp::Lt), _, m) if m.precision == Precision::Half)));
    assert!(!has_op(&host_nat, |op| matches!(
        op,
        Op::Host(HostOp::FpHelper { kind: FpHelperKind::Half { .. } | FpHelperKind::Class16, .. })
    )));

    // PackedHalf fast path (F16X2) under native_half + NvObservation.
    let mut b_pk_fast = base_build();
    let p0 = b_pk_fast.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(0)));
    let p1 = b_pk_fast.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(1)));
    let pk_add = b_pk_fast.value(0, Ty::F16X2, Op::Fp(FpOp::Add, Args::new(&[p0, p1]), fp_mode(Precision::PackedHalf)));
    sink_f16x2(&mut b_pk_fast, 0, pk_add);

    let host_pk_fast = run_lower(b_pk_fast, cfg(EntryFp32Mode::Preserve, FloatContract::NvObservation, true));
    assert!(has_op(&host_pk_fast, |op| matches!(op, Op::Fp(FpOp::Add, _, m) if m.precision == Precision::PackedHalf)));
    assert!(!has_op(&host_pk_fast, |op| matches!(op, Op::Host(HostOp::FpHelper { kind: FpHelperKind::Half { .. }, .. }))));

    // PackedHalf scalarization with negate_hi under emulated Exact.
    let mut b_pk_sc = base_build();
    let p0 = b_pk_sc.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(0)));
    let p1 = b_pk_sc.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(1)));
    let mut m_pk = fp_mode(Precision::PackedHalf);
    m_pk.negate_hi[0] = true;
    let pk_sc = b_pk_sc.value(0, Ty::F16X2, Op::Fp(FpOp::Add, Args::new(&[p0, p1]), m_pk));
    sink_f16x2(&mut b_pk_sc, 0, pk_sc);

    let host_pk_sc = run_lower(b_pk_sc, cfg(EntryFp32Mode::Preserve, FloatContract::Exact, false));
    assert_eq!(
        count_op(&host_pk_sc, |op| matches!(
            op,
            Op::Host(HostOp::FpHelper { kind: FpHelperKind::Half { op: HalfHelperOp::Add, .. }, .. })
        )),
        2
    );
    assert!(has_op(&host_pk_sc, |op| matches!(op, Op::Extract { index: 0, .. })));
    assert!(has_op(&host_pk_sc, |op| matches!(op, Op::Extract { index: 1, .. })));
    assert!(has_op(&host_pk_sc, |op| matches!(op, Op::Compose(_))));
    assert!(has_op(&host_pk_sc, |op| matches!(
        op,
        Op::Int(IntOp::Xor, args)
            if args.as_slice().iter().any(|&v| matches!(host_pk_sc.module.values[v.index()].op, Op::Bits(0x8000 | 0x8000_0000)))
    )));

    // Double: abs/neg lowered via Extract/Compose with ZERO U64 ops and had_f64_before_lower == true.
    let mut b_f64 = base_build();
    let d0 = b_f64.value(0, Ty::F64, Op::Input(Input::UserSgpr(0)));
    let d1 = b_f64.value(0, Ty::F64, Op::Input(Input::UserSgpr(1)));
    let mut m64 = fp_mode(Precision::Double);
    m64.absolute[0] = true;
    m64.negate[1] = true;
    m64.scale = Scale::Two;
    m64.clamp = true;
    let sum64 = b_f64.value(0, Ty::F64, Op::Fp(FpOp::Add, Args::new(&[d0, d1]), m64));
    let lo = b_f64.value(0, Ty::U32, Op::Extract { value: sum64, index: 0 });
    let hi = b_f64.value(0, Ty::U32, Op::Extract { value: sum64, index: 1 });
    let fold = b_f64.value(0, Ty::U32, Op::Int(IntOp::Xor, Args::new(&[lo, hi])));
    sink_u32(&mut b_f64, 0, fold);
    let old_len = b_f64.m.values.len();

    let host_f64 = run_lower(b_f64, cfg(EntryFp32Mode::Preserve, FloatContract::Exact, false));
    assert!(host_f64.lowering_meta.fp.had_f64_before_lower);
    assert!(host_f64.module.values.iter().all(|v| v.ty.scalar() != Some(Scalar::U64)));
    assert!(host_f64.module.values[old_len..].iter().any(|v| matches!(v.op, Op::Extract { .. })));
    assert!(host_f64.module.values[old_len..].iter().any(|v| matches!(v.op, Op::Compose(_))));
    assert!(has_op(&host_f64, |op| matches!(op, Op::Fp(FpOp::Add, _, m) if m.precision == Precision::Double)));
    assert!(has_op(&host_f64, |op| matches!(op, Op::Host(HostOp::Clamp01 { flush_subnorm: false, .. }))));
}

#[test]
fn dead_div_scale_neutralizes_and_live_div_scale_refuses() {
    let mut b_dead = base_build();
    let x = b_dead.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b_dead.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let dead_div = b_dead.value(
        0,
        Ty::F32,
        Op::Fp(FpOp::DivScale { numerator: true, flag: false }, Args::new(&[x, y, y]), fp_mode(Precision::Single)),
    );
    let live_add = b_dead.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), fp_mode(Precision::Single)));
    sink_f32(&mut b_dead, 0, live_add);

    let host_dead = run_lower(b_dead, cfg(EntryFp32Mode::Preserve, FloatContract::Exact, false));
    assert_eq!(host_dead.module.values[dead_div.index()].op, Op::Bits(0));

    let mut b_live = base_build();
    let x = b_live.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b_live.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let live_div = b_live.value(
        0,
        Ty::F32,
        Op::Fp(FpOp::DivScale { numerator: true, flag: false }, Args::new(&[x, y, y]), fp_mode(Precision::Single)),
    );
    sink_f32(&mut b_live, 0, live_div);

    let err = run_lower_result(b_live, cfg(EntryFp32Mode::Preserve, FloatContract::Exact, false)).unwrap_err();
    assert!(matches!(
        err,
        V2Error::Refused(Refusal { phase: Phase::Wave, pass: Some("post::fp_lower"), offset: Some(_), .. })
    ));
}

#[test]
fn end_to_end_three_pass_pipeline_composes_remaps_and_verifies() {
    let mut b = base_build();
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let cond = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let f_in = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let u_in = b.value(0, Ty::U32, Op::Bitcast(f_in));
    let k_arm = b.value(0, Ty::U32, Op::Bits(u64::from(2.0f32.to_bits())));
    let sel_u = b.value(0, Ty::U32, Op::Select { condition: cond, yes: u_in, no: k_arm });
    let f_sel = b.value(0, Ty::F32, Op::Bitcast(sel_u));
    let mut m = fp_mode(Precision::Single);
    m.legacy = true;
    m.scale = Scale::Two;
    m.clamp = true;
    let out = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[f_sel, f_in]), m));
    sink_f32(&mut b, 0, out);

    let initial_len = b.m.values.len();
    let mut host = host_of(b);
    host.lowering_meta.fp.contract = FloatContract::NvObservation;
    host.verify().unwrap();

    let (e, plan) = certified(EntryFp32Mode::FlushToZero);
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, initial_len);
    let mut obs = ();
    let mut runner = PassRunner::with_controls(&mut obs, 0, host.module.stage, true, None);

    let r1 = runner.run_host(&fp_facts::SPEC, 0, &mut host, |h| fp_facts::run(h, &ctx)).unwrap();
    let r2 = runner.run_host(&fp_home::SPEC, 0, &mut host, |h| fp_home::run(h, &ctx)).unwrap();
    let r3 = runner.run_host(&SPEC, 0, &mut host, |h| run(h, &ctx)).unwrap();

    let composed = r1.compose(&r2).unwrap().compose(&r3).unwrap();
    assert!(r1.is_identity());
    assert!(!r2.is_identity());
    assert!(!r3.is_identity());
    assert_eq!((composed.values.old_len(), composed.values.new_len()), (initial_len, host.module.values.len()));
    assert!(composed.blocks.is_identity());
    assert!(host.lowering_meta.fp.canonicalized);
    assert!(!host.lowering_meta.fp.had_f64_before_lower);
    assert!(host.module.values.iter().all(|v| v.ty.scalar() != Some(Scalar::F64)));
    host.verify().unwrap();
}

use super::*;
use crate::v2::certify::Execution;
use crate::v2::contracts::{Refusal, WaveLowering, WaveModel, WavePlan};
use crate::v2::ir::{
    FpHelperKind, HostFpSite, Input, IntRound, MixDst, MixSel, MixSrc, SysValue, Width,
};
use crate::v2::opt::post::fp_home;
use crate::v2::pass::PassRunner;
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::{Build, caps, lds_store, options};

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

fn default_site() -> HostFpSite {
    HostFpSite {
        flush_in: false,
        flush_out: false,
        scale: Scale::One,
        clamp: false,
        dx10: true,
        ieee: true,
    }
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

fn sink_u32(b: &mut Build, v: ValueId) {
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    b.effect(0, |a| lds_store(a, zero, v));
}

fn sink_f32(b: &mut Build, v: ValueId) {
    let u = b.value(0, Ty::U32, Op::Bitcast(v));
    sink_u32(b, u);
}

fn sink_f16(b: &mut Build, v: ValueId) {
    let hz = b.value(0, Ty::F16, Op::Bits(0));
    let pair = b.value(0, Ty::F16X2, Op::Compose(vec![v, hz]));
    let u = b.value(0, Ty::U32, Op::Bitcast(pair));
    sink_u32(b, u);
}

fn sink_f16x2(b: &mut Build, v: ValueId) {
    let u = b.value(0, Ty::U32, Op::Bitcast(v));
    sink_u32(b, u);
}

fn sink_bool(b: &mut Build, v: ValueId) {
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let u = b.value(0, Ty::U32, Op::Select { condition: v, yes: one, no: zero });
    sink_u32(b, u);
}

fn assert_refused(res: Result<(), V2Error>, expected: &'static str, label: &str) {
    match res {
        Err(V2Error::Refused(Refusal { obligation, .. })) => {
            assert_eq!(obligation, expected, "{label}: unexpected refusal obligation");
        }
        other => panic!("{label}: expected refusal {expected:?}, got {other:?}"),
    }
}

#[test]
fn h12_rejects_every_unlowered_fp_modifier_when_canonicalized() {
    let cases: [(&str, fn(&mut FpMode)); 7] = [
        ("absolute[0]", |m| m.absolute[0] = true),
        ("negate[1]", |m| m.negate[1] = true),
        ("scale=Two", |m| m.scale = Scale::Two),
        ("clamp", |m| m.clamp = true),
        ("legacy", |m| m.legacy = true),
        ("flush_input", |m| m.flush_input = true),
        ("flush_output", |m| m.flush_output = true),
    ];

    for (name, edit) in cases {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        let mut m = fp_mode(Precision::Single);
        edit(&mut m);
        // Mul is valid with legacy=true under Module::verify so all 7 cases isolate H12.
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, y]), m));
        sink_f32(&mut b, r);

        let mut host = host_of(b);
        host.lowering_meta.fp.canonicalized = false;
        host.verify().unwrap_or_else(|e| panic!("{name} uncanonicalized should pass: {e:?}"));

        host.lowering_meta.fp.canonicalized = true;
        assert_refused(host.verify(), "non-canonical fp mode after fp canonicalization", name);
    }
}

#[test]
fn h12_rejects_unlowered_cvt_modifiers_when_canonicalized() {
    let cases: [(&str, fn(&mut FpMode)); 4] = [
        ("cvt clamp", |m| m.clamp = true),
        ("cvt flush_input", |m| m.flush_input = true),
        ("cvt flush_output", |m| m.flush_output = true),
        ("cvt scale", |m| m.scale = Scale::Half),
    ];

    for (name, edit) in cases {
        let mut b = base_build();
        let h = b.value(0, Ty::F16, Op::Input(Input::UserSgpr(0)));
        let mut m = fp_mode(Precision::Single);
        edit(&mut m);
        let r = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[h]), m));
        sink_f32(&mut b, r);

        let mut host = host_of(b);
        host.lowering_meta.fp.canonicalized = false;
        host.verify().unwrap_or_else(|e| panic!("{name} uncanonicalized should pass: {e:?}"));

        host.lowering_meta.fp.canonicalized = true;
        assert_refused(host.verify(), "non-canonical fp mode after fp canonicalization", name);
    }
}

#[test]
fn h12_rejects_spurious_f64_and_allows_legitimate_f64() {
    let mut b = base_build();
    let d = b.value(0, Ty::F64, Op::Bits(0));
    let lo = b.value(0, Ty::U32, Op::Extract { value: d, index: 0 });
    sink_u32(&mut b, lo);

    let mut host = host_of(b);
    host.lowering_meta.fp.had_f64_before_lower = false;
    host.lowering_meta.fp.canonicalized = false;
    host.verify().unwrap();

    host.lowering_meta.fp.canonicalized = true;
    assert_refused(host.verify(), "spurious f64 introduced during host lowering", "spurious f64");

    host.lowering_meta.fp.had_f64_before_lower = true;
    host.verify().unwrap();
}

#[test]
fn h12_rejects_malformed_fp_host_ops() {
    // 1. HostOp::Ftz32 on Ty::F16 fails verify.
    let mut b_ftz = base_build();
    let h = b_ftz.value(0, Ty::F16, Op::Input(Input::UserSgpr(0)));
    let bad_ftz = b_ftz.value(0, Ty::F16, Op::Host(HostOp::Ftz32 { value: h, inline: false, pos_zero: false, nonneg: false }));
    sink_f16(&mut b_ftz, bad_ftz);
    assert!(matches!(host_of(b_ftz).verify(), Err(V2Error::Invalid(_))));

    // 2. HostOp::Clamp01 { flush_subnorm: true } on Ty::F16 fails verify; flush_subnorm: false passes.
    let mut b_clamp = base_build();
    let h = b_clamp.value(0, Ty::F16, Op::Input(Input::UserSgpr(0)));
    let clamp = b_clamp.value(0, Ty::F16, Op::Host(HostOp::Clamp01 { value: h, dx10: true, flush_subnorm: true }));
    sink_f16(&mut b_clamp, clamp);
    let mut host_clamp = host_of(b_clamp);
    assert!(matches!(host_clamp.verify(), Err(V2Error::Invalid(_))));
    host_clamp.module.values[clamp.index()].op =
        Op::Host(HostOp::Clamp01 { value: h, dx10: true, flush_subnorm: false });
    host_clamp.verify().unwrap();

    // 3. FpHelperKind::LegacyMul with wrong arity (1 arg instead of 2) fails verify.
    let mut b_arity = base_build();
    let f = b_arity.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let bad_leg = b_arity.value(
        0,
        Ty::F32,
        Op::Host(HostOp::FpHelper { kind: FpHelperKind::LegacyMul(default_site()), args: Args::new(&[f]) }),
    );
    sink_f32(&mut b_arity, bad_leg);
    assert!(matches!(host_of(b_arity).verify(), Err(V2Error::Invalid(_))));

    // 4. FpHelperKind::Rcp32 with wrong operand type (Ty::U32 instead of Ty::F32) fails verify.
    let mut b_rcp = base_build();
    let u = b_rcp.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let bad_rcp = b_rcp.value(
        0,
        Ty::F32,
        Op::Host(HostOp::FpHelper { kind: FpHelperKind::Rcp32, args: Args::new(&[u]) }),
    );
    sink_f32(&mut b_rcp, bad_rcp);
    assert!(matches!(host_of(b_rcp).verify(), Err(V2Error::Invalid(_))));

    // 5. Dot2Helper with Ty::F32 instead of Ty::F16X2 for operand `a` fails verify.
    let mut b_dot = base_build();
    let f = b_dot.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let p = b_dot.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(1)));
    let bad_dot = b_dot.value(
        0,
        Ty::F32,
        Op::Host(HostOp::Dot2Helper { site: default_site(), flush_half: false, a: f, b: p, acc: f }),
    );
    sink_f32(&mut b_dot, bad_dot);
    assert!(matches!(host_of(b_dot).verify(), Err(V2Error::Invalid(_))));
}

fn build_zero_f64_stress_module() -> Build {
    let mut b = base_build();
    let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let z = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
    let u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(3)));
    let h0 = b.value(0, Ty::F16, Op::Input(Input::UserSgpr(4)));
    let h1 = b.value(0, Ty::F16, Op::Input(Input::UserSgpr(5)));
    let h2 = b.value(0, Ty::F16, Op::Input(Input::UserSgpr(6)));
    let p0 = b.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(7)));
    let p1 = b.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(8)));
    let k_nan = b.value(0, Ty::U32, Op::Bits(0x003));

    let mut m32 = fp_mode(Precision::Single);
    m32.flush_input = true;
    m32.flush_output = true;
    let mut m32_mod = m32;
    m32_mod.absolute[0] = true;
    m32_mod.negate[1] = true;
    m32_mod.scale = Scale::Two;
    m32_mod.clamp = true;
    let mut m32_leg = m32;
    m32_leg.legacy = true;

    let v_add = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, y]), m32_mod));
    let v_mad = b.value(0, Ty::F32, Op::Fp(FpOp::Mad, Args::new(&[x, y, z]), m32));
    let v_lmul = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, y]), m32_leg));
    let v_lmad = b.value(0, Ty::F32, Op::Fp(FpOp::Mad, Args::new(&[x, y, z]), m32_leg));
    let v_cube = b.value(0, Ty::F32, Op::Fp(FpOp::CubeSc, Args::new(&[x, y, z]), m32));
    let v_cls_c = b.value(0, Ty::BOOL, Op::Fp(FpOp::Class, Args::new(&[x, k_nan]), m32));
    let v_cls_d = b.value(0, Ty::BOOL, Op::Fp(FpOp::Class, Args::new(&[x, u]), m32));
    let v_rcp = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[x]), m32));
    let v_log2 = b.value(0, Ty::F32, Op::Fp(FpOp::Log2, Args::new(&[x]), m32));
    let v_sin = b.value(0, Ty::F32, Op::Fp(FpOp::Sin, Args::new(&[x]), m32));
    let v_cmp = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), Args::new(&[x, y]), m32));
    let v_min3 = b.value(0, Ty::F32, Op::Fp(FpOp::Min3, Args::new(&[x, y, z]), m32));
    let v_med3 = b.value(0, Ty::F32, Op::Fp(FpOp::Med3, Args::new(&[x, y, z]), m32));

    let sel_f32 = MixSel { src: [MixSrc::F32, MixSrc::Lo16, MixSrc::Hi16], dst: MixDst::F32, flush_half: true };
    let sel_lo16 = MixSel { src: [MixSrc::F32, MixSrc::Lo16, MixSrc::F32], dst: MixDst::Lo16, flush_half: true };
    let v_mix_f32 = b.value(0, Ty::F32, Op::Fp(FpOp::FmaMix(sel_f32), Args::new(&[x, u, u]), m32));
    let v_mix_lo16 = b.value(0, Ty::F16, Op::Fp(FpOp::FmaMix(sel_lo16), Args::new(&[x, u, z]), m32));
    let v_dot2 = b.value(0, Ty::F32, Op::Fp(FpOp::Dot2 { flush_half: true }, Args::new(&[p0, p1, z]), m32));

    let mut m16 = fp_mode(Precision::Half);
    m16.flush_input = true;
    m16.flush_output = true;
    let mut m16_mod = m16;
    m16_mod.absolute[0] = true;
    m16_mod.negate[1] = true;
    m16_mod.clamp = true;
    let v_h_add = b.value(0, Ty::F16, Op::Fp(FpOp::Add, Args::new(&[h0, h1]), m16_mod));
    let v_h_fma = b.value(0, Ty::F16, Op::Fp(FpOp::Fma, Args::new(&[h0, h1, h2]), m16));
    let v_h_cmp = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Ge), Args::new(&[h0, h1]), m16));

    let mut mpk = fp_mode(Precision::PackedHalf);
    mpk.negate_hi[0] = true;
    mpk.clamp = true;
    let v_pk_add = b.value(0, Ty::F16X2, Op::Fp(FpOp::Add, Args::new(&[p0, p1]), mpk));

    let v_hbits = b.value(0, Ty::F32, Op::Cvt(CvtOp::FromHalfBits, Args::new(&[u]), fp_mode(Precision::Single)));
    let v_h2f = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[h0]), m32));
    let v_f2h = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[x]), m16));
    let v_to_i = b.value(
        0,
        Ty::U32,
        Op::Cvt(CvtOp::ToInt { signed: true, round: IntRound::Trunc }, Args::new(&[x]), m32),
    );
    let v_from_i = b.value(
        0,
        Ty::F32,
        Op::Cvt(CvtOp::FromInt { signed: false }, Args::new(&[u]), fp_mode(Precision::Single)),
    );
    let v_pkrtz = b.value(0, Ty::F16X2, Op::Cvt(CvtOp::PackRtz, Args::new(&[x, y]), m16));

    for v in [v_add, v_mad, v_lmul, v_lmad, v_cube, v_rcp, v_log2, v_sin, v_min3, v_med3, v_mix_f32, v_dot2, v_hbits, v_h2f, v_from_i] {
        sink_f32(&mut b, v);
    }
    for v in [v_mix_lo16, v_h_add, v_h_fma, v_f2h] {
        sink_f16(&mut b, v);
    }
    for v in [v_pk_add, v_pkrtz] {
        sink_f16x2(&mut b, v);
    }
    for v in [v_cls_c, v_cls_d, v_cmp, v_h_cmp] {
        sink_bool(&mut b, v);
    }
    sink_u32(&mut b, v_to_i);
    b
}

#[test]
fn h12_zero_spurious_f64_stress_across_contracts_and_native_half() {
    for contract in [FloatContract::Exact, FloatContract::NvObservation] {
        for native_half in [false, true] {
            let b = build_zero_f64_stress_module();
            let initial_len = b.m.values.len();
            let mut host = host_of(b);
            host.verify().unwrap();

            let (e, plan) = certified(EntryFp32Mode::FlushToZero);
            let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, initial_len);
            let mut obs = ();
            let mut runner = PassRunner::with_controls(&mut obs, 0, host.module.stage, true, None);
            let lower_cfg = FpLowerConfig {
                entry_mode: EntryFp32Mode::FlushToZero,
                contract,
                native_half,
                radv_aco_exact: false,
                half_rounding: false,
            };

            runner.run_host(&fp_facts::SPEC, 0, &mut host, |h| fp_facts::run_with_contract(h, &ctx, contract)).unwrap();
            runner.run_host(&fp_home::SPEC, 0, &mut host, |h| fp_home::run(h, &ctx)).unwrap();
            runner.run_host(&SPEC, 0, &mut host, |h| run_with_config(h, &ctx, lower_cfg, None)).unwrap();

            assert!(!host.lowering_meta.fp.had_f64_before_lower, "{contract:?} native_half={native_half}");
            assert!(host.lowering_meta.fp.canonicalized, "{contract:?} native_half={native_half}");
            assert!(
                host.module.values.iter().all(|v| v.ty.scalar() != Some(Scalar::F64)),
                "{contract:?} native_half={native_half}: spurious F64 found"
            );
            assert!(host.verify().is_ok(), "{contract:?} native_half={native_half}: verify failed");
        }
    }
}

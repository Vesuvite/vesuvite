use super::lattice::{B16, B32, B60, FINITE, GE_M30, GE_ONE, NONNEG, NONPOS, NONZERO, NOT_NAN, SMALL, UNIT};
use super::solve::value_facts;
use super::*;
use crate::HwStage;
use crate::v2::certify::{EntryFp32Mode, Execution};
use crate::v2::cfg::{Block, BlockId, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{WaveLowering, WaveModel, WavePlan};
use crate::v2::ir::{
    AccessRole, Address, Args, CmpOp, CodeConsts, CompType, CvtOp, DescKind, EffectId, ExecMask,
    FpMode, FxMap, HostOp, Input, IntOp, IntRound, Interface, MemAccess, MemFlags, MemOp,
    MemSpace, MixDst, MixSel, MixSrc, NanPolicy, OriginKey, Rounding, Scale, ShuffleKind,
    SysValue, Ty, Value, ViewKey, Width,
};
use crate::v2::pass::PassRunner;
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::{Build, caps, lds_store, options};

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

fn fp_mode() -> FpMode {
    FpMode {
        precision: Precision::Single,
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

fn ids(a: &[u32]) -> Args {
    Args::new(&a.iter().map(|&i| ValueId(i)).collect::<Vec<_>>())
}

fn fp_with(fop: FpOp, a: &[u32], edit: impl FnOnce(&mut FpMode)) -> Op {
    let mut m = fp_mode();
    edit(&mut m);
    Op::Fp(fop, ids(a), m)
}

fn fp(fop: FpOp, a: &[u32]) -> Op {
    fp_with(fop, a, |_| {})
}

fn legacy(fop: FpOp, a: &[u32]) -> Op {
    fp_with(fop, a, |m| m.legacy = true)
}

fn val(ty: Ty, op: Op) -> Value {
    Value { offset: 0, ty, op, guard: None }
}

fn k(x: f32) -> Value {
    val(Ty::F32, Op::Bits(u64::from(x.to_bits())))
}

fn kw(w: u32) -> Value {
    val(Ty::F32, Op::Bits(u64::from(w)))
}

fn raw_module(values: Vec<Value>) -> Module {
    let body = (0..values.len() as u32).map(ValueId).collect();
    Module {
        stage: HwStage::Cs,
        guest: Width::W32,
        entry: BlockId(0),
        workgroup_size: Some([32, 1, 1]),
        blocks: vec![Block::new(ExecMask(ValueId(0)), body, Terminator::Return)],
        values,
        regions: vec![StructuredNode::Return(BlockId(0))],
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    }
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

fn certified_with_fp32_mode(mode: EntryFp32Mode) -> (Execution, WavePlan) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    b.effect(0, |a| lds_store(a, lid, lid));
    b.m.lds_bytes = 128;
    let plan = WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, true))).unwrap());
    let mut e = plan.execution().clone();
    e.fp32_mode = mode;
    (e, plan)
}

fn base_build() -> Build {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    b.effect(0, |a| lds_store(a, zero, lid));
    b.m.lds_bytes = 128;
    b
}

#[test]
fn populates_host_fp_mode_for_entry_modes_and_contracts() {
    for entry_mode in [EntryFp32Mode::Unconstrained, EntryFp32Mode::FlushToZero, EntryFp32Mode::Preserve] {
        let (e, plan) = certified_with_fp32_mode(entry_mode);
        for contract in [FloatContract::Exact, FloatContract::NvObservation] {
            let b = base_build();
            let guest_values = b.m.values.len();
            let mut host = host_of(b);
            host.lowering_meta.fp.canonicalized = true;
            let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, guest_values);
            let remap = run_with_contract(&mut host, &ctx, contract).unwrap();
            assert!(remap.is_identity());
            assert_eq!(
                host.lowering_meta.fp,
                HostFpMode {
                    entry_mode,
                    contract,
                    canonicalized: false,
                    had_f64_before_lower: false,
                }
            );
        }
    }

    let (e, plan) = certified_with_fp32_mode(EntryFp32Mode::FlushToZero);
    let b = base_build();
    let guest_values = b.m.values.len();
    let mut host = host_of(b);
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    run(&mut host, &ctx).unwrap();
    assert_eq!(host.lowering_meta.fp.contract, FloatContract::Exact);
    assert_eq!(host.lowering_meta.fp.entry_mode, EntryFp32Mode::FlushToZero);

    host.lowering_meta.fp.contract = FloatContract::NvObservation;
    run(&mut host, &ctx).unwrap();
    assert_eq!(host.lowering_meta.fp.contract, FloatContract::NvObservation);
    assert!(!host.lowering_meta.fp.canonicalized);
}

#[test]
fn had_f64_before_lower_detects_scalar_and_vector_f64_only() {
    let (e, plan) = certified_with_fp32_mode(EntryFp32Mode::Preserve);

    let mut scalar_f64 = base_build();
    scalar_f64.value(0, Ty::F64, Op::Bits(0));
    scalar_f64.m.verify().unwrap();
    assert!(module_has_f64(&scalar_f64.m));
    let n = scalar_f64.m.values.len();
    let mut host = host_of(scalar_f64);
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, n);
    run_with_contract(&mut host, &ctx, FloatContract::NvObservation).unwrap();
    assert!(host.lowering_meta.fp.had_f64_before_lower);
    assert!(!host.lowering_meta.fp.canonicalized);

    let mut vec_f64 = base_build();
    vec_f64.value(0, Ty::V(Scalar::F64, 2), Op::Bits(0));
    vec_f64.m.verify().unwrap();
    assert!(module_has_f64(&vec_f64.m));
    let n = vec_f64.m.values.len();
    let mut host = host_of(vec_f64);
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, n);
    run(&mut host, &ctx).unwrap();
    assert!(host.lowering_meta.fp.had_f64_before_lower);
    assert!(!host.lowering_meta.fp.canonicalized);

    let mut non_f64 = base_build();
    non_f64.value(0, Ty::F32, Op::Bits(0));
    non_f64.value(0, Ty::F16, Op::Bits(0));
    non_f64.value(0, Ty::U32, Op::Bits(0));
    non_f64.m.verify().unwrap();
    assert!(!module_has_f64(&non_f64.m));
    let n = non_f64.m.values.len();
    let mut host = host_of(non_f64);
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, n);
    run(&mut host, &ctx).unwrap();
    assert!(!host.lowering_meta.fp.had_f64_before_lower);
    assert!(!host.lowering_meta.fp.canonicalized);
}

#[test]
fn nv_float_lattice_propagation_and_exact_vs_nv_observation() {
    let unorm_load = Op::Mem(Box::new(MemAccess {
        after: EffectId(ValueId(1)),
        op: MemOp::Load,
        space: MemSpace::Buffer,
        descriptor: None,
        sampler: None,
        address: Address::None,
        data: Args::new(&[]),
        result: Some(Ty::F32),
        format: Some(50),
        dmask: 1,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: Some(ViewKey {
            origin: OriginKey::Heap,
            kind: DescKind::TypedBuffer,
            comp: CompType::Unorm,
            role: AccessRole::Read,
        }),
    }));
    let code_const_load = Op::Mem(Box::new(MemAccess {
        after: EffectId(ValueId(1)),
        op: MemOp::Load,
        space: MemSpace::CodeConst,
        descriptor: None,
        sampler: None,
        address: Address::Offset { index: None, offset: None, soffset: None, constant: 0 },
        data: Args::new(&[]),
        result: Some(Ty::F32),
        format: None,
        dmask: 1,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }));
    let e0 = EdgeId { from: BlockId(0), successor: 0 };
    let e1 = EdgeId { from: BlockId(0), successor: 1 };
    let mut values = vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::Effect, Op::EntryEffect),
        val(Ty::F32, Op::Input(Input::UserSgpr(0))),
        k(0.0),
        k(1.0),
        k(1.0e-4),
        val(Ty::F32, fp_with(FpOp::Add, &[2, 2], |m| m.clamp = true)),
        val(Ty::F32, fp_with(FpOp::Add, &[2, 2], |m| {
            m.clamp = true;
            m.dx10_clamp = false;
        })),
        val(Ty::F32, fp_with(FpOp::Add, &[2, 2], |m| m.clamp = true)),
        val(Ty::F32, fp(FpOp::Mad, &[6, 6, 5])),
        val(Ty::F32, fp(FpOp::Rsq, &[9])),
        val(Ty::F32, legacy(FpOp::Mul, &[9, 10])),
        val(Ty::F32, Op::Phi(vec![(e0, ValueId(3)), (e1, ValueId(13))])),
        val(Ty::F32, fp(FpOp::Mul, &[12, 6])),
        val(Ty::F32, Op::Phi(vec![(e0, ValueId(3)), (e1, ValueId(15))])),
        val(Ty::F32, fp(FpOp::Add, &[14, 4])),
        val(Ty::Effect, unorm_load),
        val(Ty::F32, Op::Loaded(EffectId(ValueId(16)))),
        val(Ty::Effect, code_const_load),
        val(Ty::F32, Op::Loaded(EffectId(ValueId(18)))),
        val(Ty::F32, legacy(FpOp::Mul, &[17, 19])),
        kw(0x7fc0_0000),
        kw(0x7f80_0000),
        val(Ty::F32, Op::Cvt(CvtOp::FromInt { signed: true }, ids(&[2]), fp_mode())),
        val(Ty::F32, legacy(FpOp::Mul, &[12, 23])),
    ];
    values[8].guard = Some(ExecMask(ValueId(0)));
    let mut m = raw_module(values);
    m.code_consts =
        Some(CodeConsts { base: 0, words: vec![1.0f32.to_bits(), 2.5f32.to_bits()].into_boxed_slice() });

    let f = value_facts(&m);
    assert_eq!(f[6] & (FINITE | UNIT | NONNEG), FINITE | UNIT | NONNEG);
    assert_eq!(f[7] & FINITE, 0);
    assert_eq!(f[8] & FINITE, 0);
    assert_eq!(f[9] & (FINITE | NONZERO), FINITE | NONZERO);
    assert_eq!(f[10] & FINITE, FINITE);
    assert_ne!(f[12] & FINITE, 0);
    assert_eq!(f[14] & FINITE, 0);
    assert_eq!(f[17] & (FINITE | UNIT | NONNEG), FINITE | UNIT | NONNEG);
    assert_ne!(f[19] & (B16 | SMALL), 0);
    assert_eq!(f[21] & (FINITE | NONZERO), 0);
    assert_eq!(f[22] & (FINITE | NONZERO), 0);
    assert_eq!(f[23] & (FINITE | NONZERO), FINITE);

    let nv = analyze_nv_float(&m, FloatContract::NvObservation);
    assert!(nv.relaxed());
    assert_eq!(nv.legacy_zero_tests(ValueId(11)), [false, false]);
    assert_eq!(nv.legacy_zero_tests(ValueId(20)), [false, false]);
    assert_eq!(nv.legacy_zero_tests(ValueId(24)), [false, false]);
    assert_eq!(nv.legacy_zero_tests(ValueId(999)), [true, true]);
    assert!(!nv.legacy_sign_only(ValueId(999)));

    let exact = analyze_nv_float(&m, FloatContract::Exact);
    assert!(!exact.relaxed());
    assert_eq!(exact.legacy_zero_tests(ValueId(11)), [true, true]);
    assert_eq!(exact.legacy_zero_tests(ValueId(20)), [true, true]);
    assert!(!exact.legacy_sign_only(ValueId(11)));
}

#[test]
fn legacy_sign_only_4a_and_zero_tests_4b_and_absorbed_muls() {
    let dx10_clamp = |m: &mut FpMode| {
        m.legacy = true;
        m.clamp = true;
        m.dx10_clamp = true;
    };
    let no_dx10_clamp = |m: &mut FpMode| {
        m.legacy = true;
        m.clamp = true;
        m.dx10_clamp = false;
    };
    let values = vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::F32, Op::Input(Input::UserSgpr(0))),
        val(Ty::F32, Op::Input(Input::UserSgpr(1))),
        k(0.0),
        k(1.5),
        k(0.5),
        k(-1.0),
        val(Ty::F32, fp(FpOp::Rsq, &[3])),
        val(Ty::F32, legacy(FpOp::Mul, &[3, 7])),
        val(Ty::F32, legacy(FpOp::Mul, &[1, 1])),
        val(Ty::F32, legacy(FpOp::Mul, &[4, 1])),
        val(Ty::F32, fp(FpOp::Rcp, &[10])),
        val(Ty::F32, legacy(FpOp::Mul, &[1, 4])),
        val(Ty::F32, fp(FpOp::Rcp, &[12])),
        val(Ty::F32, legacy(FpOp::Mul, &[4, 1])),
        val(Ty::F32, fp(FpOp::Exp2, &[14])),
        val(Ty::F32, legacy(FpOp::Mad, &[4, 1, 4])),
        val(Ty::F32, fp(FpOp::Rcp, &[16])),
        val(Ty::F32, fp_with(FpOp::Mul, &[11, 13], dx10_clamp)),
        val(Ty::BOOL, fp(FpOp::Cmp(CmpOp::Gt), &[18, 3])),
        val(Ty::F32, fp_with(FpOp::Mul, &[11, 13], dx10_clamp)),
        val(Ty::F32, fp(FpOp::Rcp, &[20])),
        val(Ty::F32, fp_with(FpOp::Mul, &[11, 13], no_dx10_clamp)),
        val(Ty::F32, legacy(FpOp::Mul, &[11, 13])),
        val(Ty::F32, fp(FpOp::Max, &[23, 5])),
        val(Ty::F32, legacy(FpOp::Mul, &[11, 13])),
        val(Ty::F32, fp(FpOp::Max, &[25, 6])),
        // v27..v32: NOT_NAN Inf-producing factors feeding Cmp(Ge) get LEVER_4B; possibly-NaN Inf factors do not.
        val(Ty::F32, fp(FpOp::Max, &[11, 3])),
        val(Ty::F32, fp(FpOp::Min, &[13, 3])),
        val(Ty::F32, legacy(FpOp::Mul, &[27, 28])),
        val(Ty::BOOL, fp(FpOp::Cmp(CmpOp::Ge), &[29, 3])),
        val(Ty::F32, legacy(FpOp::Mul, &[11, 13])),
        val(Ty::BOOL, fp(FpOp::Cmp(CmpOp::Ge), &[31, 3])),
    ];
    let d = NvFloat::of_module(&raw_module(values));

    assert_eq!(d.legacy_zero_tests(ValueId(8)), [true, false]);
    assert!(!d.legacy_sign_only(ValueId(8)));
    assert_eq!(d.legacy_zero_tests(ValueId(9)), [false, false]);
    assert!(!d.legacy_sign_only(ValueId(9)));

    assert!(d.legacy_sign_only(ValueId(10)));
    assert_eq!(d.legacy_zero_tests(ValueId(10)), [false, true]);
    assert!(d.legacy_sign_only(ValueId(12)));
    assert_eq!(d.legacy_zero_tests(ValueId(12)), [true, false]);

    assert_eq!(d.legacy_zero_tests(ValueId(14)), [false, false]);
    assert!(!d.legacy_sign_only(ValueId(14)));
    assert_eq!(d.legacy_zero_tests(ValueId(16)), [false, false]);
    assert!(!d.legacy_sign_only(ValueId(16)));

    assert_eq!(d.legacy_zero_tests(ValueId(18)), [false, false]);
    assert!(!d.legacy_sign_only(ValueId(18)));
    assert!(d.legacy_sign_only(ValueId(20)));
    assert_eq!(d.legacy_zero_tests(ValueId(20)), [true, true]);
    assert!(!d.legacy_sign_only(ValueId(22)));
    assert_eq!(d.legacy_zero_tests(ValueId(22)), [true, true]);

    assert_eq!(d.legacy_zero_tests(ValueId(23)), [false, false]);
    assert!(!d.legacy_sign_only(ValueId(23)));
    assert!(!d.legacy_sign_only(ValueId(25)));
    assert_eq!(d.legacy_zero_tests(ValueId(25)), [true, true]);
    assert!(!d.legacy_sign_only(ValueId(29)));
    assert_eq!(d.legacy_zero_tests(ValueId(29)), [true, true]);
    assert!(d.legacy_lever_4b(ValueId(29)));
    assert!(!d.legacy_lever_4b(ValueId(31)), "possibly-NaN inputs must not take LEVER_4B");
}

#[test]
fn host_broadcast_and_shuffle_propagate_facts_and_absorption() {
    let values = vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::F32, Op::Input(Input::UserSgpr(0))),
        val(Ty::F32, Op::Input(Input::UserSgpr(1))),
        val(Ty::U32, Op::Bits(0)),
        val(Ty::F32, fp_with(FpOp::Add, &[1, 1], |m| m.clamp = true)),
        k(0.5),
        val(Ty::F32, Op::Host(HostOp::SubgroupBroadcast { value: ValueId(4), lane: ValueId(3) })),
        val(
            Ty::F32,
            Op::Host(HostOp::Shuffle { kind: ShuffleKind::Xor, value: ValueId(5), lane: ValueId(3) }),
        ),
        val(Ty::F32, legacy(FpOp::Mul, &[6, 7])),
        val(Ty::F32, legacy(FpOp::Mul, &[1, 2])),
        val(Ty::F32, Op::Host(HostOp::SubgroupBroadcast { value: ValueId(9), lane: ValueId(3) })),
        val(
            Ty::F32,
            Op::Host(HostOp::Shuffle { kind: ShuffleKind::Idx, value: ValueId(10), lane: ValueId(3) }),
        ),
        val(Ty::F32, fp(FpOp::Max, &[11, 5])),
    ];
    let m = raw_module(values);
    let f = value_facts(&m);
    assert_eq!(f[6] & (FINITE | UNIT | NONNEG), FINITE | UNIT | NONNEG);
    assert_eq!(f[7] & (FINITE | NONZERO | UNIT | NONNEG), FINITE | NONZERO | UNIT | NONNEG);

    let d = NvFloat::of_module(&m);
    assert_eq!(d.legacy_zero_tests(ValueId(8)), [false, false]);
    assert_eq!(d.legacy_zero_tests(ValueId(11)), [true, true]);
    assert_eq!(d.legacy_zero_tests(ValueId(9)), [false, false]);
    assert!(!d.legacy_sign_only(ValueId(9)));
}

#[test]
fn pass_runner_runs_spec_and_verifies_host_module() {
    let mut b = base_build();
    let lane = b.value(0, Ty::U32, Op::Bits(0));
    let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let half = b.value(0, Ty::F32, Op::Bits(u64::from(0.5f32.to_bits())));
    let bcast = b.value(0, Ty::F32, Op::Host(HostOp::SubgroupBroadcast { value: half, lane }));
    let shfl = b.value(
        0,
        Ty::F32,
        Op::Host(HostOp::Shuffle { kind: ShuffleKind::Xor, value: bcast, lane }),
    );
    let prod = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, shfl]), fp_mode()));
    let prod_u32 = b.value(0, Ty::U32, Op::Bitcast(prod));
    b.effect(0, |a| lds_store(a, lane, prod_u32));
    b.m.verify().unwrap();

    let guest_values = b.m.values.len();
    let mut host = host_of(b);
    host.lowering_meta.fp.contract = FloatContract::NvObservation;
    let (e, plan) = certified_with_fp32_mode(EntryFp32Mode::FlushToZero);
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, guest_values);

    let mut obs = ();
    let mut runner = PassRunner::new(&mut obs, 0, host.module.stage);
    let remap = runner.run_host(&SPEC, 0, &mut host, |h| run(h, &ctx)).unwrap();
    assert!(remap.is_identity());
    host.verify().unwrap();
    assert_eq!(
        host.lowering_meta.fp,
        HostFpMode {
            entry_mode: EntryFp32Mode::FlushToZero,
            contract: FloatContract::NvObservation,
            canonicalized: false,
            had_f64_before_lower: false,
        }
    );
}

#[test]
fn nv_float_fact_queries_and_exact_contract() {
    let values = vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::F32, Op::Input(Input::UserSgpr(0))),
        k(1.0),
        k(0.0),
        k(1.0e20),
        val(Ty::F32, fp(FpOp::Max, &[1, 3])),
        val(Ty::F32, fp(FpOp::Exp2, &[5])),
    ];
    let m = raw_module(values);
    let nv = analyze_nv_float(&m, FloatContract::NvObservation);
    assert!(!nv.is_known_nonzero(ValueId(1)));
    assert!(!nv.is_known_finite(ValueId(1)));
    assert!(!nv.is_known_b60(ValueId(1)));

    assert!(nv.is_known_nonzero(ValueId(2)));
    assert!(nv.is_known_finite(ValueId(2)));
    assert!(nv.is_known_b60(ValueId(2)));

    assert!(!nv.is_known_nonzero(ValueId(3)));
    assert!(nv.is_known_finite(ValueId(3)));
    assert!(nv.is_known_b60(ValueId(3)));

    assert!(nv.is_known_nonzero(ValueId(4)));
    assert!(nv.is_known_finite(ValueId(4)));
    assert!(!nv.is_known_b60(ValueId(4)));

    assert!(nv.is_known_nonzero(ValueId(6)));
    assert!(!nv.is_known_finite(ValueId(6)));
    assert!(!nv.is_known_b60(ValueId(6)));

    assert!(!nv.is_known_nonzero(ValueId(999)));
    assert!(!nv.is_known_finite(ValueId(999)));
    assert!(!nv.is_known_b60(ValueId(999)));

    let exact = analyze_nv_float(&m, FloatContract::Exact);
    assert!(!exact.is_known_nonzero(ValueId(2)));
    assert!(!exact.is_known_finite(ValueId(2)));
    assert!(!exact.is_known_b60(ValueId(2)));
}

#[test]
fn cvt_float_from_half_bits_cube_id_fma_mix_and_exp2_facts() {
    let mut m_clamp = fp_mode();
    m_clamp.clamp = true;
    let mut m_flush = fp_mode();
    m_flush.flush_input = true;
    let mut m_scale4 = fp_mode();
    m_scale4.scale = Scale::Four;
    let mix_f32_h = MixSel {
        src: [MixSrc::F32, MixSrc::Lo16, MixSrc::Hi16],
        dst: MixDst::F32,
        flush_half: false,
    };
    let mix_sq = MixSel {
        src: [MixSrc::F32, MixSrc::F32, MixSrc::Lo16],
        dst: MixDst::F32,
        flush_half: false,
    };
    let mix_all_f32 = MixSel {
        src: [MixSrc::F32, MixSrc::F32, MixSrc::F32],
        dst: MixDst::F32,
        flush_half: false,
    };
    let values = vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::F32, Op::Input(Input::UserSgpr(0))),
        k(2.0),
        val(Ty::F16, Op::Bits(0x3c00)),
        val(Ty::F16, Op::Bits(0x0001)),
        val(Ty::U32, Op::Bits(0x4000_3c00)),
        val(Ty::U32, Op::Bits(0x0001)),
        val(Ty::U32, Op::Bits(0x7e00)),
        val(Ty::F32, Op::Cvt(CvtOp::Float, ids(&[2]), m_clamp)),
        val(Ty::F32, Op::Cvt(CvtOp::Float, ids(&[3]), fp_mode())),
        val(Ty::F32, Op::Cvt(CvtOp::Float, ids(&[4]), fp_mode())),
        val(Ty::F32, Op::Cvt(CvtOp::Float, ids(&[4]), m_flush)),
        val(Ty::F32, Op::Cvt(CvtOp::FromHalfBits, ids(&[5]), fp_mode())),
        val(Ty::F32, Op::Cvt(CvtOp::FromHalfBits, ids(&[6]), fp_mode())),
        val(Ty::F32, Op::Cvt(CvtOp::FromHalfBits, ids(&[7]), fp_mode())),
        val(Ty::F32, Op::Fp(FpOp::CubeId, ids(&[1, 1, 1]), fp_mode())),
        val(Ty::F32, Op::Fp(FpOp::CubeId, ids(&[1, 1, 1]), m_scale4)),
        val(Ty::F32, Op::Fp(FpOp::CubeId, ids(&[1, 1, 1]), m_clamp)),
        val(Ty::F32, Op::Fp(FpOp::FmaMix(mix_f32_h), ids(&[2, 5, 5]), fp_mode())),
        k(0.0),
        k(-5.0),
        val(Ty::F32, fp(FpOp::Max, &[1, 19])),
        val(Ty::F32, fp(FpOp::Add, &[21, 20])),
        val(Ty::F32, Op::Fp(FpOp::FmaMix(mix_sq), ids(&[22, 22, 5]), fp_mode())),
        k(1.0e10),
        val(Ty::F32, Op::Fp(FpOp::FmaMix(mix_all_f32), ids(&[24, 24, 24]), fp_mode())),
        val(Ty::F32, Op::Fp(FpOp::FmaMix(mix_all_f32), ids(&[1, 1, 1]), m_clamp)),
        val(Ty::F32, fp(FpOp::Exp2, &[21])),
        val(Ty::F32, fp(FpOp::Exp2, &[8])),
    ];
    let f = value_facts(&raw_module(values));

    assert_eq!(f[8] & (UNIT | NONNEG | GE_ONE | NONZERO), UNIT | NONNEG | GE_ONE | NONZERO);
    assert_eq!(f[9] & (FINITE | NONZERO | UNIT | GE_ONE | NONNEG), FINITE | NONZERO | UNIT | GE_ONE | NONNEG);
    assert_eq!(f[10] & (FINITE | NONZERO | GE_M30 | NONNEG), FINITE | NONZERO | GE_M30 | NONNEG);
    assert_eq!(f[11] & (FINITE | NONZERO), FINITE);
    assert_eq!(f[12] & (FINITE | NONZERO | UNIT | GE_ONE | NONNEG), FINITE | NONZERO | UNIT | GE_ONE | NONNEG);
    assert_eq!(f[13] & (FINITE | NONZERO), FINITE | NONZERO);
    assert_eq!(f[14], 0);
    assert_eq!(f[15] & (B16 | NONNEG | FINITE | NONZERO | UNIT), B16 | NONNEG | FINITE);
    assert_eq!(f[16] & (B32 | B16 | NONNEG | FINITE), B32 | NONNEG | FINITE);
    assert_eq!(f[17] & (UNIT | NONNEG | FINITE), UNIT | NONNEG | FINITE);
    assert_eq!(f[18] & (FINITE | NONZERO | B60 | NONNEG), FINITE | NONZERO | B60 | NONNEG);
    assert_eq!(f[23] & (NONNEG | NONZERO | GE_ONE | FINITE), NONNEG | NONZERO | GE_ONE);
    assert_ne!(f[25] & FINITE, 0);
    assert_eq!(f[26] & (UNIT | NONNEG | FINITE), UNIT | NONNEG | FINITE);
    assert_eq!(f[27] & (GE_ONE | NONZERO | NONNEG | FINITE), GE_ONE | NONZERO | NONNEG);
    assert_eq!(f[28] & (GE_ONE | B16 | FINITE | NONNEG), GE_ONE | B16 | FINITE | NONNEG);
}

#[test]
fn absorb_legacy_mul_cvt_pack_compose_add_self_and_fma_mix() {
    let m_clamp = FpMode { clamp: true, ..fp_mode() };
    let mix_f32 = MixSel { src: [MixSrc::F32; 3], dst: MixDst::F32, flush_half: false };
    let mix_lo_src = MixSel { src: [MixSrc::Lo16, MixSrc::F32, MixSrc::F32], dst: MixDst::F32, flush_half: false };
    let mix_lo_dst = MixSel { src: [MixSrc::F32; 3], dst: MixDst::Lo16, flush_half: false };
    let mut values = vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::F32, Op::Input(Input::UserSgpr(0))),
        val(Ty::F32, Op::Input(Input::UserSgpr(1))),
        k(0.0), k(0.5), k(-1.0),
        val(Ty::U32, Op::Bits(0)),
    ];
    let mut add = |ty, op| {
        let id = values.len() as u32;
        values.push(val(ty, op));
        id
    };
    let (r0, r1) = (add(Ty::F32, fp(FpOp::Rcp, &[1])), add(Ty::F32, fp(FpOp::Rcp, &[2])));
    let m_to_int = add(Ty::F32, legacy(FpOp::Mul, &[r0, r1]));
    add(Ty::U32, Op::Cvt(CvtOp::ToInt { signed: true, round: IntRound::Trunc }, ids(&[m_to_int]), fp_mode()));
    let m_pack_norm = add(Ty::F32, legacy(FpOp::Mul, &[r0, r1]));
    add(Ty::U32, Op::Cvt(CvtOp::PackNorm { signed: true }, ids(&[m_pack_norm, 4]), fp_mode()));
    let m_pack_u8_f = add(Ty::F32, legacy(FpOp::Mul, &[r0, r1]));
    add(Ty::U32, Op::Cvt(CvtOp::PackU8, ids(&[m_pack_u8_f, 6, 6]), fp_mode()));
    let m_pack_u8_1 = add(Ty::F32, legacy(FpOp::Mul, &[r0, r1]));
    let b1 = add(Ty::U32, Op::Bitcast(ValueId(m_pack_u8_1)));
    add(Ty::U32, Op::Cvt(CvtOp::PackU8, ids(&[4, b1, 6]), fp_mode()));
    let m_pack_u8_2 = add(Ty::F32, legacy(FpOp::Mul, &[r0, r1]));
    let b2 = add(Ty::U32, Op::Bitcast(ValueId(m_pack_u8_2)));
    add(Ty::U32, Op::Cvt(CvtOp::PackU8, ids(&[4, 6, b2]), fp_mode()));
    let m_comp = add(Ty::F32, legacy(FpOp::Mul, &[r0, r1]));
    let comp = add(Ty::V(Scalar::F32, 2), Op::Compose(vec![ValueId(m_comp), ValueId(4)]));
    let ext = add(Ty::F32, Op::Extract { value: ValueId(comp), index: 0 });
    add(Ty::F32, fp(FpOp::Max, &[ext, 4]));
    let m_add_cmp = add(Ty::F32, legacy(FpOp::Mul, &[r0, r1]));
    let ac1 = add(Ty::F32, fp_with(FpOp::Add, &[m_add_cmp, m_add_cmp], |m| m.clamp = true));
    add(Ty::BOOL, fp(FpOp::Cmp(CmpOp::Gt), &[ac1, 3]));
    let m_add_rcp = add(Ty::F32, legacy(FpOp::Mul, &[r0, r1]));
    let ac2 = add(Ty::F32, fp_with(FpOp::Add, &[m_add_rcp, m_add_rcp], |m| m.clamp = true));
    add(Ty::F32, fp(FpOp::Rcp, &[ac2]));
    let m_mix_neg = add(Ty::F32, legacy(FpOp::Mul, &[r0, r1]));
    let mx1 = add(Ty::F32, Op::Fp(FpOp::FmaMix(mix_f32), ids(&[m_mix_neg, 1, 5]), m_clamp));
    add(Ty::F32, fp(FpOp::Rcp, &[mx1]));
    let m_mix_zero = add(Ty::F32, legacy(FpOp::Mul, &[r0, r1]));
    let mx2 = add(Ty::F32, Op::Fp(FpOp::FmaMix(mix_f32), ids(&[m_mix_zero, 1, 3]), m_clamp));
    add(Ty::F32, fp(FpOp::Rcp, &[mx2]));
    let m_mix_c = add(Ty::F32, legacy(FpOp::Mul, &[r0, r1]));
    add(Ty::F32, Op::Fp(FpOp::FmaMix(mix_f32), ids(&[1, 2, m_mix_c]), m_clamp));
    let m_mix_lo = add(Ty::F32, legacy(FpOp::Mul, &[r0, r1]));
    add(Ty::F32, Op::Fp(FpOp::FmaMix(mix_lo_src), ids(&[m_mix_lo, 1, 5]), m_clamp));
    let m_mix_pos = add(Ty::F32, legacy(FpOp::Mul, &[r0, r1]));
    add(Ty::F32, Op::Fp(FpOp::FmaMix(mix_f32), ids(&[m_mix_pos, 1, 4]), m_clamp));
    let m_mix_dst = add(Ty::F32, legacy(FpOp::Mul, &[r0, r1]));
    add(Ty::F16, Op::Fp(FpOp::FmaMix(mix_lo_dst), ids(&[m_mix_dst, 1, 5]), m_clamp));
    let d = NvFloat::of_module(&raw_module(values));

    for absorbed in [m_to_int, m_pack_u8_f, m_comp, m_add_cmp, m_add_rcp, m_mix_neg, m_mix_zero] {
        assert_eq!(d.legacy_zero_tests(ValueId(absorbed)), [false, false], "v{absorbed}");
        assert!(!d.legacy_sign_only(ValueId(absorbed)), "v{absorbed}");
    }
    for unabsorbed in [m_pack_norm, m_pack_u8_1, m_pack_u8_2, m_mix_c, m_mix_lo, m_mix_pos, m_mix_dst] {
        assert_eq!(d.legacy_zero_tests(ValueId(unabsorbed)), [true, true], "v{unabsorbed}");
        assert!(!d.legacy_sign_only(ValueId(unabsorbed)), "v{unabsorbed}");
    }
}

#[test]
fn zero_sign_unobserved_new_rules_and_counterexamples() {
    let values = vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::F32, Op::Input(Input::UserSgpr(0))),
        k(1.5),
        k(0.5),
        k(-0.5),
        k(0.0),
        kw(0x8000_0000),
        val(Ty::U32, Op::Bits(0x8000_0000)),
        val(Ty::U32, Op::Bitcast(ValueId(2))),
        val(Ty::U32, Op::Int(IntOp::Xor, ids(&[8, 7]))),
        val(Ty::F32, Op::Bitcast(ValueId(9))),
        val(Ty::U32, Op::Bits(0)),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp(FpOp::Max, &[12, 3])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp(FpOp::Min, &[14, 4])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp(FpOp::Max3, &[16, 1, 3])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp(FpOp::Min3, &[18, 1, 4])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp(FpOp::Med3, &[20, 3, 2])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp(FpOp::Med3, &[22, 4, 10])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp(FpOp::Add, &[24, 5])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp(FpOp::Sub, &[26, 6])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp(FpOp::Sub, &[5, 28])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp_with(FpOp::Mul, &[30, 30], |m| m.negate[1] = true)),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp(FpOp::Fma, &[32, 32, 1])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp(FpOp::Max, &[34, 4])),
        val(Ty::F32, fp(FpOp::Rcp, &[35])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp(FpOp::Max, &[37, 10])),
        val(Ty::F32, fp(FpOp::Rcp, &[38])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp(FpOp::Min, &[40, 3])),
        val(Ty::F32, fp(FpOp::Rcp, &[41])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp(FpOp::Med3, &[43, 4, 3])),
        val(Ty::F32, fp(FpOp::Rcp, &[44])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp(FpOp::Add, &[46, 6])),
        val(Ty::F32, fp(FpOp::Rcp, &[47])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp(FpOp::Sub, &[49, 5])),
        val(Ty::F32, fp(FpOp::Rcp, &[50])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp_with(FpOp::Add, &[52, 5], |m| m.rounding = Rounding::Negative)),
        val(Ty::F32, fp(FpOp::Rcp, &[53])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::F32, fp_with(FpOp::Mul, &[55, 55], |m| m.absolute[0] = true)),
        val(Ty::F32, fp(FpOp::Rcp, &[56])),
        val(Ty::F32, legacy(FpOp::Mul, &[2, 1])),
        val(Ty::U32, Op::Bitcast(ValueId(58))),
        val(Ty::U32, Op::Cvt(CvtOp::PackU8, ids(&[3, 11, 59]), fp_mode())),
    ];
    let d = NvFloat::of_module(&raw_module(values));

    for unobserved in [12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32] {
        assert_eq!(d.legacy_zero_tests(ValueId(unobserved)), [false, false], "v{unobserved}");
        assert!(!d.legacy_sign_only(ValueId(unobserved)), "v{unobserved}");
    }
    for observed in [34, 37, 40, 43, 46, 49, 52, 55, 58] {
        assert!(d.legacy_sign_only(ValueId(observed)), "v{observed}");
        assert_eq!(d.legacy_zero_tests(ValueId(observed)), [false, true], "v{observed}");
    }
}

#[test]
fn not_nan_propagation_lever_4b_gating_and_single_finite_narrowing() {
    let e0 = EdgeId { from: BlockId(0), successor: 0 };
    let e1 = EdgeId { from: BlockId(0), successor: 1 };
    let e2 = EdgeId { from: BlockId(0), successor: 2 };
    let values = vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::F32, Op::Input(Input::UserSgpr(0))),
        val(Ty::F32, Op::Input(Input::UserSgpr(1))),
        val(Ty::U32, Op::Input(Input::UserSgpr(2))),
        k(0.0),
        kw(0x7f80_0000),
        kw(0xff80_0000),
        kw(0x7fc0_0000),
        k(1.0e30),
        k(-1.0e30),
        val(Ty::F32, Op::Phi(vec![(e0, ValueId(4)), (e1, ValueId(8)), (e2, ValueId(9))])),
        val(Ty::F32, Op::Phi(vec![(e0, ValueId(4)), (e1, ValueId(8)), (e2, ValueId(9))])),
        val(Ty::F32, fp(FpOp::Max, &[1, 4])),
        val(Ty::F32, fp(FpOp::Min, &[2, 4])),
        val(Ty::F32, fp(FpOp::Rcp, &[12])),
        val(Ty::F32, fp(FpOp::RcpIflag, &[12])),
        val(Ty::F32, fp(FpOp::Log2, &[12])),
        val(Ty::F32, fp(FpOp::Rsq, &[12])),
        val(Ty::F32, fp(FpOp::Med3, &[1, 5, 6])),
        val(Ty::F32, fp(FpOp::Med3, &[1, 2, 5])),
        val(Ty::F32, fp(FpOp::Add, &[10, 11])),
        val(Ty::F32, fp(FpOp::Mul, &[10, 11])),
        val(Ty::F32, fp(FpOp::Fma, &[10, 11, 10])),
        val(Ty::F32, fp_with(FpOp::Log2, &[12], |m| m.scale = Scale::Two)),
        val(Ty::F32, legacy(FpOp::Mul, &[12, 16])),
        val(Ty::F32, legacy(FpOp::Mad, &[12, 14, 1])),
        val(Ty::F32, legacy(FpOp::Fma, &[12, 14, 1])),
        val(Ty::F32, legacy(FpOp::Mul, &[1, 12])),
        val(Ty::F32, legacy(FpOp::Mul, &[1, 2])),
        val(
            Ty::F32,
            fp_with(FpOp::Mul, &[12, 16], |m| {
                m.legacy = true;
                m.clamp = true;
                m.dx10_clamp = true;
            }),
        ),
        val(Ty::F32, fp(FpOp::Rcp, &[29])),
        val(Ty::F32, Op::Cvt(CvtOp::FromInt { signed: true }, ids(&[3]), fp_mode())),
        val(Ty::F32, legacy(FpOp::Mul, &[31, 14])),
        val(Ty::F32, fp(FpOp::Exp2, &[32])),
        val(Ty::F32, legacy(FpOp::Mul, &[14, 31])),
        val(Ty::F32, fp(FpOp::Exp2, &[34])),
        val(Ty::F32, legacy(FpOp::Mul, &[31, 14])),
        val(Ty::F32, fp(FpOp::Rcp, &[36])),
    ];
    let m = raw_module(values);
    let f = value_facts(&m);

    assert_eq!(f[5], NOT_NAN);
    assert_eq!(f[6], NOT_NAN);
    assert_eq!(f[7], 0);
    for idx in [12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23] {
        assert_ne!(f[idx] & NOT_NAN, 0, "v{idx} must prove NOT_NAN");
    }
    assert_eq!(f[17] & (NOT_NAN | NONNEG), NOT_NAN);
    assert_eq!(f[19] & NOT_NAN, 0);
    for idx in [14, 16, 20, 21, 22] {
        assert_eq!(f[idx] & FINITE, 0, "v{idx} is not guaranteed finite");
    }

    let d = NvFloat::of_module(&m);
    assert!(!d.legacy_lever_4b(ValueId(24)));
    assert_eq!(d.legacy_zero_tests(ValueId(24)), [true, false]);
    assert!(!d.legacy_sign_only(ValueId(24)));

    assert!(!d.legacy_lever_4b(ValueId(25)));
    assert!(!d.legacy_lever_4b(ValueId(26)));
    assert!(!d.legacy_lever_4b(ValueId(27)));
    assert!(!d.legacy_lever_4b(ValueId(28)));

    assert!(d.legacy_sign_only(ValueId(29)));
    assert!(!d.legacy_lever_4b(ValueId(29)));

    assert_eq!(d.legacy_zero_tests(ValueId(32)), [true, false]);
    assert!(!d.legacy_sign_only(ValueId(32)));
    assert!(!d.legacy_lever_4b(ValueId(32)));

    assert_eq!(d.legacy_zero_tests(ValueId(34)), [false, true]);
    assert!(!d.legacy_sign_only(ValueId(34)));
    assert!(!d.legacy_lever_4b(ValueId(34)));

    assert_eq!(d.legacy_zero_tests(ValueId(36)), [true, false]);
    assert!(!d.legacy_sign_only(ValueId(36)));
    assert!(!d.legacy_lever_4b(ValueId(36)));
}

#[test]
fn rsq_of_negative_zero_proves_only_not_nan() {
    let mut b = base_build();
    let neg_zero = b.value(0, Ty::F32, Op::Bits(u64::from((-0.0f32).to_bits())));
    let rsq = b.value(0, Ty::F32, Op::Fp(FpOp::Rsq, Args::new(&[neg_zero]), fp_mode()));
    let h = host_of(b);
    h.verify().unwrap();

    let facts = value_facts(&h.module);
    assert_eq!(facts[neg_zero.index()] & (NONNEG | NONZERO), NONNEG);
    assert_eq!(facts[rsq.index()] & (NOT_NAN | NONNEG | FINITE), NOT_NAN);
}

#[test]
fn legacy_mul_feeding_pack_snorm_retains_zero_tests() {
    let mut b = base_build();
    let a = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let c = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let ra = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[a]), fp_mode()));
    let rc = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[c]), fp_mode()));
    let zero = b.value(0, Ty::F32, Op::Bits(0));
    let nn_a = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[ra, zero]), fp_mode()));
    let np_c = b.value(0, Ty::F32, Op::Fp(FpOp::Min, Args::new(&[rc, zero]), fp_mode()));
    let mut mode = fp_mode();
    mode.legacy = true;
    let prod = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[nn_a, np_c]), mode));
    let raw_prod = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[ra, rc]), mode));
    let packed =
        b.value(0, Ty::U32, Op::Cvt(CvtOp::PackNorm { signed: true }, Args::new(&[prod, raw_prod]), fp_mode()));
    let addr = b.value(0, Ty::U32, Op::Bits(0));
    b.effect(0, |after| lds_store(after, addr, packed));
    let h = host_of(b);
    h.verify().unwrap();

    let facts = NvFloat::of_module(&h.module);
    assert_eq!(facts.legacy_zero_tests(prod), [true, true]);
    assert!(!facts.legacy_sign_only(prod));
    assert!(facts.legacy_lever_4b(prod));
    assert!(!facts.legacy_lever_4b(raw_prod), "possibly-NaN inputs must not take LEVER_4B");
}

#[test]
fn decision_d3_lever_4b_and_zero_sign_unobserved_new_ops_and_cycles() {
    let (e0, e1) = (EdgeId { from: BlockId(0), successor: 0 }, EdgeId { from: BlockId(0), successor: 1 });
    let f = |op| val(Ty::F32, op);
    let values = vec![
        val(Ty::Mask, Op::EntryExec),
        f(Op::Input(Input::UserSgpr(0))),
        f(Op::Input(Input::UserSgpr(1))),
        val(Ty::U32, Op::Input(Input::UserSgpr(2))),
        val(Ty::F16X2, Op::Input(Input::UserSgpr(3))),
        k(1.0),
        f(fp(FpOp::Rcp, &[1])), // v6: Inf-producing unknown
        k(0.0),
        f(fp(FpOp::Max, &[6, 7])), // v8: NOT_NAN NONNEG may_be_inf
        f(fp_with(FpOp::Min, &[6, 7], |m| m.negate[0] = true)), // v9: NOT_NAN NONPOS may_be_inf
        f(legacy(FpOp::Mul, &[8, 9])), f(fp(FpOp::Exp2, &[10])),
        f(legacy(FpOp::Mad, &[8, 9, 1])), f(fp(FpOp::Exp2, &[12])),
        f(legacy(FpOp::Fma, &[8, 9, 1])), f(fp(FpOp::Exp2, &[14])),
        f(legacy(FpOp::Mul, &[8, 9])), f(fp(FpOp::Rcp, &[16])),
        f(legacy(FpOp::Mul, &[8, 9])), f(fp(FpOp::FrexpMant, &[18])), f(fp(FpOp::Exp2, &[19])),
        f(legacy(FpOp::Mul, &[8, 9])), f(fp(FpOp::Ldexp, &[21, 3])), f(fp(FpOp::Exp2, &[22])),
        f(legacy(FpOp::Mul, &[8, 9])), val(Ty::U32, Op::Bitcast(ValueId(24))),
        f(fp(FpOp::Ldexp, &[5, 25])), f(fp(FpOp::Exp2, &[26])),
        f(legacy(FpOp::Mul, &[8, 9])), f(fp(FpOp::Dot2 { flush_half: false }, &[4, 4, 28])), f(fp(FpOp::Exp2, &[29])),
        f(legacy(FpOp::Mul, &[8, 9])), f(fp(FpOp::CubeId, &[31, 1, 2])),
        f(legacy(FpOp::Mul, &[8, 9])), f(fp(FpOp::CubeMa, &[33, 1, 2])),
        f(legacy(FpOp::Mul, &[8, 9])), f(fp(FpOp::CubeSc, &[35, 1, 2])), f(fp(FpOp::Rcp, &[36])),
        f(legacy(FpOp::Mul, &[8, 9])), f(fp(FpOp::CubeTc, &[38, 1, 2])), f(fp(FpOp::Exp2, &[39])),
        f(Op::Phi(vec![(e0, ValueId(41)), (e1, ValueId(41))])),
        f(Op::Phi(vec![(e0, ValueId(42)), (e1, ValueId(42))])), f(fp(FpOp::Exp2, &[42])),
        f(Op::Phi(vec![(e0, ValueId(44)), (e1, ValueId(44))])), f(fp(FpOp::Exp2, &[44])), f(fp(FpOp::Rcp, &[44])),
        // Negative witness: possibly-NaN Inf-producing input feeding Exp2 (zsu=true) MUST NOT take LEVER_4B.
        f(legacy(FpOp::Mul, &[6, 2])), f(fp(FpOp::Exp2, &[47])),
    ];
    let d = NvFloat::of_module(&raw_module(values));
    for v in [10, 12, 18, 21, 28, 31, 33, 38] {
        assert!(d.is_zero_sign_unobserved(ValueId(v)) && d.legacy_lever_4b(ValueId(v)), "v{v}");
        assert_eq!(d.legacy_zero_tests(ValueId(v)), [true, true], "v{v}");
    }
    assert!(d.is_zero_sign_unobserved(ValueId(14)) && !d.legacy_lever_4b(ValueId(14)));
    for v in [16, 24, 35] {
        assert!(!d.is_zero_sign_unobserved(ValueId(v)) && !d.legacy_lever_4b(ValueId(v)), "v{v}");
    }
    assert!(!d.is_zero_sign_unobserved(ValueId(41)) && d.is_zero_sign_unobserved(ValueId(42)));
    assert!(!d.is_zero_sign_unobserved(ValueId(44)));
    assert!(d.is_zero_sign_unobserved(ValueId(47)) && !d.legacy_lever_4b(ValueId(47)));
}

#[test]
fn expanded_lattice_and_nv_float_query_helpers() {
    let d16_unorm = Op::Mem(Box::new(MemAccess {
        after: EffectId(ValueId(1)), op: MemOp::Load, space: MemSpace::Buffer, descriptor: None,
        sampler: None, address: Address::None, data: Args::new(&[]), result: Some(Ty::F16X2),
        format: Some(50), dmask: 3, flags: MemFlags { d16: true, ..MemFlags::default() },
        lanes: ExecMask(ValueId(0)), guard: None,
        view: Some(ViewKey { origin: OriginKey::Heap, kind: DescKind::TypedBuffer, comp: CompType::Unorm, role: AccessRole::Read }),
    }));
    let mix_lo = MixSel { src: [MixSrc::Lo16, MixSrc::F32, MixSrc::F32], dst: MixDst::F32, flush_half: false };
    let v32 = |op| val(Ty::F32, op);
    let values = vec![
        val(Ty::Mask, Op::EntryExec), val(Ty::Effect, Op::EntryEffect),
        v32(Op::Input(Input::UserSgpr(0))), val(Ty::U32, Op::Input(Input::UserSgpr(1))),
        k(0.25), k(-0.25), k(2.5), k(-2.5),
        v32(fp_with(FpOp::Add, &[2, 2], |m| m.clamp = true)),
        v32(fp_with(FpOp::Add, &[8, 8], |m| m.scale = Scale::Two)),
        v32(Op::Cvt(CvtOp::FromInt { signed: false }, ids(&[3]), fp_mode())),
        v32(Op::Cvt(CvtOp::FromInt { signed: true }, ids(&[3]), fp_mode())),
        v32(fp(FpOp::Exp2, &[9])),
        v32(fp(FpOp::Exp2, &[11])),
        v32(fp(FpOp::Rcp, &[8])),
        v32(fp(FpOp::Rcp, &[9])),
        v32(fp_with(FpOp::Rcp, &[10], |m| m.scale = Scale::Half)),
        v32(fp(FpOp::Rsq, &[8])),
        v32(fp(FpOp::Rsq, &[10])),
        v32(fp(FpOp::Rsq, &[4])),
        v32(fp(FpOp::Sqrt, &[6])),
        v32(fp(FpOp::Floor, &[6])), v32(fp(FpOp::Trunc, &[7])),
        v32(fp(FpOp::Ceil, &[4])), v32(fp(FpOp::Floor, &[5])),
        val(Ty::Effect, d16_unorm), val(Ty::F16X2, Op::Loaded(EffectId(ValueId(25)))),
        v32(fp(FpOp::Dot2 { flush_half: false }, &[26, 26, 4])),
        val(Ty::F16, Op::Cvt(CvtOp::Float, ids(&[8]), fp_mode())),
        v32(Op::Cvt(CvtOp::Float, ids(&[28]), fp_mode())),
        val(Ty::F16X2, Op::Compose(vec![ValueId(28), ValueId(28)])),
        val(Ty::U32, Op::Bitcast(ValueId(30))),
        v32(Op::Cvt(CvtOp::FromHalfBits, ids(&[31]), fp_mode())),
        v32(Op::Fp(FpOp::FmaMix(mix_lo), ids(&[31, 4, 4]), fp_mode())),
        v32(Op::Host(HostOp::Ftz32 { value: ValueId(6), inline: true, pos_zero: false, nonneg: false })),
        v32(Op::Host(HostOp::Clamp01 { value: ValueId(2), dx10: true, flush_subnorm: false })),
        v32(fp(FpOp::Exp2, &[24])),
    ];
    let m = raw_module(values);
    let f = value_facts(&m);
    for (idx, mask, want) in [
        (12, B32 | GE_M30 | NONNEG | FINITE, B32 | GE_M30 | NONNEG | FINITE),
        (13, FINITE | NONZERO | NONNEG, NONNEG),
        (14, GE_ONE | NONZERO | FINITE | NONNEG, GE_ONE | NONZERO),
        (15, GE_M30 | NONZERO | FINITE, GE_M30 | NONZERO),
        (16, NONZERO | FINITE, NONZERO),
        (17, GE_ONE | NONZERO | FINITE | NONNEG, GE_ONE | NONZERO),
        (18, GE_M30 | NONZERO | FINITE | NONNEG, GE_M30 | NONZERO),
        (19, FINITE | GE_ONE | NONNEG, FINITE | GE_ONE | NONNEG),
        (20, GE_ONE | GE_M30 | NONNEG, GE_ONE | GE_M30 | NONNEG),
        (21, GE_ONE | NONNEG, GE_ONE | NONNEG),
        (22, GE_ONE | NONPOS, GE_ONE | NONPOS),
        (23, GE_ONE | NONNEG | UNIT, GE_ONE | NONNEG | UNIT),
        (24, GE_ONE | NONPOS | UNIT, GE_ONE | NONPOS | UNIT),
        (27, FINITE | NONNEG | NONZERO, FINITE | NONNEG | NONZERO),
        (29, FINITE | UNIT | NONNEG, FINITE | UNIT | NONNEG),
        (32, FINITE | UNIT | NONNEG, FINITE | UNIT | NONNEG),
        (33, FINITE | NONNEG | NONZERO, FINITE | NONNEG | NONZERO),
        (34, FINITE | GE_ONE | NONNEG, FINITE | GE_ONE | NONNEG),
        (35, FINITE | UNIT | NONNEG, FINITE | UNIT | NONNEG),
    ] {
        assert_eq!(f[idx] & mask, want, "v{idx}");
    }
    let nv = analyze_nv_float(&m, FloatContract::NvObservation);
    assert!(nv.is_known_unit(ValueId(8)) && !nv.is_known_unit(ValueId(6)));
    assert!(nv.is_known_ge_one(ValueId(6)) && !nv.is_known_ge_one(ValueId(4)));
    assert!(nv.is_known_nonneg(ValueId(4)) && !nv.is_known_nonneg(ValueId(5)));
    assert!(nv.is_known_nonpos(ValueId(5)) && !nv.is_known_nonpos(ValueId(4)));
    assert!(nv.is_zero_sign_unobserved(ValueId(24)) && !nv.is_zero_sign_unobserved(ValueId(2)));
    assert!(!nv.is_known_unit(ValueId(999)) && !nv.is_zero_sign_unobserved(ValueId(999)));
    let exact = analyze_nv_float(&m, FloatContract::Exact);
    assert!(!exact.is_known_unit(ValueId(8)) && !exact.is_known_ge_one(ValueId(6)));
    assert!(!exact.is_known_nonneg(ValueId(4)) && !exact.is_known_nonpos(ValueId(5)));
    assert!(!exact.is_zero_sign_unobserved(ValueId(24)));
}

use super::eval_tests::{
    base_build, eval_block, f16_to_f32_bits, f32_to_f16_bits, fp_mode, run_lower, sink_f16, sink_f32,
};
use super::*;
use crate::v2::contracts::{CertifiedRoute, SpirvProfile, WavePlan};
use crate::v2::emit_spirv::Emitter;
use crate::v2::ir::{
    Address, EffectId, ExecMask, FpHelperKind, FxSet, Input, MemAccess, MemFlags, MemOp, MemSpace, MixDst, MixSel,
    MixSrc, Module, Width,
};
use crate::v2::wave::build::{Build, caps, global_store, lds_store, options};
use crate::v2::wave::select;

const SPV_CAPABILITY: u16 = 17;
const SPV_TYPE_FLOAT: u16 = 22;
const SPV_DECORATE: u16 = 71;
const SPV_F_ADD: u16 = 129;
const SPV_F_SUB: u16 = 131;
const CAP_FLOAT64: u32 = 10;
const DEC_NO_CONTRACTION: u32 = 42;

fn global_load_u32(b: &mut Build, addr: u64) -> ValueId {
    let p = b.value(0, Ty::S(Scalar::U64), Op::Bits(addr));
    let eff = b.effect(0, |after| {
        Op::Mem(Box::new(MemAccess {
            after,
            op: MemOp::Load,
            space: MemSpace::Global,
            descriptor: None,
            sampler: None,
            address: Address::Pointer { address: p, offset: None, constant: 0 },
            data: Args::new(&[]),
            result: Some(Ty::U32),
            format: None,
            dmask: 0,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        }))
    });
    b.value(0, Ty::U32, Op::Loaded(EffectId(eff)))
}

fn load_f32(b: &mut Build, addr: u64) -> ValueId {
    let w = global_load_u32(b, addr);
    b.value(0, Ty::F32, Op::Bitcast(w))
}

fn load_f16(b: &mut Build, addr: u64) -> ValueId {
    let w = global_load_u32(b, addr);
    let pair = b.value(0, Ty::F16X2, Op::Bitcast(w));
    b.value(0, Ty::F16, Op::Extract { value: pair, index: 0 })
}

fn load_f16x2(b: &mut Build, addr: u64) -> ValueId {
    let w = global_load_u32(b, addr);
    b.value(0, Ty::F16X2, Op::Bitcast(w))
}

fn store_u32(b: &mut Build, addr: u64, v: ValueId) {
    let p = b.value(0, Ty::S(Scalar::U64), Op::Bits(addr));
    b.effect(0, |after| global_store(after, p, v));
}

fn store_f32(b: &mut Build, addr: u64, v: ValueId) {
    let w = b.value(0, Ty::U32, Op::Bitcast(v));
    store_u32(b, addr, w);
}

fn store_f16(b: &mut Build, addr: u64, v: ValueId) {
    let z = b.value(0, Ty::F16, Op::Bits(0));
    let pair = b.value(0, Ty::F16X2, Op::Compose(vec![v, z]));
    let w = b.value(0, Ty::U32, Op::Bitcast(pair));
    store_u32(b, addr, w);
}

fn store_bool(b: &mut Build, addr: u64, v: ValueId) {
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let w = b.value(0, Ty::U32, Op::Select { condition: v, yes: one, no: zero });
    store_u32(b, addr, w);
}

fn sink_bool(b: &mut Build, v: ValueId) {
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let u = b.value(0, Ty::U32, Op::Select { condition: v, yes: one, no: zero });
    let z = b.value(0, Ty::U32, Op::Bits(0));
    b.effect(0, |a| lds_store(a, z, u));
}

fn assert_no_deopaque_helpers(host: &HostModule, label: &str) {
    for v in &host.module.values {
        assert!(
            !matches!(v.op, Op::Host(HostOp::Dot2Helper { .. })),
            "{label}: unexpected Dot2Helper in lowered IR"
        );
        assert!(
            !matches!(
                v.op,
                Op::Host(HostOp::FpHelper {
                    kind: FpHelperKind::H2F
                        | FpHelperKind::F2H { .. }
                        | FpHelperKind::FmaMix { .. }
                        | FpHelperKind::Class16,
                    ..
                })
            ),
            "{label}: unexpected de-opaquified FpHelper in lowered IR: {:?}",
            v.op
        );
    }
}

fn spv_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = ((words[i] >> 16) as usize).max(1);
        out.push((words[i] as u16, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn compile_and_validate(
    m: Module,
    fp32: EntryFp32Mode,
    contract: FloatContract,
    native_half: bool,
    label: &str,
) -> Vec<u32> {
    let m = crate::v2::records_fixture::on_records(m);
    let mut target = caps(Width::W32, true);
    target.profile = SpirvProfile::new(
        true,
        false,
        true,
        native_half,
        fp32 == EntryFp32Mode::FlushToZero,
        fp32 == EntryFp32Mode::Preserve,
    );
    let mut opts = options(target);
    opts.float = contract;
    let mut req = select(&m, &opts).unwrap_or_else(|e| panic!("{label}: select {e:?}")).request();
    req.fp32_mode = fp32;
    let plan = WavePlan::seal(
        CertifiedRoute::certify(m, opts, req).unwrap_or_else(|e| panic!("{label}: certify {e:?}")),
    );
    plan.host().verify().unwrap_or_else(|e| panic!("{label}: host verify {e:?}"));
    assert_no_deopaque_helpers(plan.host(), label);
    let enc = plan.emit(&Emitter).unwrap_or_else(|e| panic!("{label}: emit {e:?}"));
    let words = enc.view().words.to_vec();
    let insts = spv_insts(&words);
    assert!(
        !insts.iter().any(|(o, a)| (*o == SPV_CAPABILITY && a.first() == Some(&CAP_FLOAT64))
            || (*o == SPV_TYPE_FLOAT && a.get(1) == Some(&64))),
        "{label}: Float64 must not be emitted"
    );
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&words, "vulkan1.3").unwrap_or_else(|e| panic!("{label}: {e}"));
    }
    words
}

fn assert_all_fadd_fsub_no_contraction(words: &[u32], label: &str) {
    let insts = spv_insts(words);
    let no_contract: FxSet<u32> = insts
        .iter()
        .filter(|(o, a)| *o == SPV_DECORATE && a.len() >= 2 && a[1] == DEC_NO_CONTRACTION)
        .map(|(_, a)| a[0])
        .collect();
    let mut saw_sum = false;
    for &(o, a) in &insts {
        if o == SPV_F_ADD || o == SPV_F_SUB {
            saw_sum = true;
            assert!(no_contract.contains(&a[1]), "{label}: OpFAdd/OpFSub %{} missing NoContraction", a[1]);
        }
    }
    assert!(saw_sum, "{label}: expected exact TwoSum OpFAdd/OpFSub with NoContraction");
}

#[test]
fn deopaque_zero_helpers_and_spirv_val_across_contracts_and_native_half() {
    let contracts = [FloatContract::Exact, FloatContract::NvObservation];
    let masks: [u32; 19] = [
        0x000, 0x3ff, 0x001, 0x002, 0x003, 0x3fc, 0x004, 0x200, 0x204, 0x1fb, 0x207, 0x1f8, 0x020, 0x040, 0x060,
        0x39f, 0x0f0, 0x090, 0x108,
    ];
    for contract in contracts {
        for native_half in [false, true] {
            let tag = format!("{contract:?} native_half={native_half}");
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let h = load_f16(&mut b, 0x1000);
            let r = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[h]), fp_mode(Precision::Single)));
            store_f32(&mut b, 0x2000, r);
            b.m.verify().unwrap();
            compile_and_validate(b.m, EntryFp32Mode::Preserve, contract, native_half, &format!("H2F {tag}"));

            for (rname, rounding) in [("rne", Rounding::NearestEven), ("rtz", Rounding::Zero)] {
                let mut b = Build::cs(Width::W32, [32, 1, 1]);
                let x = load_f32(&mut b, 0x1000);
                let mut m = fp_mode(Precision::Half);
                m.rounding = rounding;
                let r = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[x]), m));
                store_f16(&mut b, 0x2000, r);
                b.m.verify().unwrap();
                compile_and_validate(b.m, EntryFp32Mode::Preserve, contract, native_half, &format!("F2H({rname}) {tag}"));
            }

            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let x = load_f16(&mut b, 0x1000);
            let mut acc_b = b.value(0, Ty::BOOL, Op::Bits(0));
            for &mask in &masks {
                let k = b.value(0, Ty::U32, Op::Bits(u64::from(mask)));
                let hit = b.value(0, Ty::BOOL, Op::Fp(FpOp::Class, Args::new(&[x, k]), fp_mode(Precision::Half)));
                acc_b = b.value(0, Ty::BOOL, Op::Select { condition: hit, yes: hit, no: acc_b });
            }
            let dyn_k = global_load_u32(&mut b, 0x1004);
            let hit_d = b.value(0, Ty::BOOL, Op::Fp(FpOp::Class, Args::new(&[x, dyn_k]), fp_mode(Precision::Half)));
            let final_b = b.value(0, Ty::BOOL, Op::Select { condition: hit_d, yes: hit_d, no: acc_b });
            store_bool(&mut b, 0x2000, final_b);
            b.m.verify().unwrap();
            compile_and_validate(b.m, EntryFp32Mode::Preserve, contract, native_half, &format!("Class16 {tag}"));

            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let a = load_f16x2(&mut b, 0x1000);
            let p = load_f16x2(&mut b, 0x1004);
            let acc = load_f32(&mut b, 0x1008);
            let r = b.value(0, Ty::F32, Op::Fp(FpOp::Dot2 { flush_half: true }, Args::new(&[a, p, acc]), fp_mode(Precision::Single)));
            store_f32(&mut b, 0x2000, r);
            b.m.verify().unwrap();
            let words = compile_and_validate(b.m, EntryFp32Mode::Preserve, contract, native_half, &format!("Dot2 {tag}"));
            if contract == FloatContract::Exact {
                assert_all_fadd_fsub_no_contraction(&words, &format!("Dot2 {tag}"));
            }

            for (dname, dst, out_ty) in [
                ("F32", MixDst::F32, Ty::F32),
                ("Lo16", MixDst::Lo16, Ty::F16),
                ("Hi16", MixDst::Hi16, Ty::F16),
            ] {
                let mut b = Build::cs(Width::W32, [32, 1, 1]);
                let a = global_load_u32(&mut b, 0x1000);
                let c = load_f32(&mut b, 0x1004);
                let d = global_load_u32(&mut b, 0x1008);
                let sel = MixSel { src: [MixSrc::Lo16, MixSrc::F32, MixSrc::Hi16], dst, flush_half: true };
                let r = b.value(0, out_ty, Op::Fp(FpOp::FmaMix(sel), Args::new(&[a, c, d]), fp_mode(Precision::Single)));
                if out_ty == Ty::F32 {
                    store_f32(&mut b, 0x2000, r);
                } else {
                    store_f16(&mut b, 0x2000, r);
                }
                b.m.verify().unwrap();
                let words = compile_and_validate(
                    b.m,
                    EntryFp32Mode::Preserve,
                    contract,
                    native_half,
                    &format!("FmaMix({dname}) {tag}"),
                );
                if contract == FloatContract::Exact && dst != MixDst::F32 {
                    assert_all_fadd_fsub_no_contraction(&words, &format!("FmaMix({dname}) {tag}"));
                }
            }
        }
    }
}

#[test]
fn bit_exact_h2f_f2h_rne_and_f2h_rtz_evaluation() {
    let h_samples: &[u16] = &[
        0x0000, 0x8000, 0x0001, 0x0002, 0x03ff, 0x8001, 0x83ff, 0x0400, 0x8400, 0x3c00, 0xbc00, 0x7bff, 0xfbff,
        0x7c00, 0xfc00, 0x7c01, 0x7e00, 0x7fff, 0xfc01, 0xfe00, 0xffff,
    ];
    for contract in [FloatContract::Exact, FloatContract::NvObservation] {
        let mut b = base_build();
        let h = b.value(0, Ty::F16, Op::Input(Input::UserSgpr(0)));
        let r = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[h]), fp_mode(Precision::Single)));
        sink_f32(&mut b, r);
        let host = run_lower(
            b,
            FpLowerConfig { entry_mode: EntryFp32Mode::Preserve, contract, native_half: false, radv_aco_exact: false, half_rounding: false },
        );
        assert_no_deopaque_helpers(&host, "eval H2F");
        for &bits in h_samples {
            let mut inputs = FxMap::default();
            inputs.insert(h, u64::from(bits));
            let got = eval_block(&host, &inputs, r) as u32;
            let want = f16_to_f32_bits(bits);
            assert_eq!(got, want, "H2F({contract:?}, {bits:#06x}): got {got:#010x}, want {want:#010x}");
        }
    }

    let rne_cases: &[(u32, u16)] = &[
        (0x0000_0000, 0x0000),
        (0x8000_0000, 0x8000),
        (0x0000_0001, 0x0000),
        (0x8000_0001, 0x8000),
        (0x3300_0000, 0x0000),
        (0x3300_0001, 0x0001),
        (0xb300_0000, 0x8000),
        (0xb300_0001, 0x8001),
        (0x3380_0000, 0x0001),
        (0x387f_a000, 0x03fe),
        (0x387f_e000, 0x0400),
        (0xb87f_e000, 0x8400),
        (0x3880_0000, 0x0400),
        (0x3f00_0000, 0x3800),
        (0x3f80_1000, 0x3c00),
        (0x3f80_3000, 0x3c02),
        (0x477f_efff, 0x7bff),
        (0x477f_f000, 0x7c00),
        (0xc77f_f000, 0xfc00),
        (0x7f80_0000, 0x7c00),
        (0xff80_0000, 0xfc00),
        (0x7f80_0001, 0x7e00),
        (0x7fc0_2000, 0x7e01),
        (0xffc0_2000, 0xfe01),
    ];
    for native_half in [false, true] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let r = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[x]), fp_mode(Precision::Half)));
        sink_f16(&mut b, r);
        let host = run_lower(
            b,
            FpLowerConfig {
                entry_mode: EntryFp32Mode::Preserve,
                contract: FloatContract::Exact,
                native_half,
                radv_aco_exact: false,
                half_rounding: false,
            },
        );
        assert_no_deopaque_helpers(&host, "eval F2H RNE");
        for &(in_bits, want) in rne_cases {
            let mut inputs = FxMap::default();
            inputs.insert(x, u64::from(in_bits));
            let got = eval_block(&host, &inputs, r) as u16;
            assert_eq!(got, want, "F2H_RNE(native={native_half}, {in_bits:#010x}): got {got:#06x}, want {want:#06x}");
            assert_eq!(f32_to_f16_bits(in_bits, false), want, "oracle check {in_bits:#010x}");
        }
    }

    let rtz_cases: &[u32] = &[
        0x0000_0000, 0x8000_0000, 0x0000_0001, 0x8000_0001, 0x3300_0000, 0x337f_ffff, 0xb37f_ffff, 0x3380_0000,
        0x33ff_ffff, 0x387f_ffff, 0xb87f_ffff, 0x3880_0000, 0x3880_1fff, 0x3f80_1fff, 0x3f80_3000, 0x477f_ffff,
        0x4780_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x7f80_0000, 0xff80_0000, 0x7f80_0001, 0x7fc0_2000, 0xffc0_2000,
    ];
    for contract in [FloatContract::Exact, FloatContract::NvObservation] {
        for native_half in [false, true] {
            let mut b = base_build();
            let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
            let mut m = fp_mode(Precision::Half);
            m.rounding = Rounding::Zero;
            let r = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[x]), m));
            sink_f16(&mut b, r);
            let host = run_lower(
                b,
                FpLowerConfig { entry_mode: EntryFp32Mode::Preserve, contract, native_half, radv_aco_exact: false, half_rounding: false },
            );
            assert_no_deopaque_helpers(&host, "eval F2H RTZ");
            for &in_bits in rtz_cases {
                let mut inputs = FxMap::default();
                inputs.insert(x, u64::from(in_bits));
                let got = eval_block(&host, &inputs, r) as u16;
                let want = f32_to_f16_bits(in_bits, true);
                if contract == FloatContract::NvObservation && native_half && f32::from_bits(in_bits).is_nan() {
                    assert!((got & 0x7fff) > 0x7c00, "F2H_RTZ NV native NaN {in_bits:#010x} -> {got:#06x}");
                } else {
                    assert_eq!(
                        got, want,
                        "F2H_RTZ({contract:?}, native={native_half}, {in_bits:#010x}): got {got:#06x}, want {want:#06x}"
                    );
                }
            }
        }
    }
}

#[test]
fn bit_exact_class16_all_ten_classes_const_and_dynamic_masks() {
    let classes: [(u16, u32); 10] = [
        (0x7c01, 0x001),
        (0x7e00, 0x002),
        (0xfc00, 0x004),
        (0xbc00, 0x008),
        (0x8001, 0x010),
        (0x8000, 0x020),
        (0x0000, 0x040),
        (0x0001, 0x080),
        (0x3c00, 0x100),
        (0x7c00, 0x200),
    ];
    let masks: [u32; 20] = [
        0x000, 0x3ff, 0x001, 0x002, 0x003, 0x3fc, 0x004, 0x200, 0x204, 0x1fb, 0x207, 0x1f8, 0x020, 0x040, 0x060,
        0x39f, 0x0f0, 0x090, 0x108, 0x155,
    ];
    for &mask in &masks {
        let mut b = base_build();
        let x = b.value(0, Ty::F16, Op::Input(Input::UserSgpr(0)));
        let k = b.value(0, Ty::U32, Op::Bits(u64::from(mask)));
        let r = b.value(0, Ty::BOOL, Op::Fp(FpOp::Class, Args::new(&[x, k]), fp_mode(Precision::Half)));
        sink_bool(&mut b, r);
        let host = run_lower(
            b,
            FpLowerConfig {
                entry_mode: EntryFp32Mode::Preserve,
                contract: FloatContract::Exact,
                native_half: true,
                radv_aco_exact: false,
                half_rounding: false,
            },
        );
        assert_no_deopaque_helpers(&host, "class16 const");
        for &(bits, cls_bit) in &classes {
            let mut inputs = FxMap::default();
            inputs.insert(x, u64::from(bits));
            let got = eval_block(&host, &inputs, r) != 0;
            let want = (mask & cls_bit) != 0;
            assert_eq!(got, want, "class16 const mask={mask:#x} h={bits:#06x}");
        }
    }

    let mut b = base_build();
    let x = b.value(0, Ty::F16, Op::Input(Input::UserSgpr(0)));
    let k = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let r = b.value(0, Ty::BOOL, Op::Fp(FpOp::Class, Args::new(&[x, k]), fp_mode(Precision::Half)));
    sink_bool(&mut b, r);
    let host = run_lower(
        b,
        FpLowerConfig {
            entry_mode: EntryFp32Mode::Preserve,
            contract: FloatContract::Exact,
            native_half: false,
            radv_aco_exact: false,
            half_rounding: false,
        },
    );
    assert_no_deopaque_helpers(&host, "class16 dyn");
    for &(bits, cls_bit) in &classes {
        for bit_idx in 0..10u32 {
            let mask = 1u32 << bit_idx;
            let mut inputs = FxMap::default();
            inputs.insert(x, u64::from(bits));
            inputs.insert(k, u64::from(mask));
            let got = eval_block(&host, &inputs, r) != 0;
            assert_eq!(got, mask == cls_bit, "class16 dyn mask={mask:#x} h={bits:#06x}");
        }
    }
}

#[test]
fn bit_exact_dot2_cancellation_signed_zeros_inf_nan_and_flush_half() {
    let eval_dot2 = |contract: FloatContract, a_pair: u32, b_pair: u32, acc_bits: u32, flush_half: bool| -> u32 {
        let mut b = base_build();
        let a = b.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(0)));
        let p = b.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(1)));
        let acc = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
        let r = b.value(0, Ty::F32, Op::Fp(FpOp::Dot2 { flush_half }, Args::new(&[a, p, acc]), fp_mode(Precision::Single)));
        sink_f32(&mut b, r);
        let host = run_lower(
            b,
            FpLowerConfig {
                entry_mode: EntryFp32Mode::Preserve,
                contract,
                native_half: false,
                radv_aco_exact: false,
                half_rounding: false,
            },
        );
        assert_no_deopaque_helpers(&host, "eval dot2");
        if contract == FloatContract::NvObservation {
            assert!(
                !host.module.values.iter().any(|v| matches!(v.op, Op::Fp(FpOp::Add | FpOp::Sub, ..))),
                "NvObservation Dot2 must lower via native FMAs without unprotected TwoSum Add/Sub"
            );
        }
        let mut inputs = FxMap::default();
        inputs.insert(a, u64::from(a_pair));
        inputs.insert(p, u64::from(b_pair));
        inputs.insert(acc, u64::from(acc_bits));
        eval_block(&host, &inputs, r) as u32
    };

    // Exact cancellation: 1.0*1.0 + 2^-14*2^-14 + (-1.0) = 2^-28 under Exact; NvObservation uses 2 FMAs (0.0).
    let pair_cancel = 0x0400_3c00u32;
    assert_eq!(eval_dot2(FloatContract::Exact, pair_cancel, pair_cancel, (-1.0f32).to_bits(), false), 0x3180_0000);
    assert_eq!(eval_dot2(FloatContract::NvObservation, pair_cancel, pair_cancel, (-1.0f32).to_bits(), false), 0x0000_0000);
    // Exact arithmetic agreement on non-cancelling values, signed zeros, Inf/NaN, and flush_half under both contracts.
    for contract in [FloatContract::Exact, FloatContract::NvObservation] {
        // 1.5*2.0 + (-0.5)*4.0 + 3.0 = 4.0.
        assert_eq!(eval_dot2(contract, 0xb800_3e00, 0x4400_4000, 3.0f32.to_bits(), false), 4.0f32.to_bits());
        // Signed zeros: (-0.0)*0.0 + (-0.0)*0.0 + (-0.0) = -0.0.
        assert_eq!(eval_dot2(contract, 0x8000_8000, 0x0000_0000, (-0.0f32).to_bits(), false), 0x8000_0000);
        // Infinity and NaN preservation.
        assert_eq!(eval_dot2(contract, 0x0000_7c00, 0x0000_3c00, 0, false), 0x7f80_0000);
        let nan_out = eval_dot2(contract, 0x0000_7e01, 0x0000_3c00, 0, false);
        assert!(f32::from_bits(nan_out).is_nan(), "dot2 NaN ({contract:?}): {nan_out:#010x}");
        // Half subnormal flush_half=true vs false.
        assert_eq!(eval_dot2(contract, 0x0000_0001, 0x0000_3c00, 0, false), (127 - 24) << 23);
        assert_eq!(eval_dot2(contract, 0x0000_0001, 0x0000_3c00, 0, true), 0x0000_0000);
    }
}

#[test]
fn bit_exact_fma_mix_single_rounding_ties_and_nan_priority() {
    let eval_mix = |sel: MixSel, out_ty: Ty, a_bits: u32, b_bits: u32, c_bits: u32| -> u32 {
        let mut b = base_build();
        let a = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let x = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let c = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
        let r = b.value(0, out_ty, Op::Fp(FpOp::FmaMix(sel), Args::new(&[a, x, c]), fp_mode(Precision::Single)));
        if out_ty == Ty::F32 {
            sink_f32(&mut b, r);
        } else {
            sink_f16(&mut b, r);
        }
        let host = run_lower(
            b,
            FpLowerConfig {
                entry_mode: EntryFp32Mode::Preserve,
                contract: FloatContract::Exact,
                native_half: false,
                radv_aco_exact: false,
                half_rounding: false,
            },
        );
        assert_no_deopaque_helpers(&host, "eval fma_mix");
        let mut inputs = FxMap::default();
        inputs.insert(a, u64::from(a_bits));
        inputs.insert(x, u64::from(b_bits));
        inputs.insert(c, u64::from(c_bits));
        eval_block(&host, &inputs, r) as u32
    };

    // Single-rounded fma_odd32 ties where double rounding gives 0x3c02 / 0x3c00 instead of 0x3c01.
    let sel_lo = MixSel { src: [MixSrc::Lo16, MixSrc::Lo16, MixSrc::Lo16], dst: MixDst::Lo16, flush_half: false };
    assert_eq!(eval_mix(sel_lo, Ty::F16, 0x27fe, 0x2401, 0x3c01), 0x3c01);
    assert_eq!(eval_mix(sel_lo, Ty::F16, 0x27fe, 0xa401, 0x3c01), 0x3c01);

    // Tiny F32 product proxy: 2^-40 * 2^-40 + (1 + 2^-11) rounds up to 0x3c01 (double rounding gives 0x3c00).
    let sel_f32_to_lo = MixSel { src: [MixSrc::F32, MixSrc::F32, MixSrc::F32], dst: MixDst::Lo16, flush_half: false };
    assert_eq!(eval_mix(sel_f32_to_lo, Ty::F16, 0x2b80_0000, 0x2b80_0000, 0x3f80_1000), 0x3c01);

    // NaN priority & negative default NaN 0xffc0_0000 (F32) / 0xfe00 (Lo16).
    let sel_f32 = MixSel { src: [MixSrc::F32, MixSrc::F32, MixSrc::F32], dst: MixDst::F32, flush_half: false };
    assert_eq!(eval_mix(sel_f32, Ty::F32, 0x0000_0000, 0x7f80_0000, 1.0f32.to_bits()), 0xffc0_0000);
    assert_eq!(eval_mix(sel_f32_to_lo, Ty::F16, 0x0000_0000, 0x7f80_0000, 1.0f32.to_bits()), 0xfe00);
    assert_eq!(eval_mix(sel_f32, Ty::F32, 0x7f80_0011, 0x7f80_0022, 0x7f80_0033), 0x7fc0_0011);
    assert_eq!(eval_mix(sel_f32, Ty::F32, 1.0f32.to_bits(), 0x7f80_0022, 0x7f80_0033), 0x7fc0_0022);
    assert_eq!(eval_mix(sel_f32, Ty::F32, 1.0f32.to_bits(), 2.0f32.to_bits(), 0x7f80_0033), 0x7fc0_0033);
}

#[test]
fn fma_mix_f32_and_dot2_preserve_input_ftz_under_unconstrained_nv_observation() {
    let nv_unconstrained = FpLowerConfig {
        entry_mode: EntryFp32Mode::Unconstrained,
        contract: FloatContract::NvObservation,
        native_half: true,
        radv_aco_exact: false,
        half_rounding: false,
    };

    // FmaMix(F32, F32, Lo16 -> F32): 2^-127 * 2^126 + 0.0h must flush 2^-127 to 0.0 (not 0.5).
    let mut b = base_build();
    let a = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let x = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let c = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    let mut m = fp_mode(Precision::Single);
    m.flush_input = true;
    m.flush_output = true;
    let sel = MixSel { src: [MixSrc::F32, MixSrc::F32, MixSrc::Lo16], dst: MixDst::F32, flush_half: false };
    let r = b.value(0, Ty::F32, Op::Fp(FpOp::FmaMix(sel), Args::new(&[a, x, c]), m));
    sink_f32(&mut b, r);
    let host = run_lower(b, nv_unconstrained);
    let mut inputs = FxMap::default();
    inputs.insert(a, 0x0040_0000); // 2^-127 (subnormal)
    inputs.insert(x, 0x7e80_0000); // 2^126 (large normal)
    inputs.insert(c, 0x0000_0000); // 0.0h
    assert_eq!(eval_block(&host, &inputs, r) as u32, 0.0f32.to_bits());

    // Dot2 F32 accumulator with flush_input=true, flush_output=false flushes subnormal accumulator
    // under Unconstrained (flush_output=false ensures output FTZ cannot mask missing input FTZ).
    let mut bd = base_build();
    let ha = bd.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(0)));
    let hb = bd.value(0, Ty::F16X2, Op::Input(Input::UserSgpr(1)));
    let acc = bd.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
    let mut m_dot = fp_mode(Precision::Single);
    m_dot.flush_input = true;
    m_dot.flush_output = false;
    let rd = bd.value(0, Ty::F32, Op::Fp(FpOp::Dot2 { flush_half: false }, Args::new(&[ha, hb, acc]), m_dot));
    sink_f32(&mut bd, rd);
    let host_d = run_lower(bd, nv_unconstrained);
    let mut in_d = FxMap::default();
    in_d.insert(ha, 0x0000_0000);
    in_d.insert(hb, 0x0000_0000);
    in_d.insert(acc, 0x0000_0001); // min positive subnormal
    assert_eq!(eval_block(&host_d, &in_d, rd) as u32, 0.0f32.to_bits());
}

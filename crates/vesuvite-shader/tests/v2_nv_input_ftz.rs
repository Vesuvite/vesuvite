//! End-to-end value checks for the f32 input flushes `NvObservation` drops on a denorm-unconstrained host, and for the ones it must keep.
#[path = "support/spv_eval.rs"]
#[allow(dead_code)]
mod spv_eval;

use vesuvite_shader::emit_spirv::{SpirvOptions, validate_spirv};
use vesuvite_shader::v2::ir::Width;
use vesuvite_shader::{CompilerProvenance, FloatContract};
use spv_eval::*;

const SUB: u32 = 0x0040_0000;
const NSUB: u32 = 0x8040_0000;
const NZERO: u32 = 0x8000_0000;
const INF: u32 = 0x7F80_0000;
const NINF: u32 = 0xFF80_0000;
const RCP: u32 = 0x2A;
const RSQ: u32 = 0x2E;
const LOG: u32 = 0x27;
const SQRT: u32 = 0x33;

/// `op v[dst], v[src]` as VOP1.
fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    0x7E00_0000 | (dst << 17) | (op << 9) | (256 + src)
}

/// `op v3, v[a], v[b]` as VOP2.
fn vop2(op: u32, a: u32, b: u32) -> u32 {
    (op << 25) | (3 << 17) | (b << 9) | (256 + a)
}

fn base() -> Fp32EvalCfg {
    Fp32EvalCfg { clobber_nan: true, ..Default::default() }
}

/// Every contract and host-capability pair whose guest input flush the evaluator can hold to one value.
fn cells() -> Vec<(FloatContract, Fp32Caps, bool)> {
    let mut out = Vec::new();
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for caps in Fp32Caps::ALL {
            if float == FloatContract::NvObservation && caps.ftz32 {
                continue;
            }
            out.push((float, caps, float == FloatContract::NvObservation && !caps.preserve32));
        }
    }
    out
}

/// `CompiledAlu` for programs that read VCC, whose wave lowering needs maximal reconvergence.
fn compile_vcc(inst: &[u32], caps: Fp32Caps, float: FloatContract) -> CompiledAlu {
    let words = build_f16_words_with_dst(&[], inst);
    let mut out = CompiledAlu { labels: Vec::new(), spirv: Vec::new(), evals: Vec::new() };
    for (guest64, host) in [(false, Width::W32), (true, Width::W32), (true, Width::W64)] {
        let label = format!("v2 guest64={guest64} host={host:?} {caps:?} {float:?}");
        let opts = SpirvOptions {
            compiler: CompilerProvenance::V2,
            host_wave: Some(host),
            maximal_reconvergence: true,
            quad_control: true,
            pair_lanes: true,
            ftz32: caps.ftz32,
            preserve32: caps.preserve32,
            float_contract: float,
            ..alu_options()
        };
        let sel = vesuvite_shader::translate_raw_selected(&minimal_osg1_dxbc(), &alu_test_cs(&words, guest64), &opts)
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let spirv = planned_words(sel.translated.shader);
        validate_spirv(&spirv).unwrap_or_else(|e| panic!("{label}: {e}"));
        run_spirv_val(&spirv);
        let eval = SpvCsEval::try_parse(&spirv).unwrap_or_else(|e| panic!("{label}: {e}")).with_float_contract(float);
        out.labels.push(label);
        out.spirv.push(spirv);
        out.evals.push(eval);
    }
    out
}

#[test]
fn dropped_classes_change_only_the_unconstrained_nv_cell() {
    let rows: [(&str, Vec<u32>, [u32; 4], u32, u32); 17] = [
        ("v_rcp_f32(+sub)", vec![vop1(RCP, 3, 0)], [SUB, 0, 0, 0], INF, 2.0f32.powi(127).to_bits()),
        ("v_rcp_f32(-sub)", vec![vop1(RCP, 3, 0)], [NSUB, 0, 0, 0], NINF, 2.0f32.powi(127).to_bits() | NZERO),
        ("v_rcp_iflag_f32(+sub)", vec![vop1(0x2B, 3, 0)], [SUB, 0, 0, 0], INF, 2.0f32.powi(127).to_bits()),
        ("v_rsq_f32(|-sub|)", vop3_v3(0x1AE, 0, 1, 0, 0, false).to_vec(), [0x8020_0000, 0, 0, 0], INF, 2.0f32.powi(64).to_bits()),
        ("v_log_f32(|-sub|)", vop3_v3(0x1A7, 0, 1, 0, 0, false).to_vec(), [NSUB, 0, 0, 0], NINF, (-127.0f32).to_bits()),
        ("v_rsq_f32(+sub)", vec![vop1(RSQ, 3, 0)], [0x0020_0000, 0, 0, 0], INF, INF),
        ("v_rsq_f32(-sub)", vec![vop1(RSQ, 3, 0)], [NSUB, 0, 0, 0], NINF, NINF),
        ("v_log_f32(+sub)", vec![vop1(LOG, 3, 0)], [SUB, 0, 0, 0], NINF, NINF),
        ("v_log_f32(-sub)", vec![vop1(LOG, 3, 0)], [NSUB, 0, 0, 0], NINF, NINF),
        ("v_sqrt_f32(+sub)", vec![vop1(SQRT, 3, 0)], [0x0020_0000, 0, 0, 0], 0, 0),
        ("v_sqrt_f32(-sub)", vec![vop1(SQRT, 3, 0)], [NSUB, 0, 0, 0], NZERO, NZERO),
        ("v_sqrt_f32(-(+sub))", vop3_v3(0x1B3, 0, 0, 1, 0, false).to_vec(), [1, 0, 0, 0], NZERO, NZERO),
        ("v_sqrt_f32(-|sub|)", vop3_v3(0x1B3, 0, 1, 1, 0, false).to_vec(), [SUB, 0, 0, 0], NZERO, NZERO),
        ("v_sqrt_f32(|-sub|)", vop3_v3(0x1B3, 0, 1, 0, 0, false).to_vec(), [0x8020_0000, 0, 0, 0], 0, 2.0f32.powi(-64).to_bits()),
        ("v_fract_f32(+sub)", vec![vop1(0x20, 3, 0)], [SUB, 0, 0, 0], 0, SUB),
        ("v_fract_f32(-sub)", vec![vop1(0x20, 3, 0)], [NSUB, 0, 0, 0], 0, 0x3F7F_FFFF),
        ("v_cos_f32(+sub)", vec![vop1(0x36, 3, 0)], [SUB, 0, 0, 0], 0x3F80_0000, 0x3F80_0000),
    ];
    for (float, caps, unconst_nv) in cells() {
        for (name, words, inputs, console, unflushed) in &rows {
            let compiled = CompiledAlu::compile_selected_with(&[], words, caps, float);
            let want = if unconst_nv { *unflushed } else { *console };
            compiled.assert_host_exact(*inputs, want, base(), &format!("{name} {float:?}"));
        }
    }
}

/// The bare host roots of the RADV ACO `Exact` path read a negative subnormal as `-0` too, by an explicit flush or by the host's.
#[test]
fn radv_exact_roots_read_a_negative_subnormal_as_negative_zero() {
    for caps in Fp32Caps::ALL {
        for (name, opcode, want) in [("v_sqrt_f32", SQRT, NZERO), ("v_rsq_f32", RSQ, NINF), ("v_log_f32", LOG, NINF)] {
            let compiled = CompiledAlu::compile_radv_aco(&[], &[vop1(opcode, 3, 0)], caps, FloatContract::Exact);
            for x in [0x8000_0001, NSUB, 0x807F_FFFF, NZERO] {
                compiled.assert_host_exact([x, 0, 0, 0], want, base(), name);
            }
        }
    }
}

/// No dropped flush may turn a non-NaN console result into NaN, whatever the subnormal, its sign or the source modifiers.
#[test]
fn nv_result_is_nan_only_if_the_console_result_is() {
    let roots = [("rcp", 0x1AA), ("rcp_iflag", 0x1AB), ("rsq", 0x1AE), ("sqrt", 0x1B3), ("log", 0x1A7), ("fract", 0x1A0), ("sin", 0x1B5), ("cos", 0x1B6)];
    let is_nan = |b: u32| f32::from_bits(b).is_nan();
    let mut checked = 0;
    let mut check = |label: &str, console: &CompiledAlu, nv: &CompiledAlu, inputs: [u32; 4]| {
        for (c, n) in console.evals.iter().zip(&nv.evals) {
            let want = c.eval_host(inputs, base())[0].1;
            for (host, got) in n.eval_host(inputs, base()) {
                assert!(!is_nan(got) || is_nan(want), "{label} host={host} inputs={inputs:#x?}: NaN, console {want:#010x}");
                checked += 1;
            }
        }
    };
    let subnormals = [1u32, 0x1000, 0x0020_0000, SUB, 0x007F_FFFF].into_iter().flat_map(|m| [m, m | NZERO]);
    for (name, opcode) in roots {
        for (abs, neg) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let inst = vop3_v3(opcode, 0, abs, neg, 0, false);
            let console = CompiledAlu::compile_selected_with(&[], &inst, Fp32Caps::DENIED, FloatContract::Exact);
            let nv = CompiledAlu::compile_selected_with(&[], &inst, Fp32Caps::DENIED, FloatContract::NvObservation);
            for x in subnormals.clone() {
                check(&format!("v_{name}_f32 abs={abs} neg={neg}"), &console, &nv, [x, 0, 0, 0]);
            }
        }
    }
    // A compare has no NaN result, so its class is held to the ordered and unordered tests: a subnormal is never unordered.
    let select = vop3_srcs(0x101, [128, 242, 106]);
    for opcode in [0x01u32, 0x07, 0x08, 0x0E] {
        let program = [&[(0x3E << 25) | (opcode << 17) | 256 | 1][..], &select[..]].concat();
        let console = compile_vcc(&program, Fp32Caps::DENIED, FloatContract::Exact);
        let nv = compile_vcc(&program, Fp32Caps::DENIED, FloatContract::NvObservation);
        for x in subnormals.clone() {
            check(&format!("v_cmp {opcode:#x}"), &console, &nv, [x, 1.0f32.to_bits(), 0, 0]);
            if matches!(opcode, 0x07 | 0x08) {
                let want = if opcode == 0x07 { 1.0f32.to_bits() } else { 0 };
                nv.assert_host_exact([x, 0, 0, 0], want, base(), "ordered/unordered of a subnormal");
            }
        }
    }
    assert!(checked >= 8 * 4 * 10, "checked {checked}");
}

/// `v_cmp_lt_f32 vcc, <src>, v0; v_cndmask_b32 v3, 0, 1.0, vcc`: a literal zero keeps the console branch, a runtime zero does not.
#[test]
fn compare_against_literal_zero_keeps_the_console_branch() {
    let one = 0x3F80_0000u32;
    let select = vop3_srcs(0x101, [128, 242, 106]);
    let lt = |src0: u32, vsrc1: u32| (0x3E << 25) | (0x01 << 17) | (vsrc1 << 9) | src0;
    let program = |cmp: u32| [&[cmp][..], &select[..]].concat();
    let (literal, runtime) = (program(lt(128, 0)), program(lt(256 + 1, 0)));
    for (float, caps, unconst_nv) in cells() {
        let lit = compile_vcc(&literal, caps, float);
        let run = compile_vcc(&runtime, caps, float);
        lit.assert_host_exact([SUB, 0, 0, 0], 0, base(), &format!("0.0 < +sub literal {float:?}"));
        lit.assert_host_exact([0x0080_0000, 0, 0, 0], one, base(), &format!("0.0 < FLT_MIN literal {float:?}"));
        run.assert_host_exact([SUB, 0, 0, 0], if unconst_nv { one } else { 0 }, base(), &format!("v1 < +sub runtime {float:?}"));
        run.assert_host_exact([0x0080_0000, 0, 0, 0], one, base(), &format!("v1 < FLT_MIN runtime {float:?}"));
    }
}

/// The console gives `0` for a zero or subnormal legacy factor against `rcp(0)`, `rsq(0)` and `log2(0)`; losing that once painted dark blotches.
#[test]
fn legacy_multiply_of_a_subnormal_by_an_infinite_root_is_zero() {
    for (float, caps, _) in cells() {
        // The Exact host-FTZ entry tests unflushed factor bits for zero: the gap `v2_legacy_mul_zero_test_follows_the_guest_input_mode` records.
        if caps.ftz32 {
            continue;
        }
        for (name, root) in [("rcp", RCP), ("rcp_iflag", 0x2B), ("rsq", RSQ), ("log2", LOG)] {
            let program = [vop1(root, 2, 1), vop2(0x07, 0, 2)];
            let compiled = CompiledAlu::compile_selected_with(&[], &program, caps, float);
            for factor in [0, 1, NSUB, SUB] {
                for src in [0, NZERO] {
                    let label = format!("v_mul_legacy_f32({factor:#x}, {name}({src:#x})) {float:?}");
                    compiled.assert_host_exact([factor, src, 0, 0], 0, base(), &label);
                }
            }
        }
    }
}

/// `sin(subnormal)` and `fract(subnormal)` are subnormal once their input flush is gone, so the legacy multiply behind them must flush again.
#[test]
fn legacy_multiply_flushes_factors_whose_producer_lost_its_flush() {
    for (float, caps, _) in cells() {
        if caps.ftz32 {
            continue;
        }
        for (name, producer) in [("sin", 0x35), ("fract", 0x20)] {
            let program = [vop1(producer, 0, 0), vop1(RCP, 2, 1), vop2(0x07, 0, 2)];
            let compiled = CompiledAlu::compile_selected_with(&[], &program, caps, float);
            compiled.assert_host_exact([0x1000, 0, 0, 0], 0, base(), &format!("v_mul_legacy_f32({name}(+sub), rcp(0)) {float:?}"));
        }
    }
}

/// The evaluator takes no store for a result that goes anywhere but into the entry the plan names.
#[test]
fn a_store_into_another_entry_is_no_result() {
    use vesuvite_gpu_abi::push_plan::{Kind, Side, StagePlan, Wanted, What};
    let opts = SpirvOptions { compiler: CompilerProvenance::V2, host_wave: Some(Width::W32), ..alu_options() };
    let words = build_f16_words_with_dst(&[], &[vop1(RCP, 3, 0)]);
    let shader = vesuvite_shader::translate_raw_selected(&minimal_osg1_dxbc(), &alu_test_cs(&words, false), &opts).unwrap().translated.shader;
    let plan = shader.push_plan.clone().unwrap();
    assert_eq!(check_layout(&shader.spirv, &plan), Ok(()));

    let other = StagePlan::seal(Side::Compute, plan.roots.clone(), vec![Wanted { slot: 1, entry: 1, what: What::Slot }], None, 0).unwrap();
    assert!(check_layout(&shader.spirv, &other).is_err(), "the output is entry 0, the plan has entry 1");

    // Each time one operand of the module is another: `at` counts from the instruction's head.
    let id_of = |word: u32| spv_operands(&shader.spirv, 43).find(|c| c.len() == 3 && c[2] == word).expect("a constant")[1];
    let patched = |is: &dyn Fn(&[u32]) -> bool, at: usize, to: u32| {
        let (mut words, mut head, mut turned) = (shader.spirv.clone(), 5, 0);
        while head < words.len() {
            let len = (words[head] >> 16) as usize;
            if is(&words[head..head + len]) {
                words[head + at] = to;
                turned += 1;
            }
            head += len;
        }
        assert!(turned > 0, "nothing to turn");
        check_layout(&words, &plan).expect_err("a wrong store")
    };
    let [store] = spv_operands(&shader.spirv, 62).collect::<Vec<_>>()[..] else { panic!("one store") };
    let chain = spv_operands(&shader.spirv, 65).find(|w| w[1] == store[0]).expect("its pointer");
    let (slot_word, input) = (id_of(plan.place(1, 0, Kind::Slot).unwrap().into()), id_of(input_root().at.into()));
    let why = patched(&|w| w[0] as u16 == 65 && w.len() == 6 && w[5] == slot_word, 5, input);
    assert!(why.contains("slot"), "the slot is read from the first input: {why}");
    let why = patched(&|w| w[0] as u16 == 71 && w[1] == chain[2] && w[2] == 33, 3, 1);
    assert!(why.contains("binding"), "the images' binding: {why}");
    let why = patched(&|w| w[0] as u16 == 65 && w[2] == store[0], 6, chain[4]);
    assert!(why.contains("dword"), "the first byte of the descriptor: {why}");
}

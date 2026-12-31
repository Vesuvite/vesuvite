//! Unfused f32 multiply-adds against an integer binary32 reference; `CompiledAlu` verifies `Module` and `HostModule` after every pass, then runs `spirv-val`.
#[path = "support/alu_modes.rs"]
#[allow(dead_code)]
mod alu_modes;
#[path = "support/soft_f32.rs"]
mod soft_f32;
#[path = "support/spv_eval.rs"]
#[allow(dead_code)]
mod spv_eval;

use alu_modes::*;
use vesuvite_shader::FloatContract;
use vesuvite_shader::v2::contracts::EntryFp32Mode;
use soft_f32::*;
use spv_eval::*;

const MAD: u32 = 0x141;
const MAC_VOP2: u32 = 0x1F;
const MAC_VOP3: u32 = 0x11F;
const MADMK: u32 = 0x20;
const MADAK: u32 = 0x21;
const MAD_LEGACY: u32 = 0x140;
const LITERAL: u32 = 255;

const ONE: u32 = 0x3F80_0000;
const NONE: u32 = ONE | SIGN;
const HALF: u32 = 0x3F00_0000;
const TWO: u32 = 0x4000_0000;
const MIN: u32 = 0x0080_0000;
const MAX: u32 = 0x7F7F_FFFF;
const SUB: u32 = 0x0040_0000;
const SNAN: u32 = 0x7F80_0001;
/// `1 + 2^-12`: its square needs 25 bits.
const WIDE: u32 = 0x3F80_0800;

const CAPS: [Fp32Caps; 3] = [Fp32Caps::DENIED, Fp32Caps::FTZ_ONLY, Fp32Caps::PRESERVE_ONLY];
const CONTRACTS: [FloatContract; 2] = [FloatContract::Exact, FloatContract::NvObservation];

#[derive(Clone, Copy, Debug, Default)]
struct Mods {
    abs: u8,
    neg: u8,
    omod: u8,
    clamp: bool,
}

/// What the lowering owes for a denormal: the console flush, or `NvObservation` on a denorm-unconstrained host, which keeps every subnormal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Denorms {
    Console,
    Kept,
}

/// `D = clamp(omod(rnd(rnd(S0 * S1) + S2)))`; the f32 multiply-add flushes its inputs, product and result whatever MODE says.
fn mad(src: [u32; 3], mods: Mods, mode: GuestMode, denorms: Denorms) -> u32 {
    let flush = |x: u32| if denorms == Denorms::Console { ftz(x) } else { x };
    let [a, b, c] = std::array::from_fn(|k| {
        let x = flush(src[k]);
        let x = if mods.abs >> k & 1 != 0 { x & !SIGN } else { x };
        if mods.neg >> k & 1 != 0 { x ^ SIGN } else { x }
    });
    let mut r = flush(add(flush(mul(a, b)), c));
    if mods.omod != 0 && mode.applies_omod() {
        r = if is_zero(r) { 0 } else { flush(mul(r, [0, TWO, 0x4080_0000, HALF][usize::from(mods.omod)])) };
    }
    if mods.clamp { clamp01(r, mode.dx10_clamp) } else { r }
}

/// NaN payloads of f32 add and multiply belong to the host under both contracts, so any NaN equals any NaN.
fn same(a: u32, b: u32) -> bool {
    a == b || is_nan(a) && is_nan(b)
}

fn denorms_of(float: FloatContract, eval: &SpvCsEval) -> Denorms {
    if float == FloatContract::NvObservation && eval.module.denorm32 == EntryFp32Mode::Unconstrained {
        Denorms::Kept
    } else {
        Denorms::Console
    }
}

/// Runs `program` in every contract, host capability, wave width and optimizer setting; `want` maps the register inputs to the reference result.
fn check(name: &str, program: &[u32], mode: GuestMode, inputs: &[[u32; 4]], want: impl Fn([u32; 4], Denorms) -> u32) {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let mut kept = 0;
    for float in CONTRACTS {
        for caps in CAPS {
            let compiled = CompiledAlu::compile_selected_with(&mode.prefix(), program, caps, float);
            for (eval, target) in compiled.evals.iter().zip(&compiled.labels) {
                let denorms = denorms_of(float, eval);
                kept += usize::from(denorms == Denorms::Kept);
                for &row in inputs {
                    let want = want(row, denorms);
                    for (host, got) in eval.eval_host(row, base) {
                        assert!(
                            same(got, want),
                            "{name} {mode:?} [{target} host={host}] {row:#010x?}: got {got:#010x}, reference {want:#010x}"
                        );
                    }
                }
            }
        }
    }
    assert!(kept > 0, "{name} {mode:?}: no NvObservation cell on a denorm-unconstrained host");
}

fn mad3(opcode: u32, mods: Mods) -> Vec<u32> {
    vop3_v3(opcode, 0, mods.abs, mods.neg, mods.omod, mods.clamp).to_vec()
}

fn vop2(opcode: u32, dst: u32, src0: u32, vsrc1: u32) -> u32 {
    (opcode << 25) | (dst << 17) | (vsrc1 << 9) | src0
}

/// Register forms: `(name, program, registers feeding S0, S1 and S2)`; `v3` holds the `v_mac` accumulator.
fn register_forms(mods: Mods) -> Vec<(&'static str, Vec<u32>, [usize; 3])> {
    let mut forms = vec![("v_mad_f32", mad3(MAD, mods), [0, 1, 2])];
    if mods.abs & 4 == 0 && mods.neg & 4 == 0 {
        forms.push(("v_mac_f32 vop3", mad3(MAC_VOP3, mods), [0, 1, 3]));
    }
    if (mods.abs, mods.neg, mods.omod, mods.clamp) == (0, 0, 0, false) {
        forms.push(("v_mac_f32", vop2_v3_v0_v1(MAC_VOP2).to_vec(), [0, 1, 3]));
    }
    forms
}

fn check_forms(mods: Mods, mode: GuestMode, triples: &[[u32; 3]]) {
    for (name, program, regs) in register_forms(mods) {
        let inputs: Vec<[u32; 4]> = triples.iter().map(|t| place(*t, regs)).collect();
        check(&format!("{name} {mods:?}"), &program, mode, &inputs, |v, d| mad(regs.map(|r| v[r]), mods, mode, d));
    }
}

/// Register inputs holding `src` in `regs`, with a value in the unused register that would show if it were read.
fn place(src: [u32; 3], regs: [usize; 3]) -> [u32; 4] {
    let mut v = [0x4640_E400; 4];
    for (r, x) in regs.into_iter().zip(src) {
        v[r] = x;
    }
    v
}

fn cross(values: &[u32]) -> Vec<[u32; 3]> {
    let pairs = |a: u32| values.iter().flat_map(move |&b| values.iter().map(move |&c| [a, b, c]));
    values.iter().flat_map(|&a| pairs(a)).collect()
}

fn with_signs(magnitudes: &[u32]) -> Vec<u32> {
    magnitudes.iter().flat_map(|&m| [m, m | SIGN]).collect()
}

fn lcg(seed: u64) -> impl FnMut() -> u32 {
    let mut state = seed;
    move || {
        state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
        (state >> 32) as u32
    }
}

/// `n` triples of ordinary values whose double rounding differs from one fused rounding.
fn fused_differs(n: usize) -> Vec<[u32; 3]> {
    let mut next = lcg(0x0FED_CBA9);
    let mut found = Vec::new();
    for _ in 0..100_000 {
        // Exponents near 0 with an addend cancelling most of the product.
        let mut value = || ONE & 0x7F00_0000 | next() & 0x80FF_FFFF;
        let (a, b, jitter) = (value(), value(), value() & 0xFF);
        let c = mul(a, b) ^ SIGN ^ jitter;
        if fma(a, b, c) != add(mul(a, b), c) {
            found.push([a, b, c]);
            if found.len() == n {
                break;
            }
        }
    }
    assert_eq!(found.len(), n);
    found
}

#[test]
fn reference_agrees_with_ieee_host_arithmetic() {
    let f = f32::from_bits;
    let specials = with_signs(&[0, 1, SUB, 0x007F_FFFF, MIN, MIN + 1, HALF, ONE, WIDE, TWO, 0x7F00_0000, MAX, INF, QNAN, SNAN]);
    let mut next = lcg(0x1234_5678);
    let mut near = lcg(0x8765_4321);
    let random = std::iter::repeat_with(|| [next(), next(), next()]).take(300_000);
    let close = std::iter::repeat_with(|| [near(), near(), near()].map(|x| x & 0x81FF_FFFF | 0x1F00_0000)).take(100_000);
    let tiny = fused_differs(500);
    for [a, b, c] in cross(&specials).into_iter().chain(random).chain(close).chain(tiny) {
        assert!(same(mul(a, b), (f(a) * f(b)).to_bits()), "{a:#x} * {b:#x}");
        assert!(same(add(a, c), (f(a) + f(c)).to_bits()), "{a:#x} + {c:#x}");
        assert!(same(fma(a, b, c), f(a).mul_add(f(b), f(c)).to_bits()), "fma({a:#x}, {b:#x}, {c:#x})");
    }
}

#[test]
fn product_and_sum_round_separately() {
    let mut triples = vec![
        [WIDE, WIDE, 0xBF80_1000],
        [0x3F7F_FFFF, 0x3F80_0001, NONE],
        [0x7F00_0000, TWO, 0xFF00_0000],
        [MIN, HALF, MIN | SIGN],
        [MIN | SIGN, 0x3F40_0000, 0x0C80_0000],
    ];
    triples.extend(fused_differs(200));
    for &[a, b, c] in &triples {
        let want = mad([a, b, c], Mods::default(), GuestMode::ENTRY, Denorms::Console);
        let fused = ftz(f32::from_bits(a).mul_add(f32::from_bits(b), f32::from_bits(c)).to_bits());
        assert_ne!(want, fused, "[{a:#x}, {b:#x}, {c:#x}] cannot tell a fused multiply-add apart");
    }
    check_forms(Mods::default(), GuestMode::ENTRY, &triples);
    for &[a, b, k] in &triples[..8] {
        check("v_madak_f32", &[vop2(MADAK, 3, 256, 1), k], GuestMode::ENTRY, &[[a, b, 0, 0]], |v, d| {
            mad([v[0], v[1], k], Mods::default(), GuestMode::ENTRY, d)
        });
    }
}

/// Signed zeros, `0 * Inf`, `Inf - Inf`, NaNs, subnormals and overflow in every operand position.
#[test]
fn special_values_follow_the_ieee_rules_of_a_flushing_multiply_add() {
    let entry = GuestMode::ENTRY;
    let plain = |src| mad(src, Mods::default(), entry, Denorms::Console);
    let pins = [
        ([0, INF, ONE], QNAN, "0 * Inf"),
        ([SUB, INF, ONE], QNAN, "a subnormal factor is zero"),
        ([0, QNAN, ONE], QNAN, "0 * NaN"),
        ([SIGN, ONE, 0], 0, "-0 + +0"),
        ([SIGN, ONE, SIGN], SIGN, "-0 + -0"),
        ([MIN | SIGN, HALF, SIGN], SIGN, "a flushed negative product is -0"),
        ([MIN | SIGN, HALF, 0], 0, "a flushed negative product plus +0"),
        ([ONE, ONE, NONE], 0, "exact cancellation"),
        ([MAX, TWO, 0], INF, "product overflow"),
        ([MAX, TWO, MAX | SIGN], INF, "an overflowed product stays infinite"),
        ([MAX, TWO, INF | SIGN], QNAN, "Inf - Inf"),
        ([MAX, ONE, MAX], INF, "sum overflow"),
        ([ONE, ONE, SNAN], QNAN, "signalling addend"),
    ];
    for (src, want, what) in pins {
        assert!(same(plain(src), want), "{what}");
    }
    let values = with_signs(&[0, 1, SUB, MIN, HALF, ONE, 0x7F00_0000, MAX, INF, QNAN, SNAN]);
    let mut triples = cross(&values);
    triples.extend(pins.map(|(src, ..)| src));
    check_forms(Mods::default(), entry, &triples);
}

/// Each MODE field on its own and all together: FP_DENORM never reaches the multiply-add, IEEE changes no value, DX10_CLAMP decides a clamped NaN.
#[test]
fn mode_state_changes_only_a_clamped_nan() {
    let triples = cross(&[0, SIGN, SUB, SUB | SIGN, MIN, MIN | SIGN, HALF, ONE, INF, QNAN, SNAN]);
    for denorm32 in GuestDenorm32::ALL {
        for (ieee, dx10_clamp) in [(false, true), (true, true), (false, false), (true, false)] {
            for clamp in [false, true] {
                check_forms(Mods { clamp, ..Mods::default() }, GuestMode { denorm32, ieee, dx10_clamp }, &triples);
            }
        }
    }
    let nan = |dx10_clamp| mad([0, INF, 0], Mods { clamp: true, ..Mods::default() }, GuestMode { dx10_clamp, ..GuestMode::ENTRY }, Denorms::Console);
    assert_eq!(nan(true), 0);
    assert!(is_nan(nan(false)));
}

#[test]
fn source_modifiers_apply_per_operand_with_abs_before_neg() {
    let triples = cross(&[0, SIGN, SUB | SIGN, MIN | SIGN, HALF, NONE, WIDE | SIGN, INF, INF | SIGN, QNAN]);
    let single = (0..3).flat_map(|k| [(1 << k, 0), (0, 1 << k), (1 << k, 1 << k)]);
    let combined = [(0b111, 0), (0, 0b111), (0b111, 0b111), (0b011, 0b101), (0b010, 0b001), (0b001, 0b011), (0b011, 0b010)];
    for (abs, neg) in single.chain(combined) {
        check_forms(Mods { abs, neg, ..Mods::default() }, GuestMode::ENTRY, &triples);
    }
}

/// OMOD applies after the result flush, turns `-0` into `+0`, and is ignored under IEEE or enabled output denormals; clamp comes last.
#[test]
fn output_modifiers_follow_the_mode_register() {
    let mut triples = cross(&with_signs(&[0, SUB, MIN, HALF, ONE, 0x3E80_0000, 0x7E80_0000, MAX, INF]));
    triples.extend([[MIN, HALF, 0], [MIN | SIGN, 0x3F80_0800, 0], [ONE, QNAN, 0], [0x00FF_FFFF, ONE, 0], [0x80FF_FFFF, ONE, 0]]);
    let entry = GuestMode::ENTRY;
    let modes = [
        entry,
        GuestMode { ieee: true, ..entry },
        GuestMode { denorm32: GuestDenorm32::FlushOutput, ..entry },
        GuestMode { denorm32: GuestDenorm32::FlushInput, ..entry },
        GuestMode { denorm32: GuestDenorm32::Preserve, ieee: true, dx10_clamp: false },
    ];
    let doubled = Mods { omod: 1, ..Mods::default() };
    assert_eq!(modes.map(|m| mad([ONE, ONE, 0], doubled, m, Denorms::Console)), [TWO, ONE, TWO, ONE, ONE]);
    for mode in modes {
        for omod in 1..=3 {
            for clamp in [false, true] {
                check_forms(Mods { omod, clamp, ..Mods::default() }, mode, &triples);
            }
        }
    }
}

#[test]
fn literal_operands_keep_their_slot_and_their_bits() {
    let entry = GuestMode::ENTRY;
    let none = Mods::default();
    let registers = [ONE, 0x4040_0000, 0, SIGN, SUB | SIGN, MIN | SIGN, MAX, INF, SNAN];
    let inputs: Vec<[u32; 4]> = registers.iter().flat_map(|&a| registers.map(|b| [a, b, 0x40E0_0000, 0x4110_0000])).collect();
    let (two, three, five) = (TWO, 0x4040_0000, 0x40A0_0000);
    assert_eq!(mad([two, three, five], none, entry, Denorms::Console), 11.0f32.to_bits());
    for k in [five, SUB, SUB | SIGN, 1, SIGN, MIN, MAX, QNAN, SNAN, INF, INF | SIGN] {
        check(&format!("v_madak_f32 K={k:#x}"), &[vop2(MADAK, 3, 256, 1), k], entry, &inputs, |v, d| mad([v[0], v[1], k], none, entry, d));
        check(&format!("v_madmk_f32 K={k:#x}"), &[vop2(MADMK, 3, 256, 1), k], entry, &inputs, |v, d| mad([v[0], k, v[1]], none, entry, d));
        for slot in 0..3 {
            let mut src = [256, 257, 258];
            src[slot] = LITERAL;
            let program = [vop3_srcs(MAD, src).as_slice(), &[k]].concat();
            check(&format!("v_mad_f32 S{slot}={k:#x}"), &program, entry, &inputs, |v, d| {
                let mut x = [v[0], v[1], v[2]];
                x[slot] = k;
                mad(x, none, entry, d)
            });
        }
    }
}

#[test]
fn accumulator_may_alias_the_factors() {
    let entry = GuestMode::ENTRY;
    let values = with_signs(&[0, SUB, MIN, HALF, WIDE, 0x4040_0000, MAX, INF, QNAN]);
    let inputs: Vec<[u32; 4]> = values.iter().flat_map(|&a| values.iter().map(move |&d| [a, WIDE, 0, d])).collect();
    let programs: [(&str, Vec<u32>, fn([u32; 4]) -> Vec<[u32; 3]>); 5] = [
        ("v_mac_f32 v3, v3, v0", vec![vop2(MAC_VOP2, 3, 256 + 3, 0)], |v| vec![[v[3], v[0], v[3]]]),
        ("v_mac_f32 v3, v0, v3", vec![vop2(MAC_VOP2, 3, 256, 3)], |v| vec![[v[0], v[3], v[3]]]),
        ("v_mac_f32 v3, v3, v3", vec![vop2(MAC_VOP2, 3, 256 + 3, 3)], |v| vec![[v[3]; 3]]),
        ("v_mad_f32 v3, v3, v3, v3", vop3_srcs(MAD, [259; 3]).to_vec(), |v| vec![[v[3]; 3]]),
        ("v_mac_f32 v3, v0, v1 twice", vec![vop2(MAC_VOP2, 3, 256, 1); 2], |v| vec![[v[0], v[1], v[3]], [v[0], v[1], 0]]),
    ];
    for (name, program, steps) in &programs {
        check(name, program, entry, &inputs, |v, d| {
            let steps = steps(v);
            let first = mad(steps[0], Mods::default(), entry, d);
            steps.get(1).map_or(first, |s| mad([s[0], s[1], first], Mods::default(), entry, d))
        });
    }
}

/// The `NvObservation` relaxations on a denorm-unconstrained host, each against its console value: no f32 subnormal is flushed on input, product or result.
#[test]
fn nv_observation_keeps_the_subnormals_the_console_flushes() {
    let rows = [
        ([SUB, 0x7F00_0000, 0], 0, ONE, "subnormal factor"),
        ([ONE, 0, SUB], 0, SUB, "subnormal addend"),
        ([MIN, HALF, MIN | SIGN], MIN | SIGN, SUB | SIGN, "subnormal product and result"),
        ([MIN | SIGN, 0x3F40_0000, 0x0C80_0000], 0x0C80_0000, 0x0C7F_FFFF, "subnormal product into a normal sum"),
        ([1, INF, 0], QNAN, INF, "subnormal * Inf"),
    ];
    for (src, console, kept, what) in rows {
        let value = |d| mad(src, Mods::default(), GuestMode::ENTRY, d);
        assert!(same(value(Denorms::Console), console) && same(value(Denorms::Kept), kept), "{what}");
    }
    check_forms(Mods::default(), GuestMode::ENTRY, &rows.map(|(src, ..)| src));
}

/// GFX10.3 decodes VOP3 0x140 as `v_fma_legacy_f32`: a zero factor gives a `+0` product against Inf and NaN, and the sum is fused.
#[test]
fn legacy_multiply_add_zeroes_what_the_ieee_one_makes_nan() {
    let legacy = |[a, b, c]: [u32; 3]| {
        let [a, b, c] = [a, b, c].map(ftz);
        ftz(if is_zero(a) || is_zero(b) { add(0, c) } else { fma(a, b, c) })
    };
    let zero_wins = cross(&[0, SIGN, INF, INF | SIGN, QNAN, ONE]).into_iter().filter(|&[a, b, _]| is_zero(a) || is_zero(b));
    let rows: Vec<[u32; 3]> = zero_wins.chain([[SIGN, ONE, SIGN], [WIDE, WIDE, 0xBF80_1000], [MAX, TWO, MAX | SIGN]]).collect();
    let differs = |src: &&[u32; 3]| !same(legacy(**src), mad(**src, Mods::default(), GuestMode::ENTRY, Denorms::Console));
    assert!(rows.iter().filter(differs).count() >= 60);
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    for float in CONTRACTS {
        for caps in CAPS {
            let compiled = CompiledAlu::compile_selected_with(&[], &mad3(MAD_LEGACY, Mods::default()), caps, float);
            for (eval, target) in compiled.evals.iter().zip(&compiled.labels) {
                for &src in &rows {
                    // NvObservation takes a bare runtime factor as finite and drops its zero test: `0 * Inf` is outside the contract, and `-0 * 1` keeps its sign.
                    if float == FloatContract::NvObservation && src[..2].iter().any(|x| x & INF == INF) {
                        continue;
                    }
                    let want = if float == FloatContract::Exact { legacy(src) } else { fma(src[0], src[1], src[2]) };
                    for (host, got) in eval.eval_host(place(src, [0, 1, 2]), base) {
                        assert!(same(got, want), "v_mad_legacy_f32 [{target} host={host}] {src:#010x?}: got {got:#010x}, reference {want:#010x}");
                    }
                }
            }
        }
    }
}

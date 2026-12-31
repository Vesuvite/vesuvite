//! Bounded (~1-2s) special-value FP32 differential oracle across all 16 RDNA2 FP ops and 2-3-op chains.
#[path = "support/spv_eval.rs"]
#[allow(dead_code)]
mod spv_eval;
#[path = "support/fp_diff_chains.rs"]
mod fp_diff_chains;

use fp_diff_chains::chain_catalog;
use vesuvite_shader::FloatContract;
use spv_eval::{Fp32Caps, Fp32EvalCfg, compile_single_v2, flush_f32_denorm, host_f16_to_f32};

const SPECIAL_F32: [u32; 13] = [
    0x0000_0000, // +0.0
    0x8000_0000, // -0.0
    0x0000_0001, // +subnorm
    0x8000_0001, // -subnorm
    0x0040_0000, // +2^-127, whose reciprocal is finite
    0x8040_0000, // -2^-127
    0x0080_0000, // +FLT_MIN
    0x8080_0000, // -FLT_MIN
    0x3F80_0000, // +1.0
    0xBF80_0000, // -1.0
    0x7F80_0000, // +Inf
    0xFF80_0000, // -Inf
    0x7FC0_0000, // qNaN
];

const fn pack16(lo: u16, hi: u16) -> u32 {
    (lo as u32) | ((hi as u32) << 16)
}

// Non-canceling f16x2 pairs so Dot2 Exact (single-rounded) and NvObservation (two FMAs) agree on all f32 acc values.
const DOT2_A_PAIRS: [u32; 11] = [
    pack16(0x0000, 0x0000),
    pack16(0x8000, 0x8000),
    pack16(0x0001, 0x0000),
    pack16(0x8001, 0x0000),
    pack16(0x3C00, 0x0000),
    pack16(0xBC00, 0x0000),
    pack16(0x3C00, 0x3C00),
    pack16(0xBC00, 0xBC00),
    pack16(0x7C00, 0x0000),
    pack16(0xFC00, 0x0000),
    pack16(0x7E00, 0x0000),
];

const DOT2_B_PAIRS: [u32; 7] = [
    pack16(0x0000, 0x0000),
    pack16(0x8000, 0x8000),
    pack16(0x3C00, 0x3C00),
    pack16(0xBC00, 0xBC00),
    pack16(0x7C00, 0x0000),
    pack16(0xFC00, 0x0000),
    pack16(0x7E00, 0x0000),
];

const MIX_F16_SRCS: [u32; 9] = [0x0000, 0x8000, 0x0001, 0x8001, 0x3C00, 0xBC00, 0x7C00, 0xFC00, 0x7E00];

const IMM_0: u32 = 128;
const IMM_1: u32 = 242;
const IMM_NEG1: u32 = 243;

#[derive(Clone, Copy, Debug)]
enum Src {
    Reg(u8),
    Zero,
    One,
    NegOne,
}

impl Src {
    fn encode(self) -> u32 {
        match self {
            Self::Reg(r) => 256 + u32::from(r),
            Self::Zero => IMM_0,
            Self::One => IMM_1,
            Self::NegOne => IMM_NEG1,
        }
    }

    fn read(self, regs: &[u32; 6]) -> u32 {
        match self {
            Self::Reg(r) => regs[usize::from(r)],
            Self::Zero => 0x0000_0000,
            Self::One => 0x3F80_0000,
            Self::NegOne => 0xBF80_0000,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpKind {
    Add { clamp: bool },
    Sub { clamp: bool },
    Mul { clamp: bool },
    Mad { clamp: bool },
    Fma { clamp: bool },
    LegacyMul { clamp: bool },
    LegacyMad { clamp: bool },
    FmaMixF32 { clamp: bool },
    FmaMixMixed { clamp: bool },
    Dot2 { clamp: bool },
    Min { clamp: bool },
    Max { clamp: bool },
    Med3 { clamp: bool },
    Rcp,
    Rsq,
    Sqrt,
    Exp2,
    Log2,
}

impl OpKind {
    fn arity(self) -> usize {
        match self {
            Self::Rcp | Self::Rsq | Self::Sqrt | Self::Exp2 | Self::Log2 => 1,
            Self::Add { .. }
            | Self::Sub { .. }
            | Self::Mul { .. }
            | Self::LegacyMul { .. }
            | Self::Min { .. }
            | Self::Max { .. } => 2,
            Self::Mad { .. }
            | Self::Fma { .. }
            | Self::LegacyMad { .. }
            | Self::FmaMixF32 { .. }
            | Self::FmaMixMixed { .. }
            | Self::Dot2 { .. }
            | Self::Med3 { .. } => 3,
        }
    }

    fn has_clamp(self) -> bool {
        match self {
            Self::Add { clamp }
            | Self::Sub { clamp }
            | Self::Mul { clamp }
            | Self::Mad { clamp }
            | Self::Fma { clamp }
            | Self::LegacyMul { clamp }
            | Self::LegacyMad { clamp }
            | Self::FmaMixF32 { clamp }
            | Self::FmaMixMixed { clamp }
            | Self::Dot2 { clamp }
            | Self::Min { clamp }
            | Self::Max { clamp }
            | Self::Med3 { clamp } => clamp,
            Self::Rcp | Self::Rsq | Self::Sqrt | Self::Exp2 | Self::Log2 => false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Step {
    dst: u8,
    op: OpKind,
    srcs: [Src; 3],
}

fn s1(dst: u8, op: OpKind, a: Src) -> Step {
    Step { dst, op, srcs: [a, Src::Zero, Src::Zero] }
}

fn s2(dst: u8, op: OpKind, a: Src, b: Src) -> Step {
    Step { dst, op, srcs: [a, b, Src::Zero] }
}

fn s3(dst: u8, op: OpKind, a: Src, b: Src, c: Src) -> Step {
    Step { dst, op, srcs: [a, b, c] }
}

fn enc_vop1(vdst: u8, op: u32, src0: u32) -> u32 {
    0x7E00_0000 | (u32::from(vdst) << 17) | (op << 9) | src0
}

fn enc_vop3(vdst: u8, op: u32, s0: u32, s1: u32, s2: u32, clamp: bool) -> [u32; 2] {
    let w0 = (0x35 << 26) | ((op & 0x3FF) << 16) | (u32::from(clamp) << 15) | u32::from(vdst);
    let w1 = (s2 << 18) | (s1 << 9) | s0;
    [w0, w1]
}

fn enc_vop3p(vdst: u8, op: u32, opsel: u8, opsel_hi: u8, s0: u32, s1: u32, s2: u32, clamp: bool) -> [u32; 2] {
    let w0 = (0x33 << 26)
        | ((op & 0x7F) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from((opsel_hi >> 2) & 1) << 14)
        | (u32::from(opsel & 0x7) << 11)
        | u32::from(vdst);
    let w1 = (u32::from(opsel_hi & 0x3) << 27) | (s2 << 18) | (s1 << 9) | s0;
    [w0, w1]
}

fn encode_chain(steps: &[Step]) -> Vec<u32> {
    let mut words = Vec::with_capacity(steps.len() * 2);
    for &st in steps {
        let [a, b, c] = st.srcs.map(Src::encode);
        match st.op {
            OpKind::Add { clamp } => words.extend_from_slice(&enc_vop3(st.dst, 0x103, a, b, 0, clamp)),
            OpKind::Sub { clamp } => words.extend_from_slice(&enc_vop3(st.dst, 0x104, a, b, 0, clamp)),
            OpKind::Mul { clamp } => words.extend_from_slice(&enc_vop3(st.dst, 0x108, a, b, 0, clamp)),
            OpKind::Mad { clamp } => words.extend_from_slice(&enc_vop3(st.dst, 0x141, a, b, c, clamp)),
            OpKind::Fma { clamp } => words.extend_from_slice(&enc_vop3(st.dst, 0x14B, a, b, c, clamp)),
            OpKind::LegacyMul { clamp } => words.extend_from_slice(&enc_vop3(st.dst, 0x107, a, b, 0, clamp)),
            OpKind::LegacyMad { clamp } => words.extend_from_slice(&enc_vop3(st.dst, 0x140, a, b, c, clamp)),
            OpKind::FmaMixF32 { clamp } => words.extend_from_slice(&enc_vop3p(st.dst, 0x20, 0, 0b000, a, b, c, clamp)),
            OpKind::FmaMixMixed { clamp } => words.extend_from_slice(&enc_vop3p(st.dst, 0x20, 0, 0b010, a, b, c, clamp)),
            OpKind::Dot2 { clamp } => words.extend_from_slice(&enc_vop3p(st.dst, 0x13, 0, 0b011, a, b, c, clamp)),
            OpKind::Min { clamp } => words.extend_from_slice(&enc_vop3(st.dst, 0x10F, a, b, 0, clamp)),
            OpKind::Max { clamp } => words.extend_from_slice(&enc_vop3(st.dst, 0x110, a, b, 0, clamp)),
            OpKind::Med3 { clamp } => words.extend_from_slice(&enc_vop3(st.dst, 0x157, a, b, c, clamp)),
            OpKind::Rcp => words.push(enc_vop1(st.dst, 0x2A, a)),
            OpKind::Rsq => words.push(enc_vop1(st.dst, 0x2E, a)),
            OpKind::Sqrt => words.push(enc_vop1(st.dst, 0x33, a)),
            OpKind::Exp2 => words.push(enc_vop1(st.dst, 0x25, a)),
            OpKind::Log2 => words.push(enc_vop1(st.dst, 0x27, a)),
        }
    }
    words
}

fn is_nan_f32(bits: u32) -> bool {
    (bits & 0x7FFF_FFFF) > 0x7F80_0000
}

fn is_subnormal_f32(bits: u32) -> bool {
    (bits & 0x7F80_0000) == 0 && (bits & 0x7FFF_FFFF) != 0
}

fn bits_match(a: u32, b: u32) -> bool {
    (is_nan_f32(a) && is_nan_f32(b)) || a == b
}

// Standalone pure-Rust RDNA2 default FP32 guest semantics (input FTZ + output FTZ, DX10 clamp, IEEE min/max/med3).
fn guest_min(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == b {
        f32::from_bits(a.to_bits() | b.to_bits())
    } else if a < b {
        a
    } else {
        b
    }
}

fn guest_max(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == b {
        f32::from_bits(a.to_bits() & b.to_bits())
    } else if a > b {
        a
    } else {
        b
    }
}

fn guest_med3(a: f32, b: f32, c: f32) -> f32 {
    let lo = guest_min(a, b);
    let hi = guest_max(a, b);
    if a.is_nan() || b.is_nan() || c.is_nan() {
        guest_min(lo, c)
    } else {
        guest_max(lo, guest_min(hi, c))
    }
}

fn guest_clamp01(x: f32, flush_subnorm: bool) -> f32 {
    if x.is_nan() || x <= 0.0 {
        return 0.0f32;
    }
    let c = if x >= 1.0 { 1.0f32 } else { x };
    if flush_subnorm && is_subnormal_f32(c.to_bits()) { 0.0f32 } else { c }
}

fn guest_dot2_exact(a_bits: u32, b_bits: u32, acc: f32) -> f32 {
    let a0 = host_f16_to_f32(a_bits as u16);
    let a1 = host_f16_to_f32((a_bits >> 16) as u16);
    let b0 = host_f16_to_f32(b_bits as u16);
    let b1 = host_f16_to_f32((b_bits >> 16) as u16);
    // Exact in f64 because f16 products and f32 normals/zeros fit without loss on our special set.
    let p0 = a0 * b0;
    let p1 = a1 * b1;
    let s = p0 + p1;
    if !s.is_finite() || !acc.is_finite() {
        return s + acc;
    }
    let exact = f64::from(a0) * f64::from(b0) + f64::from(a1) * f64::from(b1) + f64::from(acc);
    if exact == 0.0 {
        return s + acc;
    }
    exact as f32
}

fn eval_guest_exact(steps: &[Step], inputs: [u32; 4]) -> u32 {
    let mut regs = [inputs[0], inputs[1], inputs[2], inputs[3], 0, 0];
    let ftz = |u: u32| flush_f32_denorm(f32::from_bits(u));
    for &st in steps {
        let [raw0, raw1, raw2] = st.srcs.map(|s| s.read(&regs));
        let (a, b, c) = (ftz(raw0), ftz(raw1), ftz(raw2));
        let res = match st.op {
            OpKind::Add { clamp } => finish_exact(a + b, clamp),
            OpKind::Sub { clamp } => finish_exact(a - b, clamp),
            OpKind::Mul { clamp } => finish_exact(a * b, clamp),
            OpKind::Mad { clamp } => {
                let p = flush_f32_denorm(a * b);
                finish_exact(p + c, clamp)
            }
            OpKind::Fma { clamp } => finish_exact(a.mul_add(b, c), clamp),
            OpKind::LegacyMul { clamp } => {
                let r = if a == 0.0 || b == 0.0 { 0.0f32 } else { a * b };
                finish_exact(r, clamp)
            }
            OpKind::LegacyMad { clamp } => {
                let r = if a == 0.0 || b == 0.0 { 0.0f32 + c } else { a.mul_add(b, c) };
                finish_exact(r, clamp)
            }
            OpKind::FmaMixF32 { clamp } => finish_exact(a.mul_add(b, c), clamp),
            OpKind::FmaMixMixed { clamp } => {
                let bh = host_f16_to_f32(raw1 as u16);
                finish_exact(a.mul_add(bh, c), clamp)
            }
            OpKind::Dot2 { clamp } => finish_exact(guest_dot2_exact(raw0, raw1, c), clamp),
            OpKind::Min { clamp } => finish_exact(guest_min(a, b), clamp),
            OpKind::Max { clamp } => finish_exact(guest_max(a, b), clamp),
            OpKind::Med3 { clamp } => finish_exact(guest_med3(a, b, c), clamp),
            OpKind::Rcp => finish_exact(1.0f32 / a, false),
            OpKind::Rsq => finish_exact(1.0f32 / a.sqrt(), false),
            OpKind::Sqrt => finish_exact(a.sqrt(), false),
            OpKind::Exp2 => finish_exact(a.exp2(), false),
            OpKind::Log2 => finish_exact(a.log2(), false),
        };
        regs[usize::from(st.dst)] = res;
    }
    regs[3]
}

fn finish_exact(raw: f32, clamp: bool) -> u32 {
    let f = flush_f32_denorm(raw);
    let out = if clamp { guest_clamp01(f, true) } else { f };
    out.to_bits()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaivableOp {
    Mul,
    Mad,
    Fma,
    LegacyMadAddend,
    LegacyFiniteDomain,
    Add,
    Sub,
    PostFtzOut,
    MinMaxZsuIn,
    RootIn,
}

#[derive(Clone, Copy, Debug)]
struct WaiverEvent {
    op: WaivableOp,
    arg_idx: usize,
    input_bits: u32,
}

fn read_waived_arg(events: &mut Vec<WaiverEvent>, unconst: bool, wop: WaivableOp, arg_idx: usize, bits: u32) -> f32 {
    if !unconst {
        return flush_f32_denorm(f32::from_bits(bits));
    }
    if is_subnormal_f32(bits) {
        events.push(WaiverEvent { op: wop, arg_idx, input_bits: bits });
    }
    f32::from_bits(bits)
}

fn finish_waived_step(events: &mut Vec<WaiverEvent>, unconst: bool, feeds_flush: bool, raw: f32, clamp: bool) -> u32 {
    if !unconst {
        return finish_exact(raw, clamp);
    }
    let out = if clamp { guest_clamp01(raw, feeds_flush) } else { raw };
    let bits = out.to_bits();
    if is_subnormal_f32(bits) {
        events.push(WaiverEvent { op: WaivableOp::PostFtzOut, arg_idx: 0, input_bits: bits });
    }
    bits
}

/// `Rcp` always reads its subnormal input; `Rsq`, `Log2` and `Sqrt` only when the chain proves it non-negative, since a negative one gives a NaN where the console reads `-0`.
fn roots_dropping_input_ftz(steps: &[Step]) -> Vec<bool> {
    let mut nonneg = [false; 6];
    steps
        .iter()
        .map(|st| {
            let proven = matches!(st.srcs[0], Src::Reg(r) if nonneg[usize::from(r)]);
            nonneg[usize::from(st.dst)] = matches!(st.op, OpKind::Mul { clamp: true })
                || (matches!(st.op, OpKind::Max { .. }) && st.srcs[..2].iter().any(|s| matches!(s, Src::Zero)));
            st.op == OpKind::Rcp || (proven && matches!(st.op, OpKind::Rsq | OpKind::Log2 | OpKind::Sqrt))
        })
        .collect()
}

// W23 NvObservation waived model: finite-domain LegacyMul/LegacyMad waive zero-wins across all modes; Unconstrained also elides post32/Mad-product/zsu-MinMaxMed3/Rcp/in-domain-Rsq/Log2/Sqrt input FTZ.
fn eval_nv_waived(steps: &[Step], inputs: [u32; 4], unconst: bool) -> (u32, Vec<WaiverEvent>) {
    let n = steps.len();
    let (mut step_obs, mut step_zsu, mut step_feeds_flush) = (vec![false; n], vec![false; n], vec![false; n]);
    let (mut reg_obs, mut reg_zsu, mut reg_flushes) = ([false; 6], [true; 6], [false; 6]);
    reg_obs[3] = true;
    reg_zsu[3] = false;
    let drops_flush = roots_dropping_input_ftz(steps);
    for i in (0..n).rev() {
        let dst = usize::from(steps[i].dst);
        (step_obs[i], step_zsu[i], step_feeds_flush[i]) = (reg_obs[dst], reg_zsu[dst], reg_flushes[dst]);
        (reg_obs[dst], reg_zsu[dst], reg_flushes[dst]) = (false, true, false);
        let op = steps[i].op;
        let prop_obs = matches!(op, OpKind::Min { clamp: false } | OpKind::Max { clamp: false } | OpKind::Med3 { clamp: false }) && step_obs[i]
            || (drops_flush[i] && op != OpKind::Sqrt);
        let prop_zsu = match op {
            OpKind::Exp2 | OpKind::Log2 => true,
            OpKind::Rcp | OpKind::Rsq | OpKind::Sqrt => false,
            _ if op.has_clamp() => true,
            _ => step_zsu[i],
        };
        let flushes_in = matches!(
            op,
            OpKind::FmaMixF32 { .. } | OpKind::FmaMixMixed { .. } | OpKind::Dot2 { .. }
        ) || (matches!(op, OpKind::Min { .. } | OpKind::Max { .. } | OpKind::Med3 { .. }) && !step_zsu[i])
            || (matches!(op, OpKind::Rcp | OpKind::Rsq | OpKind::Log2 | OpKind::Sqrt) && !drops_flush[i]);
        for &src in &steps[i].srcs[..op.arity()] {
            if let Src::Reg(r) = src {
                let ri = usize::from(r);
                reg_obs[ri] |= prop_obs;
                reg_zsu[ri] &= prop_zsu;
                reg_flushes[ri] |= flushes_in;
            }
        }
    }

    let mut regs = [inputs[0], inputs[1], inputs[2], inputs[3], 0, 0];
    let mut reg_may_be_inf = [false; 6];
    let mut events = Vec::new();
    let ftz_in = |u: u32| flush_f32_denorm(f32::from_bits(u));
    let src_may_be_inf = |s: Src, mbi: &[bool; 6]| match s {
        Src::Reg(r) => mbi[usize::from(r)],
        _ => false,
    };
    for (i, &st) in steps.iter().enumerate() {
        let [raw0, raw1, raw2] = st.srcs.map(|s| s.read(&regs));
        let (obs, zsu, feeds_flush) = (step_obs[i], step_zsu[i], step_feeds_flush[i]);
        let (inf0, inf1, inf2) = (
            src_may_be_inf(st.srcs[0], &reg_may_be_inf),
            src_may_be_inf(st.srcs[1], &reg_may_be_inf),
            src_may_be_inf(st.srcs[2], &reg_may_be_inf),
        );
        let finish_strict_out = |raw: f32, clamp: bool| -> u32 {
            if !unconst {
                return finish_exact(raw, clamp);
            }
            let r = if obs { flush_f32_denorm(raw) } else { raw };
            (if clamp { guest_clamp01(r, obs || feeds_flush) } else { r }).to_bits()
        };
        let res = match st.op {
            OpKind::Add { clamp } => {
                let a = read_waived_arg(&mut events, unconst, WaivableOp::Add, 0, raw0);
                let b = read_waived_arg(&mut events, unconst, WaivableOp::Add, 1, raw1);
                finish_waived_step(&mut events, unconst, feeds_flush, a + b, clamp)
            }
            OpKind::Sub { clamp } => {
                let a = read_waived_arg(&mut events, unconst, WaivableOp::Sub, 0, raw0);
                let b = read_waived_arg(&mut events, unconst, WaivableOp::Sub, 1, raw1);
                finish_waived_step(&mut events, unconst, feeds_flush, a - b, clamp)
            }
            OpKind::Mul { clamp } => {
                let a = read_waived_arg(&mut events, unconst, WaivableOp::Mul, 0, raw0);
                let b = read_waived_arg(&mut events, unconst, WaivableOp::Mul, 1, raw1);
                finish_waived_step(&mut events, unconst, feeds_flush, a * b, clamp)
            }
            OpKind::Mad { clamp } => {
                let a = read_waived_arg(&mut events, unconst, WaivableOp::Mad, 0, raw0);
                let b = read_waived_arg(&mut events, unconst, WaivableOp::Mad, 1, raw1);
                let c = read_waived_arg(&mut events, unconst, WaivableOp::Mad, 2, raw2);
                let p = if !unconst {
                    flush_f32_denorm(a * b)
                } else {
                    let prod = a * b;
                    if is_subnormal_f32(prod.to_bits()) {
                        events.push(WaiverEvent { op: WaivableOp::PostFtzOut, arg_idx: 0, input_bits: prod.to_bits() });
                    }
                    prod
                };
                finish_waived_step(&mut events, unconst, feeds_flush, p + c, clamp)
            }
            OpKind::Fma { clamp } => {
                let a = read_waived_arg(&mut events, unconst, WaivableOp::Fma, 0, raw0);
                let b = read_waived_arg(&mut events, unconst, WaivableOp::Fma, 1, raw1);
                let c = read_waived_arg(&mut events, unconst, WaivableOp::Fma, 2, raw2);
                finish_waived_step(&mut events, unconst, feeds_flush, a.mul_add(b, c), clamp)
            }
            OpKind::LegacyMul { clamp } => {
                let (ea, eb) = (ftz_in(raw0), ftz_in(raw1));
                let exact_r = if ea == 0.0 || eb == 0.0 { 0.0f32 } else { ea * eb };
                let a = if inf1 || !unconst { ea } else { f32::from_bits(raw0) };
                let b = if inf0 || !unconst { eb } else { f32::from_bits(raw1) };
                let r = if (inf1 && a == 0.0) || (inf0 && b == 0.0) { 0.0f32 } else { a * b };
                if !(inf0 && inf1) && !bits_match(r.to_bits(), exact_r.to_bits()) {
                    let (arg_idx, input_bits) = if inf0 { (1, raw1) } else { (0, raw0) };
                    events.push(WaiverEvent { op: WaivableOp::LegacyFiniteDomain, arg_idx, input_bits });
                }
                finish_waived_step(&mut events, unconst, feeds_flush, r, clamp)
            }
            OpKind::LegacyMad { clamp } => {
                let (ea, eb) = (ftz_in(raw0), ftz_in(raw1));
                let c = read_waived_arg(&mut events, unconst, WaivableOp::LegacyMadAddend, 2, raw2);
                let guarded_r = if ea == 0.0 || eb == 0.0 { 0.0f32 + c } else { ea.mul_add(eb, c) };
                let a = if inf1 || !unconst { ea } else { f32::from_bits(raw0) };
                let b = if inf0 || !unconst { eb } else { f32::from_bits(raw1) };
                let r = if (inf1 && a == 0.0) || (inf0 && b == 0.0) { 0.0f32 + c } else { a.mul_add(b, c) };
                if !(inf0 && inf1) && !bits_match(r.to_bits(), guarded_r.to_bits()) {
                    let (arg_idx, input_bits) = if inf0 { (1, raw1) } else { (0, raw0) };
                    events.push(WaiverEvent { op: WaivableOp::LegacyFiniteDomain, arg_idx, input_bits });
                }
                finish_waived_step(&mut events, unconst, feeds_flush, r, clamp)
            }
            OpKind::FmaMixF32 { clamp } => finish_strict_out(ftz_in(raw0).mul_add(ftz_in(raw1), ftz_in(raw2)), clamp),
            OpKind::FmaMixMixed { clamp } => finish_strict_out(ftz_in(raw0).mul_add(host_f16_to_f32(raw1 as u16), ftz_in(raw2)), clamp),
            OpKind::Dot2 { clamp } => finish_strict_out(guest_dot2_exact(raw0, raw1, ftz_in(raw2)), clamp),
            OpKind::Min { clamp } | OpKind::Max { clamp } => {
                let (a, b) = if !unconst || !zsu {
                    (ftz_in(raw0), ftz_in(raw1))
                } else {
                    (read_waived_arg(&mut events, true, WaivableOp::MinMaxZsuIn, 0, raw0), read_waived_arg(&mut events, true, WaivableOp::MinMaxZsuIn, 1, raw1))
                };
                let r = if matches!(st.op, OpKind::Min { .. }) { guest_min(a, b) } else { guest_max(a, b) };
                finish_waived_step(&mut events, unconst, feeds_flush, r, clamp)
            }
            OpKind::Med3 { clamp } => {
                let (a, b, c) = if !unconst || !zsu {
                    (ftz_in(raw0), ftz_in(raw1), ftz_in(raw2))
                } else {
                    (
                        read_waived_arg(&mut events, true, WaivableOp::MinMaxZsuIn, 0, raw0),
                        read_waived_arg(&mut events, true, WaivableOp::MinMaxZsuIn, 1, raw1),
                        read_waived_arg(&mut events, true, WaivableOp::MinMaxZsuIn, 2, raw2),
                    )
                };
                finish_waived_step(&mut events, unconst, feeds_flush, guest_med3(a, b, c), clamp)
            }
            OpKind::Rcp | OpKind::Rsq | OpKind::Log2 | OpKind::Sqrt => {
                let a = if drops_flush[i] { read_waived_arg(&mut events, unconst, WaivableOp::RootIn, 0, raw0) } else { ftz_in(raw0) };
                let raw = match st.op {
                    OpKind::Log2 => a.log2(),
                    OpKind::Sqrt => a.sqrt(),
                    OpKind::Rsq => 1.0f32 / a.sqrt(),
                    _ => 1.0f32 / a,
                };
                finish_waived_step(&mut events, unconst, feeds_flush, raw, false)
            }
            OpKind::Exp2 => finish_waived_step(&mut events, unconst, feeds_flush, if unconst { f32::from_bits(raw0) } else { ftz_in(raw0) }.exp2(), false),
        };
        let dst = usize::from(st.dst);
        regs[dst] = res;
        reg_may_be_inf[dst] = match st.op {
            OpKind::Rcp | OpKind::Rsq | OpKind::Exp2 | OpKind::Log2 => true,
            OpKind::Min { clamp: false } | OpKind::Max { clamp: false } => inf0 || inf1,
            OpKind::Med3 { clamp: false } => inf0 || inf1 || inf2,
            _ => false,
        };
    }
    (regs[3], events)
}

#[derive(Default, Debug)]
struct WaiverCounts {
    mul_family: usize,
    add_sub: usize,
    legacy_finite: usize,
    post_ftz: usize,
    min_max_in: usize,
    root_in: usize,
}

impl WaiverCounts {
    fn ftz_total(&self) -> usize {
        self.mul_family + self.add_sub + self.post_ftz + self.min_max_in
    }

    fn total(&self) -> usize {
        self.ftz_total() + self.legacy_finite
    }
}

fn compare_nv_vs_exact(
    chain_name: &str,
    steps: &[Step],
    inputs: [u32; 4],
    exact_bits: u32,
    nv_bits: u32,
    unconst: bool,
) -> Result<WaiverCounts, String> {
    if bits_match(exact_bits, nv_bits) {
        return Ok(WaiverCounts::default());
    }
    let (waived_pred, events) = eval_nv_waived(steps, inputs, unconst);
    if events.is_empty() {
        return Err(format!(
            "{chain_name} inputs={inputs:#010x?}: unwaived delta (unconst={unconst}) exact={exact_bits:#010x} nv={nv_bits:#010x}"
        ));
    }
    if events.iter().any(|ev| ev.op == WaivableOp::RootIn) && f32::from_bits(nv_bits).is_nan() && !f32::from_bits(exact_bits).is_nan() {
        return Err(format!("{chain_name} inputs={inputs:#010x?}: a dropped root-input flush made a NaN (exact={exact_bits:#010x})"));
    }
    let mut counts = WaiverCounts::default();
    for ev in &events {
        if ev.op == WaivableOp::LegacyFiniteDomain {
            counts.legacy_finite += 1;
            continue;
        }
        if !unconst {
            return Err(format!(
                "{chain_name} inputs={inputs:#010x?}: non-Unconstrained FTZ waiver {ev:?} forbidden"
            ));
        }
        if !is_subnormal_f32(ev.input_bits) {
            return Err(format!(
                "{chain_name} inputs={inputs:#010x?}: FTZ waiver {:?} arg {} recorded on non-subnormal bits {:#010x}",
                ev.op, ev.arg_idx, ev.input_bits
            ));
        }
        match ev.op {
            WaivableOp::Add | WaivableOp::Sub => counts.add_sub += 1,
            WaivableOp::PostFtzOut => counts.post_ftz += 1,
            WaivableOp::MinMaxZsuIn => counts.min_max_in += 1,
            WaivableOp::RootIn => counts.root_in += 1,
            _ => counts.mul_family += 1,
        }
    }
    if !bits_match(waived_pred, nv_bits) {
        return Err(format!(
            "{chain_name} inputs={inputs:#010x?}: nv={nv_bits:#010x} != waived_pred={waived_pred:#010x} (exact={exact_bits:#010x}, events={events:?})"
        ));
    }
    Ok(counts)
}

#[derive(Clone, Copy)]
enum TupleSpace {
    Unary,
    Binary,
    Ternary,
    MixMixed,
    Dot2 { fixed_v3: u32 },
}

impl TupleSpace {
    fn for_each(self, mut f: impl FnMut([u32; 4])) {
        match self {
            Self::Unary => {
                for &a in &SPECIAL_F32 {
                    f([a, 0, 0, 0]);
                }
            }
            Self::Binary => {
                for &a in &SPECIAL_F32 {
                    for &b in &SPECIAL_F32 {
                        f([a, b, 0, 0]);
                    }
                }
            }
            Self::Ternary => {
                for &a in &SPECIAL_F32 {
                    for &b in &SPECIAL_F32 {
                        for &c in &SPECIAL_F32 {
                            f([a, b, c, 0]);
                        }
                    }
                }
            }
            Self::MixMixed => {
                for &a in &SPECIAL_F32 {
                    for &b in &MIX_F16_SRCS {
                        for &c in &SPECIAL_F32 {
                            f([a, b, c, 0]);
                        }
                    }
                }
            }
            Self::Dot2 { fixed_v3 } => {
                for &a in &DOT2_A_PAIRS {
                    for &b in &DOT2_B_PAIRS {
                        for &c in &SPECIAL_F32 {
                            f([a, b, c, fixed_v3]);
                        }
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WaiverPolicy {
    Zero,
    RootInput,
    SingleSidedLegacyR0,
    Allowed,
}

struct ChainSpec {
    name: &'static str,
    steps: Vec<Step>,
    space: TupleSpace,
    policy: WaiverPolicy,
    has_legacy: bool,
    key_caps_sweep: bool,
    external_val: bool,
}

impl ChainSpec {
    fn assert_waiver_policy(&self, inputs: [u32; 4], counts: &WaiverCounts, unconst: bool, ctx: &str) {
        if !unconst {
            assert_eq!(counts.ftz_total(), 0, "{} [{ctx}]: zero FTZ waivers allowed", self.name);
        }
        assert!(unconst || counts.root_in == 0, "{} [{ctx}]: root-input waivers are Unconstrained-only", self.name);
        let root_allowed = matches!(self.policy, WaiverPolicy::RootInput | WaiverPolicy::Allowed);
        assert!(root_allowed || counts.root_in == 0, "{} [{ctx}] inputs={inputs:#010x?}: root-input waiver", self.name);
        match self.policy {
            WaiverPolicy::Zero | WaiverPolicy::RootInput => {
                assert_eq!(counts.total(), 0, "{} [{ctx}] inputs={inputs:#010x?}: zero waivers allowed", self.name);
            }
            WaiverPolicy::SingleSidedLegacyR0 => {
                assert_eq!(counts.ftz_total(), 0, "{} [{ctx}] inputs={inputs:#010x?}: zero FTZ waivers allowed", self.name);
                if f32::from_bits(inputs[0]).is_finite() {
                    assert_eq!(counts.total(), 0, "{} [{ctx}] inputs={inputs:#010x?}: finite r0 must have zero waivers", self.name);
                }
            }
            WaiverPolicy::Allowed if !unconst && !self.has_legacy => {
                assert_eq!(counts.total(), 0, "{} [{ctx}] inputs={inputs:#010x?}: zero waivers allowed", self.name);
            }
            WaiverPolicy::Allowed => {}
        }
    }
}

#[test]
fn v2_fp_diff_oracle_unconstrained_all_16_ops_and_chains() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let mut total_tuples = 0usize;
    let mut totals = WaiverCounts::default();
    let mut root_comparisons = 0usize;

    for chain in chain_catalog() {
        let inst = encode_chain(&chain.steps);
        let (_, exact_eval) = compile_single_v2(&inst, Fp32Caps::DENIED, FloatContract::Exact, chain.external_val);
        let (_, nv_eval) = compile_single_v2(&inst, Fp32Caps::DENIED, FloatContract::NvObservation, chain.external_val);
        let exact_cfgs = exact_eval.host_cfgs(base);
        let nv_cfgs = nv_eval.host_cfgs(base);
        assert_eq!(exact_cfgs.len(), 1, "{}: Exact emits RoundingModeRTE 32", chain.name);
        assert_eq!(nv_cfgs.len(), 1, "{}: NvObservation assumes RNE", chain.name);
        let exact_cfg = exact_cfgs[0].1;
        let nv_cfg = nv_cfgs[0].1;

        chain.space.for_each(|inputs| {
            total_tuples += 1;
            let ref_bits = eval_guest_exact(&chain.steps, inputs);
            let exact_bits = exact_eval.eval_f32(inputs, exact_cfg);
            assert!(
                bits_match(ref_bits, exact_bits),
                "{} [Exact vs Rust guest ref] inputs={inputs:#010x?}: got {exact_bits:#010x}, ref {ref_bits:#010x}",
                chain.name
            );
            let nv_bits = nv_eval.eval_f32(inputs, nv_cfg);
            let counts = compare_nv_vs_exact(chain.name, &chain.steps, inputs, exact_bits, nv_bits, true)
                .unwrap_or_else(|e| panic!("{e}"));
            chain.assert_waiver_policy(inputs, &counts, true, "Unconstrained");
            totals.mul_family += counts.mul_family;
            totals.add_sub += counts.add_sub;
            totals.legacy_finite += counts.legacy_finite;
            totals.post_ftz += counts.post_ftz;
            totals.min_max_in += counts.min_max_in;
            totals.root_in += counts.root_in;
            root_comparisons += usize::from(counts.root_in > 0);
        });
    }
    println!("root-input waiver: {root_comparisons} of {total_tuples} comparisons ({} subnormal Rcp/Rsq/Log2 inputs)", totals.root_in);
    assert!(total_tuples >= 20_000, "expected >= 20k special-value evaluations, ran {total_tuples}");
    assert!(totals.mul_family > 0, "expected scalar Mul/Mad/Fma subnormal waiver to exercise on Unconstrained");
    assert!(totals.add_sub > 0, "expected D2 Add/Sub subnormal input elision to exercise on Unconstrained");
    assert!(totals.legacy_finite > 0, "expected W23 LegacyFiniteDomain waiver to exercise on Unconstrained");
    assert!(totals.post_ftz > 0, "expected W23 PostFtzOut waiver to exercise on Unconstrained");
    assert!(totals.min_max_in > 0, "expected W23 zsu-MinMaxMed3 input waiver to exercise on Unconstrained");
    assert!(root_comparisons > 0, "expected the Rcp/Rsq/Log2/Sqrt input waiver to exercise on Unconstrained");
}

#[test]
fn v2_fp_diff_oracle_preserve32_and_ftz32_key_chains_zero_waivers() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let mut preserve_legacy_waivers = 0usize;
    let mut ftz_legacy_waivers = 0usize;
    for chain in chain_catalog().into_iter().filter(|c| c.key_caps_sweep) {
        let inst = encode_chain(&chain.steps);

        // Preserve32: ZERO FTZ waivers; only bare finite-domain legacy chains may use LegacyFiniteDomain.
        let (_, ex_p) = compile_single_v2(&inst, Fp32Caps::PRESERVE_ONLY, FloatContract::Exact, false);
        let (_, nv_p) = compile_single_v2(&inst, Fp32Caps::PRESERVE_ONLY, FloatContract::NvObservation, false);
        let ex_p_cfg = ex_p.host_cfgs(base)[0].1;
        let nv_p_cfg = nv_p.host_cfgs(base)[0].1;
        chain.space.for_each(|inputs| {
            let ref_bits = eval_guest_exact(&chain.steps, inputs);
            let ex_bits = ex_p.eval_f32(inputs, ex_p_cfg);
            let nv_bits = nv_p.eval_f32(inputs, nv_p_cfg);
            assert!(
                bits_match(ref_bits, ex_bits),
                "{} [Preserve32 Exact] inputs={inputs:#010x?}: got {ex_bits:#010x}, ref {ref_bits:#010x}",
                chain.name
            );
            let counts = compare_nv_vs_exact(chain.name, &chain.steps, inputs, ex_bits, nv_bits, false)
                .unwrap_or_else(|e| panic!("[Preserve32] {e}"));
            chain.assert_waiver_policy(inputs, &counts, false, "Preserve32");
            preserve_legacy_waivers += counts.legacy_finite;
        });

        // Ftz32: ZERO FTZ waivers; only bare finite-domain legacy chains may use LegacyFiniteDomain.
        let (_, ex_f) = compile_single_v2(&inst, Fp32Caps::FTZ_ONLY, FloatContract::Exact, false);
        let (_, nv_f) = compile_single_v2(&inst, Fp32Caps::FTZ_ONLY, FloatContract::NvObservation, false);
        let ex_f_cfg = ex_f.host_cfgs(base)[0].1;
        let nv_f_cfg = nv_f.host_cfgs(base)[0].1;
        chain.space.for_each(|inputs| {
            let ref_bits = eval_guest_exact(&chain.steps, inputs);
            let nv_bits = nv_f.eval_f32(inputs, nv_f_cfg);
            let counts = compare_nv_vs_exact(chain.name, &chain.steps, inputs, ref_bits, nv_bits, false)
                .unwrap_or_else(|e| panic!("[Ftz32 NvObs vs ref] {e}"));
            chain.assert_waiver_policy(inputs, &counts, false, "Ftz32");
            ftz_legacy_waivers += counts.legacy_finite;
            let has_sub = inputs.iter().any(|&u| is_subnormal_f32(u));
            if !(chain.has_legacy && has_sub) {
                let ex_bits = ex_f.eval_f32(inputs, ex_f_cfg);
                assert!(
                    bits_match(ref_bits, ex_bits),
                    "{} [Ftz32 Exact] inputs={inputs:#010x?}: got {ex_bits:#010x}, ref {ref_bits:#010x}",
                    chain.name
                );
            }
        });
    }
    assert!(preserve_legacy_waivers > 0, "expected LegacyFiniteDomain waiver on bare Preserve32 legacy chains");
    assert!(ftz_legacy_waivers > 0, "expected LegacyFiniteDomain waiver on bare Ftz32 legacy chains");
}

#[test]
fn v2_fp_diff_oracle_comparator_rejects_unwaived_bugs() {
    let (r0, r1, r2, r3, r4, r5) = (Src::Reg(0), Src::Reg(1), Src::Reg(2), Src::Reg(3), Src::Reg(4), Src::Reg(5));
    let (pinf, ninf, qnan, pz, nz, psub, nsub, nflt, one) = (
        0x7F80_0000u32, 0xFF80_0000u32, 0x7FC0_0000u32, 0x0000_0000u32, 0x8000_0000u32,
        0x0000_0001u32, 0x8000_0001u32, 0x8080_0000u32, 0x3F80_0000u32,
    );

    // 1. NaN -> 0 (including on a subnormal-input waived op).
    let legacy_mul = vec![s2(3, OpKind::LegacyMul { clamp: false }, r0, r1)];
    assert!(compare_nv_vs_exact("nan_to_zero", &legacy_mul, [one, qnan, 0, 0], qnan, pz, true).is_err());
    let scalar_mul = vec![s2(3, OpKind::Mul { clamp: false }, r0, r1)];
    assert!(compare_nv_vs_exact("subnorm_nan_to_zero", &scalar_mul, [psub, qnan, 0, 0], qnan, pz, true).is_err());

    // 2. !zsu zero-sign flip into Rcp / Rsq.
    let min_rcp = vec![s2(4, OpKind::Min { clamp: false }, r0, r1), s1(3, OpKind::Rcp, r4)];
    assert!(compare_nv_vs_exact("min_rcp_zsu", &min_rcp, [pz, nz, 0, 0], ninf, pinf, true).is_err());
    let med3_rcp = vec![s3(4, OpKind::Med3 { clamp: false }, r0, r1, Src::NegOne), s1(3, OpKind::Rcp, r4)];
    assert!(compare_nv_vs_exact("med3_rcp_zsu", &med3_rcp, [psub, nz, 0, 0], ninf, pinf, true).is_err());
    let min_rsq = vec![s2(4, OpKind::Min { clamp: false }, r0, r1), s1(3, OpKind::Rsq, r4)];
    assert!(compare_nv_vs_exact("min_rsq_zsu", &min_rsq, [pz, nz, 0, 0], ninf, pinf, true).is_err());

    // 3. Inf-producing LegacyMul must NEVER be waived (rcp/rsq/log2).
    let rcp_legacy = vec![s1(4, OpKind::Rcp, r1), s2(3, OpKind::LegacyMul { clamp: false }, r0, r4)];
    assert!(compare_nv_vs_exact("rcp_legacy_0_inf", &rcp_legacy, [pz, pz, 0, 0], pz, qnan, true).is_err());
    assert!(compare_nv_vs_exact("rcp_legacy_0_inf_p", &rcp_legacy, [pz, pz, 0, 0], pz, qnan, false).is_err());
    assert!(compare_nv_vs_exact("rcp_legacy_sub_inf", &rcp_legacy, [psub, pz, 0, 0], pz, pinf, true).is_err());
    assert!(compare_nv_vs_exact("rcp_legacy_nsub_ninf", &rcp_legacy, [nsub, nz, 0, 0], pz, pinf, true).is_err());
    let rcp_legacy_clamp = vec![s1(4, OpKind::Rcp, r1), s2(3, OpKind::LegacyMul { clamp: true }, r0, r4)];
    assert!(compare_nv_vs_exact("rcp_legacy_sub_clamp", &rcp_legacy_clamp, [psub, pz, 0, 0], pz, one, true).is_err());
    let log2_legacy_exp = vec![s1(4, OpKind::Log2, r1), s2(4, OpKind::LegacyMul { clamp: false }, r0, r4), s1(3, OpKind::Exp2, r4)];
    assert!(compare_nv_vs_exact("log2_legacy_0_inf", &log2_legacy_exp, [pz, pz, 0, 0], one, qnan, true).is_err());
    assert!(compare_nv_vs_exact("log2_legacy_sub_inf", &log2_legacy_exp, [psub, pz, 0, 0], one, pz, true).is_err());
    assert_eq!(compare_nv_vs_exact("rcp_legacy_inf_0_waived", &rcp_legacy, [pinf, pinf, 0, 0], pz, qnan, true).unwrap().legacy_finite, 1);
    let rcp0_legacy = vec![s1(4, OpKind::Rcp, r0), s2(3, OpKind::LegacyMul { clamp: false }, r4, r1)];
    assert!(compare_nv_vs_exact("rcp0_legacy_inf_0", &rcp0_legacy, [pz, pz, 0, 0], pz, qnan, true).is_err());
    assert!(compare_nv_vs_exact("rcp0_legacy_inf_sub", &rcp0_legacy, [pz, psub, 0, 0], pz, pinf, true).is_err());
    assert_eq!(compare_nv_vs_exact("rcp0_legacy_0_inf_waived", &rcp0_legacy, [pinf, pinf, 0, 0], pz, qnan, false).unwrap().legacy_finite, 1);
    let both_rcp_legacy = vec![s1(4, OpKind::Rcp, r0), s1(5, OpKind::Rcp, r1), s2(3, OpKind::LegacyMul { clamp: false }, r4, r5)];
    assert!(compare_nv_vs_exact("both_rcp_legacy_a", &both_rcp_legacy, [pinf, pz, 0, 0], pz, qnan, true).is_err());
    assert!(compare_nv_vs_exact("both_rcp_legacy_b", &both_rcp_legacy, [pz, pinf, 0, 0], pz, qnan, false).is_err());

    // 4. FmaMix and Dot2 input-subnormal deltas (must never be waived).
    let fma_mix = vec![s3(3, OpKind::FmaMixF32 { clamp: false }, r0, r1, r2)];
    assert!(compare_nv_vs_exact("fma_mix_subnorm", &fma_mix, [psub, pinf, one, 0], qnan, pinf, true).is_err());
    let dot2_add = vec![s3(4, OpKind::Dot2 { clamp: false }, r0, r1, r2), s2(3, OpKind::Add { clamp: false }, r4, r3)];
    assert!(compare_nv_vs_exact("dot2_subnorm", &dot2_add, [0, 0, psub, nflt], nflt, nz, true).is_err());

    // 5. Non-Unconstrained caps forbid every FTZ waiver (while allowing bare LegacyFiniteDomain).
    assert!(compare_nv_vs_exact("ftz_no_waiver", &scalar_mul, [psub, pinf, 0, 0], qnan, pinf, false).is_err());
    let sqrt_op = vec![s1(3, OpKind::Sqrt, r0)];
    assert!(compare_nv_vs_exact("sqrt_no_ftz_waiver", &sqrt_op, [psub, 0, 0, 0], pz, f32::from_bits(psub).sqrt().to_bits(), false).is_err());
    let add_op = vec![s2(3, OpKind::Add { clamp: false }, r0, r1)];
    assert!(compare_nv_vs_exact("post_ftz_no_waiver", &add_op, [psub, pz, 0, 0], pz, psub, false).is_err());

    // 6. Wrong outputs on waived inputs still fail.
    assert!(compare_nv_vs_exact("wrong_waived_val", &scalar_mul, [psub, pinf, 0, 0], qnan, one, true).is_err());
    assert!(compare_nv_vs_exact("wrong_legacy_waived", &legacy_mul, [pz, pinf, 0, 0], pz, one, true).is_err());
    assert!(compare_nv_vs_exact("wrong_legacy_waived_p", &legacy_mul, [pz, pinf, 0, 0], pz, one, false).is_err());
    assert!(compare_nv_vs_exact("wrong_sqrt_waived", &sqrt_op, [psub, 0, 0, 0], pz, one, true).is_err());
    assert_eq!(compare_nv_vs_exact("bare_legacy_waived", &legacy_mul, [pz, pinf, 0, 0], pz, qnan, false).unwrap().legacy_finite, 1);

    // 7. A subnormal root input accepts the flushed or the unflushed result and nothing else.
    let rcp = vec![s1(3, OpKind::Rcp, r0)];
    let rsq = vec![s2(4, OpKind::Mul { clamp: true }, r0, Src::One), s1(3, OpKind::Rsq, r4)];
    let log2 = vec![s2(4, OpKind::Max { clamp: false }, r0, Src::Zero), s1(3, OpKind::Log2, r4)];
    let sqrt = vec![s2(4, OpKind::Mul { clamp: true }, r0, Src::One), s1(3, OpKind::Sqrt, r4)];
    for (chain, sub, flushed, unflushed) in [
        (&sqrt, 0x0020_0000u32, pz, 2.0f32.powi(-64).to_bits()),
        (&rcp, 0x0040_0000u32, pinf, 2.0f32.powi(127).to_bits()),
        (&rcp, 0x8040_0000, ninf, 2.0f32.powi(127).to_bits() | nz),
        (&rsq, 0x0020_0000, pinf, 2.0f32.powi(64).to_bits()),
        (&log2, 0x0040_0000, ninf, (-127.0f32).to_bits()),
    ] {
        let check = |x: u32, nv: u32, unconst: bool| compare_nv_vs_exact("root_in", chain, [x, 0, 0, 0], flushed, nv, unconst);
        assert_eq!(check(sub, flushed, true).unwrap().root_in, 0, "{chain:?}");
        assert_eq!(check(sub, unflushed, true).unwrap().root_in, 1, "{chain:?}");
        for wrong in [flushed ^ 1, flushed ^ nz, one, qnan, 0xFFC0_0000, unflushed ^ 1, unflushed ^ nz] {
            assert!(check(sub, wrong, true).is_err(), "{chain:?} accepted {wrong:#010x}");
        }
        assert!(check(sub, unflushed, false).is_err(), "{chain:?} waived outside Unconstrained");
        assert!(check(0, unflushed, true).is_err(), "{chain:?} waived a zero input");
        assert!(check(nflt, unflushed, true).is_err(), "{chain:?} waived a normal input");
    }

    // 8. Rsq/Log2/Sqrt of an argument of unknown sign keep the flush: neither the unflushed value nor its NaN is accepted.
    for op in [OpKind::Rsq, OpKind::Log2, OpKind::Sqrt] {
        let root = |x: f32| match op {
            OpKind::Rsq => 1.0f32 / x.sqrt(),
            OpKind::Log2 => x.log2(),
            _ => x.sqrt(),
        };
        let console = root(-0.0).to_bits();
        let bare = vec![s1(3, op, r0)];
        for x in [nsub, 0x8040_0000, 0x807F_FFFF] {
            assert!(compare_nv_vs_exact("root_nan", &bare, [x, 0, 0, 0], console, console, true).is_ok());
            for nan in [qnan, 0xFFC0_0000] {
                assert!(compare_nv_vs_exact("root_nan", &bare, [x, 0, 0, 0], console, nan, true).is_err(), "{op:?}({x:#x}) NaN");
            }
        }
        let unflushed = root(f32::from_bits(psub)).to_bits();
        assert!(compare_nv_vs_exact("root_bare", &bare, [psub, 0, 0, 0], root(0.0).to_bits(), unflushed, true).is_err(), "{op:?}");
    }
}

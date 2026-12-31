//! v2 ALU translations checked bit-exactly against host oracles through `SpvCsEval`, a scalar SPIR-V compute evaluator.
#[path = "support/spv_eval.rs"]
#[allow(dead_code)]
mod spv_eval;
#[path = "support/alu_modes.rs"]
#[allow(dead_code)]
mod alu_modes;

use alu_modes::*;
use vesuvite_shader::emit_spirv::types::{cap, dec, exec_mode, exec_model, glsl_op, op, storage};
use vesuvite_shader::emit_spirv::{SpirvOptions, validate_spirv};
use vesuvite_shader::v2::contracts::EntryFp32Mode;
use vesuvite_shader::v2::ir::Width;
use vesuvite_shader::{CompilerProvenance, FloatContract};
use spv_eval::*;
use std::collections::HashMap;

fn host_norm_f32_int(bits: u32) -> (u32, u32) {
    let exp = (bits >> 23) & 0xFF;
    let frac = bits & 0x007F_FFFF;
    if exp == 0 {
        let msb = if frac == 0 { u32::MAX } else { 31 - frac.leading_zeros() };
        (frac.wrapping_shl(23u32.wrapping_sub(msb)), msb.wrapping_add(1))
    } else {
        (frac | 0x0080_0000, exp + 23)
    }
}

fn host_fma_f16_rto(a: f32, b: f32, c: f32) -> f32 {
    let (a_bits, b_bits, c_bits) = (a.to_bits(), b.to_bits(), c.to_bits());
    let (a_abs, b_abs, c_abs) = (a_bits & 0x7FFF_FFFF, b_bits & 0x7FFF_FFFF, c_bits & 0x7FFF_FFFF);
    let ab_zero = a_abs == 0 || b_abs == 0;
    let c_zero = c_abs == 0;
    let ab_inf = a_abs == 0x7F80_0000 || b_abs == 0x7F80_0000;
    let any_inf = ab_inf || c_abs == 0x7F80_0000;
    let ab_sign = (a_bits ^ b_bits) & 0x8000_0000;
    let c_sign = c_bits & 0x8000_0000;
    if any_inf {
        return f32::from_bits((if ab_inf { ab_sign } else { c_sign }) | 0x7F80_0000);
    }
    if ab_zero {
        if c_zero {
            return f32::from_bits(ab_sign & c_sign);
        }
        return f32::from_bits(c_bits);
    }
    let (sig_a, ea150) = host_norm_f32_int(a_bits);
    let (sig_b, eb150) = host_norm_f32_int(b_bits);
    let (sig_c, ec150) = host_norm_f32_int(c_bits);
    let prod = u64::from(sig_a) * u64::from(sig_b);
    let ge2 = (prod >> 32) >= 0x8000;
    let p = if ge2 { prod << 15 } else { prod << 16 };
    let ep_b = ea150 + eb150 + 100 + u32::from(ge2);
    let c64 = u64::from(sig_c << 7) << 32;
    let ec_b = ec150 + 250;
    let p_wins = c_zero || ep_b > ec_b || (ep_b == ec_b && (p >> 32) >= (c64 >> 32));
    let (big, e_big, s_big, small, delta) = if p_wins {
        (p, ep_b, ab_sign, if c_zero { 0 } else { c64 }, if c_zero { 0 } else { ep_b - ec_b })
    } else {
        (c64, ec_b, c_sign, p, ec_b - ep_b)
    };
    let (sh, guard, sticky) = if delta == 0 {
        (small, false, false)
    } else if delta < 64 {
        let sh = small >> delta;
        let guard = ((small >> (delta - 1)) & 1) != 0;
        let sticky = delta > 1 && (small & ((1u64 << (delta - 1)) - 1)) != 0;
        (sh, guard, sticky)
    } else {
        (0, false, small != 0)
    };
    let (norm, res_exp_b, res_sticky) = if ab_sign == c_sign {
        let sum = big + sh;
        if (sum >> 63) != 0 {
            (sum >> 1, e_big + 1, ((sum & 1) != 0) || guard || sticky)
        } else {
            (sum, e_big, guard || sticky)
        }
    } else {
        let borrow = u64::from(guard || sticky);
        let rem_g = guard ^ sticky;
        let diff = big - sh - borrow;
        if diff == 0 {
            return f32::from_bits(0);
        }
        let msb = 63 - diff.leading_zeros();
        let lsh = 62 - msb;
        let mut norm = diff << lsh;
        if lsh == 1 && rem_g {
            norm |= 1;
        }
        let sub_sticky = if lsh == 0 { rem_g || sticky } else { sticky };
        (norm, e_big - lsh, sub_sticky)
    };
    let norm_hi = (norm >> 32) as u32;
    let norm_lo = norm as u32;
    let mant23 = (norm_hi >> 7) & 0x007F_FFFF;
    let inexact = ((norm_hi & 0x7F) | norm_lo) != 0 || res_sticky;
    let out_bits = if res_exp_b >= 528 {
        s_big | 0x7F7F_FFFF
    } else if res_exp_b < 274 {
        s_big | 0x0080_0000
    } else {
        s_big | ((res_exp_b - 273) << 23) | (mant23 | u32::from(inexact))
    };
    f32::from_bits(out_bits)
}

fn host_rdna_f16_fma_exc(a: u16, b: u16, c: u16) -> Option<u16> {
    if f16_is_nan(a) {
        return Some(a);
    }
    if f16_is_nan(b) {
        return Some(b);
    }
    let inf_a = f16_is_inf(a);
    let inf_b = f16_is_inf(b);
    if (inf_a && f16_is_zero(b)) || (inf_b && f16_is_zero(a)) {
        return Some(0xFE00);
    }
    if f16_is_nan(c) {
        return Some(c);
    }
    let inf_c = f16_is_inf(c);
    let prod_inf = (inf_a || inf_b) && !f16_is_zero(a) && !f16_is_zero(b);
    let sign_p = (a ^ b) & 0x8000;
    if prod_inf && inf_c && sign_p != (c & 0x8000) {
        return Some(0xFE00);
    }
    None
}

fn host_fma_f16_sim(a: u16, b: u16, c: u16, rtz: bool) -> u16 {
    if let Some(exc) = host_rdna_f16_fma_exc(a, b, c) {
        return exc;
    }
    let r = host_fma_f16_rto(host_f16_to_f32(a), host_f16_to_f32(b), host_f16_to_f32(c));
    host_f16_bits(r, rtz)
}

fn host_fma_f16_naive(a: u16, b: u16, c: u16, rtz: bool) -> u16 {
    let r = host_f16_to_f32(a).mul_add(host_f16_to_f32(b), host_f16_to_f32(c));
    host_f16_bits(r, rtz)
}

fn assert_matches_oracle(a: u16, b: u16, c: u16, rtz: bool) {
    let sim = host_fma_f16_sim(a, b, c, rtz);
    let exp = oracle_fma_f16(a, b, c, rtz);
    assert_eq!(
        sim, exp,
        "mismatch a={a:#06x} b={b:#06x} c={c:#06x} rtz={rtz}: sim={sim:#06x} exp={exp:#06x}"
    );
}

#[test]
fn fp16_fma_double_rounding_witnesses() {
    let rne_witnesses: &[(u16, u16, u16)] = &[
        (0x3E00, 0x3C01, 0x8001),
        (0x3E00, 0x3C03, 0x0001),
        (0xBE00, 0x3C01, 0x0001),
        (0xBE00, 0x3C03, 0x8001),
        (0x4200, 0x3C01, 0x8001),
        (0x4200, 0x3C03, 0x0001),
        (0x4600, 0x3C01, 0x8002),
        (0x4600, 0x3C03, 0x0002),
        (0x3E00, 0x3C05, 0x8001),
        (0x3E00, 0x3C07, 0x0001),
    ];
    let mut rne_naive_wrong = 0usize;
    for &(a, b, c) in rne_witnesses {
        assert_matches_oracle(a, b, c, false);
        let exp = oracle_fma_f16(a, b, c, false);
        if host_fma_f16_naive(a, b, c, false) != exp {
            rne_naive_wrong += 1;
        }
    }
    assert_eq!(rne_naive_wrong, rne_witnesses.len());

    let rtz_witnesses: &[(u16, u16, u16)] = &[
        (0x4000, 0x3C00, 0x8001),
        (0xC000, 0x3C00, 0x0001),
        (0x4400, 0x3C00, 0x8001),
        (0x4800, 0x3C00, 0x8001),
        (0x7800, 0x3C00, 0x8001),
        (0x7BFF, 0x3C00, 0x8001),
    ];
    let mut rtz_naive_wrong = 0usize;
    for &(a, b, c) in rtz_witnesses {
        assert_matches_oracle(a, b, c, true);
        let exp = oracle_fma_f16(a, b, c, true);
        if host_fma_f16_naive(a, b, c, true) != exp {
            rtz_naive_wrong += 1;
        }
    }
    assert_eq!(rtz_naive_wrong, rtz_witnesses.len());

    // Exhaustive sweep of tie products (1.5 * (1 + k*2^-10)) with tiny c across signs and modes.
    for k in 1u16..64 {
        let a = 0x3E00u16;
        let b = 0x3C00u16 | k;
        for c in [0x0001u16, 0x8001, 0x0002, 0x8002, 0x0003, 0x8003] {
            for rtz in [false, true] {
                assert_matches_oracle(a, b, c, rtz);
                assert_matches_oracle(a | 0x8000, b, c, rtz);
                assert_matches_oracle(a, b | 0x8000, c, rtz);
                assert_matches_oracle(a | 0x8000, b | 0x8000, c, rtz);
            }
        }
    }
}

#[test]
fn fp16_fma_signed_zeros_and_cancellation() {
    let zeros = [0x0000u16, 0x8000u16];
    for &a in &zeros {
        for &b in &zeros {
            for &c in &zeros {
                for rtz in [false, true] {
                    assert_matches_oracle(a, b, c, rtz);
                }
            }
        }
    }
    assert_eq!(host_fma_f16_sim(0x8000, 0x0000, 0x8000, false), 0x8000);
    assert_eq!(host_fma_f16_sim(0x0000, 0x8000, 0x8000, false), 0x8000);
    assert_eq!(host_fma_f16_sim(0x8000, 0x8000, 0x8000, false), 0x0000);
    assert_eq!(host_fma_f16_sim(0x0000, 0x0000, 0x8000, false), 0x0000);
    assert_eq!(host_fma_f16_sim(0x8000, 0x3C00, 0x8000, true), 0x8000);

    let vals = [0x0001u16, 0x03FF, 0x0400, 0x3C00, 0x3E01, 0x7BFF];
    for &v in &vals {
        for rtz in [false, true] {
            assert_matches_oracle(v, 0x3C00, v ^ 0x8000, rtz);
            assert_matches_oracle(v ^ 0x8000, 0x3C00, v, rtz);
        }
    }
}

#[test]
fn fp16_fma_inf_and_nan_operands() {
    let specials = [
        0x0000u16, 0x8000, 0x0001, 0x3C00, 0xBC00, 0x7BFF, 0x7C00, 0xFC00, 0x7C01, 0xFD23, 0x7E00,
        0x7E55, 0xFE91,
    ];
    for &a in &specials {
        for &b in &specials {
            for &c in &specials {
                for rtz in [false, true] {
                    assert_matches_oracle(a, b, c, rtz);
                }
            }
        }
    }
    for z in [0x0000u16, 0x8000] {
        for inf in [0x7C00u16, 0xFC00] {
            assert_eq!(host_fma_f16_sim(z, inf, 0x3C00, false), 0xFE00);
            assert_eq!(host_fma_f16_sim(inf, z, 0x3C00, false), 0xFE00);
            for nan in [0x7E55u16, 0xFE91, 0x7C01, 0xFD23] {
                assert_eq!(host_fma_f16_sim(z, inf, nan, false), 0xFE00);
                assert_eq!(host_fma_f16_sim(inf, z, nan, true), 0xFE00);
            }
        }
    }
    assert_eq!(host_fma_f16_sim(0x7C00, 0x3C00, 0xFC00, false), 0xFE00);
    assert_eq!(host_fma_f16_sim(0x7C00, 0xBC00, 0x7C00, false), 0xFE00);
    assert_eq!(host_fma_f16_sim(0x7C00, 0x3C00, 0x7C00, false), 0x7C00);
    assert_eq!(host_fma_f16_sim(0xFC00, 0x3C00, 0xFC00, false), 0xFC00);
    assert_eq!(host_fma_f16_sim(0x7C01, 0xFE91, 0xFD23, false), 0x7C01);
    assert_eq!(host_fma_f16_sim(0x3C00, 0xFE91, 0xFD23, false), 0xFE91);
    assert_eq!(host_fma_f16_sim(0x3C00, 0x3C00, 0xFD23, false), 0xFD23);
    assert_eq!(host_fma_f16_sim(0x7C00, 0x3C00, 0x0000, true), 0x7C00);
    assert_eq!(host_fma_f16_sim(0xFC00, 0x3C00, 0x0000, true), 0xFC00);
    assert_eq!(host_fma_f16_sim(0x3C00, 0x3C00, 0x7C00, true), 0x7C00);
    assert_eq!(host_fma_f16_sim(0x3C00, 0x3C00, 0xFC00, true), 0xFC00);
}

#[test]
fn fp16_fma_overflow_and_subnormals() {
    let overflow_cases: &[(u16, u16, u16, u16, u16)] = &[
        (0x7BFF, 0x4000, 0x0000, 0x7C00, 0x7BFF),
        (0xFBFF, 0x4000, 0x0000, 0xFC00, 0xFBFF),
        (0x7BFF, 0x3C00, 0x4C00, 0x7C00, 0x7BFF),
        (0xFBFF, 0x3C00, 0xCC00, 0xFC00, 0xFBFF),
        (0x7BFF, 0x3C00, 0x4BFF, 0x7BFF, 0x7BFF),
        (0x7BFF, 0x7BFF, 0x7BFF, 0x7C00, 0x7BFF),
    ];
    for &(a, b, c, exp_rne, exp_rtz) in overflow_cases {
        assert_eq!(host_fma_f16_sim(a, b, c, false), exp_rne);
        assert_eq!(host_fma_f16_sim(a, b, c, true), exp_rtz);
        assert_matches_oracle(a, b, c, false);
        assert_matches_oracle(a, b, c, true);
    }

    let subnormals = [
        0x0001u16, 0x0002, 0x0003, 0x01FF, 0x0200, 0x03FE, 0x03FF, 0x0400, 0x0401, 0x8001, 0x83FF,
        0x8400,
    ];
    let scales = [0x0001u16, 0x0400, 0x3800, 0x3C00, 0xB800, 0xBC00];
    for &a in &subnormals {
        for &b in &scales {
            for &c in &subnormals {
                for rtz in [false, true] {
                    assert_matches_oracle(a, b, c, rtz);
                }
            }
        }
    }
}

#[test]
fn fp16_fma_random_1m_matches_exact_oracle() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut pick_f16 = || -> u16 {
        let r = next_u64();
        let bucket = r & 7;
        let bits = (r >> 8) as u16;
        match bucket {
            0 => bits & 0x83FF,
            1 => (bits & 0x8000) | 0x0400 | (bits & 0x03FF),
            2 => (bits & 0x8000) | 0x7800 | (bits & 0x03FF),
            3 => (bits & 0x8000) | 0x3C00 | (bits & 0x001F),
            _ => bits,
        }
    };
    for _ in 0..(1usize << 20) {
        let a = pick_f16();
        let b = pick_f16();
        let c = pick_f16();
        assert_matches_oracle(a, b, c, false);
        assert_matches_oracle(a, b, c, true);
    }
}


fn s_round_mode(mode16: u32) -> u32 {
    0xBFA4_0000 | ((mode16 & 3) << 2)
}

fn v_fma_f16_v3_v0_v1_v2() -> [u32; 2] {
    [
        (0x35 << 26) | (0x34B << 16) | 3,
        (258 << 18) | (257 << 9) | 256,
    ]
}

fn v_add_f32_v3_v0_v1() -> [u32; 1] {
    [(0x03 << 25) | (3 << 17) | (1 << 9) | 256]
}

const LEGACY_FUSED_ZERO_WITNESSES: &[(u32, u32, u32, u32, &str)] = &[
    (0x3F7F_FFFF, 0x3F80_0001, 0xBF80_0000, 0x337F_FFFE, "fused (1-2^-24)*(1+2^-23)-1"),
    (0x7F00_0000, 0x4000_0000, 0xFF00_0000, 0x7F00_0000, "fused 2^127*2 - 2^127"),
    (0, 0x7F80_0000, 0x40A0_0000, 0x40A0_0000, "0*inf + c"),
    (0x7F80_0000, 0, 0x40A0_0000, 0x40A0_0000, "inf*0 + c"),
    (0, 0x7FC0_1234, 0x40A0_0000, 0x40A0_0000, "0*NaN + c"),
    (0x7FC0_1234, 0, 0x40A0_0000, 0x40A0_0000, "NaN*0 + c"),
    (0x0000_0001, 0x7F80_0000, 0x40A0_0000, 0x40A0_0000, "subnorm*inf + c"),
    (0x8000_0001, 0x7FC0_1234, 0x40A0_0000, 0x40A0_0000, "-subnorm*NaN + c"),
    (0, 0x3F80_0000, 0x8000_0000, 0x0000_0000, "+0*1 + (-0) = +0"),
    (0x8000_0000, 0x3F80_0000, 0x8000_0000, 0x0000_0000, "-0*1 + (-0) = +0"),
    (0x8000_0001, 0x3F80_0000, 0x8000_0000, 0x0000_0000, "-subnorm*1 + (-0) = +0"),
    (0x0080_0000, 0x3F00_0000, 0x8080_0000, 0x8000_0000, "2^-126*0.5 - 2^-126 -> -0 FTZ"),
    (0, 0x3F80_0000, 0x8000_0001, 0x0000_0000, "0*1 + (-subnorm) -> +0 FTZ"),
    (0x3F80_0000, 0x0080_0000, 0x8000_0001, 0x0080_0000, "1*2^-126 + (-subnorm) -> 2^-126 FTZ"),
];

fn oracle_legacy_fma_f32_omod(a_bits: u32, b_bits: u32, c_bits: u32, omod: u8, clamp: bool) -> u32 {
    let ftz = |u: u32| if (u & 0x7F80_0000) == 0 { u & 0x8000_0000 } else { u };
    let a_u = ftz(a_bits);
    let b_u = ftz(b_bits);
    let c_u = ftz(c_bits);
    let z = (a_u & 0x7FFF_FFFF) == 0 || (b_u & 0x7FFF_FFFF) == 0;
    let unscaled = if z {
        0.0f32 + f32::from_bits(c_u)
    } else {
        f32::from_bits(a_u).mul_add(f32::from_bits(b_u), f32::from_bits(c_u))
    };
    let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(omod & 3)];
    let mut out = if (omod & 3) != 0 {
        let bits = ftz((unscaled * factor).to_bits());
        f32::from_bits(if bits == 0x8000_0000 { 0 } else { bits })
    } else {
        f32::from_bits(ftz(unscaled.to_bits()))
    };
    if clamp {
        out = if out.is_nan() { 0.0 } else { out.max(0.0).min(1.0) };
    }
    if out.is_nan() { 0x7FC0_0000 } else { out.to_bits() }
}

fn legacy_omod_clamp_witnesses() -> Vec<(u8, bool, u32, u32, u32, u32, &'static str)> {
    let one = 1.0f32.to_bits();
    let half = 0.5f32.to_bits();
    let qtr = 0.25f32.to_bits();
    let pos_inf = 0x7F80_0000u32;
    let neg_inf = 0xFF80_0000u32;
    let qnan = 0x7FC0_1234u32;
    let snan = 0x7F80_0001u32;
    let neg_zero = 0x8000_0000u32;
    let sub_pos = 0x0000_0001u32;
    let sub_neg = 0x8000_0001u32;
    vec![
        (1, false, 0x0080_000F, 0x3F20_0000, 0x0080_0000, 0x0150_0009, "W3a witness 1 split_fma double-round"),
        (1, false, 0x0080_0000, 0x3EFF_FFFE, 0, 0x0080_0000, "W3a witness 2 subnormal tie *2"),
        (1, false, 0x0080_0000, 0x3EFF_FFFD, 0, 0x0000_0000, "below subnormal tie at 2^-127 *2 flushes"),
        (1, false, 0x0080_0000, half, 0, 0x0080_0000, "2^-126 * 0.5 *2"),
        (2, false, 0x0080_0000, qtr, 0, 0x0080_0000, "2^-126 * 0.25 *4"),
        (2, false, 0x0080_0000, 0x3E7F_FFFC, 0, 0x0080_0000, "subnormal tie at 2^-128 *4"),
        (2, false, 0x0080_0000, 0x3E7F_FFFB, 0, 0x0000_0000, "below subnormal tie at 2^-128 *4 flushes"),
        (1, false, 0x0080_0000, half, 0x8080_0000, 0x8080_0000, "neg subnorm -2^-127 *2"),
        (1, false, 0x0080_0001, half, 0x8080_0000, 0x8080_0000, "neg subnorm tie -2^-127+2^-150 *2"),
        (1, false, 0x0080_0003, half, 0x8080_0000, 0x0000_0000, "neg subnorm even tie flushes *2"),
        (2, false, 0x0080_0003, half, 0x8080_0000, 0x80FF_FFF8, "neg subnorm even tie survives *4"),
        (3, false, 0x00FF_FFFF, one, 0, 0x0080_0000, "0x00FFFFFF /2 RNE tie to min_norm"),
        (3, false, 0x80FF_FFFF, one, 0, 0x8080_0000, "0x80FFFFFF /2 RNE tie to -min_norm"),
        (3, false, 0x00FF_FFFE, one, 0, 0x0000_0000, "0x00FFFFFE /2 flushes to +0"),
        (3, false, 0x0080_0000, one, 0, 0x0000_0000, "2^-126 /2 flushes to +0"),
        (3, false, 0x8080_0000, one, 0, 0x0000_0000, "-2^-126 /2 flushes to +0"),
        (3, false, 0x7F00_0000, 2.0f32.to_bits(), 0xFF00_0000, 0x7E80_0000, "fused 2^127*2 - 2^127 /2"),
        (3, false, 0x7F7F_FFFF, one, 0x7300_0000, pos_inf, "FLT_MAX + 0.5ulp tie overflows before /2"),
        (3, false, 0x7F7F_FFFE, one, 0x7300_0000, 0x7EFF_FFFE, "FLT_MAX-1ulp + 0.5ulp even tie stays finite /2"),
        (1, false, 0x7F00_0000, one, 0, pos_inf, "2^127 *2 -> +inf"),
        (2, false, 0x7E80_0000, one, 0, pos_inf, "2^126 *4 -> +inf"),
        (1, false, 0, pos_inf, one, 2.0f32.to_bits(), "0*inf + 1 *2 -> 2"),
        (1, false, sub_neg, qnan, one, 2.0f32.to_bits(), "-subnorm*qNaN + 1 *2 -> 2"),
        (1, false, sub_pos, pos_inf, neg_zero, 0x0000_0000, "subnorm*inf + (-0) *2 -> +0"),
        (2, false, pos_inf, one, pos_inf, pos_inf, "+inf*1 + +inf *4 -> +inf"),
        (3, false, neg_inf, one, neg_inf, neg_inf, "-inf*1 + -inf /2 -> -inf"),
        (1, true, 0x7F00_0000, one, 0, one, "F245 2^127 *2 clamp -> 1.0"),
        (1, true, 0.75f32.to_bits(), one, 0, one, "0.75 *2 > 1.0 clamp -> 1.0"),
        (2, true, 0.375f32.to_bits(), one, 0, one, "0.375 *4 > 1.0 clamp -> 1.0"),
        (3, true, 3.0f32.to_bits(), one, 0, one, "3.0 /2 > 1.0 clamp -> 1.0"),
        (3, true, 1.5f32.to_bits(), one, 0, 0.75f32.to_bits(), "1.5 /2 clamp -> 0.75"),
        (1, true, (-0.25f32).to_bits(), one, 0, 0x0000_0000, "-0.25 *2 < 0 clamp -> +0"),
        (2, true, (-0.125f32).to_bits(), one, 0, 0x0000_0000, "-0.125 *4 < 0 clamp -> +0"),
        (3, true, (-0.5f32).to_bits(), one, 0, 0x0000_0000, "-0.5 /2 < 0 clamp -> +0"),
        (1, true, neg_inf, one, 0, 0x0000_0000, "-inf *2 clamp -> +0"),
        (1, true, one, qnan, 0, 0x0000_0000, "F245 qNaN *2 clamp -> +0"),
        (2, true, one, snan, 0, 0x0000_0000, "F245 sNaN *4 clamp -> +0"),
        (3, true, pos_inf, one, neg_inf, 0x0000_0000, "F245 inf-inf /2 clamp -> +0"),
        (1, true, 0x0080_0000, half, 0, 0x0080_0000, "2^-126 * 0.5 *2 clamp -> 2^-126"),
    ]
}

/// F82: (clamp, v_fma_f16 operands, low-half result, label); the high half keeps `0xCAFE`.
const F82_FMA_F16_NAN_ROWS: &[(bool, [u32; 3], u16, &str)] = &[
    (false, [0x0000, 0x7C00, 0x7E42], 0xFE00, "0*inf mul_inv beats src2 qNaN"),
    (true, [0x0000, 0x7C00, 0x7E42], 0x0000, "clamped mul_inv -> +0"),
    (false, [0x7E11, 0x7C00, 0x7E42], 0x7E11, "src0 NaN payload beats src2"),
    (false, [0x3C00, 0x7C00, 0x7E42], 0x7E42, "src2 NaN payload over finite*inf"),
    (false, [0x0000, 0x7E22, 0x7E42], 0x7E22, "src1 NaN beats mul_inv and src2"),
];

const F16_FREXP_CASES: &[(u16, u16, i16, &str)] = &[
    (0x0000, 0x0000, 0, "+0.0"),
    (0x8000, 0x8000, 0, "-0.0"),
    (0x7C00, 0x7C00, 0, "+inf"),
    (0xFC00, 0xFC00, 0, "-inf"),
    (0x7E00, 0x7E00, 0, "+qNaN"),
    (0x7E42, 0x7E42, 0, "+qNaN payload"),
    (0xFE55, 0xFE55, 0, "-qNaN payload"),
    (0x7C01, 0x7C01, 0, "+sNaN"),
    (0xFC02, 0xFC02, 0, "-sNaN"),
    (0x0001, 0x3800, -23, "+2^-24 min subnormal"),
    (0x8001, 0xB800, -23, "-2^-24 neg min subnormal"),
    (0x0003, 0x3A00, -22, "3*2^-24 subnormal"),
    (0x0200, 0x3800, -14, "2^-15 subnormal"),
    (0x8200, 0xB800, -14, "-2^-15 subnormal"),
    (0x03FF, 0x3BFE, -14, "max subnormal"),
    (0x83FF, 0xBBFE, -14, "neg max subnormal"),
    (0x0400, 0x3800, -13, "min normal"),
    (0x3800, 0x3800, 0, "0.5"),
    (0x3C00, 0x3800, 1, "1.0"),
    (0x3E00, 0x3A00, 1, "1.5"),
    (0xBC00, 0xB800, 1, "-1.0"),
    (0xC000, 0xB800, 2, "-2.0"),
    (0x7BFF, 0x3BFF, 16, "65504.0 max normal"),
    (0xFBFF, 0xBBFF, 16, "-65504.0 neg max normal"),
];

const CAP_DENORM_PRESERVE: u32 = 4464;
const CAP_DENORM_FTZ: u32 = 4465;
const CAP_ROUNDING_RTE: u32 = 4467;
const CAP_ROUNDING_RTZ: u32 = 4468;

fn spv_inst(out: &mut Vec<u32>, opc: u16, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | u32::from(opc));
    out.extend_from_slice(operands);
}

/// A hand-assembled compute module in the `CompiledAlu` ABI: four push-constant roots in, one Private u32 out.
#[derive(Default)]
struct MiniSpv {
    bound: u32,
    caps: Vec<u32>,
    ext_glsl: Option<u32>,
    modes: Vec<u32>,
    annotations: Vec<u32>,
    globals: Vec<u32>,
    body: Vec<u32>,
    consts: HashMap<(u32, u32), u32>,
    fn_types: HashMap<(u32, Vec<u32>), u32>,
    main: u32,
    void: u32,
    u32_t: u32,
    f32_t: u32,
    ptr_pc_u32: u32,
    ptr_priv_u32: u32,
    pc: u32,
    out: u32,
}

impl MiniSpv {
    fn new() -> Self {
        let mut s = Self { bound: 1, ..Self::default() };
        s.void = s.global(op::TYPE_VOID, &[]);
        s.global(op::TYPE_BOOL, &[]);
        s.u32_t = s.global(op::TYPE_INT, &[32, 0]);
        s.f32_t = s.global(op::TYPE_FLOAT, &[32]);
        let len = s.konst(u32::from(input_root().at) + 4);
        let arr = s.global(op::TYPE_ARRAY, &[s.u32_t, len]);
        let block = s.global(op::TYPE_STRUCT, &[arr]);
        spv_inst(&mut s.annotations, op::DECORATE, &[arr, dec::ARRAY_STRIDE, 4]);
        spv_inst(&mut s.annotations, op::MEMBER_DECORATE, &[block, 0, dec::OFFSET, 0]);
        spv_inst(&mut s.annotations, op::DECORATE, &[block, dec::BLOCK]);
        let ptr_pc = s.global(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, block]);
        s.ptr_pc_u32 = s.global(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, s.u32_t]);
        s.ptr_priv_u32 = s.global(op::TYPE_POINTER, &[storage::PRIVATE, s.u32_t]);
        s.pc = s.id();
        spv_inst(&mut s.globals, op::VARIABLE, &[ptr_pc, s.pc, storage::PUSH_CONSTANT]);
        s.out = s.id();
        spv_inst(&mut s.globals, op::VARIABLE, &[s.ptr_priv_u32, s.out, storage::PRIVATE]);
        s.main = s.id();
        s
    }

    fn id(&mut self) -> u32 {
        self.bound += 1;
        self.bound - 1
    }

    fn global(&mut self, opc: u16, operands: &[u32]) -> u32 {
        let id = self.id();
        spv_inst(&mut self.globals, opc, &[&[id][..], operands].concat());
        id
    }

    fn konst(&mut self, v: u32) -> u32 {
        let ty = self.u32_t;
        if let Some(&id) = self.consts.get(&(ty, v)) {
            return id;
        }
        let id = self.id();
        spv_inst(&mut self.globals, op::CONSTANT, &[ty, id, v]);
        self.consts.insert((ty, v), id);
        id
    }

    fn fn_type(&mut self, ret: u32, params: &[u32]) -> u32 {
        if let Some(&id) = self.fn_types.get(&(ret, params.to_vec())) {
            return id;
        }
        let id = self.global(op::TYPE_FUNCTION, &[&[ret][..], params].concat());
        self.fn_types.insert((ret, params.to_vec()), id);
        id
    }

    fn mode(&mut self, cap: u32, mode: u32) {
        self.caps.push(cap);
        self.modes.extend([mode, 32]);
    }

    fn begin(&mut self, f: u32, ret: u32, fn_ty: u32, params: &[u32]) -> Vec<u32> {
        spv_inst(&mut self.body, op::FUNCTION, &[ret, f, 0, fn_ty]);
        let ids = params
            .iter()
            .map(|&ty| {
                let p = self.id();
                spv_inst(&mut self.body, op::FUNCTION_PARAMETER, &[ty, p]);
                p
            })
            .collect();
        let label = self.id();
        spv_inst(&mut self.body, op::LABEL, &[label]);
        ids
    }

    fn helper(&mut self, ret: u32, params: &[u32]) -> (u32, Vec<u32>) {
        let f = self.id();
        let fn_ty = self.fn_type(ret, params);
        (f, self.begin(f, ret, fn_ty, params))
    }

    fn op(&mut self, opc: u16, ty: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        spv_inst(&mut self.body, opc, &[&[ty, id][..], operands].concat());
        id
    }

    fn glsl(&mut self, ext_op: u32, ty: u32, operands: &[u32]) -> u32 {
        let ext = match self.ext_glsl {
            Some(id) => id,
            None => {
                let id = self.id();
                self.ext_glsl = Some(id);
                id
            }
        };
        let id = self.id();
        let mut ops = Vec::with_capacity(4 + operands.len());
        ops.extend_from_slice(&[ty, id, ext, ext_op]);
        ops.extend_from_slice(operands);
        spv_inst(&mut self.body, op::EXT_INST, &ops);
        id
    }

    fn call(&mut self, ty: u32, f: u32, args: &[u32]) -> u32 {
        self.op(op::FUNCTION_CALL, ty, &[&[f][..], args].concat())
    }

    fn ret(&mut self, v: u32) {
        spv_inst(&mut self.body, op::RETURN_VALUE, &[v]);
        spv_inst(&mut self.body, op::FUNCTION_END, &[]);
    }

    fn root(&mut self, k: u32) -> u32 {
        let c0 = self.konst(0);
        let idx = self.konst(input_root().word(k).expect("an input").into());
        let ptr = self.op(op::ACCESS_CHAIN, self.ptr_pc_u32, &[self.pc, c0, idx]);
        self.op(op::LOAD, self.u32_t, &[ptr])
    }

    fn entry(&mut self, build: impl FnOnce(&mut Self, [u32; 4]) -> u32) {
        let fn_void = self.fn_type(self.void, &[]);
        self.begin(self.main, self.void, fn_void, &[]);
        let roots = [0, 1, 2, 3].map(|k| self.root(k));
        let v = build(self, roots);
        spv_inst(&mut self.body, op::STORE, &[self.out, v]);
        spv_inst(&mut self.body, op::RETURN, &[]);
        spv_inst(&mut self.body, op::FUNCTION_END, &[]);
    }

    fn finish(&self) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, self.bound, 0];
        for &c in std::iter::once(&cap::SHADER).chain(&self.caps) {
            spv_inst(&mut w, op::CAPABILITY, &[c]);
        }
        if let Some(ext) = self.ext_glsl {
            let mut bytes = [0u8; 16];
            bytes[..12].copy_from_slice(b"GLSL.std.450");
            let ext_words: [u32; 4] = std::array::from_fn(|k| {
                u32::from_le_bytes(bytes[4 * k..4 * k + 4].try_into().unwrap())
            });
            spv_inst(&mut w, op::EXT_INST_IMPORT, &[ext, ext_words[0], ext_words[1], ext_words[2], ext_words[3]]);
        }
        spv_inst(&mut w, op::MEMORY_MODEL, &[0, 1]);
        let name = u32::from_le_bytes(*b"main");
        spv_inst(&mut w, op::ENTRY_POINT, &[exec_model::GL_COMPUTE, self.main, name, 0, self.pc, self.out]);
        spv_inst(&mut w, op::EXECUTION_MODE, &[self.main, exec_mode::LOCAL_SIZE, 1, 1, 1]);
        for mode in self.modes.chunks(2) {
            spv_inst(&mut w, op::EXECUTION_MODE, &[self.main, mode[0], mode[1]]);
        }
        w.extend(&self.annotations);
        w.extend(&self.globals);
        w.extend(&self.body);
        w
    }
}

#[test]
fn evaluator_helper_calls_bind_fresh_frames_and_nest() {
    let mut s = MiniSpv::new();
    let u = s.u32_t;
    let (f, p) = s.helper(u, &[u, u]);
    let three = s.konst(3);
    let t = s.op(op::I_MUL, u, &[p[0], three]);
    let r = s.op(op::I_ADD, u, &[t, p[1]]);
    s.ret(r);
    let (g, q) = s.helper(u, &[u]);
    let one = s.konst(1);
    let a = s.call(u, f, &[q[0], one]);
    let b = s.call(u, f, &[a, q[0]]);
    let r = s.op(op::BITWISE_XOR, u, &[a, b]);
    s.ret(r);
    let mut sites = [0; 3];
    s.entry(|s, [x, y, _, _]| {
        sites[0] = s.call(u, f, &[x, y]);
        sites[1] = s.call(u, f, &[y, x]);
        sites[2] = s.call(u, g, &[sites[0]]);
        s.op(op::I_ADD, u, &[sites[2], sites[1]])
    });
    let words = s.finish();
    run_spirv_val(&words);
    let host_f = |x: u32, y: u32| x.wrapping_mul(3).wrapping_add(y);
    let host_g = |x: u32| host_f(x, 1) ^ host_f(host_f(x, 1), x);
    let eval = SpvCsEval::parse(&words);
    assert_eq!(eval.callees.len(), 2, "f and g are each planned once across three call sites");
    for inputs in [[7, 11, 0, 0], [0xFFFF_FFF0, 3, 0, 0], [0, 0, 0, 0]] {
        let [x, y, ..] = inputs;
        let want = [host_f(x, y), host_f(y, x), host_g(host_f(x, y))];
        for (site, w) in sites.iter().zip(want) {
            let got = SpvCsEval::try_parse_value(&words, *site).unwrap().eval(inputs);
            assert_eq!(got, w, "call %{site} inputs={inputs:?}");
        }
        assert_eq!(eval.eval(inputs), want[2].wrapping_add(want[1]));
        assert_eq!(eval.eval_f32(inputs, Fp32EvalCfg::default()), want[2].wrapping_add(want[1]));
    }
}

fn assert_evaluator_rejects(why: &str, build: impl FnOnce(&mut MiniSpv)) {
    let mut s = MiniSpv::new();
    build(&mut s);
    match SpvCsEval::try_parse(&s.finish()) {
        Ok(_) => panic!("evaluator accepted a module it must reject ({why})"),
        Err(err) => assert!(err.contains(why), "expected `{why}`, got `{err}`"),
    }
}

#[test]
fn evaluator_rejects_unknown_callees_signatures_recursion_and_impure_helpers() {
    assert_evaluator_rejects("unknown function", |s| {
        let u = s.u32_t;
        s.entry(|s, [x, ..]| {
            let bogus = s.konst(99);
            s.call(u, bogus, &[x])
        });
    });
    assert_evaluator_rejects("unknown signature", |s| {
        let u = s.u32_t;
        let f = s.id();
        let p = s.begin(f, u, u, &[u]);
        s.ret(p[0]);
        s.entry(|s, [x, ..]| s.call(u, f, &[x]));
    });
    assert_evaluator_rejects("disagrees with its signature", |s| {
        let u = s.u32_t;
        let f = s.id();
        let fn_ty = s.fn_type(u, &[u, u]);
        let p = s.begin(f, u, fn_ty, &[u]);
        s.ret(p[0]);
        s.entry(|s, [x, ..]| s.call(u, f, &[x]));
    });
    assert_evaluator_rejects("passes 1 arguments to 2 parameters", |s| {
        let u = s.u32_t;
        let (f, p) = s.helper(u, &[u, u]);
        s.ret(p[0]);
        s.entry(|s, [x, ..]| s.call(u, f, &[x]));
    });
    assert_evaluator_rejects("is not of type", |s| {
        let (u, fl) = (s.u32_t, s.f32_t);
        let (f, p) = s.helper(u, &[u]);
        s.ret(p[0]);
        s.entry(|s, [x, ..]| {
            let xf = s.op(op::BITCAST, fl, &[x]);
            s.call(u, f, &[xf])
        });
    });
    assert_evaluator_rejects("result type differs", |s| {
        let (u, fl) = (s.u32_t, s.f32_t);
        let (f, p) = s.helper(u, &[u]);
        s.ret(p[0]);
        s.entry(|s, [x, ..]| {
            let r = s.call(fl, f, &[x]);
            s.op(op::BITCAST, u, &[r])
        });
    });
    assert_evaluator_rejects("unsupported type", |s| {
        let (u, ptr) = (s.u32_t, s.ptr_priv_u32);
        let (f, p) = s.helper(u, &[ptr, u]);
        s.ret(p[1]);
        let out = s.out;
        s.entry(|s, [x, ..]| s.call(u, f, &[out, x]));
    });
    assert_evaluator_rejects("recursive call", |s| {
        let u = s.u32_t;
        let (f, p) = s.helper(u, &[u]);
        let r = s.call(u, f, &[p[0]]);
        s.ret(r);
        s.entry(|s, [x, ..]| s.call(u, f, &[x]));
    });
    assert_evaluator_rejects("recursive call", |s| {
        let u = s.u32_t;
        let g = s.id();
        let (f, p) = s.helper(u, &[u]);
        let r = s.call(u, g, &[p[0]]);
        s.ret(r);
        let fn_ty = s.fn_type(u, &[u]);
        let q = s.begin(g, u, fn_ty, &[u]);
        let r = s.call(u, f, &[q[0]]);
        s.ret(r);
        s.entry(|s, [x, ..]| s.call(u, f, &[x]));
    });
    assert_evaluator_rejects("recursive call", |s| {
        let (u, void, main) = (s.u32_t, s.void, s.main);
        let (f, p) = s.helper(u, &[u]);
        let back = s.call(void, main, &[]);
        let r = s.op(op::I_ADD, u, &[p[0], back]);
        s.ret(r);
        s.entry(|s, [x, ..]| s.call(u, f, &[x]));
    });
    assert_evaluator_rejects("has 2 OpReturnValue", |s| {
        let u = s.u32_t;
        let (f, p) = s.helper(u, &[u, u]);
        spv_inst(&mut s.body, op::RETURN_VALUE, &[p[0]]);
        let label = s.id();
        spv_inst(&mut s.body, op::LABEL, &[label]);
        s.ret(p[1]);
        s.entry(|s, [x, y, ..]| s.call(u, f, &[x, y]));
    });
    assert_evaluator_rejects("reads push constants", |s| {
        let u = s.u32_t;
        let (f, p) = s.helper(u, &[u]);
        let hidden = s.root(3);
        let r = s.op(op::I_ADD, u, &[p[0], hidden]);
        s.ret(r);
        s.entry(|s, [x, ..]| s.call(u, f, &[x]));
    });
    assert_evaluator_rejects("side effects", |s| {
        let (u, out) = (s.u32_t, s.out);
        let (f, p) = s.helper(u, &[u]);
        spv_inst(&mut s.body, op::STORE, &[out, p[0]]);
        s.ret(p[0]);
        s.entry(|s, [x, ..]| s.call(u, f, &[x]));
    });
    assert_evaluator_rejects("is used by function", |s| {
        let u = s.u32_t;
        let g = s.id();
        let mut caller_value = 0;
        s.entry(|s, [x, ..]| {
            caller_value = x;
            s.call(u, g, &[x])
        });
        let fn_ty = s.fn_type(u, &[u]);
        let q = s.begin(g, u, fn_ty, &[u]);
        let r = s.op(op::I_ADD, u, &[q[0], caller_value]);
        s.ret(r);
    });
    assert_evaluator_rejects("conflicting float controls for width 32", |s| {
        s.mode(CAP_DENORM_PRESERVE, MODE_DENORM_PRESERVE);
        s.mode(CAP_DENORM_FTZ, MODE_DENORM_FTZ);
        s.entry(|_, [x, ..]| x);
    });
    assert_evaluator_rejects("RoundingModeRTZ", |s| {
        s.mode(CAP_ROUNDING_RTZ, MODE_ROUND_RTZ);
        s.entry(|_, [x, ..]| x);
    });
}

#[test]
fn evaluator_helper_bodies_counted_once_at_1_2_and_32_call_sites() {
    let host_h = |x: u32, y: u32| x.wrapping_mul(y) ^ 0x9E37_79B9;
    for sites in [1u32, 2, 32] {
        let mut s = MiniSpv::new();
        let u = s.u32_t;
        let (h, p) = s.helper(u, &[u, u]);
        let salt = s.konst(0x9E37_79B9);
        let m = s.op(op::I_MUL, u, &[p[0], p[1]]);
        let r = s.op(op::BITWISE_XOR, u, &[m, salt]);
        s.ret(r);
        let mut calls = Vec::new();
        s.entry(|s, [x, y, _, _]| {
            let mut acc = s.konst(0);
            for site in 0..sites {
                let off = s.konst(site);
                let xi = s.op(op::I_ADD, u, &[x, off]);
                let c = s.call(u, h, &[xi, y]);
                calls.push(c);
                acc = s.op(op::I_ADD, u, &[acc, c]);
            }
            acc
        });
        let words = s.finish();
        run_spirv_val(&words);
        assert_eq!(spv_operands(&words, op::FUNCTION).count(), 2, "{sites} sites: one helper body plus the entry");
        let eval = SpvCsEval::parse(&words);
        assert_eq!(eval.callees.len(), 1, "{sites} sites: the helper body is planned once");
        let want_calls: Vec<(u32, u32)> = calls.iter().map(|&c| (c, h)).collect();
        assert_eq!(eval.module.math_helper_calls(), want_calls);
        for inputs in [[3u32, 5, 0, 0], [0xDEAD_BEEF, 0x1234_5679, 0, 0]] {
            let want: Vec<u32> = (0..sites).map(|i| host_h(inputs[0].wrapping_add(i), inputs[1])).collect();
            for (k, (&call, &w)) in calls.iter().zip(&want).enumerate() {
                let got = SpvCsEval::try_parse_value(&words, call).unwrap().eval(inputs);
                assert_eq!(got, w, "{sites} sites: call #{k} inputs={inputs:#x?}");
            }
            assert_eq!(eval.eval(inputs), want.iter().fold(0u32, |a, &w| a.wrapping_add(w)));
        }
    }
}

// Bitcasts the four roots to f32, runs `build`, and stores the f32 result's bits.
fn mini_f32_module(modes: &[(u32, u32)], build: impl FnOnce(&mut MiniSpv, [u32; 4]) -> u32) -> Vec<u32> {
    let mut s = MiniSpv::new();
    for &(cap, mode) in modes {
        s.mode(cap, mode);
    }
    s.entry(|s, roots| {
        let (u, fl) = (s.u32_t, s.f32_t);
        let roots = roots.map(|r| s.op(op::BITCAST, fl, &[r]));
        let r = build(s, roots);
        s.op(op::BITCAST, u, &[r])
    });
    s.finish()
}

const MODES_FTZ_RTE: &[(u32, u32)] = &[(CAP_DENORM_FTZ, MODE_DENORM_FTZ), (CAP_ROUNDING_RTE, MODE_ROUND_RTE)];
const MODES_PRESERVE_RTE: &[(u32, u32)] = &[(CAP_DENORM_PRESERVE, MODE_DENORM_PRESERVE), (CAP_ROUNDING_RTE, MODE_ROUND_RTE)];

fn host_results(words: &[u32], inputs: [u32; 4]) -> Vec<(String, u32)> {
    SpvCsEval::parse(words).eval_host(inputs, Fp32EvalCfg::default())
}

#[test]
fn evaluator_host_rounding_and_denorm_modes_reach_helper_bodies() {
    let nested_add = |modes: &[(u32, u32)]| {
        let mut s = MiniSpv::new();
        for &(cap, mode) in modes {
            s.mode(cap, mode);
        }
        let (u, fl) = (s.u32_t, s.f32_t);
        let (add, p) = s.helper(fl, &[fl, fl]);
        let r = s.op(op::F_ADD, fl, &[p[0], p[1]]);
        s.ret(r);
        let (twice, q) = s.helper(fl, &[fl, fl]);
        let a = s.call(fl, add, &[q[0], q[1]]);
        let r = s.call(fl, add, &[a, q[1]]);
        s.ret(r);
        let (mul, m) = s.helper(fl, &[fl, fl]);
        let r = s.op(op::F_MUL, fl, &[m[0], m[1]]);
        s.ret(r);
        let mut sites = (0, 0);
        s.entry(|s, roots| {
            let [x, y, z, w] = roots.map(|r| s.op(op::BITCAST, fl, &[r]));
            let sum = s.call(fl, twice, &[x, y]);
            let prod = s.call(fl, mul, &[z, w]);
            sites = (s.op(op::BITCAST, u, &[sum]), s.op(op::BITCAST, u, &[prod]));
            s.op(op::BITWISE_XOR, u, &[sites.0, sites.1])
        });
        (s.finish(), sites)
    };
    let inputs = [0x3F80_0000, 0x33C0_0000, 0x0080_0000, 0x3F7F_FFFF];
    let (x, y) = (f32::from_bits(inputs[0]), f32::from_bits(inputs[1]));
    let chain = |mode| f32_add_mode(f32_add_mode(x, y, mode), y, mode).to_bits();
    assert_ne!(chain(RoundMode::Rne), chain(RoundMode::TowardNegInf), "witness must separate rounding modes");

    let (words, (sum, prod)) = nested_add(&[]);
    run_spirv_val(&words);
    let sum_eval = SpvCsEval::try_parse_value(&words, sum).unwrap();
    assert_eq!(sum_eval.callees.len(), 2);
    let host = sum_eval.eval_host(inputs, Fp32EvalCfg::default());
    assert_eq!(host.len(), 3, "no float controls: denormal-preserving hardware x three roundings");
    for (label, cfg) in sum_eval.host_cfgs(Fp32EvalCfg::default()) {
        assert_eq!(sum_eval.eval_f32(inputs, cfg), chain(cfg.round_mode), "nested helper sum under {label}");
    }
    let prod_eval = SpvCsEval::try_parse_value(&words, prod).unwrap();
    let prod_host: HashMap<String, u32> = prod_eval.eval_host(inputs, Fp32EvalCfg::default()).into_iter().collect();
    assert_eq!(prod_host["preserve/Rne"], 0x0080_0000, "RNE tie rounds up to min_normal");
    assert_eq!(prod_host["preserve/TowardNegInf"], 0x007F_FFFF);
    let cfg = |ftz, early_flush, round_mode| Fp32EvalCfg { ftz, early_flush, round_mode, ..Fp32EvalCfg::default() };
    assert_eq!(prod_eval.eval_f32(inputs, cfg(true, false, RoundMode::Rne)), 0x0080_0000, "post-round flush keeps min_normal");
    assert_eq!(prod_eval.eval_f32(inputs, cfg(true, true, RoundMode::Rne)), 0, "pre-round tininess flushes inside the helper");
    assert_eq!(prod_eval.eval_f32(inputs, cfg(true, false, RoundMode::TowardNegInf)), 0);

    let (words, (sum, prod)) = nested_add(MODES_FTZ_RTE);
    run_spirv_val(&words);
    let labels: Vec<String> = SpvCsEval::try_parse_value(&words, sum)
        .unwrap()
        .eval_host(inputs, Fp32EvalCfg::default())
        .into_iter()
        .map(|(label, got)| {
            assert_eq!(got, chain(RoundMode::Rne), "{label}");
            label
        })
        .collect();
    assert_eq!(labels, ["ftz/Rne"]);
    let prod_host = SpvCsEval::try_parse_value(&words, prod).unwrap().eval_host(inputs, Fp32EvalCfg::default());
    assert_eq!(prod_host, [("ftz/Rne".to_string(), 0x0080_0000)]);

    let (words, (_, prod)) = nested_add(MODES_PRESERVE_RTE);
    run_spirv_val(&words);
    let prod_host = SpvCsEval::try_parse_value(&words, prod).unwrap().eval_host(inputs, Fp32EvalCfg::default());
    assert_eq!(prod_host, [("preserve/Rne".to_string(), 0x0080_0000)]);
}

fn guest_f32(opc: u16, a: u32, b: u32, guest: GuestDenorm32) -> u32 {
    let input = |bits: u32| {
        let f = f32::from_bits(bits);
        if guest.field() & 1 == 0 { flush_f32_denorm(f) } else { f }
    };
    let r = match opc {
        op::F_ADD => input(a) + input(b),
        op::F_MUL => input(a) * input(b),
        _ => unreachable!(),
    };
    (if guest.field() & 2 == 0 { flush_f32_denorm(r) } else { r }).to_bits()
}

/// F267/F284 pins: (op, a, b, result per guest FP_DENORM field 0..=3, label).
const F267_PINS: &[(u16, u32, u32, [u32; 4], &str)] = &[
    (op::F_ADD, 0x0080_0000, 0x807F_FFFF, [0x0080_0000, 0x0000_0000, 0x0080_0000, 0x0000_0001], "min_normal + -largest_subnormal"),
    (op::F_ADD, 0x807F_FFFF, 0x0080_0000, [0x0080_0000, 0x0000_0000, 0x0080_0000, 0x0000_0001], "operand mirror"),
    (op::F_ADD, 0x8080_0000, 0x007F_FFFF, [0x8080_0000, 0x8000_0000, 0x8080_0000, 0x8000_0001], "signed mirror"),
    (op::F_ADD, 0x007F_FFFF, 0x8080_0000, [0x8080_0000, 0x8000_0000, 0x8080_0000, 0x8000_0001], "signed operand mirror"),
    (op::F_MUL, 0x0080_0000, 0x3F7F_FFFF, [0x0080_0000; 4], "RNE tie rounds up to min_normal"),
    (op::F_MUL, 0x3F7F_FFFF, 0x0080_0000, [0x0080_0000; 4], "tie operand mirror"),
    (op::F_MUL, 0x8080_0000, 0x3F7F_FFFF, [0x8080_0000; 4], "negative tie rounds to -min_normal"),
    (op::F_MUL, 0x0080_0000, 0x3F7F_FFFE, [0x0000_0000, 0x0000_0000, 0x007F_FFFF, 0x007F_FFFF], "exact neighbour below the tie"),
    (op::F_MUL, 0x8080_0000, 0x3F7F_FFFE, [0x8000_0000, 0x8000_0000, 0x807F_FFFF, 0x807F_FFFF], "negative exact neighbour"),
    (op::F_MUL, 0x0080_0000, 0x3F7F_FFFD, [0x0000_0000, 0x0000_0000, 0x007F_FFFE, 0x007F_FFFE], "subnormal tie rounds to even"),
    (op::F_MUL, 0x0080_0001, 0x3F7F_FFFF, [0x0080_0000; 4], "neighbour above the tie"),
    (op::F_MUL, 0x8080_0000, 0x0080_0000, [0x8000_0000; 4], "legacy mul underflow keeps -0"),
];

#[test]
fn f267_guest_oracle_pins_and_native_host_modes_cannot_meet_them() {
    for &(opc, a, b, want, lbl) in F267_PINS {
        for guest in GuestDenorm32::ALL {
            assert_eq!(guest_f32(opc, a, b, guest), want[guest.field()], "{lbl} under {guest:?}");
        }
    }
    let native = |opc: u16, modes: &[(u32, u32)]| {
        let words = mini_f32_module(modes, |s, [x, y, _, _]| s.op(opc, s.f32_t, &[x, y]));
        run_spirv_val(&words);
        words
    };
    let values = |words: &[u32], a: u32, b: u32| -> Vec<u32> {
        let mut v: Vec<u32> = host_results(words, [a, b, 0, 0]).into_iter().map(|(_, r)| r).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let add = [native(op::F_ADD, &[]), native(op::F_ADD, MODES_FTZ_RTE), native(op::F_ADD, MODES_PRESERVE_RTE)];
    assert_eq!(values(&add[0], 0x0080_0000, 0x807F_FFFF), [0x0000_0001], "an unconstrained host keeps the exact subnormal");
    assert_eq!(values(&add[1], 0x0080_0000, 0x807F_FFFF), [0x0080_0000], "host FTZ is the input-flush control");
    assert_eq!(values(&add[2], 0x0080_0000, 0x807F_FFFF), [0x0000_0001], "host preserve is the preserve control");
    assert_eq!(values(&add[1], 0x8080_0000, 0x007F_FFFF), [0x8080_0000]);
    assert_eq!(values(&add[2], 0x8080_0000, 0x007F_FFFF), [0x8000_0001]);
    let mul = [native(op::F_MUL, &[]), native(op::F_MUL, MODES_FTZ_RTE), native(op::F_MUL, MODES_PRESERVE_RTE)];
    assert_eq!(values(&mul[0], 0x0080_0000, 0x3F7F_FFFF), [0x007F_FFFF, 0x0080_0000], "unpinned rounding splits the tie");
    assert_eq!(values(&mul[1], 0x0080_0000, 0x3F7F_FFFF), [0x0080_0000], "post-round flush keeps min_normal");
    assert_eq!(values(&mul[2], 0x0080_0000, 0x3F7F_FFFF), [0x0080_0000]);
    assert_eq!(values(&mul[1], 0x8080_0000, 0x3F7F_FFFF), [0x8080_0000]);
    assert_eq!(values(&mul[1], 0x8080_0000, 0x0080_0000), [0x8000_0000]);
    assert_eq!(values(&mul[2], 0x8080_0000, 0x0080_0000), [0x8000_0000]);
}

#[test]
fn f267_f284_v2_fp32_denorm_pins_by_guest_mode_caps_and_opt() {
    let insts = [
        ("v_add_f32", op::F_ADD, v_add_f32_v3_v0_v1().to_vec()),
        ("v_mul_f32", op::F_MUL, vop2_v3_v0_v1(0x08).to_vec()),
        ("v_mul_legacy_f32", op::F_MUL, vop2_v3_v0_v1(0x07).to_vec()),
    ];
    let guests = std::iter::once((Vec::new(), GuestDenorm32::ENTRY))
        .chain(GuestDenorm32::ALL.map(|g| (g.prefix(), g)));
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    for (prefix, guest) in guests {
        for caps in Fp32Caps::ALL {
            for (name, opc, inst) in &insts {
                let compiled = CompiledAlu::compile_selected(&prefix, inst, caps);
                for (eval, target) in compiled.evals.iter().zip(&compiled.labels) {
                    let mode = eval.module.denorm32;
                    assert!(
                        mode != EntryFp32Mode::FlushToZero || guest == GuestDenorm32::FlushBoth,
                        "{name} {guest:?} [{target}]: host FTZ also flushes what the guest keeps"
                    );
                }
                for &(_, a, b, want, lbl) in F267_PINS.iter().filter(|row| row.0 == *opc) {
                    let label = format!("{name} {lbl} guest={guest:?} prefix={prefix:08x?}");
                    compiled.assert_host_exact([a, b, 0, 0], want[guest.field()], base, &label);
                }
            }
        }
    }
}

#[test]
fn helper_bodies_counted_once_and_each_call_evaluated() {
    let mac_half = vop3_v3(0x106, 0, 0, 0, 3, false);
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let one = 0x3F80_0000;
    let mut functions_per_target: HashMap<String, usize> = HashMap::new();
    for sites in [1usize, 2, 32] {
        let inst: Vec<u32> = mac_half.iter().copied().cycle().take(2 * sites).collect();
        let compiled = CompiledAlu::compile_selected(&[], &inst, Fp32Caps::DENIED);
        for ((eval, spirv), target) in compiled.evals.iter().zip(&compiled.spirv).zip(&compiled.labels) {
            let label = format!("{sites} sites [{target}]");
            let all = eval.module.math_helper_calls();
            let legacy = all.last().expect("a legacy call").1;
            let (calls, flushes): (Vec<_>, Vec<_>) = all.iter().partition(|&&(_, f)| f == legacy);
            assert_eq!(calls.len(), sites, "{label}: one legacy body call per v_mac_legacy_f32 site");
            assert_eq!(flushes.len(), 3, "{label}: the 0xC0 entry flushes only the 3 raw entry f32 sources (legacy outputs are already flushed)");
            assert!(flushes.iter().all(|&&(_, f)| f == flushes[0].1), "{label}: every input flush calls one interned body");
            let functions = eval.module.functions.len();
            assert_eq!(eval.callees.len(), eval.module.math_helpers(), "{label}: each math helper body is planned once");
            assert_eq!(*functions_per_target.entry(target.clone()).or_insert(functions), functions, "{label}: bodies grew with call sites");
            for (a, b, acc0) in [(one, one, 0), (0, 0x7F80_0000, one)] {
                let chain: Vec<u32> = (0..sites)
                    .scan(acc0, |acc, _| {
                        *acc = oracle_legacy_fma_f32_omod(a, b, *acc, 3, false);
                        Some(*acc)
                    })
                    .collect();
                for (k, (&&(call, _), &want)) in calls.iter().zip(&chain).enumerate() {
                    let site = SpvCsEval::try_parse_value(spirv, call).unwrap_or_else(|e| panic!("{label}: {e}"));
                    for (host, got) in site.eval_host([a, b, 0, acc0], base) {
                        assert_eq!(got, want, "{label} call #{k} host={host} a={a:#010x} b={b:#010x}");
                    }
                }
                for (host, got) in eval.eval_host([a, b, 0, acc0], base) {
                    assert_eq!(got, chain[sites - 1], "{label} store host={host}");
                }
            }
        }
    }
}

/// The f32 input flush (on u32 bits) is bit-exact on denormals, signed zeros, min normals, infinities and NaN payloads under every host behaviour the modes leave open.
#[test]
fn v2_f32_input_flush_is_bit_exact_on_specials() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let one = 0x3F80_0000;
    let rows: &[(u32, u32, &str)] = &[
        (0x0000_0001, 0x0000_0000, "smallest positive denormal"),
        (0x807F_FFFF, 0x8000_0000, "largest negative denormal keeps its sign"),
        (0x0040_0000, 0x0000_0000, "mid denormal"),
        (0x0000_0000, 0x0000_0000, "+0"),
        (0x8000_0000, 0x8000_0000, "-0"),
        (0x0080_0000, 0x0080_0000, "+min normal passes"),
        (0x8080_0000, 0x8080_0000, "-min normal passes"),
        (0x7F80_0000, 0x7F80_0000, "+inf"),
        (0xFF80_0000, 0xFF80_0000, "-inf"),
        (0x7FC1_2345, 0x7FC1_2345, "qNaN payload"),
        (0xFFC0_0ABC, 0xFFC0_0ABC, "negative qNaN payload"),
    ];
    let mul = vop2_v3_v0_v1(0x08);
    for caps in Fp32Caps::ALL {
        let compiled = CompiledAlu::compile_selected(&GuestDenorm32::FlushBoth.prefix(), &mul, caps);
        for &(x, want, what) in rows {
            // A NaN row checks the flush keeps the payload: the host multiply then propagates it rather than canonicalizing.
            let cfg = if (x & 0x7FFF_FFFF) > 0x7F80_0000 { Fp32EvalCfg { clobber_nan: false, ..base } } else { base };
            compiled.assert_host_exact([x, one, 0, 0], want, cfg, &format!("v_mul_f32 x*1 flush-both {what} {caps:?}"));
        }
    }
}

#[test]
fn v2_cvt_rpi_i32_f32_is_exact_floor_of_v_plus_half() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let rpi = CompiledAlu::compile_selected(&[], &vop1_v3_v0(0x00C), Fp32Caps::DENIED);
    for (v, want) in [
        (0.49999997f32, 0i32),
        (0.5, 1),
        (-0.5, 0),
        (1.5, 2),
        (-1.5, -1),
        (8_388_609.0, 8_388_609),
        (-8_388_609.0, -8_388_609),
    ] {
        rpi.assert_host_exact([v.to_bits(), 0, 0, 0], want as u32, base, &format!("v_cvt_rpi_i32_f32 {v:e}"));
    }
}

/// F246/F255 raw GFX1036 bits (`MODE.IEEE = 0`, live `supplemental_f228_f246_f255_matrix`), identical for OMOD off, x2, x4 and /2.
const F246_F255_LEGACY_SILICON_ROWS: &[([u32; 3], u32, &str)] = &[
    ([0xFFC1_2345, 0x3F80_0000, 0x3F80_0000], 0xFFC1_2345, "negative qNaN src0 payload kept"),
    ([0x3F80_0000, 0x7F80_0001, 0x3F80_0000], 0x7F80_0001, "sNaN src1 propagates unquieted"),
    ([0x3F80_0000, 0x3F80_0000, 0x7FC0_0ABC], 0x7FC0_0ABC, "qNaN src2 payload kept"),
    ([0x7FC0_0001, 0xFFC0_0002, 0x7FC0_0003], 0x7FC0_0001, "src0 NaN wins over src1 and src2"),
    ([0x7F80_0000, 0x3F80_0001, 0xFF80_0002], 0xFF80_0002, "negative sNaN src2 propagates unquieted"),
    ([0x7F80_0001, 0x3F80_0000, 0xFF80_0000], 0x7F80_0001, "sNaN src0 beats generated Inf-Inf"),
    ([0x7F80_0000, 0x3F80_0000, 0xFF80_0000], 0xFFC0_0000, "generated Inf-Inf NaN is negative"),
    ([0x0000_0000, 0xFF80_0000, 0x8000_0000], 0x0000_0000, "0*-Inf + -0 = +0"),
];

#[test]
fn f246_f255_v2_legacy_fma_nan_propagation_matches_gfx1036() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    for omod in 0..=3u8 {
        let mad = CompiledAlu::compile_selected(&[], &vop3_v3(0x140, 0, 0, 0, omod, false), Fp32Caps::DENIED);
        let mac = CompiledAlu::compile_selected(&[], &vop3_v3(0x106, 0, 0, 0, omod, false), Fp32Caps::DENIED);
        for &([a, b, c], want, lbl) in F246_F255_LEGACY_SILICON_ROWS {
            mad.assert_host_exact([a, b, c, 0], want, base, &format!("v_mad_legacy_f32 {lbl} omod={omod}"));
            mac.assert_host_exact([a, b, 0, c], want, base, &format!("v_mac_legacy_f32 {lbl} omod={omod}"));
        }
    }
}

/// F228 raw GFX1036 bits: the narrowed f32 is flushed before OMOD, so `-2^-149` scales from -0 and writes +0.
#[test]
fn f228_v2_cvt_f32_f64_flushes_before_omod() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    for omod in 1..=3u8 {
        let cvt = CompiledAlu::compile_selected(&[], &vop3_v3(0x18F, 0, 0, 0, omod, false), Fp32Caps::DENIED);
        for (bits, want, lbl) in [
            (0xB6A0_0000_0000_0000u64, 0x0000_0000, "-2^-149"),
            (0x36A0_0000_0000_0000, 0x0000_0000, "2^-149"),
            (0x8000_0000_0000_0000, 0x0000_0000, "-0"),
            (0x3690_0000_0000_0000, 0x0000_0000, "2^-150 rounds to 0 before OMOD"),
        ] {
            cvt.assert_host_exact([bits as u32, (bits >> 32) as u32, 0, 0], want, base, &format!("v_cvt_f32_f64 {lbl} omod={omod}"));
        }
    }
}

/// W3a OMOD rows the raw GFX1036 isa-matrix contradicts (cells 902/903/1048/1049): a denormal flushes before OMOD (the zero writes +0) and OMOD underflow flushes keeping its sign.
const V2_LEGACY_OMOD_SILICON: &[(&str, u32)] = &[
    ("W3a witness 2 subnormal tie *2", 0),
    ("2^-126 * 0.5 *2", 0),
    ("2^-126 * 0.25 *4", 0),
    ("subnormal tie at 2^-128 *4", 0),
    ("neg subnorm -2^-127 *2", 0),
    ("neg subnorm tie -2^-127+2^-150 *2", 0),
    ("neg subnorm even tie survives *4", 0),
    ("-2^-126 /2 flushes to +0", 0x8000_0000),
    ("2^-126 * 0.5 *2 clamp -> 2^-126", 0),
];

// v1 rows with FP32 subnormal operands encode input flush, which v2's R7 entry (`FLOAT_MODE = 0xC0`) shares.
#[test]
fn f227_f245_v2_legacy_fused_zero_factor_and_clamp_witnesses() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let mad = CompiledAlu::compile_selected(&[], &vop3_v3(0x140, 0, 0, 0, 0, false), Fp32Caps::DENIED);
    let mac = CompiledAlu::compile_selected(&[], &vop2_v3_v0_v1(0x006), Fp32Caps::DENIED);
    for &(a, b, c, want, lbl) in LEGACY_FUSED_ZERO_WITNESSES {
        mad.assert_host_exact([a, b, c, 0], want, base, &format!("v_mad_legacy_f32 {lbl}"));
        mac.assert_host_exact([a, b, 0, c], want, base, &format!("v_mac_legacy_f32 {lbl}"));
    }
    let witnesses = legacy_omod_clamp_witnesses();
    for omod in 1..=3u8 {
        for clamp in [false, true] {
            let mad = CompiledAlu::compile_selected(&[], &vop3_v3(0x140, 0, 0, 0, omod, clamp), Fp32Caps::DENIED);
            let mac = CompiledAlu::compile_selected(&[], &vop3_v3(0x106, 0, 0, 0, omod, clamp), Fp32Caps::DENIED);
            let rows = witnesses.iter().filter(|r| r.0 == omod && r.1 == clamp);
            for &(_, _, a, b, c, want, lbl) in rows {
                let want = V2_LEGACY_OMOD_SILICON.iter().find(|o| o.0 == lbl).map_or(want, |o| o.1);
                let label = format!("{lbl} omod={omod} clamp={clamp}");
                mad.assert_host_exact([a, b, c, 0], want, base, &format!("v_mad_legacy_f32 {label}"));
                mac.assert_host_exact([a, b, 0, c], want, base, &format!("v_mac_legacy_f32 {label}"));
            }
        }
    }
}

/// F229 (RDNA2 ISA V_FREXP_*_F32): ±Inf and NaN return S0 unchanged and exponent 0.
const F229_FP32_FREXP_CASES: &[(u32, u32, u32, &str)] = &[
    (0x7F80_0000, 0x7F80_0000, 0, "+inf"),
    (0xFF80_0000, 0xFF80_0000, 0, "-inf"),
    (0x7FC0_0000, 0x7FC0_0000, 0, "+qNaN"),
    (0x7FC1_2345, 0x7FC1_2345, 0, "+qNaN payload"),
    (0xFFC0_5678, 0xFFC0_5678, 0, "-qNaN payload"),
    (0x7F80_0001, 0x7F80_0001, 0, "+sNaN"),
    (0xFF80_0002, 0xFF80_0002, 0, "-sNaN payload"),
    (0x0000_0000, 0x0000_0000, 0, "+0"),
    (0x8000_0000, 0x8000_0000, 0, "-0"),
    (0x3F80_0000, 0x3F00_0000, 1, "1.0"),
    (0x3FC0_0000, 0x3F40_0000, 1, "1.5"),
    (0xC000_0000, 0xBF00_0000, 2, "-2.0"),
    (0x0080_0000, 0x3F00_0000, (-125i32) as u32, "min normal"),
    (0x7F7F_FFFF, 0x3F7F_FFFF, 128, "max normal"),
];

#[test]
fn f229_v2_fp32_frexp_inf_nan_payloads() {
    let base = Fp32EvalCfg { clobber_nan: true, poison_glsl_specials: true, ..Default::default() };
    let mant = CompiledAlu::compile_selected(&[], &vop1_v3_v0(0x40), Fp32Caps::DENIED);
    let exp = CompiledAlu::compile_selected(&[], &vop1_v3_v0(0x3F), Fp32Caps::DENIED);
    for &(x, want_mant, want_exp, lbl) in F229_FP32_FREXP_CASES {
        mant.assert_host_exact([x, 0, 0, 0], want_mant, base, &format!("v_frexp_mant_f32 {lbl}"));
        exp.assert_host_exact([x, 0, 0, 0], want_exp, base, &format!("v_frexp_exp_i32_f32 {lbl}"));
    }
}

#[test]
fn f82_v2_f16_fma_nan_priority_and_frexp_payloads() {
    let base = Fp32EvalCfg { clobber_nan: true, flush_unpack_half: true, poison_glsl_specials: true, ..Default::default() };
    let rne = [s_round_mode(0)];
    for clamp in [false, true] {
        let fma = CompiledAlu::compile_selected(&rne, &vop3_v3(0x34B, 0, 0, 0, 0, clamp), Fp32Caps::DENIED);
        for &(_, [a, b, c], want, lbl) in F82_FMA_F16_NAN_ROWS.iter().filter(|r| r.0 == clamp) {
            fma.assert_host_exact([a, b, c, 0xCAFE_0000], pack_f16(want, 0xCAFE), base, &format!("v_fma_f16 {lbl}"));
        }
    }
    let sentinel = 0xBEEFu16;
    let dst_init = pack_f16(0xDEAD, sentinel);
    let mant = CompiledAlu::compile_selected(&rne, &vop1_v3_v0(0x059), Fp32Caps::DENIED);
    let exp = CompiledAlu::compile_selected(&rne, &vop1_v3_v0(0x05A), Fp32Caps::DENIED);
    for &(inp, want_m, want_e, lbl) in F16_FREXP_CASES {
        mant.assert_host_exact([inp.into(), 0, 0, dst_init], pack_f16(want_m, sentinel), base, &format!("v_frexp_mant_f16 {lbl}"));
        exp.assert_host_exact([inp.into(), 0, 0, dst_init], pack_f16(want_e as u16, sentinel), base, &format!("v_frexp_exp_i16_f16 {lbl}"));
    }
}

#[test]
fn v2_candidate_path_translates_every_guest_host_and_opt_variant() {
    let compiled = CompiledAlu::try_compile_selected(&[], &v_add_f32_v3_v0_v1(), Fp32Caps::DENIED, FloatContract::Exact)
        .unwrap_or_else(|(label, e)| panic!("{label}: v2 must translate v_add_f32 ({:?} compiler): {e}", e.compiler));
    assert_eq!(compiled.evals.len(), 8, "guest width x host width x optimization");
    assert!(compiled.labels.iter().all(|l| l.starts_with("v2 ")));
}

#[test]
fn v2_mbcnt_with_a_per_lane_mask_source_lowers_under_partial_exec_on_every_route() {
    // A VGPR mask source merged under a partial EXEC is per-lane; marking its `FromBits` uniform left it undefined on paired hosts.
    let vop3_src = |opcode: u32, src0: u32, src1: u32| [(0x35 << 26) | (opcode << 16) | 3, (src1 << 9) | src0];
    let cases = [
        ("mbcnt_lo v0", vop3_v3(0x365, 0, 0, 0, 0, false).to_vec()),
        ("mbcnt_hi v0", vop3_v3(0x366, 0, 0, 0, 0, false).to_vec()),
        ("lane id", [vop3_src(0x365, 193, 128), vop3_src(0x366, 193, 259)].concat()),
    ];
    let sparse_exec = vec![0xBEFE_03FF, 0x8000_8d01];
    for (name, inst) in &cases {
        for prefix in [vec![], sparse_exec.clone()] {
            let words = build_f16_words_with_dst(&prefix, inst);
            for (guest64, host) in [(false, Width::W32), (true, Width::W32), (true, Width::W64)] {
                let label = format!("{name} partial_exec={} guest_wave64={guest64} host={host:?}", !prefix.is_empty());
                let opts = SpirvOptions {
                    compiler: CompilerProvenance::V2,
                    host_wave: Some(host),
                    maximal_reconvergence: true,
                    quad_control: true,
                    pair_lanes: true,
                    ..alu_options()
                };
                let sel = vesuvite_shader::translate_raw_selected(&minimal_osg1_dxbc(), &alu_test_cs(&words, guest64), &opts)
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
                assert_eq!(sel.compiler, CompilerProvenance::V2, "{label}");
                validate_spirv(&sel.translated.shader.spirv).unwrap_or_else(|e| panic!("{label}: {e}"));
            }
        }
    }
}

#[test]
fn gfx1036_v2_f16_ieee0_keeps_signalling_nans_and_their_sign() {
    let dst = pack_f16(0x1234, 0xCAFE);
    let out = |h: u16| pack_f16(h, 0xCAFE);
    let (snan, nsnan, qnan, nqnan) = (0x7C01u32, 0xFDFFu32, 0x7E55u32, 0xFEAAu32);
    let rows = [
        ([snan, 0x3C00, 0, dst], out(0x7C01)),
        ([0x3C00, nsnan, 0, dst], out(0xFDFF)),
        ([nqnan, snan, 0, dst], out(0xFEAA)),
        ([0x7C00, 0xFC00, 0, dst], out(0xFE00)),
        ([qnan, 0x3C00, 0, dst], out(0x7E55)),
    ];
    assert_v2_rows("v_add_f16", &vop2_v3_v0_v1(0x32), &rows);
    assert_v2_rows("v_mul_f16", &vop2_v3_v0_v1(0x35), &rows[..3]);
    let fma = [
        ([snan, 0x3C00, 0x3C00, dst], out(0x7C01)),
        ([0x3C00, 0x3C00, nsnan, dst], out(0xFDFF)),
        ([0x0000, 0x7C00, snan, dst], out(0xFE00)),
    ];
    assert_v2_rows("v_fma_f16", &v_fma_f16_v3_v0_v1_v2(), &fma);
}

#[test]
fn gfx1036_v2_f32_min_max_med3_order_signed_zeros_and_skip_nans() {
    let (pz, nz, one, two, half, nan) = (0u32, 0x8000_0000u32, 0x3F80_0000u32, 0x4000_0000u32, 0x3F00_0000u32, 0x7FC0_0000u32);
    assert_v2_rows("v_min_f32", &vop3_v3(0x10F, 0, 0, 0, 0, false), &[([nz, pz, 0, 0], nz), ([pz, nz, 0, 0], nz), ([nan, one, 0, 0], one)]);
    assert_v2_rows("v_max_f32", &vop3_v3(0x110, 0, 0, 0, 0, false), &[([nz, pz, 0, 0], pz), ([pz, nz, 0, 0], pz), ([nz, nz, 0, 0], nz)]);
    let med3 = [
        ([nz, pz, pz, 0], pz),
        ([nz, nz, pz, 0], nz),
        ([one, nan, half, 0], half),
        ([nan, one, two, 0], one),
        ([half, two, one, 0], one),
    ];
    assert_v2_rows("v_med3_f32", &vop3_v3(0x157, 0, 0, 0, 0, false), &med3);
}

/// `Exact` literal rules keep guest bits (Mad product flush, Med3 NaN rule, min/max `-0 < +0`); `NvObservation` is native f32 ALU and keeps only NaN- and tie-free rows.
#[test]
fn v2_exact_mad_med3_and_min_max_literal_rules_keep_guest_bits() {
    let (mn, nmn, half, one, two, nan, pz, nz) =
        (0x0080_0000u32, 0x8080_0000u32, 0x3F00_0000u32, 0x3F80_0000u32, 0x4000_0000u32, 0x7FC0_0000u32, 0u32, 0x8000_0000u32);
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let (v0, v1) = (256, 257);
    let cases: Vec<(&str, [u32; 2], Vec<([u32; 4], u32)>)> = vec![
        ("v_mad_f32(v0, v1, 1.0)", vop3_srcs(0x141, [v0, v1, 242]), vec![([mn, half, 0, 0], one), ([nmn, half, 0, 0], one)]),
        ("v_med3_f32(v0, 0, 1.0)", vop3_srcs(0x157, [v0, 128, 242]), vec![([nan, 0, 0, 0], pz), ([two, 0, 0, 0], one), ([half, 0, 0, 0], half)]),
        ("v_med3_f32(0, v1, 1.0)", vop3_srcs(0x157, [128, v1, 242]), vec![([0, nan, 0, 0], pz), ([0, two, 0, 0], one)]),
        ("v_med3_f32(v0, 1.0, 0)", vop3_srcs(0x157, [v0, 242, 128]), vec![([nan, 0, 0, 0], pz), ([half, 0, 0, 0], half)]),
        ("v_max_f32", vop3_v3(0x110, 0, 0, 0, 0, false), vec![([nz, pz, 0, 0], pz), ([pz, nz, 0, 0], pz)]),
        ("v_min_f32", vop3_v3(0x10F, 0, 0, 0, 0, false), vec![([nz, pz, 0, 0], nz), ([pz, nz, 0, 0], nz)]),
        ("v_med3_f32", vop3_v3(0x157, 0, 0, 0, 0, false), vec![([nz, pz, pz, 0], pz), ([one, nan, half, 0], half), ([nan, one, two, 0], one)]),
    ];
    let native_rows = |rows: &[([u32; 4], u32)]| -> Vec<([u32; 4], u32)> {
        rows.iter().copied().filter(|(i, w)| ![i[0], i[1], i[2], *w].iter().any(|&b| b == nan || b == nz || b == mn || b == nmn)).collect()
    };
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for guest in GuestDenorm32::ALL {
            for caps in Fp32Caps::ALL {
                for (name, inst, rows) in &cases {
                    let compiled = CompiledAlu::compile_selected_with(&guest.prefix(), inst, caps, float);
                    let rows = if float == FloatContract::Exact { rows.clone() } else { native_rows(rows) };
                    for (inputs, want) in rows {
                        compiled.assert_host_exact(inputs, want, base, &format!("{name} {guest:?} {float:?}"));
                    }
                }
                if float == FloatContract::NvObservation {
                    continue;
                }
                // `v_mad_f32` flushes under every FP_DENORM, and a zero addend keeps that: flushed `-denorm` is `-0`, and `-0 + 0 = +0`.
                let mad0 = CompiledAlu::compile_selected_with(&guest.prefix(), &vop3_srcs(0x141, [v0, v1, 128]), caps, float);
                for a in [nmn, mn] {
                    mad0.assert_host_exact([a, half, 0, 0], pz, base, &format!("v_mad_f32(v0, v1, 0) {guest:?} {float:?}"));
                }
            }
        }
    }
}

/// F507: `-2^-126 * 0.75 + 2^-102` rounds to `0x0c7fffff` unflushed; `Exact` and `Preserve` flush the product whatever FP_DENORM says (`v_mad_f32` has no denormal support), while `Unconstrained` `NvObservation` elides it.
#[test]
fn v2_mad_product_flush_at_two_pow_minus_102_by_contract() {
    let (mn, nmn, three_quarters) = (0x0080_0000u32, 0x8080_0000u32, 0x3F40_0000u32);
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let mad_literal = |c: u32| [vop3_srcs(0x141, [256, 257, 255]).as_slice(), &[c]].concat();
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for guest in GuestDenorm32::ALL {
            for caps in Fp32Caps::ALL {
                let rows: [(u32, u32, u32, u32); 6] = [
                    (0x0C80_0000, nmn, 0x0C80_0000, 0x0C7F_FFFF),
                    (0x0C80_0000, mn, 0x0C80_0000, 0x0C80_0000),
                    (0x8C80_0000, mn, 0x8C80_0000, 0x8C7F_FFFF),
                    (0x8C80_0000, nmn, 0x8C80_0000, 0x8C80_0000),
                    (0x0D00_0000, nmn, 0x0D00_0000, 0x0D00_0000),
                    (0x8D00_0000, mn, 0x8D00_0000, 0x8D00_0000),
                ];
                let unconst_nv = float == FloatContract::NvObservation && !caps.ftz32 && !caps.preserve32;
                for (c, a, flushed, raw) in rows {
                    if float == FloatContract::NvObservation && caps.ftz32 {
                        continue;
                    }
                    let compiled = CompiledAlu::compile_selected_with(&guest.prefix(), &mad_literal(c), caps, float);
                    let want = if unconst_nv { raw } else { flushed };
                    compiled.assert_host_exact([a, three_quarters, 0, 0], want, base, &format!("v_mad_f32(v0, v1, {c:#010x}) {guest:?} {float:?}"));
                }
            }
        }
    }
}

#[test]
fn gfx1036_v2_fract_keeps_nans_and_stays_below_one() {
    let rows = [
        ([0x7FC0_0000, 0, 0, 0], 0x7FC0_0000),
        ([0xFFC0_0000, 0, 0, 0], 0xFFC0_0000),
        ([0xB000_0000, 0, 0, 0], 0x3F7F_FFFF),
        ([0x3FC0_0000, 0, 0, 0], 0x3F00_0000),
    ];
    assert_v2_rows("v_fract_f32", &vop3_v3(0x1A0, 0, 0, 0, 0, false), &rows);
}

#[test]
fn gfx1036_v2_cube_ops_keep_subnormal_faces_unsigned_zero_ma_and_nans() {
    let (one, none, sub, nsub) = (0x3F80_0000u32, 0xBF80_0000u32, 0x0000_0001u32, 0x8000_0001u32);
    assert_v2_rows("v_cubesc_f32", &vop3_v3(0x145, 0, 0, 0, 0, false), &[([sub, 0, one, 0], sub), ([sub, 0, none, 0], nsub)]);
    assert_v2_rows("v_cubetc_f32", &vop3_v3(0x146, 0, 0, 0, 0, false), &[([0, sub, one, 0], nsub)]);
    let ma = [
        ([0xFFC0_5678, 0, 0, 0], 0xFFC0_5678),
        ([0x7F80_0001, 0, 0, 0], 0x7F80_0001),
        ([one, 0x7FC0_1234, 0, 0], 0x4000_0000),
        ([0, 0, 0x8000_0000, 0], 0),
        ([none, 0, 0, 0], 0xC000_0000),
    ];
    assert_v2_rows("v_cubema_f32", &vop3_v3(0x147, 0, 0, 0, 0, false), &ma);
    assert_v2_rows("v_cubeid_f32", &vop3_v3(0x144, 0, 0, 0, 0, false), &[([one, 0, 0, 0], 0), ([none, 0, 0, 0], one)]);
}

/// One v2 op over `Fp32Caps::ALL` within `max_ulps` of raw silicon bits under every open host behaviour.
fn assert_v2_ulps(name: &str, inst: &[u32], rows: &[(u32, u32)], max_ulps: u32) {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let ordered = |b: u32| if b & 0x8000_0000 != 0 { 0x8000_0000u32.wrapping_sub(b & 0x7FFF_FFFF) } else { 0x8000_0000 + b };
    for caps in Fp32Caps::ALL {
        let compiled = CompiledAlu::compile_selected(&[], inst, caps);
        for (eval, target) in compiled.evals.iter().zip(&compiled.labels) {
            for &(x, want) in rows {
                for (host, got) in eval.eval_host([x, 0, 0, 0], base) {
                    let ulps = ordered(got).abs_diff(ordered(want));
                    assert!(
                        ulps <= max_ulps,
                        "{name} [{target} host={host}] x={x:#010x}: got {got:#010x}, silicon {want:#010x} ({ulps} ULP)"
                    );
                }
            }
        }
    }
}

/// gfx1036_isa_matrix cell 697 (`v_sub_f16`): silicon computes `a + (-b)`, so a NaN subtrahend comes out sign-flipped.
#[test]
fn gfx1036_v2_f16_sub_flips_the_sign_of_a_nan_subtrahend() {
    let dst = pack_f16(0x1234, 0xCAFE);
    let out = |h: u16| pack_f16(h, 0xCAFE);
    let rows = [
        ([0x0000, 0x7E55, 0, dst], out(0xFE55)),
        ([0x8000, 0xFE00, 0, dst], out(0x7E00)),
        ([0x7C00, 0x7C01, 0, dst], out(0xFC01)),
        ([0xBC01, 0xFEAA, 0, dst], out(0x7EAA)),
        ([0x7E00, 0xFEAA, 0, dst], out(0x7E00)),
    ];
    assert_v2_rows("v_sub_f16", &vop2_v3_v0_v1(0x33), &rows);
    let rev = [([0x7E55, 0x3C00, 0, dst], out(0xFE55)), ([0x3C00, 0x7E55, 0, dst], out(0x7E55))];
    assert_v2_rows("v_subrev_f16", &vop2_v3_v0_v1(0x34), &rev);
}

/// gfx1036_isa_matrix cells 902/903/921-923/1043-1050: a denormal result flushes before OMOD (OMOD writes the zero as +0); OMOD underflow flushes keeping its sign.
#[test]
fn gfx1036_v2_fp32_flushes_before_and_after_omod() {
    let (mn, nmn, half) = (0x0080_0000u32, 0x8080_0000u32, 0x3F00_0000u32);
    for omod in 1..=3u8 {
        assert_v2_rows("v_fma_f32", &vop3_v3(0x14B, 0, 0, 0, omod, false), &[([mn, half, nmn, 0], 0)]);
        assert_v2_rows("v_mul_legacy_f32", &vop3_v3(0x107, 0, 0, 0, omod, false), &[([mn, half, 0, 0], 0)]);
        assert_v2_rows("v_mul_legacy_f32 clamp", &vop3_v3(0x107, 0, 0, 0, omod, true), &[([mn, half, 0, 0], 0)]);
    }
    assert_v2_rows("v_mul_legacy_f32 omod=/2", &vop3_v3(0x107, 0, 0, 0, 3, false), &[([nmn, 0x3F80_0800, 0, 0], 0x8000_0000)]);
    assert_v2_rows("v_mul_f32 omod=/2", &vop3_v3(0x108, 0, 0, 0, 3, false), &[([nmn, 0x3F80_0800, 0, 0], 0x8000_0000)]);
}

/// `Exact`, `Preserve`, and `FlushToZero` flush a guest subnormal before OMOD; W23 `Unconstrained` `NvObservation` elides the pre-OMOD flush.
#[test]
fn v2_pre_omod_flush_by_contract() {
    let (mn, nmn, half) = (0x0080_0000u32, 0x8080_0000u32, 0x3F00_0000u32);
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let add_v3_v3_v2 = (0x03 << 25) | (3 << 17) | (2 << 9) | (256 + 3);
    let mul2 = vop3_v3(0x108, 0, 0, 0, 1, false);
    let legacy2 = vop3_v3(0x107, 0, 0, 0, 1, false);
    let cases: [(&str, Vec<u32>); 4] = [
        ("v_mul_f32 omod=*2", mul2.to_vec()),
        ("v_mul_legacy_f32 omod=*2", legacy2.to_vec()),
        ("v_mul_f32 omod=*2 then v_add_f32 +0", [mul2.as_slice(), &[add_v3_v3_v2]].concat()),
        ("v_mul_legacy_f32 omod=*2 then v_add_f32 +0", [legacy2.as_slice(), &[add_v3_v3_v2]].concat()),
    ];
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for guest in [GuestDenorm32::FlushBoth, GuestDenorm32::FlushOutput] {
            for caps in Fp32Caps::ALL {
                let unconst_nv = float == FloatContract::NvObservation
                    && !caps.preserve32
                    && !(caps.ftz32 && guest == GuestDenorm32::FlushBoth);
                for (name, inst) in &cases {
                    let compiled = CompiledAlu::compile_selected_with(&guest.prefix(), inst, caps, float);
                    for (eval, target) in compiled.evals.iter().zip(&compiled.labels) {
                        assert_eq!(
                            float == FloatContract::NvObservation && eval.module.denorm32 == EntryFp32Mode::Unconstrained,
                            unconst_nv,
                            "{name} {guest:?} {float:?} [{target}]: unexpected entry denorm32 {:?}",
                            eval.module.denorm32
                        );
                    }
                    for a in [mn, nmn] {
                        let want = if unconst_nv { a } else { 0 };
                        compiled.assert_host_exact([a, half, 0, 0], want, base, &format!("{name} {guest:?} {float:?}"));
                    }
                }
            }
        }
    }
}

/// `v_mul_legacy_f32` under `Exact` keeps guest zero-factor flushing (`0 * inf = +0`); under `NvObservation` bare runtime factors lower to native `FMul` (`0 * inf = NaN`).
#[test]
fn v2_legacy_mul_zero_test_follows_the_guest_input_mode() {
    let (den, nden, inf, nan, one5, two) = (0x0000_0001u32, 0x8000_0001u32, 0x7F80_0000u32, 0x7FC1_2345u32, 0x3FC0_0000u32, 0x4000_0000u32);
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let mul = vop2_v3_v0_v1(0x07);
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for guest in GuestDenorm32::ALL {
            let flush_in = guest.field() & 1 == 0;
            let rows: [([u32; 4], u32, &str); 6] = [
                ([den, inf, 0, 0], if flush_in { 0 } else { inf }, "+denorm * inf"),
                ([nden, inf, 0, 0], if flush_in { 0 } else { 0xFF80_0000 }, "-denorm * inf"),
                ([0, nan, 0, 0], 0, "0 * NaN"),
                ([nan, 0x8000_0000, 0, 0], 0, "NaN * -0"),
                ([0, inf, 0, 0], 0, "0 * inf"),
                ([one5, two, 0, 0], 0x4040_0000, "1.5 * 2"),
            ];
            for caps in Fp32Caps::ALL {
                let compiled = CompiledAlu::compile_selected_with(&guest.prefix(), &mul, caps, float);
                if float == FloatContract::NvObservation {
                    compiled.assert_host_exact([one5, two, 0, 0], 0x4040_0000, base, &format!("v_mul_legacy_f32 1.5 * 2 {guest:?} {float:?}"));
                    for (eval, label) in compiled.evals.iter().zip(&compiled.labels) {
                        for (host, got) in eval.eval_host([0, inf, 0, 0], base) {
                            assert!(f32::from_bits(got).is_nan(), "{label} host={host}: bare 0 * inf {guest:?} gave {got:#010x}");
                        }
                    }
                    continue;
                }
                for (inputs, want, what) in rows {
                    // Exact under a host-FTZ entry tests the unflushed bits for zero while the host multiply flushes them (`denorm * inf` = NaN): a pre-existing Exact gap.
                    if float == FloatContract::Exact && caps.ftz32 && what.contains("denorm") {
                        continue;
                    }
                    compiled.assert_host_exact(inputs, want, base, &format!("v_mul_legacy_f32 {what} {guest:?} {float:?}"));
                }
            }
        }
    }
}

/// gfx1036_isa_matrix cells 950/941/944: `v_mad_f32`/`v_mac_f32` flush the rounded product before the add.
#[test]
fn gfx1036_v2_mad_f32_flushes_its_product() {
    let (mn, nmn, half, nhalf) = (0x0080_0000u32, 0x8080_0000u32, 0x3F00_0000u32, 0xBF00_0000u32);
    assert_v2_rows("v_mad_f32", &vop3_v3(0x141, 0, 0, 0, 0, false), &[([mn, half, nmn, 0], nmn), ([mn, nhalf, nmn, 0], nmn)]);
    assert_v2_rows("v_mac_f32", &vop2_v3_v0_v1(0x1F), &[([mn, half, 0, nmn], nmn)]);
    assert_v2_rows("v_mac_f32 abs,neg", &vop3_v3(0x11F, 0, 1, 2, 0, false), &[([mn, half, 0, nmn], nmn)]);
}

/// gfx1036_isa_matrix cells 586/590/596 (`MODE.IEEE = 0`): a NaN input is the result of rcp/rsq/sqrt, signalling ones unquieted.
#[test]
fn gfx1036_v2_fp32_roots_pass_signalling_nans_unquieted() {
    let rows = [([0x7F80_0001, 0, 0, 0], 0x7F80_0001), ([0xFF80_0001, 0, 0, 0], 0xFF80_0001), ([0x7FC0_1234, 0, 0, 0], 0x7FC0_1234)];
    for (name, opcode) in [("v_rcp_f32", 0x1AA), ("v_rcp_iflag_f32", 0x1AB), ("v_rsq_f32", 0x1AE), ("v_sqrt_f32", 0x1B3)] {
        assert_v2_rows(name, &vop3_v3(opcode, 0, 0, 0, 0, false), &rows);
        assert_v2_rows(&format!("{name} omod=x2"), &vop3_v3(opcode, 0, 0, 0, 1, false), &rows);
    }
    assert_v2_rows("v_sqrt_f32 neg", &vop3_v3(0x1B3, 0, 0, 1, 1, false), &[([0x7F80_0001, 0, 0, 0], 0xFF80_0001)]);
}

/// gfx1036_isa_matrix cells 571/540: host log2/sin/cos miss by millions of ULP near 1.0 and at quarter turns; silicon bits stay within a few ULP.
#[test]
fn gfx1036_v2_log_sin_cos_track_silicon_on_every_host() {
    let log = [(0x3F7F_FFFF, 0xB3B8_AA3C), (0x3F80_0001, 0x3438_AA3B), (0x3F40_0000, 0xBED4_7FCC), (0x0040_0000, 0xFF80_0000)];
    assert_v2_ulps("v_log_f32", &vop3_v3(0x1A7, 0, 0, 0, 0, false), &log, 4);
    let exact = |name: &str, opcode: u32, rows: &[(u32, u32)]| {
        let rows: Vec<([u32; 4], u32)> = rows.iter().map(|&(x, r)| ([x, 0, 0, 0], r)).collect();
        assert_v2_rows(name, &vop3_v3(opcode, 0, 0, 0, 0, false), &rows);
    };
    exact("v_cos_f32", 0x1B6, &[(0x3F40_0000, 0), (0x3E80_0000, 0), (0x3F00_0000, 0xBF80_0000), (0x7F80_0000, 0xFFC0_0000), (0x8000_0000, 0x3F80_0000)]);
    exact("v_sin_f32", 0x1B5, &[(0x8000_0000, 0x8000_0000), (0xFF80_0000, 0xFFC0_0000), (0x7F80_0001, 0x7F80_0001)]);
}

/// gfx1036_isa_matrix cells 1136-1144: `v_fma_mix*` takes the first NaN operand, never the one the host propagates; a generated NaN is negative.
#[test]
fn gfx1036_v2_fma_mix_takes_the_first_nan_operand() {
    let dst = pack_f16(0x1234, 0xCAFE);
    let out = |h: u16| pack_f16(h, 0xCAFE);
    let rows = [
        ([0x7FC0_0001, 0xFFC0_5678, 0, dst], out(0x7E00)),
        ([0x7FBF_FFFF, 0xFF80_0001, 0, dst], out(0x7FFF)),
        ([0x3F80_0000, 0xFFC0_5678, 0x7FC0_0000, dst], out(0xFE02)),
        ([0, 0x7F80_0000, 0x3F80_0000, dst], out(0xFE00)),
    ];
    assert_v2_rows("v_fma_mixlo_f16", &vop3p_v3(0x21, 0, 0, 0, 0, false), &rows);
}

#[test]
fn gfx1036_v2_log_passes_input_nans_and_generates_the_negative_default_nan() {
    assert_v2_rows(
        "v_log_f32",
        &vop3_v3(0x1A7, 0, 0, 0, 0, false),
        &[([0xBF80_0000, 0, 0, 0], 0xFFC0_0000), ([0x7FC0_1234, 0, 0, 0], 0x7FC0_1234), ([0x3F80_0000, 0, 0, 0], 0)],
    );
}

/// F453: `Exact` and `Preserve` flush `v_cvt_flr_i32_f32`, `v_floor_f32` and `v_rcp_f32`; `Unconstrained` `NvObservation` elides `v_floor_f32` and `v_rcp_f32` input FTZ while keeping `cvt`.
#[test]
fn v2_input_ftz_for_floor_cvt_and_rcp_by_contract() {
    let (pden, nden, pinf, nzero) = (0x0040_0000u32, 0x8000_0001u32, 0x7F80_0000u32, 0x8000_0000u32);
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let cases = [
        ("v_cvt_flr_i32_f32(-denorm)", vop3_v3(0x18D, 0, 0, 0, 0, false), [nden, 0, 0, 0], 0),
        ("v_floor_f32(-denorm)", vop3_v3(0x1A4, 0, 0, 0, 0, false), [nden, 0, 0, 0], nzero),
        ("v_rcp_f32(+denorm)", vop3_v3(0x1AA, 0, 0, 0, 0, false), [pden, 0, 0, 0], pinf),
    ];
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for guest in [GuestDenorm32::FlushBoth, GuestDenorm32::FlushInput] {
            for caps in Fp32Caps::ALL {
                if float == FloatContract::NvObservation && caps.ftz32 {
                    continue;
                }
                let unconst_nv = float == FloatContract::NvObservation && !caps.ftz32 && !caps.preserve32;
                for (name, inst, inputs, flushed) in cases {
                    let compiled = CompiledAlu::compile_selected_with(&guest.prefix(), &inst, caps, float);
                    let want = match name {
                        _ if !unconst_nv => flushed,
                        "v_floor_f32(-denorm)" => (-1.0f32).to_bits(),
                        "v_rcp_f32(+denorm)" => 2.0f32.powi(127).to_bits(),
                        _ => flushed,
                    };
                    compiled.assert_host_exact(inputs, want, base, &format!("{name} {guest:?} {float:?}"));
                }
            }
        }
    }
}

/// F454 + cell 963: relaxed fused legacy FMA normalizes `-0` (and flushed negative subnormal addends under flush-in) only on the zero-factor arm, preserving `-0` from normal factors `(-FLT_MIN, +FLT_MIN, -0)`.
#[test]
fn v2_legacy_fused_fma_preserves_normal_factor_negative_zero() {
    let (mn, nmn, one, nzero, nden) = (0x0080_0000u32, 0x8080_0000u32, 0x3F80_0000u32, 0x8000_0000u32, 0x8000_0001u32);
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let fma = vop3_v3(0x140, 0, 0, 0, 0, false);
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for guest in GuestDenorm32::ALL {
            let flush_in = guest.field() & 1 == 0;
            for caps in Fp32Caps::ALL {
                let compiled = CompiledAlu::compile_selected_with(&guest.prefix(), &fma, caps, float);
                compiled.assert_host_exact([nmn, mn, nzero, 0], nzero, base, &format!("(-FLT_MIN)*FLT_MIN + -0 {guest:?} {float:?}"));
                compiled.assert_host_exact([0, one, nzero, 0], 0, base, &format!("0*1 + -0 {guest:?} {float:?}"));
                if flush_in && float == FloatContract::Exact {
                    compiled.assert_host_exact([0, one, nden, 0], 0, base, &format!("0*1 + -denorm {guest:?} {float:?}"));
                }
            }
        }
    }
}

/// W14 RADV ACO Exact: `v_fma_legacy_f32` must stay on the exact helper under `SignedZeroInfNanPreserve 32`
/// so all F454 `-0` rows return `+0` while `(-FLT_MIN)*FLT_MIN + -0` preserves `-0`.
#[test]
fn w14_radv_aco_legacy_fma_preserves_f454_negative_zero() {
    let (mn, nmn, one, inf, nzero, nden) = (0x0080_0000u32, 0x8080_0000u32, 0x3F80_0000u32, 0x7F80_0000u32, 0x8000_0000u32, 0x8000_0001u32);
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let fma = vop3_v3(0x140, 0, 0, 0, 0, false);
    for guest in GuestDenorm32::ALL {
        let flush_in = guest.field() & 1 == 0;
        for caps in Fp32Caps::ALL {
            let compiled = CompiledAlu::compile_radv_aco(&guest.prefix(), &fma, caps, FloatContract::Exact);
            compiled.assert_host_exact([nmn, mn, nzero, 0], nzero, base, &format!("radv (-FLT_MIN)*FLT_MIN + -0 {guest:?}"));
            compiled.assert_host_exact([nzero, one, nzero, 0], 0, base, &format!("radv (-0)*1 + -0 {guest:?}"));
            compiled.assert_host_exact([one, nzero, nzero, 0], 0, base, &format!("radv 1*(-0) + -0 {guest:?}"));
            compiled.assert_host_exact([nzero, inf, nzero, 0], 0, base, &format!("radv (-0)*inf + -0 {guest:?}"));
            compiled.assert_host_exact([0, one, nzero, 0], 0, base, &format!("radv 0*1 + -0 {guest:?}"));
            if flush_in {
                compiled.assert_host_exact([0, one, nden, 0], 0, base, &format!("radv 0*1 + -denorm {guest:?}"));
            }
        }
    }
}

/// Cell 1137: `v_fma_mixhi_f16` keeps f32 input FTZ under `NvObservation` so an f32 subnormal times a huge normal never turns into a nonzero f16 subnormal.
#[test]
fn v2_nv_observation_fma_mix_f16_keeps_f32_input_ftz() {
    let (pden, huge) = (0x007F_FFFFu32, 0x7280_0000u32);
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let mixhi = vop3p_v3(0x22, 0, 0, 0, 0, false);
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for guest in [GuestDenorm32::FlushBoth, GuestDenorm32::FlushInput] {
            for caps in Fp32Caps::ALL {
                let compiled = CompiledAlu::compile_selected_with(&guest.prefix(), &mixhi, caps, float);
                compiled.assert_host_exact([pden, huge, 0, 0], 0, base, &format!("v_fma_mixhi_f16(denorm, huge, 0) {guest:?} {float:?}"));
            }
        }
    }
}

/// The pow idiom `exp2(y * log2(x))` keeps legacy `0 * x = +0` under both contracts (`pow(0, 0)` = 1); bare runtime `v_mul_legacy_f32` lowers to native `FMul` under `NvObservation`.
#[test]
fn v2_pow_idiom_legacy_zero_factor_survives_both_contracts() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let vop1 = |opcode: u32, src: u32| 0x7E00_0000 | (3 << 17) | (opcode << 9) | src;
    let log_v1 = vop1(0x27, 256 + 1);
    let mul_v0_v3 = |opcode: u32| (opcode << 25) | (3 << 17) | (3 << 9) | 256;
    let exp_v3 = vop1(0x25, 256 + 3);
    let pow = [log_v1, mul_v0_v3(0x07), exp_v3];
    let plain = vop2_v3_v0_v1(0x07);
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for caps in Fp32Caps::ALL {
            let compiled = CompiledAlu::compile_selected_with(&[], &pow, caps, float);
            compiled.assert_host_exact([0, 0, 0, 0], 0x3F80_0000, base, &format!("exp2(v_mul_legacy_f32(0, log2(0))) {float:?}"));
            compiled.assert_host_exact([0x4000_0000, 0x4100_0000, 0, 0], 0x4280_0000, base, &format!("pow(8, 2) {float:?}"));
            let bare = CompiledAlu::compile_selected_with(&[], &plain, caps, float);
            if float == FloatContract::Exact {
                bare.assert_host_exact([0, 0x7F80_0000, 0, 0], 0, base, "bare legacy mul 0 * inf Exact");
            } else {
                for (eval, label) in bare.evals.iter().zip(&bare.labels) {
                    for (host, got) in eval.eval_host([0, 0x7F80_0000, 0, 0], base) {
                        assert!(f32::from_bits(got).is_nan(), "{label} host={host}: bare 0 * inf NvObservation gave {got:#010x}");
                    }
                }
            }
            bare.assert_host_exact([0x8080_0000, 0x0080_0000, 0, 0], 0x8000_0000, base, &format!("bare legacy mul (-FLT_MIN) * FLT_MIN {float:?}"));
        }
    }
}

/// `v_dot2_f32_f16`: `Exact` rounds once (`65504*65504 + 0.5 - 65504*65504 = 0.5`); `NvObservation` uses two chained native f32 FMAs (`0.0`).
#[test]
fn v2_dot2_single_rounded_exact_double_rounded_nv() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let dot2 = vop3p_v3(0x13, 0, 0b011, 0, 0, false);
    let (a, b, acc) = (pack_f16(0x7BFF, 0x7BFF), pack_f16(0x7BFF, 0xFBFF), 0x3F00_0000u32);
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        let want = if float == FloatContract::Exact { 0x3F00_0000 } else { 0x0000_0000 };
        for caps in Fp32Caps::ALL {
            let compiled = CompiledAlu::compile_selected_with(&[], &dot2, caps, float);
            compiled.assert_host_exact([a, b, acc, 0], want, base, &format!("v_dot2_f32_f16 cancellation {float:?}"));
        }
    }
}

/// `v_fma_mixlo_f16(65520, 1, -2^-10)`: `Exact` rounds once to f16 `65504`; `NvObservation` Option A (D3) is an f32 FMA rounded again to f16, tying up to `+inf`.
#[test]
fn v2_fma_mix_f16_overflow_boundary_single_rounded_exact_double_rounded_nv() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let dst = pack_f16(0x1234, 0xCAFE);
    let mixlo = vop3p_v3(0x21, 0, 0, 0, 0, false);
    let inputs = [0x477F_F000, 0x3F80_0000, 0xBA80_0000, dst];
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        let want = if float == FloatContract::Exact { pack_f16(0x7BFF, 0xCAFE) } else { pack_f16(0x7C00, 0xCAFE) };
        for guest in GuestDenorm32::ALL {
            for caps in Fp32Caps::ALL {
                let compiled = CompiledAlu::compile_selected_with(&guest.prefix(), &mixlo, caps, float);
                compiled.assert_host_exact(inputs, want, base, &format!("v_fma_mixlo_f16 65504 boundary {guest:?} {float:?}"));
            }
        }
    }
}

/// Every evaluated host result of `inst` within `tol` of `want` (radians-free turn semantics: `sin(2 pi x)`).
fn assert_v2_close(name: &str, inst: &[u32], float: FloatContract, rows: &[(f32, f32)], tol: f32) {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    for caps in Fp32Caps::ALL {
        let compiled = CompiledAlu::compile_selected_with(&[], inst, caps, float);
        for (eval, target) in compiled.evals.iter().zip(&compiled.labels) {
            for &(x, want) in rows {
                for (host, got) in eval.eval_host([x.to_bits(), 0, 0, 0], base) {
                    let got = f32::from_bits(got);
                    assert!((got - want).abs() <= tol, "{name} [{target} host={host}] x={x}: got {got}, want {want}");
                }
            }
        }
    }
}

/// RDNA2 `v_sin_f32`/`v_cos_f32` take turns: `sin(2 pi x)`. `NvObservation` reduces `x - roundEven(x)` before native `Sin`/`Cos`.
#[test]
fn v2_sin_cos_keep_turn_semantics_on_quadrant_turns() {
    let turns = [0.0f32, 0.25, 0.5, 0.75, 1.0, -0.25, 1000.25];
    let sin: Vec<(f32, f32)> = turns.iter().map(|&t| (t, [0.0, 1.0, 0.0, -1.0, 0.0, -1.0, 1.0][turns.iter().position(|&u| u == t).unwrap()])).collect();
    let cos: Vec<(f32, f32)> = turns.iter().map(|&t| (t, [1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0][turns.iter().position(|&u| u == t).unwrap()])).collect();
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        let tol = if float == FloatContract::Exact { 0.0 } else { 2e-6 };
        assert_v2_close("v_sin_f32", &vop3_v3(0x1B5, 0, 0, 0, 0, false), float, &sin, tol);
        assert_v2_close("v_cos_f32", &vop3_v3(0x1B6, 0, 0, 0, 0, false), float, &cos, tol);
    }
}

/// `v_cube{id,sc,tc,ma}_f32` on all six faces: `NvObservation`'s native f32 lowering gives `Exact`'s bits, face ids `+X=0 .. -Z=5`.
#[test]
fn v2_cube_ops_agree_on_all_six_faces_under_both_contracts() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let (two, half, nq) = (2.0f32, 0.5f32, -0.25f32);
    let faces: [([f32; 3], f32); 6] = [
        ([two, half, nq], 0.0),
        ([-two, half, nq], 1.0),
        ([half, two, nq], 2.0),
        ([half, -two, nq], 3.0),
        ([half, nq, two], 4.0),
        ([half, nq, -two], 5.0),
    ];
    let caps = Fp32Caps::ALL[0];
    for opcode in [0x144u32, 0x145, 0x146, 0x147] {
        let inst = vop3_v3(opcode, 0, 0, 0, 0, false);
        let exact = CompiledAlu::compile_selected_with(&[], &inst, caps, FloatContract::Exact);
        let nv = CompiledAlu::compile_selected_with(&[], &inst, caps, FloatContract::NvObservation);
        for (v, id) in faces {
            let inputs = [v[0].to_bits(), v[1].to_bits(), v[2].to_bits(), 0];
            let want = exact.evals[0].eval_host(inputs, base)[0].1;
            if opcode == 0x144 {
                assert_eq!(want, id.to_bits(), "Exact v_cubeid_f32 {v:?}");
            }
            nv.assert_host_exact(inputs, want, base, &format!("v_cube {opcode:#x} {v:?}"));
        }
    }
}

/// F525: `v_med3_f32` with one NaN operand is the least of the other two under both contracts, with register and with literal bounds.
#[test]
fn v2_med3_nan_operand_takes_the_least_of_the_others_under_both_contracts() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let (nan, two, five) = (0x7FC0_0000u32, 2.0f32.to_bits(), 5.0f32.to_bits());
    let med3 = vop3_v3(0x157, 0, 0, 0, 0, false);
    let clamp = vop3_srcs(0x157, [256, 128, 242]);
    let caps = Fp32Caps::ALL[0];
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        let c = CompiledAlu::compile_selected_with(&[], &med3, caps, float);
        for inputs in [[nan, five, two, 0], [five, nan, two, 0], [five, two, nan, 0]] {
            c.assert_host_exact(inputs, two, base, &format!("v_med3_f32 {inputs:x?} {float:?}"));
        }
        let k = CompiledAlu::compile_selected_with(&[], &clamp, caps, float);
        for (x, want) in [(nan, 0), (two, 1.0f32.to_bits()), (0.5f32.to_bits(), 0.5f32.to_bits())] {
            k.assert_host_exact([x, 0, 0, 0], want, base, &format!("v_med3_f32(v0, 0, 1.0) {x:#x} {float:?}"));
        }
    }
}

fn oracle_class32(bits: u32, mask: u32) -> bool {
    let sign = (bits >> 31) != 0;
    let exp = (bits >> 23) & 0xff;
    let frac = bits & 0x7f_ffff;
    let bit = if exp == 0xff && frac != 0 {
        if (frac & 0x40_0000) != 0 { 1 } else { 0 }
    } else if exp == 0xff {
        if sign { 2 } else { 9 }
    } else if exp == 0 && frac == 0 {
        if sign { 5 } else { 6 }
    } else if exp == 0 {
        if sign { 4 } else { 7 }
    } else if sign {
        3
    } else {
        8
    };
    (mask & (1u32 << bit)) != 0
}

fn oracle_perm_b32(src0: u32, src1: u32, sel: u32) -> u32 {
    let mut out = 0u32;
    for i in 0..4u32 {
        let s = (sel >> (8 * i)) & 0xff;
        let byte = match s {
            0..=3 => (src1 >> (8 * s)) & 0xff,
            4..=7 => (src0 >> (8 * (s - 4))) & 0xff,
            8 => if (src1 >> 15) & 1 != 0 { 0xff } else { 0x00 },
            9 => if (src1 >> 31) & 1 != 0 { 0xff } else { 0x00 },
            10 => if (src0 >> 15) & 1 != 0 { 0xff } else { 0x00 },
            11 => if (src0 >> 31) & 1 != 0 { 0xff } else { 0x00 },
            12 => 0x00,
            _ => 0xff,
        };
        out |= byte << (8 * i);
    }
    out
}

/// Bit-exact constant-mask `v_cmp_class_f32` specialization under both `Exact` and `NvObservation`, including ±0, ±denorm, ±normal, ±Inf, sNaN and qNaN.
#[test]
fn v2_class32_const_mask_bit_exact_under_both_contracts() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let samples: &[u32] = &[
        0x0000_0000, 0x8000_0000,
        0x0000_0001, 0x007f_ffff, 0x8000_0001, 0x807f_ffff,
        0x0080_0000, 0x3f80_0000, 0x7f7f_ffff, 0x8080_0000, 0xbf80_0000, 0xff7f_ffff,
        0x7f80_0000, 0xff80_0000,
        0x7f80_0001, 0x7fbf_ffff, 0xff80_0001, 0xffbf_ffff,
        0x7fc0_0000, 0x7fff_ffff, 0xffc0_0000, 0xffff_ffff,
    ];
    let masks: &[u32] = &[
        0x204, 0x003, 0x060, 0x207,
        0x1f8, 0x001, 0x002, 0x004,
        0x200, 0x020, 0x040, 0x3fc,
        0x1fb, 0x39f, 0x0f0, 0x090,
        0x108, 0x000, 0x3ff, 0x010,
    ];
    let cndmask = vop3_srcs(0x101, [128, 129, 106]);
    let prefix = GuestDenorm32::FlushBoth.prefix();
    let dxbc = minimal_osg1_dxbc();
    let compile = |inst: &[u32], float: FloatContract| -> Vec<(String, SpvCsEval)> {
        let words = build_f16_words_with_dst(&prefix, inst);
        let mut out = Vec::new();
        for (guest64, host) in [(false, Width::W32), (true, Width::W32), (true, Width::W64)] {
            let nat = alu_test_cs(&words, guest64);
            let label = format!("v2 class32 guest64={guest64} host={host:?} {float:?}");
            let opts = SpirvOptions {
                compiler: CompilerProvenance::V2,
                host_wave: Some(host),
                disable_opt: false,
                maximal_reconvergence: true,
                quad_control: true,
                pair_lanes: true,
                float_contract: float,
                ..alu_options()
            };
            let sel = vesuvite_shader::translate_raw_selected(&dxbc, &nat, &opts).unwrap_or_else(|e| panic!("{label}: {e}"));
            let spirv = planned_words(sel.translated.shader);
            validate_spirv(&spirv).unwrap_or_else(|e| panic!("{label}: {e}"));
            run_spirv_val(&spirv);
            let eval = SpvCsEval::try_parse(&spirv)
                .unwrap_or_else(|e| panic!("{label}: {e}"))
                .with_float_contract(float);
            out.push((label, eval));
        }
        out
    };
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for &mask in masks {
            let class_inst = [
                (0x35 << 26) | (0x088 << 16) | 106,
                (255 << 9) | 256,
                mask,
                cndmask[0],
                cndmask[1],
            ];
            for (lbl, eval) in compile(&class_inst, float) {
                for &x in samples {
                    let want = u32::from(oracle_class32(x, mask));
                    for (host, got) in eval.eval_host([x, 0, 0, 0], base) {
                        assert_eq!(got, want, "{lbl} host={host} mask={mask:#x} x={x:#010x}");
                    }
                }
            }
        }
        let class_neg = [
            (0x35 << 26) | (0x088 << 16) | 106,
            (1 << 29) | (255 << 9) | 256,
            0x200,
            cndmask[0],
            cndmask[1],
        ];
        for (lbl, eval) in compile(&class_neg, float) {
            for &x in samples {
                let want = u32::from(oracle_class32(x ^ 0x8000_0000, 0x200));
                for (host, got) in eval.eval_host([x, 0, 0, 0], base) {
                    assert_eq!(got, want, "{lbl} host={host} neg mask=0x200 x={x:#010x}");
                }
            }
        }
    }
}

/// Bit-exact constant-selector `v_perm_b32` specialization across all selector byte classes (0..=15 and >15) under both contracts.
#[test]
fn v2_perm_b32_const_selector_bit_exact_under_both_contracts() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let selectors: &[u32] = &[
        0x0302_0100, 0x0706_0504, 0x0b0a_0908, 0x0f0e_0d0c,
        0x0504_0100, 0x0001_0203, 0x0808_0100, 0x0c0c_0302,
        0x0c0c_0c0c, 0x0d0d_0d0d, 0xff10_0c04, 0x090b_0a08,
        0x0703_0602, 0x0201_0004,
    ];
    let pairs: &[(u32, u32)] = &[
        (0x8172_9364, 0x7a8b_6c9d),
        (0x7182_6394, 0x8a7b_9c6d),
        (0x8102_7304, 0x7a0b_8c0d),
        (0x7102_8304, 0x8a0b_7c0d),
        (0x0000_0000, 0xffff_ffff),
    ];
    let caps = Fp32Caps::ALL[0];
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for &sel in selectors {
            let inst = [vop3_srcs(0x344, [256, 257, 255]).as_slice(), &[sel]].concat();
            let compiled = CompiledAlu::compile_selected_with(&[], &inst, caps, float);
            for &(a, b) in pairs {
                let want = oracle_perm_b32(a, b, sel);
                compiled.assert_host_exact([a, b, 0, 0], want, base, &format!("v_perm_b32 sel={sel:#010x} {float:?}"));
            }
        }
        let dyn_inst = vop3_srcs(0x344, [256, 257, 258]);
        let dyn_compiled = CompiledAlu::compile_selected_with(&[], &dyn_inst, caps, float);
        for &sel in &[0x0302_0100u32, 0x0b0a_0908, 0x0f0e_0d0c, 0xff10_0c04] {
            for &(a, b) in pairs {
                let want = oracle_perm_b32(a, b, sel);
                dyn_compiled.assert_host_exact([a, b, sel, 0], want, base, &format!("v_perm_b32 dyn sel={sel:#010x} {float:?}"));
            }
        }
    }
}

/// `exp2(-2 * log2(x))` gives `x^-2`, and a second consumer of the legacy product sees `+0`, not `-0`, for `x = 1`.
#[test]
fn v2_pow_legacy_const_factor_values_with_one_and_two_consumers() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let vop1 = |dst: u32, opcode: u32, src: u32| 0x7E00_0000 | (dst << 17) | (opcode << 9) | src;
    let neg_two = (-2.0f32).to_bits();
    let exclusive = [
        vop1(3, 0x27, 256 + 1),
        (0x07 << 25) | (3 << 17) | (3 << 9) | 255,
        neg_two,
        vop1(3, 0x25, 256 + 3),
    ];
    let multi = [
        vop1(1, 0x27, 256 + 1),
        (0x07 << 25) | (2 << 17) | (1 << 9) | 255,
        neg_two,
        vop1(3, 0x25, 256 + 2),
        (0x1b << 25) | (2 << 17) | (2 << 9) | 255,
        0x8000_0000,
        (0x1c << 25) | (3 << 17) | (3 << 9) | (256 + 2),
    ];
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for caps in Fp32Caps::ALL {
            let ex = CompiledAlu::compile_selected_with(&[], &exclusive, caps, float);
            ex.assert_host_exact([0, 0x3F80_0000, 0, 0], 0x3F80_0000, base, &format!("exclusive pow(1.0, -2.0) {float:?}"));
            ex.assert_host_exact([0, 0x4000_0000, 0, 0], 0x3E80_0000, base, &format!("exclusive pow(2.0, -2.0) {float:?}"));
            ex.assert_host_exact([0, 0x0000_0000, 0, 0], 0x7F80_0000, base, &format!("exclusive pow(0.0, -2.0) {float:?}"));
            let mc = CompiledAlu::compile_selected_with(&[], &multi, caps, float);
            mc.assert_host_exact([0, 0x3F80_0000, 0, 0], 0x3F80_0000, base, &format!("multi-consumer keeps +0.0 sign {float:?}"));
            mc.assert_host_exact([0, 0x4000_0000, 0, 0], 0xBE80_0000, base, &format!("multi-consumer keeps negative sign for -2.0 * log2(2.0) {float:?}"));
        }
    }
}

/// The `OpTypeFloat` id of `width` bits and, for 16, its `%v2half` vector.
fn float_type_ids(words: &[u32], width: u32) -> (Option<u32>, Option<u32>) {
    let t = spv_operands(words, op::TYPE_FLOAT).find(|o| o.len() >= 2 && o[1] == width).map(|o| o[0]);
    let v2 = t.and_then(|t| spv_operands(words, op::TYPE_VECTOR).find(|o| o.len() >= 3 && o[1] == t && o[2] == 2).map(|o| o[0]));
    (t, v2)
}

/// Whether `words` has an `opc` (or `GLSL.std.450` `glsl` for `OpExtInst`) whose result type is `ty`.
fn has_typed(words: &[u32], opc: u16, glsl: Option<u32>, ty: u32) -> bool {
    spv_operands(words, opc).any(|o| o.first() == Some(&ty) && glsl.is_none_or(|g| o.get(3) == Some(&g)))
}

fn oracle_class16(bits: u16, mask: u32) -> bool {
    let sign = bits & 0x8000 != 0;
    let (exp, frac) = ((bits >> 10) & 0x1F, bits & 0x3FF);
    let bit = if exp == 0x1F && frac != 0 {
        if frac & 0x200 != 0 { 1 } else { 0 }
    } else if exp == 0x1F {
        if sign { 2 } else { 9 }
    } else if exp == 0 && frac == 0 {
        if sign { 5 } else { 6 }
    } else if exp == 0 {
        if sign { 4 } else { 7 }
    } else if sign {
        3
    } else {
        8
    };
    mask & (1 << bit) != 0
}

/// W14: under `NvObservation` with `native_half`, f16 ALU is bare `Float(16)` SPIR-V and `v_pk_*_f16` is `%v2half` vector ALU with no helper call; both contracts keep exact RNE bits on NaN- and tie-free rows.
#[test]
fn v2_nv_observation_native_fp16_and_packed_v2half() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let dst = pack_f16(0x1234, 0xCAFE);
    let out = |h: u16| pack_f16(h, 0xCAFE);
    let row = |a: u32, b: u32, c: u32, want: u32| ([a, b, c, dst], want);
    let pk = |opcode: u32, hi: u8| vop3p_v3(opcode, 0, hi, 0, 0, false).to_vec();
    // (name, inst, rows, NV result op, GLSL op, packed)
    let cases: Vec<(&str, Vec<u32>, Vec<([u32; 4], u32)>, u16, Option<u32>, bool)> = vec![
        (
            "v_add_f16",
            vop2_v3_v0_v1(0x32).to_vec(),
            vec![
                row(0x3C00, 0x4000, 0, out(0x4200)),
                row(0x3800, 0xB400, 0, out(0x3400)),
                row(0x6800, 0x3C00, 0, out(0x6800)),
                row(0x6800, 0x4200, 0, out(0x6802)),
            ],
            op::F_ADD,
            None,
            false,
        ),
        (
            "v_mul_f16",
            vop2_v3_v0_v1(0x35).to_vec(),
            vec![row(0x3E00, 0x4000, 0, out(0x4200)), row(0x3C01, 0x3C01, 0, out(0x3C02)), row(0xC200, 0x3800, 0, out(0xBE00))],
            op::F_MUL,
            None,
            false,
        ),
        (
            "v_fma_f16",
            v_fma_f16_v3_v0_v1_v2().to_vec(),
            vec![row(0x4000, 0x4200, 0x3C00, out(0x4700)), row(0x3800, 0xC400, 0x3400, out(0xBF00))],
            op::EXT_INST,
            Some(glsl_op::FMA),
            false,
        ),
        (
            "v_min_f16",
            vop2_v3_v0_v1(0x3A).to_vec(),
            vec![row(0x3C00, 0xC000, 0, out(0xC000)), row(0x3800, 0x3400, 0, out(0x3400))],
            op::EXT_INST,
            Some(glsl_op::N_MIN),
            false,
        ),
        (
            "v_max_f16",
            vop2_v3_v0_v1(0x39).to_vec(),
            vec![row(0x3C00, 0xC000, 0, out(0x3C00)), row(0x3800, 0x3400, 0, out(0x3800))],
            op::EXT_INST,
            Some(glsl_op::N_MAX),
            false,
        ),
        (
            "v_pk_add_f16",
            pk(0x0F, 0b011),
            vec![row(pack_f16(0x3C00, 0x3800), pack_f16(0x4000, 0xB400), 0, pack_f16(0x4200, 0x3400))],
            op::F_ADD,
            None,
            true,
        ),
        (
            "v_pk_mul_f16",
            pk(0x10, 0b011),
            vec![row(pack_f16(0x3E00, 0xC200), pack_f16(0x4000, 0x3800), 0, pack_f16(0x4200, 0xBE00))],
            op::F_MUL,
            None,
            true,
        ),
        (
            "v_pk_fma_f16",
            pk(0x0E, 0b111),
            vec![row(pack_f16(0x4000, 0x3800), pack_f16(0x4200, 0xC400), pack_f16(0x3C00, 0x3400), pack_f16(0x4700, 0xBF00))],
            op::EXT_INST,
            Some(glsl_op::FMA),
            true,
        ),
        (
            "v_pk_min_f16",
            pk(0x11, 0b011),
            vec![row(pack_f16(0x3C00, 0x3800), pack_f16(0xC000, 0x3400), 0, pack_f16(0xC000, 0x3400))],
            op::EXT_INST,
            Some(glsl_op::N_MIN),
            true,
        ),
        (
            "v_pk_max_f16",
            pk(0x12, 0b011),
            vec![row(pack_f16(0x3C00, 0x3800), pack_f16(0xC000, 0x3400), 0, pack_f16(0x3C00, 0x3800))],
            op::EXT_INST,
            Some(glsl_op::N_MAX),
            true,
        ),
    ];
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for caps in Fp32Caps::ALL {
            for (name, inst, rows, nv_op, glsl, packed) in &cases {
                let compiled = CompiledAlu::compile_half(&[], inst, caps, float);
                for &(inputs, want) in rows {
                    compiled.assert_host_exact(inputs, want, base, &format!("{name} native_half {float:?}"));
                }
                if float != FloatContract::NvObservation {
                    continue;
                }
                for (w, label) in compiled.spirv.iter().zip(&compiled.labels) {
                    let (half, v2half) = float_type_ids(w, 16);
                    let half = half.unwrap_or_else(|| panic!("{label}: {name} declares no Float(16)"));
                    let ty = if *packed { v2half.unwrap_or_else(|| panic!("{label}: {name} declares no %v2half")) } else { half };
                    assert!(has_typed(w, *nv_op, *glsl, ty), "{label}: {name} emits op {nv_op} {glsl:?} on {}", if *packed { "%v2half" } else { "Float(16)" });
                }
            }
        }
    }
    let samples: [u16; 13] = [0x0000, 0x8000, 0x0001, 0x83FF, 0x3C00, 0xBC00, 0x7BFF, 0x7C00, 0xFC00, 0x7C01, 0x7DFF, 0x7E00, 0xFFFF];
    let cndmask = vop3_srcs(0x101, [128, 129, 106]);
    let dxbc = minimal_osg1_dxbc();
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for mask in [0x000u32, 0x001, 0x002, 0x003, 0x060, 0x090, 0x108, 0x204, 0x3FF] {
            let class = [(0x35 << 26) | (0x08F << 16) | 106, (255 << 9) | 256, mask, cndmask[0], cndmask[1]];
            let words = build_f16_words_with_dst(&[], &class);
            // A vcc write is a subgroup collective: compile with the convergence caps the class32 test uses.
            for (guest64, host) in [(false, Width::W32), (true, Width::W32), (true, Width::W64)] {
                let label = format!("v_cmp_class_f16 mask={mask:#x} guest64={guest64} host={host:?} native_half {float:?}");
                let opts = SpirvOptions {
                    compiler: CompilerProvenance::V2,
                    host_wave: Some(host),
                    maximal_reconvergence: true,
                    quad_control: true,
                    pair_lanes: true,
                    native_half: true,
                    float_contract: float,
                    ..alu_options()
                };
                let sel = vesuvite_shader::translate_raw_selected(&dxbc, &alu_test_cs(&words, guest64), &opts).unwrap_or_else(|e| panic!("{label}: {e}"));
                let spirv = planned_words(sel.translated.shader);
                validate_spirv(&spirv).unwrap_or_else(|e| panic!("{label}: {e}"));
                run_spirv_val(&spirv);
                let eval = SpvCsEval::try_parse(&spirv)
                    .unwrap_or_else(|e| panic!("{label}: {e}"))
                    .with_float_contract(float);
                for &x in &samples {
                    let want = u32::from(oracle_class16(x, mask));
                    for (host_cfg, got) in eval.eval_host([u32::from(x), 0, 0, 0], base) {
                        assert_eq!(got, want, "{label} host={host_cfg} x={x:#06x}");
                    }
                }
            }
        }
    }
}

/// W23 `NvObservation` `lmul_zero` waiver: keeps sign-only Lever 4a (`-2.0 * v0`) and Inf-producing legacy guards (`rcp`/`rsq`/`log2`), while lowering bare finite-domain legacy Mul/Fma to native `FMul`/`GLSL.Fma` and keeping `Exact` bit-exact.
#[test]
fn v2_nv_observation_legacy_mul_lever_4a_4b_and_fma_safety() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let (exact, nv) = (FloatContract::Exact, FloatContract::NvObservation);
    let (pinf, ninf, nan, nzero, mn, nmn) = (0x7F80_0000u32, 0xFF80_0000u32, 0x7FC1_2345u32, 0x8000_0000u32, 0x0080_0000u32, 0x8080_0000u32);
    let (half, one5, two, three, five, six, eight) = (0x3F00_0000u32, 0x3FC0_0000u32, 0x4000_0000u32, 0x4040_0000u32, 0x40A0_0000u32, 0x40C0_0000u32, 0x4100_0000u32);
    let neg_two_times_v0 = |opcode: u32| vec![(opcode << 25) | (3 << 17) | 255, (-2.0f32).to_bits()];
    let assert_nan = |c: &CompiledAlu, inputs: [u32; 4], what: &str| {
        for (eval, label) in c.evals.iter().zip(&c.labels) {
            for (host, got) in eval.eval_host(inputs, base) {
                assert!(f32::from_bits(got).is_nan(), "{label} host={host}: {what} gave {got:#010x}");
            }
        }
    };
    let vop1 = |dst: u32, opcode: u32, src: u32| 0x7E00_0000 | (dst << 17) | (opcode << 9) | (256 + src);
    let max_zero = |dst: u32, src: u32| (0x10 << 25) | (dst << 17) | (src << 9) | 128;
    let mul_legacy = |dst: u32, s0: u32, s1: u32| (0x07 << 25) | (dst << 17) | (s1 << 9) | (256 + s0);
    let exp_v3 = vop1(3, 0x25, 3);
    let bare_lever_4b = [max_zero(3, 0), max_zero(2, 1), mul_legacy(3, 3, 2), exp_v3];
    let rcp_lever_4b = [max_zero(3, 0), max_zero(2, 1), vop1(2, 0x2A, 2), mul_legacy(3, 3, 2), exp_v3];
    let pow_idiom = [vop1(2, 0x27, 1), mul_legacy(3, 0, 2), exp_v3];
    let mul_rcp = [vop1(2, 0x2A, 1), mul_legacy(3, 0, 2)];
    let mul_rsq = [vop1(2, 0x2E, 1), mul_legacy(3, 0, 2)];
    let fma_rcp = [vop1(4, 0x2A, 1), vop3_srcs(0x140, [256, 260, 258])[0], vop3_srcs(0x140, [256, 260, 258])[1]];
    for caps in Fp32Caps::ALL {
        let lever_4a = CompiledAlu::compile_selected_with(&[], &neg_two_times_v0(0x07), caps, nv);
        for (x, want) in [(0, 0), (nzero, 0), (one5, 0xC040_0000), (ninf, pinf), (pinf, ninf)] {
            lever_4a.assert_host_exact([x, 0, 0, 0], want, base, &format!("4a v_mul_legacy_f32(-2.0, {x:#010x})"));
        }
        assert_nan(&lever_4a, [nan, 0, 0, 0], "4a -2.0 * NaN");

        let bare = CompiledAlu::compile_selected_with(&[], &vop2_v3_v0_v1(0x07), caps, nv);
        assert_nan(&bare, [0, pinf, 0, 0], "bare v_mul_legacy_f32 0 * inf NvObservation");
        for (a, b, want, what) in [
            (nzero, three, nzero, "-0 * 3"),
            (nmn, mn, nzero, "(-FLT_MIN) * FLT_MIN"),
            (two, three, six, "2 * 3"),
            (ninf, two, ninf, "-inf * 2"),
            (one5, two, three, "1.5 * 2"),
        ] {
            bare.assert_host_exact([a, b, 0, 0], want, base, &format!("bare v_mul_legacy_f32 {what} NvObservation"));
        }
        let bare_exact = CompiledAlu::compile_selected_with(&[], &vop2_v3_v0_v1(0x07), caps, exact);
        bare_exact.assert_host_exact([0, pinf, 0, 0], 0, base, "bare v_mul_legacy_f32 0 * inf Exact");
        bare_exact.assert_host_exact([nzero, three, 0, 0], 0, base, "bare v_mul_legacy_f32 -0 * 3 Exact");

        let lever_4b = CompiledAlu::compile_selected_with(&[], &bare_lever_4b, caps, nv);
        assert_nan(&lever_4b, [0, pinf, 0, 0], "bare max0 4b (0, inf) NvObservation");
        for (a, b, want) in [(nzero, three, 1.0f32), (one5, two, 8.0)] {
            lever_4b.assert_host_exact([a, b, 0, 0], want.to_bits(), base, "4b exp2 of bare max0 legacy product");
        }

        for float in [exact, nv] {
            let rcp_4b = CompiledAlu::compile_selected_with(&[], &rcp_lever_4b, caps, float);
            for (a, b, want) in [(0, 0, 1.0f32), (nzero, 0, 1.0), (one5, half, 8.0)] {
                rcp_4b.assert_host_exact([a, b, 0, 0], want.to_bits(), base, &format!("exp2(max*rcp(max)) {float:?}"));
            }
            let pow_c = CompiledAlu::compile_selected_with(&[], &pow_idiom, caps, float);
            pow_c.assert_host_exact([0, 0, 0, 0], 1.0f32.to_bits(), base, &format!("pow(0, 0) {float:?}"));
            pow_c.assert_host_exact([two, eight, 0, 0], 64.0f32.to_bits(), base, &format!("pow(8, 2) {float:?}"));
            let rcp_c = CompiledAlu::compile_selected_with(&[], &mul_rcp, caps, float);
            rcp_c.assert_host_exact([0, 0, 0, 0], 0, base, &format!("0 * rcp(0) {float:?}"));
            let rsq_c = CompiledAlu::compile_selected_with(&[], &mul_rsq, caps, float);
            rsq_c.assert_host_exact([0, 0, 0, 0], 0, base, &format!("0 * rsq(0) {float:?}"));
            let fma_rcp_c = CompiledAlu::compile_selected_with(&[], &fma_rcp, caps, float);
            fma_rcp_c.assert_host_exact([0, 0, five, 0], five, base, &format!("0 * rcp(0) + 5 {float:?}"));
            if !(float == exact && caps.ftz32 && !caps.preserve32) {
                fma_rcp_c.assert_host_exact([1, 0, five, 0], five, base, &format!("subnormal * rcp(0) + 5 {float:?}"));
            }
            assert_nan(&fma_rcp_c, [two, nan, five, 0], &format!("2 * rcp(NaN) + 5 {float:?}"));
        }

        let fma = CompiledAlu::compile_selected_with(&[], &vop3_v3(0x140, 0, 0, 0, 0, false), caps, nv);
        assert_nan(&fma, [0, pinf, five, 0], "bare v_fma_legacy_f32 0 * inf + 5 NvObservation");
        assert_nan(&fma, [0, nan, five, 0], "bare v_fma_legacy_f32 0 * nan + 5 NvObservation");
        for (inputs, want, what) in [
            ([nmn, mn, nzero, 0], nzero, "(-FLT_MIN) * FLT_MIN + -0"),
            ([two, three, 0, 0], six, "2 * 3 + 0"),
        ] {
            fma.assert_host_exact(inputs, want, base, &format!("bare v_fma_legacy_f32 {what} NvObservation"));
        }
        let fma_exact = CompiledAlu::compile_selected_with(&[], &vop3_v3(0x140, 0, 0, 0, 0, false), caps, exact);
        fma_exact.assert_host_exact([0, pinf, five, 0], five, base, "bare v_fma_legacy_f32 0 * inf + 5 Exact");
    }
}

/// W14 D3 Option A: under `NvObservation` with `native_half`, `v_fma_mix{lo,hi}_f16` is an inline f32 `GLSL.Fma` narrowed by `OpFConvert` to `Float(16)`; f32 input FTZ survives.
#[test]
fn v2_nv_observation_fma_mix_f16_option_a_native_half() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let dst = pack_f16(0x1234, 0xCAFE);
    let (mixlo, mixhi) = (vop3p_v3(0x21, 0, 0, 0, 0, false), vop3p_v3(0x22, 0, 0, 0, 0, false));
    let f = |x: f32| x.to_bits();
    let boundary = [0x477F_F000, 0x3F80_0000, 0xBA80_0000, dst];
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for caps in Fp32Caps::ALL {
            let lo = CompiledAlu::compile_half(&[], &mixlo, caps, float);
            let hi = CompiledAlu::compile_half(&[], &mixhi, caps, float);
            for (inputs, h) in [([f(1.5), f(2.0), f(0.25), dst], 0x4280u16), ([f(-1.0), f(0.5), 0, dst], 0xB800)] {
                lo.assert_host_exact(inputs, pack_f16(h, 0xCAFE), base, &format!("v_fma_mixlo_f16 native_half {float:?}"));
                hi.assert_host_exact(inputs, pack_f16(0x1234, h), base, &format!("v_fma_mixhi_f16 native_half {float:?}"));
            }
            let edge = if float == FloatContract::Exact { 0x7BFF } else { 0x7C00 };
            lo.assert_host_exact(boundary, pack_f16(edge, 0xCAFE), base, &format!("v_fma_mixlo_f16 65504 boundary native_half {float:?}"));
            if float != FloatContract::NvObservation {
                continue;
            }
            for mix in [&lo, &hi] {
                for (w, label) in mix.spirv.iter().zip(&mix.labels) {
                    let f32_ty = float_type_ids(w, 32).0.expect("Float(32)");
                    let half = float_type_ids(w, 16).0.unwrap_or_else(|| panic!("{label}: no Float(16)"));
                    assert!(has_typed(w, op::EXT_INST, Some(glsl_op::FMA), f32_ty), "{label}: an f32 GLSL.Fma");
                    assert!(has_typed(w, op::F_CONVERT, None, half), "{label}: narrowed by OpFConvert to Float(16)");
                }
            }
        }
        for guest in [GuestDenorm32::FlushBoth, GuestDenorm32::FlushInput] {
            for caps in Fp32Caps::ALL {
                let hi = CompiledAlu::compile_half(&guest.prefix(), &mixhi, caps, float);
                hi.assert_host_exact([0x007F_FFFF, 0x7280_0000, 0, 0], 0, base, &format!("v_fma_mixhi_f16(denorm, huge, 0) native_half {guest:?} {float:?}"));
            }
        }
    }
}

/// `v_cvt_f32_f64`, `v_cvt_pknorm_{i,u}16_f32` and `v_cvt_pk_u8_f32` give the console's values under both contracts. RDNA2 has no `v_cvt_f16_f64`.
#[test]
fn v2_f64_to_f32_and_pack_norm_u8_values_under_both_contracts() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let f = |x: f32| x.to_bits();
    let cvt = vop1_v3_v0(0x0F);
    let snorm = vop3_v3(0x368, 0, 0, 0, 0, false);
    let unorm = vop3_v3(0x369, 0, 0, 0, 0, false);
    let pk_u8 = vop3_v3(0x15E, 0, 0, 0, 0, false);
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for caps in Fp32Caps::ALL {
            let c = CompiledAlu::compile_selected_with(&[], &cvt, caps, float);
            for (bits, want) in [
                (1.5f64.to_bits(), f(1.5)),
                (0, 0),
                ((-2.5f64).to_bits(), f(-2.5)),
                (f64::INFINITY.to_bits(), 0x7F80_0000),
                (f64::NEG_INFINITY.to_bits(), 0xFF80_0000),
                ((1.0f64 / 3.0).to_bits(), 0x3EAA_AAAB),
            ] {
                c.assert_host_exact([bits as u32, (bits >> 32) as u32, 0, 0], want, base, &format!("v_cvt_f32_f64 {bits:#018x} {float:?}"));
            }
            for (name, inst, rows) in [
                ("v_cvt_pknorm_i16_f32", &snorm, [0x8001_8001u32, 0x4000_0000, 0x7FFF_7FFF]),
                ("v_cvt_pknorm_u16_f32", &unorm, [0x0000_0000, 0x8000_0000, 0xFFFF_FFFF]),
            ] {
                let p = CompiledAlu::compile_selected_with(&[], inst, caps, float);
                let pairs = [(-1.5f32, -1.0f32), (0.0, 0.5), (1.0, 1.5)];
                for ((lo, hi), want) in pairs.into_iter().zip(rows) {
                    p.assert_host_exact([f(lo), f(hi), 0, 0], want, base, &format!("{name}({lo}, {hi}) {float:?}"));
                }
            }

            let u8c = CompiledAlu::compile_selected_with(&[], &pk_u8, caps, float);
            let acc = 0x1122_3344u32;
            for (x, byte) in [(-5.0f32, 0u32), (0.0, 0), (127.5, 0x80), (255.0, 0xFF), (300.0, 0xFF)] {
                for idx in 0..4u32 {
                    let want = (acc & !(0xFF << (8 * idx))) | (byte << (8 * idx));
                    u8c.assert_host_exact([f(x), idx, acc, 0], want, base, &format!("v_cvt_pk_u8_f32({x}, {idx}) {float:?}"));
                }
            }
        }
    }
}

/// `v_rcp_iflag_f32` of powers of two under both contracts.
#[test]
fn v2_rcp_iflag_values_under_both_contracts() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for caps in Fp32Caps::ALL {
            let iflag = CompiledAlu::compile_selected_with(&[], &vop3_v3(0x1AB, 0, 0, 0, 0, false), caps, float);
            for (x, want) in [(2.0f32, 0.5f32), (4.0, 0.25), (-0.5, -2.0)] {
                iflag.assert_host_exact([x.to_bits(), 0, 0, 0], want.to_bits(), base, &format!("v_rcp_iflag_f32({x}) {float:?}"));
            }
        }
    }
}

/// W22 permanent oracle for LEVER_4B NOT_NAN precondition: `LegacyMul(nonzero, NaN) == NaN`
/// (both bare inputs and `LegacyMul(x, Rsq(neg))` feeding a zero-sign-unobserved `exp2`) under Exact and NvObservation.
#[test]
fn v2_nv_observation_lever_4b_preserves_nan_from_rsq_and_bare_inputs() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let (v0, v1, v3) = (256u32, 257u32, 259u32);
    let exp_v3 = 0x7E00_0000 | (3 << 17) | (0x25 << 9) | v3;
    let mul_v3_v0_v3 = (0x07 << 25) | (3 << 17) | (3 << 9) | v0;
    let mut rsq_mul_exp = vop3_srcs(0x1AE, [v1, 0, 0]).to_vec();
    rsq_mul_exp.push(mul_v3_v0_v3);
    rsq_mul_exp.push(exp_v3);
    let mut bare_mul_exp = vop2_v3_v0_v1(0x07).to_vec();
    bare_mul_exp.push(exp_v3);
    let two = 2.0f32.to_bits();
    let neg_one = (-1.0f32).to_bits();
    let qnan = 0x7FC1_2345u32;

    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for caps in Fp32Caps::ALL {
            let rsq_c = CompiledAlu::compile_selected_with(&[], &rsq_mul_exp, caps, float);
            for (eval, label) in rsq_c.evals.iter().zip(&rsq_c.labels) {
                for (host, got) in eval.eval_host([two, neg_one, 0, 0], base) {
                    assert!(
                        f32::from_bits(got).is_nan(),
                        "exp2(LegacyMul(2.0, rsq(-1.0))) [{label} host={host}]: got {got:#010x}, expected NaN"
                    );
                }
            }
            rsq_c.assert_host_exact([0, neg_one, 0, 0], 1.0f32.to_bits(), base, &format!("exp2(LegacyMul(0, rsq(-1))) {float:?}"));

            let bare_c = CompiledAlu::compile_selected_with(&[], &bare_mul_exp, caps, float);
            for (eval, label) in bare_c.evals.iter().zip(&bare_c.labels) {
                for (host, got) in eval.eval_host([two, qnan, 0, 0], base) {
                    assert!(
                        f32::from_bits(got).is_nan(),
                        "exp2(LegacyMul(2.0, NaN)) [{label} host={host}]: got {got:#010x}, expected NaN"
                    );
                }
            }
            if float == FloatContract::Exact {
                bare_c.assert_host_exact([0, qnan, 0, 0], 1.0f32.to_bits(), base, "exp2(LegacyMul(0, NaN)) Exact");
            } else {
                for (eval, label) in bare_c.evals.iter().zip(&bare_c.labels) {
                    for (host, got) in eval.eval_host([0, qnan, 0, 0], base) {
                        assert!(
                            f32::from_bits(got).is_nan(),
                            "exp2(LegacyMul(0, NaN)) [{label} host={host}]: got {got:#010x}, expected NaN"
                        );
                    }
                }
            }
        }
    }
}

/// W22 permanent oracle for `Med3`/`Min` -> `Rcp` `!zsu` soundness: signed zero and input FTZ32
/// must be preserved under both Exact and NvObservation.
#[test]
fn v2_nv_observation_med3_min_into_rcp_preserves_signed_zero() {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    let (v0, v1, v3) = (256u32, 257u32, 259u32);
    let rcp_v3 = vop3_srcs(0x1AA, [v3, 0, 0]);
    let mut med3_pos_rcp = vop3_srcs(0x157, [v0, v1, 242]).to_vec(); // med3(v0, v1, 1.0)
    med3_pos_rcp.extend_from_slice(&rcp_v3);
    let mut med3_neg_rcp = vop3_srcs(0x157, [v0, v1, 243]).to_vec(); // med3(v0, v1, -1.0)
    med3_neg_rcp.extend_from_slice(&rcp_v3);
    let mut min_rcp = vop3_v3(0x10F, 0, 0, 0, 0, false).to_vec(); // min(v0, v1)
    min_rcp.extend_from_slice(&rcp_v3);
    let (pz, nz, pden, nden, pinf, ninf) = (
        0x0000_0000u32,
        0x8000_0000u32,
        0x0000_0001u32,
        0x8000_0001u32,
        0x7F80_0000u32,
        0xFF80_0000u32,
    );

    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for caps in Fp32Caps::ALL {
            let m_pos = CompiledAlu::compile_selected_with(&[], &med3_pos_rcp, caps, float);
            m_pos.assert_host_exact([nden, pz, 0, 0], pinf, base, &format!("rcp(med3(-subnorm, +0.0, 1.0)) {float:?}"));
            m_pos.assert_host_exact([pz, nden, 0, 0], pinf, base, &format!("rcp(med3(+0.0, -subnorm, 1.0)) {float:?}"));

            let m_neg = CompiledAlu::compile_selected_with(&[], &med3_neg_rcp, caps, float);
            m_neg.assert_host_exact([pden, nz, 0, 0], ninf, base, &format!("rcp(med3(+subnorm, -0.0, -1.0)) {float:?}"));
            m_neg.assert_host_exact([nz, pden, 0, 0], ninf, base, &format!("rcp(med3(-0.0, +subnorm, -1.0)) {float:?}"));

            let mn = CompiledAlu::compile_selected_with(&[], &min_rcp, caps, float);
            mn.assert_host_exact([pz, nz, 0, 0], ninf, base, &format!("rcp(min(+0.0, -0.0)) {float:?}"));
            mn.assert_host_exact([nz, pz, 0, 0], ninf, base, &format!("rcp(min(-0.0, +0.0)) {float:?}"));
        }
    }
}

/// W22.5 Defense 2A: CPU 21-bit Ada SFU precision gate for `v_sin_f32`/`v_cos_f32` (`<= 2 ULP` under both contracts)
/// plus synthetic `GLSL.Sin`/`Cos`/`Exp2`/`Log2` proof that the 21-bit SFU model catches regressions (`> 2 ULP`).
#[test]
fn v2_ada_sfu_21bit_precision_gate_and_synthetic_glsl_rejection() {
    let ref_sin_turns = |x: f32| -> f32 {
        if x == 0.0 {
            return x;
        }
        let xf = f64::from(x);
        let t = xf - xf.round_ties_even();
        let q = if t > 0.25 {
            0.5 - t
        } else if t < -0.25 {
            -0.5 - t
        } else {
            t
        };
        (std::f64::consts::TAU * q).sin() as f32
    };
    let ref_cos_turns = |x: f32| -> f32 {
        let xf = f64::from(x);
        let t = xf - xf.round_ties_even();
        let q = 0.25 - t.abs();
        (std::f64::consts::TAU * q).sin() as f32
    };

    let mut xs: Vec<f32> = vec![
        0.0,
        -0.0,
        1e-6,
        -1e-6,
        2.0f32.powi(-16),
        -2.0f32.powi(-16),
        2.0f32.powi(-12),
        -2.0f32.powi(-12),
        0.25 - 1e-5,
        0.25 + 1e-5,
        0.5 - 1e-5,
        0.5 + 1e-5,
        0.75 - 1e-5,
        0.75 + 1e-5,
        1000.25,
        10.0 + 1e-4,
    ];
    for k in -64..=64 {
        xs.push(k as f32 / 64.0);
    }
    for k in -30..=30 {
        xs.push(k as f32 / 61.0);
    }

    let base = Fp32EvalCfg { clobber_nan: true, ada_sfu_21bit_all: true, ..Default::default() };
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        let sin_c = CompiledAlu::compile_selected_with(&[], &vop3_v3(0x1B5, 0, 0, 0, 0, false), Fp32Caps::DENIED, float);
        let cos_c = CompiledAlu::compile_selected_with(&[], &vop3_v3(0x1B6, 0, 0, 0, 0, false), Fp32Caps::DENIED, float);
        for &x in &xs {
            let want_sin = ref_sin_turns(x).to_bits();
            let want_cos = ref_cos_turns(x).to_bits();
            for (eval, target) in sin_c.evals.iter().zip(&sin_c.labels) {
                for (host, got) in eval.eval_host([x.to_bits(), 0, 0, 0], base) {
                    let ulps = f32_ulp_dist(got, want_sin);
                    assert!(
                        ulps <= 2,
                        "v_sin_f32 [{target} host={host}] x={x:?}: got {got:#010x}, ref {want_sin:#010x} ({ulps} ULP)"
                    );
                }
            }
            for (eval, target) in cos_c.evals.iter().zip(&cos_c.labels) {
                for (host, got) in eval.eval_host([x.to_bits(), 0, 0, 0], base) {
                    let ulps = f32_ulp_dist(got, want_cos);
                    assert!(
                        ulps <= 2,
                        "v_cos_f32 [{target} host={host}] x={x:?}: got {got:#010x}, ref {want_cos:#010x} ({ulps} ULP)"
                    );
                }
            }
        }
    }

    let sin_mod = mini_f32_module(&[], |s, [x, ..]| s.glsl(glsl_op::SIN, s.f32_t, &[x]));
    let cos_mod = mini_f32_module(&[], |s, [x, ..]| s.glsl(glsl_op::COS, s.f32_t, &[x]));
    let exp2_mod = mini_f32_module(&[], |s, [x, ..]| s.glsl(glsl_op::EXP2, s.f32_t, &[x]));
    let log2_mod = mini_f32_module(&[], |s, [x, ..]| s.glsl(glsl_op::LOG2, s.f32_t, &[x]));
    for words in [&sin_mod, &cos_mod, &exp2_mod, &log2_mod] {
        validate_spirv(words).expect("synthetic GLSL SFU module validates internally");
        run_spirv_val(words);
    }

    let sin_eval = SpvCsEval::parse(&sin_mod);
    let cos_eval = SpvCsEval::parse(&cos_mod);
    let exp2_eval = SpvCsEval::parse(&exp2_mod).with_float_contract(FloatContract::NvObservation);
    let log2_eval = SpvCsEval::parse(&log2_mod).with_float_contract(FloatContract::NvObservation);

    for x in [(std::f64::consts::TAU * 1e-6) as f32, (std::f64::consts::TAU * (0.5 - 1e-5)) as f32, 0.5f32] {
        let exact = (f64::from(x).sin() as f32).to_bits();
        for (host, got) in sin_eval.eval_host([x.to_bits(), 0, 0, 0], Fp32EvalCfg::default()) {
            let ulps = f32_ulp_dist(got, exact);
            assert!(ulps > 2, "GLSL.Sin({x:?}) [{host}] must exceed 2 ULP under 21-bit Ada SFU model (got {ulps} ULP)");
        }
    }
    for x in [(std::f64::consts::TAU * (0.25 - 1e-5)) as f32, 0.7f32] {
        let exact = (f64::from(x).cos() as f32).to_bits();
        for (host, got) in cos_eval.eval_host([x.to_bits(), 0, 0, 0], Fp32EvalCfg::default()) {
            let ulps = f32_ulp_dist(got, exact);
            assert!(ulps > 2, "GLSL.Cos({x:?}) [{host}] must exceed 2 ULP under 21-bit Ada SFU model (got {ulps} ULP)");
        }
    }
    for x in [0.5f32, 0.3f32] {
        let exact = x.exp2().to_bits();
        for (host, got) in exp2_eval.eval_host([x.to_bits(), 0, 0, 0], Fp32EvalCfg::default()) {
            let ulps = f32_ulp_dist(got, exact);
            assert!(ulps > 2, "GLSL.Exp2({x:?}) [{host}] must exceed 2 ULP under 21-bit Ada SFU model (got {ulps} ULP)");
        }
    }
    let exact_log3 = 3.0f32.log2().to_bits();
    for (host, got) in log2_eval.eval_host([3.0f32.to_bits(), 0, 0, 0], Fp32EvalCfg::default()) {
        let ulps = f32_ulp_dist(got, exact_log3);
        assert!(ulps > 2, "GLSL.Log2(3.0) [{host}] must exceed 2 ULP under 21-bit Ada SFU model (got {ulps} ULP)");
    }
    assert_eq!(sin_eval.eval_f32([0.5f32.to_bits(), 0, 0, 0], Fp32EvalCfg::default()), 0.5f32.sin().to_bits());
    assert_eq!(cos_eval.eval_f32([0.5f32.to_bits(), 0, 0, 0], Fp32EvalCfg::default()), 0.5f32.cos().to_bits());
    assert_eq!(exp2_eval.eval_f32([0.5f32.to_bits(), 0, 0, 0], Fp32EvalCfg::default()), 0.5f32.exp2().to_bits());
    assert_eq!(log2_eval.eval_f32([3.0f32.to_bits(), 0, 0, 0], Fp32EvalCfg::default()), 3.0f32.log2().to_bits());
}

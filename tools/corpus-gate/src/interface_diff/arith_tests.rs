//! Known answers, and the formulas of `crates/vesuvite-shader/tests/support/spv_eval.rs` over the corners of every number.
use super::arith::{binary, bits_extract, bits_insert, extended, pair, unary};
use super::float;
use super::module::Num;
use vesuvite_shader::emit_spirv::types::{glsl_op, op};

const F16: Num = Num::Float(16);
const F32: Num = Num::Float(32);
const F64: Num = Num::Float(64);
const I32: Num = Num::Int(32);
const NAN: u32 = 0x7fc0_0000;

/// Zeros, denormals, the ends of every range, infinities, NaNs and plain numbers.
const FLOATS: &[u32] = &[
    0, 0x8000_0000, 1, 0x8000_0001, 0x007f_ffff, 0x0080_0000, 0x8080_0000, 0x3300_0000, 0x3380_0000, 0x3380_0001, 0x387f_c000,
    0x3880_0000, 0x3dcc_cccd, 0x3eaa_aaab, 0x3f00_0000, 0x3f7f_ffff, 0x3f80_0000, 0xbf80_0000, 0x3f80_0001, 0x3fc0_0000, 0x4020_0000,
    0x4049_0fdb, 0x40a0_0000, 0xc2f6_e979, 0x477f_e000, 0x477f_f000, 0x4b00_0000, 0x4b80_0001, 0x4eff_ffff, 0x4f00_0000, 0xcf00_0000,
    0x4f7f_ffff, 0x4f80_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0xffc1_2345, 0x7f80_0001,
];

const INTS: &[u32] = &[0, 1, 2, 3, 7, 31, 32, 33, 0xff, 0x100, 0xffff, 0x1_0000, 0x7fff_ffff, 0x8000_0000, 0x8000_0001, 0xffff_fffe, 0xffff_ffff, 0x1234_5678];

fn one_nan(x: f32) -> u64 {
    u64::from(if x.is_nan() { NAN } else { x.to_bits() })
}

fn pairs(of: &'static [u32]) -> impl Iterator<Item = (u32, u32)> {
    of.iter().flat_map(move |&x| of.iter().map(move |&y| (x, y)))
}

fn two(code: u16, from: Num, to: Num, x: impl Into<u64>, y: impl Into<u64>) -> u64 {
    binary(code, from, to, x.into(), y.into(), false).unwrap_or_else(|| panic!("instruction {code} on {from:?}"))
}

fn one(code: u16, from: Num, to: Num, x: impl Into<u64>) -> u64 {
    unary(code, from, to, x.into(), false).unwrap_or_else(|| panic!("instruction {code} on {from:?}"))
}

fn ext(number: u32, num: Num, x: &[u32]) -> u64 {
    let x: Vec<u64> = x.iter().map(|&x| u64::from(x)).collect();
    extended(number, num, &x, false).unwrap_or_else(|| panic!("extended {number} on {num:?}"))
}

#[test]
fn f32_arithmetic_is_the_hosts() {
    for (x, y) in pairs(FLOATS) {
        let (a, b) = (f32::from_bits(x), f32::from_bits(y));
        for (code, want) in [(op::F_ADD, a + b), (op::F_SUB, a - b), (op::F_MUL, a * b), (op::F_DIV, a / b)] {
            assert_eq!(two(code, F32, F32, x, y), one_nan(want), "{code} of {x:#x} and {y:#x}");
        }
        for &z in FLOATS {
            let c = f32::from_bits(z);
            assert_eq!(ext(glsl_op::FMA, F32, &[x, y, z]), one_nan(a.mul_add(b, c)), "fma of {x:#x}, {y:#x} and {z:#x}");
        }
    }
}

#[test]
fn f64_arithmetic_is_the_hosts() {
    for (x, y) in pairs(FLOATS) {
        let (a, b) = (f64::from(f32::from_bits(x)) * 1.1e200, f64::from(f32::from_bits(y)) / 3.0);
        let bits = |x: f64| if x.is_nan() { 0x7ff8 << 48 } else { x.to_bits() };
        let (x, y) = (bits(a), bits(b));
        for (code, want) in [(op::F_ADD, a + b), (op::F_SUB, a - b), (op::F_MUL, a * b), (op::F_DIV, a / b)] {
            assert_eq!(two(code, F64, F64, x, y), bits(want));
        }
        assert_eq!(extended(glsl_op::FMA, F64, &[x, y, x], false), Some(bits(a.mul_add(b, a))));
    }
}

#[test]
fn comparisons_know_unordered_operands() {
    for (x, y) in pairs(FLOATS) {
        let (a, b) = (f32::from_bits(x), f32::from_bits(y));
        let unordered = a.is_nan() || b.is_nan();
        for (code, want) in [
            (op::F_ORD_EQUAL, a == b),
            (op::F_ORD_NOT_EQUAL, a != b && !unordered),
            (op::F_ORD_LESS_THAN, a < b),
            (op::F_ORD_GREATER_THAN, a > b),
            (op::F_ORD_LESS_THAN_EQUAL, a <= b),
            (op::F_ORD_GREATER_THAN_EQUAL, a >= b),
        ] {
            assert_eq!(two(code, F32, Num::Bool, x, y), u64::from(want), "{code} of {x:#x} and {y:#x}");
            assert_eq!(two(code + 1, F32, Num::Bool, x, y), u64::from(want || unordered), "{} of {x:#x} and {y:#x}", code + 1);
        }
    }
}

#[test]
fn the_smaller_and_the_larger_leave_out_a_nan_and_order_the_zeros() {
    for (x, y) in pairs(FLOATS) {
        let (a, b) = (f32::from_bits(x), f32::from_bits(y));
        for (number, want) in [(glsl_op::N_MIN, a.min(b)), (glsl_op::N_MAX, a.max(b))] {
            let got = ext(number, F32, &[x, y]);
            assert_eq!(got, ext(number, F32, &[y, x]), "{number} of {x:#x} and {y:#x} knows their order");
            if want.is_nan() || want != 0.0 {
                assert_eq!(got, one_nan(want), "{number} of {x:#x} and {y:#x}");
            }
        }
    }
    assert_eq!(ext(glsl_op::N_MIN, F32, &[0, 0x8000_0000]), 0x8000_0000);
    assert_eq!(ext(glsl_op::N_MAX, F32, &[0, 0x8000_0000]), 0);
    assert_eq!(ext(glsl_op::N_CLAMP, F32, &[NAN, 0, 0x3f80_0000]), 0);
}

#[test]
fn conversions_saturate_and_round_once() {
    for &x in FLOATS {
        let a = f32::from_bits(x);
        assert_eq!(one(op::CONVERT_F_TO_U, F32, I32, x), u64::from(a as u32), "{x:#x}");
        assert_eq!(one(op::CONVERT_F_TO_S, F32, I32, x), u64::from(a as i32 as u32), "{x:#x}");
        assert_eq!(one(op::CONVERT_F_TO_U, F32, Num::Int(64), x), a as u64, "{x:#x}");
        assert_eq!(one(op::CONVERT_F_TO_S, F32, Num::Int(64), x), a as i64 as u64, "{x:#x}");
        assert_eq!(one(op::CONVERT_F_TO_U, F32, Num::Int(16), x), u64::from(a as u16), "{x:#x}");
    }
    for &x in INTS {
        assert_eq!(one(op::CONVERT_U_TO_F, I32, F32, x), one_nan(x as f32), "{x:#x}");
        assert_eq!(one(op::CONVERT_S_TO_F, I32, F32, x), one_nan(x as i32 as f32), "{x:#x}");
        for &y in INTS {
            let wide = u64::from(x) << 32 | u64::from(y);
            assert_eq!(one(op::CONVERT_U_TO_F, Num::Int(64), F32, wide), one_nan(wide as f32), "{wide:#x}");
            assert_eq!(one(op::CONVERT_S_TO_F, Num::Int(64), F32, wide), one_nan(wide as i64 as f32), "{wide:#x}");
            assert_eq!(one(op::CONVERT_S_TO_F, Num::Int(64), F64, wide), (wide as i64 as f64).to_bits(), "{wide:#x}");
        }
    }
    assert_eq!(one(op::S_CONVERT, Num::Int(16), I32, 0x8001u32), 0xffff_8001);
    assert_eq!(one(op::U_CONVERT, Num::Int(16), I32, 0x8001u32), 0x8001);
    assert_eq!(one(op::U_CONVERT, Num::Int(64), Num::Int(16), 0x1_2345_6789u64), 0x6789);
}

/// `host_f16_bits(_, false)` of the shader crate's test support, whose NaN carries its payload.
fn half_bits(f: f32) -> u64 {
    let x = f.to_bits();
    let (sign, a) = (x >> 16 & 0x8000, x & 0x7fff_ffff);
    if a > 0x7f80_0000 {
        return 0x7e00;
    }
    let magnitude = if a < 0x3880_0000 {
        let e = a >> 23;
        let s = 126u32.wrapping_sub(e).min(31);
        let mantissa = if e == 0 { 0 } else { a & 0x7f_ffff | 0x80_0000 };
        let (q, half) = (mantissa >> s, mantissa >> (s - 1) & 1);
        let rest = u32::from(mantissa & ((1 << (s - 1)) - 1) != 0);
        q + (half & (rest | q & 1))
    } else {
        let rebased = a - 0x3800_0000;
        ((rebased + 0xfff + (rebased >> 13 & 1)) >> 13).min(0x7c00)
    };
    u64::from(magnitude | sign)
}

/// `a * b + c` in units of 2^-48, exact, for finite halves.
fn exact_half_fma(a: u64, b: u64, c: u64) -> u64 {
    let units = |h: u64| -> i128 {
        let (e, m) = (h >> 10 & 0x1f, i128::from(h & 0x3ff));
        let units = if e == 0 { m } else { (1024 + m) << (e - 1) };
        if h & 0x8000 != 0 { -units } else { units }
    };
    let sum = units(a) * units(b) + (units(c) << 24);
    if sum == 0 {
        // Only two negative zeros stay one.
        let product = (a ^ b) & 0x8000;
        let zeros = units(a) * units(b) == 0 && units(c) == 0;
        return if zeros { product & c & 0x8000 } else { 0 };
    }
    let (sign, magnitude) = (if sum < 0 { 0x8000 } else { 0 }, sum.unsigned_abs());
    let shift = (127 - magnitude.leading_zeros()).max(34) - 10;
    let (q, rest, half) = (magnitude >> shift, magnitude & ((1 << shift) - 1), 1u128 << (shift - 1));
    let steps = (q + u128::from(rest > half || (rest == half && q & 1 == 1))) as u64;
    sign | (u64::from(shift - 24) * 1024 + steps).min(0x7c00)
}

#[test]
fn halves_convert_and_multiply_add_exactly() {
    let mut halves = Vec::new();
    for h in 0..=0xffffu64 {
        let wide = one(op::F_CONVERT, F16, F32, h);
        let back = one(op::F_CONVERT, F32, F16, wide);
        assert_eq!(back, if float::is_nan(h, 16) { 0x7e00 } else { h }, "{h:#x}");
        for near in [wide.wrapping_sub(1), wide + 1, wide + 0xfff, wide + 0x1000, wide + 0x1001] {
            let near = near as u32;
            assert_eq!(one(op::F_CONVERT, F32, F16, near), half_bits(f32::from_bits(near)), "{near:#x}");
        }
        if h & 0x7c00 != 0x7c00 && (h % 911 == 0 || [0, 1, 0x3ff, 0x400, 0x3c00, 0x3c01, 0x7bff].contains(&(h & 0x7fff))) {
            halves.push(h);
        }
    }
    for &a in &halves {
        for &b in &halves {
            for &c in &halves {
                assert_eq!(float::fma(a, b, c, 16), exact_half_fma(a, b, c), "fma of {a:#x}, {b:#x} and {c:#x}");
            }
            let sum = two(op::F_ADD, F16, F16, a, b);
            assert_eq!(sum, exact_half_fma(a, 0x3c00, b), "sum of {a:#x} and {b:#x}");
        }
    }
}

#[test]
fn integers_wrap_as_the_hosts() {
    for (x, y) in pairs(INTS) {
        let (s, t) = (x as i32, y as i32);
        for (code, want) in [
            (op::I_ADD, x.wrapping_add(y)),
            (op::I_SUB, x.wrapping_sub(y)),
            (op::I_MUL, x.wrapping_mul(y)),
            (op::U_DIV, x.checked_div(y).unwrap_or(u32::MAX)),
            (op::U_MOD, x.checked_rem(y).unwrap_or(u32::MAX)),
            (op::SHIFT_LEFT_LOGICAL, x.wrapping_shl(y)),
            (op::SHIFT_RIGHT_LOGICAL, x.wrapping_shr(y)),
            (op::SHIFT_RIGHT_ARITHMETIC, s.wrapping_shr(y) as u32),
            (op::BITWISE_AND, x & y),
            (op::BITWISE_OR, x | y),
            (op::BITWISE_XOR, x ^ y),
        ] {
            assert_eq!(two(code, I32, I32, x, y), u64::from(want), "{code} of {x:#x} and {y:#x}");
        }
        for (code, want) in [
            (op::I_EQUAL, x == y),
            (op::I_NOT_EQUAL, x != y),
            (op::U_LESS_THAN, x < y),
            (op::U_LESS_THAN_EQUAL, x <= y),
            (op::U_GREATER_THAN, x > y),
            (op::U_GREATER_THAN_EQUAL, x >= y),
            (op::S_LESS_THAN, s < t),
            (op::S_LESS_THAN_EQUAL, s <= t),
            (op::S_GREATER_THAN, s > t),
            (op::S_GREATER_THAN_EQUAL, s >= t),
        ] {
            assert_eq!(two(code, I32, Num::Bool, x, y), u64::from(want), "{code} of {x:#x} and {y:#x}");
        }
        let halves = |wide: u64| Some([wide & 0xffff_ffff, wide >> 32]);
        let (wx, wy) = (u64::from(x), u64::from(y));
        assert_eq!(pair(op::U_MUL_EXTENDED, 32, wx, wy), halves(wx * wy));
        assert_eq!(pair(op::S_MUL_EXTENDED, 32, wx, wy), halves((i64::from(s) * i64::from(t)) as u64));
        assert_eq!(pair(op::I_ADD_CARRY, 32, wx, wy), halves(wx + wy));
        assert_eq!(pair(op::I_SUB_BORROW, 32, wx, wy), Some([u64::from(x.wrapping_sub(y)), u64::from(x < y)]));
        assert_eq!(ext(glsl_op::S_MIN, I32, &[x, y]), u64::from(s.min(t) as u32));
        assert_eq!(ext(glsl_op::S_MAX, I32, &[x, y]), u64::from(s.max(t) as u32));
        assert_eq!(ext(glsl_op::U_MIN, I32, &[x, y]), wx.min(wy));
        assert_eq!(ext(glsl_op::U_MAX, I32, &[x, y]), wx.max(wy));
    }
    assert_eq!(two(op::SHIFT_LEFT_LOGICAL, Num::Int(64), Num::Int(64), 3u64, 40u64), 3 << 40);
    assert_eq!(two(op::I_ADD, Num::Int(64), Num::Int(64), u64::MAX, 2u64), 1);
}

#[test]
fn bits_are_counted_found_cut_and_put() {
    for &x in INTS {
        assert_eq!(one(op::NOT, I32, I32, x), u64::from(!x));
        assert_eq!(one(op::S_NEGATE, I32, I32, x), u64::from(x.wrapping_neg()));
        assert_eq!(one(op::BIT_REVERSE, I32, I32, x), u64::from(x.reverse_bits()));
        assert_eq!(one(op::BIT_COUNT, I32, I32, x), u64::from(x.count_ones()));
        assert_eq!(ext(glsl_op::FIND_U_MSB, I32, &[x]), u64::from(31u32.wrapping_sub(x.leading_zeros())), "{x:#x}");
        let low = if x == 0 { u32::MAX } else { x.trailing_zeros() };
        assert_eq!(ext(glsl_op::FIND_I_LSB, I32, &[x]), u64::from(low), "{x:#x}");
        let high = 31u32.wrapping_sub((if x >> 31 != 0 { !x } else { x }).leading_zeros());
        assert_eq!(ext(glsl_op::FIND_S_MSB, I32, &[x]), u64::from(high), "{x:#x}");
    }
    assert_eq!(bits_extract(0xabcd_1234, 8, 8, false, 32), 0x12);
    assert_eq!(bits_extract(0xabcd_1234, 16, 16, true, 32), 0xffff_abcd);
    assert_eq!(bits_extract(0xabcd_1234, 0, 32, true, 32), 0xabcd_1234);
    assert_eq!(bits_extract(0xabcd_1234, 5, 0, true, 32), 0);
    assert_eq!(bits_insert(0xffff_ffff, 0, 8, 8, 32), 0xffff_00ff);
    assert_eq!(bits_insert(0, 0x1ff, 28, 8, 32), 0xf000_0000);
    assert_eq!(bits_insert(7, 0x1234, 0, 32, 32), 0x1234);
    assert_eq!(bits_insert(7, 0x1234, 3, 0, 32), 7);
}

#[test]
fn extended_float_instructions_give_known_answers() {
    let f = |x: f32| x.to_bits();
    let table: &[(u32, &[f32], f32)] = &[
        (glsl_op::ROUND_EVEN, &[2.5], 2.0),
        (glsl_op::ROUND_EVEN, &[-3.5], -4.0),
        (glsl_op::TRUNC, &[-2.75], -2.0),
        (glsl_op::FLOOR, &[-2.25], -3.0),
        (glsl_op::CEIL, &[2.25], 3.0),
        (glsl_op::FRACT, &[-2.25], 0.75),
        (glsl_op::F_ABS, &[-2.25], 2.25),
        (glsl_op::F_SIGN, &[-7.0], -1.0),
        (glsl_op::SQRT, &[2.0], std::f32::consts::SQRT_2),
        (glsl_op::INVERSE_SQRT, &[4.0], 0.5),
        (glsl_op::EXP2, &[-3.0], 0.125),
        (glsl_op::LOG2, &[32.0], 5.0),
        (glsl_op::SIN, &[0.5], 0.479_425_54),
        (glsl_op::COS, &[0.5], 0.877_582_55),
        (glsl_op::POW, &[2.0, 10.0], 1024.0),
        (glsl_op::FMA, &[3.0, 4.0, 5.0], 17.0),
        (glsl_op::N_CLAMP, &[9.0, 1.0, 4.0], 4.0),
        (glsl_op::F_CLAMP, &[-9.0, 1.0, 4.0], 1.0),
    ];
    for (number, x, want) in table {
        let x: Vec<u32> = x.iter().map(|&x| f(x)).collect();
        assert_eq!(ext(*number, F32, &x), u64::from(f(*want)), "extended {number} of {x:x?}");
    }
    assert_eq!(ext(glsl_op::SQRT, F32, &[f(-1.0)]), u64::from(NAN));
    for (x, e, want) in [(1.5, 4, 24.0), (1.0, -149, f32::from_bits(1)), (1.0, 128, f32::INFINITY), (1.0, 5000, f32::INFINITY), (-1.0, -5000, -0.0), (0.0, 9, 0.0)] {
        assert_eq!(ext(glsl_op::LDEXP, F32, &[f(x), e as u32]), u64::from(f(want)), "{x} * 2^{e}");
    }
    for (x, part, exponent) in [(24.0, 0.75, 5), (-0.5, -0.5, 0), (f64::from(f32::from_bits(1)), 0.5, -148), (0.0, 0.0, 0), (5e-324, 0.5, -1073)] {
        assert_eq!(float::frexp(x), (part, exponent), "{x:e}");
    }
    assert_eq!(float::ldexp(f64::MAX, 0), f64::MAX);
    assert_eq!(float::ldexp(1.5, -1074), 1e-323, "a tie between two denormals goes to the even one");
}

#[test]
fn denormals_are_flushed_where_the_module_asks() {
    assert_eq!(binary(op::F_ADD, F32, F32, 1, 1, true), Some(0));
    assert_eq!(binary(op::F_ADD, F32, F32, 1, 1, false), Some(2));
    assert_eq!(binary(op::F_MUL, F32, F32, 0x8080_0000, 0x3f00_0000, true), Some(0x8000_0000));
    assert_eq!(binary(op::F_ORD_EQUAL, F32, Num::Bool, 1, 0, true), Some(1));
    assert_eq!(binary(op::I_ADD, I32, I32, 1, 1, true), Some(2));
    assert_eq!(unary(op::F_CONVERT, F16, F32, 1, true), Some(0x3380_0000), "a denormal half is a normal f32");
    assert_eq!(extended(glsl_op::N_MAX, F32, &[1, 0], true), Some(0));
    assert_eq!(extended(glsl_op::LDEXP, F32, &[0x3f80_0000, 3], true), Some(0x4100_0000), "the exponent is no float");
}

#[test]
fn an_instruction_on_the_wrong_kind_has_no_answer() {
    assert_eq!(binary(op::F_ADD, I32, I32, 1, 1, false), None);
    assert_eq!(binary(op::I_ADD, F32, F32, 1, 1, false), None);
    assert_eq!(binary(op::BITWISE_AND, Num::Bool, Num::Bool, 1, 1, false), None);
    assert_eq!(unary(op::F_NEGATE, I32, I32, 1, false), None);
    assert_eq!(extended(glsl_op::SIN, I32, &[1], false), None);
    assert_eq!(extended(glsl_op::FMA, F32, &[1, 1], false), None);
}

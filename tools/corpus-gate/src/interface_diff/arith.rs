//! Every arithmetic instruction on the bits of one number. `None` is an instruction that has no such form.
use super::float::{self, flush32, from_f64, is_nan, to_f64};
use super::module::Num;
use vesuvite_shader::emit_spirv::types::{glsl_op, op};

pub fn sign_extend(x: u64, bits: u32) -> i64 {
    let unused = 64 - bits;
    ((x << unused) as i64) >> unused
}

/// Flushes a denormal f32 where the module asks for it.
fn flushed(x: u64, num: Num, flush: bool) -> u64 {
    if flush && num == Num::Float(32) { flush32(x) } else { x }
}

/// Instructions that compute on floats and so see and give flushed denormals.
const fn computes(code: u16) -> bool {
    matches!(code, op::CONVERT_F_TO_U | op::CONVERT_F_TO_S | op::F_CONVERT | op::F_ADD | op::F_SUB | op::F_MUL | op::F_DIV)
        || (op::F_ORD_EQUAL <= code && code <= op::F_UNORD_GREATER_THAN_EQUAL)
}

/// One operand; `from` is its number, `to` the result's.
pub fn unary(code: u16, from: Num, to: Num, x: u64, flush: bool) -> Option<u64> {
    let x = if computes(code) { flushed(x, from, flush) } else { x };
    let y = match (code, from, to) {
        (op::COPY_OBJECT, ..) => x,
        (op::NOT, Num::Int(_), _) => !x,
        (op::LOGICAL_NOT, Num::Bool, _) => x ^ 1,
        (op::S_NEGATE, Num::Int(_), _) => x.wrapping_neg(),
        (op::F_NEGATE, Num::Float(bits), _) => x ^ 1 << (bits - 1),
        (op::BIT_REVERSE, Num::Int(bits), _) => x.reverse_bits() >> (64 - bits),
        (op::BIT_COUNT, Num::Int(_), _) => u64::from(x.count_ones()),
        (op::IS_NAN, Num::Float(bits), _) => u64::from(is_nan(x, bits)),
        (op::IS_INF, Num::Float(bits), _) => u64::from(to_f64(x, bits).is_infinite()),
        (op::U_CONVERT, Num::Int(_), Num::Int(_)) => x,
        (op::S_CONVERT, Num::Int(bits), Num::Int(_)) => sign_extend(x, bits) as u64,
        (op::F_CONVERT, Num::Float(a), Num::Float(b)) => flushed(from_f64(to_f64(x, a), b), to, flush),
        (op::CONVERT_F_TO_U, Num::Float(a), Num::Int(b)) => float_to_int(to_f64(x, a), 0.0, 2f64.powi(b as i32)),
        (op::CONVERT_F_TO_S, Num::Float(a), Num::Int(b)) => {
            let end = 2f64.powi(b as i32 - 1);
            float_to_int(to_f64(x, a), -end, end)
        }
        (op::CONVERT_U_TO_F, Num::Int(_), Num::Float(b)) => int_to_float(x, false, b),
        (op::CONVERT_S_TO_F, Num::Int(a), Num::Float(b)) => {
            let x = sign_extend(x, a);
            int_to_float(x.unsigned_abs(), x < 0, b)
        }
        _ => return None,
    };
    Some(y & to.mask())
}

/// Towards 0, a NaN to 0, and to the nearer end of `low..end` from outside.
fn float_to_int(x: f64, low: f64, end: f64) -> u64 {
    if x.is_nan() {
        0
    } else if low < 0.0 {
        if x >= end { (end as i128 - 1) as u64 } else { x.max(low) as i64 as u64 }
    } else if x >= end {
        (end as u128 - 1) as u64
    } else {
        x as u64
    }
}

/// Rounded once: past 53 bits the lowest ones only have to say that something is there.
fn int_to_float(x: u64, negative: bool, bits: u32) -> u64 {
    let y = if bits == 64 || x >> 53 == 0 { x as f64 } else { (x >> 11 | u64::from(x & 0x7ff != 0)) as f64 * 2048.0 };
    from_f64(if negative { -y } else { y }, bits)
}

/// Two operands of the number `from`.
pub fn binary(code: u16, from: Num, to: Num, x: u64, y: u64, flush: bool) -> Option<u64> {
    let z = match from {
        Num::Bool => match code {
            op::LOGICAL_AND => x & y,
            op::LOGICAL_OR => x | y,
            op::LOGICAL_EQUAL => u64::from(x == y),
            op::LOGICAL_NOT_EQUAL => x ^ y,
            _ => return None,
        },
        Num::Int(bits) => int_binary(code, bits, x, y)?,
        Num::Float(bits) => {
            let [x, y] = [x, y].map(|v| to_f64(flushed(v, from, flush && computes(code)), bits));
            match code {
                op::F_ADD => flushed(from_f64(x + y, bits), to, flush),
                op::F_SUB => flushed(from_f64(x - y, bits), to, flush),
                op::F_MUL => flushed(from_f64(x * y, bits), to, flush),
                op::F_DIV => flushed(from_f64(x / y, bits), to, flush),
                _ => u64::from(compare(code, x, y)?),
            }
        }
    };
    Some(z & to.mask())
}

fn int_binary(code: u16, bits: u32, x: u64, y: u64) -> Option<u64> {
    let (sx, sy) = (sign_extend(x, bits), sign_extend(y, bits));
    let by = y as u32 & (bits - 1);
    Some(match code {
        op::I_ADD => x.wrapping_add(y),
        op::I_SUB => x.wrapping_sub(y),
        op::I_MUL => x.wrapping_mul(y),
        op::U_DIV => x.checked_div(y).unwrap_or(u64::MAX),
        op::U_MOD => x.checked_rem(y).unwrap_or(u64::MAX),
        op::SHIFT_LEFT_LOGICAL => x << by,
        op::SHIFT_RIGHT_LOGICAL => x >> by,
        op::SHIFT_RIGHT_ARITHMETIC => (sx >> by) as u64,
        op::BITWISE_AND => x & y,
        op::BITWISE_OR => x | y,
        op::BITWISE_XOR => x ^ y,
        op::I_EQUAL => u64::from(x == y),
        op::I_NOT_EQUAL => u64::from(x != y),
        op::U_LESS_THAN => u64::from(x < y),
        op::U_LESS_THAN_EQUAL => u64::from(x <= y),
        op::U_GREATER_THAN => u64::from(x > y),
        op::U_GREATER_THAN_EQUAL => u64::from(x >= y),
        op::S_LESS_THAN => u64::from(sx < sy),
        op::S_LESS_THAN_EQUAL => u64::from(sx <= sy),
        op::S_GREATER_THAN => u64::from(sx > sy),
        op::S_GREATER_THAN_EQUAL => u64::from(sx >= sy),
        _ => return None,
    })
}

fn compare(code: u16, x: f64, y: f64) -> Option<bool> {
    if x.is_nan() || y.is_nan() {
        // The unordered form of each comparison is the odd one of its pair.
        return (op::F_ORD_EQUAL..=op::F_UNORD_GREATER_THAN_EQUAL).contains(&code).then_some(code & 1 == 1);
    }
    Some(match code {
        op::F_ORD_EQUAL | op::F_UNORD_EQUAL => x == y,
        op::F_ORD_NOT_EQUAL | op::F_UNORD_NOT_EQUAL => x != y,
        op::F_ORD_LESS_THAN | op::F_UNORD_LESS_THAN => x < y,
        op::F_ORD_GREATER_THAN | op::F_UNORD_GREATER_THAN => x > y,
        op::F_ORD_LESS_THAN_EQUAL | op::F_UNORD_LESS_THAN_EQUAL => x <= y,
        op::F_ORD_GREATER_THAN_EQUAL | op::F_UNORD_GREATER_THAN_EQUAL => x >= y,
        _ => return None,
    })
}

/// The low and high half of a widened product, or the sum and its carry, or the difference and its borrow.
pub fn pair(code: u16, bits: u32, x: u64, y: u64) -> Option<[u64; 2]> {
    let mask = Num::Int(bits).mask();
    let split = |wide: u128| [wide as u64 & mask, (wide >> bits) as u64 & mask];
    Some(match code {
        op::U_MUL_EXTENDED => split(u128::from(x) * u128::from(y)),
        op::S_MUL_EXTENDED => split((i128::from(sign_extend(x, bits)) * i128::from(sign_extend(y, bits))) as u128),
        op::I_ADD_CARRY => split(u128::from(x) + u128::from(y)),
        op::I_SUB_BORROW => [x.wrapping_sub(y) & mask, u64::from(x < y)],
        _ => return None,
    })
}

const fn ones(count: u64) -> u64 {
    if count >= 64 { u64::MAX } else { (1 << count) - 1 }
}

pub fn bits_insert(base: u64, insert: u64, at: u64, count: u64, bits: u32) -> u64 {
    let mask = ones(count).checked_shl(at as u32).unwrap_or(0);
    (base & !mask | insert.checked_shl(at as u32).unwrap_or(0) & mask) & Num::Int(bits).mask()
}

pub fn bits_extract(base: u64, at: u64, count: u64, signed: bool, bits: u32) -> u64 {
    let part = base.checked_shr(at as u32).unwrap_or(0) & ones(count);
    let part = if signed && (1..=64).contains(&count) { sign_extend(part, count as u32) as u64 } else { part };
    part & Num::Int(bits).mask()
}

/// An extended instruction that gives each number of its result from the same place of its operands.
pub fn extended(number: u32, num: Num, x: &[u64], flush: bool) -> Option<u64> {
    let arity = match number {
        glsl_op::F_CLAMP | glsl_op::N_CLAMP | glsl_op::U_CLAMP | glsl_op::S_CLAMP | glsl_op::FMA => 3,
        glsl_op::POW | glsl_op::LDEXP | glsl_op::F_MIN..=glsl_op::S_MAX | glsl_op::N_MIN | glsl_op::N_MAX => 2,
        _ => 1,
    };
    if x.len() != arity {
        return None;
    }
    match num {
        Num::Bool => None,
        Num::Int(bits) => int_extended(number, bits, x).map(|y| y & num.mask()),
        Num::Float(_) if number == glsl_op::F_ABS => Some(x[0] & num.mask() >> 1),
        Num::Float(bits) => {
            let mut v = [0; 3];
            for (to, &from) in v.iter_mut().zip(x) {
                *to = flushed(from, num, flush);
            }
            if number == glsl_op::LDEXP {
                v[1] = x[1];
            }
            float_extended(number, bits, &v[..arity]).map(|y| flushed(y, num, flush))
        }
    }
}

fn int_extended(number: u32, bits: u32, x: &[u64]) -> Option<u64> {
    let s = |i: usize| sign_extend(x[i], bits);
    let highest = |x: u64| if x == 0 { u64::MAX } else { u64::from(63 - x.leading_zeros()) };
    Some(match number {
        glsl_op::S_ABS => s(0).unsigned_abs(),
        glsl_op::S_SIGN => s(0).signum() as u64,
        glsl_op::U_MIN => x[0].min(x[1]),
        glsl_op::U_MAX => x[0].max(x[1]),
        glsl_op::S_MIN => s(0).min(s(1)) as u64,
        glsl_op::S_MAX => s(0).max(s(1)) as u64,
        glsl_op::U_CLAMP => x[0].max(x[1]).min(x[2]),
        glsl_op::S_CLAMP => s(0).max(s(1)).min(s(2)) as u64,
        glsl_op::FIND_I_LSB if x[0] == 0 => u64::MAX,
        glsl_op::FIND_I_LSB => u64::from(x[0].trailing_zeros()),
        glsl_op::FIND_U_MSB => highest(x[0]),
        glsl_op::FIND_S_MSB => highest((if s(0) < 0 { !s(0) } else { s(0) }) as u64),
        _ => return None,
    })
}

fn float_extended(number: u32, bits: u32, x: &[u64]) -> Option<u64> {
    let f = |i: usize| to_f64(x[i], bits);
    let y = match number {
        glsl_op::F_MIN | glsl_op::N_MIN => return Some(float::min(x[0], x[1], bits)),
        glsl_op::F_MAX | glsl_op::N_MAX => return Some(float::max(x[0], x[1], bits)),
        glsl_op::F_CLAMP | glsl_op::N_CLAMP => return Some(float::min(float::max(x[0], x[1], bits), x[2], bits)),
        glsl_op::FMA => return Some(float::fma(x[0], x[1], x[2], bits)),
        glsl_op::LDEXP => float::ldexp(f(0), sign_extend(x[1], 32) as i32),
        glsl_op::ROUND_EVEN => f(0).round_ties_even(),
        glsl_op::TRUNC => f(0).trunc(),
        glsl_op::FLOOR => f(0).floor(),
        glsl_op::CEIL => f(0).ceil(),
        glsl_op::FRACT => f(0) - f(0).floor(),
        glsl_op::F_SIGN if f(0) == 0.0 || f(0).is_nan() => f(0),
        glsl_op::F_SIGN => f(0).signum(),
        glsl_op::SIN => f(0).sin(),
        glsl_op::COS => f(0).cos(),
        glsl_op::POW => f(0).powf(f(1)),
        glsl_op::EXP2 => f(0).exp2(),
        glsl_op::LOG2 => f(0).log2(),
        glsl_op::SQRT => f(0).sqrt(),
        glsl_op::INVERSE_SQRT => 1.0 / f(0).sqrt(),
        _ => return None,
    };
    Some(from_f64(y, bits))
}

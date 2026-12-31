//! Float arithmetic of 16, 32 and 64 bits on their bits, rounded to nearest even. Every NaN that comes out is the one
//! quiet NaN, since the order of operands would otherwise pick between two.
//!
//! A sum, product, quotient or square root made in f64 and then rounded to f32 or f16 is the correctly rounded one:
//! 53 bits are more than twice 24 plus 2.

const NAN16: u64 = 0x7e00;
const NAN32: u64 = 0x7fc0_0000;
const NAN64: u64 = 0x7ff8_0000_0000_0000;

pub fn to_f64(bits: u64, width: u32) -> f64 {
    match width {
        16 => half_to_f64(bits),
        32 => f64::from(f32::from_bits(bits as u32)),
        _ => f64::from_bits(bits),
    }
}

pub fn from_f64(x: f64, width: u32) -> u64 {
    match width {
        16 => f64_to_half(x),
        32 if x.is_nan() => NAN32,
        32 => u64::from((x as f32).to_bits()),
        _ if x.is_nan() => NAN64,
        _ => x.to_bits(),
    }
}

fn half_to_f64(bits: u64) -> f64 {
    let (exponent, mantissa) = (bits >> 10 & 0x1f, (bits & 0x3ff) as f64);
    let x = match exponent {
        0 => mantissa * 2f64.powi(-24),
        0x1f if mantissa == 0.0 => f64::INFINITY,
        0x1f => return f64::NAN,
        e => (1024.0 + mantissa) * 2f64.powi(e as i32 - 25),
    };
    if bits & 0x8000 != 0 { -x } else { x }
}

fn f64_to_half(x: f64) -> u64 {
    if x.is_nan() {
        return NAN16;
    }
    let sign = u64::from(x.is_sign_negative()) << 15;
    let x = x.abs();
    // The step between two halves around x; from 65520 on the next one is infinity.
    let magnitude = if x >= 65520.0 {
        0x7c00
    } else if x < 2f64.powi(-14) {
        (x * 2f64.powi(24)).round_ties_even() as u64
    } else {
        let exponent = (x.to_bits() >> 52) as i32 - 1023;
        let steps = (x * 2f64.powi(10 - exponent)).round_ties_even() as u64;
        ((exponent + 14) as u64) * 1024 + steps
    };
    sign | magnitude
}

pub fn is_nan(bits: u64, width: u32) -> bool {
    to_f64(bits, width).is_nan()
}

/// A denormal f32 as the zero of its sign.
pub const fn flush32(bits: u64) -> u64 {
    if bits & 0x7f80_0000 == 0 { bits & 0x8000_0000 } else { bits }
}

/// The smaller one, the number if the other is a NaN, and -0 before 0.
pub fn min(a: u64, b: u64, width: u32) -> u64 {
    pick(a, b, width, |x, y| x < y || (x == y && x.is_sign_negative()))
}

pub fn max(a: u64, b: u64, width: u32) -> u64 {
    pick(a, b, width, |x, y| x > y || (x == y && x.is_sign_positive()))
}

fn pick(a: u64, b: u64, width: u32, first: impl Fn(f64, f64) -> bool) -> u64 {
    let (x, y) = (to_f64(a, width), to_f64(b, width));
    match (x.is_nan(), y.is_nan()) {
        (true, true) => from_f64(f64::NAN, width),
        (true, false) => b,
        (false, true) => a,
        (false, false) if first(x, y) => a,
        _ => b,
    }
}

/// `a * b + c`, rounded once.
pub fn fma(a: u64, b: u64, c: u64, width: u32) -> u64 {
    let [x, y, z] = [a, b, c].map(|v| to_f64(v, width));
    if width == 64 {
        return from_f64(x.mul_add(y, z), 64);
    }
    // The product is exact in f64; the sum is rounded to odd, so that the last rounding is the only one.
    let product = x * y;
    let sum = product + z;
    if !sum.is_finite() {
        return from_f64(sum, width);
    }
    let part = sum - product;
    let lost = (product - (sum - part)) + (z - part);
    let odd = if lost != 0.0 && sum.to_bits() & 1 == 0 {
        f64::from_bits(if sum.is_sign_negative() == (lost < 0.0) { sum.to_bits() + 1 } else { sum.to_bits() - 1 })
    } else {
        sum
    };
    from_f64(odd, width)
}

/// `x * 2^e`, rounded once.
pub fn ldexp(x: f64, e: i32) -> f64 {
    let (part, own) = frexp(x);
    if part == 0.0 || !part.is_finite() {
        return x;
    }
    match own.saturating_add(e) {
        e if e > 1024 => part * f64::INFINITY,
        e if e >= -1021 => part * 2.0 * 2f64.powi(e - 1),
        // Exact down to the last step, which rounds into the denormals.
        e => part * 2f64.powi(-1000) * 2f64.powi(e.max(-1100) + 1000),
    }
}

/// The part in [0.5, 1) and the exponent.
pub fn frexp(x: f64) -> (f64, i32) {
    if x == 0.0 || !x.is_finite() {
        return (x, 0);
    }
    let (x, lift) = if x.abs() < f64::MIN_POSITIVE { (x * 2f64.powi(64), 64) } else { (x, 0) };
    let exponent = (x.to_bits() >> 52 & 0x7ff) as i32 - 1022;
    (f64::from_bits(x.to_bits() & !(0x7ff << 52) | 1022 << 52), exponent - lift)
}

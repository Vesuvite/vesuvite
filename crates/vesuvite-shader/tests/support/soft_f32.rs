//! Integer-only binary32 reference: round-to-nearest-even, subnormals kept, every NaN canonical.
pub(crate) const SIGN: u32 = 0x8000_0000;
pub(crate) const INF: u32 = 0x7F80_0000;
pub(crate) const QNAN: u32 = 0x7FC0_0000;
const ONE: u32 = 0x3F80_0000;
/// Exponent gap past which the smaller addend only acts as a sticky bit.
const STICKY_GAP: i32 = 75;

pub(crate) fn is_nan(x: u32) -> bool {
    x & !SIGN > INF
}

pub(crate) fn is_zero(x: u32) -> bool {
    x & !SIGN == 0
}

pub(crate) fn is_subnormal(x: u32) -> bool {
    x & INF == 0 && !is_zero(x)
}

/// A subnormal becomes the zero of its sign.
pub(crate) fn ftz(x: u32) -> u32 {
    if is_subnormal(x) { x & SIGN } else { x }
}

fn is_inf(x: u32) -> bool {
    x & !SIGN == INF
}

/// `(-1)^neg * mant * 2^exp`.
#[derive(Clone, Copy)]
struct Exact {
    neg: bool,
    mant: u128,
    exp: i32,
}

fn unpack(x: u32) -> Exact {
    let biased = (x >> 23 & 0xFF) as i32;
    let hidden = u32::from(biased != 0) << 23;
    Exact { neg: x & SIGN != 0, mant: u128::from(x & 0x007F_FFFF | hidden), exp: biased.max(1) - 150 }
}

fn round(x: Exact) -> u32 {
    let sign = u32::from(x.neg) << 31;
    if x.mant == 0 {
        return sign;
    }
    let width = 128 - x.mant.leading_zeros() as i32;
    let lsb = (x.exp + width - 24).max(-149);
    let shift = lsb - x.exp;
    let q = if shift <= 0 {
        x.mant << -shift
    } else if shift >= 127 {
        0
    } else {
        let (q, rest, half) = (x.mant >> shift, x.mant & ((1 << shift) - 1), 1u128 << (shift - 1));
        q + u128::from(rest > half || rest == half && q & 1 == 1)
    };
    let q = q as u32;
    if q < 1 << 23 {
        return sign | q;
    }
    let bits = i64::from(lsb + 150) * (1 << 23) + i64::from(q - (1 << 23));
    sign | if bits >= i64::from(INF) { INF } else { bits as u32 }
}

/// The rounded sum of two finite values; an exact cancellation is `+0`.
fn round_sum(x: Exact, y: Exact) -> u32 {
    if x.mant == 0 && y.mant == 0 {
        return if x.neg && y.neg { SIGN } else { 0 };
    }
    let (hi, lo) = if y.mant == 0 || x.mant != 0 && x.exp >= y.exp { (x, y) } else { (y, x) };
    let gap = if lo.mant == 0 { 0 } else { (hi.exp - lo.exp).min(STICKY_GAP + 1) };
    let (hi_mant, lo_mant) = (hi.mant << gap, if gap > STICKY_GAP { 1 } else { lo.mant });
    let signed = |m: u128, neg: bool| if neg { -(m as i128) } else { m as i128 };
    let sum = signed(hi_mant, hi.neg) + signed(lo_mant, lo.neg);
    round(Exact { neg: sum < 0, mant: sum.unsigned_abs(), exp: hi.exp - gap })
}

fn product(a: u32, b: u32) -> Exact {
    let (x, y) = (unpack(a), unpack(b));
    Exact { neg: x.neg != y.neg, mant: x.mant * y.mant, exp: x.exp + y.exp }
}

pub(crate) fn mul(a: u32, b: u32) -> u32 {
    if is_nan(a) || is_nan(b) || is_inf(a) && is_zero(b) || is_zero(a) && is_inf(b) {
        QNAN
    } else if is_inf(a) || is_inf(b) {
        (a ^ b) & SIGN | INF
    } else {
        round(product(a, b))
    }
}

pub(crate) fn add(a: u32, b: u32) -> u32 {
    if is_nan(a) || is_nan(b) || is_inf(a) && is_inf(b) && a != b {
        QNAN
    } else if is_inf(a) {
        a
    } else if is_inf(b) {
        b
    } else {
        round_sum(unpack(a), unpack(b))
    }
}

/// `a * b + c` with one rounding.
pub(crate) fn fma(a: u32, b: u32, c: u32) -> u32 {
    let finite = |x: u32| x & INF != INF;
    match (finite(a) && finite(b), finite(c)) {
        (true, true) => round_sum(product(a, b), unpack(c)),
        (true, false) => add(0, c),
        (false, _) => add(mul(a, b), c),
    }
}

pub(crate) fn clamp01(x: u32, dx10_clamp: bool) -> u32 {
    if is_nan(x) {
        if dx10_clamp { 0 } else { x }
    } else if x & SIGN != 0 {
        0
    } else {
        x.min(ONE)
    }
}

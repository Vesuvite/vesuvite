//! Integer operations as the ISA defines them, written apart from the compiler's own folding.
use crate::v2::ir::{CmpOp, IntOp};

pub(super) fn low(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1 << bits) - 1 }
}

fn signed(x: u64, bits: u32) -> i64 {
    let up = 64 - bits.clamp(1, 64);
    ((x << up) as i64) >> up
}

fn compare(op: CmpOp, x: i128, y: i128) -> Option<bool> {
    Some(match op {
        CmpOp::False => false,
        CmpOp::True => true,
        CmpOp::Lt => x < y,
        CmpOp::Le => x <= y,
        CmpOp::Eq => x == y,
        CmpOp::Lg | CmpOp::Neq => x != y,
        CmpOp::Gt => x > y,
        CmpOp::Ge => x >= y,
        _ => return None,
    })
}

fn permute_bytes(high: u32, low: u32, select: u32) -> u32 {
    let bytes = u64::from(high) << 32 | u64::from(low);
    let sign = |bit: u32| if bytes >> bit & 1 != 0 { 0xff } else { 0 };
    (0..4).fold(0, |out, i| {
        let byte = match select >> (8 * i) & 0xff {
            s @ 0..=7 => (bytes >> (8 * s) & 0xff) as u32,
            s @ 8..=11 => sign(16 * (s - 8) + 15),
            12 => 0,
            _ => 0xff,
        };
        out | byte << (8 * i)
    })
}

/// `op` on operands `bits` wide; `None` for one the referee leaves uninterpreted.
pub(super) fn int(op: IntOp, a: &[u64], bits: u32) -> Option<u64> {
    let (x, y, z) = (a[0], a.get(1).copied().unwrap_or(0), a.get(2).copied().unwrap_or(0));
    let wide = |v: u64, s: bool| if s { i128::from(signed(v, bits)) } else { i128::from(v) };
    let bound = |v: i128, s: bool| {
        let (lo, hi) = if s { (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1) } else { (0, i128::from(low(bits))) };
        v.clamp(lo, hi) as u64
    };
    let field = |v: u64, s: bool| if s { signed(v, 24) } else { (v & 0xff_ffff) as i64 };
    let amount = (y & u64::from(bits - 1)) as u32;
    let narrow = bits == 32;
    let out = match op {
        IntOp::Add => x.wrapping_add(y),
        IntOp::Sub => x.wrapping_sub(y),
        IntOp::AddCarry => x.wrapping_add(y).wrapping_add(z & 1),
        IntOp::SubBorrow => x.wrapping_sub(y).wrapping_sub(z & 1),
        IntOp::CarryOut => return Some(u64::from(u128::from(x) + u128::from(y) > u128::from(low(bits)))),
        IntOp::CarryOutWith => return Some(u64::from(u128::from(x) + u128::from(y) + u128::from(z & 1) > u128::from(low(bits)))),
        IntOp::BorrowOut => return Some(u64::from(x < y)),
        IntOp::BorrowOutWith => return Some(u64::from(u128::from(x) < u128::from(y) + u128::from(z & 1))),
        IntOp::AddSat { signed } => bound(wide(x, signed) + wide(y, signed), signed),
        IntOp::SubSat { signed } => bound(wide(x, signed) - wide(y, signed), signed),
        IntOp::Mul => x.wrapping_mul(y),
        IntOp::MulHi { signed } => (wide(x, signed).wrapping_mul(wide(y, signed)) >> bits) as u64,
        IntOp::Mul24 { signed } => field(x, signed).wrapping_mul(field(y, signed)) as u64,
        IntOp::MulHi24 { signed } => (field(x, signed).wrapping_mul(field(y, signed)) >> 32) as u64,
        IntOp::Mad24 { signed } => (field(x, signed).wrapping_mul(field(y, signed)) as u64).wrapping_add(z),
        IntOp::Mad64 { signed } => return Some((wide(x, signed).wrapping_mul(wide(y, signed)) as u64).wrapping_add(z)),
        IntOp::Min { signed } => wide(x, signed).min(wide(y, signed)) as u64,
        IntOp::Max { signed } => wide(x, signed).max(wide(y, signed)) as u64,
        IntOp::Min3 { signed } => wide(x, signed).min(wide(y, signed)).min(wide(z, signed)) as u64,
        IntOp::Max3 { signed } => wide(x, signed).max(wide(y, signed)).max(wide(z, signed)) as u64,
        IntOp::Med3 { signed } => {
            let mut v = [wide(x, signed), wide(y, signed), wide(z, signed)];
            v.sort_unstable();
            v[1] as u64
        }
        IntOp::And => x & y,
        IntOp::Or => x | y,
        IntOp::Xor => x ^ y,
        IntOp::Not => !x,
        IntOp::AndN2 => x & !y,
        IntOp::OrN2 => x | !y,
        IntOp::Nand => !(x & y),
        IntOp::Nor => !(x | y),
        IntOp::Xnor => !(x ^ y),
        IntOp::Shl => x << amount,
        IntOp::Lshr => x >> amount,
        IntOp::Ashr => (signed(x, bits) >> amount) as u64,
        IntOp::SignExtend { from } => signed(x, u32::from(from)) as u64,
        IntOp::Cmp { op, signed } => return compare(op, wide(x, signed), wide(y, signed)).map(u64::from),
        IntOp::PopCount => u64::from(x.count_ones()),
        IntOp::FindLsb => if x == 0 { u64::MAX } else { u64::from(x.trailing_zeros()) },
        IntOp::FindMsb { signed } => {
            let v = if signed && wide(x, true) < 0 { !x & low(bits) } else { x };
            if v == 0 { u64::MAX } else { u64::from(63 - v.leading_zeros()) }
        }
        IntOp::BitReverse => x.reverse_bits() >> (64 - bits),
        IntOp::Bfe { signed: s } if narrow => {
            let (at, width) = (amount, (z & 31) as u32);
            let v = if s { (signed(x, 32) >> at) as u64 } else { x >> at };
            match width {
                0 => 0,
                _ if s => signed(v, width) as u64,
                _ => v & low(width),
            }
        }
        IntOp::Bfi => x & y | !x & z,
        IntOp::Bfm if narrow => low((x & 31) as u32) << amount,
        IntOp::AlignBit if narrow => (x << 32 | y) >> (z & 31),
        IntOp::AlignByte if narrow => (x << 32 | y) >> (8 * (z & 3)),
        IntOp::Perm if narrow => u64::from(permute_bytes(x as u32, y as u32, z as u32)),
        _ => return None,
    };
    Some(out & low(bits))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integers_follow_the_isa_at_their_edges() {
        let i = |op, a: &[u64]| int(op, a, 32).unwrap();
        assert_eq!(i(IntOp::Shl, &[1, 33]), 2, "the amount is taken modulo the width");
        assert_eq!(i(IntOp::Bfe { signed: true }, &[0x80, 4, 4]), 0xffff_fff8);
        assert_eq!(i(IntOp::Bfe { signed: false }, &[u64::from(u32::MAX), 28, 8]), 0xf);
        assert_eq!(i(IntOp::Bfm, &[4, 8]), 0xf00);
        assert_eq!(i(IntOp::MulHi { signed: true }, &[u64::from(u32::MAX), 2]), u64::from(u32::MAX));
        assert_eq!(i(IntOp::FindMsb { signed: true }, &[u64::from(u32::MAX)]), u64::from(u32::MAX));
        assert_eq!(i(IntOp::CarryOutWith, &[u64::from(u32::MAX), 0, 1]), 1);
        assert_eq!(i(IntOp::Med3 { signed: true }, &[5, u64::from(u32::MAX), 2]), 2);
        assert_eq!(i(IntOp::Perm, &[0x8000_0000, 0x1122_3344, 0x0c0b_0700]), 0x00ff_8044);
        assert_eq!(int(IntOp::Lerp, &[1, 2, 3], 32), None);
    }
}

//! Subgroup instructions of a subgroup in which one lane runs. A value asked of another lane is the lane's own.
use super::module::Num;
use vesuvite_shader::emit_spirv::types::{group_op, op};

/// The identity of a reduction, which is what an exclusive scan gives the only lane.
fn identity(code: u16, num: Num) -> u64 {
    let ones = num.mask();
    let sign = 1 << (num.bits() - 1);
    match code {
        op::GROUP_NON_UNIFORM_I_MUL | op::GROUP_NON_UNIFORM_LOGICAL_AND => 1,
        op::GROUP_NON_UNIFORM_F_MUL => super::float::from_f64(1.0, num.bits()),
        op::GROUP_NON_UNIFORM_S_MIN => ones ^ sign,
        op::GROUP_NON_UNIFORM_S_MAX => sign,
        op::GROUP_NON_UNIFORM_U_MIN | op::GROUP_NON_UNIFORM_BITWISE_AND => ones,
        op::GROUP_NON_UNIFORM_F_MIN => super::float::from_f64(f64::INFINITY, num.bits()),
        op::GROUP_NON_UNIFORM_F_MAX => super::float::from_f64(f64::NEG_INFINITY, num.bits()),
        _ => 0,
    }
}

/// `GroupNonUniform*` reductions and scans of one number.
pub(super) fn reduce(code: u16, kind: u32, num: Num, x: u64) -> Option<u64> {
    match kind {
        group_op::REDUCE | group_op::INCLUSIVE_SCAN | group_op::CLUSTERED_REDUCE => Some(x),
        group_op::EXCLUSIVE_SCAN => Some(identity(code, num)),
        _ => None,
    }
}

/// The ballot of the lane alone.
pub(super) fn ballot(lane: u32, vote: bool) -> [u64; 4] {
    let mut mask = [0; 4];
    mask[(lane / 32 & 3) as usize] = u64::from(vote) << (lane & 31);
    mask
}

pub(super) fn ballot_bit(ballot: &[u64], bit: u64) -> u64 {
    ballot.get((bit / 32) as usize).map_or(0, |word| word >> (bit & 31) & 1)
}

fn wide(ballot: &[u64]) -> u128 {
    ballot.iter().rev().fold(0, |wide, &word| wide << 32 | u128::from(word))
}

pub(super) fn bit_count(kind: u32, ballot: &[u64], lane: u32) -> Option<u64> {
    let below = (1u128 << (lane & 127)) - 1;
    let of = |mask: u128| Some(u64::from((wide(ballot) & mask).count_ones()));
    match kind {
        group_op::REDUCE => of(u128::MAX),
        group_op::INCLUSIVE_SCAN => of(below << 1 | 1),
        group_op::EXCLUSIVE_SCAN => of(below),
        _ => None,
    }
}

/// The lowest or highest lane of a ballot, ones for an empty one.
pub(super) fn find(ballot: &[u64], highest: bool) -> u64 {
    match wide(ballot) {
        0 => 0xffff_ffff,
        w if highest => u64::from(127 - w.leading_zeros()),
        w => u64::from(w.trailing_zeros()),
    }
}

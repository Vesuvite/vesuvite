use crate::v2::host::HostModule;
use crate::v2::ir::{FxMap, HostOp, IntOp, Op, SysValue, Ty, ValueId};

const MAX_DEPTH: u8 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) struct U32Range {
    pub lo: u32,
    pub hi: u32,
    pub possible_ones: u32,
}

impl U32Range {
    pub(super) const TOP: Self = Self { lo: 0, hi: u32::MAX, possible_ones: u32::MAX };

    pub(super) const fn exact(k: u32) -> Self {
        Self { lo: k, hi: k, possible_ones: k }
    }
}

pub(super) fn const_u32(host: &HostModule, v: ValueId) -> Option<u32> {
    let val = host.module.values.get(v.index())?;
    if val.ty == Ty::U32
        && val.guard.is_none()
        && let Op::Bits(k) = val.op
    {
        u32::try_from(k).ok()
    } else {
        None
    }
}

pub(in crate::v2) fn u32_range(host: &HostModule, v: ValueId) -> U32Range {
    let mut memo = FxMap::default();
    rec(host, v, MAX_DEPTH, &mut memo)
}

/// [`u32_range`] through longer chains: for what is asked of a read through a root view alone (`v2::root_reach`).
pub(in crate::v2) fn u32_range_far(host: &HostModule, v: ValueId) -> U32Range {
    rec(host, v, 4 * MAX_DEPTH, &mut FxMap::default())
}

fn fill_below(x: u32) -> u32 {
    if x == 0 { 0 } else { u32::MAX >> x.leading_zeros() }
}

fn low_zero_mask(po: u32) -> u32 {
    if po == 0 { 0 } else { u32::MAX << po.trailing_zeros() }
}

fn add_range(ra: U32Range, rb: U32Range) -> U32Range {
    if u64::from(ra.hi) + u64::from(rb.hi) <= u64::from(u32::MAX) {
        if ra.lo == ra.hi && rb.lo == rb.hi {
            U32Range::exact(ra.lo + rb.lo)
        } else {
            let hi = ra.hi + rb.hi;
            let po = fill_below(hi) & low_zero_mask(ra.possible_ones | rb.possible_ones);
            U32Range { lo: ra.lo + rb.lo, hi: hi.min(po), possible_ones: po }
        }
    } else {
        let po = low_zero_mask(ra.possible_ones | rb.possible_ones);
        U32Range { lo: 0, hi: po, possible_ones: po }
    }
}

fn mul_range(ra: U32Range, rb: U32Range) -> U32Range {
    let tz = ra
        .possible_ones
        .trailing_zeros()
        .saturating_add(rb.possible_ones.trailing_zeros());
    let tz_mask = if tz >= 32 { 0 } else { u32::MAX << tz };
    if u64::from(ra.hi) * u64::from(rb.hi) <= u64::from(u32::MAX) {
        if ra.lo == ra.hi && rb.lo == rb.hi {
            U32Range::exact(ra.lo * rb.lo)
        } else {
            let hi = ra.hi * rb.hi;
            let po = fill_below(hi) & tz_mask;
            U32Range { lo: ra.lo * rb.lo, hi: hi.min(po), possible_ones: po }
        }
    } else if tz >= 32 {
        U32Range::exact(0)
    } else {
        U32Range { lo: 0, hi: tz_mask, possible_ones: tz_mask }
    }
}

fn mask24_range(r: U32Range) -> U32Range {
    const M24: u32 = 0x00ff_ffff;
    if r.hi <= M24 {
        r
    } else {
        let po = r.possible_ones & M24;
        U32Range { lo: 0, hi: po, possible_ones: po }
    }
}

fn umin_range(ra: U32Range, rb: U32Range) -> U32Range {
    let hi = ra.hi.min(rb.hi);
    let po = (ra.possible_ones | rb.possible_ones) & fill_below(hi);
    U32Range { lo: ra.lo.min(rb.lo), hi: hi.min(po), possible_ones: po }
}

fn umax_range(ra: U32Range, rb: U32Range) -> U32Range {
    let hi = ra.hi.max(rb.hi);
    let po = (ra.possible_ones | rb.possible_ones) & fill_below(hi);
    U32Range { lo: ra.lo.max(rb.lo), hi: hi.min(po), possible_ones: po }
}

fn rec(
    host: &HostModule,
    v: ValueId,
    depth: u8,
    memo: &mut FxMap<ValueId, Option<U32Range>>,
) -> U32Range {
    if let Some(&cached) = memo.get(&v) {
        return cached.unwrap_or(U32Range::TOP);
    }
    if depth == 0 {
        return U32Range::TOP;
    }
    let Some(val) = host.module.values.get(v.index()) else {
        return U32Range::TOP;
    };
    if val.ty != Ty::U32 || val.guard.is_some() {
        return U32Range::TOP;
    }
    memo.insert(v, None);
    let res = match &val.op {
        Op::Bits(k) => u32::try_from(*k).map_or(U32Range::TOP, U32Range::exact),
        Op::Bitcast(src) => {
            if host.module.values.get(src.index()).is_some_and(|sv| sv.ty == Ty::U32) {
                rec(host, *src, depth - 1, memo)
            } else {
                U32Range::TOP
            }
        }
        Op::Select { yes, no, .. } => {
            let y = rec(host, *yes, depth - 1, memo);
            let n = rec(host, *no, depth - 1, memo);
            let hi = y.hi.max(n.hi);
            let po = (y.possible_ones | n.possible_ones) & fill_below(hi);
            U32Range { lo: y.lo.min(n.lo), hi: hi.min(po), possible_ones: po }
        }
        Op::Phi(arms) => {
            if arms.is_empty() || arms.iter().any(|&(_, a)| a == v) {
                U32Range::TOP
            } else {
                let mut lo = u32::MAX;
                let mut hi = 0u32;
                let mut po_raw = 0u32;
                for &(_, arm) in arms {
                    let r = rec(host, arm, depth - 1, memo);
                    lo = lo.min(r.lo);
                    hi = hi.max(r.hi);
                    po_raw |= r.possible_ones;
                }
                let po = po_raw & fill_below(hi);
                U32Range { lo, hi: hi.min(po), possible_ones: po }
            }
        }
        Op::Host(HostOp::LaneZero) => U32Range::exact(0),
        Op::Host(HostOp::SubgroupLocalId) => {
            let hi = host.width.lanes() - 1;
            U32Range { lo: 0, hi, possible_ones: fill_below(hi) }
        }
        Op::Host(HostOp::GuestLaneId { .. }) => {
            let hi = host.module.guest.lanes() - 1;
            U32Range { lo: 0, hi, possible_ones: fill_below(hi) }
        }
        Op::Host(HostOp::LogicalIndex { .. }) => host
            .module
            .workgroup_size
            .and_then(|wg| wg.into_iter().try_fold(1u32, u32::checked_mul))
            .filter(|&n| n > 0)
            .map_or(U32Range::TOP, |n| {
                let hi = n - 1;
                U32Range { lo: 0, hi, possible_ones: fill_below(hi) }
            }),
        Op::Sys(SysValue::WaveInGroup) => host
            .module
            .workgroup_size
            .and_then(|wg| wg.into_iter().try_fold(1u32, u32::checked_mul))
            .filter(|&n| n > 0)
            .map_or(U32Range::TOP, |n| {
                let hi = n.div_ceil(host.module.guest.lanes()).saturating_sub(1);
                U32Range { lo: 0, hi, possible_ones: fill_below(hi) }
            }),
        Op::Sys(SysValue::SampleId) => U32Range { lo: 0, hi: 15, possible_ones: 15 },
        Op::Sys(SysValue::LocalId(axis)) => host
            .module
            .workgroup_size
            .and_then(|wg| wg.get(usize::from(*axis)).copied())
            .filter(|&n| n > 0)
            .map_or(U32Range::TOP, |n| {
                let hi = n - 1;
                U32Range { lo: 0, hi, possible_ones: fill_below(hi) }
            }),
        // Whole words: what is cut from one has the range of the cut.
        Op::Host(HostOp::PushWord { .. } | HostOp::TableWord { .. } | HostOp::HeapWord { .. } | HostOp::HostBlockAddress { .. }) => U32Range::TOP,
        Op::Int(op, args) => match (op, args.as_slice()) {
            (IntOp::And, &[a, b]) => {
                let ra = rec(host, a, depth - 1, memo);
                let rb = rec(host, b, depth - 1, memo);
                if ra.lo == ra.hi && rb.lo == rb.hi {
                    U32Range::exact(ra.lo & rb.lo)
                } else {
                    let po_raw = ra.possible_ones & rb.possible_ones;
                    let hi = ra.hi.min(rb.hi).min(po_raw);
                    let po = po_raw & fill_below(hi);
                    U32Range { lo: 0, hi: hi.min(po), possible_ones: po }
                }
            }
            (IntOp::Or, &[a, b]) => {
                let ra = rec(host, a, depth - 1, memo);
                let rb = rec(host, b, depth - 1, memo);
                if ra.lo == ra.hi && rb.lo == rb.hi {
                    U32Range::exact(ra.lo | rb.lo)
                } else {
                    let po_raw = ra.possible_ones | rb.possible_ones;
                    let lo = ra.lo.max(rb.lo);
                    let hi = ra.hi.saturating_add(rb.hi).min(po_raw);
                    let po = po_raw & fill_below(hi);
                    U32Range { lo, hi: hi.min(po), possible_ones: po }
                }
            }
            (IntOp::Xor, &[a, b]) => {
                let ra = rec(host, a, depth - 1, memo);
                let rb = rec(host, b, depth - 1, memo);
                if ra.lo == ra.hi && rb.lo == rb.hi {
                    U32Range::exact(ra.lo ^ rb.lo)
                } else {
                    let po_raw = ra.possible_ones | rb.possible_ones;
                    let hi = ra.hi.saturating_add(rb.hi).min(po_raw);
                    let po = po_raw & fill_below(hi);
                    U32Range { lo: 0, hi: hi.min(po), possible_ones: po }
                }
            }
            (IntOp::Lshr, &[a, k]) => {
                if let Some(sh) = const_u32(host, k).filter(|&s| s < 32) {
                    let ra = rec(host, a, depth - 1, memo);
                    U32Range {
                        lo: ra.lo >> sh,
                        hi: ra.hi >> sh,
                        possible_ones: ra.possible_ones >> sh,
                    }
                } else {
                    U32Range::TOP
                }
            }
            (IntOp::Shl, &[a, k]) => {
                if let Some(sh) = const_u32(host, k).filter(|&s| s < 32) {
                    let ra = rec(host, a, depth - 1, memo);
                    let po = ra.possible_ones << sh;
                    if (u64::from(ra.hi) << sh) <= u64::from(u32::MAX) {
                        U32Range { lo: ra.lo << sh, hi: ra.hi << sh, possible_ones: po }
                    } else {
                        U32Range { lo: 0, hi: po, possible_ones: po }
                    }
                } else {
                    U32Range::TOP
                }
            }
            (IntOp::Min { signed: false }, &[a, b]) => {
                umin_range(rec(host, a, depth - 1, memo), rec(host, b, depth - 1, memo))
            }
            (IntOp::Max { signed: false }, &[a, b]) => {
                umax_range(rec(host, a, depth - 1, memo), rec(host, b, depth - 1, memo))
            }
            (IntOp::Min3 { signed: false }, &[a, b, c]) => {
                let ab = umin_range(rec(host, a, depth - 1, memo), rec(host, b, depth - 1, memo));
                umin_range(ab, rec(host, c, depth - 1, memo))
            }
            (IntOp::Max3 { signed: false }, &[a, b, c]) => {
                let ab = umax_range(rec(host, a, depth - 1, memo), rec(host, b, depth - 1, memo));
                umax_range(ab, rec(host, c, depth - 1, memo))
            }
            (IntOp::Med3 { signed: false }, &[a, b, c]) => {
                let (ra, rb, rc) = (
                    rec(host, a, depth - 1, memo),
                    rec(host, b, depth - 1, memo),
                    rec(host, c, depth - 1, memo),
                );
                let lo = ra.lo.min(rb.lo).min(rc.lo);
                let hi = ra.hi.max(rb.hi).min(rb.hi.max(rc.hi)).min(ra.hi.max(rc.hi));
                let po = (ra.possible_ones | rb.possible_ones | rc.possible_ones) & fill_below(hi);
                U32Range { lo, hi: hi.min(po), possible_ones: po }
            }
            (IntOp::Add, &[a, b]) => {
                add_range(rec(host, a, depth - 1, memo), rec(host, b, depth - 1, memo))
            }
            (IntOp::AddSat { signed: false }, &[a, b]) => {
                let ra = rec(host, a, depth - 1, memo);
                let rb = rec(host, b, depth - 1, memo);
                let hi = ra.hi.saturating_add(rb.hi);
                let po = fill_below(hi);
                U32Range { lo: ra.lo.saturating_add(rb.lo), hi, possible_ones: po }
            }
            (IntOp::Sub, &[a, b]) => {
                let ra = rec(host, a, depth - 1, memo);
                let rb = rec(host, b, depth - 1, memo);
                if ra.lo >= rb.hi {
                    if ra.lo == ra.hi && rb.lo == rb.hi {
                        U32Range::exact(ra.lo - rb.lo)
                    } else {
                        let hi = ra.hi - rb.lo;
                        let po = fill_below(hi) & low_zero_mask(ra.possible_ones | rb.possible_ones);
                        U32Range { lo: ra.lo - rb.hi, hi: hi.min(po), possible_ones: po }
                    }
                } else {
                    let po = low_zero_mask(ra.possible_ones | rb.possible_ones);
                    U32Range { lo: 0, hi: po, possible_ones: po }
                }
            }
            (IntOp::Mul, &[a, b]) => {
                mul_range(rec(host, a, depth - 1, memo), rec(host, b, depth - 1, memo))
            }
            (IntOp::Mul24 { signed: false }, &[a, b]) => {
                let ra = mask24_range(rec(host, a, depth - 1, memo));
                let rb = mask24_range(rec(host, b, depth - 1, memo));
                mul_range(ra, rb)
            }
            (IntOp::Mad24 { signed: false }, &[a, b, c]) => {
                let ra = mask24_range(rec(host, a, depth - 1, memo));
                let rb = mask24_range(rec(host, b, depth - 1, memo));
                let rc = rec(host, c, depth - 1, memo);
                add_range(mul_range(ra, rb), rc)
            }
            (IntOp::PopCount, _) => U32Range { lo: 0, hi: 32, possible_ones: 63 },
            (IntOp::Bfe { signed: false }, &[_, _, w]) => {
                if let Some(bits) = const_u32(host, w).filter(|&b| b <= 31) {
                    let mask = (1u32 << bits) - 1;
                    U32Range { lo: 0, hi: mask, possible_ones: mask }
                } else {
                    U32Range::TOP
                }
            }
            _ => U32Range::TOP,
        },
        _ => U32Range::TOP,
    };
    memo.insert(v, Some(res));
    res
}

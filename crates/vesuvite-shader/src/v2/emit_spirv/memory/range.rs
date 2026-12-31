use super::*;

/// Sound unsigned 32-bit `[lo, hi]` interval for `v`, falling back to `[0, u32::MAX]`.
fn u32_range(m: &Module, v: ValueId, depth: u8) -> (u64, u64) {
    const MAX: u64 = u32::MAX as u64;
    const ANY: (u64, u64) = (0, MAX);
    if depth == 0 {
        return ANY;
    }
    let val = &m.values[v.index()];
    if val.ty != Ty::U32 {
        return ANY;
    }
    let r = |x: ValueId| u32_range(m, x, depth - 1);
    match &val.op {
        Op::Bits(b) if *b <= MAX => (*b, *b),
        Op::Sys(SysValue::LocalId(axis)) => m
            .workgroup_size
            .and_then(|s| s.get(usize::from(*axis)).copied())
            .filter(|&n| n > 0)
            .map_or(ANY, |n| (0, u64::from(n - 1))),
        Op::Sys(SysValue::WaveInGroup) => m
            .workgroup_size
            .and_then(|s| s.into_iter().try_fold(1u32, u32::checked_mul))
            .filter(|&n| n > 0)
            .map_or(ANY, |n| (0, u64::from(n - 1))),
        Op::Bitcast(x) => r(*x),
        Op::Lane(LaneOp::ReadFirst, args) => match args.as_slice() {
            &[x] => r(x),
            _ => ANY,
        },
        Op::Select { yes, no, .. } => {
            let (ly, hy) = r(*yes);
            let (ln, hn) = r(*no);
            (ly.min(ln), hy.max(hn))
        }
        Op::Int(op, args) => match (op, args.as_slice()) {
            (IntOp::And, &[a, b]) => {
                let ((la, ha), (lb, hb)) = (r(a), r(b));
                if la == ha && lb == hb {
                    let c = la & lb;
                    (c, c)
                } else {
                    (0, ha.min(hb))
                }
            }
            (IntOp::AndN2, &[a, b]) => {
                let ((la, ha), (lb, hb)) = (r(a), r(b));
                if la == ha && lb == hb {
                    let c = la & (!lb & MAX);
                    (c, c)
                } else {
                    (0, ha)
                }
            }
            (IntOp::Or, &[a, b]) => {
                let ((la, ha), (lb, hb)) = (r(a), r(b));
                if la == ha && lb == hb {
                    let c = la | lb;
                    (c, c)
                } else {
                    let u = ha | hb;
                    let mask = if u == 0 { 0 } else { (1u64 << (64 - u.leading_zeros())) - 1 };
                    (la.max(lb), ha.saturating_add(hb).min(mask).min(MAX))
                }
            }
            (IntOp::Xor, &[a, b]) => {
                let ((la, ha), (lb, hb)) = (r(a), r(b));
                if la == ha && lb == hb {
                    let c = la ^ lb;
                    (c, c)
                } else {
                    let u = ha | hb;
                    let mask = if u == 0 { 0 } else { (1u64 << (64 - u.leading_zeros())) - 1 };
                    (0, ha.saturating_add(hb).min(mask).min(MAX))
                }
            }
            (IntOp::Lshr, &[a, s]) => {
                let ((la, ha), (ls, hs)) = (r(a), r(s));
                if hs < 32 { (la >> hs, ha >> ls) } else { (0, ha) }
            }
            (IntOp::Shl, &[a, s]) => {
                let ((la, ha), (ls, hs)) = (r(a), r(s));
                if hs < 32 && (ha << hs) <= MAX { (la << ls, ha << hs) } else { ANY }
            }
            (IntOp::Bfe { signed: false }, &[_, _, w]) => {
                let (_, hw) = r(w);
                if hw < 32 {
                    (0, if hw == 0 { 0 } else { (1u64 << hw) - 1 })
                } else {
                    ANY
                }
            }
            (IntOp::PopCount, _) => (0, 32),
            (IntOp::Add, &[a, b]) => {
                let ((la, ha), (lb, hb)) = (r(a), r(b));
                if ha + hb <= MAX { (la + lb, ha + hb) } else { ANY }
            }
            (IntOp::AddSat { signed: false }, &[a, b]) => {
                let ((la, ha), (lb, hb)) = (r(a), r(b));
                ((la + lb).min(MAX), (ha + hb).min(MAX))
            }
            (IntOp::Sub, &[a, b]) => {
                let ((la, ha), (lb, hb)) = (r(a), r(b));
                if la >= hb { (la - hb, ha - lb) } else { ANY }
            }
            (IntOp::SubSat { signed: false }, &[a, b]) => {
                let ((la, ha), (lb, hb)) = (r(a), r(b));
                (la.saturating_sub(hb), ha.saturating_sub(lb))
            }
            (IntOp::Mul, &[a, b]) => {
                let ((la, ha), (lb, hb)) = (r(a), r(b));
                if ha.checked_mul(hb).is_some_and(|p| p <= MAX) { (la * lb, ha * hb) } else { ANY }
            }
            (IntOp::Mul24 { signed: false }, &[a, b]) => {
                let ((la, ha), (lb, hb)) = (r(a), r(b));
                let (la, ha) = if ha <= 0xff_ffff { (la, ha) } else { (0, 0xff_ffff) };
                let (lb, hb) = if hb <= 0xff_ffff { (lb, hb) } else { (0, 0xff_ffff) };
                if ha.checked_mul(hb).is_some_and(|p| p <= MAX) { (la * lb, ha * hb) } else { ANY }
            }
            (IntOp::Mad24 { signed: false }, &[a, b, c]) => {
                let ((la, ha), (lb, hb), (lc, hc)) = (r(a), r(b), r(c));
                let (la, ha) = if ha <= 0xff_ffff { (la, ha) } else { (0, 0xff_ffff) };
                let (lb, hb) = if hb <= 0xff_ffff { (lb, hb) } else { (0, 0xff_ffff) };
                if ha.checked_mul(hb).and_then(|p| p.checked_add(hc)).is_some_and(|p| p <= MAX) {
                    (la * lb + lc, ha * hb + hc)
                } else {
                    ANY
                }
            }
            (IntOp::Min { signed: false }, &[a, b]) => {
                let ((la, ha), (lb, hb)) = (r(a), r(b));
                (la.min(lb), ha.min(hb))
            }
            (IntOp::Max { signed: false }, &[a, b]) => {
                let ((la, ha), (lb, hb)) = (r(a), r(b));
                (la.max(lb), ha.max(hb))
            }
            (IntOp::Min3 { signed: false }, &[a, b, c]) => {
                let ((la, ha), (lb, hb), (lc, hc)) = (r(a), r(b), r(c));
                (la.min(lb).min(lc), ha.min(hb).min(hc))
            }
            (IntOp::Max3 { signed: false }, &[a, b, c]) => {
                let ((la, ha), (lb, hb), (lc, hc)) = (r(a), r(b), r(c));
                (la.max(lb).max(lc), ha.max(hb).max(hc))
            }
            _ => ANY,
        },
        _ => ANY,
    }
}

/// Wrapping-free `[lo, hi]` byte range of `offset + soffset + constant`, or `None` if any step can carry or borrow.
pub(super) fn byte_offset_range(m: &Module, offset: Option<ValueId>, soffset: Option<ValueId>, constant: i32) -> Option<(u64, u64)> {
    let (lo_o, hi_o) = offset.map_or((0, 0), |v| u32_range(m, v, 8));
    let (lo_s, hi_s) = soffset.map_or((0, 0), |v| u32_range(m, v, 8));
    if hi_o + hi_s > u64::from(u32::MAX) {
        return None;
    }
    let lo = i128::from(lo_o) + i128::from(lo_s) + i128::from(constant);
    let hi = i128::from(hi_o) + i128::from(hi_s) + i128::from(constant);
    if lo < 0 || hi > i128::from(u32::MAX) {
        return None;
    }
    Some((lo as u64, hi as u64))
}

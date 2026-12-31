use super::*;

/// Bitmask of bits that `id` may ever set to 1 (conservative u32 upper bound).
fn nonzero_bits(m: &Module, id: ValueId, depth: u8) -> u64 {
    const ALL32: u64 = 0xffff_ffff;
    if depth == 0 {
        return ALL32;
    }
    let Some(v) = m.values.get(id.index()) else {
        return ALL32;
    };
    let mask_of_hi = |hi: u64| if hi == 0 { 0 } else { (1u64 << (64 - hi.leading_zeros())).saturating_sub(1) & ALL32 };
    if let Some((_, hi)) = value_range(m, id, depth.min(8)) {
        let bound = mask_of_hi(hi);
        if let Op::Int(IntOp::Shl, args) = &v.op
            && let [x, k] = args.as_slice()
            && let Some(Op::Bits(s)) = m.values.get(k.index()).map(|v| &v.op)
            && *s < 32
        {
            return ((nonzero_bits(m, *x, depth - 1) << *s) & ALL32) & bound;
        }
        return bound;
    }
    match &v.op {
        Op::Bits(c) => c & ALL32,
        Op::Bitcast(x) => nonzero_bits(m, *x, depth - 1),
        Op::Int(IntOp::Shl, args) => match args.as_slice() {
            [x, k] => match m.values.get(k.index()).map(|v| &v.op) {
                Some(Op::Bits(s)) if *s < 32 => (nonzero_bits(m, *x, depth - 1) << *s) & ALL32,
                _ => ALL32,
            },
            _ => ALL32,
        },
        Op::Int(IntOp::Lshr, args) => match args.as_slice() {
            [x, k] => match m.values.get(k.index()).map(|v| &v.op) {
                Some(Op::Bits(s)) if *s < 32 => nonzero_bits(m, *x, depth - 1) >> *s,
                _ => ALL32,
            },
            _ => ALL32,
        },
        Op::Int(IntOp::And, args) => match args.as_slice() {
            [x, y] => nonzero_bits(m, *x, depth - 1) & nonzero_bits(m, *y, depth - 1),
            _ => ALL32,
        },
        Op::Int(IntOp::Or, args) => match args.as_slice() {
            [x, y] => nonzero_bits(m, *x, depth - 1) | nonzero_bits(m, *y, depth - 1),
            _ => ALL32,
        },
        _ => ALL32,
    }
}

#[derive(Clone, Copy)]
pub(super) struct Affine {
    pub(super) base: Option<ValueId>,
    pub(super) strides: [u64; 3],
    pub(super) constant: u64,
    pub(super) wave_lane: bool,
}

impl Affine {
    pub(super) fn max_lane_span(&self, dims: [u64; 3], guest_lanes: u64) -> Option<u64> {
        let mut total = self.constant;
        let used = if self.wave_lane { [guest_lanes, 1, 1] } else { dims };
        for d in 0..3 {
            let term = self.strides[d].checked_mul(used[d].saturating_sub(1))?;
            total = total.checked_add(term)?;
        }
        Some(total)
    }

    pub(super) fn has_lane(&self) -> bool {
        self.strides.iter().any(|&s| s != 0)
    }
}

pub(super) fn is_wave_uniform(m: &Module, id: ValueId, varying: Option<&[bool]>) -> bool {
    if let Some(v) = varying {
        return v.get(id.index()).is_some_and(|&x| !x);
    }
    let Some(v) = m.values.get(id.index()) else {
        return false;
    };
    v.guard.is_none()
        && (wave_scalar(&v.op)
            || matches!(
                &v.op,
                Op::Bits(_)
                    | Op::Input(Input::UserSgpr(_))
                    | Op::Sys(SysValue::WorkgroupId(_) | SysValue::GroupInfo | SysValue::WaveInGroup)
            ))
}

/// Every lane of a guest wave that performs `a` once uses the same view; an access without a descriptor names its memory by address alone.
pub(super) fn one_descriptor(m: &Module, a: &MemAccess, varying: Option<&[bool]>) -> bool {
    a.descriptor.is_none_or(|d| is_wave_uniform(m, d, varying))
}

/// Decompose `id` into an affine function of `LocalId(0..3)` (or `own_lane`) plus an optional wave-uniform `base`.
pub(super) fn linear(
    m: &Module,
    id: ValueId,
    dims: [u64; 3],
    access_lanes: ValueId,
    varying: Option<&[bool]>,
    depth: u8,
) -> Option<Affine> {
    linear_inner(m, id, dims, access_lanes, varying, false, depth)
}

fn linear_inner(
    m: &Module,
    id: ValueId,
    dims: [u64; 3],
    access_lanes: ValueId,
    varying: Option<&[bool]>,
    allow_unbounded_base: bool,
    depth: u8,
) -> Option<Affine> {
    if depth == 0 {
        return None;
    }
    let guest_lanes = u64::from(m.guest.lanes());
    let constant = |x: ValueId| match m.values.get(x.index()).map(|v| &v.op) {
        Some(Op::Bits(c)) if *c < (1 << 32) => Some(*c),
        _ => None,
    };
    let v = m.values.get(id.index())?;
    let peel_lane_select = |condition: ValueId| -> Option<bool> {
        match &m.values.get(condition.index())?.op {
            Op::Mask(MaskOp::LaneBit, a) => {
                let &[mask] = a.as_slice() else { return None };
                mask_sub(m, access_lanes, mask).then_some(true)
            }
            Op::Int(IntOp::Not, a) if m.values[condition.index()].ty == Ty::BOOL => {
                let &[inner] = a.as_slice() else { return None };
                let Op::Mask(MaskOp::LaneBit, b) = &m.values.get(inner.index())?.op else { return None };
                let &[mask] = b.as_slice() else { return None };
                mask_sub(m, access_lanes, mask).then_some(false)
            }
            _ => None,
        }
    };
    let scale = |mut a: Affine, factor: u64| -> Option<Affine> {
        if factor == 0 {
            return None;
        }
        if factor == 1 {
            return Some(a);
        }
        if a.base.is_some() {
            return None;
        }
        for s in &mut a.strides {
            *s = s.checked_mul(factor)?;
        }
        a.constant = a.constant.checked_mul(factor)?;
        (a.max_lane_span(dims, guest_lanes)? < (1 << 32)).then_some(a)
    };
    let combine_add = |x: ValueId, y: ValueId| -> Option<Affine> {
        let lx = linear_inner(m, x, dims, access_lanes, varying, allow_unbounded_base, depth - 1);
        let ly = linear_inner(m, y, dims, access_lanes, varying, allow_unbounded_base, depth - 1);
        match (lx, ly) {
            (Some(a), Some(b)) if a.wave_lane == b.wave_lane || !a.has_lane() || !b.has_lane() => {
                let base = match (a.base, b.base) {
                    (None, b) => b,
                    (a, None) => a,
                    (Some(_), Some(_)) => return None,
                };
                let wave_lane = if a.has_lane() { a.wave_lane } else { b.wave_lane };
                let strides = [
                    a.strides[0].checked_add(b.strides[0])?,
                    a.strides[1].checked_add(b.strides[1])?,
                    a.strides[2].checked_add(b.strides[2])?,
                ];
                let out = Affine {
                    base,
                    strides,
                    constant: a.constant.checked_add(b.constant)?,
                    wave_lane,
                };
                (out.max_lane_span(dims, guest_lanes)? < (1 << 32)).then_some(out)
            }
            (Some(mut a), None) if a.base.is_none() && a.has_lane() && is_wave_uniform(m, y, varying) => {
                let span = a.max_lane_span(dims, guest_lanes)?;
                if !allow_unbounded_base {
                    let (_, hi) = value_range(m, y, 10)?;
                    if hi.checked_add(span)? >= (1 << 32) {
                        return None;
                    }
                } else if span >= (1 << 32) {
                    return None;
                }
                a.base = Some(y);
                Some(a)
            }
            (None, Some(mut b)) if b.base.is_none() && b.has_lane() && is_wave_uniform(m, x, varying) => {
                let span = b.max_lane_span(dims, guest_lanes)?;
                if !allow_unbounded_base {
                    let (_, hi) = value_range(m, x, 10)?;
                    if hi.checked_add(span)? >= (1 << 32) {
                        return None;
                    }
                } else if span >= (1 << 32) {
                    return None;
                }
                b.base = Some(x);
                Some(b)
            }
            _ => None,
        }
    };
    if own_lane_under(m, id, Some(access_lanes)) {
        return Some(Affine { base: None, strides: [1, 0, 0], constant: 0, wave_lane: true });
    }
    match &v.op {
        Op::Bits(c) if *c < (1 << 32) => Some(Affine { base: None, strides: [0; 3], constant: *c, wave_lane: false }),
        Op::Sys(SysValue::LocalId(d)) if usize::from(*d) < 3 => {
            let mut strides = [0u64; 3];
            strides[usize::from(*d)] = 1;
            Some(Affine { base: None, strides, constant: 0, wave_lane: false })
        }
        Op::Bitcast(x) => linear_inner(m, *x, dims, access_lanes, varying, allow_unbounded_base, depth - 1),
        Op::Select { condition, yes, no } => match peel_lane_select(*condition) {
            Some(true) => linear_inner(m, *yes, dims, access_lanes, varying, allow_unbounded_base, depth - 1),
            Some(false) => linear_inner(m, *no, dims, access_lanes, varying, allow_unbounded_base, depth - 1),
            None => None,
        },
        Op::Int(IntOp::Shl, args) => {
            let [x, k] = args.as_slice() else { return None };
            let k = constant(*k).filter(|&k| k < 32)?;
            scale(linear_inner(m, *x, dims, access_lanes, varying, allow_unbounded_base, depth - 1)?, 1 << k)
        }
        Op::Int(IntOp::Mul, args) => {
            let [x, y] = args.as_slice() else { return None };
            let (x, c) = match (constant(*x), constant(*y)) {
                (None, Some(c)) => (*x, c),
                (Some(c), None) => (*y, c),
                _ => return None,
            };
            scale(linear_inner(m, x, dims, access_lanes, varying, allow_unbounded_base, depth - 1)?, c)
        }
        Op::Int(IntOp::Add, args) => {
            let [x, y] = args.as_slice() else { return None };
            combine_add(*x, *y)
        }
        Op::Int(IntOp::Or, args) => {
            let [x, y] = args.as_slice() else { return None };
            if nonzero_bits(m, *x, 8) & nonzero_bits(m, *y, 8) != 0 {
                return None;
            }
            combine_add(*x, *y)
        }
        Op::Int(IntOp::And, args) => {
            let [x, y] = args.as_slice() else { return None };
            let (val, mask) = match (constant(*x), constant(*y)) {
                (None, Some(c)) => (*x, c),
                (Some(c), None) => (*y, c),
                _ => return None,
            };
            let (_, hi) = value_range(m, val, 8)?;
            if mask & hi == hi && hi <= mask && (mask + 1).is_power_of_two() {
                linear_inner(m, val, dims, access_lanes, varying, allow_unbounded_base, depth - 1)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Match checkerboard coordinate `(base + (((LocalId(dim) << 1) | ((parity_base + LocalId(parity_dim)) & 1)) ^ xor_bit))`.
fn checkerboard_coord(
    m: &Module,
    mut id: ValueId,
    dims: [u64; 3],
    access_lanes: ValueId,
    varying: Option<&[bool]>,
) -> Option<CoordAxis> {
    let op = |x: ValueId| m.values.get(x.index()).map(|v| &v.op);
    let konst = |x: ValueId| match op(x) {
        Some(Op::Bits(c)) => Some(*c),
        _ => None,
    };
    let peel = |mut x: ValueId| -> ValueId {
        for _ in 0..8 {
            match op(x) {
                Some(Op::Bitcast(inner)) => x = *inner,
                Some(Op::Select { condition, yes, .. }) => match op(*condition) {
                    Some(Op::Mask(MaskOp::LaneBit, a))
                        if a.as_slice().first().is_some_and(|&mk| mask_sub(m, access_lanes, mk)) =>
                    {
                        x = *yes;
                    }
                    _ => break,
                },
                _ => break,
            }
        }
        x
    };
    id = peel(id);
    let mut base = None;
    if let Some(Op::Int(IntOp::Add, args)) = op(id)
        && let &[a, b] = args.as_slice()
    {
        if is_wave_uniform(m, a, varying) {
            base = Some(a);
            id = peel(b);
        } else if is_wave_uniform(m, b, varying) {
            base = Some(b);
            id = peel(a);
        }
    }
    let mut xor_bit = 0u64;
    if let Some(Op::Int(IntOp::Xor, args)) = op(id)
        && let &[a, b] = args.as_slice()
    {
        if konst(b) == Some(1) {
            xor_bit ^= 1;
            id = peel(a);
        } else if konst(a) == Some(1) {
            xor_bit ^= 1;
            id = peel(b);
        }
    }
    let (lhs, rhs) = match op(id) {
        Some(Op::Int(IntOp::Or | IntOp::Add, args)) => {
            let &[a, b] = args.as_slice() else { return None };
            (peel(a), peel(b))
        }
        _ => return None,
    };
    let shifted_dim = |x: ValueId| -> Option<u8> {
        match op(x) {
            Some(Op::Int(IntOp::Shl, a)) => match *a.as_slice() {
                [v, k] if konst(k) == Some(1) => match op(peel(v)) {
                    Some(Op::Sys(SysValue::LocalId(d))) if usize::from(*d) < 3 => Some(*d),
                    _ => None,
                },
                _ => None,
            },
            Some(Op::Int(IntOp::Mul, a)) => match *a.as_slice() {
                [v, k] | [k, v] if konst(k) == Some(2) => match op(peel(v)) {
                    Some(Op::Sys(SysValue::LocalId(d))) if usize::from(*d) < 3 => Some(*d),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        }
    };
    let parity_bit = |x: ValueId| -> Option<(u8, Option<ValueId>)> {
        let Some(Op::Int(IntOp::And, a)) = op(x) else { return None };
        let inner = match *a.as_slice() {
            [v, k] if konst(k) == Some(1) => peel(v),
            [k, v] if konst(k) == Some(1) => peel(v),
            _ => return None,
        };
        match op(inner) {
            Some(Op::Sys(SysValue::LocalId(d))) if usize::from(*d) < 3 => Some((*d, None)),
            Some(Op::Int(IntOp::Add | IntOp::Xor, args)) => match *args.as_slice() {
                [u, v] => {
                    if let Some(Op::Sys(SysValue::LocalId(d))) = op(peel(u))
                        && usize::from(*d) < 3
                        && is_wave_uniform(m, v, varying)
                    {
                        Some((*d, Some(v)))
                    } else if let Some(Op::Sys(SysValue::LocalId(d))) = op(peel(v))
                        && usize::from(*d) < 3
                        && is_wave_uniform(m, u, varying)
                    {
                        Some((*d, Some(u)))
                    } else {
                        None
                    }
                }
                _ => None,
            },
            _ => None,
        }
    };
    let (dim, (parity_dim, parity_base)) = match (shifted_dim(lhs), parity_bit(rhs)) {
        (Some(d), Some(p)) => (d, p),
        _ => (shifted_dim(rhs)?, parity_bit(lhs)?),
    };
    if dim == parity_dim || dims[usize::from(dim)].checked_mul(2)? >= (1 << 32) {
        return None;
    }
    Some(CoordAxis::Checkerboard { base, dim, parity_dim, parity_base, xor_bit })
}

pub(super) fn texel_coord(
    m: &Module,
    id: ValueId,
    dims: [u64; 3],
    access_lanes: ValueId,
    varying: Option<&[bool]>,
) -> Option<CoordAxis> {
    if let Some(aff) = linear_inner(m, id, dims, access_lanes, varying, true, 12)
        && aff.has_lane()
    {
        return Some(CoordAxis::Affine {
            base: aff.base,
            strides: aff.strides,
            constant: aff.constant,
            wave_lane: aff.wave_lane,
        });
    }
    checkerboard_coord(m, id, dims, access_lanes, varying)
}

/// Exact maximum of `v & mask` over all `0 <= v <= hi`.
fn max_and(hi: u64, mask: u64) -> u64 {
    let mut best = hi & mask;
    let mut diff = hi & !mask;
    while diff != 0 {
        let bit = 1u64 << (63 - diff.leading_zeros());
        let cand = (((hi & !(bit - 1)) ^ bit) & mask) | (mask & (bit - 1));
        best = best.max(cand);
        diff ^= bit;
    }
    best
}

/// Inclusive bounds of a u32 value over every invocation of the workgroup, when no step can wrap.
pub(super) fn value_range(m: &Module, id: ValueId, depth: u8) -> Option<(u64, u64)> {
    const LIMIT: u64 = 1 << 32;
    let v = m.values.get(id.index())?;
    let r = |x: &ValueId| value_range(m, *x, depth.checked_sub(1)?);
    let k = |x: &ValueId| match m.values.get(x.index()).map(|v| &v.op) {
        Some(Op::Bits(c)) if *c < 32 => Some(*c),
        _ => None,
    };
    let (lo, hi) = match (&v.op, v.op.operands().collect::<Vec<_>>().as_slice()) {
        (Op::Bits(c), _) => (*c, *c),
        (Op::Sys(SysValue::LocalId(d)), _) => {
            let n = m.workgroup_size?.get(usize::from(*d)).copied().filter(|&n| n > 0)?;
            (0, u64::from(n) - 1)
        }
        (Op::Sys(SysValue::WaveInGroup), _) => {
            let total: u32 = m.workgroup_size?.into_iter().try_fold(1u32, u32::checked_mul)?;
            let waves = total.div_ceil(m.guest.lanes()).max(1);
            (0, u64::from(waves) - 1)
        }
        (Op::Bitcast(_), [x]) => r(x)?,
        (Op::Int(IntOp::Add, _), [x, y]) => {
            let ((a, b), (c, d)) = (r(x)?, r(y)?);
            (a + c, b + d)
        }
        (Op::Int(IntOp::Mul, _), [x, y]) => {
            let ((a, b), (c, d)) = (r(x)?, r(y)?);
            (a * c, b.checked_mul(d)?)
        }
        (Op::Int(IntOp::Shl, _), [x, s]) => {
            let ((a, b), s) = (r(x)?, k(s)?);
            (a << s, b.checked_shl(s as u32)?)
        }
        (Op::Int(IntOp::Lshr, _), [x, s]) => {
            let ((a, b), s) = (r(x)?, k(s)?);
            (a >> s, b >> s)
        }
        (Op::Int(IntOp::And, _), [x, y]) => {
            let (rx, ry) = (r(x), r(y));
            let hi = match (rx, ry) {
                (Some((_, hx)), Some((ly, hy))) if ly == hy => max_and(hx, ly),
                (Some((lx, hx)), Some((_, hy))) if lx == hx => max_and(hy, lx),
                _ => rx.map_or(LIMIT - 1, |p| p.1).min(ry.map_or(LIMIT - 1, |p| p.1)),
            };
            (0, hi)
        }
        _ => return None,
    };
    (hi < LIMIT && lo <= hi).then_some((lo, hi))
}

/// The result of an integer comparison whose operand bounds decide it for every invocation of the workgroup.
pub(in crate::v2) fn decided_compare(m: &Module, id: ValueId) -> Option<bool> {
    let Op::Int(IntOp::Cmp { op, signed }, a) = &m.values.get(id.index())?.op else {
        return None;
    };
    let [x, y] = a.as_slice() else { return None };
    let ((a, b), (c, d)) = (value_range(m, *x, 12)?, value_range(m, *y, 12)?);
    if *signed && b.max(d) >= 1 << 31 {
        return None;
    }
    let decide = |yes: bool, no: bool| if yes { Some(true) } else if no { Some(false) } else { None };
    let same = a == b && c == d && a == c;
    let apart = b < c || d < a;
    match op {
        CmpOp::Lt => decide(b < c, a >= d),
        CmpOp::Le => decide(b <= c, a > d),
        CmpOp::Gt => decide(a > d, b <= c),
        CmpOp::Ge => decide(a >= d, b < c),
        CmpOp::Eq => decide(same, apart),
        CmpOp::Lg => decide(apart, same),
        _ => None,
    }
}

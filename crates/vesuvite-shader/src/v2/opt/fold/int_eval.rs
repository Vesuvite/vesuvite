use super::*;

/// `Cmp(Select(c, k1, k2), k)`, either operand order, on constants: each arm decides the comparison, so it is a
/// constant, `c`, or `Select(c, false, true)` (guest IR has no bool `Not`).
#[allow(clippy::too_many_arguments)]
pub(super) fn cmp_select(
    m: &mut Module,
    fwd: &Forward,
    consts: &mut Consts,
    ty: Ty,
    op: CmpOp,
    signed: bool,
    width: u32,
    a: &[ValueId],
    k: &[Option<u64>],
) -> Option<Rewrite> {
    let (side, kc) = match (*k.first()?, *k.get(1)?) {
        (None, Some(kc)) => (0, kc),
        (Some(kc), None) => (1, kc),
        _ => return None,
    };
    let sel = &m.values[a[side].index()];
    let Op::Select { condition, yes, no } = sel.op else {
        return None;
    };
    if sel.guard.is_some() || ty != Ty::BOOL {
        return None;
    }
    let arm = |x: ValueId| match m.values[fwd.get(x).index()].op {
        Op::Bits(kv) => Some(kv),
        _ => None,
    };
    let decide = |kv: u64| if side == 0 { compare(op, signed, width, kv, kc) } else { compare(op, signed, width, kc, kv) };
    let (on_yes, on_no) = (decide(arm(yes)?)?, decide(arm(no)?)?);
    let c = fwd.get(condition);
    match (on_yes, on_no) {
        (t, f) if t == f => Some(Rewrite::Op(Op::Bits(u64::from(t)))),
        (true, _) => (m.values[c.index()].ty == Ty::BOOL).then_some(Rewrite::Value(c)),
        (false, _) => {
            let (f, t) = (consts.get(m, Ty::BOOL, 0), consts.get(m, Ty::BOOL, 1));
            Some(Rewrite::Op(Op::Select { condition: c, yes: f, no: t }))
        }
    }
}

/// The `(mask, yes, no)` of an unguarded `Select(LaneBit(mask), yes, no)` at `x`, forwarded.
pub(super) fn lane_bit_select(m: &Module, fwd: &Forward, x: ValueId) -> Option<(ValueId, ValueId, ValueId)> {
    let v = &m.values[x.index()];
    let (Op::Select { condition, yes, no }, None) = (&v.op, v.guard) else {
        return None;
    };
    match &m.values[fwd.get(*condition).index()].op {
        Op::Mask(MaskOp::LaneBit, a) => Some((fwd.get(*a.as_slice().first()?), fwd.get(*yes), fwd.get(*no))),
        _ => None,
    }
}

/// How many `Lane(Write)` links a constant-lane read walks.
pub(super) const WRITE_DEPTH: u32 = 16;

/// What a read of constant lane `j` finds in a `Lane(Write, [x, k, old])` chain.
pub(super) enum Reload {
    /// The wave-uniform `x` written at lane `j`.
    Written(ValueId),
    /// The first link past every write to other constant lanes, whose lane `j` the read holds.
    Below(ValueId),
}

/// `v_writelane` sets lane `k mod wave` to `x` there whatever EXEC, so lane `j` of the chain is uniform `x` when `k ≡ j`,
/// and `old`'s lane `j` when not; `None` when the first link is not such a write.
pub(super) fn read_through_writes(m: &Module, fwd: &Forward, uni: &mut UniformCache, x: ValueId, j: u64) -> Option<Reload> {
    let wrap = m.guest.lanes() as u64 - 1;
    let mut at = x;
    for _ in 0..WRITE_DEPTH {
        let link = &m.values[at.index()];
        let (Op::Lane(LaneOp::Write, a), None) = (&link.op, link.guard) else {
            break;
        };
        let &[w, k, old] = a.as_slice() else {
            break;
        };
        let Op::Bits(k) = m.values[fwd.get(k).index()].op else {
            break;
        };
        if k & wrap != j & wrap {
            at = fwd.get(old);
            continue;
        }
        let w = fwd.get(w);
        return uni
            .holds(m, fwd, w)
            .then_some(Reload::Written(w))
            .or((at != x).then_some(Reload::Below(at)));
    }
    (at != x).then_some(Reload::Below(at))
}

/// The integer predicates emit lowers (`Lg` and `Neq` both to not-equal); the unordered ones have no integer meaning.
pub(in crate::v2) fn compare(op: CmpOp, signed: bool, width: u32, x: u64, y: u64) -> Option<bool> {
    let ord = if signed {
        sext(x, width).cmp(&sext(y, width))
    } else {
        (x & low(width)).cmp(&(y & low(width)))
    };
    Some(match op {
        CmpOp::False => false,
        CmpOp::True => true,
        CmpOp::Eq => ord.is_eq(),
        CmpOp::Lg | CmpOp::Neq => ord.is_ne(),
        CmpOp::Lt => ord.is_lt(),
        CmpOp::Le => ord.is_le(),
        CmpOp::Gt => ord.is_gt(),
        CmpOp::Ge => ord.is_ge(),
        _ => return None,
    })
}

/// `op` over constants `k` at `width` bits, `None` for ops or shift amounts it does not fold.
pub(in crate::v2) fn eval_int(op: IntOp, k: &[u64], width: u32) -> Option<u64> {
    let mask = low(width);
    let x = *k.first()?;
    let y = k.get(1).copied();
    let out = match (op, y) {
        (IntOp::Min { signed } | IntOp::Max { signed }, Some(y)) => {
            let x_first = compare(CmpOp::Le, signed, width, x, y)? == matches!(op, IntOp::Min { .. });
            if x_first { x } else { y }
        }
        (IntOp::Not, None) => !x,
        (IntOp::Add, Some(y)) => x.wrapping_add(y),
        (IntOp::Sub, Some(y)) => x.wrapping_sub(y),
        (IntOp::Mul, Some(y)) => x.wrapping_mul(y),
        (IntOp::And, Some(y)) => x & y,
        (IntOp::Or, Some(y)) => x | y,
        (IntOp::Xor, Some(y)) => x ^ y,
        (IntOp::AndN2, Some(y)) => x & !y,
        (IntOp::OrN2, Some(y)) => x | !y,
        (IntOp::Nand, Some(y)) => !(x & y),
        (IntOp::Nor, Some(y)) => !(x | y),
        (IntOp::Xnor, Some(y)) => !(x ^ y),
        (IntOp::Shl, Some(y)) if y < u64::from(width) => x << y,
        (IntOp::Lshr, Some(y)) if y < u64::from(width) => (x & mask) >> y,
        (IntOp::Ashr, Some(y)) if y < u64::from(width) => (sext(x, width) >> y) as u64,
        _ => return None,
    };
    Some(out & mask)
}

pub(super) enum Ident {
    Value(ValueId),
    Bits(u64),
}

/// Exact constant `Pc(a) - Pc(b)` (low, high-with-borrow, and 64-bit borrow) independent of runtime code base.
pub(super) fn fold_pc_delta<'a>(
    op: IntOp,
    a: &[ValueId],
    op_of: impl Fn(ValueId) -> &'a Op,
    r: impl Fn(ValueId) -> ValueId,
) -> Option<u64> {
    let strip = |mut v: ValueId| {
        for _ in 0..4 {
            match op_of(v) {
                Op::Bitcast(inner) => v = r(*inner),
                _ => break,
            }
        }
        v
    };
    let pc = |v: ValueId| match op_of(strip(v)) {
        Op::Sys(SysValue::Pc(off)) => Some(*off),
        _ => None,
    };
    let part = |v: ValueId| match op_of(strip(v)) {
        Op::Extract { value, index } => pc(*value).map(|off| (off, *index)),
        _ => None,
    };
    match (op, a) {
        (IntOp::Sub, &[x, y]) => {
            if let (Some(px), Some(py)) = (pc(x), pc(y)) {
                return Some(u64::from(px).wrapping_sub(u64::from(py)));
            }
            match (part(x)?, part(y)?) {
                ((px, 0), (py, 0)) => Some(u64::from(px.wrapping_sub(py))),
                _ => None,
            }
        }
        (IntOp::SubBorrow | IntOp::BorrowOutWith, &[hx, hy, borrow]) => {
            let ((px, 1), (py, 1)) = (part(hx)?, part(hy)?) else {
                return None;
            };
            let Op::Int(IntOp::BorrowOut, bargs) = op_of(strip(borrow)) else {
                return None;
            };
            let &[lx, ly] = bargs.as_slice() else {
                return None;
            };
            let ((lpx, 0), (lpy, 0)) = (part(lx)?, part(ly)?) else {
                return None;
            };
            if lpx != px || lpy != py {
                return None;
            }
            let diff = u64::from(px).wrapping_sub(u64::from(py));
            Some(if op == IntOp::SubBorrow {
                diff >> 32
            } else {
                u64::from(px < py)
            })
        }
        _ => None,
    }
}

pub(super) fn int_identity(op: IntOp, a: &[ValueId], k: &[Option<u64>], mask: u64) -> Option<Ident> {
    let (&x, &y) = (a.first()?, a.get(1)?);
    let (kx, ky) = (k[0], k[1]);
    let same = x == y;
    Some(match op {
        IntOp::Add | IntOp::Or | IntOp::Xor if ky == Some(0) => Ident::Value(x),
        IntOp::Add | IntOp::Or | IntOp::Xor if kx == Some(0) => Ident::Value(y),
        IntOp::Sub | IntOp::Shl | IntOp::Lshr | IntOp::Ashr if ky == Some(0) => Ident::Value(x),
        IntOp::Sub | IntOp::Xor if same => Ident::Bits(0),
        IntOp::And | IntOp::Or if same => Ident::Value(x),
        IntOp::And if kx == Some(0) || ky == Some(0) => Ident::Bits(0),
        IntOp::And if ky == Some(mask) => Ident::Value(x),
        IntOp::And if kx == Some(mask) => Ident::Value(y),
        IntOp::Mul if ky == Some(1) => Ident::Value(x),
        IntOp::Mul if kx == Some(1) => Ident::Value(y),
        IntOp::Mul if kx == Some(0) || ky == Some(0) => Ident::Bits(0),
        _ => return None,
    })
}

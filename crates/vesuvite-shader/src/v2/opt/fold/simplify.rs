use super::*;

pub(super) fn simplify(
    m: &mut Module,
    fwd: &Forward,
    consts: &mut Consts,
    loops: &mut LazyLoops<'_>,
    uni: Option<&mut UniformCache>,
    gates: &LaunchGates,
    id: ValueId,
) -> Option<Rewrite> {
    let v = &m.values[id.index()];
    let ty = v.ty;
    if matches!(ty, Ty::Effect | Ty::Desc(_)) {
        return None;
    }
    let r = |x: ValueId| fwd.get(x);
    let op_of = |x: ValueId| &m.values[r(x).index()].op;
    let ty_of = |x: ValueId| m.values[r(x).index()].ty;
    let konst = |x: ValueId| match op_of(x) {
        Op::Bits(k) => Some(*k),
        _ => None,
    };
    match &v.op {
        Op::Bitcast(a) => {
            let a = r(*a);
            let av = &m.values[a.index()];
            if av.ty == ty {
                return Some(Rewrite::Value(a));
            }
            match &av.op {
                Op::Bitcast(inner) => {
                    let inner = r(*inner);
                    if m.values[inner.index()].ty == ty {
                        Some(Rewrite::Value(inner))
                    } else {
                        Some(Rewrite::Op(Op::Bitcast(inner)))
                    }
                }
                Op::Bits(k) => Some(Rewrite::Op(Op::Bits(*k))),
                _ => None,
            }
        }
        Op::Extract { value, index } => match op_of(*value) {
            Op::Compose(parts) if parts.iter().all(|&p| ty_of(p) == ty) => parts
                .get(usize::from(*index))
                .map(|&p| Rewrite::Value(r(p))),
            Op::Lane(LaneOp::Read | LaneOp::ReadFirst, args) => {
                let uni = uni?;
                let Op::Compose(parts) = op_of(*args.as_slice().first()?) else {
                    return None;
                };
                let width = |t: Ty| match t {
                    Ty::S(s) if s != Scalar::Bool => Some(s.bits()),
                    _ => None,
                };
                let ty_w = width(ty)?;
                if !parts.iter().all(|&p| width(ty_of(p)) == Some(ty_w)) {
                    return None;
                }
                let p = r(*parts.get(usize::from(*index))?);
                if !uni.holds(m, fwd, p) {
                    return None;
                }
                Some(if m.values[p.index()].ty == ty { Rewrite::Value(p) } else { Rewrite::Op(Op::Bitcast(p)) })
            }
            _ => None,
        },
        Op::Compose(parts) => {
            let first = *parts.first()?;
            let Op::Extract { value, index: 0 } = op_of(first) else {
                return None;
            };
            let whole = r(*value);
            if m.values[whole.index()].ty != ty {
                return None;
            }
            for (i, &p) in parts.iter().enumerate().skip(1) {
                let Op::Extract { value, index } = op_of(p) else {
                    return None;
                };
                if usize::from(*index) != i || r(*value) != whole {
                    return None;
                }
            }
            Some(Rewrite::Value(whole))
        }
        Op::Select { .. } if !gates.selects.is_empty() && gates.selects.contains(&id) => None,
        Op::Select { condition, yes, no } => {
            let (c, y, n) = (r(*condition), r(*yes), r(*no));
            if y == n {
                return Some(Rewrite::Value(y));
            }
            let cv = &m.values[c.index()];
            if let Op::Bits(k) = cv.op {
                return Some(Rewrite::Value(if k == 0 { n } else { y }));
            }
            let y_op = &m.values[y.index()].op;
            let n_op = &m.values[n.index()].op;
            if ty == Ty::BOOL && matches!(y_op, Op::Bits(1)) && matches!(n_op, Op::Bits(0)) {
                return Some(Rewrite::Value(c));
            }
            if !matches!(cv.op, Op::Select { .. })
                && !matches!(y_op, Op::Select { .. })
                && !matches!(n_op, Op::Select { .. })
            {
                return None;
            }
            if let Op::Select { condition: c2, yes: y2, .. } = *y_op
                && r(c2) == c
            {
                return Some(Rewrite::Op(Op::Select { condition: c, yes: r(y2), no: n }));
            }
            if let Op::Select { condition: c2, no: n2, .. } = *n_op
                && r(c2) == c
            {
                return Some(Rewrite::Op(Op::Select { condition: c, yes: y, no: r(n2) }));
            }
            // `Select(c, false, true)` is `!c`, so selecting on it swaps the arms.
            if let Op::Select { condition: c2, yes: f, no: t } = cv.op
                && cv.guard.is_none()
                && cv.ty == Ty::BOOL
                && konst(f) == Some(0)
                && konst(t) == Some(1)
            {
                return Some(Rewrite::Op(Op::Select { condition: r(c2), yes: n, no: y }));
            }
            if v.guard.is_none()
                && let Op::Mask(MaskOp::LaneBit, a) = &cv.op
                && (matches!(y_op, Op::Select { .. }) || matches!(n_op, Op::Select { .. }))
            {
                let m1 = r(*a.as_slice().first()?);
                if matches!(y_op, Op::Select { .. })
                    && let Some((m2, y2, _)) = lane_bit_select(m, fwd, y)
                    && loops.get(m).is_some_and(|l| implies_in(m, l, m1, m2, ABSORB_DEPTH))
                {
                    return Some(Rewrite::Op(Op::Select { condition: c, yes: y2, no: n }));
                }
                if matches!(n_op, Op::Select { .. })
                    && let Some((m2, _, n2)) = lane_bit_select(m, fwd, n)
                    && loops.get(m).is_some_and(|l| implies_in(m, l, m2, m1, ABSORB_DEPTH))
                {
                    return Some(Rewrite::Op(Op::Select { condition: c, yes: y, no: n2 }));
                }
            }
            None
        }
        Op::Lane(op, args) if in_range_fetch_inactive(*op) && compute(m.stage) && whole_waves(m) => {
            // Every source lane exists and holds the constant, EXEC or not.
            let src = r(*args.as_slice().first()?);
            matches!(m.values[src.index()].op, Op::Bits(_)).then_some(Rewrite::Value(src))
        }
        Op::Lane(LaneOp::Read, args) => {
            let uni = uni?;
            let &[x, lane] = args.as_slice() else {
                return None;
            };
            let (rx, rlane) = (r(x), r(lane));
            if let Op::Bits(j) = m.values[rlane.index()].op {
                if !matches!(m.values[rx.index()].op, Op::Lane(LaneOp::Write, _)) {
                    return None;
                }
                return read_through_writes(m, fwd, uni, rx, j).map(|read| match read {
                    Reload::Written(w) => Rewrite::Value(w),
                    Reload::Below(w) => Rewrite::Op(Op::Lane(LaneOp::Read, Args::new(&[w, rlane]))),
                });
            }
            let Op::Select { condition, yes, no } = m.values[rx.index()].op else {
                return None;
            };
            let Op::Mask(MaskOp::LaneBit, s) = op_of(condition) else {
                return None;
            };
            let s = r(*s.as_slice().first()?);
            let Op::Select { condition: any, yes: first, .. } = m.values[rlane.index()].op else {
                return None;
            };
            let mask_of = |v: ValueId, want: MaskOp| match op_of(v) {
                Op::Mask(op, a) if *op == want => a.as_slice().first().map(|&a| r(a)),
                _ => None,
            };
            let (u, c) = (r(yes), r(no));
            let exact = mask_of(any, MaskOp::Any) == Some(s)
                && mask_of(first, MaskOp::FindLsb) == Some(s)
                && m.values[u.index()].ty == ty
                && m.values[c.index()].ty == ty;
            let any_val = r(any);
            (exact && uni.holds(m, fwd, u) && uni.holds(m, fwd, c)).then(|| {
                Rewrite::Op(Op::Select {
                    condition: any_val,
                    yes: u,
                    no: c,
                })
            })
        }
        Op::Phi(arms) => {
            if let &[(_, a0), (_, a1)] = arms.as_slice() {
                let (r0, r1) = (r(a0), r(a1));
                if r0 != r1 && r0 != id && r1 != id {
                    return None;
                }
                return if r0 != id {
                    Some(Rewrite::Value(r0))
                } else if r1 != id {
                    Some(Rewrite::Value(r1))
                } else {
                    None
                };
            }
            let mut only = None;
            for &(_, a) in arms {
                let a = r(a);
                if a == id {
                    continue;
                }
                if only.is_some_and(|o| o != a) {
                    return None;
                }
                only = Some(a);
            }
            only.map(Rewrite::Value)
        }
        Op::Mask(op, args) => {
            let op = *op;
            if matches!(
                op,
                MaskOp::FindLsb
                    | MaskOp::Half { .. }
                    | MaskOp::Mbcnt { .. }
                    | MaskOp::Launch
                    | MaskOp::Helpers
            ) {
                return None;
            }
            let full = ones(m.guest);
            let rewrite = match args.as_slice() {
                &[x] => {
                    let rx = r(x);
                    let kx = match m.values[rx.index()].op { Op::Bits(k) => Some(k), _ => None };
                    let a = [rx];
                    let k = [kx];
                    fold_mask(op, &a, &k, full, op_of, r).or_else(|| fold_mask_lanes(m, loops, op, &a))
                }
                &[x, y] => {
                    let (rx, ry) = (r(x), r(y));
                    let kx = match m.values[rx.index()].op { Op::Bits(k) => Some(k), _ => None };
                    let ky = match m.values[ry.index()].op { Op::Bits(k) => Some(k), _ => None };
                    let a = [rx, ry];
                    let k = [kx, ky];
                    fold_mask(op, &a, &k, full, op_of, r).or_else(|| fold_mask_lanes(m, loops, op, &a))
                }
                _ => return None,
            };
            let rewrite = rewrite?;
            let gate = if gates.bits.is_empty() { None } else { gates.bits.get(&id).copied() };
            match rewrite {
                _ if gate == Some(false) => None,
                MaskFold::Value(w) => Some(Rewrite::Value(w)),
                // Gates keep the lane bit itself, so its other readers take a forwarded constant.
                MaskFold::Bits(k) if gate.is_some() => Some(Rewrite::Value(consts.get(m, ty, k))),
                MaskFold::Bits(k) => Some(Rewrite::Op(Op::Bits(k))),
                MaskFold::Zero => {
                    let z = consts.get(m, Ty::Mask, 0);
                    Some(Rewrite::Value(z))
                }
            }
        }
        Op::Int(op, args) => {
            let op = *op;
            match (op, args.as_slice()) {
                (IntOp::SubBorrow | IntOp::BorrowOutWith, &[hx, hy, borrow]) => {
                    let hx = r(hx);
                    if !matches!(m.values[hx.index()].op, Op::Extract { .. } | Op::Bitcast(_)) {
                        return None;
                    }
                    let a = [hx, r(hy), r(borrow)];
                    fold_pc_delta(op, &a, op_of, r).map(|bits| Rewrite::Op(Op::Bits(bits)))
                }
                (IntOp::SubBorrow | IntOp::BorrowOutWith, _) => None,
                (IntOp::Not, &[x]) => {
                    let rx = r(x);
                    let xv = &m.values[rx.index()];
                    let Op::Bits(kx) = xv.op else {
                        return None;
                    };
                    if xv.ty != ty {
                        return None;
                    }
                    let width = mask_bits(xv.ty)?;
                    if !xv.ty.scalar().is_some_and(Scalar::is_int) {
                        return None;
                    }
                    eval_int(op, &[kx], width).map(|bits| Rewrite::Op(Op::Bits(bits)))
                }
                (IntOp::Not, _) => None,
                (IntOp::Cmp { op: cmp_op, signed }, &[x, y]) => {
                    let (rx, ry) = (r(x), r(y));
                    let xv = &m.values[rx.index()];
                    let yv = &m.values[ry.index()];
                    let (kx, ky) = match (&xv.op, &yv.op) {
                        (Op::Bits(kx), Op::Bits(ky)) => (Some(*kx), Some(*ky)),
                        (Op::Select { .. }, Op::Bits(ky)) => (None, Some(*ky)),
                        (Op::Bits(kx), Op::Select { .. }) => (Some(*kx), None),
                        _ => return None,
                    };
                    let at = xv.ty;
                    if yv.ty != at {
                        return None;
                    }
                    let width = mask_bits(at)?;
                    if !at.scalar().is_some_and(Scalar::is_int) {
                        return None;
                    }
                    if let (Some(kx), Some(ky)) = (kx, ky) {
                        return compare(cmp_op, signed, width, kx, ky)
                            .map(|b| Rewrite::Op(Op::Bits(u64::from(b))));
                    }
                    cmp_select(m, fwd, consts, ty, cmp_op, signed, width, &[rx, ry], &[kx, ky])
                }
                (IntOp::Sub, &[x, y]) => {
                    let (rx, ry) = (r(x), r(y));
                    let xv = &m.values[rx.index()];
                    let yv = &m.values[ry.index()];
                    if rx != ry {
                        match (&xv.op, &yv.op) {
                            (Op::Bits(_), Op::Bits(_)) | (_, Op::Bits(0)) => {}
                            (
                                Op::Sys(SysValue::Pc(_)) | Op::Extract { .. } | Op::Bitcast(_),
                                Op::Sys(SysValue::Pc(_)) | Op::Extract { .. } | Op::Bitcast(_),
                            ) => {
                                return fold_pc_delta(op, &[rx, ry], op_of, r)
                                    .map(|bits| Rewrite::Op(Op::Bits(bits)));
                            }
                            _ => return None,
                        }
                    } else if matches!(
                        xv.op,
                        Op::Sys(SysValue::Pc(_)) | Op::Extract { .. } | Op::Bitcast(_)
                    ) && let Some(bits) = fold_pc_delta(op, &[rx, ry], op_of, r)
                    {
                        return Some(Rewrite::Op(Op::Bits(bits)));
                    }
                    let at = xv.ty;
                    if at != ty || yv.ty != at {
                        return None;
                    }
                    let width = mask_bits(at)?;
                    if !at.scalar().is_some_and(Scalar::is_int) {
                        return None;
                    }
                    let kx = match xv.op { Op::Bits(k) => Some(k), _ => None };
                    let ky = match yv.op { Op::Bits(k) => Some(k), _ => None };
                    if let (Some(kx), Some(ky)) = (kx, ky)
                        && let Some(bits) = eval_int(op, &[kx, ky], width)
                    {
                        return Some(Rewrite::Op(Op::Bits(bits)));
                    }
                    int_identity(op, &[rx, ry], &[kx, ky], low(width)).map(|i| match i {
                        Ident::Value(w) => Rewrite::Value(w),
                        Ident::Bits(b) => Rewrite::Op(Op::Bits(b)),
                    })
                }
                (_, &[x, y]) => {
                    let (rx, ry) = (r(x), r(y));
                    let xv = &m.values[rx.index()];
                    let yv = &m.values[ry.index()];
                    let kx = match xv.op { Op::Bits(k) => Some(k), _ => None };
                    let ky = match yv.op { Op::Bits(k) => Some(k), _ => None };
                    if rx != ry && kx.is_none() && ky.is_none() {
                        return None;
                    }
                    let at = xv.ty;
                    if at != ty || yv.ty != at {
                        return None;
                    }
                    let width = mask_bits(at)?;
                    if !at.scalar().is_some_and(Scalar::is_int) {
                        return None;
                    }
                    if let (Some(kx), Some(ky)) = (kx, ky)
                        && let Some(bits) = eval_int(op, &[kx, ky], width)
                    {
                        return Some(Rewrite::Op(Op::Bits(bits)));
                    }
                    int_identity(op, &[rx, ry], &[kx, ky], low(width)).map(|i| match i {
                        Ident::Value(w) => Rewrite::Value(w),
                        Ident::Bits(b) => Rewrite::Op(Op::Bits(b)),
                    })
                }
                _ => None,
            }
        }
        _ => None,
    }
}

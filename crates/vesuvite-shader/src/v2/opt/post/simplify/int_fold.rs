use super::fp_fold::invert_fp_cmp;
use super::{AlgFold, bits_of, int_scalar_bits, is_bits_op, unwrap_not, width_mask};
use crate::v2::host::HostModule;
use crate::v2::ir::{Args, BoolOp, CmpOp, FpOp, HostOp, IntOp, Op, Ty, UseSite, ValueId};
use crate::v2::opt::fold::{compare, eval_int};
use crate::v2::opt::post::{PostCtx, guest_owned, owner_compatible};

pub(super) fn invert_int_cmp(op: CmpOp) -> Option<CmpOp> {
    Some(match op {
        CmpOp::Eq => CmpOp::Lg,
        CmpOp::Lg | CmpOp::Neq => CmpOp::Eq,
        CmpOp::Lt => CmpOp::Ge,
        CmpOp::Ge => CmpOp::Lt,
        CmpOp::Le => CmpOp::Gt,
        CmpOp::Gt => CmpOp::Le,
        CmpOp::True => CmpOp::False,
        CmpOp::False => CmpOp::True,
        _ => return None,
    })
}

fn flip_int_cmp(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::Le => CmpOp::Ge,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::Ge => CmpOp::Le,
        _ => op,
    }
}

fn canon_int_cmp_parts(
    host: &HostModule,
    resolve: &mut impl FnMut(ValueId) -> ValueId,
    v: ValueId,
) -> Option<(CmpOp, bool, ValueId, ValueId)> {
    let val = &host.module.values[v.index()];
    if val.guard.is_some() || val.ty != Ty::BOOL {
        return None;
    }
    let Op::Int(IntOp::Cmp { op, signed }, args) = &val.op else {
        return None;
    };
    let &[a0, b0] = args.as_slice() else { return None };
    let (mut a, mut b) = (resolve(a0), resolve(b0));
    let mut c = match *op {
        CmpOp::Neq => CmpOp::Lg,
        other => other,
    };
    match c {
        CmpOp::Gt => {
            std::mem::swap(&mut a, &mut b);
            c = CmpOp::Lt;
        }
        CmpOp::Ge => {
            std::mem::swap(&mut a, &mut b);
            c = CmpOp::Le;
        }
        CmpOp::Eq | CmpOp::Lg if b < a => std::mem::swap(&mut a, &mut b),
        _ => {}
    }
    Some((c, *signed, a, b))
}

pub(super) fn are_complementary_int_cmp(
    host: &HostModule,
    resolve: &mut impl FnMut(ValueId) -> ValueId,
    x: ValueId,
    y: ValueId,
) -> bool {
    let (Some((cx, sx, ax, bx)), Some((cy, sy, ay, by))) =
        (canon_int_cmp_parts(host, resolve, x), canon_int_cmp_parts(host, resolve, y))
    else {
        return false;
    };
    if sx != sy {
        return false;
    }
    match (cx, cy) {
        (CmpOp::Eq, CmpOp::Lg) | (CmpOp::Lg, CmpOp::Eq) => ax == ay && bx == by,
        (CmpOp::Lt, CmpOp::Le) | (CmpOp::Le, CmpOp::Lt) => ax == by && bx == ay,
        _ => false,
    }
}

fn binary_const_parts(
    host: &HostModule,
    ty: Ty,
    v: ValueId,
    target_op: IntOp,
    resolve: &mut impl FnMut(ValueId) -> ValueId,
) -> Option<(ValueId, u64)> {
    let val = &host.module.values[v.index()];
    if val.guard.is_some() || val.ty != ty {
        return None;
    }
    let Op::Int(op, iargs) = &val.op else { return None };
    if *op != target_op {
        return None;
    }
    let &[x0, y0] = iargs.as_slice() else { return None };
    let (x, y) = (resolve(x0), resolve(y0));
    match (bits_of(host, resolve, x), bits_of(host, resolve, y)) {
        (None, Some(k)) => Some((x, k)),
        (Some(k), None) => Some((y, k)),
        _ => None,
    }
}

pub(super) fn fold_int(
    host: &HostModule,
    ty: Ty,
    iop: IntOp,
    args: &[ValueId],
    resolve: &mut impl FnMut(ValueId) -> ValueId,
    can_forward: &mut impl FnMut(ValueId) -> bool,
    can_use: &impl Fn(ValueId) -> bool,
) -> Option<AlgFold> {
    if let IntOp::Cmp { op: cmp_op, signed } = iop {
        let &[a0, b0] = (ty == Ty::BOOL).then_some(args)? else { return None };
        let (a, b) = (resolve(a0), resolve(b0));
        let ta = host.module.values[a.index()].ty;
        let width = int_scalar_bits(ta)?;
        if ta != host.module.values[b.index()].ty {
            return None;
        }
        if a == b {
            return match cmp_op {
                CmpOp::Eq | CmpOp::Ge | CmpOp::Le | CmpOp::True => Some(AlgFold::Rewrite(Op::Bits(1))),
                CmpOp::Neq | CmpOp::Lt | CmpOp::Gt | CmpOp::Lg | CmpOp::False => Some(AlgFold::Rewrite(Op::Bits(0))),
                _ => None,
            };
        }
        if matches!(cmp_op, CmpOp::True | CmpOp::False) {
            return Some(AlgFold::Rewrite(Op::Bits(u64::from(cmp_op == CmpOp::True))));
        }
        let (ka, kb) = (bits_of(host, resolve, a), bits_of(host, resolve, b));
        if let (Some(ka), Some(kb)) = (ka, kb) {
            return compare(cmp_op, signed, width, ka, kb).map(|r| AlgFold::Rewrite(Op::Bits(u64::from(r))));
        }
        let sel_cmp = match (ka, kb) {
            (None, Some(kc)) => Some((a, kc, cmp_op)),
            (Some(kc), None) => Some((b, kc, flip_int_cmp(cmp_op))),
            _ => None,
        };
        if let Some((sel_id, kc, eff_cmp)) = sel_cmp {
            let sv = &host.module.values[sel_id.index()];
            if sv.guard.is_none()
                && let Op::Select { condition: c0, yes: y0, no: n0 } = &sv.op
            {
                let c = resolve(*c0);
                if host.module.values[c.index()].ty == Ty::BOOL
                    && let (Some(ky), Some(kn)) = (bits_of(host, resolve, *y0), bits_of(host, resolve, *n0))
                    && let (Some(ry), Some(rn)) =
                        (compare(eff_cmp, signed, width, ky, kc), compare(eff_cmp, signed, width, kn, kc))
                {
                    if ry == rn {
                        return Some(AlgFold::Rewrite(Op::Bits(u64::from(ry))));
                    }
                    if ry && !rn && can_forward(c) {
                        return Some(AlgFold::Forward(c));
                    }
                    if !ry && rn {
                        if let Some(inner) = unwrap_not(host, resolve, c) && can_forward(inner) {
                            return Some(AlgFold::Forward(inner));
                        }
                        if can_use(c) {
                            return Some(AlgFold::Rewrite(Op::Host(HostOp::BoolLogic {
                                op: BoolOp::Not,
                                lhs: c,
                                rhs: None,
                            })));
                        }
                    }
                }
            }
        }
        if !signed {
            let mask = width_mask(width);
            let trivial = match (cmp_op, ka, kb) {
                (CmpOp::Lt, _, Some(0)) => Some(false),
                (CmpOp::Lt, Some(m), _) if m == mask => Some(false),
                (CmpOp::Ge, _, Some(0)) => Some(true),
                (CmpOp::Ge, Some(m), _) if m == mask => Some(true),
                (CmpOp::Le, Some(0), _) => Some(true),
                (CmpOp::Le, _, Some(m)) if m == mask => Some(true),
                (CmpOp::Gt, Some(0), _) => Some(false),
                (CmpOp::Gt, _, Some(m)) if m == mask => Some(false),
                _ => None,
            };
            if let Some(r) = trivial {
                return Some(AlgFold::Rewrite(Op::Bits(u64::from(r))));
            }
        }
        return None;
    }
    let width = int_scalar_bits(ty)?;
    if let &[a0] = args {
        let a = resolve(a0);
        if host.module.values[a.index()].ty != ty {
            return None;
        }
        if let Some(ka) = bits_of(host, resolve, a)
            && let Some(r) = eval_int(iop, &[ka], width)
        {
            return Some(AlgFold::Rewrite(Op::Bits(r)));
        }
        if iop == IntOp::Not {
            let av = &host.module.values[a.index()];
            if av.guard.is_none()
                && let Op::Int(IntOp::Not, inner_args) = &av.op
                && let &[inner0] = inner_args.as_slice()
            {
                let inner = resolve(inner0);
                if can_forward(inner) {
                    return Some(AlgFold::Forward(inner));
                }
            }
        }
        return None;
    }
    let &[a0, b0] = args else { return None };
    let (a, b) = (resolve(a0), resolve(b0));
    let (ta, tb) = (host.module.values[a.index()].ty, host.module.values[b.index()].ty);
    let is_shift = matches!(iop, IntOp::Shl | IntOp::Lshr | IntOp::Ashr);
    if ta != ty || (!is_shift && tb != ty) || (is_shift && int_scalar_bits(tb).is_none()) {
        return None;
    }
    let (ka, kb) = (bits_of(host, resolve, a), bits_of(host, resolve, b));
    if let (Some(ka), Some(kb)) = (ka, kb) && let Some(res) = eval_int(iop, &[ka, kb], width) {
        return Some(AlgFold::Rewrite(Op::Bits(res)));
    }
    let mask = width_mask(width);
    let folded = match iop {
        IntOp::Add | IntOp::Xor if kb == Some(0) && can_forward(a) => Some(AlgFold::Forward(a)),
        IntOp::Add | IntOp::Xor if ka == Some(0) && can_forward(b) => Some(AlgFold::Forward(b)),
        IntOp::Xor | IntOp::Sub if a == b => Some(AlgFold::Rewrite(Op::Bits(0))),
        IntOp::Xor => {
            if let Some(k) = kb
                && let Some((x, k0)) = binary_const_parts(host, ty, a, IntOp::Xor, resolve)
                && k == k0
                && can_forward(x)
            {
                return Some(AlgFold::Forward(x));
            }
            if let Some(k) = ka
                && let Some((x, k0)) = binary_const_parts(host, ty, b, IntOp::Xor, resolve)
                && k == k0
                && can_forward(x)
            {
                return Some(AlgFold::Forward(x));
            }
            None
        }
        IntOp::Sub | IntOp::Shl | IntOp::Lshr | IntOp::Ashr if kb == Some(0) && can_forward(a) => {
            Some(AlgFold::Forward(a))
        }
        IntOp::Mul if kb == Some(1) && can_forward(a) => Some(AlgFold::Forward(a)),
        IntOp::Mul if ka == Some(1) && can_forward(b) => Some(AlgFold::Forward(b)),
        IntOp::Mul | IntOp::And if ka == Some(0) => {
            Some(if is_bits_op(host, a) && can_forward(a) { AlgFold::Forward(a) } else { AlgFold::Rewrite(Op::Bits(0)) })
        }
        IntOp::Mul | IntOp::And if kb == Some(0) => {
            Some(if is_bits_op(host, b) && can_forward(b) { AlgFold::Forward(b) } else { AlgFold::Rewrite(Op::Bits(0)) })
        }
        IntOp::And | IntOp::Or | IntOp::Min { .. } | IntOp::Max { .. } if a == b && can_forward(a) => {
            Some(AlgFold::Forward(a))
        }
        IntOp::And if kb == Some(mask) && can_forward(a) => Some(AlgFold::Forward(a)),
        IntOp::And if ka == Some(mask) && can_forward(b) => Some(AlgFold::Forward(b)),
        IntOp::And => {
            if let Some(m2) = kb
                && let Some((_, m1)) = binary_const_parts(host, ty, a, IntOp::And, resolve)
            {
                if m1 & m2 == 0 {
                    return Some(AlgFold::Rewrite(Op::Bits(0)));
                }
                if m1 & m2 == m1 && can_forward(a) {
                    return Some(AlgFold::Forward(a));
                }
            }
            if let Some(m2) = ka
                && let Some((_, m1)) = binary_const_parts(host, ty, b, IntOp::And, resolve)
            {
                if m1 & m2 == 0 {
                    return Some(AlgFold::Rewrite(Op::Bits(0)));
                }
                if m1 & m2 == m1 && can_forward(b) {
                    return Some(AlgFold::Forward(b));
                }
            }
            None
        }
        IntOp::Or if kb == Some(0) && can_forward(a) => Some(AlgFold::Forward(a)),
        IntOp::Or if ka == Some(0) && can_forward(b) => Some(AlgFold::Forward(b)),
        IntOp::Or if ka == Some(mask) => {
            Some(if is_bits_op(host, a) && can_forward(a) { AlgFold::Forward(a) } else { AlgFold::Rewrite(Op::Bits(mask)) })
        }
        IntOp::Or if kb == Some(mask) => {
            Some(if is_bits_op(host, b) && can_forward(b) { AlgFold::Forward(b) } else { AlgFold::Rewrite(Op::Bits(mask)) })
        }
        IntOp::Or => {
            if let Some(m2) = kb
                && let Some((_, m1)) = binary_const_parts(host, ty, a, IntOp::Or, resolve)
                && (m1 | m2) == m1
                && can_forward(a)
            {
                return Some(AlgFold::Forward(a));
            }
            if let Some(m2) = ka
                && let Some((_, m1)) = binary_const_parts(host, ty, b, IntOp::Or, resolve)
                && (m1 | m2) == m1
                && can_forward(b)
            {
                return Some(AlgFold::Forward(b));
            }
            None
        }
        IntOp::Min { signed: false } => {
            if ka == Some(0) {
                return Some(if is_bits_op(host, a) && can_forward(a) {
                    AlgFold::Forward(a)
                } else {
                    AlgFold::Rewrite(Op::Bits(0))
                });
            }
            if kb == Some(0) {
                return Some(if is_bits_op(host, b) && can_forward(b) {
                    AlgFold::Forward(b)
                } else {
                    AlgFold::Rewrite(Op::Bits(0))
                });
            }
            if ka == Some(mask) && can_forward(b) {
                return Some(AlgFold::Forward(b));
            }
            if kb == Some(mask) && can_forward(a) {
                return Some(AlgFold::Forward(a));
            }
            if let Some(k2) = kb
                && let Some((_, k1)) = binary_const_parts(host, ty, a, IntOp::Min { signed: false }, resolve)
                && k1 <= k2
                && can_forward(a)
            {
                return Some(AlgFold::Forward(a));
            }
            if let Some(k2) = ka
                && let Some((_, k1)) = binary_const_parts(host, ty, b, IntOp::Min { signed: false }, resolve)
                && k1 <= k2
                && can_forward(b)
            {
                return Some(AlgFold::Forward(b));
            }
            None
        }
        IntOp::Max { signed: false } => {
            if ka == Some(0) && can_forward(b) {
                return Some(AlgFold::Forward(b));
            }
            if kb == Some(0) && can_forward(a) {
                return Some(AlgFold::Forward(a));
            }
            if ka == Some(mask) {
                return Some(if is_bits_op(host, a) && can_forward(a) {
                    AlgFold::Forward(a)
                } else {
                    AlgFold::Rewrite(Op::Bits(mask))
                });
            }
            if kb == Some(mask) {
                return Some(if is_bits_op(host, b) && can_forward(b) {
                    AlgFold::Forward(b)
                } else {
                    AlgFold::Rewrite(Op::Bits(mask))
                });
            }
            if let Some(k2) = kb
                && let Some((_, k1)) = binary_const_parts(host, ty, a, IntOp::Max { signed: false }, resolve)
                && k1 >= k2
                && can_forward(a)
            {
                return Some(AlgFold::Forward(a));
            }
            if let Some(k2) = ka
                && let Some((_, k1)) = binary_const_parts(host, ty, b, IntOp::Max { signed: false }, resolve)
                && k1 >= k2
                && can_forward(b)
            {
                return Some(AlgFold::Forward(b));
            }
            None
        }
        _ => None,
    };
    if folded.is_some() {
        return folded;
    }
    if matches!(iop, IntOp::And | IntOp::Or | IntOp::Shl | IntOp::Lshr | IntOp::Ashr) {
        let sel_side = match (ka, kb) {
            (None, Some(k)) => Some((a, k, true)),
            (Some(k), None) => Some((b, k, false)),
            _ => None,
        };
        if let Some((sel_id, k, sel_is_lhs)) = sel_side {
            let sv = &host.module.values[sel_id.index()];
            if sv.guard.is_none()
                && let Op::Select { yes: y0, no: n0, .. } = &sv.op
                && let (Some(ky), Some(kn)) = (bits_of(host, resolve, *y0), bits_of(host, resolve, *n0))
            {
                let (ry, rn) = if sel_is_lhs {
                    (eval_int(iop, &[ky, k], width), eval_int(iop, &[kn, k], width))
                } else {
                    (eval_int(iop, &[k, ky], width), eval_int(iop, &[k, kn], width))
                };
                if let (Some(ry), Some(rn)) = (ry, rn) && ry == rn {
                    return Some(AlgFold::Rewrite(Op::Bits(ry)));
                }
            }
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum LocalKey {
    Bits(u64),
    Bool(BoolOp, ValueId, Option<ValueId>),
    Int(IntOp, Args),
}

pub(super) fn local_cse_key(op: &Op, resolve: &mut impl FnMut(ValueId) -> ValueId) -> Option<LocalKey> {
    Some(match op {
        Op::Bits(k) => LocalKey::Bits(*k),
        Op::Host(HostOp::BoolLogic { op: bop, lhs, rhs }) => {
            let mut l = resolve(*lhs);
            let mut r = rhs.map(&mut *resolve);
            if matches!(bop, BoolOp::And | BoolOp::Or)
                && let Some(rv) = r.as_mut()
                && *rv < l
            {
                std::mem::swap(&mut l, rv);
            }
            LocalKey::Bool(*bop, l, r)
        }
        Op::Int(iop, args) => {
            let mut a = *args;
            for x in a.as_mut_slice() {
                *x = resolve(*x);
            }
            let mut op = *iop;
            match op {
                IntOp::Cmp { op: CmpOp::Gt, signed } => {
                    if let [x, y] = a.as_mut_slice() {
                        std::mem::swap(x, y);
                        op = IntOp::Cmp { op: CmpOp::Lt, signed };
                    }
                }
                IntOp::Cmp { op: CmpOp::Ge, signed } => {
                    if let [x, y] = a.as_mut_slice() {
                        std::mem::swap(x, y);
                        op = IntOp::Cmp { op: CmpOp::Le, signed };
                    }
                }
                IntOp::Cmp { op: CmpOp::Neq, signed } => {
                    op = IntOp::Cmp { op: CmpOp::Lg, signed };
                    if let [x, y] = a.as_mut_slice() && *y < *x {
                        std::mem::swap(x, y);
                    }
                }
                IntOp::Add
                | IntOp::Mul
                | IntOp::And
                | IntOp::Or
                | IntOp::Xor
                | IntOp::Min { .. }
                | IntOp::Max { .. }
                | IntOp::Cmp { op: CmpOp::Eq | CmpOp::Lg, .. } => {
                    if let [x, y] = a.as_mut_slice() && *y < *x {
                        std::mem::swap(x, y);
                    }
                }
                _ => {}
            }
            LocalKey::Int(op, a)
        }
        _ => return None,
    })
}

pub(super) fn count_live_uses(host: &mut HostModule, is_dead: &impl Fn(ValueId) -> bool) -> Vec<u32> {
    let mut use_count = vec![0u32; host.module.values.len()];
    host.module.for_each_use_mut(|site, v| {
        let dead_owner = match site {
            UseSite::Operand(o, _)
            | UseSite::Guard(o)
            | UseSite::PhiArm(o, _)
            | UseSite::DescArm(o, _)
            | UseSite::ProvenanceIndex(o)
            | UseSite::MemLanes(o)
            | UseSite::MemGuard(o) => is_dead(o),
            UseSite::BlockExec(_) | UseSite::Condition(_) | UseSite::EdgeExec(_) => false,
        };
        if !dead_owner
            && let Some(c) = use_count.get_mut(v.index())
        {
            *c = c.saturating_add(1);
        }
    });
    use_count
}

pub(in crate::v2::opt::post) fn invert_single_use_not_cmps(
    host: &mut HostModule,
    ctx: &PostCtx<'_>,
    is_dead: impl Fn(ValueId) -> bool,
    is_kept: impl Fn(ValueId) -> bool,
    is_twin: impl Fn(ValueId) -> bool,
) -> bool {
    let n = host.module.values.len();
    let use_count = count_live_uses(host, &is_dead);
    let mut changed = false;
    for i in 0..n {
        let id = ValueId(i as u32);
        if is_dead(id) || is_kept(id) || guest_owned(host, ctx, id) {
            continue;
        }
        let lhs = {
            let v = &host.module.values[i];
            if v.guard.is_some() || v.ty != Ty::BOOL {
                continue;
            }
            let Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs, rhs: None }) = &v.op else {
                continue;
            };
            *lhs
        };
        if is_dead(lhs) || is_kept(lhs) || guest_owned(host, ctx, lhs) || use_count[lhs.index()] != 1 {
            continue;
        }
        let inverted = {
            let lv = &host.module.values[lhs.index()];
            if lv.guard.is_some() {
                continue;
            }
            match &lv.op {
                Op::Int(IntOp::Cmp { op: cmp_op, signed }, args) => {
                    invert_int_cmp(*cmp_op).map(|inv| (Op::Int(IntOp::Cmp { op: inv, signed: *signed }, *args), *args))
                }
                Op::Fp(FpOp::Cmp(cmp_op), args, mode) => {
                    Some((Op::Fp(FpOp::Cmp(invert_fp_cmp(*cmp_op)), *args, *mode), *args))
                }
                _ => None,
            }
        };
        let Some((new_op, args)) = inverted else {
            continue;
        };
        let ok = args
            .as_slice()
            .iter()
            .all(|&u| u != id && !is_dead(u) && !is_twin(u) && owner_compatible(host, id, u));
        if ok {
            host.module.values[i].op = new_op;
            changed = true;
        }
    }
    changed
}

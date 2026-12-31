use super::int_fold::{are_complementary_int_cmp, count_live_uses};
use super::{
    AlgFold, BOOL_CHAIN_DEPTH, SimplifyPinned, bits_of, can_forward, has_bool_term, unwrap_not,
};
use crate::v2::host::HostModule;
use crate::v2::ir::{BoolOp, HostOp, Op, Scalar, Ty, ValueId};
use crate::v2::opt::post::{desc_meta_compatible, owner_compatible};

pub(super) fn known_bool_under_cond(
    host: &HostModule,
    resolve: &mut impl FnMut(ValueId) -> ValueId,
    raw_cond: ValueId,
    cond_is_true: bool,
    raw_q: ValueId,
) -> Option<bool> {
    let (cond, q) = (resolve(raw_cond), resolve(raw_q));
    if cond_is_true {
        if cond == q
            || has_bool_term(host, resolve, BoolOp::And, cond, q, BOOL_CHAIN_DEPTH)
            || has_bool_term(host, resolve, BoolOp::Or, q, cond, BOOL_CHAIN_DEPTH)
        {
            Some(true)
        } else if unwrap_not(host, resolve, q) == Some(cond)
            || unwrap_not(host, resolve, cond) == Some(q)
            || are_complementary_int_cmp(host, resolve, cond, q)
            || unwrap_not(host, resolve, q)
                .is_some_and(|x| has_bool_term(host, resolve, BoolOp::And, cond, x, BOOL_CHAIN_DEPTH))
        {
            Some(false)
        } else {
            None
        }
    } else if cond == q
        || has_bool_term(host, resolve, BoolOp::And, q, cond, BOOL_CHAIN_DEPTH)
        || has_bool_term(host, resolve, BoolOp::Or, cond, q, BOOL_CHAIN_DEPTH)
    {
        Some(false)
    } else if unwrap_not(host, resolve, q) == Some(cond)
        || unwrap_not(host, resolve, cond) == Some(q)
        || are_complementary_int_cmp(host, resolve, cond, q)
        || unwrap_not(host, resolve, q)
            .is_some_and(|x| has_bool_term(host, resolve, BoolOp::Or, cond, x, BOOL_CHAIN_DEPTH))
    {
        Some(true)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn fold_select_bitcast_arm(
    host: &HostModule,
    ty: Ty,
    condition: ValueId,
    is_yes: bool,
    bitcast_arm: ValueId,
    raw_src: ValueId,
    other_arm: ValueId,
    resolve: &mut impl FnMut(ValueId) -> ValueId,
    can_forward: &mut impl FnMut(ValueId) -> bool,
    can_use: &impl Fn(ValueId) -> bool,
    desc_ok: &impl Fn(ValueId, ValueId) -> bool,
) -> Option<AlgFold> {
    let src = resolve(raw_src);
    let sv = &host.module.values[src.index()];
    if sv.guard.is_some() {
        return None;
    }
    let Op::Select { condition: c2_raw, yes: y_raw, no: z_raw } = sv.op else {
        return None;
    };
    let taken = known_bool_under_cond(host, resolve, condition, is_yes, c2_raw)?;
    let chosen = resolve(if taken { y_raw } else { z_raw });
    let cv = &host.module.values[chosen.index()];
    if cv.guard.is_none()
        && let Op::Bitcast(orig0) = cv.op
    {
        let orig = resolve(orig0);
        if host.module.values[orig.index()].ty == ty && can_use(orig) && desc_ok(bitcast_arm, orig) {
            if orig == other_arm && can_forward(orig) {
                return Some(AlgFold::Forward(orig));
            }
            let (yes, no) = if is_yes { (orig, other_arm) } else { (other_arm, orig) };
            return Some(AlgFold::Rewrite(Op::Select { condition, yes, no }));
        }
    }
    if let (Ty::S(ds), Ty::S(ss)) = (ty, sv.ty)
        && ds != Scalar::Bool
        && ss != Scalar::Bool
        && ds.bits() == ss.bits()
        && let Some(k) = bits_of(host, resolve, chosen)
        && bits_of(host, resolve, other_arm) == Some(k)
    {
        return Some(AlgFold::Rewrite(Op::Bits(k)));
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fold_select(
    host: &HostModule,
    id: ValueId,
    ty: Ty,
    raw_cond: ValueId,
    raw_yes: ValueId,
    raw_no: ValueId,
    resolve: &mut impl FnMut(ValueId) -> ValueId,
    can_forward: &mut impl FnMut(ValueId) -> bool,
    can_use: &impl Fn(ValueId) -> bool,
) -> Option<AlgFold> {
    let (condition, yes, no) = (resolve(raw_cond), resolve(raw_yes), resolve(raw_no));
    if yes == no {
        if can_forward(yes) {
            return Some(AlgFold::Forward(yes));
        }
        if matches!(ty, Ty::S(_)) && let Some(k) = bits_of(host, resolve, yes) {
            return Some(AlgFold::Rewrite(Op::Bits(k)));
        }
        return None;
    }
    if matches!(ty, Ty::S(_))
        && let Some(ky) = bits_of(host, resolve, yes)
        && bits_of(host, resolve, no) == Some(ky)
    {
        return Some(AlgFold::Rewrite(Op::Bits(ky)));
    }
    let cond_is_bool = host.module.values[condition.index()].ty == Ty::BOOL;
    if cond_is_bool && let Some(k) = bits_of(host, resolve, condition) {
        let chosen = if k != 0 { yes } else { no };
        if can_forward(chosen) {
            return Some(AlgFold::Forward(chosen));
        }
        if matches!(ty, Ty::S(_)) && let Some(kb) = bits_of(host, resolve, chosen) {
            return Some(AlgFold::Rewrite(Op::Bits(kb)));
        }
        return None;
    }
    if ty == Ty::BOOL && cond_is_bool {
        let (y_bits, n_bits) = (bits_of(host, resolve, yes), bits_of(host, resolve, no));
        let (y_true, y_false) = (y_bits.is_some_and(|k| k != 0), y_bits == Some(0));
        let (n_true, n_false) = (n_bits.is_some_and(|k| k != 0), n_bits == Some(0));
        if y_true && n_false {
            return can_forward(condition).then_some(AlgFold::Forward(condition));
        }
        if y_false && n_true {
            if let Some(inner) = unwrap_not(host, resolve, condition) && can_forward(inner) {
                return Some(AlgFold::Forward(inner));
            }
            if owner_compatible(host, id, condition) {
                return Some(AlgFold::Rewrite(Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: condition, rhs: None })));
            }
        }
        let cond_not = unwrap_not(host, resolve, condition);
        let yes_is_not_c = unwrap_not(host, resolve, yes) == Some(condition) || cond_not == Some(yes);
        let no_is_not_c = unwrap_not(host, resolve, no) == Some(condition) || cond_not == Some(no);
        if yes_is_not_c && (n_false || no == condition) {
            return Some(AlgFold::Rewrite(Op::Bits(0)));
        }
        if no_is_not_c && (y_true || yes == condition) {
            return Some(AlgFold::Rewrite(Op::Bits(1)));
        }
        if yes_is_not_c && n_true && can_forward(yes) {
            return Some(AlgFold::Forward(yes));
        }
        if y_false && no_is_not_c && can_forward(no) {
            return Some(AlgFold::Forward(no));
        }
        if (n_false || no == condition) && host.module.values[yes.index()].ty == Ty::BOOL {
            if yes == condition {
                return can_forward(condition).then_some(AlgFold::Forward(condition));
            }
            if owner_compatible(host, id, condition) && owner_compatible(host, id, yes) {
                return Some(AlgFold::Rewrite(Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: condition, rhs: Some(yes) })));
            }
        }
        if (y_true || yes == condition) && host.module.values[no.index()].ty == Ty::BOOL {
            if no == condition {
                return can_forward(condition).then_some(AlgFold::Forward(condition));
            }
            if owner_compatible(host, id, condition) && owner_compatible(host, id, no) {
                return Some(AlgFold::Rewrite(Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: condition, rhs: Some(no) })));
            }
        }
    }
    if cond_is_bool
        && let Some(inner_c) = unwrap_not(host, resolve, condition)
        && host.module.values[inner_c.index()].ty == Ty::BOOL
        && can_use(inner_c)
    {
        return Some(AlgFold::Rewrite(Op::Select { condition: inner_c, yes: no, no: yes }));
    }
    if !cond_is_bool {
        return None;
    }
    let desc_ok = |inner_sel: ValueId, arm: ValueId| {
        !matches!(ty, Ty::Desc(_)) || desc_meta_compatible(host, inner_sel, arm)
    };
    let yv = &host.module.values[yes.index()];
    if yv.guard.is_none() {
        match yv.op {
            Op::Select { condition: c2_raw, yes: a_raw, no: b2_raw } => {
                let (c2, a, b2) = (resolve(c2_raw), resolve(a_raw), resolve(b2_raw));
                if b2 == no
                    && has_bool_term(host, resolve, BoolOp::Or, condition, c2, BOOL_CHAIN_DEPTH)
                    && can_forward(yes)
                {
                    return Some(AlgFold::Forward(yes));
                }
                if let Some(taken) = known_bool_under_cond(host, resolve, condition, true, c2) {
                    let arm = if taken { a } else { b2 };
                    if can_use(arm) && desc_ok(yes, arm) {
                        return Some(if arm == no && can_forward(arm) {
                            AlgFold::Forward(arm)
                        } else {
                            AlgFold::Rewrite(Op::Select { condition, yes: arm, no })
                        });
                    }
                }
            }
            Op::Bitcast(src0) => {
                if let Some(fold) = fold_select_bitcast_arm(
                    host,
                    ty,
                    condition,
                    true,
                    yes,
                    src0,
                    no,
                    resolve,
                    can_forward,
                    can_use,
                    &desc_ok,
                ) {
                    return Some(fold);
                }
            }
            _ => {}
        }
    }
    let nv = &host.module.values[no.index()];
    if nv.guard.is_none() {
        match nv.op {
            Op::Select { condition: c2_raw, yes: a2_raw, no: b_raw } => {
                let (c2, a2, b) = (resolve(c2_raw), resolve(a2_raw), resolve(b_raw));
                if a2 == yes
                    && has_bool_term(host, resolve, BoolOp::And, condition, c2, BOOL_CHAIN_DEPTH)
                    && can_forward(no)
                {
                    return Some(AlgFold::Forward(no));
                }
                if let Some(taken) = known_bool_under_cond(host, resolve, condition, false, c2) {
                    let arm = if taken { a2 } else { b };
                    if can_use(arm) && desc_ok(no, arm) {
                        return Some(if yes == arm && can_forward(yes) {
                            AlgFold::Forward(yes)
                        } else {
                            AlgFold::Rewrite(Op::Select { condition, yes, no: arm })
                        });
                    }
                }
            }
            Op::Bitcast(src0) => {
                if let Some(fold) = fold_select_bitcast_arm(
                    host,
                    ty,
                    condition,
                    false,
                    no,
                    src0,
                    yes,
                    resolve,
                    can_forward,
                    can_use,
                    &desc_ok,
                ) {
                    return Some(fold);
                }
            }
            _ => {}
        }
    }
    None
}

fn strip_cond_under(
    host: &HostModule,
    pinned: &SimplifyPinned,
    dead: &[bool],
    inner: ValueId,
    cond: ValueId,
    cond_is_true: bool,
    mut c2: ValueId,
) -> ValueId {
    for _ in 0..BOOL_CHAIN_DEPTH {
        let v = &host.module.values[c2.index()];
        if v.guard.is_some() || v.ty != Ty::BOOL {
            break;
        }
        let Op::Host(HostOp::BoolLogic { op: bop, lhs, rhs: Some(rhs) }) = v.op else {
            break;
        };
        let redundant_val = match bop {
            BoolOp::And => true,
            BoolOp::Or => false,
            BoolOp::Not => break,
        };
        let next = if known_bool_under_cond(host, &mut |u| u, cond, cond_is_true, lhs) == Some(redundant_val) {
            rhs
        } else if known_bool_under_cond(host, &mut |u| u, cond, cond_is_true, rhs) == Some(redundant_val) {
            lhs
        } else {
            break;
        };
        if next == inner
            || dead[next.index()]
            || pinned.is_twin(next)
            || host.module.values[next.index()].ty != Ty::BOOL
            || !owner_compatible(host, inner, next)
        {
            break;
        }
        c2 = next;
    }
    c2
}

#[allow(clippy::too_many_arguments)]
fn simplify_arm_under(
    host: &HostModule,
    pinned: &SimplifyPinned,
    dead: &[bool],
    inner: ValueId,
    inner_ty: Ty,
    cond: ValueId,
    cond_is_true: bool,
    mut arm: ValueId,
) -> ValueId {
    for _ in 0..BOOL_CHAIN_DEPTH {
        let av = &host.module.values[arm.index()];
        if av.guard.is_some() {
            break;
        }
        let next = match av.op {
            Op::Select { condition: c3, yes: y, no: z }
                if host.module.values[c3.index()].ty == Ty::BOOL =>
            {
                let Some(taken) = known_bool_under_cond(host, &mut |u| u, cond, cond_is_true, c3) else {
                    break;
                };
                if taken { y } else { z }
            }
            Op::Bitcast(src) => {
                let sv = &host.module.values[src.index()];
                if sv.guard.is_some() {
                    break;
                }
                let Op::Select { condition: c3, yes: y, no: z } = sv.op else {
                    break;
                };
                if host.module.values[c3.index()].ty != Ty::BOOL {
                    break;
                }
                let Some(taken) = known_bool_under_cond(host, &mut |u| u, cond, cond_is_true, c3) else {
                    break;
                };
                let chosen = if taken { y } else { z };
                let cv = &host.module.values[chosen.index()];
                if cv.guard.is_none()
                    && let Op::Bitcast(orig) = cv.op
                {
                    orig
                } else {
                    break;
                }
            }
            _ => break,
        };
        if next == inner
            || dead[next.index()]
            || pinned.is_twin(next)
            || host.module.values[next.index()].ty != inner_ty
            || !owner_compatible(host, inner, next)
            || (matches!(inner_ty, Ty::Desc(_)) && !desc_meta_compatible(host, arm, next))
        {
            break;
        }
        arm = next;
    }
    arm
}

#[allow(clippy::too_many_arguments)]
fn rewrite_single_use_bitcast_to_value(
    host: &mut HostModule,
    pinned: &SimplifyPinned,
    dead: &[bool],
    use_count: &mut [u32],
    arm: ValueId,
    src: ValueId,
    arm_ty: Ty,
    src_ty: Ty,
    chosen: ValueId,
) -> bool {
    if let (Ty::S(ds), Ty::S(ss)) = (arm_ty, src_ty)
        && ds != Scalar::Bool
        && ss != Scalar::Bool
        && ds.bits() == ss.bits()
        && let Some(k) = bits_of(host, &mut |u| u, chosen)
    {
        use_count[src.index()] = use_count[src.index()].saturating_sub(1);
        host.module.values[arm.index()].op = Op::Bits(k);
        return true;
    }
    if chosen != arm
        && !dead[chosen.index()]
        && !pinned.is_twin(chosen)
        && host.module.values[chosen.index()].ty == src_ty
        && owner_compatible(host, arm, chosen)
    {
        use_count[src.index()] = use_count[src.index()].saturating_sub(1);
        use_count[chosen.index()] = use_count[chosen.index()].saturating_add(1);
        host.module.values[arm.index()].op = Op::Bitcast(chosen);
        return true;
    }
    false
}

const NESTED_BITCAST_DEPTH: u8 = 4;

#[allow(clippy::too_many_arguments)]
fn try_simplify_single_use_bitcast_arm(
    host: &mut HostModule,
    pinned: &SimplifyPinned,
    dead: &[bool],
    use_count: &mut [u32],
    cond: ValueId,
    cond_is_true: bool,
    arm: ValueId,
    depth: u8,
) -> bool {
    if depth == 0 || use_count[arm.index()] != 1 || dead[arm.index()] || pinned.is_kept(arm) {
        return false;
    }
    let (arm_ty, src) = {
        let av = &host.module.values[arm.index()];
        if av.guard.is_some() {
            return false;
        }
        let Op::Bitcast(src) = av.op else {
            return false;
        };
        (av.ty, src)
    };
    let (src_ty, c2, y, z) = {
        let sv = &host.module.values[src.index()];
        if sv.guard.is_some() {
            return false;
        }
        let Op::Select { condition, yes, no } = sv.op else {
            return false;
        };
        if host.module.values[condition.index()].ty != Ty::BOOL {
            return false;
        }
        (sv.ty, condition, yes, no)
    };
    if let Some(taken) = known_bool_under_cond(host, &mut |u| u, cond, cond_is_true, c2) {
        let chosen = if taken { y } else { z };
        return rewrite_single_use_bitcast_to_value(host, pinned, dead, use_count, arm, src, arm_ty, src_ty, chosen);
    }
    let (mut changed, collapsed) =
        simplify_single_use_inner_select(host, pinned, dead, use_count, cond, cond_is_true, src, depth - 1);
    if let Some(chosen) = collapsed {
        changed |= rewrite_single_use_bitcast_to_value(host, pinned, dead, use_count, arm, src, arm_ty, src_ty, chosen);
    }
    changed
}

#[allow(clippy::too_many_arguments)]
fn simplify_single_use_inner_select(
    host: &mut HostModule,
    pinned: &SimplifyPinned,
    dead: &[bool],
    use_count: &mut [u32],
    cond: ValueId,
    cond_is_true: bool,
    inner: ValueId,
    depth: u8,
) -> (bool, Option<ValueId>) {
    if depth == 0 || use_count[inner.index()] != 1 || dead[inner.index()] || pinned.is_kept(inner) {
        return (false, None);
    }
    let (inner_ty, c2, a, b) = {
        let iv = &host.module.values[inner.index()];
        if iv.guard.is_some() {
            return (false, None);
        }
        let Op::Select { condition, yes, no } = iv.op else {
            return (false, None);
        };
        if host.module.values[condition.index()].ty != Ty::BOOL {
            return (false, None);
        }
        (iv.ty, condition, yes, no)
    };
    let mut new_c2 = strip_cond_under(host, pinned, dead, inner, cond, cond_is_true, c2);
    let mut new_a = simplify_arm_under(host, pinned, dead, inner, inner_ty, cond, cond_is_true, a);
    let mut new_b = simplify_arm_under(host, pinned, dead, inner, inner_ty, cond, cond_is_true, b);
    if let Some(inv_c) = unwrap_not(host, &mut |u| u, new_c2)
        && inv_c != inner
        && !dead[inv_c.index()]
        && !pinned.is_twin(inv_c)
        && host.module.values[inv_c.index()].ty == Ty::BOOL
        && owner_compatible(host, inner, inv_c)
    {
        new_c2 = inv_c;
        std::mem::swap(&mut new_a, &mut new_b);
    }
    let mut changed = false;
    if (new_c2, new_a, new_b) != (c2, a, b) {
        for old in [c2, a, b] {
            use_count[old.index()] = use_count[old.index()].saturating_sub(1);
        }
        for new in [new_c2, new_a, new_b] {
            use_count[new.index()] = use_count[new.index()].saturating_add(1);
        }
        host.module.values[inner.index()].op = Op::Select { condition: new_c2, yes: new_a, no: new_b };
        changed = true;
    }
    changed |= try_simplify_single_use_bitcast_arm(
        host,
        pinned,
        dead,
        use_count,
        cond,
        cond_is_true,
        new_a,
        depth - 1,
    );
    changed |= try_simplify_single_use_bitcast_arm(
        host,
        pinned,
        dead,
        use_count,
        cond,
        cond_is_true,
        new_b,
        depth - 1,
    );
    let collapsed = (new_a == new_b).then_some(new_a);
    (changed, collapsed)
}

pub(super) fn simplify_nested_select_arms(
    host: &mut HostModule,
    pinned: &SimplifyPinned,
    dead: &[bool],
    replaced: &[Option<ValueId>],
) -> (bool, Vec<(ValueId, ValueId)>) {
    let mut use_count = count_live_uses(host, &|v| dead[v.index()]);
    let mut changed = false;
    let mut extra_pairs = Vec::new();
    let n_blocks = host.module.blocks.len();
    for bi in (0..n_blocks).rev() {
        let inst_len = host.module.blocks[bi].instructions.len();
        for ii in (0..inst_len).rev() {
            let outer = host.module.blocks[bi].instructions[ii];
            if dead[outer.index()] || (use_count[outer.index()] == 0 && !pinned.is_kept(outer)) {
                continue;
            }
            let (outer_ty, cond, mut yes, mut no) = {
                let ov = &host.module.values[outer.index()];
                if ov.guard.is_some() {
                    continue;
                }
                let Op::Select { condition, yes, no } = ov.op else {
                    continue;
                };
                if host.module.values[condition.index()].ty != Ty::BOOL {
                    continue;
                }
                (ov.ty, condition, yes, no)
            };
            let mut outer_arm_changed = false;
            for (is_yes, arm) in [(true, &mut yes), (false, &mut no)] {
                let cur_arm = *arm;
                let (arm_changed, collapsed) = simplify_single_use_inner_select(
                    host,
                    pinned,
                    dead,
                    &mut use_count,
                    cond,
                    is_yes,
                    cur_arm,
                    NESTED_BITCAST_DEPTH,
                );
                changed |= arm_changed;
                if let Some(val) = collapsed
                    && !pinned.is_kept(outer)
                    && val != outer
                    && !dead[val.index()]
                    && !pinned.is_twin(val)
                    && host.module.values[val.index()].ty == outer_ty
                    && owner_compatible(host, outer, val)
                    && (!matches!(outer_ty, Ty::Desc(_)) || desc_meta_compatible(host, cur_arm, val))
                {
                    use_count[cur_arm.index()] = use_count[cur_arm.index()].saturating_sub(1);
                    use_count[val.index()] = use_count[val.index()].saturating_add(1);
                    *arm = val;
                    outer_arm_changed = true;
                } else if !arm_changed {
                    changed |= try_simplify_single_use_bitcast_arm(
                        host,
                        pinned,
                        dead,
                        &mut use_count,
                        cond,
                        is_yes,
                        cur_arm,
                        NESTED_BITCAST_DEPTH,
                    );
                }
            }
            if outer_arm_changed {
                host.module.values[outer.index()].op = Op::Select { condition: cond, yes, no };
                changed = true;
                if yes == no
                    && replaced[outer.index()].is_none()
                    && !pinned.is_kept(outer)
                    && can_forward(host, pinned, outer, yes)
                {
                    extra_pairs.push((outer, yes));
                }
            }
        }
    }
    (changed, extra_pairs)
}

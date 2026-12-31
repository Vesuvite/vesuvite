mod fp_fold;
mod int_fold;
mod phi_fold;
mod select_fold;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod w21_tests;
#[cfg(test)]
mod w23_tests;

pub(in crate::v2::opt::post) use int_fold::invert_single_use_not_cmps;
pub(in crate::v2::opt::post) use phi_fold::{PhiArmsKey, trivial_phi_target};

use super::{PostCtx, PostPinned, desc_meta, forward, guest_owned, owner, owner_compatible, sweep};
use crate::v2::certify::live_values;
use crate::v2::cfg::Terminator;
#[cfg(test)]
use crate::v2::contracts::WaveModel;
use crate::v2::contracts::{Phase, V2Error};
use crate::v2::host::{DescFlags, DescRepr, HostModule, HostRemap, PostRemap, SliceOwner};
#[cfg(test)]
use crate::v2::ir::{CmpOp, IntOp};
use crate::v2::ir::{BoolOp, FxMap, HostOp, Op, Scalar, Ty, ValueId};
use crate::v2::pass::PassSpec;
use fp_fold::fold_fp;
use int_fold::{LocalKey, are_complementary_int_cmp, fold_int, local_cse_key};
use phi_fold::PhiFoldState;
use select_fold::{fold_select, simplify_nested_select_arms};

pub(in crate::v2) const SPEC: PassSpec = PassSpec::optional("post::simplify", Phase::Wave);

const MAX_ROUNDS: usize = 4;
pub(super) const BOOL_CHAIN_DEPTH: usize = 8;
const BOOL_TERM_CAP: usize = 16;

#[derive(Clone, Debug, PartialEq)]
pub(in crate::v2::opt::post) enum AlgFold {
    Forward(ValueId),
    Rewrite(Op),
}

pub(super) struct SimplifyPinned {
    base: PostPinned,
}

impl SimplifyPinned {
    fn compute(host: &HostModule, ctx: &PostCtx<'_>) -> Self {
        let mut base = PostPinned::compute(host, ctx);
        let kept = base.kept_mut();
        for &k in host.mem_meta.mem_plan.keys() {
            if let Some(slot) = kept.get_mut(k.index()) {
                *slot = true;
            }
        }
        for (i, v) in host.module.values.iter().enumerate() {
            let id = ValueId(i as u32);
            if guest_owned(host, ctx, id)
                || v.guard.is_some()
                || v.ty == Ty::Effect
                || matches!(
                    v.op,
                    Op::EntryEffect
                        | Op::EntryExec
                        | Op::Mem(_)
                        | Op::Io(_)
                        | Op::Refused(_)
                        | Op::DescriptorPhi(_)
                )
            {
                kept[i] = true;
            }
        }
        Self { base }
    }

    #[inline]
    pub(super) fn is_kept(&self, v: ValueId) -> bool {
        self.base.is_kept(v)
    }

    #[inline]
    pub(super) fn is_twin(&self, v: ValueId) -> bool {
        self.base.is_twin(v)
    }

    #[inline]
    pub(super) fn is_block(&self, b: usize) -> bool {
        self.base.is_block(b)
    }

    #[inline]
    fn kept_slice(&self) -> &[bool] {
        self.base.kept_slice()
    }
}

pub(super) fn resolve(to: &mut [ValueId], v: ValueId) -> ValueId {
    let first = to[v.index()];
    if first == v {
        return v;
    }
    let mut cur = first;
    while to[cur.index()] != cur {
        cur = to[cur.index()];
    }
    let mut p = v;
    while p != cur {
        let next = to[p.index()];
        to[p.index()] = cur;
        p = next;
    }
    cur
}

pub(super) fn can_forward(host: &HostModule, pinned: &SimplifyPinned, id: ValueId, target: ValueId) -> bool {
    target != id
        && !pinned.is_twin(target)
        && host.module.values[target.index()].ty == host.module.values[id.index()].ty
        && owner_compatible(host, id, target)
        && super::desc_meta_compatible(host, id, target)
}

pub(super) fn is_bits_op(host: &HostModule, v: ValueId) -> bool {
    let val = &host.module.values[v.index()];
    val.guard.is_none() && matches!(val.op, Op::Bits(_))
}

fn const_bits(
    host: &HostModule,
    resolve: &mut impl FnMut(ValueId) -> ValueId,
    v: ValueId,
    depth: u8,
) -> Option<u64> {
    let rv = resolve(v);
    let val = &host.module.values[rv.index()];
    if val.guard.is_some() {
        return None;
    }
    match &val.op {
        Op::Bits(k) => match val.ty {
            Ty::S(Scalar::Bool) => Some(u64::from(*k != 0)),
            Ty::S(s) => Some(*k & width_mask(s.bits())),
            _ => None,
        },
        Op::Bitcast(src) if depth > 0 => {
            let src_id = resolve(*src);
            let sv = &host.module.values[src_id.index()];
            match (val.ty, sv.ty) {
                (Ty::S(dst_s), Ty::S(src_s))
                    if dst_s != Scalar::Bool && src_s != Scalar::Bool && dst_s.bits() == src_s.bits() =>
                {
                    const_bits(host, resolve, src_id, depth - 1)
                }
                (Ty::S(Scalar::U64 | Scalar::F64), Ty::V(Scalar::U32 | Scalar::F32, 2))
                    if sv.guard.is_none() =>
                {
                    let Op::Compose(parts) = &sv.op else { return None };
                    let &[lo, hi] = parts.as_slice() else { return None };
                    let lo_b = const_bits(host, resolve, lo, depth - 1)?;
                    let hi_b = const_bits(host, resolve, hi, depth - 1)?;
                    Some((lo_b & 0xffff_ffff) | ((hi_b & 0xffff_ffff) << 32))
                }
                _ => None,
            }
        }
        Op::Compose(parts) if depth > 0 => {
            if !matches!(val.ty, Ty::S(Scalar::U64 | Scalar::F64)) {
                return None;
            }
            let &[lo, hi] = parts.as_slice() else { return None };
            let (lv, hv) = (resolve(lo), resolve(hi));
            let (lt, ht) = (host.module.values[lv.index()].ty, host.module.values[hv.index()].ty);
            let (Ty::S(ls), Ty::S(hs)) = (lt, ht) else { return None };
            if ls == Scalar::Bool || hs == Scalar::Bool || ls.bits() != 32 || hs.bits() != 32 {
                return None;
            }
            let lo_b = const_bits(host, resolve, lv, depth - 1)?;
            let hi_b = const_bits(host, resolve, hv, depth - 1)?;
            Some((lo_b & 0xffff_ffff) | ((hi_b & 0xffff_ffff) << 32))
        }
        _ => None,
    }
}

pub(super) fn bits_of(host: &HostModule, resolve: &mut impl FnMut(ValueId) -> ValueId, v: ValueId) -> Option<u64> {
    const_bits(host, resolve, v, 4)
}

pub(super) fn int_scalar_bits(ty: Ty) -> Option<u32> {
    match ty {
        Ty::S(Scalar::U16) => Some(16),
        Ty::S(Scalar::U32) => Some(32),
        Ty::S(Scalar::U64) => Some(64),
        _ => None,
    }
}

pub(super) fn width_mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}

pub(super) fn unwrap_not(
    host: &HostModule,
    resolve: &mut impl FnMut(ValueId) -> ValueId,
    v: ValueId,
) -> Option<ValueId> {
    let rv = resolve(v);
    let val = &host.module.values[rv.index()];
    if val.guard.is_none()
        && let Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs, rhs: None }) = val.op
    {
        Some(resolve(lhs))
    } else {
        None
    }
}

pub(super) fn has_bool_term(
    host: &HostModule,
    resolve: &mut impl FnMut(ValueId) -> ValueId,
    op: BoolOp,
    root: ValueId,
    needle: ValueId,
    depth: usize,
) -> bool {
    let cur = resolve(root);
    if cur == needle {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let v = &host.module.values[cur.index()];
    if v.guard.is_some() {
        return false;
    }
    if let Op::Host(HostOp::BoolLogic { op: bop, lhs, rhs: Some(r) }) = v.op
        && bop == op
    {
        return has_bool_term(host, resolve, op, lhs, needle, depth - 1)
            || has_bool_term(host, resolve, op, r, needle, depth - 1);
    }
    false
}

fn collect_bool_terms(
    host: &HostModule,
    resolve: &mut impl FnMut(ValueId) -> ValueId,
    op: BoolOp,
    root: ValueId,
    depth: usize,
    out: &mut [ValueId; BOOL_TERM_CAP],
    len: &mut usize,
) -> bool {
    let cur = resolve(root);
    let v = &host.module.values[cur.index()];
    if v.guard.is_none()
        && let Op::Host(HostOp::BoolLogic { op: bop, lhs, rhs: Some(r) }) = v.op
        && bop == op
    {
        if depth == 0 {
            if !out[..*len].contains(&cur) && *len < BOOL_TERM_CAP {
                out[*len] = cur;
                *len += 1;
            }
            return false;
        }
        let l_ok = collect_bool_terms(host, resolve, op, lhs, depth - 1, out, len);
        let r_ok = collect_bool_terms(host, resolve, op, r, depth - 1, out, len);
        return l_ok && r_ok;
    }
    if out[..*len].contains(&cur) {
        return true;
    }
    if *len < BOOL_TERM_CAP {
        out[*len] = cur;
        *len += 1;
        true
    } else {
        false
    }
}

fn fold_bool_logic(
    host: &HostModule,
    op: BoolOp,
    raw_lhs: ValueId,
    raw_rhs: Option<ValueId>,
    resolve: &mut impl FnMut(ValueId) -> ValueId,
    can_forward: &mut impl FnMut(ValueId) -> bool,
) -> Option<AlgFold> {
    if op == BoolOp::Not && raw_rhs.is_none() {
        let lhs = resolve(raw_lhs);
        if let Some(k) = bits_of(host, resolve, lhs) {
            return Some(AlgFold::Rewrite(Op::Bits(u64::from(k == 0))));
        }
        return unwrap_not(host, resolve, lhs).filter(|&i| can_forward(i)).map(AlgFold::Forward);
    }
    let Some(raw_r) = raw_rhs else { return None };
    let (absorb_val, dual) = match op {
        BoolOp::And => (0u64, BoolOp::Or),
        BoolOp::Or => (1u64, BoolOp::And),
        BoolOp::Not => return None,
    };
    let lhs = resolve(raw_lhs);
    let r = resolve(raw_r);
    if lhs == r && can_forward(lhs) {
        return Some(AlgFold::Forward(lhs));
    }
    let is_absorb = |k: u64| if absorb_val == 0 { k == 0 } else { k != 0 };
    let (kb_l, kb_r) = (bits_of(host, resolve, lhs), bits_of(host, resolve, r));
    match (kb_l, kb_r) {
        (Some(k1), Some(k2)) if is_absorb(k1) && is_absorb(k2) => {
            return Some(if is_bits_op(host, lhs) && can_forward(lhs) {
                AlgFold::Forward(lhs)
            } else if is_bits_op(host, r) && can_forward(r) {
                AlgFold::Forward(r)
            } else {
                AlgFold::Rewrite(Op::Bits(absorb_val))
            });
        }
        (Some(k), _) if is_absorb(k) => {
            return Some(if is_bits_op(host, lhs) && can_forward(lhs) {
                AlgFold::Forward(lhs)
            } else {
                AlgFold::Rewrite(Op::Bits(absorb_val))
            });
        }
        (_, Some(k)) if is_absorb(k) => {
            return Some(if is_bits_op(host, r) && can_forward(r) {
                AlgFold::Forward(r)
            } else {
                AlgFold::Rewrite(Op::Bits(absorb_val))
            });
        }
        (Some(_), Some(_)) => {
            return Some(if is_bits_op(host, r) && can_forward(r) {
                AlgFold::Forward(r)
            } else if is_bits_op(host, lhs) && can_forward(lhs) {
                AlgFold::Forward(lhs)
            } else {
                AlgFold::Rewrite(Op::Bits(1 - absorb_val))
            });
        }
        (Some(_), _) => return can_forward(r).then_some(AlgFold::Forward(r)),
        (_, Some(_)) => return can_forward(lhs).then_some(AlgFold::Forward(lhs)),
        _ => {}
    }
    let mut l_terms = [ValueId(0); BOOL_TERM_CAP];
    let mut l_len = 0usize;
    let l_full = collect_bool_terms(host, resolve, op, lhs, BOOL_CHAIN_DEPTH, &mut l_terms, &mut l_len);
    let mut r_terms = [ValueId(0); BOOL_TERM_CAP];
    let mut r_len = 0usize;
    let r_full = collect_bool_terms(host, resolve, op, r, BOOL_CHAIN_DEPTH, &mut r_terms, &mut r_len);
    let (ls, rs) = (&l_terms[..l_len], &r_terms[..r_len]);
    for &lt in ls {
        let lt_not = unwrap_not(host, resolve, lt);
        for &rt in rs {
            if lt_not == Some(rt)
                || unwrap_not(host, resolve, rt) == Some(lt)
                || are_complementary_int_cmp(host, resolve, lt, rt)
            {
                return Some(AlgFold::Rewrite(Op::Bits(absorb_val)));
            }
        }
    }
    if ((r_full && rs.iter().all(|t| ls.contains(t)))
        || has_bool_term(host, resolve, op, lhs, r, BOOL_CHAIN_DEPTH)
        || ls.iter().any(|&t| has_bool_term(host, resolve, dual, r, t, BOOL_CHAIN_DEPTH)))
        && can_forward(lhs)
    {
        return Some(AlgFold::Forward(lhs));
    }
    if ((l_full && ls.iter().all(|t| rs.contains(t)))
        || has_bool_term(host, resolve, op, r, lhs, BOOL_CHAIN_DEPTH)
        || rs.iter().any(|&t| has_bool_term(host, resolve, dual, lhs, t, BOOL_CHAIN_DEPTH)))
        && can_forward(r)
    {
        return Some(AlgFold::Forward(r));
    }
    None
}

pub(in crate::v2::opt::post) fn algebraic_fold(
    host: &HostModule,
    id: ValueId,
    resolve: &mut impl FnMut(ValueId) -> ValueId,
    can_forward: &mut impl FnMut(ValueId) -> bool,
    can_use: &impl Fn(ValueId) -> bool,
) -> Option<AlgFold> {
    let v = &host.module.values[id.index()];
    if v.guard.is_some() {
        return None;
    }
    let ty = v.ty;
    match &v.op {
        Op::Host(HostOp::BoolLogic { op, lhs, rhs }) if ty == Ty::BOOL => {
            fold_bool_logic(host, *op, *lhs, *rhs, resolve, can_forward)
        }
        Op::Select { condition, yes, no } => {
            fold_select(host, id, ty, *condition, *yes, *no, resolve, can_forward, can_use)
        }
        Op::Int(iop, args) => fold_int(host, ty, *iop, args.as_slice(), resolve, can_forward, can_use),
        Op::Fp(fop, args, mode) => fold_fp(host, ty, *fop, args.as_slice(), *mode, resolve, can_forward, can_use),
        Op::Bitcast(src0) => {
            let src = resolve(*src0);
            let sv = &host.module.values[src.index()];
            if sv.ty == ty && can_forward(src) {
                return Some(AlgFold::Forward(src));
            }
            if sv.guard.is_none() {
                if let Op::Bitcast(inner0) = sv.op {
                    let inner = resolve(inner0);
                    if host.module.values[inner.index()].ty == ty && can_forward(inner) {
                        return Some(AlgFold::Forward(inner));
                    }
                }
                if matches!(ty, Ty::S(s) if s != Scalar::Bool)
                    && let Some(k) = const_bits(host, resolve, id, 4)
                {
                    return Some(AlgFold::Rewrite(Op::Bits(k)));
                }
            }
            None
        }
        Op::Extract { value, index } => {
            let src = resolve(*value);
            let sv = &host.module.values[src.index()];
            if sv.guard.is_none() {
                if let Op::Compose(parts) = &sv.op
                    && let Some(&elem0) = parts.get(usize::from(*index))
                    && parts.iter().all(|&p| host.module.values[resolve(p).index()].ty == ty)
                {
                    let elem = resolve(elem0);
                    if can_forward(elem) {
                        return Some(AlgFold::Forward(elem));
                    }
                }
                if let (Ty::S(src_s), Ty::S(dst_s)) = (sv.ty, ty)
                    && src_s != Scalar::Bool
                    && dst_s != Scalar::Bool
                    && src_s.bits() > dst_s.bits()
                    && src_s.bits().is_multiple_of(dst_s.bits())
                    && let Some(k) = const_bits(host, resolve, src, 4)
                {
                    let shift = u32::from(*index) * dst_s.bits();
                    if shift < src_s.bits() {
                        return Some(AlgFold::Rewrite(Op::Bits((k >> shift) & width_mask(dst_s.bits()))));
                    }
                }
            }
            None
        }
        Op::Compose(parts) => {
            if matches!(ty, Ty::S(Scalar::U64 | Scalar::F64))
                && let Some(k) = const_bits(host, resolve, id, 4)
            {
                return Some(AlgFold::Rewrite(Op::Bits(k)));
            }
            let total_bits = ty.bits()?;
            let n = parts.len();
            if n < 2 || !total_bits.is_multiple_of(n as u32) {
                return None;
            }
            let part_bits = total_bits / n as u32;
            let mut base: Option<ValueId> = None;
            for (idx, &p0) in parts.iter().enumerate() {
                let p = resolve(p0);
                let pv = &host.module.values[p.index()];
                if pv.guard.is_some() || pv.ty.bits() != Some(part_bits) {
                    return None;
                }
                let Op::Extract { value, index } = pv.op else { return None };
                if usize::from(index) != idx {
                    return None;
                }
                let src = resolve(value);
                match base {
                    None => base = Some(src),
                    Some(prev) if prev == src => {}
                    _ => return None,
                }
            }
            let src = base?;
            if host.module.values[src.index()].ty == ty && can_forward(src) {
                Some(AlgFold::Forward(src))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn dead_values(host: &HostModule, ctx: &PostCtx<'_>, pinned: &SimplifyPinned) -> Vec<bool> {
    let m = &host.module;
    let quad = ctx.execution.quad_derivatives;
    let mut work: Vec<ValueId> = Vec::new();
    for (i, &p) in pinned.kept_slice().iter().enumerate() {
        if p {
            work.push(ValueId(i as u32));
        }
    }
    for b in &m.blocks {
        work.push(b.exec.0);
        work.extend(b.terminator.edges().map(|e| e.exec.0));
        match b.terminator {
            Terminator::If { condition, .. } => work.push(condition),
            Terminator::Switch { selector, .. } => work.push(selector),
            _ => {}
        }
    }
    for (i, v) in m.values.iter().enumerate() {
        let root = v.ty == Ty::Effect
            || v.op.traits().effect.is_some()
            || (!host.mem_meta.sealed && matches!(v.op, Op::DescriptorPhi(_)))
            || matches!(v.op, Op::EntryEffect | Op::EntryExec | Op::Refused(_))
            || matches!(
                v.op,
                Op::Host(
                    HostOp::VoteClear
                        | HostOp::VotePublish { .. }
                        | HostOp::VoteRead { .. }
                        | HostOp::ScratchStore { .. }
                )
            )
            || (quad && v.op.uses_quad_derivatives(m.stage));
        if root {
            work.push(ValueId(i as u32));
        }
    }
    let paired = !host.half_origin.is_empty();
    let mut live = live_values(m.values.len(), work, |v, out| {
        host.for_each_inst_input(v, paired, |u| out.push(u));
    });
    for b in &mut live {
        *b = !*b;
    }
    live
}

pub(in crate::v2) fn run(host: &mut HostModule, ctx: &PostCtx<'_>) -> Result<HostRemap, V2Error> {
    let n_init = host.module.values.len();
    let blocks = host.module.blocks.len();
    let pinned = SimplifyPinned::compute(host, ctx);
    let mut phi_fold = PhiFoldState::maybe_new(host, &pinned);
    let mut to: Vec<ValueId> = (0..n_init as u32).map(ValueId).collect();
    let mut pairs: Vec<(ValueId, ValueId)> = Vec::new();
    type BlockKey = (LocalKey, Ty, SliceOwner, Option<DescRepr>, DescFlags);
    // A value seen holds only in the block visit it carries.
    let mut local_seen: FxMap<BlockKey, (u32, ValueId)> = FxMap::default();
    let mut visit = 0u32;

    for _ in 0..MAX_ROUNDS {
        let mut round_changed = false;
        for bi in 0..host.module.blocks.len() {
            let start_ii = if let Some(pf) = phi_fold.as_mut() {
                let (phi_end, phi_changed) = pf.fold_block_phis(host, &pinned, bi, &mut to, &mut pairs);
                round_changed |= phi_changed;
                phi_end
            } else {
                0
            };
            visit += 1;
            let len = host.module.blocks[bi].instructions.len();
            for ii in start_ii..len {
                let id = host.module.blocks[bi].instructions[ii];
                if to[id.index()] != id {
                    continue;
                }
                if !pinned.is_kept(id) {
                    for _ in 0..MAX_ROUNDS {
                        let fold = algebraic_fold(
                            host,
                            id,
                            &mut |u| resolve(&mut to, u),
                            &mut |t| can_forward(host, &pinned, id, t),
                            &|u| u != id && !pinned.is_twin(u) && owner_compatible(host, id, u),
                        );
                        match fold {
                            Some(AlgFold::Forward(target)) => {
                                to[id.index()] = target;
                                pairs.push((id, target));
                                round_changed = true;
                                break;
                            }
                            Some(AlgFold::Rewrite(new_op)) => {
                                host.module.values[id.index()].op = new_op;
                                round_changed = true;
                            }
                            None => break,
                        }
                    }
                    if to[id.index()] != id {
                        continue;
                    }
                }
                let v = &host.module.values[id.index()];
                if v.guard.is_none()
                    && let Some(lk) = local_cse_key(&v.op, &mut |u| resolve(&mut to, u))
                {
                    let (repr, flags) = desc_meta(host, id);
                    let bk = (lk, v.ty, owner(host, id), repr, flags);
                    let seen = local_seen.entry(bk).or_insert((0, id));
                    if seen.0 == visit {
                        let dom_id = seen.1;
                        if !pinned.is_kept(id) && can_forward(host, &pinned, id, dom_id) {
                            to[id.index()] = dom_id;
                            pairs.push((id, dom_id));
                            round_changed = true;
                        }
                    } else if !pinned.is_twin(id) {
                        *seen = (visit, id);
                    }
                }
            }
        }
        if !round_changed {
            break;
        }
    }

    if let Some(pf) = phi_fold {
        pf.finish(host);
    }

    let n_now = host.module.values.len();
    let mut replaced: Vec<Option<ValueId>> = vec![None; n_now];
    if !pairs.is_empty() {
        forward(host, &mut replaced, pairs);
    }

    if host.lowering_meta.predicates_lowered {
        for i in 0..n_now {
            let clear = host.module.values[i].guard.is_none()
                && match &host.module.values[i].op {
                    Op::Mem(a) => a.guard.is_some_and(|g| {
                        !pinned.is_twin(g)
                            && const_bits(host, &mut |u| u, g, 4).is_some_and(|k| k != 0)
                    }),
                    _ => false,
                };
            if clear && let Op::Mem(a) = &mut host.module.values[i].op {
                a.guard = None;
            }
        }
    }

    let mut dead = dead_values(host, ctx, &pinned);
    let (sel_changed, extra_pairs) = simplify_nested_select_arms(host, &pinned, &dead, &replaced);
    let had_extra = !extra_pairs.is_empty();
    if had_extra {
        forward(host, &mut replaced, extra_pairs);
    }
    if sel_changed || had_extra {
        dead = dead_values(host, ctx, &pinned);
    }

    if invert_single_use_not_cmps(
        host,
        ctx,
        |v| dead[v.index()],
        |v| pinned.is_kept(v),
        |v| pinned.is_twin(v),
    ) {
        dead = dead_values(host, ctx, &pinned);
    }

    let grown = PostRemap::grown(n_init, n_now);
    if !dead.iter().any(|&d| d) {
        return Ok(HostRemap::values_only(grown, blocks));
    }
    let swept = sweep(host, dead, &replaced)?;
    let values = grown.compose(&swept)?;
    Ok(HostRemap::values_only(values, blocks))
}

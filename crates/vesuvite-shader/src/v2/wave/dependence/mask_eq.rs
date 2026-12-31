use crate::v2::ir::{DescriptorArm, Scalar, Value};
use super::*;

fn mask_subset_walk(m: &Module, root: ValueId, is_base: impl Fn(ValueId, &Value) -> bool) -> bool {
    fn merge_dep(a: Option<usize>, b: Option<usize>) -> Option<usize> {
        match (a, b) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (x, y) => x.or(y),
        }
    }
    fn walk<F: Fn(ValueId, &Value) -> bool>(
        m: &Module,
        a: ValueId,
        is_base: &F,
        depth: u8,
        visiting: &mut Vec<ValueId>,
        proved: &mut FxSet<ValueId>,
    ) -> (bool, Option<usize>) {
        if proved.contains(&a) {
            return (true, None);
        }
        if let Some(pos) = visiting.iter().position(|&x| x == a) {
            return (true, Some(pos));
        }
        let Some(v) = m.values.get(a.index()) else {
            return (false, None);
        };
        if is_base(a, v) {
            return (true, None);
        }
        if depth == 0 {
            return (false, None);
        }
        let my_pos = visiting.len();
        visiting.push(a);
        let (ok, dep) = match &v.op {
            Op::Mask(MaskOp::And, args) => {
                let mut res = (false, None);
                for &x in args.as_slice() {
                    let r = walk(m, x, is_base, depth - 1, visiting, proved);
                    if r.0 {
                        res = r;
                        break;
                    }
                }
                res
            }
            Op::Mask(MaskOp::AndN2, args) => args
                .as_slice()
                .first()
                .map_or((false, None), |&x| walk(m, x, is_base, depth - 1, visiting, proved)),
            Op::Mask(MaskOp::Or | MaskOp::Xor, args) if !args.as_slice().is_empty() => {
                let mut dep = None;
                let mut ok = true;
                for &x in args.as_slice() {
                    let (c_ok, c_dep) = walk(m, x, is_base, depth - 1, visiting, proved);
                    if !c_ok {
                        ok = false;
                        break;
                    }
                    dep = merge_dep(dep, c_dep);
                }
                (ok, dep)
            }
            Op::Select { yes, no, .. } if v.ty == Ty::Mask && v.guard.is_none() => {
                let (y_ok, y_dep) = walk(m, *yes, is_base, depth - 1, visiting, proved);
                if !y_ok {
                    (false, None)
                } else {
                    let (n_ok, n_dep) = walk(m, *no, is_base, depth - 1, visiting, proved);
                    (n_ok, merge_dep(y_dep, n_dep))
                }
            }
            Op::Phi(arms) if !arms.is_empty() => {
                let mut dep = None;
                let mut ok = true;
                for &(_, x) in arms {
                    if x == a {
                        continue;
                    }
                    let (c_ok, c_dep) = walk(m, x, is_base, depth - 1, visiting, proved);
                    if !c_ok {
                        ok = false;
                        break;
                    }
                    dep = merge_dep(dep, c_dep);
                }
                (ok, dep)
            }
            _ => (false, None),
        };
        visiting.pop();
        if !ok {
            return (false, None);
        }
        // Only cache unconditional proofs; proofs relying on an ancestor in `visiting` stay tentative until that ancestor succeeds.
        if dep.is_none_or(|d| d >= my_pos) {
            proved.insert(a);
            (true, None)
        } else {
            (true, dep)
        }
    }
    walk(m, root, &is_base, 16, &mut Vec::new(), &mut FxSet::default()).0
}

/// True when mask `a` is provably a subset of mask `b` (`a ⊆ b`).
pub(in crate::v2) fn mask_sub(m: &Module, a: ValueId, b: ValueId) -> bool {
    a == b || mask_subset_walk(m, a, |id, v| id == b || matches!(v.op, Op::Bits(0)))
}

/// True when `mask` is provably a subset of `EntryExec` (never sets bits outside this subgroup's launched lanes).
pub(super) fn mask_within_entry(m: &Module, mask: ValueId) -> bool {
    mask_subset_walk(m, mask, |_, v| {
        matches!(v.op, Op::EntryExec | Op::Bits(0) | Op::Mask(MaskOp::Launch | MaskOp::Ballot, _))
    })
}

pub(super) fn negated_bool_of(m: &Module, c: ValueId) -> Option<ValueId> {
    let val = m.values.get(c.index())?;
    if val.ty != Ty::BOOL {
        return None;
    }
    match &val.op {
        Op::Int(IntOp::Not, a) => a.as_slice().first().copied(),
        Op::Select { condition, yes, no }
            if matches!(m.values.get(yes.index()).map(|v| &v.op), Some(Op::Bits(0)))
                && matches!(m.values.get(no.index()).map(|v| &v.op), Some(Op::Bits(1))) =>
        {
            Some(*condition)
        }
        _ => None,
    }
}

pub(super) fn lane_bit_of(m: &Module, c: ValueId) -> Option<(ValueId, bool)> {
    match &m.values.get(c.index())?.op {
        Op::Mask(MaskOp::LaneBit, a) => a.as_slice().first().copied().map(|x| (x, false)),
        _ => {
            let inner = negated_bool_of(m, c)?;
            match &m.values.get(inner.index())?.op {
                Op::Mask(MaskOp::LaneBit, b) => b.as_slice().first().copied().map(|y| (y, true)),
                _ => None,
            }
        }
    }
}

fn matching_bit_width(a: Ty, b: Ty) -> bool {
    a == b
        || (a.is_data()
            && b.is_data()
            && a.scalar() != Some(Scalar::Bool)
            && b.scalar() != Some(Scalar::Bool)
            && a.bits().is_some()
            && a.bits() == b.bits())
}

/// True when `taken` equals `skip` for every lane where `LaneBit(mask_e)` is false.
pub(super) fn val_eq_outside_mask(m: &Module, taken: ValueId, skip: ValueId, mask_e: ValueId, inside: &FxSet<usize>) -> bool {
    #[allow(clippy::too_many_arguments)]
    fn walk_extract(
        m: &Module,
        cur: ValueId,
        index: u8,
        skip: ValueId,
        mask_e: ValueId,
        inside: &FxSet<usize>,
        depth: u8,
        visiting: &mut FxSet<(ValueId, ValueId)>,
        proved: &mut FxSet<(ValueId, ValueId)>,
        ex_visiting: &mut FxSet<(ValueId, u8, ValueId)>,
    ) -> bool {
        if depth == 0 || !ex_visiting.insert((cur, index, skip)) {
            return false;
        }
        let ok = if let Some(sv) = m.values.get(skip.index())
            && let Op::Extract { value: s_val, index: s_idx } = sv.op
            && s_idx == index
            && walk(m, cur, s_val, mask_e, inside, depth - 1, visiting, proved, ex_visiting)
        {
            true
        } else if let Some(v) = m.values.get(cur.index()) {
            match &v.op {
                Op::Bitcast(inner)
                    if v.guard.is_none()
                        && v.ty.bits().is_some()
                        && v.ty.bits() == m.values.get(inner.index()).and_then(|iv| iv.ty.bits()) =>
                {
                    walk_extract(m, *inner, index, skip, mask_e, inside, depth - 1, visiting, proved, ex_visiting)
                }
                Op::Compose(elems) => {
                    let skip_bits = m.values.get(skip.index()).and_then(|sv| sv.ty.bits());
                    skip_bits.is_some_and(|sb| {
                        elems.len() > index as usize
                            && elems.iter().all(|&e| m.values.get(e.index()).and_then(|ev| ev.ty.bits()) == Some(sb))
                            && v.ty.bits() == u32::try_from(elems.len()).ok().and_then(|n| sb.checked_mul(n))
                    }) && walk(m, elems[index as usize], skip, mask_e, inside, depth - 1, visiting, proved, ex_visiting)
                }
                Op::Select { condition, yes, no } => match lane_bit_of(m, *condition) {
                    Some((mask, false)) if mask_sub(m, mask, mask_e) => {
                        walk_extract(m, *no, index, skip, mask_e, inside, depth - 1, visiting, proved, ex_visiting)
                    }
                    Some((mask, true)) if mask_sub(m, mask, mask_e) => {
                        walk_extract(m, *yes, index, skip, mask_e, inside, depth - 1, visiting, proved, ex_visiting)
                    }
                    _ => {
                        walk_extract(m, *yes, index, skip, mask_e, inside, depth - 1, visiting, proved, ex_visiting)
                            && walk_extract(m, *no, index, skip, mask_e, inside, depth - 1, visiting, proved, ex_visiting)
                    }
                },
                Op::Phi(arms) if !arms.is_empty() && arms.iter().all(|&(e, _)| inside.contains(&e.from.0)) => {
                    arms.iter().all(|&(_, x)| {
                        x == cur || walk_extract(m, x, index, skip, mask_e, inside, depth - 1, visiting, proved, ex_visiting)
                    })
                }
                _ => false,
            }
        } else {
            false
        };
        ex_visiting.remove(&(cur, index, skip));
        ok
    }

    #[allow(clippy::too_many_arguments)]
    fn walk(
        m: &Module,
        cur: ValueId,
        skip: ValueId,
        mask_e: ValueId,
        inside: &FxSet<usize>,
        depth: u8,
        visiting: &mut FxSet<(ValueId, ValueId)>,
        proved: &mut FxSet<(ValueId, ValueId)>,
        ex_visiting: &mut FxSet<(ValueId, u8, ValueId)>,
    ) -> bool {
        if cur == skip || proved.contains(&(cur, skip)) || visiting.contains(&(cur, skip)) {
            return true;
        }
        if depth == 0 {
            return false;
        }
        let (Some(v), Some(sv)) = (m.values.get(cur.index()), m.values.get(skip.index())) else {
            return false;
        };
        if !matching_bit_width(v.ty, sv.ty) {
            return false;
        }
        if let (Op::Bits(a), Op::Bits(b)) = (&v.op, &sv.op)
            && a == b
        {
            return true;
        }
        if v.ty == Ty::Mask && sv.ty == Ty::Mask && mask_sub(m, cur, mask_e) && mask_sub(m, skip, mask_e) {
            return true;
        }
        visiting.insert((cur, skip));
        let mut ok = match &v.op {
            Op::Select { condition, yes, no } => match lane_bit_of(m, *condition) {
                Some((mask, false)) if mask_sub(m, mask, mask_e) => {
                    walk(m, *no, skip, mask_e, inside, depth - 1, visiting, proved, ex_visiting)
                }
                Some((mask, true)) if mask_sub(m, mask, mask_e) => {
                    walk(m, *yes, skip, mask_e, inside, depth - 1, visiting, proved, ex_visiting)
                }
                _ => {
                    walk(m, *yes, skip, mask_e, inside, depth - 1, visiting, proved, ex_visiting)
                        && walk(m, *no, skip, mask_e, inside, depth - 1, visiting, proved, ex_visiting)
                }
            },
            Op::Phi(arms) if !arms.is_empty() && arms.iter().all(|&(e, _)| inside.contains(&e.from.0)) => {
                arms.iter().all(|&(_, x)| x == cur || walk(m, x, skip, mask_e, inside, depth - 1, visiting, proved, ex_visiting))
            }
            Op::DescriptorPhi(arms) if !arms.is_empty() && arms.iter().all(|(e, _)| inside.contains(&e.from.0)) => {
                arms.iter().all(|(_, arm)| {
                    matches!(arm, DescriptorArm::Bound(x) if *x == cur || walk(m, *x, skip, mask_e, inside, depth - 1, visiting, proved, ex_visiting))
                })
            }
            Op::Extract { value, index } => {
                walk_extract(m, *value, *index, skip, mask_e, inside, depth - 1, visiting, proved, ex_visiting)
            }
            Op::Bitcast(x) if v.guard.is_none() => match sv.op {
                Op::Bitcast(sy) if sv.guard.is_none() => {
                    walk(m, *x, sy, mask_e, inside, depth - 1, visiting, proved, ex_visiting)
                }
                _ => walk(m, *x, skip, mask_e, inside, depth - 1, visiting, proved, ex_visiting),
            },
            Op::Compose(xs) => match &sv.op {
                Op::Compose(ys) if xs.len() == ys.len() => xs
                    .iter()
                    .zip(ys)
                    .all(|(&x, &y)| walk(m, x, y, mask_e, inside, depth - 1, visiting, proved, ex_visiting)),
                _ => false,
            },
            _ => false,
        };
        if !ok
            && !matches!(v.op, Op::Bitcast(_) if v.guard.is_none())
            && sv.guard.is_none()
            && let Op::Bitcast(sy) = sv.op
        {
            ok = walk(m, cur, sy, mask_e, inside, depth - 1, visiting, proved, ex_visiting);
        }
        visiting.remove(&(cur, skip));
        if ok {
            proved.insert((cur, skip));
        }
        ok
    }
    walk(
        m,
        taken,
        skip,
        mask_e,
        inside,
        32,
        &mut FxSet::default(),
        &mut FxSet::default(),
        &mut FxSet::default(),
    )
}

fn andn2_parent(m: &Module, comp: ValueId, req_mask: ValueId) -> Option<ValueId> {
    let v = m.values.get(comp.index())?;
    if v.guard.is_some() {
        return None;
    }
    let Op::Mask(MaskOp::AndN2, args) = &v.op else {
        return None;
    };
    let &[parent, sub] = args.as_slice() else {
        return None;
    };
    mask_sub(m, sub, req_mask).then_some(parent)
}

fn phi_edge_parent(m: &Module, e: EdgeId, u_blk: usize, req_mask: ValueId) -> Option<ValueId> {
    let Terminator::If { condition, yes, no } = m.blocks[e.from.0].terminator else {
        return None;
    };
    let comp = if e.successor == 1 && no.to.0 == u_blk {
        m.values
            .get(condition.index())
            .filter(|v| v.guard.is_none())
            .and_then(|v| any_mask_operand(&v.op))
    } else if e.successor == 0 && yes.to.0 == u_blk {
        negated_bool_of(m, condition).and_then(|inner| {
            m.values
                .get(inner.index())
                .filter(|v| v.guard.is_none())
                .and_then(|v| any_mask_operand(&v.op))
        })
    } else {
        None
    };
    comp.and_then(|c| andn2_parent(m, c, req_mask))
}

fn widen_phi_mask(m: &Module, u_blk: usize, req_mask: ValueId, edges: impl Iterator<Item = EdgeId>) -> ValueId {
    let mut parent: Option<ValueId> = None;
    for e in edges {
        let Some(p) = phi_edge_parent(m, e, u_blk, req_mask) else {
            return req_mask;
        };
        if let Some(prev) = parent
            && prev != p
        {
            return req_mask;
        }
        parent = Some(p);
    }
    parent.unwrap_or(req_mask)
}

pub(super) fn for_each_cfg_use(b: &crate::v2::cfg::Block, mut f: impl FnMut(ValueId)) {
    f(b.exec.0);
    if let Terminator::If { condition, .. } | Terminator::Switch { selector: condition, .. } = b.terminator {
        f(condition);
    }
    for edge in b.terminator.edges() {
        f(edge.exec.0);
    }
}

/// True when every observed reader of `root` only observes lanes where `LaneBit(mask_e)` is true.
#[allow(clippy::too_many_arguments)]
pub(super) fn only_observed_under_mask(
    m: &Module,
    root: ValueId,
    mask_e: ValueId,
    def_block: &[usize],
    users: &[Vec<ValueId>],
    term_used: &[bool],
    observed: &[bool],
) -> bool {
    let mut work = vec![(root, mask_e)];
    let mut seen: FxSet<(ValueId, ValueId)> = FxSet::default();
    let mut steps = 0usize;
    while let Some((cur, req_mask)) = work.pop() {
        if !seen.insert((cur, req_mask)) {
            continue;
        }
        steps += 1;
        if steps > 4096 || term_used.get(cur.index()).copied().unwrap_or(false) {
            return false;
        }
        for &u in &users[cur.index()] {
            if !observed.get(u.index()).copied().unwrap_or(false) {
                continue;
            }
            let val = &m.values[u.index()];
            if val.guard.is_some_and(|g| g.0 == cur) {
                return false;
            }
            match &val.op {
                Op::Io(io) => {
                    if !matches!(io.op, IoOp::Export { .. }) || !mask_sub(m, io.lanes.0, req_mask) {
                        return false;
                    }
                }
                Op::Mem(a) => {
                    if val.op.traits().wave_level || !mask_sub(m, a.lanes.0, req_mask) {
                        return false;
                    }
                    if a.result.is_some() {
                        for &w in &users[u.index()] {
                            if observed.get(w.index()).copied().unwrap_or(false)
                                && matches!(m.values[w.index()].op, Op::Loaded(_))
                            {
                                work.push((w, req_mask));
                            }
                        }
                    }
                }
                Op::Select { condition, yes, no } => {
                    if cur != *condition {
                        match lane_bit_of(m, *condition) {
                            Some((mask, false)) if mask_sub(m, mask, req_mask) && *no != cur => continue,
                            Some((mask, true)) if mask_sub(m, mask, req_mask) && *yes != cur => continue,
                            Some((comp, false)) if *yes != cur => {
                                if let Some(parent) = andn2_parent(m, comp, req_mask) {
                                    work.push((u, parent));
                                    continue;
                                }
                            }
                            Some((comp, true)) if *no != cur => {
                                if let Some(parent) = andn2_parent(m, comp, req_mask) {
                                    work.push((u, parent));
                                    continue;
                                }
                            }
                            _ => {}
                        }
                    }
                    work.push((u, req_mask));
                }
                Op::Phi(arms) => {
                    let next = widen_phi_mask(
                        m,
                        def_block[u.index()],
                        req_mask,
                        arms.iter().filter(|&&(_, x)| x == cur).map(|&(e, _)| e),
                    );
                    work.push((u, next));
                }
                Op::DescriptorPhi(arms) => {
                    let next = widen_phi_mask(
                        m,
                        def_block[u.index()],
                        req_mask,
                        arms.iter()
                            .filter(|(_, arm)| matches!(arm, DescriptorArm::Bound(x) if *x == cur))
                            .map(|(e, _)| *e),
                    );
                    work.push((u, next));
                }
                Op::Mask(MaskOp::Ballot, _) => {
                    if val.guard.is_some() || term_used.get(u.index()).copied().unwrap_or(false) {
                        return false;
                    }
                    for &bu in &users[u.index()] {
                        if !observed.get(bu.index()).copied().unwrap_or(false) {
                            continue;
                        }
                        let bu_val = &m.values[bu.index()];
                        if bu_val.guard.is_some_and(|g| g.0 == u) {
                            return false;
                        }
                        match &bu_val.op {
                            Op::Mask(MaskOp::And, args)
                                if args.as_slice().iter().any(|&other| other != u && mask_sub(m, other, req_mask)) => {}
                            Op::Mask(MaskOp::AndN2, args)
                                if args.as_slice().first().is_some_and(|&a| a != u && mask_sub(m, a, req_mask)) => {}
                            Op::Mask(MaskOp::LaneBit, _) => work.push((bu, req_mask)),
                            _ => return false,
                        }
                    }
                }
                Op::Int(..)
                | Op::Fp(..)
                | Op::Cvt(..)
                | Op::Bitcast(_)
                | Op::Compose(_)
                | Op::Extract { .. }
                | Op::Loaded(_) => work.push((u, req_mask)),
                _ => return false,
            }
        }
    }
    true
}

/// Skip-edge predecessor at `merge`: direct edge (`*header`) or a 1-block empty effect-phi jump trampoline.
pub(super) fn empty_skip_pred(m: &Module, header: BlockId, nodes: &[crate::v2::cfg::StructuredNode], edge: BlockId, merge: BlockId) -> Option<BlockId> {
    use crate::v2::cfg::StructuredNode;
    if nodes.is_empty() && edge == merge {
        return Some(header);
    }
    if let [StructuredNode::Block(b)] = nodes
        && *b == edge
        && matches!(m.blocks[b.0].terminator, Terminator::Jump(e) if e.to == merge)
        && m.blocks[b.0].instructions.iter().all(|&v| {
            let val = &m.values[v.index()];
            val.ty == Ty::Effect && matches!(val.op, Op::Phi(_))
        })
    {
        return Some(*b);
    }
    None
}

pub(super) fn collect_region_blocks(nodes: &[crate::v2::cfg::StructuredNode], out: &mut FxSet<usize>) {
    use crate::v2::cfg::StructuredNode;
    for node in nodes {
        match node {
            StructuredNode::Block(b) | StructuredNode::Return(b) | StructuredNode::Break(b) | StructuredNode::Continue(b) => {
                out.insert(b.0);
            }
            StructuredNode::If { header, yes, no, .. } => {
                out.insert(header.0);
                collect_region_blocks(yes, out);
                collect_region_blocks(no, out);
            }
            StructuredNode::Switch { header, arms, .. } => {
                out.insert(header.0);
                for arm in arms {
                    collect_region_blocks(arm, out);
                }
            }
            StructuredNode::Loop { header, body, exit, continuing, .. } => {
                out.insert(header.0);
                out.insert(continuing.0);
                collect_region_blocks(body, out);
                collect_region_blocks(exit, out);
            }
        }
    }
}

pub(super) fn phi_inputs(op: &Op) -> impl Iterator<Item = (EdgeId, Option<ValueId>)> + '_ {
    let (values, descriptors) = match op {
        Op::Phi(arms) => (arms.as_slice(), &[][..]),
        Op::DescriptorPhi(arms) => (&[][..], arms.as_slice()),
        _ => (&[][..], &[][..]),
    };
    values.iter().map(|&(e, v)| (e, Some(v))).chain(descriptors.iter().map(|(e, arm)| {
        (*e, match arm {
            DescriptorArm::Bound(v) => Some(*v),
            DescriptorArm::Pending(_) | DescriptorArm::Dead(_) => None,
        })
    }))
}

pub(super) fn resolve_along_path(m: &Module, def_block: &[usize], mut val: ValueId, path: &[usize]) -> ValueId {
    for i in (1..path.len()).rev() {
        if def_block.get(val.index()).copied() != Some(path[i]) {
            continue;
        }
        let mut values = phi_inputs(&m.values[val.index()].op)
            .filter_map(|(e, v)| (e.from.0 == path[i - 1]).then_some(v));
        if let Some(Some(x)) = values.next()
            && values.all(|v| v == Some(x))
        {
            val = x;
        }
    }
    val
}

pub(super) fn const_bool_along_path(m: &Module, def_block: &[usize], cond: ValueId, path: &[usize], depth: u8) -> Option<bool> {
    if depth == 0 {
        return None;
    }
    let c = resolve_along_path(m, def_block, cond, path);
    match &m.values.get(c.index())?.op {
        Op::Bits(k) => Some(*k != 0),
        _ => negated_bool_of(m, c).and_then(|inner| const_bool_along_path(m, def_block, inner, path, depth - 1).map(|b| !b)),
    }
}

/// True when `phi_val` (defined at `path.last()`) is dead along `path` because every observed use lies on a provably-dead outgoing edge.
#[allow(clippy::too_many_arguments)]
pub(super) fn phi_use_dead_along_path(
    m: &Module,
    def_block: &[usize],
    users: &[Vec<ValueId>],
    term_used: &[bool],
    observed: &[bool],
    phi_val: ValueId,
    path: &mut Vec<usize>,
    depth: u8,
) -> bool {
    if depth == 0 || term_used.get(phi_val.index()).copied().unwrap_or(false) {
        return false;
    }
    let Some(&blk) = path.last() else {
        return false;
    };
    let dead_succ = match m.blocks[blk].terminator {
        Terminator::If { condition, yes, no } => const_bool_along_path(m, def_block, condition, path, 8)
            .map(|take_yes| if take_yes { no.to.0 } else { yes.to.0 }),
        _ => None,
    };
    for &u in &users[phi_val.index()] {
        if !observed.get(u.index()).copied().unwrap_or(false) {
            continue;
        }
        let Op::Phi(arms) = &m.values[u.index()].op else {
            return false;
        };
        let u_blk = def_block[u.index()];
        if !arms.iter().all(|&(e, x)| x != phi_val || e.from.0 == blk) {
            return false;
        }
        if dead_succ == Some(u_blk) {
            continue;
        }
        if path.contains(&u_blk) {
            return false;
        }
        path.push(u_blk);
        let dead = phi_use_dead_along_path(m, def_block, users, term_used, observed, u, path, depth - 1);
        path.pop();
        if !dead {
            return false;
        }
    }
    true
}


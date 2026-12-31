use super::*;

#[inline(always)]
pub(super) fn can_split_cover(m: &Module, a: ValueId) -> bool {
    let v = &m.values[a.index()];
    matches!(v.op, Op::Mask(MaskOp::Or | MaskOp::And | MaskOp::AndN2, _))
        || (v.ty == Ty::Mask && matches!(v.op, Op::Select { .. }))
}

/// `implies_union_id(mask, bare)` for the singleton cover `bare = [x]`. When `x` alone covers `mask` (`may_imply` and
/// `implies_in`, exactly `matters`' first disjunct) every grown cover keeps `x`, whose first `covered_step` check proves
/// it, so the cover growth and `covered` walk are skipped; otherwise the full union proof runs, whose `AndN2` widening
/// `implies_in` lacks.
pub(super) fn within_bare(m: &Module, loops: &Loops, mask: ValueId, x: ValueId, bare: u32) -> bool {
    if mask == x {
        return true;
    }
    let full = ones(m.guest);
    match (&m.values[mask.index()].op, &m.values[x.index()].op) {
        (Op::Bits(0), _) => return true,
        (_, Op::Bits(k)) if *k == full => return true,
        (Op::Bits(a), Op::Bits(b)) => return a & !b == 0,
        (_, Op::EntryExec) if compute(m.stage) && whole_waves(m) => return true,
        _ => {}
    }
    let mask_peeled = same_type_source(m, mask);
    // `x` may cover a subterm of a `mask` it cannot cover, so only `refuted_below` takes it out of the cover.
    if and_n2(m, x).is_none() && loops.refuted_below(m, mask, x) == Some(true) {
        return can_split_cover(m, mask_peeled) && covered_relevant(m, loops, mask, loops.cover_id(&[]), &[], COVER_DEPTH);
    }
    let proved = if loops.refuted(mask_peeled, same_type_source(m, x), &[]) == Some(true) { Some(false) } else { loops.proved(mask, x, COVER_DEPTH) };
    if proved == Some(true) {
        return true;
    }
    let key = pack_cover_key(mask, bare, COVER_DEPTH);
    if let Some(k) = key
        && let Some(&known) = loops.covers.borrow().union.get(&k)
    {
        return known;
    }
    let may = if proved.is_none() {
        let may = may_imply(m, loops, mask, x, COVER_DEPTH);
        if may && implies_in(m, loops, mask, x, COVER_DEPTH) {
            if let Some(k) = key {
                loops.covers.borrow_mut().union.insert(k, true);
            }
            return true;
        }
        Some(may)
    } else {
        None
    };
    if and_n2(m, x).is_none() {
        let res = if !can_split_cover(m, mask_peeled) {
            false
        } else if let Some(k) = key
            && let Some(&known) = loops.covers.borrow().covered.get(&k)
        {
            known
        } else {
            let may = may.unwrap_or_else(|| may_imply(m, loops, mask, x, COVER_DEPTH));
            let ans = if !may {
                let empty_id = loops.cover_id(&[]);
                covered_relevant(m, loops, mask, empty_id, &[], COVER_DEPTH)
            } else {
                loops.steps.set(loops.steps.get() + 1);
                covered_split(m, loops, mask_peeled, bare, &[x], COVER_DEPTH)
            };
            if let Some(k) = key {
                loops.covers.borrow_mut().covered.insert(k, ans);
            }
            ans
        };
        if let Some(k) = key {
            loops.covers.borrow_mut().union.insert(k, res);
        }
        return res;
    }
    implies_union_id(m, loops, mask, bare, COVER_DEPTH)
}

/// Cover `id` closed under `p \ q` with `q ⊆` the union putting `p` in it, up to 16 members.
pub(super) fn grown_cover(m: &Module, loops: &Loops, id: u32, depth: u32) -> u32 {
    let gkey = pack_grown_key(id, depth);
    let mut cover = {
        let covers = loops.covers.borrow();
        if let Some(&known) = covers.grown.get(&gkey) {
            return known;
        }
        let list = &covers.lists[id as usize];
        if list.len() >= 16 || !list.iter().any(|&c| and_n2(m, c).is_some()) {
            drop(covers);
            loops.covers.borrow_mut().grown.insert(gkey, id);
            return id;
        }
        list.to_vec()
    };
    let mut grew = true;
    let mut changed = false;
    while grew && cover.len() < 16 {
        grew = false;
        for i in 0..cover.len() {
            if let Some((p, q)) = and_n2(m, cover[i])
                && !cover.contains(&p)
                && covered(m, loops, q, loops.cover_id(&cover), depth)
            {
                cover.push(p);
                grew = true;
                changed = true;
            }
        }
    }
    let grown = if changed { loops.cover_id(&cover) } else { id };
    loops.covers.borrow_mut().grown.insert(gkey, grown);
    grown
}

enum CoverKind {
    Empty,
    Single(ValueId),
    Many(Rc<[ValueId]>),
}

fn covered_relevant(m: &Module, loops: &Loops, a: ValueId, id: u32, cover: &[ValueId], depth: u32) -> bool {
    let key = pack_cover_key(a, id, depth);
    if let Some(k) = key
        && let Some(&known) = loops.covers.borrow().covered.get(&k)
    {
        return known;
    }
    let proved = covered_step(m, loops, a, id, cover, depth);
    if let Some(k) = key {
        loops.covers.borrow_mut().covered.insert(k, proved);
    }
    proved
}

/// `covered` reads cover members only through `implies(a', u)` atoms over `a`'s recursion tree, so it is decided on
/// the members some atom holds for: distinct routes' covers share that one evaluation.
pub(super) fn covered(m: &Module, loops: &Loops, a: ValueId, id: u32, depth: u32) -> bool {
    let key = pack_cover_key(a, id, depth);
    let kind = {
        let covers = loops.covers.borrow();
        if let Some(k) = key
            && let Some(&known) = covers.covered.get(&k)
        {
            return known;
        }
        let list = &covers.lists[id as usize];
        match list.as_ref() {
            [] => CoverKind::Empty,
            &[u] => CoverKind::Single(u),
            _ => CoverKind::Many(list.clone()),
        }
    };
    let proved = match kind {
        CoverKind::Empty => covered_step(m, loops, a, id, &[], depth),
        CoverKind::Single(u) => {
            if matters(m, loops, a, u, depth) {
                covered_step(m, loops, a, id, &[u], depth)
            } else {
                let empty_id = loops.cover_id(&[]);
                covered_relevant(m, loops, a, empty_id, &[], depth)
            }
        }
        CoverKind::Many(cover) => {
            if cover.len() <= 16 {
                let mut buf = [ValueId(0); 16];
                let mut len = 0usize;
                for &u in cover.iter() {
                    if matters(m, loops, a, u, depth) {
                        buf[len] = u;
                        len += 1;
                    }
                }
                if len == cover.len() {
                    covered_step(m, loops, a, id, &cover, depth)
                } else {
                    let rel = &buf[..len];
                    let rel_id = loops.cover_id(rel);
                    covered_relevant(m, loops, a, rel_id, rel, depth)
                }
            } else {
                let relevant: Vec<ValueId> = cover.iter().copied().filter(|&u| matters(m, loops, a, u, depth)).collect();
                if relevant.len() == cover.len() {
                    covered_step(m, loops, a, id, &cover, depth)
                } else {
                    let rel_id = loops.cover_id(&relevant);
                    covered_relevant(m, loops, a, rel_id, &relevant, depth)
                }
            }
        }
    };
    if let Some(k) = key {
        loops.covers.borrow_mut().covered.insert(k, proved);
    }
    proved
}

fn matters_split(m: &Module, loops: &Loops, a: ValueId, u: ValueId, d: u32) -> bool {
    let value = &m.values[a.index()];
    match &value.op {
        Op::Mask(MaskOp::Or | MaskOp::And, args) => match args.as_slice() {
            &[p, q] => matters(m, loops, p, u, d) || matters(m, loops, q, u, d),
            _ => false,
        },
        Op::Mask(MaskOp::AndN2, args) => match args.as_slice() {
            &[p, _] => matters(m, loops, p, u, d),
            _ => false,
        },
        Op::Select { yes, no, .. } if value.ty == Ty::Mask => matters(m, loops, *yes, u, d) || matters(m, loops, *no, u, d),
        _ => false,
    }
}

/// Some `covered(a, _, depth)` atom `implies(a', u)` holds, `a'` ranging over the subterms `covered_step` visits.
pub(super) fn matters(m: &Module, loops: &Loops, a: ValueId, u: ValueId, depth: u32) -> bool {
    if a == u {
        return true;
    }
    let refuted = loops.refuted_below(m, a, u);
    if refuted == Some(true) {
        return false;
    }
    if refuted.is_some() && !can_split_cover(m, same_type_source(m, a)) {
        return implies_in(m, loops, a, u, depth);
    }
    let key = (pack_pair(a, u), depth as u8);
    if let Some(&known) = loops.covers.borrow().matters.get(&key) {
        return known;
    }
    let split = || {
        let a = same_type_source(m, a);
        depth.checked_sub(1).is_some_and(|d| can_split_cover(m, a) && matters_split(m, loops, a, u, d))
    };
    let held = match loops.proved(a, u, depth) {
        Some(true) => true,
        known if refuted.is_some() => (known.is_none() && implies_in(m, loops, a, u, depth)) || split(),
        known => may_imply(m, loops, a, u, depth) && ((known.is_none() && implies_in(m, loops, a, u, depth)) || split()),
    };
    loops.covers.borrow_mut().matters.insert(key, held);
    held
}

/// Pushes keys of per-lane bool `c` such that `lane_implies(c, d)` on a left `c` and right `d` needs a shared key:
/// their `BoolKey`, and for the unsigned `(a << k) > l` ⇒ `a > (l >> k)` rule the shifted value `a`.
pub(super) fn push_lane_keys(m: &Module, c: ValueId, right: bool, out: &mut Vec<u64>) {
    use std::hash::{Hash, Hasher};
    let key = BoolKey::of(m, c);
    let mut h = Fx::default();
    key.hash(&mut h);
    out.push(h.finish());
    if let BoolKey::Int(IntOp::Cmp { op: CmpOp::Gt, signed: false }, args, 2) = &key {
        let [p, q] = [args[0], args[1]];
        let (operand, want) = if right { (q, IntOp::Lshr) } else { (p, IntOp::Shl) };
        let shifted = match &m.values[operand.index()] {
            v if v.guard.is_none() => match &v.op {
                Op::Int(op, a) if *op == want && let &[x, _] = a.as_slice() => Some(if right { p } else { x }),
                _ => None,
            },
            _ => None,
        };
        if let Some(a) = shifted {
            let mut h2 = Fx::default();
            (u8::MAX, a).hash(&mut h2);
            out.push(h2.finish());
        }
    }
}

/// A necessary condition for `implies(a', u, depth)`, `a'` being `a` or a subterm `covered` splits it into: every proof closes on a leaf pair from `a`'s left and `u`'s right
/// decomposition (equal values, ballots of lane-implied bools, a left zero, a right all-ones, or two constants); assumed phi pairs never
/// close one alone, since a phi's entry arm is proved without its own hypothesis.
pub(super) fn may_imply(m: &Module, loops: &Loops, a: ValueId, u: ValueId, depth: u32) -> bool {
    if a == u {
        return true;
    }
    let full = ones(m.guest);
    match (&m.values[a.index()].op, &m.values[u.index()].op) {
        (Op::Bits(0), _) => return true,
        (_, Op::Bits(k)) if *k == full => return true,
        (Op::Bits(x), Op::Bits(y)) => return x & !y == 0,
        (_, Op::EntryExec) if compute(m.stage) && whole_waves(m) => return true,
        _ => {}
    }
    if loops.proved(a, u, depth) == Some(true) {
        return true;
    }
    match loops.refuted_below(m, a, u) {
        Some(refuted) => !refuted,
        None => loops.may_imply_sides(m, a, u, depth),
    }
}

pub(super) fn sorted_meet<T: Ord>(l: &[T], r: &[T]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < l.len() && j < r.len() {
        match l[i].cmp(&r[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => return true,
        }
    }
    false
}

/// One uncached `covered` evaluation.
pub(super) fn covered_step(m: &Module, loops: &Loops, a: ValueId, id: u32, cover: &[ValueId], depth: u32) -> bool {
    loops.steps.set(loops.steps.get() + 1);
    if cover.iter().any(|&u| implies_in(m, loops, a, u, depth)) {
        return true;
    }
    covered_split(m, loops, a, id, cover, depth)
}

fn covered_split(m: &Module, loops: &Loops, a: ValueId, id: u32, cover: &[ValueId], depth: u32) -> bool {
    let Some(d) = depth.checked_sub(1) else {
        return false;
    };
    let a = same_type_source(m, a);
    let pair = |args: &super::super::super::ir::Args| match args.as_slice() {
        &[p, q] => Some((p, q)),
        _ => None,
    };
    match &m.values[a.index()].op {
        Op::Mask(MaskOp::Or, args) => pair(args).is_some_and(|(p, q)| covered(m, loops, p, id, d) && covered(m, loops, q, id, d)),
        Op::Mask(MaskOp::And, args) => pair(args).is_some_and(|(p, q)| covered(m, loops, p, id, d) || covered(m, loops, q, id, d)),
        Op::Mask(MaskOp::AndN2, args) => pair(args).is_some_and(|(p, q)| {
            if cover.len() < 16 {
                let mut wider = [ValueId(0); 16];
                wider[..cover.len()].copy_from_slice(cover);
                wider[cover.len()] = q;
                covered(m, loops, p, loops.cover_id(&wider[..cover.len() + 1]), d)
            } else {
                let mut wider = cover.to_vec();
                wider.push(q);
                covered(m, loops, p, loops.cover_id(&wider), d)
            }
        }),
        Op::Select { yes, no, .. } if m.values[a.index()].ty == Ty::Mask => covered(m, loops, *yes, id, d) && covered(m, loops, *no, id, d),
        _ => false,
    }
}

/// `op` reads at least one operand.
pub(super) fn has_operand(op: &Op) -> bool {
    let mut any = false;
    op.for_each_operand(|_| any = true);
    any
}

/// `x` with its same-type `Bitcast` retype chain peeled, as lift leaves before seal strips it.
#[inline(always)]
pub(super) fn same_type_source(m: &Module, mut x: ValueId) -> ValueId {
    while let Op::Bitcast(y) = m.values[x.index()].op
        && m.values[y.index()].ty == m.values[x.index()].ty
    {
        x = y;
    }
    x
}

/// The mask `x` of a `LaneBit(x)` select condition.
pub(super) fn lane_mask(m: &Module, condition: ValueId) -> Option<ValueId> {
    match &m.values[condition.index()].op {
        Op::Mask(MaskOp::LaneBit, args) => args.as_slice().first().copied(),
        _ => None,
    }
}

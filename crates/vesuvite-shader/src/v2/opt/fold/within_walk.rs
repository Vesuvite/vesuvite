use super::*;

/// Cached outcome of `readers_within(v, x)` with empty extras; `Budget` is root-only and never propagates up `zero_parent`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Verdict {
    Proved,
    Refused,
    Budget,
}

pub(super) const VERDICT_MASK: u8 = 0x03;
pub(super) const VERDICT_PROVED: u8 = 1;
pub(super) const VERDICT_REFUSED: u8 = 2;
pub(super) const VERDICT_BUDGET: u8 = 3;
pub(super) const BARE_MASK: u8 = 0x0C;
pub(super) const BARE_FALSE: u8 = 0x04;
pub(super) const BARE_TRUE: u8 = 0x08;
pub(super) const ALL_WITHIN_FAILED: u8 = 0x10;

/// Every reader of `root` runs under a mask ⊆ `x` united with acyclic extra masks of each route.
pub(super) fn readers_within(w: &mut Within, root: ValueId, x: ValueId) -> bool {
    if w.graph.fails[root.index()] {
        return false;
    }
    w.prepare_x(x);
    if (w.graph.reaches_exec[root.index()] & w.exec_fail_zero) != 0 {
        if w.persist_verdicts {
            w.set_verdict(root, x, Verdict::Refused);
        }
        return false;
    }
    if let Some(known) = w.get_verdict(root, x) {
        return known == Verdict::Proved;
    }
    if w.graph.wide.is_known_wide(root) {
        return w.all_within(root, x);
    }
    match walk_readers(w, root, x) {
        Walk::Proved => {
            if w.extras.masks.is_empty() {
                if !w.persist_verdicts && w.verdict_x == Some(x) {
                    let vmark = w.verdict_mark;
                    let vstamp = &mut w.verdict_stamp;
                    let vval = &mut w.verdict_val;
                    for &v in &w.visited {
                        let idx = v.index();
                        if vstamp[idx] == vmark {
                            vval[idx] = (vval[idx] & !VERDICT_MASK) | VERDICT_PROVED;
                        } else {
                            vstamp[idx] = vmark;
                            vval[idx] = VERDICT_PROVED;
                        }
                    }
                } else {
                    for i in 0..w.visited.len() {
                        let v = w.visited[i];
                        w.set_verdict(v, x, Verdict::Proved);
                    }
                }
            } else if !w.extras_spilled {
                if !w.persist_verdicts && w.verdict_x == Some(x) {
                    let vmark = w.verdict_mark;
                    let vstamp = &mut w.verdict_stamp;
                    let vval = &mut w.verdict_val;
                    let extra_inline = &mut w.extra_inline;
                    for &v in &w.visited {
                        let idx = v.index();
                        if extra_inline[idx] == 0 {
                            if vstamp[idx] == vmark {
                                vval[idx] = (vval[idx] & !VERDICT_MASK) | VERDICT_PROVED;
                            } else {
                                vstamp[idx] = vmark;
                                vval[idx] = VERDICT_PROVED;
                            }
                        } else {
                            extra_inline[idx] = 0;
                        }
                    }
                } else {
                    for i in 0..w.visited.len() {
                        let v = w.visited[i];
                        if w.extra_inline[v.index()] == 0 {
                            w.set_verdict(v, x, Verdict::Proved);
                        } else {
                            w.extra_inline[v.index()] = 0;
                        }
                    }
                }
            } else {
                for i in 0..w.visited.len() {
                    let v = w.visited[i];
                    if !w.extra_wide.contains_key(&v) {
                        w.set_verdict(v, x, Verdict::Proved);
                    }
                }
            }
            true
        }
        Walk::Refused(mut cur) => {
            w.set_verdict(root, x, Verdict::Refused);
            for _ in 0..=READER_BUDGET {
                w.set_verdict(cur, x, Verdict::Refused);
                if cur == root {
                    break;
                }
                let p = w.zero_parent[cur.index()];
                if p == u32::MAX {
                    break;
                }
                cur = ValueId(p);
            }
            if !w.extras_spilled && !w.extras.masks.is_empty() {
                for &v in &w.visited {
                    w.extra_inline[v.index()] = 0;
                }
            }
            false
        }
        Walk::Budget => {
            if !w.extras_spilled && !w.extras.masks.is_empty() {
                for &v in &w.visited {
                    w.extra_inline[v.index()] = 0;
                }
            }
            if w.graph.wide.test(w.m, w.users, &w.graph.u_kind, root) {
                return w.all_within(root, x);
            }
            w.set_verdict(root, x, Verdict::Budget);
            false
        }
    }
}

/// How one reader walk ended.
pub(super) enum Walk {
    Proved,
    /// Some reader refuses whatever the budget, starting at the returned value.
    Refused(ValueId),
    /// The walk passed `READER_BUDGET` first.
    Budget,
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn within_bare_cached(
    m: &Module,
    loops: &Loops,
    verdict_stamp: &mut [u32],
    verdict_val: &mut [u8],
    verdict_mark: u32,
    verdict_x: Option<ValueId>,
    persist: bool,
    bare_cache: &mut FxMap<u64, bool>,
    mask: ValueId,
    x: ValueId,
    bare: &mut Option<u32>,
) -> bool {
    if mask == x {
        return true;
    }
    let idx = mask.index();
    let dense = verdict_x == Some(x) && idx < verdict_stamp.len();
    if dense && verdict_stamp[idx] == verdict_mark {
        match verdict_val[idx] & BARE_MASK {
            BARE_TRUE => return true,
            BARE_FALSE => return false,
            _ => {}
        }
    }
    if !bare_cache.is_empty() {
        let key = pack_pair(mask, x);
        if let Some(&ok) = bare_cache.get(&key) {
            if dense {
                let bits = if ok { BARE_TRUE } else { BARE_FALSE };
                if verdict_stamp[idx] == verdict_mark {
                    verdict_val[idx] = (verdict_val[idx] & !BARE_MASK) | bits;
                } else {
                    verdict_stamp[idx] = verdict_mark;
                    verdict_val[idx] = bits;
                }
            }
            return ok;
        }
    }
    let b = *bare.get_or_insert_with(|| loops.cover_id(&[x]));
    let ok = within_bare(m, loops, mask, x, b);
    if dense {
        let bits = if ok { BARE_TRUE } else { BARE_FALSE };
        if verdict_stamp[idx] == verdict_mark {
            verdict_val[idx] = (verdict_val[idx] & !BARE_MASK) | bits;
        } else {
            verdict_stamp[idx] = verdict_mark;
            verdict_val[idx] = bits;
        }
    }
    if persist || !dense {
        bare_cache.insert(pack_pair(mask, x), ok);
    }
    ok
}

#[inline(always)]
fn verdict_bits(w: &Within, v: ValueId, x: ValueId, dense: bool, has_persisted: bool) -> u8 {
    if dense {
        let idx = v.index();
        if w.verdict_stamp[idx] == w.verdict_mark {
            return w.verdict_val[idx] & VERDICT_MASK;
        }
    }
    if has_persisted {
        match w.verdicts.get(&(v, x)) {
            Some(&Verdict::Proved) => VERDICT_PROVED,
            Some(&Verdict::Refused) => VERDICT_REFUSED,
            Some(&Verdict::Budget) => VERDICT_BUDGET,
            None => 0,
        }
    } else {
        0
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn push_no_fresh(
    w: &mut Within,
    u: ValueId,
    v: ValueId,
    mark: u32,
    ys_bits: u64,
    ys_wide: Option<&Rc<[u64]>>,
    ys_empty: bool,
    seen: &mut usize,
) -> bool {
    let ui_idx = u.index();
    let grew = if !w.extras_spilled {
        if w.stamp[ui_idx] != mark {
            w.stamp[ui_idx] = mark;
            w.visited.push(u);
            w.extra_inline[ui_idx] = ys_bits;
            w.zero_parent[ui_idx] = if ys_empty { v.0 } else { u32::MAX };
            true
        } else {
            let old = w.extra_inline[ui_idx];
            let next = old & ys_bits;
            if next != old {
                w.extra_inline[ui_idx] = next;
                if ys_empty && next == 0 {
                    w.zero_parent[ui_idx] = v.0;
                }
                true
            } else {
                false
            }
        }
    } else {
        let fallback_rc = (ys_wide.is_none() && ys_bits != 0).then(|| Rc::<[u64]>::from([ys_bits]));
        let reach = ys_wide.or(fallback_rc.as_ref()).cloned();
        w.update_wide_extra(u, v, mark, ys_empty, reach)
    };
    if grew {
        *seen += 1;
        if *seen > READER_BUDGET {
            return false;
        }
        w.work.push(u);
    }
    true
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn push_with_fresh(
    w: &mut Within,
    u: ValueId,
    v: ValueId,
    mark: u32,
    ys_bits: u64,
    ys_wide: Option<&Rc<[u64]>>,
    ys_empty: bool,
    seen: &mut usize,
) -> bool {
    if w.fresh.is_empty() {
        return push_no_fresh(w, u, v, mark, ys_bits, ys_wide, ys_empty, seen);
    }
    let m = w.m;
    let ui_idx = u.index();
    let grew = if !w.extras_spilled {
        let mut reach_bits = ys_bits;
        let mut spilled_at = None;
        for fi in 0..w.fresh.len() {
            if reach_bits.count_ones() as usize >= EXTRA_CAP {
                break;
            }
            let z = w.fresh[fi];
            let id = w.extras.id(m, z);
            if id < 64 {
                reach_bits |= 1u64 << id;
            } else {
                spilled_at = Some(fi);
                break;
            }
        }
        if let Some(fi) = spilled_at {
            w.spill_extras();
            let base_rc = (reach_bits != 0).then(|| Rc::<[u64]>::from([reach_bits]));
            let reach = w.extras.with(m, base_rc.as_ref(), &w.fresh[fi..]);
            w.update_wide_extra(u, v, mark, ys_empty, reach)
        } else if w.stamp[ui_idx] != mark {
            w.stamp[ui_idx] = mark;
            w.visited.push(u);
            w.extra_inline[ui_idx] = reach_bits;
            w.zero_parent[ui_idx] = if ys_empty && reach_bits == 0 { v.0 } else { u32::MAX };
            true
        } else {
            let old = w.extra_inline[ui_idx];
            let next = old & reach_bits;
            if next != old {
                w.extra_inline[ui_idx] = next;
                if ys_empty && next == 0 {
                    w.zero_parent[ui_idx] = v.0;
                }
                true
            } else {
                false
            }
        }
    } else {
        let fallback_rc = (ys_wide.is_none() && ys_bits != 0).then(|| Rc::<[u64]>::from([ys_bits]));
        let base = ys_wide.or(fallback_rc.as_ref());
        let reach = w.extras.with(m, base, &w.fresh);
        w.update_wide_extra(u, v, mark, ys_empty, reach)
    };
    if grew {
        *seen += 1;
        if *seen > READER_BUDGET {
            return false;
        }
        w.work.push(u);
    }
    true
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn within_extra_cached(
    m: &Module,
    loops: &Loops,
    extras: &Extras,
    probes: &std::cell::Cell<usize>,
    extra_cache: &mut [(u32, u32, u64, bool); 32],
    mark: u32,
    mask: ValueId,
    x: ValueId,
    ys_bits: u64,
) -> bool {
    let slot = ((mask.0.wrapping_mul(0x9E37_79B9) ^ (ys_bits as u32) ^ ((ys_bits >> 32) as u32)) as usize) & 31;
    let entry = extra_cache[slot];
    if entry.0 == mark && entry.1 == mask.0 && entry.2 == ys_bits {
        return entry.3;
    }
    let ok = within_extra_in(m, loops, extras, probes, mask, x, &[ys_bits]);
    extra_cache[slot] = (mark, mask.0, ys_bits, ok);
    ok
}

pub(super) fn walk_readers(w: &mut Within, root: ValueId, x: ValueId) -> Walk {
    let m = w.m;
    let users = w.users;
    let masks = w.masks;
    let dense_verdict = w.verdict_x == Some(x);
    let fail_zero = if dense_verdict { w.exec_fail_zero } else { 0 };
    let has_persisted = !w.verdicts.is_empty();
    w.mark = w.mark.wrapping_add(1);
    if w.mark == 0 {
        w.stamp.fill(0);
        w.extra_cache.fill((0, 0, 0, false));
        w.mark = 1;
    }
    let mark = w.mark;
    if w.extras_spilled {
        w.extra_wide.clear();
        w.extras_spilled = false;
    }
    w.extras.clear();
    w.visited.clear();
    w.visited.push(root);
    w.work.clear();
    w.work.push(root);
    w.stamp[root.index()] = mark;
    w.zero_parent[root.index()] = u32::MAX;
    let mut seen = 1usize;
    while let Some(v) = w.work.pop() {
        let ys_wide = if w.extras_spilled { w.extra_wide.get(&v).cloned() } else { None };
        let ys_bits = if w.extras_spilled { 0 } else { w.extra_inline[v.index()] };
        let ys_empty = ys_wide.is_none() && ys_bits == 0;
        if w.graph.fails[v.index()] {
            return Walk::Refused(v);
        }
        if ys_empty {
            if (w.graph.reaches_exec[v.index()] & fail_zero) != 0 {
                return Walk::Refused(v);
            }
            match verdict_bits(w, v, x, dense_verdict, has_persisted) {
                VERDICT_REFUSED => return Walk::Refused(v),
                VERDICT_BUDGET => return Walk::Budget,
                _ => {}
            }
        }
        let has_steered = if users.control[v.index()] {
            w.steered.clear();
            let Some(heads) = w.branches.of_value(m, users, &w.place.loops, v) else {
                return Walk::Refused(v);
            };
            for &(exec, ref follow) in heads.as_slice() {
                let within = within_bare_cached(
                    m,
                    &w.place.loops,
                    &mut w.verdict_stamp,
                    &mut w.verdict_val,
                    w.verdict_mark,
                    w.verdict_x,
                    w.persist_verdicts,
                    &mut w.bare_cache,
                    exec,
                    x,
                    &mut w.verdict_bare,
                ) || if let Some(ys) = ys_wide.as_deref() {
                    within_extra_in(m, &w.place.loops, &w.extras, &w.probes, exec, x, ys)
                } else {
                    ys_bits != 0
                        && within_extra_cached(
                            m,
                            &w.place.loops,
                            &w.extras,
                            &w.probes,
                            &mut w.extra_cache,
                            mark,
                            exec,
                            x,
                            ys_bits,
                        )
                };
                if !within {
                    return Walk::Refused(v);
                }
                w.steered.extend(follow.iter().copied());
            }
            !w.steered.is_empty()
        } else {
            false
        };
        let (starts, flat) = users.raw_csr();
        for edge in starts[v.index()] as usize..starts[v.index() + 1] as usize {
            let u = flat[edge];
            let ui_idx = u.index();
            let k = w.graph.u_kind[ui_idx];
            if k == EDGE_FOLLOW {
                if w.graph.fails[ui_idx] || (ys_empty && (w.graph.reaches_exec[ui_idx] & fail_zero) != 0) {
                    return Walk::Refused(v);
                }
                match verdict_bits(w, u, x, dense_verdict, has_persisted) {
                    VERDICT_PROVED => continue,
                    VERDICT_REFUSED if ys_empty => return Walk::Refused(v),
                    _ => {}
                }
                if !push_no_fresh(w, u, v, mark, ys_bits, ys_wide.as_ref(), ys_empty, &mut seen) {
                    return Walk::Budget;
                }
                continue;
            }
            let user = &m.values[ui_idx];
            if k == EDGE_PHI {
                let (back, skip) = w.phi_arm(edge, u, v);
                if back && !w.place.invariant_at(x, u) {
                    return Walk::Refused(v);
                }
                if w.graph.fails[ui_idx] {
                    return Walk::Refused(v);
                }
                if verdict_bits(w, u, x, dense_verdict, has_persisted) == VERDICT_PROVED {
                    continue;
                }
                w.fresh.clear();
                w.fresh.extend(skip);
                if !push_with_fresh(w, u, v, mark, ys_bits, ys_wide.as_ref(), ys_empty, &mut seen) {
                    return Walk::Budget;
                }
                continue;
            }
            if k == EDGE_SELECT {
                let Op::Select { condition, yes, no } = user.op else {
                    unreachable!();
                };
                if yes == v && condition != v && no != v {
                    let vb = verdict_bits(w, u, x, dense_verdict, has_persisted);
                    if vb == VERDICT_PROVED
                        || (!w.extras_spilled
                            && w.stamp[ui_idx] == mark
                            && (w.extra_inline[ui_idx] & ys_bits) == w.extra_inline[ui_idx])
                    {
                        continue;
                    }
                    let covered = {
                        let verdict_stamp = &mut w.verdict_stamp;
                        let verdict_val = &mut w.verdict_val;
                        let verdict_mark = w.verdict_mark;
                        let verdict_x = w.verdict_x;
                        let persist = w.persist_verdicts;
                        let verdict_bare = &mut w.verdict_bare;
                        let bare_cache = &mut w.bare_cache;
                        let place = w.place;
                        let extras = &w.extras;
                        let extra_cache = &mut w.extra_cache;
                        let probes = &w.probes;
                        let mut within = |mask: ValueId| {
                            within_bare_cached(
                                m,
                                &place.loops,
                                verdict_stamp,
                                verdict_val,
                                verdict_mark,
                                verdict_x,
                                persist,
                                bare_cache,
                                mask,
                                x,
                                verdict_bare,
                            ) || if let Some(ys) = ys_wide.as_deref() {
                                within_extra_in(m, &place.loops, extras, probes, mask, x, ys)
                            } else {
                                ys_bits != 0
                                    && within_extra_cached(
                                        m,
                                        &place.loops,
                                        extras,
                                        probes,
                                        extra_cache,
                                        mark,
                                        mask,
                                        x,
                                        ys_bits,
                                    )
                            }
                        };
                        masks.any_mask(m, condition, &mut within)
                    };
                    if covered {
                        continue;
                    }
                    if w.graph.fails[ui_idx]
                        || (ys_empty && ((w.graph.reaches_exec[ui_idx] & fail_zero) != 0 || vb == VERDICT_REFUSED))
                    {
                        return Walk::Refused(v);
                    }
                    if !push_no_fresh(w, u, v, mark, ys_bits, ys_wide.as_ref(), ys_empty, &mut seen) {
                        return Walk::Budget;
                    }
                    continue;
                }
                if w.graph.fails[ui_idx] {
                    return Walk::Refused(v);
                }
                let vb = verdict_bits(w, u, x, dense_verdict, has_persisted);
                if vb == VERDICT_PROVED {
                    continue;
                }
                if no == v && condition != v && yes != v {
                    w.fresh_of_no(u, condition);
                    if !push_with_fresh(w, u, v, mark, ys_bits, ys_wide.as_ref(), ys_empty, &mut seen) {
                        return Walk::Budget;
                    }
                } else {
                    if ys_empty && ((w.graph.reaches_exec[ui_idx] & fail_zero) != 0 || vb == VERDICT_REFUSED) {
                        return Walk::Refused(v);
                    }
                    if !push_no_fresh(w, u, v, mark, ys_bits, ys_wide.as_ref(), ys_empty, &mut seen) {
                        return Walk::Budget;
                    }
                }
                continue;
            }
            if k == EDGE_AND
                && (verdict_bits(w, u, x, dense_verdict, has_persisted) == VERDICT_PROVED
                    || (!w.extras_spilled
                        && w.stamp[ui_idx] == mark
                        && (w.extra_inline[ui_idx] & ys_bits) == w.extra_inline[ui_idx]))
            {
                continue;
            }
            let edge = if k == EDGE_AND { ReaderEdge::And } else { reader_edge(m, u, v) };
            let follow = {
                let verdict_stamp = &mut w.verdict_stamp;
                let verdict_val = &mut w.verdict_val;
                let verdict_mark = w.verdict_mark;
                let verdict_x = w.verdict_x;
                let persist = w.persist_verdicts;
                let verdict_bare = &mut w.verdict_bare;
                let bare_cache = &mut w.bare_cache;
                let place = w.place;
                let extras = &w.extras;
                let extra_cache = &mut w.extra_cache;
                let probes = &w.probes;
                let into = &w.graph.into;
                let mut within = |mask: ValueId| {
                    within_bare_cached(
                        m,
                        &place.loops,
                        verdict_stamp,
                        verdict_val,
                        verdict_mark,
                        verdict_x,
                        persist,
                        bare_cache,
                        mask,
                        x,
                        verdict_bare,
                    ) || if let Some(ys) = ys_wide.as_deref() {
                        within_extra_in(m, &place.loops, extras, probes, mask, x, ys)
                    } else {
                        ys_bits != 0
                            && within_extra_cached(
                                m,
                                &place.loops,
                                extras,
                                probes,
                                extra_cache,
                                mark,
                                mask,
                                x,
                                ys_bits,
                            )
                    }
                };
                match edge {
                    ReaderEdge::Fail => return Walk::Refused(v),
                    ReaderEdge::Follow => true,
                    ReaderEdge::YesArm(condition) => !masks.any_mask(m, condition, &mut within),
                    ReaderEdge::And => !and_args(&user.op).iter().any(|&o| o != v && within(o)),
                    ReaderEdge::ReadLane(lane) if lane_within_in(m, place, into, u, lane, &mut within) => false,
                    ReaderEdge::Lanes(lanes) if within(lanes) => false,
                    ReaderEdge::ReadLane(_) | ReaderEdge::Lanes(_) => return Walk::Refused(v),
                }
            };
            if !follow {
                continue;
            }
            if w.graph.fails[ui_idx] || (ys_empty && (w.graph.reaches_exec[ui_idx] & fail_zero) != 0) {
                return Walk::Refused(v);
            }
            match verdict_bits(w, u, x, dense_verdict, has_persisted) {
                VERDICT_PROVED => continue,
                VERDICT_REFUSED if ys_empty => return Walk::Refused(v),
                _ => {}
            }
            if !push_no_fresh(w, u, v, mark, ys_bits, ys_wide.as_ref(), ys_empty, &mut seen) {
                return Walk::Budget;
            }
        }
        if has_steered {
            for si in 0..w.steered.len() {
                let u = w.steered[si];
                let ui_idx = u.index();
                if w.graph.fails[ui_idx] {
                    return Walk::Refused(v);
                }
                if verdict_bits(w, u, x, dense_verdict, has_persisted) == VERDICT_PROVED {
                    continue;
                }
                let user = &m.values[ui_idx];
                w.fresh.clear();
                match &user.op {
                    Op::Select { condition, yes, no } if *no == v && *condition != v && *yes != v => {
                        masks.for_each_mask(m, *condition, |z| {
                            if w.once(z) {
                                w.fresh.push(z);
                            }
                        });
                    }
                    Op::Phi(arms) => {
                        if let Some(y) = w.skipped(arms.iter().map(|&(e, a)| (e, Some(a))), v) {
                            w.fresh.push(y);
                        }
                    }
                    Op::DescriptorPhi(arms) => {
                        let bound = arms
                            .iter()
                            .map(|(e, a)| (*e, matches!(a, DescriptorArm::Bound(b) if *b == v).then_some(v)));
                        if let Some(y) = w.skipped(bound, v) {
                            w.fresh.push(y);
                        }
                    }
                    _ => {}
                }
                if !push_with_fresh(w, u, v, mark, ys_bits, ys_wide.as_ref(), ys_empty, &mut seen) {
                    return Walk::Budget;
                }
            }
        }
    }
    Walk::Proved
}

/// How a reader walk treats user `u` of `v` before any mask proof.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ReaderEdge {
    /// The walk refuses whatever the cover.
    Fail,
    /// The walk continues into `u` whatever the cover.
    Follow,
    /// `u` selects `v` as `yes` only on `condition`: followed unless a mask whose lanes take `yes` is within.
    YesArm(ValueId),
    /// A mask `And`: followed unless another operand is within.
    And,
    /// A lane read of `v` at `lane`: stops when the lane is within, else refuses.
    ReadLane(ValueId),
    /// A per-lane access under `lanes`: stops when they are within, else refuses.
    Lanes(ValueId),
}

pub(super) fn reader_edge(m: &Module, u: ValueId, v: ValueId) -> ReaderEdge {
    match &m.values[u.index()].op {
        Op::Select { condition, yes, no } if *yes == v && *condition != v && *no != v => ReaderEdge::YesArm(*condition),
        Op::Select { .. } => ReaderEdge::Follow,
        Op::Mask(MaskOp::And, _) => ReaderEdge::And,
        op if passes_through(op) => ReaderEdge::Follow,
        Op::Lane(LaneOp::Read, args) if args.as_slice().first() == Some(&v) => match args.as_slice() {
            &[_, lane] if lane != v => ReaderEdge::ReadLane(lane),
            _ => ReaderEdge::Fail,
        },
        _ => lane_reads(m, u).or_else(|| own_descriptor_read(m, u, v)).map_or(ReaderEdge::Fail, ReaderEdge::Lanes),
    }
}

/// The operands of a mask `And` (its only `ReaderEdge::And` reader), empty for any other op.
pub(super) fn and_args(op: &Op) -> &[ValueId] {
    match op {
        Op::Mask(MaskOp::And, args) => args.as_slice(),
        _ => &[],
    }
}

/// Pure ops a reader walk always continues into, whichever operand it arrives by.
#[inline(always)]
pub(super) fn passes_through(op: &Op) -> bool {
    matches!(
        op,
        Op::Phi(_)
        | Op::DescriptorPhi(_)
        | Op::Mask(
            MaskOp::Ballot
            | MaskOp::LaneBit
            | MaskOp::FromBits
            | MaskOp::ToBits
            | MaskOp::Or
            | MaskOp::Xor
            | MaskOp::AndN2
            | MaskOp::OrN2
            | MaskOp::Not
            | MaskOp::Nand
            | MaskOp::Nor
            | MaskOp::Xnor,
            _,
        )
        | Op::Int(..)
        | Op::Fp(..)
        | Op::Cvt(..)
        | Op::Bitcast(_)
        | Op::Compose(_)
        | Op::Extract { .. }
        | Op::DescWord { .. }
        | Op::Descriptor(_)
    )
}

/// Calls `fail` on each operand or guard `v` of `u` (repeats included) where `reader_edge(m, u, v)` is `Fail`.
#[inline(always)]
pub(super) fn fail_operands(m: &Module, u: ValueId, mut fail: impl FnMut(ValueId)) {
    let value = &m.values[u.index()];
    match &value.op {
        Op::Select { .. } | Op::Mask(MaskOp::And, _) => {}
        op if passes_through(op) => {}
        Op::EntryEffect
        | Op::EntryExec
        | Op::Bits(_)
        | Op::Input(_)
        | Op::Slot(_)
        | Op::Sys(_)
        | Op::Refused(_) => {
            if let Some(g) = value.guard {
                fail(g.0);
            }
        }
        Op::Loaded(EffectId(e)) => {
            fail(*e);
            if let Some(g) = value.guard {
                fail(g.0);
            }
        }
        Op::Lane(LaneOp::Read, args) => {
            let read = match args.as_slice() {
                &[x, lane] if lane != x => Some(x),
                _ => None,
            };
            value.for_each_input(|v| {
                if read != Some(v) {
                    fail(v);
                }
            });
        }
        Op::Mem(_) | Op::Io(_) => {
            let t = value.op.traits();
            if t.wave_level {
                value.for_each_input(fail);
            } else if t.derivative {
                value.for_each_input(|v| {
                    if own_descriptor_read(m, u, v).is_none() {
                        fail(v);
                    }
                });
            }
        }
        _ => value.for_each_input(fail),
    }
}

/// Lanes of an access reading `v` only as descriptor or sampler: each invocation reads its own, even under derivatives.
pub(super) fn own_descriptor_read(m: &Module, u: ValueId, v: ValueId) -> Option<ValueId> {
    let value = &m.values[u.index()];
    let Op::Mem(a) = &value.op else {
        return None;
    };
    let own = [a.descriptor, a.sampler].into_iter().filter(|&d| d == Some(v)).count();
    let mut uses = 0usize;
    value.op.for_each_operand(|o| uses += usize::from(o == v));
    (own > 0 && uses == own)
        .then(|| quad_reads(m, u))
        .flatten()
}

pub(super) const EDGE_FOLLOW: u8 = 0;
pub(super) const EDGE_PHI: u8 = 1;
pub(super) const EDGE_SELECT: u8 = 2;
pub(super) const EDGE_AND: u8 = 3;
pub(super) const EDGE_OTHER: u8 = 4;

#[inline(always)]
pub(super) fn is_follow_select(m: &Module, u: ValueId, v: ValueId) -> bool {
    match m.values[u.index()].op {
        Op::Select { condition, yes, no } => !(yes == v && condition != v && no != v),
        _ => false,
    }
}

#[inline(always)]
pub(super) fn fast_reader_edge(m: &Module, u_kind: &[u8], u: ValueId, v: ValueId) -> ReaderEdge {
    match u_kind[u.index()] {
        EDGE_FOLLOW | EDGE_PHI => ReaderEdge::Follow,
        EDGE_SELECT => match m.values[u.index()].op {
            Op::Select { condition, yes, no } if yes == v && condition != v && no != v => ReaderEdge::YesArm(condition),
            _ => ReaderEdge::Follow,
        },
        EDGE_AND => ReaderEdge::And,
        _ => reader_edge(m, u, v),
    }
}

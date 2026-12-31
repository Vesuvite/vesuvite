use super::*;

impl<'a> Within<'a> {
    pub(super) fn new(m: &'a Module, users: &'a Users, place: &'a Placement, masks: &'a SelectMasks) -> Self {
        let cyclic: Rc<[bool]> = Rc::from(super::super::cyclic_blocks(m));
        Self::new_with_cyclic(m, users, place, masks, cyclic)
    }

    pub(super) fn new_with_cyclic(
        m: &'a Module,
        users: &'a Users,
        place: &'a Placement,
        masks: &'a SelectMasks,
        cyclic: Rc<[bool]>,
    ) -> Self {
        let cfg_reach = place.loops.cfg_reach.get().cloned().flatten();
        let branches = BranchReads::of_with_cfg_blocks(m, &cyclic, cfg_reach, None, Some(place.block.clone()));
        let (fails, u_kind) = must_fail_and_kinds(m, users, &branches);
        let skips = SkipEdges::of(m);
        let mut reaches_exec = Vec::new();
        let mut work = Vec::new();
        let (entry_exec, full_mask) = compute_reaches_exec_into(m, &skips, &u_kind, &fails, &mut reaches_exec, &mut work);
        let graph = ReaderGraph {
            cyclic,
            into: sole_entries(m, place),
            skips,
            wide: Wide::new(m.values.len()),
            fails,
            u_kind,
            reaches_exec,
            entry_exec,
            full_mask,
        };
        Self::from_graph(m, users, place, masks, graph, branches)
    }

    pub(super) fn from_graph(
        m: &'a Module, users: &'a Users, place: &'a Placement, masks: &'a SelectMasks,
        graph: ReaderGraph, branches: BranchReads<'a>,
    ) -> Self {
        Self::from_graph_with_scratch(m, users, place, masks, graph, branches, WithinScratch::new(m.values.len()))
    }

    pub(super) fn from_graph_with_scratch(
        m: &'a Module, users: &'a Users, place: &'a Placement, masks: &'a SelectMasks,
        graph: ReaderGraph, branches: BranchReads<'a>, scratch: WithinScratch,
    ) -> Self {
        let n = m.values.len();
        let mut fresh_memo = scratch.fresh_memo;
        fresh_memo.renew(n, users.raw_csr().1.len());
        Within {
            m,
            users,
            place,
            masks,
            graph,
            branches,
            writes: BufferWrites::default(),
            stamp: scratch.stamp,
            mark: scratch.mark,
            extra_inline: scratch.extra_inline,
            extra_wide: scratch.extra_wide,
            extras_spilled: scratch.extras_spilled,
            extras: scratch.extras,
            extra_cache: scratch.extra_cache,
            visited: scratch.visited,
            work: scratch.work,
            fresh: scratch.fresh,
            steered: scratch.steered,
            zero_parent: scratch.zero_parent,
            verdicts: scratch.verdicts,
            verdict_x: scratch.verdict_x,
            verdict_bare: scratch.verdict_bare,
            verdict_stamp: scratch.verdict_stamp,
            verdict_val: scratch.verdict_val,
            verdict_mark: scratch.verdict_mark,
            exec_fail_zero: 0,
            exec_fail_wide: 0,
            persist_verdicts: true,
            bare_cache: scratch.bare_cache,
            fresh_memo,
            wide_steps: WIDE_STEPS_PER_VALUE * n,
            probes: std::cell::Cell::new(0),
        }
    }

    pub(super) fn into_parts(self) -> (ReaderGraph, BranchReads<'a>, WithinScratch) {
        (
            self.graph,
            self.branches,
            WithinScratch {
                stamp: self.stamp,
                mark: self.mark,
                extra_inline: self.extra_inline,
                extra_wide: self.extra_wide,
                extras_spilled: self.extras_spilled,
                extras: self.extras,
                extra_cache: self.extra_cache,
                visited: self.visited,
                work: self.work,
                fresh: self.fresh,
                steered: self.steered,
                zero_parent: self.zero_parent,
                verdicts: self.verdicts,
                verdict_x: self.verdict_x,
                verdict_bare: self.verdict_bare,
                verdict_stamp: self.verdict_stamp,
                verdict_val: self.verdict_val,
                verdict_mark: self.verdict_mark,
                bare_cache: self.bare_cache,
                fresh_memo: self.fresh_memo,
            },
        )
    }

    pub(super) fn into_graph_and_scratch(self) -> (ReaderGraph, WithinScratch) {
        let (graph, _, scratch) = self.into_parts();
        (graph, scratch)
    }

    #[inline]
    pub(super) fn prepare_x(&mut self, x: ValueId) {
        if self.verdict_x != Some(x) {
            self.verdict_mark = self.verdict_mark.wrapping_add(1);
            if self.verdict_mark == 0 {
                self.verdict_stamp.fill(0);
                self.verdict_mark = 1;
            }
            self.verdict_x = Some(x);
            self.verdict_bare = None;
            let mut fz = 0u8;
            let mut fw = 0u8;
            if let Some(ee) = self.graph.entry_exec {
                let ok = within_bare_cached(
                    self.m,
                    &self.place.loops,
                    &mut self.verdict_stamp,
                    &mut self.verdict_val,
                    self.verdict_mark,
                    self.verdict_x,
                    self.persist_verdicts,
                    &mut self.bare_cache,
                    ee,
                    x,
                    &mut self.verdict_bare,
                );
                if !ok {
                    fz |= RE_EXEC_ZERO;
                    fw |= RE_EXEC_WIDE;
                }
            }
            if let Some(fm) = self.graph.full_mask {
                let ok = within_bare_cached(
                    self.m,
                    &self.place.loops,
                    &mut self.verdict_stamp,
                    &mut self.verdict_val,
                    self.verdict_mark,
                    self.verdict_x,
                    self.persist_verdicts,
                    &mut self.bare_cache,
                    fm,
                    x,
                    &mut self.verdict_bare,
                );
                if !ok {
                    fz |= RE_FULL_ZERO;
                    fw |= RE_FULL_WIDE;
                }
            }
            self.exec_fail_zero = fz;
            self.exec_fail_wide = fw;
        }
    }

    #[inline]
    pub(super) fn get_verdict(&self, v: ValueId, x: ValueId) -> Option<Verdict> {
        let idx = v.index();
        if self.verdict_x == Some(x) && self.verdict_stamp[idx] == self.verdict_mark {
            return match self.verdict_val[idx] & VERDICT_MASK {
                VERDICT_PROVED => Some(Verdict::Proved),
                VERDICT_REFUSED => Some(Verdict::Refused),
                VERDICT_BUDGET => Some(Verdict::Budget),
                _ => None,
            };
        }
        if !self.verdicts.is_empty() {
            self.verdicts.get(&(v, x)).copied()
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn set_verdict(&mut self, v: ValueId, x: ValueId, verdict: Verdict) {
        if self.verdict_x == Some(x) {
            let idx = v.index();
            let bits = match verdict {
                Verdict::Proved => VERDICT_PROVED,
                Verdict::Refused => VERDICT_REFUSED,
                Verdict::Budget => VERDICT_BUDGET,
            };
            if self.verdict_stamp[idx] == self.verdict_mark {
                self.verdict_val[idx] = (self.verdict_val[idx] & !VERDICT_MASK) | bits;
            } else {
                self.verdict_stamp[idx] = self.verdict_mark;
                self.verdict_val[idx] = bits;
            }
        }
        if self.persist_verdicts {
            self.verdicts.insert((v, x), verdict);
        }
    }

    pub(super) fn spill_extras(&mut self) {
        self.extras_spilled = true;
        for &vis in &self.visited {
            let bits = std::mem::replace(&mut self.extra_inline[vis.index()], 0);
            if bits != 0 {
                self.extra_wide.insert(vis, Rc::from([bits]));
            }
        }
    }

    pub(super) fn update_wide_extra(
        &mut self,
        u: ValueId,
        v: ValueId,
        mark: u32,
        ys_empty: bool,
        reach: Option<Rc<[u64]>>,
    ) -> bool {
        if self.stamp[u.index()] != mark {
            self.stamp[u.index()] = mark;
            self.visited.push(u);
            let empty = reach.is_none();
            if let Some(reach) = reach {
                self.extra_wide.insert(u, reach);
            }
            self.zero_parent[u.index()] = if ys_empty && empty { v.0 } else { u32::MAX };
            true
        } else {
            match self.extra_wide.get(&u) {
                Some(old) => match meet(old, reach.as_deref().unwrap_or_default()) {
                    Some(None) => {
                        self.extra_wide.remove(&u);
                        self.zero_parent[u.index()] = if ys_empty && reach.is_none() { v.0 } else { u32::MAX };
                        true
                    }
                    Some(Some(narrower)) => {
                        self.extra_wide.insert(u, narrower);
                        true
                    }
                    None => false,
                },
                None => false,
            }
        }
    }

    #[inline]
    pub(super) fn is_all_within_failed(&self, v: ValueId, x: ValueId) -> bool {
        let idx = v.index();
        if self.verdict_x == Some(x) && self.verdict_stamp[idx] == self.verdict_mark {
            let val = self.verdict_val[idx];
            return (val & ALL_WITHIN_FAILED) != 0 || (val & VERDICT_MASK) == VERDICT_REFUSED;
        }
        !self.verdicts.is_empty() && self.verdicts.get(&(v, x)) == Some(&Verdict::Refused)
    }

    #[inline]
    pub(super) fn mark_all_within_failed_chain(&mut self, root: ValueId, mut cur: ValueId, x: ValueId) {
        if self.verdict_x != Some(x) {
            return;
        }
        let limit = self.visited.len();
        for _ in 0..=limit {
            let idx = cur.index();
            if self.verdict_stamp[idx] == self.verdict_mark {
                self.verdict_val[idx] |= ALL_WITHIN_FAILED;
            } else {
                self.verdict_stamp[idx] = self.verdict_mark;
                self.verdict_val[idx] = ALL_WITHIN_FAILED;
            }
            if cur == root {
                break;
            }
            let p = self.zero_parent[idx];
            if p == u32::MAX {
                break;
            }
            cur = ValueId(p);
        }
    }

    #[inline(always)]
    fn all_within_status(&self, v: ValueId, x: ValueId, dense: bool, has_persisted: bool) -> Option<bool> {
        let idx = v.index();
        if dense && self.verdict_stamp[idx] == self.verdict_mark {
            let val = self.verdict_val[idx];
            if (val & ALL_WITHIN_FAILED) != 0 || (val & VERDICT_MASK) == VERDICT_REFUSED {
                return Some(false);
            }
            if (val & VERDICT_MASK) == VERDICT_PROVED {
                return Some(true);
            }
            return None;
        }
        if has_persisted {
            match self.verdicts.get(&(v, x)) {
                Some(&Verdict::Proved) => Some(true),
                Some(&Verdict::Refused) => Some(false),
                _ => None,
            }
        } else {
            None
        }
    }

    /// Every reader of wide `root` runs within `x` alone.
    pub(super) fn all_within(&mut self, root: ValueId, x: ValueId) -> bool {
        let dense = self.verdict_x == Some(x);
        let fail_wide = if dense { self.exec_fail_wide } else { 0 };
        if self.graph.fails[root.index()]
            || (self.graph.reaches_exec[root.index()] & fail_wide) != 0
            || self.is_all_within_failed(root, x)
        {
            return false;
        }
        if self.get_verdict(root, x) == Some(Verdict::Proved) {
            return true;
        }
        let (m, users, place, masks) = (self.m, self.users, self.place, self.masks);
        let loops = &place.loops;
        let has_persisted = !self.verdicts.is_empty();
        self.mark = self.mark.wrapping_add(1);
        if self.mark == 0 {
            self.stamp.fill(0);
            self.extra_cache.fill((0, 0, 0, false));
            self.mark = 1;
        }
        let mark = self.mark;
        self.stamp[root.index()] = mark;
        self.zero_parent[root.index()] = u32::MAX;
        self.work.clear();
        self.work.push(root);
        self.visited.clear();
        self.visited.push(root);
        while let Some(v) = self.work.pop() {
            if users.control[v.index()] {
                let Some(heads) = self.branches.of_value(m, users, loops, v) else {
                    self.mark_all_within_failed_chain(root, v, x);
                    return false;
                };
                for &(exec, ref steered) in heads.as_slice() {
                    if !within_bare_cached(
                        m,
                        loops,
                        &mut self.verdict_stamp,
                        &mut self.verdict_val,
                        self.verdict_mark,
                        self.verdict_x,
                        self.persist_verdicts,
                        &mut self.bare_cache,
                        exec,
                        x,
                        &mut self.verdict_bare,
                    ) {
                        self.mark_all_within_failed_chain(root, v, x);
                        return false;
                    }
                    for &u in steered.iter() {
                        let ui = u.index();
                        if self.stamp[ui] == mark {
                            continue;
                        }
                        if self.graph.fails[ui] || (self.graph.reaches_exec[ui] & fail_wide) != 0 {
                            self.mark_all_within_failed_chain(root, v, x);
                            return false;
                        }
                        match self.all_within_status(u, x, dense, has_persisted) {
                            Some(false) => {
                                self.mark_all_within_failed_chain(root, v, x);
                                return false;
                            }
                            Some(true) => continue,
                            None => {}
                        }
                        self.stamp[ui] = mark;
                        self.zero_parent[ui] = v.0;
                        self.wide_steps = match self.wide_steps.checked_sub(1) {
                            Some(left) => left,
                            None => return false,
                        };
                        self.visited.push(u);
                        self.work.push(u);
                    }
                }
            }
            for &u in users.of_value(v) {
                let ui = u.index();
                let k = self.graph.u_kind[ui];
                if k == EDGE_PHI {
                    if matches!(m.values[ui].op, Op::Phi(_))
                        && !place.invariant_at(x, u)
                        && place.block.get(ui).is_none_or(|&b| b == usize::MAX || self.graph.cyclic[b])
                        && place.back_arm(m, u, v)
                    {
                        self.mark_all_within_failed_chain(root, v, x);
                        return false;
                    }
                } else if k != EDGE_FOLLOW {
                    if (k == EDGE_SELECT || k == EDGE_AND)
                        && (self.stamp[ui] == mark || self.all_within_status(u, x, dense, has_persisted) == Some(true))
                    {
                        continue;
                    }
                    let follow = {
                        let verdict_stamp = &mut self.verdict_stamp;
                        let verdict_val = &mut self.verdict_val;
                        let verdict_mark = self.verdict_mark;
                        let verdict_x = self.verdict_x;
                        let persist = self.persist_verdicts;
                        let verdict_bare = &mut self.verdict_bare;
                        let bare_cache = &mut self.bare_cache;
                        let into = &self.graph.into;
                        let mut within = |mask: ValueId| {
                            within_bare_cached(
                                m,
                                loops,
                                verdict_stamp,
                                verdict_val,
                                verdict_mark,
                                verdict_x,
                                persist,
                                bare_cache,
                                mask,
                                x,
                                verdict_bare,
                            )
                        };
                        match fast_reader_edge(m, &self.graph.u_kind, u, v) {
                            ReaderEdge::Fail => None,
                            ReaderEdge::Follow => Some(true),
                            ReaderEdge::YesArm(condition) => Some(!masks.any_mask(m, condition, &mut within)),
                            ReaderEdge::And => Some(!and_args(&m.values[ui].op).iter().any(|&o| o != v && within(o))),
                            ReaderEdge::ReadLane(lane) if lane_within_in(m, place, into, u, lane, &mut within) => Some(false),
                            ReaderEdge::Lanes(lanes) if within(lanes) => Some(false),
                            ReaderEdge::ReadLane(_) | ReaderEdge::Lanes(_) => None,
                        }
                    };
                    match follow {
                        None => {
                            self.mark_all_within_failed_chain(root, v, x);
                            return false;
                        }
                        Some(false) => continue,
                        Some(true) => {}
                    }
                }
                if self.stamp[ui] == mark {
                    continue;
                }
                if self.graph.fails[ui] || (self.graph.reaches_exec[ui] & fail_wide) != 0 {
                    self.mark_all_within_failed_chain(root, v, x);
                    return false;
                }
                match self.all_within_status(u, x, dense, has_persisted) {
                    Some(false) => {
                        self.mark_all_within_failed_chain(root, v, x);
                        return false;
                    }
                    Some(true) => continue,
                    None => {}
                }
                self.stamp[ui] = mark;
                self.zero_parent[ui] = v.0;
                self.wide_steps = match self.wide_steps.checked_sub(1) {
                    Some(left) => left,
                    None => return false,
                };
                self.visited.push(u);
                self.work.push(u);
            }
        }
        if !self.persist_verdicts && dense {
            let vmark = self.verdict_mark;
            let vstamp = &mut self.verdict_stamp;
            let vval = &mut self.verdict_val;
            for &v in &self.visited {
                let idx = v.index();
                if vstamp[idx] == vmark {
                    vval[idx] = (vval[idx] & !VERDICT_MASK) | VERDICT_PROVED;
                } else {
                    vstamp[idx] = vmark;
                    vval[idx] = VERDICT_PROVED;
                }
            }
        } else {
            for i in 0..self.visited.len() {
                let v = self.visited[i];
                self.set_verdict(v, x, Verdict::Proved);
            }
        }
        true
    }

    /// Whether the phi `u` at users edge `edge` of `v` takes `v` round a cycle, and the skip mask `skipped` finds for it.
    #[inline]
    pub(super) fn phi_arm(&mut self, edge: usize, u: ValueId, v: ValueId) -> (bool, Option<ValueId>) {
        let code = self.fresh_memo.known(self.fresh_memo.arms[edge]).unwrap_or_else(|| {
            let (back, y) = match &self.m.values[u.index()].op {
                Op::Phi(arms) => (
                    self.place.block.get(u.index()).is_none_or(|&b| b == usize::MAX || self.graph.cyclic[b])
                        && self.place.back_arm(self.m, u, v),
                    self.skipped(arms.iter().map(|&(e, a)| (e, Some(a))), v),
                ),
                Op::DescriptorPhi(arms) => {
                    let bound = arms.iter().map(|(e, a)| (*e, matches!(a, DescriptorArm::Bound(b) if *b == v).then_some(v)));
                    (false, self.skipped(bound, v))
                }
                _ => (false, None),
            };
            let code = y.map_or(0, |y| (y.0 + 1) << 1) | u32::from(back);
            self.fresh_memo.arms[edge] = u64::from(self.fresh_memo.mark) << 32 | u64::from(code);
            code
        });
        (code & 1 != 0, (code >> 1).checked_sub(1).map(ValueId))
    }

    /// Fills `fresh` with the once-valued masks whose lanes take select `u`'s `yes` arm over its `no`.
    #[inline]
    pub(super) fn fresh_of_no(&mut self, u: ValueId, condition: ValueId) {
        self.fresh.clear();
        match self.fresh_memo.known(self.fresh_memo.nos[u.index()]) {
            Some(0) => return,
            Some(y) if y > 1 => return self.fresh.push(ValueId(y - 2)),
            _ => {}
        }
        let mut fresh = std::mem::take(&mut self.fresh);
        self.masks.for_each_mask(self.m, condition, |z| {
            if self.once(z) {
                fresh.push(z);
            }
        });
        let code = match *fresh {
            [] => 0,
            [y] => y.0 + 2,
            _ => 1,
        };
        self.fresh_memo.nos[u.index()] = u64::from(self.fresh_memo.mark) << 32 | u64::from(code);
        self.fresh = fresh;
    }

    /// The skip mask `y` when every arm of a phi carrying `v` enters on one `!Any(y)` edge and `y` lies on no cycle.
    pub(super) fn skipped(&self, arms: impl IntoIterator<Item = (EdgeId, Option<ValueId>)>, v: ValueId) -> Option<ValueId> {
        let mut y = None;
        for (edge, a) in arms {
            if a != Some(v) {
                continue;
            }
            let s = self.graph.skips.mask(self.m, edge)?;
            if y.is_some_and(|y| y != s) {
                return None;
            }
            y = Some(s);
        }
        y.filter(|&y| self.once(y))
    }

    /// `y` is defined in a block on no cycle, so it holds one value for the whole invocation.
    pub(super) fn once(&self, y: ValueId) -> bool {
        self.place.block.get(y.index()).is_some_and(|&b| b != usize::MAX && !self.graph.cyclic[b])
    }
}

/// `implies_union(mask, [x, ..ys])` once `x` alone failed.
pub(super) fn within_extra_in(
    m: &Module,
    loops: &Loops,
    extras: &Extras,
    probes: &std::cell::Cell<usize>,
    mask: ValueId,
    x: ValueId,
    ys: &[u64],
) -> bool {
    let count = ys.iter().map(|w| w.count_ones() as usize).sum::<usize>();
    probes.set(probes.get() + count);
    if bits(ys).any(|i| extras.masks[i] == mask) {
        return true;
    }
    let matters = |u: ValueId| matters(m, loops, mask, u, COVER_DEPTH);
    let mut rel_buf = [ValueId(0); EXTRA_CAP + 65];
    let mut rlen = 0usize;
    let splits = can_split_cover(m, same_type_source(m, mask));
    for u in bits(ys).map(|i| extras.masks[i]).filter(|&u| u != x) {
        match loops.refuted_below(m, mask, u) {
            Some(true) => continue,
            // One member covering `mask` alone decides the union; unsplit, `mask` has no other way to matter.
            Some(false) if implies_in(m, loops, mask, u, COVER_DEPTH) => return true,
            Some(false) if !splits => continue,
            _ => {}
        }
        if rlen < rel_buf.len() && matters(u) {
            rel_buf[rlen] = u;
            rlen += 1;
        }
    }
    let grows = count + 1 < 16 && (and_n2(m, x).is_some() || ys.iter().zip(&extras.grows).any(|(y, g)| y & g != 0));
    if rlen == 0 {
        if !grows {
            return false;
        }
        if matters(x) {
            rel_buf[rlen] = x;
            rlen += 1;
        }
    } else {
        if rlen < rel_buf.len() && matters(x) {
            rel_buf[rlen] = x;
            rlen += 1;
        }
        if rlen > 1 {
            rel_buf[..rlen].sort_unstable();
            let mut w = 1usize;
            for i in 1..rlen {
                if rel_buf[i] != rel_buf[w - 1] {
                    rel_buf[w] = rel_buf[i];
                    w += 1;
                }
            }
            rlen = w;
        }
        let lower = covered(m, loops, mask, loops.cover_id(&rel_buf[..rlen]), COVER_DEPTH);
        if lower || !grows {
            return lower;
        }
    }
    let mut cover_buf = [ValueId(0); 16];
    let mut clen = 0usize;
    cover_buf[clen] = x;
    clen += 1;
    for i in bits(ys) {
        if clen < cover_buf.len() {
            cover_buf[clen] = extras.masks[i];
            clen += 1;
        }
    }
    cover_buf[..clen].sort_unstable();
    let cover = &cover_buf[..clen];
    if let Some(added) = growth(m, cover) {
        let before = rlen;
        for p in added {
            if rlen < rel_buf.len() && matters(p) {
                rel_buf[rlen] = p;
                rlen += 1;
            }
        }
        if rlen == before {
            return false;
        }
        rel_buf[..rlen].sort_unstable();
        if !covered(m, loops, mask, loops.cover_id(&rel_buf[..rlen]), COVER_DEPTH) {
            return false;
        }
    }
    implies_union_id(m, loops, mask, loops.cover_id(cover), COVER_DEPTH)
}

/// `lane` is `FindLsb(y)`, bare or in a first-lane `Select(Any(y), FindLsb(y), _)`, with `y` accepted and non-empty on arrival at `reader`.
pub(super) fn lane_within_in(
    m: &Module,
    place: &Placement,
    into: &[Option<EdgeId>],
    reader: ValueId,
    lane: ValueId,
    within: &mut impl FnMut(ValueId) -> bool,
) -> bool {
    let op = |x: ValueId| &m.values[x.index()].op;
    let first = |x: ValueId| match op(x) {
        Op::Mask(MaskOp::FindLsb, a) => a.as_slice().first().copied(),
        _ => None,
    };
    let y = match op(lane) {
        Op::Select { condition, yes, .. } => match op(*condition) {
            Op::Mask(MaskOp::Any, a) => first(*yes).filter(|y| a.as_slice().first() == Some(y)),
            _ => None,
        },
        _ => first(lane),
    };
    let Some(y) = y else {
        return false;
    };
    let at = place.block[reader.index()];
    within(y)
        && at != usize::MAX
        && arrived_nonempty(m, place, into, at).any(|z| implies_in(m, &place.loops, z, y, IMPLY_DEPTH))
}

use super::*;

/// How many Bitcast/Compose/Extract levels an arm is searched for selects on the outer condition.
pub(super) const ARM_DEPTH: u32 = 4;

#[inline(always)]
pub(super) fn can_spec_arm(m: &Module, v: ValueId, condition: ValueId) -> bool {
    match &m.values[v.index()].op {
        Op::Select { condition: c, .. } => *c == condition,
        Op::Bitcast(_) | Op::Extract { .. } | Op::Compose(_) => true,
        _ => false,
    }
}

#[inline]
fn has_same_cond_arm(m: &Module, mut v: ValueId, condition: ValueId, mut depth: u32) -> bool {
    loop {
        match &m.values[v.index()].op {
            Op::Select { condition: c, .. } => return *c == condition,
            _ if depth == 0 => return false,
            Op::Bitcast(a) => {
                v = *a;
                depth -= 1;
            }
            Op::Extract { value, .. } => {
                v = *value;
                depth -= 1;
            }
            Op::Compose(parts) => {
                return parts.iter().any(|&p| has_same_cond_arm(m, p, condition, depth - 1));
            }
            _ => return false,
        }
    }
}

/// Rule 11: in `Select{c, y, n}` each arm only ever runs with `c` fixed, so a same-`c` select reached through
/// bitcasts, composes and extracts of an arm resolves to its matching arm, in rebuilt copies placed before the select.
pub(super) fn specialize_select_arms(m: &mut Module, track_settled: bool) -> (Dirty, Vec<ValueId>) {
    let mut before: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    let mut dirty = Dirty::NONE;
    let mut seeds: Vec<ValueId> = Vec::new();
    let mut arms_opt: Option<ArmSpec> = None;
    for b in 0..m.blocks.len() {
        let n_inst = m.blocks[b].instructions.len();
        for i in 0..n_inst {
            let id = m.blocks[b].instructions[i];
            let Op::Select { condition, yes, no } = m.values[id.index()].op else {
                continue;
            };
            if yes == no {
                continue;
            }
            let try_yes = has_same_cond_arm(m, yes, condition, ARM_DEPTH);
            let try_no = has_same_cond_arm(m, no, condition, ARM_DEPTH);
            if !try_yes && !try_no {
                continue;
            }
            let arms = arms_opt.get_or_insert_with(|| ArmSpec {
                condition: ValueId(0),
                memo: FxMap::default(),
                placed: Vec::new(),
                visiting: FxSet::default(),
                cyclic: false,
            });
            let mark = m.values.len();
            arms.condition = condition;
            if !arms.memo.is_empty() {
                arms.memo.clear();
            }
            arms.placed.clear();
            if !arms.visiting.is_empty() {
                arms.visiting.clear();
            }
            arms.cyclic = false;
            let y = if try_yes { arms.resolve(m, yes, true, ARM_DEPTH) } else { None };
            let n = if try_no { arms.resolve(m, no, false, ARM_DEPTH) } else { None };
            if arms.cyclic {
                m.values.truncate(mark);
                continue;
            }
            if y.is_none() && n.is_none() {
                continue;
            }
            if track_settled {
                seeds.push(id);
                if y.is_some() {
                    seeds.push(yes);
                }
                if n.is_some() {
                    seeds.push(no);
                }
            }
            dirty.set(Dirty::SELECTS.union(Dirty::PURE));
            if matches!(m.values[id.index()].ty, Ty::Mask | Ty::BOOL) {
                dirty.set(Dirty::MASKS);
            }
            m.values[id.index()].op = Op::Select {
                condition,
                yes: y.unwrap_or(yes),
                no: n.unwrap_or(no),
            };
            if !arms.placed.is_empty() {
                before.entry(id).or_default().extend(arms.placed.drain(..));
            }
        }
    }
    if dirty.is_empty() {
        return (Dirty::NONE, seeds);
    }
    splice_before(m, &before);
    (dirty, seeds)
}

/// Places each value's new copies right before it.
pub(super) fn splice_before(m: &mut Module, before: &FxMap<ValueId, Vec<ValueId>>) {
    for blk in &mut m.blocks {
        if !blk.instructions.iter().any(|v| before.contains_key(v)) {
            continue;
        }
        let mut out = Vec::with_capacity(blk.instructions.len());
        for &id in &blk.instructions {
            if let Some(extra) = before.get(&id) {
                out.extend_from_slice(extra);
            }
            out.push(id);
        }
        blk.instructions = out;
    }
}

/// Select levels the Rule 13 arm walk descends.
pub(super) const BOUND_ARM_DEPTH: u32 = 64;

/// Rule 13: the `yes` arm of `Select(LaneBit(T), y, n)` runs only on lanes of `T ⊆ Ballot(r == x)`, so a
/// `Select(r == k, _, b)` inside `y` with `k` above every lane bound of `x` on `T` is `b` there; `y` is rebuilt in copies
/// placed before the select, and `r` itself is never touched (an empty `T` may read lane 0).
pub(super) fn specialize_lane_bounded_arms(m: &mut Module, tree: &Tree, state: &mut SettleState) -> (Dirty, Vec<ValueId>) {
    if state.no_ballot_eq() {
        return (Dirty::NONE, Vec::new());
    }
    let has_ballot_eq = m.values.iter().any(|v| {
        if v.guard.is_some() {
            return false;
        }
        let Op::Mask(MaskOp::Ballot, args) = &v.op else {
            return false;
        };
        let Some(&c) = args.as_slice().first() else {
            return false;
        };
        let cv = &m.values[c.index()];
        cv.guard.is_none()
            && matches!(
                &cv.op,
                Op::Int(IntOp::Cmp { op: CmpOp::Eq, .. }, cmp_args) if cmp_args.as_slice().len() == 2
            )
    });
    if !has_ballot_eq {
        state.set_no_ballot_eq();
        return (Dirty::NONE, Vec::new());
    }
    let track_settled = state.has_rule4_settled();
    let mut plans: Vec<(ValueId, FxSet<ValueId>)> = Vec::new();
    let loops_cell: OnceCell<Loops> = OnceCell::new();
    {
        let mut lb: Option<LaneBound<'_>> = None;
        let mut tests: Vec<(ValueId, ValueId, u32)> = Vec::new();
        let mut seen: FxSet<ValueId> = FxSet::default();
        let mut peers: Vec<ValueId> = Vec::new();
        let mut eq_cache: FxMap<ValueId, Vec<(ValueId, ValueId)>> = FxMap::default();
        let mut conjuncts: Vec<ValueId> = Vec::new();
        for blk in &m.blocks {
            for &sel in &blk.instructions {
                let value = &m.values[sel.index()];
                let Op::Select { condition, yes, .. } = value.op else {
                    continue;
                };
                if value.guard.is_some()
                    || m.values[condition.index()].guard.is_some()
                    || !matches!(m.values[yes.index()].op, Op::Select { .. })
                {
                    continue;
                }
                let Some(t) = lane_mask(m, condition) else {
                    continue;
                };
                let eq_pairs = eq_cache.entry(t).or_insert_with(|| collect_eq_pairs(m, t, &mut conjuncts));
                if eq_pairs.is_empty() {
                    continue;
                }
                tests.clear();
                seen.clear();
                arm_eq_tests(m, yes, eq_pairs, BOUND_ARM_DEPTH, &mut seen, &mut tests);
                if tests.is_empty() {
                    continue;
                }
                let loops = loops_cell.get_or_init(|| state.take_loops(m, tree));
                let lb = lb.get_or_insert_with(|| LaneBound::new(m, loops));
                peers.clear();
                peers.extend(tests.iter().map(|&(_, x, _)| x));
                peers.sort_unstable();
                peers.dedup();
                let mut refuted = FxSet::default();
                for &x in &peers {
                    let Some(max_k) = tests.iter().filter(|&&(_, y, _)| y == x).map(|&(_, _, k)| k).max().filter(|&k| k > 0) else {
                        continue;
                    };
                    let Some(bound) = lb.least_bound(x, Some(t), max_k - 1) else {
                        continue;
                    };
                    refuted.extend(tests.iter().filter(|&&(_, y, k)| y == x && k > bound).map(|&(s, _, _)| s));
                }
                if !refuted.is_empty() {
                    plans.push((sel, refuted));
                }
            }
        }
    }
    if let Some(loops) = loops_cell.into_inner() {
        state.put_loops(loops);
    }
    if plans.is_empty() {
        return (Dirty::NONE, Vec::new());
    }
    let mut before: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    let mut dirty = Dirty::NONE;
    let mut seeds: Vec<ValueId> = Vec::new();
    for (sel, refuted) in plans {
        let Op::Select { condition, yes, no } = m.values[sel.index()].op else {
            continue;
        };
        let mut prune = Prune { refuted, memo: FxMap::default(), placed: Vec::new() };
        let Some(y) = prune.arm(m, yes, BOUND_ARM_DEPTH) else {
            continue;
        };
        if track_settled {
            seeds.push(sel);
            seeds.push(yes);
        }
        m.values[sel.index()].op = Op::Select { condition, yes: y, no };
        dirty.set(Dirty::SELECTS.union(Dirty::PURE));
        if matches!(m.values[sel.index()].ty, Ty::Mask | Ty::BOOL) {
            dirty.set(Dirty::MASKS);
        }
        if !prune.placed.is_empty() {
            before.entry(sel).or_default().extend(prune.placed);
        }
    }
    splice_before(m, &before);
    (dirty, seeds)
}

/// All `(p, q)` pairs from `Ballot(p == q)` conjuncts of `lanes` (`Ty::U32` operands, unguarded).
pub(super) fn collect_eq_pairs(m: &Module, lanes: ValueId, conjuncts: &mut Vec<ValueId>) -> Vec<(ValueId, ValueId)> {
    conjuncts.clear();
    and_tree(m, lanes, AND_TREE_DEPTH, conjuncts);
    let mut out = Vec::new();
    for &q in conjuncts.iter() {
        let v = &m.values[q.index()];
        let Op::Mask(MaskOp::Ballot, c) = &v.op else {
            continue;
        };
        let Some(&c) = c.as_slice().first() else {
            continue;
        };
        let cv = &m.values[c.index()];
        let Op::Int(IntOp::Cmp { op: CmpOp::Eq, .. }, args) = &cv.op else {
            continue;
        };
        if v.guard.is_some() || cv.guard.is_some() {
            continue;
        }
        if let &[p, x] = args.as_slice() {
            out.push((p, x));
        }
    }
    out
}

/// Each unguarded `s = Select(r == k, _, _)` in `v`'s select tree with `r == x` on every lane of `t`, as `(s, x, k)`.
pub(super) fn arm_eq_tests(
    m: &Module,
    v: ValueId,
    eq_pairs: &[(ValueId, ValueId)],
    depth: u32,
    seen: &mut FxSet<ValueId>,
    out: &mut Vec<(ValueId, ValueId, u32)>,
) {
    let value = &m.values[v.index()];
    let Op::Select { condition, yes, no } = value.op else {
        return;
    };
    if value.guard.is_some() || !seen.insert(v) {
        return;
    }
    if let Some((r, k)) = eq_constant(m, condition)
        && let Some(x) = eq_pairs.iter().find_map(|&(p, q)| {
            if p == r && m.values[q.index()].ty == Ty::U32 {
                Some(q)
            } else if q == r && m.values[p.index()].ty == Ty::U32 {
                Some(p)
            } else {
                None
            }
        })
    {
        out.push((v, x, k));
    }
    if depth > 0 {
        arm_eq_tests(m, yes, eq_pairs, depth - 1, seen, out);
        arm_eq_tests(m, no, eq_pairs, depth - 1, seen, out);
    }
}

/// One Rule 13 arm rewrite: refuted selects become their `no` arm, the selects above them copies placed before the select.
pub(super) struct Prune {
    pub(super) refuted: FxSet<ValueId>,
    pub(super) memo: FxMap<ValueId, Option<ValueId>>,
    pub(super) placed: Vec<ValueId>,
}

impl Prune {
    /// `v` with every refuted select in its select tree replaced by its `no` arm; `None` when nothing changes.
    pub(super) fn arm(&mut self, m: &mut Module, v: ValueId, depth: u32) -> Option<ValueId> {
        if let Some(&r) = self.memo.get(&v) {
            return r;
        }
        let value = &m.values[v.index()];
        let (ty, offset) = (value.ty, value.offset);
        let out = match value.op {
            Op::Select { no, .. } if self.refuted.contains(&v) => Some(self.arm(m, no, depth.saturating_sub(1)).unwrap_or(no)),
            Op::Select { condition, yes, no } if depth > 0 && value.guard.is_none() => {
                let (y, n) = (self.arm(m, yes, depth - 1), self.arm(m, no, depth - 1));
                (y.is_some() || n.is_some()).then(|| {
                    let id = super::super::push(m, offset, ty, Op::Select { condition, yes: y.unwrap_or(yes), no: n.unwrap_or(no) });
                    self.placed.push(id);
                    id
                })
            }
            _ => None,
        };
        self.memo.insert(v, out);
        out
    }
}

/// One select's arm rewrite; its copies are placed before that select only, so they are never shared.
pub(super) struct ArmSpec {
    pub(super) condition: ValueId,
    pub(super) memo: FxMap<(ValueId, bool), Option<ValueId>>,
    pub(super) placed: Vec<ValueId>,
    /// F444: same-condition select chains keep `depth`, so a cyclic one (only in dead code) is caught here instead.
    pub(super) visiting: FxSet<(ValueId, bool)>,
    pub(super) cyclic: bool,
}

impl ArmSpec {
    /// `v` with every reachable `Select{condition, ..}` replaced by its `side` arm; `None` when nothing changes or
    /// the walk meets a cycle, which sets `cyclic`.
    pub(super) fn resolve(&mut self, m: &mut Module, v: ValueId, side: bool, depth: u32) -> Option<ValueId> {
        if !can_spec_arm(m, v, self.condition) {
            return None;
        }
        let key = (v, side);
        if let Some(&r) = self.memo.get(&key) {
            return r;
        }
        if !self.visiting.insert(key) {
            self.cyclic = true;
            return None;
        }
        let out = self.rebuild(m, v, side, depth);
        self.visiting.remove(&key);
        self.memo.insert(key, out);
        out
    }

    pub(super) fn rebuild(&mut self, m: &mut Module, v: ValueId, side: bool, depth: u32) -> Option<ValueId> {
        let value = &m.values[v.index()];
        let (ty, offset) = (value.ty, value.offset);
        let op = match &value.op {
            Op::Select { condition, yes, no } if *condition == self.condition => {
                let arm = if side { *yes } else { *no };
                return Some(self.resolve(m, arm, side, depth).unwrap_or(arm));
            }
            _ if depth == 0 => return None,
            Op::Bitcast(a) => {
                let a = *a;
                Op::Bitcast(self.resolve(m, a, side, depth - 1)?)
            }
            Op::Extract { value, index } => {
                let (value, index) = (*value, *index);
                Op::Extract {
                    value: self.resolve(m, value, side, depth - 1)?,
                    index,
                }
            }
            Op::Compose(parts) => {
                let parts = parts.clone();
                let new: Vec<Option<ValueId>> =
                    parts.iter().map(|&p| self.resolve(m, p, side, depth - 1)).collect();
                if new.iter().all(Option::is_none) {
                    return None;
                }
                Op::Compose(parts.iter().zip(new).map(|(&p, n)| n.unwrap_or(p)).collect())
            }
            _ => return None,
        };
        let id = super::super::push(m, offset, ty, op);
        self.placed.push(id);
        Some(id)
    }
}

pub(super) enum Rewrite {
    Value(ValueId),
    Op(Op),
}

/// The source a fetch-inactive cross-lane read fetches from every lane, EXEC or not.
pub(super) fn fetch_inactive_source(op: &Op) -> Option<ValueId> {
    match op {
        Op::Lane(
            LaneOp::Swizzle(_)
                | LaneOp::Dpp { fetch_inactive: true, .. }
                | LaneOp::Permlane16 { fetch_inactive: true, .. },
            a,
        ) => a.as_slice().first().copied(),
        Op::Lane(LaneOp::Bpermute, a) => a.as_slice().get(1).copied(),
        _ => None,
    }
}

pub(in crate::v2::opt) fn is_fetch_inactive_source(op: &Op) -> bool {
    fetch_inactive_source(op).is_some()
}

/// A fetch-inactive cross-lane read every enabled lane of which reads an in-wave source lane: never a shift off a row's
/// edge, nor a disabled row or bank keeping its old value.
pub(super) fn in_range_fetch_inactive(op: LaneOp) -> bool {
    match op {
        LaneOp::Swizzle(_) => true,
        LaneOp::Permlane16 { fetch_inactive, .. } => fetch_inactive,
        LaneOp::Dpp { ctrl, row_mask: 0xf, bank_mask: 0xf, fetch_inactive: true, .. } => matches!(
            ctrl,
            DppCtrl::Quad(_) | DppCtrl::RowMirror | DppCtrl::RowHalfMirror | DppCtrl::RowRor(_) | DppCtrl::Lanes8(_)
        ),
        _ => false,
    }
}

/// Fetch-inactive sources `Select(LaneBit(launched), x, 0)`: each lane's own bit is set, yet a lane the guest never
/// launched must still read 0, so neither the select nor its lane bit folds for that use.
pub(super) struct LaunchGates {
    pub(super) selects: FxSet<ValueId>,
    /// Each gate's lane bit, and whether anything besides gates reads it.
    pub(super) bits: FxMap<ValueId, bool>,
}

pub(super) const GATE: u8 = 1;
pub(super) const SHARED: u8 = 2;

impl LaunchGates {
    pub(super) fn of_checked(m: &Module, fwd: &mut Forward) -> (Self, bool) {
        let mut any_fetch = false;
        let mut selects = FxSet::default();
        for v in &m.values {
            if let Some(src) = fetch_inactive_source(&v.op) {
                any_fetch = true;
                if zero_where_unlaunched(m, src) {
                    selects.insert(src);
                }
            }
        }
        let mut bits = FxMap::default();
        if selects.is_empty() {
            return (Self { selects, bits }, any_fetch);
        }
        let shared = Self::shared_bits(m, &selects);
        for &sel in &selects {
            let Op::Select { condition, .. } = m.values[sel.index()].op else {
                continue;
            };
            fwd.pin(sel, condition);
            bits.insert(condition, shared[condition.index()] == SHARED);
        }
        (Self { selects, bits }, true)
    }

    /// Per value, `SHARED` for a gate condition a block-level site or a non-gate value reads, `GATE` for any other.
    pub(super) fn shared_bits(m: &Module, selects: &FxSet<ValueId>) -> Vec<u8> {
        let mut state = vec![0u8; m.values.len()];
        let mut unshared = 0usize;
        for &sel in selects {
            if let Op::Select { condition, .. } = m.values[sel.index()].op
                && let Some(s) = state.get_mut(condition.index())
            {
                unshared += usize::from(*s != GATE);
                *s = GATE;
            }
        }
        let mut read = |x: ValueId| {
            if let Some(s) = state.get_mut(x.index())
                && *s == GATE
            {
                *s = SHARED;
                unshared -= 1;
            }
            unshared == 0
        };
        for (i, v) in m.values.iter().enumerate() {
            if !matches!(v.op, Op::Select { .. }) || !selects.contains(&ValueId(i as u32)) {
                let mut done = false;
                v.for_each_input(|x| done = read(x));
                if done {
                    return state;
                }
            }
        }
        for b in &m.blocks {
            read(b.exec.0);
            if let Terminator::If { condition: c, .. } | Terminator::Switch { selector: c, .. } = &b.terminator {
                read(*c);
            }
            for e in b.terminator.edges() {
                read(e.exec.0);
            }
        }
        state
    }
}

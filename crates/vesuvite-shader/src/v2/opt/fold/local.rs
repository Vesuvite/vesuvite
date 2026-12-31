use super::*;

pub(super) struct LazyLoops<'a> {
    pub(super) tree: &'a Tree,
    pub(super) slot: Option<Loops>,
    pub(super) enabled: bool,
    /// `slot` was described for this fold: once, and until `set_op` first changes the module.
    pub(super) described: bool,
}

impl<'a> LazyLoops<'a> {
    pub(super) fn get(&mut self, m: &Module) -> Option<&Loops> {
        if !self.enabled {
            return None;
        }
        let loops = self.slot.get_or_insert_with(|| Loops::with_tree(m, self.tree));
        if !std::mem::replace(&mut self.described, true) {
            loops.describe(m, &self.tree.dom);
        }
        Some(loops)
    }

    /// The fold's one in-place write: what `slot` describes ends with it (`implies_under` re-proves each refutation in debug builds).
    pub(super) fn set_op(&mut self, m: &mut Module, id: ValueId, op: Op) {
        self.undescribe();
        m.values[id.index()].op = op;
    }

    pub(super) fn undescribe(&self) {
        if let Some(loops) = &self.slot {
            loops.undescribe();
        }
    }
}

/// Fast linear constant/identity fold for pre-pruning giant CFGs without building `Loops` or `WaveUniform`.
pub(in crate::v2::opt) fn fast_local_fold(m: &mut Module, tree: &Tree) -> bool {
    !local_fold_inner(m, tree, None).0.is_empty()
}

pub(super) fn local_with_state(m: &mut Module, tree: &Tree, state: &mut SettleState) -> (Dirty, bool) {
    local_fold_inner(m, tree, Some(state))
}

/// Maximum consecutive non-rewriting hops through `op` that a downstream `simplify` rule can inspect.
#[inline]
pub(super) fn max_peek_hops(op: &Op) -> u8 {
    match op {
        Op::Lane(LaneOp::Write, _) => WRITE_DEPTH as u8,
        Op::Phi(_) => HALF_PHIS as u8,
        Op::Mask(..) => ABSORB_DEPTH as u8,
        Op::Compose(_)
        | Op::Bitcast(_)
        | Op::Extract { .. }
        | Op::Select { .. }
        | Op::Lane(LaneOp::Read | LaneOp::ReadFirst, _) => 3,
        Op::Int(..) => 2,
        _ => 0,
    }
}

pub(super) fn local_fold_inner(m: &mut Module, tree: &Tree, state: Option<&mut SettleState>) -> (Dirty, bool) {
    let start_len = m.values.len();
    let mut fwd = Forward::new(start_len);
    let mut state = state;
    let gates = if state.as_ref().is_some_and(|s| s.no_fetch_inactive) {
        LaunchGates { selects: FxSet::default(), bits: FxMap::default() }
    } else {
        let (gates, any_fetch) = LaunchGates::of_checked(m, &mut fwd);
        if !any_fetch
            && let Some(s) = state.as_deref_mut()
        {
            s.no_fetch_inactive = true;
        }
        gates
    };
    let mut consts = Consts::of(m);
    let allow_deep = state.is_some();
    let track_settled = state.as_ref().is_some_and(|s| s.has_rule4_settled());
    let mut lazy_loops = LazyLoops {
        tree,
        slot: state.as_deref_mut().and_then(|s| s.loops.take()),
        enabled: allow_deep,
        described: false,
    };
    let mut uni_slot = state.as_deref_mut().map(|s| std::mem::take(&mut s.uni));
    struct LocalFoldCtx {
        start_len: usize,
        track_settled: bool,
        op_dirty: Dirty,
        select_non_trivial: bool,
        mask_forwarded: bool,
        unsettled: Vec<ValueId>,
        frontier: Vec<(ValueId, u8)>,
        self_work: Vec<ValueId>,
        /// A `Users` snapshot will drive the later rounds, so readers gained since it was taken are kept beside it.
        has_users: bool,
        extra_users: FxMap<ValueId, Vec<ValueId>>,
    }

    impl LocalFoldCtx {
        fn record_rewrite(
            &mut self,
            m: &mut Module,
            fwd: &mut Forward,
            uni_slot: &mut Option<UniformCache>,
            loops: &mut LazyLoops<'_>,
            id: ValueId,
            rw: Rewrite,
        ) -> bool {
            match rw {
                Rewrite::Value(w) => {
                    let v = &m.values[id.index()];
                    let is_mask = matches!(v.ty, Ty::Mask | Ty::BOOL) || matches!(v.op, Op::Mask(..));
                    let is_nontrivial_sel = matches!(v.op, Op::Select { yes, no, .. } if yes != no);
                    if fwd.set(id, w) {
                        self.mask_forwarded |= is_mask;
                        self.select_non_trivial |= is_nontrivial_sel;
                        if self.track_settled {
                            self.unsettled.push(id);
                        }
                        self.frontier.push((id, 0));
                        true
                    } else {
                        false
                    }
                }
                Rewrite::Op(op) => {
                    if self.track_settled {
                        self.unsettled.push(id);
                        m.values[id.index()].for_each_input(|x| self.unsettled.push(x));
                    }
                    let old_d = value_dirty_domain(&m.values[id.index()]);
                    loops.set_op(m, id, op);
                    let new_v = &m.values[id.index()];
                    if self.has_users && !matches!(new_v.op, Op::Bits(_)) {
                        let start_len = self.start_len;
                        let extra_users = &mut self.extra_users;
                        new_v.op.for_each_operand(|x| {
                            if x.index() < start_len {
                                let list = extra_users.entry(x).or_default();
                                if list.last() != Some(&id) {
                                    list.push(id);
                                }
                            }
                        });
                    }
                    let mut d = old_d.union(value_dirty_domain(new_v));
                    if matches!(new_v.op, Op::Bits(_)) && matches!(new_v.ty, Ty::U32 | Ty::U64) {
                        if new_v.ty == Ty::U32 {
                            d.set(Dirty::LOADS);
                        }
                        d.set(Dirty::PRIVATE);
                    }
                    self.op_dirty.set(d);
                    if let Some(u) = uni_slot.as_mut()
                        && !u.is_empty()
                    {
                        // No rewrite here touches a memory access, so whether one writes a buffer still holds.
                        let writes = std::mem::take(&mut u.writes);
                        u.clear();
                        u.writes = writes;
                    }
                    self.frontier.push((id, 0));
                    if !matches!(m.values[id.index()].op, Op::Bits(_)) && may_simplify(&m.values[id.index()]) {
                        self.self_work.push(id);
                    }
                    true
                }
            }
        }
    }

    let mut ctx = LocalFoldCtx {
        start_len,
        track_settled,
        op_dirty: Dirty::NONE,
        select_non_trivial: false,
        mask_forwarded: false,
        unsettled: Vec::new(),
        frontier: Vec::new(),
        self_work: Vec::new(),
        has_users: state.as_ref().is_some_and(|s| s.users.is_some()),
        extra_users: FxMap::default(),
    };
    let mut saturated = false;

    // Every id a later round can still rewrite, in preorder: `simplify` never makes another id foldable.
    let mut foldable = state.as_deref_mut().map(|s| std::mem::take(&mut s.local_foldable)).unwrap_or_default();
    foldable.clear();
    // Round 0: single top-down preorder pass; if nothing rewrites, exit without building Users or worklists.
    for &b in &tree.preorder {
        let n_inst = m.blocks[b].instructions.len();
        for idx in 0..n_inst {
            let id = m.blocks[b].instructions[idx];
            if !may_simplify(&m.values[id.index()]) || fwd.get(id) != id {
                continue;
            }
            let rewrote = simplify(m, &fwd, &mut consts, &mut lazy_loops, uni_slot.as_mut(), &gates, id)
                .is_some_and(|rw| ctx.record_rewrite(m, &mut fwd, &mut uni_slot, &mut lazy_loops, id, rw));
            if !rewrote || (fwd.get(id) == id && may_simplify(&m.values[id.index()])) {
                foldable.push(id);
            }
        }
    }

    let mut users_opt: Option<Rc<Users>> = None;
    if !ctx.frontier.is_empty() {
        if let Some(users) = state.as_deref_mut().and_then(SettleState::take_cached_users) {
            let (mut work_stamp, mut work_hops, mut work_mark) = match state.as_deref_mut() {
                Some(s) => (
                    std::mem::take(&mut s.local_work_stamp),
                    std::mem::take(&mut s.local_work_hops),
                    s.local_work_mark,
                ),
                None => (Vec::new(), Vec::new(), 0u32),
            };
            if work_stamp.len() < start_len {
                work_stamp.resize(start_len, 0);
                work_hops.resize(start_len, 0);
            }
            let mut work: Vec<ValueId> = Vec::new();
            let mut alias_stack: Vec<(ValueId, u8)> = Vec::new();
            let mut cur_frontier: Vec<(ValueId, u8)> = Vec::new();
            for r in 1..ROUNDS {
                if ctx.frontier.is_empty() && ctx.self_work.is_empty() {
                    break;
                }
                std::mem::swap(&mut cur_frontier, &mut ctx.frontier);
                work_mark = work_mark.wrapping_add(1);
                if work_mark == 0 {
                    work_stamp.fill(0);
                    work_mark = 1;
                }
                work.clear();
                alias_stack.clear();
                for id in ctx.self_work.drain(..) {
                    let ui = id.index();
                    if ui < start_len && fwd.get(id) == id && work_stamp[ui] != work_mark {
                        work_stamp[ui] = work_mark;
                        work_hops[ui] = 0;
                        work.push(id);
                    }
                }
                for (v, hops) in cur_frontier.drain(..) {
                    alias_stack.push((v, hops));
                    while let Some((src, h)) = alias_stack.pop() {
                        let mut visit_user = |u: ValueId| {
                            let ui = u.index();
                            if ui >= start_len {
                                return;
                            }
                            if fwd.get(u) != u {
                                if work_stamp[ui] != work_mark || h < work_hops[ui] {
                                    work_stamp[ui] = work_mark;
                                    work_hops[ui] = h;
                                    alias_stack.push((u, h));
                                }
                            } else if work_stamp[ui] != work_mark {
                                work_stamp[ui] = work_mark;
                                work_hops[ui] = h;
                                work.push(u);
                            } else if h < work_hops[ui] {
                                work_hops[ui] = h;
                            }
                        };
                        for &u in users.of_value(src) {
                            visit_user(u);
                        }
                        if !ctx.extra_users.is_empty()
                            && let Some(extra) = ctx.extra_users.get(&src)
                        {
                            for &u in extra {
                                visit_user(u);
                            }
                        }
                    }
                }
                if work.is_empty() {
                    break;
                }
                work.sort_unstable();
                let mut round_rewrote = false;
                for &id in &work {
                    if fwd.get(id) != id {
                        continue;
                    }
                    let in_hops = work_hops[id.index()];
                    let rewrote = if may_simplify(&m.values[id.index()]) {
                        simplify(m, &fwd, &mut consts, &mut lazy_loops, uni_slot.as_mut(), &gates, id)
                            .is_some_and(|rw| ctx.record_rewrite(m, &mut fwd, &mut uni_slot, &mut lazy_loops, id, rw))
                    } else {
                        false
                    };
                    if rewrote {
                        round_rewrote = true;
                    } else if in_hops < max_peek_hops(&m.values[id.index()].op) {
                        ctx.frontier.push((id, in_hops + 1));
                    }
                }
                if r + 1 == ROUNDS && round_rewrote {
                    saturated = true;
                }
            }
            if let Some(s) = state.as_deref_mut() {
                s.local_work_stamp = work_stamp;
                s.local_work_hops = work_hops;
                s.local_work_mark = work_mark;
            }
            users_opt = Some(users);
        } else {
            // Avoid building a throwaway CSR `Users` graph when none is cached.
            let mut dirty = state.as_deref_mut().map(|s| std::mem::take(&mut s.local_dirty)).unwrap_or_default();
            if dirty.len() >= start_len {
                dirty.truncate(start_len);
                dirty.fill(0);
            } else {
                dirty.clear();
                dirty.resize(start_len, 0u8);
            }
            for &(v, _) in &ctx.frontier {
                if v.index() < start_len {
                    dirty[v.index()] = 1;
                }
            }
            for &v in &ctx.self_work {
                if v.index() < start_len {
                    dirty[v.index()] = 1;
                }
            }
            let mut has_fwd = fwd.any();
            for r in 1..ROUNDS {
                let mut round = false;
                let r_tag = r as u8;
                for &id in &foldable {
                    let idx = id.index();
                    if (dirty[idx] != r_tag && !any_foldable_input_dirty(&m.values[idx], &dirty, r_tag, &fwd, has_fwd))
                        || fwd.get(id) != id
                    {
                        continue;
                    }
                    dirty[idx] = r_tag + 1;
                    if let Some(rw) = simplify(m, &fwd, &mut consts, &mut lazy_loops, uni_slot.as_mut(), &gates, id)
                        && ctx.record_rewrite(m, &mut fwd, &mut uni_slot, &mut lazy_loops, id, rw)
                    {
                        round = true;
                        has_fwd = fwd.any();
                    }
                }
                if !round {
                    break;
                }
                if r + 1 == ROUNDS {
                    saturated = true;
                } else {
                    foldable.retain(|&id| fwd.get(id) == id && may_simplify(&m.values[id.index()]));
                }
            }
            if let Some(s) = state.as_deref_mut() {
                s.local_dirty = dirty;
            }
        }
    }

    if let Some(s) = state.as_deref_mut() {
        s.local_foldable = foldable;
    }
    lazy_loops.undescribe();
    consts.place(m);
    let fwd_dirty = fwd.apply_tracked(m);
    let mut total_dirty = ctx.op_dirty.union(fwd_dirty);
    if !fwd_dirty.is_empty() {
        if ctx.select_non_trivial {
            total_dirty.set(Dirty::SELECTS);
        }
        if ctx.mask_forwarded {
            total_dirty.set(Dirty::MASKS);
        }
    }
    if let Some(state) = state {
        if let Some(loops) = lazy_loops.slot {
            state.put_loops(loops);
        }
        if let Some(uni) = uni_slot {
            state.uni = uni;
        }
        if !total_dirty.is_empty() {
            if let Some(u) = users_opt {
                state.recycle_users_rc(u);
            }
            state.note_dirty_with_seeds(m, total_dirty, false, &ctx.unsettled);
        } else if m.values.len() != start_len {
            if let Some(u) = users_opt {
                state.recycle_users_rc(u);
            }
            state.recycle_users();
        } else if let Some(u) = users_opt {
            state.put_users(u);
        }
    }
    (total_dirty, saturated)
}

#[cfg(test)]
pub(super) fn queries_uniformity(m: &Module) -> bool {
    m.values.iter().any(|v| matches!(v.op, Op::Lane(LaneOp::Read | LaneOp::ReadFirst, _)))
}

#[inline(always)]
pub(super) fn mask_bits(ty: Ty) -> Option<u32> {
    match ty {
        Ty::S(s) if s.is_int() || s == Scalar::Bool => Some(s.bits()),
        _ => None,
    }
}

#[inline(always)]
pub(super) fn low(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

#[inline(always)]
pub(super) fn input_dirty(x: ValueId, dirty: &[u8], min_tag: u8, fwd: &Forward, has_fwd: bool) -> bool {
    if dirty.get(x.index()).copied().unwrap_or(0) >= min_tag {
        return true;
    }
    if has_fwd {
        let rx = fwd.get(x);
        if rx != x && dirty.get(rx.index()).copied().unwrap_or(0) >= min_tag {
            return true;
        }
    }
    false
}

#[inline(always)]
pub(super) fn any_foldable_input_dirty(v: &Value, dirty: &[u8], min_tag: u8, fwd: &Forward, has_fwd: bool) -> bool {
    if let Some(g) = v.guard
        && input_dirty(g.0, dirty, min_tag, fwd, has_fwd)
    {
        return true;
    }
    match &v.op {
        Op::Bitcast(a) | Op::Extract { value: a, .. } => input_dirty(*a, dirty, min_tag, fwd, has_fwd),
        Op::Select { condition, yes, no } => {
            input_dirty(*condition, dirty, min_tag, fwd, has_fwd)
                || input_dirty(*yes, dirty, min_tag, fwd, has_fwd)
                || input_dirty(*no, dirty, min_tag, fwd, has_fwd)
        }
        Op::Int(_, args) | Op::Mask(_, args) | Op::Lane(_, args) => {
            args.as_slice().iter().any(|&x| input_dirty(x, dirty, min_tag, fwd, has_fwd))
        }
        Op::Phi(arms) => arms.iter().any(|&(_, a)| input_dirty(a, dirty, min_tag, fwd, has_fwd)),
        Op::Compose(parts) => parts.iter().any(|&x| input_dirty(x, dirty, min_tag, fwd, has_fwd)),
        _ => false,
    }
}

#[inline(always)]
pub(super) fn may_simplify_int(op: IntOp) -> bool {
    matches!(
        op,
        IntOp::Cmp { .. }
            | IntOp::Min { .. }
            | IntOp::Max { .. }
            | IntOp::Not
            | IntOp::Add
            | IntOp::Sub
            | IntOp::SubBorrow
            | IntOp::BorrowOutWith
            | IntOp::Mul
            | IntOp::And
            | IntOp::Or
            | IntOp::Xor
            | IntOp::AndN2
            | IntOp::OrN2
            | IntOp::Nand
            | IntOp::Nor
            | IntOp::Xnor
            | IntOp::Shl
            | IntOp::Lshr
            | IntOp::Ashr
    )
}

/// Whether `simplify` has an arm for `v`; must mirror its match.
#[inline(always)]
pub(super) fn may_simplify(v: &Value) -> bool {
    !matches!(v.ty, Ty::Effect | Ty::Desc(_))
        && match v.op {
            Op::Bitcast(_)
            | Op::Extract { .. }
            | Op::Compose(_)
            | Op::Select { .. }
            | Op::Phi(_)
            | Op::Mask(..) => true,
            Op::Int(op, _) => may_simplify_int(op),
            Op::Lane(op, _) => matches!(op, LaneOp::Read) || in_range_fetch_inactive(op),
            _ => false,
        }
}

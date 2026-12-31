use super::*;

#[cfg(test)]
pub(super) fn fold_predicated_mask_any(m: &mut Module) -> bool {
    let tree = Tree::of(m);
    let mut state = SettleState::new();
    !fold_predicated_mask_any_in(m, &tree, &mut state).is_empty()
}

/// Fold `Mask(Any, M)` -> wave-uniform `Bool P` when `M ⊆ E`, `M & E == (P ? E : 0)`, and `wave_nonempty(m, E, b)`.
pub(super) fn fold_predicated_mask_any_in(m: &mut Module, tree: &Tree, state: &mut SettleState) -> Dirty {
    if state.ne_cache.any_clean {
        return Dirty::NONE;
    }
    let mut small_lsb = [ValueId(0); 8];
    let mut small_lsb_len = 0usize;
    let mut find_lsb_conds: Vec<ValueId> = Vec::new();
    let mut candidates: Vec<ValueId> = Vec::new();
    let pre_skip_mark = state.ne_cache.skip_any_mark;
    let pre_skip = &state.ne_cache.skip_any;
    for (idx, v) in m.values.iter().enumerate() {
        match &v.op {
            Op::Refused(_) => return Dirty::NONE,
            Op::Select { condition, yes, .. } => {
                if matches!(m.values[yes.index()].op, Op::Mask(MaskOp::FindLsb, _)) {
                    if find_lsb_conds.is_empty() && small_lsb_len < small_lsb.len() {
                        small_lsb[small_lsb_len] = *condition;
                        small_lsb_len += 1;
                    } else {
                        if find_lsb_conds.is_empty() {
                            find_lsb_conds.extend_from_slice(&small_lsb);
                        }
                        find_lsb_conds.push(*condition);
                    }
                }
            }
            Op::Mask(MaskOp::Any, a)
                if v.guard.is_none()
                    && (pre_skip_mark == 0 || pre_skip.get(idx).copied() != Some(pre_skip_mark)) =>
            {
                if a.as_slice().len() == 1
                    && matches!(&m.values[a.as_slice()[0].index()].op, Op::Select { .. } | Op::Mask(MaskOp::And | MaskOp::AndN2, _))
                {
                    candidates.push(ValueId(idx as u32));
                }
            }
            _ => {}
        }
    }
    if candidates.is_empty() {
        state.ne_cache.any_clean = true;
        return Dirty::NONE;
    }
    let loops = state.take_loops(m, tree);
    let find_lsb_guard = if find_lsb_conds.is_empty() {
        Vec::new()
    } else {
        let mut g = vec![false; m.values.len()];
        for c in find_lsb_conds {
            g[c.index()] = true;
        }
        g
    };
    let blocks = {
        let b = loops.cfg_of(m).0.clone();
        if b.len() == m.values.len() { b } else { Rc::new(value_blocks(m)) }
    };
    let mut placed_cands: Vec<(usize, ValueId)> = candidates
        .into_iter()
        .filter_map(|id| {
            let b = blocks[id.index()];
            (b < m.blocks.len()).then_some((b, id))
        })
        .collect();
    if placed_cands.len() > 1 {
        placed_cands.sort_unstable();
    }
    let full = ones(m.guest);
    let allow_ballot = m.stage != HwStage::Ps && (!compute(m.stage) || whole_waves(m));
    let mut plans: Vec<(usize, ValueId, UniformBool)> = Vec::new();
    {
        let _frozen = loops.freeze(m, &tree.dom);
        let mut uni_scratch = std::mem::take(&mut state.ne_cache.uni_scratch);
        uni_scratch.reset_cache(m.values.len());
        let mut memo = std::mem::take(&mut state.ne_cache.uniform_memo);
        memo.clear();
        let skip_mark = state.ne_cache.begin_skip_any(m.values.len());
        let mut skip_any = std::mem::take(&mut state.ne_cache.skip_any);
        let mut skip_any_kind = std::mem::take(&mut state.ne_cache.skip_any_kind);
        let mut has_skip_ne = state.ne_cache.has_skip_ne;
        let mut all_skipped = true;
        let mut ne_proof: Option<NonemptyProof<'_>> = None;
        let mut ne_cache = Some(std::mem::take(&mut state.ne_cache));
        for &(b, id) in &placed_cands {
            let Op::Mask(MaskOp::Any, a) = &m.values[id.index()].op else { continue };
            let &[mask] = a.as_slice() else { continue };
            let lsb_guarded = if find_lsb_guard.is_empty() {
                small_lsb[..small_lsb_len].contains(&id)
            } else {
                find_lsb_guard.get(id.index()).copied().unwrap_or(false)
            };
            if lsb_guarded {
                all_skipped = false;
                continue;
            }
            let (cands, cands_len) = base_mask_candidates(m, mask, m.blocks[b].exec.0);
            let mut saw_uni_false_any = false;
            let mut failed_ne = false;
            let mut folded = false;
            for &base in &cands[..cands_len] {
                if !implies_in(m, &loops, mask, base, ABSORB_DEPTH) {
                    continue;
                }
                let (expr, saw_uni_false) = uniform_on_mask(
                    m,
                    &state.uni.writes,
                    &mut uni_scratch,
                    &loops,
                    mask,
                    base,
                    full,
                    allow_ballot,
                    10,
                    &mut memo,
                );
                let Some(expr) = expr else {
                    if saw_uni_false {
                        saw_uni_false_any = true;
                    }
                    continue;
                };
                let ok = if ne_launch_set(m, base) {
                    true
                } else {
                    let proof = ne_proof.get_or_insert_with(|| {
                        NonemptyProof::from_cache(
                            m,
                            &tree.dom,
                            tree.cyclic(m),
                            &loops,
                            ne_cache.take().unwrap_or_default(),
                        )
                    });
                    proof.wave_nonempty_cached(base, b)
                };
                if ok {
                    plans.push((b, id, expr));
                    folded = true;
                    break;
                }
                failed_ne = true;
            }
            if folded || saw_uni_false_any {
                all_skipped = false;
            } else {
                skip_any[id.index()] = skip_mark;
                if failed_ne {
                    skip_any_kind[id.index()] = SKIP_NE;
                    has_skip_ne = true;
                } else {
                    skip_any_kind[id.index()] = SKIP_IMMUNE;
                }
            }
        }
        let mut restored = match ne_proof {
            Some(proof) => proof.into_cache(),
            None => ne_cache.unwrap_or_default(),
        };
        restored.uni_scratch = uni_scratch;
        restored.uniform_memo = memo;
        restored.skip_any = skip_any;
        restored.skip_any_kind = skip_any_kind;
        restored.skip_any_mark = skip_mark;
        restored.has_skip_ne = has_skip_ne;
        restored.any_clean = plans.is_empty() && all_skipped;
        state.ne_cache = restored;
    }
    if plans.is_empty() {
        state.put_loops(loops);
        return Dirty::NONE;
    }
    let start_len = m.values.len();
    let mut consts = Consts::of(m);
    let mut forwards: Vec<(ValueId, ValueId)> = Vec::new();
    let mut before: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    let mut dirty = Dirty::NONE;
    for (_, id, expr) in plans {
        let offset = m.values[id.index()].offset;
        match expr {
            UniformBool::Const(k) => {
                m.values[id.index()].op = Op::Bits(u64::from(k));
                dirty.set(Dirty::MASKS.union(Dirty::SELECTS).union(Dirty::PURE));
            }
            UniformBool::Val(w) => {
                forwards.push((id, w));
            }
            other => {
                let mut placed = Vec::new();
                let res = other.emit(m, offset, &mut consts, &mut placed);
                if !placed.is_empty() {
                    before.entry(id).or_default().extend(placed);
                }
                forwards.push((id, res));
            }
        }
    }
    consts.place(m);
    splice_before(m, &before);
    let mut fwd = Forward::new(m.values.len());
    for (id, w) in forwards {
        fwd.set(id, w);
    }
    let applied = fwd.apply_tracked(m);
    if !applied.is_empty() {
        dirty.set(applied.union(Dirty::MASKS).union(Dirty::SELECTS));
    }
    if !dirty.is_empty() {
        state.note_dirty(dirty, false);
    } else {
        state.put_loops(loops);
        if m.values.len() != start_len {
            state.recycle_users();
        }
    }
    dirty
}

/// Reconstruct Wave64 split `(Half{false}, Half{true})` U32-phi / U64-bitop mask chains feeding `FromBits` or `Cmp(Lg/Eq, _, 0)` back into `Ty::Mask` + `Mask(Any)`.
#[cfg(test)]
pub(super) fn reconstruct_split_masks(m: &mut Module) -> bool {
    let mut state = SettleState::new();
    !reconstruct_split_masks_with_state(m, &mut state).is_empty()
}

pub(super) fn reconstruct_split_masks_with_state(m: &mut Module, state: &mut SettleState) -> Dirty {
    state.reconstruct_blocked_by_escape = false;
    if m.guest != Width::W64 {
        return Dirty::NONE;
    }
    let u64_zero = |x: ValueId| matches!(m.values[x.index()].op, Op::Bits(0)) && m.values[x.index()].ty == Ty::S(Scalar::U64);
    let may_be_split_u64 = |u: ValueId| {
        let uv = &m.values[u.index()];
        uv.guard.is_none()
            && match &uv.op {
                Op::Mask(MaskOp::ToBits, _) | Op::Bits(_) | Op::Select { .. } => true,
                Op::Int(IntOp::And | IntOp::Or | IntOp::Xor | IntOp::AndN2 | IntOp::Not, _) => true,
                Op::Bitcast(c) => {
                    let cv = &m.values[c.index()];
                    cv.guard.is_none() && matches!(&cv.op, Op::Compose(parts) if parts.len() == 2)
                }
                _ => false,
            }
    };
    let mut targets: Vec<(ValueId, ValueId, Option<bool>)> = Vec::new();
    for (i, v) in m.values.iter().enumerate() {
        if v.guard.is_some() {
            continue;
        }
        let id = ValueId(i as u32);
        match &v.op {
            Op::Mask(MaskOp::FromBits, a) => {
                if let &[u] = a.as_slice()
                    && m.values[u.index()].ty == Ty::S(Scalar::U64)
                    && !matches!(m.values[u.index()].op, Op::Mask(MaskOp::ToBits, _) | Op::Bits(_))
                    && may_be_split_u64(u)
                {
                    targets.push((id, u, None));
                }
            }
            Op::Int(IntOp::Cmp { op: cmp @ (CmpOp::Lg | CmpOp::Neq | CmpOp::Eq), .. }, a) => {
                if let &[x, y] = a.as_slice() {
                    let u = if u64_zero(y) {
                        Some(x)
                    } else if u64_zero(x) {
                        Some(y)
                    } else {
                        None
                    };
                    if let Some(u) = u
                        && may_be_split_u64(u)
                    {
                        targets.push((id, u, Some(*cmp != CmpOp::Eq)));
                    }
                }
            }
            _ => {}
        }
    }
    if targets.is_empty() {
        return Dirty::NONE;
    }
    let owner_cell: OnceCell<Vec<usize>> = OnceCell::new();
    struct SplitCheck<'a> {
        m: &'a Module,
        owner: &'a OnceCell<Vec<usize>>,
        visiting: FxSet<(ValueId, ValueId)>,
        visiting_gen: u32,
        cycle_hits: u32,
        u64_memo: FxMap<ValueId, (u8, u8)>,
        pair_memo: FxMap<(ValueId, ValueId), (u8, u8)>,
        u64_scoped: FxMap<ValueId, (u32, u8)>,
        pair_scoped: FxMap<(ValueId, ValueId), (u32, u8)>,
    }

    impl SplitCheck<'_> {
        fn owner_of(&self, v: ValueId) -> usize {
            let owner = self.owner.get_or_init(|| value_blocks(self.m));
            owner[v.index()]
        }
        fn check_u64(&mut self, u: ValueId, depth: u8) -> bool {
            if depth == 0 {
                return false;
            }
            if let Some(&(min_true, max_false)) = self.u64_memo.get(&u) {
                if depth >= min_true {
                    return true;
                }
                if self.visiting.is_empty() && depth <= max_false {
                    return false;
                }
            }
            if !self.visiting.is_empty()
                && let Some(&(vgen, max_d)) = self.u64_scoped.get(&u)
                && vgen == self.visiting_gen
                && depth <= max_d
            {
                return false;
            }
            let hits_before = self.cycle_hits;
            let v = &self.m.values[u.index()];
            let ok = if v.guard.is_some() {
                false
            } else {
                match &v.op {
                    Op::Mask(MaskOp::ToBits, a) => a.as_slice().len() == 1,
                    Op::Bits(_) => true,
                    Op::Bitcast(c) => match &self.m.values[c.index()].op {
                        Op::Compose(parts) if self.m.values[c.index()].guard.is_none() => match *parts.as_slice() {
                            [lo, hi] => self.check_pair(lo, hi, depth - 1),
                            _ => false,
                        },
                        _ => false,
                    },
                    Op::Int(IntOp::And | IntOp::Or | IntOp::Xor | IntOp::AndN2, a) => {
                        a.as_slice().len() == 2
                            && self.check_u64(a.as_slice()[0], depth - 1)
                            && self.check_u64(a.as_slice()[1], depth - 1)
                    }
                    Op::Int(IntOp::Not, a) => a.as_slice().len() == 1 && self.check_u64(a.as_slice()[0], depth - 1),
                    Op::Select { yes, no, .. } => self.check_u64(*yes, depth - 1) && self.check_u64(*no, depth - 1),
                    _ => false,
                }
            };
            if self.cycle_hits == hits_before {
                let entry = self.u64_memo.entry(u).or_insert((u8::MAX, 0));
                if ok {
                    entry.0 = entry.0.min(depth);
                } else if self.visiting.is_empty() {
                    entry.1 = entry.1.max(depth);
                }
            }
            if !ok && !self.visiting.is_empty() {
                let slot = self.u64_scoped.entry(u).or_insert((self.visiting_gen, 0));
                if slot.0 != self.visiting_gen {
                    *slot = (self.visiting_gen, depth);
                } else {
                    slot.1 = slot.1.max(depth);
                }
            }
            ok
        }

        fn check_pair(&mut self, lo: ValueId, hi: ValueId, depth: u8) -> bool {
            if depth == 0 {
                return false;
            }
            let key = (lo, hi);
            if let Some(&(min_true, max_false)) = self.pair_memo.get(&key) {
                if depth >= min_true {
                    return true;
                }
                if self.visiting.is_empty() && depth <= max_false {
                    return false;
                }
            }
            if !self.visiting.is_empty()
                && let Some(&(vgen, max_d)) = self.pair_scoped.get(&key)
                && vgen == self.visiting_gen
                && depth <= max_d
            {
                return false;
            }
            let hits_before = self.cycle_hits;
            let (vl, vh) = (&self.m.values[lo.index()], &self.m.values[hi.index()]);
            let ok = if vl.guard.is_some() || vh.guard.is_some() {
                false
            } else {
                match (&vl.op, &vh.op) {
                    (Op::Mask(MaskOp::Half { high: false }, al), Op::Mask(MaskOp::Half { high: true }, ah)) => {
                        al.as_slice().len() == 1 && al.as_slice() == ah.as_slice()
                    }
                    (Op::Bits(_), Op::Bits(_)) => true,
                    (Op::Extract { value: el, index: 0 }, Op::Extract { value: eh, index: 1 }) if el == eh => {
                        if let Op::Bitcast(u) = self.m.values[el.index()].op
                            && self.m.values[el.index()].guard.is_none()
                            && self.m.values[u.index()].ty == Ty::S(Scalar::U64)
                        {
                            self.check_u64(u, depth - 1)
                        } else {
                            false
                        }
                    }
                    (Op::Phi(al), Op::Phi(ah))
                        if self.owner_of(lo) != usize::MAX
                            && self.owner_of(lo) == self.owner_of(hi)
                            && al.len() == ah.len()
                            && al.iter().zip(ah).all(|((el, _), (eh, _))| el == eh) =>
                    {
                        if !self.visiting.insert(key) {
                            self.cycle_hits += 1;
                            return true;
                        }
                        self.visiting_gen = self.visiting_gen.wrapping_add(1);
                        let ok = al.iter().zip(ah).all(|((_, xl), (_, xh))| self.check_pair(*xl, *xh, depth - 1));
                        self.visiting.remove(&key);
                        self.visiting_gen = self.visiting_gen.wrapping_add(1);
                        ok
                    }
                    _ => false,
                }
            };
            if self.cycle_hits == hits_before {
                let entry = self.pair_memo.entry(key).or_insert((u8::MAX, 0));
                if ok {
                    entry.0 = entry.0.min(depth);
                } else if self.visiting.is_empty() {
                    entry.1 = entry.1.max(depth);
                }
            }
            if !ok && !self.visiting.is_empty() {
                let slot = self.pair_scoped.entry(key).or_insert((self.visiting_gen, 0));
                if slot.0 != self.visiting_gen {
                    *slot = (self.visiting_gen, depth);
                } else {
                    slot.1 = slot.1.max(depth);
                }
            }
            ok
        }
    }

    let mut checker = SplitCheck {
        m,
        owner: &owner_cell,
        visiting: FxSet::default(),
        visiting_gen: 0,
        cycle_hits: 0,
        u64_memo: FxMap::default(),
        pair_memo: FxMap::default(),
        u64_scoped: FxMap::default(),
        pair_scoped: FxMap::default(),
    };
    let valid: Vec<(ValueId, ValueId, Option<bool>)> = targets
        .into_iter()
        .filter(|&(_, u, _)| checker.check_u64(u, 20))
        .collect();
    if valid.is_empty() {
        return Dirty::NONE;
    }
    let owner = owner_cell.into_inner().unwrap_or_else(|| value_blocks(m));
    let mut blocked_by_escape = false;
    let valid = if valid.iter().any(|&(_, _, cmp)| cmp.is_some()) {
        let users = state.get_users(m);
        let mut kept: FxSet<ValueId> = valid.iter().map(|&(id, _, _)| id).collect();
        let escapes = |u: ValueId, kept: &FxSet<ValueId>| -> bool {
            let mut work = vec![u];
            let mut seen = FxSet::default();
            while let Some(x) = work.pop() {
                if !seen.insert(x) {
                    continue;
                }
                if users.control[x.index()] {
                    return true;
                }
                for &r in users.of_value(x) {
                    if kept.contains(&r) {
                        continue;
                    }
                    let rv = &m.values[r.index()];
                    let carrier = rv.guard.is_none()
                        && match &rv.op {
                            Op::Bitcast(_)
                            | Op::Extract { index: 0 | 1, .. }
                            | Op::Phi(_)
                            | Op::Int(IntOp::And | IntOp::Or | IntOp::Xor | IntOp::AndN2 | IntOp::Not, _) => true,
                            Op::Compose(parts) => parts.len() == 2,
                            Op::Select { condition, .. } => *condition != x,
                            _ => false,
                        };
                    if !carrier {
                        return true;
                    }
                    work.push(r);
                }
            }
            false
        };
        loop {
            let mut dropped = false;
            for &(id, u, cmp) in &valid {
                if cmp.is_some() && kept.contains(&id) && escapes(u, &kept) {
                    kept.remove(&id);
                    dropped = true;
                    blocked_by_escape = true;
                }
            }
            if !dropped {
                break;
            }
        }
        valid.into_iter().filter(|&(id, _, _)| kept.contains(&id)).collect()
    } else {
        valid
    };
    state.reconstruct_blocked_by_escape = blocked_by_escape;
    if valid.is_empty() {
        return Dirty::NONE;
    }
    struct Builder {
        u64_map: FxMap<ValueId, ValueId>,
        pair_map: FxMap<(ValueId, ValueId), ValueId>,
        before: FxMap<ValueId, Vec<ValueId>>,
        phis: FxMap<usize, Vec<ValueId>>,
        consts: Consts,
    }
    impl Builder {
        fn build_u64(&mut self, m: &mut Module, owner: &[usize], u: ValueId) -> ValueId {
            if let Some(&res) = self.u64_map.get(&u) {
                return res;
            }
            let offset = m.values[u.index()].offset;
            let op = m.values[u.index()].op.clone();
            let res = match op {
                Op::Mask(MaskOp::ToBits, a) => a.as_slice()[0],
                Op::Bits(k) => self.consts.get(m, Ty::Mask, k),
                Op::Bitcast(c) => {
                    let Op::Compose(parts) = m.values[c.index()].op.clone() else { unreachable!() };
                    self.build_pair(m, owner, parts[0], parts[1])
                }
                Op::Int(iop, a) => {
                    let mop = match iop {
                        IntOp::And => MaskOp::And,
                        IntOp::Or => MaskOp::Or,
                        IntOp::Xor => MaskOp::Xor,
                        IntOp::AndN2 => MaskOp::AndN2,
                        IntOp::Not => MaskOp::Not,
                        _ => unreachable!(),
                    };
                    let mapped: Vec<ValueId> = a.as_slice().iter().map(|&x| self.build_u64(m, owner, x)).collect();
                    let id = super::super::push(m, offset, Ty::Mask, Op::Mask(mop, Args::new(&mapped)));
                    self.before.entry(u).or_default().push(id);
                    id
                }
                Op::Select { condition, yes, no } => {
                    let y = self.build_u64(m, owner, yes);
                    let n = self.build_u64(m, owner, no);
                    let id = super::super::push(m, offset, Ty::Mask, Op::Select { condition, yes: y, no: n });
                    self.before.entry(u).or_default().push(id);
                    id
                }
                _ => unreachable!(),
            };
            self.u64_map.insert(u, res);
            res
        }

        fn build_pair(&mut self, m: &mut Module, owner: &[usize], lo: ValueId, hi: ValueId) -> ValueId {
            if let Some(&res) = self.pair_map.get(&(lo, hi)) {
                return res;
            }
            let (ol, oh) = (m.values[lo.index()].op.clone(), m.values[hi.index()].op.clone());
            match (ol, oh) {
                (Op::Mask(MaskOp::Half { high: false }, al), Op::Mask(MaskOp::Half { high: true }, _)) => {
                    let res = al.as_slice()[0];
                    self.pair_map.insert((lo, hi), res);
                    res
                }
                (Op::Bits(a), Op::Bits(b)) => {
                    let res = self.consts.get(m, Ty::Mask, ((b & u64::from(u32::MAX)) << 32) | (a & u64::from(u32::MAX)));
                    self.pair_map.insert((lo, hi), res);
                    res
                }
                (Op::Extract { value: el, index: 0 }, Op::Extract { index: 1, .. }) => {
                    let Op::Bitcast(u) = m.values[el.index()].op else { unreachable!() };
                    let res = self.build_u64(m, owner, u);
                    self.pair_map.insert((lo, hi), res);
                    res
                }
                (Op::Phi(al), Op::Phi(ah)) => {
                    let bb = owner[lo.index()];
                    let offset = m.values[lo.index()].offset;
                    let phi_id = super::super::push(m, offset, Ty::Mask, Op::Phi(Vec::new()));
                    self.pair_map.insert((lo, hi), phi_id);
                    self.phis.entry(bb).or_default().push(phi_id);
                    let arms: Vec<(EdgeId, ValueId)> = al
                        .iter()
                        .zip(&ah)
                        .map(|(&(e, xl), &(_, xh))| (e, self.build_pair(m, owner, xl, xh)))
                        .collect();
                    m.values[phi_id.index()].op = Op::Phi(arms);
                    phi_id
                }
                _ => unreachable!(),
            }
        }
    }
    let start_len = m.values.len();
    let mut b = Builder {
        u64_map: FxMap::default(),
        pair_map: FxMap::default(),
        before: FxMap::default(),
        phis: FxMap::default(),
        consts: Consts::of(m),
    };
    let mut forwards: Vec<(ValueId, ValueId)> = Vec::new();
    let mut changed = false;
    for (id, u, cmp_nonzero) in valid {
        let mask = b.build_u64(m, &owner, u);
        match cmp_nonzero {
            None => {
                forwards.push((id, mask));
            }
            Some(true) => {
                m.values[id.index()].op = Op::Mask(MaskOp::Any, Args::new(&[mask]));
                changed = true;
            }
            Some(false) => {
                let offset = m.values[id.index()].offset;
                let any = super::super::push(m, offset, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[mask])));
                b.before.entry(id).or_default().push(any);
                let (f, t) = (b.consts.get(m, Ty::BOOL, 0), b.consts.get(m, Ty::BOOL, 1));
                m.values[id.index()].op = Op::Select { condition: any, yes: f, no: t };
                changed = true;
            }
        }
    }
    for (bb, new_phis) in b.phis {
        let at = m.blocks[bb]
            .instructions
            .iter()
            .position(|v| !matches!(m.values[v.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)))
            .unwrap_or(m.blocks[bb].instructions.len());
        m.blocks[bb].instructions.splice(at..at, new_phis);
    }
    b.consts.place(m);
    splice_before(m, &b.before);
    let mut fwd = Forward::new(m.values.len());
    for (id, mask) in forwards {
        fwd.set(id, mask);
    }
    let applied = fwd.apply_tracked(m);
    if changed || !applied.is_empty() {
        applied.union(Dirty::MASKS).union(Dirty::SELECTS).union(Dirty::PURE)
    } else {
        if m.values.len() != start_len {
            state.recycle_users();
        }
        Dirty::NONE
    }
}

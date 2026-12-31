use super::*;

impl<'a> NonemptyProof<'a> {
    #[cfg(test)]
    pub(super) fn new(m: &'a Module, dom: &'a Dominance, cyclic: &'a [bool], loops: &'a Loops) -> Self {
        Self::from_cache(m, dom, cyclic, loops, NonemptyCache::default())
    }

    pub(super) fn from_cache(m: &'a Module, dom: &'a Dominance, cyclic: &'a [bool], loops: &'a Loops, mut cache: NonemptyCache) -> Self {
        let cfg_blocks = loops.cfg_of(m).0.clone();
        let block = if cfg_blocks.len() == m.values.len() { cfg_blocks } else { Rc::new(value_blocks(m)) };
        cache.prepare(m, &block);
        let empty_facts = cache.empty_facts.take().unwrap_or_else(|| Rc::from([]));
        Self {
            m,
            dom,
            cyclic,
            loops,
            preds: cache.preds,
            block,
            empty_facts,
            entry_cache: cache.entry_cache,
            root_nodes: cache.root_nodes,
            steps: NE_PATH_STEPS,
            starved: 0,
            path_reads: std::cell::Cell::new(0),
            trie: cache.trie,
            withins: cache.withins,
            fixed: cache.fixed,
            fixed_dirty: cache.fixed_dirty,
            path: cache.path,
            nonempty_cache: cache.nonempty,
            execs_scratch: cache.execs_scratch,
            exec_seen: cache.exec_seen,
            exec_mark: cache.exec_mark,
            uni_scratch: cache.uni_scratch,
            uniform_memo: cache.uniform_memo,
            skip_any: cache.skip_any,
            skip_any_kind: cache.skip_any_kind,
            skip_any_mark: cache.skip_any_mark,
            has_skip_ne: cache.has_skip_ne,
            any_clean: cache.any_clean,
            facts_view: cache.facts_view,
        }
    }

    pub(super) fn into_cache(self) -> NonemptyCache {
        NonemptyCache {
            preds: self.preds,
            empty_facts: Some(self.empty_facts),
            entry_cache: self.entry_cache,
            root_nodes: self.root_nodes,
            trie: self.trie,
            withins: self.withins,
            fixed: self.fixed,
            fixed_dirty: self.fixed_dirty,
            path: self.path,
            nonempty: self.nonempty_cache,
            execs_scratch: self.execs_scratch,
            exec_seen: self.exec_seen,
            exec_mark: self.exec_mark,
            uni_scratch: self.uni_scratch,
            uniform_memo: self.uniform_memo,
            skip_any: self.skip_any,
            skip_any_kind: self.skip_any_kind,
            skip_any_mark: self.skip_any_mark,
            has_skip_ne: self.has_skip_ne,
            any_clean: self.any_clean,
            facts_view: self.facts_view,
            preds_valid: true,
            valid: true,
        }
    }

    #[inline]
    fn next_exec_mark(&mut self, n: usize) -> u32 {
        if self.exec_seen.len() < n {
            self.exec_seen.resize(n, 0);
        }
        self.exec_mark = self.exec_mark.wrapping_add(1);
        if self.exec_mark == 0 {
            self.exec_seen.fill(0);
            self.exec_mark = 1;
        }
        self.exec_mark
    }

    pub(super) fn wave_nonempty_cached(&mut self, s: ValueId, b: usize) -> bool {
        if let Some(&ok) = self.nonempty_cache.get(&(s, b)) {
            return ok;
        }
        let ok = self.wave_nonempty(s, b);
        self.nonempty_cache.insert((s, b), ok);
        ok
    }

    pub(super) fn entered_on_any(&self, s: ValueId, d: usize) -> bool {
        let &[e] = self.preds[d].as_slice() else {
            return false;
        };
        let Terminator::If { condition, yes, no } = &self.m.blocks[e.from.0].terminator else {
            return false;
        };
        yes.to.0 == d
            && no.to.0 != d
            && matches!(self.m.values.get(condition.index()).map(|v| &v.op), Some(Op::Mask(MaskOp::Any, a)) if a.as_slice() == [s])
    }

    pub(super) fn never_empty(&self, s: ValueId, b: usize) -> bool {
        if b >= self.m.blocks.len() {
            return false;
        }
        match self.m.values.get(s.index()).map(|v| &v.op) {
            Some(Op::EntryExec) => return !compute(self.m.stage),
            Some(Op::Mask(MaskOp::Wqm, a)) if let &[x] = a.as_slice() => return self.never_empty(x, b),
            _ => {}
        }
        std::iter::successors(Some(b), |&d| self.dom.idom(d))
            .any(|d| self.m.blocks[d].exec.0 == s || self.entered_on_any(s, d))
    }

    pub(super) fn wave_nonempty(&mut self, s: ValueId, b: usize) -> bool {
        if b < self.m.blocks.len() && ne_launch_set(self.m, s) {
            return true;
        }
        if self.never_empty(s, b) {
            return true;
        }
        if b >= self.m.blocks.len() || !lane_set(self.m, s) {
            return false;
        }
        self.steps = NE_PATH_STEPS;
        let mut path = std::mem::take(&mut self.path);
        path.sized(self.m.blocks.len(), self.m.values.len());
        self.push_entry_facts(b, &mut path);
        let mut execs = std::mem::take(&mut self.execs_scratch);
        execs.clear();
        let n_vals = self.m.values.len();
        let mark = self.next_exec_mark(n_vals);
        let mut cur = Some(b);
        while let Some(d) = cur {
            let g = self.m.blocks[d].exec.0;
            let gi = g.index();
            if gi < n_vals {
                if self.exec_seen[gi] != mark {
                    self.exec_seen[gi] = mark;
                    execs.push(g);
                }
            } else {
                execs.push(g);
            }
            cur = self.dom.idom(d);
        }
        // `feasible` unwinds every binding and fact it adds, so `nonempty` starts from the same path.
        let ok = self.feasible(&mut path, NE_FEASIBLE_DEPTH) && self.nonempty(s, &mut path, &execs, NE_FEASIBLE_DEPTH);
        self.execs_scratch = execs;
        path.unwind((0, 0));
        path.nodes.clear();
        self.path = path;
        ok
    }

    #[inline(always)]
    pub(super) fn spend(&mut self) -> bool {
        let left = self.steps;
        self.steps = left.saturating_sub(1);
        if left == 0 {
            self.starved += 1;
        }
        left > 0
    }

    #[inline(always)]
    pub(super) fn op(&self, x: ValueId) -> Option<&'a Op> {
        self.m.values.get(x.index()).map(|v| &v.op)
    }

    /// Binds `b` to `e` with `e`'s edge facts; returns `None` (already unwound) when the path's facts clash.
    pub(super) fn enter(&mut self, path: &mut NePath, b: usize, e: EdgeId) -> Option<(usize, usize)> {
        let node = self.child(path.node(), b, e);
        if self.trie[node as usize].refuted {
            return None;
        }
        let mark = path.mark();
        let p = e.from.0;
        if !self.cyclic.get(p).copied().unwrap_or(true) {
            self.push_outcome(e, path);
            if path.clashes == 0 {
                self.ensure_entry_facts(p);
                let facts = self.entry_cache[p].as_ref().expect("populated").0.clone();
                for &f in facts.iter() {
                    self.push_known(path, f);
                    if path.clashes > 0 {
                        break;
                    }
                }
            }
        }
        if path.clashes == 0 {
            path.env[b] = Some(e);
            path.bound.push(b);
            path.nodes.push(node);
            for i in 0..path.dynamic.len() {
                let root = path.dynamic[i];
                if root.waits == b || root.waits == NE_SPENT {
                    path.move_root(i, self.follow(root, path));
                }
            }
        }
        if path.clashes > 0 {
            path.unwind(mark);
            self.trie[node as usize].refuted = true;
            return None;
        }
        Some(mark)
    }

    /// `run` on the path extended by `b` bound to `e`, or `replay` of the extended path's node; `None` when that path is infeasible.
    fn on_arm(
        &mut self,
        path: &mut NePath,
        (b, e): (usize, EdgeId),
        replay: impl FnOnce(&mut Self, u32) -> Option<bool>,
        run: impl FnOnce(&mut Self, &mut NePath) -> bool,
    ) -> Option<bool> {
        let node = self.child(path.node(), b, e);
        let feasible = self.replay(node, NE_FEASIBLE_DEPTH);
        if feasible == Some(false) {
            return None;
        }
        if feasible.is_some()
            && let Some(ok) = replay(self, node)
        {
            return Some(ok);
        }
        let mark = self.enter(path, b, e)?;
        let ok = (feasible.is_some() || self.feasible(path, NE_FEASIBLE_DEPTH)).then(|| run(self, path));
        path.unwind(mark);
        ok
    }

    pub(super) fn ensure_entry_facts(&mut self, d: usize) {
        if self.entry_cache[d].is_some() {
            return;
        }
        let mut chain = Vec::new();
        let mut cur = Some(d);
        let mut base: (Rc<[NeFact]>, u32) = (self.empty_facts.clone(), 0);
        while let Some(b) = cur {
            if let Some(hit) = &self.entry_cache[b] {
                base = hit.clone();
                break;
            }
            chain.push(b);
            cur = self.dom.idom(b);
        }
        for b in chain.into_iter().rev() {
            let own = match self.preds[b].as_slice() {
                &[e] if !self.cyclic[e.from.0] => match &self.m.blocks[e.from.0].terminator {
                    Terminator::If { condition, yes, no } if yes.to != no.to => Some((*condition, e.successor == 0)),
                    _ => None,
                },
                _ => None,
            };
            let next: (Rc<[NeFact]>, u32) = match own {
                None => base.clone(),
                Some((cond, taken)) if base.0.first().is_some_and(|f| f.cond == cond && f.taken == taken) => base.clone(),
                Some((cond, taken)) => {
                    let root = self.fixed_root(cond, taken);
                    let refuted = root.is_some_and(|(r, t)| self.refutes(r, t));
                    let fact = NeFact { cond, taken, root, refuted };
                    let mut v = Vec::with_capacity(base.0.len() + 1);
                    v.push(fact);
                    for &old in base.0.iter() {
                        if old.cond != cond || old.taken != taken {
                            v.push(old);
                        }
                    }
                    let rc: Rc<[NeFact]> = Rc::from(v);
                    let trie = &mut self.trie;
                    let node = *self.root_nodes.entry(rc.clone()).or_insert_with(|| {
                        let id = trie.len() as u32;
                        trie.push(NeNode::default());
                        id
                    });
                    (rc, node)
                }
            };
            self.entry_cache[b] = Some(next.clone());
            base = next;
        }
    }

    /// Roots `path` at block `d`'s entry facts.
    pub(super) fn push_entry_facts(&mut self, d: usize, path: &mut NePath) {
        self.ensure_entry_facts(d);
        let (facts, root_node) = self.entry_cache[d].clone().expect("populated");
        path.nodes.push(root_node);
        for &f in facts.iter() {
            self.push_known(path, f);
        }
    }

    fn push_known(&self, path: &mut NePath, f: NeFact) {
        let fact = (f.cond, f.taken);
        if path.holds(fact) {
            return;
        }
        match f.root {
            Some(root) => path.push_fixed(fact, root, f.refuted),
            None => {
                let start = NeRoot { value: f.cond, taken: f.taken, refuted: false, peels: 0, waits: NE_SPENT };
                path.push_dynamic(fact, self.follow(start, path));
            }
        }
    }

    pub(super) fn push_fact(&mut self, out: &mut NePath, (cond, taken): (ValueId, bool)) {
        if out.holds((cond, taken)) {
            return;
        }
        let root = self.fixed_root(cond, taken);
        let refuted = root.is_some_and(|(r, t)| self.refutes(r, t));
        self.push_known(out, NeFact { cond, taken, root, refuted });
    }

    fn refutes(&self, r: ValueId, t: bool) -> bool {
        bits_of(self.m, r).is_some_and(|k| (k != 0) != t)
    }

    pub(super) fn push_outcome(&mut self, e: EdgeId, out: &mut NePath) {
        if let Terminator::If { condition, yes, no } = &self.m.blocks[e.from.0].terminator
            && yes.to != no.to
        {
            self.push_fact(out, (*condition, e.successor == 0));
        }
    }

    /// A phi some path could bind: placed in an acyclic block.
    #[inline]
    pub(super) fn bindable(&self, x: ValueId) -> Option<(usize, &'a [(EdgeId, ValueId)])> {
        let Some(Op::Phi(arms)) = self.op(x) else { return None };
        let b = *self.block.get(x.index())?;
        (b != usize::MAX && !self.cyclic[b]).then_some((b, arms.as_slice()))
    }

    #[inline]
    pub(super) fn unbound(&self, x: ValueId, env: &NePath) -> Option<(usize, &'a [(EdgeId, ValueId)])> {
        let hit = self.bindable(x);
        if hit.is_some() {
            self.path_reads.set(self.path_reads.get() + 1);
        }
        hit.filter(|&(b, _)| env.get(b).is_none())
    }

    pub(super) fn resolve(&self, mut x: ValueId, env: &NePath) -> ValueId {
        for _ in 0..=env.len() {
            let Some(Op::Phi(arms)) = self.op(x) else { break };
            let b = self.block.get(x.index()).copied().unwrap_or(usize::MAX);
            let Some(e) = env.get(b) else { break };
            let Some(&(_, y)) = arms.iter().find(|&&(edge, _)| edge == e) else { break };
            x = y;
        }
        x
    }

    /// `root` resolved and peeled on under a longer `env`, which only binds more phis and adds peel rounds: the root a fresh start gives.
    fn follow(&self, root: NeRoot, env: &NePath) -> NeRoot {
        let NeRoot { value: mut x, taken: mut t, mut peels, .. } = root;
        let waits = loop {
            if peels == env.len() + NE_PEEL_ROUNDS {
                break NE_SPENT;
            }
            x = self.resolve(x, env);
            match ne_peel_fact(self.m, x, t) {
                Some(next) => (x, t) = next,
                None => break self.bindable(x).filter(|&(b, _)| env.get(b).is_none()).map_or(NE_STOPPED, |(b, _)| b),
            }
            peels += 1;
        };
        NeRoot { value: x, taken: t, refuted: self.refutes(x, t), peels, waits }
    }

    /// The first fact root of `path` that is a phi it could still bind.
    fn first_unbound(&self, path: &NePath) -> Option<(usize, &'a [(EdgeId, ValueId)])> {
        path.dynamic.iter().filter(|d| d.waits != NE_STOPPED).find_map(|d| self.unbound(d.value, path))
    }

    /// The root of `c == taken` under every env when its empty-env peel stops within `NE_PEEL_ROUNDS` without meeting
    /// a bindable phi: an env only moves bound phis, and a longer env only adds rounds past the stop.
    pub(super) fn fixed_root(&mut self, c: ValueId, taken: bool) -> Option<(ValueId, bool)> {
        let at = 2 * c.index() + usize::from(taken);
        let known = self.fixed.get(at).copied().unwrap_or(NE_DYNAMIC);
        match known {
            NE_UNKNOWN => {}
            NE_DYNAMIC => return None,
            k => return Some((ValueId(((k - NE_FIXED) >> 1) as u32), (k - NE_FIXED) & 1 != 0)),
        }
        let (mut x, mut t) = (c, taken);
        let mut root = None;
        for _ in 0..NE_PEEL_ROUNDS {
            if self.bindable(x).is_some() {
                break;
            }
            match ne_peel_fact(self.m, x, t) {
                Some(next) => (x, t) = next,
                None => {
                    root = Some((x, t));
                    break;
                }
            }
        }
        if at < self.fixed.len() {
            self.fixed[at] = root.map_or(NE_DYNAMIC, |(r, t)| NE_FIXED + ((u64::from(r.0) << 1) | u64::from(t)));
            self.fixed_dirty.push(at as u32);
        }
        root
    }

    /// A search reads only its path and spends one step per `spend`, so unstarved answers and starved upper bounds replay directly.
    fn replay(&mut self, node: u32, depth: u32) -> Option<bool> {
        let node = &self.trie[node as usize];
        if node.refuted {
            return Some(false);
        }
        let cache = node.memo(depth)?;
        if let Some((ok, spent)) = cache.done
            && spent <= self.steps
        {
            self.steps -= spent;
            return Some(ok);
        }
        if cache.done.is_some() || cache.max_starved_left.is_some_and(|m| self.steps <= m) {
            self.steps = 0;
            self.starved += 1;
            return Some(true);
        }
        None
    }

    pub(super) fn feasible(&mut self, path: &mut NePath, depth: u32) -> bool {
        let node = path.node();
        if let Some(ok) = self.replay(node, depth) {
            return ok;
        }
        let (left, starved) = (self.steps, self.starved);
        let ok = self.search(path, depth);
        let entry = self.trie[node as usize].memo_mut(depth);
        if self.starved == starved {
            entry.done = Some((ok, left - self.steps));
        } else {
            entry.max_starved_left = Some(entry.max_starved_left.map_or(left, |m| m.max(left)));
        }
        ok
    }

    /// The trie node of binding `b` to `e` under `parent`.
    pub(super) fn child(&mut self, parent: u32, b: usize, e: EdgeId) -> u32 {
        let bind = (b, e.from.0, e.successor);
        let first = self.trie[parent as usize].first_child;
        let mut at = first;
        while at != 0 {
            let node = &self.trie[at as usize];
            if node.bind == bind {
                return at;
            }
            at = node.next;
        }
        let node = self.trie.len() as u32;
        self.trie.push(NeNode { bind, next: first, ..NeNode::default() });
        self.trie[parent as usize].first_child = node;
        node
    }

    /// The facts are consistent when no root is refuted by a constant or taken both ways, which `path` tallies.
    pub(super) fn search(&mut self, path: &mut NePath, depth: u32) -> bool {
        if path.clashes > 0 {
            return false;
        }
        let Some((b, arms)) = self.first_unbound(path) else {
            return true;
        };
        if depth == 0 || !self.spend() {
            return true;
        }
        arms.iter().any(|&(e, _)| {
            let node = self.child(path.node(), b, e);
            if let Some(ok) = self.replay(node, depth - 1) {
                return ok;
            }
            let Some(mark) = self.enter(path, b, e) else {
                return false;
            };
            let ok = self.feasible(path, depth - 1);
            path.unwind(mark);
            ok
        })
    }

    pub(super) fn nonempty(&mut self, s: ValueId, path: &mut NePath, execs: &[ValueId], depth: u32) -> bool {
        let n_vals = self.m.values.len();
        let mark = self.next_exec_mark(n_vals);
        let n_facts = path.facts.len();
        for i in 0..n_facts {
            let (c, taken) = path.facts[i].0;
            if let Some(g) = ne_nonzero_witness(self.m, c, taken)
                && lane_set(self.m, g)
            {
                let gi = g.index();
                if gi < n_vals {
                    if self.exec_seen[gi] == mark {
                        continue;
                    }
                    self.exec_seen[gi] = mark;
                }
                if self.within(g, s, NeView::Wave, path, NE_SUBSET_DEPTH) {
                    return true;
                }
            }
        }
        for &g in execs {
            let gi = g.index();
            if gi < n_vals {
                if self.exec_seen[gi] == mark {
                    continue;
                }
                self.exec_seen[gi] = mark;
            }
            if self.within(g, s, NeView::Wave, path, NE_SUBSET_DEPTH) {
                return true;
            }
        }
        let Some((b, arms)) = self.first_unbound(path) else {
            return false;
        };
        if depth == 0 || !self.spend() {
            return false;
        }
        arms.iter()
            .all(|&(e, _)| self.on_arm(path, (b, e), |_, _| None, |p, path| p.nonempty(s, path, execs, depth - 1)).unwrap_or(true))
    }

    pub(super) fn peel(&self, mut x: ValueId, view: NeView, env: &NePath) -> Option<ValueId> {
        for _ in 0..64 {
            let next = match self.op(x)? {
                Op::Phi(_) => {
                    if self.bindable(x).is_some() {
                        self.path_reads.set(self.path_reads.get() + 1);
                    }
                    match self.resolve(x, env) {
                        y if y == x => return Some(x),
                        y => y,
                    }
                }
                Op::Mask(MaskOp::ToBits | MaskOp::FromBits, a) => *a.as_slice().first()?,
                Op::Bitcast(y) => *y,
                Op::Compose(w) if view != NeView::Wave && w.len() == 2 => w[usize::from(view == NeView::High)],
                Op::Extract { value, index } if view != NeView::Wave => {
                    (u32::from(*index) == u32::from(view == NeView::High)).then_some(*value)?
                }
                Op::Mask(MaskOp::Half { high }, a) if view != NeView::Wave => {
                    (*high == (view == NeView::High)).then_some(*a.as_slice().first()?)?
                }
                _ => return Some(x),
            };
            x = next;
        }
        None
    }

    pub(super) fn bare_word(&self, x: ValueId, view: NeView) -> bool {
        view == NeView::Wave && self.m.guest == Width::W64 && self.m.values[x.index()].ty.bits() == Some(32)
    }

    pub(super) fn konst(&self, x: ValueId, view: NeView) -> Option<u64> {
        let k = bits_of(self.m, x)?;
        match (self.m.values[x.index()].ty.bits(), view) {
            (Some(32), NeView::Wave) => (self.m.guest == Width::W32).then_some(k & u64::from(u32::MAX)),
            (Some(32), _) => Some(k & u64::from(u32::MAX)),
            (_, NeView::Wave) => Some(k & self.full(view)),
            (_, NeView::Low) => Some(k & u64::from(u32::MAX)),
            (_, NeView::High) => Some(k >> 32),
        }
    }

    pub(super) fn full(&self, view: NeView) -> u64 {
        match (view, self.m.guest) {
            (NeView::Wave, Width::W64) => u64::MAX,
            _ => u64::from(u32::MAX),
        }
    }

    /// Replayed like `feasible` for unstarved searches and starved `false` answers (`implies_in` may still return `true` after starvation).
    fn within_replay(&mut self, node: u32, a: ValueId, b: ValueId, view: NeView, depth: u32) -> Option<bool> {
        let left = self.steps;
        if node != 0
            && let Some(&cache) = self.withins.get(&ne_within_key(0, a, b, view, depth))
            && cache.path_independent
            && let Some((ok, spent)) = cache.done
        {
            if spent <= left {
                self.steps = left - spent;
                return Some(ok);
            }
            if !ok {
                self.steps = 0;
                self.starved += 1;
                return Some(false);
            }
        }
        let &cache = self.withins.get(&ne_within_key(node, a, b, view, depth))?;
        if !cache.path_independent {
            self.path_reads.set(self.path_reads.get() + 1);
        }
        if let Some((ok, spent)) = cache.done {
            if spent <= left {
                self.steps = left - spent;
                return Some(ok);
            }
            if !ok {
                self.steps = 0;
                self.starved += 1;
                return Some(false);
            }
        }
        if cache.max_starved_left.is_some_and(|m| left <= m) {
            self.steps = 0;
            self.starved += 1;
            return Some(false);
        }
        None
    }

    pub(super) fn within(&mut self, a: ValueId, b: ValueId, view: NeView, path: &mut NePath, depth: u32) -> bool {
        let node = path.node();
        if let Some(ok) = self.within_replay(node, a, b, view, depth) {
            return ok;
        }
        let key = ne_within_key(node, a, b, view, depth);
        let (left, starved) = (self.steps, self.starved);
        let reads_before = self.path_reads.get();
        let ok = self.within_search(a, b, view, path, depth);
        if self.starved == starved {
            let indep = self.path_reads.get() == reads_before;
            let store_key = if indep && node != 0 { ne_within_key(0, a, b, view, depth) } else { key };
            let entry = self.withins.entry(store_key).or_default();
            entry.done = Some((ok, left - self.steps));
            if indep {
                entry.path_independent = true;
            }
        } else if !ok {
            let slot = &mut self.withins.entry(key).or_default().max_starved_left;
            *slot = Some(slot.map_or(left, |m| m.max(left)));
        }
        ok
    }

    pub(super) fn within_search(&mut self, a: ValueId, b: ValueId, view: NeView, path: &mut NePath, depth: u32) -> bool {
        if depth == 0 || !self.spend() {
            return false;
        }
        let (Some(a), Some(b)) = (self.peel(a, view, path), self.peel(b, view, path)) else {
            return false;
        };
        if self.bare_word(a, view) || self.bare_word(b, view) {
            return false;
        }
        if a == b {
            return true;
        }
        let full = self.full(view);
        match (self.konst(a, view), self.konst(b, view)) {
            (Some(0), _) => return true,
            (_, Some(k)) if k == full => return true,
            (Some(x), Some(y)) => return x & !y == 0,
            _ => {}
        }
        let d = depth - 1;
        let pair = |args: &Args| match *args.as_slice() {
            [p, q] => Some((p, q)),
            _ => None,
        };
        match self.op(b) {
            Some(Op::Mask(MaskOp::And, w) | Op::Int(IntOp::And, w)) if let Some((p, q)) = pair(w) => {
                return self.within(a, p, view, path, d) && self.within(a, q, view, path, d);
            }
            _ => {}
        }
        match self.op(a) {
            Some(Op::Mask(MaskOp::Or, w) | Op::Int(IntOp::Or, w)) if let Some((p, q)) = pair(w) => {
                return self.within(p, b, view, path, d) && self.within(q, b, view, path, d);
            }
            Some(Op::Select { yes, no, .. }) => return self.within(*yes, b, view, path, d) && self.within(*no, b, view, path, d),
            _ => {}
        }
        let composed = |x: ValueId| matches!(self.op(x), Some(Op::Compose(w)) if w.len() == 2);
        if view == NeView::Wave && self.m.guest == Width::W64 && (composed(a) || composed(b)) {
            return [NeView::Low, NeView::High].into_iter().all(|h| self.within(a, b, h, path, d));
        }
        for x in [a, b] {
            if let Some((blk, arms)) = self.unbound(x, path) {
                return arms.iter().all(|&(e, _)| {
                    self.on_arm(path, (blk, e), |p, node| p.within_replay(node, a, b, view, d), |p, path| p.within(a, b, view, path, d))
                        .unwrap_or(true)
                });
            }
        }
        let left = match self.op(a) {
            Some(Op::Mask(MaskOp::And, w) | Op::Int(IntOp::And, w)) => {
                pair(w).is_some_and(|(p, q)| self.within(p, b, view, path, d) || self.within(q, b, view, path, d))
            }
            Some(Op::Mask(MaskOp::AndN2, w) | Op::Int(IntOp::AndN2, w)) => {
                pair(w).is_some_and(|(p, _)| self.within(p, b, view, path, d))
            }
            _ => false,
        };
        if left {
            return true;
        }
        let m = self.m;
        let wqm_of = |x: ValueId| match m.values.get(x.index()).map(|v| &v.op) {
            Some(Op::Mask(MaskOp::Wqm, w)) => w.as_slice().first().copied(),
            _ => ne_wqm_source(m, x),
        };
        let wb = wqm_of(b);
        wb.is_some_and(|y| self.within(a, y, view, path, d))
            || matches!(self.op(b), Some(Op::Mask(MaskOp::Or, w) | Op::Int(IntOp::Or, w)) if pair(w).is_some_and(|(p, q)| self.within(a, p, view, path, d) || self.within(a, q, view, path, d)))
            || wb.and_then(|y| wqm_of(a).map(|x| (x, y))).is_some_and(|(x, y)| self.within(x, y, view, path, d))
            || (view == NeView::Wave
                && [a, b].iter().all(|x| self.m.values[x.index()].ty == Ty::Mask)
                && implies_in(self.m, self.loops, a, b, NE_FALLBACK_DEPTH))
    }
}

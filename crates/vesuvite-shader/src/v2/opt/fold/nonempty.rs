use super::*;

#[derive(Clone, Copy, Default)]
pub(super) struct NeCache {
    pub(super) done: Option<(bool, u32)>,
    pub(super) max_starved_left: Option<u32>,
    pub(super) path_independent: bool,
}

pub(super) const SKIP_NONE: u8 = 0;
pub(super) const SKIP_IMMUNE: u8 = 1;
pub(super) const SKIP_NE: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct NeFact {
    pub(super) cond: ValueId,
    pub(super) taken: bool,
    pub(super) root: Option<(ValueId, bool)>,
    pub(super) refuted: bool,
}

#[inline(always)]
pub(super) fn ne_within_key(node: u32, a: ValueId, b: ValueId, view: NeView, depth: u32) -> (u64, u64) {
    (pack_pair(a, b), (u64::from(node) << 16) | (u64::from(view as u8) << 8) | u64::from(depth & 0xFF))
}

/// Persistent `NonemptyProof` buffers and caches reused across `fold_predicated_mask_any_in` calls while masks/branches stay clean.
#[derive(Default)]
pub(super) struct NonemptyCache {
    pub(super) preds: Vec<Vec<EdgeId>>,
    pub(super) empty_facts: Option<Rc<[NeFact]>>,
    pub(super) entry_cache: Vec<Option<(Rc<[NeFact]>, u32)>>,
    pub(super) root_nodes: FxMap<Rc<[NeFact]>, u32>,
    pub(super) trie: Vec<NeNode>,
    pub(super) withins: FxMap<(u64, u64), NeCache>,
    pub(super) fixed: Vec<u64>,
    pub(super) fixed_dirty: Vec<u32>,
    pub(super) path: NePath,
    pub(super) nonempty: FxMap<(ValueId, usize), bool>,
    pub(super) execs_scratch: Vec<ValueId>,
    pub(super) exec_seen: Vec<u32>,
    pub(super) exec_mark: u32,
    pub(super) uni_scratch: StrictUniformScratch,
    pub(super) uniform_memo: FxMap<(u64, u8), (Option<UniformBool>, bool)>,
    pub(super) skip_any: Vec<u32>,
    pub(super) skip_any_kind: Vec<u8>,
    pub(super) skip_any_mark: u32,
    pub(super) has_skip_ne: bool,
    pub(super) any_clean: bool,
    pub(super) preds_valid: bool,
    pub(super) valid: bool,
    /// What the kept `trie` and entry facts were proved from.
    pub(super) facts_view: FactsView,
}

/// All that `feasible` reads of a module, as `words` over values numbered in visit order: every edge, and each branch condition's select / not / phi tree.
#[derive(Default, Clone)]
pub(super) struct FactsView {
    words: Vec<u64>,
    /// The value behind each number.
    order: Vec<ValueId>,
}

impl FactsView {
    fn of(m: &Module, block: &[usize]) -> Self {
        let (mut words, mut order) = (Vec::with_capacity(8 * m.blocks.len()), Vec::new());
        let mut numbers = vec![0u32; m.values.len()];
        let mut number = |x: ValueId, order: &mut Vec<ValueId>| {
            let slot = &mut numbers[x.index()];
            if *slot == 0 {
                order.push(x);
                *slot = order.len() as u32;
            }
            u64::from(*slot)
        };
        for blk in &m.blocks {
            words.push(match blk.terminator {
                Terminator::If { condition, .. } => number(condition, &mut order),
                _ => 0,
            });
            let at = words.len();
            words.push(0);
            words.extend(blk.terminator.edges().map(|e| e.to.0 as u64));
            words[at] = (words.len() - at) as u64;
        }
        let mut next = 0;
        while let Some(&x) = order.get(next) {
            next += 1;
            if let Op::Phi(arms) = &m.values[x.index()].op {
                words.extend([1, block[x.index()] as u64, arms.len() as u64]);
                for &(e, a) in arms {
                    words.extend([e.from.0 as u64, e.successor as u64, number(a, &mut order)]);
                }
            } else if let Some((y, taken)) = ne_peel_fact(m, x, true) {
                words.extend([2, u64::from(taken), number(y, &mut order)]);
            } else {
                words.extend(bits_of(m, x).map_or([3, 0], |k| [4, k]));
            }
        }
        Self { words, order }
    }
}

impl NonemptyCache {
    pub(super) fn invalidate(&mut self) {
        self.valid = false;
        self.any_clean = false;
        self.has_skip_ne = false;
        self.bump_skip_any();
    }

    pub(super) fn invalidate_cfg(&mut self) {
        self.preds_valid = false;
        self.valid = false;
        self.any_clean = false;
        self.has_skip_ne = false;
        self.bump_skip_any();
    }

    pub(super) fn remap_on_compact(&mut self, remap: &[u32], new_len: usize) {
        self.valid = false;
        if self.has_skip_ne {
            self.any_clean = false;
            self.has_skip_ne = false;
        }
        if self.skip_any_mark != 0 && !self.skip_any.is_empty() {
            let mark = self.skip_any_mark;
            let mut next = vec![0u32; new_len];
            let mut next_kind = vec![SKIP_NONE; new_len];
            for (old, &st) in self.skip_any.iter().enumerate() {
                if st == mark
                    && self.skip_any_kind.get(old).copied() == Some(SKIP_IMMUNE)
                    && let Some(&new_id) = remap.get(old)
                    && new_id != u32::MAX
                    && (new_id as usize) < new_len
                {
                    next[new_id as usize] = mark;
                    next_kind[new_id as usize] = SKIP_IMMUNE;
                }
            }
            self.skip_any = next;
            self.skip_any_kind = next_kind;
        }
    }

    pub(super) fn bump_skip_any(&mut self) {
        if self.skip_any_mark != 0 {
            self.skip_any_mark = self.skip_any_mark.wrapping_add(1);
            if self.skip_any_mark == 0 {
                self.skip_any.fill(0);
                self.skip_any_mark = 1;
            }
        }
    }

    pub(super) fn begin_skip_any(&mut self, n: usize) -> u32 {
        if self.skip_any_mark == 0 {
            self.skip_any_mark = 1;
        }
        if self.skip_any.len() < n {
            self.skip_any.resize(n, 0);
        }
        if self.skip_any_kind.len() < n {
            self.skip_any_kind.resize(n, SKIP_NONE);
        }
        self.skip_any_mark
    }

    /// Renames the kept entry facts from the values of `facts_view` to those of the same view in `order`.
    fn rename_facts(&mut self, order: &[ValueId]) {
        if self.facts_view.order == order {
            return;
        }
        let names: FxMap<ValueId, ValueId> = self.facts_view.order.iter().copied().zip(order.iter().copied()).collect();
        let mut renamed: FxMap<u32, Rc<[NeFact]>> = FxMap::default();
        self.root_nodes = std::mem::take(&mut self.root_nodes)
            .into_iter()
            .map(|(facts, node)| {
                let facts: Rc<[NeFact]> = facts
                    .iter()
                    .map(|f| NeFact { cond: names[&f.cond], root: f.root.map(|(r, t)| (names[&r], t)), ..*f })
                    .collect();
                renamed.insert(node, facts.clone());
                (facts, node)
            })
            .collect();
        for (facts, node) in self.entry_cache.iter_mut().flatten() {
            *facts = renamed[node].clone();
        }
    }

    pub(super) fn prepare(&mut self, m: &Module, block: &[usize]) {
        let mut same_facts = !self.valid && self.preds_valid;
        if !self.preds_valid || self.preds.len() != m.blocks.len() {
            self.preds.clear();
            self.preds.resize_with(m.blocks.len(), Vec::new);
            for (b, blk) in m.blocks.iter().enumerate() {
                for (successor, e) in blk.terminator.edges().enumerate() {
                    self.preds[e.to.0].push(EdgeId { from: BlockId(b), successor });
                }
            }
            self.preds_valid = true;
            self.valid = false;
            same_facts = false;
        }
        let empty = self.empty_facts.get_or_insert_with(|| Rc::from([])).clone();
        let n_vals = m.values.len();
        if !self.valid {
            let view = FactsView::of(m, block);
            if same_facts && view.words == self.facts_view.words {
                self.rename_facts(&view.order);
            } else {
                self.entry_cache.clear();
                self.entry_cache.resize(m.blocks.len(), None);
                self.root_nodes.clear();
                self.root_nodes.insert(empty, 0);
                self.trie.clear();
                self.trie.push(NeNode::default());
            }
            self.facts_view = view;
            self.withins.clear();
            for idx in self.fixed_dirty.drain(..) {
                if let Some(slot) = self.fixed.get_mut(idx as usize) {
                    *slot = NE_UNKNOWN;
                }
            }
            if self.fixed.len() < 2 * n_vals {
                self.fixed.resize(2 * n_vals, NE_UNKNOWN);
            }
            self.nonempty.clear();
            self.valid = true;
        } else if 2 * n_vals > self.fixed.len() {
            self.fixed.resize(2 * n_vals, NE_UNKNOWN);
        }
    }
}

/// Cached equivalent of `wave::dependence::wave_nonempty` sharing one `Dominance`, `preds`, `cyclic`, `block` and `Loops` across all queries of a pass.
pub(super) struct NonemptyProof<'a> {
    pub(super) m: &'a Module,
    pub(super) dom: &'a Dominance,
    pub(super) cyclic: &'a [bool],
    pub(super) loops: &'a Loops,
    pub(super) preds: Vec<Vec<EdgeId>>,
    pub(super) block: Rc<Vec<usize>>,
    pub(super) empty_facts: Rc<[NeFact]>,
    pub(super) entry_cache: Vec<Option<(Rc<[NeFact]>, u32)>>,
    pub(super) root_nodes: FxMap<Rc<[NeFact]>, u32>,
    pub(super) steps: u32,
    /// `spend` calls that found no step left.
    pub(super) starved: u32,
    pub(super) path_reads: std::cell::Cell<u32>,
    /// Path trie: node 0 holds empty entry facts, other root nodes distinct entry-fact slices, children one-binding extensions.
    pub(super) trie: Vec<NeNode>,
    /// `within` search memos (unstarved answers and greatest starved budget returning `false`), by packed path node and arguments.
    pub(super) withins: FxMap<(u64, u64), NeCache>,
    /// Per fact `2 * c + taken`: `NE_UNKNOWN`, `NE_DYNAMIC`, or the env-free root `NE_FIXED + (r << 1 | t)` no binding can change.
    pub(super) fixed: Vec<u64>,
    pub(super) fixed_dirty: Vec<u32>,
    /// `wave_nonempty`'s reusable path, empty between queries.
    pub(super) path: NePath,
    pub(super) nonempty_cache: FxMap<(ValueId, usize), bool>,
    pub(super) execs_scratch: Vec<ValueId>,
    pub(super) exec_seen: Vec<u32>,
    pub(super) exec_mark: u32,
    pub(super) uni_scratch: StrictUniformScratch,
    pub(super) uniform_memo: FxMap<(u64, u8), (Option<UniformBool>, bool)>,
    pub(super) skip_any: Vec<u32>,
    pub(super) skip_any_kind: Vec<u8>,
    pub(super) skip_any_mark: u32,
    pub(super) has_skip_ne: bool,
    pub(super) any_clean: bool,
    pub(super) facts_view: FactsView,
}

pub(super) const NE_UNKNOWN: u64 = 0;
pub(super) const NE_DYNAMIC: u64 = 1;
pub(super) const NE_FIXED: u64 = 2;
/// Select / not peel rounds of a fact on an empty env.
pub(super) const NE_PEEL_ROUNDS: usize = 9;

pub(super) const NE_PATH_STEPS: u32 = 1 << 14;
pub(super) const NE_SUBSET_DEPTH: u32 = 32;
pub(super) const NE_FEASIBLE_DEPTH: u32 = 12;
pub(super) const NE_FALLBACK_DEPTH: u32 = 6;

/// One proof path in the trie, a one-binding extension of its parent, and its `feasible` search memos per depth.
#[derive(Default)]
pub(super) struct NeNode {
    /// The binding extending the parent, and the parent's next child.
    pub(super) bind: (usize, usize, usize),
    pub(super) next: u32,
    pub(super) first_child: u32,
    /// The path's facts clash.
    pub(super) refuted: bool,
    pub(super) searched: Option<(u32, NeCache)>,
    pub(super) searched_more: Vec<(u32, NeCache)>,
}

impl NeNode {
    pub(super) fn memo(&self, depth: u32) -> Option<NeCache> {
        self.searched.iter().chain(&self.searched_more).find(|s| s.0 == depth).map(|s| s.1)
    }

    pub(super) fn memo_mut(&mut self, depth: u32) -> &mut NeCache {
        if self.searched.is_none_or(|s| s.0 == depth) {
            return &mut self.searched.get_or_insert((depth, NeCache::default())).1;
        }
        let at = self.searched_more.iter().position(|s| s.0 == depth).unwrap_or_else(|| {
            self.searched_more.push((depth, NeCache::default()));
            self.searched_more.len() - 1
        });
        &mut self.searched_more[at].1
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum NeView {
    Wave = 0,
    Low = 1,
    High = 2,
}

/// A fact's root under a path: where resolving bound phis and peeling selects and nots stops.
#[derive(Clone, Copy)]
pub(super) struct NeRoot {
    pub(super) value: ValueId,
    pub(super) taken: bool,
    /// A constant refutes it.
    pub(super) refuted: bool,
    /// Selects and nots peeled so far.
    pub(super) peels: usize,
    /// The block whose binding moves the root on: that of its unbound phi, `NE_SPENT` when out of peels, else `NE_STOPPED`.
    pub(super) waits: usize,
}

pub(super) const NE_STOPPED: usize = usize::MAX;
pub(super) const NE_SPENT: usize = usize::MAX - 1;

/// One proof path: the arm edge each bound block was entered by, and the branch facts known on it.
#[derive(Default)]
pub(super) struct NePath {
    /// The edge each bound block was entered by, dense by block.
    pub(super) env: Vec<Option<EdgeId>>,
    /// Bound blocks in bind order, so `len` and unwinding stay O(1) per binding.
    pub(super) bound: Vec<usize>,
    /// Each fact with its env-free root and whether a constant refutes it; `None` for a fact whose root an env may move.
    pub(super) facts: Vec<((ValueId, bool), Option<((ValueId, bool), bool)>)>,
    /// Per value, bit `taken` set while `(value, taken)` is in `facts`.
    pub(super) has: Vec<u8>,
    /// The current roots of the facts without an env-free one, in fact order.
    pub(super) dynamic: Vec<NeRoot>,
    /// Per root a binding moved: the binding's index, the root's index in `dynamic`, and the root before.
    pub(super) moved: Vec<(usize, usize, NeRoot)>,
    /// Per value, how many roots take it with each outcome.
    pub(super) tally: Vec<[u32; 2]>,
    /// Roots refuted by a constant, and values some roots take both ways.
    pub(super) clashes: u32,
    /// The trie node of the query block whose entry facts start `facts`, then of each binding in order: a node fixes
    /// every fact and binding of its path.
    pub(super) nodes: Vec<u32>,
}

impl NePath {
    pub(super) fn sized(&mut self, blocks: usize, values: usize) {
        if self.env.len() < blocks {
            self.env.resize(blocks, None);
        }
        if self.has.len() < values {
            self.has.resize(values, 0);
            self.tally.resize(values, [0; 2]);
        }
    }

    pub(super) fn len(&self) -> usize {
        self.bound.len()
    }

    pub(super) fn get(&self, b: usize) -> Option<EdgeId> {
        self.env.get(b).copied().flatten()
    }

    pub(super) fn node(&self) -> u32 {
        *self.nodes.last().expect("a query roots every path")
    }

    pub(super) fn holds(&self, (c, taken): (ValueId, bool)) -> bool {
        self.has[c.index()] & (1u8 << u8::from(taken)) != 0
    }

    fn take(&mut self, (r, t): (ValueId, bool), refuted: bool) {
        let seen = &mut self.tally[r.index()];
        self.clashes += u32::from(refuted) + u32::from(seen[usize::from(t)] == 0 && seen[usize::from(!t)] > 0);
        seen[usize::from(t)] += 1;
    }

    fn release(&mut self, (r, t): (ValueId, bool), refuted: bool) {
        let seen = &mut self.tally[r.index()];
        seen[usize::from(t)] -= 1;
        self.clashes -= u32::from(refuted) + u32::from(seen[usize::from(t)] == 0 && seen[usize::from(!t)] > 0);
    }

    /// Adds a fact not yet held with its env-free root.
    pub(super) fn push_fixed(&mut self, fact: (ValueId, bool), root: (ValueId, bool), refuted: bool) {
        self.has[fact.0.index()] |= 1u8 << u8::from(fact.1);
        self.facts.push((fact, Some((root, refuted))));
        self.take(root, refuted);
    }

    /// Adds a fact not yet held with its root under this path.
    pub(super) fn push_dynamic(&mut self, fact: (ValueId, bool), root: NeRoot) {
        self.has[fact.0.index()] |= 1u8 << u8::from(fact.1);
        self.facts.push((fact, None));
        self.dynamic.push(root);
        self.take((root.value, root.taken), root.refuted);
    }

    /// Moves `dynamic[i]` on to `root` under the last binding.
    pub(super) fn move_root(&mut self, i: usize, root: NeRoot) {
        let old = std::mem::replace(&mut self.dynamic[i], root);
        self.moved.push((self.bound.len() - 1, i, old));
        self.release((old.value, old.taken), old.refuted);
        self.take((root.value, root.taken), root.refuted);
    }

    pub(super) fn mark(&self) -> (usize, usize) {
        (self.bound.len(), self.facts.len())
    }

    pub(super) fn unwind(&mut self, (n, k): (usize, usize)) {
        while let Some((_, i, old)) = self.moved.pop_if(|m| m.0 >= n) {
            let root = std::mem::replace(&mut self.dynamic[i], old);
            self.release((root.value, root.taken), root.refuted);
            self.take((old.value, old.taken), old.refuted);
        }
        for b in self.bound.drain(n..) {
            self.env[b] = None;
        }
        self.nodes.truncate(n + 1);
        while self.facts.len() > k {
            let ((c, taken), fixed) = self.facts.pop().expect("facts past the mark");
            self.has[c.index()] &= !(1u8 << u8::from(taken));
            let (root, refuted) = fixed.unwrap_or_else(|| {
                let d = self.dynamic.pop().expect("one root per such fact");
                ((d.value, d.taken), d.refuted)
            });
            self.release(root, refuted);
        }
    }
}

pub(super) fn ne_launch_set(m: &Module, s: ValueId) -> bool {
    matches!(m.values.get(s.index()).map(|v| &v.op), Some(Op::EntryExec | Op::Mask(MaskOp::Launch, _)))
}

/// One select / not peel of the branch fact `x == taken`; `None` where the peel stops.
pub(super) fn ne_peel_fact(m: &Module, x: ValueId, taken: bool) -> Option<(ValueId, bool)> {
    let v = m.values.get(x.index())?;
    match &v.op {
        Op::Select { condition, yes, no } => match (bits_of(m, *yes), bits_of(m, *no)) {
            (Some(0), Some(k)) if k != 0 => Some((*condition, !taken)),
            (Some(k), Some(0)) if k != 0 => Some((*condition, taken)),
            _ => None,
        },
        Op::Int(IntOp::Not, a) if v.ty == Ty::BOOL => match a.as_slice() {
            &[y] => Some((y, !taken)),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn ne_nonzero_witness(m: &Module, c: ValueId, taken: bool) -> Option<ValueId> {
    let zero_vs = |a: &Args| match *a.as_slice() {
        [g, z] | [z, g] if bits_of(m, z) == Some(0) => Some(g),
        _ => None,
    };
    match (m.values.get(c.index()).map(|v| &v.op)?, taken) {
        (Op::Mask(MaskOp::Any, a), true) => a.as_slice().first().copied(),
        (Op::Int(IntOp::Cmp { op: CmpOp::Lg | CmpOp::Neq, .. }, a), true)
        | (Op::Int(IntOp::Cmp { op: CmpOp::Eq, .. }, a), false) => zero_vs(a),
        _ => None,
    }
}

pub(super) fn ne_wqm_source(m: &Module, x: ValueId) -> Option<ValueId> {
    let op = |x: ValueId| m.values.get(x.index()).map(|v| &v.op);
    let with = |a: &Args, k: u64| match *a.as_slice() {
        [y, c] | [c, y] if bits_of(m, c) == Some(k) => Some(y),
        _ => None,
    };
    let or_shift = |x: ValueId, k: u64| match op(x) {
        Some(Op::Int(IntOp::Or, a)) => match *a.as_slice() {
            [y, s] | [s, y]
                if matches!(op(s), Some(Op::Int(IntOp::Lshr, b)) if b.as_slice().first() == Some(&y) && b.as_slice().get(1).and_then(|&c| bits_of(m, c)) == Some(k)) =>
            {
                Some(y)
            }
            _ => None,
        },
        _ => None,
    };
    let quads = match m.values.get(x.index())?.ty.bits()? {
        64 => 0x1111_1111_1111_1111,
        32 => 0x1111_1111,
        _ => return None,
    };
    let Some(Op::Int(IntOp::Mul, a)) = op(x) else { return None };
    let Some(Op::Int(IntOp::And, a)) = op(with(a, 15)?) else { return None };
    or_shift(or_shift(with(a, quads)?, 2)?, 1)
}

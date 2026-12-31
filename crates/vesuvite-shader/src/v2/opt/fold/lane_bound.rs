use super::*;

/// Steps one outermost `LaneBound` proof takes before it fails closed.
pub(super) const BOUND_STEPS: u32 = 4096;
/// `And` levels searched for a lane mask's ballot conjuncts.
pub(super) const AND_TREE_DEPTH: u32 = 4;

pub(super) type BoundKey = (ValueId, Option<ValueId>, u32);

/// Coinductive unsigned 32-bit lane bounds on one unchanged module snapshot.
pub(super) struct LaneBound<'a> {
    pub(super) m: &'a Module,
    pub(super) loops: &'a Loops,
    pub(super) blocks: &'a [usize],
    pub(super) steps: u32,
    pub(super) active: u32,
    /// Assumed `(phi, lanes, u)` hypotheses, and per stack height the results proved under exactly that prefix.
    pub(super) stack: Vec<BoundKey>,
    pub(super) memo: Vec<FxMap<BoundKey, bool>>,
    /// Hypothesis-free results per `(v, lanes)`: the least bound proved and the greatest refused.
    pub(super) top: FxMap<(ValueId, Option<ValueId>), (u32, Option<u32>)>,
    /// Unguarded `Ty::Mask` phis of each block, populated on first query.
    pub(super) block_mask_phis: FxMap<usize, Vec<ValueId>>,
    /// Lockstep mask phi `X ⊇ l` for `(v, l)`.
    pub(super) phi_mask: FxMap<(ValueId, ValueId), Option<ValueId>>,
    /// Cached `false_on(lanes)` per mask.
    pub(super) false_on_cache: FxMap<ValueId, Rc<[ValueId]>>,
}

pub(super) fn same_phi_edges(a: &[(EdgeId, ValueId)], b: &[(EdgeId, ValueId)]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    if a.iter().zip(b).all(|((ea, _), (eb, _))| ea == eb) {
        return true;
    }
    if a.len() <= 8 {
        return a.iter().all(|(ea, _)| {
            a.iter().filter(|(e, _)| e == ea).count() == b.iter().filter(|(e, _)| e == ea).count()
        });
    }
    let mut ea: Vec<EdgeId> = a.iter().map(|&(e, _)| e).collect();
    let mut eb: Vec<EdgeId> = b.iter().map(|&(e, _)| e).collect();
    ea.sort_unstable_by_key(|e| (e.from.0, e.successor));
    eb.sort_unstable_by_key(|e| (e.from.0, e.successor));
    ea == eb
}

impl<'a> LaneBound<'a> {
    pub(super) fn new(m: &'a Module, loops: &'a Loops) -> Self {
        let blocks = loops.cfg_of(m).0.as_slice();
        Self {
            m,
            loops,
            blocks,
            steps: 0,
            active: 0,
            stack: Vec::new(),
            memo: Vec::new(),
            top: FxMap::default(),
            block_mask_phis: FxMap::default(),
            phi_mask: FxMap::default(),
            false_on_cache: FxMap::default(),
        }
    }

    /// ∀ instance, ∀ lane `l` of `lanes` (every lane when `None`): `v[l] <= u` unsigned.
    pub(super) fn bounded(&mut self, v: ValueId, lanes: Option<ValueId>, u: u32) -> bool {
        let (least, failed) = self.top.get(&(v, lanes)).copied().unwrap_or((u32::MAX, None));
        if u >= least && least < u32::MAX {
            return true;
        }
        if failed.is_some_and(|f| u <= f) {
            return false;
        }
        let key = (v, lanes, u);
        if let Some(&known) = self.memo.last().and_then(|memo| memo.get(&key)) {
            return known;
        }
        if self.active == 0 {
            self.steps = 0;
        }
        self.active += 1;
        let proved = self.step(v, lanes, u);
        self.active -= 1;
        if let Some(memo) = self.memo.last_mut() {
            memo.insert(key, proved);
        } else {
            let entry = self.top.entry((v, lanes)).or_insert((u32::MAX, None));
            if proved {
                entry.0 = entry.0.min(u);
            } else {
                entry.1 = Some(entry.1.map_or(u, |f| f.max(u)));
            }
        }
        proved
    }

    /// The least `u <= hi` with `bounded(x, lanes, u)`.
    pub(super) fn least_bound(&mut self, x: ValueId, lanes: Option<ValueId>, hi: u32) -> Option<u32> {
        if !self.bounded(x, lanes, hi) {
            return None;
        }
        let (mut lo, mut hi) = (0, hi);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.bounded(x, lanes, mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Some(hi)
    }

    pub(super) fn implies(&self, a: ValueId, b: ValueId) -> bool {
        implies_in(self.m, self.loops, a, b, IMPLY_DEPTH)
    }

    pub(super) fn step(&mut self, v: ValueId, lanes: Option<ValueId>, u: u32) -> bool {
        self.steps += 1;
        let m = self.m;
        let value = &m.values[v.index()];
        if self.steps > BOUND_STEPS || value.guard.is_some() || value.ty != Ty::U32 {
            return false;
        }
        if u == u32::MAX || self.guarded(v, lanes, u) {
            return true;
        }
        let konst = |x: ValueId| match m.values[x.index()].op {
            Op::Bits(k) => Some(k),
            _ => None,
        };
        match &value.op {
            Op::Bits(k) => *k <= u64::from(u),
            Op::Int(IntOp::Add, args) => match *args.as_slice() {
                [p, q] => [(p, q), (q, p)].into_iter().any(|(x, c)| {
                    konst(c).is_some_and(|c| c <= u64::from(u) && self.bounded(x, lanes, u - c as u32))
                }),
                _ => false,
            },
            Op::Int(IntOp::Med3 { signed: false }, args) => {
                let mut held = 0;
                for &x in args.as_slice() {
                    held += usize::from(self.bounded(x, lanes, u));
                    if held >= 2 {
                        return true;
                    }
                }
                false
            }
            Op::Int(IntOp::Min { signed: false } | IntOp::And, args) => args.as_slice().iter().any(|&x| self.bounded(x, lanes, u)),
            Op::Int(IntOp::Lshr, args) => args.as_slice().first().is_some_and(|&x| self.bounded(x, lanes, u)),
            Op::Bitcast(x) => self.bounded(*x, lanes, u),
            &Op::Select { condition, yes, no } => self.select(condition, yes, no, lanes, u),
            Op::Phi(arms) => self.phi(v, arms, lanes, u),
            _ => false,
        }
    }

    pub(super) fn select(&mut self, condition: ValueId, yes: ValueId, no: ValueId, lanes: Option<ValueId>, u: u32) -> bool {
        let m = self.m;
        let cond = &m.values[condition.index()];
        if let Op::Bits(k) = cond.op {
            return self.bounded(if k != 0 { yes } else { no }, lanes, u);
        }
        if cond.guard.is_none()
            && let Some(n) = lane_mask(m, condition)
        {
            let need_yes = !lanes.is_some_and(|l| self.excludes(l, n, AND_TREE_DEPTH));
            let need_no = !lanes.is_some_and(|l| self.implies(l, n));
            return (!need_yes || self.bounded(yes, Some(n), u)) && (!need_no || self.bounded(no, lanes, u));
        }
        if let Some((r, k)) = eq_constant(m, condition)
            && k >= 1
            && let Some(x) = lanes.and_then(|l| equal_on(m, r, l))
            && self.bounded(x, lanes, k - 1)
        {
            return self.bounded(no, lanes, u);
        }
        self.bounded(yes, lanes, u) && self.bounded(no, lanes, u)
    }

    pub(super) fn lockstep_mask_phi(&mut self, v: ValueId, arms: &[(EdgeId, ValueId)], l: ValueId) -> Option<ValueId> {
        if let Some(&known) = self.phi_mask.get(&(v, l)) {
            return known;
        }
        let m = self.m;
        let b = *self.blocks.get(v.index())?;
        if b >= m.blocks.len() {
            return None;
        }
        let mask_phis = self.block_mask_phis.entry(b).or_insert_with(|| {
            m.blocks[b]
                .instructions
                .iter()
                .copied()
                .filter(|&x| {
                    let xv = &m.values[x.index()];
                    xv.ty == Ty::Mask && xv.guard.is_none() && matches!(xv.op, Op::Phi(_))
                })
                .collect()
        });
        let l_src = same_type_source(m, l);
        let found = mask_phis.iter().copied().find(|&x| {
            matches!(&m.values[x.index()].op, Op::Phi(xa) if same_phi_edges(xa, arms))
                && (l_src == x || implies_in(m, self.loops, l, x, IMPLY_DEPTH))
        });
        self.phi_mask.insert((v, l), found);
        found
    }

    /// Induction over `v`'s iterations in lockstep with a mask phi `X ⊇ lanes` of its block, arm by arm.
    pub(super) fn phi(&mut self, v: ValueId, arms: &[(EdgeId, ValueId)], lanes: Option<ValueId>, u: u32) -> bool {
        let x = lanes.and_then(|l| self.lockstep_mask_phi(v, arms, l));
        if self.stack.iter().any(|&(w, y, held)| w == v && y == x && held <= u) {
            return true;
        }
        let x_arms: Option<&'a [(EdgeId, ValueId)]> = x.and_then(|x| match &self.m.values[x.index()].op {
            Op::Phi(xa) => Some(xa.as_slice()),
            _ => None,
        });
        self.stack.push((v, x, u));
        self.memo.push(FxMap::default());
        let all = arms.iter().all(|&(e, a)| {
            let arm_lanes = x_arms.and_then(|xa| xa.iter().find(|&&(f, _)| f == e).map(|&(_, y)| y));
            self.bounded(a, arm_lanes, u)
        });
        self.stack.pop();
        self.memo.pop();
        all
    }

    /// `lanes ∩ n = ∅`: `p ^ q` with `q ⊆ p` and `n ⊆ q`, `p & !q` with `n ⊆ q`, or an `And` either side of which excludes `n`.
    pub(super) fn excludes(&self, lanes: ValueId, n: ValueId, depth: u32) -> bool {
        let m = self.m;
        let l = same_type_source(m, lanes);
        let value = &m.values[l.index()];
        if value.guard.is_some() {
            return false;
        }
        match &value.op {
            Op::Mask(MaskOp::Xor, args) => match *args.as_slice() {
                [p, q] => [(p, q), (q, p)].into_iter().any(|(p, q)| self.implies(q, p) && self.implies(n, q)),
                _ => false,
            },
            Op::Mask(MaskOp::AndN2, args) => args.as_slice().get(1).is_some_and(|&q| self.implies(n, q)),
            Op::Mask(MaskOp::And, args) if depth > 0 => args.as_slice().iter().any(|&p| self.excludes(p, n, depth - 1)),
            _ => false,
        }
    }

    /// Guard: `v <= w` on `lanes` that `false_on` puts outside `Ballot(v > w)` or `Ballot(w < v)`, unsigned.
    pub(super) fn guarded(&mut self, v: ValueId, lanes: Option<ValueId>, u: u32) -> bool {
        let m = self.m;
        let Some(l) = lanes.filter(|_| m.stage != HwStage::Ps) else {
            return false;
        };
        let cs = self.false_on(l);
        for &c in cs.iter() {
            let cv = &m.values[c.index()];
            let peer = match (&cv.op, cv.guard) {
                (Op::Int(IntOp::Cmp { op, signed: false }, args), None) => match (*op, args.as_slice()) {
                    (CmpOp::Gt, &[p, w]) | (CmpOp::Lt, &[w, p]) if p == v => Some(w),
                    _ => None,
                },
                _ => None,
            };
            if let Some(w) = peer
                && self.bounded(w, lanes, u)
            {
                return true;
            }
        }
        false
    }

    /// Each per-lane `c` false on every lane of `lanes`: a conjunct `q` of `lanes` excludes `K = k1 & Ballot(c)`,
    /// `lanes ⊆ k1`, so no lane of `lanes` holds `c` (outside PS a ballot spans every launched lane).
    pub(super) fn false_on(&mut self, lanes: ValueId) -> Rc<[ValueId]> {
        if let Some(cached) = self.false_on_cache.get(&lanes) {
            return cached.clone();
        }
        let m = self.m;
        let mut conjuncts = Vec::new();
        and_tree(m, lanes, AND_TREE_DEPTH, &mut conjuncts);
        let unguarded = |x: ValueId| {
            let x = same_type_source(m, x);
            let v = &m.values[x.index()];
            v.guard.is_none().then_some((x, &v.op))
        };
        let mut out = Vec::new();
        for q in conjuncts {
            let excluded = match unguarded(q) {
                Some((_, Op::Mask(MaskOp::AndN2, args))) => args.as_slice().get(1).copied(),
                Some((_, Op::Mask(MaskOp::FromBits, args))) => args.as_slice().first().and_then(|&w| match unguarded(w) {
                    Some((_, Op::Int(IntOp::AndN2, a))) => a.as_slice().get(1).and_then(|&k| match unguarded(k) {
                        Some((_, Op::Mask(MaskOp::ToBits, t))) => t.as_slice().first().copied(),
                        _ => None,
                    }),
                    _ => None,
                }),
                _ => None,
            };
            let Some((_, Op::Mask(MaskOp::And, k))) = excluded.and_then(unguarded) else {
                continue;
            };
            let &[k1, k2] = k.as_slice() else {
                continue;
            };
            for (k1, vote) in [(k1, k2), (k2, k1)] {
                if let Some((_, Op::Mask(MaskOp::Ballot, c))) = unguarded(vote)
                    && let Some(&c) = c.as_slice().first()
                    && self.implies(lanes, k1)
                {
                    out.push(c);
                }
            }
        }
        let rc: Rc<[ValueId]> = out.into();
        self.false_on_cache.insert(lanes, rc.clone());
        rc
    }
}

/// The conjuncts of mask `x`'s `And` tree down to `depth`, `x` itself included.
pub(super) fn and_tree(m: &Module, x: ValueId, depth: u32, out: &mut Vec<ValueId>) {
    let x = same_type_source(m, x);
    out.push(x);
    let v = &m.values[x.index()];
    if depth > 0
        && v.guard.is_none()
        && let Op::Mask(MaskOp::And, args) = &v.op
    {
        for &p in args.as_slice() {
            and_tree(m, p, depth - 1, out);
        }
    }
}

/// `(r, k)` of an unguarded 32-bit `r == k`, `k` constant.
pub(super) fn eq_constant(m: &Module, c: ValueId) -> Option<(ValueId, u32)> {
    let v = &m.values[c.index()];
    let Op::Int(IntOp::Cmp { op: CmpOp::Eq, .. }, args) = &v.op else {
        return None;
    };
    if v.guard.is_some() {
        return None;
    }
    let &[p, q] = args.as_slice() else {
        return None;
    };
    [(p, q), (q, p)].into_iter().find_map(|(r, k)| match m.values[k.index()].op {
        Op::Bits(k) if m.values[r.index()].ty == Ty::U32 => u32::try_from(k).ok().map(|k| (r, k)),
        _ => None,
    })
}

/// An `x` with `r == x` on every lane of `lanes`: a conjunct `Ballot(r == x)` (a ballot sets only lanes holding it).
pub(super) fn equal_on(m: &Module, r: ValueId, lanes: ValueId) -> Option<ValueId> {
    let mut conjuncts = Vec::new();
    and_tree(m, lanes, AND_TREE_DEPTH, &mut conjuncts);
    conjuncts.into_iter().find_map(|q| {
        let v = &m.values[q.index()];
        let Op::Mask(MaskOp::Ballot, c) = &v.op else {
            return None;
        };
        let c = *c.as_slice().first()?;
        let cv = &m.values[c.index()];
        let Op::Int(IntOp::Cmp { op: CmpOp::Eq, .. }, args) = &cv.op else {
            return None;
        };
        if v.guard.is_some() || cv.guard.is_some() {
            return None;
        }
        match *args.as_slice() {
            [p, x] if p == r && m.values[x.index()].ty == Ty::U32 => Some(x),
            [x, p] if p == r && m.values[x.index()].ty == Ty::U32 => Some(x),
            _ => None,
        }
    })
}

/// The block placing each value, `usize::MAX` for unplaced ones.
pub(super) fn value_blocks(m: &Module) -> Vec<usize> {
    let mut out = vec![usize::MAX; m.values.len()];
    for (b, blk) in m.blocks.iter().enumerate() {
        for &id in &blk.instructions {
            if let Some(slot) = out.get_mut(id.index()) {
                *slot = b;
            }
        }
    }
    out
}

/// Operand values one loop-invariance walk visits before it gives up (fail-closed).
pub(super) const INVARIANT_BUDGET: usize = 4096;

/// The block each arm edge of a phi enters.
pub(super) fn arm_blocks<'a>(m: &'a Module, edges: impl IntoIterator<Item = EdgeId> + 'a) -> impl Iterator<Item = usize> + 'a {
    edges.into_iter().filter_map(|e| super::super::nth_succ(&m.blocks.get(e.from.0)?.terminator, e.successor))
}

/// Maximum SCC count for dense CFG reachability bitmatrix (`4096` SCCs <= 2 MB); larger CFGs use lazy condensed-DAG bitsets.
pub(super) const MAX_CFG_REACH_DENSE_SCCS: usize = 4096;
/// Maximum cached lazy rows in `CfgReach` for >4096-SCC CFGs.
pub(super) const MAX_CFG_REACH_LAZY_ROWS: usize = 2048;

/// SCC-condensed CFG block-reachability: `reaches(a, b)` iff `a` reaches `b` in 0+ CFG edges.
pub(in crate::v2::opt) struct CfgReach {
    pub(super) n_blocks: usize,
    pub(super) words: usize,
    pub(super) scc_of: Vec<u32>,
    pub(super) bits: Vec<u64>,
    pub(super) dag_starts: Vec<u32>,
    pub(super) dag_succs: Vec<u32>,
    pub(super) lazy_bits: RefCell<FxMap<u32, Vec<u64>>>,
}

impl CfgReach {
    pub(in crate::v2::opt) fn of(m: &Module) -> Option<Rc<Self>> {
        let n = m.blocks.len();
        if n <= 1 {
            return None;
        }
        let mut index = vec![u32::MAX; n];
        let mut low = vec![0u32; n];
        let mut on = vec![false; n];
        let mut scc_of = vec![0u32; n];
        let mut stack: Vec<usize> = Vec::with_capacity(n.min(1024));
        let mut calls: Vec<(usize, usize)> = Vec::with_capacity(n.min(1024));
        let mut member_starts: Vec<u32> = Vec::with_capacity(n + 1);
        let mut members: Vec<u32> = Vec::with_capacity(n);
        member_starts.push(0);
        let mut next_idx = 0u32;
        let mut num_sccs = 0u32;
        for root in 0..n {
            if index[root] != u32::MAX {
                continue;
            }
            index[root] = next_idx;
            low[root] = next_idx;
            next_idx += 1;
            stack.push(root);
            on[root] = true;
            calls.push((root, 0));
            while let Some((b, k)) = calls.last_mut() {
                let b = *b;
                if let Some(s) = super::super::nth_succ(&m.blocks[b].terminator, *k) {
                    *k += 1;
                    if index[s] == u32::MAX {
                        index[s] = next_idx;
                        low[s] = next_idx;
                        next_idx += 1;
                        stack.push(s);
                        on[s] = true;
                        calls.push((s, 0));
                    } else if on[s] {
                        low[b] = low[b].min(index[s]);
                    }
                    continue;
                }
                calls.pop();
                if let Some(&(p, _)) = calls.last() {
                    low[p] = low[p].min(low[b]);
                }
                if low[b] == index[b] {
                    let cid = num_sccs;
                    num_sccs += 1;
                    while let Some(x) = stack.pop() {
                        on[x] = false;
                        scc_of[x] = cid;
                        members.push(x as u32);
                        if x == b {
                            break;
                        }
                    }
                    member_starts.push(members.len() as u32);
                }
            }
        }
        let ns = num_sccs as usize;
        let words = ns.div_ceil(64);
        let mut seen_scc = vec![0u32; ns];
        if ns <= MAX_CFG_REACH_DENSE_SCCS {
            let mut bits = vec![0u64; ns * words];
            for c in 0..ns {
                let dst = c * words;
                bits[dst + c / 64] |= 1u64 << (c % 64);
                let mark = c as u32 + 1;
                let ms = member_starts[c] as usize;
                let me = member_starts[c + 1] as usize;
                for &bm in &members[ms..me] {
                    let b = bm as usize;
                    for e in m.blocks[b].terminator.edges() {
                        let sc = scc_of[e.to.0] as usize;
                        if sc < c && seen_scc[sc] != mark {
                            seen_scc[sc] = mark;
                            let src = sc * words;
                            let copy_words = (sc / 64) + 1;
                            for w in 0..copy_words {
                                bits[dst + w] |= bits[src + w];
                            }
                        }
                    }
                }
            }
            Some(Rc::new(Self {
                n_blocks: n,
                words,
                scc_of,
                bits,
                dag_starts: Vec::new(),
                dag_succs: Vec::new(),
                lazy_bits: RefCell::new(FxMap::default()),
            }))
        } else {
            let mut dag_starts = Vec::with_capacity(ns + 1);
            let mut dag_succs = Vec::with_capacity(n);
            dag_starts.push(0u32);
            for c in 0..ns {
                let mark = c as u32 + 1;
                let ms = member_starts[c] as usize;
                let me = member_starts[c + 1] as usize;
                for &bm in &members[ms..me] {
                    let b = bm as usize;
                    for e in m.blocks[b].terminator.edges() {
                        let sc = scc_of[e.to.0] as usize;
                        if sc < c && seen_scc[sc] != mark {
                            seen_scc[sc] = mark;
                            dag_succs.push(sc as u32);
                        }
                    }
                }
                dag_starts.push(dag_succs.len() as u32);
            }
            Some(Rc::new(Self {
                n_blocks: n,
                words,
                scc_of,
                bits: Vec::new(),
                dag_starts,
                dag_succs,
                lazy_bits: RefCell::new(FxMap::default()),
            }))
        }
    }

    #[inline(always)]
    pub(super) fn reaches(&self, from: usize, to: usize) -> bool {
        if from >= self.n_blocks || to >= self.n_blocks {
            return true;
        }
        let cf = self.scc_of[from] as usize;
        let ct = self.scc_of[to] as usize;
        if cf == ct {
            return true;
        }
        if cf < ct {
            return false;
        }
        if !self.bits.is_empty() {
            return (self.bits[cf * self.words + ct / 64] >> (ct % 64)) & 1 != 0;
        }
        self.reaches_lazy(cf as u32, ct)
    }

    pub(super) fn reaches_lazy(&self, cf: u32, ct: usize) -> bool {
        if let Some(row) = self.lazy_bits.borrow().get(&cf) {
            return (row[ct / 64] >> (ct % 64)) & 1 != 0;
        }
        let row_words = (cf as usize / 64) + 1;
        let mut row = vec![0u64; row_words];
        row[cf as usize / 64] |= 1u64 << (cf as usize % 64);
        let mut stack = vec![cf];
        while let Some(u) = stack.pop() {
            let s = self.dag_starts[u as usize] as usize;
            let e = self.dag_starts[u as usize + 1] as usize;
            for &v in &self.dag_succs[s..e] {
                let vi = v as usize;
                let (w, bit) = (vi / 64, 1u64 << (vi % 64));
                if (row[w] & bit) == 0 {
                    row[w] |= bit;
                    stack.push(v);
                }
            }
        }
        let ans = (row[ct / 64] >> (ct % 64)) & 1 != 0;
        let mut cache = self.lazy_bits.borrow_mut();
        if cache.len() >= MAX_CFG_REACH_LAZY_ROWS {
            cache.clear();
        }
        cache.insert(cf, row);
        ans
    }
}

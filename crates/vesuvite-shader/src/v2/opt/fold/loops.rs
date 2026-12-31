use super::*;

/// Per phi arm, whether it may assume the phi `⊆ b`: back arms under a dominating `b`, else all, which needs `b` loop-invariant.
pub(super) enum Inductive {
    All,
    Bits(u64),
    Vec(Vec<bool>),
}

impl Inductive {
    #[inline(always)]
    pub(super) fn get(&self, i: usize) -> bool {
        match self {
            Self::All => true,
            Self::Bits(mask) => (*mask >> i) & 1 != 0,
            Self::Vec(v) => v[i],
        }
    }
}

#[derive(Default)]
pub(super) struct WalkScratch {
    pub(super) stamp: Vec<u32>,
    pub(super) mark: u32,
    pub(super) work: Vec<ValueId>,
    /// `reaches_head`'s walked values, and the reader each was entered from.
    pub(super) trail: Vec<ValueId>,
    pub(super) reader: Vec<ValueId>,
}

/// An open-addressed `(u16, i16)` table over `pack_pair` keys; no query pairs value 0 with itself, so key 0 marks a free slot.
#[derive(Default)]
pub(super) struct PairMemo {
    keys: Vec<u64>,
    depths: Vec<(u16, i16)>,
    len: usize,
}

impl PairMemo {
    /// The slot holding `key`, or the free one it would take.
    #[inline(always)]
    fn slot(keys: &[u64], key: u64) -> usize {
        let mask = keys.len() - 1;
        let mut at = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask;
        while keys[at] != key && keys[at] != 0 {
            at = (at + 1) & mask;
        }
        at
    }

    #[inline(always)]
    pub(super) fn get(&self, key: u64) -> Option<(u16, i16)> {
        if self.keys.is_empty() {
            return None;
        }
        let at = Self::slot(&self.keys, key);
        (self.keys[at] == key).then(|| self.depths[at])
    }

    /// The depths of `key`, first `(u16::MAX, -1)`.
    pub(super) fn entry(&mut self, key: u64) -> &mut (u16, i16) {
        debug_assert_ne!(key, 0);
        if self.len * 2 >= self.keys.len() {
            self.grow();
        }
        let at = Self::slot(&self.keys, key);
        if self.keys[at] == 0 {
            self.keys[at] = key;
            self.depths[at] = (u16::MAX, -1);
            self.len += 1;
        }
        &mut self.depths[at]
    }

    #[cold]
    fn grow(&mut self) {
        let size = (self.keys.len() * 4).max(256);
        let (mut keys, mut depths) = (vec![0u64; size], vec![(0u16, 0i16); size]);
        for (&key, &d) in self.keys.iter().zip(&self.depths).filter(|&(&k, _)| k != 0) {
            let at = Self::slot(&keys, key);
            (keys[at], depths[at]) = (key, d);
        }
        (self.keys, self.depths) = (keys, depths);
    }
}

/// Per-snapshot memo of loop invariance and mask proofs. Valid only while the module it was filled from is unchanged.
#[derive(Default)]
pub(in crate::v2) struct Loops {
    /// Slice dependency graph of the first snapshot queried; values pushed after it walk their slice instead.
    pub(super) deps: OnceCell<Deps>,
    /// Optional CFG block-reachability bitmatrix inherited from `Tree` or `Skips`.
    pub(super) cfg_reach: OnceCell<Option<Rc<CfgReach>>>,
    /// The snapshot slice answers of each queried header.
    pub(super) headers: RefCell<FxMap<usize, HeadSlices>>,
    /// The live slice walk of each queried value pushed after the snapshot.
    pub(super) memo: RefCell<FxMap<ValueId, Option<Rc<[usize]>>>>,
    /// Direct memo of `invariant_across(b, header)` keyed by `pack_val_blk(b, header)`.
    pub(super) inv_memo: RefCell<FxMap<u64, bool>>,
    /// Assumption-free `a ⊆ b` results: `(min_proved_depth, max_failed_depth)` (`u16::MAX` / `-1` when unknown).
    pub(super) proofs: RefCell<PairMemo>,
    /// Reusable hypothesis-scoped memo maps for `Assumed` to avoid per-phi heap allocations.
    pub(super) memo_pool: RefCell<Vec<FxMap<u64, (u16, i16)>>>,
    /// Visit stamps and scratch stack of the current walk.
    pub(super) seen: RefCell<WalkScratch>,
    /// Placing block's exec of each value, read implicitly by lane ops; filled from the first walked snapshot.
    pub(super) execs: OnceCell<Vec<Option<ValueId>>>,
    /// Optional precomputed forward dominator tree inherited from `Tree` or `Placement`.
    pub(super) dom: OnceCell<Rc<Dominance>>,
    /// Placing block of each value and the forward dominator tree, for `dominated_back_arms`.
    pub(super) cfg: OnceCell<(Rc<Vec<usize>>, Rc<Dominance>)>,
    /// True when every value in the module has a placing block (no blind `Op::Lane`).
    pub(super) all_placed: OnceCell<bool>,
    pub(super) covers: RefCell<Covers>,
    /// `Side`s keyed by `pack_side_key(value, depth, right)`.
    pub(super) sides: RefCell<FxMap<u64, Side>>,
    pub(super) side_scratch: RefCell<SideScratch>,
    /// Uncached `implies_step` and `covered` evaluations, for the linear-visit regression tests.
    pub(super) steps: std::cell::Cell<usize>,
    /// Cumulative work spent in `direct_reaches_heads`; past a quarter of the module, queries take the `deps` snapshot.
    pub(super) pruned_steps: std::cell::Cell<usize>,
}

const DIRECT_WALK_BUDGET: usize = 64;
const DIRECT_VISITED_CAP: usize = 128;

/// Interned cover lists and the `covered` / `implies_union` results over them.
#[derive(Default)]
pub(super) struct Covers {
    pub(super) ids: FxMap<Rc<[ValueId]>, u32>,
    pub(super) lists: Vec<Rc<[ValueId]>>,
    /// `covered` by packed `(a, cover id, depth)`.
    pub(super) covered: FxMap<u64, bool>,
    /// `implies_union` by packed `(a, cover id, depth)`.
    pub(super) union: FxMap<u64, bool>,
    /// The `AndN2`-closed cover `implies_union` grows from packed `(cover id, depth)`.
    pub(super) grown: FxMap<u64, u32>,
    /// `matters` by `(pack_pair(a, member), depth)`.
    pub(super) matters: FxMap<(u64, u8), bool>,
}

#[inline(always)]
pub(super) fn pack_cover_key(a: ValueId, id: u32, depth: u32) -> Option<u64> {
    (id < (1 << 28) && depth < 16).then(|| (u64::from(a.0) << 32) | (u64::from(id) << 4) | u64::from(depth))
}

#[inline(always)]
pub(super) fn pack_grown_key(id: u32, depth: u32) -> u64 {
    (u64::from(id) << 32) | u64::from(depth)
}

impl Loops {
    pub(in crate::v2::opt) fn with_dom_and_blocks(dom: Rc<Dominance>, blocks: Rc<Vec<usize>>) -> Self {
        let loops = Self::default();
        let _ = loops.dom.set(dom.clone());
        let _ = loops.cfg.set((blocks, dom));
        loops
    }

    pub(in crate::v2::opt) fn set_blocks(&self, blocks: Rc<Vec<usize>>) {
        if let Some(dom) = self.dom.get() {
            let _ = self.cfg.set((blocks, dom.clone()));
        }
    }

    pub(in crate::v2::opt) fn blocks_rc(&self) -> Option<Rc<Vec<usize>>> {
        self.cfg.get().map(|(b, _)| b.clone())
    }

    pub(super) fn with_dom_and_cfg(dom: Rc<Dominance>, cfg_reach: Option<Rc<CfgReach>>) -> Self {
        let loops = Self::default();
        let _ = loops.dom.set(dom);
        let _ = loops.cfg_reach.set(cfg_reach);
        loops
    }

    pub(in crate::v2::opt) fn with_tree(m: &Module, tree: &Tree) -> Self {
        Self::with_dom_and_cfg(tree.dom.clone(), tree.cfg_reach(m))
    }

    pub(super) fn with_cfg_reach(cfg_reach: Option<Rc<CfgReach>>) -> Self {
        let loops = Self::default();
        let _ = loops.cfg_reach.set(cfg_reach);
        loops
    }

    pub(super) fn cfg_of(&self, m: &Module) -> &(Rc<Vec<usize>>, Rc<Dominance>) {
        self.cfg.get_or_init(|| {
            (
                Rc::new(value_blocks(m)),
                self.dom.get().cloned().unwrap_or_else(|| Rc::new(Dominance::forward(m))),
            )
        })
    }

    /// `b` holds one value across every iteration through the block whose phi has `arms`.
    pub(super) fn invariant_across(&self, m: &Module, arms: &[(EdgeId, ValueId)], b: ValueId) -> bool {
        if self.deps.get().is_none()
            && let Some(v) = m.values.get(b.index())
            && v.guard.is_none()
            && !matches!(v.op, Op::Phi(_) | Op::DescriptorPhi(_) | Op::Lane(..))
            && !has_operand(&v.op)
        {
            return true;
        }
        let mut heads_buf = [0usize; 4];
        let mut n_heads = 0usize;
        let mut heads_vec: Vec<usize> = Vec::new();
        for h in arm_blocks(m, arms.iter().map(|&(e, _)| e)) {
            if heads_vec.is_empty() {
                if heads_buf[..n_heads].contains(&h) {
                    continue;
                }
                if n_heads < 4 {
                    heads_buf[n_heads] = h;
                    n_heads += 1;
                } else {
                    heads_vec.extend_from_slice(&heads_buf);
                    heads_vec.push(h);
                }
            } else if !heads_vec.contains(&h) {
                heads_vec.push(h);
            }
        }
        let heads: &[usize] = if heads_vec.is_empty() { &heads_buf[..n_heads] } else { &heads_vec };
        if heads.is_empty() {
            return true;
        }
        if heads.len() == 1 && heads[0] <= u32::MAX as usize {
            let key = pack_val_blk(b, heads[0]);
            if let Some(&known) = self.inv_memo.borrow().get(&key) {
                return known;
            }
            let ans = self.invariant_across_heads(m, heads, b);
            self.inv_memo.borrow_mut().insert(key, ans);
            return ans;
        }
        self.invariant_across_heads(m, heads, b)
    }

    pub(super) fn invariant_across_heads(&self, m: &Module, heads: &[usize], b: ValueId) -> bool {
        if self.deps.get().is_none()
            && let Some(v) = m.values.get(b.index())
            && matches!(v.op, Op::Phi(_) | Op::DescriptorPhi(_))
        {
            let (blocks, _) = self.cfg_of(m);
            let b_blk = blocks.get(b.index()).copied().unwrap_or(usize::MAX);
            if b_blk != usize::MAX && heads.contains(&b_blk) {
                return false;
            }
        }
        if self.deps.get().is_none()
            && let Some(cr) = self.cfg_reach.get_or_init(|| CfgReach::of(m)).as_ref()
            && cr.n_blocks <= m.blocks.len()
        {
            let (blocks, _) = self.cfg_of(m);
            let b_blk = blocks.get(b.index()).copied().unwrap_or(usize::MAX);
            if b_blk != usize::MAX && b_blk < cr.n_blocks {
                let all_placed = *self.all_placed.get_or_init(|| {
                    blocks.iter().enumerate().all(|(i, &blk)| {
                        blk != usize::MAX || {
                            let xv = &m.values[i];
                            xv.guard.is_none()
                                && !matches!(xv.op, Op::Phi(_) | Op::DescriptorPhi(_) | Op::Lane(..))
                                && !has_operand(&xv.op)
                        }
                    })
                });
                if all_placed {
                    let mut active_buf = [0usize; 4];
                    let mut active_len = 0usize;
                    let mut active_vec: Vec<usize> = Vec::new();
                    let mut any_oob = false;
                    for &h in heads {
                        if h >= cr.n_blocks {
                            any_oob = true;
                            break;
                        }
                        if cr.reaches(h, b_blk) {
                            if active_vec.is_empty() && active_len < 4 {
                                active_buf[active_len] = h;
                                active_len += 1;
                            } else {
                                if active_vec.is_empty() {
                                    active_vec.extend_from_slice(&active_buf);
                                }
                                active_vec.push(h);
                            }
                        }
                    }
                    if !any_oob {
                        let active: &[usize] = if active_vec.is_empty() {
                            &active_buf[..active_len]
                        } else {
                            &active_vec
                        };
                        if active.is_empty() {
                            return true;
                        }
                        if self.pruned_steps.get() <= m.values.len().max(256) / 4
                            && let Some(hit) = self.direct_reaches_heads(m, blocks.as_slice(), cr, active, b)
                        {
                            return !hit;
                        }
                    }
                }
            }
        }
        let deps = self.deps.get_or_init(|| {
            let cr = self.cfg_reach.get_or_init(|| CfgReach::of(m)).clone();
            let known_blocks = self.cfg.get().map(|(blks, _)| blks.clone());
            let dom = self.dom.get().map(|d| d.as_ref()).or_else(|| self.cfg.get().map(|(_, d)| d.as_ref()));
            Deps::of(m, cr, known_blocks, dom)
        });
        if b.index() < deps.len() {
            let (headers, scratch) = (&mut *self.headers.borrow_mut(), &mut *self.seen.borrow_mut());
            return !heads.iter().any(|&h| deps.reaches_head(h, b, headers.entry(h).or_default(), scratch));
        }
        match self.memo.borrow_mut().entry(b).or_insert_with(|| self.walk(m, b)) {
            Some(phis) => !heads.iter().any(|h| phis.binary_search(h).is_ok()),
            None => false,
        }
    }

    /// Bounded direct backward walk on `m.values` before materializing whole-module `Deps`; `None` past budget or on an edge the CFG does not follow.
    fn direct_reaches_heads(
        &self,
        m: &Module,
        blocks: &[usize],
        cr: &CfgReach,
        active: &[usize],
        b: ValueId,
    ) -> Option<bool> {
        let mut visited = [u32::MAX; DIRECT_VISITED_CAP];
        let mut work = [ValueId(0); DIRECT_WALK_BUDGET];
        let slot0 = (b.0.wrapping_mul(0x9E37_79B9) >> 25) as usize;
        visited[slot0] = b.0;
        work[0] = b;
        let mut work_len = 1usize;
        let mut seen = 1usize;
        let single_head = (active.len() == 1).then(|| active[0]);
        let n_vals = m.values.len();
        let n_blks = blocks.len();
        while work_len > 0 {
            work_len -= 1;
            let v = work[work_len];
            let bv = blocks[v.index()];
            let value = &m.values[v.index()];
            match &value.op {
                Op::Phi(arms) => {
                    for h in arm_blocks(m, arms.iter().map(|&(e, _)| e)) {
                        let hit = match single_head {
                            Some(h0) => h == h0,
                            None => active.contains(&h),
                        };
                        if hit {
                            self.pruned_steps.set(self.pruned_steps.get().saturating_add(seen));
                            return Some(true);
                        }
                        if h != bv && (h >= cr.n_blocks || !cr.reaches(h, bv)) {
                            self.pruned_steps.set(self.pruned_steps.get().saturating_add(seen));
                            return None;
                        }
                    }
                }
                Op::DescriptorPhi(arms) => {
                    for h in arm_blocks(m, arms.iter().map(|(e, _)| *e)) {
                        let hit = match single_head {
                            Some(h0) => h == h0,
                            None => active.contains(&h),
                        };
                        if hit {
                            self.pruned_steps.set(self.pruned_steps.get().saturating_add(seen));
                            return Some(true);
                        }
                        if h != bv && (h >= cr.n_blocks || !cr.reaches(h, bv)) {
                            self.pruned_steps.set(self.pruned_steps.get().saturating_add(seen));
                            return None;
                        }
                    }
                }
                _ => {}
            }
            let lane_exec = match value.op {
                Op::Lane(..) => Some(m.blocks[bv].exec.0),
                _ => None,
            };
            let mut bail = false;
            let mut visit = |x: ValueId| {
                if bail || x.index() >= n_vals {
                    return;
                }
                let xi = x.index();
                let bx = if xi < n_blks { blocks[xi] } else { usize::MAX };
                if bx == usize::MAX {
                    if xi >= n_blks {
                        let xv = &m.values[xi];
                        if xv.guard.is_some()
                            || matches!(xv.op, Op::Phi(_) | Op::DescriptorPhi(_) | Op::Lane(..))
                            || has_operand(&xv.op)
                        {
                            bail = true;
                        }
                    }
                    return;
                }
                if bx >= cr.n_blocks {
                    bail = true;
                    return;
                }
                let reachable = match single_head {
                    Some(h0) => cr.reaches(h0, bx),
                    None => active.iter().any(|&h| cr.reaches(h, bx)),
                };
                if !reachable {
                    if bx != bv && !cr.reaches(bx, bv) {
                        bail = true;
                    }
                    return;
                }
                let mut slot = (x.0.wrapping_mul(0x9E37_79B9) >> 25) as usize;
                loop {
                    let cur = visited[slot];
                    if cur == x.0 {
                        return;
                    }
                    if cur == u32::MAX {
                        if seen >= DIRECT_WALK_BUDGET {
                            seen += 1;
                            bail = true;
                            return;
                        }
                        visited[slot] = x.0;
                        seen += 1;
                        work[work_len] = x;
                        work_len += 1;
                        return;
                    }
                    slot = (slot + 1) & (DIRECT_VISITED_CAP - 1);
                }
            };
            value.for_each_input(&mut visit);
            if let Some(e) = lane_exec {
                visit(e);
            }
            if bail {
                self.pruned_steps.set(self.pruned_steps.get().saturating_add(seen));
                return None;
            }
        }
        self.pruned_steps.set(self.pruned_steps.get().saturating_add(seen));
        Some(false)
    }

    /// Per arm, whether it is a back edge, when `b`'s block strictly dominates each entered header (no iteration re-runs `b`).
    pub(super) fn dominated_back_arms(&self, m: &Module, arms: &[(EdgeId, ValueId)], b: ValueId) -> Option<Inductive> {
        let (blocks, dom) = self.cfg_of(m);
        let at = *blocks.get(b.index()).filter(|&&x| x != usize::MAX)?;
        let mut prev_h = usize::MAX;
        if arms.len() <= 64 {
            let mut mask = 0u64;
            for (i, &(e, _)) in arms.iter().enumerate() {
                let h = arm_blocks(m, [e]).next()?;
                if h != prev_h {
                    if at == h || !dom.dominates(at, h) {
                        return None;
                    }
                    prev_h = h;
                }
                if dom.dominates(h, e.from.0) {
                    mask |= 1u64 << i;
                }
            }
            return Some(Inductive::Bits(mask));
        }
        let mut out = Vec::with_capacity(arms.len());
        for &(e, _) in arms {
            let h = arm_blocks(m, [e]).next()?;
            if h != prev_h {
                if at == h || !dom.dominates(at, h) {
                    return None;
                }
                prev_h = h;
            }
            out.push(dom.dominates(h, e.from.0));
        }
        Some(Inductive::Vec(out))
    }

    /// The mask phi `p` beside word phi `w` taking `a` wherever `w` takes `Half{high}(a)`: entered on the same edges, `w` is `Half{high}(p)`.
    pub(super) fn lockstep_mask(&self, m: &Module, w: ValueId, arms: &[(EdgeId, ValueId)], high: bool) -> Option<ValueId> {
        let halves: Vec<(EdgeId, ValueId)> = arms
            .iter()
            .map(|&(e, x)| match word(m, x, high) {
                (_, Word::Half(a)) => Some((e, same_type_source(m, a))),
                _ => None,
            })
            .collect::<Option<_>>()?;
        let (blocks, _) = self.cfg_of(m);
        let at = *blocks.get(w.index()).filter(|&&x| x != usize::MAX)?;
        m.blocks[at].instructions.iter().copied().find(|&p| {
            let v = &m.values[p.index()];
            v.ty == Ty::Mask
                && v.guard.is_none()
                && matches!(&v.op, Op::Phi(pa) if pa.len() == halves.len()
                    && pa.iter().all(|&(e, a)| halves.iter().any(|&(f, h)| f == e && h == same_type_source(m, a))))
        })
    }

    /// The interned id of `cover`; a known list is found by slice without allocating.
    pub(super) fn cover_id(&self, cover: &[ValueId]) -> u32 {
        if let Some(&id) = self.covers.borrow().ids.get(cover) {
            return id;
        }
        let covers = &mut *self.covers.borrow_mut();
        let id = covers.lists.len() as u32;
        let list: Rc<[ValueId]> = cover.into();
        covers.lists.push(list.clone());
        covers.ids.insert(list, id);
        id
    }

    pub(super) fn may_imply_sides(&self, m: &Module, a: ValueId, u: ValueId, depth: u32) -> bool {
        let kl = pack_side_key(a, depth, false);
        let kr = pack_side_key(u, depth, true);
        let (has_l, has_r) = {
            let sides = self.sides.borrow();
            if let (Some(l), Some(r)) = (sides.get(&kl), sides.get(&kr)) {
                return side_may_imply(l, r);
            }
            (sides.contains_key(&kl), sides.contains_key(&kr))
        };
        let side_l = (!has_l).then(|| Side::of(m, a, depth, false, &mut self.side_scratch.borrow_mut()));
        let side_r = (!has_r).then(|| Side::of(m, u, depth, true, &mut self.side_scratch.borrow_mut()));
        let mut sides = self.sides.borrow_mut();
        if let Some(s) = side_l {
            sides.insert(kl, s);
        }
        if let Some(s) = side_r {
            sides.insert(kr, s);
        }
        side_may_imply(&sides[&kl], &sides[&kr])
    }

    #[inline(always)]
    pub(super) fn proved(&self, a: ValueId, b: ValueId, depth: u32) -> Option<bool> {
        let d = depth.min(i16::MAX as u32) as u16;
        let (holds, fails) = self.proofs.borrow().get(pack_pair(a, b))?;
        if holds <= d {
            Some(true)
        } else if fails >= 0 && (fails as u16) >= d {
            Some(false)
        } else {
            None
        }
    }

    #[inline(always)]
    pub(super) fn record(&self, a: ValueId, b: ValueId, depth: u32, proved: bool) {
        let d = depth.min(i16::MAX as u32) as u16;
        let mut proofs = self.proofs.borrow_mut();
        let (holds, fails) = proofs.entry(pack_pair(a, b));
        if proved {
            *holds = (*holds).min(d);
        } else {
            *fails = (*fails).max(d as i16);
        }
    }

    /// The live slice of a value pushed after the snapshot; `None` past the budget or at a lane op without a known exec.
    pub(super) fn walk(&self, m: &Module, b: ValueId) -> Option<Rc<[usize]>> {
        let execs = self.execs.get_or_init(|| block_execs(m));
        let scratch = &mut *self.seen.borrow_mut();
        if scratch.stamp.len() < m.values.len() {
            scratch.stamp.resize(m.values.len(), 0);
        }
        scratch.mark = scratch.mark.wrapping_add(1);
        if scratch.mark == 0 {
            scratch.stamp.fill(0);
            scratch.mark = 1;
        }
        let mark = scratch.mark;
        let mut blocks = Vec::new();
        scratch.stamp[b.index()] = mark;
        let mut seen = 1usize;
        scratch.work.clear();
        scratch.work.push(b);
        while let Some(v) = scratch.work.pop() {
            let value = &m.values[v.index()];
            match &value.op {
                Op::Phi(a) => blocks.extend(arm_blocks(m, a.iter().map(|&(e, _)| e))),
                Op::DescriptorPhi(a) => blocks.extend(arm_blocks(m, a.iter().map(|(e, _)| *e))),
                _ => {}
            }
            let exec = match value.op {
                Op::Lane(..) => Some(execs.get(v.index()).copied().flatten()?),
                _ => None,
            };
            let mut visit = |x: ValueId| {
                if seen <= INVARIANT_BUDGET && std::mem::replace(&mut scratch.stamp[x.index()], mark) != mark {
                    seen += 1;
                    scratch.work.push(x);
                }
            };
            value.for_each_input(&mut visit);
            exec.into_iter().for_each(&mut visit);
            if seen > INVARIANT_BUDGET {
                return None;
            }
        }
        blocks.sort_unstable();
        blocks.dedup();
        Some(blocks.into())
    }
}

/// `a ⊆ ⋃ cover` for the interned cover `id`: one member covers `a`, `a` splits over the union, or `p \ q` and `q ⊆`
/// the union put `p` in it.
pub(super) fn implies_union_id(m: &Module, loops: &Loops, a: ValueId, id: u32, depth: u32) -> bool {
    let key = pack_cover_key(a, id, depth);
    if let Some(k) = key
        && let Some(&known) = loops.covers.borrow().union.get(&k)
    {
        return known;
    }
    let grown = grown_cover(m, loops, id, depth);
    let proved = covered(m, loops, a, grown, depth);
    if let Some(k) = key {
        loops.covers.borrow_mut().union.insert(k, proved);
    }
    proved
}

#[inline(always)]
pub(super) fn pack_val_blk(v: ValueId, b: usize) -> u64 {
    (u64::from(v.0) << 32) | (b as u32 as u64)
}

#[inline(always)]
pub(super) fn pack_side_key(v: ValueId, depth: u32, right: bool) -> u64 {
    (u64::from(v.0) << 32) | (u64::from(depth) << 1) | u64::from(right)
}

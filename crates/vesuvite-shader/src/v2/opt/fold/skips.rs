use super::*;
use crate::v2::contracts::RELEASED;

mod reads_back;
pub(super) use reads_back::ReadsBackScratch;
use reads_back::diverging_phis_with;

pub(super) struct Skips {
    pub(super) reads: Option<Box<SkipReads>>,
    pub(super) stale_reads: Option<Box<SkipReads>>,
    pub(super) cached_masks: Option<SelectMasks>,
    pub(super) entry_exec: Option<Option<ValueId>>,
    pub(super) loops: Loops,
    /// Initial CFG reachability superset; flattening only removes edges, so it stays sound across mutations.
    pub(super) cfg_reach: Option<Rc<CfgReach>>,
    pub(super) dom: Option<Rc<Dominance>>,
    pub(super) dom_stale: bool,
    pub(super) masks_narrowed: bool,
    pub(super) cyclic: Option<Rc<[bool]>>,
    pub(super) preds: Vec<Vec<EdgeId>>,
    pub(super) owner: Vec<usize>,
    pub(super) stamp: Vec<u32>,
    pub(super) mark: u32,
    /// Blocks from which some path reaches a barrier; flattening only removes edges, so it stays conservative.
    pub(super) reaches_barrier: Vec<bool>,
    pub(super) initial_users: Option<Rc<Users>>,
    pub(super) initial_sole: Option<Vec<Option<EdgeId>>>,
    pub(super) initial_skips: Option<SkipEdges>,
    pub(super) initial_r4: Option<Rule4Scratch>,
    pub(super) ne_cache: Option<NonemptyCache>,
    pub(super) users_pool: Option<Users>,
    pub(super) users_scratch: UsersScratch,
    pub(super) subsets_scratch: SubsetsScratch,
    pub(super) rb_scratch: ReadsBackScratch,
    pub(super) topo_index: Vec<usize>,
    pub(super) topo_indegree: Vec<usize>,
    pub(super) topo_ready: Vec<usize>,
}

pub(super) fn is_barrier(m: &Module, id: ValueId) -> bool {
    matches!(&m.values[id.index()].op, Op::Io(io) if matches!(io.op, IoOp::Barrier { .. }))
}

impl Skips {
    #[cfg(test)]
    pub(super) fn of(m: &Module) -> Self {
        Self::of_with_cfg(m, CfgReach::of(m), None, None)
    }

    pub(super) fn of_with_tree(m: &Module, tree: &Tree) -> Self {
        Self::of_with_cfg(m, tree.cfg_reach(m), Some(tree.dom.clone()), Some(tree.cyclic_rc(m)))
    }

    pub(super) fn for_branch_reads(
        m: &Module,
        cfg_reach: Option<Rc<CfgReach>>,
        place_blocks: Option<Rc<Vec<usize>>>,
    ) -> Self {
        let mut preds = vec![Vec::new(); m.blocks.len()];
        for (b, blk) in m.blocks.iter().enumerate() {
            for (successor, e) in blk.terminator.edges().enumerate() {
                preds[e.to.0].push(EdgeId { from: BlockId(b), successor });
            }
        }
        let owner = match place_blocks {
            Some(pb) if pb.len() == m.values.len() => (*pb).clone(),
            _ => value_blocks(m),
        };
        Self {
            reads: None,
            stale_reads: None,
            cached_masks: None,
            entry_exec: None,
            loops: Loops::with_cfg_reach(cfg_reach.clone()),
            cfg_reach,
            dom: None,
            dom_stale: false,
            masks_narrowed: false,
            cyclic: None,
            preds,
            owner,
            stamp: vec![0; m.blocks.len()],
            mark: 0,
            reaches_barrier: Vec::new(),
            initial_users: None,
            initial_sole: None,
            initial_skips: None,
            initial_r4: None,
            ne_cache: None,
            users_pool: None,
            users_scratch: UsersScratch::default(),
            subsets_scratch: SubsetsScratch::default(),
            rb_scratch: ReadsBackScratch::default(),
            topo_index: Vec::new(),
            topo_indegree: Vec::new(),
            topo_ready: Vec::new(),
        }
    }

    pub(super) fn of_with_cfg(
        m: &Module,
        cfg_reach: Option<Rc<CfgReach>>,
        dom: Option<Rc<Dominance>>,
        cyclic: Option<Rc<[bool]>>,
    ) -> Self {
        let mut preds = vec![Vec::new(); m.blocks.len()];
        for (b, blk) in m.blocks.iter().enumerate() {
            for (successor, e) in blk.terminator.edges().enumerate() {
                preds[e.to.0].push(EdgeId { from: BlockId(b), successor });
            }
        }
        let mut owner = vec![usize::MAX; m.values.len()];
        for (b, blk) in m.blocks.iter().enumerate() {
            for &id in &blk.instructions {
                owner[id.index()] = b;
            }
        }
        let mut reaches_barrier: Vec<bool> =
            m.blocks.iter().map(|blk| blk.instructions.iter().any(|&id| is_barrier(m, id))).collect();
        let mut work: Vec<usize> = (0..m.blocks.len()).filter(|&b| reaches_barrier[b]).collect();
        while let Some(b) = work.pop() {
            for p in &preds[b] {
                if !std::mem::replace(&mut reaches_barrier[p.from.0], true) {
                    work.push(p.from.0);
                }
            }
        }
        let loops = match &dom {
            Some(d) => Loops::with_dom_and_cfg(d.clone(), cfg_reach.clone()),
            None => Loops::with_cfg_reach(cfg_reach.clone()),
        };
        Self {
            reads: None,
            stale_reads: None,
            cached_masks: None,
            entry_exec: None,
            loops,
            cfg_reach,
            dom,
            dom_stale: false,
            masks_narrowed: false,
            cyclic,
            preds,
            owner,
            stamp: vec![0; m.blocks.len()],
            mark: 0,
            reaches_barrier,
            initial_users: None,
            initial_sole: None,
            initial_skips: None,
            initial_r4: None,
            ne_cache: None,
            users_pool: None,
            users_scratch: UsersScratch::default(),
            subsets_scratch: SubsetsScratch::default(),
            rb_scratch: ReadsBackScratch::default(),
            topo_index: Vec::new(),
            topo_indegree: Vec::new(),
            topo_ready: Vec::new(),
        }
    }

    /// Innermost first, so an outer skip sees its inner ones already flattened.
    pub(super) fn walk(&mut self, m: &mut Module, nodes: &mut Vec<StructuredNode>) -> bool {
        let mut changed = false;
        let mut i = 0;
        while i < nodes.len() {
            match &mut nodes[i] {
                StructuredNode::If { yes, no, .. } => {
                    changed |= self.walk(m, yes);
                    changed |= self.walk(m, no);
                }
                StructuredNode::Switch { arms, .. } => {
                    for a in arms {
                        changed |= self.walk(m, a);
                    }
                }
                StructuredNode::Loop { body, exit, .. } => {
                    changed |= self.walk(m, body);
                    changed |= self.walk(m, exit);
                }
                _ => {}
            }
            let flat = match &nodes[i] {
                StructuredNode::If { header, yes, no, merge } if no.is_empty() => {
                    self.flatten(m, header.0, merge.0, yes)
                }
                _ => false,
            };
            if !flat {
                i += 1;
                continue;
            }
            let StructuredNode::If { header, yes, .. } =
                std::mem::replace(&mut nodes[i], StructuredNode::Block(BlockId(usize::MAX)))
            else {
                unreachable!()
            };
            nodes[i] = StructuredNode::Block(header);
            let n = yes.len();
            nodes.splice(i + 1..i + 1, yes);
            i += 1 + n;
            changed = true;
        }
        changed
    }

    pub(super) fn inside(&self, v: ValueId, mark: u32) -> bool {
        self.owner.get(v.index()).is_some_and(|&b| b != usize::MAX && self.stamp[b] == mark)
    }

    fn reset_narrowed_loops(&mut self) {
        if let Some(reads) = self.reads.take().or_else(|| self.stale_reads.take()) {
            self.recycle_reads(reads);
        } else {
            self.loops = match &self.dom {
                Some(d) if !self.dom_stale => Loops::with_dom_and_cfg(d.clone(), self.cfg_reach.clone()),
                _ => Loops::with_cfg_reach(self.cfg_reach.clone()),
            };
        }
        self.masks_narrowed = false;
    }

    /// Prove the skip of header `h` elidable and, if so, turn it into a jump into the region.
    pub(super) fn flatten(&mut self, m: &mut Module, h: usize, merge: usize, yes: &[StructuredNode]) -> bool {
        let Terminator::If { condition, yes: into, no: skip } = m.blocks[h].terminator else {
            return false;
        };
        let Op::Mask(MaskOp::Any, args) = &m.values[condition.index()].op else {
            return false;
        };
        let Some(&x) = args.as_slice().first() else {
            return false;
        };
        if skip.to.0 != merge || into.to.0 == merge {
            return false;
        }
        let Some(order) = self.region(m, h, merge, &[yes], true) else {
            return false;
        };
        if RELEASED.keep_skips && {
            let in_loop = self.cyclic.get_or_insert_with(|| Rc::from(super::super::cyclic_blocks(m)))[h];
            skip_cost::worth_a_branch(m, &order, in_loop)
        } {
            return false;
        }
        let sub = subsets_with_scratch(m, h, &order, x, &mut self.subsets_scratch);
        if !self.bounded_loops(m, yes, &sub) {
            return false;
        }
        let barriers = !self.reaches_barrier[merge];
        let mut used_implies_false = false;
        let mut diverging = {
            let loops = self
                .reads
                .as_ref()
                .or(self.stale_reads.as_ref())
                .map_or(&self.loops, |r| &r.place.loops);
            diverging_phis_with(
                m,
                loops,
                &self.owner,
                &self.stamp,
                self.mark,
                h,
                &order,
                merge,
                &sub,
                barriers,
                &mut self.rb_scratch,
                &mut used_implies_false,
            )
        };
        if diverging.is_none() {
            if used_implies_false && self.masks_narrowed {
                self.reset_narrowed_loops();
                used_implies_false = false;
                diverging = diverging_phis_with(
                    m,
                    &self.loops,
                    &self.owner,
                    &self.stamp,
                    self.mark,
                    h,
                    &order,
                    merge,
                    &sub,
                    barriers,
                    &mut self.rb_scratch,
                    &mut used_implies_false,
                );
            }
            if diverging.is_none() {
                return false;
            }
        }
        let diverging = diverging.expect("checked");
        if !diverging.is_empty() {
            let was_narrowed = self.masks_narrowed;
            if !self.read_within(m, &diverging, x) {
                if was_narrowed && used_implies_false {
                    let mut unused = false;
                    let fresh_div = {
                        let loops = self.reads.as_ref().map_or(&self.loops, |r| &r.place.loops);
                        diverging_phis_with(
                            m,
                            loops,
                            &self.owner,
                            &self.stamp,
                            self.mark,
                            h,
                            &order,
                            merge,
                            &sub,
                            barriers,
                            &mut self.rb_scratch,
                            &mut unused,
                        )
                    };
                    let Some(diverging2) = fresh_div else {
                        return false;
                    };
                    if !diverging2.is_empty()
                        && (diverging2.len() >= diverging.len() || !self.read_within(m, &diverging2, x))
                    {
                        return false;
                    }
                } else {
                    return false;
                }
            }
        }
        self.initial_sole = None;
        self.initial_skips = None;
        let added_values = self.first_lane_fallbacks(m, &order, &sub);
        self.dom_stale = true;
        let skipped = EdgeId { from: BlockId(h), successor: 1 };
        m.blocks[h].terminator = Terminator::Jump(into);
        let mut narrowed_mask_phi = false;
        for &id in &m.blocks[merge].instructions {
            let ty = m.values[id.index()].ty;
            match &mut m.values[id.index()].op {
                Op::Phi(arms) => {
                    let before = arms.len();
                    arms.retain(|(e, _)| *e != skipped);
                    if arms.len() != before && matches!(ty, Ty::Mask | Ty::BOOL) {
                        narrowed_mask_phi = true;
                    }
                }
                _ => break,
            }
        }
        self.preds[merge].retain(|e| *e != skipped);
        if let Some(ne) = &mut self.ne_cache {
            ne.invalidate_cfg();
        }
        if added_values {
            if let Some(reads) = self.reads.take().or_else(|| self.stale_reads.take()) {
                self.recycle_reads(reads);
            } else {
                self.loops = Loops::with_cfg_reach(self.cfg_reach.clone());
            }
            self.masks_narrowed = false;
        } else {
            if let Some(reads) = self.reads.take() {
                self.stale_reads = Some(reads);
            }
            if let Some(stale) = self.stale_reads.as_mut() {
                invalidate_verdicts(&mut stale.scratch);
            }
            if narrowed_mask_phi {
                self.masks_narrowed = true;
            }
        }
        if let Some(u) = self.initial_users.take()
            && let Ok(owned) = Rc::try_unwrap(u)
        {
            self.users_pool = Some(owned);
        }
        true
    }

    fn wave_nonempty_fallback(&mut self, m: &Module, g: ValueId, b: usize) -> bool {
        if b < m.blocks.len() && ne_launch_set(m, g) {
            return true;
        }
        if self.masks_narrowed {
            self.reset_narrowed_loops();
        }
        if self.dom_stale || self.dom.is_none() {
            self.dom = Some(Rc::new(Dominance::forward(m)));
            self.dom_stale = false;
        }
        let dom = self.dom.as_ref().expect("dom initialized").clone();
        let cyclic = self
            .cyclic
            .get_or_insert_with(|| Rc::from(super::super::cyclic_blocks(m)))
            .clone();
        let cache = self.ne_cache.take().unwrap_or_default();
        let loops = self
            .reads
            .as_ref()
            .or(self.stale_reads.as_ref())
            .map_or(&self.loops, |r| &r.place.loops);
        let mut proof = NonemptyProof::from_cache(m, &dom, &cyclic, loops, cache);
        let ok = proof.wave_nonempty_cached(g, b);
        self.ne_cache = Some(proof.into_cache());
        ok
    }

    /// The inert region `order` runs on an empty `x` too, where nothing observes it, so each `Read(v, Select(Any(g),
    /// FindLsb(g), k))` in it may read `FindLsb(EntryExec)` instead of `k`: a lane the host always runs. That needs `g`
    /// to be `x`, or within `x` (`sub`) and never empty where the read runs on a nonempty `x`, so `k` was never read.
    pub(super) fn first_lane_fallbacks(&mut self, m: &mut Module, order: &[usize], sub: &Subsets) -> bool {
        let x = sub.x;
        let Some(entry) = *self.entry_exec.get_or_insert_with(|| {
            m.values.iter().position(|v| matches!(v.op, Op::EntryExec)).map(|i| ValueId(i as u32))
        }) else {
            return false;
        };
        let mut changed = false;
        for &b in order {
            let mut i = 0;
            while let Some(&id) = m.blocks[b].instructions.get(i) {
                i += 1;
                let Op::Lane(LaneOp::Read, a) = &m.values[id.index()].op else {
                    continue;
                };
                let &[v, lane] = a.as_slice() else {
                    continue;
                };
                let mask_of = |y: ValueId, want: MaskOp| match &m.values[y.index()].op {
                    Op::Mask(op, a) if *op == want => a.as_slice().first().copied(),
                    _ => None,
                };
                let (offset, ty) = (m.values[lane.index()].offset, m.values[lane.index()].ty);
                let Op::Select { condition, yes, no } = m.values[lane.index()].op else {
                    continue;
                };
                let Some(g) = mask_of(condition, MaskOp::Any) else {
                    continue;
                };
                if mask_of(yes, MaskOp::FindLsb) != Some(g) || mask_of(no, MaskOp::FindLsb) == Some(entry) {
                    continue;
                }
                let first = g == x || (sub.contains(&g) && self.wave_nonempty_fallback(m, g, b));
                if !first {
                    continue;
                }
                let first = super::super::push(m, offset, ty, Op::Mask(MaskOp::FindLsb, Args::new(&[entry])));
                let sel = super::super::push(m, offset, ty, Op::Select { condition, yes, no: first });
                m.blocks[b].instructions.splice(i - 1..i - 1, [first, sel]);
                i += 2;
                m.values[id.index()].op = Op::Lane(LaneOp::Read, Args::new(&[v, sel]));
                self.owner.resize(m.values.len(), b);
                changed = true;
            }
        }
        changed
    }

    /// The blocks of header `h`'s structured arms in topological order (back edges aside), when each is entered only
    /// from `h` or the region and leaves only into the region or to `merge`, loops only where `loops` admits them (the
    /// caller proves them bounded); the region stays stamped with `self.mark`.
    pub(super) fn region(&mut self, m: &Module, h: usize, merge: usize, arms: &[&[StructuredNode]], loops: bool) -> Option<Vec<usize>> {
        let mut region = Vec::new();
        let depth = loops.then_some(0);
        if !arms.iter().all(|a| tree_blocks(a, &mut region, depth)) || region.is_empty() {
            return None;
        }
        self.mark = self.mark.wrapping_add(1);
        if self.mark == 0 {
            self.stamp.fill(0);
            self.mark = 1;
        }
        let mark = self.mark;
        for &b in &region {
            self.stamp[b] = mark;
        }
        let block_in = |stamp: &[u32], b: usize| stamp[b] == mark;
        let leaves = |stamp: &[u32], b: usize| m.blocks[b].terminator.edges().all(|e| e.to.0 == merge || block_in(stamp, e.to.0));
        if block_in(&self.stamp, h) || block_in(&self.stamp, merge) || !leaves(&self.stamp, h) {
            return None;
        }
        self.topo_indegree.clear();
        self.topo_indegree.resize(region.len(), 0);
        for (k, &b) in region.iter().enumerate() {
            let shaped = match m.blocks[b].terminator {
                Terminator::Jump(_) | Terminator::If { .. } | Terminator::Switch { .. } => true,
                Terminator::Break(_) | Terminator::Continue(_) => loops,
                Terminator::Return => false,
            };
            let preds = &self.preds[b];
            if !shaped
                || !leaves(&self.stamp, b)
                || preds.is_empty()
                || !preds.iter().all(|p| p.from.0 == h || block_in(&self.stamp, p.from.0))
            {
                return None;
            }
            self.topo_indegree[k] = preds.iter().filter(|p| p.from.0 != h && !back_edge(m, p.from.0)).count();
        }
        if region.len() == 1 {
            return (self.topo_indegree[0] == 0).then_some(region);
        }
        self.topo_ready.clear();
        for (k, &deg) in self.topo_indegree.iter().enumerate() {
            if deg == 0 {
                self.topo_ready.push(k);
            }
        }
        if self.topo_ready.len() != 1 {
            return None;
        }
        let mut order = Vec::with_capacity(region.len());
        if region.len() <= 16 {
            while let Some(k) = self.topo_ready.pop() {
                let b = region[k];
                order.push(b);
                if back_edge(m, b) {
                    continue;
                }
                for e in m.blocks[b].terminator.edges() {
                    if e.to.0 == merge {
                        continue;
                    }
                    let t = region.iter().position(|&rb| rb == e.to.0)?;
                    self.topo_indegree[t] -= 1;
                    if self.topo_indegree[t] == 0 {
                        self.topo_ready.push(t);
                    }
                }
            }
        } else {
            if self.topo_index.len() < m.blocks.len() {
                self.topo_index.resize(m.blocks.len(), 0);
            }
            for (k, &b) in region.iter().enumerate() {
                self.topo_index[b] = k;
            }
            while let Some(k) = self.topo_ready.pop() {
                let b = region[k];
                order.push(b);
                if back_edge(m, b) {
                    continue;
                }
                for e in m.blocks[b].terminator.edges() {
                    let to = e.to.0;
                    if to == merge {
                        continue;
                    }
                    if self.stamp[to] != mark {
                        return None;
                    }
                    let t = self.topo_index[to];
                    self.topo_indegree[t] -= 1;
                    if self.topo_indegree[t] == 0 {
                        self.topo_ready.push(t);
                    }
                }
            }
        }
        (order.len() == region.len()).then_some(order)
    }

    /// With `x` empty, the stamped region `order` of header `h` acts on nothing (a barrier only where `barriers`
    /// allows), `sub` being `subsets` of `x`: the merge's data phis whose arms do not all read back to one value from outside the region.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn diverging_phis(
        &mut self,
        m: &Module,
        loops: &Loops,
        h: usize,
        order: &[usize],
        merge: usize,
        sub: &Subsets,
        barriers: bool,
        used_implies_false: &mut bool,
    ) -> Option<Vec<ValueId>> {
        diverging_phis_with(
            m,
            loops,
            &self.owner,
            &self.stamp,
            self.mark,
            h,
            order,
            merge,
            sub,
            barriers,
            &mut self.rb_scratch,
            used_implies_false,
        )
    }
}

/// Every reader of each of `phis` runs within `x` (Rule 4's walk over a fresh snapshot), so on an empty `x` no lane observes them.
pub(super) struct SkipReads {
    pub(super) users: Rc<Users>,
    pub(super) place: Placement,
    pub(super) masks: SelectMasks,
    pub(super) graph: ReaderGraph,
    pub(super) scratch: WithinScratch,
}

fn invalidate_verdicts(scratch: &mut WithinScratch) {
    if !scratch.verdicts.is_empty() {
        scratch.verdicts.clear();
    }
    scratch.verdict_x = None;
    scratch.verdict_bare = None;
    scratch.verdict_mark = scratch.verdict_mark.wrapping_add(1);
    if scratch.verdict_mark == 0 {
        scratch.verdict_stamp.fill(0);
        scratch.verdict_mark = 1;
    }
}

impl Skips {
    fn recycle_reads(&mut self, reads: Box<SkipReads>) {
        let SkipReads { users, place, masks, graph, scratch } = *reads;
        self.cached_masks = Some(masks);
        let (blocks, _) = place.into_parts();
        self.loops = Loops::with_cfg_reach(self.cfg_reach.clone());
        if let Ok(owned) = Rc::try_unwrap(users) {
            self.users_pool = Some(owned);
        }
        let mut r4 = self.initial_r4.take().unwrap_or_default();
        if let Ok(b) = Rc::try_unwrap(blocks) {
            r4.blocks = b;
        }
        r4.wide = graph.wide;
        r4.fails = graph.fails;
        r4.u_kind = graph.u_kind;
        r4.reaches_exec = graph.reaches_exec;
        r4.within = scratch;
        self.initial_r4 = Some(r4);
    }

    fn run_within(m: &Module, snapshot: Box<SkipReads>, phis: &[ValueId], x: ValueId) -> (bool, Box<SkipReads>) {
        let SkipReads { users, place, masks, graph, scratch } = *snapshot;
        let mut w = Within::from_graph_with_scratch(m, &users, &place, &masks, graph, BranchReads::default(), scratch);
        let proved = phis.iter().all(|&p| readers_within(&mut w, p, x));
        let (graph, scratch) = w.into_graph_and_scratch();
        (proved, Box::new(SkipReads { users, place, masks, graph, scratch }))
    }

    fn build_reads(&mut self, m: &Module) -> Box<SkipReads> {
        let users = self.initial_users.take().unwrap_or_else(|| {
            let mut u = self.users_pool.take().unwrap_or_default();
            u.rebuild(m, &mut self.users_scratch);
            Rc::new(u)
        });
        let n = m.values.len();
        let need_fresh_dom = self.dom_stale || self.dom.is_none();
        if need_fresh_dom {
            self.dom = Some(Rc::new(Dominance::forward(m)));
            self.dom_stale = false;
        }
        let dom = self.dom.as_ref().expect("dom initialized").clone();
        if self.masks_narrowed || need_fresh_dom {
            self.loops = Loops::with_dom_and_cfg(dom.clone(), self.cfg_reach.clone());
            self.masks_narrowed = false;
        }
        let loops = std::mem::take(&mut self.loops);
        let _ = loops.dom.set(dom.clone());
        let (mut r4, place) = match self.initial_r4.take() {
            Some(mut r4) => {
                let blocks = match loops.blocks_rc().filter(|b| b.len() == n) {
                    Some(existing) => existing,
                    None => {
                        r4.blocks.clear();
                        r4.blocks.resize(n, usize::MAX);
                        for (b, blk) in m.blocks.iter().enumerate() {
                            for &id in &blk.instructions {
                                r4.blocks[id.index()] = b;
                            }
                        }
                        Rc::new(std::mem::take(&mut r4.blocks))
                    }
                };
                loops.set_blocks(blocks.clone());
                let place = Placement::with_block_dom_loops(blocks, dom, loops);
                (r4, place)
            }
            None => (Rule4Scratch::default(), Placement::with_dom_and_loops(m, dom, loops)),
        };
        let cyclic: Rc<[bool]> = self.cyclic.clone().unwrap_or_else(|| {
            let c: Rc<[bool]> = Rc::from(super::super::cyclic_blocks(m));
            self.cyclic = Some(c.clone());
            c
        });
        let into = self.initial_sole.take().unwrap_or_else(|| sole_entries(m, &place));
        let skips = self.initial_skips.take().unwrap_or_else(|| SkipEdges::of(m));
        must_fail_and_kinds_into(m, &users, &BranchReads::default(), &mut r4.fails, &mut r4.u_kind, &mut r4.fail_work);
        let (entry_exec, full_mask) = compute_reaches_exec_into(
            m,
            &skips,
            &r4.u_kind,
            &r4.fails,
            &mut r4.reaches_exec,
            &mut r4.fail_work,
        );
        r4.wide.reset(n);
        r4.within.reset(n);
        let graph = ReaderGraph {
            cyclic,
            into,
            skips,
            wide: std::mem::take(&mut r4.wide),
            fails: std::mem::take(&mut r4.fails),
            u_kind: std::mem::take(&mut r4.u_kind),
            reaches_exec: std::mem::take(&mut r4.reaches_exec),
            entry_exec,
            full_mask,
        };
        let scratch = std::mem::take(&mut r4.within);
        self.initial_r4 = Some(r4);
        let masks = self.cached_masks.take().unwrap_or_else(|| SelectMasks::of(m));
        Box::new(SkipReads { users, place, masks, graph, scratch })
    }

    // Reuses exact snapshots across rejections and conservative stale snapshots across non-mask flattens, rebuilding only on a stale miss.
    pub(super) fn read_within(&mut self, m: &Module, phis: &[ValueId], x: ValueId) -> bool {
        debug_assert!(m.regions.is_empty(), "the skip walk owns the region tree");
        if let Some(snapshot) = self.reads.take() {
            let (proved, snapshot) = Self::run_within(m, snapshot, phis, x);
            self.reads = Some(snapshot);
            return proved;
        }
        if let Some(stale) = self.stale_reads.take() {
            let (proved, stale) = Self::run_within(m, stale, phis, x);
            if proved {
                self.stale_reads = Some(stale);
                return true;
            }
            self.recycle_reads(stale);
        }
        let fresh = self.build_reads(m);
        let (proved, fresh) = Self::run_within(m, fresh, phis, x);
        self.reads = Some(fresh);
        proved
    }
}

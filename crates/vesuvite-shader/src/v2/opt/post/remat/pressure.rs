use super::effect_chain::is_const_composite;
use super::{PinnedSet, RematConfig};
use crate::v2::cfg::{Dominance, Terminator};
use crate::v2::host::{HostModule, InputRows};
use crate::v2::ir::{DescriptorArm, FxMap, FxSet, Module, Op, Ty, Value, ValueId};
use crate::v2::opt::post::PostCtx;
use crate::v2::opt::post::cse_hoist::uniformity::compute_uniformity;
use crate::v2::opt::post::live_slots::{LiveSlots, has_bit};
use std::cell::OnceCell;
use std::rc::Rc;

#[derive(Clone, Default)]
pub(super) enum UseBlocks {
    #[default]
    Empty,
    One(u32),
    Two(u32, u32),
    Many(Vec<u32>),
}

impl UseBlocks {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::Many(v) => v.is_empty(),
            Self::One(_) | Self::Two(_, _) => false,
        }
    }

    #[inline]
    pub(super) fn contains(&self, b: usize) -> bool {
        let b = b as u32;
        match self {
            Self::Empty => false,
            Self::One(a) => *a == b,
            Self::Two(a, c) => *a == b || *c == b,
            Self::Many(v) => v.contains(&b),
        }
    }

    #[inline]
    pub(super) fn push_if_last_ne(&mut self, b: usize) {
        let b = b as u32;
        match self {
            Self::Empty => *self = Self::One(b),
            Self::One(a) => {
                if *a != b {
                    *self = Self::Two(*a, b);
                }
            }
            Self::Two(a, c) => {
                if *c != b {
                    *self = Self::Many(vec![*a, *c, b]);
                }
            }
            Self::Many(v) => {
                if v.last().copied() != Some(b) {
                    v.push(b);
                }
            }
        }
    }

    #[inline]
    pub(super) fn push_unique(&mut self, b: usize) {
        if self.contains(b) {
            return;
        }
        let b = b as u32;
        match self {
            Self::Empty => *self = Self::One(b),
            Self::One(a) => *self = Self::Two(*a, b),
            Self::Two(a, c) => *self = Self::Many(vec![*a, *c, b]),
            Self::Many(v) => v.push(b),
        }
    }

    #[inline]
    pub(super) fn remove(&mut self, b: usize) {
        let b = b as u32;
        match self {
            Self::Empty => {}
            Self::One(a) => {
                if *a == b {
                    *self = Self::Empty;
                }
            }
            Self::Two(a, c) => {
                if *a == b {
                    *self = Self::One(*c);
                } else if *c == b {
                    *self = Self::One(*a);
                }
            }
            Self::Many(v) => {
                v.retain(|&x| x != b);
                if v.is_empty() {
                    *self = Self::Empty;
                }
            }
        }
    }

    #[inline]
    pub(super) fn for_each(&self, mut f: impl FnMut(usize)) {
        match self {
            Self::Empty => {}
            Self::One(a) => f(*a as usize),
            Self::Two(a, c) => {
                f(*a as usize);
                f(*c as usize);
            }
            Self::Many(v) => {
                for &x in v {
                    f(x as usize);
                }
            }
        }
    }

    pub(super) fn lca_dominator(&self, dom: &Dominance) -> Option<usize> {
        let mut acc: Option<usize> = None;
        let mut ok = true;
        self.for_each(|b| {
            if !ok {
                return;
            }
            if !dom.reachable(b) {
                ok = false;
                return;
            }
            acc = Some(match acc {
                None => b,
                Some(mut cur) => {
                    while !dom.dominates(cur, b) {
                        let Some(p) = dom.idom(cur) else {
                            ok = false;
                            return;
                        };
                        cur = p;
                    }
                    cur
                }
            });
        });
        ok.then_some(acc).flatten()
    }
}

pub(in crate::v2::opt::post) struct CfgLoops {
    pub loop_depth: Vec<u32>,
    pub inner_loop: Vec<Option<usize>>,
    pub block_loops: Vec<Vec<usize>>,
    pub loop_preheader: FxMap<usize, Option<usize>>,
}

impl CfgLoops {
    fn compute(m: &Module, dom: &Dominance, rpo_blocks: &[usize], preds: &[Vec<usize>]) -> Self {
        let n_blocks = m.blocks.len();
        let mut loop_bodies: FxMap<usize, FxSet<usize>> = FxMap::default();
        let mut work = Vec::new();
        for &s in rpo_blocks {
            for e in m.blocks[s].terminator.edges() {
                let h = e.to.0;
                if !dom.dominates(h, s) {
                    continue;
                }
                let body = loop_bodies.entry(h).or_insert_with(|| [h].into_iter().collect());
                work.clear();
                work.push(s);
                while let Some(x) = work.pop() {
                    if body.insert(x) {
                        work.extend(preds[x].iter().copied().filter(|&p| dom.reachable(p)));
                    }
                }
            }
        }

        let mut loop_depth = vec![0u32; n_blocks];
        let mut block_loops = vec![Vec::new(); n_blocks];
        let mut best_loop: Vec<Option<(usize, usize)>> = vec![None; n_blocks];
        for (&h, body) in &loop_bodies {
            let rank = (body.len(), h);
            for &b in body {
                loop_depth[b] = loop_depth[b].saturating_add(1);
                block_loops[b].push(h);
                if best_loop[b].is_none_or(|cur| rank < cur) {
                    best_loop[b] = Some(rank);
                }
            }
        }
        let inner_loop: Vec<Option<usize>> = best_loop.into_iter().map(|b| b.map(|(_, h)| h)).collect();

        let mut loop_preheader: FxMap<usize, Option<usize>> = FxMap::default();
        for (&header, body) in &loop_bodies {
            let mut outside_pred = None;
            let mut multi = false;
            for &p in &preds[header] {
                if !body.contains(&p) && dom.reachable(p) {
                    if outside_pred.is_some() {
                        multi = true;
                        break;
                    }
                    outside_pred = Some(p);
                }
            }
            let pre = if !multi
                && let Some(p) = outside_pred
                && matches!(m.blocks[p].terminator, Terminator::Jump(j) if j.to.0 == header)
                && loop_depth[p] < loop_depth[header]
            {
                Some(p)
            } else {
                dom.idom(header).filter(|&d| loop_depth[d] < loop_depth[header])
            };
            loop_preheader.insert(header, pre);
        }

        Self { loop_depth, inner_loop, block_loops, loop_preheader }
    }
}

pub(in crate::v2::opt::post) struct CfgAnalysis {
    pub preds: Vec<Vec<usize>>,
    pub rpo_blocks: Vec<usize>,
    loops: OnceCell<CfgLoops>,
}

impl CfgAnalysis {
    pub(in crate::v2::opt::post) fn compute_base(m: &Module, dom: &Dominance) -> Self {
        let n_blocks = m.blocks.len();
        let mut rpo_blocks: Vec<usize> = (0..n_blocks).filter(|&b| dom.reachable(b)).collect();
        rpo_blocks.sort_unstable_by_key(|&b| dom.rpo(b));

        let mut preds = vec![Vec::new(); n_blocks];
        for &b in &rpo_blocks {
            for e in m.blocks[b].terminator.edges() {
                let to = e.to.0;
                if to < n_blocks && preds[to].last().copied() != Some(b) {
                    preds[to].push(b);
                }
            }
        }

        Self { preds, rpo_blocks, loops: OnceCell::new() }
    }

    pub(in crate::v2::opt::post) fn ensure_loops(&self, m: &Module, dom: &Dominance) -> &CfgLoops {
        self.loops.get_or_init(|| CfgLoops::compute(m, dom, &self.rpo_blocks, &self.preds))
    }

    #[inline]
    pub(in crate::v2::opt::post) fn loops(&self) -> &CfgLoops {
        self.loops.get().expect("CfgAnalysis::ensure_loops must run before loop queries")
    }

    #[cfg(test)]
    pub(super) fn compute(m: &Module, dom: &Dominance) -> Self {
        let cfg = Self::compute_base(m, dom);
        cfg.ensure_loops(m, dom);
        cfg
    }
}

pub(super) struct PressureState {
    pub cfg: Rc<CfgAnalysis>,
    /// Non-phi inputs at the analysis; until a value is added or rewritten only their effect tokens go stale.
    pub inputs: InputRows,
    pub def_block: Vec<Option<usize>>,
    pub def_pos: Vec<u32>,
    pub dwords: Vec<u32>,
    pub uniform: Vec<bool>,
    pub use_count: Vec<u32>,
    pub used_by_term_or_phi_out: Vec<bool>,
    pub cross_block: Vec<bool>,
    pub val_slot: Vec<u32>,
    pub words: usize,
    pub live_in: Vec<u64>,
    pub peak_total: Vec<u32>,
    pub peak_varying: Vec<u32>,
    pub hot_block: Vec<bool>,
    pub hot_blocks: Vec<usize>,
    pub hot_live_in_or: Vec<u64>,
    pub hot_lca: Vec<u32>,
    pub global_peak_total: u32,
    pub global_peak_varying: u32,
    pub has_mem: bool,
}

impl PressureState {
    #[cfg(test)]
    pub(super) fn analyze(
        host: &HostModule,
        ctx: &PostCtx<'_>,
        dom: &Dominance,
        cfg: RematConfig,
    ) -> Self {
        let cfg_cache = Rc::new(CfgAnalysis::compute(&host.module, dom));
        Self::analyze_with_cfg(host, ctx, dom, cfg_cache, cfg)
    }

    pub(super) fn analyze_with_cfg(
        host: &HostModule,
        ctx: &PostCtx<'_>,
        dom: &Dominance,
        cfg_cache: Rc<CfgAnalysis>,
        cfg: RematConfig,
    ) -> Self {
        let m = &host.module;
        let n_vals = m.values.len();
        let n_blocks = m.blocks.len();
        let rpo_blocks = cfg_cache.rpo_blocks.as_slice();

        let mut def_block = vec![None; n_vals];
        let mut def_pos = vec![0u32; n_vals];
        let mut has_mem = false;
        for &b in rpo_blocks {
            for (pos, &id) in m.blocks[b].instructions.iter().enumerate() {
                if id.index() < n_vals {
                    def_block[id.index()] = Some(b);
                    def_pos[id.index()] = pos as u32;
                    has_mem |= matches!(m.values[id.index()].op, Op::Mem(_));
                }
            }
        }

        let dwords: Vec<u32> = (0..n_vals).map(|i| value_dwords(m, ValueId(i as u32))).collect();
        let uniform = compute_uniformity(host, ctx, rpo_blocks);

        let mut use_count = vec![0u32; n_vals];
        let mut used_by_term_or_phi_out = vec![false; n_vals];
        let mut cross_block = vec![false; n_vals];
        let mut live = LiveSlots::new(n_vals);
        let mut phi_out: Vec<Vec<u32>> = vec![Vec::new(); n_blocks];
        let paired = !host.half_origin.is_empty() && !host.lowering_meta.single_owner_values;
        let inputs = InputRows::past_phis(host, paired);

        {
            let mut record_cross_use = |use_block: usize, u: ValueId| {
                let ui = u.index();
                cross_block[ui] = true;
                if dwords[ui] == 0 {
                    return;
                }
                if let Some(db) = def_block[ui] {
                    live.read(u, db, use_block);
                }
            };

            for &b in rpo_blocks {
                let blk = &m.blocks[b];
                for &id in &blk.instructions {
                    let v = &m.values[id.index()];
                    match &v.op {
                        Op::Phi(arms) => {
                            for &(edge, arm) in arms {
                                let from = edge.from.0;
                                if from < n_blocks && dom.reachable(from) {
                                    let ui = arm.index();
                                    use_count[ui] = use_count[ui].saturating_add(1);
                                    if def_block[ui] == Some(from) {
                                        used_by_term_or_phi_out[ui] = true;
                                    }
                                    if dwords[ui] > 0 && def_block[ui].is_some() {
                                        let po = &mut phi_out[from];
                                        if po.last().copied() != Some(ui as u32) {
                                            po.push(ui as u32);
                                        }
                                    }
                                    record_cross_use(from, arm);
                                }
                            }
                        }
                        Op::DescriptorPhi(arms) => {
                            for (edge, arm) in arms {
                                if let DescriptorArm::Bound(val) = *arm {
                                    let from = edge.from.0;
                                    if from < n_blocks && dom.reachable(from) {
                                        let ui = val.index();
                                        use_count[ui] = use_count[ui].saturating_add(1);
                                        if def_block[ui] == Some(from) {
                                            used_by_term_or_phi_out[ui] = true;
                                        }
                                        if dwords[ui] > 0 && def_block[ui].is_some() {
                                            let po = &mut phi_out[from];
                                            if po.last().copied() != Some(ui as u32) {
                                                po.push(ui as u32);
                                            }
                                        }
                                        record_cross_use(from, val);
                                    }
                                }
                            }
                        }
                        _ => {
                            inputs.row(id).iter().for_each(|&u| {
                                let ui = u.index();
                                use_count[ui] = use_count[ui].saturating_add(1);
                                if def_block[ui] != Some(b) {
                                    record_cross_use(b, u);
                                }
                            });
                        }
                    }
                }
                for_each_term_use(&blk.terminator, |u| {
                    let ui = u.index();
                    use_count[ui] = use_count[ui].saturating_add(1);
                    if def_block[ui] == Some(b) {
                        used_by_term_or_phi_out[ui] = true;
                    } else {
                        record_cross_use(b, u);
                    }
                });
                let ex = blk.exec.0.index();
                use_count[ex] = use_count[ex].saturating_add(1);
                if def_block[ex] == Some(b) {
                    used_by_term_or_phi_out[ex] = true;
                } else {
                    record_cross_use(b, blk.exec.0);
                }
            }
        }

        live.solve(m, rpo_blocks, &dwords, &uniform);

        let mut peak_total = vec![0u32; n_blocks];
        let mut peak_varying = vec![0u32; n_blocks];
        let mut hot_block = vec![false; n_blocks];
        let mut hot_blocks = Vec::new();
        let mut global_peak_total = 0u32;
        let mut global_peak_varying = 0u32;

        let mut stamp = vec![0u32; n_vals];
        let mut mark = 0u32;
        let mut out = Vec::new();
        for &b in rpo_blocks {
            mark = mark.wrapping_add(1);
            if mark == 0 {
                stamp.fill(0);
                mark = 1;
            }
            let blk = &m.blocks[b];
            // A value `out` holds is live and counted already, stamped or not.
            live.live_out(m, b, &mut out);
            let (mut cur_t, mut cur_v) = live.total(&out);
            for &vid in &phi_out[b] {
                let vid = vid as usize;
                if stamp[vid] != mark && !live.has(&out, ValueId(vid as u32)) {
                    stamp[vid] = mark;
                    let dw = dwords[vid];
                    cur_t = cur_t.saturating_add(dw);
                    if !uniform[vid] {
                        cur_v = cur_v.saturating_add(dw);
                    }
                }
            }
            let mut pk_t = cur_t;
            let mut pk_v = cur_v;
            for_each_term_use(&blk.terminator, |u| {
                let ui = u.index();
                let dw = dwords[ui];
                if dw > 0 && stamp[ui] != mark && !live.has(&out, u) {
                    stamp[ui] = mark;
                    cur_t = cur_t.saturating_add(dw);
                    if !uniform[ui] {
                        cur_v = cur_v.saturating_add(dw);
                    }
                }
            });
            pk_t = pk_t.max(cur_t);
            pk_v = pk_v.max(cur_v);

            for &id in blk.instructions.iter().rev() {
                let ii = id.index();
                if stamp[ii] == mark || live.has(&out, id) {
                    stamp[ii] = 0;
                    let dw = dwords[ii];
                    cur_t = cur_t.saturating_sub(dw);
                    if !uniform[ii] {
                        cur_v = cur_v.saturating_sub(dw);
                    }
                }
                for &u in inputs.row(id) {
                    let ui = u.index();
                    let dw = dwords[ui];
                    if dw > 0 && stamp[ui] != mark && !live.has(&out, u) {
                        stamp[ui] = mark;
                        cur_t = cur_t.saturating_add(dw);
                        if !uniform[ui] {
                            cur_v = cur_v.saturating_add(dw);
                        }
                    }
                }
                pk_t = pk_t.max(cur_t);
                pk_v = pk_v.max(cur_v);
            }

            let ex = blk.exec.0.index();
            if def_block[ex] != Some(b) && dwords[ex] > 0 && stamp[ex] != mark && !live.has(&out, blk.exec.0) {
                let dw = dwords[ex];
                cur_t = cur_t.saturating_add(dw);
                if !uniform[ex] {
                    cur_v = cur_v.saturating_add(dw);
                }
                pk_t = pk_t.max(cur_t);
                pk_v = pk_v.max(cur_v);
            }

            peak_total[b] = pk_t;
            peak_varying[b] = pk_v;
            global_peak_total = global_peak_total.max(pk_t);
            global_peak_varying = global_peak_varying.max(pk_v);
            if pk_t > cfg.target_total_dwords || pk_v > cfg.target_varying_dwords {
                hot_block[b] = true;
                hot_blocks.push(b);
            }
        }

        let (hot_lca, hot_live_in_or) = live.meet(dom, &hot_blocks);
        let LiveSlots { slot: val_slot, words, live_in, .. } = live;

        Self {
            cfg: cfg_cache,
            inputs,
            def_block,
            def_pos,
            dwords,
            uniform,
            use_count,
            used_by_term_or_phi_out,
            cross_block,
            val_slot,
            words,
            live_in,
            peak_total,
            peak_varying,
            hot_block,
            hot_blocks,
            hot_live_in_or,
            hot_lca,
            global_peak_total,
            global_peak_varying,
            has_mem,
        }
    }

    pub(super) fn build_use_blocks(&self, host: &HostModule, dom: &Dominance) -> Vec<UseBlocks> {
        let m = &host.module;
        let n_vals = m.values.len();
        let n_blocks = m.blocks.len();
        let mut use_blocks = vec![UseBlocks::Empty; n_vals];
        let mut phi_block_uses: Vec<(ValueId, usize)> = Vec::new();
        for &b in &self.cfg.rpo_blocks {
            let blk = &m.blocks[b];
            for &id in &blk.instructions {
                let v = &m.values[id.index()];
                match &v.op {
                    Op::Phi(arms) => {
                        for &(edge, arm) in arms {
                            let from = edge.from.0;
                            if from < n_blocks && dom.reachable(from) && self.dwords[arm.index()] > 0 {
                                phi_block_uses.push((arm, from));
                            }
                        }
                    }
                    Op::DescriptorPhi(arms) => {
                        for (edge, arm) in arms {
                            if let DescriptorArm::Bound(val) = *arm {
                                let from = edge.from.0;
                                if from < n_blocks && dom.reachable(from) && self.dwords[val.index()] > 0 {
                                    phi_block_uses.push((val, from));
                                }
                            }
                        }
                    }
                    _ => {
                        self.inputs.row(id).iter().for_each(|&u| {
                            let ui = u.index();
                            if self.dwords[ui] > 0 {
                                use_blocks[ui].push_if_last_ne(b);
                            }
                        });
                    }
                }
            }
            for_each_term_use(&blk.terminator, |u| {
                let ui = u.index();
                if self.dwords[ui] > 0 {
                    use_blocks[ui].push_if_last_ne(b);
                }
            });
            let ex = blk.exec.0.index();
            if self.dwords[ex] > 0 {
                use_blocks[ex].push_if_last_ne(b);
            }
        }
        for (u, from) in phi_block_uses {
            use_blocks[u.index()].push_unique(from);
        }
        use_blocks
    }

    #[inline]
    pub(super) fn is_hot(&self, cfg: &RematConfig) -> bool {
        self.global_peak_total > cfg.target_total_dwords
            || self.global_peak_varying > cfg.target_varying_dwords
    }

    #[inline]
    pub(super) fn should_clone(&self, cfg: &RematConfig) -> bool {
        self.global_peak_total > cfg.clone_trigger_total_dwords
            || self.global_peak_varying > cfg.clone_trigger_varying_dwords
    }

    #[inline]
    pub(super) fn is_live_in(&self, block: usize, v: ValueId) -> bool {
        let Some(&s) = self.val_slot.get(v.index()).filter(|&&s| s != u32::MAX) else {
            return false;
        };
        if self.words == 0 || block >= self.peak_total.len() {
            return false;
        }
        let base = block * self.words;
        has_bit(&self.live_in[base..base + self.words], s as usize)
    }

    #[inline]
    pub(super) fn is_live_out_to_succ(&self, m: &Module, block: usize, v: ValueId) -> bool {
        let Some(&s) = self.val_slot.get(v.index()).filter(|&&s| s != u32::MAX) else {
            return false;
        };
        if self.words == 0 {
            return false;
        }
        let si = s as usize;
        let words = self.words;
        let n_blocks = self.peak_total.len();
        for e in m.blocks[block].terminator.edges() {
            let succ = e.to.0;
            if succ < n_blocks && has_bit(&self.live_in[succ * words..(succ + 1) * words], si) {
                return true;
            }
        }
        false
    }

    #[inline]
    pub(super) fn is_live_at_any_hot_block(&self, v: ValueId) -> bool {
        let Some(&s) = self.val_slot.get(v.index()).filter(|&&s| s != u32::MAX) else {
            return false;
        };
        has_bit(&self.hot_live_in_or, s as usize)
    }

    pub(super) fn lca_dominator(dom: &Dominance, blocks: &[usize]) -> Option<usize> {
        let (&first, rest) = blocks.split_first()?;
        if !dom.reachable(first) {
            return None;
        }
        let mut acc = first;
        for &b in rest {
            if !dom.reachable(b) {
                return None;
            }
            while !dom.dominates(acc, b) {
                acc = dom.idom(acc)?;
            }
        }
        Some(acc)
    }

    #[inline]
    pub(super) fn same_or_outer_loop(&self, def_b: usize, target: usize) -> bool {
        let loops = self.cfg.loops();
        if loops.loop_depth[target] == 0 {
            return true;
        }
        if loops.loop_depth[target] > loops.loop_depth[def_b] {
            return false;
        }
        let def_loops = &loops.block_loops[def_b];
        loops.block_loops[target].iter().all(|h| def_loops.contains(h))
    }

    pub(super) fn target_for_use_blocks(
        &self,
        dom: &Dominance,
        pinned: &PinnedSet,
        def_b: usize,
        use_blocks: &UseBlocks,
    ) -> Option<usize> {
        let t = use_blocks.lca_dominator(dom)?;
        self.ascend_target(dom, pinned, def_b, t)
    }

    pub(super) fn target_for_uses(
        &self,
        dom: &Dominance,
        pinned: &PinnedSet,
        def_b: usize,
        use_blocks: &[usize],
    ) -> Option<usize> {
        let t = Self::lca_dominator(dom, use_blocks)?;
        self.ascend_target(dom, pinned, def_b, t)
    }

    fn ascend_target(
        &self,
        dom: &Dominance,
        pinned: &PinnedSet,
        def_b: usize,
        mut t: usize,
    ) -> Option<usize> {
        while t != def_b {
            if !dom.dominates(def_b, t) {
                return None;
            }
            if self.same_or_outer_loop(def_b, t) && !pinned.is_block(t) {
                return Some(t);
            }
            t = dom.idom(t)?;
        }
        Some(def_b)
    }

    pub(super) fn place_for_consumer(
        &self,
        dom: &Dominance,
        pinned: &PinnedSet,
        def_b: usize,
        use_b: usize,
    ) -> Option<usize> {
        if use_b == def_b || !dom.dominates(def_b, use_b) {
            return None;
        }
        let loops = self.cfg.loops();
        let mut cur = use_b;
        while cur != def_b {
            if !dom.dominates(def_b, cur) {
                return None;
            }
            if self.same_or_outer_loop(def_b, cur) && !pinned.is_block(cur) {
                return Some(cur);
            }
            if let Some(hdr) = loops.inner_loop[cur]
                && let Some(&Some(pre)) = loops.loop_preheader.get(&hdr)
                && pre != cur
                && dom.dominates(def_b, pre)
                && dom.dominates(pre, cur)
            {
                cur = pre;
                continue;
            }
            cur = dom.idom(cur)?;
        }
        None
    }

    pub(super) fn sink_relieves_hot_block(
        &self,
        dom: &Dominance,
        v: ValueId,
        def_b: usize,
        target: usize,
    ) -> bool {
        if self.hot_blocks.is_empty() {
            return false;
        }
        if self.hot_block[def_b] {
            return true;
        }
        let Some(&s) = self.val_slot.get(v.index()).filter(|&&s| s != u32::MAX) else {
            return false;
        };
        let lca = self.hot_lca[s as usize];
        lca != u32::MAX && !dom.dominates(target, lca as usize)
    }

    pub(super) fn consumer_past_hot(
        &self,
        dom: &Dominance,
        v: ValueId,
        def_b: usize,
        u_blk: usize,
    ) -> bool {
        if u_blk == def_b || self.hot_blocks.is_empty() {
            return false;
        }
        let Some(&s) = self.val_slot.get(v.index()).filter(|&&s| s != u32::MAX) else {
            return false;
        };
        let lca = self.hot_lca[s as usize];
        if lca == u32::MAX {
            return false;
        }
        (self.hot_block[u_blk] && self.is_live_in(u_blk, v)) || !dom.dominates(u_blk, lca as usize)
    }

    pub(super) fn consumer_past_prior_hot(
        &self,
        dom: &Dominance,
        v: ValueId,
        def_b: usize,
        u_blk: usize,
    ) -> bool {
        if u_blk == def_b || self.hot_blocks.is_empty() {
            return false;
        }
        let Some(&s) = self.val_slot.get(v.index()).filter(|&&s| s != u32::MAX) else {
            return false;
        };
        let lca = self.hot_lca[s as usize];
        lca != u32::MAX && !dom.dominates(u_blk, lca as usize)
    }
}

pub(super) fn value_dwords(m: &Module, id: ValueId) -> u32 {
    if is_const_composite(m, id) { 0 } else { ty_dwords(m.values[id.index()].ty) }
}

fn ty_dwords(ty: Ty) -> u32 {
    match ty {
        Ty::Effect => 0,
        Ty::Mask => 2,
        Ty::Desc(_) => 1,
        Ty::S(s) => s.bits().div_ceil(32),
        Ty::V(s, n) => (u32::from(n) * s.bits()).div_ceil(32),
    }
}

pub(super) fn for_each_inst_input(
    host: &HostModule,
    paired: bool,
    id: ValueId,
    _v: &Value,
    visit: impl FnMut(ValueId),
) {
    host.for_each_inst_input(id, paired, visit);
}

pub(super) fn for_each_term_use(term: &Terminator, mut visit: impl FnMut(ValueId)) {
    match *term {
        Terminator::If { condition, .. } => visit(condition),
        Terminator::Switch { selector, .. } => visit(selector),
        _ => {}
    }
    for e in term.edges() {
        visit(e.exec.0);
    }
}

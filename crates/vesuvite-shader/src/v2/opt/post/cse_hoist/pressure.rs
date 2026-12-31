use super::super::PostCtx;
use super::super::live_slots::{LiveSlots, has_bit};
use super::uniformity::compute_uniformity;
use crate::v2::cfg::{Dominance, Terminator};
use crate::v2::host::{DescFlags, HostModule, InputRows};
use crate::v2::ir::{DescriptorArm, FpOp, FxMap, FxSet, HostOp, Module, Op, Ty, ValueId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) struct PressureBudget {
    pub max_uniform_live_dwords: u32,
    pub max_varying_live_dwords: u32,
    pub max_uniform_hoist_delta_dwords: u32,
    pub max_varying_hoist_delta_dwords: u32,
    pub cheap_max_uniform_live_dwords: u32,
    pub cheap_max_varying_live_dwords: u32,
    pub cheap_max_span_blocks: usize,
    pub expensive_max_span_blocks: usize,
    pub max_cross_block_hoists: usize,
    pub max_ro_load_dom_dist_uniform: u32,
    pub max_ro_load_dom_dist_varying: u32,
}

impl Default for PressureBudget {
    fn default() -> Self {
        Self {
            max_uniform_live_dwords: 48,
            max_varying_live_dwords: 64,
            max_uniform_hoist_delta_dwords: 12,
            max_varying_hoist_delta_dwords: 6,
            cheap_max_uniform_live_dwords: 32,
            cheap_max_varying_live_dwords: 32,
            cheap_max_span_blocks: 4,
            expensive_max_span_blocks: 12,
            max_cross_block_hoists: 64,
            max_ro_load_dom_dist_uniform: 8,
            max_ro_load_dom_dist_varying: 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum OpCost {
    Free,
    Cheap,
    Expensive,
}

pub(super) fn classify_op_cost(op: &Op) -> OpCost {
    match op {
        Op::Bits(_) => OpCost::Free,
        // Push data, and the few fields of the host block that all readers share.
        Op::Host(HostOp::PushWord { .. } | HostOp::HostBlockAddress { .. }) => OpCost::Free,
        Op::Bitcast(_)
        | Op::Extract { .. }
        | Op::Compose(_)
        | Op::Int(..)
        | Op::Cvt(..)
        | Op::Fp(
            FpOp::Add
                | FpOp::Sub
                | FpOp::Mul
                | FpOp::Fma
                | FpOp::Min
                | FpOp::Max
                | FpOp::Cmp(_)
                | FpOp::Floor
                | FpOp::Ceil
                | FpOp::Trunc
                | FpOp::RoundEven,
            ..,
        )
        | Op::Select { .. }
        | Op::Host(
            HostOp::BoolLogic { .. }
            | HostOp::FpSignMod { .. }
            | HostOp::LaneBit { .. }
            | HostOp::LogicalIndex { .. }
            | HostOp::GuestLaneId { .. }
            | HostOp::SubgroupLocalId,
        ) => OpCost::Cheap,
        Op::Host(
            HostOp::SamplerHeapSlot { .. }
            | HostOp::BufferLen { .. }
            | HostOp::BindHandle { .. }
            | HostOp::ImageExtent { .. }
            | HostOp::ImageLevels { .. }
            | HostOp::RecordCount { .. }
            | HostOp::SlotDesc { .. }
            | HostOp::TableWord { .. }
            | HostOp::HeapWord { .. }
            | HostOp::LaneFetch { .. }
            | HostOp::Ftz32 { .. }
            | HostOp::Clamp01 { .. }
            | HostOp::FpHelper { .. }
            | HostOp::Dot2Helper { .. }
            | HostOp::LaneExists { .. },
        )
        | Op::Mem(_)
        | Op::Loaded(_) => OpCost::Expensive,
        _ => OpCost::Expensive,
    }
}

pub(super) fn classify_value_cost(host: &HostModule, id: ValueId) -> OpCost {
    let op = &host.module.values[id.index()].op;
    if matches!(op, Op::Host(HostOp::BindHandle { .. }))
        && host
            .mem_meta
            .desc_flags
            .get(id.index())
            .is_some_and(|f| f.contains(DescFlags::UNIFORM_SLOT))
    {
        return OpCost::Free;
    }
    classify_op_cost(op)
}

pub(super) fn ty_dwords(ty: Ty) -> u32 {
    match ty {
        Ty::Effect => 0,
        Ty::Mask => 2,
        Ty::Desc(_) => 1,
        Ty::S(s) => s.bits().div_ceil(32),
        Ty::V(s, n) => (u32::from(n) * s.bits()).div_ceil(32),
    }
}

pub(super) struct SpanScratch {
    stamp: Vec<u32>,
    mark: u32,
    work: Vec<usize>,
    pub blocks: Vec<usize>,
}

impl SpanScratch {
    pub fn new(n_blocks: usize) -> Self {
        Self {
            stamp: vec![0; n_blocks],
            mark: 0,
            work: Vec::new(),
            blocks: Vec::new(),
        }
    }
}

pub(super) struct CfgInfo {
    pub rpo_blocks: Vec<usize>,
    pub preds: Vec<Vec<usize>>,
    pub loop_bodies: FxMap<usize, FxSet<usize>>,
    pub inner_loop: Vec<Option<usize>>,
}

impl CfgInfo {
    pub fn compute(m: &Module, dom: &Dominance) -> Self {
        let n = m.blocks.len();
        let mut rpo_blocks: Vec<usize> = (0..n).filter(|&b| dom.reachable(b)).collect();
        rpo_blocks.sort_unstable_by_key(|&b| dom.rpo(b));
        let mut preds = vec![Vec::new(); n];
        for &b in &rpo_blocks {
            for e in m.blocks[b].terminator.edges() {
                let to = e.to.0;
                if to < n && preds[to].last().copied() != Some(b) {
                    preds[to].push(b);
                }
            }
        }
        let mut loop_bodies: FxMap<usize, FxSet<usize>> = FxMap::default();
        let mut work = Vec::new();
        for &s in &rpo_blocks {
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
        let mut best: Vec<Option<(usize, usize)>> = vec![None; n];
        for (&h, body) in &loop_bodies {
            let rank = (body.len(), h);
            for &b in body {
                if best[b].is_none_or(|cur| rank < cur) {
                    best[b] = Some(rank);
                }
            }
        }
        let inner_loop = best.into_iter().map(|b| b.map(|(_, h)| h)).collect();
        Self { rpo_blocks, preds, loop_bodies, inner_loop }
    }

    pub fn strictly_encloses(&self, outer: Option<usize>, inner: Option<usize>) -> bool {
        match (outer, inner) {
            (None, Some(_)) => true,
            (Some(o), Some(i)) => o != i && self.loop_bodies.get(&o).is_some_and(|b| b.contains(&i)),
            _ => false,
        }
    }

    pub fn lowest_common_dominator(dom: &Dominance, a: usize, b: usize) -> Option<usize> {
        if !dom.reachable(a) || !dom.reachable(b) {
            return None;
        }
        let mut x = a;
        while !dom.dominates(x, b) {
            x = dom.idom(x)?;
        }
        Some(x)
    }

    pub fn dom_dist(dom: &Dominance, anc: usize, node: usize) -> u32 {
        if !dom.dominates(anc, node) {
            return u32::MAX;
        }
        let mut cur = node;
        let mut dist = 0u32;
        while cur != anc {
            let Some(parent) = dom.idom(cur) else {
                return u32::MAX;
            };
            cur = parent;
            dist += 1;
        }
        dist
    }

    pub fn collect_span<'a>(
        &self,
        dom: &Dominance,
        target: usize,
        targets_end_blocks: &[usize],
        loop_body: Option<&FxSet<usize>>,
        scratch: &'a mut SpanScratch,
    ) -> &'a [usize] {
        self.collect_span_impl(dom, target, targets_end_blocks, loop_body, None::<(usize, fn(usize) -> bool)>, scratch)
            .expect("unbounded span collection never aborts")
    }

    pub fn collect_span_bounded<'a>(
        &self,
        dom: &Dominance,
        target: usize,
        targets_end_blocks: &[usize],
        loop_body: Option<&FxSet<usize>>,
        max_span: usize,
        is_new: impl Fn(usize) -> bool,
        scratch: &'a mut SpanScratch,
    ) -> Option<&'a [usize]> {
        self.collect_span_impl(dom, target, targets_end_blocks, loop_body, Some((max_span, is_new)), scratch)
    }

    fn collect_span_impl<'a, F: Fn(usize) -> bool>(
        &self,
        dom: &Dominance,
        target: usize,
        targets_end_blocks: &[usize],
        loop_body: Option<&FxSet<usize>>,
        limit: Option<(usize, F)>,
        scratch: &'a mut SpanScratch,
    ) -> Option<&'a [usize]> {
        let n = self.preds.len();
        if scratch.stamp.len() < n {
            scratch.stamp.resize(n, 0);
        }
        scratch.mark = scratch.mark.wrapping_add(1);
        if scratch.mark == 0 {
            scratch.stamp.fill(0);
            scratch.mark = 1;
        }
        let m = scratch.mark;
        scratch.blocks.clear();
        scratch.work.clear();
        let mut saw_new = false;
        macro_rules! visit_block {
            ($b:expr) => {{
                let b = $b;
                if b < n && scratch.stamp[b] != m {
                    scratch.stamp[b] = m;
                    scratch.blocks.push(b);
                    scratch.work.push(b);
                    if let Some((max_span, ref is_new)) = limit {
                        if !saw_new && is_new(b) {
                            saw_new = true;
                        }
                        if saw_new && scratch.blocks.len() > max_span {
                            return None;
                        }
                    }
                }
            }};
        }
        if let Some(body) = loop_body {
            for &b in body {
                if dom.dominates(target, b) {
                    visit_block!(b);
                }
            }
        }
        for &b in targets_end_blocks {
            if dom.dominates(target, b) {
                visit_block!(b);
            }
        }
        while let Some(b) = scratch.work.pop() {
            if b == target {
                continue;
            }
            for &p in &self.preds[b] {
                if dom.dominates(target, p) {
                    visit_block!(p);
                }
            }
        }
        if target < n && scratch.stamp[target] != m {
            scratch.stamp[target] = m;
            scratch.blocks.push(target);
            if let Some((max_span, ref is_new)) = limit {
                if !saw_new && is_new(target) {
                    saw_new = true;
                }
                if saw_new && scratch.blocks.len() > max_span {
                    return None;
                }
            }
        }
        Some(&scratch.blocks)
    }
}

pub(super) struct PressureModel {
    uniform: Vec<bool>,
    dwords: Vec<u32>,
    def_block: Vec<Option<usize>>,
    val_slot: Vec<u32>,
    words: usize,
    live_in: Vec<u64>,
    extended_live: FxMap<ValueId, FxSet<usize>>,
    uniform_live: Vec<u32>,
    varying_live: Vec<u32>,
    uniform_delta: Vec<u32>,
    varying_delta: Vec<u32>,
}

impl PressureModel {
    pub fn analyze(host: &HostModule, ctx: &PostCtx<'_>, dom: &Dominance, cfg: &CfgInfo) -> Self {
        let m = &host.module;
        let n_vals = m.values.len();
        let n_blocks = m.blocks.len();
        let rpo_blocks = cfg.rpo_blocks.as_slice();

        let mut def_block = vec![None; n_vals];
        for &b in rpo_blocks {
            for &id in &m.blocks[b].instructions {
                if let Some(slot) = def_block.get_mut(id.index()) {
                    *slot = Some(b);
                }
            }
        }
        let dwords: Vec<u32> = m
            .values
            .iter()
            .map(|v| if matches!(v.op, Op::Bits(_)) { 0 } else { ty_dwords(v.ty) })
            .collect();
        let uniform = compute_uniformity(host, ctx, rpo_blocks);

        let mut live = LiveSlots::new(n_vals);
        let mut uniform_live = vec![0u32; n_blocks];
        let mut varying_live = vec![0u32; n_blocks];
        if rpo_blocks.is_empty() {
            return Self {
                uniform,
                dwords,
                def_block,
                val_slot: live.slot,
                words: 0,
                live_in: Vec::new(),
                extended_live: FxMap::default(),
                uniform_live,
                varying_live,
                uniform_delta: vec![0u32; n_blocks],
                varying_delta: vec![0u32; n_blocks],
            };
        }

        let paired = !host.half_origin.is_empty() && !host.lowering_meta.single_owner_values;
        let inputs = InputRows::past_phis(host, paired);
        let mut phi_out: Vec<Vec<u32>> = vec![Vec::new(); n_blocks];

        {
            let mut record_cross_use = |use_block: usize, u: ValueId| {
                let ui = u.index();
                if dwords.get(ui).copied().unwrap_or(0) == 0 {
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
                                    if dwords.get(ui).copied().unwrap_or(0) > 0 && def_block[ui].is_some() {
                                        let po = &mut phi_out[from];
                                        if po.last().copied() != Some(ui as u32) {
                                            po.push(ui as u32);
                                        }
                                        record_cross_use(from, arm);
                                    }
                                }
                            }
                        }
                        Op::DescriptorPhi(arms) => {
                            for (edge, arm) in arms {
                                if let DescriptorArm::Bound(val) = arm {
                                    let from = edge.from.0;
                                    if from < n_blocks && dom.reachable(from) {
                                        let ui = val.index();
                                        if dwords.get(ui).copied().unwrap_or(0) > 0 && def_block[ui].is_some() {
                                            let po = &mut phi_out[from];
                                            if po.last().copied() != Some(ui as u32) {
                                                po.push(ui as u32);
                                            }
                                            record_cross_use(from, *val);
                                        }
                                    }
                                }
                            }
                        }
                        _ => {
                            inputs.row(id).iter().for_each(|&u| record_cross_use(b, u));
                        }
                    }
                }
                for_each_term_use(&blk.terminator, |u| record_cross_use(b, u));
                record_cross_use(b, blk.exec.0);
            }
        }

        live.solve(m, rpo_blocks, &dwords, &uniform);

        let mut live_stamp = vec![0u32; n_vals];
        let mut stamp = 0u32;
        let mut out = Vec::new();
        for &b in rpo_blocks {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                live_stamp.fill(0);
                stamp = 1;
            }
            let blk = &m.blocks[b];
            // A value `out` holds is live and counted already, stamped or not.
            live.live_out(m, b, &mut out);
            let (all, mut cur_v) = live.total(&out);
            let mut cur_u = all - cur_v;
            let add_val = |ui: usize, live_stamp: &mut [u32], cur_u: &mut u32, cur_v: &mut u32| {
                let dw = dwords.get(ui).copied().unwrap_or(0);
                if dw == 0 || def_block[ui].is_none() {
                    return;
                }
                if live_stamp[ui] != stamp && !live.has(&out, ValueId(ui as u32)) {
                    live_stamp[ui] = stamp;
                    if uniform[ui] {
                        *cur_u = cur_u.saturating_add(dw);
                    } else {
                        *cur_v = cur_v.saturating_add(dw);
                    }
                }
            };
            let sub_val = |ui: usize, live_stamp: &mut [u32], cur_u: &mut u32, cur_v: &mut u32| {
                let dw = dwords.get(ui).copied().unwrap_or(0);
                if dw == 0 || def_block[ui].is_none() {
                    return;
                }
                if live_stamp[ui] == stamp || live.has(&out, ValueId(ui as u32)) {
                    live_stamp[ui] = 0;
                    if uniform[ui] {
                        *cur_u = cur_u.saturating_sub(dw);
                    } else {
                        *cur_v = cur_v.saturating_sub(dw);
                    }
                }
            };
            for &ui in &phi_out[b] {
                add_val(ui as usize, &mut live_stamp, &mut cur_u, &mut cur_v);
            }
            let (mut peak_u, mut peak_v) = (cur_u, cur_v);
            for_each_term_use(&blk.terminator, |u| {
                add_val(u.index(), &mut live_stamp, &mut cur_u, &mut cur_v);
            });
            peak_u = peak_u.max(cur_u);
            peak_v = peak_v.max(cur_v);
            for &id in blk.instructions.iter().rev() {
                sub_val(id.index(), &mut live_stamp, &mut cur_u, &mut cur_v);
                for &u in inputs.row(id) {
                    add_val(u.index(), &mut live_stamp, &mut cur_u, &mut cur_v);
                }
                peak_u = peak_u.max(cur_u);
                peak_v = peak_v.max(cur_v);
            }
            let exec_i = blk.exec.0.index();
            if exec_i < n_vals && def_block[exec_i].is_some_and(|db| db != b) {
                add_val(exec_i, &mut live_stamp, &mut cur_u, &mut cur_v);
                peak_u = peak_u.max(cur_u);
                peak_v = peak_v.max(cur_v);
            }
            let (all_in, varying_in) = live.total(live.row(b));
            uniform_live[b] = peak_u.max(all_in - varying_in);
            varying_live[b] = peak_v.max(varying_in);
        }

        let LiveSlots { slot: val_slot, words, live_in, .. } = live;
        Self {
            uniform,
            dwords,
            def_block,
            val_slot,
            words,
            live_in,
            extended_live: FxMap::default(),
            uniform_live,
            varying_live,
            uniform_delta: vec![0u32; n_blocks],
            varying_delta: vec![0u32; n_blocks],
        }
    }

    pub fn is_uniform(&self, v: ValueId) -> bool {
        self.uniform.get(v.index()).copied().unwrap_or(false)
    }

    pub fn value_dwords(&self, v: ValueId) -> u32 {
        self.dwords.get(v.index()).copied().unwrap_or(0)
    }

    pub fn max_span_for(&self, v: ValueId, cost: OpCost, budget: &PressureBudget) -> Option<usize> {
        max_span_limit(cost, self.is_uniform(v), budget)
    }

    #[cfg(test)]
    pub fn uniform_live(&self, block: usize) -> u32 {
        self.uniform_live.get(block).copied().unwrap_or(0)
    }

    #[cfg(test)]
    pub fn varying_live(&self, block: usize) -> u32 {
        self.varying_live.get(block).copied().unwrap_or(0)
    }

    pub fn is_live_in(&self, block: usize, v: ValueId) -> bool {
        let Some(&s) = self.val_slot.get(v.index()) else {
            return false;
        };
        if s != u32::MAX {
            if block >= self.uniform_live.len() {
                return false;
            }
            let base = block * self.words;
            has_bit(&self.live_in[base..base + self.words], s as usize)
        } else {
            self.extended_live.get(&v).is_some_and(|bs| bs.contains(&block))
        }
    }

    pub fn def_block(&self, v: ValueId) -> Option<usize> {
        self.def_block.get(v.index()).copied().flatten()
    }

    pub fn can_extend(
        &self,
        v: ValueId,
        cost: OpCost,
        span: &[usize],
        is_licm: bool,
        budget: &PressureBudget,
    ) -> bool {
        if span.len() <= 1 {
            return true;
        }
        self.can_extend_except(v, self.def_block(v), cost, span, is_licm, budget)
    }

    pub fn can_hoist_to(
        &self,
        v: ValueId,
        target: usize,
        cost: OpCost,
        span: &[usize],
        is_licm: bool,
        budget: &PressureBudget,
    ) -> bool {
        self.can_extend_except(v, Some(target), cost, span, is_licm, budget)
    }

    fn can_extend_except(
        &self,
        v: ValueId,
        skip_block: Option<usize>,
        cost: OpCost,
        span: &[usize],
        is_licm: bool,
        budget: &PressureBudget,
    ) -> bool {
        let dw = self.value_dwords(v);
        if cost == OpCost::Free || dw == 0 {
            return true;
        }
        let uni = self.is_uniform(v);
        let span_ok = span_within_limit(cost, uni, span.len(), is_licm, budget);
        let (ceiling, max_delta) = pool_limits(cost, uni, budget);
        let (live, delta) = self.pool_slices(uni);
        for &b in span {
            if Some(b) == skip_block || self.is_live_in(b, v) {
                continue;
            }
            if !span_ok || live[b].saturating_add(dw) > ceiling || delta[b].saturating_add(dw) > max_delta {
                return false;
            }
        }
        true
    }

    pub fn record_extend(&mut self, v: ValueId, span: &[usize]) {
        self.record_extend_except(v, self.def_block(v), span);
    }

    pub fn record_hoist_to(&mut self, v: ValueId, target: usize, span: &[usize]) {
        if let Some(slot) = self.def_block.get_mut(v.index()) {
            *slot = Some(target);
        }
        self.record_extend_except(v, Some(target), span);
    }

    fn record_extend_except(&mut self, v: ValueId, skip_block: Option<usize>, span: &[usize]) {
        let dw = self.value_dwords(v);
        if dw == 0 {
            return;
        }
        let Some(&slot) = self.val_slot.get(v.index()) else {
            return;
        };
        let n_blocks = self.uniform_live.len();
        let uni = self.is_uniform(v);
        if slot != u32::MAX {
            let si = slot as usize;
            let words = self.words;
            for &b in span {
                if Some(b) == skip_block || b >= n_blocks {
                    continue;
                }
                let base = b * words;
                if set_bit(&mut self.live_in[base..base + words], si) {
                    if uni {
                        self.uniform_live[b] = self.uniform_live[b].saturating_add(dw);
                        self.uniform_delta[b] = self.uniform_delta[b].saturating_add(dw);
                    } else {
                        self.varying_live[b] = self.varying_live[b].saturating_add(dw);
                        self.varying_delta[b] = self.varying_delta[b].saturating_add(dw);
                    }
                }
            }
        } else {
            if self.def_block(v).is_none() || !span.iter().any(|&b| Some(b) != skip_block && b < n_blocks) {
                return;
            }
            let entry = self.extended_live.entry(v).or_default();
            for &b in span {
                if Some(b) == skip_block || b >= n_blocks {
                    continue;
                }
                if entry.insert(b) {
                    if uni {
                        self.uniform_live[b] = self.uniform_live[b].saturating_add(dw);
                        self.uniform_delta[b] = self.uniform_delta[b].saturating_add(dw);
                    } else {
                        self.varying_live[b] = self.varying_live[b].saturating_add(dw);
                        self.varying_delta[b] = self.varying_delta[b].saturating_add(dw);
                    }
                }
            }
        }
    }

    fn pool_slices(&self, uniform: bool) -> (&[u32], &[u32]) {
        if uniform {
            (&self.uniform_live, &self.uniform_delta)
        } else {
            (&self.varying_live, &self.varying_delta)
        }
    }
}

fn max_span_limit(cost: OpCost, uniform: bool, budget: &PressureBudget) -> Option<usize> {
    match cost {
        OpCost::Free => None,
        OpCost::Cheap => Some(budget.cheap_max_span_blocks),
        OpCost::Expensive if uniform => Some(budget.expensive_max_span_blocks.saturating_mul(2)),
        OpCost::Expensive => Some(budget.expensive_max_span_blocks),
    }
}

fn span_within_limit(cost: OpCost, uniform: bool, len: usize, is_licm: bool, budget: &PressureBudget) -> bool {
    if is_licm {
        return true;
    }
    max_span_limit(cost, uniform, budget).is_none_or(|max| len <= max)
}

fn pool_limits(cost: OpCost, uniform: bool, budget: &PressureBudget) -> (u32, u32) {
    match (cost, uniform) {
        (OpCost::Free, _) => (u32::MAX, u32::MAX),
        (OpCost::Cheap, true) => (budget.cheap_max_uniform_live_dwords, budget.max_uniform_hoist_delta_dwords),
        (OpCost::Cheap, false) => (budget.cheap_max_varying_live_dwords, budget.max_varying_hoist_delta_dwords),
        (OpCost::Expensive, true) => (budget.max_uniform_live_dwords, budget.max_uniform_hoist_delta_dwords),
        (OpCost::Expensive, false) => (budget.max_varying_live_dwords, budget.max_varying_hoist_delta_dwords),
    }
}

fn for_each_term_use(term: &Terminator, mut visit: impl FnMut(ValueId)) {
    match *term {
        Terminator::If { condition, .. } => visit(condition),
        Terminator::Switch { selector, .. } => visit(selector),
        _ => {}
    }
    for e in term.edges() {
        visit(e.exec.0);
    }
}

#[inline]
fn set_bit(bits: &mut [u64], slot: usize) -> bool {
    let mask = 1u64 << (slot & 63);
    let w = &mut bits[slot >> 6];
    let added = (*w & mask) == 0;
    *w |= mask;
    added
}

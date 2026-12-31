use super::pressure::{PressureState, UseBlocks, for_each_term_use};
use super::{
    PinnedSet, RematConfig, block_insert_after_header, clone_value, collect_bundle_uses,
    compute_sink_insert_pos, count_block_uses_into, is_cheap_one_op_fp, is_cheap_remat_op,
    is_cheap_remat_op_at, is_pure_clonable, is_pure_movable, update_use_blocks_after_sink,
};
use crate::v2::cfg::{Dominance, Terminator};
use crate::v2::host::HostModule;
use crate::v2::ir::{DescriptorArm, FxMap, FxSet, Module, Op, Scalar, Ty, ValueId};
use crate::v2::opt::post::owner;
use crate::v2::opt::provenance_site;

const MAX_CLONE_CONE_DEPTH: u8 = 10;

pub(super) struct PurePhaseResult {
    pub changed: bool,
    pub maybe_dead: Vec<ValueId>,
}

pub(super) struct CloneConePlan {
    pub nodes: Vec<ValueId>,
    pub new_live_leaves: Vec<ValueId>,
}

#[derive(Clone)]
pub(super) struct BlockCandUse {
    pub block: usize,
    pub inst_users: Vec<ValueId>,
    pub term_use: bool,
    pub phi_succs: Vec<usize>,
    pub is_prov: bool,
}

pub(super) struct BlockPosCache {
    pos: Vec<u32>,
    dirty: Vec<bool>,
}

impl BlockPosCache {
    pub(super) fn new(n_vals: usize, n_blocks: usize) -> Self {
        Self { pos: vec![u32::MAX; n_vals], dirty: vec![true; n_blocks] }
    }

    pub(super) fn mark_dirty(&mut self, block: usize) {
        if let Some(slot) = self.dirty.get_mut(block) {
            *slot = true;
        }
    }

    fn ensure_block(&mut self, m: &Module, block: usize) {
        if !self.dirty.get(block).copied().unwrap_or(false) {
            return;
        }
        if self.pos.len() < m.values.len() {
            self.pos.resize(m.values.len(), u32::MAX);
        }
        for (idx, &id) in m.blocks[block].instructions.iter().enumerate() {
            self.pos[id.index()] = idx as u32;
        }
        self.dirty[block] = false;
    }

    pub(super) fn pos_of(&mut self, m: &Module, block: usize, id: ValueId) -> Option<usize> {
        self.ensure_block(m, block);
        let p = self.pos.get(id.index()).copied().unwrap_or(u32::MAX);
        if p == u32::MAX || m.blocks[block].instructions.get(p as usize).copied() != Some(id) {
            return None;
        }
        Some(p as usize)
    }

    pub(super) fn first_use_pos(
        &mut self,
        m: &Module,
        block: usize,
        inst_users: &[ValueId],
        min_pos: usize,
    ) -> Option<usize> {
        if inst_users.is_empty() {
            return None;
        }
        self.ensure_block(m, block);
        let mut best: Option<usize> = None;
        for &u in inst_users {
            let p = self.pos.get(u.index()).copied().unwrap_or(u32::MAX);
            if p != u32::MAX {
                let p = (p as usize).max(min_pos);
                best = Some(best.map_or(p, |cur| cur.min(p)));
            }
        }
        best
    }
}

pub(super) struct CandUses {
    slot_of: Vec<u32>,
    entries: Vec<Vec<BlockCandUse>>,
}

impl CandUses {
    pub(super) fn new(n_vals: usize) -> Self {
        Self { slot_of: vec![u32::MAX; n_vals], entries: Vec::new() }
    }

    pub(super) fn register(&mut self, id: ValueId) {
        let idx = id.index();
        if idx < self.slot_of.len() && self.slot_of[idx] == u32::MAX {
            self.slot_of[idx] = self.entries.len() as u32;
            self.entries.push(Vec::new());
        }
    }

    #[inline]
    pub(super) fn get(&self, id: ValueId) -> Option<&[BlockCandUse]> {
        let s = self.slot_of.get(id.index()).copied().filter(|&s| s != u32::MAX)?;
        Some(&self.entries[s as usize])
    }

    #[inline]
    pub(super) fn get_mut(&mut self, id: ValueId) -> Option<&mut Vec<BlockCandUse>> {
        let s = self.slot_of.get(id.index()).copied().filter(|&s| s != u32::MAX)?;
        Some(&mut self.entries[s as usize])
    }
}

#[derive(Default)]
pub(super) struct ClonePlanScratch {
    in_progress: Vec<ValueId>,
    op_stack: Vec<ValueId>,
}

pub(super) fn run_sink_and_clone(
    host: &mut HostModule,
    dom: &Dominance,
    pinned: &PinnedSet,
    pressure: &PressureState,
    use_blocks: &mut [UseBlocks],
    cfg: &RematConfig,
    clone_budget: &mut usize,
) -> PurePhaseResult {
    let (sink_changed, moved_in_step1, def_block) =
        sink_pure_cones(host, dom, pinned, pressure, use_blocks, cfg);
    let (clone_changed, maybe_dead) = if pressure.should_clone(cfg) {
        clone_hot_pure_ops(host, dom, pinned, pressure, &def_block, cfg, clone_budget, &moved_in_step1)
    } else {
        (false, Vec::new())
    };
    PurePhaseResult { changed: sink_changed || clone_changed, maybe_dead }
}

fn sink_pure_cones(
    host: &mut HostModule,
    dom: &Dominance,
    pinned: &PinnedSet,
    pressure: &PressureState,
    use_blocks: &mut [UseBlocks],
    cfg: &RematConfig,
) -> (bool, Vec<bool>, Vec<Option<usize>>) {
    let n_vals = host.module.values.len();
    let paired = !host.half_origin.is_empty() && !host.lowering_meta.single_owner_values;
    let mut def_block = pressure.def_block.clone();
    let def_pos = &pressure.def_pos;
    let used_by_term_or_phi_out = &pressure.used_by_term_or_phi_out;
    let use_count = &pressure.use_count;
    let mut moved = vec![false; n_vals];
    let mut changed = false;
    let mut local_uses: FxMap<ValueId, u32> = FxMap::default();
    let mut sunk_from_b: FxSet<ValueId> = FxSet::default();
    let mut cone: Vec<ValueId> = Vec::new();
    let mut cone_set: FxSet<ValueId> = FxSet::default();
    let mut cone_op_uses: FxMap<ValueId, u32> = FxMap::default();
    let mut wl: Vec<ValueId> = Vec::new();

    for &def_b in pressure.cfg.rpo_blocks.iter().rev() {
        if pinned.is_block(def_b) {
            continue;
        }
        let insts: Vec<ValueId> = host.module.blocks[def_b].instructions.clone();
        if insts.is_empty() {
            continue;
        }
        count_block_uses_into(host, def_b, &pressure.inputs, &mut local_uses);
        sunk_from_b.clear();

        for &id in insts.iter().rev() {
            let ii = id.index();
            if moved[ii]
                || pressure.dwords[ii] == 0
                || used_by_term_or_phi_out[ii]
                || !is_pure_movable(host, pinned, id)
            {
                continue;
            }
            if local_uses.get(&id).copied().unwrap_or(0) > 0 {
                continue;
            }
            let ub = &use_blocks[ii];
            if ub.is_empty() || ub.contains(def_b) {
                continue;
            }
            let Some(target) = pressure.target_for_use_blocks(dom, pinned, def_b, ub) else {
                continue;
            };
            if target == def_b
                || !dom.dominates(def_b, target)
                || !pressure.same_or_outer_loop(def_b, target)
                || pinned.is_block(target)
                || !pressure.sink_relieves_hot_block(dom, id, def_b, target)
            {
                continue;
            }

            cone.clear();
            cone_set.clear();
            cone_op_uses.clear();
            wl.clear();
            cone.push(id);
            cone_set.insert(id);
            host.module.values[ii].op.for_each_operand(|u| {
                *cone_op_uses.entry(u).or_insert(0) += 1;
                wl.push(u);
            });

            while cone.len() < cfg.max_cone_nodes
                && let Some(u) = wl.pop()
            {
                let ui = u.index();
                if cone_set.contains(&u) || moved[ui] || def_block[ui] != Some(def_b) {
                    continue;
                }
                if used_by_term_or_phi_out[ui] || !is_pure_movable(host, pinned, u) {
                    continue;
                }
                if cone_op_uses.get(&u).copied().unwrap_or(0) != use_count[ui] {
                    continue;
                }
                cone.push(u);
                cone_set.insert(u);
                host.module.values[ui].op.for_each_operand(|w| {
                    *cone_op_uses.entry(w).or_insert(0) += 1;
                    wl.push(w);
                });
            }

            let (ext_uses, internal_uses) = collect_bundle_uses(host, paired, &cone, &cone_set, None);
            if cone.iter().any(|&c| {
                local_uses.get(&c).copied().unwrap_or(0) != internal_uses.get(&c).copied().unwrap_or(0)
            }) {
                continue;
            }

            let mut boundary_ok = true;
            let mut new_total_dw = 0u32;
            let mut new_var_dw = 0u32;
            for &w in ext_uses.keys() {
                let wi = w.index();
                if !def_block[wi].is_some_and(|db| dom.dominates(db, target)) {
                    boundary_ok = false;
                    break;
                }
                let dw = pressure.dwords[wi];
                if dw > 0 && !pressure.is_live_in(target, w) && def_block[wi] != Some(target) {
                    new_total_dw = new_total_dw.saturating_add(dw);
                    if !pressure.uniform[wi] {
                        new_var_dw = new_var_dw.saturating_add(dw);
                    }
                }
            }
            if !boundary_ok {
                continue;
            }
            let out_dw = pressure.dwords[ii];
            let out_var_dw = if pressure.uniform[ii] { 0 } else { out_dw };
            if !(new_total_dw < out_dw || new_var_dw < out_var_dw) {
                continue;
            }

            let Some(insert_at) = compute_sink_insert_pos(host, paired, target, &cone_set, &ext_uses) else {
                continue;
            };

            cone.sort_unstable_by_key(|c| def_pos[c.index()]);
            host.module.blocks[target]
                .instructions
                .splice(insert_at..insert_at, cone.iter().copied());
            for &c in &cone {
                moved[c.index()] = true;
                sunk_from_b.insert(c);
                def_block[c.index()] = Some(target);
            }
            update_use_blocks_after_sink(def_b, target, &ext_uses, &mut local_uses, use_blocks);
            changed = true;
        }

        if !sunk_from_b.is_empty() {
            host.module.blocks[def_b]
                .instructions
                .retain(|id| !sunk_from_b.contains(id));
        }
    }

    (changed, moved, def_block)
}

#[allow(clippy::too_many_arguments)]
fn clone_hot_pure_ops(
    host: &mut HostModule,
    dom: &Dominance,
    pinned: &PinnedSet,
    pressure: &PressureState,
    def_block: &[Option<usize>],
    cfg: &RematConfig,
    clone_budget: &mut usize,
    moved_in_step1: &[bool],
) -> (bool, Vec<ValueId>) {
    if *clone_budget == 0 || pressure.hot_blocks.is_empty() {
        return (false, Vec::new());
    }

    let n_orig = host.module.values.len();
    let mut cand_order: Vec<(usize, ValueId)> = Vec::new();
    let mut cand_uses = CandUses::new(n_orig);
    for &b in pressure.cfg.rpo_blocks.iter().rev() {
        for &id in host.module.blocks[b].instructions.iter().rev() {
            let ii = id.index();
            if ii >= n_orig || moved_in_step1[ii] {
                continue;
            }
            let op = &host.module.values[ii].op;
            let eligible_op = is_cheap_remat_op(&host.module, op)
                || matches!(op, Op::Cvt(..))
                || is_cheap_one_op_fp(op);
            if !pressure.cross_block[ii]
                || pressure.dwords[ii] == 0
                || !pressure.is_live_at_any_hot_block(id)
                || !is_pure_clonable(host, pinned, id)
                || !eligible_op
            {
                continue;
            }
            cand_order.push((b, id));
            cand_uses.register(id);
        }
    }
    if cand_order.is_empty() {
        return (false, Vec::new());
    }

    collect_candidate_uses(host, dom, pressure, &mut cand_uses);
    let mut pos_cache = BlockPosCache::new(n_orig, host.module.blocks.len());
    let mut plan_scratch = ClonePlanScratch::default();

    let mut changed = false;
    let mut maybe_dead: Vec<ValueId> = Vec::new();
    let mut groups: FxMap<usize, Vec<usize>> = FxMap::default();
    let mut group_order: Vec<usize> = Vec::new();
    let mut plans: Vec<(usize, CloneConePlan)> = Vec::new();
    let mut seed_ops: Vec<ValueId> = Vec::new();
    let mut all_new_leaves: FxSet<ValueId> = FxSet::default();

    for (def_b, v) in cand_order {
        if *clone_budget == 0 {
            break;
        }
        let Some(uses) = cand_uses.get(v) else {
            continue;
        };
        groups.clear();
        group_order.clear();
        let mut abort = false;

        for info in uses {
            let u_blk = info.block;
            if u_blk == def_b {
                continue;
            }
            let past_hot = if !pressure.consumer_past_hot(dom, v, def_b, u_blk) {
                false
            } else if pressure.consumer_past_prior_hot(dom, v, def_b, u_blk) {
                true
            } else {
                let hdr = block_insert_after_header(&host.module, u_blk);
                pos_cache
                    .first_use_pos(&host.module, u_blk, &info.inst_users, hdr)
                    .is_none_or(|p| p > hdr + 4)
            };
            if !past_hot {
                continue;
            }
            if info.is_prov {
                abort = true;
                break;
            }
            let Some(place) = pressure.place_for_consumer(dom, pinned, def_b, u_blk) else {
                abort = true;
                break;
            };
            let list = groups.entry(place).or_insert_with(|| {
                group_order.push(place);
                Vec::new()
            });
            if !list.contains(&u_blk) {
                list.push(u_blk);
            }
        }

        if abort || group_order.is_empty() || group_order.len() > cfg.max_pure_clone_sites {
            continue;
        }

        seed_ops.clear();
        host.module.values[v.index()].op.for_each_operand(|u| seed_ops.push(u));

        plans.clear();
        all_new_leaves.clear();
        let mut total_new_clones = 0usize;
        let max_sub = cfg.max_clone_cone_nodes.saturating_sub(1);
        let v_op = &host.module.values[v.index()].op;

        for &place in &group_order {
            let plan = if is_cheap_one_op_fp(v_op) {
                if !is_clonable_one_op_fp_at(&host.module, dom, pressure, def_block, v, place) {
                    abort = true;
                    break;
                }
                CloneConePlan { nodes: vec![v], new_live_leaves: Vec::new() }
            } else if matches!(v_op, Op::Cvt(..)) {
                let Some(mut plan) = plan_operand_clone_cone(
                    host,
                    dom,
                    pinned,
                    pressure,
                    def_block,
                    &seed_ops,
                    place,
                    0,
                    &mut plan_scratch,
                ) else {
                    abort = true;
                    break;
                };
                plan.nodes.push(v);
                plan
            } else {
                if !is_cheap_remat_op_at(&host.module, pressure, v_op, place) {
                    abort = true;
                    break;
                }
                let Some(mut plan) = plan_operand_clone_cone(
                    host,
                    dom,
                    pinned,
                    pressure,
                    def_block,
                    &seed_ops,
                    place,
                    max_sub,
                    &mut plan_scratch,
                ) else {
                    abort = true;
                    break;
                };
                plan.nodes.push(v);
                plan
            };
            total_new_clones += plan.nodes.len();
            for &leaf in &plan.new_live_leaves {
                all_new_leaves.insert(leaf);
            }
            plans.push((place, plan));
        }

        if abort || total_new_clones > *clone_budget {
            continue;
        }

        let saved_dw = pressure.dwords[v.index()];
        let saved_var_dw = if pressure.uniform[v.index()] { 0 } else { saved_dw };
        let mut added_dw = 0u32;
        let mut added_var_dw = 0u32;
        for &leaf in &all_new_leaves {
            let dw = pressure.dwords[leaf.index()];
            added_dw = added_dw.saturating_add(dw);
            if !pressure.uniform[leaf.index()] {
                added_var_dw = added_var_dw.saturating_add(dw);
            }
        }
        let profitable =
            added_dw < saved_dw || (saved_var_dw > 0 && added_var_dw < saved_var_dw && added_dw <= saved_dw);
        if !profitable {
            continue;
        }

        for (place, plan) in &plans {
            let place = *place;
            let orig_limit = host.module.values.len();
            let consumers: FxSet<usize> = groups[&place].iter().copied().collect();
            let hdr = block_insert_after_header(&host.module, place);
            let insert_pos = if consumers.contains(&place) {
                cand_uses
                    .get(v)
                    .and_then(|list| list.iter().find(|u| u.block == place))
                    .and_then(|info| pos_cache.first_use_pos(&host.module, place, &info.inst_users, hdr))
                    .unwrap_or(host.module.blocks[place].instructions.len())
            } else {
                host.module.blocks[place].instructions.len()
            };
            let (emitted, map) = emit_clone_cone(host, &plan.nodes, FxMap::default());
            let v_clone = map[&v];

            let mut rewrites: FxMap<ValueId, ValueId> = FxMap::default();
            rewrites.insert(v, v_clone);
            rewrite_uses_in_blocks(host, &consumers, &rewrites, &cand_uses, orig_limit);
            record_emitted_leaf_uses(host, &emitted, place, orig_limit, &mut cand_uses);
            host.module.blocks[place]
                .instructions
                .splice(insert_pos..insert_pos, emitted);
            pos_cache.mark_dirty(place);
        }

        *clone_budget -= total_new_clones;
        maybe_dead.push(v);
        changed = true;
    }

    (changed, maybe_dead)
}

pub(super) fn collect_candidate_uses(
    host: &HostModule,
    dom: &Dominance,
    pressure: &PressureState,
    cand_uses: &mut CandUses,
) {
    let m = &host.module;
    let n_blocks = m.blocks.len();
    fn entry_for(cand_uses: &mut CandUses, u: ValueId, blk: usize) -> Option<&mut BlockCandUse> {
        let list = cand_uses.get_mut(u)?;
        let pos = if list.last().is_some_and(|x| x.block == blk) {
            Some(list.len() - 1)
        } else {
            list.iter().position(|x| x.block == blk)
        };
        if let Some(pos) = pos {
            return Some(&mut list[pos]);
        }
        list.push(BlockCandUse {
            block: blk,
            inst_users: Vec::new(),
            term_use: false,
            phi_succs: Vec::new(),
            is_prov: false,
        });
        list.last_mut()
    }

    for &b in &pressure.cfg.rpo_blocks {
        let blk = &m.blocks[b];
        for &id in &blk.instructions {
            let v = &m.values[id.index()];
            match &v.op {
                Op::Phi(arms) => {
                    for &(edge, arm) in arms {
                        if edge.from.0 < n_blocks && dom.reachable(edge.from.0)
                            && let Some(e) = entry_for(cand_uses, arm, edge.from.0)
                            && !e.phi_succs.contains(&b)
                        {
                            e.phi_succs.push(b);
                        }
                    }
                }
                Op::DescriptorPhi(arms) => {
                    for (edge, arm) in arms {
                        if let DescriptorArm::Bound(val) = *arm
                            && edge.from.0 < n_blocks
                            && dom.reachable(edge.from.0)
                            && let Some(e) = entry_for(cand_uses, val, edge.from.0)
                        {
                            e.is_prov = true;
                        }
                    }
                }
                Op::Descriptor(_) => {
                    v.op.for_each_operand(|u| {
                        if let Some(e) = entry_for(cand_uses, u, b) {
                            e.is_prov = true;
                        }
                    });
                }
                _ => {
                    pressure.inputs.row(id).iter().for_each(|&u| {
                        if let Some(e) = entry_for(cand_uses, u, b)
                            && e.inst_users.last().copied() != Some(id)
                        {
                            e.inst_users.push(id);
                        }
                    });
                }
            }
        }
        for_each_term_use(&blk.terminator, |u| {
            if let Some(e) = entry_for(cand_uses, u, b) {
                e.term_use = true;
            }
        });
        if let Some(e) = entry_for(cand_uses, blk.exec.0, b) {
            e.term_use = true;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_operand_clone_cone(
    host: &HostModule,
    dom: &Dominance,
    pinned: &PinnedSet,
    pressure: &PressureState,
    def_block: &[Option<usize>],
    seed_operands: &[ValueId],
    place_block: usize,
    max_clone_nodes: usize,
    scratch: &mut ClonePlanScratch,
) -> Option<CloneConePlan> {
    let mut nodes: Vec<ValueId> = Vec::new();
    let mut new_live_leaves: Vec<ValueId> = Vec::new();
    scratch.in_progress.clear();
    scratch.op_stack.clear();

    for &u in seed_operands {
        if !plan_operand_dfs(
            host,
            dom,
            pinned,
            pressure,
            def_block,
            u,
            place_block,
            max_clone_nodes,
            0,
            &mut nodes,
            &mut new_live_leaves,
            scratch,
        ) {
            return None;
        }
    }

    Some(CloneConePlan { nodes, new_live_leaves })
}

fn is_clonable_one_op_fp_at(
    m: &Module,
    dom: &Dominance,
    pressure: &PressureState,
    def_block: &[Option<usize>],
    v: ValueId,
    place: usize,
) -> bool {
    let val = &m.values[v.index()];
    if !is_cheap_one_op_fp(&val.op)
        || matches!(val.ty, Ty::S(Scalar::F64) | Ty::V(Scalar::F64, _))
    {
        return false;
    }
    let mut all_live = true;
    val.op.for_each_operand(|w| {
        let wi = w.index();
        let ok = !matches!(m.values[wi].ty, Ty::S(Scalar::F64) | Ty::V(Scalar::F64, _))
            && def_block.get(wi).copied().flatten().is_some_and(|db| {
                db != place
                    && dom.dominates(db, place)
                    && (pressure.dwords[wi] == 0 || pressure.is_live_in(place, w))
            });
        if !ok {
            all_live = false;
        }
    });
    all_live
}

#[allow(clippy::too_many_arguments)]
fn plan_operand_dfs(
    host: &HostModule,
    dom: &Dominance,
    pinned: &PinnedSet,
    pressure: &PressureState,
    def_block: &[Option<usize>],
    u: ValueId,
    place_block: usize,
    max_clone_nodes: usize,
    depth: u8,
    nodes: &mut Vec<ValueId>,
    new_live_leaves: &mut Vec<ValueId>,
    scratch: &mut ClonePlanScratch,
) -> bool {
    if nodes.contains(&u) {
        return true;
    }
    let ui = u.index();
    let Some(db) = def_block.get(ui).copied().flatten() else {
        return false;
    };
    let dominates_place = db != place_block && dom.dominates(db, place_block);
    if !dominates_place {
        return false;
    }
    if pressure.dwords[ui] == 0 || pressure.is_live_in(place_block, u) {
        return true;
    }

    if depth < MAX_CLONE_CONE_DEPTH
        && nodes.len() < max_clone_nodes
        && is_pure_clonable(host, pinned, u)
        && (is_cheap_remat_op_at(&host.module, pressure, &host.module.values[ui].op, place_block)
            || is_clonable_one_op_fp_at(&host.module, dom, pressure, def_block, u, place_block))
        && !scratch.in_progress.contains(&u)
    {
        scratch.in_progress.push(u);
        let snap_nodes = nodes.len();
        let snap_leaves = new_live_leaves.len();
        let op_base = scratch.op_stack.len();
        host.module.values[ui].op.for_each_operand(|w| scratch.op_stack.push(w));
        let op_end = scratch.op_stack.len();
        let mut sub_ok = true;
        for idx in op_base..op_end {
            let w = scratch.op_stack[idx];
            if !plan_operand_dfs(
                host,
                dom,
                pinned,
                pressure,
                def_block,
                w,
                place_block,
                max_clone_nodes,
                depth + 1,
                nodes,
                new_live_leaves,
                scratch,
            ) {
                sub_ok = false;
                break;
            }
        }
        scratch.op_stack.truncate(op_base);
        scratch.in_progress.pop();
        if sub_ok && nodes.len() < max_clone_nodes {
            nodes.push(u);
            return true;
        }
        nodes.truncate(snap_nodes);
        new_live_leaves.truncate(snap_leaves);
    }

    if !new_live_leaves.contains(&u) {
        new_live_leaves.push(u);
    }
    true
}

pub(super) fn emit_clone_cone(
    host: &mut HostModule,
    plan_nodes: &[ValueId],
    mut map: FxMap<ValueId, ValueId>,
) -> (Vec<ValueId>, FxMap<ValueId, ValueId>) {
    let mut emitted = Vec::with_capacity(plan_nodes.len());
    for &orig in plan_nodes {
        let val = host.module.values[orig.index()].clone();
        let own = owner(host, orig);
        let new_id = clone_value(host, orig, val, own);
        host.module.for_each_value_use_mut(new_id, |_, u| {
            if let Some(&mapped) = map.get(u) {
                *u = mapped;
            }
        });
        map.insert(orig, new_id);
        emitted.push(new_id);
    }
    (emitted, map)
}

pub(super) fn record_emitted_leaf_uses(
    host: &HostModule,
    emitted: &[ValueId],
    place: usize,
    orig_limit: usize,
    cand_uses: &mut CandUses,
) {
    for &new_id in emitted {
        host.module.values[new_id.index()].op.for_each_operand(|opnd| {
            if opnd.index() >= orig_limit {
                return;
            }
            let Some(list) = cand_uses.get_mut(opnd) else {
                return;
            };
            if let Some(existing) = list.iter_mut().find(|u| u.block == place) {
                if existing.inst_users.last().copied() != Some(new_id) {
                    existing.inst_users.push(new_id);
                }
            } else {
                list.push(BlockCandUse {
                    block: place,
                    inst_users: vec![new_id],
                    term_use: false,
                    phi_succs: Vec::new(),
                    is_prov: false,
                });
            }
        });
    }
}

pub(super) fn rewrite_uses_in_blocks(
    host: &mut HostModule,
    consumers: &FxSet<usize>,
    rewrites: &FxMap<ValueId, ValueId>,
    cand_uses: &CandUses,
    orig_limit: usize,
) {
    for &orig in rewrites.keys() {
        let Some(uses) = cand_uses.get(orig) else {
            continue;
        };
        for info in uses {
            let u_blk = info.block;
            if !consumers.contains(&u_blk) {
                continue;
            }
            for &inst_id in &info.inst_users {
                if inst_id.index() >= orig_limit {
                    continue;
                }
                host.module.for_each_value_use_mut(inst_id, |site, opnd| {
                    if !provenance_site(site)
                        && let Some(&rep) = rewrites.get(opnd)
                    {
                        *opnd = rep;
                    }
                });
            }
            if info.term_use {
                match &mut host.module.blocks[u_blk].terminator {
                    Terminator::If { condition, .. } => {
                        if let Some(&rep) = rewrites.get(condition) {
                            *condition = rep;
                        }
                    }
                    Terminator::Switch { selector, .. } => {
                        if let Some(&rep) = rewrites.get(selector) {
                            *selector = rep;
                        }
                    }
                    _ => {}
                }
            }
            for &s in &info.phi_succs {
                let s_len = host.module.blocks[s].instructions.len();
                for idx in 0..s_len {
                    let phi_id = host.module.blocks[s].instructions[idx];
                    match &mut host.module.values[phi_id.index()].op {
                        Op::Phi(arms) => {
                            for (edge, arm) in arms.iter_mut() {
                                if edge.from.0 == u_blk
                                    && let Some(&rep) = rewrites.get(arm)
                                {
                                    *arm = rep;
                                }
                            }
                        }
                        Op::DescriptorPhi(_) => {}
                        _ => break,
                    }
                }
            }
        }
    }
}

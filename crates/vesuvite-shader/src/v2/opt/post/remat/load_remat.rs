use super::effect_chain::{
    Clobber, EffectChain, MAX_LOAD_CONSUMERS, MemDomain, blocks_domain, classify_clobber,
    is_load_proj, load_domain, module_read_only_buffers, module_read_only_images,
    sinkable_load_domain,
};
use super::pressure::{PressureState, UseBlocks};
use super::pure_remat::{
    BlockPosCache, CandUses, CloneConePlan, ClonePlanScratch, collect_candidate_uses,
    emit_clone_cone, plan_operand_clone_cone, record_emitted_leaf_uses, rewrite_uses_in_blocks,
};
use super::{
    LocalUsers, PinnedSet, RematConfig, block_insert_after_header, clone_value,
    collect_bundle_uses, compute_sink_insert_pos, count_block_uses_into, is_pure_clonable,
    is_pure_movable, update_use_blocks_after_sink,
};
use crate::v2::cfg::Dominance;
use crate::v2::host::{HostModule, MemEmitPlan};
use crate::v2::ir::{EffectId, FxMap, FxSet, HostOp, Module, Op, Ty, Value, ValueId};
use crate::v2::opt::post::owner;

pub(super) struct LoadPhaseResult {
    pub changed: bool,
    pub load_rewritten: bool,
    pub maybe_dead: Vec<ValueId>,
}

struct LoadCtx<'a> {
    dom: &'a Dominance,
    pinned: &'a PinnedSet,
    pressure: &'a PressureState,
    cfg: &'a RematConfig,
    ro_buffers: bool,
    ro_images: bool,
    any_demote: bool,
    loaded_of_mem: FxMap<ValueId, ValueId>,
    leader_load_effects: FxSet<ValueId>,
    block_clobber: Vec<Clobber>,
}

pub(super) fn run_sink_and_clone(
    host: &mut HostModule,
    dom: &Dominance,
    pinned: &PinnedSet,
    pressure: &PressureState,
    use_blocks: &mut [UseBlocks],
    cfg: &RematConfig,
    clone_budget: &mut usize,
) -> LoadPhaseResult {
    let Some(mut effect_chain) = EffectChain::new(&host.module) else {
        return LoadPhaseResult { changed: false, load_rewritten: false, maybe_dead: Vec::new() };
    };
    let mut loaded_of_mem: FxMap<ValueId, ValueId> = FxMap::default();
    let mut leader_load_effects: FxSet<ValueId> = FxSet::default();
    for (i, v) in host.module.values.iter().enumerate() {
        let id = ValueId(i as u32);
        if let Op::Loaded(EffectId(mem_id)) = v.op {
            if loaded_of_mem.insert(mem_id, id).is_some() {
                leader_load_effects.insert(mem_id);
            }
        } else if let Op::Host(HostOp::LeaderBroadcastLoad { after, .. }) = v.op {
            leader_load_effects.insert(after.0);
        }
    }
    let mut block_clobber = vec![Clobber::NONE; host.module.blocks.len()];
    let mut any_demote = false;
    for &b in &pressure.cfg.rpo_blocks {
        for &id in &host.module.blocks[b].instructions {
            block_clobber[b].merge(classify_clobber(&host.module.values[id.index()].op));
        }
        any_demote |= block_clobber[b].demote;
    }
    let lctx = LoadCtx {
        dom,
        pinned,
        pressure,
        cfg,
        ro_buffers: module_read_only_buffers(host),
        ro_images: module_read_only_images(host),
        any_demote,
        loaded_of_mem,
        leader_load_effects,
        block_clobber,
    };
    let mut local_users = LocalUsers::new(host.module.values.len());
    let mut path_scratch = PathScratch::new(host.module.blocks.len());
    let (sink_changed, moved_in_step1, def_block) =
        sink_ro_loads(host, &lctx, use_blocks, &mut local_users, &mut path_scratch, &mut effect_chain);
    let (clone_changed, maybe_dead) = if pressure.should_clone(cfg) {
        clone_immutable_loads(
            host,
            &lctx,
            &def_block,
            clone_budget,
            &moved_in_step1,
            &mut local_users,
            &mut path_scratch,
            &mut effect_chain,
        )
    } else {
        (false, Vec::new())
    };
    LoadPhaseResult {
        changed: sink_changed || clone_changed,
        load_rewritten: sink_changed || clone_changed,
        maybe_dead,
    }
}

#[inline]
fn block_has_mem(m: &Module, b: usize) -> bool {
    m.blocks[b].instructions.iter().any(|&id| matches!(m.values[id.index()].op, Op::Mem(_)))
}

struct PathScratch {
    stamp: Vec<u32>,
    mark: u32,
    stack: Vec<usize>,
}

impl PathScratch {
    fn new(n_blocks: usize) -> Self {
        Self { stamp: vec![0; n_blocks], mark: 0, stack: Vec::new() }
    }
}

fn sum_dwords(pressure: &PressureState, ids: impl IntoIterator<Item = ValueId>) -> (u32, u32) {
    let (mut tot, mut var) = (0u32, 0u32);
    for id in ids {
        let dw = pressure.dwords[id.index()];
        tot = tot.saturating_add(dw);
        if !pressure.uniform[id.index()] {
            var = var.saturating_add(dw);
        }
    }
    (tot, var)
}

#[allow(clippy::too_many_arguments)]
fn path_safe_for_domain(
    m: &Module,
    lctx: &LoadCtx<'_>,
    def_b: usize,
    eff_pos: usize,
    target: usize,
    insert_pos: usize,
    domain: MemDomain,
    scratch: &mut PathScratch,
) -> bool {
    if domain == MemDomain::Immutable && !lctx.any_demote {
        return true;
    }
    if blocks_domain(lctx.block_clobber[def_b], domain)
        && m.blocks[def_b].instructions[eff_pos + 1..]
            .iter()
            .any(|&id| blocks_domain(classify_clobber(&m.values[id.index()].op), domain))
    {
        return false;
    }
    if blocks_domain(lctx.block_clobber[target], domain)
        && m.blocks[target].instructions[..insert_pos]
            .iter()
            .any(|&id| blocks_domain(classify_clobber(&m.values[id.index()].op), domain))
    {
        return false;
    }
    scratch.mark = scratch.mark.wrapping_add(1);
    if scratch.mark == 0 {
        scratch.stamp.fill(0);
        scratch.mark = 1;
    }
    let mark = scratch.mark;
    scratch.stack.clear();
    for &p in &lctx.pressure.cfg.preds[target] {
        if p == target {
            if blocks_domain(lctx.block_clobber[target], domain) {
                return false;
            }
            continue;
        }
        if lctx.dom.dominates(def_b, p) && scratch.stamp[p] != mark {
            scratch.stamp[p] = mark;
            scratch.stack.push(p);
        }
    }
    while let Some(b) = scratch.stack.pop() {
        if b == def_b {
            continue;
        }
        if blocks_domain(lctx.block_clobber[b], domain) {
            return false;
        }
        for &p in &lctx.pressure.cfg.preds[b] {
            if lctx.dom.dominates(def_b, p) && scratch.stamp[p] != mark {
                scratch.stamp[p] = mark;
                scratch.stack.push(p);
            }
        }
    }
    true
}

fn sink_ro_loads(
    host: &mut HostModule,
    lctx: &LoadCtx<'_>,
    use_blocks: &mut [UseBlocks],
    local_users: &mut LocalUsers,
    path_scratch: &mut PathScratch,
    effect_chain: &mut EffectChain,
) -> (bool, Vec<bool>, Vec<Option<usize>>) {
    let pressure = lctx.pressure;
    let paired = !host.half_origin.is_empty() && !host.lowering_meta.single_owner_values;
    let mut def_block = pressure.def_block.clone();
    let mut moved = vec![false; host.module.values.len()];
    let mut pos = vec![u32::MAX; host.module.values.len()];
    let mut local_uses: FxMap<ValueId, u32> = FxMap::default();
    let mut changed = false;

    for &def_b in pressure.cfg.rpo_blocks.iter().rev() {
        if lctx.pinned.is_block(def_b) || !block_has_mem(&host.module, def_b) {
            continue;
        }
        let insts = host.module.blocks[def_b].instructions.clone();
        for (idx, &id) in insts.iter().enumerate() {
            pos[id.index()] = idx as u32;
        }
        local_users.rebuild(host, def_b, &pressure.inputs);
        count_block_uses_into(host, def_b, &pressure.inputs, &mut local_uses);

        for &eff_id in insts.iter().rev() {
            let ei = eff_id.index();
            if moved[ei] || lctx.pinned.is_value(eff_id) || lctx.leader_load_effects.contains(&eff_id) {
                continue;
            }
            let domain = match &host.module.values[ei].op {
                Op::Mem(a) => match sinkable_load_domain(host, eff_id, a, lctx.ro_buffers, lctx.ro_images) {
                    Some(d) if d != MemDomain::Other => d,
                    _ => continue,
                },
                _ => continue,
            };
            let Some(&loaded_id) = lctx.loaded_of_mem.get(&eff_id) else {
                continue;
            };
            let li = loaded_id.index();
            if moved[li]
                || lctx.pinned.is_value(loaded_id)
                || def_block[li] != Some(def_b)
                || pressure.used_by_term_or_phi_out[li]
            {
                continue;
            }
            let cur_eff_pos = pos[ei] as usize;
            if cur_eff_pos == u32::MAX as usize {
                continue;
            }
            let Some(mut consumer_cone) = collect_sink_consumers(
                host,
                lctx,
                def_b,
                cur_eff_pos,
                &pos,
                local_users,
                &moved,
                &def_block,
                use_blocks,
                loaded_id,
            ) else {
                continue;
            };
            let mut ext_use_blocks = Vec::new();
            let mut ext_outputs = Vec::new();
            for x in std::iter::once(loaded_id).chain(consumer_cone.iter().copied()) {
                let mut has_ext = false;
                use_blocks[x.index()].for_each(|ub| {
                    if ub != def_b {
                        has_ext = true;
                        if !ext_use_blocks.contains(&ub) {
                            ext_use_blocks.push(ub);
                        }
                    }
                });
                if has_ext {
                    ext_outputs.push(x);
                }
            }
            let (saved_dw, saved_var_dw) = sum_dwords(pressure, ext_outputs.iter().copied());
            if ext_use_blocks.is_empty() || saved_dw == 0 {
                continue;
            }
            let Some(target) = pressure.target_for_uses(lctx.dom, lctx.pinned, def_b, &ext_use_blocks) else {
                continue;
            };
            if target == def_b
                || !lctx.dom.dominates(def_b, target)
                || !pressure.same_or_outer_loop(def_b, target)
                || lctx.pinned.is_block(target)
                || !ext_outputs.iter().any(|&x| pressure.sink_relieves_hot_block(lctx.dom, x, def_b, target))
            {
                continue;
            }
            let Some(mut addr_cone) = collect_sink_addr_cone(
                host,
                lctx,
                &def_block,
                &moved,
                &pos,
                def_b,
                cur_eff_pos,
                target,
                eff_id,
                loaded_id,
                &consumer_cone,
                paired,
                saved_dw,
                saved_var_dw,
            ) else {
                continue;
            };

            addr_cone.sort_unstable_by_key(|x| pressure.def_pos[x.index()]);
            consumer_cone.sort_unstable_by_key(|x| pressure.def_pos[x.index()]);
            let mut bundle = Vec::with_capacity(addr_cone.len() + 2 + consumer_cone.len());
            bundle.extend(&addr_cone);
            bundle.push(eff_id);
            bundle.push(loaded_id);
            bundle.extend(&consumer_cone);
            let bundle_set: FxSet<ValueId> = bundle.iter().copied().collect();

            let (ext_uses, internal_uses) =
                collect_bundle_uses(host, paired, &bundle, &bundle_set, Some(eff_id));
            if bundle.iter().any(|&x| {
                x != eff_id && local_uses.get(&x).copied().unwrap_or(0) != internal_uses.get(&x).copied().unwrap_or(0)
            }) {
                continue;
            }
            if ext_uses.keys().any(|&w| !def_block[w.index()].is_some_and(|db| lctx.dom.dominates(db, target))) {
                continue;
            }
            let Some(insert_at) = compute_sink_insert_pos(host, paired, target, &bundle_set, &ext_uses) else {
                continue;
            };
            if !effect_chain.has_effect_before(&host.module, target, insert_at)
                || !path_safe_for_domain(
                    &host.module,
                    lctx,
                    def_b,
                    cur_eff_pos,
                    target,
                    insert_at,
                    domain,
                    path_scratch,
                )
            {
                continue;
            }

            if !effect_chain.splice_out_effect_at(&mut host.module, def_b, cur_eff_pos, eff_id) {
                continue;
            }
            host.module.blocks[def_b].instructions.retain(|x| !bundle_set.contains(x));
            for &x in &bundle {
                pos[x.index()] = u32::MAX;
            }
            for (idx, &id) in host.module.blocks[def_b].instructions.iter().enumerate() {
                pos[id.index()] = idx as u32;
            }
            effect_chain.splice_in_effect(&mut host.module, target, insert_at, eff_id);
            host.module.blocks[target]
                .instructions
                .splice(insert_at..insert_at, bundle.iter().copied());
            for &x in &bundle {
                moved[x.index()] = true;
                def_block[x.index()] = Some(target);
            }
            update_use_blocks_after_sink(def_b, target, &ext_uses, &mut local_uses, use_blocks);
            changed = true;
        }

        for &id in &host.module.blocks[def_b].instructions {
            pos[id.index()] = u32::MAX;
        }
    }
    (changed, moved, def_block)
}

#[allow(clippy::too_many_arguments)]
fn collect_sink_consumers(
    host: &HostModule,
    lctx: &LoadCtx<'_>,
    def_b: usize,
    eff_pos: usize,
    pos: &[u32],
    local_users: &LocalUsers,
    moved: &[bool],
    def_block: &[Option<usize>],
    use_blocks: &[UseBlocks],
    loaded_id: ValueId,
) -> Option<Vec<ValueId>> {
    let mut cone = Vec::new();
    let mut prod_set: FxSet<ValueId> = FxSet::default();
    prod_set.insert(loaded_id);
    let mut wl = vec![loaded_id];
    let mut aborted = false;
    while let Some(cur) = wl.pop() {
        local_users.for_each(cur, |u| {
            if aborted || prod_set.contains(&u) {
                return;
            }
            if moved[u.index()] {
                if !def_block[u.index()].is_some_and(|ub| ub != def_b && use_blocks[cur.index()].contains(ub)) {
                    aborted = true;
                }
                return;
            }
            let cond_before_eff = |c: ValueId| {
                def_block[c.index()] != Some(def_b)
                    || (pos[c.index()] != u32::MAX && (pos[c.index()] as usize) < eff_pos)
            };
            if !is_load_proj(
                &host.module,
                &host.module.values[u.index()].op,
                &prod_set,
                true,
                cond_before_eff,
            )
                || !is_pure_movable(host, lctx.pinned, u)
                || lctx.pressure.used_by_term_or_phi_out[u.index()]
                || cone.len() >= MAX_LOAD_CONSUMERS
            {
                aborted = true;
                return;
            }
            cone.push(u);
            prod_set.insert(u);
            wl.push(u);
        });
        if aborted {
            return None;
        }
    }
    Some(cone)
}

#[inline]
pub(super) fn dead_mem_lanes(host: &HostModule, eff_id: ValueId) -> Option<ValueId> {
    if !host.lowering_meta.predicates_lowered {
        return None;
    }
    match &host.module.values[eff_id.index()].op {
        Op::Mem(a) => Some(a.lanes.0),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_sink_addr_cone(
    host: &HostModule,
    lctx: &LoadCtx<'_>,
    def_block: &[Option<usize>],
    moved: &[bool],
    pos: &[u32],
    def_b: usize,
    cur_eff_pos: usize,
    target: usize,
    eff_id: ValueId,
    loaded_id: ValueId,
    consumers: &[ValueId],
    paired: bool,
    saved_dw: u32,
    saved_var_dw: u32,
) -> Option<Vec<ValueId>> {
    let pressure = lctx.pressure;
    let dead_lanes = dead_mem_lanes(host, eff_id);
    if let Some(lanes) = dead_lanes
        && !def_block[lanes.index()].is_some_and(|db| lctx.dom.dominates(db, target))
    {
        return None;
    }
    let mut addr_cone = Vec::new();
    let mut addr_set: FxSet<ValueId> = FxSet::default();
    let mut cone_op_uses: FxMap<ValueId, u32> = FxMap::default();
    let mut wl = Vec::new();
    let paired_eff = paired && !host.is_lowered_serial_effect(eff_id);
    let mut skipped_lanes = false;

    host.module.values[eff_id.index()].op.for_each_operand(|u| {
        if host.module.values[u.index()].ty == Ty::Effect {
            return;
        }
        if dead_lanes == Some(u) && !std::mem::replace(&mut skipped_lanes, true) {
            return;
        }
        *cone_op_uses.entry(u).or_insert(0) += 1;
        wl.push(u);
        if paired_eff {
            let hi = host.high_of(u);
            if hi != u {
                *cone_op_uses.entry(hi).or_insert(0) += 1;
            }
        }
    });

    if !consumers.is_empty() {
        let mut consumer_set: FxSet<ValueId> = FxSet::default();
        consumer_set.insert(loaded_id);
        consumer_set.extend(consumers.iter().copied());
        for &c in consumers {
            host.module.values[c.index()].op.for_each_operand(|u| {
                if !consumer_set.contains(&u) {
                    *cone_op_uses.entry(u).or_insert(0) += 1;
                    wl.push(u);
                }
            });
        }
    }

    while addr_cone.len() < lctx.cfg.max_cone_nodes
        && let Some(u) = wl.pop()
    {
        let ui = u.index();
        if addr_set.contains(&u)
            || moved[ui]
            || def_block[ui] != Some(def_b)
            || pos[ui] == u32::MAX
            || (pos[ui] as usize) >= cur_eff_pos
            || pressure.used_by_term_or_phi_out[ui]
            || !is_pure_movable(host, lctx.pinned, u)
            || cone_op_uses.get(&u).copied().unwrap_or(0) != pressure.use_count[ui]
        {
            continue;
        }
        addr_cone.push(u);
        addr_set.insert(u);
        host.module.values[ui].op.for_each_operand(|w| {
            *cone_op_uses.entry(w).or_insert(0) += 1;
            wl.push(w);
        });
    }

    let mut boundary_ids = Vec::new();
    for &w in cone_op_uses.keys() {
        if addr_set.contains(&w) {
            continue;
        }
        let wi = w.index();
        if !def_block[wi].is_some_and(|db| lctx.dom.dominates(db, target)) {
            return None;
        }
        if pressure.dwords[wi] > 0 && !pressure.is_live_in(target, w) && def_block[wi] != Some(target) {
            boundary_ids.push(w);
        }
    }
    let (boundary_dw, boundary_var_dw) = sum_dwords(pressure, boundary_ids);
    (boundary_dw < saved_dw || (saved_var_dw > 0 && boundary_var_dw < saved_var_dw)).then_some(addr_cone)
}

struct LoadCand {
    def_b: usize,
    eff_id: ValueId,
    loaded_id: ValueId,
    projs: Vec<ValueId>,
    hot_targets: Vec<ValueId>,
}

#[allow(clippy::too_many_arguments)]
fn clone_immutable_loads(
    host: &mut HostModule,
    lctx: &LoadCtx<'_>,
    def_block: &[Option<usize>],
    clone_budget: &mut usize,
    moved_in_step1: &[bool],
    local_users: &mut LocalUsers,
    path_scratch: &mut PathScratch,
    effect_chain: &mut EffectChain,
) -> (bool, Vec<ValueId>) {
    let pressure = lctx.pressure;
    if *clone_budget < 2 || pressure.hot_blocks.is_empty() {
        return (false, Vec::new());
    }
    let n_orig = host.module.values.len();
    let paired = !host.half_origin.is_empty() && !host.lowering_meta.single_owner_values;
    let mut cands = Vec::new();
    let mut tracked_uses = CandUses::new(n_orig);

    for &def_b in pressure.cfg.rpo_blocks.iter().rev() {
        if !block_has_mem(&host.module, def_b) {
            continue;
        }
        local_users.rebuild(host, def_b, &pressure.inputs);
        for &eff_id in host.module.blocks[def_b].instructions.iter().rev() {
            let ei = eff_id.index();
            if ei >= n_orig
                || moved_in_step1[ei]
                || lctx.pinned.is_value(eff_id)
                || lctx.leader_load_effects.contains(&eff_id)
            {
                continue;
            }
            if !matches!(&host.module.values[ei].op, Op::Mem(a) if load_domain(host, eff_id, a, lctx.ro_buffers) == Some(MemDomain::Immutable)) {
                continue;
            }
            let Some(&loaded_id) = lctx.loaded_of_mem.get(&eff_id) else {
                continue;
            };
            let li = loaded_id.index();
            if li >= n_orig
                || moved_in_step1[li]
                || lctx.pinned.is_value(loaded_id)
                || host.module.values[li].guard.is_some()
                || pressure.def_block[li] != Some(def_b)
                || pressure.dwords[li] == 0
                || pressure.dwords[li] > lctx.cfg.max_load_clone_dwords
            {
                continue;
            }
            let mut projs = Vec::new();
            let mut prod_set: FxSet<ValueId> = FxSet::default();
            prod_set.insert(loaded_id);
            let mut wl = vec![loaded_id];
            while let Some(cur) = wl.pop() {
                local_users.for_each(cur, |u| {
                    let ui = u.index();
                    if ui < n_orig
                        && !moved_in_step1[ui]
                        && !prod_set.contains(&u)
                        && projs.len() < MAX_LOAD_CONSUMERS
                        && is_load_proj(&host.module, &host.module.values[ui].op, &prod_set, false, |c| {
                            pressure.def_block[c.index()] != Some(def_b)
                                || pressure.def_pos[c.index()] < pressure.def_pos[ei]
                        })
                        && is_pure_clonable(host, lctx.pinned, u)
                    {
                        projs.push(u);
                        prod_set.insert(u);
                        wl.push(u);
                    }
                });
            }
            projs.sort_unstable_by_key(|p| pressure.def_pos[p.index()]);
            let hot_targets: Vec<ValueId> = std::iter::once(loaded_id)
                .chain(projs.iter().copied())
                .filter(|&x| pressure.is_live_at_any_hot_block(x))
                .collect();
            if hot_targets.is_empty() {
                continue;
            }
            for &t in &hot_targets {
                tracked_uses.register(t);
            }
            cands.push(LoadCand { def_b, eff_id, loaded_id, projs, hot_targets });
        }
    }
    if cands.is_empty() {
        return (false, Vec::new());
    }
    collect_candidate_uses(host, lctx.dom, pressure, &mut tracked_uses);
    let mut pos_cache = BlockPosCache::new(n_orig, host.module.blocks.len());
    let mut plan_scratch = ClonePlanScratch::default();

    let mut changed = false;
    let mut maybe_dead = Vec::new();
    for cand in cands {
        if *clone_budget < 2 {
            break;
        }
        if try_clone_one_load(
            host,
            lctx,
            def_block,
            &cand,
            paired,
            clone_budget,
            &mut tracked_uses,
            &mut pos_cache,
            &mut plan_scratch,
            path_scratch,
            effect_chain,
        ) {
            maybe_dead.extend(&cand.projs);
            maybe_dead.push(cand.loaded_id);
            maybe_dead.push(cand.eff_id);
            changed = true;
        }
    }
    (changed, maybe_dead)
}

fn first_use_pos_for_targets(
    m: &Module,
    pos_cache: &mut BlockPosCache,
    tracked_uses: &CandUses,
    block: usize,
    targets: &[ValueId],
    min_pos: usize,
) -> Option<usize> {
    let mut best: Option<usize> = None;
    for &t in targets {
        if let Some(info) = tracked_uses.get(t).and_then(|list| list.iter().find(|u| u.block == block))
            && let Some(p) = pos_cache.first_use_pos(m, block, &info.inst_users, min_pos)
        {
            best = Some(best.map_or(p, |cur| cur.min(p)));
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn try_clone_one_load(
    host: &mut HostModule,
    lctx: &LoadCtx<'_>,
    def_block: &[Option<usize>],
    cand: &LoadCand,
    paired: bool,
    clone_budget: &mut usize,
    tracked_uses: &mut CandUses,
    pos_cache: &mut BlockPosCache,
    plan_scratch: &mut ClonePlanScratch,
    path_scratch: &mut PathScratch,
    effect_chain: &mut EffectChain,
) -> bool {
    let pressure = lctx.pressure;
    let def_b = cand.def_b;
    let Some(cur_eff_pos) = pos_cache.pos_of(&host.module, def_b, cand.eff_id) else {
        return false;
    };

    let mut groups: FxMap<usize, Vec<usize>> = FxMap::default();
    let mut group_order = Vec::new();
    let mut group_needed: FxMap<usize, FxSet<ValueId>> = FxMap::default();
    for &t in &cand.hot_targets {
        let Some(uses) = tracked_uses.get(t) else {
            continue;
        };
        for info in uses {
            let u_blk = info.block;
            if u_blk == def_b {
                continue;
            }
            let past_hot = if !pressure.consumer_past_hot(lctx.dom, t, def_b, u_blk) {
                false
            } else if pressure.consumer_past_prior_hot(lctx.dom, t, def_b, u_blk) {
                true
            } else {
                let hdr = block_insert_after_header(&host.module, u_blk);
                first_use_pos_for_targets(&host.module, pos_cache, tracked_uses, u_blk, &cand.hot_targets, hdr)
                    .is_none_or(|p| p > hdr + 4)
            };
            if !past_hot {
                continue;
            }
            if info.is_prov {
                return false;
            }
            let Some(place) = pressure.place_for_consumer(lctx.dom, lctx.pinned, def_b, u_blk) else {
                return false;
            };
            let list = groups.entry(place).or_insert_with(|| {
                group_order.push(place);
                Vec::new()
            });
            if !list.contains(&u_blk) {
                list.push(u_blk);
            }
            group_needed.entry(place).or_default().insert(t);
        }
    }
    if group_order.is_empty() || group_order.len() > lctx.cfg.max_load_clone_sites {
        return false;
    }

    let dead_lanes = dead_mem_lanes(host, cand.eff_id);
    if let Some(lanes) = dead_lanes {
        let Some(db) = def_block.get(lanes.index()).copied().flatten() else {
            return false;
        };
        if group_order.iter().any(|&place| db == place || !lctx.dom.dominates(db, place)) {
            return false;
        }
    }

    let paired_eff = paired && !host.is_lowered_serial_effect(cand.eff_id);
    let mut seed_ops = Vec::new();
    let mut paired_highs = Vec::new();
    let mut skipped_lanes = false;
    host.module.values[cand.eff_id.index()].op.for_each_operand(|u| {
        if host.module.values[u.index()].ty == Ty::Effect {
            return;
        }
        if dead_lanes == Some(u) && !std::mem::replace(&mut skipped_lanes, true) {
            return;
        }
        if !seed_ops.contains(&u) {
            seed_ops.push(u);
        }
        if paired_eff {
            let hi = host.high_of(u);
            if hi != u && !paired_highs.contains(&hi) {
                paired_highs.push(hi);
            }
        }
    });

    let mut plans: Vec<(usize, usize, CloneConePlan, Vec<ValueId>)> = Vec::new();
    let mut total_new_clones = 0usize;
    let mut all_new_leaves: FxSet<ValueId> = FxSet::default();
    for &place in &group_order {
        if paired_highs.iter().any(|&hi| !pressure.is_live_in(place, hi)) {
            return false;
        }
        let consumers = &groups[&place];
        let hdr = block_insert_after_header(&host.module, place);
        let insert_pos = if consumers.contains(&place) {
            first_use_pos_for_targets(&host.module, pos_cache, tracked_uses, place, &cand.hot_targets, hdr)
                .unwrap_or(host.module.blocks[place].instructions.len())
        } else {
            host.module.blocks[place].instructions.len()
        };
        if !effect_chain.has_effect_before(&host.module, place, insert_pos)
            || !path_safe_for_domain(
                &host.module,
                lctx,
                def_b,
                cur_eff_pos,
                place,
                insert_pos,
                MemDomain::Immutable,
                path_scratch,
            )
        {
            return false;
        }
        let needed_projs = closure_projs(&host.module, &cand.projs, cand.loaded_id, &group_needed[&place]);
        let needed_set: FxSet<ValueId> = needed_projs.iter().copied().collect();
        let mut place_seeds = seed_ops.clone();
        for &p in &needed_projs {
            host.module.values[p.index()].op.for_each_operand(|u| {
                if u != cand.loaded_id && !needed_set.contains(&u) && !place_seeds.contains(&u) {
                    place_seeds.push(u);
                }
            });
        }
        let Some(plan) = plan_operand_clone_cone(
            host,
            lctx.dom,
            lctx.pinned,
            pressure,
            def_block,
            &place_seeds,
            place,
            lctx.cfg.max_clone_cone_nodes,
            plan_scratch,
        ) else {
            return false;
        };
        total_new_clones += plan.nodes.len() + 2 + needed_projs.len();
        all_new_leaves.extend(&plan.new_live_leaves);
        plans.push((place, insert_pos, plan, needed_projs));
    }
    if total_new_clones > *clone_budget {
        return false;
    }
    let (saved_dw, saved_var_dw) = sum_dwords(pressure, cand.hot_targets.iter().copied());
    let (added_dw, added_var_dw) = sum_dwords(pressure, all_new_leaves.iter().copied());
    if !(added_dw < saved_dw || (saved_var_dw > 0 && added_var_dw < saved_var_dw && added_dw <= saved_dw)) {
        return false;
    }

    let orig_plan = host.mem_meta.mem_plan.get(&cand.eff_id).copied();
    let eff_owner = owner(host, cand.eff_id);
    let ld_owner = owner(host, cand.loaded_id);
    let ld_ty = host.module.values[cand.loaded_id.index()].ty;
    let ld_offset = host.module.values[cand.loaded_id.index()].offset;

    for (place, insert_pos, plan, needed_projs) in plans {
        let orig_limit = host.module.values.len();
        let consumers: FxSet<usize> = groups[&place].iter().copied().collect();
        let (mut emitted, mut map) = emit_clone_cone(host, &plan.nodes, FxMap::default());
        let mem_val = host.module.values[cand.eff_id.index()].clone();
        let e_clone = clone_value(host, cand.eff_id, mem_val, eff_owner);
        host.module.for_each_value_use_mut(e_clone, |_, u| {
            if let Some(&mapped) = map.get(u) {
                *u = mapped;
            }
        });
        if let Some(p) = orig_plan {
            host.mem_meta.mem_plan.insert(e_clone, MemEmitPlan { already_guarded: false, ..p });
        }
        let v_clone = clone_value(
            host,
            cand.loaded_id,
            Value { offset: ld_offset, ty: ld_ty, op: Op::Loaded(EffectId(e_clone)), guard: None },
            ld_owner,
        );
        map.insert(cand.loaded_id, v_clone);
        emitted.push(e_clone);
        emitted.push(v_clone);

        let mut rewrites: FxMap<ValueId, ValueId> = FxMap::default();
        if group_needed[&place].contains(&cand.loaded_id) {
            rewrites.insert(cand.loaded_id, v_clone);
        }
        for p in needed_projs {
            let p_val = host.module.values[p.index()].clone();
            let p_clone = clone_value(host, p, p_val, owner(host, p));
            host.module.for_each_value_use_mut(p_clone, |_, u| {
                if let Some(&mapped) = map.get(u) {
                    *u = mapped;
                }
            });
            map.insert(p, p_clone);
            emitted.push(p_clone);
            if group_needed[&place].contains(&p) {
                rewrites.insert(p, p_clone);
            }
        }
        effect_chain.splice_in_effect(&mut host.module, place, insert_pos, e_clone);
        rewrite_uses_in_blocks(host, &consumers, &rewrites, tracked_uses, orig_limit);
        record_emitted_leaf_uses(host, &emitted, place, orig_limit, tracked_uses);
        host.module.blocks[place].instructions.splice(insert_pos..insert_pos, emitted);
        pos_cache.mark_dirty(place);
    }
    *clone_budget = clone_budget.saturating_sub(total_new_clones);
    true
}

fn closure_projs(m: &Module, projs: &[ValueId], loaded_id: ValueId, needed: &FxSet<ValueId>) -> Vec<ValueId> {
    let mut keep: FxSet<ValueId> = FxSet::default();
    let mut wl: Vec<ValueId> = needed.iter().copied().filter(|&x| x != loaded_id).collect();
    while let Some(p) = wl.pop() {
        if !keep.insert(p) {
            continue;
        }
        m.values[p.index()].op.for_each_operand(|u| {
            if u != loaded_id && projs.contains(&u) {
                wl.push(u);
            }
        });
    }
    projs.iter().copied().filter(|p| keep.contains(p)).collect()
}

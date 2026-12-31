use super::{PostCtx, alloc_value};
use crate::v2::cfg::{Block, BlockId, Dominance, Edge, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{Phase, V2Error, WaveModel, refuse};
use crate::v2::host::{BlockImage, BlockRemap, HostModule, HostRemap, PostRemap, SliceOwner};
use crate::v2::ir::{
    Address, EffectId, FxMap, FxSet, HostOp, ImageOp, MemOp, MemSpace, Module, Op, Ty, UseSite,
    Value, ValueId,
};
use crate::v2::pass::PassSpec;
use crate::v2::schedule::{predicate_parts, pure_image_read_op};

#[cfg(test)]
mod tests;
#[cfg(test)]
mod w21_tests;

pub(in crate::v2) const SPEC: PassSpec = PassSpec::optional("post::image_guard_coalesce", Phase::Wave);

pub(in crate::v2) fn run(host: &mut HostModule, _ctx: &PostCtx<'_>) -> Result<HostRemap, V2Error> {
    let old_values = host.module.values.len();
    let old_blocks = host.module.blocks.len();
    if host.model == WaveModel::LanePairs {
        host.lowering_meta.guards_coalesced = true;
        return Ok(HostRemap::identity(old_values, old_blocks));
    }

    let mut eligible_guarded_count = 0usize;
    for v in &host.module.values {
        if v.guard.is_none()
            && let Op::Mem(a) = &v.op
            && a.guard.is_some()
            && eligible_mem_op(&v.op)
        {
            eligible_guarded_count += 1;
            if eligible_guarded_count >= 2 {
                break;
            }
        }
    }
    if eligible_guarded_count < 2 {
        host.lowering_meta.guards_coalesced = true;
        verify_coalesced_guards(host)?;
        return Ok(HostRemap::identity(old_values, old_blocks));
    }

    let dom = Dominance::forward(&host.module);
    let mut excluded = collect_excluded_blocks(host);
    let mut region_counts = vec![0u32; old_blocks];
    scan_regions(&host.module.regions, &mut excluded, &mut region_counts);
    let mut loaded_map = scan_loaded_projections(&host.module);
    let mut pending = PendingRewrites::default();

    let mut block_images: Vec<BlockImage> = (0..old_blocks).map(|i| BlockImage::Kept(BlockId(i))).collect();
    for bi in 0..old_blocks {
        let orig = BlockId(bi);
        if !dom.reachable(bi) || excluded[bi] || region_counts[bi] != 1 {
            continue;
        }
        let has_scratch = host.module.blocks[bi].instructions.iter().any(|&id| {
            matches!(
                host.module.values[id.index()].op,
                Op::Host(
                    HostOp::ScratchStore { .. }
                        | HostOp::ScratchLoad { .. }
                        | HostOp::WorkgroupBarrier { slot: Some(_), .. }
                )
            )
        });
        let mut cur = orig;
        while let Some(group) = find_coalesce_group(host, cur, &loaded_map, has_scratch) {
            cur = split_block_with_group(host, cur, group, &mut loaded_map, &mut pending)?;
        }
        if cur != orig {
            block_images[bi] = BlockImage::Split { entry: orig, exit: cur };
        }
    }

    apply_pending_rewrites(host, &pending);

    let block_remap = BlockRemap::from_images(block_images, host.module.blocks.len());
    if !block_remap.is_identity() {
        host.apply_block_remap(&block_remap)?;
    }
    host.lowering_meta.guards_coalesced = true;
    verify_coalesced_guards(host)?;
    Ok(HostRemap {
        values: PostRemap::grown(old_values, host.module.values.len()),
        blocks: block_remap,
    })
}

pub(in crate::v2) fn verify_coalesced_guards(host: &HostModule) -> Result<(), V2Error> {
    if !host.mem_meta.mem_plan.values().any(|p| p.already_guarded) {
        return Ok(());
    }
    let fail = |msg| refuse(Phase::Wave, msg);
    let ensure = |ok, msg| if ok { Ok(()) } else { Err(refuse(Phase::Wave, msg)) };
    let m = &host.module;
    let mut guard_diamonds = vec![None; m.blocks.len()];
    collect_guard_diamonds(&m.regions, &mut guard_diamonds);
    let dom = Dominance::forward(m);
    let mut placed_block: Vec<Option<BlockId>> = vec![None; m.values.len()];
    let mut loaded_by_effect: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    for (bi, blk) in m.blocks.iter().enumerate() {
        for &id in &blk.instructions {
            if let Some(slot) = placed_block.get_mut(id.index()) { *slot = Some(BlockId(bi)); }
            if let Some(v) = m.values.get(id.index()) && let Op::Loaded(EffectId(eff)) = v.op {
                loaded_by_effect.entry(eff).or_default().push(id);
            }
        }
    }
    let mut loaded_target_idx = vec![u32::MAX; m.values.len()];
    let mut loaded_targets: Vec<(BlockId, BlockId, EdgeId)> = Vec::new();
    for (&vid, plan) in &host.mem_meta.mem_plan {
        if !plan.already_guarded { continue; }
        let v = m.values.get(vid.index()).ok_or_else(|| fail("already_guarded value out of bounds"))?;
        let Op::Mem(a) = &v.op else { return Err(fail("already_guarded set on non-memory op")); };
        ensure(a.guard.is_none() && v.guard.is_none(), "already_guarded memory op still carries a guard")?;
        let b = placed_block.get(vid.index()).copied().flatten().ok_or_else(|| fail("already_guarded memory op is not placed"))?;
        ensure(b != m.entry, "already_guarded memory op placed in entry block")?;
        let (hdr, merge) = guard_diamonds.get(b.0).copied().flatten().ok_or_else(|| fail("already_guarded memory op outside structured If guard diamond"))?;
        ensure(hdr != b && dom.reachable(b.0) && dom.dominates(hdr.0, b.0), "already_guarded memory op not dominated by If header")?;
        let Some(Terminator::If { condition, yes: ye, no: ne }) = m.blocks.get(hdr.0).map(|blk| &blk.terminator) else {
            return Err(fail("already_guarded If header missing If terminator"));
        };
        ensure(ye.to == b && ne.to != b, "already_guarded block is not exclusive If yes target")?;
        let cond_v = m.values.get(condition.index()).ok_or_else(|| fail("already_guarded If condition out of bounds"))?;
        ensure(cond_v.ty == Ty::BOOL && cond_v.op != Op::Bits(0), "already_guarded If condition must be non-false bool")?;
        let cond_blk = placed_block.get(condition.index()).copied().flatten().ok_or_else(|| fail("already_guarded If condition is not placed"))?;
        ensure(dom.dominates(cond_blk.0, hdr.0), "already_guarded If condition does not dominate header")?;
        let jumps_merge = merge != b && merge != hdr && merge.0 < m.blocks.len()
            && matches!(&m.blocks[b.0].terminator, Terminator::Jump(e) if e.to == merge);
        ensure(jumps_merge, "already_guarded block must jump directly to merge")?;
        let else_edge = if ne.to == merge {
            EdgeId { from: hdr, successor: 1 }
        } else if m.blocks.get(ne.to.0).is_some_and(|eb| matches!(&eb.terminator, Terminator::Jump(e2) if e2.to == merge)) {
            EdgeId { from: ne.to, successor: 0 }
        } else {
            return Err(fail("already_guarded If else arm does not reach merge"));
        };
        for &loaded_id in loaded_by_effect.get(&vid).into_iter().flatten() {
            ensure(placed_block.get(loaded_id.index()).copied().flatten() == Some(b), "already_guarded Loaded projection placed outside guarded block")?;
            loaded_target_idx[loaded_id.index()] = loaded_targets.len() as u32;
            loaded_targets.push((b, merge, else_edge));
        }
    }
    verify_guarded_loaded_uses(m, &loaded_target_idx, &loaded_targets)
}

fn verify_guarded_loaded_uses(
    m: &Module,
    loaded_target_idx: &[u32],
    loaded_targets: &[(BlockId, BlockId, EdgeId)],
) -> Result<(), V2Error> {
    if loaded_targets.is_empty() { return Ok(()); }
    let target_of = |u: ValueId| -> Option<(BlockId, BlockId, EdgeId)> {
        let idx = loaded_target_idx.get(u.index()).copied().unwrap_or(u32::MAX);
        (idx != u32::MAX).then(|| loaded_targets[idx as usize])
    };
    let is_zero = |id: ValueId| m.values.get(id.index()).is_some_and(|v| v.op == Op::Bits(0) && v.guard.is_none());
    for (bi, blk) in m.blocks.iter().enumerate() {
        let cur = BlockId(bi);
        let escapes_ctrl = |u: ValueId| target_of(u).is_some_and(|(b, _, _)| b != cur);
        if escapes_ctrl(blk.exec.0)
            || blk.terminator.edges().any(|e| escapes_ctrl(e.exec.0))
            || matches!(&blk.terminator, Terminator::If { condition: c, .. } | Terminator::Switch { selector: c, .. } if escapes_ctrl(*c))
        {
            return Err(refuse(Phase::Wave, "already_guarded Loaded projection escapes into control flow"));
        }
        for &uid in &blk.instructions {
            let Some(uval) = m.values.get(uid.index()) else { continue };
            let mut bad = false;
            uval.for_each_input(|used| {
                let Some((body, merge, else_edge)) = target_of(used) else { return };
                if bad || cur == body { return; }
                let body_arm = (EdgeId { from: body, successor: 0 }, used);
                let ok = cur == merge && uval.guard.is_none() && matches!(
                    &uval.op,
                    Op::Phi(arms) if arms.len() == 2
                        && ((arms[0] == body_arm && arms[1].0 == else_edge && is_zero(arms[1].1))
                            || (arms[1] == body_arm && arms[0].0 == else_edge && is_zero(arms[0].1)))
                );
                bad |= !ok;
            });
            if bad {
                return Err(refuse(Phase::Wave, "already_guarded Loaded projection escapes outside zero-merge phi"));
            }
        }
    }
    Ok(())
}

#[derive(Default)]
struct PendingRewrites {
    loaded: Vec<(ValueId, ValueId)>,
    effects: Vec<(ValueId, ValueId)>,
}

fn apply_pending_rewrites(host: &mut HostModule, pending: &PendingRewrites) {
    if pending.loaded.is_empty() && pending.effects.is_empty() {
        return;
    }
    let n_vals = host.module.values.len();
    let mut replace_to = vec![u32::MAX; n_vals];
    let mut is_moved_load = vec![false; n_vals];
    for &(loaded, phi) in &pending.loaded {
        replace_to[loaded.index()] = phi.0;
        is_moved_load[loaded.index()] = true;
    }
    for &(last_eff, merge_eff) in &pending.effects {
        replace_to[last_eff.index()] = merge_eff.0;
    }
    host.module.for_each_use_mut(|site, v| {
        let vi = v.index();
        let rep = replace_to[vi];
        if rep == u32::MAX {
            return;
        }
        let target = ValueId(rep);
        if matches!(site, UseSite::PhiArm(id, _) if id == target) {
            return;
        }
        if !is_moved_load[vi]
            && matches!(site, UseSite::Operand(id, _) if is_moved_load[id.index()])
        {
            return;
        }
        *v = target;
    });
    if !pending.loaded.is_empty() {
        host.map_metadata_uses(|v| {
            let vi = v.index();
            if vi < is_moved_load.len() && is_moved_load[vi] {
                ValueId(replace_to[vi])
            } else {
                v
            }
        });
    }
}

struct LoadedMap {
    by_effect: FxMap<ValueId, Vec<ValueId>>,
    block_of: Vec<u32>,
    guarded_effects: Vec<bool>,
}

struct CoalesceGroup {
    start_idx: usize,
    end_idx: usize,
    pred: ValueId,
    pre_eff: ValueId,
    group_ops: Vec<ValueId>,
    committed_pre: Vec<ValueId>,
    committed_post: Vec<ValueId>,
}

fn alloc_phi(host: &mut HostModule, offset: usize, ty: Ty, arms: Vec<(EdgeId, ValueId)>) -> ValueId {
    alloc_value(host, Value { offset, ty, op: Op::Phi(arms), guard: None }, SliceOwner::Shared)
}

fn collect_excluded_blocks(host: &HostModule) -> Vec<bool> {
    let n = host.module.blocks.len();
    let mut excluded = vec![false; n];
    let mut mark = |b: BlockId| {
        if b.0 < n {
            excluded[b.0] = true;
        }
    };
    for b in host.serial_blocks() {
        mark(b);
    }
    for r in &host.lowered_rendezvous {
        for b in [r.header, r.yes_entry, r.no_entry, r.merge] {
            mark(b);
        }
        if let Some(b) = r.after_yes {
            mark(b);
        }
        for &b in r.yes_blocks.iter().chain(&r.no_blocks) {
            mark(b);
        }
    }
    for rl in &host.lowered_rendezvous_loops {
        for b in [rl.header, rl.continuing, rl.merge] {
            mark(b);
        }
        for &b in &rl.blocks {
            mark(b);
        }
    }
    for (bi, blk) in host.module.blocks.iter().enumerate() {
        if !excluded[bi]
            && blk.instructions.iter().any(|&id| {
                matches!(
                    host.module.values[id.index()].op,
                    Op::Host(HostOp::VoteClear | HostOp::VotePublish { .. } | HostOp::VoteRead { .. })
                )
            })
        {
            excluded[bi] = true;
        }
    }
    excluded
}

// Keep every ScratchStore..publish-barrier..ScratchLoad epoch in one block for HostModule::verify.
fn scratch_epoch_spans(m: &Module, cur: BlockId) -> Vec<(usize, usize)> {
    let insts = &m.blocks[cur.0].instructions;
    let mut store_pos: FxMap<ValueId, usize> = FxMap::default();
    let mut spans = Vec::new();
    let mut earliest_unpub: Option<usize> = None;
    for (pos, &id) in insts.iter().enumerate() {
        match m.values[id.index()].op {
            Op::Host(HostOp::ScratchStore { .. }) => {
                store_pos.insert(id, pos);
                earliest_unpub.get_or_insert(pos);
            }
            Op::Host(HostOp::WorkgroupBarrier { slot: Some(rep), .. }) => {
                let rep_pos = store_pos.get(&rep).copied().unwrap_or(0);
                let lo = earliest_unpub.map_or(rep_pos, |s| s.min(rep_pos));
                spans.push((lo, pos));
                earliest_unpub = None;
            }
            Op::Host(HostOp::ScratchLoad { slot, .. }) => {
                let lo = store_pos.get(&slot).copied().unwrap_or(0);
                spans.push((lo, pos));
            }
            _ => {}
        }
    }
    spans
}

fn scan_regions(nodes: &[StructuredNode], excluded: &mut [bool], counts: &mut [u32]) {
    for node in nodes {
        match node {
            StructuredNode::Block(b) | StructuredNode::Break(b)
            | StructuredNode::Continue(b) | StructuredNode::Return(b) => {
                if let Some(c) = counts.get_mut(b.0) {
                    *c = c.saturating_add(1);
                }
            }
            StructuredNode::If { header, yes, no, .. } => {
                if let Some(c) = counts.get_mut(header.0) {
                    *c = c.saturating_add(1);
                }
                scan_regions(yes, excluded, counts);
                scan_regions(no, excluded, counts);
            }
            StructuredNode::Loop { header, body, exit, continuing, .. } => {
                if let Some(e) = excluded.get_mut(header.0) {
                    *e = true;
                }
                if let Some(e) = excluded.get_mut(continuing.0) {
                    *e = true;
                }
                scan_regions(body, excluded, counts);
                scan_regions(exit, excluded, counts);
            }
            StructuredNode::Switch { header, arms, .. } => {
                if let Some(c) = counts.get_mut(header.0) {
                    *c = c.saturating_add(1);
                }
                arms.iter().for_each(|arm| scan_regions(arm, excluded, counts));
            }
        }
    }
}

fn collect_guard_diamonds(nodes: &[StructuredNode], out: &mut [Option<(BlockId, BlockId)>]) {
    for node in nodes {
        match node {
            StructuredNode::If { header, yes, no, merge } => {
                for child in yes {
                    if let StructuredNode::Block(b) = child
                        && let Some(slot) = out.get_mut(b.0)
                    {
                        *slot = Some((*header, *merge));
                    }
                }
                collect_guard_diamonds(yes, out);
                collect_guard_diamonds(no, out);
            }
            StructuredNode::Loop { body, exit, .. } => {
                collect_guard_diamonds(body, out);
                collect_guard_diamonds(exit, out);
            }
            StructuredNode::Switch { arms, .. } => {
                arms.iter().for_each(|arm| collect_guard_diamonds(arm, out));
            }
            _ => {}
        }
    }
}

fn scan_loaded_projections(m: &Module) -> LoadedMap {
    let n_vals = m.values.len();
    let mut by_effect: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    let mut block_of = vec![u32::MAX; n_vals];
    let mut guarded_effects = vec![false; n_vals];
    for (bi, blk) in m.blocks.iter().enumerate() {
        for &id in &blk.instructions {
            let v = &m.values[id.index()];
            if let Op::Loaded(EffectId(eff)) = v.op {
                if v.guard.is_some() {
                    if let Some(slot) = guarded_effects.get_mut(eff.index()) {
                        *slot = true;
                    }
                } else {
                    by_effect.entry(eff).or_default().push(id);
                    block_of[id.index()] = bi as u32;
                }
            }
        }
    }
    LoadedMap { by_effect, block_of, guarded_effects }
}

fn eligible_mem_op(op: &Op) -> bool {
    if pure_image_read_op(op) {
        return true;
    }
    let Op::Mem(a) = op else { return false };
    if a.flags.tfe || a.flags.lwe {
        return false;
    }
    match a.space {
        MemSpace::Buffer | MemSpace::Scalar | MemSpace::Global => {
            matches!(a.op, MemOp::Load | MemOp::Store | MemOp::Atomic { .. })
                && matches!(
                    a.address,
                    Address::BufferSlot { .. } | Address::Pointer { .. } | Address::Offset { .. }
                )
        }
        MemSpace::Lds | MemSpace::Private => {
            matches!(a.op, MemOp::Load | MemOp::Store | MemOp::Atomic { .. })
                && matches!(a.address, Address::Lds { .. } | Address::Offset { .. })
        }
        MemSpace::Image => matches!(a.op, MemOp::Image(ImageOp::Store { .. }) | MemOp::Atomic { .. }),
        _ => false,
    }
}

fn candidate_pred(host: &HostModule, v: ValueId, loaded_map: &LoadedMap) -> Option<ValueId> {
    let val = host.module.values.get(v.index())?;
    if val.guard.is_some()
        || !eligible_mem_op(&val.op)
        || host.is_lowered_serial_effect(v)
        || loaded_map.guarded_effects.get(v.index()).copied().unwrap_or(false)
        || host.mem_meta.mem_plan.get(&v).is_some_and(|p| p.already_guarded || p.uses_rba2())
    {
        return None;
    }
    let Op::Mem(a) = &val.op else { return None };
    let pred = a.guard?;
    if host.module.values.get(pred.index()).is_none_or(|p| p.ty != Ty::BOOL || matches!(p.op, Op::Bits(_))) {
        return None;
    }
    if !host.lowering_meta.predicates_lowered && !predicate_parts(&host.module, v).0.is_empty() {
        return None;
    }
    Some(pred)
}

fn is_pure_compute(v: &Value) -> bool {
    let t = v.op.traits();
    v.ty != Ty::Effect
        && t.effect.is_none()
        && !t.collective
        && !t.volatile
        && matches!(
            v.op,
            Op::Bits(_) | Op::Loaded(_) | Op::Extract { .. } | Op::Compose(_) | Op::Bitcast(_)
                | Op::Cvt(..) | Op::Fp(..) | Op::Int(..) | Op::Select { .. } | Op::Descriptor(_)
                | Op::DescWord { .. } | Op::Input(_) | Op::Sys(_) | Op::Host(_)
        )
}

fn find_coalesce_group(
    host: &HostModule,
    cur: BlockId,
    loaded_map: &LoadedMap,
    has_scratch: bool,
) -> Option<CoalesceGroup> {
    let m = &host.module;
    let insts = &m.blocks[cur.0].instructions;
    let first_non_phi = insts.iter().position(|&id| !matches!(m.values[id.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)))?;
    let mut last_eff = insts[..first_non_phi].iter().rev().copied().find(|&id| m.values[id.index()].ty == Ty::Effect);
    let forbidden = if has_scratch { scratch_epoch_spans(m, cur) } else { Vec::new() };
    let in_forbidden = |pos: usize| forbidden.iter().any(|&(lo, hi)| lo <= pos && pos <= hi);

    let mut i = first_non_phi;
    while i < insts.len() {
        let r0 = insts[i];
        if in_forbidden(i) {
            if m.values[r0.index()].ty == Ty::Effect {
                last_eff = Some(r0);
            }
            i += 1;
            continue;
        }
        let Some(pred) = candidate_pred(host, r0, loaded_map) else {
            if m.values[r0.index()].ty == Ty::Effect {
                last_eff = Some(r0);
            }
            i += 1;
            continue;
        };
        let Some(pre_eff) = (match last_eff {
            Some(e) => (m.values[r0.index()].op.traits().effect == Some(EffectId(e))).then_some(e),
            None => m.values[r0.index()]
                .op
                .traits()
                .effect
                .map(|ef| ef.0)
                .filter(|e| !insts.contains(e)),
        }) else {
            last_eff = Some(r0);
            i += 1;
            continue;
        };

        let mut group_ops = vec![r0];
        let mut group_end = i;
        let (mut pending_pre, mut pending_post) = (Vec::new(), Vec::new());
        let (mut committed_pre, mut committed_post) = (Vec::new(), Vec::new());
        let mut post_set = FxSet::default();
        post_set.insert(r0);

        for (j, &s) in insts.iter().enumerate().skip(i + 1) {
            if in_forbidden(j) {
                break;
            }
            if candidate_pred(host, s, loaded_map) == Some(pred) {
                let v = &m.values[s.index()];
                let Op::Mem(a) = &v.op else { break };
                let after = a.after.0;
                if after != *group_ops.last().unwrap() {
                    break;
                }
                let mut uses_post = false;
                v.op.for_each_operand(|u| uses_post |= u != after && post_set.contains(&u));
                if uses_post {
                    break;
                }
                committed_pre.append(&mut pending_pre);
                committed_post.append(&mut pending_post);
                group_ops.push(s);
                post_set.insert(s);
                group_end = j;
                continue;
            }
            let v = &m.values[s.index()];
            if !is_pure_compute(v) {
                break;
            }
            let mut depends = false;
            v.for_each_input(|u| depends |= post_set.contains(&u));
            if depends {
                pending_post.push(s);
                post_set.insert(s);
            } else {
                pending_pre.push(s);
            }
        }

        if group_ops.len() >= 2 {
            return Some(CoalesceGroup { start_idx: i, end_idx: group_end, pred, pre_eff, group_ops, committed_pre, committed_post });
        }
        last_eff = Some(r0);
        i += 1;
    }
    None
}

fn set_effect_after(op: &mut Op, new_after: EffectId) -> Result<(), V2Error> {
    match op {
        Op::Mem(a) => a.after = new_after,
        Op::Io(io) => io.after = new_after,
        Op::Host(
            HostOp::WorkgroupBarrier { after, .. }
            | HostOp::LeaderBroadcastStore { after, .. }
            | HostOp::LeaderBroadcastLoad { after, .. }
            | HostOp::LoopReport { after, .. },
        ) => *after = new_after,
        _ => return Err(refuse(Phase::Wave, "unexpected effect op after coalesced guard")),
    }
    Ok(())
}

fn split_block_with_group(
    host: &mut HostModule,
    cur: BlockId,
    group: CoalesceGroup,
    loaded_map: &mut LoadedMap,
    pending: &mut PendingRewrites,
) -> Result<BlockId, V2Error> {
    let cur_exec = host.module.blocks[cur.0].exec;
    let group_offset = host.module.values[group.group_ops[0].index()].offset;
    let last_op_eff = *group.group_ops.last().unwrap();
    let (body, else_blk, merge) = (
        BlockId(host.module.blocks.len()),
        BlockId(host.module.blocks.len() + 1),
        BlockId(host.module.blocks.len() + 2),
    );

    let mut op_loads: Vec<(ValueId, Vec<(ValueId, ValueId)>)> = Vec::with_capacity(group.group_ops.len());
    let mut moved_loads = FxSet::default();
    let mut zero_consts = Vec::new();
    for &r in &group.group_ops {
        let mut pairs = Vec::new();
        if let Some(loaded_ids) = loaded_map.by_effect.get(&r) {
            for &loaded_id in loaded_ids {
                let lv = &host.module.values[loaded_id.index()];
                let (ty, offset) = (lv.ty, lv.offset);
                let zero_id = alloc_value(host, Value { offset, ty, op: Op::Bits(0), guard: None }, SliceOwner::Shared);
                zero_consts.push(zero_id);
                moved_loads.insert(loaded_id);
                pairs.push((loaded_id, zero_id));
            }
        }
        op_loads.push((r, pairs));
    }

    let body_eff_in = alloc_phi(host, group_offset, Ty::Effect, vec![(EdgeId { from: cur, successor: 0 }, group.pre_eff)]);
    let else_eff_in = alloc_phi(host, group_offset, Ty::Effect, vec![(EdgeId { from: cur, successor: 1 }, group.pre_eff)]);
    let merge_eff = alloc_phi(
        host,
        group_offset,
        Ty::Effect,
        vec![(EdgeId { from: body, successor: 0 }, last_op_eff), (EdgeId { from: else_blk, successor: 0 }, else_eff_in)],
    );

    let mut merge_insts = vec![merge_eff];
    for (_, pairs) in &op_loads {
        for &(loaded_id, zero_id) in pairs {
            let lv = &host.module.values[loaded_id.index()];
            let (ty, offset) = (lv.ty, lv.offset);
            let phi_id = alloc_phi(
                host,
                offset,
                ty,
                vec![(EdgeId { from: body, successor: 0 }, loaded_id), (EdgeId { from: else_blk, successor: 0 }, zero_id)],
            );
            merge_insts.push(phi_id);
            pending.loaded.push((loaded_id, phi_id));
        }
    }

    for &loaded_id in &moved_loads {
        let src = loaded_map.block_of.get(loaded_id.index()).copied().unwrap_or(u32::MAX);
        if src != u32::MAX && src as usize != cur.0 {
            host.module.blocks[src as usize].instructions.retain(|&id| id != loaded_id);
        }
    }

    let orig_insts = std::mem::take(&mut host.module.blocks[cur.0].instructions);
    let orig_term = std::mem::replace(
        &mut host.module.blocks[cur.0].terminator,
        Terminator::If {
            condition: group.pred,
            yes: Edge { to: body, exec: cur_exec },
            no: Edge { to: else_blk, exec: cur_exec },
        },
    );

    let mut cur_insts = Vec::with_capacity(group.start_idx + group.committed_pre.len() + zero_consts.len());
    cur_insts.extend_from_slice(&orig_insts[..group.start_idx]);
    cur_insts.extend_from_slice(&group.committed_pre);
    cur_insts.extend_from_slice(&zero_consts);
    host.module.blocks[cur.0].instructions = cur_insts;

    let mut body_insts = Vec::with_capacity(1 + group.group_ops.len() + moved_loads.len());
    body_insts.push(body_eff_in);
    for (idx, &(r, ref pairs)) in op_loads.iter().enumerate() {
        let Op::Mem(a) = &mut host.module.values[r.index()].op else {
            return Err(refuse(Phase::Wave, "coalesced guard target is not a memory op"));
        };
        if idx == 0 {
            a.after = EffectId(body_eff_in);
        }
        a.guard = None;
        host.mem_meta.mem_plan.entry(r).or_default().already_guarded = true;
        body_insts.push(r);
        for &(loaded_id, _) in pairs {
            body_insts.push(loaded_id);
            if let Some(slot) = loaded_map.block_of.get_mut(loaded_id.index()) {
                *slot = body.0 as u32;
            }
        }
    }

    let merge_body_start = merge_insts.len();
    for &id in group.committed_post.iter().chain(&orig_insts[group.end_idx + 1..]) {
        if !moved_loads.contains(&id) {
            merge_insts.push(id);
        }
    }

    let mut rewired_merge_effect = false;
    for &id in &merge_insts[merge_body_start..] {
        if let Some(slot) = loaded_map.block_of.get_mut(id.index())
            && *slot != u32::MAX
        {
            *slot = merge.0 as u32;
        }
        if !rewired_merge_effect && host.module.values[id.index()].ty == Ty::Effect {
            set_effect_after(&mut host.module.values[id.index()].op, EffectId(merge_eff))?;
            rewired_merge_effect = true;
        }
    }

    let jump_merge = Terminator::Jump(Edge { to: merge, exec: cur_exec });
    host.module.blocks.push(Block::new(cur_exec, body_insts, jump_merge.clone()));
    host.module.blocks.push(Block::new(cur_exec, vec![else_eff_in], jump_merge));
    host.module.blocks.push(Block::new(cur_exec, merge_insts, orig_term));

    let mut succs: Vec<BlockId> = host.module.blocks[merge.0].terminator.edges().map(|e| e.to).collect();
    succs.sort_unstable();
    succs.dedup();
    for succ in succs {
        for pos in 0..host.module.blocks[succ.0].instructions.len() {
            let id = host.module.blocks[succ.0].instructions[pos];
            match &mut host.module.values[id.index()].op {
                Op::Phi(arms) => {
                    for (edge, _) in arms {
                        if edge.from == cur {
                            edge.from = merge;
                        }
                    }
                }
                Op::DescriptorPhi(arms) => {
                    for (edge, _) in arms {
                        if edge.from == cur {
                            edge.from = merge;
                        }
                    }
                }
                _ => break,
            }
        }
    }

    if !rewired_merge_effect {
        pending.effects.push((last_op_eff, merge_eff));
    }

    if !splice_region_if(&mut host.module.regions, cur, body, else_blk, merge) {
        return Err(refuse(Phase::Wave, "coalesced guard block missing from structured regions"));
    }
    Ok(merge)
}

fn splice_region_if(
    nodes: &mut Vec<StructuredNode>,
    cur: BlockId,
    body: BlockId,
    else_blk: BlockId,
    merge: BlockId,
) -> bool {
    for i in 0..nodes.len() {
        let matched = match &mut nodes[i] {
            StructuredNode::Block(b) | StructuredNode::Return(b)
            | StructuredNode::Break(b) | StructuredNode::Continue(b) if *b == cur => {
                *b = merge;
                true
            }
            StructuredNode::If { header, .. } | StructuredNode::Switch { header, .. } if *header == cur => {
                *header = merge;
                true
            }
            _ => false,
        };
        if matched {
            nodes.insert(i, StructuredNode::If {
                header: cur,
                yes: vec![StructuredNode::Block(body)],
                no: vec![StructuredNode::Block(else_blk)],
                merge,
            });
            return true;
        }
        let found = match &mut nodes[i] {
            StructuredNode::If { yes, no, .. } => {
                splice_region_if(yes, cur, body, else_blk, merge) || splice_region_if(no, cur, body, else_blk, merge)
            }
            StructuredNode::Loop { body: loop_body, exit, .. } => {
                splice_region_if(loop_body, cur, body, else_blk, merge) || splice_region_if(exit, cur, body, else_blk, merge)
            }
            StructuredNode::Switch { arms, .. } => {
                arms.iter_mut().any(|arm| splice_region_if(arm, cur, body, else_blk, merge))
            }
            _ => false,
        };
        if found {
            return true;
        }
    }
    false
}

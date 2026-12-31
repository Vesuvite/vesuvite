use crate::v2::cfg::{Block, BlockId, Edge, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{Phase, V2Error, WaveModel, refuse};
use crate::v2::host::{HostModule, SliceOwner};
use crate::v2::ir::{
    Args, BARRIER_WORKGROUP_SEMANTICS, BoolOp, CmpOp, EffectId, ExecMask, FxMap, HostOp,
    HostScope, IntOp, MaskOp, Module, Op, Scalar, SysValue, Ty, ValueId, Width,
};
use crate::v2::lift_alu::all_lanes;
use crate::v2::wave::barriers::BarrierPlan;
use crate::v2::wave::dependence::{self, PixelReduction, aligned_cluster, compute, low_half_only, reduce_identity};
use crate::v2::wave::pairs::PairPlan;
use super::cfg_split::{
    BlockRemapTracker, ensure_not_loop_header_host, note_host_block_split, split_host_block_at,
};
use super::exchange_sites::LoweringConsts;
use super::lane_pairs::{
    BlockEmitter, alloc_host_val_locked, entry_exec_of, host_const_locked, insert_host_val_locked,
    push_host_val_locked,
};
use super::region_edits::replace_pre_with_if_in_regions;

const GROUP_WAVE_SHIFT: u32 = 6;
const GROUP_FIELD_MAX: u32 = 63;

#[cfg(test)]
pub(in crate::v2) fn lower_wave_ops_with(
    host: &mut HostModule,
    barriers: Option<&BarrierPlan>,
    pairs: Option<&PairPlan>,
) -> Result<bool, V2Error> {
    lower_wave_ops_tracked(host, barriers, pairs, None)
}

pub(super) fn lower_wave_ops_tracked(
    host: &mut HostModule,
    barriers: Option<&BarrierPlan>,
    pairs: Option<&PairPlan>,
    blocks: Option<&mut BlockRemapTracker>,
) -> Result<bool, V2Error> {
    let mut consts = LoweringConsts::default();
    let mut changed = false;
    if let Some(b) = barriers {
        changed |= lower_leader_broadcasts(host, b, &mut consts, blocks)?;
    }
    changed |= lower_lane_pair_masks(host, pairs, &mut consts)?;
    changed |= lower_sys_and_masks(host, &mut consts)?;
    changed |= super::threads::lower_own_lanes(host)?;
    Ok(changed)
}

pub(in crate::v2) fn lower_post_seal_reductions(host: &mut HostModule) -> Result<bool, V2Error> {
    let mut consts = LoweringConsts::default();
    lower_reductions(host, &mut consts)
}

pub(in crate::v2) fn lower_post_seal_vote_any(host: &mut HostModule) -> Result<bool, V2Error> {
    lower_vote_any(host)
}

#[allow(dead_code, reason = "compatibility wrapper running both post-seal wave ops")]
pub(in crate::v2) fn lower_post_seal_wave_ops(host: &mut HostModule) -> Result<bool, V2Error> {
    let reduced = lower_post_seal_reductions(host)?;
    let voted = lower_post_seal_vote_any(host)?;
    Ok(reduced || voted)
}

fn lower_reductions(host: &mut HostModule, consts: &mut LoweringConsts) -> Result<bool, V2Error> {
    let eligible = host.converges
        && match host.model {
            WaveModel::Native(w) => w == host.module.guest,
            WaveModel::LowHalfLaunched => true,
            WaveModel::IndependentHalves => !compute(host.module.stage) || low_half_only(&host.module),
            WaveModel::WidthIndependent | WaveModel::LanePairs | WaveModel::SplitExchange | WaveModel::Threads => false,
        };
    if !eligible { return Ok(false); }
    let reds = dependence::reductions(&host.module);
    if reds.is_empty() { return Ok(false); }
    let mut changed = false;
    let mut cache: FxMap<(BlockId, IntOp, ValueId, u64), ValueId> = FxMap::default();
    for bi in 0..host.module.blocks.len() {
        let block = BlockId(bi);
        let has_match = host.module.blocks[bi].instructions.iter().any(|&v| {
            reds.contains_key(&v) && host.module.values[v.index()].ty == Ty::U32
        });
        if !has_match { continue; }
        let old_insts = std::mem::take(&mut host.module.blocks[bi].instructions);
        let mut em = BlockEmitter::new(host, consts, bi, old_insts.len() + 8);
        for v in old_insts {
            if let Some(r) = reds.get(&v)
                && em.host.module.values[v.index()].ty == Ty::U32
            {
                let offset = em.host.module.values[v.index()].offset;
                lower_one_reduction(&mut em, &mut cache, block, offset, v, r)?;
                changed = true;
            }
            em.new_insts.push(v);
        }
        em.finish(bi);
    }
    Ok(changed)
}

fn emit_lanes_within(em: &mut BlockEmitter<'_>, offset: usize, set: u64) -> ValueId {
    if !aligned_cluster(set) {
        let mask_bits = set & all_lanes(em.host.module.guest);
        let mask = em.const_val(Ty::Mask, mask_bits);
        return em.emit(offset, Ty::BOOL, Op::Host(HostOp::LaneBit { mask, half: 0 }), SliceOwner::Shared);
    }
    let high = em.const_val(Ty::U32, u64::from(!(set.count_ones() - 1)));
    let start = em.const_val(Ty::U32, u64::from(set.trailing_zeros()));
    let lane = em.emit(offset, Ty::U32, Op::Host(HostOp::GuestLaneId { half: 0 }), SliceOwner::Shared);
    let run = em.emit(offset, Ty::U32, Op::Int(IntOp::And, Args::new(&[lane, high])), SliceOwner::Shared);
    em.emit(
        offset, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[run, start])), SliceOwner::Shared,
    )
}

fn emit_cluster_reduce_input(
    em: &mut BlockEmitter<'_>, offset: usize, r: &PixelReduction, cluster: u64,
) -> Result<ValueId, V2Error> {
    if cluster == all_lanes(em.host.module.guest) { return Ok(r.base); }
    let identity = reduce_identity(r.op).ok_or_else(|| refuse(Phase::Wave, "subgroup reduce of an op without one"))?;
    let inside = emit_lanes_within(em, offset, cluster);
    let id_c = em.const_val(Ty::U32, identity);
    Ok(em.emit(
        offset, Ty::U32, Op::Select { condition: inside, yes: r.base, no: id_c }, SliceOwner::Shared,
    ))
}

fn lower_one_reduction(
    em: &mut BlockEmitter<'_>, cache: &mut FxMap<(BlockId, IntOp, ValueId, u64), ValueId>,
    block: BlockId, offset: usize, v: ValueId, r: &PixelReduction,
) -> Result<(), V2Error> {
    if r.clusters.is_empty() { return Err(refuse(Phase::Wave, "reduction without a cluster")); }
    if r.clusters.len() == 1 {
        let key = (block, r.op, r.base, r.clusters[0].cluster);
        if let Some(&cached) = cache.get(&key) {
            em.host.module.values[v.index()].op = Op::Bitcast(cached);
            em.host.module.values[v.index()].guard = None;
            return Ok(());
        }
        let input = emit_cluster_reduce_input(em, offset, r, r.clusters[0].cluster)?;
        em.host.module.values[v.index()].op = Op::Host(HostOp::SubgroupReduce { op: r.op, value: input });
        em.host.module.values[v.index()].guard = None;
        cache.insert(key, v);
        return Ok(());
    }
    let mut parts = Vec::with_capacity(r.clusters.len());
    for k in r.clusters.iter() {
        let key = (block, r.op, r.base, k.cluster);
        let part = if let Some(&cached) = cache.get(&key) {
            cached
        } else {
            let input = emit_cluster_reduce_input(em, offset, r, k.cluster)?;
            let id = em.emit(offset, Ty::U32, Op::Host(HostOp::SubgroupReduce { op: r.op, value: input }), SliceOwner::Shared);
            cache.insert(key, id);
            id
        };
        parts.push(part);
    }
    let (&last, rest) = parts.split_last().expect("non-empty clusters");
    let mut out = last;
    for (idx, (k, &part)) in r.clusters.iter().zip(rest).enumerate().rev() {
        let reads = emit_lanes_within(em, offset, k.readers);
        if idx == 0 {
            em.host.module.values[v.index()].op = Op::Select { condition: reads, yes: part, no: out };
            em.host.module.values[v.index()].guard = None;
        } else {
            out = em.emit(offset, Ty::U32, Op::Select { condition: reads, yes: part, no: out }, SliceOwner::Shared);
        }
    }
    Ok(())
}

fn vote_any_match(m: &Module, any: ValueId, value_block: &[u32]) -> Option<(ValueId, Option<ValueId>)> {
    let op = |x: ValueId| m.values.get(x.index()).map(|v| &v.op);
    let ballot_of = |x: ValueId| match op(x) {
        Some(Op::Mask(MaskOp::Ballot, b)) => b.as_slice().first().copied(),
        _ => None,
    };
    let Some(Op::Mask(MaskOp::Any, a)) = op(any) else { return None };
    let &[mask] = a.as_slice() else { return None };
    let (ballot, p, x) = match (ballot_of(mask), op(mask)) {
        (Some(p), _) => (mask, p, None),
        (None, Some(Op::Mask(MaskOp::And, ab))) => match *ab.as_slice() {
            [l, r] if let Some(p) = ballot_of(r) => (r, p, Some(l)),
            [l, r] if let Some(p) = ballot_of(l) => (l, p, Some(r)),
            _ => return None,
        },
        _ => return None,
    };
    let home = |v: ValueId| value_block.get(v.index()).copied().filter(|&b| b != u32::MAX);
    (home(any).is_some() && home(any) == home(ballot)).then_some((p, x))
}

fn lower_vote_any(host: &mut HostModule) -> Result<bool, V2Error> {
    match host.model {
        WaveModel::Native(_) | WaveModel::IndependentHalves | WaveModel::LowHalfLaunched => {}
        WaveModel::WidthIndependent | WaveModel::LanePairs | WaveModel::SplitExchange | WaveModel::Threads => return Ok(false),
    }
    if !host.module.values.iter().any(|v| matches!(v.op, Op::Mask(MaskOp::Any, _))) { return Ok(false); }
    let mut value_block = vec![u32::MAX; host.module.values.len()];
    for (bi, b) in host.module.blocks.iter().enumerate() {
        for &id in &b.instructions { value_block[id.index()] = bi as u32; }
    }
    let mut changed = false;
    for bi in 0..host.module.blocks.len() {
        if !host.module.blocks[bi].instructions.iter().any(|&id| vote_any_match(&host.module, id, &value_block).is_some()) {
            continue;
        }
        let old_insts = std::mem::take(&mut host.module.blocks[bi].instructions);
        let mut new_insts = Vec::with_capacity(old_insts.len() + 4);
        for any in old_insts {
            if let Some((p, x)) = vote_any_match(&host.module, any, &value_block) {
                let offset = host.module.values[any.index()].offset;
                let pred = match x {
                    None => p,
                    Some(mask) => {
                        let bit = alloc_host_val_locked(host, offset, Ty::BOOL, Op::Host(HostOp::LaneBit { mask, half: 0 }), SliceOwner::Shared);
                        new_insts.push(bit);
                        let and = alloc_host_val_locked(host, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: p, rhs: Some(bit) }), SliceOwner::Shared);
                        new_insts.push(and);
                        and
                    }
                };
                host.module.values[any.index()].op = Op::Host(HostOp::SubgroupAnyBool { pred });
                changed = true;
            }
            new_insts.push(any);
        }
        host.module.blocks[bi].instructions = new_insts;
    }
    Ok(changed)
}

fn remove_val_from_blocks(host: &mut HostModule, id: ValueId) {
    for b in &mut host.module.blocks {
        if let Some(p) = b.instructions.iter().position(|&x| x == id) {
            b.instructions.remove(p);
            break;
        }
    }
}

fn lower_leader_broadcasts(
    host: &mut HostModule,
    barriers: &BarrierPlan,
    consts: &mut LoweringConsts,
    mut blocks: Option<&mut BlockRemapTracker>,
) -> Result<bool, V2Error> {
    if barriers.visits.is_empty() { return Ok(false); }
    let broadcasts = barriers.broadcast_loads(&host.module);
    if broadcasts.is_empty() { return Ok(false); }
    let fences = barriers.fences(&host.module);
    let orig_blocks = host.module.blocks.len();
    let mut jobs_by_block: Vec<(BlockId, Vec<ValueId>)> = Vec::new();
    for bi in 0..orig_blocks {
        let jobs: Vec<ValueId> = host.module.blocks[bi].instructions.iter().copied().filter(|id| broadcasts.contains(id)).collect();
        if !jobs.is_empty() { jobs_by_block.push((BlockId(bi), jobs)); }
    }
    if jobs_by_block.is_empty() { return Ok(false); }
    let mut loaded_by_effect: FxMap<ValueId, ValueId> = FxMap::with_capacity_and_hasher(broadcasts.len(), Default::default());
    for (i, v) in host.module.values.iter().enumerate() {
        let id = ValueId(i as u32);
        if let Op::Loaded(EffectId(e)) = v.op
            && broadcasts.contains(&e)
            && host.origin_of(id).is_none_or(|o| o.owner != SliceOwner::Slice(1))
        {
            loaded_by_effect.entry(e).or_insert(id);
        }
    }
    let entry_exec = entry_exec_of(&host.module)?;
    let mut slot = 0u32;
    for (orig_block, jobs) in jobs_by_block {
        let mut cur_block = ensure_not_loop_header_host(host, orig_block, blocks.as_deref_mut())?;
        for load_eff in jobs {
            let looped = fences.get(&load_eff).copied().unwrap_or(1) >= 2;
            let orig_loaded = loaded_by_effect.get(&load_eff).copied();
            cur_block = lower_one_leader_broadcast(host, consts, entry_exec, cur_block, load_eff, orig_loaded, slot, looped, blocks.as_deref_mut())?;
            slot += 1;
        }
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn lower_one_leader_broadcast(
    host: &mut HostModule, consts: &mut LoweringConsts, entry_exec: ValueId,
    cur_block: BlockId, load_eff: ValueId, orig_loaded: Option<ValueId>, slot: u32, looped: bool,
    blocks: Option<&mut BlockRemapTracker>,
) -> Result<BlockId, V2Error> {
    let offset = host.module.values[load_eff.index()].offset;
    let Op::Mem(orig_a) = &host.module.values[load_eff.index()].op else {
        return Err(refuse(Phase::Wave, "leader broadcast without Mem op"));
    };
    let res_ty = orig_a.result.ok_or_else(|| refuse(Phase::Wave, "leader broadcast without a result"))?;
    let prev_eff = orig_a.after.0;
    let mut leader_access = (**orig_a).clone();
    let orig_loaded_hi = orig_loaded.and_then(|lo| host.high_twin.get(&lo).copied());

    let anchor_pos = host.module.blocks[cur_block.0].instructions.iter().position(|&x| x == load_eff)
        .ok_or_else(|| refuse(Phase::Wave, "leader broadcast missing from block"))?;
    let pre = cur_block;
    let blk_exec = host.module.blocks[pre.0].exec;
    let merge = split_host_block_at(host, pre, anchor_pos);

    for id in [orig_loaded, orig_loaded_hi].into_iter().flatten() { remove_val_from_blocks(host, id); }

    let idx = push_host_val_locked(host, pre, offset, Ty::U32, Op::Host(HostOp::LogicalIndex { half: 0 }), SliceOwner::Shared);
    let zero = host_const_locked(host, consts, Ty::U32, 0);
    let is_leader = push_host_val_locked(
        host, pre, offset, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[idx, zero])), SliceOwner::Shared,
    );
    let then = BlockId(host.module.blocks.len());
    host.module.blocks.push(Block::new(blk_exec, Vec::new(), Terminator::Jump(Edge { to: merge, exec: blk_exec })));
    host.module.blocks[pre.0].terminator = Terminator::If {
        condition: is_leader, yes: Edge { to: then, exec: blk_exec }, no: Edge { to: merge, exec: blk_exec },
    };

    let eff_m = insert_host_val_locked(host, merge, 0, offset, Ty::Effect, Op::Phi(Vec::new()), SliceOwner::Shared);
    let wg_bar = |after: EffectId| {
        Op::Host(HostOp::WorkgroupBarrier {
            after,
            slot: None,
            scope: HostScope::Workgroup,
            semantics: BARRIER_WORKGROUP_SEMANTICS,
        })
    };
    let bar1 = insert_host_val_locked(host, merge, 1, offset, Ty::Effect, wg_bar(EffectId(eff_m)), SliceOwner::Shared);
    let mut mpos = 2;
    let bcast_op = Op::Host(HostOp::LeaderBroadcastLoad { after: EffectId(bar1), slot });
    let bcast_val = match orig_loaded {
        Some(id) => {
            host.module.values[id.index()].op = bcast_op;
            host.module.values[id.index()].guard = None;
            if let Some(o) = host.half_origin.get_mut(id.index()) { o.owner = SliceOwner::Shared; }
            host.high_twin.remove(&id);
            host.module.blocks[merge.0].instructions.insert(mpos, id);
            mpos += 1;
            id
        }
        None => {
            let id = insert_host_val_locked(host, merge, mpos, offset, res_ty, bcast_op, SliceOwner::Shared);
            mpos += 1;
            id
        }
    };
    if let Some(hi) = orig_loaded_hi {
        host.module.values[hi.index()].op = Op::Bitcast(bcast_val);
        host.module.values[hi.index()].guard = None;
        host.module.blocks[merge.0].instructions.insert(mpos, hi);
        mpos += 1;
    }
    let final_eff = if looped {
        insert_host_val_locked(host, merge, mpos, offset, Ty::Effect, wg_bar(EffectId(bar1)), SliceOwner::Shared)
    } else {
        bar1
    };

    host.module.replace_all_uses(load_eff, final_eff);

    let eff_then = push_host_val_locked(
        host, then, offset, Ty::Effect, Op::Phi(vec![(EdgeId { from: pre, successor: 0 }, prev_eff)]), SliceOwner::Shared,
    );
    leader_access.after = EffectId(eff_then);
    leader_access.lanes = ExecMask(entry_exec);
    leader_access.guard = None;
    host.module.values[load_eff.index()].op = Op::Mem(Box::new(leader_access));
    host.module.values[load_eff.index()].guard = None;
    host.module.blocks[then.0].instructions.push(load_eff);
    let raw_val = push_host_val_locked(host, then, offset, res_ty, Op::Loaded(EffectId(load_eff)), SliceOwner::Shared);
    let store_eff = push_host_val_locked(
        host, then, offset, Ty::Effect, Op::Host(HostOp::LeaderBroadcastStore { after: EffectId(load_eff), slot, value: raw_val }), SliceOwner::Shared,
    );
    host.module.values[eff_m.index()].op = Op::Phi(vec![
        (EdgeId { from: then, successor: 0 }, store_eff),
        (EdgeId { from: pre, successor: 1 }, prev_eff),
    ]);
    let if_node = StructuredNode::If { header: pre, yes: vec![StructuredNode::Block(then)], no: Vec::new(), merge };
    if !replace_pre_with_if_in_regions(&mut host.module.regions, pre, if_node, merge) {
        return Err(refuse(Phase::Wave, "leader broadcast block missing from structured regions"));
    }
    note_host_block_split(host, pre, &[merge, then], merge, blocks);
    Ok(merge)
}

fn ensure_exists(
    host: &mut HostModule, consts: &mut LoweringConsts, cache: &mut [Option<ValueId>; 2], wg_lanes: u32, half: u8,
) -> ValueId {
    if let Some(id) = cache[usize::from(half)] { return id; }
    let lanes_c = host_const_locked(host, consts, Ty::U32, u64::from(wg_lanes));
    let entry = host.module.entry;
    let pos = host.module.blocks[entry.0].instructions.iter()
        .take_while(|&&x| matches!(host.module.values[x.index()].op, Op::EntryExec | Op::EntryEffect | Op::Bits(_)))
        .count();
    let owner = SliceOwner::Slice(half);
    let idx = insert_host_val_locked(host, entry, pos, 0, Ty::U32, Op::Host(HostOp::LogicalIndex { half }), owner);
    let ex = insert_host_val_locked(
        host, entry, pos + 1, 0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[idx, lanes_c])), owner,
    );
    cache[usize::from(half)] = Some(ex);
    ex
}

fn ensure_exists_em(
    em: &mut BlockEmitter<'_>, cache: &mut [Option<ValueId>; 2], wg_lanes: u32, half: u8,
) -> ValueId {
    if let Some(id) = cache[usize::from(half)] { return id; }
    if !em.is_entry {
        return ensure_exists(em.host, em.consts, cache, wg_lanes, half);
    }
    let lanes_c = em.const_val(Ty::U32, u64::from(wg_lanes));
    let owner = SliceOwner::Slice(half);
    let idx = alloc_host_val_locked(em.host, 0, Ty::U32, Op::Host(HostOp::LogicalIndex { half }), owner);
    let ex = alloc_host_val_locked(
        em.host, 0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[idx, lanes_c])), owner,
    );
    em.entry_after_consts.push(idx);
    em.entry_after_consts.push(ex);
    cache[usize::from(half)] = Some(ex);
    ex
}

fn lower_lane_pair_masks(host: &mut HostModule, pairs: Option<&PairPlan>, consts: &mut LoweringConsts) -> Result<bool, V2Error> {
    if host.model != WaveModel::LanePairs { return Ok(false); }
    let wg_lanes = pairs.map(PairPlan::lanes)
        .or_else(|| host.module.workgroup_size.and_then(|s| s.into_iter().try_fold(1u32, u32::checked_mul)));
    let mut exists_cache = [None; 2];
    let mut changed = false;
    for bi in 0..host.module.blocks.len() {
        let has_match = host.module.blocks[bi].instructions.iter().any(|&id| {
            matches!(
                host.module.values[id.index()].op,
                Op::Host(HostOp::LaneExists { .. } | HostOp::PairBallot { .. }) | Op::Mask(MaskOp::Launch, _)
            )
        });
        if !has_match { continue; }
        let old_insts = std::mem::take(&mut host.module.blocks[bi].instructions);
        let mut em = BlockEmitter::new(host, consts, bi, old_insts.len() + 8);
        for id in old_insts {
            let offset = em.host.module.values[id.index()].offset;
            match em.host.module.values[id.index()].op.clone() {
                Op::Host(HostOp::LaneExists { half }) => {
                    let lanes = wg_lanes.ok_or_else(|| refuse(Phase::Wave, "lane pairs without a workgroup size"))?;
                    let ex = ensure_exists_em(&mut em, &mut exists_cache, lanes, half);
                    em.host.module.values[id.index()].op = Op::Bitcast(ex);
                    changed = true;
                }
                Op::Host(HostOp::PairBallot { lo, hi }) => {
                    let lanes = wg_lanes.ok_or_else(|| refuse(Phase::Wave, "lane pairs without a workgroup size"))?;
                    let rest = lanes % 64;
                    let lo_ex = (rest != 0 && rest < 32).then(|| ensure_exists_em(&mut em, &mut exists_cache, lanes, 0));
                    let hi_ex = (rest != 0).then(|| ensure_exists_em(&mut em, &mut exists_cache, lanes, 1));
                    let lo_ok = match lo_ex {
                        Some(ex) => {
                            let own = if em.host.origin_of(lo).is_some_and(|o| o.owner == SliceOwner::Slice(1)) { SliceOwner::Shared } else { SliceOwner::Slice(0) };
                            em.emit(offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: lo, rhs: Some(ex) }), own)
                        }
                        None => lo,
                    };
                    let hi_ok = match hi_ex {
                        Some(ex) => {
                            let own = if em.host.origin_of(hi).is_some_and(|o| o.owner == SliceOwner::Slice(0)) { SliceOwner::Shared } else { SliceOwner::Slice(1) };
                            em.emit(offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: hi, rhs: Some(ex) }), own)
                        }
                        None => hi,
                    };
                    let b_lo = em.emit(offset, Ty::V(Scalar::U32, 4), Op::Host(HostOp::SubgroupBallot { pred: lo_ok }), SliceOwner::Shared);
                    let bl = em.emit(offset, Ty::U32, Op::Extract { value: b_lo, index: 0 }, SliceOwner::Shared);
                    let b_hi = em.emit(offset, Ty::V(Scalar::U32, 4), Op::Host(HostOp::SubgroupBallot { pred: hi_ok }), SliceOwner::Shared);
                    let bh = em.emit(offset, Ty::U32, Op::Extract { value: b_hi, index: 0 }, SliceOwner::Shared);
                    let u64_v = em.emit(offset, Ty::U64, Op::Compose(vec![bl, bh]), SliceOwner::Shared);
                    em.host.module.values[id.index()].op = Op::Mask(MaskOp::FromBits, Args::new(&[u64_v]));
                    changed = true;
                }
                Op::Mask(MaskOp::Launch, _) => {
                    let lanes = wg_lanes.ok_or_else(|| refuse(Phase::Wave, "lane pairs without a workgroup size"))?;
                    let rest = lanes % 64;
                    if rest == 0 {
                        em.host.module.values[id.index()].op = Op::Bits(u64::MAX);
                    } else {
                        let lo_ex = (rest < 32).then(|| ensure_exists_em(&mut em, &mut exists_cache, lanes, 0));
                        let hi_ex = ensure_exists_em(&mut em, &mut exists_cache, lanes, 1);
                        let all32 = em.const_val(Ty::U32, u64::from(u32::MAX));
                        let lo_w = match lo_ex {
                            Some(ex) => {
                                let b = em.emit(offset, Ty::V(Scalar::U32, 4), Op::Host(HostOp::SubgroupBallot { pred: ex }), SliceOwner::Shared);
                                em.emit(offset, Ty::U32, Op::Extract { value: b, index: 0 }, SliceOwner::Shared)
                            }
                            None => all32,
                        };
                        let b_hi = em.emit(offset, Ty::V(Scalar::U32, 4), Op::Host(HostOp::SubgroupBallot { pred: hi_ex }), SliceOwner::Shared);
                        let hi_w = em.emit(offset, Ty::U32, Op::Extract { value: b_hi, index: 0 }, SliceOwner::Shared);
                        let u64_v = em.emit(offset, Ty::U64, Op::Compose(vec![lo_w, hi_w]), SliceOwner::Shared);
                        em.host.module.values[id.index()].op = Op::Mask(MaskOp::FromBits, Args::new(&[u64_v]));
                    }
                    changed = true;
                }
                _ => {}
            }
            em.new_insts.push(id);
        }
        em.finish(bi);
    }
    Ok(changed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConstDiv {
    One,
    Shift(u32),
    MulShift { magic: u32, shift: u32 },
    MulAddShift { magic_lo: u32, shift_minus_one: u32 },
}

fn plan_udiv_const(d: u32) -> ConstDiv {
    debug_assert!(d > 0);
    if d == 1 { return ConstDiv::One; }
    if d.is_power_of_two() { return ConstDiv::Shift(d.trailing_zeros()); }
    let d64 = u64::from(d);
    let nc = ((1u64 << 32) - ((1u64 << 32) % d64)) - 1;
    for p in 32u32..=64 {
        let two_p = 1u128 << p;
        let delta = d64 - (two_p % u128::from(d)) as u64;
        if two_p > u128::from(nc) * u128::from(delta) {
            let m = (two_p + u128::from(delta)) / u128::from(d);
            return if m < (1u128 << 32) {
                ConstDiv::MulShift { magic: m as u32, shift: p - 32 }
            } else {
                ConstDiv::MulAddShift { magic_lo: (m - (1u128 << 32)) as u32, shift_minus_one: p - 33 }
            };
        }
    }
    unreachable!("valid u32 divisor > 1")
}

fn emit_udiv_const(
    em: &mut BlockEmitter<'_>, offset: usize, n: ValueId, d: u32, owner: SliceOwner,
) -> ValueId {
    match plan_udiv_const(d) {
        ConstDiv::One => n,
        ConstDiv::Shift(s) => {
            let sc = em.const_val(Ty::U32, u64::from(s));
            em.emit(offset, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[n, sc])), owner)
        }
        ConstDiv::MulShift { magic, shift } => {
            let mc = em.const_val(Ty::U32, u64::from(magic));
            let hi = em.emit(offset, Ty::U32, Op::Int(IntOp::MulHi { signed: false }, Args::new(&[n, mc])), owner);
            if shift == 0 { return hi; }
            let sc = em.const_val(Ty::U32, u64::from(shift));
            em.emit(offset, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[hi, sc])), owner)
        }
        ConstDiv::MulAddShift { magic_lo, shift_minus_one } => {
            let mc = em.const_val(Ty::U32, u64::from(magic_lo));
            let one = em.const_val(Ty::U32, 1);
            let t = em.emit(offset, Ty::U32, Op::Int(IntOp::MulHi { signed: false }, Args::new(&[n, mc])), owner);
            let diff = em.emit(offset, Ty::U32, Op::Int(IntOp::Sub, Args::new(&[n, t])), owner);
            let half = em.emit(offset, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[diff, one])), owner);
            let sum = em.emit(offset, Ty::U32, Op::Int(IntOp::Add, Args::new(&[half, t])), owner);
            if shift_minus_one == 0 { return sum; }
            let sc = em.const_val(Ty::U32, u64::from(shift_minus_one));
            em.emit(offset, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[sum, sc])), owner)
        }
    }
}

fn emit_umod_const(
    em: &mut BlockEmitter<'_>, offset: usize, n: ValueId, d: u32, owner: SliceOwner,
) -> ValueId {
    if d == 1 { return em.const_val(Ty::U32, 0); }
    if d.is_power_of_two() {
        let mask = em.const_val(Ty::U32, u64::from(d - 1));
        return em.emit(offset, Ty::U32, Op::Int(IntOp::And, Args::new(&[n, mask])), owner);
    }
    let q = emit_udiv_const(em, offset, n, d, owner);
    let dc = em.const_val(Ty::U32, u64::from(d));
    let prod = em.emit(offset, Ty::U32, Op::Int(IntOp::Mul, Args::new(&[q, dc])), owner);
    em.emit(offset, Ty::U32, Op::Int(IntOp::Sub, Args::new(&[n, prod])), owner)
}

fn lower_sys_and_masks(host: &mut HostModule, consts: &mut LoweringConsts) -> Result<bool, V2Error> {
    if host.model != WaveModel::LanePairs { return Ok(false); }
    let is_compute = compute(host.module.stage);
    let guest_shift = u64::from(host.module.guest.lanes().trailing_zeros());
    let mut changed = false;
    for bi in 0..host.module.blocks.len() {
        let has_match = host.module.blocks[bi].instructions.iter().any(|&id| match &host.module.values[id.index()].op {
            Op::Sys(SysValue::LocalId(_) | SysValue::WaveInGroup | SysValue::GroupInfo) => is_compute,
            Op::Mask(MaskOp::LaneBit, a) => a.as_slice().len() == 1,
            Op::Mask(MaskOp::Mbcnt { .. }, a) => a.as_slice().len() == 2,
            _ => false,
        });
        if !has_match { continue; }
        let old_insts = std::mem::take(&mut host.module.blocks[bi].instructions);
        let mut em = BlockEmitter::new(host, consts, bi, old_insts.len() + 8);
        for id in old_insts {
            let offset = em.host.module.values[id.index()].offset;
            let vty = em.host.module.values[id.index()].ty;
            let owner = em.host.origin_of(id).map_or(SliceOwner::Shared, |o| o.owner);
            let half = u8::from(owner == SliceOwner::Slice(1));
            match em.host.module.values[id.index()].op.clone() {
                Op::Sys(SysValue::LocalId(c)) if is_compute => {
                    let [x, y, _] = em.host.module.workgroup_size
                        .ok_or_else(|| refuse(Phase::Wave, "group-relative value without a workgroup size"))?;
                    if x == 0 || y == 0 { return Err(refuse(Phase::Wave, "group-relative value without a workgroup size")); }
                    let idx = em.emit(offset, Ty::U32, Op::Host(HostOp::LogicalIndex { half }), owner);
                    let word = match c {
                        0 => emit_umod_const(&mut em, offset, idx, x, owner),
                        1 => {
                            let row = emit_udiv_const(&mut em, offset, idx, x, owner);
                            emit_umod_const(&mut em, offset, row, y, owner)
                        }
                        2 => {
                            let xy = x.checked_mul(y).ok_or_else(|| refuse(Phase::Wave, "workgroup size overflow"))?;
                            emit_udiv_const(&mut em, offset, idx, xy, owner)
                        }
                        _ => return Err(refuse(Phase::Wave, "local id component")),
                    };
                    em.host.module.values[id.index()].op = Op::Bitcast(word);
                    changed = true;
                }
                Op::Sys(SysValue::WaveInGroup) if is_compute => {
                    let shift = em.const_val(Ty::U32, guest_shift);
                    let idx = em.emit(offset, Ty::U32, Op::Host(HostOp::LogicalIndex { half: 0 }), owner);
                    let wave_op = Op::Int(IntOp::Lshr, Args::new(&[idx, shift]));
                    if vty == Ty::U32 {
                        em.host.module.values[id.index()].op = wave_op;
                    } else {
                        let w = em.emit(offset, Ty::U32, wave_op, owner);
                        em.host.module.values[id.index()].op = Op::Bitcast(w);
                    }
                    changed = true;
                }
                Op::Sys(SysValue::GroupInfo) if is_compute => {
                    let size = em.host.module.workgroup_size.and_then(|s| s.into_iter().try_fold(1u32, u32::checked_mul))
                        .ok_or_else(|| refuse(Phase::Wave, "group-relative value without a workgroup size"))?;
                    let waves = size.div_ceil(em.host.module.guest.lanes());
                    if waves > GROUP_FIELD_MAX { return Err(refuse(Phase::Wave, "wave count outside the group info field")); }
                    let gshift = em.const_val(Ty::U32, guest_shift);
                    let sh6 = em.const_val(Ty::U32, u64::from(GROUP_WAVE_SHIFT));
                    let nw = em.const_val(Ty::U32, u64::from(waves));
                    let idx = em.emit(offset, Ty::U32, Op::Host(HostOp::LogicalIndex { half: 0 }), owner);
                    let wave = em.emit(offset, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[idx, gshift])), owner);
                    let hi = em.emit(offset, Ty::U32, Op::Int(IntOp::Shl, Args::new(&[wave, sh6])), owner);
                    let info_op = Op::Int(IntOp::Or, Args::new(&[hi, nw]));
                    if vty == Ty::U32 {
                        em.host.module.values[id.index()].op = info_op;
                    } else {
                        let w = em.emit(offset, Ty::U32, info_op, owner);
                        em.host.module.values[id.index()].op = Op::Bitcast(w);
                    }
                    changed = true;
                }
                Op::Mask(MaskOp::LaneBit, a) if a.as_slice().len() == 1 => {
                    em.host.module.values[id.index()].op = Op::Host(HostOp::LaneBit { mask: a.as_slice()[0], half });
                    changed = true;
                }
                Op::Mask(MaskOp::Mbcnt { high }, a) if a.as_slice().len() == 2 => {
                    let [mask, acc] = [a.as_slice()[0], a.as_slice()[1]];
                    let c32 = em.const_val(Ty::U32, 32);
                    let one = em.const_val(Ty::U32, 1);
                    let all = em.const_val(Ty::U32, u64::from(u32::MAX));
                    let zero = em.const_val(Ty::U32, 0);
                    let word = if em.host.module.guest == Width::W32 && high { zero } else {
                        em.emit(offset, Ty::U32, Op::Mask(MaskOp::Half { high }, Args::new(&[mask])), owner)
                    };
                    let lane = em.emit(offset, Ty::U32, Op::Host(HostOp::GuestLaneId { half }), owner);
                    let rel = if high { em.emit(offset, Ty::U32, Op::Int(IntOp::Sub, Args::new(&[lane, c32])), owner) } else { lane };
                    let above = em.emit(offset, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Ge, signed: false }, Args::new(&[rel, c32])), owner);
                    let sh = em.emit(offset, Ty::U32, Op::Int(IntOp::Shl, Args::new(&[one, rel])), owner);
                    let m0 = em.emit(offset, Ty::U32, Op::Int(IntOp::Sub, Args::new(&[sh, one])), owner);
                    let m1 = em.emit(offset, Ty::U32, Op::Select { condition: above, yes: all, no: m0 }, owner);
                    let m_final = if high {
                        let below = em.emit(offset, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[lane, c32])), owner);
                        em.emit(offset, Ty::U32, Op::Select { condition: below, yes: zero, no: m1 }, owner)
                    } else { m1 };
                    let bits = em.emit(offset, Ty::U32, Op::Int(IntOp::And, Args::new(&[word, m_final])), owner);
                    if matches!(em.host.module.values[acc.index()].op, Op::Bits(0)) {
                        em.host.module.values[id.index()].op = Op::Int(IntOp::PopCount, Args::new(&[bits]));
                    } else {
                        let c = em.emit(offset, Ty::U32, Op::Int(IntOp::PopCount, Args::new(&[bits])), owner);
                        em.host.module.values[id.index()].op = Op::Int(IntOp::Add, Args::new(&[c, acc]));
                    }
                    changed = true;
                }
                _ => {}
            }
            em.new_insts.push(id);
        }
        em.finish(bi);
    }
    Ok(changed)
}

#[cfg(test)]
mod tests;

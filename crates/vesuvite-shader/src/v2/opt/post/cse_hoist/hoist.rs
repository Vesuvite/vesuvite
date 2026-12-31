use super::pressure::{CfgInfo, OpCost, PressureBudget, PressureModel, SpanScratch, classify_value_cost};
use super::{PinnedSet, PureKey, pure_key};
use crate::v2::cfg::{Dominance, Terminator};
use crate::v2::host::{DescFlags, DescRepr, HostModule, SliceOwner};
use crate::v2::ir::{FxMap, FxSet, HostOp, Module, Op, Ty, ValueId};
use crate::v2::opt::post::{desc_meta, desc_meta_compatible, owner, owner_compatible};

pub(super) fn run(
    host: &mut HostModule,
    dom: &Dominance,
    cfg: &CfgInfo,
    pinned: &PinnedSet,
    pressure: &mut PressureModel,
    budget: &PressureBudget,
) {
    let n_blocks = host.module.blocks.len();
    let rpo_blocks = cfg.rpo_blocks.as_slice();
    if rpo_blocks.is_empty() {
        return;
    }
    let mut scratch = SpanScratch::new(n_blocks);
    place_entry_invariants(host, dom, cfg, pinned, pressure, budget, rpo_blocks, &mut scratch);
    hoist_loops(host, dom, cfg, pinned, pressure, budget, &mut scratch);
    hoist_lca(host, dom, cfg, pinned, pressure, budget, rpo_blocks, &mut scratch);
}

fn can_hoist_value(host: &HostModule, id: ValueId, allow_lane_bit: bool) -> bool {
    let m = &host.module;
    let v = &m.values[id.index()];
    if v.guard.is_some() || matches!(v.ty, Ty::Effect | Ty::Mask) {
        return false;
    }
    let t = v.op.traits();
    if t.effect.is_some()
        || t.collective
        || t.derivative
        || t.helper_sensitive
        || t.volatile
        || t.may_trap
        || t.wave_level
        || v.op.uses_quad_derivatives(m.stage)
    {
        return false;
    }
    let mask_ok = allow_lane_bit && matches!(v.op, Op::Host(HostOp::LaneBit { .. }));
    let paired = !host.half_origin.is_empty();
    let my_owner = if paired { owner(host, id) } else { SliceOwner::Shared };
    let mut ok = true;
    v.op.for_each_operand(|u| {
        let uty = m.values[u.index()].ty;
        if uty == Ty::Effect || (uty == Ty::Mask && !mask_ok) {
            ok = false;
        }
        if paired {
            let uo = owner(host, u);
            if uo != SliceOwner::Shared && uo != my_owner {
                ok = false;
            }
        }
    });
    ok
}

fn entry_header_end(m: &Module) -> usize {
    m.blocks[m.entry.0]
        .instructions
        .iter()
        .take_while(|&&id| {
            matches!(
                m.values[id.index()].op,
                Op::EntryEffect
                    | Op::EntryExec
                    | Op::Input(_)
                    | Op::Slot(_)
                    | Op::Phi(_)
                    | Op::DescriptorPhi(_)
            )
        })
        .count()
}

fn is_entry_invariant(op: &Op, multi_block: bool, in_loop: bool) -> Option<HostOp> {
    match *op {
        Op::Host(
            h @ (HostOp::PushWord { .. }
            | HostOp::HostBlockAddress { .. }
            | HostOp::TableWord { .. }
            | HostOp::LaneExists { .. }),
        ) => Some(h),
        // It hangs on its index.
        Op::Host(HostOp::HeapWord { .. }) => None,
        Op::Host(h @ (HostOp::LogicalIndex { .. } | HostOp::GuestLaneId { .. })) if multi_block || in_loop => Some(h),
        _ => None,
    }
}

fn place_entry_invariants(
    host: &mut HostModule,
    dom: &Dominance,
    cfg: &CfgInfo,
    pinned: &PinnedSet,
    pressure: &mut PressureModel,
    budget: &PressureBudget,
    rpo_blocks: &[usize],
    scratch: &mut SpanScratch,
) {
    let entry = host.module.entry.0;
    if pinned.is_block(entry) {
        return;
    }
    let multi_block = rpo_blocks.len() > 1;
    type EntryKey = (HostOp, Ty, SliceOwner, Option<DescRepr>, DescFlags);
    let mut occ_blocks: FxMap<EntryKey, Vec<usize>> = FxMap::default();
    let mut in_entry: FxSet<EntryKey> = FxSet::default();
    let mut move_in_entry: Vec<ValueId> = Vec::new();
    let header_end = entry_header_end(&host.module);

    for &b in rpo_blocks {
        let in_loop = cfg.inner_loop[b].is_some();
        for (pos, &id) in host.module.blocks[b].instructions.iter().enumerate() {
            let v = &host.module.values[id.index()];
            if v.guard.is_some() {
                continue;
            }
            let Some(h) = is_entry_invariant(&v.op, multi_block, in_loop) else {
                continue;
            };
            let (repr, flags) = desc_meta(host, id);
            let key = (h, v.ty, owner(host, id), repr, flags);
            let list = occ_blocks.entry(key).or_default();
            if list.last().copied() != Some(b) {
                list.push(b);
            }
            if b == entry {
                in_entry.insert(key);
                if pos >= header_end && !pinned.is_value(id) && can_hoist_value(host, id, false) {
                    move_in_entry.push(id);
                }
            }
        }
    }

    if occ_blocks.is_empty() {
        return;
    }
    let mut hoisted_from_other: Vec<ValueId> = Vec::new();
    let mut moved_mask = vec![false; host.module.values.len()];
    let mut dirty_blocks = vec![false; host.module.blocks.len()];
    for &id in &move_in_entry {
        moved_mask[id.index()] = true;
        dirty_blocks[entry] = true;
    }

    for &b in rpo_blocks {
        if !multi_block || b == entry || pinned.is_block(b) {
            continue;
        }
        let in_loop = cfg.inner_loop[b].is_some();
        let loop_body = cfg.inner_loop[b].and_then(|h| cfg.loop_bodies.get(&h));
        let mut loop_span_ready = false;
        for &id in &host.module.blocks[b].instructions {
            if pinned.is_value(id) || !can_hoist_value(host, id, false) {
                continue;
            }
            let v = &host.module.values[id.index()];
            let Some(h) = is_entry_invariant(&v.op, multi_block, in_loop) else {
                continue;
            };
            let (repr, flags) = desc_meta(host, id);
            let key = (h, v.ty, owner(host, id), repr, flags);
            if in_entry.contains(&key) {
                continue;
            }
            let blocks = occ_blocks.get(&key).map(Vec::as_slice).unwrap_or(&[]);
            if !in_loop && blocks.len() < 2 {
                continue;
            }
            let cost = classify_value_cost(host, id);
            let hoisted = if cost == OpCost::Free || pressure.value_dwords(id) == 0 {
                pressure.record_hoist_to(id, entry, &[]);
                true
            } else if in_loop {
                if !loop_span_ready {
                    cfg.collect_span(dom, entry, &[b], loop_body, scratch);
                    loop_span_ready = true;
                }
                let span = &scratch.blocks;
                if pressure.can_hoist_to(id, entry, cost, span, true, budget) {
                    pressure.record_hoist_to(id, entry, span);
                    true
                } else {
                    false
                }
            } else if let Some(limit) = pressure.max_span_for(id, cost, budget) {
                let span = {
                    let p = &*pressure;
                    cfg.collect_span_bounded(
                        dom,
                        entry,
                        blocks,
                        None,
                        limit,
                        |blk| blk != entry && !p.is_live_in(blk, id),
                        scratch,
                    )
                };
                if let Some(span) = span
                    && pressure.can_hoist_to(id, entry, cost, span, false, budget)
                {
                    pressure.record_hoist_to(id, entry, span);
                    true
                } else {
                    false
                }
            } else {
                let span = cfg.collect_span(dom, entry, blocks, None, scratch);
                if pressure.can_hoist_to(id, entry, cost, span, false, budget) {
                    pressure.record_hoist_to(id, entry, span);
                    true
                } else {
                    false
                }
            };
            if hoisted {
                in_entry.insert(key);
                moved_mask[id.index()] = true;
                dirty_blocks[b] = true;
                hoisted_from_other.push(id);
            }
        }
    }

    if move_in_entry.is_empty() && hoisted_from_other.is_empty() {
        return;
    }
    for (b, &dirty) in dirty_blocks.iter().enumerate() {
        if dirty {
            host.module.blocks[b].instructions.retain(|id| !moved_mask[id.index()]);
        }
    }
    let insert_at = entry_header_end(&host.module);
    let mut spliced = Vec::with_capacity(move_in_entry.len() + hoisted_from_other.len());
    spliced.extend(move_in_entry);
    spliced.extend(hoisted_from_other);
    host.module.blocks[entry].instructions.splice(insert_at..insert_at, spliced);
}

fn is_licm_op(op: &Op) -> bool {
    matches!(
        op,
        Op::Bits(_)
            | Op::Bitcast(_)
            | Op::Extract { .. }
            | Op::Compose(_)
            | Op::Select { .. }
            | Op::Int(..)
            | Op::Host(
                HostOp::LaneExists { .. }
                    | HostOp::LogicalIndex { .. }
                    | HostOp::GuestLaneId { .. }
                    | HostOp::SamplerHeapSlot { .. }
                    | HostOp::BufferLen { .. }
                    | HostOp::BindHandle { .. }
                    | HostOp::ImageExtent { .. }
                    | HostOp::ImageLevels { .. }
                    | HostOp::RecordCount { .. }
                    | HostOp::SlotDesc { .. }
                    | HostOp::PushWord { .. }
                    | HostOp::HostBlockAddress { .. }
                    | HostOp::TableWord { .. }
                    | HostOp::HeapWord { .. }
                    | HostOp::Ftz32 { .. }
                    | HostOp::FpSignMod { .. }
                    | HostOp::Clamp01 { .. }
                    | HostOp::FpHelper { .. }
                    | HostOp::Dot2Helper { .. }
                    | HostOp::BoolLogic { .. }
                    | HostOp::LaneBit { .. }
            )
    )
}

fn find_loop_target(
    host: &HostModule,
    dom: &Dominance,
    cfg: &CfgInfo,
    pinned: &PinnedSet,
    header: usize,
    body: &FxSet<usize>,
) -> Option<usize> {
    let mut outside_pred = None;
    let mut multi = false;
    for &p in &cfg.preds[header] {
        if !body.contains(&p) && dom.reachable(p) {
            if outside_pred.is_some() {
                multi = true;
                break;
            }
            outside_pred = Some(p);
        }
    }
    if !multi
        && let Some(p) = outside_pred
        && matches!(host.module.blocks[p].terminator, Terminator::Jump(j) if j.to.0 == header)
        && !pinned.is_block(p)
        && cfg.strictly_encloses(cfg.inner_loop[p], Some(header))
    {
        return Some(p);
    }
    let idom = dom.idom(header)?;
    if !pinned.is_block(idom) && cfg.strictly_encloses(cfg.inner_loop[idom], Some(header)) {
        Some(idom)
    } else {
        None
    }
}

fn hoist_loops(
    host: &mut HostModule,
    dom: &Dominance,
    cfg: &CfgInfo,
    pinned: &PinnedSet,
    pressure: &mut PressureModel,
    budget: &PressureBudget,
    scratch: &mut SpanScratch,
) {
    if cfg.loop_bodies.is_empty() {
        return;
    }
    let mut loops: Vec<(usize, &FxSet<usize>)> = cfg.loop_bodies.iter().map(|(&h, b)| (h, b)).collect();
    loops.sort_unstable_by_key(|&(h, b)| (b.len(), h));

    for (header, body) in loops {
        let Some(target) = find_loop_target(host, dom, cfg, pinned, header, body) else {
            continue;
        };
        let mut rpo_loop: Vec<usize> = body.iter().copied().filter(|&b| dom.reachable(b)).collect();
        rpo_loop.sort_unstable_by_key(|&b| dom.rpo(b));
        let mut hoisted = Vec::new();
        // RPO visits in-loop defs before users so invariant chains hoist together in one sweep.
        for &b in &rpo_loop {
            if pinned.is_block(b) {
                continue;
            }
            let mut span_ready = false;
            let mut insts = std::mem::take(&mut host.module.blocks[b].instructions);
            insts.retain(|&id| {
                if pinned.is_value(id) {
                    return true;
                }
                let v = &host.module.values[id.index()];
                if !is_licm_op(&v.op) || !can_hoist_value(host, id, true) {
                    return true;
                }
                let mut inv = true;
                v.op.for_each_operand(|u| {
                    inv &= pressure
                        .def_block(u)
                        .is_some_and(|d| !body.contains(&d) && dom.dominates(d, target));
                });
                if !inv {
                    return true;
                }
                let cost = classify_value_cost(host, id);
                if cost == OpCost::Free || pressure.value_dwords(id) == 0 {
                    pressure.record_hoist_to(id, target, &[]);
                    hoisted.push(id);
                    return false;
                }
                if !span_ready {
                    cfg.collect_span(dom, target, &[b], Some(body), scratch);
                    span_ready = true;
                }
                let span = &scratch.blocks;
                if pressure.can_hoist_to(id, target, cost, span, true, budget) {
                    pressure.record_hoist_to(id, target, span);
                    hoisted.push(id);
                    false
                } else {
                    true
                }
            });
            host.module.blocks[b].instructions = insts;
        }
        if !hoisted.is_empty() {
            host.module.blocks[target].instructions.extend(hoisted);
        }
    }
}

fn is_lca_op(op: &Op) -> bool {
    // A pick is read where it is used: above a branch, lanes that never use it would read it too.
    if matches!(op, Op::Host(HostOp::HeapWord { .. })) {
        return false;
    }
    matches!(
        op,
        Op::Bits(_)
            | Op::Bitcast(_)
            | Op::Extract { .. }
            | Op::Select { .. }
            | Op::Int(..)
            | Op::Host(
                HostOp::PushWord { .. }
                    | HostOp::HostBlockAddress { .. }
                    | HostOp::TableWord { .. }
                    | HostOp::SamplerHeapSlot { .. }
                    | HostOp::BufferLen { .. }
                    | HostOp::BindHandle { .. }
                    | HostOp::ImageExtent { .. }
                    | HostOp::ImageLevels { .. }
                    | HostOp::RecordCount { .. }
                    | HostOp::SlotDesc { .. }
                    | HostOp::Ftz32 { .. }
                    | HostOp::FpSignMod { .. }
                    | HostOp::Clamp01 { .. }
                    | HostOp::FpHelper { .. }
                    | HostOp::Dot2Helper { .. }
                    | HostOp::BoolLogic { .. }
            )
    )
}

pub(super) fn lca_operand_rep_compatible(
    host: &HostModule,
    pinned: &PinnedSet,
    u: ValueId,
    r: ValueId,
) -> bool {
    !pinned.is_twin(r)
        && host.module.values[r.index()].ty == host.module.values[u.index()].ty
        && owner_compatible(host, u, r)
        && desc_meta_compatible(host, r, u)
}

fn hoist_lca(
    host: &mut HostModule,
    dom: &Dominance,
    cfg: &CfgInfo,
    pinned: &PinnedSet,
    pressure: &mut PressureModel,
    budget: &PressureBudget,
    rpo_blocks: &[usize],
    scratch: &mut SpanScratch,
) {
    if budget.max_cross_block_hoists == 0 || rpo_blocks.len() < 3 {
        return;
    }
    const FG_EMPTY: u32 = u32::MAX;
    const FG_PROMOTED: u32 = u32::MAX - 1;
    #[derive(Clone, Copy)]
    struct FirstGroup {
        block: u32,
        id: ValueId,
        inner: u32,
        seq: u32,
    }
    let encode_inner = |inner: Option<usize>| inner.map_or(u32::MAX, |h| h as u32);
    let decode_inner = |enc: u32| (enc != u32::MAX).then_some(enc as usize);

    let n_vals = host.module.values.len();
    let mut vn: Vec<u32> = (0..n_vals as u32).collect();
    let mut vn_table: FxMap<(PureKey, Ty, SliceOwner, Option<DescRepr>, DescFlags), u32> = FxMap::default();
    vn_table.reserve(n_vals / 2);
    let mut first_rep = vec![ValueId(u32::MAX); n_vals];
    let mut extra_reps: FxMap<u32, Vec<ValueId>> = FxMap::default();
    let mut first_group = vec![
        FirstGroup { block: FG_EMPTY, id: ValueId(0), inner: u32::MAX, seq: 0 };
        n_vals
    ];
    let mut multi_groups: FxMap<(u32, Option<usize>), (u32, Vec<(usize, ValueId)>)> = FxMap::default();
    let mut next_seq = 0u32;

    for &b in rpo_blocks {
        let inner = cfg.inner_loop[b];
        for &id in &host.module.blocks[b].instructions {
            let v = &host.module.values[id.index()];
            if v.guard.is_some() {
                continue;
            }
            let Some(pk) = pure_key(&v.op, |u| ValueId(vn[u.index()])) else {
                continue;
            };
            let own = owner(host, id);
            let (repr, flags) = desc_meta(host, id);
            let num = *vn_table.entry((pk, v.ty, own, repr, flags)).or_insert(id.0);
            vn[id.index()] = num;
            if !pinned.is_twin(id) {
                let fi = num as usize;
                if first_rep[fi] == ValueId(u32::MAX) {
                    first_rep[fi] = id;
                } else if pressure.def_block(first_rep[fi]) != Some(b) {
                    let reps = extra_reps.entry(num).or_default();
                    if !reps.iter().any(|&r| pressure.def_block(r) == Some(b)) {
                        reps.push(id);
                    }
                }
            }
            if !pinned.is_block(b) && is_lca_op(&v.op) && can_hoist_value(host, id, false) {
                let fi = num as usize;
                let fg = first_group[fi];
                if fg.block == FG_EMPTY {
                    first_group[fi] = FirstGroup { block: b as u32, id, inner: encode_inner(inner), seq: next_seq };
                    next_seq += 1;
                } else {
                    if fg.block != FG_PROMOTED {
                        first_group[fi].block = FG_PROMOTED;
                        let prev_gk = (num, decode_inner(fg.inner));
                        multi_groups.insert(prev_gk, (fg.seq, vec![(fg.block as usize, fg.id)]));
                    }
                    let gk = (num, inner);
                    multi_groups
                        .entry(gk)
                        .or_insert_with(|| {
                            let s = next_seq;
                            next_seq += 1;
                            (s, Vec::new())
                        })
                        .1
                        .push((b, id));
                }
            }
        }
    }

    let mut group_order: Vec<(u32, (u32, Option<usize>))> = multi_groups
        .iter()
        .filter(|(_, (_, m))| m.len() >= 2)
        .map(|(&gk, &(seq, _))| (seq, gk))
        .collect();
    group_order.sort_unstable_by_key(|&(seq, _)| seq);

    let mut hoisted_count = 0usize;
    let mut rewrites: Vec<(ValueId, ValueId)> = Vec::new();
    let mut extend_operands: Vec<ValueId> = Vec::new();
    let mut distinct_blocks: Vec<usize> = Vec::new();

    for (_, gk) in group_order {
        if hoisted_count >= budget.max_cross_block_hoists {
            break;
        }
        let (group_vn, inner) = gk;
        let members = &multi_groups[&gk].1;
        distinct_blocks.clear();
        for &(b, _) in members {
            if !distinct_blocks.contains(&b) {
                distinct_blocks.push(b);
            }
        }
        if distinct_blocks.len() < 2 {
            continue;
        }
        let Some(lca) = distinct_blocks
            .iter()
            .copied()
            .try_fold(distinct_blocks[0], |acc, b| CfgInfo::lowest_common_dominator(dom, acc, b))
        else {
            continue;
        };
        if cfg.inner_loop[lca] != inner || pinned.is_block(lca) || distinct_blocks.contains(&lca) {
            continue;
        }
        let first_r = first_rep[group_vn as usize];
        let rep_dominates = |r: ValueId| {
            pressure
                .def_block(r)
                .is_some_and(|d| d == lca || (cfg.inner_loop[d] == inner && dom.dominates(d, lca)))
        };
        let already_dominated = (first_r != ValueId(u32::MAX) && rep_dominates(first_r))
            || extra_reps.get(&group_vn).is_some_and(|reps| reps.iter().copied().any(rep_dominates));
        if already_dominated {
            continue;
        }

        let mut chosen = None;
        for &(b, cand) in members {
            if pinned.is_value(cand) {
                continue;
            }
            rewrites.clear();
            extend_operands.clear();
            let mut ops_ok = true;
            host.module.values[cand.index()].op.for_each_operand(|u| {
                if !ops_ok {
                    return;
                }
                if pressure.def_block(u).is_some_and(|d| dom.dominates(d, lca)) {
                    return;
                }
                let u_vn = vn[u.index()];
                let first_u = first_rep[u_vn as usize];
                let eval_rep = |r: ValueId| {
                    let d = pressure.def_block(r)?;
                    if !dom.dominates(d, lca) || !lca_operand_rep_compatible(host, pinned, u, r) {
                        return None;
                    }
                    Some((dom.rpo(d), d, r))
                };
                let mut best = (first_u != ValueId(u32::MAX)).then(|| eval_rep(first_u)).flatten();
                if let Some(reps) = extra_reps.get(&u_vn) {
                    for &r in reps {
                        if let Some(cand_r) = eval_rep(r)
                            && best.is_none_or(|cur| cand_r.0 >= cur.0)
                        {
                            best = Some(cand_r);
                        }
                    }
                }
                let Some((_, d, r)) = best else {
                    ops_ok = false;
                    return;
                };
                if d != lca && !pressure.is_live_in(lca, r) {
                    let r_cost = classify_value_cost(host, r);
                    if r_cost != OpCost::Free && pressure.value_dwords(r) > 0 {
                        let ok = if let Some(limit) = pressure.max_span_for(r, r_cost, budget) {
                            let p = &*pressure;
                            cfg.collect_span_bounded(
                                dom,
                                d,
                                &[lca],
                                None,
                                limit,
                                |blk| blk != d && !p.is_live_in(blk, r),
                                scratch,
                            )
                            .is_some_and(|r_span| p.can_extend(r, r_cost, r_span, false, budget))
                        } else {
                            let r_span = cfg.collect_span(dom, d, &[lca], None, scratch);
                            pressure.can_extend(r, r_cost, r_span, false, budget)
                        };
                        if !ok {
                            ops_ok = false;
                            return;
                        }
                        if !extend_operands.contains(&r) {
                            extend_operands.push(r);
                        }
                    }
                }
                if !rewrites.iter().any(|&(old, _)| old == u) {
                    rewrites.push((u, r));
                }
            });
            if ops_ok {
                chosen = Some((b, cand));
                break;
            }
        }

        let Some((old_block, rep_id)) = chosen else {
            continue;
        };
        let cost = classify_value_cost(host, rep_id);
        let zero_cost = cost == OpCost::Free || pressure.value_dwords(rep_id) == 0;
        if !zero_cost {
            let ok = if let Some(limit) = pressure.max_span_for(rep_id, cost, budget) {
                let p = &*pressure;
                cfg.collect_span_bounded(
                    dom,
                    lca,
                    &distinct_blocks,
                    None,
                    limit,
                    |blk| blk != lca && !p.is_live_in(blk, rep_id),
                    scratch,
                )
                .is_some_and(|span| p.can_hoist_to(rep_id, lca, cost, span, false, budget))
            } else {
                let span = cfg.collect_span(dom, lca, &distinct_blocks, None, scratch);
                pressure.can_hoist_to(rep_id, lca, cost, span, false, budget)
            };
            if !ok {
                continue;
            }
        }
        if !rewrites.is_empty() {
            host.module.for_each_value_use_mut(rep_id, |_, opnd| {
                if let Some(&(_, r)) = rewrites.iter().find(|&&(old, _)| old == *opnd) {
                    *opnd = r;
                }
            });
            for &r in &extend_operands {
                if let Some(d) = pressure.def_block(r) {
                    let r_span = cfg.collect_span(dom, d, &[lca], None, scratch);
                    pressure.record_extend(r, r_span);
                }
            }
        }
        host.module.blocks[old_block].instructions.retain(|&id| id != rep_id);
        host.module.blocks[lca].instructions.push(rep_id);
        if zero_cost {
            pressure.record_hoist_to(rep_id, lca, &[]);
        } else if extend_operands.is_empty() {
            pressure.record_hoist_to(rep_id, lca, &scratch.blocks);
        } else {
            let span = cfg.collect_span(dom, lca, &distinct_blocks, None, scratch);
            pressure.record_hoist_to(rep_id, lca, span);
        }
        let fi = group_vn as usize;
        if first_rep[fi] == ValueId(u32::MAX) {
            first_rep[fi] = rep_id;
        } else if first_rep[fi] != rep_id {
            let reps = extra_reps.entry(group_vn).or_default();
            if !reps.contains(&rep_id) {
                reps.push(rep_id);
            }
        }
        if cost != OpCost::Free {
            hoisted_count += 1;
        }
    }
}

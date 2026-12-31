use crate::v2::cfg::{Block, BlockId, Dominance, Edge, EdgeId, Terminator};
use crate::v2::contracts::{Phase, V2Error, WaveModel, refuse};
use crate::v2::ir::{
    BoolOp, DeadArm, DescriptorArm, FxMap, FxSet, HostOp, IntOp, MaskOp, Module, Op, Ty, Value,
    ValueId,
};
use crate::v2::wave::exchange::{ExchangePlan, RendezvousIf, RendezvousLoop, empty_jump_arm};
use super::cfg_split::BlockRemapTracker;
use super::exchange_sites::{LoweringConsts, append_val, ensure_effect_chain, leading_phi_count};
use super::preserve_mask::{
    any_mask_of, collect_all_loop_headers, mask_sub_ext, split_merge_for_exec_select,
    val_preserves_hdr_outside_mask,
};
use super::region_edits::{
    IfTopology, LoopSnapshot, LoweredRendezvousOutput, MergePhiCapture,
    add_break_arm_to_target_phis, collapse_empty_arm_in_regions, rewrite_loop_node,
    split_two_sided_if_in_regions,
};
use super::rendezvous_loop::lower_rendezvous_phase2;

pub(super) struct RendezvousPhase1 {
    pub(super) consts: LoweringConsts,
    pub(super) planned_ifs: Vec<RendezvousIf>,
    pub(super) planned_loops: Vec<RendezvousLoop>,
    pub(super) snapshots: Vec<LoopSnapshot>,
    pub(super) if_topos: FxMap<BlockId, IfTopology>,
}

pub(super) fn lower_rendezvous(
    m: &mut Module,
    ex: &ExchangePlan,
    one_barrier: bool,
    blocks: &mut BlockRemapTracker,
) -> Result<LoweredRendezvousOutput, V2Error> {
    let Some(phase1) = lower_rendezvous_phase1(m, ex, blocks)? else {
        return Ok(LoweredRendezvousOutput::default());
    };
    lower_rendezvous_phase2(m, ex, one_barrier, phase1)
}

fn desc_lane_bit_of(m: &Module, c: ValueId) -> Option<(ValueId, bool)> {
    let v = m.values.get(c.index())?;
    if v.guard.is_some() {
        return None;
    }
    if let Op::Mask(MaskOp::LaneBit, a) = &v.op {
        return a.as_slice().first().copied().map(|x| (x, false));
    }
    if v.ty != Ty::BOOL {
        return None;
    }
    let inner = match &v.op {
        Op::Int(IntOp::Not, a) => a.as_slice().first().copied()?,
        Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs, rhs: None }) => *lhs,
        Op::Select { condition, yes, no }
            if matches!(m.values.get(yes.index()).map(|u| &u.op), Some(Op::Bits(0)))
                && matches!(m.values.get(no.index()).map(|u| &u.op), Some(Op::Bits(1))) =>
        {
            *condition
        }
        _ => return None,
    };
    let iv = m.values.get(inner.index())?;
    if iv.guard.is_some() {
        return None;
    }
    match &iv.op {
        Op::Mask(MaskOp::LaneBit, a) => a.as_slice().first().copied().map(|x| (x, true)),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn desc_preserves_hdr_outside_mask(
    m: &Module,
    cur: ValueId,
    hdr_val: ValueId,
    exec_inner: ValueId,
    active_set: &FxSet<BlockId>,
    in_any_loop: &FxSet<BlockId>,
    rl_merges: &FxSet<BlockId>,
    def_block: &[Option<usize>],
    dom: &Dominance,
    dom_blocks: usize,
    loop_headers: &FxSet<BlockId>,
    depth: u8,
) -> bool {
    if cur == hdr_val {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let (Some(v), Some(hv)) = (m.values.get(cur.index()), m.values.get(hdr_val.index())) else {
        return false;
    };
    if v.ty != hv.ty || !matches!(v.ty, Ty::Desc(_)) || v.guard.is_some() {
        return false;
    }
    let Some(bi) = def_block.get(cur.index()).copied().flatten() else {
        return false;
    };
    let b = BlockId(bi);
    if in_any_loop.contains(&b) || (matches!(v.op, Op::Phi(_) | Op::DescriptorPhi(_)) && rl_merges.contains(&b)) {
        return false;
    }
    let rec = |next: ValueId| {
        desc_preserves_hdr_outside_mask(
            m,
            next,
            hdr_val,
            exec_inner,
            active_set,
            in_any_loop,
            rl_merges,
            def_block,
            dom,
            dom_blocks,
            loop_headers,
            depth - 1,
        )
    };
    match &v.op {
        Op::Select { condition, yes, no } => match desc_lane_bit_of(m, *condition) {
            Some((mask, false))
                if mask_sub_ext(m, mask, exec_inner, in_any_loop, rl_merges, def_block, dom, dom_blocks, loop_headers) =>
            {
                rec(*no)
            }
            Some((mask, true))
                if mask_sub_ext(m, mask, exec_inner, in_any_loop, rl_merges, def_block, dom, dom_blocks, loop_headers) =>
            {
                rec(*yes)
            }
            _ => rec(*yes) && rec(*no),
        },
        Op::DescriptorPhi(arms) if !arms.is_empty() && active_set.contains(&b) => arms.iter().all(|(_, arm)| match arm {
            DescriptorArm::Bound(x) => *x == cur || rec(*x),
            DescriptorArm::Dead(_) | DescriptorArm::Pending(_) => false,
        }),
        _ => false,
    }
}

fn lower_rendezvous_phase1(
    m: &mut Module,
    ex: &ExchangePlan,
    blocks: &mut BlockRemapTracker,
) -> Result<Option<RendezvousPhase1>, V2Error> {
    if ex.rendezvous.is_empty() && ex.rendezvous_loops.is_empty() {
        return Ok(None);
    }
    ensure_effect_chain(m)?;
    let mut consts = LoweringConsts::default();
    let mut planned_ifs = ex.rendezvous.clone();
    let mut planned_loops = ex.rendezvous_loops.clone();

    // Phase 1b-i: collapse empty jump-only arms in RendezvousIfs to 1-sided CFG edges before snapshotting loops.
    let num_ifs = planned_ifs.len();
    {
        let mut pred_counts: Vec<usize> = vec![0; m.blocks.len()];
        let mut sole_pred: Vec<Option<BlockId>> = vec![None; m.blocks.len()];
        for (bi, blk) in m.blocks.iter().enumerate() {
            for e in blk.terminator.edges() {
                pred_counts[e.to.0] += 1;
                sole_pred[e.to.0] = if pred_counts[e.to.0] == 1 { Some(BlockId(bi)) } else { None };
            }
        }
        for idx in 0..num_ifs {
            let hdr = planned_ifs[idx].header;
            let merge = planned_ifs[idx].merge;
            let Terminator::If { yes: yes_edge, no: no_edge, .. } = m.blocks[hdr.0].terminator else {
                return Err(refuse(Phase::Wave, "rendezvous header must terminate with If"));
            };
            let collapse: Option<(bool, BlockId)> =
                if planned_ifs[idx].no_blocks.is_empty() && no_edge.to != merge {
                    Some((false, no_edge.to))
                } else if planned_ifs[idx].yes_blocks.is_empty() && yes_edge.to != merge {
                    Some((true, yes_edge.to))
                } else if planned_ifs[idx].two_sided() && yes_edge.to != merge && no_edge.to != merge {
                    if let Some(eb) = empty_jump_arm(
                        m,
                        &planned_ifs[idx].no_blocks,
                        no_edge.to,
                        hdr,
                        merge,
                        sole_pred[no_edge.to.0] == Some(hdr),
                    ) {
                        Some((false, eb))
                    } else {
                        empty_jump_arm(
                            m,
                            &planned_ifs[idx].yes_blocks,
                            yes_edge.to,
                            hdr,
                            merge,
                            sole_pred[yes_edge.to.0] == Some(hdr),
                        )
                        .map(|eb| (true, eb))
                    }
                } else {
                    None
                };
            let Some((collapse_yes, empty_blk)) = collapse else { continue };
            let Terminator::Jump(jump_edge) = m.blocks[empty_blk.0].terminator else {
                return Err(refuse(Phase::Wave, "collapsed rendezvous arm must jump to merge"));
            };
            let only_effect_phis = m.blocks[empty_blk.0].instructions.iter().all(|&id| {
                let v = &m.values[id.index()];
                v.ty == Ty::Effect && matches!(v.op, Op::Phi(_))
            });
            if jump_edge.to != merge || !only_effect_phis || sole_pred[empty_blk.0] != Some(hdr) {
                return Err(refuse(Phase::Wave, "collapsed rendezvous arm is not an empty jump bridge"));
            }
            let successor = usize::from(!collapse_yes);
            if let Terminator::If { yes, no, .. } = &mut m.blocks[hdr.0].terminator {
                if collapse_yes {
                    *yes = jump_edge;
                } else {
                    *no = jump_edge;
                }
            }
            // Keep `empty_blk` unreachable from `entry` with a self-loop so its virtual `Ty::Effect` phi stays valid
            // under `Module::verify` (`PhiArms::exact` requires >= 1 incoming edge) without shifting any `BlockId`.
            let empty_exec = m.blocks[empty_blk.0].exec;
            m.blocks[empty_blk.0].terminator = Terminator::Jump(Edge { to: empty_blk, exec: empty_exec });
            for &id in &m.blocks[empty_blk.0].instructions {
                if let Op::Phi(arms) = &mut m.values[id.index()].op {
                    *arms = vec![(EdgeId { from: empty_blk, successor: 0 }, id)];
                }
            }
            let old_edge = EdgeId { from: empty_blk, successor: 0 };
            let new_edge = EdgeId { from: hdr, successor };
            let phi_count = leading_phi_count(m, merge);
            for i in 0..phi_count {
                let id = m.blocks[merge.0].instructions[i];
                match &mut m.values[id.index()].op {
                    Op::Phi(arms) => {
                        for (e, _) in arms {
                            if *e == old_edge {
                                *e = new_edge;
                            }
                        }
                    }
                    Op::DescriptorPhi(arms) => {
                        for (e, _) in arms {
                            if *e == old_edge {
                                *e = new_edge;
                            }
                        }
                    }
                    _ => {}
                }
            }
            if !collapse_empty_arm_in_regions(&mut m.regions, hdr, merge, collapse_yes, empty_blk) {
                return Err(refuse(Phase::Wave, "rendezvous If missing from structured regions"));
            }
            if collapse_yes {
                planned_ifs[idx].yes_blocks.clear();
                planned_ifs[idx].yes_entry = merge;
            } else {
                planned_ifs[idx].no_blocks.clear();
                planned_ifs[idx].no_entry = merge;
            }
            for pr in &mut planned_ifs {
                pr.yes_blocks.retain(|&b| b != empty_blk);
                pr.no_blocks.retain(|&b| b != empty_blk);
            }
            for rl in &mut planned_loops {
                rl.blocks.retain(|&b| b != empty_blk);
            }
        }
    }

    // Snapshot loop merge phis and escaping loop-body values before any loop CFG mutation.
    let mut snapshots: Vec<LoopSnapshot> = Vec::with_capacity(planned_loops.len());
    if !planned_loops.is_empty() {
        let pre_dom = Dominance::forward(m);
        let mut loop_sets: Vec<FxSet<BlockId>> = Vec::with_capacity(planned_loops.len());
        let mut merge_phis_all: Vec<Vec<MergePhiCapture>> = Vec::with_capacity(planned_loops.len());
        let mut in_any_loop_val = vec![false; m.values.len()];
        let mut val_def_blk = vec![u32::MAX; m.values.len()];
        for rl in &planned_loops {
            let mut loop_set = FxSet::with_capacity_and_hasher(rl.blocks.len(), Default::default());
            for &blk in &rl.blocks {
                loop_set.insert(blk);
                for &v in &m.blocks[blk.0].instructions {
                    let val = &m.values[v.index()];
                    if val.ty != Ty::Effect && !matches!(val.op, Op::Bits(_)) {
                        in_any_loop_val[v.index()] = true;
                        val_def_blk[v.index()] = blk.0 as u32;
                    }
                }
            }
            let mut merge_phis = Vec::new();
            for &v in &m.blocks[rl.merge.0].instructions {
                let val = &m.values[v.index()];
                if !matches!(val.op, Op::Phi(_) | Op::DescriptorPhi(_)) {
                    break;
                }
                if val.ty == Ty::Effect {
                    continue;
                }
                match &val.op {
                    Op::Phi(arms) => {
                        let mut by_break = FxMap::with_capacity_and_hasher(arms.len(), Default::default());
                        for &(e, a) in arms {
                            by_break.insert(e.from, a);
                        }
                        merge_phis.push(MergePhiCapture::Value { phi_id: v, ty: val.ty, by_break });
                    }
                    Op::DescriptorPhi(arms) => {
                        let mut by_break = FxMap::with_capacity_and_hasher(arms.len(), Default::default());
                        for (e, a) in arms {
                            by_break.insert(e.from, a.clone());
                        }
                        merge_phis.push(MergePhiCapture::Desc { phi_id: v, ty: val.ty, by_break });
                    }
                    _ => {}
                }
            }
            loop_sets.push(loop_set);
            merge_phis_all.push(merge_phis);
        }
        let mut escaped_all: Vec<Vec<ValueId>> = vec![Vec::new(); planned_loops.len()];
        let single_loop = planned_loops.len() == 1;
        for (bi, blk) in m.blocks.iter().enumerate() {
            let ub = BlockId(bi);
            if !pre_dom.reachable(bi) || (single_loop && loop_sets[0].contains(&ub)) {
                continue;
            }
            let mut note = |id: ValueId, is_phi: bool| {
                if !in_any_loop_val.get(id.index()).copied().unwrap_or(false) {
                    return;
                }
                let def_b = BlockId(val_def_blk[id.index()] as usize);
                for li in 0..planned_loops.len() {
                    if !(is_phi && ub == planned_loops[li].merge)
                        && !loop_sets[li].contains(&ub)
                        && loop_sets[li].contains(&def_b)
                    {
                        escaped_all[li].push(id);
                    }
                }
            };
            note(blk.exec.0, false);
            match &blk.terminator {
                Terminator::If { condition, .. } => note(*condition, false),
                Terminator::Switch { selector, .. } => note(*selector, false),
                _ => {}
            }
            for e in blk.terminator.edges() {
                note(e.exec.0, false);
            }
            for &u in &blk.instructions {
                let val = &m.values[u.index()];
                let is_phi = matches!(val.op, Op::Phi(_) | Op::DescriptorPhi(_));
                if single_loop && is_phi && ub == planned_loops[0].merge {
                    continue;
                }
                val.op.for_each_operand(|id| note(id, is_phi));
                if let Some(g) = val.guard {
                    note(g.0, is_phi);
                }
            }
        }
        for ((loop_set, merge_phis), mut escaped_ids) in
            loop_sets.into_iter().zip(merge_phis_all).zip(escaped_all)
        {
            escaped_ids.sort_unstable_by_key(|v| v.0);
            escaped_ids.dedup();
            let escaped: Vec<(ValueId, Ty)> =
                escaped_ids.into_iter().map(|v| (v, m.values[v.index()].ty)).collect();
            snapshots.push(LoopSnapshot { loop_set, merge_phis, escaped });
        }
    }

    // Phase 1a: retarget RendezvousLoop breaks into interior targets and turn continuing into a conditional latch.
    let placeholder_bool = consts.bits(m, Ty::BOOL, 0);
    for rl in &planned_loops {
        let mut break_targets: FxMap<BlockId, BlockId> = FxMap::default();
        for &(brk, target) in &rl.breaks {
            let Terminator::Break(edge) = m.blocks[brk.0].terminator else {
                return Err(refuse(Phase::Wave, "rendezvous loop break without Break terminator"));
            };
            m.blocks[brk.0].terminator = Terminator::Jump(Edge { to: target, exec: edge.exec });
            add_break_arm_to_target_phis(m, target, brk, &mut consts);
            break_targets.insert(brk, target);
        }
        let Terminator::Continue(edge) = m.blocks[rl.continuing.0].terminator else {
            return Err(refuse(Phase::Wave, "rendezvous loop continuing without Continue terminator"));
        };
        m.blocks[rl.continuing.0].terminator = Terminator::If {
            condition: placeholder_bool,
            yes: Edge { to: rl.header, exec: edge.exec },
            no: Edge { to: rl.merge, exec: edge.exec },
        };
        if !rewrite_loop_node(&mut m.regions, rl.header, &break_targets) {
            return Err(refuse(Phase::Wave, "rendezvous loop missing from structured regions"));
        }
    }

    // Phase 1b-ii: sequentialize 2-sided RendezvousIfs with explicit after_yes blocks and convert merge phis to Select.
    let mut if_topos: FxMap<BlockId, IfTopology> = FxMap::with_capacity_and_hasher(num_ifs, Default::default());
    for idx in 0..num_ifs {
        if !planned_ifs[idx].two_sided() {
            continue;
        }
        let r = planned_ifs[idx].clone();
        let Terminator::If { condition: orig_cond, yes: yes_edge, no: no_edge } = m.blocks[r.header.0].terminator
        else {
            return Err(refuse(Phase::Wave, "rendezvous header must terminate with If"));
        };
        let yset: FxSet<BlockId> = r.yes_blocks.iter().copied().collect();
        let nset: FxSet<BlockId> = r.no_blocks.iter().copied().collect();
        let mut merge_selects = Vec::new();
        let ay = BlockId(m.blocks.len());
        let hdr_exec = m.blocks[r.header.0].exec;
        let ay_term = Terminator::If {
            condition: placeholder_bool,
            yes: no_edge,
            no: Edge { to: r.merge, exec: hdr_exec },
        };
        m.blocks.push(Block::new(hdr_exec, Vec::new(), ay_term));
        blocks.grow_to(m.blocks.len());
        m.blocks[r.header.0].terminator = Terminator::If {
            condition: placeholder_bool,
            yes: yes_edge,
            no: Edge { to: ay, exec: hdr_exec },
        };
        for &yb in &r.yes_blocks {
            for e in m.blocks[yb.0].terminator.edges_mut() {
                if e.to == r.merge {
                    e.to = ay;
                }
            }
        }
        if !split_two_sided_if_in_regions(&mut m.regions, r.header, ay, r.merge) {
            return Err(refuse(Phase::Wave, "rendezvous If missing from structured regions"));
        }
        for (rl, snap) in planned_loops.iter_mut().zip(snapshots.iter_mut()) {
            if snap.loop_set.contains(&r.header) {
                snap.loop_set.insert(ay);
                rl.blocks.push(ay);
            }
        }
        for prev_topo in if_topos.values_mut() {
            if prev_topo.yes_blocks.contains(&r.header) {
                prev_topo.yes_blocks.insert(ay);
            }
            if prev_topo.no_blocks.contains(&r.header) {
                prev_topo.no_blocks.insert(ay);
            }
        }
        for pr in &mut planned_ifs {
            if pr.header != r.header {
                if pr.yes_blocks.contains(&r.header) {
                    pr.yes_blocks.push(ay);
                }
                if pr.no_blocks.contains(&r.header) {
                    pr.no_blocks.push(ay);
                }
            }
        }
        let phi_count = leading_phi_count(m, r.merge);
        let old_phis: Vec<ValueId> = m.blocks[r.merge.0].instructions[..phi_count].to_vec();
        let mut new_merge_phis = Vec::with_capacity(phi_count);
        let mut moved_selects = Vec::new();
        for v in old_phis {
            let ty = m.values[v.index()].ty;
            let offset = m.values[v.index()].offset;
            if ty == Ty::Effect {
                new_merge_phis.push(v);
                continue;
            }
            match m.values[v.index()].op.clone() {
                Op::Phi(arms) => {
                    let mut yes_arms: Vec<(EdgeId, ValueId)> =
                        arms.iter().copied().filter(|&(e, _)| yset.contains(&e.from)).collect();
                    let mut no_arms: Vec<(EdgeId, ValueId)> =
                        arms.iter().copied().filter(|&(e, _)| nset.contains(&e.from)).collect();
                    let zero = consts.bits(m, ty, 0);
                    yes_arms.push((EdgeId { from: r.header, successor: 1 }, zero));
                    no_arms.push((EdgeId { from: ay, successor: 1 }, zero));
                    let yes_phi = ValueId(m.values.len() as u32);
                    m.values.push(Value { offset, ty, op: Op::Phi(yes_arms), guard: None });
                    m.blocks[ay.0].instructions.push(yes_phi);
                    let no_phi = ValueId(m.values.len() as u32);
                    m.values.push(Value { offset, ty, op: Op::Phi(no_arms), guard: None });
                    new_merge_phis.push(no_phi);
                    m.values[v.index()].op = Op::Select {
                        condition: placeholder_bool,
                        yes: yes_phi,
                        no: no_phi,
                    };
                    moved_selects.push(v);
                    merge_selects.push(v);
                }
                Op::DescriptorPhi(arms) => {
                    let mut yes_arms: Vec<(EdgeId, DescriptorArm)> =
                        arms.iter().filter(|(e, _)| yset.contains(&e.from)).cloned().collect();
                    let mut no_arms: Vec<(EdgeId, DescriptorArm)> =
                        arms.iter().filter(|(e, _)| nset.contains(&e.from)).cloned().collect();
                    let dead = DescriptorArm::Dead(DeadArm::new(WaveModel::SplitExchange));
                    yes_arms.push((EdgeId { from: r.header, successor: 1 }, dead.clone()));
                    no_arms.push((EdgeId { from: ay, successor: 1 }, dead));
                    let yes_phi = ValueId(m.values.len() as u32);
                    m.values.push(Value { offset, ty, op: Op::DescriptorPhi(yes_arms), guard: None });
                    m.blocks[ay.0].instructions.push(yes_phi);
                    let no_phi = ValueId(m.values.len() as u32);
                    m.values.push(Value { offset, ty, op: Op::DescriptorPhi(no_arms), guard: None });
                    new_merge_phis.push(no_phi);
                    m.values[v.index()].op = Op::Select {
                        condition: placeholder_bool,
                        yes: yes_phi,
                        no: no_phi,
                    };
                    moved_selects.push(v);
                    merge_selects.push(v);
                }
                _ => new_merge_phis.push(v),
            }
        }
        let selects_end = new_merge_phis.len() + moved_selects.len();
        let tail: Vec<ValueId> = m.blocks[r.merge.0].instructions.split_off(phi_count);
        m.blocks[r.merge.0].instructions = new_merge_phis;
        m.blocks[r.merge.0].instructions.extend(moved_selects.iter().copied());
        m.blocks[r.merge.0].instructions.extend(tail);
        if moved_selects.contains(&m.blocks[r.merge.0].exec.0) {
            split_merge_for_exec_select(
                m,
                r.header,
                r.merge,
                selects_end,
                &mut planned_ifs,
                &mut if_topos,
                &mut planned_loops,
                &mut snapshots,
                None,
                blocks,
            );
        }
        if_topos.insert(
            r.header,
            IfTopology {
                orig_cond,
                after_yes: Some(ay),
                merge_selects,
                active_is_yes: true,
                two_sided: true,
                yes_blocks: yset,
                no_blocks: nset,
            },
        );
    }

    // Phase 1b-iii: handle 1-sided RendezvousIfs bottom-up (innermost first) after all 2-sided zero-phis exist.
    // Elide Select(take_yes, raw_phi, hdr_val) when strictly proven yes_val == hdr_val on all lanes when !take_yes;
    // otherwise sink single-Jump-exit Selects onto the exit block to avoid raw_phi and hdr_val pinning past merge.
    let mut def_block: Vec<Option<usize>> = vec![None; m.values.len()];
    for (bi, blk) in m.blocks.iter().enumerate() {
        for &id in &blk.instructions {
            def_block[id.index()] = Some(bi);
        }
    }
    let in_any_loop_cap: usize = snapshots.iter().map(|s| s.loop_set.len()).sum();
    let mut in_any_loop_1b: FxSet<BlockId> = FxSet::with_capacity_and_hasher(in_any_loop_cap, Default::default());
    for s in &snapshots {
        in_any_loop_1b.extend(s.loop_set.iter().copied());
    }
    let mut rl_merges: FxSet<BlockId> = FxSet::with_capacity_and_hasher(planned_loops.len(), Default::default());
    for rl in &planned_loops {
        rl_merges.insert(rl.merge);
    }
    let dom_1b = Dominance::forward(m);
    let dom_1b_blocks = m.blocks.len();
    let mut all_loop_headers_1b: FxSet<BlockId> = FxSet::default();
    collect_all_loop_headers(&m.regions, &mut all_loop_headers_1b);
    let mut proven_exec: FxMap<BlockId, ValueId> = FxMap::with_capacity_and_hasher(num_ifs, Default::default());
    {
        let mut arm_in_rv: FxSet<BlockId> = FxSet::with_capacity_and_hasher(num_ifs * 2, Default::default());
        let mut arm_proven_exec: FxMap<BlockId, ValueId> = FxMap::with_capacity_and_hasher(num_ifs * 2, Default::default());
        for r in &planned_ifs {
            if in_any_loop_1b.contains(&r.header) {
                for &b in r.yes_blocks.iter().chain(&r.no_blocks) {
                    arm_in_rv.insert(b);
                    arm_proven_exec.remove(&b);
                }
                continue;
            }
            let orig_cond = if let Some(topo) = if_topos.get(&r.header) {
                topo.orig_cond
            } else {
                let Terminator::If { condition, .. } = m.blocks[r.header.0].terminator else {
                    return Err(refuse(Phase::Wave, "rendezvous header must terminate with If"));
                };
                condition
            };
            let parent_in_rv = arm_in_rv.contains(&r.header);
            let parent_exec = arm_proven_exec.get(&r.header).copied();
            let yes_exec = any_mask_of(m, orig_cond).filter(|&em| {
                !parent_in_rv
                    || parent_exec.is_some_and(|pe| {
                        mask_sub_ext(
                            m,
                            em,
                            pe,
                            &in_any_loop_1b,
                            &rl_merges,
                            &def_block,
                            &dom_1b,
                            dom_1b_blocks,
                            &all_loop_headers_1b,
                        )
                    })
            });
            if !r.two_sided() && !r.yes_blocks.is_empty()
                && let Some(em) = yes_exec
            {
                proven_exec.insert(r.header, em);
            }
            for &yb in &r.yes_blocks {
                arm_in_rv.insert(yb);
                if let Some(em) = yes_exec {
                    arm_proven_exec.insert(yb, em);
                } else {
                    arm_proven_exec.remove(&yb);
                }
            }
            for &nb in &r.no_blocks {
                arm_in_rv.insert(nb);
                arm_proven_exec.remove(&nb);
            }
        }
    }
    for idx in (0..num_ifs).rev() {
        if planned_ifs[idx].two_sided() {
            continue;
        }
        let r = planned_ifs[idx].clone();
        let Terminator::If { condition: orig_cond, .. } = m.blocks[r.header.0].terminator else {
            return Err(refuse(Phase::Wave, "rendezvous header must terminate with If"));
        };
        let yset: FxSet<BlockId> = r.yes_blocks.iter().copied().collect();
        let nset: FxSet<BlockId> = r.no_blocks.iter().copied().collect();
        let active_is_yes = !r.yes_blocks.is_empty();
        let active_set = if active_is_yes { &yset } else { &nset };
        let exec_opt = proven_exec.get(&r.header).copied();
        let mut merge_selects = Vec::new();
        let phi_count = leading_phi_count(m, r.merge);
        let old_phis: Vec<ValueId> = m.blocks[r.merge.0].instructions[..phi_count].to_vec();
        let mut new_merge_phis = Vec::with_capacity(phi_count);
        let mut moved_selects = Vec::new();
        for v in old_phis {
            let ty = m.values[v.index()].ty;
            let offset = m.values[v.index()].offset;
            if ty == Ty::Effect {
                new_merge_phis.push(v);
                continue;
            }
            match m.values[v.index()].op.clone() {
                Op::Phi(mut arms) => {
                    let hdr_val = arms
                        .iter()
                        .find_map(|&(e, a)| (e.from == r.header).then_some(a))
                        .ok_or_else(|| refuse(Phase::Wave, "1-sided rendezvous merge phi missing header arm"))?;
                    let can_elide = ty.is_data()
                        && exec_opt.is_some_and(|exec_inner| {
                            arms.iter().filter(|&&(e, _)| e.from != r.header).all(|&(_, a)| {
                                val_preserves_hdr_outside_mask(
                                    m,
                                    a,
                                    hdr_val,
                                    exec_inner,
                                    active_set,
                                    &in_any_loop_1b,
                                    &rl_merges,
                                    &def_block,
                                    &dom_1b,
                                    dom_1b_blocks,
                                    &all_loop_headers_1b,
                                )
                            })
                        });
                    if can_elide {
                        new_merge_phis.push(v);
                        continue;
                    }
                    let non_hdr: Vec<usize> = arms
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &(e, _))| (e.from != r.header).then_some(i))
                        .collect();
                    let can_sink_single = non_hdr.len() == 1 && {
                        let (exit_edge, _) = arms[non_hdr[0]];
                        exit_edge.from != r.header
                            && active_set.contains(&exit_edge.from)
                            && matches!(m.blocks[exit_edge.from.0].terminator, Terminator::Jump(e) if e.to == r.merge)
                    };
                    if can_sink_single {
                        let arm_idx = non_hdr[0];
                        let (exit_edge, arm_val) = arms[arm_idx];
                        let sel_id = append_val(
                            m,
                            exit_edge.from,
                            offset,
                            ty,
                            Op::Select { condition: placeholder_bool, yes: arm_val, no: hdr_val },
                        );
                        def_block.push(Some(exit_edge.from.0));
                        arms[arm_idx].1 = sel_id;
                        m.values[v.index()].op = Op::Phi(arms);
                        new_merge_phis.push(v);
                        merge_selects.push(sel_id);
                    } else {
                        let raw_phi = ValueId(m.values.len() as u32);
                        m.values.push(Value { offset, ty, op: Op::Phi(arms), guard: None });
                        def_block.push(Some(r.merge.0));
                        new_merge_phis.push(raw_phi);
                        m.values[v.index()].op = Op::Select {
                            condition: placeholder_bool,
                            yes: raw_phi,
                            no: hdr_val,
                        };
                        moved_selects.push(v);
                        merge_selects.push(v);
                    }
                }
                Op::DescriptorPhi(arms) => {
                    let hdr_arm = arms
                        .iter()
                        .find_map(|(e, a)| (e.from == r.header).then(|| a.clone()))
                        .ok_or_else(|| refuse(Phase::Wave, "1-sided rendezvous descriptor phi missing header arm"))?;
                    if let DescriptorArm::Bound(hdr_val) = hdr_arm {
                        let can_elide = exec_opt.is_some_and(|exec_inner| {
                            arms.iter().filter(|(e, _)| e.from != r.header).all(|(_, arm)| match arm {
                                DescriptorArm::Bound(a) => desc_preserves_hdr_outside_mask(
                                    m,
                                    *a,
                                    hdr_val,
                                    exec_inner,
                                    active_set,
                                    &in_any_loop_1b,
                                    &rl_merges,
                                    &def_block,
                                    &dom_1b,
                                    dom_1b_blocks,
                                    &all_loop_headers_1b,
                                    8,
                                ),
                                DescriptorArm::Dead(_) | DescriptorArm::Pending(_) => false,
                            })
                        });
                        if can_elide {
                            new_merge_phis.push(v);
                            continue;
                        }
                        let raw_phi = ValueId(m.values.len() as u32);
                        m.values.push(Value { offset, ty, op: Op::DescriptorPhi(arms), guard: None });
                        def_block.push(Some(r.merge.0));
                        new_merge_phis.push(raw_phi);
                        m.values[v.index()].op = Op::Select {
                            condition: placeholder_bool,
                            yes: raw_phi,
                            no: hdr_val,
                        };
                        moved_selects.push(v);
                        merge_selects.push(v);
                    } else {
                        new_merge_phis.push(v);
                    }
                }
                _ => new_merge_phis.push(v),
            }
        }
        let selects_end = new_merge_phis.len() + moved_selects.len();
        let tail: Vec<ValueId> = m.blocks[r.merge.0].instructions.split_off(phi_count);
        m.blocks[r.merge.0].instructions = new_merge_phis;
        m.blocks[r.merge.0].instructions.extend(moved_selects.iter().copied());
        m.blocks[r.merge.0].instructions.extend(tail);
        if moved_selects.contains(&m.blocks[r.merge.0].exec.0) {
            split_merge_for_exec_select(
                m,
                r.header,
                r.merge,
                selects_end,
                &mut planned_ifs,
                &mut if_topos,
                &mut planned_loops,
                &mut snapshots,
                Some(&mut def_block),
                blocks,
            );
        }
        if_topos.insert(
            r.header,
            IfTopology {
                orig_cond,
                after_yes: None,
                merge_selects,
                active_is_yes,
                two_sided: false,
                yes_blocks: yset,
                no_blocks: nset,
            },
        );
    }
    Ok(Some(RendezvousPhase1 {
        consts,
        planned_ifs,
        planned_loops,
        snapshots,
        if_topos,
    }))
}

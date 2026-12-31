use crate::v2::cfg::{BlockId, Dominance, EdgeId, Terminator};
use crate::v2::contracts::{Phase, V2Error, WaveModel, refuse};
use crate::v2::ir::{
    Args, DeadArm, DescriptorArm, ExecMask, FxMap, FxSet, IoOp, MaskOp, Module, Op, Ty, Value,
    ValueId,
};
use crate::v2::schedule::pure_read;
use crate::v2::wave::exchange::{ExchangePlan, RendezvousIf};
use super::{LoweredRendezvousIf, LoweredRendezvousLoop};
use super::exchange_sites::{
    LoweringConsts, append_val, block_offset, bool_and, bool_and_after_phis, bool_and_end,
    bool_not_end, leading_phi_count,
};
use super::region_edits::{
    IfTopology, LoweredRendezvousOutput, MergePhiCapture, barrier_free_exit_path,
    collect_non_rendezvous_loops,
};
use super::rendezvous_if::RendezvousPhase1;
use super::votes::{
    emit_vote_any_wg, emit_vote_any_wg_fused, fusable_mask_any_store,
    is_exclusive_mask_any_store, rebuild_effect_chain,
};

pub(super) fn lower_rendezvous_phase2(
    m: &mut Module,
    ex: &ExchangePlan,
    one_barrier: bool,
    p1: RendezvousPhase1,
) -> Result<LoweredRendezvousOutput, V2Error> {
    let RendezvousPhase1 {
        mut consts,
        planned_ifs,
        planned_loops,
        snapshots,
        if_topos,
    } = p1;

    // Phase 2: dominator-preorder SSA active predicates, loop captures, and VoteAnyWg lowering.
    let dom = Dominance::forward(m);
    let df = dom.frontiers(m);
    let n_blocks = m.blocks.len();
    let mut incoming: Vec<Vec<EdgeId>> = vec![Vec::new(); n_blocks];
    for (bi, b) in m.blocks.iter().enumerate() {
        for (successor, e) in b.terminator.edges().enumerate() {
            incoming[e.to.0].push(EdgeId { from: BlockId(bi), successor });
        }
    }
    let mut dom_children: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
    for bi in 0..n_blocks {
        if let Some(d) = dom.idom(bi) {
            dom_children[d].push(bi);
        }
    }
    let mut in_any_loop = vec![false; n_blocks];
    for s in &snapshots {
        for &b in &s.loop_set {
            in_any_loop[b.0] = true;
        }
    }
    let mut arm_active: Vec<Option<ValueId>> = vec![None; n_blocks];
    let mut block_active: FxMap<BlockId, ValueId> = FxMap::with_capacity_and_hasher(n_blocks, Default::default());
    let mut lowered_ifs_by_header: FxMap<BlockId, LoweredRendezvousIf> =
        FxMap::with_capacity_and_hasher(planned_ifs.len(), Default::default());
    let can_fuse_mask_any = !ex.geometry.has_partial_last_wave();
    let per_wave_vote = can_fuse_mask_any
        && ex.geometry.guest_waves() <= 4
        && planned_ifs
            .iter()
            .any(|r| fusable_mask_any_store(m, r.header, if_topos[&r.header].orig_cond).is_some());

    let patch_if_vote = |m: &mut Module,
                         r: &RendezvousIf,
                         topo: &IfTopology,
                         outer_act: Option<ValueId>,
                         consts: &mut LoweringConsts|
     -> (ValueId, ValueId) {
        let offset = block_offset(m, r.header);
        let c = topo.orig_cond;
        let need_no = topo.two_sided || !topo.active_is_yes;
        let fused = if can_fuse_mask_any && (!need_no || per_wave_vote) {
            fusable_mask_any_store(m, r.header, c)
        } else {
            None
        };
        let (take_yes, take_no, wg_yes, wg_no_opt) = if let Some((store_id, bar_id, mask)) = fused {
            let elide = (per_wave_vote
                && is_exclusive_mask_any_store(m, r.header, store_id, bar_id, c, &if_topos))
            .then_some((bar_id, c));
            if elide.is_some() {
                let (wg_yes, wg_no_opt, elided_yes) = emit_vote_any_wg_fused(
                    m,
                    r.header,
                    offset,
                    store_id,
                    mask,
                    outer_act,
                    need_no,
                    one_barrier,
                    per_wave_vote,
                    elide,
                    consts,
                );
                let take_yes = elided_yes.expect("elided take_yes");
                let take_no = if !need_no {
                    consts.bits(m, Ty::BOOL, 0)
                } else {
                    let not_y = bool_not_end(m, r.header, offset, take_yes);
                    match outer_act {
                        None => not_y,
                        Some(act) => bool_and_end(m, r.header, offset, act, not_y),
                    }
                };
                (take_yes, take_no, wg_yes, wg_no_opt)
            } else {
                let take_yes = match outer_act {
                    None => c,
                    Some(act) => bool_and_end(m, r.header, offset, act, c),
                };
                let take_no = if !need_no {
                    consts.bits(m, Ty::BOOL, 0)
                } else {
                    let not_c = bool_not_end(m, r.header, offset, c);
                    match outer_act {
                        None => not_c,
                        Some(act) => bool_and_end(m, r.header, offset, act, not_c),
                    }
                };
                let (wg_yes, wg_no_opt, _) = emit_vote_any_wg_fused(
                    m,
                    r.header,
                    offset,
                    store_id,
                    mask,
                    outer_act,
                    need_no,
                    one_barrier,
                    per_wave_vote,
                    None,
                    consts,
                );
                (take_yes, take_no, wg_yes, wg_no_opt)
            }
        } else {
            let take_yes = match outer_act {
                None => c,
                Some(act) => bool_and_end(m, r.header, offset, act, c),
            };
            let take_no = if !need_no {
                consts.bits(m, Ty::BOOL, 0)
            } else {
                let not_c = bool_not_end(m, r.header, offset, c);
                match outer_act {
                    None => not_c,
                    Some(act) => bool_and_end(m, r.header, offset, act, not_c),
                }
            };
            let (wg_yes, wg_no_opt) = emit_vote_any_wg(
                m,
                r.header,
                offset,
                take_yes,
                take_no,
                need_no,
                one_barrier,
                per_wave_vote,
                consts,
            );
            (take_yes, take_no, wg_yes, wg_no_opt)
        };
        let hdr_cond = if topo.two_sided || topo.active_is_yes {
            wg_yes
        } else {
            bool_not_end(m, r.header, offset, wg_no_opt.expect("wg_no"))
        };
        if let Terminator::If { condition, .. } = &mut m.blocks[r.header.0].terminator {
            *condition = hdr_cond;
        }
        if let Some(ay) = topo.after_yes
            && let Terminator::If { condition, .. } = &mut m.blocks[ay.0].terminator
        {
            *condition = wg_no_opt.expect("wg_no");
        }
        let sel_cond = if topo.two_sided || topo.active_is_yes { take_yes } else { take_no };
        for &sel_v in &topo.merge_selects {
            if let Op::Select { condition, .. } = &mut m.values[sel_v.index()].op {
                *condition = sel_cond;
            }
        }
        (take_yes, take_no)
    };

    // Phase 2a: outer RendezvousIfs (outside every RendezvousLoop), in preorder.
    for r in &planned_ifs {
        if in_any_loop[r.header.0] {
            continue;
        }
        let topo = &if_topos[&r.header];
        let outer_act = arm_active[r.header.0];
        let (take_yes, take_no) = patch_if_vote(m, r, topo, outer_act, &mut consts);
        for &yb in &topo.yes_blocks {
            arm_active[yb.0] = Some(take_yes);
            block_active.insert(yb, take_yes);
        }
        for &nb in &topo.no_blocks {
            arm_active[nb.0] = Some(take_no);
            block_active.insert(nb, take_no);
        }
        lowered_ifs_by_header.insert(
            r.header,
            LoweredRendezvousIf {
                header: r.header,
                yes_entry: r.yes_entry,
                no_entry: r.no_entry,
                merge: r.merge,
                after_yes: topo.after_yes,
                yes_blocks: r.yes_blocks.clone(),
                no_blocks: r.no_blocks.clone(),
                take_yes,
                take_no,
                one_barrier,
                per_wave_vote,
            },
        );
    }

    // Phase 2b: RendezvousLoops (with SSA loop_active, exit/escape capture threading, and inner RendezvousIfs).
    let inner_ifs_by_header: Vec<Option<&RendezvousIf>> = if planned_loops.is_empty() {
        Vec::new()
    } else {
        let mut tbl = vec![None; n_blocks];
        for r in &planned_ifs {
            if in_any_loop[r.header.0] {
                tbl[r.header.0] = Some(r);
            }
        }
        tbl
    };
    let mut loop_idx: Vec<u32> = if planned_loops.is_empty() {
        Vec::new()
    } else {
        vec![u32::MAX; n_blocks]
    };
    let mut lowered_loops = Vec::with_capacity(planned_loops.len());
    for (rl, snap) in planned_loops.iter().zip(snapshots.iter()) {
        let outer_act = arm_active[rl.header.0].unwrap_or_else(|| consts.bits(m, Ty::BOOL, 1));
        let false_c = consts.bits(m, Ty::BOOL, 0);
        let mut break_set: FxSet<BlockId> = FxSet::with_capacity_and_hasher(rl.breaks.len(), Default::default());
        for &(b, _) in &rl.breaks {
            break_set.insert(b);
        }

        enum LatchVar<'a> {
            Active,
            MergeVal { ty: Ty, by_break: &'a FxMap<BlockId, ValueId> },
            MergeDesc { ty: Ty, by_break: &'a FxMap<BlockId, DescriptorArm> },
            EscapeVal { val: ValueId, ty: Ty },
            EscapeDesc { val: ValueId, ty: Ty },
        }
        let mut vars: Vec<LatchVar<'_>> = Vec::with_capacity(1 + snap.merge_phis.len() + snap.escaped.len());
        vars.push(LatchVar::Active);
        for mp in &snap.merge_phis {
            match mp {
                MergePhiCapture::Value { ty, by_break, .. } => vars.push(LatchVar::MergeVal { ty: *ty, by_break }),
                MergePhiCapture::Desc { ty, by_break, .. } => vars.push(LatchVar::MergeDesc { ty: *ty, by_break }),
            }
        }
        for &(val, ty) in &snap.escaped {
            if matches!(ty, Ty::Desc(_)) {
                vars.push(LatchVar::EscapeDesc { val, ty });
            } else {
                vars.push(LatchVar::EscapeVal { val, ty });
            }
        }

        let mut n_loop = 0usize;
        for &b in &snap.loop_set {
            loop_idx[b.0] = n_loop as u32;
            n_loop += 1;
        }
        let n_vars = vars.len();
        let mut phi_blocks: FxSet<BlockId> = FxSet::with_capacity_and_hasher(n_loop, Default::default());
        phi_blocks.insert(rl.header);
        let mut work: Vec<usize> = break_set.iter().map(|b| b.0).collect();
        while let Some(b) = work.pop() {
            for &f in &df[b] {
                let fb = BlockId(f);
                if snap.loop_set.contains(&fb) && phi_blocks.insert(fb) {
                    work.push(f);
                }
            }
        }
        let mut sorted_phi_blocks: Vec<BlockId> = phi_blocks.iter().copied().collect();
        sorted_phi_blocks.sort_unstable_by_key(|b| b.0);
        let mut var_phi = vec![ValueId(u32::MAX); n_loop * n_vars];
        let mut phis = Vec::with_capacity(n_vars);
        for &pb in &sorted_phi_blocks {
            let offset = block_offset(m, pb);
            let base = loop_idx[pb.0] as usize * n_vars;
            phis.clear();
            for (k, var) in vars.iter().enumerate() {
                let (ty, op) = match *var {
                    LatchVar::Active => (Ty::BOOL, Op::Phi(Vec::new())),
                    LatchVar::MergeVal { ty, .. } | LatchVar::EscapeVal { ty, .. } => (ty, Op::Phi(Vec::new())),
                    LatchVar::MergeDesc { ty, .. } | LatchVar::EscapeDesc { ty, .. } => {
                        (ty, Op::DescriptorPhi(Vec::new()))
                    }
                };
                let id = ValueId(m.values.len() as u32);
                m.values.push(Value { offset, ty, op, guard: None });
                phis.push(id);
                var_phi[base + k] = id;
            }
            let pos = leading_phi_count(m, pb);
            m.blocks[pb.0].instructions.splice(pos..pos, phis.iter().copied());
        }

        let mut var_in = vec![ValueId(u32::MAX); n_loop * n_vars];
        let mut var_out = vec![ValueId(u32::MAX); n_loop * n_vars];
        let mut inner_arm_active: FxMap<BlockId, ValueId> = FxMap::with_capacity_and_hasher(n_loop, Default::default());
        let mut preorder = Vec::with_capacity(n_loop);
        let mut stack = vec![rl.header.0];
        while let Some(u) = stack.pop() {
            let ub = BlockId(u);
            if !snap.loop_set.contains(&ub) {
                continue;
            }
            preorder.push(ub);
            for &c in dom_children[u].iter().rev() {
                if snap.loop_set.contains(&BlockId(c)) {
                    stack.push(c);
                }
            }
        }
        for b in preorder {
            let offset = block_offset(m, b);
            let b_base = loop_idx[b.0] as usize * n_vars;
            if var_phi[b_base].0 != u32::MAX {
                var_in[b_base..b_base + n_vars].copy_from_slice(&var_phi[b_base..b_base + n_vars]);
            } else {
                let idom_b = BlockId(
                    dom.idom(b.0)
                        .ok_or_else(|| refuse(Phase::Wave, "loop block without immediate dominator"))?,
                );
                let idom_base = loop_idx[idom_b.0] as usize * n_vars;
                var_in[b_base..b_base + n_vars].copy_from_slice(&var_out[idom_base..idom_base + n_vars]);
            }
            let la = var_in[b_base];
            let eff = match inner_arm_active.get(&b).copied() {
                Some(ia) => bool_and_after_phis(m, b, offset, la, ia),
                None => la,
            };
            block_active.insert(b, eff);

            if let Some(inner_r) = inner_ifs_by_header[b.0] {
                let topo = &if_topos[&b];
                let (take_yes, take_no) = patch_if_vote(m, inner_r, topo, Some(eff), &mut consts);
                for &yb in &topo.yes_blocks {
                    inner_arm_active.insert(yb, take_yes);
                }
                for &nb in &topo.no_blocks {
                    inner_arm_active.insert(nb, take_no);
                }
                lowered_ifs_by_header.insert(
                    inner_r.header,
                    LoweredRendezvousIf {
                        header: inner_r.header,
                        yes_entry: inner_r.yes_entry,
                        no_entry: inner_r.no_entry,
                        merge: inner_r.merge,
                        after_yes: topo.after_yes,
                        yes_blocks: inner_r.yes_blocks.clone(),
                        no_blocks: inner_r.no_blocks.clone(),
                        take_yes,
                        take_no,
                        one_barrier,
                        per_wave_vote,
                    },
                );
            }

            if break_set.contains(&b) {
                for (k, var) in vars.iter().enumerate() {
                    let prev = var_in[b_base + k];
                    let next = match var {
                        LatchVar::Active => {
                            let stay = bool_not_end(m, b, offset, eff);
                            bool_and_end(m, b, offset, prev, stay)
                        }
                        LatchVar::MergeVal { ty, by_break } => {
                            let cap_v = *by_break
                                .get(&b)
                                .ok_or_else(|| refuse(Phase::Wave, "rendezvous loop merge phi missing break arm"))?;
                            append_val(
                                m,
                                b,
                                offset,
                                *ty,
                                Op::Select { condition: eff, yes: cap_v, no: prev },
                            )
                        }
                        LatchVar::MergeDesc { ty, by_break } => match by_break.get(&b) {
                            Some(DescriptorArm::Bound(cap_v)) => append_val(
                                m,
                                b,
                                offset,
                                *ty,
                                Op::Select { condition: eff, yes: *cap_v, no: prev },
                            ),
                            Some(DescriptorArm::Dead(_)) => prev,
                            _ => return Err(refuse(Phase::Wave, "rendezvous loop descriptor phi missing break arm")),
                        },
                        LatchVar::EscapeVal { val, ty } | LatchVar::EscapeDesc { val, ty } => append_val(
                            m,
                            b,
                            offset,
                            *ty,
                            Op::Select { condition: eff, yes: *val, no: prev },
                        ),
                    };
                    var_out[b_base + k] = next;
                }
            } else {
                var_out[b_base..b_base + n_vars].copy_from_slice(&var_in[b_base..b_base + n_vars]);
            }

            if b == rl.continuing {
                let act_cont = var_out[b_base];
                let (wg_continue, _) = emit_vote_any_wg(m, b, offset, act_cont, false_c, false, one_barrier, per_wave_vote, &mut consts);
                if let Terminator::If { condition, .. } = &mut m.blocks[rl.continuing.0].terminator {
                    *condition = wg_continue;
                }
            }
        }

        for &pb in &sorted_phi_blocks {
            let pb_base = loop_idx[pb.0] as usize * n_vars;
            for (k, var) in vars.iter().enumerate() {
                let pid = var_phi[pb_base + k];
                match *var {
                    LatchVar::Active => {
                        let arms: Vec<(EdgeId, ValueId)> = incoming[pb.0]
                            .iter()
                            .map(|&e| {
                                let v = if pb == rl.header && e.from != rl.continuing {
                                    outer_act
                                } else {
                                    var_out[loop_idx[e.from.0] as usize * n_vars + k]
                                };
                                (e, v)
                            })
                            .collect();
                        m.values[pid.index()].op = Op::Phi(arms);
                    }
                    LatchVar::MergeVal { ty, .. } | LatchVar::EscapeVal { ty, .. } => {
                        let zero = consts.bits(m, ty, 0);
                        let arms: Vec<(EdgeId, ValueId)> = incoming[pb.0]
                            .iter()
                            .map(|&e| {
                                let v = if pb == rl.header && e.from != rl.continuing {
                                    zero
                                } else {
                                    var_out[loop_idx[e.from.0] as usize * n_vars + k]
                                };
                                (e, v)
                            })
                            .collect();
                        m.values[pid.index()].op = Op::Phi(arms);
                    }
                    LatchVar::MergeDesc { .. } | LatchVar::EscapeDesc { .. } => {
                        let dead = DescriptorArm::Dead(DeadArm::new(WaveModel::SplitExchange));
                        let arms: Vec<(EdgeId, DescriptorArm)> = incoming[pb.0]
                            .iter()
                            .map(|&e| {
                                let arm = if pb == rl.header && e.from != rl.continuing {
                                    dead.clone()
                                } else {
                                    DescriptorArm::Bound(var_out[loop_idx[e.from.0] as usize * n_vars + k])
                                };
                                (e, arm)
                            })
                            .collect();
                        m.values[pid.index()].op = Op::DescriptorPhi(arms);
                    }
                }
            }
        }

        let cont_edge = EdgeId { from: rl.continuing, successor: 1 };
        let cont_base = loop_idx[rl.continuing.0] as usize * n_vars;
        for (i, mp) in snap.merge_phis.iter().enumerate() {
            let k = 1 + i;
            let latched = var_out[cont_base + k];
            match mp {
                MergePhiCapture::Value { phi_id, .. } => {
                    m.values[phi_id.index()].op = Op::Phi(vec![(cont_edge, latched)]);
                }
                MergePhiCapture::Desc { phi_id, .. } => {
                    m.values[phi_id.index()].op =
                        Op::DescriptorPhi(vec![(cont_edge, DescriptorArm::Bound(latched))]);
                }
            }
        }

        let escape_base = 1 + snap.merge_phis.len();
        if !snap.escaped.is_empty() {
            let mut escape_map: FxMap<ValueId, ValueId> =
                FxMap::with_capacity_and_hasher(snap.escaped.len(), Default::default());
            for (i, &(orig_v, _)) in snap.escaped.iter().enumerate() {
                escape_map.insert(orig_v, var_out[cont_base + escape_base + i]);
            }
            for bi in 0..m.blocks.len() {
                let ub = BlockId(bi);
                if snap.loop_set.contains(&ub) {
                    continue;
                }
                if let Some(&new_id) = escape_map.get(&m.blocks[bi].exec.0) {
                    m.blocks[bi].exec.0 = new_id;
                }
                match &mut m.blocks[bi].terminator {
                    Terminator::If { condition, .. } => {
                        if let Some(&new_id) = escape_map.get(condition) {
                            *condition = new_id;
                        }
                    }
                    Terminator::Switch { selector, .. } => {
                        if let Some(&new_id) = escape_map.get(selector) {
                            *selector = new_id;
                        }
                    }
                    _ => {}
                }
                for e in m.blocks[bi].terminator.edges_mut() {
                    if let Some(&new_id) = escape_map.get(&e.exec.0) {
                        e.exec.0 = new_id;
                    }
                }
                for idx in 0..m.blocks[bi].instructions.len() {
                    let u = m.blocks[bi].instructions[idx];
                    if ub == rl.merge && matches!(m.values[u.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)) {
                        continue;
                    }
                    m.for_each_value_use_mut(u, |_, id| {
                        if let Some(&new_id) = escape_map.get(id) {
                            *id = new_id;
                        }
                    });
                }
            }
        }

        let hdr_base = loop_idx[rl.header.0] as usize * n_vars;
        lowered_loops.push(LoweredRendezvousLoop {
            header: rl.header,
            continuing: rl.continuing,
            merge: rl.merge,
            blocks: rl.blocks.clone(),
            breaks: rl.breaks.clone(),
            merge_overrides: rl.merge_overrides.clone(),
            active_header: var_in[hdr_base],
            active_continuing: var_out[cont_base],
            one_barrier,
            per_wave_vote,
        });
        for &b in &snap.loop_set {
            loop_idx[b.0] = u32::MAX;
        }
    }

    // Steer barrier-free loops inside rendezvous regions so visitor waves exit immediately.
    let mut rv_loop_headers: FxSet<BlockId> =
        FxSet::with_capacity_and_hasher(planned_loops.len(), Default::default());
    for rl in &planned_loops {
        rv_loop_headers.insert(rl.header);
    }
    let mut visitor_steers: Vec<(BlockId, bool)> = Vec::new();
    {
        let mut inner_loops = Vec::new();
        collect_non_rendezvous_loops(&m.regions, &rv_loop_headers, &mut inner_loops);
        for (header, body, merge) in inner_loops {
            if block_active.contains_key(&header)
                && let Some(steer) = barrier_free_exit_path(m, body, merge)
            {
                visitor_steers.extend(steer);
            }
        }
    }
    visitor_steers.sort_unstable_by_key(|&(b, _)| b.0);
    visitor_steers.dedup();
    for (sb, leave_yes) in visitor_steers {
        if let Some(&act) = block_active.get(&sb)
            && let Terminator::If { condition: c, .. } = m.blocks[sb.0].terminator
        {
            let offset = block_offset(m, sb);
            let exit_val = consts.bits(m, Ty::BOOL, u64::from(leave_yes));
            let steered = append_val(
                m,
                sb,
                offset,
                Ty::BOOL,
                Op::Select { condition: act, yes: c, no: exit_val },
            );
            if let Terminator::If { condition, .. } = &mut m.blocks[sb.0].terminator {
                *condition = steered;
            }
        }
    }

    // Gate every side-effecting Op::Mem and non-barrier Op::Io (including GsAllocReq) in rendezvous blocks.
    let mut active_blocks_sorted: Vec<(BlockId, ValueId)> = block_active.iter().map(|(&b, &a)| (b, a)).collect();
    active_blocks_sorted.sort_unstable_by_key(|&(b, _)| b.0);
    for (b, act) in active_blocks_sorted {
        let mut io_ballot: Option<ValueId> = None;
        let old = std::mem::take(&mut m.blocks[b.0].instructions);
        let mut next = Vec::with_capacity(old.len());
        for id in old {
            let is_mem = matches!(m.values[id.index()].op, Op::Mem(_)) && !pure_read(&m.values[id.index()].op);
            let is_gs_alloc = matches!(&m.values[id.index()].op, Op::Io(io) if matches!(io.op, IoOp::GsAllocReq { .. }));
            let is_gated_io = matches!(
                &m.values[id.index()].op,
                Op::Io(io) if !matches!(io.op, IoOp::Barrier { .. } | IoOp::GsAllocReq { .. })
            );
            if is_mem || is_gs_alloc {
                let offset = m.values[id.index()].offset;
                let existing = match &m.values[id.index()].op {
                    Op::Mem(a) => a.guard,
                    Op::Io(io) => io.guard,
                    _ => None,
                };
                let new_guard = match existing {
                    None => act,
                    Some(old_g) => {
                        let g = ValueId(m.values.len() as u32);
                        m.values.push(Value { offset, ty: Ty::BOOL, op: bool_and(act, old_g), guard: None });
                        next.push(g);
                        g
                    }
                };
                match &mut m.values[id.index()].op {
                    Op::Mem(a) => a.guard = Some(new_guard),
                    Op::Io(io) => io.guard = Some(new_guard),
                    _ => {}
                }
            } else if is_gated_io {
                let offset = m.values[id.index()].offset;
                let mask_id = match io_ballot {
                    Some(id) => id,
                    None => {
                        let bm = ValueId(m.values.len() as u32);
                        m.values.push(Value {
                            offset,
                            ty: Ty::Mask,
                            op: Op::Mask(MaskOp::Ballot, Args::new(&[act])),
                            guard: None,
                        });
                        next.push(bm);
                        io_ballot = Some(bm);
                        bm
                    }
                };
                let new_vguard = match m.values[id.index()].guard {
                    None => ExecMask(mask_id),
                    Some(old_g) => {
                        let combined = ValueId(m.values.len() as u32);
                        m.values.push(Value {
                            offset,
                            ty: Ty::Mask,
                            op: Op::Mask(MaskOp::And, Args::new(&[old_g.0, mask_id])),
                            guard: None,
                        });
                        next.push(combined);
                        ExecMask(combined)
                    }
                };
                m.values[id.index()].guard = Some(new_vguard);
            }
            next.push(id);
        }
        m.blocks[b.0].instructions = next;
    }

    // Phase 3: repair all Ty::Effect chains and phis across the lowered CFG.
    rebuild_effect_chain(m)?;

    let mut lowered_rendezvous = Vec::with_capacity(planned_ifs.len());
    for r in &planned_ifs {
        if let Some(lr) = lowered_ifs_by_header.remove(&r.header) {
            lowered_rendezvous.push(lr);
        }
    }
    Ok(LoweredRendezvousOutput {
        lowered_rendezvous,
        lowered_rendezvous_loops: lowered_loops,
    })
}

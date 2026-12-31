use crate::v2::ir::DescriptorArm;
use super::*;
use super::mask_eq::{for_each_cfg_use, phi_inputs};

fn peel_bitcasts(m: &Module, mut v: ValueId) -> ValueId {
    for _ in 0..4 {
        let Some(val) = m.values.get(v.index()).filter(|val| val.guard.is_none()) else {
            break;
        };
        let Op::Bitcast(inner) = val.op else {
            break;
        };
        v = inner;
    }
    v
}

fn preserves_hdr_phi(
    m: &Module,
    v: ValueId,
    inv_hdr_phis: &[ValueId],
    mask_m: ValueId,
    loop_blocks: &FxSet<usize>,
) -> bool {
    let mut cur = peel_bitcasts(m, v);
    for _ in 0..=4 {
        if inv_hdr_phis.iter().any(|&p| val_eq_outside_mask(m, cur, p, mask_m, loop_blocks)) {
            return true;
        }
        let Some(val) = m.values.get(cur.index()).filter(|val| val.guard.is_none()) else {
            break;
        };
        let Op::Extract { value: inner, .. } = val.op else {
            break;
        };
        cur = peel_bitcasts(m, inner);
    }
    false
}

fn resolves_pre_branch(
    m: &Module,
    def_block: &[usize],
    post_branch_blocks: &FxSet<usize>,
    v: ValueId,
    path: &[usize],
    depth: u8,
) -> bool {
    let resolved = resolve_along_path(m, def_block, v, path);
    if def_block.get(resolved.index()).is_some_and(|&b| b != usize::MAX && !post_branch_blocks.contains(&b)) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let Some(val) = m.values.get(resolved.index()).filter(|v| v.guard.is_none()) else {
        return false;
    };
    match val.op {
        Op::Bitcast(x) | Op::Extract { value: x, .. } => {
            resolves_pre_branch(m, def_block, post_branch_blocks, x, path, depth - 1)
        }
        _ => false,
    }
}

fn loop_invariant_in_loop(
    m: &Module,
    def_block: &[usize],
    loop_blocks: &FxSet<usize>,
    v: ValueId,
    depth: u8,
) -> bool {
    let Some(val) = m.values.get(v.index()) else {
        return false;
    };
    if val.guard.is_some() {
        return false;
    }
    if def_block.get(v.index()).is_some_and(|&b| b != usize::MAX && !loop_blocks.contains(&b)) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    match &val.op {
        Op::Bits(_)
        | Op::Sys(SysValue::WorkgroupId(_) | SysValue::GroupInfo | SysValue::WaveInGroup)
        | Op::Input(Input::UserSgpr(_)) => true,
        Op::Descriptor(_)
        | Op::Bitcast(_)
        | Op::Extract { .. }
        | Op::Compose(_)
        | Op::Int(..)
        | Op::Select { .. } => {
            let mut ok = true;
            val.op.for_each_operand(|o| {
                if ok && !loop_invariant_in_loop(m, def_block, loop_blocks, o, depth - 1) {
                    ok = false;
                }
            });
            ok
        }
        _ => false,
    }
}

fn exit_phis_agree(
    m: &Module,
    merge: BlockId,
    mask_m: ValueId,
    paths: &[&[usize]],
    def_block: &[usize],
    loop_blocks: &FxSet<usize>,
    observed: &[bool],
) -> bool {
    m.blocks[merge.0].instructions.iter().all(|&v| {
        let val = &m.values[v.index()];
        if val.ty == Ty::Effect || !observed[v.index()] || !matches!(val.op, Op::Phi(_) | Op::DescriptorPhi(_)) {
            return true;
        }
        let mut inputs: FxMap<usize, Vec<Option<ValueId>>> = FxMap::default();
        for (edge, input) in phi_inputs(&val.op) {
            inputs.entry(edge.from.0).or_default().push(input);
        }
        let mut reference = None;
        paths.iter().all(|path| {
            let Some((&pred, _)) = path.split_last() else { return false };
            let Some(arms) = inputs.get(&pred) else { return false };
            arms.iter().all(|&arm| {
                let Some(input) = arm else { return false };
                let input = resolve_along_path(m, def_block, input, path);
                let first = *reference.get_or_insert(input);
                val_eq_outside_mask(m, input, first, mask_m, loop_blocks)
                    || val_eq_outside_mask(m, first, input, mask_m, loop_blocks)
            })
        })
    })
}

/// Candidate pure `EXEC`-skip `Mask(Any)` branches whose taken region is barrier/GsAllocReq/cross-half-free and predicated by `EXEC ⊆ E`.
pub(super) fn pure_exec_skip_candidates(m: &Module, mode: Mode, exchanged: &[bool], observed: &[bool]) -> Vec<(ValueId, FxSet<usize>)> {
    use crate::v2::cfg::StructuredNode;
    if !(mode == Mode::Halves && compute(m.stage) && m.guest == Width::W64) {
        return Vec::new();
    }
    let whole_group = m
        .workgroup_size
        .and_then(|d| d.into_iter().try_fold(1u32, u32::checked_mul))
        .is_some_and(|n| n > 0 && n % u32::from(m.guest.lanes()) == 0);
    let mut uses = vec![0u32; m.values.len()];
    let mut users: Vec<Vec<ValueId>> = vec![Vec::new(); m.values.len()];
    let mut cfg_users = vec![Vec::new(); m.values.len()];
    let mut term_used = vec![false; m.values.len()];
    let mut def_block = vec![usize::MAX; m.values.len()];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); m.blocks.len()];
    for (bi, b) in m.blocks.iter().enumerate() {
        for &v in &b.instructions {
            def_block[v.index()] = bi;
        }
        for e in b.terminator.edges() {
            preds[e.to.0].push(bi);
        }
    }
    for (i, v) in m.values.iter().enumerate() {
        let uid = ValueId(i as u32);
        v.op.for_each_operand(|o| {
            if let Some(slot) = uses.get_mut(o.index()) {
                *slot = slot.saturating_add(1);
                users[o.index()].push(uid);
            }
        });
        if let Some(g) = v.guard
            && let Some(slot) = uses.get_mut(g.0.index())
        {
            *slot = slot.saturating_add(1);
            users[g.0.index()].push(uid);
        }
    }
    for (bi, b) in m.blocks.iter().enumerate() {
        for_each_cfg_use(b, |v| {
            uses[v.index()] = uses[v.index()].saturating_add(1);
            term_used[v.index()] = true;
            cfg_users[v.index()].push(bi);
        });
    }
    let cfg_live = crate::v2::certify::live_values(
        m.values.len(),
        term_used.iter().enumerate().filter_map(|(i, &used)| used.then_some(ValueId(i as u32))),
        |v, out| crate::v2::certify::operands_and_guard(m, v, out),
    );
    let observed: Vec<_> = observed.iter().zip(cfg_live).map(|(&data, cfg)| data || cfg).collect();
    let mut out = Vec::new();
    let mut pure_set = FxSet::default();
    #[allow(clippy::too_many_arguments)]
    fn visit(
        m: &Module,
        nodes: &[StructuredNode],
        whole_group: bool,
        exchanged: &[bool],
        observed: &[bool],
        uses: &[u32],
        users: &[Vec<ValueId>],
        cfg_users: &[Vec<usize>],
        term_used: &[bool],
        def_block: &[usize],
        preds: &[Vec<usize>],
        pure_set: &mut FxSet<ValueId>,
        out: &mut Vec<(ValueId, FxSet<usize>)>,
    ) {
        for node in nodes {
            match node {
                StructuredNode::If { header, yes, no, merge } => {
                    visit(m, yes, whole_group, exchanged, observed, uses, users, cfg_users, term_used, def_block, preds, pure_set, out);
                    visit(m, no, whole_group, exchanged, observed, uses, users, cfg_users, term_used, def_block, preds, pure_set, out);
                    let Terminator::If { condition, yes: ye, no: ne } = m.blocks[header.0].terminator else {
                        continue;
                    };
                    let (any_id, taken_nodes, skip_pred) =
                        if let Some(sp) = empty_skip_pred(m, *header, no, ne.to, *merge).filter(|_| !yes.is_empty()) {
                            if any_mask_operand(&m.values[condition.index()].op).is_some() && uses[condition.index()] == 1 {
                                (condition, yes.as_slice(), sp)
                            } else {
                                continue;
                            }
                        } else if let Some(sp) = empty_skip_pred(m, *header, yes, ye.to, *merge).filter(|_| !no.is_empty()) {
                            let Some(inner) = negated_bool_of(m, condition).filter(|_| uses[condition.index()] == 1) else {
                                continue;
                            };
                            if any_mask_operand(&m.values[inner.index()].op).is_some() && uses[inner.index()] == 1 {
                                (inner, no.as_slice(), sp)
                            } else {
                                continue;
                            }
                        } else {
                            continue;
                        };
                    let Some(mask_e) = any_mask_operand(&m.values[any_id.index()].op) else { continue };
                    if !whole_group && !mask_within_entry(m, mask_e) {
                        continue;
                    }
                    let mut taken = FxSet::default();
                    collect_region_blocks(taken_nodes, &mut taken);
                    if taken.is_empty() || taken.contains(&merge.0) {
                        continue;
                    }
                    let closed = taken.iter().all(|&blk| {
                        let b = &m.blocks[blk];
                        mask_sub(m, b.exec.0, mask_e)
                            && !matches!(b.terminator, Terminator::Return)
                            && b.terminator.edges().all(|e| taken.contains(&e.to.0) || e.to == *merge)
                    });
                    if !closed {
                        continue;
                    }
                    let clean_body = taken.iter().all(|&blk| {
                        m.blocks[blk].instructions.iter().all(|&v| {
                            if exchanged[v.index()] {
                                return false;
                            }
                            let val = &m.values[v.index()];
                            match &val.op {
                                Op::Io(io) => {
                                    !matches!(io.op, IoOp::Barrier { .. } | IoOp::GsAllocReq { .. })
                                        && !val.op.traits().wave_level
                                        && mask_sub(m, io.lanes.0, mask_e)
                                }
                                Op::Mem(a) => {
                                    let readonly = matches!(
                                        a.op,
                                        MemOp::Load
                                            | MemOp::Image(
                                                ImageOp::Load { .. }
                                                    | ImageOp::Sample { .. }
                                                    | ImageOp::Gather4 { .. }
                                                    | ImageOp::GetLod
                                                    | ImageOp::GetResinfo
                                            )
                                    );
                                    pure_read(&val.op)
                                        || ((readonly || !val.op.traits().wave_level) && mask_sub(m, a.lanes.0, mask_e))
                                }
                                Op::Mask(MaskOp::Any, _) | Op::Host(HostOp::SubgroupAny { .. }) => pure_set.contains(&v),
                                Op::Mask(MaskOp::Count | MaskOp::FindLsb | MaskOp::ToBits | MaskOp::Half { .. } | MaskOp::Mbcnt { .. }, _) => {
                                    false
                                }
                                Op::Lane(LaneOp::ReadFirst | LaneOp::Read | LaneOp::Permute, _) => false,
                                Op::Lane(LaneOp::Bpermute, a) => a.as_slice().first().is_some_and(|&x| row_local_address(m, x)),
                                _ => true,
                            }
                        })
                    });
                    if !clean_body {
                        continue;
                    }
                    let phis_safe = m.blocks[merge.0].instructions.iter().all(|&v| {
                        let val = &m.values[v.index()];
                        if val.ty == Ty::Effect || !observed[v.index()] {
                            return true;
                        }
                        match &val.op {
                            Op::Phi(arms) => {
                                let Some(&(_, skip_val)) = arms.iter().find(|&&(e, _)| e.from == skip_pred) else {
                                    return false;
                                };
                                arms.iter()
                                    .filter(|&&(e, _)| e.from != skip_pred)
                                    .all(|&(_, taken_val)| val_eq_outside_mask(m, taken_val, skip_val, mask_e, &taken))
                                    || only_observed_under_mask(m, v, mask_e, def_block, users, term_used, observed)
                            }
                            Op::DescriptorPhi(arms) => {
                                let Some((_, skip_arm)) = arms.iter().find(|(e, _)| e.from == skip_pred) else {
                                    return false;
                                };
                                match skip_arm {
                                    DescriptorArm::Bound(skip_val) => {
                                        arms.iter().filter(|(e, _)| e.from != skip_pred).all(|(_, arm)| {
                                            matches!(arm, DescriptorArm::Bound(taken_val) if val_eq_outside_mask(m, *taken_val, *skip_val, mask_e, &taken))
                                        }) || only_observed_under_mask(m, v, mask_e, def_block, users, term_used, observed)
                                    }
                                    DescriptorArm::Pending(_) | DescriptorArm::Dead(_) => {
                                        only_observed_under_mask(m, v, mask_e, def_block, users, term_used, observed)
                                    }
                                }
                            }
                            _ => true,
                        }
                    });
                    if phis_safe {
                        pure_set.insert(any_id);
                        out.push((any_id, taken));
                    }
                }
                StructuredNode::Switch { arms, .. } => {
                    arms.iter().for_each(|a| {
                        visit(m, a, whole_group, exchanged, observed, uses, users, cfg_users, term_used, def_block, preds, pure_set, out);
                    });
                }
                StructuredNode::Loop { header, body, exit, continuing, merge } => {
                    visit(m, body, whole_group, exchanged, observed, uses, users, cfg_users, term_used, def_block, preds, pure_set, out);
                    visit(m, exit, whole_group, exchanged, observed, uses, users, cfg_users, term_used, def_block, preds, pure_set, out);
                    let mut loop_blocks = FxSet::default();
                    loop_blocks.insert(header.0);
                    loop_blocks.insert(continuing.0);
                    collect_region_blocks(body, &mut loop_blocks);
                    collect_region_blocks(exit, &mut loop_blocks);
                    if loop_blocks.contains(&merge.0) {
                        continue;
                    }
                    let hdr_exec = m.blocks[header.0].exec.0;
                    if !whole_group && !mask_within_entry(m, hdr_exec) {
                        continue;
                    }
                    let Op::Phi(hdr_exec_arms) = &m.values[hdr_exec.index()].op else {
                        continue;
                    };
                    if def_block[hdr_exec.index()] != header.0
                        || !hdr_exec_arms
                            .iter()
                            .filter(|&&(e, _)| loop_blocks.contains(&e.from.0))
                            .all(|&(_, x)| mask_sub(m, x, hdr_exec))
                    {
                        continue;
                    }
                    let closed = loop_blocks.iter().all(|&blk| {
                        let b = &m.blocks[blk];
                        mask_sub(m, b.exec.0, hdr_exec)
                            && !matches!(b.terminator, Terminator::Return)
                            && b.terminator.edges().all(|e| loop_blocks.contains(&e.to.0) || e.to == *merge)
                    });
                    if !closed {
                        continue;
                    }
                    let mut cand_anys = Vec::new();
                    let mut clean_body = true;
                    for &blk in &loop_blocks {
                        for &v in &m.blocks[blk].instructions {
                            if exchanged[v.index()] {
                                clean_body = false;
                                break;
                            }
                            let val = &m.values[v.index()];
                            let ok = match &val.op {
                                Op::Io(io) => {
                                    !matches!(io.op, IoOp::Barrier { .. } | IoOp::GsAllocReq { .. })
                                        && !val.op.traits().wave_level
                                        && mask_sub(m, io.lanes.0, hdr_exec)
                                }
                                Op::Mem(a) => {
                                    let readonly = matches!(
                                        a.op,
                                        MemOp::Load
                                            | MemOp::Image(
                                                ImageOp::Load { .. }
                                                    | ImageOp::Sample { .. }
                                                    | ImageOp::Gather4 { .. }
                                                    | ImageOp::GetLod
                                                    | ImageOp::GetResinfo
                                            )
                                    );
                                    pure_read(&val.op)
                                        || ((readonly || !val.op.traits().wave_level) && mask_sub(m, a.lanes.0, hdr_exec))
                                }
                                Op::Mask(MaskOp::Any, _) | Op::Host(HostOp::SubgroupAny { .. }) => {
                                    if !pure_set.contains(&v) {
                                        cand_anys.push(v);
                                    }
                                    true
                                }
                                Op::Mask(MaskOp::Count | MaskOp::FindLsb | MaskOp::ToBits | MaskOp::Half { .. } | MaskOp::Mbcnt { .. }, _) => {
                                    false
                                }
                                Op::Lane(LaneOp::ReadFirst | LaneOp::Read | LaneOp::Permute, _) => false,
                                Op::Lane(LaneOp::Bpermute, a) => a.as_slice().first().is_some_and(|&x| row_local_address(m, x)),
                                _ => true,
                            };
                            if !ok {
                                clean_body = false;
                                break;
                            }
                        }
                        if !clean_body {
                            break;
                        }
                    }
                    if !clean_body || cand_anys.is_empty() {
                        continue;
                    }
                    let mut post_branch_blocks: FxSet<usize> = FxSet::default();
                    let mut break_exit_paths: Vec<(ValueId, Vec<usize>)> = Vec::new();
                    let mut cont_exit_paths: Vec<(ValueId, Vec<usize>)> = Vec::new();
                    let mut paths_left = 512usize;
                    let cands_ok = cand_anys.iter().all(|&any_id| {
                        let Some(mask_m) = any_mask_operand(&m.values[any_id.index()].op) else {
                            return false;
                        };
                        if uses[any_id.index()] != 1 {
                            return false;
                        }
                        let mut found = None;
                        for &blk in &loop_blocks {
                            let Terminator::If { condition, yes, no } = m.blocks[blk].terminator else {
                                continue;
                            };
                            if condition == any_id {
                                found = Some((blk, yes.to.0, no.to.0));
                                break;
                            } else if negated_bool_of(m, condition) == Some(any_id) && uses[condition.index()] == 1 {
                                found = Some((blk, no.to.0, yes.to.0));
                                break;
                            }
                        }
                        let Some((if_blk, cont_entry, break_entry)) = found else {
                            return false;
                        };
                        let has_side_effect = |blk: usize, need_mask: Option<ValueId>| {
                            m.blocks[blk].instructions.iter().any(|&v| match &m.values[v.index()].op {
                                Op::Io(io) => need_mask.is_none_or(|mk| !mask_sub(m, io.lanes.0, mk)),
                                Op::Mem(a) => {
                                    let writes = matches!(a.op, MemOp::Store | MemOp::Atomic { .. } | MemOp::Image(ImageOp::Store { .. }));
                                    writes && need_mask.is_none_or(|mk| !mask_sub(m, a.lanes.0, mk))
                                }
                                _ => false,
                            })
                        };
                        let mut break_stack = vec![vec![if_blk, break_entry]];
                        while let Some(path) = break_stack.pop() {
                            let Some(left) = paths_left.checked_sub(1) else { return false };
                            paths_left = left;
                            let cur = *path.last().unwrap();
                            if cur == merge.0 {
                                break_exit_paths.push((mask_m, path));
                                continue;
                            }
                            if cur == header.0 || cur == continuing.0 || !loop_blocks.contains(&cur) || path.len() > 20 || has_side_effect(cur, None) {
                                return false;
                            }
                            post_branch_blocks.insert(cur);
                            let nexts: Vec<usize> = match m.blocks[cur].terminator {
                                Terminator::If { condition, yes, no } => match const_bool_along_path(m, def_block, condition, &path, 8) {
                                    Some(true) => vec![yes.to.0],
                                    Some(false) => vec![no.to.0],
                                    None => vec![yes.to.0, no.to.0],
                                },
                                _ => m.blocks[cur].terminator.edges().map(|e| e.to.0).collect(),
                            };
                            for nxt in nexts {
                                if path.contains(&nxt) {
                                    return false;
                                }
                                let mut p2 = path.clone();
                                p2.push(nxt);
                                break_stack.push(p2);
                            }
                        }
                        let mut cont_stack = vec![vec![if_blk, cont_entry]];
                        while let Some(path) = cont_stack.pop() {
                            let Some(left) = paths_left.checked_sub(1) else { return false };
                            paths_left = left;
                            let cur = *path.last().unwrap();
                            if cur == merge.0 {
                                cont_exit_paths.push((mask_m, path));
                                continue;
                            }
                            if !loop_blocks.contains(&cur) || path.len() > 20 || has_side_effect(cur, Some(mask_m)) {
                                return false;
                            }
                            post_branch_blocks.insert(cur);
                            if cur == continuing.0 {
                                let back_ok = hdr_exec_arms
                                    .iter()
                                    .filter(|&&(e, _)| e.from == *continuing)
                                    .all(|&(_, back)| {
                                        let resolved = resolve_along_path(m, def_block, back, &path);
                                        mask_sub(m, resolved, mask_m)
                                    });
                                if !back_ok {
                                    return false;
                                }
                                continue;
                            }
                            if cur == header.0 {
                                return false;
                            }
                            let nexts: Vec<usize> = match m.blocks[cur].terminator {
                                Terminator::If { condition, yes, no } => match const_bool_along_path(m, def_block, condition, &path, 8) {
                                    Some(true) => vec![yes.to.0],
                                    Some(false) => vec![no.to.0],
                                    None => vec![yes.to.0, no.to.0],
                                },
                                _ => m.blocks[cur].terminator.edges().map(|e| e.to.0).collect(),
                            };
                            for nxt in nexts {
                                if path.contains(&nxt) {
                                    return false;
                                }
                                let mut p2 = path.clone();
                                p2.push(nxt);
                                cont_stack.push(p2);
                            }
                        }
                        true
                    });
                    if !cands_ok {
                        continue;
                    }
                    let mut masks = FxSet::default();
                    let mut exit_paths = Vec::new();
                    for (mask, path) in break_exit_paths.iter().chain(&cont_exit_paths) {
                        let (_, prefix) = path.split_last().expect("an exit path includes its merge block");
                        masks.insert(*mask);
                        exit_paths.push(prefix);
                    }
                    if !masks.iter().all(|&mask| {
                        exit_phis_agree(m, *merge, mask, &exit_paths, def_block, &loop_blocks, observed)
                    }) {
                        continue;
                    }
                    let cfg_used_outside = |v: ValueId, except| cfg_users[v.index()].iter().any(|&block| {
                        except != Some(block) && !loop_blocks.contains(&block)
                    });
                    let mut diamond_safe: FxSet<ValueId> = FxSet::default();
                    let merge_from_loop_only = !preds[merge.0].is_empty() && preds[merge.0].iter().all(|p| loop_blocks.contains(p));
                    let is_empty_trampoline = |blk: usize, target: BlockId| {
                        preds[blk].as_slice() == [merge.0]
                            && matches!(m.blocks[blk].terminator, Terminator::Jump(e) if e.to == target)
                            && m.blocks[blk].instructions.iter().all(|&v| {
                                let val = &m.values[v.index()];
                                val.ty == Ty::Effect && matches!(val.op, Op::Phi(_))
                            })
                    };
                    if merge_from_loop_only
                        && let Terminator::If { condition: d_cond, yes: d_yes, no: d_no } = m.blocks[merge.0].terminator
                    {
                        let body_info = if let Terminator::Jump(ey) = m.blocks[d_yes.to.0].terminator
                            && preds[d_yes.to.0].as_slice() == [merge.0]
                            && (ey.to == d_no.to || is_empty_trampoline(d_no.to.0, ey.to))
                        {
                            let skip_pred = if ey.to == d_no.to { *merge } else { d_no.to };
                            Some((d_yes.to.0, ey.to.0, skip_pred, true))
                        } else if let Terminator::Jump(en) = m.blocks[d_no.to.0].terminator
                            && preds[d_no.to.0].as_slice() == [merge.0]
                            && (en.to == d_yes.to || is_empty_trampoline(d_yes.to.0, en.to))
                        {
                            let skip_pred = if en.to == d_yes.to { *merge } else { d_yes.to };
                            Some((d_no.to.0, en.to.0, skip_pred, false))
                        } else {
                            None
                        };
                        if let Some((d_body, d_merge, skip_pred, body_pol)) = body_info {
                            let body_pure = m.blocks[d_body].instructions.iter().all(|&v| {
                                !exchanged[v.index()]
                                    && !matches!(
                                        m.values[v.index()].op,
                                        Op::Io(_)
                                            | Op::Mem(_)
                                            | Op::Host(_)
                                            | Op::Mask(
                                                MaskOp::Any
                                                    | MaskOp::Count
                                                    | MaskOp::FindLsb
                                                    | MaskOp::ToBits
                                                    | MaskOp::Half { .. }
                                                    | MaskOp::Mbcnt { .. },
                                                _
                                            )
                                            | Op::Lane(LaneOp::ReadFirst | LaneOp::Read | LaneOp::Permute, _)
                                    )
                            });
                            let body_set: FxSet<usize> = [d_body].into_iter().collect();
                            let body_masks: Vec<ValueId> = m.blocks[d_body]
                                .instructions
                                .iter()
                                .filter_map(|&v| match m.values[v.index()].op {
                                    Op::Select { condition, .. } => lane_bit_of(m, condition).map(|(mk, _)| mk),
                                    _ => None,
                                })
                                .collect();
                            if body_pure
                                && let Some(&exit_mask) = body_masks.first()
                                && body_masks.iter().all(|&mk| mk == exit_mask)
                                && break_exit_paths
                                    .iter()
                                    .all(|(_, path)| const_bool_along_path(m, def_block, d_cond, path, 8) == Some(!body_pol))
                                && cont_exit_paths.iter().all(|&(mask_m, ref path)| {
                                    const_bool_along_path(m, def_block, d_cond, path, 8) == Some(!body_pol)
                                        || mask_sub(m, resolve_along_path(m, def_block, exit_mask, path), mask_m)
                                })
                                && m.blocks[d_merge].instructions.iter().all(|&v| {
                                    let val = &m.values[v.index()];
                                    if val.ty == Ty::Effect || !observed[v.index()] {
                                        return true;
                                    }
                                    let Op::Phi(arms) = &val.op else {
                                        return !matches!(val.op, Op::DescriptorPhi(_));
                                    };
                                    let Some(&(_, skip_val)) = arms.iter().find(|&&(e, _)| e.from == skip_pred) else {
                                        return false;
                                    };
                                    arms.iter()
                                        .filter(|&&(e, _)| e.from.0 == d_body)
                                        .all(|&(_, bval)| val_eq_outside_mask(m, bval, skip_val, exit_mask, &body_set))
                                })
                            {
                                let cond_only_merge = users[d_cond.index()]
                                    .iter()
                                    .all(|&u| !observed[u.index()] || loop_blocks.contains(&def_block[u.index()]))
                                    && !cfg_used_outside(d_cond, Some(merge.0));
                                if cond_only_merge {
                                    diamond_safe.insert(d_cond);
                                }
                                let mask_only_body = users[exit_mask.index()]
                                    .iter()
                                    .all(|&u| {
                                        !observed[u.index()]
                                            || loop_blocks.contains(&def_block[u.index()])
                                            || def_block[u.index()] == d_body
                                    })
                                    && !cfg_used_outside(exit_mask, None);
                                if mask_only_body {
                                    diamond_safe.insert(exit_mask);
                                }
                                for &u in &users[exit_mask.index()] {
                                    if matches!(m.values[u.index()].op, Op::Mask(MaskOp::LaneBit, _))
                                        && loop_blocks.contains(&def_block[u.index()])
                                        && users[u.index()].iter().all(|&w| {
                                            !observed[w.index()]
                                                || loop_blocks.contains(&def_block[w.index()])
                                                || def_block[w.index()] == d_body
                                        })
                                        && !cfg_used_outside(u, None)
                                    {
                                        diamond_safe.insert(u);
                                    }
                                }
                            }
                        }
                    }
                    let escaping_safe = masks.iter().all(|&mask_m| {
                        let inv_hdr_phis: Vec<ValueId> = m.blocks[header.0]
                            .instructions
                            .iter()
                            .copied()
                            .filter(|&p| {
                                let val = &m.values[p.index()];
                                if val.ty == Ty::Effect || val.ty == Ty::Mask {
                                    return false;
                                }
                                let Op::Phi(arms) = &val.op else { return false };
                                arms.iter()
                                    .filter(|&&(e, _)| loop_blocks.contains(&e.from.0))
                                    .all(|&(_, x)| val_eq_outside_mask(m, x, p, mask_m, &loop_blocks))
                            })
                            .collect();
                        loop_blocks.iter().all(|&blk| {
                            m.blocks[blk].instructions.iter().all(|&v| {
                                let val = &m.values[v.index()];
                                if val.ty == Ty::Effect || !observed[v.index()] || diamond_safe.contains(&v) {
                                    return true;
                                }
                                let ext_users: Vec<ValueId> = users[v.index()]
                                    .iter()
                                    .copied()
                                    .filter(|&u| observed[u.index()] && !loop_blocks.contains(&def_block[u.index()]))
                                    .collect();
                                let ext_term = cfg_used_outside(v, None);
                                if ext_users.is_empty() && !ext_term {
                                    return true;
                                }
                                let pre_branch_val = !post_branch_blocks.contains(&blk)
                                    || break_exit_paths
                                        .iter()
                                        .chain(&cont_exit_paths)
                                        .all(|(_, path)| resolves_pre_branch(m, def_block, &post_branch_blocks, v, path, 8));
                                if pre_branch_val
                                    && (preserves_hdr_phi(m, v, &inv_hdr_phis, mask_m, &loop_blocks)
                                        || loop_invariant_in_loop(m, def_block, &loop_blocks, v, 8)
                                        || only_observed_under_mask(m, v, mask_m, def_block, users, term_used, observed))
                                {
                                    return true;
                                }
                                if ext_term {
                                    return false;
                                }
                                ext_users.iter().all(|&u| {
                                    let Op::Phi(arms) = &m.values[u.index()].op else {
                                        return false;
                                    };
                                    let u_blk = def_block[u.index()];
                                    arms.iter().filter(|&&(_, x)| x == v).all(|&(e, _)| {
                                        let valid_edge = loop_blocks.contains(&e.from.0) || (merge_from_loop_only && e.from == *merge);
                                        if !valid_edge {
                                            return false;
                                        }
                                        let mut path = vec![e.from.0, u_blk];
                                        phi_use_dead_along_path(m, def_block, users, term_used, observed, u, &mut path, 8)
                                    })
                                })
                            })
                        })
                    });
                    if escaping_safe {
                        for any_id in cand_anys {
                            pure_set.insert(any_id);
                            out.push((any_id, loop_blocks.clone()));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    visit(m, &m.regions, whole_group, exchanged, &observed, &uses, &users, &cfg_users, &term_used, &def_block, &preds, &mut pure_set, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::cfg::StructuredNode;
    use crate::v2::wave::build::*;

    fn proves_skip(m: &Module, any: ValueId) -> bool {
        m.verify().unwrap();
        let exchanged = vec![false; m.values.len()];
        pure_exec_skip_candidates(m, Mode::Halves, &exchanged, &observed(m))
            .iter()
            .any(|&(candidate, _)| candidate == any)
    }

    #[test]
    fn loop_skip_requires_scalar_and_descriptor_phis_to_agree_on_both_exit_paths() {
        for descriptors in [false, true] {
            let mut b = Build::cs(Width::W64, [64, 1, 1]);
            let (head, decide, cont, merge) = (b.block(), b.block(), b.block(), b.block());
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            let one = b.value(0, Ty::U32, Op::Bits(1));
            let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let condition = b.value(0, Ty::BOOL, cmp_lt(lid, one));
            let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[condition])));
            b.jump(0, head);
            for block in [head, decide, cont, merge] {
                b.effect_phi(block);
            }
            let hdr_exec = b.phi(head, Ty::Mask);
            b.m.blocks[head].exec = ExecMask(hdr_exec);
            let mask_m = b.value(head, Ty::Mask, Op::Mask(MaskOp::And, args(&[hdr_exec, ballot])));
            let any = b.value(head, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mask_m])));
            b.branch(head, any, decide, merge);
            b.branch(decide, condition, merge, cont);
            b.jump(cont, head);
            b.m.blocks[decide].exec = ExecMask(mask_m);
            b.m.blocks[cont].exec = ExecMask(mask_m);
            b.set_phi(hdr_exec, vec![(edge_id(0, 0), ValueId(0)), (edge_id(cont, 0), mask_m)]);

            let (phi, mismatch) = if descriptors {
                let descriptor = |b: &mut Build, slot| b.value(
                    0, Ty::Desc(DescKind::Buffer),
                    Op::Descriptor(crate::v2::ir::ResourceProvenance::Root { slot, kind: ResourceType::Srv }),
                );
                let first = descriptor(&mut b, 0);
                let second = descriptor(&mut b, 1);
                let phi = b.phi(merge, Ty::Desc(DescKind::Buffer));
                let arms = |v| Op::DescriptorPhi(vec![
                    (edge_id(head, 1), DescriptorArm::Bound(first)),
                    (edge_id(decide, 0), DescriptorArm::Bound(v)),
                ]);
                b.m.values[phi.index()].op = arms(first);
                let load = b.effect(merge, |after| buffer_load(after, phi, zero, ValueId(0), false));
                let data = b.value(merge, Ty::U32, Op::Loaded(EffectId(load)));
                b.effect(merge, |after| lds_store(after, zero, data));
                (phi, arms(second))
            } else {
                let phi = b.phi(merge, Ty::U32);
                let arms = |v| vec![(edge_id(head, 1), zero), (edge_id(decide, 0), v)];
                b.set_phi(phi, arms(zero));
                b.effect(merge, |after| lds_store(after, zero, phi));
                (phi, Op::Phi(arms(one)))
            };
            b.m.lds_bytes = 256;
            b.close_effect_phis();
            b.m.regions = vec![
                StructuredNode::Block(BlockId(0)),
                StructuredNode::Loop {
                    header: BlockId(head),
                    body: vec![StructuredNode::If {
                        header: BlockId(decide),
                        yes: Vec::new(),
                        no: vec![StructuredNode::Continue(BlockId(cont))],
                        merge: BlockId(merge),
                    }],
                    exit: Vec::new(),
                    continuing: BlockId(cont),
                    merge: BlockId(merge),
                },
                StructuredNode::Return(BlockId(merge)),
            ];
            assert!(proves_skip(&b.m, any), "matching exits, descriptor={descriptors}");
            b.m.values[phi.index()].op = mismatch;
            assert!(!proves_skip(&b.m, any), "different exits, descriptor={descriptors}");
        }
    }

    #[test]
    fn exec_skip_treats_block_and_edge_exec_as_observers() {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let empty = b.value(0, Ty::Mask, Op::Bits(0));
        let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[empty])));
        let (taken, merge, done) = (b.block(), b.block(), b.block());
        b.branch(0, any, taken, merge);
        b.m.blocks[taken].exec = ExecMask(empty);
        b.jump(taken, merge);
        b.jump(merge, done);
        for block in [taken, merge, done] {
            b.effect_phi(block);
        }
        let phi = b.phi(merge, Ty::Mask);
        b.set_phi(phi, vec![(edge_id(0, 1), ValueId(0)), (edge_id(taken, 0), empty)]);
        b.close_effect_phis();
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(taken))],
                no: Vec::new(),
                merge: BlockId(merge),
            },
            StructuredNode::Block(BlockId(merge)),
            StructuredNode::Return(BlockId(done)),
        ];

        assert!(proves_skip(&b.m, any));
        b.m.blocks[merge].exec = ExecMask(phi);
        assert!(!proves_skip(&b.m, any));
        b.m.blocks[merge].exec = ExecMask(ValueId(0));
        b.m.blocks[merge].terminator.edges_mut().next().unwrap().exec = ExecMask(phi);
        assert!(!proves_skip(&b.m, any));
    }

    #[test]
    fn escaping_header_phi_must_preserve_lanes_outside_the_vote_mask() {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let (head, cont, merge) = (b.block(), b.block(), b.block());
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let condition = b.value(0, Ty::BOOL, cmp_lt(lid, one));
        let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[condition])));
        b.jump(0, head);
        for block in [head, cont, merge] {
            b.effect_phi(block);
        }
        let hdr_exec = b.phi(head, Ty::Mask);
        let acc = b.phi(head, Ty::U32);
        b.m.blocks[head].exec = ExecMask(hdr_exec);
        let mask_m = b.value(head, Ty::Mask, Op::Mask(MaskOp::And, args(&[hdr_exec, ballot])));
        let lane_bit = |mask| Op::Mask(MaskOp::LaneBit, args(&[mask]));
        let update = b.value(head, Ty::BOOL, lane_bit(mask_m));
        let next = b.value(head, Ty::U32, Op::Select { condition: update, yes: one, no: acc });
        let any = b.value(head, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mask_m])));
        b.branch(head, any, cont, merge);
        b.m.blocks[cont].exec = ExecMask(mask_m);
        b.jump(cont, head);
        b.set_phi(hdr_exec, vec![(edge_id(0, 0), ValueId(0)), (edge_id(cont, 0), mask_m)]);
        b.set_phi(acc, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)]);
        b.effect(merge, |after| lds_store(after, zero, acc));
        b.m.lds_bytes = 256;
        b.close_effect_phis();
        b.m.regions = vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Loop {
                header: BlockId(head),
                body: vec![StructuredNode::Continue(BlockId(cont))],
                exit: Vec::new(),
                continuing: BlockId(cont),
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];

        assert!(proves_skip(&b.m, any));
        b.m.values[update.index()].op = lane_bit(hdr_exec);
        assert!(!proves_skip(&b.m, any));
    }
}

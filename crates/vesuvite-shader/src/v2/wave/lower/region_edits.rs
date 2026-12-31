use crate::v2::cfg::{BlockId, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::WaveModel;
use crate::v2::ir::{DeadArm, DescriptorArm, FxMap, FxSet, Module, Op, Ty, ValueId};
use super::{LoweredRendezvousIf, LoweredRendezvousLoop};
use super::exchange_sites::LoweringConsts;

pub(super) enum MergePhiCapture {
    Value { phi_id: ValueId, ty: Ty, by_break: FxMap<BlockId, ValueId> },
    Desc { phi_id: ValueId, ty: Ty, by_break: FxMap<BlockId, DescriptorArm> },
}

pub(super) struct LoopSnapshot {
    pub(super) loop_set: FxSet<BlockId>,
    pub(super) merge_phis: Vec<MergePhiCapture>,
    pub(super) escaped: Vec<(ValueId, Ty)>,
}

pub(super) struct IfTopology {
    pub(super) orig_cond: ValueId,
    pub(super) after_yes: Option<BlockId>,
    pub(super) merge_selects: Vec<ValueId>,
    pub(super) active_is_yes: bool,
    pub(super) two_sided: bool,
    pub(super) yes_blocks: FxSet<BlockId>,
    pub(super) no_blocks: FxSet<BlockId>,
}

fn rewrite_loop_breaks_in_regions(
    nodes: &mut Vec<StructuredNode>,
    break_targets: &FxMap<BlockId, BlockId>,
) {
    let mut i = 0;
    while i < nodes.len() {
        match &mut nodes[i] {
            StructuredNode::Break(b) if break_targets.contains_key(b) => {
                let blk = *b;
                nodes[i] = StructuredNode::Block(blk);
                i += 1;
            }
            StructuredNode::If { header, yes, no, merge } => {
                let yes_break = match yes.as_slice() {
                    [StructuredNode::Break(brk)] if break_targets.contains_key(brk) => Some(*brk),
                    _ => None,
                };
                let no_break = match no.as_slice() {
                    [StructuredNode::Break(brk)] if break_targets.contains_key(brk) => Some(*brk),
                    _ => None,
                };
                if let Some(brk) = yes_break {
                    let fallthrough = break_targets[&brk];
                    let mut rest = std::mem::take(no);
                    rewrite_loop_breaks_in_regions(&mut rest, break_targets);
                    let hdr = *header;
                    nodes[i] = StructuredNode::If {
                        header: hdr,
                        yes: vec![StructuredNode::Block(brk)],
                        no: Vec::new(),
                        merge: fallthrough,
                    };
                    let n_rest = rest.len();
                    nodes.splice(i + 1..i + 1, rest);
                    i += 1 + n_rest;
                } else if let Some(brk) = no_break {
                    let fallthrough = break_targets[&brk];
                    let mut rest = std::mem::take(yes);
                    rewrite_loop_breaks_in_regions(&mut rest, break_targets);
                    let hdr = *header;
                    nodes[i] = StructuredNode::If {
                        header: hdr,
                        yes: Vec::new(),
                        no: vec![StructuredNode::Block(brk)],
                        merge: fallthrough,
                    };
                    let n_rest = rest.len();
                    nodes.splice(i + 1..i + 1, rest);
                    i += 1 + n_rest;
                } else {
                    let _ = merge;
                    rewrite_loop_breaks_in_regions(yes, break_targets);
                    rewrite_loop_breaks_in_regions(no, break_targets);
                    i += 1;
                }
            }
            StructuredNode::Switch { arms, .. } => {
                for arm in arms {
                    rewrite_loop_breaks_in_regions(arm, break_targets);
                }
                i += 1;
            }
            StructuredNode::Loop { .. } => {
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
}

pub(super) fn rewrite_loop_node(
    nodes: &mut [StructuredNode],
    target_header: BlockId,
    break_targets: &FxMap<BlockId, BlockId>,
) -> bool {
    for node in nodes {
        match node {
            StructuredNode::Loop { header, body, exit, .. } if *header == target_header => {
                rewrite_loop_breaks_in_regions(body, break_targets);
                rewrite_loop_breaks_in_regions(exit, break_targets);
                return true;
            }
            StructuredNode::If { yes, no, .. } => {
                if rewrite_loop_node(yes, target_header, break_targets)
                    || rewrite_loop_node(no, target_header, break_targets)
                {
                    return true;
                }
            }
            StructuredNode::Switch { arms, .. } => {
                if arms.iter_mut().any(|a| rewrite_loop_node(a, target_header, break_targets)) {
                    return true;
                }
            }
            StructuredNode::Loop { body, exit, .. } => {
                if rewrite_loop_node(body, target_header, break_targets)
                    || rewrite_loop_node(exit, target_header, break_targets)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

pub(super) fn split_two_sided_if_in_regions(
    nodes: &mut Vec<StructuredNode>,
    target_header: BlockId,
    after_yes: BlockId,
    target_merge: BlockId,
) -> bool {
    for i in 0..nodes.len() {
        let matched = matches!(
            &nodes[i],
            StructuredNode::If { header, merge, .. } if *header == target_header && *merge == target_merge
        );
        if matched {
            let StructuredNode::If { header, yes, no, merge } = nodes.remove(i) else { unreachable!() };
            nodes.insert(
                i,
                StructuredNode::If { header: after_yes, yes: no, no: Vec::new(), merge },
            );
            nodes.insert(
                i,
                StructuredNode::If { header, yes, no: Vec::new(), merge: after_yes },
            );
            return true;
        }
        match &mut nodes[i] {
            StructuredNode::If { yes, no, .. } => {
                if split_two_sided_if_in_regions(yes, target_header, after_yes, target_merge)
                    || split_two_sided_if_in_regions(no, target_header, after_yes, target_merge)
                {
                    return true;
                }
            }
            StructuredNode::Switch { arms, .. } => {
                if arms.iter_mut().any(|a| split_two_sided_if_in_regions(a, target_header, after_yes, target_merge)) {
                    return true;
                }
            }
            StructuredNode::Loop { body, exit, .. } => {
                if split_two_sided_if_in_regions(body, target_header, after_yes, target_merge)
                    || split_two_sided_if_in_regions(exit, target_header, after_yes, target_merge)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

pub(super) fn replace_merge_body_in_regions(
    nodes: &mut Vec<StructuredNode>,
    old_merge: BlockId,
    body_blk: BlockId,
) -> Option<bool> {
    let mut i = 0;
    while i < nodes.len() {
        match &mut nodes[i] {
            StructuredNode::Block(b) if *b == old_merge => {
                *b = body_blk;
                nodes.insert(i, StructuredNode::Block(old_merge));
                return Some(false);
            }
            StructuredNode::Return(b) if *b == old_merge => {
                *b = body_blk;
                nodes.insert(i, StructuredNode::Block(old_merge));
                return Some(false);
            }
            StructuredNode::Break(b) if *b == old_merge => {
                *b = body_blk;
                nodes.insert(i, StructuredNode::Block(old_merge));
                return Some(false);
            }
            StructuredNode::Continue(b) if *b == old_merge => {
                *b = body_blk;
                nodes.insert(i, StructuredNode::Block(old_merge));
                return Some(false);
            }
            StructuredNode::If { header, yes, no, .. } => {
                if *header == old_merge {
                    *header = body_blk;
                    nodes.insert(i, StructuredNode::Block(old_merge));
                    return Some(false);
                }
                if let Some(moved) = replace_merge_body_in_regions(yes, old_merge, body_blk)
                    .or_else(|| replace_merge_body_in_regions(no, old_merge, body_blk))
                {
                    return Some(moved);
                }
            }
            StructuredNode::Switch { header, arms, .. } => {
                if *header == old_merge {
                    *header = body_blk;
                    nodes.insert(i, StructuredNode::Block(old_merge));
                    return Some(false);
                }
                if let Some(moved) = arms.iter_mut().find_map(|a| replace_merge_body_in_regions(a, old_merge, body_blk)) {
                    return Some(moved);
                }
            }
            StructuredNode::Loop { header, body, exit, continuing, .. } => {
                if *header == old_merge {
                    *header = body_blk;
                    nodes.insert(i, StructuredNode::Block(old_merge));
                    return Some(true);
                }
                if *continuing == old_merge {
                    *continuing = body_blk;
                }
                if let Some(moved) = replace_merge_body_in_regions(body, old_merge, body_blk)
                    .or_else(|| replace_merge_body_in_regions(exit, old_merge, body_blk))
                {
                    return Some(moved);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn leaves_loop(m: &Module, b: BlockId, merge: BlockId) -> Option<bool> {
    let breaks = |t: BlockId| matches!(m.blocks[t.0].terminator, Terminator::Break(e) if e.to == merge);
    match &m.blocks[b.0].terminator {
        Terminator::If { yes, .. } if breaks(yes.to) => Some(true),
        Terminator::If { no, .. } if breaks(no.to) => Some(false),
        _ => None,
    }
}

pub(super) fn barrier_free_exit_path(m: &Module, nodes: &[StructuredNode], merge: BlockId) -> Option<Vec<(BlockId, bool)>> {
    let mut best: Option<Vec<(BlockId, bool)>> = None;
    for node in nodes.iter().rev() {
        let StructuredNode::If { header, yes, no, .. } = node else { continue };
        let found = match leaves_loop(m, *header, merge) {
            Some(y) => Some(vec![(*header, y)]),
            None => [(yes, true), (no, false)]
                .into_iter()
                .filter_map(|(arm, y)| {
                    let mut path = barrier_free_exit_path(m, arm, merge)?;
                    path.insert(0, (*header, y));
                    Some(path)
                })
                .min_by_key(Vec::len),
        };
        if let Some(p) = found
            && best.as_ref().is_none_or(|b| p.len() < b.len())
        {
            best = Some(p);
        }
    }
    best
}

pub(super) fn collect_non_rendezvous_loops<'n>(
    nodes: &'n [StructuredNode],
    rv_loop_headers: &FxSet<BlockId>,
    out: &mut Vec<(BlockId, &'n [StructuredNode], BlockId)>,
) {
    for node in nodes {
        match node {
            StructuredNode::If { yes, no, .. } => {
                collect_non_rendezvous_loops(yes, rv_loop_headers, out);
                collect_non_rendezvous_loops(no, rv_loop_headers, out);
            }
            StructuredNode::Switch { arms, .. } => {
                for a in arms {
                    collect_non_rendezvous_loops(a, rv_loop_headers, out);
                }
            }
            StructuredNode::Loop { header, body, exit, merge, .. } => {
                if !rv_loop_headers.contains(header) {
                    out.push((*header, body, *merge));
                }
                collect_non_rendezvous_loops(body, rv_loop_headers, out);
                collect_non_rendezvous_loops(exit, rv_loop_headers, out);
            }
            _ => {}
        }
    }
}

#[derive(Default)]
pub(super) struct LoweredRendezvousOutput {
    pub(super) lowered_rendezvous: Vec<LoweredRendezvousIf>,
    pub(super) lowered_rendezvous_loops: Vec<LoweredRendezvousLoop>,
}

pub(super) fn add_break_arm_to_target_phis(
    m: &mut Module,
    target: BlockId,
    brk: BlockId,
    consts: &mut LoweringConsts,
) {
    let edge = EdgeId { from: brk, successor: 0 };
    let phi_ids: Vec<ValueId> = m.blocks[target.0]
        .instructions
        .iter()
        .take_while(|&&id| matches!(m.values[id.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)))
        .copied()
        .collect();
    for id in phi_ids {
        let ty = m.values[id.index()].ty;
        if ty == Ty::Effect {
            continue;
        }
        match &m.values[id.index()].op {
            Op::Phi(arms) if !arms.iter().any(|&(e, _)| e == edge) => {
                let zero = consts.bits(m, ty, 0);
                if let Op::Phi(arms) = &mut m.values[id.index()].op {
                    arms.push((edge, zero));
                }
            }
            Op::DescriptorPhi(arms) if !arms.iter().any(|(e, _)| *e == edge) => {
                if let Op::DescriptorPhi(arms) = &mut m.values[id.index()].op {
                    arms.push((edge, DescriptorArm::Dead(DeadArm::new(WaveModel::SplitExchange))));
                }
            }
            _ => {}
        }
    }
}

pub(super) fn collapse_empty_arm_in_regions(
    nodes: &mut [StructuredNode],
    target_header: BlockId,
    target_merge: BlockId,
    collapse_yes: bool,
    empty_blk: BlockId,
) -> bool {
    for node in nodes {
        match node {
            StructuredNode::If { header, yes, no, merge }
                if *header == target_header && *merge == target_merge =>
            {
                let arm = if collapse_yes { yes } else { no };
                if arm.as_slice() == [StructuredNode::Block(empty_blk)] {
                    arm.clear();
                    return true;
                }
                return false;
            }
            StructuredNode::If { yes, no, .. } => {
                if collapse_empty_arm_in_regions(yes, target_header, target_merge, collapse_yes, empty_blk)
                    || collapse_empty_arm_in_regions(no, target_header, target_merge, collapse_yes, empty_blk)
                {
                    return true;
                }
            }
            StructuredNode::Switch { arms, .. } => {
                if arms
                    .iter_mut()
                    .any(|a| collapse_empty_arm_in_regions(a, target_header, target_merge, collapse_yes, empty_blk))
                {
                    return true;
                }
            }
            StructuredNode::Loop { body, exit, .. } => {
                if collapse_empty_arm_in_regions(body, target_header, target_merge, collapse_yes, empty_blk)
                    || collapse_empty_arm_in_regions(exit, target_header, target_merge, collapse_yes, empty_blk)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

pub(super) fn replace_pre_with_if_in_regions(
    nodes: &mut Vec<StructuredNode>,
    pre: BlockId,
    if_node: StructuredNode,
    merge: BlockId,
) -> bool {
    let mut i = 0;
    while i < nodes.len() {
        let hit = match &nodes[i] {
            StructuredNode::Block(b)
            | StructuredNode::Return(b)
            | StructuredNode::Break(b)
            | StructuredNode::Continue(b) => *b == pre,
            StructuredNode::If { header, .. } | StructuredNode::Switch { header, .. } => *header == pre,
            StructuredNode::Loop { .. } => false,
        };
        if hit {
            match &mut nodes[i] {
                StructuredNode::Block(b)
                | StructuredNode::Return(b)
                | StructuredNode::Break(b)
                | StructuredNode::Continue(b) => *b = merge,
                StructuredNode::If { header, .. } | StructuredNode::Switch { header, .. } => {
                    *header = merge;
                }
                StructuredNode::Loop { .. } => unreachable!(),
            }
            nodes.insert(i, if_node);
            return true;
        }
        match &mut nodes[i] {
            StructuredNode::If { yes, no, .. } => {
                if replace_pre_with_if_in_regions(yes, pre, if_node.clone(), merge)
                    || replace_pre_with_if_in_regions(no, pre, if_node.clone(), merge)
                {
                    return true;
                }
            }
            StructuredNode::Switch { arms, .. } => {
                for a in arms {
                    if replace_pre_with_if_in_regions(a, pre, if_node.clone(), merge) {
                        return true;
                    }
                }
            }
            StructuredNode::Loop { body, exit, continuing, .. } => {
                if *continuing == pre {
                    *continuing = merge;
                }
                if replace_pre_with_if_in_regions(body, pre, if_node.clone(), merge)
                    || replace_pre_with_if_in_regions(exit, pre, if_node.clone(), merge)
                {
                    return true;
                }
            }
            _ => {}
        }
        i += 1;
    }
    false
}

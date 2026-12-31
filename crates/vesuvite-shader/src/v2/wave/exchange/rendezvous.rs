use crate::v2::cfg::{BlockId, StructuredNode, Terminator};
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::ir::{FxMap, FxSet, Module, Op, Ty};
use crate::v2::wave::barriers::Uniformity;

/// A divergent `If` in a multi-wave (`size > 64`) `SplitExchange` lowered with sequential uniform-rendezvous arm execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RendezvousIf {
    pub header: BlockId,
    pub yes_entry: BlockId,
    pub no_entry: BlockId,
    pub merge: BlockId,
    pub yes_blocks: Vec<BlockId>,
    pub no_blocks: Vec<BlockId>,
}

impl RendezvousIf {
    pub fn two_sided(&self) -> bool {
        !self.yes_blocks.is_empty() && !self.no_blocks.is_empty()
    }
}

/// A divergent `Loop` in a multi-wave (`size > 64`) `SplitExchange` lowered with per-wave active state and a `WgAny` latch vote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RendezvousLoop {
    pub header: BlockId,
    pub continuing: BlockId,
    pub merge: BlockId,
    /// Blocks belonging to this loop (`header`, `body`, `exit`, `continuing`).
    pub blocks: Vec<BlockId>,
    /// Each `Break(merge)` block paired with its retarget block inside the loop.
    pub breaks: Vec<(BlockId, BlockId)>,
    /// Early-break `If` headers whose `OpSelectionMerge` must collapse to their non-break arm entry.
    pub merge_overrides: Vec<(BlockId, BlockId)>,
}

fn collect_blocks(nodes: &[StructuredNode], out: &mut Vec<BlockId>) {
    for node in nodes {
        match node {
            StructuredNode::Block(b) | StructuredNode::Return(b) | StructuredNode::Break(b) | StructuredNode::Continue(b) => {
                out.push(*b);
            }
            StructuredNode::If { header, yes, no, .. } => {
                out.push(*header);
                collect_blocks(yes, out);
                collect_blocks(no, out);
            }
            StructuredNode::Switch { header, arms, .. } => {
                out.push(*header);
                for arm in arms {
                    collect_blocks(arm, out);
                }
            }
            StructuredNode::Loop { header, body, exit, continuing, .. } => {
                out.push(*header);
                out.push(*continuing);
                collect_blocks(body, out);
                collect_blocks(exit, out);
            }
        }
    }
}

fn nodes_have_barrier(nodes: &[StructuredNode], barrier_blocks: &FxSet<usize>) -> bool {
    nodes.iter().any(|n| match n {
        StructuredNode::Block(b) | StructuredNode::Return(b) | StructuredNode::Break(b) | StructuredNode::Continue(b) => {
            barrier_blocks.contains(&b.0)
        }
        StructuredNode::If { header, yes, no, .. } => {
            barrier_blocks.contains(&header.0)
                || nodes_have_barrier(yes, barrier_blocks)
                || nodes_have_barrier(no, barrier_blocks)
        }
        StructuredNode::Switch { header, arms, .. } => {
            barrier_blocks.contains(&header.0) || arms.iter().any(|a| nodes_have_barrier(a, barrier_blocks))
        }
        StructuredNode::Loop { header, body, exit, continuing, .. } => {
            barrier_blocks.contains(&header.0)
                || barrier_blocks.contains(&continuing.0)
                || nodes_have_barrier(body, barrier_blocks)
                || nodes_have_barrier(exit, barrier_blocks)
        }
    })
}

fn arm_has_barrier_loop(nodes: &[StructuredNode], barrier_blocks: &FxSet<usize>) -> bool {
    nodes.iter().any(|n| match n {
        StructuredNode::Loop { header, body, exit, continuing, .. } => {
            barrier_blocks.contains(&header.0)
                || barrier_blocks.contains(&continuing.0)
                || nodes_have_barrier(body, barrier_blocks)
                || nodes_have_barrier(exit, barrier_blocks)
        }
        StructuredNode::If { yes, no, .. } => {
            arm_has_barrier_loop(yes, barrier_blocks) || arm_has_barrier_loop(no, barrier_blocks)
        }
        StructuredNode::Switch { arms, .. } => arms.iter().any(|a| arm_has_barrier_loop(a, barrier_blocks)),
        _ => false,
    })
}

fn early_break_if(
    m: &Module,
    header: BlockId,
    yes: &[StructuredNode],
    no: &[StructuredNode],
    loop_merge: BlockId,
) -> Option<(BlockId, BlockId, bool)> {
    let Terminator::If { yes: ye, no: ne, .. } = m.blocks[header.0].terminator else {
        return None;
    };
    if let [StructuredNode::Break(brk)] = yes
        && *brk == ye.to
        && matches!(m.blocks[brk.0].terminator, Terminator::Break(e) if e.to == loop_merge)
    {
        return Some((*brk, ne.to, true));
    }
    if let [StructuredNode::Break(brk)] = no
        && *brk == ne.to
        && matches!(m.blocks[brk.0].terminator, Terminator::Break(e) if e.to == loop_merge)
    {
        return Some((*brk, ye.to, false));
    }
    None
}

fn collect_loop_breaks(
    m: &Module,
    nodes: &[StructuredNode],
    loop_merge: BlockId,
    enclosing_merge: Option<BlockId>,
    continuing: BlockId,
    out: &mut Vec<(BlockId, BlockId)>,
    merge_overrides: &mut Vec<(BlockId, BlockId)>,
) -> bool {
    for node in nodes {
        match node {
            StructuredNode::Break(b) => {
                if !matches!(m.blocks[b.0].terminator, Terminator::Break(e) if e.to == loop_merge) {
                    return false;
                }
                out.push((*b, enclosing_merge.unwrap_or(continuing)));
            }
            StructuredNode::If { header, yes, no, merge } => {
                if let Some((brk, fallthrough, break_in_yes)) = early_break_if(m, *header, yes, no, loop_merge) {
                    out.push((brk, fallthrough));
                    if *merge != fallthrough {
                        merge_overrides.push((*header, fallthrough));
                    }
                    let rest = if break_in_yes { no } else { yes };
                    if !collect_loop_breaks(m, rest, loop_merge, enclosing_merge, continuing, out, merge_overrides) {
                        return false;
                    }
                } else if !collect_loop_breaks(m, yes, loop_merge, Some(*merge), continuing, out, merge_overrides)
                    || !collect_loop_breaks(m, no, loop_merge, Some(*merge), continuing, out, merge_overrides)
                {
                    return false;
                }
            }
            StructuredNode::Switch { arms, merge, .. } => {
                for arm in arms {
                    if !collect_loop_breaks(m, arm, loop_merge, Some(*merge), continuing, out, merge_overrides) {
                        return false;
                    }
                }
            }
            StructuredNode::Loop { header, body, exit, continuing: inner_cont, .. } => {
                let mut inner = vec![*header, *inner_cont];
                collect_blocks(body, &mut inner);
                collect_blocks(exit, &mut inner);
                if inner.iter().any(|b| m.blocks[b.0].terminator.edges().any(|e| e.to == loop_merge)) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// Returns `Some(blk)` when `blocks` is a single jump-only bridge block `[blk]`
/// with `blk == entry`, `blk != header`, `blk != merge`, `header` as its sole
/// predecessor, `Terminator::Jump(e)` targeting `merge`, and only virtual
/// `Ty::Effect` `Op::Phi` instructions (or none).
pub(in crate::v2::wave) fn empty_jump_arm(
    m: &Module,
    blocks: &[BlockId],
    entry: BlockId,
    header: BlockId,
    merge: BlockId,
    single_pred_is_header: bool,
) -> Option<BlockId> {
    let &[blk] = blocks else { return None };
    if blk != entry || blk == merge || blk == header || !single_pred_is_header {
        return None;
    }
    let b = &m.blocks[blk.0];
    if !matches!(b.terminator, Terminator::Jump(e) if e.to == merge) {
        return None;
    }
    let only_effect_phis = b.instructions.iter().all(|&id| {
        let v = &m.values[id.index()];
        v.ty == Ty::Effect && matches!(v.op, Op::Phi(_))
    });
    only_effect_phis.then_some(blk)
}

/// Plan sequential uniform-rendezvous `If`s and `Loop`s covering every non-uniform barrier-emitting exchange block when `size > 64`.
pub(super) fn plan_rendezvous(m: &Module, u: &Uniformity, barrier_blocks: &FxSet<usize>) -> Result<(Vec<RendezvousIf>, Vec<RendezvousLoop>), V2Error> {
    let mut out = Vec::new();
    let mut out_loops = Vec::new();
    let mut covered = FxSet::default();
    let mut used_merges = FxSet::default();
    let mut collapsed = FxSet::default();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); m.blocks.len()];
    for (i, blk) in m.blocks.iter().enumerate() {
        for e in blk.terminator.edges() {
            preds[e.to.0].push(i);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk(
        m: &Module,
        u: &Uniformity,
        preds: &[Vec<usize>],
        nodes: &[StructuredNode],
        barrier_blocks: &FxSet<usize>,
        in_rendezvous: bool,
        loop_merge: Option<BlockId>,
        retargets: &FxMap<(usize, usize), usize>,
        out: &mut Vec<RendezvousIf>,
        out_loops: &mut Vec<RendezvousLoop>,
        covered: &mut FxSet<usize>,
        used_merges: &mut FxSet<usize>,
        collapsed: &mut FxSet<BlockId>,
    ) -> Result<(), V2Error> {
        for node in nodes {
            match node {
                StructuredNode::If { header, yes, no, merge } => {
                    if let Some(lm) = loop_merge
                        && let Some((brk, _, break_in_yes)) = early_break_if(m, *header, yes, no, lm)
                    {
                        if barrier_blocks.contains(&brk.0) {
                            return Err(refuse(Phase::Wave, "exchange site in an early-break arm"));
                        }
                        let rest = if break_in_yes { no } else { yes };
                        walk(m, u, preds, rest, barrier_blocks, in_rendezvous, loop_merge, retargets, out, out_loops, covered, used_merges, collapsed)?;
                        continue;
                    }
                    if !nodes_have_barrier(yes, barrier_blocks) && !nodes_have_barrier(no, barrier_blocks) {
                        continue;
                    }
                    let Terminator::If { condition, yes: ye, no: ne } = m.blocks[header.0].terminator else {
                        return Err(refuse(Phase::Wave, "divergent exchange region without a branch"));
                    };
                    let divergent = !u.value[condition.index()] || in_rendezvous;
                    if divergent {
                        if loop_merge.is_some() && (arm_has_barrier_loop(yes, barrier_blocks) || arm_has_barrier_loop(no, barrier_blocks)) {
                            return Err(refuse(Phase::Wave, "exchange loop inside a rendezvous loop arm"));
                        }
                        let mut yb = Vec::new();
                        let mut nb = Vec::new();
                        collect_blocks(yes, &mut yb);
                        collect_blocks(no, &mut nb);
                        let yset: FxSet<usize> = yb.iter().map(|b| b.0).collect();
                        let nset: FxSet<usize> = nb.iter().map(|b| b.0).collect();
                        let eff_to = |from: usize, to: usize| retargets.get(&(from, to)).copied().unwrap_or(to);
                        let closed = |blocks: &[BlockId], set: &FxSet<usize>| {
                            blocks.iter().all(|b| {
                                !matches!(m.blocks[b.0].terminator, Terminator::Return)
                                    && m.blocks[b.0].terminator.edges().all(|e| {
                                        let to = eff_to(b.0, e.to.0);
                                        set.contains(&to) || to == merge.0
                                    })
                            })
                        };
                        let merge_closed = preds[merge.0]
                            .iter()
                            .all(|p| *p == header.0 || yset.contains(p) || nset.contains(p));
                        if !closed(&yb, &yset)
                            || !closed(&nb, &nset)
                            || !merge_closed
                            || !used_merges.insert(merge.0)
                            || yset.contains(&merge.0)
                            || nset.contains(&merge.0)
                        {
                            return Err(refuse(Phase::Wave, "divergent exchange arm is not a closed region"));
                        }
                        let mut yes_entry = ye.to;
                        let mut no_entry = ne.to;
                        let empty_no = if ye.to != *merge && ne.to != *merge && !yb.is_empty() {
                            empty_jump_arm(
                                m,
                                &nb,
                                ne.to,
                                *header,
                                *merge,
                                preds[ne.to.0].as_slice() == [header.0] && !retargets.values().any(|&t| t == ne.to.0),
                            )
                        } else {
                            None
                        };
                        let empty_yes = if empty_no.is_none() && ye.to != *merge && ne.to != *merge && !nb.is_empty() {
                            empty_jump_arm(
                                m,
                                &yb,
                                ye.to,
                                *header,
                                *merge,
                                preds[ye.to.0].as_slice() == [header.0] && !retargets.values().any(|&t| t == ye.to.0),
                            )
                        } else {
                            None
                        };
                        if let Some(eb) = empty_no {
                            nb.clear();
                            no_entry = *merge;
                            collapsed.insert(eb);
                        } else if let Some(eb) = empty_yes {
                            yb.clear();
                            yes_entry = *merge;
                            collapsed.insert(eb);
                        }
                        for b in yb.iter().chain(&nb) {
                            covered.insert(b.0);
                        }
                        out.push(RendezvousIf {
                            header: *header,
                            yes_entry,
                            no_entry,
                            merge: *merge,
                            yes_blocks: yb,
                            no_blocks: nb,
                        });
                        if empty_yes.is_none() {
                            walk(m, u, preds, yes, barrier_blocks, true, loop_merge, retargets, out, out_loops, covered, used_merges, collapsed)?;
                        }
                        if empty_no.is_none() {
                            walk(m, u, preds, no, barrier_blocks, true, loop_merge, retargets, out, out_loops, covered, used_merges, collapsed)?;
                        }
                    } else {
                        walk(m, u, preds, yes, barrier_blocks, false, loop_merge, retargets, out, out_loops, covered, used_merges, collapsed)?;
                        walk(m, u, preds, no, barrier_blocks, false, loop_merge, retargets, out, out_loops, covered, used_merges, collapsed)?;
                    }
                }
                StructuredNode::Switch { header, arms, .. } => {
                    if arms.iter().any(|arm| nodes_have_barrier(arm, barrier_blocks)) {
                        let Terminator::Switch { selector, .. } = m.blocks[header.0].terminator else {
                            return Err(refuse(Phase::Wave, "exchange switch without a selector"));
                        };
                        if !u.value[selector.index()] || in_rendezvous {
                            return Err(refuse(Phase::Wave, "divergent switch around an exchange site"));
                        }
                        for arm in arms {
                            walk(m, u, preds, arm, barrier_blocks, false, loop_merge, retargets, out, out_loops, covered, used_merges, collapsed)?;
                        }
                    }
                }
                StructuredNode::Loop { header, body, exit, continuing, merge } => {
                    let has_bar = barrier_blocks.contains(&header.0)
                        || barrier_blocks.contains(&continuing.0)
                        || nodes_have_barrier(body, barrier_blocks)
                        || nodes_have_barrier(exit, barrier_blocks);
                    if !has_bar {
                        continue;
                    }
                    let divergent_loop = in_rendezvous || !u.block[header.0] || !u.block[continuing.0];
                    if !divergent_loop {
                        walk(m, u, preds, body, barrier_blocks, false, None, retargets, out, out_loops, covered, used_merges, collapsed)?;
                        walk(m, u, preds, exit, barrier_blocks, false, None, retargets, out, out_loops, covered, used_merges, collapsed)?;
                        continue;
                    }
                    let mut all = vec![*header, *continuing];
                    collect_blocks(body, &mut all);
                    collect_blocks(exit, &mut all);
                    if loop_merge.is_some()
                        || arm_has_barrier_loop(body, barrier_blocks)
                        || arm_has_barrier_loop(exit, barrier_blocks)
                        || !matches!(m.blocks[continuing.0].terminator, Terminator::Continue(e) if e.to == *header)
                    {
                        return Err(refuse(Phase::Wave, "divergent exchange loop nests or has no plain latch"));
                    }
                    let mut breaks = Vec::new();
                    let mut merge_overrides = Vec::new();
                    if !collect_loop_breaks(m, body, *merge, None, *continuing, &mut breaks, &mut merge_overrides)
                        || !collect_loop_breaks(m, exit, *merge, None, *continuing, &mut breaks, &mut merge_overrides)
                        || breaks.is_empty()
                    {
                        return Err(refuse(Phase::Wave, "divergent exchange loop has a break the vote cannot retarget"));
                    }
                    let lset: FxSet<usize> = all.iter().map(|b| b.0).collect();
                    let bset: FxSet<usize> = breaks.iter().map(|(b, _)| b.0).collect();
                    let closed = all.iter().all(|b| {
                        !matches!(m.blocks[b.0].terminator, Terminator::Return)
                            && m.blocks[b.0].terminator.edges().all(|e| {
                                lset.contains(&e.to.0)
                                    || (e.to == *merge && bset.contains(&b.0) && matches!(m.blocks[b.0].terminator, Terminator::Break(_)))
                            })
                    });
                    let merge_closed = !preds[merge.0].is_empty() && preds[merge.0].iter().all(|p| bset.contains(p));
                    if !closed
                        || !merge_closed
                        || lset.contains(&merge.0)
                        || !used_merges.insert(merge.0)
                        || breaks.iter().any(|&(_, tgt)| !lset.contains(&tgt.0))
                    {
                        return Err(refuse(Phase::Wave, "divergent exchange loop is not a closed region"));
                    }
                    let mut inner_retargets = retargets.clone();
                    for &(brk, tgt) in &breaks {
                        inner_retargets.insert((brk.0, merge.0), tgt.0);
                    }
                    for b in &all {
                        covered.insert(b.0);
                    }
                    out_loops.push(RendezvousLoop {
                        header: *header,
                        continuing: *continuing,
                        merge: *merge,
                        blocks: all,
                        breaks,
                        merge_overrides,
                    });
                    walk(m, u, preds, body, barrier_blocks, true, Some(*merge), &inner_retargets, out, out_loops, covered, used_merges, collapsed)?;
                    walk(m, u, preds, exit, barrier_blocks, true, Some(*merge), &inner_retargets, out, out_loops, covered, used_merges, collapsed)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    let empty_retargets = FxMap::default();
    walk(
        m,
        u,
        &preds,
        &m.regions,
        barrier_blocks,
        false,
        None,
        &empty_retargets,
        &mut out,
        &mut out_loops,
        &mut covered,
        &mut used_merges,
        &mut collapsed,
    )?;
    if !collapsed.is_empty() {
        for r in &mut out {
            r.yes_blocks.retain(|b| !collapsed.contains(b));
            r.no_blocks.retain(|b| !collapsed.contains(b));
        }
        for rl in &mut out_loops {
            rl.blocks.retain(|b| !collapsed.contains(b));
        }
    }
    if barrier_blocks.iter().any(|&b| !u.block[b] && !covered.contains(&b)) {
        return Err(refuse(Phase::Wave, "exchange site outside every rendezvous"));
    }
    Ok((out, out_loops))
}

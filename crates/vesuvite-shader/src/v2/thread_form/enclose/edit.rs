//! Puts one stretch of a sequence behind a branch and repairs everything around it.
use super::super::super::cfg::{Block, BlockId, Edge, EdgeId, StructuredNode, Terminator};
use super::super::super::ir::{DescriptorArm, EffectId, ExecMask, FxMap, FxSet, Module, Op, Ty, UseSite, Value, ValueId};
use super::ahead::{Escape, Idle};
use super::plan::{Place, Region, own_block};

/// Everything one edit needs to know.
pub(super) struct Edit<'a> {
    pub bit: ValueId,
    pub region: &'a Region,
    /// Values that move in front of the branch, in program order.
    pub ahead: &'a [ValueId],
    /// Values read behind the stretch, with what a skipping thread reads instead.
    pub escapes: &'a [Escape],
}

fn push(m: &mut Module, offset: usize, ty: Ty, op: Op) -> ValueId {
    m.values.push(Value { offset, ty, op, guard: None });
    ValueId(m.values.len() as u32 - 1)
}

/// `m` with the stretch behind `bit`, and for each escape the phi that stands for it afterwards.
pub(super) fn enclose(m: &Module, edit: &Edit) -> (Module, Vec<ValueId>) {
    let mut m = m.clone();
    let everyone = m.blocks[m.entry.0].exec;
    let (from, to) = (edit.region.from, edit.region.to);
    let (arm, merge) = (m.blocks.len(), m.blocks.len() + 1);
    let to_edge = |b: usize| Edge { to: BlockId(b), exec: everyone };
    let edge = |from: usize, successor| EdgeId { from: BlockId(from), successor };
    let ahead: FxSet<ValueId> = edit.ahead.iter().copied().collect();
    let offset = edit.ahead.first().or(m.blocks[from.block].instructions.get(from.at)).map_or(0, |v| m.values[v.index()].offset);
    // The block the stretch ends in.
    let last = if from.block == to.block { arm } else { to.block };

    let mut phi_of: FxMap<ValueId, ValueId> = FxMap::default();
    for e in edit.escapes {
        let (offset, ty) = (m.values[e.value.index()].offset, m.values[e.value.index()].ty);
        phi_of.insert(e.value, push(&mut m, offset, ty, Op::Phi(Vec::new())));
    }
    let region = edit.region;
    m.for_each_use_mut(|site, v| {
        let outside = match site {
            UseSite::Operand(u, _) | UseSite::ProvenanceIndex(u) | UseSite::MemLanes(u) | UseSite::MemGuard(u) | UseSite::Guard(u) => {
                u.index() < region.inside.len() && !region.inside[u.index()]
            }
            UseSite::PhiArm(_, e) | UseSite::DescArm(_, e) => !region.leaves_inside(e.from.0),
            UseSite::EdgeExec(e) => !region.leaves_inside(e.from.0),
            UseSite::Condition(b) | UseSite::BlockExec(b) => !region.leaves_inside(b.0),
        };
        if outside && let Some(&p) = phi_of.get(v) {
            *v = p;
        }
    });

    // Arms of the edges that leave the two split blocks.
    let (old_from, old_to) = (m.blocks[from.block].terminator.clone(), m.blocks[to.block].terminator.clone());
    // No branch may meet in the block that goes back to a loop's header.
    let latch = matches!(old_to, Terminator::Continue(_)).then_some(merge + 1);
    let end = latch.unwrap_or(merge);
    let mut moved = vec![(from.block, if from.block == to.block { end } else { arm })];
    if from.block != to.block {
        moved.push((to.block, end));
    }
    for v in &mut m.values {
        let rename = |e: &mut EdgeId| {
            if let Some(&(_, new)) = moved.iter().find(|x| x.0 == e.from.0) {
                e.from = BlockId(new);
            }
        };
        match &mut v.op {
            Op::Phi(arms) => arms.iter_mut().for_each(|a| rename(&mut a.0)),
            Op::DescriptorPhi(arms) => arms.iter_mut().for_each(|a| rename(&mut a.0)),
            _ => {}
        }
    }

    let mut constants = Vec::new();
    let mut phis = Vec::new();
    for e in edit.escapes {
        let ty = m.values[e.value.index()].ty;
        let other = match e.idle {
            Idle::Front(x) => x,
            Idle::Bits(k) => {
                let id = push(&mut m, offset, ty, Op::Bits(k));
                constants.push(id);
                id
            }
        };
        let phi = phi_of[&e.value];
        m.values[phi.index()].op = Op::Phi(vec![(edge(last, 0), e.value), (edge(from.block, 1), other)]);
        phis.push(phi);
    }
    let arm_token = push(&mut m, offset, Ty::Effect, Op::Phi(vec![(edge(from.block, 0), ValueId(0))]));
    let merge_token = push(&mut m, offset, Ty::Effect, Op::Phi(vec![(edge(last, 0), ValueId(0)), (edge(from.block, 1), ValueId(0))]));

    let sites = |m: &Module, b: usize| m.blocks[b].sites.clone();
    let tail = m.blocks[to.block].instructions.split_off(to.at);
    let mut body = m.blocks[from.block].instructions.split_off(from.at);
    for b in region.full.iter().copied().chain((from.block != to.block).then_some(to.block)) {
        m.blocks[b].instructions.retain(|v| !ahead.contains(v));
    }
    body.retain(|v| !ahead.contains(v));
    m.blocks[from.block].instructions.extend(edit.ahead.iter().chain(&constants));
    m.blocks[from.block].terminator = Terminator::If { condition: edit.bit, yes: to_edge(arm), no: to_edge(merge) };
    let onward = Terminator::Jump(to_edge(merge));
    let arm_end = if from.block == to.block {
        onward
    } else {
        m.blocks[to.block].terminator = onward;
        old_from
    };
    let mut first = Block::new(everyone, std::iter::once(arm_token).chain(body).collect(), arm_end);
    first.sites = sites(&m, from.block);
    let mut rest = Block::new(everyone, std::iter::once(merge_token).chain(phis.iter().copied()).chain(tail).collect(), latch.map_or(old_to.clone(), |l| Terminator::Jump(to_edge(l))));
    rest.sites = sites(&m, to.block);
    m.blocks.extend([first, rest]);
    if latch.is_some() {
        let token = push(&mut m, offset, Ty::Effect, Op::Phi(vec![(edge(merge, 0), ValueId(0))]));
        m.blocks.push(Block::new(everyone, vec![token], old_to));
    }

    let placed = split_nodes(&mut m.regions, from, to, arm, merge, latch);
    debug_assert!(placed, "the stretch lies in one sequence");
    rename_continuing(&mut m.regions, to.block, end);
    thread_effects(&mut m);
    (m, phis)
}

fn with_block(node: StructuredNode, b: usize) -> StructuredNode {
    use StructuredNode::*;
    let b = BlockId(b);
    match node {
        Block(_) => Block(b),
        Break(_) => Break(b),
        Continue(_) => Continue(b),
        Return(_) => Return(b),
        If { yes, no, merge, .. } => If { header: b, yes, no, merge },
        Switch { arms, merge, .. } => Switch { header: b, arms, merge },
        node @ Loop { .. } => node,
    }
}

fn split_nodes(nodes: &mut Vec<StructuredNode>, from: Place, to: Place, arm: usize, merge: usize, latch: Option<usize>) -> bool {
    let at = |nodes: &[StructuredNode], b: usize| nodes.iter().position(|n| own_block(n) == Some(b));
    if let Some(s) = at(nodes, from.block) {
        let Some(e) = at(nodes, to.block).filter(|&e| e >= s) else { return false };
        let after = nodes.split_off(e + 1);
        let mut run = nodes.split_off(s);
        let Some(end) = run.pop() else { return false };
        let yes = if s == e {
            vec![StructuredNode::Block(BlockId(arm))]
        } else {
            let first = run.remove(0);
            run.insert(0, with_block(first, arm));
            run.push(StructuredNode::Block(BlockId(to.block)));
            run
        };
        nodes.push(StructuredNode::If { header: BlockId(from.block), yes, no: Vec::new(), merge: BlockId(merge) });
        nodes.extend(latch.map(|_| StructuredNode::Block(BlockId(merge))));
        nodes.push(with_block(end, latch.unwrap_or(merge)));
        nodes.extend(after);
        return true;
    }
    nodes.iter_mut().any(|n| match n {
        StructuredNode::If { yes, no, .. } => split_nodes(yes, from, to, arm, merge, latch) || split_nodes(no, from, to, arm, merge, latch),
        StructuredNode::Switch { arms, .. } => arms.iter_mut().any(|a| split_nodes(a, from, to, arm, merge, latch)),
        StructuredNode::Loop { body, exit, .. } => split_nodes(body, from, to, arm, merge, latch) || split_nodes(exit, from, to, arm, merge, latch),
        _ => false,
    })
}

/// The block that goes back to a loop's header is the one that kept the split block's end.
fn rename_continuing(nodes: &mut [StructuredNode], old: usize, new: usize) {
    for n in nodes {
        match n {
            StructuredNode::If { yes, no, .. } => {
                rename_continuing(yes, old, new);
                rename_continuing(no, old, new);
            }
            StructuredNode::Switch { arms, .. } => arms.iter_mut().for_each(|a| rename_continuing(a, old, new)),
            StructuredNode::Loop { body, exit, continuing, .. } => {
                if continuing.0 == old {
                    *continuing = BlockId(new);
                }
                rename_continuing(body, old, new);
                rename_continuing(exit, old, new);
            }
            _ => {}
        }
    }
}

/// Chains the effects of every block in the order they stand in, and the blocks by their edges.
fn thread_effects(m: &mut Module) {
    let mut tails: Vec<Option<ValueId>> = vec![None; m.blocks.len()];
    let mut heads = Vec::new();
    for (b, block) in m.blocks.iter().enumerate() {
        for &id in &block.instructions {
            let v = &mut m.values[id.index()];
            if v.ty != Ty::Effect {
                continue;
            }
            match (&mut v.op, tails[b]) {
                (Op::Mem(a), Some(t)) => a.after = EffectId(t),
                (Op::Io(a), Some(t)) => a.after = EffectId(t),
                (Op::Phi(_), _) => heads.push(id),
                _ => {}
            }
            tails[b] = Some(id);
        }
    }
    for id in heads {
        if let Op::Phi(arms) = &mut m.values[id.index()].op {
            for (e, v) in arms {
                if let Some(t) = tails[e.from.0] {
                    *v = t;
                }
            }
        }
    }
}

/// Every value read behind the stretch, in program order; an effect whose result is read there counts as itself.
pub(super) fn escaping(m: &Module, region: &Region) -> Vec<ValueId> {
    let mut seen = vec![false; m.values.len()];
    let mut read = |v: ValueId| seen[v.index()] |= region.inside[v.index()];
    for (b, block) in m.blocks.iter().enumerate() {
        for &id in &block.instructions {
            let v = &m.values[id.index()];
            match &v.op {
                Op::Phi(_) if v.ty == Ty::Effect => {}
                Op::Phi(arms) => arms.iter().filter(|a| !region.leaves_inside(a.0.from.0)).for_each(|a| read(a.1)),
                Op::DescriptorPhi(arms) => arms.iter().for_each(|(e, a)| {
                    if let DescriptorArm::Bound(a) = a
                        && !region.leaves_inside(e.from.0)
                    {
                        read(*a);
                    }
                }),
                _ if region.inside[id.index()] => {}
                Op::Loaded(e) => read(e.0),
                op => {
                    op.for_each_operand(|o| {
                        if m.values[o.index()].ty != Ty::Effect {
                            read(o);
                        }
                    });
                    if let Some(ExecMask(g)) = v.guard {
                        read(g);
                    }
                }
            }
        }
        match block.terminator {
            Terminator::If { condition: c, .. } | Terminator::Switch { selector: c, .. } if !region.leaves_inside(b) => read(c),
            _ => {}
        }
    }
    let placed = region.order.iter().copied();
    placed.filter(|v| seen[v.index()]).collect()
}

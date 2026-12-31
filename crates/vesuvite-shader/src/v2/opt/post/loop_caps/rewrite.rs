use super::PASS_NAME;
use super::super::alloc_value;
use crate::v2::cfg::{Block, BlockId, Edge, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{Phase, Refusal, V2Error};
use crate::v2::host::{HostModule, SliceOwner};
use crate::v2::ir::{BoolOp, EffectId, FxMap, HostOp, Module, Op, Ty, Value, ValueId};

pub(super) fn push_val(host: &mut HostModule, offset: usize, ty: Ty, op: Op) -> ValueId {
    alloc_value(host, Value { offset, ty, op, guard: None }, SliceOwner::Shared)
}

pub(super) fn refuse_at(offset: u32, obligation: &'static str) -> V2Error {
    V2Error::Refused(Refusal { phase: Phase::Wave, pass: Some(PASS_NAME), offset: Some(offset as usize), obligation })
}
pub(super) fn ensure_u32_const(host: &mut HostModule, cache: &mut FxMap<u64, ValueId>, bits: u64) -> ValueId {
    if let Some(&id) = cache.get(&bits) { return id; }
    let entry = host.module.entry;
    if let Some(&existing) = host.module.blocks[entry.0].instructions.iter().find(|&&id| {
        let v = &host.module.values[id.index()];
        v.ty == Ty::U32 && v.op == Op::Bits(bits) && v.guard.is_none()
            && host.origin_of(id).is_none_or(|o| o.owner == SliceOwner::Shared)
    }) {
        cache.insert(bits, existing);
        return existing;
    }
    let id = push_val(host, 0, Ty::U32, Op::Bits(bits));
    let pos = host.module.blocks[entry.0].instructions.iter().take_while(|&&v| {
        matches!(host.module.values[v.index()].op, Op::Phi(_) | Op::DescriptorPhi(_) | Op::EntryExec | Op::EntryEffect)
    }).count();
    host.module.blocks[entry.0].instructions.insert(pos, id);
    cache.insert(bits, id);
    id
}

pub(super) fn leading_phi_count(m: &Module, block: BlockId) -> usize {
    m.blocks[block.0].instructions.iter().take_while(|&&id| matches!(m.values[id.index()].op, Op::Phi(_) | Op::DescriptorPhi(_))).count()
}

pub(super) fn entry_effect(m: &Module, block: BlockId) -> Option<ValueId> {
    m.blocks[block.0].instructions.iter().copied().find(|&id| m.values[id.index()].ty == Ty::Effect)
}

fn tail_effect(m: &Module, block: BlockId) -> Option<ValueId> {
    m.blocks[block.0].instructions.iter().rev().copied().find(|&id| m.values[id.index()].ty == Ty::Effect)
}

pub(super) fn steer_exit(host: &mut HostModule, blk: BlockId, leave_yes: bool, hit: ValueId, off: usize) {
    let Terminator::If { condition: orig_cond, .. } = host.module.blocks[blk.0].terminator else { return };
    let new_cond = if leave_yes {
        let id = push_val(host, off, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: orig_cond, rhs: Some(hit) }));
        host.module.blocks[blk.0].instructions.push(id);
        id
    } else {
        let stay = push_val(host, off, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: hit, rhs: None }));
        let id = push_val(host, off, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: orig_cond, rhs: Some(stay) }));
        host.module.blocks[blk.0].instructions.extend([stay, id]);
        id
    };
    if let Terminator::If { condition, .. } = &mut host.module.blocks[blk.0].terminator {
        *condition = new_cond;
    }
}

fn rewire_edge_phis(m: &mut Module, target: BlockId, old_from: BlockId, old_succ: Option<usize>, new_from: BlockId, new_eff: ValueId) {
    for idx in 0..leading_phi_count(m, target) {
        let id = m.blocks[target.0].instructions[idx];
        let v = &mut m.values[id.index()];
        let is_eff = v.ty == Ty::Effect;
        match &mut v.op {
            Op::Phi(arms) => for (edge, arg) in arms {
                if edge.from == old_from && old_succ.is_none_or(|s| edge.successor == s) {
                    edge.from = new_from;
                    if is_eff { *arg = new_eff; }
                }
            },
            Op::DescriptorPhi(arms) => for (edge, _) in arms {
                if edge.from == old_from && old_succ.is_none_or(|s| edge.successor == s) { edge.from = new_from; }
            },
            _ => break,
        }
    }
}

/// Returns the block that took over the header's terminator, and whether the header's other code moved there too.
pub(super) fn insert_report_diamond(
    host: &mut HostModule, header: BlockId, hit: ValueId, slot: u32, offset: u32, split_at: usize,
) -> Result<(BlockId, bool), V2Error> {
    let (off, base) = (offset as usize, host.module.blocks.len());
    let (rh, rb, re, rm) = (BlockId(base), BlockId(base + 1), BlockId(base + 2), BlockId(base + 3));
    let (hdr_in, exec, rest, merge_term, jump_to, split_branch) = match host.module.blocks[header.0].terminator.clone() {
        Terminator::Jump(orig) => {
            let hdr_tail = tail_effect(&host.module, header).ok_or_else(|| refuse_at(offset, "loop report requires an effect chain"))?;
            (hdr_tail, orig.exec, Vec::new(), Terminator::Jump(orig), Some(orig.to), None)
        }
        Terminator::If { condition, yes, no } => {
            let hdr_entry = entry_effect(&host.module, header).ok_or_else(|| refuse_at(offset, "loop report requires an effect chain"))?;
            let exec = host.module.blocks[header.0].exec;
            let rest = host.module.blocks[header.0].instructions.split_off(split_at);
            (hdr_entry, exec, rest, Terminator::If { condition, yes, no }, None, Some((yes.to, no.to)))
        }
        _ => return Err(refuse_at(offset, "unsupported loop header terminator for loop report")),
    };
    let hdr_eff = push_val(host, off, Ty::Effect, Op::Phi(vec![(EdgeId { from: header, successor: 0 }, hdr_in)]));
    let body_eff = push_val(host, off, Ty::Effect, Op::Phi(vec![(EdgeId { from: rh, successor: 0 }, hdr_eff)]));
    let rep = push_val(host, off, Ty::Effect, Op::Host(HostOp::LoopReport { after: EffectId(body_eff), slot, offset }));
    let else_eff = push_val(host, off, Ty::Effect, Op::Phi(vec![(EdgeId { from: rh, successor: 1 }, hdr_eff)]));
    let merge_eff = push_val(host, off, Ty::Effect, Op::Phi(vec![(EdgeId { from: rb, successor: 0 }, rep), (EdgeId { from: re, successor: 0 }, else_eff)]));
    let mut merge_tail = merge_eff;
    for &inst in &rest {
        if host.module.values[inst.index()].ty == Ty::Effect {
            if merge_tail == merge_eff {
                host.module.for_each_value_use_mut(inst, |_, u| { if *u == hdr_in { *u = merge_eff; } });
            }
            merge_tail = inst;
        }
    }
    let mut merge_insts = Vec::with_capacity(1 + rest.len());
    merge_insts.push(merge_eff);
    merge_insts.extend(rest);
    host.module.blocks.extend([
        Block::new(exec, vec![hdr_eff], Terminator::If { condition: hit, yes: Edge { to: rb, exec }, no: Edge { to: re, exec } }),
        Block::new(exec, vec![body_eff, rep], Terminator::Jump(Edge { to: rm, exec })),
        Block::new(exec, vec![else_eff], Terminator::Jump(Edge { to: rm, exec })),
        Block::new(exec, merge_insts, merge_term),
    ]);
    host.module.blocks[header.0].terminator = Terminator::Jump(Edge { to: rh, exec });
    match (jump_to, split_branch) {
        (Some(to), None) => rewire_edge_phis(&mut host.module, to, header, Some(0), rm, merge_tail),
        (_, Some((yes_to, no_to))) => {
            rewire_edge_phis(&mut host.module, yes_to, header, None, rm, merge_tail);
            if no_to != yes_to { rewire_edge_phis(&mut host.module, no_to, header, None, rm, merge_tail); }
        }
        _ => {}
    }
    let mut report_if = Some(StructuredNode::If {
        header: rh, yes: vec![StructuredNode::Block(rb)], no: vec![StructuredNode::Block(re)], merge: rm,
    });
    patch_loop_region(&mut host.module.regions, header, &mut report_if, rm, split_branch);
    Ok((rm, split_branch.is_some()))
}

fn node_entry_block(node: &StructuredNode) -> BlockId {
    match node {
        StructuredNode::Block(b) | StructuredNode::Break(b) | StructuredNode::Continue(b)
        | StructuredNode::Return(b) | StructuredNode::If { header: b, .. }
        | StructuredNode::Loop { header: b, .. } | StructuredNode::Switch { header: b, .. } => *b,
    }
}

fn patch_loop_region(
    nodes: &mut [StructuredNode], target: BlockId, report_if: &mut Option<StructuredNode>,
    rm: BlockId, split_branch: Option<(BlockId, BlockId)>,
) -> bool {
    for node in nodes {
        match node {
            StructuredNode::Loop { header, body, exit, continuing, .. } if *header == target => {
                let if_node = report_if.take().unwrap();
                match split_branch {
                    None => { body.splice(0..0, [if_node, StructuredNode::Block(rm)]); }
                    Some(_) if *continuing == target => { *continuing = rm; body.splice(0..0, [if_node, StructuredNode::Continue(rm)]); }
                    Some((yes_to, no_to)) => {
                        let first = body.first().map(node_entry_block);
                        let merge_node = if first == Some(yes_to) && yes_to != no_to {
                            StructuredNode::If { header: rm, yes: Vec::new(), no: std::mem::take(exit), merge: yes_to }
                        } else if first == Some(no_to) && yes_to != no_to {
                            StructuredNode::If { header: rm, yes: std::mem::take(exit), no: Vec::new(), merge: no_to }
                        } else {
                            StructuredNode::Block(rm)
                        };
                        body.splice(0..0, [if_node, merge_node]);
                    }
                }
                return true;
            }
            StructuredNode::If { yes, no, .. } => {
                if patch_loop_region(yes, target, report_if, rm, split_branch)
                    || patch_loop_region(no, target, report_if, rm, split_branch) { return true; }
            }
            StructuredNode::Switch { arms, .. } => {
                if arms.iter_mut().any(|a| patch_loop_region(a, target, report_if, rm, split_branch)) { return true; }
            }
            StructuredNode::Loop { body, exit, continuing, .. } => {
                if patch_loop_region(body, target, report_if, rm, split_branch)
                    || patch_loop_region(exit, target, report_if, rm, split_branch)
                {
                    if *continuing == target { *continuing = rm; }
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

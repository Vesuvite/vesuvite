use crate::v2::cfg::{Block, BlockId, Edge, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::host::{
    BlockImage, BlockRemap, DescFlags, HalfOrigin, HostModule, LoweredRendezvousIf,
    LoweredRendezvousLoop, SliceOwner,
};
use crate::v2::ir::{EffectId, FxMap, HostOp, Module, Op, Ty, Value, ValueId};
use super::exchange_sites::leading_phi_count;

pub(super) struct BlockRemapTracker {
    initial_blocks: usize,
    current_blocks: usize,
    images: Vec<BlockImage>,
    loop_headers: FxMap<BlockId, BlockId>,
    edges: FxMap<EdgeId, EdgeId>,
    edges_from: FxMap<BlockId, Vec<EdgeId>>,
}

impl BlockRemapTracker {
    pub(super) fn new(initial_blocks: usize) -> Self {
        Self {
            initial_blocks,
            current_blocks: initial_blocks,
            images: Vec::new(),
            loop_headers: FxMap::default(),
            edges: FxMap::default(),
            edges_from: FxMap::default(),
        }
    }

    pub(super) fn grow_to(&mut self, new_total: usize) {
        debug_assert!(new_total >= self.current_blocks);
        self.current_blocks = new_total;
    }

    fn ensure_materialized(&mut self) {
        if self.images.is_empty() {
            self.images = (0..self.initial_blocks).map(|i| BlockImage::Kept(BlockId(i))).collect();
        }
    }

    fn entry_of(&self, g: usize) -> Option<BlockId> {
        if self.images.is_empty() {
            return (g < self.initial_blocks).then_some(BlockId(g));
        }
        match self.images.get(g).copied()? {
            BlockImage::Kept(n) | BlockImage::Split { entry: n, .. } => Some(n),
            BlockImage::Dropped => None,
        }
    }

    pub(super) fn record_split(&mut self, orig: BlockId, tail: BlockId, new_total: usize) {
        self.record_split_edges(orig, tail, new_total, &[]);
    }

    fn record_split_edges(
        &mut self,
        orig: BlockId,
        tail: BlockId,
        new_total: usize,
        edges: &[(usize, EdgeId)],
    ) {
        if orig == tail {
            self.grow_to(new_total);
            return;
        }
        debug_assert!(new_total >= self.current_blocks && tail.0 < new_total);
        self.current_blocks = new_total;
        self.ensure_materialized();
        let move_edge = |successor| {
            edges.iter().find(|&&(s, _)| s == successor)
                .map_or(EdgeId { from: tail, successor }, |&(_, e)| e)
        };
        if let Some(original_edges) = self.edges_from.remove(&orig) {
            for original in original_edges {
                let edge = self.edges.get_mut(&original).expect("tracked edge exists");
                *edge = move_edge(edge.successor);
                self.edges_from.entry(edge.from).or_default().push(original);
            }
        }
        for (i, img) in self.images.iter_mut().enumerate() {
            match *img {
                BlockImage::Kept(b) if b == orig => {
                    *img = BlockImage::Split { entry: orig, exit: tail };
                }
                BlockImage::Split { entry, exit } if exit == orig => {
                    *img = BlockImage::Split { entry, exit: tail };
                }
                _ => continue,
            }
            for &(successor, edge) in edges {
                let original = EdgeId { from: BlockId(i), successor };
                if let std::collections::hash_map::Entry::Vacant(slot) = self.edges.entry(original) {
                    slot.insert(edge);
                    self.edges_from.entry(edge.from).or_default().push(original);
                }
            }
        }
    }

    pub(super) fn record_split_moving_loop_header(
        &mut self,
        orig: BlockId,
        tail: BlockId,
        new_total: usize,
    ) {
        if orig == tail {
            self.grow_to(new_total);
            return;
        }
        self.record_split(orig, tail, new_total);
        for g in 0..self.initial_blocks {
            let gb = BlockId(g);
            if let Some(h) = self.loop_headers.get_mut(&gb) {
                if *h == orig {
                    *h = tail;
                }
            } else if self.entry_of(g) == Some(orig) {
                self.loop_headers.insert(gb, tail);
            }
        }
    }

    pub(super) fn finish(self, final_blocks: usize) -> BlockRemap {
        debug_assert!(final_blocks >= self.current_blocks);
        if self.images.is_empty() && self.loop_headers.is_empty() {
            return if final_blocks == self.initial_blocks {
                BlockRemap::identity(self.initial_blocks)
            } else {
                BlockRemap::grown(self.initial_blocks, final_blocks)
            };
        }
        let remap = if self.images.is_empty() {
            BlockRemap::grown(self.initial_blocks, final_blocks)
        } else {
            BlockRemap::from_images(self.images, final_blocks)
        };
        let remap = self.loop_headers
            .into_iter()
            .fold(remap, |r, (old_h, new_h)| r.with_loop_header(old_h, new_h));
        self.edges.into_iter().fold(remap, |r, (old, new)| r.with_edge(old, new))
    }
}

pub(super) fn rewrite_phi_predecessors(m: &mut Module, old_from: BlockId, new_from: BlockId, term: &Terminator) {
    let succs: Vec<usize> = term.edges().map(|e| e.to.0).collect();
    for s in succs {
        for idx in 0..m.blocks[s].instructions.len() {
            let id = m.blocks[s].instructions[idx];
            match &mut m.values[id.index()].op {
                Op::Phi(arms) => for (e, _) in arms { if e.from == old_from { e.from = new_from; } }
                Op::DescriptorPhi(arms) => for (e, _) in arms { if e.from == old_from { e.from = new_from; } }
                _ => {}
            }
        }
    }
}

fn rewrite_edge_phis_in(
    m: &mut Module,
    target: BlockId,
    old_from: BlockId,
    old_succ: Option<usize>,
    new_from: BlockId,
    new_succ: Option<usize>,
    new_eff: Option<ValueId>,
) {
    for idx in 0..m.blocks[target.0].instructions.len() {
        let id = m.blocks[target.0].instructions[idx];
        let is_eff = m.values[id.index()].ty == Ty::Effect;
        match &mut m.values[id.index()].op {
            Op::Phi(arms) => {
                for (e, arg) in arms {
                    if e.from == old_from && old_succ.is_none_or(|s| e.successor == s) {
                        e.from = new_from;
                        if let Some(ns) = new_succ { e.successor = ns; }
                        if is_eff && let Some(eff) = new_eff { *arg = eff; }
                    }
                }
            }
            Op::DescriptorPhi(arms) => {
                for (e, _) in arms {
                    if e.from == old_from && old_succ.is_none_or(|s| e.successor == s) {
                        e.from = new_from;
                        if let Some(ns) = new_succ { e.successor = ns; }
                    }
                }
            }
            _ => {}
        }
    }
}

pub(super) fn rewrite_effect_after(op: &mut Op, expected: ValueId, replacement: ValueId) -> bool {
    match op {
        Op::Mem(a) if a.after.0 == expected => { a.after = EffectId(replacement); true }
        Op::Io(io) if io.after.0 == expected => { io.after = EffectId(replacement); true }
        Op::Host(
            HostOp::WorkgroupBarrier { after, .. }
            | HostOp::LeaderBroadcastStore { after, .. }
            | HostOp::LoopReport { after, .. },
        ) if after.0 == expected => { *after = EffectId(replacement); true }
        _ => false,
    }
}

pub(super) fn patch_succ_effect_phis(m: &mut Module, block: BlockId, old_eff: ValueId, new_eff: ValueId) {
    let edges: Vec<(usize, BlockId)> = m.blocks[block.0].terminator.edges().enumerate().map(|(s, e)| (s, e.to)).collect();
    for (successor, to) in edges {
        let edge = EdgeId { from: block, successor };
        for idx in 0..m.blocks[to.0].instructions.len() {
            let id = m.blocks[to.0].instructions[idx];
            if m.values[id.index()].ty != Ty::Effect { continue; }
            if let Op::Phi(arms) = &mut m.values[id.index()].op {
                for (e, arg) in arms.iter_mut() {
                    if *e == edge && *arg == old_eff { *arg = new_eff; }
                }
            }
            break;
        }
    }
}

fn patch_next_effect_or_succ_phis(m: &mut Module, block: BlockId, start: usize, old_eff: ValueId, new_eff: ValueId) {
    for idx in start..m.blocks[block.0].instructions.len() {
        let id = m.blocks[block.0].instructions[idx];
        if id == new_eff || m.values[id.index()].ty != Ty::Effect { continue; }
        if rewrite_effect_after(&mut m.values[id.index()].op, old_eff, new_eff) { return; }
        break;
    }
    patch_succ_effect_phis(m, block, old_eff, new_eff);
}

pub(super) fn ensure_not_loop_header_with_break(
    m: &mut Module,
    block: BlockId,
    blocks: Option<&mut BlockRemapTracker>,
) -> Result<(BlockId, Vec<BlockId>), V2Error> {
    enum SplitKind {
        Plain,
        Branch,
        DirectExit { brk: BlockId, leave_yes: bool, merge: BlockId, stay_blk: Option<BlockId> },
    }
    fn loop_info(nodes: &[StructuredNode], target: BlockId) -> Option<(BlockId, BlockId, bool)> {
        for node in nodes {
            match node {
                StructuredNode::Loop { header, exit, continuing, merge, .. } if *header == target => {
                    return Some((*merge, *continuing, exit.is_empty()));
                }
                StructuredNode::If { yes, no, .. } => {
                    if let Some(r) = loop_info(yes, target).or_else(|| loop_info(no, target)) { return Some(r); }
                }
                StructuredNode::Switch { arms, .. } => {
                    if let Some(r) = arms.iter().find_map(|a| loop_info(a, target)) { return Some(r); }
                }
                StructuredNode::Loop { body, exit, .. } => {
                    if let Some(r) = loop_info(body, target).or_else(|| loop_info(exit, target)) { return Some(r); }
                }
                _ => {}
            }
        }
        None
    }
    fn split_in_regions(nodes: &mut [StructuredNode], target: BlockId, bridge: BlockId, kind: &SplitKind) -> bool {
        for node in nodes {
            match node {
                StructuredNode::Loop { header, body, exit, continuing, merge } if *header == target => {
                    if *continuing == target {
                        *continuing = match *kind {
                            SplitKind::DirectExit { stay_blk, .. } => stay_blk.unwrap_or(bridge),
                            SplitKind::Branch | SplitKind::Plain => bridge,
                        };
                    }
                    match *kind {
                        SplitKind::DirectExit { brk, leave_yes, merge: if_merge, stay_blk } => {
                            let (yes, no) = if leave_yes {
                                (vec![StructuredNode::Break(brk)], Vec::new())
                            } else {
                                (Vec::new(), vec![StructuredNode::Break(brk)])
                            };
                            if let Some(stay_merge) = stay_blk {
                                body.insert(0, StructuredNode::Block(stay_merge));
                            }
                            body.insert(0, StructuredNode::If { header: bridge, yes, no, merge: if_merge });
                        }
                        SplitKind::Branch => {
                            let (yes, no) = (std::mem::take(body), std::mem::take(exit));
                            body.push(StructuredNode::If { header: bridge, yes, no, merge: *merge });
                        }
                        SplitKind::Plain => body.insert(0, StructuredNode::Block(bridge)),
                    }
                    return true;
                }
                StructuredNode::If { yes, no, .. } => {
                    if split_in_regions(yes, target, bridge, kind) || split_in_regions(no, target, bridge, kind) { return true; }
                }
                StructuredNode::Switch { arms, .. } => {
                    if arms.iter_mut().any(|a| split_in_regions(a, target, bridge, kind)) { return true; }
                }
                StructuredNode::Loop { body, exit, .. } => {
                    if split_in_regions(body, target, bridge, kind) || split_in_regions(exit, target, bridge, kind) { return true; }
                }
                _ => {}
            }
        }
        false
    }
    let Some((loop_merge, loop_continuing, exit_empty)) = loop_info(&m.regions, block) else {
        return Ok((block, Vec::new()));
    };
    let phi_count = leading_phi_count(m, block);
    let exec = m.blocks[block.0].exec;
    let bridge = BlockId(m.blocks.len());
    let rest_insts = m.blocks[block.0].instructions.split_off(phi_count);
    let old_term = std::mem::replace(&mut m.blocks[block.0].terminator, Terminator::Jump(Edge { to: bridge, exec }));
    let hdr_eff = m.blocks[block.0].instructions.iter().copied()
        .find(|&id| m.values[id.index()].ty == Ty::Effect);
    let direct_exit = match &old_term {
        &Terminator::If { condition, yes, no } if exit_empty && no.to == loop_merge && yes.to != loop_merge => {
            Some((condition, false, no, yes))
        }
        &Terminator::If { condition, yes, no } if exit_empty && yes.to == loop_merge && no.to != loop_merge => {
            Some((condition, true, yes, no))
        }
        _ => None,
    };
    let (bridge_term, brk_out, kind) = if let Some((condition, leave_yes, exit_edge, stay_edge)) = direct_exit {
        let brk = BlockId(bridge.0 + 1);
        let stay_blk = (stay_edge.to == loop_continuing).then_some(BlockId(brk.0 + 1));
        let to_brk = Edge { to: brk, exec: exit_edge.exec };
        let to_stay = match stay_blk {
            Some(stay_merge) => Edge { to: stay_merge, exec: stay_edge.exec },
            None => stay_edge,
        };
        let term = if leave_yes {
            Terminator::If { condition, yes: to_brk, no: to_stay }
        } else {
            Terminator::If { condition, yes: to_stay, no: to_brk }
        };
        let if_merge = stay_blk.unwrap_or(stay_edge.to);
        (
            term,
            Some((brk, leave_yes, exit_edge, stay_edge, stay_blk)),
            SplitKind::DirectExit { brk, leave_yes, merge: if_merge, stay_blk },
        )
    } else {
        let kind = if matches!(old_term, Terminator::If { .. } | Terminator::Switch { .. }) {
            SplitKind::Branch
        } else {
            SplitKind::Plain
        };
        (old_term, None, kind)
    };
    m.blocks.push(Block::new(exec, rest_insts, bridge_term));
    let bridge_eff = hdr_eff.map(|he| {
        let id = ValueId(m.values.len() as u32);
        let offset = m.values[he.index()].offset;
        m.values.push(Value { offset, ty: Ty::Effect, op: Op::Phi(vec![(EdgeId { from: block, successor: 0 }, he)]), guard: None });
        m.blocks[bridge.0].instructions.insert(0, id);
        id
    });
    if let (Some(he), Some(be)) = (hdr_eff, bridge_eff) {
        for idx in 1..m.blocks[bridge.0].instructions.len() {
            let id = m.blocks[bridge.0].instructions[idx];
            if m.values[id.index()].ty != Ty::Effect { continue; }
            rewrite_effect_after(&mut m.values[id.index()].op, he, be);
            break;
        }
    }
    let bridge_tail_eff = m.blocks[bridge.0].instructions.iter().rev().copied()
        .find(|&id| m.values[id.index()].ty == Ty::Effect);
    let mut added = vec![bridge];
    if let Some((brk, leave_yes, exit_edge, stay_edge, stay_blk)) = brk_out {
        let exit_succ = usize::from(!leave_yes);
        let stay_succ = usize::from(leave_yes);
        let mut brk_insts = Vec::new();
        let brk_eff = bridge_tail_eff.map(|tail| {
            let id = ValueId(m.values.len() as u32);
            let offset = m.values[tail.index()].offset;
            m.values.push(Value { offset, ty: Ty::Effect, op: Op::Phi(vec![(EdgeId { from: bridge, successor: exit_succ }, tail)]), guard: None });
            brk_insts.push(id);
            id
        });
        debug_assert_eq!(m.blocks.len(), brk.0);
        m.blocks.push(Block::new(exit_edge.exec, brk_insts, Terminator::Break(exit_edge)));
        added.push(brk);
        if let Some(stay_merge) = stay_blk {
            let mut stay_insts = Vec::new();
            let stay_eff = bridge_tail_eff.map(|tail| {
                let id = ValueId(m.values.len() as u32);
                let offset = m.values[tail.index()].offset;
                m.values.push(Value { offset, ty: Ty::Effect, op: Op::Phi(vec![(EdgeId { from: bridge, successor: stay_succ }, tail)]), guard: None });
                stay_insts.push(id);
                id
            });
            debug_assert_eq!(m.blocks.len(), stay_merge.0);
            m.blocks.push(Block::new(stay_edge.exec, stay_insts, Terminator::Jump(stay_edge)));
            added.push(stay_merge);
            rewrite_edge_phis_in(m, stay_edge.to, block, Some(stay_succ), stay_merge, Some(0), stay_eff);
        } else {
            rewrite_edge_phis_in(m, stay_edge.to, block, Some(stay_succ), bridge, None, bridge_tail_eff);
        }
        rewrite_edge_phis_in(m, exit_edge.to, block, Some(exit_succ), brk, Some(0), brk_eff);
    } else {
        let term_clone = m.blocks[bridge.0].terminator.clone();
        rewrite_phi_predecessors(m, block, bridge, &term_clone);
        if let (Some(he), Some(be)) = (hdr_eff, bridge_eff) && bridge_tail_eff == Some(be) {
            patch_next_effect_or_succ_phis(m, bridge, 1, he, be);
        }
    }
    if !split_in_regions(&mut m.regions, block, bridge, &kind) {
        return Err(refuse(Phase::Wave, "loop header missing from structured regions"));
    }
    if let Some(blocks) = blocks {
        if let Some((brk, leave_yes, _, _, stay_blk)) = brk_out {
            let exit_succ = usize::from(!leave_yes);
            let stay_succ = usize::from(leave_yes);
            let stay = stay_blk.map_or(
                EdgeId { from: bridge, successor: stay_succ },
                |from| EdgeId { from, successor: 0 },
            );
            blocks.record_split_edges(block, bridge, m.blocks.len(), &[
                (exit_succ, EdgeId { from: brk, successor: 0 }),
                (stay_succ, stay),
            ]);
        } else {
            blocks.record_split(block, bridge, m.blocks.len());
        }
    }
    Ok((bridge, added))
}

pub(super) fn ensure_not_loop_header_host(
    host: &mut HostModule,
    block: BlockId,
    blocks: Option<&mut BlockRemapTracker>,
) -> Result<BlockId, V2Error> {
    let before_vals = host.module.values.len();
    let (bridge, added) = ensure_not_loop_header_with_break(&mut host.module, block, blocks)?;
    if bridge == block { return Ok(block); }
    for _ in before_vals..host.module.values.len() {
        if !host.half_origin.is_empty() {
            host.half_origin.push(HalfOrigin { guest: None, owner: SliceOwner::Shared });
        }
        if !host.mem_meta.desc_repr.is_empty() {
            host.mem_meta.desc_repr.push(None);
        }
        if !host.mem_meta.desc_flags.is_empty() {
            host.mem_meta.desc_flags.push(DescFlags::NONE);
        }
    }
    note_host_block_split(host, block, &added, bridge, None);
    Ok(bridge)
}

pub(super) fn split_host_block_at(host: &mut HostModule, pre: BlockId, anchor_pos: usize) -> BlockId {
    let tail_insts = host.module.blocks[pre.0].instructions.split_off(anchor_pos + 1);
    host.module.blocks[pre.0].instructions.pop();
    let blk_exec = host.module.blocks[pre.0].exec;
    let orig_term = std::mem::replace(&mut host.module.blocks[pre.0].terminator, Terminator::Return);
    let merge = BlockId(host.module.blocks.len());
    rewrite_phi_predecessors(&mut host.module, pre, merge, &orig_term);
    host.module.blocks.push(Block::new(blk_exec, tail_insts, orig_term));
    merge
}

pub(super) fn note_rendezvous_split(
    lowered_rendezvous: &mut [LoweredRendezvousIf],
    lowered_rendezvous_loops: &mut [LoweredRendezvousLoop],
    orig: BlockId,
    added: &[BlockId],
    tail: BlockId,
) {
    let moved = |b: &mut BlockId| {
        if *b == orig {
            *b = tail;
        }
    };
    for r in lowered_rendezvous {
        moved(&mut r.header);
        if let Some(ay) = r.after_yes.as_mut() {
            moved(ay);
        }
        if r.yes_blocks.contains(&orig) {
            r.yes_blocks.extend_from_slice(added);
        }
        if r.no_blocks.contains(&orig) {
            r.no_blocks.extend_from_slice(added);
        }
    }
    for rl in lowered_rendezvous_loops {
        moved(&mut rl.continuing);
        if rl.blocks.contains(&orig) {
            rl.blocks.extend_from_slice(added);
        }
        for (brk, _) in &mut rl.breaks {
            moved(brk);
        }
        for (header, _) in &mut rl.merge_overrides {
            moved(header);
        }
    }
}

// Rehome HostModule block metadata after `orig`'s tail and terminator move to `tail` via `added`.
pub(super) fn note_host_block_split(
    host: &mut HostModule,
    orig: BlockId,
    added: &[BlockId],
    tail: BlockId,
    blocks: Option<&mut BlockRemapTracker>,
) {
    note_rendezvous_split(
        &mut host.lowered_rendezvous,
        &mut host.lowered_rendezvous_loops,
        orig,
        added,
        tail,
    );
    let moved = |b: &mut BlockId| {
        if *b == orig {
            *b = tail;
        }
    };
    for s in &mut host.lowered_serial_stores {
        moved(&mut s.pre);
        if let Some(body) = s.body.as_mut() {
            moved(body);
        }
        if let Some(cont) = s.continuing.as_mut() {
            moved(cont);
        }
    }
    for a in &mut host.lowered_serial_atomics {
        moved(&mut a.pre);
        moved(&mut a.body);
        moved(&mut a.continuing);
    }
    if let Some(blocks) = blocks {
        blocks.record_split(orig, tail, host.module.blocks.len());
    }
}

pub(super) fn splice_serial_node_in_regions(
    nodes: &mut Vec<StructuredNode>,
    pre: BlockId,
    serial_node: StructuredNode,
    merge: BlockId,
) -> bool {
    let mut i = 0;
    while i < nodes.len() {
        let hit = match &nodes[i] {
            StructuredNode::Block(b) | StructuredNode::Return(b) | StructuredNode::Break(b) | StructuredNode::Continue(b) => *b == pre,
            StructuredNode::If { header, .. } | StructuredNode::Switch { header, .. } => *header == pre,
            StructuredNode::Loop { .. } => false,
        };
        if hit {
            match &mut nodes[i] {
                StructuredNode::Block(b) | StructuredNode::Return(b) | StructuredNode::Break(b) | StructuredNode::Continue(b) => *b = merge,
                StructuredNode::If { header, .. } | StructuredNode::Switch { header, .. } => *header = merge,
                StructuredNode::Loop { .. } => unreachable!(),
            }
            nodes.insert(i, serial_node);
            nodes.insert(i, StructuredNode::Block(pre));
            return true;
        }
        match &mut nodes[i] {
            StructuredNode::If { yes, no, .. } => {
                if splice_serial_node_in_regions(yes, pre, serial_node.clone(), merge)
                    || splice_serial_node_in_regions(no, pre, serial_node.clone(), merge)
                {
                    return true;
                }
            }
            StructuredNode::Switch { arms, .. } => {
                if arms.iter_mut().any(|a| splice_serial_node_in_regions(a, pre, serial_node.clone(), merge)) { return true; }
            }
            StructuredNode::Loop { body, exit, continuing, .. } => {
                if *continuing == pre { *continuing = merge; }
                if splice_serial_node_in_regions(body, pre, serial_node.clone(), merge)
                    || splice_serial_node_in_regions(exit, pre, serial_node.clone(), merge)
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

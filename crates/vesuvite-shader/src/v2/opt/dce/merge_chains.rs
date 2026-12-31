use super::super::super::cfg::{BlockId, EdgeId, StructuredNode, Terminator};
use super::super::super::contracts::V2Error;
use super::super::super::ir::{MaskOp, Module, Op, Ty};
use super::super::{Dirty, Forward, value_dirty_domain};

/// Fold each block into the sole predecessor that jumps to it and directly precedes it in its region sequence,
/// then drop the emptied blocks. A lane op moves only between blocks of one EXEC (it reads its block's);
/// a block holding a descriptor phi, or whose successors' descriptor phis name its edges, stays. Returns each old
/// block's new index (a merged block maps to the block that absorbed it), or `None` when nothing merged.
pub(in crate::v2::opt) fn merge_chains(m: &mut Module) -> Result<Option<Vec<usize>>, V2Error> {
    Ok(merge_chains_tracked(m)?.map(|(remap, _)| remap))
}

pub(in crate::v2::opt) fn merge_chains_tracked(m: &mut Module) -> Result<Option<(Vec<usize>, Dirty)>, V2Error> {
    let n = m.blocks.len();
    if n <= 1 {
        return Ok(None);
    }
    let mut preds = vec![0usize; n];
    for blk in &m.blocks {
        for e in blk.terminator.edges() {
            preds[e.to.0] += 1;
        }
    }
    let mut pinned = vec![false; n];
    pinned[m.entry.0] = true;
    pin_region_targets(&m.regions, &mut pinned);
    let mut regions = std::mem::take(&mut m.regions);
    let mut chain = Chain {
        preds,
        pinned,
        into: (0..n).collect(),
        fwd: Forward::new(m.values.len()),
        dead: Vec::new(),
        dirty: Dirty::NONE,
        non_effect_fwd: false,
    };
    let merged = chain.walk(m, &mut regions);
    m.regions = regions;
    if !merged {
        return Ok(None);
    }
    if chain.non_effect_fwd {
        chain.dirty.set(chain.fwd.apply_tracked(m));
    } else {
        chain.fwd.apply(m);
    }
    if !chain.dead.is_empty() {
        super::super::remove(m, &chain.dead)?;
    }
    Ok(Some((compact(m, &chain.into), chain.dirty)))
}

/// Remove every block merged away (`into[b] != b`) and renumber block references; returns the old → new map.
pub(in crate::v2::opt) fn compact(m: &mut Module, into: &[usize]) -> Vec<usize> {
    let mut kept = vec![usize::MAX; into.len()];
    let mut next = 0;
    for (b, &to) in into.iter().enumerate() {
        if to == b {
            kept[b] = next;
            next += 1;
        }
    }
    let remap: Vec<usize> = (0..into.len())
        .map(|mut b| {
            while into[b] != b {
                b = into[b];
            }
            kept[b]
        })
        .collect();
    let at = |b: BlockId| BlockId(remap[b.0]);
    let blocks = std::mem::take(&mut m.blocks);
    m.blocks = blocks.into_iter().enumerate().filter(|&(b, _)| into[b] == b).map(|(_, blk)| blk).collect();
    for blk in &mut m.blocks {
        match &mut blk.terminator {
            Terminator::Jump(e) | Terminator::Break(e) | Terminator::Continue(e) => e.to = at(e.to),
            Terminator::If { yes, no, .. } => {
                yes.to = at(yes.to);
                no.to = at(no.to);
            }
            Terminator::Switch { default, cases, .. } => {
                default.to = at(default.to);
                for (_, e) in cases {
                    e.to = at(e.to);
                }
            }
            Terminator::Return => {}
        }
    }
    for v in &mut m.values {
        match &mut v.op {
            Op::Phi(arms) => arms.iter_mut().for_each(|(e, _)| e.from = at(e.from)),
            Op::DescriptorPhi(arms) => arms.iter_mut().for_each(|(e, _)| e.from = at(e.from)),
            _ => {}
        }
    }
    m.entry = at(m.entry);
    rename_regions(&mut m.regions, &at);
    remap
}

fn rename_regions(nodes: &mut [StructuredNode], at: &impl Fn(BlockId) -> BlockId) {
    for node in nodes {
        match node {
            StructuredNode::Block(b)
            | StructuredNode::Break(b)
            | StructuredNode::Continue(b)
            | StructuredNode::Return(b) => *b = at(*b),
            StructuredNode::If { header, yes, no, merge } => {
                *header = at(*header);
                *merge = at(*merge);
                rename_regions(yes, at);
                rename_regions(no, at);
            }
            StructuredNode::Switch { header, arms, merge } => {
                *header = at(*header);
                *merge = at(*merge);
                for a in arms {
                    rename_regions(a, at);
                }
            }
            StructuredNode::Loop { header, body, exit, continuing, merge } => {
                *header = at(*header);
                *continuing = at(*continuing);
                *merge = at(*merge);
                rename_regions(body, at);
                rename_regions(exit, at);
            }
        }
    }
}

/// Merge and continue targets keep their identity: region nodes name them.
fn pin_region_targets(nodes: &[StructuredNode], pinned: &mut [bool]) {
    for node in nodes {
        match node {
            StructuredNode::If { yes, no, merge, .. } => {
                pinned[merge.0] = true;
                pin_region_targets(yes, pinned);
                pin_region_targets(no, pinned);
            }
            StructuredNode::Switch { arms, merge, .. } => {
                pinned[merge.0] = true;
                for a in arms {
                    pin_region_targets(a, pinned);
                }
            }
            StructuredNode::Loop { header, body, exit, continuing, merge } => {
                for b in [header, continuing, merge] {
                    pinned[b.0] = true;
                }
                pin_region_targets(body, pinned);
                pin_region_targets(exit, pinned);
            }
            _ => {}
        }
    }
}

struct Chain {
    preds: Vec<usize>,
    pinned: Vec<bool>,
    /// The block each block was merged into; itself while it stays.
    into: Vec<usize>,
    fwd: Forward,
    dead: Vec<bool>,
    dirty: Dirty,
    non_effect_fwd: bool,
}

impl Chain {
    fn walk(&mut self, m: &mut Module, nodes: &mut Vec<StructuredNode>) -> bool {
        let mut merged = false;
        for node in nodes.iter_mut() {
            match node {
                StructuredNode::If { yes, no, .. } => {
                    merged |= self.walk(m, yes);
                    merged |= self.walk(m, no);
                }
                StructuredNode::Switch { arms, .. } => {
                    for a in arms {
                        merged |= self.walk(m, a);
                    }
                }
                StructuredNode::Loop { body, exit, .. } => {
                    merged |= self.walk(m, body);
                    merged |= self.walk(m, exit);
                }
                _ => {}
            }
        }
        let mut i = 0;
        while i + 1 < nodes.len() {
            let (StructuredNode::Block(a), Some(b)) = (&nodes[i], own_block(&nodes[i + 1])) else {
                i += 1;
                continue;
            };
            let a = a.0;
            if !self.joins(m, a, b) {
                i += 1;
                continue;
            }
            self.join(m, a, b);
            rename_own(&mut nodes[i + 1], BlockId(a));
            nodes.remove(i);
            merged = true;
        }
        merged
    }

    fn joins(&self, m: &Module, a: usize, b: usize) -> bool {
        let Terminator::Jump(e) = m.blocks[a].terminator else {
            return false;
        };
        if e.to.0 != b || a == b || self.preds[b] != 1 || self.pinned[b] {
            return false;
        }
        let same_exec = m.blocks[a].exec == m.blocks[b].exec;
        let movable = m.blocks[b].instructions.iter().all(|&id| match &m.values[id.index()].op {
            Op::Phi(_) => true,
            Op::DescriptorPhi(_) => false,
            Op::Lane(..) => same_exec,
            _ => true,
        });
        let named = m.blocks[b].terminator.edges().any(|e| {
            m.blocks[e.to.0]
                .instructions
                .iter()
                .take_while(|&&id| matches!(m.values[id.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)))
                .any(|&id| {
                    matches!(&m.values[id.index()].op,
                        Op::DescriptorPhi(arms) if arms.iter().any(|(edge, _)| edge.from.0 == b))
                })
        });
        movable && !named
    }

    fn join(&mut self, m: &mut Module, a: usize, b: usize) {
        let same_exec = m.blocks[a].exec == m.blocks[b].exec;
        let instructions = std::mem::take(&mut m.blocks[b].instructions);
        let terminator = std::mem::replace(&mut m.blocks[b].terminator, Terminator::Return);
        for id in instructions {
            let v = &m.values[id.index()];
            match &v.op {
                Op::Phi(arms) => {
                    if v.ty != Ty::Effect {
                        self.non_effect_fwd = true;
                        self.dirty.set(value_dirty_domain(v));
                    }
                    if let Some(&(_, arm)) = arms.first() {
                        self.fwd.set_strict(id, arm);
                    }
                    if self.dead.is_empty() {
                        self.dead.resize(m.values.len(), false);
                    }
                    self.dead[id.index()] = true;
                }
                _ => {
                    if !same_exec && matches!(v.op, Op::Mask(MaskOp::Any, _)) {
                        self.dirty.set(Dirty::MASKS);
                    }
                    m.blocks[a].instructions.push(id);
                }
            }
        }
        for (k, e) in terminator.edges().enumerate() {
            let old = EdgeId { from: BlockId(b), successor: k };
            let new = EdgeId { from: BlockId(a), successor: k };
            for &id in &m.blocks[e.to.0].instructions {
                match &mut m.values[id.index()].op {
                    Op::Phi(arms) => {
                        for (edge, _) in arms.iter_mut().filter(|(edge, _)| *edge == old) {
                            *edge = new;
                        }
                    }
                    Op::DescriptorPhi(_) => {}
                    _ => break,
                }
            }
        }
        m.blocks[a].terminator = terminator;
        self.into[b] = a;
    }
}

/// The block a region node is built around, for the node kinds a predecessor block can absorb.
fn own_block(node: &StructuredNode) -> Option<usize> {
    match node {
        StructuredNode::Block(b)
        | StructuredNode::Break(b)
        | StructuredNode::Continue(b)
        | StructuredNode::Return(b)
        | StructuredNode::If { header: b, .. }
        | StructuredNode::Switch { header: b, .. } => Some(b.0),
        StructuredNode::Loop { .. } => None,
    }
}

fn rename_own(node: &mut StructuredNode, to: BlockId) {
    match node {
        StructuredNode::Block(b)
        | StructuredNode::Break(b)
        | StructuredNode::Continue(b)
        | StructuredNode::Return(b)
        | StructuredNode::If { header: b, .. }
        | StructuredNode::Switch { header: b, .. } => *b = to,
        StructuredNode::Loop { .. } => {}
    }
}

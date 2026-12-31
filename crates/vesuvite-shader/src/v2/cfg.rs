use super::ir::{ExecMask, FxMap, Invalid, Module, Op, Ty, Value, ValueId};
use std::ops::Range;

mod dom;
#[cfg(test)]
pub(super) mod test_regions;
#[cfg(test)]
mod tests;

pub use dom::{Dominance, Graph, Loop, Loops, cyclic_sccs};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub usize);

/// Successor ordinal distinguishes parallel switch edges to the same block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EdgeId {
    pub from: BlockId,
    pub successor: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edge {
    pub to: BlockId,
    pub exec: ExecMask,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Terminator {
    Jump(Edge),
    If {
        condition: ValueId,
        yes: Edge,
        no: Edge,
    },
    Switch {
        selector: ValueId,
        default: Edge,
        cases: Vec<(u32, Edge)>,
    },
    Break(Edge),
    Continue(Edge),
    Return,
}

impl Terminator {
    pub fn edges(&self) -> impl Iterator<Item = Edge> + '_ {
        let mut first = None;
        let mut second = None;
        let mut rest = &[][..];
        match self {
            Self::Jump(e) | Self::Break(e) | Self::Continue(e) => first = Some(*e),
            Self::If { yes, no, .. } => {
                first = Some(*yes);
                second = Some(*no);
            }
            Self::Switch { default, cases, .. } => {
                first = Some(*default);
                rest = cases;
            }
            Self::Return => {}
        }
        first
            .into_iter()
            .chain(second)
            .chain(rest.iter().map(|(_, e)| *e))
    }

    /// Edges in successor order, mutable.
    pub fn edges_mut(&mut self) -> impl Iterator<Item = &mut Edge> + '_ {
        let mut first = None;
        let mut second = None;
        let mut rest = &mut [][..];
        match self {
            Self::Jump(e) | Self::Break(e) | Self::Continue(e) => first = Some(e),
            Self::If { yes, no, .. } => {
                first = Some(yes);
                second = Some(no);
            }
            Self::Switch { default, cases, .. } => {
                first = Some(default);
                rest = cases;
            }
            Self::Return => {}
        }
        first
            .into_iter()
            .chain(second)
            .chain(rest.iter_mut().map(|(_, e)| e))
    }

    #[inline]
    fn edge_at(&self, index: usize) -> Option<Edge> {
        match self {
            Self::Jump(e) | Self::Break(e) | Self::Continue(e) => (index == 0).then_some(*e),
            Self::If { yes, no, .. } => match index {
                0 => Some(*yes),
                1 => Some(*no),
                _ => None,
            },
            Self::Switch { default, cases, .. } => {
                if index == 0 {
                    Some(*default)
                } else {
                    cases.get(index - 1).map(|(_, e)| *e)
                }
            }
            Self::Return => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub exec: ExecMask,
    pub instructions: Vec<ValueId>,
    pub terminator: Terminator,
    /// The lifting sites (`lift_cfg::SiteId`) this block was built from.
    pub sites: Range<u32>,
}

impl Block {
    pub fn new(exec: ExecMask, instructions: Vec<ValueId>, terminator: Terminator) -> Self {
        Self {
            exec,
            instructions,
            terminator,
            sites: 0..0,
        }
    }
}

/// Region headers own their branch. Merge blocks belong to the enclosing sequence.
#[derive(Debug, Clone, PartialEq)]
pub enum StructuredNode {
    Block(BlockId),
    If {
        header: BlockId,
        yes: Vec<Self>,
        no: Vec<Self>,
        merge: BlockId,
    },
    Loop {
        header: BlockId,
        body: Vec<Self>,
        exit: Vec<Self>,
        continuing: BlockId,
        merge: BlockId,
    },
    Switch {
        header: BlockId,
        arms: Vec<Vec<Self>>,
        merge: BlockId,
    },
    Break(BlockId),
    Continue(BlockId),
    Return(BlockId),
}

fn apply_region_splits(
    nodes: &mut [StructuredNode],
    before: usize,
    splits: &[(usize, usize, Edge)],
    by_header: &mut FxMap<BlockId, Vec<usize>>,
    bridges: &mut [Option<Terminator>],
) {
    use StructuredNode::*;
    if by_header.is_empty() {
        return;
    }
    for node in nodes {
        match node {
            If { header, yes, no, .. } => {
                if let Some(idxs) = by_header.remove(header) {
                    for idx in idxs {
                        let (_, successor, edge) = splits[idx];
                        let region = if successor == 0 { &mut *yes } else { &mut *no };
                        region.insert(0, Block(BlockId(before + idx)));
                        bridges[idx] = Some(Terminator::Jump(edge));
                    }
                }
                if !by_header.is_empty() {
                    apply_region_splits(yes, before, splits, by_header, bridges);
                    apply_region_splits(no, before, splits, by_header, bridges);
                }
            }
            Switch { header, arms, .. } => {
                if let Some(idxs) = by_header.remove(header) {
                    for idx in idxs {
                        let (_, successor, edge) = splits[idx];
                        if let Some(region) = arms.get_mut(successor) {
                            region.insert(0, Block(BlockId(before + idx)));
                            bridges[idx] = Some(Terminator::Jump(edge));
                        }
                    }
                }
                if !by_header.is_empty() {
                    for a in arms {
                        apply_region_splits(a, before, splits, by_header, bridges);
                        if by_header.is_empty() {
                            break;
                        }
                    }
                }
            }
            Loop {
                header,
                body,
                exit,
                continuing,
                merge,
            } => {
                if let Some(idxs) = by_header.remove(header) {
                    for idx in idxs {
                        let (_, _, e) = splits[idx];
                        let bridge = BlockId(before + idx);
                        let terminator = if *merge == e.to {
                            exit.insert(0, Break(bridge));
                            Terminator::Break(e)
                        } else if *header == e.to && *continuing == *header {
                            body.push(Continue(bridge));
                            *continuing = bridge;
                            Terminator::Continue(e)
                        } else {
                            body.insert(0, Block(bridge));
                            Terminator::Jump(e)
                        };
                        bridges[idx] = Some(terminator);
                    }
                }
                if !by_header.is_empty() {
                    apply_region_splits(body, before, splits, by_header, bridges);
                }
            }
            _ => {}
        }
        if by_header.is_empty() {
            return;
        }
    }
}

impl Module {
    /// Split each critical edge in its owning branch before assigning SPIR-V labels.
    #[cfg(test)]
    pub(super) fn normalize_edges(&mut self) -> Result<(), Invalid> {
        self.verify()?;
        self.normalize_edges_verified()
    }

    pub(super) fn normalize_edges_verified(&mut self) -> Result<(), Invalid> {
        let before = self.blocks.len();
        let mut incoming = vec![0u32; before];
        for b in &self.blocks {
            for edge in b.terminator.edges() {
                incoming[edge.to.0] += 1;
            }
        }
        let mut splits: Vec<(usize, usize, Edge)> = Vec::new();
        for i in 0..before {
            let term = &self.blocks[i].terminator;
            if !matches!(term, Terminator::If { .. } | Terminator::Switch { .. }) {
                continue;
            }
            for (successor, e) in term.edges().enumerate() {
                if incoming[e.to.0] >= 2 {
                    splits.push((i, successor, e));
                }
            }
        }
        if splits.is_empty() {
            return Ok(());
        }
        let mut by_header: FxMap<BlockId, Vec<usize>> = FxMap::default();
        for (idx, &(i, _, _)) in splits.iter().enumerate() {
            by_header.entry(BlockId(i)).or_default().push(idx);
        }
        let mut bridges = vec![None; splits.len()];
        apply_region_splits(&mut self.regions, before, &splits, &mut by_header, &mut bridges);
        for (&(i, _, _), terminator) in splits.iter().zip(&bridges) {
            if terminator.is_none() {
                return Err(Invalid::Region(BlockId(i)));
            }
        }
        self.blocks.reserve(splits.len());
        for (idx, ((i, successor, e), terminator)) in splits.into_iter().zip(bridges).enumerate() {
            let old = EdgeId {
                from: BlockId(i),
                successor,
            };
            let bridge = BlockId(before + idx);
            let new = EdgeId {
                from: bridge,
                successor: 0,
            };
            let terminator = terminator.ok_or(Invalid::Region(BlockId(i)))?;
            let out = match &mut self.blocks[i].terminator {
                Terminator::If { yes, no, .. } => {
                    if successor == 0 {
                        yes
                    } else {
                        no
                    }
                }
                Terminator::Switch { default, cases, .. } => {
                    if successor == 0 {
                        default
                    } else {
                        &mut cases[successor - 1].1
                    }
                }
                _ => return Err(Invalid::Edge(old)),
            };
            out.to = bridge;
            let mut instructions = Vec::new();
            for &id in &self.blocks[e.to.0].instructions {
                let next_token = ValueId(self.values.len() as u32);
                let value = &mut self.values[id.index()];
                let is_token = value.ty == Ty::Effect;
                let offset = value.offset;
                let push_token = match &mut value.op {
                    Op::Phi(args) => {
                        let (edge, arm_val) = args
                            .iter_mut()
                            .find(|(edge, _)| *edge == old)
                            .ok_or(Invalid::Phi(id))?;
                        *edge = new;
                        if is_token {
                            let arg = *arm_val;
                            *arm_val = next_token;
                            Some((offset, arg))
                        } else {
                            None
                        }
                    }
                    Op::DescriptorPhi(arms) => {
                        let (edge, _) = arms
                            .iter_mut()
                            .find(|(edge, _)| *edge == old)
                            .ok_or(Invalid::Phi(id))?;
                        *edge = new;
                        None
                    }
                    _ => break,
                };
                if let Some((offset, arg)) = push_token {
                    self.values.push(Value {
                        offset,
                        ty: Ty::Effect,
                        op: Op::Phi(vec![(old, arg)]),
                        guard: None,
                    });
                    instructions.push(next_token);
                }
            }
            self.blocks
                .push(Block::new(e.exec, instructions, terminator));
        }
        self.verify()
    }
}

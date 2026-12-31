//! A2: `StructuredNode` formation over the guest CFG: flag-dispatch restructuring of multi-entry
//! and multi-exit loops and of crossing branch tails, then synthetic loop, break, continue and merge blocks.
use super::super::cfg::{BlockId, EdgeId, StructuredNode};
use super::super::ir::{FxMap, FxSet};

mod builder;
mod restructure;

pub(super) use builder::structure;

#[cfg(test)]
mod tests;

/// A guest basic block's control after its last instruction, already oriented by branch polarity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GuestTerm {
    Jump(usize),
    If { yes: usize, no: usize },
    Stop,
}

impl GuestTerm {
    fn targets(self) -> impl Iterator<Item = usize> {
        let (a, b) = match self {
            GuestTerm::Jump(t) => (Some(t), None),
            GuestTerm::If { yes, no } => (Some(yes), Some(no)),
            GuestTerm::Stop => (None, None),
        };
        a.into_iter().chain(b)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct GuestBlock {
    pub term: GuestTerm,
    /// Only `Nop`-owner instructions before its stop, so a jump to it may return directly.
    pub terminal: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Guest(usize),
    LoopHead,
    Continue,
    Break,
    Merge,
    Return,
    /// Assigns the wave-uniform flags `Layout::sets[_]`, then jumps.
    Set(usize),
    /// Branches on a flag that every path into it assigned.
    Dispatch(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Term {
    Jump(usize),
    /// `yes` is successor 0.
    If {
        yes: usize,
        no: usize,
    },
    Break(usize),
    Continue(usize),
    Return,
}

impl Term {
    pub fn targets(self) -> impl Iterator<Item = usize> {
        let (a, b) = match self {
            Term::Jump(t) | Term::Break(t) | Term::Continue(t) => (Some(t), None),
            Term::If { yes, no } => (Some(yes), Some(no)),
            Term::Return => (None, None),
        };
        a.into_iter().chain(b)
    }
    fn map(self, f: impl Fn(usize) -> usize) -> Term {
        match self {
            Term::Jump(t) => Term::Jump(f(t)),
            Term::Break(t) => Term::Break(f(t)),
            Term::Continue(t) => Term::Continue(f(t)),
            Term::If { yes, no } => Term::If {
                yes: f(yes),
                no: f(no),
            },
            Term::Return => Term::Return,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LBlock {
    pub kind: Kind,
    pub term: Term,
    /// The guest block this block came from, for refusal offsets.
    pub origin: usize,
}

#[derive(Clone, Debug)]
pub(super) struct Layout {
    /// In structured preorder; block 0 is the entry and every forward edge goes to a later block.
    pub blocks: Vec<LBlock>,
    pub regions: Vec<StructuredNode>,
    /// Flag assignments of `Kind::Set` blocks.
    pub sets: Vec<Vec<(u32, bool)>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FlagInput {
    Constant(bool),
    Mixed,
}

impl Layout {
    // A flag needs storage only from its last assignment through a dispatch that actually tests it.
    pub(super) fn flag_inputs(&self) -> Option<FxMap<(usize, u32), FlagInput>> {
        let mut inputs = FxMap::default();
        let defined: FxSet<_> = self.sets.iter().flatten().map(|&(f, _)| f).collect();
        let mut path = Vec::new();
        let mut assignments = FxMap::default();
        let exits = self
            .blocks
            .iter()
            .filter(|b| matches!(b.kind, Kind::Guest(_)))
            .flat_map(|b| b.term.targets());
        for start in std::iter::once(0).chain(exits) {
            let mut b = start;
            path.clear();
            assignments.clear();
            loop {
                let block = self.blocks[b];
                if matches!(block.kind, Kind::Guest(_) | Kind::Return) {
                    break;
                }
                if path.len() >= self.blocks.len() {
                    return None;
                }
                path.push(b);
                match (block.kind, block.term) {
                    (Kind::Set(i), Term::Jump(next) | Term::Break(next) | Term::Continue(next)) => {
                        for &(f, value) in &self.sets[i] {
                            assignments.insert(f, (path.len(), value));
                        }
                        b = next;
                    }
                    (Kind::Dispatch(f), Term::If { yes, no }) => {
                        let (from, value) = match assignments.get(&f) {
                            Some(&known) => known,
                            None if !defined.contains(&f) => (0, false),
                            // A read spanning a guest block needs ordinary register SSA.
                            None => return None,
                        };
                        let input = FlagInput::Constant(value);
                        for &at in &path[from..] {
                            let old = inputs.entry((at, f)).or_insert(input);
                            if *old != input {
                                *old = FlagInput::Mixed;
                            }
                        }
                        b = if value { yes } else { no };
                    }
                    (_, Term::Jump(next) | Term::Break(next) | Term::Continue(next)) => b = next,
                    (_, Term::Return) => break,
                    _ => return None,
                }
            }
        }
        Some(inputs)
    }

    /// Incoming edges per block, ordered by source block then successor ordinal.
    pub fn preds(&self) -> Vec<Vec<EdgeId>> {
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for (from, b) in self.blocks.iter().enumerate() {
            for (successor, to) in b.term.targets().enumerate() {
                preds[to].push(EdgeId {
                    from: BlockId(from),
                    successor,
                });
            }
        }
        preds
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Shape {
    Unstructured,
}

impl Shape {
    pub fn obligation(self) -> &'static str {
        match self {
            Shape::Unstructured => "unstructured control flow",
        }
    }
}

/// A refused shape at a guest block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Refused {
    pub shape: Shape,
    pub guest: usize,
}

use super::{BlockId, Dominance, Loops, StructuredNode, Terminator};
use crate::v2::ir::{FxSet, Module};

const MAX_FIXTURE_NESTING: usize = 128;

pub(in crate::v2) struct FixtureRegions(Vec<StructuredNode>);

impl FixtureRegions {
    pub(in crate::v2) fn new(module: &Module) -> Self {
        Self(module.regions.clone())
    }

    pub(in crate::v2) fn refresh(&mut self, module: &mut Module) {
        // A different tree belongs to the fixture, even when intentionally invalid.
        if module.regions == self.0 {
            self.0 = infer_test_regions(module).unwrap_or_default();
            module.regions.clone_from(&self.0);
        }
    }
}

pub(in crate::v2) fn infer_test_regions(module: &Module) -> Option<Vec<StructuredNode>> {
    let count = module.blocks.len();
    if module.entry.0 >= count
        || module
            .blocks
            .iter()
            .any(|block| block.terminator.edges().any(|edge| edge.to.0 >= count))
    {
        return None;
    }
    let dom = Dominance::forward(module);
    let post = Dominance::post(module);
    let mut loops = vec![None; count];
    for natural in Loops::new(module, &dom).ok()?.loops {
        let &[continuing] = natural.latches.as_slice() else {
            return None;
        };
        let mut exits = FxSet::default();
        for &block in &natural.body {
            for edge in module.blocks[block.0].terminator.edges() {
                if natural.body.binary_search(&edge.to).is_err() {
                    let target = match module.blocks[edge.to.0].terminator {
                        Terminator::Break(exit) => exit.to,
                        _ => edge.to,
                    };
                    exits.insert(target);
                }
            }
        }
        let merge = if exits.len() == 1 {
            *exits.iter().next()?
        } else if exits.is_empty() {
            // An infinite loop can use an existing unreachable return as its merge.
            BlockId((0..count).find(|&block| {
                !dom.reachable(block)
                    && matches!(module.blocks[block].terminator, Terminator::Return)
            })?)
        } else {
            return None;
        };
        loops[natural.header.0] = Some(LoopScope {
            header: natural.header,
            continuing,
            merge,
        });
    }

    let mut builder = Regions {
        module,
        dom,
        post,
        loops,
        placed: vec![false; count],
    };
    let nodes = builder.sequence(module.entry, None, None, 0)?;
    (0..count)
        .all(|block| builder.placed[block] == builder.dom.reachable(block))
        .then_some(nodes)
}

#[derive(Clone, Copy)]
struct LoopScope {
    header: BlockId,
    continuing: BlockId,
    merge: BlockId,
}

impl LoopScope {
    fn boundary(self, block: BlockId) -> bool {
        block == self.header || block == self.merge
    }
}

struct Regions<'a> {
    module: &'a Module,
    dom: Dominance,
    post: Dominance,
    loops: Vec<Option<LoopScope>>,
    placed: Vec<bool>,
}

impl Regions<'_> {
    fn sequence(
        &mut self,
        entry: BlockId,
        stop: Option<BlockId>,
        scope: Option<LoopScope>,
        depth: usize,
    ) -> Option<Vec<StructuredNode>> {
        if depth >= MAX_FIXTURE_NESTING {
            return None;
        }
        let module = self.module;
        let mut nodes = Vec::new();
        let mut block = entry;
        while Some(block) != stop && !scope.is_some_and(|lp| lp.boundary(block)) {
            if !self.dom.dominates(entry.0, block.0)
                || std::mem::replace(&mut self.placed[block.0], true)
            {
                return None;
            }
            if let Some(lp) = self.loops[block.0] {
                nodes.push(self.loop_node(lp, depth + 1)?);
                if !self.dom.reachable(lp.merge.0) {
                    break;
                }
                block = lp.merge;
                continue;
            }
            let term = &module.blocks[block.0].terminator;
            match term {
                Terminator::Return => {
                    nodes.push(StructuredNode::Return(block));
                    break;
                }
                Terminator::Break(edge) if scope.is_some_and(|lp| lp.merge == edge.to) => {
                    nodes.push(StructuredNode::Break(block));
                    break;
                }
                Terminator::Continue(edge)
                    if scope.is_some_and(|lp| edge.to == lp.header || edge.to == lp.continuing) =>
                {
                    nodes.push(StructuredNode::Continue(block));
                    break;
                }
                Terminator::Jump(edge) => {
                    let node =
                        if scope.is_some_and(|lp| lp.continuing == block && lp.header == edge.to) {
                            StructuredNode::Continue(block)
                        } else {
                            StructuredNode::Block(block)
                        };
                    nodes.push(node);
                    block = edge.to;
                }
                Terminator::If { .. } | Terminator::Switch { .. } => {
                    let targets: Vec<_> = term.edges().map(|edge| edge.to).collect();
                    if scope.is_some_and(|lp| {
                        block == lp.continuing && targets.iter().all(|&to| lp.boundary(to))
                    }) {
                        nodes.push(StructuredNode::Block(block));
                        break;
                    }
                    let merge = self.selection_merge(block, &targets, stop, scope)?;
                    let mut seen = FxSet::default();
                    let mut arms = Vec::with_capacity(targets.len());
                    for target in targets {
                        let arm = if seen.insert(target) {
                            self.sequence(target, Some(merge), scope, depth + 1)?
                        } else {
                            Vec::new()
                        };
                        arms.push(arm);
                    }
                    let node = if matches!(term, Terminator::If { .. }) {
                        let mut arms = arms.into_iter();
                        StructuredNode::If {
                            header: block,
                            yes: arms.next()?,
                            no: arms.next()?,
                            merge,
                        }
                    } else {
                        StructuredNode::Switch {
                            header: block,
                            arms,
                            merge,
                        }
                    };
                    nodes.push(node);
                    block = merge;
                }
                Terminator::Break(_) | Terminator::Continue(_) => return None,
            }
        }
        Some(nodes)
    }

    fn loop_node(&mut self, lp: LoopScope, depth: usize) -> Option<StructuredNode> {
        let mut body = Vec::new();
        let mut exit = Vec::new();
        let mut exit_entry = None;
        let mut entries = Vec::new();
        for edge in self.module.blocks[lp.header.0].terminator.edges() {
            if lp.boundary(edge.to) {
                continue;
            }
            if matches!(self.module.blocks[edge.to.0].terminator, Terminator::Break(e) if e.to == lp.merge)
            {
                if exit_entry
                    .replace(edge.to)
                    .is_some_and(|previous| previous != edge.to)
                {
                    return None;
                }
            } else {
                entries.push(edge.to);
            }
        }
        entries.sort_unstable();
        entries.dedup();
        match entries.as_slice() {
            [] => (),
            &[entry] => body = self.sequence(entry, None, Some(lp), depth)?,
            _ => {
                let join = BlockId(self.post.idom(lp.header.0)?);
                if lp.boundary(join) || !self.dom.dominates(lp.header.0, join.0) {
                    return None;
                }
                for entry in entries {
                    body.extend(self.sequence(entry, Some(join), Some(lp), depth)?);
                }
                body.extend(self.sequence(join, None, Some(lp), depth)?);
            }
        }
        if let Some(entry) = exit_entry {
            exit = self.sequence(entry, None, Some(lp), depth)?;
        }
        self.placed[lp.continuing.0].then_some(StructuredNode::Loop {
            header: lp.header,
            body,
            exit,
            continuing: lp.continuing,
            merge: lp.merge,
        })
    }

    fn selection_merge(
        &self,
        header: BlockId,
        targets: &[BlockId],
        stop: Option<BlockId>,
        scope: Option<LoopScope>,
    ) -> Option<BlockId> {
        let boundary = |block| Some(block) == stop || scope.is_some_and(|lp| lp.boundary(block));
        if let Some(merge) = self.post.idom(header.0).map(BlockId)
            && merge.0 < self.module.blocks.len()
            && (boundary(merge) || self.dom.dominates(header.0, merge.0))
        {
            return Some(merge);
        }

        // Early-returning arms can leave a selection without postdominating its header.
        let mut frontier = FxSet::default();
        let mut seen = FxSet::default();
        for &entry in targets {
            let mut pending = vec![entry];
            while let Some(block) = pending.pop() {
                if boundary(block)
                    || !self.dom.dominates(header.0, block.0)
                    || !self.dom.dominates(entry.0, block.0)
                {
                    frontier.insert(block);
                    continue;
                }
                if seen.insert(block) {
                    let term = &self.module.blocks[block.0].terminator;
                    if !matches!(term, Terminator::Break(_) | Terminator::Continue(_)) {
                        pending.extend(term.edges().map(|edge| edge.to));
                    }
                }
            }
        }
        if frontier.len() == 1 {
            return frontier.into_iter().next();
        }
        if frontier.is_empty() {
            // When every arm returns, one arm's entry can be the selection's continuation.
            return targets.iter().copied().min_by_key(|block| {
                (
                    matches!(self.module.blocks[block.0].terminator, Terminator::Return),
                    self.dom.rpo(block.0),
                )
            });
        }
        None
    }
}

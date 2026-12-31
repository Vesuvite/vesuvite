use super::proven_passes;
use super::rendezvous;
use super::rewrite::refuse_at;
use crate::v2::cfg::{BlockId, Dominance, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::V2Error;
use crate::v2::host::HostModule;
use crate::v2::ir::{FxMap, FxSet, Module};

/// Most header passes a nest of proven loops may multiply up to before its inner loops are capped.
pub(super) const PROVEN_NEST_PASS_BUDGET: u32 = 1 << 18;

pub(super) struct CapPlan {
    pub(super) header: BlockId,
    /// Every edge into the header, and whether it is a backedge.
    pub(super) incoming: Vec<(EdgeId, bool)>,
    pub(super) offset: u32,
    pub(super) limit: u32,
    pub(super) steer: Vec<(BlockId, bool)>,
    pub(super) capture_break: Option<BlockId>,
}

struct LoopRegion<'n> {
    header: BlockId,
    body: &'n [StructuredNode],
    continuing: BlockId,
    merge: BlockId,
    parent: Option<usize>,
}

/// Loops outer to inner; a loop's `exit` nodes belong to its parent.
fn collect_loops<'n>(nodes: &'n [StructuredNode], parent: Option<usize>, out: &mut Vec<LoopRegion<'n>>) {
    for node in nodes {
        match node {
            StructuredNode::If { yes, no, .. } => { collect_loops(yes, parent, out); collect_loops(no, parent, out); }
            StructuredNode::Switch { arms, .. } => arms.iter().for_each(|a| collect_loops(a, parent, out)),
            StructuredNode::Loop { header, body, exit, continuing, merge } => {
                out.push(LoopRegion { header: *header, body, continuing: *continuing, merge: *merge, parent });
                collect_loops(body, Some(out.len() - 1), out);
                collect_loops(exit, parent, out);
            }
            _ => {}
        }
    }
}

/// The loop's first guest address; synthesised values carry offset 0 and do not name one.
pub(super) fn loop_offset(m: &Module, header: BlockId) -> u32 {
    let at = |b: BlockId| m.blocks[b.0].instructions.iter().map(|v| m.values[v.index()].offset).filter(|&o| o != 0).min();
    let first = match m.blocks[header.0].terminator { Terminator::Jump(e) => at(e.to), _ => None };
    first.or_else(|| at(header)).unwrap_or(0) as u32
}

/// `limit` caps an unproven loop; a proven one keeps up to `counted_limit` header passes, less when its nest is over budget.
pub(super) fn plan_caps(host: &HostModule, limit: u32, counted_limit: u32) -> Result<Vec<CapPlan>, V2Error> {
    let (m, mut all, mut planned) = (&host.module, Vec::new(), Vec::new());
    collect_loops(&m.regions, None, &mut all);
    if all.is_empty() {
        return Ok(planned);
    }
    let rv_ifs: FxSet<BlockId> = host
        .lowered_rendezvous
        .iter()
        .flat_map(|r| std::iter::once(r.header).chain(r.after_yes))
        .collect();
    let dom = Dominance::forward(m);
    let mut incoming: FxMap<BlockId, Vec<EdgeId>> = all.iter().map(|l| (l.header, Vec::new())).collect();
    for (from, block) in m.blocks.iter().enumerate() {
        for (successor, edge) in block.terminator.edges().enumerate() {
            if let Some(edges) = incoming.get_mut(&edge.to) { edges.push(EdgeId { from: BlockId(from), successor }); }
        }
    }
    let passes_of = own_passes(m, &dom, &all);
    // Passes of a loop's whole nest, over the enclosing loops that are bounded.
    let mut nest = vec![1u64; all.len()];
    for (i, l) in all.iter().enumerate() {
        let (header, continuing) = (l.header, l.continuing);
        let enclosing = l.parent.map_or(1, |p| nest[p]);
        nest[i] = enclosing;
        if !dom.reachable(header.0) || !dom.reachable(continuing.0) || host.is_lowered_serial_loop_header(header) { continue; }
        let edges = &incoming[&header];
        let sources = edges.iter().map(|e| e.from);
        let proven = proven_passes(m, &dom, l.body, header, continuing, l.merge, sources);
        let limit = match proven {
            None => limit,
            Some(passes) => {
                let over_count = (passes > counted_limit).then_some(limit);
                let share = (u64::from(PROVEN_NEST_PASS_BUDGET) / enclosing).max(1) as u32;
                let over_nest = (enclosing > 1 && u64::from(passes) * enclosing > u64::from(PROVEN_NEST_PASS_BUDGET)).then_some(share);
                let cap = over_count.into_iter().chain(over_nest).min();
                nest[i] = enclosing * u64::from(cap.unwrap_or(passes));
                let Some(cap) = cap else { continue };
                cap
            }
        };
        let offset = loop_offset(m, header);
        let Some(mut steer) = passes_of[i].steer(m) else {
            return Err(refuse_at(offset, "loop has no exit test to cap"));
        };
        let mut capture_break = None;
        // Steer still-active waves into a break capture block on cap hit so LatchVar live-outs latch real values.
        if let Some(rl) = host.lowered_rendezvous_loops.iter().find(|rl| rl.header == header)
            && !rl.breaks.is_empty()
        {
            let brk_plan = rendezvous::plan_rendezvous_break_steer(host, rl, l.body, &rv_ifs, offset)?;
            for step in brk_plan.steer {
                if let Some(&(_, dir)) = steer.iter().find(|&&(b, _)| b == step.0) {
                    if dir != step.1 {
                        return Err(refuse_at(
                            offset,
                            "capped lowered rendezvous loop has conflicting steer directions",
                        ));
                    }
                } else {
                    steer.push(step);
                }
            }
            capture_break = Some(brk_plan.capture_break);
        }
        let incoming = edges.iter().map(|&e| (e, dom.dominates(header.0, e.from.0))).collect();
        planned.push(CapPlan { header, incoming, offset, limit, steer, capture_break });
    }
    Ok(planned)
}

#[derive(Clone, Copy)]
enum Next {
    Merge,
    /// Out of the loop, but not to its merge.
    Away,
    Repeat,
    Node(usize),
}

struct Node {
    block: BlockId,
    /// A nested loop's header, standing for that whole loop.
    nested: bool,
    next: Vec<Next>,
}

/// The acyclic graph of one pass of a loop from its header, `nodes[0]`, with nested loops contracted to their exits.
struct OwnPass {
    nodes: Vec<Node>,
    exits: Vec<BlockId>,
}

/// Inner loops first, so that each block is read by its own loop only.
fn own_passes(m: &Module, dom: &Dominance, all: &[LoopRegion<'_>]) -> Vec<OwnPass> {
    let by_header: FxMap<BlockId, usize> = all.iter().enumerate().map(|(i, l)| (l.header, i)).collect();
    let mut out: Vec<Option<OwnPass>> = all.iter().map(|_| None).collect();
    for i in (0..all.len()).rev() {
        out[i] = Some(OwnPass::of(m, dom, &all[i], |b| by_header.get(&b).and_then(|&k| out[k].as_ref())));
    }
    out.into_iter().flatten().collect()
}

impl OwnPass {
    fn of<'p>(m: &Module, dom: &Dominance, l: &LoopRegion<'_>, nested: impl Fn(BlockId) -> Option<&'p OwnPass>) -> Self {
        let mut index: FxMap<BlockId, usize> = [(l.header, 0)].into_iter().collect();
        let (mut nodes, mut exits, mut at) = (Vec::new(), Vec::new(), 0);
        let mut blocks = vec![l.header];
        while let Some(&block) = blocks.get(at) {
            let inner = nested(block).filter(|_| at != 0);
            let targets: Vec<BlockId> = match inner {
                Some(inner) => inner.exits.clone(),
                None => m.blocks[block.0].terminator.edges().map(|e| e.to).collect(),
            };
            let next = targets.into_iter().map(|to| {
                if to == l.header {
                    Next::Repeat
                } else if to == l.merge || !dom.dominates(l.header.0, to.0) {
                    exits.push(to);
                    if to == l.merge { Next::Merge } else { Next::Away }
                } else {
                    Next::Node(*index.entry(to).or_insert_with(|| { blocks.push(to); blocks.len() - 1 }))
                }
            });
            nodes.push(Node { block, nested: inner.is_some(), next: next.collect() });
            at += 1;
        }
        exits.sort_unstable();
        exits.dedup();
        Self { nodes, exits }
    }

    /// The branches to force, and which way, so that the loop is left without another pass; `None` when it cannot be.
    /// It leaves by its merge, since a forced return would skip what follows the loop, unless returning is the only way out.
    /// A nested loop's own branches are left alone: forcing one could take away its only exit.
    fn steer(&self, m: &Module) -> Option<Vec<(BlockId, bool)>> {
        self.steer_to(m, false).or_else(|| self.steer_to(m, true))
    }

    fn steer_to(&self, m: &Module, returns: bool) -> Option<Vec<(BlockId, bool)>> {
        let n = self.nodes.len();
        let is_if = |k: usize| !self.nodes[k].nested && matches!(m.blocks[self.nodes[k].block.0].terminator, Terminator::If { .. });
        let mut preds = vec![Vec::new(); n];
        // Per block: successors that may still repeat, and whether one is a wanted way out.
        let (mut repeating, mut wanted) = (vec![0usize; n], vec![false; n]);
        for (k, node) in self.nodes.iter().enumerate() {
            wanted[k] = returns && node.next.is_empty();
            for next in &node.next {
                match *next {
                    Next::Merge => wanted[k] = true,
                    Next::Away => wanted[k] |= returns,
                    Next::Repeat => repeating[k] += 1,
                    Next::Node(to) => { repeating[k] += 1; preds[to].push(k); }
                }
            }
        }
        // `steered` can be made to take a wanted way out; `leaves` never repeats once such blocks are forced.
        let (mut steered, mut leaves) = (vec![false; n], vec![false; n]);
        let mut work: Vec<usize> = (0..n).collect();
        while let Some(k) = work.pop() {
            let settled = repeating[k] == 0;
            if !steered[k] && wanted[k] && (settled || is_if(k)) {
                steered[k] = true;
                for &p in &preds[k] { wanted[p] = true; work.push(p); }
            }
            if !leaves[k] && (settled || steered[k]) {
                leaves[k] = true;
                for &p in &preds[k] { repeating[p] -= 1; work.push(p); }
            }
        }
        if !steered[0] {
            return None;
        }
        let takes = |next: Next| match next { Next::Merge => true, Next::Away => returns, Next::Repeat => false, Next::Node(k) => steered[k] };
        let (mut steer, mut seen, mut queue, mut at) = (Vec::new(), vec![false; n], vec![0], 0);
        seen[0] = true;
        while let Some(&k) = queue.get(at) {
            at += 1;
            let mut next = &self.nodes[k].next[..];
            if repeating[k] != 0
                && let [yes, _] = *next
            {
                let leave_yes = takes(yes);
                steer.push((self.nodes[k].block, leave_yes));
                next = if leave_yes { &next[..1] } else { &next[1..] };
            }
            for &next in next {
                if let Next::Node(to) = next && !std::mem::replace(&mut seen[to], true) { queue.push(to); }
            }
        }
        Some(steer)
    }
}

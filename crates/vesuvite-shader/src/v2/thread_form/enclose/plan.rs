//! Finds the stretches of a sequence whose accesses all wait for one bit.
use super::super::super::cfg::{StructuredNode, Terminator};
use super::super::super::ir::{FxMap, FxSet, Module, Op, Ty, ValueId};
use super::super::known::Known;
use super::Now;

/// A gap between two instructions of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Place {
    pub block: usize,
    pub at: usize,
}

pub(super) enum What {
    Value(ValueId),
    /// Every block of a branch, switch or loop but the one that ends in it.
    Nested(Vec<usize>),
}

/// One piece of a sequence that a branch goes around as a whole.
pub(super) struct Step {
    pub what: What,
    /// Where a stretch beginning with this step splits its block, if it can.
    pub before: Option<Place>,
    pub after: Option<Place>,
}

/// The block a node adds to its own sequence; a loop's header belongs to the loop.
pub(super) fn own_block(n: &StructuredNode) -> Option<usize> {
    use StructuredNode::*;
    match n {
        Block(b) | Break(b) | Continue(b) | Return(b) => Some(b.0),
        If { header, .. } | Switch { header, .. } => Some(header.0),
        Loop { .. } => None,
    }
}

fn entry_of(n: &StructuredNode) -> usize {
    match n {
        StructuredNode::Loop { header, .. } => header.0,
        n => own_block(n).unwrap_or(usize::MAX),
    }
}

pub(super) fn phis(m: &Module, b: usize) -> usize {
    m.blocks[b].instructions.iter().take_while(|v| m.values[v.index()].op.is_phi()).count()
}

/// The blocks of `nodes`, all levels of them.
fn blocks_of(nodes: &[StructuredNode], out: &mut Vec<usize>) {
    for n in nodes {
        out.push(entry_of(n));
        match n {
            StructuredNode::If { yes, no, .. } => {
                blocks_of(yes, out);
                blocks_of(no, out);
            }
            StructuredNode::Switch { arms, .. } => arms.iter().for_each(|a| blocks_of(a, out)),
            StructuredNode::Loop { body, exit, .. } => {
                blocks_of(body, out);
                blocks_of(exit, out);
            }
            _ => {}
        }
    }
}

/// Every sequence of `nodes`, cut where control does not simply run on.
pub(super) fn sequences(m: &Module, nodes: &[StructuredNode], out: &mut Vec<Vec<Step>>) {
    let mut now: Vec<Step> = Vec::new();
    for (i, node) in nodes.iter().enumerate() {
        let next = nodes.get(i + 1);
        let end = |b: usize| Place { block: b, at: m.blocks[b].instructions.len() };
        if let Some(b) = own_block(node) {
            for at in phis(m, b)..m.blocks[b].instructions.len() {
                let place = |at| Some(Place { block: b, at });
                now.push(Step { what: What::Value(m.blocks[b].instructions[at]), before: place(at), after: place(at + 1) });
            }
        }
        let mut runs_on = false;
        if let StructuredNode::Block(b) = node {
            runs_on = matches!(m.blocks[b.0].terminator, Terminator::Jump(e) if next.is_some_and(|n| entry_of(n) == e.to.0));
        } else if !matches!(node, StructuredNode::Break(_) | StructuredNode::Continue(_) | StructuredNode::Return(_)) {
            let mut blocks = Vec::new();
            blocks_of(std::slice::from_ref(node), &mut blocks);
            let to = next.map(entry_of);
            let own: FxSet<usize> = blocks.iter().copied().collect();
            let stays = |b: usize| m.blocks[b].terminator.edges().all(|e| Some(e.to.0) == to || own.contains(&e.to.0));
            runs_on = to.is_some() && blocks.iter().all(|&b| stays(b) && !matches!(m.blocks[b].terminator, Terminator::Return));
            if runs_on {
                let before = match (own_block(node), i.checked_sub(1).map(|p| &nodes[p])) {
                    (Some(b), _) => Some(end(b)),
                    (None, Some(StructuredNode::Block(b))) => Some(end(b.0)),
                    _ => None,
                };
                let after = next.and_then(own_block).map(|b| Place { block: b, at: phis(m, b) });
                blocks.retain(|&b| Some(b) != own_block(node));
                now.push(Step { what: What::Nested(blocks), before, after });
            }
        }
        if !runs_on {
            out.push(std::mem::take(&mut now));
        }
        match node {
            StructuredNode::If { yes, no, .. } => {
                sequences(m, yes, out);
                sequences(m, no, out);
            }
            StructuredNode::Switch { arms, .. } => arms.iter().for_each(|a| sequences(m, a, out)),
            StructuredNode::Loop { body, exit, .. } => {
                sequences(m, body, out);
                sequences(m, exit, out);
            }
            _ => {}
        }
    }
    out.push(now);
    out.retain(|s| !s.is_empty());
}

/// What an effect asks before it does anything.
pub(super) enum Asks {
    /// Runs for everyone and harms no one it is skipped for.
    Nothing,
    /// Every bit that is set for a thread it does something for.
    All(Vec<ValueId>),
    /// Has to stay where every thread passes.
    Stay,
}

impl Asks {
    fn of(now: &Now, id: ValueId) -> Self {
        let value = &now.m.values[id.index()];
        let (lanes, guard) = match &value.op {
            Op::Phi(_) if value.ty == Ty::Effect => return Asks::Nothing,
            op @ Op::Mem(_) if super::super::ignores_lanes(op) && !op.traits().volatile => return Asks::Nothing,
            Op::Mem(a) => (a.lanes.0, a.guard),
            Op::Io(a) if !value.op.traits().wave_level => (a.lanes.0, a.guard),
            _ => return Asks::Stay,
        };
        let Some(&bit) = now.twins.of.get(&lanes) else { return Asks::Stay };
        let asked: Vec<(ValueId, bool)> = [Some(bit), guard].into_iter().flatten().map(|b| (b, true)).collect();
        let known = now.facts.assuming_all(now.m, now.block_of[id.index()], &asked);
        let mut set: Vec<ValueId> = known.into_iter().filter(|k| k.1).map(|k| k.0).collect();
        set.sort_unstable();
        Asks::All(set)
    }
}

/// One step as the search sees it: its effects and how much arithmetic it does, by the block they are in.
struct Seen {
    asks: Vec<(usize, Asks)>,
    arithmetic: Vec<(usize, usize)>,
}

fn stays_put(op: &Op) -> bool {
    matches!(op, Op::Lane(..) | Op::Host(_) | Op::EntryExec | Op::EntryEffect | Op::Refused(_) | Op::Slot(_))
}

pub(super) fn arithmetic(op: &Op) -> bool {
    matches!(op, Op::Fp(..) | Op::Cvt(..) | Op::Int(..))
}

fn seen(now: &Now, step: &Step) -> Seen {
    let one = [match step.what {
        What::Value(v) => v,
        What::Nested(_) => ValueId(0),
    }];
    let groups: Vec<(usize, &[ValueId])> = match &step.what {
        What::Value(v) => vec![(now.block_of[v.index()], &one[..])],
        What::Nested(blocks) => blocks.iter().map(|&b| (b, &now.m.blocks[b].instructions[..])).collect(),
    };
    let mut out = Seen { asks: Vec::new(), arithmetic: Vec::new() };
    for (b, ids) in groups {
        let mut n = 0;
        for &id in ids {
            let v = &now.m.values[id.index()];
            if v.ty == Ty::Effect || stays_put(&v.op) {
                match Asks::of(now, id) {
                    Asks::Nothing => {}
                    asks => out.asks.push((b, asks)),
                }
            } else if arithmetic(&v.op) {
                n += 1;
            }
        }
        if n > 0 {
            out.arithmetic.push((b, n));
        }
    }
    out
}

/// Steps `first..=last` of sequence `of`, all of whose accesses wait for `bit`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Stretch {
    pub of: usize,
    pub first: usize,
    pub last: usize,
    pub bit: ValueId,
    pub gain: Gain,
}

/// What a thread that skips a stretch saves: tests it would have failed one by one, and arithmetic no branch keeps from it yet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::v2) struct Gain {
    pub accesses: usize,
    pub arithmetic: usize,
}

/// Arithmetic that makes up for a branch around a single access, which has a test of its own already.
const ALONE: usize = 16;

impl Gain {
    /// Two tests become one, or one test also skips real work.
    pub(super) fn pays(self) -> bool {
        self.accesses >= 2 || self.accesses == 1 && self.arithmetic >= ALONE
    }
}

pub(super) struct Sequences {
    pub steps: Vec<Vec<Step>>,
    seen: Vec<Vec<Seen>>,
}

impl Sequences {
    pub(super) fn of(now: &Now) -> Self {
        let mut steps = Vec::new();
        sequences(now.m, &now.m.regions, &mut steps);
        let seen = steps.iter().map(|s| s.iter().map(|x| seen(now, x)).collect()).collect();
        Self { steps, seen }
    }

    /// Bits known to be set in a nested block say its work is skipped already.
    fn gain(&self, now: &Now, of: usize, range: std::ops::RangeInclusive<usize>, bit: ValueId) -> Gain {
        let mut g = Gain::default();
        for s in &self.seen[of][range] {
            let open = |b: usize| now.facts.decided(b).get(&bit) != Some(&true);
            g.accesses += s.asks.iter().filter(|a| open(a.0)).count();
            g.arithmetic += s.arithmetic.iter().filter(|a| open(a.0)).map(|a| a.1).sum::<usize>();
        }
        g
    }

    /// `first..=last` shortened to places a block can be split at, with `bit` computed in front.
    pub(super) fn trimmed(&self, now: &Now, of: usize, first: usize, last: usize, bit: ValueId) -> Option<Stretch> {
        let steps = &self.steps[of];
        let first = (first..=last).find(|&i| steps[i].before.is_some_and(|p| now.reaches(bit, p)))?;
        let last = (first..=last).rev().find(|&i| steps[i].after.is_some())?;
        let gain = self.gain(now, of, first..=last, bit);
        gain.pays().then_some(Stretch { of, first, last, bit, gain })
    }

    /// Every stretch worth a branch, the one that saves most first.
    pub(super) fn stretches(&self, now: &Now) -> Vec<Stretch> {
        let mut out = Vec::new();
        for (of, seen) in self.seen.iter().enumerate() {
            let Some(front) = self.steps[of].iter().find_map(|s| s.before) else { continue };
            let mut bits: FxSet<ValueId> = FxSet::default();
            for (_, asks) in seen.iter().flat_map(|s| &s.asks) {
                if let Asks::All(set) = asks {
                    bits.extend(set);
                }
            }
            let mut bits: Vec<ValueId> = bits.into_iter().filter(|&b| now.facts.at(now.m, front.block, b) == Known::Varies).collect();
            bits.sort_unstable();
            for bit in bits {
                let waits = |s: &Seen| s.asks.iter().all(|(_, a)| matches!(a, Asks::All(set) if set.binary_search(&bit).is_ok()));
                let mut first = None;
                for i in 0..=seen.len() {
                    if i < seen.len() && waits(&seen[i]) {
                        first.get_or_insert(i);
                    } else if let Some(first) = first.take() {
                        out.extend(self.trimmed(now, of, first, i - 1, bit));
                    }
                }
            }
        }
        let strength: FxMap<ValueId, usize> = out.iter().map(|s| (s.bit, now.strength(s.bit))).collect();
        out.sort_by_key(|s| {
            let rank = (s.gain.accesses, s.gain.arithmetic / ALONE, strength[&s.bit], s.gain.arithmetic);
            (std::cmp::Reverse(rank), s.of, s.first, s.bit)
        });
        out
    }
}

/// Everything between the two places a stretch lies between.
pub(super) struct Region {
    pub from: Place,
    pub to: Place,
    /// Blocks that lie in it whole.
    pub full: Vec<usize>,
    /// By value.
    pub inside: Vec<bool>,
    /// The values inside, block by block in the order of the sequence.
    pub order: Vec<ValueId>,
}

impl Region {
    pub(super) fn of(now: &Now, from: Place, to: Place) -> Self {
        let m = now.m;
        let mut full = Vec::new();
        let mut order: Vec<ValueId> = Vec::new();
        let ids = |b: usize| &m.blocks[b].instructions[..];
        if from.block == to.block {
            order.extend(&ids(from.block)[from.at..to.at]);
        } else {
            order.extend(&ids(from.block)[from.at..]);
            let mut seen = vec![false; m.blocks.len()];
            seen[to.block] = true;
            let mut work: Vec<usize> = m.blocks[from.block].terminator.edges().map(|e| e.to.0).collect();
            while let Some(b) = work.pop() {
                if !std::mem::replace(&mut seen[b], true) {
                    full.push(b);
                    work.extend(m.blocks[b].terminator.edges().map(|e| e.to.0));
                }
            }
            full.sort_by_key(|&b| now.dom.rpo(b));
            full.iter().for_each(|&b| order.extend(ids(b)));
            order.extend(&ids(to.block)[..to.at]);
        }
        let mut inside = vec![false; m.values.len()];
        order.iter().for_each(|v| inside[v.index()] = true);
        Self { from, to, full, inside, order }
    }

    /// Whether the end of block `b` lies in it.
    pub(super) fn leaves_inside(&self, b: usize) -> bool {
        self.from.block != self.to.block && b == self.from.block || self.full.contains(&b)
    }
}

use super::{counted, dominating_exit_ifs, leaves, single_backedge, unguarded_value};
use crate::v2::cfg::{BlockId, Dominance, EdgeId, StructuredNode, Terminator};
use crate::v2::ir::{BoolOp, FxMap, FxSet, HostOp, IntOp, Module, Op, Ty, ValueId};

/// Exit tests tried per loop, fewest passes first; the rest stay unproven.
const MAX_TESTS: usize = 32;
const FACT_DEPTH: u32 = 16;

/// The one proof that a loop is finite: how often its header runs, by the tightest sound counted test.
///
/// A test bounds the loop when no path from the header takes the backedge in the pass where the test first
/// has its leaving value. Different tests are never combined: two `==` exits could alternate forever.
pub(in crate::v2) fn proven_passes(
    m: &Module,
    dom: &Dominance,
    body: &[StructuredNode],
    header: BlockId,
    continuing: BlockId,
    merge: BlockId,
    incoming: impl IntoIterator<Item = BlockId>,
) -> Option<u32> {
    if !single_backedge(dom, header, continuing, incoming) {
        return None;
    }
    let counts = |&id: &ValueId| counted::counter(m, continuing, id).is_some();
    if !m.blocks[header.0].instructions.iter().any(counts) {
        return None;
    }
    let mut best = dominating_exit_ifs(dom, body, header, continuing)
        .filter_map(|test| counted::passes(m, header, continuing, test, leaves(m, test, merge)?))
        .min();
    let pass = Pass::of(m, dom, header, merge);
    for (passes, test, leaving) in pass.tests(continuing) {
        if best.is_some_and(|known| known <= passes) {
            break;
        }
        if !pass.repeats(test, leaving) {
            best = Some(passes);
        }
    }
    best
}

/// One pass of a loop: the blocks its header reaches before the merge or the next pass, in reverse postorder.
struct Pass<'a> {
    m: &'a Module,
    dom: &'a Dominance,
    header: BlockId,
    merge: BlockId,
    blocks: Vec<BlockId>,
}

impl<'a> Pass<'a> {
    fn of(m: &'a Module, dom: &'a Dominance, header: BlockId, merge: BlockId) -> Self {
        let mut pass = Self { m, dom, header, merge, blocks: vec![header] };
        let mut seen: FxSet<BlockId> = [header].into_iter().collect();
        let mut at = 0;
        while let Some(&b) = pass.blocks.get(at) {
            at += 1;
            for edge in m.blocks[b.0].terminator.edges() {
                if pass.stays(edge.to) && seen.insert(edge.to) { pass.blocks.push(edge.to); }
            }
        }
        pass.blocks.sort_unstable_by_key(|b| dom.rpo(b.0));
        pass
    }

    fn stays(&self, to: BlockId) -> bool {
        to != self.merge && self.dom.dominates(self.header.0, to.0)
    }

    /// Counted predicates that some branch of the pass depends on: `(passes, predicate, leaving value)`.
    fn tests(&self, continuing: BlockId) -> Vec<(u32, ValueId, bool)> {
        let m = self.m;
        let conditions = self.blocks.iter().filter_map(|b| match m.blocks[b.0].terminator {
            Terminator::If { condition, .. } => Some(condition),
            _ => None,
        });
        let mut work: Vec<ValueId> = conditions.collect();
        let (mut seen, mut out) = (FxSet::default(), Vec::new());
        while let Some(v) = work.pop() {
            if !seen.insert(v) { continue; }
            let Some(val) = unguarded_value(m, v).filter(|val| val.ty == Ty::BOOL) else { continue };
            match &val.op {
                Op::Phi(arms) => { work.extend(arms.iter().map(|&(_, arg)| arg)); continue; }
                Op::Bits(_) => continue,
                Op::Int(IntOp::Not, a) => work.extend(a.as_slice()),
                Op::Host(HostOp::BoolLogic { lhs, rhs, .. }) => work.extend([*lhs].into_iter().chain(*rhs)),
                Op::Select { yes, no, .. } => work.extend([*yes, *no]),
                _ => {}
            }
            for leaving in [false, true] {
                let passes = counted::passes_until(m, self.header, continuing, v, leaving);
                out.extend(passes.map(|n| (n, v, leaving)));
            }
        }
        out.sort_unstable();
        out.truncate(MAX_TESTS);
        out
    }

    /// Whether some path may still take the backedge in a pass where `test` is `leaving`.
    fn repeats(&self, test: ValueId, leaving: bool) -> bool {
        let mut facts = Facts { m: self.m, known: [(test, Some(leaving))].into_iter().collect() };
        let mut taken: FxSet<EdgeId> = FxSet::default();
        let mut reached: FxSet<BlockId> = [self.header].into_iter().collect();
        for &b in &self.blocks {
            if !reached.contains(&b) { continue; }
            if b != self.header { self.join_phis(b, &taken, &mut facts); }
            let term = &self.m.blocks[b.0].terminator;
            let only = match *term {
                Terminator::If { condition, .. } => facts.of(condition, FACT_DEPTH).map(|yes| usize::from(!yes)),
                _ => None,
            };
            for (successor, edge) in term.edges().enumerate() {
                if only.is_some_and(|s| s != successor) { continue; }
                if edge.to == self.header { return true; }
                if !self.stays(edge.to) { continue; }
                // An irreducible entry was already passed over.
                if self.retreats(b, edge.to) && !reached.contains(&edge.to) { return true; }
                taken.insert(EdgeId { from: b, successor });
                reached.insert(edge.to);
            }
        }
        false
    }

    fn retreats(&self, from: BlockId, to: BlockId) -> bool {
        !self.dom.reachable(from.0) || self.dom.rpo(to.0) <= self.dom.rpo(from.0)
    }

    /// Joins each flag over the edges taken so far; an inner loop's backedge may carry anything.
    fn join_phis(&self, b: BlockId, taken: &FxSet<EdgeId>, facts: &mut Facts<'_>) {
        for &id in &self.m.blocks[b.0].instructions {
            let val = &self.m.values[id.index()];
            let arms = match &val.op {
                Op::Phi(arms) => arms,
                Op::DescriptorPhi(_) => continue,
                _ => break,
            };
            if val.ty != Ty::BOOL || val.guard.is_some() { continue; }
            let mut join: Option<Option<bool>> = None;
            for &(edge, arg) in arms {
                let arm = if self.retreats(edge.from, b) {
                    None
                } else if taken.contains(&edge) {
                    facts.of(arg, FACT_DEPTH)
                } else {
                    continue;
                };
                join = Some(match join {
                    Some(old) if old != arm => None,
                    _ => arm,
                });
            }
            facts.known.insert(id, join.flatten());
        }
    }
}

/// Predicates known in the current pass; `None` is either value.
struct Facts<'a> {
    m: &'a Module,
    known: FxMap<ValueId, Option<bool>>,
}

impl Facts<'_> {
    fn of(&mut self, v: ValueId, depth: u32) -> Option<bool> {
        if let Some(&fact) = self.known.get(&v) { return fact; }
        let val = unguarded_value(self.m, v).filter(|val| val.ty == Ty::BOOL)?;
        if let Op::Bits(b) = val.op { return Some(b != 0); }
        let d = depth.checked_sub(1)?;
        let fact = match &val.op {
            Op::Int(IntOp::Not, a) => match *a.as_slice() { [x] => self.of(x, d).map(|b| !b), _ => None },
            Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs, rhs: None }) => self.of(*lhs, d).map(|b| !b),
            Op::Host(HostOp::BoolLogic { op: op @ (BoolOp::And | BoolOp::Or), lhs, rhs: Some(rhs) }) => {
                let neutral = *op == BoolOp::And;
                match (self.of(*lhs, d), self.of(*rhs, d)) {
                    (Some(a), _) if a != neutral => Some(a),
                    (_, Some(b)) if b != neutral => Some(b),
                    (Some(_), Some(_)) => Some(neutral),
                    _ => None,
                }
            }
            Op::Select { condition, yes, no } => match self.of(*condition, d) {
                Some(true) => self.of(*yes, d),
                Some(false) => self.of(*no, d),
                None => {
                    let yes = self.of(*yes, d);
                    yes.filter(|_| yes == self.of(*no, d))
                }
            },
            _ => None,
        };
        self.known.insert(v, fact);
        fact
    }
}

//! Forward taint dataflow, backward refutation, descriptor demand, and block widening for guard proofs.
use super::*;
use crate::v2::cfg::{BlockId, StructuredNode};
use crate::v2::ir::{MemOp, MemSpace, Ty, Value};
use crate::v2::opt::{lane_reads, quad_reads};
use std::cell::{Cell, RefCell};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::collections::hash_map::Entry;

/// One arm's forward dataflow: `phi` over `edge` is the tainted value.
pub(super) struct Flow<'a> {
    m: &'a Module,
    pub(super) cx: &'a Cx<'a>,
    /// The phi and edge whose arm is the tainted value, if it is a phi arm.
    arm: Option<(ValueId, EdgeId)>,
    /// The tainted value itself otherwise: its definition holds it on the `start` paths.
    root: Option<ValueId>,
    /// The paths on which the tainted value holds, as of its definition.
    start: Rc<Paths>,
    /// Where the arm was last seen observed.
    pub(super) seen: Cell<Option<Observed>>,
    /// A tainted branch was let through as inert, so taint may now flow by control and no data-only refutation holds.
    pub(super) controlled: Cell<bool>,
    /// The backward refutation's graph, built on the first observation it is asked about.
    pub(super) refute: OnceCell<Refute>,
    #[cfg(test)]
    pub(super) visited: Cell<usize>,
}

/// One backward refutation state: a block, the web value that must carry the taint on entry to it (`None` once the arm
/// edge was taken, leaving only a path from entry), and the Bool phis whose values the path from there to the observation fixed.
type Wanted = (usize, Option<ValueId>, Lits);

/// Bool phis a backward path fixed, sorted: shared by every state that carries them unchanged.
pub(super) type Lits = Rc<[(ValueId, bool)]>;

/// What backward refutation walks: the values the tainted one flows into, states proven dead, and `expand`'s scratch.
pub(super) struct Refute {
    web: Vec<bool>,
    spent: Cell<usize>,
    pub(super) dead: RefCell<FxSet<Wanted>>,
    scratch: RefCell<(FxSet<ValueId>, Vec<ValueId>)>,
}

/// Operands a non-phi value carries data from: an effect operand only orders the access, except the effect a `Loaded` reads.
pub(super) fn data_operands<'a>(m: &'a Module, v: &'a Value) -> impl Iterator<Item = ValueId> + 'a {
    v.op
        .operands()
        .filter(|x| matches!(v.op, Op::Loaded(_)) || m.values[x.index()].ty != Ty::Effect)
        .chain(v.guard.map(|g| g.0))
}

// Keep only unguarded Bool phis. A contradictory constant rules out the entire edge.
fn literal(m: &Module, v: ValueId, want: bool) -> Option<Option<(ValueId, bool)>> {
    let val = &m.values[v.index()];
    if val.ty != Ty::BOOL || val.guard.is_some() {
        return Some(None);
    }
    match val.op {
        Op::Bits(k) if (k != 0) != want => None,
        Op::Phi(_) => Some(Some((v, want))),
        _ => Some(None),
    }
}

pub(super) fn is_phi(op: &Op) -> bool {
    matches!(op, Op::Phi(_) | Op::DescriptorPhi(_))
}

impl Refute {
    fn of(cx: &Cx<'_>, from: ValueId) -> Self {
        let users = cx.users();
        let mut web = vec![false; cx.m.values.len()];
        let mut work = vec![from];
        while let Some(x) = work.pop() {
            if !std::mem::replace(&mut web[x.index()], true) {
                work.extend(users[x.index()].iter().copied());
            }
        }
        Self { web, spent: Cell::new(0), dead: RefCell::default(), scratch: RefCell::default() }
    }
}

/// Where a tainted value is observed: an effect or guard reading it, a block's EXEC, branch or edge, or the visit budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Observed {
    /// `operand` is the first tainted operand or guard `value` reads; `lost` is where its taint first lost every clean lane.
    Read { block: usize, value: ValueId, operand: ValueId, lost: Option<ValueId> },
    Selector { block: usize },
    Exec { block: usize },
    Branch { block: usize },
    Edge { block: usize, successor: usize },
    Budget,
}

impl<'a> Flow<'a> {
    pub(super) fn new(cx: &'a Cx<'a>, arm: Option<(ValueId, EdgeId)>, root: Option<ValueId>, start: Rc<Paths>) -> Self {
        Self {
            m: cx.m,
            cx,
            arm,
            root,
            start,
            seen: Cell::new(None),
            controlled: Cell::new(false),
            refute: OnceCell::new(),
            #[cfg(test)]
            visited: Cell::new(0),
        }
    }

    /// The state on entry to `via`'s target: its phis read their arms in parallel on each path, then every older instance of the block's values lapses.
    pub(super) fn cross(&self, s: &State, via: EdgeId) -> Option<State> {
        let m = self.m;
        let cx = self.cx;
        let to = m.blocks.get(via.from.0)?.terminator.edges().nth(via.successor)?.to.0;
        let block = &m.blocks[to];
        let mut known = Vec::new();
        let mut masks = Vec::new();
        let mut defs = Vec::new();
        let mut took = Vec::new();
        for &id in &block.instructions {
            let v = &m.values[id.index()];
            let arm = self.arm == Some((id, via));
            let taint = match &v.op {
                Op::Phi(arms) => {
                    let &(_, a) = arms.iter().find(|(e, _)| *e == via)?;
                    if v.ty == Ty::Mask {
                        masks.push((id, a));
                    } else if v.ty.bits().is_some_and(|b| b <= 64) {
                        known.push((id, v.ty, a));
                    }
                    if v.ty != Ty::Effect && !arm {
                        took.push((id, a));
                    }
                    if arm { Some(&self.start) } else { s.taint.get(&a) }
                }
                Op::DescriptorPhi(arms) => match &arms.iter().find(|(e, _)| *e == via)?.1 {
                    DescriptorArm::Bound(a) if !arm => {
                        took.push((id, *a));
                        s.taint.get(a)
                    }
                    _ => arm.then_some(&self.start),
                },
                _ => break,
            };
            // A phi whose arms differ on a path tells which way an `If` on a tainted condition went there.
            let steered = s
                .control
                .get(&to)
                .filter(|_| v.ty != Ty::Effect && diverges(&v.op))
                .and_then(|c| classes_where(m, cx, c, |proof| proof.diverges(&v.op)));
            let taint = match (taint, steered) {
                (Some(a), Some(c)) if !Rc::ptr_eq(a, &c) => Some(Rc::new(a.union(&c))),
                (Some(a), _) => Some(a.clone()),
                (None, c) => c,
            };
            defs.extend(taint.map(|p| (id, p)));
        }
        // Arms read the previous instances, so every fact about one of them lapses before the new facts land.
        let keep = |v: ValueId| !self.cx.scope.in_block(v, to);
        // Only a varying phi's arm says more than the module does; an arm placed in `to` is a newer instance than the one taken.
        if !took.is_empty() {
            took.retain(|&(id, a)| a != id && keep(a));
            if !took.is_empty() {
                let uniform = self.cx.uniform();
                took.retain(|&(id, _)| !uniform.uniform(id));
            }
        }
        let mut memo = FxMap::default();
        let mut feasible: FxMap<*const Paths, (Rc<Paths>, Option<Rc<Paths>>)> = FxMap::default();
        let mut step = |p: &Rc<Paths>| {
            let p = if known.is_empty() && masks.is_empty() && took.is_empty() {
                forget(&mut memo, p, keep)
            } else {
                rewrite(&mut memo, p, |p| {
                Some(Paths::of(p.0.iter().map(|f| {
                    let proof = Proof { m, cx, facts: f };
                    let mut g = f.clone();
                    g.retain(keep);
                    // A mask phi whose taken arm holds no lane holds none.
                    g.empty.extend(masks.iter().filter(|&&(_, a)| proof.empty(a)).map(|&(id, _)| id));
                    for &(id, ty, a) in &known {
                        match proof.known(a) {
                            Some(Known { within: None, bits }) if ty == Ty::BOOL => {
                                g.flags.insert(id, bits);
                            }
                            Some(k) if k.within.is_none_or(keep) => {
                                g.lanes.insert(id, k);
                            }
                            _ => {}
                        }
                    }
                    g.arms.extend(took.iter().copied());
                    g
                })))
            })
            .expect("stepping keeps every path")
            };
            // No wave takes a class that needs a launched wave without a lane, and a value no class carries is clean.
            let at = Rc::as_ptr(&p);
            feasible.entry(at).or_insert_with(|| (p.clone(), classes_where(m, cx, &p, |proof| !proof.launch_empty()))).1.clone()
        };
        let mut taint = VecMap(s.taint.entries().filter(|&(v, _)| keep(v)).filter_map(|(v, p)| Some((v, step(p)?))).collect());
        for (id, p) in defs {
            if let Some(p) = step(&p) {
                taint.insert(id, p);
            }
        }
        let control = VecMap(s.control.entries().filter(|&(b, _)| b != to).filter_map(|(b, p)| Some((b, step(p)?))).collect());
        Some(State { taint, control })
    }

    /// The merge of the acyclic structured `If` that block `b` heads, and the paths of its tainted condition `c`, when
    /// EXEC is empty on each of them and the arms then act on nothing: no write, no loop, every per-lane access in no
    /// lane, scalar work only bound reads. The condition is then read only by which arm the merge's phis came from.
    fn inert_if(&self, b: usize, s: &State, c: ValueId) -> Option<(usize, Rc<Paths>)> {
        let m = self.m;
        let cx = self.cx;
        let paths = s.taint.get(&c)?.clone();
        let proofs = || paths.0.iter().map(|f| Proof { m, cx, facts: f });
        if !proofs().all(|p| p.empty(m.blocks[b].exec.0)) {
            return None;
        }
        let (merge, arms) = structured_if(&m.regions, b)?;
        let mut region = Vec::new();
        if !arms.iter().all(|a| acyclic_blocks(a, &mut region)) {
            return None;
        }
        let inside = |k: usize| k == b || region.contains(&k);
        for &k in &region {
            let blk = &m.blocks[k];
            if !matches!(blk.terminator, Terminator::Jump(_) | Terminator::If { .. })
                || blk.terminator.edges().any(|e| e.to.0 != merge && !inside(e.to.0))
            {
                return None;
            }
        }
        let entered_outside = m.blocks.iter().enumerate().any(|(f, blk)| !inside(f) && blk.terminator.edges().any(|e| region.contains(&e.to.0)));
        if entered_outside {
            return None;
        }
        let inert = |id: ValueId| {
            let v = &m.values[id.index()];
            let empty = |lanes: ValueId| proofs().all(|p| p.empty(lanes));
            match &v.op {
                _ if v.op.operands().any(|a| matches!(m.values[a.index()].op, Op::Refused(_))) => false,
                Op::Mem(a) if v.op.traits().volatile => false,
                Op::Mem(a) if v.op.traits().wave_level => a.space == MemSpace::Scalar && a.op == MemOp::Load && a.descriptor.is_some(),
                Op::Mem(a) => empty(a.lanes.0),
                Op::Io(_) | Op::Refused(_) => false,
                Op::DescriptorPhi(arms) => arms.iter().all(|(_, a)| matches!(a, DescriptorArm::Bound(_))),
                _ => v.ty == Ty::Effect || v.op.traits().effect.is_none(),
            }
        };
        region.iter().all(|&k| m.blocks[k].instructions.iter().all(|&id| inert(id))).then_some((merge, paths))
    }

    fn observed<T>(&self, at: Observed) -> Option<T> {
        self.seen.set(Some(at));
        None
    }

    /// No path into `b` carries the tainted value's data to any of `xs`: `refute_within` under the module's state budgets.
    pub(super) fn refuted(&self, at: usize, xs: &[ValueId]) -> bool {
        let n = self.m.blocks.len().max(1);
        self.refute_within(at, xs, (4 * n).max(4096), (32 * n).max(32768))
    }

    /// A backward walk from `at` over predecessor edges, tracking one web value and the Bool phis the path fixed, finds no
    /// path from the tainted source; past `walk_cap` states, or this flow's `flow_cap` in all, it proves nothing.
    pub(super) fn refute_within(&self, at: usize, xs: &[ValueId], walk_cap: usize, flow_cap: usize) -> bool {
        if self.controlled.get() || xs.is_empty() {
            return false;
        }
        let r = self.refute.get_or_init(|| {
            let from = self.arm.map(|(phi, _)| phi).or(self.root).expect("a flow taints an arm or a root");
            Refute::of(self.cx, from)
        });
        let mut seeds = Vec::new();
        if !xs.iter().all(|&x| self.expand(r, at, x, &mut seeds)) {
            return false;
        }
        let mut visited: FxSet<Wanted> = FxSet::default();
        let none: Lits = Rc::new([]);
        let mut stack: Vec<Wanted> = seeds.into_iter().map(|y| (at, Some(y), none.clone())).collect();
        let found = (|| {
            let dead = r.dead.borrow();
            let mut ys = Vec::new();
            let mut scratch = Vec::new();
            while let Some(state) = stack.pop() {
                if dead.contains(&state) || visited.contains(&state) {
                    continue;
                }
                visited.insert(state.clone());
                if visited.len() > walk_cap || r.spent.get() + visited.len() > flow_cap {
                    return true;
                }
                let (b, x, lits) = state;
                let preds = &self.cx.preds()[b];
                if x.is_none() && (lits.is_empty() || preds.is_empty()) {
                    return true;
                }
                for &e in preds {
                    let p = e.from.0;
                    let Some(x) = x.filter(|&x| self.arm != Some((x, e))) else {
                        if let Some(lits) = self.cx.lits_across(b, e, &lits, &mut scratch) {
                            let s = (p, None, lits);
                            if !dead.contains(&s) && !visited.contains(&s) {
                                stack.push(s);
                            }
                        }
                        continue;
                    };
                    let x = match self.across(b, e, x) {
                        Ok(Some(x)) => x,
                        Ok(None) => continue,
                        Err(()) => return true,
                    };
                    let Some(lits) = self.cx.lits_across(b, e, &lits, &mut scratch) else {
                        continue;
                    };
                    ys.clear();
                    if !self.expand(r, p, x, &mut ys) {
                        return true;
                    }
                    for &y in &ys {
                        let s = (p, Some(y), lits.clone());
                        if !dead.contains(&s) && !visited.contains(&s) {
                            stack.push(s);
                        }
                    }
                }
            }
            false
        })();
        r.spent.set(r.spent.get() + visited.len());
        if found {
            return false;
        }
        r.dead.borrow_mut().extend(visited);
        true
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Demand {
    Descriptor(ValueId),
    Pending(ValueId, EdgeId),
}

impl Cx<'_> {
    // Start at every non-forwarding read. A pending arm needs only its path constraints traced back to entry.
    pub(super) fn descriptor_demand(&self, budget: usize) -> Option<FxSet<(ValueId, EdgeId)>> {
        let m = self.m;
        let mut work = Vec::new();
        let empty: Lits = Rc::new([]);
        let mut seed = |b, x: ValueId| {
            if matches!(m.values[x.index()].op, Op::DescriptorPhi(_)) {
                work.push((b, Demand::Descriptor(x), empty.clone()));
            }
        };
        for (b, block) in m.blocks.iter().enumerate() {
            for &id in &block.instructions {
                let value = &m.values[id.index()];
                match &value.op {
                    Op::DescriptorPhi(_) => {}
                    Op::Phi(arms) => arms.iter().for_each(|&(e, x)| seed(e.from.0, x)),
                    op => op.for_each_operand(|x| seed(b, x)),
                }
                if let Some(g) = value.guard {
                    seed(b, g.0);
                }
            }
            seed(b, block.exec.0);
            match block.terminator {
                Terminator::If { condition, .. } => seed(b, condition),
                Terminator::Switch { selector, .. } => seed(b, selector),
                _ => {}
            }
            for e in block.terminator.edges() {
                seed(b, e.exec.0);
            }
        }
        let mut live = FxSet::default();
        let mut seen = FxSet::default();
        let mut scratch = Vec::new();
        let preds = self.preds();
        while let Some((b, need, lits)) = work.pop() {
            if let Demand::Pending(phi, edge) = need {
                if live.contains(&(phi, edge)) {
                    continue;
                }
                if lits.is_empty() || preds[b].is_empty() || b == m.entry.0 {
                    live.insert((phi, edge));
                    continue;
                }
            }
            if !seen.insert((b, need, lits.clone())) {
                continue;
            }
            if seen.len() > budget {
                return None;
            }
            for &e in &preds[b] {
                let next = match need {
                    Demand::Descriptor(x) if self.scope.in_block(x, b) => {
                        let Op::DescriptorPhi(arms) = &m.values[x.index()].op else { return None };
                        match arms.iter().find(|(a, _)| *a == e)?.1 {
                            DescriptorArm::Pending(_) => Demand::Pending(x, e),
                            DescriptorArm::Bound(y) if matches!(m.values[y.index()].op, Op::DescriptorPhi(_)) => Demand::Descriptor(y),
                            _ => continue,
                        }
                    }
                    _ => need,
                };
                if let Some(lits) = self.lits_across(b, e, &lits, &mut scratch) {
                    work.push((e.from.0, next, lits));
                }
            }
        }
        Some(live)
    }

    /// `lits` on entry to `b`, read over `e`: a phi of `b` takes its arm and `e`'s branch adds its condition; `None` when
    /// the path over `e` contradicts them. Built in `scratch`; `lits` itself is shared when the edge changes nothing.
    pub(super) fn lits_across(&self, b: usize, e: EdgeId, lits: &Lits, scratch: &mut Vec<(ValueId, bool)>) -> Option<Lits> {
        let m = self.m;
        let condition = match m.blocks[e.from.0].terminator {
            Terminator::If { condition, .. } => literal(m, condition, e.successor == 0)?,
            _ => None,
        };
        let here = |v| self.scope.in_block(v, b);
        if condition.is_none() && !lits.iter().any(|&(v, _)| here(v)) {
            return Some(lits.clone());
        }
        scratch.clear();
        for &(v, want) in lits.iter() {
            if !here(v) {
                scratch.push((v, want));
            } else if let Op::Phi(arms) = &m.values[v.index()].op
                && let Some(&(_, a)) = arms.iter().find(|(a, _)| *a == e)
                && let Some(lit) = literal(m, a, want)?
            {
                scratch.push(lit);
            }
        }
        scratch.extend(condition);
        scratch.sort_unstable();
        scratch.dedup();
        if scratch.windows(2).any(|w| w[0].0 == w[1].0) {
            return None;
        }
        Some(if **lits == **scratch { lits.clone() } else { Rc::from(scratch.as_slice()) })
    }
}

impl Flow<'_> {
    /// `x` on entry to `b`, read over `e`: a phi of `b` takes its arm, a descriptor phi only a bound one (`None` on any
    /// other), anything else stays itself; `Err` for a phi with no arm over `e`.
    fn across(&self, b: usize, e: EdgeId, x: ValueId) -> Result<Option<ValueId>, ()> {
        if !self.cx.scope.in_block(x, b) {
            return Ok(Some(x));
        }
        match &self.m.values[x.index()].op {
            Op::Phi(arms) => arms.iter().find(|(a, _)| *a == e).map(|&(_, a)| Some(a)).ok_or(()),
            Op::DescriptorPhi(arms) => match &arms.iter().find(|(a, _)| *a == e).ok_or(())?.1 {
                DescriptorArm::Bound(a) => Ok(Some(*a)),
                _ => Ok(None),
            },
            _ => Ok(Some(x)),
        }
    }

    /// Push the web values `x` is computed from on entry to `p`: a non-phi placed in `p` gives way to its operands, a phi of
    /// `p` or a value placed above it stays; `false` when that reaches the tainted root.
    fn expand(&self, r: &Refute, p: usize, x: ValueId, out: &mut Vec<ValueId>) -> bool {
        let m = self.m;
        let mut scratch = r.scratch.borrow_mut();
        let (seen, work) = &mut *scratch;
        seen.clear();
        work.clear();
        work.push(x);
        while let Some(y) = work.pop() {
            if self.root == Some(y) {
                return false;
            }
            if !r.web[y.index()] || !seen.insert(y) {
                continue;
            }
            let v = &m.values[y.index()];
            match self.cx.scope.in_block(y, p) && !is_phi(&v.op) {
                true => work.extend(data_operands(m, v)),
                false if !out.contains(&y) => out.push(y),
                false => {}
            }
        }
        true
    }

    /// Run `b`'s body and branch on `s`: the successors the tainted paths take, or `None` when something observes the arm's value.
    fn through(&self, b: usize, mut s: State) -> Option<Vec<(usize, State)>> {
        let m = self.m;
        let cx = self.cx;
        let block = &m.blocks[b];
        // A pure value computed from the arm carries it on; an effect, a guard or EXEC that reads it observes it.
        for &id in &block.instructions {
            let v = &m.values[id.index()];
            if self.root == Some(id) {
                s.taint.insert(id, self.start.clone());
                continue;
            }
            if matches!(v.op, Op::Phi(_) | Op::DescriptorPhi(_)) {
                continue;
            }
            let read: Vec<(ValueId, Rc<Paths>)> = data_operands(m, v)
                .filter_map(|x| Some((x, s.taint.get(&x).and_then(|p| selected(m, cx, v, x, p))?)))
                .collect();
            // A mask empty on a path holds the constant 0 there, whatever computed it.
            let paths = voted(m, cx, &s, v)
                .or_else(|| read_lane(m, cx, &s, v))
                .unwrap_or_else(|| carried(m, cx, v, &read)).and_then(|p| match v.ty == Ty::Mask {
                true => nonempty_on(m, cx, &p, id),
                false => Some(p),
            });
            // An access reads its operands only in its lanes (their quads for a derivative), and reads none here: they are
            // empty on every tainted path, or lie where each operand is clean; its result stays tainted.
            let unread = || {
                v.guard.is_none()
                    && read.iter().all(|(_, p)| {
                        p.0.iter().all(|f| {
                            let proof = Proof { m, cx, facts: f };
                            quad_reads(m, id).is_some_and(|l| proof.empty(l))
                                || lane_reads(m, id).is_some_and(|l| proof.clean_in(l))
                        })
                    })
            };
            match paths {
                Some(p) if unread() => {
                    s.taint.insert(id, p);
                }
                Some(_) if v.op.traits().effect.is_some() || v.guard.is_some() => {
                    let tainted: Vec<ValueId> = data_operands(m, v).filter(|x| s.taint.contains_key(x)).collect();
                    if self.refuted(b, &tainted) {
                        for x in &tainted {
                            s.taint.remove(x);
                        }
                        s.taint.remove(&id);
                        continue;
                    }
                    let operand = read[0].0;
                    let lost = lost_clean(m, &s, operand);
                    return self.observed(Observed::Read { block: b, value: id, operand, lost });
                }
                Some(p) => {
                    s.taint.insert(id, p);
                }
                None => {
                    s.taint.remove(&id);
                }
            }
        }
        let condition = match block.terminator {
            Terminator::If { condition, .. } => Some(condition),
            Terminator::Switch { selector, .. } if s.taint.contains_key(&selector) => {
                if !self.refuted(b, &[selector]) {
                    return self.observed(Observed::Selector { block: b });
                }
                s.taint.remove(&selector);
                None
            }
            _ => None,
        };
        let exec = block.exec.0;
        if !s.unobserved(m, cx, exec, false) {
            if !self.refuted(b, &[exec]) {
                return self.observed(Observed::Exec { block: b });
            }
            s.taint.remove(&exec);
        }
        if let Some(c) = condition
            && !s.unobserved(m, cx, c, true)
        {
            // Refuting first keeps the condition from ever tainting by control.
            if self.refuted(b, &[c]) {
                s.taint.remove(&c);
            } else {
                let Some((merge, paths)) = self.inert_if(b, &s, c) else {
                    return self.observed(Observed::Branch { block: b });
                };
                self.controlled.set(true);
                let joined = match s.control.get(&merge) {
                    Some(old) => Rc::new(old.union(&paths)),
                    None => paths,
                };
                s.control.insert(merge, joined);
            }
        }
        // Only values whose definition dominates this block can be read past it.
        s.taint.retain(|v, _| self.cx.place.dominates_here(v, b));
        let mut out = Vec::new();
        let last = block.terminator.edges().count().saturating_sub(1);
        let mut s = Some(s);
        for (successor, e) in block.terminator.edges().enumerate() {
            let via = EdgeId {
                from: BlockId(b),
                successor,
            };
            let mut next = match successor == last {
                true => s.take().expect("the last edge takes the state"),
                false => s.clone().expect("only the last edge takes the state"),
            };
            if let Some(c) = condition {
                // A path class on which the branch goes the other way does not take this edge.
                let yes = successor == 0;
                let taken = taken(m, via);
                let mut memo = FxMap::default();
                next.taint.0 = std::mem::take(&mut next.taint.0)
                    .into_iter()
                    .filter_map(|(v, p)| {
                        let p = rewrite(&mut memo, &p, |p| {
                            let live: Vec<Facts> = p
                                .0
                                .iter()
                                .filter(|f| Proof { m, cx, facts: f }.decide(c) != Some(!yes))
                                .map(|f| {
                                    let mut f = f.clone();
                                    f.flags.extend(taken.flags.iter());
                                    f.nonempty.extend(taken.nonempty.iter());
                                    f.clean.extend(taken.clean.iter());
                                    f
                                })
                                .collect();
                            (!live.is_empty()).then(|| Paths::of(live))
                        })?;
                        Some((v, p))
                    })
                    .collect();
            }
            if !next.unobserved(m, cx, e.exec.0, false) {
                if !self.refuted(b, &[e.exec.0]) {
                    return self.observed(Observed::Edge { block: b, successor });
                }
                next.taint.remove(&e.exec.0);
            }
            // Every read in `b` is behind; only a value read again past `via` can still be observed.
            next.taint.retain(|v, _| cx.live_along(v, via, e.to.0));
            if !next.taint.is_empty() || !next.control.is_empty() {
                out.push((e.to.0, self.cross(&next, via)?));
            }
        }
        Some(out)
    }

    /// No path from `join`, entered with `start`, observes a tainted value: one state per block, in reverse postorder.
    pub(super) fn unobserved_from(&self, join: usize, start: State) -> bool {
        let (place, flow) = (self.cx.place, self);
        let mut states: FxMap<usize, (State, Widening)> = FxMap::from_iter([(join, (start, Widening::default()))]);
        // Reverse postorder lets every path into a join merge before anything past it runs.
        let mut work = BinaryHeap::from([Reverse((place.rpo(join), join))]);
        let mut in_work = FxSet::from_iter([join]);
        let mut visits = 0usize;
        while let Some(Reverse((_, b))) = work.pop() {
            in_work.remove(&b);
            visits += 1;
            #[cfg(test)]
            self.visited.set(self.visited.get() + 1);
            if visits > VISITS_PER_BLOCK * states.len() {
                self.seen.set(Some(Observed::Budget));
                return false;
            }
            let Some(out) = flow.through(b, states[&b].0.clone()) else {
                return false;
            };
            for (to, next) in out {
                let changed = match states.entry(to) {
                    Entry::Vacant(slot) => {
                        slot.insert((next, Widening::default()));
                        true
                    }
                    Entry::Occupied(mut slot) => {
                        let (old, widening) = slot.get_mut();
                        let joined = widening.join(old, &next);
                        let changed = joined != *old;
                        *old = joined;
                        changed
                    }
                };
                if changed && in_work.insert(to) {
                    work.push(Reverse((place.rpo(to), to)));
                }
            }
        }
        true
    }
}

/// How far one block's state has widened: which arms its phis took lapse first, then every taint condition.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Widening {
    pub(super) changes: u32,
    pub(super) armless: bool,
}

impl Widening {
    /// `old` joined with `next`: past `WIDEN_AFTER` changes the block forgets arms for good with its count restarted, and
    /// past `WIDEN_AFTER` more every tainted value widens to all paths.
    pub(super) fn join(&mut self, old: &State, next: &State) -> State {
        let mut joined = old.join(next);
        if self.armless {
            joined.forget_arms();
        }
        if joined == *old {
            return joined;
        }
        self.changes += 1;
        if self.changes > WIDEN_AFTER {
            match self.armless {
                false => {
                    *self = Self { changes: 0, armless: true };
                    joined.forget_arms();
                }
                true => joined.widen(),
            }
        }
        joined
    }
}

/// A phi or descriptor phi whose arms are not all one value.
pub(super) fn diverges(op: &Op) -> bool {
    match op {
        Op::Phi(arms) => arms.windows(2).any(|w| w[0].1 != w[1].1),
        Op::DescriptorPhi(arms) => arms.windows(2).any(|w| w[0].1 != w[1].1),
        _ => false,
    }
}

/// The merge and arms of the structured `If` headed by block `b`.
fn structured_if(nodes: &[StructuredNode], b: usize) -> Option<(usize, [&[StructuredNode]; 2])> {
    nodes.iter().find_map(|node| match node {
        StructuredNode::If { header, yes, no, merge } if header.0 == b => Some((merge.0, [yes.as_slice(), no.as_slice()])),
        StructuredNode::If { yes, no, .. } => structured_if(yes, b).or_else(|| structured_if(no, b)),
        StructuredNode::Switch { arms, .. } => arms.iter().find_map(|a| structured_if(a, b)),
        StructuredNode::Loop { body, exit, .. } => structured_if(body, b).or_else(|| structured_if(exit, b)),
        _ => None,
    })
}

/// Every block of a structured subtree made only of blocks and `If`s.
fn acyclic_blocks(nodes: &[StructuredNode], out: &mut Vec<usize>) -> bool {
    nodes.iter().all(|node| match node {
        StructuredNode::Block(b) => {
            out.push(b.0);
            true
        }
        StructuredNode::If { header, yes, no, .. } => {
            out.push(header.0);
            acyclic_blocks(yes, out) && acyclic_blocks(no, out)
        }
        _ => false,
    })
}

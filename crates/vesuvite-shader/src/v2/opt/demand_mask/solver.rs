use super::super::super::ir::{Address, MaskOp, MemAccess, MemOp, MemSpace, Module, Op, Ty, ValueId};
use super::super::Tree;
use super::super::fold::{self, Loops};
use super::{
    Arm, DECIDE_DEPTH, Demand, DemandScratch, JOIN_DEPTH, MASK_STEPS, address_operands, always_roots, is_leaf,
    lane_cond, lanewise,
};
use std::cell::Cell;

const KNOWN: usize = 64;
const UNPLACED: u32 = u32::MAX;
const MONOTONE_UNCHECKED: u32 = u32::MAX;
const MONOTONE_NONE: u32 = u32::MAX - 1;

pub(super) struct Solver<'a> {
    m: &'a Module,
    tree: &'a Tree,
    loops: &'a Loops,
    cfg: Option<&'a super::super::pre_hoist::CfgCache>,
    scratch: &'a mut DemandScratch,
    cur_ord: u32,
    /// Direct-mapped `(a, b, depth)` answers of `within` over the borrowed module; `a == b` marks an empty slot.
    known: [Cell<((ValueId, ValueId, u32), bool)>; KNOWN],
}

impl<'a> Solver<'a> {
    pub(super) fn new(m: &'a Module, tree: &'a Tree, loops: &'a Loops, scratch: &'a mut DemandScratch) -> Self {
        let n = m.values.len();
        scratch.block.clear();
        scratch.block.resize(n, UNPLACED);
        if scratch.ord.len() < n {
            scratch.ord.resize(n, 0);
        }
        scratch.order.clear();
        scratch.demand.clear();
        scratch.demand.resize(n, Demand::Unread);
        scratch.steps.clear();
        scratch.steps.resize(n, 0);
        for u in scratch.picked.drain(..) {
            if let Some(slot) = scratch.picks.get_mut(u.index()) {
                *slot = None;
            }
        }
        if scratch.picks.len() < n {
            scratch.picks.resize(n, None);
        }
        for u in scratch.work.drain(..) {
            if let Some(slot) = scratch.queued.get_mut(u.index()) {
                *slot = false;
            }
        }
        if scratch.queued.len() < n {
            scratch.queued.resize(n, false);
        }
        scratch.monotone_exec.clear();
        scratch.monotone_exec.resize(m.blocks.len(), MONOTONE_UNCHECKED);
        let mut next_ord = 0u32;
        for &b in &tree.preorder {
            if !tree.dom.reachable(b) {
                break;
            }
            for &id in &m.blocks[b].instructions {
                let idx = id.index();
                scratch.block[idx] = b as u32;
                scratch.ord[idx] = next_ord;
                next_ord += 1;
                let v = &m.values[idx];
                if always_roots(v) {
                    // Always-root ops ignore `demand[u]`, so locking them at `Any` prevents redundant re-queuing.
                    scratch.demand[idx] = Demand::Any;
                    scratch.order.push(id);
                } else if is_leaf(v) {
                    scratch.demand[idx] = Demand::Any;
                } else {
                    scratch.order.push(id);
                }
            }
        }
        Self { m, tree, loops, cfg: None, scratch, cur_ord: u32::MAX, known: std::array::from_fn(|_| Cell::new(((ValueId(0), ValueId(0), 0), true))) }
    }

    pub(super) fn solve(&mut self) {
        self.cur_ord = u32::MAX;
        let tree = self.tree;
        let m = self.m;
        for &b_idx in &tree.preorder {
            if !tree.dom.reachable(b_idx) {
                break;
            }
            let b = &m.blocks[b_idx];
            self.raise_any(b.exec.0);
            match &b.terminator {
                super::super::super::cfg::Terminator::If { condition: c, .. }
                | super::super::super::cfg::Terminator::Switch { selector: c, .. } => self.raise_any(*c),
                _ => {}
            }
            for e in b.terminator.edges() {
                self.raise_any(e.exec.0);
            }
        }
        for idx in (0..self.scratch.order.len()).rev() {
            let u = self.scratch.order[idx];
            if self.scratch.demand[u.index()] != Demand::Unread {
                self.cur_ord = self.scratch.ord[u.index()];
                self.transfer(u);
            }
        }
        self.cur_ord = 0;
        while let Some(u) = self.scratch.work.pop() {
            self.scratch.queued[u.index()] = false;
            self.transfer(u);
        }
    }

    /// Runs of selects under one EXEC ask the same pair again and again.
    fn within(&self, a: ValueId, b: ValueId, depth: u32) -> bool {
        if a == b {
            return true;
        }
        let slot = &self.known[(a.0.wrapping_mul(31).wrapping_add(b.0) as usize) % KNOWN];
        let (key, holds) = slot.get();
        if key == (a, b, depth) {
            return holds;
        }
        let holds = fold::implies_in(self.m, self.loops, a, b, depth);
        slot.set(((a, b, depth), holds));
        holds
    }

    /// `d`'s definition dominates `x`'s, both placed in reachable blocks.
    fn dominates(&self, d: ValueId, x: ValueId) -> bool {
        let (bd, bx) = (self.scratch.block[d.index()], self.scratch.block[x.index()]);
        if bd == UNPLACED || bx == UNPLACED {
            return false;
        }
        if bd == bx {
            self.scratch.ord[d.index()] < self.scratch.ord[x.index()]
                || (self.m.values[d.index()].ty == Ty::Mask
                    && matches!(self.m.values[d.index()].op, Op::Phi(_))
                    && self.m.values[x.index()].ty.is_data()
                    && matches!(self.m.values[x.index()].op, Op::Phi(_)))
        } else {
            self.tree.dom.dominates(bd as usize, bx as usize)
        }
    }

    fn mask_for(&self, d: ValueId, x: ValueId) -> Demand {
        if self.dominates(d, x) {
            return Demand::Within(d);
        }
        let bx = self.scratch.block[x.index()];
        if bx != UNPLACED {
            let exec = self.m.blocks[bx as usize].exec.0;
            if self.dominates(exec, x) && self.within(d, exec, JOIN_DEPTH) {
                return Demand::Within(exec);
            }
        }
        Demand::Any
    }

    fn monotone_loop_exec(&mut self, h: usize) -> Option<ValueId> {
        match self.scratch.monotone_exec[h] {
            MONOTONE_UNCHECKED => {}
            MONOTONE_NONE => return None,
            id => return Some(ValueId(id)),
        }
        let cfg = *self.cfg.get_or_insert_with(|| self.tree.pre_hoist_cfg(self.m));
        let res = (|| {
            let body = cfg.loops.bodies.get(&h)?;
            if !body.iter().all(|&b| self.tree.dom.dominates(h, b)) {
                return None;
            }
            let eh = self.m.blocks[h].exec.0;
            let beh = self.scratch.block[eh.index()];
            if beh == UNPLACED {
                return None;
            }
            let beh = beh as usize;
            if beh == h {
                let v = &self.m.values[eh.index()];
                let Op::Phi(eh_arms) = &v.op else {
                    return None;
                };
                if v.ty != Ty::Mask || v.guard.is_some() {
                    return None;
                }
                let mut has_back = false;
                for &(edge, arm_val) in eh_arms {
                    if self.tree.dom.reachable(edge.from.0) && self.tree.dom.dominates(h, edge.from.0) {
                        has_back = true;
                        if !self.within(arm_val, eh, JOIN_DEPTH) {
                            return None;
                        }
                        let e = self.m.blocks[edge.from.0].terminator.edges().nth(edge.successor)?;
                        if e.to.0 != h || !self.within(e.exec.0, eh, JOIN_DEPTH) {
                            return None;
                        }
                    }
                }
                has_back.then_some(eh)
            } else if self.tree.dom.dominates(beh, h) {
                let mut has_back = false;
                for &p in &cfg.preds[h] {
                    if self.tree.dom.reachable(p) && self.tree.dom.dominates(h, p) {
                        for e in self.m.blocks[p].terminator.edges() {
                            if e.to.0 == h {
                                has_back = true;
                                if !self.within(e.exec.0, eh, JOIN_DEPTH) {
                                    return None;
                                }
                            }
                        }
                    }
                }
                has_back.then_some(eh)
            } else {
                None
            }
        })();
        self.scratch.monotone_exec[h] = res.map_or(MONOTONE_NONE, |v| v.0);
        res
    }

    fn narrow_and(&self, dm: ValueId, peer: ValueId, target: ValueId) -> Demand {
        if peer == dm {
            return self.mask_for(dm, target);
        }
        if self.within(peer, dm, JOIN_DEPTH) {
            let p = self.mask_for(peer, target);
            if p != Demand::Any { p } else { self.mask_for(dm, target) }
        } else if self.within(dm, peer, JOIN_DEPTH) {
            let p = self.mask_for(dm, target);
            if p != Demand::Any { p } else { self.mask_for(peer, target) }
        } else if matches!(self.m.values[peer.index()].op, Op::Mask(MaskOp::Ballot, _))
            && self.dominates(dm, target)
        {
            Demand::Within(dm)
        } else if self.dominates(peer, target) {
            Demand::Within(peer)
        } else if self.dominates(dm, target) {
            Demand::Within(dm)
        } else {
            let p = self.mask_for(dm, target);
            if p != Demand::Any { p } else { self.mask_for(peer, target) }
        }
    }

    fn join(&self, old: Demand, new: Demand) -> Demand {
        match (old, new) {
            (Demand::Any, _) | (_, Demand::Any) => Demand::Any,
            (Demand::Unread, d) | (d, Demand::Unread) => d,
            (Demand::Within(a), Demand::Within(b)) if self.within(b, a, JOIN_DEPTH) => {
                Demand::Within(a)
            }
            (Demand::Within(a), Demand::Within(b)) if self.within(a, b, JOIN_DEPTH) => {
                Demand::Within(b)
            }
            _ => Demand::Any,
        }
    }

    #[inline(always)]
    fn is_any(&self, x: ValueId) -> bool {
        self.scratch.demand.get(x.index()).is_none_or(|&d| d == Demand::Any)
    }

    #[inline(always)]
    fn enqueue_if_needed(&mut self, x: ValueId, i: usize) {
        if self.scratch.block[i] != UNPLACED
            && self.scratch.ord[i] >= self.cur_ord
            && !self.scratch.queued[i]
        {
            self.scratch.queued[i] = true;
            self.scratch.work.push(x);
        }
    }

    #[inline(always)]
    fn raise_any(&mut self, x: ValueId) {
        let i = x.index();
        let Some(slot) = self.scratch.demand.get_mut(i) else {
            return;
        };
        if *slot == Demand::Any {
            return;
        }
        *slot = Demand::Any;
        self.enqueue_if_needed(x, i);
    }

    #[inline(always)]
    fn raise_within(&mut self, x: ValueId, dm: ValueId) {
        let i = x.index();
        let Some(&old) = self.scratch.demand.get(i) else {
            return;
        };
        if old == Demand::Any || old == Demand::Within(dm) {
            return;
        }
        let d = self.mask_for(dm, x);
        self.raise(x, d);
    }

    fn raise(&mut self, x: ValueId, d: Demand) {
        let i = x.index();
        let Some(&old) = self.scratch.demand.get(i) else {
            return;
        };
        if old == Demand::Any || d == Demand::Unread || d == old {
            return;
        }
        let mut new = if d == Demand::Any || old == Demand::Unread {
            d
        } else {
            self.join(old, d)
        };
        if new == old {
            return;
        }
        if matches!(new, Demand::Within(_)) {
            self.scratch.steps[i] += 1;
            if self.scratch.steps[i] > MASK_STEPS {
                new = Demand::Any;
            }
        }
        self.scratch.demand[i] = new;
        self.enqueue_if_needed(x, i);
    }

    fn transfer(&mut self, u: ValueId) {
        let m = self.m;
        let v = &m.values[u.index()];
        if let Some(g) = v.guard {
            self.raise_any(g.0);
        }
        let d = self.scratch.demand[u.index()];
        match &v.op {
            Op::Mem(a) => self.mem(u, a),
            Op::Io(io) => {
                let (after, lanes) = (io.after.0, io.lanes.0);
                let within = (!matches!(io.op, super::super::super::ir::IoOp::VertexFetch { .. }))
                    .then(|| fold::lane_reads(m, u))
                    .flatten();
                self.raise_any(after);
                self.raise_any(lanes);
                v.op.for_each_operand(|x| {
                    if x != after && x != lanes {
                        match within {
                            Some(l) => self.raise_within(x, l),
                            None => self.raise_any(x),
                        }
                    }
                });
            }
            Op::Phi(arms) if v.ty.is_data() && v.guard.is_none() => match d {
                Demand::Unread => {}
                Demand::Any => arms.iter().for_each(|&(_, a)| self.raise_any(a)),
                Demand::Within(dm) => {
                    if arms.iter().all(|&(_, a)| self.is_any(a)) {
                        return;
                    }
                    // Over a back edge the reader sees a later instance of a mask placed in the phi's own block.
                    let (h, bd) = (self.scratch.block[u.index()], self.scratch.block[dm.index()]);
                    let outside = h != UNPLACED
                        && bd != UNPLACED
                        && bd != h
                        && self.tree.dom.dominates(bd as usize, h as usize);
                    if outside {
                        for &(_, a) in arms {
                            self.raise_within(a, dm);
                        }
                    } else if h != UNPLACED
                        && let Some(eh) = self.monotone_loop_exec(h as usize)
                        && self.within(dm, eh, JOIN_DEPTH)
                    {
                        for &(edge, a) in arms {
                            if self.is_any(a) {
                                continue;
                            }
                            let is_back = self.tree.dom.reachable(edge.from.0)
                                && self.tree.dom.dominates(h as usize, edge.from.0);
                            if is_back {
                                self.raise_within(a, eh);
                            } else {
                                self.raise_any(a);
                            }
                        }
                    } else {
                        arms.iter().for_each(|&(_, a)| self.raise_any(a));
                    }
                }
            },
            Op::Select { condition, yes, no }
                if v.ty.is_data() && v.guard.is_none() && yes != no =>
            {
                self.select(u, *condition, *yes, *no, d)
            }
            Op::Select { condition, yes, no } if v.ty == Ty::Mask && v.guard.is_none() => match d {
                Demand::Unread => {}
                Demand::Any => {
                    self.raise_any(*condition);
                    self.raise_any(*yes);
                    self.raise_any(*no);
                }
                Demand::Within(dm) => {
                    self.raise_any(*condition);
                    self.raise_within(*yes, dm);
                    self.raise_within(*no, dm);
                }
            },
            Op::Mask(MaskOp::And, args) if v.guard.is_none() => match d {
                Demand::Unread => {}
                Demand::Any => {
                    if let &[a, b] = args.as_slice() {
                        self.raise_within(a, b);
                        self.raise_within(b, a);
                    } else {
                        args.as_slice().iter().for_each(|&x| self.raise_any(x));
                    }
                }
                Demand::Within(dm) => {
                    if let &[a, b] = args.as_slice() {
                        if !self.is_any(a) {
                            let da = self.narrow_and(dm, b, a);
                            self.raise(a, da);
                        }
                        if !self.is_any(b) {
                            let db = self.narrow_and(dm, a, b);
                            self.raise(b, db);
                        }
                    } else {
                        args.as_slice().iter().for_each(|&x| self.raise_any(x));
                    }
                }
            },
            Op::Mask(MaskOp::AndN2, args) if v.guard.is_none() => match d {
                Demand::Unread => {}
                Demand::Any => {
                    if let &[a, b] = args.as_slice() {
                        self.raise_any(a);
                        self.raise_within(b, a);
                    } else {
                        args.as_slice().iter().for_each(|&x| self.raise_any(x));
                    }
                }
                Demand::Within(dm) => {
                    if let &[a, b] = args.as_slice() {
                        self.raise_within(a, dm);
                        if !self.is_any(b) {
                            let db = self.narrow_and(dm, a, b);
                            self.raise(b, db);
                        }
                    } else {
                        args.as_slice().iter().for_each(|&x| self.raise_any(x));
                    }
                }
            },
            Op::Mask(
                MaskOp::Ballot
                | MaskOp::LaneBit
                | MaskOp::Or
                | MaskOp::Xor
                | MaskOp::Not
                | MaskOp::Nand
                | MaskOp::Nor
                | MaskOp::Xnor
                | MaskOp::OrN2,
                args,
            ) if v.guard.is_none() => match d {
                Demand::Unread => {}
                Demand::Any => args.as_slice().iter().for_each(|&x| self.raise_any(x)),
                Demand::Within(dm) => args.as_slice().iter().for_each(|&x| self.raise_within(x, dm)),
            },
            op if v.guard.is_none() && lanewise(op) => match d {
                Demand::Unread => {}
                Demand::Any => op.for_each_operand(|x| self.raise_any(x)),
                Demand::Within(dm) => op.for_each_operand(|x| self.raise_within(x, dm)),
            },
            op => op.for_each_operand(|x| self.raise_any(x)),
        }
    }

    /// Only the data of a per-lane non-private access narrows to its lanes; mem2reg reshapes private stores itself.
    fn mem(&mut self, u: ValueId, a: &MemAccess) {
        let within = (a.space != MemSpace::Private)
            .then(|| fold::lane_reads(self.m, u))
            .flatten();
        for x in [
            Some(a.after.0),
            Some(a.lanes.0),
            a.descriptor,
            a.sampler,
            a.guard,
        ]
        .into_iter()
        .flatten()
        {
            self.raise_any(x);
        }
        let addr_within = within.filter(|_| match a.op {
            MemOp::Image(_) => true,
            MemOp::Load | MemOp::Store | MemOp::Atomic { .. } => {
                a.space == MemSpace::Buffer
                    && a.descriptor.is_some()
                    && matches!(a.address, Address::Offset { .. })
            }
            MemOp::Bvh => false,
        });
        address_operands(&a.address, |x| match addr_within {
            Some(l) => self.raise_within(x, l),
            None => self.raise_any(x),
        });
        for &x in a.data.as_slice() {
            match within {
                Some(l) => self.raise_within(x, l),
                None => self.raise_any(x),
            }
        }
    }

    fn select(&mut self, u: ValueId, condition: ValueId, yes: ValueId, no: ValueId, d: Demand) {
        let Demand::Within(dm) = d else {
            self.scratch.picks[u.index()] = None;
            if d == Demand::Any {
                self.raise_any(condition);
                if !self.is_any(yes) || !self.is_any(no) {
                    if let Some((mc, negated)) = lane_cond(self.m, condition) {
                        let (taken, other) = if negated { (no, yes) } else { (yes, no) };
                        self.raise_within(taken, mc);
                        self.raise_any(other);
                    } else {
                        self.raise_any(yes);
                        self.raise_any(no);
                    }
                }
            }
            return;
        };
        let cond = lane_cond(self.m, condition);
        let pick = cond.and_then(|(mc, negated)| {
            let bit = if self.within(dm, mc, DECIDE_DEPTH) {
                true
            } else if self.disjoint(dm, mc) {
                false
            } else {
                return None;
            };
            Some(if bit != negated { Arm::Yes } else { Arm::No })
        });
        let slot = &mut self.scratch.picks[u.index()];
        let was_none = slot.is_none();
        *slot = pick;
        if pick.is_some() && was_none {
            self.scratch.picked.push(u);
        }
        match pick {
            Some(Arm::Yes) => self.raise_within(yes, dm),
            Some(Arm::No) => self.raise_within(no, dm),
            None => {
                self.raise_within(condition, dm);
                // The arm `LaneBit(mc)` selects is read only on `dm ∩ mc`, so `mc` bounds it when it is narrower or more local.
                let (taken, other) = match cond {
                    Some((_, false)) => (yes, no),
                    Some((_, true)) => (no, yes),
                    None => (yes, no),
                };
                if !self.is_any(taken) {
                    let narrow = cond
                        .map(|(mc, _)| mc)
                        .filter(|&mc| {
                            self.dominates(mc, taken)
                                && (matches!(self.m.values[dm.index()].op, Op::EntryExec)
                                    || self.dominates(dm, mc)
                                    || self.within(mc, dm, JOIN_DEPTH))
                        })
                        .map_or_else(|| self.mask_for(dm, taken), Demand::Within);
                    self.raise(taken, narrow);
                }
                self.raise_within(other, dm);
            }
        }
    }

    fn disjoint(&self, a: ValueId, b: ValueId) -> bool {
        self.excludes(a, b) || self.excludes(b, a)
    }

    /// `a ∩ b = ∅` from `a`'s shape: `a` empty, `a = AndN2(_, x)` or `Not(x)` with `b ⊆ x`.
    fn excludes(&self, a: ValueId, b: ValueId) -> bool {
        let v = &self.m.values[a.index()];
        if v.guard.is_some() {
            return false;
        }
        match &v.op {
            Op::Bits(0) => true,
            Op::Mask(MaskOp::AndN2, args) => {
                matches!(args.as_slice(), &[_, x] if self.within(b, x, JOIN_DEPTH))
            }
            Op::Mask(MaskOp::Not, args) => {
                matches!(args.as_slice(), &[x] if self.within(b, x, JOIN_DEPTH))
            }
            _ => false,
        }
    }
}

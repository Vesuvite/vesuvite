//! What each block knows about the thread that runs it: `Bool` values decided by the branches above, and `Bool` phis that never change.
//! Only for a module whose branches already test the thread's own bits.
use super::super::cfg::{Dominance, Terminator};
use super::super::ir::{FxMap, Module, Op, Ty, ValueId};
use super::bits::Twins;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Known {
    /// Not reached yet by the fixed point.
    Nothing,
    Is(bool),
    Varies,
}

impl Known {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Known::Nothing, x) | (x, Known::Nothing) => x,
            (a, b) if a == b => a,
            _ => Known::Varies,
        }
    }
}

pub(super) struct Facts {
    decided: Vec<FxMap<ValueId, bool>>,
    phis: FxMap<ValueId, Known>,
    yes: ValueId,
    no: ValueId,
}

impl Facts {
    pub(super) fn of(m: &Module, twins: &Twins) -> Self {
        let dom = Dominance::forward(m);
        let mut preds = vec![0u32; m.blocks.len()];
        for b in &m.blocks {
            b.terminator.edges().for_each(|e| preds[e.to.0] += 1);
        }
        let mut s = Self { decided: vec![FxMap::default(); m.blocks.len()], phis: FxMap::default(), yes: twins.yes, no: twins.no };
        let mut from: FxMap<usize, (ValueId, bool)> = FxMap::default();
        for b in &m.blocks {
            if let Terminator::If { condition, yes, no } = b.terminator
                && yes.to != no.to
            {
                for (e, val) in [(yes, true), (no, false)] {
                    if preds[e.to.0] == 1 {
                        from.insert(e.to.0, (condition, val));
                    }
                }
            }
        }
        let mut order: Vec<usize> = (0..m.blocks.len()).filter(|&b| dom.reachable(b)).collect();
        order.sort_by_key(|&b| dom.rpo(b));
        for &b in &order {
            let mut known = dom.idom(b).filter(|&d| d != b).map(|d| s.decided[d].clone()).unwrap_or_default();
            if let Some(&(c, val)) = from.get(&b) {
                s.imply(m, &mut known, c, val);
            }
            s.decided[b] = known;
        }
        let bools: Vec<(ValueId, Vec<(usize, ValueId)>)> = order
            .iter()
            .flat_map(|&b| &m.blocks[b].instructions)
            .filter_map(|&id| match &m.values[id.index()].op {
                Op::Phi(arms) if m.values[id.index()].ty == Ty::BOOL => Some((id, arms.iter().map(|(e, a)| (e.from.0, *a)).collect())),
                _ => None,
            })
            .collect();
        for (id, _) in &bools {
            s.phis.insert(*id, Known::Nothing);
        }
        loop {
            let mut changed = false;
            for (id, arms) in &bools {
                let new = arms.iter().map(|&(b, a)| s.at(m, b, a)).fold(Known::Nothing, Known::meet).meet(s.phis[id]);
                changed |= s.phis.insert(*id, new) != Some(new);
            }
            if !changed {
                return s;
            }
        }
    }

    /// What a thread in block `b` knows once `v` is also known to be `val`.
    pub(super) fn assuming(&self, m: &Module, b: usize, v: ValueId, val: bool) -> FxMap<ValueId, bool> {
        let mut known = self.decided[b].clone();
        self.imply(m, &mut known, v, val);
        known
    }

    /// The same for several values at once.
    pub(super) fn assuming_all(&self, m: &Module, b: usize, facts: &[(ValueId, bool)]) -> FxMap<ValueId, bool> {
        let mut known = self.decided[b].clone();
        // Twice, as one fact may settle an arm that another waits for.
        for &(v, val) in facts.iter().chain(facts) {
            self.imply(m, &mut known, v, val);
        }
        known
    }

    pub(super) fn decided(&self, b: usize) -> &FxMap<ValueId, bool> {
        &self.decided[b]
    }

    /// No thread in block `b` can have `v` equal to `val`.
    pub(super) fn contradicts(&self, m: &Module, b: usize, v: ValueId, val: bool) -> bool {
        self.at(m, b, v) == Known::Is(!val)
    }

    /// What `v` is under `known`.
    pub(super) fn under(&self, m: &Module, known: &FxMap<ValueId, bool>, v: ValueId) -> Known {
        self.walk(m, known, v, &mut FxMap::default(), 200)
    }

    fn imply(&self, m: &Module, known: &mut FxMap<ValueId, bool>, v: ValueId, val: bool) {
        if v == self.yes || v == self.no {
            return;
        }
        known.insert(v, val);
        let Op::Select { condition, yes, no } = m.values[v.index()].op else { return };
        let constant = |x: ValueId| match m.values[x.index()].op {
            Op::Bits(k) => Some(k & 1 != 0),
            _ => match self.walk(m, known, x, &mut FxMap::default(), 24) {
                Known::Is(k) => Some(k),
                _ => None,
            },
        };
        let (yes_is, no_is) = (constant(yes), constant(no));
        match (yes_is, no_is) {
            (Some(y), Some(n)) if y != n => self.imply(m, known, condition, y == val),
            (Some(y), None) if y != val => {
                self.imply(m, known, condition, false);
                self.imply(m, known, no, val);
            }
            (None, Some(n)) if n != val => {
                self.imply(m, known, condition, true);
                self.imply(m, known, yes, val);
            }
            _ => {}
        }
    }

    /// What `v` is for every thread at the end of block `b`.
    pub(super) fn at(&self, m: &Module, b: usize, v: ValueId) -> Known {
        self.walk(m, &self.decided[b], v, &mut FxMap::default(), 200)
    }

    fn walk(&self, m: &Module, known: &FxMap<ValueId, bool>, v: ValueId, memo: &mut FxMap<ValueId, Known>, depth: u8) -> Known {
        if let Some(&k) = known.get(&v) {
            return Known::Is(k);
        }
        if let Some(&k) = memo.get(&v) {
            return k;
        }
        let r = match m.values[v.index()].op {
            Op::Bits(k) => Known::Is(k & 1 != 0),
            Op::Phi(_) => self.phis.get(&v).copied().unwrap_or(Known::Varies),
            Op::Select { condition, yes, no } if depth > 0 => match self.walk(m, known, condition, memo, depth - 1) {
                Known::Is(true) => self.walk(m, known, yes, memo, depth - 1),
                Known::Is(false) => self.walk(m, known, no, memo, depth - 1),
                Known::Nothing => Known::Nothing,
                Known::Varies => match (self.walk(m, known, yes, memo, depth - 1), self.walk(m, known, no, memo, depth - 1)) {
                    (Known::Nothing, _) | (_, Known::Nothing) => Known::Nothing,
                    (a, b) => a.meet(b),
                },
            },
            _ => Known::Varies,
        };
        memo.insert(v, r);
        r
    }

    /// `v` without the parts block `b` already knows.
    pub(super) fn residual(&self, m: &Module, b: usize, v: ValueId) -> ValueId {
        let mut v = v;
        for _ in 0..200 {
            match self.at(m, b, v) {
                Known::Is(true) => return self.yes,
                Known::Is(false) => return self.no,
                _ => {}
            }
            let Op::Select { condition, yes, no } = m.values[v.index()].op else { return v };
            let (c, y, n) = (self.at(m, b, condition), self.at(m, b, yes), self.at(m, b, no));
            v = match (c, y, n) {
                (Known::Is(true), ..) => yes,
                (Known::Is(false), ..) => no,
                (_, Known::Is(true), Known::Is(false)) => condition,
                _ => return v,
            };
        }
        v
    }
}

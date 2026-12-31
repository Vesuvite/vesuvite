//! A `Bool` twin for every lane mask: the thread's own bit, followed through phis, selects, mask logic and mask words.
use super::super::ir::{Args, CmpOp, FxMap, FxSet, IntOp, MaskOp, Module, Op, Ty, Value, ValueId};
use super::super::opt::ones;

pub(super) struct Bits<'m> {
    m: &'m mut Module,
    twin: FxMap<ValueId, ValueId>,
    /// New values to place right after the one they were made for.
    after: FxMap<ValueId, Vec<ValueId>>,
    yes: ValueId,
    no: ValueId,
}

/// A wave-wide question and the running thread's own answer. They differ only where the thread is alone in saying no:
/// `value` is then `!empty` and `own` is `empty`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Vote {
    pub value: ValueId,
    pub own: ValueId,
    /// The vote asks whether the mask is empty.
    pub empty: bool,
}

/// The finished twins: `Bool` of each mask, and the two constants.
pub(super) struct Twins {
    pub of: FxMap<ValueId, ValueId>,
    pub yes: ValueId,
    pub no: ValueId,
}

impl<'m> Bits<'m> {
    pub(super) fn new(m: &'m mut Module) -> Self {
        let mut s = Self { m, twin: FxMap::default(), after: FxMap::default(), yes: ValueId(0), no: ValueId(0) };
        s.yes = s.push(0, Ty::BOOL, Op::Bits(1));
        s.no = s.push(0, Ty::BOOL, Op::Bits(0));
        s
    }

    fn push(&mut self, offset: usize, ty: Ty, op: Op) -> ValueId {
        self.m.values.push(Value { offset, ty, op, guard: None });
        ValueId(self.m.values.len() as u32 - 1)
    }

    fn make(&mut self, at: ValueId, ty: Ty, op: Op) -> ValueId {
        let id = self.push(self.m.values[at.index()].offset, ty, op);
        self.after.entry(at).or_default().push(id);
        id
    }

    fn select(&mut self, at: ValueId, condition: ValueId, yes: ValueId, no: ValueId) -> ValueId {
        if yes == no {
            return yes;
        }
        if yes == self.yes && no == self.no {
            return condition;
        }
        match condition {
            c if c == self.yes => yes,
            c if c == self.no => no,
            _ => self.make(at, Ty::BOOL, Op::Select { condition, yes, no }),
        }
    }

    fn not(&mut self, at: ValueId, x: ValueId) -> ValueId {
        let (yes, no) = (self.yes, self.no);
        self.select(at, x, no, yes)
    }

    fn logic(&mut self, at: ValueId, op: MaskOp, a: &[ValueId]) -> Option<ValueId> {
        let x = self.bit(a[0]);
        if op == MaskOp::Not {
            return Some(self.not(at, x));
        }
        let y = self.bit(*a.get(1)?);
        let (t, f) = (self.yes, self.no);
        Some(match op {
            MaskOp::And => self.select(at, x, y, f),
            MaskOp::Or => self.select(at, x, t, y),
            MaskOp::AndN2 => {
                let n = self.not(at, y);
                self.select(at, x, n, f)
            }
            MaskOp::OrN2 => {
                let n = self.not(at, y);
                self.select(at, x, t, n)
            }
            MaskOp::Xor | MaskOp::Xnor => {
                let n = self.not(at, y);
                if op == MaskOp::Xor { self.select(at, x, n, y) } else { self.select(at, x, y, n) }
            }
            MaskOp::Nand => {
                let n = self.not(at, y);
                self.select(at, x, n, t)
            }
            MaskOp::Nor => {
                let n = self.not(at, y);
                self.select(at, x, f, n)
            }
            _ => return None,
        })
    }

    /// `w` is built only from mask words, and from at least one.
    fn mask_word(&self, w: ValueId) -> bool {
        let guest = if self.m.guest.lanes() == 32 { Ty::U32 } else { Ty::U64 };
        let (mut seen, mut work, mut leaf) = (FxSet::default(), vec![w], false);
        while let Some(x) = work.pop() {
            if !seen.insert(x) {
                continue;
            }
            let v = &self.m.values[x.index()];
            if v.guard.is_some() || v.ty != guest {
                return false;
            }
            match &v.op {
                Op::Mask(MaskOp::ToBits, _) => leaf = true,
                Op::Bits(k) if *k == 0 || *k == ones(self.m.guest) => {}
                Op::Int(op, a) if word_logic(*op).is_some() => work.extend(a.as_slice()),
                Op::Phi(arms) => work.extend(arms.iter().map(|a| a.1)),
                Op::Select { yes, no, .. } => work.extend([*yes, *no]),
                _ => return false,
            }
        }
        leaf
    }

    pub(super) fn bit(&mut self, v: ValueId) -> ValueId {
        if let Some(&b) = self.twin.get(&v) {
            return b;
        }
        let value = self.m.values[v.index()].clone();
        let made = match &value.op {
            _ if value.guard.is_some() => None,
            Op::EntryExec | Op::Mask(MaskOp::Launch, _) => Some(self.yes),
            Op::Bits(0) => Some(self.no),
            Op::Bits(k) if *k == ones(self.m.guest) => Some(self.yes),
            Op::Phi(arms) => {
                let id = self.make(v, Ty::BOOL, Op::Phi(Vec::new()));
                self.twin.insert(v, id);
                let arms = arms.iter().map(|&(e, a)| (e, self.bit(a))).collect();
                self.m.values[id.index()].op = Op::Phi(arms);
                return id;
            }
            Op::Select { condition, yes, no } => {
                let (y, n) = (self.bit(*yes), self.bit(*no));
                Some(self.select(v, *condition, y, n))
            }
            Op::Mask(MaskOp::Ballot, a) => Some(a.as_slice()[0]),
            Op::Mask(MaskOp::ToBits, a) => Some(self.bit(a.as_slice()[0])),
            Op::Mask(MaskOp::FromBits, a) if self.mask_word(a.as_slice()[0]) => Some(self.bit(a.as_slice()[0])),
            Op::Mask(op, a) if !a.as_slice().is_empty() => self.logic(v, *op, a.as_slice()),
            Op::Int(op, a) => word_logic(*op).and_then(|op| self.logic(v, op, a.as_slice())),
            _ => None,
        };
        let b = made.unwrap_or_else(|| {
            let mask = if value.ty == Ty::Mask { v } else { self.make(v, Ty::Mask, Op::Mask(MaskOp::FromBits, Args::new(&[v]))) };
            self.make(v, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[mask])))
        });
        self.twin.insert(v, b);
        b
    }

    /// The mask whose lanes `w` counts.
    fn counted(&self, w: ValueId) -> Option<ValueId> {
        let op = |v: ValueId| &self.m.values[v.index()].op;
        let word = |v: ValueId| match op(v) {
            Op::Int(IntOp::PopCount, a) => match op(a.as_slice()[0]) {
                Op::Extract { value, index } => Some((*value, *index)),
                _ => Some((a.as_slice()[0], 2)),
            },
            _ => None,
        };
        let bits = |v: ValueId| match op(v) {
            Op::Mask(MaskOp::ToBits, a) => Some(a.as_slice()[0]),
            _ => None,
        };
        match op(w) {
            Op::Mask(MaskOp::Count, a) => Some(a.as_slice()[0]),
            Op::Int(IntOp::PopCount, _) => word(w).filter(|x| x.1 == 2).and_then(|x| bits(x.0)),
            Op::Int(IntOp::Add, a) => match (word(a.as_slice()[0])?, word(a.as_slice()[1])?) {
                ((x, i), (y, j)) if x == y && i + j == 1 => bits(x),
                _ => None,
            },
            _ => None,
        }
    }

    /// The vote `v` takes: which mask it asks about, and whether it asks for an empty one.
    fn vote(&self, v: ValueId) -> Option<(ValueId, bool)> {
        let value = &self.m.values[v.index()];
        if value.guard.is_some() {
            return None;
        }
        match &value.op {
            Op::Mask(MaskOp::Any, a) => Some((a.as_slice()[0], false)),
            Op::Int(IntOp::Cmp { op: op @ (CmpOp::Lg | CmpOp::Eq), .. }, a) => {
                let &[x, y] = a.as_slice() else { return None };
                let zero = |x: ValueId| matches!(self.m.values[x.index()].op, Op::Bits(0));
                let w = if zero(y) { x } else if zero(x) { y } else { return None };
                let mask = self.counted(w).or_else(|| self.mask_word(w).then_some(w))?;
                Some((mask, *op == CmpOp::Eq))
            }
            _ => None,
        }
    }

    /// A twin for every lane mask, and every vote with the bit that answers it for the thread alone.
    pub(super) fn twin_everything(&mut self) -> Vec<Vote> {
        let mut votes = Vec::new();
        for i in 0..self.m.values.len() {
            let id = ValueId(i as u32);
            if self.m.values[i].ty == Ty::Mask {
                self.bit(id);
            } else if let Some((mask, empty)) = self.vote(id) {
                let bit = self.bit(mask);
                let own = if empty { self.not(id, bit) } else { bit };
                votes.push(Vote { value: id, own, empty });
            }
        }
        votes
    }

    /// Reads the twin wherever something asked for the lane's bit of a mask: the same value, in the wave too.
    fn read_twins(m: &mut Module, twin: &mut FxMap<ValueId, ValueId>, votes: &mut [Vote]) {
        let mut to: FxMap<ValueId, ValueId> = FxMap::default();
        for (i, v) in m.values.iter().enumerate() {
            if let Op::Mask(MaskOp::LaneBit, a) = v.op
                && v.guard.is_none()
                && let Some(&b) = twin.get(&a.as_slice()[0])
                && b.index() != i
            {
                to.insert(ValueId(i as u32), b);
            }
        }
        let follow = |v: &mut ValueId| {
            for _ in 0..16 {
                match to.get(v) {
                    Some(&n) => *v = n,
                    None => break,
                }
            }
        };
        m.for_each_use_mut(|_, v| follow(v));
        // A twin can itself be such a read.
        twin.values_mut().for_each(follow);
        votes.iter_mut().for_each(|v| follow(&mut v.own));
    }

    pub(super) fn place(mut self, votes: &mut [Vote]) -> Twins {
        let (m, mut after) = (self.m, std::mem::take(&mut self.after));
        for b in 0..m.blocks.len() {
            let old = std::mem::take(&mut m.blocks[b].instructions);
            let (mut phis, mut rest) = (Vec::new(), Vec::new());
            if b == m.entry.0 {
                rest.extend([self.yes, self.no]);
            }
            for id in old {
                let new = after.remove(&id).unwrap_or_default();
                for id in std::iter::once(id).chain(new) {
                    let list = if matches!(m.values[id.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)) { &mut phis } else { &mut rest };
                    list.push(id);
                }
            }
            phis.extend(rest);
            m.blocks[b].instructions = phis;
        }
        Self::read_twins(m, &mut self.twin, votes);
        Twins { of: self.twin, yes: self.yes, no: self.no }
    }
}

fn word_logic(op: IntOp) -> Option<MaskOp> {
    Some(match op {
        IntOp::And => MaskOp::And,
        IntOp::Or => MaskOp::Or,
        IntOp::Xor => MaskOp::Xor,
        IntOp::Not => MaskOp::Not,
        IntOp::AndN2 => MaskOp::AndN2,
        IntOp::OrN2 => MaskOp::OrN2,
        IntOp::Nand => MaskOp::Nand,
        IntOp::Nor => MaskOp::Nor,
        IntOp::Xnor => MaskOp::Xnor,
        _ => return None,
    })
}

//! Makes the module one thread runs: votes and one-lane reads answered by the thread, lane masks reduced to its own bit.
use super::super::cfg::Terminator;
use super::super::ir::{Args, ExecMask, FxMap, MaskOp, Module, Op, Ty, UseSite, Value, ValueId};
use super::bits::{Twins, Vote};
use super::known::Facts;
use super::reads::OneLane;

/// The wave's module with every vote and one-lane read replaced; nothing else moves.
pub(super) fn answer(m: &Module, votes: &[Vote], reads: &[OneLane]) -> Module {
    let mut t = m.clone();
    let mut to: FxMap<ValueId, ValueId> = votes.iter().map(|v| (v.value, v.own)).collect();
    to.extend(reads.iter().map(|r| (r.read, r.source)));
    t.for_each_use_mut(|_, v| {
        for _ in 0..64 {
            match to.get(v) {
                Some(&n) => *v = n,
                None => break,
            }
        }
    });
    t
}

struct Reduce<'a> {
    t: &'a mut Module,
    facts: &'a Facts,
    twins: &'a Twins,
    everyone: ValueId,
}

impl Reduce<'_> {
    /// `mask` for a thread in block `b`: only what that thread does not know yet.
    fn lanes(&mut self, b: usize, mask: ValueId, new: &mut Vec<ValueId>) -> ValueId {
        let Some(&bit) = self.twins.of.get(&mask) else { return mask };
        let rest = self.facts.residual(self.t, b, bit);
        if rest == self.twins.yes {
            return self.everyone;
        }
        self.t.values.push(Value { offset: 0, ty: Ty::Mask, op: Op::Mask(MaskOp::Ballot, Args::new(&[rest])), guard: None });
        let id = ValueId(self.t.values.len() as u32 - 1);
        new.push(id);
        id
    }

    fn value(&mut self, b: usize, id: ValueId, new: &mut Vec<ValueId>) {
        let i = id.index();
        let wave_level = self.t.values[i].op.traits().wave_level;
        let lanes = match &self.t.values[i].op {
            Op::Mem(a) => Some(a.lanes.0),
            Op::Io(a) if !wave_level => Some(a.lanes.0),
            _ => None,
        };
        if let Some(lanes) = lanes {
            let lanes = ExecMask(self.lanes(b, lanes, new));
            match &mut self.t.values[i].op {
                Op::Mem(a) => a.lanes = lanes,
                Op::Io(a) => a.lanes = lanes,
                _ => {}
            }
        } else if let Op::Io(a) = &mut self.t.values[i].op {
            a.lanes = ExecMask(self.everyone);
        }
        if let Some(g) = self.t.values[i].guard {
            let lanes = self.lanes(b, g.0, new);
            self.t.values[i].guard = (lanes != self.everyone).then_some(ExecMask(lanes));
        }
        let mut reads: Vec<(UseSite, ValueId)> = Vec::new();
        self.t.for_each_value_use_mut(id, |site, v| reads.push((site, *v)));
        let mut to: Vec<(UseSite, ValueId)> = Vec::new();
        for (site, v) in reads {
            if self.t.values[v.index()].ty == Ty::BOOL {
                let block = if let UseSite::PhiArm(_, e) = site { e.from.0 } else { b };
                let rest = self.facts.residual(self.t, block, v);
                if rest != v {
                    to.push((site, rest));
                }
            }
        }
        self.t.for_each_value_use_mut(id, |site, v| {
            if let Some((_, n)) = to.iter().find(|(s, _)| *s == site) {
                *v = *n;
            }
        });
    }
}

/// Takes the lane masks out of `t`: accesses and guards by the thread's bit, every block for everyone who gets there.
pub(super) fn reduce(t: &mut Module, facts: &Facts, twins: &Twins) {
    let everyone = t.blocks[t.entry.0].exec.0;
    let mut r = Reduce { t, facts, twins, everyone };
    let mut inserts: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    for b in 0..r.t.blocks.len() {
        for id in r.t.blocks[b].instructions.clone() {
            let mut new = Vec::new();
            r.value(b, id, &mut new);
            if !new.is_empty() {
                inserts.insert(id, new);
            }
        }
        if let Terminator::If { condition, .. } = r.t.blocks[b].terminator {
            let rest = r.facts.residual(r.t, b, condition);
            if let Terminator::If { condition, .. } = &mut r.t.blocks[b].terminator {
                *condition = rest;
            }
        }
    }
    for block in &mut r.t.blocks {
        let old = std::mem::take(&mut block.instructions);
        block.instructions = old.into_iter().flat_map(|id| inserts.remove(&id).unwrap_or_default().into_iter().chain([id])).collect();
        block.exec = ExecMask(everyone);
        for e in block.terminator.edges_mut() {
            e.exec = ExecMask(everyone);
        }
    }
}

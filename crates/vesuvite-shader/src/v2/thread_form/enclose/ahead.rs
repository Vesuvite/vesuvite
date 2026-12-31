//! What of a stretch every thread still computes, and what a skipping thread holds in the rest.
use super::super::super::ir::{ExecMask, FxMap, FxSet, Module, Op, Ty, ValueId};
use super::super::known::Known;
use super::plan::{Gain, Region, Sequences, Stretch, What};
use super::{Now, edit};

/// What a value of the stretch is for a thread that skips it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Idle {
    Bits(u64),
    /// A value from in front of the stretch.
    Front(ValueId),
}

/// A value read behind the stretch.
pub(super) struct Escape {
    pub value: ValueId,
    pub idle: Idle,
    /// The thread held just that before.
    pub exact: bool,
}

pub(super) struct Ahead {
    /// Values that move in front, in program order.
    pub moved: Vec<ValueId>,
    pub escapes: Vec<Escape>,
    /// What stays inside.
    pub gain: Gain,
}

struct Mover<'a> {
    now: &'a Now<'a>,
    region: &'a Region,
    /// The step each value inside belongs to.
    step_of: FxMap<ValueId, usize>,
    /// Values that are steps of their own.
    alone: FxSet<ValueId>,
    /// The first step that writes something or could.
    writes: usize,
    moved: FxSet<ValueId>,
}

fn reads(m: &Module, v: ValueId, mut visit: impl FnMut(ValueId)) {
    let value = &m.values[v.index()];
    if let Op::Loaded(e) = value.op {
        visit(e.0);
    } else {
        value.op.for_each_operand(|o| {
            if m.values[o.index()].ty != Ty::Effect {
                visit(o);
            }
        });
    }
    if let Some(ExecMask(g)) = value.guard {
        visit(g);
    }
}

impl Mover<'_> {
    /// Moves `v` and all it is made of, or names the step that holds it back.
    fn bring(&mut self, v: ValueId) -> Result<(), usize> {
        let m = self.now.m;
        let (mut found, mut work) = (Vec::new(), vec![v]);
        let mut seen: FxSet<ValueId> = FxSet::default();
        while let Some(v) = work.pop() {
            if !self.region.inside[v.index()] || self.moved.contains(&v) || !seen.insert(v) {
                continue;
            }
            let step = self.step_of.get(&v).copied().unwrap_or(0);
            let op = &m.values[v.index()].op;
            // A load may pass other loads, never a write.
            let stays = !self.alone.contains(&v) || op.is_phi() || op.traits().effect.is_some() && (!matches!(op, Op::Mem(_)) || op.traits().volatile || step > self.writes);
            if stays {
                return Err(step);
            }
            found.push(v);
            reads(m, v, |o| work.push(o));
        }
        self.moved.extend(found);
        Ok(())
    }
}

/// Values a skipping thread holds, seen from the branch.
struct Skipped<'a> {
    now: &'a Now<'a>,
    region: &'a Region,
    moved: &'a FxSet<ValueId>,
    known: FxMap<ValueId, bool>,
    memo: FxMap<ValueId, Option<Idle>>,
}

impl Skipped<'_> {
    /// What the thread holds in `v` without the branch, where that is something it has in front.
    fn holds(&mut self, v: ValueId, depth: u8) -> Option<Idle> {
        let m = self.now.m;
        let value = &m.values[v.index()];
        if let Op::Bits(k) = value.op {
            return Some(Idle::Bits(k));
        }
        if !self.region.inside[v.index()] || self.moved.contains(&v) {
            return Some(Idle::Front(v));
        }
        if let Some(&x) = self.memo.get(&v) {
            return x;
        }
        self.memo.insert(v, None);
        if depth == 0 || value.guard.is_some() {
            return None;
        }
        let zero = |x: Option<Idle>| (x == Some(Idle::Bits(0))).then_some(Idle::Bits(0));
        let x = match &value.op {
            Op::Loaded(e) => match &m.values[e.0.index()].op {
                // A lane outside the access reads zero.
                op @ Op::Mem(a) if !super::super::ignores_lanes(op) => {
                    let off = self.now.twins.of.get(&a.lanes.0).is_some_and(|&b| self.now.facts.under(m, &self.known, b) == Known::Is(false));
                    off.then_some(Idle::Bits(0))
                }
                _ => None,
            },
            Op::Select { condition, yes, no } => match self.now.facts.under(m, &self.known, *condition) {
                Known::Is(true) => self.holds(*yes, depth - 1),
                Known::Is(false) => self.holds(*no, depth - 1),
                _ => {
                    let y = self.holds(*yes, depth - 1);
                    y.filter(|_| y == self.holds(*no, depth - 1))
                }
            },
            Op::Bitcast(x) | Op::Extract { value: x, .. } => zero(self.holds(*x, depth - 1)),
            Op::Compose(parts) => {
                let all = parts.iter().all(|&p| self.holds(p, depth - 1) == Some(Idle::Bits(0)));
                all.then_some(Idle::Bits(0))
            }
            // Whichever way it went, it came with the same.
            Op::Phi(arms) => {
                let mut held = arms.iter().map(|a| self.holds(a.1, depth - 1));
                let first = held.next().flatten();
                first.filter(|_| held.all(|x| x == first))
            }
            _ => None,
        };
        self.memo.insert(v, x);
        x
    }
}

/// Values a phi can carry.
fn carried(ty: Ty) -> bool {
    ty.is_data() || ty == Ty::BOOL
}

impl Ahead {
    /// `needed` holds what a skipping thread reads as it was; an error names the value that cannot move and the step in its way.
    pub(super) fn of(now: &Now, all: &Sequences, s: &Stretch, region: &Region, needed: &FxSet<ValueId>) -> Result<Self, (ValueId, usize)> {
        let m = now.m;
        let steps = &all.steps[s.of];
        let (mut step_of, mut alone, mut writes) = (FxMap::default(), FxSet::default(), usize::MAX);
        let mut last = s.first;
        for i in s.first..=s.last {
            let mut note = |v: ValueId| {
                step_of.insert(v, i);
                if writes == usize::MAX && m.values[v.index()].op.traits().volatile {
                    writes = i;
                }
            };
            match &steps[i].what {
                What::Value(v) => {
                    note(*v);
                    alone.insert(*v);
                }
                What::Nested(blocks) => blocks.iter().flat_map(|&b| &m.blocks[b].instructions).for_each(|&v| note(v)),
            }
        }
        // Phis between two steps go with the one in front of them.
        for &v in &region.order {
            last = *step_of.entry(v).or_insert(last);
        }

        let mut mover = Mover { now, region, step_of, alone, writes, moved: FxSet::default() };
        let out = edit::escaping(m, region);
        for &v in &out {
            if needed.contains(&v) || !carried(m.values[v.index()].ty) {
                mover.bring(v).map_err(|step| (v, step))?;
            }
        }
        for &v in &region.order {
            // Behind a branch the same value would count as one that differs between threads.
            let table = matches!(m.values[v.index()].op, Op::Descriptor(_));
            if now.shared.get(v.index()) == Some(&true) && (table || out.contains(&v)) {
                let _ = mover.bring(v);
            }
        }

        let moved = mover.moved;
        let known = now.facts.assuming(m, region.from.block, s.bit, false);
        let mut skipped = Skipped { now, region, moved: &moved, known, memo: FxMap::default() };
        let escapes = out
            .into_iter()
            .filter(|v| !moved.contains(v))
            .map(|value| match skipped.holds(value, 200) {
                Some(idle) => Escape { value, idle, exact: true },
                None => Escape { value, idle: Idle::Bits(0), exact: false },
            })
            .collect();
        let mut gain = s.gain;
        for v in &moved {
            let op = &m.values[v.index()].op;
            gain.accesses -= usize::from(op.traits().effect.is_some() && !super::super::ignores_lanes(op));
            gain.arithmetic -= usize::from(super::plan::arithmetic(op));
        }
        Ok(Self { moved: region.order.iter().copied().filter(|v| moved.contains(v)).collect(), escapes, gain })
    }
}

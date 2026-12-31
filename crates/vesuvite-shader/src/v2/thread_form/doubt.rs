//! Follows values a thread and the lane its wave carried may disagree on, until something reads one.
use super::super::cfg::{EdgeId, Terminator};
use super::super::ir::{Address, DescriptorArm, FxMap, MemSpace, Module, Op, Ty, ValueId};
use super::bits::Twins;
use super::known::{Facts, Known};
use super::reads::OneLane;
use super::region::Cfg;
use super::{Reason, Refusal};
use std::rc::Rc;

/// The assumption a doubt begins with: the thread's `bit` is `val`.
#[derive(Clone, Copy, Debug)]
pub(super) struct If {
    pub bit: ValueId,
    pub val: bool,
}

/// What holds for every thread for which a value is wrong; nothing known means any thread.
type Case = Vec<(ValueId, bool)>;

/// Facts a case may carry; more only make the proof slower.
const CASE: usize = 12;

/// Users of every value in the wave's module.
pub(super) struct Users {
    of: Vec<Vec<ValueId>>,
    conditions: FxMap<ValueId, Vec<usize>>,
}

impl Users {
    /// A user of a lane mask is a user of the thread's bit in it.
    pub(super) fn of(m: &Module, twins: &Twins, reads: &[OneLane]) -> Self {
        let source: FxMap<ValueId, ValueId> = reads.iter().map(|r| (r.read, r.source)).collect();
        let mut of = vec![Vec::new(); m.values.len()];
        for (i, v) in m.values.iter().enumerate() {
            let id = ValueId(i as u32);
            let mut add = |o: ValueId| {
                let o = if m.values[o.index()].ty == Ty::Mask { twins.of.get(&o).copied().unwrap_or(o) } else { o };
                of[o.index()].push(id);
            };
            match &v.op {
                // The thread reads the source itself, never the lane's number.
                _ if source.contains_key(&id) => add(source[&id]),
                Op::Mem(a) => {
                    super::super::wave::dependence::for_each_addressing(a, &mut add);
                    add(a.lanes.0);
                }
                Op::Io(a) => {
                    v.op.for_each_operand(|o| {
                        if m.values[o.index()].ty != Ty::Effect {
                            add(o);
                        }
                    });
                    add(a.lanes.0);
                    a.guard.into_iter().for_each(&mut add);
                }
                op => op.for_each_operand(&mut add),
            }
            if let Some(g) = v.guard {
                add(g.0);
            }
        }
        let mut conditions: FxMap<ValueId, Vec<usize>> = FxMap::default();
        for (b, block) in m.blocks.iter().enumerate() {
            match block.terminator {
                Terminator::If { condition, .. } => conditions.entry(condition).or_default().push(b),
                Terminator::Switch { selector, .. } => conditions.entry(selector).or_default().push(b),
                _ => {}
            }
        }
        Self { of, conditions }
    }

    /// Whether something reads `v` in a block of `late`: one that runs before `v` is computed again.
    pub(super) fn beyond(&self, c: &Cfg, v: ValueId, late: &[bool]) -> bool {
        self.conditions.get(&v).is_some_and(|b| b.iter().any(|&b| late[b]))
            || self.of[v.index()].iter().any(|&u| match &c.m.values[u.index()].op {
                Op::Phi(arms) => arms.iter().any(|a| a.1 == v && late[a.0.from.0]),
                Op::DescriptorPhi(arms) => arms.iter().any(|a| a.1 == DescriptorArm::Bound(v) && late[a.0.from.0]),
                _ => late[c.block_of[u.index()]],
            })
    }
}

/// The blocks whose branch asks a vote and has a proof of its own.
#[derive(Default)]
pub(super) struct Split {
    /// By block, the values the vote is made of.
    pub made_of: FxMap<usize, Vec<ValueId>>,
    /// By block, the bits the proof needs the lane to hold as its thread does.
    pub relied: Vec<(usize, Vec<ValueId>)>,
}

/// `seeds` are wrong for a thread under `on`. Refuses where such a value decides or feeds something that thread does.
pub(super) fn settle(
    c: &Cfg, twins: &Twins, facts: &Facts, users: &Users, split: &Split, seeds: &[ValueId], on: If,
) -> Result<(), Refusal> {
    Settle { c, twins, facts, users, doubt: FxMap::default(), assumed: FxMap::default() }.run(split, seeds, on)
}

struct Settle<'a> {
    c: &'a Cfg<'a>,
    twins: &'a Twins,
    facts: &'a Facts,
    users: &'a Users,
    /// Each doubted value with its case and the value the doubt began at.
    doubt: FxMap<ValueId, (Case, ValueId)>,
    assumed: FxMap<(usize, Case), Rc<FxMap<ValueId, bool>>>,
}

impl Settle<'_> {
    fn refusal(&self, value: ValueId, from: ValueId) -> Refusal {
        let m = self.c.m;
        Refusal { from: Some((from, m.values[from.index()].offset)), ..Refusal::at(m, Reason::WrongValueEscapes, value) }
    }

    /// What of `case` still speaks about the same turn in block `b`: only below the place that computed a fact is it the one the value saw.
    fn at(&self, case: &[(ValueId, bool)], b: usize) -> Case {
        case.iter().copied().filter(|f| self.c.dom.dominates(self.c.block_of[f.0.index()], b)).collect()
    }

    /// No thread of `case` gets to block `b`.
    fn away(&self, case: &[(ValueId, bool)], b: usize) -> bool {
        case.iter().any(|&(v, val)| self.facts.contradicts(self.c.t, b, v, val))
    }

    fn known(&mut self, b: usize, case: &Case) -> Rc<FxMap<ValueId, bool>> {
        if let Some(k) = self.assumed.get(&(b, case.clone())) {
            return k.clone();
        }
        let k = Rc::new(self.facts.assuming_all(self.c.t, b, case));
        self.assumed.insert((b, case.clone()), k.clone());
        k
    }

    /// The case in which `v`, wrong in `case`, makes its user `u` wrong; `None` where it does not.
    fn spread(&mut self, v: ValueId, case: &Case, from: ValueId, u: ValueId) -> Result<Option<Case>, Refusal> {
        let m = self.c.m;
        let value = &m.values[u.index()];
        let b = self.c.block_of[u.index()];
        if !self.c.dom.reachable(b) {
            return Ok(None);
        }
        if let Op::Phi(_) | Op::DescriptorPhi(_) = value.op {
            let arms: Vec<EdgeId> = match &value.op {
                Op::Phi(arms) => arms.iter().filter(|a| a.1 == v).map(|a| a.0).collect(),
                Op::DescriptorPhi(arms) => arms.iter().filter(|a| a.1 == DescriptorArm::Bound(v)).map(|a| a.0).collect(),
                _ => Vec::new(),
            };
            let enters = arms.into_iter().any(|e| {
                let x = e.from.0;
                if !self.c.dom.reachable(x) || self.away(case, x) {
                    return false;
                }
                let Terminator::If { condition, yes, no } = self.c.t.blocks[x].terminator else { return true };
                let known = self.known(x, case);
                yes.to == no.to || self.facts.under(self.c.t, &known, condition) != Known::Is(e.successor != 0)
            });
            // Behind a back edge the block computes its own facts afresh.
            return Ok(enters.then(|| self.at(case, b).into_iter().filter(|f| self.c.block_of[f.0.index()] != b).collect()));
        }
        let case = self.at(case, b);
        if self.away(&case, b) {
            return Ok(None);
        }
        let known = self.known(b, &case);
        let bit = |x: ValueId| if self.doubt.contains_key(&x) { Known::Varies } else { self.facts.under(self.c.t, &known, x) };
        let off = |lanes: ValueId| self.twins.of.get(&lanes).is_some_and(|&t| bit(t) == Known::Is(false));
        let unguarded = |g: Option<ValueId>| !g.is_some_and(|g| bit(g) == Known::Is(false));
        let wrong = match &value.op {
            Op::Select { condition, yes, no } if *condition != v && yes != no => {
                let seen = bit(*condition);
                let one_arm = !self.doubt.contains_key(condition) && (*yes == v) != (*no == v);
                if one_arm && seen == Known::Is(*no == v) {
                    return Ok(None);
                }
                if one_arm && seen == Known::Varies && case.len() < CASE {
                    let mut narrower = case;
                    narrower.push((*condition, *yes == v));
                    narrower.sort_unstable();
                    narrower.dedup();
                    return Ok(Some(narrower));
                }
                true
            }
            op if op.traits().volatile => {
                let quiet = match op {
                    Op::Mem(a) => off(a.lanes.0) || !unguarded(a.guard),
                    Op::Io(a) => !op.traits().wave_level && off(a.lanes.0),
                    _ => false,
                };
                if !quiet {
                    return Err(self.refusal(u, from));
                }
                false
            }
            Op::Mem(a) if !unguarded(a.guard) => false,
            op @ Op::Mem(a) if super::ignores_lanes(op) => {
                // It runs whatever the lanes. A wrong offset stays inside the view; a wrong view or pointer does not.
                let bounded = a.space == MemSpace::Scalar && matches!(a.address, Address::Offset { .. }) && a.descriptor != Some(v) && a.descriptor.is_some();
                if !bounded {
                    return Err(self.refusal(u, from));
                }
                true
            }
            Op::Mem(a) => !off(a.lanes.0),
            _ => true,
        };
        Ok(wrong.then_some(case))
    }

    fn run(mut self, split: &Split, seeds: &[ValueId], on: If) -> Result<(), Refusal> {
        let m = self.c.m;
        let mut excused = Vec::new();
        let mut work: Vec<ValueId> = seeds.to_vec();
        for &s in seeds {
            let case = self.at(&[(on.bit, on.val)], self.c.block_of[s.index()]);
            self.doubt.insert(s, (case, s));
        }
        while let Some(v) = work.pop() {
            let (case, from) = self.doubt[&v].clone();
            for &b in self.users.conditions.get(&v).into_iter().flatten() {
                if self.away(&self.at(&case, b), b) {
                    continue;
                }
                if !split.made_of.contains_key(&b) {
                    return Err(self.refusal(v, from));
                }
                excused.push(b);
            }
            for &u in &self.users.of[v.index()] {
                let Some(new) = self.spread(v, &case, from, u)? else { continue };
                let old = self.doubt.get(&u).map(|d| d.0.clone());
                let both = old.as_ref().map_or(new.clone(), |o| o.iter().copied().filter(|f| new.contains(f)).collect());
                if old.as_ref() == Some(&both) {
                    continue;
                }
                self.doubt.entry(u).and_modify(|d| d.0.clone_from(&both)).or_insert((both, from));
                work.push(u);
                // What was harmless because `u` was sound is judged again.
                if old.is_none() {
                    for &w in &self.users.of[u.index()] {
                        m.values[w.index()].op.for_each_operand(|o| {
                            if o != u && self.doubt.contains_key(&o) {
                                work.push(o);
                            }
                        });
                    }
                }
            }
        }
        for (b, relied) in &split.relied {
            for bit in relied {
                if let Some((case, from)) = self.doubt.get(bit)
                    && !self.away(&self.at(case, *b), *b)
                {
                    return Err(self.refusal(*bit, *from));
                }
            }
        }
        for b in excused {
            if let Some(&leaf) = split.made_of[&b].iter().find(|l| self.doubt.contains_key(l)) {
                return Err(self.refusal(leaf, self.doubt[&leaf].1));
            }
        }
        Ok(())
    }
}

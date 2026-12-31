//! One lane that a wave carries through a region its own bit would skip: what that lane holds when both paths meet again.
//!
//! The lane is in step with its thread up to the branch ending `at`. There the wave goes one way and the thread the other. The walk evaluates
//! the wave's side for that lane, over every path the wave may take, and compares the values with those the thread still holds.
use super::super::cfg::{Dominance, EdgeId, Terminator};
use super::super::ir::{DescriptorArm, FxMap, FxSet, IntOp, MemOp, Module, Op, Ty, ValueId};
use super::super::opt::fold::{compare, eval_int};
use super::bits::Twins;
use super::doubt::Users;
use super::known::{Facts, Known};
use super::{Reason, Refusal};
use std::cell::RefCell;

/// What the carried lane holds in a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    /// Not computed on any path seen so far.
    Nothing,
    Const(u64),
    /// What the thread holds in this value.
    Same(ValueId),
    Other,
}

impl Held {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Held::Nothing, x) | (x, Held::Nothing) => x,
            (a, b) if a == b => a,
            _ => Held::Other,
        }
    }
}

/// The loop header the wave has gone back to, once it has: everything below it has been computed again.
type Lap = Option<usize>;

/// Where a thread and its wave part: `own`, the thread's condition, is `val`, and the wave's is `!val`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Parting {
    pub at: usize,
    pub own: ValueId,
    pub val: bool,
}

pub(super) struct Cfg<'m> {
    /// The wave's module, twins placed.
    pub m: &'m Module,
    /// The same blocks and values as one thread runs them.
    pub t: &'m Module,
    pub dom: Dominance,
    pub post: Dominance,
    pub block_of: Vec<usize>,
}

impl Cfg<'_> {
    /// The blocks control gets to from the start of `from` without passing `but`.
    fn after(&self, from: Option<usize>, but: usize) -> Vec<bool> {
        let mut seen = vec![false; self.m.blocks.len()];
        let mut work: Vec<usize> = from.into_iter().collect();
        while let Some(b) = work.pop() {
            if b != but && !std::mem::replace(&mut seen[b], true) {
                work.extend(self.m.blocks[b].terminator.edges().map(|e| e.to.0));
            }
        }
        seen
    }
}

struct Walk<'a> {
    c: &'a Cfg<'a>,
    twins: &'a Twins,
    facts: &'a Facts,
    known: FxMap<ValueId, bool>,
    /// Votes and what is made of them for a branch: the thread's answer is not the wave's.
    asked: &'a FxSet<ValueId>,
    /// Bits the walk took from what the thread knows, so the lane has to hold them too.
    relied: RefCell<FxSet<ValueId>>,
    p: Parting,
    join: Option<usize>,
    held: FxMap<(ValueId, Lap), Held>,
    /// Edges the wave took inside the region, by the block and lap they lead to.
    into: FxMap<(usize, Lap), Vec<(EdgeId, Lap)>>,
    reached: Vec<(usize, Lap)>,
    out: Vec<(EdgeId, Lap)>,
    /// The module writes nothing a load could see change.
    still: bool,
    changed: bool,
}

/// Steps one walk may take before the shader counts as too large to prove.
const STEPS: usize = 400_000;

impl Walk<'_> {
    /// What the thread itself holds in `v`, which it computed before the parting.
    fn mine(&self, v: ValueId) -> Held {
        let value = &self.c.m.values[v.index()];
        match &value.op {
            Op::Bits(k) => Held::Const(*k),
            Op::Compose(parts) if parts.iter().all(|p| matches!(self.c.m.values[p.index()].op, Op::Bits(0))) => Held::Const(0),
            _ if value.ty == Ty::BOOL && !self.asked.contains(&v) => match self.facts.under(self.c.t, &self.known, v) {
                Known::Is(k) => {
                    self.relied.borrow_mut().insert(v);
                    Held::Const(u64::from(k))
                }
                _ => Held::Same(v),
            },
            _ => Held::Same(v),
        }
    }

    fn before(&self, v: ValueId) -> bool {
        self.c.dom.dominates(self.c.block_of[v.index()], self.p.at)
    }

    fn key(&self, v: ValueId, lap: Lap) -> Option<(ValueId, Lap)> {
        match lap {
            Some(h) if self.c.dom.dominates(h, self.c.block_of[v.index()]) => Some((v, lap)),
            _ if self.before(v) => None,
            _ => Some((v, None)),
        }
    }

    fn look(&self, v: ValueId, lap: Lap) -> Held {
        if let Op::Bits(k) = self.c.m.values[v.index()].op {
            return Held::Const(k);
        }
        match self.key(v, lap) {
            None => self.mine(v),
            Some(k) => self.held.get(&k).copied().unwrap_or(Held::Nothing),
        }
    }

    fn set(&mut self, v: ValueId, lap: Lap, new: Held) {
        let lap = lap.filter(|&h| self.c.dom.dominates(h, self.c.block_of[v.index()]));
        let slot = self.held.entry((v, lap)).or_insert(Held::Nothing);
        let new = slot.meet(new);
        self.changed |= std::mem::replace(slot, new) != new;
    }

    /// The bit of `lanes` for this lane.
    fn lane_bit(&self, lanes: ValueId, lap: Lap) -> Held {
        self.twins.of.get(&lanes).map_or(Held::Other, |&b| self.look(b, lap))
    }

    /// Computed again from what the thread computed it from.
    fn again(&self, v: ValueId, lap: Lap) -> Held {
        let (mut nothing, mut same) = (false, true);
        let value = &self.c.m.values[v.index()];
        value.op.for_each_operand(|o| {
            if self.c.m.values[o.index()].ty == Ty::Effect {
                return;
            }
            // A mask counts by this lane's bit: no operation left here reads another one.
            let o = if self.c.m.values[o.index()].ty == Ty::Mask { self.twins.of.get(&o).copied().unwrap_or(o) } else { o };
            let held = self.look(o, lap);
            nothing |= held == Held::Nothing;
            same &= held == self.mine(o);
        });
        match (nothing, same && self.before(v)) {
            (true, _) => Held::Nothing,
            (_, true) => self.mine(v),
            _ => Held::Other,
        }
    }

    fn value(&self, v: ValueId, lap: Lap) -> Held {
        let value = &self.c.m.values[v.index()];
        if value.guard.is_some() {
            return Held::Other;
        }
        match &value.op {
            Op::Bits(k) => Held::Const(*k),
            Op::Select { condition, yes, no } => {
                let (c, y, n) = (self.look(*condition, lap), self.look(*yes, lap), self.look(*no, lap));
                match c {
                    Held::Nothing => Held::Nothing,
                    Held::Const(0) => n,
                    Held::Const(_) => y,
                    _ if y == n && y != Held::Other => y,
                    // The select may be what the thread still holds.
                    _ => self.again(v, lap),
                }
            }
            Op::Loaded(e) => match &self.c.m.values[e.0.index()].op {
                Op::Mem(a) => match self.lane_bit(a.lanes.0, lap) {
                    Held::Nothing => Held::Nothing,
                    // A lane outside the access reads zero.
                    Held::Const(0) if !super::ignores_lanes(&self.c.m.values[e.0.index()].op) => Held::Const(0),
                    _ if self.still && a.op == MemOp::Load && a.guard.is_none() && self.lane_bit(a.lanes.0, lap) == self.lane_bit(a.lanes.0, None) => {
                        self.load(v, a, lap)
                    }
                    _ => Held::Other,
                },
                _ => Held::Other,
            },
            op if super::reads_other_lanes(self.c.m, v) || op.traits().effect.is_some() => Held::Other,
            Op::Input(_) | Op::Sys(_) | Op::EntryExec => self.mine(v),
            op => self.constant(v, op, lap).unwrap_or_else(|| self.again(v, lap)),
        }
    }

    /// `op` on constants alone.
    fn constant(&self, v: ValueId, op: &Op, lap: Lap) -> Option<Held> {
        let of = |x: ValueId| match self.look(x, lap) {
            Held::Const(k) => Some(k),
            _ => None,
        };
        let bits = |x: ValueId| self.c.m.values[x.index()].ty.bits();
        let k = match op {
            Op::Bitcast(x) => of(*x)?,
            Op::Extract { value, .. } => of(*value).filter(|&k| k == 0)?,
            Op::Compose(parts) => parts.iter().all(|&x| of(x) == Some(0)).then_some(0)?,
            Op::Int(IntOp::Cmp { op, signed }, a) => {
                let &[x, y] = a.as_slice() else { return None };
                u64::from(compare(*op, *signed, bits(x)?, of(x)?, of(y)?)?)
            }
            Op::Int(op, a) => {
                let k: Option<Vec<u64>> = a.as_slice().iter().map(|&x| of(x)).collect();
                eval_int(*op, &k?, bits(v).filter(|&b| b > 1)?)?
            }
            _ => return None,
        };
        Some(Held::Const(k))
    }

    fn load(&self, v: ValueId, a: &super::super::ir::MemAccess, lap: Lap) -> Held {
        let (mut nothing, mut same) = (false, self.before(v));
        super::super::wave::dependence::for_each_addressing(a, |o| {
            let held = self.look(o, lap);
            nothing |= held == Held::Nothing;
            same &= held == self.mine(o);
        });
        match (nothing, same) {
            (true, _) => Held::Nothing,
            (_, true) => self.mine(v),
            _ => Held::Other,
        }
    }

    fn enter(&mut self, edge: EdgeId, to: usize, lap: Lap) {
        if Some(to) == self.join {
            if !self.out.contains(&(edge, lap)) {
                self.out.push((edge, lap));
                self.changed = true;
            }
            return;
        }
        let next = if self.c.dom.dominates(to, self.p.at) {
            match lap {
                Some(h) if self.c.dom.dominates(h, to) => lap,
                _ => Some(to),
            }
        } else {
            lap
        };
        let from = self.into.entry((to, next)).or_default();
        if from.is_empty() {
            self.reached.push((to, next));
        }
        if !from.contains(&(edge, lap)) {
            from.push((edge, lap));
            self.changed = true;
        }
    }

    fn arm(&self, op: &Op, edge: EdgeId, lap: Lap) -> Held {
        match op {
            Op::Phi(arms) => arms.iter().find(|a| a.0 == edge).map_or(Held::Other, |a| self.look(a.1, lap)),
            Op::DescriptorPhi(arms) => match arms.iter().find(|a| a.0 == edge) {
                Some((_, DescriptorArm::Bound(v))) => self.look(*v, lap),
                _ => Held::Other,
            },
            _ => Held::Other,
        }
    }

    fn block(&mut self, b: usize, lap: Lap) {
        let from = self.into.get(&(b, lap)).cloned().unwrap_or_default();
        for &id in &self.c.m.blocks[b].instructions {
            let value = &self.c.m.values[id.index()];
            if value.ty == Ty::Effect {
                continue;
            }
            let held = match &value.op {
                op @ (Op::Phi(_) | Op::DescriptorPhi(_)) => {
                    from.iter().map(|&(e, l)| self.arm(op, e, l)).fold(Held::Nothing, Held::meet)
                }
                _ => self.value(id, lap),
            };
            self.set(id, lap, held);
        }
        let terminator = &self.c.m.blocks[b].terminator;
        let only = match terminator {
            Terminator::If { condition, .. } => match self.look(*condition, lap) {
                Held::Const(k) => Some(usize::from(k == 0)),
                Held::Nothing => return,
                _ => None,
            },
            _ => None,
        };
        let edges: Vec<usize> = terminator.edges().map(|e| e.to.0).collect();
        for (successor, to) in edges.into_iter().enumerate() {
            if only.is_none_or(|o| o == successor) {
                self.enter(EdgeId { from: super::super::cfg::BlockId(b), successor }, to, lap);
            }
        }
    }
}

fn refuse(m: &Module, reason: Reason, value: ValueId) -> Refusal {
    Refusal::at(m, reason, value)
}

/// What a parting leaves behind.
#[derive(Default)]
pub(super) struct Parted {
    /// Every value the thread and the lane its wave carried may disagree on.
    pub wrong: Vec<ValueId>,
    /// The bits the proof needs the lane to hold as its thread does when they part.
    pub relied: Vec<ValueId>,
}

/// Follows the lane the wave carries on at `p`, or says why the thread may not leave it there.
pub(super) fn parted(c: &Cfg, twins: &Twins, facts: &Facts, users: &Users, asked: &FxSet<ValueId>, still: bool, p: Parting) -> Result<Parted, Refusal> {
    let m = c.m;
    let Terminator::If { condition, yes, no } = m.blocks[p.at].terminator else { return Ok(Parted::default()) };
    let known = facts.assuming(c.t, p.at, p.own, p.val);
    if facts.contradicts(c.t, p.at, p.own, p.val) || yes.to == no.to {
        return Ok(Parted::default());
    }
    let join = c.post.idom(p.at).filter(|&j| j < m.blocks.len());
    // Successor 0 is taken on true.
    let (own, wave) = if p.val { (0, 1) } else { (1, 0) };
    let to = |s: usize| if s == 0 { yes.to.0 } else { no.to.0 };
    let edge = |s: usize| EdgeId { from: super::super::cfg::BlockId(p.at), successor: s };

    let mut w = Walk {
        c, twins, facts, known, asked, p, join, still, relied: RefCell::default(),
        held: FxMap::default(), into: FxMap::default(), reached: Vec::new(), out: Vec::new(), changed: true,
    };
    w.enter(edge(wave), to(wave), None);
    let mut steps = 0usize;
    while std::mem::take(&mut w.changed) {
        let mut i = 0;
        while let Some(&(b, lap)) = w.reached.get(i) {
            steps += m.blocks[b].instructions.len() + 1;
            if steps > STEPS {
                return Err(refuse(m, Reason::TooLarge, condition));
            }
            w.block(b, lap);
            i += 1;
        }
    }
    for &(b, lap) in &w.reached {
        for &id in &m.blocks[b].instructions {
            let op = &m.values[id.index()].op;
            if !op.traits().volatile {
                continue;
            }
            let (lanes, guard) = match op {
                Op::Mem(a) => (a.lanes.0, a.guard),
                Op::Io(a) if !op.traits().wave_level => (a.lanes.0, a.guard),
                _ => return Err(refuse(m, Reason::BarrierNotGroupWide, id)),
            };
            let off = |h: Held| h == Held::Const(0) || h == Held::Nothing;
            if !off(w.lane_bit(lanes, lap)) && !guard.is_some_and(|g| off(w.look(g, lap))) {
                return Err(refuse(m, Reason::EffectOutsideMask, id));
            }
        }
    }

    // The thread's own way to the join.
    let mut own_blocks: Vec<usize> = Vec::new();
    let mut seen: FxSet<usize> = FxSet::default();
    let mut own_out = Vec::new();
    let mut work = vec![(edge(own), to(own))];
    while let Some((e, b)) = work.pop() {
        if Some(b) == join {
            own_out.push(e);
        } else if seen.insert(b) {
            if c.dom.dominates(b, p.at) {
                return Err(refuse(m, Reason::ThreadStaysInLoop, condition));
            }
            own_blocks.push(b);
            let from = super::super::cfg::BlockId(b);
            work.extend(m.blocks[b].terminator.edges().enumerate().map(|(successor, x)| (EdgeId { from, successor }, x.to.0)));
        }
    }
    for &b in &own_blocks {
        for &id in &m.blocks[b].instructions {
            let op = &m.values[id.index()].op;
            if !op.traits().volatile {
                continue;
            }
            let lanes = match op {
                Op::Mem(a) => a.lanes.0,
                Op::Io(a) if !op.traits().wave_level => a.lanes.0,
                _ => return Err(refuse(m, Reason::BarrierNotGroupWide, id)),
            };
            // The thread's own doing, judged by what the thread knows.
            let off = twins.of.get(&lanes).is_some_and(|&t| facts.under(c.t, &w.known, t) == Known::Is(false));
            if !off {
                return Err(refuse(m, Reason::EffectOutsideMask, id));
            }
        }
    }

    let mut wrong = Vec::new();
    if let Some(j) = join {
        for &id in &m.blocks[j].instructions {
            let value = &m.values[id.index()];
            let op = &value.op;
            if !matches!(op, Op::Phi(_) | Op::DescriptorPhi(_)) {
                break;
            }
            if value.ty == Ty::Effect {
                continue;
            }
            let thread = |e: EdgeId| {
                let v = match op {
                    Op::Phi(arms) => arms.iter().find(|a| a.0 == e).map(|a| a.1),
                    Op::DescriptorPhi(arms) => arms.iter().find(|a| a.0 == e).and_then(|a| match a.1 {
                        DescriptorArm::Bound(v) => Some(v),
                        _ => None,
                    }),
                    _ => None,
                };
                v.filter(|&v| w.before(v) || matches!(m.values[v.index()].op, Op::Bits(_))).map_or(Held::Other, |v| w.mine(v))
            };
            let mine = own_out.iter().map(|&e| thread(e)).fold(Held::Nothing, Held::meet);
            let carried = w.out.iter().map(|&(e, l)| w.arm(op, e, l)).fold(Held::Nothing, Held::meet);
            if carried != Held::Nothing && mine != Held::Nothing && (mine != carried || mine == Held::Other) {
                wrong.push(id);
            }
        }
    }
    // Values the wave computed again and later code may read without a phi.
    let mut late: FxMap<usize, Vec<bool>> = FxMap::default();
    let mut again: Vec<ValueId> = w
        .held
        .iter()
        .filter(|&(&(v, lap), &h)| m.values[v.index()].ty != Ty::Mask && lap.is_some() && w.before(v) && h != Held::Nothing && h != w.mine(v))
        .map(|(&(v, _), _)| v)
        .collect();
    again.sort_unstable();
    again.dedup();
    again.retain(|&v| {
        let of = c.block_of[v.index()];
        users.beyond(c, v, late.entry(of).or_insert_with(|| c.after(join, of)))
    });
    wrong.extend(again);
    let mut relied: Vec<ValueId> = w.relied.into_inner().into_iter().collect();
    relied.sort_unstable();
    Ok(Parted { wrong, relied })
}

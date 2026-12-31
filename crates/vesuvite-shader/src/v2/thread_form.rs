//! Thread form: a Wave64 program as one independent program per thread, where the module itself shows that the two are the same.
//!
//! The wave's module gets a `Bool` twin for every lane mask, the thread's own bit. A thread then answers every wave-wide question itself
//! (`bits`, `reads`). Where its answer may differ from the wave's, `region` finds what the lane the wave carried on would hold afterwards, and
//! `doubt` shows that nothing reads a value the two disagree on. Everything unproven refuses with a reason, and the module keeps its wave route.
//! A proven module then gets branches around work a thread has no use for (`enclose`).
mod bits;
mod doubt;
pub(in crate::v2) mod enclose;
mod first_lane;
mod known;
mod order;
mod output_counts;
mod reads;
pub(in crate::v2) mod referee;
mod region;
mod rewrite;
#[cfg(test)]
mod tests;

use super::cfg::{Dominance, EdgeId, Terminator};
use super::contracts::FloatContract;
use super::ir::{FxMap, FxSet, IoOp, LaneOp, MaskOp, MemAccess, MemOp, MemSpace, AtomicOp, Module, Op, Ty, ValueId, Width};
use super::schedule::pure_read;
use super::wave::barriers::{Uniformity, positions};
use super::wave::dependence::{Dependence, Mode, VisitFacts, compute, hazard_pairs_under, lane_keys_with, lanes_unordered_atomic, observed, own_lane};
use bits::{Bits, Twins, Vote};
use known::Facts;
use region::{Cfg, Parting};

/// Why a module keeps its wave route.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Reason {
    /// Not a Wave64 compute or mesh shader.
    Stage,
    /// Reads another lane, or its quad.
    CrossLaneRead,
    /// Uses a lane mask as a number.
    MaskAsNumber,
    /// Reads the first lane of a value the lanes do not share.
    VaryingFirstLane,
    /// A branch asks the wave in a form that is no plain vote.
    VoteShape,
    /// Something reads a value a skipping thread would not have.
    WrongValueEscapes,
    /// A skipped region does something for lanes outside its mask.
    EffectOutsideMask,
    /// A thread would stay in a loop its wave leaves.
    ThreadStaysInLoop,
    /// Lanes order accesses to one place of shared memory by nothing but the order of instructions.
    SharedOrder,
    /// The same for buffers and images.
    DeviceOrder,
    /// A loop or one instruction orders the writes several lanes make to one place.
    SelfOrder,
    /// A barrier or output allocation some threads of the group would miss.
    BarrierNotGroupWide,
    TooLarge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub reason: Reason,
    pub value: ValueId,
    pub offset: usize,
    /// The value the thread and the wave first disagreed on.
    pub from: Option<(ValueId, usize)>,
}

impl Refusal {
    fn at(m: &Module, reason: Reason, value: ValueId) -> Self {
        Self { reason, value, offset: m.values[value.index()].offset, from: None }
    }
}

/// An operation whose result, for one lane, depends on another.
fn reads_other_lanes(m: &Module, id: ValueId) -> bool {
    let op = &m.values[id.index()].op;
    match op {
        Op::Lane(..) => true,
        Op::Mask(MaskOp::Mbcnt { .. }, _) if own_lane(m, id) => false,
        // The low half of a lane index: whatever reads it is that index.
        Op::Mask(MaskOp::Mbcnt { high: false }, _) => {
            let mut index = true;
            for (i, v) in m.values.iter().enumerate() {
                v.op.for_each_operand(|o| index &= o != id || matches!(v.op, Op::Mask(MaskOp::Mbcnt { high: true }, _)) && own_lane(m, ValueId(i as u32)));
            }
            !index
        }
        Op::Mask(MaskOp::Mbcnt { .. }, _) => true,
        Op::Mask(MaskOp::Any | MaskOp::Count | MaskOp::FindLsb | MaskOp::ToBits | MaskOp::Half { .. } | MaskOp::Wqm, _) => true,
        _ => op.uses_quad_derivatives(m.stage),
    }
}

/// Two accesses of images, each lane at texels of its own, once each.
fn own_texels(m: &Module, visits: &VisitFacts, varying: &[bool], a: ValueId, b: ValueId) -> bool {
    let keys = |id: ValueId| match &m.values[id.index()].op {
        Op::Mem(x) if x.space == MemSpace::Image && !visits.block_of(id).is_none_or(|b| visits.cyclic(b)) => lane_keys_with(m, x, Some(varying)),
        _ => None,
    };
    keys(a).zip(keys(b)).is_some_and(|((x, _), (y, _))| x[0].disjoint_texels(y[0]))
}

/// Barriers and the output allocation have to be reached by every thread of the group, the counts the same for all.
fn group_wide(t: &Module, live: &[bool], refusals: &mut Vec<Refusal>) {
    let uniform = Uniformity::analyze(t);
    for (b, block) in t.blocks.iter().enumerate() {
        for &id in block.instructions.iter().filter(|id| live[id.index()]) {
            let Op::Io(io) = &t.values[id.index()].op else { continue };
            let same = match io.op {
                IoOp::GsAllocReq { vertices, primitives } => uniform.value[vertices.index()] && uniform.value[primitives.index()],
                IoOp::Barrier { .. } => true,
                _ => continue,
            };
            if !same || !uniform.block[b] {
                refusals.push(Refusal::at(t, Reason::BarrierNotGroupWide, id));
            }
        }
    }
}

/// A load that runs for every lane, whatever its lane set says.
fn ignores_lanes(op: &Op) -> bool {
    op.traits().wave_level || pure_read(op)
}

/// An atomic whose turn among others changes nothing.
fn order_commutes(a: &MemAccess) -> bool {
    use AtomicOp::*;
    matches!(a.op, MemOp::Atomic { op: Add | Sub | And | Or | Xor | SMin | UMin | SMax | UMax, returns: false })
}

/// How a condition follows the votes in it when a thread alone answers no.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Lean {
    /// No vote in it.
    Free,
    /// Only the thread's answer can be false where the wave's is true.
    Down,
    /// Only the thread's answer can be true where the wave's is false.
    Up,
}

impl Lean {
    fn flip(self) -> Self {
        match self {
            Lean::Free => Lean::Free,
            Lean::Down => Lean::Up,
            Lean::Up => Lean::Down,
        }
    }

    fn with(self, other: Self) -> Option<Self> {
        match (self, other) {
            (Lean::Free, x) | (x, Lean::Free) => Some(x),
            (a, b) => (a == b).then_some(a),
        }
    }
}

/// Reads conditions made of votes.
struct Conditions<'a> {
    c: &'a Cfg<'a>,
    votes: FxMap<ValueId, Vote>,
    /// Everything a vote decides, by data or by the branch that picks a phi's arm.
    asked: FxSet<ValueId>,
}

impl Conditions<'_> {
    /// `v` as `condition ? yes : no`: a select, or the phi where the two sides of one branch meet.
    fn choice(&self, v: ValueId) -> Option<(ValueId, ValueId, ValueId)> {
        let (m, dom) = (self.c.m, &self.c.dom);
        match &m.values[v.index()].op {
            Op::Select { condition, yes, no } => Some((*condition, *yes, *no)),
            Op::Phi(arms) if arms.len() == 2 => {
                let join = self.c.block_of[v.index()];
                let head = dom.idom(join)?;
                let Terminator::If { condition, yes, no } = m.blocks[head].terminator else { return None };
                let side = |e: EdgeId| {
                    if e.from.0 == head {
                        Some(e.successor == 0)
                    } else if yes.to != no.to && yes.to.0 != join && dom.dominates(yes.to.0, e.from.0) {
                        Some(true)
                    } else if yes.to != no.to && no.to.0 != join && dom.dominates(no.to.0, e.from.0) {
                        Some(false)
                    } else {
                        None
                    }
                };
                match (side(arms[0].0)?, side(arms[1].0)?) {
                    (true, false) => Some((condition, arms[0].1, arms[1].1)),
                    (false, true) => Some((condition, arms[1].1, arms[0].1)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// `None` where votes meet in a way that has no one direction. `leaves` gets every value the thread must hold as its lane does,
    /// `nodes` what lies between them and `c`.
    fn lean(&self, c: ValueId, leaves: &mut Vec<ValueId>, nodes: &mut Vec<ValueId>, depth: u8) -> Option<Lean> {
    let m = self.c.m;
    if let Some(vote) = self.votes.get(&c) {
        leaves.push(vote.own);
        return Some(if vote.empty { Lean::Up } else { Lean::Down });
    }
    if !self.asked.contains(&c) {
        leaves.push(c);
        return Some(Lean::Free);
    }
    if depth == 0 {
        return None;
    }
    let (condition, yes, no) = self.choice(c)?;
    nodes.push(c);
    let mut next = |v| self.lean(v, leaves, nodes, depth - 1);
    let (c, y, n) = (next(condition)?, next(yes)?, next(no)?);
    let arms = y.with(n)?;
    if c == Lean::Free {
        return Some(arms);
    }
    let is = |v: ValueId, k: u64| matches!(m.values[v.index()].op, Op::Bits(b) if b & 1 == k);
    if is(no, 0) || is(yes, 1) {
        c.with(arms)
    } else if is(yes, 0) || is(no, 1) {
        c.flip().with(arms)
    } else {
        None
    }
    }
}

/// Everything `from` reaches through operations and phis.
fn asked(m: &Module, from: impl Iterator<Item = ValueId>) -> FxSet<ValueId> {
    let mut users: Vec<Vec<ValueId>> = vec![Vec::new(); m.values.len()];
    for (i, v) in m.values.iter().enumerate() {
        if v.ty != Ty::Effect {
            v.op.for_each_operand(|o| users[o.index()].push(ValueId(i as u32)));
        }
    }
    let mut out = FxSet::default();
    let mut work: Vec<ValueId> = from.collect();
    while let Some(v) = work.pop() {
        if out.insert(v) {
            work.extend(&users[v.index()]);
        }
    }
    out
}

/// `reached` and every phi an arm of which a condition in it picks.
fn steered(c: &Cfg, mut reached: FxSet<ValueId>) -> FxSet<ValueId> {
    loop {
        let mut phis = Vec::new();
        for (b, block) in c.m.blocks.iter().enumerate() {
            let Terminator::If { condition, .. } = block.terminator else { continue };
            if let Some(join) = c.post.idom(b).filter(|&j| j < c.m.blocks.len() && reached.contains(&condition)) {
                let is_phi = |v: &&ValueId| matches!(c.m.values[v.index()].op, Op::Phi(_));
                phis.extend(c.m.blocks[join].instructions.iter().take_while(is_phi).filter(|v| !reached.contains(v)));
            }
        }
        if phis.is_empty() {
            return reached;
        }
        reached = asked(c.m, reached.into_iter().chain(phis));
    }
}

/// Gives `m` its twins and lists its votes.
fn twinned(m: &mut Module) -> (Vec<Vote>, Twins) {
    let mut bits = Bits::new(m);
    let mut votes = bits.twin_everything();
    let twins = bits.place(&mut votes);
    (votes, twins)
}

/// The module one thread runs, or every reason found why there is none.
pub(in crate::v2) fn of(source: &Module, float: FloatContract) -> Result<Module, Vec<Refusal>> {
    proven(source, float).map(|t| enclose::run(t).0)
}

/// The same before work a thread has no use for went behind branches.
pub(in crate::v2) fn proven(source: &Module, float: FloatContract) -> Result<Module, Vec<Refusal>> {
    let nowhere = |reason| vec![Refusal { reason, value: ValueId(0), offset: 0, from: None }];
    if source.guest != Width::W64 || !compute(source.stage) {
        return Err(nowhere(Reason::Stage));
    }
    let mut m = source.clone();
    let idle = output_counts::for_everyone(&mut m);
    if output_counts::drop_effects(&mut m, &idle).is_err() {
        return Err(nowhere(Reason::BarrierNotGroupWide));
    }
    let mut plain = m.clone();
    // The first try finds what the lanes owe each other, the second stands with it paid.
    let first = attempt(m, float);
    if first.refusals.is_empty() || first.cuts.is_empty() {
        return first.proven();
    }
    order::fence(&mut plain, &first.cuts);
    attempt(plain, float).proven()
}

/// A try and what it left open.
struct Attempt {
    t: Module,
    refusals: Vec<Refusal>,
    /// Places for barriers that would order some accesses the module leaves to the order of instructions.
    cuts: Vec<order::Cut>,
}

impl Attempt {
    /// The module, only if nothing speaks against it.
    fn proven(self) -> Result<Module, Vec<Refusal>> {
        if self.refusals.is_empty() { Ok(self.t) } else { Err(self.refusals) }
    }
}

fn attempt(m: Module, float: FloatContract) -> Attempt {
    let mut m = m;
    let given = m.values.len();
    let mut refusals = Vec::new();
    let (m, votes, twins) = {
        let plain = m.clone();
        let (votes, twins) = twinned(&mut m);
        // A first lane that really differs from the others has to tell them.
        let live = observed(&m);
        let told: Vec<(ValueId, ValueId)> = reads::one_lane_reads(&m, &twins)
            .into_iter()
            .filter(|(r, unequal)| unequal.is_some() && live[r.read.index()] && r.among.is_some_and(|w| twins.of.get(&w) == Some(&twins.yes)))
            .map(|(r, _)| (r.read, r.source))
            .collect();
        if told.is_empty() {
            (m, votes, twins)
        } else {
            let mut m = plain;
            first_lane::through_shared_memory(&mut m, &told);
            let (votes, twins) = twinned(&mut m);
            (m, votes, twins)
        }
    };

    let live = observed(&m);
    let mut one_lane = Vec::new();
    for (r, unequal) in reads::one_lane_reads(&m, &twins) {
        if unequal.is_none() {
            one_lane.push(r);
        } else if live[r.read.index()] {
            let reason = if r.among.is_some() { Reason::VaryingFirstLane } else { Reason::CrossLaneRead };
            refusals.push(Refusal { from: unequal.map(|v| (v, m.values[v.index()].offset)), ..Refusal::at(&m, reason, r.read) });
        }
    }
    let t = rewrite::answer(&m, &votes, &one_lane);
    // Lanes that all hold the same bit answer as one.
    let votes: Vec<Vote> = votes.into_iter().filter(|v| reads::unequal(&m, &twins, v.own, None).is_some()).collect();
    let facts = Facts::of(&t, &twins);
    let mut block_of = vec![t.entry.0; m.values.len()];
    for (b, block) in m.blocks.iter().enumerate() {
        block.instructions.iter().for_each(|id| block_of[id.index()] = b);
    }
    let cfg = Cfg { m: &m, t: &t, dom: Dominance::forward(&m), post: Dominance::post(&m), block_of };
    let users = doubt::Users::of(&m, &twins, &one_lane);
    let conditions = Conditions { c: &cfg, votes: votes.iter().map(|v| (v.value, *v)).collect(), asked: steered(&cfg, asked(&m, votes.iter().map(|v| v.value))) };
    let mut unsure: FxSet<ValueId> = votes.iter().map(|v| v.value).collect();
    let still = !m.values.iter().any(|v| matches!(v.op, Op::Mem(_)) && v.op.traits().volatile);

    let mut partings = Vec::new();
    let mut split = doubt::Split::default();
    for (b, block) in m.blocks.iter().enumerate().filter(|(b, _)| cfg.dom.reachable(*b)) {
        let (Terminator::If { condition, .. }, Terminator::If { condition: own, .. }) = (&block.terminator, &t.blocks[b].terminator) else { continue };
        let (mut leaves, mut nodes) = (Vec::new(), Vec::new());
        match conditions.lean(*condition, &mut leaves, &mut nodes, 24) {
            Some(Lean::Free) => {}
            Some(way) => {
                split.made_of.insert(b, leaves);
                unsure.extend(nodes);
                partings.push(Parting { at: b, own: *own, val: way == Lean::Up });
            }
            None => refusals.push(Refusal::at(&m, Reason::VoteShape, *condition)),
        }
    }
    let mut wrong = Vec::new();
    for &p in &partings {
        match region::parted(&cfg, &twins, &facts, &users, &unsure, still, p) {
            Ok(parted) => {
                split.relied.push((p.at, parted.relied));
                wrong.push((p, parted.wrong));
            }
            Err(why) => refusals.push(why),
        }
    }
    let settle = |seeds: &[ValueId], bit, val| doubt::settle(&cfg, &twins, &facts, &users, &split, seeds, doubt::If { bit, val });
    for (p, wrong) in &wrong {
        refusals.extend(settle(wrong, p.own, p.val).err());
    }
    for v in votes.iter().filter(|v| live[v.value.index()]) {
        if !facts.contradicts(&t, cfg.block_of[v.value.index()], v.own, v.empty) {
            refusals.extend(settle(&[v.value], v.own, v.empty).err());
        }
    }
    for r in &one_lane {
        let Some(&bit) = r.among.and_then(|mask| twins.of.get(&mask)) else { continue };
        if !facts.contradicts(&t, cfg.block_of[r.read.index()], bit, false) {
            refusals.extend(settle(&[r.read], bit, false).err());
        }
    }

    let dep = Dependence::analyze(&m, Mode::Halves);
    let visits = VisitFacts::new(&m);
    let at = positions(&m);
    let mut open = Vec::new();
    for (one, then) in hazard_pairs_under(&m, &dep.observed, &dep.reach, Some(&dep.varying), float) {
        if own_texels(&m, &visits, &dep.varying, one, then) || order::ordered(&m, &at, one, then) {
            continue;
        }
        open.push((one, then));
        let shared = matches!(&m.values[then.index()].op, Op::Mem(a) if a.space == MemSpace::Lds);
        let reason = if one == then { Reason::SelfOrder } else if shared { Reason::SharedOrder } else { Reason::DeviceOrder };
        refusals.push(Refusal { from: Some((one, m.values[one.index()].offset)), ..Refusal::at(&m, reason, then) });
    }
    // A pass of a loop orders its atomics; threads run their passes in any order.
    for (i, v) in m.values.iter().enumerate().filter(|(i, _)| dep.observed[*i]) {
        if let Op::Mem(a) = &v.op
            && lanes_unordered_atomic(a)
            && !(order_commutes(a))
            && visits.cyclic(cfg.block_of[i])
            && !order::ordered(&m, &at, ValueId(i as u32), ValueId(i as u32))
        {
            open.push((ValueId(i as u32), ValueId(i as u32)));
            refusals.push(Refusal::at(&m, Reason::SelfOrder, ValueId(i as u32)));
        }
    }
    drop(cfg);
    let cuts = if open.is_empty() { Vec::new() } else { order::places(&m, &t, given, &open) };

    let mut t = t;
    rewrite::reduce(&mut t, &facts, &twins);
    let live = observed(&t);
    for i in (0..t.values.len()).filter(|&i| live[i]) {
        let id = ValueId(i as u32);
        if reads_other_lanes(&t, id) {
            // One-lane reads left here are refused above.
            let reason = if matches!(t.values[i].op, Op::Lane(LaneOp::ReadFirst | LaneOp::Read, _)) {
                continue;
            } else if matches!(t.values[i].op, Op::Mask(..)) {
                Reason::MaskAsNumber
            } else {
                Reason::CrossLaneRead
            };
            refusals.push(Refusal::at(&t, reason, id));
        }
    }
    group_wide(&t, &live, &mut refusals);
    refusals.sort_by_key(|r| (r.reason, r.offset, r.value));
    refusals.dedup();
    Attempt { t, refusals, cuts }
}

/// Lines for the inspector: the thread form's size and its skip branches, or every reason there is none.
pub(in crate::v2) fn report(m: &Module) -> Vec<String> {
    let why = match proven(m, FloatContract::NvObservation) {
        Ok(t) => {
            let (t, told) = enclose::run(t);
            let size = match t.verify() {
                Ok(()) => format!("proven, {} values", observed(&t).iter().filter(|&&x| x).count()),
                Err(e) => format!("BROKEN {e:?}"),
            };
            return std::iter::once(size).chain(told.lines()).collect();
        }
        Err(why) => why,
    };
    why.iter().map(|r| format!("{:?} v{} @{:#x}{}", r.reason, r.value.0, r.offset, r.from.map_or(String::new(), |(f, at)| format!(" from v{} @{at:#x}", f.0)))).collect()
}

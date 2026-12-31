//! Keeps what a 32-lane group shares in the lanes' own registers where NVIDIA's compiler would lose it.
//!
//! Driver 620.85.02 runs the four 32-lane groups of a 128-lane mesh workgroup as one thread, each branch as a loop of four passes.
//! A value all 32 lanes share, joined behind one such loop and read behind it, is saved per pass and brought back into a uniform
//! register; for lanes 0 to 31 that copy can stand behind the loop under the loop's own test "pass 0", which is false by then, and
//! they go on with leftovers. A condition is brought back the same way, by a vote. A value of each lane has no such copy. So the loads a joined value is made of get a zero of the lane
//! into their address (`HostOp::LaneZero`): the same bytes are read, but no compiler can say that the lanes read them alike. ORed
//! onto the joined value itself the zero does not help: the compiler moves it behind the loop. What takes
//! no zero is named (`HostLoweringMeta::uniform_left`), as constants joined behind a branch.
//! `V2Options::pass_values` leaves the pass out, to try a repaired driver.
#[cfg(test)]
mod tests;

use super::{PostCtx, alloc_value};
use crate::v2::cfg::{StructuredNode, Terminator};
use crate::v2::contracts::{PassValues, Phase, V2Error, WaveModel, refuse_in_pass};
use crate::v2::host::{HostModule, HostRemap, SliceOwner};
use crate::v2::ir::{
    Address, Args, BoolOp, CmpOp, EffectId, FxMap, FxSet, HostOp, IntOp, IoOp, LaneOp, MaskOp, MemOp, MemSpace, Module, Op,
    ScratchLoadKind, SysValue, Ty, UseSite, Value, ValueId,
};
use crate::v2::pass::PassSpec;
use crate::v2::schedule::multi_wave_mesh;
use crate::v2::wave::dependence::address_operands;

pub(in crate::v2) const SPEC: PassSpec = PassSpec::required("post::pass_values", Phase::Wave);

/// Only a mesh group of several subgroups under NVIDIA's compiler.
pub(super) fn wanted(host: &HostModule, ctx: &PostCtx<'_>) -> bool {
    multi_wave_mesh(&host.module)
        && ctx.options.is_some_and(|o| o.pass_values == PassValues::PerLane && !o.target.host_isa_rdna2_aco)
}

/// Whom a value is the same for, as the driver can see it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Shared {
    ByAll,
    ByGroup,
    /// Each lane has its own.
    No,
}

pub(super) fn run(host: &mut HostModule, _: &PostCtx<'_>) -> Result<HostRemap, V2Error> {
    let (values, blocks) = (host.module.values.len(), host.module.blocks.len());
    if host.model != WaveModel::SplitExchange {
        tracing::warn!(route = ?host.model, "mesh values joined behind a lane-group loop are not kept per lane on this route: NVIDIA 620.85.02 may lose them for lanes 0 to 31");
        host.lowering_meta.uniform_left = vec![(0, "not looked at on this route")];
        return Ok(HostRemap::identity(values, blocks));
    }
    let plan = Plan::of(host);
    if !plan.loads.is_empty() || !plan.answers.is_empty() {
        let (loads, answers) = plan.apply(host)?;
        tracing::info!(joined = plan.joined, loads, answers, "values joined behind a lane-group loop are kept per lane");
    }
    let left = Left::of(&host.module);
    host.lowering_meta.uniform_left = plan.open.iter().map(|&(v, why)| (host.module.values[v.index()].offset, why)).collect();
    if !plan.open.is_empty() || left != Left::default() {
        let first = plan.open.first().map(|&(v, why)| (host.module.values[v.index()].offset, why));
        tracing::warn!(
            joined = plan.open.len(), ?first, computed = left.computed, looped = left.looped, exchange_slot = left.exchange_slot,
            "mesh values a 32-lane group shares stay uniform over a lane-group loop: NVIDIA 620.85.02 may lose them for lanes 0 to 31"
        );
    }
    Ok(HostRemap::grown(values, host.module.values.len(), blocks, blocks))
}

#[derive(Default)]
struct Plan {
    joined: usize,
    loads: Vec<ValueId>,
    /// What other lanes answered, read by one user.
    answers: Vec<(ValueId, ValueId)>,
    /// Joined values with no load that takes the zero.
    open: Vec<(ValueId, &'static str)>,
}

/// What a treated module still has that the pass does not look at and the driver may bring back, by kind.
#[derive(Debug, Default, PartialEq, Eq)]
struct Left {
    /// Values computed where the sides of a branch meet and read in another block.
    computed: usize,
    /// Values carried by a loop of the shader and read in another block.
    looped: usize,
    /// The emitter's exchange slot changes inside a branch or a loop, so it is joined as well.
    exchange_slot: bool,
}

impl Plan {
    fn of(host: &HostModule) -> Self {
        let m = &host.module;
        let joins = joins(m);
        let shared = shared(m, &joins);
        let mut plan = Self::default();
        let mut walk = Walk { host, m, shared: &shared, near: FxMap::default(), done: FxSet::default(), plan: &mut plan };
        for v in read_elsewhere(m, &joins, &shared) {
            walk.plan.joined += 1;
            walk.split(v);
        }
        plan.loads.sort_unstable();
        plan.answers.sort_unstable();
        plan
    }

    fn apply(&self, host: &mut HostModule) -> Result<(usize, usize), V2Error> {
        let refused = || refuse_in_pass(Phase::Wave, SPEC.name, "an entry without its first effect");
        let entry = host.module.entry.0;
        let start = host.module.blocks[entry].instructions.iter().position(|v| matches!(host.module.values[v.index()].op, Op::EntryEffect)).ok_or_else(refused)?;
        let new = |host: &mut HostModule, offset, ty, op, owner| alloc_value(host, Value { offset, ty, op, guard: None }, owner);
        let zero = new(host, 0, Ty::U32, Op::Host(HostOp::LaneZero), SliceOwner::Shared);
        let mut front = vec![zero];
        let mut before: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
        let mut after: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
        let mut loads = 0;
        for &load in &self.loads {
            let owner = host.origin_of(load).map_or(SliceOwner::Shared, |o| o.owner);
            let offset = host.module.values[load.index()].offset;
            let Op::Mem(a) = &host.module.values[load.index()].op else { continue };
            let mixed = match &a.address {
                Address::BufferSlot { byte, .. } => Some(*byte),
                Address::Pointer { offset, .. } => *offset,
                Address::Offset { index, .. } => *index,
                _ => continue,
            };
            let own = match mixed {
                Some(x) => {
                    let own = new(host, offset, Ty::U32, Op::Int(IntOp::Or, Args::new(&[x, zero])), owner);
                    before.entry(load).or_default().push(own);
                    own
                }
                None => zero,
            };
            let Op::Mem(a) = &mut host.module.values[load.index()].op else { continue };
            match &mut a.address {
                Address::BufferSlot { byte, .. } => *byte = own,
                Address::Pointer { offset, .. } => *offset = Some(own),
                Address::Offset { index, .. } => *index = Some(own),
                _ => {}
            }
            loads += 1;
        }
        let mut flag = None;
        for &(answer, user) in &self.answers {
            let owner = host.origin_of(answer).map_or(SliceOwner::Shared, |o| o.owner);
            let Value { offset, ty, .. } = host.module.values[answer.index()];
            let own = if ty == Ty::BOOL {
                let set = *flag.get_or_insert_with(|| {
                    let none = new(host, 0, Ty::U32, Op::Bits(0), SliceOwner::Shared);
                    let differs = IntOp::Cmp { op: CmpOp::Lg, signed: false };
                    let set = new(host, 0, Ty::BOOL, Op::Int(differs, Args::new(&[zero, none])), SliceOwner::Shared);
                    front.extend([none, set]);
                    set
                });
                new(host, offset, ty, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: answer, rhs: Some(set) }), owner)
            } else {
                new(host, offset, ty, Op::Int(IntOp::Or, Args::new(&[answer, zero])), owner)
            };
            after.entry(answer).or_default().push(own);
            host.module.for_each_value_use_mut(user, &mut |_: UseSite, v: &mut ValueId| {
                if *v == answer {
                    *v = own;
                }
            });
        }
        for block in &mut host.module.blocks {
            if !block.instructions.iter().any(|v| before.contains_key(v) || after.contains_key(v)) {
                continue;
            }
            let old = std::mem::take(&mut block.instructions);
            for v in old {
                block.instructions.extend(before.remove(&v).into_iter().flatten());
                block.instructions.push(v);
                block.instructions.extend(after.remove(&v).into_iter().flatten());
            }
        }
        host.module.blocks[entry].instructions.splice(start + 1..start + 1, front);
        Ok((loads, self.answers.len()))
    }
}

/// Per block where the sides of a branch meet, the value that branch asks.
fn joins(m: &Module) -> FxMap<usize, ValueId> {
    let mut out = FxMap::default();
    let mut work: Vec<&StructuredNode> = m.regions.iter().collect();
    while let Some(node) = work.pop() {
        let (header, merge) = match node {
            StructuredNode::If { header, yes, no, merge } => {
                work.extend(yes.iter().chain(no));
                (header, merge)
            }
            StructuredNode::Switch { header, arms, merge } => {
                work.extend(arms.iter().flatten());
                (header, merge)
            }
            StructuredNode::Loop { body, exit, .. } => {
                work.extend(body.iter().chain(exit));
                continue;
            }
            _ => continue,
        };
        if let Terminator::If { condition: asked, .. } | Terminator::Switch { selector: asked, .. } = m.blocks[header.0].terminator {
            out.insert(merge.0, asked);
        }
    }
    out
}

/// Least fixed point: a value is shared as far as what it is made of, and a joined one as far as the branch as well.
fn shared(m: &Module, joins: &FxMap<usize, ValueId>) -> Vec<Shared> {
    let mut class = vec![Shared::ByAll; m.values.len()];
    let mut users: Vec<Vec<ValueId>> = vec![Vec::new(); m.values.len()];
    let mut asked: FxMap<ValueId, ValueId> = FxMap::default();
    for (b, block) in m.blocks.iter().enumerate() {
        for &id in &block.instructions {
            m.values[id.index()].op.for_each_operand(|x| users[x.index()].push(id));
            if let Some(g) = m.values[id.index()].guard {
                users[g.0.index()].push(id);
            }
            if let (Op::Phi(_), Some(&condition)) = (&m.values[id.index()].op, joins.get(&b)) {
                asked.insert(id, condition);
                users[condition.index()].push(id);
            }
        }
    }
    let mut work: Vec<ValueId> = m.blocks.iter().flat_map(|b| b.instructions.iter().copied()).collect();
    while let Some(id) = work.pop() {
        let v = &m.values[id.index()];
        let of = |x: ValueId| class[x.index()];
        let mut own = match answer(&v.op) {
            Some(fixed) => fixed,
            None => match &v.op {
                Op::Mem(a) => address_operands(a).into_iter().chain(a.guard).map(of).max().unwrap_or(Shared::ByAll),
                op => {
                    let mut most = Shared::ByAll;
                    op.for_each_operand(|x| most = most.max(of(x)));
                    most
                }
            },
        };
        own = own.max(v.guard.map_or(Shared::ByAll, |g| of(g.0))).max(asked.get(&id).map_or(Shared::ByAll, |&c| of(c)));
        if own > class[id.index()] {
            class[id.index()] = own;
            work.extend(&users[id.index()]);
        }
    }
    class
}

/// What an op gives by itself, whatever goes into it; `None` where that decides.
fn answer(op: &Op) -> Option<Shared> {
    Some(match op {
        Op::EntryExec | Op::Input(crate::v2::ir::Input::Attribute { .. }) => Shared::No,
        Op::Sys(SysValue::WorkgroupId(_) | SysValue::GroupInfo | SysValue::Pc(_)) => Shared::ByAll,
        Op::Sys(SysValue::WaveInGroup) => Shared::ByGroup,
        Op::Sys(_) => Shared::No,
        Op::Io(io) if matches!(io.op, IoOp::VertexFetch { .. }) => Shared::No,
        Op::Lane(LaneOp::ReadFirst | LaneOp::Read, _) => Shared::ByGroup,
        Op::Lane(..) => Shared::No,
        Op::Mask(MaskOp::LaneBit | MaskOp::Mbcnt { .. } | MaskOp::Launch, _) => Shared::No,
        Op::Mask(MaskOp::Ballot | MaskOp::Any | MaskOp::Count | MaskOp::FindLsb, _) => Shared::ByGroup,
        Op::Host(h) => match h {
            HostOp::SubgroupLocalId
            | HostOp::LogicalIndex { .. }
            | HostOp::GuestLaneId { .. }
            | HostOp::LaneBit { .. }
            | HostOp::LaneExists { .. }
            | HostOp::LaneZero
            | HostOp::Elect
            | HostOp::Shuffle { .. }
            | HostOp::SubgroupIAdd { scan: true, .. }
            | HostOp::ScratchLoad { kind: ScratchLoadKind::Lanes { .. } | ScratchLoadKind::MaskWords { op: MaskOp::LaneBit | MaskOp::Mbcnt { .. }, .. }, .. } => Shared::No,
            HostOp::LaneFetch { op, .. } if !matches!(op, LaneOp::ReadFirst | LaneOp::Read) => Shared::No,
            h if from_lanes(h) => Shared::ByGroup,
            _ => return None,
        },
        _ => return None,
    })
}

/// One answer a 32-lane group gets from its lanes or from the other groups.
fn from_lanes(h: &HostOp) -> bool {
    matches!(
        h,
        HostOp::SubgroupAny { .. }
            | HostOp::SubgroupAnyBool { .. }
            | HostOp::SubgroupBallot { .. }
            | HostOp::SubgroupBroadcast { .. }
            | HostOp::SubgroupBroadcastFirst { .. }
            | HostOp::SubgroupIAdd { .. }
            | HostOp::SubgroupReduce { .. }
            | HostOp::ScratchLoad { .. }
            | HostOp::VoteClear
            | HostOp::VotePublish { .. }
            | HostOp::VoteRead { .. }
            | HostOp::LeaderBroadcastLoad { .. }
            | HostOp::LaneFetch { .. }
    )
}

/// The joined values one group shares that cross from one lane-group loop to the next: another block reads them, or their own
/// block's branch asks something made of them there. That branch the driver decides in the next loop, whatever block it ends.
fn read_elsewhere(m: &Module, joins: &FxMap<usize, ValueId>, shared: &[Shared]) -> Vec<ValueId> {
    let phi = |v: ValueId| matches!(m.values[v.index()].op, Op::Phi(_));
    let mut out = crossing(m, shared, |b, v| joins.contains_key(&b) && phi(v));
    let mut crosses: FxSet<ValueId> = out.iter().copied().collect();
    for (_, block) in m.blocks.iter().enumerate().filter(|(b, _)| joins.contains_key(b)) {
        let (Terminator::If { condition: asked, .. } | Terminator::Switch { selector: asked, .. }) = block.terminator else { continue };
        let mut made_of = FxSet::from_iter([asked]);
        for &id in block.instructions.iter().rev().filter(|id| shared[id.index()] == Shared::ByGroup) {
            if !made_of.contains(&id) {
                continue;
            }
            let v = &m.values[id.index()];
            if phi(id) {
                if crosses.insert(id) {
                    out.push(id);
                }
            } else if answer(&v.op).is_none() {
                v.op.for_each_operand(|x| drop(made_of.insert(x)));
                made_of.extend(v.guard.map(|g| g.0));
            }
        }
    }
    out
}

/// The values one group shares, among those `of` picks by block, that another block reads.
fn crossing(m: &Module, shared: &[Shared], of: impl Fn(usize, ValueId) -> bool) -> Vec<ValueId> {
    let mut home: FxMap<ValueId, usize> = FxMap::default();
    let mut found = Vec::new();
    for (b, block) in m.blocks.iter().enumerate() {
        for &id in &block.instructions {
            if m.values[id.index()].ty != Ty::Effect && shared[id.index()] == Shared::ByGroup && of(b, id) {
                home.insert(id, b);
                found.push(id);
            }
        }
    }
    let mut out: FxSet<ValueId> = FxSet::default();
    for (b, block) in m.blocks.iter().enumerate() {
        let mut read = |v: ValueId| {
            if home.get(&v).is_some_and(|&h| h != b) {
                out.insert(v);
            }
        };
        for &id in &block.instructions {
            m.values[id.index()].op.for_each_operand(&mut read);
            if let Some(g) = m.values[id.index()].guard {
                read(g.0);
            }
        }
        if let Terminator::If { condition: asked, .. } | Terminator::Switch { selector: asked, .. } = block.terminator {
            read(asked);
        }
    }
    found.retain(|v| out.contains(v));
    found
}

impl Left {
    fn of(m: &Module) -> Self {
        let joins = joins(m);
        let shared = shared(m, &joins);
        let (mut looped, mut inside): (FxSet<usize>, FxSet<usize>) = (FxSet::default(), FxSet::default());
        let mut work: Vec<(&StructuredNode, bool)> = m.regions.iter().map(|node| (node, false)).collect();
        while let Some((node, inner)) = work.pop() {
            let own = match node {
                StructuredNode::If { header, yes, no, .. } => {
                    work.extend(yes.iter().chain(no).map(|node| (node, true)));
                    Some(header.0)
                }
                StructuredNode::Switch { header, arms, .. } => {
                    work.extend(arms.iter().flatten().map(|node| (node, true)));
                    Some(header.0)
                }
                StructuredNode::Loop { header, body, exit, continuing, merge } => {
                    work.extend(body.iter().chain(exit).map(|node| (node, true)));
                    looped.extend([header.0, merge.0]);
                    inside.extend([header.0, continuing.0]);
                    None
                }
                StructuredNode::Block(b) | StructuredNode::Break(b) | StructuredNode::Continue(b) | StructuredNode::Return(b) => Some(b.0),
            };
            if inner {
                inside.extend(own);
            }
        }
        let phi = |v: ValueId| matches!(m.values[v.index()].op, Op::Phi(_));
        let stores = |&v: &ValueId| matches!(m.values[v.index()].op, Op::Host(HostOp::ScratchStore { .. }));
        Self {
            computed: crossing(m, &shared, |b, v| joins.contains_key(&b) && !phi(v)).len(),
            looped: crossing(m, &shared, |b, v| looped.contains(&b) && !joins.contains_key(&b) && phi(v)).len(),
            exchange_slot: inside.iter().any(|&b| m.blocks[b].instructions.iter().any(stores)),
        }
    }
}

/// Steps to the next load, and what a value without one near counts as.
const FAR: u32 = 1 << 20;
/// An answer of other lanes is taken only where no load is this near.
const ANSWER: u32 = 5;

/// Goes from the joined values back to what they are read from.
struct Walk<'a> {
    host: &'a HostModule,
    m: &'a Module,
    shared: &'a [Shared],
    near: FxMap<ValueId, u32>,
    done: FxSet<ValueId>,
    plan: &'a mut Plan,
}

impl Walk<'_> {
    fn grouped(&self, v: ValueId) -> bool {
        self.shared[v.index()] == Shared::ByGroup
    }

    fn operands(&self, v: ValueId) -> Vec<ValueId> {
        let mut out = Vec::new();
        self.m.values[v.index()].op.for_each_operand(|x| out.push(x));
        out.retain(|&x| self.grouped(x));
        out
    }

    fn load(&self, v: ValueId) -> Option<ValueId> {
        match self.m.values[v.index()].op {
            Op::Loaded(EffectId(e)) => Some(e),
            Op::Mem(_) => Some(v),
            _ => None,
        }
    }

    /// How far `v` is from a load of its own, on a worklist: chains run to thousands of values.
    fn distance(&mut self, v: ValueId) -> u32 {
        let mut work = vec![(v, false)];
        while let Some((x, ready)) = work.pop() {
            if !ready && self.near.contains_key(&x) {
                continue;
            }
            let op = &self.m.values[x.index()].op;
            let known = if !self.grouped(x) {
                Some(FAR)
            } else if self.load(x).is_some() {
                Some(0)
            } else if answer(op).is_some() {
                Some(ANSWER)
            } else {
                None
            };
            if let Some(d) = known {
                self.near.insert(x, d);
                continue;
            }
            let from = self.operands(x);
            if !ready {
                // A cycle meets this entry.
                self.near.insert(x, FAR);
                work.push((x, true));
                work.extend(from.into_iter().map(|y| (y, false)));
                continue;
            }
            let steps = from.iter().filter_map(|y| self.near.get(y).copied());
            let d = if matches!(op, Op::Phi(_)) { steps.max() } else { steps.min() }.unwrap_or(FAR);
            self.near.insert(x, (d + 1).min(FAR));
        }
        self.near[&v]
    }

    /// Makes `v` a value of each lane at the loads it is made of.
    fn split(&mut self, v: ValueId) {
        let mut work = vec![v];
        while let Some(v) = work.pop() {
            if !self.done.insert(v) {
                continue;
            }
            if let Some(load) = self.load(v) {
                match self.takes_zero(load) {
                    Ok(()) if !self.plan.loads.contains(&load) => self.plan.loads.push(load),
                    Ok(()) => {}
                    Err(why) => self.plan.open.push((v, why)),
                }
                continue;
            }
            let from = self.operands(v);
            let all = matches!(self.m.values[v.index()].op, Op::Phi(_));
            let picked: Vec<ValueId> = if all {
                from
            } else {
                from.into_iter().map(|x| (self.distance(x), x)).min().map(|(_, x)| x).into_iter().collect()
            };
            if picked.is_empty() {
                self.plan.open.push((v, "only the branch it is joined behind differs between the groups"));
            }
            for x in picked {
                if self.load(x).is_none() && answer(&self.m.values[x.index()].op).is_some() {
                    match self.m.values[x.index()].ty {
                        Ty::U32 | Ty::BOOL => self.plan.answers.push((x, v)),
                        _ => self.plan.open.push((x, "an answer of other lanes that is no word")),
                    }
                } else {
                    work.push(x);
                }
            }
        }
    }

    fn takes_zero(&self, load: ValueId) -> Result<(), &'static str> {
        let Op::Mem(a) = &self.m.values[load.index()].op else { return Err("no load") };
        // Its place is a constant of the plan; the value is the whole group's, only its guard is not.
        if self.host.mem_meta.mem_plan.get(&load).is_some_and(|plan| plan.by_address) {
            return Err("a constant read by the view's address");
        }
        match (a.op, a.space, &a.address) {
            // What is still addressed by a descriptor here is a typed view, which knows an element and no byte offset.
            (MemOp::Load, MemSpace::Buffer | MemSpace::Scalar | MemSpace::Global, Address::BufferSlot { .. } | Address::Pointer { .. } | Address::Offset { offset: None, soffset: None, constant: 0, .. }) => Ok(()),
            _ => Err("a read whose address takes no zero"),
        }
    }
}

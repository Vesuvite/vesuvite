//! Workgroup-uniform barrier proofs and fencing plans.
use super::super::cfg::{BlockId, Dominance, Loop, Loops, Terminator};
use super::super::contracts::{BarrierTrace, Phase, Refusal, V2Error, refuse};
use super::super::ir::{FxMap, FxSet, ImageOp, IoOp, MemOp, MemSpace, Module, Op, ResourceProvenance, ValueId};
use crate::{HwStage, ResourceType};
use std::cell::OnceCell;

mod draw_invariant;
mod fences;
mod uniformity;
#[cfg(test)]
mod tests;

pub(in crate::v2) use draw_invariant::DrawInvariant;
pub use uniformity::Uniformity;
pub(super) use fences::{predecessors, stable_loads};
pub(in crate::v2) use fences::export_tail;
use fences::{broadcast_load_with, broadcast_space, war_load_with};

pub(in crate::v2) fn is_barrier(op: &Op) -> bool {
    matches!(op, Op::Io(io) if matches!(io.op, IoOp::Barrier { .. }))
}

pub(in crate::v2) fn has_barriers(m: &Module) -> bool {
    m.values.iter().any(|v| is_barrier(&v.op))
}

/// Defining block and position of every value placed in a block.
pub(in crate::v2) fn positions(m: &Module) -> Vec<Option<(usize, usize)>> {
    let mut at = vec![None; m.values.len()];
    for (b, block) in m.blocks.iter().enumerate() {
        for (i, id) in block.instructions.iter().enumerate() {
            if let Some(slot) = at.get_mut(id.index()) {
                *slot = Some((b, i));
            }
        }
    }
    at
}

/// Blocks in schedule order: preorder from the entry, successors in edge order.
pub(in crate::v2) fn schedule_order(m: &Module) -> Vec<usize> {
    let mut seen = vec![false; m.blocks.len()];
    let mut order = Vec::new();
    let mut work = vec![m.entry.0];
    while let Some(b) = work.pop() {
        if b >= m.blocks.len() || std::mem::replace(&mut seen[b], true) {
            continue;
        }
        order.push(b);
        let start = work.len();
        work.extend(m.blocks[b].terminator.edges().map(|e| e.to.0));
        work[start..].reverse();
    }
    order
}

fn writes_memory(op: &Op) -> bool {
    matches!(op, Op::Mem(m) if m.space != MemSpace::Private
        && matches!(m.op, MemOp::Store | MemOp::Atomic { .. } | MemOp::Image(ImageOp::Store { .. })))
}

/// The resource a descriptor value binds, when it is one fixed binding.
pub(super) fn provenance(m: &Module, d: ValueId) -> Option<&ResourceProvenance> {
    match &m.values.get(d.index())?.op {
        Op::Descriptor(p) => Some(p),
        _ => None,
    }
}

/// The D3D12 view type a fixed-binding descriptor names (`None` for immediate samplers and non-descriptor values).
pub(super) fn resource_kind(m: &Module, d: ValueId) -> Option<ResourceType> {
    match provenance(m, d)? {
        ResourceProvenance::Root { kind, .. }
        | ResourceProvenance::Table { kind, .. }
        | ResourceProvenance::Heap { kind, .. } => Some(*kind),
        ResourceProvenance::ImmediateSampler(_) => None,
    }
}

/// Two descriptors name different binding slots or different constant entries of one table (F232 view identity).
pub(super) fn distinct_bindings(m: &Module, a: ValueId, b: ValueId) -> bool {
    provenance(m, a).zip(provenance(m, b)).is_some_and(|(x, y)| distinct_provenance(m, x, y))
}

/// `distinct_bindings` of two descriptor leaves.
pub(in crate::v2) fn distinct_provenance(m: &Module, a: &ResourceProvenance, b: &ResourceProvenance) -> bool {
    let constant = |x: &ValueId| match m.values[x.index()].op {
        Op::Bits(k) => Some(k),
        _ => None,
    };
    match (a, b) {
        (ResourceProvenance::Root { slot: x, .. }, ResourceProvenance::Root { slot: y, .. }) => x != y,
        (ResourceProvenance::Table { slot: x, index: i, .. }, ResourceProvenance::Table { slot: y, index: j, .. }) => {
            x != y || constant(i).zip(constant(j)).is_some_and(|(p, q)| p != q)
        }
        (ResourceProvenance::Root { .. }, ResourceProvenance::Table { .. })
        | (ResourceProvenance::Table { .. }, ResourceProvenance::Root { .. }) => true,
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Visit {
    Once,
    /// Once per iteration of the innermost loop; `trip` is its workgroup-uniform exit condition.
    Loop {
        header: BlockId,
        trip: ValueId,
    },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BarrierPlan {
    pub visits: Vec<(ValueId, Visit)>,
    /// Non-uniform barriers proven redundant by `export_tail`; never emitted.
    pub elided: Vec<ValueId>,
}

const NON_UNIFORM_CONTROL: &str = "barrier control is not workgroup-uniform";
const NON_UNIFORM_TRIP: &str = "barrier loop trip count is not workgroup-uniform";

struct CertifyCtx<'a> {
    visits: VisitTable,
    at: &'a [Option<(usize, usize)>],
    order: Vec<usize>,
    preds: Vec<Vec<usize>>,
}

impl<'a> CertifyCtx<'a> {
    fn new(m: &Module, at: &'a [Option<(usize, usize)>]) -> Result<Self, V2Error> {
        let dom = Dominance::forward(m);
        let loops = Loops::new(m, &dom)?;
        let visits = VisitTable::new(m, loops);
        let order = schedule_order(m);
        let preds = predecessors(m);
        Ok(Self { visits, at, order, preds })
    }
}

impl BarrierPlan {
    /// Barriers in schedule order, as the route records them.
    pub fn trace(&self) -> BarrierTrace {
        BarrierTrace(self.visits.iter().map(|(id, _)| *id).collect())
    }

    /// Fenced loads (visited ids that are not IR barriers) of the kind `broadcast` selects.
    fn fenced(&self, m: &Module, broadcast: bool) -> FxSet<ValueId> {
        self.visits
            .iter()
            .map(|(id, _)| *id)
            .filter(|id| {
                let op = &m.values[id.index()].op;
                !is_barrier(op) && broadcast_space(op) == broadcast
            })
            .collect()
    }

    /// `war_load`s a workgroup barrier follows, making them stable.
    #[cfg(test)]
    pub(in crate::v2) fn war_loads(&self, m: &Module) -> FxSet<ValueId> {
        self.fenced(m, false)
    }

    /// `broadcast_load`s invocation 0 runs for the group, published by a workgroup barrier.
    pub(in crate::v2) fn broadcast_loads(&self, m: &Module) -> FxSet<ValueId> {
        self.fenced(m, true)
    }

    /// Workgroup barriers right after each fenced load: one, plus one more after a looped broadcast's read so the
    /// leader's next store waits for every wave's read.
    pub(in crate::v2) fn fences(&self, m: &Module) -> FxMap<ValueId, usize> {
        self.visits
            .iter()
            .filter(|(id, _)| !is_barrier(&m.values[id.index()].op))
            .map(|&(id, visit)| {
                let looped = broadcast_space(&m.values[id.index()].op) && matches!(visit, Visit::Loop { .. });
                (id, 1 + usize::from(looped))
            })
            .collect()
    }

    /// The uniformity and barrier plan of `m`: fences are added only when uniformity alone cannot certify, leader
    /// broadcasts only when WAR barriers cannot either, and only the fenced loads some barrier needs keep theirs.
    pub fn plan(m: &Module) -> Result<(Uniformity, Self), V2Error> {
        Self::plan_with(m, true)
    }

    /// `plan` for a thread module, which never lets one invocation load for the group.
    pub(in crate::v2) fn plan_alone(m: &Module) -> Result<(Uniformity, Self), V2Error> {
        Self::plan_with(m, false)
    }

    fn plan_with(m: &Module, leader: bool) -> Result<(Uniformity, Self), V2Error> {
        let has_b = has_barriers(m);
        let at = positions(m);
        let stable = stable_loads(m, &at);
        let mut post = None;
        let u = Uniformity::solve_with(m, &at, &stable, &mut post);
        if !has_b {
            return Ok((u, Self::default()));
        }
        let ctx = CertifyCtx::new(m, &at)?;
        let err = match Self::certify_with_ctx(m, &ctx, &u, &[]) {
            Ok(plan) => return Ok((u, plan)),
            Err(e) => e,
        };
        let refusal = matches!(&err, V2Error::Refused(r) if [NON_UNIFORM_CONTROL, NON_UNIFORM_TRIP].contains(&r.obligation));
        if !refusal || !matches!(m.stage, HwStage::Cs | HwStage::Ms) {
            return Err(err);
        }
        let war_err = match Self::fence(m, &ctx, &stable, &mut post, &|u, id| war_load_with(m, ctx.at, &ctx.preds, u, id)) {
            Ok(Some(found)) => return Ok(found),
            Ok(None) => err,
            Err(e) => e,
        };
        if !leader {
            return Err(war_err);
        }
        match Self::fence(m, &ctx, &stable, &mut post, &|u, id| {
            war_load_with(m, ctx.at, &ctx.preds, u, id) || broadcast_load_with(m, ctx.at, &ctx.preds, u, id)
        }) {
            Ok(Some(found)) => Ok(found),
            _ => Err(war_err),
        }
    }

    /// Grow the `admit`ted fenced loads to a fixed point, certify, then drop each one (broadcasts first) no barrier needs.
    fn fence(
        m: &Module,
        ctx: &CertifyCtx<'_>,
        stable: &[bool],
        post: &mut Option<Dominance>,
        admit: &dyn Fn(&Uniformity, ValueId) -> bool,
    ) -> Result<Option<(Uniformity, Self)>, V2Error> {
        let mut solve = |fenced: &[ValueId]| {
            let mut s = stable.to_vec();
            for id in fenced {
                s[id.index()] = true;
            }
            Uniformity::solve_with(m, ctx.at, &s, post)
        };
        let mut fenced: Vec<ValueId> = Vec::new();
        let mut fenced_flags = vec![false; m.values.len()];
        let mut u = solve(&fenced);
        loop {
            let found: Vec<ValueId> = (0..m.values.len() as u32)
                .map(ValueId)
                .filter(|&id| !stable[id.index()] && !fenced_flags[id.index()] && admit(&u, id))
                .collect();
            if found.is_empty() {
                break;
            }
            for &id in &found {
                fenced_flags[id.index()] = true;
            }
            fenced.extend(found);
            u = solve(&fenced);
        }
        if fenced.is_empty() {
            return Ok(None);
        }
        Self::certify_with_ctx(m, ctx, &u, &fenced)?;
        fenced.sort_by_key(|id| broadcast_space(&m.values[id.index()].op));
        for i in (0..fenced.len()).rev() {
            let mut fewer = fenced.clone();
            fewer.remove(i);
            let less = solve(&fewer);
            if Self::certify_with_ctx(m, ctx, &less, &fewer).is_ok() {
                (fenced, u) = (fewer, less);
            }
        }
        let plan = Self::certify_with_ctx(m, ctx, &u, &fenced)?;
        Ok(Some((u, plan)))
    }

    /// Every barrier unguarded and visited equally by every subgroup of the workgroup (P1-7, F230).
    pub fn certify(m: &Module, u: &Uniformity) -> Result<Self, V2Error> {
        Self::certify_with(m, u, &[])
    }

    /// The uniformity of lowered module `m`, under which every barrier is one `plan` certified, unguarded and visited equally by every
    /// invocation. `known` are the values lowering made of uniform guest values, which its host ops hide.
    pub(in crate::v2) fn certify_visits(m: &Module, plan: &Self, known: &[bool]) -> Result<Uniformity, V2Error> {
        let at = positions(m);
        let mut stable = stable_loads(m, &at);
        let fenced: Vec<ValueId> = plan.fences(m).into_keys().collect();
        fenced.iter().for_each(|id| stable[id.index()] = true);
        let u = Uniformity::solve_from(m, &at, &stable, &mut None, known);
        let certified: FxSet<ValueId> = plan.visits.iter().map(|&(id, _)| id).chain(plan.elided.iter().copied()).collect();
        let again = Self::certify_with(m, &u, &fenced)?;
        if again.visits.iter().map(|&(id, _)| id).chain(again.elided.iter().copied()).any(|id| !certified.contains(&id)) {
            return Err(refuse(Phase::Wave, "barrier order or participation"));
        }
        Ok(u)
    }

    /// `certify` with a barrier after each of `war`, each a `war_load` (LDS) or `broadcast_load` (any other memory) under `u`.
    fn certify_with(m: &Module, u: &Uniformity, war: &[ValueId]) -> Result<Self, V2Error> {
        if war.is_empty() && !has_barriers(m) {
            return Ok(Self::default());
        }
        let at = positions(m);
        let ctx = CertifyCtx::new(m, &at)?;
        Self::certify_with_ctx(m, &ctx, u, war)
    }

    fn certify_with_ctx(m: &Module, ctx: &CertifyCtx<'_>, u: &Uniformity, war: &[ValueId]) -> Result<Self, V2Error> {
        let mut visits = Vec::new();
        let mut elided = Vec::new();
        let war_set: FxSet<ValueId> = if war.is_empty() { FxSet::default() } else { war.iter().copied().collect() };
        let at_barrier = |id: ValueId, obligation| {
            V2Error::Refused(Refusal { phase: Phase::Wave, offset: Some(m.values[id.index()].offset), obligation, pass: None })
        };
        let uniform_visit = |b: usize, id: ValueId| -> Result<Visit, V2Error> {
            if !u.block[b] {
                return Err(at_barrier(id, NON_UNIFORM_CONTROL));
            }
            let visit = ctx.visits.visit(m, b)?;
            match visit {
                Visit::Loop { trip, .. } if !u.value[trip.index()] => Err(at_barrier(id, NON_UNIFORM_TRIP)),
                _ => Ok(visit),
            }
        };
        let mut war_count = 0usize;
        for &b in &ctx.order {
            for &id in &m.blocks[b].instructions {
                let v = &m.values[id.index()];
                if !war_set.is_empty() && war_set.contains(&id) {
                    if broadcast_space(&v.op) {
                        if !broadcast_load_with(m, ctx.at, &ctx.preds, u, id) {
                            return Err(refuse(Phase::Wave, "broadcast barrier after an unstable load"));
                        }
                    } else if !war_load_with(m, ctx.at, &ctx.preds, u, id) {
                        return Err(refuse(Phase::Wave, "WAR barrier after an unstable LDS load"));
                    }
                    visits.push((id, uniform_visit(b, id)?));
                    war_count += 1;
                    continue;
                }
                if !is_barrier(&v.op) {
                    continue;
                }
                if v.guard.is_some() {
                    return Err(refuse(Phase::Wave, "guarded barrier"));
                }
                if !u.block[b] && export_tail(m, ctx.at, id).is_some_and(|(y, _)| u.block[y]) {
                    elided.push(id);
                    continue;
                }
                visits.push((id, uniform_visit(b, id)?));
            }
        }
        if war_count != war.len() {
            return Err(refuse(Phase::Wave, "WAR barrier after an unscheduled load"));
        }
        Ok(Self { visits, elided })
    }
}

fn loop_visit(m: &Module, l: &Loop) -> Result<Visit, &'static str> {
    let in_body: Option<Vec<bool>> = (l.body.len() > 16).then(|| {
        let mut flags = vec![false; m.blocks.len()];
        for &x in &l.body {
            flags[x.0] = true;
        }
        flags
    });
    let contains = |b: BlockId| match &in_body {
        Some(flags) => flags[b.0],
        None => l.body.contains(&b),
    };
    let trip = l
        .body
        .iter()
        .find_map(|&x| {
            let t = &m.blocks[x.0].terminator;
            let leaves = t.edges().any(|e| !contains(e.to));
            match *t {
                Terminator::If { condition, .. } if leaves => Some(condition),
                Terminator::Switch { selector, .. } if leaves => Some(selector),
                _ => None,
            }
        })
        .ok_or("loop has no conditional exit")?;
    Ok(Visit::Loop { header: l.header, trip })
}

// Per-block innermost-loop index and lazy per-loop trip cache to avoid O(|body|^2 * queries).
pub(in crate::v2) struct VisitTable {
    loops: Loops,
    innermost: Vec<Option<usize>>,
    cached: Vec<OnceCell<Result<Visit, &'static str>>>,
}

impl VisitTable {
    pub(in crate::v2) fn new(m: &Module, loops: Loops) -> Self {
        let mut innermost: Vec<Option<usize>> = vec![None; m.blocks.len()];
        for (li, l) in loops.loops.iter().enumerate() {
            let len = l.body.len();
            for &b in &l.body {
                if innermost[b.0].is_none_or(|prev| len < loops.loops[prev].body.len()) {
                    innermost[b.0] = Some(li);
                }
            }
        }
        let cached = vec![OnceCell::new(); loops.loops.len()];
        Self { loops, innermost, cached }
    }

    pub(in crate::v2) fn visit(&self, m: &Module, b: usize) -> Result<Visit, V2Error> {
        let Some(li) = self.innermost[b] else {
            return Ok(Visit::Once);
        };
        (*self.cached[li].get_or_init(|| loop_visit(m, &self.loops.loops[li])))
            .map_err(|reason| refuse(Phase::Wave, reason))
    }
}

// Reusable barrier-free reachability index across many `(from, to)` queries without per-query `FxSet` builds.
#[cfg(test)]
pub(in crate::v2) struct BarrierReach {
    first_barrier: Vec<Option<usize>>,
    seen: Vec<u32>,
    stamp: u32,
    work: Vec<usize>,
}

#[cfg(test)]
impl BarrierReach {
    pub(in crate::v2) fn new(m: &Module) -> Self {
        let first_barrier = m
            .blocks
            .iter()
            .map(|b| b.instructions.iter().position(|id| is_barrier(&m.values[id.index()].op)))
            .collect();
        Self {
            first_barrier,
            seen: vec![0; m.blocks.len()],
            stamp: 0,
            work: Vec::new(),
        }
    }

    pub(in crate::v2) fn separated(
        &mut self,
        m: &Module,
        at: &[Option<(usize, usize)>],
        from: ValueId,
        to: ValueId,
    ) -> bool {
        let (Some((fb, fi)), Some((tb, ti))) = (at[from.index()], at[to.index()]) else {
            return true;
        };
        if is_barrier(&m.values[to.index()].op) {
            return true;
        }
        let fb_bar = self.first_barrier[fb].and_then(|first| {
            if first > fi {
                Some(first)
            } else {
                m.blocks[fb].instructions[fi + 1..]
                    .iter()
                    .position(|id| is_barrier(&m.values[id.index()].op))
                    .map(|rel| fi + 1 + rel)
            }
        });
        if fb == tb && ti > fi && fb_bar.is_none_or(|bp| ti < bp) {
            return false;
        }
        if fb_bar.is_some() {
            return true;
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.seen.fill(0);
            self.stamp = 1;
        }
        let stamp = self.stamp;
        self.work.clear();
        self.work.extend(m.blocks[fb].terminator.edges().map(|e| e.to.0));
        while let Some(b) = self.work.pop() {
            if self.seen[b] == stamp {
                continue;
            }
            self.seen[b] = stamp;
            let bar = self.first_barrier[b];
            if b == tb && bar.is_none_or(|bp| ti < bp) {
                return false;
            }
            if bar.is_none() {
                self.work.extend(m.blocks[b].terminator.edges().map(|e| e.to.0));
            }
        }
        true
    }
}

/// Every path from just after `from` to just before `to` crosses a barrier, back edges included.
#[cfg(test)]
pub(super) fn separated(m: &Module, at: &[Option<(usize, usize)>], from: ValueId, to: ValueId) -> bool {
    BarrierReach::new(m).separated(m, at, from, to)
}

/// Which accesses some path reaches before crossing a barrier, back edges included; block sets are kept per starting block.
pub(in crate::v2) struct Fenceless {
    barriers: Vec<Vec<usize>>,
    entered: Vec<OnceCell<Vec<u64>>>,
}

impl Fenceless {
    pub(in crate::v2) fn new(m: &Module) -> Self {
        let barriers = m.blocks.iter().map(|b| {
            let at = b.instructions.iter().enumerate().filter(|(_, id)| is_barrier(&m.values[id.index()].op));
            at.map(|(i, _)| i).collect()
        });
        Self { barriers: barriers.collect(), entered: vec![OnceCell::new(); m.blocks.len()] }
    }

    /// Blocks some barrier-free path from the exit of `from` enters.
    fn entered(&self, m: &Module, from: usize) -> &[u64] {
        self.entered[from].get_or_init(|| {
            let mut seen = vec![0u64; m.blocks.len().div_ceil(64)];
            let mut work = vec![from];
            while let Some(b) = work.pop() {
                for e in m.blocks[b].terminator.edges() {
                    let (word, bit) = (&mut seen[e.to.0 / 64], 1u64 << (e.to.0 % 64));
                    if *word & bit == 0 {
                        *word |= bit;
                        if self.barriers[e.to.0].is_empty() {
                            work.push(e.to.0);
                        }
                    }
                }
            }
            seen
        })
    }

    /// Some path from just after `from` reaches `to` before crossing a barrier.
    pub(in crate::v2) fn reaches(&self, m: &Module, (fb, fi): (usize, usize), (tb, ti): (usize, usize)) -> bool {
        let next = self.barriers[fb].iter().copied().find(|&p| p > fi);
        if fb == tb && ti > fi && next.is_none_or(|p| ti < p) {
            return true;
        }
        next.is_none()
            && self.barriers[tb].first().is_none_or(|&p| ti < p)
            && self.entered(m, fb)[tb / 64] & (1 << (tb % 64)) != 0
    }
}

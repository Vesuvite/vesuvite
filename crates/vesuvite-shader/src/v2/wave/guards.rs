//! F: route-specific dead-edge witnesses.
mod facts;
mod flow;
mod proof;
#[cfg(test)]
pub(in crate::v2) mod tests;

use facts::*;
use flow::*;
use proof::*;

pub use flow::Observed;
pub(in crate::v2) use proof::{arrived_nonempty, sole_entries};

use super::super::cfg::{EdgeId, Terminator};
use super::super::contracts::{DeadEdge, WaveModel};
use super::super::ir::{DescriptorArm, FxMap, FxSet, MaskOp, Module, Op, ValueId};
use super::super::opt::Placement;
use super::dependence::compute;
use crate::HwStage;
use std::cell::OnceCell;
use std::rc::Rc;

/// Why a `Pending` descriptor arm can never be read on one route.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Witness {
    /// The branch is constant and never takes the arm's edge.
    Constant { edge: EdgeId, condition: ValueId },
    /// The edge is taken only on `Any(mask)`, and `mask` is empty for every logical lane of the route.
    EmptyAny { edge: EdgeId, mask: ValueId },
    /// Every read of the phi executes for no lane or under a constant-false guard, or no wave path from the edge reaches a read of the arm's value.
    DeadAccess { phi: ValueId, edge: EdgeId },
}

impl Witness {
    pub fn edge(self) -> EdgeId {
        match self {
            Self::Constant { edge, .. }
            | Self::EmptyAny { edge, .. }
            | Self::DeadAccess { edge, .. } => edge,
        }
    }
}

/// Logical lanes a route launches: one bit per guest lane of every guest wave, or unknown (graphics).
pub struct LaunchShape {
    waves: Option<Vec<u64>>,
    stage: HwStage,
}

impl LaunchShape {
    /// Every route remaps lanes but never launches or drops a logical lane, so the shape is the guest's.
    pub fn of(m: &Module) -> Self {
        let lanes = m.guest.lanes();
        let size = m
            .workgroup_size
            .filter(|_| compute(m.stage))
            .and_then(|d| d.into_iter().try_fold(1u32, u32::checked_mul));
        let waves = size.filter(|&n| n > 0 && n <= 1 << 16).map(|n| {
            (0..n.div_ceil(lanes))
                .map(|w| {
                    let live = (n - w * lanes).min(lanes);
                    if live == 64 {
                        u64::MAX
                    } else {
                        (1u64 << live) - 1
                    }
                })
                .collect()
        });
        Self {
            waves,
            stage: m.stage,
        }
    }
}

/// Per-lane three-valued mask evaluation for one guest wave: `(known, value)` bit sets.
fn eval(m: &Module, mask: ValueId, launch: Option<u64>, stage: HwStage, depth: u32) -> (u64, u64) {
    const UNKNOWN: (u64, u64) = (0, 0);
    let Some(v) = m.values.get(mask.index()) else {
        return UNKNOWN;
    };
    if depth > 32 || v.guard.is_some() {
        return UNKNOWN;
    }
    let all = if m.guest.lanes() == 64 {
        u64::MAX
    } else {
        u32::MAX as u64
    };
    let sub = |x: &ValueId| eval(m, *x, launch, stage, depth + 1);
    match &v.op {
        Op::Bits(c) => (all, *c & all),
        Op::EntryExec | Op::Mask(MaskOp::Launch, _) if compute(stage) => {
            launch.map_or(UNKNOWN, |l| (all, l))
        }
        Op::Mask(MaskOp::Helpers, _) if stage != HwStage::Ps => (all, 0),
        Op::Mask(MaskOp::FromBits, a) => match a.as_slice() {
            [x] => match m.values.get(x.index()).map(|v| &v.op) {
                Some(Op::Bits(c)) => (all, *c & all),
                _ => UNKNOWN,
            },
            _ => UNKNOWN,
        },
        Op::Mask(op, a) => {
            let a = a.as_slice();
            let (k0, v0) = a.first().map_or(UNKNOWN, sub);
            let (k1, v1) = a.get(1).map_or(UNKNOWN, sub);
            let zero0 = k0 & !v0;
            let zero1 = k1 & !v1;
            let one0 = k0 & v0;
            let one1 = k1 & v1;
            match op {
                MaskOp::Not => (k0, !v0 & all),
                MaskOp::And => {
                    let known = (k0 & k1) | zero0 | zero1;
                    (known, v0 & v1 & known)
                }
                MaskOp::AndN2 => {
                    let known = (k0 & k1) | zero0 | one1;
                    (known, v0 & !v1 & known)
                }
                MaskOp::Or => {
                    let known = (k0 & k1) | one0 | one1;
                    (known, (v0 | v1) & known)
                }
                MaskOp::Xor => (k0 & k1, (v0 ^ v1) & k0 & k1),
                _ => UNKNOWN,
            }
        }
        _ => UNKNOWN,
    }
}

/// `mask` is known empty for every lane of every guest wave the route launches.
pub fn empty(m: &Module, mask: ValueId, shape: &LaunchShape) -> bool {
    let all = if m.guest.lanes() == 64 {
        u64::MAX
    } else {
        u32::MAX as u64
    };
    let check = |launch: Option<u64>| {
        let (known, value) = eval(m, mask, launch, shape.stage, 0);
        known == all && value == 0
    };
    match &shape.waves {
        Some(waves) => waves.iter().all(|&l| check(Some(l))),
        None => check(None),
    }
}

/// The edge's branch can never take it on this route; EXEC on the edge is never consulted.
fn untaken(m: &Module, edge: EdgeId, shape: &LaunchShape) -> Option<Witness> {
    let block = m.blocks.get(edge.from.0)?;
    let Terminator::If { condition, .. } = block.terminator else {
        return None;
    };
    let c = m.values.get(condition.index())?;
    if c.guard.is_some() || !block.instructions.contains(&condition) {
        return None;
    }
    match (&c.op, edge.successor) {
        (Op::Bits(0), 0) | (Op::Bits(1), 1) => Some(Witness::Constant { edge, condition }),
        (Op::Mask(MaskOp::Any, a), 0) => match a.as_slice() {
            [mask] if empty(m, *mask, shape) => Some(Witness::EmptyAny { edge, mask: *mask }),
            _ => None,
        },
        _ => None,
    }
}

/// Every use of descriptor phi `phi` is an access that executes nowhere on this route; scalar work ignores EXEC.
fn dead_access(cx: &Cx<'_>, phi: ValueId, shape: &LaunchShape) -> bool {
    let m = cx.m;
    let Some((readers, branched)) = cx.descriptor_readers().get(&phi) else {
        return false;
    };
    for v in readers.iter().map(|r| &m.values[r.index()]) {
        let Op::Mem(a) = &v.op else { return false };
        if a.descriptor != Some(phi) || a.sampler == Some(phi) {
            return false;
        }
        let guard_false = a
            .guard
            .is_some_and(|g| matches!(m.values.get(g.index()).map(|v| &v.op), Some(Op::Bits(0))));
        let no_lanes = !v.op.traits().wave_level && empty(m, a.lanes.0, shape);
        if !(guard_false || no_lanes) {
            return false;
        }
    }
    !readers.is_empty() && !branched
}

const PROOF_DEPTH: u32 = 6;
/// Path classes one tainted value keeps apart before they merge into the facts they share.
const DISJUNCTS: usize = 4;
/// Changes one block's state takes before every taint condition widens to all paths.
const WIDEN_AFTER: u32 = 8;
/// Single-entry blocks above the arm's edge whose branches seed its facts.
const ARRIVAL_DEPTH: usize = 64;
/// Block visits per reached block before the analysis gives up and leaves the arm pending.
const VISITS_PER_BLOCK: usize = 64;
/// Mask-operand levels searched below a false `Any` for a launch mask it may hold.
const LAUNCH_DEPTH: u32 = 4;

/// One module snapshot's route proofs: every `route` and `unread_route` asked of it shares one `Cx`.
pub(in crate::v2) struct RouteSession<'a> {
    cx: Cx<'a>,
}

/// `RouteSession::route` over a session of its own.
pub(in crate::v2) fn route(m: &Module, place: &Placement, phi: ValueId, edge: EdgeId) -> Result<(), Option<Observed>> {
    RouteSession::new(m, place).route(phi, edge)
}

/// `RouteSession::unread_route` over a session of its own.
pub(in crate::v2) fn unread_route(m: &Module, place: &Placement, v: ValueId, reader: ValueId) -> Result<(), Option<Observed>> {
    RouteSession::new(m, place).unread_route(v, reader)
}

impl<'a> RouteSession<'a> {
    pub(in crate::v2) fn new(m: &'a Module, place: &'a Placement) -> Self {
        Self { cx: Cx::new(m, place) }
    }

    /// The value `phi` takes over `edge` is never used: one forward dataflow pass, one state per block, shows every path class carrying it branches past each reader or replaces it first.
    pub(in crate::v2) fn routed_away(&self, phi: ValueId, edge: EdgeId) -> bool {
        self.route(phi, edge).is_ok()
    }

    /// The value `v`, which `reader` alone reads, is never used: the dataflow `routed_away` runs, from `reader`'s block.
    pub(in crate::v2) fn unread_value(&self, v: ValueId, reader: ValueId) -> bool {
        self.unread_route(v, reader).is_ok()
    }

    /// `routed_away`, or where its dataflow saw the arm observed (`None` when the edge never reaches the phi's block).
    pub(in crate::v2) fn route(&self, phi: ValueId, edge: EdgeId) -> Result<(), Option<Observed>> {
        let (m, place, scope) = (self.cx.m, self.cx.place, &self.cx.scope);
        let Some(join) = m
            .blocks
            .get(edge.from.0)
            .and_then(|b| b.terminator.edges().nth(edge.successor))
            .map(|e| e.to.0)
        else {
            return Err(None);
        };
        if !m.blocks.get(join).is_some_and(|b| b.instructions.contains(&phi)) {
            return Err(None);
        }
        let start = Rc::new(Paths(vec![arrival(m, place, scope, edge)]));
        let flow = Flow::new(&self.cx, Some((phi, edge)), None, start);
        match flow.cross(&State::default(), edge).map(|start| flow.unobserved_from(join, start)) {
            Some(true) => Ok(()),
            _ => Err(flow.seen.get()),
        }
    }

    /// `unread_value`, or where its dataflow saw `v` observed (`None` when `reader` is unplaced or `v` does not reach it).
    pub(in crate::v2) fn unread_route(&self, v: ValueId, reader: ValueId) -> Result<(), Option<Observed>> {
        let (m, place, scope) = (self.cx.m, self.cx.place, &self.cx.scope);
        let at = scope.home.get(reader.index()).copied().unwrap_or(usize::MAX);
        if at == usize::MAX || place.rpo(at) == usize::MAX || !place.dominates_here(v, at) {
            return Err(None);
        }
        let start = Rc::new(Paths(vec![entered(m, place, scope, at, Facts::default())]));
        let flow = Flow::new(&self.cx, None, Some(v), start.clone());
        match flow.unobserved_from(at, State { taint: VecMap(vec![(v, start)]), control: VecMap::default() }) {
            true => Ok(()),
            false => Err(flow.seen.get()),
        }
    }
}

/// The mask an `If` on `Any(mask)` proves empty when it takes `edge`.
fn skipped_any(m: &Module, edge: EdgeId) -> Option<ValueId> {
    let Terminator::If { condition, .. } = m.blocks.get(edge.from.0)?.terminator else {
        return None;
    };
    match &m.values.get(condition.index())?.op {
        Op::Mask(MaskOp::Any, a) if edge.successor == 1 => a.as_slice().first().copied(),
        _ => None,
    }
}

/// The mask an `If` on `Any(mask)` proves non-empty when it takes `edge`.
fn taken_any(m: &Module, edge: EdgeId) -> Option<ValueId> {
    let Terminator::If { condition, .. } = m.blocks.get(edge.from.0)?.terminator else {
        return None;
    };
    match &m.values.get(condition.index())?.op {
        Op::Mask(MaskOp::Any, a) if edge.successor == 0 => a.as_slice().first().copied(),
        _ => None,
    }
}

/// The arm's descriptor never reaches an executing read on this route: every read is dead, or no wave path from the edge reaches one.
fn unread(session: &RouteSession<'_>, phi: ValueId, edge: EdgeId, shape: &LaunchShape) -> bool {
    let cx = &session.cx;
    cx.demand.get_or_init(|| cx.descriptor_demand((32 * cx.m.blocks.len()).max(32768)))
        .as_ref().is_some_and(|live| !live.contains(&(phi, edge)))
        || dead_access(cx, phi, shape) || session.routed_away(phi, edge)
}

/// Each `Pending` descriptor arm of `m`, as its phi and edge, in value then arm order.
fn pending_arms(m: &Module) -> impl Iterator<Item = (ValueId, EdgeId)> + '_ {
    m.values.iter().enumerate().flat_map(|(i, v)| match &v.op {
        Op::DescriptorPhi(arms) => {
            arms.iter().filter(|(_, a)| matches!(a, DescriptorArm::Pending(_))).map(move |&(e, _)| (ValueId(i as u32), e)).collect()
        }
        _ => Vec::new(),
    })
}

/// The witness discharging `phi`'s `Pending` arm over `edge`, if the launch shape lets one: the edge is never taken, or
/// the arm is never read on it. `session` is asked for only when the edge may be taken.
fn witness<'s>(m: &Module, shape: &LaunchShape, phi: ValueId, edge: EdgeId, session: impl FnOnce() -> &'s RouteSession<'s>) -> Option<Witness> {
    untaken(m, edge, shape).or_else(|| unread(session(), phi, edge, shape).then_some(Witness::DeadAccess { phi, edge }))
}

/// Witnesses for every `Pending` descriptor arm the launch shape lets any route discharge; the rest stay pending.
pub fn witnesses(m: &Module) -> Vec<Witness> {
    let shape = LaunchShape::of(m);
    let place = OnceCell::new();
    let session = OnceCell::new();
    pending_arms(m)
        .filter_map(|(phi, edge)| witness(m, &shape, phi, edge, || session.get_or_init(|| RouteSession::new(m, place.get_or_init(|| Placement::of(m))))))
        .collect()
}

/// `witnesses` on each of `edges` alone, each proven once over `session`'s module: every `Pending` arm over the edge
/// with a witness, in value then arm order.
pub(in crate::v2) fn witnesses_on(session: &RouteSession<'_>, edges: &[EdgeId]) -> Vec<Vec<Witness>> {
    let m = session.cx.m;
    let shape = LaunchShape::of(m);
    let wanted: FxSet<EdgeId> = edges.iter().copied().collect();
    let mut arms: FxMap<EdgeId, Vec<ValueId>> = FxMap::default();
    for (phi, edge) in pending_arms(m).filter(|(_, e)| wanted.contains(e)) {
        arms.entry(edge).or_default().push(phi);
    }
    edges
        .iter()
        .map(|&edge| arms.get(&edge).into_iter().flatten().filter_map(|&phi| witness(m, &shape, phi, edge, || session)).collect())
        .collect()
}

/// `witnesses_on`, read off `found`, all the witnesses `witnesses` gave for the same module: each edge's, in the order found.
pub(in crate::v2) fn witnesses_among(found: &[Witness], edges: &[EdgeId]) -> Vec<Vec<Witness>> {
    let mut by_edge: FxMap<EdgeId, Vec<Witness>> = FxMap::default();
    for &w in found {
        by_edge.entry(w.edge()).or_default().push(w);
    }
    edges.iter().map(|e| by_edge.get(e).cloned().unwrap_or_default()).collect()
}

/// Independent re-check of a witness against the module and route it was issued for.
#[cfg(test)]
pub fn verify(m: &Module, witness: Witness) -> bool {
    let place = Placement::of(m);
    let session = RouteSession::new(m, &place);
    let shape = LaunchShape::of(m);
    match witness {
        Witness::Constant { edge, .. } | Witness::EmptyAny { edge, .. } => {
            untaken(m, edge, &shape) == Some(witness)
        }
        Witness::DeadAccess { phi, edge } => {
            matches!(m.values.get(phi.index()).map(|v| &v.op),
                Some(Op::DescriptorPhi(arms)) if arms.iter().any(|(e, a)| *e == edge && matches!(a, DescriptorArm::Pending(_))))
                && unread(&session, phi, edge, &shape)
        }
    }
}

/// Each edge some witness proves dead, once: certify proves every arm on a requested edge again.
pub fn dead_edges(model: WaveModel, witnesses: &[Witness]) -> Vec<DeadEdge> {
    let mut seen = FxSet::default();
    witnesses.iter().map(|w| DeadEdge { model, edge: w.edge() }).filter(|d| seen.insert(*d)).collect()
}

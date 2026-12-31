//! The `Threads` route: every host invocation runs one guest thread of a module `thread_form` proved to need no other lane.
use super::barriers::{BarrierPlan, Uniformity, positions};
use super::dependence::{PinnedReads, compute, for_each_addressing, own_lane};
use super::{Fp32Plan, NativeLds, RoutePlan, RouteRefusal, Selection, guards, pinnable};
use crate::v2::certify::{Convergence, Effects, Remap, Roots, live_values};
use crate::v2::contracts::{FloatContract, Phase, RELEASED, Refusal, Released, V2Error, V2Options, WaveModel};
use crate::v2::ir::{HostOp, IoOp, MaskOp, Module, Op, Ty, ValueId, Width};
use crate::HwStage;
use crate::v2::thread_form;

/// What the thread route made of a module.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ThreadForm {
    /// The route does not take such modules, or not on this host.
    #[default]
    Untried,
    /// A stage that is not released: compute until its programs are replayed bit-equal, and mesh by [`RELEASED`].
    Held,
    /// Every reason the prover gave; the module runs its wave route.
    Refused(Vec<thread_form::Refusal>),
    /// Proven, but a later step refused the thread module: a gap in the prover or the route.
    Dropped(RouteRefusal),
    Taken,
}

fn asks(m: &Module, options: &V2Options) -> bool {
    let target = &options.target;
    m.guest == Width::W64
        && compute(m.stage)
        && options.float == FloatContract::NvObservation
        && target.default_width == Width::W32
        && pinnable(m, target, Width::W32)
        && !pinnable(m, target, Width::W64)
}

pub(super) fn held(stage: HwStage, released: Released) -> bool {
    stage == HwStage::Cs || !released.threads
}

/// `propose` for the stages whose thread form is released.
pub(in crate::v2) fn offer(m: &Module, options: &V2Options) -> Result<Module, ThreadForm> {
    if asks(m, options) && held(m.stage, RELEASED) {
        return Err(ThreadForm::Held);
    }
    propose(m, options)
}

/// The cleaned thread module of `m`, or what the route found instead.
pub(in crate::v2) fn propose(m: &Module, options: &V2Options) -> Result<Module, ThreadForm> {
    if !asks(m, options) {
        return Err(ThreadForm::Untried);
    }
    let mut t = thread_form::of(m, options.float).map_err(ThreadForm::Refused)?;
    match crate::v2::opt::sweep_dead(&mut t) {
        Ok(_) => Ok(t),
        Err(e) => Err(dropped(m, &e)),
    }
}

/// Reports a proven module some route step refused; the caller runs the wave route instead.
pub(in crate::v2) fn dropped(m: &Module, error: &V2Error) -> ThreadForm {
    let refused = RouteRefusal::note(WaveModel::Threads, error);
    tracing::warn!(stage = ?m.stage, workgroup = ?m.workgroup_size, offset = ?refused.offset, obligation = refused.obligation, "a proven thread module was refused by its route; the guest keeps its wave route");
    ThreadForm::Dropped(refused)
}

/// The route of thread module `m`: nothing to exchange, order or remap, so only barriers and dead arms are planned.
pub(in crate::v2) fn select(m: &Module, options: &V2Options) -> Result<Selection, V2Error> {
    let target = &options.target;
    let (uniformity, barriers) = BarrierPlan::plan_alone(m)?;
    let plan = RoutePlan {
        model: WaveModel::Threads,
        pin: Some(Width::W32),
        remap: Remap::Identity,
        physical: m.workgroup_size,
        convergence: Convergence::Independent,
        quad_derivatives: false,
        barriers,
        dead: guards::witnesses(m),
        fp32: Fp32Plan::entry(m, target.profile, target.host_isa_rdna2_aco, options.float),
        pairs: None,
        exchange: None,
        native_lds: NativeLds::default(),
        refused_first: None,
        choice: None,
        zero_init_workgroup_memory: target.zero_init_workgroup_memory,
        pinned: PinnedReads::default(),
        threads: ThreadForm::Taken,
    };
    Ok(Selection { plan, uniformity: Some(uniformity), dependence: None })
}

fn at(m: &Module, v: ValueId, obligation: &'static str) -> V2Error {
    V2Error::Refused(Refusal { phase: Phase::Wave, pass: None, offset: Some(m.values[v.index()].offset), obligation })
}

/// A host op one invocation cannot answer without its subgroup.
pub(in crate::v2) fn asks_subgroup(h: HostOp) -> bool {
    Op::Host(h).traits().collective
        || matches!(
            h,
            HostOp::LaneBit { .. } | HostOp::LaneExists { .. } | HostOp::SubgroupLocalId | HostOp::LaneFetch { .. }
                | HostOp::VoteClear | HostOp::VotePublish { .. } | HostOp::VoteRead { .. }
                | HostOp::LeaderBroadcastStore { .. } | HostOp::LeaderBroadcastLoad { .. }
        )
}

/// Shows that no live operation of `m` reads another lane and that every thread of the group makes its output allocation.
///
/// A lane mask may only gate an access or a value, and only as `EntryExec` or the ballot of one thread's own `Bool`.
pub(in crate::v2) fn certify(m: &Module, u: &Uniformity) -> Result<(), V2Error> {
    let mut found: Option<V2Error> = None;
    let mut refuse = |v: ValueId, why: &'static str| {
        found.get_or_insert_with(|| at(m, v, why));
    };
    let own_bit = |mask: ValueId| match &m.values.get(mask.index()).filter(|v| v.guard.is_none())?.op {
        Op::EntryExec => Some(None),
        Op::Mask(MaskOp::Ballot, a) => match a.as_slice() {
            &[b] if m.values[b.index()].ty == Ty::BOOL => Some(Some(b)),
            _ => None,
        },
        _ => None,
    };
    let roots = Roots { reachable: false, execs: false, effects: Effects::Volatile };
    let placed = positions(m);
    live_values(m.values.len(), roots.of(m), |id, out| {
        let v = &m.values[id.index()];
        let mut gate = |mask: ValueId| match own_bit(mask) {
            Some(bit) => out.extend(bit),
            None => refuse(id, "thread module gates an operation by a mask that is not the thread's own bit"),
        };
        v.guard.iter().for_each(|g| gate(g.0));
        match &v.op {
            Op::Mem(a) => {
                gate(a.lanes.0);
                for_each_addressing(a, |x| out.push(x));
                return;
            }
            Op::Io(io) => gate(io.lanes.0),
            Op::Mask(MaskOp::LaneBit, a) => return a.as_slice().iter().for_each(|&mask| gate(mask)),
            Op::Mask(MaskOp::Mbcnt { .. }, _) if own_lane(m, id) => return,
            _ => {}
        }
        match &v.op {
            Op::Lane(..) => refuse(id, "thread module reads another lane"),
            Op::Host(h) if asks_subgroup(*h) => refuse(id, "thread module asks its subgroup"),
            op if op.uses_quad_derivatives(m.stage) => refuse(id, "thread module derives over a quad"),
            _ if v.ty == Ty::Mask => refuse(id, "thread module reads a lane mask as data"),
            Op::Io(io) if let IoOp::GsAllocReq { vertices, primitives } = io.op => {
                if !placed[id.index()].is_some_and(|(b, _)| u.block[b]) {
                    refuse(id, "thread module allocates its outputs under a per-thread branch");
                }
                // Each thread culls by its own counts, so all of them must hold the same.
                if ![vertices, primitives].iter().all(|n| u.value[n.index()]) {
                    refuse(id, "thread module allocates its outputs by counts its threads do not share");
                }
            }
            _ => {}
        }
        let effect = matches!(v.op, Op::Io(_));
        v.op.for_each_operand(|x| {
            let ty = m.values[x.index()].ty;
            // An effect's chain and lanes are no data; `Loaded` alone reads what an effect made.
            if (ty != Ty::Effect || matches!(v.op, Op::Loaded(_))) && !(effect && ty == Ty::Mask) {
                out.push(x);
            }
        });
    });
    found.map_or(Ok(()), Err)
}

const OP_CAPABILITY: u16 = 17;

/// An emitted instruction that asks the subgroup, or declares that the module may.
pub(in crate::v2) fn subgroup_instruction(inst: &[u32]) -> bool {
    match (inst[0] as u16, inst.get(1)) {
        (OP_CAPABILITY, Some(&c)) => matches!(c, 61..=68 | 4423 | 4431 | 5297 | 6026),
        (op, _) => matches!(op, 333..=366 | 4421..=4432 | 5296),
    }
}

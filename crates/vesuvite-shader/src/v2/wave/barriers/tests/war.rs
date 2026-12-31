use super::lds_loop;
use crate::v2::contracts::V2Error;
use crate::v2::ir::{EffectId, FxSet, Input, IntOp, MaskOp, Module, Op, SysValue, Ty, ValueId, Width};
use crate::v2::schedule::Action;
use crate::v2::wave::barriers::fences::{lds_write_before, war_load};
use crate::v2::wave::barriers::{BarrierPlan, NON_UNIFORM_CONTROL, Uniformity, Visit, is_barrier, positions};
use crate::v2::wave::build::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum War {
    /// `x = lds[4104]; lds[4096 + 4 * lane] = lane; if any(ballot(x < 2)) { barrier }`.
    Clean,
    /// No write: `x` is stable without a WAR barrier.
    Unwritten,
    /// The dynamic write also runs before the read, unfenced.
    Raw,
    /// The read runs under a lane-dependent branch.
    Divergent,
    /// The read and write sit in a barrier-free uniform loop; the next iteration reads after this one's write.
    LoopCarried,
    /// As `LoopCarried`, with a barrier closing each iteration.
    LoopFenced,
    /// The read and its barrier sit in a loop whose trip count differs between lanes.
    DivergentTrip,
}

/// The `War` shape at guest Wave64 over two waves; returns the module, the read and the conditional barrier.
pub(super) fn war_shape(shape: War) -> (Module, ValueId, ValueId) {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    b.m.lds_bytes = 8192;
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let four = b.value(0, Ty::U32, Op::Bits(4));
    let base = b.value(0, Ty::U32, Op::Bits(4096));
    let at = b.value(0, Ty::U32, Op::Bits(4104));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let half = b.value(0, Ty::U32, Op::Bits(64));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let scaled = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lane, four])));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[scaled, base])));
    let any_of = |b: &mut Build, block: usize, c: ValueId| {
        let ballot = b.value(block, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c])));
        b.value(block, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[ballot])))
    };
    if shape == War::Raw {
        b.effect(0, |after| lds_store(after, slot, lane));
    }
    let lb = match shape {
        War::Clean | War::Unwritten | War::Raw => 0,
        War::Divergent => {
            let c = b.value(0, Ty::BOOL, cmp_lt(lane, half));
            let body = b.block();
            let skip = b.block();
            b.branch(0, c, body, skip);
            b.effect_phi(body);
            b.jump(body, skip);
            b.effect_phi(skip);
            body
        }
        War::LoopCarried | War::LoopFenced | War::DivergentTrip => {
            let header = b.block();
            b.jump(0, header);
            b.effect_phi(header);
            header
        }
    };
    if shape == War::DivergentTrip {
        b.effect(lb, barrier);
    }
    let read = b.effect(lb, |after| lds_load(after, at));
    let x = b.value(lb, Ty::U32, Op::Loaded(EffectId(read)));
    if shape != War::Unwritten {
        b.effect(lb, |after| lds_store(after, slot, lane));
    }
    if shape == War::LoopFenced {
        b.effect(lb, barrier);
    }
    let low = b.value(lb, Ty::BOOL, cmp_lt(x, two));
    let control = any_of(&mut b, lb, low);
    let then = b.block();
    let join = b.block();
    let mut fence = ValueId(0);
    let mut place = |b: &mut Build, from: usize| {
        b.branch(from, control, then, join);
        b.effect_phi(then);
        fence = b.effect(then, barrier);
        b.jump(then, join);
        b.effect_phi(join);
    };
    match shape {
        War::Clean | War::Unwritten | War::Raw => place(&mut b, lb),
        War::Divergent => {
            let skip = b.m.blocks[lb].terminator.edges().next().unwrap().to.0;
            place(&mut b, lb);
            b.jump(join, skip);
        }
        War::LoopCarried | War::LoopFenced => {
            let i = b.phi(lb, Ty::U32);
            let next = b.value(lb, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
            let more = b.value(lb, Ty::BOOL, cmp_lt(next, user));
            let exit = b.block();
            b.branch(lb, more, lb, exit);
            b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(lb, 0), next)]);
            b.effect_phi(exit);
            let after = b.value(exit, Ty::BOOL, cmp_lt(x, two));
            let control = any_of(&mut b, exit, after);
            b.branch(exit, control, then, join);
            b.effect_phi(then);
            fence = b.effect(then, barrier);
            b.jump(then, join);
            b.effect_phi(join);
        }
        War::DivergentTrip => {
            place(&mut b, lb);
            let more = b.value(join, Ty::BOOL, cmp_lt(lane, user));
            let again = any_of(&mut b, join, more);
            let exit = b.block();
            b.branch(join, again, lb, exit);
            b.effect_phi(exit);
        }
    }
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, read, fence)
}

#[test]
fn war_barrier_after_a_backward_clean_uniform_lds_read_controls_a_barrier() {
    for shape in [War::Clean, War::LoopFenced] {
        let (m, read, fence) = war_shape(shape);
        let u = Uniformity::analyze(&m);
        let Err(V2Error::Refused(r)) = BarrierPlan::certify(&m, &u) else {
            panic!("{shape:?}: the later write keeps the read unstable without a WAR barrier");
        };
        assert_eq!(r.obligation, NON_UNIFORM_CONTROL, "{shape:?}");
        let (u, plan) = BarrierPlan::plan(&m).unwrap_or_else(|e| panic!("{shape:?}: {e:?}"));
        assert_eq!(plan.war_loads(&m), FxSet::from_iter([read]), "{shape:?}");
        let trace = plan.trace().0;
        let fenced = m.values.iter().enumerate().filter(|(_, v)| is_barrier(&v.op)).count();
        assert_eq!(trace.len(), fenced + 1, "{shape:?}: every IR barrier plus the WAR barrier");
        assert!(trace.iter().position(|&x| x == read) < trace.iter().position(|&x| x == fence), "{shape:?}");
        let at = positions(&m);
        assert!(u.block[at[fence.index()].unwrap().0], "{shape:?}");
        if shape == War::LoopFenced {
            let (_, visit) = plan.visits.iter().find(|(x, _)| *x == read).unwrap();
            let Visit::Loop { trip, .. } = visit else { panic!("the WAR barrier runs per iteration") };
            assert!(u.value[trip.index()]);
        }
        let schedule = crate::v2::schedule::WaveSchedule::lower(
            &m,
            crate::v2::contracts::WaveModel::Native(Width::W64),
            &plan,
            None,
        );
        let steps: Vec<_> = schedule.blocks.iter().flat_map(|b| &b.steps).collect();
        let load = steps.iter().position(|s| s.value == read && s.action == Action::Load).unwrap();
        assert_eq!(steps[load + 1].action, Action::Barrier, "{shape:?}: the WAR barrier follows its read");
        assert_eq!(steps[load + 1].value, read);
        let barriers: Vec<ValueId> = steps.iter().filter(|s| s.action == Action::Barrier).map(|s| s.value).collect();
        assert_eq!(barriers, trace, "{shape:?}: scheduled barriers are exactly the certified trace");
    }
}

#[test]
fn war_barrier_is_never_added_where_uniformity_alone_certifies() {
    let (m, ..) = war_shape(War::Unwritten);
    let (_, plan) = BarrierPlan::plan(&m).unwrap();
    assert!(plan.war_loads(&m).is_empty());
    let (m, ..) = lds_loop(true, true, false);
    assert!(BarrierPlan::plan(&m).unwrap().1.war_loads(&m).is_empty());
}

#[test]
fn war_barrier_refuses_raw_divergent_loop_carried_and_divergent_trip_reads() {
    for shape in [War::Raw, War::Divergent, War::LoopCarried, War::DivergentTrip] {
        let (m, read, _) = war_shape(shape);
        let at = positions(&m);
        let u = Uniformity::analyze(&m);
        let lb = at[read.index()].unwrap().0;
        let (backward, uniform) = (lds_write_before(&m, &at, &u.block, read), u.block[lb]);
        match shape {
            War::Raw | War::LoopCarried => assert!(backward && uniform, "{shape:?}: an unfenced write precedes the read"),
            War::Divergent | War::DivergentTrip => assert!(!uniform, "{shape:?}: the read's block is not uniform"),
            _ => unreachable!(),
        }
        assert!(!war_load(&m, &at, &u, read), "{shape:?}");
        let Err(V2Error::Refused(_)) = BarrierPlan::plan(&m) else {
            panic!("{shape:?} must stay refused");
        };
        assert!(BarrierPlan::certify_with(&m, &u, &[read]).is_err(), "{shape:?}: a forced WAR barrier fails closed");
    }
}

#[test]
fn war_barrier_emits_and_passes_the_emission_trace() {
    use crate::v2::cfg::{BlockId, StructuredNode};
    use crate::v2::contracts::{WaveLowering, WavePlan};
    use crate::v2::wave::Wave;
    for width in [Width::W64, Width::W32] {
        let (mut m, read, _) = war_shape(War::Clean);
        m.regions = vec![
            StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(1))], no: vec![], merge: BlockId(2) },
            StructuredNode::Return(BlockId(2)),
        ];
        let mut target = caps(width, true);
        target.zero_init_workgroup_memory = true;
        let route = Wave.lower(m, options(target)).unwrap_or_else(|e| panic!("{width:?}: {e:?}"));
        let plan = WavePlan::seal(route);
        assert!(plan.execution().barriers.0.contains(&read), "{width:?}");
        let out = plan.emit(&crate::v2::emit_spirv::Emitter).unwrap_or_else(|e| panic!("{width:?}: {e:?}"));
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&out.view().words, "vulkan1.3").unwrap_or_else(|e| panic!("{width:?}: {e}"));
        }
    }
}

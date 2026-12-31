use super::*;
use crate::v2::ir::{DescKind, EffectId, ExecMask, HostOp, Input, IntOp, LaneOp, MaskOp, SysValue, TableBounds, Ty, Width};
use crate::v2::schedule::Action;
use crate::v2::wave::build::*;
use crate::v2::wave::dependence::{Cross, Dependence, Mode};

mod broadcast;
mod broadcast_wide;
mod records;
mod war;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tail {
    Exports,
    Lds,
    LateBarrier,
    EarlyReturn,
}

/// 128 threads: `if (local == 0) { [X]; export } [Y]; export`, the empty-output dummy primitive epilogue.
fn dummy_epilogue(stage: HwStage, tail: Tail) -> (Module, ValueId, ValueId) {
    let mut b = Build::new(stage, Width::W64, Some([128, 1, 1]));
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let first = b.value(0, Ty::BOOL, cmp_eq(lane, zero));
    let dummy = b.block();
    let join = b.block();
    b.branch(0, first, dummy, join);
    b.effect_phi(dummy);
    let x = b.effect(dummy, barrier);
    b.effect(dummy, |a| export(a, zero));
    if tail == Tail::Lds {
        b.effect(dummy, |a| lds_store(a, zero, lane));
    }
    if tail == Tail::EarlyReturn {
        let out = b.block();
        b.branch(dummy, first, join, out);
        b.effect_phi(out);
    } else {
        b.jump(dummy, join);
    }
    b.effect_phi(join);
    let y = b.effect(join, barrier);
    b.effect(join, |a| export(a, lane));
    if tail == Tail::LateBarrier {
        b.effect(join, barrier);
    }
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, x, y)
}

#[test]
fn mesh_dummy_primitive_barrier_is_elided_and_never_scheduled() {
    let (m, x, y) = dummy_epilogue(HwStage::Ms, Tail::Exports);
    let u = Uniformity::analyze(&m);
    let at = positions(&m);
    assert!(!u.block[at[x.index()].unwrap().0], "only the wave holding invocation 0 runs X");
    let plan = BarrierPlan::certify(&m, &u).unwrap();
    assert_eq!(plan.elided, vec![x]);
    assert_eq!(plan.trace().0, vec![y]);
    let schedule = crate::v2::schedule::WaveSchedule::lower(
        &m,
        crate::v2::contracts::WaveModel::Native(Width::W64),
        &plan,
        None,
    );
    let barriers: Vec<ValueId> = schedule
        .blocks
        .iter()
        .flat_map(|b| &b.steps)
        .filter(|s| s.action == Action::Barrier)
        .map(|s| s.value)
        .collect();
    assert_eq!(barriers, plan.trace().0, "scheduled barriers are exactly the certified trace");
}

#[test]
fn non_uniform_barrier_elision_fails_closed() {
    for (stage, tail) in [
        (HwStage::Cs, Tail::Exports),
        (HwStage::Ms, Tail::Lds),
        (HwStage::Ms, Tail::LateBarrier),
        (HwStage::Ms, Tail::EarlyReturn),
    ] {
        let (m, ..) = dummy_epilogue(stage, tail);
        let Err(V2Error::Refused(r)) = BarrierPlan::plan(&m) else {
            panic!("{stage:?} {tail:?} must refuse");
        };
        assert_eq!(r.obligation, "barrier control is not workgroup-uniform", "{stage:?} {tail:?}");
    }
}

/// `loop { r = lds[0]; [barrier]; lds[lane] = r; [barrier] } while i < user`, guest Wave64.
fn lds_loop(mid: bool, tail: bool, ballot_trip: bool) -> (Module, ValueId, ValueId) {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let header = b.block();
    b.jump(0, header);
    b.effect_phi(header);
    let i = b.phi(header, Ty::U32);
    let read = b.effect(header, |after| lds_load(after, zero));
    let r = b.value(header, Ty::U32, Op::Loaded(EffectId(read)));
    if mid {
        b.effect(header, barrier);
    }
    let write = b.effect(header, |after| lds_store(after, slot, r));
    if tail {
        b.effect(header, barrier);
    }
    let next = b.value(header, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    let cond = if ballot_trip {
        let lt = b.value(header, Ty::BOOL, cmp_lt(lane, user));
        let ballot = b.value(header, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
        b.value(header, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[ballot])))
    } else {
        b.value(header, Ty::BOOL, cmp_lt(next, user))
    };
    let exit = b.block();
    b.branch(header, cond, header, exit);
    b.effect_phi(exit);
    b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(header, 0), next)]);
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, read, write)
}

#[test]
fn f230_back_edge_only_lds_hazard_refuses_split_halves() {
    let (m, read, write) = lds_loop(true, false, false);
    let at = positions(&m);
    assert!(
        separated(&m, &at, read, write),
        "straight-line pair is fenced"
    );
    assert!(
        !separated(&m, &at, write, read),
        "next iteration's read is not"
    );
    let u = Uniformity::analyze(&m);
    let plan = BarrierPlan::certify(&m, &u).unwrap();
    assert!(matches!(plan.visits[..], [(_, Visit::Loop { .. })]));
    let dep = Dependence::analyze(&m, Mode::Halves);
    assert!(
        dep.obstacles.iter().any(|o| o.kind == Cross::Alias),
        "{:?}",
        dep.obstacles
    );
}

#[test]
fn f230_fenced_back_edge_admits_split_halves() {
    let (m, read, write) = lds_loop(true, true, false);
    let at = positions(&m);
    assert!(separated(&m, &at, write, read));
    let u = Uniformity::analyze(&m);
    let plan = BarrierPlan::certify(&m, &u).unwrap();
    assert_eq!(plan.visits.len(), 2);
    assert!(
        plan.visits
            .iter()
            .all(|(_, v)| matches!(v, Visit::Loop { .. }))
    );
    let dep = Dependence::analyze(&m, Mode::Halves);
    assert!(dep.obstacles.is_empty(), "{:?}", dep.obstacles);
}

#[test]
fn workgroup_uniform_user_data_loop_barrier_admitted() {
    let (m, ..) = lds_loop(true, true, false);
    let u = Uniformity::analyze(&m);
    let plan = BarrierPlan::certify(&m, &u).unwrap();
    let Some((_, Visit::Loop { trip, .. })) = plan.visits.first() else {
        panic!("loop visit expected");
    };
    assert!(u.value[trip.index()]);
    assert_eq!(plan.trace().0.len(), 2);
}

#[test]
fn subgroup_uniform_any_condition_refused_for_barrier() {
    let (m, ..) = lds_loop(true, true, true);
    let Err(V2Error::Refused(r)) = BarrierPlan::plan(&m) else {
        panic!("ballot-derived trip must refuse");
    };
    assert_eq!(r.obligation, "barrier control is not workgroup-uniform");
}

#[test]
fn ballot_branch_around_barrier_refused_user_branch_admitted() {
    for ballot in [true, false] {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let cond = if ballot {
            let lt = b.value(0, Ty::BOOL, cmp_lt(lane, user));
            let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
            b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mask])))
        } else {
            b.value(0, Ty::BOOL, cmp_lt(zero, user))
        };
        let then = b.block();
        let join = b.block();
        b.branch(0, cond, then, join);
        b.effect_phi(then);
        b.effect(then, barrier);
        b.jump(then, join);
        b.effect_phi(join);
        b.close_effect_phis();
        b.m.verify().unwrap();
        assert_eq!(BarrierPlan::plan(&b.m).is_ok(), !ballot);
    }
}

/// `if any(entry & ballot(x == 0)) { barrier }` after `x = prefix()`, guest Wave64 over two waves: admitted without WAR barriers.
fn barrier_under(prefix: impl FnOnce(&mut Build) -> ValueId) -> bool {
    barrier_under_war(prefix) == Some(0)
}

/// The WAR barriers `barrier_under` needs, `None` when refused.
fn barrier_under_war(prefix: impl FnOnce(&mut Build) -> ValueId) -> Option<usize> {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let x = prefix(&mut b);
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let eq = b.value(0, Ty::BOOL, cmp_eq(x, zero));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
    let masked = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[masked])));
    let then = b.block();
    let join = b.block();
    b.branch(0, any, then, join);
    b.effect_phi(then);
    b.effect(then, barrier);
    b.jump(then, join);
    b.effect_phi(join);
    b.close_effect_phis();
    b.m.verify().unwrap();
    BarrierPlan::plan(&b.m).ok().map(|(_, p)| p.war_loads(&b.m).len())
}

fn table(b: &mut Build, entry: u64, kind: ResourceType) -> ValueId {
    let index = b.value(0, Ty::U32, Op::Bits(entry));
    let ty = Ty::Desc(DescKind::Buffer);
    let bounds = TableBounds::Header;
    b.value(0, ty, Op::Descriptor(ResourceProvenance::Table { slot: 0, index, kind, bounds }))
}

fn buffer_store(b: &mut Build, descriptor: ValueId, data: ValueId) {
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    b.effect(0, |after| {
        let Op::Mem(mut a) = buffer_load(after, descriptor, zero, ValueId(0), false) else {
            unreachable!()
        };
        a.op = MemOp::Store;
        a.data = args(&[data]);
        a.result = None;
        Op::Mem(a)
    });
}

#[test]
fn read_only_or_unwritten_buffer_data_controls_a_barrier() {
    for (kind, written, ok) in [
        (ResourceType::Cbv, Some(1), true),
        (ResourceType::Srv, Some(1), true),
        (ResourceType::Uav, None, true),
        (ResourceType::Uav, Some(2), true),
        (ResourceType::Uav, Some(1), true),
    ] {
        let admitted = barrier_under(|b| {
            let d = table(b, 1, kind);
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            let load = b.effect(0, |after| buffer_load(after, d, zero, ValueId(0), false));
            let x = b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
            if let Some(entry) = written {
                let w = table(b, entry, ResourceType::Uav);
                let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
                buffer_store(b, w, lane);
            }
            x
        });
        assert_eq!(admitted, ok, "{kind:?} written at {written:?}");
    }
}

#[test]
fn f389_a_load_masked_to_part_of_the_group_never_controls_a_barrier() {
    let ballot = |b: &mut Build, k: u64| {
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let n = b.value(0, Ty::U32, Op::Bits(k));
        let lt = b.value(0, Ty::BOOL, cmp_lt(lane, n));
        b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])))
    };
    let masked_load = |lanes: &dyn Fn(&mut Build) -> ValueId| {
        barrier_under(|b| {
            let d = table(b, 1, ResourceType::Cbv);
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            let mask = lanes(b);
            let load = b.effect(0, |after| buffer_load(after, d, zero, mask, false));
            b.value(0, Ty::U32, Op::Loaded(EffectId(load)))
        })
    };
    assert!(masked_load(&|_| ValueId(0)), "every lane loads the fixed address");
    assert!(masked_load(&|b| b.value(0, Ty::Mask, Op::Bits(0))), "no lane loads: every lane reads zero");
    assert!(!masked_load(&|b| ballot(b, 64)), "the first 64 of 128 lanes load, the rest read zero");
    assert!(
        !masked_load(&|b| {
            let m = ballot(b, 64);
            b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), m])))
        }),
        "an entry subset is not entry-or-none"
    );
}

#[test]
fn explicit_lod_image_reads_of_unwritten_views_control_a_barrier() {
    use crate::v2::ir::{Address, ImageOp, LodMode, SampleKind};
    for (lod, kind, written, ok) in [
        (LodMode::Lod, ResourceType::Srv, false, true),
        (LodMode::Zero, ResourceType::Uav, false, true),
        (LodMode::Implicit, ResourceType::Srv, false, false),
        (LodMode::Lod, ResourceType::Uav, true, false),
    ] {
        let admitted = barrier_under(|b| {
            let d = table(b, 1, kind);
            let sampler = b.value(0, Ty::Desc(DescKind::Sampler), Op::Descriptor(ResourceProvenance::ImmediateSampler([0; 4])));
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            let gather = b.effect(0, |after| {
                let Op::Mem(mut a) = buffer_load(after, d, zero, ValueId(0), false) else {
                    unreachable!()
                };
                a.op = MemOp::Image(ImageOp::Gather4 { kind: SampleKind::Plain, lod, clamp: false });
                a.space = MemSpace::Image;
                a.sampler = Some(sampler);
                a.address = Address::Image {
                    coords: vec![zero, zero],
                    offset: None,
                    bias: None,
                    compare: None,
                    lod: Some(zero),
                    gradients: Vec::new(),
                };
                Op::Mem(a)
            });
            let x = b.value(0, Ty::U32, Op::Loaded(EffectId(gather)));
            if written {
                let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
                buffer_store(b, d, lane);
            }
            x
        });
        assert_eq!(admitted, ok, "{lod:?} {kind:?} written {written}");
    }
}

#[test]
fn lds_read_fenced_from_every_overlapping_write_controls_a_barrier() {
    // (fence before the read, address of a write after it as `lane * stride + base`, readfirstlane, WAR barriers)
    for (fenced, after, first, ok) in [
        (true, None, false, Some(0)),
        (true, Some((12, 4)), true, Some(0)),
        (true, Some((4, 0)), false, Some(1)),
        (true, Some((12, 0)), false, Some(1)),
        (false, None, false, None),
    ] {
        let admitted = barrier_under_war(|b| {
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            b.effect(0, |after| lds_store(after, zero, lane));
            if fenced {
                b.effect(0, barrier);
            }
            let load = b.effect(0, |after| lds_load(after, zero));
            let mut x = b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
            if first {
                x = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[x])));
            }
            if let Some((stride, base)) = after {
                let s = b.value(0, Ty::U32, Op::Bits(stride));
                let k = b.value(0, Ty::U32, Op::Bits(base));
                let scaled = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lane, s])));
                let at = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[scaled, k])));
                b.effect(0, |after| lds_store(after, at, lane));
            }
            x
        });
        assert_eq!(admitted, ok, "fenced {fenced}, later write {after:?}");
    }
}

#[test]
fn ballot_any_needs_the_ballot_in_the_reading_block() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let eq = b.value(0, Ty::BOOL, cmp_eq(user, zero));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
    let mid = b.block();
    b.jump(0, mid);
    b.effect_phi(mid);
    let any = b.value(mid, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[ballot])));
    let local = b.value(mid, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
    let any_local = b.value(mid, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[local])));
    let bit = b.value(mid, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ballot])));
    let bit_local = b.value(mid, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[local])));
    let host_bit = b.value(mid, Ty::BOOL, Op::Host(HostOp::LaneBit { mask: ballot, half: 0 }));
    let host_bit_local = b.value(mid, Ty::BOOL, Op::Host(HostOp::LaneBit { mask: local, half: 1 }));
    b.close_effect_phis();
    b.m.verify().unwrap();
    let u = Uniformity::analyze(&b.m);
    assert!(!u.value[any.index()], "a ballot from another block may hold other lanes");
    assert!(u.value[any_local.index()]);
    assert!(!u.value[bit.index()], "a ballot from another block may miss the reading lane");
    assert!(u.value[bit_local.index()], "a lane's bit of a same-block ballot of a uniform condition is that condition");
    assert!(!u.value[host_bit.index()], "HostOp::LaneBit of a cross-block ballot is not uniform");
    assert!(u.value[host_bit_local.index()], "HostOp::LaneBit of a same-block uniform ballot is uniform");
}

/// `if cond { barrier }` in a guest Wave64 workgroup of `size`.
fn barrier_if(size: [u32; 3], cond: impl FnOnce(&mut Build) -> ValueId) -> bool {
    let mut b = Build::cs(Width::W64, size);
    let c = cond(&mut b);
    let then = b.block();
    let join = b.block();
    b.branch(0, c, then, join);
    b.effect_phi(then);
    b.effect(then, barrier);
    b.jump(then, join);
    b.effect_phi(join);
    b.close_effect_phis();
    b.m.verify().unwrap();
    BarrierPlan::plan(&b.m).is_ok()
}

/// `user[sgpr] != 0 ? exec : 0`, the lifted `s_cselect_b64 s, exec, 0`.
fn exec_if_user(b: &mut Build, sgpr: u8) -> ValueId {
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(sgpr)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let set = b.value(0, Ty::BOOL, cmp_lt(zero, user));
    let none = b.value(0, Ty::Mask, Op::Bits(0));
    b.value(0, Ty::Mask, Op::Select { condition: set, yes: ValueId(0), no: none })
}

fn lane_ballot(b: &mut Build) -> ValueId {
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(3)));
    let lt = b.value(0, Ty::BOOL, cmp_lt(lane, user));
    b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])))
}

#[test]
fn entry_exec_selections_stay_all_or_none_under_andn2_and_lane_bits() {
    let any = |b: &mut Build, m: ValueId| b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[m])));
    assert!(barrier_if([128, 1, 1], |b| {
        let (x, y) = (exec_if_user(b, 1), exec_if_user(b, 2));
        let both = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[x, y])));
        let rest = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[ValueId(0), both])));
        any(b, rest)
    }));
    assert!(barrier_if([128, 1, 1], |b| {
        let x = exec_if_user(b, 1);
        b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[x])))
    }));
    assert!(!barrier_if([128, 1, 1], |b| {
        let lanes = lane_ballot(b);
        let rest = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[ValueId(0), lanes])));
        any(b, rest)
    }), "exec minus a lane-varying ballot differs between waves");
    assert!(!barrier_if([128, 1, 1], |b| {
        let lanes = lane_ballot(b);
        b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[lanes])))
    }), "a lane's bit of a lane-varying ballot differs between lanes");
}

#[test]
fn local_id_bounds_decide_a_ballot_around_a_barrier() {
    let below = |limit: u64| {
        move |b: &mut Build| {
            let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let k = b.value(0, Ty::U32, Op::Bits(limit));
            let lt = b.value(0, Ty::BOOL, cmp_lt(lane, k));
            let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
            let m = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
            b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[m])))
        }
    };
    assert!(barrier_if([512, 1, 1], below(1024)), "every invocation is below 1024");
    assert!(!barrier_if([512, 1, 1], below(256)), "waves above 256 skip the barrier");
}

#[test]
fn guarded_barrier_refused() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let id = b.effect(0, barrier);
    b.m.values[id.index()].guard = Some(ExecMask(ValueId(0)));
    assert!(BarrierPlan::plan(&b.m).is_err());
}

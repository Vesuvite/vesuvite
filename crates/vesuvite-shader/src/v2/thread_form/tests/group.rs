//! What all threads of a group have to do together.
use super::*;
use crate::v2::wave::build::barrier;

/// A barrier behind a branch: on a group id, or on a vote.
fn guarded_barrier(vote: bool) -> Module {
    let mut k = Kit::new(64);
    let zero = k.k(0);
    let group = k.b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
    let ask = if vote {
        let mask = k.some_lanes(0, k.lane);
        k.any(0, mask)
    } else {
        let one = k.k(1);
        let odd = k.int(0, IntOp::And, &[group, one]);
        k.b.value(0, Ty::BOOL, cmp_eq(odd, zero))
    };
    let (arm, _) = k.arm(0, ask);
    k.b.effect(arm, barrier);
    k.keep(0, 0, k.lane, k.all);
    k.done()
}

#[test]
fn a_barrier_needs_every_thread_of_the_group() {
    accepted(&guarded_barrier(false));
    refused(&guarded_barrier(true), Reason::BarrierNotGroupWide, &["barrier"]);
}

/// A mesh group whose first thread asks for the output, as every title mesh does; then one export per lane.
fn mesh(per_lane: bool, in_arm: bool) -> Module {
    let mut k = Kit::of(HwStage::Ms, 128);
    let (zero, forty, twelve) = (k.k(0), k.k(40), k.k(12));
    let group = k.b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
    let base = if per_lane { k.lane } else { group };
    let some = k.int(0, IntOp::And, &[base, twelve]);
    let count = k.add(0, some, forty);
    let mut at = 0;
    if in_arm {
        let wave = k.b.value(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
        let first = k.b.value(0, Ty::BOOL, cmp_eq(wave, zero));
        at = k.arm(0, first).0;
    }
    let all = k.all;
    k.b.effect(at, |after| Op::Io(Box::new(IoAccess { after, op: IoOp::GsAllocReq { vertices: count, primitives: forty }, lanes: ExecMask(all), guard: None })));
    let end = if in_arm { at + 1 } else { 0 };
    let x = k.noise(end, k.lane);
    let export = k.b.effect(end, |after| crate::v2::wave::build::export(after, x));
    if let Op::Io(io) = &mut k.b.m.values[export.index()].op
        && let IoOp::Export { target, .. } = &mut io.op
    {
        *target = ExportTarget::Prim;
    }
    k.done()
}

#[test]
fn every_thread_of_a_mesh_group_asks_for_the_same_output() {
    accepted(&mesh(false, false));
    accepted(&mesh(false, true));
    refused(&mesh(true, false), Reason::BarrierNotGroupWide, &["counts"]);
}

#[test]
fn other_stages_and_narrow_waves_are_not_tried() {
    let pixel = Build::ps(Width::W64).m;
    let narrow = Build::cs(Width::W32, [64, 1, 1]).m;
    for m in [pixel, narrow] {
        assert_eq!(refusals(&m), [Reason::Stage]);
    }
}

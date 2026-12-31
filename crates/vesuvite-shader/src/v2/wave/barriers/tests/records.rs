//! Row 11 of the list of places that know host ops by name: a barrier behind a condition from a record or from push data.
use super::*;
use crate::v2::ir::{HostField, PushKey};
use vesuvite_gpu_abi::push_plan::Kind;

/// `if (word == 0) barrier`, 128 threads, `word` made by `make` from a lane's and the group's number.
fn behind(make: impl FnOnce(&mut Build, ValueId, ValueId) -> ValueId) -> (Module, usize) {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let group = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let word = make(&mut b, lane, group);
    let condition = b.value(0, Ty::BOOL, cmp_eq(word, zero));
    let (arm, join) = (b.block(), b.block());
    b.branch(0, condition, arm, join);
    b.effect_phi(arm);
    b.effect(arm, barrier);
    b.jump(arm, join);
    b.effect_phi(join);
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, arm)
}

fn host(b: &mut Build, ty: Ty, op: HostOp) -> ValueId {
    b.value(0, ty, Op::Host(op))
}

fn pick(b: &mut Build, index: ValueId) -> ValueId {
    let base = host(b, Ty::U64, HostOp::HostBlockAddress { field: HostField::ViewHeap });
    host(b, Ty::U32, HostOp::HeapWord { base, index, word: 3 })
}

#[test]
fn a_barrier_behind_a_word_all_lanes_share_stays_proven() {
    let plan = HostOp::PushWord { key: PushKey::Plan { slot: 1, entry: 2, kind: Kind::Records, half: 0 } };
    let shared: [(&str, Box<dyn Fn(&mut Build, ValueId, ValueId) -> ValueId>); 4] = [
        ("push word", Box::new(move |b, _, _| host(b, Ty::U32, plan))),
        ("host block", Box::new(|b, _, _| host(b, Ty::U32, HostOp::HostBlockAddress { field: HostField::FaultRingSize }))),
        ("table word", Box::new(|b, _, _| host(b, Ty::U32, HostOp::TableWord { slot: 0, entry: 2, word: 2 }))),
        ("pick by the group", Box::new(|b, _, group| pick(b, group))),
    ];
    for (name, make) in shared {
        let (m, arm) = behind(make);
        let u = Uniformity::analyze(&m);
        assert!(u.block[arm], "{name}");
        let plan = BarrierPlan::certify(&m, &u).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(plan.trace().0.len(), 1, "{name}");
    }
}

#[test]
fn a_barrier_behind_a_pick_by_the_lane_is_refused() {
    let (m, arm) = behind(|b, lane, _| pick(b, lane));
    assert!(!Uniformity::analyze(&m).block[arm]);
    let Err(V2Error::Refused(r)) = BarrierPlan::plan(&m) else { panic!("must refuse") };
    assert_eq!(r.obligation, "barrier control is not workgroup-uniform");
}

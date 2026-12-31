use super::*;
use crate::ResourceType::{self, Srv, Uav};
use crate::v2::ir::{DescKind, EffectId, IntOp, ResourceProvenance};
use crate::v2::wave::build::*;
use crate::v2::wave::dependence::Mode;

/// `lds[readlane(lane, load & 63) << 2] = lane` beside a buffer write: the module, the lane index, the read and the store.
fn store_at_a_read_lane(kind: ResourceType) -> (Module, ValueId, ValueId, ValueId) {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let descriptor = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind }));
    let load = b.effect(0, |after| buffer_load(after, descriptor, user, ValueId(0), true));
    let loaded = b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
    b.effect(0, |after| global_store(after, user, user));
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (low, two) = (b.value(0, Ty::U32, Op::Bits(63)), b.value(0, Ty::U32, Op::Bits(2)));
    let at = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[loaded, low])));
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lane, at])));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[read, two])));
    let store = b.effect(0, |after| lds_store(after, slot, lane));
    b.m.lds_bytes = 512;
    b.m.verify().unwrap();
    (b.m, at, read, store)
}

fn planned(m: &Module) -> PairPlan {
    PairPlan::plan(m, &caps(Width::W32, true), &Dependence::analyze(m, Mode::Halves)).unwrap()
}

#[test]
fn an_ordered_store_takes_one_elected_lane_only_if_its_address_was_read_at_a_stable_lane() {
    for (kind, one) in [(Srv, true), (Uav, false)] {
        let (m, _, _, store) = store_at_a_read_lane(kind);
        let plan = planned(&m);
        assert!(plan.stores.contains(&store), "{kind:?}: the lanes' stores meet in one address");
        assert_eq!(uniform_serial_store(&m, store, &pair_uniformity(&m, &plan)), one, "{kind:?}");
    }
}

#[test]
fn a_lane_read_shares_a_pair_no_further_than_its_lane() {
    let (m, at, read, _) = store_at_a_read_lane(Srv);
    let mut plan = planned(&m);
    assert!(pair_uniformity(&m, &plan)[read.index()]);
    plan.shared[at.index()] = false;
    assert!(!pair_uniformity(&m, &plan)[read.index()]);
}

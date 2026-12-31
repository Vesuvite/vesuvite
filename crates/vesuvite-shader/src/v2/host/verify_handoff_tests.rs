use super::HostModule;
use super::verify_tests::{host_with, refusal_of};
use crate::HwStage;
use crate::v2::contracts::WaveModel;
use crate::v2::ir::{BARRIER_WORKGROUP_SEMANTICS, EffectId, HostOp, HostScope, Op, Ty, ValueId, Width};

fn with_barrier(model: WaveModel, scope: HostScope) -> HostModule {
    let barrier = HostOp::WorkgroupBarrier {
        after: EffectId(ValueId(1)),
        slot: None,
        scope,
        semantics: BARRIER_WORKGROUP_SEMANTICS,
    };
    host_with(model, vec![(Ty::Effect, Op::Host(barrier))])
}

#[test]
fn native_compute_accepts_an_unslotted_subgroup_barrier_only_when_it_converges() {
    for width in [Width::W32, Width::W64] {
        let mut h = with_barrier(WaveModel::Native(width), HostScope::Subgroup);
        h.verify().unwrap();
        h.converges = false;
        assert_eq!(refusal_of(h.verify()), "collective host op without a certified reconvergence mode");
    }
}

#[test]
fn native_graphics_refuses_a_subgroup_barrier() {
    let mut h = with_barrier(WaveModel::Native(Width::W32), HostScope::Subgroup);
    h.module.stage = HwStage::Ps;
    h.module.workgroup_size = None;
    h.physical = None;
    assert_eq!(refusal_of(h.verify_host_only()), "malformed host op");
}

#[test]
fn unpaired_non_native_models_still_refuse_a_subgroup_barrier() {
    for model in [WaveModel::WidthIndependent, WaveModel::IndependentHalves, WaveModel::LowHalfLaunched] {
        with_barrier(model, HostScope::Workgroup).verify().unwrap();
        let h = with_barrier(model, HostScope::Subgroup);
        assert_eq!(refusal_of(h.verify()), "host op outside split exchange", "{model:?}");
    }
}

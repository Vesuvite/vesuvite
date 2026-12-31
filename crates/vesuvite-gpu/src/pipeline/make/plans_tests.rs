//! The push plans of a pipeline are checked where the title creates it, not where it draws.

use vesuvite_gpu_abi::push_plan::RootKind;

use super::super::interface::tests::{a_run, shader, translate};
use super::super::interface::{Choice, Why};
use super::*;
use crate::shader_cache::test_device::with_test_device;
use crate::shader_cache::test_support;

const ROOTS: [(u8, RootKind); 2] = [(0, RootKind::Table), (1, RootKind::Table)];

fn graphics(shaders: [&Arc<Shader>; 2]) -> Arc<Pending> {
    let shaders = shaders.map(Arc::clone).to_vec();
    Arc::new(Pending::new_in(a_run(), shaders, Some(Box::new(GraphicsState::default()))))
}

#[test]
fn a_fault_known_at_creation_leaves_the_pipeline_out_before_any_draw() {
    let (vs, bad) = (shader("vertex", "3000000000000001"), shader("pixel", "3000000000000003"));
    translate(&vs, &ROOTS);
    translate(&bad, &[ROOTS[0], ROOTS[1], (4, RootKind::Constants(2))]);
    let p = graphics([&vs, &bad]);
    assert_eq!(p.choice, Choice::Records);
    check_plans(&p);
    assert!(matches!(p.made.get(), Some(None)), "nothing was asked, and it is settled");
    queue_at(&p, HOT);
    assert_eq!(p.queue_state.load(Ordering::Acquire), NOT_QUEUED);

    let good = shader("pixel", "3000000000000004");
    translate(&good, &ROOTS);
    let p = graphics([&vs, &good]);
    check_plans(&p);
    assert!(p.made.get().is_none() && Pending::stage_plan(&p).is_none(), "plans that hold need no worker");
}

#[test]
fn a_pipeline_of_which_nothing_is_known_is_checked_by_a_worker() {
    let _device = with_test_device(&test_support::caps(1));
    let fault = |hash: [&str; 2]| {
        let (vs, ps) = (shader("vertex", hash[0]), shader("pixel", hash[1]));
        translate(&vs, &ROOTS);
        graphics([&vs, &ps])
    };
    let p = fault(["3100000000000001", "3100000000000002"]);
    let job = Pending::stage_plan(&p).expect("a job for a worker");
    assert!(job.is_stage_prewarm() && p.made.get().is_none());
    let _ = p.shaders[1].translated.set(None);
    assert_eq!(job.run_stage_prewarm_outcome(&HostStagePrecompileOps), Some(false), "a stage that does not translate");
    assert!(Pending::stage_plan(&p).is_none() && matches!(p.made.get(), Some(None)), "known from then on");

    let p = fault(["3100000000000003", "3100000000000004"]);
    let job = Pending::stage_plan(&p).expect("a job for a worker");
    p.shaders[1].note_refused(false, false, "a sampler in a table");
    assert_eq!(job.run_stage_prewarm_outcome(&HostStagePrecompileOps), Some(false), "nor is one made of a refused stage");
}

#[test]
fn the_quad_mask_variant_chooses_for_itself() {
    let (vs, ps) = (shader("vertex", "3200000000000001"), shader("pixel", "3200000000000002"));
    ps.records(0).note_refused(true, false, "helper lanes");
    let base = graphics([&vs, &ps]);
    let quad = Pending::quad_of(&base);
    assert_eq!((base.choice, quad.choice), (Choice::Records, Choice::LeftOut(Why::Refused("helper lanes"))));
    assert!(matches!(quad.made.get(), Some(None)) && quad.why_left_out() == Some(Why::Refused("helper lanes")), "settled as it is created");
    assert_eq!(base.why_left_out(), None);
}

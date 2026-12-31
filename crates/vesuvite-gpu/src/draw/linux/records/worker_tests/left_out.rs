//! A list whose draws are left out, as their pipelines have no records form: the workers count and name them, and draw the rest.

use super::*;
use crate::draw::linux::draw::micro_capture_tests::title_graphics_pipeline;
use crate::draw::linux::mixed_stage_tests::drop_counts;
use crate::draw::linux::DropReason;

fn left_out() -> u64 {
    vesuvite_core::faults::snapshot().iter().find(|row| row.name == "on_lists_while_off").map_or(0, |row| row.count)
}

/// The same program with another digest, which the compiler refuses for records.
fn refused(stage: &'static str, code: &[u8]) -> Vec<u8> {
    let mut refused = code.to_vec();
    refused[4] ^= 1;
    crate::pipeline::interface::tests::refuse(stage, &refused);
    refused
}

#[test]
fn a_worker_leaves_out_what_has_no_records_form_and_runs_the_rest() {
    if !alone(module_path!(), "a_worker_leaves_out_what_has_no_records_form_and_runs_the_rest") {
        return;
    }
    let codes = programs();
    let made: Vec<&[u8]> = codes.iter().map(Vec::as_slice).collect();
    let b = with_workers();
    let [compute, vertex, mesh, pixel] = &codes;
    let good = Pipe::compute(compute);
    let part = |kind: u64, code: &[u8]| [kind, code.as_ptr() as u64, code.len() as u64];
    let [no_compute, no_vertex, no_mesh] = [("compute", compute), ("vertex", vertex), ("mesh", mesh)].map(|(stage, code)| refused(stage, code));
    let dispatches = title_compute_pipeline(&no_compute);
    let draws = title_graphics_pipeline(&[part(1, &no_vertex), part(2, pixel)]);
    let meshes = title_graphics_pipeline(&[part(24, &no_mesh), part(2, pixel)]);
    for title in [dispatches, draws, meshes] {
        assert!(crate::pipeline::host_pipeline(title).is_none());
    }

    let list = TitleList::new(&b);
    list.calls(&[
        Call::Pipeline(dispatches), Call::Dispatch,
        Call::Topology(4), Call::Pipeline(draws), Call::Draw,
        Call::Pipeline(meshes), Call::DrawMesh,
        Call::Pipeline(good.title), Call::Dispatch,
    ]);
    list.close();
    let ran = by_workers(&b, 1);
    assert_eq!((ran[0].cmd, ran[0].pipeline), (list.cmd, Some(good.host.id)));
    list.is_through(&b, 1);
    workers::stop();
    assert_eq!(left_out(), 3, "each is counted");
    let mut want = [0; DropReason::ALL.len()];
    for why in [DropReason::DispatchPipelineMissing, DropReason::DrawPrepare, DropReason::MeshPrepare] {
        want[why as usize] = 1;
    }
    assert_eq!(drop_counts(), want);
    let told = within_looks(|| Some([N::Dispatches, N::ListDispatches, N::ListDraws].map(counted)).filter(|told| told.iter().sum::<u64>() >= 4));
    assert_eq!(told, Some([1, 1, 2]));
    let missing = ["overlay.left_out_run", "overlay.left_out_why"].map(vesuvite_core::i18n::text);
    assert_eq!(crate::pipeline::interface::notice(), Some(missing), "and the player is told");
}

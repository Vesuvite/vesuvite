//! Dispatches on records that a list of programs names, and places of the view heap a draw found null.

use super::*;

/// What a compute bind on records with no root parameter leaves in a recording: the reader refuses one with less.
fn bind() -> v1::RecordsBindSnapshot {
    let module = v1::StageModuleSnapshot {
        stage: ShaderStageKind::Compute as i32,
        module_sha256: vec![1; 32],
        push_plan_sha256: vesuvite_perf_format::content_hash(&[]).to_vec(),
        ..Default::default()
    };
    v1::RecordsBindSnapshot { revision: vesuvite_gpu_abi::interface::INTERFACE_REVISION, push: vec![0; 64], first_end: 4, pixel_start: 64, modules: vec![module], ..Default::default() }
}

fn on_records(kind: DispatchKind, args: Vec<u32>) -> v1::PipelineInputSample {
    v1::PipelineInputSample { records: Some(bind()), ..cs_sample(kind, args, Vec::new()) }
}

#[test]
fn a_listed_dispatch_is_admitted_as_a_draw_is_direct_or_by_the_card() {
    let direct = finalize_compute_mode(on_records(DispatchKind::Dispatch, vec![3, 2, 1]), vec![uav_out()], root_uav, ReplayMode::Diff);
    assert!(is_admitted(&direct), "{direct:?}");
    let by_the_card = |args: Vec<u32>| finalize_compute_mode(on_records(DispatchKind::DispatchIndirect, args), vec![uav_out(), indirect_args(&[[4, 2, 1]], 12)], root_uav, ReplayMode::Diff);
    let whole = by_the_card(vec![2, 12, 1, 0, 1]);
    assert!(is_admitted(&whole), "{whole:?}");
    assert_eq!(by_the_card(vec![2, 12, 2, 0, 1]), excluded(ExclusionReason::UnsupportedIndirectArgs), "groups for one call, and two were asked for");
    let words = v1::PipelineInputSample { records: Some(bind()), ..cs_sample(DispatchKind::Dispatch, vec![3, 2, 1], vec![7]) };
    assert_eq!(finalize_compute_mode(words, vec![uav_out()], root_uav, ReplayMode::Diff), excluded(ExclusionReason::UserDataProvenanceMismatch), "it holds words of the lists");
}

fn picks(r: &mut TranslatedStageRequirements) {
    root_uav(r);
    r.dynamic_heap_unsafe = true;
    r.proven_set0_slots.push((BIND_STORAGE_BUFFER, ProvenSlot::DynamicOrUnknown));
    view_data(r, RootType::ResourceHeap, 0, 0, 0);
}

fn heap_view(place: u32) -> Blobbed {
    let mut view = with_blob(buffer(ShaderStageKind::Compute, BindingSourceKind::ResourceHeap, 0, place, 0x30_0000, 64, false), 3);
    view.binding.buffer_stride = 4;
    view
}

#[test]
fn a_place_the_draw_found_null_is_no_lost_input() {
    let run = |touched: u32, null_heap_slots: Vec<u32>, views: Vec<Blobbed>| {
        let sample = v1::PipelineInputSample { null_heap_slots, touched_heap_slots: Some(touched), ..on_records(DispatchKind::Dispatch, vec![4, 1, 1]) };
        finalize_compute_mode(sample, std::iter::once(uav_out()).chain(views).collect(), picks, ReplayMode::Diff)
    };
    for (touched, nulls, views) in [(2, vec![77], vec![heap_view(12)]), (1, vec![77], vec![])] {
        let count = views.len();
        let said = run(touched, nulls, views);
        assert!(is_admitted(&said), "{count} views: {said:?}");
    }
    let left_out = || excluded(ExclusionReason::UnrecordedHeapRead);
    assert_eq!(run(2, vec![77], vec![]), left_out(), "a touched place nobody says anything of");
    assert_eq!(run(3, vec![77, 77], vec![heap_view(12)]), left_out(), "one place named twice is one");
    assert_eq!(run(1, vec![77], vec![heap_view(12)]), left_out(), "more places than were touched");
}

/// Behind the title's part of the replay's heap lie the replay's own slots: a null place there would show another view.
#[test]
fn a_null_place_lies_within_the_replays_heap() {
    let end = |sample: &v1::PipelineInputSample| sample_heap_layout(sample, ReplayMode::Diff).unwrap().title_limit;
    let mut sample = on_records(DispatchKind::Dispatch, vec![1, 1, 1]);
    assert!(!sample_has_resource_heap(&sample));
    sample.bindings.push(heap_view(12).binding);
    assert_eq!(end(&sample), 13);
    sample.null_heap_slots = vec![5, 77];
    assert_eq!(end(&sample), 78);
    let null = |source: BindingSourceKind, entry| v1::RecordsNull { stage: ShaderStageKind::Compute as i32, source: source as i32, root_slot: 0, entry };
    sample.records.as_mut().unwrap().nulls = vec![null(BindingSourceKind::TableSrv, 300), null(BindingSourceKind::ResourceHeap, 90)];
    assert_eq!(end(&sample), 91, "a place the title left empty counts, an entry of a table does not");
}

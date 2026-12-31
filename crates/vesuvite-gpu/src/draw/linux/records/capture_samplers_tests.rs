use vesuvite_gpu_abi::MAX_SAMPLER_SLOTS;
use vesuvite_gpu_abi::view_record::{TAG, pack_sampler};
use vesuvite_perf_format::v1::{BindingSourceKind, ShaderStageKind};

use super::*;
use crate::descriptor::{View, copy_simple, create_sampler, create_sampler_x, test_register, test_sampler_heap_at, view_with_key};
use crate::host::micro_capture::{BindCaptureContext, ObservedBindPlan};

const PLACES: u32 = MAX_SAMPLER_SLOTS + 2;

fn recorded(state: &State, explicit: bool) -> ObservedBindPlan {
    let mut plan = ObservedBindPlan::from_context(BindCaptureContext { pair: None, op_token: 1, session_id: 1, pipeline_id: 1, pipeline_name: "samplers".into() });
    state.record_sampler_heap_for_capture(ShaderStageKind::Pixel, explicit, &mut plan);
    plan
}

#[test]
fn a_recording_holds_every_sampler_the_records_name_and_says_which_it_lost() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_CAPTURE_SAMPLERS", "draw::linux::records::capture_parts::samplers_tests::a_recording_holds_every_sampler_the_records_name_and_says_which_it_lost", |_| ()) {
        return;
    }
    let null: This = std::ptr::null();
    let mut state = State::default();
    assert!(recorded(&state, false).unsupported.is_empty());
    assert_eq!(recorded(&state, true).unsupported[0].detail, "missing_sampler_heap");

    let records = Box::leak(vec![0u128; PLACES as usize].into_boxed_slice()).as_mut_ptr();
    let heap = Box::leak(test_sampler_heap_at(records as u64, PLACES));
    test_register(heap);
    state.set_heaps(&[std::ptr::from_ref(heap).cast()]);
    let plan = recorded(&state, true);
    assert!(plan.samplers.is_empty() && plan.unsupported.is_empty(), "a heap nothing is written in");

    let at = |place: u32| heap.handle(place).unwrap();
    let plain = [0x15, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 10.0f32.to_bits()];
    let mut console = [0; 27];
    (console[1], console[2], console[3], console[6], console[7], console[8], console[10]) = (1, 1, 2, 3, 3, 3, 12.0f32.to_bits());
    create_sampler(null, &plain, at(0));
    create_sampler_x(null, &console, at(3));
    copy_simple(null, 1, at(7), at(3), 1);
    create_sampler(null, &plain, at(MAX_SAMPLER_SLOTS - 1));
    create_sampler(null, &plain, at(MAX_SAMPLER_SLOTS));
    let store = |place: u32, record: [u32; 4]| unsafe { (at(place) as *mut [u32; 4]).write(record) };
    let key = view_with_key(at(0), true).0;
    store(9, pack_sampler(8, key));
    store(10, [10, u32::MAX, 1, TAG]);
    let elsewhere = Box::leak(Box::new([0u128; 3])).as_ptr().addr().next_multiple_of(32) as u64;
    assert!(crate::descriptor::test_write(elsewhere, View::Constant(0x2100_0000, 256)));
    store(11, pack_sampler(11, view_with_key(elsewhere, false).0));

    let plan = recorded(&state, true);
    let console = mc_console_sampler_words(&console);
    let found: Vec<_> = plan.samplers.iter().map(|s| (s.table_slot_offset, s.sampler_words.clone())).collect();
    assert_eq!(found, [(0, plain.to_vec()), (3, console.clone()), (7, console), (MAX_SAMPLER_SLOTS - 1, plain.to_vec())]);
    assert!(plan.samplers.iter().all(|s| (s.stage, s.source, s.root_slot) == (ShaderStageKind::Pixel, BindingSourceKind::SamplerHeap, 0)));
    let lost: Vec<_> = plan.unsupported.iter().map(|u| (u.table_slot_offset, u.detail.as_str())).collect();
    assert_eq!(
        lost,
        [
            (9, "sampler_record_names_another_place"),
            (10, "sampler_record_names_no_view"),
            (11, "sampler_heap_names_no_sampler"),
            (MAX_SAMPLER_SLOTS, "sampler_past_the_sets_end"),
        ]
    );
}

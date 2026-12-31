use vesuvite_gpu_abi::push_plan::{Side, What};
use vesuvite_perf_format::v1::BindingSourceKind::{TableSrv, TableUav};

use super::super::fixture::{Case, set, stage, stage_plan};
use super::super::hand_made::{compile, every_kind, pair, race};
use super::super::plan::under_records;
use super::*;

const TIME: Duration = Duration::from_secs(20);
const CS: StageRole = StageRole::Compute;

/// 32 lanes that read word `places[lane]` of a root view of 64 words.
fn wide(places: [u32; 32], groups: u32) -> ReplayPlan {
    let mut case = Case::compute();
    case.0.dispatch = ReplayDispatch::ComputeDirect { groups: [groups, 1, 1] };
    let header = case.buffer(0x1_2000_0000, places.iter().flat_map(|p| p.to_le_bytes()).collect());
    let data = case.buffer(0x1_2100_0000, vec![7; 256]);
    let out = case.buffer(0x1_2200_0000, vec![0; 128]);
    let header = case.bytes(header, 0, 128, 0, 4);
    case.at(CS, TableSrv, 1, 0, header);
    let out = case.bytes(out, 0, 128, 0, 4);
    case.at(CS, TableUav, 1, 1, out);
    case.root_view(CS, 2, data, 0, 0);
    let plan = stage_plan(Side::Compute, None, &[(1, 0, What::Slot), (1, 1, What::Slot)]);
    under_records(&case.0, &set(vec![stage(CS, plan, compile("wide.comp"))])).unwrap()
}

#[test]
fn a_read_whose_offset_the_captured_bytes_say_is_followed_in_every_lane() {
    assert_eq!(reach(&wide([63; 32], 9), TIME), Ok(Reach::Inside { invocations: 9 * 32 }));
    let mut one = [0; 32];
    one[31] = 63 + (OPEN_END_BYTES / 4) as u32;
    assert_eq!(reach(&wide(one, 1), TIME), Ok(Reach::Inside { invocations: 32 }), "the last word of the zeros behind it");
    for far in [64 + (OPEN_END_BYTES / 4) as u32, 0x1000_0000] {
        one[31] = far;
        let Ok(Reach::Wild(why)) = reach(&wide(one, 1), TIME) else { panic!("word {far} is not in memory") };
        assert!(why.contains("invocation 31"), "{why}");
    }
}

#[test]
fn a_case_that_is_not_followed_to_its_end_is_open() {
    let Ok(Reach::Open(why)) = reach(&wide([0; 32], 1 << 20), Duration::ZERO) else { panic!("no time was given") };
    assert!(why.contains("0 of 33554432"), "{why}");
}

#[test]
fn a_read_at_the_entry_counts_whatever_the_call_does() {
    // The pixel stage of the pair: nobody lists its pixels, and its constants are read by the address in push data.
    let plan = pair().records();
    assert!(matches!(reach(&plan, TIME), Ok(Reach::Open(_))));
    let pixel = plan.stages.iter().find(|s| s.role == StageRole::Pixel).unwrap();
    let push = plan_of(plan.records.as_ref().unwrap(), StageRole::Pixel).unwrap();
    let at = push.place(1, 1, vesuvite_gpu_abi::push_plan::Kind::Constant).unwrap();
    let mut memory = Memory::of(&plan, false).unwrap();
    let whole = literal_places(&pixel.spirv_words, push, &memory).unwrap();
    let constants = u64::from(memory.push[usize::from(at)]) | u64::from(memory.push[usize::from(at) + 1]) << 32;
    assert!(whole.iter().any(|(_, places)| *places == [constants]), "{whole:x?}");
    let until = Instant::now() + TIME;
    assert!(!matches!(stage_reach(&plan, pixel, &memory, until), Ok(Reach::Wild(_))));
    // Memory that went away behind an address the shader still has.
    memory.push[usize::from(at) + 1] = 0x1f;
    let Ok(Reach::Wild(why)) = stage_reach(&plan, pixel, &memory, until) else { panic!("an address with nothing behind it") };
    assert!(why.contains("whatever the call does"), "{why}");
}

#[test]
fn a_persistent_record_that_names_nothing_is_wild_in_every_stage() {
    let plan = every_kind().records();
    let mut memory = Memory::of(&plan, false).unwrap();
    let push = plan_of(plan.records.as_ref().unwrap(), CS).unwrap();
    let table = u64::from(memory.push[usize::from(push.root(0).unwrap().at)]);
    // Entry 5 holds constants; its record now names an address far from all memory.
    let block = memory.blocks.get_mut(&table).unwrap();
    block[5 * VIEW_BYTES as usize + 4..][..4].copy_from_slice(&0x1fu32.to_le_bytes());
    let answer = stage_reach(&plan, &plan.stages[0], &memory, Instant::now() + TIME);
    assert!(matches!(answer, Ok(Reach::Wild(_))), "{answer:?}");
}

#[test]
fn a_case_with_many_large_buffers_has_room_for_all_of_them() {
    let mut plan = wide([63; 32], 1);
    for i in 0..60u64 {
        let mut more = plan.buffers[1].clone();
        more.title_gpu_va = 0x2_0000_0000 + (i << 28);
        plan.buffers.push(more);
    }
    assert_eq!(reach(&plan, TIME), Ok(Reach::Inside { invocations: 32 }));
    let memory = Memory::of(&plan, false).unwrap();
    assert!(memory.buffers.iter().all(|&(at, len)| at + len < vesuvite_gpu_abi::view_record::ADDRESS_END));
}

#[test]
fn an_offset_out_of_an_image_is_open_however_the_guess_ends() {
    let mut case = Case::compute();
    let image = case.image(1, 1, &[[1.0; 4]]);
    case.at(CS, TableSrv, 1, 0, image);
    let data = case.buffer(0x1_2100_0000, vec![7; 256]);
    let out = case.bytes(data, 0, 16, 0, 4);
    case.at(CS, TableUav, 1, 1, out);
    case.root_view(CS, 2, data, 0, 0);
    let plan = stage_plan(Side::Compute, None, &[(1, 0, What::Slot), (1, 1, What::Slot)]);
    let plan = under_records(&case.0, &set(vec![stage(CS, plan, compile("by_image.comp"))])).unwrap();
    let Ok(Reach::Open(why)) = reach(&plan, TIME) else { panic!("an image is not known here") };
    assert!(why.contains("an image"), "{why}");
}

#[test]
fn a_stage_without_computed_reads_needs_no_run_and_one_that_cannot_run_here_is_open() {
    assert_eq!(reach(&race().records(), TIME), Ok(Reach::Inside { invocations: 0 }));
    assert!(matches!(reach(&pair().records(), TIME), Ok(Reach::Open(_))), "this pixel stage makes its addresses in a way of its own, and nobody lists its pixels");
    let Ok(Reach::Open(why)) = reach(&every_kind().records(), TIME) else { panic!("its picks are clamped in another way than the compiler's, so they are followed") };
    assert!(why.contains("all 1 invocations end inside") && why.contains("may have written"), "{why}");
}

#[test]
fn a_view_read_twelve_bytes_too_early_shows_in_what_the_lane_does() {
    assert_eq!(use_starts(&every_kind().records(), 64, TIME), Ok((1, 1)));
    assert_eq!(use_starts(&wide([3; 32], 1), 64, TIME), Ok((0, 32)), "none of its views begins off 16");
}

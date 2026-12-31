use std::collections::BTreeSet;

use vesuvite_gpu_abi::view_record::LOOP_REPORT_SLOT;
use vesuvite_perf_format::v1::BindingSourceKind::{ResourceHeap, TableCbv, TableSrv, TableUav};

use vesuvite_gpu_abi::interface::VIEW_HEAP_PLACES;
use vesuvite_gpu_abi::push_plan::{RootWord, What};

use super::super::fixture::{Case, reads, set, stage, stage_plan};
use super::super::super::types::{StageCombo, ViewAddressPatch};
use super::*;

const CS: StageRole = StageRole::Compute;
/// The first plan word behind the roots of [`stage_plan`].
const PLAN: u8 = 10;

fn compute(case: &Case, persistent: Option<u8>, wanted: &[(u8, u16, What)]) -> No<ReplayPlan> {
    under_records(&case.0, &set(vec![stage(CS, stage_plan(Side::Compute, persistent, wanted), reads(&[]))]))
}

fn form(plan: &ReplayPlan) -> &RecordsForm {
    plan.records.as_ref().expect("a records form")
}

fn buffer_at(idx: usize, at: u64) -> Place {
    Place::Buffer { idx, at }
}

/// One view of each sort in table 1: raw bytes 12 into their descriptor, constants, an image, nothing.
fn all_sorts() -> Case {
    let mut case = Case::compute();
    let bytes = case.buffer(0x1_2000_0000, (0..=255).collect());
    let raw = case.bytes(bytes, 64, 12 + 60, 12, 20);
    case.at(CS, TableSrv, 1, 0, raw);
    let constants = case.bytes(bytes, 128, 40, 0, 0);
    case.at(CS, TableCbv, 1, 1, constants);
    let image = case.image(1, 1, &[[1.0; 4]]);
    case.at(CS, TableSrv, 1, 2, image);
    case.null(CS, 1, 3);
    case
}

const TITLE: u64 = 0x1_2000_0000;

#[test]
fn each_kind_says_of_each_view_what_the_interface_says() {
    let case = all_sorts();
    let kinds = [What::Slot, What::Constant { end: 16 }, What::Records, What::TitleAddress, What::CardAddress];
    let wanted: Vec<_> = (0..4).flat_map(|entry| kinds.map(|what| (1, entry, what))).collect();
    let plan = compute(&case, None, &wanted).unwrap();
    let push = &form(&plan).push;
    // Entry by entry: slot, constant (2 words), records, title address (2), card address (2).
    let words = |entry: u8| -> [Word; 8] { std::array::from_fn(|i| push[&(PLAN + 8 * entry + i as u8)]) };
    let address = |place| [Word::Low(place), Word::High(place)];
    let plain = |v: u64| [Word::Plain(v as u32), Word::Plain((v >> 32) as u32)];

    let [slot, c0, c1, records, t0, t1, a0, a1] = words(0);
    let raw = View::Memory { place: buffer_at(0, 76), title: TITLE + 76, bytes: 60, stride: 20, slot: FIRST };
    assert_eq!(slot, Word::Slot(raw));
    assert_eq!([c0, c1], address(buffer_at(0, 76)), "the view's first byte, not its descriptor's");
    assert_eq!((records, [t0, t1], [a0, a1]), (Word::Plain(3), plain(TITLE + 76), address(buffer_at(0, 76))));

    let [_, c0, c1, records, t0, t1, ..] = words(1);
    assert_eq!([c0, c1], address(buffer_at(0, 128)));
    assert_eq!((records, [t0, t1]), (Word::Plain(3), plain(TITLE + 128)), "40 bytes of constants are 48, 3 rows");

    for (entry, view) in [(2, View::Image { slot: FIRST + 4 }), (3, View::Null)] {
        let [slot, c0, c1, records, t0, t1, a0, a1] = words(entry);
        assert_eq!((slot, records), (Word::Slot(view), Word::Plain(0)));
        assert_eq!([c0, c1], address(Place::Zeros));
        assert_eq!([t0, t1, a0, a1], [Word::Plain(0); 4]);
    }
}

#[test]
fn a_view_gets_an_even_slot_a_descriptor_on_sixteen_bytes_and_the_fixed_places_stay_free() {
    let plan = compute(&all_sorts(), None, &[(1, 0, What::Slot)]).unwrap();
    let raw = plan.set0_slots.iter().find(|b| b.slot == FIRST).unwrap();
    assert_eq!((raw.storage_buf_offset, raw.storage_buf_len), (64, 72), "12 bytes before the view, and its 60");
    assert!(plan.set0_slots.iter().all(|b| b.slot >= FIRST_VIEW_SLOT && b.slot % 2 == 0), "none of these has a twin");
    assert_eq!(plan.heap_layout.loop_report_slot(), LOOP_REPORT_SLOT);
    super::super::super::executor::validate_set0_slots_for_layout(&plan.set0_slots, plan.heap_layout).unwrap();
}

#[test]
fn a_descriptor_starts_on_sixteen_bytes_where_the_capture_began_off_them() {
    let mut case = Case::compute();
    let idx = case.buffer(TITLE, vec![0; 256]);
    let odd = case.bytes(idx, 40, 24, 5, 1);
    case.at(CS, TableSrv, 1, 0, odd);
    let plan = compute(&case, None, &[(1, 0, What::Slot)]).unwrap();
    assert_eq!((plan.set0_slots[0].storage_buf_offset, plan.set0_slots[0].storage_buf_len), (32, 13 + 19));
}

#[test]
fn short_constants_are_followed_by_zeros_in_a_copy() {
    let case = all_sorts();
    let plan = compute(&case, None, &[(1, 1, What::Constant { end: 100 })]).unwrap();
    let copy = plan.buffers.last().unwrap();
    let (real, zeros) = copy.bytes.split_at(48);
    assert_eq!(real, (128..176).collect::<Vec<u8>>());
    assert_eq!(zeros, [0; 64], "to the end of the 16 bytes that hold byte 99");
    let place = buffer_at(plan.buffers.len() - 1, 0);
    assert_eq!((form(&plan).push[&PLAN], form(&plan).push[&(PLAN + 1)]), (Word::Low(place), Word::High(place)));
    assert_eq!(form(&plan).padded, 1);

    let mut written = case;
    written.0.buffers[0].writable = true;
    let refused = compute(&written, None, &[(1, 1, What::Constant { end: 100 })]).unwrap_err();
    assert_eq!(refused, NoForm::ShortOfWritten { slot: 1, entry: 1 });
    compute(&written, None, &[(1, 1, What::Constant { end: 48 })]).unwrap();
}

#[test]
fn a_check_puts_the_padded_view_into_the_table_and_the_largest_end_wins() {
    let mut case = Case::new(StageCombo::VertexPixel, ReplayDispatch::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
    let idx = case.buffer(TITLE, vec![7; 64]);
    let short = case.bytes(idx, 0, 32, 0, 0);
    let (vs, ps) = (StageRole::Vertex, StageRole::Pixel);
    case.at(vs, TableCbv, 0, 2, short);
    let both = |a: u32, b: u32| {
        let of = |role, side, end| stage(role, stage_plan(side, Some(0), &[(0, 2, What::Check { end })]), reads(&[]));
        under_records(&case.0, &set(vec![of(vs, Side::First, a), of(ps, Side::Pixel, b)])).unwrap()
    };
    for plan in [both(48, 80), both(80, 48)] {
        let table = &form(&plan).tables[&0];
        assert_eq!(table.len(), 3);
        let View::Memory { place: Place::Buffer { idx, at: 0 }, bytes: 80, title: TITLE, .. } = table[2] else { panic!("{:?}", table[2]) };
        assert_eq!((&plan.buffers[idx].bytes[..32], &plan.buffers[idx].bytes[32..]), (&[7; 32][..], &[0; 48][..]));
        assert_eq!(table[..2], [View::Null; 2]);
    }
    let View::Memory { place, .. } = form(&both(16, 32)).tables[&0][2] else { panic!("no memory") };
    assert_eq!(place, buffer_at(idx, 0), "long enough for both");
}

#[test]
fn an_entry_the_capture_lacks_is_an_error_and_the_other_stage_may_have_it() {
    let refused = compute(&all_sorts(), None, &[(1, 9, What::Slot)]).unwrap_err();
    assert_eq!(refused, NoForm::NotCaptured { side: Side::Compute, slot: 1, entry: 9 });

    let mut case = Case::new(StageCombo::VertexPixel, ReplayDispatch::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
    let idx = case.buffer(TITLE, vec![0; 64]);
    let shown = case.bytes(idx, 0, 64, 0, 4);
    case.at(StageRole::Vertex, TableSrv, 1, 4, shown);
    let of = |role, side| stage(role, stage_plan(side, None, &[(1, 4, What::Slot)]), reads(&[]));
    let plan = under_records(&case.0, &set(vec![of(StageRole::Vertex, Side::First), of(StageRole::Pixel, Side::Pixel)])).unwrap();
    assert_eq!(form(&plan).push[&PLAN], form(&plan).push[&63]);
    assert_eq!((form(&plan).first.clone(), form(&plan).pixel.clone()), (0..PLAN + 1, 63..64));
}

#[test]
fn two_views_at_one_entry_pass_in_push_data_and_not_in_one_table() {
    let (vs, ps) = (StageRole::Vertex, StageRole::Pixel);
    let mut case = Case::new(StageCombo::VertexPixel, ReplayDispatch::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
    let idx = case.buffer(TITLE, vec![0; 64]);
    let (a, same, other) = (case.bytes(idx, 0, 64, 0, 4), case.bytes(idx, 0, 64, 0, 4), case.bytes(idx, 16, 48, 0, 4));
    case.at(vs, TableSrv, 0, 1, a);
    case.at(ps, TableSrv, 0, 1, same);
    case.at(vs, TableSrv, 1, 1, a);
    case.at(ps, TableSrv, 1, 1, other);
    let run = |persistent: Option<u8>, wanted: &[(u8, u16, What)]| {
        let of = |role, side| stage(role, stage_plan(side, persistent, wanted), reads(&[]));
        under_records(&case.0, &set(vec![of(vs, Side::First), of(ps, Side::Pixel)]))
    };
    let plan = run(Some(0), &[(1, 1, What::Slot)]).unwrap();
    assert_ne!(form(&plan).push[&PLAN], form(&plan).push[&63], "each stage is pushed its own");
    assert!(matches!(form(&plan).tables[&0][1], View::Memory { bytes: 64, .. }), "the same view in two slots is one view");
    assert_eq!(run(Some(1), &[]).unwrap_err(), NoForm::TwoViews { slot: 1, entry: 1 });
}

#[test]
fn roots_hold_the_captured_view_and_constants_and_what_nobody_captured_may_not_be_read() {
    let mut case = all_sorts();
    case.root_view(CS, 2, 0, 32, 4);
    case.user_data(CS, &[(3, RootType::Constants, 1, 77)]);
    let plan = stage_plan(Side::Compute, None, &[(1, 0, What::Slot)]);
    let run = |words: &[u32]| under_records(&case.0, &set(vec![stage(CS, plan.clone(), reads(words))]));
    let made = run(&[0, 1, 3, 4, 5, 6, 7, 9, 10]).unwrap();
    let push = &form(&made).push;
    assert_eq!((push[&4], push[&5]), (Word::Table(0), Word::Table(1)));
    assert_eq!((push[&6], push[&7]), (Word::Low(buffer_at(0, 36)), Word::High(buffer_at(0, 36))));
    assert_eq!(push[&9], Word::Plain(77));
    assert_eq!(form(&made).open_ended, BTreeSet::from([0]));
    for unknown in [2, 8, 11, 63, 64] {
        let refused = run(&[unknown]).unwrap_err();
        assert!(matches!(refused, NoForm::UnknownWord { word, .. } if word == unknown), "{refused:?}");
    }
}

#[test]
fn a_stage_may_not_read_its_partners_words() {
    let (vs, ps) = (StageRole::Vertex, StageRole::Pixel);
    let mut case = Case::new(StageCombo::VertexPixel, ReplayDispatch::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
    case.null(vs, 1, 0);
    let of = |role, side, words: &[u32]| stage(role, stage_plan(side, None, &[(1, 0, What::Slot)]), reads(words));
    let run = |v: &[u32], p: &[u32]| under_records(&case.0, &set(vec![of(vs, Side::First, v), of(ps, Side::Pixel, p)]));
    run(&[10], &[63]).unwrap();
    assert!(matches!(run(&[63], &[63]), Err(NoForm::UnknownWord { word: 63, .. })));
    assert!(matches!(run(&[10], &[10]), Err(NoForm::UnknownWord { word: 10, .. })));
}

#[test]
fn a_view_whose_title_address_is_unknown_is_not_guessed() {
    let mut case = all_sorts();
    case.0.buffers[0].title_gpu_va = 0;
    assert_eq!(compute(&case, None, &[(1, 0, What::TitleAddress)]).unwrap_err(), NoForm::NoTitleAddress { slot: 1, entry: 0 });
    compute(&case, None, &[(1, 0, What::Slot), (1, 3, What::TitleAddress)]).unwrap();
}

#[test]
fn picks_lie_at_their_captured_places() {
    let mut case = Case::compute();
    let idx = case.buffer(TITLE, vec![0; 64]);
    let shown = case.bytes(idx, 0, 64, 0, 4);
    case.at(CS, ResourceHeap, 0, 170_212, shown);
    let plan = compute(&case, None, &[]).unwrap();
    assert!(matches!(form(&plan).picks[&170_212], View::Memory { bytes: 64, slot: FIRST, .. }));
    case.at(CS, ResourceHeap, 0, VIEW_HEAP_PLACES, shown);
    assert_eq!(compute(&case, None, &[]).unwrap_err(), NoForm::OutsideHeap(VIEW_HEAP_PLACES));
}

#[test]
fn a_typed_buffer_has_an_unsigned_twin_one_slot_on() {
    use vk::Format as F;
    for (format, twin) in [
        (F::R16G16B16A16_SFLOAT, F::R16G16B16A16_UINT),
        (F::R16G16B16A16_SINT, F::R16G16B16A16_UINT),
        (F::R16G16_SFLOAT, F::R16G16_UINT),
        (F::R16_SINT, F::R16_UINT),
        (F::R16_UINT, F::R16_UINT),
        (F::R32_SFLOAT, F::R32_SFLOAT),
    ] {
        let mut case = Case::compute();
        let idx = case.buffer(TITLE, vec![0; 64]);
        let typed = case.typed(idx, format, 2);
        case.at(CS, TableSrv, 1, 0, typed);
        let plan = compute(&case, None, &[(1, 0, What::Slot)]).unwrap();
        let shown: Vec<_> = plan.set0_slots.iter().map(|b| (b.slot, F::from_raw(b.uniform_texel_view.unwrap().vk_format_raw))).collect();
        assert_eq!(shown, [(FIRST, format), (FIRST + 1, twin)]);
        assert!(plan.set0_slots[1].storage_buf_idx.is_none());
        super::super::super::executor::validate_set0_slots_for_layout(&plan.set0_slots, plan.heap_layout).unwrap();
    }
}

#[test]
fn a_split_dispatch_is_whole_again() {
    let part = |x| SplitPartPlan { groups: [x, 3, 1], payload: super::super::super::types::SplitPartPayload::PushConstants([0; 128]) };
    let mut case = all_sorts();
    case.0.dispatch = ReplayDispatch::ComputeSplit { parts: vec![part(65_535), part(10)] };
    let direct = compute(&case, None, &[]).unwrap();
    assert_eq!(direct.dispatch, ReplayDispatch::ComputeDirect { groups: [65_545, 3, 1] });

    case.0.dispatch = ReplayDispatch::ComputeIndirectSplit { precomputed_args_buf_idx: 0, parts: vec![part(65_535), part(0)] };
    let indirect = compute(&case, None, &[]).unwrap();
    let ReplayDispatch::ComputeIndirectDirect { args_buf_idx, stride: 12, count: 1 } = indirect.dispatch else { panic!("{:?}", indirect.dispatch) };
    assert_eq!(indirect.buffers[args_buf_idx].bytes, [65_535u32, 3, 1].map(u32::to_le_bytes).concat());

    let odd = SplitPartPlan { groups: [1, 4, 1], ..part(1) };
    case.0.dispatch = ReplayDispatch::ComputeSplit { parts: vec![part(1), odd] };
    assert!(compute(&case, None, &[]).is_err());
}

#[test]
fn stages_that_are_not_the_cases_or_do_not_join_make_no_form() {
    let case = all_sorts();
    let plan = stage_plan(Side::Compute, None, &[]);
    let with = |stages| under_records(&case.0, &set(stages)).unwrap_err();
    let other = RecordsStage { shader_hash: 5, ..stage(CS, plan.clone(), reads(&[])) };
    assert!(matches!(with(vec![other]), NoForm::Stages(_)));
    assert!(matches!(with(vec![]), NoForm::Stages(_)));
    assert!(matches!(with(vec![stage(CS, stage_plan(Side::First, None, &[]), reads(&[]))]), NoForm::Stages(_)));
    let broken = StagePlan { roots: vec![RootWord { at: 9, ..plan.roots[0] }], ..plan };
    assert!(matches!(with(vec![stage(CS, broken, reads(&[]))]), NoForm::Join(_)));
}

#[test]
fn the_lists_get_the_title_address_the_live_host_gives_them() {
    let mut case = all_sorts();
    let address = |dword| RootType::Other(USER_VIEW_ADDRESS + dword);
    case.user_data(CS, &[(1, address(0), 0, 0), (1, address(1), 0, 0), (1, address(0), 24, 9)]);
    let of = |persistent| set(vec![stage(CS, stage_plan(Side::Compute, persistent, &[]), reads(&[]))]);
    let lists = lists_as_live(&case.0, &of(None)).unwrap();
    let words: Vec<u32> = (0..3).map(|i| user_word(&lists, CS, i).unwrap()).collect();
    assert_eq!(words, [(TITLE + 76) as u32, (TITLE >> 32) as u32, 0], "entry 3 is null");

    // In the persistent table the record holds the address the replay gave the view: the lists get it by the replay's patches.
    assert!(lists_as_live(&case.0, &of(Some(1))).unwrap_err().to_string().contains("no patch"));
    let patch = |dword_index, hi| ViewAddressPatch { role: CS, dword_index, buf_idx: 0, byte_offset: 76, hi };
    case.0.view_address_patches = vec![patch(0, false), patch(1, true)];
    assert_eq!(lists_as_live(&case.0, &of(Some(1))).unwrap().view_address_patches, case.0.view_address_patches);
    assert!(lists_as_live(&case.0, &of(None)).unwrap().view_address_patches.is_empty(), "outside it the title's address stands");
}

#[test]
fn the_lists_get_the_twin_where_a_stage_moves_halves() {
    let mut case = Case::compute();
    let idx = case.buffer(TITLE, vec![0; 64]);
    let half = case.typed(idx, vk::Format::R16_SFLOAT, 2);
    case.at(CS, TableSrv, 1, 2, half);
    let whole = case.typed(idx, vk::Format::R16_UINT, 2);
    case.at(CS, TableUav, 1, 3, whole);
    case.0.table_words = vec![TABLE_HEADER_TAG, TABLE_HEADER_TAG | 4, 1, 1, half, whole];
    case.user_data(CS, &[(1, RootType::Table, 0, 2 << 5)]);
    case.0.stages[0].requirements.half_views = BTreeSet::from([(1, 16), (1, 24)]);
    let records = set(vec![stage(CS, stage_plan(Side::Compute, None, &[]), reads(&[]))]);
    let lists = lists_as_live(&case.0, &records).unwrap();
    let twin = lists.table_words[4];
    assert_ne!(twin, half);
    let shown = lists.set0_slots.iter().find(|b| b.slot == twin).unwrap().uniform_texel_view.unwrap();
    assert_eq!(shown.vk_format_raw, vk::Format::R16_UINT.as_raw());
    assert_eq!(lists.strides[twin as usize], 2);
    assert_eq!(lists.table_words[5], whole, "an unsigned view serves as it is");
}

/// The lists' module and the records' are two modules of one program: a loop, or its report, may stand in one alone.
#[test]
fn the_loops_are_those_of_the_module_that_runs() {
    use super::super::super::types::Loops;
    let made = super::super::hand_made::every_kind();
    let of = |lists: Loops, records: Loops| {
        let (mut plan, mut set) = (made.lists.clone(), made.set.clone());
        plan.stages[0].set_loops(lists);
        set.stages[0].loops = records;
        under_records(&plan, &set).unwrap()
    };
    let (none, blind, watched) = (Loops::default(), Loops { any: true, reported: false }, Loops { any: true, reported: true });
    assert!(!of(none, blind).loops_watched() && !of(watched, blind).loops_watched());
    assert!(of(blind, none).loops_watched() && of(blind, watched).loops_watched());

    let words = |code: u32| vec![0x0723_0203, 0x0001_0600, 0, 9, 0, 4 << 16 | code, 1, 2, 0];
    assert_eq!((Loops::of_words(&words(246)), Loops::of_words(&words(80))), (Ok(blind), Ok(none)));
    assert!(Loops::of_words(&words(246)[..8]).is_err() && Loops::of_words(&[1]).is_err());
}

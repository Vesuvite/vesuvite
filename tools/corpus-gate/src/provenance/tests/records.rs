//! Slots by the push plan, and from records in memory.
use super::*;
use vesuvite_gpu_abi::push_plan::{RootKind, Side, StagePlan, Wanted, What, place_roots};
use vesuvite_gpu_abi::view_record::{NULL_SLOT, SLOT_MASK};

/// Where a use's record word comes from, and whether the use takes the view's twin.
#[derive(Clone, Copy)]
enum From {
    /// The plan's word of entry 1 or 2 of table 2.
    Pushed(u32),
    /// Entry `.0` of the persistent table, by its byte `.1`.
    Memory(u32, u32),
    /// The slot word of entry `.0`, by member `.1` of a record as a struct.
    Member(u32, u32),
    /// Entry 1 of the persistent table, past a word of push data that holds no table.
    NoTable,
    /// The same, past a table's root and a word no plan knows.
    Computed,
    Literal(u32),
    /// Entry 1 or nothing.
    PushedOrNull,
    /// Entry 1, handed on by a lane of the quad.
    Broadcast,
}

const ROOT: u32 = 4;
const PERSISTENT: u32 = 5;

fn plan() -> StagePlan {
    let roots = place_roots([(2, RootKind::Table), (3, RootKind::Table)]).expect("roots");
    let wanted = [1, 2].map(|entry| Wanted { slot: 2, entry, what: What::Slot });
    StagePlan::seal(Side::Compute, roots, wanted.to_vec(), Some(3), 0).expect("plan")
}

/// A float fetch of `first` and an integer read of `second`.
fn module(first: (From, bool), second: (From, bool)) -> Vec<u32> {
    let mut ep = vec![exec_model::GL_COMPUTE, 10];
    ep.extend(encode_str("main"));
    let mut insts = vec![
        inst(op::CAPABILITY, &[cap::SHADER]),
        inst(op::MEMORY_MODEL, &[0, 1]),
        inst(op::ENTRY_POINT, &ep),
        inst(op::DECORATE, &[30, dec::DESCRIPTOR_SET, SET_BINDLESS]),
        inst(op::DECORATE, &[30, dec::BINDING, BIND_UNIFORM_TEXEL]),
        inst(op::DECORATE, &[31, dec::DESCRIPTOR_SET, SET_BINDLESS]),
        inst(op::DECORATE, &[31, dec::BINDING, BIND_STORAGE_TEXEL]),
        inst(op::DECORATE, &[18, dec::BLOCK]),
        inst(op::MEMBER_DECORATE, &[18, 0, dec::OFFSET, 0]),
        inst(op::DECORATE, &[17, dec::ARRAY_STRIDE, 4]),
        inst(op::DECORATE, &[11, dec::BLOCK]),
        inst(op::MEMBER_DECORATE, &[11, 0, dec::OFFSET, 0]),
        inst(op::DECORATE, &[14, dec::BLOCK]),
        inst(op::TYPE_VOID, &[2]),
        inst(op::TYPE_FUNCTION, &[3, 2]),
        inst(op::TYPE_FLOAT, &[4, 32]),
        inst(op::TYPE_INT, &[5, 32, 0]),
        inst(op::TYPE_INT, &[6, 64, 0]),
        inst(op::TYPE_BOOL, &[9]),
        inst(op::TYPE_VECTOR, &[7, 4, 4]),
        inst(op::TYPE_VECTOR, &[8, 5, 4]),
        inst(op::TYPE_STRUCT, &[11, 5]),
        inst(op::TYPE_POINTER, &[12, storage::PHYSICAL_STORAGE_BUFFER, 11]),
        inst(op::TYPE_STRUCT, &[14, 5, 5, 5, 5, 5, 5, 5, 5]),
        inst(op::TYPE_POINTER, &[28, storage::PHYSICAL_STORAGE_BUFFER, 14]),
        inst(op::TYPE_POINTER, &[13, storage::PHYSICAL_STORAGE_BUFFER, 5]),
        inst(op::CONSTANT, &[5, 16, 64]),
        inst(op::TYPE_ARRAY, &[17, 5, 16]),
        inst(op::TYPE_STRUCT, &[18, 17]),
        inst(op::TYPE_POINTER, &[19, storage::PUSH_CONSTANT, 18]),
        inst(op::TYPE_POINTER, &[15, storage::PUSH_CONSTANT, 5]),
        inst(op::TYPE_IMAGE, &[20, 4, dim::BUFFER, 0, 0, 0, 1, img_fmt::UNKNOWN]),
        inst(op::TYPE_RUNTIME_ARRAY, &[21, 20]),
        inst(op::TYPE_POINTER, &[22, storage::UNIFORM_CONSTANT, 21]),
        inst(op::TYPE_POINTER, &[23, storage::UNIFORM_CONSTANT, 20]),
        inst(op::TYPE_IMAGE, &[24, 5, dim::BUFFER, 0, 0, 0, 2, img_fmt::UNKNOWN]),
        inst(op::TYPE_RUNTIME_ARRAY, &[25, 24]),
        inst(op::TYPE_POINTER, &[26, storage::UNIFORM_CONSTANT, 25]),
        inst(op::TYPE_POINTER, &[27, storage::UNIFORM_CONSTANT, 24]),
        inst(op::VARIABLE, &[19, 29, storage::PUSH_CONSTANT]),
        inst(op::VARIABLE, &[22, 30, storage::UNIFORM_CONSTANT]),
        inst(op::VARIABLE, &[26, 31, storage::UNIFORM_CONSTANT]),
        inst(op::CONSTANT, &[5, 40, 0]),
        inst(op::CONSTANT, &[5, 41, 1]),
        inst(op::CONSTANT, &[5, 42, SLOT_MASK]),
        inst(op::CONSTANT, &[5, 43, 3]),
        inst(op::CONSTANT_TRUE, &[9, 44]),
    ];
    let at = insts.iter().position(|i| i[0] & 0xFFFF == u32::from(op::TYPE_VOID)).expect("the types");
    // Members stand in reverse: a member's number is not its place.
    insts.splice(at..at, (0..8).map(|member| inst(op::MEMBER_DECORATE, &[14, member, dec::OFFSET, 4 * (7 - member)])));
    let mut body = vec![inst(op::FUNCTION, &[2, 10, 0, 3]), inst(op::LABEL, &[45])];
    let slots = [(50, first), (80, second)].map(|(base, (from, twin))| {
        let mut push = |id: u32, at: u32| {
            insts.push(inst(op::CONSTANT, &[5, id + 1, at]));
            body.extend([inst(op::ACCESS_CHAIN, &[15, id + 2, 29, 40, id + 1]), inst(op::LOAD, &[5, id, id + 2])]);
            id
        };
        let place = |entry: u16| plan().place(2, entry, vesuvite_gpu_abi::push_plan::Kind::Slot).expect("a word").into();
        let word = match from {
            From::Pushed(entry) => push(base, place(entry as u16)),
            From::Literal(slot) => {
                insts.push(inst(op::CONSTANT, &[5, base, slot]));
                base
            }
            From::PushedOrNull => {
                let word = push(base, place(1));
                insts.push(inst(op::CONSTANT, &[5, base + 3, NULL_SLOT]));
                body.push(inst(op::SELECT, &[5, base + 4, 44, word, base + 3]));
                base + 4
            }
            From::Broadcast => {
                let word = push(base, place(1));
                body.push(inst(op::GROUP_NON_UNIFORM_QUAD_BROADCAST, &[5, base + 4, 43, word, 40]));
                base + 4
            }
            From::Memory(..) | From::Member(..) | From::NoTable | From::Computed => {
                let (entry, byte, member) = match from {
                    From::Memory(entry, byte) => (entry, byte, None),
                    From::Member(entry, member) => (entry, 0, Some(member)),
                    _ => (1, 16, None),
                };
                let root = push(base, if matches!(from, From::NoTable) { 0 } else { PERSISTENT });
                let index = matches!(from, From::Computed).then(|| push(base + 10, 1));
                insts.push(inst(op::CONSTANT, &[6, base + 3, 32 * entry + byte, 0]));
                body.push(inst(op::U_CONVERT, &[6, base + 4, root]));
                insts.push(inst(op::CONSTANT, &[5, base + 9, member.unwrap_or(0)]));
                let mut table = base + 4;
                if let Some(index) = index {
                    body.extend([inst(op::U_CONVERT, &[6, base + 13, index]), inst(op::I_ADD, &[6, base + 14, table, base + 13])]);
                    table = base + 14;
                }
                body.extend([
                    inst(op::I_ADD, &[6, base + 5, table, base + 3]),
                    inst(op::CONVERT_U_TO_PTR, &[if member.is_some() { 28 } else { 12 }, base + 6, base + 5]),
                    inst(op::ACCESS_CHAIN, &[13, base + 7, base + 6, if member.is_some() { base + 9 } else { 40 }]),
                    inst(op::LOAD, &[5, base + 8, base + 7, mem_op::ALIGNED, 4]),
                ]);
                base + 8
            }
        };
        body.push(inst(op::BITWISE_AND, &[5, base + 20, word, 42]));
        if twin {
            body.push(inst(op::I_ADD, &[5, base + 21, base + 20, 41]));
        }
        base + 20 + u32::from(twin)
    });
    body.extend([
        inst(op::ACCESS_CHAIN, &[23, 110, 30, slots[0]]),
        inst(op::LOAD, &[20, 111, 110]),
        inst(op::IMAGE_FETCH, &[7, 112, 111, 40]),
        inst(op::ACCESS_CHAIN, &[27, 113, 31, slots[1]]),
        inst(op::LOAD, &[24, 114, 113]),
        inst(op::IMAGE_READ, &[8, 115, 114, 40]),
        inst(op::RETURN, &[]),
        inst(op::FUNCTION_END, &[]),
    ]);
    insts.extend(body);
    module_with(120, &insts)
}

/// The codes of the issues, the pairs of entries with two types, and where the first use's slot comes from.
fn told(first: (From, bool), second: (From, bool)) -> (Vec<String>, u64, OriginClass) {
    told_with(vec![], first, second)
}

fn told_with(half_views: Vec<(u8, u32)>, first: (From, bool), second: (From, bool)) -> (Vec<String>, u64, OriginClass) {
    let shader = SpirvShader { push_plan: Some(plan()), half_views, ..empty_shader(HwStage::Cs) };
    let found = run_inspect(&module(first, second), &shader);
    (found.issues.into_iter().map(|issue| issue.code).collect(), found.distinct_table_cross_type_pairs, found.view_map.uses[0].origin)
}

fn entry(slot: u8, entry: u32) -> OriginClass {
    OriginClass::TableFixed { slot, entry }
}

#[test]
fn the_plan_of_these_tests_has_its_tables_where_they_say() {
    assert_eq!([2, 3].map(|slot| plan().root(slot).map(|root| u32::from(root.at))), [Some(ROOT), Some(PERSISTENT)]);
}

#[test]
fn a_pushed_slot_is_the_entry_the_plan_names() {
    let own = (From::Pushed(1), false);
    assert_eq!(told(own, (From::Pushed(2), false)), (vec![], 1, entry(2, 1)));
    assert_eq!(told(own, (From::Pushed(1), false)), (vec!["descriptor_conflict".into()], 0, entry(2, 1)));
}

#[test]
fn the_twin_of_a_view_read_by_halves_is_another_slot() {
    let twin = OriginClass::Materialized { base_slot: 2, base_entry: 1, mat_kind: MaterializedKind::HalfView };
    let halves = || vec![(2, 8)];
    assert_eq!(told_with(halves(), (From::Pushed(1), true), (From::Pushed(1), false)), (vec![], 0, twin));
    assert_eq!(told_with(halves(), (From::Pushed(1), true), (From::Pushed(1), true)), (vec!["descriptor_conflict".into()], 0, twin));
}

#[test]
fn behind_a_view_without_a_twin_lies_a_slot_of_somebody_else() {
    for halves in [vec![], vec![(2, 16)], vec![(3, 8)]] {
        let told = told_with(halves, (From::Pushed(1), true), (From::Pushed(1), false));
        assert_eq!(told, (vec!["unproven_alias".into()], 0, OriginClass::DynamicOrUnknown));
    }
}

#[test]
fn a_member_of_a_record_lies_where_its_offset_says() {
    let other = (From::Pushed(1), false);
    assert_eq!(told((From::Member(7, 3), false), other), (vec![], 1, entry(3, 7)), "member 3 has byte 16");
    for member in [0, 4] {
        assert_eq!(told((From::Member(7, member), false), other).0, ["unproven_alias"], "member {member}");
    }
}

#[test]
fn an_entry_the_compiler_refuses_is_none() {
    let other = (From::Pushed(1), false);
    assert_eq!(told((From::Memory(0xFFFF, 16), false), other), (vec![], 1, entry(3, 0xFFFF)));
    assert_eq!(told((From::Memory(0x1_0000, 16), false), other), (vec!["unproven_alias".into()], 0, OriginClass::DynamicOrUnknown));
}

#[test]
fn a_record_in_memory_is_the_entry_its_place_says() {
    let own = (From::Memory(7, 16), false);
    assert_eq!(told(own, (From::Memory(8, 16), false)), (vec![], 1, entry(3, 7)));
    assert_eq!(told(own, (From::Memory(7, 16), false)), (vec!["descriptor_conflict".into()], 0, entry(3, 7)));
    assert_eq!(told(own, (From::Pushed(1), false)), (vec![], 1, entry(3, 7)));
}

#[test]
fn what_no_plan_and_no_table_names_is_not_proven() {
    for from in [From::Memory(7, 12), From::NoTable, From::Computed] {
        assert_eq!(told((from, false), (From::Pushed(1), false)), (vec!["unproven_alias".into()], 0, OriginClass::DynamicOrUnknown));
    }
}

#[test]
fn null_meets_no_view_and_a_literal_slot_may() {
    let other = (From::Pushed(2), false);
    for twin in [false, true] {
        assert_eq!(told((From::Literal(NULL_SLOT), twin), other), (vec![], 0, OriginClass::Sentinel));
    }
    assert_eq!(told((From::PushedOrNull, false), other), (vec![], 1, entry(2, 1)));
    assert_eq!(told((From::Literal(42), false), other).0, ["unproven_alias"]);
}

#[test]
fn a_lane_of_the_quad_hands_on_the_same_view() {
    let own = (From::Broadcast, false);
    assert_eq!(told(own, (From::Pushed(2), false)), (vec![], 1, entry(2, 1)));
    assert_eq!(told(own, (From::Pushed(1), false)).0, ["descriptor_conflict"]);
}

/// A float fetch of the slot `body` makes as %90, of two literals %60 and %61 and the shader's own number %62.
fn one_fetch(literals: [u32; 2], body: &[Vec<u32>], query: bool) -> Vec<u32> {
    let mut ep = vec![exec_model::GL_COMPUTE, 10];
    ep.extend(encode_str("main"));
    let mut insts = vec![
        inst(op::CAPABILITY, &[cap::SHADER]),
        inst(op::MEMORY_MODEL, &[0, 1]),
        inst(op::ENTRY_POINT, &ep),
        inst(op::DECORATE, &[30, dec::DESCRIPTOR_SET, SET_BINDLESS]),
        inst(op::DECORATE, &[30, dec::BINDING, BIND_SAMPLED_IMAGE]),
        inst(op::DECORATE, &[18, dec::BLOCK]),
        inst(op::MEMBER_DECORATE, &[18, 0, dec::OFFSET, 0]),
        inst(op::DECORATE, &[17, dec::ARRAY_STRIDE, 4]),
        inst(op::TYPE_VOID, &[2]),
        inst(op::TYPE_FUNCTION, &[3, 2]),
        inst(op::TYPE_FLOAT, &[4, 32]),
        inst(op::TYPE_INT, &[5, 32, 0]),
        inst(op::TYPE_INT, &[6, 64, 0]),
        inst(op::TYPE_BOOL, &[9]),
        inst(op::TYPE_VECTOR, &[7, 4, 4]),
        inst(op::TYPE_VECTOR, &[8, 5, 2]),
        inst(op::TYPE_POINTER, &[13, storage::PHYSICAL_STORAGE_BUFFER, 5]),
        inst(op::TYPE_POINTER, &[14, storage::PHYSICAL_STORAGE_BUFFER, 6]),
        inst(op::CONSTANT, &[5, 16, 64]),
        inst(op::TYPE_ARRAY, &[17, 5, 16]),
        inst(op::TYPE_STRUCT, &[18, 17]),
        inst(op::TYPE_POINTER, &[19, storage::PUSH_CONSTANT, 18]),
        inst(op::TYPE_POINTER, &[15, storage::PUSH_CONSTANT, 5]),
        inst(op::TYPE_IMAGE, &[20, 4, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
        inst(op::TYPE_RUNTIME_ARRAY, &[21, 20]),
        inst(op::TYPE_POINTER, &[22, storage::UNIFORM_CONSTANT, 21]),
        inst(op::TYPE_POINTER, &[23, storage::UNIFORM_CONSTANT, 20]),
        inst(op::VARIABLE, &[19, 29, storage::PUSH_CONSTANT]),
        inst(op::VARIABLE, &[22, 30, storage::UNIFORM_CONSTANT]),
        inst(op::CONSTANT, &[5, 40, 0]),
        inst(op::CONSTANT, &[5, 41, 1]),
        inst(op::CONSTANT, &[5, 42, SLOT_MASK]),
        inst(op::CONSTANT, &[5, 43, 5]),
        inst(op::CONSTANT, &[5, 44, 9]),
        inst(op::CONSTANT, &[6, 45, vesuvite_gpu_abi::interface::host_block::VIEW_HEAP, 0]),
        inst(op::CONSTANT_NULL, &[8, 46]),
        inst(op::CONSTANT_TRUE, &[9, 47]),
        inst(op::CONSTANT, &[5, 60, literals[0]]),
        inst(op::CONSTANT, &[5, 61, literals[1]]),
        inst(op::CONSTANT, &[6, 63, literals[0], 0]),
        inst(op::FUNCTION, &[2, 10, 0, 3]),
        inst(op::LABEL, &[48]),
        inst(op::ACCESS_CHAIN, &[15, 64, 29, 40, 44]),
        inst(op::LOAD, &[5, 62, 64]),
    ];
    insts.extend_from_slice(body);
    insts.extend([inst(op::ACCESS_CHAIN, &[23, 91, 30, 90]), inst(op::LOAD, &[20, 92, 91])]);
    insts.push(if query { inst(op::IMAGE_QUERY_SIZE_LOD, &[8, 93, 92, 40]) } else { inst(op::IMAGE_FETCH, &[7, 93, 92, 46]) });
    insts.extend([inst(op::RETURN, &[]), inst(op::FUNCTION_END, &[])]);
    module_with(120, &insts)
}

#[test]
fn a_slot_outside_the_set_is_told_on_every_path_and_for_one_type_alone() {
    let codes = |body: &[Vec<u32>], slot: u32| {
        let shader = SpirvShader { push_plan: Some(plan()), ..empty_shader(HwStage::Cs) };
        run_inspect(&one_fetch([slot, 7], body, false), &shader).issues.into_iter().map(|i| i.code).collect::<Vec<_>>()
    };
    let picked = [inst(op::SELECT, &[5, 90, 47, 60, 61])];
    let cut = [inst(op::SELECT, &[5, 65, 47, 61, 60]), inst(op::BITWISE_AND, &[5, 90, 65, 42])];
    for body in [&picked[..], &cut[..]] {
        for slot in [FINAL_VIEW_SLOTS, 524_287] {
            assert_eq!(codes(body, slot), ["slot_outside_the_set"], "slot {slot}");
        }
        assert_eq!(codes(body, FINAL_VIEW_SLOTS - 1), [""; 0]);
    }
}

#[test]
fn a_size_query_counts_only_by_the_slot_word_of_a_record() {
    // Place %62 of the view heap, `byte` bytes into its record.
    let pick = [
        inst(op::ACCESS_CHAIN, &[15, 70, 29, 40, 40]),
        inst(op::LOAD, &[5, 71, 70]),
        inst(op::ACCESS_CHAIN, &[15, 72, 29, 40, 41]),
        inst(op::LOAD, &[5, 73, 72]),
        inst(op::COMPOSITE_CONSTRUCT, &[8, 74, 71, 73]),
        inst(op::BITCAST, &[6, 75, 74]),
        inst(op::I_ADD, &[6, 76, 75, 45]),
        inst(op::CONVERT_U_TO_PTR, &[14, 77, 76]),
        inst(op::LOAD, &[6, 78, 77, mem_op::ALIGNED, 8]),
        inst(op::SHIFT_LEFT_LOGICAL, &[5, 79, 62, 43]),
        inst(op::U_CONVERT, &[6, 80, 79]),
        inst(op::I_ADD, &[6, 81, 78, 80]),
        inst(op::I_ADD, &[6, 82, 81, 63]),
        inst(op::CONVERT_U_TO_PTR, &[13, 83, 82]),
        inst(op::LOAD, &[5, 84, 83, mem_op::ALIGNED, 4]),
        inst(op::BITWISE_AND, &[5, 90, 84, 42]),
    ];
    let asked = |byte: u32, body: &[Vec<u32>]| {
        let shader = SpirvShader { push_plan: Some(plan()), ..empty_shader(HwStage::Cs) };
        run_inspect(&one_fetch([byte, 0], body, true), &shader).view_map.record_size_queries
    };
    assert_eq!(asked(16, &pick), 1, "the slot word");
    for byte in [0, 8, 12, 20] {
        assert_eq!(asked(byte, &pick), 0, "byte {byte}");
    }
    assert_eq!(asked(7, &[inst(op::COPY_OBJECT, &[5, 90, 60])]), 0, "a literal");
    assert_eq!(asked(0, &[inst(op::BITWISE_AND, &[5, 90, 62, 42])]), 0, "a word of push data no plan names");
}

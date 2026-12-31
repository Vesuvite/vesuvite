use vesuvite_gpu_abi::push_plan::{Side, What};

use vesuvite_gpu_abi::interface::{NULL_PLACE, VIEW_HEAP_PLACES};
use vesuvite_gpu_abi::view_record::VIEW_BYTES;
use vesuvite_shader::emit_spirv::types::{SPIRV_MAGIC, op, storage};

use crate::gpu::records_host::addresses::*;

use super::fixture::stage_plan;

/// A module of these types, a push block %6 and the literals %7 = 0 and %8, then `body`.
fn module(body: &[(u16, &[u32])]) -> Vec<u32> {
    let mut out = vec![SPIRV_MAGIC, 0x0001_0600, 0, 100, 0];
    let head: [(u16, &[u32]); 9] = [
        (op::TYPE_INT, &[1, 32, 0]),
        (op::TYPE_INT, &[2, 64, 0]),
        (op::TYPE_VECTOR, &[3, 1, 2]),
        (op::TYPE_POINTER, &[4, storage::PHYSICAL_STORAGE_BUFFER, 1]),
        (op::TYPE_POINTER, &[5, storage::PUSH_CONSTANT, 1]),
        (op::VARIABLE, &[5, 6, storage::PUSH_CONSTANT]),
        (op::CONSTANT, &[1, 7, 0]),
        (op::CONSTANT, &[2, 8, 0x2b93_0000, 0]),
        (op::ACCESS_CHAIN, &[5, 9, 6, 7, 7]),
    ];
    for (code, o) in head.iter().chain(body) {
        out.push((o.len() as u32 + 1) << 16 | u32::from(*code));
        out.extend(*o);
    }
    out
}

/// The addresses in push data: [`BLOCK`] from words 0 and 1, [`TABLE`] from word 5, [`CONSTANTS`] from words 10 and 11.
const PUSHED: [(u16, &[u32]); 14] = [
    (op::CONSTANT, &[1, 50, 1]),
    (op::CONSTANT, &[1, 55, 5]),
    (op::CONSTANT, &[1, 60, 10]),
    (op::CONSTANT, &[1, 61, 11]),
    (op::LOAD, &[1, 10, 9]),
    (op::COMPOSITE_CONSTRUCT, &[3, 11, 10, 10]),
    (op::BITCAST, &[2, 12, 11]),
    (op::ACCESS_CHAIN, &[5, 65, 6, 7, 55]),
    (op::LOAD, &[1, 66, 65]),
    (op::U_CONVERT, &[2, 17, 66]),
    (op::ACCESS_CHAIN, &[5, 70, 6, 7, 60]),
    (op::LOAD, &[1, 71, 70]),
    (op::COMPOSITE_CONSTRUCT, &[3, 72, 71, 71]),
    (op::BITCAST, &[2, 22, 72]),
];
const BLOCK: u32 = 12;
const TABLE: u32 = 17;
const CONSTANTS: u32 = 22;

fn with(body: &[(u16, &[u32])]) -> Result<usize, String> {
    let plan = stage_plan(Side::Compute, None, &[(1, 0, What::Constant { end: 16 }), (1, 1, What::TitleAddress)]);
    check(&module(&[&PUSHED[..], body].concat()), &plan)
}

/// Reads another address at `address`: pointer, word, pair and the new address, numbered from `first`.
fn read_at(address: u32, first: u32) -> Vec<Vec<u32>> {
    vec![vec![4, first, address], vec![1, first + 1, first], vec![3, first + 2, first + 1, first + 1], vec![2, first + 3, first + 2]]
}

fn chain(start: u32, steps: u32) -> Result<usize, String> {
    let codes = [op::CONVERT_U_TO_PTR, op::LOAD, op::COMPOSITE_CONSTRUCT, op::BITCAST];
    let mut address = start;
    let operands: Vec<Vec<u32>> = (0..steps)
        .flat_map(|step| {
            let read = read_at(address, 30 + 4 * step);
            address = 33 + 4 * step;
            read
        })
        .collect();
    let body: Vec<(u16, &[u32])> = operands.iter().enumerate().map(|(i, o)| (codes[i % 4], o.as_slice())).collect();
    with(&body)
}

#[test]
fn a_table_leads_to_constants_and_the_host_block_to_the_view_heap_and_no_further() {
    assert_eq!((chain(CONSTANTS, 1), chain(TABLE, 2), chain(BLOCK, 3)), (Ok(1), Ok(2), Ok(3)));
    for (start, steps) in [(CONSTANTS, 2), (TABLE, 3), (BLOCK, 4)] {
        assert!(chain(start, steps).unwrap_err().contains("the title's data"), "an address the title's bytes hold");
    }
}

#[test]
fn a_place_counts_as_known_only_where_every_step_to_it_is() {
    let plan = stage_plan(Side::Compute, None, &[(1, 0, What::Constant { end: 16 }), (1, 1, What::TitleAddress)]);
    let reads = |body: &[(u16, &[u32])]| computed(&module(&[&PUSHED[..], body].concat()), &plan, false).unwrap().reads.len();
    // %36: the root view of push words 6 and 7; %40: a number from push data.
    const VIEW: [(u16, &[u32]); 9] = [
        (op::CONSTANT, &[1, 30, 6]),
        (op::CONSTANT, &[1, 31, 7]),
        (op::ACCESS_CHAIN, &[5, 32, 6, 7, 30]),
        (op::ACCESS_CHAIN, &[5, 33, 6, 7, 31]),
        (op::LOAD, &[1, 34, 32]),
        (op::LOAD, &[1, 35, 33]),
        (op::COMPOSITE_CONSTRUCT, &[3, 37, 34, 35]),
        (op::BITCAST, &[2, 36, 37]),
        (op::U_CONVERT, &[2, 40, 34]),
    ];
    let at = |body: &[(u16, &[u32])], address: u32| reads(&[&VIEW[..], body, &[(op::CONVERT_U_TO_PTR, &[4, 90, address])]].concat());
    assert_eq!((at(&[], 36), at(&[(op::I_ADD, &[2, 41, 36, 8])], 41)), (0, 1), "{:#x} bytes behind the view are more than its zeros", 0x2b93_0000);
    assert_eq!(at(&[(op::CONSTANT, &[2, 42, 64, 0]), (op::I_ADD, &[2, 41, 42, 36])], 41), 0, "a small literal on either side");
    assert_eq!(at(&[(op::I_ADD, &[2, 41, 36, 40])], 41), 1);
    assert_eq!(at(&[(op::SELECT, &[2, 41, 7, 36, 36])], 41), 0);
    assert_eq!(at(&[(op::PHI, &[2, 43, 36, 95, 41, 96]), (op::CONSTANT, &[2, 42, 4, 0]), (op::I_ADD, &[2, 41, 43, 42])], 43), 1, "small steps in a loop are not known");
    // Halves that were computed before they were put together.
    let halves: [(u16, &[u32]); 3] = [(op::I_ADD, &[1, 44, 34, 34]), (op::COMPOSITE_CONSTRUCT, &[3, 45, 44, 35]), (op::BITCAST, &[2, 46, 45])];
    assert_eq!(at(&halves, 46), 1);
    // The same view as the HLSL compiler puts it together: low | high << (32 & 63), and what is no such pair.
    let joined = |high: u32, by: u32| {
        let by = [2, 100, by, 0];
        let body: [(u16, &[u32]); 9] = [
            (op::CONSTANT, &by),
            (op::CONSTANT, &[2, 101, 63, 0]),
            (op::BITWISE_AND, &[2, 102, 100, 101]),
            (op::I_ADD, &[1, 103, 35, 35]),
            (op::U_CONVERT, &[2, 104, high]),
            (op::SHIFT_LEFT_LOGICAL, &[2, 105, 104, 102]),
            (op::BITWISE_OR, &[2, 106, 40, 105]),
            (op::CONSTANT, &[2, 107, 16, 0]),
            (op::I_ADD, &[2, 108, 106, 107]),
        ];
        at(&body, 108)
    };
    assert_eq!((joined(35, 32), joined(35, 31), joined(103, 32)), (0, 1, 1), "whole, by another shift, and with a half that was computed");
    // A pick is known behind the compiler's own check, and behind no other. `times`: by a product in the place of the shift.
    let pick_by = |end: u32, times: Option<u32>| {
        let (end, place, size) = ([1, 120, end], [1, 121, NULL_PLACE], [1, 122, times.unwrap_or(5)]);
        let body: [(u16, &[u32]); 16] = [
            (op::CONSTANT, &end),
            (op::CONSTANT, &place),
            (op::CONSTANT, &size),
            (op::CONSTANT, &[2, 123, 16, 0]),
            (op::I_ADD, &[2, 124, BLOCK, 123]),
            (op::CONVERT_U_TO_PTR, &[4, 125, 124]),
            (op::LOAD, &[1, 126, 125]),
            (op::COMPOSITE_CONSTRUCT, &[3, 127, 126, 126]),
            (op::BITCAST, &[2, 128, 127]),
            (op::U_LESS_THAN, &[1, 129, 34, 120]),
            (op::SELECT, &[1, 130, 129, 34, 121]),
            if times.is_some() { (op::I_MUL, &[1, 131, 122, 130]) } else { (op::SHIFT_LEFT_LOGICAL, &[1, 131, 130, 122]) },
            (op::U_CONVERT, &[2, 132, 131]),
            (op::I_ADD, &[2, 133, 128, 132]),
            (op::I_ADD, &[2, 134, 133, 123]),
            (op::CONVERT_U_TO_PTR, &[4, 135, 134]),
        ];
        let body = [&VIEW[..], &body].concat();
        let places = literal_places(&module(&[&PUSHED[..], &body].concat()), &plan, &Heap).unwrap();
        (reads(&body), places.into_iter().find(|p| p.0 == 135).unwrap().1)
    };
    /// Every address read is 256 MiB.
    struct Heap;
    impl Known for Heap {
        fn push(&self, _: u32) -> Option<u32> {
            Some(0)
        }
        fn dword(&self, at: u64) -> Option<u32> {
            Some(if at == 16 { 1 << 28 } else { 0 })
        }
    }
    // The hand-written pair of halves holds the word twice.
    let heap = 1u64 << 28 | 1 << 60;
    let ends = [0, u64::from(VIEW_HEAP_PLACES) - 1, u64::from(NULL_PLACE)].map(|place| heap + place * VIEW_BYTES + 16);
    assert_eq!(pick_by(VIEW_HEAP_PLACES, None), (0, ends.to_vec()));
    assert_eq!(pick_by(VIEW_HEAP_PLACES + 1, None), (1, vec![]), "behind another check it must be run");
    assert_eq!(pick_by(VIEW_HEAP_PLACES, Some(32)), (0, ends.to_vec()), "as the HLSL compiler writes it");
    assert_eq!(pick_by(VIEW_HEAP_PLACES, Some(64)), (1, vec![]), "a record is 32 bytes");
}

#[test]
fn an_offset_may_be_anything_and_the_address_may_not() {
    let to = |address| -> (u16, Vec<u32>) { (op::CONVERT_U_TO_PTR, vec![4, 90, address]) };
    let ends = |body: &[(u16, &[u32])], address: u32| {
        let last = to(address);
        with(&[body, &[(last.0, last.1.as_slice())]].concat())
    };
    assert_eq!(ends(&[(op::I_ADD, &[2, 80, 8, TABLE])], 80), Ok(1), "an offset on either side");
    assert_eq!(ends(&[(op::PHI, &[2, 80, TABLE, 95, 81, 96]), (op::I_ADD, &[2, 81, 80, 8])], 80), Ok(1), "a pointer that walks on in a loop");
    let masked = |low: u32, high: u32, by: [u32; 2]| ends(&[(op::CONSTANT, &[2, 81, low, high]), (op::BITWISE_AND, &[2, 80, by[0], by[1]])], 80);
    assert_eq!((masked(!3, u32::MAX, [TABLE, 81]), masked(!3, u32::MAX, [81, TABLE])), (Ok(1), Ok(1)), "rounded down to its word");
    for (low, high) in [(!0xfff, u32::MAX), (!3, 0), (3, 0), (u32::MAX, 0), (!7, u32::MAX)] {
        assert!(masked(low, high, [TABLE, 81]).is_err(), "mask {high:#x}:{low:#x}");
    }
    assert!(masked(!3, u32::MAX, [8, 81]).is_err(), "a literal stays one behind the mask");
    assert!(ends(&[], 8).unwrap_err().contains("not from push data"), "a literal, as of an earlier process");
    let refused: [&[(u16, &[u32])]; 5] = [
        &[(op::I_ADD, &[2, 80, 8, 8])],
        &[(op::SELECT, &[2, 80, 7, TABLE, 8])],
        &[(op::PHI, &[2, 80, TABLE, 95, 8, 96])],
        &[(op::I_MUL, &[2, 80, TABLE, TABLE])],
        // Met on the way to a refusal, then asked again.
        &[(op::I_ADD, &[2, 81, 8, 8]), (op::I_ADD, &[2, 80, 81, 81])],
    ];
    for body in refused {
        assert!(ends(body, 80).is_err(), "{body:?}");
    }
}

#[test]
fn an_address_joined_of_halves_needs_both() {
    // Push words 0 and 1 are the host block's address, 8 the title's address of a view.
    let joined = |high: u32| {
        let word = [1, 82, high];
        let body: [(u16, &[u32]); 9] = [
            (op::CONSTANT, &word),
            (op::ACCESS_CHAIN, &[5, 83, 6, 7, 82]),
            (op::LOAD, &[1, 84, 83]),
            (op::U_CONVERT, &[2, 85, 10]),
            (op::U_CONVERT, &[2, 86, 84]),
            (op::CONSTANT, &[2, 87, 32, 0]),
            (op::SHIFT_LEFT_LOGICAL, &[2, 88, 86, 87]),
            (op::BITWISE_OR, &[2, 89, 85, 88]),
            (op::CONVERT_U_TO_PTR, &[4, 90, 89]),
        ];
        with(&body)
    };
    assert_eq!(joined(1), Ok(1));
    assert!(joined(8).unwrap_err().contains("is no address"), "a high half from elsewhere");
}

#[test]
fn a_title_address_a_root_constant_and_a_buffers_words_are_no_addresses() {
    for word in [8, 12] {
        let body: [(u16, &[u32]); 5] =
            [(op::CONSTANT, &[1, 80, word]), (op::ACCESS_CHAIN, &[5, 81, 6, 7, 80]), (op::LOAD, &[1, 82, 81]), (op::U_CONVERT, &[2, 83, 82]), (op::CONVERT_U_TO_PTR, &[4, 84, 83])];
        assert!(with(&body).unwrap_err().contains("is no address"), "word {word}");
        let rounded: [(u16, &[u32]); 3] = [(op::CONSTANT, &[2, 85, !3, u32::MAX]), (op::BITWISE_AND, &[2, 86, 83, 85]), (op::CONVERT_U_TO_PTR, &[4, 87, 86])];
        assert!(with(&[&body[..4], &rounded].concat()).unwrap_err().contains("is no address"), "word {word}, rounded down");
    }
    let buffer: [(u16, &[u32]); 5] = [
        (op::TYPE_POINTER, &[80, storage::STORAGE_BUFFER, 2]),
        (op::VARIABLE, &[80, 81, storage::STORAGE_BUFFER]),
        (op::ACCESS_CHAIN, &[80, 82, 81, 7]),
        (op::LOAD, &[2, 83, 82]),
        (op::CONVERT_U_TO_PTR, &[4, 84, 83]),
    ];
    assert!(with(&buffer).unwrap_err().contains("storage class Some(12)"));
    let rounded: [(u16, &[u32]); 3] = [(op::CONSTANT, &[2, 85, !3, u32::MAX]), (op::BITWISE_AND, &[2, 86, 83, 85]), (op::CONVERT_U_TO_PTR, &[4, 87, 86])];
    assert!(with(&[&buffer[..4], &rounded].concat()).unwrap_err().contains("storage class Some(12)"), "rounded down");
}

/// Word 5 of push data names table 1.
#[test]
fn the_words_a_module_loads_of_a_tables_record_are_known() {
    let plan = stage_plan(Side::Compute, None, &[(1, 1, What::Slot)]);
    let reads = |body: &[(u16, &[u32])]| table_reads(&module(&[&PUSHED[..], body].concat()), &plan).unwrap();
    // Byte 44: word 3 of entry 1, its stride.
    let stride: [(u16, &[u32]); 4] = [(op::CONSTANT, &[2, 80, 44, 0]), (op::I_ADD, &[2, 81, TABLE, 80]), (op::CONVERT_U_TO_PTR, &[4, 82, 81]), (op::LOAD, &[1, 83, 82])];
    let one = reads(&stride);
    assert_eq!((one.words.into_iter().collect::<Vec<_>>(), one.computed), (vec![((1, 1), 1 << 3)], vec![]));
    let mut half = stride;
    half[0].1 = &[2, 80, 48, 0];
    half[3].1 = &[3, 83, 82];
    assert_eq!(reads(&half).words.into_iter().collect::<Vec<_>>(), [((1, 1), 0b11 << 4)], "a vector of two words");
    let by_index: [(u16, &[u32]); 4] = [(op::U_CONVERT, &[2, 84, 10]), (op::I_ADD, &[2, 81, TABLE, 84]), (op::CONVERT_U_TO_PTR, &[4, 82, 81]), (op::LOAD, &[1, 83, 82])];
    assert_eq!(reads(&by_index), TableReads { computed: vec![82], ..TableReads::default() });
    let constants: [(u16, &[u32]); 2] = [(op::CONVERT_U_TO_PTR, &[4, 82, CONSTANTS]), (op::LOAD, &[1, 83, 82])];
    assert_eq!(reads(&constants), TableReads::default(), "no record");
}

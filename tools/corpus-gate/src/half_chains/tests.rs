use super::{Chain, HalfScan, Through, op, refuse_unguarded, scan};

const VOID: u32 = 1;
const FN: u32 = 2;
const F32: u32 = 3;
const F16: u32 = 4;
const U32: u32 = 5;
const U16: u32 = 6;
const BOOL: u32 = 7;
const F32X2: u32 = 8;
const F16X2: u32 = 9;
const GLSL: u32 = 10;
const MAIN: u32 = 11;
const F32_VAR: u32 = 12;
const VAR: u32 = 13;
const SHARED_PTR: u32 = 14;
const SHARED: u32 = 15;
const PUSH_BLOCK: u32 = 16;
const PUSH_PTR: u32 = 17;
const PUSH: u32 = 18;
const PUSH_WORD: u32 = 19;
const TRUE: u32 = 20;
const X: u32 = 21;
const Y: u32 = 22;
const K: u32 = 30;
const CONSTANTS: [u32; 10] = [0, 1, 3, 13, 16, 24, 0x7fff, 0xffff, 0xffff_0000, 0x3ff];
const FIRST: u32 = 100;

fn k(value: u32) -> u32 {
    K + CONSTANTS.iter().position(|&c| c == value).expect("a constant of the module") as u32
}

fn inst(opcode: u16, operands: &[u32]) -> Vec<u32> {
    let mut out = vec![(operands.len() as u32 + 1) << 16 | u32::from(opcode)];
    out.extend(operands);
    out
}

/// A compute module whose entry holds `body`; result ids start at [`FIRST`].
fn module(body: &[Vec<u32>]) -> Vec<u32> {
    let name = [0x4c53_4c47, 0x6474_732e, 0x3035_342e, 0];
    let mut all = vec![
        inst(17, &[1]),
        inst(17, &[9]),
        inst(17, &[22]),
        inst(11, &[&[GLSL][..], &name].concat()),
        inst(14, &[0, 1]),
        inst(15, &[5, MAIN, 0x6e69_616d, 0, SHARED, PUSH, X, Y]),
        inst(16, &[MAIN, 17, 1, 1, 1]),
        inst(19, &[VOID]),
        inst(33, &[FN, VOID]),
        inst(22, &[F32, 32]),
        inst(22, &[F16, 16]),
        inst(21, &[U32, 32, 0]),
        inst(21, &[U16, 16, 0]),
        inst(20, &[BOOL]),
        inst(23, &[F32X2, F32, 2]),
        inst(23, &[F16X2, F16, 2]),
        inst(32, &[F32_VAR, 6, U32]),
        inst(32, &[SHARED_PTR, 4, U32]),
        inst(30, &[PUSH_BLOCK, U32, U32]),
        inst(32, &[PUSH_PTR, 9, PUSH_BLOCK]),
        inst(32, &[PUSH_WORD, 9, U32]),
        inst(59, &[F32_VAR, VAR, 6]),
        inst(59, &[SHARED_PTR, SHARED, 4]),
        inst(59, &[PUSH_PTR, PUSH, 9]),
        inst(41, &[BOOL, TRUE]),
        inst(1, &[F32, X]),
        inst(1, &[F32, Y]),
    ];
    all.extend(CONSTANTS.iter().enumerate().map(|(i, &c)| inst(43, &[U32, K + i as u32, c])));
    all.push(inst(54, &[VOID, MAIN, 0, FN]));
    all.push(inst(248, &[99]));
    all.extend(body.iter().cloned());
    all.push(inst(253, &[]));
    all.push(inst(56, &[]));
    [vec![0x0723_0203, 0x0001_0600, 0, 1000, 0], all.concat()].concat()
}

fn of(body: &[Vec<u32>]) -> HalfScan {
    scan(&module(body)).expect("the module is read")
}

const HALF: u32 = FIRST;
const WORD: u32 = FIRST + 2;

/// `X` rounded to the half [`HALF`], and its bits in the low half of [`WORD`].
fn rounded() -> Vec<Vec<u32>> {
    vec![inst(op::F_CONVERT, &[F16, HALF, X]), inst(op::BITCAST, &[U16, FIRST + 1, HALF]), inst(op::U_CONVERT, &[U32, WORD, FIRST + 1])]
}

fn with(more: &[Vec<u32>]) -> HalfScan {
    of(&[rounded(), more.to_vec()].concat())
}

fn unpack(pair: u32, word: u32, component: u32) -> Vec<Vec<u32>> {
    vec![inst(op::EXT_INST, &[F32X2, pair, GLSL, 62, word]), inst(op::COMPOSITE_EXTRACT, &[F32, pair + 1, pair, component])]
}

fn through(found: &HalfScan) -> Vec<Through> {
    found.chains.iter().map(|c| c.through).collect()
}

#[test]
fn a_conversion_there_and_back_is_a_chain_and_is_refused() {
    let body = [rounded(), vec![inst(op::F_CONVERT, &[F32, 200, HALF])]].concat();
    let found = of(&body);
    assert_eq!(found, HalfScan { roundings: 1, widenings: 1, guards: 0, chains: vec![Chain { through: Through::Moves, rounded: HALF, widened: 200 }] });
    assert!(refuse_unguarded(&module(&body)).unwrap_err().contains("%100 -> %200"));
}

#[test]
fn halves_are_followed_through_every_kind_of_move() {
    let pair = |parts: [u32; 2]| inst(op::COMPOSITE_CONSTRUCT, &[F16X2, 200, parts[0], parts[1]]);
    let loaded = vec![inst(op::LOAD, &[U32, 190, SHARED]), inst(op::U_CONVERT, &[U16, 191, 190]), inst(op::BITCAST, &[F16, 192, 191])];
    let cases: Vec<(&str, Vec<Vec<u32>>)> = vec![
        ("unpack", unpack(200, WORD, 0)),
        ("pack and unpack", [vec![inst(op::COMPOSITE_CONSTRUCT, &[F32X2, 200, X, Y]), inst(op::EXT_INST, &[U32, 201, GLSL, 58, 200])], unpack(202, 201, 1)].concat()),
        ("vector", [loaded.clone(), vec![pair([192, HALF]), inst(op::COMPOSITE_EXTRACT, &[F16, 201, 200, 1]), inst(op::F_CONVERT, &[F32, 202, 201])]].concat()),
        ("vector conversion", [loaded.clone(), vec![pair([192, HALF]), inst(op::F_CONVERT, &[F32X2, 202, 200])]].concat()),
        ("vector as a word", [loaded.clone(), vec![pair([192, HALF]), inst(op::BITCAST, &[U32, 201, 200])], unpack(202, 201, 1)].concat()),
        ("shuffle", [loaded.clone(), vec![pair([192, HALF]), inst(op::VECTOR_SHUFFLE, &[F16X2, 201, 200, 200, 1, 2]), inst(op::COMPOSITE_EXTRACT, &[F16, 202, 201, 0]), inst(op::F_CONVERT, &[F32, 203, 202])]].concat()),
        ("select", [loaded.clone(), vec![inst(op::SELECT, &[F16, 200, TRUE, 192, HALF]), inst(op::F_CONVERT, &[F32, 201, 200])]].concat()),
        ("phi", [loaded.clone(), vec![inst(op::PHI, &[F16, 200, 192, 99, HALF, 99]), inst(op::F_CONVERT, &[F32, 201, 200])]].concat()),
        ("sign", vec![inst(op::F_NEGATE, &[F16, 200, HALF]), inst(op::EXT_INST, &[F16, 201, GLSL, 4, 200]), inst(op::F_CONVERT, &[F32, 202, 201])]),
        ("sign off by a mask", [vec![inst(op::BITWISE_AND, &[U32, 200, WORD, k(0x7fff)])], unpack(201, 200, 0)].concat()),
        ("upper half and back", [vec![inst(op::SHIFT_LEFT_LOGICAL, &[U32, 200, WORD, k(16)]), inst(op::BITWISE_OR, &[U32, 201, 200, k(1)]), inst(op::SHIFT_RIGHT_LOGICAL, &[U32, 202, 201, k(16)])], unpack(203, 202, 0)].concat()),
        ("field", [vec![inst(op::SHIFT_LEFT_LOGICAL, &[U32, 200, WORD, k(16)]), inst(op::BIT_FIELD_U_EXTRACT, &[U32, 201, 200, k(16), k(16)])], unpack(202, 201, 0)].concat()),
        ("own variable", [vec![inst(op::STORE, &[VAR, WORD]), inst(op::LOAD, &[U32, 200, VAR])], unpack(201, 200, 0)].concat()),
    ];
    for (name, body) in cases {
        assert_eq!(through(&with(&body)), [Through::Moves], "{name}");
    }
}

#[test]
fn what_is_no_longer_the_rounded_half_is_no_chain() {
    let or_pushed = |word: u32, shift: u32| {
        let zero = [
            inst(op::ACCESS_CHAIN, &[PUSH_WORD, 200, PUSH, k(word)]),
            inst(op::LOAD, &[U32, 201, 200]),
            inst(op::SHIFT_RIGHT_LOGICAL, &[U32, 202, 201, k(shift)]),
            inst(op::BITWISE_OR, &[U32, 203, WORD, 202]),
        ];
        let found = with(&[zero.to_vec(), unpack(204, 203, 0)].concat());
        (found.guards, found.chains.len())
    };
    assert_eq!(or_pushed(1, 24), (1, 0), "the compiler's own guard");
    assert_eq!([or_pushed(0, 24), or_pushed(1, 16)], [(0, 1); 2], "another word or more of it is no zero");
    let cases: Vec<(&str, Vec<Vec<u32>>)> = vec![
        ("the other half of the word", [vec![inst(op::LOAD, &[U32, 200, SHARED]), inst(op::SHIFT_LEFT_LOGICAL, &[U32, 201, 200, k(16)]), inst(op::BITWISE_OR, &[U32, 202, 201, WORD])], unpack(203, 202, 1)].concat()),
        ("the other component", vec![inst(op::LOAD, &[U32, 190, SHARED]), inst(op::U_CONVERT, &[U16, 191, 190]), inst(op::BITCAST, &[F16, 192, 191]), inst(op::COMPOSITE_CONSTRUCT, &[F16X2, 200, 192, HALF]), inst(op::COMPOSITE_EXTRACT, &[F16, 201, 200, 0]), inst(op::F_CONVERT, &[F32, 202, 201])]),
        ("some bits", [vec![inst(op::BITWISE_AND, &[U32, 200, WORD, k(0x3ff)])], unpack(201, 200, 0)].concat()),
        ("masked away", [vec![inst(op::BITWISE_AND, &[U32, 200, WORD, k(0xffff_0000)])], unpack(201, 200, 0)].concat()),
        ("moved bits", [vec![inst(op::SHIFT_LEFT_LOGICAL, &[U32, 200, WORD, k(13)])], unpack(201, 200, 0)].concat()),
        ("arithmetic between", vec![inst(133, &[F16, 200, HALF, HALF]), inst(op::F_CONVERT, &[F32, 201, 200])]),
        ("a condition", vec![inst(180, &[BOOL, 200, HALF, HALF]), inst(op::SELECT, &[F32, 201, 200, X, Y])]),
        ("never widened", vec![inst(op::STORE, &[SHARED, WORD])]),
    ];
    for (name, body) in cases {
        assert_eq!(through(&with(&body)), [], "{name}");
    }
}

#[test]
fn chains_are_told_apart_by_what_a_driver_has_to_know_and_only_other_places_of_memory_pass() {
    let limit = vec![inst(op::EXT_INST, &[F16, 200, GLSL, 79, HALF, HALF]), inst(op::F_CONVERT, &[F32, 201, 200])];
    let lane = [vec![inst(op::GROUP_BROADCAST_FIRST, &[U32, 200, k(3), WORD])], unpack(201, 200, 0)].concat();
    let place = [vec![inst(op::STORE, &[SHARED, WORD]), inst(op::LOAD, &[U32, 200, SHARED])], unpack(201, 200, 0)].concat();
    let address = |id: u32, bits: u32| inst(op::CONVERT_U_TO_PTR, &[SHARED_PTR, id, bits]);
    let card = |to: u32| [vec![address(200, k(16)), address(201, to), inst(op::STORE, &[200, WORD]), inst(op::LOAD, &[U32, 202, 201])], unpack(203, 202, 0)].concat();
    for (body, want) in [(limit, Through::Limits), (lane, Through::Lanes), (place, Through::Place), (card(k(16)), Through::Place), (card(k(24)), Through::Memory)] {
        assert_eq!(through(&with(&body)), [want]);
        assert_eq!(refuse_unguarded(&module(&[rounded(), body].concat())).is_ok(), want == Through::Memory);
    }
}

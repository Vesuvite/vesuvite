use super::{BarrierScan, Fault, scan};

const VOID: u32 = 1;
const FN: u32 = 2;
const U32: u32 = 3;
const F32: u32 = 4;
const TEXEL: u32 = 5;
const PLACE: u32 = 6;
const MAIN: u32 = 7;
const TRUE: u32 = 9;
const BOOL: u32 = 8;
const PICTURE: u32 = 10;
const PICTURES: u32 = 12;
const SAMPLED: u32 = 13;
const SAMPLED_SET: u32 = 15;
const BUFFERS: u32 = 19;
const READ_ONLY: u32 = 20;
const WORD: u32 = 21;
const X: u32 = 22;
const T: u32 = 23;
const P: u32 = 24;
const HANDLE: u32 = 25;
const SAMPLED_HANDLE: u32 = 26;
/// Constants 0, 1, 2 and the semantics of the three forms.
const K: u32 = 30;
const CONSTANTS: [u32; 6] = [0, 1, 2, 0x108, 0x948, 0x848];
const FIRST: u32 = 100;

fn k(value: u32) -> u32 {
    K + CONSTANTS.iter().position(|&c| c == value).expect("a constant of the module") as u32
}

fn inst(opcode: u16, operands: &[u32]) -> Vec<u32> {
    let mut out = vec![(operands.len() as u32 + 1) << 16 | u32::from(opcode)];
    out.extend(operands);
    out
}

#[derive(Clone, Copy, Debug)]
enum Do {
    WritePicture,
    ReadPicture,
    Fetch,
    WriteBuffer,
    ReadBuffer,
    ReadOnly,
    AddBuffer,
    Label(u32),
    Jump(u32),
    Branch(u32, u32),
    /// Memory scope and semantics of a group barrier.
    Barrier(u32, u32),
}
use Do::*;

const SHARED: Do = Barrier(2, 0x108);
const GROUP: Do = Barrier(2, 0x948);
const DEVICE: Do = Barrier(1, 0x948);

/// A compute entry that holds `body`; `marks` are decorations of the picture and buffer arrays.
fn module(body: &[Do], marks: &[u32]) -> Vec<u32> {
    let mut all = vec![inst(17, &[1]), inst(14, &[0, 1]), inst(15, &[5, MAIN, 0x6e69_616d, 0]), inst(16, &[MAIN, 17, 1, 1, 1])];
    for var in [PICTURES, BUFFERS] {
        all.extend(marks.iter().map(|&d| inst(71, &[var, d])));
    }
    all.extend([
        inst(71, &[READ_ONLY, 24]),
        inst(19, &[VOID]),
        inst(33, &[FN, VOID]),
        inst(21, &[U32, 32, 0]),
        inst(22, &[F32, 32]),
        inst(20, &[BOOL]),
        inst(23, &[TEXEL, F32, 4]),
        inst(23, &[PLACE, U32, 2]),
        inst(25, &[PICTURE, F32, 1, 0, 0, 0, 2, 0]),
        inst(29, &[11, PICTURE]),
        inst(32, &[40, 0, 11]),
        inst(32, &[HANDLE, 0, PICTURE]),
        inst(25, &[SAMPLED, F32, 1, 0, 0, 0, 1, 0]),
        inst(29, &[14, SAMPLED]),
        inst(32, &[41, 0, 14]),
        inst(32, &[SAMPLED_HANDLE, 0, SAMPLED]),
        inst(29, &[16, U32]),
        inst(30, &[17, 16]),
        inst(29, &[18, 17]),
        inst(32, &[42, 12, 18]),
        inst(32, &[WORD, 12, U32]),
        inst(59, &[40, PICTURES, 0]),
        inst(59, &[41, SAMPLED_SET, 0]),
        inst(59, &[42, BUFFERS, 12]),
        inst(59, &[42, READ_ONLY, 12]),
        inst(41, &[BOOL, TRUE]),
        inst(1, &[F32, X]),
        inst(1, &[TEXEL, T]),
        inst(1, &[PLACE, P]),
    ]);
    all.extend(CONSTANTS.iter().enumerate().map(|(i, &c)| inst(43, &[U32, K + i as u32, c])));
    all.extend([inst(54, &[VOID, MAIN, 0, FN]), inst(248, &[FIRST])]);
    let mut id = 200;
    for &step in body {
        let (a, b) = (id, id + 1);
        id += 2;
        let handle = |ptr: u32, set: u32, ty: u32| [inst(65, &[ptr, a, set, k(0)]), inst(61, &[ty, b, a])];
        let word = |set: u32| inst(65, &[WORD, a, set, k(0), k(0), k(0)]);
        match step {
            WritePicture => {
                all.extend(handle(HANDLE, PICTURES, PICTURE));
                all.push(inst(99, &[b, P, T]));
            }
            ReadPicture => {
                all.extend(handle(HANDLE, PICTURES, PICTURE));
                all.push(inst(98, &[TEXEL, id, b, P]));
            }
            Fetch => {
                all.extend(handle(SAMPLED_HANDLE, SAMPLED_SET, SAMPLED));
                all.push(inst(95, &[TEXEL, id, b, P]));
            }
            WriteBuffer => all.extend([word(BUFFERS), inst(62, &[a, k(1)])]),
            ReadBuffer => all.extend([word(BUFFERS), inst(61, &[U32, b, a])]),
            ReadOnly => all.extend([word(READ_ONLY), inst(61, &[U32, b, a])]),
            AddBuffer => all.extend([word(BUFFERS), inst(234, &[U32, b, a, k(1), k(0), k(1)])]),
            Label(l) => all.push(inst(248, &[l])),
            Jump(l) => all.push(inst(249, &[l])),
            Branch(yes, no) => all.push(inst(250, &[TRUE, yes, no])),
            Barrier(scope, semantics) => all.push(inst(224, &[k(2), k(scope), k(semantics)])),
        }
        id += 1;
    }
    all.extend([inst(253, &[]), inst(56, &[])]);
    [vec![0x0723_0203, 0x0001_0600, 0, 1000, 0], all.concat()].concat()
}

const COHERENT: u32 = 23;
const ALIASED: u32 = 20;

fn of(body: &[Do], marks: &[u32]) -> BarrierScan {
    scan(&module(body, marks), |_| true, |_| false).expect("the module is read")
}

fn faults(body: &[Do], marks: &[u32]) -> Vec<Fault> {
    of(body, marks).faults.iter().map(|f| f.fault).collect()
}

/// The planted programs: each needs more than it was given.
#[test]
fn a_barrier_too_narrow_for_its_sides_is_found() {
    for (before, after) in [(WritePicture, ReadPicture), (WritePicture, WritePicture), (WriteBuffer, ReadBuffer), (WriteBuffer, AddBuffer), (WritePicture, AddBuffer)] {
        for narrow in [SHARED, GROUP, Barrier(1, 0x108)] {
            assert_eq!(faults(&[before, narrow, after], &[COHERENT]), [Fault::Unordered], "{before:?} {narrow:?} {after:?}");
        }
        assert_eq!(faults(&[before, DEVICE, after], &[COHERENT]), [], "{before:?} | {after:?}");
    }
    assert_eq!(faults(&[ReadPicture, SHARED, WritePicture], &[ALIASED]), [Fault::Unordered], "a read another lane's write could overtake");
    assert_eq!(faults(&[ReadPicture, GROUP, WritePicture], &[ALIASED]), []);
}

#[test]
fn a_write_seen_behind_a_barrier_needs_marked_views() {
    assert_eq!(faults(&[WritePicture, DEVICE, ReadPicture], &[ALIASED]), [Fault::Unseen]);
    assert_eq!(faults(&[WriteBuffer, DEVICE, AddBuffer], &[ALIASED]), [Fault::Unseen]);
    assert_eq!(faults(&[WritePicture, DEVICE, AddBuffer], &[ALIASED]), [Fault::Unseen], "the picture the atomic tells of");
    assert_eq!(faults(&[WritePicture, DEVICE, WritePicture], &[ALIASED]), []);
    assert_eq!(faults(&[WritePicture, DEVICE, WritePicture], &[]), [Fault::TakenApart]);
}

#[test]
fn accesses_that_cannot_meet_ask_for_nothing() {
    for body in [
        &[Fetch, SHARED, WritePicture][..],
        &[WritePicture, SHARED, Fetch],
        &[WritePicture, SHARED, ReadBuffer],
        &[WriteBuffer, SHARED, ReadOnly],
        &[ReadPicture, SHARED, ReadPicture],
        &[SHARED, WritePicture, ReadPicture],
    ] {
        assert_eq!(of(body, &[]), BarrierScan { shared: 1, ..BarrierScan::default() }, "{body:?}");
    }
}

#[test]
fn a_loop_and_a_join_lead_accesses_to_the_barrier() {
    let looped = |again: bool| {
        let back = if again { Branch(110, 111) } else { Jump(111) };
        faults(&[Jump(110), Label(110), ReadPicture, GROUP, WritePicture, back, Label(111)], &[COHERENT])
    };
    assert_eq!(looped(false), []);
    assert_eq!(looped(true), [Fault::Unordered; 2], "the write of one round before the read and the write of the next");
    let arm = |end: u32| [Branch(110, 111), Label(110), WriteBuffer, Jump(end), Label(111), SHARED, ReadBuffer, Jump(112), Label(112)];
    assert_eq!(faults(&arm(112), &[COHERENT]), [], "the other arm");
    assert_eq!(faults(&arm(111), &[COHERENT]), [Fault::Unordered]);
}

#[test]
fn only_barriers_that_owe_the_order_are_held_to_it_and_constants_are_not_read() {
    let words = module(&[WriteBuffer, SHARED, ReadBuffer], &[]);
    assert_eq!(scan(&words, |_| false, |_| false).unwrap(), BarrierScan::default());
    let constant = scan(&words, |_| true, |_| true).unwrap();
    assert_eq!((constant.shared, constant.excused, constant.faults.len()), (1, 1, 0));
}

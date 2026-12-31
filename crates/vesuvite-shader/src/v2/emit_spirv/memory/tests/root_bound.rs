//! Under records a read of a root view never ends behind the zeros that stand behind its memory, whatever offset the title's data gives; one that cannot
//! get there reads the byte it names.
use super::super::super::super::wave::build::{Build, args};
use super::world::{OUT, OUT_VIEW, ROOT, Shows, World, load, made, plan, root, settle, store};
use super::*;
use vesuvite_gpu_abi::push_plan::ROOT_VIEW_TAIL;

/// The last offset of a read that could go farther.
const LAST: u32 = (36 << 20) - 4096;
/// Any read outside this view stops the test: nothing else is there.
const WORLD: [(super::world::Place, Shows); 2] = [OUT_VIEW, (ROOT, Shows::Memory { address: 0x15_8000_0000, size: ROOT_VIEW_TAIL as u32, stride: 1 })];

fn number(b: &mut Build, k: u32) -> ValueId {
    b.value(0, Ty::U32, Op::Bits(k.into()))
}

/// The lane's number times `step`, at 32 bits: the title's data, planted.
fn far(b: &mut Build, step: u32) -> ValueId {
    let (lane, step) = (b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0))), number(b, step));
    b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lane, step])))
}

/// Loads `ty` at `lane * step + more + constant` and tells which bytes each lane reads.
fn reads(step: u32, more: Option<u32>, constant: i32, ty: Ty, byte: bool) -> [Vec<u64>; 5] {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let (offset, soffset) = (far(&mut b, step), more.map(|k| number(&mut b, k)));
    let view_of = root(&mut b);
    let word = load(&mut b, view_of, ty, constant, |a| {
        a.address = Address::Offset { index: None, offset: Some(offset), soffset, constant };
        a.flags.byte = byte;
    });
    store(&mut b, word, 0);
    let records = made(b, 0, |_, _, _| {});
    assert_eq!(plan(&records).far_root_reads, 0);
    let world = World::of(&WORLD);
    LANES.map(|lane| {
        let did = world.records(&records, lane);
        assert!(did.reads.iter().all(|r| r.0 == ROOT) && !did.writes.is_empty(), "{did:?}");
        did.reads.into_iter().map(|r| r.1).collect()
    })
}

const LANES: [u64; 5] = [0, 1, 3, 30, 31];

fn words(first: u32, n: u32) -> Vec<u64> {
    (0..n).map(|i| u64::from(first & !3) + 4 * u64::from(i)).collect()
}

#[test]
fn an_offset_from_anywhere_is_held_inside_the_zeros() {
    for step in [0x0900_0004, 0x8000_0000, 0xFFFF_FFF0, 0x0012_A000, 0x7FFF_FFFC] {
        for constant in [0, 20, 4092 - 12] {
            let expected = LANES.map(|lane| words((lane as u32).wrapping_mul(step).min(LAST) + constant as u32, 3));
            assert_eq!(reads(step, None, constant, Ty::V(Scalar::U32, 3), false), expected, "{step:#x} + {constant}");
        }
        // Too far for a field of a record, and below the offset: the whole sum is held.
        for constant in [4096, 70_000, -4] {
            let expected = LANES.map(|lane| words((lane as u32).wrapping_mul(step).wrapping_add_signed(constant).min(LAST), 1));
            assert_eq!(reads(step, None, constant, Ty::U32, false), expected, "{step:#x} + {constant}");
        }
    }
}

/// The two offsets of an access are added at 32 bits as the title's own sums are: past the end they name a small byte, and it is read.
#[test]
fn a_sum_that_wraps_reads_the_small_byte() {
    let step = 0x0900_0004;
    let more = 0u32.wrapping_sub(step);
    let expected = LANES.map(|lane| words((lane as u32).wrapping_mul(step).wrapping_add(more).min(LAST) + 8, 1));
    assert_eq!(expected[1], [8]);
    assert_eq!(reads(step, Some(more), 8, Ty::U32, false), expected);
}

/// The last lane's read ends on the last byte of the zeros and stays where it is; 4 bytes farther it is held.
#[test]
fn a_read_that_cannot_pass_the_zeros_is_left_alone() {
    let step = 1_217_600;
    let last = 31 * step;
    assert!(last > LAST && u64::from(last) + 3132 + 4 == ROOT_VIEW_TAIL);
    assert_eq!(reads(step, None, 3132, Ty::U32, false)[4], words(last + 3132, 1));
    assert_eq!(reads(step, None, 3136, Ty::U32, false)[4], words(LAST + 3136, 1));
    assert_eq!(reads(step, None, 3136, Ty::U32, false)[3], words(30 * step + 3136, 1));
}

/// A held offset is on 4 bytes, so a byte or half word is cut from the word it names.
#[test]
fn bytes_are_held_too() {
    for constant in [0, 3, 6] {
        let expected = LANES.map(|lane| words((lane as u32).wrapping_mul(0x0900_0001).min(LAST) + constant as u32, 1));
        assert_eq!(reads(0x0900_0001, None, constant, Ty::U32, true), expected, "+ {constant}");
    }
}

/// Both halves of a wide wave are held, each at its own lane's offset.
#[test]
fn both_halves_are_held() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let step = 0x0100_0004;
    let offset = far(&mut b, step);
    let view_of = root(&mut b);
    let word = load(&mut b, view_of, Ty::U32, 8, |a| a.address = Address::Offset { index: None, offset: Some(offset), soffset: None, constant: 8 });
    store(&mut b, word, 0);
    let m = b.m;
    let records = lane_pairs_routed(m.values.clone(), |m, o, _| settle(m, o, 0));
    let world = World::of(&WORLD);
    for lane in [0, 1, 2, 3, 31] {
        let mut expected = [lane, lane + 32].map(|l| (ROOT, u64::from((l as u32).wrapping_mul(step).min(LAST) + 8))).to_vec();
        (expected.sort_unstable(), expected.dedup());
        let did = world.records(&records, lane);
        assert_eq!((did.reads, did.writes.len()), (expected, 2), "lane {lane}, output {OUT:?}");
    }
}

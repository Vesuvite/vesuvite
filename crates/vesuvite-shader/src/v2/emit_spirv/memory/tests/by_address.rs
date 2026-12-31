//! Constants of a literal entry at a fixed offset, read by the address the plan or the record in memory gives.
use super::super::super::super::wave::build::{Build, args, cmp_lt};
use super::world::{OUT, OUT_VIEW, Place, Shows, World, entry, load, made, plan, raw, settle, store};
use super::*;
use vesuvite_gpu_abi::push_plan::{Kind, What};

const PERSISTENT: Place = (Some(0), 7);
const TRANSIENT: Place = (Some(1), 5);

fn world(size: u32) -> World {
    let view = |at, address| (at, Shows::Memory { address, size, stride: 1 });
    World::of(&[OUT_VIEW, view(PERSISTENT, 0xF_2023_F210), view(TRANSIENT, 0x2134_5670)])
}

fn none(_: &mut Module, _: &mut V2Options, _: &mut RouteRequest) {}

fn vector(n: u8) -> Ty {
    if n == 1 { Ty::U32 } else { Ty::V(Scalar::U32, n) }
}

fn scalar(a: &mut MemAccess) {
    a.space = MemSpace::Scalar;
}

/// Inside the view, past its end, across a row, partly used: the view's words and zeros behind it, from no slot.
#[test]
fn constants_at_a_fixed_offset_come_from_the_address() {
    for (place, k_high) in [(PERSISTENT, 0), (TRANSIENT, 0), (PERSISTENT, 3), (TRANSIENT, 3)] {
        for n in [1u8, 2, 3, 4, 8, 16] {
            for constant in [0, 4, 12, 28, 240, 65_472] {
                let mut b = Build::cs(Width::W32, [32, 1, 1]);
                let view = entry(&mut b, place.0.unwrap(), place.1, ResourceType::Cbv);
                let words = load(&mut b, view, vector(n), constant, scalar);
                store(&mut b, words, 64);
                let records = made(b, k_high, none);
                let end = constant as u32 + 4 * u32::from(n);
                let what = if place == PERSISTENT { What::Check { end } } else { What::Constant { end } };
                let word = plan(&records).words.iter().find(|w| (Some(w.slot), u32::from(w.entry)) == place).unwrap();
                assert_eq!(word.what, what);
                for size in [16, 256, 65_536] {
                    let world = World { k_high, ..world(size) };
                    let new = world.records(&records, 3);
                    assert_eq!(new.writes, world.copied(place, constant as u64, n.into(), 64), "{place:?} x{n} at {constant} of {size}");
                    if end <= size {
                        let reads = world.read_by_rows(place, constant as u64, n.into());
                        assert_eq!((new.by_address, new.reads), (vec![place], reads), "x{n} at {constant}: rows");
                    }
                }
            }
        }
    }
}

/// Words nobody uses are neither loaded nor asked of the host.
#[test]
fn a_row_used_in_part_gives_the_words_that_are_used() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let view = entry(&mut b, 1, TRANSIENT.1, ResourceType::Cbv);
    let words = load(&mut b, view, vector(8), 32, scalar);
    for (k, index) in [1u8, 2].into_iter().enumerate() {
        let word = b.value(0, Ty::U32, Op::Extract { value: words, index });
        store(&mut b, word, 4 * k as i32);
    }
    let records = made(b, 0, none);
    let words = &plan(&records).words;
    assert!(words.iter().any(|w| w.what == What::Constant { end: 44 }), "{words:?}");
    for size in [256, 48, 32] {
        let world = world(size);
        assert_eq!(world.records(&records, 0).writes, world.copied(TRANSIENT, 36, 2, 0), "{size}");
    }
}

/// The load itself runs in every lane; the ones its predicate leaves out get zero, as if they had not loaded.
#[test]
fn a_lane_left_out_reads_zero() {
    for by_mask in [false, true] {
        for space in [MemSpace::Buffer, MemSpace::Scalar] {
            if by_mask && space == MemSpace::Scalar {
                continue; // It loads for the wave, whatever the mask.
            }
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let sixteen = b.value(0, Ty::U32, Op::Bits(16));
            let low = b.value(0, Ty::BOOL, cmp_lt(lane, sixteen));
            let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[low])));
            let view = entry(&mut b, 1, TRANSIENT.1, ResourceType::Cbv);
            let words = load(&mut b, view, vector(4), 16, |a| {
                a.space = space;
                if by_mask { a.lanes = ExecMask(mask) } else { a.guard = Some(low) }
            });
            store(&mut b, words, 0);
            let records = made(b, 0, |_, _, r| r.convergence = Convergence::Maximal);
            for lane in [3, 20] {
                let world = world(256);
                let new = world.records(&records, lane);
                let words = if lane == 20 { [0, 4, 8, 12].map(|at| (OUT, at, 0)).to_vec() } else { world.copied(TRANSIENT, 16, 4, 0) };
                assert_eq!(new.writes, words, "lane {lane}, by a mask: {by_mask}");
                assert_eq!(new.by_address, [TRANSIENT], "read whether it is used or not");
            }
        }
    }
}

/// No address for what the host cannot check or what may start off 16 bytes: a guessed kind, an offset worked out by the
/// shader, one past 64 KiB, a view chosen from two.
#[test]
fn other_constants_keep_their_descriptor() {
    type Edit = fn(&mut MemAccess, ValueId);
    let guessed: Edit = |a, _| a.flags.inferred_kind = true;
    let computed: Edit = |a, lane| a.address = Address::Offset { index: None, offset: Some(lane), soffset: None, constant: 0 };
    let far: Edit = |a, _| a.address = Address::Offset { index: None, offset: None, soffset: None, constant: 65_536 };
    let across: Edit = |a, _| a.address = Address::Offset { index: None, offset: None, soffset: None, constant: 65_528 };
    let as_is: Edit = |_, _| {};
    for (name, edit, chosen) in [("guessed", guessed, false), ("computed", computed, false), ("far", far, false), ("across", across, false), ("chosen", as_is, true)] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let sixteen = b.value(0, Ty::U32, Op::Bits(16));
        let mut view = entry(&mut b, 1, TRANSIENT.1, ResourceType::Cbv);
        if chosen {
            let other = entry(&mut b, 0, PERSISTENT.1, ResourceType::Cbv);
            let low = b.value(0, Ty::BOOL, cmp_lt(lane, sixteen));
            view = b.value(0, Ty::Desc(DescKind::Buffer), Op::Select { condition: low, yes: view, no: other });
        }
        let words = load(&mut b, view, vector(4), 32, |a| edit(a, lane));
        store(&mut b, words, 0);
        let records = made(b, 0, none);
        assert!(plan(&records).words.iter().all(|w| w.what.kind() == Kind::Slot), "{name}: {:?}", plan(&records).words);
        for lane in [8, 24] {
            let world = world(65_536);
            let new = world.records(&records, lane);
            let (place, byte) = match name {
                "computed" => (TRANSIENT, lane & !3),
                "far" => (TRANSIENT, 65_536),
                "across" => (TRANSIENT, 65_528),
                "chosen" if lane == 24 => (PERSISTENT, 32),
                _ => (TRANSIENT, 32),
            };
            assert_eq!(new.writes, world.copied(place, byte, 4, 0), "{name}, lane {lane}");
            assert!(new.by_address.is_empty() && new.reads.iter().all(|r| r.0 == place), "{name}, lane {lane}: {new:?}");
        }
    }
}

/// The number of an image is no size and its record names the zeros: read as constants it is a null view.
#[test]
fn an_image_or_nothing_in_an_entry_of_constants_reads_as_zeros() {
    for place in [PERSISTENT, TRANSIENT] {
        for image in [true, false] {
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let view = entry(&mut b, place.0.unwrap(), place.1, ResourceType::Cbv);
            let words = load(&mut b, view, vector(4), 48, scalar);
            store(&mut b, words, 0);
            let records = made(b, 0, none);
            let mut views = vec![OUT_VIEW];
            views.extend(image.then_some((place, Shows::Image)));
            let new = World::of(&views).records(&records, 0);
            assert_eq!(new.writes, [0, 4, 8, 12].map(|byte| (OUT, byte, 0)), "{place:?}, image: {image}");
        }
    }
}

/// Whole-wave loads of a shader run as lane pairs, whose emission is checked against its schedule.
#[test]
fn lane_pairs_read_constants_by_address() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let view = entry(&mut b, 1, TRANSIENT.1, ResourceType::Cbv);
    let wide = load(&mut b, view, vector(4), 16, scalar);
    let one = load(&mut b, view, vector(1), 64, scalar);
    let each = load(&mut b, view, vector(4), 32, |_| {});
    store(&mut b, wide, 0);
    store(&mut b, one, 16);
    store(&mut b, each, 32);
    let m = b.m;
    let records = lane_pairs_routed(m.values, |m, o, _| settle(m, o, 0));
    let kinds: Vec<Kind> = plan(&records).words.iter().filter(|w| w.entry == 5).map(|w| w.what.kind()).collect();
    assert_eq!(kinds, [Kind::Slot, Kind::Constant], "a pair's own loads keep the descriptor");
    for lane in [0, 31] {
        let world = world(256);
        let new = world.records(&records, lane);
        let half = [world.copied(TRANSIENT, 16, 4, 0), world.copied(TRANSIENT, 64, 1, 16), world.copied(TRANSIENT, 32, 4, 32)].concat();
        // Both guest lanes of the pair store to the same bytes.
        let mut writes = [half.clone(), half].concat();
        let mut did = new.writes;
        (did.sort_unstable(), writes.sort_unstable());
        let reads = [world.read_by_rows(TRANSIENT, 16, 4), world.read(TRANSIENT, 32, 4), world.read_by_rows(TRANSIENT, 64, 1)].concat();
        assert_eq!((did, new.reads), (writes, reads), "lane {lane}");
    }
}

/// Half words and bytes, wherever they lie in their dword.
#[test]
fn parts_of_a_dword_are_cut_out() {
    for (ty, byte) in [(Ty::U16, false), (Ty::U32, true)] {
        for constant in [32, 33, 34, 35] {
            if !byte && constant % 2 == 1 {
                continue;
            }
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let view = entry(&mut b, 1, TRANSIENT.1, ResourceType::Cbv);
            let got = b.effect(0, |after| raw(after, MemOp::Load, view, constant, &[], Some(ty), |a| a.flags.byte = byte));
            let got = b.value(0, ty, Op::Loaded(EffectId(got)));
            let word = if byte {
                got
            } else {
                let pair = b.value(0, Ty::U16X2, Op::Compose(vec![got, got]));
                b.value(0, Ty::U32, Op::Bitcast(pair))
            };
            store(&mut b, word, 0);
            let records = made(b, 0, none);
            let world = world(256);
            let new = world.records(&records, 0);
            let part = world.word(TRANSIENT, 32) >> (8 * (constant - 32));
            let word = if byte { part & 0xff } else { (part & 0xffff) * 0x1_0001 };
            assert_eq!((new.writes, new.by_address), (vec![(OUT, 0, word)], vec![TRANSIENT]), "{ty:?} at {constant}");
        }
    }
}

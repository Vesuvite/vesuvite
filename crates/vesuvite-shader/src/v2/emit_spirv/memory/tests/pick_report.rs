//! The check of picks: which lanes report which place, and that the shader does the same beside it.
use super::super::super::super::wave::build::{Build, args, cmp_lt};
use super::super::super::Emitter;
use super::world::{Did, OUT, OUT_VIEW, Place, Shows, World, entry, load, plan, raw, settle, store};
use super::*;
use vesuvite_gpu_abi::interface::VIEW_HEAP_PLACES;
use vesuvite_gpu_abi::pick_report::{AT, FIRST_PAST, HASH, LAST, TIMES};

/// What a run of a program without a name reports before it does anything.
const RAN: [(u64, u32); 2] = [(AT as u64 + HASH as u64, 0), (AT as u64 + HASH as u64 + 1, 0)];

fn behind(index: u32) -> [(u64, u32); 2] {
    [(u64::from(AT + TIMES), 1), (u64::from(AT + LAST), index)]
}

/// The module of `b` under records, without the check and with it.
fn checked(b: Build, edit: impl Fn(&mut RouteRequest)) -> [WavePlan; 2] {
    let m = b.m;
    [false, true].map(|check| {
        compute_with(m.values.clone(), |into, o, r| {
            (into.blocks, into.regions) = (m.blocks.clone(), m.regions.clone());
            settle(into, o, 0);
            o.check_picks = check;
            edit(r);
        })
    })
}

/// What lane `lane` reports, after it did the same with the check as without.
fn reported(plans: &[WavePlan; 2], world: &World, lane: u64) -> Vec<(u64, u32)> {
    let [without, with]: [Did; 2] = [0, 1].map(|k| world.records(&plans[k], lane));
    assert_eq!((&with.reads, &with.writes), (&without.reads, &without.writes), "lane {lane}");
    assert_eq!(without.reported, []);
    with.reported
}

fn numbers(b: &mut Build, of: [u32; 2]) -> [ValueId; 2] {
    of.map(|k| b.value(0, Ty::U32, Op::Bits(k.into())))
}

fn lane(b: &mut Build) -> ValueId {
    b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)))
}

fn pick(b: &mut Build, index: ValueId) -> ValueId {
    b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Heap { index, kind: ResourceType::Srv }))
}

fn view(at: Place) -> (Place, Shows) {
    (at, Shows::Memory { address: 0x2200_0000 + 0x1000 * u64::from(at.1), size: 256, stride: 4 })
}

/// Lane `l` reads the view at place `first` + `l`.
fn picking(first: u32) -> [WavePlan; 2] {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let (l, [k, _]) = (lane(&mut b), numbers(&mut b, [first, 0]));
    let index = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l, k])));
    let picked = pick(&mut b, index);
    let word = load(&mut b, picked, Ty::U32, 8, |_| {});
    store(&mut b, word, 0);
    checked(b, |_| {})
}

#[test]
fn a_lane_reports_the_place_it_picked_behind_the_pool() {
    let plans = picking(FIRST_PAST - 4);
    let views: Vec<_> = [OUT_VIEW].into_iter().chain((0..32).map(|l| view((None, FIRST_PAST - 4 + l)))).collect();
    let world = World::of(&views);
    for lane in [0, 3] {
        assert_eq!(reported(&plans, &world, lane), RAN, "inside the pool");
    }
    for lane in [4, 31] {
        assert_eq!(reported(&plans, &world, lane), [RAN, behind(FIRST_PAST - 4 + lane as u32)].concat());
    }
}

/// The entry's lanes may stand behind its first effect, and behind others: the lifter puts them where they are first read.
#[test]
fn the_entrys_lanes_may_stand_behind_its_first_effect() {
    let views: Vec<_> = [OUT_VIEW].into_iter().chain((0..32).map(|l| view((None, FIRST_PAST - 4 + l)))).collect();
    let world = World::of(&views);
    for behind_effect in [false, true] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let (l, [k, _]) = (lane(&mut b), numbers(&mut b, [FIRST_PAST - 4, 0]));
        let index = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l, k])));
        let picked = pick(&mut b, index);
        if behind_effect {
            let entry = &mut b.m.blocks[0].instructions;
            assert_eq!(entry.remove(0), ValueId(0));
            entry.push(ValueId(0));
        }
        let word = load(&mut b, picked, Ty::U32, 8, |_| {});
        store(&mut b, word, 0);
        b.m.verify().unwrap();
        let plans = checked(b, |_| {});
        assert_eq!(reported(&plans, &world, 3), RAN, "behind the effect: {behind_effect}");
        assert_eq!(reported(&plans, &world, 9), [RAN, behind(FIRST_PAST + 5)].concat(), "behind the effect: {behind_effect}");
    }
}

/// Such a pick reads the null record; the report has the place the shader asked for.
#[test]
fn a_place_outside_the_heap_is_reported_as_it_was_asked_for() {
    for first in [VIEW_HEAP_PLACES - 1, 0xFFFF_FF00] {
        let plans = picking(first);
        assert_eq!(reported(&plans, &World::of(&[OUT_VIEW]), 7), [RAN, behind(first.wrapping_add(7))].concat());
    }
}

#[test]
fn a_literal_place_is_checked_as_well() {
    for (place, reports) in [(FIRST_PAST - 1, false), (FIRST_PAST, true)] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let [k, _] = numbers(&mut b, [place, 0]);
        let picked = pick(&mut b, k);
        let word = load(&mut b, picked, Ty::U32, 0, |_| {});
        store(&mut b, word, 0);
        let got = reported(&checked(b, |_| {}), &World::of(&[OUT_VIEW, view((None, place))]), 0);
        assert_eq!(got, if reports { [RAN, behind(place)].concat() } else { RAN.to_vec() });
    }
}

/// The index of a lane that does not read may be anything.
#[test]
fn a_lane_left_out_reports_nothing() {
    for by_mask in [false, true] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let (l, [k, half]) = (lane(&mut b), numbers(&mut b, [FIRST_PAST, 16]));
        let low = b.value(0, Ty::BOOL, cmp_lt(l, half));
        let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[low])));
        let picked = pick(&mut b, k);
        let word = load(&mut b, picked, Ty::U32, 0, |a| if by_mask { a.lanes = ExecMask(mask) } else { a.guard = Some(low) });
        store(&mut b, word, 0);
        let plans = checked(b, |r| r.convergence = Convergence::Maximal);
        let world = World::of(&[OUT_VIEW, view((None, FIRST_PAST))]);
        assert_eq!(reported(&plans, &world, 3), [RAN, behind(FIRST_PAST)].concat(), "by a mask: {by_mask}");
        assert_eq!(reported(&plans, &world, 20), RAN, "by a mask: {by_mask}");
    }
}

/// A view chosen from a table entry and a pick counts where the pick was taken; so does a store.
#[test]
fn a_chosen_view_reports_the_place_that_was_taken() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let (l, [k, half]) = (lane(&mut b), numbers(&mut b, [FIRST_PAST + 9, 16]));
    let low = b.value(0, Ty::BOOL, cmp_lt(l, half));
    let (table, picked) = (entry(&mut b, 1, 5, ResourceType::Uav), pick(&mut b, k));
    let chosen = b.value(0, Ty::Desc(DescKind::Buffer), Op::Select { condition: low, yes: table, no: picked });
    b.effect(0, |after| raw(after, MemOp::Store, chosen, 4, &[l], None, |_| {}));
    let word = load(&mut b, table, Ty::U32, 0, |_| {});
    store(&mut b, word, 0);
    let plans = checked(b, |_| {});
    let world = World::of(&[OUT_VIEW, view((Some(1), 5)), view((None, FIRST_PAST + 9))]);
    assert_eq!(reported(&plans, &world, 3), RAN);
    assert_eq!(reported(&plans, &world, 20), [RAN, behind(FIRST_PAST + 9)].concat());
    assert_eq!(plan(&plans[0]), plan(&plans[1]), "the report takes no push word");
}

/// Two picks in one lane count twice, in the order they are made.
#[test]
fn every_access_counts() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    for k in numbers(&mut b, [FIRST_PAST + 1, FIRST_PAST + 2]) {
        let picked = pick(&mut b, k);
        let word = load(&mut b, picked, Ty::U32, 0, |_| {});
        store(&mut b, word, 0);
    }
    let world = World::of(&[OUT_VIEW, view((None, FIRST_PAST + 1)), view((None, FIRST_PAST + 2))]);
    assert_eq!(reported(&checked(b, |_| {}), &world, 0), [RAN, behind(FIRST_PAST + 1), behind(FIRST_PAST + 2)].concat());
}

/// Each half of a pair has its own place.
#[test]
fn the_halves_of_a_pair_report_apart() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let (l, [k, two]) = (lane(&mut b), numbers(&mut b, [FIRST_PAST - 32, 2]));
    let index = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l, k])));
    let bytes = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[l, two])));
    let picked = pick(&mut b, index);
    let word = load(&mut b, picked, Ty::U32, 4, |_| {});
    let out = entry(&mut b, 1, OUT.1, ResourceType::Uav);
    let at = Address::Offset { index: None, offset: Some(bytes), soffset: None, constant: 0 };
    b.effect(0, |after| raw(after, MemOp::Store, out, 0, &[word], None, |a| a.address = at));
    let m = b.m;
    let plans = [false, true].map(|check| {
        lane_pairs_routed(m.values.clone(), |m, o, _| {
            settle(m, o, 0);
            o.check_picks = check;
        })
    });
    let views: Vec<_> = [OUT_VIEW].into_iter().chain((0..128).map(|l| view((None, FIRST_PAST - 32 + l)))).collect();
    // The invocation's upper half is guest lane 32 and up: the first place behind the pool.
    let got = reported(&plans, &World::of(&views), 5);
    assert_eq!(got, [RAN, behind(FIRST_PAST + 5)].concat());
}

/// A program without picks is the same with the check: it neither marks nor counts.
#[test]
fn a_program_that_picks_nothing_does_not_change() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let table = entry(&mut b, 1, 5, ResourceType::Srv);
    let word = load(&mut b, table, Ty::U32, 0, |_| {});
    store(&mut b, word, 0);
    let [without, with] = checked(b, |_| {}).map(|p| Emitter.encode(&p).unwrap().words);
    assert_eq!(without, with);
}

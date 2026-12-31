//! Lane masks, questions to the whole wave, and reads of one lane.
use super::*;
use crate::v2::wave::build::buffer_load;

fn view(k: &mut Kit) -> ValueId {
    let source = ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv };
    k.b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(source))
}

/// `x = noise; if any(M) { y = .. } ; x = select(M, y, x); store x`: a skipped region merged by its mask.
fn skipped(merge: bool) -> Module {
    let mut k = Kit::new(100);
    let x = k.noise(0, k.lane);
    let mask = k.some_lanes(0, k.lane);
    let ask = k.any(0, mask);
    let (arm, join) = k.arm(0, ask);
    let y = k.noise(arm, x);
    let out = k.meet(0, arm, join, y, x);
    let out = if merge { k.pick(join, mask, out, x) } else { out };
    k.keep(join, 0, out, k.all);
    k.done()
}

#[test]
fn a_skipped_region_may_leave_only_what_its_mask_picks() {
    accepted_apart(&skipped(true));
    refused(&skipped(false), Reason::WrongValueEscapes, &["operand"]);
}

/// 191ecaed at 0x3f88: `s_bcnt1; s_cbranch_scc0` with EXEC as it was. One blocked lane makes every lane run the filter.
#[test]
fn a_counted_mask_that_does_not_narrow_exec_asks_the_whole_wave() {
    let build = |narrowed: bool| {
        let mut k = Kit::new(64);
        let x = k.noise(0, k.lane);
        let blocked = k.some_lanes(0, k.lane);
        let zero = k.k(0);
        let count = k.b.value(0, Ty::U32, Op::Mask(MaskOp::Count, args(&[blocked])));
        let ask = k.b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, args(&[count, zero])));
        let (arm, join) = k.arm(0, ask);
        let y = k.noise(arm, x);
        let y = if narrowed { k.pick(arm, blocked, y, x) } else { y };
        let out = k.meet(0, arm, join, y, x);
        k.keep(join, 0, out, k.all);
        k.done()
    };
    accepted_apart(&build(true));
    refused(&build(false), Reason::WrongValueEscapes, &["operand"]);
}

#[test]
fn a_mask_is_followed_through_logic_and_refused_as_a_number() {
    let build = |number: bool| {
        let mut k = Kit::new(64);
        let (one, two) = (k.k(1000), k.k(2000));
        let (a, b) = (k.add(0, k.lane, one), k.add(0, k.lane, two));
        let (a, b) = (k.some_lanes(0, a), k.some_lanes(0, b));
        let both = k.mask(0, MaskOp::And, &[a, b]);
        let rest = k.mask(0, MaskOp::AndN2, &[a, both]);
        let last = k.mask(0, MaskOp::Xnor, &[rest, b]);
        let x = k.pick(0, last, one, two);
        k.keep(0, 0, x, rest);
        if number {
            let n = k.b.value(0, Ty::U32, Op::Mask(MaskOp::Count, args(&[both])));
            k.keep(0, 1, n, k.all);
        }
        k.done()
    };
    accepted(&build(false));
    refused(&build(true), Reason::MaskAsNumber, &["operand"]);
}

/// A vote's answer kept as a value is not the thread's.
#[test]
fn a_vote_is_no_value() {
    let mut k = Kit::new(64);
    let mask = k.some_lanes(0, k.lane);
    let condition = k.any(0, mask);
    let (yes, no) = (k.k(1), k.k(2));
    let x = k.b.value(0, Ty::U32, Op::Select { condition, yes, no });
    k.keep(0, 0, x, k.all);
    refused(&k.done(), Reason::WrongValueEscapes, &["operand"]);
}

/// The arm stores for lanes the vote does not name.
#[test]
fn a_store_in_a_skipped_region_has_to_stay_inside_its_mask() {
    let build = |inside: bool| {
        let mut k = Kit::new(100);
        let mask = k.some_lanes(0, k.lane);
        let ask = k.any(0, mask);
        let (arm, _) = k.arm(0, ask);
        k.keep(arm, 0, k.lane, if inside { mask } else { k.all });
        k.done()
    };
    accepted_apart(&build(true));
    refused(&build(false), Reason::EffectOutsideMask, &["missing"]);
}

/// A lane outside a buffer load's lanes reads 0, as if it had skipped the load; a scalar load has no lanes.
#[test]
fn only_a_load_with_lanes_gives_the_others_zero() {
    let build = |scalar: bool| {
        let mut k = Kit::new(64);
        let desc = view(&mut k);
        let zero = k.k(0);
        let mask = k.some_lanes(0, k.lane);
        let ask = k.any(0, mask);
        let (arm, join) = k.arm(0, ask);
        let load = k.b.effect(arm, |after| buffer_load(after, desc, zero, mask, scalar));
        let x = k.b.value(arm, Ty::U32, Op::Loaded(EffectId(load)));
        let out = k.meet(0, arm, join, x, zero);
        k.keep(join, 0, out, k.all);
        k.done()
    };
    accepted_apart(&build(false));
    refused(&build(true), Reason::WrongValueEscapes, &["operand"]);
}

/// `first(x)` inside the arm of a vote, `x` loaded by the lanes that ask.
fn read_first(equal: bool, everyone_keeps: bool) -> Module {
    let mut k = Kit::new(100);
    let desc = view(&mut k);
    let (zero, four) = (k.k(0), k.k(4));
    let mask = k.some_lanes(0, k.lane);
    let ask = k.any(0, mask);
    let (arm, join) = k.arm(0, ask);
    let own = k.int(arm, IntOp::Mul, &[k.lane, four]);
    let load = k.b.effect(arm, |after| buffer_load(after, desc, if equal { zero } else { own }, mask, false));
    let x = k.b.value(arm, Ty::U32, Op::Loaded(EffectId(load)));
    let lane = k.b.value(arm, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[mask])));
    let first = k.b.value(arm, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, lane])));
    let out = k.meet(0, arm, join, first, zero);
    k.keep(join, 0, out, if everyone_keeps { k.all } else { mask });
    k.done()
}

#[test]
fn a_first_lane_read_needs_equal_lanes_and_readers_among_them() {
    accepted_apart(&read_first(true, false));
    refused(&read_first(false, false), Reason::VaryingFirstLane, &["operand"]);
    refused(&read_first(true, true), Reason::WrongValueEscapes, &["operand"]);
}

/// What a read of the first lane gives leaves the arm: it is no value the lane had before.
#[test]
fn another_lanes_value_does_not_pass_for_the_threads_own() {
    let mut k = Kit::new(64);
    let x = k.noise(0, k.lane);
    let mask = k.some_lanes(0, k.lane);
    let ask = k.any(0, mask);
    let (arm, join) = k.arm(0, ask);
    let first = k.b.value(arm, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[x])));
    let out = k.meet(0, arm, join, first, x);
    k.keep(join, 0, out, k.all);
    refused(&k.done(), Reason::WrongValueEscapes, &["operand"]);
}

/// The first of all lanes tells the others through shared memory.
#[test]
fn a_first_lane_that_differs_tells_the_others() {
    for size in [64, 100, 192] {
        let mut k = Kit::new(size);
        let x = k.noise(0, k.lane);
        let first = k.b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[x])));
        let sum = k.add(0, first, k.lane);
        k.keep(0, 0, sum, k.all);
        let m = k.done();
        let (t, _) = accepted(&m);
        assert!(t.lds_bytes > m.lds_bytes);
        // Without its barrier the others read before it speaks.
        let mut open = t.clone();
        let barriers: Vec<ValueId> = (0..t.values.len() as u32).map(ValueId).filter(|v| matches!(&t.values[v.index()].op, Op::Io(io) if matches!(io.op, IoOp::Barrier { .. }))).collect();
        output_counts::drop_effects(&mut open, &barriers).unwrap();
        assert!(judge(&m, &open, SEEDS).unwrap().races > 0);
    }
}

#[test]
fn no_other_lane_may_be_read() {
    let build = |ops: &dyn Fn(&mut Kit, ValueId) -> ValueId| {
        let mut k = Kit::new(64);
        let x = k.noise(0, k.lane);
        let y = ops(&mut k, x);
        k.keep(0, 0, y, k.all);
        k.done()
    };
    // The pattern that swaps neighbours.
    let swap = build(&|k, x| k.b.value(0, Ty::U32, Op::Lane(LaneOp::Swizzle(1 << 10 | 31), args(&[x]))));
    refused(&swap, Reason::CrossLaneRead, &["operand"]);
    let fifth = build(&|k, x| {
        let five = k.k(5);
        k.b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, five])))
    });
    refused(&fifth, Reason::CrossLaneRead, &["operand"]);
    // Its own number is the one count of lanes a thread knows.
    let own = build(&|k, x| {
        let (low, high) = (k.b.value(0, Ty::Mask, Op::Bits(0xffff_ffff)), k.b.value(0, Ty::Mask, Op::Bits(0xffff_ffff << 32)));
        let zero = k.k(0);
        let n = k.b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: false }, args(&[low, zero])));
        let n = k.b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: true }, args(&[high, n])));
        k.add(0, x, n)
    });
    accepted(&own);
}

/// The scalar flag differs only by the path taken, so the thread takes another side of the next branch.
#[test]
fn a_flag_of_a_vote_decides_a_branch_only_for_the_lanes_that_voted() {
    enum Flag {
        Chosen,
        Phi,
        Compared,
    }
    let build = |how: Flag, voters: bool| {
        let mut k = Kit::new(64);
        let mask = k.some_lanes(0, k.lane);
        let ask = k.any(0, mask);
        let (arm, join) = k.arm(0, ask);
        let (yes, no) = (k.b.value(0, Ty::BOOL, Op::Bits(1)), k.b.value(0, Ty::BOOL, Op::Bits(0)));
        let set = match how {
            Flag::Chosen => k.b.value(join, Ty::BOOL, Op::Select { condition: ask, yes, no }),
            Flag::Phi => k.meet(0, arm, join, yes, no),
            Flag::Compared => {
                let (zero, one) = (k.k(0), k.k(1));
                let flag = k.meet(0, arm, join, one, zero);
                k.b.value(join, Ty::BOOL, cmp_eq(flag, one))
            }
        };
        let (second, _) = k.arm(join, set);
        k.keep(arm, 0, k.lane, mask);
        k.keep(second, 1, k.lane, if voters { mask } else { k.all });
        k.done()
    };
    accepted_apart(&build(Flag::Chosen, true));
    refused(&build(Flag::Chosen, false), Reason::EffectOutsideMask, &["missing"]);
    refused(&build(Flag::Compared, false), Reason::VoteShape, &["missing"]);
    // Sound, but the prover does not follow a flag back through a phi.
    let cautious = build(Flag::Phi, true);
    assert_eq!(refusals(&cautious), [Reason::EffectOutsideMask]);
    assert!(judge(&cautious, &forced(&cautious), SEEDS).unwrap().clean());
}

/// The lane set of an effect is as much a value as its data.
#[test]
fn a_wrong_lane_bit_may_drive_no_effect() {
    let mut k = Kit::new(64);
    let mask = k.some_lanes(0, k.lane);
    let ask = k.any(0, mask);
    let (arm, join) = k.arm(0, ask);
    let more = k.noise(arm, k.lane);
    let late = k.some_lanes(arm, more);
    let set = k.meet(0, arm, join, late, k.all);
    k.keep(join, 0, k.lane, set);
    refused(&k.done(), Reason::WrongValueEscapes, &["missing", "extra"]);
}

/// A scalar load reads its descriptor for every lane; the harm is in the fetch, so the referee has nothing to see here.
#[test]
fn a_wrong_descriptor_may_not_reach_a_load_without_lanes() {
    let mut k = Kit::new(64);
    let first = view(&mut k);
    let source = ResourceProvenance::Root { slot: 1, kind: crate::ResourceType::Srv };
    let second = k.b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(source));
    let zero = k.k(0);
    let mask = k.some_lanes(0, k.lane);
    let ask = k.any(0, mask);
    let (arm, join) = k.arm(0, ask);
    let desc = k.b.phi(join, Ty::Desc(DescKind::Buffer));
    let edge = crate::v2::wave::build::edge_id;
    k.b.m.values[desc.index()].op = Op::DescriptorPhi(vec![(edge(0, 1), DescriptorArm::Bound(first)), (edge(arm, 0), DescriptorArm::Bound(second))]);
    let load = k.b.effect(join, |after| buffer_load(after, desc, zero, mask, true));
    let x = k.b.value(join, Ty::U32, Op::Loaded(EffectId(load)));
    let x = k.pick(join, mask, x, zero);
    k.keep(join, 0, x, k.all);
    assert!(refusals(&k.done()).contains(&Reason::WrongValueEscapes));
}

/// Several accesses that wait for one bit go behind a branch the wave does not have.
#[test]
fn a_branch_around_idle_work_changes_nothing() {
    let mut k = Kit::new(100);
    let mask = k.some_lanes(0, k.lane);
    let mut x = k.lane;
    for row in 0..3 {
        x = k.noise(0, x);
        k.keep(0, row, x, mask);
    }
    let m = k.done();
    let t = accepted_apart(&m);
    assert!(t.blocks.len() > m.blocks.len(), "no branch was added");
}

/// `store x where a; more = a or noise; store y where a; store; store z where more`. A branch on `a` around the first two stores would leave the
/// other lanes without the noise, and the last store without them.
#[test]
fn a_lane_set_made_in_a_skipped_stretch_is_read_behind_it() {
    let mut k = Kit::new(64);
    let c = k.k(1000);
    let first = k.some_lanes(0, k.lane);
    let mut x = k.noise(0, k.lane);
    k.keep(0, 0, x, first);
    let other = k.add(0, x, c);
    let others = k.some_lanes(0, other);
    let more = k.mask(0, MaskOp::Or, &[others, first]);
    for row in 1..3 {
        x = k.noise(0, x);
        k.keep(0, row, x, first);
    }
    // Ends the stretch, so that the last lane set is made of the bit behind it.
    k.keep(0, 0, c, k.all);
    k.keep(0, 3, k.lane, more);
    accepted(&k.done());
}

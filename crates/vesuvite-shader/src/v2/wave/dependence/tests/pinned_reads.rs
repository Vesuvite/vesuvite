use super::*;

#[test]
fn pixel_first_lane_reads_of_masked_writes_take_the_written_arm() {
    let ok: Vec<(&str, Box<dyn Fn(&mut Build, ValueId, ValueId, ValueId) -> (ValueId, ValueId)>)> = vec![
        ("readfirstlane of the write mask", Box::new(|b, x, user, entry| {
            let m = helper_exec(b, x, user, entry);
            (masked(b, m, user, x), first_or(b, m, m, 32))
        })),
        ("first lane of a narrower mask", Box::new(|b, x, user, entry| {
            let m = helper_exec(b, x, user, entry);
            let gt = b.value(0, Ty::BOOL, cmp_lt(user, x));
            let more = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[gt])));
            let s = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m, more])));
            (masked(b, m, user, x), first_or(b, s, s, 32))
        })),
    ];
    for (name, make) in ok {
        let (m, read) = halves_read(HwStage::Ps, &*make);
        assert!(admitted(&m, read), "{name}: {:?}", Dependence::analyze(&m, Mode::Halves).obstacles);
        let pinned = Dependence::analyze(&m, Mode::Halves).pinned_reads(&m);
        assert!(pinned.reads.contains_key(&read), "{name}: emitted without a collective");
    }
    let refused: Vec<(&str, Box<dyn Fn(&mut Build, ValueId, ValueId, ValueId) -> (ValueId, ValueId)>)> = vec![
        ("lane-varying written arm", Box::new(|b, x, user, entry| {
            let m = helper_exec(b, x, user, entry);
            (masked(b, m, x, user), first_or(b, m, m, 0))
        })),
        ("read lane may sit outside the write", Box::new(|b, x, user, entry| {
            let m = helper_exec(b, x, user, entry);
            let gt = b.value(0, Ty::BOOL, cmp_lt(user, x));
            let more = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[gt])));
            let narrow = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[m, more])));
            (masked(b, narrow, user, x), first_or(b, m, m, 32))
        })),
        // F384: an empty `m` reads lane 0, which nothing proves runs or took the write.
        ("fallback lane 0 of a mask that may be empty", Box::new(|b, x, user, entry| {
            let m = helper_exec(b, x, user, entry);
            (masked(b, m, user, x), first_or(b, m, m, 0))
        })),
        // F384: an empty `m` reads lane 32, holding `FragCoord + 80`: neither known nor a bare unspecified input.
        ("pure op over the write", Box::new(|b, x, user, entry| {
            let m = helper_exec(b, x, user, entry);
            let w = masked(b, m, user, x);
            let k = b.value(0, Ty::U32, Op::Bits(80));
            (b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[w, k]))), first_or(b, m, m, 32))
        })),
    ];
    for (name, make) in refused {
        let (m, read) = halves_read(HwStage::Ps, &*make);
        assert!(!admitted(&m, read), "{name}");
    }
}

#[test]
fn pixel_ff1_reads_of_exec_bits_take_the_written_arm() {
    let (m, read) = halves_read(HwStage::Ps, &|b, x, user, entry| {
        let m = helper_exec(b, x, user, entry);
        let live = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[entry])));
        let bits = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[m])));
        let w = b.value(0, Ty::U64, Op::Int(IntOp::And, args(&[live, bits])));
        (masked(b, m, user, x), ff1_lane(b, 0, w))
    });
    assert!(admitted(&m, read), "{:?}", Dependence::analyze(&m, Mode::Halves).obstacles);
    let (m, read) = halves_read(HwStage::Ps, &|b, x, user, entry| {
        let m = helper_exec(b, x, user, entry);
        let quads = b.value(0, Ty::Mask, Op::Mask(MaskOp::Wqm, args(&[entry])));
        let w = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[quads])));
        (masked(b, m, user, x), ff1_lane(b, 0, w))
    });
    assert!(!admitted(&m, read), "a helper lane outside the write mask holds the old value");
}

#[test]
fn writelane_slots_read_back_their_uniform_scalar() {
    for (lane, ok) in [(3, true), (5, true), (4, false), (35, false)] {
        let (m, read) = halves_read(HwStage::Ps, &|b, x, user, _| {
            let other = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
            let (k3, k5) = (b.value(0, Ty::U32, Op::Bits(3)), b.value(0, Ty::U32, Op::Bits(5)));
            let w5 = b.value(0, Ty::U32, Op::Lane(LaneOp::Write, args(&[other, k5, x])));
            let w3 = b.value(0, Ty::U32, Op::Lane(LaneOp::Write, args(&[user, k3, w5])));
            (w3, b.value(0, Ty::U32, Op::Bits(lane)))
        });
        assert_eq!(admitted(&m, read), ok, "lane {lane}");
    }
}

#[test]
fn vertex_halves_broadcast_any_uniform_lane() {
    let make = |_: &mut Build, x: ValueId, user: ValueId, _| (x, user);
    let (m, read) = halves_read(HwStage::Vs, &make);
    assert!(admitted(&m, read), "vertices have no helpers");
    let (m, read) = halves_read(HwStage::Ps, &make);
    assert!(!admitted(&m, read), "a pixel's arbitrary lane may be a helper");
}

#[test]
fn pixel_reads_of_the_first_covered_lane_broadcast_unless_a_kill_precedes() {
    for kill_first in [None, Some(true), Some(false)] {
        let mut b = Build::ps(Width::W64);
        let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let kill = |b: &mut Build| {
            b.effect(0, |after| {
                Op::Io(Box::new(IoAccess { after, op: IoOp::Kill { condition: None }, lanes: ExecMask(ValueId(0)), guard: None }))
            })
        };
        if kill_first == Some(true) {
            kill(&mut b);
        }
        let lt = b.value(0, Ty::BOOL, cmp_lt(x, user));
        let done = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
        let s = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[ValueId(0), done])));
        let lane = first_or(&mut b, s, s, 32);
        let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, lane])));
        let zero_lane = first_or(&mut b, s, s, 0);
        let at_zero = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, zero_lane])));
        b.effect(0, |after| export(after, read));
        if kill_first == Some(false) {
            kill(&mut b);
        }
        b.m.verify().unwrap();
        assert_eq!(pinned_read(&b.m, at_zero), None, "F384: an empty set's fallback lane 0 need not run");
        let p = pinned_read(&b.m, read).unwrap();
        assert_eq!(covered_read(&b.m, read, p), kill_first != Some(true), "kill first {kill_first:?}");
        if kill_first.is_none() {
            assert!(admitted(&b.m, read));
        }
    }
}

#[test]
fn pixel_first_active_reads_refuse_once_a_kill_may_have_demoted_the_lane() {
    for kill_first in [false, true] {
        let mut b = Build::ps(Width::W64);
        let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        if kill_first {
            b.effect(0, |after| {
                Op::Io(Box::new(IoAccess { after, op: IoOp::Kill { condition: None }, lanes: ExecMask(ValueId(0)), guard: None }))
            });
        }
        let lt = b.value(0, Ty::BOOL, cmp_lt(x, user));
        let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
        let s = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
        let lane = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[s])));
        let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, lane])));
        let own = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[ValueId(0)])));
        let first = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, own])));
        b.effect(0, |after| export(after, read));
        b.effect(0, |after| export(after, first));
        b.m.verify().unwrap();
        let firsts = first_active_reads(&b.m, Mode::Halves);
        assert_eq!(firsts[first.index()], !kill_first, "kill first {kill_first}");
        assert!(!firsts[read.index()], "F384: a narrowing of EXEC may be empty, so it is no first-active read");
        assert_eq!(admitted(&b.m, read), !kill_first, "kill first {kill_first}");
    }
}

/// `ReadLane(min(v, row_mirror(v)), 32)` of the whole-wave `v = live & all ? x : identity`.
fn wwm_min_read(live_from_entry: bool) -> (Module, ValueId) {
    halves_read(HwStage::Ps, &|b, x, user, entry| {
        let all = b.value(0, Ty::Mask, Op::Bits(u64::MAX));
        let live = if live_from_entry {
            entry
        } else {
            let lt = b.value(0, Ty::BOOL, cmp_lt(x, user));
            b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])))
        };
        let on = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[live, all])));
        let identity = b.value(0, Ty::U32, Op::Bits(u64::from(u32::MAX)));
        let v = masked(b, on, x, identity);
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let mirror = LaneOp::Dpp { ctrl: DppCtrl::RowMirror, row_mask: 15, bank_mask: 15, bound_ctrl: true, fetch_inactive: true };
        let mirrored = b.value(0, Ty::U32, Op::Lane(mirror, args(&[v, zero])));
        let min = b.value(0, Ty::U32, Op::Int(IntOp::Min { signed: false }, args(&[v, mirrored])));
        (min, b.value(0, Ty::U32, Op::Bits(32)))
    })
}

#[test]
fn never_launched_lanes_read_the_whole_wave_identity() {
    let (m, read) = wwm_min_read(true);
    assert_eq!(unlaunched_read(&m, read), Some(u64::from(u32::MAX)));
    assert!(admitted(&m, read));
    let (m, read) = wwm_min_read(false);
    assert_eq!(unlaunched_read(&m, read), None, "a ballot of lane data says nothing about lanes 32..63");
    assert!(!admitted(&m, read));
}

/// How db07's lane-32 guard word is built from `live` and a user word `w`.
#[derive(Clone, Copy, Debug)]
enum GuardWord {
    /// `s_and_b64(w, live)`.
    And,
    /// `s_or_b64(w, live)`: lanes 32..63 follow `w`.
    Or,
    /// `live` rebuilt from its 32-bit halves (a waterfall EXEC).
    Halves,
    /// The halves composed crossed: lanes 32..63 follow the low half.
    Crossed,
}

/// db07 @0x6a10: `v_cndmask(identity, x, s_cselect(c, word, 0))` then `v_readlane 32`.
fn lane_word_guarded_read(shape: GuardWord) -> (Module, ValueId) {
    halves_read(HwStage::Ps, &|b, x, user, entry| {
        let lt = b.value(0, Ty::BOOL, cmp_lt(x, user));
        let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
        let live = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[entry, ballot])));
        let compose = |b: &mut Build, lo: ValueId, hi: ValueId| {
            let pair = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![lo, hi]));
            b.value(0, Ty::U64, Op::Bitcast(pair))
        };
        let word = match shape {
            GuardWord::And | GuardWord::Or => {
                let bits = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[live])));
                let w = compose(b, user, user);
                let op = if matches!(shape, GuardWord::Or) { IntOp::Or } else { IntOp::And };
                b.value(0, Ty::U64, Op::Int(op, args(&[w, bits])))
            }
            GuardWord::Halves | GuardWord::Crossed => {
                let lo = b.value(0, Ty::U32, Op::Mask(MaskOp::Half { high: false }, args(&[live])));
                let hi = b.value(0, Ty::U32, Op::Mask(MaskOp::Half { high: true }, args(&[live])));
                if matches!(shape, GuardWord::Crossed) { compose(b, hi, lo) } else { compose(b, lo, hi) }
            }
        };
        let picked = b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[word])));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let c = b.value(0, Ty::BOOL, cmp_eq(user, zero));
        let none = b.value(0, Ty::Mask, Op::Bits(0));
        let on = b.value(0, Ty::Mask, Op::Select { condition: c, yes: picked, no: none });
        let identity = b.value(0, Ty::U32, Op::Bits(u64::from(u32::MAX)));
        (masked(b, on, x, identity), b.value(0, Ty::U32, Op::Bits(32)))
    })
}

#[test]
fn never_launched_lanes_see_through_lane_words_and_mask_selects() {
    for (shape, want) in [
        (GuardWord::And, Some(u64::from(u32::MAX))),
        (GuardWord::Halves, Some(u64::from(u32::MAX))),
        (GuardWord::Or, None),
        (GuardWord::Crossed, None),
    ] {
        let (m, read) = lane_word_guarded_read(shape);
        assert_eq!(unlaunched_read(&m, read), want, "{shape:?}");
    }
}

#[test]
fn wwm_pixel_butterflies_are_wave_reductions_of_their_identity_padded_base() {
    let umin = IntOp::Min { signed: false };
    for (op, identity) in [
        (umin, u64::from(u32::MAX)),
        (IntOp::Max { signed: false }, 0),
        (IntOp::Min { signed: true }, 0x7FFF_FFFF),
        (IntOp::Max { signed: true }, 0x8000_0000),
        (IntOp::And, u64::from(u32::MAX)),
        (IntOp::Or, 0),
    ] {
        let (m, root, read) = wwm_reduction(op, identity, true, &E5A6_STEPS);
        let r = pixel_reductions(&m);
        assert!(r.contains_key(&read), "{op:?}: the lane read of the root is the root");
        assert_eq!(r[&root].op, op);
        let Op::Select { no, .. } = m.values[r[&root].base.index()].op else { panic!("{op:?}") };
        assert_eq!(bits_of(&m, no), Some(identity));
    }
}

#[test]
fn zero_where_unlaunched_needs_a_launched_lane_bit_and_a_zero_fallback() {
    use crate::v2::wave::build::*;
    let mut b = Build::ps(Width::W32);
    let x = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let (zero, five) = (b.value(0, Ty::U32, Op::Bits(0)), b.value(0, Ty::U32, Op::Bits(5)));
    let all = b.value(0, Ty::Mask, Op::Bits(u64::from(u32::MAX)));
    let wwm = b.value(0, Ty::Mask, Op::Mask(MaskOp::Or, args(&[ValueId(0), all])));
    let gated = |b: &mut Build, mask: ValueId, no: ValueId| {
        let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mask])));
        b.value(0, Ty::U32, Op::Select { condition: bit, yes: x, no })
    };
    let entry = gated(&mut b, ValueId(0), zero);
    let under_wwm = gated(&mut b, wwm, zero);
    let padded = gated(&mut b, ValueId(0), five);
    assert!(zero_where_unlaunched(&b.m, entry), "active_source under the entry EXEC");
    assert!(!zero_where_unlaunched(&b.m, under_wwm), "a WWM EXEC runs unlaunched lanes");
    assert!(!zero_where_unlaunched(&b.m, padded), "an unlaunched lane holds 5");
    assert!(!zero_where_unlaunched(&b.m, x), "a raw value");
}

#[test]
fn wwm_pixel_reductions_refuse_unproven_padding_or_coverage() {
    let umin = IntOp::Min { signed: false };
    let none = |op, identity, launched, steps: &[WwmStep]| pixel_reductions(&wwm_reduction(op, identity, launched, steps).0).is_empty();
    assert!(none(umin, 0, true, &E5A6_STEPS), "inactive lanes must hold the identity");
    assert!(none(umin, u64::from(u32::MAX), false, &E5A6_STEPS), "a mask naming unlaunched lanes adds their data");
    assert!(none(umin, u64::from(u32::MAX), true, &[E5A6_STEPS[0], E5A6_STEPS[1], E5A6_STEPS[3], E5A6_STEPS[4]]), "lanes 4..7 of each row are never read");
    let mirror = [E5A6_STEPS[0], E5A6_STEPS[0], E5A6_STEPS[1], E5A6_STEPS[2], E5A6_STEPS[3], E5A6_STEPS[4]];
    assert!(!none(umin, u64::from(u32::MAX), true, &mirror), "an idempotent op may combine a lane twice");
    assert!(none(IntOp::Add, 0, true, &mirror), "a sum must combine every lane exactly once");
    assert!(!none(IntOp::Add, 0, true, &E5A6_STEPS), "the butterfly sums every lane once");
    assert!(!none(IntOp::Xor, 0, true, &E5A6_STEPS));
}

/// The (lanes reduced, reader lanes) clusters of `x`, sorted.
fn clusters(r: &FxMap<ValueId, PixelReduction>, x: ValueId) -> Option<Vec<(u64, u64)>> {
    let mut c: Vec<_> = r.get(&x)?.clusters.iter().map(|k| (k.cluster, k.readers)).collect();
    c.sort_unstable();
    Some(c)
}

/// 6de6ec7466c3ad43 @0x690c: the `permlanex16` partial escapes the chain, so it is a reduction of the other row.
#[test]
fn escaping_wwm_partials_are_cluster_reductions() {
    use crate::v2::wave::build::*;
    let (lo, hi) = (0xFFFFu64, 0xFFFF_0000u64);
    let escape = |steps: &[WwmStep], at: usize| {
        let (mut b, chain, root) = wwm_chain(Width::W32, IntOp::Or, 0, true, steps);
        let addr = b.value(0, Ty::S(Scalar::U64), Op::Bits(0x1000));
        b.effect(0, |after| global_store(after, addr, chain[at].0));
        b.effect(0, |after| export(after, root));
        b.m.verify().unwrap();
        (b.m, chain, root)
    };
    let (m, chain, root) = escape(&E5A6_STEPS, 4);
    let r = pixel_reductions(&m);
    assert!(r.contains_key(&chain[4].0), "the permlanex16 partial");
    assert_eq!(clusters(&r, chain[4].0), Some(vec![(lo, hi), (hi, lo)]), "each row reads the other row's reduction");
    assert_eq!(clusters(&r, chain[3].1), Some(vec![(lo, lo), (hi, hi)]), "the mirror step reduces each row");
    assert_eq!(clusters(&r, chain[3].0).map(|c| c.len()), Some(4), "the mirrored 8-lane groups");
    assert_eq!(clusters(&r, root), Some(vec![(lo | hi, lo | hi)]));
    assert!(!r.contains_key(&chain[0].0) && !r.contains_key(&chain[1].1), "pairs and quads exceed four clusters");
    let skip = [E5A6_STEPS[0], E5A6_STEPS[1], E5A6_STEPS[3], E5A6_STEPS[4]];
    assert!(pixel_reductions(&escape(&skip, 3).0).is_empty(), "lanes 4..7 of each row are never read");
}

/// c1840293b985a2a6: a Wave64 vertex wave's WWM butterflies reduce each half; the `permlanex16` old arm (`PrimitiveId`) is never selected.
#[test]
fn wave64_vertex_wwm_butterflies_are_half_reductions() {
    let (lo, hi) = (u64::from(u32::MAX), u64::from(u32::MAX) << 32);
    let (b, chain, root) = wwm_chain_in(HwStage::Vs, Width::W64, IntOp::Or, 0, true, &E5A6_STEPS);
    let r = pixel_reductions(&b.m);
    assert_eq!(clusters(&r, root), Some(vec![(lo, lo), (hi, hi)]));
    assert!(r.contains_key(&chain[4].0), "the permlanex16 partial");
    let (b, _, root) = wwm_chain_in(HwStage::Vs, Width::W64, IntOp::Or, 0, false, &E5A6_STEPS);
    assert!(!pixel_reductions(&b.m).contains_key(&root), "a mask naming unlaunched lanes adds their data");
    let (b, _, root) = wwm_chain_in(HwStage::Cs, Width::W64, IntOp::Or, 0, true, &E5A6_STEPS);
    assert!(!pixel_reductions(&b.m).contains_key(&root), "compute guest branches need not be wave-uniform on the host");
}

#[test]
fn a_readlane_of_a_row_scan_total_is_a_single_cluster_reduction() {
    let (m, read) = readlane_scan(IntOp::Add, 0, 31);
    let r = lane_read_reduction(&m, read).expect("lane 31 holds the sum over lanes 0..32");
    assert_eq!((r.op, r.clusters.as_ref()), (IntOp::Add, &[PixelCluster { cluster: 0xFFFF_FFFF, readers: u64::MAX }][..]));
    let reads = unlaunched_reads(&m).unwrap_or_else(|e| panic!("{e:?}"));
    assert!(!reads.contains_key(&read), "the reduction lowers through `Reduce`, not a constant");
    for (op, padding, lane, why) in [
        (IntOp::Add, 0, 30, "lanes 0..31 are not an aligned cluster"),
        (IntOp::Min { signed: false }, u64::from(u32::MAX), 31, "a bound_ctrl zero is not the identity of Min"),
        (IntOp::Add, 7, 31, "unlaunched lanes hold 7, not the identity"),
    ] {
        let (m, read) = readlane_scan(op, padding, lane);
        assert_eq!(lane_read_reduction(&m, read), None, "{why}");
        assert!(unlaunched_reads(&m).is_err(), "{why}");
    }
}

/// 25328ea424d08c00 b14: a single-thread group's only launched lane runs every block the host runs, whatever its EXEC narrows to.
#[test]
fn a_single_thread_group_reduces_a_lane_read_under_a_narrowed_exec() {
    let (m, read) = readlane_scan_in([1, 1, 1], true, ExecForm::Direct, IntOp::Add, 0, 31);
    let r = lane_read_reduction(&m, read).expect("the only launched lane runs the narrowed block");
    assert_eq!((r.op, r.clusters.as_ref()), (IntOp::Add, &[PixelCluster { cluster: 0xFFFF_FFFF, readers: u64::MAX }][..]));
    assert!(!unlaunched_reads(&m).unwrap_or_else(|e| panic!("{e:?}")).contains_key(&read));
    let (m, read) = readlane_scan_in([2, 1, 1], false, ExecForm::Direct, IntOp::Add, 0, 31);
    assert!(lane_read_reduction(&m, read).is_some(), "an EntryExec block runs every launched lane of any group");
    for (size, padding, why) in [
        ([2, 1, 1], 0, "lane 1 may skip the narrowed block lane 0 runs"),
        ([1, 2, 1], 0, "a group's threads multiply across dimensions"),
        ([1, 1, 1], 7, "unlaunched lanes hold 7, not the identity"),
    ] {
        let (m, read) = readlane_scan_in(size, true, ExecForm::Direct, IntOp::Add, padding, 31);
        assert_eq!(lane_read_reduction(&m, read), None, "{why}");
        assert!(unlaunched_reads(&m).is_err(), "{why}");
    }
}

/// 25328ea424d08c00 b14: the `permlanex16` step's EXEC is the lifter's nine-view `exec_lo` write, whose lanes are still the constant `0xffff0000`.
#[test]
fn a_lane_read_reduction_sees_through_the_lifted_exec_lo_write() {
    let (m, read) = readlane_scan_in([1, 1, 1], true, ExecForm::Lifted, IntOp::Add, 0, 31);
    let r = lane_read_reduction(&m, read).expect("the lifted EXEC is the constant 0xffff0000ffff0000");
    assert_eq!((r.op, r.clusters.as_ref()), (IntOp::Add, &[PixelCluster { cluster: 0xFFFF_FFFF, readers: u64::MAX }][..]));
    assert!(!unlaunched_reads(&m).unwrap_or_else(|e| panic!("{e:?}")).contains_key(&read));
    for (form, padding, why) in [
        (ExecForm::LiftedUnknown, 0, "a user-SGPR row word is no constant lane mask"),
        (ExecForm::Lifted, 7, "unlaunched lanes hold 7, not the identity"),
    ] {
        let (m, read) = readlane_scan_in([1, 1, 1], true, form, IntOp::Add, padding, 31);
        assert_eq!(lane_read_reduction(&m, read), None, "{why}");
        assert!(unlaunched_reads(&m).is_err(), "{why}");
    }
}

#[test]
fn row_shifts_read_zero_outside_their_row() {
    for lane in 0..64 {
        let rl = lane & 15;
        let shr = if rl >= 3 { LaneSrc::Lane(lane - 3) } else { LaneSrc::Zero };
        let shl = if rl + 3 <= 15 { LaneSrc::Lane(lane + 3) } else { LaneSrc::Zero };
        assert_eq!(dpp_source(DppCtrl::RowShr(3), lane), Some(shr), "row_shr:3 lane {lane}");
        assert_eq!(dpp_source(DppCtrl::RowShl(3), lane), Some(shl), "row_shl:3 lane {lane}");
    }
    assert!(!dpp_valid(DppCtrl::RowShr(1)) && dpp_valid(DppCtrl::RowMirror), "a row shift leaves a lane unread");
}

/// 4536a8bd77616602 @0x36a4: a Wave64 pixel wave reduces each half, then joins them with `Read(x, 32)`, `Min` and `Read(_, 0)`.
#[test]
fn wave64_half_reductions_joined_by_lane_reads_are_wave_reductions() {
    use crate::v2::wave::build::*;
    let umin = IntOp::Min { signed: false };
    let (mut b, _, half) = wwm_chain(Width::W64, umin, u64::from(u32::MAX), true, &E5A6_STEPS);
    let (k32, zero) = (b.value(0, Ty::U32, Op::Bits(32)), b.value(0, Ty::U32, Op::Bits(0)));
    let high = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[half, k32])));
    let min = b.value(0, Ty::U32, Op::Int(umin, args(&[high, half])));
    let root = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[min, zero])));
    b.effect(0, |after| export(after, root));
    b.m.verify().unwrap();
    let r = pixel_reductions(&b.m);
    let (lo, hi) = (u64::from(u32::MAX), u64::from(u32::MAX) << 32);
    assert!(r.contains_key(&root), "the joined root");
    assert_eq!(clusters(&r, root), Some(vec![(u64::MAX, u64::MAX)]));
    assert_eq!(clusters(&r, high), Some(vec![(hi, u64::MAX)]));
    assert_eq!(clusters(&r, min), Some(vec![(hi, hi), (u64::MAX, lo)]));
    assert_eq!(clusters(&r, half), Some(vec![(lo, lo), (hi, hi)]));
    let (m, rows, read) = wwm_reduction(umin, u64::from(u32::MAX), true, &E5A6_STEPS[..4]);
    let r = pixel_reductions(&m);
    assert_eq!(clusters(&r, rows), Some(vec![(0xFFFF, 0xFFFF), (0xFFFF_0000, 0xFFFF_0000)]), "without permlanex16 each row reduces alone");
    assert_eq!(clusters(&r, read), Some(vec![(0xFFFF, 0xFFFF_FFFF)]), "lane 0 reads row 0");
}

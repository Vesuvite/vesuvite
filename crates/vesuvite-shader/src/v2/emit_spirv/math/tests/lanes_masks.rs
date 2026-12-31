use super::*;

/// T5.1: a native pixel wave's lane 0 may be a lane the host never runs.
#[test]
fn native_pixel_read_of_a_constant_lane_refuses() {
    use super::super::super::super::wave::build::*;
    for w in [Width::W32, Width::W64] {
        let m = lane_op_module(Build::ps(w), None, |b, at| {
            let x = b.value(at, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
            let zero = b.value(at, Ty::U32, Op::Bits(0));
            b.value(at, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, zero])))
        });
        assert_eq!(lane_op_emit(m, w).err(), Some(PIXEL_LANE), "{w:?}");
    }
}

/// T5.2: `ReadFirst` under a constant all-lanes EXEC may pick an unlaunched lane; under the entry EXEC it is one Broadcast.
#[test]
fn native_pixel_read_first_needs_a_launched_exec() {
    use super::super::super::super::wave::build::*;
    for w in [Width::W32, Width::W64] {
        let all = match w {
            Width::W32 => u64::from(u32::MAX),
            Width::W64 => u64::MAX,
        };
        let make = |b: &mut Build, at: usize| {
            let x = b.value(at, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
            b.value(at, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[x])))
        };
        assert_eq!(lane_op_emit(lane_op_module(Build::ps(w), Some(all), make), w).err(), Some(PIXEL_LANE), "{w:?}");
        lane_op_emit(lane_op_module(Build::ps(w), None, make), w).unwrap_or_else(|e| panic!("{w:?}: {e}"));
    }
}

/// T5.3: a raw `ds_bpermute`/`ds_swizzle` source under a constant all-lanes EXEC refuses; a launch-gated source emits behind the entry ballot.
#[test]
fn native_pixel_permutes_gate_on_launched_sources() {
    use super::super::super::super::wave::build::*;
    for w in [Width::W32, Width::W64] {
        let all = match w {
            Width::W32 => u64::from(u32::MAX),
            Width::W64 => u64::MAX,
        };
        for swizzle in [false, true] {
            for gated in [false, true] {
                let m = lane_op_module(Build::ps(w), Some(all), |b, at| {
                    let x = b.value(at, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
                    let src = if gated {
                        let bit = b.value(at, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
                        let zero = b.value(at, Ty::U32, Op::Bits(0));
                        b.value(at, Ty::U32, Op::Select { condition: bit, yes: x, no: zero })
                    } else {
                        x
                    };
                    let k = b.value(at, Ty::U32, Op::Bits(12));
                    let lop = if swizzle { LaneOp::Swizzle(0x101f) } else { LaneOp::Bpermute };
                    let a = if swizzle { args(&[src]) } else { args(&[k, src]) };
                    b.value(at, Ty::U32, Op::Lane(lop, a))
                });
                match lane_op_emit(m, w) {
                    Ok(words) if gated => assert!(count_op(&words, op::GROUP_NON_UNIFORM_BALLOT) >= 1, "{w:?} swizzle={swizzle}: launch gate"),
                    Err(e) if !gated => assert!(e.ends_with("may read a lane the host never runs"), "{w:?} swizzle={swizzle}: {e}"),
                    other => panic!("{w:?} swizzle={swizzle} gated={gated}: {:?}", other.map(|_| ())),
                }
            }
        }
    }
}

/// T5.4: e5a6's final `v_readlane 0` of its reduction root reads the uniform `Reduce` itself.
#[test]
fn native_pixel_read_of_a_reduction_root_needs_no_collective() {
    use super::super::super::super::wave::dependence::{E5A6_STEPS, wwm_reduction};
    let (m, ..) = wwm_reduction(IntOp::Min { signed: false }, u64::from(u32::MAX), true, &E5A6_STEPS);
    let words = lane_op_emit(m, Width::W32).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(count_op(&words, op::GROUP_NON_UNIFORM_BROADCAST), 0);
    assert_eq!(count_op(&words, op::GROUP_NON_UNIFORM_SHUFFLE), 0);
}

/// 6de6: `read(x, FindLsb(ToBits(s)) & 31)` of a covered mask that may be empty, used only as `s & Ballot(read == x)`, broadcasts from the first EXEC lane when `s` is empty.
#[test]
fn native_pixel_read_dead_when_its_mask_is_empty_broadcasts_from_a_running_lane() {
    use super::super::super::super::wave::build::*;
    let make = |observed: bool, exec: Option<u64>| {
        lane_op_module(Build::ps(Width::W32), exec, move |b, at| {
            let x = b.value(at, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
            let user = b.value(at, Ty::U32, Op::Input(Input::UserSgpr(0)));
            let lt = b.value(at, Ty::BOOL, cmp_lt(x, user));
            let ballot = b.value(at, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
            let s = b.value(at, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
            let w = b.value(at, Ty::U32, Op::Mask(MaskOp::ToBits, args(&[s])));
            let f = b.value(at, Ty::U32, Op::Int(IntOp::FindLsb, args(&[w])));
            let k31 = b.value(at, Ty::U32, Op::Bits(31));
            let index = b.value(at, Ty::U32, Op::Int(IntOp::And, args(&[f, k31])));
            let read = b.value(at, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, index])));
            if observed {
                return read;
            }
            let eq = b.value(at, Ty::BOOL, cmp_eq(read, x));
            let agree = b.value(at, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
            let keep = b.value(at, Ty::Mask, Op::Mask(MaskOp::And, args(&[s, agree])));
            b.value(at, Ty::U32, Op::Mask(MaskOp::ToBits, args(&[keep])))
        })
    };
    lane_op_emit(make(false, None), Width::W32).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(lane_op_emit(make(true, None), Width::W32).err(), Some(PIXEL_LANE), "an observed read of an empty `s` names lane 31");
    assert_eq!(lane_op_emit(make(false, Some(u64::from(u32::MAX))), Width::W32).err(), Some(PIXEL_LANE), "an all-lanes EXEC names no running lane");
}

/// Family 4a: a Wave64 read whose lane set is the full-width word `ToBits(s) & ToBits(exec)`, used only as `word & ToBits(Ballot(read == x))`.
#[test]
fn native_pixel_read_dead_when_its_lane_word_is_zero_broadcasts_from_a_running_lane() {
    use super::super::super::super::wave::build::*;
    let make = |observed: bool| {
        lane_op_module(Build::ps(Width::W64), None, move |b, at| {
            let x = b.value(at, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
            let user = b.value(at, Ty::U32, Op::Input(Input::UserSgpr(0)));
            let lt = b.value(at, Ty::BOOL, cmp_lt(x, user));
            let ballot = b.value(at, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
            let s = b.value(at, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
            let live = b.value(at, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[s])));
            let exec = b.value(at, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[ValueId(0)])));
            let word = b.value(at, Ty::U64, Op::Int(IntOp::And, args(&[live, exec])));
            let lo = b.value(at, Ty::U32, Op::Extract { value: word, index: 0 });
            let hi = b.value(at, Ty::U32, Op::Extract { value: word, index: 1 });
            let zero = b.value(at, Ty::U32, Op::Bits(0));
            let lo_zero = b.value(at, Ty::BOOL, cmp_eq(lo, zero));
            let hi_zero = b.value(at, Ty::BOOL, cmp_eq(hi, zero));
            let lo_lsb = b.value(at, Ty::U32, Op::Int(IntOp::FindLsb, args(&[lo])));
            let hi_lsb = b.value(at, Ty::U32, Op::Int(IntOp::FindLsb, args(&[hi])));
            let k32 = b.value(at, Ty::U32, Op::Bits(32));
            let high = b.value(at, Ty::U32, Op::Int(IntOp::Add, args(&[hi_lsb, k32])));
            let none = b.value(at, Ty::U32, Op::Bits(u64::from(u32::MAX)));
            let upper = b.value(at, Ty::U32, Op::Select { condition: hi_zero, yes: none, no: high });
            let f = b.value(at, Ty::U32, Op::Select { condition: lo_zero, yes: upper, no: lo_lsb });
            let k63 = b.value(at, Ty::U32, Op::Bits(63));
            let index = b.value(at, Ty::U32, Op::Int(IntOp::And, args(&[f, k63])));
            let read = b.value(at, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, index])));
            if observed {
                return read;
            }
            let eq = b.value(at, Ty::BOOL, cmp_eq(read, x));
            let agree = b.value(at, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
            let bits = b.value(at, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[agree])));
            let keep = b.value(at, Ty::U64, Op::Int(IntOp::And, args(&[word, bits])));
            b.value(at, Ty::U32, Op::Extract { value: keep, index: 0 })
        })
    };
    lane_op_emit(make(false), Width::W64).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(lane_op_emit(make(true), Width::W64).err(), Some(PIXEL_LANE), "an observed read of a zero word names lane 63");
}

/// ed4cf75b1a86f1ea: a read only helpers run when `EntryExec & E` is empty broadcasts from the first EXEC lane then; an observed twin refuses.
#[test]
fn native_pixel_read_only_helpers_observe_broadcasts_from_a_running_lane() {
    use super::super::super::super::wave::dependence::{HelperTwist, helper_else_arm};
    lane_op_emit(helper_else_arm(HelperTwist::None).0, Width::W64).unwrap_or_else(|e| panic!("{e}"));
    for twist in [HelperTwist::WqmExport, HelperTwist::StoreInRegion] {
        assert_eq!(lane_op_emit(helper_else_arm(twist).0, Width::W64).err(), Some(PIXEL_LANE), "{twist:?}");
    }
}

/// 13a: `wg=96` on native Wave64 leaves lanes 32..63 of its last wave unlaunched: lane 40 reads behind the launch mask, else the guest's constant.
#[test]
fn partial_last_wave_reads_of_unlaunched_lanes_select_the_launch_bit() {
    use super::super::super::super::wave::build::*;
    let m = lane_op_module(Build::cs(Width::W64, [96, 1, 1]), None, |b, at| {
        let id = b.value(at, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let bit = b.value(at, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
        let seven = b.value(at, Ty::U32, Op::Bits(7));
        let x = b.value(at, Ty::U32, Op::Select { condition: bit, yes: id, no: seven });
        let k = b.value(at, Ty::U32, Op::Bits(40));
        b.value(at, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, k])))
    });
    lane_op_emit(m, Width::W64).unwrap_or_else(|e| panic!("{e}"));
}

/// 13a F1: fetch-inactive DPP in a partial last wave never trusts every source lane to run.
#[test]
fn partial_last_wave_fetch_inactive_dpp_is_launch_gated() {
    use super::super::super::super::wave::build::*;
    for gated in [false, true] {
        let m = lane_op_module(Build::cs(Width::W64, [70, 1, 1]), None, |b, at| {
            let x = b.value(at, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let zero = b.value(at, Ty::U32, Op::Bits(0));
            let src = if gated {
                let bit = b.value(at, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
                b.value(at, Ty::U32, Op::Select { condition: bit, yes: x, no: zero })
            } else {
                x
            };
            let dpp = LaneOp::Dpp { ctrl: DppCtrl::RowMirror, row_mask: 15, bank_mask: 15, bound_ctrl: true, fetch_inactive: true };
            b.value(at, Ty::U32, Op::Lane(dpp, args(&[src, zero])))
        });
        match lane_op_emit(m, Width::W64) {
            Ok(words) if gated => assert!(count_op(&words, op::GROUP_NON_UNIFORM_BALLOT) >= 1, "launch gate, not Run"),
            Err(e) if !gated => assert_eq!(e, "fetch-inactive DPP may read a lane the host never runs"),
            other => panic!("gated={gated}: {:?}", other.map(|_| ())),
        }
    }
}

/// e18931c7: a 32-thread Wave64 group runs every source lane of a dpp8, row or permlane fetch; a raw source is never launch-gated, so emitting proves `Run`.
#[test]
fn whole_group_partial_wave_fetch_runs_ungated() {
    use super::super::super::super::wave::build::*;
    let dpp = |ctrl| LaneOp::Dpp { ctrl, row_mask: 15, bank_mask: 15, bound_ctrl: true, fetch_inactive: true };
    let permlane = LaneOp::Permlane16 { cross: false, fetch_inactive: true, bound_ctrl: true };
    for (size, lop, ok) in [
        (32, dpp(DppCtrl::Lanes8([1, 0, 3, 2, 5, 4, 7, 6])), true),
        (32, dpp(DppCtrl::Lanes8([4, 4, 4, 4, 0, 0, 0, 0])), true),
        (32, dpp(DppCtrl::RowMirror), true),
        (32, permlane, true),
        (36, dpp(DppCtrl::Lanes8([4, 4, 4, 4, 0, 0, 0, 0])), false),
        (36, dpp(DppCtrl::Lanes8([1, 0, 3, 2, 5, 4, 7, 6])), true),
        (40, permlane, true),
        (40, dpp(DppCtrl::RowMirror), false),
    ] {
        let m = lane_op_module(Build::cs(Width::W64, [size, 1, 1]), None, |b, at| {
            let x = b.value(at, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let zero = b.value(at, Ty::U32, Op::Bits(0));
            let sel = b.value(at, Ty::U32, Op::Bits(0x7654_3210));
            let a = if matches!(lop, LaneOp::Permlane16 { .. }) { args(&[x, sel, sel]) } else { args(&[x, zero]) };
            b.value(at, Ty::U32, Op::Lane(lop, a))
        });
        assert!(!dependence::zero_where_unlaunched(&m, ValueId(m.values.iter().position(|v| matches!(v.op, Op::Sys(_))).unwrap() as u32)));
        match lane_op_emit(m, Width::W64) {
            Ok(_) if ok => {}
            Err(e) if !ok => assert!(e.starts_with("fetch-inactive") && e.ends_with("may read a lane the host never runs"), "{size} {lop:?}: {e}"),
            other => panic!("{size} {lop:?}: {:?}", other.map(|_| ())),
        }
    }
}

/// F1: a flattened skip's `Select(Any(g), FindLsb(g), FindLsb(EntryExec))` names a launched lane whether or not `g` is empty.
#[test]
fn native_pixel_first_lane_read_in_a_flattened_skip_emits() {
    use super::super::super::super::wave::build::*;
    for w in [Width::W32, Width::W64] {
        let m = lane_op_module(Build::ps(w), None, |b, at| {
            let x = b.value(at, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
            let user = b.value(at, Ty::U32, Op::Input(Input::UserSgpr(0)));
            let lt = b.value(at, Ty::BOOL, cmp_lt(x, user));
            let ballot = b.value(at, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
            let g = b.value(at, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
            let any = b.value(at, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[g])));
            let first = b.value(at, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[g])));
            let launched = b.value(at, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[ValueId(0)])));
            let index = b.value(at, Ty::U32, Op::Select { condition: any, yes: first, no: launched });
            b.value(at, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, index])))
        });
        lane_op_emit(m, w).unwrap_or_else(|e| panic!("{w:?}: {e}"));
    }
}

/// F3: an observed read of a maybe-empty `live & exec` reads behind the launch mask, its never-launched lanes the source's known 0.
#[test]
fn native_pixel_read_of_a_maybe_empty_mask_is_launch_gated() {
    lane_op_emit(ff1_live_read(true, false), Width::W32).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(lane_op_emit(ff1_live_read(true, true), Width::W32).err(), Some(PIXEL_LANE), "a kill first may demote the named lane");
    assert_eq!(lane_op_emit(ff1_live_read(false, false), Width::W32).err(), Some(PIXEL_LANE), "a raw source's never-launched lanes are unknown");
}

/// F3 on `LowHalfLaunched`: lanes 32..63 of a W64 pixel wave never launch and hold the WWM constant 5.
#[test]
fn low_half_read_of_a_maybe_empty_mask_reads_the_wwm_constant() {
    use super::super::super::super::wave::build::*;
    let m = lane_op_module(Build::ps(Width::W64), None, |b, at| {
        let x = b.value(at, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
        let bit = b.value(at, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
        let five = b.value(at, Ty::U32, Op::Bits(5));
        let src = b.value(at, Ty::U32, Op::Select { condition: bit, yes: x, no: five });
        let user = b.value(at, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let read = b.value(at, Ty::U32, Op::Lane(LaneOp::Read, args(&[src, user])));
        b.value(at, Ty::U32, Op::Int(IntOp::Add, args(&[read, x])))
    });
    lane_op_emit_as(m, Width::W32, super::super::super::WaveModel::LowHalfLaunched).unwrap_or_else(|e| panic!("{e}"));
}

/// d5f011b1 at `wg=36` (F7′): lanes 32..35 of the last wave read lanes 36..47 through `dpp8` and `row_mirror`, which hold WWM `+inf`.
#[test]
fn partial_wave_fmin_chain_reads_the_never_launched_constant() {
    use super::super::super::super::wave::build::*;
    const INF: u64 = 0x7f80_0000;
    for gated in [true, false] {
        let m = lane_op_module(Build::cs(Width::W64, [36, 1, 1]), None, |b, at| {
            let id = b.value(at, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let x = b.value(at, Ty::F32, Op::Bitcast(id));
            let mut r = if gated {
                let bit = b.value(at, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
                let inf = b.value(at, Ty::F32, Op::Bits(INF));
                b.value(at, Ty::F32, Op::Select { condition: bit, yes: x, no: inf })
            } else {
                x
            };
            let zero = b.value(at, Ty::F32, Op::Bits(0));
            for ctrl in [
                DppCtrl::Lanes8([1, 0, 3, 2, 5, 4, 7, 6]),
                DppCtrl::Lanes8([2, 2, 0, 0, 6, 6, 4, 4]),
                DppCtrl::Lanes8([4, 4, 4, 4, 0, 0, 0, 0]),
                DppCtrl::RowMirror,
            ] {
                let dpp = LaneOp::Dpp { ctrl, row_mask: 15, bank_mask: 15, bound_ctrl: true, fetch_inactive: true };
                let moved = b.value(at, Ty::F32, Op::Lane(dpp, args(&[r, zero])));
                r = b.value(at, Ty::F32, Op::Fp(FpOp::Min, args(&[r, moved]), mode(false, false)));
            }
            r
        });
        match lane_op_emit(m, Width::W64) {
            Ok(_) if gated => {}
            Err(e) if !gated => assert_eq!(e, "fetch-inactive DPP may read a lane the host never runs"),
            other => panic!("gated={gated}: {:?}", other.map(|_| ())),
        }
    }
}

#[test]
fn f388_absent_paired_lanes_keep_their_old_value_under_a_ballot_write() {
    use super::super::super::super::contracts::{WaveLowering, WaveModel, WavePlan};
    use super::super::super::super::wave::{Wave, build::*};
    // 48 threads: guest lanes 48..63 are absent, yet a LanePairs high half evaluates them.
    let mut b = Build::cs(Width::W64, [48, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lt = b.value(0, Ty::BOOL, cmp_lt(lane, user));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ballot])));
    let v = b.value(0, Ty::U32, Op::Select { condition: bit, yes: lane, no: user });
    let k63 = b.value(0, Ty::U32, Op::Bits(63));
    let r = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[v, k63])));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(0, |after| lds_store(after, slot, r));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();
    let plan = WavePlan::seal(Wave.lower(crate::v2::records_fixture::on_records(b.m), options(caps(Width::W32, true))).unwrap());
    assert_eq!(plan.execution().model, WaveModel::LanePairs);
    let words = plan.emit(&super::super::super::Emitter).unwrap().view().words.to_vec();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&words, "vulkan1.3").unwrap();
    }
}

/// e5a6ec7657990b89's WWM `WaveActiveMin/Max/BitOr` lower to one subgroup `Reduce`, with no shuffle of a lane the host may not run.
#[test]
fn wwm_pixel_butterflies_emit_one_subgroup_reduce() {
    use super::super::super::super::contracts::{WaveLowering, WaveModel, WavePlan};
    use super::super::super::super::wave::dependence::{E5A6_STEPS, wwm_reduction};
    use super::super::super::super::wave::{Wave, build::*};
    for (iop, identity) in [
        (IntOp::Min { signed: false }, u64::from(u32::MAX)),
        (IntOp::Max { signed: false }, 0),
        (IntOp::Or, 0),
        (IntOp::Add, 0),
    ] {
        let (m, ..) = wwm_reduction(iop, identity, true, &E5A6_STEPS);
        let plan = WavePlan::seal(Wave.lower(crate::v2::records_fixture::on_records(m), options(caps(Width::W32, true))).unwrap());
        assert_eq!(plan.execution().model, WaveModel::Native(Width::W32));
        let words = plan.emit(&super::super::super::Emitter).unwrap_or_else(|e| panic!("{iop:?}: {e:?}")).view().words.to_vec();
        let i = insts(&words[5..]);
        assert_eq!(count_op(&words, op::GROUP_NON_UNIFORM_SHUFFLE), 0, "{iop:?}: the butterfly steps are dead");
        assert!(!i.iter().any(|(o, a)| *o == op::TYPE_FLOAT && a.get(1) == Some(&64)), "{iop:?}: no Float64");
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&words, "vulkan1.3").unwrap_or_else(|e| panic!("{iop:?}: {e}"));
        }
    }
}

/// 6de6ec7466c3ad43 @0x690c: the escaping `permlanex16` partial is two cluster `Reduce`s, so no DPP or permute of a lane the host may not run is emitted.
#[test]
fn an_escaping_wwm_partial_emits_cluster_reduces() {
    use super::super::super::super::wave::build::*;
    use super::super::super::super::wave::dependence::{E5A6_STEPS, wwm_chain};
    let (mut b, chain, root) = wwm_chain(Width::W32, IntOp::Or, 0, true, &E5A6_STEPS);
    let addr = b.value(0, Ty::S(Scalar::U64), Op::Bits(0x1000));
    b.effect(0, |after| global_store(after, addr, chain[4].0));
    b.effect(0, |after| export(after, root));
    b.m.verify().unwrap();
    let i = native_pixel_insts(b.m);
    let count = |o: u16| i.iter().filter(|(x, _)| *x == o).count();
    assert_eq!(count(op::GROUP_NON_UNIFORM_SHUFFLE), 0, "the butterfly steps are dead");
    assert!(!i.iter().any(|(o, a)| *o == op::TYPE_FLOAT && a.get(1) == Some(&64)), "no Float64");
}

/// c1840293b985a2a6: a Wave64 vertex WWM butterfly emits half `Reduce`s natively and as independent halves; its `PrimitiveId` old arm stays dead.
#[test]
fn wave64_vertex_wwm_butterflies_emit_reduces_on_either_model() {
    use super::super::super::super::contracts::WaveModel;
    use super::super::super::super::wave::build::*;
    use super::super::super::super::wave::dependence::{E5A6_STEPS, wwm_chain_in};
    let make = |launched: bool| {
        let (mut b, _, root) = wwm_chain_in(crate::HwStage::Vs, Width::W64, IntOp::Or, 0, launched, &E5A6_STEPS);
        let addr = b.value(0, Ty::S(Scalar::U64), Op::Bits(0x1000));
        b.effect(0, |after| global_store(after, addr, root));
        b.m.verify().unwrap();
        b.m
    };
    for (host, model) in [(Width::W64, WaveModel::Native(Width::W64)), (Width::W32, WaveModel::IndependentHalves)] {
        let words = lane_op_emit_as(make(true), host, model).unwrap_or_else(|e| panic!("{model:?}: {e}"));
        assert_eq!(count_op(&words, op::GROUP_NON_UNIFORM_SHUFFLE), 0, "{model:?}: the butterfly steps are dead");
        assert!(!insts(&words[5..]).iter().any(|(o, a)| *o == op::TYPE_FLOAT && a.get(1) == Some(&64)), "{model:?}: no Float64");
        assert!(lane_op_emit_as(make(false), host, model).is_err(), "{model:?}: a WWM mask over unlaunched lanes");
    }
    let mut b = Build::new(crate::HwStage::Vs, Width::W64, None);
    let prim = b.value(0, Ty::U32, Op::Sys(SysValue::PrimitiveId));
    let addr = b.value(0, Ty::S(Scalar::U64), Op::Bits(0x1000));
    b.effect(0, |after| global_store(after, addr, prim));
    b.m.verify().unwrap();
    assert_eq!(lane_op_emit_as(b.m, Width::W64, WaveModel::Native(Width::W64)).err(), Some("system value outside its stage"));
}

/// 25328ea424d08c00: a `wg=[1,1,1]` row-scan total read from lane 31 emits one 32-lane cluster `Reduce`, with no DPP or permute of a lane the host never launched.
#[test]
fn a_readlane_of_a_compute_row_scan_total_emits_one_cluster_reduce() {
    use super::super::super::super::contracts::{WaveLowering, WavePlan};
    use super::super::super::super::wave::dependence::readlane_scan;
    use super::super::super::super::wave::{Wave, build::*};
    let emit = |m, host| {
        let plan = WavePlan::seal(Wave.lower(crate::v2::records_fixture::on_records(m), options(caps(host, true))).map_err(|e| format!("{e:?}"))?);
        let model = plan.execution().model;
        let e = plan.emit(&super::super::super::Emitter).map_err(|e| format!("{model:?}: {e:?}"))?;
        Ok::<_, String>((model, e.view().words.to_vec()))
    };
    for host in [Width::W64, Width::W32] {
        let (model, words) = emit(readlane_scan(IntOp::Add, 0, 31).0, host).unwrap_or_else(|e| panic!("{host:?}: {e}"));
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&words, "vulkan1.3").unwrap_or_else(|e| panic!("{model:?}: {e}"));
        }
        let i = insts(&words[5..]);
        assert_eq!(count_op(&words, op::GROUP_NON_UNIFORM_SHUFFLE), 0, "{model:?}: the scan steps are dead");
        assert!(!i.iter().any(|(o, a)| *o == op::TYPE_FLOAT && a.get(1) == Some(&64)), "{model:?}: no Float64");
        for (iop, padding, lane) in [(IntOp::Add, 0, 30), (IntOp::Min { signed: false }, u64::from(u32::MAX), 31), (IntOp::Add, 7, 31)] {
            assert!(emit(readlane_scan(iop, padding, lane).0, host).is_err(), "{host:?} {iop:?} pad {padding} lane {lane}");
        }
    }
}

/// 4536a8bd77616602 @0x36a4: Wave64 half reductions joined by `Read(x, 32)`, `Min` and `Read(_, 0)` emit one whole-wave `Reduce`.
#[test]
fn wave64_joined_half_reductions_emit_one_subgroup_reduce() {
    use super::super::super::super::wave::build::*;
    use super::super::super::super::wave::dependence::{E5A6_STEPS, wwm_chain};
    let umin = IntOp::Min { signed: false };
    let (mut b, _, half) = wwm_chain(Width::W64, umin, u64::from(u32::MAX), true, &E5A6_STEPS);
    let (k32, zero) = (b.value(0, Ty::U32, Op::Bits(32)), b.value(0, Ty::U32, Op::Bits(0)));
    let high = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[half, k32])));
    let min = b.value(0, Ty::U32, Op::Int(umin, args(&[high, half])));
    let root = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[min, zero])));
    b.effect(0, |after| export(after, root));
    b.m.verify().unwrap();
    let i = native_pixel_insts(b.m);
    let count = |o: u16| i.iter().filter(|(x, _)| *x == o).count();
    assert_eq!(count(op::GROUP_NON_UNIFORM_SHUFFLE), 0);
    assert!(!i.iter().any(|(o, a)| *o == op::TYPE_FLOAT && a.get(1) == Some(&64)), "no Float64");
}

/// A row reduction (no `permlanex16`) read at lane 0 is the `Reduce` of row 0 alone.
#[test]
fn a_row_reduction_read_emits_one_cluster_reduce() {
    use super::super::super::super::wave::dependence::{E5A6_STEPS, wwm_reduction};
    let (m, ..) = wwm_reduction(IntOp::Min { signed: false }, u64::from(u32::MAX), true, &E5A6_STEPS[..4]);
    let i = native_pixel_insts(m);
    let count = |o: u16| i.iter().filter(|(x, _)| *x == o).count();
    assert_eq!(count(op::GROUP_NON_UNIFORM_SHUFFLE), 0);
    assert!(!i.iter().any(|(o, a)| *o == op::TYPE_FLOAT && a.get(1) == Some(&64)), "no Float64");
}

/// `vs_wave64_Reduce` (stages.rs): a guest FI=0 cross-quad `row_xmask` reads an EXEC-gated source, so a lane the host never launched reads the guest's 0; a raw source still refuses.
#[test]
fn fetch_reads_of_a_launch_gated_source_emit_outside_compute() {
    use super::super::super::super::contracts::{V2Error, WaveLowering, WavePlan};
    use super::super::super::super::wave::{Wave, build::*};
    for gated in [true, false] {
        let mut b = Build::ps(Width::W32);
        let x = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let src = if gated { b.value(0, Ty::U32, Op::Select { condition: bit, yes: x, no: zero }) } else { x };
        let dpp = LaneOp::Dpp { ctrl: DppCtrl::RowXmask(4), row_mask: 15, bank_mask: 15, bound_ctrl: true, fetch_inactive: true };
        let r = b.value(0, Ty::U32, Op::Lane(dpp, args(&[src, zero])));
        let user = b.value(0, Ty::S(Scalar::U64), Op::Bits(0x1000));
        b.effect(0, |after| global_store(after, user, r));
        b.m.verify().unwrap();
        assert_eq!(dependence::zero_where_unlaunched(&b.m, src), gated);
        let plan = WavePlan::seal(Wave.lower(crate::v2::records_fixture::on_records(b.m), options(caps(Width::W32, true))).unwrap());
        match plan.emit(&super::super::super::Emitter) {
            Ok(e) if gated => {
                let words = e.view().words.to_vec();
                let i = insts(&words[5..]);
                assert!(i.iter().any(|(o, _)| *o == op::GROUP_NON_UNIFORM_BALLOT), "the launch mask gates the read");
                if crate::spirv_val::is_available_for("vulkan1.3") {
                    crate::spirv_val::validate_words(&words, "vulkan1.3").unwrap();
                }
            }
            Err(V2Error::Refused(r)) if !gated => assert_eq!(r.obligation, "fetch-inactive DPP may read a lane the host never runs"),
            other => panic!("gated={gated}: {:?}", other.map(|_| ())),
        }
    }
}

/// Without a proven identity padding or a full butterfly, the cross-quad steps still refuse.
#[test]
fn unproven_wwm_pixel_butterflies_still_refuse() {
    use super::super::super::super::contracts::{V2Error, WaveLowering, WavePlan};
    use super::super::super::super::wave::dependence::{E5A6_STEPS, wwm_reduction};
    use super::super::super::super::wave::{Wave, build::*};
    let umin = IntOp::Min { signed: false };
    for (identity, launched, steps) in [
        (0, true, &E5A6_STEPS[..]),
        (u64::from(u32::MAX), false, &E5A6_STEPS[..]),
    ] {
        let (m, ..) = wwm_reduction(umin, identity, launched, steps);
        let plan = WavePlan::seal(Wave.lower(crate::v2::records_fixture::on_records(m), options(caps(Width::W32, true))).unwrap());
        let Err(V2Error::Refused(r)) = plan.emit(&super::super::super::Emitter) else {
            panic!("identity {identity:#x} launched {launched} steps {}: must refuse", steps.len());
        };
        assert!(r.obligation.starts_with("fetch-inactive") && r.obligation.ends_with("may read a lane the host never runs"), "{}", r.obligation);
    }
}

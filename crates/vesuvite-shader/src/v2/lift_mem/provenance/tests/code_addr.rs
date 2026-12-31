use super::*;

pub(super) fn values(values: Vec<Value>) -> Module {
    Module {
        values,
        ..sampler_words(Op::Bits(0))
    }
}

pub(super) fn int(op: IntOp, args: &[u32]) -> Op {
    Op::Int(op, Args::new(&args.iter().map(|&a| ValueId(a)).collect::<Vec<_>>()))
}

/// `s_getpc_b64` + `s_add_u32 lo, k` + `s_addc_u32 hi, 0` + a 64-bit `x`, as A and B lift them.
fn pc_plus(k: u64, x: Op) -> Module {
    values(vec![
        v(Ty::U64, Op::Sys(SysValue::Pc(4))),
        v(Ty::V(Scalar::U32, 2), Op::Bitcast(ValueId(0))),
        v(Ty::U32, Op::Extract { value: ValueId(1), index: 0 }),
        v(Ty::U32, Op::Extract { value: ValueId(1), index: 1 }),
        v(Ty::U32, Op::Bits(k)),
        v(Ty::U32, Op::Bits(0)),
        v(Ty::U32, int(IntOp::Add, &[2, 4])),
        v(Ty::BOOL, int(IntOp::CarryOut, &[2, 4])),
        v(Ty::BOOL, Op::Bitcast(ValueId(7))),
        v(Ty::U32, int(IntOp::AddCarry, &[3, 5, 8])),
        v(Ty::U32, x),
        v(Ty::U32, Op::Bits(0)),
        v(Ty::U32, int(IntOp::Add, &[10, 6])),
        v(Ty::BOOL, int(IntOp::CarryOut, &[10, 6])),
        v(Ty::U32, int(IntOp::AddCarry, &[11, 9, 13])),
        v(Ty::V(Scalar::U32, 2), Op::Compose(vec![ValueId(12), ValueId(14)])),
        v(Ty::U64, Op::Bitcast(ValueId(15))),
    ])
}

#[test]
fn code_address_folds_pc_add_pairs_and_keeps_one_dynamic_term() {
    let m = pc_plus(0x3f4, Op::Lane(LaneOp::ReadFirst, Args::new(&[ValueId(4)])));
    assert_eq!(
        code_address(&m, ValueId(16), None),
        Ok(Some(CodeAddress {
            pc: 4,
            constant: 0x3f4,
            dynamic: Some(CodeTerm::Dword((ValueId(10), 0))),
        }))
    );
    let m = pc_plus(8, Op::Bits(16));
    assert_eq!(code_address(&m, ValueId(16), None).unwrap().map(|a| (a.constant, a.dynamic)), Some((24, None)));
    let m = pc_plus(8, Op::Input(Input::UserSgpr(2)));
    assert_eq!(code_address(&m, ValueId(16), None), Err("PC-relative address mixed with a root"));
    assert_eq!(code_address(&m, ValueId(12), None), Ok(None), "no PC without its high half");
}

#[test]
fn readlane_of_a_writelane_spill_traces_to_the_written_scalar() {
    let m = values(vec![
        v(Ty::U32, Op::Input(Input::UserSgpr(0))),
        v(Ty::U32, Op::Input(Input::UserSgpr(1))),
        v(Ty::U32, Op::Bits(2)),
        v(Ty::U32, Op::Bits(3)),
        v(Ty::U32, Op::Bits(0)),
        v(Ty::U32, int(IntOp::Add, &[4, 4])),
        v(Ty::U32, Op::Lane(LaneOp::Write, Args::new(&[ValueId(0), ValueId(2), ValueId(5)]))),
        v(Ty::U32, Op::Lane(LaneOp::Write, Args::new(&[ValueId(1), ValueId(3), ValueId(6)]))),
        v(Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[ValueId(7), ValueId(2)]))),
        v(Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[ValueId(7), ValueId(3)]))),
        v(Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[ValueId(7), ValueId(4)]))),
    ]);
    assert_eq!(dword_source(&m, ValueId(8), 0), (ValueId(0), 0));
    assert_eq!(dword_source(&m, ValueId(9), 0), (ValueId(1), 0));
    assert_eq!(dword_source(&m, ValueId(10), 0), (ValueId(10), 0), "lane 0 was never written");
}

/// MS witness 00016378 @0x48: `s_load_dwordx4 s[20:23], s[34:35], 0x40` with s[34:35] = (s17, 0), user data 9.
#[test]
fn merged_stage_table_root_is_found_by_its_user_data_index() {
    let m = values(vec![
        v(Ty::U32, Op::Input(Input::UserSgpr(9))),
        v(Ty::U32, Op::Bits(0)),
        v(Ty::V(Scalar::U32, 2), Op::Compose(vec![ValueId(0), ValueId(1)])),
        v(Ty::U64, Op::Bitcast(ValueId(2))),
    ]);
    let param = |user_data, slot| crate::RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    };
    for stage in [HwStage::Ms, HwStage::Gs, HwStage::Cs] {
        let native = NativeProgram {
            stage,
            layout: vec![param(1, 7), param(9, 1)],
            ..native()
        };
        let fetch = classify_fetch(&m, &native, ValueId(3), 0x40, 4).unwrap();
        let fetch = fetch.unwrap_or_else(|| panic!("{stage:?}: the user data 9 table root"));
        assert_eq!((fetch.slot, fetch.heap, fetch.constant), (1, Heap::Table, 0x40), "{stage:?}");
        assert_eq!(root_param(&native, 1).map(|p| p.slot), Some(7), "{stage:?}");
    }
}

/// Witness ab2765c0 @0x2ff4: the sampler heap root s11 reaches the load through a phi of spill copies.
#[test]
fn a_phi_whose_arms_copy_one_dword_is_that_copy() {
    let phi = |a: u32, b: u32| Op::Phi(vec![(from(0), ValueId(a)), (from(1), ValueId(b))]);
    let m = values(vec![
        v(Ty::U32, Op::Input(Input::UserSgpr(11))),
        v(Ty::U32, Op::Bitcast(ValueId(0))),
        v(Ty::U32, phi(0, 1)),
        v(Ty::U32, phi(2, 3)),
        v(Ty::U32, Op::Input(Input::UserSgpr(12))),
        v(Ty::U32, phi(0, 4)),
    ]);
    assert_eq!(register_source(&m, ValueId(2), 0), (ValueId(0), 0));
    assert_eq!(register_source(&m, ValueId(3), 0), (ValueId(0), 0), "a loop arm reading the phi itself adds nothing");
    assert_eq!(register_source(&m, ValueId(5), 0), (ValueId(5), 0), "two sources stay a phi");
    assert_eq!(dword_source(&m, ValueId(2), 0), (ValueId(2), 0), "descriptor tracing keeps the phi");
}

/// Witness de0d2103 @0x2228: the descriptor is re-read with `v_readlane` from a spill VGPR that a loop phi carries.
#[test]
fn readlane_of_a_spill_carried_through_phis_and_selects_traces_to_the_written_scalar() {
    let write = |value: u32, lane: u32, old: u32| Op::Lane(LaneOp::Write, Args::new(&[ValueId(value), ValueId(lane), ValueId(old)]));
    let m = values(vec![
        v(Ty::U32, Op::Input(Input::UserSgpr(0))),
        v(Ty::U32, Op::Input(Input::UserSgpr(1))),
        v(Ty::U32, Op::Bits(2)),
        v(Ty::U32, Op::Bits(5)),
        v(Ty::U32, Op::Bits(0)),
        v(Ty::U32, write(0, 2, 4)),
        v(Ty::U32, Op::Phi(vec![(from(0), ValueId(5)), (from(1), ValueId(7))])),
        v(Ty::U32, write(1, 3, 6)),
        v(Ty::BOOL, Op::Input(Input::UserSgpr(3))),
        v(Ty::U32, Op::Select { condition: ValueId(8), yes: ValueId(7), no: ValueId(6) }),
        v(Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[ValueId(9), ValueId(2)]))),
        v(Ty::U32, write(1, 2, 6)),
        v(Ty::U32, Op::Phi(vec![(from(0), ValueId(5)), (from(1), ValueId(11))])),
        v(Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[ValueId(12), ValueId(2)]))),
        v(Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[ValueId(9), ValueId(3)]))),
    ]);
    assert_eq!(dword_source(&m, ValueId(10), 0), (ValueId(0), 0), "lane 2 holds s0 on every path");
    assert_eq!(dword_source(&m, ValueId(13), 0), (ValueId(13), 0), "two scalars meet in lane 2");
    assert_eq!(dword_source(&m, ValueId(14), 0), (ValueId(14), 0), "lane 3 is unwritten on entry");
}

/// Witnesses 010a50ce/aab8d771: `v_add_co_u32 v20, s0, v20, s0` + `v_add_co_ci_u32 v21, s0, 0, s1, s0`.
#[test]
fn code_address_folds_a_valu_carry_read_through_its_lane_mask() {
    let carry = |mask: u32| {
        let mut vals = pc_plus(8, Op::Bits(0)).values;
        vals.truncate(10);
        vals.extend([
            v(Ty::U32, Op::Lane(LaneOp::ReadFirst, Args::new(&[ValueId(4)]))),
            v(Ty::U32, Op::Bits(0)),
            v(Ty::U32, int(IntOp::Add, &[10, 6])),
            v(Ty::BOOL, int(IntOp::CarryOut, &[10, 6])),
            v(Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[ValueId(13)]))),
            v(Ty::Mask, Op::EntryExec),
            v(Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[ValueId(14), ValueId(mask)]))),
            v(Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(16)]))),
            v(Ty::U32, int(IntOp::AddCarry, &[11, 9, 17])),
            v(Ty::V(Scalar::U32, 2), Op::Compose(vec![ValueId(12), ValueId(18)])),
            v(Ty::U64, Op::Bitcast(ValueId(19))),
            v(Ty::Mask, Op::Bitcast(ValueId(15))),
        ]);
        values(vals)
    };
    let folded = code_address(&carry(15), ValueId(20), Some(ValueId(21))).unwrap();
    assert_eq!(folded.map(|a| (a.pc, a.constant, a.dynamic)), Some((4, 8, Some(CodeTerm::Dword((ValueId(10), 0))))));
    let m = carry(14);
    let other = code_address(&m, ValueId(20), Some(ValueId(15))).unwrap();
    assert_eq!(other, None, "a mask not ANDed with the accessing lanes is no carry");
    assert_eq!(code_address(&carry(15), ValueId(20), None).unwrap(), None, "a scalar access reads no lane bit");
}

/// Witness 5ed77e9e: `pc + k + (idx << 2)` in VGPRs under EXEC `p`, then two `v_readfirstlane` into the `s_load` base.
/// `lane2` is the second read's own copy of the first-lane select, as the lifter emits it.
fn first_lane_read_address(lane2: [Op; 3], second_mask: u32) -> Module {
    let [any2, lsb2, sel2] = lane2;
    let mut vals = pc_plus(0x3f4, Op::Bits(0)).values;
    vals.truncate(10);
    vals.extend([
        v(Ty::Mask, Op::EntryExec),                                             // 10 p
        v(Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(10)]))),     // 11
        v(Ty::U32, Op::Sys(SysValue::LocalId(0))),                              // 12 idx
        v(Ty::V(Scalar::U32, 2), Op::Compose(vec![ValueId(12), ValueId(5)])),   // 13
        v(Ty::U64, Op::Bitcast(ValueId(13))),                                   // 14
        v(Ty::U32, Op::Bits(2)),                                                // 15
        v(Ty::U64, int(IntOp::Shl, &[14, 15])),                                 // 16 idx << 2
        v(Ty::U64, Op::Bits(0)),                                                // 17 old
        v(Ty::U64, Op::Select { condition: ValueId(11), yes: ValueId(16), no: ValueId(17) }), // 18
        v(Ty::V(Scalar::U32, 2), Op::Bitcast(ValueId(18))),                     // 19
        v(Ty::U32, Op::Extract { value: ValueId(19), index: 0 }),               // 20
        v(Ty::U32, Op::Extract { value: ValueId(19), index: 1 }),               // 21
        v(Ty::BOOL, int(IntOp::CarryOut, &[20, 6])),                            // 22
        v(Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[ValueId(22)]))),       // 23
        v(Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[ValueId(23), ValueId(10)]))), // 24
        v(Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(24)]))),     // 25
        v(Ty::U32, int(IntOp::Add, &[20, 6])),                                  // 26
        v(Ty::U32, int(IntOp::AddCarry, &[9, 21, 25])),                         // 27
        v(Ty::U32, Op::Select { condition: ValueId(11), yes: ValueId(26), no: ValueId(5) }), // 28
        v(Ty::U32, Op::Select { condition: ValueId(11), yes: ValueId(27), no: ValueId(5) }), // 29
        v(Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[ValueId(10)]))),         // 30
        v(Ty::U32, Op::Mask(MaskOp::FindLsb, Args::new(&[ValueId(10)]))),      // 31
        v(Ty::U32, Op::Select { condition: ValueId(30), yes: ValueId(31), no: ValueId(5) }), // 32 lane
        v(Ty::BOOL, any2),                                                      // 33
        v(Ty::U32, lsb2),                                                       // 34
        v(Ty::U32, sel2),                                                       // 35 lane2
        v(Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[ValueId(28), ValueId(32)]))), // 36
        v(Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[ValueId(29), ValueId(second_mask)]))), // 37
        v(Ty::V(Scalar::U32, 2), Op::Compose(vec![ValueId(36), ValueId(37)])),  // 38
        v(Ty::U64, Op::Bitcast(ValueId(38))),                                   // 39
        v(Ty::Mask, Op::EntryExec),                                             // 40 q
    ]);
    values(vals)
}

fn same_first_lane() -> [Op; 3] {
    [
        Op::Mask(MaskOp::Any, Args::new(&[ValueId(10)])),
        Op::Mask(MaskOp::FindLsb, Args::new(&[ValueId(10)])),
        Op::Select { condition: ValueId(33), yes: ValueId(34), no: ValueId(5) },
    ]
}

#[test]
fn code_address_reads_a_first_lane_pair_in_that_lane_and_keeps_the_lane_operand() {
    let m = first_lane_read_address(same_first_lane(), 35);
    assert_eq!(
        code_address(&m, ValueId(39), None),
        Ok(Some(CodeAddress {
            pc: 4,
            constant: 0x3f4,
            dynamic: Some(CodeTerm::FirstLane {
                term: Box::new(CodeTerm::Dword((ValueId(16), 0))),
                read: ValueId(36),
                lane: ValueId(32),
            }),
        })),
        "the per-lane idx << 2 is the value the first-lane read takes, not a lane-independent address"
    );
}

/// Witnesses 88c5c289/ab09a82a: a SALU EXEC write wraps the lane mask in a same-type `Bitcast` the selects read.
fn wrapped_lane_mask(wrapper: [Value; 2], lane_bit: u32) -> Module {
    let mut m = first_lane_read_address(same_first_lane(), 35);
    m.values.extend(wrapper);
    m.values[11].op = Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(lane_bit)]));
    m.values[24].op = Op::Mask(MaskOp::And, Args::new(&[ValueId(23), ValueId(41)]));
    m
}

#[test]
fn code_address_reads_selects_through_a_same_type_wrapper_of_the_first_lane_mask() {
    let same = || [v(Ty::Mask, Op::Bitcast(ValueId(10))), v(Ty::Mask, Op::EntryExec)];
    let m = wrapped_lane_mask(same(), 41);
    let a = code_address(&m, ValueId(39), None).unwrap().map(|a| (a.pc, a.constant));
    assert_eq!(a, Some((4, 0x3f4)), "a same-type Bitcast of the first-lane mask is that mask");
    let m = wrapped_lane_mask(same(), 40);
    assert_eq!(code_address(&m, ValueId(39), None), Ok(None), "selects on another mask stay per-lane");
    let retyped = [v(Ty::Mask, Op::Bitcast(ValueId(42))), v(Ty::U64, Op::Bitcast(ValueId(10)))];
    let m = wrapped_lane_mask(retyped, 41);
    assert_eq!(code_address(&m, ValueId(39), None), Ok(None), "a reinterpreting Bitcast is no identity");
}

#[test]
fn code_address_refuses_to_peel_lane_reads_that_do_not_share_one_first_lane() {
    let other_mask = [
        Op::Mask(MaskOp::Any, Args::new(&[ValueId(40)])),
        Op::Mask(MaskOp::FindLsb, Args::new(&[ValueId(40)])),
        Op::Select { condition: ValueId(33), yes: ValueId(34), no: ValueId(5) },
    ];
    let m = first_lane_read_address(other_mask, 35);
    assert_eq!(code_address(&m, ValueId(39), None), Ok(None), "dwords read at the first lanes of different masks");
    let m = first_lane_read_address(same_first_lane(), 5);
    assert_eq!(code_address(&m, ValueId(39), None), Ok(None), "a constant lane is no first-lane read");
}

/// Witness 0115b73d @0x2a90: a tail-merged `global_load` address is a phi pair over `pc + k + x`, a nested
/// dispatch phi of `pc + k + x` and `0`, and `second` (values 24-27: `Pc(8)` and its dwords).
fn pc_phi_address(second: [u32; 2]) -> Module {
    let mut vals = pc_plus(0x3f4, Op::Lane(LaneOp::ReadFirst, Args::new(&[ValueId(4)]))).values;
    let phi = |a: (usize, u32), b: (usize, u32)| Op::Phi(vec![(from(a.0), ValueId(a.1)), (from(b.0), ValueId(b.1))]);
    vals.extend([
        v(Ty::U32, Op::Bits(0x40)),                                            // 17
        v(Ty::U32, phi((1, 12), (2, 5))),                                      // 18 inner lo
        v(Ty::U32, phi((1, 14), (2, 5))),                                      // 19 inner hi
        v(Ty::U32, phi((3, 18), (4, second[0]))),                              // 20 outer lo
        v(Ty::U32, phi((3, 19), (4, second[1]))),                              // 21 outer hi
        v(Ty::V(Scalar::U32, 2), Op::Compose(vec![ValueId(20), ValueId(21)])), // 22
        v(Ty::U64, Op::Bitcast(ValueId(22))),                                  // 23
        v(Ty::U64, Op::Sys(SysValue::Pc(8))),                                  // 24
        v(Ty::V(Scalar::U32, 2), Op::Bitcast(ValueId(24))),                    // 25
        v(Ty::U32, Op::Extract { value: ValueId(25), index: 0 }),              // 26
        v(Ty::U32, Op::Extract { value: ValueId(25), index: 1 }),              // 27
    ]);
    let block = |ids: &[u32]| Block::new(ExecMask(ValueId(0)), ids.iter().map(|&i| ValueId(i)).collect(), Terminator::Return);
    Module {
        blocks: vec![block(&[0, 1, 2, 3, 17, 24, 25, 26, 27]), block(&[18, 19]), block(&[20, 21, 22, 23])],
        ..values(vals)
    }
}

#[test]
fn code_address_sums_a_phi_pair_per_edge_and_keeps_its_pc_free_arms_as_data() {
    let nested = CodeTerm::Phi {
        block: BlockId(1),
        arms: vec![(from(1), CodeArm::Pc { delta: 0, term: Some(CodeTerm::Dword((ValueId(10), 0))) }), (from(2), CodeArm::Data)],
    };
    let m = pc_phi_address([6, 9]);
    assert_eq!(
        code_address(&m, ValueId(23), None),
        Ok(Some(CodeAddress {
            pc: 4,
            constant: 0x3f4,
            dynamic: Some(CodeTerm::Phi {
                block: BlockId(2),
                arms: vec![(from(3), CodeArm::Pc { delta: 0, term: Some(nested.clone()) }), (from(4), CodeArm::Pc { delta: 0, term: None })],
            }),
        })),
        "pc + k + x and pc + k share the PC and constant; the 0 dispatch arm stays data"
    );
    let m = pc_phi_address([17, 5]);
    let data = code_address(&m, ValueId(23), None).unwrap().and_then(|a| a.dynamic);
    assert_eq!(
        data,
        Some(CodeTerm::Phi {
            block: BlockId(2),
            arms: vec![(from(3), CodeArm::Pc { delta: 0, term: Some(nested) }), (from(4), CodeArm::Data)],
        }),
        "a non-PC address arm stays data"
    );
    let mut m = pc_phi_address([5, 17]);
    m.values[12].op = Op::Bits(1);
    m.values[14].op = Op::Bits(2);
    assert_eq!(code_address(&m, ValueId(23), None), Ok(None), "a phi without a PC arm is no code address");
}

/// The outer phi's arm deltas over the shared base: each `Pc` arm's `delta`, `None` for a `Data` arm.
fn arm_deltas(a: &CodeAddress) -> Vec<Option<u32>> {
    let Some(CodeTerm::Phi { arms, .. }) = &a.dynamic else { panic!("{a:?}") };
    arms.iter()
        .map(|(_, arm)| match arm {
            CodeArm::Pc { delta, .. } => Some(*delta),
            CodeArm::Data => None,
        })
        .collect()
}

/// Witnesses 982f3ccc/d9978c76/e1a4af1d/db967f7b: tables at two `s_getpc`s meet in one phi; each arm adds the
/// distance from the lowest `pc + constant` among them.
#[test]
fn code_address_rebases_phi_arms_that_add_different_pcs_or_constants() {
    let m = pc_phi_address([26, 27]);
    let a = code_address(&m, ValueId(23), None).unwrap().unwrap();
    assert_eq!((a.pc, a.constant, arm_deltas(&a)), (8, 0, vec![Some(1008), Some(0)]), "pc 4 + 0x3f4 over pc 8");
    let m = pc_phi_address([2, 3]);
    let a = code_address(&m, ValueId(23), None).unwrap().unwrap();
    assert_eq!((a.pc, a.constant, arm_deltas(&a)), (4, 0, vec![Some(0x3f4), Some(0)]), "pc 4 + 0x3f4 over pc 4");
    let mut m = pc_phi_address([26, 27]);
    m.values[4].op = Op::Bits(0xffff_0000);
    assert_eq!(code_address(&m, ValueId(23), None), Err("PC-relative phi arms too far apart"));
}

/// Witness 982f3ccc: one arm is the VALU sum moved to SGPRs by two `v_readfirstlane`, the other a scalar
/// `s_getpc` sum at another PC (values 41-47: `Pc(8) + 0x10`).
fn first_lane_phi_address(lane2: [Op; 3], second_mask: u32, first: [u32; 2]) -> Module {
    let mut m = first_lane_read_address(lane2, second_mask);
    let phi = |a: u32, b: u32| Op::Phi(vec![(from(1), ValueId(a)), (from(2), ValueId(b))]);
    m.values.extend([
        v(Ty::U64, Op::Sys(SysValue::Pc(8))),                       // 41
        v(Ty::V(Scalar::U32, 2), Op::Bitcast(ValueId(41))),         // 42
        v(Ty::U32, Op::Extract { value: ValueId(42), index: 0 }),   // 43
        v(Ty::U32, Op::Extract { value: ValueId(42), index: 1 }),   // 44
        v(Ty::U32, Op::Bits(0x10)),                                 // 45
        v(Ty::U32, int(IntOp::Add, &[43, 45])),                     // 46
        v(Ty::BOOL, int(IntOp::CarryOut, &[43, 45])),               // 47
        v(Ty::U32, int(IntOp::AddCarry, &[44, 5, 47])),             // 48
        v(Ty::U32, phi(first[0], 46)),                              // 49
        v(Ty::U32, phi(first[1], 48)),                              // 50
        v(Ty::V(Scalar::U32, 2), Op::Compose(vec![ValueId(49), ValueId(50)])), // 51
        v(Ty::U64, Op::Bitcast(ValueId(51))),                       // 52
    ]);
    let all: Vec<ValueId> = (0..41).map(ValueId).collect();
    let block = |ids: Vec<ValueId>| Block::new(ExecMask(ValueId(0)), ids, Terminator::Return);
    m.blocks = vec![
        block(all),
        block((41..49).map(ValueId).collect()),
        block(vec![]),
        block((49..53).map(ValueId).collect()),
    ];
    m
}

#[test]
fn code_address_reads_a_first_lane_phi_arm_at_its_lane_read() {
    let m = first_lane_phi_address(same_first_lane(), 35, [36, 37]);
    let a = code_address(&m, ValueId(52), None).unwrap().unwrap();
    assert_eq!((a.pc, a.constant), (8, 0x10));
    let Some(CodeTerm::Phi { block, arms }) = &a.dynamic else { panic!("{a:?}") };
    assert_eq!(*block, BlockId(3));
    assert_eq!(
        arms,
        &vec![
            (
                from(1),
                CodeArm::Pc {
                    delta: 4 + 0x3f4 - 8 - 0x10,
                    term: Some(CodeTerm::FirstLane {
                        term: Box::new(CodeTerm::Dword((ValueId(16), 0))),
                        read: ValueId(36),
                        lane: ValueId(32),
                    }),
                }
            ),
            (from(2), CodeArm::Pc { delta: 0, term: None }),
        ]
    );
    let other_mask = [
        Op::Mask(MaskOp::Any, Args::new(&[ValueId(40)])),
        Op::Mask(MaskOp::FindLsb, Args::new(&[ValueId(40)])),
        Op::Select { condition: ValueId(33), yes: ValueId(34), no: ValueId(5) },
    ];
    for (m, why) in [
        (first_lane_phi_address(other_mask, 35, [36, 37]), "dwords read at the first lanes of different masks"),
        (first_lane_phi_address(same_first_lane(), 5, [36, 37]), "a constant lane is no first-lane read"),
    ] {
        let a = code_address(&m, ValueId(52), None).unwrap().unwrap();
        assert_eq!(arm_deltas(&a), vec![None, Some(0)], "{why}");
    }
    let mut m = first_lane_phi_address(same_first_lane(), 35, [36, 37]);
    m.values[0].op = Op::Input(Input::UserSgpr(2));
    m.values[0].ty = Ty::U64;
    let a = code_address(&m, ValueId(52), None).unwrap().unwrap();
    assert_eq!(arm_deltas(&a), vec![None, Some(0)], "a first-lane read of a root address holds no PC");
}


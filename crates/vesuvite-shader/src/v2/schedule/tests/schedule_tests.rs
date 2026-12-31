use super::super::trace_effects::{handle_shared, image_coord_shared};
use super::super::trace_exchange::trace_scratch_slot_id;
use super::super::trace_tables::{
    BITWISE_AND, BITWISE_XOR, EXT_INST, I_ADD, I_MUL, IdTable, Operand, OperandMap, Seen, StepIndex, UseTable,
    export_word_sharing,
};
use super::super::{
    Action, EffectBinding, EffectKind, EmissionTrace, EmittedLayout, GuardShape, Lanes, Step, Waterfall,
    WaveSchedule, lanes_implied,
};
use crate::HwStage;
use crate::v2::cfg::{BlockId, StructuredNode, Terminator};
use crate::v2::contracts::{WaveModel, WavePlan};
use crate::v2::ir::{
    Address, AtomicOp, DescKind, ExecMask, ExportTarget, FxMap, ImageOp, IoOp, LodMode, MaskOp, MemAccess,
    MemOp, MemSpace, Module, Op, ResourceProvenance, SampleKind, Ty, ValueId, Width,
};
use crate::v2::wave::barriers::BarrierPlan;
use crate::v2::wave::dependence::address_operands;
use crate::v2::wave::lower::SliceOwner;
use crate::v2::wave::pairs::PairPlan;

#[test]
fn single_owner_schedule_uses_native_and_workgroup_lanes_only() {
    use crate::v2::ir::{EffectId, HostOp, ResourceProvenance};
    use crate::v2::wave::build::*;
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let d = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 1, kind: crate::ResourceType::Uav }));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let private = b.effect(0, |after| buffer_load(after, d, zero, ValueId(0), true));
    let shared = b.effect(0, |after| buffer_load(after, d, zero, ValueId(0), true));
    let x = b.value(0, Ty::U32, Op::Loaded(EffectId(private)));
    let store = b.effect(0, |after| {
        let Op::Mem(mut a) = buffer_load(after, d, zero, ValueId(0), true) else { unreachable!() };
        a.op = MemOp::Store;
        a.data = args(&[x]);
        a.result = None;
        Op::Mem(a)
    });
    let bcast = b.effect(0, |after| Op::Host(HostOp::LeaderBroadcastStore { after, slot: 0, value: x }));
    let fence = b.effect(0, barrier);
    b.close_effect_phis();
    b.m.verify().unwrap();
    let mut flags = vec![true; b.m.values.len()];
    for v in [private, x, store] {
        flags[v.index()] = false;
    }
    let pairs = PairPlan {
        logical: [128, 1, 1],
        physical: [64, 1, 1],
        shared: flags,
        ordered: Vec::new(),
        coalesced: Vec::new(),
        serial: Vec::new(),
        stores: Vec::new(),
        lane_proofs: Vec::new(),
    };
    let owners = |model, pairs: Option<&PairPlan>, v: ValueId| -> Vec<Lanes> {
        let s = WaveSchedule::lower(&b.m, model, &BarrierPlan::default(), pairs);
        s.blocks.iter().flat_map(|b| &b.steps).filter(|s| s.value == v).map(|s| s.lanes).collect()
    };
    let paired = Some(&pairs);
    assert_eq!(owners(WaveModel::LanePairs, paired, private), [Lanes::Native]);
    assert_eq!(owners(WaveModel::LanePairs, paired, shared), [Lanes::Native]);
    assert_eq!(owners(WaveModel::LanePairs, paired, store), [Lanes::Native]);
    assert_eq!(owners(WaveModel::LanePairs, paired, bcast), [Lanes::Native]);
    assert_eq!(owners(WaveModel::LanePairs, paired, fence), [Lanes::Workgroup]);
    assert_eq!(owners(WaveModel::Native(Width::W64), None, private), [Lanes::Native]);
    assert_eq!(Action::of(&b.m.values[bcast.index()].op), Action::Other);
    let sched = WaveSchedule::lower(&b.m, WaveModel::LanePairs, &BarrierPlan::default(), paired);
    assert!(sched.broadcast_loads.contains(&store), "LeaderBroadcastStore.after populates broadcast_loads");
}

#[test]
fn operand_roots_stay_in_their_half_unless_shared() {
    let mut map = OperandMap::default();
    let data = Operand::Word(ValueId(3), 0);
    let (lo, hi) = (SliceOwner::Slice(0), SliceOwner::Slice(1));
    assert!(map.bind(lo, data, 13, false));
    assert!(map.bind(lo, data, 13, false));
    assert!(!map.bind(lo, data, 15, false), "one operand, one root");
    assert!(map.bind(hi, data, 15, false));
    assert!(map.bind(lo, Operand::Word(ValueId(4), 0), 13, false), "effects may read one root");
    assert!(!map.bind(hi, Operand::Word(ValueId(4), 0), 13, false), "never the other half's");
    let shared = Operand::Word(ValueId(5), 0);
    assert!(map.bind(lo, shared, 20, true));
    assert!(map.bind(hi, shared, 20, true));
    let varying = Operand::Address(ValueId(6), 0);
    assert!(map.bind(lo, varying, 21, false));
    assert!(!map.bind(hi, varying, 21, false));
    assert!(map.bind(lo, Operand::Word(ValueId(7), 0), 22, false));
    assert!(!map.bind(hi, Operand::Word(ValueId(8), 0), 22, true), "a private root never becomes shared");
}

#[test]
fn a_serial_atomic_binds_one_atomic_of_its_own_opcode_pointer_and_result() {
    let step = Step { value: ValueId(1), lanes: Lanes::Native, action: Action::Atomic, exec: None, guard: None };
    let waterfall = Waterfall { remaining: [10, 11], returned: [12, 13] };
    let b = EffectBinding {
        step,
        predicate: 9,
        kind: EffectKind::SerialAtomic { op: 230, value: 14, waterfall },
        words: vec![(20, 21)],
    };
    let atomic = |op, pointer, result| Seen::Atomic {
        op,
        pointer,
        result,
        scope: 0,
        semantics: [0; 2],
        value: None,
        comparator: None,
    };
    assert_eq!(b.elements(), 1, "one elected atomic per round");
    assert!(b.element(0, &atomic(230, 20, 21)));
    assert!(!b.element(1, &atomic(230, 20, 21)), "no second atomic");
    assert!(!b.element(0, &atomic(229, 20, 21)), "the IR operation's opcode");
    assert!(!b.element(0, &atomic(230, 22, 21)), "its own pointer");
    assert!(!b.element(0, &atomic(227, 20, 21)), "a compare-exchange loop's atomic load is not the binding");
}

#[test]
fn export_words_share_per_channel_only_when_one_datum_feeds_each() {
    let shared = |d: ValueId| d.0 == 2;
    let data = [ValueId(1), ValueId(2), ValueId(3)];
    assert_eq!(export_word_sharing(&data, 3, shared), [false, true, false]);
    assert_eq!(export_word_sharing(&[ValueId(2)], 2, shared), [true, true]);
    assert_eq!(export_word_sharing(&[ValueId(1)], 2, shared), [false, false], "a mixed word is private");
    assert_eq!(export_word_sharing(&data, 2, shared), [false, false], "a length mismatch never shares per channel");
}

#[test]
fn an_image_coordinate_shares_by_its_coords_alone_unless_a_texel_offset_shifts_it() {
    let sample = |coords: &[u32], offset: Option<u32>, lod: Option<u32>, descriptor: Option<u32>| MemAccess {
        after: crate::v2::ir::EffectId(ValueId(0)),
        op: MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Lod, clamp: false }),
        space: MemSpace::Image,
        descriptor: descriptor.map(ValueId),
        sampler: None,
        address: Address::Image {
            coords: coords.iter().map(|&c| ValueId(c)).collect(),
            offset: offset.map(ValueId),
            bias: None,
            compare: None,
            lod: lod.map(ValueId),
            gradients: Vec::new(),
        },
        data: crate::v2::ir::Args::new(&[]),
        result: None,
        format: None,
        dmask: 15,
        flags: Default::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    };
    let coord = Operand::Address(ValueId(9), 0);
    let both_halves = |shared: bool| {
        let mut map = OperandMap::default();
        map.bind(SliceOwner::Slice(0), coord, 40, shared) && map.bind(SliceOwner::Slice(1), coord, 40, shared)
    };
    // ValueIds 1 and 2 are pair-shared coords; 3 is a lane-varying lod, 4 a varying descriptor, 5 a varying offset.
    let shared = |v: &ValueId| matches!(v.0, 1 | 2);
    let lod_varies = sample(&[1, 2], None, Some(3), None);
    assert!(!address_operands(&lod_varies).iter().all(shared), "the whole address varies");
    assert!(image_coord_shared(&lod_varies, shared), "the coordinate does not read the lod");
    assert!(both_halves(image_coord_shared(&lod_varies, shared)), "one shared coordinate id binds in both halves");
    let descriptor_varies = sample(&[1, 2], None, None, Some(4));
    assert!(image_coord_shared(&descriptor_varies, shared));
    assert!(!handle_shared(&descriptor_varies, shared), "the handle itself still varies");
    let coords_vary = sample(&[1, 3], None, Some(2), None);
    assert!(!image_coord_shared(&coords_vary, shared));
    assert!(!both_halves(image_coord_shared(&coords_vary, shared)), "a varying coordinate never binds in both halves");
    let offset_varies = sample(&[1, 2], Some(5), None, None);
    assert!(!image_coord_shared(&offset_varies, shared), "a dynamic offset shifts the coordinate");
    let offset_shared = sample(&[1, 2], Some(2), Some(3), None);
    assert!(!image_coord_shared(&offset_shared, shared), "the shift also reads the lod and the image size");
}

#[test]
fn pixel_image_reads_run_on_helpers_but_writes_never_do() {
    use crate::v2::ir::{Args, Value};
    let module = |stage| Module {
        stage,
        guest: Width::W64,
        entry: BlockId(0),
        blocks: Vec::new(),
        values: [
            Op::EntryExec,
            Op::Mask(MaskOp::Wqm, Args::new(&[ValueId(0)])),
            Op::Mask(MaskOp::Helpers, Args::new(&[])),
            Op::Mask(MaskOp::AndN2, Args::new(&[ValueId(0), ValueId(2)])),
            Op::Bits(1),
        ]
        .into_iter()
        .map(|op| Value { offset: 0, ty: Ty::Mask, op, guard: None })
        .collect(),
        regions: Vec::new(),
        workgroup_size: None,
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Default::default(),
    };
    let access = |op| {
        Op::Mem(Box::new(MemAccess {
            after: crate::v2::ir::EffectId(ValueId(0)),
            op,
            space: MemSpace::Image,
            descriptor: None,
            sampler: None,
            address: Address::None,
            data: Args::new(&[]),
            result: None,
            format: None,
            dmask: 1,
            flags: Default::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        }))
    };
    let sample = |lod| MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod, clamp: false });
    let reads = [sample(LodMode::Implicit), sample(LodMode::Bias), MemOp::Image(ImageOp::GetLod), MemOp::Image(ImageOp::GetResinfo)];
    let writes = [
        MemOp::Image(ImageOp::Store { mip: false }),
        MemOp::Image(ImageOp::Load { mip: false }),
        MemOp::Atomic { op: AtomicOp::Add, returns: true },
        MemOp::Load,
    ];
    let ps = module(HwStage::Ps);
    for mask in [ValueId(0), ValueId(3)] {
        for op in reads {
            assert!(lanes_implied(&ps, &access(op), mask), "{op:?} under {mask:?}: helpers derive the quad");
        }
        for op in writes {
            assert!(!lanes_implied(&ps, &access(op), mask), "{op:?} under {mask:?}: helpers never write or load raw");
        }
    }
    assert!(!lanes_implied(&ps, &access(reads[2]), ValueId(4)), "a narrowed mask still tests its lanes");
}

#[test]
fn id_table_and_use_table_handle_dense_and_overflow_ids() {
    let mut ids: IdTable<u32> = IdTable::with_bound(64);
    ids.insert(5, 50);
    assert_eq!(ids.get(&5), Some(&50));
    let huge = (1u32 << 20) + 99;
    ids.insert(huge, 999);
    assert_eq!(ids.get(&huge), Some(&999));
    assert_eq!(ids.get(&(huge + 1)), None);

    let mut uses = UseTable::with_bound(128);
    uses.bump(10, 42);
    uses.bump(10, 43);
    assert_eq!(uses.get(&10), Some(&(2, 43)));
    uses.bump(u32::MAX, 7);
    assert_eq!(uses.get(&u32::MAX), None, "out-of-bound literal ids are ignored without allocating");
}

#[test]
fn scratch_slot_id_traces_only_affine_iadd_imul_and_ignores_ext_inst_literals() {
    let mut collective: FxMap<u32, (u16, &[u32])> = FxMap::default();
    let slot_loads: FxMap<u32, u64> = [(50, 0), (438, 0)].into_iter().collect();
    collective.insert(73, (BITWISE_XOR, &[50, 43]));
    collective.insert(428, (EXT_INST, &[170, 73, 426]));
    collective.insert(473, (BITWISE_AND, &[428, 472]));
    collective.insert(474, (I_MUL, &[473, 43]));
    collective.insert(475, (I_ADD, &[474, 71]));
    collective.insert(464, (I_MUL, &[438, 49]));
    collective.insert(465, (I_ADD, &[463, 464]));
    collective.insert(476, (I_ADD, &[465, 475]));
    collective.insert(477, (I_ADD, &[476, 8]));
    assert_eq!(
        trace_scratch_slot_id(&collective, &slot_loads, 477),
        Some(438),
        "OpExtInst FindILsb literal 73 must not collide with SSA id 73",
    );
    collective.insert(500, (I_MUL, &[73, 49]));
    assert_eq!(
        trace_scratch_slot_id(&collective, &slot_loads, 500),
        None,
        "toggled slot (BITWISE_XOR) must not pass as the raw slot_id",
    );
}

#[test]
fn step_index_matches_linear_scan_with_duplicates_and_advancing_cursor() {
    let mk = |v: u32, lanes: Lanes, action: Action| Step {
        value: ValueId(v),
        lanes,
        action,
        exec: None,
        guard: None,
    };
    let s0 = mk(1, Lanes::Native, Action::Load);
    let s1 = mk(2, Lanes::Workgroup, Action::Barrier);
    let s2 = mk(3, Lanes::Native, Action::Store);
    let s3 = mk(4, Lanes::Native, Action::Store);
    let absent = mk(99, Lanes::Native, Action::Atomic);
    let steps = vec![s0, s1, s2, s1, s3, s2, s1];
    let index = StepIndex::of(&steps);
    for cursor in 0..=steps.len() {
        for q in [s0, s1, s2, s3, absent] {
            let linear = (cursor..steps.len()).find(|&i| steps[i] == q);
            assert_eq!(index.find_from(&q, cursor), linear, "cursor={cursor} query={q:?}");
        }
    }
}

#[test]
fn sink_single_use_alu_respects_dominance_loops_and_pressure() {
    use crate::v2::cfg::{Block, Edge};
    use crate::v2::ir::{Args, IntOp, Interface, Scalar, Value};
    let val = |ty: Ty, op: Op| Value { offset: 0, ty, op, guard: None };
    let e0 = ExecMask(ValueId(0));
    let m = Module {
        stage: HwStage::Cs,
        guest: Width::W64,
        entry: BlockId(0),
        workgroup_size: Some([64, 1, 1]),
        values: vec![
            val(Ty::Mask, Op::EntryExec),                                                // 0
            val(Ty::Effect, Op::EntryEffect),                                            // 1
            val(Ty::U32, Op::Bits(1)),                                                   // 2
            val(Ty::U32, Op::Bits(2)),                                                   // 3
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(2), ValueId(3)]))),     // 4: intra-block sinkable
            val(Ty::U32, Op::Bits(99)),                                                  // 5: filler between 4 and 6
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(4), ValueId(5)]))),     // 6: user of 4
            val(Ty::V(Scalar::U32, 4), Op::Compose(vec![ValueId(2); 4])),                // 7: dying v4
            val(Ty::U32, Op::Extract { value: ValueId(7), index: 0 }),                    // 8: extract of dying v4 (must NOT sink)
            val(Ty::U32, Op::Bits(7)),                                                   // 9: filler
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(8), ValueId(9)]))),     // 10: user of 8
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(2), ValueId(2)]))),     // 11: cross-block sinkable to b1
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(3), ValueId(3)]))),     // 12: used inside loop b2 (must NOT sink)
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(11), ValueId(6)]))),    // 13: in b1
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(12), ValueId(13)]))),   // 14: in loop b2
            val(Ty::S(Scalar::Bool), Op::Bits(0)),                                       // 15: loop exit cond
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(10), ValueId(14)]))),   // 16: in merge b3
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(16), ValueId(6)]))),    // 17: second use of 6 so 6 stays in b0
        ],
        blocks: vec![
            Block::new(
                e0,
                (0..=12).map(ValueId).collect(),
                Terminator::Jump(Edge { to: BlockId(1), exec: e0 }),
            ),
            Block::new(
                e0,
                vec![ValueId(13)],
                Terminator::Jump(Edge { to: BlockId(2), exec: e0 }),
            ),
            Block::new(
                e0,
                vec![ValueId(14), ValueId(15)],
                Terminator::If {
                    condition: ValueId(15),
                    yes: Edge { to: BlockId(2), exec: e0 },
                    no: Edge { to: BlockId(3), exec: e0 },
                },
            ),
            Block::new(e0, vec![ValueId(16), ValueId(17)], Terminator::Return),
        ],
        regions: vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Block(BlockId(1)),
            StructuredNode::Loop {
                header: BlockId(2),
                body: vec![],
                exit: vec![],
                continuing: BlockId(2),
                merge: BlockId(3),
            },
            StructuredNode::Return(BlockId(3)),
        ],
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    };
    let sched = WaveSchedule::lower(&m, WaveModel::Native(Width::W64), &BarrierPlan::default(), None);
    let b0: Vec<ValueId> = sched.blocks[0].steps.iter().map(|s| s.value).collect();
    let b1: Vec<ValueId> = sched.blocks[1].steps.iter().map(|s| s.value).collect();
    let b2: Vec<ValueId> = sched.blocks[2].steps.iter().map(|s| s.value).collect();
    let p4 = b0.iter().position(|&v| v == ValueId(4)).expect("4 in b0");
    let p6 = b0.iter().position(|&v| v == ValueId(6)).expect("6 in b0");
    assert_eq!(p4 + 1, p6, "single-use intra-block ALU must sink right before its user");
    let p8 = b0.iter().position(|&v| v == ValueId(8)).expect("8 in b0");
    let p9 = b0.iter().position(|&v| v == ValueId(9)).expect("9 in b0");
    assert!(p8 < p9, "Extract of dying v4 must NOT sink past filler");
    assert!(!b0.contains(&ValueId(11)), "11 must sink out of b0 into dominated b1");
    assert_eq!(b1, vec![ValueId(11), ValueId(13)], "11 must land right before 13 in b1");
    assert!(b0.contains(&ValueId(12)), "12 must NOT sink into deeper loop b2");
    assert!(!b2.contains(&ValueId(12)), "12 must stay outside loop b2");
}

#[test]
fn sink_single_use_alu_does_not_sink_butterfly_reduction_past_demote() {
    use crate::v2::cfg::Block;
    use crate::v2::ir::{Args, DppCtrl, EffectId, ExportFormat, IntOp, Interface, IoAccess, LaneOp, Value};
    let val = |ty: Ty, op: Op| Value { offset: 0, ty, op, guard: None };
    let e0 = ExecMask(ValueId(0));
    let m = Module {
        stage: HwStage::Ps,
        guest: Width::W64,
        entry: BlockId(0),
        workgroup_size: None,
        values: vec![
            val(Ty::Mask, Op::EntryExec),                                                             // 0
            val(Ty::Effect, Op::EntryEffect),                                                         // 1
            val(Ty::U32, Op::Bits(7)),                                                                // 2: input x
            val(Ty::U32, Op::Bits(0)),                                                                // 3: default
            val(
                Ty::U32,
                Op::Lane(
                    LaneOp::Dpp {
                        ctrl: DppCtrl::Lanes8([1, 0, 3, 2, 5, 4, 7, 6]),
                        row_mask: 0xf,
                        bank_mask: 0xf,
                        bound_ctrl: true,
                        fetch_inactive: false,
                    },
                    Args::new(&[ValueId(2), ValueId(3)]),
                ),
            ),                                                                                        // 4: butterfly step
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(2), ValueId(4)]))),                  // 5: reduction
            val(
                Ty::Effect,
                Op::Io(Box::new(IoAccess { after: EffectId(ValueId(1)), op: IoOp::Demote, lanes: e0, guard: None })),
            ),                                                                                        // 6: Demote
            val(
                Ty::Effect,
                Op::Io(Box::new(IoAccess {
                    after: EffectId(ValueId(6)),
                    op: IoOp::Export {
                        target: ExportTarget::Mrt(0),
                        format: ExportFormat::Full32,
                        data: vec![ValueId(5), ValueId(2), ValueId(2), ValueId(2)],
                        channels: 0xf,
                        done: true,
                        valid_mask: true,
                        slot: None,
                    },
                    lanes: e0,
                    guard: None,
                })),
            ),                                                                                        // 7: sole export
        ],
        blocks: vec![Block::new(e0, (0..8).map(ValueId).collect(), Terminator::Return)],
        regions: vec![StructuredNode::Return(BlockId(0))],
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    };
    let sched = WaveSchedule::lower(&m, WaveModel::Native(Width::W64), &BarrierPlan::default(), None);
    let b0: Vec<ValueId> = sched.blocks[0].steps.iter().map(|s| s.value).collect();
    let p_red = b0.iter().position(|&v| v == ValueId(5)).expect("reduction in b0");
    let p_demote = b0.iter().position(|&v| v == ValueId(6)).expect("demote in b0");
    assert!(p_red < p_demote, "butterfly reduction must stay before Demote");
}

#[test]
fn pair_shared_admits_host_allocated_shared_values_only() {
    use super::super::pair_shared;
    use crate::v2::wave::lower::{HalfOrigin, SliceOwner};
    let pairs = PairPlan {
        logical: [64, 1, 1],
        physical: [32, 1, 1],
        shared: vec![true, false],
        ordered: Vec::new(),
        coalesced: Vec::new(),
        serial: Vec::new(),
        stores: Vec::new(),
        lane_proofs: Vec::new(),
    };
    let origins = vec![
        HalfOrigin { guest: Some(ValueId(0)), owner: SliceOwner::Shared },
        HalfOrigin { guest: Some(ValueId(1)), owner: SliceOwner::Slice(0) },
        HalfOrigin { guest: None, owner: SliceOwner::Shared },
        HalfOrigin { guest: None, owner: SliceOwner::Slice(0) },
    ];
    assert!(pair_shared(&pairs, &origins, ValueId(0)), "guest-backed shared value stays shared");
    assert!(!pair_shared(&pairs, &origins, ValueId(1)), "guest-backed per-slice value stays private");
    assert!(pair_shared(&pairs, &origins, ValueId(2)), "host-allocated SliceOwner::Shared value must be pair-shared");
    assert!(!pair_shared(&pairs, &origins, ValueId(3)), "host-allocated SliceOwner::Slice value must not be pair-shared");
}

#[test]
fn open_diamond_rejects_guard_on_already_guarded_read() {
    use crate::ResourceType;
    use crate::v2::ir::{EffectId, ImageDim, ImageShape, IntOp, MemFlags, Scalar, SysValue};
    use crate::v2::wave::Wave;
    use crate::v2::wave::build::{Build, args, caps, cmp_lt, lds_store, options};
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let desc = b.value(
        0,
        Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false })),
        Op::Descriptor(ResourceProvenance::Heap { index: k0, kind: ResourceType::Srv }),
    );
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred])));
    let img_load = |after: EffectId, x: ValueId| {
        Op::Mem(Box::new(MemAccess {
            after,
            space: MemSpace::Image,
            op: MemOp::Image(ImageOp::Load { mip: true }),
            descriptor: Some(desc),
            sampler: None,
            address: Address::Image {
                coords: vec![x, k0],
                lod: Some(k0),
                bias: None,
                compare: None,
                offset: None,
                gradients: Vec::new(),
            },
            data: args(&[]),
            result: Some(Ty::V(Scalar::U32, 4)),
            format: None,
            dmask: 0xf,
            flags: MemFlags::default(),
            lanes: ExecMask(mask),
            guard: None,
            view: None,
        }))
    };
    let r0 = b.effect(0, |a| img_load(a, k0));
    let l0 = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(r0)));
    let e0 = b.value(0, Ty::U32, Op::Extract { value: l0, index: 0 });
    let r1 = b.effect(0, |a| img_load(a, k1));
    let l1 = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(r1)));
    let e1 = b.value(0, Ty::U32, Op::Extract { value: l1, index: 0 });
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[e0, e1])));
    b.effect(0, |a| lds_store(a, k0, sum));
    b.m.lds_bytes = 64;
    b.close_effect_phis();

    let plan = WavePlan::lower(&Wave, b.m, options(caps(Width::W32, true))).unwrap();
    let guarded = plan
        .schedule()
        .blocks
        .iter()
        .flat_map(|sb| sb.steps.iter().copied())
        .find(|s| plan.host().mem_meta.mem_plan.get(&s.value).is_some_and(|p| p.already_guarded))
        .expect("coalesce_guards must mark coalesced reads already_guarded");
    let blocks: Vec<(BlockId, u32)> = plan
        .schedule()
        .blocks
        .iter()
        .enumerate()
        .map(|(i, sb)| (sb.block, (i + 1) as u32))
        .collect();
    let claim = GuardShape { step: guarded, header: 100, predicate: 101, body: 102, merge: 103 };
    let layout = EmittedLayout { blocks, guards: vec![claim], ..EmittedLayout::default() };
    let mut trace = EmissionTrace::new(&plan, &[], &layout, 256).expect("trace initializes");
    assert!(!trace.needs_guard(&guarded), "already_guarded read must not require a guard diamond");
    assert!(!trace.open_diamond(claim), "open_diamond must reject a GuardShape on an already_guarded read");
}

#[test]
fn emission_trace_accepts_host_loop_report_writes() {
    use crate::v2::cfg::Edge;
    use crate::v2::contracts::LoopPolicy;
    use crate::v2::ir::{HostOp, Input, IntOp};
    use crate::v2::wave::Wave;
    use crate::v2::wave::build::{Build, args, caps, cmp_lt, edge_id, lds_store, options};
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    b.m.lds_bytes = 64;
    let [head, body, brk, latch, cont, merge] = [b.block(), b.block(), b.block(), b.block(), b.block(), b.block()];
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let bound = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    b.jump(0, head);
    let i = b.phi(head, Ty::U32);
    b.jump(head, body);
    let next = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    let stay = b.value(body, Ty::BOOL, cmp_lt(next, bound));
    b.branch(body, stay, latch, brk);
    b.jump(latch, cont);
    let to = |t: usize| Edge { to: BlockId(t), exec: ExecMask(ValueId(0)) };
    b.m.blocks[brk].terminator = Terminator::Break(to(merge));
    b.m.blocks[cont].terminator = Terminator::Continue(to(head));
    b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)]);
    for k in [head, body, brk, latch, cont, merge] {
        b.effect_phi(k);
    }
    b.effect(merge, |a| lds_store(a, zero, next));
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![
                StructuredNode::If {
                    header: BlockId(body),
                    yes: Vec::new(),
                    no: vec![StructuredNode::Break(BlockId(brk))],
                    merge: BlockId(latch),
                },
                StructuredNode::Block(BlockId(latch)),
                StructuredNode::Continue(BlockId(cont)),
            ],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];

    let mut opts = options(caps(Width::W32, true));
    opts.loops = LoopPolicy { report_slot: Some(5), ..LoopPolicy::DEFAULT };
    let plan = WavePlan::lower(&Wave, b.m, opts).unwrap();
    let report = plan
        .schedule()
        .blocks
        .iter()
        .flat_map(|sb| sb.steps.iter().copied())
        .find(|s| matches!(plan.module().values[s.value.index()].op, Op::Host(HostOp::LoopReport { .. })))
        .expect("loop_caps must emit a scheduled HostOp::LoopReport step");
    assert_eq!(report.action, Action::Other);
    assert_eq!(report.lanes, Lanes::Native);

    let blocks: Vec<(BlockId, u32)> = plan
        .schedule()
        .blocks
        .iter()
        .enumerate()
        .map(|(idx, sb)| (sb.block, (idx + 1) as u32))
        .collect();
    let layout = EmittedLayout { blocks, ..EmittedLayout::default() };

    let mut trace = EmissionTrace::new(&plan, &[], &layout, 256).expect("trace initializes");
    assert!(!trace.needs_guard(&report), "HostOp::LoopReport must not require an extra guard diamond");
    let at = trace.find(&report).expect("HostOp::LoopReport must appear in EmissionTrace.steps");
    assert_eq!(at, 0, "HostOp::LoopReport is the first effect step before the merge LDS store");
    trace.window = 4;
    assert!(trace.advances(at + 1), "EmissionTrace must accept the 4 StorageBuffer stores of HostOp::LoopReport");

    let mut missing_writes = EmissionTrace::new(&plan, &[], &layout, 256).expect("trace initializes");
    assert!(!missing_writes.advances(at + 1), "EmissionTrace must reject HostOp::LoopReport with zero writes");
}

#[test]
fn leader_broadcast_store_trace_requires_guarded_load_before_workgroup_barrier() {
    use super::super::trace_tables::Def;
    use crate::ResourceType;
    use crate::v2::ir::{EffectId, HostOp, SysValue, TableBounds};
    use crate::v2::wave::Wave;
    use crate::v2::wave::build::{Build, args, barrier, buffer_load, caps, cmp_eq, on_records, options};

    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let desc = b.value(
        0,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Table {
            slot: 1,
            index: zero,
            kind: ResourceType::Uav,
            bounds: TableBounds::Static(1),
        }),
    );
    let read = b.effect(0, |after| buffer_load(after, desc, zero, ValueId(0), false));
    let val = b.value(0, Ty::U32, Op::Loaded(EffectId(read)));
    let eq = b.value(0, Ty::BOOL, cmp_eq(val, zero));
    let bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
    let masked = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bal])));
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[masked])));
    let then = b.block();
    let join = b.block();
    b.branch(0, any, then, join);
    b.effect_phi(then);
    b.effect(then, barrier);
    b.jump(then, join);
    b.effect_phi(join);
    b.effect(join, |after| {
        let Op::Mem(mut st) = buffer_load(after, desc, zero, ValueId(0), false) else { unreachable!() };
        st.op = MemOp::Store;
        st.data = args(&[lane]);
        st.result = None;
        Op::Mem(st)
    });
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(then))],
            no: Vec::new(),
            merge: BlockId(join),
        },
        StructuredNode::Return(BlockId(join)),
    ];

    let mut target = caps(Width::W64, true);
    target.zero_init_workgroup_memory = true;
    let plan = WavePlan::lower(&Wave, on_records(b.m), options(target)).unwrap();
    let owner = *plan
        .schedule()
        .broadcast_loads
        .iter()
        .next()
        .expect("lowered leader broadcast load");
    let blocks: Vec<(BlockId, u32)> = plan
        .schedule()
        .blocks
        .iter()
        .enumerate()
        .map(|(i, sb)| (sb.block, (i + 1) as u32))
        .collect();
    let layout = EmittedLayout {
        blocks,
        broadcasts: vec![(owner, 10)],
        ..EmittedLayout::default()
    };
    let mut trace = EmissionTrace::new(&plan, &[], &layout, 256).expect("trace initializes");
    trace.defs.insert_def(2, Def::TypeWord);
    trace.defs.insert_def(3, Def::TypePointer { storage: 4, pointee: 2 });
    trace.defs.insert_def(4, Def::TypePointer { storage: 6, pointee: 2 });
    trace.defs.insert_value(10, 3, 10, None);
    trace.defs.insert_value(11, 4, 11, None);

    let load_idx = trace
        .steps
        .iter()
        .position(|s| s.value == owner && s.action == Action::Load)
        .expect("scheduled leader load");
    let store_idx = trace
        .steps
        .iter()
        .position(|s| matches!(plan.module().values[s.value.index()].op, Op::Host(HostOp::LeaderBroadcastStore { after, .. }) if after.0 == owner))
        .expect("scheduled leader broadcast store");
    let bar_idx = trace.next_barrier[store_idx];
    assert!(trace.needs_guard(&trace.steps[load_idx]), "raw table broadcast load is bounds-guarded");
    assert!(load_idx < store_idx && store_idx < bar_idx);

    trace.cursor = load_idx;
    assert!(!trace.leader_store(62, 10, owner), "store before guarded load diamond must be rejected");
    trace.cursor = load_idx + 1;
    assert!(trace.leader_store(62, 10, owner), "store after guarded load and before workgroup barrier must pass");
    assert!(!trace.leader_store(61, 10, owner), "non-store opcode must be rejected");
    assert!(!trace.leader_store(62, 11, owner), "non-Workgroup pointer must be rejected");
    trace.cursor = bar_idx + 1;
    assert!(!trace.leader_store(62, 10, owner), "store after broadcast barrier must be rejected");
}

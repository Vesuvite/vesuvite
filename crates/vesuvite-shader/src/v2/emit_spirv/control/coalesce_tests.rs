use super::super::super::cfg::{Block, BlockId, Edge, StructuredNode, Terminator};
use super::super::super::contracts::*;
use super::super::super::ir::*;
use super::super::helpers::fixture::insts;
use super::op;
use crate::{HwStage, ResourceType};

fn val(ty: Ty, op: Op) -> Value {
    Value { offset: 0, ty, op, guard: None }
}

fn base_options(pair_lanes: bool) -> V2Options {
    V2Options {
        pair_lanes,
        ..V2Options::for_tests(TargetCaps {
            pin32_stages: 1 << 7,
            profile: SpirvProfile::new(true, false, true, false, true, true),
            ..TargetCaps::for_tests(if pair_lanes { Width::W32 } else { Width::W64 })
        })
    }
}

fn img_load(after: u32, desc: u32, x: u32, y: u32, lod: u32, lanes: u32) -> Op {
    Op::Mem(Box::new(MemAccess {
        after: EffectId(ValueId(after)),
        op: MemOp::Image(ImageOp::Load { mip: true }),
        space: MemSpace::Image,
        descriptor: Some(ValueId(desc)),
        sampler: None,
        address: Address::Image {
            coords: vec![ValueId(x), ValueId(y)],
            offset: None,
            bias: None,
            compare: None,
            lod: Some(ValueId(lod)),
            gradients: Vec::new(),
        },
        data: Args::new(&[]),
        result: Some(Ty::V(Scalar::U32, 4)),
        format: None,
        dmask: 0xf,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(lanes)),
        guard: None,
        view: None,
    }))
}

fn three_guarded_image_reads_module() -> Module {
    let e0 = ExecMask(ValueId(0));
    let values = vec![
        val(Ty::Mask, Op::EntryExec),                                                            // 0
        val(Ty::Effect, Op::EntryEffect),                                                        // 1
        val(Ty::U32, Op::Bits(0)),                                                               // 2: slot/lod/coord 0
        val(Ty::U32, Op::Bits(1)),                                                               // 3: +1
        val(Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false })), Op::Descriptor(ResourceProvenance::Heap { index: ValueId(2), kind: ResourceType::Srv })), // 4
        val(Ty::S(Scalar::Bool), Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[ValueId(2), ValueId(2)]))), // 5
        val(Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[ValueId(5)]))),                       // 6: guarded mask
        val(Ty::Effect, img_load(1, 4, 2, 2, 2, 6)),                                             // 7: read 1
        val(Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(ValueId(7)))),                            // 8
        val(Ty::U32, Op::Extract { value: ValueId(8), index: 0 }),                               // 9
        val(Ty::F32, Op::Bitcast(ValueId(9))),                                                   // 10
        val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(2), ValueId(3)]))),                 // 11: coord for read 2
        val(Ty::Effect, img_load(7, 4, 11, 2, 2, 6)),                                            // 12: read 2
        val(Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(ValueId(12)))),                           // 13
        val(Ty::U32, Op::Extract { value: ValueId(13), index: 0 }),                              // 14
        val(Ty::F32, Op::Bitcast(ValueId(14))),                                                  // 15
        val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(11), ValueId(3)]))),                // 16: coord for read 3
        val(Ty::Effect, img_load(12, 4, 16, 2, 2, 6)),                                           // 17: read 3
        val(Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(ValueId(17)))),                           // 18
        val(Ty::U32, Op::Extract { value: ValueId(18), index: 0 }),                              // 19
        val(Ty::F32, Op::Bitcast(ValueId(19))),                                                  // 20
        val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(9), ValueId(14)]))),                // 21
        val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(21), ValueId(19)]))),               // 22
        val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(22), ValueId(3)]))),                // 23
        val(
            Ty::Effect,
            Op::Io(Box::new(IoAccess {
                after: EffectId(ValueId(17)),
                op: IoOp::Export {
                    target: ExportTarget::Mrt(0),
                    format: ExportFormat::Full32,
                    data: vec![ValueId(23); 4],
                    channels: 0xf,
                    done: true,
                    valid_mask: true,
                    slot: None,
                },
                lanes: e0,
                guard: None,
            })),
        ),
    ];
    Module {
        stage: HwStage::Ps,
        guest: Width::W64,
        entry: BlockId(0),
        workgroup_size: None,
        blocks: vec![Block::new(e0, (0..values.len() as u32).map(ValueId).collect(), Terminator::Return)],
        values,
        regions: vec![StructuredNode::Return(BlockId(0))],
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    }
}

#[test]
fn coalesces_three_same_predicate_guarded_image_reads_into_one_diamond() {
    let m = three_guarded_image_reads_module();
    let req = RouteRequest {
        model: WaveModel::Native(Width::W64),
        pin: None,
        remap: Remap::Identity,
        physical: None,
        barriers: BarrierTrace(vec![]),
        convergence: Convergence::Maximal,
        quad_derivatives: false,
        dead: vec![],
        fp32_mode: EntryFp32Mode::Unconstrained,
    };
    let plan = WavePlan::seal(CertifiedRoute::certify(crate::v2::records_fixture::on_records(m), base_options(false), req).unwrap());
    let enc = super::super::Emitter.encode(&plan).unwrap();
    assert!(
        enc.layout.guards.is_empty(),
        "3 same-predicate image reads coalesced in IR must emit no per-effect GuardShape"
    );
    let image_reads: Vec<ValueId> = plan
        .module()
        .values
        .iter()
        .enumerate()
        .filter_map(|(i, v)| {
            matches!(&v.op, Op::Mem(a) if matches!(a.op, MemOp::Image(ImageOp::Load { .. })))
                .then_some(ValueId(i as u32))
        })
        .collect();
    assert_eq!(image_reads.len(), 3, "expected 3 image reads in lowered module");
    for id in image_reads {
        assert!(
            plan.host().mem_meta.mem_plan.get(&id).is_some_and(|p| p.already_guarded),
            "image read {id:?} must be marked already_guarded"
        );
    }
    plan.check_emission(&enc).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
}

#[test]
fn lane_pairs_does_not_coalesce_paired_image_guards() {
    let mut m = three_guarded_image_reads_module();
    m.stage = HwStage::Cs;
    m.workgroup_size = Some([64, 1, 1]);
    m.values.pop();
    m.blocks[0].instructions.pop();
    let req = RouteRequest {
        model: WaveModel::LanePairs,
        pin: Some(Width::W32),
        remap: Remap::PairBy32,
        physical: Some([32, 1, 1]),
        barriers: BarrierTrace(vec![]),
        convergence: Convergence::Maximal,
        quad_derivatives: false,
        dead: vec![],
        fp32_mode: EntryFp32Mode::Unconstrained,
    };
    let plan = WavePlan::seal(CertifiedRoute::certify(m, base_options(true), req).unwrap());
    let enc = super::super::Emitter.encode(&plan).unwrap();
    assert!(
        !plan.host().mem_meta.mem_plan.values().any(|p| p.already_guarded),
        "LanePairs must never coalesce paired guards"
    );
    assert_eq!(
        enc.layout.guards.len(),
        6,
        "3 paired image reads must emit 6 uncoalesced guards"
    );
    plan.check_emission(&enc).unwrap();
}

#[test]
fn cross_block_word_mask_predicate_not_cached_eagerly_and_ballot_stays_ballot_free() {
    use super::super::super::cfg::EdgeId;
    let e0 = ExecMask(ValueId(0));
    let values = vec![
        val(Ty::Mask, Op::EntryExec),                                                            // 0
        val(Ty::Effect, Op::EntryEffect),                                                        // 1
        val(Ty::U32, Op::Bits(0)),                                                               // 2
        val(Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false })), Op::Descriptor(ResourceProvenance::Heap { index: ValueId(2), kind: ResourceType::Srv })), // 3
        val(Ty::Mask, Op::Bits(0x5555_5555_5555_5555)),                                          // 4: LaneBool::Word in b0
        val(Ty::S(Scalar::Bool), Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[ValueId(2), ValueId(2)]))), // 5
        val(Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[ValueId(5)]))),                       // 6: Ballot mask
        val(Ty::S(Scalar::Bool), Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(6)]))),           // 7: MaskOp::LaneBit on Ballot
        val(Ty::Effect, Op::Phi(vec![(EdgeId { from: BlockId(0), successor: 0 }, ValueId(1))])), // 8: b1 effect phi
        val(Ty::Effect, img_load(8, 3, 2, 2, 2, 4)),                                             // 9: cross-block use of Word mask 4
        val(Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(ValueId(9)))),                            // 10
        val(Ty::U32, Op::Extract { value: ValueId(10), index: 0 }),                              // 11
        val(Ty::U32, Op::Select { condition: ValueId(7), yes: ValueId(11), no: ValueId(2) }),    // 12
        val(
            Ty::Effect,
            Op::Mem(Box::new(MemAccess {
                after: EffectId(ValueId(9)),
                op: MemOp::Store,
                space: MemSpace::Global,
                descriptor: None,
                sampler: None,
                address: Address::Pointer { address: ValueId(14), offset: None, constant: 0 },
                data: Args::new(&[ValueId(12)]),
                result: None,
                format: None,
                dmask: 0,
                flags: MemFlags::default(),
                lanes: e0,
                guard: None,
                view: None,
            })),
        ),
        val(Ty::S(Scalar::U64), Op::Bits(0x1000)),                                               // 14: store addr
    ];
    let m = Module {
        stage: HwStage::Cs,
        guest: Width::W64,
        entry: BlockId(0),
        workgroup_size: Some([64, 1, 1]),
        blocks: vec![
            Block::new(
                e0,
                vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3), ValueId(4), ValueId(5), ValueId(6), ValueId(7), ValueId(14)],
                Terminator::Jump(Edge { to: BlockId(1), exec: e0 }),
            ),
            Block::new(
                e0,
                vec![ValueId(8), ValueId(9), ValueId(10), ValueId(11), ValueId(12), ValueId(13)],
                Terminator::Return,
            ),
        ],
        values,
        regions: vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(1))],
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    };
    let req = RouteRequest {
        model: WaveModel::Native(Width::W64),
        pin: None,
        remap: Remap::Identity,
        physical: Some([64, 1, 1]),
        barriers: BarrierTrace(vec![]),
        convergence: Convergence::Maximal,
        quad_derivatives: false,
        dead: vec![],
        fp32_mode: EntryFp32Mode::Unconstrained,
    };
    let plan = WavePlan::seal(CertifiedRoute::certify(crate::v2::records_fixture::on_records(m), base_options(false), req).unwrap());
    assert!(
        plan.host().lowering_meta.predicates_lowered,
        "predicates must be lowered before emission"
    );
    assert!(
        !plan
            .module()
            .values
            .iter()
            .any(|v| matches!(v.op, Op::Mask(MaskOp::LaneBit, _))),
        "no MaskOp::LaneBit may survive predicate lowering"
    );
    let enc = super::super::Emitter.encode(&plan).unwrap();
    let all = insts(&enc.words[5..]);
    assert!(
        !all.iter().any(|(o, _)| *o == op::GROUP_NON_UNIFORM_BALLOT),
        "MaskOp::LaneBit on Ballot must emit zero OpGroupNonUniformBallot"
    );
    plan.check_emission(&enc).unwrap();
}

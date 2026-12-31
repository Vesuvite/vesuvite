use super::super::super::cfg::{Block, BlockId, StructuredNode, Terminator};
use super::super::super::contracts::*;
use super::super::super::ir::*;
use super::super::super::schedule::lanes_implied;
use super::super::helpers::fixture::insts;
use super::op;
use crate::{HwStage, ResourceType};

fn value(ty: Ty, op: Op) -> Value {
    Value {
        offset: 0,
        ty,
        op,
        guard: None,
    }
}

fn export(target: ExportTarget, lanes: u32) -> Op {
    Op::Io(Box::new(IoAccess {
        after: EffectId(ValueId(1)),
        op: IoOp::Export {
            target,
            format: ExportFormat::Full32,
            data: vec![ValueId(2); 4],
            channels: 0xf,
            done: true,
            valid_mask: true,
            slot: None,
        },
        lanes: ExecMask(ValueId(lanes)),
        guard: None,
    }))
}

/// One export of `target` under the lane mask `mask` builds over the entry EXEC (value 0).
fn export_plan(stage: HwStage, target: ExportTarget, mask: &[Op]) -> WavePlan {
    let mut values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Bits(u64::from(0.5f32.to_bits()))),
    ];
    values.extend(mask.iter().map(|op| value(Ty::Mask, op.clone())));
    let lanes = values.len() as u32 - 1;
    let lanes = if mask.is_empty() { 0 } else { lanes };
    values.push(value(Ty::Effect, export(target, lanes)));
    let m = Module {
        stage,
        guest: Width::W64,
        entry: BlockId(0),
        workgroup_size: None,
        blocks: vec![Block::new(ExecMask(ValueId(0)), (0..values.len() as u32).map(ValueId).collect(), Terminator::Return)],
        values,
        regions: vec![StructuredNode::Return(BlockId(0))],
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    };
    let options = V2Options::for_tests(TargetCaps { profile: SpirvProfile::new(true, false, true, false, true, true), ..TargetCaps::for_tests(Width::W64) });
    let req = RouteRequest {
        model: WaveModel::Native(Width::W64),
        pin: None,
        remap: Remap::Identity,
        physical: None,
        barriers: BarrierTrace(vec![]),
        convergence: Convergence::Independent,
        quad_derivatives: false,
        dead: vec![],
        fp32_mode: EntryFp32Mode::Unconstrained,
    };
    WavePlan::seal(CertifiedRoute::certify(m, options, req).unwrap())
}

fn helpers_off(exec: u32) -> Vec<Op> {
    let base = if exec == 0 { ValueId(0) } else { ValueId(3) };
    let mut ops = Vec::new();
    if exec != 0 {
        ops.push(Op::Mask(MaskOp::Wqm, Args::new(&[ValueId(0)])));
    }
    ops.push(Op::Mask(MaskOp::Helpers, Args::new(&[])));
    let helpers = ValueId(2 + ops.len() as u32);
    ops.push(Op::Mask(MaskOp::AndN2, Args::new(&[base, helpers])));
    ops
}

#[test]
fn own_lane_exports_emit_no_guard_diamond_and_certify() {
    let cases = [
        ("VS EntryExec", HwStage::Vs, ExportTarget::Pos(0), vec![]),
        ("PS EntryExec", HwStage::Ps, ExportTarget::Mrt(0), vec![]),
        ("PS Wqm(EntryExec)", HwStage::Ps, ExportTarget::Mrt(0), vec![Op::Mask(MaskOp::Wqm, Args::new(&[ValueId(0)]))]),
        ("PS AndN2(EntryExec, Helpers)", HwStage::Ps, ExportTarget::Mrt(0), helpers_off(0)),
        ("PS AndN2(Wqm(EntryExec), Helpers)", HwStage::Ps, ExportTarget::Mrt(0), helpers_off(3)),
    ];
    for (name, stage, target, mask) in cases {
        let p = export_plan(stage, target, &mask);
        let enc = super::super::Emitter.encode(&p).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert!(enc.layout.guards.is_empty(), "{name}: no guard diamond");
        let all = insts(&enc.words[5..]);
        assert!(!all.iter().any(|(o, _)| *o == op::SELECTION_MERGE), "{name}: no selection");
        p.check_emission(&enc).unwrap_or_else(|e| panic!("{name}: trace refused {e:?}"));
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }
}

#[test]
fn helper_masks_stay_on_pixel_memory_and_kills() {
    let p = export_plan(HwStage::Ps, ExportTarget::Mrt(0), &helpers_off(0));
    let m = p.module();
    let mask = ValueId(m.values.len() as u32 - 2);
    let export = &m.values[m.values.len() - 1].op;
    assert!(lanes_implied(m, export, mask));
    let kill = Op::Io(Box::new(IoAccess {
        after: EffectId(ValueId(1)),
        op: IoOp::Kill { condition: None },
        lanes: ExecMask(mask),
        guard: None,
    }));
    assert!(!lanes_implied(m, &kill, mask), "a kill still tests helper lanes");
    let Op::Io(io) = export else { panic!() };
    let store = Op::Mem(Box::new(MemAccess {
        after: io.after,
        op: MemOp::Store,
        space: MemSpace::Global,
        descriptor: None,
        sampler: None,
        address: Address::None,
        data: Args::new(&[]),
        result: None,
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(mask),
        guard: None,
        view: None,
    }));
    assert!(!lanes_implied(m, &store, mask), "helper invocations must not store");
}

/// Wave64 CS: a heap view joined with a certified-dead `LanePairs` arm, stored through at the join.
fn dead_view_arm(kind: ResourceType, desc: DescKind) -> WavePlan {
    use super::super::super::cfg::{Edge, EdgeId};
    let from = |b, successor| EdgeId { from: BlockId(b), successor };
    let to = |b, exec| Edge { to: BlockId(b), exec: ExecMask(ValueId(exec)) };
    let phi = |a, b| Op::Phi(vec![(from(0, 0), ValueId(a)), (from(0, 1), ValueId(b))]);
    let store = Op::Mem(Box::new(MemAccess {
        after: EffectId(ValueId(8)),
        op: MemOp::Store,
        space: MemSpace::Buffer,
        descriptor: Some(ValueId(6)),
        sampler: None,
        address: Address::Offset { index: None, offset: Some(ValueId(4)), soffset: None, constant: 0 },
        data: Args::new(&[ValueId(4)]),
        result: None,
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(11)),
        guard: None,
        view: None,
    }));
    let values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::BOOL, Op::Bits(1)),
        value(Ty::U32, Op::Bits(7)),
        value(Ty::U32, Op::Bits(9)),
        value(Ty::U32, phi(2, 3)),
        value(Ty::Desc(desc), Op::Descriptor(ResourceProvenance::Heap { index: ValueId(2), kind })),
        value(
            Ty::Desc(desc),
            Op::DescriptorPhi(vec![
                (from(0, 0), DescriptorArm::Bound(ValueId(5))),
                (from(0, 1), DescriptorArm::Pending("unknown slot")),
            ]),
        ),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::Effect, phi(7, 7)),
        value(Ty::Effect, store),
        value(Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[ValueId(0), ValueId(0)]))),
        value(Ty::Mask, phi(0, 10)),
    ];
    let ids = |l: &[u32]| l.iter().copied().map(ValueId).collect::<Vec<_>>();
    let join = Block::new(ExecMask(ValueId(11)), ids(&[4, 6, 8, 11, 9]), Terminator::Return);
    let m = Module {
        stage: HwStage::Cs,
        guest: Width::W64,
        entry: BlockId(0),
        workgroup_size: Some([128, 1, 1]),
        blocks: vec![
            Block::new(
                ExecMask(ValueId(0)),
                ids(&[0, 1, 2, 3, 5, 7, 10]),
                Terminator::If { condition: ValueId(1), yes: to(1, 0), no: to(1, 10) },
            ),
            join,
        ],
        values,
        regions: vec![
            StructuredNode::If { header: BlockId(0), yes: vec![], no: vec![], merge: BlockId(1) },
            StructuredNode::Return(BlockId(1)),
        ],
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    };
    let options = V2Options::for_tests(TargetCaps {
        pin32_stages: 1 << 7,
        profile: SpirvProfile::new(true, false, true, false, false, false),
        ..TargetCaps::for_tests(Width::W32)
    });
    let req = RouteRequest {
        model: WaveModel::LanePairs,
        pin: Some(Width::W32),
        remap: Remap::PairBy32,
        physical: Some([64, 1, 1]),
        barriers: BarrierTrace(vec![]),
        convergence: Convergence::Maximal,
        quad_derivatives: false,
        dead: vec![DeadEdge { model: WaveModel::LanePairs, edge: from(0, 1) }],
        fp32_mode: EntryFp32Mode::Unconstrained,
    };
    WavePlan::seal(CertifiedRoute::certify(m, options, req).unwrap_or_else(|e| panic!("{e:?}")))
}

/// The `u32` constants that feed the descriptor phi's arms.
fn descriptor_phi_constants(words: &[u32]) -> Vec<Vec<u32>> {
    let all = insts(&words[5..]);
    let constants: std::collections::HashMap<u32, Option<u32>> = all
        .iter()
        .filter_map(|(o, a)| match *o {
            op::CONSTANT => Some((a[1], Some(a[2]))),
            op::CONSTANT_NULL => Some((a[1], None)),
            _ => None,
        })
        .collect();
    all.iter()
        .filter(|(o, _)| *o == op::PHI)
        .map(|(_, a)| a[2..].iter().step_by(2).filter_map(|id| constants.get(id).map(|c| c.unwrap_or(0))).collect())
        .collect()
}

#[test]
fn dead_descriptor_phi_arms_take_the_kinds_null_slot() {
    let p = dead_view_arm(ResourceType::Uav, DescKind::Buffer);
    let enc = super::super::Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let arms = descriptor_phi_constants(&enc.words);
    assert!(arms.iter().any(|a| a.contains(&vesuvite_gpu_abi::view_record::NULL_SLOT)), "dead view arm takes the null slot: {arms:?}");
    let nulls = insts(&enc.words[5..]).iter().filter(|(o, _)| *o == op::CONSTANT_NULL).count();
    assert_eq!(nulls, 0, "no OpConstantNull slot for a dead view arm");
    p.check_emission(&enc).unwrap_or_else(|e| panic!("trace refused {e:?}"));
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap_or_else(|e| panic!("{e}"));
    }
}

#[test]
fn terminator_refuses_loop_merge_after_header_cfg_split() {
    let p = super::super::helpers::fixture::plan(EntryFp32Mode::Preserve);
    let mut c = super::super::helpers::fixture::ctx(&p);
    let header = c.s.id();
    let split = c.s.id();
    c.f.label = split;
    let merge = super::Merge::Loop { merge: BlockId(0), continuing: BlockId(0) };
    let Err(V2Error::Refused(r)) = c.terminator(header, Some(merge), &Terminator::Return) else {
        panic!("terminator must refuse OpLoopMerge when self.f.label != header_label");
    };
    assert_eq!(r.obligation, "loop merge emitted after CFG split in header block");
}

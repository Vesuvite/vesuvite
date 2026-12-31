use super::super::cfg::{BlockId, Edge, StructuredNode, Terminator};
use super::super::contracts::{
    CertifiedRoute, Remap, RouteRequest, SpirvEmitter, WaveModel, WavePlan,
};
use super::super::ir::{
    Args, AtomicOp, EffectId, ExecMask, ExportFormat, ExportTarget, Input, IoAccess, IoOp, MaskOp,
    MemOp, Op, Scalar, SysValue, Ty, ValueId, Width,
};
use super::fixtures::{
    args, block, halves, ids, inst, io, mem, options, pairs, parallel, plan, positions, root_uav,
    simple, trace_refusal, value,
};
use crate::HwStage;

/// A pixel export of `target` (no channels for `Null`) under the helper-lane mask, which its predicate must test.
fn helper_export_plan(target: ExportTarget) -> WavePlan {
    let (data, channels) = match target {
        ExportTarget::Null => (vec![], 0),
        _ => (vec![ValueId(2); 4], 0xf),
    };
    let mut m = simple();
    m.stage = HwStage::Ps;
    m.workgroup_size = None;
    m.values.extend([
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Bits(u64::from(0.5f32.to_bits()))),
        value(Ty::Mask, Op::Mask(MaskOp::Helpers, Args::new(&[]))),
        value(
            Ty::Effect,
            Op::Io(Box::new(IoAccess {
                after: EffectId(ValueId(1)),
                op: IoOp::Export { target, format: ExportFormat::Full32, data, channels, done: true, valid_mask: true, slot: None },
                lanes: ExecMask(ValueId(3)),
                guard: None,
            })),
        ),
    ]);
    m.blocks[0].instructions.extend(ids(&[1, 2, 3, 4]));
    let mut o = options();
    o.target.default_width = Width::W64;
    o.target.pin32_stages = 0;
    let req = RouteRequest { model: WaveModel::Native(Width::W64), remap: Remap::Identity, physical: None, ..halves() };
    WavePlan::seal(CertifiedRoute::certify(m, o, req).unwrap())
}

#[test]
fn null_export_is_no_effect_and_no_write_may_stand_in_for_it() {
    for target in [ExportTarget::Null, ExportTarget::Mrt(0)] {
        let p = helper_export_plan(target);
        let enc = super::super::emit_spirv::Emitter.encode(&p).unwrap();
        let data = target != ExportTarget::Null;
        assert_eq!(enc.layout.guards.len(), usize::from(data), "{target:?}: only a data export takes a diamond");
        let stores = positions(&enc.words, 62).len();
        assert_eq!(stores > 0, data, "{target:?}: only data exports store");
        p.check_emission(&enc).unwrap_or_else(|e| panic!("{target:?}: {e:?}"));
    }
    let p = helper_export_plan(ExportTarget::Null);
    let mut written = super::super::emit_spirv::Emitter.encode(&p).unwrap();
    let ret = *positions(&written.words, 253).last().unwrap();
    written.words.splice(ret..ret, inst(5380, &[]));
    assert!(trace_refusal(&p, &written), "a null export makes no visible write");
}

/// LanePairs compare-swap of the shared user value `4` against the lane-varying comparand `LocalId`.
fn cmpswap_pairs() -> WavePlan {
    let mut m = simple();
    let cas = mem(MemOp::Atomic { op: AtomicOp::CmpSwap, returns: false }, 1, 2, 5, &[4, 3], 0);
    m.values.extend([
        value(Ty::Effect, Op::EntryEffect),
        root_uav(),
        value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
        value(Ty::U32, Op::Input(Input::UserSgpr(0))),
        value(Ty::U32, Op::Bits(0)),
        value(Ty::Effect, cas),
    ]);
    m.blocks[0].instructions.extend(ids(&[1, 2, 3, 4, 5, 6]));
    plan(m, pairs()).unwrap()
}

#[test]
fn paired_compare_swap_binds_source_and_comparand_with_their_own_sharing() {
    let p = cmpswap_pairs();
    let shared = &p.route().pairs.as_ref().unwrap().shared;
    assert!(shared[4] && !shared[3], "shared source, lane comparand");
    let enc = super::super::emit_spirv::Emitter.encode(&p).unwrap();
    let cas = positions(&enc.words, 230);
    assert_eq!(cas.len(), 2, "one compare-exchange per half");
    p.check_emission(&enc).unwrap();
    let [low, high] = [cas[0], cas[1]];
    assert_eq!(enc.words[low + 7], enc.words[high + 7], "the shared source is one id");
    assert_ne!(enc.words[low + 8], enc.words[high + 8]);
    let mut crossed = super::super::emit_spirv::Emitter.encode(&p).unwrap();
    crossed.words[high + 8] = enc.words[low + 8];
    assert!(trace_refusal(&p, &crossed), "the high half compares the low half's comparand");
    let mut swapped = super::super::emit_spirv::Emitter.encode(&p).unwrap();
    swapped.words.swap(high + 7, high + 8);
    assert!(trace_refusal(&p, &swapped), "source and comparand keep their operand slots");
}

#[test]
fn multi_wave_mesh_frame_needs_one_top_level_return() {
    use super::super::schedule::{multi_wave_mesh, uniform_exit};
    let mut m = parallel();
    m.stage = HwStage::Ms;
    m.workgroup_size = Some([128, 1, 1]);
    assert!(multi_wave_mesh(&m), "128 lanes span two W64 waves");
    assert_eq!(uniform_exit(&m), Some(BlockId(1)), "the merge every invocation reaches");
    m.workgroup_size = Some([64, 1, 1]);
    assert!(!multi_wave_mesh(&m), "one W64 wave allocates directly");
    m.guest = Width::W32;
    assert!(multi_wave_mesh(&m), "the same group is two W32 waves");
    m.stage = HwStage::Cs;
    assert!(!multi_wave_mesh(&m), "compute never allocates mesh outputs");
    let mut nested = parallel();
    nested.regions = vec![StructuredNode::If {
        header: BlockId(0),
        yes: vec![StructuredNode::Return(BlockId(1))],
        no: vec![],
        merge: BlockId(1),
    }];
    assert_eq!(uniform_exit(&nested), None, "a return inside a selection arm is not reached by every invocation");
    let mut two = parallel();
    two.blocks[0].terminator = Terminator::Return;
    assert_eq!(uniform_exit(&two), None, "two returns: no single exit to frame");
}

#[test]
fn uniform_exit_ignores_unreachable_return_blocks() {
    use super::super::schedule::uniform_exit;
    let mut m = parallel();
    m.stage = HwStage::Ms;
    m.workgroup_size = Some([128, 1, 1]);
    m.blocks.push(block(&[], Terminator::Return));
    assert_eq!(uniform_exit(&m), Some(BlockId(1)), "unreachable Return blocks from bypassed loops must be ignored");
    m.blocks[0].terminator = Terminator::If {
        condition: ValueId(0),
        yes: Edge { to: BlockId(1), exec: ExecMask(ValueId(0)) },
        no: Edge { to: BlockId(2), exec: ExecMask(ValueId(0)) },
    };
    assert_eq!(uniform_exit(&m), None, "a second reachable Return block must refuse uniform_exit");
}

/// LanePairs 128-lane mesh entry: allocation, then a `pos0` export of `LocalId` on lanes 0-4 of each guest wave.
fn mesh_export_pairs() -> WavePlan {
    mesh_export_pairs_of(&[5, 5, 5, 5])
}

/// [`mesh_export_pairs`] exporting `data`: `5` is `LocalId`, `10` the shared constant `1.0`.
fn mesh_export_pairs_of(data: &[u32]) -> WavePlan {
    let mut m = simple();
    m.stage = HwStage::Ms;
    m.interface.mesh = Some((64, 64, 2));
    let export = IoOp::Export {
        target: ExportTarget::Pos(0),
        format: ExportFormat::Full32,
        data: ids(data),
        channels: 0xf,
        done: true,
        valid_mask: false,
        slot: None,
    };
    m.values.extend([
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Input(Input::UserSgpr(0))),
        value(Ty::U32, Op::Input(Input::UserSgpr(1))),
        value(Ty::Effect, io(IoOp::GsAllocReq { vertices: ValueId(2), primitives: ValueId(3) }, 1)),
        value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
        value(Ty::S(Scalar::U64), Op::Bits(0x1f)),
        value(Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[6]))),
        value(Ty::Mask, Op::Mask(MaskOp::And, args(&[0, 7]))),
        value(Ty::Effect, Op::Io(Box::new(IoAccess { after: EffectId(ValueId(4)), op: export, lanes: ExecMask(ValueId(8)), guard: None }))),
        value(Ty::F32, Op::Bits(u64::from(1.0f32.to_bits()))),
    ]);
    m.blocks[0].instructions.extend(ids(&[1, 2, 3, 4, 5, 6, 7, 8, 10, 9]));
    let mut o = options();
    o.target.pin32_stages = 1 << HwStage::Ms as u32;
    WavePlan::seal(CertifiedRoute::certify(crate::v2::records_fixture::on_records(m), o, pairs()).unwrap())
}

#[test]
fn paired_mesh_exports_bind_each_halfs_predicate_slot_and_data() {
    let p = mesh_export_pairs();
    let enc = super::super::emit_spirv::Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    p.check_emission(&enc).unwrap_or_else(|e| panic!("{e:?}"));
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
    let exports: Vec<_> = enc.paired_effects.iter().filter(|b| b.kind == super::super::schedule::EffectKind::Export).collect();
    assert_eq!(exports.len(), 2, "one binding per half");
    let export_pred = |b: &super::super::schedule::EffectBinding| -> u32 {
        if b.predicate != 0 {
            return b.predicate;
        }
        let m = p.module();
        let eb = m
            .blocks
            .iter()
            .position(|blk| blk.instructions.contains(&b.step.value))
            .map(BlockId)
            .expect("lowered mesh export block");
        let active = m
            .blocks
            .iter()
            .find_map(|blk| match blk.terminator {
                Terminator::If { condition, yes, .. } if yes.to == eb => Some(condition),
                _ => None,
            })
            .expect("lowered mesh export guarding branch");
        enc.layout
            .values
            .iter()
            .find_map(|&(l, v, id)| (l == super::super::schedule::Lanes::Native && v == active).then_some(id))
            .expect("emitted active predicate id")
    };
    let (low, high) = (exports[0], exports[1]);
    let (low_pred, high_pred) = (export_pred(low), export_pred(high));
    assert!(low_pred != 0 && high_pred != 0 && exports.iter().all(|b| b.words.len() == 4), "gated, one store per channel");
    assert_ne!(low_pred, high_pred, "each half tests its own lane bit");
    let chain = |pointer: u32| positions(&enc.words, 65).into_iter().find(|&i| enc.words[i + 2] == pointer).unwrap();
    let (lc, hc) = (chain(low.words[0].0), chain(high.words[0].0));
    assert_ne!(enc.words[lc + 4], enc.words[hc + 4], "each half writes its own slot");
    let mut crossed_slot = super::super::emit_spirv::Emitter.encode(&p).unwrap();
    for (pointer, _) in &high.words {
        let at = chain(*pointer);
        crossed_slot.words[at + 4] = enc.words[lc + 4];
    }
    assert!(trace_refusal(&p, &crossed_slot), "the high half writes the low half's slot");
    let mut crossed_guard = super::super::emit_spirv::Emitter.encode(&p).unwrap();
    let branch = positions(&enc.words, 250).into_iter().find(|&i| enc.words[i + 1] == high_pred).unwrap();
    crossed_guard.words[branch + 1] = low_pred;
    assert!(trace_refusal(&p, &crossed_guard), "the high half's export runs under the low half's lane bit");
    let store = positions(&enc.words, 62).into_iter().find(|&i| enc.words[i + 1] == high.words[0].0).unwrap();
    let mut crossed_data = super::super::emit_spirv::Emitter.encode(&p).unwrap();
    crossed_data.words[store + 2] = low.words[0].1;
    assert!(trace_refusal(&p, &crossed_data), "the high half stores the low half's lane data");
}

#[test]
fn paired_mesh_exports_share_only_the_channels_whose_data_is_shared() {
    let p = mesh_export_pairs_of(&[5, 5, 10, 5]);
    let shared = &p.route().pairs.as_ref().unwrap().shared;
    assert!(shared[10] && !shared[5], "a shared z beside lane-varying x, y, w");
    let enc = super::super::emit_spirv::Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    p.check_emission(&enc).unwrap_or_else(|e| panic!("a shared channel beside private ones: {e:?}"));
    let exports: Vec<_> = enc.paired_effects.iter().filter(|b| b.kind == super::super::schedule::EffectKind::Export).collect();
    let (low, high) = (exports[0], exports[1]);
    assert_eq!(low.words[2].1, high.words[2].1, "both halves store the one shared z id");
    let store = |pointer: u32| positions(&enc.words, 62).into_iter().find(|&i| enc.words[i + 1] == pointer).unwrap();
    let mut crossed = super::super::emit_spirv::Emitter.encode(&p).unwrap();
    crossed.words[store(high.words[1].0) + 2] = low.words[1].1;
    assert!(trace_refusal(&p, &crossed), "a private channel still never takes the other half's data");
    let mut moved = super::super::emit_spirv::Emitter.encode(&p).unwrap();
    moved.words[store(high.words[0].0) + 2] = low.words[2].1;
    assert!(trace_refusal(&p, &moved), "the shared z root cannot stand in for the high half's own x");
}

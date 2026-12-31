mod basics;
mod depth;
mod exports;
mod linked;
mod mesh;
mod position;
mod records;
mod spv_io_eval;
pub(crate) use spv_io_eval::demoted_pixels;

pub(crate) use linked::{LinkedStages, ms_to_ps, vs_to_ps};

use super::super::types::{inst, mode, op};
use super::super::{Ctx, Emitter, R};
use super::PRIM_INDEX_STRIDE;
use crate::HwStage;
use crate::v2::cfg::{Block, BlockId, StructuredNode, Terminator};
use crate::v2::contracts::*;
use crate::v2::ir::*;

const MODE_OUTPUT_VERTICES: u32 = 26;
const MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const MODE_OUTPUT_LINES_EXT: u32 = 5269;
const MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

/// The mesh launch shape `modes::entry_modes` still lacks (Wave 4B wires it for `HwStage::Ms`).
fn mesh_modes(c: &mut Ctx, entry: u32, _: &[u32], _: &[u32]) -> R<Vec<u32>> {
    let (max_v, max_p, topology) = c.io.mesh.expect("declared mesh");
    let size = c.plan.execution().physical.expect("mesh group size");
    let out_mode = if topology == 1 {
        MODE_OUTPUT_LINES_EXT
    } else {
        MODE_OUTPUT_TRIANGLES_EXT
    };
    let mut out = Vec::new();
    for (m, args) in [
        (mode::LOCAL_SIZE, size.to_vec()),
        (MODE_OUTPUT_VERTICES, vec![max_v]),
        (MODE_OUTPUT_PRIMITIVES_EXT, vec![max_p]),
        (out_mode, vec![]),
    ] {
        let mut a = vec![entry, m];
        a.extend(args);
        inst(&mut out, op::EXECUTION_MODE, &a);
    }
    Ok(out)
}

fn value(ty: Ty, op: Op) -> Value {
    Value {
        offset: 0,
        ty,
        op,
        guard: None,
    }
}

fn io(after: u32, op: IoOp) -> Op {
    Op::Io(Box::new(IoAccess {
        after: EffectId(ValueId(after)),
        op,
        lanes: ExecMask(ValueId(0)),
        guard: None,
    }))
}

/// Allocate `(user0, user1)` outputs, export position and a 0-1-2 triangle per lane.
fn mesh_plan(mesh: Option<(u32, u32, u8)>, threads: u32) -> WavePlan {
    mesh_plan_with(mesh, threads, Interface::default(), &[])
}

/// `mesh_plan`, then one four-channel `exp param<n>` per `exported` entry.
fn mesh_plan_with(
    mesh: Option<(u32, u32, u8)>,
    threads: u32,
    interface: Interface,
    exported: &[u8],
) -> WavePlan {
    mesh_plan_lanes(mesh, threads, interface, exported, false)
}

/// `mesh_plan_with`; when `narrow`, the param exports run only on lanes 0-4 of `EXEC & 0x1f`.
fn mesh_plan_lanes(
    mesh: Option<(u32, u32, u8)>,
    threads: u32,
    interface: Interface,
    exported: &[u8],
    narrow: bool,
) -> WavePlan {
    let exports: Vec<_> = exported.iter().map(|&n| (ExportTarget::Param(n), 0xf)).collect();
    mesh_plan_exports(mesh, threads, interface, &exports, narrow, false)
}

/// `mesh_plan` then one `(target, channels)` export each; `paired` routes the W64 guest as W32 lane pairs.
fn mesh_plan_exports(
    mesh: Option<(u32, u32, u8)>,
    threads: u32,
    interface: Interface,
    exports: &[(ExportTarget, u8)],
    narrow: bool,
    paired: bool,
) -> WavePlan {
    let one = 1.0f32.to_bits();
    let corners: u32 = 1 | (2 << PRIM_INDEX_STRIDE);
    let values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Input(Input::UserSgpr(0))),
        value(Ty::U32, Op::Input(Input::UserSgpr(1))),
        value(
            Ty::Effect,
            io(
                1,
                IoOp::GsAllocReq {
                    vertices: ValueId(2),
                    primitives: ValueId(3),
                },
            ),
        ),
        value(Ty::U32, Op::Bits(u64::from(one))),
        value(
            Ty::Effect,
            io(
                4,
                IoOp::Export {
                    target: ExportTarget::Pos(0),
                    format: ExportFormat::Full32,
                    data: vec![ValueId(5); 4],
                    channels: 0xf,
                    done: true,
                    valid_mask: false,
                    slot: None,
                },
            ),
        ),
        value(Ty::U32, Op::Bits(u64::from(corners))),
        value(
            Ty::Effect,
            io(
                6,
                IoOp::Export {
                    target: ExportTarget::Prim,
                    format: ExportFormat::Full32,
                    data: vec![ValueId(7)],
                    channels: 1,
                    done: true,
                    valid_mask: false,
                    slot: None,
                },
            ),
        ),
    ];
    let mut values = values;
    let mut lanes = ExecMask(ValueId(0));
    let mut after = values.len() as u32 - 1;
    if narrow {
        let n = values.len() as u32;
        values.extend([
            value(Ty::S(Scalar::U64), Op::Bits(0x1f)),
            value(Ty::Mask, Op::Mask(MaskOp::FromBits, Args::new(&[ValueId(n)]))),
            value(Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[ValueId(0), ValueId(n + 1)]))),
        ]);
        lanes = ExecMask(ValueId(n + 2));
    }
    for &(target, channels) in exports {
        values.push(value(
            Ty::Effect,
            Op::Io(Box::new(IoAccess {
                after: EffectId(ValueId(after)),
                lanes,
                guard: None,
                op: IoOp::Export {
                    target,
                    format: ExportFormat::Full32,
                    data: vec![ValueId(5); channels.count_ones() as usize],
                    channels,
                    done: false,
                    valid_mask: false,
                    slot: None,
                },
            })),
        ));
        after = values.len() as u32 - 1;
    }
    mesh_certify(values, mesh, threads, interface, paired)
}

/// One straight-line mesh block of `values`, certified W64 native or, when `paired`, as W32 lane pairs.
fn mesh_certify(
    values: Vec<Value>,
    mesh: Option<(u32, u32, u8)>,
    threads: u32,
    interface: Interface,
    paired: bool,
) -> WavePlan {
    mesh_certify_edit(values, mesh, threads, interface, paired, |_| {})
}

/// [`mesh_certify`] under options changed by `edit`.
fn mesh_certify_edit(
    values: Vec<Value>,
    mesh: Option<(u32, u32, u8)>,
    threads: u32,
    interface: Interface,
    paired: bool,
    edit: impl FnOnce(&mut V2Options),
) -> WavePlan {
    let m = Module {
        stage: HwStage::Ms,
        guest: Width::W64,
        entry: BlockId(0),
        workgroup_size: Some([threads, 1, 1]),
        blocks: vec![Block::new(
            ExecMask(ValueId(0)),
            (0..values.len() as u32).map(ValueId).collect(),
            Terminator::Return,
        )],
        values,
        regions: vec![StructuredNode::Return(BlockId(0))],
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface { mesh, ..interface },
    };
    let mut options = V2Options::for_tests(TargetCaps {
        pin32_stages: if paired { 1 << HwStage::Ms as u32 } else { 0 },
        profile: SpirvProfile::new(true, false, true, false, true, true),
        ..TargetCaps::for_tests(Width::W64)
    });
    edit(&mut options);
    let req = RouteRequest {
        model: WaveModel::Native(Width::W64),
        pin: None,
        remap: Remap::Identity,
        physical: Some([threads, 1, 1]),
        barriers: BarrierTrace(vec![]),
        convergence: Convergence::Independent,
        quad_derivatives: false,
        dead: vec![],
        fp32_mode: EntryFp32Mode::Unconstrained,
    };
    let req = if paired {
        RouteRequest {
            model: WaveModel::LanePairs,
            pin: Some(Width::W32),
            remap: Remap::PairBy32,
            physical: Some([threads / 2, 1, 1]),
            convergence: Convergence::Maximal,
            ..req
        }
    } else {
        req
    };
    WavePlan::seal(CertifiedRoute::certify(crate::v2::records_fixture::on_records(m), options, req).unwrap())
}

/// A one-block graphics entry of `values` (0 entry EXEC, 1 entry effect) under `interface`.
fn graphics_plan(stage: HwStage, values: Vec<Value>, interface: Interface) -> WavePlan {
    graphics_plan_with(stage, values, interface, false, false)
}

/// `graphics_plan` of a pixel variant: `quad_mask` and `dual_src_blend` options.
fn graphics_plan_with(stage: HwStage, values: Vec<Value>, interface: Interface, quad_mask: bool, dual_src_blend: bool) -> WavePlan {
    graphics_plan_on(stage, values, interface, quad_mask, dual_src_blend, true)
}

/// [`graphics_plan_with`] on a host with or without maximal reconvergence.
fn graphics_plan_on(stage: HwStage, values: Vec<Value>, interface: Interface, quad_mask: bool, dual_src_blend: bool, maximal: bool) -> WavePlan {
    graphics_plan_edit(stage, values, interface, |o| {
        (o.quad_mask, o.dual_src_blend) = (quad_mask, dual_src_blend);
        o.target.profile = SpirvProfile::new(maximal, false, maximal, false, true, true);
    })
}

/// [`graphics_plan`] under options changed by `edit`.
fn graphics_plan_edit(stage: HwStage, values: Vec<Value>, interface: Interface, edit: impl FnOnce(&mut V2Options)) -> WavePlan {
    let m = Module {
        stage,
        guest: Width::W64,
        entry: BlockId(0),
        workgroup_size: None,
        blocks: vec![Block::new(
            ExecMask(ValueId(0)),
            (0..values.len() as u32).map(ValueId).collect(),
            Terminator::Return,
        )],
        values,
        regions: vec![StructuredNode::Return(BlockId(0))],
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface,
    };
    let mut options = V2Options::for_tests(TargetCaps { profile: SpirvProfile::new(true, false, true, false, true, true), ..TargetCaps::for_tests(Width::W64) });
    edit(&mut options);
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
    WavePlan::seal(CertifiedRoute::certify(crate::v2::records_fixture::on_records(m), options, req).unwrap())
}

fn attr_input(ty: Ty, attr: u8, chan: u8, interp: Interp) -> Value {
    value(ty, Op::Input(Input::Attribute { attr, chan, interp }))
}

fn export_op(after: u32, target: ExportTarget, data: Vec<ValueId>, channels: u8, done: bool) -> Value {
    value(
        Ty::Effect,
        io(after, IoOp::Export { target, format: ExportFormat::Full32, data, channels, done, valid_mask: false, slot: None }),
    )
}

/// Encode `p`; the words must pass spirv-val when it is installed.
fn encoded(p: &WavePlan) -> Vec<u32> {
    let enc = Emitter.encode(p).unwrap_or_else(|e| panic!("{e:?}"));
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
    enc.words
}

fn emit_refusal(p: &WavePlan) -> &'static str {
    match Emitter.encode(p) {
        Err(V2Error::Refused(r)) => r.obligation,
        other => panic!("{:?}", other.map(|_| "encoded")),
    }
}

fn decorated(words: &[u32], target: u32, d: u32) -> Option<Vec<u32>> {
    super::super::helpers::fixture::insts(&words[5..])
        .into_iter()
        .find(|(o, a)| *o == op::DECORATE && a[0] == target && a[1] == d)
        .map(|(_, a)| a[2..].to_vec())
}

use super::super::super::cfg::{Block, BlockId, StructuredNode, Terminator};
use super::super::super::contracts::*;
use super::super::super::ir::*;
use super::super::Emitter;
use super::super::super::schedule::{EffectKind, Lanes};
use super::super::types::op;
use crate::{HwStage, ResourceType};

mod branchless_wide_votes;
mod by_address;
mod constant_rows;
mod cse_ro_nonuniform;
mod d16_rtz;
mod d3_buffer;
mod device_barrier;
mod device_order;
mod hoist;
mod image_samplers;
mod pairs_lds;
mod pick_report;
mod record_leaves;
mod records;
mod root_bound;
pub(super) mod spv_eval;
pub(super) mod ssbo_host;
mod subword_ray_cube;
mod texels_code_const;
mod world;

pub(super) fn value(ty: Ty, op: Op) -> Value {
    Value {
        offset: 0,
        ty,
        op,
        guard: None,
    }
}

pub(super) fn access(op: MemOp, after: u32, offset: u32, data: &[u32], result: Option<Ty>) -> Op {
    access_at(op, after, offset, 0, data, result)
}

pub(super) fn access_at(op: MemOp, after: u32, offset: u32, constant: i32, data: &[u32], result: Option<Ty>) -> Op {
    Op::Mem(Box::new(MemAccess {
        after: EffectId(ValueId(after)),
        op,
        space: MemSpace::Buffer,
        descriptor: Some(ValueId(2)),
        sampler: None,
        address: Address::Offset {
            index: None,
            offset: Some(ValueId(offset)),
            soffset: None,
            constant,
        },
        data: Args::new(&data.iter().copied().map(ValueId).collect::<Vec<_>>()),
        result,
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

/// `EntryExec`, `EntryEffect`, a root UAV and `LocalId.x` as values 0-3.
pub(super) fn pairs_prefix() -> Vec<Value> {
    vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Root {
                slot: 1,
                kind: ResourceType::Uav,
            }),
        ),
        value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
    ]
}

/// [`lay_out`](crate::v2::records_fixture::lay_out); a table at root 0 is the persistent one, whose records [`ssbo_host`] shows in memory.
fn records_fixture(m: &mut Module) {
    crate::v2::records_fixture::lay_out(m);
    if m.interface.table_index(0).is_some() {
        m.interface.persistent_table = Some(0);
    }
}

/// A one-block wave64 compute module of `values`, sealed as `LanePairs`.
pub(super) fn lane_pairs(values: Vec<Value>) -> WavePlan {
    lane_pairs_with(values, |_| {})
}

pub(super) fn lane_pairs_with(values: Vec<Value>, edit: impl FnOnce(&mut Module)) -> WavePlan {
    lane_pairs_routed(values, |m, _, _| edit(m))
}

/// `lane_pairs` with the module, options and route request edited before certification.
pub(super) fn lane_pairs_routed(
    values: Vec<Value>,
    edit: impl FnOnce(&mut Module, &mut V2Options, &mut RouteRequest),
) -> WavePlan {
    let mut m = Module {
        stage: HwStage::Cs,
        guest: Width::W64,
        entry: BlockId(0),
        workgroup_size: Some([128, 1, 1]),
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
        interface: Interface::default(),
    };
    let mut options = V2Options::for_tests(TargetCaps {
        pin32_stages: 1 << 7,
        profile: SpirvProfile::new(true, false, true, false, false, false),
        zero_init_workgroup_memory: true,
        ..TargetCaps::for_tests(Width::W32)
    });
    let mut req = RouteRequest {
        model: WaveModel::LanePairs,
        pin: Some(Width::W32),
        remap: Remap::PairBy32,
        physical: Some([64, 1, 1]),
        barriers: BarrierTrace(vec![]),
        convergence: Convergence::Maximal,
        quad_derivatives: false,
        dead: vec![],
        fp32_mode: EntryFp32Mode::Unconstrained,
    };
    edit(&mut m, &mut options, &mut req);
    records_fixture(&mut m);
    WavePlan::seal(CertifiedRoute::certify(m, options, req).unwrap_or_else(|e| panic!("{e:?}")))
}

/// Per binding: step value, half, kind and number of words.
pub(super) fn shapes(out: &Encoded) -> Vec<(ValueId, Lanes, EffectKind, usize)> {
    out.paired_effects.iter().map(|b| (b.step.value, b.step.lanes, b.kind, b.words.len())).collect()
}

pub(super) fn owner_of(p: &WavePlan, v: ValueId) -> Option<super::super::super::host::SliceOwner> {
    p.host().origin_of(v).map(|o| o.owner)
}

pub(super) fn checked_and_valid(p: &WavePlan, out: &Encoded) {
    p.check_emission(out).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        p.emit(&Emitter).unwrap();
    }
}

/// `(offset in words, opcode, operands)` of every instruction past the header.
pub(super) fn located(words: &[u32]) -> Vec<(usize, u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        out.push((at, words[at] as u16, words[at + 1..at + n].to_vec()));
        at += n;
    }
    out
}

/// Word `at` lies in an instruction whose result `new` depends on within four hops.
pub(super) fn reaches(all: &[(usize, u16, Vec<u32>)], new: u32, at: usize) -> bool {
    let mut work = vec![(new, 0)];
    while let Some((id, hops)) = work.pop() {
        let Some((start, o, a)) = all.iter().find(|(_, o, a)| *o != op::DECORATE && a.len() > 1 && a[1] == id) else { continue };
        if (*start..*start + 1 + a.len()).contains(&at) {
            return true;
        }
        if hops < 4 {
            let skip = if *o == op::EXT_INST { 4 } else { 2 };
            work.extend(a[skip..].iter().map(|&x| (x, hops + 1)));
        }
    }
    false
}


pub(super) fn image_access(op: MemOp, after: u32, descriptor: u32, sampler: Option<u32>, coords: [u32; 2], data: &[u32], result: Option<Ty>) -> Op {
    Op::Mem(Box::new(MemAccess {
        after: EffectId(ValueId(after)),
        op,
        space: MemSpace::Image,
        descriptor: Some(ValueId(descriptor)),
        sampler: sampler.map(ValueId),
        address: Address::Image {
            coords: coords.map(ValueId).to_vec(),
            offset: None,
            bias: None,
            compare: None,
            lod: None,
            gradients: Vec::new(),
        },
        data: Args::new(&data.iter().copied().map(ValueId).collect::<Vec<_>>()),
        result,
        format: None,
        dmask: 0xf,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

/// Clamp on every axis, less-equal compare, trilinear, LOD 0-15.
pub(super) const CLAMP: [u32; 4] = [2 | 2 << 3 | 2 << 6 | 3 << 12, 0xf00 << 12, 1 << 20 | 1 << 22 | 2 << 26, 0];
/// Wrap on every axis, point filtering without mips.
pub(super) const WRAP: [u32; 4] = [0, 0, 0, 0];

pub(super) fn sample(after: u32, sampler: u32, compare: bool) -> Op {
    let kind = if compare { SampleKind::Compare } else { SampleKind::Plain };
    image_samplers::image_sample(after, sampler, ImageOp::Sample { kind, lod: LodMode::Zero, clamp: false })
}

/// One straight-line wave32 compute block over `values`.
pub(super) fn compute_w32(values: Vec<Value>) -> WavePlan {
    compute_with(values, |_, _, _| {})
}

pub(super) fn try_compute_w32(values: Vec<Value>) -> Result<WavePlan, V2Error> {
    try_compute_with(values, |_, _, _| {})
}

/// `compute_w32` with the module, options and route request edited before certification.
pub(super) fn compute_with(values: Vec<Value>, edit: impl FnOnce(&mut Module, &mut V2Options, &mut RouteRequest)) -> WavePlan {
    try_compute_with(values, edit).unwrap_or_else(|e| panic!("{e:?}"))
}

pub(super) fn try_compute_with(
    values: Vec<Value>,
    edit: impl FnOnce(&mut Module, &mut V2Options, &mut RouteRequest),
) -> Result<WavePlan, V2Error> {
    let mut m = Module {
        stage: HwStage::Cs,
        guest: Width::W32,
        entry: BlockId(0),
        workgroup_size: Some([32, 1, 1]),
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
        interface: Interface::default(),
    };
    let options = V2Options {
        disable_opt: true,
        ..V2Options::for_tests(TargetCaps {
            profile: SpirvProfile::new(true, false, true, false, false, false),
            zero_init_workgroup_memory: true,
            ..TargetCaps::for_tests(Width::W32)
        })
    };
    let req = RouteRequest {
        model: WaveModel::Native(Width::W32),
        pin: None,
        remap: Remap::Identity,
        physical: Some([32, 1, 1]),
        barriers: BarrierTrace(vec![]),
        convergence: Convergence::Independent,
        quad_derivatives: false,
        dead: vec![],
        fp32_mode: EntryFp32Mode::Unconstrained,
    };
    let (mut options, mut req) = (options, req);
    edit(&mut m, &mut options, &mut req);
    records_fixture(&mut m);
    CertifiedRoute::certify(m, options, req).map(WavePlan::seal)
}

/// The guest module of `p`, edited and compiled anew; its blocks keep their order.
pub(super) fn again(p: &WavePlan, edit: impl FnOnce(&mut Module, &mut V2Options, &mut RouteRequest)) -> WavePlan {
    try_again(p, edit).unwrap_or_else(|e| panic!("{e:?}"))
}

pub(super) fn try_again(p: &WavePlan, edit: impl FnOnce(&mut Module, &mut V2Options, &mut RouteRequest)) -> Result<WavePlan, V2Error> {
    let m = p.guest().clone();
    let route = |into: &mut Module, o: &mut V2Options, r: &mut RouteRequest| {
        *into = m;
        edit(into, o, r);
    };
    if p.model() == WaveModel::LanePairs { Ok(lane_pairs_routed(vec![], route)) } else { try_compute_with(vec![], route) }
}

/// Table 0 at root parameter 0 and a root view at 1, which [`ssbo_host`] shows as `ROOT`.
pub(super) fn table_and_root() -> Vec<UserDataEntry> {
    [(0, crate::RootType::Table, 0), (1, crate::RootType::Descriptor, 0), (1, crate::RootType::Descriptor, 1)]
        .into_iter()
        .zip(0..)
        .map(|((slot, root, dword), index)| UserDataEntry { index, slot, root, dword })
        .collect()
}

/// [`pairs_prefix`] whose root view is only read.
pub(super) fn read_root_prefix() -> Vec<Value> {
    let mut values = pairs_prefix();
    values[2].op = Op::Descriptor(ResourceProvenance::Root { slot: 1, kind: ResourceType::Srv });
    values
}

pub(super) fn view(slot: u8, kind: DescKind, comp: CompType, role: AccessRole) -> Option<ViewKey> {
    Some(ViewKey { origin: OriginKey::Table { slot }, kind, comp, role })
}

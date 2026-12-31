mod clamps;
mod driver_casts;
mod fp;
mod fp_cutover;
mod lanes_masks;
mod nv_observation;
mod quad_dpp;
mod radv_aco;
mod radv_trig;

use super::super::super::contracts::{CertifiedRoute, EntryFp32Mode, FloatContract, SpirvProfile, V2Error, WavePlan};
use super::super::super::ir::{
    Address, Args, CvtOp, DppCtrl, EffectId, ExecMask, FpMode, FpOp, FxSet, IntOp, IntRound, LaneOp, MemAccess,
    MemFlags, MemOp, MemSpace, MixDst, MixSel, MixSrc, Module, Op, Precision, Rounding, Scalar, Scale, Ty, ValueId,
    Width,
};
use super::super::super::wave::dependence::{self, quad_local, quad_packed};
use super::super::super::wave::{build, select};
use super::super::helpers::HelperKey;
use super::super::helpers::fixture::{ctx, insts, mode, plan};
use super::super::types::{SCOPE_SUBGROUP, cap, glsl, mode as spv_mode, op};
use super::super::{Ctx, Emitter};
use std::collections::HashMap;

pub(super) fn global_load(after: EffectId, address: ValueId) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Load,
        space: MemSpace::Global,
        descriptor: None,
        sampler: None,
        address: Address::Pointer { address, offset: None, constant: 0 },
        data: Args::new(&[]),
        result: Some(Ty::U32),
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

pub(super) fn load_u32(b: &mut build::Build, addr: u64) -> ValueId {
    let p = b.value(0, Ty::S(Scalar::U64), Op::Bits(addr));
    let eff = b.effect(0, |after| global_load(after, p));
    b.value(0, Ty::U32, Op::Loaded(EffectId(eff)))
}

pub(super) fn load_f32(b: &mut build::Build, addr: u64) -> ValueId {
    let w = load_u32(b, addr);
    b.value(0, Ty::F32, Op::Bitcast(w))
}

pub(super) fn load_f16(b: &mut build::Build, addr: u64) -> ValueId {
    let w = load_u32(b, addr);
    let pair = b.value(0, Ty::F16X2, Op::Bitcast(w));
    b.value(0, Ty::F16, Op::Extract { value: pair, index: 0 })
}

pub(super) fn store_u32(b: &mut build::Build, addr: u64, v: ValueId) {
    let p = b.value(0, Ty::S(Scalar::U64), Op::Bits(addr));
    b.effect(0, |after| build::global_store(after, p, v));
}

pub(super) fn store_f32(b: &mut build::Build, addr: u64, v: ValueId) {
    let w = b.value(0, Ty::U32, Op::Bitcast(v));
    store_u32(b, addr, w);
}

pub(super) fn store_f16(b: &mut build::Build, addr: u64, v: ValueId) {
    let z = b.value(0, Ty::F16, Op::Bits(0));
    let pair = b.value(0, Ty::F16X2, Op::Compose(vec![v, z]));
    let w = b.value(0, Ty::U32, Op::Bitcast(pair));
    store_u32(b, addr, w);
}

pub(super) struct EmitCfg {
    pub fp32: EntryFp32Mode,
    pub float: FloatContract,
    pub native_half: bool,
    pub radv: bool,
    pub disable_opt: bool,
}

pub(super) fn certify_module(m: Module, cfg: EmitCfg) -> Result<WavePlan, V2Error> {
    let m = crate::v2::records_fixture::on_records(m);
    let mut target = build::caps(Width::W32, true);
    target.profile = SpirvProfile::new(
        true,
        false,
        true,
        cfg.native_half,
        cfg.fp32 == EntryFp32Mode::FlushToZero,
        cfg.fp32 == EntryFp32Mode::Preserve,
    );
    target.host_isa_rdna2_aco = cfg.radv;
    let mut opts = build::options(target);
    opts.float = cfg.float;
    opts.disable_opt = cfg.disable_opt;
    let mut req = select(&m, &opts)?.request();
    req.fp32_mode = cfg.fp32;
    Ok(WavePlan::seal(CertifiedRoute::certify(m, opts, req)?))
}

pub(super) fn compile_plan_helpers(plan: &WavePlan) -> Result<(Vec<u32>, FxSet<HelperKey>), V2Error> {
    let mut c = Ctx::new(plan)?;
    let enc = c.run_inner()?;
    plan.check_emission(&enc)?;
    let words = enc.words;
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&words, "vulkan1.3")
            .unwrap_or_else(|e| panic!("spirv-val failed: {e}"));
    }
    Ok((words, c.helpers.keys()))
}

pub(super) fn compile_module_helpers(m: Module, cfg: EmitCfg) -> Result<(Vec<u32>, FxSet<HelperKey>), V2Error> {
    let plan = certify_module(m, cfg)?;
    compile_plan_helpers(&plan)
}

pub(super) fn compile_module(m: Module, cfg: EmitCfg) -> Result<Vec<u32>, V2Error> {
    compile_module_helpers(m, cfg).map(|(words, _)| words)
}

pub(super) fn has_float64(words: &[u32]) -> bool {
    insts(&words[5..]).iter().any(|(o, a)| {
        (*o == op::CAPABILITY && a.first() == Some(&cap::FLOAT64))
            || (*o == op::TYPE_FLOAT && a.get(1) == Some(&64))
    })
}

pub(super) fn has_ftz_in_words(words: &[u32]) -> bool {
    let all = insts(&words[5..]);
    let mut exp_ids = Vec::new();
    let mut min_pos_ids = Vec::new();
    for (o, a) in &all {
        if *o == op::CONSTANT && a.len() == 3 {
            if a[2] == 0x7f80_0000 {
                exp_ids.push(a[1]);
            } else if a[2] == f32::MIN_POSITIVE.to_bits() {
                min_pos_ids.push(a[1]);
            }
        }
    }
    all.iter().any(|(o, a)| {
        (*o == op::BITWISE_AND && a.get(3).is_some_and(|id| exp_ids.contains(id)))
            || (*o == op::F_UNORD_GREATER_THAN_EQUAL && a.get(3).is_some_and(|id| min_pos_ids.contains(id)))
    })
}

/// An f32 the emitter cannot fold: `floor` of a constant.
fn opaque_f32(c: &mut Ctx, v: f32) -> u32 {
    let (f, k) = (c.s.f32(), c.s.fc(v));
    c.g(glsl::FLOOR, f, &[k])
}

/// The defining instruction of each result id in an entry stream.
fn defs(words: &[u32]) -> HashMap<u32, (u16, Vec<u32>)> {
    insts(words)
        .into_iter()
        .filter(|(_, a)| a.len() >= 2)
        .map(|(o, a)| (a[1], (o, a)))
        .collect()
}

/// IEEE f32 value of an emitted id over constants, GLSL Floor, FAdd, FSub and a select on FOrdGreaterThanEqual.
fn eval_f32(d: &HashMap<u32, (u16, Vec<u32>)>, id: u32) -> f32 {
    let (o, a) = &d[&id];
    let x = |i: usize| eval_f32(d, a[i]);
    match *o {
        op::CONSTANT => f32::from_bits(a[2]),
        op::EXT_INST if a[3] == glsl::FLOOR => x(4).floor(),
        op::F_ADD => x(2) + x(3),
        op::F_SUB => x(2) - x(3),
        op::SELECT => {
            let (co, ca) = &d[&a[2]];
            assert_eq!(*co, op::F_ORD_GREATER_THAN_EQUAL);
            if eval_f32(d, ca[2]) >= eval_f32(d, ca[3]) { x(3) } else { x(4) }
        }
        other => panic!("unexpected opcode {other}"),
    }
}

/// u32 value of an emitted id over constants and integer add, sub, mul, and, shifts.
fn eval_u32(d: &HashMap<u32, (u16, Vec<u32>)>, id: u32) -> u32 {
    let (o, a) = &d[&id];
    let x = |i: usize| eval_u32(d, a[i]);
    match *o {
        op::CONSTANT => a[2],
        op::I_ADD => x(2).wrapping_add(x(3)),
        op::I_SUB => x(2).wrapping_sub(x(3)),
        op::I_MUL => x(2).wrapping_mul(x(3)),
        op::BITWISE_AND => x(2) & x(3),
        op::SHIFT_RIGHT_LOGICAL => x(2) >> x(3),
        other => panic!("unexpected opcode {other}"),
    }
}

/// A native-width module whose lane op `make` builds runs in block 1 under EXEC `exec` and stores its result.
fn lane_op_module(
    mut b: super::super::super::wave::build::Build,
    exec: Option<u64>,
    make: impl FnOnce(&mut super::super::super::wave::build::Build, usize) -> ValueId,
) -> super::super::super::ir::Module {
    use super::super::super::cfg::{BlockId, StructuredNode, Terminator};
    use super::super::super::wave::build::*;
    let at = b.block();
    let e = exec.map_or(ValueId(0), |k| b.value(0, Ty::Mask, Op::Bits(k)));
    b.jump(0, at);
    if let Terminator::Jump(edge) = &mut b.m.blocks[0].terminator {
        edge.exec = ExecMask(e);
    }
    b.m.blocks[at].exec = ExecMask(e);
    b.effect_phi(at);
    let r = make(&mut b, at);
    let user = b.value(at, Ty::S(Scalar::U64), Op::Bits(0x1000));
    b.effect(at, |after| global_store(after, user, r));
    b.close_effect_phis();
    b.m.regions = vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(at))];
    b.m.verify().unwrap_or_else(|e| panic!("{e:?}"));
    b.m
}

/// Lower `m` on a host defaulting to `host` and emit it: words, or the refusal's obligation.
fn lane_op_emit(m: super::super::super::ir::Module, host: Width) -> Result<Vec<u32>, &'static str> {
    let guest = m.guest;
    lane_op_emit_as(m, host, super::super::WaveModel::Native(guest))
}

/// [`lane_op_emit`] under wave model `model`.
fn lane_op_emit_as(
    m: super::super::super::ir::Module,
    host: Width,
    model: super::super::WaveModel,
) -> Result<Vec<u32>, &'static str> {
    use super::super::super::contracts::WaveLowering;
    use super::super::super::wave::{Wave, build::*};
    let plan = WavePlan::seal(Wave.lower(crate::v2::records_fixture::on_records(m), options(caps(host, true))).unwrap_or_else(|e| panic!("{e:?}")));
    assert_eq!(plan.execution().model, model);
    match plan.emit(&Emitter) {
        Ok(e) => {
            let words = e.view().words.to_vec();
            if crate::spirv_val::is_available_for("vulkan1.3") {
                crate::spirv_val::validate_words(&words, "vulkan1.3").unwrap_or_else(|e| panic!("{e}"));
            }
            Ok(words)
        }
        Err(V2Error::Refused(r)) => Err(r.obligation),
        Err(e) => panic!("{e:?}"),
    }
}

fn count_op(words: &[u32], o: u16) -> usize {
    insts(&words[5..]).iter().filter(|(x, _)| *x == o).count()
}

const PIXEL_LANE: &str = "lane read of a pixel lane the host may not run";

/// Bucket 1B's `read(src, ff1(live & exec) & 31)` stored on a native W32 pixel wave.
fn ff1_live_read(gated: bool, kill: bool) -> super::super::super::ir::Module {
    use super::super::super::ir::{IoAccess, IoOp};
    use super::super::super::wave::build::*;
    lane_op_module(Build::ps(Width::W32), None, move |b, at| {
        if kill {
            b.effect(at, |after| {
                Op::Io(Box::new(IoAccess { after, op: IoOp::Kill { condition: None }, lanes: ExecMask(ValueId(0)), guard: None }))
            });
        }
        let x = b.value(at, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
        let src = if gated {
            let bit = b.value(at, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
            let zero = b.value(at, Ty::U32, Op::Bits(0));
            b.value(at, Ty::U32, Op::Select { condition: bit, yes: x, no: zero })
        } else {
            x
        };
        let user = b.value(at, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let lt = b.value(at, Ty::BOOL, cmp_lt(x, user));
        let ballot = b.value(at, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
        let s = b.value(at, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
        let word = b.value(at, Ty::U32, Op::Mask(MaskOp::ToBits, args(&[s])));
        let f = b.value(at, Ty::U32, Op::Int(IntOp::FindLsb, args(&[word])));
        let k31 = b.value(at, Ty::U32, Op::Bits(31));
        let index = b.value(at, Ty::U32, Op::Int(IntOp::And, args(&[f, k31])));
        b.value(at, Ty::U32, Op::Lane(LaneOp::Read, args(&[src, index])))
    })
}

/// Emit a native pixel module whose plan keeps the guest width, checking `spirv-val`.
fn native_pixel_insts(m: super::super::super::ir::Module) -> Vec<(u16, Vec<u32>)> {
    use super::super::super::contracts::{WaveLowering, WaveModel};
    use super::super::super::wave::{Wave, build::*};
    let guest = m.guest;
    let plan = WavePlan::seal(Wave.lower(crate::v2::records_fixture::on_records(m), options(caps(guest, true))).unwrap());
    assert_eq!(plan.execution().model, WaveModel::Native(guest));
    let words = plan.emit(&Emitter).unwrap_or_else(|e| panic!("{e:?}")).view().words.to_vec();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&words, "vulkan1.3").unwrap_or_else(|e| panic!("{e}"));
    }
    insts(&words[5..])
}

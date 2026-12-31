use super::super::super::cfg::{Block, BlockId, StructuredNode, Terminator};
use super::super::super::contracts::*;
use super::super::super::ir::*;
use super::super::Ctx;
use crate::HwStage;

/// A one-block compute entry sealed under `fp32`.
pub fn plan(fp32: EntryFp32Mode) -> WavePlan {
    let blocks = vec![Block::new(ExecMask(ValueId(0)), vec![ValueId(0)], Terminator::Return)];
    let values = vec![Value {
        offset: 0,
        ty: Ty::Mask,
        op: Op::EntryExec,
        guard: None,
    }];
    seal(fp32, SpirvProfile::new(true, false, true, false, true, true), FloatContract::Exact, blocks, values, vec![StructuredNode::Return(BlockId(0))])
}

/// [`plan`] under float contract `float`, on a host with native f16 (`Float16`) when `half`.
pub fn plan_float(fp32: EntryFp32Mode, float: FloatContract, half: bool) -> WavePlan {
    let blocks = vec![Block::new(ExecMask(ValueId(0)), vec![ValueId(0)], Terminator::Return)];
    let values = vec![Value { offset: 0, ty: Ty::Mask, op: Op::EntryExec, guard: None }];
    seal(fp32, SpirvProfile::new(true, false, true, half, true, true), float, blocks, values, vec![StructuredNode::Return(BlockId(0))])
}

fn seal(fp32: EntryFp32Mode, profile: SpirvProfile, float: FloatContract, blocks: Vec<Block>, values: Vec<Value>, regions: Vec<StructuredNode>) -> WavePlan {
    seal_target(fp32, profile, float, false, false, blocks, values, regions)
}

#[allow(clippy::too_many_arguments)]
fn seal_target(
    fp32: EntryFp32Mode,
    profile: SpirvProfile,
    float: FloatContract,
    host_isa_rdna2_aco: bool,
    float_controls_32_only: bool,
    blocks: Vec<Block>,
    values: Vec<Value>,
    regions: Vec<StructuredNode>,
) -> WavePlan {
    let options = V2Options {
        float,
        ..V2Options::for_tests(TargetCaps { pin32_stages: 1 << 7, profile, host_isa_rdna2_aco, float_controls_32_only, ..TargetCaps::for_tests(Width::W32) })
    };
    seal_options(fp32, options, blocks, values, regions)
}

/// [`plan_float`] on NVIDIA's contract with native f16, on a device that answered `driver_floats`.
pub fn plan_driver(driver_floats: DriverFloats) -> WavePlan {
    let blocks = vec![Block::new(ExecMask(ValueId(0)), vec![ValueId(0)], Terminator::Return)];
    let values = vec![Value { offset: 0, ty: Ty::Mask, op: Op::EntryExec, guard: None }];
    let options = V2Options {
        float: FloatContract::NvObservation,
        driver_floats,
        ..V2Options::for_tests(TargetCaps { pin32_stages: 1 << 7, profile: SpirvProfile::new(true, false, true, true, true, true), ..TargetCaps::for_tests(Width::W32) })
    };
    seal_options(EntryFp32Mode::FlushToZero, options, blocks, values, vec![StructuredNode::Return(BlockId(0))])
}

fn seal_options(fp32: EntryFp32Mode, options: V2Options, blocks: Vec<Block>, values: Vec<Value>, regions: Vec<StructuredNode>) -> WavePlan {
    let m = Module {
        stage: HwStage::Cs,
        guest: Width::W64,
        entry: BlockId(0),
        workgroup_size: Some([128, 1, 1]),
        blocks,
        values,
        regions,
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    };
    let req = RouteRequest {
        model: WaveModel::IndependentHalves,
        pin: None,
        remap: Remap::IndependentHalves,
        physical: Some([128, 1, 1]),
        barriers: BarrierTrace(vec![]),
        convergence: Convergence::Independent,
        quad_derivatives: false,
        dead: vec![],
        fp32_mode: fp32,
    };
    WavePlan::seal(CertifiedRoute::certify(m, options, req).unwrap())
}

pub fn ctx(plan: &WavePlan) -> Ctx<'_> {
    Ctx::new(plan).unwrap()
}

/// Plain f32 site mode with the given flushes.
pub fn mode(flush_input: bool, flush_output: bool) -> FpMode {
    FpMode {
        precision: Precision::Single,
        rounding: Rounding::NearestEven,
        nan: NanPolicy::PreservePayload,
        flush_input,
        flush_output,
        absolute: [false; 3],
        negate: [false; 3],
        negate_hi: [false; 3],
        scale: Scale::One,
        clamp: false,
        legacy: false,
        ieee: true,
        dx10_clamp: true,
    }
}

/// `(opcode, words after the opcode word)` of each instruction.
pub fn insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        out.push((words[i] as u16, words[i + 1..i + n].to_vec()));
        i += n;
    }
    out
}

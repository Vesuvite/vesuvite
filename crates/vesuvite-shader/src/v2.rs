//! Independent SSA compiler. Raw inputs only; no runtime selector lives here.
mod births;
mod certify;
pub mod cfg;
pub mod contracts;
mod driver;
mod dump;
mod emit_spirv;
pub(in crate::v2) mod host;
pub mod inspect;
pub mod ir;
mod lift_alu;
pub mod lift_cfg;
mod lift_io;
mod lift_mem;
mod opt;
pub mod pass;
mod root_reach;
pub mod schedule;
pub mod source_map;
pub mod thread_form;
mod wave;
mod write_order;

pub(crate) use lift_io::parse as parse_signature;

pub use contracts::{
    POLICY_REVISION, TABLE_EMPTY_ROOT, TABLE_HEADER_LEN_MASK, TABLE_HEADER_TAG,
    TABLE_HEADER_TAG_MASK, TABLE_LEN_MASK,
};
pub use driver::{translate, translate_with};
pub(crate) use host::plan_refusal;
pub use host::root_params;
#[cfg(test)]
pub(crate) use emit_spirv::{LinkedStages, demoted_pixels, ms_to_ps, vs_to_ps};

use cfg::{Block, BlockId, StructuredNode, Terminator};
use contracts::{
    BarrierTrace, CertifiedRoute, Convergence, EmittedLayout, Encoded, EntryFp32Mode, Phase,
    Reflection, Remap, RouteRequest, SpirvEmitter, V2Error, V2Options, V2Output, WaveModel,
    WavePlan, refuse,
};
use ir::{ExecMask, Interface, Module, Op, Ty, Value, ValueId};

/// Entry-point names a v2 module may declare and `CacheIdentity::decode` may return.
pub static ENTRY_POINTS: &[&str] = &["main"];

/// A minimal valid GLCompute module with entry `main` and the given `LocalSize`.
pub fn fixture_cs_words(local: [u32; 3]) -> Vec<u32> {
    let name = u32::from_le_bytes(*b"main");
    vec![
        0x0723_0203,
        0x0001_0600,
        0,
        5,
        0,
        (2 << 16) | 17,
        1,
        (3 << 16) | 14,
        0,
        1,
        (5 << 16) | 15,
        5,
        1,
        name,
        0,
        (6 << 16) | 16,
        1,
        17,
        local[0],
        local[1],
        local[2],
        (2 << 16) | 19,
        2,
        (3 << 16) | 33,
        3,
        2,
        (5 << 16) | 54,
        2,
        1,
        0,
        3,
        (2 << 16) | 248,
        4,
        (1 << 16) | 253,
        (1 << 16) | 56,
    ]
}

/// Hands fixed words to the sealed plan, once.
struct FixedWords {
    stage: crate::HwStage,
    wave: WaveModel,
    payload: std::cell::RefCell<Option<(Vec<u32>, Reflection)>>,
}

impl SpirvEmitter for FixedWords {
    fn encode(&self, _plan: &WavePlan) -> Result<Encoded, V2Error> {
        let (words, reflection) = self
            .payload
            .borrow_mut()
            .take()
            .ok_or_else(|| refuse(Phase::Emit, "fixture words already emitted"))?;
        Ok(Encoded {
            paired_effects: Vec::new(),
            stage: self.stage,
            words,
            entry_point: ENTRY_POINTS[0],
            wave: self.wave,
            reflection,
            loop_caps: Vec::new(),
            uniform_left: Vec::new(),
            layout: EmittedLayout::default(),
        })
    }
}

/// A trivial module (entry tokens, `Return`) through the real certify, emit checks and validation.
pub fn fixture_output(
    stage: crate::HwStage,
    options: V2Options,
    words: Vec<u32>,
    reflection: Reflection,
) -> Result<V2Output, V2Error> {
    let width = options.target.default_width;
    let value = |ty, op| Value {
        offset: 0,
        ty,
        op,
        guard: None,
    };
    let module = Module {
        stage,
        guest: width,
        entry: BlockId(0),
        blocks: vec![Block::new(
            ExecMask(ValueId(0)),
            vec![ValueId(0), ValueId(1)],
            Terminator::Return,
        )],
        values: vec![
            value(Ty::Mask, Op::EntryExec),
            value(Ty::Effect, Op::EntryEffect),
        ],
        regions: vec![StructuredNode::Return(BlockId(0))],
        workgroup_size: reflection.workgroup_size,
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    };
    let model = WaveModel::Native(width);
    let route = CertifiedRoute::certify(
        module,
        options,
        RouteRequest {
            model,
            pin: None,
            remap: Remap::Identity,
            physical: reflection.workgroup_size,
            barriers: BarrierTrace(Vec::new()),
            convergence: Convergence::Independent,
            quad_derivatives: false,
            dead: Vec::new(),
            fp32_mode: EntryFp32Mode::Unconstrained,
        },
    )?;
    WavePlan::seal(route).emit(&FixedWords {
        stage,
        wave: model,
        payload: std::cell::RefCell::new(Some((words, reflection))),
    })
}

/// A validated, identity-bearing fixture translation; compute only.
pub fn fixture_translation(stage: crate::HwStage, options: V2Options) -> Result<V2Output, V2Error> {
    if stage != crate::HwStage::Cs {
        return Err(refuse(Phase::Emit, "fixture stage not supported"));
    }
    let local = [64, 1, 1];
    fixture_output(
        stage,
        options,
        fixture_cs_words(local),
        Reflection {
            workgroup_size: Some(local),
            ..Reflection::default()
        },
    )
}

#[cfg(test)]
mod boundary_tests;

#[cfg(test)]
mod records_fixture;

#[cfg(test)]
pub(crate) mod contract_tests;

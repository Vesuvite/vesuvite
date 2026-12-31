//! G: SPIR-V serialization of a sealed `WavePlan`.
mod analysis;
pub(in crate::v2) mod control;
mod helpers;
mod ids;
mod interface;
mod math;
mod memory;
mod modes;
#[cfg(test)]
mod hardening_tests;
#[cfg(test)]
mod tests;
mod types;
mod validate;

#[cfg(test)]
pub(crate) use interface::tests::{LinkedStages, demoted_pixels, ms_to_ps, vs_to_ps};

use super::births::{EmitOrigins, Mark};
use super::cfg::BlockId;
use super::contracts::{
    Encoded, FloatContract, Phase, Reflection, Refusal, SpirvEmitter, V2Error, WaveModel, WavePlan,
    refuse,
};
use super::host::position_slice;
pub(super) use super::host::{DescFlags, DescRepr};
use super::ir::{FxMap, HostOp, Module, Op, Scalar, Ty, Value, ValueId, Width};
use super::schedule::{EffectBinding, EmittedLayout};
use ids::{Body, ValueIds};
pub(super) use validate::result_slot;
use std::cell::OnceCell;
use types::{Spv, TypeKey, op};

/// Emits a plan whose loop reports name no program (hash 0).
#[cfg(test)]
pub struct Emitter;

/// Emits one program's plan; its loop reports name it by `report_hash` (`emit::by_hash::hash` of its container).
pub struct ProgramEmitter {
    pub report_hash: u64,
    /// Record which IR value each word came from in `EmittedLayout::origins`.
    pub origins: bool,
}

#[cfg(test)]
impl SpirvEmitter for Emitter {
    fn encode(&self, plan: &WavePlan) -> Result<Encoded, V2Error> {
        ProgramEmitter { report_hash: 0, origins: false }.encode(plan)
    }
}

impl SpirvEmitter for ProgramEmitter {
    fn encode(&self, plan: &WavePlan) -> Result<Encoded, V2Error> {
        let mut c = Ctx::new(plan)?;
        c.report_hash = self.report_hash;
        if self.origins {
            c.f.marks = Some(Vec::new());
            c.pre.marks = Some(Vec::new());
        }
        c.run()
    }
}

pub(super) type R<T> = Result<T, V2Error>;

pub(super) fn value_blocks(m: &Module) -> Vec<u32> {
    let mut value_block = vec![u32::MAX; m.values.len()];
    for (b, block) in m.blocks.iter().enumerate() {
        for &v in &block.instructions {
            value_block[v.index()] = b as u32;
        }
    }
    value_block
}

pub(super) fn refuse_at(offset: usize, obligation: &'static str) -> V2Error {
    V2Error::Refused(Refusal {
        phase: Phase::Emit,
        offset: Some(offset),
        obligation,
        pass: None,
    })
}

pub(super) fn no(obligation: &'static str) -> V2Error {
    refuse(Phase::Emit, obligation)
}

/// Which operations round on their own, as the title's instructions do, where the host may otherwise contract.
enum OwnRounding {
    Free,
    /// The values an exported position depends on.
    Position(Vec<bool>),
    /// The whole module, helpers included.
    All,
}

impl OwnRounding {
    fn of(m: &Module) -> Self {
        match m.stage {
            crate::HwStage::Ms => Self::All,
            crate::HwStage::Vs => Self::Position(position_slice(m)),
            _ => Self::Free,
        }
    }

    fn everywhere(&self) -> bool {
        matches!(self, Self::All)
    }

    fn holds(&self, v: ValueId) -> bool {
        match self {
            Self::Free => false,
            Self::Position(slice) => slice.get(v.index()).copied().unwrap_or(false),
            Self::All => true,
        }
    }
}

pub(super) struct Ctx<'a> {
    plan: &'a WavePlan,
    m: &'a Module,
    s: Spv,
    vals: ValueIds,
    /// The entry function after its first label.
    f: Body,
    /// Entry-invariant reads hoisted to the start of the entry block.
    pre: Body,
    /// Function-scope variables of the entry function.
    vars: Vec<u32>,
    helpers: helpers::Helpers,
    casts: math::Casts,
    io: interface::Io,
    mem: memory::Mem,
    native_half: bool,
    #[allow(dead_code)]
    zero_init_workgroup_memory: bool,
    #[allow(dead_code)]
    host_isa_rdna2_aco: bool,
    #[allow(dead_code)]
    float_controls_32_only: bool,
    live: Vec<bool>,
    own_rounding: OwnRounding,
    extract_only: Vec<bool>,
    labels: Vec<u32>,
    /// Last SPIR-V label of each emitted block, the predecessor its successors' phis name.
    tails: Vec<u32>,
    layout: EmittedLayout,
    bindings: Vec<EffectBinding>,
    /// Result id of each emitted effect (`0` = unset), indexed by `ValueId`, for its `Loaded` projection.
    results: Vec<u32>,
    reflection: Reflection,
    /// Phi operands naming a predecessor tail not yet known: (word index in `f`, block).
    phi_patches: Vec<(usize, BlockId)>,
    entry_label: u32,
    /// The program hash loop reports carry.
    report_hash: u64,
    /// Block index of each value placed in a block, `u32::MAX` for none.
    value_block: Vec<u32>,
    /// Every read of a sampler descriptor, by descriptor.
    sampler_readers: OnceCell<FxMap<ValueId, Vec<ValueId>>>,
}

impl<'a> Ctx<'a> {
    fn new(plan: &'a WavePlan) -> R<Self> {
        let m = plan.module();
        if !matches!(
            m.stage,
            crate::HwStage::Cs | crate::HwStage::Ps | crate::HwStage::Vs | crate::HwStage::Ms
        ) {
            return Err(no("stage not supported by the emitter"));
        }
        let mut c = Self {
            plan,
            m,
            s: Spv::new(),
            vals: ValueIds::new(m.values.len()),
            f: Body::with_capacity(m.values.len().saturating_mul(5).max(128)),
            pre: Body::default(),
            vars: Vec::new(),
            helpers: helpers::Helpers::default(),
            casts: math::Casts::default(),
            io: interface::Io::default(),
            mem: memory::Mem::default(),
            native_half: plan.options().target.profile.native_half(),
            zero_init_workgroup_memory: plan.options().target.zero_init_workgroup_memory,
            host_isa_rdna2_aco: plan.options().target.host_isa_rdna2_aco,
            float_controls_32_only: plan.options().target.float_controls_32_only,
            live: Vec::new(),
            own_rounding: OwnRounding::Free,
            extract_only: Vec::new(),
            labels: vec![0; m.blocks.len()],
            tails: vec![0; m.blocks.len()],
            layout: EmittedLayout::default(),
            bindings: Vec::new(),
            results: vec![0; m.values.len()],
            reflection: Reflection::default(),
            phi_patches: Vec::new(),
            entry_label: 0,
            report_hash: 0,
            value_block: value_blocks(m),
            sampler_readers: OnceCell::new(),
        };
        c.f.contract_freely = c.relaxed();
        c.pre.contract_freely = c.relaxed();
        if c.relaxed() {
            c.own_rounding = OwnRounding::of(m);
        }
        c.f.own_rounding = c.own_rounding.everywhere();
        c.pre.own_rounding = c.own_rounding.everywhere();
        c.liveness();
        Ok(c)
    }

    pub(super) fn desc_repr(&self, v: ValueId) -> Option<DescRepr> {
        if let Some(Op::Host(HostOp::SlotDesc { .. })) = self.m.values.get(v.index()).map(|x| &x.op) {
            return Some(DescRepr::Slot);
        }
        self.plan.host().mem_meta.desc_repr.get(v.index()).copied().flatten()
    }

    pub(super) fn desc_flags(&self, v: ValueId) -> DescFlags {
        self.plan.host().mem_meta.desc_flags.get(v.index()).copied().unwrap_or(DescFlags::NONE)
    }

    pub(super) fn relaxed(&self) -> bool {
        self.plan.options().float == FloatContract::NvObservation
    }

    pub(super) fn native_alu(&self) -> bool {
        self.relaxed() && !self.in_helper_body()
    }

    /// SPIR-V id of `v`.
    pub fn val(&mut self, v: ValueId) -> u32 {
        self.vals.get(&mut self.s, v)
    }

    pub(super) fn result_of(&self, effect: ValueId) -> Option<u32> {
        self.results.get(effect.index()).copied().filter(|&id| id != 0)
    }

    pub(super) fn set_result(&mut self, effect: ValueId, id: u32) {
        let i = effect.index();
        if self.results.len() <= i {
            self.results.resize(i + 1, 0);
        }
        self.results[i] = id;
    }

    pub(super) fn value_block(&self, v: ValueId) -> Option<BlockId> {
        let b = *self.value_block.get(v.index())?;
        (b != u32::MAX).then_some(BlockId(b as usize))
    }

    pub fn value(&self, v: ValueId) -> &'a Value {
        &self.m.values[v.index()]
    }

    pub fn offset(&self, v: ValueId) -> usize {
        self.m.values[v.index()].offset
    }

    /// The SPIR-V type carrying an IR data or mask type.
    pub fn repr(&mut self, ty: Ty) -> R<u32> {
        Ok(match ty {
            Ty::S(s) => self.scalar(s),
            Ty::V(s, n) if (2..=4).contains(&n) && s != Scalar::Bool => {
                let e = self.scalar(s);
                self.s.vec(e, u32::from(n))
            }
            Ty::V(s, n) if n > 4 && s != Scalar::Bool => {
                let e = self.scalar(s);
                let len = self.s.uc(u32::from(n));
                self.s.ty(TypeKey::Array(e, len, None))
            }
            Ty::Mask => self.mask_ty(),
            Ty::V(..) | Ty::Effect | Ty::Desc(_) => return Err(no("type has no SPIR-V value")),
        })
    }

    pub fn scalar(&mut self, s: Scalar) -> u32 {
        match s {
            Scalar::Bool => self.s.bool(),
            Scalar::U16 | Scalar::U32 => self.s.u32(),
            Scalar::F16 if !self.native_half => self.s.u32(),
            Scalar::F16 => self.s.f16(),
            Scalar::U64 => self.s.u64(),
            Scalar::F32 => self.s.f32(),
            Scalar::F64 => self.s.f64(),
        }
    }

    pub fn mask_ty(&mut self) -> u32 {
        match self.m.guest {
            Width::W32 => self.s.u32(),
            Width::W64 => self.s.uvec(2),
        }
    }

    /// The SPIR-V type of value `v`, descriptors included.
    pub fn value_ty(&mut self, v: ValueId) -> R<u32> {
        match &self.m.values[v.index()].op {
            Op::Host(HostOp::BindHandle { key, .. }) => {
                let key = *key;
                return Ok(self.mem_handle_ty(key));
            }
            Op::Host(HostOp::SlotDesc { .. }) => return Ok(self.s.u32()),
            _ => {}
        }
        match self.value(v).ty {
            Ty::Desc(_) => match self.desc_repr(v) {
                Some(DescRepr::Bda) => Ok(self.s.uvec(3)),
                Some(DescRepr::Slot) => Ok(self.s.u32()),
                None => Err(refuse_at(self.offset(v), "descriptor value missing desc_repr")),
            },
            ty => self.repr(ty),
        }
    }

    fn run(mut self) -> R<Encoded> {
        self.run_inner()
    }

    pub(super) fn run_inner(&mut self) -> R<Encoded> {
        self.check_push_plan()?;
        interface::declare(self)?;
        self.walk()?;
        if let Some(v) = self.vals.undefined() {
            return Err(refuse_at(self.offset(v), "value read where it is not defined"));
        }
        let words = self.assemble()?;
        validate::check(&words, self)?;
        let reflection = self.reflect();
        let mut layout = std::mem::take(&mut self.layout);
        layout.values = self.vals.layout();
        Ok(Encoded {
            paired_effects: std::mem::take(&mut self.bindings),
            stage: self.m.stage,
            words,
            entry_point: super::ENTRY_POINTS[0],
            wave: self.plan.execution().model,
            reflection,
            loop_caps: self
                .plan
                .host()
                .lowering_meta
                .loop_cap_guards
                .iter()
                .map(|g| super::contracts::LoopCap { offset: g.offset, limit: g.limit })
                .collect(),
            uniform_left: self.plan.host().lowering_meta.uniform_left.clone(),
            layout,
        })
    }

    fn assemble(&mut self) -> R<Vec<u32>> {
        self.assemble_with(modes::entry_modes)
    }

    /// Lay the sections out in the order SPIR-V requires, with `modes` deriving the entry's execution modes.
    fn assemble_with(
        &mut self,
        modes: fn(&mut Self, u32, &[u32], &[u32]) -> R<Vec<u32>>,
    ) -> R<Vec<u32>> {
        let entry = self.s.id();
        let void = self.s.void();
        let fn_ty = self.s.ty(TypeKey::Function(void, Vec::new()));
        self.pre.flush_contraction(&mut self.s);
        self.f.flush_contraction(&mut self.s);
        let mut body = Vec::with_capacity(self.vars.len() + self.pre.words.len() + self.f.words.len() + 16);
        types::inst(&mut body, op::FUNCTION, &[void, entry, 0, fn_ty]);
        types::inst(&mut body, op::LABEL, &[self.entry_label]);
        body.extend_from_slice(&self.vars);
        let pre_at = body.len();
        body.extend_from_slice(&self.pre.words);
        let f_at = body.len();
        body.extend_from_slice(&self.f.words);
        types::inst(&mut body, op::FUNCTION_END, &[]);
        let helper_words = self.helpers.finish(&mut self.s)?;
        let modes = modes(self, entry, &body, &helper_words)?;
        let mut out = Vec::with_capacity(
            self.s.annotations.len() + self.s.globals.len() + body.len() + helper_words.len() + modes.len() + 128,
        );
        out.extend_from_slice(&[0x0723_0203, 0x0001_0600, 0, 0, 0]);
        let mut caps: Vec<u32> = self.s.caps.iter().copied().collect();
        caps.sort_unstable();
        for c in caps {
            types::inst(&mut out, op::CAPABILITY, &[c]);
        }
        let mut exts: Vec<&'static str> = self.s.exts.iter().copied().collect();
        exts.sort_unstable();
        for e in exts {
            types::inst(&mut out, op::EXTENSION, &types::string(e));
        }
        if let Some(id) = self.s.glsl_import() {
            let mut a = vec![id];
            a.extend(types::string("GLSL.std.450"));
            types::inst(&mut out, op::EXT_INST_IMPORT, &a);
        }
        let addressing = if self.s.physical { 5348 } else { 0 };
        types::inst(&mut out, op::MEMORY_MODEL, &[addressing, 1]);
        let mut ep = vec![interface::exec_model(self.m.stage), entry];
        ep.extend(types::string(super::ENTRY_POINTS[0]));
        ep.extend(&self.s.variables);
        types::inst(&mut out, op::ENTRY_POINT, &ep);
        out.extend(modes);
        out.extend_from_slice(&self.s.annotations);
        out.extend_from_slice(&self.s.globals);
        self.record_origins(out.len(), pre_at, f_at, body.len());
        out.extend(body);
        out.extend(helper_words);
        out[3] = self.s.bound();
        Ok(out)
    }

    /// Rebase both bodies' marks onto the finished module, whose entry function starts at word `base`.
    fn record_origins(&mut self, base: usize, pre_at: usize, f_at: usize, len: usize) {
        let (Some(pre), Some(f)) = (self.pre.marks.take(), self.f.marks.take()) else { return };
        let at = |to: usize| move |(w, m): (u32, Mark)| ((base + to) as u32 + w, m);
        self.layout.origins = Some(EmitOrigins {
            marks: pre
                .into_iter()
                .map(at(pre_at))
                .chain(std::iter::once((0, Mark::Prologue)).chain(f).map(at(f_at)))
                .collect(),
            entry_at: base as u32,
            helpers_at: (base + len) as u32,
        });
    }

    /// Attribute the words both bodies gain from here on to `mark`, when a source map is being recorded.
    pub(super) fn mark(&mut self, mark: Mark) {
        self.f.mark(mark);
        self.pre.mark(mark);
    }

    fn reflect(&mut self) -> Reflection {
        let e = self.plan.execution();
        let mut r = std::mem::take(&mut self.reflection);
        r.workgroup_size = e.physical;
        r.required_subgroup_size = e.pinned.map(|w| w.lanes());
        r.capabilities = validate::capability_bits(&self.s.caps);
        if self.m.stage == crate::HwStage::Ps {
            r.ps_quads = Some(e.quad_derivatives);
        }
        interface::reflect(self, &mut r);
        memory::reflect(self, &mut r);
        r.push_plan = self.plan.host().mem_meta.push_plan.clone();
        r
    }
}

//! A: the fixed v2 pipeline; no retry, no second emission, no call into v1.
use super::births;
use super::contracts::{IrPass, LiftInput, LiftStage, V2Error, V2Options, V2Output, Validation, WavePlan};
use super::ir::Module;
use super::wave::{ThreadForm, threads};
use crate::{NativeProgram, gfx10};

/// IR snapshot points of the pipeline, in pass order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Checkpoint {
    Lift,
    Opt,
    Bind,
    Wave,
}

/// Read-only taps on the one pipeline; `()` taps nothing and compiles away.
pub(in crate::v2) trait Observer {
    const RECORDS_PASSES: bool = false;
    const DUMPS_ON_FAIL: bool = false;
    /// The caller holds a `births::Recorder` and wants the emitter's `EmitOrigins`.
    const RECORDS_ORIGINS: bool = false;
    /// A proven thread form may take the place of the wave route.
    const OFFERS_THREADS: bool = true;
    fn decoded(&mut self, _instructions: &[gfx10::Instruction]) {}
    /// Called for `Lift`, `Opt` and `Bind`.
    fn module(&mut self, _at: Checkpoint, _module: &Module) {}
    /// The IR the phase ending at `at` left behind when that phase failed.
    fn failed(&mut self, at: Checkpoint, module: &Module) {
        self.module(at, module)
    }
    fn pass_event(&mut self, _event: &super::pass::PassEvent) {}
    fn on_pass_failure(&mut self, _dump: &super::pass::PassFailureDump) {}
    /// The sealed host module: lowered, `opt::post`-optimized (unless `disable_opt`) and re-verified.
    fn lowered(&mut self, _host: &super::host::HostModule) {}
    fn planned(&mut self, _plan: &WavePlan) {}
}

impl Observer for () {}

/// Translate exactly `native.code`; never the patched code. Loop reports name the program by `report_hash`.
pub fn translate(
    container: &[u8],
    native: &NativeProgram,
    options: V2Options,
    report_hash: u64,
) -> Result<V2Output, V2Error> {
    translate_with(container, native, options, report_hash, Validation::Required)
}

/// `translate` with the caller's choice of spirv-val.
pub fn translate_with(
    container: &[u8],
    native: &NativeProgram,
    options: V2Options,
    report_hash: u64,
    validation: Validation,
) -> Result<V2Output, V2Error> {
    run_program(container, native, options, report_hash, validation, &mut ())
}

/// What every log line of a translation names its program by, whichever pass writes it.
fn named(report_hash: u64) -> tracing::span::EnteredSpan {
    tracing::error_span!("shader", program = %format_args!("{report_hash:016x}")).entered()
}

/// `translate` under observation, always validated; loop reports name no program.
pub(super) fn run(
    container: &[u8],
    native: &NativeProgram,
    options: V2Options,
    obs: &mut impl Observer,
) -> Result<V2Output, V2Error> {
    run_program(container, native, options, 0, Validation::Required, obs)
}

pub(super) fn run_program(
    container: &[u8],
    native: &NativeProgram,
    options: V2Options,
    report_hash: u64,
    validation: Validation,
    obs: &mut impl Observer,
) -> Result<V2Output, V2Error> {
    let _program = named(report_hash);
    let instructions = gfx10::decode(&native.code)?;
    obs.decoded(&instructions);
    compile_observed(
        &LiftInput {
            container,
            native,
            instructions: &instructions,
            options: &options,
        },
        report_hash,
        validation,
        obs,
    )
}

#[cfg(test)]
pub(super) fn compile(raw: &LiftInput<'_>) -> Result<V2Output, V2Error> {
    compile_observed(raw, 0, Validation::Required, &mut ())
}

fn compile_observed<O: Observer>(
    raw: &LiftInput<'_>,
    report_hash: u64,
    validation: Validation,
    obs: &mut O,
) -> Result<V2Output, V2Error> {
    let s = super::lift_cfg::LiftCfg.lift(raw, ())?;
    let s = super::lift_alu::LiftAlu.lift(raw, s)?;
    let s = super::lift_mem::LiftMem.lift(raw, s)?;
    let s = super::lift_io::LiftIo.lift(raw, s)?;
    let io = super::lift_io::reflect(raw)?;
    let mut m = s.seal()?;
    m.interface = io.interface(raw.native);
    obs.module(Checkpoint::Lift, &m);
    let optimized = births::during("opt", &mut m, |m| m.values.len(), |m| {
        super::opt::Optimize { optional: !raw.options.disable_opt }.run_observed(m, report_hash, obs)
    });
    match optimized {
        Ok(()) => obs.module(Checkpoint::Opt, &m),
        Err(e) => {
            obs.failed(Checkpoint::Opt, &m);
            return Err(e);
        }
    }
    births::during("bind", &mut m, |m| m.values.len(), |m| super::lift_mem::Bind { native: raw.native }.run(m))?;
    obs.module(Checkpoint::Bind, &m);
    births::enter("wave", m.values.len());
    run_bound(m, raw.options, report_hash, validation, obs)
}

/// A bound guest module to SPIR-V: one thread per invocation where that is proven, else its wave route.
pub(in crate::v2) fn run_bound<O: Observer>(
    m: Module,
    options: &V2Options,
    report_hash: u64,
    validation: Validation,
    obs: &mut O,
) -> Result<V2Output, V2Error> {
    let offer = |m: &Module, options: &V2Options| if O::OFFERS_THREADS { threads::offer(m, options) } else { Err(ThreadForm::Untried) };
    run_attempt(m, offer, options, report_hash, validation, obs)
}

/// `run_bound` with `propose` as the thread route's answer: `m` stays until its thread module is emitted, and runs if anything refuses that one.
pub(in crate::v2) fn run_attempt<O: Observer>(
    m: Module,
    propose: impl FnOnce(&Module, &V2Options) -> Result<Module, ThreadForm>,
    options: &V2Options,
    report_hash: u64,
    validation: Validation,
    obs: &mut O,
) -> Result<V2Output, V2Error> {
    let emitter = super::emit_spirv::ProgramEmitter { report_hash, origins: O::RECORDS_ORIGINS };
    let emit = |plan: &WavePlan, obs: &mut O| {
        obs.lowered(plan.host());
        obs.planned(plan);
        plan.emit_with(&emitter, validation)
    };
    let before = births::mark();
    let form = match propose(&m, options) {
        Ok(alone) => {
            let made = WavePlan::lower_threads_observed(alone, *options, report_hash, obs).and_then(|plan| emit(&plan, obs));
            match made {
                Ok(out) => return Ok(out),
                Err(e) => threads::dropped(&m, &e),
            }
        }
        Err(form) => form,
    };
    births::rewind(before);
    let mut plan = WavePlan::lower_observed(m, *options, report_hash, obs)?;
    plan.note_threads(form);
    emit(&plan, obs)
}

#[cfg(test)]
mod tests;

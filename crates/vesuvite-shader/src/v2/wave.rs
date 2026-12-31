//! F: wave route selection, certification and lowering.
pub(in crate::v2) mod barriers;
pub(in crate::v2) mod dependence;
pub(in crate::v2) mod exchange;
pub(in crate::v2) mod guards;
mod lds_order;
pub(in crate::v2) mod lower;
pub(in crate::v2) mod pairs;
mod route_choice;
pub(in crate::v2) mod threads;

use super::cfg::Dominance;
use super::contracts::{
    CertifiedRoute, Convergence, EntryFp32Mode, FloatContract, Phase, Refusal, Remap, RouteRequest,
    SpirvProfile, TargetCaps, V2Error, V2Options, WaveLowering, WaveModel, refuse,
};
use super::ir::{CvtOp, FpOp, MixSrc, Module, Op, Rounding, Scalar, Ty, ValueId, Width};
use crate::HwStage;
use barriers::BarrierPlan;
use dependence::{Dependence, Mode};
use exchange::ExchangePlan;
use guards::Witness;
pub use lds_order::NativeLds;
use pairs::PairPlan;
pub use route_choice::{RouteChoice, RouteReason};
pub use threads::ThreadForm;

#[cfg_attr(not(test), allow(dead_code, reason = "WaveLowering impl used by tests and WavePlan::lower"))]
pub struct Wave;

impl WaveLowering for Wave {
    fn lower(&self, module: Module, options: V2Options) -> Result<CertifiedRoute, V2Error> {
        CertifiedRoute::certify_selected(module, options)
    }
}

/// Why the wide Wave64 route tried first was refused, when the plan runs the other one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteRefusal {
    pub offset: Option<usize>,
    pub obligation: &'static str,
}

impl RouteRefusal {
    fn note(tried: WaveModel, error: &V2Error) -> Self {
        let refusal = match error {
            V2Error::Refused(r) => Self { offset: r.offset, obligation: r.obligation },
            _ => Self { offset: None, obligation: "route planning failed without a refusal" },
        };
        tracing::debug!(?tried, offset = ?refusal.offset, obligation = refusal.obligation, ?error, "wide wave route refused");
        refusal
    }

    /// Reports that the module runs `taken` because `tried` refused it.
    fn warn_fallback(self, tried: WaveModel, taken: WaveModel, m: &Module) {
        tracing::warn!(?tried, ?taken, stage = ?m.stage, workgroup = ?m.workgroup_size, offset = ?self.offset, obligation = self.obligation, "Wave64 guest fell back to its other wide route");
    }
}

/// Everything F decided for one module: the route, its evidence and its lowering plans.
#[derive(Clone, Debug)]
pub struct RoutePlan {
    pub model: WaveModel,
    pub pin: Option<Width>,
    pub remap: Remap,
    pub physical: Option<[u32; 3]>,
    pub convergence: Convergence,
    pub quad_derivatives: bool,
    pub barriers: BarrierPlan,
    pub dead: Vec<Witness>,
    pub fp32: Fp32Plan,
    pub pairs: Option<PairPlan>,
    pub exchange: Option<ExchangePlan>,
    pub native_lds: NativeLds,
    pub refused_first: Option<RouteRefusal>,
    /// Set when the split exchange planned and the choice between the wide routes was made on cost.
    pub choice: Option<RouteChoice>,
    pub zero_init_workgroup_memory: bool,
    /// Graphics-halves reads the emitter resolves without a collective; empty on every other route.
    pub(in crate::v2) pinned: dependence::PinnedReads,
    /// What the thread route, asked before any other, made of the module.
    pub threads: ThreadForm,
}

impl RoutePlan {
    pub fn request(&self) -> RouteRequest {
        RouteRequest {
            model: self.model,
            pin: self.pin,
            remap: self.remap,
            physical: self.physical,
            barriers: self.barriers.trace(),
            convergence: self.convergence,
            quad_derivatives: self.quad_derivatives,
            dead: guards::dead_edges(self.model, &self.dead),
            fp32_mode: self.fp32.mode,
        }
    }
}

fn pinnable(m: &Module, target: &TargetCaps, width: Width) -> bool {
    let stages = match width {
        Width::W32 => target.pin32_stages,
        Width::W64 => target.pin64_stages,
    };
    stages & (1 << (m.stage as u32)) != 0
}

/// The pin a `width`-dependent route requests: none where the stage cannot pin, or where a workgroup-free stage already runs at `width` because the host pins it to no other width (workgroup stages keep it: only a pin buys full subgroups).
fn pin(m: &Module, target: &TargetCaps, width: Width) -> Option<Width> {
    let other = match width {
        Width::W32 => Width::W64,
        Width::W64 => Width::W32,
    };
    let fixed = width == target.default_width && !pinnable(m, target, other) && m.workgroup_size.is_none();
    (pinnable(m, target, width) && !fixed).then_some(width)
}

/// Convergence a non-paired route needs: maximal when available for collectives, subgroup fences and pixel quads.
fn convergence(m: &Module, target: &TargetCaps, quad: bool, fenced: bool) -> Convergence {
    let collective = fenced || m.values.iter().any(|v| v.op.traits().collective);
    if !(collective || quad) {
        Convergence::Independent
    } else if target.profile.maximal_reconvergence() {
        Convergence::Maximal
    } else if collective && !quad && target.subgroup_uniform_cf {
        Convergence::SubgroupUniform
    } else {
        Convergence::Independent
    }
}

/// Plans a `Native` route's in-wave LDS fences and the convergence they need.
fn order_native_lds(plan: &mut RoutePlan, m: &Module, target: &TargetCaps, dep: &Dependence) -> Result<(), V2Error> {
    plan.native_lds = NativeLds::plan(m, &plan.barriers, dep);
    let Some(&first) = plan.native_lds.fences.first() else {
        return Ok(());
    };
    plan.convergence = convergence(m, target, false, true);
    if plan.convergence == Convergence::Independent {
        return Err(V2Error::Refused(Refusal {
            phase: Phase::Wave,
            pass: None,
            offset: Some(m.values[first.index()].offset),
            obligation: "in-wave LDS order needs a reconvergence mode",
        }));
    }
    Ok(())
}

#[cfg(test)]
pub(in crate::v2) fn select(m: &Module, options: &V2Options) -> Result<RoutePlan, V2Error> {
    Ok(analyze_route(m, options)?.plan)
}

pub(super) struct Selection {
    pub plan: RoutePlan,
    pub uniformity: Option<barriers::Uniformity>,
    pub dependence: Option<Dependence>,
}

pub(super) fn analyze_route(m: &Module, options: &V2Options) -> Result<Selection, V2Error> {
    let target = &options.target;
    let (uniformity, barriers) = if barriers::has_barriers(m) {
        let (u, b) = BarrierPlan::plan(m)?;
        (Some(u), b)
    } else {
        (None, BarrierPlan::default())
    };
    let quad = m.values.iter().any(|v| v.op.uses_quad_derivatives(m.stage));
    let plan = RoutePlan {
        model: WaveModel::Native(m.guest),
        pin: None,
        remap: Remap::Identity,
        physical: m.workgroup_size,
        convergence: convergence(m, target, quad && m.stage == HwStage::Ps, false),
        quad_derivatives: quad,
        barriers,
        dead: guards::witnesses(m),
        fp32: Fp32Plan::entry(m, target.profile, target.host_isa_rdna2_aco, options.float),
        pairs: None,
        exchange: None,
        native_lds: NativeLds::default(),
        refused_first: None,
        choice: None,
        zero_init_workgroup_memory: target.zero_init_workgroup_memory,
        pinned: dependence::PinnedReads::default(),
        threads: ThreadForm::Untried,
    };
    let mut selected = Selection { plan, uniformity, dependence: None };
    let plan = &mut selected.plan;
    if m.guest == target.default_width {
        let pinned = pin(m, target, m.guest);
        if pinned.is_some() || NativeLds::needed(m) {
            let dep = Dependence::analyze(m, Mode::Agnostic);
            order_native_lds(plan, m, target, &dep)?;
            // A fence orders a guest wave only inside one full subgroup, which the pin buys.
            let fenced = !plan.native_lds.fences.is_empty();
            plan.pin = pinned.filter(|_| fenced || !dep.independent());
        }
        return Ok(selected);
    }
    if pinnable(m, target, m.guest) {
        plan.pin = pin(m, target, m.guest);
        if NativeLds::needed(m) {
            order_native_lds(plan, m, target, &Dependence::analyze(m, Mode::Agnostic))?;
        }
        return Ok(selected);
    }
    if m.guest != Width::W64 {
        let dep = Dependence::analyze(m, Mode::Agnostic);
        if !dep.independent() {
            return Err(refuse(Phase::Wave, "no wave route for this guest width"));
        }
        plan.model = WaveModel::WidthIndependent;
        selected.dependence = Some(dep);
        return Ok(selected);
    }
    // Halves admit everything width independence does and keep guest lane positions for masks.
    plan.pin = pin(m, target, Width::W32);
    let halves = Dependence::analyze(m, Mode::Halves);
    if halves.independent() {
        plan.model = WaveModel::IndependentHalves;
        plan.remap = Remap::IndependentHalves;
        selected.dependence = Some(halves);
        return Ok(selected);
    }
    if m.stage == HwStage::Ps {
        // A wave launching only quads of lanes 0..31 is a legal guest launch; certify pins reads of lanes 32..63, the emitter refuses other lanes the host may lack.
        plan.model = WaveModel::LowHalfLaunched;
        return Ok(selected);
    }
    if !dependence::compute(m.stage) {
        return Err(refuse(
            Phase::Wave,
            "graphics Wave64 needs helper-exact independent halves",
        ));
    }
    // `pair_lanes` asks for lane pairs before a split exchange, and otherwise `RouteChoice` picks; each is the other's fallback, and refusing both names the exchange's obstacle.
    let mut choice = None;
    let mut exchange = || {
        let u = selected.uniformity.get_or_insert_with(|| barriers::Uniformity::analyze(m));
        ExchangePlan::plan_with(m, target, u, &selected.plan.barriers, Some(&halves), options.float)
    };
    let (exchange, pairs, refused_first) = if options.pair_lanes {
        match PairPlan::plan(m, target, &halves) {
            Ok(p) => (None, Some(p), None),
            Err(e) => {
                let refused = RouteRefusal::note(WaveModel::LanePairs, &e);
                (Some(exchange()?), None, Some(refused))
            }
        }
    } else {
        match exchange() {
            Ok(x) => {
                let picked = choice.insert(RouteChoice::of(m, &x, options.float)?);
                let planned = if picked.prefers_pairs() { PairPlan::plan(m, target, &halves).map(Some) } else { Ok(None) };
                tracing::debug!(reason = ?picked.reason, added = ?picked.added, "wide wave route chosen");
                match planned {
                    Ok(Some(p)) => (None, Some(p), None),
                    Ok(None) => (Some(x), None, None),
                    Err(e) => {
                        let refused = RouteRefusal::note(WaveModel::LanePairs, &e);
                        refused.warn_fallback(WaveModel::LanePairs, WaveModel::SplitExchange, m);
                        picked.reason = RouteReason::PairsRefused;
                        (Some(x), None, Some(refused))
                    }
                }
            }
            Err(e) => {
                let refused = RouteRefusal::note(WaveModel::SplitExchange, &e);
                let pairs = PairPlan::plan(m, target, &halves).map_err(|other| {
                    RouteRefusal::note(WaveModel::LanePairs, &other);
                    e
                })?;
                refused.warn_fallback(WaveModel::SplitExchange, WaveModel::LanePairs, m);
                (None, Some(pairs), Some(refused))
            }
        }
    };
    let plan = &mut selected.plan;
    plan.refused_first = refused_first;
    plan.choice = choice;
    if let Some(exchange) = exchange {
        plan.model = WaveModel::SplitExchange;
        plan.remap = Remap::SplitScratch {
            bytes: exchange.bytes,
        };
        plan.physical = Some(exchange.physical);
        // Ordered LDS stores lower to subgroup waterfalls whose elected store must reconverge (planned only on maximal hosts).
        plan.convergence = if exchange.ordered_lds.is_empty() { convergence(m, target, false, false) } else { Convergence::Maximal };
        plan.exchange = Some(exchange);
    } else if let Some(pairs) = pairs {
        plan.model = WaveModel::LanePairs;
        plan.remap = Remap::PairBy32;
        plan.physical = Some(pairs.physical);
        plan.convergence = Convergence::Maximal;
        plan.native_lds = NativeLds::plan_pairs(m, &plan.barriers, &halves, &pairs);
        plan.pairs = Some(pairs);
    }
    selected.dependence = Some(halves);
    Ok(selected)
}

/// One reachable FP32 site; `None` flags cannot change its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp32Site {
    pub value: ValueId,
    pub flush_input: Option<bool>,
    pub flush_output: Option<bool>,
    pub rounding: Rounding,
}

impl Fp32Site {
    fn round_exact(self) -> bool {
        self.flush_output.is_none() || self.rounding == Rounding::NearestEven
    }
    fn flushes(self) -> bool {
        self.flush_input != Some(false) && self.flush_output != Some(false)
    }
    fn preserves(self) -> bool {
        self.flush_input != Some(true) && self.flush_output != Some(true)
    }
}

/// The sealed entry-wide FP32 denorm mode and the sites G must lower exactly in software (F267).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fp32Plan {
    pub mode: EntryFp32Mode,
    pub sites: Vec<Fp32Site>,
    /// Sites the entry mode does not already make exact: explicit `Ftz32In`/`Ftz32Out` or software denorms and rounding.
    pub software: Vec<ValueId>,
}

fn f32(ty: Ty) -> bool {
    ty.scalar() == Some(Scalar::F32)
}

impl Fp32Plan {
    pub fn sites(m: &Module, _profile: SpirvProfile) -> Vec<Fp32Site> {
        let dom = Dominance::forward(m);
        let mut out = Vec::new();
        for (b, block) in m.blocks.iter().enumerate() {
            if !dom.reachable(b) {
                continue;
            }
            for &id in &block.instructions {
                let v = &m.values[id.index()];
                let (args, mode, exact_out, fma_mix_f32_in) = match &v.op {
                    Op::Fp(fop, args, mode) => (
                        args,
                        mode,
                        false,
                        matches!(fop, FpOp::FmaMix(sel) if sel.src.contains(&MixSrc::F32)),
                    ),
                    Op::Cvt(op, args, mode) => (
                        args,
                        mode,
                        matches!(
                            op,
                            CvtOp::FromInt { .. } | CvtOp::FromByte(_) | CvtOp::FromNibbleOffset | CvtOp::FromHalfBits | CvtOp::FromNorm { .. }
                        ),
                        false,
                    ),
                    _ => continue,
                };
                let input = fma_mix_f32_in
                    || args
                        .as_slice()
                        .iter()
                        .any(|a| m.values.get(a.index()).is_some_and(|x| f32(x.ty)));
                let output = f32(v.ty) && !exact_out;
                if !(input || output) {
                    continue;
                }
                out.push(Fp32Site {
                    value: id,
                    flush_input: input.then_some(mode.flush_input),
                    flush_output: output.then_some(mode.flush_output),
                    rounding: mode.rounding,
                });
            }
        }
        out
    }

    /// FTZ first on RDNA2 ACO or NvObservation hosts when every site flushes; else Preserve with explicit flushes; else FTZ if every site flushes; else none.
    pub fn entry(m: &Module, profile: SpirvProfile, host_isa_rdna2_aco: bool, float: FloatContract) -> Self {
        let sites = Self::sites(m, profile);
        let all_flush = sites.iter().all(|s| s.flushes()) && profile.ftz32();
        let prefer_ftz = host_isa_rdna2_aco || float == FloatContract::NvObservation;
        let mode = if sites.is_empty() {
            EntryFp32Mode::Unconstrained
        } else if prefer_ftz && all_flush {
            EntryFp32Mode::FlushToZero
        } else if profile.preserve32() {
            EntryFp32Mode::Preserve
        } else if all_flush {
            EntryFp32Mode::FlushToZero
        } else {
            EntryFp32Mode::Unconstrained
        };
        let software = sites
            .iter()
            .filter(|s| {
                !s.round_exact()
                    || match mode {
                        EntryFp32Mode::FlushToZero => !s.flushes(),
                        EntryFp32Mode::Preserve => !s.preserves(),
                        EntryFp32Mode::Unconstrained => true,
                    }
            })
            .map(|s| s.value)
            .collect();
        Self {
            mode,
            sites,
            software,
        }
    }
}

#[cfg(test)]
pub(super) mod build;
#[cfg(test)]
mod tests;

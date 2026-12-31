//! Evidence is re-derived from the owned graph and checked against the request before exposing an immutable plan.
use super::cfg::{EdgeId, StructuredNode, Terminator};
use super::contracts::{
    Encoded, FloatContract, Phase, Refusal, V2Error, V2Options, VerifiedProvenance, WaveLowering, WaveModel,
    refuse,
};
use super::driver::Observer;
use super::host::HostModule;
use super::ir::{DeadArm, DescriptorArm, FxSet, HostOp, Module, Op, ValueId, Width};
use super::schedule::{EmissionTrace, TraceMismatch, WaveSchedule};
use super::wave::barriers::{BarrierPlan, Uniformity, has_barriers};
use super::wave::dependence::{self, Dependence, Mode, PinnedReads};
use super::wave::exchange::ExchangePlan;
use super::opt::Placement;
use super::wave::guards::{self, RouteSession, Witness};
use super::wave::pairs::PairPlan;
use super::wave::{Fp32Plan, NativeLds, RoutePlan, Selection, ThreadForm, lower, threads};
use crate::HwStage;

mod depth;
mod entry_modes;
mod lane_seal;
mod post_seal;
#[cfg(test)]
mod tests;

pub use depth::{DbShaderControl, DepthMode, DepthPlan, DepthUndeclared};
pub use entry_modes::{EntryModes, EntryScanner, execution_model, scan_entry_modes};
pub(in crate::v2) use post_seal::{
    Effects, Reached, Roots, block_execs, live_values, operands_and_guard,
};
#[cfg(test)]
pub(in crate::v2) use post_seal::{
    rekey_barriers, rekey_route, resize_exchange, seal_exchange,
};
pub(in crate::v2) use post_seal::rekey_route_blocks;
pub(super) use post_seal::quad_mode_supported;
use post_seal::{Post, live};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Remap {
    Identity,
    IndependentHalves,
    PairBy32,
    SplitScratch { bytes: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Convergence {
    Independent,
    Maximal,
    SubgroupUniform,
}

/// Barriers in schedule order; each one's visit proof lives in the sealed `RoutePlan`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BarrierTrace(pub Vec<ValueId>);

/// The entry-wide 32-bit float denorm mode, sealed in the route and checked against emitted modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum EntryFp32Mode {
    #[default]
    Unconstrained,
    FlushToZero,
    Preserve,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeadEdge {
    pub model: WaveModel,
    pub edge: EdgeId,
}

#[derive(Debug)]
pub struct RouteRequest {
    pub model: WaveModel,
    pub pin: Option<Width>,
    pub remap: Remap,
    pub physical: Option<[u32; 3]>,
    pub barriers: BarrierTrace,
    pub convergence: Convergence,
    pub quad_derivatives: bool,
    pub dead: Vec<DeadEdge>,
    pub fp32_mode: EntryFp32Mode,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Execution {
    pub stage: HwStage,
    pub guest: Width,
    pub effective: Width,
    pub pinned: Option<Width>,
    pub model: WaveModel,
    pub logical: Option<[u32; 3]>,
    pub physical: Option<[u32; 3]>,
    pub remap: Remap,
    pub barriers: BarrierTrace,
    pub convergence: Convergence,
    pub maximal: bool,
    pub quad_derivatives: bool,
    pub fp32_mode: EntryFp32Mode,
    pub depth: DepthPlan,
}

impl Execution {
    /// A subgroup collective may sit anywhere: the entry reconverges maximally or its control is subgroup-uniform.
    pub fn collectives_converge(&self) -> bool {
        self.maximal || self.convergence == Convergence::SubgroupUniform
    }
}

pub struct CertifiedRoute {
    guest: Option<Module>,
    #[cfg(test)]
    guest_execution: Option<Execution>,
    #[cfg(test)]
    guest_route: Option<RoutePlan>,
    host: HostModule,
    schedule: WaveSchedule,
    options: V2Options,
    execution: Execution,
    route: RoutePlan,
}

pub struct WavePlan(CertifiedRoute);

fn require(ok: bool, reason: &'static str) -> Result<(), V2Error> {
    if !ok {
        return Err(refuse(Phase::Wave, reason));
    }
    Ok(())
}

/// The barrier plan `model` runs: a thread module never lets one invocation load for its group.
fn plan_barriers(m: &Module, model: WaveModel) -> Result<(Option<Uniformity>, BarrierPlan), V2Error> {
    if !has_barriers(m) {
        return Ok((None, BarrierPlan::default()));
    }
    let (uniformity, plan) = if model == WaveModel::Threads { BarrierPlan::plan_alone(m)? } else { BarrierPlan::plan(m)? };
    Ok((Some(uniformity), plan))
}

fn reject_host_ops(m: &Module) -> Result<(), V2Error> {
    require(!m.has_host_ops(), "host op in guest module")
}

/// Each of `edges`' witnesses, proven from scratch over `m`.
fn prove_again(m: &Module, edges: &[EdgeId]) -> Vec<Vec<Witness>> {
    let place = Placement::of(m);
    guards::witnesses_on(&RouteSession::new(m, &place), edges)
}

/// Discharge each requested dead arm with a witness `prove` gives for its edge, once per arm; anything else stays a refusal.
fn project_descriptors(m: &mut Module, req: &RouteRequest, prove: impl FnOnce(&Module, &[EdgeId]) -> Vec<Vec<Witness>>) -> Result<Vec<Witness>, V2Error> {
    let mut proven = Vec::new();
    if !req.dead.is_empty() {
        require(req.dead.iter().all(|d| d.model == req.model), "edge not proven dead for route")?;
        let edges: Vec<EdgeId> = req.dead.iter().map(|d| d.edge).collect();
        for found in prove(m, &edges) {
            require(!found.is_empty(), "edge not proven dead for route")?;
            proven.extend(found);
        }
    }
    let mut untaken = FxSet::default();
    let mut unread = FxSet::default();
    for w in &proven {
        match *w {
            Witness::Constant { edge, .. } | Witness::EmptyAny { edge, .. } => {
                untaken.insert(edge);
            }
            Witness::DeadAccess { phi, edge } => {
                unread.insert((phi, edge));
            }
        }
    }
    for (i, value) in m.values.iter_mut().enumerate() {
        let phi = ValueId(i as u32);
        if let Op::DescriptorPhi(arms) = &mut value.op {
            for (edge, arm) in arms {
                match arm {
                    DescriptorArm::Pending(_)
                        if untaken.contains(edge) || unread.contains(&(phi, *edge)) =>
                    {
                        *arm = DescriptorArm::Dead(DeadArm { route: req.model })
                    }
                    DescriptorArm::Pending(reason) => {
                        return Err(V2Error::Refused(Refusal {
                            phase: Phase::Bind,
                            pass: None,
                            offset: Some(value.offset),
                            obligation: reason,
                        }));
                    }
                    DescriptorArm::Dead(_) => return Err(refuse(Phase::Bind, "stale dead edge")),
                    DescriptorArm::Bound(_) => {}
                }
            }
        }
    }
    proven.dedup();
    Ok(proven)
}

impl CertifiedRoute {
    pub fn certify(m: Module, options: V2Options, req: RouteRequest) -> Result<Self, V2Error> {
        Self::certify_with(m, options, req, None, false, 0, &mut ())
    }

    #[cfg_attr(not(test), allow(dead_code, reason = "called via Wave::lower in tests"))]
    pub(in crate::v2) fn certify_selected(m: Module, options: V2Options) -> Result<Self, V2Error> {
        Self::certify_selected_observed(m, options, 0, &mut ())
    }

    pub(in crate::v2) fn certify_selected_observed<O: Observer>(
        m: Module,
        options: V2Options,
        shader_hash: u64,
        obs: &mut O,
    ) -> Result<Self, V2Error> {
        Self::certify_routed(m, options, shader_hash, obs, super::wave::analyze_route)
    }

    /// Certifies `m` under the route `select` plans for it.
    fn certify_routed(
        mut m: Module,
        options: V2Options,
        shader_hash: u64,
        obs: &mut impl Observer,
        select: impl FnOnce(&Module, &V2Options) -> Result<Selection, V2Error>,
    ) -> Result<Self, V2Error> {
        if cfg!(any(test, debug_assertions)) {
            m.verify()?;
        }
        reject_host_ops(&m)?;
        let has_non_bound_desc = m.values.iter().any(|v| {
            matches!(&v.op, Op::DescriptorPhi(arms) if arms.iter().any(|(_, a)| !matches!(a, DescriptorArm::Bound(_))))
        });
        let pre_normalized = if !has_non_bound_desc {
            m.normalize_edges_verified()?;
            true
        } else {
            false
        };
        let selected = select(&m, &options)?;
        Self::certify_with(m, options, selected.plan.request(), Some(selected), pre_normalized, shader_hash, obs)
    }

    fn certify_with(
        mut m: Module,
        options: V2Options,
        req: RouteRequest,
        selected: Option<Selection>,
        pre_normalized: bool,
        shader_hash: u64,
        obs: &mut impl Observer,
    ) -> Result<Self, V2Error> {
        if !pre_normalized && (selected.is_none() || cfg!(any(test, debug_assertions))) {
            m.verify()?;
        }
        if selected.is_none() {
            reject_host_ops(&m)?;
        }
        m.refuse_survivors()?;
        let target = options.target;
        let profile = target.profile;
        let effective = req.pin.unwrap_or(target.default_width);
        if let Some(pin) = req.pin {
            let stages = match pin {
                Width::W32 => target.pin32_stages,
                Width::W64 => target.pin64_stages,
            };
            require(
                stages & (1 << (m.stage as u32)) != 0,
                "stage cannot pin subgroup width",
            )?;
        }
        let compute = matches!(m.stage, HwStage::Cs | HwStage::Ms);
        require(
            compute == m.workgroup_size.is_some(),
            "logical launch shape",
        )?;
        if let Some(dims) = m.workgroup_size {
            dims.into_iter()
                .try_fold(1u32, u32::checked_mul)
                .filter(|&n| n > 0)
                .ok_or_else(|| refuse(Phase::Wave, "invalid launch"))?;
        }
        let dead = if pre_normalized && req.dead.is_empty() {
            Vec::new()
        } else {
            project_descriptors(&mut m, &req, |m, edges| match &selected {
                Some(s) => guards::witnesses_among(&s.plan.dead, edges),
                None => prove_again(m, edges),
            })?
        };
        let blocks = m.blocks.len();
        if !pre_normalized {
            m.normalize_edges_verified()?;
        }
        let (refused_first, choice) =
            selected.as_ref().filter(|s| s.plan.model == req.model).map_or((None, None), |s| (s.plan.refused_first, s.plan.choice));
        // A projected descriptor or newly inserted bridge invalidates the original analysis.
        let (mut uniformity, barriers, mut dependency, entry, selected_exchange, selected_pairs, selected_lds) =
            match selected.filter(|_| dead.is_empty() && blocks == m.blocks.len()) {
                Some(s) => {
                    // The selection's lowering plans describe this module only under the route it selected.
                    let same_model = s.plan.model == req.model;
                    let exchange = s.plan.exchange.filter(|_| same_model);
                    let pairs = s.plan.pairs.filter(|_| same_model);
                    let lds = Some(s.plan.native_lds).filter(|_| same_model);
                    (s.uniformity, s.plan.barriers, s.dependence, Some(s.plan.fp32), exchange, pairs, lds)
                }
                None => {
                    let (u, barriers) = plan_barriers(&m, req.model)?;
                    (u, barriers, None, None, None, None, None)
                }
            };
        let dependence = |dependency: &mut Option<Dependence>, mode| {
            dependency.take().filter(|d| d.mode == mode).unwrap_or_else(|| Dependence::analyze(&m, mode))
        };
        require(barriers.trace() == req.barriers, "barrier order or participation")?;
        let halves = m.guest == Width::W64 && effective == Width::W32;
        let mut pinned = PinnedReads::default();
        let mut native_lds = NativeLds::default();
        let (pairs, exchange) = match (req.model, req.remap) {
            (WaveModel::Native(width), Remap::Identity) => {
                require(m.guest == width && effective == width, "uncertified lane remapping")?;
                if dependence::compute(m.stage) {
                    pinned.constants = dependence::unlaunched_reads(&m)?;
                }
                native_lds = match selected_lds {
                    Some(lds) => lds,
                    None if NativeLds::needed(&m) => {
                        NativeLds::plan(&m, &barriers, &dependence(&mut dependency, Mode::Agnostic))
                    }
                    None => NativeLds::default(),
                };
                // R1: a workgroup-uniform source reads the same in every lane, launched or not.
                if dependence::host_may_lack(&m, req.model) {
                    pinned.settled = uniformity.get_or_insert_with(|| Uniformity::analyze(&m)).value.clone();
                }
                (None, None)
            }
            (WaveModel::WidthIndependent, Remap::Identity) => {
                require(
                    req.pin.is_none() && dependence(&mut dependency, Mode::Agnostic).independent(),
                    "uncertified lane remapping",
                )?;
                (None, None)
            }
            (WaveModel::IndependentHalves, Remap::IndependentHalves) => {
                require(halves, "uncertified lane remapping")?;
                let dep = dependence(&mut dependency, Mode::Halves);
                require(dep.independent(), "uncertified lane remapping")?;
                if dependence::compute(m.stage) {
                    if !dependence::later_waves_launch(&m) {
                        pinned.constants = dependence::unlaunched_reads(&m)?;
                    }
                } else {
                    pinned = dep.pinned_reads(&m);
                }
                (None, None)
            }
            (WaveModel::LowHalfLaunched, Remap::Identity) => {
                require(halves && m.stage == HwStage::Ps, "uncertified lane remapping")?;
                pinned.constants = dependence::unlaunched_reads(&m)?;
                pinned.settled = uniformity.get_or_insert_with(|| Uniformity::analyze(&m)).value.clone();
                (None, None)
            }
            (WaveModel::LanePairs, Remap::PairBy32) => {
                require(halves, "uncertified lane remapping")?;
                let plan;
                (plan, native_lds) = match selected_pairs.zip(selected_lds) {
                    Some(selected) => selected,
                    None => {
                        let dep = dependence(&mut dependency, Mode::Halves);
                        let plan = PairPlan::plan(&m, &target, &dep)?;
                        let lds = NativeLds::plan_pairs(&m, &barriers, &dep, &plan);
                        (plan, lds)
                    }
                };
                (Some(plan), None)
            }
            (WaveModel::SplitExchange, Remap::SplitScratch { bytes }) => {
                require(halves && req.pin == Some(Width::W32), "uncertified lane remapping")?;
                let plan = match selected_exchange {
                    Some(plan) => plan,
                    None => {
                        let u = uniformity.get_or_insert_with(|| Uniformity::analyze(&m));
                        ExchangePlan::plan_with(&m, &target, u, &barriers, dependency.as_ref(), options.float)?
                    }
                };
                require(plan.bytes == bytes, "exchange scratch mismatch")?;
                require(plan.ordered_lds.is_empty() || req.convergence == Convergence::Maximal, "maximal proof required")?;
                (None, Some(plan))
            }
            (WaveModel::Threads, Remap::Identity) => {
                let alone = req.convergence == Convergence::Independent && !req.quad_derivatives;
                let proven = dependence::compute(m.stage) && options.float == FloatContract::NvObservation;
                require(halves && req.pin == Some(Width::W32) && alone && proven, "uncertified lane remapping")?;
                threads::certify(&m, uniformity.get_or_insert_with(|| Uniformity::analyze(&m)))?;
                (None, None)
            }
            (
                WaveModel::Native(_)
                | WaveModel::WidthIndependent
                | WaveModel::IndependentHalves
                | WaveModel::LowHalfLaunched
                | WaveModel::LanePairs
                | WaveModel::SplitExchange
                | WaveModel::Threads,
                _,
            ) => return Err(refuse(Phase::Wave, "uncertified lane remapping")),
        };
        let physical = pairs
            .as_ref()
            .map(|p| p.physical)
            .or_else(|| exchange.as_ref().map(|x| x.physical))
            .or(m.workgroup_size);
        require(physical == req.physical, "physical launch mismatch")?;
        // A thread module's ballots only gate its own operations; `threads::certify` refused every other use.
        let unexchanged = if req.model != WaveModel::Threads && m.values.iter().any(|v| v.op.traits().collective) {
            let live = live(&m);
            let exchanged: FxSet<ValueId> = exchange
                .iter()
                .flat_map(|x| x.sites.iter().filter(|s| s.exchange.uses_barrier()).map(|s| s.value))
                .collect();
            m.values.iter().enumerate().any(|(i, v)| {
                live[i] && v.op.traits().collective && !exchanged.contains(&ValueId(i as u32))
            })
        } else {
            false
        };
        let quad = req.quad_derivatives;
        let derivative = m.values.iter().any(|v| v.op.uses_quad_derivatives(m.stage));
        require(derivative == quad, "quad proof mismatch")?;
        require(!quad || quad_mode_supported(&m, &target, req.model, physical),"unsupported quad mode")?;
        let lane_pairs = req.model == WaveModel::LanePairs;
        let maximal = req.convergence == Convergence::Maximal;
        require(
            !(lane_pairs || (quad && m.stage == HwStage::Ps)) || maximal,
            "maximal proof required",
        )?;
        require(
            !maximal || profile.maximal_reconvergence(),
            "unsupported reconvergence",
        )?;
        let uniform = req.convergence == Convergence::SubgroupUniform;
        require(
            !uniform || target.subgroup_uniform_cf,
            "unsupported subgroup uniform control flow",
        )?;
        require(
            !unexchanged || maximal || uniform,
            "collective convergence proof missing",
        )?;
        require(
            native_lds.fences.is_empty() || maximal || uniform,
            "in-wave LDS order convergence proof missing",
        )?;
        require(
            match req.fp32_mode {
                EntryFp32Mode::Unconstrained => true,
                EntryFp32Mode::FlushToZero => profile.ftz32(),
                EntryFp32Mode::Preserve => profile.preserve32(),
            },
            "unsupported fp32 denorm mode",
        )?;
        let mut fp32 = entry.unwrap_or_else(|| Fp32Plan::entry(&m, profile, target.host_isa_rdna2_aco, options.float));
        require(
            fp32.sites.is_empty() || fp32.mode == req.fp32_mode,
            "fp32 mode disagrees with the entry's sites",
        )?;
        fp32.mode = req.fp32_mode;
        let mut execution = Execution {
            stage: m.stage,
            guest: m.guest,
            effective,
            pinned: req.pin,
            model: req.model,
            logical: m.workgroup_size,
            physical,
            remap: req.remap,
            barriers: req.barriers,
            convergence: req.convergence,
            maximal: profile.maximal_reconvergence(),
            quad_derivatives: quad,
            fp32_mode: req.fp32_mode,
            depth: DepthPlan::of(m.stage, m.interface.db_shader_control, options.quad_mask),
        };
        let mut route = RoutePlan {
            model: req.model,
            pin: req.pin,
            remap: req.remap,
            physical,
            convergence: req.convergence,
            quad_derivatives: quad,
            barriers,
            dead,
            fp32,
            pairs,
            exchange,
            native_lds,
            refused_first,
            choice,
            zero_init_workgroup_memory: target.zero_init_workgroup_memory,
            pinned,
            threads: if req.model == WaveModel::Threads { ThreadForm::Taken } else { ThreadForm::Untried },
        };
        #[cfg(test)]
        let (guest, guest_execution, guest_route) =
            (Some(lower::clone_module(&m)), Some(execution.clone()), Some(route.clone()));
        #[cfg(not(test))]
        let guest = None;
        static EMPTY_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };
        let needs_post_uniformity = !options.disable_opt
            && (execution.model == WaveModel::Threads
                || (execution.model == WaveModel::SplitExchange && route.exchange.is_some())
                || (execution.model == WaveModel::LanePairs && route.pairs.is_some()));
        if needs_post_uniformity && uniformity.is_none() {
            uniformity = Some(Uniformity::analyze(&m));
        }
        let guest_values = m.values.len();
        let (mut host, lower_block_remap) = lower::lower_with_remap(m, &execution, &route)?;
        rekey_route_blocks(&mut route, &lower_block_remap)?;
        route.native_lds.record_placed(&host.module)?;
        let post = Post {
            stage_shared_bytes: target.compute.stage_shared_bytes(execution.stage),
            uniformity: uniformity.as_ref().unwrap_or(&EMPTY_UNIFORMITY),
            guest_values,
            optimize: !options.disable_opt,
            options: &options,
        };
        let schedule = post.seal_observed(&mut host, &mut execution, &mut route, shader_hash, obs)?;
        Ok(Self {
            guest,
            #[cfg(test)]
            guest_execution,
            #[cfg(test)]
            guest_route,
            host,
            schedule,
            options,
            execution,
            route,
        })
    }
}

impl WavePlan {
    pub fn lower(
        pass: &impl WaveLowering,
        module: Module,
        options: V2Options,
    ) -> Result<Self, V2Error> {
        module.verify()?;
        let route = pass.lower(module, options)?;
        require(route.options == options, "changed target policy")?;
        Ok(Self::seal(route))
    }
    pub(in crate::v2) fn lower_observed<O: Observer>(
        module: Module,
        options: V2Options,
        shader_hash: u64,
        obs: &mut O,
    ) -> Result<Self, V2Error> {
        module.verify()?;
        let route = CertifiedRoute::certify_selected_observed(module, options, shader_hash, obs)?;
        require(route.options == options, "changed target policy")?;
        Ok(Self::seal(route))
    }
    /// `lower_observed` of a module `threads::propose` made: only the thread route may take it.
    pub(in crate::v2) fn lower_threads_observed<O: Observer>(
        module: Module,
        options: V2Options,
        shader_hash: u64,
        obs: &mut O,
    ) -> Result<Self, V2Error> {
        module.verify()?;
        let route = CertifiedRoute::certify_routed(module, options, shader_hash, obs, threads::select)?;
        require(route.options == options, "changed target policy")?;
        Ok(Self::seal(route))
    }
    /// Records why this plan is not the thread route's.
    pub(in crate::v2) fn note_threads(&mut self, form: ThreadForm) {
        self.0.route.threads = form;
    }
    pub fn seal(certified: CertifiedRoute) -> Self {
        Self(certified)
    }
    pub(in crate::v2) fn verified_provenance_for(&self, payload: &Encoded) -> VerifiedProvenance {
        let m = &self.0.host.module;
        let has_loop_back_edges = m
            .blocks
            .iter()
            .any(|b| matches!(b.terminator, Terminator::Continue(_)))
            || has_loop_node(&m.regions);
        let has_loop_report = self.0.options.check_picks
            || (!payload.loop_caps.is_empty() && self.0.options.loops.report_slot.is_some())
            || m.values
                .iter()
                .any(|v| matches!(v.op, Op::Host(HostOp::LoopReport { .. })));
        let accesses = self
            .0
            .host
            .mem_meta
            .sealed
            .then(|| self.0.host.lowering_meta.access_provenance.clone());
        let loop_cap_guards = self
            .0
            .host
            .lowering_meta
            .loop_caps_lowered
            .then(|| self.0.host.lowering_meta.loop_cap_guards.clone());
        VerifiedProvenance {
            compiler_verified: accesses.is_some() && loop_cap_guards.is_some(),
            accesses,
            loop_caps: payload.loop_caps.clone(),
            loop_cap_guards,
            has_loop_back_edges,
            has_loop_report,
        }
    }
    pub fn schedule(&self) -> &WaveSchedule {
        &self.0.schedule
    }
    pub fn module(&self) -> &Module {
        &self.0.host.module
    }
    pub fn guest(&self) -> &Module {
        self.0.guest.as_ref().unwrap_or(&self.0.host.module)
    }
    #[cfg(test)]
    pub(in crate::v2) fn guest_execution(&self) -> &Execution {
        self.0.guest_execution.as_ref().unwrap_or(&self.0.execution)
    }
    #[cfg(test)]
    pub(in crate::v2) fn guest_route(&self) -> &RoutePlan {
        self.0.guest_route.as_ref().unwrap_or(&self.0.route)
    }
    pub(in crate::v2) fn host(&self) -> &HostModule {
        &self.0.host
    }
    #[cfg(test)]
    pub(in crate::v2) fn into_unlowered_for_test(mut self) -> Self {
        if let Some(guest) = self.0.guest.take() {
            if let Some(execution) = self.0.guest_execution.take() {
                self.0.execution = execution;
            }
            if let Some(route) = self.0.guest_route.take() {
                self.0.route = route;
            }
            self.0.host.reset_unlowered_for_test(guest);
            self.0.schedule = WaveSchedule::lower_host(
                &self.0.host,
                &self.0.route.barriers,
                self.0.route.pairs.as_ref(),
            )
            .exchanged(&self.0.host.module, self.0.route.exchange.as_ref());
        }
        self
    }
    /// F541 negative tests: this plan carrying `schedule` instead of the one derived from its final host module.
    #[cfg(test)]
    pub(in crate::v2) fn with_schedule_for_test(mut self, schedule: WaveSchedule) -> Self {
        self.0.schedule = schedule;
        self
    }
    /// This plan with the card offset `k_high` and the push plan `plan`, as `post::push_plan` would seal it.
    #[cfg(test)]
    pub(in crate::v2) fn under_records_for_test(mut self, k_high: u32, plan: vesuvite_gpu_abi::push_plan::StagePlan) -> Self {
        self.0.options.k_high = k_high;
        self.0.host.mem_meta.push_plan = Some(plan);
        self
    }
    /// Edits the sealed host module, then re-verifies it and re-derives the schedule from it, as sealing does.
    #[cfg(test)]
    pub(in crate::v2) fn rewrite_host_for_test(mut self, edit: impl FnOnce(&mut HostModule)) -> Result<Self, V2Error> {
        edit(&mut self.0.host);
        self.0.host.verify()?;
        self.0.route.native_lds.verify_placed(&self.0.host.module)?;
        self.0.schedule = WaveSchedule::lower_host(&self.0.host, &self.0.route.barriers, self.0.route.pairs.as_ref());
        Ok(self)
    }
    /// Edits the sealed host as `opt::post` would, then reseals its exchange through the production `seal_exchange`.
    #[cfg(test)]
    pub(in crate::v2) fn reseal_host_for_test(mut self, edit: impl FnOnce(&mut HostModule)) -> Result<Self, V2Error> {
        edit(&mut self.0.host);
        self.0.host.verify()?;
        self.0.route.native_lds.verify_placed(&self.0.host.module)?;
        let shared = self.0.options.target.compute.stage_shared_bytes(self.0.execution.stage);
        seal_exchange(&mut self.0.host, &mut self.0.execution, &mut self.0.route, shared)?;
        self.0.host.verify()?;
        self.0.schedule = WaveSchedule::lower_host(&self.0.host, &self.0.route.barriers, self.0.route.pairs.as_ref());
        Ok(self)
    }
    pub fn options(&self) -> V2Options {
        self.0.options
    }
    pub fn execution(&self) -> &Execution {
        &self.0.execution
    }
    /// F's evidence and lowering plans, re-derived on the sealed graph: barrier visits, witnesses, FP32, pairs, exchange.
    pub fn route(&self) -> &RoutePlan {
        &self.0.route
    }
    pub fn model(&self) -> WaveModel {
        self.execution().model
    }

    pub(super) fn check_emission(&self, out: &Encoded) -> Result<(), V2Error> {
        let e = self.execution();
        let bad = || {
            refuse(
                Phase::Validate,
                "emitted execution disagrees with certified route",
            )
        };
        let pin = e.pinned.map(|w| match w {
            Width::W32 => 32,
            Width::W64 => 64,
        });
        if out.stage != e.stage
            || out.wave != e.model
            || out.reflection.required_subgroup_size != pin
            || out.reflection.workgroup_size != e.physical
            || out.words.first() != Some(&0x07230203)
        {
            return Err(bad());
        }
        let mut words = out.words.get(5..).ok_or_else(bad)?;
        let mut trace = EmissionTrace::new(self, &out.paired_effects, &out.layout, out.words[3])
            .ok_or_else(|| refuse(Phase::Validate, "emitted layout does not describe the certified schedule"))?;
        if !super::ENTRY_POINTS.contains(&out.entry_point) {
            return Err(bad());
        }
        let mut scanner = EntryScanner::default();
        while let Some(&word) = words.first() {
            let n = (word >> 16) as usize;
            if n == 0 || n > words.len() {
                return Err(bad());
            }
            let (inst, rest) = words.split_at(n);
            words = rest;
            if e.model == WaveModel::Threads && threads::subgroup_instruction(inst) {
                return Err(refuse(Phase::Validate, "subgroup instruction emitted for a thread module"));
            }
            if let Err(mismatch) = trace.observe(inst, scanner.entry()) {
                return Err(trace_refusal(mismatch));
            }
            scanner.observe(inst).map_err(|_| bad())?;
        }
        let modes = scanner.finish().map_err(|_| bad())?;
        if modes.fp32 != e.fp32_mode || modes.fp32 != self.route().fp32.mode {
            return Err(bad());
        }
        if !trace.complete() {
            return Err(refuse(Phase::Validate, "emitted entry ends before the certified effect trace"));
        }
        if Some(modes.model) != execution_model(e.stage)
            || modes.name != out.entry_point.as_bytes()
            || modes.local != e.physical
            || modes.maximal != e.maximal
            || modes.quad != (e.quad_derivatives && e.stage == HwStage::Ps)
            || modes.linear != (e.quad_derivatives && e.stage == HwStage::Cs)
            || modes.depth != e.depth.mode()
            || modes.uniform != (e.convergence == Convergence::SubgroupUniform)
            || modes.denorm64_preserve != (self.options().target.float_controls_32_only && modes.half_modes)
        {
            return Err(bad());
        }
        Ok(())
    }
}

fn has_loop_node(nodes: &[StructuredNode]) -> bool {
    nodes.iter().any(|n| match n {
        StructuredNode::Loop { .. } => true,
        StructuredNode::If { yes, no, .. } => has_loop_node(yes) || has_loop_node(no),
        StructuredNode::Switch { arms, .. } => arms.iter().any(|a| has_loop_node(a)),
        _ => false,
    })
}

/// The trace obligation whichever rule broke (ledgers match on it); diagnostics builds also report the rule and instruction.
fn trace_refusal(mismatch: TraceMismatch) -> V2Error {
    #[cfg(feature = "diagnostics")]
    eprintln!("v2 emission trace: {mismatch}");
    #[cfg(not(feature = "diagnostics"))]
    let _ = mismatch;
    refuse(Phase::Validate, "emitted instructions disagree with the certified effect trace")
}

//! Runs the oracle over whole captures: bind every compute sample, replay the bindable ones through Vulkan, and only then
//! submit their native code, so the iGPU never serves RADV and the raw queue at once. Rewritten code goes last.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use vesuvite_perf_format::v1::{BindingSourceKind, DispatchKind};
use vesuvite_perf_format::{StringTable, ValidatedPipelineInputs};

use super::super::diff::{TargetRun, TypedOutput};
use super::super::executor::TempDirGuard;
use super::super::translate::run_float_contracts;
use super::super::types::{
    AdmittedSample, CaseId, ExclusionReason, FrozenCoveragePlan, REQUIRED_TARGETS, ReplayEnvConfig, ReplayMode, ReplayPlan,
    SampleDisposition, TargetDeviceProfile, TargetId,
};
use super::SkipReason;
use super::bind::{BindingNotes, BoundCase, bind, typed_outputs};
use super::compare::output_views;
use super::drm_bo::discover_gfx1036_node;
use super::exec::{NativeCase, NativeFailure, NativeGpu};
use super::plan_report::{PlanReport, PlannedCase};
use super::pointers::Addresses;
use super::program::{NativeLaunch, native_launch, rewritten_mad_launch};
use super::report::{CaseInputs, NativeOutcome, OracleCase, OracleReport, OracleTotals, SkipRecord, build_case};
use super::rewrite::{RewriteStats, RewrittenLaunch};
use super::tier::{OracleTier, PlannedRewrite, RewrittenCase, Stop, is_candidate};
use crate::{Coverage, LiveInputs, LiveSession, TimedRun};

const ENV_PLAN_ONLY: &str = "VSV_VEPROF_PM4_PLAN_ONLY";
const ENV_REPORT: &str = "VSV_VEPROF_PM4_REPORT";
const DEFAULT_REPORT: &str = "/tmp/veprof-pm4-oracle.json";
/// The plans of this target supply the native inputs; its `v2` code runs on the same GPU.
const PLAN_TARGET: TargetId = TargetId::RadvW64;
/// Vulkan outputs kept in memory before the rest go to files.
const OUTPUTS_IN_MEMORY: u64 = 2 << 30;
const BIND_THREADS: usize = 6;
/// The kernel resets the iGPU after 2 s of one compute job, and RADV's GPU time for the same work is the only estimate.
const MAX_RADV_TIME: Duration = Duration::from_millis(500);

/// What RADV may take on a case before `tier` refuses to submit it. Rewritten code takes two more branches per site.
pub(super) const fn radv_time_limit(tier: OracleTier) -> Duration {
    match tier {
        OracleTier::Untouched => MAX_RADV_TIME,
        OracleTier::RewrittenMad => Duration::from_millis(MAX_RADV_TIME.as_millis() as u64 / 4),
    }
}

/// Every value but these two stops the run, so that no typo submits to the GPU.
pub(super) fn plan_only(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!("{ENV_PLAN_ONLY} must be 0 or 1, got {other:?}")),
    }
}

/// The compute samples `filters` select, admitted or not; a filter is a case-id prefix or `compute`.
pub(super) fn compute_cases<'a>(
    plan: &'a FrozenCoveragePlan,
    filters: &[String],
) -> Result<Vec<Selected<'a>>, String> {
    let admitted: BTreeMap<&CaseId, &AdmittedSample> = plan.admitted.iter().map(|a| (&a.candidate.case_id, a)).collect();
    let all: Vec<_> = plan.dispositions.iter().filter(|(id, _)| crate::stage_signature(id) == "cs").collect();
    let matches = |f: &str, id: &CaseId| f == "compute" || id.0.starts_with(f);
    if let Some(f) = filters.iter().find(|f| !all.iter().any(|(id, _)| matches(f, id))) {
        return Err(format!("filter {f:?} matches no compute sample"));
    }
    all.into_iter()
        .filter(|(id, _)| filters.is_empty() || filters.iter().any(|f| matches(f, id)))
        .map(|(id, d)| match d {
            SampleDisposition::Admitted { .. } => {
                admitted.get(id).map(|&a| (id, Ok(a))).ok_or_else(|| format!("{id} is admitted without a sample"))
            }
            SampleDisposition::Excluded { reason } => Ok((id, Err(*reason))),
        })
        .collect()
}

/// Translation and attestation failures by the case each one names, and those that name no case of the capture.
pub(super) fn attribute_hard_failures<'a>(
    failures: &[String],
    cases: impl Iterator<Item = &'a CaseId> + Clone,
) -> (BTreeMap<CaseId, Vec<String>>, Vec<String>) {
    let names = |failure: &str, id: &str| {
        failure.match_indices(id).any(|(at, _)| !failure[at + id.len()..].starts_with(|c: char| c.is_ascii_digit()))
    };
    let (mut by_case, mut unattributed) = (BTreeMap::<CaseId, Vec<String>>::new(), Vec::new());
    for f in failures {
        match cases.clone().find(|id| names(f, &id.0)) {
            Some(id) => by_case.entry(id.clone()).or_default().push(f.clone()),
            None => unattributed.push(f.clone()),
        }
    }
    (by_case, unattributed)
}

/// The PCI address of a Vulkan device as the kernel writes it.
fn vulkan_pci_bdf(dev: &super::super::vk_device::TargetDevice) -> Result<String, String> {
    let instance = dev.instance();
    let extensions = unsafe { instance.enumerate_device_extension_properties(dev.pd) }.map_err(|e| format!("{}: {e:?}", dev.label()))?;
    if !extensions.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::ext::pci_bus_info::NAME)) {
        return Err(format!("{} does not report its PCI address", dev.label()));
    }
    let mut pci = ash::vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
    let mut props = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut pci);
    unsafe { instance.get_physical_device_properties2(dev.pd, &mut props) };
    Ok(format!("{:04x}:{:02x}:{:02x}.{:x}", pci.pci_domain, pci.pci_bus, pci.pci_device, pci.pci_function))
}

/// Both sides must run on one GPU: a second AMD card would turn hardware differences into translation bugs.
pub(super) fn same_gpu(radv: &str, native: &str) -> Result<(), String> {
    if radv == native { Ok(()) } else { Err(format!("RADV runs on PCI device {radv}, the raw queue on {native}")) }
}

/// The shader hash in the id of a compute case, which excluded samples have no other record of.
fn shader_hash(id: &CaseId) -> u64 {
    let hash = id.0.rsplit_once('#').and_then(|(tuple, _)| tuple.rsplit_once("cs."));
    hash.and_then(|(_, h)| u64::from_str_radix(h, 16).ok()).unwrap_or_else(|| panic!("{id} names no compute shader"))
}

/// The rewritten twin of a program the untouched tier refused with `refusal`, for the candidates of the rewritten tier.
pub(super) fn rewritten_twin(
    refusal: &SkipReason,
    rewrite: impl FnOnce() -> Result<Option<RewrittenLaunch>, SkipReason>,
) -> Option<Result<RewrittenLaunch, SkipReason>> {
    let undecided = || SkipReason::MadRewrite(format!("the rewriter disowns a program refused for {refusal}"));
    is_candidate(&SkipRecord::of(refusal)).then(|| rewrite()?.ok_or_else(undecided))
}

/// The captures, their coverage, and the native program of each shader.
struct Oracle<'i> {
    inputs: &'i LiveInputs,
    cov: &'i Coverage,
    validated: Vec<ValidatedPipelineInputs<'i>>,
    strings: Vec<&'i StringTable>,
    profiles: &'i BTreeMap<TargetId, TargetDeviceProfile>,
    programs: BTreeMap<u64, Result<(NativeLaunch, Addresses), SkipReason>>,
    /// Only the shaders whose refusal in `programs` makes them candidates of the rewritten tier.
    rewritten: BTreeMap<u64, Result<RewrittenLaunch, SkipReason>>,
}

impl<'i> Oracle<'i> {
    fn new(
        inputs: &'i LiveInputs,
        cov: &'i Coverage,
        profiles: &'i BTreeMap<TargetId, TargetDeviceProfile>,
        hashes: BTreeSet<u64>,
    ) -> Self {
        let container = |hash: u64| inputs.shaders.get(hash).ok_or_else(|| SkipReason::NoNativeProgram("not in the catalog".into()));
        let program = |hash: u64| {
            let launch = native_launch(container(hash)?)?;
            let addresses = Addresses::of(&launch).map_err(SkipReason::UnprovenAddress)?;
            Ok((launch, addresses))
        };
        let programs: BTreeMap<_, _> = hashes.into_iter().map(|h| (h, program(h))).collect();
        let twin = |(&h, p): (&u64, &Result<_, SkipReason>)| Some((h, rewritten_twin(p.as_ref().err()?, || rewritten_mad_launch(container(h)?))?));
        let rewritten = programs.iter().filter_map(twin).collect();
        Self { inputs, cov, validated: inputs.validated(), strings: inputs.string_tables(), profiles, programs, rewritten }
    }

    fn program(&self, tier: OracleTier, hash: u64) -> Result<(&NativeLaunch, &Addresses), SkipReason> {
        match tier {
            OracleTier::Untouched => self.programs[&hash].as_ref().map(|(launch, addresses)| (launch, addresses)),
            OracleTier::RewrittenMad => self.rewritten[&hash].as_ref().map(|r| (&r.launch, &r.addresses)),
        }
        .map_err(Clone::clone)
    }

    fn rewrite_stats(&self, id: &CaseId) -> Option<RewriteStats> {
        self.rewritten[&shader_hash(id)].as_ref().ok().map(|r| r.stats.clone())
    }

    fn plan(&self, sample: &AdmittedSample, target: TargetId) -> Result<ReplayPlan, SkipReason> {
        let plan = self.cov.replay_plan(sample, target, &self.validated, &self.strings, self.profiles);
        plan.map_err(|e| SkipReason::ReplayPlan(format!("{target}: {e}")))
    }

    fn bind(&self, tier: OracleTier, sample: &AdmittedSample) -> Result<(ReplayPlan, BoundCase<'_>), SkipReason> {
        let c = &sample.candidate;
        let (launch, addresses) = self.program(tier, shader_hash(&c.case_id))?;
        let plan = self.plan(sample, PLAN_TARGET)?;
        for target in REQUIRED_TARGETS.into_iter().filter(|&t| t != PLAN_TARGET) {
            let other = self.plan(sample, target)?;
            if (&other.buffers, &other.textures, &other.observable_outputs) != (&plan.buffers, &plan.textures, &plan.observable_outputs) {
                return Err(SkipReason::ReplayPlan(format!("{target} replays other inputs or outputs than {PLAN_TARGET}")));
            }
        }
        let captured = &self.inputs.captures[c.capture_index].1.read.capture.pipeline_inputs[c.capture_sample_ordinal];
        let args = captured.bindings.iter().find(|b| b.source == BindingSourceKind::IndirectArgs as i32);
        let args = match args {
            Some(b) => self.validated[c.capture_index]
                .read_blob(&b.blob_sha256)
                .map_err(|e| SkipReason::Dispatch(format!("indirect arguments: {e}")))?,
            None => None,
        };
        let bound = bind(launch, addresses, &plan, captured, args.as_deref())?;
        Ok((plan, bound))
    }
}

/// One compute sample after the binding phase of one tier.
struct Planned<'p> {
    id: &'p CaseId,
    sample: Option<&'p AdmittedSample>,
    groups: Vec<[u32; 3]>,
    binding: Result<BindingNotes, SkipReason>,
}

impl Planned<'_> {
    fn dispatch_kind(&self) -> String {
        self.sample.map_or("Excluded".to_owned(), crate::dispatch_label)
    }

    fn into_case(self) -> PlannedCase {
        PlannedCase {
            case_id: self.id.clone(),
            shader_hash: format!("{:016x}", shader_hash(self.id)),
            dispatch_kind: self.dispatch_kind(),
            groups: self.groups,
            skip: self.binding.as_ref().err().map(SkipRecord::of),
            binding: self.binding.ok(),
        }
    }
}

type Selected<'p> = (&'p CaseId, Result<&'p AdmittedSample, ExclusionReason>);

fn plan_all<'p>(
    oracle: &Oracle<'_>,
    tier: OracleTier,
    cases: &[Selected<'p>],
    untranslated: &BTreeMap<CaseId, Vec<String>>,
) -> Vec<Planned<'p>> {
    let one = |&(id, sample): &Selected<'p>| {
        let bound = match sample {
            Ok(s) => oracle.bind(tier, s).map(|(_, b)| (b.case.parts.iter().map(|p| p.groups).collect(), b.notes)),
            Err(reason) => Err(match untranslated.get(id) {
                Some(why) => SkipReason::TranslationFailed(why.join("; ")),
                None => SkipReason::NotAdmitted(reason.key()),
            }),
        };
        let (groups, binding) = match bound {
            Ok((groups, notes)) => (groups, Ok(notes)),
            Err(e) => (Vec::new(), Err(e)),
        };
        Planned { id, sample: sample.ok(), groups, binding }
    };
    std::thread::scope(|s| {
        let per_thread = cases.len().div_ceil(BIND_THREADS).max(1);
        let threads: Vec<_> = cases.chunks(per_thread).map(|c| s.spawn(move || c.iter().map(one).collect::<Vec<_>>())).collect();
        threads.into_iter().flat_map(|t| t.join().expect("a binding thread")).collect()
    })
}

/// The cases of the rewritten tier: every untouched one that its refused opcode makes a candidate.
fn candidates<'p>(untouched: &[Planned<'p>]) -> Vec<Selected<'p>> {
    let is_one = |p: &&Planned<'_>| p.binding.as_ref().is_err_and(|e| is_candidate(&SkipRecord::of(e)));
    untouched.iter().filter(is_one).map(|p| (p.id, Ok(p.sample.expect("only an admitted sample has its program scanned")))).collect()
}

/// The compute dispatches in the captures themselves, counted without the admission's case ids.
fn captured_dispatches(inputs: &LiveInputs) -> usize {
    let compute = [DispatchKind::Dispatch as i32, DispatchKind::DispatchIndirect as i32];
    inputs.captures.iter().flat_map(|(_, c)| &c.read.capture.pipeline_inputs).filter(|s| compute.contains(&s.dispatch_kind)).count()
}

/// What each RADV target needed on the GPU for all dispatches of a case, `None` where nothing measured it.
pub(super) type GpuTimes = BTreeMap<TargetId, Option<Duration>>;

/// The Vulkan runs of one case until its native run needs them.
pub(super) struct KeptRuns {
    runs: BTreeMap<TargetId, TargetRun>,
    radv: GpuTimes,
    spilled: Vec<PathBuf>,
}

/// Keeps Vulkan outputs in memory up to a budget and in files past it.
pub(super) struct OutputStore {
    dir: TempDirGuard,
    budget: u64,
    in_memory: AtomicU64,
    files: AtomicUsize,
}

impl OutputStore {
    pub fn new(budget: u64) -> Result<Self, String> {
        Ok(Self { dir: TempDirGuard::new("pm4-oracle")?, budget, in_memory: AtomicU64::new(0), files: AtomicUsize::new(0) })
    }

    pub fn keep(&self, mut runs: BTreeMap<TargetId, TargetRun>, radv: GpuTimes) -> Result<KeptRuns, String> {
        let bytes: u64 = outputs(&mut runs).map(|o| o.bytes.len() as u64).sum();
        let mut spilled = Vec::new();
        if self.in_memory.fetch_add(bytes, Ordering::Relaxed) + bytes > self.budget {
            self.in_memory.fetch_sub(bytes, Ordering::Relaxed);
            for o in outputs(&mut runs) {
                let path = self.dir.path().join(self.files.fetch_add(1, Ordering::Relaxed).to_string());
                std::fs::write(&path, &o.bytes).map_err(|e| format!("spill {} to {}: {e}", o.key, path.display()))?;
                o.bytes = Vec::new();
                spilled.push(path);
            }
        }
        Ok(KeptRuns { runs, radv, spilled })
    }

    pub fn load(&self, mut kept: KeptRuns) -> Result<BTreeMap<TargetId, TargetRun>, String> {
        for (o, path) in outputs(&mut kept.runs).zip(&kept.spilled) {
            o.bytes = std::fs::read(path).map_err(|e| format!("read back {}: {e}", path.display()))?;
            std::fs::remove_file(path).map_err(|e| format!("remove {}: {e}", path.display()))?;
        }
        Ok(kept.runs)
    }
}

fn outputs(runs: &mut BTreeMap<TargetId, TargetRun>) -> impl Iterator<Item = &mut TypedOutput> {
    runs.values_mut()
        .filter_map(|r| match r {
            TargetRun::Executed { outputs, .. } => Some(outputs),
            TargetRun::PreExecFailed(_) | TargetRun::ExecFailed(_) => None,
        })
        .flatten()
}

/// Why the native twin of these Vulkan runs could hang the iGPU: only `v2` caps its loops and has a driver to stop it.
/// `limit` bounds the GPU time RADV needed for the same work.
pub(super) fn hang_risk(runs: &BTreeMap<TargetId, TargetRun>, radv: &GpuTimes, limit: Duration) -> Option<NativeOutcome> {
    for (target, run) in runs {
        let why = match run {
            TargetRun::Executed { result, .. } if result.loop_report_zero => continue,
            TargetRun::Executed { .. } => "hit its loop cap",
            TargetRun::PreExecFailed(_) | TargetRun::ExecFailed(_) => "did not run",
        };
        return Some(NativeOutcome::Failed(format!("not run: {target} {why}, so the uncapped native code may hang")));
    }
    let too_slow = |why: String| Some(NativeOutcome::Skipped(SkipReason::TooSlow(why)));
    let slowest = radv.values().copied().collect::<Option<Vec<_>>>().and_then(|times| times.into_iter().max());
    match slowest {
        Some(t) if t <= limit => None,
        Some(_) => too_slow(format!("GPU time {radv:?}, more than the {limit:?} allowed near the 2 s reset")),
        None => too_slow(format!("no GPU time on some RADV target, so nothing bounds the native run: {radv:?}")),
    }
}

/// Submits the native cases of every tier one at a time until the iGPU misbehaves once.
pub(super) struct NativeRunner<R> {
    pub run: R,
    pub stopped: Option<Stop>,
}

impl<R: FnMut(&NativeCase<'_>, &[usize]) -> Result<Vec<Vec<u8>>, NativeFailure>> NativeRunner<R> {
    /// Two runs of `bound`, or why there are none.
    pub fn execute(&mut self, tier: OracleTier, id: &CaseId, plan: &ReplayPlan, bound: &BoundCase<'_>) -> NativeOutcome {
        if let Some(Stop { tier: stopped, after }) = &self.stopped {
            let of = if *stopped == tier { String::new() } else { format!("{} ", stopped.as_str()) };
            return NativeOutcome::Failed(format!("not run: stopped after {of}{after}"));
        }
        let mut run = || (self.run)(&bound.case, &bound.readback);
        match run().and_then(|first| Ok((run()? == first, first))) {
            Ok((stable, first)) => match typed_outputs(plan, first) {
                Ok(outputs) => NativeOutcome::Executed { outputs, stable },
                Err(e) => NativeOutcome::Failed(format!("readback: {e}")),
            },
            Err(e) => {
                if e.ends_the_run() {
                    eprintln!("pm4 oracle: NATIVE SUBMISSION ENDS for every tier: {} {id}: {e}", tier.native_label());
                    self.stopped = Some(Stop { tier, after: format!("{id}: {e}") });
                }
                NativeOutcome::Failed(e.to_string())
            }
        }
    }

    /// Ends every later submission for a fault that surfaces only after the `last` case of `tier` had returned.
    pub fn settle(&mut self, tier: OracleTier, last: &str, late_fault: impl FnOnce() -> Result<(), NativeFailure>) {
        if self.stopped.is_none() && let Err(e) = late_fault() {
            self.stopped = Some(Stop { tier, after: format!("{last}: {e}") });
        }
    }
}

/// The Vulkan runs both tiers draw from and the one queue they submit through.
struct NativePhase<'a, 'i, R> {
    oracle: &'a Oracle<'i>,
    store: &'a OutputStore,
    kept: BTreeMap<CaseId, KeptRuns>,
    native: NativeRunner<R>,
}

impl<R: FnMut(&NativeCase<'_>, &[usize]) -> Result<Vec<Vec<u8>>, NativeFailure>> NativePhase<'_, '_, R> {
    fn judge(&mut self, tier: OracleTier, p: Planned<'_>) -> OracleCase {
        let (hash, kind) = (shader_hash(p.id), p.dispatch_kind());
        let notes = match p.binding {
            Err(e) => return build_case(p.id.clone(), hash, kind, &NativeOutcome::Skipped(e), &CaseInputs::default(), &BTreeMap::new()),
            Ok(notes) => notes,
        };
        let runs = self.kept.remove(p.id).unwrap_or_else(|| panic!("{} has no Vulkan runs", p.id));
        let radv = runs.radv.clone();
        let runs = self.store.load(runs).unwrap_or_else(|e| panic!("{e}"));
        let (plan, bound) = self.oracle.bind(tier, p.sample.expect("a bound sample")).unwrap_or_else(|e| panic!("{} no longer binds: {e}", p.id));
        let outcome = hang_risk(&runs, &radv, radv_time_limit(tier)).unwrap_or_else(|| self.native.execute(tier, p.id, &plan, &bound));
        let initial = bound.initial(&plan).unwrap_or_else(|e| panic!("{}: initial outputs: {e}", p.id));
        let inputs = CaseInputs { initial, views: output_views(&plan), binding: Some(notes) };
        let case = build_case(p.id.clone(), hash, kind, &outcome, &inputs, &runs);
        println!("{} {}: {}", tier.native_label(), p.id, case.verdict.as_str());
        case
    }
}

pub fn run() {
    let wall = Instant::now();
    let plan_only = plan_only(std::env::var(ENV_PLAN_ONLY).ok().as_deref()).unwrap_or_else(|e| panic!("{e}"));
    let report_path = PathBuf::from(std::env::var(ENV_REPORT).ok().filter(|p| !p.trim().is_empty()).unwrap_or(DEFAULT_REPORT.into()));
    let cfg = ReplayEnvConfig::from_process_env(ReplayMode::Diff).unwrap_or_else(|e| panic!("{e}"));
    crate::validate_diff_run_config(&cfg).unwrap_or_else(|e| panic!("{e}"));
    crate::reject_readback_dump(&cfg, "veprof_replay_pm4_oracle");
    crate::assert_strict_translation_state();
    println!("pm4 oracle: plan_only={plan_only} captures={:?} only={:?} report={}", cfg.sweep_paths, cfg.only_filters, report_path.display());
    let inputs = LiveInputs::load_unpinned(&cfg.sweep_paths, cfg.unpinned_max_gib).unwrap_or_else(|e| panic!("{e}"));
    if plan_only {
        let profiles = crate::synthetic_census_profiles();
        let cov = Coverage::freeze_diff(&inputs, &profiles, run_float_contracts(&profiles));
        write_plan(&cfg, &inputs, &cov, &profiles, &report_path);
    } else {
        let LiveSession { inputs, host, profiles } = LiveSession::open_with(inputs);
        let cov = Coverage::freeze_diff(&inputs, &profiles, run_float_contracts(&profiles));
        execute(&cfg, &inputs, &cov, &profiles, host, &report_path);
    }
    println!("wall clock {:.1}s", wall.elapsed().as_secs_f64());
}

/// The selected cases after binding, and the samples they must account for.
struct PlanPhase<'p> {
    oracle: Oracle<'p>,
    planned: Vec<Planned<'p>>,
    /// The candidates among `planned`, bound to their rewritten code.
    rewritten: Vec<Planned<'p>>,
    totals: OracleTotals,
    unattributed_hard_failures: Vec<String>,
}

fn plan_phase<'p>(cfg: &ReplayEnvConfig, inputs: &'p LiveInputs, cov: &'p Coverage, profiles: &'p BTreeMap<TargetId, TargetDeviceProfile>) -> PlanPhase<'p> {
    for e in &cov.hard_failures {
        println!("translation hard failure: {e}");
    }
    let (untranslated, unattributed_hard_failures) = attribute_hard_failures(&cov.hard_failures, cov.plan.dispositions.keys());
    let cases = compute_cases(&cov.plan, &cfg.only_filters).unwrap_or_else(|e| panic!("{e}"));
    let admitted = || cases.iter().filter(|(_, s)| s.is_ok());
    let hashes = admitted().map(|(id, _)| shader_hash(id)).collect();
    let oracle = Oracle::new(inputs, cov, profiles, hashes);
    let planned = plan_all(&oracle, OracleTier::Untouched, &cases, &untranslated);
    let rewritten = plan_all(&oracle, OracleTier::RewrittenMad, &candidates(&planned), &untranslated);
    let totals = OracleTotals {
        total_samples: cov.plan.total_samples,
        total_compute: if cfg.only_filters.is_empty() { captured_dispatches(inputs) } else { cases.len() },
        eligible: admitted().count(),
    };
    PlanPhase { oracle, planned, rewritten, totals, unattributed_hard_failures }
}

fn write_plan(cfg: &ReplayEnvConfig, inputs: &LiveInputs, cov: &Coverage, profiles: &BTreeMap<TargetId, TargetDeviceProfile>, path: &Path) {
    let PlanPhase { oracle, planned, rewritten, totals, unattributed_hard_failures } = plan_phase(cfg, inputs, cov, profiles);
    let cases = planned.into_iter().map(Planned::into_case).collect();
    let rewritten = rewritten.into_iter().map(|p| PlannedRewrite { rewrite: oracle.rewrite_stats(p.id), case: p.into_case() }).collect();
    let captures = inputs.sweep_capture_info();
    let report = PlanReport::new(captures, inputs.shaders.sha256.clone(), cfg.only_filters.clone(), totals, cases, rewritten)
        .unwrap_or_else(|e| panic!("inconsistent plan-only report: {e}"))
        .with_unattributed_hard_failures(unattributed_hard_failures);
    println!("\n{}", report.format_summary());
    let json = serde_json::to_string_pretty(&report).unwrap_or_else(|e| panic!("serialize plan-only report: {e}"));
    crate::emit_json_report(Some(path), &json, "VEPROF_PM4_PLAN_JSON");
    let reasons = report.failure_reasons();
    if !reasons.is_empty() {
        crate::fail_with(&format!("pm4 oracle plan failed; see {}", path.display()), &reasons);
    }
}

fn execute(cfg: &ReplayEnvConfig, inputs: &LiveInputs, cov: &Coverage, profiles: &BTreeMap<TargetId, TargetDeviceProfile>, host: super::super::vk_device::ReplayHost, path: &Path) {
    let radv_pci = vulkan_pci_bdf(host.device(PLAN_TARGET)).unwrap_or_else(|e| panic!("{e}"));
    let (_, native_pci) = discover_gfx1036_node().unwrap_or_else(|e| panic!("find the gfx1036 iGPU: {e}"));
    same_gpu(&radv_pci, &native_pci).unwrap_or_else(|e| panic!("{e}"));
    let PlanPhase { oracle, planned, rewritten, totals, unattributed_hard_failures } = plan_phase(cfg, inputs, cov, profiles);
    let bound = |tier: &[Planned<'_>]| tier.iter().filter(|p| p.binding.is_ok()).count();
    println!(
        "pm4 oracle: {} of {} compute samples bind, and {} of {} rewritten candidates; replaying them through Vulkan",
        bound(&planned),
        planned.len(),
        bound(&rewritten),
        rewritten.len()
    );
    let bindable: Vec<&AdmittedSample> = planned.iter().chain(&rewritten).filter(|p| p.binding.is_ok()).filter_map(|p| p.sample).collect();

    let store = OutputStore::new(OUTPUTS_IN_MEMORY).unwrap_or_else(|e| panic!("{e}"));
    let kept: Mutex<BTreeMap<CaseId, KeptRuns>> = Mutex::new(BTreeMap::new());
    crate::execute_diff_runs(&host, cov, &oracle.validated, &oracle.strings, profiles, &bindable, cfg.repeats, crate::ReplayProbe::default(), |sample, started, runs| {
        let radv: GpuTimes = [TargetId::RadvW64, TargetId::RadvW32].map(|t| (t, runs.get(&t).and_then(|r| r.gpu_time))).into();
        let runs = runs.into_iter().map(|(t, TimedRun { run, .. })| (t, run)).collect();
        let id = &sample.candidate.case_id;
        println!("vulkan {id}: {:.1}s, GPU time {radv:?}", started.elapsed().as_secs_f64());
        let runs = store.keep(runs, radv).unwrap_or_else(|e| panic!("{e}"));
        let twice = kept.lock().unwrap_or_else(|e| e.into_inner()).insert(id.clone(), runs);
        assert!(twice.is_none(), "{id} binds in both tiers");
    });
    drop(host);

    let gpu = NativeGpu::open().unwrap_or_else(|e| panic!("open the gfx1036 iGPU for raw submission: {e}"));
    same_gpu(&radv_pci, &gpu.identity().pci_bdf).unwrap_or_else(|e| panic!("{e}"));
    let identity = format!("{:?}", gpu.identity());
    let fault_reporting = format!("{:?}", gpu.vm_fault_reporting());
    println!("pm4 oracle: {identity}\npm4 oracle: GPUVM fault reporting {fault_reporting}");
    let gpu = RefCell::new(gpu);
    let native = NativeRunner {
        run: |case: &NativeCase<'_>, readback: &[usize]| {
            let mut gpu = gpu.borrow_mut();
            let out = gpu.run(case, readback)?;
            gpu.check_late_fault().map(|()| out)
        },
        stopped: None,
    };
    let kept = kept.into_inner().unwrap_or_else(|e| e.into_inner());
    let mut phase = NativePhase { oracle: &oracle, store: &store, kept, native };
    let late_fault = || gpu.borrow_mut().check_late_fault();
    let cases: Vec<_> = planned.into_iter().map(|p| phase.judge(OracleTier::Untouched, p)).collect();
    phase.native.settle(OracleTier::Untouched, "the last case", late_fault);
    let judge = |p: Planned<'_>| RewrittenCase { rewrite: oracle.rewrite_stats(p.id), case: phase.judge(OracleTier::RewrittenMad, p) };
    let rewritten: Vec<_> = rewritten.into_iter().map(judge).collect();
    if rewritten.iter().any(|c| c.case.skip.is_none()) {
        phase.native.settle(OracleTier::RewrittenMad, "the last case", late_fault);
    }
    let report = OracleReport::new(inputs.sweep_capture_info(), inputs.shaders.sha256.clone(), identity, totals, cases, rewritten)
        .unwrap_or_else(|e| panic!("{e}"))
        .with_native_run(fault_reporting, phase.native.stopped)
        .with_unattributed_hard_failures(unattributed_hard_failures);
    println!("\n{}", report.format_summary());
    crate::emit_json_report(Some(path), &report.to_json().unwrap_or_else(|e| panic!("{e}")), "VEPROF_PM4_ORACLE_JSON");
    let reasons = report.failure_reasons();
    if !reasons.is_empty() {
        crate::fail_with(&format!("pm4 oracle failed; see {}", path.display()), &reasons);
    }
}

#[cfg(test)]
#[path = "driver_tests.rs"]
mod tests;

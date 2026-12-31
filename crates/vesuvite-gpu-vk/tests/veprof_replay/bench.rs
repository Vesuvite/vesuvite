//! `VSV_VEPROF_BENCH`: GPU time of captured pipelines on the RTX 4090 alone, from their captured inputs.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use super::admit::{Stage1Output, stage1_filter_captures_for_mode, stage2_finalize_coverage_diff_on};
use super::capture::LoadedCapture;
use super::executor::game_set::Binding;
use super::executor::ImageRule;
use super::executor::bench_run::{
    BenchSchedule, BenchTimings, L2Flusher, StageInvocations, bench_allocation_order, bench_image_rules, bench_plan, build_bench_pipeline, gpu_lock,
    mesh_only_plan, pack_depth,
};
use super::executor::readback_dump::ReadbackDump;
use super::position::run_checked;
use super::pipeline_state::indirect_record_words;
use super::translate::{run_float_contracts, translate_stage1_batch_for};
use super::types::{
    AdmittedSample, CaseId, ENV_VEPROF_DIFF_REPORT, ENV_VEPROF_REPEATS, ReplayDispatch, ReplayEnvConfig, ReplayMode,
    ReplayPlan, SampleDisposition, StageCombo, TargetDeviceProfile, TargetId, TranslationOutcome,
};
use super::vk_device::{ReplayHost, TargetDevice};
use crate::gpu::records_host::on_records;
use crate::{Coverage, LiveInputs};

pub(super) const TARGET: TargetId = TargetId::Rtx4090W32;
const SCHEMA_VERSION: u32 = 1;
const ENV_BENCH: &str = "VSV_VEPROF_BENCH";
const ENV_ITERS: &str = "VSV_VEPROF_BENCH_ITERS";
const ENV_COLD_L2: &str = "VSV_VEPROF_BENCH_COLD_L2";
const ENV_JSON: &str = "VSV_VEPROF_BENCH_JSON";
const ENV_SPLIT_MESH: &str = "VSV_VEPROF_BENCH_SPLIT_MESH";
/// Also times each case under every [`ImageRule`].
const ENV_IMAGES: &str = "VSV_VEPROF_BENCH_IMAGES";
/// Times only the first case: so many copies of its inputs, the first of them the first video memory of the process.
const ENV_ORDER: &str = "VSV_VEPROF_BENCH_ORDER";
const DEFAULT_ITERS: usize = 30;
const MAX_ITERS: usize = 10_000;
const WARMUP: usize = 5;
/// The shortest `VSV_VEPROF_ONLY` token that may match inside a case id, so that a stray digit selects nothing.
const MIN_HASH_TOKEN: usize = 8;

#[derive(Clone, Debug, PartialEq, Eq)]
struct BenchConfig {
    enabled: bool,
    schedule: BenchSchedule,
    split_mesh: bool,
    images: bool,
    order_copies: Option<usize>,
    json: Option<PathBuf>,
}

impl BenchConfig {
    fn parse(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let switch = |name: &str, default: bool| match get(name).as_deref() {
            None => Ok(default),
            Some("0") => Ok(false),
            Some("1") => Ok(true),
            Some(other) => Err(format!("{name} must be 0 or 1, got {other:?}")),
        };
        for name in [ENV_VEPROF_REPEATS, ENV_VEPROF_DIFF_REPORT] {
            if get(name).is_some() {
                return Err(format!("{name} is not used by the benchmark; set {ENV_ITERS} or {ENV_JSON}"));
            }
        }
        let iters = match get(ENV_ITERS) {
            None => DEFAULT_ITERS,
            Some(raw) => match raw.parse() {
                Ok(n) if (1..=MAX_ITERS).contains(&n) => n,
                _ => return Err(format!("{ENV_ITERS} must be an integer in 1..={MAX_ITERS}, got {raw:?}")),
            },
        };
        let json = match get(ENV_JSON) {
            Some(raw) if raw.trim().is_empty() => return Err(format!("{ENV_JSON} is set but empty")),
            path => path.map(PathBuf::from),
        };
        Ok(Self {
            enabled: switch(ENV_BENCH, true)?,
            schedule: BenchSchedule { warmup: WARMUP, iters, cold_l2: switch(ENV_COLD_L2, true)?, ahead_mib: 0 },
            split_mesh: switch(ENV_SPLIT_MESH, false)?,
            images: switch(ENV_IMAGES, false)?,
            order_copies: match get(ENV_ORDER) {
                None => None,
                Some(raw) => match raw.parse() {
                    Ok(n) if (2..=8).contains(&n) => Some(n),
                    _ => return Err(format!("{ENV_ORDER} must be an integer in 2..=8, got {raw:?}")),
                },
            },
            json,
        })
    }

    fn from_process_env() -> Result<Self, String> {
        for name in [ENV_BENCH, ENV_ITERS, ENV_COLD_L2, ENV_JSON, ENV_SPLIT_MESH, ENV_IMAGES, ENV_ORDER] {
            if let Err(std::env::VarError::NotUnicode(raw)) = std::env::var(name) {
                return Err(format!("{name} is not valid UTF-8: {raw:?}"));
            }
        }
        Self::parse(|name| std::env::var(name).ok())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Stats {
    p50_ms: f64,
    min_ms: f64,
    p95_ms: f64,
}

impl Stats {
    fn of(spans: &[Duration]) -> Option<Self> {
        let mut sorted = spans.to_vec();
        sorted.sort_unstable();
        let rank = |percent: usize| sorted.get((sorted.len() * percent).div_ceil(100).max(1) - 1).map(|d| d.as_secs_f64() * 1e3);
        Some(Self { p50_ms: rank(50)?, min_ms: rank(0)?, p95_ms: rank(95)? })
    }

    fn write(self, prefix: &str, into: &mut Map<String, Value>) {
        for (name, ms) in [("p50", self.p50_ms), ("min", self.min_ms), ("p95", self.p95_ms)] {
            into.insert(format!("{prefix}_{name}_ms"), json!(ms));
        }
    }
}

/// What one variant of a pipeline measured.
#[derive(Clone, Debug, PartialEq)]
struct Measured {
    warm: Stats,
    cold_l2: Option<Stats>,
    invocations: StageInvocations,
}

impl Measured {
    fn of(t: &BenchTimings) -> Result<Self, String> {
        if !t.loop_report_zero || !t.faults_zero {
            return Err(format!("the shader reported loop caps={} faults={}", !t.loop_report_zero, !t.faults_zero));
        }
        let stats = |spans: &[Duration]| Stats::of(spans).ok_or("no timed iteration");
        Ok(Self { warm: stats(&t.warm)?, cold_l2: t.cold_l2.as_deref().map(stats).transpose()?, invocations: t.invocations })
    }

    fn to_json(&self) -> Map<String, Value> {
        let mut m = Map::new();
        self.warm.write("warm", &mut m);
        if let Some(cold) = self.cold_l2 {
            cold.write("cold_l2", &mut m);
        }
        m.insert("first_stage_invocations".into(), json!(self.invocations.first_stage));
        m.insert("pixel_invocations".into(), json!(self.invocations.pixel));
        m
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Row {
    case_id: CaseId,
    combo: StageCombo,
    dims: String,
    full: Measured,
    /// Why the depth target was cleared instead of taking the captured contents; `None` if it took them or there is none.
    cleared_depth: Option<String>,
    /// The mesh stage alone or why there is no such time; `None` when no split was asked for.
    split: Option<Result<Measured, String>>,
    /// Warm times by image rule; empty when not asked for.
    images: Vec<(ImageRule, Stats)>,
}

impl Row {
    fn to_json(&self) -> Value {
        let mut m = self.full.to_json();
        m.insert("case_id".into(), json!(self.case_id.0));
        m.insert("kind".into(), json!(self.combo.as_str()));
        m.insert("dimensions".into(), json!(self.dims));
        if let Some(why) = &self.cleared_depth {
            m.insert("cleared_depth".into(), json!(why));
        }
        match &self.split {
            None => {}
            Some(Ok(mesh)) => {
                m.insert("mesh_only".into(), Value::Object(mesh.to_json()));
            }
            Some(Err(reason)) => {
                m.insert("split_reason".into(), json!(reason));
            }
        }
        let rules: Vec<Value> = self
            .images
            .iter()
            .map(|(rule, stats)| {
                let mut one = Map::from_iter([("rule".to_owned(), json!(format!("{rule:?}")))]);
                stats.write("warm", &mut one);
                Value::Object(one)
            })
            .collect();
        if !rules.is_empty() {
            m.insert("image_rules".into(), Value::Array(rules));
        }
        Value::Object(m)
    }
}

/// Everything the run was asked for: measured, failed, or refused by admission.
struct Report {
    device: String,
    captures: Vec<String>,
    float_contract: String,
    schedule: BenchSchedule,
    captured_samples: usize,
    rows: Vec<Row>,
    failed: Vec<(CaseId, String)>,
    excluded: Vec<(CaseId, String)>,
}

impl Report {
    fn new_sorted(mut self) -> Self {
        self.rows.sort_by(|a, b| b.full.warm.p50_ms.total_cmp(&a.full.warm.p50_ms));
        self
    }

    fn selected(&self) -> usize {
        self.rows.len() + self.failed.len() + self.excluded.len()
    }

    fn to_json(&self) -> Value {
        let reasons = |list: &[(CaseId, String)]| -> Vec<Value> {
            list.iter().map(|(id, why)| json!({ "case_id": id.0, "reason": why })).collect()
        };
        json!({
            "schema_version": SCHEMA_VERSION,
            "device": self.device,
            "captures": self.captures,
            "float_contract": self.float_contract,
            "loop_report_instrumented": vesuvite_shader::emit::loop_report(),
            "warmup": self.schedule.warmup,
            "iters": self.schedule.iters,
            "cold_l2": self.schedule.cold_l2,
            "captured_samples": self.captured_samples,
            "selected": self.selected(),
            "pipelines": self.rows.iter().map(Row::to_json).collect::<Vec<_>>(),
            "failed": reasons(&self.failed),
            "excluded": reasons(&self.excluded),
        })
    }

    fn table(&self) -> String {
        let mut out = format!(
            "{} | {} timed iterations after {} warmup | {} of {} selected measured ({} samples captured)\n",
            self.device,
            self.schedule.iters,
            self.schedule.warmup,
            self.rows.len(),
            self.selected(),
            self.captured_samples
        );
        out += &format!(
            "{:>9} {:>9} {:>9} | {:>9} {:>9} {:>9} | {:>11} {:>11} | {:<12} {:<34} case\n",
            "warm p50", "warm min", "warm p95", "cold p50", "cold min", "cold p95", "stage0 inv", "pixel inv", "kind", "dimensions"
        );
        let ms = |s: Option<Stats>| match s {
            Some(s) => format!("{:>9.4} {:>9.4} {:>9.4}", s.p50_ms, s.min_ms, s.p95_ms),
            None => format!("{:>9} {:>9} {:>9}", "-", "-", "-"),
        };
        let line = |m: &Measured, kind: &str, dims: &str, id: &str| {
            let pixel = m.invocations.pixel.map_or("-".to_owned(), |n| n.to_string());
            let first = m.invocations.first_stage;
            format!("{} | {} | {first:>11} {pixel:>11} | {kind:<12} {dims:<34} {id}\n", ms(Some(m.warm)), ms(m.cold_l2))
        };
        for r in &self.rows {
            out += &line(&r.full, r.combo.as_str(), &r.dims, &r.case_id.0);
            match &r.split {
                None => {}
                Some(Ok(mesh)) => out += &line(mesh, "  mesh alone", "rasterizer discard, no pixel stage", &r.case_id.0),
                Some(Err(reason)) => out += &format!("  split_reason: {reason}\n"),
            }
            if let Some(why) = &r.cleared_depth {
                out += &format!("  WARNING: the draw starts from a cleared depth target: {why}\n");
            }
            for (rule, stats) in &r.images {
                out += &format!("{} |   images {rule:?}\n", ms(Some(*stats)));
            }
            if r.full.invocations.pixel == Some(0) {
                out += "  WARNING: no pixel was shaded, so this time holds no pixel work\n";
            }
        }
        for (what, list) in [("FAILED", &self.failed), ("EXCLUDED", &self.excluded)] {
            for (id, why) in list {
                out += &format!("{what} {id}: {why}\n");
            }
        }
        out
    }
}

/// A token names a stage combo, starts a case id, or is a shader hash (or `cs.<hash>` tuple) inside one.
fn token_matches(token: &str, id: &str, combo: Option<StageCombo>) -> bool {
    let hash = token.strip_prefix("0x").unwrap_or(token).to_ascii_lowercase();
    combo.is_some_and(|c| c.as_str() == token) || id.starts_with(token) || (hash.len() >= MIN_HASH_TOKEN && id.contains(&hash))
}

/// The groups or vertices each dispatch or draw of the plan issues.
fn dimensions(plan: &ReplayPlan) -> String {
    let grid = |g: [u32; 3]| format!("{}x{}x{}", g[0], g[1], g[2]);
    let list = |parts: Vec<String>| match parts.len() {
        0..=2 => parts.join(" + "),
        n => format!("{} + {} more", parts[0], n - 1),
    };
    fn records<const N: usize>(plan: &ReplayPlan, buf: usize, stride: u32, count: u32) -> Vec<Option<[u32; N]>> {
        (0..count).map(|i| plan.buffers.get(buf).and_then(|b| indirect_record_words(&b.bytes, stride, i))).collect()
    }
    let grids = |buf: usize, stride: u32, count: u32| {
        list(records::<3>(plan, buf, stride, count).into_iter().map(|r| r.map_or("unreadable".into(), grid)).collect())
    };
    let draws = |buf: usize, stride: u32, count: u32, unit: &str| {
        let draw = |r: Option<[u32; 2]>| r.map_or("unreadable".into(), |[n, i]| format!("{n} {unit} x{i}"));
        list(records::<2>(plan, buf, stride, count).into_iter().map(draw).collect())
    };
    let work = match &plan.dispatch {
        ReplayDispatch::ComputeDirect { groups } | ReplayDispatch::Mesh { groups } => grid(*groups),
        ReplayDispatch::ComputeSplit { parts } => list(parts.iter().map(|p| grid(p.groups)).collect()),
        ReplayDispatch::ComputeIndirectDirect { args_buf_idx, stride, count } => grids(*args_buf_idx, *stride, *count),
        ReplayDispatch::ComputeIndirectSplit { precomputed_args_buf_idx, parts } => {
            grids(*precomputed_args_buf_idx, 12, parts.len() as u32)
        }
        ReplayDispatch::Draw { vertex_count, instance_count, .. } => format!("{vertex_count} vtx x{instance_count}"),
        ReplayDispatch::DrawIndexed { index_count, instance_count, .. } => format!("{index_count} idx x{instance_count}"),
        ReplayDispatch::MeshIndirect { args_buf_idx, stride, effective_count, .. } => grids(*args_buf_idx, *stride, *effective_count),
        ReplayDispatch::DrawIndirect { args_buf_idx, stride, effective_count, .. } => {
            draws(*args_buf_idx, *stride, *effective_count, "vtx")
        }
        ReplayDispatch::DrawIndexedIndirect { args_buf_idx, stride, effective_count, .. } => {
            draws(*args_buf_idx, *stride, *effective_count, "idx")
        }
    };
    match plan.viewport_extent {
        Some([w, h]) => format!("{work} @{w}x{h}"),
        None => work,
    }
}

/// The depth and stencil saved from before a draw, packed for the plan's target, or why the target is cleared instead.
pub(super) fn depth_before(capture: &LoadedCapture, ordinal: usize, plan: &ReplayPlan) -> Result<Vec<u8>, String> {
    if let Some(own) = &plan.own_depth {
        return Ok(own.clone());
    }
    let mut saved: Vec<_> = capture.depth_before.get(&ordinal).ok_or("the capture holds no depth contents")?.iter().collect();
    saved.sort_by_key(|b| (b.plane_slice, b.array_slice));
    let store = capture.blob_store.as_ref().ok_or("the capture has no blob store")?;
    let mut planes: Vec<Vec<u8>> = Vec::new();
    for b in saved {
        let sha = b.blob_sha256.as_slice().try_into().map_err(|_| "a saved depth plane has no hash")?;
        planes.resize(planes.len().max(b.plane_slice as usize + 1), Vec::new());
        planes[b.plane_slice as usize].extend(store.get_verified(sha, b.byte_len).map_err(|e| format!("a saved depth plane: {e}"))?);
    }
    pack_depth(plan, &planes)
}

fn measure(dev: &TargetDevice, flusher: &mut L2Flusher<'_>, plan: &ReplayPlan, depth: Option<&[u8]>, cfg: &BenchConfig, discard: bool) -> Result<Measured, String> {
    let bundle = build_bench_pipeline(dev, plan, discard)?;
    Measured::of(&bench_plan(flusher, plan, &bundle, depth, cfg.schedule)?)
}

fn measure_images(dev: &TargetDevice, flusher: &mut L2Flusher<'_>, plan: &ReplayPlan, cfg: &BenchConfig) -> Result<Vec<(ImageRule, Stats)>, String> {
    let bundle = build_bench_pipeline(dev, plan, false)?;
    let timed = bench_image_rules(flusher, plan, &bundle, cfg.schedule)?;
    timed.into_iter().map(|(rule, spans)| Ok((rule, Stats::of(&spans).ok_or("no timed iteration")?))).collect()
}

/// The selected cases, admitted for the RTX 4090 alone; no other GPU is ever opened.
struct Session {
    inputs: LiveInputs,
    dev: TargetDevice,
    profiles: BTreeMap<TargetId, TargetDeviceProfile>,
    cov: Coverage,
    captured_samples: usize,
}

impl Session {
    fn open(replay: &ReplayEnvConfig) -> Self {
        crate::reject_watching("a bench");
        let inputs = LiveInputs::load_unpinned(&replay.sweep_paths, replay.unpinned_max_gib).unwrap_or_else(|e| panic!("{e}"));
        let dev = ReplayHost::open_rtx4090().unwrap_or_else(|e| panic!("{e}"));
        Binding::chosen(Binding::Game).and_then(|binding| dev.set_binding(binding)).unwrap_or_else(|e| panic!("{e}"));
        let choose = |ids: &[_]| select(&replay.only_filters, ids).unwrap_or_else(|e| panic!("{e}"));
        let Admission { profiles, cov, captured_samples, .. } = Admission::of(&inputs, dev.profile_for(TARGET), choose);
        Self { inputs, dev, profiles, cov, captured_samples }
    }
}

/// A captured case, and its stages where they are known this early.
pub(super) type Id = (CaseId, Option<StageCombo>);

/// The chosen cases as the lists replay them on one RTX 4090 profile; it opens no GPU.
pub(super) struct Admission {
    pub profiles: BTreeMap<TargetId, TargetDeviceProfile>,
    pub cov: Coverage,
    pub stage1: Stage1Output,
    pub captured_samples: usize,
}

impl Admission {
    pub fn of(inputs: &LiveInputs, profile: TargetDeviceProfile, choose: impl FnOnce(&[Id]) -> BTreeSet<CaseId>) -> Self {
        let captures = inputs.capture_refs();
        let mut stage1 = stage1_filter_captures_for_mode(&captures, &inputs.shaders, &inputs.pipelines, ReplayMode::Diff);
        let captured_samples = stage1.total_samples;
        let candidates: Vec<_> = stage1.candidates.iter().map(|c| (c.case_id.clone(), Some(c.stage_combo))).collect();
        let ids: Vec<_> = candidates.into_iter().chain(stage1.pre_excluded.keys().map(|id| (id.clone(), None))).collect();
        let selected = choose(&ids);
        stage1.candidates.retain(|c| selected.contains(&c.case_id));
        stage1.candidates.iter_mut().for_each(|c| c.heap_layout = c.heap_layout.as_the_game_on_a_4090());
        stage1.pre_excluded.retain(|id, _| selected.contains(id));
        stage1.total_samples = selected.len();

        let profiles = BTreeMap::from([(TARGET, profile)]);
        let contracts = run_float_contracts(&profiles);
        let cov = Self::coverage(inputs, &stage1, &profiles, contracts, on_records());
        Self { profiles, cov, stage1, captured_samples }
    }

    fn coverage(inputs: &LiveInputs, stage1: &Stage1Output, profiles: &BTreeMap<TargetId, TargetDeviceProfile>, contracts: BTreeMap<TargetId, vesuvite_shader::FloatContract>, on_records: bool) -> Coverage {
        let translated = translate_stage1_batch_for(&stage1.candidates, &inputs.shaders, profiles, &contracts, on_records);
        let coverage = stage2_finalize_coverage_diff_on(&[TARGET], stage1, &inputs.capture_refs(), &inputs.pipelines, &translated, profiles)
            .unwrap_or_else(|errors| crate::fail_with("admission failed", &errors));
        Coverage { mode: ReplayMode::Diff, plan: coverage.plan, translated, contracts, hard_failures: coverage.hard_failures }
    }

    /// The same cases admitted by their records modules alone.
    pub fn alone(&self, inputs: &LiveInputs) -> Coverage {
        Self::coverage(inputs, &self.stage1, &self.profiles, self.cov.contracts.clone(), true)
    }
}

/// Why each case that is not replayed is not.
pub(super) fn excluded(cov: &Coverage) -> Vec<(CaseId, String)> {
    let why = |(id, d): (&CaseId, &SampleDisposition)| match d {
        SampleDisposition::Admitted { .. } => None,
        SampleDisposition::Excluded { reason } => {
            let why = match cov.translated.get(&(id.clone(), TARGET)) {
                Some(TranslationOutcome::Unsupported(e) | TranslationOutcome::HardFailure(e)) => format!("{}: {e}", reason.key()),
                _ => reason.key(),
            };
            Some((id.clone(), why))
        }
    };
    cov.plan.dispositions.iter().filter_map(why).collect()
}

pub fn run() {
    let wall = Instant::now();
    let cfg = BenchConfig::from_process_env().unwrap_or_else(|e| panic!("{e}"));
    if !cfg.enabled {
        println!("veprof bench: SKIPPED, {ENV_BENCH}=0");
        return;
    }
    let replay = ReplayEnvConfig::from_process_env(ReplayMode::Diff).unwrap_or_else(|e| panic!("{e}"));
    crate::validate_diff_run_config(&replay).unwrap_or_else(|e| panic!("{e}"));
    println!("veprof bench: {cfg:?} captures={:?} only={:?}", replay.sweep_paths, replay.only_filters);
    let Session { inputs, dev, profiles, cov, captured_samples } = Session::open(&replay);
    let excluded = excluded(&cov);

    let (validated, strings) = (inputs.validated(), inputs.string_tables());
    if let Some(copies) = cfg.order_copies {
        let sample = cov.plan.admitted.first().expect("a case to time");
        let plan = cov.replay_plan(sample, TARGET, &validated, &strings, &profiles).unwrap_or_else(|e| panic!("{e}"));
        let bundle = build_bench_pipeline(&dev, &plan, false).unwrap_or_else(|e| panic!("{e}"));
        let _gpu = gpu_lock().unwrap_or_else(|e| panic!("{e}"));
        let timed = bench_allocation_order(&dev, &plan, &bundle, cfg.schedule, copies).unwrap_or_else(|e| panic!("{e}"));
        println!("{}: {copies} copies in the order they got their memory", plan.case_id);
        for (i, spans) in timed.iter().enumerate() {
            let s = Stats::of(spans).expect("timed rounds");
            println!("copy {i}: p50 {:.4} min {:.4} p95 {:.4} ms", s.p50_ms, s.min_ms, s.p95_ms);
        }
        return;
    }
    let _gpu = gpu_lock().unwrap_or_else(|e| panic!("{e}"));
    let dump = replay.readback_dump.as_deref().map(ReadbackDump::new);
    let mut flusher = L2Flusher::new(&dev).unwrap_or_else(|e| panic!("L2 flush buffers: {e}"));
    let mut bench = |sample: &AdmittedSample| -> Result<Row, String> {
        let plan = cov.replay_plan(sample, TARGET, &validated, &strings, &profiles)?;
        let from = &sample.candidate;
        let depth = plan.depth_attachment.is_some().then(|| depth_before(&inputs.captures[from.capture_index].1, from.capture_sample_ordinal, &plan));
        let (depth, cleared_depth) = match depth {
            Some(Ok(bytes)) => (Some(bytes), None),
            Some(Err(why)) => (None, Some(why)),
            None => (None, None),
        };
        let full = measure(&dev, &mut flusher, &plan, depth.as_deref(), &cfg, false)?;
        if let Some(dump) = &dump {
            dump.write_plan(&plan)?;
            dump.write_repeat(&plan, 0, &run_checked(&dev, &plan)?.outputs)?;
        }
        let (case_id, combo, dims) = (plan.case_id.clone(), plan.stage_combo, dimensions(&plan));
        let images = if cfg.images { measure_images(&dev, &mut flusher, &plan, &cfg)? } else { Vec::new() };
        let split = cfg.split_mesh.then(|| mesh_only_plan(plan).and_then(|mesh| measure(&dev, &mut flusher, &mesh, None, &cfg, true)));
        Ok(Row { case_id, combo, dims, full, cleared_depth, split, images })
    };
    let (mut rows, mut failed) = (Vec::new(), Vec::new());
    let total = cov.plan.admitted.len();
    for (i, sample) in cov.plan.admitted.iter().enumerate() {
        println!("[{}/{total}] {} (+{:.1}s)", i + 1, sample.candidate.case_id, wall.elapsed().as_secs_f64());
        match bench(sample) {
            Ok(row) => rows.push(row),
            Err(e) => failed.push((sample.candidate.case_id.clone(), e)),
        }
    }
    drop(flusher);
    dev.flush_persistent_cache();
    let report = Report {
        device: dev.label(),
        captures: inputs.sweep_capture_info().into_iter().map(|c| c.path).collect(),
        float_contract: format!("{:?}", cov.contracts[&TARGET]),
        schedule: cfg.schedule,
        captured_samples,
        rows,
        failed,
        excluded,
    }
    .new_sorted();
    println!("\n{}", report.table());
    if let Some(path) = &cfg.json {
        let json = serde_json::to_string_pretty(&report.to_json()).unwrap_or_else(|e| panic!("serialize bench report: {e}"));
        crate::emit_json_report(Some(path), &json, "VEPROF_BENCH_JSON");
    }
    println!("wall clock {:.1}s", wall.elapsed().as_secs_f64());
    assert!(report.failed.is_empty() && !report.rows.is_empty(), "{} case(s) failed, {} measured", report.failed.len(), report.rows.len());
}

/// The case ids `tokens` select, all of them without tokens; a token that selects nothing is an error.
pub(super) fn select(tokens: &[String], ids: &[(CaseId, Option<StageCombo>)]) -> Result<BTreeSet<CaseId>, String> {
    let hit = |t: &String, (id, combo): &(CaseId, Option<StageCombo>)| token_matches(t, &id.0, *combo);
    if let Some(t) = tokens.iter().find(|t| !ids.iter().any(|c| hit(t, c))) {
        return Err(format!("VSV_VEPROF_ONLY token {t:?} matches no captured case"));
    }
    Ok(ids.iter().filter(|c| tokens.is_empty() || tokens.iter().any(|t| hit(t, c))).map(|c| c.0.clone()).collect())
}

pub mod depth_modes;

#[cfg(test)]
#[path = "bench_tests.rs"]
mod tests;

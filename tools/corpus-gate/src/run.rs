use crate::cost::{self, HelperCensusReport, WaveHelperCensus};
use crate::digest::DigestRow;
use crate::manifest::{Cell, Manifest, Row};
use crate::parity::{
    self, BorrowedModule, CorpusExpectation, FallbackKind, FaultInfo, FaultKind, FeatureProfile,
    GateId, Issue, ModuleFacts, ModuleInspector, ModuleKey, Observation, Outcome,
    PARITY_WAVES, ParityBaselineConfig, PartialSelection, ProfileOverrides, RefusalInfo, Severity,
    ShaderId, ValidatorAudit, base_options, compiler_label, stage_name,
};
use crate::scan::scan;
use crate::spirv::ModuleIndex;
use vesuvite_shader::emit_spirv::{FloatContract, SpirvOptions, TranslatedSpirv, validate_spirv};
use vesuvite_shader::v2::contracts::{EntryFp32Mode, WaveModel};
use vesuvite_shader::v2::ir::Width;
use vesuvite_shader::{
    CompilerProvenance, Container, FourCC, HwStage, PassEvent, SelectError, SelectFailure, Selected,
    ShaderError, Validation, native_programs, translate_selected_with,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::{Duration, Instant};

/// The shaders this PC has recorded: `~/.cache/vesuvite/cache/pipelines/created-shaders.bin`.
pub fn default_corpus() -> std::path::PathBuf {
    let home = std::env::var_os("HOME").expect("HOME names the folder of the default shader corpus");
    std::path::PathBuf::from(home).join(".cache/vesuvite/cache/pipelines/created-shaders.bin")
}

const TAG: &[u8; 8] = b"VICPSHD1";
pub(crate) const WORKER_STACK: usize = 256 << 20;
const REFUSAL_VARIANT_UNSUPPORTED: &str = "Unsupported";
pub const PARITY_REQUIRED_SPIRV_ENV: &str = "vulkan1.3";
pub const DECOMPILE_BENCH_SCHEMA_VERSION: &str = "vesuvite-corpus-decompile-bench/v1";

pub(crate) static PARITY_EXEC_LOCK: Mutex<()> = Mutex::new(());

pub struct Corpus<'a> {
    pub shaders: Vec<(u64, &'a [u8])>,
    pub duplicates: usize,
    pub unparsable: usize,
}

pub fn parse_corpus(data: &[u8], limit: Option<usize>) -> Result<Corpus<'_>, String> {
    if !data.starts_with(TAG) {
        return Err("not a VICPSHD1 created-shaders corpus".to_string());
    }
    let mut corpus = Corpus { shaders: Vec::new(), duplicates: 0, unparsable: 0 };
    let mut seen = HashSet::new();
    let mut off = TAG.len();
    while off + 4 <= data.len() {
        let len = u32::from_le_bytes(data[off..off + 4].try_into().expect("4 bytes")) as usize;
        off += 4;
        if off + len > data.len() {
            break;
        }
        let slice = &data[off..off + len];
        off += len;
        if Container::parse(slice).is_err() {
            corpus.unparsable += 1;
            continue;
        }
        let hash = u64::from_le_bytes(slice[4..12].try_into().expect("8 bytes"));
        if !seen.insert(hash) {
            corpus.duplicates += 1;
            continue;
        }
        corpus.shaders.push((hash, slice));
        if limit.is_some_and(|n| corpus.shaders.len() >= n) {
            break;
        }
    }
    Ok(corpus)
}

#[derive(Clone, Debug)]
pub enum ValMode {
    None,
    Sample(usize),
    Changed,
    All,
}

#[derive(Clone, Debug)]
pub struct RunOptions {
    pub waves: Vec<u32>,
    pub jobs: usize,
    pub val_mode: ValMode,
    pub spirv_val: Option<PathBuf>,
    pub compiler: CompilerProvenance,
    pub float_contract: FloatContract,
    pub robust_ssbo_loads: bool,
    pub profile_overrides: ProfileOverrides,
    pub wave_profiles: BTreeMap<u32, SpirvOptions>,
    pub collect_digests: bool,
    pub pass_profile: bool,
}

impl RunOptions {
    /// What every translation of `wave` runs under.
    pub(crate) fn wave_options(&self, wave: u32) -> Result<SpirvOptions, String> {
        let base = self.wave_profiles.get(&wave).cloned().unwrap_or_else(base_options);
        let base = SpirvOptions {
            float_contract: self.float_contract,
            robust_ssbo_loads: self.robust_ssbo_loads,
            ..self.profile_overrides.apply(base)
        };
        selected_options(base, self.compiler, wave)
    }
}

#[derive(Clone, Debug)]
pub struct ValFailure {
    pub wave: u32,
    pub hash: u64,
    pub stage: String,
    pub message: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderTiming {
    pub title_be: u64,
    pub stage: HwStage,
    pub spirv_bytes: usize,
    pub elapsed_us: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LatencySummary {
    pub count: usize,
    pub p50_ms: f64,
    pub p90_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub mean_ms: f64,
}

fn percentile_us(sorted_us: &[u64], pct: usize) -> u64 {
    let idx = sorted_us.len().saturating_mul(pct).div_ceil(100).saturating_sub(1);
    sorted_us[idx.min(sorted_us.len() - 1)]
}

impl LatencySummary {
    pub fn from_timings(timings: &[ShaderTiming]) -> Option<Self> {
        if timings.is_empty() {
            return None;
        }
        let mut us: Vec<u64> = timings.iter().map(|t| t.elapsed_us).collect();
        us.sort_unstable();
        let sum_us: u128 = us.iter().map(|&v| u128::from(v)).sum();
        let n = us.len();
        Some(Self {
            count: n,
            p50_ms: percentile_us(&us, 50) as f64 / 1000.0,
            p90_ms: percentile_us(&us, 90) as f64 / 1000.0,
            p95_ms: percentile_us(&us, 95) as f64 / 1000.0,
            p99_ms: percentile_us(&us, 99) as f64 / 1000.0,
            max_ms: *us.last().expect("non-empty") as f64 / 1000.0,
            mean_ms: (sum_us as f64) / (n as f64) / 1000.0,
        })
    }

    pub fn format_line(&self) -> String {
        format!(
            "latency (n={}): p50={:.2}ms p90={:.2}ms p95={:.2}ms p99={:.2}ms max={:.2}ms mean={:.2}ms",
            self.count, self.p50_ms, self.p90_ms, self.p95_ms, self.p99_ms, self.max_ms, self.mean_ms
        )
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "count": self.count,
            "p50_ms": self.p50_ms,
            "p90_ms": self.p90_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "max_ms": self.max_ms,
            "mean_ms": (self.mean_ms * 1000.0).round() / 1000.0,
        })
    }
}

pub fn top_slowest(timings: &[ShaderTiming], n: usize) -> Vec<ShaderTiming> {
    if n == 0 || timings.is_empty() {
        return Vec::new();
    }
    let mut ranked = timings.to_vec();
    ranked.sort_unstable_by(|a, b| {
        b.elapsed_us
            .cmp(&a.elapsed_us)
            .then_with(|| a.title_be.cmp(&b.title_be))
            .then_with(|| b.spirv_bytes.cmp(&a.spirv_bytes))
    });
    ranked.truncate(n);
    ranked
}

pub fn format_latency_report_with_passes(
    timings: &[ShaderTiming],
    top_slow: usize,
    top_passes: Option<&BTreeMap<u64, (&'static str, u64)>>,
) -> Option<String> {
    let summary = LatencySummary::from_timings(timings)?;
    let mut out = String::new();
    let _ = writeln!(out, "  {}", summary.format_line());
    let top = top_slowest(timings, top_slow);
    if !top.is_empty() {
        let _ = writeln!(out, "  top {} slowest shaders:", top.len());
        for (i, t) in top.iter().enumerate() {
            let pass_suffix = top_passes
                .and_then(|m| m.get(&t.title_be))
                .map(|&(name, us)| format!(" top_pass={name} ({:.2}ms)", us as f64 / 1000.0))
                .unwrap_or_default();
            let _ = writeln!(
                out,
                "    {:>3} {:016x} {:<2} {:>10.2}ms {:>7.1} KiB{pass_suffix}",
                format!("#{}", i + 1),
                t.title_be,
                stage_name(t.stage),
                t.elapsed_us as f64 / 1000.0,
                t.spirv_bytes as f64 / 1024.0,
            );
        }
    }
    Some(out)
}

pub fn format_latency_report(timings: &[ShaderTiming], top_slow: usize) -> Option<String> {
    format_latency_report_with_passes(timings, top_slow, None)
}

fn round_3dp(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round_2dp(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

pub const fn phase_label(phase: vesuvite_shader::v2::contracts::Phase) -> &'static str {
    use vesuvite_shader::v2::contracts::Phase;
    match phase {
        Phase::Decode => "Decode",
        Phase::Structure => "Structure",
        Phase::Lift => "Lift",
        Phase::Optimize => "Optimize",
        Phase::Bind => "Bind",
        Phase::Wave => "Wave",
        Phase::Emit => "Emit",
        Phase::Validate => "Validate",
    }
}

#[derive(Debug, Clone, Default)]
pub struct ShaderPassTrace {
    pub phases: Vec<(&'static str, Duration)>,
    pub pass_timings: Vec<PassEvent>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassSample {
    pub phase: &'static str,
    pub pass: &'static str,
    pub changed: bool,
    pub elapsed_us: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WavePassProfile {
    pub samples: Vec<PassSample>,
    pub shader_top_pass: BTreeMap<u64, (&'static str, u64)>,
}

impl WavePassProfile {
    pub fn record_trace(&mut self, title_be: u64, trace: &ShaderPassTrace) {
        use vesuvite_shader::v2::contracts::Phase;
        let mut shader_totals: BTreeMap<&'static str, u64> = BTreeMap::new();
        let mut has_opt_pass_events = false;
        let mut sum_wave_passes_us = 0u64;
        for ev in &trace.pass_timings {
            if ev.phase == Phase::Optimize {
                has_opt_pass_events = true;
            } else if ev.phase == Phase::Wave {
                sum_wave_passes_us = sum_wave_passes_us.saturating_add(ev.elapsed_us);
            }
            self.samples.push(PassSample {
                phase: phase_label(ev.phase),
                pass: ev.pass,
                changed: ev.changed,
                elapsed_us: ev.elapsed_us,
            });
            let entry = shader_totals.entry(ev.pass).or_insert(0);
            *entry = entry.saturating_add(ev.elapsed_us);
        }
        for &(name, dur) in &trace.phases {
            let d_us = dur.as_micros().min(u128::from(u64::MAX)) as u64;
            let mapped = match name {
                "decode" => Some(("Decode", "phase::decode", d_us)),
                "lift" => Some(("Lift", "phase::lift", d_us)),
                "opt" if !has_opt_pass_events => Some(("Optimize", "phase::opt", d_us)),
                "bind" => Some(("Bind", "phase::bind", d_us)),
                "wave" => Some(("Wave", "wave::lower", d_us.saturating_sub(sum_wave_passes_us))),
                "emit" => Some(("Emit", "phase::emit", d_us)),
                _ => None,
            };
            if let Some((phase, pass, elapsed_us)) = mapped {
                self.samples.push(PassSample { phase, pass, changed: true, elapsed_us });
                let entry = shader_totals.entry(pass).or_insert(0);
                *entry = entry.saturating_add(elapsed_us);
            }
        }
        if let Some((top_pass, top_us)) = shader_totals
            .into_iter()
            .min_by(|(pa, ua), (pb, ub)| ub.cmp(ua).then_with(|| pa.cmp(pb)))
        {
            self.shader_top_pass.insert(title_be, (top_pass, top_us));
        }
    }
}

pub fn profile_container_passes(container: &[u8], opts: &SpirvOptions) -> Option<ShaderPassTrace> {
    let req = vesuvite_shader::v2::inspect::InspectRequest::default();
    match catch_unwind(AssertUnwindSafe(|| vesuvite_shader::v2_inspect_selected(container, opts, &req))) {
        Ok(Ok(report)) => Some(ShaderPassTrace {
            phases: report.phases,
            pass_timings: report.pass_timings,
        }),
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatencySummaryJson {
    pub count: usize,
    pub p50_ms: f64,
    pub p90_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub mean_ms: f64,
}

impl From<LatencySummary> for LatencySummaryJson {
    fn from(s: LatencySummary) -> Self {
        Self {
            count: s.count,
            p50_ms: s.p50_ms,
            p90_ms: s.p90_ms,
            p95_ms: s.p95_ms,
            p99_ms: s.p99_ms,
            max_ms: s.max_ms,
            mean_ms: round_3dp(s.mean_ms),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecompileBenchOverall {
    pub total: u64,
    pub expected: u64,
    pub translated: u64,
    pub compared: u64,
    pub refused: u64,
    pub panics: u64,
    #[serde(default)]
    pub invalid: u64,
    pub faulted: u64,
    #[serde(default)]
    pub gate_passed: bool,
    pub wall_s: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlowShaderEntry {
    pub hash: String,
    pub stage: String,
    pub wave: u32,
    pub ms: f64,
    pub elapsed_ms: f64,
    pub spirv_bytes: usize,
    pub top_pass: Option<String>,
    pub top_pass_ms: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PassCpuSummary {
    pub phase: String,
    pub pass: String,
    pub calls: u64,
    pub changed_calls: u64,
    pub total_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
    pub pct_of_total: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecompileBenchReport {
    pub schema: String,
    pub mode: String,
    pub pass_profile: bool,
    pub waves: Vec<u32>,
    pub overall: DecompileBenchOverall,
    pub latency: Option<LatencySummaryJson>,
    pub per_wave_latency: BTreeMap<String, LatencySummaryJson>,
    pub top_10_slowest: Vec<SlowShaderEntry>,
    pub per_pass_cpu_ms: Vec<PassCpuSummary>,
}

fn aggregate_pass_cpu<'a>(profiles: impl IntoIterator<Item = &'a WavePassProfile>) -> Vec<PassCpuSummary> {
    struct Bucket {
        times_us: Vec<u64>,
        changed_calls: u64,
        total_us: u128,
    }
    let mut buckets: BTreeMap<(&'static str, &'static str), Bucket> = BTreeMap::new();
    let mut grand_total_us: u128 = 0;
    for prof in profiles {
        for s in &prof.samples {
            let b = buckets.entry((s.phase, s.pass)).or_insert_with(|| Bucket {
                times_us: Vec::new(),
                changed_calls: 0,
                total_us: 0,
            });
            b.times_us.push(s.elapsed_us);
            if s.changed {
                b.changed_calls += 1;
            }
            b.total_us += u128::from(s.elapsed_us);
            grand_total_us += u128::from(s.elapsed_us);
        }
    }
    let mut rows: Vec<(u128, PassCpuSummary)> = buckets
        .into_iter()
        .map(|((phase, pass), mut b)| {
            b.times_us.sort_unstable();
            let calls = b.times_us.len() as u64;
            let total_ms = round_3dp(b.total_us as f64 / 1000.0);
            let p50_ms = percentile_us(&b.times_us, 50) as f64 / 1000.0;
            let p95_ms = percentile_us(&b.times_us, 95) as f64 / 1000.0;
            let max_ms = *b.times_us.last().expect("non-empty") as f64 / 1000.0;
            let pct_of_total = if grand_total_us == 0 {
                0.0
            } else {
                round_2dp((b.total_us as f64) * 100.0 / (grand_total_us as f64))
            };
            (
                b.total_us,
                PassCpuSummary {
                    phase: phase.to_string(),
                    pass: pass.to_string(),
                    calls,
                    changed_calls: b.changed_calls,
                    total_ms,
                    p50_ms,
                    p95_ms,
                    max_ms,
                    pct_of_total,
                },
            )
        })
        .collect();
    rows.sort_unstable_by(|(ta, a), (tb, b)| {
        tb.cmp(ta)
            .then_with(|| a.pass.cmp(&b.pass))
            .then_with(|| a.phase.cmp(&b.phase))
    });
    rows.into_iter().map(|(_, s)| s).collect()
}

fn build_decompile_bench_report(
    mode: &str,
    pass_profile: bool,
    waves: Vec<u32>,
    overall: DecompileBenchOverall,
    wave_timings: &[(u32, &[ShaderTiming])],
    wave_pass_profiles: &BTreeMap<u32, &WavePassProfile>,
) -> DecompileBenchReport {
    let all_timings: Vec<ShaderTiming> = wave_timings
        .iter()
        .flat_map(|&(_, timings)| timings.iter().copied())
        .collect();
    let latency = LatencySummary::from_timings(&all_timings).map(LatencySummaryJson::from);
    let mut per_wave_latency = BTreeMap::new();
    for &(wave, timings) in wave_timings {
        if let Some(summary) = LatencySummary::from_timings(timings) {
            per_wave_latency.insert(format!("w{wave}"), LatencySummaryJson::from(summary));
        }
    }
    let mut ranked: Vec<(u32, ShaderTiming)> = wave_timings
        .iter()
        .flat_map(|&(wave, timings)| timings.iter().copied().map(move |t| (wave, t)))
        .collect();
    ranked.sort_unstable_by(|(wa, a), (wb, b)| {
        b.elapsed_us
            .cmp(&a.elapsed_us)
            .then_with(|| a.title_be.cmp(&b.title_be))
            .then_with(|| wa.cmp(wb))
            .then_with(|| b.spirv_bytes.cmp(&a.spirv_bytes))
    });
    ranked.truncate(10);
    let top_10_slowest = ranked
        .into_iter()
        .map(|(wave, t)| {
            let ms = t.elapsed_us as f64 / 1000.0;
            let (top_pass, top_pass_ms) = if pass_profile {
                match wave_pass_profiles.get(&wave).and_then(|p| p.shader_top_pass.get(&t.title_be)) {
                    Some(&(pass, us)) => (Some(pass.to_string()), Some(us as f64 / 1000.0)),
                    None => (None, None),
                }
            } else {
                (None, None)
            };
            SlowShaderEntry {
                hash: parity::format_hex64(t.title_be),
                stage: stage_name(t.stage).to_string(),
                wave,
                ms,
                elapsed_ms: ms,
                spirv_bytes: t.spirv_bytes,
                top_pass,
                top_pass_ms,
            }
        })
        .collect();
    let per_pass_cpu_ms = if pass_profile {
        aggregate_pass_cpu(wave_pass_profiles.values().copied())
    } else {
        Vec::new()
    };
    DecompileBenchReport {
        schema: DECOMPILE_BENCH_SCHEMA_VERSION.to_string(),
        mode: mode.to_string(),
        pass_profile,
        waves,
        overall,
        latency,
        per_wave_latency,
        top_10_slowest,
        per_pass_cpu_ms,
    }
}

impl DecompileBenchReport {
    pub fn from_check_run(
        manifest: &Manifest,
        stats: &[WaveStats],
        val_failures: &[ValFailure],
        gate_passed: bool,
        pass_profile: bool,
    ) -> Self {
        let val_failed_keys: HashSet<(u32, u64)> =
            val_failures.iter().map(|f| (f.wave, f.hash)).collect();
        let mut translated = 0u64;
        let mut invalid = 0u64;
        let mut err_count = 0u64;
        for (&hash, row) in &manifest.rows {
            for (wave_idx, cell) in row.cells.iter().enumerate() {
                let wave = manifest.waves[wave_idx];
                match cell {
                    Cell::Ok { valid, .. } => {
                        if *valid && !val_failed_keys.contains(&(wave, hash)) {
                            translated += 1;
                        } else {
                            invalid += 1;
                        }
                    }
                    Cell::Err(_) => err_count += 1,
                }
            }
        }
        let total = (manifest.rows.len() as u64).saturating_mul(manifest.waves.len() as u64);
        let panics: u64 = stats.iter().map(|s| s.panics as u64).sum();
        let refused = err_count.saturating_sub(panics);
        let faulted = panics.saturating_add(invalid);
        let gate_passed = gate_passed && invalid == 0 && panics == 0;
        let wall_s = round_3dp(stats.iter().map(|s| s.elapsed.as_secs_f64()).sum::<f64>());
        let overall = DecompileBenchOverall {
            total,
            expected: total,
            translated,
            compared: translated,
            refused,
            panics,
            invalid,
            faulted,
            gate_passed,
            wall_s,
        };
        let wave_timings: Vec<(u32, &[ShaderTiming])> = manifest
            .waves
            .iter()
            .copied()
            .zip(stats.iter())
            .map(|(w, st)| (w, st.timings.as_slice()))
            .collect();
        let wave_pass_profiles: BTreeMap<u32, &WavePassProfile> = manifest
            .waves
            .iter()
            .copied()
            .zip(stats.iter())
            .filter_map(|(w, st)| st.pass_profile.as_ref().map(|p| (w, p)))
            .collect();
        build_decompile_bench_report(
            "check",
            pass_profile,
            manifest.waves.clone(),
            overall,
            &wave_timings,
            &wave_pass_profiles,
        )
    }

    pub fn from_parity_run(
        waves: &[u32],
        overall: crate::parity::Counts6,
        observations: &[Observation],
        wave_elapsed: &BTreeMap<u32, Duration>,
        wave_timings: &BTreeMap<u32, Vec<ShaderTiming>>,
        wave_pass_profiles: &BTreeMap<u32, WavePassProfile>,
        gate_passed: bool,
        pass_profile: bool,
    ) -> Self {
        let invalid = observations
            .iter()
            .filter(|obs| {
                matches!(
                    obs.outcome,
                    Outcome::Faulted(FaultInfo {
                        kind: FaultKind::SpirvValTool | FaultKind::SpirvValidateInproc,
                        ..
                    })
                )
            })
            .count() as u64;
        let panics = observations
            .iter()
            .filter(|obs| matches!(obs.outcome, Outcome::Faulted(FaultInfo { kind: FaultKind::Panic, .. })))
            .count() as u64;
        let gate_passed = gate_passed && overall.faulted == 0 && invalid == 0 && panics == 0;
        let wall_s = round_3dp(wave_elapsed.values().map(Duration::as_secs_f64).sum::<f64>());
        let bench_overall = DecompileBenchOverall {
            total: overall.expected,
            expected: overall.expected,
            translated: overall.compared,
            compared: overall.compared,
            refused: overall.refused,
            panics,
            invalid,
            faulted: overall.faulted,
            gate_passed,
            wall_s,
        };
        let timing_slices: Vec<(u32, &[ShaderTiming])> = waves
            .iter()
            .copied()
            .map(|w| (w, wave_timings.get(&w).map_or(&[][..], Vec::as_slice)))
            .collect();
        let profile_refs: BTreeMap<u32, &WavePassProfile> =
            wave_pass_profiles.iter().map(|(&w, p)| (w, p)).collect();
        build_decompile_bench_report(
            "parity",
            pass_profile,
            waves.to_vec(),
            bench_overall,
            &timing_slices,
            &profile_refs,
        )
    }

    pub fn write_json_atomic(&self, path: &Path) -> Result<(), String> {
        use std::io::Write as _;
        if path.as_os_str().is_empty() {
            return Err("decompile bench JSON path must not be empty".to_string());
        }
        if path.as_os_str() == std::ffi::OsStr::new("-") {
            return Err("decompile bench JSON path '-' is not supported; give a file path".to_string());
        }
        let raw = path.to_string_lossy();
        if raw.ends_with(std::path::MAIN_SEPARATOR) || raw.ends_with('/') {
            return Err(format!("decompile bench JSON path {} is a directory path, not a file", path.display()));
        }
        if path.is_dir() {
            return Err(format!("decompile bench JSON path {} is a directory", path.display()));
        }
        let mut rendered = serde_json::to_string_pretty(self)
            .map_err(|e| format!("serialize decompile bench JSON: {e}"))?;
        rendered.push('\n');
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => {
                std::fs::create_dir_all(p)
                    .map_err(|e| format!("create decompile bench output directory {}: {e}", p.display()))?;
                p
            }
            _ => Path::new("."),
        };
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| format!("decompile bench JSON path {} has no valid file name", path.display()))?;
        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| format!("create temp file {}: {e}", tmp_path.display()))?;
        let write_res = file
            .write_all(rendered.as_bytes())
            .and_then(|()| file.flush())
            .and_then(|()| file.sync_all());
        drop(file);
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!("write temp file {}: {e}", tmp_path.display()));
        }
        if let Err(e) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!("atomic rename {} -> {}: {e}", tmp_path.display(), path.display()));
        }
        Ok(())
    }
}

pub fn format_pass_profile_report(passes: &[PassCpuSummary], max_rows: usize) -> String {
    if passes.is_empty() || max_rows == 0 {
        return String::new();
    }
    let shown = passes.len().min(max_rows);
    let mut out = String::new();
    let _ = writeln!(out, "  per-pass CPU profile (top {shown} of {}):", passes.len());
    let _ = writeln!(
        out,
        "    {:<34} {:>8} {:>8} {:>10} {:>6} {:>9} {:>9} {:>9}",
        "phase::pass", "calls", "changed", "total_ms", "pct", "p50_ms", "p95_ms", "max_ms"
    );
    for p in passes.iter().take(shown) {
        let label = format!("{}::{}", p.phase, p.pass);
        let _ = writeln!(
            out,
            "    {:<34} {:>8} {:>8} {:>10.3} {:>5.1}% {:>9.3} {:>9.3} {:>9.3}",
            label, p.calls, p.changed_calls, p.total_ms, p.pct_of_total, p.p50_ms, p.p95_ms, p.max_ms
        );
    }
    out
}

fn title_be_of(container: &[u8], fallback: u64) -> u64 {
    ShaderId::from_container_bytes(container).map_or(fallback, |id| id.title_be)
}

#[derive(Debug, Default)]
pub struct WaveStats {
    pub elapsed: Duration,
    pub spirv_val_run: usize,
    pub spirv_val_backend: &'static str,
    pub spirv_val_in_process: u64,
    pub spirv_val_cli_fallback: u64,
    pub spirv_val_cli_explicit: u64,
    pub panics: usize,
    pub timings: Vec<ShaderTiming>,
    pub pass_profile: Option<WavePassProfile>,
}

pub struct RunResult {
    pub manifest: Manifest,
    pub stats: Vec<WaveStats>,
    pub val_failures: Vec<ValFailure>,
    pub digest_rows: Vec<DigestRow>,
}

fn stage_of(container: &[u8]) -> Option<HwStage> {
    let c = Container::parse(container).ok()?;
    let dxil = c.part(FourCC::DXIL)?;
    native_programs(dxil.data)
        .ok()?
        .into_iter()
        .map(|p| p.stage)
        .find(|s| matches!(s, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
}

pub(crate) fn panic_text(p: Box<dyn std::any::Any + Send>) -> String {
    let msg = p
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| p.downcast_ref::<String>().cloned());
    format!("panic: {}", msg.unwrap_or_else(|| "non-string payload".to_string()))
}

fn run_spirv_val(bin: Option<&Path>, words: &[u32]) -> Result<(), String> {
    match bin {
        Some(path) => vesuvite_shader::spirv_val::validate_words_with_cli(words, "vulkan1.4", path),
        None => vesuvite_shader::spirv_val::validate_words_vulkan14(words),
    }
}

struct Done {
    index: usize,
    stage: String,
    cell: Cell,
    val: Option<Result<(), String>>,
    provenance_error: Option<String>,
    digest_row: Option<DigestRow>,
    timing: Option<ShaderTiming>,
}

pub fn host_width(wave: u32) -> Result<Width, String> {
    match wave {
        32 => Ok(Width::W32),
        64 => Ok(Width::W64),
        other => Err(format!("host wave {other} is neither 32 nor 64")),
    }
}

/// The `--float-contract` flag values; the default is always spelled out by the caller.
pub fn parse_float_contract(flag: &str, value: &str) -> Result<FloatContract, String> {
    match value {
        "exact" => Ok(FloatContract::Exact),
        "nv-observation" => Ok(FloatContract::NvObservation),
        other => Err(format!("{flag} takes exact or nv-observation, got {other:?}")),
    }
}

pub const fn float_contract_label(contract: FloatContract) -> &'static str {
    match contract {
        FloatContract::Exact => "exact",
        FloatContract::NvObservation => "nv-observation",
    }
}

pub fn parse_robust_ssbo_loads(flag: &str, value: &str) -> Result<bool, String> {
    match value {
        "on" => Ok(true),
        "off" => Ok(false),
        other => Err(format!("{flag} takes on or off, got {other:?}")),
    }
}

/// NVIDIA's driver takes a float rounded to a half and widened again for the float itself, so no such pair may reach it unguarded.
pub fn driver_keeps_halves(words: &[u32], opts: &SpirvOptions) -> Result<(), String> {
    if opts.float_contract == FloatContract::NvObservation { crate::half_chains::refuse_unguarded(words) } else { Ok(()) }
}

/// What the device's compiler is taken to do: `none`, `casts`, `halves` or `all`.
pub fn parse_driver_floats(flag: &str, value: &str) -> Result<vesuvite_shader::DriverFloats, String> {
    let (int_casts, half_rounding) = match value {
        "none" => (false, false),
        "casts" => (true, false),
        "halves" => (false, true),
        "all" => (true, true),
        other => return Err(format!("{flag} takes none, casts, halves or all, got {other:?}")),
    };
    Ok(vesuvite_shader::DriverFloats { int_casts, half_rounding })
}

pub const fn robust_ssbo_loads_label(enabled: bool) -> &'static str {
    if enabled { "on" } else { "off" }
}

/// Explicit per-wave options: the compiler and host width never come from the environment.
pub fn selected_options(base: SpirvOptions, compiler: CompilerProvenance, wave: u32) -> Result<SpirvOptions, String> {
    Ok(SpirvOptions { compiler, host_wave: Some(host_width(wave)?), ..base })
}

/// Requires the translation to carry the selected compiler and a translation identity matching the requested options.
pub fn check_selected_provenance(
    selected: &Selected,
    expected: CompilerProvenance,
    expected_float: FloatContract,
    expected_robust_ssbo_loads: bool,
) -> Result<(), String> {
    if selected.compiler != expected {
        return Err(format!(
            "selected {} but the translation reports {}",
            compiler_label(expected),
            compiler_label(selected.compiler)
        ));
    }
    let Some(id) = selected.translation_identity.as_ref() else {
        return Err("v2 translation lacks a v2 translation identity".to_string());
    };
    if id.options.float != expected_float {
        return Err(format!(
            "requested float-contract {} but v2 translated {}",
            float_contract_label(expected_float),
            float_contract_label(id.options.float),
        ));
    }
    if id.options.robust_ssbo_loads != expected_robust_ssbo_loads {
        return Err(format!(
            "requested robust-ssbo-loads {} but v2 translated {}",
            robust_ssbo_loads_label(expected_robust_ssbo_loads),
            robust_ssbo_loads_label(id.options.robust_ssbo_loads),
        ));
    }
    Ok(())
}

/// [`check_selected_provenance`] plus the float-profile and host-ISA options a CLI profile override can set.
pub fn check_selected_options_provenance(selected: &Selected, expected: &SpirvOptions) -> Result<(), String> {
    check_selected_provenance(selected, expected.compiler, expected.float_contract, expected.robust_ssbo_loads)?;
    let options = &selected.translation_identity.as_ref().expect("checked above").options;
    if options.driver_floats != expected.driver_floats {
        return Err(format!("requested driver-floats {:?} but v2 translated {:?}", expected.driver_floats, options.driver_floats));
    }
    let target = &options.target;
    let checks = [
        ("native-half", expected.native_half, target.profile.native_half()),
        ("ftz32", expected.ftz32, target.profile.ftz32()),
        ("preserve32", expected.preserve32, target.profile.preserve32()),
        ("float-controls-32-only", expected.float_controls_32_only, target.float_controls_32_only),
        ("host-isa-rdna2-aco", expected.host_isa_rdna2_aco, target.host_isa_rdna2_aco),
    ];
    match checks.into_iter().find(|(_, want, got)| want != got) {
        Some((name, want, got)) => Err(format!("requested {name} {want} but v2 translated {name} {got}")),
        None => Ok(()),
    }
}

enum TranslateOneOutcome {
    Cell {
        cell: Cell,
        words: Option<Vec<u32>>,
        stage: Option<HwStage>,
        panicked: bool,
        digest_row: Option<DigestRow>,
        timing: Option<ShaderTiming>,
    },
    Provenance(String),
}

fn translate_one_with<F>(
    hash: u64,
    wave: u32,
    container: &[u8],
    opts: &SpirvOptions,
    collect_digest: bool,
    translate: &F,
) -> TranslateOneOutcome
where
    F: Fn(&[u8], &SpirvOptions) -> Result<Selected, SelectError> + Sync,
{
    enum Inner {
        Translated(TranslatedSpirv, u64),
        OrdinaryErr(SelectError),
        ProvenanceErr(String),
    }
    let attempt = || -> Inner {
        let started = Instant::now();
        let res = translate(container, opts);
        let elapsed_us = started.elapsed().as_micros() as u64;
        match res {
            Ok(sel) => match check_selected_options_provenance(&sel, opts) {
                Ok(()) => Inner::Translated(sel.translated, elapsed_us),
                Err(msg) => Inner::ProvenanceErr(msg),
            },
            Err(e) if e.compiler != opts.compiler => Inner::ProvenanceErr(format!(
                "selected {} but the failure came from {}: {e}",
                compiler_label(opts.compiler),
                compiler_label(e.compiler),
            )),
            Err(e) => Inner::OrdinaryErr(e),
        }
    };
    match catch_unwind(AssertUnwindSafe(attempt)) {
        Ok(Inner::Translated(translated, elapsed_us)) => {
            let sh = translated.shader;
            let stage = sh.stage;
            let spirv_bytes = sh.spirv.len().saturating_mul(4);
            match scan(&sh.spirv) {
                Ok(counts) => {
                    let val_res = validate_spirv(&sh.spirv).and_then(|()| driver_keeps_halves(&sh.spirv, opts));
                    let valid = val_res.is_ok();
                    let digest_row = collect_digest.then(|| match val_res {
                        Ok(()) => DigestRow::ok(hash, wave, &sh.spirv),
                        Err(err) => DigestRow::error(hash, wave, &format!("SpirvValidateInproc:{err}")),
                    });
                    let timing = Some(ShaderTiming {
                        title_be: title_be_of(container, hash),
                        stage,
                        spirv_bytes,
                        elapsed_us,
                    });
                    TranslateOneOutcome::Cell {
                        cell: Cell::Ok { valid, counts },
                        words: Some(sh.spirv),
                        stage: Some(stage),
                        panicked: false,
                        digest_row,
                        timing,
                    }
                }
                Err(e) => {
                    let digest_row = collect_digest.then(|| DigestRow::error(hash, wave, &format!("scan:{e}")));
                    TranslateOneOutcome::Cell {
                        cell: Cell::Err(format!("scan: {e}")),
                        words: Some(sh.spirv),
                        stage: Some(stage),
                        panicked: false,
                        digest_row,
                        timing: None,
                    }
                }
            }
        }
        Ok(Inner::OrdinaryErr(e)) => {
            let digest_row = collect_digest.then(|| DigestRow::from_select_error(hash, wave, &e));
            TranslateOneOutcome::Cell {
                cell: Cell::Err(e.to_string()),
                words: None,
                stage: None,
                panicked: false,
                digest_row,
                timing: None,
            }
        }
        Ok(Inner::ProvenanceErr(e)) => TranslateOneOutcome::Provenance(e),
        Err(p) => {
            let msg = panic_text(p);
            let digest_row = collect_digest.then(|| DigestRow::error(hash, wave, &msg));
            TranslateOneOutcome::Cell {
                cell: Cell::Err(msg),
                words: None,
                stage: None,
                panicked: true,
                digest_row,
                timing: None,
            }
        }
    }
}

fn wants_val(mode: &ValMode, index: usize, total: usize, cell: &Cell, base: Option<&Cell>) -> bool {
    match mode {
        ValMode::None => false,
        ValMode::All => true,
        ValMode::Sample(n) => *n > 0 && index % total.div_ceil(*n).max(1) == 0,
        ValMode::Changed => base.is_none_or(|b| b.encode() != cell.encode()),
    }
}

pub(crate) fn run_isolated_pool<T, F>(jobs: usize, total: usize, stack_size: usize, work: F) -> (Vec<T>, usize)
where
    T: Send,
    F: Fn(usize) -> (T, bool) + Sync,
{
    let next = AtomicUsize::new(0);
    let panics = AtomicUsize::new(0);
    let done = Mutex::new(Vec::with_capacity(total));
    fn spawn<'scope, 'env, T, F>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        next: &'env AtomicUsize,
        panics: &'env AtomicUsize,
        done: &'env Mutex<Vec<T>>,
        total: usize,
        stack_size: usize,
        work: &'env F,
    ) where
        T: Send,
        F: Fn(usize) -> (T, bool) + Sync,
    {
        let spawned = std::thread::Builder::new().stack_size(stack_size).spawn_scoped(scope, move || {
            let mut local = Vec::new();
            let mut retired = false;
            loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                if index >= total {
                    break;
                }
                let (item, panicked) = work(index);
                local.push(item);
                if panicked {
                    panics.fetch_add(1, Ordering::Relaxed);
                    retired = true;
                    break;
                }
            }
            done.lock().expect("done lock").extend(local);
            if retired && next.load(Ordering::Relaxed) < total {
                spawn(scope, next, panics, done, total, stack_size, work);
            }
        });
        if let Err(e) = spawned {
            eprintln!("corpus-gate: cannot spawn worker: {e}");
        }
    }
    std::thread::scope(|scope| {
        for _ in 0..jobs.max(1).min(total.max(1)) {
            spawn(scope, &next, &panics, &done, total, stack_size, &work);
        }
    });
    (done.into_inner().expect("done lock"), panics.load(Ordering::Relaxed))
}

fn run_wave_with<F, P>(
    wave: u32,
    corpus: &Corpus<'_>,
    opts: &RunOptions,
    baseline: Option<&Manifest>,
    translate: &F,
    profile: &P,
) -> Result<(Vec<Done>, WaveStats), String>
where
    F: Fn(&[u8], &SpirvOptions) -> Result<Selected, SelectError> + Sync,
    P: Fn(&[u8], &SpirvOptions) -> Option<ShaderPassTrace> + Sync,
{
    let started = Instant::now();
    let translate_opts = opts.wave_options(wave)?;
    let val_run = AtomicUsize::new(0);
    let val_before = vesuvite_shader::spirv_val::stats_snapshot();
    let base_index = baseline.and_then(|b| b.wave_index(wave));
    let total = corpus.shaders.len();
    let (mut done, panics) = run_isolated_pool(opts.jobs.max(1), total, WORKER_STACK, |index| {
        let (hash, container) = corpus.shaders[index];
        let (cell, words, stage, panicked, provenance_error, mut digest_row, timing) =
            match translate_one_with(hash, wave, container, &translate_opts, opts.collect_digests, translate) {
                TranslateOneOutcome::Cell { cell, words, stage, panicked, digest_row, timing } => {
                    (cell, words, stage, panicked, None, digest_row, timing)
                }
                TranslateOneOutcome::Provenance(msg) => {
                    (Cell::Err(String::new()), None, None, false, Some(msg), None, None)
                }
            };
        let stage = stage.or_else(|| stage_of(container));
        let stage = stage.map_or_else(|| "?".to_string(), |s| format!("{s:?}"));
        let base_cell = baseline
            .zip(base_index)
            .and_then(|(b, i)| b.rows.get(&hash).map(|r| &r.cells[i]));
        let val = match (&words, provenance_error.is_none() && wants_val(&opts.val_mode, index, total, &cell, base_cell)) {
            (Some(w), true) => {
                val_run.fetch_add(1, Ordering::Relaxed);
                Some(run_spirv_val(opts.spirv_val.as_deref(), w))
            }
            _ => None,
        };
        if let Some(Err(ref msg)) = val
            && let Some(ref mut row) = digest_row
        {
            *row = DigestRow::error(hash, wave, &format!("SpirvValTool:{msg}"));
        }
        (Done { index, stage, cell, val, provenance_error, digest_row, timing }, panicked)
    });
    let val_delta = vesuvite_shader::spirv_val::stats_snapshot().delta_since(val_before);
    let translate_elapsed = started.elapsed();
    let spirv_val_backend = if opts.spirv_val.is_some() {
        "cli-explicit"
    } else {
        vesuvite_shader::spirv_val::selected_backend_for("vulkan1.4").as_str()
    };
    done.sort_by_key(|d| d.index);
    if let Some(bad) = done.iter().find(|d| d.provenance_error.is_some()) {
        let hash = corpus.shaders[bad.index].0;
        let msg = bad.provenance_error.as_deref().unwrap_or("provenance mismatch");
        return Err(format!("provenance mismatch on wave {wave} shader {hash:016x}: {msg}"));
    }
    let timings: Vec<ShaderTiming> = done.iter().filter_map(|d| d.timing).collect();
    // Run pass profiling only after spirv_val deltas and wall timing are captured.
    let pass_profile = if opts.pass_profile {
        let mut wave_profile = WavePassProfile::default();
        if total > 0 {
            let (mut traces, _) = run_isolated_pool(opts.jobs.max(1), total, WORKER_STACK, |index| {
                let (hash, container) = corpus.shaders[index];
                let title_be = title_be_of(container, hash);
                let trace = profile(container, &translate_opts);
                ((index, title_be, trace), false)
            });
            traces.sort_by_key(|(index, _, _)| *index);
            for (_, title_be, trace) in traces {
                if let Some(trace) = trace {
                    wave_profile.record_trace(title_be, &trace);
                }
            }
        }
        Some(wave_profile)
    } else {
        None
    };
    Ok((
        done,
        WaveStats {
            elapsed: translate_elapsed,
            spirv_val_run: val_run.load(Ordering::Relaxed),
            spirv_val_backend,
            spirv_val_in_process: val_delta.in_process,
            spirv_val_cli_fallback: val_delta.cli_fallback,
            spirv_val_cli_explicit: val_delta.cli_explicit,
            panics,
            timings,
            pass_profile,
        },
    ))
}

pub(crate) struct QuietPanicHook(Option<Box<dyn Fn(&std::panic::PanicHookInfo<'_>) + Sync + Send + 'static>>);

impl QuietPanicHook {
    pub(crate) fn install() -> Self {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        Self(Some(prev))
    }
}

impl Drop for QuietPanicHook {
    fn drop(&mut self) {
        if let Some(prev) = self.0.take() {
            std::panic::set_hook(prev);
        }
    }
}

fn run_with_profiler<F, P>(
    corpus: &Corpus<'_>,
    opts: &RunOptions,
    baseline: Option<&Manifest>,
    translate: F,
    profile: P,
) -> Result<RunResult, String>
where
    F: Fn(&[u8], &SpirvOptions) -> Result<Selected, SelectError> + Sync,
    P: Fn(&[u8], &SpirvOptions) -> Option<ShaderPassTrace> + Sync,
{
    let _quiet = QuietPanicHook::install();
    let mut rows: BTreeMap<u64, Row> = BTreeMap::new();
    let mut stats = Vec::new();
    let mut val_failures = Vec::new();
    let mut digest_rows = if opts.collect_digests {
        Vec::with_capacity(corpus.shaders.len().saturating_mul(opts.waves.len()))
    } else {
        Vec::new()
    };
    for &wave in &opts.waves {
        let (done, st) = run_wave_with(wave, corpus, opts, baseline, &translate, &profile)?;
        for d in done {
            let hash = corpus.shaders[d.index].0;
            if let Some(Err(message)) = d.val {
                val_failures.push(ValFailure { wave, hash, stage: d.stage.clone(), message });
            }
            if let Some(digest_row) = d.digest_row {
                digest_rows.push(digest_row);
            }
            rows.entry(hash)
                .or_insert_with(|| Row { stage: d.stage.clone(), cells: Vec::new() })
                .cells
                .push(d.cell);
        }
        stats.push(st);
    }
    digest_rows.sort_by_key(DigestRow::key);
    Ok(RunResult { manifest: Manifest { waves: opts.waves.clone(), rows }, stats, val_failures, digest_rows })
}

fn run_with<F>(
    corpus: &Corpus<'_>,
    opts: &RunOptions,
    baseline: Option<&Manifest>,
    translate: F,
) -> Result<RunResult, String>
where
    F: Fn(&[u8], &SpirvOptions) -> Result<Selected, SelectError> + Sync,
{
    run_with_profiler(corpus, opts, baseline, translate, profile_container_passes)
}

pub fn run(corpus: &Corpus<'_>, opts: &RunOptions, baseline: Option<&Manifest>) -> Result<RunResult, String> {
    run_with(corpus, opts, baseline, |container, o| translate_selected_with(container, o, Validation::Required))
}

#[derive(Clone, Debug)]
pub struct HelperCensusOptions {
    pub waves: Vec<u32>,
    pub jobs: usize,
    pub compiler: CompilerProvenance,
    pub float_contract: FloatContract,
    pub robust_ssbo_loads: bool,
    pub profile_overrides: ProfileOverrides,
    pub wave_profiles: BTreeMap<u32, SpirvOptions>,
}

pub const fn wave_model_label(model: WaveModel) -> &'static str {
    match model {
        WaveModel::Native(Width::W32) => "Native(W32)",
        WaveModel::Native(Width::W64) => "Native(W64)",
        WaveModel::WidthIndependent => "WidthIndependent",
        WaveModel::IndependentHalves => "IndependentHalves",
        WaveModel::LanePairs => "LanePairs",
        WaveModel::SplitExchange => "SplitExchange",
        WaveModel::LowHalfLaunched => "LowHalfLaunched",
        WaveModel::Threads => "Threads",
    }
}

pub const fn fp32_mode_label(mode: EntryFp32Mode) -> &'static str {
    match mode {
        EntryFp32Mode::Unconstrained => "Unconstrained",
        EntryFp32Mode::FlushToZero => "FlushToZero",
        EntryFp32Mode::Preserve => "Preserve",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HelperCensusRunResult {
    pub report: HelperCensusReport,
    pub wave_timings: BTreeMap<u32, Vec<ShaderTiming>>,
}

enum CensusOutcome {
    Module {
        wave_model: &'static str,
        fp32_mode: &'static str,
        census: cost::ModuleHelperCensus,
        timing: ShaderTiming,
    },
    Refused,
    Faulted,
    Panicked,
    Provenance(String),
}

fn census_one<F>(hash: u64, container: &[u8], opts: &SpirvOptions, translate: &F) -> CensusOutcome
where
    F: Fn(&[u8], &SpirvOptions) -> Result<Selected, SelectError> + Sync,
{
    let attempt = || {
        let started = Instant::now();
        let res = translate(container, opts);
        let elapsed_us = started.elapsed().as_micros() as u64;
        match res {
            Ok(selected) => {
                if let Err(msg) = check_selected_options_provenance(&selected, opts) {
                    return CensusOutcome::Provenance(msg);
                }
                let execution = &selected.translation_identity.as_ref().expect("checked").execution;
                let (wave_model, fp32_mode) =
                    (wave_model_label(execution.model), fp32_mode_label(execution.fp32_mode));
                let sh = &selected.translated.shader;
                let timing = ShaderTiming {
                    title_be: title_be_of(container, hash),
                    stage: sh.stage,
                    spirv_bytes: sh.spirv.len().saturating_mul(4),
                    elapsed_us,
                };
                match cost::scan_helper_census(&sh.spirv) {
                    Ok(census) => CensusOutcome::Module { wave_model, fp32_mode, census, timing },
                    Err(_) => CensusOutcome::Faulted,
                }
            }
            Err(e) if e.compiler != opts.compiler => CensusOutcome::Provenance(format!(
                "selected {} but the failure came from {}: {e}",
                compiler_label(opts.compiler),
                compiler_label(e.compiler),
            )),
            Err(e)
                if matches!(
                    e.error,
                    SelectFailure::Refused { .. } | SelectFailure::Input(ShaderError::Unsupported { .. })
                ) =>
            {
                CensusOutcome::Refused
            }
            Err(_) => CensusOutcome::Faulted,
        }
    };
    catch_unwind(AssertUnwindSafe(attempt)).unwrap_or(CensusOutcome::Panicked)
}

fn run_helper_census_timed_with<F>(
    corpus: &Corpus<'_>,
    opts: &HelperCensusOptions,
    translate: F,
) -> Result<HelperCensusRunResult, String>
where
    F: Fn(&[u8], &SpirvOptions) -> Result<Selected, SelectError> + Sync,
{
    let _quiet = QuietPanicHook::install();
    let mut waves = Vec::with_capacity(opts.waves.len());
    let mut wave_timings = BTreeMap::new();
    for &wave in &opts.waves {
        let started = Instant::now();
        let base_opts = opts.wave_profiles.get(&wave).cloned().unwrap_or_else(base_options);
        let translate_opts = selected_options(
            SpirvOptions {
                float_contract: opts.float_contract,
                robust_ssbo_loads: opts.robust_ssbo_loads,
                ..opts.profile_overrides.apply(base_opts)
            },
            opts.compiler,
            wave,
        )?;
        let (mut done, _) = run_isolated_pool(opts.jobs.max(1), corpus.shaders.len(), WORKER_STACK, |index| {
            let (hash, container) = corpus.shaders[index];
            let outcome = census_one(hash, container, &translate_opts, &translate);
            let panicked = matches!(outcome, CensusOutcome::Panicked);
            ((index, outcome), panicked)
        });
        done.sort_by_key(|(index, _)| *index);
        let mut census = WaveHelperCensus::new(wave);
        let mut timings = Vec::with_capacity(done.len());
        for (index, outcome) in done {
            match outcome {
                CensusOutcome::Module { wave_model, fp32_mode, census: m, timing } => {
                    census.observe_module(wave_model, fp32_mode, &m);
                    timings.push(timing);
                }
                CensusOutcome::Refused => census.refused += 1,
                CensusOutcome::Faulted => census.faulted += 1,
                CensusOutcome::Panicked => {
                    census.panics += 1;
                    census.faulted += 1;
                }
                CensusOutcome::Provenance(msg) => {
                    let hash = corpus.shaders[index].0;
                    return Err(format!("provenance mismatch on wave {wave} shader {hash:016x}: {msg}"));
                }
            }
        }
        census.elapsed_ms = started.elapsed().as_millis() as u64;
        waves.push(census);
        wave_timings.insert(wave, timings);
    }
    Ok(HelperCensusRunResult { report: HelperCensusReport { waves }, wave_timings })
}

#[cfg(test)]
fn run_helper_census_with<F>(corpus: &Corpus<'_>, opts: &HelperCensusOptions, translate: F) -> Result<HelperCensusReport, String>
where
    F: Fn(&[u8], &SpirvOptions) -> Result<Selected, SelectError> + Sync,
{
    run_helper_census_timed_with(corpus, opts, translate).map(|r| r.report)
}

/// Translate-only helper census with per-shader translation timings; no validator, no ISA decode.
pub fn run_helper_census_timed(corpus: &Corpus<'_>, opts: &HelperCensusOptions) -> Result<HelperCensusRunResult, String> {
    run_helper_census_timed_with(corpus, opts, |container, o| translate_selected_with(container, o, Validation::Skip))
}

/// Translate-only helper census: no validator, no ISA decode; refusals and faults are counted, provenance mismatches abort.
pub fn run_helper_census(corpus: &Corpus<'_>, opts: &HelperCensusOptions) -> Result<HelperCensusReport, String> {
    run_helper_census_timed(corpus, opts).map(|r| r.report)
}

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
    0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
    0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
    0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
    0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
    0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
    0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
    0xc671_78f2,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        let j = i * 4;
        w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (slot, delta) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *slot = slot.wrapping_add(delta);
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut state: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a, 0x510e_527f, 0x9b05_688c, 0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        let block: &[u8; 64] = chunk.try_into().expect("64 bytes");
        sha256_compress(&mut state, block);
    }
    let rem = chunks.remainder();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut last = [0u8; 64];
    last[..rem.len()].copy_from_slice(rem);
    last[rem.len()] = 0x80;
    if rem.len() >= 56 {
        sha256_compress(&mut state, &last);
        last = [0u8; 64];
    }
    last[56..64].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut state, &last);
    let mut hex = String::with_capacity(64);
    for word in state {
        let _ = write!(hex, "{word:08x}");
    }
    hex
}

pub fn blake3_digest(data: &[u8]) -> String {
    format!("blake3:{}", blake3::hash(data).to_hex())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CorpusRecord<'a> {
    pub id: ShaderId,
    pub stage: HwStage,
    pub console_wave: u32,
    pub bytes: &'a [u8],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorpusParseReport {
    pub byte_len: u64,
    pub digest: String,
    pub sha256: String,
    pub records: u64,
    pub unique: u64,
    pub duplicates: u64,
    pub duplicate_digest_le: u64,
    pub duplicate_title_be: u64,
    pub malformed: u64,
    pub truncated: bool,
    pub bad_magic: bool,
    pub stage_counts: BTreeMap<String, u64>,
    pub console_wave32: u64,
    pub console_wave64: u64,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCorpus<'a> {
    pub records: Vec<CorpusRecord<'a>>,
    pub report: CorpusParseReport,
}

impl<'a> ParsedCorpus<'a> {
    pub fn ids(&self) -> Vec<ShaderId> {
        self.records.iter().map(|r| r.id).collect()
    }

    pub fn raw_records(&self) -> Vec<(ShaderId, &'a [u8])> {
        self.records.iter().map(|r| (r.id, r.bytes)).collect()
    }

    pub fn stage_map(&self) -> BTreeMap<u64, HwStage> {
        self.records.iter().map(|r| (r.id.title_be, r.stage)).collect()
    }

    pub fn verify_expectation(&self, expected: &CorpusExpectation) -> Vec<Issue> {
        audit_corpus(&self.report, Some(expected))
    }
}

pub fn select_corpus_records<'a>(
    records: &[CorpusRecord<'a>],
    selection: &PartialSelection,
) -> Result<Vec<CorpusRecord<'a>>, String> {
    if !selection.only.is_empty() && !selection.only_blake3.is_empty() {
        return Err("--only and --only-blake3 cannot be combined".to_string());
    }
    let mut selected = if !selection.only_blake3.is_empty() {
        select_corpus_records_blake3(records, &selection.only_blake3)?
    } else if !selection.only.is_empty() {
        select_corpus_records_by_title_or_digest(records, &selection.only)?
    } else {
        records.to_vec()
    };
    if let Some(n) = selection.limit {
        selected.truncate(n);
    }
    if selected.is_empty() {
        return Err("corpus selection is empty (0 shaders matched)".to_string());
    }
    Ok(selected)
}

fn select_corpus_records_by_title_or_digest<'a>(
    records: &[CorpusRecord<'a>],
    only: &[u64],
) -> Result<Vec<CorpusRecord<'a>>, String> {
    let only_set: HashSet<u64> = only.iter().copied().collect();
    let mut matched: HashSet<u64> = HashSet::with_capacity(only.len());
    let mut filtered = Vec::new();
    for &rec in records {
        let hit_title = only_set.contains(&rec.id.title_be);
        let hit_digest = only_set.contains(&rec.id.digest_le);
        if hit_title {
            matched.insert(rec.id.title_be);
        }
        if hit_digest {
            matched.insert(rec.id.digest_le);
        }
        if hit_title || hit_digest {
            filtered.push(rec);
        }
    }
    missing_keys_error("--only", only, &matched)?;
    Ok(filtered)
}

/// F261: matches the BLAKE3 identity (`ShaderId::title_be`) only, never the embedded `digest_le`.
pub fn select_corpus_records_blake3<'a>(
    records: &[CorpusRecord<'a>],
    keys: &[u64],
) -> Result<Vec<CorpusRecord<'a>>, String> {
    let key_set: HashSet<u64> = keys.iter().copied().collect();
    let filtered: Vec<CorpusRecord<'a>> =
        records.iter().copied().filter(|r| key_set.contains(&r.id.title_be)).collect();
    let matched: HashSet<u64> = filtered.iter().map(|r| r.id.title_be).collect();
    missing_keys_error("--only-blake3", keys, &matched)?;
    Ok(filtered)
}

fn missing_keys_error(flag: &str, wanted: &[u64], matched: &HashSet<u64>) -> Result<(), String> {
    let missing: Vec<String> =
        wanted.iter().filter(|h| !matched.contains(h)).map(|h| parity::format_hex64(*h)).collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!("{flag} hash(es) not found in corpus: {}", missing.join(", ")))
    }
}

fn native_stage_and_wave(container: &[u8]) -> Result<(HwStage, u32), String> {
    let parsed = Container::parse(container).map_err(|e| format!("DXBC parse failed: {e}"))?;
    let dxil = parsed.part(FourCC::DXIL).ok_or_else(|| "container has no DXIL part".to_string())?;
    let progs = native_programs(dxil.data).map_err(|e| format!("native_programs failed: {e}"))?;
    let prog = progs
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
        .ok_or_else(|| "no Vs/Ps/Cs/Ms native program in DXIL part".to_string())?;
    Ok((prog.stage, if prog.wave64 { 64 } else { 32 }))
}

pub fn parse_corpus_strict(bytes: &[u8]) -> Result<ParsedCorpus<'_>, CorpusParseReport> {
    let mut report = CorpusParseReport {
        byte_len: bytes.len() as u64,
        digest: blake3_digest(bytes),
        sha256: sha256_hex(bytes),
        records: 0,
        unique: 0,
        duplicates: 0,
        duplicate_digest_le: 0,
        duplicate_title_be: 0,
        malformed: 0,
        truncated: false,
        bad_magic: false,
        stage_counts: BTreeMap::new(),
        console_wave32: 0,
        console_wave64: 0,
        errors: Vec::new(),
    };
    if !bytes.starts_with(TAG) {
        report.bad_magic = true;
        report.errors.push("not a VICPSHD1 created-shaders corpus".to_string());
        return Err(report);
    }

    let mut records = Vec::new();
    let mut seen_digest_le: HashSet<u64> = HashSet::new();
    let mut seen_title_be: HashSet<u64> = HashSet::new();
    let mut off = TAG.len();

    while off < bytes.len() {
        let rec_off = off;
        if bytes.len() - off < 4 {
            report.truncated = true;
            report.malformed += 1;
            report.errors.push(format!(
                "trailing {} byte(s) at offset {rec_off} (incomplete record length)",
                bytes.len() - off
            ));
            break;
        }
        let len = u32::from_le_bytes(bytes[off..off + 4].try_into().expect("4 bytes")) as usize;
        off += 4;
        report.records += 1;
        let rec_idx = report.records - 1;
        if len == 0 {
            report.malformed += 1;
            report.errors.push(format!("record {rec_idx} at offset {rec_off}: zero-length record"));
            continue;
        }
        if len > bytes.len() - off {
            report.truncated = true;
            report.malformed += 1;
            report.errors.push(format!(
                "record {rec_idx} at offset {rec_off}: declared length {len} exceeds remaining {} byte(s)",
                bytes.len() - off
            ));
            break;
        }
        let slice = &bytes[off..off + len];
        off += len;

        let id = match ShaderId::from_container_bytes(slice) {
            Ok(id) => id,
            Err(err) => {
                report.malformed += 1;
                report.errors.push(format!("record {rec_idx} at offset {rec_off}: {err}"));
                continue;
            }
        };
        let (stage, console_wave) = match native_stage_and_wave(slice) {
            Ok(info) => info,
            Err(err) => {
                report.malformed += 1;
                report.errors.push(format!("record {rec_idx} at offset {rec_off}: {err}"));
                continue;
            }
        };

        let dup_digest = !seen_digest_le.insert(id.digest_le);
        let dup_title = !seen_title_be.insert(id.title_be);
        if dup_digest || dup_title {
            report.duplicates += 1;
            if dup_digest {
                report.duplicate_digest_le += 1;
                report.errors.push(format!(
                    "record {rec_idx} at offset {rec_off}: duplicate digest_le {:016x} (title_be {:016x})",
                    id.digest_le, id.title_be
                ));
            }
            if dup_title {
                report.duplicate_title_be += 1;
                report.errors.push(format!(
                    "record {rec_idx} at offset {rec_off}: duplicate title_be {:016x} (digest_le {:016x})",
                    id.title_be, id.digest_le
                ));
            }
            continue;
        }

        report.unique += 1;
        *report.stage_counts.entry(stage_name(stage).to_string()).or_insert(0) += 1;
        if console_wave == 64 {
            report.console_wave64 += 1;
        } else {
            report.console_wave32 += 1;
        }
        records.push(CorpusRecord { id, stage, console_wave, bytes: slice });
    }

    if report.bad_magic
        || report.truncated
        || report.malformed > 0
        || report.duplicates > 0
        || !report.errors.is_empty()
    {
        return Err(report);
    }
    Ok(ParsedCorpus { records, report })
}

pub fn audit_corpus(
    report: &CorpusParseReport,
    expected: Option<&CorpusExpectation>,
) -> Vec<Issue> {
    let mut issues = Vec::new();
    if report.bad_magic {
        issues.push(Issue::error(
            GateId::G7Accounting,
            "corpus_bad_magic",
            "corpus header does not start with VICPSHD1 magic",
        ));
    }
    if report.truncated {
        issues.push(Issue::error(
            GateId::G7Accounting,
            "corpus_truncated",
            "corpus stream has trailing or truncated record bytes",
        ));
    }
    if report.duplicates > 0 {
        issues.push(Issue::error(
            GateId::G7Accounting,
            "corpus_duplicates",
            format!(
                "corpus contains {} duplicate record(s) (digest_le={}, title_be={})",
                report.duplicates, report.duplicate_digest_le, report.duplicate_title_be
            ),
        ));
    }
    if report.malformed > 0 {
        issues.push(Issue::error(
            GateId::G7Accounting,
            "corpus_malformed",
            format!("corpus contains {} malformed record(s)", report.malformed),
        ));
    }
    if let Some(exp) = expected {
        if report.byte_len != exp.byte_len {
            issues.push(Issue::error(
                GateId::G7Accounting,
                "corpus_byte_len_mismatch",
                format!("corpus byte_len {} != expected {}", report.byte_len, exp.byte_len),
            ));
        }
        if report.sha256 != exp.sha256 {
            issues.push(Issue::error(
                GateId::G7Accounting,
                "corpus_sha256_mismatch",
                format!("corpus sha256 {} != expected {}", report.sha256, exp.sha256),
            ));
        }
        if report.unique != exp.unique_shaders {
            issues.push(Issue::error(
                GateId::G7Accounting,
                "corpus_unique_mismatch",
                format!("corpus unique shaders {} != expected {}", report.unique, exp.unique_shaders),
            ));
        }
        if report.stage_counts != exp.stage_counts {
            issues.push(Issue::error(
                GateId::G7Accounting,
                "corpus_stage_counts_mismatch",
                format!("corpus stage_counts {:?} != expected {:?}", report.stage_counts, exp.stage_counts),
            ));
        }
        if report.console_wave32 != exp.console_wave32 {
            issues.push(Issue::error(
                GateId::G7Accounting,
                "corpus_console_wave32_mismatch",
                format!(
                    "corpus console_wave32 {} != expected {}",
                    report.console_wave32, exp.console_wave32
                ),
            ));
        }
        if report.console_wave64 != exp.console_wave64 {
            issues.push(Issue::error(
                GateId::G7Accounting,
                "corpus_console_wave64_mismatch",
                format!(
                    "corpus console_wave64 {} != expected {}",
                    report.console_wave64, exp.console_wave64
                ),
            ));
        }
    }
    issues
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParityRunOptions {
    pub waves: Vec<u32>,
    pub jobs: usize,
    pub stack_size: usize,
    pub compiler: CompilerProvenance,
    pub float_contract: FloatContract,
    pub robust_ssbo_loads: bool,
    pub profile_overrides: ProfileOverrides,
    pub collect_digests: bool,
    pub pass_profile: bool,
}

impl Default for ParityRunOptions {
    fn default() -> Self {
        Self {
            waves: PARITY_WAVES.to_vec(),
            jobs: std::thread::available_parallelism().map_or(4, |n| n.get()),
            stack_size: WORKER_STACK,
            compiler: CompilerProvenance::V2,
            float_contract: FloatContract::Exact,
            robust_ssbo_loads: false,
            profile_overrides: ProfileOverrides::default(),
            collect_digests: false,
            pass_profile: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParityRunResult {
    pub observations: Vec<Observation>,
    pub validator_audit: Vec<ValidatorAudit>,
    pub wave_elapsed: BTreeMap<u32, Duration>,
    pub wave_timings: BTreeMap<u32, Vec<ShaderTiming>>,
    pub wave_pass_profiles: BTreeMap<u32, WavePassProfile>,
    pub transport_issues: Vec<Issue>,
    pub digest_rows: Vec<DigestRow>,
}

fn validator_backend_label(backend: vesuvite_shader::spirv_val::Backend) -> String {
    match backend {
        vesuvite_shader::spirv_val::Backend::InProcess => "in_process".to_string(),
        vesuvite_shader::spirv_val::Backend::CliFallback => "cli_fallback".to_string(),
    }
}

pub fn check_parity_validator_preflight(target_env: &str) -> Result<(), String> {
    if target_env != PARITY_REQUIRED_SPIRV_ENV {
        return Err(format!(
            "parity mode requires target_spirv_env {PARITY_REQUIRED_SPIRV_ENV:?}, got {target_env:?}"
        ));
    }
    let backend = vesuvite_shader::spirv_val::selected_backend_for(PARITY_REQUIRED_SPIRV_ENV);
    let available = vesuvite_shader::spirv_val::is_available_for(PARITY_REQUIRED_SPIRV_ENV);
    if backend != vesuvite_shader::spirv_val::Backend::InProcess || !available {
        return Err(format!(
            "in-process libSPIRV-Tools-shared.so validator is required for target {PARITY_REQUIRED_SPIRV_ENV:?} (selected={}, available={available})",
            validator_backend_label(backend)
        ));
    }
    Ok(())
}

fn format_fallbacks(fallbacks: &[FallbackKind]) -> String {
    let mut parts = Vec::with_capacity(fallbacks.len());
    for fb in fallbacks {
        match fb {
            FallbackKind::PsQuadsFellBack { reason } => {
                parts.push(format!("ps_quads fell back: {reason}"));
            }
            FallbackKind::SubstitutionFailed { reason } => {
                parts.push(format!("substitution failed: {reason}"));
            }
        }
    }
    parts.join("; ")
}

fn fault_observation(
    key: ModuleKey,
    stage: Option<HwStage>,
    profile_id: &str,
    kind: FaultKind,
    message: String,
    offset: Option<usize>,
) -> Observation {
    Observation {
        key,
        stage,
        outcome: Outcome::Faulted(FaultInfo {
            profile_id: profile_id.to_string(),
            kind,
            message,
            offset,
        }),
        descriptor_issues: Vec::new(),
        feature_issues: Vec::new(),
    }
}

fn translate_error_to_observation(
    key: ModuleKey,
    stage: HwStage,
    profile_id: &str,
    err: ShaderError,
) -> Observation {
    match err {
        ShaderError::Unsupported { offset, what } => Observation {
            key,
            stage: Some(stage),
            outcome: Outcome::Refused(RefusalInfo {
                profile_id: profile_id.to_string(),
                variant: REFUSAL_VARIANT_UNSUPPORTED.to_string(),
                reason: what.to_string(),
                offset,
            }),
            descriptor_issues: Vec::new(),
            feature_issues: Vec::new(),
        },
        ShaderError::NotDxbc => {
            fault_observation(key, Some(stage), profile_id, FaultKind::NotDxbc, err.to_string(), None)
        }
        ShaderError::Malformed(_) => {
            fault_observation(key, Some(stage), profile_id, FaultKind::Malformed, err.to_string(), None)
        }
        ShaderError::Isa { offset, .. } => fault_observation(
            key,
            Some(stage),
            profile_id,
            FaultKind::Isa,
            err.to_string(),
            Some(offset),
        ),
    }
}

fn process_translated_module_with_digest(
    key: ModuleKey,
    rec_stage: HwStage,
    compiler: CompilerProvenance,
    already_validated_inproc: bool,
    translated: TranslatedSpirv,
    profile: &FeatureProfile,
    options: &SpirvOptions,
    inspector: &dyn ModuleInspector,
    emitted_for_val: &AtomicU64,
    val_failures: &AtomicU64,
    collect_digest: bool,
) -> (Observation, Option<DigestRow>) {
    let stage = translated.shader.stage;
    if stage != rec_stage {
        return (
            fault_observation(
                key,
                Some(stage),
                &profile.id,
                FaultKind::Malformed,
                format!(
                    "translated stage {} disagrees with native corpus stage {}",
                    stage_name(stage),
                    stage_name(rec_stage)
                ),
                None,
            ),
            None,
        );
    }
    let fallbacks = parity::check_fallbacks(&translated);
    if !fallbacks.is_empty() {
        return (
            fault_observation(
                key,
                Some(stage),
                &profile.id,
                FaultKind::Fallback,
                format_fallbacks(&fallbacks),
                None,
            ),
            None,
        );
    }

    if profile.target_spirv_env != PARITY_REQUIRED_SPIRV_ENV {
        return (
            fault_observation(
                key,
                Some(stage),
                &profile.id,
                FaultKind::SpirvValTool,
                format!(
                    "parity mode requires target_spirv_env {PARITY_REQUIRED_SPIRV_ENV:?}, got {:?}",
                    profile.target_spirv_env
                ),
                None,
            ),
            None,
        );
    }
    let words = &translated.shader.spirv;
    emitted_for_val.fetch_add(1, Ordering::Relaxed);
    if !already_validated_inproc {
        if let Err(err) = vesuvite_shader::spirv_val::validate_words(words, PARITY_REQUIRED_SPIRV_ENV) {
            val_failures.fetch_add(1, Ordering::Relaxed);
            return (
                fault_observation(key, Some(stage), &profile.id, FaultKind::SpirvValTool, err, None),
                None,
            );
        }
    }
    if let Err(err) = validate_spirv(words) {
        return (
            fault_observation(
                key,
                Some(stage),
                &profile.id,
                FaultKind::SpirvValidateInproc,
                err.to_string(),
                None,
            ),
            None,
        );
    }

    let index = match ModuleIndex::build(words) {
        Ok(idx) => idx,
        Err(err) => {
            return (
                fault_observation(
                    key,
                    Some(stage),
                    &profile.id,
                    FaultKind::SpirvWalk,
                    err.to_string(),
                    None,
                ),
                None,
            );
        }
    };
    if let Err(err) = scan(words) {
        return (
            fault_observation(
                key,
                Some(stage),
                &profile.id,
                FaultKind::SpirvWalk,
                format!("legacy scan: {err}"),
                None,
            ),
            None,
        );
    }
    let parity_counts = match inspector.scan_parity(words, &index) {
        Ok(c) => c,
        Err(err) => {
            return (
                fault_observation(
                    key,
                    Some(stage),
                    &profile.id,
                    FaultKind::SpirvWalk,
                    format!("parity scan: {err}"),
                    None,
                ),
                None,
            );
        }
    };

    let borrowed = BorrowedModule {
        key,
        stage,
        profile,
        options,
        shader: &translated.shader,
        index: &index,
        is_replacement: false,
    };
    let desc = inspector.inspect_descriptor(&borrowed);
    let feature_issues = inspector.inspect_features(&borrowed);
    let digest_row = collect_digest.then(|| DigestRow::ok(key.id.digest_le, key.wave, words));
    let word_count = u32::try_from(words.len()).unwrap_or(u32::MAX);
    let facts = ModuleFacts {
        compiler,
        stage,
        word_count,
        dead_latches: parity_counts.zero_exec.dead_latch,
        counts: parity_counts,
        form: translated.form,
        workgroup_size: translated.shader.workgroup_size,
        required_subgroup_size: translated.shader.required_subgroup_size,
        mesh_info: translated.shader.mesh_info,
        static_sampler_count: translated.shader.static_samplers.len(),
        half_views: translated.shader.half_views.clone(),
        push_plan: translated.shader.push_plan.clone(),
        view_map: desc.view_map,
        distinct_table_cross_type_pairs: desc.distinct_table_cross_type_pairs,
    };
    (
        Observation {
            key,
            stage: Some(stage),
            outcome: Outcome::Emitted(Box::new(facts)),
            descriptor_issues: desc.issues,
            feature_issues,
        },
        digest_row,
    )
}

#[cfg(test)]
fn process_translated_module(
    key: ModuleKey,
    rec_stage: HwStage,
    compiler: CompilerProvenance,
    already_validated_inproc: bool,
    translated: TranslatedSpirv,
    profile: &FeatureProfile,
    options: &SpirvOptions,
    inspector: &dyn ModuleInspector,
    emitted_for_val: &AtomicU64,
    val_failures: &AtomicU64,
) -> Observation {
    process_translated_module_with_digest(
        key,
        rec_stage,
        compiler,
        already_validated_inproc,
        translated,
        profile,
        options,
        inspector,
        emitted_for_val,
        val_failures,
        false,
    )
    .0
}

fn select_error_to_observation(
    key: ModuleKey,
    stage: HwStage,
    profile_id: &str,
    expected: CompilerProvenance,
    err: SelectError,
) -> Observation {
    if err.compiler != expected {
        return fault_observation(
            key,
            Some(stage),
            profile_id,
            FaultKind::CompilerProvenance,
            format!("selected {} but the failure came from {}: {err}", compiler_label(expected), compiler_label(err.compiler)),
            None,
        );
    }
    let message = err.to_string();
    match err.error {
        SelectFailure::Input(e) => translate_error_to_observation(key, stage, profile_id, e),
        SelectFailure::Refused { phase, offset, obligation } => Observation {
            key,
            stage: Some(stage),
            outcome: Outcome::Refused(RefusalInfo {
                profile_id: profile_id.to_string(),
                variant: format!("V2Refused:{phase:?}"),
                reason: obligation.to_string(),
                offset: offset.unwrap_or(0),
            }),
            descriptor_issues: Vec::new(),
            feature_issues: Vec::new(),
        },
        _ => fault_observation(key, Some(stage), profile_id, FaultKind::V2Rejected, message, None),
    }
}

fn translate_parity_one(
    rec: &CorpusRecord<'_>,
    wave: u32,
    profile: &FeatureProfile,
    options: &SpirvOptions,
    inspector: &dyn ModuleInspector,
    emitted_for_val: &AtomicU64,
    val_failures: &AtomicU64,
    collect_digest: bool,
) -> ((Observation, Option<DigestRow>, Option<ShaderTiming>), bool) {
    let key = ModuleKey { id: rec.id, wave };
    let expected = options.compiler;
    let ((obs, emitted_digest, timing), panicked) =
        match catch_unwind(AssertUnwindSafe(|| {
            let started = Instant::now();
            let res = translate_selected_with(rec.bytes, options, Validation::Required);
            let elapsed_us = started.elapsed().as_micros() as u64;
            match res {
                Ok(selected) => match check_selected_options_provenance(&selected, options) {
                    Ok(()) => {
                        let already_validated_inproc = selected
                            .translation_identity
                            .as_ref()
                            .is_some_and(|id| id.options.target.target_env.as_str() == PARITY_REQUIRED_SPIRV_ENV);
                        let stage = selected.translated.shader.stage;
                        let spirv_bytes = selected.translated.shader.spirv.len().saturating_mul(4);
                        let (obs, digest) = process_translated_module_with_digest(
                            key,
                            rec.stage,
                            selected.compiler,
                            already_validated_inproc,
                            selected.translated,
                            profile,
                            options,
                            inspector,
                            emitted_for_val,
                            val_failures,
                            collect_digest,
                        );
                        let timing = matches!(obs.outcome, Outcome::Emitted(_)).then_some(ShaderTiming {
                            title_be: rec.id.title_be,
                            stage,
                            spirv_bytes,
                            elapsed_us,
                        });
                        (obs, digest, timing)
                    }
                    Err(msg) => (
                        fault_observation(key, Some(rec.stage), &profile.id, FaultKind::CompilerProvenance, msg, None),
                        None,
                        None,
                    ),
                },
                Err(err) => (select_error_to_observation(key, rec.stage, &profile.id, expected, err), None, None),
            }
        })) {
            Ok(triple) => (triple, false),
            Err(payload) => (
                (
                    fault_observation(
                        key,
                        Some(rec.stage),
                        &profile.id,
                        FaultKind::Panic,
                        panic_text(payload),
                        None,
                    ),
                    None,
                    None,
                ),
                true,
            ),
        };
    let digest_row = collect_digest.then(|| match (&obs.outcome, emitted_digest) {
        (Outcome::Emitted(_), Some(row)) => row,
        (Outcome::Refused(info), _) => DigestRow::from_refusal_info(key.id.digest_le, key.wave, info),
        (Outcome::Faulted(info), _) => DigestRow::from_fault_info(key.id.digest_le, key.wave, info),
        (Outcome::Emitted(_), None) => DigestRow::error(key.id.digest_le, key.wave, "missing_emitted_digest"),
    });
    ((obs, digest_row, timing), panicked)
}

/// Every emitted module must carry the run's selected compiler.
pub fn verify_compiler_provenance(observations: &[Observation], expected: CompilerProvenance) -> Vec<Issue> {
    observations
        .iter()
        .filter_map(|obs| match &obs.outcome {
            Outcome::Emitted(facts) if facts.compiler != expected => Some(Issue::for_module(
                GateId::G7Accounting,
                "compiler_provenance_mismatch",
                obs.key,
                obs.stage,
                format!(
                    "run selected {} but module was emitted by {}",
                    compiler_label(expected),
                    compiler_label(facts.compiler)
                ),
            )),
            _ => None,
        })
        .collect()
}

struct ParityPoolResult<T> {
    items: Vec<(usize, T)>,
    panics: usize,
    spawn_errors: Vec<String>,
    channel_errors: Vec<String>,
}

fn run_parity_pool<T, F>(
    jobs: usize,
    total: usize,
    stack_size: usize,
    work: F,
) -> ParityPoolResult<T>
where
    T: Send,
    F: Fn(usize) -> (T, bool) + Sync,
{
    if total == 0 {
        return ParityPoolResult {
            items: Vec::new(),
            panics: 0,
            spawn_errors: Vec::new(),
            channel_errors: Vec::new(),
        };
    }
    let next = AtomicUsize::new(0);
    let panics = AtomicUsize::new(0);
    let spawn_errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let channel_errors: Mutex<Vec<String>> = Mutex::new(Vec::new());

    fn spawn<'scope, 'env, T, F>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        next: &'env AtomicUsize,
        panics: &'env AtomicUsize,
        spawn_errors: &'env Mutex<Vec<String>>,
        channel_errors: &'env Mutex<Vec<String>>,
        tx: mpsc::Sender<(usize, T)>,
        total: usize,
        stack_size: usize,
        work: &'env F,
    ) where
        T: Send + 'env,
        F: Fn(usize) -> (T, bool) + Sync,
    {
        let spawned =
            std::thread::Builder::new().stack_size(stack_size).spawn_scoped(scope, move || {
                let mut retired = false;
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= total {
                        break;
                    }
                    match catch_unwind(AssertUnwindSafe(|| work(index))) {
                        Ok((item, panicked)) => {
                            if tx.send((index, item)).is_err() {
                                channel_errors
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .push(format!("result channel closed at index {index}"));
                                break;
                            }
                            if panicked {
                                panics.fetch_add(1, Ordering::Relaxed);
                                retired = true;
                                break;
                            }
                        }
                        Err(payload) => {
                            panics.fetch_add(1, Ordering::Relaxed);
                            channel_errors
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .push(format!("uncaught worker {} at index {index}", panic_text(payload)));
                            retired = true;
                            break;
                        }
                    }
                }
                if retired && next.load(Ordering::Relaxed) < total {
                    spawn(scope, next, panics, spawn_errors, channel_errors, tx, total, stack_size, work);
                }
            });
        if let Err(e) = spawned {
            spawn_errors
                .lock()
                .unwrap_or_else(|err| err.into_inner())
                .push(format!("cannot spawn worker: {e}"));
        }
    }

    let mut items = Vec::with_capacity(total);
    std::thread::scope(|scope| {
        let (tx, rx) = mpsc::channel();
        for _ in 0..jobs.max(1).min(total) {
            spawn(
                scope,
                &next,
                &panics,
                &spawn_errors,
                &channel_errors,
                tx.clone(),
                total,
                stack_size,
                &work,
            );
        }
        drop(tx);
        for msg in rx {
            items.push(msg);
        }
    });

    ParityPoolResult {
        items,
        panics: panics.load(Ordering::Relaxed),
        spawn_errors: spawn_errors.into_inner().unwrap_or_else(|e| e.into_inner()),
        channel_errors: channel_errors.into_inner().unwrap_or_else(|e| e.into_inner()),
    }
}

fn worker_transport_issue(
    code: &str,
    wave: u32,
    key: Option<ModuleKey>,
    stage: Option<HwStage>,
    message: String,
) -> Issue {
    Issue {
        gate: GateId::G7Accounting,
        sub_gate: Some("worker_pool".to_string()),
        code: code.to_string(),
        severity: Severity::Error,
        key: key.map(|k| k.canonical_key()),
        title_be: key.map(|k| k.id.title_be),
        digest_le: key.map(|k| k.id.digest_le),
        wave: Some(wave),
        stage,
        message,
    }
}

fn reconcile_wave_results(
    records: &[CorpusRecord<'_>],
    wave: u32,
    profile_id: &str,
    pool: ParityPoolResult<Observation>,
) -> (Vec<Observation>, Vec<Issue>) {
    let mut slots: Vec<Option<Observation>> = vec![None; records.len()];
    let mut duplicate_indices = Vec::new();
    let mut out_of_range_indices = Vec::new();
    let mut transport_issues = Vec::new();
    for (index, obs) in pool.items {
        if index < slots.len() {
            if slots[index].is_none() {
                slots[index] = Some(obs);
            } else {
                duplicate_indices.push(index);
                let rec = records[index];
                let expected_key = ModuleKey { id: rec.id, wave };
                transport_issues.push(worker_transport_issue(
                    "duplicate_worker_result",
                    wave,
                    Some(expected_key),
                    Some(rec.stage),
                    format!(
                        "wave {wave}: duplicate worker result for record index {index} (incoming key {})",
                        obs.key.canonical_key()
                    ),
                ));
            }
        } else {
            out_of_range_indices.push(index);
            transport_issues.push(worker_transport_issue(
                "out_of_range_worker_result",
                wave,
                Some(obs.key),
                obs.stage,
                format!(
                    "wave {wave}: out-of-range worker result index {index} (records len {})",
                    records.len()
                ),
            ));
        }
    }
    for err in &pool.spawn_errors {
        transport_issues.push(worker_transport_issue(
            "worker_spawn_failed",
            wave,
            None,
            None,
            format!("wave {wave}: {err}"),
        ));
    }
    for err in &pool.channel_errors {
        transport_issues.push(worker_transport_issue(
            "worker_channel_error",
            wave,
            None,
            None,
            format!("wave {wave}: {err}"),
        ));
    }

    let mut detail_parts = Vec::new();
    if !pool.spawn_errors.is_empty() {
        detail_parts.push(format!("spawn errors: {}", pool.spawn_errors.join("; ")));
    }
    if !pool.channel_errors.is_empty() {
        detail_parts.push(format!("channel errors: {}", pool.channel_errors.join("; ")));
    }
    if pool.panics > 0 {
        detail_parts.push(format!("worker panics: {}", pool.panics));
    }
    if !duplicate_indices.is_empty() {
        detail_parts.push(format!("duplicate worker indices: {duplicate_indices:?}"));
    }
    if !out_of_range_indices.is_empty() {
        detail_parts.push(format!("out-of-range worker indices: {out_of_range_indices:?}"));
    }
    let detail = if detail_parts.is_empty() {
        "worker dropped planned key without returning an observation".to_string()
    } else {
        detail_parts.join("; ")
    };

    let mut out = Vec::with_capacity(records.len());
    for (index, slot) in slots.into_iter().enumerate() {
        match slot {
            Some(obs) => out.push(obs),
            None => {
                let rec = records[index];
                out.push(fault_observation(
                    ModuleKey { id: rec.id, wave },
                    Some(rec.stage),
                    profile_id,
                    FaultKind::WorkerLost,
                    format!("worker_failure for record {index}: {detail}"),
                    None,
                ));
            }
        }
    }
    transport_issues.sort_by(|a, b| {
        a.code
            .cmp(&b.code)
            .then_with(|| a.key.cmp(&b.key))
            .then_with(|| a.wave.cmp(&b.wave))
            .then_with(|| a.message.cmp(&b.message))
    });
    (out, transport_issues)
}

fn reconcile_wave_results_with_digests(
    records: &[CorpusRecord<'_>],
    wave: u32,
    profile_id: &str,
    collect_digests: bool,
    pool: ParityPoolResult<(Observation, Option<DigestRow>, Option<ShaderTiming>)>,
) -> (Vec<Observation>, Vec<DigestRow>, Vec<ShaderTiming>, Vec<Issue>) {
    let mut digest_slots: Vec<Option<DigestRow>> = vec![None; records.len()];
    let mut timing_slots: Vec<Option<ShaderTiming>> = vec![None; records.len()];
    let mut obs_items = Vec::with_capacity(pool.items.len());
    for (index, (obs, digest_row, timing)) in pool.items {
        if index < digest_slots.len() && digest_slots[index].is_none() {
            digest_slots[index] = digest_row;
        }
        if index < timing_slots.len() && timing_slots[index].is_none() {
            timing_slots[index] = timing;
        }
        obs_items.push((index, obs));
    }
    let obs_pool = ParityPoolResult {
        items: obs_items,
        panics: pool.panics,
        spawn_errors: pool.spawn_errors,
        channel_errors: pool.channel_errors,
    };
    let (observations, transport_issues) = reconcile_wave_results(records, wave, profile_id, obs_pool);
    let mut digest_rows = if collect_digests {
        Vec::with_capacity(records.len())
    } else {
        Vec::new()
    };
    if collect_digests {
        for (obs, slot) in observations.iter().zip(digest_slots.into_iter()) {
            let row = match slot {
                Some(row) => row,
                None => match &obs.outcome {
                    Outcome::Refused(info) => DigestRow::from_refusal_info(obs.key.id.digest_le, wave, info),
                    Outcome::Faulted(info) => DigestRow::from_fault_info(obs.key.id.digest_le, wave, info),
                    Outcome::Emitted(_) => DigestRow::error(obs.key.id.digest_le, wave, "missing_emitted_digest"),
                },
            };
            digest_rows.push(row);
        }
    }
    let timings: Vec<ShaderTiming> = timing_slots.into_iter().flatten().collect();
    (observations, digest_rows, timings, transport_issues)
}

fn run_parity_corpus_with_env<F>(
    records: &[CorpusRecord<'_>],
    config: &ParityBaselineConfig,
    opts: &ParityRunOptions,
    inspector: &dyn ModuleInspector,
    get_env: F,
) -> Result<ParityRunResult, String>
where
    F: Fn(&str) -> Option<String>,
{
    if let Err(active) = parity::check_parity_env_with(get_env) {
        let names: Vec<String> = active.into_iter().map(|(k, v)| format!("{k}={v:?}")).collect();
        return Err(format!(
            "forbidden VSV_* env var(s) set for parity run: {}",
            names.join(", ")
        ));
    }
    if opts.waves.is_empty() {
        return Err("parity run requires at least one host wave".to_string());
    }
    if opts.jobs == 0 {
        return Err("parity run requires --jobs >= 1".to_string());
    }

    let mut wave_configs: Vec<(u32, &FeatureProfile, SpirvOptions)> =
        Vec::with_capacity(opts.waves.len());
    let mut seen_waves: HashSet<u32> = HashSet::new();
    for &wave in &opts.waves {
        if !seen_waves.insert(wave) {
            return Err(format!("duplicate host wave {wave} in parity run options"));
        }
        let profile = config
            .profile_for_wave(wave)
            .ok_or_else(|| format!("missing FeatureProfile for host wave {wave}"))?;
        profile.validate()?;
        if profile.target_spirv_env != PARITY_REQUIRED_SPIRV_ENV {
            return Err(format!(
                "profile {:?} specifies target_spirv_env {:?}; parity mode requires {PARITY_REQUIRED_SPIRV_ENV:?}",
                profile.id, profile.target_spirv_env
            ));
        }
        check_parity_validator_preflight(&profile.target_spirv_env)?;
        let options = selected_options(
            SpirvOptions {
                float_contract: opts.float_contract,
                robust_ssbo_loads: opts.robust_ssbo_loads,
                ..profile.spirv_options_with_overrides(opts.profile_overrides)
            },
            opts.compiler,
            wave,
        )?;
        wave_configs.push((wave, profile, options));
    }

    // Serialize spirv_val counter snapshots across in-process callers.
    let _exec_guard = PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _quiet = QuietPanicHook::install();

    let mut observations = Vec::with_capacity(records.len().saturating_mul(wave_configs.len()));
    let mut digest_rows = if opts.collect_digests {
        Vec::with_capacity(records.len().saturating_mul(wave_configs.len()))
    } else {
        Vec::new()
    };
    let mut validator_audit = Vec::with_capacity(wave_configs.len());
    let mut wave_elapsed = BTreeMap::new();
    let mut wave_timings = BTreeMap::new();
    let mut wave_pass_profiles = BTreeMap::new();
    let mut transport_issues = Vec::new();

    for (wave, profile, options) in wave_configs {
        let started = Instant::now();

        let emitted_for_val = AtomicU64::new(0);
        let val_failures = AtomicU64::new(0);
        let val_before = vesuvite_shader::spirv_val::stats_snapshot();

        let pool = run_parity_pool(opts.jobs, records.len(), opts.stack_size, |index| {
            translate_parity_one(
                &records[index],
                wave,
                profile,
                &options,
                inspector,
                &emitted_for_val,
                &val_failures,
                opts.collect_digests,
            )
        });

        let val_delta = vesuvite_shader::spirv_val::stats_snapshot().delta_since(val_before);
        let backend = validator_backend_label(
            vesuvite_shader::spirv_val::selected_backend_for(PARITY_REQUIRED_SPIRV_ENV),
        );
        let (wave_obs, wave_digests, timings, wave_transport) =
            reconcile_wave_results_with_digests(records, wave, &profile.id, opts.collect_digests, pool);
        observations.extend(wave_obs);
        digest_rows.extend(wave_digests);
        transport_issues.extend(wave_transport);

        validator_audit.push(ValidatorAudit {
            wave,
            target_env: PARITY_REQUIRED_SPIRV_ENV.to_string(),
            backend,
            emitted: emitted_for_val.load(Ordering::Relaxed),
            in_process_delta: val_delta.in_process,
            cli_fallback_delta: val_delta.cli_fallback,
            cli_explicit_delta: val_delta.cli_explicit,
            failures: val_failures.load(Ordering::Relaxed),
        });
        wave_elapsed.insert(wave, started.elapsed());
        wave_timings.insert(wave, timings);
        // Run pass profiling only after ValidatorAudit deltas and wave_elapsed are finalized.
        if opts.pass_profile {
            let profile_pool = run_parity_pool(opts.jobs, records.len(), opts.stack_size, |index| {
                let rec = records[index];
                let trace = profile_container_passes(rec.bytes, &options);
                ((rec.id.title_be, trace), false)
            });
            let mut items = profile_pool.items;
            items.sort_by_key(|(index, _)| *index);
            let mut wave_profile = WavePassProfile::default();
            for (_, (title_be, trace)) in items {
                if let Some(trace) = trace {
                    wave_profile.record_trace(title_be, &trace);
                }
            }
            wave_pass_profiles.insert(wave, wave_profile);
        }
    }

    observations.sort_by_key(|o| (o.key.id.title_be, o.key.id.digest_le, o.key.wave));
    digest_rows.sort_by_key(DigestRow::key);
    if let Some((obs, message)) = observations.iter().find_map(|obs| match &obs.outcome {
        Outcome::Faulted(FaultInfo { kind: FaultKind::CompilerProvenance, message, .. }) => Some((obs, message.as_str())),
        _ => None,
    }) {
        return Err(format!(
            "provenance mismatch on wave {} shader {:016x}: {message}",
            obs.key.wave, obs.key.id.title_be
        ));
    }
    Ok(ParityRunResult {
        observations,
        validator_audit,
        wave_elapsed,
        wave_timings,
        wave_pass_profiles,
        transport_issues,
        digest_rows,
    })
}

pub const P07_PROFILE_BITS: u8 = 0x07;
pub const P07_HOST_WAVE: u32 = 32;

/// Options for profile p07 (maximal reconvergence, heap image dims, quad control) at host wave 32.
pub fn p07_options(
    profile: &FeatureProfile,
    compiler: CompilerProvenance,
    float_contract: FloatContract,
    robust_ssbo_loads: bool,
) -> Result<SpirvOptions, String> {
    let base = SpirvOptions {
        maximal_reconvergence: true,
        heap_image_dims: true,
        quad_control: true,
        subgroup_uniform_cf: profile.shader_subgroup_uniform_control_flow,
        pinnable_subgroup_stages: Some(profile.pinnable_subgroup_stages()),
        float_contract,
        robust_ssbo_loads,
        ..base_options()
    };
    let options = selected_options(base, compiler, P07_HOST_WAVE)?;
    let bits = vesuvite_shader::v2_options(&options)
        .map_err(|e| format!("p07 options: {e:?}"))?
        .target
        .profile
        .bits();
    if bits != P07_PROFILE_BITS {
        return Err(format!("p07 options map to profile {bits:#04x}, expected {P07_PROFILE_BITS:#04x}"));
    }
    Ok(options)
}

/// Translates one container under p07 with `compiler`; a refusal is an error and never retries the other compiler.
pub fn translate_p07_words(
    container: &[u8],
    compiler: CompilerProvenance,
    float_contract: FloatContract,
    robust_ssbo_loads: bool,
    config: &ParityBaselineConfig,
) -> Result<Vec<u32>, String> {
    let profile = config
        .profile_for_wave(P07_HOST_WAVE)
        .ok_or_else(|| format!("missing FeatureProfile for host wave {P07_HOST_WAVE}"))?;
    let options = p07_options(profile, compiler, float_contract, robust_ssbo_loads)?;
    let _exec_guard = PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let selected = catch_unwind(AssertUnwindSafe(|| translate_selected_with(container, &options, Validation::Required)))
        .map_err(panic_text)?
        .map_err(|e| e.to_string())?;
    check_selected_provenance(&selected, compiler, float_contract, robust_ssbo_loads)?;
    Ok(selected.translated.shader.spirv)
}

pub fn run_parity_corpus(
    records: &[CorpusRecord<'_>],
    config: &ParityBaselineConfig,
    opts: &ParityRunOptions,
    inspector: &dyn ModuleInspector,
) -> Result<ParityRunResult, String> {
    run_parity_corpus_with_env(records, config, opts, inspector, |name| {
        std::env::var_os(name).map(|v| v.to_string_lossy().into_owned())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parity::{
        DescriptorInspectResult, NoopInspector, ReplacementPolicy,
        SubgroupOps,
    };

    fn corpus_bytes(entries: &[&[u8]]) -> Vec<u8> {
        let mut v = TAG.to_vec();
        for e in entries {
            v.extend_from_slice(&(e.len() as u32).to_le_bytes());
            v.extend_from_slice(e);
        }
        v
    }

    fn fake_container(digest: u8) -> Vec<u8> {
        let mut c = b"DXBC".to_vec();
        c.extend(std::iter::repeat_n(digest, 16));
        c.extend_from_slice(&1u32.to_le_bytes());
        c.extend_from_slice(&32u32.to_le_bytes());
        c.extend_from_slice(&0u32.to_le_bytes());
        c
    }

    fn zlib_stored(raw: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78u8, 0x01];
        let mut pos = 0usize;
        while pos < raw.len() || (raw.is_empty() && pos == 0) {
            let chunk_len = (raw.len() - pos).min(0xFFFF);
            let is_last = pos + chunk_len == raw.len();
            out.push(u8::from(is_last));
            let len_u16 = chunk_len as u16;
            out.extend_from_slice(&len_u16.to_le_bytes());
            out.extend_from_slice(&(!len_u16).to_le_bytes());
            out.extend_from_slice(&raw[pos..pos + chunk_len]);
            pos += chunk_len;
            if raw.is_empty() {
                break;
            }
        }
        let mut s1 = 1u32;
        let mut s2 = 0u32;
        for &b in raw {
            s1 = (s1 + u32::from(b)) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        let adler = (s2 << 16) | s1;
        out.extend_from_slice(&adler.to_be_bytes());
        out
    }

    fn synthetic_cs_container_with_wg(
        digest_le: u64,
        wave32: bool,
        wg: [u32; 3],
        rsrc2: u32,
        code_words: &[u32],
        salt: u32,
    ) -> Vec<u8> {
        let record_start = 0x80usize;
        let code_off = 0x200usize;
        let code_bytes = code_words.len() * 4;
        let mut payload = vec![0u8; code_off + code_bytes + 16];
        payload[0..8].copy_from_slice(&6u64.to_le_bytes());
        for &at in &[0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
            payload[at..at + 8].copy_from_slice(&0xDEAD_BEEF_DEAD_BEEFu64.to_le_bytes());
        }
        payload[0x60..0x68].copy_from_slice(&(record_start as u64).to_le_bytes());
        payload[record_start..record_start + 8].copy_from_slice(&(code_off as u64).to_le_bytes());
        payload[record_start + 8..record_start + 16]
            .copy_from_slice(&(code_bytes as u64).to_le_bytes());
        let flags: u32 = if wave32 { 1 << 5 } else { 0 };
        payload[record_start + 0x14..record_start + 0x18].copy_from_slice(&flags.to_le_bytes());
        let stage_base = record_start + 0x54;
        payload[stage_base + 0x24..stage_base + 0x28].copy_from_slice(&rsrc2.to_le_bytes());
        payload[stage_base + 0x28..stage_base + 0x2c].copy_from_slice(&wg[0].to_le_bytes());
        payload[stage_base + 0x2c..stage_base + 0x30].copy_from_slice(&wg[1].to_le_bytes());
        payload[stage_base + 0x30..stage_base + 0x34].copy_from_slice(&wg[2].to_le_bytes());
        for (i, &w) in code_words.iter().enumerate() {
            payload[code_off + i * 4..code_off + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        let salt_off = code_off + code_bytes;
        payload[salt_off..salt_off + 4].copy_from_slice(&salt.to_le_bytes());

        let mut fssm = Vec::with_capacity(16 + payload.len());
        fssm.extend_from_slice(b"FSSM");
        fssm.extend_from_slice(&0x101u32.to_le_bytes());
        fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        fssm.extend_from_slice(&payload);

        let packed = zlib_stored(&fssm);
        let mut xbch = Vec::with_capacity(24 + packed.len());
        xbch.extend_from_slice(b"XBCH");
        xbch.extend_from_slice(&3u32.to_le_bytes());
        xbch.extend_from_slice(&(packed.len() as u64).to_le_bytes());
        xbch.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
        xbch.extend_from_slice(&packed);

        let mut dxil_data = vec![0u8; 0x30];
        dxil_data[0x18..0x1c].copy_from_slice(b"XDAT");
        dxil_data[0x1c..0x20].copy_from_slice(&1u32.to_le_bytes());
        dxil_data[0x20..0x24].copy_from_slice(&0x24u32.to_le_bytes());
        dxil_data[0x24..0x28].copy_from_slice(&0x0du32.to_le_bytes());
        dxil_data[0x28..0x2c].copy_from_slice(&0x30u32.to_le_bytes());
        dxil_data[0x2c..0x30].copy_from_slice(&(xbch.len() as u32).to_le_bytes());
        dxil_data.extend_from_slice(&xbch);

        let part_offset = 36u32;
        let total_size = part_offset + 8 + dxil_data.len() as u32;
        let mut dxbc = Vec::with_capacity(total_size as usize);
        dxbc.extend_from_slice(b"DXBC");
        dxbc.extend_from_slice(&digest_le.to_le_bytes());
        dxbc.extend_from_slice(&0u64.to_le_bytes());
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&total_size.to_le_bytes());
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&part_offset.to_le_bytes());
        dxbc.extend_from_slice(b"DXIL");
        dxbc.extend_from_slice(&(dxil_data.len() as u32).to_le_bytes());
        dxbc.extend_from_slice(&dxil_data);
        dxbc
    }

    fn synthetic_cs_container(digest_le: u64, wave32: bool, code_words: &[u32], salt: u32) -> Vec<u8> {
        synthetic_cs_container_with_wg(digest_le, wave32, [1, 1, 1], 0, code_words, salt)
    }

    fn synthetic_cs_container_wg64_post(digest_le: u64, salt: u32) -> Vec<u8> {
        const CODE: &[u32] = &[
            0xBEFE_03FF, 0x00FF_FF00,
            0xBEFF_03FF, 0x0F0F_F0F0,
            0x3402_0082,
            0xDACC_0000, 0x0200_0001,
            0xBF8C_0000,
            0xBEFE_04C1,
            0xD834_0000, 0x0000_0201,
            0xBF81_0000,
        ];
        synthetic_cs_container_with_wg(digest_le, false, [64, 1, 1], 1 << 15, CODE, salt)
    }

    fn test_profile(wave: u32) -> FeatureProfile {
        FeatureProfile {
            id: format!("test-w{wave}"),
            kind: "static_offline_profile".into(),
            host_wave: wave,
            target_spirv_env: "vulkan1.3".into(),
            geometry_shader: true,
            tessellation_point_size: false,
            geometry_point_size: false,
            shader_int64: true,
            shader_int16: true,
            shader_int8: true,
            shader_float16: true,
            shader_float64: false,
            shader_image_gather_extended: true,
            shader_storage_image_multisample: true,
            shader_uniform_buffer_array_dynamic_indexing: false,
            shader_sampled_image_array_dynamic_indexing: true,
            shader_storage_buffer_array_dynamic_indexing: true,
            shader_storage_image_array_dynamic_indexing: true,
            shader_clip_distance: true,
            shader_cull_distance: true,
            image_cube_array: true,
            sample_rate_shading: true,
            shader_resource_min_lod: true,
            shader_storage_image_extended_formats: true,
            interpolation_function: true,
            storage_buffer_16bit: true,
            uniform_and_storage_buffer_16bit: true,
            storage_buffer_8bit: true,
            uniform_and_storage_buffer_8bit: true,
            multi_viewport: true,
            shader_output_layer: true,
            shader_output_viewport_index: true,
            shader_draw_parameters: true,
            shader_signed_zero_inf_nan_preserve_float32: true,
            shader_rounding_mode_rte_float32: true,
            shader_buffer_int64_atomics: true,
            shader_shared_int64_atomics: true,
            shader_image_int64_atomics: true,
            storage_image_read_without_format: true,
            storage_image_write_without_format: true,
            subgroup_stages: vec![HwStage::Vs, HwStage::Ps, HwStage::Ms, HwStage::Cs],
            subgroup_ops: SubgroupOps {
                basic: true,
                vote: true,
                arithmetic: true,
                ballot: true,
                shuffle: true,
                shuffle_relative: true,
                quad: true,
                clustered: true,
            },
            subgroup_size_control: true,
            compute_full_subgroups: true,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            max_compute_workgroup_subgroups: 32,
            required_subgroup_size_stages: vec![HwStage::Ps, HwStage::Ms, HwStage::Cs],
            descriptor_indexing: true,
            runtime_descriptor_array: true,
            shader_uniform_texel_buffer_array_dynamic_indexing: true,
            shader_storage_texel_buffer_array_dynamic_indexing: true,
            shader_uniform_buffer_array_non_uniform_indexing: false,
            shader_sampled_image_array_non_uniform_indexing: true,
            shader_storage_buffer_array_non_uniform_indexing: true,
            shader_storage_image_array_non_uniform_indexing: true,
            shader_uniform_texel_buffer_array_non_uniform_indexing: true,
            shader_storage_texel_buffer_array_non_uniform_indexing: true,
            vulkan_memory_model: true,
            vulkan_memory_model_device_scope: true,
            buffer_device_address: true,
            maintenance4: true,
            ray_query: true,
            mesh_shader: true,
            fragment_shader_barycentric: true,
            fragment_shader_pixel_interlock: true,
            fragment_shader_sample_interlock: false,
            shader_demote_to_helper_invocation: true,
            shader_stencil_export: false,
            shader_maximal_reconvergence: true,
            shader_quad_control: true,
            shader_subgroup_uniform_control_flow: false,
            compute_derivative_group_quads: true,
            compute_derivative_group_linear: true,
        }
    }

    fn test_config() -> ParityBaselineConfig {
        ParityBaselineConfig {
            schema: parity::PARITY_BASELINE_SCHEMA_VERSION.to_string(),
            corpus: CorpusExpectation {
                sha256: "0".repeat(64),
                byte_len: 0,
                unique_shaders: 0,
                stage_counts: BTreeMap::new(),
                console_wave32: 0,
                console_wave64: 0,
            },
            profiles: vec![test_profile(32), test_profile(64)],
            replacements: ReplacementPolicy {
                expected_active_count: 0,
                allowed_variants: Vec::new(),
                pinned_active: Vec::new(),
            },
        }
    }

    #[test]
    fn corpus_rejects_a_wrong_tag() {
        assert!(parse_corpus(b"NOTACORP", None).is_err());
    }

    #[test]
    fn corpus_walks_length_prefixed_containers_and_dedupes() {
        let a = fake_container(1);
        let b = fake_container(2);
        let data = corpus_bytes(&[&a, &b, &a, b"junk"]);
        let corpus = parse_corpus(&data, None).expect("parse");
        assert_eq!(corpus.shaders.len(), 2);
        assert_eq!((corpus.duplicates, corpus.unparsable), (1, 1));
        assert_eq!(corpus.shaders[0].0, u64::from_le_bytes([1; 8]));
        assert_eq!(parse_corpus(&data, Some(1)).expect("parse").shaders.len(), 1);
    }

    #[test]
    fn corpus_stops_at_a_truncated_entry() {
        let a = fake_container(1);
        let mut data = corpus_bytes(&[&a]);
        data.extend_from_slice(&1000u32.to_le_bytes());
        data.extend_from_slice(&a);
        assert_eq!(parse_corpus(&data, None).expect("parse").shaders.len(), 1);
    }

    #[test]
    fn spirv_val_modes_select_shaders() {
        let ok = Cell::Err(String::new());
        assert!(!wants_val(&ValMode::None, 0, 10, &ok, None));
        assert!(wants_val(&ValMode::All, 3, 10, &ok, None));
        let picked =
            (0..100).filter(|&i| wants_val(&ValMode::Sample(10), i, 100, &ok, None)).count();
        assert_eq!(picked, 10);
        assert!(wants_val(&ValMode::Changed, 0, 1, &ok, None));
        assert!(!wants_val(&ValMode::Changed, 0, 1, &ok, Some(&ok)));
    }

    #[test]
    fn panicking_worker_is_retired_so_tls_never_leaks() {
        thread_local! {
            static POISON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        let (mut out, panics) = run_isolated_pool(1, 3, 4 << 20, |index| {
            let saw_poison = POISON.with(|c| c.get());
            if index == 1 {
                POISON.with(|c| c.set(true));
                return ((index, saw_poison, std::thread::current().id()), true);
            }
            ((index, saw_poison, std::thread::current().id()), false)
        });
        out.sort_by_key(|x| x.0);
        assert_eq!(panics, 1);
        assert_eq!(out.len(), 3);
        assert!(!out[0].1 && !out[1].1 && !out[2].1);
        assert_ne!(out[1].2, out[2].2);
    }

    fn minimal_vulkan14_compute_spirv() -> Vec<u32> {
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
            3,
            u32::from_le_bytes(*b"main"),
            0,
            (6 << 16) | 16,
            3,
            17,
            1,
            1,
            1,
            (2 << 16) | 19,
            1,
            (3 << 16) | 33,
            2,
            1,
            (5 << 16) | 54,
            1,
            3,
            0,
            2,
            (2 << 16) | 248,
            4,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ]
    }

    #[test]
    fn run_spirv_val_defaults_to_in_process() {
        let _guard = PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !vesuvite_shader::spirv_val::is_available_for("vulkan1.4") {
            return;
        }
        let valid_words = minimal_vulkan14_compute_spirv();
        let before = vesuvite_shader::spirv_val::stats_snapshot();
        run_spirv_val(None, &valid_words).expect("default spirv-val should validate");
        let delta = vesuvite_shader::spirv_val::stats_snapshot().delta_since(before);
        match vesuvite_shader::spirv_val::selected_backend_for("vulkan1.4") {
            vesuvite_shader::spirv_val::Backend::InProcess => {
                assert!(delta.in_process >= 1, "expected in_process >= 1, got {delta:?}");
                assert_eq!(delta.cli_explicit, 0, "unexpected cli_explicit: {delta:?}");
                assert_eq!(delta.cli_fallback, 0, "unexpected cli_fallback: {delta:?}");
            }
            vesuvite_shader::spirv_val::Backend::CliFallback => {
                assert!(delta.cli_fallback >= 1, "expected cli_fallback >= 1, got {delta:?}");
                assert_eq!(delta.cli_explicit, 0, "unexpected cli_explicit: {delta:?}");
                assert_eq!(delta.in_process, 0, "unexpected in_process: {delta:?}");
            }
        }
    }

    #[test]
    fn run_spirv_val_explicit_usr_bin_forces_cli() {
        let _guard = PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let bin = Path::new("/usr/bin/spirv-val");
        if !bin.is_file() {
            return;
        }
        let valid_words = minimal_vulkan14_compute_spirv();
        let before = vesuvite_shader::spirv_val::stats_snapshot();
        run_spirv_val(Some(bin), &valid_words).expect("explicit /usr/bin/spirv-val should validate");
        let delta = vesuvite_shader::spirv_val::stats_snapshot().delta_since(before);
        assert!(delta.cli_explicit >= 1, "expected cli_explicit >= 1, got {delta:?}");
        assert_eq!(delta.in_process, 0, "unexpected in_process: {delta:?}");
    }

    #[test]
    fn run_spirv_val_nonexistent_cli_returns_err() {
        let _guard = PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let valid_words = minimal_vulkan14_compute_spirv();
        let err = run_spirv_val(Some(Path::new("/nonexistent/spirv-val")), &valid_words)
            .expect_err("nonexistent spirv-val binary must fail");
        assert!(!err.is_empty());
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn strict_parser_accepts_clean_corpus_with_dual_identity_and_digests() {
        let s1 = synthetic_cs_container(0x1111_2222_3333_4444, true, &[0xbf81_0000], 1);
        let s2 = synthetic_cs_container(0x5555_6666_7777_8888, false, &[0xbf81_0000], 2);
        let data = corpus_bytes(&[&s1, &s2]);
        let parsed = parse_corpus_strict(&data).expect("valid strict corpus");
        assert_eq!(parsed.records.len(), 2);
        assert_eq!(parsed.report.records, 2);
        assert_eq!(parsed.report.unique, 2);
        assert_eq!(parsed.report.duplicates, 0);
        assert_eq!(parsed.report.malformed, 0);
        assert!(!parsed.report.truncated);
        assert!(!parsed.report.bad_magic);
        assert!(parsed.report.digest.starts_with("blake3:"));
        assert_eq!(parsed.report.sha256, sha256_hex(&data));
        assert_eq!(parsed.report.console_wave32, 1);
        assert_eq!(parsed.report.console_wave64, 1);
        assert_eq!(parsed.report.stage_counts.get("Cs"), Some(&2));
        assert_eq!(parsed.records[0].id.digest_le, 0x1111_2222_3333_4444);
        assert_eq!(parsed.records[0].console_wave, 32);
        assert_eq!(parsed.records[1].console_wave, 64);
        assert_ne!(parsed.records[0].id.title_be, parsed.records[1].id.title_be);
    }

    #[test]
    fn strict_parser_rejects_bad_magic_truncation_and_malformed_records() {
        let bad_magic = parse_corpus_strict(b"NOTMAGIC").expect_err("bad magic");
        assert!(bad_magic.bad_magic);

        let s1 = synthetic_cs_container(1, true, &[0xbf81_0000], 1);
        let mut trailing = corpus_bytes(&[&s1]);
        trailing.extend_from_slice(&[0xaa, 0xbb]);
        let rep = parse_corpus_strict(&trailing).expect_err("trailing bytes");
        assert!(rep.truncated);
        assert_eq!(rep.malformed, 1);
        assert_eq!(rep.unique, 1);

        let mut trunc_rec = corpus_bytes(&[&s1]);
        trunc_rec.extend_from_slice(&500u32.to_le_bytes());
        trunc_rec.extend_from_slice(&[1, 2, 3, 4]);
        let rep = parse_corpus_strict(&trunc_rec).expect_err("truncated record");
        assert!(rep.truncated);
        assert_eq!(rep.records, 2);
        assert_eq!(rep.malformed, 1);

        let zero_and_bad = corpus_bytes(&[&[], b"not-dxbc", &fake_container(7)]);
        let rep = parse_corpus_strict(&zero_and_bad).expect_err("malformed records");
        assert_eq!(rep.records, 3);
        assert_eq!(rep.malformed, 3);
        assert_eq!(rep.unique, 0);
    }

    #[test]
    fn strict_parser_rejects_duplicate_digest_le_and_duplicate_title_be() {
        let s1 = synthetic_cs_container(0xaaaa_bbbb_cccc_dddd, true, &[0xbf81_0000], 1);
        let s1_same_digest = synthetic_cs_container(0xaaaa_bbbb_cccc_dddd, false, &[0xbf81_0000], 2);
        assert_ne!(
            ShaderId::from_container_bytes(&s1).unwrap().title_be,
            ShaderId::from_container_bytes(&s1_same_digest).unwrap().title_be
        );
        let dup_le = corpus_bytes(&[&s1, &s1_same_digest]);
        let rep = parse_corpus_strict(&dup_le).expect_err("duplicate digest_le");
        assert_eq!(rep.records, 2);
        assert_eq!(rep.unique, 1);
        assert_eq!(rep.duplicates, 1);
        assert_eq!(rep.duplicate_digest_le, 1);
        assert_eq!(rep.duplicate_title_be, 0);

        let dup_both = corpus_bytes(&[&s1, &s1]);
        let rep = parse_corpus_strict(&dup_both).expect_err("duplicate title_be");
        assert_eq!(rep.records, 2);
        assert_eq!(rep.unique, 1);
        assert_eq!(rep.duplicates, 1);
        assert_eq!(rep.duplicate_digest_le, 1);
        assert_eq!(rep.duplicate_title_be, 1);
    }

    #[test]
    fn parity_env_guard_rejects_forbidden_vesuvite_var() {
        let cfg = test_config();
        let opts = ParityRunOptions { waves: vec![32], jobs: 1, stack_size: 4 << 20, ..ParityRunOptions::default() };
        let err = run_parity_corpus_with_env(&[], &cfg, &opts, &NoopInspector, |name| {
            (name == "VSV_SPIRV_VAL_CLI").then(|| "1".to_string())
        })
        .expect_err("forbidden env var must fail closed");
        assert!(err.contains("VSV_SPIRV_VAL_CLI"), "unexpected error: {err}");
    }

    #[test]
    fn worker_panic_and_missing_key_produce_accounted_faults() {
        let s1 = synthetic_cs_container(1, true, &[0xbf81_0000], 1);
        let s2 = synthetic_cs_container(2, true, &[0xbf81_0000], 2);
        let s3 = synthetic_cs_container(3, true, &[0xbf81_0000], 3);
        let data = corpus_bytes(&[&s1, &s2, &s3]);
        let parsed = parse_corpus_strict(&data).expect("parse");

        let pool = run_parity_pool(1, parsed.records.len(), 4 << 20, |index| {
            if index == 1 {
                panic!("injected worker crash");
            }
            let rec = parsed.records[index];
            (
                Observation {
                    key: ModuleKey { id: rec.id, wave: 32 },
                    stage: Some(rec.stage),
                    outcome: Outcome::Refused(RefusalInfo {
                        profile_id: "test-w32".into(),
                        variant: REFUSAL_VARIANT_UNSUPPORTED.into(),
                        reason: "synthetic".into(),
                        offset: 0,
                    }),
                    descriptor_issues: Vec::new(),
                    feature_issues: Vec::new(),
                },
                false,
            )
        });
        assert_eq!(pool.panics, 1);
        let (reconciled, transport) = reconcile_wave_results(&parsed.records, 32, "test-w32", pool);
        assert!(transport.iter().any(|i| i.code == "worker_channel_error"));
        assert_eq!(reconciled.len(), 3);
        assert!(matches!(reconciled[0].outcome, Outcome::Refused(_)));
        match &reconciled[1].outcome {
            Outcome::Faulted(info) => {
                assert_eq!(info.kind, FaultKind::WorkerLost);
                assert!(info.message.contains("injected worker crash"), "{}", info.message);
            }
            other => panic!("expected WorkerLost fault for crashed index 1, got {other:?}"),
        }
        assert!(matches!(reconciled[2].outcome, Outcome::Refused(_)));

        let empty_pool = ParityPoolResult {
            items: vec![(0, reconciled[0].clone())],
            panics: 0,
            spawn_errors: vec!["simulated EAGAIN".to_string()],
            channel_errors: Vec::new(),
        };
        let (lost, lost_transport) =
            reconcile_wave_results(&parsed.records, 32, "test-w32", empty_pool);
        assert!(lost_transport.iter().any(|i| i.code == "worker_spawn_failed"));
        assert_eq!(lost.len(), 3);
        assert!(matches!(lost[0].outcome, Outcome::Refused(_)));
        assert!(matches!(lost[1].outcome, Outcome::Faulted(FaultInfo { kind: FaultKind::WorkerLost, .. })));
        assert!(matches!(lost[2].outcome, Outcome::Faulted(FaultInfo { kind: FaultKind::WorkerLost, .. })));
    }

    #[test]
    fn parity_preflight_rejects_non_vulkan13_target_env() {
        for bad in ["vulkan1.4", "vulkan1.2", "", "vulkan1.3\0"] {
            let err = check_parity_validator_preflight(bad)
                .expect_err(&format!("expected preflight rejection for {bad:?}"));
            assert!(err.contains("vulkan1.3"), "unexpected error for {bad:?}: {err}");
        }

        let mut cfg = test_config();
        cfg.profiles[0].target_spirv_env = "vulkan1.4".into();
        let opts = ParityRunOptions { waves: vec![32], jobs: 1, stack_size: 4 << 20, ..ParityRunOptions::default() };
        let err = run_parity_corpus_with_env(&[], &cfg, &opts, &NoopInspector, |_| None)
            .expect_err("non-vulkan1.3 profile must fail closed");
        assert!(err.contains("vulkan1.3"), "unexpected error: {err}");
    }

    #[test]
    fn reconcile_records_spawn_duplicate_and_out_of_range_even_with_full_slots() {
        let s1 = synthetic_cs_container(1, true, &[0xbf81_0000], 1);
        let s2 = synthetic_cs_container(2, true, &[0xbf81_0000], 2);
        let s3 = synthetic_cs_container(3, true, &[0xbf81_0000], 3);
        let data = corpus_bytes(&[&s1, &s2, &s3]);
        let parsed = parse_corpus_strict(&data).expect("parse");
        let make_obs = |idx: usize| Observation {
            key: ModuleKey { id: parsed.records[idx].id, wave: 32 },
            stage: Some(parsed.records[idx].stage),
            outcome: Outcome::Refused(RefusalInfo {
                profile_id: "test-w32".into(),
                variant: REFUSAL_VARIANT_UNSUPPORTED.into(),
                reason: "synthetic".into(),
                offset: 0,
            }),
            descriptor_issues: Vec::new(),
            feature_issues: Vec::new(),
        };

        let spawn_pool = ParityPoolResult {
            items: vec![(0, make_obs(0)), (1, make_obs(1)), (2, make_obs(2))],
            panics: 0,
            spawn_errors: vec!["cannot spawn worker: EAGAIN".to_string()],
            channel_errors: Vec::new(),
        };
        let (obs_spawn, issues_spawn) =
            reconcile_wave_results(&parsed.records, 32, "test-w32", spawn_pool);
        assert_eq!(obs_spawn.len(), 3);
        assert!(obs_spawn.iter().all(|o| matches!(o.outcome, Outcome::Refused(_))));
        assert!(
            issues_spawn.iter().any(|i| i.code == "worker_spawn_failed"),
            "expected worker_spawn_failed, got {issues_spawn:?}"
        );

        let dup_pool = ParityPoolResult {
            items: vec![(0, make_obs(0)), (0, make_obs(0)), (1, make_obs(1)), (2, make_obs(2))],
            panics: 0,
            spawn_errors: Vec::new(),
            channel_errors: Vec::new(),
        };
        let (obs_dup, issues_dup) =
            reconcile_wave_results(&parsed.records, 32, "test-w32", dup_pool);
        assert_eq!(obs_dup.len(), 3);
        assert!(obs_dup.iter().all(|o| matches!(o.outcome, Outcome::Refused(_))));
        assert!(
            issues_dup.iter().any(|i| i.code == "duplicate_worker_result"),
            "expected duplicate_worker_result, got {issues_dup:?}"
        );

        let oob_pool = ParityPoolResult {
            items: vec![(0, make_obs(0)), (1, make_obs(1)), (2, make_obs(2)), (99, make_obs(0))],
            panics: 0,
            spawn_errors: Vec::new(),
            channel_errors: Vec::new(),
        };
        let (obs_oob, issues_oob) =
            reconcile_wave_results(&parsed.records, 32, "test-w32", oob_pool);
        assert_eq!(obs_oob.len(), 3);
        assert!(obs_oob.iter().all(|o| matches!(o.outcome, Outcome::Refused(_))));
        assert!(
            issues_oob.iter().any(|i| i.code == "out_of_range_worker_result"),
            "expected out_of_range_worker_result, got {issues_oob:?}"
        );
    }

    #[test]
    fn parity_runner_translates_validates_and_sorts_deterministically() {
        if check_parity_validator_preflight("vulkan1.3").is_err() {
            return;
        }
        struct PanicOnHashInspector(u64);
        impl ModuleInspector for PanicOnHashInspector {
            fn inspect_descriptor(&self, m: &BorrowedModule<'_>) -> DescriptorInspectResult {
                if m.key.id.digest_le == self.0 {
                    panic!("inspector panic test");
                }
                DescriptorInspectResult::default()
            }

            fn inspect_features(&self, _m: &BorrowedModule<'_>) -> Vec<Issue> {
                Vec::new()
            }
        }

        let s1 = synthetic_cs_container(0x0000_0000_0000_0001, true, &[0xbf81_0000], 11);
        let s2 = synthetic_cs_container(0x0000_0000_0000_0002, false, &[0xbf81_0000], 22);
        let data = corpus_bytes(&[&s1, &s2]);
        let parsed = parse_corpus_strict(&data).expect("parse");
        let cfg = test_config();
        let opts = ParityRunOptions { waves: vec![32, 64], jobs: 2, stack_size: 8 << 20, ..ParityRunOptions::default() };

        let res = run_parity_corpus_with_env(&parsed.records, &cfg, &opts, &NoopInspector, |_| None)
            .expect("parity run");
        assert!(res.transport_issues.is_empty(), "unexpected transport issues: {:?}", res.transport_issues);
        assert_eq!(res.observations.len(), 4);
        assert_eq!(res.validator_audit.len(), 2);
        for audit in &res.validator_audit {
            assert_eq!(audit.backend, "in_process");
            assert_eq!(audit.emitted, 2);
            assert_eq!(audit.in_process_delta, 2);
            assert_eq!(audit.cli_fallback_delta, 0);
            assert_eq!(audit.cli_explicit_delta, 0);
            assert_eq!(audit.failures, 0);
        }
        for obs in &res.observations {
            assert!(matches!(obs.outcome, Outcome::Emitted(_)), "unexpected outcome: {obs:?}");
        }
        assert!(res.observations.windows(2).all(|w| {
            (w[0].key.id.title_be, w[0].key.id.digest_le, w[0].key.wave)
                < (w[1].key.id.title_be, w[1].key.id.digest_le, w[1].key.wave)
        }));

        let panic_res = run_parity_corpus_with_env(
            &parsed.records,
            &cfg,
            &ParityRunOptions { waves: vec![32], jobs: 1, stack_size: 8 << 20, ..ParityRunOptions::default() },
            &PanicOnHashInspector(0x0000_0000_0000_0002),
            |_| None,
        )
        .expect("panic isolated");
        assert_eq!(panic_res.observations.len(), 2);
        let faulted = panic_res
            .observations
            .iter()
            .find(|o| o.key.id.digest_le == 0x0000_0000_0000_0002)
            .expect("panic obs");
        match &faulted.outcome {
            Outcome::Faulted(info) => {
                assert_eq!(info.kind, FaultKind::Panic);
                assert!(info.message.contains("inspector panic test"), "{}", info.message);
            }
            other => panic!("expected Panic fault, got {other:?}"),
        }
    }

    #[test]
    fn fallback_and_shader_error_classification_fail_closed() {
        let key = ModuleKey { id: ShaderId { title_be: 0x11, digest_le: 0x22 }, wave: 32 };
        let refused = translate_error_to_observation(
            key,
            HwStage::Ps,
            "linux-w32-v1",
            ShaderError::Unsupported { offset: 0x40, what: "ray_query" },
        );
        match refused.outcome {
            Outcome::Refused(info) => {
                assert_eq!(info.profile_id, "linux-w32-v1");
                assert_eq!(info.variant, "Unsupported");
                assert_eq!(info.reason, "ray_query");
                assert_eq!(info.offset, 0x40);
            }
            other => panic!("expected Refused, got {other:?}"),
        }

        let not_dxbc =
            translate_error_to_observation(key, HwStage::Cs, "linux-w32-v1", ShaderError::NotDxbc);
        assert!(matches!(
            not_dxbc.outcome,
            Outcome::Faulted(FaultInfo { kind: FaultKind::NotDxbc, .. })
        ));
        let malformed = translate_error_to_observation(
            key,
            HwStage::Cs,
            "linux-w32-v1",
            ShaderError::Malformed("bad part"),
        );
        assert!(matches!(
            malformed.outcome,
            Outcome::Faulted(FaultInfo { kind: FaultKind::Malformed, .. })
        ));
        let isa = translate_error_to_observation(
            key,
            HwStage::Cs,
            "linux-w32-v1",
            ShaderError::Isa { offset: 0x10, reason: "bad encoding" },
        );
        assert!(matches!(
            isa.outcome,
            Outcome::Faulted(FaultInfo { kind: FaultKind::Isa, offset: Some(0x10), .. })
        ));

        let profile = test_profile(32);
        let options = profile.spirv_options();
        let dummy_shader = vesuvite_shader::emit_spirv::SpirvShader {
            stage: HwStage::Ps,
            spirv: minimal_vulkan14_compute_spirv(),
            entry_point: "main",
            workgroup_size: None,
            required_subgroup_size: None,
            mesh_info: None,
            capabilities: vesuvite_shader::emit_spirv::SpirvCapabilities::default(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_bindings: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0, 0],
            constant_reads: Vec::new(),
            input_semantics: Vec::new(),
            output_semantics: Vec::new(),
            prim_output_semantics: Vec::new(),
            push_plan: None,
        };
        let form = vesuvite_shader::emit_spirv::SpirvForm {
            base: vesuvite_shader::emit_spirv::FormBase::Plain,
            local: vesuvite_shader::emit_spirv::LocalWaves::Off,
            lane_pairs: false,
            wave_wide: false,
            console_branches: false,
            stall_guard_off: false,
        };
        let emitted = AtomicU64::new(0);
        let val_fail = AtomicU64::new(0);
        let degraded = TranslatedSpirv {
            shader: dummy_shader.clone(),
            form,
            ps_quads: vesuvite_shader::emit_spirv::PsQuads::FellBack(ShaderError::Unsupported {
                offset: 8,
                what: "live quads",
            }),
            substitution: vesuvite_shader::emit_spirv::Substitution::None,
        };
        let obs = process_translated_module(
            key,
            HwStage::Ps,
            CompilerProvenance::V2,
            false,
            degraded,
            &profile,
            &options,
            &NoopInspector,
            &emitted,
            &val_fail,
        );
        assert_eq!(emitted.load(Ordering::Relaxed), 0);
        assert_eq!(val_fail.load(Ordering::Relaxed), 0);
        assert!(matches!(obs.outcome, Outcome::Faulted(FaultInfo { kind: FaultKind::Fallback, .. })));

        let sub_failed = TranslatedSpirv {
            shader: dummy_shader.clone(),
            form,
            ps_quads: vesuvite_shader::emit_spirv::PsQuads::Live,
            substitution: vesuvite_shader::emit_spirv::Substitution::Failed(ShaderError::Unsupported {
                offset: 12,
                what: "rt site",
            }),
        };
        let obs2 = process_translated_module(
            key,
            HwStage::Ps,
            CompilerProvenance::V2,
            false,
            sub_failed,
            &profile,
            &options,
            &NoopInspector,
            &emitted,
            &val_fail,
        );
        assert_eq!(emitted.load(Ordering::Relaxed), 0);
        assert_eq!(val_fail.load(Ordering::Relaxed), 0);
        assert!(matches!(obs2.outcome, Outcome::Faulted(FaultInfo { kind: FaultKind::Fallback, .. })));

        if check_parity_validator_preflight("vulkan1.3").is_ok() {
            let _guard = PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let mut bad_shader = dummy_shader;
            bad_shader.spirv = vec![0x0723_0203, 0x0001_0600, 0, 1, 0, 0x0001_0000];
            let bad = TranslatedSpirv {
                shader: bad_shader,
                form,
                ps_quads: vesuvite_shader::emit_spirv::PsQuads::Live,
                substitution: vesuvite_shader::emit_spirv::Substitution::None,
            };
            let obs3 = process_translated_module(
                key,
                HwStage::Ps,
                CompilerProvenance::V2,
                false,
                bad,
                &profile,
                &options,
                &NoopInspector,
                &emitted,
                &val_fail,
            );
            assert_eq!(emitted.load(Ordering::Relaxed), 1);
            assert_eq!(val_fail.load(Ordering::Relaxed), 1);
            assert!(matches!(
                obs3.outcome,
                Outcome::Faulted(FaultInfo { kind: FaultKind::SpirvValTool, .. })
            ));
        }
    }

    #[test]
    fn audit_corpus_detects_expectation_mismatches_and_duplicate_waves_rejected() {
        let s1 = synthetic_cs_container(1, true, &[0xbf81_0000], 1);
        let data = corpus_bytes(&[&s1]);
        let parsed = parse_corpus_strict(&data).expect("parse");
        let good_exp = CorpusExpectation {
            sha256: parsed.report.sha256.clone(),
            byte_len: parsed.report.byte_len,
            unique_shaders: 1,
            stage_counts: BTreeMap::from([("Cs".to_string(), 1)]),
            console_wave32: 1,
            console_wave64: 0,
        };
        assert!(parsed.verify_expectation(&good_exp).is_empty());

        let bad_exp = CorpusExpectation {
            sha256: "f".repeat(64),
            byte_len: parsed.report.byte_len + 1,
            unique_shaders: 2,
            stage_counts: BTreeMap::from([("Ps".to_string(), 2)]),
            console_wave32: 0,
            console_wave64: 2,
        };
        let issues = parsed.verify_expectation(&bad_exp);
        let codes: HashSet<&str> = issues.iter().map(|i| i.code.as_str()).collect();
        assert!(codes.contains("corpus_byte_len_mismatch"));
        assert!(codes.contains("corpus_sha256_mismatch"));
        assert!(codes.contains("corpus_unique_mismatch"));
        assert!(codes.contains("corpus_stage_counts_mismatch"));
        assert!(codes.contains("corpus_console_wave32_mismatch"));
        assert!(codes.contains("corpus_console_wave64_mismatch"));

        let cfg = test_config();
        let dup_opts = ParityRunOptions { waves: vec![32, 32], jobs: 1, stack_size: 4 << 20, ..ParityRunOptions::default() };
        let err = run_parity_corpus_with_env(&[], &cfg, &dup_opts, &NoopInspector, |_| None)
            .expect_err("duplicate wave must fail");
        assert!(err.contains("duplicate host wave"), "{err}");

        let mut bad_qc_cfg = test_config();
        bad_qc_cfg.profiles[0].shader_quad_control = true;
        bad_qc_cfg.profiles[0].shader_maximal_reconvergence = false;
        let single_opts = ParityRunOptions { waves: vec![32], jobs: 1, stack_size: 4 << 20, ..ParityRunOptions::default() };
        let qc_err = run_parity_corpus_with_env(&[], &bad_qc_cfg, &single_opts, &NoopInspector, |_| None)
            .expect_err("shader_quad_control without shader_maximal_reconvergence must fail");
        assert!(qc_err.contains("shader_quad_control=true requires shader_maximal_reconvergence=true"), "{qc_err}");
    }

    fn only(ids: &[u64], limit: Option<usize>) -> PartialSelection {
        PartialSelection { limit, only: ids.to_vec(), ..PartialSelection::default() }
    }

    fn only_blake3(ids: &[u64]) -> PartialSelection {
        PartialSelection { only_blake3: ids.to_vec(), ..PartialSelection::default() }
    }

    #[test]
    fn select_corpus_records_matches_title_or_digest_and_fails_closed_on_missing() {
        let s1 = synthetic_cs_container(0x1111_2222_3333_4444, true, &[0xbf81_0000], 1);
        let s2 = synthetic_cs_container(0x5555_6666_7777_8888, true, &[0xbf81_0000], 2);
        let s3 = synthetic_cs_container(0x9999_aaaa_bbbb_cccc, true, &[0xbf81_0000], 3);
        let data = corpus_bytes(&[&s1, &s2, &s3]);
        let parsed = parse_corpus_strict(&data).expect("parse");
        let r0 = parsed.records[0];
        let r1 = parsed.records[1];
        let r2 = parsed.records[2];

        let by_both = select_corpus_records(&parsed.records, &only(&[r0.id.title_be, r2.id.digest_le], None))
            .expect("select by title_be and digest_le");
        assert_eq!(by_both.len(), 2);
        assert_eq!(by_both[0].id, r0.id);
        assert_eq!(by_both[1].id, r2.id);

        let limited = select_corpus_records(&parsed.records, &only(&[], Some(2))).expect("limit 2");
        assert_eq!(limited.len(), 2);
        assert_eq!(limited[0].id, r0.id);
        assert_eq!(limited[1].id, r1.id);

        let combo = select_corpus_records(&parsed.records, &only(&[r0.id.title_be, r2.id.digest_le], Some(1)))
            .expect("only + limit");
        assert_eq!(combo.len(), 1);
        assert_eq!(combo[0].id, r0.id);

        let missing = select_corpus_records(&parsed.records, &only(&[0xdead_beef_cafe_babe], None))
            .expect_err("missing hash must fail closed");
        assert!(missing.contains("deadbeefcafebabe"), "{missing}");
    }

    fn colliding_corpus() -> (Vec<u8>, u64) {
        let s1 = synthetic_cs_container(0x1111_2222_3333_4444, true, &[0xbf81_0000], 1);
        let blake3_of_s1 = ShaderId::from_container_bytes(&s1).expect("id").title_be;
        let s2 = synthetic_cs_container(blake3_of_s1, false, &[0xbf81_0000], 2);
        (corpus_bytes(&[&s1, &s2]), blake3_of_s1)
    }

    #[test]
    fn blake3_selection_ignores_embedded_digest() {
        let (data, key) = colliding_corpus();
        let parsed = parse_corpus_strict(&data).expect("parse");
        let (r0, r1) = (parsed.records[0], parsed.records[1]);
        assert_eq!(r0.id.title_be, key);
        assert_eq!(r1.id.digest_le, key, "second record embeds the first record's BLAKE3 id");
        assert_ne!(r1.id.title_be, key);

        let by_only = select_corpus_records(&parsed.records, &only(&[key], None)).expect("--only");
        assert_eq!(by_only.iter().map(|r| r.id).collect::<Vec<_>>(), vec![r0.id, r1.id]);

        let by_blake3 = select_corpus_records(&parsed.records, &only_blake3(&[key])).expect("--only-blake3");
        assert_eq!(by_blake3.iter().map(|r| r.id).collect::<Vec<_>>(), vec![r0.id]);

        let digest_only = select_corpus_records(&parsed.records, &only_blake3(&[r0.id.digest_le]))
            .expect_err("an embedded digest is not a BLAKE3 id");
        assert!(digest_only.contains("--only-blake3"), "{digest_only}");
    }

    #[test]
    fn missing_blake3_key_fails() {
        let (data, key) = colliding_corpus();
        let parsed = parse_corpus_strict(&data).expect("parse");
        let err = select_corpus_records(&parsed.records, &only_blake3(&[key, 0xdead_beef_cafe_babe]))
            .expect_err("every selected BLAKE3 id must exist");
        assert!(err.contains("deadbeefcafebabe"), "{err}");
        assert!(!err.contains(&parity::format_hex64(key)), "{err}");
        let both = PartialSelection { only: vec![key], only_blake3: vec![key], ..PartialSelection::default() };
        assert!(select_corpus_records(&parsed.records, &both).is_err());
    }

    #[test]
    fn blake3_selection_runs_both_widths() {
        if check_parity_validator_preflight("vulkan1.3").is_err() {
            return;
        }
        let (data, key) = colliding_corpus();
        let parsed = parse_corpus_strict(&data).expect("parse");
        let selected = select_corpus_records(&parsed.records, &only_blake3(&[key])).expect("select");
        let res = run_parity_corpus_with_env(
            &selected,
            &test_config(),
            &ParityRunOptions { waves: vec![32, 64], jobs: 1, stack_size: 8 << 20, ..ParityRunOptions::default() },
            &NoopInspector,
            |_| None,
        )
        .expect("parity run");
        let keys: Vec<(u64, u32)> = res.observations.iter().map(|o| (o.key.id.title_be, o.key.wave)).collect();
        assert_eq!(keys, vec![(key, 32), (key, 64)]);
        assert_all_emitted_v2(&res, 1);
    }

    /// The supported `s_endpgm` fixture emits validated V2 on every width: never refused or faulted.
    fn assert_all_emitted_v2(res: &ParityRunResult, per_wave: u64) {
        for obs in &res.observations {
            match &obs.outcome {
                Outcome::Emitted(facts) => assert_eq!(facts.compiler, CompilerProvenance::V2, "{obs:?}"),
                other => panic!("expected an emitted v2 module, got {other:?}"),
            }
        }
        assert!(verify_compiler_provenance(&res.observations, CompilerProvenance::V2).is_empty());
        let waves: Vec<u32> = res.validator_audit.iter().map(|a| a.wave).collect();
        assert_eq!(waves, vec![32, 64]);
        for audit in &res.validator_audit {
            assert_eq!((audit.emitted, audit.in_process_delta, audit.failures), (per_wave, per_wave, 0), "{audit:?}");
        }
        let validated: u64 = res.validator_audit.iter().map(|a| a.in_process_delta).sum();
        assert_eq!(validated, 2 * per_wave, "validated emission on both widths");
    }

    #[test]
    fn v2_parity_run_records_v2_provenance() {
        if check_parity_validator_preflight("vulkan1.3").is_err() {
            return;
        }
        let (data, _) = colliding_corpus();
        let parsed = parse_corpus_strict(&data).expect("parse");
        let res = run_parity_corpus_with_env(
            &parsed.records,
            &test_config(),
            &ParityRunOptions {
                waves: vec![32, 64],
                jobs: 1,
                stack_size: 8 << 20,
                compiler: CompilerProvenance::V2,
                float_contract: FloatContract::Exact,
                robust_ssbo_loads: false,
                profile_overrides: ProfileOverrides::default(),
                collect_digests: false,
                pass_profile: false,
            },
            &NoopInspector,
            |_| None,
        )
        .expect("parity run");
        assert_eq!(res.observations.len(), 4);
        assert_all_emitted_v2(&res, 2);
    }

    #[test]
    fn float_contract_flag_values_round_trip_and_reach_the_v2_translation_options() {
        assert_eq!(SpirvOptions::default().float_contract, FloatContract::Exact);
        assert_eq!(ParityRunOptions::default().float_contract, FloatContract::Exact);
        for contract in [FloatContract::Exact, FloatContract::NvObservation] {
            assert_eq!(parse_float_contract("--float-contract", float_contract_label(contract)), Ok(contract));
            let base = SpirvOptions { float_contract: contract, ..base_options() };
            let options = selected_options(base, CompilerProvenance::V2, 32).expect("options");
            assert_eq!(options.float_contract, contract);
            assert_eq!(vesuvite_shader::v2_options(&options).expect("v2 options").float, contract);
        }
        assert!(parse_float_contract("--float-contract", "Exact").unwrap_err().contains("exact or nv-observation"));
    }

    #[test]
    fn robust_ssbo_loads_plumbs_outside_profile_bits() {
        assert!(!SpirvOptions::default().robust_ssbo_loads);
        assert!(!ParityRunOptions::default().robust_ssbo_loads);
        assert_eq!(parse_robust_ssbo_loads("--robust-ssbo-loads", "on"), Ok(true));
        assert_eq!(parse_robust_ssbo_loads("--robust-ssbo-loads", "off"), Ok(false));
        assert!(parse_robust_ssbo_loads("--robust-ssbo-loads", "yes").is_err());
        assert_eq!(robust_ssbo_loads_label(true), "on");
        assert_eq!(robust_ssbo_loads_label(false), "off");

        let cfg = test_config();
        let profile = cfg.profile_for_wave(P07_HOST_WAVE).expect("w32 profile");
        for robust in [false, true] {
            let opts = p07_options(profile, CompilerProvenance::V2, FloatContract::Exact, robust).expect("p07");
            let v2 = vesuvite_shader::v2_options(&opts).expect("v2 options");
            assert_eq!(v2.target.profile.bits(), P07_PROFILE_BITS);
            assert_eq!(v2.robust_ssbo_loads, robust);
        }
    }

    #[test]
    fn selected_provenance_rejects_missing_or_mismatched_identity() {
        let _guard = PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let s1 = synthetic_cs_container(0x1111_2222_3333_4444, true, &[0xbf81_0000], 1);
        let opts = selected_options(base_options(), CompilerProvenance::V2, 32).expect("opts");
        assert_eq!(opts.compiler, CompilerProvenance::V2);
        assert_eq!(opts.host_wave, Some(Width::W32));
        assert_eq!(selected_options(base_options(), CompilerProvenance::V2, 64).unwrap().host_wave, Some(Width::W64));
        assert!(selected_options(base_options(), CompilerProvenance::V2, 16).is_err());
        let mut anonymous = translate_selected_with(&s1, &opts, Validation::Required).expect("v2 translates the synthetic container");
        assert_eq!(check_selected_provenance(&anonymous, CompilerProvenance::V2, FloatContract::Exact, false), Ok(()));
        anonymous.translation_identity = None;
        let err = check_selected_provenance(&anonymous, CompilerProvenance::V2, FloatContract::Exact, false).unwrap_err();
        assert!(err.contains("lacks a v2 translation identity"), "{err}");

        for float in [FloatContract::Exact, FloatContract::NvObservation] {
            for robust in [false, true] {
                let v2_opts = selected_options(
                    SpirvOptions { float_contract: float, robust_ssbo_loads: robust, ..base_options() },
                    CompilerProvenance::V2,
                    32,
                )
                .expect("v2 opts");
                let v2 = translate_selected_with(&s1, &v2_opts, Validation::Required).expect("v2 translates");
                assert_eq!(check_selected_provenance(&v2, CompilerProvenance::V2, float, robust), Ok(()));
                let robust_err = check_selected_provenance(&v2, CompilerProvenance::V2, float, !robust).unwrap_err();
                assert!(robust_err.contains("robust-ssbo-loads"), "{robust_err}");
                let other_float = match float {
                    FloatContract::Exact => FloatContract::NvObservation,
                    FloatContract::NvObservation => FloatContract::Exact,
                };
                let float_err = check_selected_provenance(&v2, CompilerProvenance::V2, other_float, robust).unwrap_err();
                assert!(float_err.contains("float-contract"), "{float_err}");
            }
        }

        let corpus = Corpus { shaders: vec![(0x1111_2222_3333_4444, s1.as_slice())], duplicates: 0, unparsable: 0 };
        let run_opts = RunOptions {
            waves: vec![32],
            jobs: 1,
            val_mode: ValMode::None,
            spirv_val: None,
            compiler: CompilerProvenance::V2,
            float_contract: FloatContract::NvObservation,
            robust_ssbo_loads: true,
            profile_overrides: ProfileOverrides::default(),
            wave_profiles: BTreeMap::new(),
            collect_digests: false,
            pass_profile: false,
        };
        let ok = run_with(&corpus, &run_opts, None, |c, o| translate_selected_with(c, o, Validation::Required))
            .expect("matching v2 provenance must succeed");
        assert_eq!(ok.manifest.rows.len(), 1);

        let err = run_with(&corpus, &run_opts, None, |c, o| {
            let mut sel = translate_selected_with(c, o, Validation::Required)?;
            sel.translation_identity.as_mut().expect("v2 identity").options.robust_ssbo_loads = false;
            Ok(sel)
        })
        .err()
        .expect("robust-ssbo-loads mismatch must abort run with Err");
        assert!(err.contains("provenance mismatch") && err.contains("robust-ssbo-loads"), "{err}");

        let err = run_with(&corpus, &run_opts, None, |c, o| {
            let mut sel = translate_selected_with(c, o, Validation::Required)?;
            sel.translation_identity.as_mut().expect("v2 identity").options.float = FloatContract::Exact;
            Ok(sel)
        })
        .err()
        .expect("float-contract mismatch must abort run with Err");
        assert!(err.contains("provenance mismatch") && err.contains("float-contract"), "{err}");

        let err = run_with(&corpus, &run_opts, None, |c, o| {
            let mut sel = translate_selected_with(c, o, Validation::Required)?;
            sel.translation_identity = None;
            Ok(sel)
        })
        .err()
        .expect("missing translation identity must abort run with Err");
        assert!(err.contains("provenance mismatch") && err.contains("lacks a v2 translation identity"), "{err}");

        let key = ModuleKey { id: ShaderId { title_be: 1, digest_le: 2 }, wave: 32 };
        let refused = SelectError {
            compiler: CompilerProvenance::V2,
            error: SelectFailure::Refused {
                phase: vesuvite_shader::v2::contracts::Phase::Lift,
                offset: Some(0x40),
                obligation: "test obligation",
            },
        };
        let obs = select_error_to_observation(key, HwStage::Cs, "p", CompilerProvenance::V2, refused);
        match obs.outcome {
            Outcome::Refused(info) => {
                assert_eq!(info.reason, "test obligation");
                assert_eq!(info.offset, 0x40);
                assert!(info.variant.starts_with("V2Refused:"));
            }
            other => panic!("expected refusal, got {other:?}"),
        }
        let invalid = SelectError { compiler: CompilerProvenance::V2, error: SelectFailure::Invalid("bad".into()) };
        let obs = select_error_to_observation(key, HwStage::Cs, "p", CompilerProvenance::V2, invalid);
        assert!(matches!(obs.outcome, Outcome::Faulted(FaultInfo { kind: FaultKind::V2Rejected, .. })));
    }

    #[test]
    fn digest_output_is_byte_identical_across_jobs_1_and_jobs_12_with_explicit_refusals() {
        let _guard = PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let refused_v2_hash = 0xaaaa_0000_0000_0001u64;
        let refused_unsup_hash = 0xaaaa_0000_0000_0002u64;
        let mut blobs: Vec<(u64, Vec<u8>)> = (0u64..8)
            .map(|i| {
                let hash = 0x1000_0000_0000_0000 + (7 - i) * 0x1111;
                (hash, synthetic_cs_container(hash, i % 2 == 0, &[0xbf81_0000], (i as u32) + 1))
            })
            .collect();
        blobs.push((refused_v2_hash, synthetic_cs_container(refused_v2_hash, true, &[0xbf81_0000], 101)));
        blobs.push((refused_unsup_hash, synthetic_cs_container(refused_unsup_hash, false, &[0xbf81_0000], 102)));

        let corpus = Corpus {
            shaders: blobs.iter().map(|(h, b)| (*h, b.as_slice())).collect(),
            duplicates: 0,
            unparsable: 0,
        };
        let expected_hashes: Vec<u64> = corpus.shaders.iter().map(|&(h, _)| h).collect();

        let run_jobs = |jobs: usize| -> crate::digest::DigestTable {
            let opts = RunOptions {
                waves: vec![32, 64],
                jobs,
                val_mode: ValMode::None,
                spirv_val: None,
                compiler: CompilerProvenance::V2,
                float_contract: FloatContract::Exact,
                robust_ssbo_loads: false,
                profile_overrides: ProfileOverrides::default(),
                wave_profiles: BTreeMap::new(),
                collect_digests: true,
                pass_profile: false,
            };
            let res = run_with(&corpus, &opts, None, |container, o| {
                let hash = u64::from_le_bytes(container[4..12].try_into().expect("8 bytes"));
                if hash == refused_v2_hash {
                    return Err(SelectError {
                        compiler: CompilerProvenance::V2,
                        error: SelectFailure::Refused {
                            phase: vesuvite_shader::v2::contracts::Phase::Wave,
                            offset: Some(0x20),
                            obligation: "test refusal obligation",
                        },
                    });
                }
                if hash == refused_unsup_hash {
                    return Err(SelectError {
                        compiler: CompilerProvenance::V2,
                        error: SelectFailure::Input(ShaderError::Unsupported { offset: 0x10, what: "ray_query" }),
                    });
                }
                translate_selected_with(container, o, Validation::Required)
            })
            .expect("run_with must succeed");
            crate::digest::DigestTable::from_rows_for_coverage(res.digest_rows, &expected_hashes, &opts.waves)
                .expect("complete coverage")
        };

        let t1 = run_jobs(1);
        let t12 = run_jobs(12);
        let dir = std::env::temp_dir().join(format!("vesuvite-cg-run-digest-{}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("clean dir");
        }
        std::fs::create_dir_all(&dir).expect("mkdir");
        let p1 = dir.join("jobs1.tsv");
        let p12 = dir.join("jobs12.tsv");
        t1.write_tsv_atomic(&p1).expect("write jobs1");
        t12.write_tsv_atomic(&p12).expect("write jobs12");

        let b1 = std::fs::read(&p1).expect("read jobs1");
        let b12 = std::fs::read(&p12).expect("read jobs12");
        assert_eq!(b1, b12, "--jobs 1 and --jobs 12 must produce byte-identical TSV output");

        let cmp = crate::digest::compare_tsv_files(&p1, &p12).expect("exact digest match");
        assert!(cmp.is_exact_match());
        assert_eq!((cmp.left_rows, cmp.left_ok, cmp.left_refused, cmp.left_errors), (20, 16, 4, 0));

        let ref_v2_rows: Vec<_> = t1.rows().iter().filter(|r| r.hash == refused_v2_hash).collect();
        assert_eq!(ref_v2_rows.len(), 2);
        for row in ref_v2_rows {
            assert_eq!(row.status, "REFUSED:Wave:test refusal obligation");
            assert_eq!(row.digest, "-");
        }
        let ref_unsup_rows: Vec<_> = t1.rows().iter().filter(|r| r.hash == refused_unsup_hash).collect();
        assert_eq!(ref_unsup_rows.len(), 2);
        for row in ref_unsup_rows {
            assert_eq!(row.status, "REFUSED:Unsupported:ray_query");
            assert_eq!(row.digest, "-");
        }

        let sample_opts = selected_options(base_options(), CompilerProvenance::V2, 32).expect("opts");
        let sample_sel = translate_selected_with(&blobs[0].1, &sample_opts, Validation::Required).expect("translate");
        let expected_blake3 = crate::digest::hash_spirv_words(&sample_sel.translated.shader.spirv);
        let sample_row = t1.rows().iter().find(|r| r.hash == blobs[0].0 && r.wave == 32).expect("sample row");
        assert_eq!(sample_row.status, "OK");
        assert_eq!(sample_row.digest, expected_blake3);

        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn parity_run_collects_byte_identical_digests_across_jobs_1_and_jobs_12() {
        if check_parity_validator_preflight("vulkan1.3").is_err() {
            return;
        }
        let blobs: Vec<Vec<u8>> = (1u64..=6)
            .map(|i| synthetic_cs_container(0x2000_0000_0000_0000 + (7 - i) * 0x333, i % 2 == 0, &[0xbf81_0000], i as u32))
            .collect();
        let refs: Vec<&[u8]> = blobs.iter().map(Vec::as_slice).collect();
        let data = corpus_bytes(&refs);
        let parsed = parse_corpus_strict(&data).expect("parse");
        let cfg = test_config();
        let expected_hashes: Vec<u64> = parsed.records.iter().map(|r| r.id.digest_le).collect();

        let run_parity = |jobs: usize| -> String {
            let opts = ParityRunOptions {
                waves: vec![32, 64],
                jobs,
                stack_size: 8 << 20,
                collect_digests: true,
                ..ParityRunOptions::default()
            };
            let res = run_parity_corpus_with_env(&parsed.records, &cfg, &opts, &NoopInspector, |_| None)
                .expect("parity run");
            let table = crate::digest::DigestTable::from_rows_for_coverage(res.digest_rows, &expected_hashes, &opts.waves)
                .expect("complete parity digest coverage");
            table.render_tsv().expect("render")
        };

        let tsv1 = run_parity(1);
        let tsv12 = run_parity(12);
        assert_eq!(tsv1, tsv12, "parity digest TSV must be byte-identical across --jobs 1 and --jobs 12");
        let cmp = crate::digest::compare_tsv_str(&tsv1, &tsv12).expect("parity digest compare");
        assert_eq!((cmp.left_rows, cmp.left_ok, cmp.left_refused, cmp.left_errors), (12, 12, 0, 0));
    }

    fn override_options(profile: crate::parity::CliProfile, aco: bool, wave: u32) -> SpirvOptions {
        let base = ProfileOverrides::from_cli(profile, aco).apply(base_options());
        selected_options(base, CompilerProvenance::V2, wave).expect("override opts")
    }

    #[test]
    fn selected_options_provenance_fails_closed_on_each_profile_override() {
        use crate::parity::CliProfile;
        let _guard = PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let s1 = synthetic_cs_container(0x5555_6666_7777_8888, true, &[0xbf81_0000], 7);
        let opts = override_options(CliProfile::P3f, true, 32);
        assert!(opts.native_half && opts.ftz32 && opts.preserve32 && opts.float_controls_32_only && opts.host_isa_rdna2_aco);
        let sel = translate_selected_with(&s1, &opts, Validation::Skip).expect("v2 translates under 3f + aco");
        assert_eq!(check_selected_options_provenance(&sel, &opts), Ok(()));

        let flips: [(&str, fn(&mut SpirvOptions)); 5] = [
            ("native-half", |o| o.native_half = !o.native_half),
            ("ftz32", |o| o.ftz32 = !o.ftz32),
            ("preserve32", |o| o.preserve32 = !o.preserve32),
            ("float-controls-32-only", |o| o.float_controls_32_only = !o.float_controls_32_only),
            ("host-isa-rdna2-aco", |o| o.host_isa_rdna2_aco = !o.host_isa_rdna2_aco),
        ];
        for (name, flip) in flips {
            let mut expected = opts;
            flip(&mut expected);
            let err = check_selected_options_provenance(&sel, &expected).unwrap_err();
            assert!(err.contains(name), "{name}: {err}");
        }

        let base_sel = translate_selected_with(&s1, &override_options(CliProfile::P00, false, 32), Validation::Skip).expect("v2 translates bare");
        let err = check_selected_options_provenance(&base_sel, &opts).unwrap_err();
        assert!(err.contains("native-half"), "{err}");
        let err = check_selected_options_provenance(&sel, &SpirvOptions { robust_ssbo_loads: true, ..opts }).unwrap_err();
        assert!(err.contains("robust-ssbo-loads"), "{err}");
        let mut anonymous = sel;
        anonymous.translation_identity = None;
        let err = check_selected_options_provenance(&anonymous, &opts).unwrap_err();
        assert!(err.contains("lacks a v2 translation identity"), "{err}");

        let corpus = Corpus { shaders: vec![(0x5555_6666_7777_8888, s1.as_slice())], duplicates: 0, unparsable: 0 };
        let run_opts = RunOptions {
            waves: vec![32],
            jobs: 1,
            val_mode: ValMode::None,
            spirv_val: None,
            compiler: CompilerProvenance::V2,
            float_contract: FloatContract::Exact,
            robust_ssbo_loads: false,
            profile_overrides: ProfileOverrides::from_cli(CliProfile::P3f, true),
            wave_profiles: BTreeMap::new(),
            collect_digests: false,
            pass_profile: false,
        };
        run_with(&corpus, &run_opts, None, |c, o| translate_selected_with(c, o, Validation::Skip)).expect("overrides reach the translation");
        let err = run_with(&corpus, &run_opts, None, |c, o| {
            let mut sel = translate_selected_with(c, o, Validation::Skip)?;
            sel.translation_identity.as_mut().expect("v2 identity").options.target.host_isa_rdna2_aco = false;
            Ok(sel)
        })
        .err()
        .expect("host-isa mismatch must abort the run");
        assert!(err.contains("provenance mismatch") && err.contains("host-isa-rdna2-aco"), "{err}");
    }

    fn census_opts(jobs: usize, overrides: ProfileOverrides) -> HelperCensusOptions {
        HelperCensusOptions {
            waves: vec![32, 64],
            jobs,
            compiler: CompilerProvenance::V2,
            float_contract: FloatContract::Exact,
            robust_ssbo_loads: false,
            profile_overrides: overrides,
            wave_profiles: BTreeMap::new(),
        }
    }

    fn without_elapsed(mut report: HelperCensusReport) -> HelperCensusReport {
        for w in &mut report.waves {
            w.elapsed_ms = 0;
        }
        report
    }

    #[test]
    fn helper_census_is_jobs_invariant_counts_outcomes_and_honors_overrides() {
        use crate::parity::CliProfile;
        let _guard = PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (refused_hash, unsupported_hash, invalid_hash, panic_hash) =
            (0xbbbb_0000_0000_0001u64, 0xbbbb_0000_0000_0002u64, 0xbbbb_0000_0000_0003u64, 0xbbbb_0000_0000_0004u64);
        let mut blobs: Vec<(u64, Vec<u8>)> = (0u64..8)
            .map(|i| {
                let hash = 0x2000_0000_0000_0000 + i * 0x1111;
                (hash, synthetic_cs_container(hash, i % 2 == 0, &[0xbf81_0000], (i as u32) + 1))
            })
            .collect();
        for (n, h) in [refused_hash, unsupported_hash, invalid_hash, panic_hash].into_iter().enumerate() {
            blobs.push((h, synthetic_cs_container(h, true, &[0xbf81_0000], 200 + n as u32)));
        }
        let corpus = Corpus { shaders: blobs.iter().map(|(h, b)| (*h, b.as_slice())).collect(), duplicates: 0, unparsable: 0 };
        let hash_of = |c: &[u8]| u64::from_le_bytes(c[4..12].try_into().expect("8 bytes"));

        for overrides in [ProfileOverrides::default(), ProfileOverrides::from_cli(CliProfile::P0f, false), ProfileOverrides::from_cli(CliProfile::P3f, true)] {
            let wrong_options = AtomicUsize::new(0);
            let run = |jobs: usize| {
                run_helper_census_with(&corpus, &census_opts(jobs, overrides), |c, o| {
                    if overrides.apply(*o) != *o {
                        wrong_options.fetch_add(1, Ordering::Relaxed);
                    }
                    let fail = |error| -> Result<Selected, SelectError> { Err(SelectError { compiler: CompilerProvenance::V2, error }) };
                    match hash_of(c) {
                        h if h == refused_hash => fail(SelectFailure::Refused {
                            phase: vesuvite_shader::v2::contracts::Phase::Wave,
                            offset: Some(0x20),
                            obligation: "census refusal",
                        }),
                        h if h == unsupported_hash => fail(SelectFailure::Input(ShaderError::Unsupported { offset: 0x10, what: "ray_query" })),
                        h if h == invalid_hash => fail(SelectFailure::Invalid("census invalid".into())),
                        h if h == panic_hash => panic!("census worker panic"),
                        _ => translate_selected_with(c, o, Validation::Skip),
                    }
                })
                .expect("census succeeds")
            };
            let r1 = without_elapsed(run(1));
            let r4 = without_elapsed(run(4));
            assert_eq!(r1, r4, "--jobs 1 and --jobs 4 census must match for {overrides:?}");
            assert_eq!(wrong_options.load(Ordering::Relaxed), 0, "every translation must see {overrides:?}");
            assert_eq!(r1.waves.iter().map(|w| w.wave).collect::<Vec<_>>(), vec![32, 64]);
            for w in &r1.waves {
                assert_eq!((w.translated, w.refused, w.faulted, w.panics), (8, 2, 2, 1), "wave {}", w.wave);
                assert_eq!(w.wave_models.values().sum::<u64>(), 8);
                assert_eq!(w.fp32_modes.values().sum::<u64>(), 8);
                assert!(w.spirv_words > 0 && w.spirv_insns > 0);
            }
        }

        let clean = Corpus { shaders: corpus.shaders[..8].to_vec(), duplicates: 0, unparsable: 0 };
        let overrides = ProfileOverrides::from_cli(CliProfile::P3f, true);
        let p1 = without_elapsed(run_helper_census(&clean, &census_opts(1, overrides)).expect("production census jobs 1"));
        let p4 = without_elapsed(run_helper_census(&clean, &census_opts(4, overrides)).expect("production census jobs 4"));
        assert_eq!(p1, p4);
        for w in &p1.waves {
            assert_eq!((w.translated, w.refused, w.faulted, w.panics), (8, 0, 0, 0), "wave {}", w.wave);
        }

        let err = run_helper_census_with(&clean, &census_opts(4, overrides), |c, o| {
            let mut sel = translate_selected_with(c, o, Validation::Skip)?;
            if hash_of(c) != clean.shaders[0].0 {
                sel.translation_identity.as_mut().expect("v2 identity").options.target.float_controls_32_only = false;
            }
            Ok(sel)
        })
        .expect_err("provenance mismatch must abort the census");
        let lowest = clean.shaders[1].0;
        assert!(err.contains("provenance mismatch") && err.contains("float-controls-32-only") && err.contains(&format!("{lowest:016x}")), "{err}");
    }

    #[test]
    fn census_labels_cover_every_model_and_mode() {
        let models = [
            (WaveModel::Native(Width::W32), "Native(W32)"),
            (WaveModel::Native(Width::W64), "Native(W64)"),
            (WaveModel::WidthIndependent, "WidthIndependent"),
            (WaveModel::IndependentHalves, "IndependentHalves"),
            (WaveModel::LanePairs, "LanePairs"),
            (WaveModel::SplitExchange, "SplitExchange"),
            (WaveModel::LowHalfLaunched, "LowHalfLaunched"),
            (WaveModel::Threads, "Threads"),
        ];
        for (m, label) in models {
            assert_eq!(wave_model_label(m), label);
        }
        for (m, label) in [
            (EntryFp32Mode::Unconstrained, "Unconstrained"),
            (EntryFp32Mode::FlushToZero, "FlushToZero"),
            (EntryFp32Mode::Preserve, "Preserve"),
        ] {
            assert_eq!(fp32_mode_label(m), label);
        }
    }

    #[test]
    fn latency_summary_percentiles_and_top_slowest_are_deterministic() {
        assert!(LatencySummary::from_timings(&[]).is_none());
        assert!(format_latency_report(&[], 15).is_none());

        let timings: Vec<ShaderTiming> = (1u64..=100)
            .rev()
            .map(|i| ShaderTiming {
                title_be: 0x1000 + i,
                stage: if i % 2 == 0 { HwStage::Ps } else { HwStage::Cs },
                spirv_bytes: (i as usize) * 1024,
                elapsed_us: i * 1000,
            })
            .collect();
        let s = LatencySummary::from_timings(&timings).expect("summary");
        assert_eq!(s.count, 100);
        assert_eq!((s.p50_ms, s.p90_ms, s.p95_ms, s.p99_ms, s.max_ms), (50.0, 90.0, 95.0, 99.0, 100.0));
        assert!((s.mean_ms - 50.5).abs() < 1e-9);
        assert_eq!(
            s.format_line(),
            "latency (n=100): p50=50.00ms p90=90.00ms p95=95.00ms p99=99.00ms max=100.00ms mean=50.50ms"
        );

        let top3 = top_slowest(&timings, 3);
        assert_eq!(top3.iter().map(|t| t.title_be).collect::<Vec<_>>(), vec![0x1064, 0x1063, 0x1062]);

        let tied = vec![
            ShaderTiming { title_be: 0x0002, stage: HwStage::Vs, spirv_bytes: 2048, elapsed_us: 5000 },
            ShaderTiming { title_be: 0x0001, stage: HwStage::Ps, spirv_bytes: 1024, elapsed_us: 5000 },
        ];
        assert_eq!(top_slowest(&tied, 2).iter().map(|t| t.title_be).collect::<Vec<_>>(), vec![0x0001, 0x0002]);
        let rendered = format_latency_report(&tied, 1).expect("report");
        assert!(rendered.contains("latency (n=2):"), "{rendered}");
        assert!(rendered.contains("top 1 slowest shaders:"), "{rendered}");
        assert!(rendered.contains("#1 0000000000000001 Ps       5.00ms     1.0 KiB"), "{rendered}");
    }

    fn synthetic_pass_event(
        phase: vesuvite_shader::v2::contracts::Phase,
        pass: &'static str,
        round: u16,
        changed: bool,
        elapsed_us: u64,
    ) -> PassEvent {
        PassEvent {
            phase,
            pass,
            round,
            changed,
            blocks_before: 1,
            blocks_after: 1,
            values_before: 1,
            values_after: 1,
            elapsed_us,
        }
    }

    #[test]
    fn decompile_bench_report_aggregates_multi_wave_and_multi_round_passes_deterministically() {
        use vesuvite_shader::v2::contracts::Phase;

        let mut w32_prof = WavePassProfile::default();
        w32_prof.record_trace(
            0x0000_0000_0000_0001,
            &ShaderPassTrace {
                phases: vec![
                    ("decode", Duration::from_micros(500)),
                    ("lift", Duration::from_micros(1000)),
                    ("opt", Duration::from_micros(9999)),
                    ("bind", Duration::from_micros(500)),
                    ("wave", Duration::from_micros(3000)),
                    ("emit", Duration::from_micros(1000)),
                ],
                pass_timings: vec![
                    synthetic_pass_event(Phase::Optimize, "opt::gvn", 0, true, 1500),
                    synthetic_pass_event(Phase::Optimize, "opt::gvn", 1, false, 2500),
                    synthetic_pass_event(Phase::Wave, "post::fp_lower", 0, true, 1200),
                ],
            },
        );
        let mut w64_prof = WavePassProfile::default();
        w64_prof.record_trace(
            0x0000_0000_0000_0002,
            &ShaderPassTrace {
                phases: vec![
                    ("decode", Duration::from_micros(200)),
                    ("lift", Duration::from_micros(400)),
                    ("opt", Duration::from_micros(1200)),
                    ("bind", Duration::from_micros(300)),
                    ("wave", Duration::from_micros(2000)),
                    ("emit", Duration::from_micros(700)),
                ],
                pass_timings: vec![
                    synthetic_pass_event(Phase::Wave, "post::fp_lower", 0, false, 800),
                ],
            },
        );

        assert_eq!(w32_prof.shader_top_pass.get(&1), Some(&("opt::gvn", 4000)));
        assert_eq!(w64_prof.shader_top_pass.get(&2), Some(&("phase::opt", 1200)));
        assert!(!w32_prof.samples.iter().any(|s| s.pass == "phase::opt"));
        assert!(w64_prof.samples.iter().any(|s| s.pass == "phase::opt" && s.elapsed_us == 1200));

        let mut rows = BTreeMap::new();
        for id in 1u64..=12 {
            rows.insert(
                id,
                Row {
                    stage: "Cs".to_string(),
                    cells: vec![
                        Cell::Ok { valid: true, counts: crate::scan::Counts::default() },
                        Cell::Ok { valid: true, counts: crate::scan::Counts::default() },
                    ],
                },
            );
        }
        let manifest = Manifest { waves: vec![32, 64], rows };
        let w32_timings: Vec<ShaderTiming> = (1u64..=12)
            .map(|id| ShaderTiming {
                title_be: id,
                stage: HwStage::Cs,
                spirv_bytes: (id as usize) * 100,
                elapsed_us: if id == 1 { 50_000 } else { id * 1_000 },
            })
            .collect();
        let w64_timings: Vec<ShaderTiming> = (1u64..=12)
            .map(|id| ShaderTiming {
                title_be: id,
                stage: HwStage::Ps,
                spirv_bytes: (id as usize) * 200,
                elapsed_us: if id == 2 { 50_000 } else { (id + 12) * 1_000 },
            })
            .collect();
        let stats = vec![
            WaveStats {
                elapsed: Duration::from_millis(1234),
                timings: w32_timings,
                pass_profile: Some(w32_prof),
                ..WaveStats::default()
            },
            WaveStats {
                elapsed: Duration::from_millis(2345),
                timings: w64_timings,
                pass_profile: Some(w64_prof),
                ..WaveStats::default()
            },
        ];

        let report = DecompileBenchReport::from_check_run(&manifest, &stats, &[], true, true);
        assert_eq!(report.schema, DECOMPILE_BENCH_SCHEMA_VERSION);
        assert_eq!(report.mode, "check");
        assert!(report.pass_profile);
        assert_eq!(report.waves, vec![32, 64]);
        assert_eq!(
            (
                report.overall.total,
                report.overall.translated,
                report.overall.compared,
                report.overall.refused,
                report.overall.panics,
                report.overall.invalid,
                report.overall.faulted,
                report.overall.gate_passed,
            ),
            (24, 24, 24, 0, 0, 0, 0, true)
        );
        assert_eq!(report.overall.wall_s, 3.579);

        let lat = report.latency.as_ref().expect("combined latency");
        assert_eq!(lat.count, 24);
        assert_eq!((lat.p50_ms, lat.p95_ms, lat.p99_ms, lat.max_ms), (13.0, 50.0, 50.0, 50.0));
        assert!(report.per_wave_latency.contains_key("w32") && report.per_wave_latency.contains_key("w64"));

        assert_eq!(report.top_10_slowest.len(), 10);
        assert_eq!(report.top_10_slowest[0].hash, "0000000000000001");
        assert_eq!(report.top_10_slowest[0].wave, 32);
        assert_eq!((report.top_10_slowest[0].ms, report.top_10_slowest[0].elapsed_ms), (50.0, 50.0));
        assert_eq!(report.top_10_slowest[0].top_pass.as_deref(), Some("opt::gvn"));
        assert_eq!(report.top_10_slowest[0].top_pass_ms, Some(4.0));
        assert_eq!(report.top_10_slowest[1].hash, "0000000000000002");
        assert_eq!(report.top_10_slowest[1].wave, 64);
        assert_eq!(report.top_10_slowest[1].top_pass.as_deref(), Some("phase::opt"));
        assert_eq!(report.top_10_slowest[1].top_pass_ms, Some(1.2));

        assert_eq!(report.per_pass_cpu_ms[0].pass, "opt::gvn");
        assert_eq!(report.per_pass_cpu_ms[0].phase, "Optimize");
        assert_eq!((report.per_pass_cpu_ms[0].calls, report.per_pass_cpu_ms[0].changed_calls), (2, 1));
        assert_eq!(
            (
                report.per_pass_cpu_ms[0].total_ms,
                report.per_pass_cpu_ms[0].p50_ms,
                report.per_pass_cpu_ms[0].p95_ms,
                report.per_pass_cpu_ms[0].max_ms,
            ),
            (4.0, 1.5, 2.5, 2.5)
        );
        let wave_lower = report.per_pass_cpu_ms.iter().find(|p| p.pass == "wave::lower").expect("wave::lower");
        assert_eq!((wave_lower.calls, wave_lower.changed_calls, wave_lower.total_ms), (2, 2, 3.0));
        assert_eq!((wave_lower.p50_ms, wave_lower.p95_ms, wave_lower.max_ms), (1.2, 1.8, 1.8));
        let post_fp = report.per_pass_cpu_ms.iter().find(|p| p.pass == "post::fp_lower").expect("post::fp_lower");
        assert_eq!((post_fp.calls, post_fp.changed_calls, post_fp.total_ms), (2, 1, 2.0));
        let pct_sum: f64 = report.per_pass_cpu_ms.iter().map(|p| p.pct_of_total).sum();
        assert!((pct_sum - 100.0).abs() < 0.2, "pct_of_total sum={pct_sum}");

        let formatted_top = format_latency_report_with_passes(
            &stats[0].timings,
            1,
            stats[0].pass_profile.as_ref().map(|p| &p.shader_top_pass),
        )
        .expect("formatted");
        assert!(formatted_top.contains("top_pass=opt::gvn (4.00ms)"), "{formatted_top}");
        let formatted_passes = format_pass_profile_report(&report.per_pass_cpu_ms, 5);
        assert!(formatted_passes.contains("Optimize::opt::gvn"), "{formatted_passes}");

        let empty_manifest = Manifest { waves: vec![32], rows: BTreeMap::new() };
        let empty_report = DecompileBenchReport::from_check_run(&empty_manifest, &[WaveStats::default()], &[], true, false);
        assert!(empty_report.overall.gate_passed);
        assert_eq!((empty_report.overall.invalid, empty_report.overall.faulted), (0, 0));
        assert!(empty_report.latency.is_none());
        assert!(empty_report.per_wave_latency.is_empty());
        assert!(empty_report.top_10_slowest.is_empty());
        assert!(empty_report.per_pass_cpu_ms.is_empty());
        let val = serde_json::to_value(&empty_report).expect("json");
        assert!(val["latency"].is_null());
    }

    #[test]
    fn from_check_run_excludes_invalid_and_val_failures_and_propagates_gate_verdict() {
        let mut rows = BTreeMap::new();
        rows.insert(
            1,
            Row {
                stage: "Cs".to_string(),
                cells: vec![
                    Cell::Ok { valid: true, counts: crate::scan::Counts::default() },
                    Cell::Ok { valid: false, counts: crate::scan::Counts::default() },
                ],
            },
        );
        rows.insert(
            2,
            Row {
                stage: "Ps".to_string(),
                cells: vec![
                    Cell::Ok { valid: true, counts: crate::scan::Counts::default() },
                    Cell::Err("refused".to_string()),
                ],
            },
        );
        rows.insert(
            3,
            Row {
                stage: "Vs".to_string(),
                cells: vec![
                    Cell::Ok { valid: false, counts: crate::scan::Counts::default() },
                    Cell::Err("panic: boom".to_string()),
                ],
            },
        );
        let manifest = Manifest { waves: vec![32, 64], rows };
        let stats = vec![
            WaveStats { elapsed: Duration::from_millis(100), panics: 0, ..WaveStats::default() },
            WaveStats { elapsed: Duration::from_millis(200), panics: 1, ..WaveStats::default() },
        ];
        let val_failures = vec![
            ValFailure { wave: 32, hash: 2, stage: "Ps".to_string(), message: "spirv-val err".to_string() },
            ValFailure { wave: 32, hash: 3, stage: "Vs".to_string(), message: "also invalid inproc".to_string() },
        ];

        let report = DecompileBenchReport::from_check_run(&manifest, &stats, &val_failures, false, false);
        assert_eq!(report.overall.total, 6);
        assert_eq!(report.overall.expected, 6);
        assert_eq!(report.overall.translated, 1);
        assert_eq!(report.overall.compared, 1);
        assert_eq!(report.overall.invalid, 3);
        assert_eq!(report.overall.panics, 1);
        assert_eq!(report.overall.refused, 1);
        assert_eq!(report.overall.faulted, 4);
        assert!(!report.overall.gate_passed);

        let forced_fail = DecompileBenchReport::from_check_run(&manifest, &stats, &val_failures, true, false);
        assert!(!forced_fail.overall.gate_passed, "invalid or panics must force gate_passed=false");

        let mut clean_rows = BTreeMap::new();
        clean_rows.insert(
            10,
            Row {
                stage: "Cs".to_string(),
                cells: vec![Cell::Ok { valid: true, counts: crate::scan::Counts::default() }],
            },
        );
        let clean_manifest = Manifest { waves: vec![32], rows: clean_rows };
        let clean_stats = vec![WaveStats::default()];
        let diff_failed = DecompileBenchReport::from_check_run(&clean_manifest, &clean_stats, &[], false, false);
        assert_eq!((diff_failed.overall.translated, diff_failed.overall.invalid, diff_failed.overall.faulted), (1, 0, 0));
        assert!(!diff_failed.overall.gate_passed);
    }

    #[test]
    fn from_parity_run_tracks_validator_faults_and_gate_verdict() {
        let obs_val_tool = Observation {
            key: ModuleKey { id: ShaderId { title_be: 0xaa, digest_le: 0xbb }, wave: 32 },
            stage: Some(HwStage::Cs),
            outcome: Outcome::Faulted(FaultInfo {
                profile_id: "test".to_string(),
                kind: FaultKind::SpirvValTool,
                message: "spirv-val failed".to_string(),
                offset: None,
            }),
            descriptor_issues: Vec::new(),
            feature_issues: Vec::new(),
        };
        let overall = crate::parity::Counts6 {
            expected: 2,
            executed: 2,
            compared: 1,
            refused: 0,
            faulted: 1,
            skipped: 0,
        };
        let mut elapsed = BTreeMap::new();
        elapsed.insert(32, Duration::from_millis(50));
        let report = DecompileBenchReport::from_parity_run(
            &[32],
            overall,
            std::slice::from_ref(&obs_val_tool),
            &elapsed,
            &BTreeMap::new(),
            &BTreeMap::new(),
            false,
            false,
        );
        assert_eq!(report.overall.total, 2);
        assert_eq!(report.overall.translated, 1);
        assert_eq!(report.overall.compared, 1);
        assert_eq!(report.overall.panics, 0);
        assert_eq!(report.overall.invalid, 1);
        assert_eq!(report.overall.faulted, 1);
        assert!(!report.overall.gate_passed);

        let obs_inproc = Observation {
            key: ModuleKey { id: ShaderId { title_be: 0xcc, digest_le: 0xdd }, wave: 32 },
            stage: Some(HwStage::Ps),
            outcome: Outcome::Faulted(FaultInfo {
                profile_id: "test".to_string(),
                kind: FaultKind::SpirvValidateInproc,
                message: "inproc failed".to_string(),
                offset: None,
            }),
            descriptor_issues: Vec::new(),
            feature_issues: Vec::new(),
        };
        let report_both = DecompileBenchReport::from_parity_run(
            &[32],
            crate::parity::Counts6 { expected: 2, executed: 2, compared: 0, refused: 0, faulted: 2, skipped: 0 },
            &[obs_val_tool, obs_inproc],
            &elapsed,
            &BTreeMap::new(),
            &BTreeMap::new(),
            true,
            false,
        );
        assert_eq!((report_both.overall.panics, report_both.overall.invalid, report_both.overall.faulted), (0, 2, 2));
        assert!(!report_both.overall.gate_passed, "faults must force gate_passed=false");
    }

    #[test]
    fn pass_profile_disabled_has_zero_profiler_invocations() {
        let _guard = PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let s1 = synthetic_cs_container(0x6100_0000_0000_0001, true, &[0xbf81_0000], 11);
        let corpus = Corpus { shaders: vec![(0x6100_0000_0000_0001, s1.as_slice())], duplicates: 0, unparsable: 0 };
        let opts = RunOptions {
            waves: vec![32, 64],
            jobs: 2,
            val_mode: ValMode::None,
            spirv_val: None,
            compiler: CompilerProvenance::V2,
            float_contract: FloatContract::Exact,
            robust_ssbo_loads: false,
            profile_overrides: ProfileOverrides::default(),
            wave_profiles: BTreeMap::new(),
            collect_digests: false,
            pass_profile: false,
        };
        let calls = AtomicUsize::new(0);
        let res = run_with_profiler(
            &corpus,
            &opts,
            None,
            |c, o| translate_selected_with(c, o, Validation::Skip),
            |_, _| {
                calls.fetch_add(1, Ordering::Relaxed);
                None
            },
        )
        .expect("run");
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert!(res.stats.iter().all(|s| s.pass_profile.is_none()));
    }

    #[test]
    fn pass_profile_captures_real_b0_passes_and_preserves_validator_audit_invariants() {
        let s1 = synthetic_cs_container(0x6200_0000_0000_0001, true, &[0xbf81_0000], 21);
        let s2 = synthetic_cs_container_wg64_post(0x6200_0000_0000_0002, 22);
        let corpus = Corpus {
            shaders: vec![
                (0x6200_0000_0000_0001, s1.as_slice()),
                (0x6200_0000_0000_0002, s2.as_slice()),
            ],
            duplicates: 0,
            unparsable: 0,
        };
        let mut cfg = test_config();
        if let Some(w32) = cfg.profiles.iter_mut().find(|p| p.host_wave == 32) {
            w32.max_subgroup_size = 32;
        }
        let mut wave_profiles = BTreeMap::new();
        for wave in [32u32, 64] {
            let profile = cfg.profile_for_wave(wave).expect("profile");
            wave_profiles.insert(wave, profile.spirv_options_with_overrides(ProfileOverrides::default()));
        }
        let opts = RunOptions {
            waves: vec![32, 64],
            jobs: 2,
            val_mode: ValMode::None,
            spirv_val: None,
            compiler: CompilerProvenance::V2,
            float_contract: FloatContract::Exact,
            robust_ssbo_loads: false,
            profile_overrides: ProfileOverrides::default(),
            wave_profiles,
            collect_digests: false,
            pass_profile: true,
        };
        let check_res = run(&corpus, &opts, None).expect("check run with pass_profile");
        let check_report =
            DecompileBenchReport::from_check_run(&check_res.manifest, &check_res.stats, &check_res.val_failures, true, true);
        assert_eq!(check_report.overall.translated, 4, "manifest={:?}", check_res.manifest.rows);
        assert_eq!((check_report.overall.invalid, check_report.overall.faulted, check_report.overall.gate_passed), (0, 0, true));
        assert!(
            check_report.per_pass_cpu_ms.iter().any(|p| p.pass.starts_with("post::")),
            "passes={:?}",
            check_report.per_pass_cpu_ms
        );
        assert!(check_report.per_pass_cpu_ms.iter().any(|p| p.pass == "wave::lower"));
        assert!(check_report.per_pass_cpu_ms.iter().any(|p| p.pass == "phase::decode"));
        assert!(check_report.per_pass_cpu_ms.iter().any(|p| p.pass == "phase::emit"));
        assert!(check_report.top_10_slowest.iter().all(|e| e.top_pass.is_some() && e.top_pass_ms.is_some()));

        if check_parity_validator_preflight(PARITY_REQUIRED_SPIRV_ENV).is_err() {
            return;
        }
        let data = corpus_bytes(&[s1.as_slice(), s2.as_slice()]);
        let parsed = parse_corpus_strict(&data).expect("parse");
        let parity_opts = ParityRunOptions {
            waves: vec![32, 64],
            jobs: 2,
            stack_size: 8 << 20,
            pass_profile: true,
            ..ParityRunOptions::default()
        };
        let parity_res =
            run_parity_corpus_with_env(&parsed.records, &cfg, &parity_opts, &NoopInspector, |_| None)
                .expect("parity run with pass_profile");
        for audit in &parity_res.validator_audit {
            assert_eq!(
                audit.in_process_delta, audit.emitted,
                "pass profiling must not perturb ValidatorAudit on wave {}",
                audit.wave
            );
        }
        assert_eq!(parity_res.wave_pass_profiles.len(), 2);
        let overall = crate::parity::Counts6 {
            expected: 4,
            executed: 4,
            compared: 4,
            refused: 0,
            faulted: 0,
            skipped: 0,
        };
        let parity_report = DecompileBenchReport::from_parity_run(
            &parity_opts.waves,
            overall,
            &parity_res.observations,
            &parity_res.wave_elapsed,
            &parity_res.wave_timings,
            &parity_res.wave_pass_profiles,
            true,
            true,
        );
        assert_eq!(parity_report.mode, "parity");
        assert_eq!((parity_report.overall.invalid, parity_report.overall.faulted, parity_report.overall.gate_passed), (0, 0, true));
        assert!(parity_report.per_pass_cpu_ms.iter().any(|p| p.pass.starts_with("post::")));
        assert!(parity_report.per_pass_cpu_ms.iter().any(|p| p.pass == "wave::lower"));
        assert!(parity_report.per_pass_cpu_ms.iter().any(|p| p.pass == "phase::decode"));
        assert!(parity_report.top_10_slowest.iter().all(|e| e.top_pass.is_some() && e.top_pass_ms.is_some()));
    }
}

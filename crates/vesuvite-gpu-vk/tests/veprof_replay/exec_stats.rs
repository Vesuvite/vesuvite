use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ash::vk;
use vesuvite_gpu_abi::DxgiFormat;
use vesuvite_gpu_vk::resource::{dxgi_to_vk_format, vk_format_aspect};
use serde::{Deserialize, Serialize};

use super::catalog::{
    PipelineCatalog, ShaderCatalog, canonical_stage_key, discover_pipeline_catalog_path,
    discover_shader_catalog_path,
};
use super::executor::{PipelineCreation, build_pipeline_for_plan};
use super::pipeline_state::{
    self, APPEND_ALIGNED_ELEMENT, MAX_VERTEX_BUFFER_STRIDE, dxgi_vertex_format_bytes,
};
use super::translate::{run_float_contracts, translate_stage1_batch_with};
use super::types::{
    AttachmentPlan, CaseId, D3D12_COMPARISON_FUNC_LESS, DecodedGraphicsState, ReplayDispatch,
    ReplayPlan, Stage1Candidate, StageCombo, StageRole, TargetId,
    TranslatedStageSet, TranslationOutcome,
};
use super::vk_device::{PipelineExecutableStats, ReplayHost, TargetDevice, write_atomic_0600};

pub const ENV_EXEC_STATS_JSON: &str = "VSV_EXEC_STATS_JSON";
pub const ENV_EXEC_STATS_JSON_ALIAS: &str = "VSV_VEPROF_PLAYTEST_JSON";
pub const ENV_EXEC_STATS_OUT: &str = "VSV_EXEC_STATS_OUT";
pub const ENV_EXEC_STATS_OUT_ALIAS: &str = "VSV_VEPROF_EXEC_STATS_JSON";
pub const ENV_EXEC_STATS_TOP: &str = "VSV_EXEC_STATS_TOP";
pub const ENV_EXEC_STATS_TOP_ALIAS: &str = "VSV_VEPROF_EXEC_STATS_TOP";
pub const ENV_EXEC_STATS_SHADER: &str = "VSV_EXEC_STATS_SHADER";

pub const DEFAULT_EXEC_STATS_JSON: &str = "/tmp/last_playtest_shaders.json";
pub const DEFAULT_EXEC_STATS_OUT: &str = "/opt/vesuvite-lab/target/logs/w19-t2-exec-stats-top200.json";
pub const DEFAULT_EXEC_STATS_FILTERED_OUT: &str = "/opt/vesuvite-lab/target/logs/w19-t2-exec-stats-filtered.json";
pub const DEFAULT_EXEC_STATS_TOP: usize = 200;

const DEFAULT_VIEWPORT_EXTENT: [u32; 2] = [1920, 1080];
const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_SFLOAT: u32 = 40;
const TOP_OFFENDERS_LIMIT: usize = 20;

#[derive(Debug, Deserialize)]
struct PlaytestShadersFile {
    entries: Vec<PlaytestShaderEntry>,
}

#[derive(Debug, Deserialize)]
struct PlaytestShaderEntry {
    rank: u64,
    shader: String,
    gpu_us_total: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankedPipelineEntry {
    pub rank: u64,
    pub gpu_us_total: u64,
    pub stage_combo: StageCombo,
    pub stage_hashes: Vec<(StageRole, u64)>,
    pub catalog_key: Vec<(u8, u64)>,
    pub shader_key: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedStageStats {
    pub executable_name: String,
    pub stage: String,
    pub subgroup_size: u32,
    pub regs: u32,
    pub smem_spill_bytes: u64,
    pub shared_memory_bytes: Option<u64>,
    pub binary_size_bytes: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OccupancyTiers {
    pub le_64: u64,
    pub le_96: u64,
    pub le_128: u64,
    pub le_168: u64,
    pub gt_168: u64,
}

impl OccupancyTiers {
    pub fn record(&mut self, regs: u32) {
        match regs {
            0..=64 => self.le_64 += 1,
            65..=96 => self.le_96 += 1,
            97..=128 => self.le_128 += 1,
            129..=168 => self.le_168 += 1,
            _ => self.gt_168 += 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CompileTimingSummary {
    pub total_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByKindCounts {
    pub cs: u64,
    pub vs_ps: u64,
    pub ms_ps: u64,
    pub vs_only: u64,
    pub ms_only: u64,
}

impl ByKindCounts {
    fn record(&mut self, combo: StageCombo) {
        match combo {
            StageCombo::Compute => self.cs += 1,
            StageCombo::VertexPixel => self.vs_ps += 1,
            StageCombo::MeshPixel => self.ms_ps += 1,
            StageCombo::VertexOnly => self.vs_only += 1,
            StageCombo::MeshOnly => self.ms_only += 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StageOffender {
    pub rank: u64,
    pub shader_key: String,
    pub stage_combo: String,
    pub stage: String,
    pub regs: u32,
    pub smem_spill_bytes: u64,
    pub shared_memory_bytes: Option<u64>,
    pub binary_size_bytes: Option<u64>,
    pub compile_ms: f64,
    pub gpu_us_total: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PipelineExecSummary {
    pub rank: u64,
    pub shader_key: String,
    pub stage_combo: String,
    pub gpu_us_total: u64,
    pub compile_ms: f64,
    pub used_fallback_state: bool,
    pub sanitized_state: bool,
    pub stages: Vec<ParsedStageStats>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExecStatsReport {
    pub pipeline_count: u64,
    pub cs_count: u64,
    pub gfx_count: u64,
    pub stage_count: u64,
    pub total_smem_spill_bytes: u64,
    pub occupancy_tiers: OccupancyTiers,
    pub p95_regs: u32,
    pub max_regs: u32,
    pub eq_255_count: u64,
    pub compile_ms: CompileTimingSummary,
    pub by_kind: ByKindCounts,
    pub gpu: String,
    pub input_path: String,
    #[serde(default)]
    pub filtered: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_spec: Option<String>,
    #[serde(default)]
    pub requested_top_n: u64,
    pub top_offenders: Vec<StageOffender>,
    pub pipelines: Vec<PipelineExecSummary>,
}

#[derive(Clone, Debug)]
struct PreparedGraphics {
    state: DecodedGraphicsState,
    used_fallback: bool,
    sanitized: bool,
}

fn env_with_alias(primary: &str, alias: &str) -> Option<String> {
    for key in [primary, alias] {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

fn parse_top_limit() -> Result<usize, String> {
    match env_with_alias(ENV_EXEC_STATS_TOP, ENV_EXEC_STATS_TOP_ALIAS) {
        None => Ok(DEFAULT_EXEC_STATS_TOP),
        Some(raw) => match raw.parse::<usize>() {
            Ok(n) if n > 0 => Ok(n),
            _ => Err(format!("{ENV_EXEC_STATS_TOP} must be a positive integer, got {raw:?}")),
        },
    }
}

pub const fn catalog_stage_idx(role: StageRole) -> u8 {
    match role {
        StageRole::Vertex => 0,
        StageRole::Pixel => 1,
        StageRole::Geometry => 4,
        StageRole::Compute => 5,
        StageRole::Mesh => 7,
    }
}

const fn role_short_tag(role: StageRole) -> &'static str {
    match role {
        StageRole::Compute => "cs",
        StageRole::Vertex => "vs",
        StageRole::Mesh => "ms",
        StageRole::Geometry => "gs",
        StageRole::Pixel => "ps",
    }
}

fn format_shader_key(stages: &[(StageRole, u64)]) -> String {
    stages
        .iter()
        .map(|&(role, hash)| format!("{}.{hash:016x}", role_short_tag(role)))
        .collect::<Vec<_>>()
        .join("+")
}

fn parse_hex16(s: &str) -> Option<u64> {
    let s = s.trim();
    if s.len() != 16 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(s, 16).ok()
}

pub fn parse_shader_descriptor(shader: &str) -> Result<Option<(StageCombo, Vec<(StageRole, u64)>)>, String> {
    let s = shader.trim();
    if s.starts_with("layer:") || s == "list" || s.starts_with("list ") || s.starts_with("list:") {
        return Ok(None);
    }
    if let Some(rest) = s.strip_prefix("compute ") {
        let hash = parse_hex16(rest)
            .ok_or_else(|| format!("malformed compute shader entry: {shader:?}"))?;
        return Ok(Some((StageCombo::Compute, vec![(StageRole::Compute, hash)])));
    }
    if let Some(rest) = s.strip_prefix("draws: ") {
        if let Some((left, right)) = rest.split_once(" + ") {
            let ps_hex = right
                .strip_prefix("pixel ")
                .and_then(parse_hex16)
                .ok_or_else(|| format!("malformed pixel stage in draw entry: {shader:?}"))?;
            if let Some(vs_hex) = left.strip_prefix("vertex ").and_then(parse_hex16) {
                return Ok(Some((
                    StageCombo::VertexPixel,
                    vec![(StageRole::Vertex, vs_hex), (StageRole::Pixel, ps_hex)],
                )));
            }
            if let Some(ms_hex) = left.strip_prefix("mesh ").and_then(parse_hex16) {
                return Ok(Some((
                    StageCombo::MeshPixel,
                    vec![(StageRole::Mesh, ms_hex), (StageRole::Pixel, ps_hex)],
                )));
            }
            return Err(format!("unrecognized dual-stage draw entry: {shader:?}"));
        }
        if let Some(vs_hex) = rest.strip_prefix("vertex ").and_then(parse_hex16) {
            return Ok(Some((StageCombo::VertexOnly, vec![(StageRole::Vertex, vs_hex)])));
        }
        if let Some(ms_hex) = rest.strip_prefix("mesh ").and_then(parse_hex16) {
            return Ok(Some((StageCombo::MeshOnly, vec![(StageRole::Mesh, ms_hex)])));
        }
        return Err(format!("unrecognized draw entry: {shader:?}"));
    }
    Err(format!("unrecognized shader entry: {shader:?}"))
}

pub fn parse_shader_filter_tokens(raw: &str) -> Result<Vec<String>, String> {
    let mut tokens = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim().to_ascii_lowercase();
        if trimmed.is_empty() {
            continue;
        }
        let norm = trimmed.strip_prefix("0x").unwrap_or(&trimmed);
        if norm.is_empty() {
            return Err(format!("{ENV_EXEC_STATS_SHADER} contains empty '0x' token in {raw:?}"));
        }
        tokens.push(norm.to_owned());
    }
    if tokens.is_empty() {
        return Err(format!(
            "{ENV_EXEC_STATS_SHADER} must contain at least one non-empty token, got {raw:?}"
        ));
    }
    Ok(tokens)
}

fn entry_matches_shader_filter(entry: &RankedPipelineEntry, tokens: &[String]) -> bool {
    let key_lower = entry.shader_key.to_ascii_lowercase();
    tokens.iter().any(|tok| {
        entry
            .stage_hashes
            .iter()
            .any(|&(_, hash)| format!("{hash:016x}").starts_with(tok.as_str()))
            || key_lower.contains(tok.as_str())
    })
}

pub fn parse_playtest_shaders_json_filtered(
    json: &str,
    top_n: usize,
    shader_filter: Option<&str>,
) -> Result<Vec<RankedPipelineEntry>, String> {
    let filter_raw = shader_filter.map(str::trim).filter(|s| !s.is_empty());
    let filter_tokens = match filter_raw {
        Some(raw) => Some((raw, parse_shader_filter_tokens(raw)?)),
        None => {
            if top_n == 0 {
                return Err("top_n must be > 0".into());
            }
            None
        }
    };
    let parsed: PlaytestShadersFile =
        serde_json::from_str(json).map_err(|e| format!("parse playtest shaders JSON: {e}"))?;
    let mut dedup: BTreeMap<Vec<(u8, u64)>, RankedPipelineEntry> = BTreeMap::new();
    for entry in parsed.entries {
        let Some((stage_combo, stage_hashes)) = parse_shader_descriptor(&entry.shader)? else {
            continue;
        };
        let raw_key: Vec<(u8, u64)> = stage_hashes
            .iter()
            .map(|&(role, hash)| (catalog_stage_idx(role), hash))
            .collect();
        let catalog_key = canonical_stage_key(&raw_key);
        let shader_key = format_shader_key(&stage_hashes);
        let candidate = RankedPipelineEntry {
            rank: entry.rank,
            gpu_us_total: entry.gpu_us_total,
            stage_combo,
            stage_hashes,
            catalog_key: catalog_key.clone(),
            shader_key,
        };
        match dedup.get_mut(&catalog_key) {
            Some(prev) => {
                if candidate.gpu_us_total > prev.gpu_us_total
                    || (candidate.gpu_us_total == prev.gpu_us_total && candidate.rank < prev.rank)
                {
                    *prev = candidate;
                }
            }
            None => {
                dedup.insert(catalog_key, candidate);
            }
        }
    }
    if dedup.is_empty() {
        return Err("playtest shaders JSON contained 0 real shader entries".into());
    }
    let mut ranked: Vec<RankedPipelineEntry> = dedup.into_values().collect();
    ranked.sort_by(|a, b| {
        b.gpu_us_total
            .cmp(&a.gpu_us_total)
            .then_with(|| a.rank.cmp(&b.rank))
            .then_with(|| a.catalog_key.cmp(&b.catalog_key))
    });
    if let Some((raw, tokens)) = filter_tokens {
        let total_real = ranked.len();
        ranked.retain(|entry| entry_matches_shader_filter(entry, &tokens));
        if ranked.is_empty() {
            return Err(format!(
                "{ENV_EXEC_STATS_SHADER}={raw:?} matched 0 of {total_real} unique real shader pipelines"
            ));
        }
    } else {
        ranked.truncate(top_n);
    }
    Ok(ranked)
}

pub fn parse_playtest_shaders_json(json: &str, top_n: usize) -> Result<Vec<RankedPipelineEntry>, String> {
    parse_playtest_shaders_json_filtered(json, top_n, None)
}

const MAX_ADA_REGISTERS: u32 = 255;

pub fn validate_census_selection(ranked: &[RankedPipelineEntry], top_n: usize) -> Result<(), String> {
    if top_n == 0 {
        return Err("top_n must be >= 1".into());
    }
    if ranked.len() < top_n {
        return Err(format!(
            "playtest shaders JSON has only {} unique real pipelines, fewer than required top_n={top_n} (export full census with `vesuvite prof top-shaders --n 100000 --json`)",
            ranked.len()
        ));
    }
    if top_n >= DEFAULT_EXEC_STATS_TOP {
        let mut cs = 0usize;
        let mut vs_ps = 0usize;
        let mut ms_ps = 0usize;
        for entry in ranked {
            match entry.stage_combo {
                StageCombo::Compute => cs += 1,
                StageCombo::VertexPixel => vs_ps += 1,
                StageCombo::MeshPixel => ms_ps += 1,
                StageCombo::VertexOnly | StageCombo::MeshOnly => {}
            }
        }
        let mut missing = Vec::new();
        if cs == 0 {
            missing.push("compute (CS)");
        }
        if vs_ps == 0 {
            missing.push("vertex_pixel (VS+PS)");
        }
        if ms_ps == 0 {
            missing.push("mesh_pixel (MS+PS)");
        }
        if !missing.is_empty() {
            return Err(format!(
                "top-{top_n} census is missing required pipeline class(es): {} (got cs={cs}, vs_ps={vs_ps}, ms_ps={ms_ps})",
                missing.join(", ")
            ));
        }
    }
    Ok(())
}

pub fn vk_stage_label(stages: vk::ShaderStageFlags) -> String {
    let known = [
        (vk::ShaderStageFlags::TASK_EXT, "ts"),
        (vk::ShaderStageFlags::VERTEX, "vs"),
        (vk::ShaderStageFlags::MESH_EXT, "ms"),
        (vk::ShaderStageFlags::GEOMETRY, "gs"),
        (vk::ShaderStageFlags::FRAGMENT, "ps"),
        (vk::ShaderStageFlags::COMPUTE, "cs"),
    ];
    let mut parts = Vec::new();
    for (flag, name) in known {
        if stages.contains(flag) {
            parts.push(name);
        }
    }
    if parts.is_empty() {
        format!("{stages:?}")
    } else {
        parts.join("+")
    }
}

pub(super) fn is_register_stat_name(lower: &str) -> bool {
    matches!(
        lower,
        "register count" | "registers" | "num registers" | "vgpr count" | "regs"
    )
}

fn is_local_memory_stat_name(lower: &str) -> bool {
    matches!(lower, "local memory size" | "local memory per thread" | "local memory")
}

fn is_spill_stat_name(lower: &str) -> bool {
    if lower.contains("shared memory") {
        return false;
    }
    is_local_memory_stat_name(lower)
        || matches!(
            lower,
            "spill bytes"
                | "spill size"
                | "stack size"
                | "stack memory size"
                | "smem spill bytes"
                | "smem_spill_bytes"
        )
}

// NVIDIA driver 620.85 packs 0x10 CRS metadata in hi32 and per-thread local spill bytes in lo32.
pub fn decode_local_memory_bytes(raw: u64) -> Result<u64, String> {
    if raw <= u32::MAX as u64 {
        return Ok(raw);
    }
    let hi = raw >> 32;
    let lo = raw & 0xffff_ffff;
    if (hi == 0 || hi == 0x10) && lo <= 64 * 1024 * 1024 {
        return Ok(lo);
    }
    Err(format!(
        "unexpected packed local memory value {raw} ({raw:#018x}, hi32={hi:#x}, lo32={lo:#x})"
    ))
}

pub(super) fn is_binary_size_stat_name(lower: &str) -> bool {
    matches!(lower, "binary size" | "code size" | "shader binary size")
}

pub fn extract_pipeline_stage_stats(
    expected_stages: &[vk::ShaderStageFlags],
    execs: &[PipelineExecutableStats],
) -> Result<Vec<ParsedStageStats>, String> {
    if expected_stages.is_empty() {
        return Err("expected_stages must be non-empty".into());
    }
    if execs.is_empty() {
        return Err("driver returned 0 pipeline executables".into());
    }
    let expected_mask = expected_stages
        .iter()
        .copied()
        .fold(vk::ShaderStageFlags::empty(), |acc, s| acc | s);
    let mut covered = vk::ShaderStageFlags::empty();
    let mut parsed = Vec::with_capacity(execs.len());
    for (idx, exec) in execs.iter().enumerate() {
        if exec.stages.is_empty() {
            return Err(format!("executable #{idx} ({:?}) reported empty shader stages", exec.name));
        }
        let unexpected = exec.stages & !expected_mask;
        if !unexpected.is_empty() {
            return Err(format!(
                "executable #{idx} ({:?}) reported unexpected shader stage(s) {} (expected {:?})",
                exec.name,
                vk_stage_label(unexpected),
                expected_mask
            ));
        }
        covered |= exec.stages;
        let stage_label = vk_stage_label(exec.stages);
        let raw_names: Vec<&str> = exec.stats.iter().map(|s| s.name.as_str()).collect();
        let mut regs: Option<u32> = None;
        let mut smem_spill_bytes: Option<u64> = None;
        let mut shared_memory_bytes: Option<u64> = None;
        let mut binary_size_bytes: Option<u64> = None;

        for stat in &exec.stats {
            let key = stat.name.trim().to_ascii_lowercase();
            if is_register_stat_name(&key) {
                let val = stat.value.as_u64().ok_or_else(|| {
                    format!(
                        "stage {stage_label} ({}) register stat {:?} has non-integer/negative value {:?}",
                        exec.name, stat.name, stat.value
                    )
                })?;
                let val_u32 = u32::try_from(val).map_err(|_| {
                    format!("stage {stage_label} ({}) register stat {:?}={val} overflows u32", exec.name, stat.name)
                })?;
                regs = Some(regs.map_or(val_u32, |prev| prev.max(val_u32)));
            } else if key.contains("shared memory") {
                if let Some(val) = stat.value.as_u64() {
                    shared_memory_bytes = Some(shared_memory_bytes.unwrap_or(0).saturating_add(val));
                }
            } else if is_spill_stat_name(&key) {
                let raw_val = stat.value.as_u64().ok_or_else(|| {
                    format!(
                        "stage {stage_label} ({}) spill stat {:?} has non-integer/negative value {:?}",
                        exec.name, stat.name, stat.value
                    )
                })?;
                let val = if is_local_memory_stat_name(&key) {
                    decode_local_memory_bytes(raw_val).map_err(|e| {
                        format!("stage {stage_label} ({}) stat {:?}: {e}", exec.name, stat.name)
                    })?
                } else {
                    raw_val
                };
                smem_spill_bytes = Some(smem_spill_bytes.unwrap_or(0).saturating_add(val));
            } else if is_binary_size_stat_name(&key) {
                if let Some(val) = stat.value.as_u64() {
                    binary_size_bytes = Some(val);
                }
            }
        }

        let regs = match regs {
            Some(0) => {
                return Err(format!(
                    "stage {stage_label} ({}) reported register count 0 (raw stats: {raw_names:?})",
                    exec.name
                ));
            }
            Some(r) if r > MAX_ADA_REGISTERS => {
                return Err(format!(
                    "stage {stage_label} ({}) reported register count {r} > {MAX_ADA_REGISTERS} (raw stats: {raw_names:?})",
                    exec.name
                ));
            }
            Some(r) => r,
            None => {
                return Err(format!(
                    "stage {stage_label} ({}) missing register count stat (raw stats: {raw_names:?})",
                    exec.name
                ));
            }
        };
        let smem_spill_bytes = smem_spill_bytes.ok_or_else(|| {
            format!(
                "stage {stage_label} ({}) missing local-memory/spill stat (raw stats: {raw_names:?})",
                exec.name
            )
        })?;
        parsed.push(ParsedStageStats {
            executable_name: exec.name.clone(),
            stage: stage_label,
            subgroup_size: exec.subgroup_size,
            regs,
            smem_spill_bytes,
            shared_memory_bytes,
            binary_size_bytes,
        });
    }
    for &stage in expected_stages {
        if !covered.contains(stage) {
            return Err(format!(
                "missing expected shader stage {} in driver executable list (got {:?})",
                vk_stage_label(stage),
                covered
            ));
        }
    }
    Ok(parsed)
}

fn nearest_rank_index(n: usize, pct: usize) -> usize {
    debug_assert!(n > 0);
    ((pct * n + 99) / 100).saturating_sub(1).min(n - 1)
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

pub fn aggregate_exec_stats(
    gpu: String,
    input_path: String,
    pipelines: Vec<PipelineExecSummary>,
) -> Result<ExecStatsReport, String> {
    if pipelines.is_empty() {
        return Err("cannot aggregate 0 compiled pipelines".into());
    }
    let mut cs_count = 0u64;
    let mut gfx_count = 0u64;
    let mut by_kind = ByKindCounts::default();
    let mut occupancy_tiers = OccupancyTiers::default();
    let mut total_smem_spill_bytes = 0u64;
    let mut eq_255_count = 0u64;
    let mut all_regs: Vec<u32> = Vec::new();
    let mut all_compile_ms: Vec<f64> = Vec::with_capacity(pipelines.len());
    let mut offenders: Vec<StageOffender> = Vec::new();

    for p in &pipelines {
        let combo = match p.stage_combo.as_str() {
            "compute" => StageCombo::Compute,
            "vertex_pixel" => StageCombo::VertexPixel,
            "mesh_pixel" => StageCombo::MeshPixel,
            "vertex_only" => StageCombo::VertexOnly,
            "mesh_only" => StageCombo::MeshOnly,
            other => return Err(format!("unknown stage_combo {other:?} in pipeline summary")),
        };
        if combo == StageCombo::Compute {
            cs_count += 1;
        } else {
            gfx_count += 1;
        }
        by_kind.record(combo);
        all_compile_ms.push(p.compile_ms);
        if p.stages.is_empty() {
            return Err(format!("pipeline {} carries 0 stage stats", p.shader_key));
        }
        for s in &p.stages {
            occupancy_tiers.record(s.regs);
            total_smem_spill_bytes = total_smem_spill_bytes.saturating_add(s.smem_spill_bytes);
            if s.regs == 255 {
                eq_255_count += 1;
            }
            all_regs.push(s.regs);
            offenders.push(StageOffender {
                rank: p.rank,
                shader_key: p.shader_key.clone(),
                stage_combo: p.stage_combo.clone(),
                stage: s.stage.clone(),
                regs: s.regs,
                smem_spill_bytes: s.smem_spill_bytes,
                shared_memory_bytes: s.shared_memory_bytes,
                binary_size_bytes: s.binary_size_bytes,
                compile_ms: round3(p.compile_ms),
                gpu_us_total: p.gpu_us_total,
            });
        }
    }

    all_regs.sort_unstable();
    let p95_regs = all_regs[nearest_rank_index(all_regs.len(), 95)];
    let max_regs = *all_regs.last().expect("non-empty regs");

    all_compile_ms.sort_by(|a, b| a.total_cmp(b));
    let total_ms = round3(all_compile_ms.iter().sum::<f64>());
    let p50_ms = round3(all_compile_ms[nearest_rank_index(all_compile_ms.len(), 50)]);
    let p95_ms = round3(all_compile_ms[nearest_rank_index(all_compile_ms.len(), 95)]);
    let max_ms = round3(*all_compile_ms.last().expect("non-empty compile_ms"));

    offenders.sort_by(|a, b| {
        b.regs
            .cmp(&a.regs)
            .then_with(|| b.smem_spill_bytes.cmp(&a.smem_spill_bytes))
            .then_with(|| b.compile_ms.total_cmp(&a.compile_ms))
            .then_with(|| a.rank.cmp(&b.rank))
            .then_with(|| a.shader_key.cmp(&b.shader_key))
            .then_with(|| a.stage.cmp(&b.stage))
    });
    offenders.truncate(TOP_OFFENDERS_LIMIT);

    Ok(ExecStatsReport {
        pipeline_count: cs_count + gfx_count,
        cs_count,
        gfx_count,
        stage_count: all_regs.len() as u64,
        total_smem_spill_bytes,
        occupancy_tiers,
        p95_regs,
        max_regs,
        eq_255_count,
        compile_ms: CompileTimingSummary { total_ms, p50_ms, p95_ms, max_ms },
        by_kind,
        gpu,
        input_path,
        filtered: false,
        filter_spec: None,
        requested_top_n: cs_count + gfx_count,
        top_offenders: offenders,
        pipelines,
    })
}

fn fallback_graphics_state() -> DecodedGraphicsState {
    let mut gs = pipeline_state::default_graphics_state();
    gs.topology_type = 3;
    gs.num_render_targets = 1;
    gs.rt_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    gs.depth_format = DXGI_FORMAT_D32_SFLOAT;
    gs
}

fn is_directly_replayable(gs: &DecodedGraphicsState) -> bool {
    gs.sample_count <= 1
        && gs.rasterizer.conservative_raster == 0
        && !gs.depth_stencil.depth_bounds_test_enable
        && matches!(gs.topology_type, 0..=3)
}

fn blend_factor_is_dual_src(f: u32) -> bool {
    (16..=19).contains(&f)
}

fn rt_uses_dual_src(rt: &super::types::DecodedBlendRt) -> bool {
    rt.blend_enable
        && [rt.src_blend, rt.dst_blend, rt.src_blend_alpha, rt.dst_blend_alpha]
            .into_iter()
            .any(blend_factor_is_dual_src)
}

fn resolve_color_vk_format(dev: &TargetDevice, dxgi: u32) -> (vk::Format, bool) {
    let vk_fmt = dxgi_to_vk_format(DxgiFormat(dxgi), false);
    if vk_fmt != vk::Format::UNDEFINED
        && vk_format_aspect(vk_fmt) == vk::ImageAspectFlags::COLOR
        && dev
            .format_properties(vk_fmt)
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
    {
        (vk_fmt, false)
    } else {
        (vk::Format::R8G8B8A8_UNORM, true)
    }
}

fn captured_topology_for(topology_type: u32, is_mesh: bool) -> u32 {
    match topology_type {
        1 => 1,
        2 => 2,
        3 => 4,
        // `executor::ia_topology` does not accept patch list (33) on non-mesh pipelines.
        4 if is_mesh => 33,
        _ => 4,
    }
}

fn prepare_graphics_state(
    dev: &TargetDevice,
    entry: &RankedPipelineEntry,
    pipelines: &PipelineCatalog,
) -> PreparedGraphics {
    let is_mesh = matches!(entry.stage_combo, StageCombo::MeshPixel | StageCombo::MeshOnly);
    let records = pipelines.lookup(&entry.catalog_key);
    let mut decoded = Vec::new();
    for rec in records {
        if let Ok(gs) = pipeline_state::decode_pipeline_record(rec) {
            decoded.push(gs);
        }
    }
    let (mut gs, used_fallback, mut sanitized) = if let Some(clean) = decoded.iter().find(|g| is_directly_replayable(g)) {
        (clean.clone(), false, false)
    } else if let Some(first) = decoded.into_iter().next() {
        (first, false, true)
    } else {
        (fallback_graphics_state(), true, false)
    };

    if gs.sample_count != 1 {
        gs.sample_count = 1;
        sanitized = true;
    }
    if gs.rasterizer.conservative_raster != 0 {
        gs.rasterizer.conservative_raster = 0;
        sanitized = true;
    }
    if gs.depth_stencil.depth_bounds_test_enable {
        gs.depth_stencil.depth_bounds_test_enable = false;
        sanitized = true;
    }
    if !matches!(gs.rasterizer.fill_mode, 2 | 3) {
        gs.rasterizer.fill_mode = 3;
        sanitized = true;
    }
    if !matches!(gs.rasterizer.cull_mode, 1..=3) {
        gs.rasterizer.cull_mode = 1;
        sanitized = true;
    }
    if gs.depth_stencil.depth_enable && !(1..=8).contains(&gs.depth_stencil.depth_func) {
        gs.depth_stencil.depth_func = D3D12_COMPARISON_FUNC_LESS;
        sanitized = true;
    }

    let rt_count = gs.num_render_targets.min(8) as usize;
    let last_active = (0..rt_count).rev().find(|&i| gs.rt_formats[i] != 0);
    gs.num_render_targets = last_active.map_or(0, |i| i as u32 + 1);
    for i in gs.num_render_targets as usize..8 {
        gs.rt_formats[i] = 0;
    }

    // Ensure blend enable is only active on formats that support COLOR_ATTACHMENT_BLEND.
    for i in 0..gs.num_render_targets as usize {
        if gs.rt_formats[i] == 0 {
            continue;
        }
        let (vk_fmt, fmt_substituted) = resolve_color_vk_format(dev, gs.rt_formats[i]);
        if fmt_substituted {
            sanitized = true;
        }
        let can_blend = dev
            .format_properties(vk_fmt)
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND);
        let eff = if gs.blend.independent_blend { gs.blend.targets[i] } else { gs.blend.targets[0] };
        if eff.blend_enable && !can_blend {
            if !gs.blend.independent_blend {
                gs.blend.independent_blend = true;
                gs.blend.targets = [gs.blend.targets[0]; 8];
            }
            gs.blend.targets[i].blend_enable = false;
            sanitized = true;
        }
    }

    // Vulkan forbids dual-source blending when more than one color attachment is present.
    let any_dual = (0..gs.num_render_targets as usize).any(|i| {
        gs.rt_formats[i] != 0
            && rt_uses_dual_src(if gs.blend.independent_blend {
                &gs.blend.targets[i]
            } else {
                &gs.blend.targets[0]
            })
    });
    if any_dual && gs.num_render_targets != 1 {
        if gs.rt_formats[0] != 0 && rt_uses_dual_src(&gs.blend.targets[0]) {
            gs.num_render_targets = 1;
            for i in 1..8 {
                gs.rt_formats[i] = 0;
            }
        } else {
            if !gs.blend.independent_blend {
                gs.blend.independent_blend = true;
                gs.blend.targets = [gs.blend.targets[0]; 8];
            }
            for t in &mut gs.blend.targets {
                if rt_uses_dual_src(t) {
                    t.blend_enable = false;
                }
            }
        }
        sanitized = true;
    }
    gs.dual_src_blend = gs.num_render_targets == 1
        && gs.rt_formats[0] != 0
        && rt_uses_dual_src(&gs.blend.targets[0]);

    gs.captured_topology = captured_topology_for(gs.topology_type, is_mesh);
    gs.primitive_restart_enable = false;

    PreparedGraphics { state: gs, used_fallback, sanitized }
}

fn build_vertex_input(
    dev: &TargetDevice,
    gs: &mut DecodedGraphicsState,
    vs: &super::types::TranslatedStageModule,
) -> (Vec<(u32, usize, u32)>, bool) {
    if vs.requirements.input_semantics.is_empty() {
        gs.resolved_vertex_attrs.clear();
        return (Vec::new(), false);
    }
    let mut attrs = pipeline_state::resolve_vertex_attributes(&gs.input_layout, &vs.requirements.input_semantics);
    let mut running_offset: BTreeMap<u32, u32> = BTreeMap::new();
    let mut slot_rate: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut slot_stride: BTreeMap<u32, u32> = BTreeMap::new();
    let mut sanitized = false;
    for a in &mut attrs {
        if a.input_slot_class > 1 {
            a.input_slot_class = 0;
            a.instance_data_step_rate = 0;
            sanitized = true;
        }
        if a.input_slot_class == 1 && a.instance_data_step_rate == 0 && !dev.divisor_zero {
            a.instance_data_step_rate = 1;
            sanitized = true;
        }
        let rate = (a.input_slot_class, a.instance_data_step_rate);
        let (expected_class, expected_step) = *slot_rate.entry(a.input_slot).or_insert(rate);
        if (a.input_slot_class, a.instance_data_step_rate) != (expected_class, expected_step) {
            sanitized = true;
        }
        a.input_slot_class = expected_class;
        a.instance_data_step_rate = expected_step;

        let vk_fmt = dxgi_to_vk_format(DxgiFormat(a.dxgi_format), false);
        let vb_ok = vk_fmt != vk::Format::UNDEFINED
            && dev
                .format_properties(vk_fmt)
                .buffer_features
                .contains(vk::FormatFeatureFlags::VERTEX_BUFFER);
        if !vb_ok {
            a.dxgi_format = DXGI_FORMAT_R32G32B32A32_FLOAT;
            sanitized = true;
        }
        let elem_bytes = dxgi_vertex_format_bytes(a.dxgi_format);
        if a.aligned_byte_offset == APPEND_ALIGNED_ELEMENT {
            let next = *running_offset.get(&a.input_slot).unwrap_or(&0);
            a.aligned_byte_offset = next;
        }
        let end = a.aligned_byte_offset.saturating_add(elem_bytes);
        running_offset.insert(a.input_slot, end);
        let stride = slot_stride.entry(a.input_slot).or_insert(4);
        *stride = (*stride).max(end).min(MAX_VERTEX_BUFFER_STRIDE);
    }
    gs.resolved_vertex_attrs = attrs;
    let buffers = slot_stride
        .into_iter()
        .map(|(slot, stride)| (slot, slot as usize, stride.max(4)))
        .collect();
    (buffers, sanitized)
}

fn build_replay_plan(
    dev: &TargetDevice,
    candidate: &Stage1Candidate,
    set: TranslatedStageSet,
) -> (ReplayPlan, bool) {
    let dispatch = match candidate.stage_combo {
        StageCombo::Compute => ReplayDispatch::ComputeDirect { groups: [1, 1, 1] },
        StageCombo::MeshPixel | StageCombo::MeshOnly => ReplayDispatch::Mesh { groups: [1, 1, 1] },
        StageCombo::VertexPixel | StageCombo::VertexOnly => ReplayDispatch::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    };
    let static_samplers_stage0 = set
        .stages
        .iter()
        .filter(|s| s.role != StageRole::Pixel)
        .flat_map(|s| s.static_samplers.iter().cloned())
        .collect();
    let static_samplers_ps = set
        .stages
        .iter()
        .filter(|s| s.role == StageRole::Pixel)
        .flat_map(|s| s.static_samplers.iter().cloned())
        .collect();

    let mut graphics_state = candidate.graphics_state.clone();
    let mut vertex_buffers = Vec::new();
    let mut color_attachments = Vec::new();
    let mut depth_attachment = None;
    let mut captured_topology = 0;
    let mut primitive_restart_enable = false;
    let mut plan_sanitized = false;

    if let Some(gs) = graphics_state.as_mut() {
        captured_topology = gs.captured_topology;
        primitive_restart_enable = gs.primitive_restart_enable;

        if matches!(candidate.stage_combo, StageCombo::VertexPixel | StageCombo::VertexOnly) {
            if let Some(vs) = set.stages.iter().find(|s| s.role == StageRole::Vertex) {
                let (vbs, vb_sanitized) = build_vertex_input(dev, gs, vs);
                vertex_buffers = vbs;
                plan_sanitized |= vb_sanitized;
            }
        } else {
            gs.resolved_vertex_attrs.clear();
        }

        for i in 0..gs.num_render_targets.min(8) as usize {
            let dxgi = gs.rt_formats[i];
            if dxgi == 0 {
                color_attachments.push(None);
                continue;
            }
            let (vk_fmt, fmt_substituted) = resolve_color_vk_format(dev, dxgi);
            plan_sanitized |= fmt_substituted;
            color_attachments.push(Some(AttachmentPlan {
                slot: i as u32,
                key: format!("rt{i}"),
                vk_format_raw: vk_fmt.as_raw(),
                width: DEFAULT_VIEWPORT_EXTENT[0],
                height: DEFAULT_VIEWPORT_EXTENT[1],
                layers: 1,
                is_depth: false,
                clear_color_f32: [0.0; 4],
                clear_color_u32: [0; 4],
                clear_depth: 1.0,
                clear_stencil: 0,
                is_integer: pipeline_state::integer_format_raw(dxgi),
            }));
        }

        if gs.depth_format != 0 {
            let vk_fmt = dxgi_to_vk_format(DxgiFormat(gs.depth_format), true);
            let aspect = vk_format_aspect(vk_fmt);
            let ok = vk_fmt != vk::Format::UNDEFINED
                && aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
                && dev
                    .format_properties(vk_fmt)
                    .optimal_tiling_features
                    .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT);
            let chosen = if ok {
                Some(vk_fmt)
            } else {
                plan_sanitized = true;
                if gs.depth_stencil.depth_enable || gs.depth_stencil.stencil_enable {
                    Some(if gs.depth_stencil.stencil_enable {
                        vk::Format::D32_SFLOAT_S8_UINT
                    } else {
                        vk::Format::D32_SFLOAT
                    })
                } else {
                    None
                }
            };
            if let Some(f) = chosen {
                depth_attachment = Some(AttachmentPlan {
                    slot: 0,
                    key: "depth".into(),
                    vk_format_raw: f.as_raw(),
                    width: DEFAULT_VIEWPORT_EXTENT[0],
                    height: DEFAULT_VIEWPORT_EXTENT[1],
                    layers: 1,
                    is_depth: true,
                    clear_color_f32: [0.0; 4],
                    clear_color_u32: [0; 4],
                    clear_depth: gs.clear_depth_value(),
                    clear_stencil: 0,
                    is_integer: false,
                });
            }
        }
    }

    let plan = ReplayPlan {
        case_id: candidate.case_id.clone(),
        target: TargetId::Rtx4090W32,
        stage_combo: candidate.stage_combo,
        stages: set.stages,
        rect_list_gs_words: set.rect_list_gs_words,
        stage_waves: set.stage_waves,
        dispatch,
        base_push_constants: [0u8; 128],
        view_address_patches: Vec::new(),
        heap_layout: super::types::ReplayHeapLayout::default(),
        table_words: Vec::new(),
        shifts: Vec::new(),
        strides: Vec::new(),
        root_tables: Vec::new(),
        buffers: Vec::new(),
        textures: Vec::new(),
        image_views: Vec::new(),
        set0_slots: Vec::new(),
        heap_samplers: Vec::new(),
        static_samplers_stage0,
        static_samplers_ps,
        vertex_buffers,
        vertex_buffer_offsets: Vec::new(),
        index_buffer: None,
        index_buffer_offset: 0,
        color_attachments,
        depth_attachment,
        own_depth: None,
        graphics_state,
        captured_topology,
        primitive_restart_enable,
        viewport_extent: candidate.viewport_extent,
        raster_area: None,
        stencil_ref: Some(0),
        blend_constants: Some([0.0; 4]),
        depth_bounds: None,
        pso_state_hash: 0,
        observable_outputs: Vec::new(),
        guest: super::types::GuestProvenance::default(),
        records: None,
        recorded: None,
    };
    (plan, plan_sanitized)
}

fn expected_vk_stages(plan: &ReplayPlan) -> Vec<vk::ShaderStageFlags> {
    let mut stages: Vec<vk::ShaderStageFlags> = plan.stages.iter().map(|s| s.role.vk_stage()).collect();
    if plan.rect_list_gs_words.is_some() {
        stages.push(vk::ShaderStageFlags::GEOMETRY);
    }
    stages
}

fn write_report_json_atomic(path: &Path, report: &ExecStatsReport) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create output directory {}: {e}", parent.display()))?;
    }
    let mut json = serde_json::to_string_pretty(report)
        .map_err(|e| format!("serialize exec stats report: {e}"))?;
    json.push('\n');
    write_atomic_0600(path, json.as_bytes())
}

fn print_summary_table(report: &ExecStatsReport, out_path: &Path) {
    let t = &report.occupancy_tiers;
    println!("\n=== RTX 4090 Pipeline Executable Stats Census ===");
    println!("GPU:        {}", report.gpu);
    println!("Input:      {}", report.input_path);
    println!("Output:     {}", out_path.display());
    println!(
        "Pipelines:  {} (cs={}, gfx={} [vs_ps={}, ms_ps={}, vs_only={}, ms_only={}]) | stages={}",
        report.pipeline_count,
        report.cs_count,
        report.gfx_count,
        report.by_kind.vs_ps,
        report.by_kind.ms_ps,
        report.by_kind.vs_only,
        report.by_kind.ms_only,
        report.stage_count,
    );
    println!(
        "Registers:  p95={} max={} eq_255={} | tiers: <=64:{} <=96:{} <=128:{} <=168:{} >168:{}",
        report.p95_regs, report.max_regs, report.eq_255_count, t.le_64, t.le_96, t.le_128, t.le_168, t.gt_168
    );
    println!("Spill:      total_smem_spill_bytes={} B", report.total_smem_spill_bytes);
    println!(
        "Compile ms: total={:.1}ms p50={:.1}ms p95={:.1}ms max={:.1}ms",
        report.compile_ms.total_ms, report.compile_ms.p50_ms, report.compile_ms.p95_ms, report.compile_ms.max_ms
    );
    println!(
        "\n{:<5} {:<38} {:<12} {:<4} {:>5} {:>10} {:>10} {:>10}",
        "Rank", "Shader", "Combo", "Stg", "Regs", "Spill(B)", "Shm(B)", "Comp(ms)"
    );
    for o in &report.top_offenders {
        let shm = o.shared_memory_bytes.map_or_else(|| "-".into(), |v| v.to_string());
        println!(
            "{:<5} {:<38} {:<12} {:<4} {:>5} {:>10} {:>10} {:>10.1}",
            o.rank, o.shader_key, o.stage_combo, o.stage, o.regs, o.smem_spill_bytes, shm, o.compile_ms
        );
    }
}

fn resolve_exec_stats_out_path(explicit_out: Option<String>, filtered: bool) -> PathBuf {
    if let Some(path) = explicit_out {
        return PathBuf::from(path);
    }
    PathBuf::from(if filtered {
        DEFAULT_EXEC_STATS_FILTERED_OUT
    } else {
        DEFAULT_EXEC_STATS_OUT
    })
}

pub fn run_exec_stats_top200() {
    let t_total = Instant::now();
    let input_path = PathBuf::from(
        env_with_alias(ENV_EXEC_STATS_JSON, ENV_EXEC_STATS_JSON_ALIAS)
            .unwrap_or_else(|| DEFAULT_EXEC_STATS_JSON.to_owned()),
    );
    let top_n = parse_top_limit().unwrap_or_else(|e| panic!("{e}"));
    let shader_filter = std::env::var(ENV_EXEC_STATS_SHADER)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let out_path = resolve_exec_stats_out_path(
        env_with_alias(ENV_EXEC_STATS_OUT, ENV_EXEC_STATS_OUT_ALIAS),
        shader_filter.is_some(),
    );

    let input_json = fs::read_to_string(&input_path)
        .unwrap_or_else(|e| panic!("read playtest shaders {}: {e}", input_path.display()));
    let ranked = if let Some(filter) = shader_filter.as_deref() {
        let matched = parse_playtest_shaders_json_filtered(&input_json, top_n, Some(filter))
            .unwrap_or_else(|e| panic!("parse {}: {e}", input_path.display()));
        println!(
            "exec_stats: filtered mode ({ENV_EXEC_STATS_SHADER}={filter:?}) matched {} shader pipeline(s) from {}",
            matched.len(),
            input_path.display()
        );
        matched
    } else {
        let ranked = parse_playtest_shaders_json(&input_json, top_n)
            .unwrap_or_else(|e| panic!("parse {}: {e}", input_path.display()));
        validate_census_selection(&ranked, top_n)
            .unwrap_or_else(|e| panic!("validate {}: {e}", input_path.display()));
        println!(
            "exec_stats: loaded top {} shader pipelines from {} (limit={top_n})",
            ranked.len(),
            input_path.display()
        );
        ranked
    };

    let shaders_path = discover_shader_catalog_path();
    let pipelines_path = discover_pipeline_catalog_path(&shaders_path);
    let t_load = Instant::now();
    let (shaders, pipelines) = std::thread::scope(|s| {
        let sh = s.spawn(|| ShaderCatalog::load(&shaders_path, None));
        let pl = s.spawn(|| PipelineCatalog::load(&pipelines_path, None));
        (
            sh.join().expect("shader catalog thread"),
            pl.join().expect("pipeline catalog thread"),
        )
    });
    let shaders = shaders.unwrap_or_else(|e| panic!("load shader catalog {}: {e}", shaders_path.display()));
    let pipelines =
        pipelines.unwrap_or_else(|e| panic!("load pipeline catalog {}: {e}", pipelines_path.display()));
    println!(
        "exec_stats: loaded catalogs in {:.1}s (shaders={} unique, pipelines={} records / {} keys)",
        t_load.elapsed().as_secs_f64(),
        shaders.by_hash.len(),
        pipelines.total_records,
        pipelines.by_stages.len()
    );

    let dev = ReplayHost::open_rtx4090().unwrap_or_else(|e| panic!("open RTX 4090: {e}"));
    if dev.ext_pipeline_executable_properties.is_none() {
        panic!("{}: VK_KHR_pipeline_executable_properties is unavailable", dev.label());
    }
    let profile = dev.profile_for(TargetId::Rtx4090W32);
    let profiles = BTreeMap::from([(TargetId::Rtx4090W32, profile)]);
    let contracts = run_float_contracts(&profiles);
    println!("exec_stats: opened {} (contracts={contracts:?})", dev.label());

    let mut candidates = Vec::with_capacity(ranked.len());
    let mut state_meta: Vec<(bool, bool)> = Vec::with_capacity(ranked.len());
    for (idx, entry) in ranked.iter().enumerate() {
        let (graphics_state, dual_src_blend, viewport_extent, used_fallback, sanitized) =
            if entry.stage_combo == StageCombo::Compute {
                (None, false, None, false, false)
            } else {
                let prep = prepare_graphics_state(&dev, entry, &pipelines);
                let dual = prep.state.dual_src_blend;
                (
                    Some(prep.state),
                    dual,
                    Some(DEFAULT_VIEWPORT_EXTENT),
                    prep.used_fallback,
                    prep.sanitized,
                )
            };
        state_meta.push((used_fallback, sanitized));
        candidates.push(Stage1Candidate {
            case_id: CaseId(format!("exec:{}:#{}", entry.shader_key, idx)),
            capture_index: 0,
            capture_tag: "exec".into(),
            capture_sample_ordinal: idx,
            pipeline_id: idx as u64,
            stage_combo: entry.stage_combo,
            dispatch_kind: 0,
            stage_hashes: entry.stage_hashes.clone(),
            quad_mask_needed: false,
            dual_src_blend,
            rect_list_gs_needed: false,
            graphics_state,
            viewport_extent,
            heap_layout: super::types::ReplayHeapLayout::default(),
        });
    }

    drop(pipelines);

    let t_tr = Instant::now();
    let mut translated = translate_stage1_batch_with(&candidates, &shaders, &profiles, &contracts);
    drop(shaders);
    println!(
        "exec_stats: translated {} candidates in {:.1}s",
        translated.len(),
        t_tr.elapsed().as_secs_f64()
    );

    let mut compiled: Vec<PipelineExecSummary> = Vec::with_capacity(ranked.len());
    let mut failures: Vec<String> = Vec::new();
    let mut logged_combos: BTreeSet<StageCombo> = BTreeSet::new();
    let mut fallback_count = 0usize;
    let mut sanitized_count = 0usize;

    for (idx, ((entry, candidate), (used_fallback, prep_sanitized))) in
        ranked.iter().zip(&candidates).zip(state_meta).enumerate()
    {
        if used_fallback {
            fallback_count += 1;
        }
        let outcome = translated.remove(&(candidate.case_id.clone(), TargetId::Rtx4090W32));
        let set = match outcome {
            Some(TranslationOutcome::Ok(set)) => set,
            Some(TranslationOutcome::Unsupported(msg)) => {
                failures.push(format!("#{idx} {} ({}): translation unsupported: {msg}", entry.shader_key, entry.stage_combo.as_str()));
                continue;
            }
            Some(TranslationOutcome::HardFailure(msg)) => {
                failures.push(format!("#{idx} {} ({}): translation hard failure: {msg}", entry.shader_key, entry.stage_combo.as_str()));
                continue;
            }
            None => {
                failures.push(format!("#{idx} {} ({}): missing translation outcome", entry.shader_key, entry.stage_combo.as_str()));
                continue;
            }
        };

        let (plan, plan_sanitized) = build_replay_plan(&dev, candidate, set);
        let sanitized = prep_sanitized || plan_sanitized;
        if sanitized {
            sanitized_count += 1;
        }
        let expected_stages = expected_vk_stages(&plan);
        let t_compile = Instant::now();
        let created = build_pipeline_for_plan(
            &dev,
            &plan,
            vk::PipelineCache::null(),
            vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR,
            None,
        );
        let compile_ms = t_compile.elapsed().as_secs_f64() * 1000.0;

        let bundle = match created {
            Ok(PipelineCreation::Created(bundle)) => bundle,
            Ok(PipelineCreation::CompileRequired) => {
                failures.push(format!("#{idx} {} ({}): unexpected CompileRequired", entry.shader_key, entry.stage_combo.as_str()));
                continue;
            }
            Err(e) => {
                failures.push(format!("#{idx} {} ({}): build_pipeline_for_plan: {e}", entry.shader_key, entry.stage_combo.as_str()));
                continue;
            }
        };

        let raw_execs = match dev.query_pipeline_executable_stats(bundle.pipeline) {
            Ok(execs) => execs,
            Err(e) => {
                drop(bundle);
                failures.push(format!("#{idx} {} ({}): query_pipeline_executable_stats: {e}", entry.shader_key, entry.stage_combo.as_str()));
                continue;
            }
        };
        drop(bundle);

        if logged_combos.insert(entry.stage_combo) {
            let mut distinct_names: BTreeSet<String> = BTreeSet::new();
            for ex in &raw_execs {
                for st in &ex.stats {
                    distinct_names.insert(format!(
                        "{}:{}={:?} ({:?})",
                        vk_stage_label(ex.stages),
                        st.name,
                        st.value,
                        st.description
                    ));
                }
            }
            println!(
                "exec_stats: sample raw driver stats for {} ({}): {:?}",
                entry.stage_combo.as_str(),
                entry.shader_key,
                distinct_names.into_iter().collect::<Vec<_>>()
            );
        }

        let stages = match extract_pipeline_stage_stats(&expected_stages, &raw_execs) {
            Ok(s) => s,
            Err(e) => {
                failures.push(format!("#{idx} {} ({}): extract_pipeline_stage_stats: {e}", entry.shader_key, entry.stage_combo.as_str()));
                continue;
            }
        };

        compiled.push(PipelineExecSummary {
            rank: entry.rank,
            shader_key: entry.shader_key.clone(),
            stage_combo: entry.stage_combo.as_str().to_owned(),
            gpu_us_total: entry.gpu_us_total,
            compile_ms: round3(compile_ms),
            used_fallback_state: used_fallback,
            sanitized_state: sanitized,
            stages,
        });

        let done = idx + 1;
        if done.is_multiple_of(25) || done == ranked.len() {
            println!(
                "exec_stats: progress {done}/{} ({:.1}s, last={} {:.1}ms)",
                ranked.len(),
                t_total.elapsed().as_secs_f64(),
                entry.shader_key,
                compile_ms
            );
        }
    }

    println!(
        "exec_stats: compiled {}/{} pipelines in {:.1}s (fallback_state={fallback_count}, sanitized_state={sanitized_count}, failures={})",
        compiled.len(),
        ranked.len(),
        t_total.elapsed().as_secs_f64(),
        failures.len()
    );
    if !failures.is_empty() {
        panic!(
            "exec_stats failed closed on {}/{} pipeline(s):\n  {}",
            failures.len(),
            ranked.len(),
            failures.join("\n  ")
        );
    }

    let mut report = aggregate_exec_stats(
        dev.name.clone(),
        input_path.display().to_string(),
        compiled,
    )
    .unwrap_or_else(|e| panic!("aggregate exec stats: {e}"));
    report.filtered = shader_filter.is_some();
    report.filter_spec = shader_filter.clone();
    report.requested_top_n = top_n as u64;

    write_report_json_atomic(&out_path, &report)
        .unwrap_or_else(|e| panic!("write exec stats JSON {}: {e}", out_path.display()));
    print_summary_table(&report, &out_path);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::veprof_replay::vk_device::{ExecutableStatValue, RawExecutableStatistic};

    fn stat(name: &str, value: ExecutableStatValue) -> RawExecutableStatistic {
        RawExecutableStatistic { name: name.into(), description: String::new(), value }
    }

    fn exec(stages: vk::ShaderStageFlags, stats: Vec<RawExecutableStatistic>) -> PipelineExecutableStats {
        PipelineExecutableStats {
            name: "main".into(),
            description: String::new(),
            stages,
            subgroup_size: 32,
            stats,
        }
    }

    #[test]
    fn playtest_json_parses_all_combos_skips_non_shaders_dedups_sorts_and_truncates() {
        let json = r#"{
            "entries": [
                { "rank": 1, "shader": "layer: uploads and copies", "gpu_us_total": 9000000 },
                { "rank": 2, "shader": "list dispatch overhead", "gpu_us_total": 8000000 },
                { "rank": 3, "shader": "compute 0000000000000001", "gpu_us_total": 500 },
                { "rank": 4, "shader": "compute 0000000000000001", "gpu_us_total": 1500 },
                { "rank": 5, "shader": "draws: vertex 0000000000000010 + pixel 0000000000000011", "gpu_us_total": 3000 },
                { "rank": 6, "shader": "draws: mesh 0000000000000020 + pixel 0000000000000021", "gpu_us_total": 2500 },
                { "rank": 7, "shader": "draws: vertex 0000000000000030", "gpu_us_total": 2000 },
                { "rank": 8, "shader": "draws: mesh 0000000000000040", "gpu_us_total": 1000 }
            ]
        }"#;
        let all = parse_playtest_shaders_json(json, 10).unwrap();
        assert_eq!(all.len(), 5);
        assert_eq!(all[0].stage_combo, StageCombo::VertexPixel);
        assert_eq!(all[0].gpu_us_total, 3000);
        assert_eq!(all[0].shader_key, "vs.0000000000000010+ps.0000000000000011");
        assert_eq!(all[1].stage_combo, StageCombo::MeshPixel);
        assert_eq!(all[1].gpu_us_total, 2500);
        assert_eq!(all[2].stage_combo, StageCombo::VertexOnly);
        assert_eq!(all[2].gpu_us_total, 2000);
        assert_eq!(all[3].stage_combo, StageCombo::Compute);
        assert_eq!(all[3].gpu_us_total, 1500);
        assert_eq!(all[3].rank, 4);
        assert_eq!(all[4].stage_combo, StageCombo::MeshOnly);
        assert_eq!(all[4].gpu_us_total, 1000);

        let top2 = parse_playtest_shaders_json(json, 2).unwrap();
        assert_eq!(top2.len(), 2);
        assert_eq!(top2[0].stage_combo, StageCombo::VertexPixel);
        assert_eq!(top2[1].stage_combo, StageCombo::MeshPixel);

        assert!(parse_playtest_shaders_json(json, 0).is_err());
        assert!(parse_playtest_shaders_json(r#"{"entries":[{"rank":1,"shader":"layer: x","gpu_us_total":1}]}"#, 5).is_err());
    }

    #[test]
    fn validate_census_selection_rejects_short_exports_and_missing_pipeline_classes() {
        let make_entry = |i: usize, combo: StageCombo| RankedPipelineEntry {
            rank: (i + 1) as u64,
            gpu_us_total: 1000 - i as u64,
            stage_combo: combo,
            stage_hashes: Vec::new(),
            catalog_key: Vec::new(),
            shader_key: format!("case.{i:04}"),
        };

        // Short export (e.g. default 20-row `prof top-shaders --json`) must fail closed for top-200.
        let short_20: Vec<_> = (0..20).map(|i| make_entry(i, StageCombo::Compute)).collect();
        let err = validate_census_selection(&short_20, DEFAULT_EXEC_STATS_TOP).unwrap_err();
        assert!(err.contains("only 20 unique real pipelines"), "{err}");

        // Exact-count small run passes when all requested entries are present.
        assert!(validate_census_selection(&short_20, 20).is_ok());

        // Full 200-entry export missing MS+PS fails closed.
        let mut missing_ms: Vec<_> = (0..100).map(|i| make_entry(i, StageCombo::Compute)).collect();
        missing_ms.extend((100..200).map(|i| make_entry(i, StageCombo::VertexPixel)));
        let err = validate_census_selection(&missing_ms, DEFAULT_EXEC_STATS_TOP).unwrap_err();
        assert!(err.contains("mesh_pixel"), "{err}");

        // Full 200-entry export missing CS fails closed.
        let mut missing_cs: Vec<_> = (0..100).map(|i| make_entry(i, StageCombo::VertexPixel)).collect();
        missing_cs.extend((100..200).map(|i| make_entry(i, StageCombo::MeshPixel)));
        let err = validate_census_selection(&missing_cs, DEFAULT_EXEC_STATS_TOP).unwrap_err();
        assert!(err.contains("compute"), "{err}");

        // Full 200-entry export missing VS+PS fails closed.
        let mut missing_vs: Vec<_> = (0..100).map(|i| make_entry(i, StageCombo::Compute)).collect();
        missing_vs.extend((100..200).map(|i| make_entry(i, StageCombo::MeshPixel)));
        let err = validate_census_selection(&missing_vs, DEFAULT_EXEC_STATS_TOP).unwrap_err();
        assert!(err.contains("vertex_pixel"), "{err}");

        // Full 200-entry mixed export passes.
        let mut mixed: Vec<_> = (0..100).map(|i| make_entry(i, StageCombo::Compute)).collect();
        mixed.extend((100..150).map(|i| make_entry(i, StageCombo::VertexPixel)));
        mixed.extend((150..200).map(|i| make_entry(i, StageCombo::MeshPixel)));
        assert!(validate_census_selection(&mixed, DEFAULT_EXEC_STATS_TOP).is_ok());
    }

    #[test]
    fn extract_stage_stats_fails_closed_on_missing_or_zero_stats_and_ignores_shared_memory() {
        let cs = [vk::ShaderStageFlags::COMPUTE];
        assert!(extract_pipeline_stage_stats(&cs, &[]).is_err());

        let missing_regs = [exec(
            vk::ShaderStageFlags::COMPUTE,
            vec![stat("Local Memory Size", ExecutableStatValue::U64(0))],
        )];
        let err = extract_pipeline_stage_stats(&cs, &missing_regs).unwrap_err();
        assert!(err.contains("missing register count"), "{err}");

        let zero_regs = [exec(
            vk::ShaderStageFlags::COMPUTE,
            vec![
                stat("Register Count", ExecutableStatValue::U64(0)),
                stat("Local Memory Size", ExecutableStatValue::U64(0)),
            ],
        )];
        let err = extract_pipeline_stage_stats(&cs, &zero_regs).unwrap_err();
        assert!(err.contains("register count 0"), "{err}");

        let neg_regs = [exec(
            vk::ShaderStageFlags::COMPUTE,
            vec![
                stat("Register Count", ExecutableStatValue::I64(-4)),
                stat("Local Memory Size", ExecutableStatValue::U64(0)),
            ],
        )];
        assert!(extract_pipeline_stage_stats(&cs, &neg_regs).is_err());

        // Shared Memory Size (guest LDS) must never satisfy the spill/local-memory stat requirement.
        let shared_only = [exec(
            vk::ShaderStageFlags::COMPUTE,
            vec![
                stat("Register Count", ExecutableStatValue::U64(64)),
                stat("Shared Memory Size", ExecutableStatValue::U64(16384)),
            ],
        )];
        let err = extract_pipeline_stage_stats(&cs, &shared_only).unwrap_err();
        assert!(err.contains("missing local-memory/spill stat"), "{err}");

        let both = [exec(
            vk::ShaderStageFlags::COMPUTE,
            vec![
                stat("Binary Size", ExecutableStatValue::U64(4096)),
                stat("Register Count", ExecutableStatValue::U64(96)),
                stat("Shared Memory Size", ExecutableStatValue::U64(16384)),
                stat("Local Memory Size", ExecutableStatValue::U64(128)),
            ],
        )];
        let parsed = extract_pipeline_stage_stats(&cs, &both).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].regs, 96);
        assert_eq!(parsed[0].smem_spill_bytes, 128);
        assert_eq!(parsed[0].shared_memory_bytes, Some(16384));
        assert_eq!(parsed[0].binary_size_bytes, Some(4096));

        let vs_ps = [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT];
        let only_vs = [exec(
            vk::ShaderStageFlags::VERTEX,
            vec![
                stat("Register Count", ExecutableStatValue::U64(32)),
                stat("Local Memory Size", ExecutableStatValue::U64(0)),
            ],
        )];
        let err = extract_pipeline_stage_stats(&vs_ps, &only_vs).unwrap_err();
        assert!(err.contains("missing expected shader stage ps"), "{err}");

        let too_many_regs = [exec(
            vk::ShaderStageFlags::COMPUTE,
            vec![
                stat("Register Count", ExecutableStatValue::U64(256)),
                stat("Local Memory Size", ExecutableStatValue::U64(0)),
            ],
        )];
        let err = extract_pipeline_stage_stats(&cs, &too_many_regs).unwrap_err();
        assert!(err.contains("> 255"), "{err}");

        let unexpected_stage = [
            exec(
                vk::ShaderStageFlags::COMPUTE,
                vec![
                    stat("Register Count", ExecutableStatValue::U64(64)),
                    stat("Local Memory Size", ExecutableStatValue::U64(0)),
                ],
            ),
            exec(
                vk::ShaderStageFlags::FRAGMENT,
                vec![
                    stat("Register Count", ExecutableStatValue::U64(32)),
                    stat("Local Memory Size", ExecutableStatValue::U64(0)),
                ],
            ),
        ];
        let err = extract_pipeline_stage_stats(&cs, &unexpected_stage).unwrap_err();
        assert!(err.contains("unexpected shader stage"), "{err}");
    }

    #[test]
    fn decode_local_memory_bytes_handles_plain_and_nvidia_hi32_packed_and_rejects_corrupt() {
        assert_eq!(decode_local_memory_bytes(0), Ok(0));
        assert_eq!(decode_local_memory_bytes(288), Ok(288));
        assert_eq!(decode_local_memory_bytes(0x0000_0010_0000_0000), Ok(0));
        assert_eq!(decode_local_memory_bytes(0x0000_0010_0000_0250), Ok(592));
        assert_eq!(decode_local_memory_bytes(0x0000_0010_0000_0070), Ok(112));
        let err = decode_local_memory_bytes(0x0000_0020_0000_0000).unwrap_err();
        assert!(err.contains("0x0000002000000000"), "{err}");
        let err = decode_local_memory_bytes(0x1234_5678_0000_0000).unwrap_err();
        assert!(err.contains("0x1234567800000000"), "{err}");

        let ms_ps = [vk::ShaderStageFlags::MESH_EXT, vk::ShaderStageFlags::FRAGMENT];
        let rtx_execs = [
            exec(
                vk::ShaderStageFlags::MESH_EXT,
                vec![
                    stat("Register Count", ExecutableStatValue::U64(255)),
                    stat("Local Memory Size", ExecutableStatValue::U64(0x0000_0010_0000_0250)),
                ],
            ),
            exec(
                vk::ShaderStageFlags::FRAGMENT,
                vec![
                    stat("Register Count", ExecutableStatValue::U64(168)),
                    stat("Local Memory Size", ExecutableStatValue::U64(0x0000_0010_0000_0070)),
                ],
            ),
        ];
        let parsed = extract_pipeline_stage_stats(&ms_ps, &rtx_execs).unwrap();
        assert_eq!(parsed[0].smem_spill_bytes, 592);
        assert_eq!(parsed[1].smem_spill_bytes, 112);

        let cs = [vk::ShaderStageFlags::COMPUTE];
        let zero_packed = [exec(
            vk::ShaderStageFlags::COMPUTE,
            vec![
                stat("Register Count", ExecutableStatValue::U64(128)),
                stat("Local Memory Size", ExecutableStatValue::U64(0x0000_0010_0000_0000)),
            ],
        )];
        let parsed_cs = extract_pipeline_stage_stats(&cs, &zero_packed).unwrap();
        assert_eq!(parsed_cs[0].smem_spill_bytes, 0);

        let corrupt = [exec(
            vk::ShaderStageFlags::COMPUTE,
            vec![
                stat("Register Count", ExecutableStatValue::U64(128)),
                stat("Local Memory Size", ExecutableStatValue::U64(0x1234_5678_0000_0000)),
            ],
        )];
        let err = extract_pipeline_stage_stats(&cs, &corrupt).unwrap_err();
        assert!(err.contains("0x1234567800000000"), "{err}");
    }

    #[test]
    fn occupancy_tiers_boundaries_aggregates_and_cert_ledger_json_schema() {
        let reg_samples: &[(u32, u64)] = &[
            (1, 0),
            (64, 16),
            (65, 0),
            (96, 32),
            (97, 0),
            (128, 64),
            (129, 0),
            (168, 128),
            (169, 256),
            (255, 512),
        ];
        let mut pipelines = Vec::new();
        for (i, &(regs, spill)) in reg_samples.iter().enumerate() {
            let (combo, stage) = if i < 6 {
                ("compute", "cs")
            } else if i < 8 {
                ("vertex_pixel", "ps")
            } else if i == 8 {
                ("mesh_pixel", "ms")
            } else {
                ("vertex_only", "vs")
            };
            pipelines.push(PipelineExecSummary {
                rank: (i + 1) as u64,
                shader_key: format!("{stage}.{i:016x}"),
                stage_combo: combo.into(),
                gpu_us_total: 1000 - (i as u64) * 10,
                compile_ms: (i as f64 + 1.0) * 10.0,
                used_fallback_state: false,
                sanitized_state: false,
                stages: vec![ParsedStageStats {
                    executable_name: "main".into(),
                    stage: stage.into(),
                    subgroup_size: 32,
                    regs,
                    smem_spill_bytes: spill,
                    shared_memory_bytes: Some(8192),
                    binary_size_bytes: Some(2048),
                }],
            });
        }
        let report = aggregate_exec_stats(
            "NVIDIA GeForce RTX 4090".into(),
            "/tmp/last_playtest_shaders.json".into(),
            pipelines,
        )
        .unwrap();

        assert_eq!(report.pipeline_count, 10);
        assert_eq!(report.cs_count, 6);
        assert_eq!(report.gfx_count, 4);
        assert_eq!(report.stage_count, 10);
        assert_eq!(
            report.occupancy_tiers,
            OccupancyTiers { le_64: 2, le_96: 2, le_128: 2, le_168: 2, gt_168: 2 }
        );
        assert_eq!(report.eq_255_count, 1);
        assert_eq!(report.max_regs, 255);
        assert_eq!(report.p95_regs, 255);
        assert_eq!(report.total_smem_spill_bytes, 16 + 32 + 64 + 128 + 256 + 512);
        assert_eq!(report.by_kind, ByKindCounts { cs: 6, vs_ps: 2, ms_ps: 1, vs_only: 1, ms_only: 0 });
        assert_eq!(report.top_offenders[0].regs, 255);
        assert_eq!(report.top_offenders[1].regs, 169);

        let json = serde_json::to_string_pretty(&report).unwrap();
        let val: serde_json::Value = serde_json::from_str(&json).unwrap();
        for key in [
            "pipeline_count",
            "cs_count",
            "gfx_count",
            "stage_count",
            "total_smem_spill_bytes",
            "occupancy_tiers",
            "p95_regs",
            "max_regs",
            "eq_255_count",
            "compile_ms",
            "by_kind",
            "gpu",
            "input_path",
            "top_offenders",
            "pipelines",
        ] {
            assert!(val.get(key).is_some(), "missing top-level JSON key {key:?}");
        }
        let tiers = val.get("occupancy_tiers").unwrap();
        for k in ["le_64", "le_96", "le_128", "le_168", "gt_168"] {
            assert_eq!(tiers.get(k).and_then(|v| v.as_u64()), Some(2), "tier {k}");
        }
        let comp = val.get("compile_ms").unwrap();
        for k in ["total_ms", "p50_ms", "p95_ms", "max_ms"] {
            assert!(comp.get(k).and_then(|v| v.as_f64()).is_some(), "compile_ms.{k}");
        }
    }

    #[test]
    fn playtest_json_shader_filter_matches_hashes_prefixes_keys_and_multi_tokens() {
        let json = r#"{
            "entries": [
                { "rank": 1, "shader": "layer: uploads", "gpu_us_total": 9000000 },
                { "rank": 2, "shader": "draws: vertex aaaa000000000010 + pixel bbbb000000000011", "gpu_us_total": 5000 },
                { "rank": 3, "shader": "draws: mesh cccc000000000020 + pixel dddd000000000021", "gpu_us_total": 4000 },
                { "rank": 4, "shader": "draws: vertex eeee000000000030", "gpu_us_total": 3000 },
                { "rank": 5, "shader": "compute 0072b04d27519162", "gpu_us_total": 2000 },
                { "rank": 6, "shader": "compute 0072b04d27519162", "gpu_us_total": 1000 },
                { "rank": 7, "shader": "draws: mesh ffff000000000040", "gpu_us_total": 500 }
            ]
        }"#;

        let baseline = parse_playtest_shaders_json(json, 2).unwrap();
        assert_eq!(parse_playtest_shaders_json_filtered(json, 2, None).unwrap(), baseline);
        assert_eq!(parse_playtest_shaders_json_filtered(json, 2, Some("")).unwrap(), baseline);
        assert_eq!(parse_playtest_shaders_json_filtered(json, 2, Some("   ")).unwrap(), baseline);

        // Exact 16-hex match finds a shader ranked beyond top_n=2.
        let exact_tail = parse_playtest_shaders_json_filtered(json, 2, Some("ffff000000000040")).unwrap();
        assert_eq!(exact_tail.len(), 1);
        assert_eq!(exact_tail[0].shader_key, "ms.ffff000000000040");
        assert_eq!(exact_tail[0].rank, 7);

        // Case-insensitive and 0x-prefixed hex prefix match.
        let prefix = parse_playtest_shaders_json_filtered(json, 1, Some("0X0072B04D")).unwrap();
        assert_eq!(prefix.len(), 1);
        assert_eq!(prefix[0].shader_key, "cs.0072b04d27519162");
        assert_eq!(prefix[0].gpu_us_total, 2000);

        // Stage-qualified shader_key matches for both compute and dual-stage graphics.
        let cs_key = parse_playtest_shaders_json_filtered(json, 1, Some("CS.0072b04d27519162")).unwrap();
        assert_eq!(cs_key.len(), 1);
        assert_eq!(cs_key[0].shader_key, "cs.0072b04d27519162");

        let vs_ps_key = parse_playtest_shaders_json_filtered(
            json,
            1,
            Some("vs.aaaa000000000010+ps.bbbb000000000011"),
        )
        .unwrap();
        assert_eq!(vs_ps_key.len(), 1);
        assert_eq!(vs_ps_key[0].shader_key, "vs.aaaa000000000010+ps.bbbb000000000011");

        // Comma-separated multi-shader filter preserves deterministic sort order and deduplicates.
        let multi = parse_playtest_shaders_json_filtered(
            json,
            1,
            Some(" ffff0000, 0xAAAA0000, bbbb000000000011 , cs.0072b04d "),
        )
        .unwrap();
        let keys: Vec<&str> = multi.iter().map(|e| e.shader_key.as_str()).collect();
        assert_eq!(
            keys,
            vec![
                "vs.aaaa000000000010+ps.bbbb000000000011",
                "cs.0072b04d27519162",
                "ms.ffff000000000040",
            ]
        );

        // 0-match error reports both the filter value and total unique real pipelines searched.
        let err = parse_playtest_shaders_json_filtered(json, 2, Some("deadbeefcafebabe")).unwrap_err();
        assert!(err.contains("deadbeefcafebabe"), "{err}");
        assert!(err.contains("5 unique real shader pipelines"), "{err}");

        assert!(parse_shader_filter_tokens(" , , ").is_err());
        assert!(parse_shader_filter_tokens("0x").is_err());
        assert_eq!(
            parse_shader_filter_tokens(" 0x0072B04D , vs.aaaa+ps.bbbb ").unwrap(),
            vec!["0072b04d".to_owned(), "vs.aaaa+ps.bbbb".to_owned()]
        );
        assert_eq!(
            resolve_exec_stats_out_path(None, false),
            PathBuf::from(DEFAULT_EXEC_STATS_OUT)
        );
        assert_eq!(
            resolve_exec_stats_out_path(None, true),
            PathBuf::from(DEFAULT_EXEC_STATS_FILTERED_OUT)
        );
        assert_ne!(DEFAULT_EXEC_STATS_OUT, DEFAULT_EXEC_STATS_FILTERED_OUT);
        assert_eq!(
            resolve_exec_stats_out_path(Some("/tmp/custom.json".into()), true),
            PathBuf::from("/tmp/custom.json")
        );
    }
}
